"""Pass-side prepared merges use real DAG publication and a seeded memory cache."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from hermes_lcm import engine as lcm_engine, leaf_prep
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryNode


SUMMARY = "Stored summary.\nExpand for details about: prepared focus"
MODEL = "writing-model"
TARGET = 100


@pytest.fixture
def prep(monkeypatch):
    state = leaf_prep._LeafPrep()
    monkeypatch.setattr(leaf_prep, "_LEAF_PREP", state)
    return state


@pytest.fixture
def make_engine(tmp_path, prep):
    engines = []

    def make(*, enabled=True, leaves=2):
        config = LCMConfig(
            database_path=str(tmp_path / f"store-{len(engines)}.db"),
            background_merge_prep_enabled=enabled,
            condensation_fanin=2,
            embeddings_enabled=False,
            temporal_rollups_enabled=False,
        )
        engine = lcm_engine.LCMEngine(config=config)
        engines.append(engine)
        engine.on_session_start("S", platform="telegram", context_length=200_000, conversation_id="conv")
        for index in range(leaves):
            engine._dag.add_node(SummaryNode(
                session_id=engine._session_id, summary=f"Source {index}", token_count=1000,
                source_token_count=2000, created_at=index + 1,
                earliest_at=index + 10, latest_at=index + 11,
            ))
        return engine

    yield make

    for engine in engines:
        engine.shutdown()


@pytest.fixture
def calls(monkeypatch):
    calls = []

    def summarize(**kwargs):
        calls.append(kwargs)
        kwargs["provenance"]["model"] = MODEL
        return SUMMARY, 2

    monkeypatch.setattr(lcm_engine, "summarize_with_escalation", summarize)
    return calls


def _entry(engine, nodes, **changes):
    return replace(leaf_prep.PreparedMerge(
        source_ids=tuple(node.node_id for node in nodes),
        source_depth=nodes[0].depth,
        source_digest=leaf_prep.merge_source_digest(nodes),
        route_fingerprint=leaf_prep.route_fingerprint(engine._config),
        summary=SUMMARY, level=2, model=MODEL,
    ), **changes)


def _seed(engine, nodes, **changes):
    prep = leaf_prep._LEAF_PREP
    path = str(engine._store.db_path)
    assert prep.cache_merge(path, engine._conversation_id, prep.generation(path), _entry(engine, nodes, **changes))


def _run(engine, *, pass_budget=5, deadline=float("inf")):
    return engine._run_threshold_sweep_condensation(
        target_tokens=TARGET, pass_budget=pass_budget, deadline=deadline, focus_topic="pass focus",
    )


@pytest.mark.parametrize("seeded", [False, True], ids=["empty", "cached"])
def test_published_node_matches_foreground(make_engine, calls, monkeypatch, seeded):
    foreground = make_engine(enabled=False)
    candidate = make_engine()
    monkeypatch.setattr(lcm_engine.time, "time", lambda: 10_000.0)
    assert _run(foreground) == (1, "summary_prefix_target_reached")
    assert len(calls) == 1 and calls[0]["focus_topic"] == "pass focus"
    calls.clear()
    if seeded:
        _seed(candidate, candidate._summary_frontier_nodes())
        assert leaf_prep.status()["cached_merges"] == 1
        budget = SimpleNamespace(admit=Mock(side_effect=AssertionError("budget admitted")), progress="")
        monkeypatch.setattr(candidate, "_foreground_call_budget", lambda: budget)
    assert _run(candidate) == (1, "summary_prefix_target_reached")
    assert len(calls) == (0 if seeded else 1)
    expected, = foreground._summary_frontier_nodes()
    node, = candidate._summary_frontier_nodes()
    assert node == expected
    assert node.expand_hint == "prepared focus"
    assert candidate._dag.get_node_provenance(node.node_id) == {"escalation_level": 2, "model": MODEL}
    assert leaf_prep.status()["cached_merges"] == 0
    assert leaf_prep.status()["published_merges"] == int(seeded)
    assert leaf_prep.status()["dropped_merges"] == 0


@pytest.mark.parametrize("cache", ["empty", "cached", "stale"])
@pytest.mark.parametrize(("budget", "deadline", "route_stop", "reason"), [
    (0, float("-inf"), True, "pass_budget_exhausted"),
    (5, float("-inf"), True, "time_budget_exhausted"),
    (5, float("inf"), True, "summary_route_unavailable"),
])
def test_cached_merge_bypasses_early_exits(
    make_engine, calls, monkeypatch, cache, budget, deadline, route_stop, reason,
):
    engine = make_engine()
    if cache != "empty":
        _seed(engine, engine._summary_frontier_nodes())
    if cache == "stale":
        engine._config.summary_model = "changed-route"
    monkeypatch.setattr(engine, "_summary_route_stop_applies", lambda *_: route_stop)
    assert _run(engine, pass_budget=budget, deadline=deadline) == (
        (1, "summary_prefix_target_reached") if cache == "cached" else (0, reason)
    )
    assert calls == []
    assert leaf_prep.status()["dropped_merges"] == int(cache == "stale")


def test_no_group_follows_the_early_exits(make_engine, calls, monkeypatch):
    engine = make_engine(leaves=1)
    node, = engine._summary_frontier_nodes()
    _seed(engine, [node], source_ids=(node.node_id, node.node_id + 1))
    monkeypatch.setattr(engine, "_summary_route_stop_applies", lambda *_: True)
    assert _run(engine, pass_budget=0, deadline=float("-inf")) == (0, "pass_budget_exhausted")
    assert leaf_prep.status()["dropped_merges"] == 1
    assert _run(engine, deadline=float("-inf")) == (0, "time_budget_exhausted")
    assert _run(engine) == (0, "summary_route_unavailable")
    monkeypatch.setattr(engine, "_summary_route_stop_applies", lambda *_: False)
    assert _run(engine) == (0, "no_same_depth_condensation_group")
    assert calls == []


def test_source_moves_between_selection_and_registration(make_engine, calls, monkeypatch):
    engine = make_engine()
    _seed(engine, engine._summary_frontier_nodes())
    select = engine._select_threshold_sweep_condensation_group

    def select_then_move_source():
        group = select()
        engine._dag._conn.execute("UPDATE summary_nodes SET depth = 1 WHERE node_id = ?", (group[0].node_id,))
        engine._dag._conn.commit()
        return group

    monkeypatch.setattr(engine, "_select_threshold_sweep_condensation_group", select_then_move_source)
    assert _run(engine, deadline=float("-inf")) == (0, "time_budget_exhausted")
    assert leaf_prep.status()["dropped_merges"] == 1
    assert calls == []


def test_cached_merge_does_not_spend_a_pass(make_engine, calls):
    engine = make_engine(leaves=4)
    nodes = engine._summary_frontier_nodes()
    _seed(engine, nodes[:2])
    assert _run(engine, pass_budget=1) == (2, "summary_prefix_target_reached")
    assert [call["text"] for call in calls] == ["Source 2\n\n---\n\nSource 3"]
    assert [node.source_ids for node in engine._summary_frontier_nodes()] == [
        [node.node_id for node in nodes[:2]], [node.node_id for node in nodes[2:]],
    ]


@pytest.mark.parametrize("case", ["order", "digest", "route", "level", "merged_away", "off"])
def test_unusable_entry_uses_foreground(make_engine, calls, case):
    engine = make_engine(enabled=case != "off", leaves=4 if case == "merged_away" else 2)
    nodes = engine._summary_frontier_nodes()
    first_group = nodes[:2]
    _seed(engine, list(reversed(first_group)) if case == "order" else first_group)
    if case == "digest":
        engine._dag._conn.execute(
            "UPDATE summary_nodes SET summary = 'Edited' WHERE node_id = ?", (nodes[0].node_id,),
        )
        engine._dag._conn.commit()
    if case == "route":
        engine._config.summary_model = "changed-route"
    if case == "level":
        engine._dag._conn.execute(
            "UPDATE summary_nodes SET depth = 1 WHERE node_id IN (?, ?)",
            tuple(node.node_id for node in first_group),
        )
        engine._dag._conn.commit()
    if case == "merged_away":
        engine._dag.add_node(SummaryNode(
            session_id=engine._session_id, depth=1, summary="Earlier merge", token_count=1,
            source_ids=[node.node_id for node in first_group], source_type="nodes",
        ))
    selected = engine._select_threshold_sweep_condensation_group()
    assert _run(engine) == (1, "summary_prefix_target_reached")
    assert [call["text"] for call in calls] == ["\n\n---\n\n".join(node.summary for node in selected)]
    assert leaf_prep.status()["cached_merges"] == int(case == "off")
    assert leaf_prep.status()["dropped_merges"] == int(case != "off")
    assert leaf_prep.status()["published_merges"] == 0


def test_level_three_is_refused(make_engine, prep):
    engine = make_engine()
    path = str(engine._store.db_path)
    entry = _entry(engine, engine._summary_frontier_nodes(), level=3)
    assert not prep.cache_merge(path, engine._conversation_id, prep.generation(path), entry)
    assert leaf_prep.status()["cached_merges"] == 0


def test_cache_bound_and_generation_discard_with_leaves(make_engine, prep):
    engine = make_engine(leaves=10)
    path, conversation = str(engine._store.db_path), engine._conversation_id
    generation = prep.generation(path)
    nodes = engine._summary_frontier_nodes()
    for offset in range(0, len(nodes), 2):
        _seed(engine, nodes[offset:offset + 2])
    first = _entry(engine, nodes[:2])
    assert prep.cache_merge(path, "other-conversation", generation, first)
    other_store = make_engine()
    _seed(other_store, other_store._summary_frontier_nodes())
    job = SimpleNamespace(db_path=path, key=(path, conversation), generation=generation)
    leaf = leaf_prep.PreparedLeaf(engine._session_id, conversation, 0, (1,), "digest", "route", "leaf", 1, MODEL, 10, 4)
    assert prep._cache_leaf(job, leaf)
    assert leaf_prep.status()["cached_merges"] == 6
    assert leaf_prep.status()["dropped_merges"] == 1
    assert prep.matching_merge(path, conversation, nodes[:2], nodes, engine._config) is None
    assert prep.matching_merge(path, "other-conversation", nodes[:2], nodes, engine._config) == first
    assert prep.has_cached_leaf(path, conversation, 0)
    leaf_prep.discard(path)
    assert prep.generation(path) == generation + 1
    assert not prep.has_cached_leaf(path, conversation, 0)
    assert not prep.has_cached_merge(path, conversation)
    assert not prep.has_cached_merge(path, "other-conversation")
    assert prep.has_cached_merge(other_store._store.db_path, other_store._conversation_id)
    assert not prep.cache_merge(path, conversation, generation, first)
    status = leaf_prep.status()
    assert (status["cached_merges"], status["published_merges"], status["dropped_merges"]) == (1, 0, 6)
    assert (status["cached_leaves"], status["wasted"]) == (0, 1)
