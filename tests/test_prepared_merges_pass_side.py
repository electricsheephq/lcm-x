"""Pass-side prepared merges use real DAG publication and a seeded memory cache."""

from dataclasses import replace
import sqlite3
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from hermes_lcm import engine as lcm_engine, leaf_prep
from hermes_lcm.compaction import _CompressionState, _THRESHOLD_FULL_SWEEP_MAX_PASSES
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryNode
from tests.test_issue_909_condensation_starves_leaf import _view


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

    def make(*, enabled=True, leaves=2, **overrides):
        settings = dict(
            database_path=str(tmp_path / f"store-{len(engines)}.db"),
            background_merge_prep_enabled=enabled,
            condensation_fanin=2,
            embeddings_enabled=False,
            temporal_rollups_enabled=False,
        )
        settings.update(overrides)
        engine = lcm_engine.LCMEngine(config=LCMConfig(**settings))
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


def _run(engine, *, pass_budget=5, deadline=float("inf"), target_tokens=TARGET, on_cached_merge=None):
    return engine._run_threshold_sweep_condensation(
        target_tokens=target_tokens, pass_budget=pass_budget, deadline=deadline, focus_topic="pass focus",
        on_cached_merge=on_cached_merge,
    )


@pytest.mark.parametrize("seeded", [False, True], ids=["empty", "cached"])
def test_published_node_matches_foreground(make_engine, calls, monkeypatch, seeded):
    foreground = make_engine(enabled=False)
    candidate = make_engine()
    on_cached_merge = Mock()
    monkeypatch.setattr(lcm_engine.time, "time", lambda: 10_000.0)
    assert _run(foreground, on_cached_merge=on_cached_merge) == (1, "summary_prefix_target_reached")
    on_cached_merge.assert_not_called()
    assert len(calls) == 1 and calls[0]["focus_topic"] == "pass focus"
    calls.clear()
    if seeded:
        _seed(candidate, candidate._summary_frontier_nodes())
        assert leaf_prep.status()["cached_merges"] == 1
        budget = SimpleNamespace(admit=Mock(side_effect=AssertionError("budget admitted")), progress="")
        monkeypatch.setattr(candidate, "_foreground_call_budget", lambda: budget)
    assert _run(candidate, on_cached_merge=on_cached_merge) == (1, "summary_prefix_target_reached")
    assert on_cached_merge.call_count == int(seeded)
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
    cases = [
        (0, float("-inf"), True, "pass_budget_exhausted"),
        (5, float("-inf"), True, "time_budget_exhausted"),
        (5, float("inf"), True, "summary_route_unavailable"),
        (5, float("inf"), False, "no_same_depth_condensation_group"),
    ]
    route = Mock()
    monkeypatch.setattr(engine, "_summary_route_stop_applies", route)
    for drops, (budget, deadline, route_stop, reason) in enumerate(cases, 1):
        route.return_value = route_stop
        _seed(engine, [node], source_ids=(node.node_id, node.node_id + 1))
        assert leaf_prep.status()["cached_merges"] == 1
        assert _run(engine, pass_budget=budget, deadline=deadline) == (0, reason)
        assert leaf_prep.status()["dropped_merges"] == drops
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


@pytest.mark.parametrize("lookup", [
    "selection", "registration", "frontier", "no_group_match", "inner_frontier", "inner_match",
])
@pytest.mark.parametrize(("budget", "deadline", "route_stop", "reason"), [
    (0, float("-inf"), True, "pass_budget_exhausted"),
    (5, float("-inf"), True, "time_budget_exhausted"),
    (5, float("inf"), True, "summary_route_unavailable"),
    (5, float("inf"), False, ""),
])
def test_locked_cache_lookup_preserves_the_entry_stop(
    make_engine, calls, monkeypatch, lookup, budget, deadline, route_stop, reason,
):
    engine = make_engine(leaves=1 if lookup == "no_group_match" else 2)
    nodes = engine._summary_frontier_nodes()
    _seed(engine, nodes, source_ids=(nodes[0].node_id, nodes[-1].node_id + 1))
    monkeypatch.setattr(engine, "_summary_route_stop_applies", lambda *_: route_stop)
    locked = sqlite3.OperationalError("database is locked")
    if lookup == "selection":
        read = Mock(side_effect=locked)
        monkeypatch.setattr(engine, "_select_threshold_sweep_condensation_group", read)
    elif lookup == "registration":
        read = Mock(side_effect=locked)
        monkeypatch.setattr(engine._dag, "get_node", read)
    elif lookup == "frontier":
        read = Mock(side_effect=[engine._summary_frontier_tokens(), locked])
        monkeypatch.setattr(engine, "_summary_frontier_tokens", read)
    elif lookup == "inner_frontier":
        read = Mock(side_effect=[nodes, nodes, nodes, locked])
        monkeypatch.setattr(engine, "_summary_frontier_nodes", read)
    else:
        read = Mock(side_effect=locked)
        monkeypatch.setattr(leaf_prep._LEAF_PREP, "matching_merge", read)

    if reason:
        assert _run(engine, pass_budget=budget, deadline=deadline) == (0, reason)
    else:
        with pytest.raises(sqlite3.OperationalError) as error:
            _run(engine, pass_budget=budget, deadline=deadline)
        assert error.value is locked
        assert locked.lcm_completed_condensation_passes == 0
    assert read.call_count == {"frontier": 2, "inner_frontier": 4}.get(lookup, 1)
    assert calls == []


def test_locked_cached_publication_still_raises_when_stopped(make_engine, calls, monkeypatch):
    engine = make_engine()
    _seed(engine, engine._summary_frontier_nodes())
    publish = Mock(side_effect=sqlite3.OperationalError("database is locked"))
    monkeypatch.setattr(engine._dag, "add_node", publish)
    with pytest.raises(sqlite3.OperationalError, match="database is locked") as error:
        _run(engine, deadline=float("-inf"))
    assert error.value.lcm_completed_condensation_passes == 0
    publish.assert_called_once()
    assert calls == []
    assert leaf_prep.status()["cached_merges"] == 1


def test_ordinary_condensation_publishes_cached_merge(make_engine, calls):
    engine = make_engine()
    nodes = engine._summary_frontier_nodes()
    _seed(engine, nodes)
    assert engine._maybe_condense() == 1
    node, = engine._summary_frontier_nodes()
    assert node.source_ids == [source.node_id for source in nodes]
    assert node.summary == SUMMARY
    assert leaf_prep.status()["published_merges"] == 1
    assert calls == []


@pytest.mark.parametrize("operation", ["add_node", "invalidate_rollups"])
def test_cached_merge_retry_after_publication_error(make_engine, calls, monkeypatch, operation):
    engine = make_engine()
    nodes = engine._summary_frontier_nodes()
    _seed(engine, nodes)
    fail = Mock(side_effect=RuntimeError("write failed"))
    with monkeypatch.context() as patch:
        if operation == "add_node":
            patch.setattr(engine._dag, "add_node", fail)
        else:
            patch.setattr(engine, "_invalidate_rollups_for_published_node", fail)
        assert _run(engine) == (0, "condensation_error")
    fail.assert_called_once()
    assert leaf_prep.status()["cached_merges"] == 1
    assert leaf_prep.status()["published_merges"] == 0

    if operation == "add_node":
        assert engine._summary_frontier_nodes() == nodes
        assert _run(engine) == (1, "summary_prefix_target_reached")
        assert leaf_prep.status()["published_merges"] == 1
    else:
        published, = engine._summary_frontier_nodes()
        assert published.source_ids == [node.node_id for node in nodes]
        assert _run(engine, target_tokens=0) == (0, "no_same_depth_condensation_group")
        assert engine._summary_frontier_nodes() == [published]
        assert leaf_prep.status()["dropped_merges"] == 1
        assert leaf_prep.status()["published_merges"] == 0
    assert len(engine._dag.get_session_nodes(engine._session_id)) == len(nodes) + 1
    assert leaf_prep.status()["cached_merges"] == 0
    assert calls == []


def test_cached_merge_does_not_spend_a_pass(make_engine, calls):
    engine = make_engine(leaves=4)
    nodes = engine._summary_frontier_nodes()
    on_cached_merge = Mock()
    _seed(engine, nodes[:2])
    assert _run(engine, pass_budget=1, on_cached_merge=on_cached_merge) == (2, "summary_prefix_target_reached")
    assert [call["text"] for call in calls] == ["Source 2\n\n---\n\nSource 3"]
    assert [node.source_ids for node in engine._summary_frontier_nodes()] == [
        [node.node_id for node in nodes[:2]], [node.node_id for node in nodes[2:]],
    ]
    on_cached_merge.assert_called_once_with()
    on_cached_merge.reset_mock()
    assert _run(engine, on_cached_merge=on_cached_merge) == (0, "summary_prefix_target_reached")
    on_cached_merge.assert_not_called()


def test_switch_off_does_not_notify_cached_merge(make_engine, calls):
    engine = make_engine(enabled=False)
    _seed(engine, engine._summary_frontier_nodes())
    on_cached_merge = Mock()
    assert _run(engine, on_cached_merge=on_cached_merge) == (1, "summary_prefix_target_reached")
    assert len(calls) == 1
    on_cached_merge.assert_not_called()


def test_pre_leaf_cached_merge_preserves_the_reserved_leaf(make_engine, calls, monkeypatch):
    limit = _THRESHOLD_FULL_SWEEP_MAX_PASSES
    for enabled in (False, True):
        engine = make_engine(
            enabled=enabled, leaves=2 * limit, summary_prefix_target_tokens=TARGET,
            fresh_tail_count=2, leaf_chunk_tokens=400, context_threshold=0.001,
            l3_truncate_tokens=2, foreground_soft_seconds=0,
        )
        if enabled:
            _seed(engine, engine._summary_frontier_nodes()[:2])
        pre_leaf = []
        condense = engine._condense_before_leaves

        def capture(state, *args, **kwargs):
            result = condense(state, *args, **kwargs)
            pre_leaf.append((state.max_leaf_passes, len(calls)))
            return result

        monkeypatch.setattr(engine, "_condense_before_leaves", capture)
        calls.clear()
        view = _view()
        engine.ingest(view)
        engine.compress(view, current_tokens=engine.threshold_tokens + 1)
        sweep = engine.get_status()["threshold_full_sweep"]
        assert pre_leaf == [(1, limit - 1)]
        assert [call["depth"] for call in calls] == [1] * (limit - 1) + [0]
        assert sweep["leaf_passes"] == 1
        assert sweep["pre_leaf_condensation_passes"] == limit - 1 + enabled


def _sweep_state(engine, target=TARGET):
    return _CompressionState(
        threshold_full_sweep_active=True, max_leaf_passes=_THRESHOLD_FULL_SWEEP_MAX_PASSES,
        sweep_summary_prefix_before=engine._summary_frontier_tokens(), sweep_target_tokens=target,
        sweep_deadline=float("inf"), budget=SimpleNamespace(
            estimate=lambda _route: 0.0, step_deadline=float("inf"), usable_deadline=float("inf")),
    )


def test_post_drain_has_a_foreground_slot_after_cached_merges(make_engine, calls):
    engine = make_engine(leaves=6)
    nodes = engine._summary_frontier_nodes()
    _seed(engine, nodes[:2])
    state = _sweep_state(engine, target=4500)
    assert engine._condense_before_leaves(state) == ("next", None)
    assert state.pre_leaf_condensation_passes == leaf_prep.status()["published_merges"] == 1
    assert calls == []

    _seed(engine, nodes[2:4])
    state.leaf_passes = _THRESHOLD_FULL_SWEEP_MAX_PASSES - 1
    state.sweep_raw_drained = True
    state.sweep_target_tokens = TARGET
    assert engine._condense_after_leaves(state, None, Mock()) == ("next", None)
    assert state.condensation_passes == 2
    assert leaf_prep.status()["published_merges"] == 2  # One cached publication in each phase.
    assert [call["text"] for call in calls] == ["Source 4\n\n---\n\nSource 5"]


def test_pre_leaf_lock_charges_only_completed_foreground_merges(make_engine, calls, monkeypatch):
    engine = make_engine(leaves=6)
    nodes = engine._summary_frontier_nodes()
    _seed(engine, nodes[:2])
    state = _sweep_state(engine)
    add_node = engine._dag.add_node
    locked = sqlite3.OperationalError("database is locked")

    def publish(node, **kwargs):
        if node.source_ids == [source.node_id for source in nodes[4:]]:
            raise locked
        return add_node(node, **kwargs)

    monkeypatch.setattr(engine._dag, "add_node", publish)
    assert engine._condense_before_leaves(state) == ("return", state.working_messages)
    assert locked.lcm_completed_condensation_passes == state.pre_leaf_condensation_passes == 2
    assert leaf_prep.status()["published_merges"] == 1
    assert state.max_leaf_passes == _THRESHOLD_FULL_SWEEP_MAX_PASSES - 1
    assert [call["text"] for call in calls] == ["Source 2\n\n---\n\nSource 3", "Source 4\n\n---\n\nSource 5"]


def test_pre_leaf_counts_every_merge_in_reporting(make_engine, calls, monkeypatch, caplog):
    engine = make_engine(leaves=6)
    nodes = engine._summary_frontier_nodes()
    _seed(engine, nodes[:2])
    state = _sweep_state(engine)
    add_node = engine._dag.add_node

    def publish(node, **kwargs):
        if node.source_ids == [source.node_id for source in nodes[4:]]:
            raise RuntimeError("write failed")
        return add_node(node, **kwargs)

    monkeypatch.setattr(engine._dag, "add_node", publish)
    assert engine._condense_before_leaves(state) == ("next", None)
    sweep = engine.get_status()["threshold_full_sweep"]
    assert sweep["condensation_passes"] == sweep["total_passes"] == sweep["pre_leaf_condensation_passes"] == 2
    assert "condensation stopped after 2 pass(es)" in caplog.text
    assert len(calls) == 2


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
