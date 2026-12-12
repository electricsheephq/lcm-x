"""Exercise preserved context through off-turn preparation and fenced publication."""

from contextlib import ExitStack
from itertools import count

import pytest

from hermes_lcm import leaf_prep, tokens
from hermes_lcm.reconcile import (
    _PRESERVED_OBJECTIVE_CONTEXT_PREFIX,
    _PRESERVED_TODO_CONTEXT_PREFIX,
)
from tests.test_787_slice1_background_leaf_prep import (
    SUMMARY,
    _crossing_view,
    _engine,
    _frontier,
    _leaf_sources,
    _view,
)
from tests.test_787_slice1_background_leaf_prep import _isolated as _isolated
from tests.test_787_slice1_background_leaf_prep import provider as provider

OBJECTIVE = _PRESERVED_OBJECTIVE_CONTEXT_PREFIX
TASK_LIST = _PRESERVED_TODO_CONTEXT_PREFIX
INTERIOR = {8: OBJECTIVE, 20: TASK_LIST}


@pytest.fixture
def seed(tmp_path, _isolated):
    instance_ids = count()
    with ExitStack() as engines:

        def make(markers, *, prep=True, crossing=False):
            engine = _engine(
                tmp_path / str(next(instance_ids)),
                depth_target_ratio=0.45,
                leaf_chunk_tokens=2200,
                embeddings_enabled=False,
                background_leaf_prep_enabled=prep,
                background_leaf_prep_max_calls=10,
            )
            engines.callback(engine.shutdown)
            view = _crossing_view(engine) if crossing else _view(48)
            engine.ingest(view)
            # Ingest skips generated scaffold. Seed it as an already-stored row.
            conn = engine._store.connection
            for store_id, prefix in markers.items():
                row = view[store_id - 1]
                assert row["role"] == "user"
                row["content"] = f"{prefix}\n{row['content']}"
                conn.execute(
                    "UPDATE messages SET content = ? WHERE store_id = ?",
                    (row["content"], store_id),
                )
            conn.commit()
            return engine, view

        yield make


def _prepare(engine, view):
    engine.last_prompt_tokens = tokens.count_messages_tokens(view)
    engine._prepare_leaves_after_turn(view)
    assert leaf_prep._LEAF_PREP.wait_idle(10)
    return leaf_prep.ready_chain(engine._store.db_path, "conv", 0)


def _compress(engine, view, omitted, monkeypatch):
    conn = engine._store.connection
    before = conn.execute("SELECT * FROM messages ORDER BY store_id").fetchall()
    published = []
    publish = engine._publish_leaf_node

    def record(node, **kwargs):
        publish(node, **kwargs)
        published.append(
            (
                node.source_ids,
                kwargs["publication_excluded_store_ids"],
                kwargs["before_publication"] is not None,
            )
        )

    host = [
        message for store_id, message in enumerate(view, 1) if store_id not in omitted
    ]
    prompt_tokens = tokens.count_messages_tokens(host)
    assert prompt_tokens > engine.threshold_tokens
    with monkeypatch.context() as patch:
        patch.setattr(engine, "_publish_leaf_node", record)
        result = engine.compress(host, current_tokens=prompt_tokens)

    assert conn.execute("SELECT * FROM messages ORDER BY store_id").fetchall() == before
    assert [row["content"] for row in result[-2:]] == [
        row["content"] for row in host[-2:]
    ]
    assert published
    frontier = 0
    for sources, excluded, _ in published:
        accounted = sorted(sources + excluded)
        assert accounted == list(range(frontier + 1, accounted[-1] + 1))
        frontier = accounted[-1]
    assert frontier == _frontier(engine)
    sources = [sources for sources, _, _ in published]
    assert sorted(sources) == sorted(_leaf_sources(engine))
    excluded = {sid for _, ids, _ in published for sid in ids}
    return sum(prepared for _, _, prepared in published), frontier, sources, excluded


@pytest.mark.parametrize(
    "omitted, expected_promoted",
    [((), 10), ((6, 7), 1), ((8, 9), 1), ((8,), 10)],
    ids=["full", "shifted", "hidden", "hidden-exact-match"],
)
def test_prepares_interior_markers_and_revalidates_host_view(
    seed,
    provider,
    _isolated,
    monkeypatch,
    omitted,
    expected_promoted,
):
    control, control_view = seed(INTERIOR, prep=False, crossing=not omitted)
    _, control_frontier, control_sources, control_excluded = _compress(
        control, control_view, omitted, monkeypatch
    )
    engine, view = seed(INTERIOR, crossing=not omitted)
    prompts = []

    def summarize(prompt):
        prompts.append(prompt)
        return SUMMARY

    provider.result = summarize
    chain = _prepare(engine, view)
    worker_prompts = prompts[:]
    foreground_calls = provider.on("MainThread")
    promoted, frontier, sources, excluded = _compress(
        engine, view, omitted, monkeypatch
    )
    # The omitted views stop at ordinary low water before the foreground depth target.
    if omitted:
        assert (
            engine._last_threshold_full_sweep["stop_reason"]
            == "prepared_leaves_promoted"
        )
    assert (len(chain), promoted) == (10, expected_promoted)
    assert sources == control_sources[: len(sources)]
    assert sources[:promoted] == [
        list(leaf.covered_store_ids) for leaf in chain[:promoted]
    ]
    assert provider.on("lcm-leaf-prep") == len(chain) <= 16
    for store_id, prefix in INTERIOR.items():
        index = next(
            i for i, leaf in enumerate(chain) if store_id in leaf.covered_store_ids
        )
        assert chain[index].covered_store_ids[0] != store_id
        assert prefix in worker_prompts[index]
    if expected_promoted < len(chain):
        assert _isolated.counters["rejected_host_unit_split"] == len(chain) - promoted
        assert provider.on("MainThread") > foreground_calls
        assert (8 in excluded) == (8 not in omitted)
        assert any(8 in chunk for chunk in sources) == (8 in omitted)
    else:
        assert not any(_isolated.status()["rejected"].values())
        assert provider.on("MainThread") == foreground_calls
        assert excluded == control_excluded
        assert frontier == chain[promoted - 1].covered_store_ids[-1]
        if not omitted:
            assert (frontier, sources, excluded) == (
                control_frontier,
                control_sources,
                control_excluded,
            )


@pytest.mark.parametrize("hidden", [False, True], ids=["visible", "hidden"])
def test_stops_before_preserved_leaf_head(
    seed, provider, _isolated, monkeypatch, hidden
):
    for markers, expected in [
        ({2: OBJECTIVE}, []),
        ({8: OBJECTIVE, 10: TASK_LIST}, [(2, 3, 4, 5), (6, 7, 8, 9)]),
    ]:
        marker = max(markers)
        omitted = (marker,) if hidden else ()
        control, control_view = seed(markers, prep=False)
        _, control_frontier, control_sources, control_excluded = _compress(
            control, control_view, omitted, monkeypatch
        )
        engine, view = seed(markers)
        chain = _prepare(engine, view)
        promoted, frontier, sources, excluded = _compress(
            engine, view, omitted, monkeypatch
        )
        assert [leaf.covered_store_ids for leaf in chain] == expected
        assert promoted == len(expected)
        assert sources[:promoted] == [list(ids) for ids in expected]
        if expected:
            # After the prepared prefix, foreground work ends at ordinary low water.
            assert (
                engine._last_threshold_full_sweep["stop_reason"]
                == "prepared_leaves_promoted"
            )
            assert sources == control_sources[: len(sources)]
            assert frontier >= marker
            assert any(marker in chunk for chunk in sources) == hidden
        else:
            assert frontier == control_frontier
            assert sources == control_sources
        assert excluded == control_excluded
        assert (marker in excluded) == (not hidden)
    assert not any(_isolated.status()["rejected"].values())


def test_changed_covered_marker_is_rejected_by_digest(
    seed, provider, _isolated, monkeypatch
):
    engine, view = seed(INTERIOR)
    chain = _prepare(engine, view)
    view[7]["content"] = view[7]["content"].replace("alpha", "omega", 1)
    conn = engine._store.connection
    conn.execute(
        "UPDATE messages SET content = ? WHERE store_id = 8", (view[7]["content"],)
    )
    conn.commit()
    promoted, _, sources, _ = _compress(engine, view, (), monkeypatch)
    assert _isolated.counters["rejected_coverage_digest_mismatch"] == 9
    assert len(chain) == 10 and 8 in chain[1].covered_store_ids
    assert promoted == 1 and [6, 7, 8, 9] in sources


def test_plain_backlog_matches_foreground(seed, provider, _isolated, monkeypatch):
    control, control_view = seed({}, prep=False)
    _, control_frontier, control_sources, control_excluded = _compress(
        control, control_view, (), monkeypatch
    )
    engine, view = seed({})
    chain = _prepare(engine, view)
    calls_before = provider.on("MainThread")
    promoted, frontier, sources, excluded = _compress(engine, view, (), monkeypatch)
    assert len(chain) == promoted == provider.on("lcm-leaf-prep") == 10
    # The prepared prefix reaches ordinary low water before the foreground depth target.
    assert (
        engine._last_threshold_full_sweep["stop_reason"] == "prepared_leaves_promoted"
    )
    assert provider.on("MainThread") == calls_before
    assert (
        sources
        == control_sources[:promoted]
        == [list(leaf.covered_store_ids) for leaf in chain]
    )
    assert frontier == sources[-1][-1] < control_frontier
    assert excluded == control_excluded
    assert not any(_isolated.status()["rejected"].values())
