"""#4025: an emergency cut leaves a stored prefix that a background leaf can cover (I2, I14)."""

import json
import threading
from copy import deepcopy

import pytest

from hermes_lcm import leaf_prep
from hermes_lcm.dag import SummaryNode
from hermes_lcm.survival_fit import survival_fit_notice
from tests import test_787_slice1_background_leaf_prep as prep_cases
from tests.test_787_slice1_background_leaf_prep import (
    _engine,
    _frontier,
    _leaf_sources,
    _turn_end,
    _view,
)
from tests.test_issue_581_582_store_complete_survival import _conflicted, _rows


_isolated, provider = prep_cases._isolated, prep_cases.provider


def _cut(engine, system=True):
    history = _view(72)[0 if system else 1:]
    engine.ingest(history)
    publish = engine._lifecycle.stage_compaction_publication
    _conflicted(engine)
    try:
        fitted = engine.compress(history, current_tokens=engine._survival_measure(history))
    finally:
        engine._lifecycle.stage_compaction_publication = publish
    assert fitted and fitted[-2:] == history[-2:] and len(fitted) < len(history)
    hidden = [row["store_id"] for row in _rows(engine) if row["role"] != "system"
              and row["content"] not in {m["content"] for m in fitted}]
    assert hidden and not _leaf_sources(engine)
    return history, fitted, hidden


@pytest.mark.parametrize("system", [False, True])
def test_hidden_prefix_publishes_off_turn_and_replays_once_after_restart(tmp_path, provider, system):
    engine = _engine(tmp_path)
    try:
        _, fitted, hidden = _cut(engine, system)
        original = deepcopy(fitted)
        before = _rows(engine)
        provider.calls.clear()
        _turn_end(engine, fitted, tokens_now=49000)
        assert [x for leaf in _leaf_sources(engine) for x in leaf] == hidden
        assert _frontier(engine) == engine._last_compacted_store_id == hidden[-1]
        assert provider.calls and set(provider.calls) == {"lcm-leaf-prep"}
        assert fitted == original and _rows(engine) == before
        # The notice follows the shown nodes. A publication alone has yet to put them on screen.
        if system:
            assert survival_fit_notice(engine, fitted, set()) in fitted[0]["content"]
        assert all(engine._dag.connection.execute(
            "SELECT 1 FROM summary_node_provenance WHERE node_id = ?", (node.node_id,)
        ).fetchone() for node in engine._dag.get_session_nodes("S"))
    finally:
        engine.shutdown()
    cold = _engine(tmp_path)
    try:
        cold.ingest(original)
        assert _rows(cold) == before
        assert _frontier(cold) == hidden[-1]
        assembled = cold._assemble_context(original[0] if system else None, original[int(system):])
        shown = {n.node_id for n in cold._dag.get_session_nodes("S")}
        assert shown and all(f"node {node})" in str(assembled) for node in shown)
        assert not survival_fit_notice(cold, original, shown)
        assert original[-1]["content"] in str(assembled) and original[-2]["content"] in str(assembled)
    finally:
        cold.shutdown()


@pytest.mark.parametrize("reason", ["visible", "unknown", "changed", "split", "turn", "compress", "new", "claimed"])
def test_worker_leaves_uncertain_prefix_alone(tmp_path, provider, reason):
    engine = _engine(tmp_path)
    prep = leaf_prep._LEAF_PREP
    release, started = threading.Event(), threading.Event()

    def hold():
        started.set()
        assert release.wait(10)

    try:
        history, fitted, hidden = _cut(engine)
        if reason in ("visible", "unknown"):
            restored = history if reason == "visible" else [*fitted, {"role": "user", "content": "unknown form"}]
            engine.last_prompt_tokens = 49000
            engine._prepare_leaves_after_turn(restored)
            assert prep.wait_idle(10) and not _leaf_sources(engine)
            return
        if reason == "split":
            # A result arriving later must not let the call publish by itself.
            call = dict(id="late", type="function", function=dict(name="f", arguments="{}"))
            engine._store.connection.execute("UPDATE messages SET tool_calls = ? WHERE store_id = ?",
                                             (json.dumps([call]), hidden[1]))
            engine._store.connection.commit()
        provider.hook = hold
        engine.last_prompt_tokens = 49000
        engine._prepare_leaves_after_turn(fitted)
        assert started.wait(10)
        if reason == "changed":
            engine._store.connection.execute("UPDATE messages SET content='edited' WHERE store_id=?", (hidden[0],))
            engine._store.connection.commit()
        if reason == "new":
            engine.on_session_end("S", fitted)
            engine.on_session_reset()
            engine.bind_session_state(session_id="N")
            engine.ingest(_view(2))
        if reason == "claimed":
            engine._dag.add_node(SummaryNode(session_id="S", source_ids=hidden[:2], summary="competitor"))
        if reason == "turn":
            prep.mark_turn("S", active=True)
        with leaf_prep.compress_in_flight(engine._config if reason == "compress" else None):
            release.set()
            assert prep.wait_idle(10)
            assert _leaf_sources(engine) == ([hidden[:2]] if reason == "claimed" else [])
            assert not engine._dag.get_session_nodes("N")
    finally:
        release.set()
        engine.shutdown()
        prep.mark_turn("S")


def test_two_chats_do_not_share_cut_or_frontier(tmp_path, provider):
    engines = [_engine(tmp_path / chat) for chat in ("one", "two")]
    prep = leaf_prep._LEAF_PREP
    try:
        views = [_cut(e, bool(i)) for i, e in enumerate(engines)]
        prep.mark_turn("other", active=True)
        for e, (_, fitted, _) in zip(engines, views):
            e.last_prompt_tokens = 49000
            e._prepare_leaves_after_turn(fitted)
        prep.mark_turn("other")
        assert prep.wait_idle(10)
        for e, (_, _, hidden) in zip(engines, views):
            assert [x for leaf in _leaf_sources(e) for x in leaf] == hidden
    finally:
        prep.mark_turn("other")
        for e in engines:
            e.shutdown()


def test_new_after_publication_preserves_rows_and_respects_reset_retention(tmp_path, provider):
    engine = _engine(tmp_path)
    try:
        _, fitted, hidden = _cut(engine, system=False)
        _turn_end(engine, fitted, tokens_now=49000)
        assert _frontier(engine) == hidden[-1]
        assert [x for leaf in _leaf_sources(engine) for x in leaf] == hidden
        stored = _rows(engine)
        engine.on_session_end("S", fitted)
        engine.on_session_reset()
        engine.bind_session_state(session_id="N")
        new = _view(3)[1:]
        engine.ingest(new)
        assert engine._session_id == "N"
        assert not engine._dag.get_session_nodes("N")
        assert [r["content"] for r in _rows(engine)] == [m["content"] for m in new]
        assert engine._store.get_session_messages("S", limit=100_000) == stored
        assert not _leaf_sources(engine)  # /new keeps depth two and above by default
    finally:
        engine.shutdown()
