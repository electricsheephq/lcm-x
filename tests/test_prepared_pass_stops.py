"""#3439: with leaves and merges prepared between turns and a depth target, a pass doesn't wait for the model."""

import pytest

from hermes_lcm import compaction, leaf_prep, tokens
from tests.test_787_slice1_background_leaf_prep import _crossing_view, _frontier
from tests.test_787_slice1_background_leaf_prep import _isolated as _isolated
from tests.test_787_slice1_background_leaf_prep import provider as provider
from tests.test_prepared_merges_pass_side import _seed
from tests.test_promote_before_condensation import _prepare, _trace
from tests.test_promote_before_condensation import clock as clock
from tests.test_promote_before_condensation import sweep as sweep

ON = dict(background_merge_prep_enabled=True, depth_target_ratio=0.3, proactive_recall_enabled=False)


def _set_target(engine, times):
    """The summary block's target, so that the six old summaries are this many times as large."""
    engine._config.summary_prefix_target_tokens = max(1, int(engine._summary_frontier_tokens() / times))


def _rows(engine):
    return engine._store.connection.execute(
        "SELECT store_id, session_id, conversation_id, role, content, tool_calls, tool_call_id FROM messages ORDER BY store_id"
    ).fetchall()


def _compress(engine, view):
    return engine.compress(view, current_tokens=tokens.count_messages_tokens(view))


@pytest.fixture
def ready(sweep, monkeypatch, provider, clock):
    def make(leaves=7, times=1.5, prepared=None, **settings):
        engine = sweep(leaves=leaves, **{**ON, **settings})
        _set_target(engine, times)
        view = _crossing_view(engine)
        monkeypatch.setattr(leaf_prep, "_plan_merges", lambda *_: ())  # merges are seeded by the tests that need them
        chain = _prepare(engine, view, leaves if prepared is None else prepared)
        return engine, view, chain, _trace(monkeypatch, provider, clock, seconds=0)
    return make


def test_a_pass_with_prepared_leaves_ends_without_a_call(ready, caplog):
    engine, view, chain, events = ready(leaves=8)
    call = {"id": "tail-call", "type": "function", "function": {"name": "read", "arguments": "{}"}}
    view[-1:-1] = [{"role": "assistant", "content": "", "tool_calls": [call]},
                   {"role": "tool", "content": "fixture result", "tool_call_id": call["id"]}]
    engine.ingest(view)
    before = _rows(engine)
    ids = {row[4]: row[0] for row in before if row[4]}

    result = _compress(engine, view)

    assert events == ["promote"] * len(chain)
    assert _rows(engine) == before
    covered = {row_id for leaf in chain for row_id in leaf.covered_store_ids}
    kept = [(row["role"], row["content"]) for row in view[1:] if ids.get(row["content"]) not in covered]
    assert [(row["role"], row["content"]) for row in result][-len(kept):] == kept
    assert result[-3]["tool_calls"] == [call] and result[-2]["tool_call_id"] == call["id"]
    status = engine._last_threshold_full_sweep
    line = leaf_prep.levels(engine.threshold_tokens, engine.context_length, engine._working_leaf_chunk_tokens(0))[1]
    assert status["stop_reason"] == "prepared_leaves_promoted" and status["status"] == "completed"
    assert status["depth_target_met"] is False and status["prepared_stop_line_tokens"] == line
    assert status["depth_target_tokens"] < tokens.count_messages_tokens(result) <= line
    assert not engine.should_compress(prompt_tokens=tokens.count_messages_tokens(result))
    assert f"low_water={int(line)} at_low_water=True" in caplog.text
    assert "LCM compaction ended on prepared summaries" in caplog.text and "depth target missed" not in caplog.text


@pytest.mark.parametrize("off", [
    {"background_merge_prep_enabled": False}, {"depth_target_ratio": 0.0}, {"background_leaf_prep_enabled": False}, {},
], ids=["no-merge-prep", "no-depth-target", "no-leaf-prep", "nothing-prepared"])
def test_the_rule_changes_nothing_elsewhere(sweep, monkeypatch, provider, clock, off):
    """The same chat with the rule and without it: calls, list, stored rows and summaries, status."""
    seen = []
    for rule in (True, False):
        clock.offset = 0
        engine = sweep(leaves=7, **{**ON, **off})
        _set_target(engine, 1.5)
        view = _crossing_view(engine)
        if off:
            engine.last_prompt_tokens = 55_000
            engine.ingest(view)
            engine._prepare_leaves_after_turn(view)
            assert leaf_prep._LEAF_PREP.wait_idle(30)
        else:
            engine.ingest(view)
        with monkeypatch.context() as patch:
            if not rule:
                patch.setattr(engine, "_prepared_work_is_enough", lambda *_, **__: False)
                patch.setattr(engine, "_prepared_sweep_condensation_group", lambda: [])
            events = _trace(patch, provider, clock, seconds=1)
            result = _compress(engine, view)
        nodes = [(node.node_id, node.depth, node.summary, node.source_ids) for node in engine._summary_frontier_nodes()]
        status = {key: value for key, value in engine._last_threshold_full_sweep.items() if key != "duration_ms"}
        seen.append({"calls": list(events), "list": result, "rows": [tuple(row) for row in _rows(engine)], "summaries": nodes,
                     "status": status})
    assert seen[0] == seen[1]
    assert {"leaf", "condense"} & set(seen[0]["calls"]) or off == {"depth_target_ratio": 0.0}


@pytest.mark.parametrize(("times", "merged"), [(1.5, False), (6, True)])
def test_a_due_merge_waits_only_while_the_block_is_small(ready, times, merged):
    engine, view, chain, events = ready(times=times)
    _compress(engine, view)
    assert events[:len(chain)] == ["promote"] * len(chain)
    assert ("condense" in events) is merged and "leaf" not in events
    frontier, target = engine._summary_frontier_tokens(), engine._summary_sweep_target_tokens()
    assert frontier > target if not merged else frontier <= compaction._DUE_MERGE_WAITS_BELOW * target
    if not merged:
        assert engine._last_threshold_full_sweep["stop_reason"] == "prepared_leaves_promoted"


def test_with_one_prepared_leaf_the_pass_goes_on_to_the_stop_line_only(ready):
    engine, view, chain, events = ready(leaves=1, times=0.9)
    _compress(engine, view)
    calls = events.count("leaf")
    assert events[0] == "promote" and calls and "condense" not in events
    status = engine._last_threshold_full_sweep
    assert status["stop_reason"] == "prepared_leaves_promoted" and status["leaf_passes"] == calls + 1
    assert status["whole_prompt_tokens_after"] <= status["prepared_stop_line_tokens"]


def test_prepared_merges_are_used_and_bring_the_pass_under_the_line(ready):
    """Three leaves alone leave the prompt above the line; the two merges behind them close the gap."""
    engine, view, chain, events = ready(leaves=3)
    nodes = engine._summary_frontier_nodes()
    _seed(engine, nodes[:2])
    _seed(engine, nodes[4:6])  # not the next one in line
    _compress(engine, view)
    assert events[:3] == ["promote"] * 3 and "condense" not in events
    assert leaf_prep.status()["published_merges"] == 2


def test_a_time_stop_keeps_its_own_reason(ready, monkeypatch, clock):
    engine, view, chain, events = ready(leaves=8)
    publish = leaf_prep.promoted

    def slow(*args):
        publish(*args)
        if len(events) == 7:
            clock.offset = 211

    monkeypatch.setattr(leaf_prep, "promoted", slow)
    _compress(engine, view)
    assert events == ["promote"] * 7
    status = engine._last_threshold_full_sweep
    assert (status["stop_reason"], status["status"]) == ("time_budget_exhausted", "partial")
    assert leaf_prep.ready_chain(engine._store.db_path, "conv", _frontier(engine)) == chain[7:]


@pytest.mark.parametrize("how", ["force", "topic"])
def test_the_rule_is_for_automatic_compactions(ready, how):
    engine, view, chain, events = ready()
    size = tokens.count_messages_tokens(view)
    engine.compress(view, current_tokens=size, **({"force": True} if how == "force" else {"focus_topic": "the plan"}))
    assert "prepared_stop_line_tokens" not in engine._last_threshold_full_sweep
    assert how == "force" or {"leaf", "condense"} & set(events)
