"""#4095: a sweep hold has no summary call to cover an unnecessary cut."""

import pytest

from tests.test_787_slice1_background_leaf_prep import _engine, _view
from tests.test_787_slice1_background_leaf_prep import _isolated as _isolated
from tests.test_issue_671_stub_first_exit import STUB, tool_pair
from tests.test_issue_3448_long_turn import out_of_view, pairs


@pytest.mark.parametrize("system", [False, True])
def test_held_fit_uses_stored_tool_before_hiding_turns(tmp_path, _isolated, system):
    engine = _engine(tmp_path, large_output_externalization_enabled=True,
                     large_output_externalization_threshold_chars=1_000_000,
                     large_output_active_replay_stubbing_enabled=True)
    try:
        view = _view(47)[0 if system else 1:]
        view[1 + int(system):1 + int(system)] = tool_pair("old", "word " * 4800)
        fixed = 1000
        size = engine._survival_measure(view) + fixed
        assert engine._survival_ceiling() < size < engine.context_length
        engine.ingest(view)
        engine._start_sweep_budget_hold()
        result = engine.compress(view, current_tokens=size)
        assert engine.last_compression_noop_reason == "held"
        assert engine._survival_measure(result) + fixed <= engine._survival_ceiling()
        assert not out_of_view(engine, result)[0]
        assert result[2 + int(system)]["content"].startswith(STUB)
        assert pairs(result) == pairs(view) and result[-2:] == view[-2:]
    finally:
        engine.shutdown()


def test_held_fit_can_stop_at_the_last_covered_turn(tmp_path, _isolated):
    from hermes_lcm.dag import SummaryNode
    from tests.harness.engine import stored_rows

    engine = _engine(tmp_path)
    try:
        view = _view(52)
        engine.ingest(view)
        rows = [r for r in stored_rows(engine) if r["role"] != "system"]
        node = engine._dag.add_node(SummaryNode(session_id="S", summary="First two turns", source_ids=[
            r["store_id"] for r in rows[:4]]))
        engine._prepared_publication = engine._emission_binding()
        engine._start_sweep_budget_hold()
        result = engine.compress(view, current_tokens=engine._survival_measure(view))
        assert engine.last_compression_noop_reason == "held"
        assert engine._survival_measure(result) <= engine._survival_ceiling()
        assert str(result).count(f"node {node})]") == 1
        assert not out_of_view(engine, result)[0]
        assert result[-100:] == view[-100:]
    finally:
        engine.shutdown()


def test_held_attempts_are_saved_at_the_ceiling(tmp_path, _isolated):
    engine = _engine(tmp_path)
    try:
        engine._start_sweep_budget_hold()
        ceiling = engine._survival_ceiling()
        view = _view(50)
        engine.last_prompt_tokens = ceiling
        assert engine.should_compress(ceiling)
        assert engine.compress(view, current_tokens=ceiling) == view
        assert not engine.should_compress(ceiling)
        assert engine._automatic_compression_blocked()
        assert engine.should_compress(ceiling + 1)
        assert not engine._automatic_compression_blocked()
        assert not engine._automatic_compression_blocked(ignore_cooldown=True)
    finally:
        engine.shutdown()


@pytest.mark.parametrize("refusal", [True, False])
def test_held_replay_stores_the_same_system_prompt_once(tmp_path, _isolated, refusal):
    from tests.harness.engine import stored_rows

    engine = _engine(tmp_path)
    try:
        engine._start_sweep_budget_hold()
        for turns in (53, 54, 55):
            view = _view(turns)
            result = engine.compress(view, current_tokens=engine._survival_measure(view))
            assert engine.last_compression_noop_reason == "held"
            assert result[-2:] == view[-2:]
            if refusal:
                engine.record_rejected_compaction()
        rows = stored_rows(engine)
        assert [r["content"] for r in rows if r["role"] == "system"] == ["system prompt"]
        assert [r["content"] for r in rows] == [r["content"] for r in view]
    finally:
        engine.shutdown()
