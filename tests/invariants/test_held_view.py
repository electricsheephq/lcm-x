"""#4095: a sweep hold has no summary call to cover an unnecessary cut."""

import pytest

from tests.test_787_slice1_background_leaf_prep import PAD, _engine, _view
from tests.test_787_slice1_background_leaf_prep import _isolated as _isolated
from tests.test_787_slice1_background_leaf_prep import provider as provider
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


def test_a_smaller_window_retries_the_same_held_prompt(tmp_path, _isolated):
    engine = _engine(tmp_path)
    try:
        engine._start_sweep_budget_hold()
        size = engine._survival_ceiling()
        view = _view(50)
        assert engine.compress(view, current_tokens=size) == view
        engine.update_model("smaller", size + 500)
        assert engine.should_compress(size)
        assert not engine._automatic_compression_blocked()
    finally:
        engine.shutdown()


@pytest.mark.parametrize("system", [False, True])
def test_covered_turns_leave_room_for_the_next_turns(tmp_path, _isolated, system):
    from hermes_lcm.dag import SummaryNode
    from tests.harness.engine import stored_rows

    engine = _engine(tmp_path, background_leaf_prep_enabled=False)
    try:
        view = _view(47)[0 if system else 1:]
        engine.ingest(view)
        rows = [r for r in stored_rows(engine) if r["role"] != "system"]
        node = engine._dag.add_node(SummaryNode(session_id="S", summary="First turns",
                                                source_ids=[r["store_id"] for r in rows[:80]]))
        engine._prepared_publication = engine._emission_binding()
        engine._start_sweep_budget_hold()
        passes = 0
        for i in range(12):
            view += [{"role": "user", "content": f"new {i}{PAD}", "timestamp": 5000. + i},
                     {"role": "assistant", "content": f"ans {i}{PAD}", "timestamp": 5000.5 + i}]
            size = engine._survival_measure(view)
            if engine.should_compress(size):
                passes += 1
                old = view
                view = engine.compress(view, current_tokens=size)
                assert view[-2:] == old[-2:] and str(view).count(f"node {node})]") == 1
                assert not out_of_view(engine, view)[0]
        assert 1 <= passes <= 2
    finally:
        engine.shutdown()


def test_user_after_tool_result_stays_in_tool_turn_even_for_a_new_question_after_a_cutoff(tmp_path, _isolated):
    engine = _engine(tmp_path, background_leaf_prep_enabled=False)
    try:
        question = {"role": "user", "content": "check the files"}
        turn = [question, *tool_pair("read", "contents")]
        answer = {"role": "assistant", "content": "all checked"}
        followup = {"role": "user", "content": "what changed?"}
        assert not engine._in_tool_turn([question])
        assert not engine._in_tool_turn([*turn, answer, followup])
        assert engine._in_tool_turn([*turn, {"role": "user", "content": "background job done"}])
        assert engine._in_tool_turn([*turn, followup])
    finally:
        engine.shutdown()


@pytest.mark.parametrize("old,words,step", [(8, 3500, 2400), (12, 2300, 2400), (6, 4800, 1600),
                                            (12, 2300, 1200), (20, 1500, 3000)])
def test_held_tool_turn_finishes_with_three_attempts(tmp_path, _isolated, provider, old, words, step):
    provider.result = TimeoutError("timed out")
    engine = _engine(tmp_path, background_leaf_prep_enabled=False, large_output_externalization_enabled=True,
                     large_output_externalization_threshold_chars=12_000,
                     large_output_active_replay_stubbing_enabled=True)
    try:
        view = _view(4)
        for i in range(old):
            view += [{"role": "user", "content": f"question {i}", "timestamp": 100. + i}]
            view += tool_pair(f"o{i}", f"o{i} " + "word " * words)
            view += [{"role": "assistant", "content": f"answer {i}", "timestamp": 100.5 + i}]
        question = {"role": "user", "content": "do the long job", "timestamp": 900.}
        view.append(question)
        engine.ingest(view)
        engine._start_sweep_budget_hold()
        attempts = 0
        for i in range(30):
            view = view + tool_pair(f"s{i}", f"s{i} " + "word " * step)
            size = engine._survival_measure(view) + 1000
            if attempts < 3 and engine.should_compress(size) and not engine._automatic_compression_blocked():
                attempts += 1
                view = engine.compress(view, current_tokens=size)
                size = engine._survival_measure(view) + 1000
            if size > engine.context_length:
                assert attempts < 3, f"no attempt left at step {i}"
                attempts += 1
                view = engine.compress(view, current_tokens=size, bypass_cooldown=True)
                size = engine._survival_measure(view) + 1000
            calls, results = pairs(view)
            assert size <= engine.context_length and question in view and calls == results
            engine.last_prompt_tokens = size
            if size < engine.threshold_tokens:
                attempts = 0
    finally:
        engine.shutdown()
