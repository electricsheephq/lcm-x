"""A held pass may need the reserve, but it must not hide uncovered turns just to refill it."""

import threading

import pytest

from hermes_lcm import escalation, tokens
from tests.test_787_slice1_background_leaf_prep import SUMMARY, WINDOW, _crossing_view, _engine, _view
from tests.test_787_slice1_background_leaf_prep import _isolated as _isolated
from tests.test_issue_605_foreground_budget import clock as clock


def _check_held_view(engine, system):
    view = _view(54)[0 if system else 1:]
    size = engine._survival_measure(view)
    assert engine._survival_ceiling() < size < WINDOW
    engine.ingest(view)
    result = engine.compress(view, current_tokens=size)
    assert engine._last_compression_noop_reason == "held"
    assert not engine._summary_frontier_nodes()
    assert len(result) == len(view)
    assert [row["content"] for row in result] == [row["content"] for row in view]


@pytest.mark.parametrize("system", [False, True])
def test_running_preparation_leaves_the_first_call_its_full_budget(tmp_path, monkeypatch, clock, _isolated, system):
    engine = _engine(tmp_path, background_leaf_prep_max_calls=1)
    started, release = threading.Event(), threading.Event()
    calls = []

    def provider(*args, timeout, **kwargs):
        if threading.current_thread() is _isolated._worker:
            started.set()
            return SUMMARY if release.wait(5) else ""
        calls.append((timeout, _isolated._running))
        # The worker finishes 100 seconds into the foreground call. Only one clock advances.
        clock.offset += 100
        release.set()
        clock.offset += timeout - 100
        raise TimeoutError("provider timed out")

    monkeypatch.setattr(escalation, "_invoke_summary_llm", provider)
    try:
        view = _crossing_view(engine)[0 if system else 1:]
        engine.ingest(view)
        engine.last_prompt_tokens = tokens.count_messages_tokens(view)
        engine._prepare_leaves_after_turn(view)
        assert started.wait(10)
        engine.compress(view, current_tokens=engine.last_prompt_tokens)
        assert calls == [(pytest.approx(115, abs=1), True)]
        assert engine._sweep_budget_hold_turn_paced
        _check_held_view(engine, system)
        assert len(calls) == 1
        engine.note_turn_complete()
        assert not engine._sweep_budget_hold_active()
    finally:
        release.set()
        _isolated.wait_idle(10)
        engine.shutdown()


@pytest.mark.parametrize("system", [False, True])
def test_first_call_cut_short_keeps_uncovered_turns_during_the_hold(tmp_path, monkeypatch, clock, _isolated, system):
    engine = _engine(tmp_path)
    calls = []
    create = engine._new_foreground_budget

    def late_start():
        budget = create()
        clock.offset += 80  # Other members advanced the shared clock before the first call.
        return budget

    def provider(*args, timeout, **kwargs):
        calls.append(timeout)
        clock.offset += timeout
        raise TimeoutError("provider timed out")

    monkeypatch.setattr(escalation, "_invoke_summary_llm", provider)
    try:
        view = _crossing_view(engine)[0 if system else 1:]
        engine.ingest(view)
        with monkeypatch.context() as patch:
            patch.setattr(engine, "_new_foreground_budget", late_start)
            engine.compress(view, current_tokens=tokens.count_messages_tokens(view))
        assert calls == [pytest.approx(35, abs=1)]
        engine.note_turn_complete()
        assert engine._sweep_budget_hold_active()
        _check_held_view(engine, system)
        assert len(calls) == 1
    finally:
        engine.shutdown()
