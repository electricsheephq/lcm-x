"""#2842(b): distinguish the after-pass estimate from the next provider count."""

import logging

import pytest

from hermes_lcm.command import handle_lcm_command
from hermes_lcm.tokens import count_messages_tokens
from tests.test_depth_target_ratio import _sweep_engine, _view
from tests.test_depth_target_ratio import make_engine as make_engine
from tests.test_depth_target_ratio import summaries as summaries
from tests.test_issue_457_resume_controls import _HostCancel

PROVIDER_COUNT = "provider_prompt_tokens_next_request"
AFTER_PASS_LOG = "LCM after-pass prompt:"
DEPTH_MISSED_LOG = "LCM depth target missed:"


def _compress(engine, view):
    engine.compress(view, current_tokens=count_messages_tokens(view) + 1_800)
    return engine._last_threshold_full_sweep


@pytest.fixture
def depth_pass(make_engine, summaries, caplog):
    caplog.set_level(logging.INFO, logger="hermes_lcm")
    view = _view()
    engine = _sweep_engine(make_engine, view, depth_target_ratio=0.008)
    sweep = _compress(engine, view)
    assert sweep["depth_target_met"] is False
    return engine, sweep


def _log_lines(caplog, prefix):
    records = caplog.get_records("setup") + caplog.records
    return [record.message for record in records if record.message.startswith(prefix)]


def test_a_missed_depth_target_labels_estimate(depth_pass, caplog):
    _, sweep = depth_pass
    assert _log_lines(caplog, DEPTH_MISSED_LOG) == [
        f"{DEPTH_MISSED_LOG} target={sweep['depth_target_tokens']} "
        f"whole_prompt_after={sweep['whole_prompt_tokens_after']} "
        f"leaves={sweep['leaf_passes']} reason={sweep['stop_reason']} figure=estimate"
    ]
    assert sweep[PROVIDER_COUNT] is None


def test_b_next_main_usage_fills_the_sweep_and_logs_once(depth_pass, caplog):
    engine, sweep = depth_pass
    engine.update_from_response({"prompt_tokens": 650})
    engine.update_from_response({"prompt_tokens": 700})

    assert engine.get_status()["threshold_full_sweep"].get(PROVIDER_COUNT) == 650
    assert _log_lines(caplog, AFTER_PASS_LOG) == [
        f"{AFTER_PASS_LOG} provider_prompt_tokens=650 "
        f"whole_prompt_after_estimate={sweep['whole_prompt_tokens_after']} "
        f"depth_target={sweep['depth_target_tokens']}"
    ]
    assert engine._pending_after_pass_prompt is None


@pytest.mark.parametrize("usage", [{}, {"prompt_tokens": 0}], ids=["missing", "zero"])
def test_c_no_positive_usage_keeps_the_marker_pending(depth_pass, caplog, usage):
    engine, sweep = depth_pass
    pending = getattr(engine, "_pending_after_pass_prompt", None)
    engine.update_from_response(usage)

    assert pending is not None and engine._pending_after_pass_prompt is pending
    assert sweep[PROVIDER_COUNT] is None
    assert not _log_lines(caplog, AFTER_PASS_LOG)


def test_d_stateless_usage_leaves_the_sweep_pending(depth_pass, caplog):
    engine, sweep = depth_pass
    engine._mark_thread_context_stateless("child")
    try:
        engine.update_from_response({"prompt_tokens": 650})
        assert engine._auxiliary_last_prompt_tokens["child"] == 650
    finally:
        engine._clear_thread_context_stateless("child")

    assert sweep[PROVIDER_COUNT] is None
    assert not _log_lines(caplog, AFTER_PASS_LOG)
    engine.update_from_response({"prompt_tokens": 700})
    assert sweep[PROVIDER_COUNT] == 700


def test_e_second_pass_gets_the_count(depth_pass):
    engine, first_sweep = depth_pass
    second_sweep = _compress(engine, _view(turns=6))
    assert second_sweep is not first_sweep

    engine.update_from_response({"prompt_tokens": 650})

    assert second_sweep.get(PROVIDER_COUNT) == 650
    assert first_sweep[PROVIDER_COUNT] is None


def test_e_equal_but_replaced_sweep_drops_the_marker(depth_pass, caplog, monkeypatch):
    engine, sweep = depth_pass
    replacement = sweep.copy()
    monkeypatch.setattr(engine, "_last_threshold_full_sweep", replacement)

    engine.update_from_response({"prompt_tokens": 650})

    assert sweep[PROVIDER_COUNT] is None
    assert replacement[PROVIDER_COUNT] is None
    assert engine._pending_after_pass_prompt is None
    assert not _log_lines(caplog, AFTER_PASS_LOG)


def test_f_depth_disabled_has_no_after_pass_observation(make_engine, summaries, caplog):
    caplog.set_level(logging.INFO, logger="hermes_lcm")
    view = _view()
    engine = _sweep_engine(make_engine, view, depth_target_ratio=0.0)
    sweep = _compress(engine, view)
    engine.update_from_response({"prompt_tokens": 650})

    assert PROVIDER_COUNT not in sweep
    assert getattr(engine, "_pending_after_pass_prompt", None) is None
    assert not _log_lines(caplog, DEPTH_MISSED_LOG)
    assert not _log_lines(caplog, AFTER_PASS_LOG)


@pytest.mark.parametrize("reset", ["on_session_reset", "_reset_profile_runtime_state"], ids=["session", "profile"])
def test_g_reset_drops_the_marker(depth_pass, caplog, reset):
    engine, sweep = depth_pass
    assert getattr(engine, "_pending_after_pass_prompt", None) is not None
    getattr(engine, reset)()
    engine.update_from_response({"prompt_tokens": 650})

    assert engine._pending_after_pass_prompt is None
    assert sweep[PROVIDER_COUNT] is None
    assert not _log_lines(caplog, AFTER_PASS_LOG)


def test_h_doctor_shows_pending_then_provider_count(depth_pass):
    engine, sweep = depth_pass
    prefix = f"- after_pass_prompt: estimate={sweep['whole_prompt_tokens_after']} provider_next_request="
    assert f"{prefix}pending" in handle_lcm_command("doctor", engine).splitlines()

    engine.update_from_response({"prompt_tokens": 650})

    assert f"{prefix}650" in handle_lcm_command("doctor", engine).splitlines()


def test_i_below_threshold_pass_cancels_the_previous_observation(depth_pass, caplog):
    engine, sweep = depth_pass
    estimate = sweep["whole_prompt_tokens_after"]
    calls = engine._compress_calls
    engine.compress(_view(), current_tokens=engine.threshold_tokens - 1)
    assert engine._compress_calls == calls + 1
    assert engine._last_threshold_full_sweep is sweep

    engine.update_from_response({"prompt_tokens": 650})

    assert sweep[PROVIDER_COUNT] is None
    assert not _log_lines(caplog, AFTER_PASS_LOG)
    assert (f"- after_pass_prompt: estimate={estimate} provider_next_request=unavailable"
            in handle_lcm_command("doctor", engine).splitlines())


def test_ii_conversation_change_cancels_the_previous_observation(depth_pass, caplog):
    engine, sweep = depth_pass
    session_id = engine._session_id
    next_conversation = engine._conversation_id + "-next"
    engine.on_session_start(session_id, conversation_id=next_conversation)

    assert engine._session_id == session_id
    assert engine._conversation_id == next_conversation
    assert engine._pending_after_pass_prompt is None
    engine.update_from_response({"prompt_tokens": 650})
    assert sweep[PROVIDER_COUNT] is None
    assert not _log_lines(caplog, AFTER_PASS_LOG)


def test_iii_doctor_shows_unavailable_after_session_reset(depth_pass):
    engine, sweep = depth_pass
    engine.on_session_reset()

    estimate = sweep["whole_prompt_tokens_after"]
    assert (f"- after_pass_prompt: estimate={estimate} provider_next_request=unavailable"
            in handle_lcm_command("doctor", engine).splitlines())


def test_iv_doctor_omits_observation_when_depth_pass_raises(make_engine, monkeypatch):
    view = _view()
    engine = _sweep_engine(make_engine, view, depth_target_ratio=0.008)

    def cancel_summary(**kwargs):
        raise _HostCancel()

    monkeypatch.setattr("hermes_lcm.engine.summarize_with_escalation", cancel_summary)
    with pytest.raises(_HostCancel):
        _compress(engine, view)

    sweep = engine._last_threshold_full_sweep
    assert "whole_prompt_tokens_after" in sweep
    assert PROVIDER_COUNT not in sweep
    assert "after_pass_prompt:" not in handle_lcm_command("doctor", engine)
