"""#2924 Step A: deadline yields preserve committed ingest (I1, I2, I11)."""

import hashlib
import os
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from hermes_lcm import compaction as compaction_module
from hermes_lcm import engine as engine_module
from hermes_lcm.config import LCMConfig
from tests.harness import engine_context, pin_char_counter, stored_rows
from tests.test_issue_2863_host_contract import Host, ModelClock
from tests.test_issue_581_582_store_complete_survival import _turn


@pytest.fixture
def engine(tmp_path, monkeypatch):
    pin_char_counter(monkeypatch)
    monkeypatch.setattr(engine_module, "summarize_with_escalation", lambda **_: (
        "Earlier turns.\nExpand for details about: synthetic turns", 1))
    with engine_context(
        tmp_path, window=200_000, conversation_id="C", context_threshold=0.001,
        fresh_tail_count=2, leaf_chunk_tokens=400, summary_model="probe",
        embeddings_enabled=False, threshold_full_sweep_enabled=True,
    ) as eng:
        yield eng


@pytest.fixture
def view():
    return [row for i in range(8) for row in _turn(f"T{i}", 100.0 + i, tool=i == 0)]


@pytest.fixture
def host_dispatch(engine, monkeypatch):
    generation = ContextVar("hermes_compressor_attempt_generation", default=None)
    monkeypatch.setitem(sys.modules, "agent.conversation_compression",
                        SimpleNamespace(_COMPRESSOR_ATTEMPT_GENERATION=generation))

    @contextmanager
    def dispatch(trigger):
        attempt = getattr(engine, "_compression_attempt_generation", 0) + 1
        engine._compression_attempt_generation = attempt
        engine._compression_telemetry_seed = {"trigger_source": trigger}
        engine._compression_cancelled_check_owner = attempt
        engine._compression_working_attempt_generation = attempt
        token = generation.set(attempt)
        try:
            yield
        finally:
            generation.reset(token)
            engine._compression_cancelled_check_owner = None

    return dispatch


def test_t1_slow_ingest_yields_after_commit(engine, view, monkeypatch, caplog, host_dispatch):
    engine._config.foreground_hard_seconds = 2
    view[0]["content"] += "\ud800"  # The canonical view is a different list.
    ingest = engine._ingest_messages
    now = 100.0

    def slow(*args, **kwargs):
        nonlocal now
        result = ingest(*args, **kwargs)
        now += 3
        return result

    monkeypatch.setattr(engine, "_ingest_messages", slow)
    sweep = Mock(wraps=engine._prepare_compression_sweep)
    monkeypatch.setattr(engine, "_prepare_compression_sweep", sweep)
    before = deepcopy(view)
    with monkeypatch.context() as patch, caplog.at_level("INFO", logger="hermes_lcm.compaction"):
        patch.setattr(compaction_module.time, "monotonic", lambda: now)
        with host_dispatch("pre_api"):
            result = engine.compress(view, current_tokens=8000)
    assert engine.last_compression_status == "deadline_yield"
    assert result is view and view == before
    sweep.assert_not_called()
    assert engine._ingest_cursor == len(view)
    assert engine._foreground_budget is None
    assert sum("check=after_ingest" in line for line in caplog.messages) == 1


def _late_ingest(engine, monkeypatch):
    clock = ModelClock(monkeypatch)
    ingest = engine._ingest_messages

    def slow(*args, **kwargs):
        result = ingest(*args, **kwargs)
        clock.offset += 121
        return result

    monkeypatch.setattr(engine, "_ingest_messages", slow)
    return clock


@pytest.mark.parametrize("trigger", ["post_tool", None], ids=["post-tool", "unidentified"])
def test_slow_ingest_keeps_ordinary_pass(engine, view, monkeypatch, host_dispatch, trigger):
    _late_ingest(engine, monkeypatch)
    sweep = Mock(wraps=engine._prepare_compression_sweep)
    monkeypatch.setattr(engine, "_prepare_compression_sweep", sweep)

    if trigger is None:
        # A completed host dispatch leaves a seed behind on the compressor.
        with host_dispatch("pre_api"):
            pass
        result = engine.compress(view, current_tokens=8000)
    else:
        with host_dispatch(trigger):
            result = engine.compress(view, current_tokens=8000)

    assert engine.last_compression_status != "deadline_yield"
    sweep.assert_called_once()
    assert result == view
    assert not getattr(engine, "_last_compression_made_progress", False)  # set only under the post-tool reanchor host
    assert not engine._dag.get_session_nodes(engine._session_id)
    assert _digests(stored_rows(engine)) == _digests(view)


@pytest.mark.parametrize("mode", ["forced", "recovery", "overflow"])
def test_slow_ingest_still_fits_forced_and_recovery_passes(engine, view, monkeypatch, mode, host_dispatch):
    engine.context_length = 4000
    engine.threshold_tokens = 500
    engine._config.survival_reserve = 0.875
    if mode == "overflow":
        engine._config.max_assembly_tokens = 500
    observed = engine._survival_measure(view)
    assert 500 < observed < engine.context_length
    _late_ingest(engine, monkeypatch)

    trigger = "manual" if mode == "forced" else "overflow"
    with host_dispatch(trigger):
        result = engine.compress(view, current_tokens=observed, force=mode == "forced", bypass_cooldown=mode == "recovery")

    assert engine.last_compression_status != "deadline_yield"
    fit_cap = 499 if mode == "recovery" else 500
    assert result and engine._survival_measure(result) <= fit_cap
    assert _digests(stored_rows(engine)) == _digests(view)


@pytest.mark.parametrize("held", [True, False], ids=["hold-fit-only", "default-caps-at-ceiling"])
def test_slow_ingest_still_fits_automatic_passes(engine, monkeypatch, held, host_dispatch):
    engine.context_length = 6_000
    ceiling = engine._survival_ceiling()
    assert ceiling == 5_100
    view = [row for i in range(40 if held else 16) for row in _turn(f"T{i}", 100.0 + i)]
    measured = engine._survival_measure(view)
    assert measured > ceiling
    if held:
        engine._config.max_assembly_tokens = 100_000
        engine._start_sweep_budget_hold()
    else:
        assert engine._config.max_assembly_tokens == engine._config.reserve_tokens_floor == 0
    observed = measured if held else ceiling
    assert engine._hold_fit_only_applies(observed) is held
    assert not engine._should_force_overflow_recovery(observed, view)
    _late_ingest(engine, monkeypatch)

    with host_dispatch("pre_api"):
        result = engine.compress(view, current_tokens=observed)

    assert result and engine._survival_measure(result) <= ceiling
    assert engine.last_compression_status != "deadline_yield"
    assert engine._last_survival_fit is not None
    if held:
        assert engine.last_compression_noop_reason == "held"
    assert _digests(stored_rows(engine)) == _digests(view)


def _digests(rows):
    return [(row["role"], hashlib.sha256((row["content"] or "").encode()).hexdigest()) for row in rows]


def test_t3_next_pass_keeps_each_row_once_and_publishes(engine, view, monkeypatch, host_dispatch):
    with monkeypatch.context() as patch:
        _late_ingest(engine, patch)
        with host_dispatch("pre_api"):
            assert engine.compress(view, current_tokens=8000) is view
        assert engine.last_compression_status == "deadline_yield"
    assert engine._ingest_cursor == len(view)
    assert _digests(stored_rows(engine)) == _digests(view)
    view = [*view, *_turn("next", 110.0)]
    result = engine.compress(view, current_tokens=8000)
    assert _digests(stored_rows(engine)) == _digests(view)
    assert engine._ingest_cursor == len(result)
    assert result != view and engine._last_compress_leaves[1] > 0


def test_t4_three_yields_leave_failure_and_hold_state_clear(engine, view, monkeypatch, host_dispatch):
    failure = Mock(wraps=engine._record_ingest_failure)
    monkeypatch.setattr(engine, "_record_ingest_failure", failure)
    before = engine._summary_circuit_breaker.route_status(["probe"])
    streaks = {engine._hold_conversation_key(): {"passes": 1, "last_reason": "prior stop"}}
    engine._zero_leaf_streaks = deepcopy(streaks)
    engine._pressure_yield_invocation_verdict = "blocked"
    engine._pressure_yield_blocked_streak = 1
    with monkeypatch.context() as patch:
        _late_ingest(engine, patch)
        for tokens in (engine.threshold_tokens, 8000, 8000):
            with host_dispatch("pre_api"):
                assert engine.compress(view, current_tokens=tokens) is view
            assert engine.last_compression_status == "deadline_yield"
            assert not engine._automatic_compression_blocked()
            assert (engine._zero_leaf_streaks, engine._pressure_yield_invocation_verdict,
                    engine._pressure_yield_blocked_streak) == (streaks, "blocked", 1)
    failure.assert_not_called()
    assert engine._ingest_failure_count == engine._consecutive_ingest_failures == 0
    assert engine._no_progress_hold is None and not engine._retained_stop_hold_active()
    assert engine._summary_circuit_breaker.route_status(["probe"]) == before
    assert engine.should_compress(8000)
    assert engine.compress(view, current_tokens=8000) != view
    assert engine._last_compress_leaves[1] > 0


def test_t5_host_uses_three_attempts_without_rearming(engine, monkeypatch, host_dispatch):
    clock = _late_ingest(engine, monkeypatch)
    # Let the ordinary sweep hold expire before the next tool result, so the
    # engine hold does not mask the host's separate attempt cap.
    clock.dt = engine_module._SWEEP_BUDGET_HOLD_SECONDS + 1
    host = Host(engine, ["S"] * 5, clock)
    compress = engine.compress

    def observe(*args, **kwargs):
        # The host model sets last_pre immediately before its pre-API call.
        trigger = "pre_api" if host.last_pre is not None else "post_tool"
        with host_dispatch(trigger):
            result = compress(*args, **kwargs)
        assert (engine.last_compression_status == "deadline_yield") == (trigger == "pre_api")
        return result

    monkeypatch.setattr(engine, "compress", observe)
    assert len(host.run()) == 6
    assert host.attempts == host.cap == 3
    assert [(verdict, progress) for _, verdict, progress in host.verdicts] == [("aborted_no_progress", False)] * 3


_CY, _HD = "config_yaml:compression.context_timeout_seconds", "hermes_default:compression.context_timeout_seconds"


# Hermes resolves an enabled watchdog to max(idle, max(auxiliary timeout, 300 s)) unless that is NaN; a readable profile
# without the key keeps its default (enabled); zero or negative disables it. With no readable profile, a NaN idle or an
# infinite limit, LCM-X keeps its own bound. NaN and inf are written bare: every YAML loader reads them as strings and
# float() parses them alike in LCM-X and Hermes (a YAML `.inf` literal needs PyYAML, which CI's test job lacks).
@pytest.mark.parametrize(("value", "auxiliary", "configured_hard", "idle", "hard", "source"), [
    ("20", None, None, 300, 120, _CY),
    ("400", None, 500, 400, 360, _CY),
    ("100", 600, 700, 600, 540, _CY),
    pytest.param("60", '"NaN"', None, 60, 30, _CY, id="nan-aux-raises-nothing"),
    pytest.param("20", '"NaN"', None, 20, 10, _CY, id="short-limit-keeps-half"),
    pytest.param("60", "inf", 500, 0, 500, _CY, id="inf-aux-never-fires"),
    pytest.param("20", 0, 500, 300, 270, _CY, id="zero-aux"),
    pytest.param("20", -5, 500, 300, 270, _CY, id="negative-aux"),
    pytest.param("20", "false", 500, 300, 270, _CY, id="false-aux"),
    pytest.param("20", '"${AUX}"', 500, 300, 270, _CY, id="env-ref-aux"),
    pytest.param("true", None, 500, 300, 270, _CY, id="bool-idle"),
    ("0", 600, 700, 0, 700, _CY),
    ("-1", None, 500, 0, 500, _CY),
    pytest.param("nan", None, 500, 0, 500, _CY, id="nan-idle"),
    pytest.param("inf", None, 500, 0, 500, _CY, id="inf-idle"),
    pytest.param("bad", None, 500, 300, 270, _HD, id="unreadable-idle-keeps-hermes-default"),
    pytest.param("<absent>", None, 500, 300, 270, _HD, id="absent-key"),
    pytest.param("<list>", None, 500, 300, 270, _HD, id="non-dict-section"),
    pytest.param("<empty>", None, 500, 300, 270, _HD, id="empty-profile-keeps-hermes-default"),
    pytest.param(None, None, 500, 0, 500, "default", id="no-hermes-config"),
])
def test_t6_host_idle_margin(engine, tmp_path, monkeypatch, value, auxiliary, configured_hard, idle, hard, source):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("LCM_SUMMARY_TIMEOUT_MS", "900000")
    if value is not None:
        config = {"<absent>": "compression:\n  enabled: true\n", "<list>": "compression:\n  - 1\n",
                  "<empty>": "{}\n"}.get(
            value, f"compression:\n  context_timeout_seconds: {value}\n")
        if auxiliary is not None:
            config += f"auxiliary:\n  compression:\n    timeout: {auxiliary}\n"
        (tmp_path / "config.yaml").write_text(config)
    engine._config = LCMConfig.from_env()
    if configured_hard is not None:
        engine._config.foreground_hard_seconds = configured_hard
        engine._config.foreground_soft_seconds = configured_hard
    budget = engine._new_foreground_budget()
    assert budget.hard == hard
    assert budget.soft == min(60 if configured_hard is None else configured_hard, hard)
    assert budget.configured_timeout == 900
    assert engine._config.hermes_context_timeout_seconds == idle
    assert engine._config.config_sources["hermes_context_timeout_seconds"] == source


def test_yield_on_a_shorter_host_list_keeps_the_next_new_row(engine, view, monkeypatch, host_dispatch):
    # Review A1: the base's exit sets the cursor to the returned list's length. A yield returns the host's list, so a
    # cursor left past a shorter list would make the next row at that position look stored (a lost user message).
    # Both prefixes end on complete turns, so the exit's sanitizer leaves them as they are and the pass may yield.
    engine._ingest_messages(view[:6])
    assert engine._ingest_cursor == 6
    with monkeypatch.context() as patch:
        _late_ingest(engine, patch)
        with host_dispatch("pre_api"):
            assert engine.compress(view[:4], current_tokens=8000) is not None
        assert engine.last_compression_status == "deadline_yield"
    assert engine._ingest_cursor == 4
    following = [*view[:4], {"role": "user", "content": "a new user message after the yield"}]
    engine._ingest_messages(following)
    assert "a new user message after the yield" in [row["content"] for row in stored_rows(engine)]


def test_a_later_call_never_inherits_a_yield(engine, view, monkeypatch, host_dispatch):
    # Review A2: the raw-list return belongs to the yielding call only, not to the engine's last status.
    with monkeypatch.context() as patch:
        _late_ingest(engine, patch)
        with host_dispatch("pre_api"):
            engine.compress(view, current_tokens=8000)
    assert engine.last_compression_status == "deadline_yield"
    assert getattr(engine._thread_context, "deadline_yield_list", None) is None
    raw = deepcopy(view)
    raw[0]["content"] += "\ud800"  # the canonical copy differs from the raw list
    monkeypatch.setattr(engine, "_compaction_is_closing", lambda: True)
    result = engine.compress(raw, current_tokens=8000)
    assert result is not raw and result != raw


def test_a_list_measured_over_the_ceiling_never_yields(engine, monkeypatch, host_dispatch):
    # Review A6: a host estimate under the survival ceiling does not make an over-ceiling list eligible.
    engine.context_length = 6_000
    ceiling = engine._survival_ceiling()
    view = [row for i in range(16) for row in _turn(f"T{i}", 100.0 + i)]
    assert engine._survival_measure(view) > ceiling
    _late_ingest(engine, monkeypatch)
    with host_dispatch("pre_api"):
        result = engine.compress(view, current_tokens=ceiling - 1)
    assert engine.last_compression_status != "deadline_yield"
    assert result and engine._survival_measure(result) <= ceiling
    assert _digests(stored_rows(engine)) == _digests(view)


def test_a_reentrant_call_keeps_the_outer_yield_mark(engine, view, monkeypatch, host_dispatch):
    # Review round 2: the mark belongs to its invocation; a call reentering with the canonical list neither takes the
    # outer yield's exit nor clears the outer mark.
    view[0]["content"] += "\ud800"  # the canonical copy differs from the raw list
    original = engine._yield_after_ingest
    inner = []

    def reenter(state, messages):
        yielded = original(state, messages)
        if yielded:
            inner.append(engine.compress(messages, current_tokens=8000))
        return yielded

    monkeypatch.setattr(engine, "_yield_after_ingest", reenter)
    with monkeypatch.context() as patch:
        _late_ingest(engine, patch)
        with host_dispatch("pre_api"):
            result = engine.compress(view, current_tokens=8000)
    assert inner, "the reentrant call ran"
    assert result is view


def test_an_unreadable_profile_keeps_the_lcm_bound(tmp_path, monkeypatch):
    # Review round 3: a profile file that exists but cannot be read is not an empty profile.
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    config_file = tmp_path / "config.yaml"
    config_file.write_text("compression:\n  context_timeout_seconds: 400\n")
    config_file.chmod(0)
    try:
        if os.access(config_file, os.R_OK):
            pytest.skip("this user can read a mode-000 file")
        config = LCMConfig.from_env()
    finally:
        config_file.chmod(0o600)
    assert config.hermes_context_timeout_seconds == 0.0
    assert config.config_sources["hermes_context_timeout_seconds"] == "default"


def test_a_cold_restart_yield_reports_its_walk(tmp_path, view, monkeypatch, caplog, host_dispatch, engine):
    # T1-670: the yield line records the restart walk's seconds and reruns, so a field read can see the walk.
    engine._ingest_messages(view[:6])
    engine._ingest_cursor = 0
    engine._ingest_cursor_needs_reconcile = True
    with monkeypatch.context() as patch, caplog.at_level("INFO", logger="hermes_lcm.compaction"):
        _late_ingest(engine, patch)
        with host_dispatch("pre_api"):
            engine.compress(view, current_tokens=8000)
    assert engine.last_compression_status == "deadline_yield"
    status = engine._last_deadline_yield
    assert status["walk_seconds"] > 0 and status["walk_reruns"] == 0
    line = next(m for m in caplog.messages if "check=after_ingest" in m)
    assert " walk=" in line and " reruns=0" in line


def test_every_pass_reports_its_walk_on_the_stop_line(engine, view, caplog):
    # T1-671: the stop line of every pass that ingested carries the restart walk's seconds and reruns, yield or not,
    # so the #3142 trigger (a field walk above 60 s) can be read on hosts that never tag a pre-API dispatch.
    engine._ingest_messages(view[:6])
    engine._ingest_cursor = 0
    engine._ingest_cursor_needs_reconcile = True
    with caplog.at_level("INFO", logger="hermes_lcm.compaction"):
        engine.compress(view, current_tokens=8000)
    assert engine.last_compression_status != "deadline_yield"
    stop = [m for m in caplog.messages if m.startswith("LCM compaction stop:")]
    assert stop and " walk=" in stop[-1] and " reruns=0" in stop[-1]


def test_a_slow_ingest_that_cleans_the_list_never_yields(engine, view, monkeypatch, host_dispatch):
    # NeonDiff review: ingest's replay-safe copy can differ from the host's list (a quarantined loop, a redacted row).
    # A yield would return the host's list and drop that cleanup, so such a pass keeps the ordinary path.
    ingest = engine._ingest_messages
    marker = "[quarantined by the stand-in]"

    def cleaning(messages, *args, **kwargs):
        replay = ingest(messages, *args, **kwargs)
        return [{**replay[0], "content": marker}, *replay[1:]]

    monkeypatch.setattr(engine, "_ingest_messages", cleaning)
    sweep = Mock(wraps=engine._prepare_compression_sweep)
    monkeypatch.setattr(engine, "_prepare_compression_sweep", sweep)
    with monkeypatch.context() as patch:
        _late_ingest(engine, patch)  # wraps the cleaning ingest and makes it slow
        with host_dispatch("pre_api"):
            engine.compress(view, current_tokens=8000)
    assert engine.last_compression_status != "deadline_yield"
    sweep.assert_called_once()  # the ordinary pass ran on ingest's cleaned copy


def test_a_list_that_needs_tool_pair_repair_never_yields(engine, view, monkeypatch, host_dispatch):
    # NeonDiff review: an orphan tool result survives ingest unchanged, but the ordinary exit's sanitizer removes it
    # (I8). A yield would return it to the host, so a list the exits would repair keeps the ordinary pass.
    orphan = {"role": "tool", "tool_call_id": "call_orphan_2924", "content": "a result with no call"}
    listed = [*view[:4], orphan, *view[4:]]
    assert engine._sanitize_active_context_messages(listed) != listed
    sweep = Mock(wraps=engine._prepare_compression_sweep)
    monkeypatch.setattr(engine, "_prepare_compression_sweep", sweep)
    with monkeypatch.context() as patch:
        _late_ingest(engine, patch)
        with host_dispatch("pre_api"):
            engine.compress(listed, current_tokens=8000)
    assert engine.last_compression_status != "deadline_yield"
    sweep.assert_called_once()


def test_a_pass_with_dependent_reply_records_never_yields(engine, view, monkeypatch, host_dispatch):
    # Review: the no-leaf exit drops trailing replies recorded as dependent on a filtered generated row, and that
    # match writes its record. The gate cannot run it without the write, so any such record keeps the ordinary pass.
    engine._write_generated_ignored_dependent_reply_records([{"store": "0123456789abcdef", "content": "fedcba9876543210"}])
    assert engine._load_generated_ignored_dependent_reply_records()
    sweep = Mock(wraps=engine._prepare_compression_sweep)
    monkeypatch.setattr(engine, "_prepare_compression_sweep", sweep)
    with monkeypatch.context() as patch:
        _late_ingest(engine, patch)
        with host_dispatch("pre_api"):
            engine.compress(view, current_tokens=8000)
    assert engine.last_compression_status != "deadline_yield"
    sweep.assert_called_once()
