"""Synthetic Hermes hooks, stores and routes for background preparation."""

import importlib
import re
from types import SimpleNamespace

import pytest

from hermes_lcm import escalation, leaf_prep, summary_attempt
from hermes_lcm.compaction import CompactionMixin
from tests import test_787_slice1_background_leaf_prep as prep_cases
from tests.test_787_slice1_background_leaf_prep import WINDOW, _crossing_view, _turn_end
from tests.test_issue_622_slow_load import _Ctx, _Manager, _install_host, _load_plugin

_isolated, engine, provider = prep_cases._isolated, prep_cases.engine, prep_cases.provider


@pytest.fixture
def hooks(tmp_path, monkeypatch, provider):
    monkeypatch.setenv("LCM_BACKGROUND_LEAF_PREP_ENABLED", "1")
    _install_host(monkeypatch, tmp_path)
    module = _load_plugin("hermes_lcm_prep_turn_hooks")
    prep = importlib.import_module(f"{module.__name__}.leaf_prep")
    route = importlib.import_module(f"{module.__name__}.escalation")
    monkeypatch.setattr(route, "_invoke_summary_llm", provider)
    ctx = _Ctx(_Manager())
    module.register(ctx)
    engine = ctx.offered
    engine.on_session_start("S", platform="telegram", conversation_id="conv", context_length=WINDOW)
    engine._config.l3_truncate_tokens = 2
    engine._config.leaf_chunk_tokens = 2000
    try:
        yield ctx, engine, prep
    finally:
        engine.shutdown()


def test_hook_yields_to_turn_and_resumes_after_interruption(hooks, provider, monkeypatch):
    ctx, engine, prep = hooks
    view = _crossing_view(engine)
    engine.ingest(view)
    engine.last_prompt_tokens = engine.threshold_tokens + 1
    pre = ctx.hooks["pre_llm_call"][0]
    post = ctx.hooks["post_llm_call"][0]

    def run_job():
        engine._prepare_leaves_after_turn(view)
        assert prep._LEAF_PREP.wait_idle(10)

    with monkeypatch.context() as patch:
        patch.setattr(prep, "_TURN_MARK_MAX_SECONDS", 0)
        pre(session_id="OTHER", turn_id="missing-end")  # an expired mark cannot strand preparation
    pre(session_id="S", turn_id="one")
    run_job()
    assert not provider.calls
    # Set before the turn ends: the waiting job starts at that moment, not with the next one.
    provider.hook = lambda: pre(session_id="S", turn_id="two")
    post(session_id="S", turn_id="one")  # even a post hook without history balances pre
    assert prep._LEAF_PREP.wait_idle(10)
    assert provider.on("lcm-leaf-prep") == 1  # the admitted call finished, its successors yielded
    provider.hook = None
    engine.on_turn_complete(view, interrupted=True, turn_id="two")  # Hermes omits post here
    run_job()
    assert provider.on("lcm-leaf-prep") > 1


def test_next_turn_ends_the_mark_a_lost_turn_left(hooks, provider):
    # Hermes ends some turns (an interrupt mid-call, exhausted retries) with no post_llm_call or on_turn_complete.
    ctx, engine, prep = hooks
    view = _crossing_view(engine)
    engine.ingest(view)
    engine.last_prompt_tokens = engine.threshold_tokens + 1
    pre = ctx.hooks["pre_llm_call"][0]
    post = ctx.hooks["post_llm_call"][0]

    def run_job():
        engine._prepare_leaves_after_turn(view)
        assert prep._LEAF_PREP.wait_idle(10)

    pre(session_id="OTHER", turn_id="x")  # control: another session's turn in flight still pauses preparation
    pre(session_id="S", turn_id="lost")  # this turn ends with no hook at all
    pre(session_id="S", turn_id="next")
    post(session_id="S", turn_id="next")
    run_job()
    assert not provider.calls
    post(session_id="OTHER", turn_id="x")
    run_job()
    assert provider.on("lcm-leaf-prep") >= 1  # the lost turn's mark did not outlive S's next turn


def test_foreground_compress_yields_and_releases_on_error(engine, provider, monkeypatch):
    view = _crossing_view(engine)

    def compress(*args, **kwargs):
        _turn_end(engine, view)
        raise RuntimeError("foreground test failure")

    monkeypatch.setattr(CompactionMixin, "compress", compress)
    with pytest.raises(RuntimeError, match="foreground test failure"):
        engine.compress(view)
    assert not provider.calls
    _turn_end(engine, view)
    assert provider.on("lcm-leaf-prep") > 0


def test_one_info_per_model_call_and_no_prep_while_disabled(engine, provider, caplog):
    view = _crossing_view(engine)
    provider.result = RuntimeError("ordinary provider failure")
    caplog.set_level("INFO")
    engine._config.background_leaf_prep_enabled = False
    _turn_end(engine, view)
    assert not provider.calls
    assert "background_leaf_prep" not in engine.get_status()
    engine._config.background_leaf_prep_enabled = True
    _turn_end(engine, view)
    assert not engine._summary_circuit_breaker.allows("prep:")
    assert engine._summary_route_available()
    lines = [record.message for record in caplog.records if "leaf preparation call:" in record.message]
    assert len(lines) == provider.on("lcm-leaf-prep") >= 2
    assert all(record.levelname == "INFO" for record in caplog.records if record.message in lines)
    assert all(re.fullmatch(
        r"LCM background leaf preparation call: conversation=conv leaf=\d+ input_tokens=\d+ "
        r"source_tokens=\d+ summary_tokens=0 seconds=\d+\.\d+ outcome=failed", line,
    ) for line in lines)


@pytest.mark.parametrize("status,message", [(429, "synthetic limit"), (None, "No credit remaining")])
def test_quota_stop_and_resume(engine, provider, monkeypatch, caplog, status, message):
    now = SimpleNamespace(value=100.0)
    for module in (leaf_prep, escalation):
        monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: now.value))
    view = _crossing_view(engine)
    caplog.set_level("INFO")
    provider.result = RuntimeError("ordinary provider failure")
    _turn_end(engine, view)
    assert not engine._summary_circuit_breaker.allows("prep:")
    caplog.clear()

    engine._config.summary_model, engine._config.summary_fallback_models = "primary", ["fallback"]
    provider.result = RuntimeError(message)
    provider.result.status_code = status
    before = provider.on("lcm-leaf-prep")
    _turn_end(engine, view)
    assert provider.on("lcm-leaf-prep") == before + 1
    assert [r.message for r in caplog.records if r.levelname == "WARNING"] == [
        "LCM background leaf preparation quota stop: conversation=conv leaf=1 backoff_seconds=1800"
    ]
    assert sum(line.endswith("outcome=quota_stop") for line in caplog.messages) == 1
    assert escalation._invoke_summary_llm_chain("synthetic foreground", 50) is None
    assert provider.on("MainThread") == 1

    provider.result = prep_cases.SUMMARY
    engine.on_session_start("next", platform="telegram", conversation_id="next", context_length=WINDOW)
    now.value += 1799
    _turn_end(engine, view)
    assert provider.on("lcm-leaf-prep") == before + 1
    now.value += 1
    _turn_end(engine, view)
    assert provider.on("lcm-leaf-prep") > before + 1


@pytest.mark.parametrize("message,status,legacy,quota", [
    ("unknown model: rate-limit", 404, (True, False, False), True),
    ("unknown model: credit", 404, (True, False, False), True),
    ("unknown model: insufficient capacity", 404, (False, False, False), False),
    ("context length exceeded: billing", 400, (False, True, False), True),
    ("content_filter", 400, (False, False, True), False),
    ("status code 429: too many tokens", None, (False, False, False), True),
])
def test_quota_classifier_preserves_existing_shapes(message, status, legacy, quota):
    error = RuntimeError(message)
    error.response = SimpleNamespace(status_code=status)
    assert (summary_attempt.is_summary_route_config_error(error),
            summary_attempt.is_summary_context_length_error(error),
            summary_attempt.is_summary_content_filter_error(error)) == legacy
    assert summary_attempt.is_summary_quota_error(error) is quota


def test_compression_rotation_moves_the_active_turn_mark(hooks):
    ctx, engine, prep = hooks
    engine._config.background_merge_prep_enabled = True
    engine.on_session_start("S", platform="telegram", conversation_id="conv", context_length=240_000)
    view = prep_cases._view(185)
    ctx.hooks["pre_llm_call"][0](session_id="S", turn_id="first")
    engine.ingest(view)
    engine.compress(list(view), current_tokens=180_001)
    engine.on_session_end("S", view)
    engine.on_session_start("S2", old_session_id="S", boundary_reason="compression",
                            platform="telegram", conversation_id="conv", context_length=240_000)
    assert prep._LEAF_PREP._foreground_active()
    ctx.hooks["post_llm_call"][0](session_id="S2", turn_id="first")
    assert not prep._LEAF_PREP._foreground_active()


def test_a_turn_is_marked_even_if_preparation_was_off_when_hermes_started(tmp_path, monkeypatch, provider):
    # Each agent has its own copy of the config, and /model can turn preparation on there.
    monkeypatch.delenv("LCM_BACKGROUND_LEAF_PREP_ENABLED", raising=False)
    _install_host(monkeypatch, tmp_path)
    module = _load_plugin("hermes_lcm_prep_off_at_start")
    config = importlib.import_module(f"{module.__name__}.config")
    monkeypatch.setattr(config, "_load_hermes_config_yaml", lambda *a: {"model": {"provider": "minimax-oauth"}})
    prep = importlib.import_module(f"{module.__name__}.leaf_prep")
    ctx = _Ctx(_Manager())
    module.register(ctx)
    agent = ctx.offered.clone_for_agent()
    try:
        assert not agent._config.background_leaf_prep_enabled
        agent.update_model("m", WINDOW, base_url="https://api.minimax.io/anthropic", provider="minimax-oauth")
        assert agent._config.background_leaf_prep_enabled and not ctx.offered._config.background_leaf_prep_enabled
        ctx.hooks["pre_llm_call"][0](session_id="S", turn_id="one")
        assert prep._LEAF_PREP._foreground_active()
        ctx.hooks["post_llm_call"][0](session_id="S", turn_id="one")
        assert not prep._LEAF_PREP._foreground_active()
    finally:
        agent.shutdown()
        ctx.offered.shutdown()


@pytest.mark.parametrize("end", ["interrupted", "session"])
def test_a_chat_without_preparation_ends_its_mark_too(engine, end):
    # Every turn is marked, so every end must take the mark away, or all chats' background would wait for an hour.
    engine._config.background_leaf_prep_enabled = False
    leaf_prep._LEAF_PREP.mark_turn("S", "one", active=True)
    assert leaf_prep._LEAF_PREP._foreground_active()
    if end == "interrupted":
        engine.on_turn_complete([], interrupted=True, turn_id="one")
    else:
        engine.on_session_end("S", [])
    assert not leaf_prep._LEAF_PREP._foreground_active()


class UnprotectedTurn(AssertionError):
    """The first turn is still running when the second one completes."""


@pytest.mark.parametrize("first,second", [("one", "two"), ("", "")], ids=["distinct", "empty"])
@pytest.mark.xfail(strict=True, raises=UnprotectedTurn, reason="#3185: a second turn replaces a live mark")
def test_preparation_waits_for_both_turns_on_one_session(hooks, first, second):
    # An overlapping request and a lost end can give the same three callbacks.
    ctx, _, prep = hooks
    pre = ctx.hooks["pre_llm_call"][0]
    post = ctx.hooks["post_llm_call"][0]
    pre(session_id="S", turn_id=first)
    pre(session_id="S", turn_id=second)
    assert prep._LEAF_PREP._foreground_active()
    post(session_id="S", turn_id=second)
    protected = prep._LEAF_PREP._foreground_active()
    post(session_id="S", turn_id=first)
    assert not prep._LEAF_PREP._foreground_active()
    if not protected:
        raise UnprotectedTurn("another chat can start a summary during the first turn")
