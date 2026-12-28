"""#3432: LCM_SURVIVAL_FIT_NOTICE=log keeps the survival fit's one-time warning out of the chat, and nothing else changes."""
from __future__ import annotations

import logging

import pytest

import hermes_lcm.survival_fit as survival_fit
import hermes_lcm.tokens as tokens
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine

from tests.test_issue_668_exit_fit import _stored_turns


@pytest.fixture(autouse=True)
def estimators(monkeypatch):
    monkeypatch.setattr(tokens, "count_tokens", tokens._fallback_token_estimate)
    monkeypatch.setattr(survival_fit, "_host_estimate", tokens.count_messages_tokens)


def _fit(tmp_path, monkeypatch, caplog, raw):
    """One shortening fit; what the host is told, the applied line, the doctor counter and the list."""
    monkeypatch.delenv("LCM_SURVIVAL_FIT_NOTICE", raising=False)
    if raw is not None:
        monkeypatch.setenv("LCM_SURVIVAL_FIT_NOTICE", raw)
    config = LCMConfig.from_env()
    config.database_path = str(tmp_path / f"{raw}.db")
    config.embeddings_enabled = False
    engine = LCMEngine(config=config)
    caplog.clear()
    try:
        engine.on_session_start("S", platform="telegram", conversation_id="conv", context_length=128_000)
        view = _stored_turns(engine, 300, 395)
        with caplog.at_level(logging.INFO):
            result = engine._survival_fit(view, view, engine._survival_measure(view), "publication_failure")
        asked = engine.emit_automatic_compaction_status
        told = [engine.get_automatic_compaction_status_message(phase="compress", default_message="Compacting")
                for _ in range(2)]
        applied = [r.getMessage() for r in caplog.records if r.getMessage().startswith("LCM survival fit applied")]
        count = engine._store.read_metadata_json(survival_fit.SURVIVAL_FIT_COUNTER_KEY)["count"]
        return asked, told, applied, count, len(view) - len(result), result
    finally:
        engine.shutdown()


def test_log_keeps_the_warning_out_of_the_chat_and_changes_nothing_else(tmp_path, monkeypatch, caplog):
    chat = _fit(tmp_path, monkeypatch, caplog, None)
    log = _fit(tmp_path, monkeypatch, caplog, " LOG ")
    assert chat[0] is True and "older messages left live context" in chat[1][0] and chat[1][1] is None
    assert log[0] is False and log[1] == [None, None]
    assert len(chat[2]) == len(log[2]) == 1 and "conversation=conv" in log[2][0]
    assert f"dropped_rows={log[4]}" in log[2][0] and log[4] > 0
    assert chat[2:] == log[2:]


def test_an_unsupported_value_warns_and_keeps_the_chat_notice(monkeypatch):
    monkeypatch.setenv("LCM_SURVIVAL_FIT_NOTICE", "silent")
    config = LCMConfig.from_env()
    assert config.survival_fit_notice == "chat"
    assert any("LCM_SURVIVAL_FIT_NOTICE='silent'" in w for w in config.config_source_warnings)
