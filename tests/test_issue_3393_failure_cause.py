"""Compaction stop text from real escalation with a scripted host provider."""

import logging
import re
import sys
from types import ModuleType, SimpleNamespace

import pytest

from hermes_lcm.summary_stamps import without_span
from tests.harness import engine_context, pin_char_counter
from tests.test_issue_652_653_no_fragments_bounded_prefix import (
    _depth_0_nodes,
    _frontier,
    _nodes,
)
from tests.test_issue_751_context_length_leaf_rescue import (
    CONTEXT_LENGTH_ERROR,
    RETRY_LINE,
    SUMMARY,
    _view,
)

MARKER = "synthetic-provider-error-body"
RATE_CAUSE = "summary call failed: RateLimitError, rate or quota limit"
OTHER_CAUSE = "summary call failed: RuntimeError"
REJECTED = "summary result rejected"


class RateLimitError(RuntimeError):
    status_code = 429


def _host(monkeypatch, *replies):
    calls = []

    def call_llm(**kwargs):
        policy, transcript = kwargs["messages"]
        calls.append(len(transcript["content"]))
        reply = replies[min(len(calls) - 1, len(replies) - 1)]
        if reply == "rate":
            raise RateLimitError(MARKER)
        if reply == "error":
            raise RuntimeError(MARKER)
        if reply == "context" and calls[-1] > calls[0] * 0.85:
            raise RuntimeError(f"{CONTEXT_LENGTH_ERROR} {MARKER}")
        nonce = re.search(r'<lcm-summary nonce="([0-9a-f]{32})">', policy["content"]).group(1)
        content = "" if reply == "reject" else f'<lcm-summary nonce="{nonce}">\n{SUMMARY}\n</lcm-summary>'
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    host = ModuleType("agent.auxiliary_client")
    host.call_llm = call_llm
    monkeypatch.setitem(sys.modules, "agent.auxiliary_client", host)
    return calls


def _engine(tmp_path, *, sweep=True, **settings):
    return engine_context(
        tmp_path, window=200_000, conversation_id="conv", platform="telegram",
        fresh_tail_count=2, leaf_chunk_tokens=2000, context_threshold=0.001,
        threshold_full_sweep_enabled=sweep, temporal_rollups_enabled=False, **settings,
    )


def _names_the_error_text(caplog):
    """The provider's own words belong only to the line of the failed call."""
    return any(MARKER in record.getMessage() for record in caplog.records
               if not record.getMessage().startswith("LLM summarization failed:"))


def _stop_lines(caplog):
    return [record.getMessage() for record in caplog.records
            if record.getMessage().startswith("LCM compaction stopped:")]


@pytest.mark.parametrize(("replies", "reason", "warning", "route_available"), [
    pytest.param(("rate",), RATE_CAUSE, RATE_CAUSE, False, id="rate-limit"),
    pytest.param(("error",), OTHER_CAUSE, OTHER_CAUSE, False, id="other-error"),
    pytest.param(("reject",), REJECTED, f"{REJECTED} at level 3", True, id="rejected-only"),
    pytest.param(("rate", "reject"), f"{REJECTED}; {RATE_CAUSE}", f"{REJECTED}; {RATE_CAUSE}", True, id="both"),
    pytest.param(("reject", "rate"), f"{REJECTED}; {RATE_CAUSE}", f"{REJECTED}; {RATE_CAUSE}", True, id="both-other-order"),
])
def test_leaf_stop(tmp_path, monkeypatch, caplog, replies, reason, warning, route_available):
    pin_char_counter(monkeypatch)
    calls = _host(monkeypatch, *replies)
    caplog.set_level(logging.DEBUG, logger="hermes_lcm")
    with _engine(tmp_path) as engine:
        view = _view()
        engine.ingest(view)
        rows = engine._store.get_session_messages("S")
        frontier = _frontier(engine)
        result = engine.compress(view, current_tokens=engine.threshold_tokens + 1)

        assert result == view and engine.last_compression_status == "noop"
        assert _nodes(engine) == [] and _frontier(engine) == frontier
        assert engine._store.get_session_messages("S") == rows
        assert len(calls) == 2 and engine._summary_route_available() is route_available
        assert engine._sweep_budget_hold_until == 0.0
        assert engine.get_status()["threshold_full_sweep"]["stop_reason"] == "summary_result_rejected"
        assert engine.last_compression_noop_reason == reason
        assert _stop_lines(caplog) == [f"LCM compaction stopped: {warning}; 0 leaves written, backlog kept"]
        assert not _names_the_error_text(caplog) and MARKER not in engine.last_compression_noop_reason


def test_retried_context_length_refusal(tmp_path, monkeypatch, caplog):
    pin_char_counter(monkeypatch)
    calls = _host(monkeypatch, "context")
    caplog.set_level(logging.DEBUG, logger="hermes_lcm")
    with _engine(tmp_path, sweep=False) as engine:
        view = _view()
        engine.ingest(view)
        engine.compress(view, current_tokens=engine.threshold_tokens + 1)

        assert min(calls) <= calls[0] * 0.85 and RETRY_LINE in caplog.text
        assert engine.last_compression_status == "compacted" and engine.last_compression_noop_reason == ""
        assert without_span(_nodes(engine)[0].summary) == SUMMARY
        assert engine._summary_route_available() and _stop_lines(caplog) == []
        assert not _names_the_error_text(caplog)


@pytest.mark.parametrize(("sweep", "replies"), [
    pytest.param(True, ("rate",), id="sweep"), pytest.param(False, ("valid", "rate"), id="no-sweep"),
])
def test_condensation_stop(tmp_path, monkeypatch, caplog, sweep, replies):
    pin_char_counter(monkeypatch)
    calls = _host(monkeypatch, *replies)
    caplog.set_level(logging.DEBUG, logger="hermes_lcm")
    with _engine(tmp_path, sweep=sweep, condensation_fanin=2, summary_prefix_target_tokens=100) as engine:
        _depth_0_nodes(engine, 2 if sweep else 1, text="group" + " alpha beta gamma delta" * 180)
        view = _view()
        engine.ingest(view)
        engine.compress(view, current_tokens=engine.threshold_tokens + 1)

        if sweep:
            assert engine.get_status()["threshold_full_sweep"]["pre_leaf_condensation_stop_reason"] == (
                "summary_result_rejected"
            )
        else:
            assert engine._last_condensation_suppressed_reason == "summary_result_rejected"
        assert len(calls) == len(replies) + 1
        assert [node.depth for node in _nodes(engine)] == [0, 0]
        warning = f"LCM compaction stopped: {RATE_CAUSE}; {0 if sweep else 1} leaves written, backlog kept"
        assert _stop_lines(caplog).count(warning) == 1
        assert not _names_the_error_text(caplog)
