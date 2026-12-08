"""#3192: a summary that stops at the output ceiling is a budget problem, not a contract violation.

Reasoning models spend ``max_tokens`` on thinking before writing any visible answer, so a leaf summary
sized for visible text comes back empty or cut mid-envelope. The chain now retries once with a larger
ceiling and with per-request thinking disabled, instead of escalating into a smaller budget (and then
into level-3 truncation).
"""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import hermes_lcm.escalation as escalation

TRUNCATED = SimpleNamespace(
    choices=[SimpleNamespace(finish_reason="length", message=SimpleNamespace(content=""))],
    usage=SimpleNamespace(completion_tokens_details=SimpleNamespace(reasoning_tokens=2000)),
)


def _stub_provider(monkeypatch, response):
    seen: list[dict] = []
    module = ModuleType("agent.auxiliary_client")

    def call_llm(**kwargs):
        seen.append(kwargs)
        return response

    module.call_llm = call_llm
    monkeypatch.setitem(sys.modules, "agent.auxiliary_client", module)
    return seen


def test_finish_reason_length_sets_truncated_flag_and_returns_empty(monkeypatch):
    _stub_provider(monkeypatch, TRUNCATED)
    result = escalation._call_llm_for_summary("policy\n\nCONTENT:\nbody", 2000)
    assert result == ""
    assert escalation._summary_call.truncated is True
    assert escalation._summary_call.contract == ""
    assert escalation._summary_call.reasoning_tokens == 2000


def test_chain_retries_once_with_a_larger_ceiling_and_thinking_off(monkeypatch):
    calls: list[tuple[int, bool]] = []

    def fake_routes(prompt, max_tokens, **kwargs):
        calls.append((max_tokens, bool(getattr(escalation._summary_call, "disable_thinking", False))))
        if len(calls) == 1:
            escalation._summary_call.truncated = True
            escalation._summary_call.reasoning_tokens = 2000
            return None
        return "accepted summary"

    monkeypatch.setattr(escalation, "_invoke_summary_llm_routes", fake_routes)
    result = escalation._invoke_summary_llm_chain("prompt", 2000)

    assert result == "accepted summary"
    assert calls == [(2000, False), (6000, True)]
    assert getattr(escalation._summary_call, "disable_thinking", False) is False


def test_retry_keeps_visible_budget_when_reasoning_spend_is_reported():
    # 4000 visible-text ceiling, 7438 reasoning tokens: keep the text budget, add the thinking twice over.
    assert escalation._truncation_retry_budget(4000, 7438) == 18876


def test_chain_does_not_retry_a_plain_failure(monkeypatch):
    calls: list[int] = []

    def fake_routes(prompt, max_tokens, **kwargs):
        calls.append(max_tokens)
        escalation._summary_call.truncated = False
        return None

    monkeypatch.setattr(escalation, "_invoke_summary_llm_routes", fake_routes)
    assert escalation._invoke_summary_llm_chain("prompt", 2000) is None
    assert calls == [2000]


def test_retry_budget_grows_then_stops_at_the_cap():
    assert escalation._truncation_retry_budget(2000) == 6000
    assert escalation._truncation_retry_budget(20000) == 32768
    assert escalation._truncation_retry_budget(40000) == 40001
    assert escalation._truncation_retry_budget(0) == 0
    assert escalation._truncation_retry_budget(None) == 0


def test_no_thinking_is_absent_by_default_and_sent_when_requested(monkeypatch):
    seen = _stub_provider(monkeypatch, SimpleNamespace(
        choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(
            content='<lcm-summary nonce="x">\nbody\n</lcm-summary>'))],
        usage=None,
    ))
    monkeypatch.delenv("LCM_SUMMARY_THINKING", raising=False)
    escalation._summary_call.disable_thinking = False
    escalation._call_llm_for_summary("policy\n\nCONTENT:\nbody", 2000)
    assert "extra_body" not in seen[-1]

    escalation._summary_call.disable_thinking = True
    escalation._call_llm_for_summary("policy\n\nCONTENT:\nbody", 2000)
    assert seen[-1]["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False
    escalation._summary_call.disable_thinking = False


def test_config_switch_turns_thinking_off_for_every_call(monkeypatch):
    seen = _stub_provider(monkeypatch, SimpleNamespace(
        choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content="body"))],
        usage=None,
    ))
    monkeypatch.setenv("LCM_SUMMARY_THINKING", "off")
    escalation._summary_call.disable_thinking = False
    escalation._call_llm_for_summary("policy\n\nCONTENT:\nbody", 2000)
    assert seen[-1]["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False