"""A summary that stops at the output ceiling is a budget problem, not a contract violation.

Reasoning models spend ``max_tokens`` on thinking before writing any visible answer, so a leaf summary
sized for visible text comes back empty or cut mid-envelope. The chain retries once with a larger
ceiling and with thinking disabled, instead of escalating into a smaller budget (and then into level-3
truncation). Truncation is aggregated over the whole route chain and is never counted as a rejected
result against the route's circuit.
"""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import hermes_lcm.escalation as escalation


def _response(finish_reason: str, content: str = "", reasoning=None):
    return SimpleNamespace(
        choices=[SimpleNamespace(finish_reason=finish_reason, message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(completion_tokens_details=SimpleNamespace(reasoning_tokens=reasoning)),
    )


TRUNCATED = _response("length", "", reasoning=2000)


def _stub_provider(monkeypatch, *responses):
    seen: list[dict] = []
    module = ModuleType("agent.auxiliary_client")

    def call_llm(**kwargs):
        seen.append(kwargs)
        return responses[min(len(seen), len(responses)) - 1]

    module.call_llm = call_llm
    monkeypatch.setitem(sys.modules, "agent.auxiliary_client", module)
    return seen


class _FakeBreaker:
    """Records circuit events; ``allows`` is always true."""

    def __init__(self):
        self.events: list[str] = []

    def record_failure(self, route_key, **kw):
        self.events.append("failure")

    def record_rejection(self, route_key, **kw):
        self.events.append("rejection")

    def record_success(self, route_key, **kw):
        self.events.append("success")

    def record_hang(self, route_key, **kw):
        self.events.append("hang")

    def record_config_error(self, route_key, **kw):
        self.events.append("config_error")

    def note_route(self, *a, **kw):
        pass

    def allows(self, *a, **kw):
        return True

    def in_config_episode(self, *a, **kw):
        return False


def test_finish_reason_length_sets_truncated_flags_and_returns_empty(monkeypatch):
    _stub_provider(monkeypatch, TRUNCATED)
    result = escalation._call_llm_for_summary("policy\n\nCONTENT:\nbody", 2000)
    assert result == ""
    assert escalation._summary_call.truncated is True
    assert escalation._summary_call.truncated_now is True
    assert escalation._summary_call.contract == ""
    assert escalation._summary_call.reasoning_tokens == 2000


def test_chain_retries_once_with_a_larger_ceiling_and_thinking_off(monkeypatch):
    calls: list[tuple[int, bool]] = []

    def fake_routes(prompt, max_tokens, **kwargs):
        calls.append((max_tokens, bool(getattr(escalation._summary_call, "disable_thinking", False))))
        if len(calls) == 1:
            escalation._summary_call.truncated_any = True
            escalation._summary_call.reasoning_tokens_max = 2000
            return None
        return "accepted summary"

    monkeypatch.setattr(escalation, "_invoke_summary_llm_routes", fake_routes)
    result = escalation._invoke_summary_llm_chain("prompt", 2000)

    assert result == "accepted summary"
    assert calls == [(2000, False), (6000, True)]
    assert getattr(escalation._summary_call, "disable_thinking", False) is False


def test_truncation_is_aggregated_and_not_counted_as_a_rejection(monkeypatch):
    """A truncation in the chain is a budget signal, not a rejected result."""
    breaker = _FakeBreaker()
    _stub_provider(monkeypatch, TRUNCATED)

    assert escalation._invoke_summary_llm_chain("prompt", 4000, circuit_breaker=breaker) is None
    assert escalation._summary_call.truncated_any is True
    assert "rejection" not in breaker.events


def test_retry_uses_the_portable_switch_and_the_template_switch_only_with_reported_spend(monkeypatch):
    seen = _stub_provider(monkeypatch, _response("stop", "accepted body"))
    monkeypatch.delenv("LCM_SUMMARY_THINKING", raising=False)

    escalation._summary_call.disable_thinking = True
    escalation._summary_call.reasoning_tokens_max = 0
    escalation._call_llm_for_summary("policy\n\nCONTENT:\nbody", 6000)
    assert seen[-1]["reasoning_config"] == {"enabled": False, "effort": "none"}
    assert "extra_body" not in seen[-1]

    escalation._summary_call.reasoning_tokens_max = 2000
    escalation._call_llm_for_summary("policy\n\nCONTENT:\nbody", 12000)
    assert seen[-1]["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False
    escalation._summary_call.disable_thinking = False


def test_no_thinking_is_absent_by_default(monkeypatch):
    seen = _stub_provider(monkeypatch, _response("stop", "body"))
    monkeypatch.delenv("LCM_SUMMARY_THINKING", raising=False)
    escalation._summary_call.disable_thinking = False
    escalation._call_llm_for_summary("policy\n\nCONTENT:\nbody", 2000)
    assert "extra_body" not in seen[-1]


def test_config_switch_turns_thinking_off_for_every_call(monkeypatch):
    seen = _stub_provider(monkeypatch, _response("stop", "body"))
    monkeypatch.setenv("LCM_SUMMARY_THINKING", "off")
    escalation._summary_call.disable_thinking = False
    escalation._call_llm_for_summary("policy\n\nCONTENT:\nbody", 2000)
    assert seen[-1]["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False


def test_chain_does_not_retry_a_plain_failure(monkeypatch):
    calls: list[int] = []

    def fake_routes(prompt, max_tokens, **kwargs):
        calls.append(max_tokens)
        return None

    monkeypatch.setattr(escalation, "_invoke_summary_llm_routes", fake_routes)
    assert escalation._invoke_summary_llm_chain("prompt", 2000) is None
    assert calls == [2000]


def test_chain_skips_the_retry_for_a_verbose_non_reasoning_overrun(monkeypatch):
    """A length stop with no thinking spend and text already written is not a reasoning-budget failure."""
    calls: list[int] = []

    def fake_routes(prompt, max_tokens, **kwargs):
        calls.append(max_tokens)
        escalation._summary_call.truncated_any = True
        escalation._summary_call.reasoning_tokens_max = 0
        escalation._summary_call.empty_output_any = False
        return None

    monkeypatch.setattr(escalation, "_invoke_summary_llm_routes", fake_routes)
    assert escalation._invoke_summary_llm_chain("prompt", 2000) is None
    assert calls == [2000]


def test_config_loads_summary_thinking(monkeypatch):
    from hermes_lcm.config import LCMConfig

    monkeypatch.setenv("LCM_SUMMARY_THINKING", "off")
    assert LCMConfig.from_env().summary_thinking == "off"
    monkeypatch.setenv("LCM_SUMMARY_THINKING", "bogus")
    assert LCMConfig.from_env().summary_thinking == "auto"
    monkeypatch.delenv("LCM_SUMMARY_THINKING", raising=False)
    assert LCMConfig.from_env().summary_thinking == "auto"


def test_retry_budget_grows_then_refuses_a_wasted_call():
    assert escalation._truncation_retry_budget(2000) == 6000
    assert escalation._truncation_retry_budget(4000, 7438) == 18876
    assert escalation._truncation_retry_budget(20000) == 32768
    assert escalation._truncation_retry_budget(40000) == 0
    assert escalation._truncation_retry_budget(0) == 0
    assert escalation._truncation_retry_budget(None) == 0