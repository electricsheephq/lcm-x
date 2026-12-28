"""#3390: the log lines of a refused summary name the provider and model that Hermes reported for that call."""
import logging
import re
import sys
from types import ModuleType, SimpleNamespace

import pytest

import hermes_lcm.escalation as escalation

SOURCE = "ordinary historical transcript with many words " * 60
HINT = "Expand for details about: earlier turns"
KINDS = {
    "discarded empty output": lambda nonce: "",
    "discarded reasoning-only output": lambda nonce: "<think>only reasoning</think>",
    "discarded output that violated the integrity contract": lambda nonce: "Here is a summary.\n" + HINT,
    "result rejected (reason=not_shorter": lambda nonce: f'<lcm-summary nonce="{nonce}">\n{SOURCE * 2}\n{HINT}\n</lcm-summary>',
}


@pytest.mark.parametrize("kind", list(KINDS))
@pytest.mark.parametrize("model, fallbacks, reports, first, last", [
    ("made-up/primary", [], True, "made-up/primary, route=router/served-1", "made-up/primary, route=router/served-1"),
    ("", [], True, "<default>, route=router/served-1", "<task-default>, route=router/served-1"),
    ("", ["made-up/second"], True, "made-up/second, route=router/served-2", "made-up/second, route=router/served-2"),
    ("", [], False, "<default>", "<task-default>"),
], ids=["configured", "task-default", "fallback", "host-reports-nothing"])
def test_a_refused_summary_names_the_route(monkeypatch, caplog, kind, model, fallbacks, reports, first, last):
    calls = []

    def answer(messages):
        calls.append(1)
        nonce = re.search(r'nonce="([0-9a-f]{32})"', messages[0]["content"]).group(1)
        return SimpleNamespace(choices=[SimpleNamespace(
            finish_reason="stop", message=SimpleNamespace(content=KINDS[kind](nonce)))])

    def reporting_call_llm(*, messages, route_info, **_kwargs):
        reply = answer(messages)
        route_info.update(provider="router", model=f"served-{len(calls)}")
        return reply

    host = ModuleType("agent.auxiliary_client")
    host.call_llm = reporting_call_llm if reports else lambda *, messages, **_kwargs: answer(messages)
    monkeypatch.setitem(sys.modules, "agent.auxiliary_client", host)
    size = escalation.count_tokens(SOURCE)
    with caplog.at_level(logging.WARNING, logger="hermes_lcm"):
        assert escalation._invoke_summary_llm_chain(
            escalation._build_l1_prompt(SOURCE, token_budget=200, depth=0), 400, model=model, fallback_models=fallbacks,
            circuit_breaker=escalation.SummaryCircuitBreaker(), source_tokens=size,
            accepts_result=lambda text: escalation.count_tokens(text) < size) is None
    assert len(calls) == 1 + len(fallbacks)
    lines = [r.getMessage() for r in caplog.records]
    refused = [line for line in lines if "discarded" in line]
    rejected = [line for line in lines if "LCM summary result rejected" in line]
    assert len(rejected) == len(calls) and rejected[-1].endswith(f"model={last})")
    assert all(("route=" in line) is reports for line in refused + rejected)
    assert len(refused) == (len(calls) if kind.startswith("discarded") else 0)
    if refused:
        assert kind in refused[-1] and re.search(rf"\(model={re.escape(first)}[,)]", refused[-1])
    else:
        assert kind in rejected[-1]
