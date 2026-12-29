"""Offline public contracts for previously unobserved auxiliary-client adapters."""

from __future__ import annotations

import importlib
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

selective = importlib.import_module("hermes_lcm.selective_compiler")
messages = importlib.import_module("hermes_lcm.store")
compiler = importlib.import_module("hermes_lcm.evidence_compiler")
harness = importlib.import_module("tests.harness")


def install_auxiliary(monkeypatch: pytest.MonkeyPatch, content: Any, usage: Any) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def call_llm(**kwargs: Any) -> SimpleNamespace:
        calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=usage, provider="fixture", model="fixture-model",
        )

    module = ModuleType("agent.auxiliary_client")
    module.call_llm = call_llm  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "agent.auxiliary_client", module)
    return calls


@pytest.mark.parametrize("usage, expected", [
    ({"prompt_tokens": "7", "completion_tokens": 3}, (7, 3)),
    (SimpleNamespace(input_tokens=-2, output_tokens=6), (0, 6)),
    ({"input_tokens": float("inf"), "output_tokens": "bad"}, (0, 0)),
    (None, (0, 0)),
])
def test_selective_auxiliary_decodes_fence_and_reports_bounded_usage(
    monkeypatch: pytest.MonkeyPatch, usage: Any, expected: tuple[int, int],
) -> None:
    calls = install_auxiliary(monkeypatch, '<think>private</think>```json\n{"selections": []}\n```', usage)
    monkeypatch.setattr(selective.time, "perf_counter", lambda: 5.0)
    proposal, provenance = selective.call_selective_auxiliary_selector(
        {"status": "selector_required", "prompt": "Choose exact evidence."}, timeout_seconds=99,
    )
    assert proposal == {"selections": []}
    assert (provenance["input_tokens"], provenance["output_tokens"]) == expected
    assert provenance["provider"] == "fixture"
    assert provenance["model"] == "fixture-model"
    assert provenance["calls"] == 1
    assert calls[0]["timeout"] == provenance["timeout_seconds"] == 8.0
    assert calls[0]["messages"] == [{"role": "user", "content": "Choose exact evidence."}]


@pytest.mark.parametrize("prepared", [{}, {"status": "selector_required"}])
def test_selective_selector_refuses_unprepared_request(prepared: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="not required"):
        selective.call_selective_auxiliary_selector(prepared)


def test_selective_selector_rejects_array_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    install_auxiliary(monkeypatch, "[]", None)
    with pytest.raises(ValueError, match="non-object"):
        selective.call_selective_auxiliary_selector({"status": "selector_required", "prompt": "p"})


@pytest.mark.parametrize("number, expected", [("two", 2), ("10", 10)])
def test_explicit_question_cardinality_survives_request_derivation(number: str, expected: int) -> None:
    request = compiler.derive_evidence_request(f"What is the total cost of the {number} invoices?")
    assert request["expected_cardinality"] == expected
