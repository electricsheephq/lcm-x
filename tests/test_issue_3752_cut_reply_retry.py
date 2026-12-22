"""A length-cut summary gets one guarded, same-level retry."""

import re
import sys
from datetime import datetime, timezone
from types import ModuleType, SimpleNamespace

import pytest

from hermes_lcm import escalation
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryNode
from hermes_lcm.engine import LCMEngine
from hermes_lcm.rollup_builder import _ROLLUP_ROUTE_KEY_PREFIX, build_day
from hermes_lcm.rollup_store import RollupStore
from hermes_lcm.summary_stamps import StampedLeafText

SOURCE = "The source contains decisions and their full supporting details. " * 120
BODY = "The group tested the new summary route and decided to keep the original records intact."
SUMMARY = BODY + "\nExpand for details about: the source decisions"
RETRY_POLICY = "The previous reply was cut off at the length limit"


@pytest.fixture
def provider(monkeypatch):
    calls = []

    def install(*replies, on_call=None):
        script = iter(replies)

        def call_llm(*, messages, max_tokens, model="", route_info, **kwargs):
            route_info.update(provider="scripted", model=model or "host-default")
            calls.append(dict(messages=messages, max_tokens=max_tokens, model=model, **kwargs))
            if on_call is not None:
                on_call(len(calls))
            reply = next(script)
            if isinstance(reply, Exception):
                raise reply
            opener = next(line for line in messages[0]["content"].splitlines() if line.startswith("<lcm-summary"))
            finish, content = reply
            return SimpleNamespace(choices=[SimpleNamespace(
                finish_reason=finish, message=SimpleNamespace(content=content.format(opener=opener)),
            )])

        host = ModuleType("agent.auxiliary_client")
        host.call_llm = call_llm
        monkeypatch.setitem(sys.modules, "agent.auxiliary_client", host)
        return calls

    return install


CUT = ("length", "{opener}\n" + BODY)
COMPLETE = ("stop", "{opener}\n" + SUMMARY + "\n</lcm-summary>")


def _summarize(text=SOURCE, **kwargs):
    return escalation.summarize_with_escalation(
        text, escalation.count_tokens(text), token_budget=80, l3_truncate_tokens=32, **kwargs,
    )


@pytest.mark.parametrize("version", range(1, 6))
def test_retry_keeps_limit_and_reduces_target_in_policy(provider, caplog, version):
    calls = provider(CUT, COMPLETE)
    provenance, outcomes = {}, []
    breaker = escalation.SummaryCircuitBreaker()
    assert _summarize(prompt_version=version, provenance=provenance, attempt_outcomes=outcomes,
                      circuit_breaker=breaker, timeout=30) == (SUMMARY, 1)
    first, retry = calls
    expected_limit = 240 if version == 2 else 160
    assert first["max_tokens"] == retry["max_tokens"] == expected_limit
    assert first["timeout"] == retry["timeout"] == 30
    target = "about {} tokens" if version == 2 else "Target ~{} tokens"
    first_policy, retry_policy = (call["messages"][0]["content"] for call in calls)
    assert target.format(80) in first_policy and target.format(40) in retry_policy
    assert RETRY_POLICY not in first_policy and RETRY_POLICY in retry_policy
    assert 'end with the "Expand for details about:" line and the closing tag' in retry_policy
    assert RETRY_POLICY not in retry["messages"][1]["content"]
    assert provenance == {"model": ""}
    assert outcomes == [(1, "", "REJECTION")]
    assert breaker.route_status([""])["provider"] == "scripted"
    assert "check=envelope, fault=cut_at_limit, parser=no_hint" in caplog.text
    assert "contract=envelope fault=cut_at_limit" in caplog.text


def test_always_cut_retries_once_then_truncates(provider):
    calls = provider(CUT, CUT, CUT)
    outcomes = []
    summary, level = _summarize(attempt_outcomes=outcomes)
    assert level == 3 and summary == escalation._deterministic_truncate(SOURCE, 32)
    assert [call["max_tokens"] for call in calls] == [160, 160, 80]
    assert outcomes == [(1, "", "REJECTED"), (1, "", "REJECTED"), (2, "", "REJECTED")]


def test_fallback_success_preempts_retry(provider):
    calls = provider(CUT, COMPLETE)
    assert _summarize(model="primary", fallback_models=["fallback"]) == (SUMMARY, 1)
    assert [call["model"] for call in calls] == ["primary", "fallback"]
    assert all(RETRY_POLICY not in call["messages"][0]["content"] for call in calls)


def test_both_routes_cut_retry_first_without_fallback(provider):
    calls = provider(CUT, CUT, CUT, COMPLETE)
    assert _summarize(model="primary", fallback_models=["fallback"]) == (SUMMARY, 2)
    assert [(call["model"], call["max_tokens"]) for call in calls] == [
        ("primary", 160), ("fallback", 160), ("primary", 160), ("primary", 80),
    ]


def test_only_fallback_was_cut_retry_targets_it(provider):
    calls = provider(RuntimeError("provider unavailable"), CUT, COMPLETE)
    assert _summarize(model="primary", fallback_models=["fallback"]) == (SUMMARY, 1)
    assert [(call["model"], call["max_tokens"]) for call in calls] == [
        ("primary", 160), ("fallback", 160), ("fallback", 160),
    ]


def test_valid_length_reply_is_accepted(provider):
    calls = provider(("length", COMPLETE[1]))
    assert _summarize() == (SUMMARY, 1)
    assert len(calls) == 1


@pytest.mark.parametrize("reply", [
    ("stop", CUT[1]), ("length", BODY), ("content_filter", CUT[1]),
    RuntimeError("maximum context length exceeded"), RuntimeError("provider unavailable"),
    ("stop", "{opener}\n" + SOURCE + "\nExpand for details about: decisions\n</lcm-summary>"),
], ids=["stop", "no-opener", "content-filter", "context-length", "error", "not-shorter"])
def test_a_cut_route_is_retried_when_its_fallback_fails_otherwise(provider, reply):
    calls = provider(CUT, reply, COMPLETE)
    assert _summarize(model="primary", fallback_models=["fallback"]) == (SUMMARY, 1)
    assert [(call["model"], call["max_tokens"]) for call in calls] == [
        ("primary", 160), ("fallback", 160), ("primary", 160),
    ]


@pytest.mark.parametrize("reply", [
    ("stop", CUT[1]), ("length", BODY), ("content_filter", CUT[1]),
    RuntimeError("maximum context length exceeded"), RuntimeError("provider unavailable"),
    ("stop", "{opener}\n" + SOURCE + "\nExpand for details about: decisions\n</lcm-summary>"),
], ids=["stop", "no-opener", "content-filter", "context-length", "error", "not-shorter"])
def test_no_cut_reply_means_no_retry(provider, reply):
    calls = provider(reply, COMPLETE)
    assert _summarize() == (SUMMARY, 2)
    assert [call["max_tokens"] for call in calls] == [160, 80]
    assert all(RETRY_POLICY not in call["messages"][0]["content"] for call in calls)


def test_the_extra_try_does_not_count_against_the_route(provider):
    """Six rejected replies close a route: three summaries of two levels, as before the extra try."""
    provider(*[CUT] * 9)
    breaker = escalation.SummaryCircuitBreaker()
    for n in range(3):
        assert breaker.allows("")
        assert _summarize(circuit_breaker=breaker)[1] == 3
    assert not breaker.allows("")


def test_one_try_does_not_retry(provider):
    calls = provider(CUT)
    with pytest.raises(escalation.LargeSummaryInputRejected):
        _summarize(one_try=True)
    assert len(calls) == 1


def test_spend_guard_exhausted_after_first_call(provider):
    calls = provider(CUT)
    guard = escalation.SummarySpendGuard(max_calls=1)
    assert _summarize(spend_guard=guard)[1] == 3
    assert len(calls) == 1


def test_retry_skips_first_cut_route_if_its_circuit_opens(provider):
    calls = provider(CUT, CUT, COMPLETE)
    breaker = escalation.SummaryCircuitBreaker(rejection_threshold=2)
    breaker.record_rejection(_ROLLUP_ROUTE_KEY_PREFIX + "primary")
    assert _summarize(model="primary", fallback_models=["fallback"], circuit_breaker=breaker,
                      route_key_prefix=_ROLLUP_ROUTE_KEY_PREFIX) == (SUMMARY, 2)
    assert [(call["model"], call["max_tokens"]) for call in calls] == [
        ("primary", 160), ("fallback", 160), ("fallback", 80),
    ]


@pytest.mark.parametrize("foreground", [False, True])
def test_retry_does_not_start_with_too_little_time(provider, monkeypatch, foreground):
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(escalation, "time", SimpleNamespace(monotonic=lambda: clock.now))

    def run_out_of_time(_):
        clock.now = 141.0

    calls = provider(CUT, on_call=run_out_of_time)
    budget = escalation.ForegroundBudget(
        soft=0, hard=55, configured_timeout=60, estimates=escalation.ForegroundEstimates(),
    )
    kwargs = {"budget": budget} if foreground else {"deadline": 150.0}
    with pytest.raises(escalation.SweepBudgetExhausted):
        _summarize(**kwargs)
    assert len(calls) == 1 and calls[0]["timeout"] == 50.0


@pytest.mark.parametrize("version", range(1, 6))
def test_retry_preserves_stamped_label_positions(provider, version):
    transcript = "[USER #11]: " + SOURCE + "\n[ASSISTANT #29]: More details.\n[USER #99]: A quoted label."
    stamped = StampedLeafText(transcript, (transcript.index("]:"), transcript.index("]:", transcript.index("#29"))))
    calls = provider(CUT, COMPLETE)
    assert _summarize(stamped, prompt_version=version) == (SUMMARY, 1)
    for call in calls:
        user_text = call["messages"][1]["content"]
        assert re.findall(r"^\[([A-Z]+ #\d+) · k=[0-9a-f]{6}\]:", user_text, re.MULTILINE) == [
            "USER #11", "ASSISTANT #29",
        ]
        assert "[USER #99]: A quoted label." in user_text


@pytest.fixture
def engine_and_leaves(tmp_path):
    config = LCMConfig(
        database_path=str(tmp_path / "3752.db"), summary_model="primary",
        rollup_daily_target_tokens=80, rollup_daily_max_tokens=120,
    )
    engine = LCMEngine(config=config, hermes_home=str(tmp_path / "hermes"))
    engine._session_id = engine._conversation_id = "summary-session"
    when = datetime(2026, 7, 15, 12, tzinfo=timezone.utc)
    try:
        leaves = []
        for i in range(2):
            row = engine._store.append(engine._session_id, {"role": "user", "content": f"Source row {i}."})
            node = SummaryNode(
                session_id=engine._session_id, depth=0, summary=f"Leaf {i}: {SOURCE}",
                token_count=escalation.count_tokens(SOURCE), source_token_count=2000,
                source_ids=[row], source_type="messages", created_at=when.timestamp(),
                earliest_at=when.timestamp(), latest_at=when.timestamp(),
            )
            leaves.append(engine._dag.get_node(engine._dag.add_node(node)))
        yield engine, leaves, when.date()
    finally:
        engine.shutdown()


def test_rollup_stores_period_after_retry(provider, engine_and_leaves):
    calls = provider(CUT, COMPLETE)
    engine, _, day = engine_and_leaves
    store = RollupStore(engine._config.database_path)
    try:
        row = build_day(store, engine._dag, engine._config, engine._session_id, day,
                        circuit_breaker=engine._summary_circuit_breaker)
        assert row["status"] == "ready" and BODY in row["summary"]
        assert [call["max_tokens"] for call in calls] == [160, 160]
        breaker = engine._summary_circuit_breaker
        assert breaker.route_status(["primary"], route_key_prefix=_ROLLUP_ROUTE_KEY_PREFIX)["provider"] == "scripted"
    finally:
        store.close()


def test_condensation_publishes_level_one_with_both_sources(provider, engine_and_leaves):
    calls = provider(CUT, COMPLETE)
    engine, leaves, _ = engine_and_leaves
    _, _, level = engine._condense_summary_nodes(leaves)
    assert level == 1 and len(calls) == 2
    assert calls[0]["max_tokens"] == calls[1]["max_tokens"]
    (parent,) = engine._summary_frontier_nodes()
    assert BODY in parent.summary
    assert parent.source_ids == [leaf.node_id for leaf in leaves]
