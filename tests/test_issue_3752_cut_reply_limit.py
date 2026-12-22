"""#3752: a model whose level 1 reply was cut at the length limit keeps the larger limit at level 2, if time allows."""

import re
import sys
from contextlib import suppress
from datetime import datetime, timezone
from types import ModuleType, SimpleNamespace

import pytest

from hermes_lcm import escalation
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryNode
from hermes_lcm.engine import LCMEngine
from hermes_lcm.rollup_builder import _ROLLUP_ROUTE_KEY_PREFIX, build_day
from hermes_lcm.rollup_store import RollupStore

SOURCE = "The source contains decisions and their full supporting details. " * 120
BODY = "The group tested the new summary route and decided to keep the original records intact."
SUMMARY = BODY + "\nExpand for details about: the source decisions"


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
        text, escalation.count_tokens(text), **{"token_budget": 80, "l3_truncate_tokens": 32, **kwargs},
    )


NOT_CUT = pytest.mark.parametrize("reply", [
    ("stop", CUT[1]), ("content_filter", CUT[1]), ("length", ""),
    RuntimeError("maximum context length exceeded"), RuntimeError("provider unavailable"),
    ("stop", "{opener}\n" + SOURCE + "\nExpand for details about: decisions\n</lcm-summary>"),
], ids=["stop", "content-filter", "empty", "context-length", "error", "not-shorter"])


def _limits(calls):
    return [(call["model"], call["max_tokens"]) for call in calls]


@pytest.mark.parametrize("version", range(1, 6))
def test_level_2_keeps_the_limit_of_level_1(provider, caplog, version):
    calls = provider(CUT, COMPLETE)
    outcomes, breaker = [], escalation.SummaryCircuitBreaker()
    with caplog.at_level("INFO"):
        assert _summarize(prompt_version=version, attempt_outcomes=outcomes, circuit_breaker=breaker, timeout=30) == (
            SUMMARY, 2)
    limit = 240 if version == 2 else 160
    assert _limits(calls) == [("", limit), ("", limit)]
    assert outcomes == [(1, "", "REJECTION")]
    assert "check=envelope, fault=cut_at_limit, parser=no_hint" in caplog.text
    assert "contract=envelope fault=cut_at_limit, parser=no_hint" in caplog.text
    assert f"output limit raised after a cut reply (model=<task-default>, limit={limit}, usual={limit // 2})" in caplog.text


@pytest.mark.parametrize("version", range(1, 6))
def test_the_level_2_prompt_does_not_change(provider, version):
    prompts = []
    for first in (CUT, ("stop", CUT[1])):
        calls = provider(first, COMPLETE)
        assert _summarize(prompt_version=version)[1] == 2
        prompts.append(re.sub(r"\b[0-9a-f]{6,}\b", "NONCE", str(calls[-1]["messages"])))
    assert prompts[0] == prompts[1]


def test_a_route_that_is_always_cut_makes_no_extra_call(provider):
    """Six rejected replies close a route: three summaries of two levels, as before."""
    calls = provider(*[CUT] * 6)
    breaker = escalation.SummaryCircuitBreaker()
    for n in range(3):
        assert breaker.allows("")
        assert _summarize(circuit_breaker=breaker) == (escalation._deterministic_truncate(SOURCE, 32), 3)
    assert not breaker.allows("") and _limits(calls) == [("", 160)] * 6


def test_a_fallback_that_finishes_level_1_ends_the_summary(provider):
    calls = provider(CUT, COMPLETE)
    assert _summarize(model="primary", fallback_models=["fallback"]) == (SUMMARY, 1)
    assert _limits(calls) == [("primary", 160), ("fallback", 160)]


@NOT_CUT
def test_only_the_cut_route_gets_the_larger_limit(provider, reply):
    calls = provider(CUT, reply, CUT, COMPLETE)
    assert _summarize(model="primary", fallback_models=["fallback"]) == (SUMMARY, 2)
    assert _limits(calls) == [("primary", 160), ("fallback", 160), ("primary", 160), ("fallback", 80)]


def test_the_fallback_can_be_the_cut_route(provider):
    calls = provider(RuntimeError("provider unavailable"), CUT, RuntimeError("provider unavailable"), COMPLETE)
    assert _summarize(model="primary", fallback_models=["fallback"]) == (SUMMARY, 2)
    assert _limits(calls) == [("primary", 160), ("fallback", 160), ("primary", 80), ("fallback", 160)]


@NOT_CUT
def test_without_a_cut_reply_nothing_changes(provider, reply):
    calls = provider(reply, COMPLETE)
    assert _summarize() == (SUMMARY, 2)
    assert _limits(calls) == [("", 160), ("", 80)]


@pytest.mark.parametrize("first", [CUT, ("stop", CUT[1])], ids=["larger-limit", "usual-limit"])
def test_the_larger_limit_does_not_raise_the_shortest_accepted_summary(provider, first):
    """The shortest accepted summary follows the usual limit of level 2: 5 tokens at 80, not 10 at 160."""
    short = "Kept.\nExpand for details about: it"
    assert 80 // 16 <= escalation.count_tokens(short) < 160 // 16
    calls = provider(first, ("stop", "{opener}\n" + short + "\n</lcm-summary>"))
    assert _summarize() == (short, 2)
    assert len(calls) == 2


def test_the_usual_limit_does_not_outlive_its_call(provider):
    provider(CUT, COMPLETE)
    assert _summarize()[1] == 2
    assert escalation._summary_call.usual_limit is None


def test_a_complete_reply_at_the_limit_is_accepted(provider):
    calls = provider(("length", COMPLETE[1]))
    assert _summarize() == (SUMMARY, 1) and len(calls) == 1


def test_one_try_stays_one_call(provider):
    calls = provider(CUT)
    with pytest.raises(escalation.LargeSummaryInputRejected):
        _summarize(one_try=True)
    assert len(calls) == 1


# Time. ``speeds``: tokens per second of each route; every call also takes 3 s to start.

@pytest.fixture
def clock(monkeypatch):
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(escalation, "time", SimpleNamespace(monotonic=lambda: clock.now))
    return clock


def _timed(provider, clock, replies, speeds):
    def spend(n):
        call = calls[n - 1]
        clock.now += 3 + (call["max_tokens"] / speeds[call["model"]])

    calls = provider(*replies, on_call=spend)
    return calls


def _budget(**kwargs):
    return escalation.ForegroundBudget(**{
        "soft": 0, "hard": 120, "configured_timeout": 120, "estimates": escalation.ForegroundEstimates(), **kwargs})


LONG = SOURCE * 40


@pytest.mark.parametrize("speed, limit", [(60, 2000), (80, 2660), (100, 3976), (150, 4000)])
def test_the_limit_leaves_time_for_level_3(provider, clock, speed, limit):
    """115 s are usable. At 60 tokens per second level 2 is what it was; it is never less."""
    calls = _timed(provider, clock, [CUT, CUT], {"": speed})
    with suppress(escalation.SweepBudgetExhausted) if speed == 60 else suppress():
        assert _summarize(LONG, token_budget=2000, budget=_budget())[1] == 3
    assert _limits(calls) == [("", 4000), ("", limit)]


def test_a_later_route_keeps_its_time_at_level_2(provider, clock):
    """The first model is cut again; the fallback finishes level 2 as it did with the usual limit."""
    calls = _timed(provider, clock, [CUT, CUT, CUT, COMPLETE], {"primary": 120, "fallback": 100})
    assert _summarize(LONG, token_budget=2000, model="primary", fallback_models=["fallback"], budget=_budget())[1] == 2
    assert _limits(calls) == [("primary", 4000), ("fallback", 4000), ("primary", 2000), ("fallback", 2000)]


def test_a_later_route_of_unknown_speed_gets_a_reserve(provider, clock):
    calls = _timed(provider, clock, [CUT, RuntimeError("rate limited"), CUT, COMPLETE], {"primary": 250, "fallback": 2000})
    assert _summarize(LONG, token_budget=2000, model="primary", fallback_models=["fallback"], budget=_budget())[1] == 2
    first = calls[2]["max_tokens"]
    assert 2000 < first <= 4000 and calls[3]["max_tokens"] == 2000


def test_a_plain_deadline_counts_too(provider, clock):
    calls = _timed(provider, clock, [CUT, CUT], {"": 100})
    assert _summarize(LONG, token_budget=2000, deadline=clock.now + 100)[1] == 3
    left = 100 - 43
    assert _limits(calls) == [("", 4000), ("", int(4000 * (left - 15) * 0.75 / 43))]


def test_the_call_timeout_counts_too(provider, clock):
    calls = _timed(provider, clock, [CUT, COMPLETE], {"": 100})
    assert _summarize(LONG, token_budget=2000, timeout=60)[1] == 2
    assert _limits(calls) == [("", 4000), ("", int(4000 * (60 - 15) * 0.75 / 43))]


def test_the_soft_target_counts_once_something_is_stored(provider, clock):
    budget = _budget(soft=60)
    budget.progress = "leaf"
    budget.estimates.record_call("", 15.0)
    calls = _timed(provider, clock, [CUT, COMPLETE], {"": 200})
    assert _summarize(LONG, token_budget=2000, budget=budget)[1] == 2
    left = 60 - 23
    assert _limits(calls) == [("", 4000), ("", int(4000 * (left - 15) * 0.75 / 23))]


def test_catch_up_keeps_the_usual_limit(provider, clock):
    budget = _budget(soft=60, host_hard=300)
    budget.progress, budget.catchup_open = "leaf", True
    budget.estimates.record_call("", 15.0)
    clock.now += 60
    calls = _timed(provider, clock, [CUT, COMPLETE], {"": 1000})
    assert _summarize(LONG, token_budget=2000, budget=budget)[1] == 2
    assert _limits(calls) == [("", 4000), ("", 2000)]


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


def test_a_day_rollup_is_stored(provider, engine_and_leaves):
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


def test_a_condensation_keeps_both_sources(provider, engine_and_leaves):
    calls = provider(CUT, COMPLETE)
    engine, leaves, _ = engine_and_leaves
    _, _, level = engine._condense_summary_nodes(leaves)
    assert level == 2 and len(calls) == 2
    assert calls[0]["max_tokens"] == calls[1]["max_tokens"]
    (parent,) = engine._summary_frontier_nodes()
    assert BODY in parent.summary
    assert parent.source_ids == [leaf.node_id for leaf in leaves]
