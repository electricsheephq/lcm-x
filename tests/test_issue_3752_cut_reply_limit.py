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
    assert escalation._summary_call.level_2_limits is None


def test_a_summary_inside_the_call_keeps_the_outer_limit(provider):
    """The nested summary must not clear what the outer reply is checked against."""
    short = "Kept.\nExpand for details about: it"

    def nest(n):
        if n == 2:
            assert _summarize()[1] == 1

    calls = provider(CUT, COMPLETE, ("stop", "{opener}\n" + short + "\n</lcm-summary>"), on_call=nest)
    assert _summarize() == (short, 2) and len(calls) == 3


def test_the_limit_is_at_most_the_source(provider):
    """A summary that is not shorter than its source is refused, so more room than that is no use."""
    text = "The source contains decisions and their full supporting details. " * 8
    tokens = escalation.count_tokens(text)
    calls = provider(CUT, COMPLETE)
    assert 80 < tokens < 160 and _summarize(text)[1] == 2
    assert _limits(calls) == [("", 160), ("", tokens)]


def test_a_complete_reply_at_the_limit_is_accepted(provider):
    calls = provider(("length", COMPLETE[1]))
    assert _summarize() == (SUMMARY, 1) and len(calls) == 1


def test_one_try_stays_one_call(provider):
    calls = provider(CUT)
    with pytest.raises(escalation.LargeSummaryInputRejected):
        _summarize(one_try=True)
    assert len(calls) == 1


# Time. ``speeds``: tokens per second of each route, with 3 s to start each call, or a function that gives the seconds.

@pytest.fixture
def clock(monkeypatch):
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(escalation, "time", SimpleNamespace(monotonic=lambda: clock.now))
    return clock


def _timed(provider, clock, replies, speeds):
    def spend(n):
        call = calls[n - 1]
        speed = speeds[call["model"]]
        clock.now += speed(n, call) if callable(speed) else 3 + call["max_tokens"] / speed

    calls = provider(*replies, on_call=spend)
    return calls


def _budget(**kwargs):
    return escalation.ForegroundBudget(**{
        "soft": 0, "hard": 120, "configured_timeout": 120, "estimates": escalation.ForegroundEstimates(), **kwargs})


LONG = SOURCE * 40


@pytest.mark.parametrize("speed, limit", [(60, 2000), (100, 2000), (110, 4000), (150, 4000)])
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


@pytest.mark.parametrize("error", [RuntimeError("rate limited"), ("stop", CUT[1])], ids=["error", "rejected"])
@pytest.mark.parametrize("time_limit", ["budget", "deadline"])
def test_a_later_route_that_was_not_cut_keeps_the_usual_limit(provider, clock, error, time_limit):
    """However fast it failed, its answer can take most of the time: 80 s here, and the first model leaves 82."""
    time = {"budget": _budget()} if time_limit == "budget" else {"deadline": clock.now + 115}
    calls = _timed(provider, clock, [CUT, error, CUT, COMPLETE], {
        "primary": lambda n, call: 20 * call["max_tokens"] / 4000, "fallback": lambda n, call: 2 if n == 2 else 80})
    assert _summarize(LONG, token_budget=2000, model="primary", fallback_models=["fallback"], **time)[1] == 2
    assert _limits(calls)[2:] == [("primary", 2000), ("fallback", 2000)]


def test_a_later_route_that_was_cut_too_keeps_its_time(provider, clock):
    """Without the reserve the first model takes 26.5 s again and the fallback has no time for its answer."""
    speeds = {"primary": 170, "fallback": 100}
    calls = _timed(provider, clock, [CUT, CUT, CUT, COMPLETE], speeds)
    budget = _budget()
    assert _summarize(LONG, token_budget=2000, model="primary", fallback_models=["fallback"], budget=budget)[1] == 2
    assert _limits(calls)[2:] == [("primary", 2000), ("fallback", 2000)]
    assert budget.usable_deadline - clock.now < 4000 / 170 - 2000 / 170  # the larger limit did not fit


def test_a_later_route_that_was_cut_too_counts_whole(provider, clock):
    """At the edge: half of its 20 s would leave enough for the larger limit of the first model."""
    calls = _timed(provider, clock, [CUT, CUT, CUT, COMPLETE], {
        "primary": lambda n, call: 24 * call["max_tokens"] / 4000, "fallback": lambda n, call: 20})
    assert _summarize(LONG, token_budget=2000, model="primary", fallback_models=["fallback"], budget=_budget())[1] == 2
    assert _limits(calls)[2] == ("primary", 2000)


@pytest.mark.parametrize("kind", ["budget", "deadline"])
def test_a_slow_start_does_not_cost_level_3(provider, clock, kind):
    """34 s to start: half the tokens do not take half the time."""
    time_limit = {"budget": _budget()} if kind == "budget" else {"deadline": clock.now + 115}
    calls = _timed(provider, clock, [CUT, CUT], {"": lambda n, call: 34 + 21 * call["max_tokens"] / 4000})
    assert _summarize(LONG, token_budget=2000, **time_limit)[1] == 3
    assert _limits(calls) == [("", 4000), ("", 2000)]


@pytest.mark.parametrize("error", [RuntimeError("provider unavailable"), CUT], ids=["error", "cut"])
def test_calls_with_their_own_time_reserve_nothing(provider, clock, error):
    """Rollups, repair and preparation: each call has its own timeout, so a fallback takes no time from this one."""
    calls = _timed(provider, clock, [CUT, error, COMPLETE], {"primary": 110, "fallback": 110})
    assert _summarize(LONG, token_budget=4000, model="primary", fallback_models=["fallback"], timeout=120)[1] == 2
    assert _limits(calls)[2:] == [("primary", 8000)]


@pytest.mark.parametrize("pause, limit", [(300, 4000), (60, 2000)], ids=["stays-paused", "back-during-the-call"])
def test_a_paused_fallback_reserves_nothing(provider, clock, pause, limit):
    """Unless its pause ends before the time does: then it can still be asked."""
    breaker = escalation.SummaryCircuitBreaker(failure_threshold=1, cooldown_seconds=pause)
    breaker.record_failure("fallback")
    calls = _timed(provider, clock, [CUT, COMPLETE], {"primary": 110})
    assert _summarize(LONG, token_budget=2000, model="primary", fallback_models=["fallback"], budget=_budget(),
                      circuit_breaker=breaker)[1] == 2
    assert _limits(calls) == [("primary", 4000), ("primary", limit)]


@pytest.mark.parametrize("speed, limit", [(100, 2000), (110, 2000), (150, 4000)])
def test_a_plain_deadline_counts_too(provider, clock, speed, limit):
    calls = _timed(provider, clock, [CUT, CUT], {"": speed})
    assert _summarize(LONG, token_budget=2000, deadline=clock.now + 100)[1] == 3
    assert _limits(calls) == [("", 4000), ("", limit)]


@pytest.mark.parametrize("speed, limit", [(90, 2000), (100, 4000)])
def test_the_call_timeout_counts_too(provider, clock, speed, limit):
    calls = _timed(provider, clock, [CUT, COMPLETE], {"": speed})
    assert _summarize(LONG, token_budget=2000, timeout=60)[1] == 2
    assert _limits(calls) == [("", 4000), ("", limit)]


@pytest.mark.parametrize("own, speed, limit", [(60, 90, 2000), (60, 110, 4000), (50, 115, 2000)])
@pytest.mark.parametrize("kind", ["budget", "deadline"])
def test_level_3_waits_on_the_shared_time_not_on_the_call_timeout(provider, clock, kind, own, speed, limit):
    """115 s for all calls: level 3 takes its 15 s from them, not from the 60 s of one call. The call must fit both."""
    calls = _timed(provider, clock, [CUT, CUT], {"": speed})
    time = {"budget": _budget(configured_timeout=own)} if kind == "budget" else {"deadline": clock.now + 115}
    assert _summarize(LONG, token_budget=2000, timeout=own, **time)[1] == 3
    assert _limits(calls) == [("", 4000), ("", limit)]


@pytest.mark.parametrize("speed, limit", [(200, 2000), (400, 4000)])
def test_the_soft_target_counts_once_something_is_stored(provider, clock, speed, limit):
    budget = _budget(soft=60)
    budget.progress = "leaf"
    budget.estimates.record_call("", 15.0)
    calls = _timed(provider, clock, [CUT, COMPLETE], {"": speed})
    assert _summarize(LONG, token_budget=2000, budget=budget)[1] == 2
    assert _limits(calls) == [("", 4000), ("", limit)]


@pytest.mark.parametrize("soft, now, earlier", [(60, 60, 15.0), (0, 48, 70.0)], ids=["past-the-soft-target", "slow-before"])
def test_catch_up_keeps_the_usual_limit(provider, clock, soft, now, earlier):
    budget = _budget(soft=soft, host_hard=300)
    budget.progress, budget.catchup_open = "leaf", True
    budget.estimates.record_call("", earlier)
    clock.now += now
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
        assert [call["max_tokens"] for call in calls] == [160, 120]  # never over the hard cap
        breaker = engine._summary_circuit_breaker
        assert breaker.route_status(["primary"], route_key_prefix=_ROLLUP_ROUTE_KEY_PREFIX)["provider"] == "scripted"
    finally:
        store.close()


@pytest.mark.parametrize("slots", [4, 24])
@pytest.mark.parametrize("finished", [False, True], ids=["cut-at-the-cap", "over-the-cap-by-our-count"])
def test_a_rollup_over_its_hard_cap_does_not_replace_the_fallback(provider, engine_and_leaves, finished, slots):
    """A finished reply over the cap would be summarized again, with more calls and in the end no rollup."""
    over = "abc " * 98 + "\n" + SUMMARY
    assert escalation.count_tokens(over) > 120
    engine, _, day = engine_and_leaves
    engine._config.summary_fallback_models = ["fallback"]
    second = ("stop", "{opener}\n" + over + "\n</lcm-summary>") if finished else CUT
    calls = provider(CUT, RuntimeError("provider unavailable"), second, COMPLETE)
    store = RollupStore(engine._config.database_path)
    try:
        row = build_day(store, engine._dag, engine._config, engine._session_id, day,
                        spend_guard=escalation.SummarySpendGuard(max_calls=slots),
                        circuit_breaker=engine._summary_circuit_breaker)
        assert row["status"] == "ready"
        assert _limits(calls) == [("primary", 160), ("fallback", 160), ("primary", 120), ("fallback", 80)]
    finally:
        store.close()


def test_a_rollup_over_its_hard_cap_is_summarized_again_without_a_fallback(provider, engine_and_leaves):
    """As before: with no other model to ask, a finished reply over the cap by our count is better than none."""
    over = ("stop", "{opener}\n" + "abc " * 98 + "\n" + SUMMARY + "\n</lcm-summary>")
    engine, _, day = engine_and_leaves
    calls = provider(CUT, over, COMPLETE)
    store = RollupStore(engine._config.database_path)
    try:
        row = build_day(store, engine._dag, engine._config, engine._session_id, day,
                        circuit_breaker=engine._summary_circuit_breaker)
        assert row["status"] == "ready" and BODY in row["summary"]
        assert [call["max_tokens"] for call in calls] == [160, 120, 160]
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
