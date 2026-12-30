import json
import sqlite3
from datetime import timedelta
from time import perf_counter
from types import SimpleNamespace

import pytest

from hermes_lcm import escalation, maintenance_scheduler, recent, rollup_builder, store
from hermes_lcm import engine as engine_module
from hermes_lcm.dag import SummaryNode
from tests.harness import engine_context, pin_char_counter

# These tests cover the older builder, which stores that already had rollups keep.
pytestmark = pytest.mark.usefixtures("older_rollup_store")


def test_continuation_spend_guard_with_zero_reserve_matches_real_guard():
    real = escalation.SummarySpendGuard(max_calls=5, window_seconds=10, backoff_seconds=20)
    wrapped = escalation.SummarySpendGuard(max_calls=5, window_seconds=10, backoff_seconds=20)
    view = rollup_builder._ContinuationSpendGuard(wrapped, reserve=0)

    # Reach the limit, try during backoff, then resume and cross the new window.
    for now in (0, 1, 2, 3, 4, 5, 23, 24, 25, 34, 36):
        assert view.try_record_call(now=now) == real.try_record_call(now=now)
        assert view.remaining(now=now) == real.remaining(now=now)
        assert view.allows(now=now) == real.allows(now=now)
        assert not view.refused


def test_continuation_spend_guard_with_unlimited_budget():
    guard = escalation.SummarySpendGuard(max_calls=0)
    view = rollup_builder._ContinuationSpendGuard(guard, reserve=4)

    assert view.try_record_call(now=1)
    assert view.remaining(now=1) == float("inf")
    assert view.allows(now=1)
    assert not view.refused
    assert guard._calls == []
    assert guard._backoff_until == 0


def test_continuation_spend_guard_leaves_four_calls_in_reserve():
    guard = escalation.SummarySpendGuard(max_calls=6)
    view = rollup_builder._ContinuationSpendGuard(guard, reserve=4)

    assert view.try_record_call(now=1)
    assert view.try_record_call(now=2)
    assert not view.refused
    assert not view.try_record_call(now=3)
    assert view.refused
    assert guard.remaining(now=3) == 4
    assert guard.allows(now=3)


@pytest.fixture
def drain_clock(monkeypatch, rollup_clock):
    monkeypatch.setattr(recent, "datetime", rollup_builder.datetime)
    return rollup_clock[0]


def _add_leaf(engine, monkeypatch, session, when, content):
    timestamp = when.timestamp()
    with monkeypatch.context() as patch:
        patch.setattr(store, "time", SimpleNamespace(time=lambda: timestamp, perf_counter=perf_counter))
        source_id = engine._store.append(session, {"role": "user", "content": content})
    engine._dag.add_node(SummaryNode(
        session_id=session, depth=0, summary=content, token_count=4,
        source_token_count=8, source_ids=[source_id], source_type="messages",
        created_at=timestamp, earliest_at=timestamp, latest_at=timestamp,
    ))


def test_post_compaction_chain_reserves_rollup_spend_for_a_newly_closed_day(tmp_path, monkeypatch, drain_clock):
    session = "rollup-spend-reserve"
    today = drain_clock
    calls = []

    def summarize(text, *, spend_guard, **_kwargs):
        assert spend_guard.try_record_call()
        calls.append(text)
        return "daily rollup fixture", 4

    pin_char_counter(monkeypatch)
    monkeypatch.setattr(rollup_builder, "monotonic", lambda: 0.0)
    monkeypatch.setattr(rollup_builder, "summarize_with_escalation", summarize)
    monkeypatch.setattr(recent, "monotonic", lambda: 0.0)

    scheduler = maintenance_scheduler._ROLLUP_MAINTENANCE_SCHEDULER
    with engine_context(tmp_path, embeddings_enabled=False) as engine:
        with scheduler._condition:
            for days_ago in range(3, 33):
                _add_leaf(engine, monkeypatch, session, today - timedelta(days=days_ago), f"leaf {days_ago}")
            engine.on_session_start(session, conversation_id=session, context_length=32_768)
            engine._schedule_rollup_maintenance(session, after_compaction=True)
        assert engine.drain_rollup_maintenance(10)

        assert len(calls) == 20
        assert engine._rollup_spend_guard.allows()
        assert engine._rollup_spend_guard.remaining() == 4

        newly_closed = today - timedelta(days=1)
        _add_leaf(engine, monkeypatch, session, newly_closed, "newly closed leaf")
        engine._schedule_rollup_maintenance(session, after_compaction=True)
        assert engine.drain_rollup_maintenance(10)

        result = json.loads(engine.handle_tool_call("lcm_recent", {"period": f"date:{newly_closed.date()}"}))
        assert result["mode"] == "rollup", result.get("fallback_reason")


def test_post_compaction_chain_reserves_calls_when_builds_use_multiple_attempts(tmp_path, monkeypatch, drain_clock):
    session = "rollup-multiple-attempts"
    today = drain_clock
    calls = 0

    def summarize(_text, *, spend_guard, **_kwargs):
        nonlocal calls
        for _ in range(3):
            assert spend_guard.try_record_call()
            calls += 1
        return "daily rollup fixture", 4

    pin_char_counter(monkeypatch)
    monkeypatch.setattr(rollup_builder, "monotonic", lambda: 0.0)
    monkeypatch.setattr(rollup_builder, "summarize_with_escalation", summarize)
    monkeypatch.setattr(recent, "monotonic", lambda: 0.0)

    scheduler = maintenance_scheduler._ROLLUP_MAINTENANCE_SCHEDULER
    with engine_context(tmp_path, embeddings_enabled=False) as engine:
        with scheduler._condition:
            for days_ago in range(3, 33):
                _add_leaf(engine, monkeypatch, session, today - timedelta(days=days_ago), f"leaf {days_ago}")
            engine.on_session_start(session, conversation_id=session, context_length=32_768)
            engine._schedule_rollup_maintenance(session, after_compaction=True)
        assert engine.drain_rollup_maintenance(10)

        guard = engine._rollup_spend_guard
        assert (calls, guard.remaining(), guard.allows()) == (12, 12, True)

        newly_closed = today - timedelta(days=1)
        _add_leaf(engine, monkeypatch, session, newly_closed, "newly closed leaf")
        engine._schedule_rollup_maintenance(session, after_compaction=True)
        assert engine.drain_rollup_maintenance(10)

        result = json.loads(engine.handle_tool_call("lcm_recent", {"period": f"date:{newly_closed.date()}"}))
        assert result["mode"] == "rollup", result.get("fallback_reason")


@pytest.mark.parametrize("expire_every_pass", [False, True], ids=["first-pass-only", "every-pass"])
def test_post_compaction_retries_one_pass_that_times_out_before_building(
    tmp_path, monkeypatch, drain_clock, expire_every_pass,
):
    session = "rollup-early-timeout"
    newer = drain_clock - timedelta(days=3)
    closed_days = (newer, newer - timedelta(days=1))
    budget_ms = 5_000
    elapsed = 0.0
    passes = 0
    seed_closed_periods = rollup_builder._seed_closed_periods

    def seed_and_step_clock(*args, **kwargs):
        nonlocal elapsed, passes
        passes += 1
        # Bound a broken chain so the pass-count assertion reports it immediately.
        assert passes <= 2
        seed_closed_periods(*args, **kwargs)
        if passes == 1 or expire_every_pass:
            elapsed += budget_ms / 1000

    pin_char_counter(monkeypatch)
    monkeypatch.setattr(rollup_builder, "monotonic", lambda: elapsed)
    monkeypatch.setattr(rollup_builder, "_seed_closed_periods", seed_and_step_clock)
    monkeypatch.setattr(rollup_builder, "summarize_with_escalation", lambda *_args, **_kwargs: ("rollup fixture", 4))

    scheduler = maintenance_scheduler._ROLLUP_MAINTENANCE_SCHEDULER
    with engine_context(tmp_path, embeddings_enabled=False, rollup_maintenance_budget_ms=budget_ms) as engine:
        with scheduler._condition:
            for when in closed_days:
                _add_leaf(engine, monkeypatch, session, when, f"leaf {when.date()}")
            engine.on_session_start(session, conversation_id=session, context_length=32_768)
            engine._schedule_rollup_maintenance(session, after_compaction=True)
        assert engine.drain_rollup_maintenance(10)

        if not expire_every_pass:
            ready_days = engine._dag.connection.execute(
                "SELECT period_start FROM lcm_rollups WHERE scope=? AND period_kind='day' AND status='ready'",
                (session,),
            )
            assert {day for (day,) in ready_days} == {when.date().isoformat() for when in closed_days}
        assert passes == 2


def test_drain_finishes_closed_days_after_a_pass_spends_its_time_budget(tmp_path, monkeypatch, drain_clock):
    session = "rollup-drain"
    newer = drain_clock - timedelta(days=3)
    older = newer - timedelta(days=1)
    budget_ms = 5_000
    elapsed = 0.0
    pass_results = []
    leaves_by_pass = []
    run_maintenance = engine_module.run_rollup_maintenance

    def observe_pass(*args, **kwargs):
        started = elapsed
        leaves_by_pass.append([])
        builds = run_maintenance(*args, **kwargs)
        pass_results.append((builds, elapsed - started))
        return builds

    def summarize(text, **_kwargs):
        nonlocal elapsed
        leaf = text.rsplit("\n", 1)[-1]
        leaves_by_pass[-1].append(leaf)
        if leaf == "newer leaf":
            elapsed += budget_ms / 1000
        return "daily rollup fixture", 4

    pin_char_counter(monkeypatch)
    monkeypatch.setattr(engine_module, "run_rollup_maintenance", observe_pass)
    monkeypatch.setattr(rollup_builder, "monotonic", lambda: elapsed)
    monkeypatch.setattr(rollup_builder, "summarize_with_escalation", summarize)
    monkeypatch.setattr(recent, "monotonic", lambda: 0.0)

    scheduler = maintenance_scheduler._ROLLUP_MAINTENANCE_SCHEDULER
    with engine_context(tmp_path, embeddings_enabled=False, rollup_maintenance_budget_ms=budget_ms) as engine:
        # Keep the worker from starting until the two days and the coalesced
        # bind and post-compaction requests are visible to the same pass.
        with scheduler._condition:
            for when, content in ((older, "older leaf"), (newer, "newer leaf")):
                _add_leaf(engine, monkeypatch, session, when, content)
            engine.on_session_start(session, conversation_id=session, context_length=32_768)
            engine._schedule_rollup_maintenance(session, after_compaction=True)
        assert engine.drain_rollup_maintenance(10)

        assert pass_results[0] == (1, budget_ms / 1000)
        assert leaves_by_pass == [["newer leaf"], ["older leaf"]]
        rows = engine._dag.connection.execute(
            "SELECT period_start, status FROM lcm_rollups WHERE scope=? AND period_kind='day'",
            (session,),
        )
        states = dict(rows)
        assert states[newer.date().isoformat()] == "ready"
        result = json.loads(engine.handle_tool_call("lcm_recent", {"period": f"date:{older.date()}"}))
        assert result["mode"] == "rollup", (states, result.get("fallback_reason"))


@pytest.mark.parametrize("expire_before_seeding", [True, False], ids=["before-seeding", "during-seeding"])
def test_requested_dates_survive_the_pass_deadline(tmp_path, monkeypatch, drain_clock, expire_before_seeding):
    session = "rollup-request-timeout"
    requested = tuple(("day", (drain_clock - timedelta(days=n)).date().isoformat()) for n in (3, 4))
    elapsed, passes = 0.0, []
    run_maintenance = engine_module.run_rollup_maintenance
    reclaim = rollup_builder.RollupStore.reclaim_stale_building
    get_rollup = rollup_builder.RollupStore.get_rollup

    def observe_pass(*args, seed, **kwargs):
        passes.append(seed)
        return run_maintenance(*args, seed=seed, **kwargs)

    def reclaim_then_expire(*args, **kwargs):
        nonlocal elapsed
        if expire_before_seeding and len(passes) == 1:
            elapsed = 5.0
        return reclaim(*args, **kwargs)

    def read_then_expire(store, kind, day, scope):
        nonlocal elapsed
        if not expire_before_seeding and len(passes) == 1 and (kind, day) == requested[0]:
            elapsed = 5.0
        return get_rollup(store, kind, day, scope)

    monkeypatch.setattr(engine_module, "run_rollup_maintenance", observe_pass)
    monkeypatch.setattr(rollup_builder.RollupStore, "reclaim_stale_building", reclaim_then_expire)
    monkeypatch.setattr(rollup_builder.RollupStore, "get_rollup", read_then_expire)
    monkeypatch.setattr(rollup_builder, "monotonic", lambda: elapsed)

    with engine_context(tmp_path, embeddings_enabled=False, rollup_maintenance_budget_ms=5_000) as engine:
        engine._schedule_rollup_maintenance(session, seed=requested)
        assert engine.drain_rollup_maintenance(10)

    assert passes == [requested, requested if expire_before_seeding else requested[1:]]


@pytest.mark.parametrize("why", ["time over before the days", "store cannot be opened", "store cannot be written",
                                 "the days cannot be written"])
def test_requested_dates_are_given_up_when_no_pass_gets_to_them(tmp_path, monkeypatch, drain_clock, why):
    """Without an end the same pass would run again every second for as long as the process lives."""
    requested = (("day", (drain_clock - timedelta(days=3)).date().isoformat()),)
    elapsed, passes = 0.0, []
    run_maintenance = engine_module.run_rollup_maintenance

    def observe_pass(*args, seed, **kwargs):
        nonlocal elapsed
        elapsed = 0.0
        passes.append(seed)
        return run_maintenance(*args, seed=seed, **kwargs)

    def fail(*args, **kwargs):
        nonlocal elapsed
        elapsed = 5.0
        if why != "time over before the days":
            raise sqlite3.OperationalError("database or disk is full")

    monkeypatch.setattr(engine_module, "run_rollup_maintenance", observe_pass)
    monkeypatch.setattr(engine_module, "_SEED_RETRY_SECONDS", 0.01)
    step = {"store cannot be opened": "reconcile_calendar", "the days cannot be written": "seed_missing"}.get(why, "drain_invalidations")
    monkeypatch.setattr(rollup_builder.RollupStore, step, fail)
    monkeypatch.setattr(rollup_builder, "monotonic", lambda: elapsed)

    with engine_context(tmp_path, embeddings_enabled=False, rollup_maintenance_budget_ms=5_000) as engine:
        engine._schedule_rollup_maintenance("rollup-request-hopeless", seed=requested)
        assert engine.drain_rollup_maintenance(8), len(passes)
        assert passes == [requested] * 4
        engine._schedule_rollup_maintenance("rollup-request-hopeless", seed=requested)  # a new question tries anew
        assert engine.drain_rollup_maintenance(8)
    assert passes == [requested] * 8


def test_post_compaction_timeout_goes_on_with_the_pending_week(tmp_path, monkeypatch, drain_clock):
    session = "rollup-week-timeout"
    closed_day = drain_clock - timedelta(weeks=2)
    week_start = closed_day.date() - timedelta(days=closed_day.weekday())
    budget_ms = 5_000
    elapsed = 0.0
    passes = 0
    follow_ups = 0
    run_maintenance = engine_module.run_rollup_maintenance

    def observe_pass(*args, on_catchup_remaining, **kwargs):
        nonlocal passes
        passes += 1

        def request_follow_up():
            nonlocal follow_ups
            follow_ups += 1
            on_catchup_remaining()

        return run_maintenance(*args, on_catchup_remaining=request_follow_up, **kwargs)

    def summarize(_text, **_kwargs):
        nonlocal elapsed
        elapsed += budget_ms / 1000
        return "rollup fixture", 4

    pin_char_counter(monkeypatch)
    monkeypatch.setattr(engine_module, "run_rollup_maintenance", observe_pass)
    monkeypatch.setattr(rollup_builder, "monotonic", lambda: elapsed)
    monkeypatch.setattr(rollup_builder, "summarize_with_escalation", summarize)

    scheduler = maintenance_scheduler._ROLLUP_MAINTENANCE_SCHEDULER
    with engine_context(tmp_path, embeddings_enabled=False, rollup_maintenance_budget_ms=budget_ms) as engine:
        with scheduler._condition:
            _add_leaf(engine, monkeypatch, session, closed_day, "closed day leaf")
            engine.on_session_start(session, conversation_id=session, context_length=32_768)
            engine._schedule_rollup_maintenance(
                session, seed=(("week", week_start.isoformat()),), after_compaction=True,
            )
        assert engine.drain_rollup_maintenance(10)

        states = dict(engine._dag.connection.execute(
            "SELECT period_kind, status FROM lcm_rollups WHERE scope=? AND period_kind IN ('day', 'week')",
            (session,),
        ))
        assert states == {"day": "ready", "week": "ready"}
        assert (passes, follow_ups) == (2, 1)


@pytest.mark.parametrize("after_compaction, weeks, ready, calls", [
    (True, 6, 6, None),  # Two builds a pass: 6 days, 6 weeks and their closed months take several passes.
    (True, 12, None, 20),  # Weeks and months leave the same four calls as days do.
    (False, 6, 0, 2),  # Without a compaction one pass builds two days, as before.
])
def test_weeks_and_months_ask_for_the_next_pass_like_days(
    tmp_path, monkeypatch, drain_clock, after_compaction, weeks, ready, calls,
):
    session = "rollup-weeks-chain"
    made = []

    def summarize(text, *, spend_guard, **_kwargs):
        assert spend_guard.try_record_call()
        made.append(text)
        return "rollup fixture", 4

    pin_char_counter(monkeypatch)
    monkeypatch.setattr(rollup_builder, "monotonic", lambda: 0.0)
    monkeypatch.setattr(rollup_builder, "summarize_with_escalation", summarize)

    scheduler = maintenance_scheduler._ROLLUP_MAINTENANCE_SCHEDULER
    with engine_context(tmp_path, embeddings_enabled=False) as engine:
        with scheduler._condition:
            for week in range(2, 2 + weeks):
                _add_leaf(engine, monkeypatch, session, drain_clock - timedelta(weeks=week), f"leaf {week}")
            engine.on_session_start(session, conversation_id=session, context_length=32_768)
            engine._schedule_rollup_maintenance(session, after_compaction=after_compaction)
        assert engine.drain_rollup_maintenance(10)

        rows = engine._dag.connection.execute(
            "SELECT period_kind, status, COUNT(*) FROM lcm_rollups WHERE scope=? GROUP BY 1, 2", (session,),
        ).fetchall()
        counts = {(kind, status): count for kind, status, count in rows}
        if ready is not None:
            assert counts.get(("week", "ready"), 0) == ready, rows
            closed_months = {(drain_clock - timedelta(weeks=week)).date().replace(day=1) for week in range(2, 2 + weeks)}
            closed_months.discard(drain_clock.date().replace(day=1))
            assert counts.get(("month", "ready"), 0) == (len(closed_months) if ready else 0), rows
        if calls is not None:
            assert len(made) == calls
        assert engine._rollup_spend_guard.remaining() == 24 - len(made) >= 4


def _daily_rollup(engine, session, when):
    return tuple(engine._dag.connection.execute(
        "SELECT status, summary FROM lcm_rollups WHERE scope=? AND period_kind='day' AND period_start=?",
        (session, when.date().isoformat()),
    ).fetchone())


@pytest.mark.parametrize(
    ("continuation", "content"),
    [(True, "short leaf"), (True, "long leaf " * 90), (False, "short leaf")],
    ids=["reserve-short", "reserve-long", "real-guard-short"],
)
def test_rollup_interrupted_mid_build(tmp_path, monkeypatch, drain_clock, continuation, content):
    session = "rollup-interrupted"
    day = drain_clock - timedelta(days=3)
    calls = 0
    attempts = 6

    def summarize(text, *, spend_guard, l3_truncate_tokens, **_kwargs):
        nonlocal calls
        for _ in range(attempts):
            if not spend_guard.try_record_call():
                return escalation._deterministic_truncate(text, l3_truncate_tokens), 3
            calls += 1
        return "daily rollup fixture", 1

    pin_char_counter(monkeypatch)
    monkeypatch.setattr(rollup_builder, "monotonic", lambda: 0.0)
    monkeypatch.setattr(rollup_builder, "summarize_with_escalation", summarize)
    scheduler = maintenance_scheduler._ROLLUP_MAINTENANCE_SCHEDULER
    with engine_context(tmp_path, embeddings_enabled=False, rollup_daily_max_tokens=120) as engine:
        guard = engine._rollup_spend_guard
        available = 5 if continuation else 1
        for _ in range(guard.max_calls - available):
            assert guard.try_record_call()
        with scheduler._condition:
            _add_leaf(engine, monkeypatch, session, day, content)
            engine.on_session_start(session, conversation_id=session, context_length=32_768)
            engine._schedule_rollup_maintenance(session, after_compaction=True, continuation=continuation)
        assert engine.drain_rollup_maintenance(10)

        if not continuation:
            status, summary = _daily_rollup(engine, session, day)
            assert status == "ready"
            assert summary.split("\n", 1)[1] == content
            assert (calls, guard.remaining(), guard.allows()) == (1, 0, False)
            return

        assert _daily_rollup(engine, session, day) == ("stale", None)
        assert (calls, guard.remaining(), guard.allows()) == (1, 4, True)

        # A regular claim leaves one early retry for a later compaction.
        attempts = 1
        engine._schedule_rollup_maintenance(session, after_compaction=True)
        assert engine.drain_rollup_maintenance(10)
        assert _daily_rollup(engine, session, day) == ("ready", "daily rollup fixture")
        assert calls == 2


def test_post_compaction_chain_keeps_reserve_when_build_cost_increases(tmp_path, monkeypatch, drain_clock):
    session = "rollup-increasing-cost"
    today = drain_clock
    newly_closed = today - timedelta(days=1)
    interrupted = today - timedelta(days=21)
    elapsed = 0.0
    budget_ms = 5_000
    passes = 0
    calls = 0
    run_maintenance = engine_module.run_rollup_maintenance

    def observe_pass(*args, **kwargs):
        nonlocal passes
        passes += 1
        return run_maintenance(*args, **kwargs)

    def summarize(text, *, spend_guard, **_kwargs):
        nonlocal calls, elapsed
        for _ in range(1 if passes <= 9 else 3):
            if not spend_guard.try_record_call():
                return text, 3  # Short sources fall back verbatim.
            calls += 1
        if text.endswith("newly closed leaf"):
            # End this pass after serving the newly closed day.
            elapsed += budget_ms / 1000
        return "daily rollup fixture", 1

    pin_char_counter(monkeypatch)
    monkeypatch.setattr(engine_module, "run_rollup_maintenance", observe_pass)
    monkeypatch.setattr(rollup_builder, "monotonic", lambda: elapsed)
    monkeypatch.setattr(escalation, "time", SimpleNamespace(monotonic=lambda: elapsed))
    monkeypatch.setattr(rollup_builder, "summarize_with_escalation", summarize)
    monkeypatch.setattr(recent, "monotonic", lambda: 0.0)
    scheduler = maintenance_scheduler._ROLLUP_MAINTENANCE_SCHEDULER
    with engine_context(tmp_path, embeddings_enabled=False, rollup_maintenance_budget_ms=budget_ms) as engine:
        with scheduler._condition:
            for days_ago in range(3, 33):
                _add_leaf(engine, monkeypatch, session, today - timedelta(days=days_ago), f"leaf {days_ago}")
            engine.on_session_start(session, conversation_id=session, context_length=32_768)
            engine._schedule_rollup_maintenance(session, after_compaction=True)
        assert engine.drain_rollup_maintenance(10)

        guard = engine._rollup_spend_guard
        assert (passes, calls, guard.remaining(), guard.allows()) == (10, 20, 4, True)
        assert _daily_rollup(engine, session, interrupted) == ("stale", None)

        _add_leaf(engine, monkeypatch, session, newly_closed, "newly closed leaf")
        engine._schedule_rollup_maintenance(session, after_compaction=True)
        assert engine.drain_rollup_maintenance(10)
        result = json.loads(engine.handle_tool_call("lcm_recent", {"period": f"date:{newly_closed.date()}"}))
        assert result["mode"] == "rollup", result.get("fallback_reason")
        assert (calls, guard.remaining(), guard.allows()) == (23, 1, True)

        elapsed += guard.window_seconds + 1
        engine._schedule_rollup_maintenance(session, after_compaction=True)
        assert engine.drain_rollup_maintenance(10)
        assert _daily_rollup(engine, session, interrupted) == ("ready", "daily rollup fixture")


def test_first_post_compaction_pass_can_spend_into_reserve(tmp_path, monkeypatch, drain_clock):
    session = "rollup-first-pass"
    newer = drain_clock - timedelta(days=3)
    days = (newer, newer - timedelta(days=1))
    calls = 0

    def summarize(_text, *, spend_guard, **_kwargs):
        nonlocal calls
        for _ in range(2):
            assert spend_guard.try_record_call()
            calls += 1
        return "daily rollup fixture", 1

    pin_char_counter(monkeypatch)
    monkeypatch.setattr(rollup_builder, "monotonic", lambda: 0.0)
    monkeypatch.setattr(rollup_builder, "summarize_with_escalation", summarize)
    scheduler = maintenance_scheduler._ROLLUP_MAINTENANCE_SCHEDULER
    with engine_context(tmp_path, embeddings_enabled=False, summary_spend_max_calls=5) as engine:
        with scheduler._condition:
            for when in days:
                _add_leaf(engine, monkeypatch, session, when, "closed day leaf")
            engine.on_session_start(session, conversation_id=session, context_length=32_768)
            engine._schedule_rollup_maintenance(session, after_compaction=True)
        assert engine.drain_rollup_maintenance(10)

        guard = engine._rollup_spend_guard
        assert (calls, guard.remaining(), guard.allows()) == (4, 1, True)
        assert all(_daily_rollup(engine, session, when) == ("ready", "daily rollup fixture") for when in days)
