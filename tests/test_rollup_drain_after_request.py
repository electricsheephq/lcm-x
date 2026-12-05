import json
from datetime import datetime, timedelta, timezone
from time import perf_counter
from types import SimpleNamespace

import pytest

from hermes_lcm import maintenance_scheduler, recent, rollup_builder, store
from hermes_lcm import engine as engine_module
from hermes_lcm.dag import SummaryNode
from tests.harness import engine_context, pin_char_counter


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


def test_post_compaction_chain_reserves_rollup_spend_for_a_newly_closed_day(tmp_path, monkeypatch):
    session = "rollup-spend-reserve"
    today = datetime.now(timezone.utc).replace(hour=12, minute=0, second=0, microsecond=0)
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


def test_post_compaction_chain_reserves_calls_when_builds_use_multiple_attempts(tmp_path, monkeypatch):
    session = "rollup-multiple-attempts"
    today = datetime.now(timezone.utc).replace(hour=12, minute=0, second=0, microsecond=0)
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
    tmp_path, monkeypatch, expire_every_pass,
):
    session = "rollup-early-timeout"
    newer = datetime.now(timezone.utc).replace(hour=12, minute=0, second=0, microsecond=0) - timedelta(days=3)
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


def test_drain_finishes_closed_days_after_a_pass_spends_its_time_budget(tmp_path, monkeypatch):
    session = "rollup-drain"
    newer = datetime.now(timezone.utc).replace(hour=12, minute=0, second=0, microsecond=0) - timedelta(days=3)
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


def test_post_compaction_timeout_leaves_pending_week_for_a_later_pass(tmp_path, monkeypatch):
    session = "rollup-week-timeout"
    closed_day = datetime.now(timezone.utc).replace(hour=12, minute=0, second=0, microsecond=0) - timedelta(weeks=2)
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
        assert passes == 1
        assert states == {"day": "ready", "week": "stale"}
        assert follow_ups == 0
