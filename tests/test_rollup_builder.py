from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

import hermes_lcm.engine as engine_module
import hermes_lcm.escalation as escalation_module
import hermes_lcm.maintenance_scheduler as maintenance_scheduler
import hermes_lcm.rollup_builder as builder_module
import hermes_lcm.rollup_periods as periods_module
from tests.timing_helpers import earlier_heap_frozen, returns_while_blocked

from hermes_lcm import recent
from hermes_lcm.command import handle_lcm_command
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryDAG, SummaryNode
from hermes_lcm.engine import LCMEngine
from hermes_lcm.escalation import SummarySpendGuard
from hermes_lcm.recent import _request_recent_seeds
from hermes_lcm.rollup_builder import (
    _PENDING_ROLLUPS_SQL,
    build_day,
    build_month,
    build_week,
    run_rollup_maintenance,
)
from hermes_lcm.rollup_store import RollupStore
from hermes_lcm.store import MessageStore
from hermes_lcm.tokens import count_tokens

# These tests cover the older builder, which stores that already had rollups keep.
pytestmark = pytest.mark.usefixtures("older_rollup_store")

# Bound for waits that end as soon as the work finishes; a loaded CI host can need more than 2 s (#2787's first merge run).
WAIT_SECONDS = 30
# Session start's budget while a rollup provider is slow: 150 ms, checked in the nightly latency cell. Shared runners and
# loaded machines are slower, so the bound is multiplied by LCM_ROLLUP_TIMING_SLACK (default 4, as the #2466 presence
# tests do); run with `-m latency` and LCM_ROLLUP_TIMING_SLACK=1 to check the budget itself.
SESSION_START_BAR = 0.150 * float(os.environ.get("LCM_ROLLUP_TIMING_SLACK", "4"))


@pytest.fixture
def rollup_parts(tmp_path):
    db_path = tmp_path / "rollup-builder.db"
    dag = SummaryDAG(db_path)
    store = RollupStore(db_path)
    config = LCMConfig(
        database_path=str(db_path),
        rollup_daily_target_tokens=12,
        rollup_daily_max_tokens=20,
        rollup_aggregate_max_tokens=30,
    )
    try:
        yield store, dag, config
    finally:
        store.close()
        dag.close()


def _timestamp(day: date, hour: int = 12) -> float:
    return datetime(day.year, day.month, day.day, hour, tzinfo=timezone.utc).timestamp()


def _add_node(
    dag: SummaryDAG,
    scope: str,
    day: date,
    summary: str,
    *,
    depth: int = 0,
    latest_day: date | None = None,
) -> int:
    latest = latest_day or day
    return dag.add_node(
        SummaryNode(
            session_id=scope,
            depth=depth,
            summary=summary,
            token_count=count_tokens(summary),
            source_token_count=count_tokens(summary) * 2,
            source_ids=[depth + 1],
            source_type="messages" if depth == 0 else "nodes",
            created_at=_timestamp(day, 18),
            earliest_at=_timestamp(day, 8),
            latest_at=_timestamp(latest, 22),
        )
    )


def _ready(
    store: RollupStore,
    kind: str,
    start: str,
    scope: str,
    *,
    summary: str,
    source_ids: list[int],
    fingerprint: str,
) -> int:
    store.drain_invalidations(event_limit=256, day_budget=256)
    token = store.upsert_building(kind, start, scope)
    store.mark_ready(
        token,
        summary,
        count_tokens(summary),
        source_ids,
        fingerprint,
    )
    return token.rollup_id


def test_build_day_uses_newest_source_day_and_mocked_summarizer(rollup_parts):
    store, dag, config = rollup_parts
    scope = "session-a"
    target_day = date(2026, 7, 15)
    first = _add_node(dag, scope, target_day, "leaf fixture summary")
    second = _add_node(
        dag,
        scope,
        target_day - timedelta(days=1),
        "second fixture summary",
        latest_day=target_day,
    )
    _add_node(dag, scope, target_day - timedelta(days=1), "older summary")
    calls = []

    def summarize(text, **kwargs):
        calls.append((text, kwargs))
        return "deterministic daily rollup", 1

    result = build_day(store, dag, config, scope, target_day, summarizer=summarize)

    assert result is not None
    assert result["summary"] == "deterministic daily rollup"
    assert result["token_count"] == count_tokens("deterministic daily rollup")
    assert result["source_node_ids"] == [first, second]
    assert "leaf fixture summary" in calls[0][0]
    assert "second fixture summary" in calls[0][0]
    assert "older summary" not in calls[0][0]
    assert calls[0][1]["token_budget"] == config.rollup_daily_target_tokens
    assert calls[0][1]["l3_truncate_tokens"] == config.rollup_daily_max_tokens


@pytest.mark.parametrize("build", [build_day, build_week, build_month])
def test_rollup_copy_omits_source_numbers(rollup_parts, build):
    store, dag, config = rollup_parts
    config.rollup_daily_max_tokens = config.rollup_aggregate_max_tokens = 500
    day = date(2026, 6, 1)  # Monday
    node = _add_node(dag, "paint", day, "Green.\n#12-15, 2026-06-01\nExpand for details about: paint")
    if build != build_day:
        _ready(store, "day", day.isoformat(), "paint", summary="Green.", source_ids=[node], fingerprint="green")
    row = build(store, dag, config, "paint", day, summarizer=lambda text, **kw: (text, 1))
    assert row["summary"] == f"[Summary node {node}]\nGreen.\nExpand for details about: paint"


def test_build_day_routes_configured_summary_reasoning_effort(rollup_parts):
    store, dag, config = rollup_parts
    scope = "session-reasoning"
    target_day = date(2026, 7, 15)
    config.summary_reasoning_effort = "high"
    _add_node(dag, scope, target_day, "leaf fixture summary")
    calls = []

    def summarize(text, **kwargs):
        calls.append((text, kwargs))
        return "reasoned daily rollup", 1

    result = build_day(store, dag, config, scope, target_day, summarizer=summarize)

    assert result is not None
    assert calls[0][1]["reasoning_effort"] == "high"


def test_build_day_honors_target_and_hard_cap_after_oversize_result(rollup_parts):
    store, dag, config = rollup_parts
    scope = "session-budget"
    target_day = date(2026, 7, 15)
    config.rollup_daily_target_tokens = 8
    config.rollup_daily_max_tokens = 10
    _add_node(dag, scope, target_day, "source material " * 100)
    calls = []

    def summarize(text, **kwargs):
        calls.append((text, kwargs))
        if len(calls) == 1:
            return "oversize " * 30, 1
        return "bounded fallback", 2  # #669: a level 3 cut is not stored

    result = build_day(store, dag, config, scope, target_day, summarizer=summarize)

    assert result is not None
    assert result["summary"] == "bounded fallback"
    assert result["token_count"] <= config.rollup_daily_max_tokens
    assert len(calls) == 2
    assert all(call[1]["token_budget"] == config.rollup_daily_target_tokens for call in calls)
    assert all(call[1]["l3_truncate_tokens"] == config.rollup_daily_max_tokens for call in calls)


def test_week_requires_all_content_dailies_ready_before_publishing(rollup_parts):
    # Both Monday and Tuesday have summary-node content, so a week must not
    # publish while Tuesday's daily is stale; it publishes only once every
    # content day has a ready daily (maintainer #388 blocker 5).
    store, dag, config = rollup_parts
    scope = "session-aggregate"
    monday = date(2026, 7, 13)
    tuesday = monday + timedelta(days=1)
    monday_node = _add_node(dag, scope, monday, "monday node")
    tuesday_node = _add_node(dag, scope, tuesday, "tuesday node")
    _ready(
        store, "day", monday.isoformat(), scope,
        summary="ready monday daily", source_ids=[monday_node], fingerprint="monday-v1",
    )
    _ready(
        store, "day", tuesday.isoformat(), scope,
        summary="stale tuesday daily", source_ids=[tuesday_node], fingerprint="tuesday-v1",
    )
    store.mark_stale_for_day(tuesday, scope)
    seen_text = []

    def summarize(text, **_kwargs):
        seen_text.append(text)
        return f"aggregate version {len(seen_text)}", 1

    # Tuesday is a content day but not ready -> the week is left incomplete.
    blocked = build_week(store, dag, config, scope, monday, summarizer=summarize)
    assert blocked is None
    assert seen_text == []
    incomplete_row = store.get_rollup("week", monday.isoformat(), scope)
    assert incomplete_row["status"] == "stale"
    assert "incomplete" in (incomplete_row["error"] or "")

    # Rebuild Tuesday's daily; now every content day is ready and the week builds.
    rebuilt_daily = build_day(
        store, dag, config, scope, tuesday,
        summarizer=lambda _text, **_kwargs: ("ready tuesday rebuilt", 1),
    )
    assert rebuilt_daily is not None
    built = build_week(store, dag, config, scope, monday, summarizer=summarize)

    assert built is not None
    assert "monday node" in seen_text[0]
    assert "tuesday node" in seen_text[0]
    assert built["source_node_ids"] == [monday_node, tuesday_node]
    assert built["status"] == "ready"


def test_rebuilding_a_daily_stales_its_containing_week_and_month(rollup_parts):
    # A daily rebuild must invalidate any already-published week/month so they
    # never stay ready against an outdated day (maintainer #388 blocker 5).
    store, dag, config = rollup_parts
    scope = "session-cascade"
    monday = date(2026, 7, 13)
    monday_node = _add_node(dag, scope, monday, "monday node")
    _ready(
        store, "week", monday.isoformat(), scope,
        summary="published week", source_ids=[monday_node], fingerprint="week-v1",
    )
    _ready(
        store, "month", date(2026, 7, 1).isoformat(), scope,
        summary="published month", source_ids=[monday_node], fingerprint="month-v1",
    )

    rebuilt = build_day(
        store, dag, config, scope, monday,
        summarizer=lambda _text, **_kwargs: ("fresh monday daily", 1),
    )
    assert rebuilt is not None
    assert store.get_rollup("week", monday.isoformat(), scope)["status"] == "stale"
    assert store.get_rollup("month", date(2026, 7, 1).isoformat(), scope)["status"] == "stale"


def test_month_aggregate_never_queries_dag_when_ready_dailies_exist(rollup_parts, monkeypatch):
    store, dag, config = rollup_parts
    scope = "session-month"
    month_start = date(2026, 7, 1)
    node_id = _add_node(dag, scope, month_start, "first source")
    _ready(
        store,
        "day",
        month_start.isoformat(),
        scope,
        summary="first daily",
        source_ids=[node_id],
        fingerprint="day-one",
    )
    monkeypatch.setattr(
        dag,
        "get_session_nodes",
        lambda *_args, **_kwargs: pytest.fail("aggregate queried DAG nodes"),
    )

    result = build_month(
        store,
        dag,
        config,
        scope,
        month_start,
        summarizer=lambda _text, **_kwargs: ("monthly", 1),
    )

    assert result is not None
    assert result["source_node_ids"] == [node_id]


def test_builder_failure_is_marked_failed_and_does_not_raise(rollup_parts):
    store, dag, config = rollup_parts
    scope = "session-failure"
    target_day = date(2026, 7, 15)
    _add_node(dag, scope, target_day, "source summary")

    def fail(_text, **_kwargs):
        raise RuntimeError("summarizer unavailable")

    result = build_day(store, dag, config, scope, target_day, summarizer=fail)

    assert result is None
    failed = store.get_rollup("day", target_day.isoformat(), scope)
    assert failed is not None
    assert failed["status"] == "failed"
    assert "summarizer unavailable" in failed["error"]


@pytest.mark.parametrize("coverage_on", [False, True])
@pytest.mark.parametrize("remainder", ["", "\n \t\n", "\nRollup text."])
def test_rollup_keeps_the_returned_text(rollup_parts, coverage_on, remainder):
    store, dag, config = rollup_parts
    config.summary_coverage_line = coverage_on
    scope = "coverage-rollup"
    day = date(2026, 7, 15)
    _add_node(dag, scope, day, "source summary")
    output = "Covers: time unknown (#12 to #15)." + remainder
    result = build_day(store, dag, config, scope, day, summarizer=lambda _text, **_kwargs: (output, 1))
    assert result["status"] == "ready"
    assert result["summary"] == output


def test_empty_builds_have_zero_store_side_effects(rollup_parts):
    store, dag, config = rollup_parts

    assert build_day(store, dag, config, "empty", date(2026, 7, 15)) is None
    assert build_week(store, dag, config, "empty", date(2026, 7, 13)) is None
    assert store.connection.execute("SELECT COUNT(*) FROM lcm_rollups").fetchone()[0] == 0


def _merge_weekend(dag, scope, friday, sunday, leaves):
    return dag.add_node(SummaryNode(
        session_id=scope, depth=1, summary="weekend facts",
        token_count=4, source_token_count=8, source_ids=leaves, source_type="nodes",
        created_at=_timestamp(sunday), earliest_at=_timestamp(friday, 8),
        latest_at=_timestamp(sunday, 22),
    ))


def test_week_defers_when_inflight_merge_adds_a_content_day(rollup_parts, rollup_clock):
    store, dag, config = rollup_parts
    scope = "inflight-merge"
    monday = date(2026, 7, 13)
    friday = monday + timedelta(days=4)
    saturday = monday + timedelta(days=5)
    sunday = monday + timedelta(days=6)
    rollup_clock[0] = datetime(2026, 7, 21, 12, tzinfo=timezone.utc)
    leaves = [_add_node(dag, scope, day, "daily facts") for day in (friday, sunday)]

    def summarize(_text, **_kwargs):
        return "summary fixture", 1

    for day in (friday, sunday):
        assert build_day(store, dag, config, scope, day, summarizer=summarize)["status"] == "ready"
    assert store.get_rollup("day", saturday.isoformat(), scope) is None
    parents = []

    def merge_during_summary(_text, **_kwargs):
        parents.append(_merge_weekend(dag, scope, friday, sunday, leaves))
        return "week fixture", 1

    assert build_week(store, dag, config, scope, monday, summarizer=merge_during_summary) is None
    assert len(parents) == 1
    deferred = store.get_rollup("week", monday.isoformat(), scope)
    assert deferred["status"] == "stale"
    assert store.connection.execute(
        "SELECT failed_at FROM lcm_rollups WHERE rollup_id = ?", (deferred["rollup_id"],),
    ).fetchone()[0] is None
    assert saturday.isoformat() in deferred["error"]
    assert store.get_rollup("day", saturday.isoformat(), scope)["status"] == "stale"

    assert build_day(store, dag, config, scope, saturday, summarizer=summarize)["status"] == "ready"
    week = build_week(store, dag, config, scope, monday, summarizer=summarize)
    assert week["status"] == "ready"
    assert week["source_node_ids"] == parents


def test_plain_pass_preserves_base_candidate_queries(tmp_path, monkeypatch, rollup_clock):
    monkeypatch.setattr(builder_module, "monotonic", lambda: 0.0)
    queries = []
    with closing(SummaryDAG(tmp_path / "rollup.db")) as dag:
        dag.connection.set_trace_callback(queries.append)
        try:
            assert run_rollup_maintenance(dag, LCMConfig(), "rollup-turns") == 0
        finally:
            dag.connection.set_trace_callback(None)

    pending = ("'rollup-turns'", "'2026-07-17'", "'2026-07-17T11:00:00+00:00'", "64")
    failed = (pending[0], "'2026-07-17T11:59:30+00:00'", *pending[1:])
    assert [query.strip() for query in queries] == [
        query.replace("?", "{}").format(*params).strip()
        for query, params in (
            (builder_module._PENDING_ROLLUPS_SQL, pending),
            (builder_module._PENDING_AGGREGATES_SQL, pending),
            (builder_module._FAILED_ROLLUPS_SQL, failed),
            (builder_module._FAILED_AGGREGATES_SQL, failed),
        )
    ]


def test_maintenance_builds_missing_day_spanned_by_merge(rollup_parts, monkeypatch, rollup_clock):
    store, dag, config = rollup_parts
    scope = "merge-gap"
    friday = date(2026, 7, 17)
    saturday = friday + timedelta(days=1)
    sunday = friday + timedelta(days=2)
    leaves = [
        _add_node(dag, scope, friday, "friday facts"),
        _add_node(dag, scope, sunday, "sunday facts"),
    ]
    parent = _merge_weekend(dag, scope, friday, sunday, leaves)
    store.drain_invalidations()
    assert store.get_rollup("day", saturday.isoformat(), scope) is None
    rollup_clock[0] = datetime(2026, 8, 2, 12, tzinfo=timezone.utc)
    config.rollup_builds_per_pass = 2
    monkeypatch.setattr(
        builder_module, "summarize_with_escalation", lambda _text, **_kwargs: ("rollup fixture", 1),
    )

    for _ in range(4):
        run_rollup_maintenance(dag, config, scope)
        rollup_clock[0] += timedelta(minutes=61)

    day = store.get_rollup("day", saturday.isoformat(), scope)
    assert day is not None
    assert day["status"] == "ready"
    assert day["source_node_ids"] == [parent]
    assert store.get_rollup("week", "2026-07-13", scope)["status"] == "ready"
    assert store.get_rollup("month", "2026-07-01", scope)["status"] == "ready"


def test_maintenance_prioritizes_old_day_and_skips_deferred_build_slots(
    rollup_parts, monkeypatch, rollup_clock,
):
    store, dag, config = rollup_parts
    scope = "stale-day-priority"
    rollup_clock[0] = datetime(2026, 7, 25, 12, tzinfo=timezone.utc)
    config.rollup_builds_per_pass = 2
    monkeypatch.setattr(
        builder_module, "summarize_with_escalation", lambda _text, **_kwargs: ("rollup fixture", 1),
    )
    weeks = ("2026-07-06", "2026-07-13")
    for week in weeks:
        friday = date.fromisoformat(week) + timedelta(days=4)
        sunday = friday + timedelta(days=2)
        leaves = [
            _add_node(dag, scope, friday, "friday facts"),
            _add_node(dag, scope, sunday, "sunday facts"),
        ]
        for day in (friday, sunday):
            assert build_day(store, dag, config, scope, day)["status"] == "ready"
        _merge_weekend(dag, scope, friday, sunday, leaves)

    old_day = "2026-07-02"
    _add_node(dag, scope, date.fromisoformat(old_day), "late leaf on an old day")

    assert run_rollup_maintenance(dag, config, scope) == 2
    assert store.get_rollup("day", old_day, scope)["status"] == "ready"
    for week in weeks:
        assert "incomplete" in store.get_rollup("week", week, scope)["error"]
    assert store.get_rollup("week", "2026-06-29", scope)["status"] == "ready"


@pytest.mark.parametrize("month_open", [False, True])
def test_operator_rebuild_all_refreshes_queued_month(
    rollup_parts, monkeypatch, rollup_clock, month_open,
):
    store, dag, config = rollup_parts
    config.temporal_rollups_enabled = True
    config.embeddings_enabled = False
    config.rollup_builds_per_pass = 2
    scope = "operator-rebuild"
    targets = {"day": "2026-07-15", "week": "2026-07-13", "month": "2026-07-01"}
    rollup_clock[0] = datetime(2026, 7, 25, 12, tzinfo=timezone.utc)
    if not month_open:
        rollup_clock[0] += timedelta(days=14)
    monkeypatch.setattr(
        builder_module, "summarize_with_escalation", lambda _text, **_kwargs: ("old text", 1),
    )
    engine = LCMEngine(config=config)
    try:
        engine.on_session_start(scope, conversation_id=scope)
        assert engine.drain_rollup_maintenance(timeout=WAIT_SECONDS)
        _add_node(dag, scope, date.fromisoformat(targets["day"]), "unchanged source")
        for builder, start in zip((build_day, build_week, build_month), targets.values()):
            assert builder(store, dag, config, scope, start)["summary"] == "old text"

        rollup_clock[0] += timedelta(hours=2)
        monkeypatch.setattr(
            builder_module, "summarize_with_escalation", lambda _text, **_kwargs: ("new text", 1),
        )
        report = handle_lcm_command("rollups rebuild all 2026-07-15", engine)
        assert "- month 2026-07-01: stale (bounded; not attempted)" in report
        assert store.get_rollup("month", targets["month"], scope)["status"] == "stale"

        run_rollup_maintenance(engine._dag, config, scope)
        if month_open:
            assert store.get_rollup("month", targets["month"], scope)["status"] == "stale"
            rollup_clock[0] = datetime(2026, 8, 2, 12, tzinfo=timezone.utc)
            run_rollup_maintenance(engine._dag, config, scope)

        for kind, start in targets.items():
            row = store.get_rollup(kind, start, scope)
            assert (row["status"], row["summary"]) == ("ready", "new text")
    finally:
        engine.shutdown()


@pytest.mark.parametrize("publications", [1, 10])
def test_automatic_pass_leaves_the_open_day_stale(tmp_path, monkeypatch, rollup_clock, publications):
    db_path = tmp_path / "open-rollup.db"
    config = LCMConfig(
        database_path=str(db_path), temporal_rollups_enabled=True, embeddings_enabled=False,
    )
    engine = LCMEngine(config=config)
    store = RollupStore(db_path)
    scope = "open-day"
    today = rollup_clock[0].date()
    attempts = []

    def summarize(text, **_kwargs):
        attempts.append(text)
        return "open day fixture", 1

    monkeypatch.setattr(builder_module, "summarize_with_escalation", summarize)
    try:
        engine.on_session_start(scope, conversation_id="open-conversation")
        assert engine.drain_rollup_maintenance(timeout=WAIT_SECONDS)
        for i in range(publications):
            node_id = _add_node(engine._dag, scope, today, f"open leaf {i}")
            engine._invalidate_rollups_for_published_node(engine._dag.get_node(node_id))
        assert engine.drain_rollup_maintenance(timeout=WAIT_SECONDS)
        assert attempts == []

        engine._bind_lifecycle_state(scope, conversation_id="open-conversation")
        assert engine.drain_rollup_maintenance(timeout=WAIT_SECONDS)
        assert attempts == []
        assert store.get_rollup("day", today.isoformat(), scope)["status"] == "stale"
        assert build_day(store, engine._dag, config, scope, today)["status"] == "ready"
        assert len(attempts) == 1
    finally:
        store.close()
        engine.shutdown()


@pytest.mark.parametrize("mode", ["ordinary", "seed", "catchup"])
def test_maintenance_takes_day_at_exclusive_end(rollup_parts, monkeypatch, rollup_clock, mode):
    store, dag, config = rollup_parts
    scope = "exact-end"
    day = date(2026, 7, 16)
    start = day.isoformat()
    when = _timestamp(day, 9)
    with closing(MessageStore(dag.db_path)) as messages, monkeypatch.context() as clock_patch:
        clock_patch.setattr("hermes_lcm.store.time.time", lambda: when)
        assert messages.append(scope, {"role": "user", "content": "fixture", "timestamp": when}) == 1
    node_id = _add_node(dag, scope, day, "end boundary source")
    attempts = []

    def summarize(text, **_kwargs):
        attempts.append(text)
        return "summary fixture", 1

    monkeypatch.setattr(builder_module, "summarize_with_escalation", summarize)
    config.rollup_builds_per_pass = 1
    rollup_clock[0] = datetime(2026, 7, 16, 23, 45, tzinfo=timezone.utc)
    if mode == "seed":
        store.drain_invalidations()
        with store.connection:
            store.connection.execute("DELETE FROM lcm_rollups WHERE scope = ?", (scope,))
    if mode == "catchup":
        cutoff = (rollup_clock[0] - timedelta(hours=1)).isoformat()
        assert build_day(store, dag, config, scope, day, attempt_cutoff=cutoff)["status"] == "ready"
        with dag.connection:
            dag.connection.execute("UPDATE summary_nodes SET summary = 'changed source' WHERE node_id = ?", (node_id,))
    attempts.clear()

    rollup_clock[0] = datetime(2026, 7, 17, tzinfo=timezone.utc)
    count = run_rollup_maintenance(
        dag, config, scope, seed=(("day", start),) if mode == "seed" else (),
        after_compaction=mode == "catchup",
    )

    assert count == len(attempts) == 1
    assert store.get_rollup("day", start, scope)["status"] == "ready"


def test_aggregate_seeds_gap_at_exclusive_end(rollup_parts, rollup_clock):
    store, dag, config = rollup_parts
    scope = "exact-end-gap"
    friday, sunday = date(2026, 7, 17), date(2026, 7, 19)
    leaves = [_add_node(dag, scope, day, "leaf fixture") for day in (friday, sunday)]
    _merge_weekend(dag, scope, friday, sunday, leaves)
    rollup_clock[0] = datetime(2026, 7, 19, tzinfo=timezone.utc)

    assert build_week(store, dag, config, scope, friday, summarizer=pytest.fail) is None
    assert store.get_rollup("day", "2026-07-18", scope)["status"] == "stale"


def test_publication_staleness_and_bounded_bind_maintenance(tmp_path, monkeypatch, rollup_clock):
    # Raw ingest ALONE must not stale rollups (maintainer #388 P1): a period is
    # staled only when a covering summary node is PUBLISHED. Then background
    # bind maintenance rebuilds up to rollup_builds_per_pass targets, leaving the rest
    # durably stale for the next pass.
    db_path = tmp_path / "engine-rollups.db"
    config = LCMConfig(
        database_path=str(db_path),
        temporal_rollups_enabled=True,
        rollup_builds_per_pass=2,
        embeddings_enabled=False,
    )
    engine = LCMEngine(config=config)
    scope = "temporal-session"
    rollup_clock[0] = datetime(2026, 8, 18, 12, tzinfo=timezone.utc)
    closed_day = date(2026, 7, 15)
    week_start = closed_day - timedelta(days=closed_day.weekday())
    month_start = closed_day.replace(day=1)
    try:
        engine.on_session_start(scope, conversation_id="temporal-conversation")
        assert engine.drain_rollup_maintenance(timeout=WAIT_SECONDS)
        node_id = _add_node(engine._dag, scope, closed_day, "initial source node")
        store = RollupStore(db_path)
        try:
            for kind, start in (
                ("day", closed_day),
                ("week", week_start),
                ("month", month_start),
            ):
                _ready(
                    store,
                    kind,
                    start.isoformat(),
                    scope,
                    summary=f"old {kind}",
                    source_ids=[node_id],
                    fingerprint=f"old-{kind}",
                )

            # Raw ingest does not stale rollups: no covering summary was published.
            engine.ingest([{"role": "user", "content": "raw ingest alone must not stale"}])
            assert [
                store.get_rollup(kind, start.isoformat(), scope)["status"]
                for kind, start in (("day", closed_day), ("week", week_start), ("month", month_start))
            ] == ["ready", "ready", "ready"]

            rollup_clock[0] += timedelta(hours=1)
            # Publishing a later summary covering the day is the staleness signal.
            later_id = _add_node(engine._dag, scope, closed_day, "later source node")
            with monkeypatch.context() as publication:
                # Observe the synchronous drain separately from the later bind.
                publication.setattr(engine, "_schedule_rollup_maintenance", lambda *_: None)
                engine._invalidate_rollups_for_published_node(engine._dag.get_node(later_id))
            assert [
                store.get_rollup(kind, start.isoformat(), scope)["status"]
                for kind, start in (("day", closed_day), ("week", week_start), ("month", month_start))
            ] == ["stale", "stale", "stale"]

            monkeypatch.setattr(
                builder_module,
                "summarize_with_escalation",
                lambda _text, **_kwargs: ("rebuilt rollup", 1),
            )
            engine._bind_lifecycle_state(scope, conversation_id="temporal-conversation")
            assert engine.drain_rollup_maintenance(timeout=WAIT_SECONDS)

            statuses = [
                store.get_rollup(kind, start.isoformat(), scope)["status"]
                for kind, start in (("day", closed_day), ("week", week_start), ("month", month_start))
            ]
            assert statuses.count("ready") == 2
            assert statuses.count("stale") == 1
            assert statuses[0] == "ready"
        finally:
            store.close()
    finally:
        engine.shutdown()


def test_never_built_stale_day_is_automatically_built(rollup_parts, monkeypatch):
    store, dag, config = rollup_parts
    scope = "session-never-built"
    target_day = date(2026, 7, 15)
    _add_node(dag, scope, target_day, "source for first automatic build")
    store.mark_stale_for_day(target_day, scope)
    config.rollup_builds_per_pass = 1
    monkeypatch.setattr(
        builder_module,
        "summarize_with_escalation",
        lambda _text, **_kwargs: ("first daily rollup", 1),
    )

    assert run_rollup_maintenance(dag, config, scope) == 1
    assert store.get_rollup("day", target_day.isoformat(), scope)["status"] == "ready"


def test_failed_rollup_retry_honors_backoff(rollup_parts, monkeypatch):
    store, dag, config = rollup_parts
    scope = "session-retry"
    old_day = date(2026, 7, 14)
    recent_day = date(2026, 7, 15)
    _add_node(dag, scope, old_day, "old failed source")
    _add_node(dag, scope, recent_day, "recent failed source")
    store.drain_invalidations(event_limit=256, day_budget=256)
    old_token = store.upsert_building("day", old_day.isoformat(), scope)
    recent_token = store.upsert_building("day", recent_day.isoformat(), scope)
    old_id = old_token.rollup_id
    store.mark_failed(old_token, "old failure")
    store.mark_failed(recent_token, "recent failure")
    store.connection.execute(
        "UPDATE lcm_rollups SET failed_at = ?, built_at = ? WHERE rollup_id = ?",
        ("2026-07-15T00:00:00+00:00", "2026-07-14T23:59:59+00:00", old_id),
    )
    store.connection.commit()
    config.rollup_builds_per_pass = 1
    monkeypatch.setattr(
        builder_module,
        "summarize_with_escalation",
        lambda _text, **_kwargs: ("retried daily", 1),
    )

    assert run_rollup_maintenance(dag, config, scope) == 1
    assert store.get_rollup("day", old_day.isoformat(), scope)["status"] == "ready"
    assert store.get_rollup("day", recent_day.isoformat(), scope)["status"] == "failed"


def test_maintenance_restores_do_not_use_summary_slots(rollup_parts, monkeypatch, rollup_clock):
    store, dag, config = rollup_parts
    scope = "restore-budget"
    rollup_clock[0] = datetime(2026, 8, 10, 12, tzinfo=timezone.utc)
    model_day = date(2026, 6, 29)
    restorable_days = [date(2026, 7, 13) + timedelta(days=offset) for offset in range(6)]
    attempts = []

    def summarize(text, **_kwargs):
        attempts.append(text)
        return "summary fixture", 1

    monkeypatch.setattr(builder_module, "summarize_with_escalation", summarize)
    for day in [model_day, *restorable_days]:
        _add_node(dag, scope, day, f"source for {day}")
        assert build_day(store, dag, config, scope, day)["status"] == "ready"
    rollup_clock[0] += timedelta(minutes=61)
    for day in restorable_days:
        store.mark_stale_for_day(day, scope)
    _add_node(dag, scope, model_day, "older day needs a new summary")
    attempts.clear()

    count = run_rollup_maintenance(dag, config, scope)

    assert store.get_rollup("day", model_day.isoformat(), scope)["status"] == "ready"
    assert all(store.get_rollup("day", day.isoformat(), scope)["status"] == "ready" for day in restorable_days)
    assert any("older day needs a new summary" in text for text in attempts)
    assert 1 <= count == len(attempts) <= config.rollup_builds_per_pass


def test_maintenance_budget_stops_before_starting_next_build(rollup_parts, monkeypatch):
    store, dag, config = rollup_parts
    scope = "session-budget-stop"
    for offset in range(2):
        target_day = date(2026, 7, 14) + timedelta(days=offset)
        _add_node(dag, scope, target_day, f"source {offset}")
        store.mark_stale_for_day(target_day, scope)
    config.rollup_builds_per_pass = 2
    config.rollup_maintenance_budget_ms = 5
    now = [0.0]
    monkeypatch.setattr(builder_module, "monotonic", lambda: now[0])
    monkeypatch.setattr(
        builder_module,
        "summarize_with_escalation",
        lambda _text, **_kwargs: (now.__setitem__(0, 0.006) or "budgeted daily", 1),
    )

    assert run_rollup_maintenance(dag, config, scope) == 1
    statuses = [
        store.get_rollup("day", (date(2026, 7, 14) + timedelta(days=offset)).isoformat(), scope)["status"]
        for offset in range(2)
    ]
    assert statuses == ["stale", "ready"]


def test_session_start_does_not_wait_for_slow_rollup_provider(tmp_path, monkeypatch):
    db_path = tmp_path / "async-session-start.db"
    config = LCMConfig(
        database_path=str(db_path),
        temporal_rollups_enabled=True,
        rollup_builds_per_pass=1,
    )
    engine = LCMEngine(config=config)
    scope = "slow-rollup-session"
    target_day = date(2026, 7, 15)
    provider_started = threading.Event()
    release_provider = threading.Event()

    def slow_summarizer(_text, **_kwargs):
        provider_started.set()
        if not release_provider.wait():
            raise AssertionError("test did not release slow rollup provider")
        return "completed in background", 1

    original_drain = engine.drain_rollup_maintenance

    def no_drain(timeout=None):
        pytest.fail(f"lifecycle path unexpectedly drained maintenance with timeout={timeout!r}")

    monkeypatch.setattr(engine, "drain_rollup_maintenance", no_drain)
    try:
        _add_node(engine._dag, scope, target_day, "source for slow rollup")
        store = RollupStore(db_path)
        try:
            store.mark_stale_for_day(target_day, scope)
            monkeypatch.setattr(
                builder_module,
                "summarize_with_escalation",
                slow_summarizer,
            )

            returns_while_blocked(
                lambda: engine.on_session_start(scope, conversation_id="slow-rollup-conversation"),
                release_provider,
            )
            assert provider_started.wait(timeout=WAIT_SECONDS)
            release_provider.set()
            assert original_drain(timeout=WAIT_SECONDS)
            assert store.get_rollup("day", target_day.isoformat(), scope)["status"] == "ready"
        finally:
            store.close()
    finally:
        monkeypatch.setattr(engine, "drain_rollup_maintenance", original_drain)
        release_provider.set()
        engine.shutdown()


@pytest.mark.latency
def test_session_start_does_not_wait_for_slow_rollup_provider_latency(tmp_path, monkeypatch):
    db_path = tmp_path / "async-session-start.db"
    config = LCMConfig(
        database_path=str(db_path),
        temporal_rollups_enabled=True,
        rollup_builds_per_pass=1,
    )
    engine = LCMEngine(config=config)
    scope = "slow-rollup-session"
    target_day = date(2026, 7, 15)
    provider_started = threading.Event()
    release_provider = threading.Event()

    def slow_summarizer(_text, **_kwargs):
        provider_started.set()
        if not release_provider.wait(timeout=WAIT_SECONDS):
            raise AssertionError("test did not release slow rollup provider")
        return "completed in background", 1

    try:
        _add_node(engine._dag, scope, target_day, "source for slow rollup")
        store = RollupStore(db_path)
        try:
            store.mark_stale_for_day(target_day, scope)
            monkeypatch.setattr(
                builder_module,
                "summarize_with_escalation",
                slow_summarizer,
            )

            # Earlier tests' heap stays out of the timed call (a full collection cost about 1 s on CI, #2573).
            with earlier_heap_frozen():
                started_at = time.monotonic()
                engine.on_session_start(scope, conversation_id="slow-rollup-conversation")
                bind_elapsed = time.monotonic() - started_at

            assert bind_elapsed < SESSION_START_BAR
            assert provider_started.wait(timeout=WAIT_SECONDS)
            release_provider.set()
            assert engine.drain_rollup_maintenance(timeout=WAIT_SECONDS)
            assert store.get_rollup("day", target_day.isoformat(), scope)["status"] == "ready"
        finally:
            store.close()
    finally:
        release_provider.set()
        engine.shutdown()


def test_rollup_background_maintenance_deduplicates_rapid_scope_binds(
    tmp_path,
    monkeypatch,
):
    config = LCMConfig(
        database_path=str(tmp_path / "deduplicated-maintenance.db"),
        temporal_rollups_enabled=True,
    )
    engine = LCMEngine(config=config)
    scope = "deduplicated-scope"
    first_pass_started = threading.Event()
    release_first_pass = threading.Event()
    call_threads: list[int] = []
    active_calls = 0
    maximum_active_calls = 0
    calls_lock = threading.Lock()

    def controlled_maintenance(dag, _config, called_scope, **_kwargs):
        nonlocal active_calls, maximum_active_calls
        assert dag is not engine._dag
        assert dag.connection is not engine._dag.connection
        assert called_scope == scope
        with calls_lock:
            call_threads.append(threading.get_ident())
            active_calls += 1
            maximum_active_calls = max(maximum_active_calls, active_calls)
            call_number = len(call_threads)
        try:
            if call_number == 1:
                first_pass_started.set()
                if not release_first_pass.wait(timeout=WAIT_SECONDS):
                    raise AssertionError("test did not release first maintenance pass")
            return 0
        finally:
            with calls_lock:
                active_calls -= 1

    monkeypatch.setattr(
        engine_module,
        "run_rollup_maintenance",
        controlled_maintenance,
    )
    try:
        engine.on_session_start(scope, conversation_id="deduplicated-conversation")
        assert first_pass_started.wait(timeout=WAIT_SECONDS)

        for _ in range(20):
            engine._bind_lifecycle_state(
                scope,
                conversation_id="deduplicated-conversation",
            )

        release_first_pass.set()
        assert engine.drain_rollup_maintenance(timeout=WAIT_SECONDS)
        assert len(call_threads) == 2
        assert len(set(call_threads)) == 1
        assert maximum_active_calls == 1
    finally:
        release_first_pass.set()
        engine.shutdown()


def test_rollup_background_scheduler_bounds_distinct_pending_scopes():
    scheduler = maintenance_scheduler._RollupMaintenanceScheduler(max_pending_jobs=2)
    first_started = threading.Event()
    release_first = threading.Event()
    completed: list[str] = []

    def blocking_first():
        first_started.set()
        if not release_first.wait(timeout=WAIT_SECONDS):
            raise AssertionError("test did not release first scheduler job")
        completed.append("active")

    try:
        assert scheduler.schedule(("db", "active"), blocking_first)
        assert first_started.wait(timeout=WAIT_SECONDS)
        assert scheduler.schedule(
            ("db", "queued-1"),
            lambda: completed.append("queued-1"),
        )
        assert scheduler.schedule(
            ("db", "queued-2"),
            lambda: completed.append("queued-2"),
        )
        assert not scheduler.schedule(
            ("db", "overflow"),
            lambda: completed.append("overflow"),
        )
    finally:
        release_first.set()

    assert scheduler.drain(
        {
            ("db", "active"),
            ("db", "queued-1"),
            ("db", "queued-2"),
        },
        timeout=WAIT_SECONDS,
    )
    assert completed == ["active", "queued-1", "queued-2"]

    # Rejection is bounded deferral, not a poisoned key: a later session bind
    # can offer the same durable stale scope again once capacity is available.
    assert scheduler.schedule(
        ("db", "overflow"),
        lambda: completed.append("overflow"),
    )
    assert scheduler.drain({("db", "overflow")}, timeout=WAIT_SECONDS)
    assert completed == ["active", "queued-1", "queued-2", "overflow"]


def test_rollup_scheduler_reserves_active_follow_up_when_queue_is_full():
    scheduler = maintenance_scheduler._RollupMaintenanceScheduler(max_pending_jobs=1)
    first_started = threading.Event()
    release_first = threading.Event()
    completed: list[str] = []

    def blocking_first():
        first_started.set()
        if not release_first.wait(timeout=WAIT_SECONDS):
            raise AssertionError("test did not release first scheduler job")
        completed.append("active-1")

    try:
        assert scheduler.schedule(("db", "active"), blocking_first)
        assert first_started.wait(timeout=WAIT_SECONDS)
        assert scheduler.schedule(
            ("db", "queued"),
            lambda: completed.append("queued"),
        )
        assert scheduler.schedule(
            ("db", "active"),
            lambda: completed.append("active-2"),
        )
    finally:
        release_first.set()

    assert scheduler.drain(
        {("db", "active"), ("db", "queued")},
        timeout=WAIT_SECONDS,
    )
    assert completed == ["active-1", "active-2", "queued"]


def test_rollup_scheduler_follow_up_slot_is_single_and_queue_fair():
    scheduler = maintenance_scheduler._RollupMaintenanceScheduler(max_pending_jobs=1)
    a1_started = threading.Event()
    release_a1 = threading.Event()
    a2_started = threading.Event()
    release_a2 = threading.Event()
    b1_started = threading.Event()
    release_b1 = threading.Event()
    completed: list[str] = []

    def blocking(label, started, release):
        def run():
            started.set()
            if not release.wait(timeout=WAIT_SECONDS):
                raise AssertionError(f"test did not release {label}")
            completed.append(label)

        return run

    try:
        assert scheduler.schedule(
            ("db", "a"),
            blocking("a-1", a1_started, release_a1),
        )
        assert a1_started.wait(timeout=WAIT_SECONDS)
        assert scheduler.schedule(
            ("db", "b"),
            blocking("b-1", b1_started, release_b1),
        )
        assert scheduler.schedule(
            ("db", "a"),
            blocking("a-2", a2_started, release_a2),
        )

        release_a1.set()
        assert a2_started.wait(timeout=WAIT_SECONDS)
        # The immediate follow-up is already consuming the one literal slot;
        # another request is subject to the normal bounded queue instead of
        # accumulating hidden follow-up state.
        assert not scheduler.schedule(
            ("db", "a"),
            lambda: completed.append("a-3"),
        )
        assert scheduler._follow_up_key is None
        assert scheduler._follow_up_job is None

        release_a2.set()
        assert b1_started.wait(timeout=WAIT_SECONDS)
        assert scheduler.schedule(
            ("db", "c"),
            lambda: completed.append("c"),
        )
        assert scheduler.schedule(
            ("db", "b"),
            lambda: completed.append("b-2"),
        )
    finally:
        release_a1.set()
        release_a2.set()
        release_b1.set()

    assert scheduler.drain(
        {("db", "a"), ("db", "b"), ("db", "c")},
        timeout=WAIT_SECONDS,
    )
    assert completed == ["a-1", "a-2", "b-1", "b-2", "c"]
    assert scheduler._follow_up_key is None
    assert scheduler._follow_up_job is None


def test_rollup_scheduler_releases_completed_owner_keys():
    scheduler = maintenance_scheduler._RollupMaintenanceScheduler(max_pending_jobs=2)
    owner = object()
    completed: list[int] = []

    for index in range(128):
        key = ("db", f"ephemeral-{index}")
        assert scheduler.schedule(
            key,
            lambda index=index: completed.append(index),
            owner=owner,
        )
        assert scheduler.drain_owner(owner, timeout=WAIT_SECONDS)
        assert owner not in scheduler._owned_keys
        assert key not in scheduler._key_owners

    assert completed == list(range(128))


def test_rollup_scheduler_runs_same_key_after_cancelled_job():
    scheduler = maintenance_scheduler._RollupMaintenanceScheduler(max_pending_jobs=1)
    key = ("db", "cancelled")
    first_started = threading.Event()
    second_ran = threading.Event()

    def cancelled_job():
        first_started.set()
        raise asyncio.CancelledError("forced maintenance cancellation")

    assert scheduler.schedule(key, cancelled_job)
    assert first_started.wait(timeout=WAIT_SECONDS)
    assert scheduler.drain({key}, timeout=WAIT_SECONDS)

    assert scheduler.schedule(key, second_ran.set)
    assert scheduler.drain({key}, timeout=WAIT_SECONDS)
    assert second_ran.is_set()


def test_rollup_scheduler_operator_exclusion_is_bounded_and_defers_maintenance():
    scheduler = maintenance_scheduler._RollupMaintenanceScheduler(max_pending_jobs=1)
    operator_key = ("db", "operator")
    completed: list[str] = []

    assert scheduler.try_acquire_exclusive(operator_key)
    assert not scheduler.try_acquire_exclusive(operator_key)
    assert not scheduler.try_acquire_exclusive(("db", "second-operator"))
    assert not scheduler.schedule(
        operator_key,
        lambda: completed.append("raced"),
    )
    assert not scheduler.drain({operator_key}, timeout=0)

    scheduler.release_exclusive(operator_key)
    assert scheduler.drain({operator_key}, timeout=0)
    assert scheduler.schedule(
        operator_key,
        lambda: completed.append("after-release"),
    )
    assert scheduler.drain({operator_key}, timeout=WAIT_SECONDS)
    assert completed == ["after-release"]


@pytest.mark.parametrize("after_compaction, has_seed", [(False, False), (True, False), (False, True), (True, True)])
def test_refused_rollup_request_logs_dropped_work(tmp_path, caplog, after_compaction, has_seed):
    db_path = tmp_path / "operator-lease.db"
    config = LCMConfig(database_path=str(db_path), temporal_rollups_enabled=True, embeddings_enabled=False)
    engine = LCMEngine(config=config, hermes_home=str(tmp_path / "home"))
    scope = "scope-for-operator-lease"
    seed = (("day", "2026-07-18"),) if has_seed else ()
    lease = engine.try_acquire_rollup_operator_lease(scope)
    assert lease is not None
    try:
        with caplog.at_level(logging.INFO):
            engine._schedule_rollup_maintenance(scope, seed=seed, after_compaction=after_compaction)
        assert any("rebuild owns" in record.getMessage() for record in caplog.records)
        dropped = [record for record in caplog.records if "dropped rollup request" in record.getMessage()]
        assert len(dropped) == int(after_compaction or has_seed)
        if dropped:
            assert dropped[0].levelno == logging.INFO
            message = dropped[0].getMessage()
            assert f"catch-up={after_compaction} seeds={len(seed)}" in message
            assert f"scope={hashlib.sha256(scope.encode()).hexdigest()[:16]}" in message
            assert scope not in message
            assert str(db_path) not in message
    finally:
        engine.release_rollup_operator_lease(lease)
        engine.shutdown()


def test_rollup_background_failure_is_logged_without_breaking_bind(
    tmp_path,
    monkeypatch,
    caplog,
):
    config = LCMConfig(
        database_path=str(tmp_path / "failed-background-maintenance.db"),
        temporal_rollups_enabled=True,
    )
    engine = LCMEngine(config=config)

    def fail_maintenance(*_args, **_kwargs):
        raise RuntimeError("forced background maintenance failure")

    monkeypatch.setattr(engine_module, "run_rollup_maintenance", fail_maintenance)
    caplog.set_level("WARNING", logger="hermes_lcm.engine")
    try:
        engine.on_session_start(
            "failed-maintenance-scope",
            conversation_id="failed-maintenance-conversation",
        )
        assert engine.drain_rollup_maintenance(timeout=WAIT_SECONDS)
        assert engine.bound_session_id == "failed-maintenance-scope"
        assert "background temporal rollup maintenance failed" in caplog.text
        assert "forced background maintenance failure" in caplog.text
    finally:
        engine.shutdown()


def test_engine_shutdown_does_not_wait_for_background_rollup_provider(
    tmp_path,
    monkeypatch,
):
    config = LCMConfig(
        database_path=str(tmp_path / "shutdown-background-maintenance.db"),
        temporal_rollups_enabled=True,
    )
    engine = LCMEngine(config=config)
    maintenance_started = threading.Event()
    release_maintenance = threading.Event()

    def blocking_maintenance(*_args, **_kwargs):
        maintenance_started.set()
        if not release_maintenance.wait():
            raise AssertionError("test did not release background maintenance")
        return 0

    monkeypatch.setattr(
        engine_module,
        "run_rollup_maintenance",
        blocking_maintenance,
    )
    original_drain = engine.drain_rollup_maintenance

    def no_drain(timeout=None):
        pytest.fail(f"lifecycle path unexpectedly drained maintenance with timeout={timeout!r}")

    monkeypatch.setattr(engine, "drain_rollup_maintenance", no_drain)
    try:
        engine.on_session_start(
            "shutdown-maintenance-scope",
            conversation_id="shutdown-maintenance-conversation",
        )
        assert maintenance_started.wait(timeout=WAIT_SECONDS)

        returns_while_blocked(engine.shutdown, release_maintenance)
    finally:
        monkeypatch.setattr(engine, "drain_rollup_maintenance", original_drain)
        release_maintenance.set()
        assert original_drain(timeout=WAIT_SECONDS)


@pytest.mark.latency
def test_engine_shutdown_does_not_wait_for_background_rollup_provider_latency(
    tmp_path,
    monkeypatch,
):
    config = LCMConfig(
        database_path=str(tmp_path / "shutdown-background-maintenance.db"),
        temporal_rollups_enabled=True,
    )
    engine = LCMEngine(config=config)
    maintenance_started = threading.Event()
    release_maintenance = threading.Event()

    def blocking_maintenance(*_args, **_kwargs):
        maintenance_started.set()
        if not release_maintenance.wait(timeout=WAIT_SECONDS):
            raise AssertionError("test did not release background maintenance")
        return 0

    monkeypatch.setattr(
        engine_module,
        "run_rollup_maintenance",
        blocking_maintenance,
    )
    try:
        engine.on_session_start(
            "shutdown-maintenance-scope",
            conversation_id="shutdown-maintenance-conversation",
        )
        assert maintenance_started.wait(timeout=WAIT_SECONDS)

        started_at = time.monotonic()
        engine.shutdown()
        shutdown_elapsed = time.monotonic() - started_at

        assert shutdown_elapsed < 0.15
    finally:
        release_maintenance.set()
        assert engine.drain_rollup_maintenance(timeout=WAIT_SECONDS)


def test_pending_maintenance_query_uses_partial_index(rollup_parts):
    store, _dag, _config = rollup_parts
    store.mark_stale_for_day("2026-07-15", "query-plan")

    plan = store.connection.execute(
        "EXPLAIN QUERY PLAN " + _PENDING_ROLLUPS_SQL,
        ("query-plan", "2026-07-17", "2026-07-17T11:00:00+00:00", 2),
    ).fetchall()

    assert any("idx_lcm_rollups_stale_day" in str(row[3]) for row in plan)


def test_session_reset_stales_rollups_referencing_deleted_nodes(tmp_path):
    db_path = tmp_path / "reset-rollups.db"
    config = LCMConfig(
        database_path=str(db_path),
        temporal_rollups_enabled=True,
        new_session_retain_depth=0,
    )
    engine = LCMEngine(config=config)
    scope = "reset-session"
    try:
        engine.on_session_start(scope, conversation_id="reset-conversation")
        assert engine.drain_rollup_maintenance(timeout=WAIT_SECONDS)
        node_id = _add_node(engine._dag, scope, date(2026, 7, 15), "deleted source")
        store = RollupStore(db_path)
        try:
            _ready(
                store,
                "day",
                "2026-07-15",
                scope,
                summary="summary referencing deleted node",
                source_ids=[node_id],
                fingerprint="deleted-node",
            )

            engine.on_session_reset()

            assert engine._dag.get_session_nodes(scope) == []
            store.drain_invalidations(event_limit=256, day_budget=256)
            assert store.get_rollup("day", "2026-07-15", scope)["status"] == "stale"
        finally:
            store.close()
    finally:
        engine.shutdown()


def test_flag_off_skips_rollup_maintenance(tmp_path, monkeypatch):
    config = LCMConfig(
        database_path=str(tmp_path / "flag-off.db"),
        temporal_rollups_enabled=False,
    )
    calls = []
    monkeypatch.setattr(
        engine_module,
        "run_rollup_maintenance",
        lambda *_args, **_kwargs: calls.append("maintenance"),
    )
    engine = LCMEngine(config=config)
    try:
        engine.on_session_start("flag-off-session", conversation_id="flag-off-conversation")
        engine.ingest([{"role": "user", "content": "stored without rollup queries"}])
        engine._bind_lifecycle_state("flag-off-session", conversation_id="flag-off-conversation")
        assert calls == []
    finally:
        engine.shutdown()


@pytest.mark.parametrize("gate", ["disabled", "ignored", "stateless"])
def test_rollup_scheduler_gates_all_entry_points(tmp_path, monkeypatch, gate):
    config = LCMConfig(
        database_path=str(tmp_path / "rollup-gates.db"),
        temporal_rollups_enabled=gate != "disabled", embeddings_enabled=False,
    )
    engine = LCMEngine(config=config)
    scope = "gated-scope"
    day = date(2026, 7, 15)
    schedules = []
    monkeypatch.setattr(
        maintenance_scheduler._ROLLUP_MAINTENANCE_SCHEDULER, "schedule",
        lambda key, *_args, **_kwargs: schedules.append(key),
    )
    try:
        engine._session_ignored = gate == "ignored"
        engine._session_stateless = gate == "stateless"
        engine._bind_lifecycle_state(scope, conversation_id="gated-conversation")
        node_id = _add_node(engine._dag, scope, day, "gated leaf")
        engine._invalidate_rollups_for_published_node(engine._dag.get_node(node_id))
        _request_recent_seeds(engine, scope, [
            SimpleNamespace(
                start=datetime.combine(day, datetime.min.time(), tzinfo=timezone.utc),
                miss="absent", sources=SimpleNamespace(uncertain=False, nodes=[SimpleNamespace(session_id=scope)]),
            )
        ])
        # Also call the common entry point directly so bind's own gate cannot
        # disguise a missing gate here.
        engine._schedule_rollup_maintenance(scope)
        assert schedules == []
    finally:
        engine.shutdown()


def test_closed_leaf_publication_schedules_after_drain(tmp_path, monkeypatch, rollup_clock):
    db_path = tmp_path / "leaf-schedule.db"
    config = LCMConfig(
        database_path=str(db_path), temporal_rollups_enabled=True,
        embeddings_enabled=False, rollup_builds_per_pass=1,
    )
    engine = LCMEngine(config=config)
    store = RollupStore(db_path)
    scope = "leaf-scope"
    day = rollup_clock[0].date() - timedelta(days=3)
    pending_at_schedule = []
    scheduler = maintenance_scheduler._ROLLUP_MAINTENANCE_SCHEDULER
    real_schedule = scheduler.schedule

    def observe_schedule(*args, **kwargs):
        pending_at_schedule.append(store.has_pending_invalidations(scope))
        return real_schedule(*args, **kwargs)

    monkeypatch.setattr(
        builder_module, "summarize_with_escalation", lambda *_args, **_kwargs: ("closed daily", 1),
    )
    try:
        engine.on_session_start(scope, conversation_id="leaf-conversation")
        assert engine.drain_rollup_maintenance(timeout=WAIT_SECONDS)
        monkeypatch.setattr(scheduler, "schedule", observe_schedule)
        node_id = _add_node(engine._dag, scope, day, "published leaf")
        engine._invalidate_rollups_for_published_node(engine._dag.get_node(node_id))
        assert engine.drain_rollup_maintenance(timeout=WAIT_SECONDS)
        assert store.get_rollup("day", day.isoformat(), scope)["status"] == "ready"
        assert pending_at_schedule == [False]
    finally:
        store.close()
        engine.shutdown()


def test_in_memory_rollup_warning_occurs_once_per_bind(caplog):
    config = LCMConfig(
        database_path=":memory:", temporal_rollups_enabled=True, embeddings_enabled=False,
    )
    engine = LCMEngine(config=config)
    scope = "in-memory-rollups"
    try:
        for expected in (1, 2):
            engine.on_session_start(scope, conversation_id=scope)
            for _ in range(3):
                node_id = _add_node(engine._dag, scope, date(2026, 7, 15), "published leaf")
                engine._invalidate_rollups_for_published_node(engine._dag.get_node(node_id))
            engine._schedule_rollup_maintenance(scope, seed=(("day", "2026-07-15"),))
            assert caplog.text.count("an isolated in-memory SQLite database") == expected
    finally:
        engine.shutdown()


@pytest.mark.parametrize("queue_full", [False, True], ids=["seed-overflow", "job-overflow"])
def test_rollup_scheduler_carries_seed_overflow_in_newest_order(tmp_path, monkeypatch, queue_full):
    config = LCMConfig(
        database_path=str(tmp_path / "capped-seeds.db"),
        temporal_rollups_enabled=True, embeddings_enabled=False,
    )
    engine = LCMEngine(config=config)
    scheduler = maintenance_scheduler._ROLLUP_MAINTENANCE_SCHEDULER
    blocker_started = threading.Event()
    release_blocker = threading.Event()
    received = []

    def blocker():
        blocker_started.set()
        assert release_blocker.wait(timeout=WAIT_SECONDS)

    def maintain(_dag, _config, _scope, *, seed, **_kwargs):
        received.append(seed)

    monkeypatch.setattr(engine_module, "run_rollup_maintenance", maintain)
    starts = tuple(("day", (date(2026, 1, 1) + timedelta(days=n)).isoformat()) for n in range(100))
    try:
        assert scheduler.schedule(("seed-cap-test", "blocker"), blocker)
        assert blocker_started.wait(timeout=WAIT_SECONDS)
        if queue_full:
            monkeypatch.setattr(scheduler, "_max_pending_jobs", 1)
            assert scheduler.schedule(("seed-cap-test", "queued"), lambda: None)
        engine._schedule_rollup_maintenance("seed-cap", seed=starts[:31])
        for offset in (31, 46, 61, 76):
            engine._schedule_rollup_maintenance("seed-cap", seed=starts[offset:offset + 20])
        release_blocker.set()
        assert engine.drain_rollup_maintenance(timeout=WAIT_SECONDS)
        newest = tuple(reversed(starts[:96]))
        assert received == [newest[:64], newest[64:]]
    finally:
        release_blocker.set()
        engine.shutdown()


def test_reader_seeds_merge_into_queued_pass_and_build_newest_first(
    tmp_path, monkeypatch, rollup_clock,
):
    db_path = tmp_path / "queued-seeds.db"
    config = LCMConfig(
        database_path=str(db_path), temporal_rollups_enabled=True,
        embeddings_enabled=False, rollup_builds_per_pass=1,
    )
    engine = LCMEngine(config=config)
    store = RollupStore(db_path)
    scheduler = maintenance_scheduler._ROLLUP_MAINTENANCE_SCHEDULER
    blocker_started = threading.Event()
    release_blocker = threading.Event()
    scope = "seed-scope"
    today = rollup_clock[0].date()
    older, newer, missing = (today - timedelta(days=n) for n in (5, 3, 2))
    attempts = []

    def blocker():
        blocker_started.set()
        assert release_blocker.wait(timeout=WAIT_SECONDS)

    def summarize(text, **_kwargs):
        attempts.append(text)
        return "seeded daily", 1

    monkeypatch.setattr(builder_module, "summarize_with_escalation", summarize)
    try:
        for day in (older, newer, today):
            _add_node(engine._dag, scope, day, f"source for {day}")
        _add_node(engine._dag, "other-scope", missing, "wrong-scope leaf")
        store.drain_invalidations()
        with store.connection:
            store.connection.execute("DELETE FROM lcm_rollups WHERE scope = ?", (scope,))

        assert scheduler.schedule(("seed-test", "blocker"), blocker)
        assert blocker_started.wait(timeout=WAIT_SECONDS)
        engine.on_session_start(scope, conversation_id="seed-conversation")
        _request_recent_seeds(engine, scope, [
            SimpleNamespace(
                start=datetime.combine(older, datetime.min.time(), tzinfo=timezone.utc),
                miss="absent", sources=SimpleNamespace(uncertain=False, nodes=[SimpleNamespace(session_id=scope)]),
            )
        ])
        engine._schedule_rollup_maintenance(scope, seed=(
            ("day", today.isoformat()), ("day", missing.isoformat()), ("day", newer.isoformat()),
        ))
        release_blocker.set()
        assert engine.drain_rollup_maintenance(timeout=WAIT_SECONDS)
        assert len(attempts) == 1
        assert str(newer) in attempts[0]
        assert store.get_rollup("day", newer.isoformat(), scope)["status"] == "ready"
        assert store.get_rollup("day", older.isoformat(), scope)["status"] == "stale"
        assert store.get_rollup("day", today.isoformat(), scope) is None
        assert store.get_rollup("day", missing.isoformat(), scope) is None

        engine._schedule_rollup_maintenance(scope, seed=(("day", newer.isoformat()),))
        assert engine.drain_rollup_maintenance(timeout=WAIT_SECONDS)
        assert len(attempts) == 2
        assert str(older) in attempts[1]
    finally:
        release_blocker.set()
        engine.drain_rollup_maintenance(timeout=WAIT_SECONDS)
        store.close()
        engine.shutdown()


def test_by_day_reader_skips_seeds_in_stateless_thread(tmp_path, monkeypatch, rollup_clock):
    db_path = tmp_path / "stateless-seeds.db"
    config = LCMConfig(database_path=str(db_path), temporal_rollups_enabled=True, embeddings_enabled=False)
    engine = LCMEngine(config=config, hermes_home=str(tmp_path / "home"))
    scope = "reader-seeds"
    day = rollup_clock[0].date() - timedelta(days=1)
    calls = []

    def schedule(scope, *, seed=()):
        calls.append((scope, seed))

    monkeypatch.setattr(recent, "datetime", builder_module.datetime)
    try:
        engine.on_session_start(scope, conversation_id=scope)
        assert engine.drain_rollup_maintenance(WAIT_SECONDS)
        when = _timestamp(day, 9)
        with monkeypatch.context() as clock_patch:
            clock_patch.setattr("hermes_lcm.store.time.time", lambda: when)
            assert engine._store.append(scope, {"role": "user", "content": "fixture", "timestamp": when}) == 1
        _add_node(engine._dag, scope, day, "closed day facts")
        monkeypatch.setattr(engine, "_schedule_rollup_maintenance", schedule)
        args = {"period": f"date:{day.isoformat()}"}
        monkeypatch.setattr(recent, "monotonic", lambda: 0.0)  # On a slow machine the half second ends an answer early.

        engine._mark_thread_context_stateless("helper-session")
        stateless = recent.lcm_recent(args, engine=engine)
        assert calls == []

        engine._clear_thread_context_stateless("helper-session")
        assert recent.lcm_recent(args, engine=engine) == stateless
        assert calls == [(scope, (("day", day.isoformat()),))]
    finally:
        engine.shutdown()


def test_closed_day_with_an_uncovered_message_waits_24_hours(
    tmp_path, monkeypatch, rollup_clock,
):
    db_path = tmp_path / "coverage-wait.db"
    config = LCMConfig(
        database_path=str(db_path), temporal_rollups_enabled=True,
        embeddings_enabled=False, rollup_builds_per_pass=1,
    )
    engine = LCMEngine(config=config)
    store = RollupStore(db_path)
    scope = "coverage-wait"
    day = date(2026, 7, 15)
    closed_at = datetime(2026, 7, 16, tzinfo=timezone.utc)
    attempts = []

    def summarize(text, **_kwargs):
        attempts.append(text)
        return "covered daily", 1

    monkeypatch.setattr(builder_module, "summarize_with_escalation", summarize)
    try:
        covered = engine._store.append(scope, {"role": "user", "content": "covered fixture"})
        uncovered = engine._store.append(scope, {"role": "user", "content": "uncovered fixture"})
        with store.connection:
            store.connection.executemany(
                "UPDATE messages SET timestamp = ? WHERE store_id = ?",
                [(_timestamp(day), covered), (_timestamp(day, 13), uncovered)],
            )
        engine._dag.add_node(SummaryNode(
            session_id=scope, depth=0, summary="partial source",
            token_count=4, source_token_count=8, source_ids=[covered], source_type="messages",
            created_at=_timestamp(day), earliest_at=_timestamp(day), latest_at=_timestamp(day),
        ))
        rollup_clock[0] = closed_at + timedelta(hours=23, minutes=59)
        assert run_rollup_maintenance(engine._dag, config, scope) == 0
        assert store.get_rollup("day", day.isoformat(), scope)["status"] == "stale"
        assert attempts == []

        rollup_clock[0] = closed_at + timedelta(hours=24)
        assert run_rollup_maintenance(engine._dag, config, scope) == 1
        assert store.get_rollup("day", day.isoformat(), scope)["status"] == "ready"
        assert len(attempts) == 1
    finally:
        store.close()
        engine.shutdown()


def test_automatic_claim_cooldown_survives_two_engines_and_restart(
    tmp_path, monkeypatch, rollup_clock,
):
    db_path = tmp_path / "cooldown.db"
    config = LCMConfig(
        database_path=str(db_path), temporal_rollups_enabled=True,
        embeddings_enabled=False, rollup_builds_per_pass=1,
        summary_model="primary-model", summary_fallback_models=("fallback-model",),
    )
    store = RollupStore(db_path)
    engines = [LCMEngine(config=config) for _ in range(2)]
    day = rollup_clock[0].date() - timedelta(days=3)
    scope = "cooldown"
    attempts = []
    claims = []
    before_claim = threading.Barrier(2, timeout=WAIT_SECONDS)
    real_claim = RollupStore.upsert_building

    def observe_claim(*args, **kwargs):
        if before_claim is not None:
            before_claim.wait()
        token = real_claim(*args, **kwargs)
        if token is not None:
            claims.append(token.generation)
        return token

    def provider(_prompt, _max_tokens, model="", **_kwargs):
        attempts.append(model)
        return "" if model == "primary-model" else "charged fallback"

    def maintain(engine):
        return run_rollup_maintenance(
            engine._dag, config, scope, spend_guard=engine._rollup_spend_guard,
        )

    monkeypatch.setattr(RollupStore, "upsert_building", observe_claim)
    monkeypatch.setattr(escalation_module, "_call_llm_for_summary", provider)
    try:
        _add_node(engines[0]._dag, scope, day, "initial summary fixture " * 15)
        store.drain_invalidations()
        with ThreadPoolExecutor(max_workers=2) as pool:
            assert sorted(pool.map(maintain, engines)) == [0, 1]
        before_claim = None
        assert len(claims) == 1
        assert attempts == ["primary-model", "fallback-model"]
        assert store.get_rollup("day", day.isoformat(), scope)["status"] == "ready"

        _add_node(engines[0]._dag, scope, day, "late summary fixture " * 15)
        store.drain_invalidations()
        for engine in engines:
            engine.shutdown()
        engines = [LCMEngine(config=config)]
        rollup_clock[0] += timedelta(minutes=59)
        assert maintain(engines[0]) == 0
        assert len(claims) == 1
        assert len(attempts) == 2
        assert store.get_rollup("day", day.isoformat(), scope)["status"] == "stale"

        rollup_clock[0] += timedelta(minutes=1)
        assert maintain(engines[0]) == 1
        assert len(claims) == 2
        assert attempts == ["primary-model", "fallback-model"] * 2
    finally:
        for engine in engines:
            engine.shutdown()
        store.close()


@pytest.mark.parametrize("publish_during_attempt", [False, True])
def test_closed_day_can_retry_once_after_compaction_within_cooldown(
    tmp_path, monkeypatch, rollup_clock, publish_during_attempt,
):
    db_path = tmp_path / "complete-day.db"
    config = LCMConfig(
        database_path=str(db_path), temporal_rollups_enabled=True,
        embeddings_enabled=False, rollup_builds_per_pass=1,
    )
    engine = LCMEngine(config=config)
    store = RollupStore(db_path)
    scope = "complete-day"
    day = rollup_clock[0].date() - timedelta(days=3)
    attempts = []
    second_node = None

    def add_message(content):
        store_id = engine._store.append(scope, {"role": "user", "content": content})
        with store.connection:
            store.connection.execute(
                "UPDATE messages SET timestamp = ? WHERE store_id = ?", (_timestamp(day), store_id),
            )
        return store_id

    def publish(store_id, text):
        return engine._dag.add_node(SummaryNode(
            session_id=scope, depth=0, summary=text, token_count=4,
            source_token_count=8, source_ids=[store_id], source_type="messages",
            created_at=_timestamp(day), earliest_at=_timestamp(day), latest_at=_timestamp(day),
        ))

    def summarize(text, **_kwargs):
        nonlocal second_node
        attempts.append(text)
        if publish_during_attempt and len(attempts) == 1:
            second_node = publish(second, "second source")
        return "daily rollup", 1

    def finish_compaction(published_node):
        def compact(_engine, messages, *_args, **_kwargs):
            engine._invalidate_rollups_for_published_node(engine._dag.get_node(published_node()))
            return messages

        monkeypatch.setattr(engine_module.CompactionMixin, "compress", compact)
        engine.compress([])
        assert engine.drain_rollup_maintenance(timeout=WAIT_SECONDS)

    monkeypatch.setattr(builder_module, "summarize_with_escalation", summarize)
    try:
        first = add_message("first fixture")
        second = add_message("second fixture")
        publish(first, "first source")
        assert run_rollup_maintenance(engine._dag, config, scope) == 1
        assert len(attempts) == 1
        if not publish_during_attempt:
            assert store.get_rollup("day", day.isoformat(), scope)["status"] == "ready"

        finish_compaction(lambda: second_node or publish(second, "second source"))
        assert store.get_rollup("day", day.isoformat(), scope)["status"] == "ready"
        assert "first source" in attempts[1] and "second source" in attempts[1]

        finish_compaction(lambda: publish(add_message("late fixture"), "late source"))
        assert len(attempts) == 2
        assert store.get_rollup("day", day.isoformat(), scope)["status"] == "stale"
    finally:
        store.close()
        engine.shutdown()


@pytest.mark.parametrize(
    ("limit", "expected_builds"), [(None, [2, 2]), (1, [1, 1, 1, 1]), (None, [0])],
    ids=["default-limit", "one-per-pass", "closed-spend-guard"],
)
def test_post_compaction_drains_early_retries(
    tmp_path, monkeypatch, rollup_clock, limit, expected_builds,
):
    db_path = tmp_path / "catchup.db"
    config = LCMConfig(
        database_path=str(db_path), temporal_rollups_enabled=True, embeddings_enabled=False,
    )
    if limit is not None:
        config.rollup_builds_per_pass = limit
    rollup_clock[0] = datetime(2026, 8, 10, 12, tzinfo=timezone.utc)
    scope = "catchup"
    monday, tuesday = date(2026, 7, 13), date(2026, 7, 14)
    days = (monday, tuesday)
    periods = (
        ("day", monday.isoformat()), ("day", tuesday.isoformat()),
        ("week", monday.isoformat()), ("month", "2026-07-01"),
    )
    passes = []
    claims = []
    real_claim = RollupStore.upsert_building

    def observe_claim(store, kind, start, scope, **kwargs):
        token = real_claim(store, kind, start, scope, **kwargs)
        if token is not None:
            claims.append((kind, start, kwargs["catchup"]))
        return token

    def observe_pass(*args, **kwargs):
        count = run_rollup_maintenance(*args, **kwargs)
        passes.append((kwargs["after_compaction"], count))
        return count

    def publish_in_compaction(engine, messages, *_args, **_kwargs):
        for day in days:
            node_id = _add_node(engine._dag, scope, day, "another source")
            engine._invalidate_rollups_for_published_node(engine._dag.get_node(node_id))
        return messages

    monkeypatch.setattr(
        builder_module, "summarize_with_escalation", lambda *_args, **_kwargs: ("rollup", 1),
    )
    engine = LCMEngine(config=config)
    store = RollupStore(db_path)
    try:
        for day in days:
            _add_node(engine._dag, scope, day, "initial source")
        for (_, start), build in zip(periods, (build_day, build_day, build_week, build_month)):
            build(
                store, engine._dag, config, scope, start,
                attempt_cutoff=(rollup_clock[0] - timedelta(hours=1)).isoformat(),
            )
        assert all(store.get_rollup(kind, start, scope)["status"] == "ready" for kind, start in periods)
        if expected_builds == [0]:
            engine._rollup_spend_guard = SummarySpendGuard(max_calls=1)
            engine._rollup_spend_guard.record_call()
        monkeypatch.setattr(RollupStore, "upsert_building", observe_claim)
        monkeypatch.setattr(engine_module, "run_rollup_maintenance", observe_pass)
        monkeypatch.setattr(engine_module.CompactionMixin, "compress", publish_in_compaction)

        engine.compress([])
        assert engine.drain_rollup_maintenance(timeout=WAIT_SECONDS)
        assert passes == [(True, count) for count in expected_builds]
        if expected_builds == [0]:
            assert claims == []
            assert all(store.get_rollup(kind, start, scope)["status"] == "stale" for kind, start in periods)
        else:
            assert sorted(claims) == sorted((kind, start, True) for kind, start in periods)
            assert all(store.get_rollup(kind, start, scope)["status"] == "ready" for kind, start in periods)

            engine.compress([])
            assert engine.drain_rollup_maintenance(timeout=WAIT_SECONDS)
            assert passes == [(True, count) for count in [*expected_builds, 0]]
            assert len(claims) == len(periods)
            assert all(store.get_rollup(kind, start, scope)["status"] == "stale" for kind, start in periods)
    finally:
        store.close()
        engine.shutdown()


def test_catchup_callback_does_not_follow_storage_rebind(tmp_path, monkeypatch):
    old_home = tmp_path / "old-profile"
    new_home = tmp_path / "new-profile"
    config = LCMConfig(temporal_rollups_enabled=True, embeddings_enabled=False)
    engine = LCMEngine(config=config, hermes_home=str(old_home))
    scope = "catchup-rebind"
    entered = threading.Event()
    resume = threading.Event()
    completed = threading.Event()
    calls = []

    def maintain(dag, _config, _scope, *, on_catchup_remaining, **_kwargs):
        calls.append(dag.db_path)
        if len(calls) == 1:
            entered.set()
            if resume.wait(timeout=WAIT_SECONDS):
                on_catchup_remaining()
                completed.set()

    monkeypatch.setattr(engine_module, "run_rollup_maintenance", maintain)
    try:
        old_db = engine._dag.db_path
        engine._schedule_rollup_maintenance(scope, after_compaction=True)
        assert entered.wait(timeout=WAIT_SECONDS)
        assert engine._rebind_storage_for_home(str(new_home))
        assert engine._dag.db_path != old_db
        resume.set()
        assert engine.drain_rollup_maintenance(timeout=WAIT_SECONDS)
        assert completed.is_set()
        assert calls == [old_db]
    finally:
        resume.set()
        engine.drain_rollup_maintenance(timeout=WAIT_SECONDS)
        engine.shutdown()


def test_rollup_pass_checks_spend_before_claiming_the_next_row(
    rollup_parts, monkeypatch, rollup_clock,
):
    store, dag, config = rollup_parts
    config.summary_model = "primary-model"
    config.summary_fallback_models = ("fallback-model",)
    config.rollup_builds_per_pass = 2
    scope = "rollup-spend"
    older, newer = (rollup_clock[0].date() - timedelta(days=n) for n in (4, 3))
    for day in (older, newer):
        _add_node(dag, scope, day, "source summary fixture " * 15)
    attempts = []

    def provider(_prompt, _max_tokens, model="", **_kwargs):
        attempts.append(model)
        return "" if model == "primary-model" else "charged fallback"

    monkeypatch.setattr(escalation_module, "_call_llm_for_summary", provider)
    guard = SummarySpendGuard(max_calls=2)
    assert run_rollup_maintenance(dag, config, scope, spend_guard=guard) == 1
    assert attempts == ["primary-model", "fallback-model"]
    assert not guard.allows()
    assert store.get_rollup("day", newer.isoformat(), scope)["status"] == "ready"
    assert store.get_rollup("day", older.isoformat(), scope)["built_at"] is None


def test_publishing_summary_for_ready_day_marks_it_stale(rollup_parts):
    # Publication of a summary covering an already-ready day is the load-bearing
    # staleness signal (maintainer #388 blocker 1): the day (and its week/month)
    # go stale so a later summary cannot leave an older rollup apparently current.
    store, dag, config = rollup_parts
    scope = "session-publish"
    target_day = date(2026, 7, 15)
    node_id = _add_node(dag, scope, target_day, "already summarized")
    for kind, start in (("day", target_day), ("week", date(2026, 7, 13)), ("month", date(2026, 7, 1))):
        _ready(
            store, kind, start.isoformat(), scope,
            summary=f"ready {kind}", source_ids=[node_id], fingerprint=f"{kind}-v1",
        )

    later_node = _add_node(dag, scope, target_day, "a newer summary covering the same day")
    latest_at = _timestamp(target_day, 22)
    from hermes_lcm.rollup_builder import mark_stale_for_published_summary

    assert mark_stale_for_published_summary(dag, scope, latest_at, latest_at) == 3
    assert later_node  # published node exists
    assert store.get_rollup("day", target_day.isoformat(), scope)["status"] == "stale"
    assert store.get_rollup("week", "2026-07-13", scope)["status"] == "stale"
    assert store.get_rollup("month", "2026-07-01", scope)["status"] == "stale"


def test_engine_invalidates_rollups_when_a_node_is_published(tmp_path):
    db_path = tmp_path / "publish-hook.db"
    config = LCMConfig(database_path=str(db_path), temporal_rollups_enabled=True)
    engine = LCMEngine(config=config)
    scope = "publish-hook-session"
    target_day = date(2026, 7, 15)
    try:
        engine.on_session_start(scope, conversation_id="publish-hook-conversation")
        assert engine.drain_rollup_maintenance(timeout=WAIT_SECONDS)
        node_id = _add_node(engine._dag, scope, target_day, "published node")
        store = RollupStore(db_path)
        try:
            _ready(
                store, "day", target_day.isoformat(), scope,
                summary="ready day", source_ids=[node_id], fingerprint="day-v1",
            )
            later_id = _add_node(engine._dag, scope, target_day, "later published node")
            node = engine._dag.get_node(later_id)
            engine._invalidate_rollups_for_published_node(node)
            assert store.get_rollup("day", target_day.isoformat(), scope)["status"] == "stale"
        finally:
            store.close()
    finally:
        engine.shutdown()


def test_maintenance_reclaims_crashed_building_row_and_rebuilds(rollup_parts, monkeypatch):
    # A build that crashed leaves a 'building' row forever; maintenance reclaims
    # it once its lease has expired and rebuilds it (maintainer #388 blocker 2).
    store, dag, config = rollup_parts
    scope = "session-reclaim"
    target_day = date(2026, 7, 15)
    _add_node(dag, scope, target_day, "source for reclaimed build")
    store.upsert_building("day", target_day.isoformat(), scope)
    store.connection.execute(
        "UPDATE lcm_rollups SET lease_expires_at = ?, built_at = ? WHERE period_kind = 'day'",
        ("2000-01-01T00:00:00+00:00", "1999-12-31T23:45:00+00:00"),
    )
    store.connection.commit()
    config.rollup_builds_per_pass = 1
    monkeypatch.setattr(
        builder_module,
        "summarize_with_escalation",
        lambda _text, **_kwargs: ("reclaimed rebuild", 1),
    )

    assert run_rollup_maintenance(dag, config, scope) == 1
    assert store.get_rollup("day", target_day.isoformat(), scope)["status"] == "ready"


def test_rollup_builds_per_pass_config_default_and_environment(monkeypatch):
    assert LCMConfig().rollup_builds_per_pass == 2
    assert LCMConfig().rollup_maintenance_budget_ms == 5_000

    monkeypatch.setenv("LCM_ROLLUP_BUILDS_PER_PASS", "5")
    monkeypatch.setenv("LCM_ROLLUP_MAINTENANCE_BUDGET_MS", "750")

    assert LCMConfig.from_env().rollup_builds_per_pass == 5
    assert LCMConfig.from_env().rollup_maintenance_budget_ms == 750


# --- FIXSPEC3 generation-model + staleness + dedup + scope additions -----------


def test_build_day_captures_token_before_reading_sources(rollup_parts, monkeypatch):
    # The build lease must be claimed BEFORE the source snapshot is read, so an
    # invalidation between snapshot and claim cannot escape the generation CAS
    # (maintainer #388 capture-token-first).
    store, dag, config = rollup_parts
    scope = "session-order"
    day = date(2026, 7, 15)
    _add_node(dag, scope, day, "ordered content")
    order: list[str] = []
    real_claim = store.upsert_building
    real_sources = builder_module._daily_sources

    def spy_claim(*args, **kwargs):
        order.append("claim")
        return real_claim(*args, **kwargs)

    def spy_sources(*args, **kwargs):
        order.append("sources")
        return real_sources(*args, **kwargs)

    monkeypatch.setattr(store, "upsert_building", spy_claim)
    monkeypatch.setattr(builder_module, "_daily_sources", spy_sources)

    build_day(store, dag, config, scope, day, summarizer=lambda _t, **_k: ("daily", 1))
    assert order[:2] == ["claim", "sources"]


@pytest.mark.parametrize("concurrent_publish", [False, True])
def test_stale_day_reuses_published_text_without_a_provider_attempt(
    rollup_parts, monkeypatch, rollup_clock, concurrent_publish,
):
    store, dag, config = rollup_parts
    scope = "reuse"
    day = date(2026, 7, 15)
    node_id = _add_node(dag, scope, day, "unchanged source")
    original = build_day(
        store, dag, config, scope, day,
        summarizer=lambda *_args, **_kwargs: ("original daily", 1),
    )
    store.mark_stale_for_day(day, scope)
    attempt_cutoff = rollup_clock[0].isoformat()
    rollup_clock[0] += timedelta(hours=1)
    attempts = []
    real_sources = builder_module._daily_sources
    real_publish = store.mark_ready
    published = []

    def read_sources(*args, **kwargs):
        if concurrent_publish:
            other = RollupStore(dag.db_path)
            try:
                token = other.upsert_building("day", day.isoformat(), scope)
                assert other.mark_ready(
                    token, "concurrent daily", 3, [node_id], original["source_fingerprint"],
                )
            finally:
                other.close()
        return real_sources(*args, **kwargs)

    def publish(*args):
        result = real_publish(*args)
        published.append(result)
        return result

    def summarize(text, **_kwargs):
        attempts.append(text)
        return "unexpected rebuild", 1

    monkeypatch.setattr(builder_module, "_daily_sources", read_sources)
    monkeypatch.setattr(store, "mark_ready", publish)
    row = build_day(
        store, dag, config, scope, day, summarizer=summarize, attempt_cutoff=attempt_cutoff,
    )

    assert attempts == []
    assert published == [not concurrent_publish]
    assert row["status"] == "ready"
    assert row["summary"] == ("concurrent daily" if concurrent_publish else "original daily")
    assert row["source_fingerprint"] == original["source_fingerprint"]
    assert row["source_node_ids"] == [node_id]


@pytest.mark.parametrize("kind", ["day", "week"])
@pytest.mark.parametrize("lower_ceiling", [False, True])
def test_stale_rollup_reuse_respects_current_ceiling(rollup_parts, rollup_clock, kind, lower_ceiling):
    store, dag, config = rollup_parts
    scope = "restore-ceiling"
    monday = date(2026, 7, 13)
    _add_node(dag, scope, monday, "unchanged source")
    original_text = "one two three four five six seven eight"

    def original_summary(_text, **_kwargs):
        return original_text, 1

    original = build_day(store, dag, config, scope, monday, summarizer=original_summary)
    if kind == "day":
        build = build_day
        ceiling_field = "rollup_daily_max_tokens"
        store.mark_stale_for_day(monday, scope)
    else:
        build = build_week
        ceiling_field = "rollup_aggregate_max_tokens"
        original = build(store, dag, config, scope, monday, summarizer=original_summary)
        store.stale_aggregates_for_day(monday, scope)
    assert original["summary"] == original_text
    assert original["token_count"] > 4
    if lower_ceiling:
        setattr(config, ceiling_field, 4)
    attempt_cutoff = rollup_clock[0].isoformat()
    rollup_clock[0] += timedelta(hours=1)
    ceilings = []

    def summarize(_text, **kwargs):
        ceilings.append(kwargs["l3_truncate_tokens"])
        return "short fixture", 1

    row = build(store, dag, config, scope, monday, summarizer=summarize, attempt_cutoff=attempt_cutoff)

    assert ceilings == ([4] if lower_ceiling else [])
    assert row["status"] == "ready"
    assert row["summary"] == ("short fixture" if lower_ceiling else original_text)
    assert row["token_count"] <= getattr(config, ceiling_field)
    assert row["source_fingerprint"] == original["source_fingerprint"]


def test_build_day_supersedes_invalidation_arriving_during_summarize(rollup_parts):
    store, dag, config = rollup_parts
    scope = "session-race"
    day = date(2026, 7, 15)
    _add_node(dag, scope, day, "racy content")

    def summarize(_text, **_kwargs):
        # An invalidation lands mid-build; the pre-invalidation token must not
        # publish stale content over it.
        store.mark_stale_for_day(day, scope)
        return "would-be daily", 1

    build_day(store, dag, config, scope, day, summarizer=summarize)
    row = store.get_rollup("day", day.isoformat(), scope)
    assert row["status"] == "stale"
    assert row["summary"] is None


def test_deletion_staleness_bumps_generation_and_supersedes_inflight(rollup_parts):
    store, dag, config = rollup_parts
    scope = "session-del"
    day = date(2026, 7, 15)
    node_id = _add_node(dag, scope, day, "to be deleted")
    store.drain_invalidations(event_limit=256, day_budget=256)
    token = store.upsert_building("day", day.isoformat(), scope)
    store.connection.execute(
        "INSERT INTO lcm_rollup_sources(rollup_id, node_id) VALUES(?, ?)",
        (token.rollup_id, node_id),
    )
    store.connection.commit()

    dag.connection.execute("DELETE FROM summary_nodes WHERE node_id=?", (node_id,))
    dag.connection.commit()
    # The delete trigger queued the invalidation; draining it stales the day.
    assert store.has_pending_invalidations(scope)
    assert store.drain_invalidations(event_limit=256, day_budget=256) == 1
    # The in-flight build cannot publish deleted-node content over the stale row.
    assert store.mark_ready(token, "deleted content", 1, [node_id], "fp") is False
    row = store.get_rollup("day", day.isoformat(), scope)
    assert row["status"] == "stale"
    assert row["generation"] == token.generation + 1


def test_no_source_stale_day_is_resolved_not_left_lingering(rollup_parts):
    store, dag, config = rollup_parts
    scope = "session-nosource"
    day = date(2026, 7, 15)
    # A stale day whose only sources were deleted: no summary node remains.
    store.mark_stale_for_day(day, scope)

    assert build_day(store, dag, config, scope, day) is None
    # The day row is cleared, not left stale forever consuming a build slot.
    assert store.get_rollup("day", day.isoformat(), scope) is None


def test_daily_sources_excludes_condensed_children_present_same_day(rollup_parts):
    store, dag, config = rollup_parts
    scope = "session-dedup"
    day = date(2026, 7, 15)
    child = _add_node(dag, scope, day, "child leaf summary")
    parent = dag.add_node(
        SummaryNode(
            session_id=scope,
            depth=1,
            summary="parent condensed summary",
            token_count=count_tokens("parent condensed summary"),
            source_token_count=10,
            source_ids=[child],
            source_type="nodes",
            created_at=_timestamp(day, 18),
            earliest_at=_timestamp(day, 8),
            latest_at=_timestamp(day, 22),
        )
    )
    captured: dict[str, str] = {}

    def summarize(text, **_kwargs):
        captured["text"] = text
        return "daily", 1

    result = build_day(store, dag, config, scope, day, summarizer=summarize)
    assert result["source_node_ids"] == [parent]
    assert "parent condensed summary" in captured["text"]
    assert "child leaf summary" not in captured["text"]


def test_raw_ingest_does_not_prebuild_then_publication_drives_stale(tmp_path, monkeypatch, rollup_clock):
    # Item 6 P1: raw ingest must not build/omit a rollup before its summary
    # exists; publication of the covering leaf is the sole staleness signal.
    db_path = tmp_path / "p1.db"
    config = LCMConfig(
        database_path=str(db_path),
        temporal_rollups_enabled=True,
        rollup_builds_per_pass=4,
        embeddings_enabled=False,
    )
    engine = LCMEngine(config=config)
    scope = "p1-session"
    day = rollup_clock[0].date()
    try:
        engine.on_session_start(scope, conversation_id="p1-conv")
        assert engine.drain_rollup_maintenance(timeout=WAIT_SECONDS)
        store = RollupStore(db_path)
        try:
            engine.ingest([{"role": "user", "content": "raw only, no summary yet"}])
            engine._bind_lifecycle_state(scope, conversation_id="p1-conv")
            assert engine.drain_rollup_maintenance(timeout=WAIT_SECONDS)
            assert store.get_rollup("day", day.isoformat(), scope) is None

            node_id = _add_node(engine._dag, scope, day, "published leaf summary")
            monkeypatch.setattr(
                builder_module,
                "summarize_with_escalation",
                lambda _t, **_k: ("rebuilt with leaf", 1),
            )
            engine._invalidate_rollups_for_published_node(engine._dag.get_node(node_id))
            assert engine.drain_rollup_maintenance(timeout=WAIT_SECONDS)
            assert store.get_rollup("day", day.isoformat(), scope)["status"] == "stale"

            rollup_clock[0] += timedelta(days=2)
            engine._bind_lifecycle_state(scope, conversation_id="p1-conv")
            assert engine.drain_rollup_maintenance(timeout=WAIT_SECONDS)
            built = store.get_rollup("day", day.isoformat(), scope)
            assert built["status"] == "ready"
            assert node_id in built["source_node_ids"]
        finally:
            store.close()
    finally:
        engine.shutdown()


def test_bypassed_session_skips_rollup_maintenance(tmp_path, monkeypatch):
    config = LCMConfig(
        database_path=str(tmp_path / "bypass.db"),
        temporal_rollups_enabled=True,
    )
    calls: list[str] = []
    monkeypatch.setattr(
        engine_module,
        "run_rollup_maintenance",
        lambda *_args, **_kwargs: calls.append("maintenance"),
    )
    engine = LCMEngine(config=config)
    try:
        engine.on_session_start("bypass-session", conversation_id="bypass-conv")
        assert engine.drain_rollup_maintenance(timeout=WAIT_SECONDS)
        calls.clear()

        engine._session_stateless = True
        engine._bind_lifecycle_state("bypass-session", conversation_id="bypass-conv")
        assert engine.drain_rollup_maintenance(timeout=WAIT_SECONDS)
        assert calls == []

        engine._session_stateless = False
        engine._session_ignored = True
        engine._bind_lifecycle_state("bypass-session", conversation_id="bypass-conv")
        assert engine.drain_rollup_maintenance(timeout=WAIT_SECONDS)
        assert calls == []

        engine._session_ignored = False
        engine._bind_lifecycle_state("bypass-session", conversation_id="bypass-conv")
        assert engine.drain_rollup_maintenance(timeout=WAIT_SECONDS)
        assert calls == ["maintenance"]
    finally:
        engine.shutdown()


def test_daily_frontier_does_not_duplicate_multiday_parent_lineage(rollup_parts):
    # Maintainer #388 B1 repro: a child covers Jul15; a parent condenses it
    # spanning Jul15-16. Keying dailies on latest_at put the child in Jul15's
    # source set and the parent in Jul16's, so adjacent dailies duplicated the
    # same covered leaf lineage. The interval-aware canonical frontier must
    # suppress the child (its parent covers it across the day boundary) so the
    # parent feeds both intersected days without duplicating the child lineage.
    store, dag, config = rollup_parts
    scope = "session-b1"
    jul15 = date(2026, 7, 15)
    jul16 = date(2026, 7, 16)
    child = _add_node(dag, scope, jul15, "child leaf covering jul15")
    parent = dag.add_node(
        SummaryNode(
            session_id=scope,
            depth=1,
            summary="parent spanning jul15-16",
            token_count=count_tokens("parent spanning jul15-16"),
            source_token_count=10,
            source_ids=[child],
            source_type="nodes",
            created_at=_timestamp(jul16, 18),
            earliest_at=_timestamp(jul15, 8),
            latest_at=_timestamp(jul16, 22),
        )
    )

    jul15_sources = builder_module._daily_sources(dag, scope, jul15)
    jul16_sources = builder_module._daily_sources(dag, scope, jul16)
    jul15_ids = {source["node_id"] for source in jul15_sources}
    jul16_ids = {source["node_id"] for source in jul16_sources}

    # The child is suppressed everywhere; the canonical parent participates in
    # every day its full interval intersects.
    assert child not in jul15_ids and child not in jul16_ids
    assert jul16_ids == {parent}
    assert jul15_ids == {parent}
    assert builder_module._days_with_content(dag, scope, jul15, jul16) == {
        jul15.isoformat(), jul16.isoformat()
    }


def test_canonical_frontier_collapses_identical_sibling_lineage_independent_of_order():
    child = periods_module.CoverageNode(node_id=1, depth=0)
    higher_id = periods_module.CoverageNode(
        node_id=3, depth=1, source_node_ids=(1,)
    )
    lower_id = periods_module.CoverageNode(
        node_id=2, depth=1, source_node_ids=(1,)
    )

    forward = periods_module.canonical_frontier([child, higher_id, lower_id])
    reverse = periods_module.canonical_frontier([lower_id, higher_id, child])

    assert [node.node_id for node in forward] == [2]
    assert [node.node_id for node in reverse] == [2]


def test_canonical_frontier_uses_transitive_terminal_lineage_and_superset():
    leaf_one = periods_module.CoverageNode(node_id=1, depth=0)
    leaf_two = periods_module.CoverageNode(node_id=2, depth=0)
    grandparent = periods_module.CoverageNode(node_id=4, depth=2)
    lineage = {4: (3, 2), 3: (1,), 2: (), 1: ()}

    frontier = periods_module.canonical_frontier(
        [leaf_one, leaf_two, grandparent], source_lineage=lineage
    )

    assert [node.node_id for node in frontier] == [4]


def test_canonical_frontier_rejects_partial_terminal_lineage_overlap():
    left = periods_module.CoverageNode(
        node_id=4, depth=1, source_node_ids=(1, 2)
    )
    right = periods_module.CoverageNode(
        node_id=5, depth=1, source_node_ids=(2, 3)
    )

    with pytest.raises(
        periods_module.CanonicalFrontierOverlapError,
        match="partially overlap",
    ):
        periods_module.canonical_frontier([left, right])


def test_merge_keeps_two_built_days_ready(tmp_path, monkeypatch):
    db_path = tmp_path / "merge-rollups.db"
    config = LCMConfig(database_path=str(db_path), temporal_rollups_enabled=True)
    scope = "merge"
    first = date(2026, 7, 15)
    days = (first, first + timedelta(days=1))
    engine = LCMEngine(config=config)
    store = RollupStore(db_path)
    attempts = []

    def summarize(text, **_kwargs):
        attempts.append(text)
        return "daily fixture", 1

    monkeypatch.setattr(builder_module, "summarize_with_escalation", summarize)
    try:
        leaves = [
            _add_node(engine._dag, scope, day, content)
            for day, content in zip(days, ("first leaf", "second leaf"))
        ]
        built = [build_day(store, engine._dag, config, scope, day) for day in days]
        assert all(row["status"] == "ready" for row in built)
        assert len(attempts) == 2
        attempts.clear()

        parent = engine._dag.add_node(SummaryNode(
            session_id=scope, depth=1, summary="merged leaf facts",
            token_count=4, source_token_count=8, source_ids=leaves, source_type="nodes",
            created_at=_timestamp(days[1]), earliest_at=_timestamp(days[0], 8),
            latest_at=_timestamp(days[1], 22),
        ))
        engine._invalidate_rollups_for_published_node(engine._dag.get_node(parent))
        assert engine.drain_rollup_maintenance(timeout=WAIT_SECONDS)
        assert not store.has_pending_invalidations(scope)
        assert attempts == []
        assert [store.get_rollup("day", day.isoformat(), scope) for day in days] == built
    finally:
        store.close()
        engine.shutdown()


def test_by_day_reader_keeps_serving_a_built_day_after_merge(tmp_path, monkeypatch, rollup_clock):
    db_path = tmp_path / "reader-rollup.db"
    config = LCMConfig(database_path=str(db_path), temporal_rollups_enabled=True, embeddings_enabled=False)
    engine = LCMEngine(config=config, hermes_home=str(tmp_path / "home"))
    store = RollupStore(db_path)
    scope = "reader-merge"
    day = rollup_clock[0].date() - timedelta(days=1)
    attempts = []
    seeds = []

    def summarize(text, **_kwargs):
        attempts.append(text)
        return "Published daily facts", 1

    def schedule(session, *, seed=()):
        seeds.append((session, seed))

    def publish(text, hour, sources, *, depth=0, first_hour=None):
        return engine._dag.add_node(SummaryNode(
            session_id=scope, depth=depth, summary=text, token_count=count_tokens(text),
            source_token_count=12, source_ids=sources, source_type="nodes" if depth else "messages",
            created_at=_timestamp(day, hour), earliest_at=_timestamp(day, first_hour or hour),
            latest_at=_timestamp(day, hour),
        ))

    def append_raw(text, hour):
        when = _timestamp(day, hour)
        with monkeypatch.context() as clock_patch:
            clock_patch.setattr("hermes_lcm.store.time.time", lambda: when)
            return engine._store.append(scope, {"role": "user", "content": text, "timestamp": when})

    monkeypatch.setattr(recent, "datetime", builder_module.datetime)
    monkeypatch.setattr(builder_module, "summarize_with_escalation", summarize)
    try:
        engine.on_session_start(scope, platform="cli", context_length=200_000, conversation_id="conversation")
        assert engine.drain_rollup_maintenance(timeout=WAIT_SECONDS)
        monkeypatch.setattr(engine, "_schedule_rollup_maintenance", schedule)
        leaves = [publish(f"Leaf at {hour}", hour, [append_raw(f"Source at {hour}", hour)]) for hour in (8, 12)]
        built = build_day(store, engine._dag, config, scope, day)
        assert built["status"] == "ready"
        assert built["source_node_ids"] == leaves
        assert len(attempts) == 1
        attempts.clear()

        # An uncovered tail selects the by-day response and must stay disclosed.
        tail = append_raw("Uncovered tail", 20)
        merged = publish("Merged leaf facts", 12, leaves, depth=1, first_hour=8)
        engine._invalidate_rollups_for_published_node(engine._dag.get_node(merged))
        period = f"date:{day.isoformat()}"
        result = json.loads(recent.lcm_recent({"period": period, "limit": 10}, engine=engine))
        sections = {section["period"]: section for section in result.get("sections", [])}
        assert period in sections, result
        section = sections[period]
        assert section["source"] == "rollup", result
        assert section["rollup_id"] == built["rollup_id"]
        assert built["summary"] in section["content"]
        assert section["uncovered"]["store_ids"] == [tail]
        assert attempts == []
        assert seeds == []
        assert store.get_rollup("day", day.isoformat(), scope) == built
    finally:
        store.close()
        engine.shutdown()


def test_publication_stales_every_day_a_summary_spans(rollup_parts):
    # Maintainer #388 B2 repro: a newly published summary spanning Jul15-16 left
    # Jul15 ready and only Jul16 went stale. Publication must stale every UTC day
    # the coverage interval intersects (and their week/month).
    store, dag, config = rollup_parts
    scope = "session-b2"
    jul15 = date(2026, 7, 15)
    jul16 = date(2026, 7, 16)
    node = _add_node(dag, scope, jul15, "initial summary")
    for kind, start in (
        ("day", jul15),
        ("day", jul16),
        ("week", date(2026, 7, 13)),
        ("month", date(2026, 7, 1)),
    ):
        _ready(
            store, kind, start.isoformat(), scope,
            summary=f"ready {kind} {start}", source_ids=[node], fingerprint=f"{kind}-{start}",
        )

    from hermes_lcm.rollup_builder import mark_stale_for_published_summary

    published_id = _add_node(
        dag, scope, jul15, "later spanning summary", latest_day=jul16
    )
    published = dag.get_node(published_id)
    mark_stale_for_published_summary(
        dag, scope, published.latest_at, published.created_at,
        earliest_at=published.earliest_at,
    )

    assert store.get_rollup("day", jul15.isoformat(), scope)["status"] == "stale"
    assert store.get_rollup("day", jul16.isoformat(), scope)["status"] == "stale"
    assert store.get_rollup("week", "2026-07-13", scope)["status"] == "stale"
    assert store.get_rollup("month", "2026-07-01", scope)["status"] == "stale"


@pytest.mark.parametrize("retain", [0, 1])
def test_deleted_node_staleness_covers_more_than_get_session_nodes_limit(rollup_parts, retain):
    # get_session_nodes caps at 1000, and a reset deletes in batches of 256. The
    # delete trigger on summary_nodes (maintainer #388) must still stale the
    # rollup of a node past that cap, for both reset paths the engine uses.
    store, dag, _config = rollup_parts
    scope = f"session-over-1000-retain-{retain}"
    jul15 = date(2026, 7, 15)
    jul16 = date(2026, 7, 16)
    for i in range(1000):
        _add_node(dag, scope, jul15, f"node {i}")
    last = _add_node(dag, scope, jul16, "node past the cap")
    assert last not in {node.node_id for node in dag.get_session_nodes(scope)}
    store.drain_invalidations(event_limit=2048, day_budget=2048)
    assert not store.has_pending_invalidations(scope)
    _ready(
        store, "day", jul16.isoformat(), scope,
        summary="ready jul16", source_ids=[last], fingerprint="jul16",
    )
    assert store.get_rollup("day", jul16.isoformat(), scope)["status"] == "ready"

    if retain == 0:
        deleted = dag.delete_session_nodes(scope)
    else:
        deleted = dag.delete_below_depth(scope, retain)
    assert deleted == 1001
    store.drain_invalidations(event_limit=2048, day_budget=2048)
    assert not store.has_pending_invalidations(scope)
    assert store.get_rollup("day", jul16.isoformat(), scope)["status"] == "stale"


def test_aggregate_uses_one_canonical_parent_child_frontier(rollup_parts):
    store, dag, config = rollup_parts
    scope = "aggregate-frontier"
    jul15 = date(2026, 7, 15)
    jul16 = date(2026, 7, 16)
    child = _add_node(dag, scope, jul15, "child content")
    parent = dag.add_node(
        SummaryNode(
            session_id=scope,
            depth=1,
            summary="canonical parent content",
            token_count=3,
            source_token_count=6,
            source_ids=[child],
            source_type="nodes",
            created_at=_timestamp(jul16, 18),
            earliest_at=_timestamp(jul15, 8),
            latest_at=_timestamp(jul16, 22),
        )
    )
    _ready(
        store, "day", jul15.isoformat(), scope,
        summary="daily-child", source_ids=[child], fingerprint="child",
    )
    _ready(
        store, "day", jul16.isoformat(), scope,
        summary="daily-parent", source_ids=[parent], fingerprint="parent",
    )
    seen: list[str] = []
    built = build_week(
        store, dag, config, scope, date(2026, 7, 13),
        summarizer=lambda text, **_kwargs: (seen.append(text) or "week", 1),
    )

    assert built is not None
    assert built["source_node_ids"] == [parent]
    assert "canonical parent content" in seen[0]
    assert "child content" not in seen[0]


def test_aggregate_frontier_suppresses_transitive_child_when_parent_absent(
    rollup_parts,
):
    store, dag, config = rollup_parts
    scope = "aggregate-transitive-frontier"
    jul15 = date(2026, 7, 15)
    jul16 = date(2026, 7, 16)
    child = _add_node(dag, scope, jul15, "transitive child content")
    parent = dag.add_node(
        SummaryNode(
            session_id=scope,
            depth=1,
            summary="intermediate parent not selected by any daily",
            token_count=5,
            source_token_count=8,
            source_ids=[child],
            source_type="nodes",
            created_at=_timestamp(jul15, 18),
            earliest_at=_timestamp(jul15, 8),
            latest_at=_timestamp(jul15, 20),
        )
    )
    grandparent = dag.add_node(
        SummaryNode(
            session_id=scope,
            depth=2,
            summary="canonical grandparent content",
            token_count=4,
            source_token_count=10,
            source_ids=[parent],
            source_type="nodes",
            created_at=_timestamp(jul16, 18),
            earliest_at=_timestamp(jul15, 8),
            latest_at=_timestamp(jul16, 22),
        )
    )
    _ready(
        store, "day", jul15.isoformat(), scope,
        summary="legacy daily child", source_ids=[child], fingerprint="child",
    )
    _ready(
        store, "day", jul16.isoformat(), scope,
        summary="daily grandparent", source_ids=[grandparent], fingerprint="grandparent",
    )
    seen: list[str] = []

    built = build_week(
        store, dag, config, scope, date(2026, 7, 13),
        summarizer=lambda text, **_kwargs: (seen.append(text) or "week", 1),
    )

    assert built is not None
    assert built["source_node_ids"] == [grandparent]
    assert "canonical grandparent content" in seen[0]
    assert "transitive child content" not in seen[0]


def test_aggregate_frontier_fails_closed_on_partial_lineage_overlap(rollup_parts):
    store, dag, config = rollup_parts
    scope = "aggregate-partial-overlap"
    monday = date(2026, 7, 13)
    leaf_ids = [
        _add_node(dag, scope, monday, f"leaf {number}")
        for number in range(3)
    ]
    parents = []
    for source_ids, summary in (
        (leaf_ids[:2], "left parent"),
        (leaf_ids[1:], "right parent"),
    ):
        parents.append(
            dag.add_node(
                SummaryNode(
                    session_id=scope,
                    depth=1,
                    summary=summary,
                    token_count=2,
                    source_token_count=4,
                    source_ids=source_ids,
                    source_type="nodes",
                    created_at=_timestamp(monday, 18),
                    earliest_at=_timestamp(monday, 8),
                    latest_at=_timestamp(monday, 22),
                )
            )
        )
    _ready(
        store,
        "day",
        monday.isoformat(),
        scope,
        summary="legacy overlapping daily",
        source_ids=parents,
        fingerprint="overlap",
    )

    built = build_week(
        store,
        dag,
        config,
        scope,
        monday,
        summarizer=lambda *_args, **_kwargs: ("must not publish", 3),
    )

    assert built is None
    assert store.get_rollup("week", monday.isoformat(), scope)["status"] == "failed"


def test_scope_frontier_never_enumerates_a_nodes_centuries_long_interval(
    rollup_parts,
):
    _store, dag, _config = rollup_parts
    scope = "centuries-long-interval"
    node_id = dag.add_node(
        SummaryNode(
            session_id=scope,
            depth=0,
            summary="one long-lived canonical node",
            token_count=5,
            source_token_count=5,
            source_ids=[1],
            source_type="messages",
            created_at=datetime(2100, 1, 1, tzinfo=timezone.utc).timestamp(),
            earliest_at=datetime(1900, 1, 1, tzinfo=timezone.utc).timestamp(),
            latest_at=datetime(2100, 1, 1, tzinfo=timezone.utc).timestamp(),
        )
    )
    assert not hasattr(periods_module, "covered_days")

    sources = builder_module._daily_sources(dag, scope, date(2026, 7, 15))
    content_days = builder_module._days_with_content(
        dag, scope, date(2026, 7, 1), date(2026, 7, 31)
    )

    assert [source["node_id"] for source in sources] == [node_id]
    assert len(content_days) == 31


def test_source_lineage_walk_stops_near_limit_instead_of_materializing_closure(
    rollup_parts,
):
    _store, dag, _config = rollup_parts
    child_ids = list(range(1, 1_001))
    dag.connection.executemany(
        """
        INSERT INTO summary_nodes(
            node_id, session_id, depth, summary, source_ids, source_type,
            created_at, earliest_at, latest_at
        ) VALUES(?, 'bounded-lineage', 0, 'child', '[1]', 'messages', 1, 1, 1)
        """,
        ((node_id,) for node_id in child_ids),
    )
    root_id = 2_000
    dag.connection.execute(
        """
        INSERT INTO summary_nodes(
            node_id, session_id, depth, summary, source_ids, source_type,
            created_at, earliest_at, latest_at
        ) VALUES(?, 'bounded-lineage', 1, 'wide root', ?, 'nodes', 1, 1, 1)
        """,
        (root_id, json.dumps(child_ids)),
    )
    dag.connection.commit()

    progress_calls = 0

    def progress() -> int:
        nonlocal progress_calls
        progress_calls += 1
        return 0

    dag.connection.set_progress_handler(progress, 1)
    try:
        with pytest.raises(RuntimeError, match="bounded work limit"):
            periods_module.load_source_lineage(
                dag.connection, [root_id], limit=50
            )
    finally:
        dag.connection.set_progress_handler(None, 0)

    # A full 1,001-node recursive closure takes orders of magnitude more VM
    # steps. The edge LIMIT stops after the 50th sentinel visit.
    assert progress_calls < 5_000


def test_scope_frontier_fails_closed_at_sql_work_limit(rollup_parts):
    _store, dag, _config = rollup_parts
    scope = "bounded-frontier"
    rows = [
        (scope, f"node {index}", float(index))
        for index in range(builder_module._FRONTIER_WORK_LIMIT + 1)
    ]
    dag.connection.executemany(
        """
        INSERT INTO summary_nodes(session_id, summary, created_at)
        VALUES(?, ?, ?)
        """,
        rows,
    )
    dag.connection.commit()

    probe_plan = dag.connection.execute(
        """
        EXPLAIN QUERY PLAN
        SELECT node_id FROM summary_nodes WHERE session_id = ? LIMIT ?
        """,
        (scope, builder_module._FRONTIER_WORK_LIMIT + 1),
    ).fetchall()
    plan_text = " ".join(str(row[3]) for row in probe_plan).upper()
    assert "SEARCH SUMMARY_NODES USING" in plan_text
    assert "TEMP B-TREE" not in plan_text

    with pytest.raises(builder_module.RollupWorkLimitExceeded):
        builder_module._scope_frontier(dag, scope)


def test_scope_frontier_serializes_connection_temp_tables_between_threads(
    rollup_parts,
):
    _store, dag, _config = rollup_parts
    day = date(2026, 7, 15)
    node_a = _add_node(dag, "scope-a", day, "A ONLY")
    node_b = _add_node(dag, "scope-b", day, "B ONLY")
    real_connection = dag._conn
    assert real_connection is not None

    a_staged = threading.Event()
    b_staged = threading.Event()
    allow_a_to_read = threading.Event()
    a_done = threading.Event()
    b_staged_before_a_done: list[bool] = []

    class InterleavingConnection:
        """Force the old A-stage/B-stage/A-read corruption schedule."""

        def __getattr__(self, name):
            return getattr(real_connection, name)

        def execute(self, sql, parameters=()):
            return real_connection.execute(sql, parameters)

        def executemany(self, sql, parameters):
            result = real_connection.executemany(sql, parameters)
            if "INSERT INTO temp.lcm_scope_frontier_ids" not in sql:
                return result
            if threading.current_thread().name == "frontier-scope-a":
                a_staged.set()
                if not allow_a_to_read.wait(timeout=WAIT_SECONDS):
                    raise AssertionError("scope A was not released by the test")
            else:
                b_staged_before_a_done.append(not a_done.is_set())
                b_staged.set()
                allow_a_to_read.set()
                if not a_done.wait(timeout=WAIT_SECONDS):
                    raise AssertionError("scope A did not finish before scope B read")
            return result

    results: dict[str, list[dict[str, object]]] = {}
    errors: dict[str, BaseException] = {}

    def read_scope(label: str, scope: str) -> None:
        try:
            results[label] = builder_module._scope_frontier(dag, scope)
        except BaseException as exc:  # surfaced below with the thread label
            errors[label] = exc
        finally:
            if label == "a":
                a_done.set()

    dag._conn = InterleavingConnection()
    thread_a = threading.Thread(
        target=read_scope,
        args=("a", "scope-a"),
        name="frontier-scope-a",
    )
    thread_b = threading.Thread(
        target=read_scope,
        args=("b", "scope-b"),
        name="frontier-scope-b",
    )
    try:
        thread_a.start()
        assert a_staged.wait(timeout=WAIT_SECONDS)
        thread_b.start()
        # With the fixed whole-lifecycle lock B cannot stage until A finishes.
        # Without it B stages immediately and releases A onto B's temp IDs.
        if not b_staged.wait(timeout=0.2):
            allow_a_to_read.set()
        thread_a.join(timeout=WAIT_SECONDS)
        thread_b.join(timeout=WAIT_SECONDS)
    finally:
        allow_a_to_read.set()
        a_done.set()
        thread_a.join(timeout=WAIT_SECONDS)
        thread_b.join(timeout=WAIT_SECONDS)
        dag._conn = real_connection

    assert not thread_a.is_alive() and not thread_b.is_alive()
    assert errors == {}
    assert b_staged_before_a_done == [False]
    assert [(row["node_id"], row["summary"]) for row in results["a"]] == [
        (node_a, "A ONLY")
    ]
    assert [(row["node_id"], row["summary"]) for row in results["b"]] == [
        (node_b, "B ONLY")
    ]


def test_committed_mutation_event_survives_hook_gap_and_reconciles(rollup_parts):
    store, dag, _config = rollup_parts
    scope = "crash-gap"
    day = date(2026, 7, 15)
    original = _add_node(dag, scope, day, "original")
    _ready(
        store, "day", day.isoformat(), scope,
        summary="old ready", source_ids=[original], fingerprint="old",
    )

    _add_node(dag, scope, day, "committed before process crash")
    assert store.has_pending_invalidations(scope)
    store.close()
    reopened = RollupStore(dag.db_path)
    try:
        assert reopened.drain_invalidations(event_limit=256, day_budget=256) == 1
        assert reopened.get_rollup("day", day.isoformat(), scope)["status"] == "stale"
    finally:
        reopened.close()


@pytest.mark.parametrize("staging_helper", ["scope", "aggregate", "lineage"])
def test_dag_temp_staging_releases_snapshot_before_later_write(
    rollup_parts,
    staging_helper,
):
    _store, dag, _config = rollup_parts
    scope = f"transaction-hygiene-{staging_helper}"
    day = date(2026, 7, 15)
    node_id = _add_node(dag, scope, day, "staged source")
    connection = dag.connection
    assert connection is not None
    assert connection.in_transaction is False

    if staging_helper == "scope":
        builder_module._scope_frontier(dag, scope)
    elif staging_helper == "aggregate":
        builder_module._canonical_aggregate_sources(dag, [node_id])
    else:
        periods_module.load_source_lineage(connection, [node_id], limit=10)

    assert connection.in_transaction is False
    with sqlite3.connect(dag.db_path) as independent:
        independent.execute(
            "INSERT OR REPLACE INTO metadata(key, value) VALUES(?, ?)",
            (f"independent-{staging_helper}", "committed"),
        )

    # A leaked read snapshot makes this fail immediately with
    # SQLITE_BUSY_SNAPSHOT after the independent commit above.
    assert _add_node(dag, scope, day, "write after staging") > node_id


@pytest.mark.parametrize("staging_helper", ["scope", "aggregate", "lineage"])
def test_dag_temp_staging_preserves_caller_owned_transaction(
    rollup_parts,
    staging_helper,
):
    _store, dag, _config = rollup_parts
    scope = f"outer-transaction-{staging_helper}"
    day = date(2026, 7, 15)
    node_id = _add_node(dag, scope, day, "outer transaction source")
    connection = dag.connection
    assert connection is not None

    connection.execute("BEGIN")
    connection.execute(
        "INSERT INTO metadata(key, value) VALUES(?, ?)",
        (f"caller-write-{staging_helper}", "still active"),
    )
    if staging_helper == "scope":
        builder_module._scope_frontier(dag, scope)
    elif staging_helper == "aggregate":
        builder_module._canonical_aggregate_sources(dag, [node_id])
    else:
        periods_module.load_source_lineage(connection, [node_id], limit=10)

    assert connection.in_transaction is True
    assert connection.execute(
        "SELECT value FROM metadata WHERE key = ?",
        (f"caller-write-{staging_helper}",),
    ).fetchone()[0] == "still active"
    connection.rollback()
    assert connection.execute(
        "SELECT value FROM metadata WHERE key = ?",
        (f"caller-write-{staging_helper}",),
    ).fetchone() is None


def test_scope_and_aggregate_staging_release_transaction_on_exception(
    rollup_parts,
    monkeypatch,
):
    _store, dag, _config = rollup_parts
    scope = "staging-exception"
    day = date(2026, 7, 15)
    node_id = _add_node(dag, scope, day, "exception source")
    connection = dag.connection
    assert connection is not None

    def fail_lineage(*_args, **_kwargs):
        raise RuntimeError("forced lineage failure")

    monkeypatch.setattr(builder_module, "load_source_lineage", fail_lineage)
    with pytest.raises(builder_module.RollupWorkLimitExceeded):
        builder_module._scope_frontier(dag, scope)
    assert connection.in_transaction is False

    with pytest.raises(builder_module.RollupWorkLimitExceeded):
        builder_module._canonical_aggregate_sources(dag, [node_id])
    assert connection.in_transaction is False


def test_source_lineage_releases_transaction_on_exception(rollup_parts):
    _store, dag, _config = rollup_parts
    day = date(2026, 7, 15)
    child_id = _add_node(dag, "lineage-exception", day, "child")
    parent_id = dag.add_node(
        SummaryNode(
            session_id="lineage-exception",
            depth=1,
            summary="parent",
            token_count=1,
            source_token_count=2,
            source_ids=[child_id],
            source_type="nodes",
            created_at=_timestamp(day),
            earliest_at=_timestamp(day),
            latest_at=_timestamp(day),
        )
    )
    connection = dag.connection
    assert connection is not None

    with pytest.raises(RuntimeError, match="bounded work limit"):
        periods_module.load_source_lineage(connection, [parent_id], limit=1)

    assert connection.in_transaction is False
