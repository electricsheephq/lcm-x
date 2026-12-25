"""Generated-store proofs for local days in rollups and ``lcm_recent`` (#3280)."""

import json
import logging
import re
import sqlite3
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import pytest

from hermes_lcm import command, command_router, day_sources, inspect_tools, recent, rollup_builder, rollup_store, store as message_store
from hermes_lcm.access_policy.resolution import OwnerLookupError, _session_owner_for_engine
from hermes_lcm.command import _rollups_rebuild_text, _rollups_status_text
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryDAG, SummaryNode
from hermes_lcm.engine import LCMEngine
from hermes_lcm.inspect_tools import _temporal_rollups_status
from hermes_lcm.rollup_builder import build_day, build_week, run_rollup_maintenance
from hermes_lcm.rollup_periods import (
    UTC_CALENDAR, RollupCalendar, parse_recent_period, period_bounds, stored_rollup_zone,
)
from hermes_lcm.rollup_store import RollupStore
from hermes_lcm.schemas import LCM_RECENT, local_day_schemas
from hermes_lcm.scope_storage import ensure_scope_columns
from hermes_lcm.store import MessageStore

SCOPE = "generated-scope"
BKK, TYO, LA = "Asia/Bangkok", "Asia/Tokyo", "America/Los_Angeles"
NOW = datetime(2026, 6, 12, 12, tzinfo=timezone.utc)
ACCOUNT = re.compile(r"Account of ([^.\"]+)\.")
TARGET = re.compile(r"\[(?:Target (?:day|week|month)|Day|Week) [0-9-]+ \(([^)]+)\)\]")


def _ts(day, hour=12):
    return datetime.combine(day, datetime.min.time(), timezone.utc).timestamp() + 3600 * hour


class Harness:
    """A generated store, a fixed clock and a stub model that names the zone it was asked for."""

    def __init__(self, path, patch):
        self.path = path
        self.patch = patch
        self.messages = MessageStore(path)
        self.dag = SummaryDAG(path)
        self.store = RollupStore(path)
        self.config = LCMConfig(database_path=str(path), summary_prompt_version=1)
        self.config.rollup_builds_per_pass = 4
        self.calls = []
        self.seeds = []
        self.elapsed = 0.0

        harness = self

        class Clock(datetime):
            current = NOW

            @classmethod
            def now(cls, tz=None):
                return cls.current.astimezone(tz) if tz else cls.current.replace(tzinfo=None)

        self.clock = Clock
        for module in (rollup_builder, rollup_store, recent, command, inspect_tools):
            patch.setattr(module, "datetime", Clock)
        patch.setattr(recent, "monotonic", lambda: 0.0)
        patch.setattr(rollup_builder, "monotonic", lambda: harness.elapsed)
        patch.setattr(rollup_builder, "summarize_with_escalation", self.model)

    def model(self, text, **kwargs):
        self.calls.append((text, kwargs))
        zones = sorted(set(TARGET.findall(text))) or ["UTC"]
        return f"Account of {'+'.join(zones)}.", 1

    def local(self, zone):
        self.config.local_days = zone is not None
        self.config.summary_time_zone = zone or "UTC"

    def leaf(self, stamp, text="Notebook entry.", scope=SCOPE, stamps=()):
        stamps = (stamp, *stamps)
        with self.dag.connection:
            ids = [self.dag.connection.execute(
                "INSERT INTO messages(session_id, role, content, timestamp) VALUES (?, 'user', ?, ?)",
                (scope, text, value),
            ).lastrowid for value in stamps]
        return self.dag.add_node(SummaryNode(
            session_id=scope, summary=text, source_ids=ids, source_type="messages", depth=0,
            token_count=12, source_token_count=24, created_at=max(stamps), earliest_at=min(stamps),
            latest_at=max(stamps),
        ))

    def run(self, **kwargs):
        return run_rollup_maintenance(self.dag, self.config, SCOPE, **kwargs)

    def statuses(self):
        return sorted(tuple(row) for row in self.store.connection.execute(
            "SELECT period_kind, period_start, status FROM lcm_rollups WHERE scope=?", (SCOPE,)
        ))

    def settle(self, limit=200):
        """Run passes a minute apart; wait out the hour a deferred row waits, until two idle passes."""
        previous, idle = None, 0
        for passes in range(1, limit + 1):
            started = self.run()
            state = self.statuses()
            idle = 0 if started or state != previous else idle + 1
            self.clock.current += timedelta(minutes=61 if idle else 1)
            if idle == 2:
                return passes
            previous = state
        pytest.fail("generated rollup maintenance did not settle")

    def engine(self):
        def schedule(scope, seed=()):
            self.seeds.append(seed)
        return SimpleNamespace(
            _dag=self.dag, _config=self.config, current_session_id=SCOPE, current_conversation_id=None,
            _schedule_rollup_maintenance=schedule, _summary_circuit_breaker=None, _rollup_spend_guard=None,
            try_acquire_rollup_operator_lease=lambda scope: scope, release_rollup_operator_lease=lambda _: None,
        )

    def recent(self, period, **kwargs):
        return json.loads(recent.lcm_recent({"period": period, "limit": 50}, engine=self.engine(), **kwargs))

    def served(self, periods, **kwargs):
        """Zones of every rollup text the reader returns, over every reading path asked."""
        zones = []
        for period in periods:
            zones += ACCOUNT.findall(json.dumps(self.recent(period, **kwargs)))
        return zones

    def close(self):
        self.store.close()
        self.dag.close()
        self.messages.close()


@pytest.fixture
def h(tmp_path, monkeypatch):
    harness = Harness(tmp_path / "rollups.db", monkeypatch)
    try:
        yield harness
    finally:
        harness.close()


def _content(h, days, hours=(2, 18)):
    for day in days:
        for hour in hours:
            h.leaf(_ts(day, hour), f"Notebook entry {day} {hour}.")


def _expected_periods(stamps, calendar):
    periods = set()
    for stamp in stamps:
        day = calendar.day(stamp)
        periods |= {("day", day.isoformat()), ("week", (day - timedelta(days=day.weekday())).isoformat()),
                    ("month", day.replace(day=1).isoformat())}
    return periods


def _ready(h):
    return {(kind, start) for kind, start, status in h.statuses() if status == "ready"}


def _closed(periods, calendar, now=NOW):
    return {(kind, start) for kind, start in periods
            if calendar.bounds(kind, date.fromisoformat(start))[1] <= now}


# Proof 2: every instant lies in exactly one day, and days, weeks and months tile without gap or overlap.

ZONES = [LA, "UTC", "Asia/Kolkata", BKK, TYO, "America/Sao_Paulo", "America/Havana", "Pacific/Apia"]


@pytest.mark.parametrize("zone", ZONES)
def test_calendar_tiles_time_without_gap_or_overlap(zone):
    calendar = RollupCalendar(zone, enabled=True)
    # Spring and autumn changes in Los Angeles, a midnight that never happens in
    # Sao Paulo (2018-11-04) and one that happens twice in Havana (2026-11-01).
    spans = {LA: (date(2026, 3, 1), date(2026, 11, 30)), "America/Sao_Paulo": (date(2018, 10, 1), date(2019, 3, 1)),
             "America/Havana": (date(2026, 3, 1), date(2026, 11, 30)), "Pacific/Apia": (date(2011, 12, 1), date(2012, 1, 31))}
    first, last = spans.get(zone, (date(2026, 1, 1), date(2026, 12, 31)))
    days = [first + timedelta(days=n) for n in range((last - first).days + 1)]
    bounds = [calendar.bounds("day", day) for day in days]
    assert all(end == following[0] for (_, end), following in zip(bounds, bounds[1:]))
    for kind in ("week", "month"):
        starts = sorted({calendar.bounds(kind, day) for day in days})
        assert all(end == following[0] for (_, end), following in zip(starts, starts[1:]))
        for day, (start, end) in zip(days, bounds):
            outer = calendar.bounds(kind, day)
            assert outer[0] <= start <= end <= outer[1]
    hours = {(end - start) / timedelta(hours=1) for start, end in bounds}
    # Every hour of the span falls in exactly one day, and in the day of its own date.
    instant = bounds[0][0]
    while instant < bounds[-1][1]:
        owners = [day for day, (start, end) in zip(days, bounds) if start <= instant < end]
        assert owners == [calendar.day(instant)]
        instant += timedelta(minutes=30)
    if zone == LA:
        assert hours == {23.0, 24.0, 25.0}
        week = calendar.bounds("week", date(2026, 3, 9))
        assert calendar.bounds("week", date(2026, 3, 2))[1] - calendar.bounds("week", date(2026, 3, 2))[0] == timedelta(hours=167)
        assert week[1] - week[0] == timedelta(hours=168)
    if zone == "Pacific/Apia":
        assert not calendar.has_day(date(2011, 12, 30)) and hours == {0.0, 24.0}


def test_utc_calendar_equals_the_old_arithmetic():
    for day in (date(2026, 1, 1), date(2026, 3, 8), date(2026, 11, 1), date(2024, 2, 29)):
        old_day = datetime.combine(day, datetime.min.time(), timezone.utc)
        assert UTC_CALENDAR.bounds("day", day) == (old_day, old_day + timedelta(days=1))
        assert UTC_CALENDAR.bounds("week", day) == period_bounds("week", day, timezone.utc)
        assert UTC_CALENDAR.bounds("month", day) == period_bounds("month", day, timezone.utc)
        for stamp in (old_day.timestamp(), old_day.timestamp() + 86_399.5):
            assert UTC_CALENDAR.day(stamp) == datetime.fromtimestamp(stamp, timezone.utc).date()
        assert rollup_builder._day_window(UTC_CALENDAR, day) == (old_day.timestamp(), old_day.timestamp() + 86_400)
    assert RollupCalendar.from_config(LCMConfig(summary_time_zone=TYO)) is UTC_CALENDAR


@pytest.mark.parametrize("zone", [LA, BKK, "Asia/Kolkata"])
@pytest.mark.parametrize("first_level", [False, True], ids=["default", "first_level"])
def test_each_message_lands_in_one_built_day(h, zone, first_level):
    h.config.rollup_from_first_level = first_level
    h.local(zone)
    calendar = RollupCalendar(zone, enabled=True)
    # Every three hours over both Los Angeles clock changes of 2026.
    stamps = [_ts(date(2026, 3, 6), 0) + 3 * 3600 * n for n in range(28)]
    stamps += [_ts(date(2026, 10, 30), 0) + 3 * 3600 * n for n in range(28)]
    for stamp in stamps:
        h.leaf(stamp)
    h.clock.current = datetime(2026, 11, 20, tzinfo=timezone.utc)
    h.settle()
    expected = _closed(_expected_periods(stamps, calendar), calendar, h.clock.current)
    assert expected <= _ready(h)
    # The days each build was asked for hold every message once.
    built = {}
    for text, _ in h.calls:
        day = re.match(r"\[Target day ([0-9-]+)", text)
        if day:
            built[day.group(1)] = text
    if first_level:
        counted = sum(int(n) for text in built.values() for n in re.findall(r"on this day: .*? \((\d+)\)", text))
        assert counted == len(stamps)
    assert set(built) == {calendar.day(stamp).isoformat() for stamp in stamps}


@pytest.mark.parametrize("first_level", [False, True], ids=["default", "first_level"])
def test_skipped_date_is_an_empty_day(h, first_level):
    h.config.rollup_from_first_level = first_level
    h.local("Pacific/Apia")
    h.clock.current = datetime(2012, 1, 3, tzinfo=timezone.utc)
    stamps = (datetime(2011, 12, 29, 23, tzinfo=timezone(timedelta(hours=-10))).timestamp(),
              datetime(2011, 12, 31, 1, tzinfo=timezone(timedelta(hours=14))).timestamp())
    leaves = [h.leaf(stamps[0], "Before the jump."), h.leaf(stamps[1], "After the jump.")]
    # A merge over the jump overlaps the skipped date's single instant.
    h.dag.add_node(SummaryNode(
        session_id=SCOPE, summary="Merged over the jump.", source_ids=leaves, source_type="nodes", depth=1,
        token_count=12, source_token_count=24, created_at=stamps[1], earliest_at=stamps[0], latest_at=stamps[1],
    ))
    # The legacy reading path names the zone too.
    legacy = h.recent("7d")
    assert "empty_ranges" not in legacy and legacy["time_zone"] == "Pacific/Apia"
    # A message no summary covers yet makes the reader compose by day.
    with h.dag.connection:
        h.dag.connection.execute(
            "INSERT INTO messages(session_id, role, content, timestamp) VALUES (?, 'user', 'Uncovered.', ?)",
            (SCOPE, datetime(2011, 12, 29, 12, tzinfo=timezone(timedelta(hours=-10))).timestamp()))
    h.settle()
    assert ("day", "2011-12-30") not in {(kind, start) for kind, start, _ in h.statuses()}
    assert {("day", "2011-12-29"), ("day", "2011-12-31"), ("week", "2011-12-26")} <= _ready(h)
    response = h.recent("date:2011-12-30")
    assert response["sections"] == [] and response["coverage"] == "complete"
    assert response["window"]["start"] == response["window"]["end"]
    week = h.recent("7d")
    assert {"start": "2011-12-30", "end": "2011-12-30", "days": 1} in week["empty_ranges"]
    assert [section["period"] for section in week["sections"]] == ["date:2011-12-31", "date:2011-12-29"]
    assert week["time_zone"] == "Pacific/Apia"
    # Even the operator's rebuild finds nothing on that date.
    h.calls.clear()
    text = _rollups_rebuild_text(["day", "2011-12-30"], h.engine())
    assert "day 2011-12-30: no-source" in text and not h.calls


def test_skipped_date_does_not_hide_the_next_days_replays(h):
    calendar = RollupCalendar("Pacific/Apia", enabled=True)
    last, skipped, before = (calendar.bounds("day", date(2011, 12, d)) for d in (31, 30, 29))
    stamp = last[0].timestamp() + 3600
    with h.dag.connection:
        h.dag.connection.execute(
            "INSERT INTO messages(session_id, role, content, timestamp, observed_at, conversation_id) "
            "VALUES (?, 'user', 'Late.', ?, ?, '')",
            (SCOPE, stamp + 3 * 86_400, stamp),
        )
    intervals = [(start.timestamp(), end.timestamp()) for start, end in (last, skipped, before)]
    rows = day_sources.observed_rows_by_day(
        h.dag.connection, (SCOPE,), intervals, sample=4, conversation_id=None, check_deadline=lambda: None,
        mixed_starts={intervals[0][0]}, calendar=calendar,
    )
    assert list(rows) == [intervals[0][0]]


# Proofs 4 and 6: no text of another zone is served, through any reading path, at any step.

PERIODS = ("date:2026-05-31", "date:2026-06-01", "date:2026-06-02", "week:2026-W22", "week:2026-W23",
           "month:2026-05", "7d", "yesterday")


def _check(h, zone, *, served=None):
    zones = h.served(PERIODS) + h.served(PERIODS[:3], require_summary_leads=True)
    assert set(zones) <= {zone}, zones
    if served is not None:
        assert bool(zones) is served
    return zones


@pytest.mark.parametrize("first_level", [False, True], ids=["default", "first_level"])
def test_zone_changes_never_serve_another_zones_text(h, first_level):
    h.config.rollup_from_first_level = first_level
    days = [date(2026, 5, 25) + timedelta(days=n) for n in range(12)]
    _content(h, days)
    h.settle()
    _check(h, "UTC", served=True)

    # A build under way, a failed, a waiting and a parked row, and a half-drained invalidation.
    old = RollupStore(h.path)
    held = old.upsert_building("day", "2026-06-02", SCOPE)
    with h.store.connection:
        h.store.connection.execute(
            "UPDATE lcm_rollups SET status='failed', error='generated failure', failed_at=? "
            "WHERE period_kind='day' AND period_start='2026-06-03'", (NOW.isoformat(),))
        h.store.connection.execute(
            "UPDATE lcm_rollups SET status='stale', error='rollup-wait 9 policy\nincomplete: waiting', built_at=? "
            "WHERE period_kind='day' AND period_start='2026-06-04'", (NOW.isoformat(),))
        h.store.connection.execute(
            "UPDATE lcm_rollups SET status='stale', source_fingerprint='parked:generated' "
            "WHERE period_kind='day' AND period_start='2026-06-05'")
    h.leaf(_ts(date(2026, 5, 27), 20), "Late entry.")
    h.leaf(_ts(date(2026, 5, 28), 23), "Late entry over midnight.", stamps=(_ts(date(2026, 5, 29), 1),))
    assert old.drain_invalidations(day_budget=2) == 2
    assert old.connection.execute("SELECT COUNT(*) FROM lcm_rollup_invalidations WHERE next_day IS NOT NULL").fetchone()[0]

    # A to B: nothing is served until the store is moved, and the old build cannot publish.
    h.local(BKK)
    _check(h, BKK, served=False)
    assert h.recent("date:2026-06-01")["fallback_reason"] == "time_zone"
    assert h.seeds and all(seed for seed in h.seeds)
    h.run()
    assert stored_rollup_zone(h.store.connection) == BKK
    assert old.mark_ready(held, "Account of UTC.", 3, [], "late") is False
    _check(h, BKK)
    h.settle()
    _check(h, BKK, served=True)
    expected = _closed(_expected_periods(
        [row[0] for row in h.dag.connection.execute("SELECT latest_at FROM summary_nodes")], RollupCalendar(BKK, True),
    ), RollupCalendar(BKK, True))
    assert expected <= _ready(h)

    # B to A, with a late message in between, and back to B.
    h.leaf(_ts(date(2026, 6, 1), 23), "Another late entry.")
    h.local(None)
    _check(h, "UTC", served=False)
    h.settle()
    _check(h, "UTC", served=True)
    h.local(BKK)
    _check(h, BKK, served=False)
    h.settle()
    _check(h, BKK, served=True)

    # A wrong zone corrected at once, and the switch turned off at once.
    h.local(TYO)
    h.run()
    _check(h, TYO)
    h.local(BKK)
    _check(h, BKK, served=False)
    h.run()
    _check(h, BKK)
    h.local(None)
    h.run()
    _check(h, "UTC")
    h.settle()
    _check(h, "UTC", served=True)
    old.close()


def test_a_second_process_cannot_write_between_check_and_write(h, monkeypatch):
    _content(h, [date(2026, 5, 30) + timedelta(days=n) for n in range(4)])
    h.settle()
    local = RollupStore(h.path, RollupCalendar(BKK, True))
    other = RollupStore(h.path)
    config = LCMConfig(database_path=str(h.path), summary_prompt_version=1, local_days=True, summary_time_zone=BKK)

    # The other process moves the store back between this process's check and its claim.
    reconcile = local.reconcile_calendar

    def moved_after_check():
        noted = reconcile()
        other.reconcile_calendar()
        return noted

    monkeypatch.setattr(local, "reconcile_calendar", moved_after_check)
    h.leaf(_ts(date(2026, 5, 31), 20), "Late entry.")
    assert build_day(local, h.dag, config, SCOPE, "2026-06-01") is None
    assert local.drain_invalidations() == 0
    assert local.has_pending_invalidations(SCOPE)
    assert stored_rollup_zone(h.store.connection) == "UTC"
    assert h.store.connection.execute(
        "SELECT COUNT(*) FROM lcm_rollups WHERE status IN ('ready', 'building')").fetchone()[0] == 0
    _check(h, "UTC", served=False)
    h.local(BKK)
    _check(h, BKK, served=False)
    local.close()
    other.close()


def test_two_processes_with_different_zones(h, caplog):
    _content(h, [date(2026, 5, 30) + timedelta(days=n) for n in range(4)])
    with caplog.at_level(logging.WARNING, logger=rollup_store.logger.name):
        for _round in range(3):
            for zone, other in ((BKK, TYO), (TYO, BKK)):
                h.local(zone)
                h.run()
                h.run()
                _check(h, zone)
                h.local(other)
                _check(h, other, served=False)
    warnings = [record.getMessage() for record in caplog.records if "time zone" in record.getMessage()]
    assert len(warnings) == 6
    assert warnings[0] == f"Temporal rollups move from time zone UTC to {BKK} and rebuild; one store has one zone"


def test_publication_moves_the_store_before_it_drains(h):
    _content(h, [date(2026, 5, 30)])
    h.settle()
    h.leaf(_ts(date(2026, 5, 30), 20), "Late entry.")
    rollup_builder.mark_stale_for_published_summary(
        h.dag, SCOPE, None, None, calendar=RollupCalendar(BKK, True))
    assert stored_rollup_zone(h.store.connection) == BKK
    assert not h.store.has_pending_invalidations()
    assert {status for _, _, status in h.statuses()} == {"stale"}


def test_engine_publication_passes_its_calendar(tmp_path, monkeypatch):
    calendars = []
    monkeypatch.setattr("hermes_lcm.engine.mark_stale_for_published_summary",
                        lambda *args, **kwargs: calendars.append(kwargs["calendar"]))
    engine = SimpleNamespace(
        _config=LCMConfig(local_days=True, summary_time_zone=BKK), _dag=None, _rollup_compaction=SimpleNamespace(),
        _schedule_embedding_maintenance=lambda: None, _schedule_rollup_maintenance=lambda scope: None,
    )
    node = SimpleNamespace(depth=1, session_id=SCOPE, latest_at=1.0, created_at=1.0, earliest_at=1.0)
    LCMEngine._invalidate_rollups_for_published_node(engine, node)
    assert calendars == [RollupCalendar(BKK, True)]


# Proof 5: everything comes back, for both builders and all three ways a pass starts.

def _history(h, start, days, step):
    stamps = []
    for n in range(0, days, step):
        stamp = _ts(start + timedelta(days=n), 18)
        h.leaf(stamp, f"Entry {n}.")
        stamps.append(stamp)
    return stamps


def rebuild_numbers(h, mode, first_level):
    """Rebuild after a change of zone; return the numbers proof 5 reports."""
    h.config.rollup_from_first_level = first_level
    h.config.rollup_builds_per_pass = 2
    stamps = _history(h, NOW.date() - timedelta(days=160), 159, 4)
    h.settle()
    h.calls.clear()
    h.local(BKK)
    fresh = _ts(NOW.date() - timedelta(days=1), 3)
    h.leaf(fresh, "Fresh entry.")
    stamps.append(fresh)
    if mode == "per_turn":
        h.config.rollup_builds_per_turn = 2
    # Passes run a minute apart; turns come every 5 minutes, compactions and binds every 30.
    gap = timedelta(minutes=5 if mode == "per_turn" else 30)
    bkk = RollupCalendar(BKK, True)
    started, clock_start, passes, triggers, follow_ups = perf_counter(), h.clock.current, 0, 0, []
    key = (str(Path(h.dag.db_path).resolve()), SCOPE)
    while not _closed(_expected_periods(stamps, bkk), bkk, h.clock.current) <= _ready(h) and triggers < 300:
        if triggers:
            h.clock.current += gap
        triggers += 1
        if mode == "per_turn":
            rollup_builder._set_turn_allowance(key, 2)
            h.run()
            passes += 1
            h.clock.current += timedelta(minutes=1)
            continue
        follow_ups.append(True)
        first = True
        while follow_ups:
            follow_ups.pop()
            h.run(after_compaction=mode == "compaction" or not first, continuation=not first,
                  on_catchup_remaining=lambda: follow_ups.append(True))
            passes += 1
            first = False
            h.clock.current += timedelta(minutes=1)
    expected = _closed(_expected_periods(stamps, bkk), bkk, h.clock.current)
    first_target = re.match(r"\[Target (\w+) ([0-9-]+)", h.calls[0][0]).groups()
    lookback = (NOW.date() - timedelta(days=90)).isoformat()
    return dict(
        passes=passes, triggers=triggers, calls=len(h.calls), seconds=round(perf_counter() - started, 3),
        minutes_until_ready=int((h.clock.current - clock_start) / timedelta(minutes=1)),
        never_ready=sorted(expected - _ready(h)), periods=len(expected),
        outside_window=len([p for p in expected if p[1] < lookback]), first_build=first_target,
        fresh_day=RollupCalendar(BKK, True).day(fresh).isoformat(),
    )


@pytest.mark.parametrize("mode", ["compaction", "bind", "per_turn"])
@pytest.mark.parametrize("first_level", [False, True], ids=["default", "first_level"])
def test_every_period_comes_back(h, mode, first_level):
    numbers = rebuild_numbers(h, mode, first_level)
    print("PROOF5", mode, "first_level" if first_level else "default", json.dumps(numbers))
    assert numbers["never_ready"] == [] and numbers["outside_window"] > 10
    # One compaction, or one bind, and the follow-ups it asks for bring everything back.
    assert numbers["triggers"] == 1 or mode == "per_turn"
    assert numbers["first_build"] == ("day", numbers["fresh_day"])
    # About one call per period with content, and none for periods without it.
    assert numbers["calls"] <= numbers["periods"] + 8


def test_a_lone_event_moves_its_day_week_and_month(h):
    h.clock.current = datetime(2026, 7, 5, tzinfo=timezone.utc)
    h.leaf(datetime(2026, 5, 31, 18, tzinfo=timezone.utc).timestamp(), "Lone entry.")
    h.settle()
    assert h.statuses() == [("day", "2026-05-31", "ready"), ("month", "2026-05-01", "ready"),
                            ("week", "2026-05-25", "ready")]
    h.local(BKK)
    h.settle()
    assert h.statuses() == [("day", "2026-06-01", "ready"), ("month", "2026-06-01", "ready"),
                            ("week", "2026-06-01", "ready")]


# Proof 7: a shared store keeps every owner.
# A store whose rollup tables carry owner stamps fails the rollup schema check
# when a new RollupStore opens it, on main too. Like the running process the
# probes modelled, this one opened its stores before the stamps were added.

def _owned_store(h, owner_rows):
    h.clock.current = datetime(2026, 7, 5, tzinfo=timezone.utc)
    local = RollupStore(h.path, RollupCalendar(BKK, True))
    ensure_scope_columns(h.store.connection, tables=(
        "messages", "summary_nodes", "lcm_rollups", "lcm_rollup_state", "lcm_rollup_invalidations",
    ))
    h.store.connection.commit()
    token = h.store.upsert_building("day", "2026-05-31", SCOPE)
    assert h.store.mark_ready(token, "Account of UTC.", 3, [], "old-fingerprint")
    with h.store.connection:
        h.store.connection.execute("UPDATE lcm_rollups SET access_scope=?", (owner_rows,))
    return _session_owner_for_engine(SimpleNamespace(_store=h.store)), local


def _rebuild_with(h, local):
    """The zone change, then every reset row through the product builders."""
    h.local(BKK)
    assert local.reconcile_calendar()
    builders = {"day": build_day, "week": build_week, "month": rollup_builder.build_month}
    for kind, start, _ in h.statuses():
        assert builders[kind](local, h.dag, h.config, SCOPE, start, summarizer=h.model) is None
    assert h.statuses() == [] and not h.calls


@pytest.mark.parametrize("first_level", [False, True], ids=["default", "first_level"])
def test_rollup_only_owner_survives_its_empty_periods(h, first_level):
    h.config.rollup_from_first_level = first_level
    resolve, local = _owned_store(h, "owner-a")
    assert resolve(SCOPE) == "owner-a"
    _rebuild_with(h, local)
    assert resolve(SCOPE) == "owner-a"
    # Removing the session removes the note.
    with h.store.connection:
        message_store.run_session_purges(h.store.connection, "SELECT ?", (SCOPE,))
    assert resolve(SCOPE) is None
    local.close()


@pytest.mark.parametrize("first_level", [False, True], ids=["default", "first_level"])
def test_conflicting_owners_stay_a_conflict(h, first_level):
    h.config.rollup_from_first_level = first_level
    with h.dag.connection:
        h.dag.connection.execute(
            "INSERT INTO messages(session_id, role, content, timestamp) VALUES (?, 'user', 'Later.', ?)",
            (SCOPE, _ts(date(2026, 8, 1))))
    resolve, local = _owned_store(h, "owner-b")
    with h.store.connection:
        h.store.connection.execute("UPDATE messages SET access_scope='owner-a'")
    with pytest.raises(OwnerLookupError, match="2 conflicting owner stamps"):
        resolve(SCOPE)
    _rebuild_with(h, local)
    with pytest.raises(OwnerLookupError, match="2 conflicting owner stamps"):
        resolve(SCOPE)
    local.close()


def test_a_store_without_owners_gets_no_owner_note(h):
    _content(h, [date(2026, 5, 31)])
    h.settle()
    h.local(BKK)
    h.run()
    assert h.store.connection.execute("SELECT COUNT(*) FROM lcm_rollup_state").fetchone()[0] == 0


# Proof 8: going back to an older release.

def test_downgrade_with_the_switch_on_and_after_turning_it_off(h):
    _content(h, [date(2026, 5, 25) + timedelta(days=n) for n in range(10)])
    h.local(BKK)
    h.settle()

    def older_release_serves():
        # An older release ignores the note and reads ready rows by their keys as UTC days.
        # Returns the zones their texts name; a short week holds the texts of its days with their headings.
        return {zone for (text,) in h.store.connection.execute(
            "SELECT summary FROM lcm_rollups WHERE status='ready' AND scope=?", (SCOPE,))
            for zone in re.findall(r"(?:Account of |\[(?:Day|Week) \S+ \()([\w/]+)", text) or [text]}

    assert older_release_serves() == {BKK}
    h.local(None)
    h.config.rollup_builds_per_pass = 1
    h.run()
    status = _temporal_rollups_status(h.engine())
    assert status["time_zone"] == "UTC" and "time_zone_configured" not in status
    assert "time_zone: UTC" in _rollups_status_text(h.engine()).splitlines()
    assert older_release_serves() <= {"UTC"}
    h.settle()
    assert older_release_serves() == {"UTC"}


# The never-on path, and what the agent and the operator see.

def test_never_on_store_takes_no_writer_and_writes_no_note(h):
    _content(h, [date(2026, 5, 31)])
    h.settle()
    h.local(None)
    h.config.summary_time_zone = TYO
    blocker = sqlite3.connect(h.path, timeout=0)
    blocker.execute("BEGIN IMMEDIATE")
    try:
        h.store.connection.execute("PRAGMA busy_timeout=0")
        assert h.store.reconcile_calendar() is False
        assert h.store.drain_invalidations() == 0
    finally:
        blocker.rollback()
        blocker.close()
    assert stored_rollup_zone(h.store.connection) is None
    response = h.recent("date:2026-05-31")
    assert "time_zone" not in response
    status = _temporal_rollups_status(h.engine())
    assert "time_zone" not in status
    assert local_day_schemas([LCM_RECENT], RollupCalendar.from_config(h.config)) == [LCM_RECENT]


def test_disabled_rollups_keep_their_reason_on_a_noted_store(h):
    _content(h, [date(2026, 5, 31)])
    h.local(BKK)
    h.settle()
    h.local(None)
    h.config.temporal_rollups_enabled = False
    response = h.recent("date:2026-05-31")
    assert "time_zone" not in json.dumps(response)


def test_switch_on_names_the_zone_to_agent_and_operator(h):
    h.local(BKK)
    _content(h, [date(2026, 5, 31)])
    h.settle()
    response = h.recent("date:2026-06-01")
    assert response["time_zone"] == BKK
    assert response["window"] == {"start": "2026-05-31T17:00:00Z", "end": "2026-06-01T17:00:00Z"}
    assert parse_recent_period("today", now=datetime(2026, 6, 1, 18, tzinfo=timezone.utc),
                               calendar=RollupCalendar(BKK, True)).start == datetime(2026, 6, 1, 17, tzinfo=timezone.utc)
    [schema] = local_day_schemas([LCM_RECENT], RollupCalendar.from_config(h.config))
    assert f"composed by day in the {BKK} time zone" in schema["description"]
    assert schema["parameters"]["properties"]["period"]["description"].startswith(f"Period in {BKK} days:")
    text = _rollups_rebuild_text(["day"], h.engine())
    assert "date: 2026-06-12" in text.splitlines() and f"time_zone: {BKK}" in text.splitlines()
    # Status names a zone the rollups do not have yet.
    h.local(TYO)
    status = _temporal_rollups_status(h.engine())
    assert (status["time_zone"], status["time_zone_configured"]) == (BKK, TYO)
    # The open month's stale row is aged from its local start.
    june = datetime(2026, 6, 1, tzinfo=timezone(timedelta(hours=7)))
    assert status["oldest_stale_age_seconds"] == int((h.clock.current - june).total_seconds())
    # The default builder gets the date, the zone and the dated rules; copied input is not stored.
    h.local(BKK)
    h.calls.clear()
    local = RollupStore(h.path, RollupCalendar(BKK, True))
    assert build_day(local, h.dag, h.config, SCOPE, "2026-06-01", summarizer=h.model)["status"] == "ready"
    text, options = h.calls[-1]
    assert text.startswith(f"[Target day 2026-06-01 ({BKK})]\n")
    assert "dated evidence" in options["policy_context"]
    assert build_week(local, h.dag, h.config, SCOPE, "2026-05-25",
                      summarizer=lambda text, **_: (text, 3)) is None
    assert "copied rollup input" in local.get_rollup("week", "2026-05-25", SCOPE)["error"]
    local.close()


# Checks of single rules the proofs above do not reach on their own.

def test_publication_checks_the_zone_note_itself(h):
    token = h.store.upsert_building("day", "2026-05-31", SCOPE)
    with h.store.connection:
        h.store.connection.execute(
            "INSERT OR REPLACE INTO metadata(key, value) VALUES ('rollup_time_zone', ?)", (BKK,))
    assert h.store.mark_ready(token, "Account of UTC.", 3, [], "fingerprint") is False


def test_publication_waits_for_an_invalidation_of_its_local_day(h):
    local = RollupStore(h.path, RollupCalendar(BKK, True))
    local.reconcile_calendar()
    token = local.upsert_building("day", "2026-06-01", SCOPE)
    # 18:00 UTC on 31 May is 1 June in Bangkok, outside the UTC day of that date.
    stamp = datetime(2026, 5, 31, 18, tzinfo=timezone.utc).timestamp()
    with local.connection:
        local.connection.execute(
            "INSERT INTO lcm_rollup_invalidations(scope, covered_start, covered_end, operation) "
            "VALUES (?, ?, ?, 'insert')", (SCOPE, stamp, stamp))
    assert local.mark_ready(token, f"Account of {BKK}.", 3, [], "fingerprint") is False
    assert local.get_rollup("day", "2026-06-01", SCOPE)["status"] == "stale"
    local.close()


def test_a_local_day_counts_replays_from_its_own_end(h):
    calendar = RollupCalendar(BKK, True)
    start, end = calendar.bounds("day", date(2026, 6, 1))
    rows = {}
    with h.dag.connection:
        h.dag.connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_msg_conversation_observed ON messages(conversation_id, observed_at)")
        # Stored later the same local day, which is the next UTC day; and stored after the local day.
        for name, stored in (("same local day", start + timedelta(hours=19)), ("replayed", end + timedelta(hours=1))):
            rows[name] = h.dag.connection.execute(
                "INSERT INTO messages(session_id, role, content, timestamp, observed_at, conversation_id) "
                "VALUES (?, 'user', ?, ?, ?, '')",
                (SCOPE, name, stored.timestamp(), (start + timedelta(hours=10)).timestamp()),
            ).lastrowid
    lo, hi = start.timestamp(), end.timestamp()
    indexed = day_sources._indexed_replays(h.dag.connection, (SCOPE,), lo, hi, 8, None, lambda: None, calendar)
    assert [store_id for store_id, _ in indexed[SCOPE]] == [rows["replayed"]]
    scanned = day_sources.observed_rows_by_day(
        h.dag.connection, (SCOPE,), [(lo, hi)], sample=8, conversation_id=None, check_deadline=lambda: None,
        mixed_starts={lo}, calendar=calendar,
    )
    assert [store_id for store_id, _ in scanned[lo][SCOPE]] == [rows["replayed"]]


@pytest.mark.parametrize("first_level", [False, True], ids=["default", "first_level"])
def test_a_half_drained_span_finds_its_rows_in_the_new_zone(h, first_level):
    h.config.rollup_from_first_level = first_level
    h.local("Pacific/Kiritimati")
    first = date(2026, 5, 20)
    h.leaf(_ts(first, 0), "Start.")
    h.settle()
    # One summary over ten days with no content on Kiritimati's 22 May. Three
    # are drained, so the rest have no rows yet.
    stamps = [_ts(first + timedelta(days=n), 1) for n in range(10) if n != 2]
    h.leaf(stamps[0], "Long account.", stamps=tuple(stamps[1:]))
    kiritimati = RollupStore(h.path, RollupCalendar("Pacific/Kiritimati", True))
    assert kiritimati.drain_invalidations(day_budget=3) == 3
    kiritimati.close()
    # The empty day's row goes, as its no-source build removes it. Its time is Pago Pago's 21 and 22 May.
    with h.store.connection:
        h.store.connection.execute("DELETE FROM lcm_rollups WHERE period_kind='day' AND period_start='2026-05-22'")
    h.local("Pacific/Pago_Pago")
    pago = RollupCalendar("Pacific/Pago_Pago", True)
    span = {("day", pago.day(stamp).isoformat()) for stamp in stamps}
    # The first drain in the new zone gives every day of the span its row, before any build.
    moved = RollupStore(h.path, pago)
    moved.drain_invalidations()
    moved.close()
    assert span <= {(kind, start) for kind, start, _ in h.statuses()}
    h.settle()
    assert span <= _ready(h)


# Second round: races with a second zone, skipped dates, the operator and cost.

def _note(h):
    return stored_rollup_zone(h.store.connection)


def _settled_in(h, zone, first_level=False):
    h.config.rollup_from_first_level = first_level
    _content(h, [date(2026, 5, 25) + timedelta(days=n) for n in range(7)])
    h.local(zone)
    h.settle()


def _other(h, zone):
    config = LCMConfig(**{**h.config.__dict__, "summary_time_zone": zone, "local_days": True})
    return config, RollupStore(h.path, RollupCalendar.from_config(config))


def test_a_follow_up_never_moves_the_zone(h):
    _settled_in(h, BKK)
    _, tokyo = _other(h, TYO)
    tokyo.reconcile_calendar()
    tokyo.close()
    requests, before = [], len(h.calls)
    h.run(after_compaction=True, continuation=True, on_catchup_remaining=lambda: requests.append(1))
    assert _note(h) == TYO and requests == [] and len(h.calls) == before
    # A fresh trigger may move it back.
    h.run(after_compaction=True, on_catchup_remaining=lambda: requests.append(1))
    assert _note(h) == BKK and requests == [1]


@pytest.mark.parametrize("first_level", [False, True], ids=["default", "first_level"])
def test_a_week_never_reads_days_of_another_zone(h, first_level):
    # 16:00 UTC on 24 May is in Tokyo's week of 25 May, not in Bangkok's.
    h.leaf(datetime(2026, 5, 24, 16, tzinfo=timezone.utc).timestamp(), "Edge entry.")
    _settled_in(h, BKK, first_level)
    config, tokyo = _other(h, TYO)
    local = RollupStore(h.path, RollupCalendar(BKK, True))
    claim = local.upsert_building

    def claim_then_tokyo_moves(*args, **kwargs):
        token = claim(*args, **kwargs)
        tokyo.reconcile_calendar()
        for n in range(7):
            build_day(tokyo, h.dag, config, SCOPE, date(2026, 5, 25) + timedelta(days=n))
        return token

    local.upsert_building = claim_then_tokyo_moves
    h.calls.clear()
    build_week(local, h.dag, h.config, SCOPE, "2026-05-25")
    week_requests = [text for text, _ in h.calls if BKK in text]
    assert not any(TYO in text or "Edge entry" in text for text in week_requests)
    local.close()
    tokyo.close()


def test_the_operator_never_reports_a_day_of_another_zone_ready(h):
    _settled_in(h, BKK)
    config, tokyo = _other(h, TYO)
    model = h.model

    def tokyo_publishes_meanwhile(text, **kwargs):
        rollup_builder.summarize_with_escalation = model
        tokyo.reconcile_calendar()
        build_day(tokyo, h.dag, config, SCOPE, "2026-05-26")
        return model(text, **kwargs)

    h.patch.setattr(rollup_builder, "summarize_with_escalation", tokyo_publishes_meanwhile)
    text = _rollups_rebuild_text(["day", "2026-05-26"], h.engine())
    assert "day 2026-05-26: ready" not in text and "time_zone" in text
    tokyo.close()


def test_the_operator_seed_never_stales_another_zones_rows(h):
    _settled_in(h, BKK)
    local = RollupStore(h.path, RollupCalendar(BKK, True))
    config, tokyo = _other(h, TYO)
    tokyo.reconcile_calendar()
    build_day(tokyo, h.dag, config, SCOPE, "2026-05-26")
    ready = h.statuses()
    assert local.upsert_stale_many([("day", "2026-05-26", SCOPE)]) == 0
    assert h.statuses() == ready
    local.close()
    tokyo.close()


def test_a_change_of_zone_that_uses_up_the_budget_asks_for_one_follow_up(h, monkeypatch):
    _settled_in(h, "UTC")
    h.local(BKK)
    reconcile = RollupStore.reconcile_calendar

    def slow(store):
        h.elapsed += 3600
        return reconcile(store)

    monkeypatch.setattr(RollupStore, "reconcile_calendar", slow)
    requests = []
    assert h.run(on_catchup_remaining=lambda: requests.append(1)) == 0
    assert _note(h) == BKK and requests == [1]


def test_a_noted_zone_this_machine_does_not_know_still_moves(h):
    _settled_in(h, TYO)
    with h.store.connection:
        h.store.connection.execute("UPDATE metadata SET value='America/Not_Here' WHERE key='rollup_time_zone'")
    h.local(BKK)
    h.settle()
    assert _note(h) == BKK and h.served(["date:2026-05-27"]) == [BKK]


def test_the_owner_note_query_reads_each_owner_once(h):
    with h.dag.connection:
        h.dag.connection.executemany(
            "INSERT INTO messages(session_id, role, content, timestamp) VALUES (?, 'user', 'x', ?)",
            [(SCOPE, _ts(date(2026, 1, 1)) + n) for n in range(400)])
    resolve, local = _owned_store(h, "owner-a")
    with h.store.connection:
        h.store.connection.execute("UPDATE messages SET access_scope='owner-b'")
        h.store.connection.executemany(
            "INSERT INTO lcm_rollups(period_kind, period_start, scope, status, access_scope) "
            "VALUES ('week', ?, ?, 'stale', 'owner-a')",
            [((date(2020, 1, 6) + timedelta(weeks=n)).isoformat(), SCOPE) for n in range(400)])
    steps = []
    local.connection.set_progress_handler(lambda: steps.append(1), 1000)
    assert local.reconcile_calendar()
    local.connection.set_progress_handler(None, 0)
    # One look at the session's messages, not one per rollup row.
    assert len(steps) < 100, len(steps)
    local.close()


def test_a_store_without_a_note_runs_no_owner_purge(h):
    statements = []
    h.store.connection.set_trace_callback(statements.append)
    with h.store.connection:
        message_store.run_session_purges(h.store.connection, "SELECT ?", (SCOPE,))
    h.store.connection.set_trace_callback(None)
    assert not [sql for sql in statements if "lcm_rollup_state" in sql]


def test_help_names_the_configured_day(h):
    engine = h.engine()
    assert "a bounded UTC target set" in command_router.route("help", [], engine, vars(command))
    h.local(BKK)
    assert f"a bounded {BKK} target set" in command_router.route("help", [], engine, vars(command))


def test_a_skipped_date_with_a_missing_source_leaves_no_day_waiting(h):
    h.config.rollup_from_first_level = True
    h.local("Pacific/Apia")
    h.clock.current = datetime(2012, 1, 9, tzinfo=timezone.utc)
    stamps = (datetime(2011, 12, 29, 23, tzinfo=timezone(timedelta(hours=-10))).timestamp(),
              datetime(2011, 12, 31, 1, tzinfo=timezone(timedelta(hours=14))).timestamp())
    h.leaf(stamps[0], "Over the jump.", stamps=stamps[1:])
    with h.dag.connection:
        h.dag.connection.execute("DELETE FROM messages WHERE timestamp=?", (stamps[1],))
    text = _rollups_rebuild_text(["week", "2011-12-26"], h.engine())
    assert "2011-12-30" not in text, text


def test_a_replay_after_a_skipped_date_is_read_once(h):
    h.local("Pacific/Apia")
    h.clock.current = datetime(2012, 1, 4, tzinfo=timezone.utc)
    calendar = RollupCalendar("Pacific/Apia", enabled=True)
    observed = calendar.bounds("day", date(2011, 12, 31))[0].timestamp() + 3600
    with h.dag.connection:
        h.dag.connection.execute(
            "INSERT INTO messages(session_id, role, content, timestamp, observed_at, conversation_id) "
            "VALUES (?, 'user', 'Late.', ?, ?, '')", (SCOPE, observed + 2 * 86_400, observed))
    week = h.recent("7d")
    # Read on its stored day and once on its observed day; the skipped date stays empty.
    assert [section["period"] for section in week["sections"]] == ["date:2012-01-02", "date:2011-12-31"]
    assert any(empty["start"] <= "2011-12-30" <= empty["end"] for empty in week["empty_ranges"])


# Third round: two zones on one store. A build asks the model only while its claim is its own.

@pytest.mark.parametrize("switched_off", [False, True], ids=["on", "off-after-a-zone"])
def test_a_week_never_asks_the_model_about_sources_of_another_zone(h, switched_off):
    h.leaf(datetime(2026, 5, 24, 16, tzinfo=timezone.utc).timestamp(), "Edge entry.")
    _settled_in(h, BKK)
    config, tokyo = _other(h, TYO)
    if switched_off:  # A store with a note keeps the check after the switch goes off.
        h.local(None)
        h.settle()
    sources = rollup_builder._rollup_source_ids

    def tokyo_moves_first(*args, **kwargs):
        tokyo.reconcile_calendar()
        for n in range(7):
            build_day(tokyo, h.dag, config, SCOPE, date(2026, 5, 25) + timedelta(days=n))
        h.calls.clear()
        h.patch.setattr(rollup_builder, "_rollup_source_ids", sources)
        return sources(*args, **kwargs)

    h.patch.setattr(rollup_builder, "_rollup_source_ids", tokyo_moves_first)
    local = RollupStore(h.path, RollupCalendar.from_config(h.config))
    assert build_week(local, h.dag, h.config, SCOPE, "2026-05-25") is None
    assert h.calls == [] and _note(h) == TYO
    local.close()
    tokyo.close()


def test_a_follow_up_never_moves_the_zone_back_in_a_nested_drain(h):
    _settled_in(h, BKK)
    with h.store.connection:
        h.store.connection.execute("UPDATE lcm_rollups SET status='stale', built_at=NULL, source_fingerprint=NULL WHERE period_kind='day'")
    _, tokyo = _other(h, TYO)
    model = h.model

    def tokyo_takes_over(text, **kwargs):
        rollup_builder.summarize_with_escalation = model
        tokyo.reconcile_calendar()
        return model(text, **kwargs)

    h.patch.setattr(rollup_builder, "summarize_with_escalation", tokyo_takes_over)
    requests = []
    h.run(after_compaction=True, continuation=True, on_catchup_remaining=lambda: requests.append(1))
    assert _note(h) == TYO and requests == []
    tokyo.close()


def _operator_while_tokyo_publishes(h, tokens, then_back=False, zone=BKK):
    _settled_in(h, zone)
    config, tokyo = _other(h, TYO)
    model = h.model

    def tokyo_publishes(text, **kwargs):
        rollup_builder.summarize_with_escalation = model
        tokyo.reconcile_calendar()
        for n in range(7):
            build_day(tokyo, h.dag, config, SCOPE, date(2026, 5, 25) + timedelta(days=n))
        build_week(tokyo, h.dag, config, SCOPE, "2026-05-25")
        return model(text, **kwargs)

    def back_to_bangkok_before_the_readback(*args, **kwargs):
        result = original(*args, **kwargs)
        RollupStore(h.path, RollupCalendar(BKK, True)).reconcile_calendar()
        return result

    original = getattr(rollup_builder, f"build_{tokens[0]}", None)
    if then_back:
        h.patch.setattr(rollup_builder, f"build_{tokens[0]}", back_to_bangkok_before_the_readback)
    h.patch.setattr(rollup_builder, "summarize_with_escalation", tokyo_publishes)
    text = _rollups_rebuild_text(tokens, h.engine())
    tokyo.close()
    return text


@pytest.mark.parametrize("target", [("day", "2026-05-26"), ("week", "2026-05-25")], ids=["day", "week"])
def test_a_rejected_publication_is_never_reported_ready(h, target):
    text = _operator_while_tokyo_publishes(h, list(target), then_back=True)
    assert f"{target[0]} {target[1]}: ready" not in text, text


def test_a_target_not_attempted_is_never_called_ready_in_another_zone(h):
    h.config.rollup_builds_per_pass = 1
    text = _operator_while_tokyo_publishes(h, ["all", "2026-05-26"])
    assert "week 2026-05-25: ready" not in text, text


@pytest.mark.parametrize("first_level", [False, True], ids=["default", "first_level"])
def test_an_unknown_previous_zone_rebuilds_a_lone_events_new_day(h, first_level):
    h.config.rollup_from_first_level = first_level
    h.leaf(datetime(2026, 5, 31, 18, tzinfo=timezone.utc).timestamp(), "Lone entry.")
    h.clock.current = datetime(2026, 7, 5, tzinfo=timezone.utc)
    h.settle()
    with h.store.connection:
        h.store.connection.execute(
            "INSERT OR REPLACE INTO metadata(key, value) VALUES ('rollup_time_zone', 'America/Not_Here')")
    h.local(BKK)
    h.settle()
    assert {("day", "2026-06-01"), ("week", "2026-06-01"), ("month", "2026-06-01")} <= _ready(h)


# Fourth round.

@pytest.mark.parametrize("period", ["date:0001-01-01", "week:0001-W01", "month:0001-01", "2d"])
def test_a_period_before_the_supported_range_is_an_error_answer(h, period):
    h.local(TYO)
    if period == "2d":
        h.clock.current = datetime(1, 1, 1, 20, tzinfo=timezone.utc)
    response = h.recent(period)
    assert "error" in response, response


def test_a_utc_rebuild_never_reports_a_local_day_ready(h):
    text = _operator_while_tokyo_publishes(h, ["day", "2026-05-26"], zone=None)
    assert "day 2026-05-26: ready" not in text, text


@pytest.mark.parametrize("kind, key", [("day", "2026-05-26"), ("week", "2026-05-25")])
def test_a_rejected_publication_returns_no_row_on_a_noted_store_with_the_switch_off(h, kind, key):
    _settled_in(h, BKK)
    h.local(None)
    h.settle()
    config, tokyo = _other(h, TYO)
    model = h.model

    def tokyo_publishes(text, **kwargs):
        rollup_builder.summarize_with_escalation = model
        tokyo.reconcile_calendar()
        for n in range(7):
            build_day(tokyo, h.dag, config, SCOPE, date(2026, 5, 25) + timedelta(days=n))
        build_week(tokyo, h.dag, config, SCOPE, "2026-05-25")
        return model(text, **kwargs)

    local = RollupStore(h.path)
    local.upsert_stale_many([(kind, key, SCOPE)])
    h.patch.setattr(rollup_builder, "summarize_with_escalation", tokyo_publishes)
    assert {"day": build_day, "week": build_week}[kind](local, h.dag, h.config, SCOPE, key) is None
    local.close()
    tokyo.close()


def test_an_unknown_previous_zone_two_dates_away_rebuilds_the_day(h):
    # 10:30 UTC on 31 May is Saturday 30 May in Pago Pago and Monday 1 June in Kiritimati:
    # two dates on, in a week and a month the dates beside 30 May do not reach.
    h.leaf(datetime(2026, 5, 31, 10, 30, tzinfo=timezone.utc).timestamp(), "Lone entry.")
    h.clock.current = datetime(2026, 7, 5, tzinfo=timezone.utc)
    h.local("Pacific/Pago_Pago")
    h.settle()
    with h.store.connection:
        h.store.connection.execute("UPDATE metadata SET value='America/Not_Here' WHERE key='rollup_time_zone'")
    h.local("Pacific/Kiritimati")
    h.settle()
    assert {("day", "2026-06-01"), ("week", "2026-06-01"), ("month", "2026-06-01")} <= _ready(h)
