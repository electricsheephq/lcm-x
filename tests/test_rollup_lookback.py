from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from sqlite3 import OperationalError
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from hermes_lcm import recent, rollup_builder as builder, store as message_store
from hermes_lcm.command import _rollups_rebuild_text
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryDAG, SummaryNode
from hermes_lcm.rollup_store import RollupStore
from tests.harness import pin_char_counter

# These tests cover the older builder, which stores that already had rollups keep.
pytestmark = pytest.mark.usefixtures("older_rollup_store")

DAY = timedelta(days=1)
SCOPE = "lookback"


def noon(day):
    return datetime.combine(day, datetime.min.time(), timezone.utc) + timedelta(hours=12)


class History:
    def __init__(self, path, clock, patch, dag, messages):
        self.clock = clock
        self.patch = patch
        self.dag = dag
        self.messages = messages
        self.config = LCMConfig(database_path=str(path), rollup_builds_per_turn=128)
        self.config.rollup_builds_per_pass = 128
        # Attribute assignment lets this file run before the option exists.
        self.config.rollup_lookback_days = 90
        self.config.temporal_rollups_enabled = True
        self.key = (str(path.resolve()), SCOPE)
        self.usage = []
        self.elapsed = 0.0
        self.patch.setattr(builder, "monotonic", lambda: self.elapsed)
        self.provider = Mock(return_value=("stub", 1))
        self.patch.setattr(builder, "summarize_with_escalation", self.provider)

    def set_today(self, day):
        self.clock[0] = noon(day)

    @property
    def today(self):
        return self.clock[0].date()

    def leaf(self, day, scope=SCOPE):
        timestamp = noon(day).timestamp()
        with self.patch.context() as patch:
            patch.setattr(message_store, "time", SimpleNamespace(time=lambda: timestamp))
            source_id = self.messages.append(scope, {"role": "user", "content": f"Facts on {day}"})
        return self.dag.add_node(SummaryNode(
            session_id=scope, depth=0, summary=f"Source for {day}", token_count=12,
            source_token_count=20, source_ids=[source_id], source_type="messages",
            created_at=timestamp, earliest_at=timestamp, latest_at=timestamp,
        ))

    def merge(self, first, last):
        leaves = [self.leaf(day) for day in (first, last)]
        return self.dag.add_node(SummaryNode(
            session_id=SCOPE, depth=1, summary="Merged source", token_count=13,
            source_token_count=20, source_ids=leaves, source_type="nodes",
            created_at=noon(last).timestamp(), earliest_at=noon(first).timestamp(),
            latest_at=noon(last).timestamp(),
        ))

    def run(self, limit=128, *, scope=SCOPE, **kwargs):
        self.config.rollup_builds_per_pass = limit
        self.usage.clear()
        builder._set_turn_allowance((self.key[0], scope), limit)
        count = builder.run_rollup_maintenance(self.dag, self.config, scope, usage=self.usage, **kwargs)
        assert count == len(self.usage)
        return [(item["kind"], date.fromisoformat(item["period"])) for item in self.usage]

    def rows(self, kind):
        return {
            date.fromisoformat(start): status for start, status in self.dag.connection.execute(
                "SELECT period_start, status FROM lcm_rollups WHERE scope=? AND period_kind=?",
                (SCOPE, kind),
            )
        }

    def row(self, kind, day):
        with closing(RollupStore(self.dag.db_path)) as store:
            return store.get_rollup(kind, day.isoformat(), SCOPE)

    def seed(self, *periods):
        with closing(RollupStore(self.dag.db_path)) as store:
            store.seed_missing([(kind, day.isoformat(), SCOPE) for kind, day in periods])

    def ready(self, day):
        with closing(RollupStore(self.dag.db_path)) as store:
            assert builder.build_day(store, self.dag, self.config, SCOPE, day)["status"] == "ready"

    def update(self, kind, day, *, status="stale", built_at=None, fingerprint=None, error=None):
        with closing(RollupStore(self.dag.db_path)) as store, store.connection:
            store.connection.execute(
                "UPDATE lcm_rollups SET status=?, built_at=?, source_fingerprint=?, error=? "
                "WHERE scope=? AND period_kind=? AND period_start=?",
                (status, built_at, fingerprint, error, SCOPE, kind, day.isoformat()),
            )

    def probes(self):
        days = []
        real = builder.day_sources

        def observe(connection, scopes, start, end, **kwargs):
            days.append(datetime.fromtimestamp(start, timezone.utc).date())
            return real(connection, scopes, start, end, **kwargs)

        self.patch.setattr(builder, "day_sources", observe)
        return days


@pytest.fixture
def history(tmp_path, monkeypatch, rollup_clock):
    pin_char_counter(monkeypatch)
    coverage = getattr(builder, "_LOOKBACK_COVERAGE", {})
    coverage.clear()
    builder._TURN_ALLOWANCES.clear()
    path = tmp_path / "lookback.db"
    with closing(SummaryDAG(path)) as dag, closing(message_store.MessageStore(path)) as messages:
        yield History(path, rollup_clock, monkeypatch, dag, messages)
    coverage.clear()
    builder._TURN_ALLOWANCES.clear()


@pytest.mark.parametrize("lookback", [2, 0, 90])
def test_disabled_mode_keeps_legacy_queries_order_and_operator_rebuild(history, monkeypatch, lookback):
    history.config.rollup_builds_per_turn = 0
    history.config.rollup_lookback_days = lookback
    old, monday, hidden = date(2026, 6, 8), date(2026, 7, 6), date(2026, 7, 14)
    for day in (old, monday, hidden):
        history.leaf(day)
    history.ready(monday)
    history.seed(("day", old))
    trace = []
    history.dag.connection.set_trace_callback(trace.append)
    coverage = getattr(builder, "_LOOKBACK_COVERAGE", {})
    key = history.key
    sentinel = object()
    coverage[key] = sentinel
    lock = getattr(builder, "_LOOKBACK_LOCK", None)
    if lock is not None:
        spy = Mock(side_effect=AssertionError("legacy mode accessed discovery"))
        monkeypatch.setattr(builder, "_discover_closed_periods", spy)

    order = history.run(2, after_compaction=True)
    assert order == [("day", old), ("week", monday)]
    assert history.row("day", hidden) is None
    assert coverage[key] is sentinel
    if lock is not None:
        spy.assert_not_called()
    queries = [stmt for stmt in trace if stmt.lstrip().startswith("SELECT period_kind, period_start")]
    expected = [
        builder._PENDING_ROLLUPS_SQL, builder._PENDING_AGGREGATES_SQL,
        builder._FAILED_ROLLUPS_SQL, builder._FAILED_AGGREGATES_SQL,
        builder._CATCHUP_DAYS_SQL, builder._CATCHUP_AGGREGATES_SQL,
    ]
    assert len(queries) == len(expected)
    for actual, template in zip(queries, expected):
        for chunk in template.strip().split("?"):
            assert chunk in actual

    op = SimpleNamespace(
        _config=history.config, _dag=history.dag, current_session_id=SCOPE,
        _summary_circuit_breaker=None, _rollup_spend_guard=None,
        try_acquire_rollup_operator_lease=lambda scope: (history.key[0], scope),
        release_rollup_operator_lease=Mock(),
    )
    direct = Mock(wraps=builder.build_day)
    monkeypatch.setattr(builder, "build_day", direct)
    _rollups_rebuild_text(["day", hidden.isoformat()], op)
    assert history.row("day", hidden)["status"] == "ready"
    assert direct.call_count == 1
    assert "attempt_cutoff" not in direct.call_args.kwargs
    op.release_rollup_operator_lease.assert_called_once_with(history.key)
    assert coverage.pop(key) is sentinel


def test_history_discovers_at_most_16_rows_in_nearest_first_order(history):
    history.set_today(date(2026, 8, 15))
    days = [history.today - n * DAY for n in range(1, 121)]
    for day in days:
        history.leaf(day)
    with closing(RollupStore(history.dag.db_path)) as store:
        assert store.connection.execute("SELECT COUNT(*) FROM lcm_rollup_invalidations").fetchone()[0] == 0
    probes = history.probes()
    seen = set()
    for _ in range(10):
        probes.clear()
        attempts = history.run()
        rows = history.rows("day")
        new = rows.keys() - seen
        assert len(new) <= 16
        assert len(set(probes)) <= 31
        assert new == set(days[len(seen):len(seen) + len(new)])
        assert [day for kind, day in attempts if kind == "day"] == sorted(new, reverse=True)
        assert rows.keys() <= set(days[:90])
        seen.update(rows)
    assert history.rows("day") == dict.fromkeys(days[:90], "ready")


@pytest.mark.parametrize(
    "settings",
    [{}, {"rollup_lookback_days": None}, {"rollup_lookback_days": "14"}, {"rollup_lookback_days": True}],
    ids=["missing", "none", "string", "bool"],
)
def test_invalid_lookback_uses_default(history, settings):
    values = vars(history.config).copy()
    del values["rollup_lookback_days"]
    history.config = SimpleNamespace(**values, **settings)
    edge = history.today - 90 * DAY
    stale = edge - 10 * DAY
    for day in (edge, edge - DAY, stale):
        history.leaf(day)
    history.seed(("day", stale))

    assert history.run() == [("day", stale)]
    history.run()
    assert history.run() == [("day", edge)]
    assert history.rows("day") == {stale: "ready", edge: "ready"}


@pytest.fixture
def stale_day_and_eligible_aggregates(history):
    stale = date(2026, 5, 11)
    monday = date(2026, 6, 1)
    history.leaf(stale)
    history.leaf(monday)
    history.ready(monday)
    history.seed(("day", stale), ("week", monday), ("month", monday))
    return stale, monday


@pytest.mark.parametrize("failure", ["at-call", "at-aggregate-seed"])
def test_discovery_failure_keeps_day_work(history, stale_day_and_eligible_aggregates, monkeypatch, caplog, failure):
    stale, monday = stale_day_and_eligible_aggregates
    registry = builder._LOOKBACK_COVERAGE
    registry[history.key] = (history.today - 90 * DAY, history.today - 2 * DAY, stale)
    registry[(history.key[0], "other")] = registry[history.key]
    before = list(registry.items())
    error = RuntimeError("discovery failed")
    if failure == "at-call":
        monkeypatch.setattr(builder, "_discover_closed_periods", Mock(side_effect=error))
    else:
        # Recent seeds and the discovery day scan run before aggregate seeding.
        monkeypatch.setattr(RollupStore, "seed_missing", Mock(side_effect=[None, None, error]))

    with caplog.at_level("DEBUG", logger=builder.logger.name):
        assert history.run() == [("day", stale)]
    assert any(record.levelname == "DEBUG" and record.exc_info and record.exc_info[1] is error
               for record in caplog.records)
    assert list(registry.items()) == before
    assert history.row("day", stale)["status"] == "ready"
    for kind in ("week", "month"):
        assert history.row(kind, monday)["status"] == "stale"
        assert history.row(kind, monday)["built_at"] is None


def test_out_of_range_earliest_keeps_day_work(history, stale_day_and_eligible_aggregates, caplog):
    stale, monday = stale_day_and_eligible_aggregates
    bad_id = history.leaf(stale - DAY)
    connection = history.dag.connection
    with connection:
        connection.execute("UPDATE summary_nodes SET earliest_at=? WHERE node_id=?", (-1e18, bad_id))
        # Isolate discovery from the invalidation drain, which converts the same timestamp.
        connection.execute("DELETE FROM lcm_rollup_invalidations WHERE scope=?", (SCOPE,))
    registry = builder._LOOKBACK_COVERAGE
    registry[(history.key[0], "other")] = (stale, monday, stale)
    before = list(registry.items())

    with caplog.at_level("DEBUG", logger=builder.logger.name):
        assert history.run() == [("day", stale)]
    assert any(record.exc_info and isinstance(record.exc_info[1], (ValueError, OverflowError, OSError))
               for record in caplog.records)
    assert list(registry.items()) == before
    assert history.row("day", stale)["status"] == "ready"
    for kind in ("week", "month"):
        assert history.row(kind, monday)["status"] == "stale"
        assert history.row(kind, monday)["built_at"] is None


def test_missing_earliest_column_keeps_day_candidate(history, stale_day_and_eligible_aggregates, monkeypatch, caplog):
    stale, monday = stale_day_and_eligible_aggregates
    with history.dag.connection as connection:
        connection.execute(
            "CREATE TEMP TABLE summary_nodes AS SELECT node_id, session_id, summary, created_at, latest_at "
            "FROM main.summary_nodes"
        )
    # The day builder's frontier query also reads earliest_at. Observe the
    # maintenance handoff on this deliberately incomplete schema.
    build_day = Mock(return_value=None)
    monkeypatch.setattr(builder, "build_day", build_day)
    with caplog.at_level("DEBUG", logger=builder.logger.name):
        assert history.run() == []
    assert any(record.exc_info and isinstance(record.exc_info[1], OperationalError)
               and "no such column: earliest_at" in str(record.exc_info[1]) for record in caplog.records)
    build_day.assert_called_once()
    assert build_day.call_args.args[4] == stale.isoformat()
    assert history.key not in builder._LOOKBACK_COVERAGE
    for kind in ("week", "month"):
        assert history.row(kind, monday)["status"] == "stale"
        assert history.row(kind, monday)["built_at"] is None


@pytest.mark.parametrize("lookback", [0, -4])
def test_unlimited_stops_at_earliest_summary(history, lookback):
    history.config.rollup_lookback_days = lookback
    earliest = history.today - 70 * DAY
    history.leaf(earliest)
    probes = history.probes()
    for _ in range(4):
        history.run()
    assert history.rows("day") == {earliest: "ready"}
    assert min(probes) == earliest
    probes.clear()
    assert not history.run()
    assert probes == []


@pytest.mark.parametrize("blocked", ["stale", "failed"])
def test_week_waits_without_claim_then_beats_older_day(history, blocked):
    monday = date(2026, 7, 6)
    old = monday - 10 * DAY
    history.leaf(monday)
    history.leaf(old)
    history.seed(("day", monday), ("week", monday))
    if blocked == "failed":
        history.update("day", monday, status="failed", built_at=history.clock[0].isoformat())
        assert history.run(1) == [("day", old)]
        assert history.row("week", monday)["built_at"] is None
        history.clock[0] += timedelta(hours=1)
    assert history.run(1) == [("day", monday)]
    assert history.row("week", monday)["built_at"] is None
    assert history.run(1) == [("week", monday)]
    assert history.row("week", monday)["status"] == "ready"
    if blocked == "stale":
        assert history.row("day", old)["status"] == "stale"


def test_week_waits_for_stale_day_when_another_day_is_ready(history, monkeypatch):
    monday = date(2026, 7, 6)
    tuesday = monday + DAY
    history.leaf(monday)
    history.leaf(tuesday)
    history.ready(monday)
    history.seed(("day", tuesday), ("week", monday))
    previously_built_at = noon(monday + 7 * DAY).isoformat()
    history.update("week", monday, built_at=previously_built_at)
    build_week = Mock(wraps=builder.build_week)
    monkeypatch.setattr(builder, "build_week", build_week)

    attempts = history.run(1)
    build_week.assert_not_called()
    assert history.row("week", monday)["built_at"] == previously_built_at
    assert attempts == [("day", tuesday)]
    assert history.row("day", tuesday)["status"] == "ready"

    assert history.run(1) == [("week", monday)]
    build_week.assert_called_once()
    assert history.row("week", monday)["status"] == "ready"


def test_straddling_week_and_older_days_are_never_claimed_or_seeded(history):
    week = date(2026, 7, 6)
    history.config.rollup_lookback_days = (history.today - week).days - 2
    for day in (week, week + 3 * DAY):
        history.leaf(day)
    history.seed(("week", week))
    for _ in range(4):
        history.run()
        history.clock[0] += timedelta(hours=2)
        assert history.rows("day") == {week + 3 * DAY: "ready"}
        assert history.row("week", week)["built_at"] is None


def test_eligible_week_is_found_behind_more_than_64_parked_weeks(history):
    recent_monday = date(2026, 7, 6)
    history.config.rollup_lookback_days = 0
    old = recent_monday - 65 * 7 * DAY
    history.leaf(old)
    history.ready(old)
    weeks = [recent_monday - i * 7 * DAY for i in range(65)]
    history.seed(*[("week", week) for week in weeks])
    with closing(RollupStore(history.dag.db_path)) as store:
        for week in weeks:
            token = store.upsert_building("day", week.isoformat(), SCOPE)
            assert store.park_refused(token, builder._PARK_REASON, "parked:fixture")
    for _ in range(17):
        history.run(1)
    assert history.row("week", old)["status"] == "ready"
    assert all(history.row("week", week)["built_at"] is None for week in weeks)


def test_period_end_drives_order_with_weeks_before_months_on_ties(history):
    # May 31, 2026 is both a Sunday and a month end.
    history.set_today(date(2026, 6, 1))
    month, week, older = date(2026, 5, 1), date(2026, 5, 25), date(2026, 4, 30)
    for day in (older, week):
        history.leaf(day)
    history.ready(week)
    history.seed(("day", older))
    assert history.run(3) == [("week", week), ("month", month), ("day", older)]


def test_day_goes_before_week_with_the_same_end(history, monkeypatch):
    sunday = date(2026, 7, 12)
    week = sunday - 6 * DAY
    history.leaf(sunday)
    history.seed(("day", sunday), ("week", week))
    real_builder = builder.build_day
    attempts = []

    # Simulate another worker publishing the day's row after the day query.
    # Both entries can then occur in a materialized candidate list.
    class Connection:
        def execute(self, query, params):
            if query == builder._FAILED_ROLLUPS_SQL:
                history.ready(sunday)
            return connection.execute(query, params)

    connection = history.dag.connection
    fake_dag = SimpleNamespace(db_path=history.dag.db_path, connection=Connection())

    def day(store, dag, config, scope, start, **kwargs):
        if dag is fake_dag:
            attempts.append("day")
        return real_builder(store, history.dag, config, scope, start, **kwargs)

    real_week = builder.build_week

    def aggregate(store, dag, config, scope, start, **kwargs):
        attempts.append("week")
        return real_week(store, history.dag, config, scope, start, **kwargs)

    monkeypatch.setattr(builder, "build_day", day)
    monkeypatch.setattr(builder, "build_week", aggregate)
    builder._set_turn_allowance(history.key, 2)
    assert builder.run_rollup_maintenance(fake_dag, history.config, SCOPE) == 1
    assert attempts == ["day", "week"]


def test_day_restaled_after_selection_still_defers_at_claim(history, monkeypatch):
    monday = date(2026, 7, 6)
    history.leaf(monday)
    history.ready(monday)
    build_week = builder.build_week
    defer = Mock(wraps=builder._defer_for_pending_days)
    monkeypatch.setattr(builder, "_defer_for_pending_days", defer)

    def restale(*args, **kwargs):
        history.update("day", monday)
        return build_week(*args, **kwargs)

    monkeypatch.setattr(builder, "build_week", restale)
    assert not history.run()
    assert history.row("week", monday)["built_at"] == history.clock[0].isoformat()
    assert monday.isoformat() in history.row("week", monday)["error"]
    defer.assert_called_once()


@pytest.mark.parametrize("early_retry_used", [False, True])
def test_merged_idle_day_is_seeded_by_existing_deferral(history, early_retry_used):
    monday = date(2026, 7, 6)
    first, idle, last = (monday + n * DAY for n in (4, 5, 6))
    parent = history.merge(first, last)
    for day in (first, last):
        history.ready(day)
    assert history.row("day", idle) is None

    if early_retry_used:
        history.update("week", monday, built_at=(history.clock[0] - timedelta(minutes=5)).isoformat(),
                       fingerprint=builder.CATCHUP_FINGERPRINT_PREFIX)
    assert not history.run()
    assert history.row("week", monday)["built_at"] == history.clock[0].isoformat()
    assert idle.isoformat() in history.row("week", monday)["error"]
    assert history.row("day", idle)["status"] == "stale"
    assert history.run() == [("day", idle)]
    assert history.row("day", idle)["source_node_ids"] == [parent]
    if early_retry_used:
        assert not history.run()
        history.clock[0] += timedelta(hours=1)
    assert history.run() == [("week", monday)]


def test_next_pass_handles_day_closed_at_midnight(history):
    yesterday, today = history.today - DAY, history.today
    history.leaf(yesterday)
    history.leaf(today)
    assert history.run() == [("day", yesterday)]
    assert history.row("day", today) is None
    history.clock[0] = noon(today + DAY) - timedelta(hours=12)
    assert history.run() == [("day", today)]


def test_unlimited_covers_first_partial_calendar_periods(history):
    history.set_today(date(2026, 8, 4))
    wednesday = date(2026, 7, 15)
    history.config.rollup_lookback_days = 0
    history.leaf(wednesday)
    assert history.run() == [("day", wednesday)]
    assert history.run() == [("month", wednesday.replace(day=1)), ("week", wednesday - 2 * DAY)]


def test_dense_month_requires_multiple_passes(history):
    history.set_today(date(2026, 8, 1))
    month = date(2026, 7, 1)
    for n in range(31):
        history.leaf(month + n * DAY)
    history.seed(("month", month))
    history.run()
    assert len(history.rows("day")) == 16
    assert history.row("month", month)["built_at"] is None
    history.run()
    assert len(history.rows("day")) == 31
    assert set(history.rows("day").values()) == {"ready"}
    assert history.row("month", month)["built_at"] is None
    assert history.run()[0] == ("month", month)


@pytest.mark.parametrize("early", [False, True])
def test_moving_edge_removes_an_eligible_week(history, early):
    monday = date(2026, 7, 6)
    history.config.rollup_lookback_days = (history.today - monday).days
    history.leaf(monday)
    history.seed(("day", monday), ("week", monday))
    assert history.run(1) == [("day", monday)]
    history.clock[0] += DAY
    stamp = None
    if early:
        stamp = history.clock[0].isoformat()
        history.update("week", monday, built_at=stamp, fingerprint=builder.CATCHUP_FINGERPRINT_PREFIX)
    assert not history.run()
    assert history.row("week", monday)["built_at"] == stamp
    assert history.row("week", monday)["status"] == "stale"


def test_discovery_recovers_missing_week_from_ready_days(history):
    monday = date(2026, 7, 6)
    history.leaf(monday)
    history.ready(monday)
    with closing(RollupStore(history.dag.db_path)) as store, store.connection:
        store.connection.execute("DELETE FROM lcm_rollups WHERE period_kind='week'")
    assert history.row("week", monday) is None
    assert history.run() == [("week", monday)]
    assert history.row("week", monday)["status"] == "ready"


def test_walk_resumes_after_time_budget(history, monkeypatch):
    days = [history.today - n * DAY for n in range(1, 8)]
    for day in days:
        history.leaf(day)
    probes = history.probes()
    real = builder.day_sources

    def slow(*args, **kwargs):
        result = real(*args, **kwargs)
        if len(probes) == 3:
            history.elapsed += 6
        return result

    with monkeypatch.context() as patch:
        patch.setattr(builder, "day_sources", slow)
        assert not history.run()
    assert probes == days[:3]
    assert history.rows("day") == dict.fromkeys(days[:3], "stale")
    probes.clear()
    history.run()
    assert probes[:4] == days[3:]
    assert history.rows("day") == dict.fromkeys(days, "ready")


def test_large_gap_restarts_from_yesterday_without_duplicates(history):
    original = history.today - DAY
    history.leaf(original)
    new = history.today + 39 * DAY
    history.leaf(new)
    assert history.run() == [("day", original)]
    rollup_id = history.row("day", original)["rollup_id"]
    probes = history.probes()
    history.set_today(new + DAY)
    assert history.run() == [("day", new)]
    assert probes[:2] == [new, new - DAY]
    history.run()
    assert history.row("day", original)["rollup_id"] == rollup_id


def test_registry_is_bounded_and_evicts_oldest(history):
    history.config.rollup_lookback_days = -1
    for index in range(257):
        scope = f"scope-{index}"
        # Each scope has a summary, but no closed day to build.
        history.leaf(history.today, scope)
    for index in range(257):
        history.run(scope=f"scope-{index}")
    registry = getattr(builder, "_LOOKBACK_COVERAGE", {})
    assert len(registry) == 256
    assert (history.key[0], "scope-0") not in registry
    assert (history.key[0], "scope-256") in registry


def test_registry_evicts_least_recently_written(history):
    registry = builder._LOOKBACK_COVERAGE
    path, _ = history.key
    entry = (history.today - 90 * DAY, history.today - DAY, history.today)
    registry[history.key] = entry
    registry.update({(path, f"scope-{index}"): entry for index in range(255)})

    assert not history.run()
    history.leaf(history.today, "new")
    assert not history.run(scope="new")
    assert len(registry) == 256
    assert history.key in registry
    assert (path, "scope-0") not in registry
    assert (path, "new") in registry


def test_early_retry_week_passes_boolean_catchup(history, monkeypatch):
    monday = date(2026, 7, 6)
    history.leaf(monday)
    history.ready(monday)
    history.seed(("week", monday))
    history.update("week", monday, built_at=history.clock[0].isoformat(),
                   fingerprint=builder.CATCHUP_FINGERPRINT_PREFIX)
    build_week = Mock(wraps=builder.build_week)
    monkeypatch.setattr(builder, "build_week", build_week)

    assert history.run() == [("week", monday)]
    build_week.assert_called_once()
    assert build_week.call_args.kwargs["catchup"] is True


def test_restart_requires_coverage_before_week_can_be_retried(history):
    monday = date(2026, 6, 1)
    history.leaf(monday)
    history.ready(monday)
    rollup_id = history.row("day", monday)["rollup_id"]
    assert not history.run()
    assert history.run() == [("month", monday), ("week", monday)]
    stamp = history.clock[0].isoformat()
    history.update("week", monday, built_at=stamp, fingerprint=builder.CATCHUP_FINGERPRINT_PREFIX)
    getattr(builder, "_LOOKBACK_COVERAGE", {}).clear()
    builder._TURN_ALLOWANCES.clear()
    assert not history.run()
    assert history.row("week", monday)["built_at"] == stamp
    assert history.run() == [("week", monday)]
    assert history.row("day", monday)["rollup_id"] == rollup_id


def test_steady_idle_pass_does_not_probe_days_or_frontier(history, monkeypatch):
    monday = date(2026, 7, 6)
    history.leaf(monday)
    assert history.run() == [("day", monday)]
    assert history.run() == [("week", monday)]
    probe = Mock(wraps=builder.day_sources)
    frontier = Mock(wraps=builder._scope_frontier)
    monkeypatch.setattr(builder, "day_sources", probe)
    monkeypatch.setattr(builder, "_scope_frontier", frontier)
    assert not history.run()
    probe.assert_not_called()
    frontier.assert_not_called()


def test_recent_seed_can_build_day_outside_window(history):
    old = history.today - 10 * DAY
    history.config.rollup_lookback_days = 2
    history.leaf(old)
    work = []
    engine = SimpleNamespace(
        _schedule_rollup_maintenance=lambda scope, *, seed: work.append((scope, seed)),
    )
    day = SimpleNamespace(
        start=noon(old), miss="absent",
        sources=SimpleNamespace(uncertain=False, nodes=[SimpleNamespace(session_id=SCOPE)]),
    )
    recent._request_recent_seeds(engine, SCOPE, [day])
    assert work == [(SCOPE, (("day", old.isoformat()),))]
    assert history.run(seed=work[0][1]) == [("day", old)]


def test_discovery_lock_is_free_in_probes_builders_and_summarizer(history, monkeypatch):
    history.leaf(history.today - 2 * DAY)
    observations = []
    lock = getattr(builder, "_LOOKBACK_LOCK", None)

    def checking(label, func):
        def run(*args, **kwargs):
            free = lock is not None and lock.acquire(blocking=False)
            observations.append((label, free))
            if free:
                lock.release()
            return func(*args, **kwargs)
        return run

    monkeypatch.setattr(builder, "day_sources", checking("probe", builder.day_sources))
    monkeypatch.setattr(builder, "build_day", checking("build", builder.build_day))
    monkeypatch.setattr(builder, "summarize_with_escalation", checking("summarize", history.provider))
    assert history.run() == [("day", history.today - 2 * DAY)]
    assert observations[-2:] == [("build", True), ("summarize", True)]
    assert observations[:-2] and set(observations[:-2]) == {("probe", True)}
