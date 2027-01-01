"""#3280: a store that existed before it knew its own zone moves to the person's days by itself, once.

"An older store" is a generated one without the notes this release writes; "an older version" is a pass with local days
off, which is what a release without the store's own zone does. The real v0.34.2 was played by hand.
"""

import json
import sqlite3
import time
from contextlib import closing, contextmanager
from datetime import date, datetime, timedelta

import pytest

from hermes_lcm import mcp_reader, rollup_builder, rollup_periods
from hermes_lcm.command import _own_days_line, _rollups_status_text
from hermes_lcm.config import LCMConfig
from hermes_lcm.rollup_periods import RollupCalendar, store_calendar, stored_rollup_zone, unopened_calendar
from tests import test_issue_3280_local_days as days
from tests.test_issue_3280_own_day import BKK, NOTE, TYO, _metadata, _rows, host, opened  # noqa: F401

MOVE, FIRST = "local_day_move", "rollup_first_level_store"
LAST = date(2026, 6, 11)  # The harness's clock starts on 12 June at noon, UTC.
OWN = {NOTE, MOVE, FIRST, "rollup_time_zone"}


@pytest.fixture
def older(host, opened, tmp_path, monkeypatch):  # noqa: F811
    """A store as an older release leaves it, with ready texts of UTC days, and what an update does with it."""
    made = []

    def make(count, name="older", scopes=(days.SCOPE,), **settings):
        path = tmp_path / name / "lcm.db"
        path.parent.mkdir()
        h = days.Harness(path, monkeypatch)
        made.append(h)
        with h.dag.connection as conn:
            conn.execute("DELETE FROM metadata WHERE key=?", (FIRST,))
        for scope in scopes:
            for n in range(count):
                for hour in (2, 20):  # In Bangkok 20:00 UTC is the next day.
                    day = LAST - timedelta(days=n)
                    h.leaf(days._ts(day, hour), f"Entry {day} {hour}.", scope=scope)
        h.settle()
        assert not OWN & set(_metadata(path)) and all(row[3] == "ready" for row in _rows(h) if row[2] == days.SCOPE and row[1] < "2026-06-08" and row[0] == "day")
        for key, value in settings.items():
            setattr(h.config, key, value)

        def update_as(zones=None, **chosen):
            host.process(**(zones or {"hermes": BKK}))
            engine = opened(path, **chosen)
            h.calls.clear()
            return engine
        h.update_as, h.update = update_as, lambda **zones: update_as(zones, **settings)
        return h

    yield make
    for h in made:
        h.close()


def _texts(h):
    """The periods that have a ready text of the person's days. A week this short is stored without a call."""
    return {row[:2] for row in _rows(h) if row[3] == "ready" and row[5] and "first:" in row[5]}


def _only_the_new_day(h):
    """12 June ends in Bangkok while the clock runs on: that day is written, and nothing a second time."""
    return all("[Target day 2026-06-12" in text for text, _ in h.calls)


def test_an_older_store_moves_once_and_answers_in_the_persons_days_at_once(older):
    h = older(12)
    h.update()
    noted = _metadata(h.path)
    assert (noted[NOTE], noted[FIRST], noted[MOVE]) == (BKK, "1", "") and "rollup_time_zone" not in noted
    answer = h.recent("yesterday")
    assert answer["time_zone"] == BKK and answer["fallback_reason"] == "time_zone"
    assert answer["window"]["start"] == "2026-06-10T17:00:00Z" and "2026-06-10 20" in json.dumps(answer)
    h.settle()
    noted = _metadata(h.path)
    assert noted["rollup_time_zone"] == BKK and noted[MOVE]
    ready = _texts(h)
    assert {("day", "2026-06-11"), ("day", "2026-06-10"), ("week", "2026-06-01")} <= ready
    assert len(h.calls) == len([row for row in ready if row[0] == "day"]) and set(h.served(days.PERIODS)) == {BKK}
    # A later start and later passes find nothing to do.
    h.update()
    h.settle()
    assert _only_the_new_day(h) and _metadata(h.path) == noted


@pytest.mark.parametrize("settings", [
    {"local_days": False}, {"local_days": True, "summary_time_zone": TYO}, {"rollup_from_first_level": False},
    {"rollup_from_first_level": True}, {"temporal_rollups_enabled": False},
], ids=lambda settings: "-".join(f"{key}={value}" for key, value in settings.items()))
def test_whoever_has_chosen_keeps_the_store_as_it_is(older, settings):
    h = older(12, **settings)
    before = _metadata(h.path), _rows(h)
    engine = h.update()
    assert (_metadata(h.path), _rows(h)) == before
    assert not engine.tool_calendar().noted
    if settings != {"local_days": True, "summary_time_zone": TYO} and "temporal_rollups_enabled" not in settings:
        h.settle()
        assert stored_rollup_zone(h.dag.connection) is None and not h.calls
    assert not {NOTE, MOVE, FIRST} & set(_metadata(h.path))


def test_a_store_that_had_the_persons_days_by_the_switch_moves_when_the_switch_goes(older):
    """Its days have the right borders and the older form, which the newer weeks cannot be made of."""
    h = older(12, local_days=True, summary_time_zone=BKK)
    h.update()
    h.settle()
    assert _metadata(h.path)["rollup_time_zone"] == BKK and not _texts(h) and NOTE not in _metadata(h.path)
    h.config.local_days, h.config.summary_time_zone = None, "UTC"
    h.update_as(local_days=None, summary_time_zone="UTC")
    answer = h.recent("yesterday")  # Before the first pass the messages and summaries of the day answer, not the old text.
    assert answer["fallback_reason"] == "time_zone" and answer["window"]["start"] == "2026-06-10T17:00:00Z"
    h.settle()
    noted = _metadata(h.path)
    assert (noted[NOTE], noted[FIRST]) == (BKK, "1") and noted[MOVE]
    assert {("day", "2026-06-11"), ("day", "2026-06-10"), ("week", "2026-06-01")} <= _texts(h)
    assert not [row for row in _rows(h) if row[3] == "failed"]
    # Once, as in every other store.
    h.update_as(local_days=None, summary_time_zone="UTC")
    h.settle()
    assert _only_the_new_day(h) and _metadata(h.path) == noted


def test_readers_move_nothing_and_the_descriptions_say_what_the_opening_will_do(older, host, opened):  # noqa: F811
    h = older(3)
    before = _metadata(h.path)
    host.process(hermes=BKK)
    reader = mcp_reader.StoreReader(h.path, h.path.parent, config=LCMConfig(embeddings_enabled=False))
    assert BKK not in json.dumps(mcp_reader.handle(reader, {"id": 1, "method": "tools/list"}))
    assert not unopened_calendar(h.path, LCMConfig(), opens=False).enabled
    engine = opened(h.path, use=False)
    described = json.dumps(engine.get_tool_schemas())
    assert f"that day in {BKK}." in described and _metadata(h.path) == before
    engine._ensure_storage()
    assert json.dumps(engine.get_tool_schemas()) == described and _metadata(h.path)[NOTE] == BKK


def test_a_move_costs_at_most_45_texts_and_older_days_come_when_asked_for(older):
    h = older(120)
    engine = h.update()
    h.settle()
    engine._session_id = days.SCOPE
    assert "moving" not in _own_days_line(engine)  # The days that wait for a question do not count as left over.
    written = sorted(start for kind, start in _texts(h) if kind == "day")
    assert 34 <= len(written) == len(h.calls) and len(_texts(h)) <= 45 and written[0] > "2026-05-01"
    # Nothing more by itself, also after a new summary in a week that lacks days.
    h.calls.clear()
    h.settle()
    assert _only_the_new_day(h)
    h.calls.clear()
    # A question for an old day brings that day and no other.
    day = "2026-03-10"
    waiting = lambda: h.store.connection.execute(  # noqa: E731
        "SELECT COUNT(*) FROM lcm_rollups WHERE period_kind='day' AND source_fingerprint='waits:' AND status='stale'").fetchone()[0]
    left = waiting()
    answer = h.recent(f"date:{day}")
    assert answer["time_zone"] == BKK and f"Entry {day} 2." in json.dumps(answer)
    assert h.seeds == [(("day", day),)]
    h.run(seed=h.seeds.pop())
    h.settle()
    assert len(h.calls) == 1 and ("day", day) in _texts(h) and waiting() == left - 1
    assert set(h.served([f"date:{day}"])) == {BKK}
    # A question for an old week brings its days, and then the week.
    h.calls.clear()
    h.recent("week:2026-W15")
    h.run(seed=h.seeds.pop())
    h.settle()
    assert len(h.calls) == 7 and ("week", "2026-04-06") in _texts(h)


def test_periods_from_an_invalidation_already_queued_wait_while_new_events_release_them(older):
    """An old day beyond the 45 waits, also if it only stands in the queue: its week would bring its days, and so on."""
    h = older(60)
    with h.store.connection as conn:
        conn.execute("DELETE FROM lcm_rollups WHERE (period_kind, period_start) IN "
                     "(('week', '2026-04-06'), ('month', '2026-04-01'))")
    pending_day = date(2026, 4, 8)
    h.leaf(days._ts(pending_day, 4), "An invalidation pending at the update.")
    h.update()
    h.settle()
    assert min(start for kind, start in _texts(h) if kind == "day") > "2026-05-01" and len(h.calls) <= 45
    targets = (("day", str(pending_day)), ("week", "2026-04-06"), ("month", "2026-04-01"))

    def fingerprints():
        return [h.store.get_rollup(kind, start, days.SCOPE)["source_fingerprint"] for kind, start in targets]

    assert fingerprints() == ["waits:"] * 3
    h.leaf(days._ts(pending_day, 5), "Coverage first published after the update.")
    h.store.calendar = store_calendar(h.dag.connection, h.config)
    assert h.store.drain_invalidations() == 1
    assert fingerprints() == [None] * 3
    h.settle()
    assert ("day", str(pending_day)) in _texts(h)


def test_the_newest_days_count_for_the_batch_also_when_they_only_stand_in_the_queue_of_changes(older):
    """A day that no pass has seen has no row yet. It comes before older days that have one."""
    h = older(3)
    conn = h.dag.connection
    with conn:
        conn.execute("DELETE FROM lcm_rollups WHERE period_kind='day' AND period_start='2026-06-11'")
    h.leaf(days._ts(LAST, 3), "Only in the queue.")
    h.leaf(days._ts(LAST - timedelta(days=60), 3), "Queued, too, and old.")
    h.update()
    h.settle()
    assert {("day", "2026-06-11"), ("day", "2026-04-12")} <= _texts(h) and len(h.calls) < 45


def test_the_older_way_of_building_leaves_parked_days_alone(older):
    h = older(120)
    h.update()
    h.settle()
    h.calls.clear()
    h.config.rollup_from_first_level = False
    h.settle()
    assert len(h.calls) <= 2  # The day that ends while the clock runs on, and nothing of the parked history.


def test_going_back_to_utc_days_costs_no_more_than_the_way_there(older):
    h = older(120)
    h.update()
    h.settle()
    h.calls.clear()
    h.config.local_days = False
    h.settle()
    assert stored_rollup_zone(h.store.connection) == "UTC" and 30 <= len(h.calls) <= 45
    assert set(h.served(days.PERIODS)) == {"UTC"}


def test_exactly_45_periods_by_newest_day_across_chats(older):
    h = older(80)
    other_day = LAST + timedelta(days=1)
    h.leaf(days._ts(other_day, 2), "Newer day.", scope="short-chat")
    h.leaf(days._ts(LAST, 2), "Another day in the same week.", scope="short-chat")
    h.settle()
    h.update()
    h.store.calendar = store_calendar(h.dag.connection, h.config)
    h.store.reconcile_calendar()
    kept = {(kind, start, scope) for kind, start, scope, _, _, fingerprint, _ in _rows(h) if fingerprint is None}
    assert len(kept) == 45
    assert {("day", str(other_day), "short-chat"), ("week", "2026-06-08", "short-chat"),
            ("month", "2026-06-01", "short-chat")} <= kept
    kept_days = sorted(start for kind, start, scope in kept if kind == "day" and scope == days.SCOPE)
    assert kept_days == [str(other_day - timedelta(days=n)) for n in reversed(range(len(kept_days)))]


def test_beside_an_older_version_a_store_moves_once_in_24_hours(older):
    h = older(12)
    h.update()
    h.settle()
    zone = lambda: stored_rollup_zone(h.store.connection)  # noqa: E731
    first = _metadata(h.path)[MOVE]
    h.clock.current = datetime.fromisoformat(first) + timedelta(hours=1)
    h.config.local_days, h.config.rollup_from_first_level = False, False
    h.run()
    h.config.local_days = h.config.rollup_from_first_level = None
    assert zone() == "UTC"
    h.calls.clear()
    for hour in (2, 12, 23):
        h.clock.current = datetime.fromisoformat(first) + timedelta(hours=hour)
        with h.patch.context() as patch:  # A pass in this time does not even ask for the right to write.
            patch.setattr(h.store, "_write_transaction", None)
            h.store.calendar = store_calendar(h.dag.connection, h.config)
            h.store.reconcile_calendar()
        assert h.run() == 0 and zone() == "UTC"
        rollup_builder.mark_stale_for_published_summary(
            h.dag, days.SCOPE, None, None, calendar=store_calendar(h.dag.connection, h.config))
        answer = h.recent("date:2026-06-10")
        assert answer["time_zone"] == BKK and answer["fallback_reason"] == "time_zone" and "Entry 2026-06-09 20" in json.dumps(answer)
        assert not h.served(["date:2026-06-10", "yesterday"])
    assert zone() == "UTC" and not h.calls and _metadata(h.path)[MOVE] == first
    h.clock.current = datetime.fromisoformat(first) + timedelta(hours=24)
    h.settle()
    assert zone() == BKK and _metadata(h.path)[MOVE] > first and set(h.served(days.PERIODS)) == {BKK}


def test_an_older_version_that_runs_on_costs_one_move_in_24_hours(older, caplog):
    """Four days, every six hours a pass of the old counting and then one of this version."""
    h = older(12)
    h.update()
    h.settle()
    first, moves = datetime.fromisoformat(_metadata(h.path)[MOVE]), []
    zone = lambda: stored_rollup_zone(h.store.connection)  # noqa: E731
    with caplog.at_level("WARNING"):
        for step in range(1, 17):
            h.clock.current = first + timedelta(hours=6 * step, minutes=step)
            h.config.local_days = h.config.rollup_from_first_level = False
            h.run()
            assert zone() == "UTC"
            h.config.local_days = h.config.rollup_from_first_level = None
            h.calls.clear()
            h.run()
            moves.append((zone(), bool(h.calls)))
    assert moves == [("UTC", False), ("UTC", False), ("UTC", False), (BKK, True)] * 4
    assert sum("Restart every Hermes process" in record.getMessage() for record in caplog.records) == 4


def test_two_processes_with_two_set_zones_move_a_store_once_more_and_then_once_in_24_hours(older):
    h = older(12)
    h.update()
    h.settle()
    seen = []
    for zone in (TYO, BKK, TYO, BKK, TYO, BKK):
        h.update(hermes=zone)
        h.run()
        seen.append(stored_rollup_zone(h.store.connection))
    assert seen == [TYO] * 6
    h.clock.current += timedelta(hours=25)
    for zone in (BKK, TYO, BKK):
        h.update(hermes=zone)
        h.run()
        assert stored_rollup_zone(h.store.connection) == BKK


def test_a_zone_somebody_sets_and_the_switch_do_not_wait(older):
    h = older(12)
    h.update()
    h.run()
    h.update(hermes=TYO)
    h.run()
    assert stored_rollup_zone(h.store.connection) == TYO
    h.config.local_days = False
    h.run()
    assert stored_rollup_zone(h.store.connection) == "UTC"


def test_in_utc_the_old_texts_and_the_way_of_building_stay(older):
    h = older(12)
    before = _metadata(h.path), _rows(h)
    h.update(hermes="UTC")
    h.settle()
    assert not h.calls and (_metadata(h.path), _rows(h)) == before
    h.update(hermes=BKK)
    assert _metadata(h.path)[NOTE] == BKK


def test_a_store_that_is_being_written_gets_its_zone_at_the_next_opening(older, host):  # noqa: F811
    h = older(3)
    host.process(hermes=BKK)
    with closing(sqlite3.connect(h.path)) as other, closing(sqlite3.connect(h.path, timeout=5)) as conn:
        other.execute("BEGIN IMMEDIATE")
        started = time.monotonic()
        rollup_periods.note_day_zone(conn, LCMConfig(), h.path, new=False)
        conn.commit()
        assert rollup_periods.engine_calendar(h.engine()).name == BKK
        assert time.monotonic() - started < 2
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 5_000
        other.rollback()
    assert NOTE not in _metadata(h.path)
    h.update()
    assert _metadata(h.path)[NOTE] == BKK


def test_a_first_open_that_loses_the_insert_race_uses_the_winning_zone(older, host):  # noqa: F811
    h = older(3)
    host.process(hermes=BKK)
    choose = rollup_periods._own_zone
    conn = h.dag.connection

    def other_process(*args, **kwargs):
        zone = choose(*args, **kwargs)
        conn.execute("INSERT INTO metadata VALUES (?, ?)", (NOTE, TYO))
        return zone

    h.patch.setattr(rollup_periods, "_own_zone", other_process)
    rollup_periods.note_day_zone(conn, LCMConfig(), h.path, new=False)
    conn.commit()
    metadata = _metadata(h.path)
    assert metadata[NOTE] == TYO and not {MOVE, FIRST} & metadata.keys()
    assert rollup_periods._opened_stores[str(h.path.resolve())] == TYO


def test_move_rechecks_the_wait_after_getting_the_writer_lock(older):
    h = older(3)
    h.update()
    store = h.store
    store.calendar = store_calendar(h.dag.connection, h.config)
    real_write = store._write_transaction
    mark = h.clock.current.isoformat()

    @contextmanager
    def other_process():
        with h.dag.connection as conn:
            conn.execute("UPDATE metadata SET value=? WHERE key=?", (mark, MOVE))
        with real_write():
            yield

    h.patch.setattr(store, "_write_transaction", other_process)
    store.reconcile_calendar()
    assert store.zone_lost and not store.zone_moved
    assert stored_rollup_zone(store.connection) is None and _metadata(h.path)[MOVE] == mark


def test_a_future_move_time_waits_24_hours_from_the_corrected_clock(older):
    h = older(3)
    engine = h.update()
    h.settle()
    h.config.local_days = False
    h.run()
    h.config.local_days = None
    h.clock.current -= timedelta(days=4)
    corrected = h.clock.current
    deadline = corrected + timedelta(hours=24)
    assert f"after {deadline:%Y-%m-%d %H:%M} UTC" in _own_days_line(engine)
    assert h.run() == 0 and _metadata(h.path)[MOVE] == corrected.isoformat()
    h.clock.current = deadline - timedelta(seconds=1)
    assert h.run() == 0 and stored_rollup_zone(h.store.connection) == "UTC"
    h.clock.current = deadline
    h.run()
    assert stored_rollup_zone(h.store.connection) == BKK


def test_the_operator_sees_how_far_the_move_is(older):
    h = older(12)
    engine = h.update()
    engine._session_id = days.SCOPE
    engine._schedule_rollup_maintenance = lambda *args, **kwargs: None
    assert _own_days_line(engine) == f"days: {BKK} (from Hermes' `timezone`); moving there with the next background pass"
    h.run()
    done = len([row for row in _texts(h) if row[0] == "day"])
    assert 0 < done < 12
    assert _own_days_line(engine).endswith(f"; moving there: {done} of 12 days ready, older ones when you ask for them")
    h.settle()
    assert _own_days_line(engine) == f"days: {BKK} (from Hermes' `timezone`)"
    h.clock.current = datetime.fromisoformat(_metadata(h.path)[MOVE]) + timedelta(hours=1)
    again = (h.clock.current + timedelta(hours=23)).strftime("%Y-%m-%d %H:%M UTC")
    h.config.local_days = False
    h.run()
    text = _rollups_status_text(engine)
    assert f"they come back after {again}. Restart every Hermes process" in text and "next maintenance pass" not in text


def test_a_new_store_gets_no_note_of_a_move(host, opened, tmp_path):  # noqa: F811
    host.process(hermes=BKK)
    engine = opened()
    host.process(hermes=TYO)
    opened(engine._dag.db_path)
    assert MOVE not in _metadata(engine._dag.db_path) and _metadata(engine._dag.db_path)[NOTE] == TYO
    assert RollupCalendar(TYO, True) == engine.tool_calendar()
