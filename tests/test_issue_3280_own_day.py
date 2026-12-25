"""#3280: a new store counts in the days Hermes tells the agent; a store that exists already stays as it is.

``host_zone`` is the real one here (conftest.py pins it elsewhere). Hermes is a stand-in ``hermes_time``; "another
process" is another set of opened stores, which is all a process remembers about them.
"""

import json
import logging
import os
import re
import sqlite3
import sys
import threading
import time
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from hermes_lcm import command, command_router, escalation, mcp_reader, rollup_builder, rollup_periods, rollup_store, tools
from hermes_lcm.command import _rollups_rebuild_text, _rollups_status_text
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryNode
from hermes_lcm.engine import LCMEngine
from hermes_lcm.inspect_tools import _temporal_rollups_status
from hermes_lcm.rollup_periods import (
    UTC_CALENDAR, RollupCalendar, store_calendar, stored_day_zone, stored_rollup_zone, unopened_calendar,
)
from hermes_lcm.rollup_store import RollupStore
from hermes_lcm.store import MessageStore
from tests import test_issue_3280_local_days as days
from tests import test_issue_3666_first_level_new_stores as slow

HOST_ZONE = rollup_periods.host_zone  # conftest.py replaces it before each test, not before this import.
BKK, NYC, TYO, LA = "Asia/Bangkok", "America/New_York", "Asia/Tokyo", "America/Los_Angeles"
HERMES, MINE = "Hermes' `timezone`", "this machine"
NOTE = "local_day_zone"


class Host:
    """What the machine and Hermes say; ``process()`` starts a process that has opened no store yet."""

    def __init__(self, patch):
        self.patch = patch
        self.hermes = self.machine = None
        patch.setattr(rollup_periods, "host_zone", HOST_ZONE)
        patch.setattr(rollup_periods, "_machine_zone", lambda: self.machine or "")
        patch.setitem(sys.modules, "hermes_time", SimpleNamespace(get_timezone=self.timezone))
        self.asked = 0
        self.process()

    def timezone(self):
        self.asked += 1
        return ZoneInfo(self.hermes) if self.hermes else None

    def process(self, *, hermes=None, machine=None):
        self.hermes, self.machine = hermes, machine
        self.patch.setattr(rollup_periods, "_opened_stores", {})


@pytest.fixture
def host(monkeypatch):
    return Host(monkeypatch)


@pytest.fixture
def opened(tmp_path):
    engines = []

    def make(path=None, *, use=True, **settings):
        path = path or tmp_path / "home" / "lcm.db"
        path.parent.mkdir(exist_ok=True)
        engine = LCMEngine(config=LCMConfig(database_path=str(path), embeddings_enabled=False, **settings),
                           hermes_home=str(path.parent))
        engines.append(engine)
        if use:
            engine._ensure_storage()
        return engine

    yield make
    for engine in engines:
        engine.shutdown()


def _metadata(path):
    with closing(sqlite3.connect(path)) as conn:
        return dict(conn.execute("SELECT key, value FROM metadata"))


def _say(engine, text="Notebook entry.", stamp=None):
    with engine._dag.connection as conn:
        conn.execute("INSERT INTO messages(session_id, role, content, timestamp) VALUES ('s', 'user', ?, ?)",
                     (text, time.time() if stamp is None else stamp))


# -- rule 1: where the zone comes from -------------------------------------------------------------------------------

@pytest.mark.parametrize(("given", "hermes", "machine", "expected"), [
    (TYO, BKK, NYC, (TYO, "LCM_SUMMARY_TIME_ZONE")),
    ("UTC", BKK, NYC, ("UTC", "LCM_SUMMARY_TIME_ZONE")),
    (" ", BKK, NYC, (BKK, HERMES)),
    (" UTC ", BKK, NYC, ("UTC", "LCM_SUMMARY_TIME_ZONE")),
    (None, BKK, NYC, (BKK, HERMES)),
    ("Mars/Base", BKK, NYC, (BKK, HERMES)),
    (None, "Etc/UTC", NYC, ("UTC", HERMES)),
    (None, None, NYC, (NYC, MINE)),
    (None, None, "Etc/UTC", ("UTC", MINE)),
    ("Mars/Base", None, "", ("UTC", MINE)),
])
def test_the_first_source_that_has_a_name_wins(host, monkeypatch, given, hermes, machine, expected):
    host.process(hermes=hermes, machine=machine)
    if given:
        monkeypatch.setenv("LCM_SUMMARY_TIME_ZONE", given)
    assert HOST_ZONE(LCMConfig.from_env()) == expected


@pytest.mark.parametrize("name", ["UTC", "utc", "Etc/UTC", "UCT", "Etc/UCT", "Zulu", "Universal", "GMT", "Etc/GMT", "GMT0", "Etc/Greenwich"])
def test_every_name_of_utc_is_utc(host, name):
    host.machine = name
    assert HOST_ZONE(LCMConfig())[0] == "UTC"


@pytest.mark.parametrize("name", ["Etc/GMT-7", "Europe/London", "Africa/Abidjan"])
def test_a_zone_that_is_not_a_name_of_utc_keeps_its_name(host, name):
    host.machine = name
    assert HOST_ZONE(LCMConfig())[0] == name


@pytest.mark.parametrize("module", [None, SimpleNamespace(), SimpleNamespace(get_timezone=lambda: 1 / 0)],
                         ids=["no module", "no function", "an error"])
def test_without_hermes_the_machine_decides(host, monkeypatch, module):
    host.machine = NYC
    monkeypatch.setitem(sys.modules, "hermes_time", module)
    assert HOST_ZONE(LCMConfig()) == (NYC, MINE)


@pytest.mark.skipif(not hasattr(time, "tzset"), reason="the process clock follows TZ only with tzset")
@pytest.mark.parametrize(("tz", "link", "expected"), [
    (NYC, "/usr/share/zoneinfo/Asia/Bangkok", NYC),                        # TZ is a name
    (":" + NYC, None, NYC),                                                # the same, as POSIX allows it
    ("<+07>-7", "/var/db/timezone/zoneinfo/Asia/Bangkok", BKK),            # TZ is none; the link fits the clock
    ("<+07>-7", "../usr/share/zoneinfo/Asia/Tokyo", ""),                   # the link does not fit the clock
    ("<+07>-7", "/etc/some-file", ""), ("<+07>-7", None, ""),              # no name, no link
])
def test_the_machines_zone_fits_the_clock_of_the_process(monkeypatch, tz, link, expected):
    def readlink(path):
        assert path == "/etc/localtime"
        if link is None:
            raise OSError("not a link")
        return link

    monkeypatch.setattr(rollup_periods.os, "readlink", readlink)
    with monkeypatch.context() as patch:
        patch.setenv("TZ", tz)
        time.tzset()
        found = rollup_periods._machine_zone()
    time.tzset()
    assert found == expected


# -- rules 1, 2 and 4: which store gets the note, and who may change it ----------------------------------------------

def test_an_empty_store_notes_its_zone_with_its_tables(host, opened, tmp_path):
    host.process(machine=BKK)
    path = tmp_path / "home" / "lcm.db"
    opened(path)
    noted = _metadata(path)
    assert noted[NOTE] == noted["rollup_time_zone"] == BKK and noted["rollup_first_level_store"] == "1"
    host.process(machine="")
    opened(path.with_name("utc.db"))
    noted = _metadata(path.with_name("utc.db"))
    assert noted[NOTE] == "UTC" and "rollup_time_zone" not in noted


def test_a_new_store_says_its_zone_before_the_first_pass(host, opened, tmp_path, caplog):
    host.process(hermes=BKK)
    engine = opened()
    engine._schedule_rollup_maintenance = lambda *args, **kwargs: None
    engine.on_session_start("s", conversation_id="c", platform="cli", hermes_home=str(tmp_path / "home"))
    text = _rollups_status_text(engine).splitlines()
    assert text[4:6] == [f"time_zone: {BKK}", f"days: {BKK} (from Hermes' `timezone`)"]
    status = json.loads(engine.handle_tool_call("lcm_inspect", {}))["temporal_rollups"]
    assert status["time_zone"] == BKK and "time_zone_configured" not in status
    today = json.loads(engine.handle_tool_call("lcm_recent", {"period": "today"}))
    assert today["time_zone"] == BKK and today["fallback_reason"] == "rollups_unavailable"
    _say(engine)
    with caplog.at_level(logging.INFO, logger=rollup_store.logger.name):
        rollup_builder.run_rollup_maintenance(engine._dag, engine._config, "s")
    assert not caplog.records


def test_the_zone_is_noted_before_the_tables(host, tmp_path, monkeypatch):
    host.process(machine=BKK)
    path = tmp_path / "lcm.db"
    MessageStore(path).close()

    def crash(conn):
        raise RuntimeError("crash")

    with monkeypatch.context() as patch:
        patch.setattr(rollup_store, "ensure_temporal_rollup_tables", crash)
        with pytest.raises(RuntimeError, match="crash"):
            RollupStore(path, opening_config=LCMConfig())
    assert _metadata(path)[NOTE] == _metadata(path)["rollup_time_zone"] == BKK
    host.process(machine=TYO)
    RollupStore(path, opening_config=LCMConfig()).close()
    assert _metadata(path)[NOTE] == BKK


@pytest.mark.parametrize("why", ["messages", "tables", "switch on", "switch off", "rollups off"])
def test_every_other_store_gets_no_zone(host, opened, tmp_path, why):
    host.process(hermes=BKK, machine=BKK)
    path, settings = tmp_path / "home" / "lcm.db", {}
    if why == "messages":  # An older release with rollups off leaves messages and no rollup tables.
        _say(opened(path, temporal_rollups_enabled=False))
    elif why == "tables":
        path.parent.mkdir()
        RollupStore(path).close()
    elif why == "rollups off":
        settings = {"temporal_rollups_enabled": False}
    else:
        settings = {"local_days": why == "switch on", "summary_time_zone": TYO}
    host.process(hermes=BKK, machine=BKK)
    engine = opened(path, **settings)
    assert NOTE not in _metadata(path)
    assert engine.tool_calendar() == (RollupCalendar(TYO, True) if why == "switch on" else UTC_CALENDAR)
    # Later starts do not make it a new store either.
    host.process(hermes=BKK, machine=BKK)
    opened(path)
    if why in ("messages", "tables"):
        assert NOTE not in _metadata(path)


@pytest.mark.parametrize(("then", "expected"), [
    ({"hermes": TYO}, TYO), ({"hermes": "Etc/UTC"}, "UTC"), ({"machine": TYO}, BKK), ({}, BKK),
])
def test_only_a_zone_somebody_set_changes_the_note_at_a_start(host, opened, tmp_path, then, expected):
    path = tmp_path / "home" / "lcm.db"
    host.process(machine=BKK)
    opened(path)
    host.process(**then)
    opened(path)
    assert _metadata(path)[NOTE] == expected


def test_the_zone_set_in_lcm_x_changes_the_note_at_a_start(host, opened, tmp_path, monkeypatch):
    path = tmp_path / "home" / "lcm.db"
    host.process(hermes=BKK)
    opened(path)
    host.process(hermes=BKK)
    monkeypatch.setenv("LCM_SUMMARY_TIME_ZONE", "UTC")
    opened(path)
    assert _metadata(path)[NOTE] == "UTC"


def test_a_process_moves_a_store_once(host, opened, tmp_path):
    path = tmp_path / "home" / "lcm.db"
    host.process(hermes=BKK)
    opened(path)
    gateway = rollup_periods._opened_stores
    host.process(hermes=TYO)
    opened(path)
    assert _metadata(path)[NOTE] == TYO
    # The gateway still has the old setting. Another of its agents opens the store and reads the note.
    host.process(hermes=BKK)
    host.patch.setattr(rollup_periods, "_opened_stores", gateway)
    engine = opened(path)
    assert _metadata(path)[NOTE] == TYO and engine.tool_calendar() == RollupCalendar(TYO, True)


def test_an_engine_in_memory_opens_and_counts_in_utc(host):
    host.process(hermes=BKK)
    engine = LCMEngine(config=LCMConfig(database_path=":memory:", embeddings_enabled=False))
    try:
        assert _described(engine) == {"UTC"}
        engine._ensure_storage()
        assert engine.tool_calendar() == UTC_CALENDAR
    finally:
        engine.shutdown()


def test_a_store_that_exists_already_never_asks_hermes(host, opened, tmp_path):
    path = tmp_path / "home" / "lcm.db"
    path.parent.mkdir()
    RollupStore(path).close()
    host.process(hermes=BKK, machine=BKK)
    engine = opened(path, use=False)
    before = json.dumps(engine.get_tool_schemas())
    engine._ensure_storage()
    assert json.dumps(engine.get_tool_schemas()) == before == json.dumps(
        opened(tmp_path / "off" / "lcm.db", local_days=False).get_tool_schemas())
    assert host.asked == 0 and NOTE not in _metadata(path)


# -- rule 3: every reader takes the zone from the store --------------------------------------------------------------

@pytest.mark.parametrize("zone", [BKK, NYC])
def test_every_surface_counts_in_the_stores_days(host, opened, tmp_path, zone):
    host.process(hermes=zone)
    engine = opened()
    engine._schedule_rollup_maintenance = lambda *args, **kwargs: None  # A pass under way refuses the rebuild below.
    engine.on_session_start("s", conversation_id="c", platform="cli", hermes_home=str(tmp_path / "home"))
    midnight = datetime(2026, 6, 1, tzinfo=ZoneInfo(zone))
    for text, stamp in (("kiln before", midnight - timedelta(minutes=1)), ("kiln after", midnight)):
        _say(engine, text, stamp.timestamp())
    calendar = RollupCalendar(zone, True)
    # Hermes says something else by now: nobody asks it again.
    host.hermes = TYO

    recent = json.loads(engine.handle_tool_call("lcm_recent", {"period": "date:2026-06-01"}))
    assert recent["time_zone"] == zone and "time_zone_note" not in recent
    assert datetime.fromisoformat(recent["window"]["start"]) == midnight
    today = json.loads(engine.handle_tool_call("lcm_recent", {"period": "today"}))
    assert datetime.fromisoformat(today["window"]["start"]) == calendar.bounds("day", calendar.day(time.time()))[0]

    for tool, hits in (("lcm_grep", "results"), ("lcm_recall", "hits")):
        found = json.loads(engine.handle_tool_call(
            tool, {"query": "kiln", "time_from": "2026-06-01", "time_to": "2026-06-01"}))
        assert found["time_zone"] == zone and ["after" in json.dumps(hit) for hit in found[hits]] == [True], found
        described = next(schema for schema in engine.get_tool_schemas() if schema["name"] == tool)
        assert f"that day in {zone}." in json.dumps(described)
    status = _temporal_rollups_status(engine)
    assert status.get("time_zone_configured", status["time_zone"]) == zone  # with or without a pass so far
    assert f"a bounded {zone} target set" in command_router.route("help", [], engine, vars(command))
    assert f"time_zone: {zone}" in _rollups_rebuild_text(["day"], engine)
    assert stored_rollup_zone(engine._dag.connection) == zone


@pytest.mark.parametrize("unit", ["hits", "session"])
@pytest.mark.parametrize("zone", [BKK, NYC])
def test_a_search_for_the_stored_day_of_a_hit_finds_the_hit(host, opened, zone, unit):
    """The last minute of a day and the first of the next: one of the two has another date in UTC."""
    host.process(hermes=zone)
    engine = opened(recall_delivery_unit=unit)
    midnight = datetime(2026, 6, 1, tzinfo=ZoneInfo(zone))
    for text, stamp in (("kiln before", midnight - timedelta(minutes=1)), ("kiln after", midnight)):
        _say(engine, text, stamp.timestamp())
    for day, word in (("2026-05-31", "before"), ("2026-06-01", "after")):
        found = json.loads(engine.handle_tool_call("lcm_recall", {"query": "kiln", "time_from": day, "time_to": day}))
        assert [(hit["stored"], word in json.dumps(hit)) for hit in found["hits"]] == [(day, True)], found
    described = next(schema for schema in engine.get_tool_schemas() if schema["name"] == "lcm_recall")
    assert f"has stored: the day this message was stored, in {zone} days;" in described["description"]


def test_a_published_summary_and_a_pass_move_the_rollups_to_the_stores_zone(host, opened, monkeypatch):
    host.process(hermes=BKK)
    engine = opened()
    calendars = []
    monkeypatch.setattr("hermes_lcm.engine.mark_stale_for_published_summary",
                        lambda *args, **kwargs: calendars.append(kwargs["calendar"]))
    monkeypatch.setattr(engine, "_schedule_rollup_maintenance", lambda *args, **kwargs: None)
    engine._invalidate_rollups_for_published_node(
        SimpleNamespace(depth=1, session_id="s", latest_at=1.0, created_at=1.0, earliest_at=1.0))
    assert calendars == [RollupCalendar(BKK, True)] and calendars[0].noted == BKK
    rollup_builder.run_rollup_maintenance(engine._dag, engine._config, "s")
    assert stored_rollup_zone(engine._dag.connection) == BKK


def test_the_mcp_reader_counts_in_the_days_of_the_store_it_serves(host, opened, tmp_path):
    path = tmp_path / "home" / "lcm.db"
    host.process(hermes=BKK)
    _say(opened(path), "kiln", datetime(2026, 5, 31, 18, tzinfo=timezone.utc).timestamp())
    host.process(hermes=TYO)  # read by nobody: the reader is no opening of the store
    reader = mcp_reader.StoreReader(path, path.parent, config=LCMConfig(embeddings_enabled=False))
    listed = mcp_reader.handle(reader, {"id": 1, "method": "tools/list"})["result"]["tools"]
    assert f"that day in {BKK}." in json.dumps(listed) and TYO not in json.dumps(listed)
    text, error = reader.call("lcm_grep", {"query": "kiln", "time_from": "2026-06-01", "time_to": "2026-06-01"})
    assert not error and json.loads(text)["time_zone"] == BKK and len(json.loads(text)["results"]) == 1
    text, error = reader.call("lcm_recall", {"query": "kiln"})
    assert not error and [hit["stored"] for hit in json.loads(text)["hits"]] == ["2026-06-01"]
    assert _metadata(path)[NOTE] == BKK


@pytest.mark.parametrize("switch", [False, True])
def test_the_switch_wins_over_the_stores_zone_and_leaves_the_note(host, opened, tmp_path, switch):
    path = tmp_path / "home" / "lcm.db"
    host.process(hermes=BKK)
    opened(path)
    host.process(hermes=TYO)
    engine = opened(path, local_days=switch, summary_time_zone=NYC)
    assert engine.tool_calendar() == (RollupCalendar(NYC, True) if switch else UTC_CALENDAR)
    assert store_calendar(engine._dag.connection, engine._config).noted == ""
    assert _metadata(path)[NOTE] == BKK
    assert "days:" not in _rollups_status_text(engine) and "Days are UTC" not in _rollups_status_text(engine)


@pytest.mark.parametrize("tool", ["lcm_recent", "lcm_grep", "lcm_recall"])
@pytest.mark.parametrize("read_before", [False, True])
def test_no_tool_waits_for_a_busy_connection_to_learn_the_zone(host, opened, tmp_path, tool, read_before):
    host.process(hermes=BKK)
    engine = opened()
    engine.on_session_start("s", conversation_id="c", platform="cli", hermes_home=str(tmp_path / "home"))
    if read_before:
        assert engine.tool_calendar().name == BKK
    connection, busy = engine._dag.connection, threading.Event()
    connection.create_function("nap", 1, lambda seconds: (busy.set(), time.sleep(seconds)) and 0)

    def long_query():
        with engine._dag._db_lock:
            connection.execute("SELECT nap(2)").fetchone()

    other = threading.Thread(target=long_query)
    other.start()
    assert busy.wait(5)
    started = time.monotonic()
    calendar = rollup_periods.engine_calendar(engine)
    assert time.monotonic() - started < 0.2 and calendar.name == BKK
    if tool == "lcm_recent":
        answer = json.loads(engine.handle_tool_call(tool, {"period": "date:2026-06-01"}))
        assert "contention" in answer["incomplete_reasons"]
        assert answer["time_zone"] == BKK and time.monotonic() - started < 1.5 and other.is_alive()
    else:
        assert tools._parse_search_time_bounds({"time_from": "2026-06-01"}, engine)[2:] == (BKK, None)
        assert time.monotonic() - started < 0.5
    other.join()


@pytest.mark.parametrize("closed", [False, True])
def test_a_reading_that_fails_leaves_the_days_as_they_were(host, opened, closed):
    host.process(hermes=BKK)
    engine = opened()

    def fail(connection):
        raise sqlite3.OperationalError("disk I/O error")

    if closed:
        assert rollup_periods.engine_calendar(engine).noted == BKK
        host.process(hermes=BKK)  # Only the engine's own last reading is left.
        engine._dag.close()
    else:
        host.patch.setattr(rollup_periods, "stored_day_zone", fail)
    assert rollup_periods.engine_calendar(engine).noted == BKK
    assert command._own_days_line(engine) == f"days: {BKK} (from Hermes' `timezone`)"
    for tool in () if closed else ("lcm_recent", "lcm_grep", "lcm_recall"):
        answer = json.loads(engine.handle_tool_call(tool, {"period": "today", "query": "kiln", "time_from": "2026-06-01"}))
        assert answer["time_zone"] == BKK


def test_a_change_of_profile_forgets_the_zone_of_the_store_before(host, opened):
    host.process(hermes=BKK)
    engine = opened()
    assert rollup_periods.engine_calendar(engine).noted == BKK
    engine._reset_profile_runtime_state()
    host.process(hermes=BKK)
    engine._dag.close()  # The next store can't be read yet: then no zone counts, not the one before.
    assert not rollup_periods.engine_calendar(engine).noted


# -- tool descriptions, which Hermes asks for before the store is open ------------------------------------------------

def _described(engine):
    text = json.dumps(engine.get_tool_schemas())
    assert not engine._storage_ready
    return set(re.findall(r"that day in ([\w/]+)\.", text)) or {"UTC"}


def test_the_descriptions_know_the_zone_before_the_store_is_open(host, opened, tmp_path):
    path = tmp_path / "home" / "lcm.db"
    host.process(machine=BKK)
    fresh = opened(path, use=False)
    assert _described(fresh) == {BKK} and not path.exists()
    fresh._ensure_storage()
    # While the store is in use, and after everybody has closed it.
    assert _described(opened(path, use=False)) == {BKK}
    fresh.shutdown()
    before = sorted(os.listdir(path.parent))
    host.process(machine=TYO)
    assert _described(opened(path, use=False)) == {BKK}
    assert sorted(os.listdir(path.parent)) == before
    # A zone set since then: the opening that follows the descriptions will note it.
    host.process(hermes=TYO)
    late = opened(path, use=False)
    assert _described(late) == {TYO} and _metadata(path)[NOTE] == BKK
    late._ensure_storage()
    assert _metadata(path)[NOTE] == TYO
    with host.patch.context() as patch:
        patch.setattr(rollup_periods.sqlite3, "connect", None)  # An open store is asked itself, not from outside.
        assert late.tool_calendar() == RollupCalendar(TYO, True)


@pytest.mark.parametrize("then", ["empty", "a message", "rollups on"])
def test_an_empty_store_is_described_as_it_will_count_once_it_is_open(host, opened, tmp_path, then):
    """Made with rollups off and never used. It counts as new when it is opened with rollups on, so its text says so."""
    path = tmp_path / "home" / "lcm.db"
    maker = opened(path, temporal_rollups_enabled=False)
    if then == "a message":
        _say(maker)
    maker.shutdown()
    if then == "rollups on":
        RollupStore(path).close()
    host.process(hermes=BKK)
    engine = opened(path, use=False)
    before = engine.tool_calendar()
    engine._ensure_storage()
    assert before == engine.tool_calendar() and before.noted == (BKK if then == "empty" else "")


def test_a_look_that_fails_gives_the_old_text(host, opened, tmp_path):
    path = tmp_path / "home" / "lcm.db"
    path.parent.mkdir()
    path.write_bytes(b"not a database" * 100)
    host.process(hermes=BKK)
    assert _described(opened(path, use=False)) == {"UTC"}


def test_without_rollups_a_new_store_is_described_in_utc(host, opened):
    host.process(hermes=BKK)
    assert _described(opened(use=False, temporal_rollups_enabled=False)) == {"UTC"}


# -- two processes, unknown zones, UTC: on generated rollups ----------------------------------------------------------

class OwnHarness(days.Harness):
    """The harness of the #3280 proofs with the zone in the store, not in the settings."""

    def local(self, zone):
        assert self.config.local_days is None and self.config.summary_time_zone == "UTC"
        with self.dag.connection as conn:
            conn.execute("INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)", (NOTE, zone or "UTC"))


@pytest.fixture
def own(host, opened, tmp_path, monkeypatch):
    made = []

    def make(zone, name="own"):
        path = tmp_path / name / "lcm.db"
        host.process(hermes=zone)
        opened(path).shutdown()
        made.append(OwnHarness(path, monkeypatch))
        return made[-1]

    yield make
    for harness in made:
        harness.close()


def _rows(h):
    return [tuple(row) for row in h.store.connection.execute(
        "SELECT period_kind, period_start, scope, status, summary, source_fingerprint, token_count "
        "FROM lcm_rollups ORDER BY 1, 2, 3")]


def _requests(h):
    return [(text, {key: value for key, value in options.items() if isinstance(value, (str, int, float, type(None)))})
            for text, options in h.calls]


@pytest.mark.parametrize("proof", [
    (days.test_each_message_lands_in_one_built_day, LA), (days.test_each_message_lands_in_one_built_day, "Asia/Kolkata"),
    (days.test_skipped_date_is_an_empty_day,), (days.test_zone_changes_never_serve_another_zones_text,),
    (days.test_a_half_drained_span_finds_its_rows_in_the_new_zone,),
], ids=lambda proof: "-".join([proof[0].__name__[5:35], *proof[1:]]))
@pytest.mark.parametrize("first_level", [False, True], ids=["older", "first_level"])
def test_the_local_day_proofs_hold_with_the_zone_in_the_store(own, proof, first_level):
    proof[0](own("UTC"), *proof[1:], first_level)


@pytest.mark.parametrize("zone", [LA, BKK, "Asia/Kolkata", "Pacific/Apia"])
def test_the_stores_zone_gives_what_the_two_settings_give(own, host, zone):
    """Over both clock changes of Los Angeles: same requests, same rows, same answers."""
    seen = []
    for name in ("own", "settings"):
        h = own(zone if name == "own" else None, name)
        if name == "settings":
            h.config.local_days, h.config.summary_time_zone = True, zone
        for first in (date(2026, 3, 6), date(2026, 10, 30)):
            for n in range(28):
                h.leaf(days._ts(first, 0) + 3 * 3600 * n, f"Entry {n}.")
        h.clock.current = datetime(2026, 11, 20, tzinfo=timezone.utc)
        h.settle()
        periods = ("date:2026-03-08", "date:2026-11-01", "week:2026-W10", "month:2026-03", "yesterday", "7d")
        seen.append((_requests(h), _rows(h), [h.recent(period) for period in periods]))
        assert stored_rollup_zone(h.store.connection) == zone
    assert seen[0] == seen[1] and seen[0][0]


def test_a_store_noted_in_utc_works_like_one_without_a_note(own, host):
    seen = []
    for name in ("noted", "without"):
        h = own(None, name)
        assert _metadata(h.path)[NOTE] == "UTC"
        if name == "without":
            with h.dag.connection as conn:
                conn.execute("DELETE FROM metadata WHERE key=?", (NOTE,))
        days._content(h, [date(2026, 5, 25) + timedelta(days=n) for n in range(12)])
        h.settle()
        status = _temporal_rollups_status(h.engine())
        seen.append((_requests(h), _rows(h), [h.recent(period) for period in days.PERIODS], status, stored_rollup_zone(h.store.connection)))
    assert seen[0] == seen[1] and seen[0][0] and seen[0][-1] is None


def _start(host, opened, path, **zones):
    host.process(**zones)
    opened(path).shutdown()
    return rollup_periods._opened_stores


def test_two_processes_with_two_settings_cost_one_round(own, host, opened, caplog):
    h = own("UTC")
    gateway = rollup_periods._opened_stores
    content = [date(2026, 5, 25) + timedelta(days=n) for n in range(10)]
    days._content(h, content)
    h.settle()
    h.calls.clear()
    with caplog.at_level(logging.WARNING, logger=rollup_store.logger.name):
        terminal = _start(host, opened, h.path, hermes=BKK)
        for turn in range(4):
            for process, zone in ((gateway, "UTC"), (terminal, BKK)):
                host.hermes = zone
                host.patch.setattr(rollup_periods, "_opened_stores", process)
                opened(h.path).shutdown()
                h.settle()
                assert (stored_day_zone(h.dag.connection), stored_rollup_zone(h.dag.connection)) == (BKK, BKK)
    moves = [record.getMessage() for record in caplog.records if "move from time zone" in record.getMessage()]
    assert len(moves) == 1, moves
    calendar = RollupCalendar(BKK, True)
    stamps = [days._ts(day, hour) for day in content for hour in (2, 18)]
    periods = days._closed(days._expected_periods(stamps, calendar), calendar)
    assert periods <= days._ready(h) and len(h.calls) <= len(periods) + 2
    assert set(h.served(days.PERIODS)) == {BKK}


@pytest.mark.parametrize("moved", [False, True], ids=["noted", "moved"])
def test_a_pass_under_way_never_moves_the_store_back(own, host, opened, moved):
    """The gateway's pass has read its zone and waits for the model while another process gives the store a new one."""
    h = own("UTC")
    days._content(h, [date(2026, 6, 1) + timedelta(days=n) for n in range(5)])
    model = h.model

    def meanwhile(text, **kwargs):
        rollup_builder.summarize_with_escalation = model
        _start(host, opened, h.path, hermes=BKK)
        if moved:
            other = RollupStore(h.path, store_calendar(h.dag.connection, h.config))
            other.reconcile_calendar()
            other.close()
        return model(text, **kwargs)

    h.patch.setattr(rollup_builder, "summarize_with_escalation", meanwhile)
    assert h.run() == 1 and len(h.calls) == 1  # The next build of this pass sees the note and stops.
    assert stored_day_zone(h.dag.connection) == BKK
    assert stored_rollup_zone(h.dag.connection) == (BKK if moved else None)
    h.settle()
    assert set(h.served(days.PERIODS)) == {BKK}


def test_a_zone_that_changes_between_the_check_and_the_move_wins(own, host):
    h = own(BKK)
    h.local(NYC)
    store = RollupStore(h.path, store_calendar(h.dag.connection, h.config))
    begin = store._write_transaction

    def slow_start():
        h.local(TYO)
        return begin()

    store._write_transaction = slow_start
    store.reconcile_calendar()
    assert store.zone_lost and stored_rollup_zone(h.dag.connection) == BKK
    store.close()


@pytest.mark.parametrize("built", [None, "Mars/Base", "UTC"])
def test_a_zone_this_machine_does_not_know_is_answered_in_utc_and_moves_nothing(own, built):
    h = own(BKK)
    days._content(h, [date(2026, 5, 25) + timedelta(days=n) for n in range(10)])
    if built:
        h.settle()
        with h.dag.connection as conn:
            conn.execute("UPDATE metadata SET value=? WHERE key='rollup_time_zone'", (built,))
    h.local("Mars/Base")
    h.leaf(days._ts(date(2026, 6, 2), 5), "Late entry.")
    before, calls = (_rows(h), _metadata(h.path)), len(h.calls)
    waiting = h.store.has_pending_invalidations()

    answer = h.recent("date:2026-06-02")
    assert answer["time_zone"] == "UTC" and "does not know Mars/Base" in answer["time_zone_note"]
    assert answer["window"]["start"] == "2026-06-02T00:00:00Z" and "Notebook entry 2026-06-02" in json.dumps(answer)
    assert not h.served(days.PERIODS)
    assert h.run() == 0
    rollup_builder.mark_stale_for_published_summary(h.dag, days.SCOPE, None, None,
                                                    calendar=store_calendar(h.dag.connection, h.config))
    assert "ready" not in _rollups_rebuild_text(["day", "2026-06-02"], h.engine())
    assert (_rows(h), _metadata(h.path)) == before and len(h.calls) == calls
    assert waiting and h.store.has_pending_invalidations()
    text = _rollups_status_text(h.engine())
    assert "does not know Mars/Base" in text and "rebuilds them" not in text


def test_an_older_release_and_back_again_costs_one_round_each_way(own):
    h = own(BKK)
    days._content(h, [date(2026, 5, 25) + timedelta(days=n) for n in range(10)])
    h.settle()
    rows = _rows(h)
    # An older release: no note it knows, local days off.
    h.config.local_days = False
    h.settle()
    assert stored_rollup_zone(h.dag.connection) == "UTC" and set(h.served(days.PERIODS)) == {"UTC"}
    assert stored_day_zone(h.dag.connection) == BKK
    h.config.local_days = None
    h.calls.clear()
    h.settle()
    assert stored_rollup_zone(h.dag.connection) == BKK
    ready = [row[:3] for row in rows if row[3] == "ready"]
    assert [row[:3] for row in _rows(h) if row[3] == "ready"] == ready and len(h.calls) <= len(ready)


@pytest.mark.parametrize("binds", [False, True], ids=["compactions", "and a session start each day"])
def test_weeks_that_always_fail_cost_no_more_in_a_store_with_its_own_zone(host, tmp_path, monkeypatch, binds):
    """28 days, one compaction a day (#3666): every day is ready, and the model gets as many requests as in UTC days."""
    asked, first = {}, slow.MONDAY
    for zone in ("UTC", BKK):
        host.process(hermes=zone)
        (tmp_path / zone[:3]).mkdir()
        with monkeypatch.context() as patch:
            world, kinds = slow._World(tmp_path / zone[:3] / "lcm.db", patch), []
            RollupStore(world.path, opening_config=world.config).close()
            model, limit = escalation._invoke_summary_llm, rollup_builder._call_seconds

            def weeks_fail(prompt, *args, **kwargs):
                asked.setdefault(zone, []).append(kinds[-1])
                if kinds[-1] != "day":
                    raise RuntimeError("502 bad gateway")
                return model(prompt, *args, **kwargs)

            patch.setattr(escalation, "_invoke_summary_llm", weeks_fail)
            patch.setattr(rollup_builder, "_call_seconds", lambda kind, *args: (kinds.append(kind), limit(kind, *args))[1])
            breaker, guard = escalation.SummaryCircuitBreaker(), escalation.SummarySpendGuard()
            world.now = datetime(first.year, first.month, first.day, tzinfo=ZoneInfo(zone)).astimezone(timezone.utc)
            for n in range(28):
                day = first + timedelta(days=n)
                midnight = datetime(day.year, day.month, day.day, tzinfo=ZoneInfo(zone))
                for hour in (1, 12, 23):  # In Bangkok 01:00 is still the UTC day before.
                    stamp = (midnight + timedelta(hours=hour)).timestamp()
                    with world.dag.connection as conn:
                        row = conn.execute("INSERT INTO messages(session_id, role, content, timestamp) VALUES (?, 'user', ?, ?)",
                                           (slow.SCOPE, "A dated fact. " * 40, stamp)).lastrowid
                    world.dag.add_node(SummaryNode(
                        session_id=slow.SCOPE, summary="A dated fact. " * 40, source_ids=[row], source_type="messages", depth=0,
                        token_count=120, source_token_count=240, created_at=stamp, earliest_at=stamp, latest_at=stamp))
                world.advance(((midnight + timedelta(hours=26)) - world.now).total_seconds())
                if binds:
                    slow._chain(world, after_compaction=False, guard=guard, breaker=breaker)
                slow._chain(world, guard=guard, breaker=breaker)
            assert [world.row("day", first + timedelta(days=n))["status"] for n in range(28)] == ["ready"] * 28
            assert "ready" not in {world.row("week", first + timedelta(days=7 * n))["status"] for n in range(4)}
            assert stored_rollup_zone(world.dag.connection) == (None if zone == "UTC" else zone)
            world.dag.close()
            world.messages.close()
    counts = {zone: {kind: kinds.count(kind) for kind in ("day", "week", "month")} for zone, kinds in asked.items()}
    print(counts)
    assert len(asked[BKK]) <= len(asked["UTC"]), counts


# -- rule 7: what /lcm rollups says ------------------------------------------------------------------------------------

@pytest.mark.parametrize(("made", "now", "line"), [
    ({"hermes": BKK}, {"hermes": BKK}, f"days: {BKK} (from Hermes' `timezone`)"),
    ({"machine": BKK}, {"machine": BKK}, f"days: {BKK} (from this machine)"),
    ({"machine": BKK}, {"machine": TYO}, f"days: {BKK} (from an earlier start of Hermes)"),
    ({"hermes": "UTC"}, {"hermes": "UTC"}, "days: UTC (from Hermes' `timezone`)"),
    ({"machine": ""}, {"machine": ""}, "note: Days are UTC days. To use your own: set `timezone` in Hermes' config.yaml "
     "(for example Asia/Bangkok) and restart Hermes"),
    (None, {"hermes": BKK}, "note: Days are UTC days. To use your own: set LCM_LOCAL_DAYS=true and LCM_SUMMARY_TIME_ZONE "
     "(for example Asia/Bangkok) in the profile's .env and restart Hermes"),
])
def test_the_operator_sees_the_zone_and_its_source(host, opened, tmp_path, made, now, line):
    path = tmp_path / "home" / "lcm.db"
    if made is None:
        path.parent.mkdir()
        RollupStore(path).close()
    else:
        host.process(**made)
        opened(path)
    host.process(**now)
    engine = opened(path)
    engine._session_id = "s"
    lines = _rollups_status_text(engine).splitlines()
    assert [text for text in lines if text.startswith("days: ") or "Days are UTC" in text] == [line]
    inspected = json.dumps(_temporal_rollups_status(engine))
    assert "Days are UTC" not in inspected and '"days"' not in inspected


@pytest.mark.parametrize("there", ["no file", "an empty file"])
def test_the_tools_name_the_days_that_a_store_will_have(host, opened, tmp_path, there):
    path = tmp_path / "home" / "lcm.db"
    if there == "an empty file":
        path.parent.mkdir()
        path.touch()
    host.process(hermes=BKK)
    look = unopened_calendar(path, LCMConfig())
    assert look == RollupCalendar(BKK, True) == opened(path).tool_calendar()


def test_the_look_from_outside_is_what_the_open_store_says(host, opened, tmp_path):
    path = tmp_path / "home" / "lcm.db"
    host.process(hermes=BKK)
    engine = opened(path)
    look = unopened_calendar(path, LCMConfig(), opens=False)
    assert look == engine.tool_calendar() == RollupCalendar(BKK, True) and look.noted == BKK
