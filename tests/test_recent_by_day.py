"""Synthetic reader acceptance cases for day composition (issue 3286)."""

import json
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from hermes_lcm import recent, tools
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryDAG, SummaryNode
from hermes_lcm.lifecycle_state import LifecycleStateStore
from hermes_lcm.rollup_periods import parse_recent_period
from hermes_lcm.rollup_store import RollupStore
from hermes_lcm.store import MessageStore


DAY = datetime(2026, 7, 15, tzinfo=timezone.utc)
NOW = DAY + timedelta(hours=18)
CURRENT = "current"
FINALIZED = "finalized"


@pytest.fixture
def timed_reader(tmp_path, monkeypatch):
    class FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return NOW.astimezone(tz) if tz else NOW.replace(tzinfo=None)

    monkeypatch.setattr(recent, "datetime", FrozenDateTime)
    monkeypatch.setattr(recent, "parse_recent_period", lambda period, **_: parse_recent_period(period, now=NOW))
    path = tmp_path / "recent.db"
    messages = MessageStore(path)
    dag = SummaryDAG(path)
    rollups = RollupStore(path)
    lifecycle = LifecycleStateStore(path)
    engine = SimpleNamespace(
        _dag=dag, _store=messages, _lifecycle=lifecycle,
        _config=LCMConfig(database_path=str(path), temporal_rollups_enabled=True, recent_other_chats=False),
        current_session_id=CURRENT, current_conversation_id="conversation",
    )
    with lifecycle.connection:
        lifecycle.connection.execute(
            "INSERT INTO lcm_lifecycle_state "
            "(conversation_id, current_session_id, last_finalized_session_id) VALUES (?, ?, ?)",
            (engine.current_conversation_id, CURRENT, FINALIZED),
        )
    try:
        yield engine, rollups
    finally:
        lifecycle.close()
        rollups.close()
        dag.close()
        messages.close()


@pytest.fixture
def reader(timed_reader, monkeypatch):
    # Composition tests need all day probes. Deadline tests can advance this clock.
    monkeypatch.setattr(recent, "monotonic", lambda: 0.0)
    return timed_reader


def _raw(engine, when, content="stored message", *, session=CURRENT):
    # The indexed timestamp records ingest time. Set both clocks for replay fixtures.
    with patch("hermes_lcm.store.time.time", return_value=when.timestamp()):
        return engine._store.append(
            session, {"role": "user", "content": content, "timestamp": when.timestamp()}
        )


def _node(engine, content, start, end=None, *, ids, session=CURRENT, merged=False):
    earliest = start.timestamp()
    latest = (end or start).timestamp()
    return engine._dag.add_node(SummaryNode(
        session_id=session, depth=2 if merged else 0, summary=content, token_count=4,
        source_token_count=8, source_ids=ids, source_type="nodes" if merged else "messages",
        created_at=latest, earliest_at=earliest, latest_at=latest,
    ))


def _leaf(engine, day, content="leaf summary", *, session=CURRENT, hour=12):
    when = day + timedelta(hours=hour)
    source = _raw(engine, when, session=session)
    return _node(engine, content, when, ids=[source], session=session), source


def _ready(store, day, *nodes):
    store.drain_invalidations()
    token = store.upsert_building("day", day.date().isoformat(), CURRENT)
    assert store.mark_ready(token, "ready rollup", 4, nodes, "fingerprint")


def _period(day):
    return f"date:{day.date()}"


def _read(engine, period, limit=10):
    payload = recent.lcm_recent({"period": period, "limit": limit}, engine=engine)
    assert len(payload) <= tools._LCM_RECENT_MAX_RESPONSE_CHARS
    return payload, json.loads(payload)


def _sections(result):
    # Carried main sections keep their original keys, including period_start.
    return {section["period"]: section for section in result["sections"] if "period" in section}


def _leads(result):
    sections = [*result["sections"], result] if "sections" in result else [result]
    return [lead for part in sections
            for lead in ([{"node_id": part["node_id"], "session_id": part["session_id"]}]
                         if "node_id" in part else part.get("leads", ()))]


def _legacy(engine, period, limit=10):
    window = recent.parse_recent_period(period)
    rollups, reason = recent._recent_ready_rollups(engine, window, CURRENT)
    response = {
        "period": period, "scope": "conversation",
        "window": {"start": recent._recent_iso(window.start), "end": recent._recent_iso(window.end)},
        "limit": limit, "char_limit": tools._LCM_RECENT_MAX_RESPONSE_CHARS,
        "mode": "rollup" if rollups else "leaf_summary_fallback",
        "provenance": {"fallback": not rollups}, "rollups_covered": len(rollups),
    }
    if rollups:
        return recent._bounded_recent_json(response, recent._recent_rollup_sections(rollups)[:limit])
    response["fallback_reason"] = reason
    sections, total = recent._recent_leaf_sections(engine, window, "conversation", limit)
    return recent._bounded_recent_fallback_json(response, sections, total)


@pytest.mark.parametrize("other", ["summary", "summary_and_raw", "raw", None])
def test_family_rollup_gate(reader, other):
    engine, store = reader
    day = DAY - timedelta(days=1)
    leaf, _ = _leaf(engine, day, "current summary")
    if other in {"summary", "summary_and_raw"}:
        _leaf(engine, day, "finalized summary", session=FINALIZED)
    if other in {"summary_and_raw", "raw"}:
        other_id = _raw(engine, day, session=FINALIZED)
    _ready(store, day, leaf)

    payload, result = _read(engine, _period(day))

    if other is None:
        assert result["mode"] == "rollup"
        assert payload == _legacy(engine, _period(day))
        return
    if other == "summary":
        # A complete legacy family fallback keeps its original bytes.
        assert result["mode"] == "leaf_summary_fallback"
        assert payload == _legacy(engine, _period(day))
        assert "finalized summary" in payload
        return
    section = _sections(result)[_period(day)]
    assert section["source"] == "summaries"
    assert section["rollup_miss"] == "family"
    if other == "summary_and_raw":
        assert "finalized summary" in payload
    assert section["uncovered"]["store_ids"] == [other_id]


def test_ready_day_discloses_uncovered_tail(reader):
    engine, store = reader
    day = DAY - timedelta(days=1)
    leaf, _ = _leaf(engine, day)
    _ready(store, day, leaf)
    tail = _raw(engine, day + timedelta(hours=20))
    _, result = _read(engine, _period(day))
    assert result["returned_sections"] == 1
    section = _sections(result)[_period(day)]
    assert section["source"] == "rollup"
    assert section["uncovered"]["count"] == 1
    assert section["uncovered"]["store_ids"] == [tail]


def test_sparse_week_rollup_keeps_uncovered_tail_and_empty_days(reader, monkeypatch):
    engine, store = reader
    monday = DAY - timedelta(days=DAY.weekday() + 7)
    active_day = monday + timedelta(days=2)
    leaf, _ = _leaf(engine, active_day)
    _ready(store, active_day, leaf)
    token = store.upsert_building("week", monday.date().isoformat(), CURRENT)
    assert store.mark_ready(token, "weekly rollup", 4, [leaf], "fingerprint")
    tail = _raw(engine, active_day + timedelta(hours=20))
    period = f"week:{monday:%G-W%V}"
    legacy = _legacy(engine, period)
    main_section = json.loads(legacy)["sections"][0]
    assert "weekly rollup" in main_section["content"]

    payload, result = _read(engine, period)

    assert payload != legacy
    assert result["sections"][1:] == [main_section]
    assert result["returned_sections"] == result["total_sections"] == 2
    section = result["sections"][0]
    assert section["period"] == _period(active_day)
    assert section["source"] == "rollup"
    assert section["leads"] == [{"node_id": leaf}]
    assert section["uncovered"]["store_ids"] == [tail]
    assert result["empty_ranges"] == [
        {"start": "2026-07-06", "end": "2026-07-07", "days": 2},
        {"start": "2026-07-09", "end": "2026-07-12", "days": 4},
    ]
    assert result["unknown_ranges"] == []

    def assert_the_week_alone_names_the_tail(**limit):
        _, alone = _read(engine, period, **limit)
        assert alone["sections"][0].pop("uncovered")["store_ids"] == [tail]
        for beside in ("omitted", "messages", "messages_left_out", "messages_shortened"):
            alone["sections"][0].pop(beside, None)
        assert alone == json.loads(_legacy(engine, period, **limit))

    assert_the_week_alone_names_the_tail(limit=1)
    monkeypatch.setattr(recent, "_recent_read_messages", lambda *_: None)
    payload, _ = _read(engine, period)
    monkeypatch.setattr(tools, "_LCM_RECENT_MAX_RESPONSE_CHARS", len(payload) - 100)
    assert_the_week_alone_names_the_tail()


def test_week_keeps_main_rollup_while_daily_rollup_rebuilds(reader):
    engine, store = reader
    monday = DAY - timedelta(days=DAY.weekday() + 7)
    wednesday = monday + timedelta(days=2)
    source = _raw(engine, monday + timedelta(days=7))
    node = _node(engine, "Monday decision", monday + timedelta(hours=12), ids=[source])
    wednesday_node, _ = _leaf(engine, wednesday)
    _ready(store, monday, node)
    _ready(store, wednesday, wednesday_node)
    token = store.upsert_building("week", monday.date().isoformat(), CURRENT)
    assert store.mark_ready(token, "Monday decision", 4, [node], "fingerprint")
    store.upsert_building("day", monday.date().isoformat(), CURRENT)
    tail = _raw(engine, wednesday + timedelta(hours=20))
    period = f"week:{monday:%G-W%V}"
    legacy = _legacy(engine, period)
    main_section = json.loads(legacy)["sections"][0]
    assert main_section["kind"] == "rollup"
    assert "Monday decision" in main_section["content"]

    payload, result = _read(engine, period)

    assert payload != legacy
    assert _sections(result)[_period(wednesday)]["uncovered"]["store_ids"] == [tail]
    assert result["empty_ranges"][0] == {"start": "2026-07-06", "end": "2026-07-07", "days": 2}
    assert main_section in result["sections"]


def test_week_keeps_main_rollup_with_unresolved_daily_source(reader):
    engine, store = reader
    monday = DAY - timedelta(days=DAY.weekday() + 7)
    node = _node(engine, "Monday summary", monday + timedelta(hours=12), ids=[99999])
    store.drain_invalidations()
    token = store.upsert_building("week", monday.date().isoformat(), CURRENT)
    assert store.mark_ready(token, "Monday decision", 4, [node], "fingerprint")
    period = f"week:{monday:%G-W%V}"
    legacy = _legacy(engine, period)
    main_section = json.loads(legacy)["sections"][0]
    assert main_section["kind"] == "rollup"

    payload, result = _read(engine, period)

    assert payload != legacy
    section = _sections(result)[_period(monday)]
    assert section["coverage_proof"] == "uncertain"
    assert section["leads"] == [{"node_id": node}]
    assert result["empty_ranges"] == [
        {"start": "2026-07-07", "end": "2026-07-12", "days": 6},
    ]
    assert main_section in result["sections"]


def test_rotation_keeps_old_message_covered(reader):
    engine, _ = reader
    leaf, _ = _leaf(engine, DAY, session=FINALIZED)
    assert engine._dag.reassign_session_nodes(FINALIZED, CURRENT) == 1
    payload, result = _read(engine, "today")
    assert payload == _legacy(engine, "today")
    assert _leads(result)[0]["node_id"] == leaf
    assert "uncovered" not in result["sections"][0]


def test_reset_discloses_uncovered_message_below_frontier(reader):
    engine, _ = reader
    leaf, source = _leaf(engine, DAY)
    with engine._lifecycle.connection:
        engine._lifecycle.connection.execute(
            "UPDATE lcm_lifecycle_state SET current_frontier_store_id = ?", (source,),
        )
    with engine._dag.connection:
        engine._dag.connection.execute("DELETE FROM summary_nodes WHERE node_id = ?", (leaf,))
    section = _sections(_read(engine, "today")[1])[_period(DAY)]
    assert section["uncovered"]["store_ids"] == [source]


def test_raw_only_closed_day_is_not_empty(reader):
    engine, _ = reader
    day = DAY - timedelta(days=1)
    _raw(engine, day)
    section = _sections(_read(engine, "yesterday")[1])[_period(day)]
    assert section["source"] == "summaries"
    assert section["uncovered"]["count"] == 1


def test_invalidation_is_local_to_its_day(reader):
    engine, store = reader
    first, second = DAY - timedelta(days=2), DAY - timedelta(days=1)
    first_leaf, _ = _leaf(engine, first)
    second_leaf, _ = _leaf(engine, second)
    _ready(store, first, first_leaf)
    _ready(store, second, second_leaf)
    with engine._dag.connection:
        engine._dag.connection.execute("UPDATE summary_nodes SET summary = 'changed' WHERE node_id = ?", (first_leaf,))
    # An uncovered open-day message makes the otherwise complete legacy fallback compose.
    _raw(engine, DAY)
    sections = _sections(_read(engine, "week")[1])
    assert sections[_period(first)]["rollup_miss"] == "invalidation"
    assert sections[_period(second)]["source"] == "rollup"


@pytest.mark.parametrize("lost", [False, True])
def test_spanning_parent_uses_finest_surviving_sources(reader, lost):
    engine, _ = reader
    days = [DAY - timedelta(days=offset) for offset in (3, 2, 1)]
    children = [_leaf(engine, day, f"child {index}") for index, day in enumerate(days)]
    start, end = [day + timedelta(hours=12) for day in (days[0], days[-1])]
    _node(engine, "spanning parent", start, end, ids=[node for node, _ in children], merged=True)
    if lost:
        with engine._dag.connection:
            engine._dag.connection.execute("DELETE FROM summary_nodes WHERE node_id = ?", (children[1][0],))
    # Force composition even if the single legacy parent represents every day.
    _raw(engine, DAY)
    sections = _sections(_read(engine, "4d")[1])
    for index, day in enumerate(days):
        section = sections[_period(day)]
        expected = "spanning parent" if lost else f"child {index}"
        assert expected in section["content"]
    if lost:
        assert sections[_period(days[1])]["uncovered"]["store_ids"] == [children[1][1]]
        assert all(sections[_period(day)]["coverage_proof"] == "uncertain" for day in days)
    else:
        assert all("spanning parent" not in sections[_period(day)]["content"] for day in days)


def test_sparse_leaf_span_keeps_sunday_empty(reader):
    engine, _ = reader
    friday, sunday, monday = [DAY - timedelta(days=offset) for offset in (5, 3, 2)]
    ids = [_raw(engine, day) for day in (friday, monday)]
    _node(engine, "sparse span", friday, monday, ids=ids)
    _raw(engine, DAY)
    _, result = _read(engine, "6d")
    assert _period(sunday) not in _sections(result)
    assert sunday.date().isoformat() in json.dumps(result["empty_ranges"])


def test_backlog_keeps_today_quarter_share(reader):
    engine, _ = reader
    for offset in range(30):
        _leaf(engine, DAY - timedelta(days=offset), "x" * 10_000)
    _, result = _read(engine, "30d", limit=30)
    sections = _sections(result)
    sizes = {period: len(section["content"]) for period, section in sections.items()}
    assert len(sizes) == 30
    assert sizes[_period(DAY)] >= sum(sizes.values()) // 4


def test_busy_day_reuses_empty_days_space(reader):
    engine, _ = reader
    _leaf(engine, DAY - timedelta(days=1), "x" * 25_000)
    _, result = _read(engine, "week")
    sections = _sections(result)
    assert set(sections) == {_period(DAY - timedelta(days=1))}
    assert len(next(iter(sections.values()))["content"]) > 18_000
    ranges = json.dumps(result["empty_ranges"])
    assert DAY.date().isoformat() in ranges
    assert (DAY + timedelta(days=1)).date().isoformat() not in ranges


def test_newer_empty_days_do_not_spend_leads(reader):
    engine, _ = reader
    day = DAY - timedelta(days=3)
    leaf, _ = _leaf(engine, day, "x" * 25_000)
    _, result = _read(engine, "4d", limit=1)
    assert set(_sections(result)) == {_period(day)}
    assert [lead["node_id"] for lead in _leads(result)] == [leaf]


def test_held_python_lock_is_bounded(timed_reader, latency_check):
    engine, _ = timed_reader
    ready, release = Event(), Event()

    def hold():
        with engine._dag._db_lock:
            ready.set()
            release.wait(1.5)

    worker = Thread(target=hold)
    worker.start()
    try:
        assert ready.wait(2)
        start = time.monotonic()
        _, result = _read(engine, "yesterday")
        elapsed = time.monotonic() - start
        assert not latency_check or elapsed < 0.65, f"{elapsed:.2f} s"
        assert result["sections"] == []
        assert result["coverage"] == "incomplete"
        assert "contention" in result["incomplete_reasons"]
    finally:
        release.set()
        worker.join(timeout=2)


def test_wal_writer_allows_read_snapshot(reader):
    engine, _ = reader
    _leaf(engine, DAY, "snapshot summary")
    writer = sqlite3.connect(engine._dag.db_path)
    try:
        assert writer.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        writer.execute("BEGIN IMMEDIATE")
        writer.execute("UPDATE summary_nodes SET summary = 'uncommitted change'")
        payload, result = _read(engine, "today")
        assert "snapshot summary" in payload and "uncommitted change" not in payload
        assert result.get("coverage", "complete") == "complete"
    finally:
        writer.rollback()
        writer.close()


def test_large_window_reports_unvisited_without_reading_it(timed_reader, latency_check):
    engine, _ = timed_reader
    _raw(engine, DAY - timedelta(days=400))
    start = time.monotonic()
    _, result = _read(engine, "100000d")
    elapsed = time.monotonic() - start
    assert not latency_check or elapsed < 0.65, f"{elapsed:.2f} s"
    assert result["sections"] == []
    assert result["coverage"] == "incomplete"
    assert "work_bound" in result["incomplete_reasons"]
    assert "unvisited" in json.dumps(result["unknown_ranges"])


@pytest.mark.parametrize("spread", [False, True])
def test_adaptive_node_leads_keep_budget_and_session(reader, spread):
    engine, _ = reader
    expected = []
    for index in range(40):
        session = FINALIZED if index == 39 else CURRENT
        when = DAY + timedelta(hours=8) + (timedelta(days=index - 39) if spread else timedelta(minutes=index))
        source = _raw(engine, when, session=session)
        node = _node(engine, f"summary {index}", when, ids=[source], session=session)
        expected.append(node)
    period = "40d" if spread else "today"
    _, result = _read(engine, period, limit=8)
    leads = _leads(result)
    assert [lead["node_id"] for lead in leads] == expected[:-9:-1]
    assert leads[0]["session_id"] == FINALIZED
    assert set(_sections(result))


def test_seeds_skip_raw_only_days_and_are_post_read(reader):
    engine, _ = reader
    for offset in range(1, 17):
        _raw(engine, DAY - timedelta(days=offset))
    older = DAY - timedelta(days=17)
    _leaf(engine, older)
    calls = []

    def schedule(scope, *, seed):
        assert not engine._dag.connection.in_transaction
        assert not engine._dag._db_lock._is_owned()
        calls.append((scope, seed))

    engine._schedule_rollup_maintenance = schedule
    before = tuple(engine._dag.connection.iterdump())
    _read(engine, "18d")
    assert calls == [(CURRENT, (("day", older.date().isoformat()),))]
    assert tuple(engine._dag.connection.iterdump()) == before


def test_disabled_reader_does_not_serve_ready_row(reader):
    engine, store = reader
    day = DAY - timedelta(days=1)
    leaf, _ = _leaf(engine, day)
    _ready(store, day, leaf)
    engine._config.temporal_rollups_enabled = False
    payload, result = _read(engine, "yesterday")
    assert result["mode"] == "leaf_summary_fallback"
    assert payload == _legacy(engine, "yesterday")


@pytest.mark.parametrize("failure", ["truncated", "unrepresented", "uncertain", "uncovered", "rollup_check"])
def test_floor_declines_each_failed_condition(reader, monkeypatch, failure):
    engine, store = reader
    period, limit = "yesterday", 10
    day = DAY - timedelta(days=1)
    leaf, _ = _leaf(engine, day, "x" * 25_000 if failure == "truncated" else "leaf summary")
    if failure == "unrepresented":
        # Legacy counts the ready rows before slicing, but tests truncation after slicing.
        # Bypass the current day so only representation fails the floor.
        earlier = day - timedelta(days=1)
        earlier_leaf, _ = _leaf(engine, earlier)
        _ready(store, earlier, earlier_leaf)
        _ready(store, day, leaf)
        period, limit = "2d", 1
        window = parse_recent_period(period, now=NOW)
        closed_window = type(window)(window.period, earlier, DAY, window.rollup_kind)
        monkeypatch.setattr(recent, "parse_recent_period", lambda *args, **kwargs: closed_window)
    elif failure == "uncertain":
        with engine._dag.connection:
            engine._dag.connection.execute("UPDATE summary_nodes SET source_ids = 'malformed' WHERE node_id = ?", (leaf,))
    elif failure == "uncovered":
        _raw(engine, day)
    elif failure == "rollup_check":
        # Cross-session source is covered by the current leaf but makes its rollup ineligible.
        other = _raw(engine, day, session=FINALIZED)
        with engine._dag.connection:
            engine._dag.connection.execute("UPDATE summary_nodes SET source_ids = ? WHERE node_id = ?", (json.dumps([other]), leaf))
        # Move the original raw message out of the window so coverage is exact.
        with engine._store.connection:
            engine._store.connection.execute("UPDATE messages SET timestamp = ? WHERE session_id = ?", (DAY.timestamp(), CURRENT))
        _ready(store, day, leaf)
    legacy = _legacy(engine, period, limit)
    payload, result = _read(engine, period, limit)
    assert payload != legacy
    assert "coverage" in result
    current_ids = {lead["node_id"] for lead in _leads(result)}
    for section in json.loads(legacy)["sections"]:
        if "node_id" in section:
            assert section["node_id"] in current_ids


def test_floor_declines_fitting_open_rollup(reader):
    engine, store = reader
    leaf, _ = _leaf(engine, DAY)
    _ready(store, DAY, leaf)
    legacy = json.loads(_legacy(engine, "today"))
    assert not legacy["truncated"]
    assert legacy["sections"][0]["kind"] == "rollup"
    payload, result = _read(engine, "today")
    assert result["mode"] == "mixed"
    assert _sections(result)[_period(DAY)]["source"] == "summaries"
    assert legacy["sections"][0] in result["sections"]
    assert payload != _legacy(engine, "today")


def test_legacy_snapshot_path_preserves_main_database(reader):
    engine, _ = reader
    _leaf(engine, DAY)
    connection = engine._dag.connection
    before = tuple(connection.iterdump())
    main_writes = []
    write_actions = {
        sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_DELETE,
        sqlite3.SQLITE_CREATE_TABLE, sqlite3.SQLITE_DROP_TABLE, sqlite3.SQLITE_ALTER_TABLE,
    }

    def observe(action, table, column, database, trigger):
        if database == "main" and action in write_actions:
            main_writes.append((action, table))
        return sqlite3.SQLITE_OK

    connection.set_authorizer(observe)
    try:
        _read(engine, "today")
    finally:
        connection.set_authorizer(None)
    assert not main_writes
    assert tuple(connection.iterdump()) == before


def test_sampled_tail_has_no_exact_count_or_oldest_timestamp(reader):
    engine, _ = reader
    _raw_batch(engine, DAY, 2001)
    section = _sections(_read(engine, "today")[1])[_period(DAY)]
    assert section["coverage_proof"] == "sampled"
    assert section["uncovered"]["count_at_least"] == 16
    assert len(section["uncovered"]["store_ids"]) == 3
    assert "count" not in section["uncovered"]
    assert "oldest_timestamp" not in section["uncovered"]


def test_rolling_window_composes_one_exact_interval(reader):
    engine, _ = reader
    inside = _raw(engine, NOW - timedelta(minutes=30))
    _raw(engine, NOW - timedelta(hours=2))
    _raw(engine, NOW)
    _, result = _read(engine, "last 1h")
    assert list(_sections(result)) == ["last 1h"]
    assert result["sections"][0]["uncovered"]["store_ids"] == [inside]


def test_rolling_window_does_not_mark_partial_previous_day_empty(reader, monkeypatch):
    engine, _ = reader
    monkeypatch.setitem(globals(), "NOW", DAY + timedelta(minutes=30))
    inside = _raw(engine, DAY + timedelta(minutes=15))
    _raw(engine, DAY - timedelta(hours=2))

    _, result = _read(engine, "last 1h")

    assert result["sections"][0]["uncovered"]["store_ids"] == [inside]
    assert result["empty_ranges"] == []


def test_small_cap_coarsens_a_closed_full_week(reader, monkeypatch):
    engine, store = reader
    monday = DAY - timedelta(days=DAY.weekday() + 7)
    leaves = [_leaf(engine, monday + timedelta(days=offset))[0] for offset in range(7)]
    store.drain_invalidations()
    token = store.upsert_building("week", monday.date().isoformat(), CURRENT)
    assert store.mark_ready(token, "weekly rollup", 3, leaves, "fingerprint")
    period = "11d"
    _raw(engine, DAY)
    assert f"week:{monday:%G-W%V}" not in _sections(_read(engine, period)[1])
    monkeypatch.setattr(tools, "_LCM_RECENT_MAX_RESPONSE_CHARS", 1500)
    _, result = _read(engine, period)
    assert _sections(result)[f"week:{monday:%G-W%V}"]["source"] == "rollup"


def test_dropped_oldest_day_keeps_its_legacy_lead(reader, monkeypatch):
    engine, _ = reader
    old = DAY - timedelta(days=8)
    node, _ = _leaf(engine, old)
    for offset in range(8):
        _raw(engine, DAY - timedelta(days=offset))
    monkeypatch.setattr(tools, "_LCM_RECENT_MAX_RESPONSE_CHARS", 1100)

    _, result = _read(engine, "9d", limit=1)
    assert _period(old) not in _sections(result)
    assert result["total_sections"] == 9
    assert result["truncated"]
    assert [lead["node_id"] for lead in _leads(result)] == [node]


def test_missing_lifecycle_schema_leaves_family_coverage_uncertain(reader):
    engine, store = reader
    day = DAY - timedelta(days=1)
    node, _ = _leaf(engine, day)
    _ready(store, day, node)
    with engine._dag.connection:
        engine._dag.connection.execute("DROP TABLE lcm_lifecycle_state")
    _, result = _read(engine, "yesterday")
    section = _sections(result)[_period(day)]
    assert section["source"] == "summaries"
    assert section["coverage_proof"] == "uncertain"
    assert [lead["node_id"] for lead in _leads(result)] == [node]


def _raw_batch(engine, day, count):
    with engine._store.connection as conn:
        conn.executemany(
            "INSERT INTO messages(session_id, role, content, timestamp) VALUES (?, 'user', 'raw', ?)",
            [(CURRENT, day.timestamp() + index) for index in range(count)],
        )
        return [row[0] for row in conn.execute(
            "SELECT store_id FROM messages WHERE session_id = ? AND timestamp >= ? AND timestamp < ?",
            (CURRENT, day.timestamp(), (day + timedelta(days=1)).timestamp()),
        )]


def test_floor_declines_exact_cap_with_undercounted_frontier(reader):
    engine, _ = reader
    _, source = _leaf(engine, DAY)
    when = DAY + timedelta(hours=12)
    for _ in range(98):
        _node(engine, "other summary", when, ids=[source])
    node = _node(engine, "", when, ids=[source])
    conn = engine._dag.connection
    template = json.loads(_legacy(engine, "today", 1))
    template.pop("shortened_sections_note", None)
    template.update(total_sections=1, truncated=False)
    text_size = tools._LCM_RECENT_MAX_RESPONSE_CHARS - len(json.dumps(template, ensure_ascii=False))
    with conn:
        conn.execute("UPDATE summary_nodes SET summary = ? WHERE node_id = ?", ("x" * text_size, node))
    legacy = json.loads(_legacy(engine, "today", 1))
    assert legacy["total_sections"] == 1
    assert not legacy["truncated"]
    _, result = _read(engine, "today", limit=1)
    assert result["truncated"]
    assert result["sections"][0]["omitted"] > 0
    assert _leads(result) == [{"node_id": node}]


def test_public_reader_reuses_caller_transaction_and_busy_timeout(reader):
    engine, _ = reader
    node, _ = _leaf(engine, DAY)
    conn = engine._dag.connection
    conn.execute("PRAGMA busy_timeout=1234")
    conn.execute("BEGIN")
    conn.execute("UPDATE summary_nodes SET summary = 'caller text' WHERE node_id = ?", (node,))
    try:
        _, result = _read(engine, "today")
        assert result["sections"][0]["content"] == "caller text"
        assert conn.in_transaction
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 1234
    finally:
        conn.rollback()


def test_deadline_preserves_other_threads_active_statement(timed_reader, monkeypatch):
    engine, _ = timed_reader
    conn = engine._dag.connection
    active, resume = Event(), Event()
    rows, errors = [], []
    probe = recent._probe_recent_day

    def read_shared_connection():
        try:
            cursor = conn.execute("SELECT value FROM json_each('[1, 2, 3]')")
            rows.append(cursor.fetchone()[0])
            active.set()
            assert resume.wait(2)
            rows.extend(row[0] for row in cursor)
        except Exception as exc:
            errors.append(exc)

    def slow_day(*args):
        time.sleep(recent._READ_SECONDS + 0.05)
        resume.set()
        worker.join(timeout=2)
        return probe(*args)

    monkeypatch.setattr(recent, "_probe_recent_day", slow_day)
    worker = Thread(target=read_shared_connection)
    worker.start()
    try:
        assert active.wait(2)
        _, result = _read(engine, "today")
        assert result["incomplete_reasons"] == ["deadline"]
    finally:
        resume.set()
        worker.join(timeout=2)
    assert not errors
    assert rows == [1, 2, 3]


def test_deadline_preserves_callers_pending_returning_cursor(timed_reader, monkeypatch):
    engine, _ = timed_reader
    nodes = [_leaf(engine, DAY)[0] for _ in range(3)]
    conn = engine._dag.connection
    conn.execute("BEGIN")
    cursor = conn.execute("UPDATE summary_nodes SET summary = 'pending text' RETURNING node_id")
    first = cursor.fetchone()[0]
    probe = recent._probe_recent_day

    def slow_day(*args):
        time.sleep(recent._READ_SECONDS + 0.05)
        return probe(*args)

    monkeypatch.setattr(recent, "_probe_recent_day", slow_day)
    try:
        _read(engine, "today")
        assert {first, *(row[0] for row in cursor)} == set(nodes)
        assert conn.in_transaction
        assert conn.execute("SELECT COUNT(*) FROM summary_nodes WHERE summary = 'pending text'").fetchone()[0] == 3
    finally:
        cursor.close()
        conn.rollback()


def test_deadline_is_checked_between_day_queries(reader, monkeypatch):
    engine, _ = reader
    clock = [0.0]
    later_reads = []
    probe = recent._probe_recent_day

    def slow_day(conn, *args):
        conn.execute("SELECT 1").fetchone()
        clock[0] = 1.0
        later_reads.append(conn.execute("SELECT 2").fetchone()[0])
        return probe(conn, *args)

    monkeypatch.setattr(recent, "monotonic", lambda: clock[0])
    monkeypatch.setattr(recent, "_probe_recent_day", slow_day)
    _, result = _read(engine, "today")
    assert later_reads == []
    assert result["unknown_ranges"][0]["reason"] == "deadline"


def test_main_frontier_finishes_after_near_deadline_lock_acquisition(reader, monkeypatch):
    engine, _ = reader
    when = DAY + timedelta(hours=12)
    sources = _raw_batch(engine, DAY, 1000)
    parents = []
    for source in sources:
        leaf = _node(engine, "leaf summary", when, ids=[source])
        parents.append(_node(engine, "parent summary", when, ids=[leaf], merged=True))
    expected = list(reversed(parents[-10:]))

    clock = [0.0]
    lock = engine._dag._db_lock
    load_lineage = recent.load_source_lineage

    class LateLock:
        def acquire(self, *, timeout):
            assert lock.acquire(timeout=timeout)
            clock[0] = 0.488
            return True

        def release(self):
            lock.release()

        def __enter__(self):
            return lock.__enter__()

        def __exit__(self, *exc):
            return lock.__exit__(*exc)

    def slow_lineage(*args, **kwargs):
        result = load_lineage(*args, **kwargs)
        clock[0] += 0.020
        return result

    monkeypatch.setattr(engine._dag, "_db_lock", LateLock())
    monkeypatch.setattr(recent, "monotonic", lambda: clock[0])
    monkeypatch.setattr(recent, "load_source_lineage", slow_lineage)
    _, result = _read(engine, "today")
    assert result["incomplete_reasons"] == ["deadline"]
    assert [lead["node_id"] for lead in _leads(result)] == expected


@pytest.mark.parametrize("stage", ["_probe_recent_day", "_compose_sections", "_fit_recent"])
def test_composed_failure_returns_legacy_bytes(reader, monkeypatch, stage):
    engine, _ = reader
    _leaf(engine, DAY, "retained original summary", session=FINALIZED)
    _raw(engine, DAY + timedelta(hours=15))
    expected = _legacy(engine, "today")

    def fail(*_args, **_kwargs):
        if stage == "_probe_recent_day":
            raise sqlite3.OperationalError("synthetic day read error")
        raise RuntimeError("synthetic composition error")

    monkeypatch.setattr(recent, stage, fail)
    assert _read(engine, "today")[0] == expected


def test_day_does_not_hide_messages_covered_by_outside_family_child(reader):
    engine, _ = reader
    when = DAY + timedelta(hours=12)
    sources = _raw_batch(engine, DAY, 19)
    outside = _node(engine, "outside family child", when, ids=sources, session="older")
    inside, _ = _leaf(engine, DAY, "inside family child", hour=11)
    parent = _node(engine, "in-family parent", DAY, when, ids=[outside, inside], merged=True)
    newest, _ = _leaf(engine, DAY, "newest leaf", hour=15)
    _, result = _read(engine, "today", limit=1)
    section = _sections(result)[_period(DAY)]
    assert _leads(result) == [{"node_id": newest}]
    assert "outside family child" not in section["content"]
    assert "in-family parent" in section["content"]
    assert parent in section["more_node_ids"][CURRENT]
    assert "uncovered" not in section
    assert result["coverage"] == "complete"


def test_deep_source_json_keeps_leaf_and_probes_raw(reader):
    engine, _ = reader
    node, raw = _leaf(engine, DAY)
    conn = engine._dag.connection
    with conn:
        conn.execute(
            "UPDATE summary_nodes SET source_ids = ? WHERE node_id = ?",
            ("[" * 2000 + "1" + "]" * 2000, node),
        )
    _, result = _read(engine, "today")
    section = _sections(result)[_period(DAY)]
    assert section["coverage_proof"] == "uncertain"
    assert section["uncovered"]["store_ids"] == [raw]
    assert _leads(result) == [{"node_id": node}]


def test_candidate_overflow_keeps_finalized_family_and_blocks_rollup(reader, monkeypatch):
    engine, store = reader
    day = DAY - timedelta(days=1)
    when = day + timedelta(hours=12)
    previous = _node(engine, "retained family node", when, ids=[99999], session=FINALIZED, merged=True)
    nodes = [_leaf(engine, day)[0] for _ in range(4)]
    _ready(store, day, *nodes)
    monkeypatch.setattr(tools, "_LCM_RECENT_FRONTIER_WORK_LIMIT", 3)
    section = _sections(_read(engine, "yesterday")[1])[_period(day)]
    assert section["source"] == "summaries"
    assert section["coverage_proof"] == "uncertain"
    assert "retained family node" in section["content"]
    assert previous in [lead["node_id"] for lead in _leads(section)]


@pytest.mark.parametrize("age, period", [(400, "401d"), (500, "1000d")])
def test_main_lead_survives_unvisited_days(reader, age, period):
    engine, _ = reader
    node, _ = _leaf(engine, DAY - timedelta(days=age), session=FINALIZED)
    assert [lead["node_id"] for lead in _leads(json.loads(_legacy(engine, period)))] == [node]
    _, result = _read(engine, period)
    assert result["leads"] == [{"node_id": node, "session_id": FINALIZED}]
    assert result["truncated"]


def test_alternating_ranges_and_long_session_leads_fit_cap(reader):
    engine, _ = reader
    session = "f" * 200
    with engine._lifecycle.connection as conn:
        conn.execute("UPDATE lcm_lifecycle_state SET last_finalized_session_id = ?", (session,))
    for offset in range(0, 400, 2):
        _leaf(engine, DAY - timedelta(days=offset), session=session)
    legacy = json.loads(_legacy(engine, "400d", 200))
    _, result = _read(engine, "400d", limit=200)
    assert {lead["node_id"] for lead in _leads(legacy)} <= {
        lead["node_id"] for lead in _leads(result)
    }
    assert result["truncated"]
    assert result["empty_ranges"]["count"] == 200
    assert result["returned_sections"] > 0


def test_omitted_raw_handles_set_truncated(reader, monkeypatch):
    engine, _ = reader
    _raw_batch(engine, DAY, 4)
    _, result = _read(engine, "today")
    assert result["sections"][0]["omitted"] == 0  # Their words stand in the answer.
    assert not result["truncated"]
    monkeypatch.setattr(recent, "_recent_read_messages", lambda *_: None)
    _, result = _read(engine, "today")
    assert result["sections"][0]["omitted"] == 1
    assert result["truncated"]


def test_missing_span_uses_creation_day_and_does_not_seed(reader):
    engine, _ = reader
    closed = DAY - timedelta(days=1)
    node = _node(engine, "unresolved", closed, ids=[99999])
    with engine._dag.connection as conn:
        conn.execute("UPDATE summary_nodes SET earliest_at = NULL WHERE node_id = ?", (node,))
    calls = []
    engine._schedule_rollup_maintenance = lambda scope, *, seed: calls.append(seed)
    _, older = _read(engine, "month:2025-01")
    _, created = _read(engine, "yesterday")
    assert older["sections"] == []
    assert _sections(created)[_period(closed)]["coverage_proof"] == "uncertain"
    assert calls == []


@pytest.mark.parametrize("stop", ["deadline", "interrupt"])
def test_main_is_read_before_day_probe_stops(reader, monkeypatch, stop):
    engine, _ = reader
    node, _ = _leaf(engine, DAY - timedelta(days=1))
    clock = [0.0]
    monkeypatch.setattr(recent, "monotonic", lambda: clock[0])
    probe = recent._probe_recent_day

    def stop_after_day(*args, **kwargs):
        if stop == "interrupt":
            error = sqlite3.OperationalError("interrupted")
            error.sqlite_errorcode = sqlite3.SQLITE_INTERRUPT
            raise error
        result = probe(*args, **kwargs)
        clock[0] += 1
        return result

    monkeypatch.setattr(recent, "_probe_recent_day", stop_after_day)
    payload, result = _read(engine, "10d")
    if stop == "interrupt":
        assert payload == _legacy(engine, "10d")
    else:
        assert result["incomplete_reasons"] == ["deadline"]
    assert [lead["node_id"] for lead in _leads(result)] == [node]


class _FaultingRead:
    def __init__(self, conn, table, *, once=False):
        self.conn = conn
        self.table = table
        self.once = once
        self.failures = 0

    def execute(self, sql, *args):
        if f"FROM {self.table}" in sql and (not self.once or not self.failures):
            self.failures += 1
            raise sqlite3.OperationalError("synthetic read fault")
        return self.conn.execute(sql, *args)

    def __getattr__(self, name):
        return getattr(self.conn, name)


def test_main_bytes_after_transient_family_lookup_fault(reader, monkeypatch):
    engine, _ = reader
    node, _ = _leaf(engine, DAY, session=FINALIZED)
    with monkeypatch.context() as patch:
        main_conn = _FaultingRead(engine._lifecycle.connection, "lcm_lifecycle_state", once=True)
        patch.setattr(engine._lifecycle, "_conn", main_conn)
        expected = _legacy(engine, "today")
    assert main_conn.failures == 1
    assert [section["node_id"] for section in json.loads(expected)["sections"]] == [node]

    snapshot_conn = _FaultingRead(engine._dag.connection, "lcm_lifecycle_state", once=True)
    monkeypatch.setattr(engine._dag, "_conn", snapshot_conn)
    assert _read(engine, "today")[0] == expected


def test_main_bytes_after_rollup_source_read_fault(reader, monkeypatch):
    engine, store = reader
    day = DAY - timedelta(days=1)
    node, _ = _leaf(engine, day)
    _ready(store, day, node)

    def faulting_store(path):
        main_store = RollupStore(path)
        main_store._conn = _FaultingRead(main_store.connection, "lcm_rollup_sources")
        return main_store

    with monkeypatch.context() as patch:
        patch.setattr(recent, "RollupStore", faulting_store)
        expected = _legacy(engine, "yesterday")
    main = json.loads(expected)
    assert main["fallback_reason"] == "rollups_unavailable"
    assert [section["node_id"] for section in main["sections"]] == [node]

    monkeypatch.setattr(engine._dag, "_conn", _FaultingRead(engine._dag.connection, "lcm_rollup_sources"))
    assert _read(engine, "yesterday")[0] == expected


def test_main_rollup_survives_deadline_after_legacy_read(reader, monkeypatch):
    engine, store = reader
    day = DAY - timedelta(days=1)
    node, _ = _leaf(engine, day)
    _ready(store, day, node)
    expected = _legacy(engine, "yesterday")
    assert "ready rollup" in json.loads(expected)["sections"][0]["content"]

    clock = [0.0]
    legacy_response = recent._legacy_response

    def expire_after_legacy(*args, **kwargs):
        result = legacy_response(*args, **kwargs)
        clock[0] = 0.501
        return result

    monkeypatch.setattr(recent, "monotonic", lambda: clock[0])
    monkeypatch.setattr(recent, "_legacy_response", expire_after_legacy)
    _, result = _read(engine, "yesterday")
    # The rollup is kept as it is; the day's messages were not checked, and the answer says so first.
    assert next(iter(result)) == "incomplete"
    assert "messages of 2026-07-14 was cut off" in result.pop("incomplete")
    assert result == json.loads(expected)


def test_limit_counts_returned_days_and_lists_older_periods(reader):
    engine, _ = reader
    older = DAY - timedelta(days=1)
    _raw(engine, older)
    _raw(engine, DAY)
    _, result = _read(engine, "2d", limit=1)
    assert list(_sections(result)) == [_period(DAY)]
    assert result["more_days"] == [_period(older)]
    assert result["total_sections"] == 2
    assert result["truncated"]


def test_active_days_prove_exact_coverage_for_ready_rollup(reader):
    engine, store = reader
    day = DAY - timedelta(days=1)
    sources = _raw_batch(engine, day, 500)
    node = _node(engine, "summarized day", day, day + timedelta(seconds=499), ids=sources)
    _ready(store, day, node)
    assert _read(engine, "yesterday")[0] == _legacy(engine, "yesterday")


def test_exact_message_budget_is_shared_across_days(reader, monkeypatch):
    engine, _ = reader
    monkeypatch.setattr("hermes_lcm.day_sources._EXACT_MESSAGES_PER_CALL", 1000, raising=False)
    for offset in range(3):
        _raw_batch(engine, DAY - timedelta(days=offset), 500)
    _, result = _read(engine, "3d")
    assert len(result["sections"]) == 3
    assert result["sections"][0]["uncovered"]["count"] == 500
    assert result["sections"][1]["uncovered"]["count"] == 500
    assert result["sections"][-1]["coverage_proof"] == "sampled"
    assert result["sections"][-1]["uncovered"]["count_at_least"] == 16


def test_caller_progress_handler_survives_read(reader):
    engine, _ = reader
    conn = engine._dag.connection
    calls = []
    conn.set_progress_handler(lambda: calls.append(True) or 0, 1)
    try:
        _read(engine, "today")
        calls.clear()
        conn.execute("SELECT COUNT(*) FROM messages").fetchone()
        assert calls
    finally:
        conn.set_progress_handler(None, 0)
