"""By-day raw coverage on replay, rotation, and incomplete lineage."""

import hashlib
import json
import re
import sqlite3
from contextlib import ExitStack, closing
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from hermes_lcm import day_sources, identity_anchor, recent, store
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryDAG, SummaryNode
from hermes_lcm.engine import LCMEngine
from hermes_lcm.lifecycle_state import LifecycleStateStore


D1 = datetime(2026, 1, 12, 12, tzinfo=timezone.utc)
D2, D3, D5, NOW = (D1 + timedelta(days=n) for n in (1, 2, 4, 8))
WINDOWS = ("week:2026-W03", "month:2026-01")
CONVERSATION = "conversation"
CURRENT, FINALIZED, OLDEST = "current", "finalized", "oldest"


@pytest.fixture
def reader(tmp_path, monkeypatch):
    class FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return NOW.astimezone(tz) if tz else NOW.replace(tzinfo=None)

    monkeypatch.setattr(recent, "datetime", FrozenDateTime)
    monkeypatch.setattr(recent, "monotonic", lambda: 0.0)
    monkeypatch.setattr(recent, "_recent_read_messages", lambda *_: None)  # As before the words of #3280.
    path = tmp_path / "recent.db"
    with ExitStack() as stack:
        engine = SimpleNamespace(
            _store=stack.enter_context(closing(store.MessageStore(path))),
            _dag=stack.enter_context(closing(SummaryDAG(path))),
            _lifecycle=stack.enter_context(closing(LifecycleStateStore(path))),
            _config=LCMConfig(database_path=str(path), temporal_rollups_enabled=False, recent_other_chats=False),
            current_session_id=CURRENT,
            current_conversation_id=CONVERSATION,
            _session_ignored=False,
        )
        engine._store._ensure_identity_anchor_schema()

        def append(written, observed, *, session=CURRENT, conversation=CONVERSATION):
            with monkeypatch.context() as patch:
                patch.setattr(store, "time", SimpleNamespace(time=written.timestamp))
                message = {"role": "user", "content": "synthetic message"}
                if observed is not None:
                    message["timestamp"] = observed.timestamp()
                return engine._store.append(session, message, conversation_id=conversation)

        yield engine, append


def _family(engine):
    with engine._lifecycle.connection as conn:
        conn.execute(
            "INSERT INTO lcm_lifecycle_state "
            "(conversation_id, current_session_id, last_finalized_session_id) VALUES (?, ?, ?)",
            (CONVERSATION, CURRENT, FINALIZED),
        )


def _link(engine, session, predecessor):
    engine._store.write_metadata_json(
        [LCMEngine._rotation_predecessor_metadata_key(session)], json.dumps(predecessor),
    )


def _summary(engine, day, ids, session=CURRENT):
    timestamp = day.timestamp()
    return engine._dag.add_node(SummaryNode(
        session_id=session, depth=0, summary="synthetic summary", token_count=4,
        source_token_count=8, source_ids=ids, source_type="messages",
        created_at=timestamp, earliest_at=timestamp, latest_at=timestamp,
    ))


def _payload(engine, period):
    return recent.lcm_recent({"period": period, "limit": 10}, engine=engine)


def _contains(ranges, day):
    when = day.date().isoformat()
    return any(entry["start"] <= when <= entry["end"] for entry in ranges)


def _section(result, day):
    return next(section for section in result["sections"] if section.get("period") == f"date:{day.date()}")


def _handles(result, day, *ids):
    assert not _contains(result["empty_ranges"], day)
    assert _section(result, day)["uncovered"]["store_ids"] == list(ids)


def _replay(reader):
    engine, append = reader
    ids = {day: append(D5, day) for day in (D1, D2, D3)}
    _summary(engine, D5, list(ids.values()))
    append(D5, D5)  # Keep the write-time baseline on the composed response.
    return ids


def _rotation(reader):
    engine, append = reader
    _family(engine)
    row = append(D5, D2, session=OLDEST)
    _summary(engine, D5, [row], session=OLDEST)
    assert engine._dag.reassign_session_nodes(OLDEST, FINALIZED) == 1
    assert engine._dag.reassign_session_nodes(FINALIZED, CURRENT) == 1
    _link(engine, FINALIZED, OLDEST)
    _link(engine, CURRENT, FINALIZED)
    append(D5, D5)
    return row


@pytest.mark.parametrize("period", WINDOWS)
def test_g1_single_session_replay(reader, period):
    ids = _replay(reader)
    result = json.loads(_payload(reader[0], period))
    for day, store_id in ids.items():
        _handles(result, day, store_id)
        assert _section(result, day)["uncovered"]["newest_timestamp"] == D5.timestamp()


def test_g2_rotated_raw_row_is_returned(reader):
    store_id = _rotation(reader)
    result = json.loads(_payload(reader[0], WINDOWS[0]))
    _handles(result, D2, store_id)
    assert "synthetic summary" in _section(result, D5)["content"]


def test_g3_new_carry_over_does_not_record_a_predecessor(reader):
    engine, append = reader
    raw = append(D5, D2, session=OLDEST)
    _summary(engine, D5, [raw], session=OLDEST)
    assert LCMEngine.carry_over_new_session_context(engine, OLDEST, CURRENT) == 1
    assert engine._store.read_metadata_json(LCMEngine._rotation_predecessor_metadata_key(CURRENT)) is None
    tail = append(D5, D5)
    result = json.loads(_payload(engine, WINDOWS[0]))
    assert _contains(result["empty_ranges"], D2)
    _handles(result, D5, tail)


def test_g3_missing_raw_lineage_cannot_supply_a_handle(reader):
    engine, _ = reader
    _summary(engine, D5, [99999])
    result = json.loads(_payload(engine, WINDOWS[0]))
    assert _contains(result["empty_ranges"], D2)
    section = _section(result, D5)
    assert "synthetic summary" in section["content"]
    assert section["coverage_proof"] == "uncertain"
    assert "uncovered" not in section


def test_g3_foreign_conversation_uses_write_day(reader):
    engine, append = reader
    row = append(D5, D2, conversation="foreign")
    result = json.loads(_payload(engine, WINDOWS[0]))
    assert _contains(result["empty_ranges"], D2)
    _handles(result, D5, row)


@pytest.mark.parametrize("fault", ["cap", "cycle", "invalid-json", "empty-value", "read-error"])
def test_g3b_incomplete_predecessors_make_empty_days_unknown(reader, fault):
    engine, append = reader
    tail = append(D5, D5)
    reached = None
    if fault == "cap":
        sessions = [CURRENT, *(f"prior-{hop}" for hop in range(1, 258))]
        for child, predecessor in zip(sessions, sessions[1:]):
            _link(engine, child, predecessor)
        append(D2, D2, session=sessions[-1])
        reached = append(D3, D3, session=sessions[-2])
    elif fault == "cycle":
        _link(engine, CURRENT, FINALIZED)
        _link(engine, FINALIZED, CURRENT)
        reached = append(D3, D3, session=FINALIZED)
    elif fault == "invalid-json":
        engine._store.write_metadata_json([LCMEngine._rotation_predecessor_metadata_key(CURRENT)], "{")
    elif fault == "empty-value":
        _link(engine, CURRENT, "")
    else:
        def authorize(action, table, column, database, trigger):
            if action == sqlite3.SQLITE_READ and table == "metadata":
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        engine._dag.connection.set_authorizer(authorize)
    result = json.loads(_payload(engine, WINDOWS[0]))
    assert any(_contains([entry], D2) and entry["reason"] == "uncertain"
               for entry in result["unknown_ranges"]), result
    assert result["empty_ranges"] == []
    _handles(result, D5, tail)
    if reached is not None:
        _handles(result, D3, reached)


def _live(reader, sessions):
    engine, append = reader
    if sessions > 1:
        _family(engine)
        _link(engine, CURRENT, FINALIZED)
    if sessions == 3:
        _link(engine, FINALIZED, OLDEST)
    for index, (session, day) in enumerate(zip((CURRENT, FINALIZED, OLDEST), (D1, D2, D3))):
        if index >= sessions:
            break
        row = append(day, day - timedelta(seconds=2), session=session)
        owner = CURRENT if session == OLDEST else session
        _summary(engine, day, [row], session=owner)
    if sessions < 3:
        append(D5, D5 - timedelta(seconds=2))


# Digests cover the raw response bytes across both windows on the packet base.
_BASE_DIGESTS = {
    "replay": "8adc1e5f519ac15ff39c7986129f31dec7ba354b67e5f449c38747366ff02a61",
    "rotation": "330c7ea29048f3c5ecc654f1dcd5a360010a4d95234b55afc37f354a70e3f50d",
    "single": "dea82c24ea1b5cd72623e52afaefa4f222928185c51fcea2092f410544ae2a0e",
    "family": "575b684b01b830f8288d761766a3e3ab134db1494b1cc2b56dd0c5d7731d8f02",
    "covered-chain": "96ec1e662d81a7d125283780b9701a97f512874be96c464f49b4849695bcb196",
}
_LIVE_SHAPES = {"single": 1, "family": 2, "covered-chain": 3}


@pytest.mark.parametrize("shape", _LIVE_SHAPES)
def test_g4_live_response_bytes(reader, shape):
    _live(reader, _LIVE_SHAPES[shape])
    _assert_base_bytes(reader[0], shape)


def test_g4_busy_live_month_uses_one_observed_index_read_per_day(reader):
    engine, _ = reader
    first = datetime(2025, 12, 1, 12, tzinfo=timezone.utc).timestamp()
    conn = engine._dag.connection
    # Fill every day past the reader's raw-row sample size.
    with conn:
        conn.executemany(
            "INSERT INTO messages (session_id, conversation_id, role, content, timestamp, observed_at) "
            "VALUES (?, ?, 'user', 'synthetic message', ?, ?)",
            ((CURRENT, CONVERSATION, stamp, stamp - 2)
             for stamp in (first + day * 86400 + row for day in range(31) for row in range(32))),
        )
    period = "month:2025-12"
    connections = (conn, engine._store.connection, engine._lifecycle.connection)
    message_table = re.compile(r"\b(?:FROM|JOIN|INTO|UPDATE)\s+messages\b", re.IGNORECASE)

    def read(event_time_dates):
        engine._config.event_time_dates = event_time_dates
        statements = []
        for connection in connections:
            connection.set_trace_callback(statements.append)
        try:
            payload = _payload(engine, period)
        finally:
            for connection in connections:
                connection.set_trace_callback(None)
        message_queries = [sql for sql in statements if message_table.search(sql)]
        return payload, message_queries

    base, base_message_queries = read(False)
    payload, message_queries = read(True)

    def without_rest(raw):
        """Split the bounds of ``load_rest`` from the answer: they follow the switch on purpose (#3688)."""
        answer = json.loads(raw)
        return answer, [
            (entry.pop("time_from"), entry.pop("time_to"))
            for section in answer["sections"] for entry in section["uncovered"].get("load_rest", ())
        ]

    (answer, bounds), (base_answer, base_bounds) = without_rest(payload), without_rest(base)
    assert answer == base_answer
    # Each section names its one session. A sampled day covers its limits; the switch moves nothing else.
    assert len(bounds) == len(base_bounds) == len(answer["sections"]) > 0
    assert all(0 <= old - new <= 2 for pair, base_pair in zip(bounds, base_bounds)
               for new, old in zip(pair, base_pair))
    assert bounds != base_bounds
    # One lookup for the whole answer, on either side.
    rest, base_rest = ([sql for sql in queries if "json_each" in sql and "session_id" in sql.split("FROM")[0]]
                       for queries in (message_queries, base_message_queries))
    assert len(rest) == len(base_rest) == 1
    message_queries = [sql for sql in message_queries if sql not in rest]
    base_message_queries = [sql for sql in base_message_queries if sql not in base_rest]
    observed = [sql for sql in message_queries if "idx_msg_conversation_observed" in sql]
    assert len(observed) == 31
    for day in range(31):
        start = first - 12 * 3600 + day * 86400
        assert sum(f"observed_at >= {start}" in sql for sql in observed) == 1
    assert [sql for sql in message_queries if sql not in observed] == base_message_queries


@pytest.mark.parametrize("shape", _BASE_DIGESTS)
def test_g6_switch_off_response_bytes(reader, shape):
    engine, _ = reader
    engine._config.event_time_dates = False
    if shape == "replay":
        _replay(reader)
    elif shape == "rotation":
        _rotation(reader)
        baseline = json.loads(_payload(engine, WINDOWS[0]))
        assert _contains(baseline["empty_ranges"], D2)
        assert not _contains(baseline["unknown_ranges"], D2)
    else:
        _live(reader, _LIVE_SHAPES[shape])
    _assert_base_bytes(engine, shape)


def _assert_base_bytes(engine, shape):
    payloads = [_payload(engine, period) for period in WINDOWS]
    digest = hashlib.sha256(json.dumps(payloads, ensure_ascii=False).encode()).hexdigest()
    assert digest == _BASE_DIGESTS[shape]


def test_g5_live_midnight_edge(reader):
    engine, append = reader
    midnight = D2.replace(hour=0)
    row = append(midnight + timedelta(seconds=2), midnight - timedelta(seconds=2))
    result = json.loads(_payload(engine, WINDOWS[0]))
    _handles(result, D1, row)
    # The guard adds the host day and preserves the existing write-day answer.
    _handles(result, D2, row)


def test_g9_main_content_day_also_lists_the_predecessor_replay(reader):
    engine, append = reader
    _family(engine)
    _link(engine, CURRENT, FINALIZED)
    _link(engine, FINALIZED, OLDEST)
    main_row = append(D2, D2)
    replay = append(D5, D2, session=OLDEST)
    engine._config.event_time_dates = False
    _handles(json.loads(_payload(engine, WINDOWS[0])), D2, main_row)
    engine._config.event_time_dates = True
    _handles(json.loads(_payload(engine, WINDOWS[0])), D2, replay, main_row)


def test_g10_guard_checks_empty_days_before_fetching_handles(reader):
    engine, _ = reader
    row = _rotation(reader)
    engine._config.event_time_dates = False
    base = json.loads(_payload(engine, WINDOWS[0]))
    assert _contains(base["empty_ranges"], D2)
    assert _contains(base["empty_ranges"], D3)
    engine._config.event_time_dates = True
    statements = []
    conn = engine._dag.connection
    conn.set_trace_callback(statements.append)
    try:
        result = json.loads(_payload(engine, WINDOWS[0]))
    finally:
        conn.set_trace_callback(None)
    _handles(result, D2, row)
    assert _contains(result["empty_ranges"], D3)
    event_queries = [sql for sql in statements if "idx_msg_conversation_observed" in sql
                     and "FROM messages" in sql]
    assert any("EXISTS" in sql for sql in event_queries)
    assert sum("EXISTS" not in sql for sql in event_queries) == 1
    assert all(str(D5.replace(hour=0).timestamp()) not in sql for sql in event_queries
               if "EXISTS" not in sql)


@pytest.mark.parametrize("hops", [256, 257])
def test_g11_predecessor_hop_cap(reader, hops):
    engine, append = reader
    sessions = [CURRENT, *(f"prior-{hop}" for hop in range(1, hops + 1))]
    for child, predecessor in zip(sessions, sessions[1:]):
        _link(engine, child, predecessor)
    row = append(D5, D2, session=sessions[-1])
    result = json.loads(_payload(engine, WINDOWS[0]))
    if hops == 256:
        _handles(result, D2, row)
        assert _contains(result["empty_ranges"], D3)
    else:
        assert not _contains(result["empty_ranges"], D2)
        assert any(_contains([entry], D2) and entry["reason"] == "uncertain"
                   for entry in result["unknown_ranges"])


@pytest.fixture
def failed_predecessor_write(reader, monkeypatch):
    engine, append = reader
    _family(engine)
    _link(engine, CURRENT, FINALIZED)
    raw = append(D5, D2, session=OLDEST)
    _summary(engine, D5, [raw])
    append(D5, D5)
    engine._db_path = engine._config.database_path
    engine._rotation_predecessor_metadata_key = LCMEngine._rotation_predecessor_metadata_key
    process_failures = set()
    monkeypatch.setattr(identity_anchor, "_ROTATION_LINEAGE_UNRECORDED", process_failures)
    monkeypatch.setitem(LCMEngine._record_rotation_predecessor.__globals__,
                        "_ROTATION_LINEAGE_UNRECORDED", process_failures)

    def fail_write(*args, **kwargs):
        raise sqlite3.OperationalError("synthetic write failure")

    with monkeypatch.context() as patch:
        patch.setattr(engine._store, "write_metadata_json", fail_write)
        LCMEngine._record_rotation_predecessor(engine, FINALIZED, OLDEST)
    assert engine._rotation_lineage_unrecorded == {FINALIZED}
    assert process_failures == {(str(engine._store.db_path.resolve()), FINALIZED)}
    assert engine._store.read_metadata_json(LCMEngine._rotation_predecessor_metadata_key(FINALIZED)) is None
    return engine, process_failures


@pytest.mark.parametrize("markers", ["both", "engine", "process"])
def test_g12_known_failed_predecessor_write_makes_day_uncertain(failed_predecessor_write, markers):
    engine, process_failures = failed_predecessor_write
    if markers == "engine":
        process_failures.clear()
    if markers == "process":
        engine._rotation_lineage_unrecorded.clear()

    result = json.loads(_payload(engine, WINDOWS[0]))
    assert any(_contains([entry], D2) and entry["reason"] == "uncertain"
               for entry in result["unknown_ranges"])
    assert not _contains(result["empty_ranges"], D2)


def test_g12b_missing_predecessor_after_restart_ends_chain(failed_predecessor_write):
    engine, process_failures = failed_predecessor_write
    engine._rotation_lineage_unrecorded.clear()
    process_failures.clear()

    result = json.loads(_payload(engine, WINDOWS[0]))
    assert _contains(result["empty_ranges"], D2)
    assert not _contains(result["unknown_ranges"], D2)


def test_g12_process_marker_for_another_store_does_not_make_day_uncertain(failed_predecessor_write):
    engine, process_failures = failed_predecessor_write
    engine._rotation_lineage_unrecorded.clear()
    process_failures.clear()
    process_failures.add((str(engine._store.db_path.resolve().with_name("other.db")), FINALIZED))

    result = json.loads(_payload(engine, WINDOWS[0]))
    assert _contains(result["empty_ranges"], D2)
    assert not _contains(result["unknown_ranges"], D2)


def _drop_observed_index(engine):
    with engine._dag.connection as conn:
        conn.execute("DROP INDEX idx_msg_conversation_observed")


def test_g13_missing_observed_index_checks_guard_days_exactly(reader):
    engine, append = reader
    row = append(D5, D2)
    _drop_observed_index(engine)
    conn = engine._dag.connection
    engine._config.event_time_dates = False
    base = json.loads(_payload(engine, WINDOWS[0]))
    assert _contains(base["empty_ranges"], D2)
    engine._config.event_time_dates = True
    statements = []
    conn.set_trace_callback(statements.append)
    try:
        result = json.loads(_payload(engine, WINDOWS[0]))
    finally:
        conn.set_trace_callback(None)
    _handles(result, D5, row)
    assert _section(result, D5) == _section(base, D5)
    _handles(result, D2, row)
    assert _contains(result["empty_ranges"], D3)
    assert result["unknown_ranges"] == []
    assert sum("sqlite_master" in sql and "idx_msg_conversation_observed" in sql
               for sql in statements) == 1
    assert not day_sources.has_event_time_index(conn)


@pytest.mark.parametrize("period", WINDOWS)
def test_g14_replay_without_observed_index_returns_all_three_days(reader, period):
    ids = _replay(reader)
    engine, _ = reader
    _drop_observed_index(engine)
    result = json.loads(_payload(engine, period))
    for day, store_id in ids.items():
        _handles(result, day, store_id)
        assert _section(result, day)["uncovered"]["newest_timestamp"] == D5.timestamp()
    assert result["unknown_ranges"] == []


@pytest.mark.parametrize("shape", _LIVE_SHAPES)
def test_g15_live_without_observed_index_keeps_base_bytes(reader, shape):
    _live(reader, _LIVE_SHAPES[shape])
    engine, _ = reader
    _drop_observed_index(engine)
    _assert_base_bytes(engine, shape)
    if shape != "covered-chain":
        assert _contains(json.loads(_payload(engine, WINDOWS[0]))["empty_ranges"],
                         D3 + timedelta(days=1))


def _fallback_scans(statements):
    return [sql for sql in statements if "SELECT" in sql and "FROM messages" in sql
            and "observed_at" in sql and "timestamp >=" in sql and "timestamp <" not in sql]


def test_g16_missing_index_scans_each_session_once_for_the_window(reader):
    engine, _ = reader
    row = _rotation(reader)
    _drop_observed_index(engine)
    statements = []
    conn = engine._dag.connection
    conn.set_trace_callback(statements.append)
    try:
        result = json.loads(_payload(engine, WINDOWS[1]))
    finally:
        conn.set_trace_callback(None)
    scans = _fallback_scans(statements)
    assert len(scans) == 3, scans
    for session in (CURRENT, FINALIZED, OLDEST):
        assert sum(f"session_id = '{session}'" in sql for sql in scans) == 1, scans
    for sql in scans:
        plan = [step[3] for step in conn.execute("EXPLAIN QUERY PLAN " + sql)]
        assert any("SEARCH" in step and "idx_msg_session_ts" in step for step in plan), plan
        assert not any("SCAN" in step and "messages" in step for step in plan), plan
    _handles(result, D2, row)
    assert _contains(result["empty_ranges"], D3)


def test_fallback_keeps_the_first_days_exact_300_second_boundary(reader):
    engine, append = reader
    midnight = D1.replace(hour=0)
    row = append(midnight - timedelta(seconds=300), midnight)
    append(midnight - timedelta(seconds=301), midnight)
    append(D5, D5)
    _drop_observed_index(engine)
    result = json.loads(_payload(engine, WINDOWS[0]))
    _handles(result, D1, row)


def test_fallback_day_is_uncertain_if_the_scan_spends_the_deadline(reader, monkeypatch):
    engine, append = reader
    row = append(D5, D2)
    _drop_observed_index(engine)
    execute = recent._RecentDayQueries.execute
    clock = 0.0
    monkeypatch.setattr(recent, "monotonic", lambda: clock)

    def expire_after_scan(self, sql, params=()):
        nonlocal clock
        cursor = execute(self, sql, params)
        if _fallback_scans([sql]):
            clock = 1.0
        return cursor

    monkeypatch.setattr(recent._RecentDayQueries, "execute", expire_after_scan)
    result = json.loads(_payload(engine, WINDOWS[0]))
    assert clock == 1.0
    _handles(result, D5, row)
    assert not _contains(result["empty_ranges"], D2)
    assert any(_contains([entry], D2) and entry["reason"] == "uncertain"
               for entry in result["unknown_ranges"])


@pytest.mark.parametrize("prefix", ["", "m."])
def test_r2_event_time_expression_keeps_base_sql(prefix):
    assert store._message_event_time_sql(prefix, enabled=True) == (
        f"CASE WHEN {prefix}observed_at IS NOT NULL AND {prefix}observed_at >= 946684800 "
        f"AND {prefix}observed_at <= {prefix}timestamp + 300 "
        f"THEN {prefix}observed_at ELSE {prefix}timestamp END"
    )
    assert store._message_event_time_sql(prefix, enabled=True, has_observed_at=False) == f"{prefix}timestamp"


def test_g7_g8_indexed_arms_partition_rows_in_write_order(reader, monkeypatch):
    engine, append = reader
    engine._store._ensure_identity_anchor_schema()
    own = append(D5, D2)
    blank = append(D5, D2, conversation="")
    foreign = append(D5, D2, conversation="foreign")
    late = append(D5, D5 + timedelta(seconds=301))
    untimed = append(D5, None)
    unbound = append(D5, D2)
    conn = engine._dag.connection
    with conn:
        conn.execute("UPDATE messages SET conversation_id = NULL WHERE store_id = ?", (unbound,))

    def probe(day):
        lo = day.replace(hour=0).timestamp()
        hi = (day.replace(hour=0) + timedelta(days=1)).timestamp()
        return day_sources.event_day_coverage(
            conn, [CURRENT], lo, hi, frozenset(), sample=16, conversation_id=CONVERSATION,
        )

    statements = []
    conn.set_trace_callback(statements.append)
    try:
        by_day = [probe(day) for day in (D1, D2, D3, D5 - timedelta(days=1), D5)]
    finally:
        conn.set_trace_callback(None)
    assert [day.uncovered for day in by_day] == [
        (), ((blank, D5.timestamp()), (own, D5.timestamp())), (), (),
        ((unbound, D5.timestamp()), (untimed, D5.timestamp()),
         (late, D5.timestamp()), (foreign, D5.timestamp())),
    ]
    assert all(day.proof == "exact" for day in by_day)
    plans = {
        row[3]
        for sql in set(statements) if "observed_at" in sql and "FROM messages" in sql
        for row in conn.execute("EXPLAIN QUERY PLAN " + sql)
    }
    for index in ("idx_msg_conversation_observed", "idx_msg_session_ts"):
        assert any("SEARCH" in step and index in step for step in plans), plans
    assert not any("SCAN" in step and "messages" in step for step in plans), plans

    monkeypatch.setattr(day_sources, "_EXACT_MESSAGES_PER_SESSION", 1)
    sampled = probe(D5)
    assert sampled.proof == "sampled"
    assert sampled.uncovered == by_day[-1].uncovered

@pytest.mark.parametrize("exact_budget", [50_000, 3])
def test_g7_g8_batch_matches_per_session_coverage(reader, monkeypatch, exact_budget):
    engine, append = reader
    engine._store._ensure_identity_anchor_schema()
    for session in (CURRENT, FINALIZED):
        append(D5, D2, session=session)
        append(D5, D2, session=session, conversation="")
        append(D5, D2, session=session, conversation="foreign")
        append(D5, None, session=session)
        append(D5 + timedelta(seconds=1), D5, session=session)
    append(D5, D2, session=OLDEST)
    conn = engine._dag.connection
    sessions = (CURRENT, FINALIZED)
    monkeypatch.setattr(day_sources, "_EXACT_MESSAGES_PER_SESSION", 2)
    monkeypatch.setattr(day_sources, "_EXACT_MESSAGES_PER_CALL", exact_budget)

    def cover(sessions, day):
        lo = day.replace(hour=0).timestamp()
        return day_sources.event_day_coverage(
            conn, sessions, lo, lo + 86_400, frozenset({1, 5}),
            sample=1, conversation_id=CONVERSATION,
        )

    with day_sources.day_coverage_budget():
        per_session = [[cover([session], day) for session in sessions] for day in (D2, D5)]
        remaining = day_sources._remaining_event_messages.get()
        assert day_sources._remaining_exact_messages.get() == exact_budget
    statements = []
    conn.set_trace_callback(statements.append)
    try:
        with day_sources.day_coverage_budget():
            batched = [cover(sessions, day) for day in (D2, D5)]
            assert day_sources._remaining_event_messages.get() == remaining
    finally:
        conn.set_trace_callback(None)
    for combined, individual in zip(batched, per_session):
        assert combined.sessions_with_messages == set().union(*(row.sessions_with_messages for row in individual))
        assert combined.uncovered == tuple(sorted(
            (pair for row in individual for pair in row.uncovered),
            key=lambda pair: (pair[1], pair[0]), reverse=True,
        ))
        assert combined.proof == ("sampled" if any(row.proof == "sampled" for row in individual) else "exact")

    selects = [sql for sql in statements if "observed_at" in sql and "FROM messages" in sql]
    assert len(selects) == 4  # One existence check and one fetch per hit day.
    for sql in selects:
        plan = [step[3] for step in conn.execute("EXPLAIN QUERY PLAN " + sql)]
        assert any("SEARCH" in step and "idx_msg_conversation_observed" in step for step in plan), plan
        assert any("SEARCH" in step and "idx_msg_session_ts" in step for step in plan), plan
        assert not any("SCAN" in step and "messages" in step for step in plan), plan
