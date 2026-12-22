"""#3688: follow a recent section's own transcript continuation on generated stores."""

import json
import sqlite3
from contextlib import ExitStack, closing
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from hermes_lcm import day_sources, recent, tools
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryDAG, SummaryNode
from hermes_lcm.head_copy import known_head_copy_parts
from hermes_lcm.lifecycle_state import LifecycleStateStore
from hermes_lcm.readonly_store import ReadOnlyMessageStore
from hermes_lcm.rollup_periods import RollupCalendar
from hermes_lcm.rollup_store import RollupStore
from hermes_lcm.store import MessageStore

DAY = datetime(2026, 7, 15, tzinfo=timezone.utc)
NOW = DAY + timedelta(days=1, hours=18)
CURRENT, FINALIZED, CONVERSATION = "current", "finalized", "conversation"


@pytest.fixture
def reader(tmp_path, monkeypatch):
    class FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return NOW.astimezone(tz) if tz else NOW.replace(tzinfo=None)

    monkeypatch.setattr(recent, "datetime", FrozenDateTime)
    monkeypatch.setattr(recent, "monotonic", lambda: 0.0)
    path = tmp_path / "recent.db"
    with ExitStack() as stack:
        engine = SimpleNamespace(
            _store=stack.enter_context(closing(MessageStore(path))),
            _dag=stack.enter_context(closing(SummaryDAG(path))),
            _lifecycle=stack.enter_context(closing(LifecycleStateStore(path))),
            _config=LCMConfig(database_path=str(path), temporal_rollups_enabled=True),
            current_session_id=CURRENT, current_conversation_id=CONVERSATION,
        )
        engine._store._ensure_identity_anchor_schema()
        with engine._lifecycle.connection as conn:
            conn.execute(
                "INSERT INTO lcm_lifecycle_state "
                "(conversation_id, current_session_id, last_finalized_session_id) VALUES (?, ?, ?)",
                (CONVERSATION, CURRENT, FINALIZED),
            )
        rollups = stack.enter_context(closing(RollupStore(path)))
        yield engine, rollups


def append(engine, written, observed=None, *, session=CURRENT, content="synthetic message"):
    with patch("hermes_lcm.store.time.time", return_value=written.timestamp()):
        return engine._store.append(session, {
            "role": "user", "content": content,
            "timestamp": (observed or written).timestamp(),
        }, conversation_id=CONVERSATION)


def read(engine, period="date:2026-07-15", **kwargs):
    payload = tools.lcm_recent({"period": period, **kwargs}, engine=engine)
    result = json.loads(payload)
    assert len(payload) <= result["char_limit"]
    return payload, result


def section(result, label="date:2026-07-15"):
    return next(s for s in result["sections"] if s.get("period") == label)


def follow(engine, block):
    assert block["reason"] == "more_messages"
    ids, pages = set(), 0
    for entry in block["load_rest"]:
        assert entry["tool"] == "lcm_load_session"
        args = {key: entry[key] for key in ("session_id", "time_from", "time_to")}
        while True:
            result = json.loads(tools.lcm_load_session({**args, "limit": 200}, engine=engine))
            assert "error" not in result, result
            page = {row["store_id"] for row in result["messages"]}
            assert not page & ids
            ids.update(page)
            pages += 1
            if result["next_cursor"] is None:
                break
            args["after_store_id"] = result["next_cursor"]
    return ids, pages


@pytest.mark.parametrize("count,offset,limit", [(20, 0, 10), (20, 0, 200), (20, 1, 200), (250, 0, 10)])
def test_day_and_pagination(reader, count, offset, limit):
    engine, _ = reader
    day = DAY + timedelta(days=offset)
    ids = {append(engine, day + timedelta(seconds=n)) for n in range(count)}
    _, result = read(engine, f"date:{day.date()}", limit=limit)
    block = section(result, f"date:{day.date()}")["uncovered"]
    assert block["count"] == count
    assert follow(engine, block) == (ids, (count + 199) // 200)
    if count == 20 and offset == 0 and limit == 10:
        assert block == {
            "store_ids": [20, 19, 18], "newest_timestamp": DAY.timestamp() + 19,
            "count": 20, "oldest_timestamp": DAY.timestamp(), "reason": "more_messages",
            "load_rest": [{"tool": "lcm_load_session", "session_id": CURRENT,
                           "time_from": int(DAY.timestamp()), "time_to": int(DAY.timestamp()) + 19}],
        }


@pytest.mark.parametrize("count", [2, 6])
def test_sessions(reader, count):
    engine, _ = reader
    sessions = [CURRENT, FINALIZED, *[f"predecessor-{i}" for i in range(count - 2)]]
    for child, parent in zip(sessions, sessions[1:]):
        engine._store.write_metadata_json([f"rotation_predecessor_session:{child}"], json.dumps(parent))
    ids = {}
    for i, session_id in enumerate(sessions):
        # Predecessors participate via the existing mixed-day replay guard.
        written = DAY + timedelta(days=int(i >= 2), hours=1, seconds=i)
        ids[session_id] = {append(engine, written + timedelta(seconds=n), DAY + timedelta(seconds=i),
                                  session=session_id) for n in range(4)}
    _, result = read(engine)
    block = section(result)["uncovered"]
    ordered = list(reversed(sessions))[:4]
    assert [entry["session_id"] for entry in block["load_rest"]] == ordered
    assert block.get("load_rest_more_sessions", 0) == max(0, count - 4)
    assert follow(engine, block)[0] == set().union(*(ids[s] for s in ordered))


@pytest.mark.parametrize("event_time_dates", [True, False])
@pytest.mark.parametrize("zone", [None, "Asia/Bangkok"])
def test_two_clocks(reader, event_time_dates, zone):
    engine, _ = reader
    engine._config.event_time_dates = engine._store._event_time_dates = event_time_dates
    if zone:
        engine._config.local_days = True
        engine._config.summary_time_zone = zone
        with engine._store.connection as conn:
            conn.execute("INSERT OR REPLACE INTO metadata(key,value) VALUES ('rollup_time_zone',?)", (zone,))
    start, end = RollupCalendar.from_config(engine._config).bounds("day", DAY.date())
    writes = [start + timedelta(seconds=2), start + timedelta(seconds=100),
              start + timedelta(hours=2), end - timedelta(seconds=2)]
    observations = [start - timedelta(seconds=3), start + timedelta(seconds=99),
                    start + timedelta(hours=2), end + timedelta(seconds=3)]
    ids = {append(engine, written, observed) for written, observed in zip(writes, observations)}
    replay = append(engine, DAY + timedelta(days=1, hours=1), start + timedelta(hours=3))
    if event_time_dates:
        ids.add(replay)
    _, result = read(engine)
    block = section(result)["uncovered"]
    assert block["count"] == len(ids)
    entry, = block["load_rest"]
    assert entry["time_from"] == int((observations[0] if event_time_dates else writes[0]).timestamp())
    assert entry["time_to"] == int((observations[-1] if event_time_dates else writes[-1]).timestamp())
    assert follow(engine, block)[0] == ids


def test_fractional_seconds(reader):
    engine, _ = reader
    stamps = [DAY + timedelta(seconds=i, microseconds=125_000) for i in range(4)]
    ids = {append(engine, stamp) for stamp in stamps}
    _, result = read(engine)
    block = section(result)["uncovered"]
    entry, = block["load_rest"]
    assert entry["time_from"] == int(DAY.timestamp())
    assert entry["time_to"] == int(DAY.timestamp()) + 4
    assert follow(engine, block)[0] == ids


def test_sampled_day_reaches_oldest(reader, monkeypatch):
    engine, _ = reader
    monkeypatch.setattr(day_sources, "_EXACT_MESSAGES_PER_SESSION", 5)
    ids = {append(engine, DAY + timedelta(seconds=i)) for i in range(25)}
    _, result = read(engine)
    day = section(result)
    assert day["coverage_proof"] == "sampled"
    block = day["uncovered"]
    entry, = block["load_rest"]
    assert entry["partial"] is True
    assert entry["time_from"] == DAY.timestamp()
    assert entry["time_to"] == (DAY + timedelta(days=1)).timestamp()
    assert ids <= follow(engine, block)[0]


def test_legacy_observation_column(reader):
    engine, _ = reader
    messages = engine._store
    ids = {append(engine, DAY + timedelta(seconds=i), DAY - timedelta(days=1)) for i in range(5)}
    with messages.connection as conn:
        conn.execute("DROP INDEX IF EXISTS idx_msg_session_event")
        conn.execute("DROP INDEX IF EXISTS idx_msg_conversation_observed")
        conn.execute("ALTER TABLE messages DROP COLUMN observed_at")
    path = messages.db_path
    with closing(ReadOnlyMessageStore(
        path, sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True), config=engine._config,
        hermes_home=str(path.parent), stem_usable=False,
    )) as store:
        engine._store = store
        _, result = read(engine)
        block = section(result)["uncovered"]
        assert follow(engine, block)[0] == ids


def leaf(engine, when, summary="covered message summary"):
    original = append(engine, when, content="covered message")
    node = engine._dag.add_node(SummaryNode(session_id=CURRENT, summary=summary, token_count=4,
                               source_token_count=4, source_ids=[original], source_type="messages",
                               earliest_at=when.timestamp(), latest_at=when.timestamp(),
                               created_at=when.timestamp(), expand_hint="node link"))
    return original, node


def test_ready_rollup(reader):
    engine, rollups = reader
    _, node = leaf(engine, DAY)
    rollups.drain_invalidations()
    token = rollups.upsert_building("day", str(DAY.date()), CURRENT)
    assert rollups.mark_ready(token, "ready rollup", 4, [node], "fingerprint")
    ids = {append(engine, DAY + timedelta(hours=1, seconds=i)) for i in range(6)}
    _, result = read(engine)
    day = section(result)
    assert day["source"] == "rollup"
    assert follow(engine, day["uncovered"])[0] == ids


def test_fitting_keeps_sections_and_load_rest_before_text(reader, monkeypatch):
    engine, _ = reader
    for offset in range(48):
        day = DAY - timedelta(days=offset)
        leaf(engine, day, "long summary " * 1800)
        for i in range(4):
            append(engine, day + timedelta(seconds=i + 1))
    payload, result = read(engine, "60d", limit=200)
    assert any(s.get("uncovered", {}).get("load_rest") for s in result["sections"])
    with monkeypatch.context() as m:
        m.setattr(recent, "_recent_load_rest", lambda *a: None)
        base_payload, base = read(engine, "60d", limit=200)
    assert len(payload) <= result["char_limit"] and len(base_payload) <= base["char_limit"]
    assert [s["period"] for s in result["sections"]] == [s["period"] for s in base["sections"]]
    assert result.get("more_days") == base.get("more_days")
    assert result["returned_sections"] == base["returned_sections"]
    assert result["truncated"] == base["truncated"]


@pytest.mark.parametrize("failure", ["schema", "deadline"])
def test_fail_soft_and_small_block(reader, monkeypatch, failure):
    engine, _ = reader
    for i in range(3):
        append(engine, DAY + timedelta(seconds=i))
    small_bytes, small = read(engine)
    assert set(section(small)["uncovered"]) == {"count", "newest_timestamp", "oldest_timestamp", "store_ids"}
    for i in range(3, 5):
        append(engine, DAY + timedelta(seconds=i))
    _, normal = read(engine)
    block = section(normal)["uncovered"]
    assert block.pop("reason") == "more_messages"
    assert block.pop("load_rest")
    original = recent._load_rest_rows

    with monkeypatch.context() as m:
        def fail(conn, *args):
            if failure == "schema":
                raise sqlite3.OperationalError("no such column: session_id")
            rows = original(conn, *args)
            m.setattr(recent, "monotonic", lambda: 1.0)
            return rows

        m.setattr(recent, "_load_rest_rows", fail)
        payload, _ = read(engine)
    assert payload == json.dumps(normal, ensure_ascii=False)
    # The small block is independent of any lookup or reason field.
    with engine._store.connection as conn:
        conn.execute("DELETE FROM messages WHERE store_id > 3")
    assert read(engine)[0] == small_bytes


def test_known_head_copy_original_is_reachable(reader):
    engine, _ = reader
    _, node = leaf(engine, DAY)
    observed = DAY + timedelta(seconds=1)
    original = append(engine, observed, content="original next turn")
    text = f"[Recent Summary (d0, node {node})]\ncovered message summary\n[Expand for details: node link]"
    copy_id = append(engine, DAY + timedelta(seconds=2), observed, content=text + "\n\noriginal next turn")
    with engine._store.connection as conn:
        conn.execute("INSERT INTO message_relations(store_id,kind) VALUES (?,'generated_unproven')", (copy_id,))
    assert known_head_copy_parts(engine._store.connection, engine._store.get(copy_id))[1] == original
    others = {append(engine, DAY + timedelta(seconds=i)) for i in range(3, 6)}
    _, result = read(engine)
    block = section(result)["uncovered"]
    assert block["count"] == 5
    assert follow(engine, block)[0] == others | {original}
