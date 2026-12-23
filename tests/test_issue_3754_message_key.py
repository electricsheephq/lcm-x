"""Read-only message-key lookup through the engine API."""

import hashlib
import json
import logging
import sqlite3
import time
from contextlib import closing

import pytest

from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.message_key import _QUERY
from hermes_lcm.store_owner import STAMP_KEY, StoreOwnerRefused
from tests.test_issue_1931_delegate_children import DELEGATE, host as host
from tests.test_issue_2482_interrupted_child import HostChild

SESSION = "session"
STAMP = 1_800_000_000_123
USER = {"role": "user", "content": "Question"}
REPLY = {"role": "assistant", "content": "Answer"}


def key(message=USER, *, session=SESSION, stamp=STAMP, direction="b"):
    content = message["content"]
    if content is None:
        content = ""
    if not isinstance(content, str):
        content = json.dumps(content, ensure_ascii=False, sort_keys=True)
    digest = hashlib.sha256(f"{message['role']}\n{content}".encode()).hexdigest()[:12]
    return f"hermes:{session}:{digest}:{stamp}:{direction}"


@pytest.fixture
def make_engine(tmp_path):
    engines = []

    def make(path=None):
        db = path if path is not None else tmp_path / "store" / "lcm.db"
        engine = LCMEngine(config=LCMConfig(database_path=str(db)), hermes_home=str(tmp_path / "home"))
        engines.append(engine)
        return engine, db

    yield make
    for engine in reversed(engines):
        engine.shutdown()


def ingest(engine, db, messages):
    engine.on_session_start(SESSION, platform="cli")
    engine.ingest(messages)
    with closing(sqlite3.connect(db)) as conn:
        return conn.execute(
            "SELECT store_id, timestamp FROM messages WHERE session_id = ? ORDER BY store_id",
            (SESSION,),
        ).fetchall()


def quiet_copy(db, target):
    """An open WAL connection to a copy of ``db`` that no engine, and so no background work, ever touches."""
    held = sqlite3.connect(target)
    with closing(sqlite3.connect(db)) as source:
        source.backup(held)
    assert held.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
    with held:
        held.execute("INSERT INTO messages (session_id, role, content, timestamp) VALUES ('other', 'user', 'x', 0)")
    return held


def test_one_turn(make_engine):
    engine, db = make_engine()
    before = time.time_ns() // 1_000_000
    (user_id, _), (reply_id, _) = ingest(engine, db, [USER, REPLY])
    after = time.time_ns() // 1_000_000
    assert engine.resolve_message_key(key(stamp=before)) == f"lcm:{user_id}"
    assert engine.resolve_message_key(key(REPLY, stamp=after, direction="a")) == f"lcm:{reply_id}"


def test_repeated_ok_uses_the_stamped_direction(make_engine):
    engine, db = make_engine()
    ok = {"role": "user", "content": "ok"}
    (first, _), _, (second, _) = ingest(engine, db, [ok, REPLY, ok])
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("UPDATE messages SET timestamp = ? WHERE store_id = ?", (STAMP / 1000, first))
        conn.execute("UPDATE messages SET timestamp = ? WHERE store_id = ?", (STAMP / 1000 + 60, second))
    assert engine.resolve_message_key(key(ok, stamp=STAMP + 30_000)) == f"lcm:{second}"
    assert engine.resolve_message_key(key(ok, stamp=STAMP + 30_000, direction="a")) == f"lcm:{first}"
    assert engine.resolve_message_key(key(ok, stamp=STAMP)) == f"lcm:{first}"
    assert engine.resolve_message_key(key(ok, stamp=STAMP + 60_000, direction="a")) == f"lcm:{second}"
    assert engine.resolve_message_key(key(ok, stamp=STAMP + 90_000)) is None
    assert engine.resolve_message_key(key(ok, stamp=STAMP - 30_000, direction="a")) is None


@pytest.mark.parametrize(
    ("direction", "offset_ms", "found"),
    [
        ("b", -5000, True), ("b", -5001, False), ("b", 86_400_000, True), ("b", 86_400_001, False),
        ("a", 5000, True), ("a", 5001, False), ("a", -86_400_000, True), ("a", -86_400_001, False),
        ("b", 0.25, True), ("a", -0.25, True),
    ],
)
def test_inclusive_timestamp_window(make_engine, direction, offset_ms, found):
    engine, db = make_engine()
    [(store_id, _)] = ingest(engine, db, [USER])
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("UPDATE messages SET timestamp = ?", ((STAMP + offset_ms) / 1000,))
    expected = f"lcm:{store_id}" if found else None
    assert engine.resolve_message_key(key(direction=direction)) == expected


def test_stored_copy_and_timestamp_tie(make_engine):
    engine, db = make_engine()
    (first, _), _, (copy, _) = ingest(engine, db, [USER, REPLY, USER])
    with closing(sqlite3.connect(db)) as conn:
        for copy_offset_ms in (1000, 0):
            with conn:
                conn.execute("UPDATE messages SET timestamp = ? WHERE store_id = ?", (STAMP / 1000, first))
                conn.execute(
                    "UPDATE messages SET timestamp = ? WHERE store_id = ?", ((STAMP + copy_offset_ms) / 1000, copy)
                )
            assert engine.resolve_message_key(key()) == f"lcm:{first}"
            assert engine.resolve_message_key(key(direction="a")) == f"lcm:{copy}"


def test_delegated_child_exact_session(host):
    load, clone = host
    ctx, _ = load()
    parent = clone(ctx)
    parent.on_session_start("parent", platform="cli")
    child = HostChild("agent:child:1", **DELEGATE)
    child.spawn(ctx)
    child_engine = clone(ctx)
    child.start(child_engine)
    child.turn(ctx, [USER, REPLY], child_engine)
    [row, _] = parent._store.get_session_messages(child.session_id)
    stamp = time.time_ns() // 1_000_000
    assert parent.resolve_message_key(key(session=child.session_id, stamp=stamp, direction="a")) == f"lcm:{row['store_id']}"
    assert parent.resolve_message_key(key(session="parent", stamp=stamp, direction="a")) is None
    assert parent.resolve_message_key(key(session="agent:child:2", stamp=stamp, direction="a")) is None


def test_structured_and_null_content(make_engine):
    engine, db = make_engine()
    image = {"role": "user", "content": [
        {"type": "text", "text": "Café 👋"},
        {"type": "image_url", "image_url": {"url": "https://example.test/a.png"}},
    ]}
    call = {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}},
    ]}
    result = {"role": "tool", "tool_call_id": "c1", "content": "result"}
    (image_id, _), (call_id, _), (result_id, _) = ingest(engine, db, [image, call, result])
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("SELECT content FROM messages WHERE store_id = ?", (call_id,)).fetchone() == (None,)
    stamp = time.time_ns() // 1_000_000
    for message, store_id in [(image, image_id), (call, call_id), (result, result_id)]:
        assert engine.resolve_message_key(key(message, stamp=stamp, direction="a")) == f"lcm:{store_id}"


def test_bad_keys(make_engine, monkeypatch):
    engine, _ = make_engine()
    broken = [
        None, 123, b"hermes:session:aabbccddeeff:1:b", "", "x" * 1_000_000,
        "other:session:aabbccddeeff:1:b", "hermes:session", "hermes::aabbccddeeff:1:b",
        "hermes:session:AABBCCDDEEFF:1:b", "hermes:session:aabbccddeefg:1:b",
        "hermes:session:aabbccddeef:1:b", "hermes:session:aabbccddeeff:1:x",
        "hermes:session:aabbccddeeff:-1:b", "hermes:session:aabbccddeeff:99e10:b",
        "hermes:session:aabbccddeeff:999999999999999:b", "hermes:session:aabbccddeeff:١:b",
        key(session="x" * 1_000_000),
    ]

    def unexpected_open(*args, **kwargs):
        pytest.fail("invalid keys must not open the database")

    monkeypatch.setattr("hermes_lcm.message_key.open_readonly_connection", unexpected_open)
    for value in broken:
        assert engine.resolve_message_key(value) is None


def test_never_opened_store_creates_nothing(make_engine):
    engine, db = make_engine()
    assert not db.parent.exists()
    assert engine.resolve_message_key(key()) is None
    assert not db.parent.exists()
    assert "_store" not in vars(engine)


def test_open_store_contents_and_files_are_unchanged(make_engine, tmp_path):
    writer, db = make_engine()
    [(store_id, _)] = ingest(writer, db, [USER])
    copy = tmp_path / "copy" / "lcm.db"
    copy.parent.mkdir()
    reader, _ = make_engine(copy)
    with closing(quiet_copy(db, copy)):
        wal = copy.with_suffix(".db-wal")
        before = copy.read_bytes(), wal.read_bytes(), set(copy.parent.iterdir())
        assert reader.resolve_message_key(key(stamp=time.time_ns() // 1_000_000, direction="a")) == f"lcm:{store_id}"
        assert (copy.read_bytes(), wal.read_bytes(), set(copy.parent.iterdir())) == before
    assert "_store" not in vars(reader)


def test_store_reached_through_a_link(make_engine, tmp_path):
    writer, db = make_engine()
    [(store_id, _)] = ingest(writer, db, [USER])
    link = tmp_path / "linked" / "lcm.db"
    link.parent.mkdir()
    link.symlink_to(db)
    reader, _ = make_engine(link)
    assert reader.resolve_message_key(key(stamp=time.time_ns() // 1_000_000, direction="a")) == f"lcm:{store_id}"
    assert set(link.parent.iterdir()) == {link}


def test_stopped_wal_creates_no_sidecars(make_engine, tmp_path):
    writer, db = make_engine()
    ingest(writer, db, [USER])
    copy = tmp_path / "copy" / "lcm.db"
    copy.parent.mkdir()
    reader, _ = make_engine(copy)
    quiet_copy(db, copy).close()  # the last writer closes: SQLite removes both sidecars
    assert copy.read_bytes()[18:20] == b"\x02\x02"
    assert set(copy.parent.iterdir()) == {copy}
    before = copy.read_bytes()
    assert reader.resolve_message_key(key(stamp=time.time_ns() // 1_000_000, direction="a")) is None
    assert set(copy.parent.iterdir()) == {copy} and copy.read_bytes() == before


def test_read_during_write_and_after_shutdown(make_engine):
    writer, db = make_engine()
    reader, _ = make_engine(db)
    [(store_id, _)] = ingest(writer, db, [USER])
    lookup = key(stamp=time.time_ns() // 1_000_000, direction="a")
    with closing(sqlite3.connect(db)) as lock:
        lock.execute("BEGIN IMMEDIATE")
        lock.execute("UPDATE messages SET content = 'uncommitted'")
        assert reader.resolve_message_key(lookup) == f"lcm:{store_id}"
        lock.rollback()
        # The independent connection keeps the WAL store live through engine shutdown.
        writer.shutdown()
        assert writer.resolve_message_key(lookup) == f"lcm:{store_id}"


@pytest.mark.parametrize(
    ("stamp", "shared", "found"), [("other-profile", False, False), ("other-profile", True, True), (None, False, True)]
)
def test_another_profiles_store_is_refused_before_the_engine_opens(tmp_path, stamp, shared, found):
    """The engine's own open and the lookup agree, whichever runs first."""
    db = tmp_path / "other" / "lcm.db"
    writer = LCMEngine(config=LCMConfig(database_path=str(db)), hermes_home=str(tmp_path / "other"))
    [(store_id, _)] = ingest(writer, db, [USER])
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("DELETE FROM metadata WHERE key = ?", (STAMP_KEY,))
        if stamp:
            conn.execute("INSERT INTO metadata (key, value) VALUES (?, ?)", (STAMP_KEY, stamp))
    reader = LCMEngine(
        config=LCMConfig(database_path=str(db), allow_shared_database=shared), hermes_home=str(tmp_path / "home"))
    try:
        lookup = key(stamp=time.time_ns() // 1_000_000, direction="a")
        expected = f"lcm:{store_id}" if found else None
        assert reader.resolve_message_key(lookup) == expected
        assert "_store" not in vars(reader)
        if found:
            assert reader._store.db_path == db
        else:
            with pytest.raises(StoreOwnerRefused):
                reader._store
        assert reader.resolve_message_key(lookup) == expected
    finally:
        reader.shutdown()
        writer.shutdown()


def test_old_schema_returns_none(make_engine):
    engine, db = make_engine()
    db.parent.mkdir()
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("CREATE TABLE messages (content TEXT)")
    assert engine.resolve_message_key(key()) is None


@pytest.mark.parametrize("nonmatching", [4999, 5001])
def test_row_limit_and_index(make_engine, nonmatching, caplog):
    engine, db = make_engine()
    [(store_id, _)] = ingest(engine, db, [USER])
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("UPDATE messages SET timestamp = ?", (STAMP / 1000,))
        conn.executemany(
            "INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, 'user', 'noise', ?)",
            [(SESSION, STAMP / 1000 - 1)] * nonmatching,
        )
        for order in ("ASC", "DESC"):
            plan = conn.execute(
                "EXPLAIN QUERY PLAN " + _QUERY.format(order=order),
                (SESSION, STAMP / 1000 - 5, STAMP / 1000 + 86400, 5000),
            ).fetchall()
            assert any("idx_msg_session_ts" in row[3] for row in plan)
            assert all("TEMP B-TREE" not in row[3] for row in plan)
    with caplog.at_level(logging.DEBUG, logger="hermes_lcm.message_key"):
        assert engine.resolve_message_key(key()) == (f"lcm:{store_id}" if nonmatching == 4999 else None)
    lookup_logs = [r.getMessage() for r in caplog.records if r.name == "hermes_lcm.message_key"]
    assert lookup_logs == (["Message key lookup reached its row limit"] if nonmatching == 5001 else [])
