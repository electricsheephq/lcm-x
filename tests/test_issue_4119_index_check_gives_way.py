"""#4119: the daily deep check of a word index holds SQLite's write lock. It runs in a quiet time and gives way to every write."""

from contextlib import closing
from contextvars import ContextVar
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading
import time

import pytest

from hermes_lcm import command, command_doctor, command_public, db_bootstrap as bootstrap
from hermes_lcm.dag import build_nodes_fts_spec
from hermes_lcm.store import MessageStore, build_message_fts_spec
from tests.harness import make_engine
from tests.test_connection_recipes import construct

SPEC = build_message_fts_spec()
DEEP = "INSERT INTO messages_fts(messages_fts, rank) VALUES('integrity-check', 1)"
KINDS = ("store", "dag", "lifecycle", "rollup", "vector", "trajectory")


@pytest.fixture(autouse=True)
def default_settings(monkeypatch):
    monkeypatch.delenv(bootstrap.INTEGRITY_CHECK_INTERVAL_ENV, raising=False)
    monkeypatch.delenv(bootstrap.BACKGROUND_INTEGRITY_ENV, raising=False)


def fill(path, rows, words=40):
    construct("dag", Path(path)).close()
    with closing(MessageStore(path)) as store:
        store.connection.executemany(
            "INSERT INTO messages(session_id, source, role, content, timestamp) VALUES('old', 'cli', 'user', ?, 1700000000)",
            ((" ".join(f"w{i * j % 9973}" for j in range(1, words)),) for i in range(rows)))
        store.connection.commit()
    return str(Path(path).resolve())


def marks(path, prefix="fts_integrity"):
    with closing(sqlite3.connect(path)) as conn:
        return dict(conn.execute("SELECT key, value FROM metadata WHERE key LIKE ?", (prefix + "%",)))


def make_due(path, hours=25):
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("UPDATE metadata SET value = ? WHERE key LIKE 'fts_integrity_checked_at:%'", (time.time() - hours * 3600,))
        conn.commit()


def contents(path, like="probe%"):
    with closing(sqlite3.connect(path)) as conn:
        return [row[0] for row in conn.execute("SELECT content FROM messages WHERE content LIKE ? ORDER BY store_id", (like,))]


def as_on_a_large_store(seconds, begun):
    """The deep check of messages_fts, again and again in one transaction: the write lock is held as long as on a large store."""
    real = bootstrap.check_external_content_fts_integrity

    def check(conn, spec):
        if spec.table_name != "messages_fts":
            return real(conn, spec)
        end = time.monotonic() + seconds
        conn.execute("BEGIN IMMEDIATE")
        begun.set()
        try:
            while time.monotonic() < end:
                conn.execute(DEEP)
        except sqlite3.OperationalError as exc:
            return {"status": "unchecked", "detail": str(exc)}
        conn.rollback()
        return real(conn, spec)

    return check


@pytest.fixture
def long_check(monkeypatch):
    def install(seconds=4.0, quiet=0.0, cap=60.0):
        begun = threading.Event()
        monkeypatch.setattr(bootstrap, "check_external_content_fts_integrity", as_on_a_large_store(seconds, begun))
        monkeypatch.setattr(bootstrap, "INTEGRITY_SCAN_QUIET_SECONDS", quiet, raising=False)
        monkeypatch.setattr(bootstrap, "INTEGRITY_SCAN_MAX_SECONDS", cap, raising=False)
        return begun
    return install


def test_the_check_can_be_interrupted_at_any_point_and_leaves_nothing_behind(tmp_path, monkeypatch):
    path = fill(tmp_path / "lcm.db", 6000)
    make_due(path)
    before = marks(path, "fts_integrity_checked")
    began = time.monotonic()
    with closing(sqlite3.connect(path)) as conn:
        assert bootstrap.check_external_content_fts_integrity(conn, SPEC)["status"] == "pass"
    whole, answers = time.monotonic() - began, []
    for damaged in (False, True):
        if damaged:
            with closing(sqlite3.connect(path)) as conn:
                conn.execute("INSERT INTO messages_fts(messages_fts, rowid, content) SELECT 'delete', store_id, content "
                             "FROM messages WHERE store_id = 5999")
                conn.execute("INSERT INTO messages_fts(rowid, content) VALUES(5999, 'something else')")
                conn.commit()
        for step in range(12):
            monkeypatch.setattr(bootstrap, "INTEGRITY_SCAN_MAX_SECONDS", whole * step / 16)
            answers.append(bootstrap._run_background_integrity_scan(path, SPEC, time.time()))
            if answers[-1] == "too long":  # neither a pass nor a failure; and the lock is free at once
                assert marks(path, "fts_integrity_checked") == before and marks(path, "fts_integrity_failed") == {}
                with closing(sqlite3.connect(path, timeout=0)) as conn:
                    conn.execute("BEGIN IMMEDIATE")
            else:
                assert answers[-1] is None
                before = marks(path, "fts_integrity_checked")
                assert bool(marks(path, "fts_integrity_failed")) is damaged
                break
    assert answers.count("too long") >= 8


@pytest.mark.parametrize("quiet", (None, 0.1), ids=("as shipped", "a check between all turns"))
def test_the_start_and_six_turns_never_wait_for_a_due_check(tmp_path, long_check, monkeypatch, quiet):
    path = fill(tmp_path / "lcm.db", 1500)
    make_due(path)
    begun = long_check(quiet=getattr(bootstrap, "INTEGRITY_SCAN_QUIET_SECONDS", 0) if quiet is None else quiet)
    waits = []

    def step(run, *args, **kwargs):
        began = time.monotonic()
        run(*args, **kwargs)
        waits.append(round(time.monotonic() - began, 2))

    began = time.monotonic()
    engine = make_engine(tmp_path, embeddings_enabled=False)
    waits.append(round(time.monotonic() - began, 2))
    view, checks = [], 0
    try:
        step(engine.on_session_start, "chat", platform="cli", conversation_id="chat", context_length=200000)
        for turn in range(6):
            if quiet:
                checks += begun.wait(5)
            view += [{"role": role, "content": f"probe {turn} {role}", "timestamp": 1.79e9 + turn} for role in ("user", "assistant")]
            begun.clear()
            step(engine.ingest, list(view))
        step(engine.on_session_end, "chat", list(view))
    finally:
        engine.shutdown()
    print("waits", waits, "checks that a turn met", checks)
    assert max(waits) < 1.5, waits
    assert contents(path) == [message["content"] for message in view]
    assert not marks(path, "fts_integrity_failed")
    if quiet:
        assert checks >= 3
    else:
        assert not begun.is_set()  # nothing runs at an opening


@pytest.mark.parametrize("kind", KINDS)
def test_a_write_of_every_store_gets_the_lock_in_the_middle_of_a_check(tmp_path, long_check, kind):
    path = fill(tmp_path / "lcm.db", 1500)
    construct(kind, Path(path)).close()
    make_due(path)
    begun, owner = long_check(), construct(kind, Path(path))
    try:
        with closing(sqlite3.connect(path)) as conn:
            assert bootstrap._dispatch_background_integrity_scan(conn, SPEC)
        assert begun.wait(10)
        time.sleep(0.2)
        began = time.monotonic()
        with owner.connection as conn:
            conn.execute("INSERT INTO metadata(key, value) VALUES('probe', 'x')")
        waited = time.monotonic() - began
    finally:
        owner.close()
    print(kind, "waited", round(waited * 1000, 1), "ms")
    assert waited < 2  # milliseconds; the whole check takes four seconds
    assert not marks(path, "fts_integrity_failed") and marks(path, "probe") == {"probe": "x"}


@pytest.mark.parametrize("write", (
    lambda conn: conn.executemany("INSERT INTO metadata(key, value) VALUES(?, 'x')", [("probe",)]),
    lambda conn: conn.executescript("BEGIN IMMEDIATE; INSERT INTO metadata(key, value) VALUES('probe', 'x'); COMMIT;"),
    lambda conn: conn.execute("PRAGMA wal_checkpoint(TRUNCATE)"),
), ids=("executemany", "executescript", "a checkpoint"))
def test_every_way_to_write_ends_a_check(tmp_path, long_check, write):
    path = fill(tmp_path / "lcm.db", 1500)
    make_due(path)
    begun = long_check(quiet=0.2)
    with closing(bootstrap.writer_connection(path)) as conn:
        assert bootstrap._dispatch_background_integrity_scan(conn, SPEC)
        assert begun.wait(10)
        began = time.monotonic()
        write(conn)
        conn.commit()
        assert time.monotonic() - began < 2  # milliseconds; the whole check takes four seconds
        assert not bootstrap._running_integrity_scans
        bootstrap.join_background_integrity_scans(stop=True)
    assert not marks(path, "fts_integrity_failed")


def test_a_check_waits_for_nobody_and_is_not_done_twice(tmp_path, long_check):
    path = fill(tmp_path / "lcm.db", 300)
    make_due(path)
    begun, due = long_check(seconds=0), time.time()
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("BEGIN IMMEDIATE")  # another process writes just now
        began = time.monotonic()
        assert bootstrap._run_background_integrity_scan(path, SPEC, time.time(), None, due) == "busy"
        assert time.monotonic() - began < 5  # 50 ms, on a busy machine a second
        conn.rollback()
        bootstrap._record_integrity_checked(conn, SPEC)  # and its own check of the same index has passed meanwhile
        conn.commit()
    passed = marks(path)
    assert bootstrap._run_background_integrity_scan(path, SPEC, time.time(), None, due) is None
    assert not begun.is_set() and marks(path) == passed


def test_a_writer_waits_for_the_end_of_the_check_but_not_long(tmp_path, long_check):
    path = fill(tmp_path / "lcm.db", 1500)
    make_due(path)
    begun = long_check()
    with closing(bootstrap.writer_connection(path)) as conn:
        assert bootstrap._dispatch_background_integrity_scan(conn, SPEC)
        assert begun.wait(10)
        scan = bootstrap._running_integrity_scans[path]
        began = time.monotonic()
        bootstrap._stop_the_check_for(conn, "INSERT")
        assert scan.give_way.is_set()
        assert scan.over.is_set() or time.monotonic() - began >= 0.1
        bootstrap.join_background_integrity_scans(stop=True)


def test_a_write_that_came_just_before_the_check_goes_first(tmp_path, monkeypatch):
    """It looked for a running check before there was one, so it waits for SQLite's lock while the check claims itself."""
    path, pauses, checks = fill(tmp_path / "lcm.db", 50), [], []
    make_due(path)

    class Scan(bootstrap._RunningScan):
        def __init__(self):
            super().__init__()
            self.give_way.wait = lambda seconds: pauses.append(seconds) or True  # the write comes in this pause

    monkeypatch.setattr(bootstrap, "_RunningScan", Scan)
    monkeypatch.setattr(bootstrap, "check_external_content_fts_integrity", lambda *args: checks.append(args))
    assert bootstrap._run_background_integrity_scan(path, SPEC, time.time()) == "busy"
    assert pauses == [0.05] and checks == []


def test_a_check_that_meets_a_lock_or_a_new_write_is_tried_again(tmp_path, monkeypatch):
    path, order = fill(tmp_path / "lcm.db", 50), []
    make_due(path)
    with monkeypatch.context() as patch:
        patch.setattr(bootstrap, "check_external_content_fts_integrity",
                      lambda *args: {"status": "unchecked", "detail": "database is locked"})
        assert bootstrap._run_background_integrity_scan(path, SPEC, time.time()) == "busy"
    read, run = bootstrap._read_ahead, bootstrap._run_background_integrity_scan

    def read_ahead(*args):
        order.append("read")
        read(*args)
        if len(order) == 1:
            with closing(sqlite3.connect(path)) as conn:  # a message of another process
                conn.execute("INSERT INTO metadata(key, value) VALUES('probe', 'x')")
                conn.commit()

    monkeypatch.setattr(bootstrap, "_read_ahead", read_ahead)
    monkeypatch.setattr(bootstrap, "_run_background_integrity_scan", lambda *args: order.append("check") or run(*args))
    monkeypatch.setattr(bootstrap, "INTEGRITY_SCAN_QUIET_SECONDS", 0.1)
    with closing(sqlite3.connect(path)) as conn:
        assert bootstrap._dispatch_background_integrity_scan(conn, SPEC)
    bootstrap.join_background_integrity_scans(30)
    assert order == ["read", "read", "check"]


def test_reading_ahead_reads_all_three_parts_and_needs_no_lock(tmp_path, monkeypatch):
    path, statements = fill(tmp_path / "lcm.db", 50), []
    connect = bootstrap.writer_connection

    def traced(*args, **kwargs):
        conn = connect(*args, **kwargs)
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(bootstrap, "writer_connection", traced)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        for spec in (SPEC, build_nodes_fts_spec()):
            bootstrap._read_ahead(path, spec, lambda: False)
    reads = [sql for sql in statements if sql.startswith("SELECT sum(length(")]
    assert len(reads) == 6  # SQLite traces no broken statement
    with closing(sqlite3.connect(path)) as conn:  # without a WAL a reader holds up every commit
        assert conn.execute("PRAGMA journal_mode=DELETE").fetchone() == ("delete",)
    bootstrap._read_ahead(path, SPEC, lambda: False)
    assert len([sql for sql in statements if sql.startswith("SELECT sum(length(")]) == 6


@pytest.mark.parametrize("end", ("a stop", "a write of another process"))
def test_reading_ahead_ends_with_a_stop_and_with_the_next_write(tmp_path, monkeypatch, end):
    path, rows, read, checks = fill(tmp_path / "lcm.db", 1500), [], [], []
    make_due(path)
    connect, real = bootstrap.writer_connection, bootstrap._read_ahead

    def disturb():
        if end == "a stop":
            threading.current_thread().lcm_stop.set()
        else:
            with closing(sqlite3.connect(path)) as conn:
                conn.execute("INSERT INTO metadata(key, value) VALUES('probe', 'x')")
                conn.commit()

    def length(value):
        rows.append(1)
        if len(rows) == 300:
            disturb()
        return 1

    def counting(*args, **kwargs):
        conn = connect(*args, **kwargs)
        conn.create_function("length", 1, length)
        return conn

    def read_ahead(*args):
        real(*args)
        read.append(len(rows))
        threading.current_thread().lcm_stop.set()

    monkeypatch.setattr(bootstrap, "writer_connection", counting)
    monkeypatch.setattr(bootstrap, "_read_ahead", read_ahead)
    monkeypatch.setattr(bootstrap, "_run_background_integrity_scan", lambda *args: checks.append(args))
    monkeypatch.setattr(bootstrap, "INTEGRITY_SCAN_QUIET_SECONDS", 0.1)
    with closing(sqlite3.connect(path)) as conn:
        bootstrap._dispatch_background_integrity_scan(conn, SPEC)
    bootstrap.join_background_integrity_scans(60)
    assert 300 <= read[0] < 900 and checks == []  # all three parts have 1,500 rows and more


def test_a_repair_stops_the_checks_of_its_own_store(tmp_path, monkeypatch):
    engine, stopped = make_engine(tmp_path, embeddings_enabled=False), []
    monkeypatch.setattr(command, "join_background_integrity_scans", lambda **options: stopped.append(options))
    try:
        engine.on_session_start("chat", platform="cli", conversation_id="chat", context_length=200000)
        command._doctor_repair_apply_text(engine)
        command._doctor_repair_level3_apply_text(engine)
        assert stopped == [{"stop": True, "only": engine._store.connection}] * 2
    finally:
        monkeypatch.undo()
        engine.shutdown()


def test_reading_does_not_stop_a_check(tmp_path, long_check):
    path = fill(tmp_path / "lcm.db", 1500)
    make_due(path)
    begun = long_check()
    with closing(bootstrap.writer_connection(path)) as conn:
        assert bootstrap._dispatch_background_integrity_scan(conn, SPEC)
        assert begun.wait(10)
        scan = bootstrap._running_integrity_scans[path]
        conn.execute("SELECT count(*) FROM messages").fetchone()
        assert bootstrap.check_external_content_fts_structure(conn, SPEC)["status"] == "pass"  # as /lcm doctor in a chat
        conn.execute("PRAGMA quick_check(1)").fetchone()
        assert not scan.give_way.is_set()
        conn.execute("BEGIN IMMEDIATE")
        assert scan.give_way.is_set()
        conn.rollback()
        bootstrap.join_background_integrity_scans(stop=True)


CHILD = r'''
import importlib, os, sys, threading, time, types
root, path, case, seconds = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
package = types.ModuleType("hermes_lcm"); package.__path__ = [root]; sys.modules["hermes_lcm"] = package; sys.path.insert(0, root)
from hermes_lcm import db_bootstrap as bootstrap
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
import tests.test_issue_4119_index_check_gives_way as t
begun = threading.Event(); go = threading.Event(); check = t.as_on_a_large_store(seconds, begun)
def later(conn, spec):
    go.wait(); return check(conn, spec)
bootstrap.check_external_content_fts_integrity = later
bootstrap.INTEGRITY_SCAN_QUIET_SECONDS, bootstrap.INTEGRITY_SCAN_MAX_SECONDS = (0.6, 1.0) if case == "other" else (0.3, 60)
def view(chat, turns):
    return [{"role": r, "content": f"probe {chat} {i} {r}", "timestamp": 1.79e9 + i} for i in range(turns) for r in ("user", "assistant")]
engine = LCMEngine(config=LCMConfig(database_path=path, embeddings_enabled=False), hermes_home=os.path.dirname(path))
engine.on_session_start("chat-1", platform="cli", conversation_id="chat-1", context_length=200000)
go.set()
assert begun.wait(20)
if case != "other":
    time.sleep(0.8)  # long enough for the check to run again if the start ended it
print("checking", flush=True)
if case == "other":
    sys.stdin.read(1); os._exit(0)
if case != "exit now":
    engine.on_session_end("chat-1", view("one", 2))
if case == "new chat":
    engine.on_session_start("chat-2", platform="cli", conversation_id="chat-2", context_length=200000)
    engine.ingest(view("two", 1))
if case != "exit now":
    engine.shutdown()
print("bye", flush=True)
'''


def child(path, case, seconds=25):
    root = str(Path(__file__).parents[1])
    env = {key: value for key, value in os.environ.items() if not key.startswith("LCM_")}
    process = subprocess.Popen([sys.executable, "-B", "-c", CHILD, root, path, case, str(seconds)], env=env, text=True,
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    limit = threading.Timer(120, process.kill)  # also while we wait for its first line
    limit.daemon = True
    limit.start()
    return process


@pytest.mark.parametrize("case, stored", (("leave", 4), ("new chat", 6), ("exit now", 0)))
def test_leaving_the_chat_and_the_process_during_a_check_loses_nothing(tmp_path, case, stored):
    path = fill(tmp_path / "lcm.db", 1500)
    make_due(path)
    process = child(path, case)
    try:
        assert process.stdout.readline() == "checking\n", process.stderr.read()
        began = time.monotonic()
        _, errors = process.communicate(timeout=60)
        took = time.monotonic() - began
    finally:
        process.kill()
    print(case, "over after", round(took, 2), "s")
    assert process.returncode == 0, errors
    assert len(contents(path)) == len(set(contents(path))) == stored
    assert took < 8
    with closing(MessageStore(path)) as store:  # the next start: usable, and the check is still due
        store.append("after", {"role": "user", "content": "later"})
        assert store.connection.execute("PRAGMA quick_check").fetchone()[0] == "ok"
        assert (path, "messages_fts") in bootstrap._integrity_scan_threads
    assert not marks(path, "fts_integrity_failed")


@pytest.mark.parametrize("state", ("running", "waiting", "behind the check of another store"))
def test_unload_and_repair_end_a_check_at_once(tmp_path, long_check, state):
    path, other = fill(tmp_path / "lcm.db", 1500), fill(tmp_path / "other.db", 1500)
    for end in (lambda: bootstrap.join_background_db_workers_for_paths([path], 5),
                lambda: bootstrap.join_background_integrity_scans(stop=True, only=store.connection)):
        make_due(path)
        make_due(other)
        begun = long_check(seconds=30, quiet=180 if state == "waiting" else 0)
        with closing(MessageStore(other if state.startswith("behind") else path)):
            assert state == "waiting" or begun.wait(10)
            store = MessageStore(path)
            limit = time.monotonic() + 10  # opening it stops a running check, which then begins again
            while state == "running" and path not in bootstrap._running_integrity_scans:
                assert time.monotonic() < limit
                time.sleep(0.01)
            time.sleep(0.2)
            began = time.monotonic()
            assert end() is not False
            assert time.monotonic() - began < 4
            alive = {key[0] for key, thread in bootstrap._integrity_scan_threads.items() if thread.is_alive()}
            assert alive == ({other} if state.startswith("behind") else set())  # the other store's check goes on
            store.close()
        bootstrap.join_background_integrity_scans(stop=True)
        assert not marks(path, "fts_integrity_failed")


def _damage(conn, kind):
    conn.execute("PRAGMA writable_schema=ON")
    page = conn.execute("SELECT id FROM messages_fts_data WHERE length(block) > 1000 ORDER BY id DESC LIMIT 1").fetchone()[0]
    for sql in {
        "a changed row": ("DROP TRIGGER IF EXISTS msg_fts_update", "UPDATE messages SET content = 'something else' WHERE store_id = 5"),
        "a row never indexed": (
            "INSERT INTO messages_fts(messages_fts, rowid, content) SELECT 'delete', store_id, content FROM messages WHERE store_id = 9",
            "INSERT INTO messages_fts(rowid, content) VALUES(9, '')"),
        "a page gone": (f"DELETE FROM messages_fts_data WHERE id = {page}",),
        "wrong bytes": (f"UPDATE messages_fts_data SET block = substr(block,1,300) || x'ffffffff' || substr(block,305) WHERE id = {page}",),
        "a size entry gone": ("DELETE FROM messages_fts_docsize WHERE id = 77",),
    }[kind]:
        conn.execute(sql)
    conn.commit()


@pytest.mark.parametrize("kind", ("a changed row", "a row never indexed", "a page gone", "wrong bytes", "a size entry gone"))
def test_damage_is_found_once_the_check_gets_its_quiet_time(tmp_path, monkeypatch, kind):
    path = fill(tmp_path / "lcm.db", 1500)
    with closing(sqlite3.connect(path)) as conn:
        _damage(conn, kind)
    make_due(path)
    monkeypatch.setattr(bootstrap, "INTEGRITY_SCAN_QUIET_SECONDS", 0.3)
    with closing(sqlite3.connect(path)) as conn:
        assert bootstrap._dispatch_background_integrity_scan(conn, SPEC)
        for _ in range(8):  # no quiet time yet
            conn.execute("INSERT OR REPLACE INTO metadata(key, value) VALUES('probe', ?)", (time.time(),))
            conn.commit()
            time.sleep(0.1)
            assert not marks(path, "fts_integrity_failed")
    bootstrap.join_background_integrity_scans(30)
    assert "fts_integrity_failed:messages_fts" in marks(path)


def test_a_chat_that_never_rests_is_not_told_that_all_is_well(tmp_path, long_check, monkeypatch):
    path = fill(tmp_path / "lcm.db", 50)
    make_due(path, hours=24 * 9)
    begun = long_check(quiet=0.6)
    engine = make_engine(tmp_path, embeddings_enabled=False)
    try:
        engine.on_session_start("chat", platform="cli", conversation_id="chat", context_length=200000)
        for turn in range(15):
            engine.ingest([{"role": "user", "content": f"probe {i}", "timestamp": 1.79e9 + i} for i in range(turn + 1)])
            time.sleep(0.1)
        assert not begun.is_set()
        monkeypatch.setattr(bootstrap, "_last_write", lambda path: object())  # nor while the doctor runs
        in_a_chat = command_public.answer("doctor", "telegram", lambda: command._doctor_text(engine))
        full = command._doctor_text(engine)
        monkeypatch.setattr(command_doctor, "WHOLE_STORE_CHECKS", ContextVar("without the checks of the whole store", default=False))
        assert "the full check of the word index is overdue (messages_fts, nodes_fts)" in command._doctor_text(engine)
        for thread in bootstrap._integrity_scan_threads.values():
            thread.lcm_too_long = True
        too_large = command._doctor_text(engine)
        assert "index_checks: messages_fts 9.0 days ago (too large); nodes_fts 9.0 days ago (too large)" in too_large.splitlines()
        assert "the full check of the word index is overdue" not in too_large  # nothing that waiting would help
        assert "status: action-recommended" in in_a_chat.splitlines()
        assert "index_checks: messages_fts 9.0 days ago (overdue); nodes_fts 9.0 days ago (overdue)" in in_a_chat.splitlines()
        assert "index_checks: messages_fts 9.0 days ago (overdue); nodes_fts 9.0 days ago (overdue)" in full.splitlines()
        assert "the full check of the word index is overdue" not in full  # this answer has just run it
        bootstrap.join_background_integrity_scans(stop=True)
        monkeypatch.undo()
        long_check(seconds=0, quiet=0)
    finally:
        engine.shutdown()
    with closing(MessageStore(path)) as store:
        bootstrap.join_background_integrity_scans(30)
        assert marks(path, "fts_integrity_checked")
        days, late = bootstrap.index_check_ages(store.connection)["messages_fts"]
    assert days < 0.1 and not late


@pytest.mark.parametrize("days, interval, late", ((6.9, None, ""), (8.1, None, "overdue"), (8.1, "48", ""), (9.1, "48", "overdue"),
                                                  (7.1, "0", "overdue"), (None, None, "overdue"), (99, "-1", "")))
def test_when_the_doctor_calls_a_check_overdue(tmp_path, monkeypatch, days, interval, late):
    path = fill(tmp_path / "lcm.db", 1)
    make_due(path, 24 * (days or 0))
    if interval is not None:
        monkeypatch.setenv(bootstrap.INTEGRITY_CHECK_INTERVAL_ENV, interval)
    with closing(sqlite3.connect(path)) as conn:
        if days is None:
            conn.execute("DELETE FROM metadata WHERE key LIKE 'fts_integrity_checked_at:%'")
            conn.commit()
        # A check becomes due when the store is opened. Hermes that runs for weeks after a pass has nothing to wait for.
        assert bootstrap.index_check_ages(conn)["messages_fts"][1] == ""
        bootstrap._fts_needs_rebuild(conn, SPEC, throttle=True)
        found, state = bootstrap.index_check_ages(conn)["messages_fts"]
        assert state == late and (found is None if days is None else abs(found - days) < 0.01)
        bootstrap.join_background_integrity_scans(stop=True)
        assert bootstrap.index_check_ages(conn)["messages_fts"][1] == ""


def test_another_process_waits_no_longer_than_the_limit(tmp_path):
    path = fill(tmp_path / "lcm.db", 1500)
    make_due(path)
    process = child(path, "other", seconds=12)
    try:
        assert process.stdout.readline() == "checking\n", process.stderr.read()
        with closing(sqlite3.connect(path, timeout=30)) as conn:
            began = time.monotonic()
            conn.execute("INSERT INTO messages(session_id, role, content, timestamp) VALUES('s', 'user', 'probe', 1)")
            conn.commit()
            waited = time.monotonic() - began
    finally:
        process.communicate("x")
    print("another process waited", round(waited, 2), "s")
    assert waited < 4
    assert contents(path) == ["probe"] and not marks(path, "fts_integrity_failed")


def test_a_check_that_is_too_long_gets_more_time_after_a_longer_quiet(tmp_path, monkeypatch):
    path, tries, limits, ages = fill(tmp_path / "lcm.db", 1), [], [], []
    make_due(path, 24 * 9)

    def too_long(*args):
        tries.append(time.monotonic())
        limits.append(args[-1])
        with closing(sqlite3.connect(path)) as conn:
            ages.append(bootstrap.index_check_ages(conn)["messages_fts"][1])
        return "too long" if len(tries) < 5 else None

    assert bootstrap.INTEGRITY_SCAN_LONGEST_SECONDS * 1000 < bootstrap.SQLITE_BUSY_TIMEOUT_MS
    monkeypatch.setattr(bootstrap, "INTEGRITY_SCAN_QUIET_SECONDS", 0.1)
    monkeypatch.setattr(bootstrap, "_run_background_integrity_scan", too_long)
    with closing(sqlite3.connect(path)) as conn:
        bootstrap._dispatch_background_integrity_scan(conn, SPEC)
    bootstrap.join_background_integrity_scans(30)
    pauses = [later - earlier for earlier, later in zip(tries, tries[1:])]
    assert limits == [4, 8, 16, 25, 25]
    assert all(pause >= 0.2 * 2 ** i for i, pause in enumerate(pauses)) and len(pauses) == 4
    assert ages == ["overdue"] * 4 + ["too large"]


def test_a_check_that_was_interrupted_waits_for_a_longer_quiet_each_time(tmp_path, monkeypatch):
    path, tries = fill(tmp_path / "lcm.db", 1), []
    monkeypatch.setattr(bootstrap, "INTEGRITY_SCAN_QUIET_SECONDS", 0.1)
    monkeypatch.setattr(bootstrap, "INTEGRITY_SCAN_LONGEST_QUIET_SECONDS", 0.4)

    def interrupted(*args):
        tries.append((time.monotonic(), args[-1]))
        return "busy" if len(tries) < 5 else None

    monkeypatch.setattr(bootstrap, "_run_background_integrity_scan", interrupted)
    with closing(sqlite3.connect(path)) as conn:
        bootstrap._dispatch_background_integrity_scan(conn, SPEC)
    bootstrap.join_background_integrity_scans(30)
    pauses = [later[0] - earlier[0] for earlier, later in zip(tries, tries[1:])]
    assert [pause >= least for pause, least in zip(pauses, (0.2, 0.4, 0.4, 0.4))] == [True] * 4 and pauses[3] < 1.5
    assert {limit for _, limit in tries} == {4.0}  # only a check that was too long gets more time


def test_the_checks_of_the_two_indexes_do_not_follow_each_other_directly(tmp_path, monkeypatch):
    """Another process that waits for the lock would otherwise wait for both."""
    path, ran = fill(tmp_path / "lcm.db", 200), []
    make_due(path)
    real = bootstrap._run_background_integrity_scan

    def run(*args):
        began = time.monotonic()
        answer = real(*args)
        ran.append((began, time.monotonic(), answer))
        return answer

    monkeypatch.setattr(bootstrap, "_run_background_integrity_scan", run)
    monkeypatch.setattr(bootstrap, "INTEGRITY_SCAN_QUIET_SECONDS", 1.2)
    with closing(sqlite3.connect(path)) as conn:
        for spec in (SPEC, build_nodes_fts_spec()):
            bootstrap._dispatch_background_integrity_scan(conn, spec)
    bootstrap.join_background_integrity_scans(60)
    (_, first_end, _), (second_begin, _, _) = ran
    assert second_begin - first_end >= 1.0 and [answer for *_, answer in ran] == [None, None]
    assert all(time.time() - float(value) < 60 for value in marks(path, "fts_integrity_checked").values())
