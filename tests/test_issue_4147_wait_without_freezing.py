"""#4147: waiting for the store must leave Python free to run the thread that will release it."""
import sqlite3
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager

import pytest

from hermes_lcm import host_uid_emit
from hermes_lcm.config import LCMConfig
from hermes_lcm.db_bootstrap import SharedConnection
from hermes_lcm.engine import LCMEngine
from hermes_lcm.sqlite_util import _temporary_sqlite_busy_timeout
from tests.test_host_uid_shadow import _state_db

pytestmark = pytest.mark.issue(4147)


@contextmanager
def ticking():
    stop, ready, gaps = threading.Event(), threading.Event(), []

    def clock():
        last = time.monotonic()
        ready.set()
        while not stop.is_set():
            time.sleep(0.005)
            now = time.monotonic()
            gaps.append(now - last)
            last = now

    thread = threading.Thread(target=clock)
    thread.start()
    ready.wait()
    try:
        yield gaps
    finally:
        stop.set()
        thread.join()


@pytest.fixture
def table(tmp_path):
    path = tmp_path / "store.db"
    with closing(sqlite3.connect(path, isolation_level=None, check_same_thread=False)) as holder:
        holder.execute("PRAGMA journal_mode=WAL")
        holder.execute("CREATE TABLE t(a UNIQUE)")
        holder.execute("INSERT INTO t VALUES (1), (2), (3)")
        with closing(sqlite3.connect(path, factory=SharedConnection, isolation_level=None,
                                     timeout=6, check_same_thread=False)) as conn:
            yield conn, holder


def test_a_wait_leaves_an_unrelated_thread_running(table):
    conn, holder = table
    holder.execute("BEGIN IMMEDIATE")
    binding, waiting = threading.Event(), threading.Event()

    class Parameter:
        def __conform__(self, protocol):
            # Prepare first. Bind while BEGIN holds SQLite's mutex on the old connection.
            binding.set()
            assert waiting.wait(2)
            time.sleep(0.03)
            return 1

    def read():
        return conn.execute("SELECT a FROM t WHERE a=?", (Parameter(),)).fetchall()

    def release():
        assert waiting.wait(2)
        time.sleep(0.3)
        holder.rollback()

    conn.set_trace_callback(lambda sql: waiting.set() if sql == "BEGIN IMMEDIATE" else None)
    with ThreadPoolExecutor(2) as pool, ticking() as gaps:
        reader = pool.submit(read)
        assert binding.wait(2)
        owner = pool.submit(release)
        try:
            conn.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            assert exc.sqlite_errorcode == sqlite3.SQLITE_BUSY
        owner.result()
        assert reader.result() == [(1,)]
    assert max(gaps) < 1
    assert conn.in_transaction


def test_two_chats_save_each_message_once_beside_searches(tmp_path, monkeypatch):
    monkeypatch.delenv("LCM_HOST_MESSAGE_UID", raising=False)
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", True)
    _state_db(tmp_path, [(name, None, None) for name in "AB"])
    engines, stop = {}, threading.Event()

    def search(engine):
        count = 0
        while not stop.is_set():
            engine._store.search(f"word{count % 50}", limit=5)
            count += 1
            time.sleep(0.003)
        return count

    def talk(name):
        messages = []
        for _ in range(60):
            for role in ("user", "assistant"):
                k = len(messages)
                messages.append({"role": role, "content": f"{name} {role} word{k} " + "text " * 40,
                                 "message_uid": f"{name}{k}", "timestamp": 1_790_000_000.0 + k})
            engines[name].ingest(list(messages))
        return [m["content"] for m in messages]

    try:
        for name in "AB":
            config = LCMConfig(database_path=str(tmp_path / "lcm.db"), embeddings_enabled=False,
                               temporal_rollups_enabled=False)
            engine = engines[name] = LCMEngine(config=config, hermes_home=str(tmp_path))
            engine.on_session_start(name, platform="telegram", context_length=200_000, conversation_id="conv" + name)
            engine._store.connection.execute("PRAGMA busy_timeout=1500")
        with ThreadPoolExecutor(4) as pool, ticking() as gaps:
            readers = [pool.submit(search, engine) for engine in engines.values()]
            try:
                chats = {name: pool.submit(talk, name) for name in engines}
                expected = {name: chat.result() for name, chat in chats.items()}
            finally:
                stop.set()
            assert all(reader.result() for reader in readers)
        assert max(gaps) < 1
        for name, engine in engines.items():
            rows = engine._store.get_session_messages(name, limit=500)
            assert [row["content"] for row in rows] == expected[name]
    finally:
        for engine in engines.values():
            engine.shutdown()


def test_timeout_belongs_to_the_connection_and_sqlite_never_waits(table):
    conn, _ = table
    conn.row_factory = sqlite3.Row

    def timeout(sql="PRAGMA busy_timeout"):
        row = conn.execute("/* caller */ -- wait\n " + sql).fetchone()
        assert row.keys() == ["timeout"]
        return row[0]

    assert timeout() == 6000
    assert sqlite3.Connection.execute(conn, "PRAGMA busy_timeout").fetchone()[0] == 0
    assert timeout("PRAGMA busy_timeout = 135;") == 135
    with ThreadPoolExecutor(1) as pool:
        assert pool.submit(timeout, "pragma busy_timeout(246)").result() == 246
        with _temporary_sqlite_busy_timeout([conn], 31):
            with _temporary_sqlite_busy_timeout([conn], 0):
                assert pool.submit(timeout).result() == 0
            assert timeout() == 31
        assert timeout() == 246
    assert sqlite3.Connection.execute(conn, "PRAGMA busy_timeout").fetchone()[0] == 0


@pytest.mark.parametrize("ms", [0, 210])
def test_a_refusal_uses_one_budget_and_keeps_its_code(table, ms):
    conn, holder = table
    conn.execute(f"PRAGMA busy_timeout={ms}")
    holder.execute("BEGIN IMMEDIATE")
    start = time.monotonic()
    with pytest.raises(sqlite3.OperationalError, match="database is locked") as caught:
        conn.execute("INSERT INTO t VALUES (4)")
    assert ms / 1000 <= time.monotonic() - start < (ms / 1000 + 0.3 if ms else 0.1)
    assert caught.value.sqlite_errorcode == sqlite3.SQLITE_BUSY
    assert not conn.in_transaction


@pytest.mark.parametrize("level", [None, "IMMEDIATE"])
def test_a_save_waits_even_with_an_open_read_and_takes_the_rows_once(table, level):
    conn, holder = table
    conn.isolation_level = level
    taken, calls = [], []
    conn.create_function("notice", 1, calls.append)
    conn.executescript("CREATE TRIGGER saved AFTER INSERT ON t BEGIN SELECT notice(new.a); END;")
    reader = conn.execute("SELECT a FROM t")
    holder.execute("BEGIN IMMEDIATE")

    def rows():
        for number in (4, 5):
            taken.append(number)
            yield (number,)

    with ThreadPoolExecutor(1) as pool:
        start = time.monotonic()
        save = pool.submit(conn.executemany, "INSERT INTO t VALUES (?)", rows())
        time.sleep(0.3)
        holder.rollback()
        reader.close()
        save.result()
        conn.commit()
        assert 0.3 <= time.monotonic() - start < 1.5
    assert taken == calls == [4, 5]
    assert holder.execute("SELECT a FROM t ORDER BY a").fetchall() == [(1,), (2,), (3,), (4,), (5,)]


def test_snapshot_locked_and_constraint_errors_do_not_wait(table):
    conn, other = table
    conn.execute("BEGIN")
    conn.execute("SELECT a FROM t").fetchall()
    other.execute("INSERT INTO t VALUES (4)")
    start = time.monotonic()
    with pytest.raises(sqlite3.OperationalError) as snapshot:
        conn.execute("INSERT INTO t VALUES (5)")
    assert snapshot.value.sqlite_errorcode == sqlite3.SQLITE_BUSY_SNAPSHOT
    conn.rollback()
    with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
        conn.execute("INSERT INTO t VALUES (4)")
    reader = conn.execute("SELECT a FROM t")
    with pytest.raises(sqlite3.OperationalError) as locked:
        conn.execute("DROP TABLE t")
    assert locked.value.sqlite_errorcode == sqlite3.SQLITE_LOCKED
    reader.close()
    assert time.monotonic() - start < 0.5


@pytest.mark.parametrize("how", ["method", "sql", "single"])
def test_only_the_commit_retries_while_another_process_reads(tmp_path, how):
    path = tmp_path / "rollback.db"
    with closing(sqlite3.connect(path, factory=SharedConnection, isolation_level=None, timeout=2)) as conn:
        calls = []
        conn.create_function("notice", 1, calls.append)
        conn.executescript("""
            CREATE TABLE t(a);
            CREATE TRIGGER saved AFTER INSERT ON t BEGIN SELECT notice(new.a); END;
        """)
        script = """
import sqlite3, sys, time
conn = sqlite3.connect(sys.argv[1])
conn.execute("BEGIN")
conn.execute("SELECT * FROM t").fetchall()
print("reading", flush=True)
time.sleep(0.3)
conn.rollback()
"""
        with subprocess.Popen([sys.executable, "-c", script, str(path)], stdout=subprocess.PIPE) as reader:
            assert reader.stdout.readline() == b"reading\n"
            start = time.monotonic()
            if how != "single":
                conn.execute("BEGIN IMMEDIATE")
            conn.execute("INSERT INTO t VALUES (7)")
            if how == "method":
                conn.commit()
            elif how == "sql":
                conn.execute("COMMIT")
            assert 0.25 < time.monotonic() - start < 1.5
        assert calls == [7]
        assert not conn.in_transaction
        assert conn.execute("SELECT * FROM t").fetchall() == [(7,)]


def test_a_script_never_replays_an_earlier_statement(table):
    conn, holder = table
    calls = []
    conn.create_function("notice", 1, calls.append)
    holder.execute("BEGIN IMMEDIATE")
    conn.execute("PRAGMA busy_timeout=100")
    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        conn.executescript("SELECT notice('first;'); BEGIN IMMEDIATE; INSERT INTO t VALUES(4); COMMIT;")
    assert calls == ["first;"]
    assert holder.execute("SELECT count(*) FROM t").fetchone() == (3,)


def test_a_replaced_refusal_waits(table):
    conn, _ = table
    attempts = []

    def lost_error(sql):
        attempts.append(sql)
        if len(attempts) == 1:
            raise sqlite3.DatabaseError("not an error")
        return sqlite3.Connection.execute(conn, sql)

    conn._checked(lost_error, "BEGIN IMMEDIATE", ())
    assert attempts == ["BEGIN IMMEDIATE"] * 2
    conn.rollback()


@pytest.mark.parametrize("begin", ["BEGIN", "SAVEPOINT outermost"])
def test_the_first_write_waits_and_stays_in_the_callers_transaction(table, begin):
    conn, holder = table
    conn.execute(begin)
    holder.execute("BEGIN IMMEDIATE")
    holder.execute("INSERT INTO t VALUES (5)")
    release = threading.Timer(0.1, holder.commit)
    release.start()
    try:
        conn.execute("INSERT INTO t VALUES (4)")
    finally:
        release.join()
    assert conn.in_transaction
    assert conn.execute("SELECT a FROM t WHERE a=4").fetchall() == [(4,)]
    conn.rollback()
    assert holder.execute("SELECT a FROM t WHERE a>=4").fetchall() == [(5,)]


def test_a_neighbours_commit_only_stales_a_save_until_the_read_closes(table):
    conn, other = table
    # A transaction pins its snapshot even when the cursor is gone. Waiting cannot repair it.
    conn.execute("BEGIN")
    conn.execute("SELECT a FROM t").fetchall()
    other.execute("INSERT INTO t VALUES (4)")
    start = time.monotonic()
    with pytest.raises(sqlite3.OperationalError) as caught:
        conn.execute("INSERT INTO t VALUES (5)")
    assert caught.value.sqlite_errorcode == sqlite3.SQLITE_BUSY_SNAPSHOT
    assert time.monotonic() - start < 0.5
    assert conn.in_transaction
    conn.rollback()

    # Without BEGIN only the search holds the old snapshot. The same save can finish on this turn.
    with ThreadPoolExecutor(1) as pool:
        reader = pool.submit(conn.execute, "SELECT a FROM t").result()
        other.execute("INSERT INTO t VALUES (6)")
        release = threading.Timer(0.1, reader.close)
        release.start()
        try:
            conn.execute("INSERT INTO t VALUES (5)")
        finally:
            release.join()
    assert other.execute("SELECT a FROM t WHERE a>=4 ORDER BY a").fetchall() == [(4,), (5,), (6,)]


def test_a_simulated_clock_cannot_spend_the_real_lock_budget(table, monkeypatch):
    conn, holder = table
    conn.execute("PRAGMA busy_timeout=100")
    holder.execute("BEGIN IMMEDIATE")
    sleeps = []
    with monkeypatch.context() as clock:
        clock.setattr(time, "monotonic", lambda: sum(sleeps))
        clock.setattr(time, "sleep", sleeps.append)
        start = time.perf_counter()
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            conn.execute("BEGIN IMMEDIATE")
        elapsed = time.perf_counter() - start
    assert 0.1 <= elapsed < 0.6
    assert not sleeps


@pytest.mark.parametrize("script", [
    "INSERT INTO t VALUES(10) RETURNING a; INSERT INTO t VALUES(11);",
    "INSERT INTO t VALUES('RETURNING'); INSERT INTO t VALUES(11);",
    "CREATE TEMP TABLE z(a); INSERT INTO temp.z VALUES(1); DELETE FROM temp.z; INSERT INTO t VALUES(11);",
    "CREATE TEMP TABLE z(a); INSERT INTO temp.z VALUES(1);",
    "INSERT INTO t VALUES(?);",
    "INSERT INTO t VALUES(10); INSERT INTO t VALUES(:x);",
    "INSERT INTO t VALUES(10);\0INSERT INTO t VALUES(11);",
])
def test_a_script_has_the_same_end_state_as_sqlite(script):
    def run(factory):
        with closing(sqlite3.connect(":memory:", factory=factory, isolation_level="IMMEDIATE")) as db:
            db.execute("CREATE TABLE t(a)")
            db.execute("INSERT INTO t VALUES(1)")
            error = None
            try:
                db.executescript(script)
            except (ValueError, sqlite3.Error) as exc:
                error = (type(exc), str(exc))
            return error, db.in_transaction, db.execute("SELECT * FROM t").fetchall()

    assert run(SharedConnection) == run(sqlite3.Connection)


@pytest.mark.parametrize("mode", ["TRUNCATE", "RESTART", "FULL"])
def test_a_blocking_checkpoint_waits_for_a_reader(table, monkeypatch, mode):
    from hermes_lcm import db_bootstrap

    monkeypatch.setattr(db_bootstrap, "sqlite_wal_reset_affected", lambda: False)
    conn, reader = table
    reader.execute("BEGIN")
    reader.execute("SELECT * FROM t").fetchall()
    conn.execute("INSERT INTO t VALUES (4)")
    release = threading.Timer(0.1, reader.rollback)
    release.start()
    try:
        assert db_bootstrap.held_checkpoint(conn, mode=mode)
    finally:
        release.join()


def test_a_script_waits_at_the_lock_and_preserves_its_transaction(table):
    conn, holder = table
    calls = []
    conn.create_function("notice", 1, calls.append)
    holder.execute("BEGIN IMMEDIATE")
    release = threading.Timer(0.3, holder.rollback)
    release.start()
    try:
        conn.executescript("""
            SELECT notice('a;b');
            BEGIN IMMEDIATE;
            INSERT INTO t VALUES(4);
            ROLLBACK;
            PRAGMA busy_timeout(321);
        """)
    finally:
        release.join()
    assert calls == ["a;b"]
    assert conn.execute("PRAGMA busy_timeout").fetchone() == (321,)
    assert sqlite3.Connection.execute(conn, "PRAGMA busy_timeout").fetchone() == (0,)
    assert holder.execute("SELECT a FROM t WHERE a=4").fetchall() == []


def test_sqlite_steps_end_at_the_deadline_and_zero_tries_once(table, monkeypatch):
    from hermes_lcm import db_bootstrap

    conn, holder = table
    holder.execute("BEGIN IMMEDIATE")
    sleeps, attempts = [], []

    def begin(sql):
        attempts.append(sql)
        return sqlite3.Connection.execute(conn, sql)

    monkeypatch.setattr(db_bootstrap, "_busy_clock", lambda: sum(sleeps))
    monkeypatch.setattr(db_bootstrap, "_busy_sleep", sleeps.append)
    conn.execute("PRAGMA busy_timeout=0")
    with pytest.raises(sqlite3.OperationalError):
        conn._checked(begin, "BEGIN IMMEDIATE", ())
    assert len(attempts) == 1 and not sleeps
    conn.execute("PRAGMA busy_timeout=450")
    with pytest.raises(sqlite3.OperationalError):
        conn._checked(begin, "BEGIN IMMEDIATE", ())
    assert [round(t * 1000) for t in sleeps] == [1, 2, 5, 10, 15, 20, 25, 25, 25, 50, 50, 100, 100, 22]


def test_an_attempt_that_has_written_is_not_replayed(table):
    conn, _ = table

    def write_then_refuse(sql):
        sqlite3.Connection.execute(conn, "INSERT INTO t VALUES (4)")
        exc = sqlite3.OperationalError("database is locked")
        exc.sqlite_errorcode = sqlite3.SQLITE_BUSY
        raise exc

    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        conn._checked(write_then_refuse, "SELECT 1", ())
    assert conn.execute("SELECT a FROM t WHERE a=4").fetchall() == [(4,)]


def test_leaving_wal_keeps_the_callers_own_retry_schedule(table):
    conn, holder = table
    # Another open WAL handle prevents the switch even between reads. SQLite skips its busy handler here.
    holder.execute("SELECT a FROM t").fetchall()
    for db in (holder, conn):
        db.execute("PRAGMA busy_timeout=650")
        db.execute("SELECT a FROM t").fetchall()
    for db in (holder, conn):
        start = time.monotonic()
        with pytest.raises(sqlite3.OperationalError, match="database is locked"):
            db.execute("PRAGMA journal_mode=DELETE")
        assert time.monotonic() - start < 0.3
