"""#4145: a write that a locked store refused never looks stored, also when another thread reads at the same moment."""
import collections
import sqlite3
import subprocess
import sys
import threading
from contextlib import closing

import pytest

from hermes_lcm.db_bootstrap import SharedConnection, StoreConnection
from hermes_lcm.lifecycle_state import LifecycleStateStore
from hermes_lcm.rollup_store import RollupStore
from hermes_lcm.sqlite_util import _is_ingest_busy_error
from hermes_lcm.store import MessageStore
from tests.test_issue_3965_reused_call_id_after_undo import _make_engine

pytestmark = pytest.mark.issue(4145)

PULSE = """import sqlite3, sys, time
conn = sqlite3.connect(sys.argv[1], isolation_level=None, timeout=5)
conn.execute("BEGIN IMMEDIATE")
print("locked", flush=True)
conn.execute("ROLLBACK")
while True:
    conn.execute("BEGIN IMMEDIATE")
    time.sleep(0.002)
    conn.execute("ROLLBACK")
    time.sleep(0.002)
"""


@pytest.fixture
def fast_switches():
    before = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)
    yield
    sys.setswitchinterval(before)


def beside_readers(read, work, readers=3):
    stop = threading.Event()

    def loop():
        while not stop.is_set():
            try:
                read()
            except sqlite3.Error:
                pass
    threads = [threading.Thread(target=loop) for _ in range(readers)]
    for thread in threads:
        thread.start()
    try:
        work()
    finally:
        stop.set()
        for thread in threads:
            thread.join()


def outcomes(other, conn, write, rows, tries):
    seen, kept = collections.Counter(), []
    for number in range(tries):
        before = rows()
        other.execute("BEGIN IMMEDIATE")
        try:
            write(number)
            said = "stored"
        except sqlite3.OperationalError as exc:
            said = str(exc)
            kept.append(exc)  # as an engine that notes its last error does
        other.execute("ROLLBACK")
        if conn.in_transaction:
            conn.rollback()
        seen[said, rows() != before] += 1
        # A refused statement that is still open would stop every later savepoint, and with it all storing.
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("SAVEPOINT later")
        conn.rollback()
    return seen


def test_a_message_is_never_reported_stored_when_it_is_not(tmp_path, fast_switches):
    path = tmp_path / "lcm.db"
    with closing(MessageStore(path)) as store, closing(sqlite3.connect(path, isolation_level=None)) as other:
        first = store.append("S", {"role": "user", "content": "one"})
        store._conn.execute("PRAGMA busy_timeout=5")
        seen = collections.Counter()
        beside_readers(lambda: store.get(first), lambda: seen.update(outcomes(
            other, store._conn, lambda n: store.append("S", {"role": "user", "content": f"m{n}"}),
            lambda: other.execute("SELECT count(*) FROM messages").fetchone()[0], 300)))
    assert seen == {("database is locked", False): 300}


def test_the_state_of_a_chat_is_never_reported_stored_when_it_is_not(tmp_path, fast_switches):
    path = tmp_path / "lcm.db"
    with closing(LifecycleStateStore(path)) as state, closing(sqlite3.connect(path, isolation_level=None)) as other:
        for name in ("a", "b"):
            state.bind_session(name, conversation_id=name)
        state._conn.execute("PRAGMA busy_timeout=5")
        seen = collections.Counter()
        beside_readers(lambda: state.get_by_conversation("b"), lambda: seen.update(outcomes(
            other, state._conn, lambda n: state.record_reset("a"),
            lambda: other.execute("SELECT last_reset_at FROM lcm_lifecycle_state WHERE conversation_id='a'").fetchone()[0], 300)))
    assert seen == {("database is locked", False): 300}


def test_a_waiting_rollup_is_never_reported_stored_when_it_is_not(tmp_path, fast_switches):
    path = tmp_path / "lcm.db"
    with closing(MessageStore(path)), closing(RollupStore(path)) as rollups, \
            closing(sqlite3.connect(path, isolation_level=None)) as other:
        rollups._conn.execute("PRAGMA busy_timeout=5")
        seen = collections.Counter()
        beside_readers(lambda: rollups.get_rollup("day", "2027-01-01", "all"), lambda: seen.update(outcomes(
            other, rollups._conn, lambda n: rollups.seed_missing([("day", f"{2000 + n}-01-01", "all")]),
            lambda: other.execute("SELECT count(*) FROM lcm_rollups").fetchone()[0], 300)))
    assert seen == {("database is locked", False): 300}


def test_a_chat_is_stored_whole_while_others_search_and_another_program_writes(tmp_path, monkeypatch):
    engine = _make_engine(tmp_path, monkeypatch)
    chat = []

    def say(text):
        chat.append({"role": "user", "content": text, "message_uid": f"m{len(chat)}", "timestamp": 1_790_000_000.0 + len(chat)})
        engine.ingest(list(chat))

    def talk():
        for number in range(150):
            say(f"word{number} in turn {number}")
    # A program of its own, not a thread: it has to let go of the lock while this process waits for it.
    other = subprocess.Popen([sys.executable, "-c", PULSE, str(tmp_path / "lcm.db")], stdout=subprocess.PIPE, text=True)
    try:
        assert other.stdout.readline() == "locked\n"
        beside_readers(lambda: engine._store.search("word7", limit=5), talk)
        assert other.poll() is None, "the other program wrote to the end"
    finally:
        other.kill()
        other.communicate()
    say("the next question, after it got quiet")  # A turn that was refused comes with the next one.
    stored = [row["content"] for row in engine._store.get_session_messages("S", limit=1000)]
    engine.shutdown()
    assert stored == [row["content"] for row in chat]


@pytest.fixture
def table(tmp_path):
    """``table(level)`` opens a connection as the stores do, to a file with one small table."""
    path, made = tmp_path / "t.db", []
    with closing(sqlite3.connect(path)) as setup:
        setup.execute("PRAGMA journal_mode=WAL")
        setup.execute("CREATE TABLE t(a UNIQUE)")

    def connect(level, **kwargs):
        made.append(sqlite3.connect(path, isolation_level=level, factory=StoreConnection, timeout=0.01,
                                    check_same_thread=False, **kwargs))
        return made[-1]
    yield connect
    for conn in made:
        conn.close()


@pytest.mark.parametrize("text", ["not an error", "no more rows available", "another row available", "unknown error"])
@pytest.mark.parametrize("sql", ["BEGIN IMMEDIATE", "INSERT INTO t VALUES (1)", "/* why */ insert into t values (1)", "COMMIT"])
def test_a_replaced_error_says_locked_again_with_its_code(table, text, sql):
    conn = table("IMMEDIATE")

    def refuse(*_args):
        raise sqlite3.DatabaseError(text)
    if sql == "COMMIT":
        conn.execute("BEGIN IMMEDIATE")
    with pytest.raises(sqlite3.OperationalError, match="database is locked") as caught:
        conn._checked(refuse, sql, ())
    assert _is_ingest_busy_error(caught.value, require_code=True)
    assert (caught.value.sqlite_errorcode, caught.value.sqlite_errorname) == (sqlite3.SQLITE_BUSY, "SQLITE_BUSY")


@pytest.mark.parametrize("level", ["IMMEDIATE", None])
def test_a_real_error_stays_and_a_single_write_leaves_nothing_open(table, level):
    conn = table(level)
    conn.execute("INSERT INTO t VALUES (1)")
    conn.commit()
    with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
        conn.execute("INSERT INTO t VALUES (1)")
    conn.rollback()
    with pytest.raises(sqlite3.OperationalError, match="no such table"):
        conn.execute("INSERT INTO missing VALUES (1)")
    assert not conn.in_transaction


def test_a_single_write_reserves_the_store_and_runs_once(table):
    conn, ran = table(None), []
    conn.set_trace_callback(ran.append)
    assert conn.execute("UPDATE t SET a=9 WHERE a=77").rowcount == 0
    assert conn.executemany("INSERT INTO t VALUES (?)", ((n,) for n in (1, 2))).rowcount == 2
    assert ran == ["BEGIN IMMEDIATE", "UPDATE t SET a=9 WHERE a=77", "COMMIT",
                   "BEGIN IMMEDIATE", "INSERT INTO t VALUES (1)", "INSERT INTO t VALUES (2)", "COMMIT"]
    ran.clear()
    with closing(table(None)) as other:
        other.execute("BEGIN IMMEDIATE")
        with pytest.raises(sqlite3.OperationalError, match="database is locked"):
            conn.execute("UPDATE t SET a=9 WHERE a=77")
    assert ran == ["BEGIN IMMEDIATE"] and not conn.in_transaction


@pytest.mark.parametrize("when", ["the store was reserved", "the commit begins"])
def test_an_interrupt_leaves_the_store_free(table, monkeypatch, when):
    conn, execute = table(None), SharedConnection.execute

    def interrupted(self, sql="", *args):
        if sql in ("", "BEGIN IMMEDIATE"):  # "" is commit()
            sql and execute(self, sql, *args)
            raise KeyboardInterrupt
        return execute(self, sql, *args)
    monkeypatch.setattr(SharedConnection, "execute" if "reserved" in when else "commit", interrupted)
    with pytest.raises(KeyboardInterrupt):
        conn.execute("UPDATE t SET a=9")
    monkeypatch.undo()
    assert not conn.in_transaction
    table(None).execute("INSERT INTO t VALUES (1)")  # another chat can save at once


def test_a_deadline_that_ends_the_reservation_leaves_the_store_free(table):
    conn, other, ended = table(None), table(None), 0
    for steps in range(1, 9):  # SQLite calls back after so many steps: before, in and after BEGIN.
        calls = iter([1])
        conn.set_progress_handler(lambda calls=calls: next(calls, 0), steps)
        try:
            conn.execute("UPDATE t SET a=9 WHERE a=77")
        except sqlite3.OperationalError as exc:
            assert str(exc) == "interrupted"
            ended += 1
        conn.set_progress_handler(None, 0)
        assert not conn.in_transaction
        other.execute("DELETE FROM t")  # another chat can save at once
    assert ended > 2


def test_another_threads_transaction_is_never_thrown_away(table, monkeypatch):
    conn = table(None)
    conn.execute("BEGIN IMMEDIATE")
    conn.execute("INSERT INTO t VALUES (1)")
    looks = iter([False])  # The other thread's BEGIN came just after this look.
    monkeypatch.setattr(SharedConnection, "in_transaction", property(lambda _self: next(looks, True)), raising=False)
    with pytest.raises(sqlite3.OperationalError, match="within a transaction"):
        conn.execute("INSERT INTO t VALUES (2)")
    monkeypatch.undo()
    conn.execute("COMMIT")
    assert conn.execute("SELECT a FROM t").fetchall() == [(1,)]


def test_a_single_write_whose_transaction_sqlite_ended_is_not_reported_stored(table):
    conn = table(None)

    def full(sql, *args):  # A full disk ends the transaction, and another thread's read wiped the error.
        cursor = sqlite3.Connection.execute(conn, sql, *args)
        conn.rollback()
        return cursor
    with pytest.raises(sqlite3.OperationalError):
        conn._checked(full, "INSERT INTO t VALUES (1)", ())
    assert conn.execute("SELECT count(*) FROM t").fetchone()[0] == 0


def test_writes_that_need_no_lock_or_have_their_own_transaction_stay_as_they_are(table):
    conn = table(None)
    assert conn.execute("INSERT INTO t VALUES (1) RETURNING a").fetchall() == [(1,)]
    conn.execute("CREATE TEMP TABLE ids(a)")
    with closing(table(None)) as other:
        other.execute("BEGIN IMMEDIATE")  # A search puts ids into a temporary table while another program writes.
        conn.execute("INSERT OR IGNORE INTO temp.ids VALUES (5)")
        assert conn.execute("DELETE FROM temp.ids").rowcount == 1
    conn.execute("BEGIN IMMEDIATE")
    conn.execute("DELETE FROM t WHERE a=77")
    assert conn.in_transaction
    conn.execute("COMMIT")
    owned = table("IMMEDIATE")
    with owned:
        assert owned.execute("  insert into t values (?)", (2,)).rowcount == 1
        assert owned.in_transaction
    assert not owned.in_transaction
    with pytest.raises(ZeroDivisionError), owned:
        owned.execute("INSERT INTO t VALUES (3)")
        raise ZeroDivisionError
    assert [row[0] for row in owned.execute("SELECT a FROM t ORDER BY a")] == [1, 2]


@pytest.mark.parametrize("how", ["commit", "with", "sql"])
def test_a_refused_commit_says_locked_and_stores_nothing(tmp_path, fast_switches, how):
    path = tmp_path / "t.db"  # No WAL: there a reader of another program holds up the commit.
    with closing(sqlite3.connect(path, isolation_level=None)) as other, closing(sqlite3.connect(
            path, isolation_level="IMMEDIATE", factory=StoreConnection, timeout=0, check_same_thread=False)) as conn:
        other.execute("CREATE TABLE t(a)")
        other.execute("INSERT INTO t VALUES (0)")
        other.execute("BEGIN")
        other.execute("SELECT * FROM t").fetchall()

        def write(number):
            if how == "with":
                with conn:
                    conn.execute("INSERT INTO t VALUES (?)", (number,))
                return
            conn.execute("INSERT INTO t VALUES (?)", (number,))
            conn.commit() if how == "commit" else conn.execute("COMMIT")
        seen = collections.Counter()

        def tries():
            for number in range(150):
                try:
                    write(number)
                    seen["stored"] += 1
                except sqlite3.OperationalError as exc:
                    seen[str(exc)] += 1
                assert conn.in_transaction == (how != "with")  # There the block itself rolls back.
                conn.rollback()
        beside_readers(lambda: conn.execute("SELECT 1").fetchall(), tries)
        other.execute("COMMIT")
        assert seen == {"database is locked": 150} and other.execute("SELECT a FROM t").fetchall() == [(0,)]
