"""#4145: a write that a locked store refused never looks stored, also when another thread reads at the same moment."""
import collections
import sqlite3
import sys
import threading
from contextlib import closing

import pytest

from hermes_lcm.db_bootstrap import SharedConnection, StoreConnection
from hermes_lcm.lifecycle_state import LifecycleStateStore
from hermes_lcm.store import MessageStore

pytestmark = pytest.mark.issue(4145)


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
    seen = collections.Counter()
    for number in range(tries):
        before = rows()
        other.execute("BEGIN IMMEDIATE")
        try:
            write(number)
            said = "stored"
        except sqlite3.OperationalError as exc:
            said = str(exc)
        other.execute("ROLLBACK")
        if conn.in_transaction:
            conn.rollback()
        seen[said, rows() != before] += 1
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


@pytest.fixture
def quiet(tmp_path, monkeypatch):
    """A connection on which SQLite's errors are always wiped before Python asks: the moment, on purpose."""
    def connect(level):
        conn = sqlite3.connect(tmp_path / "t.db", isolation_level=level, factory=StoreConnection, timeout=0.01)
        return conn
    with closing(sqlite3.connect(tmp_path / "t.db")) as setup:
        setup.execute("CREATE TABLE t(a)")
        setup.commit()
    made = []

    def make(level):
        made.append(connect(level))
        return made[-1]
    yield make
    for conn in made:
        conn.close()


@pytest.mark.parametrize("text", ["not an error", "no more rows available", "another row available"])
@pytest.mark.parametrize("kind,refused", [("begin", True), ("write", True), ("commit", False)])
def test_a_replaced_error_says_locked_again(quiet, text, kind, refused):
    conn = quiet("IMMEDIATE")
    if kind == "commit":
        conn.execute("BEGIN IMMEDIATE")

    def run(*_args):
        raise sqlite3.DatabaseError(text)
    sql = {"begin": "BEGIN IMMEDIATE", "write": "INSERT INTO t VALUES (1)", "commit": "COMMIT"}[kind]
    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        conn._checked(run, sql, ())
    if kind == "commit":
        conn.rollback()
    with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
        conn._checked(lambda *_args: (_ for _ in ()).throw(sqlite3.IntegrityError("UNIQUE constraint failed: t.a")), sql, ())


def test_ordinary_writes_stay_as_they_are(quiet):
    conn = quiet("IMMEDIATE")
    with conn:
        assert conn.execute("  insert into t values (?)", (1,)).rowcount == 1
        assert conn.executemany("INSERT INTO t VALUES (?)", ((n,) for n in (2, 3))).rowcount == 2
        assert conn.execute("UPDATE t SET a=9 WHERE a=77").rowcount == 0
    assert not conn.in_transaction
    conn.execute("DELETE FROM t WHERE a=3")
    conn.commit()
    alone = quiet(None)
    assert alone.execute("UPDATE t SET a=9 WHERE a=77").rowcount == 0 and not alone.in_transaction
    assert alone.executemany("INSERT INTO t VALUES (?)", ((n,) for n in (4, 5))).rowcount == 2
    assert alone.execute("INSERT INTO t VALUES (6) RETURNING a").fetchall() == [(6,)]
    alone.execute("BEGIN IMMEDIATE")
    alone.execute("DELETE FROM t WHERE a=77")
    assert alone.in_transaction
    alone.execute("COMMIT")
    assert sorted(row[0] for row in alone.execute("SELECT a FROM t")) == [1, 2, 4, 5, 6]
    assert isinstance(alone, SharedConnection)
