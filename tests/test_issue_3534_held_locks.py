"""#3534: an engine keeps SQLite's two long-lived locks on its store where no other code in its process can drop them."""
from __future__ import annotations

import errno
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import traceback

import pytest

import hermes_lcm.db_bootstrap as bootstrap
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryDAG
from hermes_lcm.engine import LCMEngine
from hermes_lcm.store import MessageStore

fcntl = pytest.importorskip("fcntl")
forks = [
    pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork"),
    pytest.mark.filterwarnings("ignore:.*multi-threaded.*:DeprecationWarning"),
]

# SQLite asks for these two locks when it closes a store. It gets them only when nobody else has the store open, and then
# deletes the log.
LONG_LIVED = (("", 0x40000002, 510), ("-shm", 128, 1))
WRITE_LOCK = (("-shm", 120, 1),)  # SQLite holds this one during a write
# The exit code says which of these places another process could lock now.
PROBE = """import ast, fcntl, os, sys
free = 0
for number, (suffix, start, length) in enumerate(ast.literal_eval(sys.argv[2])):
    if os.path.exists(sys.argv[1] + suffix):
        try:
            fcntl.lockf(os.open(sys.argv[1] + suffix, os.O_RDWR), fcntl.LOCK_EX | fcntl.LOCK_NB, length, start)
        except OSError:
            continue
    free |= 1 << number
sys.exit(free)
"""
NONE, BOTH = 0, 3
OTHER_PROGRAM = """import sqlite3, sys
store = sqlite3.connect(sys.argv[1], timeout=30)
store.execute("INSERT INTO metadata VALUES (?, ?)", (sys.argv[2], "x" * 9000))  # enough to need new pages
store.commit()
store.close()
"""


def _run(code, *args):
    return subprocess.run([sys.executable, "-I", "-c", code, *map(str, args)], timeout=60).returncode


def _free(path, places=LONG_LIVED):
    return _run(PROBE, path, places)


def _read_directly(path):
    """What a copy, a hash or an export of the folder does."""
    for suffix in ("", "-wal", "-shm"):
        with open(f"{path}{suffix}", "rb") as file:
            file.read(100)


def _open(path):
    store = MessageStore(path)
    store.hold_locks()
    assert len(store._file_locks) == 2
    return store


def _append(store, text):
    return store.append("s", {"role": "user", "content": text})


def _open_files():
    return len(os.listdir("/dev/fd" if sys.platform == "darwin" else "/proc/self/fd"))


def _in_fork(function):
    """The exit code of a forked process: 0 when the function ended without an error."""
    child = os.fork()
    if not child:
        code = 1
        try:
            function()
            code = 0
        except BaseException:
            traceback.print_exc()
        finally:
            os._exit(code)
    return child


def _ended(child):
    return os.waitstatus_to_exitcode(os.waitpid(child, 0)[1])


def test_after_a_direct_read_another_program_does_not_take_itself_for_the_last_one(tmp_path):
    path = tmp_path / "lcm.db"
    store = _open(path)
    assert _free(path) == NONE
    _read_directly(path)
    assert _free(path) == NONE
    store.close()
    assert _free(path) == BOTH


def test_the_store_stays_whole_when_another_program_comes_and_goes(tmp_path):
    """The gateway writes now and then, a script copies the files, a command line program writes and leaves.

    Without the locks it deletes the log in use when it leaves, and both programs give out the same new pages.
    (Apple's SQLite never deletes the log, so there this test passes either way.)
    """
    path = tmp_path / "lcm.db"
    store = _open(path)
    expected = []
    for turn in range(12):
        expected.append(_append(store, f"turn {turn} " * 200))
        if turn == 3:
            _read_directly(path)
        assert _run(OTHER_PROGRAM, path, f"visit-{turn}") == 0
    store.close()
    with sqlite3.connect(path) as check:
        assert check.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert [row[0] for row in check.execute("SELECT store_id FROM messages ORDER BY store_id")] == expected
        assert check.execute("SELECT count(*) FROM metadata WHERE key LIKE 'visit-%'").fetchone() == (12,)


def test_the_last_close_gives_the_locks_back(tmp_path):
    path = tmp_path / "lcm.db"
    first, second = _open(path), _open(path)
    first.hold_locks()
    _append(first, "hello")
    first.close()
    first.close()  # counted once
    _read_directly(path)
    assert _free(path) == NONE
    second.close()
    assert _free(path) == BOTH
    third = _open(path)  # again, also when SQLite made new files
    _read_directly(path)
    assert _free(path) == NONE
    assert _append(third, "again") == 2
    third.close()


def test_a_close_that_fails_halfway_counts_once(tmp_path):
    class Stubborn:
        def __init__(self, conn):
            self._conn = conn

        def __getattr__(self, name):
            return getattr(self._conn, name)

        def close(self):
            raise sqlite3.OperationalError("not now")

    path = tmp_path / "lcm.db"
    first, second = _open(path), _open(path)
    conn, first._conn = first._conn, Stubborn(first._conn)
    with pytest.raises(sqlite3.OperationalError, match="not now"):
        first.close()
    first._conn = conn
    first.close()
    _read_directly(path)
    assert _free(path) == NONE  # the other engine still has them
    second.close()
    assert _free(path) == BOTH


def test_the_engine_holds_them_until_all_its_stores_are_closed(tmp_path, monkeypatch):
    path = tmp_path / "lcm.db"
    engine = LCMEngine(config=LCMConfig(database_path=str(path)), hermes_home=str(tmp_path))
    engine.on_session_start("s", platform="cli", context_length=200_000)
    engine.ingest([{"role": "user", "content": "hello"}])
    _read_directly(path)
    seen = []
    for store in (engine._dag, engine._lifecycle):
        close = store.close
        monkeypatch.setattr(store, "close", lambda close=close: (seen.append(_free(path)), close()))
    engine.shutdown()
    assert seen == [NONE, NONE]
    assert _free(path) == BOTH


def test_a_normal_end_leaves_the_same_files_as_without_the_locks(tmp_path):
    """SQLite writes the log back and removes it. (Apple's keeps it, also without the locks.)"""
    for folder, opened in (("without", MessageStore), ("with", _open)):
        (tmp_path / folder).mkdir()
        store = opened(tmp_path / folder / "lcm.db")
        _append(store, "hello")
        store.close()
    assert sorted(os.listdir(tmp_path / "with")) == sorted(os.listdir(tmp_path / "without"))


def _still_there(*paths):
    """One handle stays for each of these files. (Apple's SQLite keeps the -shm file too.)"""
    return sum(os.path.exists(f"{path}{suffix}") for path in paths for suffix in ("", "-shm"))


def test_a_closed_store_leaves_its_handle_to_the_next_engine(tmp_path):
    """Closing it would drop SQLite's own locks on the file, if any connection of this process still uses it."""
    before, paths = _open_files(), [tmp_path / f"{number}.db" for number in range(6)]
    for _ in range(20):
        _open(paths[0]).close()
    assert _open_files() == before + _still_there(paths[0])
    for path in paths:
        _open(path).close()
    assert _open_files() == before + _still_there(*paths)


def test_a_handle_goes_with_its_file(tmp_path):
    before = _open_files()
    (tmp_path / "profile").mkdir()
    _open(tmp_path / "profile/lcm.db").close()
    shutil.rmtree(tmp_path / "profile")
    _open(tmp_path / "other.db").close()
    assert _open_files() == before + _still_there(tmp_path / "other.db")


def test_a_handle_that_other_code_has_closed_is_not_closed_again(tmp_path):
    _open(tmp_path / "lcm.db").close()
    key, lock = next((key, lock) for key, lock in bootstrap._file_locks.items() if key[1] == (tmp_path / "lcm.db").stat().st_ino)
    with tempfile.TemporaryFile() as foreign:  # a file without a name gets the number
        os.dup2(foreign.fileno(), lock.fd)
    bootstrap.close_handles_of_deleted_files()
    assert key not in bootstrap._file_locks
    os.close(lock.fd)  # still open


def test_another_connection_keeps_its_locks_when_the_engine_closes(tmp_path):
    path = tmp_path / "lcm.db"
    store, dag = _open(path), SummaryDAG(path)
    store.close()
    assert _free(path) == NONE
    dag.close()
    assert _free(path) == BOTH


def test_another_connection_keeps_its_write_lock_when_the_engine_closes(tmp_path):
    """A direct read has dropped that connection's long-lived locks already, but not the one that it took later."""
    path = tmp_path / "lcm.db"
    store, helper = _open(path), sqlite3.connect(path, isolation_level=None)
    helper.execute("SELECT count(*) FROM metadata").fetchone()
    _read_directly(path)
    helper.execute("BEGIN IMMEDIATE")
    store.close()
    assert _free(path, WRITE_LOCK) == NONE
    helper.execute("ROLLBACK")
    helper.close()


def test_it_never_asks_for_a_file_alone(tmp_path, monkeypatch):
    """Another program that opens the store at that moment would be told that it is locked."""
    kinds, set_lock = [], bootstrap._FileLock.set
    monkeypatch.setattr(bootstrap._FileLock, "set", lambda lock, kind: (kinds.append(kind), set_lock(lock, kind)))
    for _ in range(3):
        _open(tmp_path / "lcm.db").close()
    assert set(kinds) == {fcntl.F_RDLCK, fcntl.F_UNLCK}


def test_refused_locks_do_not_pile_up(tmp_path, monkeypatch):
    def refuse(*args):
        raise OSError(errno.ENOTSUP, "Operation not supported")

    path = tmp_path / "lcm.db"
    monkeypatch.setattr(bootstrap._FileLock, "set", refuse)
    before = _open_files()
    for _ in range(10):
        store = MessageStore(path)
        store.hold_locks()
        assert not store._file_locks
        _append(store, "hello")
        store.close()
    bootstrap.close_handles_of_deleted_files()
    assert _open_files() <= before + _still_there(path)


def test_the_later_ones_of_very_many_stores_work_without_such_locks(tmp_path, monkeypatch):
    monkeypatch.setattr(bootstrap, "_MAX_FILE_LOCKS", len(bootstrap._file_locks) + 2)
    first, second = _open(tmp_path / "first.db"), MessageStore(tmp_path / "second.db")
    second.hold_locks()
    assert not second._file_locks
    assert _append(second, "hello") == 1
    same = _open(tmp_path / "first.db")  # needs no new handle
    for store in (first, second, same):
        store.close()


def _without_a_deadlock(monkeypatch, function):
    monkeypatch.setattr(bootstrap, "_file_locks_guard", type(bootstrap._file_locks_guard)())  # stays taken if this fails
    done = []
    thread = threading.Thread(target=lambda: done.append(function()), daemon=True)
    thread.start()
    thread.join(30)
    assert done, "the thread waits for itself, or failed"
    return done[0]


def test_a_garbage_collection_can_close_a_store_at_any_moment(tmp_path, monkeypatch):
    store = _open(tmp_path / "lcm.db")

    def collect():
        with bootstrap._file_locks_guard:
            store.close()

    _without_a_deadlock(monkeypatch, collect)
    assert store._conn is None


@pytest.mark.parametrize("step", [1, 2, 3, 4])
def test_a_close_while_another_engine_takes_the_locks_takes_nothing_from_it(tmp_path, monkeypatch, step):
    """The same collection in the middle of ``hold_store_locks``: before and after each of the two locks is set."""
    path = tmp_path / "lcm.db"
    old, new, moments = _open(path), MessageStore(path), []
    set_lock = bootstrap._FileLock.set

    def moment():
        moments.append(None)
        if len(moments) == step:
            old.close()

    def observed(lock, *args):
        moment()
        set_lock(lock, *args)
        moment()

    monkeypatch.setattr(bootstrap._FileLock, "set", observed)
    _without_a_deadlock(monkeypatch, new.hold_locks)
    monkeypatch.undo()
    assert old._conn is None and len(new._file_locks) == 2
    _read_directly(path)
    assert _free(path) == NONE
    new.close()


def test_not_outside_wal_mode(tmp_path):
    """There every commit needs the database for itself."""
    path = str(tmp_path / "plain.db")
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE t(x)")
    assert bootstrap.hold_store_locks(conn, path) == []
    conn.execute("INSERT INTO t VALUES (1)")
    conn.commit()
    conn.close()


@pytest.mark.parametrize("state", ["no fcntl", "not supported", "in memory"])
def test_without_such_locks_the_store_works_as_before(tmp_path, monkeypatch, state):
    if state == "no fcntl":
        monkeypatch.setattr(bootstrap, "fcntl", None)
    elif state == "not supported":
        def refuse(*args):
            raise OSError(errno.EINVAL, "Invalid argument")
        monkeypatch.setattr(bootstrap._FileLock, "set", refuse)
    store = MessageStore(":memory:" if state == "in memory" else tmp_path / "lcm.db")
    store.hold_locks()
    assert not store._file_locks
    assert _append(store, "hello") == 1
    store.close()


class TestFork:
    pytestmark = forks

    def test_it_leaves_the_locks_to_its_parent(self, tmp_path):
        path = tmp_path / "lcm.db"
        store = _open(path)
        assert _ended(_in_fork(store.close)) == 0
        _read_directly(path)
        assert _free(path) == NONE
        store.close()

    def test_it_has_locks_of_its_own(self, tmp_path):
        path = tmp_path / "lcm.db"
        store = _open(path)
        opened, closed = os.pipe(), os.pipe()

        def child():
            own = _open(path)
            os.close(closed[1])
            os.close(opened[1])
            os.read(closed[0], 1)  # until the parent has closed its store
            store.close()
            _read_directly(path)
            assert _free(path) == NONE
            own.close()

        process = _in_fork(child)
        os.close(opened[1])
        os.read(opened[0], 1)  # until the child has opened its own
        store.close()
        os.close(closed[1])
        assert _ended(process) == 0
        os.close(opened[0])
        os.close(closed[0])

    def test_it_does_not_keep_them_after_its_parent_crashed(self, tmp_path):
        path = tmp_path / "lcm.db"
        read, write = os.pipe()

        def parent():
            store = _open(path)
            if not os.fork():
                os.close(write)
                os.read(read, 1)  # an idle process that lives on
            assert store._file_locks  # still open when this process ends
            os._exit(0)

        assert _ended(_in_fork(parent)) == 0
        assert _free(path) == BOTH
        os.close(write)
        os.close(read)
