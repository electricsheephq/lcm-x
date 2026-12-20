"""#3534: an engine keeps SQLite's two long-lived locks on its store where no other code in its process can drop them."""
from __future__ import annotations

import errno
import gc
import json
import logging
import os
import sqlite3
import subprocess
import sys
import threading
import time
import traceback

import pytest

import hermes_lcm.db_bootstrap as bootstrap
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryDAG
from hermes_lcm.engine import LCMEngine
from hermes_lcm.retrieval_context import RetrievalContext
from hermes_lcm.store import MessageStore

fcntl = pytest.importorskip("fcntl")
forks = [
    pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork"),
    pytest.mark.filterwarnings("ignore:.*multi-threaded.*:DeprecationWarning"),
]

# SQLite asks for these two locks when it closes a store. It gets them only when nobody else has the store open, and then
# deletes the log.
LONG_LIVED = (("", 0x40000002, 510), ("-shm", 128, 1))
WRITE_LOCK = 120  # SQLite holds this byte of -shm during a write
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


def _left_behind(before):
    """Records added since ``before``: other tests in this process may still hold stores, or let them go now."""
    return [locks for locks in bootstrap._store_locks if not any(locks is other for other in before)]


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


@pytest.mark.parametrize("change", ["the end", "another profile"])
def test_the_engine_holds_them_until_its_last_connection_closes(tmp_path, monkeypatch, change):
    homes = [tmp_path / "one", tmp_path / "two"]
    for home in homes:
        home.mkdir()
    path = homes[0] / "lcm.db"
    engine = LCMEngine(config=LCMConfig(), hermes_home=str(homes[0]))
    engine.on_session_start("s", platform="cli", context_length=200_000, hermes_home=str(homes[0]))
    engine.ingest([{"role": "user", "content": "hello"}])
    _read_directly(path)
    assert _free(path) == NONE
    seen = []
    for store in (engine._dag, engine._lifecycle):  # they close before the message store
        close = store.close
        monkeypatch.setattr(store, "close", lambda close=close: (seen.append(_free(path)), close()))
    if change == "another profile":
        engine.on_session_start("t", platform="cli", context_length=200_000, hermes_home=str(homes[1]))
        engine.ingest([{"role": "user", "content": "hello"}])
        _read_directly(homes[1] / "lcm.db")
        assert _free(homes[1] / "lcm.db") == NONE
    assert (seen, _free(path)) == (([NONE, NONE], BOTH) if change == "another profile" else ([], NONE))
    engine.shutdown()
    assert seen == [NONE, NONE]
    assert [_free(home / "lcm.db") for home in homes if (home / "lcm.db").exists()] in ([BOTH], [BOTH, BOTH])


def test_a_recall_does_not_give_them_back(tmp_path, monkeypatch):
    """It works on a copy of the store object, with a connection of its own, and throws that away."""
    path = tmp_path / "lcm.db"
    engine = LCMEngine(config=LCMConfig(database_path=str(path)), hermes_home=str(tmp_path))
    engine.on_session_start("s", platform="cli", context_length=200_000)
    engine.ingest([{"role": "user", "content": "a garden path"}])
    binds, bind = [], RetrievalContext.bind
    monkeypatch.setattr(RetrievalContext, "bind", lambda *args: (binds.append(None), bind(*args))[1])
    assert json.loads(engine.handle_tool_call("lcm_recall", {"query": "garden"}))["total_results"] == 1
    assert binds, "the copy is gone: this test can go too"
    gc.collect()
    _read_directly(path)
    assert _free(path) == NONE
    engine.shutdown()
    assert _free(path) == BOTH


def test_a_normal_end_leaves_the_same_files_as_without_the_locks(tmp_path):
    """SQLite writes the log back and removes it. (Apple's keeps it, also without the locks.)"""
    for folder, opened in (("without", MessageStore), ("with", _open)):
        (tmp_path / folder).mkdir()
        store = opened(tmp_path / folder / "lcm.db")
        _append(store, "hello")
        store.close()
    assert sorted(os.listdir(tmp_path / "with")) == sorted(os.listdir(tmp_path / "without"))


def test_it_opens_no_file_of_its_own(tmp_path):
    before = _open_files()
    store = MessageStore(tmp_path / "lcm.db")
    plain = _open_files()
    store.hold_locks()
    assert len(store._file_locks) == 2 and _open_files() == plain
    store.close()
    assert _open_files() == before


def test_it_works_when_the_process_can_open_no_more_files(tmp_path):
    """And behind many other open files."""
    resource = pytest.importorskip("resource")
    closed = {}
    for name in ("without", "with"):
        (tmp_path / name).mkdir()
        others = [os.open(os.devnull, os.O_RDONLY) for _ in range(300)]
        store = MessageStore(tmp_path / name / "lcm.db")
        _append(store, "hello")
        limits = resource.getrlimit(resource.RLIMIT_NOFILE)
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (max(others) + 50, limits[1]))
            with pytest.raises(OSError, match="Too many open files"):
                while True:
                    others.append(os.open(os.devnull, os.O_RDONLY))
            if name == "with":
                store.hold_locks()
                for _ in range(20):  # room for another process to look
                    os.close(others.pop())
                _read_directly(store.db_identity)
                assert _free(store.db_identity) == NONE
                others += [os.open(os.devnull, os.O_RDONLY) for _ in range(20)]
            store.close()
        finally:
            resource.setrlimit(resource.RLIMIT_NOFILE, limits)
            for handle in others:
                os.close(handle)
        closed[name] = sorted(os.listdir(tmp_path / name))
    assert closed["with"] == closed["without"]


def test_another_connection_keeps_its_locks_when_the_engine_closes(tmp_path):
    path = tmp_path / "lcm.db"
    store, dag = _open(path), SummaryDAG(path)
    store.close()
    assert _free(path) == NONE
    dag.close()
    assert _free(path) == BOTH


@pytest.mark.parametrize("deleted", [False, True])
def test_another_connection_keeps_its_write_lock_when_the_engine_closes(tmp_path, deleted):
    """Also when somebody has deleted the -shm file by hand: the programs that have it open go on with it."""
    path = tmp_path / "lcm.db"
    store, helper = _open(path), sqlite3.connect(path, isolation_level=None)
    helper.execute("SELECT count(*) FROM metadata").fetchone()
    _read_directly(path)
    helper.execute("BEGIN IMMEDIATE")
    other = subprocess.Popen([sys.executable, "-I", "-c", f"""import fcntl, os, sys
shm = os.open(sys.argv[1], os.O_RDWR)
print("open", flush=True)
sys.stdin.readline()
fcntl.lockf(shm, fcntl.LOCK_EX | fcntl.LOCK_NB, 1, {WRITE_LOCK})
""", f"{path}-shm"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert other.stdout.readline() == "open\n"
    if deleted:
        os.unlink(f"{path}-shm")
    store.close()
    assert "BlockingIOError" in other.communicate("now\n", timeout=60)[1]
    helper.execute("ROLLBACK")
    helper.close()


def test_a_connection_that_has_the_store_for_itself_keeps_it(tmp_path):
    """The folder was replaced while the store was opening. The locks then go for the new file, and are refused there."""
    folder, path = tmp_path / "profile", tmp_path / "profile" / "lcm.db"
    folder.mkdir()
    store = MessageStore(path)
    folder.rename(tmp_path / "aside")
    folder.mkdir()
    MessageStore(path).close()
    alone = sqlite3.connect(path)
    alone.execute("PRAGMA locking_mode = EXCLUSIVE")
    alone.execute("INSERT INTO metadata VALUES ('alone', '1')")
    alone.commit()
    (folder / "lcm.db-shm").touch()  # left over from a crash; this connection does not use it
    store.hold_locks()
    store.close()
    other = subprocess.run([sys.executable, "-I", "-c", """import fcntl, os, sys
fcntl.lockf(os.open(sys.argv[1], os.O_RDWR), fcntl.LOCK_SH | fcntl.LOCK_NB, 510, 0x40000002)
""", path], capture_output=True, text=True, timeout=60)
    assert "BlockingIOError" in other.stderr
    alone.close()


def test_it_never_asks_for_a_file_alone(tmp_path, monkeypatch):
    """Another program that opens the store at that moment would be told that it is locked."""
    kinds, lock_handles = [], bootstrap._lock_handles
    monkeypatch.setattr(bootstrap, "_lock_handles",
                        lambda locks, kind, **kwargs: (kinds.append(kind), lock_handles(locks, kind, **kwargs))[1])
    for _ in range(3):
        _open(tmp_path / "lcm.db").close()
    assert set(kinds) == {fcntl.F_RDLCK, fcntl.F_UNLCK}


def test_a_handle_that_takes_no_lock_is_left_out(tmp_path):
    """Other code has the file open for writing only, so a shared lock is impossible there. SQLite's handles get theirs."""
    path = tmp_path / "lcm.db"
    store = MessageStore(path)
    foreign = os.open(path, os.O_WRONLY)
    store.hold_locks()
    os.close(foreign)  # this drops SQLite's own locks, like any other close
    assert _free(path) == NONE
    store.close()


def test_the_search_stops_other_threads_only_for_open_handles(tmp_path, monkeypatch):
    """``os.fstat`` gives up the interpreter lock, and beside busy threads it can take long to get it back."""
    asked, fstat = [], os.fstat
    store = MessageStore(tmp_path / "lcm.db")
    monkeypatch.setattr(bootstrap.os, "fstat", lambda handle: (asked.append(handle), fstat(handle))[1])
    store.hold_locks()
    monkeypatch.undo()
    assert len(store._file_locks) == 2 and len(asked) <= _open_files()
    store.close()


def test_a_foreign_handle_that_cannot_be_asked_does_not_matter(tmp_path, monkeypatch):
    """For example a file on a network folder that is gone."""
    path = tmp_path / "lcm.db"
    foreign, fstat = os.open(os.devnull, os.O_RDONLY), os.fstat

    def ask(handle):
        if handle == foreign:
            raise OSError(errno.ESTALE, "Stale file handle")
        return fstat(handle)

    monkeypatch.setattr(bootstrap.os, "fstat", ask)
    store = _open(path)
    _read_directly(path)
    assert _free(path) == NONE
    store.close()
    monkeypatch.undo()
    assert _free(path) == BOTH
    os.close(foreign)


def _at_lock(monkeypatch, action):
    """Run ``action`` with the number of the step before and after each system call for a lock."""
    steps, call = [], fcntl.fcntl

    def observed(*args):
        steps.append(None)
        action(len(steps))
        result = call(*args)
        steps.append(None)
        action(len(steps))
        return result

    monkeypatch.setattr(bootstrap.fcntl, "fcntl", observed)


@pytest.mark.parametrize("moment", [1, 2, 3, 4])
def test_an_interrupt_leaves_nothing_behind(tmp_path, monkeypatch, moment):
    """Ctrl+C before or after one of the two locks is set: the close cleans up as always."""
    before = list(bootstrap._store_locks)
    path = tmp_path / "lcm.db"
    store = MessageStore(path)

    def interrupt(step):
        if step == moment:
            raise KeyboardInterrupt

    _at_lock(monkeypatch, interrupt)
    with pytest.raises(KeyboardInterrupt):
        store.hold_locks()
    monkeypatch.undo()
    store.close()
    assert _left_behind(before) == []
    assert _free(path) == BOTH


def _without_a_deadlock(monkeypatch, function):
    monkeypatch.setattr(bootstrap, "_store_locks_guard", type(bootstrap._store_locks_guard)())  # stays taken if this fails
    done = []
    thread = threading.Thread(target=lambda: done.append(function()), daemon=True)
    thread.start()
    thread.join(30)
    assert done, "the thread waits for itself, or failed"
    return done[0]


def test_a_garbage_collection_can_close_a_store_at_any_moment(tmp_path, monkeypatch):
    store = _open(tmp_path / "lcm.db")

    def collect():
        with bootstrap._store_locks_guard:
            store.close()

    _without_a_deadlock(monkeypatch, collect)
    assert store._conn is None


@pytest.mark.parametrize("moment", range(1, 7))
def test_a_close_while_another_engine_takes_the_locks_takes_nothing_from_it(tmp_path, monkeypatch, moment):
    """The same collection in the middle of ``hold_store_locks``: there are three handles, two of lcm.db and one of -shm."""
    path = tmp_path / "lcm.db"
    old, new, seen = _open(path), MessageStore(path), []

    def collect(step):
        if step == moment and not seen:
            seen.append(step)
            old.close()

    _at_lock(monkeypatch, collect)
    _without_a_deadlock(monkeypatch, new.hold_locks)
    monkeypatch.undo()
    assert seen and old._conn is None and len(new._file_locks) == 2
    _read_directly(path)
    assert _free(path) == NONE
    new.close()
    assert _free(path) == BOTH


def test_not_outside_wal_mode(tmp_path):
    """There every commit needs the database for itself. A -shm file can still lie there from before."""
    path = tmp_path / "plain.db"
    conn = sqlite3.connect(path, timeout=0)
    conn.execute("CREATE TABLE t(x)")
    (tmp_path / "plain.db-shm").touch()
    locks = {}
    bootstrap.hold_store_locks(conn, str(path), locks)
    assert not locks
    conn.execute("INSERT INTO t VALUES (1)")
    conn.commit()
    conn.close()


@pytest.mark.parametrize("state", ["no fcntl", "not supported", "in memory"])
def test_without_such_locks_the_store_works_as_before(tmp_path, monkeypatch, state):
    before = list(bootstrap._store_locks)
    if state == "no fcntl":
        monkeypatch.setattr(bootstrap, "fcntl", None)
    elif state == "not supported":
        def refuse(*args):
            raise OSError(errno.EINVAL, "Invalid argument")
        monkeypatch.setattr(bootstrap.fcntl, "fcntl", refuse)
    store = MessageStore(":memory:" if state == "in memory" else tmp_path / "lcm.db")
    store.hold_locks()
    assert not store._file_locks
    assert _append(store, "hello") == 1
    store.close()
    assert _left_behind(before) == []


class TestFork:
    pytestmark = forks

    @pytest.mark.parametrize("closes", ["the store of its parent", "a store of its own"])
    def test_it_leaves_the_locks_to_its_parent(self, tmp_path, closes):
        path = tmp_path / "lcm.db"
        store = _open(path)
        close = store.close if closes == "the store of its parent" else lambda: _open(path).close()
        assert _ended(_in_fork(close)) == 0
        _read_directly(path)
        assert _free(path) == NONE
        store.close()
        assert _free(path) == BOTH

    def test_nobody_deletes_the_log_under_a_store_of_its_own(self, tmp_path):
        """Without the guard it has no real lock at all: SQLite in the child thinks that it has those of its parent."""
        path = tmp_path / "lcm.db"
        store = _open(path)
        opened, closed = os.pipe(), os.pipe()

        def child():
            own = _open(path)
            os.close(closed[1])
            os.close(opened[1])
            os.read(closed[0], 1)  # until the parent has closed its store
            _read_directly(path)
            assert not _free(path) & 1  # the database; -shm is open once for both, and the parent has unlocked it
            own.close()

        process = _in_fork(child)
        os.close(opened[1])
        os.read(opened[0], 1)  # until the child has opened its own
        store.close()
        os.close(closed[1])
        assert _ended(process) == 0
        os.close(opened[0])
        os.close(closed[0])

    def test_an_idle_one_whose_parent_crashed_does_no_harm(self, tmp_path):
        """It still has SQLite's handles, so the locks stay. Other programs take it for one more user of the store."""
        path = tmp_path / "lcm.db"
        read, write = os.pipe()

        def parent():
            store = _open(path)
            _append(store, "hello")
            if not os.fork():
                os.close(write)
                os.read(read, 1)  # an idle process that lives on
            os._exit(0)  # the store is still open

        assert _ended(_in_fork(parent)) == 0
        os.close(read)
        assert _free(path) == NONE
        for visit in range(3):
            assert _run(OTHER_PROGRAM, path, f"visit-{visit}") == 0
        store = _open(path)
        assert _append(store, "again") == 2
        store.close()
        os.close(write)
        until = time.monotonic() + 30
        while _free(path) != BOTH and time.monotonic() < until:
            time.sleep(0.05)
        assert _free(path) == BOTH
        with sqlite3.connect(path) as check:
            assert check.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
            assert check.execute("SELECT count(*) FROM metadata WHERE key LIKE 'visit-%'").fetchone() == (3,)


BACKUP = """import sqlite3, sys
store, backup = sqlite3.connect(sys.argv[1]), sqlite3.connect(sys.argv[2])
store.backup(backup)
backup.execute("PRAGMA journal_mode=DELETE")
backup.close()
store.close()
"""
CHECK = """import sqlite3, sys
store = sqlite3.connect(sys.argv[1])
whole = store.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
sys.exit(0 if whole and (sys.argv[2] == "any" or store.execute("SELECT count(*) FROM messages").fetchone()[0] == int(sys.argv[2])) else 1)
"""


def _replace_under(store, path, how):
    """Somebody restores a backup over the store, or deletes it, while ``store`` has it open, and deletes the log only."""
    for n in range(30):
        _append(store, f"message {n} " * 300)
    assert _run(BACKUP, path, f"{path}.backup") == 0
    for n in range(40):
        _append(store, f"later {n} " * 300)
    if how == "a backup":
        os.replace(f"{path}.backup", path)
    else:
        os.unlink(path)
    os.unlink(f"{path}-wal")
    return 30 if how == "a backup" else 0


@pytest.mark.parametrize("how", ["a backup", "nothing"])
@pytest.mark.parametrize("closes_first", ["the old one", "the new one"])
def test_a_store_replaced_under_an_open_one_opens_as_without_the_guard(tmp_path, how, closes_first):
    """SQLite resets an old -shm only when nobody holds its byte 128; it does not see its own process' locks there, but
    it sees ours. The old store's locks are on a file that is gone from the path, so the next opening lets go of them.

    When the old store closes first, SQLite's close of the moved store removes the new one's log: the new turn is lost,
    as without the guard. Only the file is checked then."""
    path = tmp_path / "lcm.db"
    old = _open(path)
    rows = _replace_under(old, path, how)
    new = _open(path)
    assert old._file_locks == {}
    _append(new, "after the restore")
    for store in ((old, new) if closes_first == "the old one" else (new, old)):
        store.close()
    assert _free(path) == BOTH
    assert _run(CHECK, path, rows + 1 if closes_first == "the new one" else "any") == 0


def test_a_linked_store_replaced_under_an_open_one_opens_as_without_the_guard(tmp_path):
    """lcm.db is a link to a file elsewhere: SQLite keeps -shm beside the real file, and so does the check."""
    real = tmp_path / "disk" / "lcm.db"
    link = tmp_path / "home" / "lcm.db"
    real.parent.mkdir()
    link.parent.mkdir()
    link.symlink_to(real)
    old = _open(link)
    rows = _replace_under(old, real, "a backup")
    new = _open(link)
    assert old._file_locks == {}
    _append(new, "after the restore")
    new.close()
    old.close()
    assert _free(real) == BOTH
    assert _run(CHECK, real, rows + 1) == 0


def test_a_store_replaced_before_its_locks_are_set_gets_none(tmp_path):
    """As Hermes' lockguard: a lock only on files that this process has open. The database at the path is not one."""
    path = tmp_path / "lcm.db"
    old = MessageStore(path)
    rows = _replace_under(old, path, "a backup")
    old.hold_locks()
    assert old._file_locks == {}
    new = _open(path)
    _append(new, "after the restore")
    new.close()
    old.close()
    assert _free(path) == BOTH
    assert _run(CHECK, path, rows + 1) == 0


def test_any_connection_by_path_lets_go_of_a_replaced_store(tmp_path):
    """Not only an engine: a checkpoint's own connection or a recall opens the path too."""
    path = tmp_path / "lcm.db"
    old = _open(path)
    rows = _replace_under(old, path, "a backup")
    with sqlite3.connect(f"{path.as_uri()}?mode=rw", uri=True) as conn:
        assert conn.execute("SELECT count(*) FROM messages").fetchone()[0] == rows
    conn.close()
    assert old._file_locks == {}
    old.close()
    assert _run(CHECK, path, rows) == 0


@pytest.mark.parametrize("spelling", ["a missing folder and ..", "a URI with a tab in a folder name",
                                      "a URI with an encoded NUL"])
def test_the_check_reads_the_path_as_sqlite_does(tmp_path, spelling):
    folder = tmp_path / ("with\ttab" if "tab" in spelling else "plain")
    folder.mkdir()
    path = folder / "lcm.db"
    old = _open(path)
    rows = _replace_under(old, path, "a backup")
    if "URI" in spelling:
        conn = sqlite3.connect(f"file:{path}{'%00junk' if 'NUL' in spelling else ''}?mode=rw", uri=True)
    else:
        conn = sqlite3.connect(str(folder / "missing" / ".." / "lcm.db"))
    assert conn.execute("SELECT count(*) FROM messages").fetchone()[0] == rows
    conn.close()
    assert old._file_locks == {}
    old.close()
    assert _run(CHECK, path, rows) == 0


def test_the_warning_comes_after_the_release_and_outside_the_guard(tmp_path):
    """A log handler can fail, or open a database of its own from another thread: neither may stop the release."""
    seen = []

    class Handler(logging.Handler):
        def emit(self, record):
            other = threading.Thread(target=lambda: seen.append(bootstrap._store_locks_guard.acquire(timeout=2)
                                                                and bootstrap._store_locks_guard.release() is None))
            other.start()
            other.join()
            raise OSError("the log folder is gone")

    handler = Handler(logging.WARNING)
    bootstrap.logger.addHandler(handler)
    try:
        path = tmp_path / "lcm.db"
        old = _open(path)
        rows = _replace_under(old, path, "a backup")
        new = _open(path)
    finally:
        bootstrap.logger.removeHandler(handler)
    assert seen == [True] and old._file_locks == {}
    _append(new, "after the restore")
    new.close()
    old.close()
    assert _run(CHECK, path, rows + 1) == 0


def test_another_opening_of_the_same_store_keeps_the_locks(tmp_path):
    path = tmp_path / "lcm.db"
    first = _open(path)
    second = MessageStore(path)
    second.close()
    with sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True) as conn:
        conn.execute("SELECT 1")
    conn.close()
    assert len(first._file_locks) == 2
    _read_directly(path)
    assert _free(path) == NONE
    first.close()
    assert _free(path) == BOTH


@pytest.mark.parametrize("database", [object(), ":memory:", "", b"\xff/lcm.db", "file:?mode=memory"])
def test_the_check_never_stops_an_opening(tmp_path, database):
    store = _open(tmp_path / "lcm.db")
    bootstrap._let_go_of_a_replaced_store("sqlite3.connect", (database,))
    bootstrap._let_go_of_a_replaced_store("sqlite3.connect", ())
    assert len(store._file_locks) == 2
    store.close()


def test_the_check_logs_nothing_for_other_files(tmp_path, caplog):
    store = _open(tmp_path / "lcm.db")
    caplog.set_level(logging.DEBUG, logger="hermes_lcm")
    caplog.set_level(logging.DEBUG, logger=bootstrap.__name__)
    other = tmp_path / "state.db"  # no -shm next to it, as in Hermes' own database before its first opening
    sqlite3.connect(other).close()
    sqlite3.connect(tmp_path / "lcm.db").close()
    assert [r for r in caplog.records if r.name == bootstrap.__name__] == []
    assert len(store._file_locks) == 2
    store.close()


def test_a_second_copy_of_the_plugin_adds_no_second_hook(tmp_path, monkeypatch):
    import importlib
    from pathlib import Path

    from tests.recorder_replay import load_plugin, unload_plugin

    _open(tmp_path / "first.db").close()  # this copy's hook is in place
    def refuse(hook):
        raise AssertionError("a second audit hook")

    monkeypatch.setattr(bootstrap.sys, "addaudithook", refuse)
    copy = load_plugin(Path(bootstrap.__file__).parent, prefix="lcm_second_copy")
    try:
        store = importlib.import_module(copy.__name__ + ".store").MessageStore(tmp_path / "lcm.db")
        store.hold_locks()
        assert len(store._file_locks) == 2  # its locks, with the one hook of the process
        _replace_under(store, str(tmp_path / "lcm.db"), "a backup")
        sqlite3.connect(tmp_path / "lcm.db").close()  # an opening of the replaced store lets go of the copy's locks
        assert not any(store._file_locks is locks for locks in sys.modules[copy.__name__ + ".db_bootstrap"]._store_locks)
        store.close()
    finally:
        unload_plugin(copy)


def test_no_locks_when_the_hook_is_refused_without_an_error(tmp_path, monkeypatch):
    """Another hook that answers the event of a new hook with a RuntimeError: addaudithook returns, and adds nothing."""
    monkeypatch.setattr(bootstrap, "_watching_for_replaced_stores", False)
    registry = type(sqlite3)("_lcm_x_sqlite_audit")
    registry.guard = threading.RLock()
    monkeypatch.setitem(sys.modules, registry.__name__, registry)
    monkeypatch.setattr(registry, "_lcm_x_store_hook_refused", False, raising=False)
    monkeypatch.setattr(bootstrap.sys, "addaudithook", lambda hook: None)
    path = tmp_path / "lcm.db"
    store = MessageStore(path)
    store.hold_locks()
    assert store._file_locks == {} and bootstrap._watching_for_replaced_stores is False
    assert not hasattr(registry, "_lcm_x_store_checks")
    _read_directly(path)
    assert _free(path) == BOTH  # as without the guard
    store.close()


def test_a_refused_probe_adds_no_second_hook(tmp_path, monkeypatch):
    """Another hook refuses the probe's event: no locks, now or at the next opening, and no hook added each time."""
    added, audit = [], sys.audit

    def veto(event, *args):
        if event == "sqlite3.connect":
            raise RuntimeError("refused")
        audit(event, *args)

    monkeypatch.setattr(bootstrap, "_watching_for_replaced_stores", False)
    registry = type(sqlite3)("_lcm_x_sqlite_audit")
    registry.guard = threading.RLock()
    monkeypatch.setitem(sys.modules, registry.__name__, registry)
    monkeypatch.setattr(registry, "_lcm_x_store_hook_refused", False, raising=False)
    monkeypatch.setattr(bootstrap.sys, "addaudithook", added.append)
    monkeypatch.setattr(bootstrap.sys, "audit", veto)
    for name in ("a.db", "b.db"):
        store = MessageStore(tmp_path / name)
        store.hold_locks()
        assert store._file_locks == {}
        store.close()
    assert len(added) == 1


def test_no_locks_without_the_check_for_a_replaced_store(tmp_path, monkeypatch):
    def refuse(hook):
        raise ValueError("no more hooks")

    monkeypatch.setattr(bootstrap, "_watching_for_replaced_stores", False)
    registry = type(sqlite3)("_lcm_x_sqlite_audit")
    registry.guard = threading.RLock()
    monkeypatch.setitem(sys.modules, registry.__name__, registry)
    monkeypatch.setattr(bootstrap.sys, "addaudithook", refuse)
    path = tmp_path / "lcm.db"
    store = MessageStore(path)
    store.hold_locks()
    assert store._file_locks == {} and bootstrap._watching_for_replaced_stores is False
    _read_directly(path)
    assert _free(path) == BOTH  # as without the guard
    store.close()
