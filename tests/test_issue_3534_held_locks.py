"""#3534: a message store keeps SQLite's two long-lived locks where no other code in its process can drop them."""
from __future__ import annotations

import os
import sqlite3
import subprocess
import sys

import pytest

import hermes_lcm.db_bootstrap as bootstrap
from hermes_lcm.store import MessageStore

fcntl = pytest.importorskip("fcntl")

# SQLite asks for this lock when it closes a store. It gets it only when nobody else has the store open, and deletes the
# log then. The exit code says whether another process would get it now.
LAST_ONE = """import fcntl, os, sys
for suffix, start, length in (("", 0x40000002, 510), ("-shm", 128, 1)):
    if os.path.exists(sys.argv[1] + suffix):
        try:
            fcntl.lockf(os.open(sys.argv[1] + suffix, os.O_RDWR), fcntl.LOCK_EX | fcntl.LOCK_NB, length, start)
        except OSError:
            sys.exit(3)
"""
OTHER_PROGRAM = """import sqlite3, sys
store = sqlite3.connect(sys.argv[1], timeout=30)
store.execute("INSERT INTO metadata VALUES (?, ?)", (sys.argv[2], "x" * 9000))  # enough to need new pages
store.commit()
store.close()
"""


def _run(code, *args):
    return subprocess.run([sys.executable, "-I", "-c", code, *map(str, args)], timeout=60).returncode


def _would_be_last(path):
    return {0: True, 3: False}[_run(LAST_ONE, path)]


def _read_directly(path):
    """What a copy, a hash or an export of the folder does."""
    for suffix in ("", "-wal", "-shm"):
        with open(f"{path}{suffix}", "rb") as file:
            file.read(100)


def _append(store, text):
    return store.append("s", {"role": "user", "content": text})


def test_after_a_direct_read_another_program_does_not_take_itself_for_the_last_one(tmp_path):
    path = tmp_path / "lcm.db"
    store = MessageStore(path)
    try:
        assert store._holds_store_locks is True
        assert not _would_be_last(path)
        _read_directly(path)
        assert not _would_be_last(path)
    finally:
        store.close()


def test_the_store_stays_whole_when_another_program_comes_and_goes(tmp_path):
    """The gateway writes now and then, a script copies the files, a command line program writes and leaves.

    Without the locks it deletes the log in use when it leaves, and both programs give out the same new pages.
    (Apple's SQLite never deletes the log, so there this test passes either way.)
    """
    path = tmp_path / "lcm.db"
    store = MessageStore(path)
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
    first, second = MessageStore(path), MessageStore(path)
    _append(first, "hello")
    first.close()
    first.close()  # counted once
    assert not _would_be_last(path)
    second.close()
    assert _would_be_last(path)
    third = MessageStore(path)  # opens again, also when SQLite made new files
    try:
        _read_directly(path)
        assert not _would_be_last(path)
        assert _append(third, "again") == 2
    finally:
        third.close()


def test_many_openings_keep_at_most_two_files_open(tmp_path):
    path = tmp_path / "lcm.db"
    fds = "/dev/fd" if sys.platform == "darwin" else "/proc/self/fd"
    MessageStore(path).close()
    before = len(os.listdir(fds))
    for _ in range(10):
        MessageStore(path).close()
    assert len(os.listdir(fds)) <= before


def test_not_outside_wal_mode(tmp_path):
    """There every commit needs the database for itself."""
    path = str(tmp_path / "plain.db")
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE t(x)")
    assert bootstrap.hold_store_locks(conn, path) is False
    conn.execute("INSERT INTO t VALUES (1)")
    conn.commit()
    conn.close()


@pytest.mark.parametrize("state", ["no fcntl", "not supported", "in memory"])
def test_without_such_locks_the_store_works_as_before(tmp_path, monkeypatch, state):
    if state == "no fcntl":
        monkeypatch.setattr(bootstrap, "fcntl", None)
    elif state == "not supported":
        def refuse(*args):
            raise OSError(22, "Invalid argument")
        monkeypatch.setattr(bootstrap, "_set_store_lock", refuse)
    store = MessageStore(":memory:" if state == "in memory" else tmp_path / "lcm.db")
    assert store._holds_store_locks is False
    assert _append(store, "hello") == 1
    store.close()


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
@pytest.mark.filterwarnings("ignore:.*multi-threaded.*:DeprecationWarning")
def test_a_forked_process_leaves_the_locks_to_its_parent(tmp_path):
    path = tmp_path / "lcm.db"
    store = MessageStore(path)
    child = os.fork()
    if not child:
        code = 1
        try:
            store.close()
            code = 0
        finally:
            os._exit(code)
    try:
        assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 0
        _read_directly(path)
        assert not _would_be_last(path)
    finally:
        store.close()
