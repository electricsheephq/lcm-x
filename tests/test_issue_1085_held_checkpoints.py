"""#1085: on an SQLite with the WAL-reset bug, every checkpoint runs while the write lock is held."""

from contextlib import closing
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from hermes_lcm import db_bootstrap as bootstrap
from hermes_lcm.entity_store import EntityStore
from hermes_lcm.sqlite_session import TransactionOwner
from hermes_lcm.sqlite_util import _sqlite_savepoint
from tests.test_connection_recipes import construct

CORE = ("store", "dag", "lifecycle", "rollup", "vector", "query_view")
CONNECT = sqlite3.connect


@pytest.fixture
def affected(monkeypatch):
    monkeypatch.setattr(bootstrap, "sqlite_wal_reset_affected", lambda: True)
    monkeypatch.setattr(bootstrap, "_dispatch_background_integrity_scan", lambda *a, **k: True)
    monkeypatch.setattr(bootstrap, "dispatch_background_stem_backfill", lambda *a, **k: None)


def writer(path, **kwargs):
    conn = bootstrap.writer_connection(str(path), **kwargs)
    bootstrap.configure_connection(conn)
    conn.execute("CREATE TABLE IF NOT EXISTS rows(value TEXT)")
    conn.commit()
    return conn


def lock_probe(path, events):
    """At every checkpoint statement, ask another connection whether somebody holds the write lock."""
    def trace(sql):
        if "wal_checkpoint" in sql.lower():
            with closing(CONNECT(path, timeout=0, isolation_level=None)) as probe:
                try:
                    probe.execute("BEGIN IMMEDIATE")
                except sqlite3.OperationalError:
                    events.append("held")
                else:
                    probe.execute("ROLLBACK")
                    events.append("UNLOCKED")
    return trace


@pytest.fixture
def checkpoints(tmp_path, monkeypatch):
    """What the probe found at every checkpoint that a connection opened during the test ran."""
    events = []
    probe = lock_probe(tmp_path / "lcm.db", events)

    def connect(*args, **kwargs):
        conn = CONNECT(*args, **kwargs)
        conn.set_trace_callback(probe)
        return conn

    monkeypatch.setattr(sqlite3, "connect", connect)
    return events


def test_fixed_sqlite_keeps_its_own_checkpoints(tmp_path, monkeypatch):
    monkeypatch.setattr(bootstrap, "sqlite_wal_reset_affected", lambda: False)
    with closing(writer(tmp_path / "lcm.db")) as conn:
        assert type(conn) is sqlite3.Connection
        assert conn.execute("PRAGMA wal_autocheckpoint").fetchone()[0] == 500
        events = []
        conn.set_trace_callback(events.append)
        bootstrap.held_checkpoint(conn)
        assert events == ["PRAGMA wal_checkpoint(PASSIVE)"]


@pytest.mark.parametrize("kind", [*CORE, "assertion", "trajectory", "entity"])
def test_every_store_writes_and_closes_under_the_rule(tmp_path, affected, checkpoints, kind):
    path = tmp_path / "lcm.db"
    for base in ("store", "dag"):
        construct(base, path).close()
    store = EntityStore(path, profile_key="profile") if kind == "entity" else construct(kind, path)
    conn = store.connection
    assert isinstance(conn, bootstrap.HeldCheckpointConnection)
    assert conn.execute("PRAGMA wal_autocheckpoint").fetchone()[0] == 0
    checkpoints.clear()
    store.close()
    assert checkpoints == (["held"] if kind in CORE else [])


@pytest.mark.parametrize("how", ["commit", "with", "COMMIT", "owner", "savepoint"])
def test_a_large_wal_is_checkpointed_after_a_commit(tmp_path, affected, checkpoints, how):
    path = tmp_path / "lcm.db"
    with closing(writer(path)) as conn:
        rows = [(f"{n}:" + "x" * 80,) for n in range(100)]
        largest = 0
        owner = TransactionOwner(threading.RLock())
        for _ in range(200):
            if how == "with":
                with conn:
                    conn.executemany("INSERT INTO rows VALUES (?)", rows)
            elif how == "savepoint":
                with _sqlite_savepoint(conn), _sqlite_savepoint(conn):
                    conn.executemany("INSERT INTO rows VALUES (?)", rows)
            elif how == "owner":
                with owner.atomic(conn):
                    conn.executemany("INSERT INTO rows VALUES (?)", rows)
            else:
                conn.execute("BEGIN IMMEDIATE")
                conn.executemany("INSERT INTO rows VALUES (?)", rows)
                conn.commit() if how == "commit" else conn.execute("COMMIT")
            largest = max(largest, os.path.getsize(f"{path}-wal"))
        assert set(checkpoints) == {"held"}
        assert 1 <= len(checkpoints) <= 3  # about 1,000 pages in 200 commits: once per 500 pages, not once per commit
        assert largest < 2 * bootstrap.WAL_AUTOCHECKPOINT_PAGES * (4096 + 24)
        assert conn.execute("SELECT count(*) FROM rows").fetchone()[0] == 20_000
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


def test_the_rule_counts_the_pages_since_the_wal_started_over(tmp_path, affected, monkeypatch):
    path = tmp_path / "lcm.db"
    with closing(writer(path)) as conn:
        bootstrap.held_checkpoint(conn)

        def frames():
            return next(n for n in range(1, 99) if not bootstrap._wal_holds(f"{path}-wal", n)) - 1

        conn.execute("INSERT INTO rows VALUES (?)", ("x" * 100_000,))  # more than 20 pages
        conn.commit()
        grown, size = frames(), os.path.getsize(f"{path}-wal")
        assert grown > 20
        bootstrap.held_checkpoint(conn)
        conn.execute("INSERT INTO rows VALUES ('small')")
        conn.commit()
        assert frames() < 5 and os.path.getsize(f"{path}-wal") == size  # the file keeps its length


def test_a_busy_write_lock_skips_and_the_next_commit_catches_up(tmp_path, affected, checkpoints, monkeypatch):
    path = tmp_path / "lcm.db"
    monkeypatch.setattr(bootstrap, "WAL_AUTOCHECKPOINT_PAGES", 1)
    with closing(writer(path)) as conn, closing(sqlite3.connect(path, isolation_level=None)) as other:
        conn.execute("INSERT INTO rows VALUES (?)", ("x" * 50_000,))
        checkpoints.clear()
        real = bootstrap.held_checkpoint
        waits = []
        busy_timeouts = []

        class HolderProbe(sqlite3.Connection):
            def execute(self, sql, *args):
                if sql == "BEGIN IMMEDIATE":
                    busy_timeouts.append(super().execute("PRAGMA busy_timeout").fetchone()[0])
                return super().execute(sql, *args)

        def while_busy(target, wait=0.2):
            waits.append(wait)
            other.execute("BEGIN IMMEDIATE")
            try:
                real(target, wait)
            finally:
                other.execute("ROLLBACK")

        monkeypatch.setattr(bootstrap, "held_checkpoint", while_busy)
        connect = sqlite3.connect
        with monkeypatch.context() as patch:
            patch.setattr(sqlite3, "connect", lambda *a, **k: connect(*a, factory=HolderProbe, **k))
            started = time.monotonic()
            conn.commit()
        assert waits and all(wait == 0 for wait in waits), waits
        assert busy_timeouts == [0]
        assert checkpoints == []
        assert time.monotonic() - started < 2
        started = time.monotonic()
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            while_busy(conn)  # a close waits a moment, then leaves the WAL as it is
        assert checkpoints == [] and time.monotonic() - started < 1
        monkeypatch.setattr(bootstrap, "held_checkpoint", real)
        conn.execute("INSERT INTO rows VALUES ('next')")
        conn.commit()
        assert checkpoints == ["held"]


def test_leaving_wal_mode_never_checkpoints_without_the_lock(tmp_path, affected, checkpoints):
    from hermes_lcm.claude_code_store import to_rollback_journal

    path = tmp_path / "lcm.db"
    with closing(writer(path)) as conn, closing(sqlite3.connect(path, isolation_level=None)) as other:
        conn.execute("PRAGMA busy_timeout=0")
        other.execute("BEGIN IMMEDIATE")
        assert not to_rollback_journal(conn, attempts=1)
        assert checkpoints == []  # a TRUNCATE would go on without the lock here
        other.execute("ROLLBACK")
        other.close()
        assert to_rollback_journal(conn)
        assert checkpoints == ["held"]
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "delete"


def test_no_checkpoint_inside_a_transaction_and_no_lock_left_behind(tmp_path, affected, checkpoints):
    path = tmp_path / "lcm.db"
    with closing(writer(path)) as conn:
        conn.execute("INSERT INTO rows VALUES ('open')")
        bootstrap.held_checkpoint(conn)
        assert checkpoints == [] and conn.in_transaction
        conn.rollback()
        bootstrap.held_checkpoint(conn)
        assert checkpoints == ["held"]
        with closing(sqlite3.connect(path)) as foreign:  # a connection that is not ours is never checkpointed
            bootstrap.held_checkpoint(foreign)
        assert checkpoints == ["held"]
        with closing(sqlite3.connect(path, timeout=0)) as probe:
            probe.execute("BEGIN IMMEDIATE")


def test_another_thread_can_write_on_the_same_connection_during_a_checkpoint(tmp_path, affected, monkeypatch):
    """Threads share a store's connection, and not every caller takes the store's lock first."""
    result = []

    def write():
        try:
            conn.execute("INSERT INTO rows VALUES ('second thread')")
            result.append("written")
        except sqlite3.OperationalError as exc:
            result.append(str(exc))

    class Holder(sqlite3.Connection):
        def execute(self, sql, *args):
            cursor = super().execute(sql, *args)
            if sql == "BEGIN IMMEDIATE":
                thread.start()
                time.sleep(0.3)  # the other thread's write now waits for the lock that this connection holds
            return cursor

    with closing(writer(tmp_path / "lcm.db", check_same_thread=False)) as conn:
        conn.execute("PRAGMA busy_timeout=3000")
        thread = threading.Thread(target=write)
        monkeypatch.setattr(sqlite3, "connect", lambda *a, **k: CONNECT(*a, factory=Holder, **k))
        started = time.monotonic()
        bootstrap.held_checkpoint(conn)
        thread.join()
        assert result == ["written"] and time.monotonic() - started < 2
        conn.rollback()


def test_a_store_behind_a_link_is_checkpointed(tmp_path, affected, checkpoints, monkeypatch):
    """SQLite keeps the WAL beside the real file, not beside the link."""
    monkeypatch.setattr(bootstrap, "WAL_AUTOCHECKPOINT_PAGES", 1)
    (tmp_path / "real").mkdir()
    (tmp_path / "lcm.db").symlink_to(tmp_path / "real" / "store.db")
    with closing(writer(tmp_path / "lcm.db")) as conn:
        checkpoints.clear()
        conn.execute("INSERT INTO rows VALUES ('x')")
        conn.commit()
        assert checkpoints == ["held"]


def test_a_store_that_was_moved_away_is_not_created_again(tmp_path, affected, monkeypatch):
    path = tmp_path / "lcm.db"
    monkeypatch.setattr(bootstrap, "WAL_AUTOCHECKPOINT_PAGES", 1)
    with closing(writer(path)) as conn:
        path.rename(tmp_path / "moved.db")
        with pytest.raises(sqlite3.OperationalError, match="unable to open"):
            bootstrap.held_checkpoint(conn)
        conn.execute("INSERT INTO rows VALUES ('after the move')")
        conn.commit()  # tries a checkpoint too, and ignores the error
        assert not path.exists()


def test_every_direct_writer_follows_the_rule(tmp_path, monkeypatch):
    from hermes_lcm import command, unended_catchup
    from hermes_lcm.config import LCMConfig
    from hermes_lcm.store import MessageStore, build_message_fts_spec, build_message_stem_fts_spec

    monkeypatch.setattr(bootstrap, "sqlite_wal_reset_affected", lambda: True)
    with monkeypatch.context() as setup:
        setup.setattr(bootstrap, "dispatch_background_stem_backfill", lambda *a: None)
        setup.setattr(bootstrap, "_dispatch_background_integrity_scan", lambda *a, **k: True)
        store = MessageStore(tmp_path / "lcm.db")
    path, wrote, checkpoints = str(store.db_path), [], []
    probe = lock_probe(path, checkpoints)

    def connect(database, *args, **kwargs):
        conn = CONNECT(database, *args, **kwargs)

        def trace(sql):
            if str(database) == path and sql.lstrip().upper().startswith(("INSERT", "UPDATE", "DELETE", "CREATE", "DROP")):
                wrote.append(type(conn))
            probe(sql)
        conn.set_trace_callback(trace)
        return conn

    monkeypatch.setattr(sqlite3, "connect", connect)
    try:
        command._record_embedding_catchup(path, "summary", "probe", 1)
        command._record_embedding_catchup(path, "chunk", "probe", 1, scan_state={})
        with monkeypatch.context() as repair:  # the schema stamp repair, up to its first write
            def first_write(conn, apply):
                wrote.append(type(conn))
                raise sqlite3.Error("stop here")
            repair.setattr(command, "_classify_schema_stamp", lambda _path: {"status": "dry-run"})
            repair.setattr(command, "backup_database", lambda _engine: {"ok": True, "db_path": path, "backup_path": "none", "backup_size": 0})
            repair.setattr(command, "remediate_interim_schema_stamp", first_write)
            assert "stop here" in command._doctor_repair_schema_stamp_apply_text(SimpleNamespace(_store=store))
        bootstrap._record_scan_started(store.connection, build_message_fts_spec(), now=1)
        store.connection.commit()
        bootstrap._run_background_integrity_scan(path, build_message_fts_spec(), 1)
        with monkeypatch.context() as fail:  # the scan's clean-up connection
            fail.setattr(bootstrap, "check_external_content_fts_integrity",
                         lambda *a: (_ for _ in ()).throw(sqlite3.OperationalError("injected")))
            bootstrap._run_background_integrity_scan(path, build_message_fts_spec(), 1)
        bootstrap._run_stem_backfill(path, build_message_stem_fts_spec(), "probe")
        bootstrap._dispatch_background_integrity_scan(store.connection, build_message_fts_spec(), now=100)
        bootstrap.join_background_integrity_scans(5)
        bootstrap.dispatch_background_stem_backfill(store.connection, build_message_stem_fts_spec())
        bootstrap.join_background_stem_backfills(5)
        host_path = tmp_path / "state.db"
        CONNECT(host_path).close()
        unended_catchup._catch_up(None, LCMConfig(), str(tmp_path), path, str(host_path),
                                  "bound", "cli", 1000, None, "default", 100)
        assert len(wrote) >= 10 and set(wrote) == {bootstrap.HeldCheckpointConnection}
        assert "UNLOCKED" not in checkpoints
    finally:
        store.close()


WORKER = r'''
import pathlib, sys, time, types
root, path, mode = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
package = types.ModuleType("hermes_lcm"); package.__path__ = [str(root)]; sys.modules["hermes_lcm"] = package
sys.path.insert(0, str(root))
from hermes_lcm import db_bootstrap
from tests.test_connection_recipes import construct
db_bootstrap.sqlite_wal_reset_affected = lambda: True
db_bootstrap.WAL_AUTOCHECKPOINT_PAGES = 4
db_bootstrap._dispatch_background_integrity_scan = lambda *a, **k: True
db_bootstrap.dispatch_background_stem_backfill = lambda *a, **k: None
if mode == "writer":
    store = construct("store", path)
    for n in range(300):
        with store.atomic():
            store.connection.execute("INSERT INTO committed_rows VALUES (?,?)", (mode, n))
    store.close()
else:
    for n in range(120):
        store = construct(("store", "dag", "lifecycle", "rollup", "vector", "query_view")[n % 6], path)
        store.connection.execute("INSERT INTO committed_rows VALUES (?,?)", (mode, n))
        store.connection.commit()
        store.close()
'''


def test_two_processes_write_and_close_without_damage(tmp_path):
    path = tmp_path / "lcm.db"
    for kind in CORE:
        construct(kind, path).close()
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE committed_rows(who TEXT, n INTEGER, PRIMARY KEY(who,n))")
    root = str(Path(__file__).parents[1])
    processes = [subprocess.Popen([sys.executable, "-B", "-c", WORKER, root, str(path), mode],
                                  stderr=subprocess.PIPE, text=True) for mode in ("writer", "closer")]
    for process in processes:
        _, stderr = process.communicate(timeout=90)
        assert process.returncode == 0, stderr
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT who, n FROM committed_rows ORDER BY who, n").fetchall() == (
            [("closer", n) for n in range(120)] + [("writer", n) for n in range(300)])
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
