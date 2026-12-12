"""#1085: on an SQLite with the WAL-reset bug, every checkpoint runs while the write lock is held."""

from contextlib import closing
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from hermes_lcm import db_bootstrap as bootstrap
from hermes_lcm.sqlite_session import TransactionOwner
from hermes_lcm.sqlite_util import _sqlite_savepoint
from tests.test_connection_recipes import construct

CORE = ("store", "dag", "lifecycle", "rollup", "vector", "query_view")


@pytest.fixture
def affected(monkeypatch):
    monkeypatch.setattr(bootstrap, "sqlite_wal_reset_affected", lambda: True)
    monkeypatch.setattr(bootstrap, "_dispatch_background_integrity_scan", lambda *a, **k: True)
    monkeypatch.setattr(bootstrap, "dispatch_background_stem_backfill", lambda *a, **k: None)


def writer(path):
    conn = bootstrap.writer_connection(str(path))
    bootstrap.configure_connection(conn)
    conn.execute("CREATE TABLE IF NOT EXISTS rows(value TEXT)")
    conn.commit()
    return conn


def lock_probe(path, events):
    """At every checkpoint statement, ask a third connection whether somebody holds the write lock."""
    def trace(sql):
        if "wal_checkpoint" in sql.lower():
            with closing(sqlite3.connect(path, timeout=0, isolation_level=None)) as probe:
                try:
                    probe.execute("BEGIN IMMEDIATE")
                except sqlite3.OperationalError:
                    events.append("held")
                else:
                    probe.execute("ROLLBACK")
                    events.append("UNLOCKED")
    return trace


def test_fixed_sqlite_keeps_its_own_checkpoints(tmp_path, monkeypatch):
    monkeypatch.setattr(bootstrap, "sqlite_wal_reset_affected", lambda: False)
    with closing(writer(tmp_path / "lcm.db")) as conn:
        assert type(conn) is sqlite3.Connection
        assert conn.execute("PRAGMA wal_autocheckpoint").fetchone()[0] == 500
        events = []
        conn.set_trace_callback(events.append)
        bootstrap.held_checkpoint(conn)
        assert events == ["PRAGMA wal_checkpoint(PASSIVE)"]


@pytest.mark.parametrize("kind", [*CORE, "assertion", "trajectory"])
def test_every_store_writes_and_closes_under_the_rule(tmp_path, affected, kind):
    path = tmp_path / "lcm.db"
    for base in ("store", "dag"):
        construct(base, path).close()
    store = construct(kind, path)
    conn = store.connection
    assert isinstance(conn, bootstrap.HeldCheckpointConnection)
    assert conn.execute("PRAGMA wal_autocheckpoint").fetchone()[0] == 0
    events = []
    conn.set_trace_callback(lock_probe(path, events))
    store.close()
    assert events == (["held"] if kind in CORE else [])


@pytest.mark.parametrize("how", ["commit", "with", "COMMIT", "owner", "savepoint"])
def test_a_large_wal_is_checkpointed_after_a_commit(tmp_path, affected, how):
    path = tmp_path / "lcm.db"
    with closing(writer(path)) as conn:
        events = []
        conn.set_trace_callback(lock_probe(path, events))
        rows = [(f"{n}:" + "x" * 80,) for n in range(100)]
        largest = 0
        owner = TransactionOwner(__import__("threading").RLock())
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
        assert set(events) == {"held"}
        assert 1 <= len(events) <= 3  # about 1,000 pages in 200 commits: once per 500 pages, not once per commit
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


def test_a_busy_write_lock_skips_and_the_next_commit_catches_up(tmp_path, affected, monkeypatch):
    path = tmp_path / "lcm.db"
    monkeypatch.setattr(bootstrap, "WAL_AUTOCHECKPOINT_PAGES", 1)
    with closing(writer(path)) as conn, closing(sqlite3.connect(path, isolation_level=None)) as other:
        conn.execute("INSERT INTO rows VALUES (?)", ("x" * 50_000,))
        events = []
        real = bootstrap.held_checkpoint

        def while_busy(target, wait=0.2):
            other.execute("BEGIN IMMEDIATE")
            conn.set_trace_callback(lock_probe(path, events))
            try:
                real(target, wait)
            finally:
                other.execute("ROLLBACK")

        monkeypatch.setattr(bootstrap, "held_checkpoint", while_busy)
        started = time.monotonic()
        conn.commit()
        assert events == [] and time.monotonic() - started < 0.15  # a commit never waits for the lock
        started = time.monotonic()
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            while_busy(conn)  # a close waits a moment, then leaves the WAL as it is
        assert events == [] and time.monotonic() - started < 1
        monkeypatch.setattr(bootstrap, "held_checkpoint", real)
        conn.execute("INSERT INTO rows VALUES ('next')")
        conn.commit()
        assert events == ["held"]


def test_leaving_wal_mode_never_checkpoints_without_the_lock(tmp_path, affected):
    from hermes_lcm.claude_code_store import to_rollback_journal

    path = tmp_path / "lcm.db"
    with closing(writer(path)) as conn, closing(sqlite3.connect(path, isolation_level=None)) as other:
        conn.execute("PRAGMA busy_timeout=0")
        events = []
        conn.set_trace_callback(lock_probe(path, events))
        other.execute("BEGIN IMMEDIATE")
        assert not to_rollback_journal(conn, attempts=1)
        assert events == []  # a TRUNCATE would go on without the lock here
        other.execute("ROLLBACK")
        other.close()
        assert to_rollback_journal(conn)
        assert events == ["held"]
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "delete"


def test_no_checkpoint_inside_a_transaction_and_no_lock_left_behind(tmp_path, affected):
    path = tmp_path / "lcm.db"
    with closing(writer(path)) as conn:
        events = []
        conn.set_trace_callback(lock_probe(path, events))
        conn.execute("INSERT INTO rows VALUES ('open')")
        bootstrap.held_checkpoint(conn)
        assert events == [] and conn.in_transaction
        conn.rollback()
        bootstrap.held_checkpoint(conn)
        assert events == ["held"]
        conn.set_trace_callback(None)
        monkey = sqlite3.connect(path)  # a connection that is not ours is never checkpointed
        bootstrap.held_checkpoint(monkey)
        monkey.close()
        with closing(sqlite3.connect(path, timeout=0)) as probe:
            probe.execute("BEGIN IMMEDIATE")


def test_every_direct_writer_follows_the_rule(tmp_path, monkeypatch):
    from hermes_lcm import command, unended_catchup
    from hermes_lcm.config import LCMConfig
    from hermes_lcm.store import MessageStore, build_message_fts_spec, build_message_stem_fts_spec

    monkeypatch.setattr(bootstrap, "sqlite_wal_reset_affected", lambda: True)
    with monkeypatch.context() as setup:
        setup.setattr(bootstrap, "dispatch_background_stem_backfill", lambda *a: None)
        setup.setattr(bootstrap, "_dispatch_background_integrity_scan", lambda *a, **k: True)
        store = MessageStore(tmp_path / "lcm.db")
    path, original, wrote, checkpoints = str(store.db_path), sqlite3.connect, [], []

    def connect(database, *args, **kwargs):
        conn = original(database, *args, **kwargs)
        if str(database) == path:
            probe = lock_probe(path, checkpoints)

            def trace(sql):
                if sql.lstrip().upper().startswith(("INSERT", "UPDATE", "DELETE", "CREATE", "DROP")):
                    wrote.append(type(conn))
                probe(sql)
            if kwargs.get("timeout") != 0:  # not the probe itself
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
        original(host_path).close()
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
