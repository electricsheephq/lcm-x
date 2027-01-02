"""Two cursors must not bind or reset each other's prepared statement (#4141)."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
import sqlite3
from threading import Barrier, Event

import pytest

from hermes_lcm.db_bootstrap import ensure_temporal_rollup_tables, verify_temporal_rollup_schema
from hermes_lcm.lifecycle_state import LifecycleStateStore
from hermes_lcm.readonly_store import ReadOnlyLifecycleStateStore, open_readonly_connection
from hermes_lcm.sqlite_session import ConnectionPolicy, open_connection
from tests.harness import engine_context


@pytest.mark.parametrize("reader", ["store", "workers", "read_only", "read_only_recipe"])
def test_overlapping_lookups_keep_both_conversations(tmp_path, reader):
    path = tmp_path / "chat.db"
    with ExitStack() as stack:
        state = stack.enter_context(closing(LifecycleStateStore(path)))
        for key in ("first", "second"):
            state.bind_session(key, conversation_id=key)
        if reader.startswith("read_only"):
            if reader == "read_only":
                conn = open_readonly_connection(path, row_factory=sqlite3.Row)
            else:
                conn = open_connection(ConnectionPolicy(
                    database=path.as_uri() + "?mode=ro", connect_kwargs=(("uri", True), ("check_same_thread", False)),
                    before_row_factory=(), row_factory=sqlite3.Row, on_open=None, on_setup_error=None,
                ))
            state = stack.enter_context(closing(ReadOnlyLifecycleStateStore(path, conn)))

        # Pause after the cache lookup but before the first sqlite3_step. At this
        # point SQLite still reports the statement as idle to the other cursor.
        binding = Barrier(2, timeout=2)

        class FirstKey:
            def __conform__(self, protocol):
                binding.wait()
                binding.wait()
                return "first"

        def open_second():
            return state.connection.execute(
                "SELECT * FROM lcm_lifecycle_state WHERE conversation_id = ?", ("second",),
            )

        pool = stack.enter_context(ThreadPoolExecutor(max_workers=2))
        first = pool.submit(state.get_by_conversation, FirstKey())
        binding.wait()
        # Leave the second row pending until the first cursor has stepped and reset.
        second = pool.submit(open_second).result(timeout=2) if reader == "workers" else open_second()
        with closing(second):
            binding.wait()
            assert first.result(timeout=2).current_session_id == "first"
            assert second.fetchone()["conversation_id"] == "second"


@pytest.mark.skipif(sqlite3.sqlite_version_info < (3, 35), reason="RETURNING needs SQLite 3.35")
def test_batch_does_not_reset_a_pending_returned_row(tmp_path):
    with closing(LifecycleStateStore(tmp_path / "chat.db")) as state, ThreadPoolExecutor(1) as pool:
        conn = state.connection
        conn.execute("CREATE TEMP TABLE pending(value)")
        sql = "INSERT INTO pending VALUES (?) RETURNING value"
        binding = Barrier(2, timeout=2)

        def batch():
            binding.wait()
            binding.wait()
            yield ("batch",)

        first = pool.submit(conn.executemany, sql, batch())
        binding.wait()
        with closing(conn.execute(sql, ("single",))) as second:
            binding.wait()
            first.result(timeout=2).close()
            assert second.fetchone()[0] == "single"


def test_worker_created_indexes_still_match_the_rollup_schema(tmp_path):
    with closing(LifecycleStateStore(tmp_path / "chat.db")) as state, ThreadPoolExecutor(1) as pool:
        pool.submit(ensure_temporal_rollup_tables, state.connection).result(timeout=2)
        assert verify_temporal_rollup_schema(state.connection) == []


def test_reads_do_not_wait_for_state_or_message_writers(tmp_path):
    with engine_context(tmp_path, window=8192, conversation_id="C", embeddings_enabled=False) as engine:
        store, state = engine._store, engine._lifecycle
        row = store.append("S", {"role": "user", "content": "hello"})

        def ingest_read():
            with store.atomic(immediate=True):  # TransactionOwner re-enters the store write lock.
                return state.get_by_conversation("C").current_session_id

        def state_read():
            with state._lock:
                return store.get(row)["content"]

        # Time out inside each outer lock so a regression releases it before joining the worker.
        with ThreadPoolExecutor(max_workers=1) as pool:
            with state._lock:
                assert pool.submit(ingest_read).result(timeout=2) == "S"
            with store.atomic(immediate=True):
                assert pool.submit(state_read).result(timeout=2) == "hello"


def test_compaction_releases_admission_before_store_reads(tmp_path, monkeypatch):
    with engine_context(tmp_path, window=8192, conversation_id="C", embeddings_enabled=False) as engine:
        admitted, proceed = Event(), Event()

        def read(messages, *args, **kwargs):
            admitted.set()
            assert proceed.wait(2)
            with engine._store.atomic():
                assert engine._lifecycle.get_by_conversation("C").current_session_id == "S"
            return messages

        monkeypatch.setattr(engine, "_compress_owned", read)
        with ThreadPoolExecutor(max_workers=1) as pool:
            result = pool.submit(engine.compress, [{"role": "user", "content": "hello"}])
            assert admitted.wait(2)
            with engine._store._write_lock:
                proceed.set()
                assert engine._compaction_gate.acquire(timeout=2)
                engine._compaction_gate.release()
            result.result(timeout=2)
