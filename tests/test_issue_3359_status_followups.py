"""Catch-up record and advisory backlog behavior on synthetic stores (#3359)."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_lcm import command, tools
from tests.status_text import stable_status
from tests.test_issue_3359_recall_diagnostics import _register_profiles
from tests.test_issue_3359_recall_diagnostics import status_engine  # noqa: F401 - shared pytest fixture

TIMESTAMP = "2023-11-14T22:13:20+00:00"
EXPENSIVE_READ = (
    "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n WHERE i<1000) "
    "SELECT sum(i) FROM n"
)


@pytest.fixture
def store(status_engine):  # noqa: F811 - pytest fixture
    engine = status_engine
    identities = _register_profiles(engine)
    engine._store.append("status-fixture", {"role": "user", "content": "pending chunk"})
    engine._config.embeddings_enabled = True
    return engine, identities


def _write_record(store, record, task="chunk"):
    engine, identities = store
    with closing(sqlite3.connect(engine._store.db_path)) as conn, conn:
        conn.execute(
            "INSERT INTO metadata (key, value) VALUES (?, ?)",
            (f"embedding_catchup:{task}:{identities[task]}", json.dumps(record)),
        )


def _embeddings(store):
    return json.loads(tools.lcm_status({}, engine=store[0]))["embeddings"]


@pytest.mark.parametrize("record", [
    {},
    {"remaining": "unknown", "operator_retry": []},
    {"remaining": True, "operator_retry": -1},
    {"remaining": 1.5},
    {"remaining": -1},
    {"remaining": True, "operator_retry": True},
    {"remaining": False, "operator_retry": 0, "updated_at": "x"},
    {"remaining": False, "updated_at": True},
    {"remaining": False, "operator_retry": 0.0},
    {"remaining": False, "operator_retry": None},
], ids=[
    "empty", "wrong-types", "negative-retry", "fractional-remaining", "negative-remaining",
    "boolean-retry", "text-timestamp", "boolean-timestamp", "fractional-retry", "null-retry",
])
def test_malformed_record_leaves_backlog_intact(store, record):
    before = _embeddings(store)["chunk"]
    _write_record(store, record)
    assert before["behind"] == "1"
    assert _embeddings(store)["chunk"] == before


@pytest.mark.parametrize("updated_at", [float("inf"), float("nan"), 10**30], ids=["inf", "nan", "out-of-range"])
def test_unconvertible_timestamp_control(store, updated_at):
    before = _embeddings(store)["chunk"]
    _write_record(store, {"remaining": False, "operator_retry": 0, "updated_at": updated_at})
    assert _embeddings(store)["chunk"] == before


@pytest.mark.parametrize(("record", "expected"), [
    pytest.param({"remaining": True, "operator_retry": 2, "updated_at": 1700000000},
                 {"remaining": True, "operator_retry": 2, "updated_at": TIMESTAMP}, id="boolean"),
    pytest.param({"remaining": 3, "operator_retry": 0, "updated_at": None},
                 {"remaining": 3, "operator_retry": 0, "updated_at": None}, id="integer"),
    pytest.param({"remaining": 0, "operator_retry": 0, "scan_max_store_id": 1, "pending_at_scan": 0},
                 {"remaining": 0, "operator_retry": 0, "updated_at": None}, id="scan-keys"),
    pytest.param({"remaining": True, "updated_at": 1700000000.5},
                 {"remaining": True, "operator_retry": 0, "updated_at": "2023-11-14T22:13:20.500000+00:00"},
                 id="legacy-no-retry"),
    pytest.param(None, None, id="missing"),
    pytest.param(["not an object"], None, id="non-object"),
])
def test_catchup_controls(store, record, expected):
    if record is not None:
        _write_record(store, record)
    status = _embeddings(store)["chunk"]
    assert status["behind"] == "1"
    assert json.dumps(status["catchup"]) == json.dumps(expected)


def _create_inflight_table(store):
    with closing(sqlite3.connect(store[0]._store.db_path)) as conn, conn:
        command._ensure_inflight_table(conn)


def _patch_connection(monkeypatch, connection_type):
    def read_connection(db_path):
        conn = sqlite3.connect(f"{Path(db_path).as_uri()}?mode=ro", uri=True, factory=connection_type)
        conn.row_factory = sqlite3.Row
        return conn

    monkeypatch.setattr(command, "_embedding_read_connection", read_connection)


@pytest.fixture
def inflight_read_failure(store, monkeypatch):
    queries = []
    summary = store[1]["summary"]

    class FailingCount(sqlite3.Connection):
        def execute(self, sql, parameters=(), /):
            if ("FROM lcm_embedding_backfill_inflight" in sql and "GROUP BY" in sql
                    and parameters == (summary,)):
                queries.append(sql)
                raise sqlite3.OperationalError("database is locked")
            return super().execute(sql, parameters)

    _create_inflight_table(store)
    _patch_connection(monkeypatch, FailingCount)
    return queries


def test_strict_inflight_failure_isolated_to_profile(store, inflight_read_failure):
    status = _embeddings(store)
    assert status["summary"]["behind"] == "unknown"
    assert len(inflight_read_failure) == 1
    assert status["chunk"]["behind"] == "1"


def test_absent_inflight_table_control(store):
    with closing(sqlite3.connect(store[0]._store.db_path)) as conn:
        assert conn.execute(
            "SELECT 1 FROM sqlite_master WHERE name='lcm_embedding_backfill_inflight'"
        ).fetchone() is None
    status = _embeddings(store)
    assert status["summary"]["behind"] == "0"
    assert status["chunk"]["behind"] == "1"


def test_slash_status_inflight_failure_bytes_control(store, inflight_read_failure):
    with closing(sqlite3.connect(store[0]._store.db_path)) as conn, conn:
        conn.execute("DROP TABLE lcm_embedding_backfill_inflight")
    # A missing table and a failed count both contributed zero on the base.
    expected = command._status_text(store[0])
    _create_inflight_table(store)
    assert stable_status(command._status_text(store[0])).encode() == stable_status(expected).encode()
    assert "embedding_backlog_summaries: 0" in expected
    assert "embedding_backlog_chunks: 1" in expected
    assert len(inflight_read_failure) == 2


@pytest.mark.parametrize("finish_in_sql", [True, False], ids=["sqlite-interrupt", "late-result"])
def test_estimate_budget_clears_handler_and_restarts_for_chunk(store, monkeypatch, finish_in_sql):
    clock = [100.0]
    handlers = []
    interrupts = []
    closed_reads = []

    class ObservedRead(sqlite3.Connection):
        def set_progress_handler(self, handler, steps, /):
            handlers.append((handler is not None, steps))
            super().set_progress_handler(handler, steps)

        def close(self):
            try:
                closed_reads.append(self.execute(EXPENSIVE_READ).fetchone()[0])
            finally:
                super().close()

    def slow_summary(conn, identity, limit):
        clock[0] += 1
        if finish_in_sql:
            try:
                conn.execute(EXPENSIVE_READ).fetchone()
            except sqlite3.OperationalError as exc:
                interrupts.append(str(exc))
                raise
        return 0, []

    with monkeypatch.context() as timed:
        _patch_connection(timed, ObservedRead)
        timed.setattr(tools, "time", SimpleNamespace(monotonic=lambda: clock[0]))
        timed.setattr(command, "_embedding_pending_rows", slow_summary)
        status = _embeddings(store)
    assert status["summary"]["behind"] == "unknown"
    assert status["chunk"]["behind"] == "1"
    assert interrupts == (["interrupted"] if finish_in_sql else [])
    assert [active for active, _ in handlers] == [True, False, True, False]
    assert [steps for active, steps in handlers if active] == [1000, 1000]
    assert closed_reads == [500500]
    assert _embeddings(store)["summary"]["behind"] == "0"


def test_healthy_embeddings_bytes_control(store):
    _write_record(store, {"remaining": True, "operator_retry": 1, "updated_at": 1700000000}, task="summary")
    _write_record(store, {"remaining": 1, "operator_retry": 0, "scan_max_store_id": 2, "pending_at_scan": 1})
    _create_inflight_table(store)
    with closing(sqlite3.connect(store[0]._store.db_path)) as conn, conn:
        conn.execute(
            "INSERT INTO lcm_embedding_backfill_inflight (embedded_id, identity_hash, state) VALUES (?, ?, ?)",
            ("99", store[1]["summary"], "uncertain"),
        )
    raw = json.dumps(_embeddings(store)).encode()
    assert raw == (
        b'{"enabled": true, "summary": {"provider": "mock", "model": "summary-model", '
        b'"catchup": {"remaining": true, "operator_retry": 1, "updated_at": "2023-11-14T22:13:20+00:00"}, '
        b'"behind": "0 (uncertain 1)"}, "chunk": {"provider": "mock", "model": "chunk-model", '
        b'"catchup": {"remaining": 1, "operator_retry": 0, "updated_at": null}, "behind": "1"}}'
    )
