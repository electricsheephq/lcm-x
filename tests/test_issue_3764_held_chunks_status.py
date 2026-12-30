"""Status says how many rejected chunks are held, until when, and how to skip the wait (#3764)."""

from __future__ import annotations

import re
import sqlite3
import time
from contextlib import closing
from datetime import datetime

import pytest

from hermes_lcm import command, embedding_maintenance, tools
from hermes_lcm.vector_store import VectorStore
from tests.test_issue_3751_oversized_chunk_batch import _APPLY, _automatic_pass, _identity, _later, _runner

pytestmark = pytest.mark.issue(3764)

_LINE = "embedding_held_chunks: "


def _slash(engine):
    """The held-chunks text of ``/lcm status``, or None."""
    found = [line for line in command._embedding_maintenance_status_lines(engine) if line.startswith(_LINE)]
    assert len(found) <= 1
    return found[0].removeprefix(_LINE) if found else None


def _held(engine):
    """The same text from both status surfaces, or None."""
    slash = _slash(engine)
    assert tools._lcm_status_embeddings(engine).get("held_chunks") == slash
    return slash


def _next_try(note):
    return datetime.fromisoformat(re.search(r"until (\S+) to try", note).group(1)).timestamp()


def _reject_all(tmp_path, monkeypatch, provider_name="ollama", count=32):
    engine, chunks, transport = _runner(
        tmp_path, monkeypatch, provider_name, [f"Message {i}." for i in range(count)])
    transport.reject = lambda _inputs: True
    with closing(VectorStore(engine._store.db_path, config=engine._config)) as store:
        store.ensure_chunk_schema()  # every pass does this before it can hold a chunk
    return engine, chunks, transport


@pytest.mark.parametrize("provider_name, cloud", [("ollama", False), ("openai-compatible", True)])
def test_status_shows_held_chunks_next_try_and_the_manual_command(tmp_path, monkeypatch, provider_name, cloud):
    engine, chunks, _ = _reject_all(tmp_path, monkeypatch, provider_name)
    assert _held(engine) is None

    before = time.time()
    _automatic_pass(engine, command.resolve_provider(), **({"cloud_catchup": True} if cloud else {}))
    after = time.time()

    note = _held(engine)
    assert note.startswith(f"{len(chunks)} held after a rejected request;") and len(chunks) == 32
    assert before + 3600 - 2 <= _next_try(note) <= after + 3600 + 2
    # The backticks hold a command that runs as copied; the cloud disclosure stays behind them.
    manual, disclosure = re.search(r"run `/lcm embed backfill ([^`]+)`(.*)$", note).groups()
    options = command._embedding_backfill_options(manual.split())
    assert not isinstance(options, str), options
    apply, _, _, corpus, _, confirm_raw_text, _ = options
    assert (apply, corpus, confirm_raw_text) == (True, "chunks", cloud)
    assert disclosure == (" (sends raw message text to the provider)" if cloud else "")


def test_status_is_unchanged_with_nothing_held(tmp_path, monkeypatch):
    engine, _, transport = _reject_all(tmp_path, monkeypatch)
    transport.reject = lambda _inputs: False
    _automatic_pass(engine, command.resolve_provider())

    assert [line.split(":")[0] for line in command._embedding_maintenance_status_lines(engine)] == [
        "embedding_backlog_summaries", "embedding_backlog_chunks",
        "embedding_incremental_last_pass", "embedding_incremental_failures",
    ]
    assert set(tools._lcm_status_embeddings(engine)) == {"enabled", "chunk"}


def test_expired_holds_are_not_counted_and_the_earliest_live_one_is_shown(tmp_path, monkeypatch):
    engine, chunks, _ = _reject_all(tmp_path, monkeypatch, count=4)
    now = time.monotonic()
    key = embedding_maintenance.database_identity(engine._store.db_path), _identity(engine)
    until = dict(zip(chunks, (now - 1, now + 1200, now + 600, now + 1800), strict=True))
    embedding_maintenance._CLOUD_REJECTED_UNTIL[key] = until

    note = _held(engine)
    assert note.startswith("3 held")
    assert abs(_next_try(note) - (time.time() + 600)) < 5

    embedding_maintenance._CLOUD_REJECTED_UNTIL[key] = dict.fromkeys(chunks, now - 1)
    assert _held(engine) is None


def test_holds_of_another_model_or_database_are_not_shown(tmp_path, monkeypatch):
    engine, chunks, _ = _reject_all(tmp_path, monkeypatch, count=4)
    identity = _identity(engine)
    embedding_maintenance.cloud_bad_requests(tmp_path / "other-profile.db", identity, chunks)
    assert _held(engine) is None

    embedding_maintenance.cloud_bad_requests(engine._store.db_path, identity, chunks)
    assert _held(engine).startswith("4 held")

    # The store moves to another chunk model: the former model's holds do not apply to it.
    with closing(VectorStore(engine._store.db_path, config=engine._config)) as store:
        store.register_profile("another-model", "ollama", 2, revision="", task="chunk")
    assert _identity(engine) != identity
    assert _held(engine) is None


def test_the_manual_command_clears_the_note(tmp_path, monkeypatch):
    # A manual run does not touch the holds, so status must not count a chunk it embedded.
    engine, chunks, transport = _reject_all(tmp_path, monkeypatch)
    provider = command.resolve_provider()
    _automatic_pass(engine, provider)
    assert _held(engine) is not None

    rejected = "Message 3."
    transport.reject = lambda inputs: rejected in inputs
    _later(provider)
    command.handle_lcm_command(_APPLY, engine)
    assert len(embedding_maintenance.cloud_bad_requests(engine._store.db_path, _identity(engine))) == 32
    assert _held(engine).startswith("1 held")

    transport.reject = lambda _inputs: False
    _later(provider)
    command.handle_lcm_command(_APPLY, engine)
    assert _held(engine) is None


def test_a_held_chunk_that_is_uncertain_or_deleted_is_not_counted(tmp_path, monkeypatch):
    # The backlog line already reports an uncertain chunk, and an automatic pass sends neither.
    engine, chunks, _ = _reject_all(tmp_path, monkeypatch, count=4)
    identity = _identity(engine)
    embedding_maintenance.cloud_bad_requests(engine._store.db_path, identity, chunks)
    with closing(sqlite3.connect(engine._store.db_path)) as conn, conn:
        command._ensure_inflight_table(conn)
        conn.execute(
            "INSERT INTO lcm_embedding_backfill_inflight(identity_hash, embedded_id, state) VALUES (?, ?, 'uncertain')",
            (identity, next(iter(chunks))))
        conn.execute("DELETE FROM messages WHERE store_id = 4")
    assert _held(engine).startswith("2 held")


def test_a_failing_held_check_leaves_the_rest_of_status(tmp_path, monkeypatch):
    engine, chunks, _ = _reject_all(tmp_path, monkeypatch, count=4)
    expected = command._embedding_maintenance_status_lines(engine), tools._lcm_status_embeddings(engine)
    embedding_maintenance.cloud_bad_requests(engine._store.db_path, _identity(engine), chunks)

    def broken(*_args):
        raise sqlite3.OperationalError("synthetic read failure")

    monkeypatch.setattr(command, "_chunk_inflight_ids", broken)
    monkeypatch.setattr(command, "_chunk_backlog_estimate", lambda *_a: "4")
    assert (command._embedding_maintenance_status_lines(engine), tools._lcm_status_embeddings(engine)) == expected
