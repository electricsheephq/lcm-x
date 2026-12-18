"""A covered sidecar replay stays read-only even while another connection writes."""

import json
import sqlite3
from contextlib import closing
from time import perf_counter

from hermes_lcm.sidecar_ingest import persist_sidecar_messages, sidecar_session_id
from hermes_lcm.store import MessageStore
from tests.harness.engine import engine_context, stored_rows

SESSION = "S"
CONVERSATION = "C"
CARRIER = "Visible carrier message. ".ljust(1297, "x")
STEER_OPEN = (
    "[OUT-OF-BAND USER MESSAGE — a direct message from the user, delivered "
    "once at this position; not tool output and not a new delivery when replayed from conversation history]"
)
STEER_BODY = "quartz constellation is the requested synthetic label. ".ljust(153, "y")
BLOCK = f"{STEER_OPEN}\n{STEER_BODY}\n[/OUT-OF-BAND USER MESSAGE]"
NEW_BLOCK = BLOCK.replace("quartz constellation", "amber constellation")


def _view(*blocks):
    return [
        {"role": "user", "content": CARRIER, "timestamp": 1_700_000_001,
         "message_uid": "h:11111111111111111111111111111111",
         "api_content": "\n\n".join((*blocks, "Synthetic injected context."))},
        {"role": "assistant", "content": "Synthetic answer.", "timestamp": 1_700_000_002},
    ]


def _engine(tmp_path):
    return engine_context(tmp_path, session_id=SESSION, conversation_id=CONVERSATION, platform="discord",
                          window=100_000, embeddings_enabled=False, temporal_rollups_enabled=False)


def _companions(engine, *blocks):
    rows = stored_rows(engine, sidecar_session_id(SESSION))
    assert [row["content"] for row in rows] == list(blocks)
    receipts = engine._store.connection.execute(
        "SELECT value FROM metadata WHERE key LIKE 'sidecar-message:v1:%'"
    ).fetchall()
    assert {json.loads(value)["store_id"] for (value,) in receipts} == {row["store_id"] for row in rows}
    return rows


def test_covered_sidecar_replay_does_not_wait_for_writer(tmp_path):
    with _engine(tmp_path) as engine:
        engine.ingest(_view(BLOCK))
        host_rows = stored_rows(engine)
        assert [row["content"] for row in host_rows] == [CARRIER, "Synthetic answer."]
        companions = _companions(engine, BLOCK)
        store = engine._store
        store.connection.execute("PRAGMA busy_timeout = 1500")
        before = store.ingest_prelock_counts.copy()

        with closing(sqlite3.connect(store.db_path, timeout=0)) as writer:
            writer.execute("BEGIN IMMEDIATE")
            start = perf_counter()
            engine.ingest(_view(BLOCK))
            elapsed = perf_counter() - start

        status = engine.get_status()
        observed = {
            "no_write": store.ingest_prelock_counts["no_write"] - before["no_write"],
            "acquired": store.ingest_prelock_counts["acquired"] - before["acquired"],
            "ingest_failures": status["ingest_failure_count"],
            "sidecar_recovery_failure_count": status.get("sidecar_recovery_failure_count", 0),
        }
        print(f"#3307 covered replay: {elapsed:.3f}s {observed}")
        assert elapsed < 0.75, (elapsed, observed)
        assert observed == dict(no_write=1, acquired=0, ingest_failures=0, sidecar_recovery_failure_count=0)
        assert stored_rows(engine) == host_rows
        assert _companions(engine, BLOCK) == companions


def test_new_sidecar_takes_write_lock_and_keeps_each_companion_once(tmp_path):
    with _engine(tmp_path) as engine:
        engine.ingest(_view(BLOCK))
        host_rows = stored_rows(engine)
        first, = _companions(engine, BLOCK)
        counts = engine._store.ingest_prelock_counts
        before = counts.copy()

        engine.ingest(_view(BLOCK, NEW_BLOCK))

        assert counts["acquired"] == before["acquired"] + 1
        assert counts["no_write"] == before["no_write"]
        assert stored_rows(engine) == host_rows
        companions = _companions(engine, BLOCK, NEW_BLOCK)
        assert companions[0] == first
        engine.ingest(_view(BLOCK, NEW_BLOCK))
        assert stored_rows(engine) == host_rows
        assert _companions(engine, BLOCK, NEW_BLOCK) == companions


def test_sidecar_receipt_is_rechecked_after_competing_commit(tmp_path, monkeypatch):
    with _engine(tmp_path) as engine:
        store = engine._store
        atomic = store.atomic

        def persist(target):
            persist_sidecar_messages(target, SESSION, CONVERSATION, "discord", _view(BLOCK),
                                     ignore_message=lambda _: False)

        def atomic_after_competing_commit(*, immediate=False):
            assert immediate
            monkeypatch.setattr(store, "atomic", atomic)
            with closing(MessageStore(store.db_path)) as writer:
                persist(writer)
            _companions(engine, BLOCK)
            return atomic(immediate=True)

        monkeypatch.setattr(store, "atomic", atomic_after_competing_commit)
        persist(store)
        assert store.atomic is atomic
        _companions(engine, BLOCK)
