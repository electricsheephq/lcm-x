"""Retention archive apply is backup-first, archive-verified, and deletes only archived raw rows.

The apply path may remove raw message rows only when (a) the opt-in flag is on, (b) a full
SQLite backup succeeded, (c) every candidate row round-tripped through a gzip JSONL archive
whose readback hash matches the manifest, and (d) inside the delete transaction a full
eligibility re-scan, the live store-id sets, and a sha256 digest of every live row all
still match the export manifest. Summary nodes, rollups, lifecycle state, session lineage,
and ingest-ledger bindings never leave.
"""

from __future__ import annotations

import gzip
import json
import time
from pathlib import Path


import hermes_lcm.retention as retention
from hermes_lcm.command import handle_lcm_command
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryNode
from hermes_lcm.engine import LCMEngine

PAD = " alpha beta gamma delta" * 4
DAY = 86400.0


def _engine(tmp_path, session="S", conversation="conv", **overrides) -> LCMEngine:
    config = LCMConfig(fresh_tail_count=2, leaf_chunk_tokens=1,
                       database_path=str(tmp_path / "lcm.db"), **overrides)
    engine = LCMEngine(config=config, hermes_home=str(tmp_path / "home"))
    engine.on_session_start(session, platform="cli", context_length=200_000, conversation_id=conversation)
    return engine


def _seed_cold_session(engine, session="T", conversation="conv-t", rows=3, days_old=100.0):
    now = time.time()
    row_ts = now - days_old * DAY
    ids = [
        engine._store.append(
            session,
            {"role": "user", "content": f"{session} row {i}{PAD}", "timestamp": row_ts + i},
            token_estimate=10,
            conversation_id=conversation,
        )
        for i in range(rows)
    ]
    conn = engine._store.connection
    conn.execute("UPDATE messages SET timestamp = ? WHERE store_id IN (%s)" % ",".join("?" * len(ids)),
                 [row_ts] + ids)
    conn.commit()  # release the store writer before the DAG writes on its own connection
    engine._dag.add_node(SummaryNode(
        session_id=session, depth=0, summary=f"{session} condensed", token_count=5,
        source_token_count=10, source_ids=list(ids), source_type="messages", created_at=row_ts,
    ))
    conn.execute(
        "INSERT OR REPLACE INTO lcm_lifecycle_state (conversation_id, current_session_id,"
        " last_finalized_session_id, current_frontier_store_id, last_finalized_frontier_store_id)"
        " VALUES (?, '', ?, ?, ?)",
        (conversation, session, max(ids), max(ids)),
    )
    conn.commit()
    engine._store.record_session_lineage(session, "S", source="test-seed")
    return ids


def _apply_engine(tmp_path, **overrides):
    overrides.setdefault("retention_archive_enabled", True)
    engine = _engine(tmp_path, **overrides)
    ids = _seed_cold_session(engine)
    engine.ingest([{"role": "user", "content": "hot live row" + PAD, "timestamp": time.time()}])
    return engine, ids


# -- gating -------------------------------------------------------------------------


def test_apply_is_denied_without_the_opt_in_flag(tmp_path):
    engine = _engine(tmp_path)  # default: retention_archive_enabled False
    try:
        _seed_cold_session(engine)
        result = retention.run_archive_apply(engine)
        assert result["status"] == "denied"
        assert "disabled by default" in result["error"]
        assert "LCM_RETENTION_ARCHIVE_ENABLED=true" in result["note"]
        assert engine._store.connection.execute(
            "SELECT COUNT(*) FROM messages WHERE session_id = 'T'").fetchone()[0] == 3
        text = handle_lcm_command("doctor retention archive apply", engine)
        assert "status: denied" in text
        assert "no rows were deleted" in text
    finally:
        engine.shutdown()


def test_apply_without_candidates_deletes_nothing_and_backs_up_nothing(tmp_path):
    engine, _ids = _apply_engine(tmp_path)
    engine._store.connection.execute("DELETE FROM messages WHERE session_id = 'T'")
    engine._store.connection.commit()
    try:
        result = retention.run_archive_apply(engine)
        assert result["status"] == "noop"
        assert result["archived_messages"] == 0
        assert not result["backup_path"]
    finally:
        engine.shutdown()


# -- the happy path --------------------------------------------------------------------


def test_apply_archives_verifies_backs_up_then_deletes_only_raw_rows(tmp_path):
    engine, ids = _apply_engine(tmp_path)
    try:
        result = retention.run_archive_apply(engine)
        assert result["status"] == "ok", result
        assert result["archived_sessions"] == 1
        assert result["archived_messages"] == 3
        assert result["messages_deleted"] == 3

        archive_path = Path(result["archive_path"])
        manifest_path = Path(result["manifest_path"])
        assert archive_path.exists() and archive_path.suffix == ".gz"
        with gzip.open(archive_path, "rt", encoding="utf-8") as handle:
            lines = [json.loads(line) for line in handle if line.strip()]
        assert [line["row"]["store_id"] for line in lines] == sorted(ids)
        assert all(line["session_id"] == "T" for line in lines)
        assert "row 0" in lines[0]["row"]["content"]
        assert lines[0]["row"]["role"] == "user"

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["schema"] == 1
        assert sorted(manifest["sessions"]["T"]["store_ids"]) == sorted(ids)
        assert sorted(manifest["sessions"]["T"]["row_digests"]) == sorted(str(i) for i in ids)
        assert manifest["archive_sha256"] == result["archive_sha256"]

        assert Path(result["backup_path"]).exists()
        assert Path(result["backup_path"]).stat().st_size > 0

        conn = engine._store.connection
        assert conn.execute("SELECT COUNT(*) FROM messages WHERE session_id = 'T'").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM messages WHERE session_id = 'S'").fetchone()[0] >= 1
        assert conn.execute(
            "SELECT COUNT(*) FROM summary_nodes WHERE session_id = 'T'").fetchone()[0] == 1
        assert conn.execute(
            "SELECT COUNT(*) FROM lcm_lifecycle_state WHERE last_finalized_session_id = 'T'"
        ).fetchone()[0] == 1
        assert conn.execute(
            "SELECT COUNT(*) FROM session_lineage WHERE child_session_id = 'T'").fetchone()[0] == 1

        text = handle_lcm_command("doctor retention archive apply", engine)
        # Idempotent: everything eligible already left the live store, so the
        # second apply must report a clean noop, not a second deletion.
        assert "status: noop" in text
    finally:
        engine.shutdown()


def test_relation_side_tables_go_with_the_archived_rows(tmp_path):
    engine, ids = _apply_engine(tmp_path)
    try:
        conn = engine._store.connection
        if conn.execute("SELECT 1 FROM sqlite_master WHERE name='message_relations'").fetchone():
            conn.execute("INSERT INTO message_relations (store_id, kind, related_store_id)"
                         " VALUES (?, 'reply_to', ?)", (ids[0], ids[1]))
            conn.commit()
        retention.run_archive_apply(engine)
        if conn.execute("SELECT 1 FROM sqlite_master WHERE name='message_relations'").fetchone():
            assert conn.execute("SELECT COUNT(*) FROM message_relations").fetchone()[0] == 0
        if conn.execute("SELECT 1 FROM sqlite_master WHERE name='host_uid_bindings'").fetchone():
            assert conn.execute("SELECT COUNT(*) FROM host_uid_bindings WHERE store_id IN (%s)"
                                % ",".join("?" * len(ids)), ids).fetchone()[0] == 0
    finally:
        engine.shutdown()


def test_ingest_ledger_rows_survive_apply(tmp_path):
    # Replay identity outlives the raw rows: occurrence_bindings keep their rows
    # (store.py doctrine: "bindings are kept forever except explicit forget/purge").
    engine, ids = _apply_engine(tmp_path)
    try:
        conn = engine._store.connection
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='occurrence_bindings'").fetchone():
            conn.execute(
                "CREATE TABLE occurrence_bindings (occ_id INTEGER PRIMARY KEY AUTOINCREMENT,"
                " lineage TEXT NOT NULL, ordinal INTEGER, store_id INTEGER,"
                " identity_digest BLOB NOT NULL, stamp TEXT, disposition TEXT NOT NULL,"
                " tag TEXT, key_rank INTEGER, view_seq INTEGER NOT NULL)")
        conn.execute(
            "INSERT INTO occurrence_bindings (lineage, ordinal, store_id, identity_digest,"
            " disposition, view_seq) VALUES ('test-lineage', 0, ?, x'00', 'stored', 0)", (ids[0],))
        conn.commit()
        result = retention.run_archive_apply(engine)
        assert result["status"] == "ok", result
        assert conn.execute(
            "SELECT COUNT(*) FROM messages WHERE session_id = 'T'").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM occurrence_bindings WHERE lineage = 'test-lineage'"
                            " AND store_id = ?", (ids[0],)).fetchone()[0] == 1
    finally:
        engine.shutdown()


# -- failure paths must delete nothing ----------------------------------------------------


def test_archive_verification_failure_deletes_nothing(tmp_path, monkeypatch):
    engine, ids = _apply_engine(tmp_path)
    try:
        monkeypatch.setattr(retention, "_verify_archive",
                            lambda *a, **k: {"error": "readback hash mismatch"})
        result = retention.run_archive_apply(engine)
        assert result["status"] == "error"
        assert "readback hash mismatch" in result["error"]
        assert engine._store.connection.execute(
            "SELECT COUNT(*) FROM messages WHERE session_id = 'T'").fetchone()[0] == 3
    finally:
        engine.shutdown()


def test_manifest_tampering_fails_readback_verification(tmp_path, monkeypatch):
    # Exercises the readback verifier: a manifest that disagrees with the archive
    # file must abort before the delete transaction is ever entered.
    engine, ids = _apply_engine(tmp_path)
    try:
        original = retention._export_archive

        def truncated(engine_, candidates, **kwargs):
            exported = original(engine_, candidates, **kwargs)
            exported["manifest"]["sessions"]["T"]["store_ids"] = exported[
                "manifest"]["sessions"]["T"]["store_ids"][:-1]
            return exported

        monkeypatch.setattr(retention, "_export_archive", truncated)
        result = retention.run_archive_apply(engine)
        assert result["status"] == "error"
        assert "readback" in result["error"]
        assert engine._store.connection.execute(
            "SELECT COUNT(*) FROM messages WHERE session_id = 'T'").fetchone()[0] == 3
    finally:
        engine.shutdown()


def test_row_value_drift_between_export_and_delete_aborts(tmp_path, monkeypatch):
    # Live row content changes after export while ids and coverage still match:
    # verification must pass, and the in-transaction row digest must abort the
    # delete with nothing removed.
    engine, ids = _apply_engine(tmp_path)
    captured: dict = {}
    try:
        original_verify = retention._verify_archive

        def tamper_then_verify(archive_path, manifest):
            captured["verification"] = original_verify(archive_path, manifest)
            conn = engine._store.connection
            conn.execute("UPDATE messages SET content = ? WHERE store_id = ?",
                         ("tampered after export", ids[1]))
            conn.commit()
            return captured["verification"]

        monkeypatch.setattr(retention, "_verify_archive", tamper_then_verify)
        result = retention.run_archive_apply(engine)
        assert captured["verification"]["error"] is None  # the archive itself verified fine
        assert result["status"] == "error"
        assert "changed after export" in result["error"]
        assert engine._store.connection.execute(
            "SELECT COUNT(*) FROM messages WHERE session_id = 'T'").fetchone()[0] == 3
    finally:
        engine.shutdown()


def test_new_live_row_between_export_and_delete_aborts(tmp_path, monkeypatch):
    # A row landing in an archived session after export resets age and uncovers
    # rows: the in-transaction eligibility re-scan must drop the session from
    # scope and abort, deleting nothing.
    engine, ids = _apply_engine(tmp_path)
    captured: dict = {}
    try:
        original_verify = retention._verify_archive

        def append_then_verify(archive_path, manifest):
            captured["verification"] = original_verify(archive_path, manifest)
            engine._store.append(
                "T", {"role": "user", "content": "late arrival" + PAD, "timestamp": time.time()},
                token_estimate=10, conversation_id="conv-t")
            return captured["verification"]

        monkeypatch.setattr(retention, "_verify_archive", append_then_verify)
        result = retention.run_archive_apply(engine)
        assert captured["verification"]["error"] is None
        assert result["status"] == "error"
        assert "eligible scope changed" in result["error"]
        assert engine._store.connection.execute(
            "SELECT COUNT(*) FROM messages WHERE session_id = 'T'").fetchone()[0] == 4
    finally:
        engine.shutdown()


def test_backup_failure_aborts_before_any_mutation(tmp_path, monkeypatch):
    engine, ids = _apply_engine(tmp_path)
    try:
        monkeypatch.setattr(retention, "backup_database",
                            lambda engine_: {"error": "backup disk full"})
        result = retention.run_archive_apply(engine)
        assert result["status"] == "error"
        assert "backup disk full" in result["error"]
        assert not result["archive_path"]
        assert engine._store.connection.execute(
            "SELECT COUNT(*) FROM messages WHERE session_id = 'T'").fetchone()[0] == 3
    finally:
        engine.shutdown()
