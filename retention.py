"""Row-level retention for ``lcm.db``: opt-in, archive-first aging of summarized raw messages.

Invariant I2 treats stored raw rows as the source of truth, and no supported path bounds
``lcm.db`` growth: sessions accumulate raw message rows forever. This module gives operators
a growth valve that respects the same doctrine. Raw message rows leave the live store only
when they are provably non-authoritative — every row of the session is already absorbed into
a leaf summary node, the whole session sits below the conversation's published lifecycle
frontier, nothing is pinned, no assertion source references it, and it has aged past a
configured threshold — and only after durable evidence exists: a gzip JSONL archive that is
read back and hash-verified, plus a full SQLite backup, both completed before the first
DELETE.

Summary nodes, temporal rollups, lifecycle state, and session lineage are never archived or
deleted, so DAG walk-down and recall provenance keep pointing at stable node ids. Only
raw-row content moves to the archive files under the LCM backup directory.

Nothing here runs automatically. ``/lcm doctor retention archive`` is the read-only preview;
``/lcm doctor retention archive apply`` requires ``LCM_RETENTION_ARCHIVE_ENABLED=true``
(see docs/operator-guide.md). Deleted rows return to the SQLite freelist; with the default
``auto_vacuum=none`` the file reuses those pages in place and does not shrink — growth
stops, size does not. Shrinking requires rewriting a backup offline, off the hot connection.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .engine_registry import live_bound_session_ids
from .maintenance import backup_database
from .store import (
    delete_chunk_inflight,
    delete_host_uid_bindings,
    delete_message_relations,
)

logger = logging.getLogger(__name__)

# Matches the sidecar ingest lane prefix (sidecar_ingest.py in the v0.30.4 payload
# lineage); literal here so the gate holds on every lineage without an import cycle risk.
SIDECAR_SESSION_PREFIX = "lcm-sidecar:"

MANIFEST_SCHEMA = 1
ARCHIVE_SUBDIR = "retention"
MAX_PREVIEW_CANDIDATES = 10

# Fixed evaluation order: the first failing gate names the exclusion reason, so preview
# output is deterministic regardless of SQL row order.
_EXCLUSION_ORDER = (
    "protected-binding",
    "sidecar-prefix",
    "lifecycle-current",
    "multi-conversation",
    "no-published-frontier",
    "rows-past-frontier",
    "pinned-rows",
    "uncovered-rows",
    "under-age",
    "assertion-refs",
)

_SCAN_SQL = """
WITH msg_stats AS (
    SELECT session_id,
           MAX(conversation_id) AS conversation_id,
           COUNT(DISTINCT conversation_id) AS conversation_count,
           COUNT(*) AS message_count,
           COALESCE(SUM(token_estimate), 0) AS token_total,
           COALESCE(SUM(LENGTH(COALESCE(content, '')) + LENGTH(COALESCE(tool_calls, ''))), 0)
               AS content_bytes,
           MAX(timestamp) AS last_message_at,
           MAX(store_id) AS max_store_id,
           SUM(CASE WHEN pinned <> 0 THEN 1 ELSE 0 END) AS pinned_rows
    FROM messages
    GROUP BY session_id
),
node_stats AS (
    SELECT session_id,
           COUNT(*) AS node_count,
           MAX(COALESCE(latest_at, created_at)) AS last_node_at
    FROM summary_nodes
    GROUP BY session_id
),
covered AS (
    SELECT DISTINCT CAST(j.value AS INTEGER) AS store_id
    FROM summary_nodes n, json_each(n.source_ids) j
    WHERE n.source_type = 'messages'
)
SELECT s.session_id, s.conversation_id, s.conversation_count, s.message_count, s.token_total,
       s.content_bytes, s.last_message_at, s.max_store_id, s.pinned_rows,
       COALESCE(ns.node_count, 0) AS node_count, ns.last_node_at AS last_node_at,
       (SELECT COUNT(*) FROM messages m
         WHERE m.session_id = s.session_id
           AND NOT EXISTS (SELECT 1 FROM covered c WHERE c.store_id = m.store_id)
       ) AS uncovered_rows
FROM msg_stats s
LEFT JOIN node_stats ns ON ns.session_id = s.session_id
ORDER BY s.session_id
"""


def _rows(conn: sqlite3.Connection, sql: str, args: tuple = ()) -> list[dict[str, Any]]:
    cursor = conn.execute(sql, args)
    names = [description[0] for description in cursor.description]
    return [dict(zip(names, tuple(row))) for row in cursor.fetchall()]


def _has_table(conn: sqlite3.Connection, name: str) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone() is not None


def _zeroed_scan(days: int) -> dict[str, Any]:
    return {
        "error": None,
        "days": days,
        "sessions_total": 0,
        "protected_sessions": 0,
        "candidates": [],
        "excluded": {},
        "candidate_messages": 0,
        "candidate_content_bytes": 0,
        "archive_dir": "",
        "archive_files": 0,
        "archive_bytes": 0,
    }


def _frontier_for(lifecycle_row: dict[str, Any] | None) -> int | None:
    if lifecycle_row is None:
        return None
    published = [
        int(lifecycle_row.get(field) or 0)
        for field in ("current_frontier_store_id", "last_finalized_frontier_store_id")
    ]
    return max(published) if any(published) else None


def _archive_inventory(engine) -> tuple[str, int, int]:
    archive_dir = Path(engine.backup_dir()) / ARCHIVE_SUBDIR
    if not archive_dir.is_dir():
        return str(archive_dir), 0, 0
    files = [path for path in archive_dir.glob("lcm-retention-*") if path.suffix == ".gz"]
    return str(archive_dir), len(files), sum(path.stat().st_size for path in files)


def scan_archive_candidates(engine, *, days: int | None = None) -> dict[str, Any]:
    """Read-only whole-database preview of rows that may leave the live store losslessly.

    A session is eligible only when every gate holds: not bound by any live engine in this
    process, not a sidecar lane, not the current session of its conversation's lifecycle
    row, single-conversation, fully below the published frontier, no pinned rows, every raw
    row referenced by a leaf summary node's ``source_ids``, no assertion source rows, and
    aged past ``days`` (message OR summary-node activity both reset age). Sessions spanning
    more than one conversation are excluded rather than guessed at: the frontier is a
    per-conversation watermark.
    """
    configured = int(getattr(getattr(engine, "_config", None), "retention_archive_days", 30))
    threshold = configured if days is None else int(days)
    result = _zeroed_scan(threshold)
    conn = engine._store.connection
    if conn is None:
        result["error"] = "store is not open"
        return result
    try:
        rows = _rows(conn, _SCAN_SQL)
        # A missing lifecycle table fails closed (no frontier is provable), not as
        # a scan error: every session is then excluded as no-published-frontier.
        lifecycle = {
            str(row["conversation_id"]): row
            for row in _rows(
                conn,
                "SELECT conversation_id, current_session_id,"
                " current_frontier_store_id, last_finalized_frontier_store_id"
                " FROM lcm_lifecycle_state",
            )
        } if _has_table(conn, "lcm_lifecycle_state") else {}
        has_assertion_sources = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='lcm_assertion_sources'"
        ).fetchone() is not None
        assertion_refs = {
            int(row["source_store_id"])
            for row in _rows(conn, "SELECT DISTINCT source_store_id FROM lcm_assertion_sources")
            if row["source_store_id"] is not None
        } if has_assertion_sources else set()
    except sqlite3.Error as exc:
        result["error"] = str(exc)
        return result

    protected_ids = {str(getattr(engine, "_session_id", "") or "")}
    try:
        protected_ids |= {str(item) for item in live_bound_session_ids()}
    except Exception:  # registry must never block a read-only preview
        logger.debug("live-bound session lookup failed during retention scan", exc_info=True)
    protected_ids.discard("")
    lifecycle_current = {
        str(row["current_session_id"] or "") for row in lifecycle.values()
    }
    lifecycle_current.discard("")

    now = time.time()
    excluded: dict[str, int] = {}
    candidates: list[dict[str, Any]] = []
    for row in rows:
        session_id = str(row["session_id"])
        conversation = str(row["conversation_id"] or "")
        last_activity = max(float(row["last_message_at"] or 0.0), float(row["last_node_at"] or 0.0))
        age_days = max(0.0, (now - last_activity) / 86400.0)
        frontier = _frontier_for(lifecycle.get(conversation))
        reasons: list[str] = []
        if session_id in protected_ids:
            reasons.append("protected-binding")
        if session_id.startswith(SIDECAR_SESSION_PREFIX):
            reasons.append("sidecar-prefix")
        if session_id in lifecycle_current:
            reasons.append("lifecycle-current")
        if int(row["conversation_count"] or 0) > 1:
            reasons.append("multi-conversation")
        if frontier is None:
            reasons.append("no-published-frontier")
        elif int(row["max_store_id"]) > frontier:
            reasons.append("rows-past-frontier")
        if int(row["pinned_rows"] or 0) > 0:
            reasons.append("pinned-rows")
        if int(row["uncovered_rows"] or 0) > 0:
            reasons.append("uncovered-rows")
        if age_days < threshold:
            reasons.append("under-age")
        if not reasons and assertion_refs:
            covered_ids = _rows(
                conn,
                "SELECT store_id FROM messages WHERE session_id = ?",
                (session_id,),
            )
            if any(int(item["store_id"]) in assertion_refs for item in covered_ids):
                reasons.append("assertion-refs")
        if reasons:
            excluded[reasons[0]] = excluded.get(reasons[0], 0) + 1
            continue
        candidates.append({
            "session_id": session_id,
            "conversation_id": conversation,
            "message_count": int(row["message_count"]),
            "token_total": int(row["token_total"]),
            "content_bytes": int(row["content_bytes"]),
            "node_count": int(row["node_count"]),
            "age_days": round(age_days, 1),
        })

    candidates.sort(key=lambda item: (-item["age_days"], item["session_id"]))
    result["sessions_total"] = len(rows)
    result["protected_sessions"] = excluded.get("protected-binding", 0)
    result["candidates"] = candidates
    result["excluded"] = {
        reason: count for reason, count in sorted(excluded.items(), key=lambda item: _EXCLUSION_ORDER.index(item[0]))
    }
    result["candidate_messages"] = sum(item["message_count"] for item in candidates)
    result["candidate_content_bytes"] = sum(item["content_bytes"] for item in candidates)
    result["archive_dir"], result["archive_files"], result["archive_bytes"] = _archive_inventory(engine)
    return result


class ArchiveScopeMismatch(RuntimeError):
    """The archived store-id set no longer matches the database scope; deletion must not run."""


def _row_digest(row: dict[str, Any]) -> str:
    """sha256 over the canonical JSON of one raw-row dict; detects any post-export change."""
    return hashlib.sha256(
        json.dumps(row, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()


def _export_archive(engine, candidates: list[dict[str, Any]], *, days: int) -> dict[str, Any]:
    """Write the gzip JSONL archive and manifest; every line is a full raw row dict."""
    store = engine._store
    conn = store.connection
    archive_dir = Path(engine.backup_dir()) / ARCHIVE_SUBDIR
    # Second-granularity stamps collide between concurrent or rapid runs; the uuid
    # suffix makes each run's artifacts distinct, and the existence guard below refuses
    # to replace artifacts even if paths somehow coincide.
    run_ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:6]
    archive_path = archive_dir / f"{store.db_path.stem}-retention-{run_ts}.jsonl.gz"
    manifest_path = archive_dir / f"{store.db_path.stem}-retention-{run_ts}.manifest.json"
    tmp_path = archive_path.with_suffix(".tmp")
    if archive_path.exists() or manifest_path.exists() or tmp_path.exists():
        return {"error": "refusing to overwrite existing retention archive artifacts",
                "archive_path": "", "manifest_path": "", "manifest": None,
                "archive_sha256": "", "rows": 0}
    manifest: dict[str, Any] = {
        "schema": MANIFEST_SCHEMA,
        "tool": "lcm doctor retention archive apply",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "database_path": str(store.db_path),
        "days": days,
        "sessions": {},
        "archive": archive_path.name,
        "archive_rows": 0,
        "archive_sha256": "",
    }
    try:
        archive_dir.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        row_total = 0
        with gzip.open(tmp_path, "wb") as handle:
            for candidate in candidates:
                session_id = candidate["session_id"]
                rows = _rows(
                    conn,
                    "SELECT * FROM messages WHERE session_id = ? ORDER BY store_id",
                    (session_id,),
                )
                store_ids = []
                row_digests = {}
                for row in rows:
                    store_ids.append(int(row["store_id"]))
                    row_digests[str(int(row["store_id"]))] = _row_digest(row)
                    line = json.dumps({"session_id": session_id, "row": row},
                                      sort_keys=True, default=str).encode("utf-8") + b"\n"
                    digest.update(line)
                    handle.write(line)
                manifest["sessions"][session_id] = {
                    "row_count": len(rows),
                    "store_ids": store_ids,
                    "row_digests": row_digests,
                }
                row_total += len(rows)
        manifest["archive_rows"] = row_total
        manifest["archive_sha256"] = digest.hexdigest()
        tmp_path.replace(archive_path)
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                                 encoding="utf-8")
    except (sqlite3.Error, OSError) as exc:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        return {"error": f"archive export failed: {exc}", "archive_path": "",
                "manifest_path": "", "manifest": None, "archive_sha256": "", "rows": 0}
    return {"error": None, "archive_path": str(archive_path), "manifest_path": str(manifest_path),
            "manifest": manifest, "archive_sha256": manifest["archive_sha256"], "rows": row_total}


def _verify_archive(archive_path: str, manifest: dict[str, Any]) -> dict[str, Any]:
    """Re-read the archive from disk and recompute every durability claim before any DELETE."""
    try:
        digest = hashlib.sha256()
        seen: dict[str, list[int]] = {}
        with gzip.open(archive_path, "rb") as handle:
            for line in handle:
                digest.update(line)
                record = json.loads(line.decode("utf-8"))
                seen.setdefault(str(record["session_id"]), []).append(int(record["row"]["store_id"]))
    except (OSError, sqlite3.Error, ValueError, KeyError) as exc:
        return {"error": f"archive readback failed: {exc}"}
    if digest.hexdigest() != manifest["archive_sha256"]:
        return {"error": "readback hash mismatch"}
    for session_id, facts in manifest["sessions"].items():
        if sorted(seen.get(session_id, [])) != sorted(facts["store_ids"]):
            return {"error": f"readback store-id set mismatch for session {session_id}"}
    if sum(seen_total for seen_total in map(len, seen.values())) != manifest["archive_rows"]:
        return {"error": "readback row total mismatch"}
    return {"error": None}


def _delete_archived_rows(engine, manifest: dict[str, Any], *, days: int) -> int:
    """Delete exactly the archived raw rows in one transaction; raise on any scope drift.

    Three in-transaction re-checks run under the write lock before the first DELETE:
    a full eligibility re-scan (frontier, pins, coverage, assertion refs, lifecycle and
    age must still hold), the live store-id set per session, and a sha256 digest of
    every live row against the export manifest. Any drift raises ArchiveScopeMismatch
    and the transaction rolls back with the database unchanged.
    """
    store = engine._store
    conn = store.connection
    session_ids = sorted(manifest["sessions"])
    scope_exists = ("SELECT 1 FROM temp.lcm_retention_archive_scope AS scope"
                    " WHERE scope.session_id = messages.session_id")
    with store._write_lock, store.atomic(immediate=True):
        rescan = scan_archive_candidates(engine, days=days)
        if rescan["error"]:
            raise ArchiveScopeMismatch(
                f"eligibility re-scan inside the delete transaction failed: {rescan['error']};"
                " no rows were deleted"
            )
        rescoped = {str(item["session_id"]) for item in rescan["candidates"]}
        if rescoped != set(session_ids):
            raise ArchiveScopeMismatch(
                "eligible scope changed between export and delete "
                f"(manifest {len(session_ids)} sessions, live scope {len(rescoped)});"
                " no rows were deleted"
            )
        for session_id in session_ids:
            facts = manifest["sessions"][session_id]
            digests = facts["row_digests"]
            live_ids = set()
            for row in _rows(
                conn,
                "SELECT * FROM messages WHERE session_id = ? ORDER BY store_id",
                (session_id,),
            ):
                store_id = int(row["store_id"])
                live_ids.add(store_id)
                if digests.get(str(store_id)) != _row_digest(dict(row)):
                    raise ArchiveScopeMismatch(
                        f"row {store_id} of session {session_id} changed after export;"
                        " no rows were deleted"
                    )
            if live_ids != set(facts["store_ids"]):
                raise ArchiveScopeMismatch(
                    f"archive/database scope mismatch for session {session_id}; "
                    "no rows were deleted"
                )
        conn.execute("DROP TABLE IF EXISTS temp.lcm_retention_archive_scope")
        conn.execute("CREATE TEMP TABLE lcm_retention_archive_scope"
                     " (session_id TEXT PRIMARY KEY) WITHOUT ROWID")
        conn.executemany("INSERT INTO temp.lcm_retention_archive_scope (session_id) VALUES (?)",
                         [(session_id,) for session_id in session_ids])
        rows_sql = "SELECT store_id FROM messages WHERE EXISTS (" + scope_exists + ")"
        deleted_store_ids = sorted(int(row[0]) for row in conn.execute(rows_sql))
        # The ingest ledger / occurrence_bindings rows are deliberately PRESERVED:
        # they carry replay identity for archived rows, and no archive-aware identity
        # path exists yet. Deleting them is a doctrine decision outside this slice.
        delete_message_relations(conn, rows_sql)
        delete_host_uid_bindings(conn, rows_sql)
        delete_chunk_inflight(conn, rows_sql)
        cursor = conn.execute("DELETE FROM messages WHERE EXISTS (" + scope_exists + ")")
        archive_chunks = getattr(engine, "_archive_chunks_for_messages", None)
        if callable(archive_chunks) and deleted_store_ids:
            archive_chunks(deleted_store_ids, connection=conn)
        conn.execute("DROP TABLE temp.lcm_retention_archive_scope")
        return int(cursor.rowcount or 0)


def _page_facts(engine) -> dict[str, Any]:
    conn = engine._store.connection
    try:
        return {
            "auto_vacuum": int(conn.execute("PRAGMA auto_vacuum").fetchone()[0]),
            "pages_before": int(conn.execute("PRAGMA page_count").fetchone()[0]),
            "pages_after": int(conn.execute("PRAGMA page_count").fetchone()[0]),
            "freelist_after": int(conn.execute("PRAGMA freelist_count").fetchone()[0]),
        }
    except sqlite3.Error:
        return {"auto_vacuum": -1, "pages_before": -1, "pages_after": -1, "freelist_after": -1}


def run_archive_apply(engine) -> dict[str, Any]:
    """Archive-verified deletion of summarized raw rows. Opt-in, backup-first, never automatic.

    Order is load-bearing: gate -> preview -> full SQLite backup -> gzip JSONL archive ->
    readback verification -> single-transaction delete that re-scan re-checks eligibility
    and compares a sha256 digest of every live row against the manifest. Any failure
    before the delete leaves the database byte-identical in row content.
    """
    config = getattr(engine, "_config", None)
    days = int(getattr(config, "retention_archive_days", 30))
    result: dict[str, Any] = {
        "status": "error", "error": None, "days": days, "backup_path": "", "backup_size": 0,
        "archive_path": "", "manifest_path": "", "archived_sessions": 0, "archived_messages": 0,
        "archive_sha256": "", "messages_deleted": 0, "pages_before": 0, "pages_after": 0,
        "freelist_after": 0, "auto_vacuum": 0, "notes": [],
    }
    if not getattr(config, "retention_archive_enabled", False):
        result["status"] = "denied"
        result["error"] = "retention archive apply is disabled by default"
        result["note"] = ("set LCM_RETENTION_ARCHIVE_ENABLED=true only in trusted operator "
                          "environments")
        result["notes"] = [result["note"] + "; no rows were deleted"]
        return result

    scan = scan_archive_candidates(engine, days=days)
    if scan["error"]:
        result["error"] = f"retention scan failed: {scan['error']}"
        return result
    if not scan["candidates"]:
        result["status"] = "noop"
        result["notes"] = ["no sessions are eligible; nothing was archived or deleted"]
        return result

    backup = backup_database(engine)
    if backup.get("error"):
        result["error"] = f"backup failed: {backup['error']}"
        return result
    result["backup_path"] = str(backup.get("backup_path", ""))
    result["backup_size"] = int(backup.get("backup_size") or 0)

    export = _export_archive(engine, scan["candidates"], days=days)
    if export["error"]:
        result["error"] = export["error"]
        return result

    verification = _verify_archive(export["archive_path"], export["manifest"])
    if verification["error"]:
        result["error"] = f"archive verification failed: {verification['error']}"
        result["archive_path"] = export["archive_path"]
        return result

    facts = _page_facts(engine)
    try:
        deleted = _delete_archived_rows(engine, export["manifest"], days=days)
    except (ArchiveScopeMismatch, sqlite3.Error) as exc:
        result["error"] = str(exc)
        result["archive_path"] = export["archive_path"]
        result["notes"] = ["apply rolled back; the database is unchanged and the backup remains valid"]
        return result

    after = _page_facts(engine)
    result["status"] = "ok"
    result["error"] = None
    result["archived_sessions"] = len(export["manifest"]["sessions"])
    result["archived_messages"] = int(export["manifest"]["archive_rows"])
    result["archive_path"] = export["archive_path"]
    result["manifest_path"] = export["manifest_path"]
    result["archive_sha256"] = export["archive_sha256"]
    result["messages_deleted"] = deleted
    result["auto_vacuum"] = after["auto_vacuum"]
    result["pages_before"] = facts["pages_before"]
    result["pages_after"] = after["pages_after"]
    result["freelist_after"] = after["freelist_after"]
    if after["auto_vacuum"] != 0 and after["freelist_after"] > 0:
        try:
            conn = engine._store.connection
            conn.execute("PRAGMA incremental_vacuum")
            conn.commit()
        except sqlite3.Error:
            logger.debug("incremental vacuum after retention archive failed", exc_info=True)
        after = _page_facts(engine)
        result["pages_after"] = after["pages_after"]
        result["freelist_after"] = after["freelist_after"]
    result["notes"] = [
        "summary nodes, temporal rollups, lifecycle state, and session lineage remain in the"
        " live store; archived raw rows are recallable from the JSONL archive files",
        ("reclaimed pages return to the freelist and are reused in place; with auto_vacuum=none"
         " the file stops growing but does not shrink (rewrite the backup offline to shrink)"),
    ]
    return result
