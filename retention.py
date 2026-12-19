"""Row-level retention analysis for ``lcm.db``: read-only eligibility preview and footprint.

Invariant I2 treats stored raw rows as the source of truth, and no supported path bounds
``lcm.db`` growth: sessions accumulate raw message rows forever. This module is the diagnostic
half of a growth valve that respects the same doctrine. ``scan_archive_candidates`` reports —
without touching anything — which sessions are already non-authoritative: every row absorbed
into a leaf summary, the whole session below the conversation's published lifecycle frontier,
nothing pinned, no assertion source referencing it, aged past a configured threshold.
``scan_db_footprint`` breaks the file down per table (dbstat when available) and counts the
externalized payload store, so operators can see where growth actually lives.

No mutation path ships here. A row-deleting apply would change what recall and resume see and
must land together with that doctrine discussion and a recall-visible archive readback; until
then this module only measures. Nothing runs automatically.

There is no supported way to reset a store: ``/lcm rotate`` previews a tail-preserving
in-place compact but is read-only, and its apply is refused on Hermes (#1141). Deleted-
then-vacuumed pages on a live holder-blocked database also do not shrink the file; growth
control must be designed with those two facts in mind (see the operator guide in the repository docs).
"""

from __future__ import annotations

import logging
import sqlite3
import time
from pathlib import Path
from typing import Any

from .engine_registry import live_bound_session_ids

logger = logging.getLogger(__name__)

# Matches the sidecar ingest lane prefix (sidecar_ingest.py in the v0.30.4 payload
# lineage); literal here so the gate holds on every lineage without an import cycle risk.
SIDECAR_SESSION_PREFIX = "lcm-sidecar:"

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
           COALESCE(SUM(LENGTH(CAST(COALESCE(content, '') AS BLOB))
                      + LENGTH(CAST(COALESCE(tool_calls, '') AS BLOB))), 0)
               AS content_bytes,
           MAX(timestamp) AS last_message_at,
           MAX(store_id) AS max_store_id,
           SUM(CASE WHEN pinned <> 0 THEN 1 ELSE 0 END) AS pinned_rows
    FROM messages
    GROUP BY session_id
),
node_stats AS (
    -- A fresh compaction stamps latest_at from its covered messages' time bounds, so
    -- each node counts as active at whichever of created_at/latest_at is later.
    SELECT session_id,
           COUNT(*) AS node_count,
           MAX(MAX(created_at, COALESCE(latest_at, created_at))) AS last_node_at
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
    """Read-only whole-database preview of raw rows already covered by leaf summaries.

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


def scan_db_footprint(engine) -> dict[str, Any]:
    """Per-table byte breakdown of lcm.db, plus the externalized payload store.

    Uses SQLite's dbstat virtual table when available; a compiled-out dbstat or a
    locked one degrades to file-level facts only and says so via ``source``. This
    is read-only and deliberately cheap: it makes the preview actionable, so an
    operator can see whether growth lives in raw rows, FTS indexes, summaries, or
    payload files before choosing any policy.
    """
    store = engine._store
    conn = store.connection
    footprint: dict[str, Any] = {
        "source": "unavailable", "db_path": str(store.db_path),
        "file_bytes": 0, "page_size": 0, "page_count": 0, "freelist_pages": 0,
        "auto_vacuum": -1, "tables": [], "payload_dir": "", "payload_files": 0,
        "payload_bytes": 0, "payload_status": "ok", "payload_error": None,
        "error": None,
    }
    try:
        footprint["page_size"] = int(conn.execute("PRAGMA page_size").fetchone()[0])
        footprint["page_count"] = int(conn.execute("PRAGMA page_count").fetchone()[0])
        footprint["freelist_pages"] = int(conn.execute("PRAGMA freelist_count").fetchone()[0])
        footprint["auto_vacuum"] = int(conn.execute("PRAGMA auto_vacuum").fetchone()[0])
        footprint["file_bytes"] = footprint["page_count"] * footprint["page_size"]
    except sqlite3.Error as exc:
        footprint["error"] = f"page facts failed: {exc}"
        return footprint
    try:
        rows = _rows(conn, """
            SELECT m.name AS name, m.type AS kind, COUNT(s.pageno) AS pages
            FROM dbstat s
            JOIN sqlite_master m ON m.name = s.name
            GROUP BY m.name
            ORDER BY pages DESC, name ASC
        """)
        footprint["source"] = "dbstat"
        footprint["tables"] = [
            {"name": r["name"], "kind": r["kind"], "pages": int(r["pages"]),
             "bytes": int(r["pages"]) * footprint["page_size"]}
            for r in rows[:20]
        ]
    except sqlite3.Error:
        # dbstat is a compile-time option and can also refuse under lock pressure;
        # the file-level facts above remain valid.
        footprint["source"] = "file-only"
    try:
        from .externalize import get_large_output_storage_dir

        payload_dir = get_large_output_storage_dir(
            engine._config, getattr(engine, "_hermes_home", ""), create=False)
        footprint["payload_dir"] = str(payload_dir)
        if payload_dir.is_dir():
            files = [p for p in payload_dir.rglob("*") if p.is_file()]
            footprint["payload_files"] = len(files)
            footprint["payload_bytes"] = sum(p.stat().st_size for p in files)
    except Exception as exc:  # noqa: BLE001 - payload store may be foreign, remote, or absent
        logger.debug("payload footprint scan failed", exc_info=True)
        # A failed scan is unknown, not an empty store: report it as unavailable
        # so the operator never reads "0 files, 0 bytes" where the truth is a failure.
        footprint["payload_status"] = "unavailable"
        footprint["payload_error"] = f"{type(exc).__name__}: {exc}"
        footprint["payload_dir"] = ""
        footprint["payload_files"] = 0
        footprint["payload_bytes"] = 0
    return footprint
