"""Summary DAG — hierarchical compaction graph.

Each node is a summary of source material (raw messages or lower-depth
summaries). Nodes form a directed acyclic graph where edges point from
a summary to its sources.

Depth semantics:
  D0 — leaf summaries of raw messages (minutes timescale)
  D1 — condensation of D0 nodes (hours)
  D2 — condensation of D1 nodes (days)
  D3+ — further condensation (weeks/months)
"""

import json
import logging
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from .day_sources import missing_schema
from .db_bootstrap import (
    ExternalContentFtsSpec,
    add_column_if_missing,
    configure_connection,
    ensure_external_content_fts,
    existing_sqlite_target,
    held_checkpoint,
    require_existing_db,
    refuse_schema_version_too_new,
    run_versioned_migrations,
)

_DELETE_SESSION_SCOPE_TABLE = "temp_lcm_delete_session_scope"
_DELETE_SESSION_SCOPE_INSERT_CHUNK = 512
from .message_content import canonical_text
from .search_query import (
    AGE_DECAY_RATE,
    compute_search_candidate_cap,
    compute_directness_rank_bonus_upper_bound,
    compute_directness_score,
    compute_like_fallback_fetch_limit,
    compute_search_fetch_limit,
    contains_risky_fts_ascii,
    count_term_matches,
    escape_like,
    extract_quoted_phrases,
    extract_search_terms,
    limit_like_terms,
    normalize_search_sort,
    requires_like_fallback,
    sanitize_fts5_query,
    is_fts5_syntax_error,
    sanitize_like_query,
    should_apply_directness_rank_adjustment,
)
from .store import (
    _EVENT_REFRESH_KEY_PREFIX,
    _UNKNOWN_SOURCE,
    _legacy_blank_source_clause,
    _message_event_time_sql,
    _normalize_source_value,
    _record_event_refresh,
)
from .sqlite_session import ConnectionPolicy, open_connection
from .sqlite_util import _run_sqlite_write_with_snapshot_retry
from .summary_prefix import COVER_NOTE_PREFIX, legacy_coverage_key, summary_coverage_end


logger = logging.getLogger(__name__)


def _build_search_order_by(sort: str | None, recency_expr: str) -> str:
    normalized = normalize_search_sort(sort)
    if normalized == "relevance":
        return f"rank ASC, {recency_expr} DESC"
    if normalized == "hybrid":
        return (
            f"(rank / (1 + (MAX(0.0, ((strftime('%s','now') - {recency_expr}) / 3600.0)) * {AGE_DECAY_RATE}))) ASC, "
            f"{recency_expr} DESC"
        )
    return f"{recency_expr} DESC"


def _fallback_result_sort_key(node: "SummaryNode", sort: str | None) -> tuple[float, float, float]:
    normalized = normalize_search_sort(sort)
    score = float(node.search_rank or 0.0) * -1.0
    recency = float(node.latest_at or node.created_at or 0.0)
    directness = float(node.search_directness or 0.0)

    if normalized == "relevance":
        return (-score, -directness, -recency)
    if normalized == "hybrid":
        age_hours = max(0.0, (time.time() - recency) / 3600.0)
        blended = score / (1 + (age_hours * AGE_DECAY_RATE))
        return (-blended, -directness, -recency)
    return (-recency, -score, -directness)


def _fts_result_sort_key(node: "SummaryNode", sort: str | None) -> tuple[float, float, float]:
    normalized = normalize_search_sort(sort)
    rank = node.search_rank
    rank_value = float(rank) if rank is not None else float("inf")
    recency = float(node.latest_at or node.created_at or 0.0)
    directness = float(node.search_directness or 0.0)

    if normalized == "relevance":
        return (rank_value, -directness, -recency)
    if normalized == "hybrid":
        age_hours = max(0.0, (time.time() - recency) / 3600.0)
        strength = (-rank_value) if rank is not None else float("-inf")
        blended_strength = strength / (1 + (age_hours * AGE_DECAY_RATE)) if rank is not None else float("-inf")
        return (-blended_strength, -directness, -recency)
    return (-recency, rank_value, 0.0)


def _fts_primary_value(node: "SummaryNode", sort: str | None) -> float:
    normalized = normalize_search_sort(sort)
    rank = node.search_rank
    rank_value = float(rank) if rank is not None else float("inf")
    if normalized == "hybrid":
        recency = float(node.latest_at or node.created_at or 0.0)
        age_hours = max(0.0, (time.time() - recency) / 3600.0)
        strength = (-rank_value) if rank is not None else float("-inf")
        blended_strength = strength / (1 + (age_hours * AGE_DECAY_RATE)) if rank is not None else float("-inf")
        return -blended_strength
    return rank_value


def build_nodes_fts_spec() -> ExternalContentFtsSpec:
    return ExternalContentFtsSpec(
        table_name="nodes_fts",
        content_table="summary_nodes",
        content_rowid="node_id",
        indexed_column="summary",
        trigger_sqls=(
            """
            CREATE TRIGGER IF NOT EXISTS nodes_fts_insert
                AFTER INSERT ON summary_nodes BEGIN
                INSERT INTO nodes_fts(rowid, summary)
                    VALUES (new.node_id, new.summary);
            END;
            """,
            """
            CREATE TRIGGER IF NOT EXISTS nodes_fts_delete
                AFTER DELETE ON summary_nodes BEGIN
                INSERT INTO nodes_fts(nodes_fts, rowid, summary)
                    VALUES('delete', old.node_id, old.summary);
            END;
            """,
        ),
    )


@dataclass
class SummaryNode:
    """A single node in the summary DAG."""
    node_id: int = 0
    session_id: str = ""
    depth: int = 0
    summary: str = ""
    token_count: int = 0
    source_token_count: int = 0  # total tokens of source material
    source_ids: List[int] = field(default_factory=list)  # store_ids or node_ids
    source_type: str = "messages"  # "messages" or "nodes"
    created_at: float = 0.0
    earliest_at: float | None = None
    latest_at: float | None = None
    expand_hint: str = ""  # "Expand for details about: ..."
    search_rank: float | None = None
    search_directness: float = 0.0


# #635: rows decoded by SummaryDAG._row_to_node must name their columns in this order.
# Physical column order differs on tables migrated by ALTER TABLE ADD COLUMN.
_NODE_COLUMNS = (
    "node_id", "session_id", "depth", "summary", "token_count", "source_token_count",
    "source_ids", "source_type", "created_at", "earliest_at", "latest_at", "expand_hint",
)
_NODE_SELECT = ", ".join(_NODE_COLUMNS)
_NODE_SELECT_N = ", ".join(f"n.{column}" for column in _NODE_COLUMNS)
_NODE_SELECT_WITHOUT_EVENT_SPAN = ", ".join(
    f"NULL AS {column}" if column in {"earliest_at", "latest_at"} else f"n.{column}"
    for column in _NODE_COLUMNS
)


class CondensationPublicationRejected(RuntimeError):
    """The selected summary sources no longer support publication."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class SummaryDAG:
    """SQLite-backed DAG of summary nodes."""

    DELETE_SESSION_SCOPE_TABLE = _DELETE_SESSION_SCOPE_TABLE
    _search_node_select = _NODE_SELECT_N
    _search_recency_sql = "COALESCE(n.latest_at, n.created_at)"
    _search_earliest_sql = "COALESCE(n.earliest_at, n.latest_at, n.created_at)"
    _search_latest_sql = "COALESCE(n.latest_at, n.earliest_at, n.created_at)"
    _bounded_search_projection: tuple[str, str] | None = None

    def __init__(self, db_path: str | Path, *, event_time_dates: bool = True):
        self._event_time_dates = event_time_dates
        self.db_path = Path(db_path)
        try:
            self._resolved_db_path = (
                self.db_path if str(self.db_path) == ":memory:" else self.db_path.resolve()
            )
        except (OSError, RuntimeError, ValueError):
            self._resolved_db_path = self.db_path
        self._conn: Optional[sqlite3.Connection] = None
        self._db_lock = threading.RLock()
        self._init_db()

    @property
    def connection(self) -> Optional[sqlite3.Connection]:
        """The live SQLite connection, or ``None`` once :meth:`close` has run.

        Exposed for read-oriented diagnostics and inspection -- FTS sync counts,
        integrity checks, latest-node lookups -- that need ad-hoc queries the DAG
        does not wrap in a purpose-built method. Callers must treat it as
        read-only and tolerate ``None``; writes still go through the DAG's own
        methods so the ``_db_lock`` contract stays in one place.
        """
        return self._conn

    def _open_dag_connection(self, *, require_existing: bool = False) -> None:
        target_path = getattr(self, "_resolved_db_path", self.db_path)
        if require_existing or require_existing_db():
            database, use_uri = existing_sqlite_target(target_path)
        else:
            database, use_uri = str(target_path), False
        connect_kwargs: tuple[tuple[str, object], ...] = (
            ("timeout", 5.0), ("check_same_thread", False), ("isolation_level", "IMMEDIATE"),
        )
        if use_uri:
            connect_kwargs = (*connect_kwargs, ("uri", True))
        # #1159: reserve the write lock before FTS5 can read during re-prepare.
        open_connection(ConnectionPolicy(
            database=database,
            connect_kwargs=connect_kwargs,
            before_row_factory=(refuse_schema_version_too_new, configure_connection),
            row_factory=None,
            on_open=lambda conn: setattr(self, "_conn", conn),
            on_setup_error=None,
        ))

    def _init_db(self):
        self._open_dag_connection(require_existing=False)
        self._init_schema()

    def _init_schema(self):
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS summary_nodes (
                node_id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                depth INTEGER NOT NULL DEFAULT 0,
                summary TEXT NOT NULL,
                token_count INTEGER DEFAULT 0,
                source_token_count INTEGER DEFAULT 0,
                source_ids TEXT NOT NULL DEFAULT '[]',
                source_type TEXT NOT NULL DEFAULT 'messages',
                created_at REAL NOT NULL,
                earliest_at REAL,
                latest_at REAL,
                expand_hint TEXT DEFAULT ''
            );
            CREATE INDEX IF NOT EXISTS idx_nodes_session_depth
                ON summary_nodes(session_id, depth, created_at);
            CREATE INDEX IF NOT EXISTS idx_nodes_session_node
                ON summary_nodes(session_id, node_id);
            CREATE INDEX IF NOT EXISTS idx_nodes_session_depth_node
                ON summary_nodes(session_id, depth, node_id);

            -- #441 kept provenance in a sidecar for positional readers.
            -- The appended event-span columns affect relevance and hybrid search
            -- in v0.28.1 and v0.29.0, which decode event_earliest_at as rank.
            -- v0.30.0 and later select summary columns by name.
            CREATE TABLE IF NOT EXISTS summary_node_provenance (
                node_id INTEGER PRIMARY KEY,
                escalation_level INTEGER NOT NULL,
                model TEXT NOT NULL DEFAULT '',
                created_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS metadata (
                key TEXT PRIMARY KEY,
                value TEXT
            );
        """)
        ensure_external_content_fts(
            self._conn,
            build_nodes_fts_spec(),
        )
        run_versioned_migrations(self._conn)
        self._ensure_source_window_columns()
        self._conn.commit()

    def _ensure_source_window_columns(self) -> None:
        columns = {
            row[1] for row in self._conn.execute("PRAGMA table_info(summary_nodes)").fetchall()
        }
        add_column_if_missing(
            self._conn, columns, "earliest_at",
            "ALTER TABLE summary_nodes ADD COLUMN earliest_at REAL",
        )
        add_column_if_missing(
            self._conn, columns, "latest_at",
            "ALTER TABLE summary_nodes ADD COLUMN latest_at REAL",
        )
        add_column_if_missing(
            self._conn, columns, "event_earliest_at",
            "ALTER TABLE summary_nodes ADD COLUMN event_earliest_at REAL",
        )
        add_column_if_missing(
            self._conn, columns, "event_latest_at",
            "ALTER TABLE summary_nodes ADD COLUMN event_latest_at REAL",
        )
        add_column_if_missing(
            self._conn, columns, "event_span_state",
            "ALTER TABLE summary_nodes ADD COLUMN event_span_state TEXT",
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_nodes_session_event_latest "
            "ON summary_nodes(session_id, event_latest_at)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_nodes_session_latest ON summary_nodes(session_id, latest_at, created_at)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_nodes_session_node "
            "ON summary_nodes(session_id, node_id)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_nodes_session_depth_node "
            "ON summary_nodes(session_id, depth, node_id)"
        )

    # -- Write --------------------------------------------------------------

    def add_node(
        self,
        node: SummaryNode,
        *,
        before_commit: Callable[[sqlite3.Connection, int], None] | None = None,
        escalation_level: int | None = None,
        model: str = "",
    ) -> int:
        """Insert a summary node and return its node_id.

        ``before_commit`` may stage related writes on this connection. The
        callback and node insert then commit or roll back as one transaction.
        A stale-snapshot retry can invoke the callback again with a new
        ``node_id``, so callbacks must be idempotent.

        When ``escalation_level`` is given, the producing level and model are
        recorded in ``summary_node_provenance`` in the same transaction (#441).
        """
        with self._db_lock:
            conn = self._conn
            if conn is None:
                raise RuntimeError("SummaryDAG connection is closed")

            def insert_node() -> int:
                # Reserve the write lock before reading lineage on this connection.
                if not conn.in_transaction:
                    conn.execute("BEGIN IMMEDIATE")
                source_ids = json.dumps(node.source_ids)
                try:
                    event_span = self._publication_event_span(conn, node, source_ids)
                except sqlite3.OperationalError as error:
                    if not missing_schema(error):
                        raise
                    # A standalone DAG can publish before MessageStore creates or upgrades its table.
                    event_span = (None, None, None)
                cur = conn.execute(
                    """INSERT INTO summary_nodes
                       (session_id, depth, summary, token_count, source_token_count,
                        source_ids, source_type, created_at, earliest_at, latest_at, expand_hint,
                        event_earliest_at, event_latest_at, event_span_state)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        node.session_id,
                        node.depth,
                        canonical_text(node.summary),
                        node.token_count,
                        node.source_token_count,
                        source_ids,
                        node.source_type,
                        node.created_at or time.time(),
                        node.earliest_at,
                        node.latest_at,
                        canonical_text(node.expand_hint) if node.expand_hint is not None else None,
                        *event_span,
                    ),
                )
                if cur.lastrowid is None:
                    raise RuntimeError("SQLite did not return a summary node id")
                node_id = int(cur.lastrowid)
                if escalation_level is not None:
                    conn.execute(
                        """INSERT OR REPLACE INTO summary_node_provenance
                           (node_id, escalation_level, model, created_at)
                           VALUES (?, ?, ?, ?)""",
                        (node_id, int(escalation_level), model or "", time.time()),
                    )
                if before_commit is not None:
                    before_commit(conn, node_id)
                return node_id

            node.node_id = _run_sqlite_write_with_snapshot_retry(
                conn,
                insert_node,
                operation_name="summary_dag.add_node",
            )
            return node.node_id

    @staticmethod
    def _publication_event_span(
        conn: sqlite3.Connection, node: SummaryNode, source_ids: str,
    ) -> tuple[float | None, float | None, str | None]:
        pending = (None, None, None)
        if not node.source_ids:
            return pending
        expected = len(set(node.source_ids))
        if node.source_type == "nodes":
            first, last, found, ready, exact = conn.execute(
                """SELECT MIN(event_earliest_at), MAX(event_latest_at), COUNT(*),
                          COUNT(event_span_state), COUNT(CASE WHEN event_span_state = 'exact' THEN 1 END)
                   FROM summary_nodes WHERE node_id IN (SELECT value FROM json_each(?))""",
                (source_ids,),
            ).fetchone()
            if ready != found:
                return pending
            return first, last, "exact" if exact == expected else "partial"
        if node.source_type == "messages":
            sql = ("SELECT MIN({stamp}), MAX({stamp}), COUNT(*) FROM messages "
                   "WHERE store_id IN (SELECT value FROM json_each(?))")
            # Summary event spans are computed regardless of the date switch (#3333).
            try:
                first, last, found = conn.execute(
                    sql.format(stamp=_message_event_time_sql(enabled=True)), (source_ids,),
                ).fetchone()
            except sqlite3.OperationalError as error:
                if str(error) != "no such column: observed_at":
                    raise
                first, last, found = conn.execute(
                    sql.format(stamp=_message_event_time_sql(enabled=True, has_observed_at=False)), (source_ids,),
                ).fetchone()
            if found:
                return first, last, "exact" if found == expected else "partial"
        return pending

    @staticmethod
    def validate_condensation_sources(conn: sqlite3.Connection, node: SummaryNode, node_id: int) -> None:
        """Recheck the source set in the transaction that inserted the new parent."""
        source_ids = json.dumps(node.source_ids)
        depths = conn.execute(
            """SELECT source.depth
               FROM json_each(?) AS selected
               LEFT JOIN summary_nodes AS source
                 ON source.node_id = selected.value AND source.node_id != ?
                AND source.session_id = ?""",
            (source_ids, node_id, node.session_id),
        ).fetchall()
        if any(row[0] is None for row in depths):
            raise CondensationPublicationRejected("source_missing")
        if any(row[0] != node.depth - 1 for row in depths):
            raise CondensationPublicationRejected("source_wrong_depth")
        claimed = conn.execute(
            """SELECT 1
               FROM summary_nodes AS parent INDEXED BY idx_nodes_session_depth,
                    json_each(parent.source_ids) AS edge
               WHERE parent.session_id = ? AND parent.depth = ?
                 AND parent.node_id != ? AND parent.source_type = 'nodes'
                 AND CAST(edge.value AS INTEGER) IN (SELECT value FROM json_each(?))
               LIMIT 1""",
            (node.session_id, node.depth, node_id, source_ids),
        ).fetchone()
        if claimed is not None:
            raise CondensationPublicationRejected("source_already_claimed")

    @staticmethod
    def stage_delete_session_scope(
        conn: sqlite3.Connection,
        session_ids: Sequence[str],
    ) -> int:
        """Stage an arbitrarily large caller-owned session scope in TEMP SQL."""
        normalized = tuple(sorted({str(value) for value in session_ids if value}))
        conn.execute(
            f"CREATE TEMP TABLE IF NOT EXISTS {_DELETE_SESSION_SCOPE_TABLE}("
            "session_id TEXT PRIMARY KEY) WITHOUT ROWID"
        )
        conn.execute(f"DELETE FROM {_DELETE_SESSION_SCOPE_TABLE}")
        for offset in range(0, len(normalized), _DELETE_SESSION_SCOPE_INSERT_CHUNK):
            conn.executemany(
                f"INSERT INTO {_DELETE_SESSION_SCOPE_TABLE}(session_id) VALUES(?)",
                ((value,) for value in normalized[offset:offset + _DELETE_SESSION_SCOPE_INSERT_CHUNK]),
            )
        return len(normalized)

    @staticmethod
    def delete_node_batch(
        conn: sqlite3.Connection,
        session_ids: Sequence[str],
        *,
        min_depth: int | None = None,
        batch_size: int = 256,
        staged_scope: bool = False,
    ) -> list[int]:
        """Delete and return one deterministic, SQL-bounded node-id batch.

        The caller owns transaction boundaries. Temporal invalidation remains
        trigger-owned; the returned exact ids are for external consumers such
        as the embedding purge and are never pre-enumerated corpus-wide.
        """
        limit = max(1, min(256, int(batch_size)))
        if not staged_scope and not SummaryDAG.stage_delete_session_scope(conn, session_ids):
            return []
        where = "n.node_id NOT IN (SELECT id FROM clean_shared)" if staged_scope else "1 = 1"
        args: list[object] = []
        order = "n.session_id, n.node_id"
        if min_depth is not None:
            where += " AND n.depth < ?"
            args.append(int(min_depth))
            order = "n.session_id, n.depth, n.node_id"
        rows = conn.execute(
            f"SELECT n.node_id FROM summary_nodes AS n "
            f"JOIN {_DELETE_SESSION_SCOPE_TABLE} AS scope "
            f"ON scope.session_id = n.session_id WHERE {where} "
            f"ORDER BY {order} LIMIT ?",
            (*args, limit),
        ).fetchall()
        node_ids = [int(row[0]) for row in rows]
        if node_ids:
            id_placeholders = ",".join("?" for _ in node_ids)
            if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='metadata'").fetchone():
                conn.execute(
                    f"DELETE FROM metadata WHERE key IN ({id_placeholders})",
                    [legacy_coverage_key(node_id) for node_id in node_ids],
                )
            conn.execute(
                f"DELETE FROM summary_nodes WHERE node_id IN ({id_placeholders})",
                node_ids,
            )
        return node_ids

    def _delete_nodes_batched(
        self,
        session_id: str,
        *,
        min_depth: int | None,
        on_deleted_batch: Callable[[list[int]], None] | None,
    ) -> int:
        deleted = 0
        while True:
            with self._db_lock:
                try:
                    self._conn.execute("BEGIN IMMEDIATE")
                    node_ids = self.delete_node_batch(
                        self._conn,
                        (session_id,),
                        min_depth=min_depth,
                    )
                    self._conn.commit()
                except Exception:
                    self._conn.rollback()
                    raise
            if not node_ids:
                return deleted
            deleted += len(node_ids)
            if on_deleted_batch is not None:
                on_deleted_batch(node_ids)

    def delete_below_depth(
        self,
        session_id: str,
        min_depth: int,
        *,
        on_deleted_batch: Callable[[list[int]], None] | None = None,
    ) -> int:
        """Delete all nodes for a session with depth < min_depth.

        Returns the number of deleted nodes. Used during session reset
        to retain only high-level summaries across sessions.
        """
        return self._delete_nodes_batched(
            session_id,
            min_depth=min_depth,
            on_deleted_batch=on_deleted_batch,
        )

    def delete_session_nodes(
        self,
        session_id: str,
        *,
        on_deleted_batch: Callable[[list[int]], None] | None = None,
    ) -> int:
        """Delete all nodes for a session. Returns count deleted."""
        return self._delete_nodes_batched(
            session_id,
            min_depth=None,
            on_deleted_batch=on_deleted_batch,
        )

    def reassign_session_nodes(self, old_session_id: str, new_session_id: str) -> int:
        """Move all nodes from one session_id to another.

        Used for /new carry-over where retained summaries should become part of
        the fresh session while preserving node IDs and node-to-node links.
        """
        with self._db_lock, self._conn:
            moved = self._conn.execute(
                "UPDATE summary_nodes SET session_id = ? WHERE session_id = ?",
                (new_session_id, old_session_id),
            ).rowcount
            if old_session_id != new_session_id:
                old_key = _EVENT_REFRESH_KEY_PREFIX + old_session_id
                row = self._conn.execute("SELECT value FROM metadata WHERE key = ?", (old_key,)).fetchone()
                if row is not None:
                    _record_event_refresh(self._conn, new_session_id, int(row[0]))
                    self._conn.execute("DELETE FROM metadata WHERE key = ?", (old_key,))
        return moved

    # -- Read ---------------------------------------------------------------

    def get_node(self, node_id: int) -> Optional[SummaryNode]:
        row = self._conn.execute(
            f"SELECT {_NODE_SELECT} FROM summary_nodes WHERE node_id = ?", (node_id,)
        ).fetchone()
        return self._row_to_node(row) if row else None

    def get_session_nodes(self, session_id: str,
                          depth: int | None = None,
                          limit: int = 1000) -> List[SummaryNode]:
        """Get nodes for a session, optionally filtered by depth."""
        with self._db_lock:
            if depth is not None:
                rows = self._conn.execute(
                    f"""SELECT {_NODE_SELECT} FROM summary_nodes
                       WHERE session_id = ? AND depth = ?
                       ORDER BY created_at LIMIT ?""",
                    (session_id, depth, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    f"""SELECT {_NODE_SELECT} FROM summary_nodes
                       WHERE session_id = ?
                       ORDER BY depth, created_at LIMIT ?""",
                    (session_id, limit),
                ).fetchall()
        return [self._row_to_node(r) for r in rows]

    def get_session_node_count(self, session_id: str) -> int:
        """Count summary nodes for a session without loading node rows."""
        row = self._conn.execute(
            "SELECT COUNT(*) FROM summary_nodes WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        return int(row[0] if row else 0)

    def get_session_depth_stats(self, session_id: str) -> Dict[int, Dict[str, int]]:
        """Aggregate per-depth node/token stats for a session."""
        rows = self._conn.execute(
            """SELECT depth,
                      COUNT(*) AS count,
                      COALESCE(SUM(token_count), 0) AS tokens,
                      COALESCE(SUM(source_token_count), 0) AS source_tokens
               FROM summary_nodes
               WHERE session_id = ?
               GROUP BY depth
               ORDER BY depth""",
            (session_id,),
        ).fetchall()
        return {
            int(row[0]): {
                "count": int(row[1] or 0),
                "tokens": int(row[2] or 0),
                "source_tokens": int(row[3] or 0),
            }
            for row in rows
        }

    def get_session_depths(self, session_id: str) -> List[int]:
        """Every depth that has a node in the session, ascending, without a row cap (#750).

        Depth discovery must not use :meth:`get_session_nodes`: its default
        ``ORDER BY depth, created_at LIMIT 1000`` fills with depth-0 rows first,
        so the deeper levels of a long session are never seen.
        """
        with self._db_lock:
            rows = self._conn.execute(
                """SELECT DISTINCT depth FROM summary_nodes
                   WHERE session_id = ?
                   ORDER BY depth""",
                (session_id,),
            ).fetchall()
        return [int(r[0]) for r in rows]

    def get_node_provenance(self, node_id: int) -> Optional[Dict[str, Any]]:
        """Return the recorded escalation level and model for a node, or ``None`` (#441)."""
        with self._db_lock:
            row = self._conn.execute(
                "SELECT escalation_level, model FROM summary_node_provenance WHERE node_id = ?",
                (node_id,),
            ).fetchone()
        if row is None:
            return None
        return {"escalation_level": int(row[0]), "model": row[1] or ""}

    def count_nodes_by_escalation_level(self, session_id: str | None = None) -> Dict[Any, int]:
        """Count summary nodes by recorded escalation level (#441).

        Nodes without a provenance row are counted under ``"unrecorded"``;
        ``session_id=None`` counts every session.
        """
        where, params = ("WHERE n.session_id = ?", (session_id,)) if session_id is not None else ("", ())
        with self._db_lock:
            rows = self._conn.execute(
                f"""SELECT p.escalation_level, COUNT(*)
                    FROM summary_nodes AS n
                    LEFT JOIN summary_node_provenance AS p ON p.node_id = n.node_id
                    {where}
                    GROUP BY p.escalation_level""",
                params,
            ).fetchall()
        counts: Dict[Any, int] = {
            int(level): int(count) for level, count in sorted(r for r in rows if r[0] is not None)
        }
        counts["unrecorded"] = sum(int(count) for level, count in rows if level is None)
        return counts

    def cover_note_stats(self, session_id: str) -> dict[str, int]:
        """Count cover notes and their sources without reading provenance."""
        with self._db_lock:
            row = self._conn.execute(
                """SELECT COUNT(*), COALESCE(SUM(json_array_length(source_ids)), 0),
                          COALESCE(SUM(source_token_count), 0), COALESCE(SUM(token_count), 0)
                   FROM summary_nodes
                   WHERE session_id = ? AND depth = 0 AND source_type = 'messages'
                         AND substr(summary, 1, ?) = ?""",
                (session_id, len(COVER_NOTE_PREFIX), COVER_NOTE_PREFIX),
            ).fetchone()
        return dict(zip(("nodes", "messages", "source_tokens", "tokens"), row))

    def get_session_depth_samples(
        self,
        session_id: str,
        *,
        per_depth_limit: int = 20,
        depths: List[int] | None = None,
    ) -> Dict[int, List[SummaryNode]]:
        """Return a bounded ordered sample of nodes per depth."""
        if per_depth_limit <= 0:
            return {}
        if depths is None:
            depth_rows = self._conn.execute(
                """SELECT DISTINCT depth FROM summary_nodes
                   WHERE session_id = ?
                   ORDER BY depth""",
                (session_id,),
            ).fetchall()
            depths = [int(row[0]) for row in depth_rows]

        samples: Dict[int, List[SummaryNode]] = {}
        for depth in depths:
            rows = self._conn.execute(
                f"""SELECT {_NODE_SELECT} FROM summary_nodes
                   WHERE session_id = ? AND depth = ?
                   ORDER BY created_at LIMIT ?""",
                (session_id, depth, per_depth_limit),
            ).fetchall()
            samples[int(depth)] = [self._row_to_node(row) for row in rows]
        return samples

    def get_uncondensed_at_depth(self, session_id: str, depth: int,
                                  limit: int = 100, newest: bool = False) -> List[SummaryNode]:
        """Get nodes at a depth that haven't been condensed yet.

        A node is 'uncondensed' if it's not referenced as a source by
        any higher-depth node. ``newest`` selects the newest ``limit``
        nodes instead of the oldest (#653); both return oldest-first.
        """
        return self._select_uncondensed_at_depth(session_id, depth, limit, newest)

    def get_uncondensed_at_depth_without_cover_notes(self, session_id: str, depth: int) -> List[SummaryNode]:
        """Read the oldest merge candidates with the limit applied after excluding notes."""
        return self._select_uncondensed_at_depth(session_id, depth, 100, False, exclude_cover_notes=True)

    def _select_uncondensed_at_depth(self, session_id: str, depth: int, limit: int, newest: bool,
                                     *, exclude_cover_notes: bool = False) -> List[SummaryNode]:
        order = "n.created_at DESC, n.node_id DESC" if newest else "n.created_at"
        filter_notes = "\n                   AND substr(n.summary, 1, ?) != ?" if exclude_cover_notes else ""
        params = (session_id, depth, session_id, depth)
        if exclude_cover_notes:
            params += (len(COVER_NOTE_PREFIX), COVER_NOTE_PREFIX)
        with self._db_lock:
            rows = self._conn.execute(
                f"""SELECT {_NODE_SELECT_N} FROM summary_nodes n
                   WHERE n.session_id = ? AND n.depth = ?
                   AND n.node_id NOT IN (
                       SELECT json_each.value FROM summary_nodes p,
                       json_each(p.source_ids)
                       WHERE p.session_id = ? AND p.depth > ? AND p.source_type = 'nodes'
                   ){filter_notes}
                   ORDER BY {order} LIMIT ?""",
                (*params, limit),
            ).fetchall()
        nodes = [self._row_to_node(r) for r in rows]
        return nodes[::-1] if newest else nodes

    # -- Search -------------------------------------------------------------

    def _summary_search_projection(self, time_bounded: bool) -> tuple[str, str]:
        if time_bounded and self._bounded_search_projection is not None:
            return self._bounded_search_projection
        return self._search_node_select, self._search_recency_sql

    def _summary_search_overlap(
        self, time_from: float | None, time_to: float | None,
    ) -> tuple[list[str], list[float]]:
        clauses: list[str] = []
        params: list[float] = []
        if time_to is not None:
            clauses.append(f"{self._search_earliest_sql} <= ?")
            params.append(time_to)
        if time_from is not None:
            clauses.append(f"{self._search_latest_sql} >= ?")
            params.append(time_from)
        return clauses, params

    def search(self, query: str, session_id: str | None = None,
               limit: int = 20, sort: str | None = None,
               source: str | None = None, *,
               agent_operators: bool = False,
               allow_operators: bool = False,
               time_from: float | None = None,
               time_to: float | None = None,
               term_notes: dict | None = None) -> List[SummaryNode]:
        """FTS5 search across summary nodes.

        Retrieval contract:
        - ``session_id`` limits which sessions are eligible
        - ``session_id=None`` means all sessions; an empty string is treated as
          a literal session id
        - ``source`` filters summaries by descendant raw-message lineage, not by
          session-level source presence
        - mixed-source nodes may match more than one ``source`` filter
        - ``time_from`` and ``time_to`` require overlap with the inclusive
          covered event span. A missing endpoint uses the other endpoint, then
          ``created_at`` if neither is available.
        """
        safe_query = sanitize_fts5_query(query, agent_operators=agent_operators, allow_operators=allow_operators)
        syntax_retried = False
        terms = extract_search_terms(safe_query)
        phrases = extract_quoted_phrases(safe_query)
        # LIKE is the fallback for text sanitization LOSES (CJK/emoji) and for a
        # query with no term left after it. A raw natural-language question is
        # NOT one of those: it sanitizes to a term form the index answers, so it
        # stays on the FTS path (F31 §3).
        if requires_like_fallback(query, safe_query):
            return self._search_like(
                query, session_id=session_id, limit=limit, sort=sort, source=source,
                time_from=time_from, time_to=time_to,
                **({"term_notes": term_notes} if term_notes is not None else {}),
            )

        overlap_clauses, overlap_params = self._summary_search_overlap(time_from, time_to)
        overlap_sql = "".join(f" AND {clause}" for clause in overlap_clauses)
        node_select, recency_sql = self._summary_search_projection(bool(overlap_clauses))
        order_by = _build_search_order_by(sort, recency_sql)
        fetch_limit = compute_search_fetch_limit(limit, terms, phrases)
        candidate_cap = compute_search_candidate_cap(limit)
        apply_directness_adjustment = should_apply_directness_rank_adjustment(terms, phrases)
        max_rank_bonus = compute_directness_rank_bonus_upper_bound(terms, phrases) * 2e-7
        offset = 0
        scanned_rows = 0
        results: list[SummaryNode] = []
        source_match_cache: dict[int, bool] = {}
        while True:
            try:
                with self._db_lock:
                    if session_id is not None:
                        rows = self._conn.execute(
                            f"""SELECT {node_select}, rank as search_rank FROM nodes_fts fts
                               JOIN summary_nodes n ON n.node_id = fts.rowid
                               WHERE nodes_fts MATCH ? AND n.session_id = ?{overlap_sql}
                               ORDER BY {order_by} LIMIT ? OFFSET ?""",
                            (safe_query, session_id, *overlap_params, fetch_limit, offset),
                        ).fetchall()
                    else:
                        rows = self._conn.execute(
                            f"""SELECT {node_select}, rank as search_rank FROM nodes_fts fts
                               JOIN summary_nodes n ON n.node_id = fts.rowid
                               WHERE nodes_fts MATCH ?{overlap_sql}
                               ORDER BY {order_by} LIMIT ? OFFSET ?""",
                            (safe_query, *overlap_params, fetch_limit, offset),
                        ).fetchall()
                scanned_rows += len(rows)
            except sqlite3.Error as exc:
                if agent_operators and not syntax_retried and is_fts5_syntax_error(exc):
                    safe_query = sanitize_fts5_query(query)
                    syntax_retried = True
                    offset = scanned_rows = 0
                    results.clear()
                    continue
                logger.warning("FTS node search failed, falling back to LIKE: %s", exc)
                return self._search_like(
                    query, session_id=session_id, limit=limit, sort=sort, source=source,
                    time_from=time_from, time_to=time_to,
                    **({"term_notes": term_notes} if term_notes is not None else {}),
                )

            raw_nodes = [self._row_to_node(r) for r in rows]
            for node in raw_nodes:
                if source and not self._node_matches_source(node.node_id, source, cache=source_match_cache):
                    continue
                node.search_directness = compute_directness_score(node.summary, terms, phrases)
                if apply_directness_adjustment and node.search_rank is not None:
                    rank_adjustment = max(float(node.search_directness), 0.0)
                    node.search_rank = float(node.search_rank) - (rank_adjustment * 2e-7)
                results.append(node)
            results.sort(key=lambda node: _fts_result_sort_key(node, sort))

            exhausted = len(rows) < fetch_limit or scanned_rows >= candidate_cap
            if source and not exhausted:
                offset += len(rows)
                remaining = candidate_cap - scanned_rows
                if remaining <= 0:
                    return results[:limit]
                fetch_limit = min(fetch_limit * 2, remaining)
                continue

            if exhausted or not apply_directness_adjustment or len(results) <= limit:
                return results[:limit]

            worst_visible_primary = _fts_primary_value(results[min(limit, len(results)) - 1], sort)
            last_fetched_primary = _fts_primary_value(raw_nodes[-1], sort)
            best_unseen_primary = last_fetched_primary - max_rank_bonus
            if best_unseen_primary > worst_visible_primary:
                return results[:limit]

            offset += len(rows)
            remaining = candidate_cap - scanned_rows
            if remaining <= 0:
                return results[:limit]
            fetch_limit = min(fetch_limit * 2, remaining)

    def _search_like(self, query: str, session_id: str | None = None,
                     limit: int = 20, sort: str | None = None,
                     source: str | None = None, *,
                     time_from: float | None = None,
                     time_to: float | None = None,
                     term_notes: dict | None = None) -> List[SummaryNode]:
        # LIKE keeps every character the index cannot spell (emoji, punctuation)
        # because substring matching is the only way to find those rows.
        safe_query = sanitize_like_query(query)
        terms, skipped = limit_like_terms(extract_search_terms(safe_query))
        kept_terms = set(terms)
        phrases, _ = limit_like_terms([phrase for phrase in extract_quoted_phrases(safe_query) if phrase in kept_terms])
        if skipped and term_notes is not None:
            term_notes["skipped"] = max(skipped, term_notes.get("skipped", 0))
        if not terms:
            return []
        fetch_limit = compute_search_fetch_limit(limit, terms, phrases)

        where: list[str] = ["summary IS NOT NULL"]
        args: list[Any] = []
        if session_id is not None:
            where.append("session_id = ?")
            args.append(session_id)
        like_clauses = []
        for term in terms:
            like_clauses.append("summary LIKE ? ESCAPE '\\'")
            args.append(f"%{escape_like(term)}%")
        where.append("(" + " OR ".join(like_clauses) + ")")
        overlap_clauses, overlap_params = self._summary_search_overlap(time_from, time_to)
        node_select, _ = self._summary_search_projection(bool(overlap_clauses))
        where.extend(overlap_clauses)
        args.extend(overlap_params)
        fetch_limit = compute_like_fallback_fetch_limit(limit, terms, phrases)
        base_args = list(args)
        collapse_risky_repeats = contains_risky_fts_ascii(query)
        candidate_cap = compute_search_candidate_cap(limit)
        offset = 0
        scanned_rows = 0
        nodes: list[SummaryNode] = []
        source_match_cache: dict[int, bool] = {}
        while True:
            with self._db_lock:
                rows = self._conn.execute(
                    f"""SELECT {node_select} FROM summary_nodes n
                        WHERE {' AND '.join(where)}
                        LIMIT ? OFFSET ?""",
                    [*base_args, fetch_limit, offset],
                ).fetchall()
            scanned_rows += len(rows)
            for row in rows:
                node = self._row_to_node(row)
                if source and not self._node_matches_source(node.node_id, source, cache=source_match_cache):
                    continue
                score = sum(
                    min(count_term_matches(node.summary, term), 1) if collapse_risky_repeats else count_term_matches(node.summary, term)
                    for term in terms
                )
                if score <= 0:
                    continue
                node.search_rank = -float(score)
                node.search_directness = compute_directness_score(node.summary, terms, phrases)
                nodes.append(node)

            nodes.sort(key=lambda node: _fallback_result_sort_key(node, sort))
            if not source or len(rows) < fetch_limit or scanned_rows >= candidate_cap:
                return nodes[:limit]

            offset += len(rows)
            remaining = candidate_cap - scanned_rows
            if remaining <= 0:
                return nodes[:limit]
            fetch_limit = min(fetch_limit * 2, remaining)

    # -- DAG traversal ------------------------------------------------------

    def get_source_nodes(self, node: SummaryNode) -> List[SummaryNode]:
        """Get the immediate child nodes of a summary node."""
        if node.source_type != "nodes" or not node.source_ids:
            return []
        placeholders = ",".join("?" * len(node.source_ids))
        rows = self._conn.execute(
            f"""SELECT {_NODE_SELECT} FROM summary_nodes
                WHERE node_id IN ({placeholders})
                ORDER BY created_at""",
            node.source_ids,
        ).fetchall()
        return [self._row_to_node(r) for r in rows]

    def get_leaf_sources_through(self, session_id: str,
                                 end_store_id: int) -> List[tuple[int, int, int]]:
        """(node_id, token_count, store_id) for each source row at or before
        ``end_store_id`` of this session's leaf (``messages``) nodes."""
        with self._db_lock:
            rows = self._conn.execute(
                """SELECT n.node_id, n.token_count, source.value
                   FROM summary_nodes AS n, json_each(n.source_ids) AS source
                   WHERE n.session_id = ? AND n.source_type = 'messages'
                     AND source.value <= ?""",
                (session_id, int(end_store_id)),
            ).fetchall()
        return [(int(row[0]), int(row[1] or 0), int(row[2])) for row in rows]

    def covered_leaf_source_ids(self, session_id: str, store_ids: List[int]) -> set[int]:
        """Return the requested ids covered by this session's messages leaves."""
        if not store_ids:
            return set()
        with self._db_lock:
            rows = self._conn.execute(
                """SELECT DISTINCT source.value
                   FROM summary_nodes AS n, json_each(n.source_ids) AS source
                   WHERE n.session_id = ? AND n.source_type = 'messages'
                     AND source.value IN (SELECT value FROM json_each(?))""",
                (session_id, json.dumps(store_ids)),
            ).fetchall()
        return {int(row[0]) for row in rows}

    def leaf_source_ids_after(self, session_id: str, after_store_id: int) -> List[int]:
        """Distinct store_ids after ``after_store_id`` held by this session's leaf (``messages``)
        nodes, in store order. A rotation carries its parent's nodes, so these include the
        parent rows the child's lineage covers (#526)."""
        with self._db_lock:
            rows = self._conn.execute(
                """SELECT DISTINCT CAST(source.value AS INTEGER) AS store_id
                   FROM summary_nodes AS n, json_each(n.source_ids) AS source
                   WHERE n.session_id = ? AND n.source_type = 'messages'
                     AND CAST(source.value AS INTEGER) > ?
                   ORDER BY store_id""",
                (session_id, int(after_store_id)),
            ).fetchall()
        return [int(row[0]) for row in rows]

    def coverage_end(
        self, node_ids: List[int], *, conversation_id: str | None = None, session_id: str | None = None,
    ) -> Optional[int]:
        """Find the greatest source store_id, optionally requiring all sources to belong to one conversation."""
        with self._db_lock:
            return summary_coverage_end(self._conn, node_ids, conversation_id=conversation_id, session_id=session_id)

    def source_message_ids(
        self, node_id: int, *, limit: int,
        since: float | None = None, until: float | None = None,
    ) -> List[int]:
        """Resolve a node to the store_ids of the messages underneath it.

        Walks ``source_ids`` down through nested nodes to the ``messages`` leaves,
        so a derived (depth > 0) node resolves to real rows rather than to the
        child nodes it was built from. Ordered by store_id and bounded by
        ``limit`` so a node summarizing a long session cannot flood a caller.
        Inclusive bounds filter message dates before the limit.

        A node's own summary text is generated prose and is never a citation for
        these rows; this is the lineage link, used to let the source MESSAGES be
        retrieved and cited in their own right.
        """
        if limit <= 0:
            return []
        time_filters = []
        args = [node_id]
        if since is not None or until is not None:
            has_observed_at = self._event_time_dates and any(
                row[1] == "observed_at" for row in self._conn.execute("PRAGMA table_info(messages)")
            )
            event_time = _message_event_time_sql(
                "m.", enabled=self._event_time_dates, has_observed_at=has_observed_at,
            )
        if since is not None:
            time_filters.append(f"{event_time} >= ?")
            args.append(since)
        if until is not None:
            time_filters.append(f"{event_time} <= ?")
            args.append(until)
        sql = (
                """
                WITH RECURSIVE source_walk(source_type, source_id) AS (
                    SELECT n.source_type, CAST(j.value AS INTEGER)
                    FROM summary_nodes n, json_each(n.source_ids) j
                    WHERE n.node_id = ?

                    UNION

                    SELECT child.source_type, CAST(j.value AS INTEGER)
                    FROM summary_nodes child
                    JOIN source_walk walk
                      ON walk.source_type = 'nodes'
                     AND child.node_id = walk.source_id
                    JOIN json_each(child.source_ids) j
                )
                SELECT DISTINCT m.store_id
                FROM source_walk walk
                JOIN messages m
                  ON walk.source_type = 'messages'
                 AND m.store_id = walk.source_id
                ORDER BY m.store_id
                LIMIT ?
                """
        )
        if time_filters:
            sql = sql.replace(
                "ORDER BY m.store_id",
                f"WHERE {' AND '.join(time_filters)}\n                ORDER BY m.store_id",
                1,
            )
            # The walk leads: SQLite may else read every message, oldest first, until enough pass.
            sql = sql.replace("JOIN messages m", "CROSS JOIN messages m", 1)
        with self._db_lock:
            rows = self._conn.execute(sql, (*args, limit)).fetchall()
        return [int(row[0]) for row in rows]

    def _node_matches_source(
        self,
        node_id: int,
        source: str,
        *,
        cache: dict[int, bool] | None = None,
    ) -> bool:
        if not source:
            return True
        normalized_source = _normalize_source_value(source)
        if cache is not None and node_id in cache:
            return cache[node_id]
        legacy_blank_clause = _legacy_blank_source_clause("m.source")
        row = self._conn.execute(
            f"""
            WITH RECURSIVE source_walk(source_type, source_id) AS (
                SELECT n.source_type, CAST(j.value AS INTEGER)
                FROM summary_nodes n, json_each(n.source_ids) j
                WHERE n.node_id = ?

                UNION ALL

                SELECT child.source_type, CAST(j.value AS INTEGER)
                FROM summary_nodes child
                JOIN source_walk walk
                  ON walk.source_type = 'nodes'
                 AND child.node_id = walk.source_id
                JOIN json_each(child.source_ids) j
            )
            SELECT 1
            FROM source_walk walk
            JOIN messages m
              ON walk.source_type = 'messages'
             AND m.store_id = walk.source_id
            WHERE CASE
                    WHEN ? = ? THEN (m.source = ? OR {legacy_blank_clause})
                    ELSE m.source = ?
                  END
            LIMIT 1
            """,
            (node_id, normalized_source, _UNKNOWN_SOURCE, normalized_source, normalized_source),
        ).fetchone()
        matched = row is not None
        if cache is not None:
            cache[node_id] = matched
        return matched

    def get_source_time_window(self, node_ids: List[int]) -> tuple[float | None, float | None]:
        if not node_ids:
            return None, None
        placeholders = ",".join("?" * len(node_ids))
        with self._db_lock:
            row = self._conn.execute(
                f"""SELECT
                        MIN(COALESCE(earliest_at, created_at)),
                        MAX(COALESCE(latest_at, created_at))
                    FROM summary_nodes
                    WHERE node_id IN ({placeholders})""",
                node_ids,
            ).fetchone()
        if not row:
            return None, None
        return row[0], row[1]

    def describe_subtree(self, node_id: int) -> Dict[str, Any]:
        """Return metadata about a node's subtree without loading content."""
        node = self.get_node(node_id)
        if not node:
            return {"error": f"Node {node_id} not found"}

        children = []
        if node.source_type == "nodes":
            for child_node in self.get_source_nodes(node):
                children.append({
                    "node_id": child_node.node_id,
                    "depth": child_node.depth,
                    "token_count": child_node.token_count,
                    "source_token_count": child_node.source_token_count,
                    "expand_hint": child_node.expand_hint,
                })

        return {
            "node_id": node.node_id,
            "depth": node.depth,
            "token_count": node.token_count,
            "source_token_count": node.source_token_count,
            "source_type": node.source_type,
            "num_sources": len(node.source_ids),
            "earliest_at": node.earliest_at,
            "latest_at": node.latest_at,
            "expand_hint": node.expand_hint,
            "children": children,
        }

    # -- Helpers ------------------------------------------------------------

    def _row_to_node(self, row) -> SummaryNode:
        """Decode rows from _NODE_SELECT or _NODE_SELECT_N, optionally
        followed by one trailing search_rank column.
        """
        return SummaryNode(
            node_id=row[0],
            session_id=row[1],
            depth=row[2],
            summary=row[3],
            token_count=row[4],
            source_token_count=row[5],
            source_ids=json.loads(row[6]) if row[6] else [],
            source_type=row[7],
            created_at=row[8],
            earliest_at=row[9],
            latest_at=row[10],
            expand_hint=row[11] or "",
            search_rank=row[12] if len(row) > 12 else None,
        )

    def _reopen_connection(self, *, require_existing: bool = True) -> None:
        if self._conn is not None:
            return
        try:
            self._open_dag_connection(require_existing=require_existing)
            has_nodes = self._conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'summary_nodes'"
            ).fetchone()
            if has_nodes is None:
                self._init_schema()
        except BaseException:
            self._close_connection(checkpoint_wait=0.0)
            raise

    def _close_connection(self, *, checkpoint_wait: float | None = None) -> None:
        conn = getattr(self, "_conn", None)
        if conn:
            if checkpoint_wait is None or checkpoint_wait > 0:
                try:
                    if checkpoint_wait is None:
                        held_checkpoint(conn)
                    else:
                        held_checkpoint(conn, wait=min(0.2, checkpoint_wait))
                except sqlite3.Error:
                    pass
            conn.close()
            self._conn = None

    def close(self) -> None:
        self._close_connection()

    def __del__(self) -> None:  # pragma: no cover - defensive resource cleanup
        try:
            self.close()
        except Exception:
            pass
