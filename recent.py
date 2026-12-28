"""Recent temporal retrieval behind the public tools facade."""

from __future__ import annotations

import inspect
import json
import logging
import os
import sqlite3
from contextlib import nullcontext
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from math import ceil, floor
from time import monotonic
from typing import Any, Dict, TYPE_CHECKING

# Resolve shared helpers/constants at call time: tools also imports this family.
from . import identity_anchor
from . import tools as _tools
from .day_sources import (
    DayCoverage,
    DaySources,
    bounded_rows,
    day_coverage,
    day_coverage_budget,
    day_sources,
    has_event_time_index,
    late_rows,
    late_rows_by_day,
    message_moment,
    missing_schema,
    own_times,
    stored_rows,
    summary_spans,
)
from .head_copy import text_behind_head
from .lifecycle_state import LifecycleStateStore
from .message_copy import content_hash
from .rollup_periods import (
    CoverageNode,
    RecentPeriodWindow,
    UTC_CALENDAR,
    engine_calendar,
    canonical_frontier,
    load_source_lineage,
    parse_recent_period,
    resolve_first_level,
    stored_rollup_zone,
)
from .retrieval_core import incomplete_sentence, lead_with_incomplete
from .rollup_builder import day_text_messages
from .rollup_store import CATCHUP_FINGERPRINT_PREFIX, RollupStore
from .sqlite_util import _sqlite_savepoint, _temporary_sqlite_busy_timeout
from .store import _message_event_time_sql, _message_event_time_trusted_sql

if TYPE_CHECKING:
    from .engine import LCMEngine


# The tools logger, under whatever package name the host loads this plugin as (``hermes_lcm`` in tests,
# ``hermes_plugins.<name>`` in Hermes), so the moved recent family keeps logging where tools.py logs.
logger = logging.getLogger(f"{__package__}.tools" if __package__ else "tools")

def _recent_iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _recent_rollup_bounds(window: RecentPeriodWindow) -> tuple[str, str]:
    start = window.calendar.day(window.start).isoformat()
    if window.rollup_kind == "day":
        end = window.calendar.day(window.end - timedelta(microseconds=1)).isoformat()
        return start, end
    return start, start


def _recent_has_unready_rollups(
    store: RollupStore | _SnapshotStoreReads,
    window: RecentPeriodWindow,
    scope: str,
) -> bool:
    """True when the window is not fully covered by ``ready`` rollups.

    Detects MISSING days (no row at all), not only existing non-ready rows: every
    period the window requires must have a ``ready`` rollup, otherwise the whole
    window falls back (maintainer #389 blocker 1).
    """
    connection = store.connection
    if connection is None:
        return True
    if window.rollup_kind == "day":
        first = window.calendar.day(window.start)
        last = window.calendar.day(window.end - timedelta(microseconds=1))
        expected_count = (last - first).days + 1
    else:
        expected_count = 1
    if expected_count <= 0 or expected_count > _tools._LCM_RECENT_FRONTIER_WORK_LIMIT:
        return True
    start, end = _recent_rollup_bounds(window)
    ready_row = connection.execute(
        """
        SELECT COUNT(*)
        FROM lcm_rollups
        WHERE period_kind = ?
          AND period_start >= ?
          AND period_start <= ?
          AND scope = ?
          AND status = 'ready'
        """,
        (window.rollup_kind, start, end, scope),
    ).fetchone()
    return int(ready_row[0] or 0) != expected_count


_SESSION_WINDOW_CONTENT_SQL = """
    SELECT 1 FROM summary_nodes WHERE session_id = ?
    AND COALESCE(earliest_at, created_at) < ?
    AND COALESCE(latest_at, created_at) >= ? LIMIT 1
"""


def _session_has_window_content(
    engine: "LCMEngine",
    window: RecentPeriodWindow,
    session_id: str,
) -> bool:
    """True when ``session_id`` has a summary node whose covered span overlaps
    the window (earliest < end AND latest >= start), matching the leaf-fallback's
    overlap semantics rather than newest-timestamp-only.
    """
    connection = engine._dag.connection
    if connection is None or not session_id:
        return False
    try:
        with engine._dag._db_lock:
            row = connection.execute(
                _SESSION_WINDOW_CONTENT_SQL,
                (session_id, window.end.timestamp(), window.start.timestamp()),
            ).fetchone()
    except Exception:
        logger.warning("LCM recent coverage read failed; using leaf summaries", exc_info=True)
        return True
    return row is not None


def _recent_ready_rollups(
    engine: "LCMEngine",
    window: RecentPeriodWindow,
    scope: str,
) -> tuple[list[dict[str, object]], str | None]:
    if window.subday:
        return [], "subday_window"
    if not engine._config.temporal_rollups_enabled:
        return [], "temporal_rollups_disabled"

    # Rollups are session-scoped, but the leaf fallback spans the whole
    # conversation family (current + last-finalized session). Only serve rollups
    # when the rollup scope solely covers the window: if another session in that
    # span holds overlapping content (post-rotation retained lineage), fall back
    # to leaf sections, which span the same sessions — so rollup mode never drops
    # a finalized session's content (maintainer #389: match the fallback span).
    for other in _recent_conversation_scope_session_ids(engine):
        if other != scope and _session_has_window_content(engine, window, other):
            return [], "rollups_span_multiple_sessions"

    store: RollupStore | None = None
    try:
        store = RollupStore(engine._dag.db_path)
        return _recent_window_rollups(store, window, scope)
    except Exception:
        logger.debug("LCM recent rollup read failed; using leaf summaries", exc_info=True)
        return [], "rollups_unavailable"
    finally:
        if store is not None:
            store.close()


def _recent_window_rollups(store, window, scope):
    # Invalidation events commit with summary mutations. Wait for maintenance
    # to reconcile them before serving a previously-ready rollup.
    if store.has_pending_invalidations(scope):
        return [], "rollups_invalidation_pending"
    start, end = _recent_rollup_bounds(window)
    if _recent_has_unready_rollups(store, window, scope):
        return [], "rollups_unavailable"
    rollups = store.ready_rollups_for_window(window.rollup_kind, start, end, scope)
    return (rollups, None) if rollups else ([], "rollups_unavailable")


def _recent_conversation_scope_session_ids(engine: "LCMEngine") -> list[str]:
    """Session ids that make up the current conversation family for fallback.

    Rotation reassigns retained higher-depth/carry-forward summaries into the
    new session, but a just-finalized session may still hold retained lineage, so
    the fallback spans the current session plus the conversation's finalized
    session (maintainer #389 blocker 2). Scope identity is otherwise session-based
    (see the operator guide) because summary nodes carry no conversation key.
    """
    ids: list[str] = []
    current = str(engine.current_session_id or "")
    if current:
        ids.append(current)
    lifecycle = getattr(engine, "_lifecycle", None)
    conversation_id = getattr(engine, "current_conversation_id", None)
    if lifecycle is not None and conversation_id:
        try:
            state = lifecycle.get_by_conversation(conversation_id)
        except Exception:  # pragma: no cover - defensive read-only degradation
            state = None
        if state is not None:
            for sid in (state.current_session_id, state.last_finalized_session_id):
                if sid and str(sid) not in ids:
                    ids.append(str(sid))
    return ids or [current]


def _recent_leaf_sections(
    engine: "LCMEngine",
    window: RecentPeriodWindow,
    requested_scope: str,
    limit: int,
) -> tuple[list[dict[str, Any]], int]:
    """Load fallback nodes without retaining their TEMP-staging snapshot."""
    with engine._dag._db_lock:
        connection = engine._dag.connection
        if connection is None:
            return [], 0
        with _sqlite_savepoint(connection):
            return _recent_leaf_sections_staged(
                engine,
                window,
                requested_scope,
                limit,
            )


def _recent_leaf_sections_staged(
    engine: "LCMEngine",
    window: RecentPeriodWindow,
    requested_scope: str,
    limit: int,
    *,
    snapshot_sessions: list[str] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    connection = engine._dag.connection
    if connection is None:
        return [], 0
    # Include retained higher-depth/carry-forward summaries, not just depth-0
    # current-session leaves, mirroring how lcm_grep/describe select across
    # depths and retained lineage (maintainer #389 blocker 2).
    # Include any summary whose covered span INTERSECTS the window, not only
    # those whose newest timestamp lands inside it: a summary spanning several
    # days (earliest before the window, latest inside, or vice versa) still holds
    # window content and must be returned (maintainer #389: overlap, not
    # latest_at). Overlap = earliest < window.end AND latest >= window.start.
    where = [
        "COALESCE(earliest_at, created_at) < ?",
        "COALESCE(latest_at, created_at) >= ?",
    ]
    params: list[object] = [window.end.timestamp(), window.start.timestamp()]
    if requested_scope == "conversation":
        session_ids = (
            _recent_conversation_scope_session_ids(engine)
            if snapshot_sessions is None else snapshot_sessions
        )
        placeholders = ",".join("?" for _ in session_ids)
        where.append(f"session_id IN ({placeholders})")
        params.extend(session_ids)
    # Probe one sentinel row beyond the work cap without an expression ORDER BY.
    # The session index can stop at the sentinel instead of scanning/sorting the
    # full matching corpus; ordering happens only after this set is proven small.
    probe_params = [*params, _tools._LCM_RECENT_FRONTIER_WORK_LIMIT + 1]
    try:
        with engine._dag._db_lock:
            id_rows = connection.execute(
                f"""
                SELECT node_id
                FROM summary_nodes
                WHERE {' AND '.join(where)}
                LIMIT ?
                """,
                probe_params,
            ).fetchall()
            if len(id_rows) > _tools._LCM_RECENT_FRONTIER_WORK_LIMIT:
                logger.warning(
                    "LCM recent fallback exceeded the %d-node canonical frontier "
                    "bound; returning no partial frontier",
                    _tools._LCM_RECENT_FRONTIER_WORK_LIMIT,
                )
                return [], 0
            if not id_rows:
                return [], 0

            connection.execute(
                "CREATE TEMP TABLE IF NOT EXISTS lcm_recent_frontier_ids "
                "(node_id INTEGER PRIMARY KEY) WITHOUT ROWID"
            )
            connection.execute("DELETE FROM temp.lcm_recent_frontier_ids")
            try:
                connection.executemany(
                    "INSERT INTO temp.lcm_recent_frontier_ids(node_id) VALUES(?)",
                    ((int(row[0]),) for row in id_rows),
                )
                rows = connection.execute(
                    """
                    SELECT node.node_id, node.session_id, node.summary,
                           node.token_count, node.depth, node.source_ids,
                           node.source_type,
                           COALESCE(node.earliest_at, node.created_at) AS earliest_at,
                           COALESCE(node.latest_at, node.created_at) AS latest_at
                    FROM temp.lcm_recent_frontier_ids wanted
                    JOIN summary_nodes node ON node.node_id = wanted.node_id
                    ORDER BY COALESCE(node.latest_at, node.created_at) DESC,
                             node.node_id DESC
                    """
                ).fetchall()
            finally:
                connection.execute("DELETE FROM temp.lcm_recent_frontier_ids")

            source_lineage = load_source_lineage(
                connection,
                [int(row[0]) for row in rows],
                limit=_tools._LCM_RECENT_FRONTIER_WORK_LIMIT,
            )
    except Exception:
        logger.debug(
            "LCM recent fallback or transitive lineage read failed closed",
            exc_info=True,
        )
        return [], 0

    candidates: list[CoverageNode] = []
    by_id: dict[int, sqlite3.Row] = {}
    for row in rows:
        node_id = int(row[0])
        source_type = str(row[6] or "")
        source_node_ids: tuple[int, ...] = ()
        if source_type == "nodes" and row[5]:
            try:
                source_node_ids = tuple(int(value) for value in json.loads(row[5]))
            except Exception:  # Source metadata can be malformed or too deeply nested.
                source_node_ids = ()
        candidates.append(
            CoverageNode(
                node_id=node_id,
                depth=int(row[4] or 0),
                source_node_ids=source_node_ids,
                earliest_at=row[7],
                latest_at=row[8],
            )
        )
        by_id[node_id] = row

    # Suppress any child whose coverage is contained by an overlapping selected
    # parent, THEN apply the limit — so duplicated lineage cannot consume the
    # public budget twice (maintainer #389 C1). ``rows`` is already ordered
    # newest-first, and canonical_frontier preserves that order.
    try:
        frontier_rows = [
            by_id[node.node_id]
            for node in canonical_frontier(candidates, source_lineage=source_lineage)
        ]
    except Exception:
        logger.debug("LCM recent canonical frontier failed closed", exc_info=True)
        return [], 0
    sections = [
        {
            "kind": "leaf_summary",
            "node_id": int(row[0]),
            "session_id": str(row[1]),
            "token_count": int(row[3] or 0),
            "earliest_at": row[7],
            "latest_at": row[8],
            "content": str(row[2] or ""),
            "content_truncated": False,
        }
        for row in frontier_rows[:limit]
    ]
    return sections, len(frontier_rows)


def _recent_rollup_sections(rollups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sections: list[dict[str, Any]] = []
    for rollup in sorted(rollups, key=lambda row: str(row["period_start"]), reverse=True):
        token_count = int(rollup.get("token_count") or 0)
        sections.append(
            {
                "kind": "rollup",
                "rollup_id": int(rollup["rollup_id"]),
                "period_kind": str(rollup["period_kind"]),
                "period_start": str(rollup["period_start"]),
                "status": str(rollup["status"]),
                "token_count": token_count,
                "content": f"Tokens: {token_count}\n{rollup.get('summary') or ''}",
                "content_truncated": False,
            }
        )
    return sections


def _bounded_recent_json(response: dict[str, Any], sections: list[dict[str, Any]]) -> str:
    response["sections"] = []
    response["total_sections"] = len(sections)
    response["returned_sections"] = 0
    response["truncated"] = False
    provenance = response.setdefault("provenance", {})

    def encode() -> str:
        # Provenance is bound to the sections actually RETURNED, not to every
        # candidate rollup: a large ready-rollup set must not serialize thousands
        # of provenance rows outside the char budget (maintainer #389 C2). Because
        # this runs inside every fit check, the per-section provenance entry is
        # counted against the cap in lockstep with its section.
        provenance["rollups"] = [
            {"rollup_id": int(section["rollup_id"]), "status": str(section["status"])}
            for section in response["sections"]
            if section.get("kind") == "rollup"
        ]
        return json.dumps(response, ensure_ascii=False)

    for section in sections:
        response["sections"].append(section)
        response["returned_sections"] = len(response["sections"])
        if len(encode()) <= _tools._LCM_RECENT_MAX_RESPONSE_CHARS:
            continue

        response["sections"].pop()
        response["returned_sections"] = len(response["sections"])
        content = str(section.get("content") or "")
        low, high = 0, len(content)
        best: dict[str, Any] | None = None
        while low <= high:
            midpoint = (low + high) // 2
            candidate = dict(section)
            candidate["content"] = content[:midpoint]
            candidate["content_truncated"] = midpoint < len(content)
            response["sections"].append(candidate)
            response["returned_sections"] = len(response["sections"])
            fits = len(encode()) <= _tools._LCM_RECENT_MAX_RESPONSE_CHARS
            response["sections"].pop()
            response["returned_sections"] = len(response["sections"])
            if fits:
                best = candidate
                low = midpoint + 1
            else:
                high = midpoint - 1
        if best is not None:
            response["sections"].append(best)
            response["returned_sections"] = len(response["sections"])
        response["truncated"] = True
        break

    if response["returned_sections"] < response["total_sections"]:
        response["truncated"] = True
    return encode()


def _bounded_recent_fallback_json(
    response: dict[str, Any],
    sections: list[dict[str, Any]],
    total_sections: int,
) -> str:
    original = _bounded_recent_json(response, sections)
    if not response["truncated"] and total_sections == len(sections):
        return original

    # Add metadata only after the serializer has selected and sized the sections.
    cap = _tools._LCM_RECENT_MAX_RESPONSE_CHARS
    response.update(total_sections=total_sections, truncated=True)
    with_total = json.dumps(response, ensure_ascii=False)
    if len(with_total) > cap:
        return original

    response["shortened_sections_note"] = (
        "Open shortened sections with lcm_expand(node_id=..., session_id=...). "
        "If total_sections exceeds returned_sections, more sections exist in the window."
    )
    with_note = json.dumps(response, ensure_ascii=False)
    return with_note if len(with_note) <= cap else with_total


def lcm_recent(args: Dict[str, Any], **kwargs: Any) -> str:
    """Read recent conversation evidence from one bounded SQLite snapshot."""
    deadline = monotonic() + _READ_SECONDS
    engine = _tools._require_engine(kwargs)
    if engine is None:
        return json.dumps({"error": "LCM engine not initialized"})

    try:
        # The parser intentionally validates missing/untyped tool input.
        now = datetime.now(timezone.utc)
        calendar = engine_calendar(engine)
        window = parse_recent_period(args.get("period"), now=now, calendar=calendar)
    except ValueError as exc:
        return json.dumps({"error": str(exc)})

    requested_scope = str(args.get("scope", "conversation")).strip().lower()
    if requested_scope != "conversation":
        return json.dumps({"error": "scope must be one of: conversation"})

    parsed_limit, limit_error = _tools._parse_strict_int(
        args.get("limit", _tools._LCM_RECENT_DEFAULT_LIMIT),
        "limit",
    )
    if limit_error:
        return json.dumps({"error": limit_error})
    if parsed_limit is None or parsed_limit <= 0:
        return json.dumps({"error": "limit must be a positive integer"})
    requested_limit = parsed_limit
    limit = min(requested_limit, _tools._LCM_RECENT_HARD_LIMIT_CAP)

    return _read_recent_snapshot(
        engine, window, now, requested_limit, limit, deadline,
        require_summary_leads=kwargs.get("require_summary_leads", False),
    )


def _legacy_response(engine, window, requested_limit, limit, rollups, fallback_reason, sessions):
    fallback = not rollups

    response: dict[str, Any] = {
        "period": window.period,
        "scope": "conversation",
        "window": {
            "start": _recent_iso(window.start),
            "end": _recent_iso(window.end),
        },
        "limit": limit,
        "char_limit": _tools._LCM_RECENT_MAX_RESPONSE_CHARS,
        "mode": "leaf_summary_fallback" if fallback else "rollup",
        # ``provenance.rollups`` is filled by _bounded_recent_json from the
        # sections actually returned (bounded by limit + char cap);
        # ``rollups_covered`` counts all matching rows before the limit and char cap.
        "provenance": {"fallback": fallback},
        "rollups_covered": len(rollups or ()),
    }
    if window.calendar.enabled:
        response["time_zone"] = window.calendar.name
    if window.calendar.unknown:
        response["time_zone_note"] = window.calendar.unknown
    if fallback_reason is not None:
        response["fallback_reason"] = fallback_reason
    if requested_limit > _tools._LCM_RECENT_HARD_LIMIT_CAP:
        response["limit_clamped_from"] = requested_limit
    if fallback:
        sections, total_sections = _recent_leaf_sections_staged(
            engine, window, "conversation", limit, snapshot_sessions=sessions,
        )
        return _bounded_recent_fallback_json(response, sections, total_sections), total_sections
    sections = _recent_rollup_sections(rollups)[:limit]
    return _bounded_recent_json(response, sections), len(rollups)


MAX_DAY_PROBES = 400
_DAY_SAMPLE = 16
_RAW_HANDLES = 3
_MAX_SEEDS = 16
_READ_SECONDS = 0.5
_MAX_PREDECESSOR_HOPS = 256
_UTC = timezone.utc
_DAY = timedelta(days=1)
_ROLLUP_COLUMNS = ("rollup_id", "period_kind", "period_start", "status", "token_count", "summary", "source_fingerprint")


@dataclass
class _DayRead:
    start: datetime
    end: datetime
    sources: DaySources
    raw: DayCoverage
    rollup: dict | None = None
    miss: str | None = None
    lead: int | None = None
    replay_uncertain: bool = False
    cut: bool = False  # The check by message time did not finish for this day.
    held: frozenset[int] = frozenset()  # The messages in the stored text, or in the summaries, that stand for the day.
    # The day's messages that these lack: stored later, or in a summary with other days. They keep no week from its text.
    beside: tuple[tuple[int, float], ...] = ()
    later: tuple[tuple[int, float], ...] = ()  # Stored later, and shown by a summary; the text of a week lacks them.

    @property
    def has_content(self) -> bool:
        return bool(self.sources.nodes or self.raw.uncovered or self.rollup or self.beside)

    def has_other_session(self, scope: str) -> bool:
        return bool(self.raw.sessions_with_messages - {scope}) or any(
            node.session_id != scope for node in self.sources.nodes
        )


def _optional_select(conn, sql, params=()):
    try:
        return conn.execute(sql, params).fetchall()
    except sqlite3.OperationalError as exc:
        if not missing_schema(exc):
            raise
        return None


class _NamedRowQueries:
    def __init__(self, conn):
        self.conn = conn

    def execute(self, sql, params=()):
        cursor = self.conn.execute(sql, params)
        # The store readers expect named rows. Set this only on the new cursor.
        cursor.row_factory = sqlite3.Row
        return cursor


class _SnapshotStoreReads:
    """Run the store read methods on the DAG snapshot without opening a store."""

    get_by_conversation = LifecycleStateStore.get_by_conversation
    _row_to_state = LifecycleStateStore._row_to_state
    has_pending_invalidations = RollupStore.has_pending_invalidations
    ready_rollups_for_window = RollupStore.ready_rollups_for_window
    _row_to_rollup = RollupStore._row_to_rollup

    def __init__(self, conn):
        self.connection = conn
        self._conn = _NamedRowQueries(conn)


def _snapshot_family(store, engine, scope):
    conversation = getattr(engine, "current_conversation_id", None)
    if getattr(engine, "_lifecycle", None) is not None and conversation:
        try:
            state = store.get_by_conversation(conversation)
        except Exception as exc:
            logger.debug("LCM recent family read failed", exc_info=True)
            return [scope], exc
        if state is not None:
            return list(dict.fromkeys(
                str(session) for session in (scope, state.current_session_id,
                                             state.last_finalized_session_id) if session
            )) or [scope], None
    return [scope], None


def _snapshot_raw_sessions(conn, family, engine):
    """Keep the family first and flag gaps while following its recorded predecessors."""
    sessions = dict.fromkeys(family)
    complete = True
    for session in family:
        seen = {session}
        for hop in range(_MAX_PREDECESSOR_HOPS + 1):
            try:
                row = conn.execute(
                    "SELECT value FROM metadata WHERE key = ?",
                    (f"rotation_predecessor_session:{session}",),
                ).fetchone()
                if row is None:
                    break
                predecessor = json.loads(row[0])
            except (sqlite3.Error, ValueError, TypeError, RecursionError):
                complete = False
                break
            if (hop == _MAX_PREDECESSOR_HOPS or not isinstance(predecessor, str)
                    or not predecessor or predecessor in seen):
                complete = False
                break
            sessions[predecessor] = None
            seen.add(predecessor)
            session = predecessor
    if complete:
        failed = getattr(engine, "_rotation_lineage_unrecorded", ())
        complete = sessions.keys().isdisjoint(failed)
    if complete and identity_anchor._ROTATION_LINEAGE_UNRECORDED:
        db_path = getattr(engine._dag, "db_path", None)
        if db_path is not None:
            canonical_path = os.path.realpath(str(db_path))
            complete = not any(
                (canonical_path, session) in identity_anchor._ROTATION_LINEAGE_UNRECORDED
                for session in sessions
            )
    return tuple(sessions), complete


def _missing_recent_schema(exc):
    return isinstance(exc, sqlite3.OperationalError) and missing_schema(exc)


def _snapshot_legacy_rollups(store, window, scope, family, enabled):
    """Return None for rollup rows after a read fault that main tolerates."""
    if window.subday:
        return [], "subday_window"
    if not enabled:
        return [], "temporal_rollups_disabled"
    try:
        for session in family:
            if not session or session == scope:
                continue
            row = store.connection.execute(
                _SESSION_WINDOW_CONTENT_SQL,
                (session, window.end.timestamp(), window.start.timestamp()),
            ).fetchone()
            if row is not None:
                return [], "rollups_span_multiple_sessions"
    except Exception:
        logger.warning("LCM recent coverage read failed; using leaf summaries", exc_info=True)
        return None, "rollups_span_multiple_sessions"
    try:
        return _recent_window_rollups(store, window, scope)
    except Exception as exc:
        logger.debug("LCM recent rollup read failed; using leaf summaries", exc_info=True)
        # Main repairs a missing lcm_rollup_sources table by writing. This reader is read-only.
        return ([] if _missing_recent_schema(exc) else None), "rollups_unavailable"


def _rollup_for_interval(conn, scope, kind, start, end, days, calendar=UTC_CALENDAR):
    if any(day.has_other_session(scope) for day in days):
        return None, "family", None
    # A longer window can spend the shared coverage budget before this day,
    # leaving a sampled proof and making the rollup ineligible.
    for day in days:
        if day.raw.proof != "exact":
            return None, day.raw.proof, None
    rows = _optional_select(conn, """
        SELECT rollup_id, period_kind, period_start, status, token_count, summary, source_fingerprint
        FROM lcm_rollups WHERE scope = ? AND period_kind = ? AND period_start = ?
    """, (scope, kind, calendar.day(start).isoformat()))
    if not rows:
        return None, "absent", None
    row = dict(zip(_ROLLUP_COLUMNS, rows[0]))
    if row["status"] != "ready":
        return None, str(row["status"]), None
    pending = _optional_select(conn, """
        SELECT 1 FROM lcm_rollup_invalidations WHERE scope = ?
        AND covered_start < ? AND covered_end >= ? LIMIT 1
    """, (scope, end.timestamp(), start.timestamp()))
    if pending is None or pending:
        return None, "invalidation", None
    sources = _optional_select(conn, """
        SELECT source.node_id FROM lcm_rollup_sources source
        LEFT JOIN summary_nodes node ON node.node_id = source.node_id
        WHERE source.rollup_id = ?
        ORDER BY COALESCE(node.latest_at, node.created_at) DESC, source.node_id DESC LIMIT 1
    """, (row["rollup_id"],))
    if sources is None:
        return None, "absent", None
    return row, None, int(sources[0][0]) if sources else None


def _text_messages(conn, config, scope, day, rollup_id, mark, calendar):
    """The messages of the day that its stored text holds; None if the text holds another day's words."""
    sources, mark = day.sources, str(mark or "")
    config = resolve_first_level(conn, config)
    first = mark.removeprefix(CATCHUP_FINGERPRINT_PREFIX).startswith("first:")
    if not (first or config.rollup_from_first_level):  # Made of whole summaries, and this store builds no other.
        return sources.covered_ids.union(sources.other_source_ids, (pair[0] for pair in sources.mixed))
    held = day_text_messages(conn, config, scope, calendar.day(day.start), rollup_id, mark, calendar, sources.leaves)
    return held if held is not None or config.rollup_from_first_level else frozenset()


def _probe_recent_day(conn, family, start, end, closed, enabled, family_known, own,
                      calendar=UTC_CALENDAR, config=None, span=None, wide=False, leads=False, spans=None):
    lo, hi = start.timestamp(), end.timestamp()
    sources = day_sources(conn, family, lo, hi, cap=_tools._LCM_RECENT_FRONTIER_WORK_LIMIT,
                          own=None if leads else own, span=span, wide=wide, spans=spans)  # A shared summary is a lead, too.
    if not family_known:
        sources = replace(sources, uncertain=True)
    raw = day_coverage(conn, family, lo, hi, sources, sample=_DAY_SAMPLE, own=own)
    day = _DayRead(start, end, sources, raw, held=sources.covered_ids)
    if closed and enabled:
        if family_known:
            day.rollup, day.miss, day.lead = _rollup_for_interval(
                conn, family[0], "day", start, end, [day], calendar,
            )
            # Also a text that isn't taken here: the stored sections and the week can still hold it.
            for text in (own or not config.event_time_dates) and _optional_select(conn, (
                    "SELECT rollup_id, source_fingerprint FROM lcm_rollups WHERE scope = ? AND period_kind = 'day' "
                    "AND period_start = ? AND status = 'ready'"), (family[0], calendar.day(start).isoformat())) or ():
                held = _text_messages(conn, config, family[0], day, *text, calendar)
                if held is None:
                    day.rollup, day.miss, day.lead = None, "other_day", None
                elif day.rollup:
                    day.held = held
        else:
            day.miss = "family"
    if leads:  # They come from the summaries; the miss status is kept for maintenance seeding.
        day.rollup, day.held = None, sources.covered_ids
    day.beside = tuple(pair for pair in sources.mixed if pair[0] not in day.held)
    return day


def _guard_recent_day(conn, day, family, sessions, chain_complete, conversation_id, own, observed, stop):
    """Add what was sent on the day and stored later; on an empty day also what earlier sessions stored on it."""
    lo, hi = day.start.timestamp(), day.end.timestamp()
    rows = observed.get(lo, {}) if observed is not None else late_rows(
        conn, sessions, lo, hi, conversation_id, own, conn.check_deadline)
    late = {pair[0] for pairs in rows.values() for pair in pairs} - (day.held if day.rollup else frozenset())
    empty = not day.has_content
    earlier = stored_rows(conn, [name for name in sessions if name not in family], lo, hi, own) if empty else {}
    if late and observed is None:
        listed = late.union(pair[0] for pairs in earlier.values() for pair in pairs)
        late -= _find_late_copies(conn, day, late, listed, family, conversation_id, own, stop)
    rows = {session: [pair for pair in pairs if pair[0] in late] for session, pairs in rows.items()}
    for session, pairs in earlier.items():
        rows.setdefault(session, []).extend(pairs)
    replay = bounded_rows(rows, sample=_DAY_SAMPLE, check_deadline=conn.check_deadline)
    day.beside += tuple(pair for pair in replay.uncovered if pair[0] in late - day.held)
    day.later = tuple(pair for pair in replay.uncovered if pair[0] in late & day.held)
    day.replay_uncertain = not (empty or chain_complete)
    day.raw = replace(
        day.raw, uncovered=(*day.raw.uncovered, *(pair for pair in replay.uncovered if pair[0] not in late)),
        proof=day.raw.proof if day.raw.proof != "exact" else replay.proof if chain_complete else "uncertain")


def _mark_guard_uncertain(days, *, cut=True):
    for day in days:
        day.cut = cut
        day.replay_uncertain = True
        day.raw = replace(day.raw, proof="uncertain")


def _guard_recent_days(conn, days, family, sessions, chain_complete, conversation_id, own):
    # A date the zone skipped has no length; its start is the next day's start.
    days = [day for day in days if day.start < day.end and (day.has_content or day.raw.proof == "exact")]
    if not days:
        return
    next_day = 0
    try:
        if own is None:  # A store without this schema never has the check: nothing was cut off.
            return _mark_guard_uncertain(days, cut=False)
        observed = None
        if not has_event_time_index(conn):
            observed = late_rows_by_day(
                conn, sessions, [(day.start.timestamp(), day.end.timestamp()) for day in days], own, conn.check_deadline)
        stop = (monotonic() + conn.deadline) / 2
        for next_day, day in enumerate(days):
            conn.check_deadline()
            _guard_recent_day(conn, day, family, sessions, chain_complete, conversation_id, own, observed, stop)
    except _RecentQueryDeadline:
        _mark_guard_uncertain(days[next_day:])
    except sqlite3.OperationalError as exc:
        code = (getattr(exc, "sqlite_errorcode", 0) or 0) & 255
        if not missing_schema(exc) and code not in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED}:
            raise
        # A store without this schema never has the check: nothing was cut off.
        _mark_guard_uncertain(days[next_day:], cut=not missing_schema(exc))


def _rollup_interval(row, calendar):
    return calendar.bounds(row["period_kind"], date.fromisoformat(row["period_start"]))


def _rollup_has_full_coverage(days, scope):
    return all(day.raw.proof == "exact" and not day.raw.uncovered and day.miss != "other_day"
               and not day.has_other_session(scope) for day in days)


def _find_late_copies(conn, day, late, listed, family, conversation_id, own, stop):
    """Find the messages that Hermes only stored again later, with their old time.

    A copy has the same chat, trusted sending time, role, text and tool fields as an earlier row that stands in the
    answer for this day, or that another day of this chat has: then it belongs to that day, as the earlier row does.
    Two known senders make two messages, a row without one belongs to the first of them, and a time carried over from an
    earlier message proves nothing.
    Without the index of sending times, or when half of the time left is not enough, nothing counts as a copy.
    """
    shown = listed.union(day.sources.covered_ids, (pair[0] for pair in (*day.sources.mixed, *day.raw.uncovered)))
    alike, copies = {}, set()
    lo, hi = day.start.timestamp(), day.end.timestamp()
    try:
        for store_id, session, sender, stored, sent, *fields in conn.execute(
            f"SELECT store_id, session_id, sender_id, timestamp, {own.sent}, observed_at, role, content, tool_call_id, tool_calls, "
            "tool_name FROM (SELECT DISTINCT observed_at AS at FROM messages WHERE store_id IN (SELECT value FROM json_each(?))) "
            "CROSS JOIN messages INDEXED BY idx_msg_conversation_observed "
            f"WHERE conversation_id IN (?, '') AND observed_at = at AND {_message_event_time_trusted_sql()} "
            f"AND NOT {own.carried}",
            (json.dumps(sorted(late)), conversation_id),
        ):
            if monotonic() >= stop:
                return set()
            if store_id in shown or not lo <= message_moment(stored, sent, own.calendar) < hi and (
                    session in family or store_id in day_sources(conn, family, stored, stored + 1, cap=_DAY_SAMPLE).covered_ids):
                alike.setdefault((fields[0], content_hash(*fields[1:])), []).append((store_id, sender))
    except (_RecentQueryDeadline, sqlite3.Error):
        return set()
    for rows in alike.values():
        senders = []
        for store_id, sender in sorted(rows):
            same = next((n for n, other in enumerate(senders) if None in (sender, other) or sender == other), None)
            if same is None:
                senders.append(sender)
            else:
                copies.add(store_id)
                senders[same] = senders[same] or sender
    return copies & late


def _uncovered(days, *, stored=False):
    """What the summaries of these days lack, or a text ``stored`` for all of them, newest first; each row once."""
    proof = next((level for level in ("uncertain", "sampled") if any(day.raw.proof == level for day in days)), "exact")
    pairs = {pair for day in days for pair in (*day.raw.uncovered, *day.beside, *(day.later if stored else ()))}
    return DayCoverage(frozenset(), tuple(sorted(pairs, key=lambda pair: (pair[1], pair[0]), reverse=True)), proof)


def _name_beside(conn, legacy, legacy_bytes, days, event_time_dates, own, calendar, conversation_id, followed):
    """Give a stored-section answer what belongs to the time of its texts and isn't in them; without any, keep its bytes.

    An answer made of the days carries these sections, too: there only what was stored later or stands in a summary with
    other days is named beside them, because the days name the others.
    """
    rests, shown = [], []
    for section in legacy["sections"]:
        if section["kind"] == "rollup":
            start, end = _rollup_interval(section, calendar)
            included = [day for day in days if start <= day.start < end]
            raw, beside = _uncovered(included, stored=True), any(day.beside or day.later for day in included)
            section = section if beside else dict(section)
            if raw.uncovered:
                section.update(uncovered=_format_uncovered(raw), omitted=max(0, len(raw.uncovered) - _RAW_HANDLES))
                if raw.proof != "exact":
                    section["coverage_proof"] = raw.proof
                rests.append(_RecentSection(start, end, section, [], [], raw.uncovered, beside=beside))
        shown.append(section)
    if not rests:
        return legacy_bytes
    legacy = {**legacy, "sections": shown}
    _recent_load_rest(conn, rests, event_time_dates)
    _recent_read_messages(conn, rests, event_time_dates, own, conversation_id)
    for rest in rests:
        rest.fields["uncovered"].update(rest.load_rest or {})
    said = [(rest.fields, rest) for rest in rests if rest.said]
    _shorten_legacy(legacy, _words_room(said, legacy["char_limit"]))
    legacy["truncated"] |= not _fit_said(legacy, said, calendar, legacy["char_limit"], followed)
    return _encode_recent(legacy)


def _day_count(calendar, start, end):
    return (calendar.day(end - timedelta(microseconds=1)) - calendar.day(start)).days + 1


def _legacy_rollups_eligible(conn, rollups, days, now, scope, enabled, calendar):
    for row in rollups:
        start, end = _rollup_interval(row, calendar)
        included = [day for day in days if start <= day.start < end]
        if (not enabled or end > now or len(included) != _day_count(calendar, start, end)
                or not _rollup_has_full_coverage(included, scope)):
            return False
        selected, _, _ = _rollup_for_interval(conn, scope, row["period_kind"], start, end, included, calendar)
        if selected is None:
            return False
    return True


def _legacy_represents_day(sections, day, rollups, calendar):
    if rollups:
        return any(start <= day.start < end for start, end in (_rollup_interval(row, calendar) for row in sections))
    # Legacy sections used span overlap, including parents that represent the
    # finer children chosen for this day. Coverage certainty is checked separately.
    return any(section["latest_at"] >= day.start.timestamp()
               and section["earliest_at"] < day.end.timestamp() for section in sections)


def _use_legacy_floor(conn, legacy, cut, frontier_count, rollups, days, now, scope, enabled, incomplete, calendar):
    # Temporary compatibility floor (#3286). Remove after one release with composition.
    return (
        not incomplete
        and not cut
        and len(legacy["sections"]) == frontier_count
        and all(section.get("earliest_at", float("-inf")) < now.timestamp()
                for section in legacy["sections"])
        and all(day.raw.proof == "exact" and not day.raw.uncovered for day in days)
        # A stored text already names what stands beside it; a summary can't.
        and (rollups or not any(stored >= day.end.timestamp() for day in days for _, stored in day.beside))
        and all(_legacy_represents_day(legacy["sections"], day, rollups, calendar)
                for day in days if day.has_content)
        and _legacy_rollups_eligible(conn, rollups, days, now, scope, enabled, calendar)
    )


@lru_cache(maxsize=32)
def _accepts_seed(function):
    parameters = inspect.signature(function).parameters
    return any(parameter.kind == inspect.Parameter.VAR_KEYWORD or (
        parameter.name == "seed" and parameter.kind in {
            inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD,
        }
    ) for parameter in parameters.values())


def _request_recent_seeds(engine, scope, days, calendar=UTC_CALENDAR):
    seed = tuple(
        ("day", calendar.day(day.start).isoformat()) for day in days
        if day.miss in {"absent", "stale", "failed", "time_zone", "other_day"}
        and not day.sources.uncertain
        and (day.miss == "other_day" or any(node.session_id == scope for node in day.sources.nodes) or day.sources.mixed)
    )[:_MAX_SEEDS]
    if not seed:
        return
    try:
        is_stateless = getattr(engine, "_thread_context_stateless", None)
        if is_stateless is not None and is_stateless():
            return
        schedule = getattr(engine, "_schedule_rollup_maintenance", None)
        if schedule is not None and _accepts_seed(getattr(schedule, "__func__", schedule)):
            schedule(scope, seed=seed)
    except Exception:
        logger.debug("LCM recent rollup seed request failed", exc_info=True)


def _recent_day_bounds(window, now):
    end = min(window.end, now)
    if end <= window.start:
        return window.calendar.day(window.start), 0
    newest = window.calendar.day(end - timedelta(microseconds=1))
    return newest, (newest - window.calendar.day(window.start)).days + 1


class _RecentQueryDeadline(Exception):
    """The reader's cooperative stop between SQLite queries."""


class _RecentDayQueries:
    def __init__(self, conn, deadline):
        self.conn = conn
        self.deadline = deadline

    def check_deadline(self):
        if monotonic() >= self.deadline:
            raise _RecentQueryDeadline

    def execute(self, sql, params=()):
        # The deadline can be exceeded by one indexed query. The day candidate
        # scan filters earliest_at after the (session_id, latest_at) index seek.
        self.check_deadline()
        return self.conn.execute(sql, params)


def _unread_recent(window, now, newest, count, requested_limit, limit, failure):
    result = _composed_response(window, now, [], newest, count, requested_limit, limit, failure)
    _section_metadata(result, [], 0, bool(result["unknown_ranges"]))
    return _encode_recent(result)


def _read_recent_snapshot(engine, window, now, requested_limit, limit, deadline, *, require_summary_leads=False):
    scope = str(engine.current_session_id or "")
    enabled = engine._config.temporal_rollups_enabled and not window.subday
    event_time_dates = getattr(engine._config, "event_time_dates", True)
    conversation_id = getattr(engine, "current_conversation_id", None)
    calendar = window.calendar
    newest, count = _recent_day_bounds(window, now)
    if calendar.enabled and window.start == window.end:
        # A date the zone skipped has no instants, so no query may find a summary.
        return _unread_recent(window, now, newest, count, requested_limit, limit, None)
    visits = min(count, MAX_DAY_PROBES)
    days = []
    sections = None
    floor = False
    failure = None
    legacy_bytes = None
    followed = legacy_followed = {}
    lock = engine._dag._db_lock
    if not lock.acquire(timeout=max(0, deadline - monotonic())):
        return _unread_recent(window, now, newest, count, requested_limit, limit, "contention")
    try:
        try:
            conn = engine._dag.connection
            if conn is None:
                return _unread_recent(window, now, newest, count, requested_limit, limit, "contention")
            owns_transaction = not conn.in_transaction
            try:
                if owns_transaction:
                    conn.execute("BEGIN DEFERRED")
                store = _SnapshotStoreReads(conn)
                family, rollup_family_error = _snapshot_family(store, engine, scope) if enabled else ([scope], None)
                # Read the zone note in the rollups' snapshot. Rollups of another
                # zone are missing for every path below, the legacy one included.
                mismatch = enabled and (calendar.unknown or (stored_rollup_zone(conn) or "UTC") != calendar.name)
                if mismatch:
                    rollups, reason = [], "time_zone"
                    enabled = False
                else:
                    rollups, reason = _snapshot_legacy_rollups(store, window, scope, family, enabled)
                if require_summary_leads and rollups:
                    rollups, reason = [], "rollups_without_summary_leads"
                leaf_family_error = None
                if not rollups:
                    # Main resolves the family again on the leaf path, including
                    # when the earlier rollup lookup failed transiently.
                    family, leaf_family_error = _snapshot_family(store, engine, scope)
                # Main's bounded read keeps its own SQLite waits and frontier
                # semantics even when acquiring the lock spent the deadline.
                legacy_bytes, frontier_count = _legacy_response(
                    engine, window, requested_limit, limit, rollups, reason, family,
                )
                family_errors = [err for err in (rollup_family_error, leaf_family_error) if err is not None]
                if rollups is None or any(not _missing_recent_schema(err) for err in family_errors):
                    return legacy_bytes
                family_known = not family_errors
                legacy = json.loads(legacy_bytes)
                legacy_sections = legacy["sections"]
                queries = _RecentDayQueries(conn, deadline)
                sessions, chain_complete, own, span = (), True, None, None

                def without_wrong_texts(rollups, legacy_bytes, frontier_count):
                    """The stored sections, or the summaries if a text was found wrong, but none with messages of other days."""
                    if any(day.miss == "other_day" and start <= day.start < end for day in days
                           for start, end in (_rollup_interval(row, calendar) for row in rollups)):
                        rollups = []
                        legacy_bytes, frontier_count = _legacy_response(
                            engine, window, requested_limit, limit, [], "rollups_unavailable", family)
                    legacy = json.loads(legacy_bytes)
                    # Its own messages stand in for such a summary.
                    strays = frozenset().union(*(day.sources.strays for day in days))
                    kept = [part for part in legacy["sections"] if part.get("node_id") not in strays]
                    if len(kept) < len(legacy["sections"]):
                        legacy.update(sections=kept, returned_sections=len(kept), truncated=True)
                        legacy_bytes = _encode_recent(legacy)
                    return rollups, legacy, legacy_bytes, frontier_count

                if event_time_dates:
                    sessions, chain_complete = _snapshot_raw_sessions(conn, family, engine)
                    own = own_times(conn, calendar, str(conversation_id or ""), sessions)
                    first_day, last_day = (calendar.bounds("day", calendar.day(at)) for at in (
                        window.start, window.end - timedelta(microseconds=1)))
                    span = first_day[0].timestamp(), last_day[1].timestamp()
                write_probes_complete = False
                try:
                    queries.check_deadline()
                    timeout = _temporary_sqlite_busy_timeout(
                        [conn], int(max(0, deadline - monotonic()) * 1000),
                    ) if owns_transaction else nullcontext()
                    with timeout, day_coverage_budget():
                        spans = summary_spans(queries, family, window.start.timestamp(), window.end.timestamp())
                        for offset in range(visits):
                            queries.check_deadline()
                            start, end = calendar.bounds("day", newest - offset * _DAY)
                            if start == end:
                                # A date the zone skipped is empty without a query.
                                day = _DayRead(start, end, DaySources((), frozenset()),
                                               DayCoverage(frozenset(), (), "exact"))
                            else:
                                day = _probe_recent_day(
                                    queries, family, max(window.start, start), min(now, end),
                                    end <= now, enabled, family_known, own, calendar, engine._config, span, window.subday,
                                    require_summary_leads, spans,
                                )
                            if mismatch:
                                day.miss = "time_zone"
                            days.append(day)
                        write_probes_complete = True
                        if event_time_dates:
                            _guard_recent_days(queries, days, family, sessions, chain_complete, conversation_id, own)
                        rollups, legacy, legacy_bytes, frontier_count = without_wrong_texts(rollups, legacy_bytes, frontier_count)
                        legacy_sections = legacy["sections"]
                        cut = legacy["truncated"]  # A text that only gives room to what stands beside it still counts.
                        if event_time_dates:
                            legacy_bytes = _name_beside(
                                queries, legacy, legacy_bytes, days, event_time_dates, own, calendar,
                                conversation_id, legacy_followed)
                        queries.check_deadline()
                        floor = len(legacy_bytes) <= _tools._LCM_RECENT_MAX_RESPONSE_CHARS and _use_legacy_floor(
                            queries, legacy, cut, frontier_count, rollups, days, now, scope, enabled, count > visits, calendar,
                        )
                        if not floor:
                            sections = _coarsen_recent(
                                queries, window, now, days, legacy_sections, scope,
                                enabled, requested_limit, limit, newest, count, deadline,
                            )
                            _recent_load_rest(queries, sections[:limit], event_time_dates)
                            if not require_summary_leads:
                                _recent_read_messages(queries, sections[:limit], event_time_dates, own, conversation_id)
                except _RecentQueryDeadline:
                    if not days and rollups:
                        return _lead_legacy(legacy_bytes, _recent_incomplete(
                            window, days, newest, count, "deadline", rollups=True))
                    if event_time_dates and not write_probes_complete:
                        _mark_guard_uncertain(
                            day for day in days if day.has_content or day.raw.proof == "exact"
                        )
                    rollups, legacy, legacy_bytes, _ = without_wrong_texts(rollups, legacy_bytes, frontier_count)
                    legacy_sections = legacy["sections"]
                    failure = "deadline"
            finally:
                if owns_transaction and conn.in_transaction:
                    conn.rollback()
        finally:
            lock.release()

        if floor:
            payload = legacy_bytes
        else:
            result = _composed_response(window, now, days, newest, count, requested_limit, limit, failure)
            if mismatch:
                result["fallback_reason"] = "time_zone"
            if sections is None:
                sections = _compose_sections(days, window, scope)
            # Carried rollups may leave less room than the daily labels suggest.
            # Try smaller hint shares before falling back to the fit without hints.
            for hint_divisor in (1, 4, 16, 0):
                followed = legacy_followed.copy()
                payload = _fit_recent(result.copy(), sections, now, limit, legacy_sections, scope,
                                      legacy_bytes, calendar, followed, hint_divisor=hint_divisor)
                if payload != legacy_bytes or not any(section.load_rest for section in sections):
                    break
            if payload == legacy_bytes and "incomplete" in result:
                payload = _lead_legacy(legacy_bytes, result["incomplete"])
    except Exception as exc:
        logger.debug("LCM recent snapshot or composition failed", exc_info=True)
        if legacy_bytes is not None:
            return legacy_bytes
        code = (getattr(exc, "sqlite_errorcode", 0) or 0) & 255
        failure = "contention" if code in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED} else "read_error"
        return _unread_recent(window, now, newest, count, requested_limit, limit, failure)

    if followed:
        result, room = json.loads(payload), _tools._LCM_RECENT_MAX_RESPONSE_CHARS - len(payload)
        additions = []
        for field in result["sections"]:
            lines = field.get("messages", [])
            additions.extend((when, lines, index, more) for index, (when, more) in followed.get(tuple(lines), ()))
        for _, lines, index, more in sorted(additions, key=lambda item: item[0], reverse=True):
            if (cost := _json_text_cost(more)) <= room:
                lines[index] += more
                room -= cost
        payload = _encode_recent(result)
    _request_recent_seeds(engine, scope, days, calendar)
    return payload


@dataclass
class _RecentSection:
    start: datetime
    end: datetime
    fields: dict[str, Any]
    parts: list[str]
    nodes: list[tuple[str, int]]
    uncovered: tuple[tuple[int, float], ...] = ()
    load_rest: dict[str, Any] | None = None
    said: list[_Said] | None = None
    followed: dict[str, tuple[tuple[float, int], float, str, str]] | None = None  # By answer handle: order, time, the quote's two ends.
    unread: int = 0  # Messages beyond the most whose words are read.
    rows: dict[int, tuple[str, float]] | None = None  # The session and time of each uncovered message, once read.
    beside: bool = False  # Its text lacks messages that a summary holds or that were stored later.


def _range(start, end, reason=None):
    value = {"start": start.isoformat(), "end": end.isoformat(), "days": (end - start).days + 1}
    if reason:
        value["reason"] = reason
    return value


def _recent_incomplete(window, days, newest, count, failure, *, rollups=False):
    """Name the dates read to the end and the ones the time limit cut off."""
    reached = next((offset for offset, day in enumerate(days) if day.cut), len(days))
    if reached == len(days) and not (failure and len(days) < min(count, MAX_DAY_PROBES)):
        return None
    # A sampled or uncertain day was reached, but not read to the end.
    read = [offset for offset, day in enumerate(days[:reached]) if day.raw.proof == "exact"]

    def messages(first, last, some=""):
        return f"the read of the messages {some}" + (f"of {last}" if first == last else f"from {first} to {last}")

    done = ["the read of the stored day, week and month summaries"] if rollups else []
    if read:
        some = f"of {len(read)} of the days " if len(read) <= read[-1] - read[0] else ""
        done.append(messages(newest - read[-1] * _DAY, newest - read[0] * _DAY, some))
    return incomplete_sentence(done, [messages(window.calendar.day(window.start), newest - reached * _DAY)])


def _lead_legacy(payload, sentence):
    """Put the sentence before a stored-section answer and shorten its text to fit."""
    return _shorten_legacy(lead_with_incomplete(json.loads(payload), sentence))


def _shorten_legacy(result, room=0):
    for section in reversed(result["sections"]):
        excess = len(_encode_recent(result)) + room - result["char_limit"]
        if excess <= 0:
            break
        section.update(content=section["content"][:-excess], content_truncated=True)
        result["truncated"] = True
    return _encode_recent(result)


def _composed_response(window, now, days, newest, count, requested_limit, limit, failure):
    empty_ranges, unknown_ranges = [], []
    reasons = []
    unvisited = 0 if failure == "contention" else count - min(count, MAX_DAY_PROBES)
    unanswered = count - len(days) - unvisited
    if unanswered:
        reason = failure or "deadline"
        reasons.append(reason)
        unknown_ranges.append(_range(newest - (count - unvisited - 1) * _DAY,
                                     newest - len(days) * _DAY, reason))
    if unvisited:
        reasons.append("work_bound")
        unknown_ranges.append(_range(window.calendar.day(window.start), newest - (count - unvisited) * _DAY,
                                     "unvisited"))
    # Days are probed newest first, one date each. A date the zone skipped has
    # no instant of its own, so count dates instead of reading them from instants.
    for offset, day in reversed(list(enumerate(days))):
        when = newest - offset * _DAY
        proof = day.raw.proof
        has_content = day.has_content
        # An empty day whose guard did not run needs a day-level unknown range.
        # If the deadline already explains the gap, keep the top-level reason.
        empty_guard_cut = not has_content and day.replay_uncertain and "deadline" in reasons
        if proof != "exact" and proof not in reasons and not empty_guard_cut:
            reasons.append(proof)
        if not has_content and proof == "exact":
            if when != window.calendar.day(now) and (day.start, day.end) != window.calendar.bounds("day", when):
                continue
            if empty_ranges and empty_ranges[-1]["end"] == (when - _DAY).isoformat():
                empty_ranges[-1]["end"] = when.isoformat()
                empty_ranges[-1]["days"] += 1
            else:
                empty_ranges.append(_range(when, when))
        elif not has_content or day.replay_uncertain:
            if (unknown_ranges and unknown_ranges[-1]["reason"] == proof
                    and unknown_ranges[-1]["end"] == (when - _DAY).isoformat()):
                unknown_ranges[-1]["end"] = when.isoformat()
                unknown_ranges[-1]["days"] += 1
            else:
                unknown_ranges.append(_range(when, when, proof))
    result = lead_with_incomplete({
        "period": window.period, "scope": "conversation",
        "window": {"start": _recent_iso(window.start), "end": _recent_iso(window.end)},
        "limit": limit, "char_limit": _tools._LCM_RECENT_MAX_RESPONSE_CHARS,
        "coverage": "incomplete" if reasons else "complete", "incomplete_reasons": reasons,
        "empty_ranges": empty_ranges, "unknown_ranges": unknown_ranges,
    }, _recent_incomplete(window, days, newest, count, failure))
    if window.calendar.enabled:
        result["time_zone"] = window.calendar.name
    if window.calendar.unknown:
        result["time_zone_note"] = window.calendar.unknown
    if requested_limit != limit:
        result["limit_clamped_from"] = requested_limit
    return result


def _format_uncovered(raw):
    uncovered = raw.uncovered
    block = {"store_ids": [store_id for store_id, _ in uncovered[:_RAW_HANDLES]],
             "newest_timestamp": uncovered[0][1]}
    if raw.proof == "exact":
        block.update(count=len(uncovered), oldest_timestamp=uncovered[-1][1])
    elif raw.proof == "sampled":
        block["count_at_least"] = len(uncovered)
    return block


def _load_rest_rows(conn, ids, event_time_dates):
    has_observed_at = event_time_dates and any(
        column[1] == "observed_at" for column in conn.execute("PRAGMA table_info(messages)")
    )
    event_time = _message_event_time_sql(enabled=event_time_dates, has_observed_at=has_observed_at)
    return {store_id: (session, stamp) for store_id, session, stamp in conn.execute(
        f"SELECT messages.store_id, messages.session_id, {event_time} FROM json_each(?) source "
        "CROSS JOIN messages ON messages.store_id = source.value", (json.dumps(list(ids)),),
    )}


def _rest_hints(section, rows):
    # Uncovered pairs are already ordered by stored write time, newest first.
    sessions = {}
    for store_id, _ in section.uncovered:
        session, stamp = rows[store_id]
        sessions.setdefault(session, []).append(stamp)
    partial = section.fields.get("coverage_proof") in {"sampled", "uncertain"}
    entries = []
    for session, stamps in list(sessions.items())[:4]:
        start, end = min(stamps), max(stamps)
        if partial:
            start = min(start, section.start.timestamp())
            end = max(end, section.end.timestamp())
        entry = {"tool": "lcm_load_session", "session_id": session,
                 "time_from": floor(start), "time_to": ceil(end)}
        if partial:
            entry["partial"] = True
        entries.append(entry)
    hints = {"reason": "more_messages", "load_rest": entries}
    if len(sessions) > 4:
        hints["load_rest_more_sessions"] = len(sessions) - 4
    return hints


def _recent_load_rest(conn, sections, event_time_dates):
    targets = [section for section in sections if len(section.uncovered) > _RAW_HANDLES]
    if not targets:
        return
    try:
        conn.check_deadline()
        ids = {store_id for section in targets for store_id, _ in section.uncovered}
        rows = _load_rest_rows(conn, ids, event_time_dates)
        conn.check_deadline()
        if len(rows) != len(ids):
            return
        for section in targets:
            section.rows = {store_id: rows[store_id] for store_id, _ in section.uncovered}
        hints = [_rest_hints(section, rows) for section in targets]
        conn.check_deadline()
    except (_RecentQueryDeadline, sqlite3.Error):
        return
    for section, hint in zip(targets, hints):
        section.load_rest = hint


_PAUSE_SECONDS = 1800  # A longer silence starts a new stretch of the day.
_STRETCH_MESSAGES = 12  # So does this many messages without one; more on a day with very many.
_MOST_WORDS = 2000  # A busy month can have many thousands beside its text; the late ones come first.
_MESSAGE_CUTS = (60, 200, 600, 2000, 5000, 10_000, 15_000, 20_000)
_SHORT_ANSWER = 40  # Characters: "yes, the red one on the left please" has 35.
_FOLLOWED_CHARS = 160
_FOLLOWED_SECONDS = 3600


@dataclass
class _Said:
    """One message with its words, or a run of tool calls (role "tool")."""

    first: int
    last: int
    role: str
    at: float
    text: str = ""
    chars: int = 0
    tools: dict[str, int] | None = None
    outputs: int = 0

    def line(self, cut, zone):
        when = f"{datetime.fromtimestamp(self.at, zone):%H:%M}"
        if self.role != "tool":
            more = f" [... {self.chars - cut:,} more characters]" if self.chars > cut else ""
            return f"#{self.first} {when} {self.role}: {self.text[:cut]}{more}"
        ids = f"#{self.first}" + (f" to #{self.last}" if self.last != self.first else "")
        used = ", ".join(name + (f" {count} times" if count > 1 else "") for name, count in self.tools.items())
        outputs = f"{self.outputs} tool output{'s' * (self.outputs != 1)}" if self.outputs else ""
        return f"{ids} {when} tools: {'; '.join(filter(None, (used, outputs)))}"


def _recent_read_messages(conn, sections, event_time_dates, own, conversation_id):
    """Read the words of the newest section that has uncovered messages, and of those whose text lacks some of its time."""
    sections = [section for section in sections if section.uncovered]
    sections = sections[:1] + [section for section in sections[1:] if section.beside]
    behind = [_read_section_messages(conn, section, event_time_dates, own) for section in sections]
    for section, heads in zip(sections, behind):  # The words of all of them come first; this is only an addition.
        if heads is not None:
            _read_what_they_followed(conn, section, heads, own, conversation_id or "")


def _read_section_messages(conn, section, event_time_dates, own):
    """Without the words the handles stay. Returns the words behind a summary's head, by message."""
    try:
        conn.check_deadline()
        stamps = section.rows or _load_rest_rows(conn, [store_id for store_id, _ in section.uncovered], event_time_dates)
        if len(stamps) > _MOST_WORDS:
            chosen = sorted(section.uncovered, key=lambda pair: pair[1] - stamps[pair[0]][1] > 300, reverse=True)
            section.unread = len(stamps) - _MOST_WORDS
            stamps = {store_id: stamps[store_id] for store_id, _ in chosen[:_MOST_WORDS]}
        rows = conn.execute(
            # Cut in Python: SQLite's length and substr stop at a NUL character.
            "SELECT store_id, role, CASE WHEN role = 'tool' THEN '' ELSE content END, "
            "CASE WHEN json_valid(tool_calls) THEN (SELECT json_group_array(CASE WHEN call.type = 'object' THEN "
            "COALESCE(json_extract(call.value, '$.function.name'), json_extract(call.value, '$.name')) END) "
            # A time carried over from an earlier message is not this one's.
            f"FROM json_each(tool_calls) call) END, CASE WHEN {own.carried if own else 0} THEN timestamp END FROM json_each(?) source "
            "CROSS JOIN messages ON messages.store_id = source.value",
            (json.dumps(list(stamps)),),
        ).fetchall()
        stamps.update((row[0], (stamps[row[0]][0], row[4])) for row in rows if row[4] is not None)
        rows = [row[:4] for row in rows]
        conn.check_deadline()
        # The proof of a copy searches the whole chain for its original. Here the head alone is
        # verified and taken off; the words behind it are left out if they stand in the answer already.
        behind = {store_id: words for store_id, role, text, calls in rows if not calls and (words := text_behind_head(
            conn, dict(store_id=store_id, session_id=stamps[store_id][0], role=role, content=text))) is not None}
        conn.check_deadline()
    except (_RecentQueryDeadline, sqlite3.Error):
        return None
    said = []
    seen = {(stamps[store_id][1], text) for store_id, role, text, _ in rows if role == "user" and store_id not in behind}
    for store_id, role, text, calls in sorted(rows, key=lambda row: (stamps[row[0]][1], row[0])):
        at, names = stamps[store_id][1], json.loads(calls or "[]")
        text = str(behind.get(store_id, text) or "")
        if store_id in behind:
            if (at, text) in seen:
                continue
            seen.add((at, text))
        if text.strip():
            said.append(_Said(store_id, store_id, role, at, text, len(text)))
        if role == "tool" or names:
            if not said or said[-1].role != "tool":
                said.append(_Said(store_id, store_id, "tool", at, tools={}))
            run = said[-1]
            run.last = store_id
            run.outputs += role == "tool"
            for name in (str(name or "a tool") for name in names):
                run.tools[name] = run.tools.get(name, 0) + 1
    section.said = said
    return behind


def _read_what_they_followed(conn, section, behind, own, conversation_id):
    """Find the message that each short answer of the person followed: alone, "5:55" says nothing."""
    section.followed, said = {}, section.said
    short = {item.first: item for item in said if item.role == "user" and len(item.text.strip()) <= _SHORT_ANSWER}
    # It is shown only if all messages stand whole.
    if not short or section.unread or sum(item.chars for item in said) > _tools._LCM_RECENT_MAX_RESPONSE_CHARS:
        return
    from .engine import LCMEngine
    shown_time = (f"CASE WHEN {own.carried} THEN timestamp ELSE {_message_event_time_sql(enabled=True)} END"
                  if own else "timestamp")
    try:
        rows = conn.execute(
            "WITH pair AS (SELECT store_id AS answer, (SELECT MAX(earlier.store_id) FROM messages earlier INDEXED BY idx_msg_session "
            "WHERE earlier.session_id = messages.session_id AND earlier.store_id < messages.store_id) AS before "
            "FROM json_each(?) source CROSS JOIN messages ON messages.store_id = source.value WHERE COALESCE(conversation_id, '') = ?) "
            f"SELECT answer, store_id, role, {shown_time}, "
            "CASE WHEN store_id = before AND role IN ('user', 'assistant') AND COALESCE(conversation_id, '') = ? "
            # SQLite counts only up to the first NUL in text. Use a byte bound for those rows.
            "AND length(content) <= 20000 AND (instr(content, char(0)) = 0 OR length(CAST(content AS BLOB)) <= 20000) THEN content END "
            "FROM pair CROSS JOIN messages ON store_id IN (answer, before) ORDER BY answer, store_id DESC",
            (json.dumps(list(short)), conversation_id, conversation_id),
        ).fetchall()
        conn.check_deadline()
    except (_RecentQueryDeadline, sqlite3.Error):
        return
    right_before = {later.first: item.first for item, later in zip(said, said[1:])}
    found, times = {}, {}
    for answer, store_id, role, moment, text in rows:
        if store_id == answer:
            answered = moment
            continue
        text = str(behind.get(store_id, text) or "") if text is not None else ""
        # A summary can tell of another chat, and the file note of a long message can quote one. The same words are its own copy.
        if (not 0 <= answered - moment <= _FOLLOWED_SECONDS
                or right_before.get(answer) == store_id or text.strip() == short[answer].text.strip()
                or "[Expand for details:" in text or "[Externalized LCM ingest payload:" in text or text.startswith("[Externalized payload:")
                or LCMEngine._is_context_summary_content(text)):
            continue
        if words := " ".join(text.split()):
            words = words if len(words) <= _FOLLOWED_CHARS else "..." + words[3 - _FOLLOWED_CHARS:]
            found[answer] = (short[answer].at, answer), moment, f" (after #{store_id}", f" {role}: {words})"
            times[answer] = moment, answered
    if own and found:
        # Stored right before is not said right before: an old message can be stored again in between, or only some come late.
        try:
            for answer, in conn.execute(
                    "SELECT answer.store_id FROM json_each(?) pair CROSS JOIN messages answer ON answer.store_id = pair.key WHERE EXISTS ("
                    "SELECT 1 FROM messages INDEXED BY idx_msg_session_ts WHERE messages.session_id = answer.session_id "
                    "AND messages.timestamp >= json_extract(pair.value, '$[0]') "
                    "AND messages.timestamp <= max(answer.timestamp, json_extract(pair.value, '$[1]') + ?) "
                    f"AND messages.role IN ('user', 'assistant') AND {_message_event_time_trusted_sql('messages.')} AND NOT {own.carried} "
                    "AND messages.observed_at > json_extract(pair.value, '$[0]') AND messages.observed_at < json_extract(pair.value, '$[1]'))",
                    (json.dumps(times), _FOLLOWED_SECONDS)).fetchall():
                del found[answer]
            conn.check_deadline()
        except (_RecentQueryDeadline, sqlite3.Error):
            return
    section.followed = {f"#{answer}": quote for answer, quote in found.items()}


def _message_steps(said):
    """Order the cuts: a few words of each stretch, the person's words, the answers, tool calls, then more of each."""
    stretches, before = [], None
    most = max(_STRETCH_MESSAGES, sum(item.role != "tool" for item in said) // 60 + 1)
    for index, item in enumerate(said):
        if item.role == "tool":
            continue
        if before is None or item.at - before >= _PAUSE_SECONDS or len(stretches[-1]) >= most:
            stretches.append([])
        stretches[-1].append(index)
        before = item.at
    steps = [((3, 0, index), index, 0) for index, item in enumerate(said) if item.role == "tool"]
    for number, stretch in enumerate(stretches):
        # Take the stretches in an order that stays spread over the day wherever the room ends.
        spread = int(f"{number:016b}"[::-1], 2)
        for rank, index in enumerate(sorted(stretch, key=lambda index: said[index].role != "user")):
            chars, answer = said[index].chars, said[index].role != "user"
            if rank == 0:
                steps.append(((0, 0, spread), index, _MESSAGE_CUTS[0]))
            if rank or chars > _MESSAGE_CUTS[0]:
                steps.append(((1 + answer, rank, spread), index, _MESSAGE_CUTS[1]))
            steps.extend(((2 * rung + answer, chars, index), index, _MESSAGE_CUTS[rung])
                         for rung in range(2, len(_MESSAGE_CUTS)) if chars > _MESSAGE_CUTS[rung - 1])
    return [(index, cut) for _, index, cut in sorted(steps)]


def _message_lines(said, cuts, calendar):
    """Write what the cuts allow, with the date before its first message and a count in each gap."""
    lines, day, gap = [], None, []

    def close():
        if gap:
            messages = sum(item.role != "tool" for item in gap)
            calls = sum(sum(item.tools.values()) for item in gap if item.tools)
            outputs = sum(item.outputs for item in gap)
            counts = [f"{count} {name}{'s' * (count != 1)}" for count, name in
                      ((messages, "message"), (calls, "tool call"), (outputs, "tool output")) if count]
            lines.append(f"[{', '.join(counts)} left out]")
            gap.clear()

    for index, item in enumerate(said):
        if index not in cuts:
            gap.append(item)
            continue
        close()
        today = calendar.day(item.at)
        if today != day:
            lines.append(f"{today.isoformat()} ({calendar.name})")
            day = today
        lines.append(item.line(cuts[index], calendar.zone))
    close()
    return lines


def _fit_messages(result, field, section, calendar, limit):
    """Give the uncovered messages the room up to ``limit`` characters of answer; tell whether all of them fit."""
    before, said, proof = dict(field), section.said, field.get("coverage_proof")
    unread = {"sampled": ["[earlier messages of this period were not read]"],
              "uncertain": ["[there may be more messages of this period]"]}.get(proof, [])
    unread += [f"[{section.unread} messages left out]"] if section.unread else []
    omitted = field["omitted"] - max(0, len(section.uncovered) - _RAW_HANDLES)
    spoken = [(index, item) for index, item in enumerate(said) if item.role != "tool"]
    steps = _message_steps(said)

    def write(count):
        cuts = dict(steps[:count])
        if sum(min(item.chars, cuts.get(index, 0)) for index, item in spoken) > limit:
            return False
        left_out = section.unread + sum(index not in cuts for index, _ in spoken)
        shortened = sum(item.chars > cuts.get(index, item.chars) for index, item in spoken)
        field.update(before, messages=unread + _message_lines(said, cuts, calendar))
        if not proof:
            field.update(messages_left_out=left_out, omitted=omitted + left_out)
        field["messages_shortened"] = shortened
        if count == len(steps) and not shortened and not proof and not section.unread:
            field["uncovered"] = {key: value for key, value in before["uncovered"].items()
                                  if key not in {"reason", "load_rest", "load_rest_more_sessions"}}
        return len(_encode_recent(result)) <= limit

    if write(len(steps)):
        return not field["messages_shortened"] and not section.unread
    low, high = 0, len(steps) - 1
    while low < high:
        middle = (low + high + 1) // 2
        low, high = (middle, high) if write(middle) else (low, middle - 1)
    if not low or not write(low):
        field.clear()
        field.update(before)
    return False


def _words_room(said, budget):
    """The room that the person's own words get before the texts take theirs."""
    words = [_json_text_cost(item.text[:_MESSAGE_CUTS[1]]) + 40 for _, section in said
             for item in section.said if item.role == "user"]
    return min(sum(words) + 200 * len(said), budget // 4) if words else 0  # 200 for the names and counts around them.


def _dated_quote(found, calendar):
    """The message that a short answer followed. Said the evening before, it would read as said on the answer's day."""
    (at, answer), moment, after, words = found
    day = "" if calendar.day(moment) == calendar.day(at) else f" {datetime.fromtimestamp(moment, calendar.zone):%Y-%m-%d %H:%M}"
    return (at, answer), after + day + words


def _fit_said(result, said, calendar, limit, followed):
    """Fit the messages oldest section first, each into its share of the room; the newest takes what is left."""
    whole = True
    for index, (field, section) in reversed(list(enumerate(said))):
        size = len(_encode_recent(result))
        whole &= _fit_messages(result, field, section, calendar, size + max(0, limit - size) // (index + 1))
    for field, section in said if whole else ():
        if section.followed:
            followed[tuple(field["messages"])] = [
                (index, _dated_quote(section.followed[key], calendar)) for index, line in enumerate(field["messages"])
                if (key := line.split(" ", 1)[0]) in section.followed]
    return whole


def _period_label(kind, start):
    if kind == "week":
        iso = start.isocalendar()
        return f"week:{iso.year:04d}-W{iso.week:02d}"
    if kind == "month":
        return f"month:{start.year:04d}-{start.month:02d}"
    return f"date:{start.isoformat()}"


def _span_timestamp(timestamp):
    try:
        return _recent_iso(datetime.fromtimestamp(timestamp, _UTC))
    except (ValueError, OverflowError, OSError):
        return str(timestamp)


def _summary_parts(days, label):
    nodes = {}
    for day in days:
        nodes.update(((node.session_id, node.node_id), node) for node in day.sources.nodes)
    ordered = sorted(nodes.values(), key=lambda node: (node.latest_at or 0, node.node_id), reverse=True)
    parts = []
    for node in ordered:
        if node.earliest_at is not None and node.latest_at is not None and (
            node.earliest_at < days[-1].start.timestamp() or node.latest_at >= days[0].end.timestamp()
        ):
            start = _span_timestamp(node.earliest_at)
            end = _span_timestamp(node.latest_at)
            parts.append(f"[{start} to {end}]\n{node.content}")
        else:
            parts.append(node.content)
    raw = _uncovered(days)
    fields = {"period": label, "source": "summaries"}
    if raw.proof != "exact":
        fields["coverage_proof"] = raw.proof
    if raw.uncovered:
        fields["uncovered"] = _format_uncovered(raw)
    if len(days) == 1 and days[0].miss:
        fields["rollup_miss"] = days[0].miss
    fields["omitted"] = max(0, len(raw.uncovered) - _RAW_HANDLES)
    return _RecentSection(days[-1].start, days[0].end, fields, parts, [
        (node.session_id, node.node_id) for node in ordered
    ], raw.uncovered, beside=any(day.beside for day in days))


def _rollup_section(day, scope, label):
    fields = _recent_rollup_sections([day.rollup])[0]
    content = fields.pop("content")
    raw = _uncovered([day])
    fields.update(period=label, source="rollup", omitted=max(0, len(raw.uncovered) - _RAW_HANDLES))
    if raw.proof != "exact":
        fields["coverage_proof"] = raw.proof
    if raw.uncovered:
        fields["uncovered"] = _format_uncovered(raw)
    nodes = [(scope, day.lead)] if day.lead is not None else []
    return _RecentSection(day.start, day.end, fields, [content], nodes, raw.uncovered, beside=bool(day.beside))


def _compose_sections(days, window, scope):
    if window.subday:
        sections = [_summary_parts(days, window.period)] if any(
            day.has_content for day in days
        ) else []
    else:
        sections = []
        for day in days:
            if day.has_content:
                label = _period_label("day", window.calendar.day(day.start))
                sections.append(_rollup_section(day, scope, label) if day.rollup else
                                _summary_parts([day], label))
    return sections


def _node_lead(key, scope):
    session, node_id = key
    lead = {"node_id": node_id}
    if session != scope:
        lead["session_id"] = session
    return lead


def _legacy_keys(legacy_sections):
    return dict.fromkeys((leaf["session_id"], leaf["node_id"]) for leaf in legacy_sections
                         if "node_id" in leaf)


def _rollup_identity(section):
    return section["rollup_id"], section["period_kind"], section["period_start"]


def _lead_fields(sections, optional_budget, required, scope):
    picked = set(required)
    if optional_budget:
        ordered = dict.fromkeys(key for section in sections for key in section.nodes)
        picked.update([key for key in ordered if key not in required][:optional_budget])
    result = []
    seen = set()
    for section in sections:
        fields = dict(section.fields, content="", content_truncated=False)
        leads, more = [], {}
        for session, node_id in dict.fromkeys(section.nodes):
            key = session, node_id
            if key in picked and key not in seen:
                leads.append(_node_lead(key, scope))
                seen.add(key)
            else:
                more.setdefault(session, []).append(node_id)
        if leads:
            fields["leads"] = leads
        result.append((fields, more))
    dropped = [_node_lead(key, scope) for key in required if key not in seen]
    return result, dropped


def _section_metadata(result, sections, total, truncated):
    rollups = [{"rollup_id": section["rollup_id"], "status": section["status"]}
               for section in sections if section.get("kind") == "rollup"]
    mode = "leaf_summary_fallback"
    if rollups:
        mode = "rollup" if len(rollups) == len(sections) else "mixed"
    result.update(mode=mode, provenance={"fallback": mode != "rollup", "rollups": rollups},
                  rollups_covered=len(rollups), total_sections=total,
                  returned_sections=len(sections), truncated=truncated, sections=sections)


def _encode_recent(result):
    return json.dumps(result, ensure_ascii=False)


def _coalesce_ranges(result):
    changed = False
    for kind in ("empty_ranges", "unknown_ranges"):
        ranges = result[kind]
        if isinstance(ranges, list) and len(ranges) > 8:
            result[kind] = {
                "count": len(ranges), "first": min(item["start"] for item in ranges),
                "last": max(item["end"] for item in ranges),
            }
            changed = True
    return changed


def _reserve_recent(result, sections, period_labels, optional_budget, required, scope):
    if len(sections) < len(period_labels):
        result["more_days"] = period_labels[len(sections):]
    else:
        result.pop("more_days", None)
    candidates, dropped = _lead_fields(sections, optional_budget, required, scope)
    if dropped:
        result["leads"] = dropped
    else:
        result.pop("leads", None)
    fields = [dict(fields, omitted=fields["omitted"] + len(section.parts))
              for (fields, _), section in zip(candidates, sections)]
    _section_metadata(result, fields, len(period_labels), False)
    return candidates, result["char_limit"] - len(_encode_recent(result))


def _coarsen_recent(conn, window, now, days, legacy_sections, scope, enabled,
                    requested_limit, limit, newest, count, deadline):
    calendar = window.calendar
    daily = _compose_sections(days, window, scope)
    sections = daily
    result = _composed_response(window, now, days, newest, count, requested_limit, limit, None)
    _coalesce_ranges(result)
    required = _legacy_keys(legacy_sections)

    def labels_fit():
        return _reserve_recent(
            result, sections[:limit], [section.fields["period"] for section in sections],
            0, required, scope,
        )[1] >= 0

    if not enabled or labels_fit():
        return sections
    for kind in ("week", "month"):
        intervals = dict.fromkeys(calendar.bounds(kind, calendar.day(section.start)) for section in sections)
        for start, end in intervals:
            if monotonic() >= deadline:
                return sections
            if start < window.start or end > min(now, window.end):
                continue
            included = [day for day in days if start <= day.start < end]
            if len(included) != _day_count(calendar, start, end) or not _rollup_has_full_coverage(included, scope):
                continue
            overlap = [section for section in sections if section.start < end and section.end > start]
            if len(overlap) <= 1:
                continue
            rollup, miss, lead = _rollup_for_interval(conn, scope, kind, start, end, included, calendar)
            if rollup is None:
                continue
            label = _period_label(kind, calendar.day(start))
            aggregate = _DayRead(start, end, DaySources((), frozenset()), DayCoverage(frozenset(), (), "exact"),
                                 rollup, miss, lead, beside=_uncovered(included, stored=True).uncovered)
            replacement = _rollup_section(aggregate, scope, label)
            replacement.nodes.extend(key for section in daily if start <= section.start < end
                                     for key in section.nodes)
            remaining = [section for section in sections if section not in overlap]
            # A week can straddle the month. Restore its days outside the month
            # before using the month rollup, so it cannot hide adjacent content.
            remaining.extend(section for section in daily if (section.end <= start or section.start >= end)
                             and any(item.start <= section.start < item.end for item in overlap))
            if len(remaining) + 1 < len(sections):
                sections = sorted([*remaining, replacement], key=lambda section: section.start, reverse=True)
            if labels_fit():
                return sections
    return sections


def _water_fill(needs, budget, today):
    allocations = [0] * len(needs)
    if today is not None:
        allocations[today] = min(needs[today], budget // 4)
        budget -= allocations[today]
    active = [index for index, need in enumerate(needs) if need > allocations[index]]
    while active and budget:
        share, extra = divmod(budget, len(active))
        grants = [min(needs[index] - allocations[index], share + (rank < extra))
                  for rank, index in enumerate(active)]
        for index, grant in zip(active, grants):
            allocations[index] += grant
        budget -= sum(grants)
        active = [index for index in active if allocations[index] < needs[index]]
    return allocations


def _json_text_cost(value):
    return len(json.dumps(value, ensure_ascii=False)) - 2


def _fit_content(fields, parts, budget):
    shown = []
    for part in parts:
        separator = 4 if shown else 0  # JSON-escaped double newline.
        if separator > budget:
            break
        budget -= separator
        cost = _json_text_cost(part) if len(part) <= budget else budget + 1
        if cost <= budget:
            budget -= cost
            shown.append(part)
        else:
            low, high = 0, min(len(part), budget)
            while low < high:
                half = (low + high + 1) // 2
                if _json_text_cost(part[:half]) <= budget:
                    low = half
                else:
                    high = half - 1
            if low:
                shown.append(part[:low])
            fields["content_truncated"] = True
            break
    fields["content"] = "\n\n".join(shown)
    fields["omitted"] += len(parts) - len(shown)
    fields["content_truncated"] |= len(shown) < len(parts)


def _fit_recent(result, sections, now, limit, legacy_sections, scope, legacy_bytes, calendar, followed,
                *, hint_divisor=1):
    cap = result["char_limit"]
    labels = [section.fields["period"] for section in sections]
    sections = sections[:limit]
    required = _legacy_keys(legacy_sections)
    optional_budget = limit - len(required)

    def reserve(count):
        return _reserve_recent(result, sections[:count], labels, optional_budget, required, scope)

    candidates, budget = reserve(len(sections))
    if budget < 0 and optional_budget:
        optional_budget = 0
        candidates, budget = reserve(len(sections))
    coalesced = _coalesce_ranges(result)
    if coalesced:
        candidates, budget = reserve(len(sections))
    if budget < 0:
        # With only mandatory leads left, dropping a section turns its label
        # into a string and moves any mandatory leads to the top level.
        low, high = 0, len(sections)
        while low < high:
            midpoint = (low + high + 1) // 2
            if reserve(midpoint)[1] >= 0:
                low = midpoint
            else:
                high = midpoint - 1
        sections = sections[:low]
        candidates, budget = reserve(low)
    if budget < 0:
        return legacy_bytes

    needs = []
    for section in sections:
        need = 0
        for index, part in enumerate(section.parts):
            need += _json_text_cost(part[:cap]) + (4 if index else 0)
            if need >= cap:
                break
        needs.append(need)

    # Reserve legacy rollups that have no matching daily section before sharing space.
    if hint_divisor and any(section.load_rest for section in sections):
        matched = {_rollup_identity(field) for field, _ in candidates if field.get("kind") == "rollup"}
        carried = [legacy for legacy in legacy_sections
                   if legacy["kind"] == "rollup" and _rollup_identity(legacy) not in matched]
        if carried:
            reserved = result.copy()
            _section_metadata(reserved, result["sections"] + carried, len(labels) + len(carried), False)
            budget = cap - len(_encode_recent(reserved))
            if budget < 0:
                return legacy_bytes

    # Give hints a quarter of the free space, or the space left by all requested text.
    hint_budget = max(budget // 4, budget - sum(needs)) // hint_divisor if hint_divisor else 0
    for (field, _), section in zip(candidates, sections):
        if section.load_rest:
            for hints in (section.load_rest, {"reason": "more_messages"}):
                size = len(_encode_recent(hints))
                if size <= hint_budget:
                    field["uncovered"] = dict(field["uncovered"], **hints)
                    hint_budget -= size
                    budget -= size
                    break

    # Extra IDs remain plain lists. Include them whenever the response can fit them.
    omitted_handles = False
    for field, more in candidates:
        if more:
            size = len(_encode_recent({"more_node_ids": more}))
            if size <= budget:
                field["more_node_ids"] = more
                budget -= size
            else:
                omitted_handles = True
    today = next((i for i, sec in enumerate(sections)
                  if calendar.day(sec.start) == calendar.day(sec.end) == calendar.day(now)), None)
    fields = [fields for fields, _ in candidates]
    said = [(field, sec) for field, sec in zip(fields, sections) if sec.said]
    for field, sec, allocation in zip(fields, sections, _water_fill(needs, budget - _words_room(said, budget), today)):
        _fit_content(field, sec.parts, allocation)

    # Keep main's section mappings intact alongside the fitted day evidence.
    served = {_rollup_identity(field) for field in fields
              if field.get("kind") == "rollup" and field["content"]}
    carried = [legacy for legacy in legacy_sections
               if legacy["kind"] == "rollup" and _rollup_identity(legacy) not in served]
    if len(fields) + len(carried) > limit:
        return legacy_bytes
    if carried:
        dated = [(calendar.day(section.start).isoformat(), field) for section, field in zip(sections, fields)]
        dated.extend((section["period_start"], section) for section in carried)
        fields = [field for _, field in sorted(dated, key=lambda item: item[0], reverse=True)]

    total = len(labels) + len(carried)
    _section_metadata(result, fields, total, False)
    whole = _fit_said(result, said, calendar, cap, followed)
    truncated = (
        len(fields) != total or omitted_handles or coalesced or result["coverage"] == "incomplete"
        or any(field["content_truncated"] or field.get("omitted") for field in fields) or not whole
    )
    _section_metadata(result, fields, total, truncated)
    payload = _encode_recent(result)
    return payload if len(payload) <= cap else legacy_bytes
