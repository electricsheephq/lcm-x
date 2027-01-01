"""Recent temporal retrieval behind the public tools facade."""

from __future__ import annotations

import inspect
import json
import logging
import os
import re
import sqlite3
import sys
from contextlib import closing, nullcontext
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
from .db_bootstrap import SESSION_BEGAN_SINCE_KEY, rotation_predecessor_metadata_key, session_began_key, session_route_names_key
from .head_copy import known_head_copy_parts, text_behind_head, words_start
from .lifecycle_state import LifecycleStateStore, reowned_session_rows_key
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
    stored_day_move,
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
_MAX_MONTH_SEEDS = 31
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


def _snapshot_family(store, engine, scope, said_here=None):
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
                and (said_here is None or said_here(str(session)))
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
                      calendar=UTC_CALENDAR, config=None, span=None, wide=False, spans=None):
    lo, hi = start.timestamp(), end.timestamp()
    sources = day_sources(conn, family, lo, hi, cap=_tools._LCM_RECENT_FRONTIER_WORK_LIMIT,
                          own=own, span=span, wide=wide, spans=spans)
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
    _recent_read_messages(conn, rests, event_time_dates, own, conversation_id, calendar)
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


def _moved_day_seeds(conn, scope, window, limit, *, include_queued=False):
    # Finished chats can have automatic work queued without a running turn to pick it up.
    # Parked days can be requested even if the answer could only sample their evidence.
    rows = _optional_select(conn, """
        SELECT period_kind, period_start FROM lcm_rollups
        WHERE scope=? AND period_kind='day' AND period_start BETWEEN ? AND ?
        AND (source_fingerprint='waits:' OR (? AND status IN ('stale', 'failed')))
        ORDER BY period_start DESC LIMIT ?
    """, (scope, window.calendar.day(window.start).isoformat(),
          window.calendar.day(window.end - timedelta(microseconds=1)).isoformat(), include_queued, limit))
    return tuple((kind, start) for kind, start in rows or ())


def _request_recent_seeds(engine, scope, days, calendar=UTC_CALENDAR, waiting=(), *, limit=_MAX_SEEDS, mismatch=False):
    seed = tuple(
        ("day", calendar.day(day.start).isoformat()) for day in days
        if (mismatch or day.miss in {"absent", "stale", "failed", "time_zone", "other_day"})
        and not day.sources.uncertain
        and (day.miss == "other_day" or any(node.session_id == scope for node in day.sources.nodes) or day.sources.mixed)
    )
    seed = tuple(dict.fromkeys((*waiting, *seed)))[:limit]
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

    def rows(self, sql, params=()):
        """The rows one by one, so that a long answer stops at the deadline too."""
        for row in self.execute(sql, params):
            self.check_deadline()
            yield row


def _unread_recent(window, now, newest, count, requested_limit, limit, failure):
    result = _composed_response(window, now, [], newest, count, requested_limit, limit, failure)
    _section_metadata(result, [], 0, bool(result["unknown_ranges"]))
    return _encode_recent(result)


def _read_recent_snapshot(engine, window, now, requested_limit, limit, deadline):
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
    others = None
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
                said_here = _said_here(_RecentDayQueries(conn, deadline), engine)
                adds, refused = getattr(engine._config, "recent_other_chats", True), set()
                source_times = own_times(conn, calendar, None, ()) if event_time_dates or said_here else None
                timed = event_time_dates and source_times is not None

                @lru_cache(None)
                def proven(session):
                    here = session == scope or said_here(session, True) and _texts_from_here(
                        _RecentDayQueries(conn, deadline), engine, said_here, session, window, now, source_times, timed, conversation_id)
                    refused.update(() if here else (session,))
                    return here
                from_here = said_here and proven
                family, rollup_family_error = _snapshot_family(store, engine, scope, from_here) if enabled else ([scope], None)
                move = stored_day_move(conn) if enabled and not calendar.unknown else None
                moved = move is not None
                # Read the zone note in the rollups' snapshot. Rollups of another
                # zone are missing for every path below, the legacy one included.
                mismatch = enabled and (calendar.unknown or (stored_rollup_zone(conn) or "UTC") != calendar.name
                                        or calendar.noted and move == "")  # The texts of the older form go with the first pass.
                if mismatch:
                    rollups, reason = [], "time_zone"
                    enabled = False
                else:
                    rollups, reason = _snapshot_legacy_rollups(store, window, scope, family, enabled)
                seed_limit = _MAX_MONTH_SEEDS if moved and window.rollup_kind == "month" else _MAX_SEEDS
                waiting = _moved_day_seeds(conn, scope, window, seed_limit) if moved and not mismatch else ()
                finished = {} if moved else None
                finished_seeds = {}
                leaf_family_error = None
                if not rollups:
                    # Main resolves the family again on the leaf path, including
                    # when the earlier rollup lookup failed transiently.
                    family, leaf_family_error = _snapshot_family(store, engine, scope, from_here)
                # Main's bounded read keeps its own SQLite waits and frontier
                # semantics even when acquiring the lock spent the deadline.
                legacy_bytes, frontier_count = _legacy_response(
                    engine, window, requested_limit, limit, rollups, reason, family,
                )
                family_errors = [err for err in (rollup_family_error, leaf_family_error) if err is not None]
                if rollups is None or any(not _missing_recent_schema(err) for err in family_errors):
                    return _unproven_legacy(legacy_bytes)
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
                    if timed:
                        own = own_times(conn, calendar, str(conversation_id or ""), sessions, carried=source_times.carried)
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
                        spans = summary_spans(queries, family, window.start.timestamp(), window.end.timestamp(),
                                              cap=_tools._LCM_RECENT_FRONTIER_WORK_LIMIT * visits)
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
                                    spans,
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
                            _recent_read_messages(queries, sections[:limit], event_time_dates, own,
                                                  conversation_id, calendar)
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
                if moved and mismatch:
                    waiting = tuple(("day", (newest - n * _DAY).isoformat()) for n in range(min(count, seed_limit)))
                others = _read_other_chats(queries, engine, said_here, window, now, family, enabled, timed,
                                           source_times, sections and sections[:limit], refused, adds, finished)
                if finished is not None:
                    for session in family:
                        if session != scope:
                            finished.setdefault(session, days)
                    for session, reads in finished.items():
                        if not _optional_select(conn, "SELECT 1 FROM lcm_rollups WHERE scope=? AND period_kind='day' "
                                                "AND summary <> '' LIMIT 1", (session,)):
                            continue
                        queued = waiting if mismatch else ()
                        if not mismatch:
                            try:
                                queued = _moved_day_seeds(conn, session, window, seed_limit, include_queued=True)
                            except sqlite3.Error:
                                logger.debug("LCM recent could not read queued days", exc_info=True)
                        finished_seeds[session] = reads if mismatch else (), queued
            finally:
                if owns_transaction and conn.in_transaction:
                    conn.rollback()
        finally:
            lock.release()

        if floor:
            payload = legacy_bytes
        else:
            result = _composed_response(window, now, days, newest, count, requested_limit, limit, failure,
                                        other_days=others.days | others.hidden if others else (), others_cut=bool(others and others.cut))
            if mismatch:
                result["fallback_reason"] = "time_zone"
            if sections is None:
                sections = _compose_sections(days, window, scope)
            # Carried rollups may leave less room than the daily labels suggest.
            # Try smaller hint shares before falling back to the fit without hints.
            others_need = _others_need(others)
            for hint_divisor in (1, 4, 16, 0):
                followed = legacy_followed.copy()
                payload = _fit_recent(result.copy(), sections, now, limit, legacy_sections, scope,
                                      legacy_bytes, calendar, followed, hint_divisor=hint_divisor, others_need=others_need)
                if payload != legacy_bytes or not any(section.load_rest for section in sections):
                    break
            if payload == legacy_bytes and "incomplete" in result:
                payload = _lead_legacy(legacy_bytes, result["incomplete"])
        payload = _add_other_chats(payload, others)
    except Exception as exc:
        logger.debug("LCM recent snapshot or composition failed", exc_info=True)
        if legacy_bytes is not None:
            return _unproven_legacy(legacy_bytes)
        code = (getattr(exc, "sqlite_errorcode", 0) or 0) & 255
        failure = "contention" if code in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED} else "read_error"
        return _unread_recent(window, now, newest, count, requested_limit, limit, failure)

    if followed:
        result = json.loads(payload)
        room = result["char_limit"] - len(payload)
        additions = []
        for field in result["sections"]:
            lines = field.get("messages", [])
            additions.extend((when, lines, index, more) for index, (when, more) in followed.get(tuple(lines), ()))
        for _, lines, index, more in sorted(additions, key=lambda item: item[0], reverse=True):
            if (cost := _json_text_cost(more)) <= room:
                lines[index] += more
                room -= cost
        payload = _encode_recent(result)
    _request_recent_seeds(engine, scope, days, calendar, waiting, limit=seed_limit)
    for session, (reads, seeds) in finished_seeds.items():
        _request_recent_seeds(engine, session, reads, calendar, seeds, limit=seed_limit, mismatch=mismatch)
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


def _unproven_legacy(payload):
    """The stored-section answer after a failed read: an empty one proves nothing, so it says so (#3165)."""
    if json.loads(payload)["sections"]:
        return payload
    return _lead_legacy(payload, incomplete_sentence([], ["the read of the days"]))


def _composed_response(window, now, days, newest, count, requested_limit, limit, failure, *, other_days=(), others_cut=False):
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
            if when in other_days:
                continue
            if when != window.calendar.day(now) and (day.start, day.end) != window.calendar.bounds("day", when):
                continue
            ranges, reason = (unknown_ranges, "other_chats") if others_cut else (empty_ranges, None)
            if ranges and ranges[-1].get("reason") == reason and ranges[-1]["end"] == (when - _DAY).isoformat():
                ranges[-1]["end"] = when.isoformat()
                ranges[-1]["days"] += 1
            else:
                ranges.append(_range(when, when, reason))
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


def _recent_read_messages(conn, sections, event_time_dates, own, conversation_id, calendar):
    """Read the words of the newest section that has uncovered messages, and of those whose text lacks some of its time."""
    sections = [section for section in sections if section.uncovered]
    sections = sections[:1] + [section for section in sections[1:] if section.beside]
    behind = [_read_section_messages(conn, section, event_time_dates, own, calendar) for section in sections]
    for section, heads in zip(sections, behind):  # The words of all of them come first; this is only an addition.
        if heads is not None:
            _read_what_they_followed(conn, section, heads, own, conversation_id or "")


def _read_section_messages(conn, section, event_time_dates, own, calendar):
    """Without the words the handles stay. Returns the words behind a summary's head, by message."""
    try:
        conn.check_deadline()
        stamps = section.rows or _load_rest_rows(conn, [store_id for store_id, _ in section.uncovered], event_time_dates)
        if len(stamps) > _MOST_WORDS:
            chosen = sorted(section.uncovered, key=lambda pair: pair[1] - stamps[pair[0]][1] > 300, reverse=True)
            section.unread = len(stamps) - _MOST_WORDS
            stamps = {store_id: stamps[store_id] for store_id, _ in chosen[:_MOST_WORDS]}
        cursor = conn.rows(
            # Cut in Python: SQLite's length and substr stop at a NUL character.
            "SELECT store_id, role, CASE WHEN role = 'tool' THEN '' ELSE content END, "
            "CASE WHEN json_valid(tool_calls) THEN (SELECT json_group_array(CASE WHEN call.type = 'object' THEN "
            "COALESCE(json_extract(call.value, '$.function.name'), json_extract(call.value, '$.name')) END) "
            # A time carried over from an earlier message is not this one's.
            f"FROM json_each(tool_calls) call) END, CASE WHEN {own.carried if own else 0} THEN timestamp END FROM json_each(?) source "
            "CROSS JOIN messages ON messages.store_id = source.value",
            (json.dumps(list(stamps)),),
        )
        rows, behind = [], {}
        for store_id, role, text, calls, carried in cursor:
            session = stamps[store_id][0]
            if carried is not None:
                stamps[store_id] = session, carried
            text = str(text or "")
            start = not calls and words_start(
                conn, dict(store_id=store_id, session_id=session, role=role, content=text), moved=True)
            text = text[start or 0:]
            # Only the largest display cut can ever be used. Compare the whole words for copy detection.
            preview = text[:_MESSAGE_CUTS[-1]]
            if start:
                behind[store_id] = preview
            key = preview if len(text) == len(preview) else (len(text), content_hash(None, text, None, None, None))
            rows.append((store_id, role, preview, calls, len(text), key))
        conn.check_deadline()
    except (_RecentQueryDeadline, sqlite3.Error):
        return None
    said = []
    seen = {(stamps[sid][1], key) for sid, role, _, _, _, key in rows if role == "user" and sid not in behind}
    for store_id, role, text, calls, chars, key in sorted(rows, key=lambda row: (stamps[row[0]][1], row[0])):
        at, names = stamps[store_id][1], json.loads(calls or "[]")
        if store_id in behind:
            if (at, key) in seen:
                continue
            seen.add((at, key))
        if text.strip():
            said.append(_Said(store_id, store_id, role, at, text, chars))
        if role == "tool" or names:
            if (not said or said[-1].role != "tool" or stamps[said[-1].first][0] != stamps[store_id][0]
                    or calendar.day(said[-1].at) != calendar.day(at)):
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
        if (count == len(steps) and not shortened and not proof and not section.unread
                and not any(item.outputs for item in said)):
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
                *, hint_divisor=1, others_need=0):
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
    words_room = _words_room(said, budget)
    if budget - sum(needs) >= _LEAST_ROOM and not any(section.beside for _, section in said):
        # Complete summaries already leave room for ordinary messages and the other chats to share.
        words_room = 0
    for field, sec, allocation in zip(fields, sections, _water_fill(needs, budget - words_room, today)):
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
    # Share what the summaries leave with the other chats, up to what they need.
    free = max(0, cap - len(_encode_recent(result)) - words_room)
    others_room = min(others_need, max(free // 2, min(_LEAST_ROOM, free)))
    whole = _fit_said(result, said, calendar, cap - others_room, followed)
    truncated = (
        len(fields) != total or omitted_handles or coalesced or result["coverage"] == "incomplete"
        or any(field["content_truncated"] or field.get("omitted") for field in fields) or not whole
    )
    _section_metadata(result, fields, total, truncated)
    payload = _encode_recent(result)
    return payload if len(payload) <= cap else legacy_bytes


# A chat at the computer also gets the other chats held there (#3280): find them, add them to the answer.
_LOCAL_PLATFORMS = frozenset({"cli", "desktop", "tui", "acp", "local", "gui"})
_HELPER_PLATFORMS = frozenset({"cron", "subagent", "curator", "batch", "webhook", "msgraph_webhook"})
# Where Hermes' "dm" key is one person's. Slack's stands for group messages, too, Matrix' for rooms without a name.
_ONE_PERSON_DMS = frozenset({"telegram", "discord", "whatsapp", "whatsapp_cloud", "signal", "sms", "bluebubbles", "mattermost"})
_HELPER_IDS = ("cron_", "bg_", "preview_", "lcm-sidecar:")
_NAMED_CHATS, _TEXT_CHATS, _TEXT_MESSAGES, _MESSAGE_CHARS, _SHORTEST_TEXT = 10, 24, 400, 1200, 80
_NOTE_ROOM, _CHAT_ROOM, _LEAST_ROOM = 800, 800, 2000  # Characters.
# This stands in every answer to a chat of a messenger or another app, so that nothing tells it whether others have chats here.
_THIS_ONLY = (" This covers this chat only: not its other topics, not chats on the computer, in other groups or in other apps. "
              "A day without messages means only that none are stored under this chat.")


class _OtherChats:
    def __init__(self, about, search):
        self.about, self.search, self.cut, self.chats, self.unclear, self.days, self.elsewhere = about, search, False, [], [], set(), set()
        self.hidden = set()  # Days of which something is left out.
        self.unread = False


@dataclass
class _OtherChat:
    entry: dict[str, Any]
    items: Any = ()  # (day; 0 summary, 1 the person's or 2 the agent's words; text), oldest first
    cut: bool = False
    left_out: int = 0


def _is_local(conversation, platform):
    """A chat at the computer. Another agent's question and a hosted room get a local key too, but not a local platform."""
    key = str(conversation or "").split(":")
    return platform in _LOCAL_PLATFORMS and (key[0] != "agent" or len(key) < 4 or key[2] in _LOCAL_PLATFORMS and key[3] == "dm")


def _person_asks(session):
    """Whether the running turn is the person's own. The platform only says where the agent runs. Hermes' agent object, which stands
    on the stack of every call it makes, knows what started its turn and who wrote it: the person has no author or the id that the
    agent was made for. A turn that Hermes' gateway starts by itself carries that id too, but a display kind as well, and one that an
    agent starts with `hermes chat -q` has a mark of its own. A no when that can't be found."""
    try:
        from gateway.session_finite import hermes_launched_turn
        if hermes_launched_turn():
            return False
    except ImportError:  # Every Hermes that LCM-X supports has it.
        return False
    frame = sys._getframe()
    while frame is not None:
        for name in ("agent", "self"):
            agent = frame.f_locals.get(name)
            if hasattr(agent, "_turn_author") and getattr(agent, "session_id", None) == session:
                author = agent._turn_author or {}
                return (getattr(agent, "_turn_display_kind", "") is None and not author.get("is_bot")
                        and author.get("id") in (None, "", getattr(agent, "_user_id", None)) and not os.environ.get("HERMES_KANBAN_TASK"))
        frame = frame.f_back
    return False


def _one_person(engine):
    app = getattr(engine, "current_session_platform", "")
    key = str(getattr(engine, "current_conversation_id", None) or "")
    return app == "api_server" or app in _ONE_PERSON_DMS and key.split(":")[2:4] == [app, "dm"]


def _said_here(conn, engine):
    """Check the session's note and the stored message sources in case the note couldn't be written.

    With `old`, a session that predates the notes may count.
    """
    key, app = str(getattr(engine, "current_conversation_id", None) or ""), getattr(engine, "current_session_platform", "")
    if (not key.startswith("agent:") or _is_local(key, app)
            or app in _HELPER_PLATFORMS or str(engine.current_session_id or "").startswith(_HELPER_IDS)):
        return None
    # The running session and those it goes on from are its own, wherever that was said: Hermes has loaded all of it.
    running = _snapshot_raw_sessions(conn.conn, [str(engine.current_session_id or "")], engine)[0]
    # The gateway's compactor stores under the chat's own platform. Detached and local chats keep their existing admission rules.
    local_sources = json.dumps(sorted(_LOCAL_PLATFORMS) if (_LOCAL_PLATFORMS | {"detached"}).isdisjoint(key.split(":")[2:3]) else [])

    held = {}

    def held_locally(session):
        """A local program stored a message in it, or in one that it goes on from by a compaction. Each part is looked at once."""
        parts, part = [], session
        while part and part not in held:
            held[part], before = conn.execute(
                "SELECT EXISTS (SELECT 1 FROM json_each(?) platform CROSS JOIN messages INDEXED BY idx_msg_source_session "
                "ON session_id = ? AND source = platform.value WHERE conversation_id = ?), (SELECT json_extract(value, '$') FROM metadata WHERE key = ?)",
                (local_sources, part, key, rotation_predecessor_metadata_key(part))).fetchone()
            parts.append(part)
            part = None if held[part] else before
        held.update(dict.fromkeys(parts, held.get(part) or bool(parts) and held[parts[-1]]))
        return held[session]

    @lru_cache(None)
    def said_here(session, old=False, *, summary=False):
        if session in running:
            return True
        try:
            if summary and not _one_person(engine) and not _snapshot_raw_sessions(conn, [session], engine)[1]:
                return False  # The messages can still speak for themselves.
            began, moved, elsewhere = conn.execute(
                "SELECT (SELECT json_extract(value, '$') FROM metadata WHERE key = ?), EXISTS (SELECT 1 FROM metadata WHERE key IN (?, ?)), "
                "(SELECT count(*) FROM messages WHERE session_id = ?) > (SELECT count(*) FROM messages WHERE conversation_id = ? AND session_id = ?)",
                (session_began_key(session), reowned_session_rows_key(session), session_route_names_key(session), session, key, session)).fetchone()
            # Older than the notes: it, or one that it goes on from by a compaction, was stored before the first of them. That counts
            # in one person's direct chat only: where others can read along, a note has to say it. A client of the API server often
            # gets no note at all, and nobody else reads its answers.
            old = old and began is None and (app == "api_server" or _one_person(engine) and conn.execute(
                "SELECT 1 FROM json_each(?) CROSS JOIN messages ON session_id = json_each.value WHERE ifnull(ingested_at, timestamp) < "
                "(SELECT json_extract(value, '$') FROM metadata WHERE key = ?) LIMIT 1",
                (json.dumps(_snapshot_raw_sessions(conn, [session], engine)[0]), SESSION_BEGAN_SINCE_KEY)).fetchone())
            return bool(began == key or old) and not moved and not elsewhere and not held_locally(session)
        except Exception:  # The time is over, or the store can't be read.
            return False

    return said_here


def _window_sessions(conn, others, lo, hi, late, only):
    """{session: (its newest candidate time, conversation, whether it may have later writes in the window)}.
    It takes one step for each session of the store and notes in `others` which of them were elsewhere, at whatever time. With
    `only` it looks at no other conversation, so that how far it comes tells nothing about others."""
    found, later = {}, set()
    # The other half of the time is for reading what this finds.
    conn = _RecentDayQueries(conn.conn, conn.deadline - max(0, conn.deadline - monotonic()) / 2)
    step = "SELECT store_id FROM messages INDEXED BY idx_msg_conversation_session WHERE conversation_id"
    order = "ORDER BY conversation_id DESC, session_id DESC LIMIT 1"
    first, last = (only, only) if only else ("", chr(0x10FFFF))
    stored = "(SELECT {} FROM messages INDEXED BY idx_msg_session_ts WHERE session_id = one.session_id AND timestamp >= ?"
    try:
        for session, conversation, source, stamp, after in conn.rows(
            f"WITH RECURSIVE every(place) AS (SELECT ({step} BETWEEN ? AND ? {order}) UNION ALL SELECT ifnull("
            f"({step} = one.conversation_id AND session_id < one.session_id {order}), "
            f"({step} >= ? AND conversation_id < one.conversation_id {order})) FROM every CROSS JOIN messages one ON store_id = place) "
            f"SELECT session_id, conversation_id, source, {stored.format('max(timestamp)')} AND timestamp < ?), "
            f"{stored.format('1')} LIMIT 1) FROM every CROSS JOIN messages one ON store_id = place",
            (first, last, first, lo, hi, hi if late else 1e18),
        ):
            if not _is_local(conversation, source or "cli"):
                others.elsewhere.add(session)
            if stamp is not None:
                found[session] = stamp, conversation, False
            if after is not None:
                later.add((conversation, session))
        if later and has_event_time_index(conn):
            conversations = sorted({conversation for conversation, _ in later})
            for conversation, session, said in conn.rows(
                "SELECT conversation_id, session_id, observed_at FROM json_each(?) CROSS JOIN messages INDEXED BY "
                "idx_msg_conversation_observed WHERE conversation_id = value AND observed_at >= ? AND observed_at < ? "
                "AND timestamp >= ?", (json.dumps(conversations), lo, hi, hi),
            ):
                found[session] = max(said, found.get(session, (said,))[0]), conversation, True
        elif later:
            for conversation, session in sorted(later):
                said = conn.execute(
                    "SELECT max(observed_at) FROM messages INDEXED BY idx_msg_session_ts WHERE session_id = ? AND timestamp >= ? "
                    "AND observed_at >= ? AND observed_at < ?", (session, hi, lo, hi),
                ).fetchone()[0]
                if said is not None:
                    found[session] = max(said, found.get(session, (said,))[0]), conversation, True
    except _RecentQueryDeadline:
        others.cut = True
    return found


def _session_rows(conn, session, conversation, later, lo, hi, own, indexed, day):
    """Window rows with the load time, whether they have words, and their day under the shared sending-time rule."""
    event = _message_event_time_sql(enabled=own is not None)
    sent = own.sent if own else "NULL"
    columns = (f"SELECT session_id, store_id, conversation_id, source, role, {event}, role IN ('user', 'assistant') AND content <> '', "
               f"timestamp, {sent} FROM messages INDEXED BY ")
    sql = columns + "idx_msg_session_ts WHERE session_id = ? AND timestamp >= ? AND timestamp < ?"
    params = (session, lo, hi)
    if later and own:
        index = "idx_msg_conversation_observed" if indexed else "idx_msg_session_ts"
        sql += (f" UNION ALL {columns}{index} WHERE conversation_id IN (?, '') AND session_id = ? AND timestamp >= ? "
                "AND observed_at >= ? AND observed_at < ?")
        params += conversation, session, hi, lo, hi
    rows = []
    for *row, stored, sent in conn.rows(sql, params):
        moment = message_moment(stored, sent, own.calendar) if own else stored
        if lo <= moment < hi:
            rows.append((*row, day(moment // 900), stored, moment))
    return rows


def _branch_parents(conn, engine, sessions):
    """{branch: (the chat it was copied from, every session that one goes back to, whether Hermes held one of them elsewhere)} for
    Hermes' /branch, from Hermes' own database, and the sessions looked up there before half of the time that is left was over.
    LCM-X may never have stored the first chat. Of a session that wasn't looked up, nobody can tell whether it is a branch."""
    branches, known, look = {}, set(), _tools._expand_tools._branch_step
    conn = _RecentDayQueries(conn.conn, conn.deadline - max(0, conn.deadline - monotonic()) / 2)
    try:
        with closing(sqlite3.connect(engine._state_db_path().resolve().as_uri() + "?mode=ro", uri=True, timeout=0.05)) as host:
            for session in sessions:
                conn.check_deadline()
                step, origin, away = look(host, [session]), {}, False
                parent = step and step[1]
                while step and step[1] not in origin:
                    away = away or not _is_local("", step[2])
                    chain = _snapshot_raw_sessions(conn, [step[1]], engine)[0]
                    origin.update(dict.fromkeys(chain))
                    step = look(host, chain)
                if parent:
                    branches[session] = parent, origin, away
                known.add(session)
    except Exception:
        logger.debug("LCM recent could not look up every chat in Hermes' database", exc_info=True)
    return branches, known


_FILE = "[Externalized payload: kind="


def _file_shows_a_summary(text):
    """Whether the first words of a message kept as a file hold a summary's first line. Its square brackets are round there."""
    return text.startswith(_FILE) and re.search(r"\((?:Recent|Session Arc|Durable|Depth-\d+) Summary \(d\d+, node \d+\)\)", text) is not None


def _texts_from_here(conn, engine, said_here, session, window, now, source_times, timed, conversation):
    """Whether everything that the last finished session has for the window was said here, and no stored copy of a summary hides
    where it is from. If not, the session is read like the earlier ones, without its summaries."""
    lo, hi, copied = window.start.timestamp(), min(window.end, now).timestamp(), set()
    try:
        parts, complete = _snapshot_raw_sessions(conn, [session], engine)
        if not complete and not _one_person(engine):
            return False  # A shared chat needs proof even for the parts beyond the lookback limit.
        if not all(said_here(part, True) for part in parts):
            return False
        own = own_times(conn, window.calendar, conversation, parts, carried=source_times.carried) if timed else None
        sent = own.sent if own else "NULL"
        late = " OR observed_at >= ? AND observed_at < ?" if own else ""
        for store_id, role, content, stored, sent_at in conn.rows(
                f"SELECT store_id, role, content, timestamp, {sent} FROM json_each(?) "
                "CROSS JOIN messages INDEXED BY idx_msg_session_ts ON session_id = value "
                f"WHERE timestamp >= ? AND (timestamp < ?{late}) AND (instr(content, '[Expand for details:') OR instr(content, ?) = 1)",
                (json.dumps(parts), lo, hi, *((lo, hi) if own else ()), _FILE)):
            if _file_shows_a_summary(content) and lo <= message_moment(stored, sent_at, window.calendar) < hi:
                return False
            # A compaction takes a session's summaries along, but not its messages: look for them where they are now.
            while "[Expand for details:" in content and lo <= message_moment(stored, sent_at, window.calendar) < hi:
                row = {"store_id": store_id, "session_id": session, "role": role, "content": content}
                if (content := text_behind_head(conn, row)) is None:
                    return False
                copied.update(known_head_copy_parts(conn, row, find_original=False)[2])
        return _summaries_from_here(conn, said_here, session, lo, window.end.timestamp(), copied)
    except (_RecentQueryDeadline, sqlite3.OperationalError, TypeError, ValueError, RecursionError):  # The time is over, or nobody can read what it is made of.
        return False


def _summaries_from_here(conn, said_here, session, lo, hi, copied):
    """Whether each summary of the session that reaches into the time, of whatever level, and each that a message there is a copy of,
    is made only of messages said here. A reader can show any of these, the finest or the coarsest, for the day or for the last hour,
    so the proof doesn't ask which it takes."""
    columns = "SELECT node_id, source_type, source_ids FROM"
    known, messages, below = set(), set(), {*copied, *(row[0] for row in conn.rows(
        "SELECT node_id FROM summary_nodes WHERE session_id = ? AND coalesce(earliest_at, created_at) < ? "
        "AND coalesce(latest_at, created_at) >= ?", (session, hi, lo)))}
    while below:
        rows = list(conn.rows(f"{columns} json_each(?) CROSS JOIN summary_nodes ON node_id = value", (json.dumps([*below]),)))
        if len(rows) < len(below):
            return False  # One is gone, so nobody knows what it was made of.
        known, below = known | below, set()
        for node_id, kind, sources in rows:
            sources = json.loads(sources or "[]")
            if kind not in ("messages", "nodes") or not sources or not isinstance(sources, list) or any(type(one) is not int for one in sources):
                return False
            if kind == "nodes" and max(sources) >= node_id:
                return False  # A summary is made of older ones, so two that name each other prove nothing.
            (below if kind == "nodes" else messages).update(sources)
        below -= known
    sessions = conn.execute("SELECT session_id, count(*) FROM json_each(?) CROSS JOIN messages ON store_id = value GROUP BY session_id",
                            (json.dumps([*messages]),)).fetchall()
    return sum(count for _, count in sessions) == len(messages) and all(said_here(one, True) for one, _ in sessions)


def _made_from_here(conn, said_here, sources):
    return not sources.nodes or not sources.uncertain and all(said_here(row[0]) for row in conn.execute(
        "SELECT DISTINCT session_id FROM json_each(?) source CROSS JOIN messages ON store_id = source.value",
        (json.dumps([*sources.covered_ids, *sources.other_source_ids]),)).fetchall())


def _first_own_message(conn, session, origins):
    """Where a branch goes on by itself: at its person's first message that is no copy of one in the first chat.

    A sure copy has its original's text and time; Hermes hands a copied answer over without a time, and a new one with it. Not each copy
    is like its original (a picture gets another mark, a long text another file, Hermes joins two messages), so what the first chat lacks
    is a copy, too, if a sure one follows. With one exception, because both chats can get the same answer later: behind the person's last
    sure copy, a time that the first chat doesn't know makes a message new. The time alone proves no copy: Hermes joins a new message to
    one without an answer, under its time."""
    said = "SELECT store_id, role, observed_at, content FROM messages WHERE session_id = ? AND role IN ('user', 'assistant') ORDER BY store_id"
    held = {tuple(row[1:]) for part in origins for row in conn.rows(said, (part,))}
    times, answers = {at for role, at, _ in held if role == "user" and at is not None}, {text for role, _, text in held if role == "assistant"}
    rows = [(row[0], tuple(row[1:])) for row in conn.rows(said, (session,))]
    sure = [(store_id, message[0]) for store_id, message in rows
            if (message in held if message[1] is not None else message[0] == "assistant" and message[2] in answers)]
    last, person = (max((store_id for store_id, role in sure if role in roles), default=0) for roles in (("user", "assistant"), ("user",)))
    copied = False
    for store_id, message in rows:
        if message[0] == "user":
            if message not in held and (store_id > last or copied and store_id > person and message[1] not in times):
                return store_id if copied else 0
            copied = True
    return float("inf") if copied else 0


def _read_other_chats(conn, engine, said_here, window, now, family, enabled, timed, source_times, sections, refused=(),
                      adds=True, rollup_days=None):
    """The other chats at this computer with messages in the window, for a chat at the computer. For any other chat (`said_here`)
    the earlier sessions of its own conversation. None for a helper run, a turn at the computer that isn't the person's own, a
    chat without a key of Hermes elsewhere. It uses what the running chat's part (`sections`) left of the half second. That part had
    to leave out the finished sessions `refused`: the answer says so, also when switched off, so that nothing else is added (`adds`)."""
    scope, conversation = str(engine.current_session_id or ""), str(getattr(engine, "current_conversation_id", None) or "")
    if (not adds and not refused or scope.startswith(_HELPER_IDS)
            or not said_here and not (_is_local(conversation, getattr(engine, "current_session_platform", "")) and _person_asks(scope))):
        return None
    others = _OtherChats(_THIS_ONLY if said_here and adds else "", " If the person agrees, search them with lcm_grep: query=words to look for, session_scope='all', "
                         f"time_from='{_recent_iso(window.start)}', time_to='{_recent_iso(window.end)}'.")
    lo, hi = window.start.timestamp(), min(window.end, now).timestamp()
    # Every time zone starts its days on a quarter hour.
    day = lru_cache(None)(lambda quarter: window.calendar.day(quarter * 900))
    try:
        indexed = timed and has_event_time_index(conn)
        reach = [(window.calendar.day(max(first, lo)), window.calendar.day(min(last, hi - 0.001))) for session in refused for first, last in conn.rows(
            "SELECT coalesce(earliest_at, created_at), coalesce(latest_at, created_at) FROM summary_nodes WHERE session_id = ? "
            "AND coalesce(earliest_at, created_at) < ? AND coalesce(latest_at, created_at) >= ? AND EXISTS ("
            "WITH RECURSIVE sources(kind, ids) AS (SELECT summary_nodes.source_type, summary_nodes.source_ids "
            "UNION SELECT n.source_type, n.source_ids FROM sources s CROSS JOIN "
            "json_each(CASE WHEN json_valid(s.ids) THEN s.ids END) j "
            "JOIN summary_nodes n ON n.node_id = j.value WHERE s.kind = 'nodes' AND j.type = 'integer') "
            "SELECT 1 FROM sources s CROSS JOIN json_each(CASE WHEN json_valid(s.ids) THEN s.ids END) j "
            "JOIN messages m ON m.store_id = j.value WHERE s.kind = 'messages' AND j.type = 'integer' "
            "AND (m.conversation_id = ? OR ? AND trim(ifnull(m.conversation_id, '')) = ''))",
            (session, hi, lo, conversation, _one_person(engine)))]
        spans = {first + n * _DAY for first, last in reach for n in range((last - first).days + 1)}
        if not adds:
            for session in _snapshot_raw_sessions(conn, sorted(refused), engine)[0]:
                times = own_times(conn, window.calendar, conversation, (session,), carried=source_times.carried) if timed else None
                others.hidden |= {row[7] for row in _session_rows(conn, session, conversation, True, lo, hi, times, indexed, day)
                                  if row[2] == conversation}
            others.hidden |= spans
            return others
        found = _window_sessions(conn, others, lo, hi, timed, conversation if said_here else None) if lo < hi else {}
        chats, heads = {}, {}  # Sessions of one conversation are one chat, and so are those a compaction split.
        for session in sorted(found, key=lambda session: found[session][0], reverse=True):
            if session not in heads:
                heads.update(dict.fromkeys(_snapshot_raw_sessions(conn, [session], engine)[0], session))
            chats.setdefault(found[heads[session]][1] or heads[session], []).append(session)
        elsewhere = {heads.get(session) for session in others.elsewhere}
        running = {scope, *_snapshot_raw_sessions(conn, family[:1], engine)[0]}
        branches, known = _branch_parents(conn, engine, sorted(heads, key=lambda session: heads[session] in elsewhere))
        unread = {heads[session] for session in heads if session not in known}
        origins = {}  # What a chat goes back to can stand in its summaries, also from before the window.
        for session, (_, origin, away) in branches.items():
            origins.setdefault(heads[session], []).extend(origin)
            if away or not others.elsewhere.isdisjoint(origin):
                elsewhere.add(heads[session])
        if not said_here:  # The conversation index samples one platform. Seek the others across all dates.
            for session, in conn.rows(
                    "WITH RECURSIVE apps(app) AS (SELECT min(source) FROM messages INDEXED BY idx_msg_source_session "
                    "UNION ALL SELECT (SELECT min(source) FROM messages INDEXED BY idx_msg_source_session "
                    "WHERE source > app) FROM apps WHERE app IS NOT NULL) "
                    "SELECT part.value FROM apps CROSS JOIN json_each(?) part WHERE app <> '' "
                    "AND app NOT IN (SELECT value FROM json_each(?)) AND EXISTS (SELECT 1 FROM messages "
                    "INDEXED BY idx_msg_source_session WHERE source = app AND session_id = part.value)",
                    (json.dumps(list(set(heads).union(*origins.values()))), json.dumps(sorted(_LOCAL_PLATFORMS)))):
                others.elsewhere.add(session)
            elsewhere.update(heads.get(session) for session in others.elsewhere)
            elsewhere.update(head for head, origin in origins.items() if not others.elsewhere.isdisjoint(origin))
        newest = []
        for sessions in chats.values():
            parts, cutoffs, unclear, unchecked = {}, {}, False, False
            for session in sessions:
                if session in running or session.startswith(_HELPER_IDS) or _optional_select(
                    conn, "SELECT 1 FROM session_lineage WHERE child_session_id = ? AND child_role IS NOT 'fork'", (session,)):
                    continue
                _, key, later = found[session]
                times = own_times(conn, window.calendar, key, (session,), carried=source_times.carried) if timed else None
                rows = _session_rows(conn, session, key, later, lo, hi, times, indexed, day)
                names = {(str(row[2] or ""), str(row[3] or "")) for row in rows}
                if not rows or any(source in _HELPER_PLATFORMS or engine._session_id_matches_lcm_bypass_filters(
                        session, platform=source) for _, source in names):
                    continue
                if not said_here and _other_profile(conversation, names):
                    continue
                if said_here and not said_here(session):  # Its call in load_rest would open the words from elsewhere too.
                    others.hidden |= {row[7] for row in rows if row[2] == conversation}
                    continue
                if session in branches:
                    own = _first_own_message(conn, session, branches[session][1])
                    cutoffs[session] = own
                    rows = [row for row in rows if row[1] >= own]
                if rows and not said_here:
                    unclear |= heads[session] in elsewhere or not all(_is_local(*name) for name in names)
                    unchecked |= heads[session] in unread
                    if others.cut and not unclear:  # The search didn't come to every session.
                        unclear = not all(_is_local(*name) for name in conn.rows(
                            "SELECT DISTINCT conversation_id, ifnull(nullif(source, ''), 'cli') FROM json_each(?) CROSS JOIN messages "
                            "INDEXED BY idx_msg_session_ts WHERE session_id = value",
                            (json.dumps([*_snapshot_raw_sessions(conn, [session], engine)[0], *origins.get(heads[session], ())]),)))
                if rows:
                    parts.setdefault(heads[session], []).extend(rows)
            rows = [row for part in parts.values() for row in part]
            if indexed and not (unclear or unchecked) and any(day(row[8] // 900) != row[7] for row in rows):
                # The same chat may have stored a message again after a reset.
                sessions = list(dict.fromkeys(row[0] for row in rows))
                key = rows[0][2]
                own = own_times(conn, window.calendar, key, sessions, carried=source_times.carried)
                days = {}
                for row in rows:
                    days.setdefault(row[7], []).append(row)
                copies, stop = set(), (monotonic() + conn.deadline) / 2
                for when, items in days.items():
                    start, end = window.calendar.bounds("day", when)
                    late = {row[1] for row in items if row[8] >= end.timestamp()}
                    if late:
                        read = _DayRead(start, end, DaySources((), frozenset()), DayCoverage(frozenset(), (), "exact"))
                        copies |= _find_late_copies(conn, read, late, {row[1] for row in items}, sessions, key, own, stop)
                if copies:
                    rows = [row for row in rows if row[1] not in copies]
                    parts = {head: kept for head, part in parts.items() if (kept := [row for row in part if row[1] not in copies])}
            others.days |= {row[7] for row in rows}
            if unclear or unchecked:
                others.unclear.append(len(rows))
                others.unread |= not unclear
            elif rows:
                others.chats.append(_OtherChat(_chat_entry(rows)))
                end = max(row[9] for row in rows)
                if len(newest) < _TEXT_CHATS or end > newest[0]:
                    newest = sorted([*newest, end])[-_TEXT_CHATS:]
                    _read_chat_text(conn, others, said_here, parts.values(), window, now, family, enabled, engine._config,
                                    timed, source_times, sections, cutoffs, rollup_days=rollup_days)
        others.hidden |= spans - others.days  # A day that only such a summary knows is not empty.
    except Exception:  # Whatever goes wrong here, the running chat keeps its answer.
        logger.debug("LCM recent read of the other chats was cut off", exc_info=True)
        others.cut = True
    others.chats.sort(key=lambda chat: chat.entry["end"], reverse=True)
    return others


def _other_profile(conversation, names):
    keys = [key.split(":") for key in (conversation, *(name for name, _ in names)) if key.startswith("agent:")]
    return conversation.startswith("agent:") and len({key[1] for key in keys}) > 1


def _chat_entry(rows):
    def span(rows):
        return min(row[5] for row in rows), max(row[5] for row in rows)

    sessions = list(dict.fromkeys(row[0] for row in sorted(rows, key=lambda row: row[9], reverse=True)))
    start, end = min(row[9] for row in rows), max(row[9] for row in rows)
    spans = [(session, *span([row for row in rows if row[0] == session])) for session in sessions[:4]]
    entry = {"platform": " and ".join(sorted({str(row[3] or "") for row in rows})), "start": _span_timestamp(int(start)),
             "end": _span_timestamp(int(end)), "messages": len(rows), "tool_results": sum(row[4] == "tool" for row in rows),
             "load_rest": [{"tool": "lcm_load_session", "session_id": session, "time_from": floor(first), "time_to": ceil(last)}
                           for session, first, last in spans]}
    return {**entry, "load_rest_more_sessions": len(sessions) - 4} if len(sessions) > 4 else entry


def _read_chat_text(conn, others, said_here, parts, window, now, family, enabled, config, timed, source_times, sections,
                    cutoffs, *, rollup_days=None):
    """Day by day: day texts or summaries, then the messages they do not cover. Outside the computer a text stands here only if
    all that is behind it is proven to be said in this chat; day texts are left to the summaries they are made of."""
    chat, calendar, summaries, known, shown, partly = others.chats[-1], window.calendar, {}, set(), set(), False
    # The calls that open the chat stand here again when all of it was looked at.
    calls = {key: chat.entry.pop(key) for key in [*chat.entry] if said_here and key.startswith("load_rest")}
    span = (calendar.bounds("day", calendar.day(window.start))[0].timestamp(),
            calendar.bounds("day", calendar.day(window.end - timedelta(microseconds=1)))[1].timestamp())
    for rows in parts:
        covering, reads = list(dict.fromkeys(row[0] for row in rows)), []
        key = rows[0][2]
        for day in sorted({row[7] for row in rows}, reverse=True):
            start, end = calendar.bounds("day", day)
            # The running chat's part has this day of its last finished session: its summaries, and words of its newest day.
            given = not set(covering).isdisjoint(family) and (sections is None or any(
                section.start < end and start < section.end for section in sections))
            sessions = list(dict.fromkeys((*covering, *family))) if given else covering
            own = own_times(conn, calendar, key, sessions, carried=source_times.carried) if timed else None
            read = _probe_recent_day(conn, sessions, max(window.start, start), min(now, end),
                                     end <= now, enabled and not said_here, True, own, calendar, config, span, window.subday)
            proof = read.sources
            if not given and (cut := max((cutoffs.get(name, 0) for name in covering), default=0)):
                # A summary can put the copied prefix back. Fall back to the filtered branch rows.
                if proof.uncertain or any(sid < cut for sid in proof.covered_ids | proof.other_source_ids | read.held):
                    continue
            if said_here and not given and own is None and proof.nodes:
                # Even in stored-time mode, a summary may also hold rows outside this day.
                proof = day_sources(conn, sessions, read.start.timestamp(), read.end.timestamp(),
                                    cap=_tools._LCM_RECENT_FRONTIER_WORK_LIMIT, own=source_times,
                                    span=(float("-inf"), float("inf")), wide=True)
            if said_here and not given and (not _made_from_here(conn, said_here, proof) or
                                            any(not said_here(node.session_id, summary=True) for node in read.sources.nodes)):
                others.hidden.add(day)
                partly = True
                read.sources = DaySources((), frozenset())  # The day's messages stand here instead.
                read.held = frozenset()
            if read.rollup:  # First-level texts list only the shared messages they took, besides whole leaves.
                read.held |= read.sources.covered_ids.difference(sid for sid, _ in read.sources.mixed)
            known |= {(day, store_id) for store_id in read.held}
            if not given:
                reads.append(read)
                if rollup_days is not None and not said_here:
                    for session in covering:
                        rollup_days.setdefault(session, []).append(read)
                continue
            words = {item.first for section in sections or () for item in section.said or () if item.role != "tool"}
            known |= {(day, store_id) for store_id in words}
            if read.sources.nodes or any(row[1] in words for row in rows):
                chat.entry["in_sections"] = True
        for read in reads:  # A summary of several days stands once, under the newest. Two days can also have the same words.
            for section in _compose_sections([read], window, covering[0]):
                day = calendar.day(section.start)
                for text, node in zip(section.parts, [(covering[0], day)] if read.rollup else section.nodes):
                    if node not in shown:
                        summaries.setdefault((day, text), (day, 0, text))
                    shown.add(node)
    fresh = sorted((row for rows in parts for row in rows if row[6] and (row[7], row[1]) not in known), key=lambda row: (row[5], row[1]))
    chat.left_out, fresh = max(0, len(fresh) - _TEXT_MESSAGES), fresh[-_TEXT_MESSAGES:]
    texts = dict(conn.execute("SELECT store_id, CASE WHEN instr(content, '[Expand for details:') "
                              "OR instr(content, char(0)) THEN content ELSE substr(content, 1, ?) END "
                              "FROM json_each(?) source CROSS JOIN messages ON store_id = source.value",
                              (_MESSAGE_CHARS + 1, json.dumps([row[1] for row in fresh]))))
    # As in the running chat's part: a stored copy of a summary is taken off, and the words behind it stand once.
    behind = {row[1]: texts[row[1]][start:] for row in fresh if (start := words_start(
        conn, dict(store_id=row[1], session_id=row[0], role=row[4], content=texts[row[1]]), moved=True))}
    seen = {(row[5], texts[row[1]]) for row in fresh if row[4] == "user" and row[1] not in behind}
    chat.items = list(reversed(summaries.values()))
    for row in fresh:
        words = behind.get(row[1], texts[row[1]])
        if said_here and ("[Expand for details:" in words or _file_shows_a_summary(words)):
            others.hidden.add(row[7])  # A summary of LCM-X that can't be taken off: nobody knows where it is from.
            partly = True
            continue
        if row[1] in behind:
            if not words.strip() or (row[5], words[:_MESSAGE_CHARS + 1]) in seen:
                continue
            seen.add((row[5], words[:_MESSAGE_CHARS + 1]))
        chat.cut |= len(words) > _MESSAGE_CHARS
        chat.items.append((row[7], 1 if row[4] == "user" else 2, f"#{row[1]} {row[4]}: {' '.join(words[:_MESSAGE_CHARS].split())}"))
    chat.items.sort(key=lambda item: (item[0], item[1] > 0))
    if not partly and not chat.left_out:
        chat.entry.update(calls)


def _text_cost(items):
    """Its characters in the answer, with a line for each day when it has more than one."""
    days = len({day for day, *_ in items})
    return sum(_json_text_cost(text) + 2 for *_, text in items) + (14 * days if days > 1 else 0)


def _fit_other_text(items, budget):
    """(text, whether one is shortened, how many are left out). Long texts are shortened first. Then single messages go, the
    oldest first, from the person's or the agent's, whichever are more. Summaries go last."""
    costs = [_json_text_cost(text) + 2 for *_, text in items]
    least = [min(cost, _SHORTEST_TEXT) for cost in costs]
    kept = [[index for index, item in enumerate(items) if item[1] == rank] for rank in (0, 1, 2)]
    spare = budget - sum(least) - (_text_cost(items) - sum(costs))
    while spare < 0 and sum(map(len, kept)) > 1:
        spare += least[(max(kept[2], kept[1], key=len) or kept[0]).pop(0)]
    spare, more, grants = max(0, spare), [cost - floor for cost, floor in zip(costs, least)], {}
    for rank, own in enumerate(kept):  # Summaries, then the person's words, get two thirds of what is left, or all that the rest does not need.
        rest = sum(more[index] for lower in kept[rank + 1:] for index in lower)
        grants.update(zip(own, _water_fill([more[index] for index in own], max(spare * 2 // 3, spare - rest), None)))
        spare = max(0, spare - sum(grants[index] for index in own))
    lines, shortened, last = [], False, items[0][0] if items[0][0] == items[-1][0] else None
    for index, grant in sorted(grants.items()):
        day, _, text = items[index]
        if day != last:
            lines.append(f"[{day.isoformat()}]")
            last = day
        if costs[index] > least[index] + grant:
            field = {"content_truncated": False, "omitted": 0}
            _fit_content(field, [text], least[index] + grant - 2)
            text, shortened = field["content"], True
        lines.append(text)
    return "\n".join(lines), shortened, len(items) - len(grants)


def _count_chats(counts):
    return f"{len(counts)} other chat{'s' * (len(counts) != 1)} ({sum(counts)} message{'s' * (sum(counts) != 1)})"


def _other_chats_note(others, listed):
    counts, days = [chat.entry["messages"] for chat in others.chats], ": ask for fewer days." if len(others.days) > 1 else "."
    note, unlisted = "", len(counts) - listed
    if counts and not (others.cut and others.about):  # In a messenger a number would tell how far a read that was cut off came.
        note = f"This window also has {_count_chats(counts)} {'in this same conversation' if others.about else 'on this computer'}" + (
            ", newest first in other_chats." if not unlisted else " that did not fit" + days if not listed
            else f". The newest {listed} are in other_chats, {unlisted} did not fit" + days)
    named = sum("content" not in chat.entry and "load_rest" in chat.entry and bool(chat.items or "in_sections" not in chat.entry) for chat in others.chats[:listed])
    if named and note:
        note += f" {named} without content: call the tool in load_rest to read {'it' if named == 1 else 'them'}."
    if others.unclear:
        note += (f" Not listed: {_count_chats(others.unclear)} from messengers or other apps"
                 f"{', or not checked for words from there' * others.unread}. The store does not say whose "
                 f"{'it is' if len(others.unclear) == 1 else 'they are'}." + others.search)
    if others.hidden:
        note += " Something is left out, because it is not certain that all of it was said in this chat."
    if others.cut:
        note += " Not everything was looked at: ask once more, or for fewer days."
    return (note + others.about).strip()


def _others_need(others):
    """How many characters of the answer the other chats would fill."""
    if others is None or not (others.chats or others.unclear or others.cut or others.hidden or others.about):
        return 0
    chats = sum(len(_encode_recent(chat.entry)) + 2 + (_text_cost(chat.items) + 100 if chat.items else 0) for chat in others.chats)
    return chats + (_NOTE_ROOM if chats else len(_encode_recent(_other_chats_note(others, 0))) + 100)


def _add_other_chats(payload, others):
    """Put the other chats into the room that the running chat's part leaves. That part is not shortened for them."""
    if others is None or not (others.chats or others.unclear or others.cut or others.hidden or others.about):
        return payload
    result, entries = json.loads(payload), []
    room = result["char_limit"] - len(payload) - _NOTE_ROOM
    texts = [chat for chat in others.chats if chat.items][:max(0, room // _CHAT_ROOM)]
    for chat in texts:
        chat.entry.update(content="", content_truncated=False, left_out=len(chat.items) + chat.left_out)
    for chat in others.chats:
        entries.append(chat.entry)
        if len(_encode_recent(entries)) > room or sum("content" not in entry for entry in entries) > _NAMED_CHATS:
            entries.pop()
            break
    texts = texts[:sum("content" in entry for entry in entries)]
    room -= len(_encode_recent(entries))
    for chat, share in zip(texts, _water_fill([_text_cost(chat.items) for chat in texts], max(0, room), None)):
        text, shortened, left_out = _fit_other_text(chat.items, share)
        chat.entry.update(content=text, content_truncated=bool(chat.cut or shortened or left_out or chat.left_out),
                          left_out=left_out + chat.left_out)
        result["truncated"] |= chat.entry["content_truncated"]
    counts, unlisted = [chat.entry["messages"] for chat in others.chats] + others.unclear, len(others.chats) - len(entries)
    if unlisted or others.unclear or others.hidden or others.cut or any(
            entry.get("content_truncated") or ("content" not in entry and "in_sections" not in entry)
            for entry in entries):
        result.update(coverage="incomplete", incomplete_reasons=[*result.get("incomplete_reasons", ()), "other_chats"])
    first = {"incomplete": result.pop("incomplete")} if "incomplete" in result else {}
    short = others.about.strip() or (f"This window also has {_count_chats(counts)} that did not fit." if counts else "")
    # The last two are for a running chat that leaves no room for more.
    for note, shown in ((_other_chats_note(others, len(entries)), entries), (short, []), ("", [])):
        answer = _encode_recent({**first, **({"other_chats_note": note} if note else {}), **result,
                                 **({"other_chats": shown} if shown else {})})
        if len(answer) <= result["char_limit"]:
            return answer
    return payload
