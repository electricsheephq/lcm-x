"""Read-only UTC interval sources shared by the recent reader and rollup builder."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime
from heapq import heappush, heappushpop
from typing import Sequence

from .rollup_periods import UTC_CALENDAR
from .store import _EVENT_TIME_LATE_TOLERANCE_S, _message_event_time_trusted_sql
from .summary_prefix import is_cover_note


@dataclass(frozen=True)
class DayNode:
    node_id: int
    session_id: str
    content: str
    earliest_at: float | None
    latest_at: float | None
    source_type: str
    source_ids: tuple[int, ...] | None

    def overlaps(self, start: float, end: float) -> bool:
        return (self.earliest_at is None or self.earliest_at < end) and (
            self.latest_at is None or self.latest_at >= start
        )


@dataclass(frozen=True)
class DaySources:
    nodes: tuple[DayNode, ...]
    covered_ids: frozenset[int]
    uncertain: bool = False
    other_source_ids: frozenset[int] = frozenset()


@dataclass(frozen=True)
class DayCoverage:
    sessions_with_messages: frozenset[str]
    uncovered: tuple[tuple[int, float], ...]
    proof: str


def missing_schema(exc: sqlite3.OperationalError) -> bool:
    """Distinguish old schema from contention and other read failures."""
    return str(exc).startswith(("no such table:", "no such column:"))


_COLUMNS = (
    "node_id, session_id, summary, COALESCE(earliest_at, created_at), "
    "COALESCE(latest_at, created_at), source_type, source_ids"
)
_EXACT_MESSAGES_PER_SESSION = 2000
_EXACT_MESSAGES_PER_CALL = 50_000
_remaining_exact_messages: ContextVar[int | None] = ContextVar("remaining_exact_messages", default=None)
_remaining_event_messages: ContextVar[int | None] = ContextVar("remaining_event_messages", default=None)
_TRUSTED = _message_event_time_trusted_sql()
_TRUSTED_OWNED = f"({_TRUSTED} AND conversation_id IN (?, ''))"


@contextmanager
def day_coverage_budget():
    """Share the exact-message budget across the day probes of one read."""
    token = _remaining_exact_messages.set(_EXACT_MESSAGES_PER_CALL)
    event_token = _remaining_event_messages.set(_EXACT_MESSAGES_PER_CALL)
    try:
        yield
    finally:
        _remaining_event_messages.reset(event_token)
        _remaining_exact_messages.reset(token)


def _node(row: Sequence) -> DayNode:
    try:
        ids = json.loads(row[6])
        sources = tuple(ids) if isinstance(ids, list) and all(
            type(value) is int and 0 < value < 2**63 for value in ids
        ) else None
    except Exception:  # Malformed or excessively nested source metadata is unresolved.
        sources = None
    return DayNode(int(row[0]), str(row[1]), str(row[2] or ""), row[3], row[4], row[5], sources)


def _candidate_rows(conn, session, start, end, limit, *, columns=_COLUMNS, first_level=False):
    earliest = "COALESCE(earliest_at, created_at)"
    # Keep the legacy candidates and include the known endpoint when only one is stored.
    first_earliest = "COALESCE(earliest_at, MIN(latest_at, created_at))" if first_level else earliest
    fallback_latest = "MAX(created_at, COALESCE(earliest_at, created_at))" if first_level else "created_at"
    rows = conn.execute(
        f"SELECT {columns} FROM summary_nodes WHERE session_id = ? AND latest_at >= ? "
        f"AND {first_earliest} < ? "
        "ORDER BY latest_at DESC, node_id DESC LIMIT ?",
        (session, start, end, limit),
    ).fetchall()
    if len(rows) < limit:
        rows.extend(conn.execute(
            f"SELECT {columns} FROM summary_nodes WHERE session_id = ? AND latest_at IS NULL "
            f"AND {fallback_latest} >= ? AND {earliest} < ? "
            "ORDER BY created_at DESC, node_id DESC LIMIT ?",
            (session, start, end, limit - len(rows)),
        ))
    return rows


def _load_descendants(conn, nodes, budget, *, columns=_COLUMNS, parse=_node):
    seen = set(nodes)
    pending = {
        child for node in nodes.values() if node.source_type == "nodes"
        for child in node.source_ids or ()
    } - seen
    while pending and len(seen) < budget:
        batch = sorted(pending)[:min(256, budget - len(seen))]
        seen.update(batch)
        pending.difference_update(batch)
        for row in conn.execute(
            f"SELECT {columns} FROM summary_nodes WHERE node_id IN "
            "(SELECT value FROM json_each(?))",
            (json.dumps(batch),),
        ):
            node = parse(row)
            nodes[node.node_id] = node
            if node.source_type == "nodes":
                pending.update(set(node.source_ids or ()) - seen)
    return bool(pending)


def _leaf_messages(conn, nodes, start, end, *, timestamps=None):
    ids = {source for node in nodes if node.source_type == "messages"
           for source in node.source_ids or ()}
    found, in_day = set(), set()
    for row in conn.execute(
        "SELECT messages.store_id, messages.timestamp FROM json_each(?) source "
        "CROSS JOIN messages ON messages.store_id = source.value", (json.dumps(list(ids)),),
    ):
        found.add(row[0])
        if timestamps is not None:
            timestamps[row[0]] = row[1]
            if row[1] is None:
                continue
        if start <= row[1] < end:
            in_day.add(row[0])
    return found, in_day


def first_level_day_sources(conn, scope, start, end, *, cap, work=None, calendar=UTC_CALENDAR):
    """Return (node id, header, summary, own ids) of a calendar day's leaves, or None for unresolved lineage.

    The own ids are the day's messages of a leaf that also holds messages of another day, else empty.
    """
    columns = (
        "node_id, session_id, summary, COALESCE(earliest_at, latest_at, created_at), "
        "COALESCE(latest_at, earliest_at, created_at), source_type, source_ids, depth"
    )
    depths = {}

    def parse(row):
        depths[row[0]] = row[7]
        return _node(row)

    rows = _candidate_rows(conn, scope, start, end, cap + 1, columns=columns, first_level=True)
    nodes = {row[0]: parse(row) for row in rows if not is_cover_note(row[2])}
    if len(rows) > cap or _load_descendants(conn, nodes, cap, columns=columns, parse=parse):
        raise OverflowError(f"daily sources exceed bounded work limit ({cap})")
    counts = {n.node_id: len(n.source_ids or ()) if n.source_type == "nodes" else 0 for n in nodes.values()}
    if work is not None:
        work.update(counts)
        counts = work
    if max(len(counts), sum(counts.values())) > cap:
        raise OverflowError(f"daily sources exceed bounded work limit ({cap})")
    timestamps = {}
    _, in_day = _leaf_messages(conn, nodes.values(), start, end, timestamps=timestamps)
    sources = []

    def utc_range(times):
        low, high = (datetime.fromtimestamp(t, calendar.zone).isoformat() for t in (min(times), max(times)))
        return f"{low} to {high}"

    for node in sorted(nodes.values(), key=lambda n: (n.latest_at or 0, n.node_id), reverse=True):
        ids = node.source_ids
        depth = depths[node.node_id]
        if node.session_id == scope and ids:
            if node.source_type == "nodes" and depth > 0 and all(
                child in depths and depths[child] < depth for child in ids
            ):
                continue
            if node.source_type == "messages" and depth == 0:
                times = [timestamps.get(mid) for mid in ids]
                if None not in times:
                    own = sorted(in_day.intersection(ids))
                    part = [timestamps[mid] for mid in own]
                    if part:
                        zone = calendar.name
                        header = f"{zone} messages on this day: {utc_range(part)} ({len(part)}); whole {zone} range: {utc_range(times)}"
                        crosses = not in_day.issuperset(ids)
                        sources.append((node.node_id, header, node.content, own if crosses else []))
                    continue
        # A readable parent contributes no gap of its own. Check each broken node's span.
        if node.overlaps(start, end):
            return None
    return sources


def _finest_sources(nodes, roots, sessions, found, in_day, start, end, include_other_sources):
    # For each subtree keep its finest nodes, all its day messages, and every
    # descendant so that a retained parent can suppress its children as a group.
    result = {}
    visiting = set()

    def visit(node_id):
        if node_id in result:
            return result[node_id]
        if node_id in visiting or node_id not in nodes:
            return set(), set(), set(), True
        node = nodes[node_id]
        visiting.add(node_id)
        descendants = set()
        sources = node.source_ids or ()
        unresolved = not sources
        if node.source_type == "messages":
            covered = in_day.intersection(sources)
            unresolved |= not found.issuperset(sources)
            selected = {node_id} if covered or (unresolved and node.overlaps(start, end)) else set()
        elif node.source_type == "nodes":
            selected, covered = set(), set()
            missing_child = False
            for child in sources:
                # An outside-family child is missing as a displayable source.
                # Its proved lineage can still be represented by this parent.
                missing_child |= (
                    child not in nodes or child in visiting or nodes[child].session_id not in sessions
                )
                child_selected, child_covered, nested, child_unresolved = visit(child)
                descendants.update(nested)
                descendants.add(child)
                selected.update(child_selected)
                covered.update(child_covered)
                unresolved |= child_unresolved
            if (missing_child or not sources or (covered and not selected)) and (
                covered or node.overlaps(start, end)
            ):
                selected = {node_id}
        else:
            unresolved, covered = True, set()
            selected = {node_id} if node.overlaps(start, end) else set()
        if node.session_id not in sessions:
            selected.discard(node_id)
        visiting.remove(node_id)
        result[node_id] = selected, covered, descendants, unresolved
        return result[node_id]

    selected, suppressed = set(), set()
    uncertain = False
    for root in roots:
        branch, _, _, unresolved = visit(root)
        selected.update(branch)
        uncertain |= unresolved and bool(branch)
        for node_id in branch:
            suppressed.update(result[node_id][2])
    selected.difference_update(suppressed)
    covered = {message for node_id in selected for message in result[node_id][1]}
    other_sources = set()
    if include_other_sources:
        represented = selected.union(*(result[node_id][2] for node_id in selected))
        other_sources = {
            source for node_id in represented if node_id in nodes
            and nodes[node_id].source_type == "messages"
            for source in nodes[node_id].source_ids or () if source in found and source not in in_day
        }
    return selected, covered, uncertain, other_sources


def _legacy_span_sources(conn, sessions, start, end, cap):
    # A store without source or span columns can still expose its summary text.
    columns = {row[1] for row in conn.execute("PRAGMA table_info(summary_nodes)")}
    if not {"node_id", "session_id", "summary", "created_at"} <= columns:
        return DaySources((), frozenset(), uncertain=True)
    earliest = "COALESCE(earliest_at, created_at)" if "earliest_at" in columns else "created_at"
    latest = "COALESCE(latest_at, created_at)" if "latest_at" in columns else "created_at"
    nodes = []
    for session in sessions:
        rows = conn.execute(
            f"SELECT node_id, session_id, summary, {earliest}, {latest}, '', NULL "
            "FROM summary_nodes WHERE session_id = ? "
            f"AND {earliest} < ? AND {latest} >= ? ORDER BY {latest} DESC, node_id DESC LIMIT ?",
            (session, end, start, cap),
        )
        nodes.extend(_node(row) for row in rows if not is_cover_note(row[2]))
    return DaySources(tuple(nodes), frozenset(), uncertain=True)


def day_sources(conn, session_ids, day_start, day_end, *, cap, include_other_sources=False) -> DaySources:
    """Return finest surviving sources and proved message IDs in a UTC interval.

    Bounds are Unix timestamps, start inclusive and end exclusive. The cap
    bounds candidate rows per session. The caller owns the connection and transaction.
    Neither shared probe writes to it.
    """
    session_ids = tuple(session_ids)
    candidates = []
    uncertain = False
    try:
        for session in session_ids:
            rows = _candidate_rows(conn, session, day_start, day_end, cap + 1)
            uncertain |= len(rows) > cap
            candidates.extend([row for row in rows if not is_cover_note(row[2])][:cap])
    except sqlite3.OperationalError as exc:
        if not missing_schema(exc):
            raise
        return _legacy_span_sources(conn, session_ids, day_start, day_end, cap)
    roots = {node.node_id: node for node in map(_node, candidates)}
    if not roots:
        return DaySources((), frozenset(), uncertain)
    nodes = dict(roots)
    _load_descendants(conn, nodes, cap + len(roots))
    try:
        found, in_day = _leaf_messages(conn, nodes.values(), day_start, day_end)
    except sqlite3.OperationalError as exc:
        if not missing_schema(exc):
            raise
        found, in_day, uncertain = set(), set(), True
    try:
        selected, covered, unresolved, other_sources = _finest_sources(
            nodes, roots, set(session_ids), found, in_day, day_start, day_end, include_other_sources,
        )
    except RecursionError:
        selected, covered, unresolved, other_sources = set(roots), set(), True, set()
    if uncertain:  # Keep the bounded frontier and disclose the incomplete proof.
        selected = set(roots)
        selected.difference_update(
            child for node in roots.values() if node.source_type == "nodes"
            for child in node.source_ids or ()
        )
    ordered = sorted((nodes[node_id] for node_id in selected),
                     key=lambda node: (node.latest_at or 0, node.node_id), reverse=True)
    return DaySources(tuple(ordered), frozenset(covered), uncertain or unresolved,
                      frozenset(other_sources) if not uncertain else frozenset())


def _session_coverage(conn, session, start, end, covered, sample):
    params = (session, start, end)
    window = (
        "FROM messages WHERE session_id = ? AND timestamp >= ? AND timestamp < ? "
        "ORDER BY timestamp DESC, store_id DESC LIMIT ?"
    )
    remaining = _remaining_exact_messages.get()
    bound = _EXACT_MESSAGES_PER_SESSION if remaining is None else min(remaining, _EXACT_MESSAGES_PER_SESSION)
    ids = conn.execute(f"SELECT store_id {window}", (*params, bound + 1)).fetchall()
    if remaining is not None:
        _remaining_exact_messages.set(remaining - min(len(ids), bound))
    if len(ids) > bound:
        rows = conn.execute(f"SELECT store_id, timestamp {window}", (*params, sample)).fetchall()
        return True, [(row[0], row[1]) for row in rows if row[0] not in covered], False
    missing = [row[0] for row in ids if row[0] not in covered]
    uncovered = []
    if missing:
        uncovered = conn.execute(
            "SELECT messages.store_id, messages.timestamp FROM json_each(?) source "
            "CROSS JOIN messages ON messages.store_id = source.value", (json.dumps(missing),),
        ).fetchall()
    return bool(ids), [(row[0], row[1]) for row in uncovered], True


def day_coverage(conn, session_ids, day_start, day_end, nodes, *, sample) -> DayCoverage:
    """Check all bounded messages per session, or sample the newest on overflow.

    Bounds use the same Unix timestamps as day_sources. Uncovered pairs are
    (store_id, timestamp), newest first. Only the exact proof gives a full count.
    """
    sessions, uncovered = set(), []
    proof = "uncertain" if nodes.uncertain else "exact"
    for session in session_ids:
        try:
            present, missing, exact = _session_coverage(
                conn, session, day_start, day_end, nodes.covered_ids, sample,
            )
        except sqlite3.OperationalError as exc:
            if not missing_schema(exc):
                raise
            proof = "uncertain"
            continue
        if present:
            sessions.add(session)
        if not exact and proof == "exact":
            proof = "sampled"
        uncovered.extend(missing)
    uncovered.sort(key=lambda pair: (pair[1], pair[0]), reverse=True)
    return DayCoverage(frozenset(sessions), tuple(uncovered), proof)


def has_event_time_index(conn):
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'index' AND name = 'idx_msg_conversation_observed'"
    ).fetchone() is not None


def observed_rows_by_day(conn, sessions, intervals, *, sample, conversation_id, check_deadline,
                         mixed_starts=(), calendar=UTC_CALENDAR):
    """Read trusted observations for all candidate calendar days in one seek per session."""
    def day_key(stamp):
        return calendar.day(stamp) if calendar.enabled else int(stamp // 86_400)

    # A date the zone skipped has an empty interval and would share its key with the next date.
    starts = {day_key(start): (start, end) for start, end in intervals if start < end}
    lo, hi = intervals[-1][0], intervals[0][1]
    bound = max(_EXACT_MESSAGES_PER_SESSION + 1, sample)
    replay_filter, replay_params = "", ()
    if mixed_starts and not calendar.enabled:
        mixed_days = sorted(int(start // 86_400) for start in mixed_starts)
        placeholders = ",".join("?" for _ in mixed_days)
        observed_day = "CAST(observed_at / 86400 AS INTEGER)"
        # Empty days still need all trusted observations for the two-arm guard.
        replay_filter = (
            f"AND ({observed_day} NOT IN ({placeholders}) "
            f"OR timestamp >= ({observed_day} + 1) * 86400 + ?) "
        )
        replay_params = (*mixed_days, _EVENT_TIME_LATE_TOLERANCE_S)

    grouped = {}
    for session in sessions:
        # A trusted observation can lead the write by at most the tolerance.
        # Later writes can replay any earlier day, so there is no upper write bound.
        cursor = conn.execute(
            "SELECT store_id, timestamp, observed_at FROM messages INDEXED BY idx_msg_session_ts "
            "WHERE session_id = ? AND timestamp >= ? AND observed_at >= ? AND observed_at < ? "
            f"{replay_filter}AND {_TRUSTED_OWNED} ORDER BY timestamp DESC, store_id DESC",
            (session, lo - _EVENT_TIME_LATE_TOLERANCE_S, lo, hi, *replay_params, conversation_id),
        )
        try:
            while rows := cursor.fetchmany(256):
                check_deadline()
                for store_id, timestamp, observed_at in rows:
                    interval = starts.get(day_key(observed_at))
                    if interval is None or not interval[0] <= observed_at < interval[1]:
                        continue
                    if calendar.enabled and interval[0] in mixed_starts:
                        # The UTC path filters replays in SQL above; local days end at local midnight.
                        _, end = calendar.bounds("day", calendar.day(observed_at))
                        if timestamp < end.timestamp() + _EVENT_TIME_LATE_TOLERANCE_S:
                            continue
                    bucket = grouped.setdefault(interval[0], {}).setdefault(session, [])
                    if len(bucket) < bound:
                        bucket.append((store_id, timestamp))
            check_deadline()
        finally:
            cursor.close()
    return grouped


def mixed_day_replays(conn, sessions, start, end, covered, *, sample, conversation_id,
                      check_deadline, observed_rows=None, calendar=UTC_CALENDAR) -> DayCoverage:
    """Add trusted replays to an already-answered day."""
    remaining = _remaining_event_messages.get()
    bound = _EXACT_MESSAGES_PER_SESSION if remaining is None else min(remaining, _EXACT_MESSAGES_PER_SESSION)
    if observed_rows is None:
        try:
            observed_rows = _indexed_replays(
                conn, sessions, start, end, max(bound + 1, sample), conversation_id, check_deadline, calendar,
            )
        except sqlite3.OperationalError as exc:
            if not missing_schema(exc) and str(exc) != "no such index: idx_msg_conversation_observed":
                raise
            return DayCoverage(frozenset(), (), "uncertain")
    return _finish_event_coverage(sessions, covered, sample, observed_rows, remaining, check_deadline)


def _indexed_replays(conn, sessions, start, end, limit, conversation_id, check_deadline, calendar=UTC_CALENDAR):
    placeholders = ",".join("?" for _ in sessions)
    # Leave ordinary midnight crossings on the write day. Use the calendar day
    # boundary even when the requested observation interval is shorter.
    cutoff = (start // 86_400 + 1) * 86_400 + _EVENT_TIME_LATE_TOLERANCE_S
    if calendar.enabled:
        cutoff = calendar.bounds("day", calendar.day(start))[1].timestamp() + _EVENT_TIME_LATE_TOLERANCE_S
    cursor = conn.execute(
        f"""
        SELECT session_id, store_id, timestamp
        FROM messages INDEXED BY idx_msg_conversation_observed
        WHERE conversation_id IN (?, '') AND observed_at >= ? AND observed_at < ?
        AND timestamp >= ?
        AND EXISTS (SELECT 1 WHERE {_TRUSTED} AND session_id IN ({placeholders}))
        """,
        (conversation_id, start, end, cutoff, *sessions),
    )
    grouped = {}
    try:
        for session, store_id, timestamp in cursor:
            check_deadline()
            bucket = grouped.setdefault(session, [])
            if len(bucket) < limit:
                heappush(bucket, (timestamp, store_id))
            else:
                heappushpop(bucket, (timestamp, store_id))
        check_deadline()
    finally:
        cursor.close()
    return {session: [(store_id, stamp) for stamp, store_id in rows]
            for session, rows in grouped.items()}


def event_day_coverage(conn, sessions, start, end, covered, *, sample, conversation_id,
                       observed_rows=None, known_no_writes=()) -> DayCoverage:
    """Look for rows on a would-be-empty day, then fetch handles only on a hit."""
    arms, params = [], []
    if observed_rows is None:
        placeholders = ",".join("?" for _ in sessions)
        arms.append(
            "FROM messages INDEXED BY idx_msg_conversation_observed "
            "WHERE conversation_id IN (?, '') AND observed_at >= ? AND observed_at < ? "
            f"AND {_TRUSTED} AND session_id IN ({placeholders})"
        )
        params.extend((conversation_id, start, end, *sessions))
    written_sessions = tuple(session for session in sessions if session not in known_no_writes)
    if written_sessions:
        placeholders = ",".join("?" for _ in written_sessions)
        arms.append(
            "FROM messages INDEXED BY idx_msg_session_ts "
            f"WHERE session_id IN ({placeholders}) AND timestamp >= ? AND timestamp < ? "
            f"AND {_TRUSTED_OWNED} IS NOT TRUE"
        )
        params.extend((*written_sessions, start, end, conversation_id))

    grouped = {session: list(rows) for session, rows in (observed_rows or {}).items()}
    remaining = _remaining_event_messages.get()
    bound = _EXACT_MESSAGES_PER_SESSION if remaining is None else min(remaining, _EXACT_MESSAGES_PER_SESSION)
    if arms:
        try:
            _read_event_arms(conn, arms, params, grouped, max(bound + 1, sample),
                             has_observations=bool(observed_rows))
        except sqlite3.OperationalError as exc:
            if not missing_schema(exc) and str(exc) != "no such index: idx_msg_conversation_observed":
                raise
            return DayCoverage(frozenset(), (), "uncertain")
    return _finish_event_coverage(sessions, covered, sample, grouped, remaining)


def _finish_event_coverage(sessions, covered, sample, grouped, remaining, check_deadline=None):
    if not grouped:
        return DayCoverage(frozenset(), (), "exact")

    present, uncovered, proof = set(), [], "exact"
    for session in sessions:
        rows = grouped.get(session)
        if not rows:
            continue
        if check_deadline is not None:
            check_deadline()
        present.add(session)
        bound = _EXACT_MESSAGES_PER_SESSION if remaining is None else min(remaining, _EXACT_MESSAGES_PER_SESSION)
        if remaining is not None:
            remaining -= min(len(rows), bound)
        rows.sort(key=lambda pair: (pair[1], pair[0]), reverse=True)
        if len(rows) > bound:
            proof = "sampled"
            rows = rows[:sample]
        uncovered.extend(row for row in rows if row[0] not in covered)
    _remaining_event_messages.set(remaining)
    uncovered.sort(key=lambda pair: (pair[1], pair[0]), reverse=True)
    return DayCoverage(frozenset(present), tuple(uncovered), proof)


def _read_event_arms(conn, arms, params, grouped, limit, *, has_observations):
    exists = " UNION ALL ".join(f"SELECT 1 {arm}" for arm in arms)
    if not has_observations and not conn.execute(f"SELECT EXISTS({exists})", params).fetchone()[0]:
        return
    selects = " UNION ALL ".join(f"SELECT session_id, store_id, timestamp {arm}" for arm in arms)
    # Keep one overflow sentinel and enough rows for sampling. This budget is
    # independent of the write-time coverage of later days.
    for session, store_id, timestamp in conn.execute(
        f"""
        SELECT session_id, store_id, timestamp FROM (
            SELECT session_id, store_id, timestamp, ROW_NUMBER() OVER (
                PARTITION BY session_id ORDER BY timestamp DESC, store_id DESC
            ) AS position FROM ({selects})
        ) WHERE position <= ?
        """,
        (*params, limit),
    ):
        grouped.setdefault(session, []).append((store_id, timestamp))
