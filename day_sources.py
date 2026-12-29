"""Read-only UTC interval sources shared by the recent reader and rollup builder."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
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
    # The day's messages, and when they were stored, in summaries that also hold the other ones.
    mixed: tuple[tuple[int, float], ...] = ()
    # The first-level summaries with messages of the day; with their ids where the summary holds others, too.
    leaves: tuple[tuple[int, tuple[int, ...]], ...] = ()
    strays: frozenset[int] = frozenset()  # Those with a message from outside ``span``, or of another day than it was stored.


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


@dataclass(frozen=True)
class OwnTimes:
    """Where the times at which messages were sent count: ``sent`` reads one, or NULL where it isn't trusted."""

    calendar: object
    sent: str
    carried: str


def own_times(conn, calendar, conversation_id, sessions, *, carried=None) -> OwnTimes | None:
    """The trusted times of a conversation's messages in the sessions that an answer reaches; None in an old store.

    A message that no answer would find on the day it was sent keeps the day it was stored on, and so does one whose
    time Hermes carried over from an earlier message. ``sent`` is NULL, too, where the time can't change the day.
    """
    if carried is None:  # Callers sharing a snapshot can reuse the checked expression.
        if not {"observed_at", "conversation_id"} <= {row[1] for row in conn.execute("PRAGMA table_info(messages)")}:
            return None
        carried = "0"
        if conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'message_relations'").fetchone():
            carried = ("EXISTS (SELECT 1 FROM message_relations carried WHERE carried.store_id = messages.store_id "
                       "AND carried.kind = 'carried_stamp')")

    def one_of(names):
        return "IN (SELECT value FROM json_each('{}'))".format(json.dumps(names).replace("'", "''"))

    owned = f"conversation_id {one_of([conversation_id, ''])} AND " if conversation_id is not None else ""
    return OwnTimes(calendar, (
        f"CASE WHEN {_message_event_time_trusted_sql()} AND timestamp - observed_at > {_EVENT_TIME_LATE_TOLERANCE_S} "
        f"AND {owned}session_id {one_of(list(sessions))} AND NOT {carried} THEN observed_at END"), carried)


def scope_own_times(conn, scope, calendar) -> OwnTimes | None:
    """``own_times`` for the stored texts of one session, from the store alone."""
    conversation, sessions = None, [scope]
    try:
        for conversation, *others in conn.execute(
            "SELECT conversation_id, current_session_id, last_finalized_session_id FROM lcm_lifecycle_state "
            "WHERE current_session_id = ? OR last_finalized_session_id = ? ORDER BY current_session_id = ? DESC LIMIT 1",
            (scope, scope, scope),
        ).fetchall():
            sessions += filter(None, others)
        sessions = [row[0] for row in conn.execute(
            "WITH RECURSIVE reach(session) AS (SELECT value FROM json_each(?) UNION SELECT json_extract(value, '$') "
            "FROM reach CROSS JOIN metadata ON key = 'rotation_predecessor_session:' || session WHERE json_valid(value)) "
            "SELECT session FROM reach LIMIT 513", (json.dumps(sessions),))]
    except sqlite3.OperationalError as exc:
        if not missing_schema(exc):
            raise
    return own_times(conn, calendar, conversation, sessions)


@lru_cache(maxsize=8192)
def _end_of_day(calendar, quarter) -> float:
    # A day begins on a full quarter of an hour in every zone at the times that are trusted (since 2000).
    return calendar.bounds("day", calendar.day(quarter * 900.0))[1].timestamp()


def message_moment(stored, sent, calendar):
    """The instant that places a message on its one day. Whoever asks for a message's day asks here.

    It is the time at which the message was sent, if it was stored at least five minutes after that day had ended,
    else the time at which it was stored. ``sent`` comes from ``OwnTimes.sent``.
    """
    if sent is None or stored < _end_of_day(calendar, sent // 900) + _EVENT_TIME_LATE_TOLERANCE_S:
        return stored
    return sent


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


def _leaf_messages(conn, nodes, start, end, own=None):
    """Return when each source message was stored and its moment, and the day's messages that were stored on it.

    A day's text can't hold the ones stored later, so they always stand beside it.
    """
    ids = {source for node in nodes if node.source_type == "messages"
           for source in node.source_ids or ()}
    times = {store_id: (stored, stored if sent is None else message_moment(stored, sent, own.calendar))
             for store_id, stored, sent in conn.execute(
        f"SELECT messages.store_id, messages.timestamp, {own.sent if own else 'NULL'} FROM json_each(?) source "
        "CROSS JOIN messages ON messages.store_id = source.value", (json.dumps(list(ids)),),
    )}
    return times, {store_id for store_id, (stored, moment) in times.items()
                   if stored is not None and start <= moment and stored < end}


def first_level_day_sources(conn, scope, start, end, *, cap, work=None, calendar=UTC_CALENDAR, own=None):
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
    timestamps, in_day = _leaf_messages(conn, nodes.values(), start, end, own)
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
                times = [timestamps.get(mid, (None,))[0] for mid in ids]
                if None not in times:
                    of_day = sorted(in_day.intersection(ids))
                    part = [timestamps[mid][0] for mid in of_day]
                    if part:
                        zone = calendar.name
                        header = f"{zone} messages on this day: {utc_range(part)} ({len(part)}); whole {zone} range: {utc_range(times)}"
                        crosses = not in_day.issuperset(ids)
                        sources.append((node.node_id, header, node.content, of_day if crosses else []))
                    continue
        # A readable parent contributes no gap of its own. Check each broken node's span.
        if node.overlaps(start, end):
            return None
    return sources


def _finest_sources(nodes, roots, sessions, found, in_day, start, end):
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
            unresolved |= not found.keys() >= set(sources)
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
    return selected, covered, uncertain, result


def _split_sources(nodes, roots, selected, result, times, in_day, start, end, span, wide):
    """Keep the summaries whose messages all belong to the day, or to the ``wide`` span; name the day's in the others."""
    @lru_cache(maxsize=None)
    def held(node_id):
        parts = {node_id, *(result[node_id][2] if node_id in result else ())}
        return {source for part in parts if part in nodes and nodes[part].source_type == "messages"
                for source in nodes[part].source_ids or () if source in times}

    def outside(low, high):
        return {source for source, (_, moment) in times.items() if moment is None or not low <= moment < high}

    strays = outside(*span) | {source for source, (at, moment) in times.items() if at != moment}
    beyond = outside(*(span if wide else (start, end))) - in_day
    whole, covered, others, mixed = set(), set(), set(), set()
    for node_id in selected:
        messages = held(node_id)
        lost = node_id in result and result[node_id][3] and nodes[node_id].source_type != "messages"
        if lost:  # All that is left of a lost summary; it is shown with its range of time, as before.
            whole.add(node_id)
            covered |= messages & in_day
            continue
        if not messages <= in_day:
            others |= messages - in_day
            mixed |= messages & in_day
        if messages.isdisjoint(beyond):
            whole.add(node_id)
            covered |= messages
    leaves = ((node.node_id, node.source_ids) for node in nodes.values() if node.source_type == "messages")
    return whole, covered, dict(
        other_source_ids=frozenset(others), mixed=tuple((source, times[source][0]) for source in mixed),
        leaves=tuple((leaf, () if in_day.issuperset(ids) else tuple(sorted(in_day.intersection(ids))))
                     for leaf, ids in leaves if ids and not in_day.isdisjoint(ids)),
        strays=frozenset(root for root in roots if strays and not strays.isdisjoint(held(root))))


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


def summary_spans(conn, sessions, start, end, *, cap):
    """Cache spans when every session fits the cap. On overflow, let each day query its own spans."""
    columns = "node_id, COALESCE(earliest_at, created_at), COALESCE(latest_at, created_at)"
    spans = {}
    try:
        for session in sessions:
            rows = _candidate_rows(conn, session, start, end, cap + 1, columns=columns)
            if len(rows) > cap:
                return None
            spans[session] = rows
    except sqlite3.OperationalError:  # The look for each day says what is wrong.
        return None
    return spans


def day_sources(conn, session_ids, day_start, day_end, *, cap, own=None, span=None, wide=False, spans=None, coarse=False) -> DaySources:
    """Return finest surviving sources and proved message IDs in a UTC interval.

    With ``own`` times only summaries stay whose messages all belong to the day, or to ``span`` if that is ``wide``.
    With ``coarse`` the messages behind every summary that reaches into the interval are sources, for a proof of whatever is shown.

    Bounds are Unix timestamps, start inclusive and end exclusive. The cap
    bounds candidate rows per session. ``spans`` are the ``summary_spans`` of a time around the day. The caller owns the connection and transaction.
    Neither shared probe writes to it.
    """
    session_ids = tuple(session_ids)
    candidates = []
    uncertain = False
    try:
        for session in session_ids:
            if spans is None:
                rows = _candidate_rows(conn, session, day_start, day_end, cap + 1)
            else:
                ids = [node for node, low, high in spans[session] if low < day_end and high >= day_start][:cap + 1]
                rows = conn.execute(f"SELECT {_COLUMNS} FROM json_each(?) CROSS JOIN summary_nodes ON node_id = value ORDER BY key",
                                    (json.dumps(ids),)).fetchall()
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
        times, in_day = _leaf_messages(conn, nodes.values(), day_start, day_end, own)
    except sqlite3.OperationalError as exc:
        if not missing_schema(exc):
            raise
        times, in_day, uncertain = {}, set(), True
    try:
        selected, covered, unresolved, result = _finest_sources(
            nodes, roots, set(session_ids), times, in_day, day_start, day_end,
        )
    except RecursionError:
        selected, covered, unresolved, result = set(roots), set(), True, {}
    if uncertain:  # Keep the bounded frontier and disclose the incomplete proof.
        selected = set(roots)
        selected.difference_update(
            child for node in roots.values() if node.source_type == "nodes"
            for child in node.source_ids or ()
        )
    split = {}
    if own is not None:
        selected, covered, split = _split_sources(
            nodes, roots, selected, result, times, in_day, day_start, day_end, span or (day_start, day_end), wide)
    if coarse:
        split["other_source_ids"] = frozenset(times)
        uncertain |= any(child not in nodes for node in nodes.values() if node.source_type == "nodes" for child in node.source_ids or ())
    ordered = sorted((nodes[node_id] for node_id in selected),
                     key=lambda node: (node.latest_at or 0, node.node_id), reverse=True)
    return DaySources(tuple(ordered), frozenset(covered), uncertain or unresolved, **split)


def _session_coverage(conn, session, start, end, covered, sample, own=None):
    params = (session, start, end)
    window = (
        "FROM messages WHERE session_id = ? AND timestamp >= ? AND timestamp < ? "
        "ORDER BY timestamp DESC, store_id DESC LIMIT ?"
    )
    columns = f"messages.store_id, messages.timestamp, {own.sent if own else 'NULL'}"

    def belongs(row):
        return row[2] is None or start <= message_moment(row[1], row[2], own.calendar)

    remaining = _remaining_exact_messages.get()
    bound = _EXACT_MESSAGES_PER_SESSION if remaining is None else min(remaining, _EXACT_MESSAGES_PER_SESSION)
    ids = conn.execute(f"SELECT store_id {window}", (*params, bound + 1)).fetchall()
    if remaining is not None:
        _remaining_exact_messages.set(remaining - min(len(ids), bound))
    if len(ids) > bound:
        # Messages of other days, as a copied chat leaves them by the thousand, must not hide the day's own.
        rows, read, most = [], 0, max(10 * bound, sample)
        for read, row in enumerate(conn.execute(f"SELECT {columns} {window}", (*params, most)), 1):
            rows += [row] if belongs(row) else []
            if len(rows) >= (sample if len(rows) == read else bound + 1):
                break
        exact = len(rows) <= bound and len(rows) < read < most
        return bool(rows), [(row[0], row[1]) for row in rows[:None if exact else sample] if row[0] not in covered], exact
    missing = [row[0] for row in ids if row[0] not in covered]
    uncovered = []
    if missing:
        uncovered = list(filter(belongs, conn.execute(
            f"SELECT {columns} FROM json_each(?) source "
            "CROSS JOIN messages ON messages.store_id = source.value", (json.dumps(missing),),
        )))
    return len(ids) > len(missing) or bool(uncovered), [(row[0], row[1]) for row in uncovered], True


def day_coverage(conn, session_ids, day_start, day_end, nodes, *, sample, own=None) -> DayCoverage:
    """Check all bounded messages per session, or sample the newest on overflow.

    Bounds use the same Unix timestamps as day_sources. Uncovered pairs are
    (store_id, timestamp), newest first. Only the exact proof gives a full count.
    """
    sessions, uncovered = set(), []
    proof = "uncertain" if nodes.uncertain else "exact"
    covered = nodes.covered_ids.union(pair[0] for pair in nodes.mixed)
    for session in session_ids:
        try:
            present, missing, exact = _session_coverage(
                conn, session, day_start, day_end, covered, sample, own,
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


def late_rows_by_day(conn, sessions, intervals, own, check_deadline):
    """Find what was sent on these days and stored after them, in one seek per session, without the index of sending times."""
    # A date the zone skipped has an empty interval and would share its key with the next date.
    starts = {own.calendar.day(start): (start, end) for start, end in intervals if start < end}
    lo, hi = intervals[-1][0], intervals[0][1]
    grouped = {}
    for session in sessions:
        # Later writes can replay any earlier day, so there is no upper write bound.
        cursor = conn.execute(
            f"SELECT store_id, timestamp, {own.sent} FROM messages INDEXED BY idx_msg_session_ts "
            f"WHERE session_id = ? AND timestamp >= ? AND observed_at >= ? AND observed_at < ? AND {own.sent} IS NOT NULL",
            (session, lo, lo, hi),
        )
        try:
            while rows := cursor.fetchmany(256):
                check_deadline()
                for store_id, stored, sent in rows:
                    moment = message_moment(stored, sent, own.calendar)
                    start, end = starts.get(own.calendar.day(moment), (0, 0))
                    if moment != stored and start <= moment < end:
                        grouped.setdefault(start, {}).setdefault(session, []).append((store_id, stored))
            check_deadline()
        finally:
            cursor.close()
    return grouped


def late_rows(conn, sessions, start, end, conversation_id, own, check_deadline):
    """Find what was sent on a day and stored after it, by the index of sending times."""
    grouped = {}
    cursor = conn.execute(
        f"""
        SELECT session_id, store_id, timestamp, {own.sent}
        FROM messages INDEXED BY idx_msg_conversation_observed
        WHERE conversation_id IN (?, '') AND observed_at >= ? AND observed_at < ? AND timestamp >= ?
        AND session_id IN (SELECT value FROM json_each(?))
        """,
        (conversation_id, start, end, end, json.dumps(list(sessions))),
    )
    try:
        for session, store_id, stored, sent in cursor:
            check_deadline()
            if start <= message_moment(stored, sent, own.calendar) < end:
                grouped.setdefault(session, []).append((store_id, stored))
        check_deadline()
    finally:
        cursor.close()
    return grouped


def stored_rows(conn, sessions, start, end, own):
    """The day's messages that earlier sessions stored on it."""
    grouped = {}
    for session, store_id, stored, sent in conn.execute(
        f"SELECT session_id, store_id, timestamp, {own.sent} FROM messages INDEXED BY idx_msg_session_ts "
        "WHERE session_id IN (SELECT value FROM json_each(?)) AND timestamp >= ? AND timestamp < ?",
        (json.dumps(list(sessions)), start, end),
    ):
        if start <= message_moment(stored, sent, own.calendar) < end:
            grouped.setdefault(session, []).append((store_id, stored))
    return grouped


def bounded_rows(grouped, *, sample, check_deadline) -> DayCoverage:
    """The rows newest first; of a session with too many only its newest."""
    present, uncovered, proof = set(), [], "exact"
    for session, rows in grouped.items():
        if not rows:
            continue
        check_deadline()
        present.add(session)
        remaining = _remaining_event_messages.get()
        bound = _EXACT_MESSAGES_PER_SESSION if remaining is None else min(remaining, _EXACT_MESSAGES_PER_SESSION)
        if remaining is not None:
            _remaining_event_messages.set(remaining - min(len(rows), bound))
        rows = sorted(rows, key=lambda pair: (pair[1], pair[0]), reverse=True)
        if len(rows) > bound:
            proof = "sampled"
            rows = rows[:sample]
        uncovered.extend(rows)
    uncovered.sort(key=lambda pair: (pair[1], pair[0]), reverse=True)
    return DayCoverage(frozenset(present), tuple(uncovered), proof)
