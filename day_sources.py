"""Read-only UTC interval sources shared by the recent reader and rollup builder."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Sequence

from .store import _message_event_time_trusted_sql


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
_TRUSTED = _message_event_time_trusted_sql()
_OBSERVED_INDEX = " INDEXED BY idx_msg_conversation_observed"
_TRUSTED_OWNED = f"({_TRUSTED} AND conversation_id IN (?, ''))"
_EVENT_WINDOW = (
    f"FROM (SELECT store_id, timestamp FROM messages{_OBSERVED_INDEX} "
    "WHERE conversation_id IN (?, '') AND observed_at >= ? AND observed_at < ? "
    f"AND {_TRUSTED} AND session_id = ? "
    "UNION ALL SELECT store_id, timestamp FROM messages INDEXED BY idx_msg_session_ts "
    "WHERE session_id = ? AND timestamp >= ? AND timestamp < ? "
    f"AND {_TRUSTED_OWNED} IS NOT TRUE) "
    "ORDER BY timestamp DESC, store_id DESC LIMIT ?"
)
_BATCH_EVENT_ROWS = """
    SELECT session_id, store_id, timestamp FROM (
        SELECT session_id, store_id, timestamp, ROW_NUMBER() OVER (
            PARTITION BY session_id ORDER BY timestamp DESC, store_id DESC
        ) AS position FROM (
            SELECT session_id, store_id, timestamp FROM messages{observed_index}
            WHERE conversation_id IN (?, '') AND observed_at >= ? AND observed_at < ?
            AND {trusted} AND session_id IN ({sessions})
            UNION ALL
            SELECT session_id, store_id, timestamp FROM messages INDEXED BY idx_msg_session_ts
            WHERE session_id IN ({sessions}) AND timestamp >= ? AND timestamp < ?
            AND {trusted_owned} IS NOT TRUE
        )
    ) WHERE position <= ?
"""


@contextmanager
def day_coverage_budget():
    """Share the exact-message budget across the day probes of one read."""
    token = _remaining_exact_messages.set(_EXACT_MESSAGES_PER_CALL)
    try:
        yield
    finally:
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


def _candidate_rows(conn, session, start, end, limit):
    rows = conn.execute(
        f"SELECT {_COLUMNS} FROM summary_nodes WHERE session_id = ? AND latest_at >= ? "
        "AND COALESCE(earliest_at, created_at) < ? "
        "ORDER BY latest_at DESC, node_id DESC LIMIT ?",
        (session, start, end, limit),
    ).fetchall()
    if len(rows) < limit:
        rows.extend(conn.execute(
            f"SELECT {_COLUMNS} FROM summary_nodes WHERE session_id = ? AND latest_at IS NULL "
            "AND created_at >= ? AND COALESCE(earliest_at, created_at) < ? "
            "ORDER BY created_at DESC, node_id DESC LIMIT ?",
            (session, start, end, limit - len(rows)),
        ))
    return rows


def _load_descendants(conn, nodes, budget):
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
            f"SELECT {_COLUMNS} FROM summary_nodes WHERE node_id IN "
            "(SELECT value FROM json_each(?))",
            (json.dumps(batch),),
        ):
            node = _node(row)
            nodes[node.node_id] = node
            if node.source_type == "nodes":
                pending.update(set(node.source_ids or ()) - seen)


def _leaf_messages(conn, nodes, start, end):
    ids = {source for node in nodes if node.source_type == "messages"
           for source in node.source_ids or ()}
    found, in_day = set(), set()
    for row in conn.execute(
        "SELECT messages.store_id, messages.timestamp FROM json_each(?) source "
        "CROSS JOIN messages ON messages.store_id = source.value", (json.dumps(list(ids)),),
    ):
        found.add(row[0])
        if start <= row[1] < end:
            in_day.add(row[0])
    return found, in_day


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
    return selected, covered, uncertain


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
        nodes.extend(map(_node, rows))
    return DaySources(tuple(nodes), frozenset(), uncertain=True)


def day_sources(conn, session_ids, day_start, day_end, *, cap) -> DaySources:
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
            candidates.extend(rows[:cap])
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
        selected, covered, unresolved = _finest_sources(
            nodes, roots, set(session_ids), found, in_day, day_start, day_end,
        )
    except RecursionError:
        selected, covered, unresolved = set(roots), set(), True
    if uncertain:  # Keep the bounded frontier and disclose the incomplete proof.
        selected = set(roots)
        selected.difference_update(
            child for node in roots.values() if node.source_type == "nodes"
            for child in node.source_ids or ()
        )
    ordered = sorted((nodes[node_id] for node_id in selected),
                     key=lambda node: (node.latest_at or 0, node.node_id), reverse=True)
    return DaySources(tuple(ordered), frozenset(covered), uncertain or unresolved)


def _session_coverage(conn, session, start, end, covered, sample, event_time_dates, conversation_id):
    params = (session, start, end)
    window = (
        "FROM messages WHERE session_id = ? AND timestamp >= ? AND timestamp < ? "
        "ORDER BY timestamp DESC, store_id DESC LIMIT ?"
    )
    if event_time_dates:
        params = (conversation_id, start, end, session, session, start, end, conversation_id)
        window = _EVENT_WINDOW
    remaining = _remaining_exact_messages.get()
    bound = _EXACT_MESSAGES_PER_SESSION if remaining is None else min(remaining, _EXACT_MESSAGES_PER_SESSION)
    try:
        ids = conn.execute(f"SELECT store_id {window}", (*params, bound + 1)).fetchall()
    except sqlite3.OperationalError as exc:
        if not event_time_dates or str(exc) != "no such index: idx_msg_conversation_observed":
            raise
        # Host identity anchoring may be disabled, so the existing index can be absent.
        window = window.replace(_OBSERVED_INDEX, "")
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


def _batch_event_rows(conn, sessions, start, end, sample, conversation_id):
    remaining = _remaining_exact_messages.get()
    bound = _EXACT_MESSAGES_PER_SESSION if remaining is None else min(remaining, _EXACT_MESSAGES_PER_SESSION)
    # Keep one overflow sentinel and enough rows for sampling. The remaining
    # budget can only shrink while the grouped rows are consumed in family order.
    query = _BATCH_EVENT_ROWS.format(
        observed_index=_OBSERVED_INDEX, trusted=_TRUSTED, trusted_owned=_TRUSTED_OWNED,
        sessions=",".join("?" for _ in sessions),
    )
    params = (conversation_id, start, end, *sessions, *sessions, start, end,
              conversation_id, max(bound + 1, sample))
    grouped = {session: [] for session in sessions}
    for session, store_id, timestamp in conn.execute(query, params):
        grouped[session].append((store_id, timestamp))
    return grouped


def _batch_session_coverage(rows, covered, sample):
    remaining = _remaining_exact_messages.get()
    bound = _EXACT_MESSAGES_PER_SESSION if remaining is None else min(remaining, _EXACT_MESSAGES_PER_SESSION)
    if remaining is not None:
        _remaining_exact_messages.set(remaining - min(len(rows), bound))
    exact = len(rows) <= bound
    rows.sort(key=lambda pair: (pair[1], pair[0]), reverse=True)
    selected = rows if exact else rows[:sample]
    return bool(rows), [row for row in selected if row[0] not in covered], exact


def day_coverage(conn, session_ids, day_start, day_end, nodes, *, sample,
                 event_time_dates=False, conversation_id=None) -> DayCoverage:
    """Check all bounded messages per session, or sample the newest on overflow.

    Bounds use the same Unix timestamps as day_sources. Uncovered pairs are
    (store_id, timestamp), newest first. Only the exact proof gives a full count.
    """
    sessions, uncovered = set(), []
    proof = "uncertain" if nodes.uncertain else "exact"
    session_ids = tuple(session_ids)
    batch = None
    if event_time_dates and len(session_ids) > 1:
        try:
            batch = _batch_event_rows(conn, session_ids, day_start, day_end, sample, conversation_id)
        except sqlite3.OperationalError as exc:
            if not missing_schema(exc) and str(exc) != "no such index: idx_msg_conversation_observed":
                raise
    for session in session_ids:
        try:
            if batch is None:
                present, missing, exact = _session_coverage(
                    conn, session, day_start, day_end, nodes.covered_ids, sample,
                    event_time_dates, conversation_id,
                )
            else:
                present, missing, exact = _batch_session_coverage(batch[session], nodes.covered_ids, sample)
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
