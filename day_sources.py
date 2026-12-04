"""Read-only UTC interval sources shared by the recent reader and rollup builder."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from typing import Sequence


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


_COLUMNS = "node_id, session_id, summary, earliest_at, latest_at, source_type, source_ids"


def _node(row: Sequence) -> DayNode:
    try:
        ids = json.loads(row[6])
        sources = tuple(ids) if isinstance(ids, list) and all(
            type(value) is int and 0 < value < 2**63 for value in ids
        ) else None
    except (TypeError, ValueError):
        sources = None
    return DayNode(int(row[0]), str(row[1]), str(row[2] or ""), row[3], row[4], row[5], sources)


def _candidate_rows(conn, session, start, end, limit):
    rows = conn.execute(
        f"SELECT {_COLUMNS} FROM summary_nodes WHERE session_id = ? AND latest_at >= ? "
        "AND (earliest_at < ? OR earliest_at IS NULL) "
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


def _finest_sources(nodes, roots, sessions, found, in_day, start, end, merge_when_over):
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
                missing_child |= child not in nodes or child in visiting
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
            if (merge_when_over is not None and len(selected) > merge_when_over
                    and node.earliest_at is not None and node.latest_at is not None
                    and start <= node.earliest_at <= node.latest_at < end):
                selected = {node_id}
        else:
            unresolved, covered = True, set()
            selected = {node_id} if node.overlaps(start, end) else set()
        if node.session_id not in sessions:
            selected.discard(node_id)
        visiting.remove(node_id)
        result[node_id] = selected, covered, descendants, unresolved
        return result[node_id]

    selected, covered, suppressed = set(), set(), set()
    uncertain = False
    for root in roots:
        branch, messages, _, unresolved = visit(root)
        selected.update(branch)
        covered.update(messages)
        uncertain |= unresolved and bool(branch)
        for node_id in branch:
            suppressed.update(result[node_id][2])
    return selected - suppressed, covered, uncertain


def _legacy_span_sources(conn, sessions, start, end, cap):
    # A store without source or span columns can still expose its summary text.
    columns = {row[1] for row in conn.execute("PRAGMA table_info(summary_nodes)")}
    if not {"node_id", "session_id", "summary", "created_at"} <= columns:
        return DaySources((), frozenset(), uncertain=True)
    earliest = "COALESCE(earliest_at, created_at)" if "earliest_at" in columns else "created_at"
    latest = "COALESCE(latest_at, created_at)" if "latest_at" in columns else "created_at"
    rows = conn.execute(
        f"SELECT node_id, session_id, summary, {earliest}, {latest}, '', NULL "
        "FROM summary_nodes WHERE session_id IN (SELECT value FROM json_each(?)) "
        f"AND {earliest} < ? AND {latest} >= ? ORDER BY {latest} DESC, node_id DESC LIMIT ?",
        (json.dumps(sessions), end, start, cap),
    )
    return DaySources(tuple(map(_node, rows)), frozenset(), uncertain=True)


def day_sources(conn, session_ids, day_start, day_end, *, cap, merge_when_over=None) -> DaySources:
    """Return finest surviving sources and proved message IDs in a UTC interval.

    Bounds are Unix timestamps, start inclusive and end exclusive. The cap
    bounds candidate rows. An optional builder budget allows a wholly contained
    parent to replace its children if that branch exceeds the budget. The caller
    owns the connection and transaction. Neither shared probe writes to it.
    """
    session_ids = tuple(session_ids)
    candidates = []
    uncertain = False
    try:
        for session in session_ids:
            candidates.extend(_candidate_rows(conn, session, day_start, day_end, cap + 1 - len(candidates)))
            if len(candidates) > cap:
                uncertain = True
                break
    except sqlite3.OperationalError as exc:
        if not missing_schema(exc):
            raise
        return _legacy_span_sources(conn, session_ids, day_start, day_end, cap)
    roots = {node.node_id: node for node in map(_node, candidates[:cap])}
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
            nodes, roots, set(session_ids), found, in_day, day_start, day_end, merge_when_over,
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


def day_coverage(conn, session_ids, day_start, day_end, nodes, *, sample) -> DayCoverage:
    """Probe the newest messages per session against the DaySources proof.

    Bounds use the same Unix timestamps as day_sources. Uncovered pairs are
    (store_id, timestamp), newest first. Only the exact proof gives a full count.
    """
    sessions, uncovered = set(), []
    proof = "uncertain" if nodes.uncertain else "exact"
    for session in session_ids:
        try:
            rows = conn.execute(
                "SELECT store_id, timestamp FROM messages WHERE session_id = ? "
                "AND timestamp >= ? AND timestamp < ? "
                "ORDER BY timestamp DESC, store_id DESC LIMIT ?",
                (session, day_start, day_end, sample + 1),
            ).fetchall()
        except sqlite3.OperationalError as exc:
            if not missing_schema(exc):
                raise
            proof = "uncertain"
            continue
        if rows:
            sessions.add(session)
        if len(rows) > sample and proof == "exact":
            proof = "sampled"
        uncovered.extend((row[0], row[1]) for row in rows[:sample] if row[0] not in nodes.covered_ids)
    uncovered.sort(key=lambda pair: (pair[1], pair[0]), reverse=True)
    return DayCoverage(frozenset(sessions), tuple(uncovered), proof)
