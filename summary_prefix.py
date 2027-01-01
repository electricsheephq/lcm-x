"""Rendered LCM summary parts, prefix verification and source coverage."""

import hashlib
import json
import re
import sqlite3

from .db_bootstrap import (
    LEGACY_COVERAGE_LINE_PREFIX, conversation_owns_stored_id, rotation_predecessor_session_ids, session_route_names,
)


COVER_NOTE_PREFIX = "[LCM cover note, not a summary]"
COVER_NOTE_MODEL = "cover-note"

_SUMMARY_DEPTH_LABELS = {0: "Recent", 1: "Session Arc", 2: "Durable"}
_LCM_SUMMARY_PART_HEADER_RE = re.compile(
    r"\[(?:Recent|Session Arc|Durable|Depth-\d+) Summary \(d(\d+), node (\d+)\)\]\n"
)


# What Hermes looks for anywhere in a user row, in any case. The summary message is a user row.
# A row over 60 seconds old with one of these phrases loses its whole text (`_DANGEROUS_CONFIRMATION_PATTERNS` in
# agent/replay_cleanup.py):
HOST_CONFIRMATION_PHRASES = (
    "confirm forced restart", "confirm forced reboot", "confirm shutdown", "confirm reboot", "confirm power off",
    "yes, delete everything", "confirm wipe", "confirm factory reset",
    "確認強制重開機", "確認強制重開", "確認重啟",
)
_HOST_FIXED_TEXTS = (
    *HOST_CONFIRMATION_PHRASES,
    # A loaded row loses this note, and the tags below with all text between two of them (`sanitize_context` in
    # session_rules/turns.py).
    "is recalled memory context,",
    # A compaction cuts a row from this line on (`_strip_snapshot_text` in agent/conversation_compression_scaffolding.py).
    "active task list was preserved across context compression]",
)
# Hermes puts "has EXPIRED and must not be acted on. Ask the user to re-confirm" in the place of such a row. A summary
# stays readable, so each phrase in it carries the same rule. No bracket: "]" ends a summary part.
_EXPIRED_MARK = " (expired: ask again)"
_HOST_MEMORY_TAG = "memory-context"
_HOST_TRIGGER_RE = re.compile(
    "|".join([*map(re.escape, _HOST_FIXED_TEXTS), rf"<\s*(?:/\s*)?{_HOST_MEMORY_TAG}\s*>"]), re.IGNORECASE)


def _without_host_triggers(text: str) -> str:
    """``text`` with "confirm-shutdown (expired: ask again)" for "confirm shutdown" and "<memory context>" for the tag, so that
    Hermes leaves the summary message as it is."""
    lowered = text.lower()
    if not any(trigger in lowered for trigger in (*_HOST_FIXED_TEXTS, _HOST_MEMORY_TAG)):
        return text

    def broken(found):
        trigger = found[0]
        if trigger.startswith("<"):
            return trigger.replace("-", " ")
        shown = "-".join(trigger.rsplit(" ", 1)) if " " in trigger else f"{trigger[:2]} {trigger[2:]}"
        return shown + _EXPIRED_MARK if trigger.lower() in HOST_CONFIRMATION_PHRASES else shown

    return _HOST_TRIGGER_RE.sub(broken, text)


def _host_memory_cut(text: str) -> str:
    """``text`` as Hermes hands a stored message back after a load: what its own ``sanitize_context`` leaves of the
    memory tags and of all the words between a pair of them (``session_rules/turns.py``). A text without the tag is
    returned unchanged, so no other summary gains a form."""
    if not isinstance(text, str) or _HOST_MEMORY_TAG not in text.lower():
        return text
    try:
        from session_rules.turns import sanitize_context

        cut = sanitize_context(text)
    except Exception:  # no Hermes, or one that cuts another way: nothing is known about the cut
        return text
    return cut if isinstance(cut, str) and cut != text else text


def is_cover_note(summary) -> bool:
    return isinstance(summary, str) and summary.startswith(COVER_NOTE_PREFIX)


def legacy_coverage_key(node_id):
    return f"{LEGACY_COVERAGE_LINE_PREFIX}{node_id}"


def legacy_summary_digest(node):
    return hashlib.sha256(node.summary.encode()).hexdigest()


def read_legacy_coverage_entry(conn, node):
    row = conn.execute("SELECT value FROM metadata WHERE key = ?", (legacy_coverage_key(node.node_id),)).fetchone()
    if not row:
        return None
    entry = json.loads(row[0])
    if (isinstance(entry, dict) and isinstance(entry.get("zone"), str)
            and entry.get("summary_sha256") == legacy_summary_digest(node)):
        line = entry.get("line")
        if isinstance(line, str) and line.startswith("Covers: ") and line.splitlines() == [line]:
            return entry
    return None


def load_legacy_coverage_line(conn, node):
    if node is not None:
        try:
            entry = read_legacy_coverage_entry(conn, node)
        except (sqlite3.Error, ValueError, TypeError):
            entry = None
        node.legacy_coverage_line = entry["line"] if entry else None
    return node


def _render_coverage_line(node, include_legacy):
    line = getattr(node, "legacy_coverage_line", None) if include_legacy else None
    return f"{line}\n" if line else ""


def _summary_part_text(node, *, include_legacy=True) -> str:
    """One frontier node as context assembly renders it in the summary prefix."""
    return _without_host_triggers(_stored_summary_part_text(node, include_legacy=include_legacy))


def _stored_summary_part_text(node, *, include_legacy=True) -> str:
    """The same part with every word as it is stored: what versions before v0.35.0 put into the list."""
    label = _SUMMARY_DEPTH_LABELS.get(node.depth, f"Depth-{node.depth}")
    return (
        f"[{label} Summary (d{node.depth}, node {node.node_id})]\n"
        f"{_render_coverage_line(node, include_legacy)}{node.summary}\n"
        f"[Expand for details: {node.expand_hint}]"
    )


def _short_summary_part_text(node, *, include_legacy=True) -> str | None:
    """The same part without the repeated hint line in its body."""
    lines = node.summary.rstrip().splitlines(keepends=True)
    if not node.expand_hint or len(lines) < 2:
        return None
    marker = "Expand for details about:"
    hint_line = lines[-1].strip()
    if not hint_line.startswith(marker) or hint_line[len(marker):].strip() != node.expand_hint:
        return None
    # Drop only the line ending immediately before the hint, including CRLF.
    body = "".join(lines[:-2]) + lines[-2].splitlines()[0]
    if not body.strip():
        return None
    header = _stored_summary_part_text(node).partition("\n")[0]
    return f"{header}\n{_render_coverage_line(node, include_legacy)}{body}\n[Expand for details: {node.expand_hint}]"


def summary_part_renderings(node):
    """The full and short forms, with and without a materialized coverage line, each as stored, as shown, and as
    Hermes leaves a stored part that holds its memory tag."""
    for include_legacy in (True, False) if getattr(node, "legacy_coverage_line", None) else (True,):
        for render in (_stored_summary_part_text, _short_summary_part_text):
            if stored := render(node, include_legacy=include_legacy):
                yield stored  # first: without a trigger it is also the part that is shown, and the text is not searched
                shown = _without_host_triggers(stored)
                if shown != stored:
                    yield shown
                if (cut := _host_memory_cut(stored)) not in (stored, shown):
                    yield cut


def verify_summary_prefix(content, get_node, owns_session, header_re=_LCM_SUMMARY_PART_HEADER_RE):
    pos = 0
    node_ids: list[int] = []
    while True:
        header = header_re.match(content, pos)
        if header is None:
            break
        try:
            depth, node = int(header.group(1)), get_node(int(header.group(2)))
        except Exception:
            return None, []
        # A quoted part of an unrelated session's summary is user content (#484 item 11j).
        if node is None or not owns_session(node.session_id) or int(node.depth) != depth:
            return None, []
        part = next((form for form in summary_part_renderings(node) if content.startswith(form, pos)), None)
        if part is None:
            return None, []
        pos += len(part)
        node_ids.append(int(node.node_id))
        if content.startswith("\n\n---\n\n", pos) and header_re.match(content, pos + 7):
            pos += 7
            continue
        break
    return (pos, node_ids) if node_ids else (None, [])


def summary_coverage_end(conn, node_ids, *, conversation_id=None, session_id=None):
    """The greatest store_id under node_ids, walked down to the messages leaves."""
    if conversation_id is not None:
        return complete_summary_coverage(
            conn, node_ids, [], conversation_id=conversation_id, session_id=session_id,
        )[0]
    row = conn.execute(
        f"""WITH RECURSIVE walk(source_type, source_id) AS (
                        SELECT n.source_type, CAST(j.value AS INTEGER) FROM summary_nodes n, json_each(n.source_ids) j
                        WHERE n.node_id IN ({",".join("?" * len(node_ids))})
                        UNION SELECT child.source_type, CAST(j.value AS INTEGER) FROM summary_nodes child
                        JOIN walk ON walk.source_type = 'nodes' AND child.node_id = walk.source_id
                        JOIN json_each(child.source_ids) j
                    ) SELECT MAX(source_id) FROM walk WHERE source_type = 'messages'""",
        [int(node_id) for node_id in node_ids],
    ).fetchone()
    return None if row is None or row[0] is None else int(row[0])


def _provisional_owner_positions(conn, conversation_id, session_id):
    """Return chain positions under the publication re-own filter's binding rules."""
    if not session_id or conversation_id == session_id:
        return {}
    binding = conn.execute(
        "SELECT current_session_id FROM lcm_lifecycle_state WHERE conversation_id = ?",
        (conversation_id,),
    ).fetchone()
    if binding is None or binding[0] != session_id:
        return {}
    chain = [session_id, *rotation_predecessor_session_ids(conn, session_id)]
    return {} if conversation_id in chain else {source: index for index, source in enumerate(chain)}


def complete_summary_coverage(conn, node_ids, candidate_ids, *, conversation_id=None, session_id=None):
    """Return the coverage boundary and covered candidates if every source resolves."""
    coverage = """WITH RECURSIVE walk(id) AS (
               SELECT value FROM json_each(?)
               UNION
               SELECT CAST(j.value AS INTEGER)
               FROM walk w JOIN summary_nodes n ON n.node_id=w.id
               JOIN json_each(CASE WHEN json_valid(n.source_ids) THEN n.source_ids ELSE '[]' END) j
               WHERE n.source_type='nodes' AND CAST(j.value AS INTEGER) < n.node_id
           ), sources AS (
               SELECT n.node_id, n.source_type, j.type, j.value, CAST(j.value AS INTEGER) AS id
               FROM walk w LEFT JOIN summary_nodes n ON n.node_id=w.id
               LEFT JOIN json_each(CASE
                   WHEN json_valid(n.source_ids) THEN
                       CASE WHEN json_type(n.source_ids)='array' THEN n.source_ids ELSE '[]' END
                   ELSE '[]' END) j
           )
           SELECT MAX(s.id) FILTER (WHERE s.source_type='messages'),
                  json_group_array(s.id) FILTER (WHERE s.source_type='messages'
                      AND s.id IN (SELECT value FROM json_each(?)))"""
    source_rows = "FROM sources s LEFT JOIN messages m ON s.source_type='messages' AND m.store_id=s.id"
    invalid_source = """MAX(CASE
               WHEN s.id IS NULL OR s.id <= 0 OR s.type NOT IN ('integer', 'text')
                   OR CAST(s.id AS TEXT) != CAST(s.value AS TEXT) THEN 1
               WHEN s.source_type='messages' THEN m.store_id IS NULL
               WHEN s.source_type='nodes' THEN s.id >= s.node_id
               ELSE 1 END)"""
    args = (json.dumps(node_ids), json.dumps(candidate_ids))
    if conversation_id is None:
        row = conn.execute(f"{coverage} {source_rows} HAVING NOT {invalid_source}", args).fetchone()
        return (row[0], set(json.loads(row[1]))) if row and row[0] is not None else (None, set())

    # Check each distinct source session and owner in the DAG snapshot.
    rows = conn.execute(
        f"{coverage}, {invalid_source}, m.conversation_id, m.session_id {source_rows}"
        " GROUP BY m.conversation_id COLLATE BINARY, m.session_id COLLATE BINARY",
        args,
    ).fetchall()
    boundary = None
    covered = set()
    position = None
    for max_id, matched_ids, invalid, owner, source_session in rows:
        if invalid:
            return None, set()
        if not conversation_owns_stored_id(conversation_id, owner):
            # A boundary can already cover a provisional row. Only the new
            # leaf's sources are subject to re-ownership at publication.
            if position is None:
                position = _provisional_owner_positions(conn, conversation_id, session_id)
                names = session_route_names(conn, conversation_id, session_id) if position else []
            if not (source_session == session_id and owner in names) and (
                    source_session not in position or owner not in position or position[source_session] > position[owner]):
                return None, set()
        if max_id is not None:
            boundary = max(boundary or 0, max_id)
            covered.update(json.loads(matched_ids))
    return boundary, covered
