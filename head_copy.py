"""Recognise stored copies of LCM-X's own summary head.

A marked user row is a known copy when its leading summary parts verify byte for byte
against owned nodes. A carrier remainder must bind to an earlier user occurrence
in the same normalised conversation, beyond the verified summaries' source coverage.
The proof is read-only and leaves the stored row and its relations intact.
"""

import json
import sqlite3
from functools import cache
from types import SimpleNamespace

from .db_bootstrap import rotation_predecessor_session_ids
from .summary_prefix import (
    _LCM_SUMMARY_PART_HEADER_RE, complete_summary_coverage, load_legacy_coverage_line, verify_summary_prefix,
)

# In front of a stored row's words once LCM-X's own summary head is taken off. Offsets count the stored text without it.
SUMMARY_TAKEN_OFF = "[summary taken off] "
# Why a quote from such a head is refused: a row is evidence only of what its own role said.
QUOTE_FROM_SUMMARY = "quote_is_from_lcm_x_summary_not_from_the_person"


def _head_copy_shape_sql(prefix=""):
    return (
        f"{prefix}role='user' AND {prefix}content GLOB '[[]*' "
        f"AND instr({prefix}content, '[Expand for details:') > 0"
    )


def _has_observed_at(conn) -> bool:
    """Read-only views can open a layout that predates the observation column (#3337); without it nothing is stamped."""
    try:
        return any(column[1] == "observed_at" for column in conn.execute("PRAGMA table_info(messages)"))
    except sqlite3.Error:
        return True


def _read_head_copy_candidates(conn, sql, args):
    try:
        return conn.execute(sql, args)
    except sqlite3.OperationalError as exc:
        if str(exc) != "no such table: message_relations":
            raise
        return None  # Older stores may never have created the optional relation table.


def has_head_copy_shape(content) -> bool:
    return isinstance(content, str) and content.startswith("[") and "[Expand for details:" in content


def _could_be_head_copy(role, content) -> bool:
    return role == "user" and has_head_copy_shape(content) and _LCM_SUMMARY_PART_HEADER_RE.match(content) is not None


def _head_copy_candidate(row) -> bool:
    return (
        _could_be_head_copy(row.get("role"), row.get("content"))
        and bool(row.get("session_id") and row.get("store_id"))
        and not any(row.get(key) for key in ("tool_calls", "tool_call_id", "tool_name"))
    )


def _verify_marked_head_copy(conn, row, *, load_coverage=None, find_original=True,
                             moved=False) -> tuple[int, int | None, list[int]] | None:
    content = row["content"]
    session_id = row["session_id"]

    def get_node(node_id):
        node = conn.execute(
            "SELECT session_id, depth, summary, expand_hint FROM summary_nodes WHERE node_id=?", (node_id,)
        ).fetchone()
        result = SimpleNamespace(node_id=node_id, session_id=node[0], depth=node[1],
                                 summary=node[2], expand_hint=node[3] or "") if node else None
        if "\nCovers: " in content:
            return load_legacy_coverage_line(conn, result) if load_coverage is None else load_coverage(result)
        return result

    @cache
    def predecessors():
        lineage = conn.execute(
            "WITH RECURSIVE lineage(session, hops) AS (VALUES (?, 0) UNION ALL "
            "SELECT CASE WHEN json_valid(m.value) THEN "
            "CASE WHEN json_type(m.value)='text' THEN json_extract(m.value, '$') END END, hops+1 "
            "FROM lineage JOIN metadata m ON m.key='rotation_predecessor_session:' || session WHERE hops<32) "
            "SELECT session FROM lineage WHERE hops>0 ORDER BY hops", (session_id,),
        )
        found = []
        for (predecessor,) in lineage:
            if not predecessor or predecessor == session_id or predecessor in found:
                break
            found.append(predecessor)
        return found

    @cache
    def owns_node(owner):
        # Rotation can move the node ahead of its raw row. This proves whose words are shown,
        # never that an earlier copy exists or that the row may be dropped from compaction.
        return owner == session_id or owner in predecessors() or (
            moved and session_id in rotation_predecessor_session_ids(conn, owner, 256)  # as far as lcm_recent reads
        )

    end, node_ids = verify_summary_prefix(content, get_node, owns_node)
    if end is None:
        return None
    if end == len(content) or not find_original:
        return end, None, node_ids
    suffix = content[end:]
    for separator in ("\n\n---\n\n", "\n\n"):
        if suffix.startswith(separator):
            remainder = suffix[len(separator):]
            if not remainder.strip():
                return None
            source_id = _carrier_remainder_source(conn, row, remainder, node_ids, predecessors)
            return (end, source_id, node_ids) if source_id is not None else None
    return None


def _carrier_remainder_source(conn, row, remainder, node_ids, predecessors):
    if not {"observed_at", "conversation_id", "tool_call_id", "tool_calls", "tool_name"} <= row.keys():
        return None
    stamp = row["observed_at"]
    conversation = (row["conversation_id"] or "").strip()
    sessions = [row["session_id"], *predecessors()]
    stamped_sql, stamp_args = ("observed_at=?", (stamp,)) if _has_observed_at(conn) else ("NULL", ())
    matches = [(store_id, session_id, same_stamp) for store_id, session_id, same_stamp, prior_conv in conn.execute(
        f"SELECT store_id, session_id, {stamped_sql}, conversation_id FROM messages "
        f"WHERE session_id IN ({','.join('?' * len(sessions))}) AND store_id<? AND role='user' AND content=?",
        (*stamp_args, *sessions, row["store_id"], remainder),
    ) if (prior_conv or "").strip() in ("", conversation)]
    if not matches:
        return None
    covered_through, covered_matches = complete_summary_coverage(
        conn, node_ids, [store_id for store_id, _, _ in matches],
    )
    if covered_through is None:
        return None
    stamped = [store_id for store_id, _, same_stamp in matches if same_stamp]
    if stamped:
        return stamped[0] if len(stamped) == 1 and stamped[0] > covered_through else None
    uncovered = [(store_id, session_id) for store_id, session_id, _ in matches if store_id not in covered_matches]
    if (len(uncovered) == 1 and uncovered[0][0] > covered_through and uncovered[0][1] == row["session_id"]
            and _recorded_carrier_emission(conn, row)):
        return uncovered[0][0]
    return None


def _recorded_carrier_emission(conn, row):
    """Require a pre-binding emission and evidence that ingest inserted the carrier before an older row."""
    from .ingest_ledger import identity_digest

    try:
        salt = conn.execute("SELECT value FROM ledger_meta WHERE key='digest_salt'").fetchone()
        if salt is None:
            return False
        session_id = row["session_id"]
        return conn.execute(
            """SELECT 1 FROM ledger_emissions e
               JOIN occurrence_bindings b ON b.store_id=? AND b.lineage=e.lineage
                 AND EXISTS (SELECT 1 FROM occurrence_bindings successor JOIN messages m USING (store_id)
                             WHERE successor.lineage=b.lineage AND successor.view_seq<b.view_seq
                               AND successor.ordinal>b.ordinal AND successor.store_id<b.store_id
                               AND m.session_id=?)
               WHERE e.lineage IN (?, (SELECT value FROM ledger_meta WHERE key=?))
                 AND e.descriptor_digest=? AND e.kind='carrier' AND e.state!='refused'
                 AND NOT EXISTS (SELECT 1 FROM occurrence_bindings prior
                                 WHERE prior.store_id=? AND prior.view_seq<=e.view_seq)
               LIMIT 1""",
            (row["store_id"], session_id, f"provisional:{session_id}", f"session_lineage:{session_id}",
             identity_digest(bytes(salt[0]), row),
             row["store_id"]),
        ).fetchone() is not None
    except sqlite3.OperationalError as exc:
        if str(exc) not in {"no such table: ledger_meta", "no such table: ledger_emissions",
                            "no such table: occurrence_bindings"}:
            raise
        return False


def _is_marked(conn, row) -> bool:
    relation = _read_head_copy_candidates(
        conn, "SELECT 1 FROM message_relations WHERE store_id=? AND kind='generated_unproven'", (row["store_id"],)
    )
    return relation is not None and relation.fetchone() is not None


def known_head_copy_parts(conn, row, *, load_coverage=None, find_original=True,
                          moved=False) -> tuple[int, int | None, list[int]] | None:
    """Prove a stored copy and return its prefix end, optional original row id and node ids."""
    if conn is None or not _head_copy_candidate(row) or not _is_marked(conn, row):
        return None
    return _verify_marked_head_copy(conn, row, load_coverage=load_coverage,
                                    find_original=find_original, moved=moved)


def is_known_head_copy(conn, row, *, load_coverage=None) -> bool:
    """Prove this stored user occurrence is fully represented by earlier LCM context."""
    return known_head_copy_parts(conn, row, load_coverage=load_coverage) is not None


def known_head_copies_in_rows(conn, rows) -> set[int]:
    """Check a hydrated batch with one relation read, and only for shaped rows."""
    if conn is None:
        return set()
    candidates = {row["store_id"]: row for row in rows if _head_copy_candidate(row)}
    if not candidates:
        return set()
    marked = _read_head_copy_candidates(
        conn, "SELECT DISTINCT store_id FROM message_relations WHERE kind='generated_unproven' "
        "AND store_id IN (SELECT value FROM json_each(?))", (json.dumps(list(candidates)),)
    )
    return ({store_id for (store_id,) in marked if _verify_marked_head_copy(conn, candidates[store_id])}
            if marked is not None else set())


def known_head_copy_ids(conn, session_id=None, *, store_ids=None) -> set[int]:
    if conn is None or store_ids == []:
        return set()
    session_filter = "" if session_id is None else "AND m.session_id=?"
    id_filter = "" if store_ids is None else "AND r.store_id IN (SELECT value FROM json_each(?))"
    args = ([] if session_id is None else [session_id]) + ([] if store_ids is None else [json.dumps(store_ids)])
    candidates = _read_head_copy_candidates(
        conn,
        "SELECT DISTINCT m.store_id, m.session_id, m.conversation_id, m.role, m.content, "
        "m.tool_call_id, m.tool_calls, m.tool_name, "
        f"{'m.observed_at' if _has_observed_at(conn) else 'NULL AS observed_at'} "
        "FROM message_relations r JOIN messages m USING (store_id) "
        f"WHERE r.kind='generated_unproven' AND {_head_copy_shape_sql('m.')} {session_filter} {id_filter}", args
    )
    if candidates is None:
        return set()
    columns = [column[0] for column in candidates.description]
    return {row["store_id"] for raw in candidates if _head_copy_candidate(row := dict(zip(columns, raw)))
            and _verify_marked_head_copy(conn, row)}


def text_behind_head(conn, row, *, evidence=False, moved=False) -> str | None:
    """Return what stands behind the verified summary head of a marked row, "" for a head alone, else None.

    Only the nodes the head names are read. Unlike ``known_head_copy_parts`` it neither searches the
    session for the original message nor claims that there is one. ``moved``: a compaction may have taken the
    summary on to a later session of the chain. ``evidence`` allows that, too, and takes a preserved objective off.
    """
    # Hermes can join a new message behind the preserved objective and summary. Only the marked,
    # node-verified block is scaffolding. Keep the original objective rows and the new message.
    content = row.get("content") or ""
    if evidence and has_head_copy_shape(content) and not _LCM_SUMMARY_PART_HEADER_RE.match(content):
        from .reconcile import _PRESERVED_OBJECTIVE_CONTEXT_PREFIX

        if content.startswith(_PRESERVED_OBJECTIVE_CONTEXT_PREFIX + "\n"):
            at = content.find("\n\n---\n\n")
            while at >= 0:
                if _LCM_SUMMARY_PART_HEADER_RE.match(content, at + 7):
                    rest = text_behind_head(conn, {**row, "content": content[at + 7:]}, evidence=True)
                    if rest is not None:
                        return rest
                at = content.find("\n\n---\n\n", at + 7)
    parts = known_head_copy_parts(conn, row, find_original=False, moved=moved or evidence)
    if parts is None:
        return None
    suffix = row["content"][parts[0]:]
    separator = next((part for part in ("\n\n---\n\n", "\n\n") if suffix.startswith(part)), "")
    return suffix.removeprefix(separator) if separator or not suffix else None


def exclude_head_copies(where, args, copies, column="store_id"):
    if copies:
        where.append(f"{column} NOT IN (SELECT value FROM json_each(?))")
        args.append(json.dumps(sorted(copies)))


def words_start(conn, row, **more) -> int | None:
    """Return where the words begin behind every summary head of a marked row (its length if none do), else None."""
    start, rest = None, text_behind_head(conn, row, **more)
    while rest is not None:
        start = len(row["content"]) - len(rest)
        rest = text_behind_head(conn, {**row, "content": rest}, **more) if rest else None
    return start


def evidence_start(conn, row) -> int:
    """Like ``words_start``, or 0; a marked row kept as a file has no words: its stub's preview can show the summary."""
    if conn is not None and (row.get("content") or "").startswith("[Externalized payload: kind=") and _is_marked(conn, row):
        return len(row["content"])
    return words_start(conn, row, evidence=True) or 0


def without_mark(quote, content, begins) -> str:
    """Take SUMMARY_TAKEN_OFF off a shown text, but only if the row's own words stand there without it."""
    return bare if begins and content.startswith(bare := quote.removeprefix(SUMMARY_TAKEN_OFF), begins) else quote


def head_copies_in_list(conn, where, args) -> tuple[set[int], dict[int, int]]:
    """For one list of a session's rows, return the marked rows to leave out and where the others' words begin.

    A row is left out if it is only a summary head, or if an earlier row of the same list has the same words and
    the same host time. The cost follows the marked rows, not the length of the chat, and a row in doubt stays.
    """
    stamp = "observed_at" if _has_observed_at(conn) else "NULL AS observed_at"
    # "+": session_id is the first condition, and its index would walk the chat.
    in_list = f"+{' AND '.join(where)}"

    def read_marked(ids, *ids_args):
        return _read_head_copy_candidates(
            conn, "SELECT store_id, session_id, conversation_id, role, content, tool_call_id, tool_calls, tool_name, "
            f"{stamp} FROM messages WHERE store_id IN ({ids}) AND {in_list} AND {_head_copy_shape_sql()} ORDER BY store_id",
            (*ids_args, *args),
        )

    try:  # The index says which marked rows are in this session, so no row of another one is read.
        found = read_marked("SELECT m.store_id FROM message_relations r CROSS JOIN messages m INDEXED BY idx_msg_session "
                            "ON m.session_id=? AND m.store_id=r.store_id WHERE r.kind='generated_unproven'", args[0])
    except sqlite3.OperationalError as exc:
        if str(exc) != "no such index: idx_msg_session":
            raise
        found = read_marked("SELECT store_id FROM message_relations WHERE kind='generated_unproven'")
    copies: set[int] = set()
    starts: dict[int, int] = {}
    shown = set()
    columns = [column[0] for column in found.description] if found is not None else []
    for row in (dict(zip(columns, raw)) for raw in found or ()):
        start = words_start(conn, row)
        if start is None:
            continue
        words, observed_at = row["content"][start:], row["observed_at"]
        conversation = (row["conversation_id"] or "").strip()
        if words and (observed_at is None or (conversation, observed_at, words) not in shown and not _has_twin(
                conn, in_list, args, row, words, conversation)):
            starts[row["store_id"]] = start
            shown.add((conversation, observed_at, words))
        else:
            copies.add(row["store_id"])
    return copies, starts


def _has_twin(conn, in_list, args, row, words, conversation) -> bool:
    try:
        return conn.execute(
            "SELECT 1 FROM messages INDEXED BY idx_msg_conversation_observed WHERE conversation_id IN ('', ?, ?) "
            f"AND observed_at=? AND store_id<? AND role='user' AND content=? AND {in_list} LIMIT 1",
            (conversation, row["conversation_id"], row["observed_at"], row["store_id"], words, *args),
        ).fetchone() is not None
    except sqlite3.OperationalError as exc:
        if str(exc) != "no such index: idx_msg_conversation_observed":
            raise
        return False  # Without the index it would be a search through the chat, so the row stays.
