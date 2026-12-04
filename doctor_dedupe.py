"""Report and mark exact copies, then rehearse any opt-in deletion."""

from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path
from shutil import copyfile
import sqlite3
from tempfile import NamedTemporaryFile
from threading import get_ident
import time

from .config import host_message_uid_mode
from .ingest_content import _EXTERNALIZED_PLACEHOLDER_PREFIX
from .ingest_policy import _SENSITIVE_PLACEHOLDER_PREFIX
from .ingest_protection import redact_sensitive_value
from .maintenance import backup_database
from .message_content import normalize_content_value
from .message_copy import copy_census, mark_copies
from .reconcile import _strip_volatile_host_scaffolding
from .store import (
    MESSAGE_COPY_TABLE,
    delete_chunk_inflight,
    delete_host_uid_bindings,
    delete_ingest_ledger_message_refs,
    delete_message_relations,
    same_message_copy_sql,
    hidden_copy_clause,
)
from .vector_store import VectorStore


MIN_DEDUPE_CONTENT_LENGTH = 8000
MIN_DEDUPE_AGE_SECONDS = 3600
_HOST_PREFIX_LENGTH = 2000
_MIN_CONTAINED_HOST_LENGTH = 256
_UID_OFF = "unproven (host uid mode off)"
_UID_MISSING = "unproven (no later host uid binding)"
_HOST_UNAVAILABLE = "unproven (host list unavailable)"
_NON_TEXT = "unproven (non-text content)"
_PROTECTED_CONTENT = "unproven (protected content)"
_HOST_LISTED = "host listed"
_NOT_MARKED = "not marked (run doctor dedupe mark)"
_HOST_TIME_UNPROVEN = "unproven (distinct or unknown host time)"
_UNKNOWN_SENDER = "unproven (unknown sender)"
_RECEIPT_PREFIX = "doctor_dedupe_rehearsal:"
_RECEIPT_MAX_AGE = 24 * 3600
_SELECTION_CHANGED = "selection changed since the rehearsal; run /lcm doctor dedupe rehearse again"
_CITATIONS = (
    ("lcm_entity_aliases", "source_store_ids"),
    ("lcm_entity_keys", "source_store_ids"),
    ("lcm_memory_notes", "cites"),
    ("lcm_memory_notes", "retracts_store_ids"),
)
# Tables that name one message row by id. Deleting the row would leave the reference unresolved.
_ROW_CITATIONS = (
    ("lcm_query_view_sources", "source_store_id"),
    ("lcm_assertions", "source_store_id"),
    ("lcm_assertion_relations", "source_store_id"),
)


def _normalize_whitespace(content):
    return " ".join(content.split())


def _host_evidence(engine, session_id):
    """Collect mapped ids and same-role text forms from both host views."""
    if not session_id:
        return None
    # Compress releases this gate before host and store work. A pass can be active
    # even with no occurrence registry, so neither signal alone proves the mapper is idle.
    with engine._compaction_gate:
        if engine._compaction_inflight or getattr(engine, "_compress_occurrences", None) is not None:
            return None
    mapped_ids = set()
    forms_by_role = defaultdict(set)
    try:
        read = engine._host_session_db.get_messages_as_conversation
        for options in ({}, {"repair_alternation": True}):
            messages = read(session_id, **options)
            if not isinstance(messages, list):
                return None
            saved = getattr(engine, "_current_compress_placeholder_identity_counts", None)
            try:
                mapping = engine._get_store_id_map_for_messages(messages)
            finally:
                engine._current_compress_placeholder_identity_counts = saved
            mapped_ids.update(mapping.values())
            for message in messages:
                role, content = message["role"], message.get("content")
                if not isinstance(role, str):
                    return None
                if content is None:
                    continue
                redacted = redact_sensitive_value(content, engine._config, parse_json_strings=False)
                for value in (content, redacted):
                    text = normalize_content_value(value)
                    for form in (text, _strip_volatile_host_scaffolding(text)):
                        if normalized := _normalize_whitespace(form):
                            forms_by_role[role].add(normalized)
    except Exception:  # Failed reads or mapping cannot prove absence.
        return None
    return mapped_ids, forms_by_role


def _content_veto(content, host_forms):
    if not isinstance(content, str):
        return _NON_TEXT
    for text in (content, _strip_volatile_host_scaffolding(content)):
        normalized = _normalize_whitespace(text)
        prefix = normalized[:_HOST_PREFIX_LENGTH]
        if any(
            prefix == form[:_HOST_PREFIX_LENGTH]
            or normalized in form
            or (len(form) >= _MIN_CONTAINED_HOST_LENGTH and form in normalized)
            for form in host_forms
        ):
            return _HOST_LISTED
    if _SENSITIVE_PLACEHOLDER_PREFIX in content or _EXTERNALIZED_PLACEHOLDER_PREFIX in content:
        return _PROTECTED_CONTENT
    return None


def _scan(engine, conn, conversation_id, session_id, *, users):
    """Group by the full stored values, using the hash for display and audit."""
    tables = {row[0] for row in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' "
        "AND name IN ('host_uid_bindings', 'message_relations', "
        "'lcm_entity_aliases', 'lcm_entity_keys', 'lcm_memory_notes', 'lcm_assertion_sources', "
        "'lcm_query_view_sources', 'lcm_assertions', 'lcm_assertion_relations', 'lcm_chunk_meta', "
        "'lcm_chunk_vectors', 'lcm_embedding_profile', 'messages_fts', 'messages_fts_stem', "
        "'messages_fts_docsize', 'messages_fts_stem_docsize')"
    )}
    citations = " UNION ".join(
        f"SELECT CAST(c.value AS INTEGER) FROM {table} t, json_each(t.{column}) c"
        for table, column in _CITATIONS if table in tables
    )
    cited = f"d.store_id IN ({citations})" if citations else "0"
    row_citations = " UNION ".join(
        f"SELECT t.{column} FROM {table} t" for table, column in _ROW_CITATIONS if table in tables
    )
    row_cited = f"d.store_id IN ({row_citations})" if row_citations else "0"
    # Archiving the copy's chunks must not leave a span with no vector under that identity.
    # The kept row needs a live chunk with a stored vector for every span the copy has.
    chunk_gap = (
        "EXISTS (SELECT 1 FROM lcm_chunk_meta cm WHERE cm.store_id = d.store_id AND cm.archived = 0 "
        "AND NOT EXISTS (SELECT 1 FROM lcm_chunk_meta km JOIN lcm_chunk_vectors kv "
        "ON kv.chunk_id = km.chunk_id AND kv.identity_hash = km.identity_hash "
        "WHERE km.store_id = d.kept_id AND km.identity_hash = cm.identity_hash AND km.archived = 0 "
        "AND km.chunk_index IS cm.chunk_index AND km.char_start IS cm.char_start AND km.char_end IS cm.char_end "
        "AND typeof(kv.vec) = 'blob' AND length(kv.vec) = (SELECT CASE kp.dtype WHEN 'int8' THEN kp.dim + 4 "
        "ELSE kp.dim * 4 END FROM lcm_embedding_profile kp WHERE kp.identity_hash = km.identity_hash)))"
        if {"lcm_chunk_meta", "lcm_chunk_vectors", "lcm_embedding_profile"} <= tables else
        "EXISTS (SELECT 1 FROM lcm_chunk_meta cm WHERE cm.store_id = d.store_id AND cm.archived = 0)"
        if "lcm_chunk_meta" in tables else "0"
    )
    # Deleting the copy must not remove the only entry a keyword index holds for this text. An index without
    # its size table cannot be checked per row, so nothing is removable while it exists. (The rehearsal also
    # runs each index's own integrity check, which catches stale terms a size row cannot show.)
    index_gap = " OR ".join(
        (f"(EXISTS (SELECT 1 FROM {index}_docsize x WHERE x.id = d.store_id) "
         f"AND NOT EXISTS (SELECT 1 FROM {index}_docsize x WHERE x.id = d.kept_id))")
        if f"{index}_docsize" in tables else "1"
        for index in ("messages_fts", "messages_fts_stem") if index in tables
    ) or "0"
    # Deleting a row invalidates the assertions extracted from it; the kept copy does not inherit them.
    asserted = ("EXISTS (SELECT 1 FROM lcm_assertion_sources a WHERE a.source_store_id = d.store_id "
                "AND a.invalidated_at IS NULL)" if "lcm_assertion_sources" in tables else "0")
    visible, _ = hidden_copy_clause(conn, "d")
    not_marked = visible or "1"
    uid_off = host_message_uid_mode() == "off"
    newest_bound = 0
    bound = "0"
    if not uid_off and "host_uid_bindings" in tables:
        bound = "EXISTS (SELECT 1 FROM host_uid_bindings u WHERE u.store_id = d.store_id)"
        newest_bound = conn.execute(
            f"SELECT MAX(d.store_id) FROM messages d WHERE d.conversation_id = ? AND d.session_id IS ? AND {bound}",
            (conversation_id, session_id),
        ).fetchone()[0] or 0
    related = "0"
    if "message_relations" in tables:
        related = (
            "EXISTS (SELECT 1 FROM message_relations r "
            "WHERE r.store_id = d.store_id OR r.related_store_id = d.store_id)"
        )
    frontier = engine._store_complete_frontier()
    tail = max(0, int(engine._config.fresh_tail_count))
    rows = conn.execute(
        f"""
        WITH grouped AS (
            SELECT store_id, session_id, conversation_id, source, role, content, timestamp, pinned,
                   tool_call_id, tool_calls, tool_name, observed_at, sender_id, sender_source,
                   MIN(store_id) OVER identity AS group_id, COUNT(*) OVER identity AS copies
            FROM messages
            WHERE conversation_id = :conversation_id AND length(content) >= :minimum
            -- The kept row must be the same occurrence's twin: same session, source and sender.
            WINDOW identity AS (PARTITION BY session_id, source, sender_id, sender_source,
                                role, content, tool_call_id, tool_calls, tool_name)
        ), covered AS (
            SELECT DISTINCT CAST(source.value AS INTEGER) AS store_id
            FROM summary_nodes AS node, json_each(node.source_ids) AS source
            WHERE node.source_type = 'messages'
              AND CAST(source.value AS INTEGER) IN (SELECT store_id FROM grouped WHERE copies > 1)
        ), duplicates AS (
            SELECT grouped.*, covered.store_id IS NOT NULL AS covered,
                   MIN(covered.store_id) OVER (PARTITION BY group_id) AS kept_id
            FROM grouped LEFT JOIN covered USING (store_id)
            WHERE copies > 1
        )
        SELECT group_id, store_id, session_id, role, timestamp, copies, kept_id, length(content),
               CASE WHEN store_id = group_id THEN content END,
               CASE
                   WHEN role = 'tool' OR COALESCE(tool_call_id, '') <> '' OR tool_calls IS NOT NULL
                        THEN 'tool-call group (not handled)'
                   WHEN role NOT IN ('user', 'assistant') THEN 'role (not handled)'
                   WHEN covered THEN 'covered'
                   WHEN kept_id IS NULL THEN 'no covered copy'
                   WHEN kept_id >= store_id THEN 'no earlier covered copy'
                   WHEN store_id <= :frontier THEN 'at or below frontier'
                   WHEN NOT (typeof(timestamp) IN ('integer', 'real') AND timestamp <= :cutoff)
                        THEN 'below minimum age'
                   WHEN pinned THEN 'pinned'
                   WHEN :uid_off THEN :off_reason
                   WHEN {bound} THEN 'host uid bound'
                   WHEN store_id >= :newest_bound THEN :missing_reason
                   WHEN {related} THEN 'message relation'
                   WHEN {cited} THEN 'entity or note citation'
                   WHEN {asserted} THEN 'live assertion source'
                   WHEN {row_cited} THEN 'query view or assertion citation'
                   WHEN {chunk_gap} THEN 'kept row lacks matching chunks'
                   WHEN NOT EXISTS (
                       SELECT 1 FROM messages m WHERE m.session_id = d.session_id AND m.store_id <> d.store_id
                   ) THEN 'only row in session'
                   WHEN :tail > 0 AND NOT EXISTS (
                       SELECT 1 FROM messages m WHERE m.session_id = d.session_id AND m.store_id > d.store_id
                       LIMIT 1 OFFSET :tail_offset
                   ) THEN 'fresh tail'
                   WHEN d.session_id IS NOT :session_id THEN 'other session (not handled)'
                   WHEN typeof(content) <> 'text' THEN :non_text_reason
                   WHEN role = 'user' AND sender_id IS NULL THEN :unknown_sender_reason
                   WHEN {index_gap} THEN 'kept row missing from search index'
                   WHEN {not_marked} THEN :not_marked_reason
                   WHEN d.observed_at IS NULL OR NOT EXISTS (
                       SELECT 1 FROM messages kept WHERE kept.store_id = d.kept_id AND kept.observed_at = d.observed_at
                   ) THEN :host_time_reason
               END AS reason
        FROM duplicates d
        ORDER BY group_id, store_id
        """,
        dict(conversation_id=conversation_id, session_id=session_id, minimum=MIN_DEDUPE_CONTENT_LENGTH, frontier=frontier,
             uid_off=uid_off, off_reason=_UID_OFF, newest_bound=newest_bound, missing_reason=_UID_MISSING,
             tail=tail, tail_offset=max(0, tail - 1), non_text_reason=_NON_TEXT,
             not_marked_reason=_NOT_MARKED, host_time_reason=_HOST_TIME_UNPROVEN,
             unknown_sender_reason=_UNKNOWN_SENDER,
             cutoff=time.time() - MIN_DEDUPE_AGE_SECONDS),
    ).fetchall()
    host = _host_evidence(engine, session_id) if any(row[-1] is None for row in rows) else (set(), {})
    mapped_ids, host_forms = host if host is not None else (set(), {})
    groups, removable = [], {}
    for group_id, group in groupby(rows, key=lambda row: row[0]):
        reasons = Counter()
        group_removable = []
        for _, store_id, row_session, role, timestamp, copies, kept_id, length, content, reason in group:
            if store_id == group_id:
                digest = sha256(content.encode()).hexdigest() if isinstance(content, str) else "n/a"
                content_reason = _content_veto(content, host_forms.get(role, ()))
            if reason is None:
                if host is None:
                    reason = _HOST_UNAVAILABLE
                elif store_id in mapped_ids:
                    reason = _HOST_LISTED
                elif content_reason is not None:
                    reason = content_reason
                elif role == "user" and not users:
                    reason = "needs `rehearse users` and `apply users`"
            if reason is not None:
                reasons[reason] += 1
            else:
                group_removable.append(store_id)
                removable[store_id] = dict(
                    session_id=row_session, conversation_id=conversation_id, role=role,
                    content_sha256=digest, content_length=length, timestamp=timestamp, kept_store_id=kept_id,
                )
        groups.append((digest, length, copies, reasons, group_removable))

    last_row = None
    if removable:
        # Only the bound session contributes candidates. Count its entire session,
        # including rows outside the restricted re-check and the current conversation.
        session_count = conn.execute("SELECT COUNT(*) FROM messages WHERE session_id IS ?", (session_id,)).fetchone()[0]
        if len(removable) == session_count:
            last_row = max(removable)
            del removable[last_row]

    lines = []
    copies_total = unproven_total = 0
    for digest, length, copies, reasons, group_removable in groups:
        if last_row in group_removable:
            group_removable.remove(last_row)
            reasons["last row of session"] += 1
        kept = sum(reasons.values())
        unproven = sum(reasons[reason] for reason in (_UID_OFF, _UID_MISSING, _HOST_UNAVAILABLE,
                                                      _NON_TEXT, _PROTECTED_CONTENT, _HOST_TIME_UNPROVEN,
                                                      _UNKNOWN_SENDER))
        detail = [f"{reason}={count}" for reason, count in reasons.items()]
        if group_removable:
            detail.append(f"removable_ids={','.join(map(str, group_removable))}")
        lines.append(
            f"{digest[:12]} length={length} copies={copies} kept={kept} "
            f"removable={len(group_removable)} unproven={unproven} ({', '.join(detail)})"
        )
        copies_total += copies
        unproven_total += unproven
    lines.append(
        f"totals: groups={len(lines)} copies={copies_total} kept={copies_total - len(removable)} "
        f"removable={len(removable)} unproven={unproven_total}"
    )
    return lines, removable, host is not None


def _delete_rows(conn, selected):
    """Delete the exact selection and its dependent references in the caller's transaction."""
    ids = sorted(selected)
    selection = "SELECT value FROM json_each(?)"
    args = (json.dumps(ids),)
    columns = {row[1] for row in conn.execute("PRAGMA table_info(messages)")}
    audit_fields = sorted(columns & {"sender_id", "sender_source", "observed_at", "source"})
    audit = {store_id: dict(selected[store_id]) for store_id in ids}
    if audit_fields:
        for store_id, *values in conn.execute(
            f"SELECT store_id, {', '.join(audit_fields)} FROM messages WHERE store_id IN ({selection})", args,
        ):
            audit[store_id].update(zip(audit_fields, values))
    deleted_at = time.time()
    conn.executemany(
        "INSERT INTO metadata(key, value) VALUES (?, ?)",
        ((f"doctor_dedupe:{store_id}", json.dumps(dict(audit[store_id], deleted_at=deleted_at))) for store_id in ids),
    )
    delete_ingest_ledger_message_refs(conn, selection, args)
    delete_message_relations(conn, selection, args)
    delete_host_uid_bindings(conn, selection, args)
    delete_chunk_inflight(conn, selection, args)
    for offset in range(0, len(ids), 256):
        VectorStore.archive_chunks_for_messages_on_connection(conn, ids[offset:offset + 256])
    conn.execute(f"DELETE FROM {MESSAGE_COPY_TABLE} WHERE store_id IN ({selection})", args)
    deleted = conn.execute(f"DELETE FROM messages WHERE store_id IN ({selection})", args).rowcount
    if deleted != len(ids):
        raise sqlite3.IntegrityError("dedupe delete count did not match selected rows")
    return deleted


def _receipt_key(conversation_id):
    return f"{_RECEIPT_PREFIX}{conversation_id}"


def _selection_hash(selected):
    return sha256(json.dumps(sorted(selected)).encode("utf-8")).hexdigest()


def _receipt_matches(conn, conversation_id, session_id, *, users, selected):
    row = conn.execute("SELECT value FROM metadata WHERE key = ?", (_receipt_key(conversation_id),)).fetchone()
    if not row:
        return False
    try:
        receipt = json.loads(row[0])
    except (ValueError, TypeError):
        return False
    if not isinstance(receipt, dict):
        return False
    rehearsed_at = receipt.get("rehearsed_at")
    return (
        receipt.get("verified") is True
        and receipt.get("users") is users
        and receipt.get("session_id") == session_id
        and receipt.get("conversation_id") == conversation_id
        and type(rehearsed_at) in (float, int)
        and 0 <= time.time() - rehearsed_at < _RECEIPT_MAX_AGE
        and receipt.get("count") == len(selected)
        and receipt.get("ids_sha256") == _selection_hash(selected)
    )


def _binding_matches(engine, conversation_id, session_id):
    return (engine._conversation_id, engine._session_id) == (conversation_id, session_id)


def _delete_selected(engine, conversation_id, session_id, selected, *, users):
    store = engine._store
    with store.atomic(immediate=True):
        conn = store.connection
        if not _binding_matches(engine, conversation_id, session_id):
            return 0, "bound session changed"
        _, rechecked, host_available = _scan(engine, conn, conversation_id, session_id, users=users)
        if not host_available:
            return 0, _HOST_UNAVAILABLE
        if not _binding_matches(engine, conversation_id, session_id):
            return 0, "bound session changed"
        if rechecked.keys() != selected.keys() or not _receipt_matches(
            conn, conversation_id, session_id, users=users, selected=rechecked,
        ):
            return 0, _SELECTION_CHANGED
        deleted = _delete_rows(conn, rechecked)
        conn.execute("DELETE FROM metadata WHERE key = ?", (_receipt_key(conversation_id),))
        return deleted, None


def _verify_rehearsal(conn, backup_path, selected):
    # Compare against the immutable pre-delete copy without loading large texts into Python.
    conn.execute("ATTACH DATABASE ? AS rehearsal_source", (backup_path.resolve().as_uri() + "?mode=ro",))
    keepers = {store_id: row["kept_store_id"] for store_id, row in selected.items()}
    invalid = conn.execute(
        f"""
        SELECT pairs.key
        FROM json_each(?) pairs
        LEFT JOIN rehearsal_source.messages d ON d.store_id = CAST(pairs.key AS INTEGER)
        LEFT JOIN main.messages kept ON kept.store_id = pairs.value
        LEFT JOIN main.messages remaining ON remaining.store_id = d.store_id
        WHERE d.store_id IS NULL OR kept.store_id IS NULL OR remaining.store_id IS NOT NULL
           OR NOT ({same_message_copy_sql('d', 'kept')})
           OR d.observed_at IS NULL OR d.observed_at IS NOT kept.observed_at
        LIMIT 1
        """,
        (json.dumps(keepers),),
    ).fetchone()
    if invalid:
        raise sqlite3.IntegrityError(f"kept row verification failed for store_id {invalid[0]}")
    if conn.execute("PRAGMA main.integrity_check").fetchall() != [("ok",)]:
        raise sqlite3.IntegrityError("rehearsal integrity_check did not return ok")


def _check_keyword_indexes(conn):
    """Each keyword index search answers from must match the stored rows (FTS5's own check against its content
    table). A stale index could hold the copy's terms but not the kept row's; deleting the copy would then lose
    the only hit. The stem index is checked only when it is ready, since search answers from it only then."""
    indexes = ["messages_fts"]
    state = conn.execute("SELECT value FROM metadata WHERE key='fts_stem_state'").fetchone()
    if state and state[0] == "ready":
        indexes.append("messages_fts_stem")
    for index in indexes:
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (index,)).fetchone():
            continue
        try:
            conn.execute(f"INSERT INTO {index}({index}, rank) VALUES('integrity-check', 1)")
        except sqlite3.DatabaseError as exc:
            raise sqlite3.IntegrityError(
                f"keyword index {index} does not match the stored rows ({exc}); run /lcm doctor repair apply first"
            ) from exc


def _rehearse(engine, backup_path, conversation_id, session_id, selected, *, users):
    with NamedTemporaryFile(dir=backup_path.parent, suffix=".rehearsal.sqlite3", delete=False) as temporary:
        rehearsal_path = Path(temporary.name)
    try:
        copyfile(backup_path, rehearsal_path)
        with closing(sqlite3.connect(rehearsal_path.as_uri(), uri=True)) as conn, conn:
            _, rechecked, host_available = _scan(engine, conn, conversation_id, session_id, users=users)
            if not host_available:
                raise sqlite3.IntegrityError(_HOST_UNAVAILABLE)
            if rechecked.keys() != selected.keys():
                raise sqlite3.IntegrityError("selection changed during backup")
            max_store_id = conn.execute("SELECT COALESCE(MAX(store_id), 0) FROM messages").fetchone()[0]
            _check_keyword_indexes(conn)
            _delete_rows(conn, rechecked)
            _verify_rehearsal(conn, backup_path, rechecked)
    finally:
        rehearsal_path.unlink()
    receipt = dict(
        ids_sha256=_selection_hash(selected), count=len(selected), users=users, session_id=session_id,
        conversation_id=conversation_id, max_store_id=max_store_id, rehearsed_at=time.time(),
        backup_path=str(backup_path), verified=True,
    )
    store = engine._store
    with store.atomic(immediate=True):
        if not _binding_matches(engine, conversation_id, session_id):
            raise sqlite3.IntegrityError("bound session changed")
        store.write_metadata_json([_receipt_key(conversation_id)], json.dumps(receipt))
    return receipt


def _read_only_uri(engine):
    return Path(engine._store.db_path).resolve().as_uri() + "?mode=ro"


def _doctor_dedupe_text(engine):
    lines = ["LCM doctor dedupe"]
    try:
        with closing(sqlite3.connect(_read_only_uri(engine), uri=True)) as conn:
            conn.execute("BEGIN")
            census = copy_census(conn)
        lines.extend(
            f"{key}: {json.dumps(value, ensure_ascii=False)}" for key, value in census.items()
        )
        lines.append("Run /lcm doctor dedupe mark to backfill copy markers.")
    except sqlite3.Error as exc:
        lines.extend(("status: error", f"error: {exc}"))
    return "\n".join(lines)


def _doctor_dedupe_mark_text(engine):
    lines = ["LCM doctor dedupe mark"]
    try:
        result = mark_copies(engine._store, time_budget_s=20)
        lines.extend(f"{key}: {json.dumps(value)}" for key, value in result.items())
        if not result["complete"]:
            lines.append("Run /lcm doctor dedupe mark again to resume.")
    except sqlite3.Error as exc:
        lines.extend(("status: error", f"error: {exc}"))
    return "\n".join(lines)


def _doctor_dedupe_delete_text(engine, *, rehearse=False, users=False):
    mode = "rehearse" if rehearse else "apply"
    title = f"LCM doctor dedupe {mode}" + (" users" if users else "")
    if not getattr(engine._config, "doctor_dedupe_apply_enabled", False):
        return f"{title}\nstatus: disabled (set LCM_DOCTOR_DEDUPE_APPLY_ENABLED=true)\ndeleted: 0"
    with engine._compaction_gate:
        if engine._compaction_closing or engine._compaction_inflight or engine._compress_owner is not None:
            return f"{title}\nstatus: compaction busy\ndeleted: 0"
        engine._claim_compress_owner(get_ident())
    try:
        return _run_dedupe_delete(engine, title, rehearse=rehearse, users=users)
    finally:
        with engine._compaction_gate:
            engine._release_compress_owner()


def _run_dedupe_delete(engine, title, *, rehearse, users):
    conversation_id, session_id = engine._conversation_id, engine._session_id
    lines = [title]
    if not conversation_id or not session_id:
        return f"{title}\nstatus: no bound conversation/session\ndeleted: 0"
    try:
        with closing(sqlite3.connect(_read_only_uri(engine), uri=True)) as conn:
            conn.execute("BEGIN")
            groups, selected, _ = _scan(engine, conn, conversation_id, session_id, users=users)
            lines.extend(groups)
            if not rehearse and not _receipt_matches(conn, conversation_id, session_id, users=users, selected=selected):
                return "\n".join([*lines, f"status: {_SELECTION_CHANGED}", "deleted: 0"])
        if not selected:
            return "\n".join([*lines, "backup_path: (none)", "deleted: 0"])
        try:
            backup = backup_database(engine)
        except (OSError, sqlite3.Error) as exc:
            backup = {"ok": False, "error": str(exc)}
        if not backup["ok"]:
            status = "rehearsal failed" if rehearse else "error"
            return "\n".join([*lines, f"status: {status}", f"error: backup failed: {backup['error']}", "deleted: 0"])
        backup_path = Path(backup["backup_path"]).resolve()
        lines.append(f"backup_path: {backup_path}")
        if rehearse:
            receipt = _rehearse(engine, backup_path, conversation_id, session_id, selected, users=users)
            lines.extend(("status: rehearsal verified", f"receipt: {json.dumps(receipt)}", "deleted: 0"))
        else:
            deleted, recheck_status = _delete_selected(engine, conversation_id, session_id, selected, users=users)
            if recheck_status:
                lines.append(f"status: {recheck_status}")
                lines.append(f"recheck_skipped: {len(selected) - deleted}")
            lines.append(f"deleted: {deleted}")
    except (OSError, sqlite3.Error) as exc:
        status = "rehearsal failed" if rehearse else "error"
        lines.extend((f"status: {status}", f"error: {exc}", "deleted: 0"))
    return "\n".join(lines)


def _doctor_dedupe_rehearse_text(engine):
    return _doctor_dedupe_delete_text(engine, rehearse=True)


def _doctor_dedupe_rehearse_users_text(engine):
    return _doctor_dedupe_delete_text(engine, rehearse=True, users=True)


def _doctor_dedupe_apply_text(engine):
    return _doctor_dedupe_delete_text(engine)


def _doctor_dedupe_apply_users_text(engine):
    return _doctor_dedupe_delete_text(engine, users=True)
