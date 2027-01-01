from __future__ import annotations

"""Immutable-first message store — the source of truth.

Every message is persisted durably in SQLite. The normal model is append-only,
with a legacy GC rewrite seam retained for tests and old stores. Automatic
compaction no longer rewrites summarized tool-result rows; old GC placeholders
retain their row identity (`store_id`) for DAG/source lookup.
"""


import hashlib
import heapq
import json
import logging
import math
import re
import secrets
import sqlite3
import threading
import time
from collections import Counter
from contextlib import AbstractContextManager, ExitStack, closing, contextmanager, nullcontext, suppress
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Collection, Dict, Iterable, List, Mapping, Optional

from .db_bootstrap import (
    owned_conversation_clause,
    select_conversation_range,
    ExternalContentFtsSpec,
    LEGACY_COVERAGE_LINE_PREFIX,
    add_column_if_missing,
    configure_connection,
    ensure_external_content_fts,
    ensure_message_stem_fts,
    ensure_message_trigram_fts, catch_up_trigrams, trigram_tail, dispatch_background_stem_backfill,
    _failed_trigrams,
    existing_sqlite_target,
    held_checkpoint,
    writer_connection,
    require_existing_db,
    mark_migration_step_complete,
    hold_store_locks,
    put_store_on_host_list,
    register_store_check_name,
    release_store_locks,
    refuse_schema_version_too_new,
    run_versioned_migrations,
)
from .config import LCMConfig
from .externalize import extract_externalized_refs
from .ingest_protection import protect_message_for_ingest, protect_messages_for_ingest
from .search_query import (
    build_snippet_with_span,
    compute_search_candidate_cap,
    compute_directness_rank_bonus_upper_bound,
    compute_directness_score,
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
    AGE_DECAY_RATE,
    should_apply_directness_rank_adjustment,
    SPACED_WORD_END, TRIGRAM_SCRIPT_RANGES, TRIGRAM_SCRIPT_RE, is_spaced_word, trigram_terms,
    widen_cyrillic_terms,
)
from .message_content import canonical_value, count_surrogates
from .message_content import normalize_content_value as _normalize_content_value
from .sqlite_session import ConnectionPolicy, TransactionOwner, open_connection
from .sqlite_util import (
    _SqliteSavepointError,
    _IngestReclassify,
    _is_ingest_busy_error,
    _run_sqlite_write_with_snapshot_retry,
    _sqlite_savepoint,
    _temporary_sqlite_busy_timeout,
)
from .head_copy import (
    _could_be_head_copy,
    _head_copy_candidate,
    _head_copy_shape_sql,
    exclude_head_copies,
    head_copies_in_list,
    is_known_head_copy,
    known_head_copy_ids,
)
from .tokens import count_message_tokens
from .tool_registry import TOOL_REGISTRY

logger = logging.getLogger(__name__)


def _canonical_message_bind(field: str, value: Any) -> Any:
    clean = canonical_value(value)
    if clean is not value:
        logger.warning("LCM message insert replaced surrogates: field=%s count=%d", field, count_surrogates(value))
    return clean

INGESTED_AT_BACKFILL_STEP = "messages_ingested_at_backfill_v1"
_INGEST_LEDGER_TABLES = (
    "ledger_meta", "occurrence_bindings", "ledger_emissions", "stamp_observations",
    "ingest_views", "lineage_marks",
)


def ledger_digest(salt: bytes, *parts) -> bytes:
    """Digest the P1b-defined identity tuple before redaction (design M4).

    Each part has a one-byte type tag and an eight-byte big-endian payload length.
    An int outside the signed 64-bit range raises OverflowError.
    """
    digest = hashlib.blake2b(key=salt, digest_size=16)
    for part in parts:
        if part is None:
            tag, payload = b"n", b""
        elif isinstance(part, bytes):
            tag, payload = b"b", part
        elif isinstance(part, str):
            tag, payload = b"s", part.encode("utf-8")
        elif isinstance(part, bool):
            raise TypeError("unsupported ledger digest part: bool")
        elif isinstance(part, int):
            tag, payload = b"i", part.to_bytes(8, "big", signed=True)
        else:
            raise TypeError(f"unsupported ledger digest part: {type(part).__name__}")
        digest.update(tag + len(payload).to_bytes(8, "big") + payload)
    return digest.digest()


_MESSAGE_ROLE_BIAS_SQL = "CASE m.role WHEN 'user' THEN 0 WHEN 'assistant' THEN 1 WHEN 'tool' THEN 2 ELSE 1 END"
# Stored answers from tools removed in v0.36.0 still rank as copies of their source rows.
_OWN_TOOL_NAMES = frozenset({*(spec.name for spec in TOOL_REGISTRY), "lcm_memory", "lcm_query_state", "lcm_retrieve"})
_OPENED_OUTPUT = "externalized_ref"  # stands in the first 40 characters of an answer that opens a saved output
_MESSAGE_TIME_COLUMNS = ("ingested_at", "observed_at", "observed_at_source")
_MESSAGE_SELECT_COLUMNS = (
    "store_id, session_id, source, role, content, tool_call_id, "
    "tool_calls, tool_name, timestamp, token_estimate, pinned, conversation_id, "
    + ", ".join(_MESSAGE_TIME_COLUMNS)
)
_MESSAGE_SELECT_COLUMN_COUNT = len(_MESSAGE_SELECT_COLUMNS.split(","))
_UNKNOWN_SOURCE = "unknown"
_EVENT_TIME_FLOOR = 946684800
_EVENT_TIME_LATE_TOLERANCE_S = 300
_EVENT_REFRESH_KEY_PREFIX = "r3a_event_refresh:"


def is_own_answer(row: Mapping[str, Any]) -> bool:
    """Whether ``row`` holds what one of LCM-X's own tools answered: a copy of what it found.

    Hermes stores the tool's name, ``mcp_<server>_<name>`` or ``mcp__<server>__<name>`` when MCP served it.
    A saved output opened with ``lcm_expand`` is no copy: the store holds its text in no other row."""
    name = row.get("tool_name") or ""
    return row.get("role", "tool") == "tool" and (
        name in _OWN_TOOL_NAMES or name.startswith("mcp_") and any(name[4:].endswith(f"_{own}") for own in _OWN_TOOL_NAMES)
    ) and _OPENED_OUTPUT not in (row.get("content") or "")[:40]


def _own_answer_sql(prefix: str = "") -> str:
    """``is_own_answer`` in SQL. The role stands before the text in a row, the name behind it: read it for tools only,
    and the text for own answers only."""
    name, names = f"{prefix}tool_name", sorted(_OWN_TOOL_NAMES)
    # Few constants on purpose: with one per tool name, three times in a statement, a search of 350,000 matches took 25 ms more.
    # The first line decides nearly every row: a search by date evaluates this for each match.
    return (f"CASE WHEN {prefix}role IS NOT 'tool' OR ifnull(instr({name}, 'lcm_'), 0) = 0 THEN 0 "
            f"WHEN instr('|{'|'.join(names)}|', '|' || {name} || '|') = 0 AND NOT ({name} GLOB 'mcp_*_lcm_*' AND EXISTS ("
            f"SELECT 1 FROM json_each('{json.dumps(names)}') own WHERE {name} GLOB 'mcp_*_' || own.value)) THEN 0 "
            f"ELSE ifnull(instr(substr({prefix}content, 1, 40), '{_OPENED_OUTPUT}'), 0) = 0 END")


def _message_event_time_trusted_sql(prefix: str = "") -> str:
    observed_at = f"{prefix}observed_at"
    return (
        f"{observed_at} IS NOT NULL AND {observed_at} >= {_EVENT_TIME_FLOOR} "
        f"AND {observed_at} <= {prefix}timestamp + {_EVENT_TIME_LATE_TOLERANCE_S}"
    )


def _message_event_time_sql(prefix: str = "", *, enabled: bool, has_observed_at: bool = True) -> str:
    timestamp = f"{prefix}timestamp"
    if not enabled or not has_observed_at:
        return timestamp
    return f"CASE WHEN {_message_event_time_trusted_sql(prefix)} THEN {prefix}observed_at ELSE {timestamp} END"


def _record_event_refresh(conn: sqlite3.Connection, session_id: str, store_id: int) -> None:
    conn.execute(
        """INSERT INTO metadata (key, value) VALUES (?, ?)
           ON CONFLICT(key) DO UPDATE SET value = MAX(
               COALESCE(CAST(metadata.value AS INTEGER), 0), CAST(excluded.value AS INTEGER)
           )""",
        (_EVENT_REFRESH_KEY_PREFIX + session_id, store_id),
    )


def ensure_event_time_index(conn: sqlite3.Connection) -> str:
    """Build or replace the optional index in the operator's write transaction."""
    ddl = f"CREATE INDEX idx_msg_session_event ON messages(session_id, {_message_event_time_sql(enabled=True)})"
    existing = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'index' AND name = 'idx_msg_session_event'"
    ).fetchone()
    if existing is not None:
        if existing[0] == ddl:
            return "present"
        conn.execute("DROP INDEX idx_msg_session_event")
    conn.execute(ddl)
    return "built"


class _HeadCopySearchNeeded(Exception):
    """Restart search with copy proofs and ranking on one SQLite snapshot."""


def _search_with_head_copy_filter(search):
    @wraps(search)
    def run(self, *args, **kwargs):
        try:
            return search(self, *args, **kwargs)
        except _HeadCopySearchNeeded as candidate:
            with self._read_snapshot():
                copies = known_head_copy_ids(self._conn, candidate.args[0])
                return search(self, *args, **kwargs, _copy_ids=copies)

    return run


def get_recall_message(store, store_id):
    row = store.get(store_id)
    return None if row and is_known_head_copy(getattr(store, "connection", None), row) else row


class _ObservedAtRows(list):
    """Lookup rows with private, non-persisted provenance from the same fetched data."""

    def __init__(self, rows, canonical_stamps):
        super().__init__(rows)
        self.canonical_stamps = canonical_stamps

    def __reduce__(self):
        return list, (list(self),)

    def __copy__(self):
        return list(self)

    def __deepcopy__(self, memo):
        from copy import deepcopy

        return deepcopy(list(self), memo)


def _matching_names_filter(names: Collection[str] | None, prefix: str) -> tuple[str, list[Any]]:
    """Restrict question ranking using the same literal FTS/LIKE name matching."""
    if names is None:
        return "", []
    clauses, args, fts = [], [], []
    for name in names:
        query = '"' + name.replace('"', '""') + '"'
        safe = sanitize_fts5_query(query)
        if requires_like_fallback(query, safe):
            for term in extract_search_terms(sanitize_like_query(query)):
                clauses.append(f"{prefix}content LIKE ? ESCAPE '\\'")
                args.append(f"%{escape_like(term)}%")
        else:
            fts.append(safe)
    if fts:
        clauses.append(f"{prefix}store_id IN (SELECT rowid FROM messages_fts WHERE messages_fts MATCH ?)")
        args.append(" OR ".join(f"({query})" for query in fts))
    return "(" + " OR ".join(clauses) + ")" if clauses else "0", args


# JSON1 rounds REALs; tagged round-trip decimals preserve the original bits.
_PACKED_SEARCH_ROW_SQL = ", ".join(["ordinal"] + [
    f"CASE WHEN typeof({name})='real' THEN json_object('_real',printf('%!.17g',{name})) ELSE {name} END"
    for name in [name.strip() for name in _MESSAGE_SELECT_COLUMNS.split(",")] + ["search_rank", "snippet"]
])


def _unpack_search_rows(packed: str) -> list[list[Any]]:
    decoded = json.loads(packed)
    decoded.sort(key=lambda row: row[0])
    return [[float(value['_real']) if isinstance(value, dict) else value for value in row[1:]]
            for row in decoded]


def _fetch_ranked_search_rows(conn: sqlite3.Connection, sql: str, args: list[Any]) -> list[list[Any]]:
    # A single SQLite result avoids reacquiring Python's GIL for every candidate.
    aggregate = f"""WITH ranked AS NOT MATERIALIZED ({sql})
        SELECT json_group_array(json_array({_PACKED_SEARCH_ROW_SQL})) FROM ranked"""
    try:
        return _unpack_search_rows(conn.execute(aggregate, args).fetchone()[0])
    except sqlite3.Error as exc:
        if getattr(exc, "sqlite_errorcode", None) not in (sqlite3.SQLITE_TOOBIG, sqlite3.SQLITE_NOMEM):
            raise
        # Only the packed value failed: retain the same ranked full-text window.
        return [list(row)[1:] for row in conn.execute(sql, args).fetchall()]


_RANK_FIRST_KEYS = 20_000  # Best-ranked ids kept before any message row is read.
_RANK_FIRST_RANGE_IDS = 100_000  # A larger range passes enough of the best ids without its own set.
# Reading a message for a question costs 6 + its pieces in looks, and one look as much as three places of a short word
# in the index. The cheaper way answers. Measured with 200,000 Chinese messages of 300 characters. Counting all places
# of a very common character takes 0.14 s there; up to 240,000 looks (0.2 s) a few of them have to be enough.
_SCAN_BASE, _WALK_PLACES, _SCAN_PAGE, _FEW_LOOKS = 6, 3, 500, 240_000
_RANK_FIRST_FEW_MATCHES = 1_000  # Up to here, finding the messages of a range can cost more than it saves.
_RANK_FIRST_RANGE_SESSIONS = 10_000  # With more sessions, finding them all costs more than the range saves.


def _written_range_sql(
    conn: sqlite3.Connection, session_id: str | None, time_from: float | None,
) -> tuple[str, list[Any]] | None:
    """Select every id that ``session_id`` and ``time_from`` can pass, from idx_msg_session_ts alone.

    A trusted event time is at most the tolerance later than the write, so no row written before that passes.
    None when neither is given, the range or the number of sessions is large, or an older store lacks the index."""
    if (session_id is None and time_from is None) or conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'index' AND name = 'idx_msg_session_ts'"
    ).fetchone() is None:
        return None
    # Without a session: one index seek per session finds them all.
    sessions = "VALUES (?)" if session_id is not None else """SELECT min(session_id) FROM messages
        UNION ALL SELECT (SELECT min(session_id) FROM messages WHERE session_id > sessions.id)
        FROM sessions WHERE sessions.id IS NOT NULL"""
    if session_id is None and conn.execute(
        f"WITH RECURSIVE sessions(id) AS ({sessions} LIMIT ?) SELECT count(id) FROM sessions",
        (_RANK_FIRST_RANGE_SESSIONS + 1,),
    ).fetchone()[0] > _RANK_FIRST_RANGE_SESSIONS:
        return None
    sql = f"""WITH RECURSIVE sessions(id) AS ({sessions})
        SELECT m.store_id FROM sessions CROSS JOIN messages m INDEXED BY idx_msg_session_ts
        WHERE m.session_id = sessions.id"""
    args: list[Any] = [] if session_id is None else [session_id]
    if time_from is not None:
        sql += " AND m.timestamp >= ?"
        args.append(time_from - _EVENT_TIME_LATE_TOLERANCE_S - 1)  # A second more: the filter's sum can round up.
    size = conn.execute(f"SELECT count(*) FROM (SELECT 1 FROM ({sql}) LIMIT ?)",
                        [*args, _RANK_FIRST_RANGE_IDS + 1]).fetchone()[0]
    return (sql, args) if size <= _RANK_FIRST_RANGE_IDS else None


@dataclass(frozen=True)
class _AskedPieces:
    """A question for ``MessageStore._best_by_pieces``."""
    pieces: list[str]  # texts to find anywhere in a message
    words: list[str]  # words and quoted phrases for the word index
    first: int  # the first and the last id
    last: int
    indexed: bool  # look into the trigram index, or read every message between the two ids
    by_places: bool  # every place of a piece counts one point; else the piece counts once, by how rare it is


def _range_ids_sql(
    conn: sqlite3.Connection, session_id: str | None, time_from: float | None, time_to: float | None, *,
    event_time: bool, fts_table: str, match: str,
) -> tuple[str, list[Any]] | None:
    """Select every id that ``session_id`` and the dates can pass, from the time indexes alone.

    ``_written_range_sql`` answers for one session, for few matches, and when ``_dated_ids_sql`` has no list."""
    if session_id is not None or (time_from is None and time_to is None):
        return _written_range_sql(conn, session_id, time_from)
    try:  # It names both indexes, so without one of them it fails before it reads anything.
        matches = conn.execute(
            f"""SELECT count(*) FROM (SELECT 1 FROM {fts_table} WHERE {fts_table} MATCH ? LIMIT ?)
                WHERE EXISTS (SELECT 1 FROM messages INDEXED BY idx_msg_conversation_observed)
                  AND EXISTS (SELECT 1 FROM messages INDEXED BY idx_msg_session_ts)""",
            (match, _RANK_FIRST_FEW_MATCHES + 1)).fetchone()[0]
    except sqlite3.OperationalError as exc:
        if not str(exc).startswith("no such index: "):
            raise
        return _written_range_sql(conn, session_id, time_from)
    if matches <= _RANK_FIRST_FEW_MATCHES:
        return _written_range_sql(conn, session_id, time_from)
    return _dated_ids_sql(conn, time_from, time_to, event_time=event_time) or _written_range_sql(conn, session_id, time_from)


def _dated_ids_sql(
    conn: sqlite3.Connection, time_from: float | None, time_to: float | None, *, event_time: bool,
    one_in: int | None = None,
) -> tuple[str, list[Any]] | None:
    """Select the id of every message between the dates, some twice and a few too many, from the time indexes alone.

    A message's date is its ``observed_at``, or its ``timestamp`` when that is missing or not trusted. So one of the
    two lies in the range. And when the ``timestamp`` counts, ``observed_at`` is not between 2000 and ``time_from``:
    it is missing, older, or later than the write. That second list stays short on the day of an import.
    The shorter one is taken. None when both are too long (with ``one_in``: for one in so many messages), there are many sessions or conversations, or an index is
    missing: the first host-stamped turn makes idx_msg_conversation_observed."""
    dates = [date for date in (time_from, time_to) if date is not None]

    def walk(name: str, column: str, index: str) -> str:
        """Every value of ``column``, one index seek each; it ends with NULL."""
        return f"""{name}(id) AS (SELECT min({column}) FROM messages INDEXED BY {index}
            UNION ALL SELECT (SELECT min({column}) FROM messages INDEXED BY {index} WHERE {column} > {name}.id)
            FROM {name} WHERE {name}.id IS NOT NULL)"""

    def between(column: str) -> str:
        return "".join(f" AND m.{column} {sign} ?" for sign, date in ((">=", time_from), ("<=", time_to)) if date is not None)

    talks = walk("talks", "conversation_id", "idx_msg_conversation_observed")
    sessions = walk("sessions", "session_id", "idx_msg_session_ts")
    # IS: the NULL at the end of the walk stands for the messages without a conversation.
    sent = """SELECT m.store_id FROM talks CROSS JOIN messages m INDEXED BY idx_msg_conversation_observed
        WHERE m.conversation_id IS talks.id"""
    lists: list[tuple[str, list[Any]]] = [(
        f"""WITH RECURSIVE {talks}, {sessions} {sent}{between("observed_at")}
            UNION ALL SELECT m.store_id FROM sessions CROSS JOIN messages m INDEXED BY idx_msg_session_ts
            WHERE m.session_id = sessions.id{between("timestamp")}""", [*dates, *dates])]
    if event_time and time_from is not None:
        lists.append((
            f"""WITH RECURSIVE {talks} {sent} AND m.observed_at IS NULL
                UNION ALL {sent} AND m.observed_at < {_EVENT_TIME_FLOOR} UNION ALL {sent} AND m.observed_at >= ?""", [time_from]))
    try:
        walked = max(conn.execute(
            f"""WITH RECURSIVE {talks}, {sessions} SELECT (SELECT count(id) FROM (SELECT id FROM talks LIMIT ?)),
            (SELECT count(id) FROM (SELECT id FROM sessions LIMIT ?))""", [_RANK_FIRST_RANGE_SESSIONS + 1] * 2).fetchone())
    except sqlite3.OperationalError as exc:
        if not str(exc).startswith("no such index: "):
            raise
        return None
    best, longest = None, _RANK_FIRST_RANGE_IDS
    if one_in is not None:  # Most messages stand in the first list twice.
        longest = min(longest, 2 * (conn.execute("SELECT max(store_id) FROM messages").fetchone()[0] or 0) // one_in)
    for sql, args in lists if walked <= _RANK_FIRST_RANGE_SESSIONS else ():
        size = conn.execute(f"SELECT count(*) FROM (SELECT 1 FROM ({sql}) LIMIT ?)", [*args, longest + 1]).fetchone()[0]
        if size <= longest:
            best, longest = (sql, args), size - 1
    return best


def _fetch_rank_first_rows(
    conn: sqlite3.Connection, *, fts_table: str, match: str, session_id: str | None, time_from: float | None,
    time_to: float | None, event_time: bool, filters: list[str], filter_args: list[Any], page_sql: str,
    limit: int, fetch_limit: int, max_rank_bonus: float, own_sql: str,
) -> list[list[Any]] | None:
    """Rank a relevance search inside the words index, and read message rows only for the best ids.

    ``cut`` is the rank of the ``limit``-th best id that passes the filters, plus the largest directness bonus:
    no row ranked behind it can reach the answer. Returns every row up to ``cut``, or None when they are not
    proven complete: they fill ``fetch_limit``, or the kept ids end before ``cut`` (ties included).
    Rows that ``own_sql`` matches do not count for ``cut`` and come along only when it takes every other row.
    One statement, so ranks, filters and texts come from one snapshot."""
    where = " AND ".join(filters) or "1"
    try:
        written = _range_ids_sql(conn, session_id, time_from, time_to, event_time=event_time, fts_table=fts_table, match=match)
        written_sql, written_args = written or ("SELECT NULL AS store_id", [])
        # The bounds let FTS5 seek; ``+`` keeps the exact set and the order out of its own query plan.
        in_range = "" if written is None else """
                  AND fts.rowid >= (SELECT min(store_id) FROM written) AND fts.rowid <= (SELECT max(store_id) FROM written)
                  AND +fts.rowid IN (SELECT store_id FROM written)"""
        packed = conn.execute(
            f"""WITH written AS MATERIALIZED ({written_sql}), best AS MATERIALIZED (
                SELECT fts.rowid AS id, fts.rank AS score FROM {fts_table} fts
                WHERE {fts_table} MATCH ?{in_range}
                ORDER BY +fts.rank LIMIT {_RANK_FIRST_KEYS}
            ), kept AS MATERIALIZED (
                SELECT count(*) < {_RANK_FIRST_KEYS} AS all_matches, max(score) AS last_score FROM best
            ), cut AS MATERIALIZED (
                SELECT CASE WHEN count(*) = ? THEN max(score) + ? WHEN (SELECT all_matches FROM kept) THEN 9e999 END AS score
                FROM (SELECT best.score AS score FROM best CROSS JOIN messages m WHERE m.store_id = best.id AND {where} AND NOT {own_sql} LIMIT ?)
            ), ranked_keys AS MATERIALIZED (
                SELECT best.id AS key_id, best.score AS search_rank,
                       m.timestamp AS key_timestamp, {_MESSAGE_ROLE_BIAS_SQL} AS key_role, {own_sql} AS key_own
                FROM best CROSS JOIN messages m
                WHERE best.score <= (SELECT score FROM cut) AND m.store_id = best.id AND {where}
                  AND ((SELECT score FROM cut) = 9e999 OR NOT {own_sql}) LIMIT ?
            ), ranked AS NOT MATERIALIZED (WITH {page_sql})
            SELECT CASE WHEN (SELECT count(*) FROM ranked_keys) < ?
                         AND (SELECT all_matches OR last_score > (SELECT score FROM cut) FROM kept)
                   THEN (SELECT json_group_array(json_array({_PACKED_SEARCH_ROW_SQL})) FROM ranked) END""",
            [*written_args, match, limit, max_rank_bonus, *filter_args, limit, *filter_args, fetch_limit, match, fetch_limit],
        ).fetchone()[0]
    except sqlite3.Error as exc:
        if getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_INTERRUPT:
            raise
        # The full statement answers, or meets the same error itself.
        logger.warning("Rank-first word search failed, running the full statement: %s", exc)
        return None
    return None if packed is None else _unpack_search_rows(packed)


def _legacy_blank_source_clause(column: str) -> str:
    # SQLite TRIM() only strips spaces unless given an explicit character set.
    # Match Python's write-time `str.strip()` behavior for common ASCII whitespace
    # so legacy tabs/newlines do not become a fake attributed source bucket.
    whitespace_chars = "char(9) || char(10) || char(11) || char(12) || char(13) || char(32)"
    return f"({column} IS NULL OR TRIM({column}, {whitespace_chars}) = '')"


def _normalize_source_value(source: str | None) -> str:
    normalized = (source or "").strip()
    return normalized or _UNKNOWN_SOURCE


def _normalize_conversation_id_value(conversation_id: str | None) -> str:
    return (conversation_id or "").strip()


def _normalize_observed_at(value: Any) -> float | None:
    """Return a trustworthy host/source timestamp without inventing one.

    Numeric Unix seconds and timezone-aware ISO-8601 strings are accepted.
    Naive wall-clock strings, booleans, non-finite values, and non-positive
    values are rejected so LCM write time is never silently relabelled as
    source observation time.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        observed_at = float(value)
    elif isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
        try:
            observed_at = float(raw)
        except ValueError:
            try:
                parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            except ValueError:
                return None
            if parsed.tzinfo is None or parsed.utcoffset() is None:
                return None
            observed_at = parsed.timestamp()
    else:
        return None
    if not math.isfinite(observed_at) or observed_at <= 0:
        return None
    try:
        datetime.fromtimestamp(observed_at, tz=timezone.utc)
    except (OSError, OverflowError, ValueError):
        return None
    return observed_at


def _source_filter_clause(column: str, source: str | None) -> tuple[str | None, list[str]]:
    normalized = _normalize_source_value(source) if source is not None else ""
    if not normalized:
        return None, []
    if normalized == _UNKNOWN_SOURCE:
        return f"({column} = ? OR {_legacy_blank_source_clause(column)})", [_UNKNOWN_SOURCE]
    return f"{column} = ?", [normalized]


def _conversation_filter_clause(column: str, conversation_id: str | None) -> tuple[str | None, list[str]]:
    normalized = _normalize_conversation_id_value(conversation_id)
    if not normalized:
        return None, []
    return f"{column} = ?", [normalized]


def _message_role_bias(role: str | None) -> float:
    if role == "user":
        return 0.0
    if role == "assistant":
        return 1.0
    if role == "tool":
        return 2.0
    return 1.0


def _message_directness_score(role: str | None, content: str | None, terms: List[str], phrases: List[str] | None = None) -> float:
    score = compute_directness_score(content or "", terms, phrases)
    if role == "tool":
        stripped = (content or "").lstrip()
        if stripped.startswith("{") or stripped.startswith("["):
            score -= 4.0
    return score


def _build_search_order_by(
    sort: str | None,
    timestamp_expr: str,
    role_penalty_expr: str | None = None,
) -> str:
    normalized = normalize_search_sort(sort)
    order_parts: list[str] = []
    if normalized == "relevance":
        if role_penalty_expr:
            order_parts.extend(["rank ASC", f"{role_penalty_expr} ASC", f"{timestamp_expr} DESC"])
        else:
            order_parts.extend(["rank ASC", f"{timestamp_expr} DESC"])
        return ", ".join(order_parts)
    if normalized == "hybrid":
        blended = f"(rank / (1 + (MAX(0.0, ((strftime('%s','now') - {timestamp_expr}) / 3600.0)) * {AGE_DECAY_RATE})))"
        if role_penalty_expr:
            order_parts.extend([f"{blended} ASC", f"{role_penalty_expr} ASC", f"{timestamp_expr} DESC"])
        else:
            order_parts.extend([f"{blended} ASC", f"{timestamp_expr} DESC"])
        return ", ".join(order_parts)
    order_parts.append(f"{timestamp_expr} DESC")
    if role_penalty_expr:
        order_parts.append(f"{role_penalty_expr} ASC")
    order_parts.append("rank ASC")
    return ", ".join(order_parts)


def _fallback_result_sort_key(result: Dict[str, Any], sort: str | None) -> tuple[float, float, float, float]:
    normalized = normalize_search_sort(sort)
    score = float(result.get("_fallback_score") or 0.0)
    directness = float(result.get("_directness_score") or 0.0)
    timestamp = float(result.get("timestamp") or 0.0)
    role_bias = _message_role_bias(result.get("role"))

    if normalized == "relevance":
        return (-score, -directness, role_bias, -timestamp)
    if normalized == "hybrid":
        age_hours = max(0.0, (time.time() - timestamp) / 3600.0)
        blended = score / (1 + (age_hours * AGE_DECAY_RATE))
        return (-blended, -directness, role_bias, -timestamp)
    return (-timestamp, role_bias, -score, -directness)


def _fts_result_sort_key(result: Dict[str, Any], sort: str | None) -> tuple[float, float, float, float]:
    normalized = normalize_search_sort(sort)
    rank = result.get("search_rank")
    rank_value = float(rank) if rank is not None else float("inf")
    directness = float(result.get("_directness_score") or 0.0)
    timestamp = float(result.get("timestamp") or 0.0)
    role_bias = _message_role_bias(result.get("role"))

    if normalized == "relevance":
        return (rank_value, -directness, role_bias, -timestamp)
    if normalized == "hybrid":
        age_hours = max(0.0, (time.time() - timestamp) / 3600.0)
        blended = rank_value / (1 + (age_hours * AGE_DECAY_RATE)) if rank is not None else float("inf")
        return (blended, -directness, role_bias, -timestamp)
    return (-timestamp, role_bias, rank_value, 0.0)


def _fts_primary_value(result: Dict[str, Any], sort: str | None) -> float:
    normalized = normalize_search_sort(sort)
    rank = result.get("search_rank")
    rank_value = float(rank) if rank is not None else float("inf")
    if normalized == "hybrid":
        timestamp = float(result.get("timestamp") or 0.0)
        age_hours = max(0.0, (time.time() - timestamp) / 3600.0)
        return rank_value / (1 + (age_hours * AGE_DECAY_RATE)) if rank is not None else float("inf")
    return rank_value


def build_message_fts_spec() -> ExternalContentFtsSpec:
    return ExternalContentFtsSpec(
        table_name="messages_fts",
        content_table="messages",
        content_rowid="store_id",
        indexed_column="content",
        trigger_sqls=(
            """
            CREATE TRIGGER IF NOT EXISTS msg_fts_insert
                AFTER INSERT ON messages BEGIN
                INSERT INTO messages_fts(rowid, content)
                    VALUES (new.store_id, new.content);
            END;
            """,
            """
            CREATE TRIGGER IF NOT EXISTS msg_fts_delete
                AFTER DELETE ON messages BEGIN
                INSERT INTO messages_fts(messages_fts, rowid, content)
                    VALUES('delete', old.store_id, old.content);
            END;
            """,
            """
            CREATE TRIGGER IF NOT EXISTS msg_fts_update
                AFTER UPDATE OF content ON messages BEGIN
                INSERT INTO messages_fts(messages_fts, rowid, content)
                    VALUES('delete', old.store_id, old.content);
                INSERT INTO messages_fts(rowid, content)
                    VALUES (new.store_id, new.content);
            END;
            """,
        ),
    )


def build_message_stem_fts_spec() -> ExternalContentFtsSpec:
    return ExternalContentFtsSpec(
        table_name="messages_fts_stem", content_table="messages",
        content_rowid="store_id", indexed_column="content", tokenize="porter unicode61",
        trigger_sqls=(
            """CREATE TRIGGER IF NOT EXISTS msg_fts_stem_insert AFTER INSERT ON messages BEGIN
                INSERT INTO messages_fts_stem(rowid, content) VALUES(new.store_id, new.content);
            END;""",
            """CREATE TRIGGER IF NOT EXISTS msg_fts_stem_delete AFTER DELETE ON messages BEGIN
                INSERT INTO messages_fts_stem(messages_fts_stem, rowid, content)
                SELECT 'delete', old.store_id, old.content
                WHERE EXISTS (SELECT 1 FROM messages_fts_stem_docsize WHERE id=old.store_id);
            END;""",
            """CREATE TRIGGER IF NOT EXISTS msg_fts_stem_update AFTER UPDATE OF content ON messages BEGIN
                INSERT INTO messages_fts_stem(messages_fts_stem, rowid, content)
                SELECT 'delete', old.store_id, old.content
                WHERE EXISTS (SELECT 1 FROM messages_fts_stem_docsize WHERE id=old.store_id);
                INSERT INTO messages_fts_stem(rowid, content) VALUES(new.store_id, new.content);
            END;""",
        ),
    )


def build_message_trigram_fts_spec(write_lock=None) -> ExternalContentFtsSpec:
    """Pad by two spaces so even the last character begins a searchable piece."""
    script = f"GLOB '*[{TRIGRAM_SCRIPT_RANGES}]*'"
    return ExternalContentFtsSpec(
        table_name="messages_fts_tri", content_table="messages_tri_text",
        content_rowid="store_id", indexed_column="content", tokenize="trigram",
        state_key="fts_tri", partial=True, write_lock=write_lock,
        setup_sql="CREATE VIEW IF NOT EXISTS messages_tri_text AS "
                  f"SELECT store_id, content || '  ' AS content FROM messages WHERE content {script}",
        trigger_sqls=(),  # No reader or other writer depends on a trigram tokenizer.
    )


def delete_message_relations(conn: sqlite3.Connection, rows_sql: str, args: tuple = ()) -> None:
    """#436 T7: the ``message_relations`` of rows about to be deleted (``rows_sql`` selects their
    store_ids) go with them, on the caller's connection and transaction: a store_id reused after the
    delete must never inherit a stale relation."""
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'message_relations'").fetchone():
        conn.execute(
            f"DELETE FROM message_relations WHERE store_id IN ({rows_sql}) OR related_store_id IN ({rows_sql})",
            (*args, *args),
        )


def delete_host_uid_bindings(conn: sqlite3.Connection, rows_sql: str, args: tuple = ()) -> None:
    """#836: the ``host_uid_bindings`` of rows about to be deleted go with them, on the caller's connection and
    transaction (an error rolls back with the delete): a reused store_id never inherits a stale uid binding.
    The side table is created lazily; when it is absent there is nothing to purge and it is not created."""
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'host_uid_bindings'").fetchone():
        conn.execute(f"DELETE FROM host_uid_bindings WHERE store_id IN ({rows_sql})", args)


MESSAGE_COPY_TABLE = "lcm_message_copy"


def ensure_message_copy_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        f"CREATE TABLE IF NOT EXISTS {MESSAGE_COPY_TABLE} ("
        "store_id INTEGER PRIMARY KEY, content_hash TEXT NOT NULL, copy_key TEXT NOT NULL, copy_of INTEGER, "
        "marked_at REAL NOT NULL)"
    )
    conn.execute(
        f"CREATE INDEX IF NOT EXISTS idx_lcm_message_copy_hash ON {MESSAGE_COPY_TABLE}(content_hash, store_id)"
    )
    # Kept-row lookup while marking: one entry per copy key, however often the same text repeats elsewhere.
    conn.execute(
        f"CREATE INDEX IF NOT EXISTS idx_lcm_message_copy_key ON {MESSAGE_COPY_TABLE}(copy_key, store_id) "
        "WHERE copy_of IS NULL"
    )
    # Reverse lookup: the copies of a kept row (recall shows "N more occurrences, latest at T").
    conn.execute(
        f"CREATE INDEX IF NOT EXISTS idx_lcm_message_copy_of ON {MESSAGE_COPY_TABLE}(copy_of, store_id) "
        "WHERE copy_of IS NOT NULL"
    )


def delete_message_copy_marks(conn: sqlite3.Connection, rows_sql: str, args: tuple = ()) -> None:
    """Markers of rows about to be deleted go with them (and markers pointing at them), on the caller's
    transaction. The table is created lazily; when it is absent there is nothing to purge."""
    if message_copy_table_exists(conn):
        conn.execute(
            f"DELETE FROM {MESSAGE_COPY_TABLE} WHERE store_id IN ({rows_sql}) OR copy_of IN ({rows_sql})",
            (*args, *args),
        )


def message_copy_table_exists(conn: sqlite3.Connection) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (MESSAGE_COPY_TABLE,)
    ).fetchone() is not None


def equal_message_content_sql(left: str, right: str) -> str:
    """Compare the stored fields that contribute to a message's content hash."""
    return " AND ".join(
        f"{left}.{column} IS {right}.{column}"
        for column in ("role", "content", "tool_call_id", "tool_calls", "tool_name")
    )


def same_message_copy_sql(left: str, right: str) -> str:
    """Same session, conversation, source and sender, and byte-equal content fields."""
    return (
        f"{left}.session_id = {right}.session_id AND {left}.conversation_id IS {right}.conversation_id "
        f"AND {left}.source IS {right}.source AND {left}.sender_id IS {right}.sender_id "
        f"AND {left}.sender_source IS {right}.sender_source AND {equal_message_content_sql(left, right)}"
    )


def _hidden_copy_clause(conn, alias, time_from, time_to, *, event_time_dates, canonical_filter="", canonical_args=(),
                        same_observed_at=False, has_observed_at=True):
    if (same_observed_at and not has_observed_at) or not message_copy_table_exists(conn):
        return "", []
    where = [
        f"c.store_id = {alias}.store_id", "c.copy_of IS NOT NULL", f"k.store_id < {alias}.store_id",
        same_message_copy_sql("k", alias),
    ]
    args = []
    if same_observed_at:
        # Only a copy with the same known host time as its kept row (issue 1681's rule); NULL never matches.
        where.append(f"k.observed_at = {alias}.observed_at")
    if time_from is not None:
        where.append(f"{_message_event_time_sql('k.', enabled=event_time_dates, has_observed_at=has_observed_at)} >= ?")
        args.append(time_from)
    if time_to is not None:
        where.append(f"{_message_event_time_sql('k.', enabled=event_time_dates, has_observed_at=has_observed_at)} <= ?")
        args.append(time_to)
    if canonical_filter:
        where.append(canonical_filter)
        args.extend(canonical_args)
    return (
        f"NOT EXISTS (SELECT 1 FROM {MESSAGE_COPY_TABLE} c JOIN messages k ON k.store_id = c.copy_of "
        f"WHERE {' AND '.join(where)})",
        args,
    )


def hidden_copy_clause(
    conn: sqlite3.Connection, alias: str = "m", time_from=None, time_to=None, *,
    canonical_filter: str = "", canonical_args=(), same_observed_at: bool = False,
    has_observed_at: bool = True, event_time_dates: bool = True,
) -> tuple[str, list]:
    """Keep candidate rows unless an earlier, byte-equal canonical is in scope.

    ``canonical_filter`` re-applies, on alias ``k``, any predicate equal content does not
    guarantee (an FTS ``MATCH``: the index can lack the canonical). This works per candidate:
    under recency sorts or a limit the older canonical can still rank off the page, so an arm
    that turns hiding on must measure page-level reach (#3259)."""
    return _hidden_copy_clause(conn, alias, time_from, time_to, canonical_filter=canonical_filter,
                               canonical_args=canonical_args, same_observed_at=same_observed_at,
                               has_observed_at=has_observed_at, event_time_dates=event_time_dates)


def delete_ingest_ledger_rows(conn: sqlite3.Connection, rows_sql: str, args: tuple = ()) -> None:
    """Join the caller's forget/purge transaction; never create absent ledger tables.

    Bindings are kept forever except explicit forget/purge of user data.
    Marks stay: a lower actual maximum must never be mistaken for rollback.
    """
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='occurrence_bindings'").fetchone():
        return
    lineages = {row[0] for row in conn.execute(
        f"SELECT DISTINCT lineage FROM occurrence_bindings WHERE store_id IN ({rows_sql})", args)}
    emission_match = (
        "(json_valid(source_store_ids) AND EXISTS (SELECT 1 FROM json_each("
        "CASE WHEN json_valid(source_store_ids) THEN source_store_ids ELSE '[]' END) "
        f"WHERE CAST(value AS INTEGER) IN ({rows_sql}))) OR "
        f"next_occ_id IN (SELECT occ_id FROM occurrence_bindings WHERE store_id IN ({rows_sql})) OR "
        f"recovered_store_id IN ({rows_sql})"
    )
    lineages.update(row[0] for row in conn.execute(
        f"SELECT DISTINCT lineage FROM ledger_emissions WHERE {emission_match}", args * 3))
    conn.execute(f"DELETE FROM ledger_emissions WHERE {emission_match}", args * 3)
    conn.execute("DELETE FROM stamp_observations WHERE occ_id IN "
                 f"(SELECT occ_id FROM occurrence_bindings WHERE store_id IN ({rows_sql}))", args)
    conn.execute(f"DELETE FROM occurrence_bindings WHERE store_id IN ({rows_sql})", args)
    conn.executemany("DELETE FROM ingest_views WHERE lineage=?", ((lineage,) for lineage in lineages))


def delete_chunk_inflight(conn: sqlite3.Connection, rows_sql: str, args: tuple = ()) -> None:
    if conn.execute("SELECT 1 FROM sqlite_master WHERE name='lcm_embedding_backfill_inflight'").fetchone():
        conn.execute(
            "DELETE FROM lcm_embedding_backfill_inflight WHERE instr(embedded_id, ':') > 0 "
            f"AND CAST(substr(embedded_id, 1, instr(embedded_id, ':') - 1) AS INTEGER) IN ({rows_sql})", args,
        )


def delete_session_lineage(conn: sqlite3.Connection, sessions_sql: str, args: tuple = ()) -> None:
    """#1931: a deleted session's own parent link goes with its messages (``sessions_sql`` selects the session
    ids), on the caller's transaction. The links of its children stay, so a child id still works on its own."""
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'session_lineage'").fetchone():
        conn.execute(f"DELETE FROM session_lineage WHERE child_session_id IN ({sessions_sql})", args)


# Session-scoped tables owned outside core (the Claude Code capture ledger, docs/claude-code-adapter.md)
# register a purge here. Both session delete paths (``delete_session_messages`` and the doctor clean
# apply) run every registered purge on their own transaction, with the connection, a query that
# selects the deleted session ids, and its arguments. Core never imports a registering module.
_SESSION_PURGES: dict[str, Callable[[sqlite3.Connection, str, tuple], None]] = {}


def register_session_purge(name: str, purge: Callable[[sqlite3.Connection, str, tuple], None]) -> None:
    _SESSION_PURGES[name] = purge  # keyed by name: a reloaded module replaces its purge


_DELETED_WORDS = "deleted_words_pending"


@contextmanager
def session_deletion(store):
    """Keep row scrubbing inside the owner's transaction. Merge search segments only after it commits."""
    with store._write_lock:
        conn = store.connection
        previous = conn.execute("PRAGMA main.secure_delete").fetchone()[0]
        try:
            conn.execute("PRAGMA main.secure_delete=ON")
            # A caller may catch a failed deletion inside its own atomic block. It must never
            # commit blank text in place of a message that the DELETE failed to remove.
            nested = TransactionOwner.owns_connection(conn)
            isolate = _sqlite_savepoint(conn, abort_on_cleanup_failure=True) if nested else nullcontext()
            with store.atomic(immediate=True), isolate:
                yield
                if getattr(store, "_trigram_usable", False):
                    _delete_trigrams(conn)
                if (conn.execute("PRAGMA database_list").fetchone()[2]
                        and _records_has_table(conn, "metadata") and _records_has_table(conn, "messages_fts")):
                    # A second deletion during a merge must keep its own retry. No session text in this marker.
                    conn.execute("INSERT OR REPLACE INTO metadata(key,value) VALUES(?,?)",
                                 (_DELETED_WORDS, secrets.token_hex(16)))
        finally:
            conn.execute("PRAGMA main.secure_delete=" + ("FAST" if previous == 2 else str(previous)))


def delete_message_rows(conn, predicate, args=()):
    # SQLite 3.45.1 can move rows through the free area of a live leaf while rebalancing, even with
    # secure_delete. Blank their text at the same byte lengths before any row leaves the tree. The
    # original text reaches the index triggers and the records purge has already captured its owners.
    columns = {row[1] for row in conn.execute("PRAGMA table_info(messages)")}
    # Keep the exact row ids for both statements. Blanking the owner invalidates the session predicate.
    ids = conn.execute(f"SELECT json_group_array(store_id) FROM messages WHERE {predicate}", args).fetchone()[0]
    predicate, args = "store_id IN (SELECT value FROM json_each(?))", (ids,)
    fields = ("session_id", "conversation_id", "content", "tool_calls", "tool_call_id",
              "tool_name", "sender_id", "sender_source")
    blank = ", ".join(f"{key}=CAST(zeroblob(length(CAST({key} AS BLOB))) AS TEXT)"
                      for key in fields if key in columns)
    if blank:
        blanked = conn.execute(f"UPDATE messages SET {blank} WHERE {predicate}", args).rowcount
    cur = conn.execute(f"DELETE FROM messages WHERE {predicate}", args)
    if _records_has_table(conn, "lcm_chunk_meta"):
        gone = "SELECT chunk_id,identity_hash FROM lcm_chunk_meta WHERE store_id NOT IN (SELECT store_id FROM messages)"
        for table in ("lcm_chunk_vectors", "lcm_chunk_binary", "lcm_chunk_meta"):
            if _records_has_table(conn, table):
                conn.execute(f"DELETE FROM {table} WHERE (chunk_id,identity_hash) IN ({gone})")
        conn.execute("UPDATE lcm_embedding_profile SET data_version=data_version+1")
    if blank and blanked != cur.rowcount:
        raise sqlite3.IntegrityError("incomplete session deletion")
    return cur


def _delete_trigrams(conn):
    # The normal queue is connection-local. Losing it between commits would leave orphaned postings.
    deleted = "SELECT id FROM tri_changes WHERE NOT EXISTS (SELECT 1 FROM messages WHERE store_id=id)"
    if not conn.execute(deleted + " LIMIT 1").fetchone():
        return
    # SQLite 3.45.1 reports a malformed external index after secure-delete of its last trigram row.
    # Use ordinary delete records here and merge them like the other indexes. Restore the writer option.
    conn.execute("INSERT INTO messages_fts_tri(messages_fts_tri, rank) VALUES('secure-delete',0)")
    conn.execute(f"""INSERT INTO messages_fts_tri(messages_fts_tri,rowid,content)
        SELECT 'delete', id, prior || '  ' FROM tri_changes WHERE id IN ({deleted})
        AND id IN (SELECT id FROM messages_fts_tri_docsize)""")
    conn.execute(f"DELETE FROM tri_changes WHERE id IN ({deleted})")
    conn.execute("INSERT INTO messages_fts_tri(messages_fts_tri, rank) VALUES('secure-delete',1)")


def _finish_deleted_words(path):
    """No changes to the ordinary FTS5 file format, including on rollback to an older reader."""
    database, uri = existing_sqlite_target(path)
    with closing(writer_connection(database, uri=uri, timeout=0.05, isolation_level="IMMEDIATE")) as conn:
        marker = conn.execute("SELECT value FROM metadata WHERE key=?", (_DELETED_WORDS,)).fetchone()
        if not marker:
            return
        conn.execute("PRAGMA main.secure_delete=ON")
        for name in ("messages_fts", "messages_fts_stem", "nodes_fts", "messages_fts_tri"):
            if not _records_has_table(conn, name):
                continue
            # FTS5 incremental optimize. The negative first chunk includes every existing segment.
            # Give another writer time to acquire the lock between chunks, even with SQLite's busy backoff.
            pages = -16
            while True:
                before = conn.total_changes
                with conn:
                    conn.execute(f"INSERT INTO {name}({name},rank) VALUES('merge',?)", (pages,))
                if conn.total_changes - before < 2:
                    break
                pages = 16
                time.sleep(0.002)
        # On SQLite with the WAL-reset bug only a guarded PASSIVE checkpoint is safe. Recycle the
        # copied frames with the next write, just as _flush_trigrams does. A pinned reader defers cleanup.
        if not held_checkpoint(conn, wait=0, mode="TRUNCATE"):
            logger.warning("LCM deletion committed. A busy journal needs cleanup on the next open.")
            return
        conn.execute("PRAGMA journal_size_limit=0")
        with conn:
            conn.execute("DELETE FROM metadata WHERE key=? AND value=?", (_DELETED_WORDS, marker[0]))
        held_checkpoint(conn, wait=0, mode="TRUNCATE")


def _resume_deleted_words(conn):
    try:
        if not _records_has_table(conn, "metadata") or not conn.execute(
                "SELECT 1 FROM metadata WHERE key=?", (_DELETED_WORDS,)).fetchone():
            return
        path = conn.execute("PRAGMA database_list").fetchone()[2]
        if path and not conn.in_transaction:
            _finish_deleted_words(path)
            # On SQLite 3.45.1 integrity_check reads stale segment data after a merge on another
            # connection until FTS5 sees the new data version through its normal query path.
            for name in ("messages_fts", "messages_fts_stem", "nodes_fts", "messages_fts_tri"):
                if _records_has_table(conn, name):
                    conn.execute(f"SELECT rowid FROM {name} WHERE {name} MATCH 'x' LIMIT 1").fetchone()
    except (sqlite3.Error, OSError) as exc:
        logger.warning("LCM deletion committed. Word cleanup deferred (%s).", type(exc).__name__)


def session_purges_committed(conn: sqlite3.Connection, *, doctor=False) -> None:
    """Both delete paths call this once the deletion is stored: only now does no other process see the rows any more.
    A purge with something left to do then has it as its ``after_commit``."""
    if TransactionOwner.owns_connection(conn):
        owner = next(item for item in TransactionOwner._active_owners.get() if item.owns(conn))
        owner.on_commit.append(lambda: session_purges_committed(conn))
        return
    for name, purge in tuple(_SESSION_PURGES.items()):
        if doctor and name == "prepared_summaries":
            continue
        getattr(purge, "after_commit", lambda _conn: None)(conn)
    _resume_deleted_words(conn)


def run_session_purges(
    conn: sqlite3.Connection, sessions_sql: str, args: tuple = (), *, preserve_summary_nodes: bool = False, doctor=False
) -> None:
    if not preserve_summary_nodes and _records_has_table(conn, "lcm_rollups"):
        # Invalidating a rollup alone leaves its full text in the live row.
        if _records_has_table(conn, "lcm_rollup_sources"):
            conn.execute("DELETE FROM lcm_rollup_sources WHERE rollup_id IN "
                         f"(SELECT rollup_id FROM lcm_rollups WHERE scope IN ({sessions_sql}))", args)
        conn.execute(f"DELETE FROM lcm_rollups WHERE scope IN ({sessions_sql})", args)
    for name, purge in tuple(_SESSION_PURGES.items()):
        # Doctor deletes coverage with each node and checks prepared pieces against the surviving rows.
        if doctor and name in ("legacy_coverage_line", "prepared_summaries"):
            continue
        if preserve_summary_nodes and name == "legacy_coverage_line":
            continue
        purge(conn, sessions_sql, args)


def _purge_legacy_coverage(conn, sessions_sql, args):
    schema = "SELECT 1 FROM sqlite_master WHERE type='table' AND name IN ('metadata', 'summary_nodes')"
    if len(conn.execute(schema).fetchall()) == 2:
        conn.execute(
            "DELETE FROM metadata WHERE key IN ("
            f"SELECT ? || node_id FROM summary_nodes WHERE session_id IN ({sessions_sql}))",
            (LEGACY_COVERAGE_LINE_PREFIX, *args),
        )


register_session_purge("legacy_coverage_line", _purge_legacy_coverage)


def _database_identity(path: Path, store: object) -> str:
    """#719: the file a store opens, however its path was spelled; ``:memory:`` is one per store."""
    if str(path) == ":memory:":
        return f":memory:{id(store)}"
    try:
        return str(path.resolve())
    except (OSError, RuntimeError, ValueError):  # unresolvable: keep the spelled path
        return str(path)


# Records format 1; oldest reader v0.30.2; no planned removal. Canonical DDL is unchanged.
_RECORDS_TABLES: dict[str, tuple[str, dict[str, str]]] = {}
RECORDS_PURGE_BUSY_MS = 50  # Each purge intent/completion has its own bounded SQLite wait.


class RecordsFormatError(ValueError):
    def __init__(self, version):
        self.version = version
        super().__init__(f"records: refused format {version}")


def records_path(db_path) -> Path | None:
    """Bind from MessageStore.db_identity when available; never re-resolve a bound object."""
    identity = str(getattr(db_path, "db_identity", db_path))
    if identity.startswith(":memory:"):
        return None
    canonical = Path(identity) if hasattr(db_path, "db_identity") else Path(identity).resolve()
    return Path(str(canonical) + ".records")


def register_records_table(name: str, ddl: str, owner_columns: dict[str, str]) -> None:
    """Map record columns to messages columns: first store_id, then occurrence evidence.

    Writers must include immutable occurrence evidence (e.g. timestamp AND ingested_at),
    not merely a session or equal text. Scope always comes from the current owner.
    This registry is process-local; every reader loads the owning writer's registration.
    """
    columns = dict(owner_columns)
    for identifier in (name, *columns, *columns.values()):
        if not identifier.isidentifier() or not identifier.isascii():
            raise ValueError("invalid records identifier")
    if name.startswith("_records_") or len(columns) < 2 or next(iter(columns.values())) != "store_id":
        raise ValueError("records require owner id and occurrence evidence")
    if {"session_id", "conversation_id"} & set(columns.values()):
        raise ValueError("scope is not occurrence evidence")
    _RECORDS_TABLES[name] = (ddl, columns)


def ensure_records_format(conn: sqlite3.Connection) -> None:
    """Check BEFORE any mutation, including journal mode or registered table DDL."""
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if version not in (0, 1):
        raise RecordsFormatError(version)
    conn.execute("BEGIN IMMEDIATE")
    try:
        # Recheck under the writer reservation: another process may have upgraded
        # between the initial read and acquiring this lock.
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        if version not in (0, 1):
            raise RecordsFormatError(version)
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.execute("CREATE TABLE IF NOT EXISTS _records_purge_intents ("
                     "token TEXT, table_name TEXT, owner_id INTEGER, evidence TEXT, "
                     "PRIMARY KEY(token, table_name, owner_id))")
        conn.execute("PRAGMA user_version=1")
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


def _records_ro(path):
    conn = sqlite3.connect(Path(path).as_uri() + "?mode=ro", uri=True, timeout=0)
    conn.row_factory = sqlite3.Row
    return conn


def _recover_records_journal(path):
    # A read-only handle cannot roll back a crashed writer's hot journal.
    # Never create a missing file or checkpoint a newer format's WAL.
    if Path(str(path) + '-journal').exists() and not Path(str(path) + '-wal').exists():
        with closing(sqlite3.connect(path.as_uri() + '?mode=rw', uri=True, timeout=0)) as recovery:
            recovery.execute('PRAGMA user_version').fetchone()


def _records_has_table(conn, table):
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()


def _records_owner(canonical, columns, row):
    names = list(columns)
    owner = canonical.execute("SELECT * FROM messages WHERE store_id=?", (row[names[0]],)).fetchone()
    if owner is None or any(owner[col] != row[key] for key, col in columns.items()):
        return None
    return owner


class RecordsWriter:
    """Owns only a records connection and frozen paths; never a canonical write lock."""

    def __init__(self, canonical_path, path, conn):
        self.db_path, self.path, self.connection = canonical_path, path, conn

    def insert(self, table, values):
        """Return a refusal reason, or None after commit. SQLite failures propagate."""
        ddl, columns = _RECORDS_TABLES[table]
        conn = self.connection
        conn.execute("BEGIN IMMEDIATE")
        try:
            _check_records_write_format(conn)
            with closing(_records_ro(self.db_path)) as canonical:
                canonical.execute("BEGIN")
                self._complete(canonical)
                owner = _records_owner(canonical, columns, values)
                if owner is None:
                    conn.rollback()
                    return "owner not committed or evidence mismatch"
                evidence = json.dumps({key: owner[col] for key, col in columns.items()}, sort_keys=True)
                if conn.execute("SELECT 1 FROM _records_purge_intents WHERE table_name=? "
                                "AND owner_id=? AND evidence=?", (table, values[next(iter(columns))], evidence)).fetchone():
                    conn.rollback()
                    return "pending purge intent"
                conn.execute(ddl)
                keys = list(values)
                if any(not key.isidentifier() or not key.isascii() for key in keys):
                    raise ValueError("invalid records column")
                conn.execute(f"INSERT INTO {table} ({','.join(keys)}) VALUES ({','.join('?' for _ in keys)})",
                             [values[key] for key in keys])
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        return None

    def _complete(self, canonical, token=None):
        self.connection.execute("PRAGMA main.secure_delete=ON")
        # Absence of a matching owner only completes an explicit purge intent.
        # An unattached record with no intent is NEVER swept.
        query = "SELECT * FROM _records_purge_intents" + (" WHERE token=?" if token is not None else "")
        for intent in self.connection.execute(query, () if token is None else (token,)).fetchall():
            table = intent[1]
            if table not in _RECORDS_TABLES:
                continue  # An unloaded writer must not lose its pending cleanup.
            columns = _RECORDS_TABLES[table][1]
            evidence = json.loads(intent[3])
            if _records_owner(canonical, columns, evidence) is not None:
                continue  # May be an in-flight purge. Never infer rollback.
            self._delete_intent(intent, evidence)

    def _delete_intent(self, intent, evidence):
        table = intent[1]
        if _records_has_table(self.connection, table):
            clause = ' AND '.join(f'{key} IS ?' for key in evidence)
            self.connection.execute(f"DELETE FROM {table} WHERE {clause}", list(evidence.values()))
        self.connection.execute("DELETE FROM _records_purge_intents WHERE table_name=? AND owner_id=? AND evidence=?",
                                tuple(intent[1:]))

    def maintain(self):
        """Explicit maintenance point; also run at every records insert."""
        self.connection.execute("BEGIN IMMEDIATE")
        try:
            _check_records_write_format(self.connection)
            with closing(_records_ro(self.db_path)) as canonical:
                canonical.execute("BEGIN")
                self._complete(canonical)
            self.connection.commit()
        except BaseException:
            self.connection.rollback()
            raise

    def close(self):
        self.connection.close()


def _check_records_write_format(conn):
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if version not in (0, 1):
        raise RecordsFormatError(version)


def open_records_writer(db_path, *, _busy_timeout_ms=0) -> RecordsWriter:
    """The sole file creator. A busy write raises without canonical error handling."""
    path = records_path(db_path)
    if path is None:
        raise ValueError("records unavailable for an in-memory store")
    if path.exists():
        _recover_records_journal(path)
        # Even closing a read-write handle can checkpoint an unknown WAL format.
        # Refuse it before opening any handle capable of changing its bytes.
        with closing(_records_ro(path)) as probe:
            version = probe.execute("PRAGMA user_version").fetchone()[0]
            if version not in (0, 1):
                raise RecordsFormatError(version)
    conn = sqlite3.connect(str(path), timeout=_busy_timeout_ms / 1000)
    try:
        ensure_records_format(conn)
    except BaseException:
        conn.close()
        raise
    return RecordsWriter(Path(str(path)[:-len('.records')]), path, conn)


@dataclass
class RecordsReadCut:
    path: Path | None
    records: sqlite3.Connection | None
    canonical: sqlite3.Connection | None
    refused_format: int | None = None


@contextmanager
def records_read_cut(db_path, *, _for_backup=False):
    """Pin rollback-journal records BEFORE the one canonical snapshot used by callers."""
    path = records_path(db_path)
    with ExitStack() as stack:
        records = canonical = None
        refused = None
        if path is not None and path.exists():
            _recover_records_journal(path)
            records = stack.enter_context(closing(_records_ro(path)))
            records.execute("BEGIN")
            version = records.execute("PRAGMA user_version").fetchone()[0]
            records.execute("SELECT count(*) FROM sqlite_master").fetchone()  # pin even an empty container
            if version not in (0, 1) and not _for_backup:
                refused, records = version, None
        if path is not None:
            canonical = stack.enter_context(closing(_records_ro(str(path)[:-len('.records')])))
            canonical.execute("BEGIN")
            canonical.execute("SELECT count(*) FROM sqlite_master").fetchone()
        yield RecordsReadCut(path, records, canonical, refused)


def read_records(cut, table):
    """Return (attached dictionaries, unattached count). No writes or orphan deletion."""
    if cut.records is None or not _records_has_table(cut.records, table):
        return [], 0
    columns = _RECORDS_TABLES[table][1]
    attached, unattached = [], 0
    for row in cut.records.execute(f"SELECT * FROM {table}"):
        owner = _records_owner(cut.canonical, columns, row)
        if owner is None:
            unattached += 1
        else:
            attached.append(dict(row, session_id=owner['session_id'], conversation_id=owner['conversation_id']))
    return attached, unattached


def records_doctor(db_path):
    with records_read_cut(db_path) as cut:
        if cut.refused_format is not None:
            return (f"records: refused format {cut.refused_format}; newer than this version reads; "
                    "purges refused until LCM-X is upgraded")
        if cut.records is None:
            return "records: absent"
        counts = []
        for table in _RECORDS_TABLES:
            rows, unattached = read_records(cut, table)
            counts.append(f"{table} attached={len(rows)} unattached={unattached}")
        pending = (cut.records.execute("SELECT count(DISTINCT token) FROM _records_purge_intents").fetchone()[0]
                   if _records_has_table(cut.records, '_records_purge_intents') else 0)
        size = cut.path.stat().st_size
        label = 'format 0 (empty)' if size == 0 else 'format 1'
        return f"records: {label}; bytes={size}; " + '; '.join([*counts, f"pending purge intents={pending}"])


def _purge_records(conn, sessions_sql, args):
    identity = conn.execute("PRAGMA database_list").fetchone()[2]
    path = records_path(identity) if identity else None
    if path is None or not path.exists():
        return
    owner = next(item for item in TransactionOwner._active_owners.get() if item.owns(conn))
    writer = open_records_writer(identity, _busy_timeout_ms=RECORDS_PURGE_BUSY_MS)
    side = writer.connection
    token = secrets.token_hex(16)
    try:
        side.execute(f"PRAGMA busy_timeout={RECORDS_PURGE_BUSY_MS}")
        side.execute("BEGIN IMMEDIATE")
        _check_records_write_format(side)
        for table, (_, columns) in _RECORDS_TABLES.items():
            cursor = conn.execute(f"SELECT * FROM messages WHERE session_id IN ({sessions_sql})", args)
            names = [column[0] for column in cursor.description]
            for values in cursor:
                row = dict(zip(names, values))
                evidence = {key: row[col] for key, col in columns.items()}
                side.execute("INSERT INTO _records_purge_intents VALUES (?,?,?,?)",
                             (token, table, row['store_id'], json.dumps(evidence, sort_keys=True)))
        side.commit()
    finally:
        writer.close()

    def finish(committed):
        # Rebind by frozen identity, never by a mutable profile configuration.
        _recover_records_journal(path)
        with closing(_records_ro(path)) as probe:
            version = probe.execute("PRAGMA user_version").fetchone()[0]
            if version != 1:
                raise RecordsFormatError(version)
        with closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True,
                                     timeout=RECORDS_PURGE_BUSY_MS / 1000)) as side:
            side.execute("PRAGMA main.secure_delete=ON")
            side.execute("BEGIN IMMEDIATE")
            try:
                version = side.execute("PRAGMA user_version").fetchone()[0]
                if version != 1:
                    raise RecordsFormatError(version)
                if committed:
                    worker = RecordsWriter(identity, path, side)
                    with closing(_records_ro(identity)) as canonical:
                        canonical.execute("BEGIN")
                        worker._complete(canonical, token)
                else:
                    # A commit can succeed before its caller reports an error.
                    # Only matching surviving owners prove this intent rolled back.
                    with closing(_records_ro(identity)) as canonical:
                        canonical.execute("BEGIN")
                        for intent in side.execute("SELECT * FROM _records_purge_intents WHERE token=?", (token,)).fetchall():
                            table, evidence = intent[1], json.loads(intent[3])
                            if table in _RECORDS_TABLES and _records_owner(canonical, _RECORDS_TABLES[table][1], evidence):
                                side.execute("DELETE FROM _records_purge_intents WHERE token=? AND table_name=? "
                                             "AND owner_id=?", tuple(intent[:3]))
                side.commit()
            except BaseException:
                side.rollback()
                raise

    owner.on_commit.append(lambda: finish(True))
    owner.on_rollback.append(lambda: finish(False))


register_session_purge("records", _purge_records)


@dataclass
class _IngestAttempt:
    acquire: Callable[[], None]
    sync: Callable[[], None]
    rollback_uncovered: Callable[[], bool]
    G0: tuple
    timing: dict
    start_timer: Callable[..., None]
    phase: str = "prelock"
    poisoned: bool = False
    begin_failed: BaseException | None = None
    busy_budget_spent: bool = False
    reclassify_pending: bool = False
    scopes: list = field(default_factory=list)
    T_clean: int = 0
    clean_at: float = field(default_factory=time.perf_counter)
    attempt_after_writes: bool = False
    validated: bool = False
    thread: int = field(default_factory=threading.get_ident)


class MessageStore:
    """SQLite-backed immutable message store."""

    _ingest_prelock = True
    _file_locks = None

    def __init__(self, db_path: str | Path, *, ingest_protection_config=None, hermes_home: str = "",
                 event_time_dates: bool | None = None, store_guard=None):
        self.ingest_prelock_counts = Counter()
        self._ingest_prelock_state = None
        self.db_path = Path(db_path)
        self.db_identity = _database_identity(self.db_path, self)  # fixed at open: a later cwd or symlink change cannot move it
        if str(self.db_path) != ":memory:":
            register_store_check_name(self.db_path)
            register_store_check_name(self.db_identity)  # the owner probe opens the resolved path
        if store_guard is not None:
            store_guard(self.db_identity)
        if not require_existing_db():
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._ingest_protection_config = ingest_protection_config or LCMConfig(database_path=str(self.db_path))
        if event_time_dates is None:
            event_time_dates = (
                ingest_protection_config.event_time_dates if ingest_protection_config is not None else True
            )
        self._event_time_dates = event_time_dates
        self._hermes_home = hermes_home or str(self.db_path.parent)
        self._context_window_tokens: dict[str, int] = {}  # transient, session-keyed; never LCMConfig/SQLite
        self._conn: Optional[sqlite3.Connection] = None
        self._carried_relation_connections: set[sqlite3.Connection] = set()
        # ``self._conn`` is shared across threads (the connection is opened with
        # ``check_same_thread=False``). SQLite's own C-level mutex serializes
        # statements at the engine layer, but the Python ``sqlite3`` module
        # releases the GIL while the C call runs. Under heavy thread contention
        # with concurrent HTTPS clients in the same process, downstream
        # operators have observed on-disk corruption that is consistent with
        # external bytes landing inside SQLite's write path (e.g. the first
        # 28 bytes of the database file replaced with a TLS record header +
        # ciphertext while the "SQLit" magic remains intact).
        #
        # This re-entrant lock is defense-in-depth: it forces all write call
        # sites that use ``self._conn`` to be serialized at the Python layer,
        # eliminating any window where Python-side buffer reuse or memory
        # aliasing could intersect SQLite's flush of a write. It does not
        # change semantics for single-threaded callers and adds only a single
        # uncontended ``RLock.acquire``/``release`` pair per operation.
        self._write_lock = threading.RLock()
        self._transaction_owner = TransactionOwner(self._write_lock)
        self._manual_chunk_backlog_pending = False
        put_store_on_host_list(self.db_identity)  # first: opening can wait for another writer
        self._init_db()
        put_store_on_host_list(self.db_identity)  # a new store has its file only now
        if store_guard is not None:
            store_guard.finish(self)

    def hold_locks(self) -> None:
        """For a process in which other code may open the store's files: see ``hold_store_locks``. ``close`` ends it."""
        self._held_locks_enabled = True
        if not self._file_locks:
            self._file_locks = {}
            hold_store_locks(self._conn, self.db_identity, self._file_locks)

    def _open_store_connection(self, *, require_existing: bool = False) -> None:
        target_path = self.db_path if str(self.db_path) == ":memory:" else Path(self.db_identity)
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
        self._open_store_connection(require_existing=False)
        self._init_schema()

    def _init_schema(self):
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS messages (
                store_id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                source TEXT DEFAULT '',
                conversation_id TEXT DEFAULT '',
                role TEXT NOT NULL,
                content TEXT,
                tool_call_id TEXT,
                tool_calls TEXT,
                tool_name TEXT,
                timestamp REAL NOT NULL,
                token_estimate INTEGER DEFAULT 0,
                pinned INTEGER DEFAULT 0,
                ingested_at REAL,
                observed_at REAL,
                observed_at_source TEXT,
                sender_id TEXT,
                sender_source TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_msg_session
                ON messages(session_id, store_id);
            CREATE INDEX IF NOT EXISTS idx_msg_session_ts
                ON messages(session_id, timestamp);

            CREATE TABLE IF NOT EXISTS metadata (
                key TEXT PRIMARY KEY,
                value TEXT
            );
        """)
        if not self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'index' AND name = 'idx_msg_session_tool_call'"
        ).fetchone():
            # The session scan still works on read-only or busy stores. Retry on the next open.
            with _temporary_sqlite_busy_timeout([self._conn], 250):
                try:
                    self._conn.execute("""CREATE INDEX IF NOT EXISTS idx_msg_session_tool_call
                ON messages(session_id, tool_call_id) WHERE tool_call_id IS NOT NULL""")
                except sqlite3.OperationalError:
                    pass
        ensure_external_content_fts(
            self._conn,
            build_message_fts_spec(),
        )
        # Also ensures conversation_id and its index on current-schema opens.
        run_versioned_migrations(self._conn)
        self._ensure_source_column()
        self._ensure_time_contract_columns()
        self._conn.commit()
        # False: a busy writer deferred stem init, so this handle reads only the plain index.
        self._stem_usable = ensure_message_stem_fts(self._conn, build_message_stem_fts_spec())
        self._setup_trigrams()
        _resume_deleted_words(self._conn)

    def _setup_trigrams(self):
        # The change queue and both triggers belong to this connection, even on an existing store.
        self._trigram_usable = ensure_message_trigram_fts(self._conn, build_message_trigram_fts_spec(self._write_lock))

    def _ensure_source_column(self) -> None:
        columns = {
            row[1] for row in self._conn.execute("PRAGMA table_info(messages)").fetchall()
        }
        add_column_if_missing(
            self._conn, columns, "source",
            "ALTER TABLE messages ADD COLUMN source TEXT DEFAULT ''",
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_msg_source_session ON messages(source, session_id, store_id)"
        )

    def _ensure_time_contract_columns(self) -> None:
        """Add the backward-compatible V4.2 source-time sidecar columns.

        ``timestamp`` remains the historical LCM write timestamp. Existing
        rows receive only an ``ingested_at`` copy; their ``observed_at`` stays
        NULL because no source timestamp can be recovered honestly.
        """
        columns = {
            row[1] for row in self._conn.execute("PRAGMA table_info(messages)").fetchall()
        }
        add_column_if_missing(
            self._conn,
            columns,
            "ingested_at",
            "ALTER TABLE messages ADD COLUMN ingested_at REAL",
        )
        add_column_if_missing(
            self._conn,
            columns,
            "observed_at",
            "ALTER TABLE messages ADD COLUMN observed_at REAL",
        )
        add_column_if_missing(
            self._conn,
            columns,
            "observed_at_source",
            "ALTER TABLE messages ADD COLUMN observed_at_source TEXT",
        )
        for name in ("sender_id", "sender_source"):
            add_column_if_missing(self._conn, columns, name, f"ALTER TABLE messages ADD COLUMN {name} TEXT")
        # The NULL probe has no index and scans the whole table, so run it once
        # per store and remember that it ran; register() opens the store under
        # Hermes' plugin load deadline (#622).
        if self._conn.execute(
            "SELECT 1 FROM lcm_migration_state WHERE step_name = ?",
            (INGESTED_AT_BACKFILL_STEP,),
        ).fetchone():
            return
        if self._conn.execute(
            "SELECT 1 FROM messages WHERE ingested_at IS NULL LIMIT 1"
        ).fetchone():
            self._conn.execute(
                "UPDATE messages SET ingested_at = timestamp WHERE ingested_at IS NULL"
            )
        mark_migration_step_complete(self._conn, INGESTED_AT_BACKFILL_STEP)

    # -- Write operations ---------------------------------------------------

    def set_context_window_tokens(self, session_id: str, context_window_tokens: int) -> None:
        """Mirror the engine's resolved window, retaining late-session ingest isolation."""
        if session_id:
            self._context_window_tokens[session_id] = max(0, context_window_tokens)

    def get_context_window_tokens(self, session_id: str) -> int:
        return self._context_window_tokens.get(session_id, 0)

    def clear_context_windows(self) -> None:
        self._context_window_tokens.clear()

    def _mark_manual_chunk_backlog(self) -> None:
        was_in_transaction = self._conn.in_transaction
        try:
            config = self._ingest_protection_config
            if not config.embeddings_enabled:
                return
            from . import embedding_provider
            if embedding_provider._automatic_chunks_allowed(config):
                return
            if self._conn.in_transaction and not (getattr(self, "_foreground_ingest_owner", False)
                                                  and self._transaction_owner.owns_connection(self._conn)):
                self._manual_chunk_backlog_pending = True
                return  # Outside foreground ingest, retain the caller's deferred marker boundary.
            self._manual_chunk_backlog_pending = False
            with (_sqlite_savepoint(self._conn, abort_on_cleanup_failure=True, owner_active=True,
                                    foreground_ingest=getattr(self, "_foreground_ingest_owner", False))
                  if self._transaction_owner.owns_connection(self._conn) else nullcontext()):
                self._write_manual_chunk_backlog()
        except Exception as exc:
            if self._transaction_owner.owns_connection(self._conn) and (
                isinstance(exc, _SqliteSavepointError) or _is_ingest_busy_error(exc)
                or isinstance(exc, sqlite3.Error) and not self._conn.in_transaction
                and not self._ingest_is_prelock()
            ):
                raise
            if not was_in_transaction and self._conn.in_transaction:
                self._conn.rollback()
            logging.getLogger(__name__).debug("Could not mark manual chunk backlog", exc_info=True)

    def _write_manual_chunk_backlog(self):
        self._conn.execute(
                "UPDATE metadata SET value=json_set(value, '$.remaining', json('true'), '$.updated_at', ?) "
                "WHERE key='embedding_catchup:chunk:' || (SELECT identity_hash FROM lcm_embedding_profile "
                "WHERE active=1 AND archived_at IS NULL AND task IN ('chunk', 'chunk+prefix') "
                "ORDER BY registered_at DESC, identity_hash DESC LIMIT 1) "
                "AND json_type(value, '$.remaining') IS NOT 'true'",
                (time.time(),),
            )
        self._commit()

    def append(self, session_id: str, msg: Dict[str, Any],
               token_estimate: int = 0, source: str = "",
               conversation_id: str = "") -> int:
        """Persist a message and return its store_id."""
        msg = protect_message_for_ingest(
            msg,
            config=self._ingest_protection_config,
            hermes_home=self._hermes_home,
            session_id=session_id,
            context_window_tokens=self.get_context_window_tokens(session_id),
        )
        tool_calls = _canonical_message_bind("tool_calls", msg.get("tool_calls"))
        tc_json = json.dumps(tool_calls) if tool_calls else None
        observed_at = _normalize_observed_at(msg.get("timestamp"))
        ingested_at = time.time()

        with self._write_lock:
            cur = self._conn.execute(
                """INSERT INTO messages
                   (session_id, source, conversation_id, role, content, tool_call_id, tool_calls,
                    tool_name, timestamp, token_estimate, pinned, ingested_at,
                    observed_at, observed_at_source)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    _canonical_message_bind("session_id", session_id),
                    _canonical_message_bind("source", _normalize_source_value(source)),
                    _canonical_message_bind("conversation_id", _normalize_conversation_id_value(conversation_id)),
                    _canonical_message_bind("role", msg.get("role", "unknown")),
                    _normalize_content_value(_canonical_message_bind("content", msg.get("content"))),
                    _canonical_message_bind("tool_call_id", msg.get("tool_call_id")),
                    tc_json,
                    _canonical_message_bind("tool_name", msg.get("tool_name")),
                    ingested_at,
                    token_estimate,
                    0,
                    ingested_at,
                    observed_at,
                    "host_message_timestamp" if observed_at is not None else None,
                ),
            )
            self._commit()
            self._mark_manual_chunk_backlog()
            return cur.lastrowid

    def append_batch(self, session_id: str,
                     messages: List[Dict[str, Any]],
                     token_estimates: List[int] | None = None,
                     source: str = "",
                     conversation_id: str = "") -> List[int]:
        """Persist multiple messages in one transaction. Returns store_ids."""
        protected_messages = protect_messages_for_ingest(
            messages,
            config=self._ingest_protection_config,
            hermes_home=self._hermes_home,
            session_id=session_id,
            context_window_tokens=self.get_context_window_tokens(session_id),
        )
        return self._append_protected_batch(
            session_id,
            protected_messages,
            token_estimates,
            source=source,
            conversation_id=conversation_id,
        )

    def _append_protected_batch(self, session_id: str,
                                messages: List[Dict[str, Any]],
                                token_estimates: List[int] | None = None,
                                source: str = "",
                                conversation_id: str = "",
                                metadata_factory: Optional[
                                    Callable[
                                        [Dict[str, Any], int],
                                        List[tuple[str, str]],
                                    ]
                                ] = None,
                                metadata_messages: Optional[
                                    List[Dict[str, Any]]
                                ] = None,
                                senders: Optional[List[Optional[tuple[str, str]]]] = None) -> List[int]:
        """Persist messages that already passed ingest protection.

        This is an internal fast path for callers that need the protected form
        before storage, for example to update active replay with raw-payload
        stubs. Direct callers should use ``append_batch`` so storage-boundary
        payload protection cannot be bypassed accidentally.
        """
        if token_estimates is None:
            token_estimates = [0] * len(messages)
        if metadata_messages is not None and len(metadata_messages) != len(messages):
            raise ValueError(
                "metadata_messages must align one-to-one with protected messages"
            )
        if senders is not None and len(senders) != len(messages):
            raise ValueError("senders must align one-to-one with protected messages")

        conn = self._conn
        if conn is None:
            raise RuntimeError("MessageStore connection is closed")

        def insert_messages() -> List[int]:
            ids: List[int] = []
            for index, (msg, est) in enumerate(zip(messages, token_estimates)):
                tc = _canonical_message_bind("tool_calls", msg.get("tool_calls"))
                tc_json = json.dumps(tc) if tc else None
                ts = time.time()
                observed_at = _normalize_observed_at(msg.get("timestamp"))
                sender = senders[index] if senders is not None else None
                cur = conn.execute(
                    """INSERT INTO messages
                       (session_id, source, conversation_id, role, content, tool_call_id, tool_calls,
                        tool_name, timestamp, token_estimate, pinned, ingested_at,
                        observed_at, observed_at_source)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""" if sender is None else
                    """INSERT INTO messages
                       (session_id, source, conversation_id, role, content, tool_call_id, tool_calls,
                        tool_name, timestamp, token_estimate, pinned, ingested_at,
                        observed_at, observed_at_source, sender_id, sender_source)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        _canonical_message_bind("session_id", session_id),
                        _canonical_message_bind("source", _normalize_source_value(source)),
                        _canonical_message_bind("conversation_id", _normalize_conversation_id_value(conversation_id)),
                        _canonical_message_bind("role", msg.get("role", "unknown")),
                        _normalize_content_value(_canonical_message_bind("content", msg.get("content"))),
                        _canonical_message_bind("tool_call_id", msg.get("tool_call_id")),
                        tc_json,
                        _canonical_message_bind("tool_name", msg.get("tool_name")),
                        ts,
                        est,
                        0,
                        ts,
                        observed_at,
                        "host_message_timestamp" if observed_at is not None else None,
                    ) + (sender or ()),
                )
                if cur.lastrowid is None:
                    raise RuntimeError("SQLite did not return a message id")
                store_id = int(cur.lastrowid)
                ids.append(store_id)
                if metadata_factory is not None:
                    metadata_message = (
                        metadata_messages[index]
                        if metadata_messages is not None
                        else msg
                    )
                    for key, value in metadata_factory(metadata_message, store_id):
                        if key.startswith("folded_tail_lineage:"):
                            # A factory can supply arbitrary metadata keys. As
                            # with write_metadata_json, do not cache after a
                            # write that an enclosing savepoint may roll back.
                            self._ingest_folded_tail_reads = None
                        conn.execute(
                            """
                            INSERT INTO metadata(key, value)
                            VALUES(?, ?)
                            ON CONFLICT(key) DO UPDATE SET value = excluded.value
                            """,
                            (key, value),
                        )
            return ids

        with self._write_lock:
            self._acquire_ingest_prelock()
            if (getattr(self, "_foreground_ingest_owner", False)
                    and self._transaction_owner.owns_connection(conn) and not conn.in_transaction):
                raise _SqliteSavepointError("Foreground ingest transaction lost before INSERT")
            ids = _run_sqlite_write_with_snapshot_retry(
                conn,
                insert_messages,
                operation_name="message_store.append_protected_batch",
                owner_active=self._transaction_owner.owns_connection(conn),
            )
            if ids:
                self._mark_manual_chunk_backlog()
            return ids

    def get_message_senders(self, store_ids) -> dict[int, tuple[str | None, str | None]]:
        if not store_ids:
            return {}
        marks = ",".join("?" for _ in store_ids)
        return {int(sid): (sender, source) for sid, sender, source in self._conn.execute(
            f"SELECT store_id, sender_id, sender_source FROM messages WHERE store_id IN ({marks})", list(store_ids))}

    def set_sender_if_null(self, store_id, sender_id, sender_source, session_ids) -> int:
        if not session_ids or not self._write_lock.acquire(blocking=False):
            return 0
        conn, opened, timeout = self._conn, False, None
        try:
            timeout = conn.execute("PRAGMA busy_timeout").fetchone()[0]
            conn.execute("PRAGMA busy_timeout=0")
            if not conn.in_transaction:
                conn.execute("BEGIN")
                opened = True
            marks = ",".join("?" for _ in session_ids)
            # Global AUTOINCREMENT store_id orders rows across sessions, regardless of wall clocks.
            count = conn.execute(
                "UPDATE messages SET sender_id = ?, sender_source = ?"
                " WHERE store_id = ? AND role = 'user' AND sender_id IS NULL AND sender_source IS NULL"
                f" AND session_id IN ({marks})"
                f" AND NOT EXISTS (SELECT 1 FROM messages later WHERE later.session_id IN ({marks})"
                " AND later.role = 'user' AND later.store_id > messages.store_id)",
                (sender_id, sender_source, store_id, *session_ids, *session_ids)).rowcount
            assert count in (0, 1)
            if not count:
                existing = self.get_message_senders([store_id]).get(store_id)
                if existing not in (None, (None, None), (sender_id, sender_source)):
                    logger.debug("sender_capture:conflict")
            if opened:
                conn.commit()
            return count
        except BaseException as exc:
            if opened:
                conn.rollback()
            if not isinstance(exc, Exception):
                raise
            logger.debug("sender_capture:write_unavailable")
            return 0
        finally:
            try:
                if timeout is not None:
                    conn.execute(f"PRAGMA busy_timeout={int(timeout)}")
            except Exception:
                logger.debug("sender_capture:restore_error")
            finally:
                self._write_lock.release()

    def reassign_session_messages(self, old_session_id: str, new_session_id: str) -> int:
        """Move all persisted messages from one session_id to another."""
        if not old_session_id or not new_session_id or old_session_id == new_session_id:
            return 0
        with self._write_lock:
            cur = self._conn.execute(
                "UPDATE messages SET session_id = ? WHERE session_id = ?",
                (new_session_id, old_session_id),
            )
            self._commit()
            return cur.rowcount if cur.rowcount is not None else 0

    def delete_session_messages(self, session_id: str) -> int:
        """Delete all messages for a session. Returns count deleted."""
        with session_deletion(self):
            delete_ingest_ledger_rows(self._conn, "SELECT store_id FROM messages WHERE session_id = ?", (session_id,))
            delete_message_relations(self._conn, "SELECT store_id FROM messages WHERE session_id = ?", (session_id,))
            delete_host_uid_bindings(self._conn, "SELECT store_id FROM messages WHERE session_id = ?", (session_id,))
            delete_message_copy_marks(self._conn, "SELECT store_id FROM messages WHERE session_id = ?", (session_id,))
            delete_chunk_inflight(self._conn, "SELECT store_id FROM messages WHERE session_id = ?", (session_id,))
            delete_session_lineage(self._conn, "SELECT ?", (session_id,))
            run_session_purges(self._conn, "SELECT ?", (session_id,), preserve_summary_nodes=True)
            cur = delete_message_rows(self._conn, "session_id = ?", (session_id,))
            deleted = cur.rowcount if cur.rowcount is not None else 0
        session_purges_committed(self._conn)
        return deleted

    def gc_externalized_tool_result(
        self,
        store_id: int,
        placeholder: str,
        *,
        before_commit: "Callable[[sqlite3.Connection, int], None] | None" = None,
    ) -> bool:
        """Rewrite one unpinned tool-result row to a compact GC placeholder.

        When ``before_commit`` is given it runs on this store's connection AFTER
        the content rewrite and BEFORE the single commit, so a caller can archive
        the row's now-stale chunks in the SAME transaction as the rewrite. Without
        that atomicity a recall landing between the content-rewrite commit and a
        later batch archive would slice the new (short) content at the old chunk
        offsets, returning a garbled fragment (F2).
        """
        with self._write_lock:
            row = self._conn.execute(
                "SELECT role, pinned, content, tool_call_id FROM messages WHERE store_id = ?",
                (store_id,),
            ).fetchone()
            if row is None:
                return False
            role, pinned, current_content, tool_call_id = row
            if role != "tool" or bool(pinned) or current_content == placeholder:
                return False
            placeholder_tokens = count_message_tokens(
                {
                    "role": "tool",
                    "content": placeholder,
                    "tool_call_id": tool_call_id,
                }
            )
            self._conn.execute(
                "UPDATE messages SET content = ?, token_estimate = ? WHERE store_id = ?",
                (placeholder, placeholder_tokens, store_id),
            )
            if before_commit is not None:
                before_commit(self._conn, store_id)
            self._commit()
            return True

    def pin(self, store_id: int) -> None:

        """Mark a message as pinned (protected from pruning)."""
        with self._write_lock:
            self._conn.execute(
                "UPDATE messages SET pinned = 1 WHERE store_id = ?", (store_id,)
            )
            self._commit()

    def unpin(self, store_id: int) -> None:
        with self._write_lock:
            self._conn.execute(
                "UPDATE messages SET pinned = 0 WHERE store_id = ?", (store_id,)
            )
            self._commit()

    # -- Read operations ----------------------------------------------------

    def get(self, store_id: int) -> Optional[Dict[str, Any]]:
        """Retrieve a single message by store_id."""
        columns = self._message_select_columns(self._search_missing_time_columns())
        row = self._conn.execute(
            f"SELECT {columns} FROM messages WHERE store_id = ?", (store_id,)
        ).fetchone()
        return self._row_to_dict(row) if row else None

    def max_store_id(self) -> int:
        """The newest stored message id (0 for an empty store)."""
        return int(self._conn.execute("SELECT COALESCE(MAX(store_id), 0) FROM messages").fetchone()[0])

    def get_batch(self, store_ids: List[int]) -> Dict[int, Dict[str, Any]]:
        """Retrieve multiple messages by store_id in a single query.

        Returns a dict mapping store_id → message dict.
        """
        if not store_ids:
            return {}
        placeholders = ",".join("?" for _ in store_ids)
        rows = self._conn.execute(
            f"SELECT {_MESSAGE_SELECT_COLUMNS} FROM messages WHERE store_id IN ({placeholders})",
            store_ids,
        ).fetchall()
        return {row[0]: self._row_to_dict(row) for row in rows}

    def get_batch_chunked(self, store_ids: List[int]) -> Dict[int, Dict[str, Any]]:
        """Read a large set of store IDs, preserving get_batch's store-ID order."""
        if len(store_ids) <= 500:
            return self.get_batch(store_ids)
        ids = sorted(set(store_ids))
        rows = {}
        with self._read_snapshot():
            for start in range(0, len(ids), 500):
                rows.update(self.get_batch(ids[start:start + 500]))
        return rows

    @contextmanager
    def _read_snapshot(self):
        """Hold a deferred read snapshot, retaining an enclosing transaction."""
        with self._write_lock:
            conn = self._conn
            owns = not conn.in_transaction
            if owns:
                conn.execute("BEGIN")
            try:
                yield
                if owns:
                    conn.commit()
            except BaseException:
                if owns:
                    conn.rollback()
                raise

    def scan_evidence_rows(self, *, limit: int = 4096) -> Dict[str, Any]:
        """Return one bounded, read-only whole-corpus evidence snapshot.

        The window metadata and rows come from one read transaction, so a
        caller cannot accidentally certify finite coverage from a count and a
        row page taken at different corpus generations.  This API deliberately
        has no query or session filter: a narrower scan is not whole-corpus
        coverage.  Callers must treat ``truncated`` as an honest fallback.
        """
        bounded_limit = min(4096, max(1, int(limit)))
        with self._write_lock:
            conn = self._conn
            owns_transaction = not conn.in_transaction
            if owns_transaction:
                conn.execute("BEGIN")
            try:
                totals = conn.execute(
                    "SELECT COUNT(*), MAX(store_id), "
                    "SUM(CASE WHEN observed_at IS NULL THEN 1 ELSE 0 END) FROM messages"
                ).fetchone()
                rows = conn.execute(
                    f"SELECT {_MESSAGE_SELECT_COLUMNS} FROM messages ORDER BY store_id LIMIT ?",
                    (bounded_limit,),
                ).fetchall()
                if owns_transaction:
                    conn.commit()
            except BaseException:
                if owns_transaction:
                    conn.rollback()
                raise
        if not rows:
            return {
                "rows": [],
                "snapshot_max_store_id": 0,
                "total_rows": 0,
                "returned_rows": 0,
                "truncated": False,
                "observed_at_missing_rows": 0,
            }
        total_rows = int(totals[0] or 0)
        snapshot_max_store_id = int(totals[1] or 0)
        observed_at_missing_rows = int(totals[2] or 0)
        messages = [self._row_to_dict(row) for row in rows]
        return {
            "rows": messages,
            "snapshot_max_store_id": snapshot_max_store_id,
            "total_rows": total_rows,
            "returned_rows": len(messages),
            "truncated": total_rows > len(messages),
            "observed_at_missing_rows": observed_at_missing_rows,
        }

    def get_range(self, session_id: str, start_id: int = 0,
                  end_id: int | None = None,
                  limit: int = 1000,
                  conversation_id: str | None = None,
                  include_blank_conversation: bool = False) -> List[Dict[str, Any]]:
        """Get messages in a store_id range for a session (``include_blank_conversation``: rows with
        no conversation id count as ``conversation_id``'s too)."""
        where = ["session_id = ?", "store_id >= ?"]
        args: list[Any] = [session_id, start_id]
        conversation_clause, conversation_args = _conversation_filter_clause("conversation_id", conversation_id)
        if conversation_clause and include_blank_conversation:  # index seeks, never the foreign rows
            rows = select_conversation_range(self._conn, _MESSAGE_SELECT_COLUMNS, session_id, conversation_args[0],
                                             int(start_id) - 1, end_id, limit)
            return [self._row_to_dict(r) for r in rows]
        if conversation_clause:
            where.append(conversation_clause)
            args.extend(conversation_args)
        if end_id is not None:
            where.append("store_id <= ?")
            args.append(end_id)
        args.append(limit)
        rows = self._conn.execute(
            f"""SELECT {_MESSAGE_SELECT_COLUMNS} FROM messages
               WHERE {' AND '.join(where)}
               ORDER BY store_id LIMIT ?""",
            args,
        ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def _session_load_where(
        self,
        session_id: str,
        *,
        roles: list[str] | None = None,
        time_from: float | None = None,
        time_to: float | None = None,
    ) -> tuple[list[str], list[Any]]:
        where = ["session_id = ?"]
        args: list[Any] = [session_id]
        if roles:
            placeholders = ",".join("?" for _ in roles)
            where.append(f"role IN ({placeholders})")
            args.extend(roles)
        if time_from is not None or time_to is not None:
            event_time = _message_event_time_sql(
                enabled=self._event_time_dates,
                has_observed_at="observed_at" not in self._search_missing_time_columns(),
            )
        if time_from is not None:
            where.append(f"{event_time} >= ?")
            args.append(time_from)
        if time_to is not None:
            where.append(f"{event_time} <= ?")
            args.append(time_to)
        return where, args

    def count_session_load_messages(
        self,
        session_id: str,
        *,
        roles: list[str] | None = None,
        time_from: float | None = None,
        time_to: float | None = None,
    ) -> int:
        """Count messages matching the lcm_load_session filter contract."""
        where, args = self._session_load_where(
            session_id,
            roles=roles,
            time_from=time_from,
            time_to=time_to,
        )
        with self._read_snapshot():
            return self._count_session_rows(where, args) - len(head_copies_in_list(self._conn, where, args)[0])

    def _count_session_rows(self, where, args):
        return int(
            self._conn.execute(
                f"SELECT COUNT(*) FROM messages WHERE {' AND '.join(where)}",
                args,
            ).fetchone()[0]
        )

    def load_recall_session_page(self, session_id, *, after_store_id, limit, roles, time_from, time_to):
        """Return the recallable row count, the page and where the words begin behind a stored summary head,
        by row id, from one read snapshot."""
        where, args = self._session_load_where(session_id, roles=roles, time_from=time_from, time_to=time_to)
        with self._read_snapshot():
            copies, starts = head_copies_in_list(self._conn, where, args)
            total = self._count_session_rows(where, args) - len(copies)
            exclude_head_copies(where, args, copies)
            rows = self._load_session_page(where, args, after_store_id, limit)
            return total, rows, starts

    def load_session_page(
        self,
        session_id: str,
        *,
        after_store_id: int = 0,
        limit: int = 100,
        roles: list[str] | None = None,
        time_from: float | None = None,
        time_to: float | None = None,
        _copy_ids: Collection[int] = (),
    ) -> List[Dict[str, Any]]:
        """Load one ordered raw-message page for a session.

        ``after_store_id`` is exclusive so callers can use the previous page's
        ``next_cursor`` without duplicating the cursor row.
        """
        where, args = self._session_load_where(
            session_id,
            roles=roles,
            time_from=time_from,
            time_to=time_to,
        )
        exclude_head_copies(where, args, _copy_ids)
        return self._load_session_page(where, args, after_store_id, limit)

    def _load_session_page(self, where, args, after_store_id, limit):
        where.append("store_id > ?")
        args.extend([after_store_id, limit])
        columns = self._message_select_columns(self._search_missing_time_columns())
        rows = self._conn.execute(
            f"""SELECT {columns} FROM messages
               WHERE {' AND '.join(where)}
               ORDER BY store_id LIMIT ?""",
            args,
        ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def load_session_window(
        self,
        session_id: str,
        *,
        anchor_store_id: int,
        before: int = 2,
        after: int = 3,
        window_cap: int = 12,
        _snapshot_copy_ids: Callable[[str], set[int]] | None = None,
    ) -> List[Dict[str, Any]]:
        """Load one bounded ordered window around an exact message anchor."""
        before = min(window_cap, max(0, int(before)))
        after = min(window_cap, max(0, int(after)))

        columns = self._message_select_columns(self._search_missing_time_columns())

        def read_window(copies=()):
            where, args = ["session_id = ?"], [session_id]
            exclude_head_copies(where, args, copies)
            sql = f"SELECT {columns} FROM messages WHERE {' AND '.join(where)}"
            prior = self._conn.execute(
                f"{sql} AND store_id < ? ORDER BY store_id DESC LIMIT ?",
                (*args, anchor_store_id, before),
            ).fetchall()
            following = self._conn.execute(
                f"{sql} AND store_id >= ? ORDER BY store_id LIMIT ?",
                (*args, anchor_store_id, after + 1),
            ).fetchall()
            return [self._row_to_dict(row) for row in [*reversed(prior), *following]]

        rows = read_window()
        if any(_head_copy_candidate(row) for row in rows):
            with self._read_snapshot():
                copies = (_snapshot_copy_ids(session_id) if _snapshot_copy_ids is not None
                          else known_head_copy_ids(self._conn, session_id))
                return read_window(copies)
        return rows

    def get_session_messages(self, session_id: str,
                             limit: int = 10000) -> List[Dict[str, Any]]:
        """Get all messages for a session, ordered by store_id."""
        rows = self._conn.execute(
            f"""SELECT {_MESSAGE_SELECT_COLUMNS} FROM messages
               WHERE session_id = ?
               ORDER BY store_id LIMIT ?""",
            (session_id, limit),
        ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def get_session_messages_after(self, session_id: str,
                                   after_store_id: int = 0,
                                   limit: int = 10000) -> List[Dict[str, Any]]:
        """Get session messages after a store_id, ordered by store_id."""
        rows = self._conn.execute(
            f"""SELECT {_MESSAGE_SELECT_COLUMNS} FROM messages
               WHERE session_id = ? AND store_id > ?
               ORDER BY store_id LIMIT ?""",
            (session_id, after_store_id, limit),
        ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def get_session_tail(self, session_id: str, limit: int = 1000) -> List[Dict[str, Any]]:
        """Get the latest messages for a session, returned in store order."""
        if limit <= 0:
            return []
        rows = self._conn.execute(
            f"""SELECT {_MESSAGE_SELECT_COLUMNS}
               FROM (
                   SELECT {_MESSAGE_SELECT_COLUMNS}
                   FROM messages
                   WHERE session_id = ?
                   ORDER BY store_id DESC
                   LIMIT ?
               )
               ORDER BY store_id""",
            (session_id, limit),
        ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def get_session_rows_through(self, session_id: str, end_store_id: int,
                                 limit: int) -> List[Dict[str, Any]]:
        """Get the latest ``limit`` session messages at or before ``end_store_id``, in store order."""
        if limit <= 0:
            return []
        rows = self._conn.execute(
            f"""SELECT {_MESSAGE_SELECT_COLUMNS}
               FROM (
                   SELECT {_MESSAGE_SELECT_COLUMNS}
                   FROM messages
                   WHERE session_id = ? AND store_id <= ?
                   ORDER BY store_id DESC
                   LIMIT ?
               )
               ORDER BY store_id""",
            (session_id, end_store_id, limit),
        ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def find_session_rows_by_content(self, session_id: str, role: str, content: str,
                                     end_store_id: int, limit: int = 8) -> List[Dict[str, Any]]:
        """This session's ``role`` rows at or before ``end_store_id`` whose content is exactly ``content``."""
        rows = self._conn.execute(
            f"""SELECT {_MESSAGE_SELECT_COLUMNS} FROM messages
               WHERE session_id = ? AND role = ? AND content = ? AND store_id <= ?
               ORDER BY store_id DESC LIMIT ?""",
            (session_id, role, content, end_store_id, limit),
        ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def find_stuck_window_payload_matches(
        self, conversation_id, session_ids, frontier, originals, *, limit,
    ) -> list[dict] | None:
        """Find exact-content candidates, or return None if the indexed search exceeds its budget."""
        ids = []
        for session in session_ids:
            ids.extend(row[0] for row in select_conversation_range(
                self._conn, "store_id", session, conversation_id, 0, frontier, limit - len(ids) + 1,
            ))
            if len(ids) > limit:
                return None
        # A tool result can have raw and externalized forms. Compare all
        # candidates for its call ID, including NULL, against the exact payload.
        keys = {(row["role"], (row["tool_call_id"] if row["role"] == "tool" else row["content"]) or "")
                for row in originals}
        rows = self._conn.execute(
            f"""SELECT {_MESSAGE_SELECT_COLUMNS} FROM messages
                WHERE store_id IN (SELECT value FROM json_each(?))
                AND (role, COALESCE(CASE WHEN role = 'tool' THEN tool_call_id ELSE content END, ''))
                    IN (SELECT json_extract(value, '$[0]'), json_extract(value, '$[1]') FROM json_each(?))""",
            (json.dumps(ids), json.dumps(sorted(keys))),
        )
        return [self._row_to_dict(row) for row in rows]

    def find_session_tool_rows(self, session_id: str, tool_call_id: str, *, conversation_id: str,
                               tool_name: str) -> List[Dict[str, Any]]:
        """#773: this session's tool rows for ``tool_call_id`` in store order, in a conversation
        ``conversation_id`` owns (db_bootstrap.owned_conversation_clause: it, blank, and legacy
        unnormalized values of either), whose tool name is compatible with ``tool_name`` (the same
        name, or an empty name on either side). Every filter is in SQL, so other rows that reuse the id
        never hide one."""
        owned_clause, owned_args = owned_conversation_clause(self._conn, conversation_id)
        rows = self._conn.execute(
            f"""SELECT {_MESSAGE_SELECT_COLUMNS} FROM messages
               WHERE session_id = ? AND role = 'tool' AND tool_call_id = ? AND {owned_clause}
                 AND (? = '' OR COALESCE(tool_name, '') IN ('', ?))
               ORDER BY store_id""",
            (session_id, tool_call_id, *owned_args, tool_name, tool_name),
        ).fetchall()
        return [self._row_to_dict(row) for row in rows]

    def write_generation(self) -> tuple:
        """A token that changes whenever a committed write may have changed rows this connection reads:
        this connection's own writes (``total_changes``) and another connection's commits
        (``PRAGMA data_version``), scoped by reopen epoch after connection release."""
        data_version = self._conn.execute("PRAGMA data_version").fetchone()[0]
        epoch = getattr(self, "_connection_epoch", 0)
        if epoch:
            return self._conn.total_changes, (epoch, data_version)
        return self._conn.total_changes, data_version

    # -- #436 identity anchor: host-time lookup and message relations ---------

    def _ensure_identity_anchor_schema(self) -> None:
        """Additive, created on first anchored use: one non-unique index and ``message_relations``
        (no UNIQUE constraint beyond its primary key)."""
        self._sync_ingest_prelock()
        if getattr(self, "_read_only_ingest_thread", None) == threading.get_ident():
            return  # Session-end fallback may read existing schema, never create it.
        if getattr(self, "_identity_anchor_schema_ready", False):
            return
        if getattr(self, "_pending_relation_schema", False) and self._transaction_owner.owns_connection(self._conn):
            return
        with self._write_lock:
            schema = """
                CREATE INDEX IF NOT EXISTS idx_msg_conversation_observed ON messages(conversation_id, observed_at);
                CREATE TABLE IF NOT EXISTS message_relations (
                    relation_id INTEGER PRIMARY KEY,
                    store_id INTEGER NOT NULL,
                    kind TEXT NOT NULL,
                    related_store_id INTEGER,
                    ordinal INTEGER,
                    observed_at REAL,
                    created_at REAL
                );
                CREATE INDEX IF NOT EXISTS idx_msg_relations_store ON message_relations(store_id, kind);
                CREATE INDEX IF NOT EXISTS idx_msg_relations_related ON message_relations(related_store_id, kind);
                CREATE INDEX IF NOT EXISTS idx_msg_relations_observed ON message_relations(kind, observed_at);
            """
            if self._transaction_owner.owns_connection(self._conn):
                self._acquire_ingest_prelock()
                # executescript commits an open transaction before running DDL.
                # Same schema, same owner; do not cache uncommitted creation.
                for statement in schema.split(";"):
                    if statement.strip():
                        self._conn.execute(statement)
                self._pending_relation_schema = True
            else:
                self._conn.executescript(schema)
                self._identity_anchor_schema_ready = True
                self._carried_relation_connections.add(self._conn)
                getattr(self, "_memory_relation_connections", {}).pop(self._conn, None)
                getattr(self, "_memory_relation_generations", {}).pop(self._conn, None)

    # -- #2055 ingest ledger: additive schema with shadow ingest and emission writers --

    def _ingest_ledger_tables_exist(self) -> bool:
        with self._write_lock:
            if getattr(self, "_ingest_ledger_schema_ready", False):
                return True
            names = {row[0] for row in self._conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name IN (?,?,?,?,?,?)",
                _INGEST_LEDGER_TABLES,
            )}
            exists = set(_INGEST_LEDGER_TABLES) <= names
            # A re-entrant read can see DDL that a failed commit will roll back.
            if not self._conn.in_transaction:
                self._ingest_ledger_schema_ready = exists
            return exists

    def _ensure_ingest_ledger_schema(self) -> None:
        """Plain DDL inside ensure_ingest_ledger's owned transaction; never executescript."""
        if getattr(self, "_ingest_ledger_schema_ready", False):
            return
        for sql in (
            "CREATE TABLE IF NOT EXISTS ledger_meta (key TEXT PRIMARY KEY, value BLOB NOT NULL)",
            "CREATE TABLE IF NOT EXISTS occurrence_bindings ("
            "occ_id INTEGER PRIMARY KEY AUTOINCREMENT, lineage TEXT NOT NULL, ordinal INTEGER, "
            "store_id INTEGER, identity_digest BLOB NOT NULL, stamp TEXT, "
            "disposition TEXT NOT NULL CHECK (disposition IN "
            "('stored','migrated','ambiguous','composite_part','split_part')), "
            "tag TEXT, key_rank INTEGER, view_seq INTEGER NOT NULL)",
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_occ_lineage_ordinal ON occurrence_bindings(lineage, ordinal) "
            "WHERE disposition IN ('stored','migrated','ambiguous')",
            "CREATE INDEX IF NOT EXISTS idx_occ_lineage_stamp_digest "
            "ON occurrence_bindings(lineage, stamp, identity_digest)",
            "CREATE INDEX IF NOT EXISTS idx_occ_lineage_digest ON occurrence_bindings(lineage, identity_digest)",
            "CREATE INDEX IF NOT EXISTS idx_occ_store ON occurrence_bindings(store_id)",
            "CREATE TABLE IF NOT EXISTS ledger_emissions ("
            "emission_id INTEGER PRIMARY KEY AUTOINCREMENT, lineage TEXT NOT NULL, view_seq INTEGER NOT NULL, "
            "output_index INTEGER NOT NULL, descriptor_digest BLOB NOT NULL, "
            "kind TEXT NOT NULL CHECK (kind IN ('summary','carrier','scaffold','recovery','projection')), "
            "source_store_ids TEXT NOT NULL DEFAULT '[]', "
            "state TEXT NOT NULL CHECK (state IN ('proposed','adopted','refused')), "
            "next_occ_id INTEGER, observed_stamp TEXT, recovered_store_id INTEGER, "
            "UNIQUE (lineage, view_seq, output_index))",
            "CREATE INDEX IF NOT EXISTS idx_emissions_lineage_digest ON ledger_emissions(lineage, descriptor_digest)",
            "CREATE TABLE IF NOT EXISTS stamp_observations ("
            "lineage TEXT NOT NULL, occ_id INTEGER NOT NULL, stamp TEXT NOT NULL, "
            "kind TEXT NOT NULL CHECK (kind IN ('alt_stamp','carried_stamp')), view_seq INTEGER NOT NULL, "
            "source TEXT NOT NULL DEFAULT 'ledger' CHECK (source IN ('ledger','legacy')), UNIQUE (occ_id, kind, stamp))",
            "CREATE INDEX IF NOT EXISTS idx_stamp_obs_lineage_stamp ON stamp_observations(lineage, stamp)",
            "CREATE TABLE IF NOT EXISTS ingest_views ("
            "lineage TEXT NOT NULL, view_seq INTEGER NOT NULL, "
            "kind TEXT NOT NULL CHECK (kind IN ('ingest','emission')), state TEXT, "
            "entries BLOB NOT NULL, prefix_chain BLOB NOT NULL, PRIMARY KEY (lineage, kind, view_seq))",
            "CREATE TABLE IF NOT EXISTS lineage_marks ("
            "lineage TEXT PRIMARY KEY, max_store_id INTEGER, legacy_proof_digest BLOB, max_leaf_id INTEGER, "
            "stamp_policy TEXT NOT NULL DEFAULT 'normal' CHECK (stamp_policy IN ('normal','stamp_unreliable')))",
        ):
            self._conn.execute(sql)
        mark_migration_step_complete(self._conn, "ingest_ledger_v1")

    def ensure_ingest_ledger(self) -> None:
        """Idempotently create the ledger and its per-store metadata in one transaction."""
        deleted = {}
        with self._write_lock:
            if self._conn.in_transaction or self._transaction_owner.owns(self._conn):
                raise sqlite3.OperationalError("ingest ledger setup requires its own transaction")
            with self.atomic(immediate=True):
                if not self._ingest_ledger_tables_exist():
                    self._ensure_ingest_ledger_schema()
                if not self._conn.execute("SELECT 1 FROM ledger_meta WHERE key='digest_salt'").fetchone():
                    counts = {table: self._conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                              for table in _INGEST_LEDGER_TABLES if table != "ledger_meta"}
                    if any(counts.values()):
                        for table in counts:
                            self._conn.execute(f"DELETE FROM {table}")
                        self._conn.execute("INSERT INTO ledger_meta(key,value) VALUES ('salt_epoch',1) "
                                           "ON CONFLICT(key) DO UPDATE SET value=CAST(value AS INTEGER)+1")
                        deleted = counts
                self._conn.executemany("INSERT OR IGNORE INTO ledger_meta(key, value) VALUES (?, ?)", (
                    ("digest_salt", secrets.token_bytes(32)), ("ledger_format", 1), ("view_seq", 0),
                ))
                self._conn.execute("INSERT OR IGNORE INTO ledger_meta(key,value) SELECT 'emission_provenance_floor',value FROM ledger_meta WHERE key='view_seq'")
            self._ingest_ledger_schema_ready = True
            if deleted:
                logger.warning("ingest ledger salt_missing: cleared ledger rows %s", deleted)

    def emission_provenance_floor_recorded(self) -> bool:
        """Read an already-ready ledger's floor marker without starting a write."""
        with self._write_lock:
            return self._conn.execute(
                "SELECT 1 FROM ledger_meta WHERE key='emission_provenance_floor'").fetchone() is not None

    def ingest_ledger_salt(self) -> bytes | None:
        """Read the store salt without creating a pre-ledger store's schema."""
        with self._write_lock:
            if not self._ingest_ledger_tables_exist():
                return None
            row = self._conn.execute("SELECT value FROM ledger_meta WHERE key='digest_salt'").fetchone()
            return bytes(row[0]) if row is not None else None

    def ingest_ledger_state(self) -> str:
        """A ledger without a salt is pre-ledger for migration purposes."""
        with self._write_lock:
            if not self._ingest_ledger_tables_exist():
                return "absent"
            return "ready" if self.ingest_ledger_salt() is not None else "salt_missing"

    # -- Host uid shadow bindings: droppable; canonical evidence for #1124 exclusions / #1403 audits --

    def _host_uid_table_exists(self) -> bool:
        with self._write_lock:
            if getattr(self, "_host_uid_schema_ready", False):
                return True
            if getattr(self, "_pending_host_uid_schema", False) and self._transaction_owner.owns_connection(self._conn):
                return True
            exists = bool(self._conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='host_uid_bindings'").fetchone())
            # A re-entrant read can see DDL that a failed commit will roll back.
            if not self._conn.in_transaction and not self._ingest_is_prelock():
                self._host_uid_schema_ready = exists
            return exists

    def _ensure_host_uid_schema(self) -> None:
        """On the first binding, NAMED step ``host_uid_bindings_v1``: no SCHEMA_VERSION bump, ``messages`` untouched."""
        self._sync_ingest_prelock()
        if getattr(self, "_host_uid_schema_ready", False):
            return
        if getattr(self, "_pending_host_uid_schema", False) and self._transaction_owner.owns_connection(self._conn):
            return
        def create(conn) -> None:  # plain ``execute`` in the write's own transaction (executescript would commit)
            for sql in (
                "CREATE TABLE IF NOT EXISTS host_uid_bindings (store_id INTEGER NOT NULL, uid TEXT NOT NULL, "
                "lineage_key TEXT NOT NULL, kind TEXT NOT NULL, binding_version INTEGER NOT NULL, proof_kind TEXT, "
                "created_at REAL, first_check TEXT, disagree_seen INTEGER NOT NULL DEFAULT 0)",
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_host_uid_canonical ON host_uid_bindings(lineage_key, uid) "
                "WHERE kind = 'canonical'",
                "CREATE INDEX IF NOT EXISTS idx_host_uid_store ON host_uid_bindings(store_id)",
                "CREATE INDEX IF NOT EXISTS idx_host_uid_lineage_uid ON host_uid_bindings(lineage_key, uid)",
            ):
                conn.execute(sql)
            mark_migration_step_complete(conn, "host_uid_bindings_v1")

        self._host_uid_write(create)
        # Uncommitted DDL must not survive rollback as a positive cache entry.
        self._host_uid_schema_ready = not self._transaction_owner.owns_connection(self._conn)
        if not self._host_uid_schema_ready:
            self._pending_host_uid_schema = True

    def host_uid_bindings_for(self, lineage_key: str, uids, kinds=("canonical", "version")) -> dict[str, list[tuple[int, str]]]:
        """``{uid: [(store_id, kind), ...]}`` of the ``kinds`` bindings (canonical and version: never ``engine``)."""
        uids, out, kinds = sorted(set(uids)), {}, tuple(kinds)
        if not uids or not self._host_uid_table_exists():
            return out
        for start in range(0, len(uids), 500):
            chunk = uids[start:start + 500]
            for uid, store_id, kind in self._conn.execute(
                f"SELECT uid, store_id, kind FROM host_uid_bindings WHERE lineage_key = ? AND uid IN "
                f"({','.join('?' * len(chunk))}) AND kind IN ({','.join('?' * len(kinds))}) ORDER BY rowid",
                [lineage_key, *chunk, *kinds],
            ):
                out.setdefault(str(uid), []).append((int(store_id), str(kind)))
        return out

    def stuck_window_uid_witnesses(self, lineage_key: str | None, uids, sessions=None) -> dict[str, int]:
        """Only a single canonical stored_new binding for both the uid and its row qualifies.

        When ``sessions`` is provided, both the candidate row and any competing binding for the same
        lineage/uid must live in those sessions (missing message rows still fail closed).
        """
        if not lineage_key or not uids or not self._host_uid_table_exists():
            return {}
        scope_json = None
        if sessions is not None:
            scope = sorted({str(s) for s in sessions if s})
            if not scope:
                return {}
            scope_json = json.dumps(scope)
        scoped = scope_json is not None
        cte = "WITH scope(session_id) AS (SELECT value FROM json_each(?)) " if scoped else ""
        row_join = "JOIN messages bm ON bm.store_id = b.store_id " if scoped else ""
        row_scope = "AND bm.session_id IN (SELECT session_id FROM scope) " if scoped else ""
        other_join = "LEFT JOIN messages om ON om.store_id = other.store_id " if scoped else ""
        other_scope = "AND (om.store_id IS NULL OR om.session_id IN (SELECT session_id FROM scope))" if scoped else ""
        scope_args = (scope_json,) if scoped else ()
        uids, out = sorted(set(uids)), {}
        for start in range(0, len(uids), 500):
            chunk = uids[start:start + 500]
            sql = (
                f"{cte}SELECT b.uid, b.store_id FROM host_uid_bindings b {row_join}"
                f"WHERE b.lineage_key = ? AND b.uid IN ({','.join('?' * len(chunk))}) "
                "AND b.kind = 'canonical' AND b.proof_kind = 'stored_new' "
                f"{row_scope}"
                "AND NOT EXISTS (SELECT 1 FROM host_uid_bindings other "
                "WHERE other.store_id = b.store_id AND other.rowid != b.rowid) "
                f"AND NOT EXISTS (SELECT 1 FROM host_uid_bindings other {other_join}"
                "WHERE other.lineage_key = b.lineage_key AND other.uid = b.uid AND other.rowid != b.rowid "
                f"{other_scope})"
            )
            for uid, store_id in self._conn.execute(sql, [*scope_args, lineage_key, *chunk]):
                out[uid] = int(store_id)
        return out

    def host_uid_uids_of_stores(self, lineage_key: str, store_ids, kinds=("canonical", "version"),
                                *, require_disagree: bool = False) -> dict[int, set[str]]:
        """``{store_id: {uid, ...}}`` in a lineage; #1124 requests canonical twins, all bindings for copies."""
        ids, out = sorted({int(sid) for sid in store_ids}), {}
        for start in range(0, len(ids) if self._host_uid_table_exists() else 0, 500):
            chunk = ids[start:start + 500]
            for store_id, uid in self._conn.execute(
                f"SELECT store_id, uid FROM host_uid_bindings INDEXED BY idx_host_uid_store "
                f"WHERE store_id IN ({','.join('?' * len(chunk))}) "
                f"AND lineage_key = ? AND kind IN ({','.join('?' * len(kinds))}) "
                "AND (? = 0 OR disagree_seen = 1)", [*chunk, lineage_key, *kinds, int(require_disagree)]):
                out.setdefault(int(store_id), set()).add(str(uid))
        return out

    def record_host_uid_checks(self, lineage_key: str, checks) -> None:
        """Gate (per binding): ``[(uid, store_id, agree)]`` sets ``first_check`` once; a disagreement is sticky."""
        checks = [(uid, sid, ok) for uid, sid, ok in checks if sid is not None]
        if not checks or not self._host_uid_table_exists():
            return
        self._host_uid_write(lambda conn: conn.executemany(
            "UPDATE host_uid_bindings SET first_check = COALESCE(first_check, ?), disagree_seen = MAX(disagree_seen, ?) "
            "WHERE lineage_key = ? AND uid = ? AND store_id = ? AND kind IN ('canonical', 'version')",
            [("agree" if ok else "disagree", 0 if ok else 1, lineage_key, uid, int(sid)) for uid, sid, ok in checks]))

    def host_uid_gate(self) -> list[tuple[int, int]]:
        """Per lineage, most checked first: ``(checked, agree)``, agree = first check agreed and never disagreed."""
        return [(int(c), int(a or 0)) for c, a in self._conn.execute(
            "SELECT COUNT(*), SUM(first_check = 'agree' AND disagree_seen = 0) FROM host_uid_bindings "
            "WHERE first_check IS NOT NULL AND kind IN ('canonical', 'version') GROUP BY lineage_key ORDER BY 1 DESC")] if self._host_uid_table_exists() else []

    def add_host_uid_bindings(self, lineage_key: str, rows) -> Optional[float]:
        """Insert unseen bindings and return the timestamp of this insert batch."""
        rows = list(rows)
        if not rows:
            return None
        self._ensure_host_uid_schema()
        now = time.time()
        self._host_uid_write(lambda conn: conn.executemany(
            "INSERT OR IGNORE INTO host_uid_bindings(store_id, uid, lineage_key, kind, binding_version, "
            "proof_kind, created_at) SELECT ?, ?, ?, ?, 1, ?, ? WHERE NOT EXISTS (SELECT 1 FROM "
            "host_uid_bindings WHERE store_id = ? AND uid = ? AND lineage_key = ? AND kind = ?)",
            [(int(store_id), uid, lineage_key, kind, proof_kind, now, int(store_id), uid, lineage_key, kind)
             for store_id, uid, kind, proof_kind in rows]))
        return now

    def _host_uid_write(self, write: Callable[[sqlite3.Connection], Any]) -> None:
        """Join the explicit owner, otherwise retain the standalone shadow boundary.

        An unowned open transaction is still refused: never commit or roll back
        another caller's work.
        """
        conn = self._conn
        with self._write_lock:
            if conn.in_transaction and not self._transaction_owner.owns_connection(conn):
                raise sqlite3.OperationalError("host-uid shadow write skipped: the connection is in a transaction")
            with self.atomic(immediate=True):
                write(conn)

    def count_host_uid_bindings(self, kinds=("canonical", "version", "alias_candidate")) -> Optional[int]:
        kinds = tuple(kinds)
        return int(self._conn.execute(f"SELECT COUNT(*) FROM host_uid_bindings WHERE kind IN "
                                      f"({','.join('?' * len(kinds))})", kinds).fetchone()[0]) \
            if self._host_uid_table_exists() else None

    # -- #1931 delegated-child lineage: additive, created on the first link --

    def _session_lineage_table_exists(self) -> bool:
        with self._write_lock:
            if getattr(self, "_session_lineage_schema_ready", False):
                return True
            exists = bool(self._conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='session_lineage'").fetchone())
            # A re-entrant read can see DDL that a failed commit will roll back.
            if not self._conn.in_transaction:
                self._session_lineage_schema_ready = exists
            return exists

    def record_session_lineage(self, child_session_id: str, parent_session_id: str, *, source: str,
                               child_subagent_id: str = "", parent_subagent_id: str = "",
                               child_role: str = "") -> None:
        """INSERT OR IGNORE in its own transaction, so the first link wins. The table is the NAMED step
        ``session_lineage_v1``: no SCHEMA_VERSION bump, no existing table touched."""
        conn = self._conn
        with self._write_lock:
            if conn.in_transaction:
                raise sqlite3.OperationalError("session lineage write skipped: the connection is in a transaction")
            with self.atomic(immediate=True):
                if not getattr(self, "_session_lineage_schema_ready", False):
                    conn.execute(
                        "CREATE TABLE IF NOT EXISTS session_lineage (child_session_id TEXT PRIMARY KEY, "
                        "parent_session_id TEXT NOT NULL, child_subagent_id TEXT, parent_subagent_id TEXT, "
                        "child_role TEXT, source TEXT NOT NULL, created_at REAL)")
                    conn.execute("CREATE INDEX IF NOT EXISTS idx_session_lineage_parent "
                                 "ON session_lineage(parent_session_id)")
                    mark_migration_step_complete(conn, "session_lineage_v1")
                conn.execute(
                    "INSERT OR IGNORE INTO session_lineage(child_session_id, parent_session_id, child_subagent_id, "
                    "parent_subagent_id, child_role, source, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (child_session_id, parent_session_id, child_subagent_id or None, parent_subagent_id or None,
                     child_role or None, source, time.time()))
            self._session_lineage_schema_ready = True

    def session_lineage_parents(self, session_ids: Iterable[str]) -> dict[str, str]:
        """``{child_session_id: parent_session_id}`` for the ids that are recorded children."""
        ids, out = sorted({str(sid) for sid in session_ids if sid}), {}
        for start in range(0, len(ids) if ids and self._session_lineage_table_exists() else 0, 500):
            chunk = ids[start:start + 500]
            out.update((str(child), str(parent)) for child, parent in self._conn.execute(
                f"SELECT child_session_id, parent_session_id FROM session_lineage WHERE child_session_id IN "
                f"({','.join('?' * len(chunk))})", chunk))
        return out

    def session_lineage_descendants(self, session_id: str, limit: int = 64) -> list[str]:
        """Children of ``session_id`` and their children (at most 8 levels and ``limit`` ids), newest link first."""
        if not session_id or not self._session_lineage_table_exists():
            return []
        rows = self._conn.execute(
            "WITH RECURSIVE tree(id, depth, created_at) AS ("
            "SELECT child_session_id, 1, created_at FROM session_lineage WHERE parent_session_id = ? "
            "UNION SELECT link.child_session_id, tree.depth + 1, link.created_at FROM session_lineage AS link "
            "JOIN tree ON link.parent_session_id = tree.id WHERE tree.depth < 8) "
            "SELECT id FROM tree WHERE id != ? GROUP BY id ORDER BY MAX(created_at) DESC LIMIT ?",
            (session_id, session_id, int(limit))).fetchall()
        return [str(row[0]) for row in rows]

    def find_rows_by_observed_at(
        self, conversation_id: str, session_ids: List[str], observed_ats: List[float], *, ensure_schema: bool = True,
    ) -> List[Dict[str, Any]]:
        """Rows of ``session_ids`` in ``conversation_id`` whose host ``observed_at`` is one of
        ``observed_ats``, plus rows carrying one of them as a recorded alternate stamp, in store order
        (indexed; bounded by the distinct stamps asked for)."""
        values, sessions = sorted(set(observed_ats)), set(session_ids)
        if not values or not sessions:
            return _ObservedAtRows([], {})
        if ensure_schema:
            self._ensure_identity_anchor_schema()
        read_aliases = ensure_schema or self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='message_relations'"
        ).fetchone()
        found: dict[tuple[int, float], Dict[str, Any]] = {}
        canonical_stamps = {}
        for start in range(0, len(values), 500):
            chunk = values[start:start + 500]
            marks = ",".join("?" * len(chunk))
            rows = self._conn.execute(  # a row stored before its session had a conversation id carries ''
                f"SELECT {_MESSAGE_SELECT_COLUMNS} FROM messages WHERE conversation_id IN (?, '') AND observed_at IN ({marks})",
                [_normalize_conversation_id_value(conversation_id), *chunk],
            ).fetchall()
            aliased = self._conn.execute(  # an alias names a row of exactly this conversation ('' is not a wildcard)
                "SELECT r.store_id, r.observed_at FROM message_relations r JOIN messages m ON m.store_id = r.store_id "
                f"WHERE r.kind = 'alt_stamp' AND r.observed_at IN ({marks}) AND m.conversation_id = ?",
                [*chunk, _normalize_conversation_id_value(conversation_id)],
            ).fetchall() if read_aliases else ()
            for r in rows:
                row = self._row_to_dict(r)
                if str(row.get("session_id") or "") in sessions:
                    canonical_stamps[int(row["store_id"])] = row.get("observed_at")
                    found[(int(row["store_id"]), float(row["observed_at"]))] = row
            batch = self.get_batch(sorted({int(store_id) for store_id, _stamp in aliased}))
            for store_id, stamp in aliased:  # the one occurrence an H1 unstable stamp was proven for (R5)
                row = batch.get(int(store_id))
                if row is not None and str(row.get("session_id") or "") in sessions:
                    canonical_stamps[int(store_id)] = row.get("observed_at")
                    found[(int(store_id), float(stamp))] = {**row, "observed_at": float(stamp)}
        return _ObservedAtRows([found[key] for key in sorted(found)], canonical_stamps)

    def find_user_texts_at(self, conversation_id: str, session_id: str, observed_ats: List[float]) -> Dict[float, List[str]]:
        """``{observed_at: [text, ...]}`` of the session's user rows whose own host clock is one of ``observed_ats``, in
        store order. Waits for an open ingest of another thread: a row it takes back was never there. Goes by the clock when
        the index for it is there (made for the identity anchor, on first use, maybe by an earlier process), else by the
        session."""
        found: Dict[float, List[str]] = {}
        values = sorted(set(observed_ats))
        with self._write_lock:
            for start in range(0, len(values), 500):
                chunk = values[start:start + 500]
                params = [_normalize_conversation_id_value(conversation_id), session_id, *chunk]
                sql = (
                    "SELECT observed_at, content FROM messages INDEXED BY {} WHERE conversation_id IN (?, '') "
                    f"AND session_id = ? AND role = 'user' AND observed_at IN ({','.join('?' * len(chunk))}) ORDER BY store_id"
                )
                try:
                    rows = self._conn.execute(sql.format("idx_msg_conversation_observed"), params)
                except sqlite3.OperationalError as exc:  # not made yet: a statement that names it is not prepared
                    if "no such index" not in str(exc):
                        raise
                    rows = self._conn.execute(sql.format("idx_msg_session"), params)
                for observed_at, text in rows:
                    found.setdefault(observed_at, []).append(text or "")
        return found

    def add_message_relations(self, groups: List[List[tuple]]) -> int:
        """Append relation GROUPS; each group is ``[(store_id, kind, related_store_id, ordinal,
        observed_at), ...]`` sharing one ``created_at`` (its group key). A group identical to a recorded
        one (same head, kind, stamp and members) is not added again."""
        groups = [group for group in groups if group]
        if not groups:
            return 0
        self._ensure_identity_anchor_schema()
        added = 0
        with self._write_lock:
            for group in groups:
                store_id, kind, _related, _ordinal, observed_at = group[0]
                members = sorted((ordinal, related) for _s, _k, related, ordinal, _o in group)
                existing: dict[Any, list] = {}
                for created_at, ordinal, related in self._conn.execute(
                    "SELECT created_at, ordinal, related_store_id FROM message_relations "
                    "WHERE store_id = ? AND kind = ? AND observed_at IS ?",
                    (int(store_id), kind, observed_at),
                ):
                    existing.setdefault(created_at, []).append((ordinal, related))
                if any(sorted(found) == members for found in existing.values()):
                    continue
                created_at = max(time.time(), float(max(existing, default=0) or 0) + 1e-6)
                self._conn.executemany(
                    "INSERT INTO message_relations (store_id, kind, related_store_id, ordinal, observed_at, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    [(int(s), k, r, o, ob, created_at) for s, k, r, o, ob in group],
                )
                added += len(group)
            self._commit()
        return added

    def get_carried_stamp_ids(self, store_ids: List[int], *, connection=None, session_ids=None, batched=False) -> set[int]:
        """Read carried-time provenance without creating schema or changing rows.

        A caller's read-only connection keeps recall's existing deadline policy.
        Stores predating the optional relation table have no carried markers.
        """
        ids = sorted({int(i) for i in store_ids})
        conn = connection if connection is not None else self._conn
        if batched:
            known = getattr(self, '_memory_relation_connections', {})
            self._memory_relation_connections = known
            generations = getattr(self, '_memory_relation_generations', {})
            self._memory_relation_generations = generations
            data_version = None
            if known.get(conn) is False:
                data_version = (conn.total_changes, conn.execute("PRAGMA data_version").fetchone()[0])
                if generations.get(conn) != data_version:
                    known.pop(conn, None)
                    generations.pop(conn, None)
            available = (conn in self._carried_relation_connections or known.get(conn, False)
                         or conn is self._conn and getattr(self, "_pending_relation_schema", False)
                         and self._transaction_owner.owns_connection(conn))
            if not available and conn not in known:
                available = bool(conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='message_relations'"
                ).fetchone())
                if not available or not conn.in_transaction or not self._transaction_owner.owns_connection(conn):
                    known[conn] = available
                    if not available:
                        generations[conn] = (
                            data_version if data_version is not None
                            else (conn.total_changes, conn.execute("PRAGMA data_version").fetchone()[0])
                        )
            relation = ('message_relations' if available
                        else '(SELECT NULL AS store_id, NULL AS kind)')
            return {int(r[0]) for r in conn.execute(
                f"SELECT store_id FROM {relation} WHERE kind='carried_stamp' "
                "AND store_id IN (SELECT value FROM json_each(?))", (json.dumps(ids),))}
        if not (ids or session_ids):
            return set()
        if conn not in self._carried_relation_connections:
            if not conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='message_relations'"
            ).fetchone():
                return set()
            if conn is self._conn and not conn.in_transaction:
                self._carried_relation_connections.add(conn)
                getattr(self, "_memory_relation_connections", {}).pop(conn, None)
                getattr(self, "_memory_relation_generations", {}).pop(conn, None)
        if session_ids:
            # Collect the entire candidate ID set in SQL before session formatting,
            # including neighbors later rejected by the payload budget.
            return {int(row[0]) for row in conn.execute(
                "SELECT store_id FROM message_relations WHERE kind = 'carried_stamp' "
                "AND store_id IN (SELECT store_id FROM messages WHERE session_id IN ("
                + ",".join("?" for _ in session_ids) + "))", session_ids)}
        found: set[int] = set()
        for start in range(0, len(ids), 500):
            chunk = ids[start:start + 500]
            found.update(int(row[0]) for row in conn.execute(
                "SELECT store_id FROM message_relations WHERE kind = 'carried_stamp' "
                f"AND store_id IN ({','.join('?' * len(chunk))})", chunk))
        return found

    def get_message_relations(self, store_ids: List[int], kind: str, *, related: bool = False) -> List[Dict[str, Any]]:
        """Relation rows of ``kind`` whose ``store_id`` (or ``related_store_id``) is in ``store_ids``."""
        ids = sorted({int(i) for i in store_ids})
        if not ids:
            return []
        self._ensure_identity_anchor_schema()
        column, out = ("related_store_id" if related else "store_id"), []
        for start in range(0, len(ids), 500):
            chunk = ids[start:start + 500]
            out += [dict(zip(("store_id", "kind", "related_store_id", "ordinal", "observed_at", "created_at"), r))
                    for r in self._conn.execute(
                        "SELECT store_id, kind, related_store_id, ordinal, observed_at, created_at FROM message_relations "
                        f"WHERE kind = ? AND {column} IN ({','.join('?' * len(chunk))}) ORDER BY relation_id",
                        [kind, *chunk])]
        return out

    def backfill_observed_at(self, store_id: int, observed_at: float) -> bool:
        """R5: set a NULL ``observed_at`` from a proven later host copy; never overwrites a value."""
        with self._write_lock:
            cur = self._conn.execute(
                "UPDATE messages SET observed_at = ?, observed_at_source = 'host_message_timestamp' "
                "WHERE store_id = ? AND observed_at IS NULL",
                (float(observed_at), int(store_id)),
            )
            if cur.rowcount > 0:
                updated = self._conn.execute(
                    "SELECT store_id, session_id, observed_at FROM messages WHERE store_id = ?",
                    (int(store_id),),
                ).fetchone()
                if updated is not None:
                    updated_id, session_id, stored_stamp = updated
                    if stored_stamp is not None:
                        _record_event_refresh(self._conn, session_id, updated_id)
            self._commit()
            return cur.rowcount > 0

    def backfill_observed_at_many(self, pairs) -> int:
        """R5: batch proven ``(store_id, stamp)`` backfills, never overwriting a value."""
        rows = [(float(stamp), int(store_id)) for store_id, stamp in pairs]
        if not rows:  # no commit: an empty pass must not commit a caller's open transaction (the per-row loop did not)
            return 0

        def write():
            refresh = {}
            filled = 0
            for row in rows:
                updated = self._conn.execute(
                    "UPDATE messages SET observed_at = ?, observed_at_source = 'host_message_timestamp' "
                    "WHERE store_id = ? AND observed_at IS NULL RETURNING store_id, session_id, observed_at",
                    row,
                ).fetchone()
                if updated is not None:
                    filled += 1
                    store_id, session_id, observed_at = updated
                    if observed_at is not None:
                        refresh[session_id] = max(refresh.get(session_id, store_id), store_id)
            for session_id, store_id in refresh.items():
                _record_event_refresh(self._conn, session_id, store_id)
            return filled

        with self._write_lock:
            if self._transaction_owner.owns_connection(self._conn):
                return write()
            with self._conn:
                return write()

    def has_session_messages(self, session_id: str) -> bool:
        """Whether a session contains any messages, without counting them."""
        return bool(self._conn.execute(
            "SELECT EXISTS(SELECT 1 FROM messages WHERE session_id = ?)",
            (session_id,),
        ).fetchone()[0])

    def externalized_refs_of_session(self, session_id: str) -> set[str]:
        """The saved-output file names that the session's rows hold (#3661)."""
        return {ref for row in self._conn.execute(
            "SELECT content, tool_calls FROM messages WHERE session_id = ? "
            "AND (content LIKE '%; ref=%' OR tool_calls LIKE '%; ref=%')", (session_id,),
        ) for text in row for ref in extract_externalized_refs(text)}

    def get_session_count(self, session_id: str) -> int:
        """Count messages in a session."""
        row = self._conn.execute(
            "SELECT COUNT(*) FROM messages WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        return row[0] if row else 0

    def get_session_token_total(self, session_id: str) -> int:
        """Sum of token estimates for a session."""
        row = self._conn.execute(
            "SELECT COALESCE(SUM(token_estimate), 0) FROM messages WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        return row[0] if row else 0

    def get_source_stats(self, session_id: str | None = None) -> Dict[str, int]:
        """Return raw source-bucket counts for diagnostics."""
        where = ""
        args: list[Any] = []
        if session_id is not None:
            where = "WHERE session_id = ?"
            args.append(session_id)

        legacy_blank_clause = _legacy_blank_source_clause("source")
        query = f"""
            SELECT COUNT(*) AS messages_total,
                   COALESCE(SUM(CASE WHEN source = ? THEN 1 ELSE 0 END), 0) AS normalized_unknown_messages,
                   COALESCE(SUM(CASE WHEN {legacy_blank_clause} THEN 1 ELSE 0 END), 0) AS legacy_blank_source_messages,
                   COALESCE(SUM(CASE WHEN NOT {legacy_blank_clause} AND source != ? THEN 1 ELSE 0 END), 0) AS attributed_messages
            FROM messages
            {where}
            """
        query_args: list[Any] = [_UNKNOWN_SOURCE, _UNKNOWN_SOURCE, *args]
        row = self._conn.execute(query, query_args).fetchone()

        messages_total = int(row[0] or 0) if row else 0
        normalized_unknown = int(row[1] or 0) if row else 0
        legacy_blank = int(row[2] or 0) if row else 0
        attributed = int(row[3] or 0) if row else 0
        return {
            "messages_total": messages_total,
            "attributed_messages": attributed,
            "normalized_unknown_messages": normalized_unknown,
            "legacy_blank_source_messages": legacy_blank,
            "effective_unknown_messages": normalized_unknown + legacy_blank,
        }

    def scan_session_cleanup_stats(self) -> List[tuple]:
        """Per-session ``(session_id, message_count, token_total, node_count)``
        rows across messages and summary nodes, for ``/lcm doctor clean``
        candidate scanning. Callers own the pattern/protection policy."""
        return self._conn.execute(
            """
            WITH session_ids AS (
                SELECT session_id FROM messages
                UNION
                SELECT session_id FROM summary_nodes
            ),
            message_stats AS (
                SELECT session_id,
                       COUNT(*) AS message_count,
                       COALESCE(SUM(token_estimate), 0) AS token_total
                FROM messages
                GROUP BY session_id
            ),
            node_stats AS (
                SELECT session_id, COUNT(*) AS node_count
                FROM summary_nodes
                GROUP BY session_id
            )
            SELECT s.session_id,
                   COALESCE(m.message_count, 0) AS message_count,
                   COALESCE(m.token_total, 0) AS token_total,
                   COALESCE(n.node_count, 0) AS node_count
            FROM session_ids s
            LEFT JOIN message_stats m ON m.session_id = s.session_id
            LEFT JOIN node_stats n ON n.session_id = s.session_id
            ORDER BY s.session_id
            """
        ).fetchall()

    def scan_session_retention_stats(self, session_id: str) -> List[tuple]:
        """Per-session activity/token stats for one session (messages + summary
        nodes), for ``/lcm doctor retention`` scanning. Callers own the
        staleness/protection policy."""
        return self._conn.execute(
            """
            WITH session_ids AS (
                SELECT session_id FROM messages WHERE session_id = ?
                UNION
                SELECT session_id FROM summary_nodes WHERE session_id = ?
            ),
            message_stats AS (
                SELECT session_id,
                       COUNT(*) AS message_count,
                       COALESCE(SUM(token_estimate), 0) AS token_total,
                       MIN(timestamp) AS first_message_at,
                       MAX(timestamp) AS last_message_at
                FROM messages WHERE session_id = ?
                GROUP BY session_id
            ),
            node_stats AS (
                SELECT session_id,
                       COUNT(*) AS node_count,
                       COALESCE(SUM(token_count), 0) AS node_token_total,
                       MIN(COALESCE(earliest_at, created_at)) AS first_node_at,
                       MAX(COALESCE(latest_at, created_at)) AS last_node_at
                FROM summary_nodes WHERE session_id = ?
                GROUP BY session_id
            )
            SELECT s.session_id,
                   COALESCE(m.message_count, 0) AS message_count,
                   COALESCE(m.token_total, 0) AS token_total,
                   COALESCE(n.node_count, 0) AS node_count,
                   COALESCE(n.node_token_total, 0) AS node_token_total,
                   m.first_message_at,
                   m.last_message_at,
                   n.first_node_at,
                   n.last_node_at
            FROM session_ids s
            LEFT JOIN message_stats m ON m.session_id = s.session_id
            LEFT JOIN node_stats n ON n.session_id = s.session_id
            WHERE s.session_id = ?
            ORDER BY s.session_id
            """,
            (session_id,) * 5,
        ).fetchall()

    def get_source_normalization_plan(self) -> Dict[str, Any]:
        """Return a dry-run plan for normalizing legacy blank source values."""
        stats_before = self.get_source_stats()
        blank_clause = _legacy_blank_source_clause("source")
        row = self._conn.execute(
            f"""
            SELECT COUNT(*) AS would_update_messages,
                   COUNT(DISTINCT session_id) AS affected_sessions
            FROM messages
            WHERE {blank_clause}
            """
        ).fetchone()
        would_update = int(row[0] or 0) if row else 0
        affected_sessions = int(row[1] or 0) if row else 0
        return {
            "target_source": _UNKNOWN_SOURCE,
            "would_update_messages": would_update,
            "affected_sessions": affected_sessions,
            "stats_before": stats_before,
        }

    def normalize_legacy_blank_sources(self) -> Dict[str, Any]:
        """Normalize legacy NULL/blank source rows to the explicit unknown bucket."""
        stats_before = self.get_source_stats()
        blank_clause = _legacy_blank_source_clause("source")
        with self.atomic():
            cur = self._conn.execute(
                f"UPDATE messages SET source = ? WHERE {blank_clause}",
                (_UNKNOWN_SOURCE,),
            )
        updated = cur.rowcount if cur.rowcount is not None else 0
        stats_after = self.get_source_stats()
        return {
            "target_source": _UNKNOWN_SOURCE,
            "updated_messages": int(updated),
            "stats_before": stats_before,
            "stats_after": stats_after,
        }

    def get_time_bounds(self, store_ids: List[int]) -> tuple[float | None, float | None]:
        if not store_ids:
            return None, None
        placeholders = ",".join("?" * len(store_ids))
        row = self._conn.execute(
            f"SELECT MIN(timestamp), MAX(timestamp) FROM messages WHERE store_id IN ({placeholders})",
            store_ids,
        ).fetchone()
        if not row:
            return None, None
        return row[0], row[1]

    def get_time_bounds_json(self, store_ids: List[int]) -> tuple[float | None, float | None]:
        """Read time bounds for a large source list using one SQL parameter."""
        return self._conn.execute(
            "SELECT MIN(timestamp), MAX(timestamp) FROM messages "
            "WHERE store_id IN (SELECT value FROM json_each(?))",
            (json.dumps(store_ids),),
        ).fetchone()

    # -- Metadata key/value JSON --------------------------------------------

    def read_metadata_json(self, key: str) -> Any:
        """Return the JSON-decoded value stored under ``key`` in the metadata table.

        Returns ``None`` when the connection is closed, the key is absent, or the
        stored value is empty. JSON decoding is deliberately *not* wrapped: a
        malformed value raises, so callers keep the ``try``/``except`` scoping
        that decides whether one bad key aborts a multi-key load or is skipped.
        Reads are unlocked, matching the store's other read paths (``_write_lock``
        guards writes only).
        """
        conn = self._conn
        if conn is None:
            return None
        row = conn.execute(
            "SELECT value FROM metadata WHERE key = ?",
            (key,),
        ).fetchone()
        if not row or not row[0]:
            return None
        return canonical_value(json.loads(str(row[0])))

    def read_metadata_json_many(self, keys: list[str]) -> Dict[str, Any]:
        """Batch ``read_metadata_json``: {key: value}; malformed values are skipped."""
        conn, found = self._conn, {}
        for start in range(0, len(keys) if conn is not None else 0, 500):
            chunk = keys[start:start + 500]
            query = f"SELECT key, value FROM metadata WHERE key IN ({','.join('?' * len(chunk))})"
            for key, value in conn.execute(query, chunk):
                try:
                    found[key] = canonical_value(json.loads(str(value))) if value else None
                except ValueError:
                    continue
        return found

    def write_metadata_json(
        self,
        keys: list[str],
        serialized: str,
        *,
        skip_unchanged: bool = False,
    ) -> bool:
        """Write the pre-serialized JSON string ``serialized`` to every key in ``keys``.

        Serialization stays with the caller so it keeps control of ``sort_keys``
        and payload shape. Runs under the store write lock and issues at most one
        commit. With ``skip_unchanged=True`` a key already holding ``serialized``
        is left untouched and the commit is skipped entirely when nothing changed
        -- the ingest-hot-path optimization used by the placeholder count/ordinal
        writers. Returns ``True`` if any key was written.
        """
        conn = self._conn
        if conn is None:
            return False
        wrote = False
        with self._write_lock:
            if any(key.startswith("folded_tail_lineage:") for key in keys):
                # Disable for the remainder of this attempt, including failed
                # writes and enclosing savepoint rollbacks. A value read after
                # a write must never survive rollback of that write.
                self._ingest_folded_tail_reads = None
            for key in keys:
                if skip_unchanged:
                    existing = conn.execute(
                        "SELECT value FROM metadata WHERE key = ?", (key,)
                    ).fetchone()
                    if existing is not None and existing[0] == serialized:
                        continue
                conn.execute(
                    """
                    INSERT INTO metadata(key, value)
                    VALUES(?, ?)
                    ON CONFLICT(key) DO UPDATE SET value = excluded.value
                    """,
                    (key, serialized),
                )
                wrote = True
            if wrote:
                self._commit()
        return wrote

    def _commit(self) -> None:
        """Commit a standalone helper; an enclosing atomic block owns its commit."""
        self._transaction_owner.commit(self._conn)
        self._flush_trigrams()

    def _catch_up_for_search(self, deadline: float = math.inf) -> bool:
        # Leave room for a page and the search itself. A busy writer owns even the connection's reads.
        if getattr(self, "_trigram_readonly", False):
            return not trigram_tail(self._conn)
        if deadline - time.monotonic() < 0.1 or not self._write_lock.acquire(blocking=False):
            dispatch_background_stem_backfill(self.db_identity, build_message_trigram_fts_spec(self._write_lock))
            return False
        try:
            if not trigram_tail(self._conn):
                return True
            if self._conn.in_transaction or self._conn.execute("PRAGMA query_only").fetchone()[0]:
                return False
            with _temporary_sqlite_busy_timeout([self._conn], 50):
                if catch_up_trigrams(self._conn, build_message_trigram_fts_spec()):
                    return True
            self._index_after_turn()
            return False
        finally:
            self._write_lock.release()

    def _index_after_turn(self) -> None:
        if self._trigram_usable and trigram_tail(self._conn):
            dispatch_background_stem_backfill(self._conn, build_message_trigram_fts_spec(self._write_lock))

    def _flush_trigrams(self):
        # Even SQLITE_FULL can roll the transaction back. Wait for the outermost commit.
        conn = self._conn
        if not getattr(self, "_trigram_usable", False):
            return
        if self.db_identity in _failed_trigrams or conn.in_transaction:
            return
        try:
            # A Python callback from a trigger could deadlock a reader on this shared connection (#2293).
            if not conn.execute("SELECT 1 FROM tri_changes LIMIT 1").fetchone():
                return
            # On SQLite with the WAL-reset bug held_checkpoint only permits PASSIVE. Let SQLite
            # retire the old frames on the next write, unless a reader still needs them.
            limit = conn.execute("PRAGMA journal_size_limit").fetchone()[0]
            with suppress(sqlite3.Error):
                held_checkpoint(conn, wait=0)
            conn.execute("PRAGMA journal_size_limit=0")
            try:
                with conn:
                    conn.execute("BEGIN IMMEDIATE")
                    conn.execute("""INSERT INTO messages_fts_tri(messages_fts_tri, rowid, content)
                        SELECT 'delete', id, prior || '  ' FROM tri_changes WHERE prior IS NOT NULL
                        AND id IN (SELECT id FROM messages_fts_tri_docsize)""")
                    conn.execute("""INSERT INTO messages_fts_tri(rowid, content)
                        SELECT store_id, content FROM messages_tri_text WHERE store_id IN (SELECT id FROM tri_changes)
                        AND store_id NOT IN (SELECT id FROM messages_fts_tri_docsize)""")
                    conn.execute("DELETE FROM tri_changes")
            finally:
                conn.execute(f"PRAGMA journal_size_limit={limit}")
            with suppress(sqlite3.Error), _temporary_sqlite_busy_timeout([conn], 0):
                held_checkpoint(conn, wait=0, mode="TRUNCATE")
        except sqlite3.Error as exc:
            with suppress(sqlite3.Error), _temporary_sqlite_busy_timeout([conn], 50):
                with conn:
                    conn.execute("UPDATE metadata SET value='reset' WHERE key='fts_tri_state'")
                    conn.execute("DELETE FROM tri_changes")
                if conn.execute("SELECT 1 FROM messages_fts_tri_data WHERE id=1").fetchone():
                    dispatch_background_stem_backfill(conn, build_message_trigram_fts_spec(self._write_lock))
                    return
            self._trigram_usable = False
            _failed_trigrams.add(self.db_identity)
            logger.warning("Trigram writes disabled until restart: %s", exc)
            with suppress(sqlite3.Error):
                for event in ("update", "delete"):
                    conn.execute(f"DROP TRIGGER IF EXISTS temp.msg_fts_tri_{event}")

    def _ingest_transaction_lost(self, conn=None):
        """True when a required transaction is gone (SQLite aborted it). A lazy ingest attempt before its first
        write has none by design (#2293)."""
        conn = self._conn if conn is None else conn
        return not conn.in_transaction and not (conn is self._conn and self._ingest_is_prelock())

    def _ingest_is_prelock(self):
        state = self._ingest_prelock_state
        return state is not None and state.phase == "prelock" and state.thread == threading.get_ident()

    def _ingest_prelock_before_begin(self) -> None:
        """Test seam immediately before foreground admission, in either mode."""

    def _ingest_write_generation(self):
        return (*self.write_generation(), self._conn.execute("PRAGMA schema_version").fetchone()[0])

    def _acquire_ingest_prelock(self):
        self._sync_ingest_prelock()
        if not self._ingest_is_prelock():
            return
        state = self._ingest_prelock_state
        self._begin_ingest_prelock(state)

    def _begin_ingest_prelock(self, state):
        """Explicit admission, also used after discarding implicit writes."""
        conn = self._conn
        if state.begin_failed is not None:
            raise state.begin_failed
        if conn.in_transaction:  # sync and restart end every implicit transaction before this point
            raise _SqliteSavepointError("Foreground ingest transaction lost before BEGIN")
        trace = getattr(conn, "_lcm_trace", None)
        if trace is not None:
            trace.ingest_admission = True
        try:
            type(self)._ingest_prelock_before_begin(self)
            with (_temporary_sqlite_busy_timeout([conn], 0) if state.busy_budget_spent else nullcontext()):
                conn.execute("BEGIN IMMEDIATE")
        except BaseException as exc:
            state.begin_failed = exc
            raise
        finally:
            if trace is not None:
                trace.ingest_admission = False
        state.start_timer()
        state.timing["acquired_at"] = time.perf_counter()
        conn.execute("SAVEPOINT lcm_ingest_attempt")
        state.phase = "acquired"
        self.ingest_prelock_counts["acquired"] += 1
        if self._ingest_write_generation() != state.G0 or state.poisoned:
            state.reclassify_pending = True
            raise _IngestReclassify()
        for scope in state.scopes:
            if not scope["uncovered"]:
                conn.execute("SAVEPOINT lcm_ingest")
                scope["materialized"] = True

    def _sync_ingest_prelock(self):
        """Promote Python's implicit write transaction before any owner control."""
        state, conn = self._ingest_prelock_state, self._conn
        if not self._ingest_is_prelock():  # only the attempt's own thread acts on it
            return
        if not conn.in_transaction:
            state.T_clean, state.clean_at = conn.total_changes, time.perf_counter()
            if state.T_clean != state.G0[0] and not state.poisoned:
                logger.warning("LCM foreground ingest saw a write outside its transaction; reclassifying")
                self._ingest_prelock_write_failed(sqlite3.DatabaseError("write outside ingest transaction"))
            return
        # Python began before DML since the last clean control point. All scopes
        # already open there lack a real savepoint covering those writes.
        for scope in state.scopes:
            scope["uncovered"] = True
        # Even an invalid implicit transaction held the writer lock. Record it
        # before validation can roll it back and restart the attempt.
        state.start_timer(state.clean_at)
        state.timing["acquired_at"] = state.clean_at
        valid = (state.T_clean == state.G0[0] and not state.poisoned
                 and self._ingest_write_generation()[1:] == state.G0[1:])
        if not valid:
            # Implicit writes precede our attempt savepoint. Discard them before
            # explicit acquisition and reclassification (the implicit-path D3 exception).
            self._restart_ingest_prelock()
            state.reclassify_pending = True
            raise _IngestReclassify()
        state.phase = "acquired"
        conn.execute("SAVEPOINT lcm_ingest_attempt")
        state.attempt_after_writes = True
        self.ingest_prelock_counts["acquired"] += 1
        for scope in state.scopes:
            if not scope["uncovered"]:
                conn.execute("SAVEPOINT lcm_ingest")
                scope["materialized"] = True

    def _rollback_uncovered_ingest_prelock(self):
        """An evidence scope open at the implicit BEGIN failed. Every write since that BEGIN happened inside it, so
        discarding the whole transaction is exactly eager's ROLLBACK TO that scope; the attempt continues before the
        lock. True when done; False sends the caller to the full reclassify."""
        state, conn = self._ingest_prelock_state, self._conn
        if (state.phase != "acquired" or not state.attempt_after_writes or state.poisoned
                or not conn.in_transaction or any(scope["materialized"] for scope in state.scopes)):
            return False
        conn.rollback()  # releases the lock: G0 was validated at the BEGIN and nothing could commit since
        state.phase = "prelock"
        state.attempt_after_writes = False
        state.G0 = (conn.total_changes, *state.G0[1:])  # total_changes counts the discarded writes
        state.timing["acquired_at"] = None  # no lock is held again until the next acquisition
        for scope in state.scopes:
            scope["uncovered"] = False
        state.T_clean, state.clean_at = conn.total_changes, time.perf_counter()
        self.ingest_prelock_counts["scope_rollback"] += 1
        return True

    def _restart_ingest_prelock(self):
        """Re-acquire explicitly when writes predate the attempt savepoint."""
        state, conn = self._ingest_prelock_state, self._conn
        conn.rollback()
        state.timing["acquired_at"] = None
        state.attempt_after_writes = False
        state.phase = "prelock"
        # total_changes includes rolled-back writes: recheck without sync's outside-write guard.
        self._begin_ingest_prelock(state)

    def _finish_ingest_prelock(self):
        """Validate a read-only decision and surface swallowed acquisition signals."""
        self._sync_ingest_prelock()
        state = self._ingest_prelock_state
        if state is None or state.validated:  # the engine validated it; a later commit cannot change that decision
            return
        if state.begin_failed is not None:
            raise state.begin_failed
        if state.reclassify_pending:
            raise _IngestReclassify()
        if state.phase == "prelock" and (state.poisoned or self._ingest_write_generation() != state.G0):
            self._acquire_ingest_prelock()
        state.validated = state.phase == "prelock"

    def _ingest_prelock_write_failed(self, exc):
        """A fail-open SQLite error may hide a failed implicit BEGIN: rerun eager."""
        if self._ingest_is_prelock() and isinstance(exc, sqlite3.Error):
            state = self._ingest_prelock_state
            if _is_ingest_busy_error(exc, require_code=True) and not self._conn.in_transaction:
                # Implicit BEGIN already waited; later admission only rechecks the lock.
                state.busy_budget_spent = True
            if not state.poisoned:
                self.ingest_prelock_counts["poisoned"] += 1
            state.poisoned = True

    def ingest_atomic(self, *, admission_retry=False, prelock=False):
        """End only an unowned dangling transaction before reserving foreground ingest."""
        return self._ingest_atomic(admission_retry=admission_retry, prelock=prelock)

    @contextmanager
    def _ingest_atomic(self, *, admission_retry=False, prelock=False):
        timing = {"hold_ms": None}
        lazy = prelock and self._ingest_prelock
        with self._write_lock:
            if self._transaction_owner.owns(self._conn):
                raise _SqliteSavepointError("Foreground ingest cannot join an enclosing transaction")
            if self._conn.in_transaction and not self._transaction_owner.owns_connection(self._conn):
                self._conn.commit()  # Preserve standalone writes, and end stale read snapshots.
                logger.debug("LCM ingest committed an unowned transaction before BEGIN IMMEDIATE")
            with ExitStack() as owner:
                trace = getattr(self._conn, "_lcm_trace", None)
                if trace is not None:
                    trace.ingest_admission = True
                try:
                    with (_temporary_sqlite_busy_timeout([self._conn], 0) if admission_retry else nullcontext()):
                        start_timer = self._start_lock_timer(timing, owner)
                        if not lazy:
                            type(self)._ingest_prelock_before_begin(self)
                        owner.enter_context(self.atomic(immediate=not lazy))
                        if not lazy:
                            start_timer()
                            timing["acquired_at"] = time.perf_counter()
                finally:
                    if trace is not None:
                        trace.ingest_admission = False
                previous = getattr(self, "_foreground_ingest_owner", False)
                self._foreground_ingest_owner = True
                self._ingest_folded_tail_reads = {}
                try:
                    if lazy:
                        state = _IngestAttempt(self._acquire_ingest_prelock, self._sync_ingest_prelock,
                                               self._rollback_uncovered_ingest_prelock,
                                               self._ingest_write_generation(),
                                               timing, start_timer)
                        self._ingest_prelock_state = self._transaction_owner.ingest_state = state
                        state.T_clean = state.G0[0]
                        self.ingest_prelock_counts["lazy"] += 1
                    else:
                        self._conn.execute("SAVEPOINT lcm_ingest_attempt")
                    yield timing
                    self._finish_ingest_prelock()
                    if self._ingest_is_prelock():
                        self.ingest_prelock_counts["no_write"] += 1
                        timing["hold_ms"] = 0.0  # read-only: no lock was held (None still means BEGIN failed)
                    else:
                        if not self._conn.in_transaction:
                            raise _SqliteSavepointError("Foreground ingest transaction lost before COMMIT")
                        try:
                            self._conn.execute("RELEASE lcm_ingest_attempt")
                        except sqlite3.OperationalError as exc:
                            raise _SqliteSavepointError("Foreground ingest transaction lost before COMMIT") from exc
                finally:
                    if lazy:
                        self._ingest_prelock_state = self._transaction_owner.ingest_state = None
                    self._ingest_folded_tail_reads = None
                    self._foreground_ingest_owner = previous

    @staticmethod
    def _start_lock_timer(timing, timer):
        if timing is None:
            return lambda at=None: None
        started = None
        def start(at=None):
            nonlocal started
            try:
                acquired = time.perf_counter() if at is None else at
                started = acquired if started is None else min(started, acquired)
                timing["first_acquired_at"] = started  # survives rollback and re-acquisition
            except Exception as exc:
                timing["telemetry_error"] = type(exc).__name__
        try:
            def finish():
                if started is None:
                    return
                try:
                    timing["hold_ms"] = (time.perf_counter() - started) * 1000
                except Exception as exc:
                    timing["telemetry_error"] = type(exc).__name__
            timer.callback(finish)
        except Exception as exc:
            timing["telemetry_error"] = type(exc).__name__
        return start

    @contextmanager
    def _timed_atomic(self, timing):
        with ExitStack() as timer:
            start_timer = self._start_lock_timer(timing, timer)
            timer.enter_context(self.atomic(immediate=True))
            start_timer()
            yield

    def atomic(self, *, immediate: bool = False) -> AbstractContextManager[None]:
        """Own a transaction under the existing write lock, joining nested entries.

        By default the first write opens the transaction. Explicit owners use
        ``immediate=True`` to begin before reading. Simple write helpers defer
        their commits here. The ingest INSERT delegates retries to its owner.
        Schema scripts, telemetry,
        ``update_metadata_json`` and explicit commit/rollback operations retain
        their own boundaries and must not be grouped through this primitive.
        """
        conn = self._conn
        if conn is None:
            raise RuntimeError("MessageStore connection is closed")
        @contextmanager
        def marked():
            with self._write_lock:
                try:
                    with self._transaction_owner.atomic(conn, immediate=immediate):
                        yield
                except BaseException:
                    if not conn.in_transaction:
                        self._manual_chunk_backlog_pending = False
                        self._pending_relation_schema = self._pending_host_uid_schema = False
                    raise
                if not self._transaction_owner.owns_connection(conn):
                    self._publish_ingest_schemas()
                    self._flush_trigrams()
                if self._manual_chunk_backlog_pending:
                    self._mark_manual_chunk_backlog()
        return marked()

    def _publish_ingest_schemas(self):
        # Savepoint rollback restores these flags; an owner rollback clears them.
        if getattr(self, "_pending_relation_schema", False):
            self._pending_relation_schema = False
            self._identity_anchor_schema_ready = True
            self._carried_relation_connections.add(self._conn)
            getattr(self, "_memory_relation_connections", {}).pop(self._conn, None)
            getattr(self, "_memory_relation_generations", {}).pop(self._conn, None)
        if getattr(self, "_pending_host_uid_schema", False):
            self._pending_host_uid_schema = False
            self._host_uid_schema_ready = True


    def update_metadata_json(self, key: str, update: Any) -> Any:
        """Atomic read-modify-write of one metadata JSON value: ``update(current)`` (None when absent) runs
        under the store write lock inside ``BEGIN IMMEDIATE``, so a writer on another connection to the
        same database waits instead of interleaving. Returns the value written."""
        conn = self._conn
        if conn is None:
            return None
        with self._write_lock:
            conn.execute("BEGIN IMMEDIATE")
            try:
                value = update(self.read_metadata_json(key))
                conn.execute(
                    "INSERT INTO metadata(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (key, json.dumps(value, sort_keys=True)),
                )
                conn.commit()
            except BaseException:
                conn.rollback()
                raise
        return value

    # -- Compaction telemetry ------------------------------------------------

    @staticmethod
    def _compaction_telemetry_key(conversation_id: str) -> str:
        return f"compaction_telemetry:{conversation_id}"

    def read_compaction_telemetry(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        """Return the persisted per-conversation compaction-telemetry record, or None.

        Best-effort: a closed connection, missing/empty row, or malformed JSON all
        yield None. Telemetry is diagnostic and must never block a turn. Reads are
        unlocked, matching the store's other read paths.
        """
        if not conversation_id:
            return None
        try:
            data = self.read_metadata_json(self._compaction_telemetry_key(conversation_id))
        except (ValueError, TypeError):
            return None
        return data if isinstance(data, dict) else None

    def try_increment_compaction_telemetry(
        self, conversation_id: str, increment: int, updates: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """Skip a turn's diagnostic update if another thread owns the store."""
        lock = self._write_lock
        if lock.acquire(blocking=False):
            try:
                if self._conn is not None and not self._conn.in_transaction:
                    return self.increment_compaction_telemetry(conversation_id, increment, updates)
            except Exception:
                logger.debug("LCM turn telemetry write failed", exc_info=True)
            finally:
                lock.release()
        return None

    def increment_compaction_telemetry(
        self,
        conversation_id: str,
        increment: int,
        updates: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """Atomically increment and update one conversation's telemetry record."""
        if not conversation_id:
            return None
        if isinstance(increment, bool) or not isinstance(increment, int) or increment < 0:
            raise ValueError("compaction telemetry increment must be a non-negative integer")
        conn = self._conn
        if conn is None:
            return None

        key = self._compaction_telemetry_key(conversation_id)
        with self._write_lock:
            try:
                # Separate MessageStore instances have separate Python locks.
                # Acquire SQLite's write reservation before reading so this
                # read-modify-write serializes across every connection. This is
                # best-effort telemetry on the completed-compaction hot path, so
                # permit only a tightly bounded overlap before skipping instead
                # of inheriting the connection's 30s wait.
                with _temporary_sqlite_busy_timeout([conn], 100):
                    conn.execute("BEGIN IMMEDIATE")
                    row = conn.execute(
                        "SELECT value FROM metadata WHERE key = ?",
                        (key,),
                    ).fetchone()
                    try:
                        existing = json.loads(str(row[0])) if row and row[0] else {}
                    except (ValueError, TypeError):
                        existing = {}
                    if not isinstance(existing, dict):
                        existing = {}

                # Per-runtime high-water marks make a committed increment
                # idempotent when its caller observes an ambiguous exception.
                # Retain enough recent epochs for overlapping runtimes without
                # allowing this diagnostic metadata row to grow forever.
                watermarks = []
                raw_watermarks = existing.get("counter_epoch_watermarks", [])
                if isinstance(raw_watermarks, list):
                    watermarks = [
                        item
                        for item in raw_watermarks
                        if (
                            isinstance(item, list)
                            and len(item) == 2
                            and isinstance(item[0], str)
                            and item[0]
                            and isinstance(item[1], int)
                            and not isinstance(item[1], bool)
                            and item[1] >= 0
                        )
                    ]
                effective_increment = increment
                counter_epoch = updates.get("counter_epoch")
                target_count = updates.get("compression_count_at_record")
                if (
                    isinstance(counter_epoch, str)
                    and counter_epoch
                    and isinstance(target_count, int)
                    and not isinstance(target_count, bool)
                    and target_count >= 0
                ):
                    prior_count = next(
                        (item[1] for item in watermarks if item[0] == counter_epoch),
                        0,
                    )
                    effective_increment = max(0, target_count - prior_count)
                    watermarks = [item for item in watermarks if item[0] != counter_epoch]
                    watermarks.append([counter_epoch, max(prior_count, target_count)])
                    watermarks = watermarks[-64:]

                current_total = existing.get("total_compactions", 0)
                if (
                    isinstance(current_total, bool)
                    or not isinstance(current_total, int)
                    or current_total < 0
                ):
                    current_total = 0
                # A zero-delta snapshot whose `updates` were computed from a read
                # taken BEFORE this transaction can arrive after another runtime
                # durably recorded a compaction. Its own total is then behind the
                # committed one, which is the signal that its compaction-sensitive
                # fields are stale: merging them unconditionally would overwrite
                # the newly durable compaction metadata with pre-compaction values.
                proposed_total = updates.get("total_compactions", current_total)
                if (
                    isinstance(proposed_total, bool)
                    or not isinstance(proposed_total, int)
                    or proposed_total < 0
                ):
                    proposed_total = current_total
                stale_across_compaction = (
                    effective_increment == 0 and proposed_total < current_total
                )
                record = dict(existing)
                if stale_across_compaction:
                    compaction_sensitive = {
                        "turns_since_leaf_compaction",
                        "peak_prompt_tokens_since_leaf_compaction",
                        "last_leaf_compaction_at",
                        "last_compaction_duration_ms",
                    }
                    record.update(
                        (field, value)
                        for field, value in updates.items()
                        if field not in compaction_sensitive
                    )
                else:
                    record.update(updates)
                record["conversation_id"] = conversation_id
                record["counter_epoch_watermarks"] = watermarks
                record["total_compactions"] = current_total + effective_increment
                conn.execute(
                    """
                    INSERT INTO metadata(key, value)
                    VALUES(?, ?)
                    ON CONFLICT(key) DO UPDATE SET value = excluded.value
                    """,
                    (key, json.dumps(record, sort_keys=True)),
                )
                conn.commit()
                return record
            except Exception:
                if conn.in_transaction:
                    conn.rollback()
                raise

    def write_compaction_telemetry(self, conversation_id: str, record: Dict[str, Any]) -> None:
        """Upsert the per-conversation compaction-telemetry record.

        Stored as a single JSON row in the existing metadata table (no dedicated
        schema, no version bump) under the store write lock. The write -- and its
        commit -- is skipped when the serialized payload is unchanged so idle
        turns do not churn the row.
        """
        if not conversation_id:
            return
        serialized = json.dumps(record, sort_keys=True)
        key = self._compaction_telemetry_key(conversation_id)
        self.write_metadata_json([key], serialized, skip_unchanged=True)

    # -- Search -------------------------------------------------------------

    def _search_missing_time_columns(self) -> set[str]:
        # A writer has already upgraded these columns at open. Read-only views
        # can still be on a layout that predates the observation contract.
        return set()

    @staticmethod
    def _message_select_columns(missing_time_columns: set[str]) -> str:
        if not missing_time_columns:
            return _MESSAGE_SELECT_COLUMNS
        return ", ".join(
            f"NULL AS {column}" if column in missing_time_columns else column
            for column in _MESSAGE_SELECT_COLUMNS.split(", ")
        )

    def _stem_state(self) -> str:
        return self._index_state("fts_stem_state") if getattr(self, "_stem_usable", True) else ""

    def _index_state(self, key: str) -> str:
        try:
            row = self._conn.execute("SELECT value FROM metadata WHERE key=?", (key,)).fetchone()
        except sqlite3.Error:
            return ""
        return str(row[0]) if row else ""

    def search(self, query: str, *args: Any, stemmed: bool = False,
               term_notes: dict | None = None, **kwargs: Any) -> List[Dict[str, Any]]:
        """FTS5 search across raw messages; ``_search_fts`` holds the retrieval contract.

        A stem answer stands only if the stem index is still ``ready`` after the query: a repair
        or reset can clear it between the readiness read and the query, and a partial index must
        not answer as complete, so the plain index answers instead."""
        if term_notes is not None:
            kwargs["term_notes"] = term_notes
        if stemmed and kwargs.get("allow_operators") and not kwargs.get("agent_operators"):
            results = self._search_trigrams(query, *args, **kwargs)
            if results is not None:
                return results
        results = self._search_fts(query, *args, stemmed=stemmed, **kwargs)
        if self._last_fts_index == "stem" and self._stem_state() != "ready":
            results = self._search_fts(query, *args, stemmed=False, **kwargs)
        return results

    def _search_trigrams(self, query: str, *args: Any, **kwargs: Any) -> List[Dict[str, Any]] | None:
        """Also ask the word index about other scripts. Return None to use the ordinary search."""
        pieces, pairs, words = trigram_terms(query)
        usable = getattr(self, "_trigram_usable", True) and getattr(self, "_fts_usable", True)
        if not (pieces or pairs) or not usable or self._index_state("fts_tri_state") != "ready":
            return None
        first, last, count = self._trigram_range(*args, **kwargs)
        # Short words alone are ranked as the character scan ranks them. It finds nothing for a whole sentence.
        by_places = not (pieces or words or any(map(is_spaced_word, pairs)) or contains_risky_fts_ascii(query))
        like = {key: value for key, value in kwargs.items() if key not in ("allow_operators", "agent_operators")}
        like["_include_excerpt"] = like.pop("_include_like_excerpt", False)
        try:
            if not self._catch_up_for_search():
                return None
            if len(pieces) > 48:
                # The vocabulary lists only triples. Reserve whole quoted phrases for the exact MATCH.
                quoted = [p for p in pieces if len(p) > 3 and TRIGRAM_SCRIPT_RE.search(p)]
                pieces = self._rarest_pieces(pieces)
                if not (pieces or pairs or words):
                    return None
                pieces = (quoted + pieces)[:48 - len(pairs)]
            indexed = self._index_is_quicker(pairs, count * (_SCAN_BASE + len(pieces) + len(pairs)))
            asked = _AskedPieces([*pieces, *pairs], words if len(words) <= 48 else words[:24] + words[-24:],
                                 first, last, indexed, by_places)
            results = self._search_like(query, *args, _pieces=asked, **like)
        except (sqlite3.Error, ValueError) as exc:  # ValueError: a stored text that is no text
            if getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_INTERRUPT:
                raise
            logger.warning("Trigram index not readable, searching without it: %s", exc)
            return None
        if self._index_state("fts_tri_state") != "ready":
            return None
        self._last_fts_index = "trigram" if indexed else "plain"
        return results

    def _trigram_range(self, first_filter: str | None = None, *_: Any, session_id: str | None = None,
                       time_from: float | None = None, time_to: float | None = None, **__: Any) -> tuple[int, int, int]:
        """(first id, last id, how many) of the messages that a session and a time range let through; without either all.
        Counted in the time indexes where these can, which may give a few more."""
        if (session_id := first_filter if session_id is None else session_id) is None and time_from is None and time_to is None:
            newest = self._conn.execute("SELECT max(store_id) FROM messages").fetchone()[0] or 0
            return 0, newest, newest
        has_observed_at = "observed_at" not in self._search_missing_time_columns()
        # The word index's MATCH and write-time shortcuts don't describe a question split into pieces.
        listed = None if session_id is not None or not has_observed_at else _dated_ids_sql(
            self._conn, time_from, time_to, event_time=self._event_time_dates)
        each = "DISTINCT store_id"
        if listed is None:
            each = "*"
            where, args = ["session_id = ?"] if session_id is not None else [], [session_id] if session_id is not None else []
            event_time = _message_event_time_sql(enabled=self._event_time_dates, has_observed_at=has_observed_at)
            for limit, compare in ((time_from, ">="), (time_to, "<=")):
                if limit is not None:
                    where.append(f"{event_time} {compare} ?")
                    args.append(limit)
            listed = f"SELECT store_id FROM messages WHERE {' AND '.join(where)}", args
        count, first, last = self._conn.execute(
            f"SELECT count({each}), min(store_id), max(store_id) FROM ({listed[0]})", listed[1]).fetchone()
        return first or 0, last or 0, count

    def _best_by_pieces(self, where: str, args: list[Any], asked: "_AskedPieces", limit: int,
                        sort: str | None) -> dict[int, tuple[float, list[str]]]:
        """The ``limit`` best messages: id -> (score, its pieces, the rarest first).

        A piece counts once a message, and more the fewer messages hold it; or every place of it counts one point.
        With words of another script there are two rankings, merged by place: the messages that share something of the
        question's own script, and those that share such a word, by these first. One in English shares nothing else.
        Rows come packed, since every single one fetched can cost a wait for Python's lock."""
        pieces, first, last = [piece.lower() for piece in asked.pieces], asked.first, asked.last
        held: dict[int, int] = {}  # message -> its pieces, one bit each
        points: Counter[int] = Counter()
        rows: list[list[Any]] = []

        def read(sql: str, values: list[Any]) -> list[Any]:
            return json.loads(self._conn.execute(f"SELECT json_group_array(json_array({sql}", values).fetchone()[0])

        texts, with_word = list(pieces), Counter()
        for word in asked.words:
            text = word.strip('"').lower()
            if text not in texts:
                texts.append(text)
            bit = 1 << texts.index(text)
            for store_id in self._messages_with_word(word, first, last):
                with_word[store_id] |= bit
        if asked.indexed:
            count = last - first + 1  # the messages between the two ids: these are looked up, whatever their dates
            held.update(with_word)
            for bit, piece in enumerate(pieces):
                found = self._messages_with_piece(piece, first, last, every_place=asked.by_places)
                if asked.by_places:
                    points.update(found)
                else:
                    for store_id in found:
                        held[store_id] = held.get(store_id, 0) | 1 << bit
            if asked.by_places and len(pieces) == 1:
                points.update(dict.fromkeys(self._messages_that_say_only(pieces[0]), 0.5))
        else:
            looks = [(1 << bit, piece, re.compile(re.escape(piece) + SPACED_WORD_END).search
                      if len(piece) < 3 and is_spaced_word(piece) else None) for bit, piece in enumerate(pieces)]
            letters = any(piece != piece.upper() for piece in pieces)
            native = sum(1 << bit for bit, piece in enumerate(pieces) if TRIGRAM_SCRIPT_RE.search(piece))
            count, seen, page = 0, first - 1, [None] * _SCAN_PAGE
            while len(page) == _SCAN_PAGE:
                page = read(f"""store_id, timestamp, role, content)) FROM (
                    SELECT store_id, timestamp, role, content FROM messages
                    WHERE store_id > ? AND store_id <= ? AND {where} ORDER BY store_id LIMIT {_SCAN_PAGE})""", [seen, last, *args])
                for store_id, timestamp, role, content in page:
                    text, bits = content.lower() if letters else content, 0
                    if asked.by_places:
                        if bits := sum(map(text.count, pieces)):
                            points[store_id] = bits + 0.5 * (text == pieces[0] and len(pieces) == 1)
                    else:
                        for bit, piece, ends in looks:
                            if piece in text and (ends is None or ends(text)):
                                bits |= bit
                        # The trigram index holds no message that is in other scripts altogether.
                        if not bits & native and bits and not TRIGRAM_SCRIPT_RE.search(text):
                            bits = 0
                        if bits := bits | with_word[store_id]:
                            held[store_id] = bits
                    if bits:
                        rows.append([store_id, timestamp, role])
                count += len(page)
                seen = page[-1][0] if page else seen

        parts: dict[int, list[int]] = {}
        if not asked.by_places:
            kinds, holders = Counter(held.values()), Counter()
            for bits, messages in kinds.items():
                parts[bits] = [bit for bit in range(len(texts)) if bits >> bit & 1]
                holders.update(dict.fromkeys(parts[bits], messages))
            weight = {bit: math.log(1 + max(0, count - n + 0.5) / (n + 0.5)) for bit, n in holders.items()}
            score = {bits: round(sum(weight[bit] for bit in parts[bits]), 9) for bits in kinds}
            points.update({store_id: score[bits] for store_id, bits in held.items()})
        relevance = normalize_search_sort(sort) == "relevance"

        def take(ids: list[int], order: str = "") -> None:
            rows.extend(read(f"""store_id, timestamp, role)) FROM (SELECT store_id, timestamp, role FROM messages
                WHERE store_id IN (SELECT value FROM json_each(?)) AND {where}{order})""", [json.dumps(ids), *args]))

        def best(points: dict[int, float]) -> list[int]:
            if asked.indexed:
                rows.clear()
                groups: dict[float, list[int]] = {}
                for store_id, value in points.items():
                    groups.setdefault(value, []).append(store_id)
                wanted: list[int] = []
                for value in sorted(groups, reverse=True):
                    if relevance and len(wanted) >= _SCAN_PAGE:
                        take(wanted)
                        wanted = []
                    if relevance and len(rows) >= limit:
                        break
                    if relevance and len(groups[value]) > 10 * _SCAN_PAGE:  # so many with one score: SQLite sorts them
                        take(wanted)
                        wanted = []
                        take(groups[value], f" ORDER BY {_MESSAGE_ROLE_BIAS_SQL.replace('m.', '')}, timestamp DESC, store_id DESC LIMIT {limit}")
                    else:
                        wanted += groups[value]
                take(wanted)
            return [row[0] for row in heapq.nsmallest(limit, (row for row in rows if row[0] in points), key=lambda row: (
                *_fallback_result_sort_key({"_fallback_score": points[row[0]], "timestamp": row[1], "role": row[2]}, sort), -row[0]))]

        others = sum(1 << bit for bit, text in enumerate(texts) if not TRIGRAM_SCRIPT_RE.search(text))
        if others and not asked.by_places and normalize_search_sort(sort) != "recency":
            by_words = {bits: round(1e6 * sum(weight[bit] for bit in parts[bits] if others >> bit & 1) + score[bits], 6)
                        for bits in kinds if bits & others}
            places: Counter[int] = Counter()
            for ranking in (best({store_id: points[store_id] for store_id, bits in held.items() if bits & ~others}),
                            best({store_id: by_words[bits] for store_id, bits in held.items() if bits & others})):
                for place, store_id in enumerate(ranking, 1):
                    places[store_id] += 1 / (60 + place)
            points, order = places, [store_id for store_id, _ in places.most_common(limit)]
        else:
            order = best(points)
        return {store_id: (points[store_id], pieces if asked.by_places else [
                    texts[bit] for bit in sorted(parts[held[store_id]], key=weight.get, reverse=True)])
                for store_id in order}

    def _piece_list(self, kind: str) -> str:
        """FTS5's list of the trigram index's pieces, ``row`` (each once) or ``instance`` (each place of each)."""
        read_only = self._conn.execute("PRAGMA query_only").fetchone()[0]
        try:
            if read_only:  # it lies in this connection's own temporary space, nothing in the store
                self._conn.execute("PRAGMA query_only=OFF")
            self._conn.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS temp.messages_fts_tri_{kind} "
                               f"USING fts5vocab(main, messages_fts_tri, {kind})")
        finally:
            if read_only:
                self._conn.execute("PRAGMA query_only=ON")
        return f"temp.messages_fts_tri_{kind}"

    def _index_is_quicker(self, pairs: list[str], looks: int) -> bool:
        """Whether walking over all places of these texts of up to two characters costs less than so many looks."""
        few = looks <= _FEW_LOOKS
        left = looks if few else looks * _WALK_PLACES
        for pair in pairs:
            span = pair.lower(), pair.lower() + "\U0010ffff"
            left -= self._conn.execute(
                f"SELECT count(*) FROM (SELECT 1 FROM {self._piece_list('instance')} WHERE term >= ? AND term <= ? LIMIT ?)"
                if few else f"SELECT total(cnt) FROM {self._piece_list('row')} WHERE term >= ? AND term <= ?",
                (*span, left) if few else span).fetchone()[0]
            if left <= 0:
                return False
        return looks > 0

    def _messages_with_piece(self, piece: str, first: int, last: int, *, every_place: bool = False) -> list[int]:
        """The messages between two ids that hold this text, from the trigram index: each once, or once a place.

        Up to two characters are the beginning of a piece. One walk over all of these takes a few milliseconds for
        10,000 messages, asking for each of them far longer."""
        if len(piece) > 2:
            sql = "SELECT json_group_array(rowid) FROM messages_fts_tri WHERE messages_fts_tri MATCH ? AND rowid BETWEEN ? AND ?"
            return json.loads(self._conn.execute(sql, (f'"{piece}"', first, last)).fetchone()[0])
        ends = [(piece, piece + "\U0010ffff")]
        if is_spaced_word(piece):  # with another letter behind it, it is another word
            ends = [(term, term) for (term,) in self._conn.execute(
                f"SELECT term FROM {self._piece_list('row')} WHERE term >= ? AND term <= ?", ends[0]) if not is_spaced_word(term[len(piece)])]
        sql = f"""SELECT json_group_array({'' if every_place else 'DISTINCT '}doc) FROM {self._piece_list('instance')}
            WHERE term >= ? AND term <= ? AND doc BETWEEN ? AND ?"""
        return [store_id for span in ends for store_id in json.loads(self._conn.execute(sql, (*span, first, last)).fetchone()[0])]

    def _messages_with_word(self, word: str, first: int, last: int) -> list[int]:
        """The messages between two ids in which the word index has this word or quoted phrase, or a form of it."""
        table = "messages_fts_stem" if self._stem_state() == "ready" else "messages_fts"
        return json.loads(self._conn.execute(
            f"SELECT json_group_array(rowid) FROM {table} WHERE {table} MATCH ? AND rowid BETWEEN ? AND ?",
            (widen_cyrillic_terms(sanitize_fts5_query(word, allow_operators=True)), first, last)).fetchone()[0])

    def _messages_that_say_only(self, text: str) -> list[int]:
        """The messages that are this text and nothing else. The index knows where a message ends: two spaces follow."""
        return [store_id for (store_id,) in self._conn.execute(
            """SELECT fts.rowid FROM messages_fts_tri fts CROSS JOIN messages m ON m.store_id = fts.rowid
               WHERE messages_fts_tri MATCH ? AND LOWER(m.content) = ?""", (f'"{text}  "', text))]

    def _rarest_pieces(self, pieces: list[str]) -> list[str]:
        """The 48 rarest pieces of a long question: they tell the messages apart, and hundreds of common ones would
        not be done in time in a big store. Of a pasted text the beginning and the end count, where the question stands."""
        messages: dict[str, int] = {}
        for piece in dict.fromkeys(pieces[:150] + pieces[-150:]):
            row = self._conn.execute(f"SELECT doc FROM {self._piece_list('row')} WHERE term = ?", (piece.lower(),)).fetchone()
            if row:  # a longer word is no single piece; the word index is asked for it
                messages[piece] = row[0]
        return sorted(messages, key=messages.__getitem__)[:48]

    @_search_with_head_copy_filter
    def _search_fts(self, query: str, session_id: str | None = None,
                    limit: int = 20, sort: str | None = None,
                    source: str | None = None,
                    conversation_id: str | None = None,
                    role: str | None = None,
                    time_from: float | None = None,
                    time_to: float | None = None,
                    exclude_session_ids: Collection[str] | None = None,
                    allow_operators: bool = False,
                    agent_operators: bool = False,
                    stemmed: bool = False,
                    matching_names: Collection[str] | None = None,
                    _include_like_excerpt: bool = False, _memory=None, *,
                    hide_copies: bool = False,
                    hide_copies_same_observed_at: bool = False, _copy_ids=None,
                    term_notes: dict | None = None) -> List[Dict[str, Any]]:
        """FTS5 search across raw messages.

        Retrieval contract:
        - without ``role``, answers of LCM-X's own tools (``is_own_answer``) stand behind every other row
          and never use up ``limit``
        - ``session_id`` limits which sessions are eligible
        - ``session_id=None`` means all sessions; an empty string is treated as
          a literal session id
        - ``source`` limits which raw rows inside those sessions are eligible
        - ``source='unknown'`` means the explicit unknown-source bucket, with
          legacy blank-source rows treated as equivalent for back-compat
        - ``conversation_id`` limits rows to one gateway conversation/session key
        - ``exclude_session_ids`` removes sessions before candidate limits apply
        - ``allow_operators`` marks a query the CALLER composed as FTS5 syntax,
          keeping its bare AND/OR/NOT/NEAR. Never set it for user or agent text
        """
        fts_table = "messages_fts"
        self._last_fts_index = "plain"
        if stemmed and self._stem_state() == "ready":
            fts_table = "messages_fts_stem"
        safe_query = sanitize_fts5_query(query, allow_operators=allow_operators, agent_operators=agent_operators)
        syntax_retried = False
        terms = extract_search_terms(safe_query)
        phrases = extract_quoted_phrases(safe_query)
        # LIKE is the fallback for text sanitization LOSES (CJK/emoji) and for a
        # query with no term left after it. A raw natural-language question is
        # NOT one of those: it sanitizes to a term form the index answers, so it
        # stays on the FTS path (F31 §3).
        if requires_like_fallback(query, safe_query):
            return self._search_like(
                query,
                session_id=session_id,
                limit=limit,
                sort=sort,
                source=source,
                conversation_id=conversation_id,
                role=role,
                time_from=time_from,
                time_to=time_to,
                exclude_session_ids=exclude_session_ids,
                **({"matching_names": matching_names} if matching_names is not None else {}),
                **({"term_notes": term_notes} if term_notes is not None else {}),
                **({"hide_copies": True} if hide_copies else {}),
                **({"hide_copies_same_observed_at": True} if hide_copies_same_observed_at else {}),
                _include_excerpt=_include_like_excerpt, _memory=_memory,
            )
        widened = widen_cyrillic_terms(safe_query) if allow_operators and not agent_operators else safe_query
        # FTS5 gathers all matches of a prefix again for every row it looks up, so a widened query walks its
        # matches once and picks the page's rows out of them.
        walk_matches, safe_query = widened != safe_query, widened

        missing_time_columns = (
            self._search_missing_time_columns() if time_from is not None or time_to is not None else set()
        )
        has_observed_at = "observed_at" not in missing_time_columns
        event_time = _message_event_time_sql("m.", enabled=self._event_time_dates, has_observed_at=has_observed_at)
        # Keep the event-time range off the expression index so FTS can lead.
        if self._event_time_dates and has_observed_at:
            event_time = f"+{event_time}"
        ingested_at, observed_at, observed_at_source = (
            f"NULL AS {column}" if column in missing_time_columns else f"m.{column}"
            for column in _MESSAGE_TIME_COLUMNS
        )
        order_by = _build_search_order_by(
            sort,
            "m.timestamp",
            _MESSAGE_ROLE_BIAS_SQL,
        )
        key_order = order_by.replace(_MESSAGE_ROLE_BIAS_SQL, "key_role").replace(
            "m.timestamp", "key_timestamp").replace("rank", "search_rank")
        own_sql = _own_answer_sql("m.") if role is None else "0 = 1"
        order_by, key_order = f"{own_sql}, {order_by}", f"key_own, {key_order}"
        fetch_limit = compute_search_fetch_limit(limit, terms, phrases)
        candidate_cap = compute_search_candidate_cap(limit)
        apply_directness_adjustment = should_apply_directness_rank_adjustment(terms, phrases)
        max_rank_bonus = compute_directness_rank_bonus_upper_bound(terms, phrases) * 3e-7
        source_clause, source_args = _source_filter_clause("m.source", source)
        conversation_clause, conversation_args = _conversation_filter_clause("m.conversation_id", conversation_id)
        offset = 0
        scanned_rows = 0
        results: list[Dict[str, Any]] = []
        head_copy_where, head_copy_args = [], []
        exclude_head_copies(head_copy_where, head_copy_args, _copy_ids, "m.store_id")
        while True:
            try:
                where = [f"{fts_table} MATCH ?", *head_copy_where]
                args: list[Any] = [safe_query, *head_copy_args]
                if session_id is not None:
                    where.append("m.session_id = ?")
                    args.append(session_id)
                name_clause, name_args = _matching_names_filter(matching_names, "m.")
                if name_clause:
                    where.append(name_clause)
                    args.extend(name_args)
                if exclude_session_ids:
                    where.append(
                        "m.session_id NOT IN (SELECT value FROM json_each(?))"
                    )
                    args.append(json.dumps(list(exclude_session_ids)))
                if source_clause:
                    where.append(source_clause)
                    args.extend(source_args)
                if conversation_clause:
                    where.append(conversation_clause)
                    args.extend(conversation_args)
                if role is not None:
                    where.append("m.role = ?")
                    args.append(role)
                if time_from is not None:
                    where.append(f"{event_time} >= ?")
                    args.append(time_from)
                if time_to is not None:
                    where.append(f"{event_time} <= ?")
                    args.append(time_to)
                if hide_copies:
                    k_names, k_name_args = _matching_names_filter(matching_names, "k.")
                    copy_clause, copy_args = hidden_copy_clause(
                        self._conn, "m", time_from, time_to,
                        canonical_filter=" AND ".join(filter(None, (
                            f"k.store_id IN (SELECT rowid FROM {fts_table} WHERE {fts_table} MATCH ?)", k_names))),
                        canonical_args=[safe_query, *k_name_args],
                        same_observed_at=hide_copies_same_observed_at,
                        has_observed_at=has_observed_at,
                        event_time_dates=self._event_time_dates,
                    )
                    if copy_clause:
                        where.append(copy_clause)
                        args.extend(copy_args)
                sources = ["numbered_keys keys", f"{fts_table} fts"]
                if walk_matches:
                    sources.reverse()
                page_sql = f"""numbered_keys AS (
                           SELECT row_number() OVER (ORDER BY {key_order}, key_id) AS ordinal,
                                  * FROM ranked_keys
                       )
                       SELECT keys.ordinal, m.store_id, m.session_id, m.source, m.role, m.content, m.tool_call_id,
                              m.tool_calls, m.tool_name, m.timestamp, m.token_estimate, m.pinned, m.conversation_id,
                              {ingested_at}, {observed_at}, {observed_at_source},
                              keys.search_rank,
                              snippet({fts_table}, 0, '>>>', '<<<', '...', 40) as snippet
                       FROM {sources[0]}
                       CROSS JOIN {sources[1]}
                       CROSS JOIN messages m
                       WHERE fts.rowid = keys.key_id AND m.store_id = keys.key_id
                         AND {fts_table} MATCH ?
                       ORDER BY keys.ordinal"""
                rows = None
                # ``_memory`` reads every matching row anyway.
                if offset == 0 and _memory is None and normalize_search_sort(sort) == "relevance":
                    rows = _fetch_rank_first_rows(
                        self._conn, fts_table=fts_table, match=safe_query, session_id=session_id, time_from=time_from,
                        time_to=time_to, event_time=self._event_time_dates and has_observed_at,
                        filters=where[1:], filter_args=args[1:], page_sql=page_sql, limit=limit, fetch_limit=fetch_limit,
                        # A little more than the bonus: the adjusted ranks below are rounded.
                        max_rank_bonus=max_rank_bonus + 1e-9 if apply_directness_adjustment else 0.0, own_sql=own_sql,
                    )
                args.extend([fetch_limit, offset])
                if rows is None:
                    rows = _fetch_ranked_search_rows(
                        self._conn,
                        f"""WITH ranked_keys AS MATERIALIZED (
                           SELECT fts.rowid AS key_id, rank AS search_rank,
                                  m.timestamp AS key_timestamp, {_MESSAGE_ROLE_BIAS_SQL} AS key_role, {own_sql} AS key_own
                           FROM {fts_table} fts
                           JOIN messages m ON m.store_id = fts.rowid
                           WHERE {' AND '.join(where)}
                           ORDER BY {order_by} LIMIT ? OFFSET ?
                       ), {page_sql}""",
                        [*args, safe_query],
                    )
                memory_rows = []
                if _memory is not None and offset == 0:
                    memory_rows = self._conn.execute(
                        f"SELECT m.store_id,m.session_id,m.timestamp,{observed_at},({_head_copy_shape_sql('m.')}) "
                        f"FROM {fts_table} fts JOIN messages m ON m.store_id=fts.rowid WHERE {' AND '.join(where)}",
                        args[:-2],
                    ).fetchall()
                if _copy_ids is None and (
                    any(_could_be_head_copy(row[3], row[4]) for row in rows) or any(r[4] for r in memory_rows)
                ):
                    raise _HeadCopySearchNeeded(session_id)
                if _memory is not None and offset == 0:
                    _memory['rows'] = [dict(zip(('store_id', 'session_id', 'timestamp', 'observed_at'), r))
                                       for r in memory_rows]
                self._last_fts_index = "stem" if fts_table == "messages_fts_stem" else "plain"
                scanned_rows += len(rows)
            except sqlite3.Error as exc:
                if getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_INTERRUPT:
                    raise
                if fts_table == "messages_fts_stem":
                    fts_table = "messages_fts"
                    offset = scanned_rows = 0
                    results.clear()
                    continue
                if agent_operators and not syntax_retried and is_fts5_syntax_error(exc):
                    safe_query = sanitize_fts5_query(query)
                    syntax_retried = True
                    offset = scanned_rows = 0
                    results.clear()
                    continue
                logger.warning("FTS message search failed, falling back to LIKE: %s", exc)
                return self._search_like(
                    query,
                    session_id=session_id,
                    limit=limit,
                    sort=sort,
                    source=source,
                    conversation_id=conversation_id,
                    role=role,
                    time_from=time_from,
                    time_to=time_to,
                    exclude_session_ids=exclude_session_ids,
                    **({"matching_names": matching_names} if matching_names is not None else {}),
                    **({"term_notes": term_notes} if term_notes is not None else {}),
                    **({"hide_copies": True} if hide_copies else {}),
                    **({"hide_copies_same_observed_at": True} if hide_copies_same_observed_at else {}),
                    _include_excerpt=_include_like_excerpt, _memory=_memory,
                )

            def is_last(row: Dict[str, Any]) -> bool:
                return role is None and is_own_answer(row)

            raw_primary_values: list[tuple[bool, float]] = []
            for r in rows:
                d = self._row_to_dict(r)
                base_columns = _MESSAGE_SELECT_COLUMN_COUNT
                d["search_rank"] = r[base_columns] if len(r) > base_columns else None
                d["snippet"] = r[base_columns + 1] if len(r) > (base_columns + 1) else ""
                d["_directness_score"] = _message_directness_score(d.get("role"), d.get("content"), terms, phrases)
                if apply_directness_adjustment and d["search_rank"] is not None:
                    rank_adjustment = max(float(d["_directness_score"]), 0.0)
                    d["search_rank"] = float(d["search_rank"]) - (rank_adjustment * 3e-7)
                raw_primary_values.append((is_last(d), _fts_primary_value(d, sort)))
                results.append(d)
            results.sort(key=lambda result: (is_last(result), _fts_result_sort_key(result, sort)))

            if not apply_directness_adjustment or len(rows) < fetch_limit or len(results) <= limit:
                return results[:limit]

            worst_visible = results[min(limit, len(results)) - 1]
            worst_visible_primary = (is_last(worst_visible), _fts_primary_value(worst_visible, sort))
            last_fetched_own, last_fetched_primary = raw_primary_values[-1]
            best_unseen_primary = (last_fetched_own, last_fetched_primary - max_rank_bonus)
            if best_unseen_primary > worst_visible_primary:
                return results[:limit]

            if scanned_rows >= candidate_cap:
                return results[:limit]

            offset += len(rows)
            remaining = candidate_cap - scanned_rows
            if remaining <= 0:
                return results[:limit]
            fetch_limit = min(fetch_limit * 2, remaining)

    @_search_with_head_copy_filter
    def _search_like(self, query: str, session_id: str | None = None,
                     limit: int = 20, sort: str | None = None,
                     source: str | None = None,
                     conversation_id: str | None = None,
                     role: str | None = None,
                     time_from: float | None = None,
                     time_to: float | None = None,
                     exclude_session_ids: Collection[str] | None = None, *,
                     matching_names: Collection[str] | None = None,
                     _include_excerpt: bool = False, _memory=None, hide_copies: bool = False,
                     hide_copies_same_observed_at: bool = False, _copy_ids=None,
                     term_notes: dict | None = None,
                     _pieces: "_AskedPieces | None" = None) -> List[Dict[str, Any]] | None:
        # LIKE keeps every character the index cannot spell (emoji, punctuation)
        # because substring matching is the only way to find those rows.
        if _memory is not None:
            _memory['like'] = True
        safe_query = sanitize_like_query(query)
        terms, skipped = limit_like_terms(extract_search_terms(safe_query))
        kept_terms = set(terms)
        phrases, _ = limit_like_terms([phrase for phrase in extract_quoted_phrases(safe_query) if phrase in kept_terms])
        if skipped and term_notes is not None:
            term_notes["skipped"] = max(skipped, term_notes.get("skipped", 0))
        if not terms and _pieces is None:
            return []

        missing_time_columns = (
            self._search_missing_time_columns() if time_from is not None or time_to is not None else set()
        )
        has_observed_at = "observed_at" not in missing_time_columns
        event_time = _message_event_time_sql(enabled=self._event_time_dates, has_observed_at=has_observed_at)
        select_columns = self._message_select_columns(missing_time_columns)
        observed_at = "observed_at" if has_observed_at else "NULL"

        where: list[str] = ["content IS NOT NULL"]
        args: list[Any] = []
        exclude_head_copies(where, args, _copy_ids)
        if session_id is not None:
            where.append("session_id = ?")
            args.append(session_id)
        name_clause, name_args = _matching_names_filter(matching_names, "")
        if name_clause:
            where.append(name_clause)
            args.extend(name_args)
        if exclude_session_ids:
            where.append("session_id NOT IN (SELECT value FROM json_each(?))")
            args.append(json.dumps(list(exclude_session_ids)))
        source_clause, source_args = _source_filter_clause("source", source)
        if source_clause:
            where.append(source_clause)
            args.extend(source_args)
        conversation_clause, conversation_args = _conversation_filter_clause("conversation_id", conversation_id)
        if conversation_clause:
            where.append(conversation_clause)
            args.extend(conversation_args)
        if role is not None:
            where.append("role = ?")
            args.append(role)
        if time_from is not None:
            where.append(f"{event_time} >= ?")
            args.append(time_from)
        if time_to is not None:
            where.append(f"{event_time} <= ?")
            args.append(time_to)
        like_clauses = []
        for term in terms if _pieces is None else ():
            like_clauses.append("content LIKE ? ESCAPE '\\'")
            args.append(f"%{escape_like(term)}%")
        where.append("(" + (" OR ".join(like_clauses) or "1") + ")")
        if hide_copies:
            k_names, k_name_args = _matching_names_filter(matching_names, "k.")
            copy_clause, copy_args = hidden_copy_clause(
                self._conn, "messages", time_from, time_to, canonical_filter=k_names, canonical_args=k_name_args,
                same_observed_at=hide_copies_same_observed_at, has_observed_at=has_observed_at,
                event_time_dates=self._event_time_dates)
            if copy_clause:
                # Qualify the outer columns without aliasing the default-off SQL.
                where.append(copy_clause)
                args.extend(copy_args)
        base_args = list(args)
        if _pieces is not None:
            by_places = _pieces.by_places
            cap = compute_search_candidate_cap(limit) if by_places else limit

            def page():
                best = self._best_by_pieces(" AND ".join(where), args, _pieces, cap, sort)
                rows = self._conn.execute(
                    f"SELECT {select_columns} FROM messages WHERE store_id IN (SELECT value FROM json_each(?)) "
                    f"AND {' AND '.join(where)}", [json.dumps(list(best)), *args])
                return best, {row[0]: row for row in rows}

            best, found = page()
            own = {i for i, row in found.items() if role is None and is_own_answer(self._row_to_dict(row))}
            if own and len(best) == cap and len(found) - len(own) < limit:
                # The window can contain only old answers. Keep them behind the second page, as in the scan below.
                where.append(f"NOT {_own_answer_sql()}")
                more, rows = page()
                best = {**more, **{i: value for i, value in best.items() if i in own}}
                found.update(rows)
            if _copy_ids is None and any(_could_be_head_copy(row[3], row[4]) for row in found.values()):
                raise _HeadCopySearchNeeded(session_id)
            hits: List[Dict[str, Any]] = []
            for store_id, (score, held) in best.items():
                # Another writer can change or delete a hit before the next background check.
                if store_id not in found:
                    continue
                text = (found[store_id][4] or "").lower()
                if _pieces.indexed and not any(piece.lower() in text for piece in held) and not any(
                        store_id in self._messages_with_word(word, store_id, store_id) for word in _pieces.words):
                    continue
                # A word that stands there in another form is shown by its beginning.
                texts = terms if by_places else [*held, *(text[:max(3, len(text) * 2 // 3)] for text in held)]
                snippet, start, end = build_snippet_with_span(found[store_id][4], texts)
                hits.append({**self._row_to_dict(found[store_id]), "search_rank": -score, "snippet": snippet})
                if _include_excerpt:
                    hits[-1]["_like_excerpt"] = {"snippet": found[store_id][4][start:end], "content_offset": start}
                if by_places:  # the last step of the scan below, which repeated words and JSON of a tool set back
                    hits[-1]["_fallback_score"] = float(sum(count_term_matches(found[store_id][4], term) for term in terms))
                    hits[-1]["search_rank"] = -hits[-1]["_fallback_score"]
                    hits[-1]["_directness_score"] = _message_directness_score(found[store_id][3], found[store_id][4], terms, phrases)
            if len(hits) < limit and len(hits) < len(best):
                return None  # A stale posting took a place. Let the previous search fill the page.
            if by_places:
                hits.sort(key=lambda hit: _fallback_result_sort_key(hit, sort))
                for hit in hits:
                    hit.pop("_fallback_score")
            if own:
                hits.sort(key=is_own_answer)
            return hits[:limit]
        normalized_sort = normalize_search_sort(sort)
        results: List[Dict[str, Any]] = []
        collapse_risky_repeats = contains_risky_fts_ascii(query)
        order_by = ""
        order_args: list[Any] = []
        role_bias = "CASE role WHEN 'user' THEN 0 WHEN 'assistant' THEN 1 WHEN 'tool' THEN 2 ELSE 1 END"

        def count_expr(term: str) -> tuple[str, list[Any]]:
            return (
                "((LENGTH(LOWER(content)) - LENGTH(REPLACE(LOWER(content), LOWER(?), ''))) "
                "/ NULLIF(LENGTH(?), 0))",
                [term, term],
            )

        if normalized_sort == "recency":
            score_exprs: list[str] = []
            for term in terms:
                if collapse_risky_repeats:
                    score_exprs.append("CASE WHEN content LIKE ? ESCAPE '\\' THEN 1 ELSE 0 END")
                    order_args.append(f"%{escape_like(term)}%")
                else:
                    expr, expr_args = count_expr(term)
                    score_exprs.append(expr)
                    order_args.extend(expr_args)
            score_expr = " + ".join(score_exprs) if score_exprs else "0"

            def build_unique_exprs(selected_terms: list[str]) -> tuple[str, list[Any]]:
                parts: list[str] = []
                expr_args: list[Any] = []
                for selected_term in selected_terms:
                    expr, args_for_expr = count_expr(selected_term)
                    parts.append(f"CASE WHEN ({expr}) > 0 THEN 1 ELSE 0 END")
                    expr_args.extend(args_for_expr)
                return (" + ".join(parts) if parts else "0", expr_args)

            def build_total_exprs(selected_terms: list[str]) -> tuple[str, list[Any]]:
                parts: list[str] = []
                expr_args: list[Any] = []
                for selected_term in selected_terms:
                    expr, args_for_expr = count_expr(selected_term)
                    parts.append(expr)
                    expr_args.extend(args_for_expr)
                return (" + ".join(parts) if parts else "0", expr_args)

            directness_args: list[Any] = []
            unique_score_expr, expr_args = build_unique_exprs(terms)
            directness_args.extend(expr_args)
            normalized_phrases = {(phrase or "").strip().lower() for phrase in phrases if (phrase or "").strip()}
            if phrases:
                phrase_hit_exprs: list[str] = []
                for phrase in phrases:
                    phrase_hit_exprs.append("CASE WHEN INSTR(LOWER(content), LOWER(?)) > 0 THEN 1 ELSE 0 END")
                    directness_args.append(phrase)
                phrase_hit_expr = " + ".join(phrase_hit_exprs) if phrase_hit_exprs else "0"
                non_phrase_terms = [term for term in terms if term.strip().lower() not in normalized_phrases]
                non_phrase_total_expr, expr_args = build_total_exprs(non_phrase_terms)
                directness_args.extend(expr_args)
                non_phrase_unique_expr, expr_args = build_unique_exprs(non_phrase_terms)
                directness_args.extend(expr_args)
                repetition_expr = f"MAX(({non_phrase_total_expr}) - ({non_phrase_unique_expr}), 0)"
                directness_expr = f"(({unique_score_expr}) * 5.0) + (({phrase_hit_expr}) * 8.0) - MIN(({repetition_expr}), 6)"
            else:
                total_repetition_expr, expr_args = build_total_exprs(terms)
                directness_args.extend(expr_args)
                unique_repetition_expr, expr_args = build_unique_exprs(terms)
                directness_args.extend(expr_args)
                repetition_expr = f"MAX(({total_repetition_expr}) - ({unique_repetition_expr}), 0)"
                directness_expr = f"(({unique_score_expr}) * 5.0) - MIN(({repetition_expr}), 6)"
            order_args.extend(directness_args)
            order_by = (
                f"ORDER BY timestamp DESC, {role_bias} ASC, ({score_expr}) DESC, "
                f"({directness_expr}) DESC, store_id DESC"
            )

        def fetch(fetch_args: list[Any], gap: str = " ") -> list[sqlite3.Row]:
            def page() -> list[sqlite3.Row]:
                return self._conn.execute(
                    f"SELECT {select_columns}{gap}FROM messages{gap}WHERE {' AND '.join(where)}{gap}{order_by}{gap}LIMIT ? OFFSET ?",
                    [*fetch_args, candidate_cap, 0]).fetchall()

            rows = page()
            own = [row for row in rows if role is None and is_own_answer({"role": row[3], "content": row[4], "tool_name": row[7]})]
            if own and len(rows) == candidate_cap and len(rows) - len(own) < limit:
                # Own answers fill the window: read it once more without them, and keep them for what stays free.
                add_rows(own)
                where.append(f"NOT {_own_answer_sql()}")
                rows = page()
            return rows

        def add_rows(rows: Iterable[sqlite3.Row]) -> None:
            for row in rows:
                if _copy_ids is None and _could_be_head_copy(row[3], row[4]):
                    raise _HeadCopySearchNeeded(session_id)
                result = self._row_to_dict(row)
                content = result.get("content") or ""
                score = sum(
                    min(count_term_matches(content, term), 1) if collapse_risky_repeats else count_term_matches(content, term)
                    for term in terms
                )
                if score <= 0:
                    continue
                result["search_rank"] = -float(score)
                snippet, start, end = build_snippet_with_span(content, terms)
                result["snippet"] = snippet
                if _include_excerpt:
                    result["_like_excerpt"] = {
                        "snippet": content[start:end], "content_offset": start,
                    }
                result["_fallback_score"] = float(score)
                result["_directness_score"] = _message_directness_score(result.get("role"), content, terms, phrases)
                results.append(result)

        if normalized_sort == "recency":
            candidate_cap = compute_search_candidate_cap(limit)
            rows = fetch([*base_args, *order_args], gap="\n                    ")
            add_rows(rows)
            if len(rows) == candidate_cap:
                boundary_timestamp = rows[-1][8]
                boundary_role_bias = _message_role_bias(rows[-1][3])
                window_ids = {row[0] for row in rows}
                # Only the boundary role-bias group can continue the window, so SQL filters on it and the
                # rows stream; other roles sharing the timestamp are never materialized (#1047 review).
                tie_rows = self._conn.execute(
                    f"""SELECT {select_columns}
                        FROM messages
                        WHERE {' AND '.join(where)} AND timestamp = ? AND ({role_bias}) = ?
                        {order_by}""",
                    [*base_args, boundary_timestamp, boundary_role_bias, *order_args],
                )
                add_rows(tie_row for tie_row in tie_rows if tie_row[0] not in window_ids)
        else:
            # Deterministic relevance/hybrid candidate scan for LIKE fallback.
            # Apply the same coarse score/directness ordering before the hard
            # candidate cap that Python uses below; otherwise a recent-biased
            # window can exclude older but materially better relevance matches.
            score_exprs: list[str] = []
            order_args = []
            for term in terms:
                if collapse_risky_repeats:
                    score_exprs.append("CASE WHEN content LIKE ? ESCAPE '\\' THEN 1 ELSE 0 END")
                    order_args.append(f"%{escape_like(term)}%")
                else:
                    expr, expr_args = count_expr(term)
                    score_exprs.append(expr)
                    order_args.extend(expr_args)
            score_expr = " + ".join(score_exprs) if score_exprs else "0"
            exact_query = (query or "").strip() if not skipped else ""
            exact_expr = "CASE WHEN LOWER(content) = LOWER(?) THEN 1 ELSE 0 END" if exact_query else "0.0"
            exact_args: list[Any] = [exact_query] if exact_query else []
            directness_expr = "0.0 + 0"

            if normalized_sort == "hybrid":
                primary_expr = (
                    f"(({score_expr}) / (1 + (MAX(0.0, "
                    f"((strftime('%s','now') - timestamp) / 3600.0)) * {AGE_DECAY_RATE})))"
                )
            else:
                primary_expr = f"({score_expr})"

            order_by = (
                f"ORDER BY {primary_expr} DESC, ({exact_expr}) DESC, ({directness_expr}) DESC, "
                f"{role_bias} ASC, timestamp DESC, store_id DESC"
            )
            candidate_cap = compute_search_candidate_cap(limit)
            matching = " AND ".join(where)  # ``fetch`` may narrow it; ``_memory`` counts every match
            rows = fetch([*base_args, *order_args, *exact_args])
            if _memory is not None:
                for r in self._conn.execute(
                        f"SELECT store_id,session_id,timestamp,{observed_at},content,role FROM messages WHERE {matching}", base_args):
                    score = sum(min(count_term_matches(r[4], t), 1) if collapse_risky_repeats else count_term_matches(r[4], t) for t in terms)
                    if score > 0:
                        if _copy_ids is None and _could_be_head_copy(r[5], r[4]):
                            raise _HeadCopySearchNeeded(session_id)
                        _memory['rows'].append(dict(zip(('store_id', 'session_id', 'timestamp', 'observed_at'), r)))
            add_rows(rows)

        results.sort(key=lambda result: (
            role is None and is_own_answer(result), _fallback_result_sort_key(result, sort)))
        for result in results:
            result.pop("_fallback_score", None)
        return results[:limit]

    # -- Helpers ------------------------------------------------------------

    def _row_to_dict(self, row) -> Dict[str, Any]:
        """Convert a sqlite3 row to a dict."""
        if row is None:
            return {}
        cols = [
            "store_id", "session_id", "source", "role", "content", "tool_call_id",
            "tool_calls", "tool_name", "timestamp", "token_estimate", "pinned", "conversation_id",
            "ingested_at", "observed_at", "observed_at_source",
        ]
        d = dict(zip(cols, row[:len(cols)]))
        d["source"] = _normalize_source_value(d.get("source"))
        d["conversation_id"] = _normalize_conversation_id_value(d.get("conversation_id"))
        # Deserialize tool_calls JSON
        if d.get("tool_calls"):
            try:
                d["tool_calls"] = canonical_value(json.loads(d["tool_calls"]))
            except (ValueError, TypeError):
                pass
        return d

    def to_openai_msg(self, stored: Dict[str, Any]) -> Dict[str, Any]:
        """Convert a stored message back to OpenAI format."""
        msg: Dict[str, Any] = {"role": stored["role"]}
        if stored.get("content") is not None:
            msg["content"] = stored["content"]
        if stored.get("tool_calls"):
            msg["tool_calls"] = stored["tool_calls"]
        if stored.get("tool_call_id"):
            msg["tool_call_id"] = stored["tool_call_id"]
        if stored.get("tool_name"):
            msg["name"] = stored["tool_name"]
        return msg

    # -- Connection access --------------------------------------------------

    @property
    def connection(self) -> sqlite3.Connection | None:
        """The live SQLite connection, or ``None`` once :meth:`close` has run.

        Exposed for read-oriented diagnostics and inspection -- integrity /
        quick checks, FTS sync counts, schema health -- that need ad-hoc
        queries the store does not wrap in a purpose-built method. Callers must
        treat it as read-only and tolerate ``None``; writes still go through the
        store's own methods so the ``_write_lock`` contract stays in one place.
        """
        return self._conn

    def rollback_pending_write(self) -> None:
        """Roll back this store's transaction under its connection-owner lock."""
        with self._write_lock:
            if self._conn is not None and self._conn.in_transaction:
                self._conn.rollback()

    def commit(self) -> None:
        """Commit pending writes on the store connection.

        Used by the backup path's cross-connection flush so callers do not reach
        the private connection. Requires a live connection: a closed store
        raises, matching direct ``_conn.commit()`` use. #2345: the write lock
        keeps it from committing a foreground ingest's batch halfway.
        """
        with self._write_lock:
            self._conn.commit()

    def backup(self, dest: sqlite3.Connection) -> None:
        """Copy the store's database into the already-open ``dest`` connection.

        When records exist, copy the pinned pair with SQLite's backup API and
        publish ``<destination>.records`` only after both copies succeed.
        The caller supplies a fresh staging file and publishes the pair.
        Requires a live connection; records formats are copied uninterpreted.
        """
        path = records_path(self)
        if path is None or not path.exists():
            self._conn.backup(dest)
            return
        destination = dest.execute("PRAGMA database_list").fetchone()[2]
        if not destination:
            raise ValueError("a records pair requires a file-backed backup destination")
        target = Path(destination + ".records")
        staged = target.with_name(target.name + ".tmp")
        try:
            # Pin records first; both backups use precisely the same read cut as attachment.
            with records_read_cut(self, _for_backup=True) as cut:
                with closing(sqlite3.connect(str(staged))) as side:
                    cut.records.backup(side)
                cut.records.rollback()  # Purges need not wait for the canonical copy.
                cut.canonical.backup(dest)
            staged.replace(target)
        finally:
            with suppress(OSError):
                staged.unlink(missing_ok=True)

    # -- Lifecycle ----------------------------------------------------------

    def _reopen_connection(self, *, require_existing: bool = True) -> None:
        """Reopen the underlying SQLite handle in place while keeping this store's identity and state.

        Callers hold ``LCMEngine._storage_lock`` (never ``_write_lock`` inside
        ``_storage_lock``, preserving the codebase's ``_write_lock -> _storage_lock`` order).
        """
        if self._conn is not None:
            return
        was_released = bool(getattr(self, "_released_by_unload", False))
        try:
            self._open_store_connection(require_existing=require_existing)
            has_messages = self._conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'messages'"
            ).fetchone()
            if has_messages is None:
                self._init_schema()
            else:
                self._setup_trigrams()
            if getattr(self, "_held_locks_enabled", False):
                self.hold_locks()
            self._connection_epoch = getattr(self, "_connection_epoch", 0) + 1
            self.__dict__.pop("_released_by_unload", None)
        except BaseException:
            self._close_connection(checkpoint_wait=0.0)
            if was_released:
                self._released_by_unload = True
            raise

    def _close_connection(self, *, checkpoint_wait: float | None = None) -> None:
        self.__dict__.pop("_released_by_unload", None)
        conn = getattr(self, "_conn", None)
        if conn:
            # Graceful shutdown hygiene: checkpoint committed WAL frames before
            # releasing the connection.  This does not run on crash/kill, and
            # PASSIVE can leave frames behind when another reader is active.
            if checkpoint_wait is None or checkpoint_wait > 0:
                try:
                    if checkpoint_wait is None:
                        held_checkpoint(conn)
                    else:
                        held_checkpoint(conn, wait=min(0.2, checkpoint_wait))
                except sqlite3.Error:
                    pass  # best-effort only; don't let this mask the real close()
            if self._file_locks:
                release_store_locks(self._file_locks)
            conn.close()
            self._conn = None
            carried = getattr(self, "_carried_relation_connections", None)
            if carried is not None:
                carried.discard(conn)
            mem_conns = self.__dict__.get("_memory_relation_connections")
            if isinstance(mem_conns, dict):
                mem_conns.pop(conn, None)
            mem_gens = self.__dict__.get("_memory_relation_generations")
            if isinstance(mem_gens, dict):
                mem_gens.pop(conn, None)

    def close(self) -> None:
        self._close_connection()

    def __del__(self) -> None:  # pragma: no cover - defensive resource cleanup
        try:
            self.close()
        except Exception:
            pass
