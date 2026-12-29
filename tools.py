"""Tool handlers for LCM — the code that runs when the LLM calls each tool."""

from __future__ import annotations

import codecs
import copy
import heapq
import json
import logging
import math
import os
import re
import sqlite3
import stat
import threading
import time
import unicodedata
from contextlib import closing, contextmanager, nullcontext, suppress
from contextvars import ContextVar
from types import SimpleNamespace
from datetime import date, datetime, timezone
from functools import partial
from itertools import zip_longest
from pathlib import Path
from typing import Any, Dict, TYPE_CHECKING

from . import recall_delivery
from .cpu_capacity import effective_cpus
from .store_owner import StoreOwnerRefused
from .externalize import (
    _inspect_top_level_json_string_fields_before_content as _externalized_top_level_fields_before_content,
    _read_externalized_payload_metadata_prefix_from_handle,
    extract_externalized_ref,
    find_externalized_payload_for_message,
    get_large_output_storage_dir,
    load_externalized_payload,
    read_externalized_payload_metadata_prefix,
    read_externalized_payload_search_prefix,
)
from .embedding_provider import (
    ProviderNotWarmedUp,
    ProviderUnavailable,
    VoyageError,
    default_chunk_model,
    probe_provider_availability,
    resolve_provider,
)
from .diagnostics import (
    DAMAGED_STORE,
    damaged_store_answer,
    fresh_sqlite_check,
    _has_lifecycle_fragmentation,
    _state_db_path_for_engine,
    doctor_guidance_for_checks,
    sqlite_wal_reset_check,
    survival_fit_count,
)
from .dag import build_nodes_fts_spec
from .db_bootstrap import (
    check_external_content_fts_integrity,
    inspect_lcm_schema_health,
    load_integrity_failed,
    sqlite_wal_reset_affected,
)
from .extraction import sanitize_pre_compaction_content
from .inactive_record import inactive_record_notice
from .level3_repair import scan_level3_fragments
from .ingest_policy import embedding_prefix_suffix, split_prefix_revision, embedding_prefix_status
from .ingest_protection import (
    EmbeddingIdentityStaleError,
    EmbeddingPrivacyPolicyError,
    EmbeddingPrivacyResidualRefused,
    embedding_privacy_revision,
    embedding_provider_requires_privacy,
    externalized_payload_stats,
    extract_ingest_externalized_refs,
    protect_embedding_text,
    restore_ingest_payload_placeholders,
    scan_externalized_payload_integrity,
    scan_sqlite_payload_risks,
    sensitive_pattern_status,
    validate_embedding_privacy_dispatch,
)
from . import memory_tools as _memory_tools
from . import evidence_tools as _evidence_tools
from . import inspect_tools as _inspect_tools
from . import expansion_evidence
from . import expand_query_tools as _expand_query_tools
from . import expand_tools as _expand_tools
from .presets import preset_status_payload
from . import recent as _recent
from .retrieval_context import RetrievalContext
from .rollup_periods import UTC_CALENDAR, RollupCalendar, engine_calendar
from .summary_prefix import COVER_NOTE_PREFIX, is_cover_note
from .retrieval_core import (
    _hit_identity,
    _lcm_recall_excerpt_expand_hint,
    _lcm_recall_recency_boost as _lcm_recall_recency_boost,  # re-export for direct imports; the prior runs it in retrieval_core
    apply_prior,
    _LCM_RECALL_RRF_K,
    _LCM_RECALL_WORDS_ONLY_RRF_K,
    fuse_candidates,
    rows_in_window,
    window_rows_last,
    words_then_meaning,
    swap_in_best_summary,
    collapse_duplicate_candidates,
    collapse_duplicate_hits,
    duplicate_identity_rows,
    fts_anchor_index,
    place_fts_anchor,
    _lcm_grep_confidence,
    _lcm_grep_deadline_error,
    _resolve_semantic_conversation_scope,
    _shape_message_hit,
    _shape_summary_hit,
    hydrate_chunk_hits,
    hydrate_semantic_nodes,
    incomplete_sentence,
    indexed_sentence,
    keep_word_hits,
    lead_with_incomplete,
    rrf_fuse,
    run_chunk_knn,
    run_knn,
)
from .search_query import (
    AGE_DECAY_RATE, LIKE_TERM_LIMIT, build_recall_or_query, contains_emoji, is_identifier_shaped_query,
    extract_quoted_phrases, extract_search_terms, normalize_search_sort, recall_content_terms,
    requires_like_fallback, sanitize_like_query, agent_grep_operands,
)
from .sidecar_ingest import sidecar_session_id
from .head_copy import (
    SUMMARY_TAKEN_OFF as _SUMMARY_TAKEN_OFF, _could_be_head_copy, _head_copy_candidate, exclude_head_copies, head_copies_in_list, known_head_copies_in_rows, known_head_copy_ids,
)
from .store import _normalize_observed_at, build_message_fts_spec, is_own_answer
from .vector_store import VectorStore, _interrupt_read_on_deadline
from .config import effective_embedding_model, LCMConfig, embedding_provider_id, normalize_embedding_provider, profile_bound
from .config import _recall_extra_entries, _recall_later_statements, _recall_snippet_window_hits

if TYPE_CHECKING:
    from .engine import LCMEngine


logger = logging.getLogger(__name__)


def _combined_result_sort_key(result: dict[str, Any], sort: str) -> tuple:
    sort_timestamp = float(result.get("_sort_ts") or 0.0)
    rank = result.get("_sort_rank")
    rank_value = float(rank) if rank is not None else float("inf")
    directness = float(result.get("_sort_directness") or 0.0)
    type_bias = 0 if result.get("type") == "message" else 1
    # BM25 ranks and payload byte offsets are incomparable. Keep the existing
    # history ordering in tier 0; sidecars follow in tier 1 and use byte offset
    # only as their native in-tier tie-break.
    rank_tier = 1 + int(result.get("_match_tier") or 0) if result.get("type") == "externalized" else 0  # #2586
    role = result.get("role")
    if role == "user":
        role_bias = 0
    elif role == "assistant":
        role_bias = 1
    elif role == "tool":
        role_bias = 2
    else:
        role_bias = 1

    # First of all: copies that LCM-X's own tools answered stand behind everything they were made from.
    own = is_own_answer(result)
    effective_directness = directness if result.get("type") == "message" else (directness * 0.8)

    if sort == "relevance":
        return (own, rank_tier, rank_value, -effective_directness, role_bias, -sort_timestamp, type_bias)

    if sort == "hybrid":
        age_hours = max(0.0, (time.time() - sort_timestamp) / 3600.0)
        blended = rank_value / (1 + (age_hours * AGE_DECAY_RATE)) if rank is not None else float("inf")
        summary_override = int(result.get("_hybrid_summary_override") or 0)
        return (
            own,
            -summary_override,
            rank_tier,
            blended,
            -effective_directness,
            role_bias,
            -sort_timestamp,
            type_bias,
        )

    if result.get("type") == "message":
        return (own, rank_tier, -sort_timestamp, type_bias, role_bias, rank_value, 0.0, float("inf"))
    return (own, rank_tier, -sort_timestamp, type_bias, 0, rank_value, 0.0, role_bias)


def _found_every_word(answer: str, operands: list[str]) -> bool:
    """Whether an own answer holds the words, or other forms of them, in what it found, not only in the question it repeats."""
    found = re.sub(r'(?:query|prompt)\\*": \\*".*?\\*"[,}]|names_searched\\*": \[.*?\\*"\]|>>>|<<<', "", answer)
    if start := re.match(r'[^{]*\{\s*"(?:(?:query|prompt)"|\w+":\s*(?:"\{\s*(\\+)")?)', answer):
        # The names of the answer's own fields (session_id, limit) are no find. Inside a wrapper ({"result": "{...}"}) they have
        # a backslash; a word in quotes in the text that was found always has more of them. An answer with another start is left as it is.
        # A question that is JSON itself ({"query": "{...}"}) is no wrapper.
        level = re.escape(start[1] or "")
        found = re.sub(rf'(?<!\\){level}"\w+{level}":', " ", found)
    found += " " + re.sub(r"\\+[nrt]", " ", found)  # inside JSON a line break would become part of the next word
    with suppress(sqlite3.Error, UnicodeError), closing(sqlite3.connect(":memory:")) as scratch:
        for table, rule in (("typed", "unicode61"), ("forms", "porter unicode61")):
            scratch.execute(f"CREATE VIRTUAL TABLE {table} USING fts5(content, tokenize='{rule}')")
            scratch.execute(f"INSERT INTO {table} VALUES (?)", (found,))
        return all(any(
            scratch.execute(f"SELECT 1 FROM {table} WHERE {table} MATCH ?", (word,)).fetchone()
            for table in (("typed",) if word[-1] in '"*' else ("typed", "forms"))) for word in operands)
    return False


def _require_engine(kwargs: Dict[str, Any]) -> "LCMEngine | None":
    engine = kwargs.get("engine")
    return engine if engine is not None else None


def _get_session_node(
    engine: "LCMEngine",
    node_id: int,
    *,
    session_id: str | None = None,
):
    session_id = engine.current_session_id if session_id is None else session_id
    node = engine._dag.get_node(node_id)
    if node is None or node.session_id != session_id:
        return None
    return node


def _session_expand_hint(node_id: int, session_id: str) -> str:
    return f"lcm_expand(node_id={node_id}, session_id={session_id!r})"


def _reader_any_session(engine: "LCMEngine") -> bool:
    """True only on the read-only ``lcm-x mcp`` reader's engine (#1192).

    The reader has no current session and serves one store the local user owns, so
    its externalized-payload lookups may reach any session of that store. Hermes'
    engine never sets the attribute; the identity check keeps a mock engine (whose
    auto-attributes are truthy) on today's session-scoped behaviour.
    """
    return getattr(engine, "_reader_any_session", False) is True


def _engine_vector_store_cls(engine: "LCMEngine") -> Any:
    """The KNN backend class: this module's ``VectorStore`` unless the engine binds one (#1192).

    Resolved at call time through the module namespace, so tests that monkeypatch
    ``tools.VectorStore`` still govern the backend. Only the read-only reader binds
    ``_vector_store_cls`` (its constructor never writes the store).
    """
    bound = getattr(engine, "_vector_store_cls", None)
    return bound if isinstance(bound, type) else VectorStore


def _externalized_expand_hint(ref: str, session_id: str) -> str:
    return f"lcm_expand(externalized_ref={ref!r}, session_id={session_id!r})"


def _session_and_lineage(engine: "LCMEngine", session_id: str) -> set[str]:
    lineage = getattr(engine, "_rotation_predecessor_session_ids", None)
    return {session_id, *(lineage(session_id) if callable(lineage) else [])}


def _is_inside_named_profile(path: Path, home: Path) -> bool:
    profiles = home / "profiles"
    try:
        profiles.stat()
    except FileNotFoundError:
        return False
    profile_dirs = (profiles, *profiles.iterdir())
    for parent in (path, *path.parents):
        if parent.is_relative_to(home):
            if any(os.path.samefile(parent, profile) for profile in profile_dirs):
                return True
    return False


def _payload_storage_contained(engine, storage_dir: Path, ref: str = "") -> bool:
    try:
        home = Path(engine._hermes_home).expanduser().resolve()
        storage_dir = storage_dir.resolve()
        payload_path = (storage_dir / ref).resolve()
        return bool(engine._hermes_home) and storage_dir.is_relative_to(home) and (
            payload_path.is_relative_to(storage_dir)
            and not _is_inside_named_profile(storage_dir, home)
            and not _is_inside_named_profile(payload_path, home))
    except (OSError, RuntimeError, ValueError):
        return False


def _get_externalized_payload(
    engine: "LCMEngine",
    ref: str,
    *,
    allowed_session_ids: set[str] | None = None,
    require_profile_containment: bool = False,
) -> dict[str, Any] | None:
    # The reader reads any session's payload only when the caller gives no session filter (an explicit
    # session_id, or node expansion's sessions, filters as in Hermes). That read crosses sessions, so
    # it first runs the containment checks Hermes runs for an explicit session.
    any_session = _reader_any_session(engine) and not require_profile_containment and not allowed_session_ids
    if require_profile_containment or any_session:
        if not engine._hermes_home or not ref or Path(ref).name != ref:
            return None
        try:
            storage_dir = get_large_output_storage_dir(
                engine._config, hermes_home=engine._hermes_home, create=False)
            if not _payload_storage_contained(engine, storage_dir, ref):
                return None
        except (OSError, RuntimeError, ValueError):
            return None
    payload = load_externalized_payload(ref, config=engine._config, hermes_home=engine._hermes_home)
    if payload is None:
        return None
    payload.pop("structured", None)
    payload_session_id = payload.get("session_id") or ""
    if require_profile_containment and not payload_session_id:
        return None
    if any_session:
        return payload
    allowed = allowed_session_ids
    if not allowed:
        # #680: a ref written before a compression-boundary rotation stays readable.
        lineage = getattr(engine, "_rotation_predecessor_session_ids", None)
        allowed = {engine.current_session_id, *(lineage(engine.current_session_id) if callable(lineage) else [])}
    if payload_session_id and payload_session_id not in allowed:
        return None
    return payload


def _truncate_text_to_token_budget(text: str, max_tokens: int) -> tuple[str, bool]:
    from .tokens import count_tokens

    if max_tokens <= 0 or not text:
        return "", bool(text)

    if count_tokens(text) <= max_tokens:
        return text, False

    low = 0
    high = len(text)
    best = ""
    while low <= high:
        mid = (low + high) // 2
        candidate = text[:mid]
        if count_tokens(candidate) <= max_tokens:
            best = candidate
            low = mid + 1
        else:
            high = mid - 1
    return best, True


def _coerce_query_arg(value: Any) -> str:
    """Coerce a tool ``query`` argument to a stripped string.

    A model can emit ``{"query": null}`` or a bare number. Only ``None`` means
    "no query" -- a falsy number such as ``0`` is a legitimate search term, so
    this cannot collapse to ``value or ""``.
    """
    return "" if value is None else str(value).strip()


def _parse_int_value(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def _parse_non_negative_int(value: Any, default: int) -> int:
    return max(0, _parse_int_value(value, default))


def _parse_positive_int(value: Any, default: int) -> int:
    return max(1, _parse_int_value(value, default))


def _parse_optional_float(value: Any, name: str) -> tuple[float | None, str | None]:
    if value is None:
        return None, None
    try:
        return float(value), None
    except (TypeError, ValueError, OverflowError):
        return None, f"{name} must be a number"


def _parse_optional_timestamp(value: Any, name: str) -> tuple[float | None, str | None]:
    if value is None:
        return None, None
    invalid = f"{name} must be a Unix timestamp or timezone-aware ISO 8601 string"
    non_finite = f"{name} must be a finite Unix timestamp or timezone-aware ISO 8601 string"
    if isinstance(value, bool):
        return None, invalid
    numeric = isinstance(value, (int, float))
    candidate = value if numeric else str(value).strip()
    if candidate == "":
        return None, f"{name} must not be empty"
    try:
        timestamp = float(candidate)
    except OverflowError:
        return None, non_finite
    except (TypeError, ValueError):
        if numeric:
            return None, invalid
        iso_text = candidate[:-1] + "+00:00" if candidate.endswith("Z") else candidate
        try:
            parsed = datetime.fromisoformat(iso_text)
        except ValueError:
            return None, invalid
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            return None, f"{name} ISO timestamp must include a timezone offset or Z"
        timestamp = parsed.timestamp()
    return (timestamp, None) if math.isfinite(timestamp) else (None, non_finite)


def _parse_search_time_bounds(
    args: Dict[str, Any], engine: Any,
) -> tuple[float | None, float | None, str | None, str | None]:
    calendar = engine_calendar(engine)
    zone = None
    bounds = []
    for name in ("time_from", "time_to"):
        value = args.get(name)
        if calendar.enabled and isinstance(value, str):
            value = value.strip()
        if calendar.enabled and isinstance(value, str) and re.fullmatch(r"[0-9]{8}", value):
            return None, None, None, f"{name} must use {value[:4]}-{value[4:6]}-{value[6:]} for a date"
        if calendar.enabled and isinstance(value, str) and re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
            try:
                day = date.fromisoformat(value)
            except ValueError:
                return None, None, None, f"{name} is not a valid date: {value}"
            try:
                start, end = calendar.bounds("day", day)
            except (ValueError, OverflowError):
                return None, None, None, f"{name} date {value} is outside the supported range in {calendar.name}"
            if start >= end:
                return None, None, None, f"{name} date {value} does not exist in {calendar.name}"
            zone = calendar.name
            timestamp = start.timestamp() if name == "time_from" else math.nextafter(end.timestamp(), -math.inf)
        else:
            timestamp, error = _parse_optional_timestamp(value, name)
            if error:
                return None, None, None, error
        bounds.append(timestamp)
    lower, upper = bounds
    if lower is not None and upper is not None and upper < lower:
        return None, None, None, "time_to must be greater than or equal to time_from"
    return lower, upper, zone, None


def _parse_grep_role(value: Any) -> tuple[str | None, str | None]:
    if value is None:
        return None, None
    role = str(value or "").strip()
    valid_roles = {"system", "user", "assistant", "tool", "unknown"}
    if role not in valid_roles:
        return None, "role must be one of: system, user, assistant, tool, unknown"
    return role, None


def _parse_retrieval_excluded_session_ids(
    args: Dict[str, Any], current_session_id: str
) -> tuple[set[str], str | None]:
    exclude_current_session = args.get("exclude_current_session", False)
    if not isinstance(exclude_current_session, bool):
        return set(), "exclude_current_session must be a boolean"
    raw_session_ids = args.get("exclude_session_ids", [])
    if not isinstance(raw_session_ids, list):
        return set(), "exclude_session_ids must be an array of strings"
    excluded: set[str] = set()
    for value in raw_session_ids:
        if not isinstance(value, str) or not value.strip():
            return set(), "exclude_session_ids must contain only non-empty strings"
        excluded.add(value.strip())
    if exclude_current_session and current_session_id:
        excluded.add(current_session_id)
    return excluded, None


# Tables whose distinct ``session_id`` values define the eligible retrieval
# scope. Both carry a ``session_id``-LEADING index (``idx_msg_session_ts`` and
# ``idx_nodes_session_latest``), which is what makes the skip-scan below an
# indexed seek rather than a corpus scan. Fixed literals -- never interpolate
# caller input into the statement.
_RETRIEVAL_SESSION_SCOPE_TABLES = ("messages", "summary_nodes")

# Loose index scan ("skip scan"): seek once per DISTINCT session_id instead of
# reading every row and sorting a temp B-tree. Cost is O(sessions * log rows),
# not O(rows). Measured on 300k messages + 9k summary nodes over 300 sessions:
# 66.2 ms (SCAN + USE TEMP B-TREE FOR DISTINCT) -> 0.5 ms (SEARCH ... session_id>?).
_RETRIEVAL_DISTINCT_SESSIONS_SQL = """
        WITH RECURSIVE distinct_sessions(session_id) AS (
            SELECT MIN(session_id) FROM {table}
            UNION ALL
            SELECT (
                SELECT MIN(session_id) FROM {table}
                WHERE session_id > distinct_sessions.session_id
            )
            FROM distinct_sessions
            WHERE distinct_sessions.session_id IS NOT NULL
        )
        SELECT session_id FROM distinct_sessions WHERE session_id IS NOT NULL
"""


def _retrieval_candidate_session_ids(
    engine: "LCMEngine",
    excluded_session_ids: set[str],
    *,
    deadline: float | None = None,
) -> tuple[list[str] | None, bool]:
    """Resolve the eligible-session whitelist for a retrieval exclusion set.

    Returns ``(candidate_session_ids, enumeration_timed_out)``. ``None`` means
    "no exclusions, no whitelist needed"; ``[]`` means "exclusions left no
    eligible session". The second element is True only when ``deadline`` lapsed
    mid-enumeration -- callers must fail CLOSED on it (drop the arms that depend
    on the whitelist), never fall back to ``None``, which would silently
    discard the caller's hard exclusion filter.
    """
    if not excluded_session_ids:
        return None, False
    # Liveness gate only. The enumeration itself runs on its OWN connection
    # (below); a closed store still means "no eligible session", fail closed.
    if engine._store.connection is None:
        return [], False
    # An already-lapsed budget fails closed before any DB work: the progress
    # handler only fires every N opcodes, so a short query could otherwise slip
    # past an expired deadline purely because it was cheap.
    if deadline is not None and time.monotonic() >= deadline:
        return [], True
    sessions: set[str] = set()
    # Deadline ownership stays on a private connection; the shared store may
    # already carry another operation's connection-global progress handler.
    connection: sqlite3.Connection | None = None
    try:
        from .retrieval_core import _store_resolved_db_path

        db_path = _store_resolved_db_path(engine._store)
        connection = sqlite3.connect(
            f"{db_path.as_uri()}?mode=ro",
            uri=True,
            timeout=(
                5.0
                if deadline is None
                else max(0.001, deadline - time.monotonic())
            ),
        )
        connection.execute("PRAGMA query_only=ON")
        with _interrupt_read_on_deadline(connection, deadline):
            for table in _RETRIEVAL_SESSION_SCOPE_TABLES:
                sql = _RETRIEVAL_DISTINCT_SESSIONS_SQL.format(table=table)
                try:
                    row = connection.execute(
                        f"SELECT json_group_array(session_id) FROM ({sql})"
                    ).fetchone()
                    sessions.update(json.loads(row[0]))
                except (sqlite3.Error, MemoryError) as exc:
                    if not isinstance(exc, MemoryError) and getattr(exc, "sqlite_errorcode", None) not in (
                        sqlite3.SQLITE_TOOBIG, sqlite3.SQLITE_NOMEM,
                    ):
                        raise
                    rows = connection.execute(sql).fetchall()
                    sessions.update(str(row[0]) for row in rows if row[0] is not None)
            if deadline is not None and time.monotonic() >= deadline:
                return [], True
    except sqlite3.OperationalError:
        if deadline is not None and time.monotonic() >= deadline:
            return [], True
        raise
    finally:
        if connection is not None:
            connection.close()
    # The exclusion difference moves to Python: both ``session_id`` columns are
    # declared TEXT NOT NULL, so set difference on the stringified values is
    # exactly the SQL ``NOT IN`` it replaces, without a second pass over rows.
    return sorted(sessions - excluded_session_ids), False


def _parse_strict_int(value: Any, name: str) -> tuple[int | None, str | None]:
    try:
        if isinstance(value, bool):
            raise ValueError
        return int(value), None
    except (TypeError, ValueError, OverflowError):
        return None, f"{name} must be an integer"


_LCM_GREP_VALID_SCOPES = frozenset({"current", "all", "session"})
_LCM_GREP_VALID_CONTENT_SCOPES = frozenset({"history", "externalized", "both"})
_LCM_MEMORY_LOOKUP_LIMITS = (20, 50)
_LCM_MEMORY_LIST_LIMITS = (50, 200)
_LCM_GREP_HARD_LIMIT_CAP = 200
READER_PAYLOAD_FILE_CAP = 128
READER_PAYLOAD_BYTE_CAP = 8 * 1024 * 1024
_LCM_GREP_EXTERNALIZED_FILE_CAP = 256
_LCM_GREP_EXTERNALIZED_DISCOVERY_CAP = 4096
_LCM_GREP_EXTERNALIZED_METADATA_READ_BYTES = 64 * 1024
_LCM_GREP_EXTERNALIZED_CONTENT_BYTES = 512_000
# Saved outputs of other chats (#3661): a whole file up to 16 MiB, newest first, for at most half a second per call.
_LCM_GREP_WIDE_PAYLOAD_BYTES = 16 * 1024 * 1024
_LCM_GREP_WIDE_PAYLOAD_SECONDS = 0.5
_LCM_GREP_EXTERNALIZED_DOCUMENT_TAIL_BYTES = 64 * 1024
_LCM_GREP_RESPONSE_CHAR_CAP = 64_000
_LCM_RECENT_DEFAULT_LIMIT = 10
_LCM_RECENT_HARD_LIMIT_CAP = 200
_LCM_RECENT_FRONTIER_WORK_LIMIT = 4096
_LCM_GREP_HYBRID_CANDIDATE_CAP = 500
_LCM_GREP_SEMANTIC_SNIPPET_CHARS = 300
_LCM_GREP_ANY_TERM_S = 2.0  # the most that the try with any of the words may add when a page is there already
_LCM_GREP_WORD_FORMS_S = 1.0  # the most that the search for other forms of the words may add
_LCM_GREP_RRF_K = 60
# -- lcm_recall (cross-conversation forever-memory recall) --
_LCM_RECALL_DEFAULT_LIMIT = 8
_LCM_RECALL_LIMIT_CAP = 25
_LCM_RECALL_DEFAULT_SCOPE_BIAS = 0.5
_LCM_RECALL_SNIPPET_CHARS = 300
_LCM_RECALL_RESPONSE_CHAR_CAP = 64_000
_LCM_QUERY_STATE_DEFAULT_LIMIT = 25
_LCM_QUERY_STATE_LIMIT_CAP = 50
_LCM_QUERY_STATE_RESPONSE_CHAR_CAP = 64_000
_LCM_COMPUTE_RESPONSE_CHAR_CAP = 64_000
_LCM_RECALL_VALID_INCLUDE = frozenset({"all", "summaries", "verbatim"})
# A slow first FTS arm must not consume the whole shared recall deadline when a
# real semantic route is configured. FTS-only/degraded installs keep the full
# budget; hybrid recall reserves the remainder for provider resolution, vector
# arms, hydration, fusion, and optional reranking.
_LCM_RECALL_FTS_MAX_BUDGET_FRACTION = 0.25
_LCM_RECALL_EXACT_RERUN_TIME_SHARE = 0.5
# Disclosure for a capped FTS expiry. Removed again when the arm is re-run (#265).
_LCM_RECALL_FTS_CAPPED_REASON = "full-text arm capped to preserve semantic recall budget"
# The vector-corpus preflight guards the budget split above, so its own scan
# must never be able to spend the request budget it exists to protect: a
# no-match probe over a large fully-orphaned corpus has to exhaust candidates
# despite LIMIT 1, and aborting that scan only at the REQUEST deadline would
# hand FTS an already-expired budget — no arm runs at all. The preflight
# therefore gets a small independent scan budget; expiry fails open to False,
# which keeps the full remaining budget with the FTS arm.
_LCM_RECALL_PREFLIGHT_MAX_BUDGET_S = 0.25
_LCM_RECALL_PREFLIGHT_BUDGET_FRACTION = 0.1
_LCM_RECALL_VALID_DETAIL = frozenset({"snippets", "answer_ready"})
_LCM_RECALL_ANSWER_READY_PER_SESSION_LIMIT = 5
_LCM_RECALL_ANSWER_READY_EXPANDED_HIT_LIMIT = 8
# Bounded per-node fan-out when reference-strict delivery carries summary-KNN
# relevance onto the source messages beneath a ranked node. Small on purpose:
# the point is to make the SESSION reachable with citable evidence, and the FTS
# and chunk arms are what rank individual messages inside it.
_LCM_RECALL_SUMMARY_SOURCE_PER_NODE = 4
# How many candidate rows reference-strict selection reads per batch while it
# walks the ranking. Verification needs the row, so the walk reads AHEAD of the
# cursor in waves: a bounded number of batched reads per request rather than one
# read per candidate it has to skip.
_LCM_RECALL_STRICT_READ_WAVE = 32
_LCM_RECALL_ANSWER_READY_CONTENT_CHARS = 2_400
_LCM_LOAD_SESSION_DEFAULT_LIMIT = 100
_LCM_LOAD_SESSION_HARD_LIMIT_CAP = 200
_LCM_LOAD_SESSION_DEFAULT_MAX_CONTENT_CHARS = 4000
_LCM_LOAD_SESSION_HARD_MAX_CONTENT_CHARS = 20_000
_LCM_RECENT_MAX_RESPONSE_CHARS = _LCM_LOAD_SESSION_HARD_MAX_CONTENT_CHARS
_LCM_INSPECT_DEFAULT_LIMIT = 20
_LCM_INSPECT_HARD_LIMIT_CAP = 200
_LCM_EXPAND_QUERY_SESSION_ID_CAP = 20
_LCM_INSPECT_REF_SCAN_MESSAGE_LIMIT = 10_000
_LCM_INSPECT_PAYLOAD_METADATA_READ_BYTES = 16_384
_LCM_INSPECT_MAX_RESPONSE_CHARS = 20_000
_OPERATOR_TEXT_FIELD_MAX_CHARS = 1_000


def lcm_memory(args: Dict[str, Any], **kwargs) -> str:
    """Read a cited entity card or assertion subject registry."""
    return _memory_tools.lcm_memory(args, **kwargs)


def lcm_query_state(args: Dict[str, Any], **kwargs) -> str:
    """Return bounded typed assertion state with exact source provenance."""
    return _evidence_tools.lcm_query_state(args, **kwargs)


def lcm_compute(args: Dict[str, Any], **kwargs) -> str:
    """Run a pure operation over exact, selector-supplied evidence refs."""
    return _evidence_tools.lcm_compute(args, **kwargs)


def lcm_evidence_pack(args: Dict[str, Any], **kwargs) -> str:
    """Build a bounded exact-evidence packet and optional canonical trace."""
    return _evidence_tools.lcm_evidence_pack(args, **kwargs)


def lcm_compile_evidence(args: Dict[str, Any], **kwargs) -> str:
    """Compile evidence through legacy proposal or deterministic auto mode."""
    return _evidence_tools.lcm_compile_evidence(args, **kwargs)


_LCM_RETRIEVE_RESPONSE_CHAR_CAP = 64_000
_LCM_RETRIEVE_ARGUMENTS = frozenset({
    "action",
    "retrieval_id",
    "question",
    "question_date",
    "identity",
    "requirements",
    "missing_slot",
    "tool",
    "tool_args",
    "resolved_slots",
    "selected_refs",
    "computation",
})


def lcm_retrieve(args: Dict[str, Any], **kwargs) -> str:
    """Drive one bounded retrieval episode inside the answerer's tool turn."""
    return _evidence_tools.lcm_retrieve(args, **kwargs)


def _slice_content_for_response(content: str, max_tokens: int, content_offset: int = 0) -> dict[str, Any]:
    content = content or ""
    content_offset = min(max(0, content_offset), len(content))
    sliced, _ = _truncate_text_to_token_budget(content[content_offset:], max_tokens)
    if not sliced and content_offset < len(content):
        # A tiny token budget can fail to fit even the next character. Return one
        # character anyway so callers make deterministic, lossless cursor progress
        # instead of receiving has_more=true with the same content_offset forever.
        sliced = content[content_offset:content_offset + 1]
    next_content_offset = content_offset + len(sliced)
    has_more = next_content_offset < len(content)
    return {
        "content": sliced,
        "content_chars": len(content),
        "content_offset": content_offset,
        "content_returned_chars": len(sliced),
        "content_truncated": has_more,
        "next_content_offset": next_content_offset if has_more else 0,
        "has_more": has_more,
    }


def _query_terms_for_match_window(query: str | None) -> list[str]:
    if not query:
        return []
    terms: list[str] = []
    normalized_query = " ".join(re.findall(r"\w+", query))
    if normalized_query:
        terms.append(normalized_query)

    def add_term(term: str) -> None:
        term = term.strip()
        if not term:
            return
        terms.append(term)
        parts = [part for part in re.split(r"[^\w]+", term) if part]
        if len(parts) > 1:
            terms.append(" ".join(parts))
        terms.extend(part for part in parts if len(part) >= 2)

    for quoted in re.findall(r'"([^"]+)"', query):
        add_term(quoted)
    for token in re.findall(r"[\w][\w:-]*\*?", query):
        token = token.rstrip("*").strip()
        if not token or token.upper() in {"AND", "OR", "NOT", "NEAR"}:
            continue
        if ":" in token:
            token = token.rsplit(":", 1)[-1]
        if len(token) >= 2:
            add_term(token)
    seen: set[str] = set()
    unique: list[str] = []
    for term in sorted(terms, key=len, reverse=True):
        key = term.casefold()
        if key not in seen:
            seen.add(key)
            unique.append(term)
    return unique


# Between the tokens of a quoted phrase: an FTS5 phrase matches adjacent tokens across punctuation and line breaks.
# Only characters that are certainly unicode61 separators count (whitespace, ASCII punctuation); marks and
# private-use characters stay inside a token, and any other gap falls back to the raw-query offset.
_RECALL_PHRASE_GAP = r"[\s!-/:-@\[-`{-~]+"


def _content_offset_for_query_match(content: str, query: str | None) -> int:
    folded = content.casefold()
    for term in _query_terms_for_match_window(query):
        index = folded.find(term.casefold())
        if index >= 0:
            return index
    return 0


def _full_content_slice(content: str, content_offset: int = 0) -> dict[str, Any]:
    content = content or ""
    content_offset = min(max(0, content_offset), len(content))
    sliced = content[content_offset:]
    return {
        "content": sliced,
        "content_chars": len(content),
        "content_offset": content_offset,
        "content_returned_chars": len(sliced),
        "content_truncated": False,
        "next_content_offset": 0,
        "has_more": False,
    }


def _restore_ingest_placeholder_for_lookup(
    content: str,
    ref: str | None,
    payload: dict[str, Any] | None,
    *,
    config,
    hermes_home: str,
    session_id: str,
) -> str | None:
    if not content or not ref or not payload or payload.get("kind") != "ingest_payload":
        return None
    restored = restore_ingest_payload_placeholders(
        content,
        config=config,
        hermes_home=hermes_home,
        session_id=session_id,
    )
    return restored if restored != content else None


def _is_compact_externalized_marker(content: str, ref: str | None) -> bool:
    if not ref or not content:
        return False
    if len(content) > 512:
        return False
    return (
        content.startswith("[Externalized tool output:")
        or content.startswith("[GC'd externalized tool output:")
        or content.startswith("[Externalized payload:")
        or content.startswith("[GC'd externalized payload:")
        or "[Externalized LCM ingest payload:" in content
    )


_COVER_NOTE_SOURCE_PAGE_SIZE = 200


def _expand_message_sources(
    engine: "LCMEngine",
    node,
    max_tokens: int,
    *,
    source_offset: int = 0,
    source_limit: int | None = None,
    content_offset: int = 0,
    hydrate_externalized_content: bool = False,
    session_id: str | None = None,
    show_tool_calls: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from .tokens import count_tokens

    # ``session_id`` selects the lookup scope: which session owns these rows and
    # may hydrate their externalized payloads. ``from_current_session`` answers a
    # separate question — whether a row belongs to the ACTIVE session — so a
    # cross-session expansion must not advertise archived rows as current.
    current_session_id = engine.current_session_id
    session_id = current_session_id if session_id is None else session_id
    total_sources = len(node.source_ids)
    source_offset = min(max(0, source_offset), total_sources)
    remaining_source_count = max(0, total_sources - source_offset)
    if is_cover_note(node.summary):
        remaining_source_count = min(remaining_source_count, _COVER_NOTE_SOURCE_PAGE_SIZE)
    if source_limit is None:
        source_limit = remaining_source_count
    else:
        source_limit = min(max(0, source_limit), remaining_source_count)
    content_offset = max(0, content_offset)
    source_ids = node.source_ids[source_offset:source_offset + source_limit]
    stored_by_id = engine._store.get_batch(source_ids)
    copies = known_head_copies_in_rows(getattr(engine._store, "connection", None), stored_by_id.values())

    messages: list[dict[str, Any]] = []
    budget_used = calls_used = 0
    next_source_offset: int | None = source_offset
    next_content_offset = content_offset
    has_more = source_offset < total_sources

    for relative_index, store_id in enumerate(source_ids):
        source_index = source_offset + relative_index
        remaining_tokens = max_tokens - budget_used
        if remaining_tokens <= 0:
            next_source_offset = source_index
            next_content_offset = 0
            has_more = True
            break
        stored = stored_by_id.get(store_id)
        if not stored or store_id in copies:
            next_source_offset = source_index + 1
            next_content_offset = 0
            has_more = next_source_offset < total_sources
            continue
        transcript_content = stored.get("content", "")
        content = transcript_content
        content_source = "message"
        externalized = None
        ref_payload = None
        ingest_refs = extract_ingest_externalized_refs(transcript_content)
        ref = ingest_refs[0] if ingest_refs else extract_externalized_ref(transcript_content)
        if ref:
            ref_payload = _get_externalized_payload(
                engine,
                ref,
                allowed_session_ids={session_id, stored.get("session_id", "")},
            )
            if ref_payload is not None and ref_payload.get("kind") != "ingest_payload":
                externalized = ref_payload
        if hydrate_externalized_content and externalized is not None:
            content = externalized.get("content", "")
            content_source = "externalized_payload"
        effective_content_offset = content_offset if source_index == source_offset else 0
        if not hydrate_externalized_content and _is_compact_externalized_marker(content, ref):
            sliced = _full_content_slice(content, effective_content_offset)
        else:
            sliced = _slice_content_for_response(content, remaining_tokens, effective_content_offset)
        # Without the tool calls this text would have fitted: it starts the next page.
        if calls_used and sliced["has_more"] and count_tokens(content) <= remaining_tokens + calls_used:
            next_source_offset = source_index
            next_content_offset = 0
            has_more = True
            break
        expanded = {
            "store_id": stored["store_id"],
            "source_index": source_index,
            "session_id": stored.get("session_id", ""),
            "source": stored.get("source") or "",
            "from_current_session": bool(current_session_id)
            and stored.get("session_id", "") == current_session_id,
            "role": stored["role"],
            "content": sliced["content"],
            "content_chars": sliced["content_chars"],
            "content_offset": sliced["content_offset"],
            "content_returned_chars": sliced["content_returned_chars"],
            "content_truncated": sliced["content_truncated"],
            "next_content_offset": sliced["next_content_offset"],
            "content_source": content_source,
        }
        if content_source == "externalized_payload":
            expanded["transcript_content"] = transcript_content
        if stored.get("role") == "tool":
            if externalized is not None:
                externalized_summary = dict(externalized)
                externalized_summary.pop("content", None)
                expanded["externalized"] = externalized_summary
            if "externalized" not in expanded:
                lookup_candidates = [transcript_content]
                restored_ingest_content = _restore_ingest_placeholder_for_lookup(
                    transcript_content,
                    ref,
                    ref_payload,
                    config=engine._config,
                    hermes_home=engine._hermes_home,
                    session_id=stored.get("session_id", ""),
                )
                if restored_ingest_content is not None:
                    lookup_candidates.insert(0, restored_ingest_content)
                    sanitized_restored = sanitize_pre_compaction_content(restored_ingest_content)
                    if sanitized_restored != restored_ingest_content:
                        lookup_candidates.insert(0, sanitized_restored)
                sanitized_content = sanitize_pre_compaction_content(transcript_content)
                if sanitized_content != transcript_content:
                    lookup_candidates.insert(0, sanitized_content)
                for candidate in lookup_candidates:
                    externalized = find_externalized_payload_for_message(
                        candidate,
                        tool_call_id=stored.get("tool_call_id", ""),
                        session_id=stored.get("session_id", ""),
                        config=engine._config,
                        hermes_home=engine._hermes_home,
                    )
                    if externalized is not None:
                        externalized.pop("structured", None)
                        expanded["externalized"] = externalized
                        break
        if show_tool_calls:
            calls, call_tokens = _expand_tools._shown_tool_calls(stored)
            expanded.update(calls)
            calls_used += call_tokens
            budget_used += call_tokens
        messages.append(expanded)
        budget_used += count_tokens(sliced["content"])
        if sliced["has_more"]:
            next_source_offset = source_index
            next_content_offset = sliced["next_content_offset"]
            has_more = True
            break
        next_source_offset = source_index + 1
        next_content_offset = 0
        has_more = next_source_offset < total_sources
    else:
        has_more = (source_offset + source_limit) < total_sources
        next_source_offset = source_offset + source_limit if has_more else None
        next_content_offset = 0

    pagination = expansion_evidence._pagination_payload(
        total_sources=total_sources,
        source_offset=source_offset,
        content_offset=content_offset,
        source_limit=source_limit,
        returned_sources=len(messages),
        next_source_offset=next_source_offset,
        next_content_offset=next_content_offset,
        has_more=has_more,
    )
    return messages, pagination


def _expand_child_nodes(
    engine: "LCMEngine",
    node,
    max_tokens: int | None = None,
    *,
    source_offset: int = 0,
    source_limit: int | None = None,
    session_id: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from .tokens import count_tokens

    session_id = engine.current_session_id if session_id is None else session_id
    total_sources = len(node.source_ids)
    source_offset = min(max(0, source_offset), total_sources)
    remaining_source_count = max(0, total_sources - source_offset)
    if source_limit is None:
        source_limit = remaining_source_count
    else:
        source_limit = min(max(0, source_limit), remaining_source_count)
    selected_source_ids = node.source_ids[source_offset : source_offset + source_limit]
    children: list[tuple[int, Any]] = []
    for relative_index, child_id in enumerate(selected_source_ids):
        child = engine._dag.get_node(child_id)
        if child is None or child.session_id != session_id:
            continue
        children.append((source_offset + relative_index, child))

    expanded: list[dict[str, Any]] = []
    budget_used = 0
    next_source_offset: int | None = None
    has_more = (source_offset + source_limit) < total_sources
    for source_index, child in children:
        summary = child.summary
        summary_truncated = False
        if max_tokens is not None:
            remaining_tokens = max_tokens - budget_used
            if remaining_tokens <= 0:
                next_source_offset = source_index
                has_more = True
                break
            summary, summary_truncated = _truncate_text_to_token_budget(
                summary, remaining_tokens
            )
        expanded.append(
            {
                "node_id": child.node_id,
                "source_index": source_index,
                "depth": child.depth,
                "summary": summary[:1000] if max_tokens is None else summary,
                "summary_truncated": summary_truncated
                or (max_tokens is None and len(child.summary) > 1000),
                "token_count": child.token_count,
                "source_token_count": child.source_token_count,
                "expand_hint": child.expand_hint,
            }
        )
        budget_used += count_tokens(summary)
        if summary_truncated:
            next_source_offset = source_index + 1
            has_more = next_source_offset < total_sources
            break
        next_source_offset = source_index + 1

    if has_more and next_source_offset is None:
        next_source_offset = source_offset + source_limit

    return expanded, expansion_evidence._pagination_payload(
        total_sources=total_sources,
        source_offset=source_offset,
        content_offset=0,
        source_limit=source_limit,
        returned_sources=len(expanded),
        next_source_offset=next_source_offset,
        next_content_offset=0,
        has_more=has_more,
    )


def _parse_load_session_roles(value: Any) -> tuple[list[str], str | None]:
    if value is None:
        return [], None
    if not isinstance(value, list):
        return [], "roles must be an array of strings"
    roles: list[str] = []
    seen: set[str] = set()
    for item in value:
        role = str(item or "").strip()
        if not role:
            return [], "roles must contain only non-empty strings"
        if role not in seen:
            roles.append(role)
            seen.add(role)
    return roles, None


def _slice_loaded_content(content: Any, max_content_chars: int, words_start: int | None = None) -> dict[str, Any]:
    text = content or ""
    start = words_start or 0
    sliced = text[start:start + max_content_chars]
    has_more = start + len(sliced) < len(text)
    return {
        "content": sliced if words_start is None else _SUMMARY_TAKEN_OFF + sliced,
        "content_chars": len(text),
        "content_returned_chars": len(sliced),
        "content_truncated": has_more,
        "next_content_offset": start + len(sliced) if has_more else 0,
    }


def _serialize_loaded_message(
    engine: "LCMEngine",
    row: dict[str, Any],
    max_content_chars: int,
    *,
    include_exact_ref: bool = False,
    words_start: int | None = None,
) -> dict[str, Any]:
    stored_session_id = row.get("session_id", "")
    content_slice = _slice_loaded_content(row.get("content", "") or "", max_content_chars, words_start)
    item: dict[str, Any] = {
        "store_id": row.get("store_id"),
        "session_id": stored_session_id,
        "source": row.get("source") or "",
        "role": row.get("role"),
        "timestamp": row.get("timestamp", 0),
        "content": content_slice["content"],
        "content_chars": content_slice["content_chars"],
        "content_returned_chars": content_slice["content_returned_chars"],
        "content_truncated": content_slice["content_truncated"],
        "next_content_offset": content_slice["next_content_offset"],
        "from_current_session": bool(engine.current_session_id) and stored_session_id == engine.current_session_id,
    }
    if words_start is not None:
        item["content_offset"] = words_start
    if row.get("tool_call_id"):
        item["tool_call_id"] = row.get("tool_call_id")
    if row.get("tool_calls"):
        item["tool_calls"] = row.get("tool_calls")
    if row.get("tool_name"):
        item["tool_name"] = row.get("tool_name")
    store_id = row.get("store_id")
    if include_exact_ref and isinstance(store_id, int) and content_slice["content_returned_chars"] > 0:
        start = words_start or 0
        item["exact_ref"] = f"lcm:{store_id}:{start}-{start + content_slice['content_returned_chars']}"
    return item


def lcm_load_session(args: Dict[str, Any], **kwargs) -> str:
    """Load an ordered, bounded raw-message page for one explicit session_id."""
    engine = _require_engine(kwargs)
    if engine is None:
        return json.dumps({"error": "LCM engine not initialized"})

    session_id = str(args.get("session_id") or "").strip()
    if not session_id:
        return json.dumps({"error": "session_id is required"})

    raw_limit_arg = args.get("limit", _LCM_LOAD_SESSION_DEFAULT_LIMIT)
    parsed_limit, limit_error = _parse_strict_int(raw_limit_arg, "limit")
    if limit_error:
        return json.dumps({"error": limit_error})
    if parsed_limit is None or parsed_limit <= 0:
        return json.dumps({"error": "limit must be a positive integer"})
    requested_limit = parsed_limit
    limit = min(requested_limit, _LCM_LOAD_SESSION_HARD_LIMIT_CAP)

    raw_max_content_chars = args.get("max_content_chars", _LCM_LOAD_SESSION_DEFAULT_MAX_CONTENT_CHARS)
    max_content_chars, max_content_error = _parse_strict_int(raw_max_content_chars, "max_content_chars")
    if max_content_error:
        return json.dumps({"error": max_content_error})
    if max_content_chars is None or max_content_chars <= 0:
        return json.dumps({"error": "max_content_chars must be a positive integer"})
    requested_max_content_chars = max_content_chars
    max_content_chars = min(max_content_chars, _LCM_LOAD_SESSION_HARD_MAX_CONTENT_CHARS)

    after_store_id, cursor_error = _parse_strict_int(args.get("after_store_id", 0), "after_store_id")
    if cursor_error:
        return json.dumps({"error": cursor_error})
    if after_store_id is None or after_store_id < 0:
        return json.dumps({"error": "after_store_id must be a non-negative integer"})

    roles, roles_error = _parse_load_session_roles(args.get("roles"))
    if roles_error:
        return json.dumps({"error": roles_error})

    time_from, time_from_error = _parse_optional_float(args.get("time_from"), "time_from")
    if time_from_error:
        return json.dumps({"error": time_from_error})
    time_to, time_to_error = _parse_optional_float(args.get("time_to"), "time_to")
    if time_to_error:
        return json.dumps({"error": time_to_error})
    if time_from is not None and time_to is not None and time_to < time_from:
        return json.dumps({"error": "time_to must be greater than or equal to time_from"})
    raw_include_exact_ref = args.get("include_exact_ref", False)
    if not isinstance(raw_include_exact_ref, bool):
        return json.dumps({"error": "include_exact_ref must be a boolean"})
    include_exact_ref = raw_include_exact_ref

    store = engine._store
    if "anchor_store_id" in args:
        anchor, error = _parse_strict_int(args["anchor_store_id"], "anchor_store_id")
        if error:
            return json.dumps({"error": error})
        with store._read_snapshot():
            row = store.get(anchor) if anchor is not None else None
            if not row or row.get("session_id") != session_id:
                return json.dumps({"error": "anchor_store_id must identify a message in session_id"})
            window = {}
            for key, default in (("before", 6), ("after", 12)):
                value, error = _parse_strict_int(args.get(key, default), key)
                if error or value is None:
                    return json.dumps({"error": error or f"{key} must be an integer"})
                window[key] = max(0, min(40, value))
            where, where_args = store._session_load_where(
                session_id, roles=roles or None, time_from=time_from, time_to=time_to,
            )

            copies, starts = head_copies_in_list(store.connection, where, where_args)
            copy_filter = {"_copy_ids": copies} if copies else {}
            total_messages = store._count_session_rows(where, where_args) - len(copies)
            rows = store.load_session_window(
                session_id, anchor_store_id=anchor, window_cap=40, _snapshot_copy_ids=lambda _: copies, **window)
            window_end = rows[-1]["store_id"] if rows else anchor
            if rows and (roles or time_from is not None or time_to is not None):
                rows = [r for r in store.load_session_page(
                    session_id, after_store_id=rows[0]["store_id"] - 1, limit=len(rows),
                    roles=roles or None, time_from=time_from, time_to=time_to, **copy_filter)
                    if r["store_id"] <= window_end]
            remaining = [r for r in rows if r["store_id"] > after_store_id]
            page_rows = remaining[:limit]
            # Never hand back a cursor behind the caller's own exclusive cursor.
            next_cursor = page_rows[-1]["store_id"] if len(remaining) > limit else max(window_end, after_store_id)
            has_more = bool(next_cursor is not None and store.load_session_page(
                session_id, after_store_id=next_cursor, limit=1, roles=roles or None,
                time_from=time_from, time_to=time_to, **copy_filter))
            if not has_more:
                next_cursor = None
    else:
        total_messages, rows, starts = store.load_recall_session_page(
            session_id, after_store_id=after_store_id, limit=limit + 1,
            roles=roles or None, time_from=time_from, time_to=time_to)
        page_rows = rows[:limit]
        has_more = len(rows) > limit
        next_cursor = page_rows[-1]["store_id"] if has_more and page_rows else None

    response: dict[str, Any] = {
        "session_id": session_id,
        "limit": limit,
        "max_content_chars": max_content_chars,
        "after_store_id": after_store_id,
        "total_messages": total_messages,
        "returned_messages": len(page_rows),
        "messages": [
            _serialize_loaded_message(
                engine,
                row,
                max_content_chars,
                include_exact_ref=include_exact_ref,
                words_start=starts.get(row["store_id"]),
            )
            for row in page_rows
        ],
        "next_cursor": next_cursor,
        "has_more": has_more,
    }
    if roles:
        response["roles"] = roles
    if time_from is not None:
        response["time_from"] = time_from
    if time_to is not None:
        response["time_to"] = time_to
    if requested_limit > _LCM_LOAD_SESSION_HARD_LIMIT_CAP:
        response["limit_clamped_from"] = requested_limit
    if requested_max_content_chars > _LCM_LOAD_SESSION_HARD_MAX_CONTENT_CHARS:
        response["max_content_chars_clamped_from"] = requested_max_content_chars
    response.update(_expand_tools._branch_point(engine, session_id))  # #3809
    return json.dumps(response)


def lcm_recent(args: Dict[str, Any], **kwargs) -> str:
    """Serve conversation rollups or fall back; cross-session rollups are future work."""
    return _recent.lcm_recent(args, **kwargs)


_SUBAGENT_SOURCE = "subagent"  # #1931: the source a delegated subagent's stored rows carry


def _annotate_subagent_lineage(engine: "LCMEngine", hits: list[dict[str, Any]]) -> None:
    """#1931: a hit from a delegated subagent session (its rows carry source 'subagent') names its parent."""
    hits = [hit for hit in hits if hit.get("source") == _SUBAGENT_SOURCE]
    parents_of = getattr(getattr(engine, "_store", None), "session_lineage_parents", None)
    if not hits or not callable(parents_of):
        return
    try:
        parents = parents_of({str(hit.get("session_id") or "") for hit in hits})
    except Exception as exc:  # lineage is an annotation; a failed read never drops hits
        logger.debug("LCM subagent lineage read failed: %s", exc)
        return
    for hit in hits:
        parent = parents.get(str(hit.get("session_id") or ""))
        if parent:
            hit["parent_session_id"] = parent
            hit["lineage"] = f"subagent of {parent}"


_PAYLOAD_SESSION_ID = re.compile(rb'"session_id"\s*:\s*("(?:[^"\\]|\\.)*")')


def _payload_first_look(path: Path, words: list[bytes], deadline: float, wanted) -> str:
    """First look at one saved output of any chat (#3661), at a small part of the cost of parsing it.

    "other" when it names only chats that are not ``wanted`` (``None``: every chat is); "parse" when every one of ``words`` stands in its bytes;
    "skip" when one is missing; "cut" when one is missing and the file goes on past the size cap; "time" at the
    deadline. ``words`` are lower-case ASCII letters and digits, which JSON never escapes, so a file without one of
    them cannot match; a file with one of the letters of ``_ASCII_CASE_FOLDS`` is parsed, because the match takes them
    for ASCII ones. A file that cannot be read here is parsed too: the full check names the reason."""
    data = bytearray()
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0))
        try:
            while len(data) < _LCM_GREP_WIDE_PAYLOAD_BYTES:
                if time.monotonic() >= deadline:
                    return "time"
                part = os.read(fd, 1024 * 1024)
                if not part:
                    break
                data += part
                if len(data) == len(part):
                    # LCM writes the owner before the content; a header that says anything unusual is left to the parser.
                    owners = [] if wanted is None else _PAYLOAD_SESSION_ID.findall(
                        part[:_LCM_GREP_EXTERNALIZED_METADATA_READ_BYTES].split(b'"content":')[0])
                    if owners and not any(wanted(json.loads(owner)) for owner in owners):
                        return "other"
                    if not words:
                        return "parse"
        finally:
            os.close(fd)
    except (OSError, ValueError):
        return "parse"
    lowered = bytes(data).lower()
    if all(word in lowered for word in words) or not (
        lowered.isascii() or not any(letter in data for letter in _ASCII_CASE_FOLD_BYTES)
    ):
        return "parse"
    return "cut" if len(data) >= _LCM_GREP_WIDE_PAYLOAD_BYTES else "skip"


def _reader_payload_search(path: Path, budget: int, in_scope,
                           content_bytes: int = _LCM_GREP_EXTERNALIZED_CONTENT_BYTES) -> dict[str, Any]:
    """Validate and search one no-follow file; every unbuffered read spends the budget."""
    result = {"status": "unreadable", "bytes_read": 0}
    fd = -1
    try:
        expected = path.lstat()
        if "\\" in path.name or not stat.S_ISREG(expected.st_mode):
            return result
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
        if os.open in os.supports_dir_fd:
            directory = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0))
            try:
                fd = os.open(path.name, flags, dir_fd=directory)
            finally:
                os.close(directory)
        else:
            fd = os.open(path, flags)
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode) or (opened.st_dev, opened.st_ino) != (expected.st_dev, expected.st_ino):
            return result
        with os.fdopen(fd, "rb", buffering=0) as handle:
            fd = -1
            def read(size):
                allowed = budget - result["bytes_read"]
                data = handle.read(min(size, allowed))
                if allowed < size and len(data) == allowed and handle.tell() < os.fstat(handle.fileno()).st_size:
                    # The budget, not the file's end, stopped this read: the file's checks did not finish, so a
                    # rejection here is not a confirmed failure.
                    result["budget_cut"] = True
                result["bytes_read"] += len(data)
                return data
            header = bytearray()
            def read_header(size):
                data = read(size)
                header.extend(data)
                return data
            try:
                prefix, fields, seen, _ = _read_externalized_payload_metadata_prefix_from_handle(
                    SimpleNamespace(read=read_header), max_read_bytes=_LCM_GREP_EXTERNALIZED_METADATA_READ_BYTES)
            except ValueError as exc:
                # A cut can split a character, so a decode failure is confirmed only when the bytes read hold an
                # invalid sequence; any other parse failure is about bytes already read, so it is confirmed too.
                try:
                    if not isinstance(exc.__cause__, UnicodeDecodeError):
                        raise UnicodeDecodeError("utf-8", b"", 0, 1, "not a decode failure")
                    codecs.getincrementaldecoder("utf-8")("strict").decode(bytes(header), final=False)
                except UnicodeDecodeError:
                    result.pop("budget_cut", None)
                return result
            if not seen:
                return result
            if not in_scope(fields.get("session_id")):
                return {**result, "status": "out_of_scope"}
            prefix = prefix.encode("utf-8")
            offset = max(len(prefix), opened.st_size - _LCM_GREP_EXTERNALIZED_DOCUMENT_TAIL_BYTES)
            handle.seek(offset)
            tail = read(_LCM_GREP_EXTERNALIZED_DOCUMENT_TAIL_BYTES)
            for index, byte in enumerate(tail):
                if byte != 34:
                    continue
                cursor = index - 1
                while cursor >= 0 and tail[cursor] == 92:
                    cursor -= 1
                if (index - cursor - 1) % 2:
                    continue
                try:
                    document = json.loads(prefix + b'"' + tail[index + 1:])
                except (UnicodeDecodeError, json.JSONDecodeError):
                    continue
                if not isinstance(document, dict) or document.get("session_id") != fields["session_id"]:
                    continue
                created = float(document.get("created_at") or 0)
                encoded_size = offset + index - len(prefix)
                handle.seek(len(prefix))
                raw = read(min(encoded_size, content_bytes))
                for trim in range(min(7, len(raw) + 1)):
                    try:
                        content = json.loads(b'"' + raw[:len(raw) - trim] + b'"')
                        return {**result, "status": "ok", **fields, "content": content,
                                "tool_name": document.get("tool_name"),
                                "created_at": created if math.isfinite(created) else 0,
                                "original_content_bytes": document.get("content_bytes"),
                                "original_content_chars": document.get("content_chars"),
                                "content_scanned_bytes": len(raw), "scan_truncated": len(raw) < encoded_size}
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        continue
                return result
    except (OSError, ValueError, TypeError, OverflowError):
        pass
    finally:
        if fd >= 0:
            os.close(fd)
    return result


_PAYLOAD_TERM_CAP = 16  # #2586: words across all operands; a longer query keeps the literal match only
# A token character as the message index's unicode61 tokenizer sees it: letters and digits plus combining marks; the
# underscore separates tokens.
_COMBINING_MARKS = "".join(f"{chr(low)}-{chr(high)}" for low, high in (
    (0x0300, 0x036F), (0x1AB0, 0x1AFF), (0x1DC0, 0x1DFF), (0x20D0, 0x20FF), (0xFE20, 0xFE2F)))
_PAYLOAD_TOKEN = f"(?:[^\\W_]|[{_COMBINING_MARKS}])"
# The non-ASCII characters a case-insensitive regex treats as equal to an ASCII letter (dotted and dotless i, long s,
# Kelvin sign). Content without them lets an ASCII first word be found with str.find on lower(), exactly as the regex
# would find it; other content takes the regex search.
_ASCII_CASE_FOLDS = re.compile("[" + "".join(map(chr, (0x130, 0x131, 0x17F, 0x212A))) + "]")
_ASCII_CASE_FOLD_BYTES = tuple(chr(code).encode() for code in (0x130, 0x131, 0x17F, 0x212A))


def _operand_hit(pattern: "re.Pattern[str]", content: str, lower: str | None, first: str) -> "re.Match[str] | None":
    """#2586: the leftmost match of ``pattern`` (which starts with ``first``), as ``pattern.search`` returns it. With
    ``lower`` (content.lower(), proven equivalent by the caller) and an ASCII ``first``, find candidate starts at C
    speed and check the boundaries and the phrase only there."""
    if lower is None or not first.isascii():
        return pattern.search(content)
    first, position = first.lower(), lower.find(first.lower())
    while position != -1:
        if (hit := pattern.match(content, position)) is not None:
            return hit
        position = lower.find(first, position + 1)
    return None


def _payload_match(content: str, query: str, tokens: list[str], operands: list[str],
                   any_term: bool = False) -> tuple[int, int, int, int] | None:
    """#2586: (tier, start, end, terms) for a saved output, in one pass. Tier 0 is the query as typed; tier 1 is every
    operand of one OR group (a quoted operand as a phrase) in any order, groups split as FTS5 does (AND binds tighter
    than OR); tier 2 is any operand, only when ``any_term`` asks for the retry's candidates. The span is the first
    matched operand. Case-insensitive, on message-index token boundaries. At most 1 + 16 searches, each linear in the
    content times a phrase of at most 16 words."""
    if (match := re.search(re.escape(query), content, flags=re.IGNORECASE)) is not None:
        return 0, match.start(), match.end(), len(operands)
    words = {operand: re.findall(_PAYLOAD_TOKEN + "+", operand) for operand in operands}
    # Emoji and CJK go to message search's raw substring route, so a saved output matches them only as typed too.
    if requires_like_fallback(query) or "NOT" in tokens or not operands or sum(map(len, words.values())) > _PAYLOAD_TERM_CAP or not all(words.values()):
        return None
    groups, hits = [[]], {}
    for token in tokens:
        if token == "OR" and not any_term:  # the retry's OR query is flat: tier 1 needs every operand
            groups.append([])
        elif token in words:
            groups[-1].append(token)
    lower = content.lower()
    lower = lower if len(lower) == len(content) and _ASCII_CASE_FOLDS.search(content) is None else None
    for operand, parts in words.items():
        prefix = not operand.startswith('"') and operand.endswith("*")
        pattern = re.compile(f"(?<!{_PAYLOAD_TOKEN})" + f"(?:(?!{_PAYLOAD_TOKEN})[\\s\\S])+".join(map(re.escape, parts))
                             + ("" if prefix else f"(?!{_PAYLOAD_TOKEN})"), re.IGNORECASE)
        if (hit := _operand_hit(pattern, content, lower, parts[0])) is not None:
            hits[operand] = hit
    full = [group for group in groups if group and all(operand in hits for operand in group)]
    if not full and not (any_term and hits):
        return None
    first = min((hits[o] for o in (sum(full, []) if full else hits)), key=lambda hit: hit.start())
    return (1 if full else 2), first.start(), first.end(), len(hits)


def _lcm_grep_full_text(args: Dict[str, Any], **kwargs) -> str:
    """Search raw messages + summaries with optional cross-session scoping.

    Default scope is the current session, preserving historical behavior and returning
    both raw-message and summary-node hits. Callers may explicitly request
    ``session_scope='all'`` (every session in the local LCM database) or
    ``session_scope='session'`` (a single ``session_id``); broader scopes return
    raw-message hits, never summaries, and exist for bounded archive recovery over rows
    already present in ``lcm.db``; saved tool outputs are searched as ``content_scope`` says (#3661). ``limit`` is clamped to ``_LCM_GREP_HARD_LIMIT_CAP``
    regardless of input.
    """
    engine = _require_engine(kwargs)
    if engine is None:
        return json.dumps({"error": "LCM engine not initialized"})

    query = _coerce_query_arg(args.get("query"))
    if not query:
        return json.dumps({"error": "No query provided"})

    raw_limit_arg = args.get("limit", 10)
    parsed_limit = _parse_int_value(raw_limit_arg, 10)
    if parsed_limit <= 0:
        return json.dumps({"error": "limit must be a positive integer"})
    requested_limit = parsed_limit
    limit_cap = int(kwargs.get("_limit_cap", _LCM_GREP_HARD_LIMIT_CAP))
    limit = min(requested_limit, limit_cap)
    sort = normalize_search_sort(args.get("sort"))
    source_limit = max(limit * 4, limit, 20)

    content_scope = str(args.get("content_scope") or "history").strip().lower()
    if content_scope not in _LCM_GREP_VALID_CONTENT_SCOPES:
        return json.dumps({"error": "content_scope must be one of: history, externalized, both"})
    raw_externalized_refs = args.get("externalized_refs")
    if raw_externalized_refs == []:
        # An empty optional array means "not provided" (#1194).
        raw_externalized_refs = None
    if raw_externalized_refs is not None and content_scope == "history":
        return json.dumps({"error": "externalized_refs requires content_scope=externalized or both"})
    externalized_refs: list[str] | None = None
    if raw_externalized_refs is not None:
        if not isinstance(raw_externalized_refs, list):
            return json.dumps({"error": "externalized_refs must be an array of ref filenames"})
        if len(raw_externalized_refs) > _LCM_GREP_EXTERNALIZED_FILE_CAP:
            return json.dumps({"error": f"externalized_refs is limited to {_LCM_GREP_EXTERNALIZED_FILE_CAP} refs"})
        externalized_refs = []
        for value in raw_externalized_refs:
            ref = str(value or "").strip()
            if (
                not ref
                or Path(ref).name != ref
                or "/" in ref
                or "\\" in ref
                or not ref.endswith(".json")
            ):
                return json.dumps({"error": f"Invalid externalized ref: {ref or '<empty>'}"})
            if ref not in externalized_refs:
                externalized_refs.append(ref)

    requested_session_scope = str(args.get("session_scope", "current")).lower()
    raw_session_id_arg = args.get("session_id")
    explicit_session_id = (
        str(raw_session_id_arg).strip() if raw_session_id_arg is not None else ""
    )
    source = str(args.get("source") or "").strip() or None
    conversation_id = str(args.get("conversation_id") or "").strip() or None
    role, role_error = _parse_grep_role(args.get("role"))
    if role_error:
        return json.dumps({"error": role_error})
    time_from, time_to, time_zone, time_error = _parse_search_time_bounds(args, engine)
    if time_error:
        return json.dumps({"error": time_error})
    summary_filter_active = role is not None or conversation_id is not None
    raw_message_filter_active = summary_filter_active or time_from is not None or time_to is not None
    externalized_filter_active = raw_message_filter_active or source is not None

    if requested_session_scope == "current":
        if explicit_session_id:
            return json.dumps({
                "error": "session_id is only valid with session_scope=session",
            })
        # MessageStore.search and SummaryDAG.search treat session_id="" as a
        # literal scoped filter, so an unbound engine searching scope=current
        # returns zero results rather than leaking cross-session matches.
        # Read current_session_id (the foreground view) so a cron-style side
        # channel that briefly owns engine._session_id does not redirect the
        # default search scope away from the operator's real conversation.
        search_session_id: str | None = engine.current_session_id
        session_scope = "current"
    elif requested_session_scope == "all":
        if explicit_session_id:
            return json.dumps({
                "error": "session_id is not used with session_scope=all",
            })
        search_session_id = None
        session_scope = "all"
    elif requested_session_scope == "session":
        if not explicit_session_id:
            return json.dumps({
                "error": "session_scope=session requires session_id",
            })
        search_session_id = explicit_session_id
        session_scope = "session"
    else:
        # Preserve historical behavior for unknown scopes: route through the
        # current-session path and report. The data-layer empty-string scoping
        # contract keeps an unbound engine from leaking cross-session matches
        # here too.
        search_session_id = engine.current_session_id
        session_scope = "current"
        logger.warning(
            "Ignoring unsupported session_scope=%s for lcm_grep",
            requested_session_scope,
        )

    reader_mode = _reader_any_session(engine)
    # The reader and, outside the current session, Hermes search the saved outputs of every chat in scope (#3661).
    wide_payloads = reader_mode or session_scope != "current"
    reader_default_payloads = reader_mode and args.get("_reader_default_payloads") is True and session_scope != "current"
    if reader_default_payloads:
        content_scope = "both"
    reader_session_ids = {search_session_id}
    reader_sessions = {}

    def payload_in_scope(session_id):
        if not wide_payloads:
            return session_id == engine.current_session_id
        if not session_id or session_id in excluded_session_ids or (session_scope != "all" and session_id not in reader_session_ids):
            return False
        if session_id not in reader_sessions:
            reader_sessions[session_id] = engine._store.has_session_messages(session_id)
        return reader_sessions[session_id]

    def may_hold(session_id):  # payload_in_scope without the look into the store: enough to skip a file
        return session_id not in excluded_session_ids and (session_scope == "all" or session_id in reader_session_ids)

    searches_externalized = content_scope in {"externalized", "both"}
    if searches_externalized and session_scope == "current" and not engine.current_session_id:
        return json.dumps({"error": "Externalized payload search requires an active session"})

    current_session_id = engine.current_session_id
    has_current_session = bool(current_session_id)
    excluded_session_ids = set(args.get("_excluded_session_ids") or ())
    excluded_session_ids.update(sidecar_session_id(sid) for sid in tuple(excluded_session_ids))
    results: list[Dict[str, Any]] = []
    message_search_error: str | None = None
    summary_search_error: str | None = None
    term_notes: dict = {}
    plain_index = False

    if content_scope in {"history", "both"}:
        try:
            # #1931: 'current' also covers the current session's delegated subagents (session_lineage).
            descendant_ids = (
                getattr(engine._store, "session_lineage_descendants", lambda _sid: ())(current_session_id)
                if session_scope == "current" and has_current_session else ()
            )
            scoped_session_ids = [
                scoped_id for scoped_id in (search_session_id, *descendant_ids)
                if scoped_id not in excluded_session_ids
            ]
            has_messages = getattr(engine._store, "has_session_messages", None)
            if has_messages is not None:
                for sid in tuple(scoped_session_ids):
                    if sid and has_messages(companion := sidecar_session_id(sid)):
                        scoped_session_ids.append(companion)
            for scoped_session_id in scoped_session_ids:
                msg_hits = engine._store.search(
                    query,
                    session_id=scoped_session_id,
                    limit=source_limit,
                    sort=sort,
                    source=source,
                    conversation_id=conversation_id,
                    role=role,
                    time_from=time_from,
                    time_to=time_to,
                    exclude_session_ids=excluded_session_ids,
                    allow_operators=bool(args.get("_allow_operators", False)),
                    term_notes=term_notes,
                    **({"stemmed": True} if args.get("_stemmed") else {}),
                    **({"_include_like_excerpt": True} if args.get("mode") == "recall" else {}),
                    **({"agent_operators": True} if args.get("_agent_operators") else {}),
                )
                plain_index = plain_index or getattr(engine._store, "_last_fts_index", "plain") != "stem"
                if args.get("mode") != "recall":
                    msg_hits = collapse_duplicate_hits(msg_hits)
                for hit in msg_hits:
                    if hit.get("session_id") in excluded_session_ids:
                        continue
                    results.append(
                        _shape_message_hit(
                            hit,
                            current_session_id=current_session_id,
                            has_current_session=has_current_session,
                        )
                    )
                    if role is None and is_own_answer(hit):
                        results[-1]["tool_name"] = hit["tool_name"]
                        if args.get("_payload_any_term_stash"):
                            results[-1]["_own_text"] = hit.get("content") or ""
                    if args.get("mode") == "recall":
                        if "_like_excerpt" in hit:
                            results[-1]["_like_excerpt"] = hit["_like_excerpt"]
                        results[-1]["_filled_snippet"] = _lcm_recall_filled_snippet(
                            results[-1]["snippet"], hit.get("content"))
                        results[-1]["_summary_in_front"] = _could_be_head_copy(hit.get("role"), hit.get("content"))
        except Exception as exc:
            # Grep degrades to whatever the other stages produce, but the
            # failure must reach the PAYLOAD, not just the log: lcm_recall's
            # FTS arm consumes only these message rows, so a swallowed crash
            # here previously reported coverage.fts='ok' with zero hits --
            # on an FTS-only install that made a crashed search arm
            # indistinguishable from an empty corpus (#256).
            message_search_error = damaged_store_answer(engine, exc) or str(exc) or type(exc).__name__
            logger.warning("Message search failed: %s", exc)

    # Summary-node search is intentionally current-session only. Cross-session
    # DAG expansion is deferred; returning summary hits without an expansion
    # contract would push this tool toward a memory-system shape rather than
    # a plugin-local archive search. Raw-message hits remain expandable across
    # sessions via lcm_expand(store_id=...).
    if (
        content_scope in {"history", "both"}
        and session_scope == "current" and not args.get("_messages_only")
        and not summary_filter_active
        and search_session_id not in excluded_session_ids
    ):
        try:
            node_hits = engine._dag.search(
                query,
                session_id=search_session_id,
                limit=source_limit,
                sort=sort,
                source=source,
                time_from=time_from,
                time_to=time_to,
                term_notes=term_notes,
                **({"agent_operators": True} if args.get("_agent_operators") else {}),
                **({"allow_operators": True} if args.get("_grep_any_term") else {}),
            )
            for node in node_hits:
                if node.session_id in excluded_session_ids:
                    continue
                results.append(_shape_summary_hit(node))
        except Exception as exc:
            summary_search_error = damaged_store_answer(engine, exc) or str(exc) or type(exc).__name__
            logger.warning("Node search failed: %s", exc)

    history_hits = sum(not is_own_answer(result) for result in results)
    if reader_default_payloads and history_hits >= limit:
        searches_externalized = False
    payload_slots = max(0, limit - history_hits) if reader_default_payloads else limit
    partial_reasons: list[str] = []
    payload_bytes = 0
    payloads_searched = 0
    payload_deadline = time.monotonic() + _LCM_GREP_WIDE_PAYLOAD_SECONDS  # listing the folder counts too
    if searches_externalized and wide_payloads:
        try:
            reader_storage = get_large_output_storage_dir(
                engine._config, hermes_home=engine._hermes_home, create=False).resolve()
            if not reader_storage.exists():
                if externalized_refs is not None:  # a named ref with no payload folder is missing, not a clean miss
                    return json.dumps({"error": f"Externalized ref is not readable or not owned by the requested scope: {externalized_refs[0]}"})
                searches_externalized = False
            contained = not searches_externalized or _payload_storage_contained(engine, reader_storage)
        except (OSError, ValueError, RuntimeError):  # RuntimeError: a symlink loop before Python 3.13
            contained = False
        if not contained:
            searches_externalized = False
            partial_reasons.append("containment")
    externalized_scan: dict[str, Any] | None = None
    externalized_results_omitted = False
    stashed_any_term: list[dict[str, Any]] = []
    if searches_externalized and externalized_filter_active:
        # Externalized sidecars are tool/ingest payloads, not raw messages, and
        # carry no role/timestamp/source/conversation lane comparable to history
        # rows. Suppress sidecar search whenever one of those filters is active
        # rather than leak unscoped payloads. Source remains valid for summary
        # search above, so it intentionally does not affect summary omission.
        externalized_results_omitted = True
    elif searches_externalized and (wide_payloads or current_session_id not in excluded_session_ids):
        try:
            storage_dir = reader_storage if wide_payloads else get_large_output_storage_dir(
                engine._config,
                hermes_home=engine._hermes_home,
                create=False,
            )
        except (OSError, ValueError) as exc:
            return json.dumps({
                "error": f"Externalized payload storage is unavailable: {exc}",
            })
        scan_counts = {
            "candidate_files": 0,
            "discovery_files": 0,
            "discovery_truncated": False,
            "scanned_files": 0,
            "matched_files": 0,
            "rejected_symlink": 0,
            "rejected_invalid_or_unreadable": 0,
            "rejected_session_mismatch": 0,
        }
        own_refs = set()
        if session_scope == "session" and not reader_mode and externalized_refs is None:
            # The chat's messages name its files, so they come first and other chats' files cannot use up the caps.
            try:
                own_refs = engine._store.externalized_refs_of_session(explicit_session_id)
            except sqlite3.Error as exc:  # only the order depends on it
                logger.warning("Could not read the chat's saved-output names: %s", exc)
        if externalized_refs is None or wide_payloads:
            discovered_refs = []
            try:
                if externalized_refs is not None:
                    paths = (storage_dir / ref for ref in externalized_refs)
                elif wide_payloads:
                    # The reader keeps the newest names, not the first ones the file system lists: names only (no
                    # stat or open), streamed into a heap that keeps the newest cap+1 by name (memory and sort bounded
                    # by the cap), then capped below. Path.iterdir is never called here: from 3.13 it lists eagerly.
                    with os.scandir(storage_dir) as entries:
                        paths = [storage_dir / name for name in heapq.nlargest(
                            _LCM_GREP_EXTERNALIZED_DISCOVERY_CAP + 1, (entry.name for entry in entries),
                            key=(lambda name: (name in own_refs, name)) if own_refs else None)]
                else:
                    paths = storage_dir.iterdir()
                for entries_seen, path in enumerate(paths, start=1):
                    if entries_seen > _LCM_GREP_EXTERNALIZED_DISCOVERY_CAP:
                        scan_counts["discovery_truncated"] = True
                        break
                    if not path.name.endswith(".json"):
                        continue
                    discovered_refs.append(path.name)
            except OSError:
                discovered_refs = []
                if wide_payloads and externalized_refs is None:
                    partial_reasons.append("unreadable")  # the payload folder could not be listed: nothing was searched
            # Bound directory consumption before sorting so one busy payload
            # directory cannot make a search materialize every sidecar name.
            discovered_refs.sort(reverse=True)
            candidate_refs = []
            for ref in discovered_refs:
                scan_counts["discovery_files"] += 1
                path = storage_dir / ref
                if wide_payloads and not reader_mode and externalized_refs is None:
                    # No look at 4,096 files before the time limit starts: opening refuses a link.
                    candidate_refs.append(ref)
                    continue
                if path.is_symlink():
                    scan_counts["rejected_symlink"] += 1
                    if wide_payloads and externalized_refs is not None:
                        return json.dumps({"error": f"Externalized ref is a symlink: {ref}"})
                    continue
                if wide_payloads:
                    candidate_refs.append(ref)
                    continue
                metadata = _inspect_externalized_payload_metadata(
                    engine,
                    ref,
                    engine.current_session_id,
                    max_read_bytes=_LCM_GREP_EXTERNALIZED_METADATA_READ_BYTES,
                )
                if metadata.get("readable"):
                    try:
                        payload = read_externalized_payload_search_prefix(
                            ref,
                            config=engine._config,
                            hermes_home=engine._hermes_home,
                            # Re-open with no-follow/inode checks after strict
                            # metadata validation; the candidate scan reads content.
                            max_content_bytes=1,
                        )
                    except (OSError, ValueError) as exc:
                        return json.dumps({
                            "error": f"Externalized payload storage is unavailable: {exc}",
                        })
                    status = payload.get("status")
                    if status == "symlink":
                        scan_counts["rejected_symlink"] += 1
                    elif status != "ok":
                        scan_counts["rejected_invalid_or_unreadable"] += 1
                    elif not payload_in_scope(payload.get("session_id")):
                        scan_counts["rejected_session_mismatch"] += 1
                    else:
                        candidate_refs.append(ref)
                        if len(candidate_refs) >= _LCM_GREP_EXTERNALIZED_FILE_CAP:
                            break
                elif metadata.get("error") == "session_mismatch":
                    scan_counts["rejected_session_mismatch"] += 1
                else:
                    scan_counts["rejected_invalid_or_unreadable"] += 1
        else:
            candidate_refs = externalized_refs
        if wide_payloads:
            def newest(ref):
                try:
                    return (ref in own_refs, 1, ref, ref) if re.match(r"^\d{8}_\d{6}_", ref) else (
                        ref in own_refs, 0, (storage_dir / ref).lstat().st_mtime, ref)
                except OSError:
                    return (ref in own_refs, 0, 0, ref)
            candidate_refs.sort(key=newest, reverse=True)
            if scan_counts["discovery_truncated"]:
                partial_reasons.append("discovery_cap")
        scan_counts["candidate_files"] = len(candidate_refs)

        externalized_matches: list[dict[str, Any]] = []
        # #2586: one parse with message search. The reader's history-only any-term retry gets the payload any-term hits
        # from this scan (content already read, no second payload budget).
        _, match_tokens, match_operands = agent_grep_operands(query)
        stash_any_term = (reader_default_payloads and args.get("_payload_any_term_stash") is True
                          and len(match_operands) >= 2 and not {"OR", "NOT"}.intersection(match_tokens))
        any_term_matches: list[dict[str, Any]] = []
        first_look = [word.lower().encode("ascii") for word in re.findall(
            _PAYLOAD_TOKEN + "+", " ".join(match_operands) or query)] if (
            wide_payloads and not reader_mode and externalized_refs is None and query.isascii()
            and not {"OR", "NOT"}.intersection(match_tokens)
        ) else []
        for ref in candidate_refs:
            content_bytes = _LCM_GREP_EXTERNALIZED_CONTENT_BYTES
            if reader_mode:
                if payloads_searched >= READER_PAYLOAD_FILE_CAP:
                    partial_reasons.append("file_cap")
                    break
                if payload_bytes >= READER_PAYLOAD_BYTE_CAP:
                    partial_reasons.append("byte_cap")
                    break
            elif wide_payloads:
                look = "time" if time.monotonic() >= payload_deadline else "parse" if externalized_refs is not None else (
                    _payload_first_look(storage_dir / ref, first_look, payload_deadline,
                                        None if session_scope == "all" and not excluded_session_ids else may_hold))
                if look == "time":
                    partial_reasons.append("time_cap")
                    break
                if look == "other":
                    scan_counts["rejected_session_mismatch"] += 1
                    continue
                if look != "parse":
                    if look == "cut":
                        partial_reasons.append("prefix")
                    payloads_searched += 1
                    scan_counts["scanned_files"] += 1
                    continue
            if externalized_refs is not None and not wide_payloads:
                path = storage_dir / ref
                if path.is_symlink():
                    scan_counts["rejected_symlink"] += 1
                    return json.dumps({"error": f"Externalized ref is a symlink: {ref}"})
                metadata = _inspect_externalized_payload_metadata(
                    engine,
                    ref,
                    engine.current_session_id,
                    max_read_bytes=_LCM_GREP_EXTERNALIZED_METADATA_READ_BYTES,
                    require_valid_document_tail=True,
                )
                if not metadata.get("readable"):
                    if metadata.get("error") == "session_mismatch":
                        scan_counts["rejected_session_mismatch"] += 1
                        return json.dumps({"error": f"Externalized ref is not owned by the active session: {ref}"})
                    scan_counts["rejected_invalid_or_unreadable"] += 1
                    return json.dumps({"error": f"Externalized ref is not readable: {ref}"})
            try:
                if wide_payloads and not reader_mode:
                    payload = _reader_payload_search(
                        storage_dir / ref, 2 * _LCM_GREP_WIDE_PAYLOAD_BYTES, payload_in_scope,
                        content_bytes=_LCM_GREP_WIDE_PAYLOAD_BYTES)
                    payloads_searched += payload["status"] != "out_of_scope"
                    if payload.get("scan_truncated"):
                        partial_reasons.append("prefix")
                elif reader_mode:
                    payload = _reader_payload_search(storage_dir / ref, READER_PAYLOAD_BYTE_CAP - payload_bytes, payload_in_scope)
                    payload_bytes += payload["bytes_read"]
                    payloads_searched += payload["status"] != "out_of_scope"
                    if payload_bytes >= READER_PAYLOAD_BYTE_CAP and (payload.get("scan_truncated") or payload["status"] != "ok"):
                        partial_reasons.append("byte_cap")
                    elif payload.get("scan_truncated"):
                        partial_reasons.append("prefix")
                else:
                    payload = read_externalized_payload_search_prefix(
                        ref, config=engine._config, hermes_home=engine._hermes_home,
                        max_content_bytes=content_bytes)
            except (OSError, ValueError) as exc:
                return json.dumps({
                    "error": f"Externalized payload storage is unavailable: {exc}",
                })
            status = payload.get("status")
            if status == "symlink":
                scan_counts["rejected_symlink"] += 1
                if externalized_refs is not None:
                    return json.dumps({"error": f"Externalized ref is a symlink: {ref}"})
                continue
            if status != "ok":
                if reader_mode and payload.get("budget_cut") and status != "out_of_scope":
                    break  # the budget ran out before this file's checks finished: byte_cap is recorded, earlier matches stand
                scan_counts["rejected_session_mismatch" if status == "out_of_scope" else "rejected_invalid_or_unreadable"] += 1
                if externalized_refs is not None:
                    return json.dumps({"error": f"Externalized ref is not readable{' or not owned by the requested scope' if wide_payloads else ''}: {ref}"})
                if wide_payloads and status != "out_of_scope":
                    partial_reasons.append("unreadable")  # a payload this reader could not parse was not searched
                continue
            scan_counts["scanned_files"] += 1
            if args.get("_skip_own_answers") and is_own_answer({"tool_name": payload.get("tool_name")}):
                continue  # a saved answer of these tools repeats the question and what it found elsewhere
            if not payload_in_scope(payload.get("session_id")):
                scan_counts["rejected_session_mismatch"] += 1
                if externalized_refs is not None:
                    return json.dumps({"error": f"Externalized ref is not owned by the active session: {ref}"})
                continue
            content = str(payload.get("content") or "")
            match = _payload_match(content, query, match_tokens, match_operands,
                                   stash_any_term or args.get("_grep_any_term") is True)
            if match is None:
                continue
            tier, start, end, terms = match
            byte_position = len(content[:start].encode("utf-8"))
            line = content.count("\n", 0, start) + 1
            snippet_start = max(0, start - 120)
            snippet_end = min(len(content), end + 180)
            item = {
                "type": "externalized",
                "depth": "payload",
                "ref": ref,
                "tool_call_id": payload.get("tool_call_id") or "",
                "snippet": content[snippet_start:snippet_end],
                "line": line,
                "byte_position": byte_position,
                "original_content_bytes": payload.get("original_content_bytes"),
                "original_content_chars": payload.get("original_content_chars"),
                "scan_truncated": bool(payload.get("scan_truncated")),
                "content_scanned_bytes": payload.get("content_scanned_bytes", 0),
                "from_current_session": True,
                "_sort_ts": payload.get("created_at") or 0,
                "_sort_rank": byte_position,
                "_sort_directness": 10.0,
                "_match_tier": tier,
                "_terms": terms,
            }
            if wide_payloads:
                item.update(session_id=payload.get("session_id"), from_current_session=(
                    not reader_mode and payload.get("session_id") == current_session_id))
                if is_own_answer({"tool_name": payload.get("tool_name")}):
                    item["tool_name"] = payload["tool_name"]
                    if args.get("_payload_any_term_stash") and tier != 2:
                        item["_found"] = _found_every_word(content, match_operands)
            if stash_any_term and tier == 2:
                any_term_matches.append(item)  # only the any-term retry shows it, after history
                continue
            externalized_matches.append(item)
            scan_counts["matched_files"] += 1

        # Search every file in the bounded candidate set before truncating.
        # Discovery order is not a ranking signal: relevance and hybrid use the
        # payload's native byte position, while recency uses its timestamp.
        externalized_matches.sort(key=lambda result: _combined_result_sort_key(result, sort))
        response_chars = 0
        for item in (externalized_matches[:payload_slots] if reader_default_payloads else externalized_matches):
            item_chars = len(json.dumps(item, ensure_ascii=False))
            if response_chars + item_chars > _LCM_GREP_RESPONSE_CHAR_CAP:
                if wide_payloads:
                    partial_reasons.append("response_cap")
                break
            response_chars += item_chars
            results.append(item)
        if any_term_matches:
            stash_sort = normalize_search_sort(args.get("_payload_any_term_sort", sort))
            any_term_matches.sort(
                key=lambda result: (is_own_answer(result), -result["_terms"], _combined_result_sort_key(result, stash_sort))
            )
        for item in any_term_matches[:payload_slots]:
            for key in ("_sort_ts", "_sort_rank", "_sort_directness", "_match_tier", "_terms"):
                item.pop(key, None)
            if (response_chars := response_chars + len(json.dumps(item, ensure_ascii=False))) > _LCM_GREP_RESPONSE_CHAR_CAP:
                stashed_any_term.append({"_response_cap": True})  # marker: the retry reports response_cap
                break
            stashed_any_term.append(item)
        externalized_scan = {
            **scan_counts,
            "file_limit": READER_PAYLOAD_FILE_CAP if reader_mode else (
                _LCM_GREP_EXTERNALIZED_DISCOVERY_CAP if wide_payloads else _LCM_GREP_EXTERNALIZED_FILE_CAP),
            "discovery_limit": _LCM_GREP_EXTERNALIZED_DISCOVERY_CAP,
            "content_bytes_per_file": _LCM_GREP_EXTERNALIZED_CONTENT_BYTES,
            "response_char_limit": _LCM_GREP_RESPONSE_CHAR_CAP,
            "active_session_only": not wide_payloads,
        }
        if wide_payloads and not reader_mode:
            externalized_scan.update(content_bytes_per_file=_LCM_GREP_WIDE_PAYLOAD_BYTES,
                                     time_limit_s=_LCM_GREP_WIDE_PAYLOAD_SECONDS)

    if sort == "hybrid":
        max_message_directness = max(
            (float(result.get("_sort_directness") or 0.0) for result in results
             if result.get("type") == "message" and not is_own_answer(result)),
            default=0.0,
        )
        for result in results:
            if result.get("type") == "summary":
                result["_hybrid_summary_override"] = 1 if float(result.get("_sort_directness") or 0.0) >= (max_message_directness + 8.0) else 0

    results.sort(key=lambda result: _combined_result_sort_key(result, sort))
    own_texts = [(result, result.pop("_own_text")) for result in results[:limit] if "_own_text" in result]
    for result, text in own_texts:  # only the first one that found every word can keep a place
        if _found_every_word(text, agent_grep_operands(query)[2]):
            result["_found"] = True
            break
    for result in results:
        result.pop("_own_text", None)
        result.pop("_sort_ts", None)
        result.pop("_sort_rank", None)
        result.pop("_sort_directness", None)
        result.pop("_hybrid_summary_override", None)
        result.pop("_match_tier", None)
        result.pop("_terms", None)
    _annotate_subagent_lineage(engine, results)

    response: Dict[str, Any] = {
        "query": query,
        "sort": sort,
        "session_scope": session_scope,
        "content_scope": content_scope,
        "source": source,
        "conversation_id": conversation_id,
        "limit": limit,
        "total_results": len(results),
        "results": results[:limit],
    }
    if args.get("_stemmed") and content_scope in {"history", "both"}:
        response["fts_index"] = getattr(engine._store, "_last_fts_index", "plain")
    if args.get("_messages_only") and plain_index:
        response["_plain_index"] = True  # the search for other forms fell back; its answer never leaves lcm_grep
    if role is not None:
        response["role"] = role
    if time_from is not None:
        response["time_from"] = time_from
    if time_to is not None:
        response["time_to"] = time_to
    if time_zone is not None:
        response["time_zone"] = time_zone
    if summary_filter_active:
        response["summary_results_omitted"] = True
    if externalized_results_omitted:
        response["externalized_results_omitted"] = True
    if session_scope == "session":
        response["session_id"] = explicit_session_id
    if requested_limit > limit_cap:
        response["limit_clamped_from"] = requested_limit
    if requested_session_scope not in _LCM_GREP_VALID_SCOPES:
        response["ignored_session_scope"] = requested_session_scope
        response["scope_note"] = (
            "Unsupported session_scope; stayed on current. "
            "Valid values: current, all, session."
        )
    if externalized_refs is not None:
        response["externalized_refs"] = externalized_refs
    if externalized_scan is not None:
        response["externalized_scan"] = externalized_scan
    if reader_default_payloads and history_hits >= limit and externalized_scan is None:
        response["externalized_skipped"] = "history_filled_limit"
    if partial_reasons:
        response["partial"] = {"payloads_searched": payloads_searched,
                               "payloads_total": (">4096" if scan_counts["discovery_truncated"] else len(candidate_refs)) if externalized_scan else 0,
                               "reasons": list(dict.fromkeys(partial_reasons)),
                               "prefix_bytes": _LCM_GREP_EXTERNALIZED_CONTENT_BYTES if reader_mode else _LCM_GREP_WIDE_PAYLOAD_BYTES}
    if message_search_error is not None:
        response["message_search_error"] = message_search_error
    if summary_search_error is not None:
        response["summary_search_error"] = summary_search_error
    if skipped := term_notes.get("skipped"):
        response["search_terms_skipped"] = skipped
        response["search_terms_note"] = (
            f"This question has more than {LIKE_TERM_LIMIT} different words. The {skipped} shortest were not searched."
        )
    if stashed_any_term:
        response["_payload_any_term"] = stashed_any_term  # private: the dispatch pops it (#2586)
    if args.get("_payload_any_term_stash"):
        # Private, too: the matches behind the page; None when a search may have been cut before its last message. Every
        # search returns its own answers last, and a hit can stand for several rows.
        rows = sum(1 + len(result.get("duplicate_store_ids") or ()) for result in results if not is_own_answer(result))
        response["_behind"] = results[limit:] if rows < source_limit else None
    return json.dumps(response)


# A hard-timed semantic operation cannot kill the worker thread it abandons
# (Python has no thread cancellation), so bound how many can be live at once.
# A worker releases its slot when it eventually finishes; once every slot is
# held by a stuck worker, further requests degrade to full-text immediately
# instead of spawning unbounded threads under repeated timeouts.
_LCM_SEMANTIC_MAX_WORKERS = 4
_lcm_semantic_worker_slots = threading.BoundedSemaphore(_LCM_SEMANTIC_MAX_WORKERS)
# FTS fallback has its own bounded lane so abandoned semantic calls cannot
# consume the capacity required to degrade safely.
_LCM_FULL_TEXT_MAX_WORKERS = 4
_lcm_full_text_worker_slots = threading.BoundedSemaphore(_LCM_FULL_TEXT_MAX_WORKERS)


class _WorkerCapacityError(RuntimeError):
    """Raised when no bounded worker slot is available."""


_deadline_worker_owner: ContextVar[Any] = ContextVar("lcm_deadline_worker_owner", default=None)
_deadline_worker_cancel: ContextVar[Any] = ContextVar("lcm_deadline_worker_cancel", default=None)


@contextmanager
def _deadline_worker_context(*, engine: Any = None, on_unload=None):
    owner_tok = _deadline_worker_owner.set(engine)
    cancel_tok = _deadline_worker_cancel.set(on_unload)
    try:
        yield
    finally:
        _deadline_worker_cancel.reset(cancel_tok)
        _deadline_worker_owner.reset(owner_tok)


def _run_within_deadline(
    fn,
    *,
    remaining_s: float,
    name: str,
    worker_slots: threading.BoundedSemaphore | None = None,
):
    """Run ``fn`` in a bounded daemon worker, raising if the deadline lapses.

    ``remaining_s`` is the time left in the operation's single absolute
    deadline. On timeout the worker is abandoned but keeps its slot until it
    finishes, so stuck workers cannot accumulate without bound.
    """
    from .engine_registry import EngineUnloadGroup

    remaining_s = float(remaining_s)
    if remaining_s <= 0:
        raise TimeoutError("semantic latency budget exhausted")
    owner_engine = _deadline_worker_owner.get()
    owner = EngineUnloadGroup.current(owner_engine)
    on_unload = _deadline_worker_cancel.get()
    slots = _lcm_semantic_worker_slots if worker_slots is None else worker_slots
    if not slots.acquire(blocking=False):
        raise _WorkerCapacityError(f"{name} worker capacity is exhausted")
    lease_acquire = getattr(owner_engine, "_acquire_storage_lease_ref", None)
    lease_release = getattr(owner_engine, "_release_storage_lease_ref", None)
    held_engine_lease = False
    if callable(lease_acquire) and callable(lease_release):
        try:
            held_engine_lease = bool(lease_acquire(timeout=remaining_s))
        except Exception:
            slots.release()
            raise
        if not held_engine_lease and not getattr(owner_engine, "_stable_use_closed", False):
            slots.release()
            raise TimeoutError(f"{name} timed out waiting for storage lease")
    outcome: list[tuple[bool, Any]] = []
    worker_holder: list[threading.Thread] = []

    def invoke() -> None:
        tc = getattr(owner_engine, "_thread_context", None) if held_engine_lease else None
        prev_depth = getattr(tc, "storage_lease_depth", 0) if tc is not None else 0
        if tc is not None:
            tc.storage_lease_depth = prev_depth + 1
        try:
            outcome.append((True, fn()))
        except BaseException as exc:  # noqa: BLE001 - forwarded to caller
            outcome.append((False, exc))
        finally:
            if tc is not None:
                tc.storage_lease_depth = prev_depth
            if held_engine_lease:
                try:
                    lease_release()
                except Exception:
                    pass
            if owner is not None and worker_holder:
                owner.finish_worker(worker_holder[0])
            slots.release()

    worker = threading.Thread(target=profile_bound(invoke), name=name, daemon=True)
    worker_holder.append(worker)
    started_worker = False
    try:
        if owner is not None:
            started = (
                owner.start_worker(worker)
                if on_unload is None
                else owner.start_worker(worker, cancel=on_unload)
            )
            if not started:
                raise _WorkerCapacityError(f"{name} skipped because LCM is unloading")
        else:
            worker.start()
        started_worker = True
    finally:
        if not started_worker:
            if held_engine_lease:
                try:
                    lease_release()
                except Exception:
                    pass
            slots.release()
    worker.join(remaining_s)
    if worker.is_alive():
        raise TimeoutError(f"{name} exceeded the semantic latency budget")
    succeeded, value = outcome[0]
    if not succeeded:
        raise value
    return value


def _lcm_grep_full_text_with_deadline(
    args: Dict[str, Any],
    *,
    engine: "LCMEngine",
    deadline: float,
    limit_cap: int = _LCM_GREP_HARD_LIMIT_CAP,
) -> dict[str, Any]:
    """Run FTS on independent read connections under the request deadline."""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return _lcm_grep_deadline_error(
            str(args.get("mode") or "semantic").lower(), "full_text"
        )

    cancel_event = threading.Event()
    conns_lock = threading.Lock()
    active_conns: list[sqlite3.Connection] = []

    def cancel_full_text() -> None:
        cancel_event.set()
        with conns_lock:
            for conn in active_conns:
                try:
                    conn.interrupt()
                except sqlite3.ProgrammingError:
                    pass

    def invoke() -> dict[str, Any]:
        message_conn: sqlite3.Connection | None = None
        dag_conn: sqlite3.Connection | None = None
        stop = threading.Event()
        close_lock = threading.Lock()
        watchdog: threading.Thread | None = None

        def require_remaining(stage: str) -> float:
            if cancel_event.is_set():
                raise TimeoutError(f"lcm full-text cancelled during unload before {stage}")
            stage_remaining = deadline - time.monotonic()
            if stage_remaining <= 0:
                raise TimeoutError(f"lcm full-text deadline exhausted before {stage}")
            return stage_remaining

        def interrupt_when_expired() -> None:
            if stop.wait(max(0.0, deadline - time.monotonic())):
                return
            while not stop.is_set():
                with close_lock:
                    if stop.is_set():
                        return
                    for conn in (message_conn, dag_conn):
                        if conn is not None:
                            try:
                                conn.interrupt()
                            except sqlite3.ProgrammingError:
                                pass
                # Sticky cancellation also covers statements begun after an interrupt.
                stop.wait(0.01)

        try:
            from .retrieval_core import _store_resolved_db_path

            require_remaining("database path resolution")
            db_path = _store_resolved_db_path(engine._store).resolve()
            require_remaining("database path resolution")
            uri = f"{db_path.as_uri()}?mode=ro"
            require_remaining("database URI construction")
            message_conn = sqlite3.connect(
                uri,
                uri=True,
                timeout=max(0.001, require_remaining("message connection")),
            )
            with conns_lock:
                active_conns.append(message_conn)
            require_remaining("message connection")
            require_remaining("DAG connection")
            dag_conn = sqlite3.connect(
                uri,
                uri=True,
                timeout=max(0.001, require_remaining("DAG connection")),
            )
            with conns_lock:
                active_conns.append(dag_conn)
            require_remaining("DAG connection")
            for conn in (message_conn, dag_conn):
                require_remaining("connection setup")
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA query_only=ON")
                require_remaining("connection setup")
            watchdog = threading.Thread(
                target=interrupt_when_expired, name="full-text-deadline", daemon=True,
            )
            watchdog.start()
            read_engine = copy.copy(engine)
            read_io = RetrievalContext(engine._store, engine._dag).bind(
                message_conn, dag_conn,
            )
            read_engine._store = read_io.store
            read_engine._dag = read_io.dag
            require_remaining("full-text search")
            payload = json.loads(
                _lcm_grep_full_text(
                    args,
                    engine=read_engine,
                    _limit_cap=limit_cap,
                )
            )
            if time.monotonic() >= deadline:
                return _lcm_grep_deadline_error(
                    str(args.get("mode") or "semantic").lower(), "full_text"
                )
            return payload
        finally:
            stop.set()
            with conns_lock:
                active_conns.clear()
            with close_lock:
                if message_conn is not None:
                    message_conn.close()
                if dag_conn is not None:
                    dag_conn.close()
            if watchdog is not None:
                watchdog.join()

    try:
        with _deadline_worker_context(engine=engine, on_unload=cancel_full_text):
            return _run_within_deadline(
                invoke,
                remaining_s=remaining,
                name="lcm-full-text",
                worker_slots=_lcm_full_text_worker_slots,
            )
    except (_WorkerCapacityError, TimeoutError) as exc:
        payload = _lcm_grep_deadline_error(
            str(args.get("mode") or "semantic").lower(), "full_text"
        )
        if args.get("mode") == "recall" and isinstance(exc, _WorkerCapacityError):
            payload["_workers_busy"] = True  # Private to recall.
        return payload
    except Exception as exc:
        return {
            "error": f"full-text fallback failed: {damaged_store_answer(engine, exc) or exc}",
            "mode": str(args.get("mode") or "semantic").lower(),
        }


_EMBEDDING_PREFIX_STALE_REASON = "embedding prefix settings changed; run /lcm embed warmup, then backfill"

_EMBEDDING_IDENTITY_STALE_REASON = (
    "embedding_identity_stale: stored vectors use an older embedding privacy "
    "revision; run /lcm embed warmup, then /lcm embed backfill --apply"
)


def _lcm_embedding_profile_revision(
    conn: sqlite3.Connection, *, provider: str, model: str, task: str, revision_suffix: str | None = ""
) -> str | None:
    try:
        rows = conn.execute(
            "SELECT revision FROM lcm_embedding_profile "
            "WHERE active=1 AND archived_at IS NULL AND replace(task, '+prefix', '')=? "
            "AND provider=? AND model_name=? "
            "ORDER BY registered_at DESC, identity_hash DESC",
            (task, provider, model),
        ).fetchall()
    except sqlite3.OperationalError as exc:
        if "no such table: lcm_embedding_profile" not in str(exc):
            raise
        return None
    return next((base for row in rows for base, suffix in [split_prefix_revision(str(row[0] or ""))]
                 if revision_suffix is None or suffix == revision_suffix), None)


def _lcm_active_embedding_revision(
    engine: "LCMEngine", provider: Any, *, task: str
) -> str:
    from .retrieval_core import _store_resolved_db_path

    db_path = _store_resolved_db_path(engine._store)
    conn = sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True)
    try:
        revision = _lcm_embedding_profile_revision(
            conn,
            task=str(task),
            provider=str(getattr(provider, "provider_id", "") or "").strip().lower(),
            model=str(getattr(provider, "model_id", "") or "").strip(),
            revision_suffix=getattr(provider, "identity_revision_suffix", ""),
        )
        if revision is None and _lcm_embedding_profile_revision(conn, task=str(task),
                provider=provider.provider_id, model=provider.model_id, revision_suffix=None) is not None:
            raise EmbeddingIdentityStaleError(_EMBEDDING_PREFIX_STALE_REASON)
    finally:
        conn.close()
    if revision is None:
        raise EmbeddingIdentityStaleError(
            f"no active {task} vector identity matches the configured cloud provider; "
            "run `/lcm embed warmup` before semantic retrieval"
        )
    return revision


def _lcm_grep_embed_query(
    provider: Any,
    query: str,
    *,
    engine: "LCMEngine | None" = None,
    task: str = "summary",
    remaining_s: float,
    reuse_vector: list[float] | None = None,
) -> list[float]:
    """Embed one query within the operation's remaining absolute budget."""
    outbound_query = str(query)
    privacy_revision: str | None = None
    if embedding_provider_requires_privacy(
        str(getattr(provider, "provider_id", "") or "")
    ):
        if engine is None:
            raise EmbeddingPrivacyPolicyError(
                "cloud semantic query requires an engine-bound privacy identity"
            )
        outbound_query, current_revision, _changed = protect_embedding_text(
            outbound_query,
            engine._config,
        )
        privacy_revision = _lcm_active_embedding_revision(
            engine, provider, task=task
        )
        if current_revision != privacy_revision:
            raise EmbeddingIdentityStaleError(
                "cloud embedding privacy policy differs from registered vector "
                "identity; run `/lcm embed warmup` before semantic retrieval"
            )

    if reuse_vector is not None:
        return reuse_vector  # Identity must match even when sharing a query embed.

    def invoke() -> list[float]:
        if privacy_revision is not None:
            validate_embedding_privacy_dispatch(
                [outbound_query],
                engine._config,
                expected_revision=privacy_revision,
            )
        interactive = getattr(provider, "embed_query_interactive", None)
        if callable(interactive):
            return interactive(outbound_query, timeout=max(0.001, remaining_s))
        return provider.embed_query(outbound_query)

    with _deadline_worker_context(engine=engine):
        vector = _run_within_deadline(
            invoke, remaining_s=remaining_s, name="lcm-query-embed",
        )
    return [float(value) for value in vector]


def _lcm_embedding_query_metric(provider: Any) -> dict[str, Any]:
    """Return non-secret provider accounting for one completed query embed."""
    raw_tokens = getattr(provider, "last_usage_tokens", None)
    try:
        usage_tokens = max(0, int(raw_tokens)) if raw_tokens is not None else None
    except (TypeError, ValueError, OverflowError):
        usage_tokens = None
    return {
        "provider": str(getattr(provider, "provider_id", "") or "unknown"),
        "model": str(getattr(provider, "model_id", "") or "unknown"),
        "usage_tokens": usage_tokens,
    }


def _lcm_grep_resolve_provider(
    engine: "LCMEngine", *, deadline: float | None = None
) -> Any:
    from .embedding_maintenance import local_model_state, start_local_model_prepare

    config = engine._config
    state = local_model_state(config)
    if (embedding_provider_id(normalize_embedding_provider(config.embedding_provider)) == "fastembed"
            and not probe_provider_availability(config).get("available")):
        raise RuntimeError("local semantic recall unavailable; using full-text recall")
    if state is None and embedding_provider_id(normalize_embedding_provider(config.embedding_provider)) == "fastembed":
        is_unloaded = getattr(engine, "_is_unloaded_or_closing", None)
        if callable(is_unloaded) and is_unloaded():
            raise RuntimeError("local semantic recall unavailable after unload; using full-text recall")
        from .retrieval_core import _store_resolved_db_path

        start_local_model_prepare(_store_resolved_db_path(engine._store), config)
        raise RuntimeError("local semantic recall preparing; using full-text recall")
    if state is not None and state[0] in {"preparing", "unavailable"}:
        raise RuntimeError(f"local semantic recall {state[0]}; using full-text recall")
    cache_key = (
        str(getattr(config, "embedding_provider", "") or "").strip().lower(),
        effective_embedding_model(getattr(config, "embedding_provider", ""), getattr(config, "embedding_model", "")),
    )
    cached = getattr(engine, "_lcm_embedding_provider_cache", None)
    if cached is not None and cached[0] == cache_key:
        return cached[1]
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("provider resolution deadline exhausted")
    provider = resolve_provider(config)
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("provider resolution deadline exhausted")
    engine._lcm_embedding_provider_cache = (cache_key, provider)
    return provider


def _meaning_search_not_possible(exc: Exception, config: Any, provider_name: str = "") -> bool:
    """Whether a search by meaning is not set up, or its key or address was refused, so that asking again cannot help.

    Any other refusal is about one question (400 for a text that is too long) or passes by itself.
    """
    if isinstance(exc, (TimeoutError, _WorkerCapacityError)):
        return False
    status = getattr(exc, "status_code", None) or getattr(exc, "last_status", None) or 0
    if (isinstance(exc, (ProviderUnavailable, ProviderNotWarmedUp)) or getattr(exc, "kind", None) == "auth"
            or str(exc).startswith("local semantic recall ")
            or status in {401, 403, 404}):
        return True
    config = copy.copy(config)
    config.embedding_provider = provider_name or config.embedding_provider
    if embedding_provider_id(normalize_embedding_provider(config.embedding_provider)) == "fastembed":
        return False  # Its own errors above say so; the recall already asked for its availability.
    return not probe_provider_availability(config).get("available")


def _resolve_recall_provider(
    engine: "LCMEngine",
    *,
    deadline: float | None = None,
    provider_override: str | None = None,
) -> Any:
    """Resolve the embedding provider for a recall query.

    ``provider_override`` (SPEC F proactive injection) lets the injection path
    embed its query with a different provider than interactive search — e.g. a
    local fastembed provider for the offline path even when search uses voyage.
    It caches under its own engine slot so it never evicts the main
    interactive-search provider cache (no per-turn thrash between the two).
    Empty override falls straight through to the shared resolver, so normal
    tool calls are byte-identical.
    """
    override = str(provider_override or "").strip()
    if not override:
        return _lcm_grep_resolve_provider(engine, deadline=deadline)
    config = engine._config
    cache_key = (
        override.lower(),
        effective_embedding_model(override, getattr(config, "embedding_model", "")),
    )
    cached = getattr(engine, "_lcm_proactive_provider_cache", None)
    if cached is not None and cached[0] == cache_key:
        return cached[1]
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("provider resolution deadline exhausted")
    override_config = copy.copy(config)
    override_config.embedding_provider = override
    provider = resolve_provider(override_config)
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("provider resolution deadline exhausted")
    engine._lcm_proactive_provider_cache = (cache_key, provider)
    return provider


def _resolve_recall_chunk_provider(
    engine: "LCMEngine", summary_provider: Any, *, deadline: float | None = None
) -> Any:
    """Resolve the provider/model identity registered for the chunk corpus."""
    chunk_model = default_chunk_model(
        summary_provider.provider_id, summary_provider.model_id
    )
    if chunk_model == summary_provider.model_id:
        return summary_provider
    cache_key = (str(summary_provider.provider_id).lower(), chunk_model)
    cached = getattr(engine, "_lcm_chunk_provider_cache", None)
    if cached is not None and cached[0] == cache_key:
        return cached[1]
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("chunk provider resolution deadline exhausted")
    chunk_config = copy.copy(engine._config)
    chunk_config.embedding_provider = summary_provider.provider_id
    chunk_config.embedding_model = chunk_model
    provider = resolve_provider(chunk_config)
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("chunk provider resolution deadline exhausted")
    engine._lcm_chunk_provider_cache = (cache_key, provider)
    return provider


def _lcm_grep_semantic(
    args: Dict[str, Any],
    *,
    engine: "LCMEngine",
    deadline: float,
    candidate_limit: int | None = None,
    allow_fallback: bool = True,
) -> dict[str, Any]:
    mode = str(args.get("mode") or "semantic").lower()
    excluded_session_ids = set(args.get("_excluded_session_ids") or ())
    if time.monotonic() >= deadline:
        return _lcm_grep_deadline_error(mode, "semantic_entry")
    query = _coerce_query_arg(args.get("query"))
    if not query:
        return {"error": "No query provided"}

    raw_limit_arg = args.get("limit", 10)
    parsed_limit = _parse_int_value(raw_limit_arg, 10)
    if parsed_limit <= 0:
        return {"error": "limit must be a positive integer"}
    requested_limit = parsed_limit
    limit = min(requested_limit, _LCM_GREP_HARD_LIMIT_CAP)
    knn_limit = candidate_limit if candidate_limit is not None else limit

    requested_session_scope = str(args.get("session_scope", "current")).lower()
    raw_session_id_arg = args.get("session_id")
    explicit_session_id = (
        str(raw_session_id_arg).strip() if raw_session_id_arg is not None else ""
    )
    if requested_session_scope == "current":
        if explicit_session_id:
            return {"error": "session_id is only valid with session_scope=session"}
        session_scope = "current"
        search_session_id: str | None = engine.current_session_id
    elif requested_session_scope == "all":
        if explicit_session_id:
            return {"error": "session_id is not used with session_scope=all"}
        session_scope = "all"
        search_session_id = None
    elif requested_session_scope == "session":
        if not explicit_session_id:
            return {"error": "session_scope=session requires session_id"}
        session_scope = "session"
        search_session_id = explicit_session_id
    else:
        session_scope = "current"
        search_session_id = engine.current_session_id
        logger.warning(
            "Ignoring unsupported session_scope=%s for semantic lcm_grep",
            requested_session_scope,
        )

    source = str(args.get("source") or "").strip() or None
    conversation_id = str(args.get("conversation_id") or "").strip() or None
    role, role_error = _parse_grep_role(args.get("role"))
    if role_error:
        return {"error": role_error}
    time_from, time_to, _, time_error = _parse_search_time_bounds(args, engine)
    if time_error:
        return {"error": time_error}

    def degraded(reason: str, *, cut: bool = False) -> dict[str, Any]:
        if not allow_fallback:
            return {
                "_meaning_cut": cut,  # Private: lcm_grep turns it into ``incomplete``.
                "mode": mode,
                "degraded_to_fts": True,
                "degraded_reason": reason,
                "coverage": "none",
                "results": [],
            }
        fts_args = dict(args)
        fts_args.pop("mode", None)
        payload = _lcm_grep_full_text_with_deadline(
            fts_args,
            engine=engine,
            deadline=deadline,
        )
        if "error" not in payload:
            payload["mode"] = mode
            payload["degraded_to_fts"] = True
            payload["degraded_reason"] = reason
            payload["coverage"] = "none"
            payload["_meaning_cut"] = cut
        return payload

    if not bool(getattr(engine._config, "embeddings_enabled", False)):
        return degraded("semantic retrieval is disabled")

    # role is a raw-message dimension; a summary vector has no single role, so
    # it cannot be enforced over embedded summaries. Rather than silently
    # ignoring it, degrade to full_text — which does enforce role — so a
    # role=user query never returns assistant/tool summaries.
    if role is not None:
        return degraded("role filtering is only supported by full_text retrieval")

    # The advertised lcm_grep contract (schemas.LCM_GREP) returns RAW message
    # hits only for broader scopes and for time/conversation filters; full_text
    # honors this by omitting summary hits in exactly these cases. Embedded
    # summaries have no single lane and are cross-session/unexpandable, so the
    # semantic arm degrades to the raw full_text path rather than emit summary
    # hits that violate the contract (and, for conversation_id, leak
    # wrong-lane summaries from a session that carries multiple conversations).
    if session_scope != "current":
        return degraded("broader scopes return raw-message hits only")
    if time_from is not None or time_to is not None:
        return degraded("time-scoped queries use the full-text fallback")
    if conversation_id is not None:
        return degraded("conversation-scoped queries return raw-message hits only")

    # content_scope is a payload-search dimension owned by the full-text arm.
    # Externalized payloads are never embedded (embedded_kind='summary'), so a
    # semantic request scoped to them has no vector corpus to search. Degrade
    # to full_text — which implements bounded externalized payload scanning —
    # rather than silently returning history-only semantic hits that ignore
    # the requested scope. In hybrid mode this surfaces as the full-text-arm
    # result (which honors content_scope) plus the explicit degraded marker.
    content_scope = str(args.get("content_scope") or "history").strip().lower()
    if content_scope != "history":
        return degraded(
            "content_scope beyond history is served by full_text retrieval"
        )

    # Scope the (current-session) summaries to the active session id. With the
    # raw-only degradations above, conversation_id is always None here, so this
    # resolves to the current session set.
    knn_conversation_ids = _resolve_semantic_conversation_scope(
        engine, search_session_id=search_session_id, conversation_id=conversation_id
    )
    if excluded_session_ids:
        knn_conversation_ids = [
            session_id
            for session_id in knn_conversation_ids or []
            if session_id not in excluded_session_ids
        ]
    if time.monotonic() >= deadline:
        return _lcm_grep_deadline_error(mode, "scope_resolution")
    if knn_conversation_ids == []:
        response: dict[str, Any] = {
            "query": query,
            "mode": "semantic",
            "sort": normalize_search_sort(args.get("sort")),
            "session_scope": session_scope,
            "source": source,
            "conversation_id": conversation_id,
            "limit": limit,
            "total_results": 0,
            "results": [],
            "coverage": "full",
            "degraded_to_fts": False,
        }
        if requested_limit > _LCM_GREP_HARD_LIMIT_CAP:
            response["limit_clamped_from"] = requested_limit
        if requested_session_scope not in _LCM_GREP_VALID_SCOPES:
            response["ignored_session_scope"] = requested_session_scope
            response["scope_note"] = (
                "Unsupported session_scope; stayed on current. "
                "Valid values: current, all, session."
            )
        return response

    try:
        with _deadline_worker_context(engine=engine):
            provider = _run_within_deadline(
                lambda: _lcm_grep_resolve_provider(engine, deadline=deadline),
                remaining_s=deadline - time.monotonic(),
                name="lcm-provider-resolution",
            )
    except _WorkerCapacityError as exc:
        return degraded(f"semantic capacity exhausted: {exc}", cut=True)
    except TimeoutError:
        return _lcm_grep_deadline_error(mode, "provider_resolution")
    except Exception as exc:
        if str(exc).startswith("local semantic recall "):
            return degraded(str(exc))  # The local model is not ready: nothing started.
        return degraded(f"embedding provider unavailable: {exc}",
                        cut=not _meaning_search_not_possible(exc, engine._config))
    if provider is None:
        return degraded("embedding provider is not configured")

    try:
        query_vector = _lcm_grep_embed_query(
            provider,
            query,
            engine=engine,
            task="summary",
            remaining_s=deadline - time.monotonic(),
        )
    except EmbeddingIdentityStaleError as exc:
        return degraded(_EMBEDDING_PREFIX_STALE_REASON if str(exc) == _EMBEDDING_PREFIX_STALE_REASON else _EMBEDDING_IDENTITY_STALE_REASON)
    except VoyageError as exc:
        if exc.kind == "auth":
            return {
                "error": f"Embedding provider authentication failed; {exc}",
                "mode": mode,
            }
        return degraded(f"query embedding failed: {exc}", cut=not _meaning_search_not_possible(exc, engine._config))
    except _WorkerCapacityError as exc:
        return degraded(f"semantic capacity exhausted: {exc}", cut=True)
    except Exception as exc:
        return degraded(f"query embedding failed: {exc}", cut=not _meaning_search_not_possible(exc, engine._config))

    def _run_knn() -> Any:
        # VectorStore is resolved through this module's namespace so tests that
        # monkeypatch ``tools.VectorStore`` continue to govern the KNN backend;
        # the read-only reader binds its own class on the engine (#1192).
        return run_knn(
            engine,
            query_vector=query_vector,
            provider=provider,
            knn_limit=knn_limit,
            deadline=deadline,
            since=time_from,
            until=time_to,
            conversation_ids=knn_conversation_ids,
            source=source,
            vector_store_cls=_engine_vector_store_cls(engine),
        )

    # Like lcm_recall: while the local index is built, the scan covers every vector there is, not every summary.
    behind = (_recall_catchup_reason(engine, provider, "summary")
              if embedding_provider_id(provider.provider_id) == "fastembed" else None)
    try:
        with _deadline_worker_context(engine=engine):
            knn_results = _run_within_deadline(
                _run_knn,
                remaining_s=deadline - time.monotonic(),
                name="lcm-knn",
            )
        coverage = knn_results.coverage
        ranked_rows = list(knn_results)
        # The bounded window counts its corpus; a scan stopped by the deadline does not.
        scan_cut = coverage == "bounded" and (knn_results.total is None or not ranked_rows)
    except _WorkerCapacityError as exc:
        return degraded(f"semantic capacity exhausted: {exc}", cut=True)
    except TimeoutError as exc:
        return degraded(f"semantic vector search exceeded the latency budget: {exc}", cut=True)
    except Exception as exc:
        return degraded(f"semantic vector search failed: {exc}", cut=True)

    if knn_conversation_ids and all(knn_conversation_ids):
        scope = "this session" if len(knn_conversation_ids) == 1 else "these sessions"
        empty_reason = getattr(knn_results, "reason", None)
        if empty_reason == "no_summaries_in_scope":
            verb = "has" if len(knn_conversation_ids) == 1 else "have"
            payload = degraded(
                f"{scope} {verb} no summaries yet, so search by meaning has nothing "
                "to look at here; these are full-text matches"
            )
            if "error" not in payload:  # an empty scope is no fault (#3430)
                payload.update(degraded_to_fts=False, coverage=coverage, note=payload.pop("degraded_reason"))
            return payload
        if empty_reason == "vectors_missing_in_scope":
            return degraded(
                f"summaries in {scope} have no vectors yet (run /lcm embed backfill --apply); "
                "these are full-text matches"
            )
    if behind:
        return degraded(behind)
    if coverage == "none":
        return degraded("semantic vectors are unavailable (coverage=none)")
    if not ranked_rows:
        return degraded("semantic retrieval returned no vector candidates", cut=scan_cut)

    try:
        with _deadline_worker_context(engine=engine):
            hydrated_nodes = _run_within_deadline(
                lambda: hydrate_semantic_nodes(
                    engine,
                    ranked_rows=ranked_rows,
                    knn_limit=knn_limit,
                    deadline=deadline,
                ),
                remaining_s=deadline - time.monotonic(),
                name="lcm-result-hydration",
            )
    except _WorkerCapacityError as exc:
        return degraded(f"semantic capacity exhausted: {exc}", cut=True)
    except TimeoutError:
        return _lcm_grep_deadline_error(mode, "result_resolution")
    except Exception as exc:
        return degraded(f"semantic result hydration failed: {exc}", cut=True)

    current_session_id = engine.current_session_id
    has_current_session = bool(current_session_id)
    results: list[dict[str, Any]] = []
    excluded_candidates = False
    for node, score in hydrated_nodes:
        if time.monotonic() >= deadline:
            return _lcm_grep_deadline_error(mode, "result_resolution")
        if node.session_id in excluded_session_ids:
            excluded_candidates = True
            continue
        # conversation/role/source/time filters are enforced inside knn() before
        # the top-k cap, so no eligible lower-ranked vector was dropped for an
        # ineligible top hit; nothing further to post-filter here.
        confidence = _lcm_grep_confidence(score)
        result = {
            "type": "summary",
            "depth": f"d{node.depth}",
            "node_id": node.node_id,
            "session_id": node.session_id,
            "snippet": node.summary[:_LCM_GREP_SEMANTIC_SNIPPET_CHARS],
            "token_count": node.token_count,
            "expand_hint": node.expand_hint,
            "earliest_at": node.earliest_at,
            "latest_at": node.latest_at,
            "from_current_session": has_current_session and node.session_id == current_session_id,
            "score": score,
            "cosine_score": score,
            "confidence": confidence,
            "confidence_band": confidence,
        }
        results.append(result)
        if len(results) >= knn_limit:
            break

    if not results and not excluded_candidates:
        return degraded("semantic vector candidates could not be resolved", cut=scan_cut)

    response: dict[str, Any] = {
        "query": query,
        "mode": "semantic",
        "sort": normalize_search_sort(args.get("sort")),
        "session_scope": session_scope,
        "source": source,
        "conversation_id": conversation_id,
        "limit": limit,
        "total_results": len(results),
        "results": results[:limit] if candidate_limit is None else results,
        "coverage": coverage,
        "degraded_to_fts": False,
        "_meaning_cut": scan_cut,
    }
    if role is not None:
        response["role"] = role
    if time_from is not None:
        response["time_from"] = time_from
    if time_to is not None:
        response["time_to"] = time_to
    if session_scope == "session":
        response["session_id"] = explicit_session_id
    if requested_limit > _LCM_GREP_HARD_LIMIT_CAP:
        response["limit_clamped_from"] = requested_limit
    if requested_session_scope not in _LCM_GREP_VALID_SCOPES:
        response["ignored_session_scope"] = requested_session_scope
        response["scope_note"] = (
            "Unsupported session_scope; stayed on current. "
            "Valid values: current, all, session."
        )
    return response


def _lcm_grep_hybrid(
    args: Dict[str, Any], *, engine: "LCMEngine", deadline: float
) -> dict[str, Any]:
    if time.monotonic() >= deadline:
        return _lcm_grep_deadline_error("hybrid", "hybrid_entry")
    requested_limit = _parse_int_value(args.get("limit", 10), 10)
    if requested_limit <= 0:
        return {"error": "limit must be a positive integer"}
    limit = min(requested_limit, _LCM_GREP_HARD_LIMIT_CAP)
    candidate_limit = min(
        _LCM_GREP_HYBRID_CANDIDATE_CAP,
        max(50, limit * 3),
    )

    fts_args = dict(args)
    fts_args["mode"] = "hybrid"
    fts_args["limit"] = candidate_limit
    fts = _lcm_grep_full_text_with_deadline(
        fts_args,
        engine=engine,
        deadline=deadline,
        limit_cap=_LCM_GREP_HYBRID_CANDIDATE_CAP,
    )
    if "error" in fts:
        return fts

    def degraded_to_fts(reason: str, *, coverage: str = "none", cut: bool = True) -> dict[str, Any]:
        response = dict(fts)
        response["mode"] = "hybrid"
        response["limit"] = limit
        response["total_results"] = len(fts.get("results", []))
        response["results"] = list(fts.get("results", []))[:limit]
        response["degraded_to_fts"] = True
        response["degraded_reason"] = reason
        response["coverage"] = coverage
        response["_meaning_cut"] = cut
        if requested_limit > _LCM_GREP_HARD_LIMIT_CAP:
            response["limit_clamped_from"] = requested_limit
        else:
            response.pop("limit_clamped_from", None)
        return response

    if time.monotonic() >= deadline:
        return degraded_to_fts(
            "semantic arm skipped because the request deadline was exhausted"
        )

    semantic_args = dict(args)
    semantic_args["mode"] = "hybrid"
    semantic_args["limit"] = candidate_limit
    semantic = _lcm_grep_semantic(
        semantic_args,
        engine=engine,
        deadline=deadline,
        candidate_limit=candidate_limit,
        allow_fallback=False,
    )
    if "error" in semantic:
        if semantic.get("timeout") is True:
            return degraded_to_fts(
                "semantic arm exceeded the request deadline",
                coverage=str(semantic.get("coverage", "none")),
            )
        return semantic
    if semantic.get("degraded_to_fts") or "note" in semantic:
        response = degraded_to_fts(
            str(semantic.get("degraded_reason", "semantic arm unavailable")),
            coverage=str(semantic.get("coverage", "none")),
            cut=semantic.get("_meaning_cut", False),
        )
        if "note" in semantic:  # the same answer, without the fault
            response.update(degraded_to_fts=False, note=semantic["note"])
            del response["degraded_reason"]
        return response

    if time.monotonic() >= deadline:
        return _lcm_grep_deadline_error("hybrid", "fusion")
    # FTS is arm 0, semantic is arm 1; rrf_fuse merges by hit identity and
    # accumulates 1/(k+rank). Arm-specific metadata (which arm, confidence,
    # snippet provenance) is grep-presentation and stays here.
    ordered = rrf_fuse(
        [fts.get("results", []), semantic.get("results", [])],
        k=_LCM_GREP_RRF_K,
    )
    ordered.sort(key=lambda entry: is_own_answer(entry["hit"]))
    semantic_by_identity = {
        _hit_identity(hit): hit for hit in semantic.get("results", [])
    }
    for entry in ordered:
        ranks = entry["ranks"]
        if 0 in ranks and 1 in ranks:
            # The semantic form carries score/confidence while the FTS form carries
            # its exact house snippet/provenance. Preserve the latter as the base.
            sem_hit = semantic_by_identity[_hit_identity(entry["hit"])]
            entry["hit"].setdefault("semantic_snippet", sem_hit.get("snippet", ""))

    results: list[dict[str, Any]] = []
    for entry in ordered[:limit]:
        if time.monotonic() >= deadline:
            return _lcm_grep_deadline_error("hybrid", "fusion")
        ranks = entry["ranks"]
        hit = dict(entry["hit"])
        hit["score"] = float(entry["rrf_score"])
        hit["rrf_score"] = float(entry["rrf_score"])
        if 0 in ranks:
            hit["fts_rank"] = ranks[0]
        if 1 in ranks:
            sem_hit = semantic_by_identity[_hit_identity(entry["hit"])]
            hit["semantic_rank"] = ranks[1]
            hit["semantic_score"] = sem_hit.get("score")
            hit["confidence"] = sem_hit.get("confidence")
            hit["confidence_band"] = sem_hit.get("confidence_band")
        results.append(hit)

    response = dict(fts)
    response["mode"] = "hybrid"
    response["limit"] = limit
    response["total_results"] = len(ordered)
    response["results"] = results
    response["coverage"] = semantic.get("coverage", "none")
    response["_meaning_cut"] = semantic.get("_meaning_cut", False)
    response["degraded_to_fts"] = False
    response["fusion"] = "rrf"
    response["rrf_k"] = _LCM_GREP_RRF_K
    if requested_limit > _LCM_GREP_HARD_LIMIT_CAP:
        response["limit_clamped_from"] = requested_limit
    else:
        response.pop("limit_clamped_from", None)
    return response


def _lcm_grep_timed_answer(payload: dict[str, Any]) -> str:
    """Serialize a semantic or hybrid answer, led by what its time limit cut off."""
    meaning_cut = payload.pop("_meaning_cut", False)
    finished: list[str] = []
    cut: list[str] = []
    if payload.get("timeout"):
        cut = ["fts", "summary"]
    elif "error" not in payload:
        if payload.get("mode") == "hybrid" or payload.get("degraded_to_fts") or "note" in payload:
            failed = "message_search_error" in payload or "summary_search_error" in payload
            (cut if failed else finished).append("fts")
        if meaning_cut:
            cut.append("summary")
        elif payload.get("coverage") in {"full", "full_approx"}:
            finished.append("summary")
    return json.dumps(lead_with_incomplete(payload, incomplete_sentence(finished, cut)))


def _asks_in_plain_words(query: str) -> bool:
    """Whether a query that found nothing may also match other forms of its words ("invoices" and "invoice").

    Not with a quoted phrase or a ``term*`` prefix, and not one token that is no plain word: a file name, ``ERR_4471``, ``iOS``.
    """
    query = query.strip()
    return not {'"', "*"}.intersection(query) and (len(query.split()) > 1 or (query.isalpha() and query[1:] == query[1:].lower()))


def _model_reads_all_hits(engine: "LCMEngine", hits: list[dict[str, Any]], live_messages: list[dict[str, Any]] | None) -> bool:
    """Whether all matches are messages the model still reads, such as the question it searches for, and own answers."""
    if not live_messages or not hits:
        return False
    try:
        rows = {hit.get("store_id"): engine._store.get(hit["store_id"]) if hit.get("store_id") else None
                for hit in hits if not is_own_answer(hit)}
        return bool(rows) and None not in rows.values() and rows.keys() == rows_in_window(
            rows, set(_recent._recent_conversation_scope_session_ids(engine)), live_messages)
    except sqlite3.Error as exc:
        logger.debug("LCM grep could not compare its hits with the chat: %s", exc)
        return False


def _grep_hit_key(hit: dict[str, Any]) -> tuple:
    return tuple(hit.get(key) for key in ("type", "store_id", "node_id", "ref"))


def _add_word_forms(payload: dict[str, Any], forms: dict[str, Any], kept: list[dict[str, Any]]) -> bool:
    """Put hits on other forms of the words between the hits as typed, so that the best of those keep their place on the page.

    Own answers stand behind both; the one in ``kept`` does not leave the page for them.
    """
    if forms.get("fts_index") != "stem" or "message_search_error" in forms or "results" not in payload:
        return False
    typed = {_grep_hit_key(hit) for hit in payload["results"]}
    merged: dict[tuple, dict[str, Any]] = {}
    for pair in zip_longest(payload["results"], forms.get("results") or []):
        for hit in filter(None, pair):
            merged.setdefault(_grep_hit_key(hit), hit)
    own = {key for key, hit in merged.items() if is_own_answer(hit)}
    page = sorted(merged, key=own.__contains__)[:payload["limit"]]
    if kept and (key := _grep_hit_key(kept[0])) in merged and key not in page and len(page) > 1:
        page[-1] = key
    if (typed | own).issuperset(page):
        return False
    payload["results"] = [merged[key] for key in page]
    payload["total_results"] = max(payload["total_results"], forms["total_results"], len(merged))
    payload["fts_index"] = "stem"
    return True


def _lcm_grep_add_saved_outputs(payload: dict[str, Any], args: dict[str, Any], **kwargs) -> dict[str, Any]:
    """#3661: a Hermes search over other chats that names no ``content_scope`` also looks into saved tool outputs,
    unless a message of another chat holds all the words. The current chat does not count, because it holds the
    question itself, nor does an earlier answer of these tools, because it repeats the question. ``payload`` comes
    back unchanged when a message was found or there was nothing to search."""
    engine = _require_engine(kwargs)
    query = _coerce_query_arg(args.get("query"))
    # Chinese, Japanese, Korean and emoji: this search also finds messages that hold only one of its terms.
    any_term = requires_like_fallback(query) and not re.search(r"\b(?:OR|NOT)\b", re.sub(r'"[^"]*"', " ", query))
    needed = [term.casefold() for term in extract_search_terms(sanitize_like_query(query))] if any_term else []

    def is_evidence(hit: dict[str, Any]) -> bool:
        if hit.get("type") != "message" or hit.get("from_current_session"):
            return False
        if hit.get("role") != "tool" and not needed:
            return True
        row = engine._store.get(hit.get("store_id")) or {}
        text = str(row.get("content") or "").casefold()
        if any(word not in text for word in needed):
            return False
        return not is_own_answer({"tool_name": row.get("tool_name")})  # an opened saved output ends no search either

    messages = payload.get("results")
    if "error" in payload or payload.get("message_search_error") or not isinstance(messages, list):
        return payload
    try:
        if payload.get("retried") is None and any(map(is_evidence, messages)):
            return payload
        found = json.loads(_lcm_grep_full_text({**args, "content_scope": "externalized", "_skip_own_answers": True}, **kwargs))
    except Exception as exc:  # the messages are the answer the person had before; a failed extra look must not cost it
        logger.warning("Saved-output search failed: %s", exc)
        found = {"partial": {"payloads_searched": 0, "payloads_total": 0, "reasons": ["unreadable"],
                             "prefix_bytes": _LCM_GREP_WIDE_PAYLOAD_BYTES}}
    if "error" in found or not ("externalized_scan" in found or "partial" in found):
        return payload
    files, limit = found.get("results") or [], payload["limit"]
    # The files hold every word and the messages do not, so they come first, but take at most three places from them.
    files = files[:max(limit - len(messages), min(3, limit))]
    payload["results"] = files + messages[:limit - len(files)]
    if files and payload["results"] == files:  # nothing here comes from the any-term retry
        payload.pop("retried", None)
        payload["sort"] = found["sort"]
    payload["total_results"] += found.get("total_results", 0)
    payload["content_scope"] = "both"
    payload.update({key: found[key] for key in ("externalized_scan", "partial") if key in found})
    return payload


def lcm_grep(args: Dict[str, Any], **kwargs) -> str:
    """Search LCM history using full-text, semantic, or RRF hybrid retrieval."""
    request_started = time.monotonic()
    mode = str(args.get("mode") or "full_text").strip().lower()
    engine = _require_engine(kwargs)
    if engine is None:
        return json.dumps({"error": "LCM engine not initialized"})
    excluded_session_ids, exclusions_error = _parse_retrieval_excluded_session_ids(
        args, engine.current_session_id
    )
    if exclusions_error:
        return json.dumps({"error": exclusions_error})
    parsed_args = dict(args)
    parsed_args["_excluded_session_ids"] = excluded_session_ids
    live_messages = kwargs.pop("live_messages", None)  # the list the model reads now, only from its own call
    parsed_args.pop("_allow_operators", None)
    parsed_args.pop("_agent_operators", None)
    parsed_args.pop("_grep_any_term", None)
    parsed_args.pop("_stemmed", None)
    parsed_args.pop("_messages_only", None)
    parsed_args.pop("_payload_any_term_stash", None)
    parsed_args.pop("_payload_any_term_sort", None)
    parsed_args.pop("_skip_own_answers", None)
    parsed_args["_agent_operators"] = True
    parsed_args["_reader_default_payloads"] = _reader_any_session(engine) and mode == "full_text" and "content_scope" not in args
    # Hermes outside the current session: one search of the saved outputs per call, as in the reader.
    wide_payloads = _reader_any_session(engine) or str(args.get("session_scope", "current")).lower() in {"all", "session"}
    if mode == "full_text":
        if getattr(engine._config, "recall_grep_stemmed", False):
            # MessageStore.search owns the same readiness/failure fallback as recall.
            parsed_args["_stemmed"] = True
            if "sort" not in args and "OR" in agent_grep_operands(_coerce_query_arg(args.get("query")))[1]:
                parsed_args["sort"] = "relevance"
        retry_sort = parsed_args.get("sort")
        if not str(retry_sort or "").strip():
            # No order was asked for (absent, null or blank): rank the wider retry by relevance.
            retry_sort = "relevance"
        retry_sort = normalize_search_sort(retry_sort)
        payload = json.loads(_lcm_grep_full_text({
            **parsed_args, "_payload_any_term_stash": True, "_payload_any_term_sort": retry_sort,
        }, **kwargs))
        stashed = payload.pop("_payload_any_term", None) or []
        behind = payload.pop("_behind", None)
        query = _coerce_query_arg(args.get("query"))
        safe, tokens, operands = agent_grep_operands(query)
        # Sanitization already removes unquoted parentheses from retry operands.
        unquoted_query = re.sub(r'"[^"]*"', " ", query)
        has_operator_with_parentheses = re.search(r"[()]", unquoted_query) and re.search(
            r"\b(?:OR|NOT|AND|NEAR)\b", unquoted_query
        )
        or_query = " OR ".join(operands)
        # An own answer repeats the question it was asked, so it can hold every word when no message does.
        first_hits, first_sort = payload.get("results") or [], payload.get("sort")
        only_own = bool(first_hits) and is_own_answer(first_hits[0])  # they stand last
        kept = [hit for hit in first_hits if hit.pop("_found", False)][:1]
        only_read = not only_own and behind is not None and _model_reads_all_hits(
            engine, first_hits + behind, live_messages)
        read = {_grep_hit_key(hit) for hit in first_hits + behind} if only_read else set()
        # The wider tries find what was read again, so they look that much further.
        wider = {"limit": min(payload["limit"] + len(read), _LCM_GREP_HARD_LIMIT_CAP)} if read else {}
        nothing_as_typed = (
            (payload.get("total_results") == 0 or only_own or only_read) and not payload.get("message_search_error")
            and payload.get("content_scope") in {"history", "both"}
            and not requires_like_fallback(query, safe)
            and not {"OR", "NOT"}.intersection(tokens)
            and not has_operator_with_parentheses
        )
        if nothing_as_typed and len(operands) >= 2:
            retry_args = {**parsed_args, **wider, "query": or_query, "sort": retry_sort,
                          "_agent_operators": True, "_allow_operators": True, "_grep_any_term": True}
            if wide_payloads:
                retry_args["content_scope"] = "history"  # one payload budget per call; OR is history syntax
                retry_args.pop("externalized_refs", None)  # payload-only: refused with content_scope=history
                retry_args["_reader_default_payloads"] = False
            if only_read:
                retried_payload = _lcm_grep_full_text_with_deadline(
                    retry_args, engine=engine, deadline=time.monotonic() + _LCM_GREP_ANY_TERM_S)
                if "results" not in retried_payload or "message_search_error" in retried_payload:
                    nothing_as_typed = False  # cut or failed: the page stays
                    payload = lead_with_incomplete(payload, incomplete_sentence(
                        ["the search for all words as typed"], ["the search for any of the words"]))
            else:
                retried_payload = json.loads(_lcm_grep_full_text(retry_args, **kwargs))
        if nothing_as_typed and len(operands) >= 2:
            stashed += [hit for hit in first_hits if hit["type"] == "externalized"]
            if "summary_search_error" in payload:
                retried_payload.setdefault("summary_search_error", payload["summary_search_error"])
            if payload.get("search_terms_skipped", 0) > retried_payload.get("search_terms_skipped", 0):
                retried_payload["search_terms_skipped"] = payload["search_terms_skipped"]
                retried_payload["search_terms_note"] = payload["search_terms_note"]
            if wide_payloads:
                for key in ("partial", "externalized_scan", "externalized_results_omitted", "content_scope", "externalized_refs"):
                    if key in payload:
                        retried_payload[key] = payload[key]
                if stashed and isinstance(retried_payload.get("results"), list):
                    # #2586: payload any-term hits rank after every history hit in each sort, so they follow it
                    hits = [item for item in stashed if "_response_cap" not in item]
                    if len(hits) < len(stashed):
                        scan = retried_payload.get("externalized_scan") or {}
                        partial = retried_payload.setdefault("partial", {
                            "payloads_searched": scan.get("scanned_files", 0), "payloads_total": scan.get("candidate_files", 0),
                            "reasons": [], "prefix_bytes": _LCM_GREP_EXTERNALIZED_CONTENT_BYTES})
                        partial["reasons"] = list(dict.fromkeys([*partial.get("reasons", []), "response_cap"]))
                    retried_payload["total_results"] += len(hits)
                    retried_payload["results"] = sorted(
                        retried_payload["results"] + hits, key=is_own_answer)[:retried_payload["limit"]]
            page = retried_payload.get("results")
            if only_read and isinstance(page, list):  # the best hit as typed stays first, the others take turns with new ones
                new = [hit for hit in page if _grep_hit_key(hit) not in read]
                both = ([hit for pair in zip_longest(first_hits, new) for hit in pair if hit] if retry_sort == "relevance"
                        else first_hits + new)
                retried_payload.update({key: payload[key] for key in ("limit", "limit_clamped_from") if key in payload})
                page = retried_payload["results"] = sorted(both, key=is_own_answer)[:retried_payload["limit"]]
                retried_payload["total_results"] = max(retried_payload["total_results"], len(both))
            if kept and isinstance(page, list) and retried_payload["limit"] > 1 and (
                    kept[0].get("store_id") or kept[0]["ref"]) not in {hit.get("store_id") or hit.get("ref") for hit in page}:
                # The first answer that found every word keeps the last place: its source may be out of this search's reach.
                page[retried_payload["limit"] - 1:] = kept
                retried_payload["total_results"] = max(retried_payload["total_results"], len(page))
            payload = retried_payload
            payload["query"] = query
            payload["retried"] = "any_term"
        other_forms: set[tuple] = set()
        if (nothing_as_typed and _asks_in_plain_words(query) and "_stemmed" not in parsed_args
                and operands and (retry_sort == "relevance" or (len(tokens) == 1 and not only_read))
                and engine._store._stem_state() == "ready"):
            forms_args = {**parsed_args, **wider, "query": or_query, "sort": retry_sort, "content_scope": "history", "_stemmed": True,
                          "_allow_operators": True, "_grep_any_term": True, "_reader_default_payloads": False,
                          "_messages_only": True}  # summaries have no stemmed index: the tries above have searched them
            forms_args.pop("externalized_refs", None)
            forms = _lcm_grep_full_text_with_deadline(
                forms_args, engine=engine, deadline=time.monotonic() + _LCM_GREP_WORD_FORMS_S)
            if read and "results" in forms:
                forms["results"] = [hit for hit in forms["results"] if _grep_hit_key(hit) not in read]
            typed = set(map(_grep_hit_key, payload.get("results") or []))
            if _add_word_forms(payload, forms, kept):
                payload["sort"], payload["retried"] = retry_sort, "any_term"
                other_forms = set(map(_grep_hit_key, payload["results"])) - typed
            if "error" in forms or "message_search_error" in forms or forms.get("_plain_index"):
                payload = lead_with_incomplete(payload, incomplete_sentence(
                    ["the search for the words as typed"], ["the search for other forms of the words"]))
        if wide_payloads and not _reader_any_session(engine) and not str(args.get("content_scope") or "").strip():
            before = set(map(_grep_hit_key, payload.get("results") or []))
            own = {_grep_hit_key(hit) for hit in kept} & before
            payload = _lcm_grep_add_saved_outputs(payload, parsed_args, **kwargs)
            if (only_own or only_read) and own and own.isdisjoint(map(_grep_hit_key, payload["results"])) and (
                    payload["results"][-1]["type"] == "message"):
                payload["results"][-1] = kept[0]  # files take places from the end of the page, but not this one
            left = set(map(_grep_hit_key, payload.get("results") or []))
            if other_forms and left.isdisjoint(other_forms):
                del payload["fts_index"]
            wider_hits = before.difference(map(_grep_hit_key, first_hits))
            if "retried" in payload and wider_hits and left.isdisjoint(wider_hits):  # files took all their places
                del payload["retried"]
                payload["sort"] = first_sort
        return json.dumps(payload)

    timeout_s = max(
        0.001,
        float(getattr(engine._config, "embedding_query_timeout_s", 3.0)),
    )
    deadline = request_started + timeout_s
    if time.monotonic() >= deadline:
        return _lcm_grep_timed_answer(_lcm_grep_deadline_error(mode, "tool_entry"))
    if mode == "semantic":
        return _lcm_grep_timed_answer(_lcm_grep_semantic(parsed_args, engine=engine, deadline=deadline))
    if mode == "hybrid":
        return _lcm_grep_timed_answer(_lcm_grep_hybrid(parsed_args, engine=engine, deadline=deadline))
    return json.dumps({
        "error": "mode must be one of: full_text, semantic, hybrid",
    })


def _lcm_recall_summary_expand_hint(hit: dict[str, Any]) -> str:
    if hit.get("from_current_session"):
        return f"lcm_expand(node_id={hit.get('node_id')})"
    # _session_expand_hint applies !r quoting: imported session IDs may carry
    # apostrophes/backslashes, and an unescaped interpolation would advertise
    # a handle lcm_expand cannot parse back.
    return _session_expand_hint(hit.get("node_id"), hit.get("session_id") or "")


def _lcm_recall_reference_shape(hit: dict[str, Any], *, hydratable: bool) -> str | None:
    """Name the delivery shape that gives this hit a truthful source reference.

    Reference-strict delivery (FINDING-F35 §2). This is only the CHEAP,
    rank-ordered ADMISSION test -- it says a candidate could plausibly resolve to
    a ``(store_id, char_start, char_end)`` span, not that it does. Truth is
    established later by :func:`_lcm_recall_verified_span`, which reads the row
    and checks that the delivered text really sits at the claimed offset.

    A summary is rejected here and cannot be given a reference. Its text is
    model-generated prose, not a verbatim span of any row, so
    ``lcm:<store_id>:<start>-<end>`` would assert bytes that are not at that
    offset. ``SummaryNode.source_ids`` is the list of *every* message a leaf node
    summarizes, so even a message-sourced node's first source is lineage, not a
    citation (#164a). The summary arm keeps its ranking influence through
    :func:`_lcm_recall_summary_source_hits`, which lets the nodes' SOURCE
    MESSAGES compete as ordinary citable candidates.
    """
    if hit.get("kind") == "summary":
        return None
    if hit.get("store_id") is None:
        return None
    if hydratable:
        return "content_offset"
    if hit.get("chunk_span"):
        return "chunk_span"
    # An arm that already knows where its excerpt sits (the chunk arm's
    # char_start, a summary-source hit's row prefix) can be cited without
    # hydration -- subject to the verification below.
    if hit.get("content_offset") is not None:
        return "content_offset"
    return None


def _lcm_recall_verified_span(
    item: dict[str, Any], row: dict[str, Any] | None
) -> tuple[int, int] | None:
    """Return the ``(offset, chars)`` the delivered text ACTUALLY occupies.

    The one honest definition of a validated source reference: the bytes handed
    to the caller must be present at the claimed offset of the CURRENT row. That
    single check subsumes three failure modes a structural test misses --

    * a stale ``chunk_span`` whose row was deleted or rewritten between chunk
      hydration and response shaping (no coherent snapshot spans those reads);
    * an FTS snippet, which is a match window with markers rather than a
      verbatim prefix, so its ``content_offset`` of 0 is not a real location;
    * a hydration miss, where the promised window never arrived.

    Returning the span rather than a bool is deliberate: the caller PUBLISHES it
    (``content_offset``/``content_returned_chars``) so consumers do not have to
    re-derive it. ``__init__.py``'s ``_answer_ready_baseline`` substitutes offset
    0 when the field is absent, which silently fabricates a reference for every
    hit whose excerpt does not start at the beginning of its row.
    """
    if item.get("kind") == "summary" or item.get("store_id") is None:
        return None
    text = item.get("content") if item.get("content") is not None else item.get("snippet")
    text = str(text or "")
    if not text:
        return None
    raw_offset = item.get("content_offset")
    if raw_offset is None:
        return None
    try:
        offset = int(raw_offset)
    except (TypeError, ValueError, OverflowError):
        return None
    if offset < 0 or row is None:
        return None
    content = str(row.get("content") or "")
    if content[offset:offset + len(text)] != text:
        return None
    return offset, len(text)


def _lcm_recall_fts_match_span(
    snippet: Any, content: str,
) -> tuple[int, int] | None:
    """Map a marked FTS snippet to an unambiguous span in the raw row.

    SQLite's ellipses and highlight delimiters are presentation, not source
    bytes. Use a contiguous snippet fragment as the anchor, and decline stale,
    ambiguous or delimiter-colliding text rather than inventing an offset.
    """
    if ">>>" in content or "<<<" in content:
        return None
    for fragment in str(snippet or "").split("..."):
        # Recall clips previews at 300 chars, possibly inside a highlight.
        if fragment.count(">>>") > fragment.count("<<<"):
            fragment = fragment[:fragment.rfind(">>>")]
        match = re.search(r">>>(.+?)<<<", fragment, re.DOTALL)
        if match is None:
            continue
        plain = fragment.replace(">>>", "").replace("<<<", "")
        offset = content.find(plain)
        if offset < 0 or content.find(plain, offset + 1) >= 0:
            continue
        start = offset + len(fragment[:match.start()].replace(">>>", "").replace("<<<", ""))
        return start + len(match[1]) - len(match[1].lstrip(">")), start + len(match[1])
    return None


def _lcm_recall_citable_entries(
    ordered: list[dict[str, Any]],
    *,
    limit: int,
    per_session_limit: int,
    expanded_limit: int,
    engine: "LCMEngine" | None = None,
) -> tuple[list[dict[str, Any]], int, int]:
    """Reference-strict selection helper (kept for direct unit use)."""
    selector = _LcmRecallStrictSelector(
        ordered,
        engine=engine,
        per_session_limit=per_session_limit,
        expanded_limit=expanded_limit,
    )
    selected = selector.take(limit)
    return selected, selector.diversity_dropped, selector.unreferenced_dropped


class _LcmRecallSelectionLedger:
    """Per-entry lifecycle, and every resource an entry holds while it is live.

    Session density, the hydration budget and row retention used to be three
    counters maintained by hand at four call sites, and each review round found a
    different seam where one of them leaked: a refund that never happened, a
    refund applied twice, a store that stayed pinned after its entry was let go.
    All three are consequences of ONE fact -- whether an entry is still live --
    so they are DERIVED from that fact here instead of tracked alongside it.

    ``PENDING -> ADMITTED -> (DELIVERED | RELEASED)``. Transitions are one-way.
    Resources are charged on ADMITTED and refunded exactly once on RELEASED;
    DELIVERED is terminal and keeps them. A second release is a counted no-op,
    not a second refund -- the double-refund that let three hits through a cap
    of two.
    """

    ADMITTED = "admitted"
    DELIVERED = "delivered"
    RELEASED = "released"

    def __init__(self) -> None:
        # Keyed by id(); the entry itself is held so the id cannot be recycled.
        self._records: dict[int, dict[str, Any]] = {}
        self._session_counts: dict[str, int] = {}
        self._live_stores: dict[int, int] = {}
        self._live = 0
        self.double_releases = 0

    def state(self, entry: dict[str, Any]) -> str | None:
        record = self._records.get(id(entry))
        return record["state"] if record else None

    @property
    def live_count(self) -> int:
        """ADMITTED or DELIVERED -- the entries currently holding resources."""
        return self._live

    def delivered_entries(self) -> list[dict[str, Any]]:
        return [
            record["entry"]
            for record in self._records.values()
            if record["state"] == self.DELIVERED
        ]

    def session_count(self, session_key: str) -> int:
        return self._session_counts.get(session_key, 0)

    def holds_store(self, store_id: Any) -> bool:
        return store_id is not None and int(store_id) in self._live_stores

    def admit(
        self, entry: dict[str, Any], *, session_key: str, store_id: Any
    ) -> None:
        """PENDING -> ADMITTED, charging every resource in this one place."""
        self._records[id(entry)] = {
            "entry": entry,
            "state": self.ADMITTED,
            "session_key": session_key,
            "store_id": None if store_id is None else int(store_id),
        }
        self._session_counts[session_key] = self._session_counts.get(session_key, 0) + 1
        if store_id is not None:
            key = int(store_id)
            self._live_stores[key] = self._live_stores.get(key, 0) + 1
        self._live += 1

    def deliver(self, entry: dict[str, Any]) -> bool:
        """ADMITTED -> DELIVERED. Terminal; the entry keeps what it holds."""
        record = self._records.get(id(entry))
        if record is None or record["state"] != self.ADMITTED:
            return False
        record["state"] = self.DELIVERED
        return True

    def release(self, entry: dict[str, Any]) -> bool:
        """ADMITTED -> RELEASED, refunding once. Idempotent by construction."""
        record = self._records.get(id(entry))
        if record is None or record["state"] != self.ADMITTED:
            self.double_releases += 1
            return False
        record["state"] = self.RELEASED
        session_key = record["session_key"]
        if self._session_counts.get(session_key):
            self._session_counts[session_key] -= 1
        store_id = record["store_id"]
        if store_id is not None and self._live_stores.get(store_id):
            self._live_stores[store_id] -= 1
            if not self._live_stores[store_id]:
                del self._live_stores[store_id]
        self._live -= 1
        return True


class _LcmRecallStrictSelector:
    """Rank-ordered admission that VERIFIES a candidate before it is admitted.

    Reference-strict replacement for :func:`recall_delivery._diverse_entries`. Same
    stable rank-preserving walk with bounded session density, plus the rule that
    makes the mode meaningful: a candidate is admitted only once its delivered
    text has been found at its claimed offset in the CURRENT row.

    Verifying BEFORE admission is what keeps the invariant whole. A candidate
    that fails never becomes a result, so it cannot spend a session slot a valid
    lower-ranked candidate needs; the walk simply continues, which IS the
    backfill -- there is no separate replacement pass for another stage to
    bypass. Reads stay batched: the walk prefetches a wave of rows ahead of the
    cursor, and remembers what it ATTEMPTED, so a row the store does not have
    settles the candidate instead of dragging in the rest of the corpus.

    Two rejections, two different lifetimes. Failing the shape test or
    verification is a PERMANENT property of the candidate, so it is discarded and
    its row released. Being over the session cap is not -- density is a
    refundable resource, and a later stage handing back a slot (delta dropping a
    reference the caller already holds) can make a blocked candidate admissible.
    Those are DEFERRED in rank order and reconsidered on the next wave, which is
    what lets a refund actually reach the ranking instead of arriving after the
    walk has consumed it. The reserve is bounded, because no more slots can ever
    be refunded than were admitted.

    Two candidate shapes are proved differently. Inside the hydration budget the
    delivered text is a window cut from the row, so the row's existence IS the
    proof and the same snapshot is handed to hydration. Past that budget the hit
    ships its own excerpt, so the excerpt must be found at its offset. When a row
    surfaced through several arms, each arm's representation is tried in turn: an
    FTS match window is mapped back to the raw row before verification; a chunk
    or summary-source representation can also supply a verified excerpt. Each
    representation quotes the same row somewhere it really says the text.
    """

    def __init__(
        self,
        ordered: list[dict[str, Any]],
        *,
        engine: "LCMEngine" | None,
        per_session_limit: int,
        expanded_limit: int,
        wave_size: int = _LCM_RECALL_STRICT_READ_WAVE,
    ) -> None:
        self._ordered = ordered
        self._engine = engine
        self._cursor = 0
        self._per_session_limit = per_session_limit
        self._expanded_limit = expanded_limit
        self._wave_size = max(1, wave_size)
        # How far the ranking is known to be SETTLED. Monotone: an entry the
        # ledger knows, or one rejected in-budget, can never become admissible
        # again, so this only ever advances. It is a scan hint, never a source
        # of truth -- the resume point itself is derived on demand.
        self._settled_prefix = 0
        self._blocked: set[int] = set()
        # id(entry) -> the budget the rejection was made under.
        self._rejected: dict[int, bool] = {}
        self._examining = 0
        self._prefetched_to = 0
        self._missing: set[int] = set()
        self.ledger = _LcmRecallSelectionLedger()
        self.rows: dict[int, dict[str, Any]] = {}

    @property
    def unreferenced_dropped(self) -> int:
        """Candidates currently held out for want of a validated reference."""
        return len(self._rejected)

    @property
    def diversity_dropped(self) -> int:
        """Candidates the density cap is still keeping out of the response."""
        return len(self._blocked)

    def exhausted(self) -> bool:
        return self._cursor >= len(self._ordered)

    def deliver(self, entry: dict[str, Any]) -> bool:
        return self.ledger.deliver(entry)

    def release(self, entry: dict[str, Any]) -> bool:
        """Hand back the slot an entry a later stage discarded never used."""
        released = self.ledger.release(entry)
        if released:
            self._forget(entry["hit"].get("store_id"))
            # Resume from the earliest candidate that could still be admitted.
            # DERIVED, never stored: a remembered resume position is state that
            # outlives its precondition -- cleared by one rewind, not re-armed by
            # the next skip, and a candidate silently becomes unreachable. Asking
            # the ranking costs a scan and cannot go stale.
            resume = self._earliest_revisitable()
            if resume < self._cursor:
                self._cursor = resume
                self._prefetched_to = min(self._prefetched_to, self._cursor)
        return released

    def _prefetch(self) -> bool:
        """Read the next WINDOW of candidate rows in ONE batch.

        The window is a span of POSITIONS, not a quota of new ids. Counting new
        ids instead lets a window that mostly hits rows already held scan far
        past itself to fill its quota, so every rewind pulls in another wave and
        retention grows without bound. Advancing by position keeps read-ahead --
        and therefore retention -- inside a single window.

        Starts at the candidate being examined, NOT after it, so the row the walk
        needs right now is always inside the window it triggers.
        """
        if self._engine is None:
            return False
        start = max(self._examining, self._prefetched_to)
        if start >= len(self._ordered):
            return False
        window: list[int] = []
        index = start
        while index < len(self._ordered) and index - start < self._wave_size:
            hit = self._ordered[index]["hit"]
            index += 1
            store_id = hit.get("store_id")
            if hit.get("kind") == "summary" or store_id is None:
                continue
            store_id = int(store_id)
            if store_id not in window:
                window.append(store_id)
        self._prefetched_to = index
        wanted = [
            store_id
            for store_id in window
            if store_id not in self.rows and store_id not in self._missing
        ]
        if wanted:
            fetched = self._engine._store.get_batch(wanted)
            # A row the store does not have is remembered as MISSING, or the walk
            # cannot tell "not fetched yet" from "fetched and absent" and keeps
            # calling for windows that can never contain it. Rows merely evicted
            # stay re-fetchable, which is what lets the walk revisit a candidate
            # it skipped earlier without holding its row all along.
            self._missing.update(sid for sid in wanted if sid not in fetched)
            self.rows.update(fetched)
        self._trim_rows(window)
        return True

    def _trim_rows(self, window: list[int]) -> None:
        """Hold only the current window and whatever is live."""
        keep = set(window)
        for store_id in list(self.rows):
            if store_id not in keep and not self.ledger.holds_store(store_id):
                del self.rows[store_id]

    def _row_for(self, store_id: Any) -> dict[str, Any] | None:
        if store_id is None:
            return None
        store_id = int(store_id)
        while (
            store_id not in self.rows
            and store_id not in self._missing
            and self._prefetch()
        ):
            pass
        return self.rows.get(store_id)

    def _forget(self, store_id: Any) -> None:
        """Drop a row nothing live or still-in-play depends on."""
        if store_id is None:
            return
        store_id = int(store_id)
        if self.ledger.holds_store(store_id):
            return
        self.rows.pop(store_id, None)

    def _verify(self, entry: dict[str, Any], *, hydratable: bool) -> bool:
        """Prove this candidate can be cited, adopting a representation if needed."""
        hit = entry["hit"]
        row = self._row_for(hit.get("store_id"))
        if row is None or not str(row.get("content") or ""):
            return False
        if hydratable:
            # Hydration cuts the delivered window out of this very row.
            return True
        for candidate in [hit, *entry.get("_alternates", [])]:
            probe = {
                "kind": hit.get("kind"),
                "store_id": hit.get("store_id"),
                "snippet": candidate.get("snippet"),
                "content_offset": candidate.get("content_offset"),
            }
            span = _lcm_recall_verified_span(probe, row)
            used_like_excerpt = False
            if span is None and candidate.get("_like_excerpt"):
                # LIKE's ellipses are presentation too. Keep its producer's
                # exact span, then check the original excerpt against this row.
                probe.update(candidate["_like_excerpt"])
                probe["snippet"] = probe["snippet"][:_LCM_RECALL_SNIPPET_CHARS]
                span = _lcm_recall_verified_span(probe, row)
                used_like_excerpt = span is not None
            used_fts_window = False
            if span is None:
                match_span = _lcm_recall_fts_match_span(
                    candidate.get("_fts_snippet", candidate.get("snippet")),
                    str(row.get("content") or ""),
                )
                if match_span is not None:
                    window = _lcm_recall_content_window(
                        row["content"], match_start=match_span[0], match_end=match_span[1],
                        char_cap=_LCM_RECALL_SNIPPET_CHARS,
                    )
                    probe.update(snippet=window["content"], content_offset=window["content_offset"])
                    span = _lcm_recall_verified_span(probe, row)
                    used_fts_window = span is not None
            if span is None:
                continue
            if used_fts_window or used_like_excerpt or candidate is not hit or probe["snippet"] != hit.get("snippet"):
                # Same row, quoted where it really says it.
                hit["snippet"] = probe["snippet"]
                hit["content_offset"] = probe["content_offset"]
                if used_fts_window or used_like_excerpt:
                    hit.pop("chunk_span", None)
                elif candidate.get("chunk_span"):
                    hit["chunk_span"] = candidate["chunk_span"]
                hit["expand_hint"] = _lcm_recall_excerpt_expand_hint(hit)
            entry["_strict_span"] = span
            return True
        return False

    @staticmethod
    def _session_key(hit: dict[str, Any]) -> str:
        raw_session_id = hit.get("session_id")
        # Missing session identities must not collapse into one synthetic session.
        return (
            str(raw_session_id)
            if raw_session_id not in {None, ""}
            else f"missing:{_hit_identity(hit)!r}"
        )

    def _admit(self, entry: dict[str, Any]) -> None:
        hit = entry["hit"]
        self.ledger.admit(
            entry,
            session_key=self._session_key(hit),
            store_id=hit.get("store_id"),
        )

    def _is_settled(self, entry: dict[str, Any]) -> bool:
        """True when this candidate can never be admitted, whatever happens next.

        Terminal for exactly two reasons: the ledger already knows it (admitted,
        delivered or released -- none of which return to the pool), or it was
        rejected IN-BUDGET, which means the row itself is unusable. Everything
        else -- density-blocked, post-budget rejected -- is revisitable by
        definition, because the only thing standing in its way is a budget a
        refund can give back.
        """
        return (
            self.ledger.state(entry) is not None
            or self._rejected.get(id(entry)) is True
        )

    def _earliest_revisitable(self) -> int:
        """Position of the first candidate a refund could still make admissible."""
        index = self._settled_prefix
        while index < len(self._ordered) and self._is_settled(self._ordered[index]):
            index += 1
        self._settled_prefix = index
        return index

    def _next_admissible(self) -> dict[str, Any] | None:
        """Walk forward to the next candidate that can be admitted right now.

        Entries the ledger already knows (live or released) are skipped, as are
        entries whose rejection still applies under the current budget.
        """
        while self._cursor < len(self._ordered):
            entry = self._ordered[self._cursor]
            self._examining = self._cursor
            self._cursor += 1
            hit = entry["hit"]
            if self.ledger.state(entry) is not None:
                continue
            hydratable = self.ledger.live_count < self._expanded_limit
            # A rejection is only as durable as the rule that produced it. An
            # IN-BUDGET rejection means the row itself is unusable -- missing,
            # empty, or not a message at all -- which no later budget can undo.
            # A POST-BUDGET rejection only means the candidate's own excerpt did
            # not check out, and that same candidate is still admissible
            # in-budget, where the delivered text is a window cut from the row
            # rather than an excerpt it carried. Skipping it there would underfill
            # against a rule that no longer applies.
            rejected_under = self._rejected.get(id(entry))
            if rejected_under is True or (rejected_under is False and not hydratable):
                continue
            # Verification is deliberately NOT carried across examinations. It is
            # only valid while the row it was proved against is still held, and a
            # blocked candidate releases its row -- which may then be rewritten or
            # deleted before a refund brings the walk back. Re-proving against the
            # row as REFETCHED is what makes the rewind safe.
            if _lcm_recall_reference_shape(hit, hydratable=hydratable) is None or (
                not self._verify(entry, hydratable=hydratable)
            ):
                self._rejected[id(entry)] = hydratable
                self._blocked.discard(id(entry))
                self._forget(hit.get("store_id"))
                continue
            session_key = self._session_key(hit)
            if self.ledger.session_count(session_key) >= self._per_session_limit:
                # Refundable, unlike a shape or verification failure, so the
                # candidate is not consumed -- only its POSITION is remembered,
                # and the row it is not using is released. It stays in the
                # ranking, so no bound on a buffer can discard it.
                self._blocked.add(id(entry))
                self._forget(hit.get("store_id"))
                continue
            # No blind refetch here: verification above just proved this
            # candidate against the row as it stands and left that row held, so
            # hydration reads the same bytes the admission was granted on.
            self._blocked.discard(id(entry))
            self._rejected.pop(id(entry), None)
            self._admit(entry)
            return entry
        return None

    def take(self, target: int) -> list[dict[str, Any]]:
        """Top the live set up to ``target`` verified candidates.

        Expressed as a target rather than a count so a slot handed back between
        waves is immediately reusable: the next wave asks for whatever the
        response is still missing.
        """
        taken: list[dict[str, Any]] = []
        while self.ledger.live_count < target:
            entry = self._next_admissible()
            if entry is None:
                break
            taken.append(entry)
        return taken



def _lcm_recall_content_window(
    content: Any,
    *,
    match_start: int,
    match_end: int,
    char_cap: int,
) -> dict[str, Any]:
    """Return a bounded window centered on the selected evidence span."""
    text = str(content or "")
    content_chars = len(text)
    start = min(max(0, int(match_start)), content_chars)
    end = min(max(start, int(match_end)), content_chars)
    if content_chars <= char_cap:
        offset = 0
    else:
        midpoint = (start + end) // 2
        offset = min(max(0, midpoint - char_cap // 2), content_chars - char_cap)
    bounded = text[offset:offset + char_cap]
    return {
        "content": bounded,
        "content_chars": content_chars,
        "content_offset": offset,
        "content_returned_chars": len(bounded),
        "content_truncated": len(bounded) < content_chars,
        "evidence_span": {"char_start": start, "char_end": end},
    }


def _lcm_recall_filled_snippet(snippet: Any, content: Any) -> str | None:
    """Return the word search's piece filled up on both sides from its own row.

    SQLite cuts 40 words, often half of the characters recall may show, and the
    answer can stand just outside (#2224). The window is centred on the part of
    the piece recall would show, so nothing of that part is lost. ``None`` keeps
    the piece: it already shows the whole row, or it is not in the row as it
    stands (for example because the row holds the marks itself).
    """
    content, snippet = str(content or ""), str(snippet or "")
    shown = snippet[:_LCM_RECALL_SNIPPET_CHARS].replace(">>>", "").replace("<<<", "")
    if shown == content:
        return None
    shown = shown.strip(".<> \n")
    start = content.find(shown) if shown else -1
    if start < 0:
        return None
    return _lcm_recall_content_window(
        content, match_start=start, match_end=start + len(shown), char_cap=_LCM_RECALL_SNIPPET_CHARS,
    )["content"]


def _lcm_recall_event_time(stored: dict[str, Any] | None) -> dict[str, str]:
    """Return a message hit's event-time fields from its stored host observation.

    ``observed_at`` is the host/platform event time (stamped at insert from the
    host message timestamp, or backfilled later). ``messages.timestamp`` is LCM's
    own write time and is never shown as event time, so a row without
    ``observed_at`` yields no fields at all (#995).
    """
    if not stored:
        return {}
    observed_at = _normalize_observed_at(stored.get("observed_at"))
    if observed_at is None:
        return {}
    fields = {
        "event_time": datetime.fromtimestamp(observed_at, tz=timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
    }
    source = stored.get("observed_at_source")
    if source:
        fields["event_time_source"] = str(source)
    if stored.get("time_uncertain") == "carried":
        fields["time_uncertain"] = "carried"
    return fields


def _lcm_recall_stored_date(row: dict[str, Any], calendar: RollupCalendar = UTC_CALENDAR) -> dict[str, str]:
    """The day LCM stored a hit that shows no event date: an old value without any date reads as today's.

    It is a day of ``calendar``, as a plain date in ``time_from`` and ``time_to`` is.
    """
    stored = _normalize_observed_at(row.get("timestamp"))
    # Before 2000: an import takes any number as a time, and a machine without a clock starts in 1970.
    if stored is None or stored < 946_684_800 or any(key in row for key in recall_delivery._EVENT_TIME_KEYS):
        return {}
    try:
        return {"stored": calendar.day(stored).isoformat()}
    except OverflowError:  # The last hours of year 9999: east of UTC they have no date any more.
        return {}


def _lcm_recall_with_stored_dates(encoded: str, calendar: RollupCalendar = UTC_CALENDAR, *, ensure_ascii: bool) -> str:
    """Add the stored dates to a finished answer, best hit first, while it has room; no hit ever leaves for them."""
    response = json.loads(encoded)
    room = (_LCM_RECALL_RESPONSE_CHAR_CAP - len(encoded)) // len(', "stored": "2026-07-03"')
    for hit in response["hits"]:
        if room > 0 and (stored := _lcm_recall_stored_date(hit, calendar)):
            hit.update(stored)
            room -= 1
    return json.dumps(response, ensure_ascii=ensure_ascii)


def _lcm_recall_event_time_rows(
    engine: "LCMEngine", store_ids: list[int], *, deadline: float
) -> tuple[dict[int, dict[str, Any]], str | None]:
    """Read the rows that carry message hits' event time, inside the deadline.

    Returns ``(rows_by_id, unavailable_reason)``. The reason is ``"deadline"``
    when the request budget was already spent (no read is attempted) or ran out
    during or by the end of the read, and ``"read_error"`` for any other SQLite
    failure or a filesystem error opening the database; it is ``None`` after a
    successful read, including one that finds ``observed_at`` NULL. The field is
    optional, so the read gets a private read-only connection whose busy wait
    and statement run are bounded by the remaining budget, the idiom of
    ``_lcm_recall_summary_source_hits``; the shared store connection's 30 s busy
    timeout is never used and never changed. It selects only time metadata and
    carried relation IDs, never ``content`` or ``tool_calls``, and a read that ends
    past the deadline is dropped rather than returned late (#995).
    """
    if time.monotonic() >= deadline:
        return {}, "deadline"
    expired = [False]

    def interrupt_if_expired() -> int:
        if time.monotonic() >= deadline:
            expired[0] = True
            return 1
        return 0

    conn: sqlite3.Connection | None = None
    try:
        from .retrieval_core import _store_resolved_db_path

        db_path = Path(_store_resolved_db_path(engine._store)).resolve()
        conn = sqlite3.connect(
            f"{db_path.as_uri()}?mode=ro",
            uri=True,
            timeout=max(0.001, deadline - time.monotonic()),
        )
        conn.execute("PRAGMA query_only=ON")
        conn.set_progress_handler(interrupt_if_expired, 1000)
        placeholders = ",".join("?" for _ in store_ids)
        rows = conn.execute(
            "SELECT store_id, observed_at, observed_at_source FROM messages "
            f"WHERE store_id IN ({placeholders})",
            store_ids,
        ).fetchall()
        # The writer cannot mark an unstamped row, and recall shows no event
        # time for one. Avoid adding relation reads to that ordinary path.
        timed_ids = [int(sid) for sid, observed, _source in rows if observed is not None]
        carried_ids = (
            engine._store.get_carried_stamp_ids(timed_ids, connection=conn) if timed_ids else set()
        )
    except (sqlite3.Error, OSError) as exc:
        logger.debug("lcm_recall event_time read failed: %s", exc)
        if expired[0] or time.monotonic() >= deadline:
            return {}, "deadline"
        return {}, "read_error"
    finally:
        if conn is not None:
            conn.close()
    if time.monotonic() >= deadline:
        return {}, "deadline"
    return {
        int(store_id): {
            "observed_at": observed_at, "observed_at_source": source,
            **({"time_uncertain": "carried"} if int(store_id) in carried_ids else {}),
        }
        for store_id, observed_at, source in rows
    }, None


# Numeric observed_at values _normalize_observed_at accepts as they stand: > 0
# and before year 10000. SQL aggregates only these; every other stored form
# (ISO text, out-of-range numbers) comes back for Python normalization.
_OBSERVED_AT_SQL_SAFE = (
    "typeof(m.observed_at) IN ('integer', 'real') "
    "AND m.observed_at > 0 AND m.observed_at < 253402300800"
)


def _lcm_recall_summary_event_time_rows(
    engine: "LCMEngine", node_ids: list[int], *, deadline: float
) -> tuple[dict[int, dict[str, str]], str | None]:
    """Read each summary node's event-time span, inside the deadline.

    Returns ``({node_id: {"event_time_start", "event_time_end"}}, reason)``:
    the MIN/MAX host ``observed_at`` over ALL the node's source messages,
    walked through condensed nodes with no cap, in one statement for the whole
    batch. A span over any stamped source carrying a ``carried_stamp`` relation
    (the message path's ``time_uncertain: "carried"`` test) also gets
    ``time_uncertain: "carried"``. Write times (``messages.timestamp``, ``earliest_at``/``latest_at``,
    ``created_at``) are never used; a node with no stamped source is absent.
    ``reason`` follows ``_lcm_recall_event_time_rows``: ``"deadline"`` or
    ``"read_error"``, and then the mapping is empty (atomic), on the same
    private read-only connection bounded by the remaining budget.
    """
    if time.monotonic() >= deadline:
        return {}, "deadline"
    expired = [False]

    def interrupt_if_expired() -> int:
        if time.monotonic() >= deadline:
            expired[0] = True
            return 1
        return 0

    conn: sqlite3.Connection | None = None
    try:
        from .retrieval_core import _store_resolved_db_path

        db_path = Path(_store_resolved_db_path(engine._store)).resolve()
        conn = sqlite3.connect(
            f"{db_path.as_uri()}?mode=ro",
            uri=True,
            timeout=max(0.001, deadline - time.monotonic()),
        )
        conn.execute("PRAGMA query_only=ON")
        conn.set_progress_handler(interrupt_if_expired, 1000)
        # Stores predating the optional relation table have no carried markers
        # (the same fallback as MessageStore.get_carried_stamp_ids).
        relation = "message_relations" if conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='message_relations'"
        ).fetchone() else "(SELECT NULL AS store_id, NULL AS kind)"
        rows = conn.execute(
            f"""WITH RECURSIVE walk(root, source_type, source_id) AS (
                    SELECT n.node_id, n.source_type, CAST(j.value AS INTEGER)
                    FROM summary_nodes n, json_each(n.source_ids) j
                    WHERE n.node_id IN ({",".join("?" for _ in node_ids)})
                    UNION
                    SELECT walk.root, child.source_type, CAST(j.value AS INTEGER)
                    FROM walk JOIN summary_nodes child
                      ON walk.source_type = 'nodes' AND child.node_id = walk.source_id
                    JOIN json_each(child.source_ids) j
                )
                SELECT walk.root,
                       MIN(CASE WHEN {_OBSERVED_AT_SQL_SAFE} THEN m.observed_at END),
                       MAX(CASE WHEN {_OBSERVED_AT_SQL_SAFE} THEN m.observed_at END),
                       group_concat(CASE WHEN typeof(m.observed_at) IN ('text', 'integer', 'real')
                                         AND NOT ({_OBSERVED_AT_SQL_SAFE})
                                    THEN json_quote(m.observed_at) END, ','),
                       MAX(m.store_id IN (SELECT store_id FROM {relation} WHERE kind = 'carried_stamp'))
                FROM walk JOIN messages m
                  ON walk.source_type = 'messages' AND m.store_id = walk.source_id
                WHERE m.observed_at IS NOT NULL
                GROUP BY walk.root""",
            [int(node_id) for node_id in node_ids],
        ).fetchall()
    except (sqlite3.Error, OSError) as exc:
        logger.debug("lcm_recall summary event_time read failed: %s", exc)
        if expired[0] or time.monotonic() >= deadline:
            return {}, "deadline"
        return {}, "read_error"
    finally:
        if conn is not None:
            conn.close()
    if time.monotonic() >= deadline:
        return {}, "deadline"
    spans: dict[int, dict[str, str]] = {}
    for root, low, high, other, carried in rows:
        values = [low, high, *(json.loads(f"[{other}]") if other else [])]
        normalized = [v for v in map(_normalize_observed_at, values) if v is not None]
        if normalized:
            spans[int(root)] = {
                key: datetime.fromtimestamp(value, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                for key, value in (("event_time_start", min(normalized)),
                                   ("event_time_end", max(normalized)))
            }
            if carried:
                spans[int(root)]["time_uncertain"] = "carried"
    return spans, None


def _lcm_recall_answer_ready_content(
    engine: "LCMEngine",
    entries: list[dict[str, Any]],
    *,
    query: str,
    expanded_limit: int = _LCM_RECALL_ANSWER_READY_EXPANDED_HIT_LIMIT,
    rows_by_id: dict[int, dict[str, Any]] | None = None,
    fts_arm_index: int | None = None,
    char_cap: int = _LCM_RECALL_ANSWER_READY_CONTENT_CHARS,
) -> dict[tuple, dict[str, Any]]:
    """Hydrate selected exact refs with bounded reads and no retrieval search.

    ``rows_by_id`` lets a caller that has ALREADY read these rows hand them over
    instead of paying for a second read. Reference-strict selection verifies each
    candidate against its row before admitting it, so reusing that same snapshot
    also removes the window in which a row could vanish between the two reads and
    leave an admitted candidate unhydrated.
    """
    selected = entries[:expanded_limit]
    store_ids = [
        int(entry["hit"]["store_id"])
        for entry in selected
        if entry["hit"].get("kind") == "message_excerpt"
        and entry["hit"].get("store_id") is not None
    ]
    stored_by_id = (
        rows_by_id if rows_by_id is not None else engine._store.get_batch(store_ids)
    )
    hydrated: dict[tuple, dict[str, Any]] = {}

    for entry in selected:
        hit = entry["hit"]
        identity = _hit_identity(hit)
        if hit.get("kind") == "summary":
            raw_node_id = hit.get("node_id")
            if raw_node_id is None:
                continue
            node = engine._dag.get_node(int(raw_node_id))
            if node is None:
                continue
            content = node.summary or ""
            window = _lcm_recall_content_window(
                content,
                match_start=0,
                match_end=min(len(content), _LCM_RECALL_SNIPPET_CHARS),
                char_cap=char_cap,
            )
            hydrated[identity] = {
                **window,
                "content_source": "summary",
            }
            continue

        raw_store_id = hit.get("store_id")
        if raw_store_id is None:
            continue
        stored = stored_by_id.get(int(raw_store_id))
        if stored is None:
            continue
        content = str(stored.get("content") or "")
        span = hit.get("chunk_span") or {}
        if not span and len(content) > char_cap:
            # Short rows keep their legacy evidence_span and output bytes.
            # Emoji has no lexical hydration terms; use LIKE's verified span.
            for candidate in [hit, *entry.get("_alternates", [])]:
                excerpt = candidate.get("_like_excerpt")
                if not excerpt:
                    continue
                probe = {**candidate, **excerpt}
                probe["snippet"] = probe["snippet"][:_LCM_RECALL_SNIPPET_CHARS]
                like_span = _lcm_recall_verified_span(probe, stored)
                if like_span is not None:
                    span = {"char_start": like_span[0], "char_end": sum(like_span)}
                    break
        if not span and (hit.get("later_statement_of") is not None or
                         fts_arm_index is not None and fts_arm_index in entry.get("ranks", {})):
            # Fusion may retain a chunk preview; use the FTS representation of
            # this same row when it is available, before the literal fallback.
            for candidate in [hit, *entry.get("_alternates", [])]:
                match_span = _lcm_recall_fts_match_span(
                    candidate.get("_fts_snippet", candidate.get("snippet")), content,
                )
                if match_span is not None:
                    span = {"char_start": match_span[0], "char_end": match_span[1]}
                    break
        try:
            match_start = int(span["char_start"])
            match_end = int(span["char_end"])
        except (KeyError, TypeError, ValueError):
            match_start = _content_offset_for_query_match(content, query)
            match_end = match_start + min(
                max(1, len(query)), _LCM_RECALL_SNIPPET_CHARS
            )
            if fts_arm_index is not None and fts_arm_index in entry.get("ranks", {}):
                matches = [
                    match for term in recall_content_terms(query)
                    if (match := re.search(
                        r"(?<!\w)" + _RECALL_PHRASE_GAP.join(
                            "(?ai:" + re.escape(token) + ")" for token in term.strip('"').split()
                        ) + r"(?!\w)", content
                    )) is not None
                ]
                if matches:
                    match = min(matches, key=lambda match: match.start())
                    match_start, match_end = match.span()
        window = _lcm_recall_content_window(
            content,
            match_start=match_start,
            match_end=match_end,
            char_cap=char_cap,
        )
        hydrated[identity] = {
            **window,
            "content_source": "message",
            "role": stored.get("role"),
            "source": stored.get("source") or "",
            **_lcm_recall_event_time(stored),
        }
    return hydrated


def _lcm_recall_snippet_windows(
    engine: "LCMEngine", entries: list[dict[str, Any]], *, deadline: float,
    extra_entries: bool = False, **kwargs,
) -> tuple[dict[tuple, dict[str, Any]], str | None]:
    """Optional content read on a private connection, bounded by recall's budget."""
    if time.monotonic() >= deadline:
        return {}, "deadline"
    try:
        messages = [entry for entry in entries if entry["hit"].get("kind") == "message_excerpt"
                    and entry["hit"].get("store_id") is not None] if extra_entries else entries
        from .retrieval_core import _store_resolved_db_path

        db_path = _store_resolved_db_path(engine._store)
        with closing(sqlite3.connect(
            f"{db_path.as_uri()}?mode=ro", uri=True,
            timeout=max(0.001, deadline - time.monotonic()),
        )) if messages else nullcontext() as conn:
            if conn is not None:
                conn.execute("PRAGMA query_only=ON")
                conn.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
            ids = [int(entry["hit"]["store_id"]) for entry in messages]
            columns = "content, role, source" + (", observed_at, observed_at_source" if extra_entries else "")
            rows = conn.execute(
                "SELECT store_id, " + columns + " FROM messages WHERE store_id IN ("
                + ",".join("?" for _ in ids) + ")", ids,
            ).fetchall() if conn is not None else []
            rows_by_id = {row[0]: dict(zip(columns.split(", "), row[1:])) for row in rows}
            # An extra shows only event_time, so a carried (borrowed) stamp is
            # shown as no time rather than as the row's own.
            timed = [int(sid) for sid, row in rows_by_id.items() if row.get("observed_at") is not None]
            carried = (engine._store.get_carried_stamp_ids(timed, connection=conn)
                       if extra_entries and timed else set())
            for sid in carried:
                rows_by_id[sid]["observed_at"] = None
            content = _lcm_recall_answer_ready_content(engine, messages, rows_by_id=rows_by_id, **kwargs)
    except Exception as exc:  # noqa: BLE001 - optional read must never fail recall
        logger.warning("lcm_recall %s read failed: %s",
                       "extra entries" if extra_entries else "snippet window", type(exc).__name__)
        return {}, "deadline" if time.monotonic() >= deadline else "read_error"
    if extra_entries:
        for entry in entries:
            hit = entry["hit"]
            if _hit_identity(hit) not in content:
                snippet = hit.get("snippet") or ""
                content[_hit_identity(hit)] = _lcm_recall_content_window(
                    snippet, match_start=0, match_end=len(snippet), char_cap=300,
                )
    return ({}, "deadline") if time.monotonic() >= deadline else (content, None)


def _lcm_recall_bounded_reason(
    arm: str, scanned: int | None, total: int | None
) -> str:
    """Degraded-reasons text for a ``coverage='bounded'`` arm (SCAN-1).

    Names the arm and the scanned/total ratio so a caller can see that the arm
    scored only the most-recent slice of the corpus (older archived vectors were
    excluded by the recency-bounded candidate scan), rather than the truncation
    being silent.
    """
    if scanned is not None and total is not None:
        return (
            f"{arm} arm coverage bounded: scored the {scanned} most-recent of "
            f"{total} vectors (older vectors excluded)"
        )
    return (
        f"{arm} arm coverage bounded: scored only the most-recent slice of the "
        "corpus (older vectors excluded)"
    )


def _lcm_recall_approx_reason(arm: str) -> str:
    """Disclosure text for a ``coverage='full_approx'`` arm (FIX 2).

    The two-stage path reaches the WHOLE corpus but stage-1 Hamming keeps only
    the M=mult*k lowest-distance survivors before the exact rescore, so its top-k
    is an approximate (recall@M) result rather than the exact top-k the
    exact-scan 'full' coverage gives. Surfaced like 'bounded' so a caller can see
    the ranking is approximate rather than assuming exhaustive exactness.
    """
    return (
        f"{arm} arm coverage full_approx: whole corpus reached via the binary "
        "prescreen, but top-k is approximate (stage-1 keeps only the closest "
        "survivors before exact rescore)"
    )


class _RecallFtsHits(list):
    """Keep search details with this arm's rows, including an empty result."""
    fts_index = "plain"


def _lcm_recall_fts_arm(
    engine: "LCMEngine",
    query: str,
    *,
    candidate_limit: int,
    deadline: float,
    excluded_session_ids: set[str],
    time_from: float | None = None,
    time_to: float | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """FTS arm: raw messages across all eligible sessions."""
    # Emoji cannot reach MATCH: keep the raw query on the existing LIKE route.
    or_query = "" if contains_emoji(query) else build_recall_or_query(query)
    args = {
        "query": or_query or query,
        "_allow_operators": bool(or_query),
        "_stemmed": True,
        "sort": "relevance" if or_query or contains_emoji(query) else "recency",
        "mode": "recall",
        "session_scope": "all",
        "limit": candidate_limit,
        "_excluded_session_ids": excluded_session_ids,
    }
    if time_from is not None:
        args["time_from"] = time_from
    if time_to is not None:
        args["time_to"] = time_to
    payload = None
    if is_identifier_shaped_query(query):
        payload = _lcm_grep_full_text_with_deadline(
            {**args, "query": f'"{query}"', "_allow_operators": True, "sort": "relevance"},
            engine=engine,
            deadline=deadline,
            limit_cap=_LCM_GREP_HYBRID_CANDIDATE_CAP,
        )
        # A clean literal miss alone may broaden; errors keep their disclosure
        # and never spend the semantic reservation on a second full-text query.
        found = payload.get("results")  # an own answer that names the id is no hit
        if (not found or is_own_answer(found[0])) and "error" not in payload and not payload.get("message_search_error"):
            payload = None
    if payload is None:
        payload = _lcm_grep_full_text_with_deadline(
            args,
            engine=engine,
            deadline=deadline,
            limit_cap=_LCM_GREP_HYBRID_CANDIDATE_CAP,
        )
    if "error" in payload:
        return [], payload
    # Grep survives a message-search crash on its other stages, but THIS arm
    # consumes only the message rows -- a disclosed crash means the arm
    # produced nothing, which must surface as coverage 'none', never as an
    # 'ok' empty result indistinguishable from an empty corpus (#256).
    message_search_error = payload.get("message_search_error")
    if message_search_error:
        return [], {"error": f"full-text message search failed: {message_search_error}"}
    hits = _RecallFtsHits()
    hits.fts_index = payload.get("fts_index", "plain")
    hits.term_disclosure = {
        key: payload[key] for key in ("search_terms_skipped", "search_terms_note") if key in payload
    }
    for row in payload.get("results", []):
        store_id = row.get("store_id")
        if store_id is None:
            continue
        hit = {
            "kind": "message_excerpt",
            "store_id": store_id,
            "session_id": row.get("session_id"),
            "source": row.get("source") or "",
            "role": row.get("role"),
            "timestamp": row.get("timestamp") or 0,
            "content_offset": 0,
            "snippet": (row.get("snippet") or "")[:_LCM_RECALL_SNIPPET_CHARS],
            "_fts_snippet": row.get("snippet") or "",
            "from_current_session": bool(row.get("from_current_session")),
        }
        if "tool_name" in row:
            hit["tool_name"] = row["tool_name"]
        if "_like_excerpt" in row:
            hit["_like_excerpt"] = row["_like_excerpt"]
        if row.get("_filled_snippet"):
            hit["_filled_snippet"] = row["_filled_snippet"]
        # The 0 above only means that no place is known. In a row with a summary in front it would open the summary.
        hit["expand_hint"] = (f"lcm_expand(store_id={store_id})" if row.get("_summary_in_front")
                              else _lcm_recall_excerpt_expand_hint(hit))
        hits.append(hit)
    return hits, None


def _lcm_recall_scan_bounds(engine: "LCMEngine") -> dict[str, Any]:
    """Full-corpus scan settings shared by both vector arms.

    lcm_recall promises "all conversations, all time", so both arms scan the
    WHOLE corpus, row by row in ``recall_scan_rows``-sized batches where it
    cannot be read in larger pieces. The optional cap and
    latency budget default to 0 (no early stop); either one firing degrades the
    arm to ``coverage='bounded'``, which the caller already discloses.
    """
    return {
        "full_scan": True,
        "scan_max_rows": max(0, int(getattr(engine._config, "recall_scan_max_rows", 0))),
        "scan_budget_s": max(
            0.0, float(getattr(engine._config, "recall_scan_budget_s", 0.0))
        ),
    }


def _lcm_recall_summary_source_hits(
    engine: "LCMEngine",
    nodes: list[tuple[Any, float]],
    *,
    current: str | None,
    candidate_limit: int,
    lead_limit: int,
    deadline: float,
    time_from: float | None = None,
    time_to: float | None = None,
    reference_strict: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Carry summary-KNN relevance onto the nodes' SOURCE MESSAGES.

    Reference-strict delivery cannot hand out a summary, and simply dropping the
    hits would silently amputate the arm: RRF keys a summary by node and a
    message by store_id, so with rerank off (the default) removing summary
    entries after fusion leaves every message score and the whole order exactly
    as if the arm had never run -- a session reachable ONLY by summary KNN would
    contribute no evidence at all.

    So the arm emits ordinary ``message_excerpt`` candidates for the rows beneath
    each ranked node, in node-rank order. They are NOT the summary wearing a
    message's content: each is a real row with its own identity, its own verbatim
    excerpt and its own truthful ``content_offset``, fused by RRF against the FTS
    and chunk arms like any other candidate and competing on merit rather than
    inheriting the node's slot. The node handles come back separately as
    non-evidence leads.

    Bounded fan-out: within a node there is no per-message relevance signal (that
    is what the FTS and chunk arms are for), so a deterministic ``store_id``-
    ordered slice per node is taken and the arm stays inside its candidate
    budget. The purpose is to make the SESSION reachable with citable evidence,
    not to rank inside it.

    Bounded snippets use this same lineage lookup for their first source only.
    """
    bounded = time_from is not None or time_to is not None
    source_bounds = {"since": time_from, "until": time_to} if bounded else {}

    def require_remaining(stage: str) -> float:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"summary source expansion deadline exhausted before {stage}")
        return remaining

    require_remaining("database connection")
    from .retrieval_core import _store_resolved_db_path

    db_path = _store_resolved_db_path(engine._store)
    uri = f"{db_path.as_uri()}?mode=ro"
    conn: sqlite3.Connection | None = None
    expired = [False]

    def interrupt_if_expired() -> int:
        if time.monotonic() >= deadline:
            expired[0] = True
            return 1
        return 0

    try:
        conn = sqlite3.connect(
            uri,
            uri=True,
            timeout=max(0.001, require_remaining("database connection")),
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only=ON")
        conn.set_progress_handler(interrupt_if_expired, 1000)
        if bounded:
            conn.execute("BEGIN")
        read_io = RetrievalContext(engine._store, engine._dag).bind(conn, conn)
        read_store, read_dag = read_io.store, read_io.dag

        leads: list[dict[str, Any]] = []
        ordered_ids: list[int] = []
        seen: set[int] = set()
        for node, _score in nodes:
            require_remaining("lineage traversal")
            lead = None
            if len(leads) < max(0, lead_limit):
                lead = {
                    "node_id": node.node_id,
                    "session_id": node.session_id,
                    "from_current_session": bool(current)
                    and node.session_id == current,
                }
                hint = _lcm_recall_summary_expand_hint(lead)
                if hint:
                    lead["expand_hint"] = hint
                leads.append(lead)
            collect_hits = reference_strict and len(ordered_ids) < candidate_limit
            if not collect_hits and not (bounded and lead is not None):
                continue
            source_ids = read_dag.source_message_ids(
                node.node_id, limit=_LCM_RECALL_SUMMARY_SOURCE_PER_NODE if collect_hits else 1,
                **source_bounds,
            )
            if bounded and lead is not None and source_ids:
                lead["store_id"] = source_ids[0]
            if not collect_hits:
                continue
            for store_id in source_ids:
                if store_id in seen:
                    continue
                seen.add(store_id)
                ordered_ids.append(store_id)
        require_remaining("message hydration")

        hits: list[dict[str, Any]] = []
        rows = (
            read_store.get_batch(ordered_ids[:candidate_limit]) if ordered_ids else {}
        )
        copies = known_head_copies_in_rows(getattr(read_store, "connection", None), rows.values())
        for store_id in ordered_ids[:candidate_limit]:
            require_remaining("message shaping")
            row = rows.get(store_id)
            if row is None or store_id in copies:
                continue
            content = str(row.get("content") or "")
            if not content:
                continue
            session_id = row.get("session_id")
            hit = {
                "kind": "message_excerpt",
                "store_id": store_id,
                "session_id": session_id,
                "source": row.get("source") or "",
                "role": row.get("role"),
                "timestamp": row.get("timestamp") or 0,
                # The excerpt is the row's own prefix, so offset 0 is the truth
                # here rather than the fabricated default a consumer would guess.
                "content_offset": 0,
                "snippet": content[:_LCM_RECALL_SNIPPET_CHARS],
                "from_current_session": bool(current) and session_id == current,
            }
            hit["expand_hint"] = _lcm_recall_excerpt_expand_hint(hit)
            hits.append(hit)
        return hits, leads
    except sqlite3.OperationalError as exc:
        if expired[0] or time.monotonic() >= deadline:
            raise TimeoutError("summary source expansion deadline exhausted") from exc
        raise
    finally:
        if conn is not None:
            conn.close()


_recall_catchup_context: ContextVar[bool] = ContextVar("recall_catchup_context", default=False)
_LCM_RECALL_CATCHUP_MAX_SUFFIX_ROWS = 64


def _recall_catchup_reason(engine, provider, task: str) -> str | None:
    token = _recall_catchup_context.set(True)
    try:
        return _lcm_recall_catchup_reason(engine, provider, task)
    finally:
        _recall_catchup_context.reset(token)


def _lcm_recall_catchup_reason(engine, provider, task: str) -> str | None:
    """One keyed advisory read per identity, plus a bounded suffix check during recall."""
    suppress_catchup = False
    try:
        from .retrieval_core import _store_resolved_db_path

        db_path = _store_resolved_db_path(engine._store)
        conn = sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True, timeout=0.05)
        try:
            expected = getattr(provider, "identity_revision_suffix", "")
            held = conn.execute("SELECT provider FROM lcm_embedding_profile WHERE active=1 AND archived_at IS NULL "
                                "AND task IN ('summary', 'summary+prefix') LIMIT 1").fetchone()
            if (embedding_provider_id(provider.provider_id) == "fastembed" and held
                    and not getattr(engine._config, "embeddings_enabled_explicit", True)
                    and embedding_provider_id(str(held[0])) != "fastembed"):
                return f"store's profile belongs to {held[0]}"
            if embedding_provider_id(provider.provider_id) == "fastembed":
                active = conn.execute(
                    "SELECT model_name FROM lcm_embedding_profile WHERE active=1 AND archived_at IS NULL "
                    "AND replace(task, '+prefix', '')=? AND lower(provider)='fastembed' "
                    "ORDER BY registered_at DESC, identity_hash DESC LIMIT 1", (task,)).fetchone()
                if active and active[0] != str(provider.model_id).strip():
                    # An index that is no longer the active one gets no new rows, however complete it was.
                    return f"{task} semantic index belongs to the model {active[0]}"
            if (_lcm_embedding_profile_revision(conn, provider=provider.provider_id, model=provider.model_id, task=task, revision_suffix=None) is not None
                    and _lcm_embedding_profile_revision(conn, provider=provider.provider_id, model=provider.model_id, task=task, revision_suffix=expected) is None):
                return _EMBEDDING_PREFIX_STALE_REASON
            row = conn.execute(
                "SELECT value, key FROM metadata WHERE key = ? || ("
                "SELECT identity_hash FROM lcm_embedding_profile "
                "WHERE model_name=? AND provider=? AND replace(task, '+prefix', '')=? "
                "AND CASE WHEN instr(revision, '+prefix:') = 0 THEN '' ELSE substr(revision, instr(revision, '+prefix:')) END = ? "
                "ORDER BY (active=1 AND archived_at IS NULL) DESC, "
                "registered_at DESC, identity_hash DESC LIMIT 1)",
                (f"embedding_catchup:{task}:", str(provider.model_id).strip(),
                 str(provider.provider_id).strip().lower(), task, expected),
            ).fetchone()
            if row is None and embedding_provider_id(provider.provider_id) == "fastembed":
                return f"{task} semantic index catching up (coverage not certified; catch-up receipt missing)"
            record = json.loads(row[0]) if row else {}
            if record.get("remaining") or record.get("operator_retry"):
                record["operator_retry"] = 0
                if embedding_provider_id(provider.provider_id) != "fastembed":
                    from .command import _embedding_inflight_counts
                    _, record["operator_retry"] = _embedding_inflight_counts(conn, row[1].split(":", 2)[2])
            remaining = record.get("remaining", 0)
            scan_max = record.get("scan_max_store_id")
            pending = record.get("pending_at_scan")
            if (
                task == "chunk" and _recall_catchup_context.get() and remaining > 0
                and type(scan_max) is int and type(pending) is int and pending == 0
            ):
                try:
                    session = engine.current_session_id
                    if session and not _reader_any_session(engine):
                        # Count and classify only the first 65 rows beyond the scan.
                        current_turn_only = conn.execute(
                            "SELECT count(*) < :probe_limit "
                            "AND count(CASE WHEN session_id != :session THEN 1 END) = 0 "
                            "AND coalesce(max(CASE WHEN role = 'user' THEN store_id END) = min(store_id), 1) "
                            "FROM (SELECT store_id, session_id, role FROM messages "
                            "WHERE store_id > :scan_max ORDER BY store_id LIMIT :probe_limit) AS suffix",
                            {"scan_max": scan_max, "session": session,
                             "probe_limit": _LCM_RECALL_CATCHUP_MAX_SUFFIX_ROWS + 1},
                        ).fetchone()
                        if current_turn_only == (1,):
                            from .command import _chunk_current_profile

                            profile = _chunk_current_profile(conn)
                            if profile is not None and profile[0] == row[1].split(":", 2)[2]:
                                from .embedding_maintenance import _cloud_embedding_catchup_active
                                from .embedding_provider import _automatic_chunks_allowed

                                config = engine._config
                                suppress_catchup = (
                                    _cloud_embedding_catchup_active(config, lambda: conn)
                                    or _automatic_chunks_allowed(config)
                                )
                except Exception:
                    logger.debug("Could not check the current turn for embedding catch-up", exc_info=True)
        finally:
            conn.close()
        reasons = []
        if remaining > 0 and not suppress_catchup:
            detail = "" if isinstance(remaining, bool) else f" ({remaining} rows not yet embedded)"
            reasons.append(f"{task} semantic index catching up{detail}")
        if (operator_retry := record.get("operator_retry", 0)) > 0:
            corpus = "chunks" if task == "chunk" else "summary"
            reasons.append(f"{task} semantic index has {operator_retry} rows awaiting /lcm embed backfill --apply --retry-uncertain --corpus {corpus}")
        return "; ".join(reasons) or None
    except Exception:
        logger.debug("Could not read embedding catch-up state", exc_info=True)
        if embedding_provider_id(getattr(provider, "provider_id", "")) == "fastembed":
            return f"{task} semantic index catching up (coverage not certified; metadata unavailable)"
    return None


def _index_still_filling(reason: str) -> bool:
    """A certified backlog of the right index: its vectors are good, only the rest is missing."""
    return "semantic index catching up" in reason and "coverage not certified" not in reason


# Up to so many missing messages (and never more than are indexed) the usual order stands and the answer names no
# numbers: that is somebody's last turns, not a history.
_LCM_RECALL_INDEX_LAG_ROWS = 200


def _recall_index_reach(engine, deadline: float) -> tuple[int, int, int, int] | None:
    """Oldest and newest message of the finished part of the local message index, how many lie between them, and all.

    Counts on an index of ``messages``, so it stays fast in a big store. Tool results count like every other
    message. ``None`` when the last pass left no bounds, their proof is gone (a vector was deleted since), the read
    fails or the time is over: then recall keeps to words only.
    """
    from . import command

    try:
        with closing(command._embedding_read_connection(engine._store.db_path)) as conn:
            conn.execute(f"PRAGMA busy_timeout = {max(0, int((deadline - time.monotonic()) * 1000))}")
            conn.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
            low, high = command._proven_chunk_range(conn, command._chunk_current_profile(conn)["identity_hash"])
            reached, total = conn.execute(
                "SELECT COUNT(CASE WHEN store_id BETWEEN ? AND ? THEN 1 END), COUNT(*) FROM messages", (low, high),
            ).fetchone()
        return low, high, reached, total
    except Exception:
        logger.debug("Could not read how far the message index reaches", exc_info=True)
        return None


def _recall_vector_scan_cut(engine: "LCMEngine", knn_results) -> bool:
    if knn_results.coverage != "bounded":
        return False
    bounds = _lcm_recall_scan_bounds(engine)
    row_cap = bounds["scan_max_rows"]
    if knn_results.total is None:
        # A complete row-capped scan can lack a total if its count failed.
        return not (row_cap > 0 and knn_results.scanned == row_cap)
    # Only the unbounded ANN path can return a known total after interruption.
    # Requested scan bounds select exact search, which can finish with no hits.
    return not knn_results and not (row_cap or bounds["scan_budget_s"])


def _lcm_recall_summary_arm(
    engine: "LCMEngine",
    *,
    query_vector: list[float],
    provider: Any,
    candidate_limit: int,
    lead_limit: int,
    deadline: float,
    candidate_session_ids: list[str] | None,
    reference_strict: bool = False,
    time_from: float | None = None,
    time_to: float | None = None,
    timing: _RecallTiming | None = None,
) -> tuple[list[dict[str, Any]], str, int | None, int | None, list[dict[str, Any]], str | None]:
    """Summary KNN arm: embedded summaries across all eligible sessions."""
    with _deadline_worker_context(engine=engine):
        knn_results = _run_within_deadline(
            lambda: run_knn(
                engine,
                query_vector=query_vector,
                provider=provider,
                knn_limit=candidate_limit,
                deadline=deadline,
                since=time_from,
                until=time_to,
                conversation_ids=candidate_session_ids,
                source=None,
                vector_store_cls=_engine_vector_store_cls(engine),
                scan_rows=max(1, int(getattr(engine._config, "recall_scan_rows", 25_000))),
                **_lcm_recall_scan_bounds(engine),
            ),
            remaining_s=deadline - time.monotonic(),
            name="lcm-recall-summary-knn",
        )
    if timing is not None:
        timing.completed_vector_scans.add("summary")
        if _recall_vector_scan_cut(engine, knn_results):
            timing.vector_cut = True
            timing.cut_vector_scans.add("summary")
    coverage = knn_results.coverage
    ranked_rows = list(knn_results)
    if coverage == "none" or not ranked_rows:
        return [], coverage, knn_results.scanned, knn_results.total, [], getattr(knn_results, "reason", None)
    with _deadline_worker_context(engine=engine):
        nodes = _run_within_deadline(
            lambda: hydrate_semantic_nodes(
                engine,
                ranked_rows=ranked_rows,
                knn_limit=candidate_limit,
                deadline=deadline,
            ),
            remaining_s=deadline - time.monotonic(),
            name="lcm-recall-summary-hydrate",
        )
    current = engine.current_session_id
    bounded = time_from is not None or time_to is not None
    source_anchors = {}
    if reference_strict or bounded:
        source_hits, leads = _lcm_recall_summary_source_hits(
            engine,
            nodes,
            current=current,
            candidate_limit=candidate_limit,
            lead_limit=lead_limit if reference_strict else len(nodes),
            deadline=deadline,
            time_from=time_from,
            time_to=time_to,
            reference_strict=reference_strict,
        )
        if reference_strict:
            return source_hits, coverage, knn_results.scanned, knn_results.total, leads, None
        source_anchors = {lead["node_id"]: lead.get("store_id") for lead in leads}
    hits: list[dict[str, Any]] = []
    for node, _score in nodes:
        source_store_id = source_anchors.get(node.node_id) if bounded else (
            int(node.source_ids[0])
            if node.source_type == "messages" and node.source_ids
            else None
        )
        hit = {
            "kind": "summary",
            "node_id": node.node_id,
            "store_id": source_store_id,
            "session_id": node.session_id,
            "timestamp": node.latest_at or node.created_at or 0,
            "snippet": (node.summary or "")[:_LCM_RECALL_SNIPPET_CHARS],
            "_summary": node.summary or "",
            "from_current_session": bool(current) and node.session_id == current,
        }
        hit["expand_hint"] = _lcm_recall_summary_expand_hint(hit)
        hits.append(hit)
    return hits, coverage, knn_results.scanned, knn_results.total, [], None


def _lcm_recall_chunk_arm(
    engine: "LCMEngine",
    *,
    query_vector: list[float],
    provider: Any,
    candidate_limit: int,
    deadline: float,
    candidate_session_ids: list[str] | None,
    time_from: float | None = None,
    time_to: float | None = None,
    timing: _RecallTiming | None = None,
) -> tuple[list[dict[str, Any]], str, int | None, int | None]:
    """Chunk KNN arm: verbatim chunk vectors across all eligible sessions."""
    with _deadline_worker_context(engine=engine):
        knn_results = _run_within_deadline(
            lambda: run_chunk_knn(
                engine,
                query_vector=query_vector,
                provider=provider,
                knn_limit=candidate_limit,
                deadline=deadline,
                since=time_from,
                until=time_to,
                conversation_ids=candidate_session_ids,
                source=None,
                vector_store_cls=_engine_vector_store_cls(engine),
                scan_rows=max(1, int(getattr(engine._config, "recall_scan_rows", 25_000))),
                **_lcm_recall_scan_bounds(engine),
            ),
            remaining_s=deadline - time.monotonic(),
            name="lcm-recall-chunk-knn",
        )
    if timing is not None:
        timing.completed_vector_scans.add("chunk")
        if _recall_vector_scan_cut(engine, knn_results):
            timing.vector_cut = True
            timing.cut_vector_scans.add("chunk")
    coverage = knn_results.coverage
    ranked_rows = list(knn_results)
    if coverage == "none" or not ranked_rows:
        return [], coverage, knn_results.scanned, knn_results.total
    with _deadline_worker_context(engine=engine):
        raw_hits = _run_within_deadline(
            lambda: hydrate_chunk_hits(
                engine,
                ranked_rows=ranked_rows,
                knn_limit=candidate_limit,
                deadline=deadline,
                snippet_chars=_LCM_RECALL_SNIPPET_CHARS,
            ),
            remaining_s=deadline - time.monotonic(),
            name="lcm-recall-chunk-hydrate",
        )
    current = engine.current_session_id
    hits: list[dict[str, Any]] = []
    for hit, _score in raw_hits:
        hit["from_current_session"] = bool(current) and hit.get("session_id") == current
        hit["expand_hint"] = _lcm_recall_excerpt_expand_hint(hit)
        hits.append(hit)
    return hits, coverage, knn_results.scanned, knn_results.total


def _lcm_recall_rerank(
    provider: Any,
    query: str,
    ordered: list[dict[str, Any]],
    *,
    window: int,
    deadline: float,
    config: Any,
) -> tuple[list[dict[str, Any]], str, list[list[Any]]]:
    """Optionally REORDER the top ``window`` fused candidates in ONE API call.

    Default OFF. This is a pure rank-reorder WITHIN the window: the reranker's
    relevance scores decide the intra-window order but are never spliced onto the
    ``rrf_score``/``_final_score`` scale (the two live on incompatible scales, so a
    ~0-1 voyage score would otherwise dominate the ~0.05-max RRF score). Entries
    outside the window keep their incoming (post scope/recency prior) order.

    ``ordered`` MUST already carry the scope/recency prior so the window reflects
    the true top-N rather than the raw RRF order (RERANK-1). Any failure (no
    provider, non-voyage, network, deadline) skips silently back to the incoming
    order with a ``skipped: <reason>`` status. Privacy-policy failures remain
    loud, matching the cloud query-embedding path: a refused query, a policy
    revision mismatch and any dispatch-time validation failure raise (#370).

    One exception (#3122): when the residual detector refuses a candidate
    snippet's provider-bound copy, nothing is sent and the whole rerank is
    skipped with a ``skipped: privacy-withheld candidate`` status, keeping the
    incoming order. One refused candidate must not fail the whole recall.
    """
    if not bool(getattr(config, "rerank_enabled", False)):
        return ordered, "disabled", []
    if (
        provider is None
        or getattr(provider, "provider_id", "") != "voyage"
        or not hasattr(provider, "rerank")
    ):
        return ordered, "skipped: rerank requires the voyage provider", []
    head = ordered[:window]
    if not head:
        return ordered, "skipped: no candidates to rerank", []
    outbound_query = str(query)
    documents = [str(entry["hit"].get("snippet") or "") for entry in head]
    privacy_revision: str | None = None
    if embedding_provider_requires_privacy(
        str(getattr(provider, "provider_id", "") or "")
    ):
        # A refused query raises here, before any candidate is prepared.
        outbound_query, privacy_revision, _changed = protect_embedding_text(
            outbound_query, config
        )
        protected_documents: list[str] = []
        withheld = 0
        for document in documents:
            # Catch only the per-candidate residual refusal (#3122). A revision
            # mismatch raises the base class and stays loud (#370).
            try:
                protected_documents.append(
                    protect_embedding_text(
                        document, config, expected_revision=privacy_revision
                    )[0]
                )
            except EmbeddingPrivacyResidualRefused:
                withheld += 1
        if withheld:
            return (
                ordered,
                f"skipped: privacy-withheld candidate ({withheld} of {len(head)})",
                [],
            )
        documents = protected_documents

    def invoke() -> list[tuple[int, float]]:
        if privacy_revision is not None:
            validate_embedding_privacy_dispatch(
                [outbound_query, *documents],
                config,
                expected_revision=privacy_revision,
            )
        return provider.rerank(
            outbound_query,
            documents,
            top_k=len(documents),
            timeout=max(0.001, deadline - time.monotonic()),
            model=(
                str(getattr(config, "rerank_model", "") or "").strip()
                or "rerank-2.5-lite"
            ),
        )

    try:
        ranked = _run_within_deadline(
            invoke,
            remaining_s=deadline - time.monotonic(),
            name="lcm-recall-rerank",
        )
    except EmbeddingPrivacyPolicyError:
        raise
    except Exception as exc:  # noqa: BLE001 - any failure => skip rerank
        return ordered, f"skipped: {exc}", []
    if not ranked:
        return ordered, "skipped: empty rerank result", []

    rerank_margin = float(getattr(config, "rerank_margin", 0.0) or 0.0)
    if rerank_margin <= 0:
        # This is the historical rerank path. Keep it structurally unchanged for
        # rerank_margin == 0.0 so the default output ordering remains byte-identical.
        rerank_scores = [
            [int(index), head[index]["hit"].get("session_id"), float(relevance)]
            for index, relevance in ranked
            if 0 <= index < len(head)
        ]
        reordered: list[dict[str, Any]] = []
        seen: set[int] = set()
        for index, _relevance in ranked:
            if 0 <= index < len(head) and index not in seen:
                reordered.append(head[index])
                seen.add(index)
        for index, entry in enumerate(head):
            if index not in seen:
                reordered.append(entry)
        reordered.extend(ordered[window:])
        return reordered, "applied", rerank_scores

    # Keep score telemetry in provider order, before the positive-margin gate
    # changes the resulting candidate order. VoyageProvider already filters
    # invalid indices; the bounds check also keeps test doubles safe.
    valid_ranked = [
        (int(index), float(relevance))
        for index, relevance in ranked
        if 0 <= int(index) < len(head)
    ]
    rerank_scores = [
        [index, head[index]["hit"].get("session_id"), relevance]
        for index, relevance in valid_ranked
    ]

    # If the provider did not score the incoming incumbent, fail open rather
    # than guessing its relevance.
    incumbent_relevance = next(
        (relevance for index, relevance in valid_ranked if index == 0),
        None,
    )
    if incumbent_relevance is None:
        return ordered, "skipped: partial rerank result", rerank_scores
    challenger_index, challenger_relevance = max(
        valid_ranked,
        key=lambda item: (item[1], -item[0]),
    )
    if (
        challenger_index == 0
        or challenger_relevance - incumbent_relevance < rerank_margin
    ):
        reordered = [head[0]]
        seen = {0}
        for index, _relevance in valid_ranked:
            if index != 0 and index not in seen:
                reordered.append(head[index])
                seen.add(index)
        for index, entry in enumerate(head):
            if index not in seen:
                reordered.append(entry)
        reordered.extend(ordered[window:])
        return reordered, "applied: rank1-held", rerank_scores

    # The positive-margin override takes exactly the historical rerank order.
    reordered: list[dict[str, Any]] = []
    seen: set[int] = set()
    for index, _relevance in valid_ranked:
        if index not in seen:
            reordered.append(head[index])
            seen.add(index)
    for index, entry in enumerate(head):
        if index not in seen:
            reordered.append(entry)
    reordered.extend(ordered[window:])
    return reordered, "applied", rerank_scores


# Re-export for existing direct callers only. lcm_recall runs retrieval_core.place_fts_anchor, so patch that, not this name.
_lcm_recall_fts_anchor = place_fts_anchor


def _lcm_recall_preflight_scan_deadline(now: float, deadline: float) -> float:
    """Derive the corpus preflight's independent scan deadline.

    Bounded by a small absolute cap and a fraction of the remaining request
    budget, and never past the request deadline itself. A preflight that hits
    this bound returns False (fail-open), leaving the full remaining budget
    with the FTS arm instead of starving every arm at once.
    """
    remaining = max(0.0, deadline - now)
    return min(
        deadline,
        now
        + min(
            _LCM_RECALL_PREFLIGHT_MAX_BUDGET_S,
            max(0.001, remaining * _LCM_RECALL_PREFLIGHT_BUDGET_FRACTION),
        ),
    )


def _lcm_recall_has_usable_vector_corpus(
    engine: "LCMEngine",
    *,
    run_summary: bool,
    run_chunk: bool,
    provider_name: str,
    model_name: str,
    excluded_session_ids: set[str],
    deadline: float,
) -> bool:
    """Return whether a requested semantic arm has vectors for its selected profile.

    This read-only preflight mirrors ``VectorStore`` profile ordering and requires
    a live metadata+vector pair whose SOURCE ROW is still present -- the same
    liveness predicate the real scans apply (``summary_nodes`` for the summary
    arm, ``messages`` for the chunk arm). Merely configuring embeddings,
    registering an empty profile, or leaving orphaned vectors behind a
    best-effort purge therefore cannot shorten the only usable FTS fallback.
    Missing or partial optional schema fails closed without materializing
    feature tables.

    Session eligibility is part of the real scans' predicate too: the vector
    arms consume ``candidate_session_ids`` as a hard scope filter, so a corpus
    whose only live pairs sit in EXCLUDED sessions is not a semantic route for
    this request. Both source joins therefore carry the same exclusion
    predicate (``NOT IN`` over the request's exclusion set is equivalent to the
    whitelist for an existence probe: every source row's session is enumerated
    by the scope tables, so eligible == not excluded).
    """
    provider_name = str(provider_name or "").strip().lower()
    # Profiles use the resolved provider id, not the configured spelling.
    provider_name = embedding_provider_id(provider_name)
    model_name = str(model_name or "").strip()
    if not provider_name or not model_name or time.monotonic() >= deadline:
        return False
    privacy_revision = None
    if embedding_provider_requires_privacy(provider_name):
        try:
            privacy_revision = embedding_privacy_revision(engine._config)
        except EmbeddingPrivacyPolicyError:
            pass  # Preserve the preflight; query dispatch still raises (#367).
    revision_suffix = embedding_prefix_suffix(engine._config, provider_name)
    scan_deadline = _lcm_recall_preflight_scan_deadline(time.monotonic(), deadline)

    conn: sqlite3.Connection | None = None
    try:
        from .retrieval_core import _store_resolved_db_path

        db_path = _store_resolved_db_path(engine._store)
        remaining_s = max(0.001, scan_deadline - time.monotonic())
        conn = sqlite3.connect(
            f"{db_path.as_uri()}?mode=ro",
            uri=True,
            timeout=min(0.05, remaining_s),
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only=ON")
        conn.set_progress_handler(
            lambda: 1 if time.monotonic() >= scan_deadline else 0,
            1000,
        )

        def table_columns(table: str) -> set[str]:
            return {
                str(row[1])
                for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
            }

        exclusion_where = ""
        exclusion_params: tuple[str, ...] = ()
        if excluded_session_ids:
            exclusion_params = tuple(sorted(excluded_session_ids))
            placeholders = ",".join("?" for _ in exclusion_params)
            exclusion_where = f" AND src.session_id NOT IN ({placeholders})"

        def corpus_has_vectors(
            *,
            task: str,
            selected_model: str,
            meta_table: str,
            vector_table: str,
            id_column: str,
            source_join: str,
            source_where: str = "",
        ) -> bool:
            # The progress handler only fires every 1000 VM ops, so a probe
            # that starts after scan expiry could still slip through whole;
            # this check makes the scan budget binding regardless of handler
            # granularity.
            if time.monotonic() >= scan_deadline:
                return False
            if privacy_revision is not None and _lcm_embedding_profile_revision(
                conn, provider=provider_name, model=selected_model, task=task,
                revision_suffix=revision_suffix,
            ) != privacy_revision:
                return False
            profile = conn.execute(
                """
                SELECT identity_hash
                FROM lcm_embedding_profile
                WHERE model_name = ? AND provider = ? AND replace(task, '+prefix', '') = ?
                  AND CASE WHEN instr(revision, '+prefix:') = 0 THEN '' ELSE substr(revision, instr(revision, '+prefix:')) END = ?
                ORDER BY (active = 1 AND archived_at IS NULL) DESC,
                         registered_at DESC, identity_hash DESC
                LIMIT 1
                """,
                (selected_model, provider_name, task, revision_suffix),
            ).fetchone()
            if profile is None:
                return False
            identity_hash = str(profile["identity_hash"])
            row = conn.execute(
                f"""
                SELECT 1
                FROM {meta_table} m
                JOIN {vector_table} v
                  ON v.{id_column} = m.{id_column}
                 AND v.identity_hash = m.identity_hash
                {source_join}
                WHERE m.identity_hash = ? AND m.archived = 0{source_where}{exclusion_where}
                LIMIT 1
                """,
                (identity_hash, *exclusion_params),
            ).fetchone()
            return row is not None

        # A metadata+vector pair is NOT a usable corpus on its own: both real
        # scans INNER-join the source row, so a vector whose source is gone (or,
        # for summaries, suppressed) scores nothing. That state is reachable and
        # supported on both arms -- ``_purge_embeddings_for_nodes``
        # (engine.py:4116-4147) and ``_archive_chunks_for_messages``
        # (engine.py:4149-4183) both swallow failures on purpose, the former
        # precisely because "the summary_nodes join still keeps orphaned vectors
        # out of ranking". Without these joins such an orphan reports a semantic
        # route, cuts FTS to a quarter of the budget, and leaves the request with
        # no arm that can return anything. Authority for the predicates:
        # vector_store.py:1414 + 1892 with suppressed_at at 1395/1713/1872
        # (summary), vector_store.py:1839 + 2647 (chunk).
        if run_summary:
            # Legacy databases predate ``suppressed_at``; the real scan gates the
            # clause on the column existing, so this one does too.
            summary_where = (
                " AND src.suppressed_at IS NULL"
                if "suppressed_at" in table_columns("summary_nodes")
                else ""
            )
            if corpus_has_vectors(
                task="summary",
                selected_model=model_name,
                meta_table="lcm_embedding_meta",
                vector_table="lcm_embedding_vectors",
                id_column="embedded_id",
                source_join=(
                    "JOIN summary_nodes src "
                    "ON src.node_id = CAST(m.embedded_id AS INTEGER)"
                ),
                source_where=summary_where,
            ):
                return True
        if run_chunk and corpus_has_vectors(
            task="chunk",
            selected_model=default_chunk_model(provider_name, model_name),
            meta_table="lcm_chunk_meta",
            vector_table="lcm_chunk_vectors",
            id_column="chunk_id",
            source_join="JOIN messages src ON src.store_id = m.store_id",
        ):
            return True
        return False
    except (OSError, ValueError, sqlite3.Error):
        return False
    finally:
        if conn is not None:
            conn.close()


def default_semantic_cpu_limited(config) -> bool:
    """Only the local product default may adapt; explicit callers retain control."""
    return (bool(getattr(config, "embeddings_enabled", False))
            and not getattr(config, "embeddings_enabled_explicit", True)
            and embedding_provider_id(normalize_embedding_provider(getattr(config, "embedding_provider", ""))) == "fastembed"
            and effective_cpus() <= 2)


_LCM_RECALL_ADJACENT_SQL = (
    "SELECT store_id, session_id, conversation_id, role, source, tool_calls, tool_call_id, tool_name, content, "
    "timestamp, observed_at FROM messages WHERE {where} ORDER BY store_id LIMIT 1"
)


def _lcm_recall_next_row(conn, session_id: str, store_id: int) -> dict[str, Any] | None:
    """The next recallable row of ``session_id`` after ``store_id``."""
    where, args = ["session_id = ?", "store_id > ?"], [session_id, int(store_id)]

    def read():
        row = conn.execute(_LCM_RECALL_ADJACENT_SQL.format(where=" AND ".join(where)), args).fetchone()
        return dict(row) if row is not None else None

    row = read()
    if row is not None and _head_copy_candidate(row):
        copies = known_head_copy_ids(conn, session_id)
        if row["store_id"] in copies:
            exclude_head_copies(where, args, copies)
            return read()
    return row


def _lcm_recall_adjacent_reply(
    engine, ordered, source_rows, *, limit, deadline, excluded, allowed, read_next=None,
    time_window=None,
):
    """Atomically place up to three same-conversation replies; never write rows.

    A reply is the next stored row of the source's session when it comes from the
    other conversational role (user/assistant) and is not older than the source.
    Reads use a private read-only connection bounded by the recall deadline.
    """
    placed = list(ordered)
    pairs = []
    conn = None
    try:
        if time.monotonic() >= deadline:
            raise TimeoutError
        for rank, source in enumerate(ordered[:min(3, limit)]):
            hit = source["hit"]
            row = source_rows.get(hit.get("store_id"))
            if (hit.get("kind") == "summary" or hit.get("node_id") is not None
                    or row is None or row.get("role") not in ("user", "assistant")):
                continue
            if rank and not str(row.get("content") or "").strip().endswith("?"):
                continue
            session_id = row.get("session_id")
            if (not session_id or session_id in excluded
                    or (allowed is not None and session_id not in allowed)):
                continue
            if read_next is None:
                from .retrieval_core import _store_resolved_db_path

                uri = f"{_store_resolved_db_path(engine._store).as_uri()}?mode=ro"
                conn = sqlite3.connect(uri, uri=True, timeout=max(0.001, deadline - time.monotonic()))
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA query_only=ON")
                conn.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
                conn.execute("BEGIN")
                read_next = partial(_lcm_recall_next_row, conn)
            neighbour = read_next(session_id, int(hit["store_id"]))
            if time.monotonic() >= deadline:
                raise TimeoutError
            if neighbour is None:
                continue
            if time_window is not None and not recall_delivery._timestamp_in_window(
                recall_delivery._message_event_time(neighbour, enabled=engine._config.event_time_dates), time_window,
            ):
                continue
            content = str(neighbour.get("content") or "")
            sid = neighbour.get("session_id")
            source_seen = _normalize_observed_at(row.get("observed_at"))
            reply_seen = _normalize_observed_at(neighbour.get("observed_at"))
            if (sid != session_id
                    or (neighbour.get("conversation_id") or "") != (row.get("conversation_id") or "")
                    or neighbour.get("role") not in ("user", "assistant")
                    or neighbour.get("role") == row.get("role")
                    or neighbour.get("tool_calls") or not content.strip()
                    or neighbour.get("source") == _SUBAGENT_SOURCE
                    or (source_seen is not None and reply_seen is not None
                        and reply_seen < source_seen)):
                continue
            store_id = int(neighbour["store_id"])
            # Locate the source before moving anything: an earlier reply may have
            # moved it as a copy, so match its store_id among message entries.
            source_index = next((i for i, item in enumerate(placed)
                                 if item["hit"].get("kind") != "summary"
                                 and item["hit"].get("store_id") == hit["store_id"]), None)
            existing = next((i for i, entry in enumerate(placed)
                             if entry["hit"].get("kind") != "summary"
                             and (entry["hit"].get("store_id") == store_id
                                  or store_id in entry["hit"].get("duplicate_store_ids", []))), None)
            if source_index is None or existing == source_index:
                continue
            if existing is not None and existing < limit:
                continue
            if existing is not None:
                # A pool entry keeps its own scores, ranks and arms; it is only moved.
                entry = placed.pop(existing)
                entry = {**entry, "hit": dict(entry["hit"])}
                if existing < source_index:
                    source_index -= 1
            else:
                reply = {
                    "kind": "message_excerpt", "store_id": store_id,
                    "session_id": sid, "role": neighbour.get("role"),
                    "source": neighbour.get("source") or "",
                    "timestamp": neighbour.get("timestamp") or 0,
                    "content_offset": 0, "snippet": content[:_LCM_RECALL_SNIPPET_CHARS],
                    "from_current_session": sid == engine.current_session_id,
                }
                reply["expand_hint"] = _lcm_recall_excerpt_expand_hint(reply)
                # No arm ranks: the reply was not retrieved by any arm.
                entry = {"hit": reply, "rrf_score": source["rrf_score"],
                         "_final_score": source["_final_score"], "ranks": {}}
            entry["hit"]["adjacent_to"] = hit["store_id"]
            placed.insert(source_index + 1, entry)
            pairs.append({"store_id": store_id, "after_store_id": hit["store_id"]})
        if time.monotonic() >= deadline:
            raise TimeoutError
    except TimeoutError:
        return ordered, [], "deadline"
    except sqlite3.OperationalError as exc:
        if time.monotonic() >= deadline:
            return ordered, [], "deadline"
        return ordered, [], f"read_failed:{type(exc).__name__}"
    except Exception as exc:  # noqa: BLE001 - optional read must never fail recall
        return ordered, [], f"read_failed:{type(exc).__name__}"
    finally:
        if conn is not None:
            conn.close()
    # Every placed pair; delivery publishes those whose reply the final hits carry.
    return placed, pairs, None


def _lcm_recall_later_statements(engine, ordered, identity_rows, *, n, limit, query, seen_refs, fts_arm_index, deadline, excluded, allowed,
                               hydrate=None, rows_by_id=None, reference_strict=False, answer_ready_content=None,
                               delta_requested=False, fts_anchor_identity=None, time_window=None):
    """Place one later lexical match per source, atomically and read-only."""
    started, now = time.monotonic(), time.time()
    info = dict(requested=n, searched=0, found=0, delivered=0, ms=0, displaced=0)
    placed, tail = ordered[:limit], ordered[limit:]
    def replay_ids(hit):
        return {hit.get("store_id"), *hit.get("duplicate_store_ids", [])}
    seen = set().union(*(replay_ids(e["hit"]) for e in placed))
    sources = [entry for entry in placed[:limit] if entry["hit"].get("store_id") is not None
               and entry["hit"].get("kind") != "summary" and entry["hit"].get("node_id") is None
               and entry["hit"].get("adjacent_to") is None]
    def normalize(text):
        return " ".join(unicodedata.normalize("NFKC", str(text or "")).casefold().split())
    reason, children, child_rows, displaced, child_sources = None, [], {}, [], {}
    try:
        if time.monotonic() >= deadline:
            raise TimeoutError
        if any(s["hit"]["store_id"] not in identity_rows for s in sources):
            raise OSError
        for source in sources[:n]:
            hit = source["hit"]
            row = identity_rows.get(hit["store_id"], {})
            if not str(row.get("content") or "").strip():
                continue
            observed = _normalize_observed_at(row.get("observed_at"))
            source_time = observed or _normalize_observed_at(hit.get("timestamp"))
            if source_time is None:
                continue
            info["searched"] += 1
            candidates, error = _lcm_recall_fts_arm(
                engine, hit.get("_fts_snippet") or hit.get("snippet") or "",
                candidate_limit=10, deadline=deadline, excluded_session_ids=excluded,
                **(time_window or {}),
            )
            if error:
                raise TimeoutError if time.monotonic() >= deadline or error.get("timeout") else OSError
            candidates = [c for c in candidates if c["store_id"] not in seen
                          and c.get("session_id") not in excluded
                          and (allowed is None or c.get("session_id") in allowed)]
            rows, reason = _lcm_recall_event_time_rows(
                engine, [c["store_id"] for c in candidates], deadline=deadline,
            ) if candidates else ({}, None)
            if reason:
                raise TimeoutError if reason == "deadline" else OSError
            prior = [{"hit": {"store_id": sid}, "rrf_score": 0.0, "ranks": {}} for sid in seen if sid is not None]
            fresh = [{"hit": c, "rrf_score": 0.0, "ranks": {}} for c in candidates]
            texts = duplicate_identity_rows(engine, prior + fresh, deadline=deadline) if candidates else {}
            if any(c["store_id"] not in texts or c["store_id"] not in rows for c in candidates):
                raise OSError
            child_rows.update(texts)
            # Replay copies of a delivered or already chosen row join its group, never a second slot.
            candidates = [g["hit"] for g in collapse_duplicate_candidates(prior + fresh, texts)
                          if not replay_ids(g["hit"]) & seen]
            for candidate in candidates:
                candidate_observed = _normalize_observed_at(rows[candidate["store_id"]].get("observed_at"))
                if ((observed is None) != (candidate_observed is None)
                        or normalize(texts[candidate["store_id"]]["content"]) == normalize(row.get("content"))):
                    continue
                stamp = candidate_observed if observed is not None else _normalize_observed_at(candidate.get("timestamp"))
                if stamp is None or not source_time < stamp <= now:
                    continue
                store_id = candidate["store_id"]
                group = replay_ids(candidate)
                group |= set().union(*(replay_ids(e["hit"]) for e in tail if e["hit"].get("kind") != "summary" and group & replay_ids(e["hit"])))
                if group - {store_id}:
                    candidate = {**candidate, "duplicate_store_ids": sorted(group - {store_id})}
                children.append({"hit": {**candidate, "later_statement_of": hit["store_id"]},
                                 "rrf_score": source["rrf_score"], "_final_score": source["_final_score"], "ranks": {}})
                child_sources[_hit_identity(candidate)] = _hit_identity(hit)
                seen |= group
                info["found"] += 1
                break
        _annotate_subagent_lineage(engine, [child["hit"] for child in children])
        hydrated = hydrate(children, query=query, expanded_limit=len(children),
                           rows_by_id={**child_rows, **(rows_by_id or {})},
                           fts_arm_index=fts_arm_index) if hydrate and children else {}
        for child in children:
            hit = child["hit"]
            ref = recall_delivery._exact_ref(hit, hydrated.get(_hit_identity(hit)))
            source = next((e for e in placed if _hit_identity(e["hit"]) == child_sources[_hit_identity(hit)]), None)
            if source is None or ref in seen_refs or (reference_strict or delta_requested) and ref is None:
                continue
            if len(placed) >= limit:
                removable = next((e for e in reversed(placed)
                                  if e is not source and _hit_identity(e["hit"]) != fts_anchor_identity
                                  and not e["hit"].get("has_later_statements") and "later_statement_of" not in e["hit"]), None)
                if removable is None:
                    continue
                placed.remove(removable)
                displaced.insert(0, removable)
                info["displaced"] += 1
            index = placed.index(source)
            placed[index:index + 1] = [{**source, "hit": {**source["hit"], "has_later_statements": [hit["store_id"]]}}, child]
            tail = [e for e in tail if e["hit"].get("kind") == "summary" or not replay_ids(e["hit"]) & replay_ids(hit)]
        placed += displaced + tail
        if time.monotonic() >= deadline:
            raise TimeoutError
        if answer_ready_content is not None:
            answer_ready_content.update(hydrated)
    except Exception as exc:  # noqa: BLE001 - optional expansion never fails recall
        reason = "deadline" if isinstance(exc, TimeoutError) or time.monotonic() >= deadline else "read_error"
        placed, info["displaced"] = ordered, 0
    info["ms"] = round((time.monotonic() - started) * 1000, 3)
    return placed, info, reason


def _lcm_recall_session_hint(
    engine: "LCMEngine", hit: dict[str, Any], *, time_window: dict[str, float | None] | None = None,
) -> str | None:
    try:
        store_id = hit.get("store_id")
        if time_window is None and hit.get("node_id") is not None and (hit.get("kind") == "summary" or store_id is None):
            sources = engine._dag.source_message_ids(hit["node_id"], limit=1)
            store_id = sources[0] if sources else None
        row = engine._store.get(store_id) if store_id is not None else None
        if row and time_window is not None and not recall_delivery._timestamp_in_window(
            recall_delivery._message_event_time(row, enabled=engine._config.event_time_dates), time_window,
        ):
            return None
        session = row.get("session_id") if row else None
        return f"lcm_load_session(session_id={session!r}, anchor_store_id={store_id})" if session else None
    except Exception:  # Optional hints must not fail recall or suppress other hints.
        logger.debug("LCM session hint skipped", exc_info=True)
        return None


def _lcm_recall_session_floor(
    ordered: list[dict[str, Any]], limit: int, requested: int,
    *, protected_entry: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Promote missing sessions; retain every entry and score (#1213)."""
    result = list(ordered)
    pool = {entry["hit"].get("session_id") for entry in ordered} - {None, ""}
    target = min(requested, limit, len(pool))
    promoted = 0
    for candidate in ordered:
        sessions = [entry["hit"].get("session_id") for entry in result[:limit]]
        represented = set(sessions) - {None, ""}
        if len(represented) >= target:
            break
        sid = candidate["hit"].get("session_id")
        if not sid or sid in represented:
            continue
        seen = set()
        cut = None
        for i, session in enumerate(sessions):
            if result[i] is not protected_entry and (not session or session in seen):
                cut = i
            seen.add(session)
        if cut is None:
            break
        index = next(i for i, entry in enumerate(result) if entry is candidate)
        result.pop(index)
        displaced = result.pop(cut)
        result.insert(limit - 1, candidate)
        result.insert(limit, displaced)
        promoted += 1
    achieved = len({entry["hit"].get("session_id") for entry in result[:limit]} - {None, ""})
    return result, {"requested": requested, "achieved": achieved,
                    "promoted": promoted, "delivered": None}


class _RecallTiming:
    """Collect wall time without changing any retrieval budget or result."""

    def __init__(self) -> None:
        self.started = time.monotonic()
        self.stages: dict[str, float] = {}
        self.fusion_started: float | None = None
        self.timeout = False
        self.fts_capped = False
        self.fts_runs: list[str] = []
        self.vector_cut = False
        self.cut_vector_scans: set[str] = set()
        self.completed_vector_scans: set[str] = set()
        self.arms: list[str] = []

    def record_vector_interrupt(self, arm: str, exc: Exception, deadline: float) -> None:
        # The batch-read progress handler uses the request deadline. A shorter
        # scan budget is reported by the bounded KNN result instead.
        if (
            arm not in self.completed_vector_scans
            and isinstance(exc, sqlite3.OperationalError)
            and "interrupted" in str(exc).lower()
            and time.monotonic() >= deadline
        ):
            self.vector_cut = True

    def record(self, stage: str, started: float) -> None:
        self.stages[stage] = self.stages.get(stage, 0.0) + (time.monotonic() - started)

    @contextmanager
    def measure(self, stage: str):
        started = time.monotonic()
        try:
            yield
        finally:
            self.record(stage, started)

    def snapshot(self) -> dict[str, int]:
        now = time.monotonic()
        elapsed = {"total": int((now - self.started) * 1000)}
        elapsed.update((stage, int(seconds * 1000)) for stage, seconds in self.stages.items())
        if self.fusion_started is not None:
            elapsed["fusion"] = int((now - self.fusion_started) * 1000)
        return elapsed

    def for_answer(self, timeout: bool = False) -> dict[str, int] | None:
        self.timeout |= timeout
        if self.timeout or self.fts_capped or self.vector_cut:
            return self.snapshot()
        return None

    def log(self) -> None:
        fields = " ".join(f"{key}_ms={value}" for key, value in self.snapshot().items())
        logger.info("LCM recall timing: %s timeout=%s fts_capped=%s arms_run=%s fts_runs=%s",
                    fields, self.timeout, self.fts_capped, ",".join(self.arms),
                    ",".join(self.fts_runs) or "none")


# Not None exactly while the model's own lcm_recall runs: read by the timing line, the words-only RRF constant
# and the stored dates.
_recall_dispatch_timing: ContextVar[list[_RecallTiming] | None] = ContextVar(
    "recall_dispatch_timing", default=None,
)


@contextmanager
def _log_dispatched_recall_timing():
    timings: list[_RecallTiming] = []
    token = _recall_dispatch_timing.set(timings)
    try:
        yield
    finally:
        _recall_dispatch_timing.reset(token)
        if timings:
            try:
                timings[0].log()
            except Exception:
                # The same logging sink may also fail when reporting the error.
                with suppress(Exception):
                    logger.debug("LCM recall timing log failed", exc_info=True)


def lcm_recall(args: Dict[str, Any], **kwargs) -> str:
    """Search the agent's memory across all conversations by meaning.

    Fuses three arms over the whole local database — FTS raw messages, embedded
    summary KNN, and verbatim chunk KNN — with RRF, then applies a soft
    scope/recency prior and (optionally) a cross-encoder rerank. The running chat
    and its compression predecessors get a ranking boost; session exclusions are
    hard filters applied before fusion, as are optional time bounds.
    """
    timing = _RecallTiming()
    request_started = timing.started
    dispatch_timings = _recall_dispatch_timing.get()
    if dispatch_timings is not None and not dispatch_timings:
        dispatch_timings.append(timing)
    live_messages = kwargs.pop("live_messages", None)  # the list the model reads now, only from its own call
    engine = _require_engine(kwargs)
    if engine is None:
        return json.dumps({"error": "LCM engine not initialized"})

    query = _coerce_query_arg(args.get("query"))
    if not query:
        return json.dumps({"error": "No query provided"})

    time_from, time_to, time_zone, time_error = _parse_search_time_bounds(args, engine)
    if time_error:
        return json.dumps({"error": time_error})
    time_window = (
        {"time_from": time_from, "time_to": time_to}
        if time_from is not None or time_to is not None else None
    )

    excluded_session_ids, exclusions_error = _parse_retrieval_excluded_session_ids(
        args, engine.current_session_id
    )
    if exclusions_error:
        return json.dumps({"error": exclusions_error})

    parsed_limit = _parse_int_value(args.get("limit", _LCM_RECALL_DEFAULT_LIMIT), _LCM_RECALL_DEFAULT_LIMIT)
    if parsed_limit <= 0:
        return json.dumps({"error": "limit must be a positive integer"})
    requested_limit = parsed_limit
    limit = min(requested_limit, _LCM_RECALL_LIMIT_CAP)

    floor_default = max(0, min(10, _parse_int_value(getattr(engine._config, "recall_min_sessions", 0), 0)))
    floor_arg = kwargs.get("min_sessions", args.get("min_sessions"))
    try:
        min_sessions = (floor_default if isinstance(floor_arg, bool) or (
            isinstance(floor_arg, float) and not floor_arg.is_integer()) else
                        max(0, min(10, _parse_int_value(floor_arg, floor_default))))
    except OverflowError:
        min_sessions = floor_default

    scope_bias, scope_bias_error = _parse_optional_float(args.get("scope_bias"), "scope_bias")
    if scope_bias_error:
        return json.dumps({"error": scope_bias_error})
    if scope_bias is None:
        scope_bias = _LCM_RECALL_DEFAULT_SCOPE_BIAS
    scope_bias = max(0.0, min(1.0, float(scope_bias)))

    include = str(args.get("include") or "all").strip().lower()
    if include not in _LCM_RECALL_VALID_INCLUDE:
        return json.dumps({"error": "include must be one of: all, summaries, verbatim"})

    detail = str(args.get("detail") or "snippets").strip().lower()
    if detail not in _LCM_RECALL_VALID_DETAIL:
        return json.dumps({"error": "detail must be one of: snippets, answer_ready"})

    # Reference-strict delivery applies to the citation-bearing mode only: the
    # default 'snippets' response makes no source-span claim and carries no
    # hydration, so strictness there would drop evidence for no reference gain.
    reference_strict = detail == "answer_ready" and bool(
        getattr(engine._config, "recall_reference_strict", True)
    )

    raw_seen_refs = args.get("seen_refs")
    # An empty cursor starts an answer_ready delta; with any other detail it
    # means "not provided" (#1194).
    delta_requested = "seen_refs" in args and not (
        raw_seen_refs == [] and detail != "answer_ready"
    )
    if delta_requested and detail != "answer_ready":
        return json.dumps({"error": "seen_refs requires detail='answer_ready'"})
    if delta_requested and not isinstance(raw_seen_refs, list):
        return json.dumps({"error": "seen_refs must be an array"})
    if delta_requested and len(raw_seen_refs) > 100:
        return json.dumps({"error": "seen_refs accepts at most 100 refs"})
    seen_refs = {str(value) for value in (raw_seen_refs or [])}
    include_occurrence_time = bool(args.get("include_occurrence_time", False))
    if include_occurrence_time and detail != "answer_ready":
        return json.dumps({"error": "include_occurrence_time requires detail='answer_ready'"})

    # lcm_recall fans out three arms + fusion/hydration/rerank, so it uses its own
    # (larger) budget rather than lcm_grep's single-arm query deadline (sprint-opt-2).
    timeout_s = max(0.001, float(getattr(engine._config, "recall_query_timeout_s", 8.0)))
    deadline = request_started + timeout_s

    # Resolved under the deadline, not before it: this is DB work, and the
    # vector arms below consume its result as a hard scope filter.
    with timing.measure("scope"):
        candidate_session_ids, session_scope_timed_out = _retrieval_candidate_session_ids(
            engine, excluded_session_ids, deadline=deadline
        )

    candidate_limit = min(_LCM_GREP_HYBRID_CANDIDATE_CAP, max(50, limit * 4))
    if min_sessions:
        candidate_limit = min(_LCM_GREP_HYBRID_CANDIDATE_CAP, max(100, limit * 8))
    rerank_window = min(50, max(1, limit * 4))
    rerank_window_limit = int(getattr(engine._config, "rerank_window_limit", 0))
    if rerank_window_limit > 0:
        rerank_window = min(rerank_window, rerank_window_limit)

    embeddings_enabled = bool(getattr(engine._config, "embeddings_enabled", False))
    provider_override = str(kwargs.get("provider_override") or "").strip()
    cpu_limited = not provider_override and default_semantic_cpu_limited(engine._config)
    embeddings_enabled = embeddings_enabled and not cpu_limited
    # FTS runs for verbatim/all normally, but ALSO whenever embeddings are
    # disabled -- including for include='summaries', whose only vector arm is dead
    # in that state. Without this, include='summaries' + embeddings-off returns
    # zero hits instead of degrading to the full-text arm (F4-degrade-to-fts).
    run_fts = include in {"all", "verbatim"} or not embeddings_enabled
    run_summary = include in {"all", "summaries"}
    run_chunk = include in {"all", "verbatim"}
    selected_provider = provider_override or getattr(engine._config, "embedding_provider", "")
    local_fallback_reasons = []
    still_filling = False
    index_reach: tuple[int, int, int, int] | None = None
    if embeddings_enabled and embedding_provider_id(normalize_embedding_provider(selected_provider)) == "fastembed":
        with timing.measure("provider"):
            from .embedding_maintenance import local_model_state, start_local_model_prepare
            selected_config = copy.copy(engine._config)
            selected_config.embedding_provider = selected_provider
            selected = SimpleNamespace(provider_id="fastembed", model_id=effective_embedding_model(selected_provider, getattr(engine._config, "embedding_model", "")))
            local_fallback_reasons = [
                reason for task, active in (("summary", run_summary), ("chunk", run_chunk))
                if active and (reason := _recall_catchup_reason(engine, selected, task))
            ]
            probe, state = probe_provider_availability(selected_config), local_model_state(selected_config)
            if any(reason.startswith("store's profile belongs to ") for reason in local_fallback_reasons):
                pass  # Preserve the held-provider disclosure without an operator remedy.
            elif not probe.get("available"):
                local_fallback_reasons = ["local semantic recall unavailable; using full-text recall"]
            elif state is None:
                is_unloaded = getattr(engine, "_is_unloaded_or_closing", None)
                if callable(is_unloaded) and is_unloaded():
                    local_fallback_reasons = ["local semantic recall unavailable after unload; using full-text recall"]
                else:
                    from .retrieval_core import _store_resolved_db_path

                    start_local_model_prepare(_store_resolved_db_path(engine._store), selected_config)
                    local_fallback_reasons = ["local semantic recall preparing; using full-text recall"]
            elif state and state[0] != "present":
                local_fallback_reasons = [f"local semantic recall {state[0]}; using full-text recall"]
            run_fts = run_fts or bool(local_fallback_reasons)
            if run_chunk and local_fallback_reasons and all(map(_index_still_filling, local_fallback_reasons)):
                # The vectors that exist are used together with the word search. Each arm names the backlog itself.
                if any(reason.startswith("chunk ") for reason in local_fallback_reasons):
                    now = time.monotonic()
                    index_reach = _recall_index_reach(engine, now + (deadline - now) / 4)  # the words need the rest
                    still_filling = index_reach is not None
                else:
                    still_filling = True
                if still_filling:
                    local_fallback_reasons = []

    arm_hits: dict[str, list[dict[str, Any]]] = {}
    # Node handles from the summary arm. Reference-strict delivery routes summary
    # relevance through the source messages, so the nodes themselves are surfaced
    # here as non-evidence drill-down leads instead of as hits.
    summary_leads: list[dict[str, Any]] = []
    coverage: dict[str, Any] = {}
    degraded_reasons: list[str] = (["cpu_limited"] if cpu_limited else []) + local_fallback_reasons
    embedding_query_metrics: list[dict[str, Any]] = []
    timed_out = False
    fts_capped_expiry = False
    # Searches by meaning this store is not set up for, or that the provider
    # refused. Asking again cannot help, so they do not count as cut off;
    # ``degraded_reason`` names what is missing.
    not_set_up: set[str] = set()
    provider: Any = None

    def _has_usable_vector_corpus(provider_name: str, model_name: str) -> bool:
        with timing.measure("scope"):
            return _lcm_recall_has_usable_vector_corpus(
                engine, run_summary=run_summary, run_chunk=run_chunk,
                provider_name=provider_name, model_name=model_name,
                excluded_session_ids=excluded_session_ids, deadline=deadline,
            )

    served_fts_index = "plain"
    # -- FTS arm (the default-on value: works with embeddings disabled) --
    def _run_fts_arm(fallback: bool = False, *, optional_rerun: bool = False) -> None:
        nonlocal timed_out, served_fts_index, fts_capped_expiry
        fts_deadline = deadline
        if optional_rerun:
            start = time.monotonic()
            fts_deadline = min(deadline, start + (deadline - start) * _LCM_RECALL_EXACT_RERUN_TIME_SHARE)
        fts_sub_budget_applied = False
        configured_provider = provider_override or str(
            getattr(engine._config, "embedding_provider", "") or ""
        ).strip()
        configured_model = effective_embedding_model(configured_provider, getattr(engine._config, "embedding_model", ""))
        # The ordinary fallback keeps the full remaining budget (#887).
        semantic_available = (
            not fallback
            and embeddings_enabled
            and not local_fallback_reasons
            and not still_filling  # the word search still carries most of the answer: no smaller budget
            and (run_summary or run_chunk)
            # A timed-out scope resolution drops the vector arms (fail closed)
            # and an empty whitelist leaves them nothing eligible to return;
            # in both states FTS is the only arm that can produce hits, so the
            # sub-budget cap must not engage.
            and not session_scope_timed_out
            and candidate_session_ids != []
            and _has_usable_vector_corpus(configured_provider, configured_model)
        )
        if semantic_available:
            now = time.monotonic()
            remaining_s = max(0.0, deadline - now)
            fts_budget_s = min(
                remaining_s,
                max(0.001, remaining_s * _LCM_RECALL_FTS_MAX_BUDGET_FRACTION),
            )
            fts_deadline = now + fts_budget_s
            fts_sub_budget_applied = fts_deadline < deadline
        fts_started = time.monotonic()
        fts_raised_timeout = False
        try:
            hits, fts_error = _lcm_recall_fts_arm(
                engine,
                query,
                candidate_limit=candidate_limit,
                deadline=fts_deadline,
                excluded_session_ids=excluded_session_ids,
                **(time_window or {}),
            )
        except _WorkerCapacityError:
            hits, fts_error = [], {"_workers_busy": True}
        except TimeoutError as exc:
            fts_raised_timeout = True
            hits, fts_error = [], {"error": str(exc)}
        except Exception:
            timing.fts_runs.append("error")
            raise
        finally:
            timing.record("fts", fts_started)
        if fts_error is not None and fts_error.pop("_workers_busy", False):
            coverage["fts"] = "none"
            timing.fts_runs.append("busy")
            if fallback and fts_capped_expiry:
                degraded_reasons.append("full-text rerun skipped: workers busy")
            else:
                degraded_reasons.append("full-text arm skipped: workers busy")
            return
        if optional_rerun and fts_error is not None and fts_error.get("timeout"):
            coverage["fts"] = "none"
            timing.fts_runs.append("expired")
            degraded_reasons.append("full-text rerun expired")
            return
        if fallback and fts_capped_expiry:
            degraded_reasons.remove(_LCM_RECALL_FTS_CAPPED_REASON)
        if fts_error is not None:
            coverage["fts"] = "none"
            # Count a timeout as the deliberate cap only after the FTS
            # sub-deadline has passed and while the request still has time left.
            capped_expiry = (
                fts_sub_budget_applied
                and bool(fts_error.get("timeout"))
                and time.monotonic() >= fts_deadline
                and time.monotonic() < deadline
            )
            if capped_expiry:
                fts_capped_expiry = True
                timing.fts_capped = True
                timing.fts_runs.append("capped")
                degraded_reasons.append(_LCM_RECALL_FTS_CAPPED_REASON)
            else:
                timing.fts_runs.append("expired" if fts_raised_timeout or fts_error.get("timeout") else "error")
                degraded_reasons.append("full-text arm unavailable")
                if DAMAGED_STORE in str(fts_error.get("error")):
                    degraded_reasons.append(fts_error["error"])
                timed_out = timed_out or bool(fts_error.get("timeout"))
        else:
            timing.fts_runs.append("ok")
            served_fts_index = getattr(hits, "fts_index", "plain")
            arm_hits["fts"] = hits
            coverage["fts"] = "ok"
            coverage.update(getattr(hits, "term_disclosure", {}))

    if run_fts:
        _run_fts_arm()
    # Summaries-only recall falls back to full text when its semantic arm is
    # unavailable, provided the request still has time left.
    summary_fts_fallback = False

    # -- Vector arms. Local/same-model corpora share one query embedding;
    # Voyage's context chunk corpus resolves and embeds with its own model. --
    if run_summary or run_chunk:
        # Ordered before the empty-scope branch on purpose: a timed-out
        # enumeration also yields [], and must NOT be reported as the
        # 'full' coverage of a genuinely empty eligible scope.
        if session_scope_timed_out:
            timed_out = True
            degraded_reasons.append("session exclusion scope resolution timed out")
            if run_summary:
                coverage["summary"] = "none"
            if run_chunk:
                coverage["chunk"] = "none"
        elif candidate_session_ids == []:
            if run_summary:
                arm_hits["summary"] = []
                coverage["summary"] = "full"
            if run_chunk:
                arm_hits["chunk"] = []
                coverage["chunk"] = "full"
        elif not embeddings_enabled:
            if not cpu_limited:
                degraded_reasons.append("semantic retrieval is disabled")
            if run_summary:
                coverage["summary"] = "disabled"
            if run_chunk:
                coverage["chunk"] = "disabled"
        elif local_fallback_reasons:
            if run_summary:
                coverage["summary"] = "none"
            if run_chunk:
                coverage["chunk"] = "none"
        elif time.monotonic() >= deadline:
            timed_out = True
        else:
            query_vector: list[float] | None = None
            chunk_provider: Any = None
            chunk_query_vector: list[float] | None = None
            # Shared provider resolution belongs to the first requested
            # embedding stage, even when only chunks were requested.
            embedding_stage = "embed_summary" if run_summary else "embed_chunk"
            embedding_started = time.monotonic()
            try:
                with _deadline_worker_context(engine=engine):
                    provider = _run_within_deadline(
                        lambda: _resolve_recall_provider(
                            engine,
                            deadline=deadline,
                            provider_override=provider_override,
                        ),
                        remaining_s=deadline - time.monotonic(),
                        name="lcm-provider-resolution",
                    )
                if provider is None:
                    degraded_reasons.append("embedding provider is not configured")
                    not_set_up.update(("summary", "chunk"))
                    summary_fts_fallback = not run_fts and run_summary
                elif run_summary:
                    query_vector = _lcm_grep_embed_query(
                        provider,
                        query,
                        engine=engine,
                        task="summary",
                        remaining_s=deadline - time.monotonic(),
                    )
                    embedding_query_metrics.append(
                        _lcm_embedding_query_metric(provider)
                    )
            except EmbeddingIdentityStaleError as exc:
                not_set_up.add("summary")
                coverage["summary"] = "none"
                degraded_reasons.append(_EMBEDDING_PREFIX_STALE_REASON if str(exc) == _EMBEDDING_PREFIX_STALE_REASON else _EMBEDDING_IDENTITY_STALE_REASON)
                summary_fts_fallback = not run_fts and run_summary
            except EmbeddingPrivacyPolicyError:
                # Deterministic configuration error — never degrade (#367).
                raise
            except VoyageError as exc:
                provider = None
                if _meaning_search_not_possible(exc, engine._config, selected_provider):
                    not_set_up.update(("summary", "chunk"))
                degraded_reasons.append(f"query embedding failed: {exc}")
                summary_fts_fallback = not run_fts and run_summary
            except TimeoutError:
                provider = None
                timed_out = True
                summary_fts_fallback = not run_fts and run_summary
            except Exception as exc:  # noqa: BLE001 - degrade, never bare-error the whole tool
                provider = None
                if _meaning_search_not_possible(exc, engine._config, selected_provider):
                    not_set_up.update(("summary", "chunk"))
                degraded_reasons.append(f"embedding provider unavailable: {exc}")
                summary_fts_fallback = not run_fts and run_summary
            finally:
                timing.record(embedding_stage, embedding_started)
            if summary_fts_fallback and "fts" not in coverage and time.monotonic() < deadline:
                _run_fts_arm(fallback=True)

            if run_chunk and provider is not None:
                embedding_started = time.monotonic()
                try:
                    with _deadline_worker_context(engine=engine):
                        chunk_provider = _run_within_deadline(
                            lambda: _resolve_recall_chunk_provider(
                                engine, provider, deadline=deadline
                            ),
                            remaining_s=deadline - time.monotonic(),
                            name="lcm-chunk-provider-resolution",
                        )
                    if chunk_provider is None:
                        not_set_up.add("chunk")
                        degraded_reasons.append(
                            "chunk embedding provider is not configured"
                        )
                    elif (
                        query_vector is not None
                        and chunk_provider.provider_id == provider.provider_id
                        and chunk_provider.model_id == provider.model_id
                    ):
                        chunk_query_vector = _lcm_grep_embed_query(
                            chunk_provider, query, engine=engine, task="chunk",
                            remaining_s=deadline - time.monotonic(),
                            reuse_vector=query_vector,
                        )
                    else:
                        chunk_query_vector = _lcm_grep_embed_query(
                            chunk_provider,
                            query,
                            engine=engine,
                            task="chunk",
                            remaining_s=deadline - time.monotonic(),
                        )
                        embedding_query_metrics.append(
                            _lcm_embedding_query_metric(chunk_provider)
                        )
                except EmbeddingIdentityStaleError as exc:
                    not_set_up.add("chunk")
                    coverage["chunk"] = "none"
                    degraded_reasons.append(_EMBEDDING_PREFIX_STALE_REASON if str(exc) == _EMBEDDING_PREFIX_STALE_REASON else _EMBEDDING_IDENTITY_STALE_REASON)
                except EmbeddingPrivacyPolicyError:
                    # Deterministic configuration error — never degrade (#367).
                    raise
                except VoyageError as exc:
                    if _meaning_search_not_possible(exc, engine._config, selected_provider):
                        not_set_up.add("chunk")
                    degraded_reasons.append(f"chunk query embedding failed: {exc}")
                except TimeoutError:
                    timed_out = True
                except Exception as exc:  # noqa: BLE001
                    if _meaning_search_not_possible(exc, engine._config, selected_provider):
                        not_set_up.add("chunk")
                    degraded_reasons.append(
                        f"chunk embedding provider unavailable: {exc}"
                    )

                finally:
                    timing.record("embed_chunk", embedding_started)

            if query_vector is not None:
                if run_summary:
                    arm_started = time.monotonic()
                    reason = _recall_catchup_reason(engine, provider, "summary")
                    if reason:
                        degraded_reasons.append(reason)
                    try:
                        hits, cov, scanned, total, summary_leads, empty_reason = _lcm_recall_summary_arm(
                            engine,
                            query_vector=query_vector,
                            provider=provider,
                            candidate_limit=candidate_limit,
                            lead_limit=limit,
                            deadline=deadline,
                            candidate_session_ids=candidate_session_ids,
                            timing=timing,
                            reference_strict=reference_strict,
                            **(time_window or {}),
                        )
                        arm_hits["summary"] = hits
                        coverage["summary"] = cov
                        if cov == "none":
                            degraded_reasons.append("summary vectors are unavailable")
                        if cov == "none" or empty_reason == "no_summaries_in_scope":
                            summary_fts_fallback = not run_fts and run_summary
                        elif cov == "bounded":
                            degraded_reasons.append(
                                _lcm_recall_bounded_reason("summary", scanned, total)
                            )
                        elif cov == "full_approx":
                            degraded_reasons.append(
                                _lcm_recall_approx_reason("summary")
                            )
                    except TimeoutError:
                        timed_out = True
                        coverage["summary"] = "none"
                        summary_fts_fallback = not run_fts and run_summary
                    except EmbeddingIdentityStaleError as exc:
                        not_set_up.add("summary")
                        coverage["summary"] = "none"
                        degraded_reasons.append(_EMBEDDING_PREFIX_STALE_REASON if str(exc) == _EMBEDDING_PREFIX_STALE_REASON else _EMBEDDING_IDENTITY_STALE_REASON)
                        summary_fts_fallback = not run_fts and run_summary
                    except EmbeddingPrivacyPolicyError:
                        # Deterministic configuration error — never degrade (#367).
                        raise
                    except Exception as exc:  # noqa: BLE001
                        coverage["summary"] = "none"
                        timing.record_vector_interrupt("summary", exc, deadline)
                        degraded_reasons.append(f"summary arm failed: {exc}")
                        summary_fts_fallback = not run_fts and run_summary
                    finally:
                        timing.record("summary", arm_started)
            # Scan failures use the same fallback, without repeating an earlier FTS arm.
            if summary_fts_fallback and "fts" not in coverage and time.monotonic() < deadline:
                _run_fts_arm(fallback=True)
            if chunk_query_vector is not None:
                if run_chunk:
                    arm_started = time.monotonic()
                    reason = _recall_catchup_reason(engine, chunk_provider, "chunk")
                    if reason:
                        degraded_reasons.append(reason)
                    try:
                        hits, cov, scanned, total = _lcm_recall_chunk_arm(
                            engine,
                            query_vector=chunk_query_vector,
                            provider=chunk_provider,
                            candidate_limit=candidate_limit,
                            deadline=deadline,
                            candidate_session_ids=candidate_session_ids,
                            timing=timing,
                            **(time_window or {}),
                        )
                        arm_hits["chunk"] = hits
                        coverage["chunk"] = cov
                        if cov == "none":
                            degraded_reasons.append("chunk vectors are unavailable")
                        elif cov == "bounded":
                            degraded_reasons.append(
                                _lcm_recall_bounded_reason("chunk", scanned, total)
                            )
                        elif cov == "full_approx":
                            degraded_reasons.append(
                                _lcm_recall_approx_reason("chunk")
                            )
                    except TimeoutError:
                        timed_out = True
                        coverage["chunk"] = "none"
                    except EmbeddingIdentityStaleError as exc:
                        not_set_up.add("chunk")
                        coverage["chunk"] = "none"
                        degraded_reasons.append(_EMBEDDING_PREFIX_STALE_REASON if str(exc) == _EMBEDDING_PREFIX_STALE_REASON else _EMBEDDING_IDENTITY_STALE_REASON)
                    except EmbeddingPrivacyPolicyError:
                        # Deterministic configuration error — never degrade (#367).
                        raise
                    except Exception as exc:  # noqa: BLE001
                        coverage["chunk"] = "none"
                        timing.record_vector_interrupt("chunk", exc, deadline)
                        degraded_reasons.append(f"chunk arm failed: {exc}")
                    finally:
                        timing.record("chunk", arm_started)

    # -- Retry capped FTS once within the request deadline if the semantic arms
    # returned no hits (#265). With exact reruns enabled, identifier and quoted
    # queries can also retry with semantic hits in hand. Per-turn recall (proactive
    # recall and the pre-answer evidence hook) opts out of that extension so it
    # keeps the original per-turn behavior.
    # The optional rerun uses at most half the remaining time, so delivery keeps the rest.
    fts_rerun = (
        fts_capped_expiry
        and not arm_hits.get("summary")
        and not arm_hits.get("chunk")
        and time.monotonic() < deadline
    )
    exact_rerun = (
        fts_capped_expiry
        and not fts_rerun
        and kwargs.get("exact_rerun", True)
        and getattr(engine._config, "recall_exact_rerun_enabled", False)
        and (is_identifier_shaped_query(query) or bool(extract_quoted_phrases(query)))
        and time.monotonic() < deadline
    )
    if fts_rerun or exact_rerun:
        fts_rerun = True
        _run_fts_arm(fallback=True, optional_rerun=exact_rerun)

    # What each search did, not which reason it left: some cuts leave none. A
    # requested search counts as cut off unless it returned or could not start.
    by_meaning = embeddings_enabled and not local_fallback_reasons
    requested = {"fts": run_fts or "fts" in coverage, "summary": run_summary and by_meaning,
                 "chunk": run_chunk and by_meaning}
    incomplete = incomplete_sentence(
        [arm for arm in requested if coverage.get(arm) in {"ok", "full", "full_approx"}],
        [arm for arm, wanted in requested.items() if wanted and arm not in not_set_up
         and (arm not in arm_hits or arm in timing.cut_vector_scans)],
    )

    timing.fusion_started = time.monotonic()
    ordered, arm_order, arm_weights = fuse_candidates(
        arm_hits, getattr(engine._config, "recall_arm_weights", None),
        # Set only around the model's own call (engine.handle_tool_call): what LCM asks for itself keeps the 60.
        **({"words_only_k": _LCM_RECALL_WORDS_ONLY_RRF_K} if dispatch_timings is not None else {}),
    )
    timing.arms = arm_order
    timing.timeout = timed_out
    delivery_unit = kwargs.get("delivery_unit", getattr(engine._config, "recall_delivery_unit", "hits"))
    delivery_order = kwargs.get("delivery_order", getattr(engine._config, "recall_delivery_order", "score"))
    adjacent_reply = kwargs.get("adjacent_reply", getattr(engine._config, "recall_adjacent_reply", False))
    later_n = _recall_later_statements(kwargs.get("later_statements", getattr(engine._config, "recall_later_statements", 0)))
    copy_options = {}
    copy_filter = None
    folded_copies = False
    if (getattr(engine._config, "recall_hide_copies", "off") == "all"
            and kwargs.keys() == {"engine"} and not _reader_any_session(engine)):
        if (delivery_unit == "hits" and delivery_order == "score"
                and not (adjacent_reply or later_n or min_sessions or delta_requested)):
            from .retrieval_core import RecallCopyFamilies

            copy_options["copy_families"] = RecallCopyFamilies()
        else:
            copy_filter = {"mode": "all", "status": "skipped_delivery_mode"}
    identity_rows = duplicate_identity_rows(
        engine, ordered, deadline=deadline, **copy_options,
        **((time_window or {}) if copy_options else {}),
    )
    ordered = collapse_duplicate_candidates(ordered, identity_rows, **copy_options)
    if copy_options:
        families = copy_options["copy_families"]
        if families.canonical is None:
            copy_filter = {"mode": "all", "status": "skipped_marker_unavailable"}
        else:
            folded_copies = families.grouped > 0
            copy_filter = {"mode": "all", "status": "applied", "grouped": families.grouped}
    fts_arm_index = arm_order.index("fts") if "fts" in arm_order else None
    now = time.time()
    scope_session_ids = set(_recent._recent_conversation_scope_session_ids(engine))
    current_session = str(engine.current_session_id or "")
    # The bonus is for the running chat, also under the ids it had before a compaction, not for the chat before it.
    bonus_session_ids = {current_session} if current_session else set()
    try:
        if current_session:
            bonus_session_ids.update(_recent._snapshot_raw_sessions(engine._store.connection, [current_session], engine)[0])
    except Exception as exc:
        logger.debug("LCM read of the running chat's earlier parts failed: %s", exc)
    try:  # #1931: the current session's delegated subagents share its scope boost (only child hits need it)
        if any(entry.get("hit", {}).get("source") == _SUBAGENT_SOURCE for entry in ordered):
            descendants = engine._store.session_lineage_descendants(current_session)
            scope_session_ids.update(descendants)
            bonus_session_ids.update(descendants)
    except Exception as exc:
        logger.debug("LCM subagent scope read failed: %s", exc)
    fused = ordered
    window = rows_in_window(identity_rows, scope_session_ids, live_messages)
    # An own answer is only a copy, so it goes behind the messages of the window too.
    own = {store_id for hit in (entry["hit"] for entry in fused) if (store_id := hit.get("store_id")) is not None
           and is_own_answer(identity_rows.get(store_id, hit))}

    def _placed(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
        entries = apply_prior(
            entries, bonus_session_ids, now, scope_bias,
            recency_floor=kwargs.get("recency_floor", getattr(engine._config, "recall_recency_floor", 0.5)),
        )
        return window_rows_last(window_rows_last(entries, window), own)

    ordered = _placed(fused)
    # -- While the message index is being built, the page the word search alone would give stands (index_reach). --
    word_order: list[dict[str, Any]] = []
    history_missing = index_reach is not None and (
        index_reach[3] - index_reach[2] > min(_LCM_RECALL_INDEX_LAG_ROWS, index_reach[2]))
    if index_reach is not None and fts_arm_index is not None and len(arm_order) > 1 and arm_weights[fts_arm_index] > 0:
        k = _LCM_RECALL_WORDS_ONLY_RRF_K if dispatch_timings is not None else _LCM_RECALL_RRF_K
        word_order = _placed([{**entry, "rrf_score": arm_weights[fts_arm_index] / (k + entry["ranks"][fts_arm_index])}
                              for entry in fused if fts_arm_index in entry["ranks"]])
        if history_missing:
            chunk = arm_order.index("chunk") if "chunk" in arm_order else -1
            nearest = sorted((entry for entry in ordered if chunk in entry["ranks"] and arm_weights[chunk] > 0),
                             key=lambda entry: entry["ranks"][chunk])
            joined = {_hit_identity(entry["hit"]): entry for entry in ordered}
            ordered = words_then_meaning(word_order, window_rows_last(window_rows_last(nearest, window), own), ordered, limit)
            ordered = window_rows_last(window_rows_last(ordered, window), own)
            # word_order's copies carry the score of the words alone; proactive recall drops hits by their score.
            ordered = [joined[_hit_identity(entry["hit"])] for entry in ordered]
    # The #950 anchor is for a message the model does not have: it must not bring one of the window or an own answer back.
    behind = window | own
    anchor_hits = {
        **arm_hits, "fts": [hit for hit in arm_hits.get("fts", ()) if hit.get("store_id") not in behind],
    } if behind else arm_hits

    # -- Optional rerank stage (default OFF): a pure rank-REORDER within the top
    #    window of the post-prior order (no score splicing onto the RRF scale). --
    ordered, rerank_status, rerank_scores = _lcm_recall_rerank(
        provider, query, ordered, window=rerank_window, deadline=deadline, config=engine._config
    )

    # -- FTS anchor slot (#950), after rerank so rerank cannot undo it. Inert
    #    with a single arm, so FTS-only (embeddings-off) output is unchanged.
    #    Proactive recall passes ``fts_anchor=False`` (an internal keyword, not
    #    a tool argument): it filters hits by a score floor after the call, so
    #    an FTS-only anchor below that floor would displace an eligible hit. --
    # -- Optional adjacent replies (default OFF), before the FTS anchor so the
    #    #950 anchor guarantee still holds over the final window. --
    adjacent_pairs, adjacent_unavailable = [], None
    if delivery_unit != "session" and adjacent_reply:
        ordered, adjacent_pairs, adjacent_unavailable = _lcm_recall_adjacent_reply(
            engine, ordered, identity_rows, limit=limit, deadline=deadline,
            excluded=excluded_session_ids, allowed=candidate_session_ids,
            **({"time_window": time_window} if time_window else {}),
        )
    fts_anchor_info: dict[str, Any] | None = None
    if bool(kwargs.get("fts_anchor", True)) and bool(
        getattr(engine._config, "recall_fts_anchor", True)
    ) and not (word_order and history_missing):  # that page is the word search's own
        ordered, fts_anchor_info = place_fts_anchor(
            ordered, anchor_hits, arm_order, limit, arm_weights=arm_weights
        )
    # -- A few messages missing: the page a complete index gives, except that newest messages the words find stay on it,
    #    this chat's own on up to half of the places, those of other chats on up to a quarter.
    #    Proactive recall keeps out as with the anchor: it drops hits by their own score. --
    if word_order and not history_missing and kwargs.get("fts_anchor", True):
        # The best word hit keeps its place, whether #950 moved it or it stood on the page by itself.
        at = fts_anchor_index(ordered, anchor_hits, arm_order, limit, arm_weights) if fts_anchor_info is not None else None
        anchored = ordered[at] if at is not None and at < limit else None
        late = [entry for entry in word_order[:limit] if entry["hit"].get("node_id") is None
                and not index_reach[0] <= entry["hit"]["store_id"] <= index_reach[1]
                and entry["hit"]["store_id"] not in behind]
        mine = [entry for entry in late if entry["hit"].get("session_id") in scope_session_ids]
        others = [entry for entry in late if entry["hit"].get("session_id") not in scope_session_ids]
        ordered = keep_word_hits(ordered, mine[:(limit + 1) // 2] + others[:limit // 4], limit, anchor=anchored)
        if anchored is not None and fts_anchor_info["fired"]:
            fts_anchor_info["position"] = next(i for i, entry in enumerate(ordered, 1) if entry is anchored)
    # -- Best summary for the lowest other one; every message keeps its place, also the anchored one and those of the window.
    #    Proactive recall keeps out with the same internal keyword: it drops hits by their own score.
    #    Answer mode, the session floor, later statements and extra entries choose messages by what is already
    #    shown (a summary counts for its chat and its first source message), so there a swap could cost one. --
    extra_n = _recall_extra_entries(kwargs.get("extra_entries", getattr(engine._config, "recall_extra_entries", 0)))
    if (detail == "snippets" and delivery_unit == "hits" and not (min_sessions or later_n or extra_n)
            and kwargs.get("fts_anchor", True)):
        ordered = swap_in_best_summary(ordered, arm_hits, limit)
    anchor_index = (fts_anchor_info["position"] - 1 if fts_anchor_info["fired"] else
                    fts_anchor_index(ordered, anchor_hits, arm_order, limit, arm_weights)) if (later_n or min_sessions) and fts_anchor_info is not None else None
    protected_entry = ordered[anchor_index] if anchor_index is not None else None
    session_floor_info = None
    if min_sessions:
        ordered, session_floor_info = _lcm_recall_session_floor(
            ordered, limit, min_sessions, protected_entry=protected_entry)
        if fts_anchor_info is not None and fts_anchor_info["fired"]:
            fts_anchor_info["position"] = next(
                i for i, entry in enumerate(ordered, 1) if entry is protected_entry)
    place_later = partial(
        _lcm_recall_later_statements, engine, identity_rows=identity_rows, n=min(later_n, limit),
        deadline=deadline, excluded=excluded_session_ids, allowed=candidate_session_ids,
        query=query, fts_arm_index=fts_arm_index,
        fts_anchor_identity=_hit_identity(protected_entry["hit"]) if protected_entry is not None else None,
        **({"time_window": time_window} if time_window else {}),
    ) if later_n and delivery_unit != "session" else None

    _annotate_subagent_lineage(engine, [entry["hit"] for entry in ordered if isinstance(entry.get("hit"), dict)])
    # Only the model's own call follows config; internal callers pin it off.
    read_summary_event_time = (
        partial(_lcm_recall_summary_event_time_rows, engine)
        if kwargs.get("summary_event_time", getattr(engine._config, "recall_summary_event_time", False))
        else None
    )
    session_delivery = None
    if delivery_unit == "session":
        from .recall_session import deliver_session
        session_delivery = partial(
            deliver_session, engine=engine, deadline=deadline, excluded=excluded_session_ids,
            allowed=candidate_session_ids, seen_refs=seen_refs, delta_requested=delta_requested,
            event_time_fields=_lcm_recall_event_time,
            stored_date=partial(_lcm_recall_stored_date, calendar=engine_calendar(engine))
            if dispatch_timings is not None else None,
            occurrence=include_occurrence_time,
            summary_leads=summary_leads, elapsed_for_answer=timing.for_answer,
            **({"summary_event_time": read_summary_event_time} if read_summary_event_time else {}),
        )
    result = recall_delivery.deliver_recall(
        ordered,
        query=query,
        limit=limit,
        requested_limit=requested_limit,
        scope_bias=scope_bias,
        include=include,
        detail=detail,
        reference_strict=reference_strict,
        delta_requested=delta_requested,
        seen_refs=seen_refs,
        include_occurrence_time=include_occurrence_time,
        deadline=deadline,
        fts_arm_index=fts_arm_index,
        arm_order=arm_order,
        arm_weights=arm_weights,
        arm_hits=anchor_hits,  # read only to see whether the anchored hit was delivered
        coverage=coverage,
        served_fts_index=served_fts_index,
        rerank_status=rerank_status,
        rerank_scores=rerank_scores,
        embedding_query_metrics=embedding_query_metrics,
        degraded_reasons=degraded_reasons,
        timed_out=timed_out,
        elapsed_for_answer=timing.for_answer,
        fts_anchor_info=fts_anchor_info,
        session_floor_info=session_floor_info,
        fts_rerun=fts_rerun,
        summary_leads=summary_leads,
        session_hint=partial(
            _lcm_recall_session_hint, engine, **({"time_window": time_window} if time_window else {}),
        ) if kwargs.get("session_hints", getattr(engine._config, "recall_session_hints", False)) else None,
        guidance_v2=kwargs.get("recall_guidance", getattr(engine._config, "recall_guidance", "v1")) == "v2",
        limit_cap=_LCM_RECALL_LIMIT_CAP,
        snippet_chars=_LCM_RECALL_SNIPPET_CHARS,
        fill_snippets=kwargs.get("fill_snippets", True),
        response_char_cap=_LCM_RECALL_RESPONSE_CHAR_CAP,
        per_session_limit=_LCM_RECALL_ANSWER_READY_PER_SESSION_LIMIT,
        expanded_hit_limit=_LCM_RECALL_ANSWER_READY_EXPANDED_HIT_LIMIT,
        content_chars=_LCM_RECALL_ANSWER_READY_CONTENT_CHARS,
        strict_selector_factory=partial(_LcmRecallStrictSelector, engine=engine),
        hydrate=partial(_lcm_recall_answer_ready_content, engine),
        read_snippet_windows=partial(_lcm_recall_snippet_windows, engine),
        read_extra_entries=partial(_lcm_recall_snippet_windows, engine, extra_entries=True),
        read_event_time=partial(_lcm_recall_event_time_rows, engine),
        event_time_fields=_lcm_recall_event_time,
        read_occurrence_source=lambda store_id: (
            getattr(engine, "_session_occurrence_dates", {}) or {},
            engine._store.get(store_id),
        ),
        rerank_enabled=lambda: bool(getattr(engine._config, "rerank_enabled", False)),
        session_delivery=session_delivery,
        adjacent_reply=adjacent_pairs,
        adjacent_reply_unavailable=adjacent_unavailable,
        place_later=place_later,
        extra_entries=extra_n,
        snippet_window_hits=_recall_snippet_window_hits(
            kwargs.get("snippet_window_hits", getattr(engine._config, "recall_snippet_window_hits", 0)),
        ),
        delivery_order=delivery_order,
        **({"time_window": time_window} if time_window else {}),
        **({"time_zone": time_zone} if time_zone is not None else {}),
        **({"incomplete": incomplete} if incomplete else {}),
        **({"indexed": indexed_sentence(*index_reach[2:])} if index_reach and history_missing else {}),
        **({"read_summary_event_time": read_summary_event_time} if read_summary_event_time else {}),
    )
    if delivery_unit == "session":
        return result
    if copy_filter is not None:
        # A receipt alone must not change which hits or event fields fit the cap.
        response = json.loads(result)
        provenance = response["provenance"]
        provenance["copy_filter"] = copy_filter
        if folded_copies:
            # Preserve the grouped receipt's position immediately after ordering.
            keys = list(provenance)
            for key in keys[keys.index("ordering") + 1:-1]:
                provenance[key] = provenance.pop(key)
        encoded = json.dumps(response, ensure_ascii=detail == "snippets")
        result = encoded if len(encoded) <= _LCM_RECALL_RESPONSE_CHAR_CAP else result
    if dispatch_timings is not None:
        result = _lcm_recall_with_stored_dates(result, engine_calendar(engine), ensure_ascii=detail == "snippets")
    return result


def lcm_describe(args: Dict[str, Any], **kwargs) -> str:
    """Inspect a summary node's subtree or get session DAG overview."""
    return _expand_tools.lcm_describe(args, **kwargs)


def lcm_expand(args: Dict[str, Any], **kwargs) -> str:
    """Expand a summary node, externalized payload, or raw message to its content.

    Mode selection (exactly one is required):
    - ``externalized_ref``: open a stored payload; current session by default, pass ``session_id`` for another
    - ``store_id``: fetch a single raw message by store_id; works across sessions
    - ``node_id``: expand a summary node to its source content (explicit ``session_id`` required cross-session)

    ``session_id`` is valid with ``node_id`` or ``externalized_ref`` only.
    Omitting it preserves current-session lookup. Carried-over
    current-session nodes may reference raw source rows from the previous session.
    """
    return _expand_tools.lcm_expand(args, **kwargs)


def lcm_expand_query(args: Dict[str, Any], **kwargs) -> str:
    """Answer a question by expanding matching summaries or explicit node ids."""
    return _expand_query_tools.lcm_expand_query(args, **kwargs)


def _active_embedding_profile_exists(engine: "LCMEngine") -> bool:
    """Report whether the store holds an active summary embedding profile.

    Read-only and defensive: a missing table, an older schema, or any SQLite
    read problem answers ``False`` rather than raising, so a doctor run never
    fails because embeddings were never initialized on this database.
    """
    conn = getattr(getattr(engine, "_dag", None), "connection", None)
    if conn is None:
        return False
    try:
        row = conn.execute(
            """
            SELECT 1
            FROM lcm_embedding_profile
            WHERE active = 1 AND archived_at IS NULL AND task IN ('summary', 'summary+prefix')
            LIMIT 1
            """
        ).fetchone()
    except Exception:
        return False
    return row is not None


def _lcm_store_has_live_chunk_vectors(conn: sqlite3.Connection) -> bool:
    # Same joins as the recall preflight: a chunk counts only with its vector
    # and its source message.
    try:
        return conn.execute(
            """
            SELECT 1
            FROM lcm_chunk_meta m
            JOIN lcm_chunk_vectors v
              ON v.chunk_id = m.chunk_id AND v.identity_hash = m.identity_hash
            JOIN messages src ON src.store_id = m.store_id
            WHERE m.archived = 0
            LIMIT 1
            """
        ).fetchone() is not None
    except sqlite3.OperationalError as exc:
        if "no such table" not in str(exc):
            raise
        return False


def _kept_local_model(engine: "LCMEngine") -> str:
    """Why the store goes on with another local model than this process's, and what helps; empty when it does not."""
    from . import command
    from .embedding_maintenance import _other_local_model, local_model_was_active

    config = engine._config
    try:
        with closing(command._embedding_read_connection(engine._store.db_path)) as conn:
            other = _other_local_model(config, command._embedding_current_profile(conn), command._chunk_current_profile(conn))
    except Exception:  # noqa: BLE001 - the readiness line reports an unreadable store
        return ""
    if not other:
        return ""
    if not str(config.embedding_model or "").strip():
        # The model alone would switch search by meaning off: it never selects a provider.
        small = " and LCM_EMBEDDINGS_ENABLED=true (2 or fewer processors)" if default_semantic_cpu_limited(config) else ""
        return (f"the store's vectors are from the local model {other}, and this process names no model, so they stay and are "
                f"not used here; set LCM_EMBEDDING_PROVIDER=fastembed and LCM_EMBEDDING_MODEL={other}{small} to use them, or "
                "name another model there to index the store again with that one, then restart Hermes")
    if local_model_was_active(engine._store.db_path, config):
        return (f"the store's vectors are from the local model {other}, which another process set after this one had started "
                f"with {config.embedding_model}; set LCM_EMBEDDING_MODEL to the same model for every process on this store, "
                "then restart them")
    return ""  # the next background pass puts this process's model in its place


def _embedding_readiness(engine: "LCMEngine", probe: dict[str, Any]) -> str:
    """#1186 readiness: model present / preparing / unavailable(reason), and summary coverage."""
    from . import command
    from .embedding_maintenance import local_model_state

    state = local_model_state(engine._config)
    if state is not None and state[0] == "preparing":
        # Background preparation owns this window; a cached-only probe is expected to fail until it ends.
        model = "preparing"
    elif not probe.get("available"):
        model = f"unavailable({probe.get('detail')})"
    elif state is not None and state[0] == "unavailable":
        model = f"unavailable({state[1]})"
    else:
        model = "present" if state and state[0] == "present" else "preparing"
    try:
        conn = command._embedding_read_connection(engine._store.db_path)
        try:
            command._register_summary_has_text(conn)
            profile = command._embedding_current_profile(conn)
            wanted = effective_embedding_model(probe.get("provider", ""), probe.get("model") or getattr(engine._config, "embedding_model", ""))
            if profile is not None and not (embedding_provider_id(str(profile["provider"] or "")) == "fastembed"
                                            and str(profile["model_name"] or "") == wanted):
                profile = None  # another model's vectors are not coverage for the configured one
            vectors = "SELECT 1 WHERE 0" if profile is None else (
                "SELECT 1 FROM lcm_embedding_meta AS m WHERE m.embedded_id = CAST(n.node_id AS TEXT) "
                "AND m.embedded_kind = 'summary' AND m.identity_hash = :identity"
            )
            counts = command._embedding_inflight_counts(conn, profile["identity_hash"]) if profile is not None else (0, 0)
            eligible, embedded = conn.execute(
                f"SELECT COUNT(*), COALESCE(SUM(EXISTS ({vectors})), 0) FROM summary_nodes AS n "
                "WHERE n.depth = 0 AND lcm_summary_has_text(n.summary) = 1",
                {"identity": str(profile["identity_hash"]) if profile is not None else ""},
            ).fetchone()
        finally:
            conn.close()
        coverage = f"{embedded}/{eligible} summaries"
        coverage += "".join(f"; {label} {count}" for label, count in zip(("in flight", "uncertain"), counts) if count)
    except sqlite3.Error as exc:
        coverage = f"unavailable ({exc})"
    last, _ = command.incremental_embedding_state(engine._store.db_path)
    provider = SimpleNamespace(provider_id="fastembed", model_id=probe.get("model"), identity_revision_suffix="")
    chunks = _lcm_recall_catchup_reason(engine, provider, "chunk") or "caught up (coverage certified)"
    return f"model: {model}; coverage: {coverage}; chunks: {chunks}" + (f"; maintenance: {last[1]}" if last else "")


def _embedding_provider_health_check(engine: "LCMEngine") -> dict[str, Any]:
    """Return the ``embedding_provider_health`` lcm_doctor check (#672).

    Answers one operator question: *is the semantic retrieval I configured
    actually able to run?* `lcm_recall` already discloses ``degraded`` when the
    provider is missing, but nothing surfaced that state in `lcm_doctor`, so a
    provider that disappeared (e.g. the optional ``fastembed`` dependency
    dropped by a Hermes virtualenv rebuild) left semantic search silently
    degraded to full-text behind an all-`pass` doctor report.

    The probe is inert: configuration, import specs, and environment variables
    only. No model download, no network call, no provider warmup.
    """
    config = engine._config
    enabled = bool(getattr(config, "embeddings_enabled", False))
    profile_active = _active_embedding_profile_exists(engine)

    if not enabled:
        if profile_active:
            return {
                "check": "embedding_provider_health",
                "status": "warn",
                "detail": {
                    "embeddings_enabled": False,
                    "active_embedding_profile": True,
                    "available": False,
                    "reason": (
                        "embeddings are disabled (LCM_EMBEDDINGS_ENABLED=false) but this "
                        "database still has an active summary embedding profile; stored "
                        "vectors are no longer being maintained and will go stale"
                    ),
                },
            }
        return {
            "check": "embedding_provider_health",
            "status": "pass",
            "detail": "semantic embeddings are disabled (LCM_EMBEDDINGS_ENABLED=false)",
        }

    probe = probe_provider_availability(config)
    detail = {
        "embeddings_enabled": True,
        "active_embedding_profile": profile_active,
        "provider": probe.get("provider"),
        "model": probe.get("model"),
        "available": bool(probe.get("available")),
        "reachability_probed": bool(probe.get("probed")),
        "reason": probe.get("detail"),
    }
    override = str(getattr(config, "proactive_recall_provider", "") or "").strip()
    if (override.lower() not in {"", "fastembed", "fast-embed"}
            and not (config.embeddings_enabled_explicit and config._embeddings_enabled_supplied)):
        detail["proactive_recall_note"] = f"proactive override {override} is inert; set LCM_EMBEDDINGS_ENABLED=true to enable it"
    if embedding_provider_id(str(probe.get("provider") or "")) == "fastembed":
        detail["readiness"] = _embedding_readiness(engine, probe)
        held = _lcm_recall_catchup_reason(engine, SimpleNamespace(provider_id="fastembed", model_id=probe.get("model")), "summary")
        if held and held.startswith("store's profile belongs to "):
            detail["reason"] = (f"{held}; restore that provider's settings with LCM_EMBEDDINGS_ENABLED=true, "
                                "or switch to the local model with /lcm embed warmup")
            return {"check": "embedding_provider_health", "status": "warn", "detail": detail}
    cpu_limited = default_semantic_cpu_limited(config)
    if cpu_limited:
        detail.update(cpu_limited=True, effective_cpus=effective_cpus(), cpu_limit_reason=(
            f"semantic recall limited on this host ({effective_cpus():g} effective CPUs); full-text recall is active"))
    if "readiness" in detail and probe.get("available") and (kept := _kept_local_model(engine)):
        detail["reason"] = kept
        return {"check": "embedding_provider_health", "status": "warn", "detail": detail}
    readiness = str(detail.get("readiness", ""))
    if readiness.startswith("model: present;"):
        coverage = readiness.split("coverage: ", 1)[1].split(";", 1)[0].removesuffix(" summaries")
        chunks = readiness.split("; chunks: ", 1)[1].split("; maintenance:", 1)[0] if "; chunks: " in readiness else "unknown"
        detail["impact"] = f"Model ready; summaries {coverage}; chunks {chunks}"
    if "coverage: unavailable" in readiness:
        detail["reason"] = "embedding coverage could not be read"
        return {"check": "embedding_provider_health", "status": "warn", "detail": detail}
    if str(detail.get("readiness", "")).startswith("model: preparing;"):
        detail["informational"] = True
        detail["impact"] = (
            "Local semantic recall preparing; full-text recall is active; "
            "lcm_recall keeps answering from full text while the local model prepares in the background"
        )
        return {
            "check": "embedding_provider_health",
            "status": "warn",
            "detail": detail,
        }
    # An unavailable provider is the prerequisite blocker: warmup cannot succeed until it is fixed.
    if not probe.get("available") or str(detail.get("readiness", "")).startswith("model: unavailable("):
        if readiness.startswith("model: unavailable(") and probe.get("available"):
            detail["reason"] = readiness.split("unavailable(", 1)[1].split(");", 1)[0]
        detail["impact"] = (
            f"Local semantic recall unavailable ({detail['reason']}); full-text recall is active; "
            "lcm_recall reports degraded=true and "
            "lcm_grep mode=semantic falls back to full-text"
        )
        return {
            "check": "embedding_provider_health",
            "status": "warn",
            "detail": detail,
        }
    provider_id = str(probe.get("provider") or "")
    if embedding_provider_requires_privacy(provider_id):
        provider_id = embedding_provider_id(provider_id)
        try:
            current_revision = embedding_privacy_revision(config)
        except EmbeddingPrivacyPolicyError as exc:
            detail["reason"] = str(exc)
            return {
                "check": "embedding_provider_health",
                "status": "warn",
                "detail": detail,
            }
        model = str(probe.get("model") or "")
        from .retrieval_core import _store_resolved_db_path

        db_path = _store_resolved_db_path(engine._store)
        conn = sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True)
        try:
            stale_tasks = []
            if _lcm_embedding_profile_revision(
                conn, provider=provider_id, model=model, task="summary",
                revision_suffix=embedding_prefix_suffix(config, provider_id),
            ) != current_revision:
                stale_tasks.append("summary")
            # The chunk corpus is opt-in, so its identity matters only once the
            # store holds live chunk vectors (#888).
            if _lcm_store_has_live_chunk_vectors(conn) and _lcm_embedding_profile_revision(
                conn, provider=provider_id, model=default_chunk_model(provider_id, model),
                task="chunk", revision_suffix=embedding_prefix_suffix(config, provider_id),
            ) != current_revision:
                stale_tasks.append("chunk")
            prefix_stale = any(_lcm_embedding_profile_revision(conn, provider=provider_id, model=model if task == "summary" else default_chunk_model(provider_id, model), task=task, revision_suffix=None) == current_revision for task in stale_tasks)
            try:
                from . import command
                from .embedding_maintenance import (
                    _CLOUD_SETUP_DIFFERS,
                    _cloud_embedding_catchup_configured,
                    cloud_embedding_status,
                )

                if _cloud_embedding_catchup_configured(config):
                    conn.row_factory = sqlite3.Row
                    profiles = command._embedding_current_profile(conn), command._chunk_current_profile(conn)
                    cloud_status = cloud_embedding_status(config, db_path, conn, profiles)
                    if cloud_status:
                        # The slash doctor renders readiness separately from the legacy reason.
                        detail.update(cloud_setup=cloud_status, readiness=cloud_status)
                        if not stale_tasks and (
                            cloud_status.startswith("registration failed: ") or cloud_status == _CLOUD_SETUP_DIFFERS
                        ):
                            detail["reason"] = cloud_status
                            return {"check": "embedding_provider_health", "status": "warn", "detail": detail}
            except Exception:
                logger.debug("Cloud embedding doctor setup check failed", exc_info=True)
        finally:
            conn.close()
        if stale_tasks:
            corpus_option = ""
            consent_option = ""
            consent_note = ""
            if "chunk" in stale_tasks:
                from .embedding_provider import _is_local_embedding_provider

                corpus_option = " --corpus both" if "summary" in stale_tasks else " --corpus chunks"
                if not _is_local_embedding_provider(provider_id):
                    consent_option = " --confirm-raw-text"
                    consent_note = (
                        "; --confirm-raw-text acknowledges sending raw message text to the "
                        f"'{provider_id}' cloud embedding provider"
                    )
            remedy = f"/lcm embed warmup, then /lcm embed backfill{corpus_option} --apply{consent_option}"
            detail.update({
                "embedding_identity_stale": True,
                "stale_tasks": stale_tasks,
                "reason": (
                    "embedding_identity_stale: stored vectors use an older embedding privacy "
                    f"revision; run {remedy}{consent_note}"
                    "; repeat the backfill apply only while remaining is above 0 and each run lowers it, "
                    "but stop and inspect its warnings and details on status: partial, status: error, "
                    "status: failed, or if remaining stops falling"
                ),
                "impact": "lcm_recall skips the stale semantic arm until the profile is re-registered",
                "remedy": remedy,
            })
            if prefix_stale:
                detail["reason"] = _EMBEDDING_PREFIX_STALE_REASON
            return {
                "check": "embedding_provider_health",
                "status": "warn",
                "detail": detail,
            }
    detail["informational"] = cpu_limited or readiness.startswith("model: present;")
    if readiness.startswith("model: present;"):
        embedded, _, eligible = coverage.partition("/")
        if embedded.isdigit() and eligible.isdigit() and int(embedded) < int(eligible):
            from . import command
            from .command import _embedding_backfill_lease_ttl_s
            last, failures = command.incremental_embedding_state(engine._store.db_path)
            updated_at = last[0] if last else None
            # A persisted receipt survives a process restart; read only the
            # configured summary identity, never count another corpus here.
            conn = command._embedding_read_connection(engine._store.db_path)
            try:
                lease_row = conn.execute("SELECT value FROM metadata WHERE key=?", (command._EMBEDDING_BACKFILL_CLAIM_KEY,)).fetchone()
                try:
                    lease = json.loads(lease_row[0]) if lease_row else {}
                    live_lease = isinstance(lease, dict) and bool(lease.get("owner")) and time.time() - command._embedding_lease_heartbeat(lease_row[0]) < _embedding_backfill_lease_ttl_s()
                except (TypeError, ValueError):
                    live_lease = False
                profile = command._embedding_current_profile(conn)
                if (profile is not None and embedding_provider_id(profile["provider"]) == "fastembed"
                        and profile["model_name"] == effective_embedding_model("fastembed", probe.get("model"))):
                    row = conn.execute("SELECT value FROM metadata WHERE key=?", (
                        f"embedding_catchup:summary:{profile['identity_hash']}",)).fetchone()
                    if row:
                        try:
                            record = json.loads(row[0])
                            receipt_time = float(record["updated_at"])
                            if not math.isfinite(receipt_time):
                                raise ValueError("non-finite catch-up receipt time")
                            updated_at = None if record.get("remaining") == 0 and not record.get("operator_retry") else receipt_time
                        except (TypeError, ValueError, KeyError, OverflowError, RecursionError):
                            pass  # No usable receipt: retain the maintenance fallback.
            finally:
                conn.close()
            problem = f"failing (last catch-up attempt recorded an error: {last[1] if last else 'unknown'})" if failures else (
                "stalled (no recent catch-up progress)" if not live_lease and updated_at is not None and time.time() - updated_at > _embedding_backfill_lease_ttl_s() else "")
            if problem:
                detail.update(informational=False, reason=f"summary catch-up {problem}")
                return {"check": "embedding_provider_health", "status": "warn", "detail": detail}
    return {
        "check": "embedding_provider_health",
        "status": "warn" if cpu_limited else "pass",
        "detail": detail,
    }


def _summary_quality_stats(engine: "LCMEngine", session_id: str, *, known_empty: bool = False) -> dict[str, Any]:
    """Return read-only summary compression quality diagnostics for one session."""
    conn = engine._dag.connection
    if conn is None:
        raise RuntimeError("LCM DAG connection is not initialized")
    clause = ""
    params: tuple = (session_id,)
    if not known_empty and engine._dag.cover_note_stats(session_id)["nodes"]:
        clause = " AND substr(summary, 1, ?) != ?"
        params += (len(COVER_NOTE_PREFIX), COVER_NOTE_PREFIX)
    rows = conn.execute(
        f"""
        SELECT node_id, session_id, depth, token_count, source_token_count
        FROM summary_nodes
        WHERE session_id = ? AND source_token_count > 0{clause}
        ORDER BY
            CASE WHEN token_count <= 0 THEN 1 ELSE 0 END DESC,
            CASE WHEN token_count > 0
                 THEN CAST(source_token_count AS REAL) / token_count
                 ELSE source_token_count
            END DESC
        LIMIT 5
        """,
        params,
    ).fetchall()
    totals = conn.execute(
        f"""
        SELECT
            COUNT(*),
            COALESCE(SUM(source_token_count), 0),
            COALESCE(SUM(token_count), 0),
            SUM(CASE WHEN source_token_count >= 100000
                      AND token_count < 500 THEN 1 ELSE 0 END),
            SUM(CASE WHEN token_count > 0
                      AND CAST(source_token_count AS REAL) / token_count >= 400
                     THEN 1 ELSE 0 END)
        FROM summary_nodes
        WHERE session_id = ?{clause}
        """,
        params,
    ).fetchone()
    total_nodes = int(totals[0] or 0)
    total_source_tokens = int(totals[1] or 0)
    total_summary_tokens = int(totals[2] or 0)
    tiny_large_source_nodes = int(totals[3] or 0)
    extreme_ratio_nodes = int(totals[4] or 0)
    overall_ratio = (
        round(total_source_tokens / total_summary_tokens, 1)
        if total_summary_tokens > 0
        else 0.0
    )
    worst_nodes = []
    for node_id, session_id, depth, token_count, source_token_count in rows:
        ratio = (
            round(float(source_token_count) / float(token_count), 1)
            if token_count and token_count > 0
            else None
        )
        worst_nodes.append({
            "node_id": int(node_id),
            "session_id": session_id,
            "depth": int(depth),
            "source_token_count": int(source_token_count or 0),
            "token_count": int(token_count or 0),
            "compression_ratio": ratio,
        })
    return {
        "total_nodes": total_nodes,
        "session_id": session_id,
        "total_source_tokens": total_source_tokens,
        "total_summary_tokens": total_summary_tokens,
        "overall_compression_ratio": overall_ratio,
        "extreme_ratio_threshold": 400,
        "tiny_large_source_threshold": {
            "source_token_count_min": 100000,
            "token_count_max": 500,
        },
        "extreme_ratio_nodes": extreme_ratio_nodes,
        "tiny_large_source_nodes": tiny_large_source_nodes,
        "worst_nodes": worst_nodes,
        "recommendation": (
            "Inspect worst_nodes with lcm_expand; tiny summaries for very large sources often indicate degraded fallback summarization."
            if extreme_ratio_nodes or tiny_large_source_nodes
            else "summary compression ratios are within the diagnostic thresholds"
        ),
    }


def _inspect_top_level_json_string_fields_before_content(text: str) -> tuple[dict[str, str], bool]:
    return _externalized_top_level_fields_before_content(text)


def _read_externalized_payload_metadata_prefix(
    path: Path,
    *,
    max_read_bytes: int = _LCM_INSPECT_PAYLOAD_METADATA_READ_BYTES,
) -> tuple[str, bool, bool]:
    """Read bounded JSON metadata before the externalized payload body.

    Returns ``(prefix_text, content_string_seen, prefix_truncated)``. The content
    string body is intentionally not consumed; ``lcm_inspect`` reports bounded
    metadata only and leaves full JSON/body validation to explicit expansion.
    """
    return read_externalized_payload_metadata_prefix(
        path,
        max_read_bytes=max_read_bytes,
    )


def _validate_externalized_payload_json_tail(
    path: Path,
    metadata_prefix_text: str,
    *,
    max_tail_bytes: int = _LCM_GREP_EXTERNALIZED_DOCUMENT_TAIL_BYTES,
) -> dict[str, Any] | None:
    """Validate the closing JSON structure using only a bounded tail window."""
    metadata_prefix = metadata_prefix_text.encode("utf-8")
    try:
        file_size = path.stat().st_size
        tail_offset = max(len(metadata_prefix), file_size - max_tail_bytes)
        with path.open("rb") as handle:
            handle.seek(tail_offset)
            tail = handle.read(max_tail_bytes + 1)
    except OSError:
        return None
    if len(tail) > max_tail_bytes:
        return None

    for index, byte in enumerate(tail):
        if byte != ord('"'):
            continue
        backslashes = 0
        cursor = index - 1
        while cursor >= 0 and tail[cursor] == ord("\\"):
            backslashes += 1
            cursor -= 1
        if backslashes % 2:
            continue
        try:
            payload = json.loads((metadata_prefix + b'"' + tail[index + 1 :]).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict):
            return payload
    return None


def _inspect_externalized_payload_metadata(
    engine: "LCMEngine",
    ref: str,
    session_id: str,
    *,
    max_read_bytes: int = _LCM_INSPECT_PAYLOAD_METADATA_READ_BYTES,
    require_valid_document_tail: bool = False,
) -> dict[str, Any]:
    if not ref or Path(ref).name != ref:
        return {"readable": False, "error": "invalid_ref"}
    try:
        storage_dir = get_large_output_storage_dir(
            engine._config,
            hermes_home=engine._hermes_home,
            create=False,
        )
        path = storage_dir / ref
        if not path.exists():
            return {"readable": False, "error": "missing"}
        if not path.is_file():
            return {"readable": False, "error": "not_a_file"}
        metadata_prefix_text, content_key_seen, prefix_truncated = _read_externalized_payload_metadata_prefix(
            path,
            max_read_bytes=max_read_bytes,
        )
    except FileNotFoundError:
        return {"readable": False, "error": "missing"}
    except (OSError, ValueError) as exc:
        return {"readable": False, "error": str(exc)}

    metadata_fields, _content_key_seen = _inspect_top_level_json_string_fields_before_content(metadata_prefix_text)
    payload_session_id = metadata_fields.get("session_id", "")
    if payload_session_id and payload_session_id != session_id:
        return {"readable": False, "error": "session_mismatch"}
    if not payload_session_id:
        return {"readable": False, "error": "session_metadata_unavailable"}
    if not content_key_seen:
        error = "metadata_prefix_truncated" if prefix_truncated else "invalid_payload"
        return {"readable": False, "error": error}

    if require_valid_document_tail:
        full_payload = _validate_externalized_payload_json_tail(path, metadata_prefix_text)
        if full_payload is None:
            return {"readable": False, "error": "invalid_payload"}
        if (full_payload.get("session_id") or "") != session_id:
            return {"readable": False, "error": "session_mismatch"}

    try:
        stat = path.stat()
    except FileNotFoundError:
        return {"readable": False, "error": "missing"}
    except OSError as exc:
        return {"readable": False, "error": str(exc)}

    metadata: dict[str, Any] = {
        "readable": True,
        "file_size_bytes": stat.st_size,
        "modified_at": stat.st_mtime,
        "payload_validation": "document_tail" if require_valid_document_tail else "metadata_prefix",
    }
    if payload_session_id:
        metadata["payload_session_id"] = payload_session_id
    return metadata


# Dispatch resolves this name at call time, so patching it changes behavior (rule 6).
lcm_inspect = _inspect_tools.lcm_inspect


_LCM_STATUS_EMBEDDING_ESTIMATE_TIMEOUT_S = 0.5


def _lcm_status_embeddings(engine) -> dict[str, Any]:
    from . import command
    from .command_status import _embedding_backlog_label, held_chunks_note, local_index_note

    enabled = bool(getattr(engine._config, "embeddings_enabled", False))
    result: dict[str, Any] = {"enabled": enabled}
    if not enabled:
        return result

    policy = command.normalize_content_policy(getattr(
        engine._config, "embedding_content_policy", "conversational"
    ))
    profiles = (("summary", command._embedding_current_profile), ("chunk", command._chunk_current_profile))
    try:
        conn = command._embedding_read_connection(engine._store.db_path)
    except sqlite3.Error:
        result.update((task, {"behind": "unknown"}) for task, _ in profiles)
        return result

    with closing(conn):
        for task, current_profile in profiles:
            try:
                profile = current_profile(conn)
            except Exception:  # noqa: BLE001 - isolate an unreadable profile
                result[task] = {"behind": "unknown"}
                continue
            if profile is None:
                continue
            identity = str(profile["identity_hash"])
            catchup = None
            catchup_read_failed = False
            try:
                row = conn.execute(
                    "SELECT value FROM metadata WHERE key = ?", (f"embedding_catchup:{task}:{identity}",)
                ).fetchone()
                if row is not None:
                    record = json.loads(row[0])
                    if not isinstance(record, dict):
                        raise ValueError("catch-up record must be an object")
                    remaining = record.get("remaining")
                    retry = record.get("operator_retry", 0)
                    if not isinstance(remaining, int) or remaining < 0 or type(retry) is not int or retry < 0:
                        raise ValueError("invalid catch-up counters")
                    updated = record.get("updated_at")
                    if updated is not None and (type(updated) not in (int, float) or not math.isfinite(updated)):
                        raise ValueError("invalid catch-up timestamp")
                    catchup = {
                        "remaining": remaining,
                        "operator_retry": retry,
                        "updated_at": datetime.fromtimestamp(updated, tz=timezone.utc).isoformat()
                        if updated is not None else None,
                    }
            except sqlite3.Error:
                catchup_read_failed = True
            except (ValueError, TypeError, OverflowError, OSError):
                pass
            behind = "unknown"
            if not catchup_read_failed:
                deadline = time.monotonic() + _LCM_STATUS_EMBEDDING_ESTIMATE_TIMEOUT_S
                conn.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
                try:
                    pending = (command._chunk_backlog_estimate(conn, identity, policy) if task == "chunk"
                               else command._embedding_pending_rows(conn, identity, 0)[0])
                    label = _embedding_backlog_label(conn, identity, pending, strict=True)
                    if time.monotonic() < deadline:
                        behind = label
                except Exception:  # noqa: BLE001 - the estimate is advisory
                    pass
                finally:
                    conn.set_progress_handler(None, 0)
            result[task] = {
                "provider": profile["provider"], "model": profile["model_name"],
                "catchup": catchup, "behind": behind,
            }
        try:
            if note := local_index_note(engine, conn, command._chunk_current_profile(conn)):
                result["local_index"] = note
        except Exception:  # noqa: BLE001 - the note is advisory
            logger.debug("Local embedding index note failed", exc_info=True)
        try:
            if note := held_chunks_note(engine, conn, command._chunk_current_profile(conn)):
                result["held_chunks"] = note
        except Exception:  # noqa: BLE001 - the note is advisory
            logger.debug("Held embedding chunk note failed", exc_info=True)
    return result


def _lcm_status_config(engine) -> dict[str, Any]:
    return {
        "fresh_tail_count": engine._config.fresh_tail_count,
        "fresh_tail_max_tokens": engine._config.fresh_tail_max_tokens,
        "leaf_chunk_tokens": engine._config.leaf_chunk_tokens,
        "recall_delivery_unit": getattr(engine._config, "recall_delivery_unit", "hits"),
        "leaf_target_ratio": getattr(
            engine._config, "leaf_target_ratio", LCMConfig.leaf_target_ratio
        ),
        "leaf_target_min_tokens": getattr(
            engine._config, "leaf_target_min_tokens", LCMConfig.leaf_target_min_tokens
        ),
        "leaf_target_max_tokens": getattr(
            engine._config, "leaf_target_max_tokens", LCMConfig.leaf_target_max_tokens
        ),
        "stub_first_exit_target_ratio": getattr(
            engine._config, "stub_first_exit_target_ratio", LCMConfig.stub_first_exit_target_ratio
        ),
        "dynamic_leaf_chunk_enabled": engine._config.dynamic_leaf_chunk_enabled,
        "dynamic_leaf_chunk_max": engine._config.dynamic_leaf_chunk_max,
        "cache_friendly_condensation_enabled": engine._config.cache_friendly_condensation_enabled,
        "cache_friendly_min_debt_groups": engine._config.cache_friendly_min_debt_groups,
        "deferred_maintenance_enabled": engine._config.deferred_maintenance_enabled,
        "deferred_maintenance_max_passes": engine._config.deferred_maintenance_max_passes,
        "critical_budget_pressure_ratio": engine._config.critical_budget_pressure_ratio,
        "threshold_full_sweep_enabled": engine._config.threshold_full_sweep_enabled,
        "depth_target_ratio": engine._config.depth_target_ratio,
        "summary_prefix_target_tokens": engine._config.summary_prefix_target_tokens,
        "summary_prefix_target_ratio": engine._config.summary_prefix_target_ratio,
        "threshold_full_sweep_max_passes": 12,
        "threshold_full_sweep_max_seconds": engine._foreground_budget_seconds()[1],
        "foreground_soft_seconds": engine._foreground_budget_seconds()[0],
        "context_threshold": engine._config.context_threshold,
        "max_depth": engine._config.incremental_max_depth,
        "condensation_fanin": engine._config.condensation_fanin,
        "summary_model": engine._config.summary_model or "(auxiliary)",
        "summary_reasoning_effort": engine._config.summary_reasoning_effort or "(task default)",
        "summary_timeout_ms": engine._config.summary_timeout_ms,
        "summary_prompt_version": getattr(engine._config, "summary_prompt_version", 1),
        "summary_spend_max_calls": engine._config.summary_spend_max_calls,
        "summary_spend_window_seconds": engine._config.summary_spend_window_seconds,
        "summary_spend_backoff_seconds": engine._config.summary_spend_backoff_seconds,
        "expansion_model": engine._config.expansion_model or "(summary model)",
        "expansion_reasoning_effort": engine._config.expansion_reasoning_effort or "(task default)",
    }


def lcm_status(args: Dict[str, Any], **kwargs) -> str:
    """Quick health overview of the LCM engine for the current session."""
    from .tokens import token_counter_status

    engine = _require_engine(kwargs)
    if engine is None:
        return json.dumps({"error": "LCM engine not initialized"})

    # Read the foreground view so a side-channel session that briefly owns
    # engine._session_id (cron tick inside the gateway process, debug probe,
    # etc.) does not divert lcm_status away from the operator's real
    # conversation. Falls back to the bound id when no foreground has ever
    # been bound, so cron-only or stateless-only deployments still report
    # something usable.
    session_id = engine.current_session_id
    # #622: another process of this profile where Hermes did not take LCM-X.
    inactive_process = inactive_record_notice(
        getattr(engine, "_hermes_home", ""),
        pending_record=getattr(engine, "_inactive_load_record", None),
    )
    inactive_payload = {"inactive_process": inactive_process} if inactive_process else {}
    if not session_id:
        identity = engine.get_runtime_identity()
        refusal = (identity.get("database_owner") or {}).get("refusal")
        return json.dumps({
            "error": refusal or "No active session",
            "runtime_identity": identity,
            "token_counter": token_counter_status(),
            "identity_migration": getattr(engine, "identity_migration", None),
            **inactive_payload,
            "embeddings": (_lcm_status_embeddings(engine) if not refusal
                           else {"enabled": bool(engine._config.embeddings_enabled)}),
            "config": _lcm_status_config(engine),
            "config_sources": dict(getattr(engine._config, "config_sources", {}) or {}),
        })

    # Store stats
    try:
        store_messages = engine._store.get_session_count(session_id)
    except StoreOwnerRefused as exc:
        return json.dumps({"error": str(exc)})
    store_tokens = engine._store.get_session_token_total(session_id)

    # DAG stats by depth
    depths = engine._dag.get_session_depth_stats(session_id)

    total_dag_tokens = sum(d["tokens"] for d in depths.values())
    total_source_tokens = sum(d["source_tokens"] for d in depths.values())
    total_dag_nodes = sum(d["count"] for d in depths.values())
    try:
        cover_notes = engine._dag.cover_note_stats(session_id)
    except sqlite3.Error:
        cover_notes = None
    if cover_notes is None:
        # Without the note figures the ratio would count notes as summaries; report both as unknown.
        compression_ratio = "unknown"
        cover_note_fields = {"cover_notes": "unknown"}
    else:
        summary_tokens = total_dag_tokens - cover_notes["tokens"]
        summary_source_tokens = total_source_tokens - cover_notes["source_tokens"]
        ratio = round(summary_source_tokens / summary_tokens, 1) if summary_tokens > 0 else 0
        compression_ratio = f"{ratio}:1"
        cover_note_fields = ({"cover_notes": {"nodes": cover_notes["nodes"], "messages": cover_notes["messages"]}}
                             if cover_notes["nodes"] else {})
    full_status = engine.get_status()
    lifecycle = full_status.get("lifecycle")
    lifecycle_fragmentation = full_status.get("lifecycle_fragmentation")
    source_lineage = full_status.get("source_lineage")
    runtime_identity = full_status.get("runtime_identity")
    ingest_reconciliation = full_status.get("ingest_reconciliation")
    config_sources = full_status.get("config_sources") or {}
    config_source_warnings = full_status.get("config_source_warnings") or []
    ignored_config_yaml_lcm_keys = full_status.get("ignored_config_yaml_lcm_keys") or []

    # Filter classification for the session lcm_status is reporting on.
    # The engine encapsulates the foreground vs bound divergence; this tool
    # just reads the property contract.
    side_channel_active = engine.side_channel_active

    return json.dumps({
        **embedding_prefix_status(engine._config),
        "session_id": session_id,
        "compression_count": engine.compression_count,
        "total_compactions": full_status.get("total_compactions", 0),
        "total_compactions_scope": full_status.get(
            "total_compactions_scope", "current_conversation"
        ),
        "last_compression_status": full_status.get("last_compression_status", "idle"),
        "last_compression_noop_reason": full_status.get("last_compression_noop_reason", ""),
        "last_survival_fit": full_status.get("last_survival_fit"),
        "threshold_full_sweep": full_status.get("threshold_full_sweep"),
        "last_stub_first_exit": full_status.get("last_stub_first_exit"),
        "no_progress_hold": full_status.get("no_progress_hold"),
        **({"background_leaf_prep": full_status["background_leaf_prep"]}  # #787; absent while off
           if "background_leaf_prep" in full_status else {}),
        "zero_leaf_streak": full_status.get("zero_leaf_streak"),  # #1162
        "hidden_only_streak": full_status.get("hidden_only_streak", 0),
        **({"hidden_only_last_pass": full_status["hidden_only_last_pass"]}
           if "hidden_only_last_pass" in full_status else {}),
        "model": full_status.get("model", ""),
        "provider": full_status.get("provider", ""),
        "raw_context_length": full_status.get("raw_context_length", engine.context_length),
        "context_length": engine.context_length,
        "context_length_source": full_status.get("context_length_source", ""),
        "configured_context_threshold": full_status.get("configured_context_threshold", engine._config.context_threshold),
        "context_threshold": full_status.get("context_threshold", engine._config.context_threshold),
        "context_threshold_source": full_status.get("context_threshold_source", ""),
        "context_threshold_autoraised": full_status.get("context_threshold_autoraised"),
        "threshold_tokens": engine.threshold_tokens,
        "last_prompt_tokens": engine.last_prompt_tokens,
        "last_input_tokens": engine.last_input_tokens,
        "last_output_tokens": engine.last_output_tokens,
        "last_cache_read_tokens": engine.last_cache_read_tokens,
        "last_cache_write_tokens": engine.last_cache_write_tokens,
        "last_reasoning_tokens": engine.last_reasoning_tokens,
        "cache_metrics_available": engine.cache_metrics_available,
        "cache_read_ratio": round(engine.cache_read_ratio, 4),
        "store": {
            "messages": store_messages,
            "estimated_tokens": store_tokens,
        },
        "dag": {
            "total_nodes": total_dag_nodes,
            "nodes_by_escalation_level": engine._dag.count_nodes_by_escalation_level(session_id),
            "total_tokens": total_dag_tokens,
            "compression_ratio": compression_ratio,
            "depths": {
                f"d{depth}": info for depth, info in sorted(depths.items())
            },
            **cover_note_fields,
        },
        "config": _lcm_status_config(engine),
        "proactive_recall": {
            "enabled": bool(getattr(engine._config, "proactive_recall_enabled", False)),
            "min_score": getattr(engine._config, "proactive_recall_min_score", 0.0),
            "budget_tokens": getattr(engine._config, "proactive_recall_budget_tokens", 0),
            "provider_override": getattr(engine._config, "proactive_recall_provider", "") or "",
            "injected": int(getattr(engine, "_proactive_recall_injected_count", 0) or 0),
            "skipped": int(getattr(engine, "_proactive_recall_skipped_count", 0) or 0),
            "timeout": int(getattr(engine, "_proactive_recall_timeout_count", 0) or 0),
            "privacy_policy_errors": int(
                getattr(engine, "_proactive_recall_privacy_error_count", 0) or 0
            ),
        },
        "config_sources": config_sources,
        "config_source_warnings": config_source_warnings,
        "ignored_config_yaml_lcm_keys": ignored_config_yaml_lcm_keys,
        "session_filters": {
            "ignored": engine.current_session_ignored,
            "stateless": engine.current_session_stateless,
            "ignore_session_patterns": full_status.get("ignore_session_patterns", []),
            "ignore_session_patterns_source": full_status.get("ignore_session_patterns_source", "default"),
            "stateless_session_patterns": full_status.get("stateless_session_patterns", []),
            "stateless_session_patterns_source": full_status.get("stateless_session_patterns_source", "default"),
            "ignore_message_patterns": full_status.get("ignore_message_patterns", []),
            "ignore_message_patterns_source": full_status.get("ignore_message_patterns_source", "default"),
            "ignored_message_count": full_status.get("ignored_message_count", 0),
            "side_channel_active": side_channel_active,
            **(
                {"side_channel_session_id": engine._session_id}
                if side_channel_active
                else {}
            ),
        },
        "source_lineage": source_lineage,
        "ingest_protection": full_status.get("ingest_protection", sensitive_pattern_status(engine._config)),
        "preset_suggestion": preset_status_payload(engine),
        "ingest_reconciliation": ingest_reconciliation,
        "runtime_identity": runtime_identity,
        "token_counter": token_counter_status(),
        "identity_migration": full_status.get("identity_migration"),
        "lifecycle": lifecycle,
        "lifecycle_fragmentation": lifecycle_fragmentation,
        "summary_route": engine._summary_route_status(),
        **inactive_payload,
        "embeddings": _lcm_status_embeddings(engine),
    })


def lcm_doctor(args: Dict[str, Any], **kwargs) -> str:
    """Run diagnostics on the LCM database and configuration."""
    from .command_doctor import two_window_replay_copies_check
    from .tokens import token_counter_status

    engine = _require_engine(kwargs)
    if engine is None:
        return json.dumps({"error": "LCM engine not initialized"})
    action = str(args.get("action") or "").strip().lower()
    if action:
        if action != "repair_level3":
            return json.dumps({"error": f"unknown lcm_doctor action: {action}"})
        if args.get("apply"):
            return json.dumps({"error": "apply is operator-only: use `/lcm doctor repair level3 apply`"})
        cursor = args.get("cursor", 0)
        if isinstance(cursor, bool) or not isinstance(cursor, int) or cursor < 0:
            return json.dumps({"error": "cursor must be a non-negative integer"})
        scan = scan_level3_fragments(engine, session_id=engine.current_session_id or "")
        total_flagged, total_ancestors = len(scan["flagged"]), len(scan["ancestors"])
        return json.dumps({
            "action": action, "status": "repair-needed" if scan["flagged"] else "ok", "read_only": True, **scan,
            "flagged": scan["flagged"][cursor:cursor + 50], "ancestors": scan["ancestors"][cursor:cursor + 50],
            "total_flagged": total_flagged, "total_ancestors": total_ancestors,
            **({"next_cursor": cursor + 50} if cursor + 50 < max(total_flagged, total_ancestors) else {}),
        })

    checks: list[dict] = []
    inactive_process = inactive_record_notice(
        getattr(engine, "_hermes_home", ""),
        pending_record=getattr(engine, "_inactive_load_record", None),
    )
    checks.append({
        "check": "inactive_process",
        "status": "warn" if inactive_process else "pass",
        "detail": inactive_process or "no live inactive process",
    })
    from .store import records_doctor
    try:
        records_detail = records_doctor(engine._store)
    except (OSError, sqlite3.Error, ValueError) as exc:
        records_detail = f"records: unavailable ({exc})"
    checks.append({"check": "records", "status": "warn" if "refused" in records_detail or "unavailable" in records_detail
                   else "pass", "detail": records_detail})
    # Diagnose the foreground session, not whatever side-channel session
    # currently owns engine._session_id. Falls back to the bound id when no
    # foreground has ever been bound.
    session_id = engine.current_session_id

    # 0. Plugin identity: legacy hermes-lcm / context.engine: lcm config (#471).
    identity_migration = getattr(engine, "identity_migration", None)
    checks.append({
        "check": "identity_migration",
        "status": "warn" if identity_migration else "pass",
        "detail": identity_migration or "config uses hermes-lcm-x / lcm-x",
    })

    # 1. Database integrity
    try:
        ok, detail = fresh_sqlite_check(engine, "integrity_check")
        checks.append({
            "check": "database_integrity",
            "status": "pass" if ok else "fail",
            "detail": detail,
        })
    except Exception as e:
        checks.append({
            "check": "database_integrity",
            "status": "fail",
            "detail": str(e),
        })

    # Ingest health: a swallowed persistence error means turns were not
    # durably stored, silently breaking the lossless guarantee. Surface it.
    ingest_failures = int(getattr(engine, "_ingest_failure_count", 0) or 0)
    consecutive_failures = int(getattr(engine, "_consecutive_ingest_failures", 0) or 0)
    if consecutive_failures > 0:
        ingest_status = "fail"
    elif ingest_failures > 0:
        ingest_status = "warn"
    else:
        ingest_status = "pass"
    checks.append({
        "check": "ingest_health",
        "status": ingest_status,
        "detail": {
            "total_failures": ingest_failures,
            "consecutive_failures": consecutive_failures,
            "last_error": getattr(engine, "_last_ingest_error", "") or "",
            "last_error_time": getattr(engine, "_last_ingest_error_time", 0) or 0,
        } if ingest_failures else "no ingest failures recorded",
    })

    # ignore_message_patterns drops discard raw content that is never persisted.
    # A non-zero count is worth surfacing so an over-broad pattern is noticed.
    dropped = int(getattr(engine, "_ignore_pattern_dropped_count", 0) or 0)
    checks.append({
        "check": "ignore_pattern_drops",
        "status": "warn" if dropped else "pass",
        "detail": (
            f"{dropped} message(s) dropped by ignore_message_patterns and not "
            "persisted; verify the pattern is not matching substantive turns"
            if dropped
            else "no messages dropped by ignore_message_patterns"
        ),
    })

    try:
        conn = engine._store.connection
        if conn is None:
            raise RuntimeError("LCM store connection is not initialized")
        schema_health = inspect_lcm_schema_health(
            conn,
            database_path=str(engine._store.db_path),
        )
        missing_tables = schema_health.get("missing_tables")
        has_missing = isinstance(missing_tables, list) and bool(missing_tables)
        checks.append({
            "check": "schema_core_tables",
            "status": "fail" if has_missing or schema_health.get("error") else "pass",
            "detail": schema_health,
        })
    except Exception as e:
        checks.append({
            "check": "schema_core_tables",
            "status": "fail",
            "detail": str(e),
        })

    # 1b. FTS5 integrity, separated from generic SQLite integrity so malformed
    # inverted indexes point at the exact table and repair path.
    # #2345: each check's SAVEPOINT/ROLLBACK TO runs under the lock its connection's
    # writers take, so it cannot interleave with an ingest or a summary-tree write.
    for check_name, conn, lock, spec in (
        ("messages_fts_integrity", engine._store.connection, engine._store._write_lock, build_message_fts_spec()),
        ("nodes_fts_integrity", engine._dag.connection, getattr(engine._dag, "_db_lock", nullcontext()),
         build_nodes_fts_spec()),
    ):
        try:
            with lock:
                fts_integrity = check_external_content_fts_integrity(conn, spec)
            status = fts_integrity["status"]
            checks.append({
                "check": check_name,
                "status": "warn" if status == "unchecked" else status,
                "detail": fts_integrity if status == "unchecked" else fts_integrity["detail"],
            })
        except Exception as e:
            checks.append({
                "check": check_name,
                "status": "fail",
                "detail": str(e),
            })
        # A prior non-blocking background integrity scan records a persisted
        # ``fts_integrity_failed:<table>`` flag when it finds corruption
        # without rebuilding. Surface it even when this run's live check is
        # throttled/unchecked, mirroring the /lcm doctor text path.
        try:
            failed_flag = load_integrity_failed(conn, spec)
        except Exception:  # pragma: no cover - defensive
            failed_flag = None
        if failed_flag:
            checks.append({
                "check": f"{check_name}_background_flag",
                "status": "fail",
                "detail": {
                    "flagged_at": failed_flag.get("at"),
                    "detail": failed_flag.get("detail"),
                    "guidance": "background integrity scan flagged this index; run `/lcm doctor repair apply`",
                },
            })

    # 2. SQLite storage posture and payload diagnostics
    try:
        journal_mode_row = engine._store.connection.execute("PRAGMA journal_mode").fetchone()
        quick_ok, quick_detail = fresh_sqlite_check(engine, "quick_check")
        db_path = Path(engine._store.db_path)
        wal_path = Path(str(db_path) + "-wal")
        checks.append({
            "check": "sqlite_storage",
            "status": "pass" if quick_ok else "fail",
            "detail": {
                "database_path": str(db_path),
                "database_exists": db_path.exists(),
                "journal_mode": journal_mode_row[0] if journal_mode_row else "unknown",
                "quick_check": quick_detail,
                "database_size_bytes": db_path.stat().st_size if db_path.exists() else 0,
                "wal_size_bytes": wal_path.stat().st_size if wal_path.exists() else 0,
            },
        })
        payload_risks = scan_sqlite_payload_risks(engine._store.connection)
        externalized_stats = externalized_payload_stats(engine._config, hermes_home=engine._hermes_home)
        externalized_integrity = scan_externalized_payload_integrity(
            engine._store.connection,
            engine._config,
            hermes_home=engine._hermes_home,
        )
        suspicious_count = (
            len(payload_risks["suspicious_data_uri_content_rows"])
            + len(payload_risks["suspicious_data_uri_tool_calls_rows"])
            + len(payload_risks["suspicious_base64_like_rows"])
            + len(payload_risks["suspicious_repetitive_assistant_rows"])
            + len(payload_risks["heartbeat_noise_rows"])
        )
        missing_externalized_refs = int(externalized_integrity.get("externalized_payload_refs_missing", 0) or 0)
        checks.append({
            "check": "payload_storage",
            "status": "warn" if suspicious_count or missing_externalized_refs else "pass",
            "detail": {
                **payload_risks,
                **externalized_stats,
                **externalized_integrity,
            },
        })
    except Exception as e:
        checks.append({
            "check": "payload_storage",
            "status": "fail",
            "detail": str(e),
        })

    try:
        protection = sensitive_pattern_status(engine._config)
        protection_status = "pass"
        if protection["enabled"] and not protection["active_patterns"]:
            protection_status = "warn"
        elif protection["unknown_patterns"]:
            protection_status = "warn"
        checks.append({
            "check": "sensitive_pattern_handling",
            "status": protection_status,
            "detail": protection,
        })
    except Exception as e:
        checks.append({
            "check": "sensitive_pattern_handling",
            "status": "fail",
            "detail": str(e),
        })

    # 3. FTS index sync
    try:
        msg_count = engine._store.connection.execute(
            "SELECT COUNT(*) FROM messages WHERE session_id = ?", (session_id,)
        ).fetchone()[0]
        fts_count = engine._store.connection.execute(
            """
            SELECT COUNT(*)
            FROM messages_fts
            JOIN messages ON messages_fts.rowid = messages.store_id
            WHERE messages.session_id = ?
            """,
            (session_id,),
        ).fetchone()[0]
        checks.append({
            "check": "fts_index_sync",
            "status": "pass" if fts_count >= msg_count else "warn",
            "detail": f"{fts_count} session FTS rows, {msg_count} session messages",
        })
    except Exception as e:
        checks.append({
            "check": "fts_index_sync",
            "status": "fail",
            "detail": str(e),
        })

    # 3. Orphaned DAG nodes (nodes referencing store_ids that don't exist)
    known_empty = False
    try:
        all_nodes = engine._dag.get_session_nodes(session_id)
        known_empty = not all_nodes
        orphaned = 0
        for node in all_nodes:
            if node.source_type == "messages":
                for sid in node.source_ids:
                    stored = engine._store.get(sid)
                    if stored is None:
                        orphaned += 1
                        break
        checks.append({
            "check": "orphaned_dag_nodes",
            "status": "pass" if orphaned == 0 else "warn",
            "detail": f"{orphaned} nodes reference missing store messages" if orphaned else "all nodes have valid sources",
        })
    except Exception as e:
        checks.append({
            "check": "orphaned_dag_nodes",
            "status": "fail",
            "detail": str(e),
        })

    try:
        summary_quality = _summary_quality_stats(engine, session_id, known_empty=known_empty)
        degraded_count = (
            summary_quality.get("extreme_ratio_nodes", 0)
            + summary_quality.get("tiny_large_source_nodes", 0)
        )
        checks.append({
            "check": "summary_quality",
            "status": "warn" if degraded_count else "pass",
            "detail": summary_quality,
        })
    except Exception as e:
        checks.append({
            "check": "summary_quality",
            "status": "fail",
            "detail": str(e),
        })

    # 4. Configuration validation
    config_warnings = []
    c = engine._config
    if c.fresh_tail_count < 2:
        config_warnings.append("fresh_tail_count < 2 may cause aggressive compaction")
    runtime_context_threshold = float(getattr(engine, "context_threshold", c.context_threshold))
    if runtime_context_threshold > 0.95 and not (
        runtime_context_threshold == c.context_threshold
        and any(warning.startswith("out-of-range env LCM_CONTEXT_THRESHOLD=")
                for warning in getattr(c, "config_source_warnings", []) or [])
    ):
        config_warnings.append("runtime context_threshold > 0.95 leaves very little headroom")
    if runtime_context_threshold < 0.3 and not (
        runtime_context_threshold == c.context_threshold
        and any(warning.startswith("out-of-range env LCM_CONTEXT_THRESHOLD=")
                for warning in getattr(c, "config_source_warnings", []) or [])
    ):
        config_warnings.append("runtime context_threshold < 0.3 triggers compaction very early")
    if c.condensation_fanin < 2:
        config_warnings.append("condensation_fanin < 2 creates excessive depth growth")
    if c.incremental_max_depth == 0:
        config_warnings.append("incremental_max_depth=0 disables condensation entirely")
    for warning in getattr(c, "config_source_warnings", []) or []:
        config_warnings.append(warning)
    for key in getattr(c, "ignored_config_yaml_lcm_keys", []) or []:
        config_warnings.append(
            f"config.yaml lcm.{key} is not a supported LCM config.yaml key and was ignored; "
            + ("use LCM_EMBEDDINGS_ENABLED=true/false" if key == "embeddings_enabled"
               else "use the matching LCM_* env var if this setting is intentional")
        )

    checks.append({
        "check": "config_validation",
        "status": "pass" if not config_warnings else "warn",
        "detail": config_warnings if config_warnings else "all settings within normal ranges",
    })

    # 4b. Embedding provider health (#672)
    #
    # Without this check lcm_doctor stays silent while a configured embedding
    # provider is dead: lcm_recall reports degraded=true and lcm_grep
    # mode=semantic falls back to full-text, but every doctor check passes, so
    # the operator has no signal that the semantic retrieval they enabled has
    # stopped running. The probe is inert and offline-safe by contract -- no
    # model download, no socket, no provider API call.
    try:
        checks.append(_embedding_provider_health_check(engine))
    except Exception as e:
        checks.append({
            "check": "embedding_provider_health",
            "status": "fail",
            "detail": str(e),
        })

    checks.append({"check": "token_counter", "status": "pass", "detail": token_counter_status()})

    # 5. Source-lineage hygiene
    try:
        source_stats = engine._store.get_source_stats()
        checks.append({
            "check": "source_lineage_hygiene",
            "status": "pass",
            "detail": {
                **source_stats,
                "normalization_mode": "backcompat-normalization",
            },
        })
    except Exception as e:
        checks.append({
            "check": "source_lineage_hygiene",
            "status": "fail",
            "detail": str(e),
        })

    # 6. Lifecycle/session fragmentation
    try:
        lifecycle_fragmentation = engine._lifecycle.get_fragmentation_stats(
            state_db_path=_state_db_path_for_engine(engine)
        )
        checks.append({
            "check": "lifecycle_fragmentation",
            "status": "warn" if _has_lifecycle_fragmentation(lifecycle_fragmentation) else "pass",
            "detail": lifecycle_fragmentation,
        })
    except Exception as e:
        checks.append({
            "check": "lifecycle_fragmentation",
            "status": "fail",
            "detail": str(e),
        })
    checks.append(two_window_replay_copies_check(engine))

    # 7. Context pressure
    if engine.context_length > 0:
        used_tokens = max(int(engine.last_prompt_tokens or 0), int(getattr(engine, "_last_gate_tokens", 0) or 0))
        usage_pct = round(used_tokens / engine.context_length * 100, 1) if engine.context_length else 0
        trigger = getattr(engine, "threshold_tokens", 0) or 0
        if trigger > 0:
            trigger = engine._effective_threshold_tokens(trigger)  # an assembly cap below a fixed limit fires first
            threshold_pct = trigger / engine.context_length * 100
            below_trigger = used_tokens < trigger
            detail = (f"{usage_pct:.1f}% used ({used_tokens:,} tokens), compaction triggers at "
                      f"{trigger:,} tokens ({threshold_pct:.1f}% of the context window)")
            if trigger >= engine.context_length:
                below_trigger = False
                detail += "; set the limit below the window, or the window fills before compaction starts"
        else:
            runtime_threshold = float(getattr(engine, "context_threshold", c.context_threshold))
            threshold_pct = round(runtime_threshold * 100, 1)
            below_trigger = usage_pct < threshold_pct
            detail = f"{usage_pct}% used, compaction triggers at {threshold_pct}%"
        checks.append({
            "check": "context_pressure",
            "status": "pass" if below_trigger else "warn",
            "detail": detail,
        })

    # #1162: expose the same survival-fit counter (including last_cause) as /lcm doctor.
    try:
        survival_fit = engine._store.read_metadata_json("survival_fit:counter")
    except Exception:
        survival_fit = None

    # 8. Compaction progress: no stored leaf (#1162) or only hidden leaves (#3081).
    streak = engine._zero_leaf_streak_status() if hasattr(engine, "_zero_leaf_streak_status") else None
    hidden = engine._hidden_only_streak_status() if hasattr(engine, "_hidden_only_streak_status") else {}
    zero_leaf_warning = bool(streak and streak.get("passes", 0) >= 3)
    hidden_warning = hidden.get("hidden_only_streak", 0) >= 3
    detail = streak or {"passes": 0}
    if hidden_warning:
        detail = {**(detail if zero_leaf_warning else {}), **hidden}
    checks.append({
        "check": "compaction_progress",
        "status": "warn" if hidden_warning or zero_leaf_warning else "pass",
        "detail": detail,
    })

    if sqlite_wal_reset_affected():
        checks.append(sqlite_wal_reset_check(sqlite3.sqlite_version))

    overall = "healthy"
    if any(ch["status"] == "fail" for ch in checks):
        overall = "unhealthy"
    elif any(ch["status"] == "warn" and not (isinstance(ch.get("detail"), dict) and ch["detail"].get("informational")) for ch in checks):
        overall = "warnings"

    return json.dumps({
        "overall": overall,
        "survival_fit": survival_fit if survival_fit_count(survival_fit) != 0 else None,
        "runtime_identity": engine.get_runtime_identity(),
        "checks": checks,
        "guidance": doctor_guidance_for_checks(checks),
    })
