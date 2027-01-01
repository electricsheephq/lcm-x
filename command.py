"""Slash-style /lcm command helpers for Hermes."""

from __future__ import annotations

from collections import Counter
from contextlib import closing, nullcontext, suppress
from dataclasses import dataclass
from datetime import date, datetime, timezone
from enum import Enum
from pathlib import Path
import dataclasses
import hashlib
import json
import logging
import math
import re
import sqlite3
import shutil
import threading
import time
from typing import Any
import uuid

from . import config as config_choices
from .ingest_policy import embedding_prefix_suffix, split_prefix_revision
from .config import (
    effective_embedding_model, embedding_provider_id, hermes_auxiliary_compression_max_concurrency, lcm_env_get,
)
from .command_auth import CommandInvocation, Decision, NO_PROFILE_DATABASE, OPEN_PROFILE, authorize
from .store_owner import StoreOwnerRefused
from . import externalize, prep_file
from .doctor_dedupe import _doctor_dedupe_mark_text as _doctor_dedupe_mark_text
from .doctor_dedupe import _doctor_dedupe_text as _doctor_dedupe_text
from .command_doctor import (
    _doctor_text as _doctor_text,
)
from .command_map import _map_text as _map_text, _map_json_text as _map_json_text
from .command_router import FALLBACK_HELP, route
from .command_status import (
    _status_text as _status_text,
    _embedding_maintenance_status_lines as _embedding_maintenance_status_lines,
)
from .db_bootstrap import (
    _create_stem_fts, get_existing_table_names,
    check_external_content_fts_integrity,
    external_content_fts_needs_repair,
    inspect_lcm_schema_health as inspect_lcm_schema_health,
    join_background_integrity_scans,
    dispatch_background_stem_backfill,
    stem_index_status as stem_index_status,
    trigram_supported, drop_trigrams, _failed_trigrams,
    load_integrity_failed as load_integrity_failed,
    remediate_interim_schema_stamp,
    repair_external_content_fts,
    sqlite_wal_reset_affected as sqlite_wal_reset_affected,
    writer_connection,
)
from .diagnostics import (
    _has_lifecycle_fragmentation as _has_lifecycle_fragmentation,
    _state_db_path_for_engine as _state_db_path_for_engine,
    doctor_guidance_for_check as doctor_guidance_for_check,
    doctor_guidance_for_checks as doctor_guidance_for_checks,
    survival_fit_count as survival_fit_count,
    survival_fit_projection_floor_applies as survival_fit_projection_floor_applies,
)
from .ingest_protection import (
    EmbeddingPrivacyPolicyError,
    embedding_privacy_revision,
    embedding_provider_requires_privacy,
    externalized_payload_stats as externalized_payload_stats,
    protect_embedding_text,
    scan_externalized_payload_integrity as scan_externalized_payload_integrity,
    scan_sqlite_payload_risks as scan_sqlite_payload_risks,
    sensitive_pattern_status as sensitive_pattern_status,
    validate_embedding_privacy_dispatch,
)
from .dag import SummaryDAG, build_nodes_fts_spec
from .inactive_record import inactive_record_notice as inactive_record_notice
from .engine_registry import has_resident_lcm_engine
from .presets import (
    explicit_operator_overrides,
    get_preset,
    invalid_operator_overrides,
    preset_confidence_reasons,
    preset_env_diff,
    preset_match_confidence,
    shipped_presets,
    suggest_preset_for_engine,
    unsupported_runtime_fields_text,
)
from .maintenance import backup_database, externalized_payload_inventory, rotate_backup_database
from .level3_repair import repair_level3_fragments, scan_level3_fragments
from . import rollup_builder
from .rollup_periods import SET_ZONE_SOURCES, engine_calendar, host_zone, resolve_first_level, stored_day_move, stored_rollup_zone, SET_MOVE
from .rollup_store import DAY_MOVE_PAUSE, RollupStore
from .sqlite_util import _sqlite_savepoint
from .sidecar_ingest import SIDECAR_SESSION_PREFIX
from .session_patterns import build_session_match_keys, matches_session_pattern
from .store import build_message_fts_spec, build_message_stem_fts_spec, build_message_trigram_fts_spec, delete_chunk_inflight, delete_host_uid_bindings, delete_ingest_ledger_rows, delete_message_copy_marks, delete_message_relations, delete_session_lineage, \
    delete_message_rows, run_session_purges, session_deletion, session_purges_committed, RecordsFormatError
from .store import ensure_event_time_index
from .survival_fit import SURVIVAL_FIT_COUNTER_KEY as SURVIVAL_FIT_COUNTER_KEY, survival_counter_store_key as survival_counter_store_key
from .host_uid import host_uid_doctor_lines as host_uid_doctor_lines
from .chunking import (
    _CONVERSATIONAL_ROLES,
    CHUNK_POLICY_REVISION,
    VALID_CONTENT_POLICIES,
    chunk_message,
    group_by_store_id,
    normalize_content_policy,
)
from .embedding_maintenance import clear_incremental_embedding_failures, cloud_bad_requests
from .embedding_maintenance import incremental_embedding_state as incremental_embedding_state
from .engine_registry import live_bound_session_ids
from .retention import MAX_PREVIEW_CANDIDATES, scan_archive_candidates, scan_db_footprint
from .embedding_provider import (
    ChunkRejectionBudgetExhausted,
    EmbeddedDocumentBatch,
    EmbeddingProviderError,
    FastembedProvider,
    LocalEmbeddingTimeout,
    ProviderCircuitOpen,
    ProviderRateLimited,
    ProviderPreDispatchError,
    VoyageChunkRejectionBudgetExhausted,
    VoyageError,
    _VOYAGE_BATCH_TOKEN_BUDGET,
    _VOYAGE_CONTEXT_DOCUMENT_TOKEN_BUDGET,
    _VOYAGE_CONTEXT_MAX_CHUNK_TOKENS,
    _VOYAGE_CONTEXT_MAX_REQUEST_CHUNKS,
    _VOYAGE_CONTEXT_REQUEST_TOKEN_BUDGET,
    _VOYAGE_MAX_BATCH_ITEMS,
    _is_local_embedding_provider,
    _is_voyage_context_model,
    _plan_contextualized_requests,
    default_chunk_model,
    fastembed_download_size_note,
    resolve_provider,
)
from .tokens import count_tokens
from .summary_prefix import is_cover_note
from .vector_store import EmbeddingIdentity, EmbeddingPublishOutcome, VectorStore


_EMBEDDING_BACKFILL_CLAIM_KEY = "lcm_embedding_backfill_claim"
_EMBEDDING_BACKFILL_CLAIM_TTL_S = 10 * 60
_EMBEDDING_BACKFILL_BATCH_SIZE = 32


def _env_float(key: str, default: float) -> float:
    raw = lcm_env_get(key)
    if raw is None:
        return default
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return default
    return value if value >= 0 else default


def _embedding_backfill_lease_ttl_s() -> float:
    return _env_float("LCM_EMBEDDING_BACKFILL_LEASE_TTL_S", float(_EMBEDDING_BACKFILL_CLAIM_TTL_S)) or float(
        _EMBEDDING_BACKFILL_CLAIM_TTL_S
    )


def _embedding_backfill_heartbeat_s() -> float:
    # Refresh cadence: renew the lease at most this often during a long run so a
    # live owner keeps a lease a second worker would otherwise steal as expired.
    return _env_float("LCM_EMBEDDING_BACKFILL_HEARTBEAT_S", 60.0)


def _embedding_backfill_budget_s() -> float:
    # Operation-wide wall-clock budget (0 = unlimited). When exceeded the run
    # stops between batches and reports partial rather than running unbounded.
    return _env_float("LCM_EMBEDDING_BACKFILL_BUDGET_S", 0.0)


def _embedding_backfill_batch_size(max_batch_items: int | None = None) -> int:
    # Outer batch size for backfill slicing (documents claimed per batch).
    # Capped at the EFFECTIVE provider request-item ceiling (the configured
    # embedding_max_batch_items when the caller has config in scope, else the
    # hard Voyage ceiling): above it the provider splits one outer batch into
    # several real requests, silently diverging from the dry-run estimate.
    # Normalization mirrors VoyageProvider exactly (max(1, min(value, 1000)))
    # so a non-positive configured cap means 1, not "ignore".
    cap = _VOYAGE_MAX_BATCH_ITEMS
    if isinstance(max_batch_items, int):
        cap = max(1, min(max_batch_items, _VOYAGE_MAX_BATCH_ITEMS))
    raw = lcm_env_get("LCM_EMBEDDING_BACKFILL_BATCH_SIZE")
    if raw is None:
        return min(_EMBEDDING_BACKFILL_BATCH_SIZE, cap)
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return min(_EMBEDDING_BACKFILL_BATCH_SIZE, cap)
    if value <= 0:
        return min(_EMBEDDING_BACKFILL_BATCH_SIZE, cap)
    return min(value, cap)


def _ensure_inflight_table(conn: sqlite3.Connection) -> None:
    expected_columns = (
        ("embedded_id", "TEXT", 0, None, 1),
        ("identity_hash", "TEXT", 0, None, 2),
        ("lease_id", "TEXT", 0, None, 0),
        ("generation", "INTEGER", 0, None, 0),
        ("claimed_at", "REAL", 0, None, 0),
        ("state", "TEXT", 1, "'claimed'", 0),
        ("request_id", "TEXT", 0, None, 0),
        ("updated_at", "REAL", 0, None, 0),
        ("last_error", "TEXT", 0, None, 0),
    )
    expected_checks = ("statein('claimed','dispatched','uncertain')",)

    def normalize_check_expression(expression: str) -> str:
        # SQL keywords/identifiers are case-insensitive, but quoted literal
        # bytes are not. Preserve literal case and whitespace so e.g.
        # 'CLAIMED' or 'claimed ' cannot collide with the canonical CHECK.
        normalized: list[str] = []
        quote: str | None = None
        cursor = 0
        while cursor < len(expression):
            char = expression[cursor]
            if quote is not None:
                normalized.append(char)
                if quote == "]":
                    if char == "]":
                        quote = None
                elif char == quote:
                    if cursor + 1 < len(expression) and expression[cursor + 1] == quote:
                        cursor += 1
                        normalized.append(expression[cursor])
                    else:
                        quote = None
            elif char in {"'", '"', "`"}:
                quote = char
                normalized.append(char)
            elif char == "[":
                quote = "]"
                normalized.append(char)
            elif not char.isspace():
                normalized.append(char.lower())
            cursor += 1
        return "".join(normalized)

    def check_expressions(sql: str) -> tuple[str, ...]:
        """Return every normalized CHECK body, including duplicates and order."""
        lowered = sql.lower()
        expressions: list[str] = []
        offset = 0
        while True:
            match = re.search(r"\bcheck\s*\(", lowered[offset:])
            if match is None:
                return tuple(expressions)
            body_start = offset + match.end()
            cursor = body_start
            depth = 1
            quote: str | None = None
            while cursor < len(lowered) and depth:
                char = lowered[cursor]
                if quote is not None:
                    if quote == "]":
                        if char == "]":
                            quote = None
                    elif char == quote:
                        # SQLite escapes quotes by doubling them.
                        if cursor + 1 < len(lowered) and lowered[cursor + 1] == quote:
                            cursor += 1
                        else:
                            quote = None
                elif char in {"'", '"', "`"}:
                    quote = char
                elif char == "[":
                    quote = "]"
                elif char == "(":
                    depth += 1
                elif char == ")":
                    depth -= 1
                cursor += 1
            if depth:
                return ("<malformed>",)
            expressions.append(
                normalize_check_expression(sql[body_start:cursor - 1])
            )
            offset = cursor

    def create_table() -> None:
        conn.execute(
            """
            CREATE TABLE lcm_embedding_backfill_inflight (
                embedded_id TEXT,
                identity_hash TEXT,
                lease_id TEXT,
                generation INTEGER,
                claimed_at REAL,
                state TEXT NOT NULL DEFAULT 'claimed'
                    CHECK(state IN ('claimed', 'dispatched', 'uncertain')),
                request_id TEXT,
                updated_at REAL,
                last_error TEXT,
                PRIMARY KEY(embedded_id, identity_hash)
            )
            """
        )

    def table_info() -> tuple[tuple[object, ...], ...]:
        return tuple(
            (str(row[1]), str(row[2]).upper(), int(row[3]), row[4], int(row[5]))
            for row in conn.execute(
                "PRAGMA table_info(lcm_embedding_backfill_inflight)"
            ).fetchall()
        )

    started_transaction = not conn.in_transaction
    try:
        if started_transaction:
            conn.execute("BEGIN IMMEDIATE")
        # Inspect only after obtaining the DDL write lock. Two first-run
        # backfills may arrive together; a pre-lock snapshot lets both observe
        # a missing table and makes the loser execute a stale CREATE TABLE.
        exists = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' "
            "AND name='lcm_embedding_backfill_inflight'"
        ).fetchone()
        if exists is None:
            create_table()
        else:
            actual = table_info()
            actual_names = {str(column[0]) for column in actual}
            expected_by_name = {column[0]: column for column in expected_columns}
            required_legacy = {column[0] for column in expected_columns[:5]}
            if not required_legacy <= actual_names or not actual_names <= set(expected_by_name):
                raise RuntimeError(
                    "incompatible lcm_embedding_backfill_inflight columns"
                )
            # Types and the composite PK are never safe to reinterpret. The
            # newer lifecycle columns are additive and can be rebuilt into the
            # exact checked/defaulted shape below.
            for column in actual:
                expected = expected_by_name[str(column[0])]
                if str(column[1]) != expected[1] or int(column[4]) != expected[4]:
                    raise RuntimeError(
                        "incompatible lcm_embedding_backfill_inflight column "
                        f"{column[0]}"
                    )
            table_sql = str(exists[0] or "")
            exact = (
                actual == expected_columns
                and check_expressions(table_sql) == expected_checks
            )
            if not exact:
                old_table = "lcm_embedding_backfill_inflight_legacy"
                if conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE name=?", (old_table,)
                ).fetchone() is not None:
                    raise RuntimeError(
                        "cannot repair lcm_embedding_backfill_inflight: "
                        "legacy staging table already exists"
                    )
                conn.execute(
                    "ALTER TABLE lcm_embedding_backfill_inflight "
                    f"RENAME TO {old_table}"
                )
                create_table()
                state_expr = (
                    "CASE WHEN state IN ('claimed','dispatched','uncertain') "
                    "THEN state ELSE 'uncertain' END"
                    if "state" in actual_names
                    else "'uncertain'"
                )
                request_expr = "request_id" if "request_id" in actual_names else "NULL"
                updated_expr = (
                    "COALESCE(updated_at, claimed_at)"
                    if "updated_at" in actual_names
                    else "claimed_at"
                )
                error_expr = "last_error" if "last_error" in actual_names else "NULL"
                conn.execute(
                    "INSERT INTO lcm_embedding_backfill_inflight("
                    "embedded_id, identity_hash, lease_id, generation, claimed_at, "
                    "state, request_id, updated_at, last_error) "
                    "SELECT embedded_id, identity_hash, lease_id, generation, claimed_at, "
                    f"{state_expr}, {request_expr}, {updated_expr}, {error_expr} "
                    f"FROM {old_table}"
                )
                conn.execute(f"DROP TABLE {old_table}")

        if table_info() != expected_columns:
            raise RuntimeError(
                "lcm_embedding_backfill_inflight schema verification failed"
            )
        verified_sql = str(conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' "
            "AND name='lcm_embedding_backfill_inflight'"
        ).fetchone()[0] or "")
        if check_expressions(verified_sql) != expected_checks:
            raise RuntimeError(
                "lcm_embedding_backfill_inflight CHECK constraints are not exact"
            )

        expected_indexes = {
            "idx_lcm_embedding_inflight_identity_state": (
                "identity_hash", "state", "embedded_id"
            ),
            "idx_lcm_embedding_inflight_maintenance": (
                "identity_hash", "state", "updated_at", "embedded_id"
            ),
        }

        def index_shape(name: str) -> tuple[tuple[object, ...], ...]:
            return tuple(
                (
                    None if row[2] is None else str(row[2]),
                    int(row[3]),
                    str(row[4]).upper(),
                    int(row[5]),
                )
                for row in conn.execute(f"PRAGMA index_xinfo({name})").fetchall()
            )

        for name, columns in expected_indexes.items():
            expected_shape = tuple(
                (column, 0, "BINARY", 1) for column in columns
            ) + ((None, 0, "BINARY", 0),)
            index = conn.execute(
                "SELECT sql FROM sqlite_master WHERE type='index' AND name=?",
                (name,),
            ).fetchone()
            needs_create = index is None
            if index is not None:
                index_flags = next(
                    (
                        (int(row[2]), int(row[4]))
                        for row in conn.execute(
                            "PRAGMA index_list(lcm_embedding_backfill_inflight)"
                        ).fetchall()
                        if str(row[1]) == name
                    ),
                    None,
                )
                if index_shape(name) != expected_shape or index_flags != (0, 0):
                    conn.execute(f"DROP INDEX {name}")
                    needs_create = True
            if needs_create:
                conn.execute(
                    f"CREATE INDEX {name} "
                    f"ON lcm_embedding_backfill_inflight({', '.join(columns)})"
                )
            if index_shape(name) != expected_shape:
                raise RuntimeError(f"in-flight index verification failed: {name}")
        if started_transaction:
            conn.commit()
    except Exception:
        if started_transaction:
            conn.rollback()
        raise
_VOYAGE_MAX_BATCH_TOKENS = 80_000
_VOYAGE_MAX_DOCUMENT_TOKENS = 27_000
_VOYAGE_USD_PER_MILLION_TOKENS = {
    "voyage-4-large": 0.12,
    "voyage-4": 0.06,
    "voyage-4-lite": 0.02,
    "voyage-context-4": 0.12,
    "voyage-context-3": 0.18,
    "voyage-3-lite": 0.02,
    "voyage-3.5-lite": 0.02,
    "voyage-3": 0.06,
    "voyage-3.5": 0.06,
    "voyage-3-large": 0.18,
    "voyage-code-3": 0.18,
}


_ROLLUPS_OUTPUT_CHAR_LIMIT = 20_000


_ONE_SLOT_REBUILD_ORDER = (
    "by name and in this order: missing days, then `week`, then `month`, each once it is over and with `apply`"
)


class _RollupBuildOutcome(str, Enum):
    READY = "ready"
    DEFERRED = "deferred"
    NO_SOURCE = "no-source"
    SUPERSEDED = "superseded"
    FAILED = "failed"
    QUEUED = "queued"


@dataclass(frozen=True)
class _RollupRebuildResult:
    period_kind: str
    period_start: str
    outcome: _RollupBuildOutcome
    attempted: bool
    detail: str | None = None


def _bounded_rollups_text(text: str) -> str:
    """Apply one final bound to every ``/lcm rollups`` serialization."""
    if len(text) <= _ROLLUPS_OUTPUT_CHAR_LIMIT:
        return text
    marker = (
        "\ntruncated: true"
        f"\nchar_limit: {_ROLLUPS_OUTPUT_CHAR_LIMIT}"
        "\ntruncation_reason: response_char_limit"
    )
    return text[: _ROLLUPS_OUTPUT_CHAR_LIMIT - len(marker)] + marker

def _fmt_bool(value: Any) -> str:
    return "yes" if bool(value) else "no"


def _fmt_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    units = ["B", "KB", "MB", "GB", "TB"]
    value = float(num_bytes)
    unit = 0
    while value >= 1024 and unit < len(units) - 1:
        value /= 1024
        unit += 1
    precision = 0 if value >= 100 else 1 if value >= 10 else 2
    return f"{value:.{precision}f} {units[unit]}"


def _lcm_help_text(_tokens, engine) -> str:
    calendar = engine.tool_calendar() if hasattr(engine, "tool_calendar") else engine_calendar(engine)
    if not calendar.enabled:
        return _help_text()
    return _help_text().replace("a bounded UTC target set", f"a bounded {calendar.name} target set")


def _help_text(error: str | None = None) -> str:
    lines = []
    if error:
        lines.append(error)
        lines.append("")
    lines.extend([
        "LCM command help",
        "- /lcm or /lcm status: show current LCM runtime/session status",
        "- /lcm doctor: run read-only LCM health checks",
        "- /lcm map: read-only map of the prompt and the last threshold sweep, with a health scorecard (/lcm map json for JSON)",
        "- /lcm doctor clean: best-effort scan of obvious junk/noise session candidates without deleting anything",
        "- /lcm doctor clean apply: backup-first cleanup for safe pattern-matched candidates only",
        "- /lcm doctor clean lifecycle: read-only scan for lifecycle rows with zero messages/nodes",
        "- /lcm doctor clean lifecycle apply: backup-first cleanup of empty lifecycle rows only",
        "- /lcm doctor dedupe: read-only report of exact-copy markers",
        "- /lcm doctor dedupe mark: backfill stored hashes and copy markers without deleting messages",
        "- /lcm doctor repair: read-only scan for SQLite/FTS index repair needs",
        "- /lcm doctor repair apply: backup-first repair/rebuild of message and summary FTS indexes",
        "- /lcm doctor repair stuck-window [apply]: preview or arm a reset of the current stuck window",
        "- /lcm doctor repair level3: read-only scan for level 3 truncation fragments and the condensed nodes built on them",
        "- /lcm doctor repair level3 apply: backup-first re-summary of those nodes in place (ids and links kept)",
        "- /lcm doctor repair schema-stamp: read-only scan for an interim-build schema_version stamp ahead of the actual v5 shape",
        "- /lcm doctor repair schema-stamp apply: backup-first reset of an interim schema_version stamp back to the supported version",
        "- /lcm doctor repair event-index [apply]: count messages or build the optional event-time index",
        "- /lcm doctor source: read-only scan for legacy blank-source rows",
        "- /lcm doctor source apply: backup-first normalization of legacy blank-source rows to unknown",
        "- /lcm doctor retention: read-only retention analysis for stored session footprint and age",
        "- /lcm doctor retention archive: read-only whole-database preview of archive-first raw-row retention and per-table footprint",
        "- /lcm backup: create a timestamped SQLite backup before any future cleanup workflow",
        "- /lcm rotate: preview a tail-preserving in-place compact of the active session (read-only)",
        "- /lcm rotate apply: refused on Hermes (#1141); use /compress here N",
        "- /lcm rollups: show temporal-rollup status for the current session",
        "- /lcm rollups rebuild <day|week|month|all> [date] [apply]: synchronously rebuild a bounded UTC target set; a "
        "period can take minutes, sometimes much longer",
        "- /lcm preset show [name]: inspect shipped preset metadata and benchmark provenance",
        "- /lcm preset suggest: preview the best shipped preset for the current engine state",
        "- /lcm preset apply <name> --dry-run: preview env-var changes without mutating live config",
        "- /lcm embed warmup: download/probe the configured embedding model and register its dimension",
        "- /lcm embed backfill [--apply] [--limit N]: preview or populate missing leaf-summary embeddings",
        "- /lcm help: show this help",
    ])
    return "\n".join(lines)


def _scan_clean_candidates(engine) -> dict[str, Any]:
    try:
        rows = engine._store.scan_session_cleanup_stats()
    except Exception as exc:  # pragma: no cover - defensive
        return {
            "error": str(exc),
            "candidates": [],
            "ignored_count": 0,
            "stateless_count": 0,
            "protected_count": 0,
        }

    candidates = []
    ignored_count = 0
    stateless_count = 0
    protected_count = 0

    for session_id, message_count, token_total, node_count in rows:
        keys = build_session_match_keys(session_id)
        matched_classes = []
        if matches_session_pattern(keys, engine._compiled_ignore_session_patterns):
            matched_classes.append("ignored-pattern")
            ignored_count += 1
        elif matches_session_pattern(keys, engine._compiled_stateless_session_patterns):
            matched_classes.append("stateless-pattern")
            stateless_count += 1
        if not matched_classes:
            continue
        # Protect the actively-bound session from cleanup, not the foreground
        # view. While a cron tick has rebound the engine, _session_id points
        # at the cron session and the engine is actively writing through it
        # via lifecycle hooks; deleting that data mid-flight would corrupt
        # the cleanup pass. current_session_id (foreground) is the wrong
        # field here.
        if session_id == getattr(engine, "_session_id", ""):
            protected_count += 1
            continue
        candidates.append(
            {
                "session_id": session_id,
                "classes": matched_classes,
                "message_count": int(message_count),
                "node_count": int(node_count),
                "token_total": int(token_total),
            }
        )

    return {
        "error": None,
        "sessions": {row[0] for row in rows},
        "candidates": candidates,
        "ignored_count": ignored_count,
        "stateless_count": stateless_count,
        "protected_count": protected_count,
    }


def _scan_retention_candidates(engine) -> dict[str, Any]:
    now = datetime.now().timestamp()
    # SQL is scoped to the foreground session so /lcm doctor retention
    # reports the operator's real conversation rather than whatever side
    # channel (cron tick, debug probe) currently owns engine._session_id.
    # The "protected" flag below still keys off engine._session_id (the
    # actively-bound row) because that is the row receiving live writes
    # from the concurrent run.
    session_id = engine.current_session_id
    if not session_id:
        return {
            "error": None,
            "sessions": [],
            "sessions_analyzed": 0,
            "stale_sessions_30d": 0,
            "stale_sessions_90d": 0,
            "retained_tokens_30d": 0,
            "retained_tokens_90d": 0,
            "protected_count": 0,
        }
    try:
        rows = engine._store.scan_session_retention_stats(session_id)
    except Exception as exc:  # pragma: no cover - defensive
        return {
            "error": str(exc),
            "sessions": [],
            "sessions_analyzed": 0,
            "stale_sessions_30d": 0,
            "stale_sessions_90d": 0,
            "retained_tokens_30d": 0,
            "retained_tokens_90d": 0,
            "protected_count": 0,
        }

    sessions = []
    protected_count = 0
    stale_sessions_30d = 0
    stale_sessions_90d = 0
    retained_tokens_30d = 0
    retained_tokens_90d = 0

    for row in rows:
        (
            session_id,
            message_count,
            token_total,
            node_count,
            node_token_total,
            first_message_at,
            last_message_at,
            first_node_at,
            last_node_at,
        ) = row
        timestamps = [
            ts for ts in (first_message_at, last_message_at, first_node_at, last_node_at)
            if ts is not None
        ]
        if not timestamps:
            continue
        first_activity_at = min(float(ts) for ts in (first_message_at, first_node_at) if ts is not None)
        last_activity_at = max(float(ts) for ts in (last_message_at, last_node_at) if ts is not None)
        age_days = max(0.0, (now - last_activity_at) / 86400.0)
        # Bound (not foreground): protect the live session from retention
        # bookkeeping while the engine may still be writing to it.
        protected = session_id == getattr(engine, "_session_id", "")
        total_footprint_tokens = int(token_total) + int(node_token_total)
        if protected:
            protected_count += 1
        if age_days >= 30.0:
            stale_sessions_30d += 1
            retained_tokens_30d += total_footprint_tokens
        if age_days >= 90.0:
            stale_sessions_90d += 1
            retained_tokens_90d += total_footprint_tokens
        sessions.append(
            {
                "session_id": session_id,
                "protected": protected,
                "message_count": int(message_count),
                "node_count": int(node_count),
                "token_total": total_footprint_tokens,
                "raw_token_total": int(token_total),
                "summary_token_total": int(node_token_total),
                "first_activity_at": float(first_activity_at),
                "last_activity_at": float(last_activity_at),
                "age_days": age_days,
            }
        )

    sessions.sort(
        key=lambda item: (
            1 if item["protected"] else 0,
            0 if item["age_days"] >= 30.0 else 1,
            -item["token_total"],
            -item["node_count"],
            -item["message_count"],
            item["last_activity_at"],
            item["session_id"],
        )
    )

    return {
        "error": None,
        "sessions": sessions,
        "sessions_analyzed": len(sessions),
        "stale_sessions_30d": stale_sessions_30d,
        "stale_sessions_90d": stale_sessions_90d,
        "retained_tokens_30d": retained_tokens_30d,
        "retained_tokens_90d": retained_tokens_90d,
        "protected_count": protected_count,
    }


def _rotate_text(engine) -> str:
    preview = engine.rotate_active_session(apply=False)
    if not preview.get("ok"):
        reason = preview.get("reason", "unknown")
        lines = [
            "LCM rotate",
            "status: refused",
            f"reason: {reason}",
        ]
        session_id = preview.get("session_id")
        if session_id:
            lines.append(f"session_id: {session_id}")
        lines.append("note: read-only preview — no changes were made")
        return "\n".join(lines)

    backup_path = engine.rotate_backup_path()
    lines = [
        "LCM rotate",
        f"status: {'noop' if preview.get('noop') else 'preview'}",
        f"session_id: {preview['session_id']}",
        f"conversation_id: {preview['conversation_id']}",
        f"total_message_count: {preview['total_message_count']}",
        f"fresh_tail_count: {preview['fresh_tail_count']}",
        f"fresh_tail_max_tokens: {preview['fresh_tail_max_tokens']}",
        f"effective_fresh_tail_count: {preview['effective_fresh_tail_count']}",
        f"effective_fresh_tail_tokens: {preview['effective_fresh_tail_tokens']}",
        f"pre_tail_message_count: {preview.get('pre_tail_message_count', 0)}",
        f"current_frontier_store_id: {preview['current_frontier_store_id']}",
        f"new_frontier_store_id: {preview['new_frontier_store_id']}",
        f"rotate_backup_path: {backup_path}",
    ]
    if preview.get("noop"):
        lines.append(f"reason: {preview.get('reason', 'no_change')}")
        lines.append("note: read-only preview — rotate apply would be a no-op for this session")
        lines.append("note: if an earlier LCM-X already rotated this session and Hermes restarted since, compaction can stop on the rows below that frontier and /compress here N will not repair it: start a new session with /new (raw rows stay recoverable via lcm_load_session; in-place fix tracked in #1184)")
    else:
        lines.append("note: read-only preview — on Hermes, use `/compress here N` to compact (rotate apply is refused, #1141)")
        lines.append("note: if an earlier LCM-X already rotated this session and Hermes restarted since, compaction can stop on the rows below that frontier and /compress here N will not repair it: start a new session with /new (raw rows stay recoverable via lcm_load_session; in-place fix tracked in #1184)")
        lines.append("note: pre-tail raw messages remain in the store and recoverable via lcm_load_session")
    return "\n".join(lines)


def _rotate_apply_text(engine) -> str:
    return "\n".join([
        "LCM rotate apply",
        "status: refused",
        "reason: host_owns_transcript",
        "note: Hermes reloads its own transcript after a restart, so advancing the frontier without summaries leaves rows LCM-X cannot map (#1141)",
        "note: use `/compress here N` to summarise everything except the most recent N messages",
        "note: if an earlier LCM-X already rotated this session and Hermes restarted since, compaction can stop on the rows below that frontier and /compress here N will not repair it: start a new session with /new (raw rows stay recoverable via lcm_load_session; in-place fix tracked in #1184)",
        "note: no backup was created and no lifecycle state was changed",
    ])


def _rotate_apply_unchecked(engine) -> str:
    # Kept for hosts that rebuild the context from the store.
    # Pre-flight refusal AND noop check before touching disk. This avoids
    # both writing a backup for a session that would refuse and overwriting
    # the previous known-good rolling backup when the apply would be a no-op
    # (e.g., idempotent rerun on an already-rotated session).
    pre = engine.rotate_active_session(apply=False)
    if not pre.get("ok"):
        reason = pre.get("reason", "unknown")
        lines = [
            "LCM rotate apply",
            "status: refused",
            f"reason: {reason}",
        ]
        session_id = pre.get("session_id")
        if session_id:
            lines.append(f"session_id: {session_id}")
        lines.append("note: rotate apply refused; no backup was created and no lifecycle state was changed")
        return "\n".join(lines)

    if pre.get("noop"):
        # Surface the same shape as a successful apply but with status:noop so
        # operators get the standard fields without a fresh backup write
        # destroying the previous known-good snapshot.
        lines = [
            "LCM rotate apply",
            "status: noop",
            f"session_id: {pre['session_id']}",
            f"conversation_id: {pre['conversation_id']}",
            f"total_message_count: {pre['total_message_count']}",
            f"fresh_tail_count: {pre['fresh_tail_count']}",
            f"fresh_tail_max_tokens: {pre['fresh_tail_max_tokens']}",
            f"effective_fresh_tail_count: {pre['effective_fresh_tail_count']}",
            f"effective_fresh_tail_tokens: {pre['effective_fresh_tail_tokens']}",
            f"pre_tail_message_count: {pre.get('pre_tail_message_count', 0)}",
            f"previous_frontier_store_id: {pre['current_frontier_store_id']}",
            f"new_frontier_store_id: {pre['new_frontier_store_id']}",
            f"reason: {pre.get('reason', 'no_change')}",
            *_externalized_payload_lines(engine),
            "note: rotate is a no-op; rolling backup was not written so the previous rotate-latest snapshot is preserved",
        ]
        return "\n".join(lines)

    backup = rotate_backup_database(engine)
    if not backup["ok"]:
        return "\n".join([
            "LCM rotate apply",
            "status: error",
            f"database_path: {backup['db_path']}",
            f"error: backup failed: {backup['error']}",
            "note: rotate apply aborted before any lifecycle mutation",
        ])

    result = engine.rotate_active_session(apply=True)
    if not result.get("ok"):
        return "\n".join([
            "LCM rotate apply",
            "status: refused",
            f"reason: {result.get('reason', 'unknown')}",
            f"rotate_backup_path: {backup['backup_path']}",
            f"rotate_backup_size: {_fmt_size(int(backup['backup_size']))}",
            *_externalized_payload_lines(engine),
            "note: backup was created before rotate refused; lifecycle state unchanged",
        ])

    is_noop = bool(result.get("noop"))
    lines = [
        "LCM rotate apply",
        f"status: {'noop' if is_noop else 'ok'}",
        f"session_id: {result['session_id']}",
        f"conversation_id: {result['conversation_id']}",
        f"rotate_backup_path: {backup['backup_path']}",
        f"rotate_backup_size: {_fmt_size(int(backup['backup_size']))}",
        *_externalized_payload_lines(engine),
        f"total_message_count: {result['total_message_count']}",
        f"fresh_tail_count: {result['fresh_tail_count']}",
        f"fresh_tail_max_tokens: {result['fresh_tail_max_tokens']}",
        f"effective_fresh_tail_count: {result['effective_fresh_tail_count']}",
        f"effective_fresh_tail_tokens: {result['effective_fresh_tail_tokens']}",
        f"pre_tail_message_count: {result.get('pre_tail_message_count', 0)}",
        f"previous_frontier_store_id: {result['current_frontier_store_id']}",
        f"new_frontier_store_id: {result.get('applied_frontier_store_id', result['new_frontier_store_id'])}",
    ]
    if is_noop:
        lines.append(f"reason: {result.get('reason', 'no_change')}")
        lines.append("note: lifecycle state already at or ahead of the target frontier")
    else:
        lines.append("note: pre-tail raw messages remain in the store and recoverable via lcm_load_session")
        lines.append("note: rolling backup overwrites the previous rotate-latest slot")
    return "\n".join(lines)


def _scan_fts_repair(engine) -> dict[str, Any]:
    checks: dict[str, dict[str, Any]] = {}
    specs = {
        "messages_fts": build_message_fts_spec(),
        "nodes_fts": build_nodes_fts_spec(),
    }
    store = engine._store
    conn = store.connection
    for label, spec in specs.items():
        try:
            structural_needs_repair = external_content_fts_needs_repair(conn, spec)
            # #2345: the integrity check's SAVEPOINT/ROLLBACK TO must not interleave
            # with a foreground ingest's rows on this shared connection.
            with store._write_lock:
                integrity_check = check_external_content_fts_integrity(conn, spec)
            integrity_status = str(integrity_check.get("status") or "fail")
            needs_repair = structural_needs_repair or integrity_status == "fail"
            content_count = int(conn.execute(
                f"SELECT COUNT(*) FROM {spec.content_table}"
            ).fetchone()[0])
            try:
                fts_count = int(conn.execute(f"SELECT COUNT(*) FROM {spec.table_name}").fetchone()[0])
            except sqlite3.Error:
                fts_count = None
            checks[label] = {
                "ok": not needs_repair,
                "needs_repair": needs_repair,
                "content_rows": content_count,
                "fts_rows": fts_count,
                "integrity_status": integrity_status,
                "integrity_detail": integrity_check.get("detail"),
                "error": None,
            }
        except Exception as exc:  # pragma: no cover - defensive
            checks[label] = {
                "ok": False,
                "needs_repair": True,
                "content_rows": None,
                "fts_rows": None,
                "integrity_status": "error",
                "integrity_detail": str(exc),
                "error": str(exc),
            }
    return {
        "checks": checks,
        "needs_repair": any(item["needs_repair"] for item in checks.values()),
    }


def _doctor_repair_dispatch(args: list[str], engine) -> str:
    if not args:
        return _doctor_repair_text(engine)
    options = tuple(arg.lower() for arg in args)
    if options not in (("event-index",), ("event-index", "apply")):
        return _help_text(FALLBACK_HELP["doctor"])
    messages = engine._store
    title = "LCM doctor repair event-index"
    apply = options[-1] == "apply"
    if apply:
        title += " apply"
    try:
        if not apply:
            count = messages.connection.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
            return f"{title}\nstatus: dry-run\nmessages: {count}"
        with messages.atomic(immediate=True):
            status = ensure_event_time_index(messages.connection)
    except sqlite3.Error as exc:
        return f"{title}\nstatus: error\nerror: {exc}"
    return f"{title}\nstatus: {status}"


def _doctor_repair_text(engine) -> str:
    scan = _scan_fts_repair(engine)
    lines = [
        "LCM doctor repair",
        f"status: {'repair-needed' if scan['needs_repair'] else 'ok'}",
    ]
    for label, item in scan["checks"].items():
        state = "repair-needed" if item["needs_repair"] else "ok"
        lines.append(f"{label}: {state}")
        if item["error"]:
            lines.append(f"{label}_error: {item['error']}")
        else:
            lines.append(f"{label}_content_rows: {item['content_rows']}")
            lines.append(f"{label}_fts_rows: {item['fts_rows']}")
            lines.append(f"{label}_integrity_status: {item['integrity_status']}")
    lines.append("note: read-only scan only — no FTS tables were repaired")
    if scan["needs_repair"]:
        lines.append("note: use `/lcm doctor repair apply` to create a backup and repair FTS indexes")
    return "\n".join(lines)


def _doctor_repair_apply_text(engine) -> str:
    backup = backup_database(engine)
    if not backup["ok"]:
        return "\n".join([
            "LCM doctor repair apply",
            "status: error",
            f"database_path: {backup['db_path']}",
            f"error: backup failed: {backup['error']}",
            "note: repair apply aborted before any FTS tables were repaired",
        ])

    # Stop this store's background integrity scans first: otherwise a scan still
    # mid-flight can error out (or re-check) after the repair commits and re-write
    # a fresh fts_integrity_failed marker, reproducing F1's stuck false-positive
    # via a race (F3).
    # A running stem worker has already read its reset flag. Join before taking the lock its next job may need.
    join_background_integrity_scans(stop=True, only=engine._store.connection)

    store = engine._store
    conn = store.connection
    optional = [build_message_stem_fts_spec(), *([build_message_trigram_fts_spec()] if trigram_supported() else [])]
    try:
        # #2345: the store write lock keeps a concurrent foreground ingest on this
        # shared connection out of these transactions. The FTS helpers own their
        # own BEGIN/COMMIT; the stem setup joins the store's transaction owner.
        with store._write_lock:
            messages_result = repair_external_content_fts(conn, build_message_fts_spec())
            nodes_result = repair_external_content_fts(conn, build_nodes_fts_spec())
            with store.atomic(immediate=True):
                for spec in optional:
                    if spec.partial:
                        drop_trigrams(conn)
                    _create_stem_fts(conn, spec)
                    conn.execute("INSERT OR REPLACE INTO metadata VALUES(?, 'backfilling')", (spec.state_key + "_state",))
                    if not spec.partial:
                        conn.execute("INSERT OR REPLACE INTO metadata VALUES('fts_stem_reset','1')")
            dispatch_background_stem_backfill(conn, optional[0])
            if trigram_supported():
                _failed_trigrams.discard(store.db_identity)
                store._setup_trigrams()  # Restore this writer's TEMP triggers and queue the new index.
    except sqlite3.Error as exc:
        return "\n".join([
            "LCM doctor repair apply",
            "status: error",
            f"database_path: {backup['db_path']}",
            f"backup_path: {backup['backup_path']}",
            f"backup_size: {_fmt_size(int(backup['backup_size']))}",
            f"error: FTS repair failed: {exc}",
            "note: backup was created before repair apply",
        ])

    return "\n".join([
        "LCM doctor repair apply",
        "status: ok",
        f"database_path: {backup['db_path']}",
        f"backup_path: {backup['backup_path']}",
        f"backup_size: {_fmt_size(int(backup['backup_size']))}",
        f"messages_fts_rebuilt: {_fmt_bool(messages_result['rebuilt'])}",
        f"messages_fts_triggers_recreated: {_fmt_bool(messages_result['triggers_recreated'])}",
        f"messages_fts_degraded: {_fmt_bool(messages_result['degraded'])}",
        f"nodes_fts_rebuilt: {_fmt_bool(nodes_result['rebuilt'])}",
        f"nodes_fts_triggers_recreated: {_fmt_bool(nodes_result['triggers_recreated'])}",
        f"nodes_fts_degraded: {_fmt_bool(nodes_result['degraded'])}",
        "note: backup created before repair apply",
    ])


def _doctor_repair_stuck_window_text(engine) -> str:
    from .stuck_window import command

    return command(engine)


def _doctor_repair_stuck_window_apply_text(engine) -> str:
    from .stuck_window import command

    return command(engine, apply=True)


def _doctor_repair_level3_text(engine) -> str:
    """#667: read-only report of level 3 fragment nodes and their condensed ancestors."""
    scan = scan_level3_fragments(engine)
    flagged = scan["flagged"]
    detection = f"truncation marker, at most {scan['bound_tokens']} tokens"
    if scan["provenance_table"]:
        detection += "; the recorded level where the node has one"
    lines = [
        "LCM doctor repair level3",
        f"status: {'repair-needed' if flagged else 'ok'}",
        f"detection: {detection}",
        f"flagged_leaves: {sum(item['leaf'] for item in flagged)}",
        f"flagged_nodes: {sum(not item['leaf'] for item in flagged)}",
        f"affected_ancestors: {len(scan['ancestors'])}",
    ]
    for session_id, counts in scan["sessions"].items():
        by_depth = ", ".join(f"d{depth}={count}" for depth, count in counts["ancestors_by_depth"].items())
        lines.append(
            f"session {session_id}: flagged_leaves={counts['flagged_leaves']} "
            f"flagged_nodes={counts['flagged_nodes']} ancestors_by_depth={by_depth or 'none'}"
        )
    for item in flagged:
        label = "raw_rows_stored" if item["leaf"] else "source_nodes_stored"
        complete = bool(item["sources"]) and item["sources_stored"] == item["sources"]
        lines.append(
            f"node {item['node_id']} (session {item['session_id']}, d{item['depth']}): "
            f"{label}={_fmt_bool(complete)} ({item['sources_stored']}/{item['sources']})"
        )
    lines.append("note: read-only scan only — nothing was changed")
    return "\n".join(lines)


def _doctor_repair_level3_apply_text(engine) -> str:
    """Report in-place repair outcomes, totals, and a second scan."""
    join_background_integrity_scans(stop=True, only=engine._store.connection)
    result = repair_level3_fragments(engine)
    lines = ["LCM doctor repair level3 apply", f"status: {result['status']}"]
    if result["reason"]:
        lines.append(f"reason: {result['reason']}")
    backup = result["backup"]
    if backup and backup["ok"]:
        lines += [f"backup_path: {backup['backup_path']}", f"backup_size: {_fmt_size(int(backup['backup_size']))}"]
    elif backup is None and result["groups"]:
        lines.append("backup: none (no repaired text was saved)")
    for number, group in enumerate(result["groups"], 1):
        head = f"group {number} (session {group['session_id']}, top node {group['top']}): {group['outcome']}"
        if group["outcome"] == "repaired":
            nodes = ", ".join(
                f"node {node_id} d{depth} {kind} -> level {group['levels'][node_id]}"
                for node_id, depth, kind in group["nodes"])
            lines.append(f"{head} — {nodes} (ids and links unchanged)")
        else:
            lines.append(f"{head} — {group['reason']}")
    outcomes = Counter(group["outcome"] for group in result["groups"])
    lines += [
        f"groups_repaired: {outcomes['repaired']}",
        f"groups_skipped: {outcomes['skipped']}",
        f"groups_rolled_back: {outcomes['rolled back']}",
        f"groups_error: {outcomes['error']}",
        f"nodes_repaired: {sum(len(g['nodes']) for g in result['groups'] if g['outcome'] == 'repaired')}",
        f"summariser_calls: {result['calls']}",
        f"rollups_scheduled: {result['rollups_scheduled']}",
    ]
    second = result.get("second_scan")
    if second is not None:
        lines.append(
            f"second_scan: flagged_leaves={sum(i['leaf'] for i in second['flagged'])} "
            f"flagged_nodes={sum(not i['leaf'] for i in second['flagged'])} "
            f"affected_ancestors={len(second['ancestors'])}"
        )
    lines.append("note: raw rows are never changed; a rerun repairs whatever the scan still finds")
    lines.append("note: run apply while the agent is idle; a condensation in another process that finishes during "
                 "the apply can still build a parent on the old fragment text (no data is lost; that parent is as it "
                 "would have been without the repair)")
    return "\n".join(lines)


def _classify_schema_stamp(db_path: Path) -> dict[str, Any]:
    """Open the DB independently (read-only) and classify a too-new stamp.

    Doctor must work even when the engine store refused to open the stamped DB,
    so this uses a fresh read-only connection keyed on the path rather than the
    engine's own connection.
    """
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        return remediate_interim_schema_stamp(conn, apply=False)
    finally:
        conn.close()


def _schema_stamp_note(plan: dict[str, Any]) -> str:
    status = plan["status"]
    if status == "noop":
        return f"note: schema_version is already v{plan['target_version']}; nothing to repair"
    if status == "refused":
        return (
            "note: schema is genuinely newer than this build — refusing to "
            "downgrade; restore a pre-upgrade backup (.db/-wal/-shm) instead"
        )
    return (
        "note: use `/lcm doctor repair schema-stamp apply` to create a backup "
        f"and reset the stamp to v{plan['target_version']}"
    )


def _schema_stamp_drop_lines(plan: dict[str, Any], *, applied: bool) -> list[str]:
    """Per-early-feature-table lines: what was (or would be) dropped + why."""
    verb = "dropped" if applied else "would_drop"
    lines: list[str] = []
    for family in plan.get("drop_plan") or []:
        hint = family["rebuild_hint"]
        for table in family["tables"]:
            lines.append(f"{verb}: {table} ({hint})")
    return lines


def _doctor_repair_schema_stamp_text(engine) -> str:
    from .retrieval_core import _store_resolved_db_path

    db_path = _store_resolved_db_path(engine._store)
    lines = ["LCM doctor repair schema-stamp"]
    if not db_path.exists():
        return "\n".join([
            *lines,
            "status: error",
            f"database_path: {db_path}",
            "error: database file does not exist",
        ])
    try:
        plan = _classify_schema_stamp(db_path)
    except sqlite3.Error as exc:  # pragma: no cover - defensive
        return "\n".join([
            *lines,
            "status: error",
            f"database_path: {db_path}",
            f"error: schema-stamp scan failed: {exc}",
        ])
    status = "repair-needed" if plan["status"] == "dry-run" else plan["status"]
    return "\n".join([
        *lines,
        f"status: {status}",
        f"database_path: {db_path}",
        f"stored_schema_version: {plan['current_version']}",
        f"target_schema_version: {plan['target_version']}",
        f"classification: {plan['classification'] or 'none'}",
        *_schema_stamp_drop_lines(plan, applied=False),
        "note: read-only scan only — no schema changes were made",
        _schema_stamp_note(plan),
    ])


def _doctor_repair_schema_stamp_apply_text(engine) -> str:
    from .retrieval_core import _store_resolved_db_path

    db_path = _store_resolved_db_path(engine._store)
    lines = ["LCM doctor repair schema-stamp apply"]
    if not db_path.exists():
        return "\n".join([
            *lines,
            "status: error",
            f"database_path: {db_path}",
            "error: database file does not exist",
        ])

    # Classify first so a genuinely-newer or already-current DB never triggers a
    # pointless backup or any mutation.
    try:
        plan = _classify_schema_stamp(db_path)
    except sqlite3.Error as exc:  # pragma: no cover - defensive
        return "\n".join([
            *lines,
            "status: error",
            f"database_path: {db_path}",
            f"error: schema-stamp scan failed: {exc}",
        ])
    if plan["status"] != "dry-run":
        return "\n".join([
            *lines,
            f"status: {plan['status']}",
            f"database_path: {db_path}",
            f"stored_schema_version: {plan['current_version']}",
            f"target_schema_version: {plan['target_version']}",
            f"classification: {plan['classification'] or 'none'}",
            _schema_stamp_note(plan),
        ])

    backup = backup_database(engine)
    if not backup["ok"]:
        return "\n".join([
            *lines,
            "status: error",
            f"database_path: {backup['db_path']}",
            f"error: backup failed: {backup['error']}",
            "note: schema-stamp apply aborted before any schema change",
        ])

    conn = writer_connection(str(db_path))
    try:
        result = remediate_interim_schema_stamp(conn, apply=True)
    except sqlite3.Error as exc:
        return "\n".join([
            *lines,
            "status: error",
            f"database_path: {backup['db_path']}",
            f"backup_path: {backup['backup_path']}",
            f"backup_size: {_fmt_size(int(backup['backup_size']))}",
            f"error: schema-stamp reset failed: {exc}",
            "note: backup was created before schema-stamp apply",
        ])
    finally:
        conn.close()

    dropped = result.get("dropped_tables") or []
    return "\n".join([
        *lines,
        f"status: {result['status']}",
        f"database_path: {backup['db_path']}",
        f"backup_path: {backup['backup_path']}",
        f"backup_size: {_fmt_size(int(backup['backup_size']))}",
        f"stored_schema_version: {result['current_version']}",
        f"schema_version_reset_to: {result['target_version']}",
        f"classification: {result['classification']}",
        f"applied: {_fmt_bool(bool(result['applied']))}",
        f"dropped_feature_tables: {len(dropped)}",
        *_schema_stamp_drop_lines(result, applied=True),
        "note: backup created before schema-stamp apply",
        *(
            ["note: dropped tables are derived caches — rebuild them with the "
             "commands above; no lossless message/summary data was affected"]
            if dropped else []
        ),
    ])


def _doctor_source_text(engine) -> str:
    try:
        plan = engine._store.get_source_normalization_plan()
    except Exception as exc:  # pragma: no cover - defensive
        return "\n".join([
            "LCM doctor source",
            "status: error",
            f"error: source-lineage scan failed: {exc}",
            "note: read-only scan only — no source rows were updated",
        ])

    stats = plan["stats_before"]
    would_update = int(plan["would_update_messages"])
    lines = [
        "LCM doctor source",
        f"status: {'normalization-needed' if would_update else 'ok'}",
        f"messages_total: {stats['messages_total']}",
        f"attributed_messages: {stats['attributed_messages']}",
        f"unknown_messages: {stats['normalized_unknown_messages']}",
        f"legacy_blank_messages: {stats['legacy_blank_source_messages']}",
        f"effective_unknown_messages: {stats['effective_unknown_messages']}",
        f"target_source: {plan['target_source']}",
        f"would_update_messages: {would_update}",
        f"affected_sessions: {plan['affected_sessions']}",
        "note: read-only scan only — no source rows were updated",
    ]
    if would_update:
        lines.append(
            "note: use `/lcm doctor source apply` to create a backup and normalize legacy blank-source rows"
        )
    else:
        lines.append("note: no legacy blank-source rows need normalization")
    return "\n".join(lines)


def _doctor_source_apply_text(engine) -> str:
    try:
        plan = engine._store.get_source_normalization_plan()
    except Exception as exc:  # pragma: no cover - defensive
        return "\n".join([
            "LCM doctor source apply",
            "status: error",
            f"error: source-lineage scan failed: {exc}",
            "note: source normalization apply aborted before any rows were updated",
        ])

    if int(plan["would_update_messages"]) == 0:
        stats = plan["stats_before"]
        return "\n".join([
            "LCM doctor source apply",
            "status: ok",
            f"target_source: {plan['target_source']}",
            "updated_messages: 0",
            f"legacy_blank_before: {stats['legacy_blank_source_messages']}",
            f"legacy_blank_after: {stats['legacy_blank_source_messages']}",
            "note: no legacy blank-source rows needed normalization",
        ])

    backup = backup_database(engine)
    if not backup["ok"]:
        return "\n".join([
            "LCM doctor source apply",
            "status: error",
            f"database_path: {backup['db_path']}",
            f"error: backup failed: {backup['error']}",
            "note: source normalization apply aborted before any rows were updated",
        ])

    try:
        result = engine._store.normalize_legacy_blank_sources()
    except sqlite3.Error as exc:
        return "\n".join([
            "LCM doctor source apply",
            "status: error",
            f"database_path: {backup['db_path']}",
            f"backup_path: {backup['backup_path']}",
            f"backup_size: {_fmt_size(int(backup['backup_size']))}",
            f"error: source normalization failed: {exc}",
            "note: backup was created before source normalization apply",
        ])

    before = result["stats_before"]
    after = result["stats_after"]
    return "\n".join([
        "LCM doctor source apply",
        "status: ok",
        f"database_path: {backup['db_path']}",
        f"backup_path: {backup['backup_path']}",
        f"backup_size: {_fmt_size(int(backup['backup_size']))}",
        f"target_source: {result['target_source']}",
        f"updated_messages: {result['updated_messages']}",
        f"legacy_blank_before: {before['legacy_blank_source_messages']}",
        f"legacy_blank_after: {after['legacy_blank_source_messages']}",
        f"unknown_before: {before['normalized_unknown_messages']}",
        f"unknown_after: {after['normalized_unknown_messages']}",
        "note: backup created before source normalization apply",
    ])


def _doctor_clean_text(engine) -> str:
    scan = _scan_clean_candidates(engine)
    if scan["error"]:
        return "\n".join([
            "LCM doctor clean",
            "status: error",
            f"error: {scan['error']}",
            "note: read-only scan only — no rows were deleted",
        ])

    candidates = scan["candidates"]
    lines = [
        "LCM doctor clean",
        "Run clean apply only while the agent is quiet. Rebuilding search can pause writes for more than two seconds.",
        f"status: {'candidates-found' if candidates else 'ok'}",
        f"candidate_sessions: {len(candidates)}",
        f"ignored_pattern_matches: {scan['ignored_count']}",
        f"stateless_pattern_matches: {scan['stateless_count']}",
    ]
    try:
        lines.append(_clean_files(engine, scan)[2])
    except (OSError, ValueError) as exc:
        lines.append(f"Could not count saved files: {exc}")
    if scan["protected_count"]:
        lines.append(f"protected_sessions_skipped: {scan['protected_count']}")

    if not candidates:
        lines.append("result: no obvious junk/noise session candidates detected")
        return "\n".join(lines)

    lines.append("candidates:")
    for item in candidates[:20]:
        classes = ", ".join(item["classes"])
        lines.append(
            "- "
            f"{item['session_id']} | class={classes} | messages={item['message_count']} | "
            f"nodes={item['node_count']} | tokens={item['token_total']}"
        )
    if len(candidates) > 20:
        lines.append(f"... {len(candidates) - 20} more candidate session(s) omitted")
    lines.append("note: best-effort stored-session scan only — platform-only matches may not be reconstructable from the SQLite state")
    lines.append("note: read-only scan only — no rows were deleted")
    lines.append("note: use `/lcm doctor clean apply` only after a backup-first review of these safe candidates")
    return "\n".join(lines)


def _doctor_retention_text(engine) -> str:
    scan = _scan_retention_candidates(engine)
    if scan["error"]:
        return "\n".join([
            "LCM doctor retention",
            "status: error",
            f"error: {scan['error']}",
            "note: read-only analysis only — no rows were deleted",
        ])

    sessions = scan["sessions"]
    lines = [
        "LCM doctor retention",
        f"status: {'analysis-ready' if sessions else 'ok'}",
        f"sessions_analyzed: {scan['sessions_analyzed']}",
        f"stale_sessions_30d: {scan['stale_sessions_30d']}",
        f"stale_sessions_90d: {scan['stale_sessions_90d']}",
        f"retained_tokens_30d: {scan['retained_tokens_30d']}",
        f"retained_tokens_90d: {scan['retained_tokens_90d']}",
    ]
    if scan["protected_count"]:
        lines.append(f"protected_sessions: {scan['protected_count']}")

    if not sessions:
        lines.append("result: no stored sessions found for retention analysis")
        lines.append("note: read-only analysis only — no rows were deleted")
        return "\n".join(lines)

    lines.append("retention_candidates:")
    for item in sessions[:20]:
        lines.append(
            "- "
            f"{item['session_id']} | protected={'yes' if item['protected'] else 'no'} | "
            f"messages={item['message_count']} | nodes={item['node_count']} | "
            f"tokens={item['token_total']} | age_days={item['age_days']:.1f}"
        )
    if len(sessions) > 20:
        lines.append(f"... {len(sessions) - 20} more session(s) omitted")
    lines.append("note: retention analysis is scoped to the active session only")
    lines.append("note: stale sessions are listed before fresh ones; within each bucket, candidates are sorted by footprint (tokens/nodes/messages), with protected current-session entries listed after non-protected ones")
    lines.append("note: read-only analysis only — no rows were deleted")
    lines.append("note: if you prune later, create a safety snapshot first with `/lcm backup`")
    lines.append("note: for whole-database archive-first retention of summarized raw rows, "
                 "see `/lcm doctor retention archive`")
    return "\n".join(lines)


def _archive_bytes_label(value: int) -> str:
    if value >= 1_000_000:
        return f"{value} (~{value / 1_000_000:.1f} MB)"
    if value >= 1_000:
        return f"{value} (~{value / 1_000:.1f} kB)"
    return str(value)


def _doctor_retention_archive_text(engine) -> str:
    days: int | None = None
    scan = scan_archive_candidates(engine, days=days)
    lines = ["LCM doctor retention archive"]
    if scan["error"]:
        lines += [
            "status: error", f"error: {scan['error']}",
                  "note: read-only preview — no rows were deleted"]
        return "\n".join(lines)
    lines += [
        "status: preview",
        f"database_path: {engine._store.db_path}",
        f"retention_days: {scan['days']}",
        f"sessions_total: {scan['sessions_total']}",
        f"protected_sessions: {scan['protected_sessions']}",
        f"eligible_sessions: {len(scan['candidates'])}",
        f"eligible_messages: {scan['candidate_messages']}",
        f"eligible_content_bytes: {_archive_bytes_label(scan['candidate_content_bytes'])}",
        f"existing_archives: {scan['archive_files']} file(s), "
        f"{_archive_bytes_label(scan['archive_bytes'])} under {scan['archive_dir']}",
    ]
    if scan["excluded"]:
        lines.append("excluded: " + ", ".join(
            f"{reason}={count}" for reason, count in scan["excluded"].items()))
    if scan["candidates"]:
        lines.append("eligible_sessions (oldest first):")
        for item in scan["candidates"][:MAX_PREVIEW_CANDIDATES]:
            lines.append(
                f"  - {item['session_id']}: messages={item['message_count']} "
                f"tokens={item['token_total']} bytes~={item['content_bytes']} "
                f"age_days={item['age_days']:.1f} conversation={item['conversation_id']}"
            )
        if len(scan["candidates"]) > MAX_PREVIEW_CANDIDATES:
            lines.append(f"  ... {len(scan['candidates']) - MAX_PREVIEW_CANDIDATES} more")
    else:
        lines.append("result: no sessions are eligible for retention archiving")
    fp = scan_db_footprint(engine)
    lines.append("footprint:")
    lines.append(f"  db_file: {fp['file_bytes']} bytes ({fp['page_count']} pages, "
                 f"{fp['freelist_pages']} free, auto_vacuum={fp['auto_vacuum']})")
    if fp["error"]:
        lines.append(f"  error: {fp['error']}")
    if fp["source"] == "dbstat":
        for item in fp["tables"][:10]:
            lines.append(f"  - {item['name']}: {item['bytes']} bytes")
    else:
        lines.append("  per-table breakdown unavailable (dbstat compiled out or locked); "
                     "file-level facts only")
    if fp["payload_status"] == "unavailable":
        lines.append(f"  externalized_payloads: unavailable ({fp['payload_error']})")
    else:
        lines.append(f"  externalized_payloads: {fp['payload_files']} file(s), "
                     f"{_archive_bytes_label(fp['payload_bytes'])} under {fp['payload_dir']}")
    lines += [
        "note: read-only preview — nothing was deleted or modified",
        "note: eligibility requires every raw row covered by a summary node, below the "
        "published frontier, unpinned, assertion-free, aged, and unbound",
        "note: per-table bytes are dbstat page counts x page_size; the payload store holds "
        "externalized tool output that lives outside lcm.db",
        "note: no row-deleting apply ships in this build; there is no supported store "
        "reset (/lcm rotate is a read-only preview; its apply is refused, #1141)",
    ]
    return "\n".join(lines)


def _shared_summaries(conn, scope):
    # Propagate both sets of owners up the tree before deleting even the first leaf.
    conn.execute("CREATE TEMP TABLE IF NOT EXISTS clean_shared(id INTEGER PRIMARY KEY)")
    conn.execute("DELETE FROM clean_shared")
    if "source_ids" in {r[1] for r in conn.execute("PRAGMA table_info(summary_nodes)")}:
        conn.execute(f"""INSERT INTO clean_shared WITH RECURSIVE
            edges(parent,kind,child) AS MATERIALIZED (
                SELECT node_id,source_type,j.value FROM summary_nodes,json_each(source_ids) j),
            owners(id,removed) AS (
                SELECT node_id,session_id IN (SELECT session_id FROM {scope}) FROM summary_nodes
                UNION SELECT parent,session_id IN (SELECT session_id FROM {scope})
                    FROM edges JOIN messages ON store_id=child WHERE kind='messages'
                UNION SELECT parent,removed FROM edges JOIN owners ON child=owners.id WHERE kind='nodes')
            SELECT id FROM owners GROUP BY id HAVING min(removed)<>max(removed)""")
    return conn.execute("SELECT count(*) FROM clean_shared").fetchone()[0]


def _file_owner(path):
    if externalize.is_generated_payload_ref_name(path.name) and not path.is_symlink() and path.is_file():
        with suppress(OSError, ValueError), path.open("rb") as stream:
            _, fields, content, _ = externalize._read_externalized_payload_metadata_prefix_from_handle(
                stream, max_read_bytes=externalize._EXTERNALIZED_SEARCH_HEADER_BYTES)
            if content and fields.get("kind"):
                return fields.get("session_id")


def _clean_files(engine, scan):
    directory = externalize.get_large_output_storage_dir(
        engine._config, getattr(engine, "_hermes_home", ""), create=False)
    files = {}
    count = size = 0
    for path in directory.glob("*.json"):
        owner = _file_owner(path)
        if owner in scan["sessions"]:
            files[path.name] = owner
        elif owner:
            size += path.stat().st_size
            count += 1
    return directory, files, (f"No chat in this database owns {count} file(s), {size} bytes in {directory}. "
                              "They stay in place because another database may use them.")


def _file_forms(name):
    # A call id may contain quotes or backslashes. Arguments are JSON inside the tool_calls JSON.
    forms = {name}
    for _ in range(2):
        forms |= {json.dumps(n, ensure_ascii=a)[1:-1] for n in forms for a in (False, True)}
    return forms


def _still_named(conn, table, fields, scan, after=0):
    where = " OR ".join(f"instr({field},'.json')" for field in fields)
    for row in conn.execute(f"SELECT {','.join(fields)} FROM {table} WHERE rowid>? AND ({where})", (after,)):
        for text in row:
            if text:
                scan(text)


def _finish_clean(engine, directory, backup, files):
    # After commit, check the header again in case a rotation changed the owner before a retry.
    store, folder = engine._store, Path(str(backup) + ".files")
    moved = kept = 0
    failed = {}
    # The generated suffix survives JSON quoting. Check the full name only for a matching suffix.
    by_suffix = {}
    if isinstance(files, dict):
        for name in files:
            by_suffix.setdefault(name.rsplit("_", 1)[-1], []).append((name, tuple(_file_forms(name))))
    found = set()

    def scan(text):
        for match in re.finditer(r"_([0-9a-f]+\.json)", text):
            for name, forms in by_suffix.get(match[1], ()):
                if text.endswith(forms, 0, match.end()):
                    found.add(name)

    if by_suffix:
        # A separate reader leaves ingest free to append. Catch up after BEGIN IMMEDIATE.
        with closing(sqlite3.connect(Path(store.db_path).resolve().as_uri() + "?mode=ro", uri=True)) as reader:
            reader.execute("BEGIN")
            high = reader.execute("SELECT coalesce(max(store_id),0) FROM messages").fetchone()[0]
            _still_named(reader, "messages", ("content", "tool_calls"), scan)
    with store.atomic(immediate=True):
        conn = store.connection
        if not folder.is_dir() or not isinstance(files, dict):
            conn.execute("DELETE FROM metadata WHERE key='clean_files_pending'")
            return f"Backup folder {folder} or ownership details missing. Dropped pending moves. Files left in place."
        if by_suffix:
            _still_named(conn, "messages", ("content", "tool_calls"), scan, high)
            # Repairs and dated summaries can change existing rows, as can prepared files.
            _still_named(conn, "summary_nodes", ("summary", "expand_hint"), scan)
            if get_existing_table_names(conn, ["lcm_rollups"]):
                _still_named(conn, "lcm_rollups", ("summary",), scan)
            for path in prep_file.folder(store.db_path).glob("*.json"):
                if prep_file._OUR_NAMES.fullmatch(path.name):
                    scan(path.read_text(encoding="utf-8", errors="surrogatepass"))
            # _clean_names left only the links needed by surviving chats, including on retry.
            parents = {row[0] for row in conn.execute("SELECT json_extract(value,'$') FROM metadata "
                       "WHERE key GLOB 'rotation_predecessor_session:*' AND json_valid(value)")}
        for name, owner in files.items():
            path = directory / name
            current = _file_owner(path) if path.name == name else None
            if not current or hashlib.sha256(current.encode()).hexdigest() != owner:
                continue
            if current in parents or name in found:
                kept += 1
                continue
            try:
                shutil.move(str(path), str(folder / name))
                moved += 1
            except OSError:
                failed[name] = owner
        if failed:
            store.connection.execute("UPDATE metadata SET value=? WHERE key='clean_files_pending'",
                                     (json.dumps([backup.name, failed]),))
        else:
            store.connection.execute("DELETE FROM metadata WHERE key='clean_files_pending'")
    with store._write_lock:
        conn.execute("VACUUM")
        session_purges_committed(conn, doctor=True)
    return (f"Moved {moved} files to {folder}. Kept {kept} shared files. "
            f"{len(failed)} could not be moved and stayed in place.")


def _clean_names(conn, sessions, conversations):
    # Match the entire key. Session ids can themselves contain colons, wildcards or another session id.
    prefixes = ("compacted_active_replay_snapshot_digests", "session_end_replay_snapshot_digests",
                "native_recovery_replay_snapshot_digests", "compaction_commit_proof", "host_occurrence_snapshot",
                "ignored_active_replay_placeholder_hashes", "ignored_active_replay_placeholder_hash_counts",
                "ignored_active_replay_placeholder_hash_ordinals", "ignored_dependent_reply_hashes",
                "retained_user_anchor", "retained_escape", "folded_tail_lineage", "identity_anchor_carry",
                "session_began", "session_route_names", "compaction_no_progress:v1", "reowned_session_rows",
                "r3a_event_refresh",
                "stuck_window_candidate", "stuck_window_reset")
    conn.executemany(f"DELETE FROM metadata WHERE key IN (SELECT ? || session_id FROM ({sessions}))",
                     [(prefix + ":",) for prefix in prefixes])
    conn.execute(f"""DELETE FROM metadata WHERE key IN (SELECT 'compaction_telemetry:' || conversation_id
        FROM {conversations} WHERE conversation_id NOT IN (SELECT conversation_id FROM lcm_lifecycle_state))""")
    # A surviving child may reach an older file through a chain of compression rotations.
    conn.execute(f"""WITH RECURSIVE links(child,parent) AS (
        SELECT substr(key,length('rotation_predecessor_session:')+1),json_extract(value,'$')
        FROM metadata WHERE key GLOB 'rotation_predecessor_session:*' AND json_valid(value)),
        needed(id) AS (SELECT parent FROM links WHERE child NOT IN ({sessions})
                       UNION SELECT parent FROM links JOIN needed ON child=id)
        DELETE FROM metadata WHERE key IN (SELECT 'rotation_predecessor_session:' || session_id
        FROM ({sessions}) WHERE session_id NOT IN (SELECT id FROM needed WHERE id IS NOT NULL))""")
    if get_existing_table_names(conn, ["lcm_rollup_invalidations"]):
        # The delete trigger itself enqueues one last invalidation for each removed node.
        conn.execute(f"DELETE FROM lcm_rollup_invalidations WHERE scope IN ({sessions}) "
                     "AND scope NOT IN (SELECT session_id FROM summary_nodes)")
    roots = ("SELECT substr(lineage_key,18) FROM host_uid_bindings" if get_existing_table_names(
        conn, ["host_uid_bindings"]) else "SELECT NULL WHERE 0")
    conn.execute(f"DELETE FROM metadata WHERE key IN (SELECT 'host_uid:origin:' || session_id FROM ({sessions}) "
                 f"WHERE session_id NOT IN ({roots}))")
    if get_existing_table_names(conn, ["lineage_marks"]):
        # A rotated session can still need the root's high-water mark to distinguish rollback from replay.
        for prefix in ("session_lineage:", "adopted_from:provisional:", "emission_recovered:provisional:"):
            conn.execute(f"DELETE FROM ledger_meta WHERE key IN (SELECT ? || session_id FROM ({sessions}))", (prefix,))
        conn.execute(f"""DELETE FROM ledger_meta WHERE key GLOB 'emission_recovered:????????????????:*'
            AND substr(key,20,16) NOT GLOB '*[^0-9a-f]*' AND substr(key,37) IN ({sessions})""")
        conn.execute(f"""DELETE FROM lineage_marks WHERE (substr(lineage,1,12)='provisional:'
            OR (substr(lineage,17,1)=':' AND substr(lineage,1,16) NOT GLOB '*[^0-9a-f]*'))
            AND substr(lineage,instr(lineage,':')+1) IN ({sessions})
            AND substr(lineage,instr(lineage,':')+1) NOT IN ({roots})
            AND lineage NOT IN (SELECT value FROM ledger_meta)
            AND lineage NOT IN (SELECT lineage FROM occurrence_bindings)
            AND lineage NOT IN (SELECT lineage FROM ledger_emissions)""")


def _delete_clean_candidates_atomically(engine, session_ids: set[str], *, cleanup=None) -> dict[str, int]:
    """Delete cleanup candidates in one SQLite transaction.

    All LCM tables live in the same SQLite database, but the store, DAG, and
    lifecycle helpers use separate connections and commit internally. Cleanup
    apply is destructive, so do the coordinated deletes on one connection to
    avoid half-cleaned state if a later table delete fails.
    """
    store = engine._store
    conn = store.connection
    # Protect the actively-bound session id, not current_session_id. While a
    # cron tick has rebound the engine, _session_id is the row the engine is
    # actively writing to via lifecycle hooks; deleting it during cleanup
    # would race with that ingest.
    protected = str(getattr(engine, "_session_id", "") or "")
    session_ids = {str(s) for s in session_ids if s and str(s) != protected}
    if not session_ids and cleanup is None:
        return {
            "messages_deleted": 0,
            "nodes_deleted": 0,
            "lifecycle_deleted": 0,
            "lifecycle_skipped": 0,
        }

    # #2345: own the transaction under the store write lock, so a concurrent
    # foreground ingest on this shared connection commits first instead of
    # being rolled back by a failed BEGIN here.
    with session_deletion(store):
        SummaryDAG.stage_delete_session_scope(conn, session_ids)
        scope_table = SummaryDAG.DELETE_SESSION_SCOPE_TABLE
        shared = _shared_summaries(conn, scope_table)
        sessions = f"SELECT session_id FROM {scope_table}"
        messages = f"SELECT store_id FROM messages WHERE session_id IN ({sessions})"
        delete_ingest_ledger_rows(conn, messages)
        delete_message_relations(conn, messages)
        delete_host_uid_bindings(conn, messages)
        delete_message_copy_marks(conn, messages)
        delete_chunk_inflight(conn, messages)
        delete_session_lineage(conn, sessions)
        run_session_purges(conn, sessions, doctor=bool(cleanup))
        msg_cur = delete_message_rows(conn, f"session_id IN ({sessions})")
        nodes_deleted = 0
        purge = getattr(engine, "_purge_embeddings_for_nodes", None)
        while True:
            deleted_ids = SummaryDAG.delete_node_batch(conn, (), staged_scope=True)
            if not deleted_ids:
                break
            nodes_deleted += len(deleted_ids)
            if callable(purge):
                purge(deleted_ids, connection=conn)

        # Telemetry belongs to the conversation. Either end can still belong to a surviving session.
        lifecycle_scope = "temp_lcm_delete_lifecycle_scope"
        conn.execute(f"CREATE TEMP TABLE IF NOT EXISTS {lifecycle_scope}"
                     "(conversation_id TEXT PRIMARY KEY) WITHOUT ROWID")
        conn.execute(f"DELETE FROM {lifecycle_scope}")
        for column in ("current_session", "last_finalized_session"):
            conn.execute(f"INSERT OR IGNORE INTO {lifecycle_scope} SELECT conversation_id FROM lcm_lifecycle_state "
                         f"INDEXED BY idx_lcm_lifecycle_{column} WHERE {column}_id IN ({sessions})")
        scoped_count = conn.execute(f"SELECT count(*) FROM {lifecycle_scope}").fetchone()[0]
        lifecycle_deleted = conn.execute(f"""DELETE FROM lcm_lifecycle_state WHERE conversation_id IN {lifecycle_scope}
            AND (coalesce(current_session_id,'')='' OR current_session_id IN ({sessions}))
            AND (coalesce(last_finalized_session_id,'')='' OR last_finalized_session_id IN ({sessions}))""").rowcount
        lifecycle_skipped = scoped_count - lifecycle_deleted
        if cleanup:
            from .leaf_prep import forget
            from .vector_store import VectorStore
            _clean_names(conn, sessions, lifecycle_scope)
            forget(store.db_path, conn)
            if get_existing_table_names(conn, ["lcm_embedding_meta"]):
                rows = conn.execute("SELECT DISTINCT embedded_id FROM lcm_embedding_meta "
                                    "WHERE embedded_id NOT IN (SELECT node_id FROM summary_nodes)").fetchall()
                for start in range(0, len(rows), 256):
                    VectorStore.purge_embedding_batch_on_connection(conn, [r[0] for r in rows[start:start + 256]])
            indexes = ("messages_fts", "messages_fts_stem", "nodes_fts", "messages_fts_tri")
            for table in get_existing_table_names(conn, indexes):
                conn.execute(f"INSERT INTO {table}({table}) VALUES('rebuild')")
            if getattr(store, "_trigram_usable", False):
                conn.execute("DELETE FROM tri_changes")
            cleanup["shared"] = shared
            # A failed move must not put a deleted contact id back in metadata.
            cleanup["files"] = {n: hashlib.sha256(sid.encode()).hexdigest()
                                for n, sid in cleanup["files"].items() if sid in session_ids}
            conn.execute("INSERT INTO metadata VALUES('clean_files_pending',?)",
                         (json.dumps([cleanup["backup_path"].name, cleanup["files"]]),))
    if not cleanup:
        session_purges_committed(conn)

    return {
        "messages_deleted": msg_cur.rowcount if msg_cur.rowcount is not None else 0,
        "nodes_deleted": nodes_deleted,
        "lifecycle_deleted": lifecycle_deleted,
        "lifecycle_skipped": lifecycle_skipped,
    }


def _doctor_clean_apply_text(engine) -> str:
    if not getattr(getattr(engine, "_config", None), "doctor_clean_apply_enabled", False):
        return "\n".join([
            "LCM doctor clean apply",
            "status: denied",
            "error: destructive cleanup is disabled by default",
            "note: set LCM_DOCTOR_CLEAN_APPLY_ENABLED=true only in trusted operator environments",
            "note: no rows were deleted",
        ])

    scan = _scan_clean_candidates(engine)
    if scan["error"]:
        return "\n".join([
            "LCM doctor clean apply",
            "status: error",
            f"error: {scan['error']}",
            "note: cleanup apply aborted before any rows were deleted",
        ])

    candidates = [item for item in scan["candidates"]
                  if not item["session_id"].startswith(SIDECAR_SESSION_PREFIX)]
    store, conn, resumed = engine._store, engine._store.connection, ""
    try:
        size = conn.execute("SELECT page_count * page_size FROM pragma_page_count,pragma_page_size").fetchone()[0]
        if shutil.disk_usage(store.db_path).free < 3 * size:
            return "LCM doctor clean apply\nstatus: error\nNeed free space for three database copies. Nothing changed."
        logging.getLogger(__name__).warning("Keep the agent quiet. Cleanup can pause writes for over two seconds.")
        directory, files, report = _clean_files(engine, scan)
        pending = conn.execute("SELECT value FROM metadata WHERE key='clean_files_pending'").fetchone()
        if pending:
            name, names = json.loads(pending[0])
            resumed = _finish_clean(engine, directory, engine.backup_dir() / Path(name).name, names)
            if conn.execute("SELECT 1 FROM metadata WHERE key='clean_files_pending'").fetchone():
                return "LCM doctor clean apply\nstatus: error\n" + resumed
            directory, files, report = _clean_files(engine, scan)
            for ref in names:
                files.pop(ref, None)
    except (OSError, ValueError, sqlite3.Error) as exc:
        return f"LCM doctor clean apply\nstatus: error\n{exc}"
    backup = backup_database(engine)
    if not backup["ok"]:
        return "\n".join([
            "LCM doctor clean apply",
            "status: error",
            f"database_path: {backup['db_path']}",
            f"error: backup failed: {backup['error']}",
            "note: cleanup apply aborted before any rows were deleted",
        ])

    session_ids = {item["session_id"] for item in candidates}
    try:
        Path(str(backup["backup_path"]) + ".files").mkdir(mode=0o700)
        backup["files"] = files
        deleted = _delete_clean_candidates_atomically(engine, session_ids, cleanup=backup)
    except (sqlite3.Error, RecordsFormatError, OSError, ValueError) as exc:
        return "\n".join([
            "LCM doctor clean apply",
            "status: error",
            f"database_path: {backup['db_path']}",
            f"backup_path: {backup['backup_path']}",
            f"backup_size: {_fmt_size(int(backup['backup_size']))}",
            f"error: cleanup apply failed: {exc}",
            "note: cleanup apply rolled back; restore from the backup if you need to inspect pre-apply state",
        ])

    try:
        result = _finish_clean(engine, directory, backup["backup_path"], backup["files"])
    except (sqlite3.Error, OSError) as exc:
        return f"Cleanup committed. Run clean apply again to finish. Backup: {backup['backup_path']}. {exc}"
    return "\n".join([
        "LCM doctor clean apply",
        "status: ok",
        f"database_path: {backup['db_path']}",
        f"backup_path: {backup['backup_path']}",
        f"backup_size: {_fmt_size(int(backup['backup_size']))}",
        f"candidate_sessions: {len(candidates)}",
        f"messages_deleted: {deleted['messages_deleted']}",
        f"nodes_deleted: {deleted['nodes_deleted']}",
        f"lifecycle_rows_deleted: {deleted['lifecycle_deleted']}",
        f"lifecycle_rows_skipped: {deleted['lifecycle_skipped']}",
        f"Deleted {deleted['messages_deleted']} messages and {deleted['nodes_deleted']} summaries and their vectors.",
        f"{resumed} {result}",
        report,
        f"Kept {backup['shared']} shared summaries. Hermes keeps its own history.",
        "The backup still contains chat data. Remove it, its .files folder and any .records copy to discard it.",
    ])


def _doctor_clean_lifecycle_text(engine) -> str:
    count = engine._lifecycle.row_count()
    # #753: rows bound by any live engine in this process are protected, as in apply.
    protected = {str(getattr(engine, "_session_id", "") or "")} | live_bound_session_ids(
        registry=getattr(engine, "_manager_registry", None),
    )
    protected = {s for s in protected if s}

    conn = engine._lifecycle.connection
    sessions_with_data: set[str] = set()
    for row in conn.execute("SELECT DISTINCT session_id FROM messages").fetchall():
        sessions_with_data.add(str(row[0]))
    for row in conn.execute("SELECT DISTINCT session_id FROM summary_nodes").fetchall():
        sessions_with_data.add(str(row[0]))

    empty_current = 0
    empty_finalized = 0
    empty_protected = 0
    rows = conn.execute("SELECT * FROM lcm_lifecycle_state").fetchall()
    for row in rows:
        cur = str(row["current_session_id"] or "")
        fin = str(row["last_finalized_session_id"] or "")
        if ((cur and cur in sessions_with_data)
                or (fin and fin in sessions_with_data)):
            continue
        refs = {r for r in (cur, fin) if r}
        if refs & protected:
            empty_protected += 1
            continue
        if cur and not fin:
            empty_current += 1
        else:
            empty_finalized += 1

    total_empty = empty_current + empty_finalized
    if total_empty == 0:
        return "\n".join([
            "LCM doctor clean lifecycle",
            "status: ok",
            f"lifecycle_rows: {count}",
            "empty_rows: 0",
            "note: no empty lifecycle rows to prune",
        ])

    return "\n".join([
        "LCM doctor clean lifecycle",
        "status: candidates-found",
        f"lifecycle_rows: {count}",
        f"empty_rows: {total_empty}",
        f"  empty_current: {empty_current}",
        f"  empty_finalized: {empty_finalized}",
        f"  empty_protected: {empty_protected}",
        "note: read-only scan — no rows were deleted",
        "note: empty rows reference sessions with zero messages and zero nodes",
        "note: use `/lcm doctor clean lifecycle apply` to delete empty rows",
    ])


def _doctor_clean_lifecycle_apply_text(engine) -> str:
    if not getattr(getattr(engine, "_config", None), "doctor_clean_apply_enabled", False):
        return "\n".join([
            "LCM doctor clean lifecycle apply",
            "status: denied",
            "error: destructive cleanup is disabled by default",
            "note: set LCM_DOCTOR_CLEAN_APPLY_ENABLED=true only in trusted operator environments",
            "note: no rows were deleted",
        ])

    backup = backup_database(engine)
    if not backup["ok"]:
        return "\n".join([
            "LCM doctor clean lifecycle apply",
            "status: error",
            "error: failed to create backup before destructive cleanup",
            f"database_path: {backup['db_path']}",
            f"backup_error: {backup['error']}",
            "note: no rows were deleted",
        ])

    before = engine._lifecycle.row_count()
    # #753: never delete a row another live engine in this process still has bound.
    protected = {str(getattr(engine, "_session_id", "") or "")} | live_bound_session_ids(
        registry=getattr(engine, "_manager_registry", None),
    )
    protected = {s for s in protected if s}

    try:
        deleted = engine._lifecycle.prune_empty_sessions(
            protected_session_ids=protected,
        )
    except Exception as exc:
        return "\n".join([
            "LCM doctor clean lifecycle apply",
            "status: error",
            "error: failed to prune empty sessions",
            f"backup_path: {backup['backup_path']}",
            f"prune_error: {exc}",
            "note: no rows were deleted",
        ])

    after = engine._lifecycle.row_count()
    return "\n".join([
        "LCM doctor clean lifecycle apply",
        "status: ok",
        f"lifecycle_rows_before: {before}",
        f"lifecycle_rows_deleted: {deleted}",
        f"lifecycle_rows_remaining: {after}",
        f"backup_path: {backup['backup_path']}",
        f"backup_size_bytes: {backup['backup_size']}",
        "note: only empty lifecycle rows were deleted — messages and nodes untouched",
    ])


def _externalized_payload_lines(engine) -> list[str]:
    inventory = externalized_payload_inventory(engine)
    if inventory["path"] is None:
        return [f"externalized_payload_dir: unavailable ({inventory['error']})"]
    path = inventory["path"]
    if not inventory["exists"]:
        return [f"externalized_payload_dir: absent ({path})"]
    if inventory.get("scan_error"):
        return [
            f"externalized_payload_dir: {path}",
            f"externalized_payload_scan: unavailable ({inventory['scan_error']})",
            "note: externalized payloads are not in the SQLite snapshot; copy externalized_payload_dir with the backup when moving it to another host",
        ]
    lines = [
        f"externalized_payload_dir: {path}",
        f"externalized_payload_files: {inventory['files']}",
        f"externalized_payload_size: {_fmt_size(inventory['bytes'])}",
    ]
    if inventory["unreadable"]:
        lines.append(f"externalized_payload_unreadable: {inventory['unreadable']} (not counted above)")
    if inventory["files"] or inventory["unreadable"]:
        lines.append("note: externalized payloads are not in the SQLite snapshot; copy externalized_payload_dir with the backup when moving it to another host")
    return lines


def _backup_text(engine) -> str:
    backup = backup_database(engine)
    if not backup["ok"]:
        return "\n".join([
            "LCM backup",
            "status: error",
            f"database_path: {backup['db_path']}",
            f"error: {backup['error']}",
        ])

    return "\n".join([
        "LCM backup",
        "status: ok",
        f"database_path: {backup['db_path']}",
        f"backup_path: {backup['backup_path']}",
        f"backup_size: {_fmt_size(int(backup['backup_size']))}",
        *_externalized_payload_lines(engine),
        "note: backup created before any future cleanup/apply workflow",
    ])


def _unknown_preset_text(name: str) -> str:
    available = ", ".join(preset.name for preset in shipped_presets()) or "(none)"
    return "\n".join([
        "LCM preset",
        "status: error",
        f"error: unknown preset {name}",
        f"available_presets: {available}",
    ])


def _preset_show_text(tokens: list[str], engine) -> str:
    if len(tokens) > 1:
        return _help_text("`/lcm preset show` accepts at most one preset name.")
    preset = get_preset(tokens[0] if tokens else None)
    if preset is None:
        return _unknown_preset_text(tokens[0])
    provenance = dict(preset.provenance)
    metric_summary = dict(provenance.get("metric_summary") or {})
    fixture_suite = ", ".join(str(item) for item in provenance.get("fixture_suite") or []) or "(unknown)"
    applies_to = ", ".join(preset.applies_to) if preset.applies_to else "(unspecified)"
    lines = [
        "LCM preset show",
        f"preset: {preset.name}",
        f"family: {preset.family}",
        f"description: {preset.description}",
        f"policy_version: {preset.policy_version}",
        f"policy_path: {preset.policy_path}",
        f"benchmark_version: {provenance.get('benchmark_version', '(unknown)')}",
        f"fixture_suite: {fixture_suite}",
        f"evidence: {provenance.get('evidence', '(unknown)')}",  # names the comparison arm of baseline_*
        *(f"{key}: {value}" for key, value in metric_summary.items()),  # #1126: the preset's own recorded metrics
        *([] if metric_summary else ["metric_summary: (none recorded for this preset)"]),
        f"applies_to: {applies_to}",
        "runtime_env:",
    ]
    for item in preset_env_diff(preset, engine._config):
        lines.append(f"- {item}")
    lines.extend([
        f"unsupported_runtime_fields: {unsupported_runtime_fields_text(preset)}",
        "operator_config_precedence: explicit preset-managed LCM_* overrides win",
        "runtime_mutation: no",
        f"notes: {preset.notes}",
    ])
    return "\n".join(lines)


def _preset_suggest_text(engine) -> str:
    preset, reason = suggest_preset_for_engine(engine)
    lines = ["LCM preset suggest"]
    if preset is None:
        lines.extend([
            "suggested_preset: (none)",
            f"reason: {reason}",
            "note: run deterministic benchmarks before promoting a runtime preset",
            "note: suggestion only; no live config was changed",
        ])
        return "\n".join(lines)

    explicit = explicit_operator_overrides()
    invalid = invalid_operator_overrides()
    invalid_text = ", ".join(
        f"{env_var}={lcm_env_get(env_var, '')}" for env_var in sorted(invalid.values())
    ) if invalid else "(none)"
    lines.extend([
        f"suggested_preset: {preset.name}",
        f"reason: {reason}",
        f"match_confidence: {preset_match_confidence(engine, preset)}",
        f"policy_version: {preset.policy_version}",
        f"benchmark_version: {preset.provenance.get('benchmark_version', '(unknown)')}",
        "explicit_overrides: " + (", ".join(sorted(explicit.values())) if explicit else "(none)"),
        f"invalid_overrides: {invalid_text}",
        "confidence_reasons:",
    ])
    for item in preset_confidence_reasons(engine, preset, reason):
        lines.append(f"- {item}")
    lines.extend([
        "preview:",
    ])
    for item in preset_env_diff(
        preset,
        engine._config,
        runtime_context_threshold=getattr(engine, "context_threshold", None),
        runtime_context_threshold_source=getattr(engine, "_context_threshold_source", ""),
    ):
        lines.append(f"- {item}")
    lines.extend([
        f"unsupported_runtime_fields: {unsupported_runtime_fields_text(preset)}",
        "note: suggestion only; no live config was changed",
    ])
    return "\n".join(lines)


def _preset_apply_text(tokens: list[str], engine) -> str:
    if not tokens:
        return _help_text("`/lcm preset apply` requires a preset name and `--dry-run`.")
    dry_run = "--dry-run" in tokens
    selected = [token for token in tokens if token != "--dry-run"]
    if len(selected) != 1:
        return _help_text("`/lcm preset apply` accepts exactly one preset name and optional `--dry-run`.")
    preset_name = selected[0]
    preset = get_preset(preset_name)
    if preset is None:
        return _unknown_preset_text(preset_name)
    if not dry_run:
        return "\n".join([
            "LCM preset apply",
            "status: denied",
            "error: preset apply is preview-only for now; pass --dry-run",
            "note: no live config was changed",
        ])

    lines = [
        "LCM preset apply",
        "status: dry-run",
        f"preset: {preset.name}",
        "would_set:",
    ]
    for item in preset_env_diff(
        preset,
        engine._config,
        runtime_context_threshold=getattr(engine, "context_threshold", None),
        runtime_context_threshold_source=getattr(engine, "_context_threshold_source", ""),
    ):
        lines.append(f"- {item}")
    lines.extend([
        f"unsupported_runtime_fields: {unsupported_runtime_fields_text(preset)}",
        "operator_config_precedence: explicit preset-managed LCM_* overrides win",
        "note: no live config was changed",
    ])
    return "\n".join(lines)


def _preset_text(tokens: list[str], engine) -> str:
    if not tokens:
        return _help_text("`/lcm preset` requires `show`, `suggest`, or `apply`.")
    subcommand = tokens[0].lower()
    rest = tokens[1:]
    if subcommand == "show":
        return _preset_show_text(rest, engine)
    if subcommand == "suggest":
        if rest:
            return _help_text("`/lcm preset suggest` does not accept extra arguments.")
        return _preset_suggest_text(engine)
    if subcommand == "apply":
        return _preset_apply_text(rest, engine)
    return _help_text("`/lcm preset` supports `show`, `suggest`, and `apply`.")


def _day_move_text(engine, calendar) -> str:
    """How far a store has come that moves to its own days by itself; empty for every other store."""
    with suppress(Exception), engine._dag._db_lock:
        conn = engine._dag.connection
        moved = stored_day_move(conn)
        if moved is None or not calendar.enabled:
            return ""
        if not (moved := moved.removesuffix(SET_MOVE)):
            return "; moving there with the next background pass"
        since = datetime.fromisoformat(moved)
        if (stored_rollup_zone(conn) or "UTC") != calendar.name:
            since = min(since, datetime.now(timezone.utc))
            return ("; an older LCM-X or another setting beside this one moved the texts to other days, they come back "
                    f"after {since + DAY_MOVE_PAUSE:%Y-%m-%d %H:%M} UTC. Restart every Hermes process of this profile")
        ready, days = conn.execute(
            "SELECT COUNT(CASE WHEN status='ready' THEN 1 END), COUNT(*) FROM lcm_rollups "
            "WHERE period_kind='day' AND scope=? AND period_start<? AND COALESCE(source_fingerprint, '') NOT GLOB 'waits:*'",
            (engine.current_session_id, calendar.day(since).isoformat())).fetchone()
        return f"; moving there: {ready} of {days} days ready, older ones when you ask for them" if ready < days else ""
    return ""


def _own_days_line(engine) -> str:
    calendar, (zone, source) = engine_calendar(engine), host_zone(engine._config)
    noted = calendar.noted
    if calendar.unknown:
        return f"note: {calendar.unknown} No rollup is built here."
    if noted and (noted != "UTC" or source in SET_ZONE_SOURCES):
        return f"days: {noted} (from {source if zone == noted else 'an earlier start of Hermes'})" + _day_move_text(engine, calendar)
    return "note: Days are UTC days. To use your own: set " + (
        "`timezone` in Hermes' config.yaml (for example Asia/Bangkok) and restart Hermes" if noted else
        "LCM_LOCAL_DAYS=true and LCM_SUMMARY_TIME_ZONE (for example Asia/Bangkok) in the profile's .env and restart Hermes")


def _rollups_status_text(engine) -> str:
    # Import lazily to avoid making the slash-command module part of the tool
    # module's import path while still guaranteeing both surfaces use one shape.
    from .inspect_tools import _temporal_rollups_status

    status = _temporal_rollups_status(engine)
    lines = [
        "LCM temporal rollups",
        f"enabled: {_fmt_bool(status['enabled'])}",
        f"scope: {status['scope'] or '(unbound)'}",
    ]
    own_days = _own_days_line(engine) if status["enabled"] and getattr(engine._config, "local_days", False) is None else ""
    if "days_built_from" in status:
        lines.append(f"days_built_from: {status['days_built_from']}")
    if "time_zone" in status:
        lines.append(f"time_zone: {status['time_zone']}")
    if "time_zone_configured" in status:
        lines.append(
            f"note: these rollups are days of {status['time_zone']}; the configured zone is "
            f"{status['time_zone_configured']}"
            + ("" if "automatic_builds" in status or engine_calendar(engine).unknown or "they come back after" in own_days
               else "; the next maintenance pass rebuilds them")
        )
    if own_days:
        lines.append(own_days)
    if "automatic_builds" in status:
        lines.append(f"automatic_builds: {status['automatic_builds']}")
    if "automatic_builds" in status and not engine_calendar(engine).unknown:  # There even a rebuild writes nothing.
        lines.extend([
            "note: Hermes allows one compression call at a time here, so a background rollup build would make a "
            "compaction wait; no rollup is built by itself",
            "note: if the model can serve two requests at once, set auxiliary.compression.max_concurrency to 2 or more "
            "in the profile's config.yaml, or remove the line; no restart is needed, the next background pass builds "
            "rollups again",
            f"note: `/lcm rollups rebuild` still works, {_ONE_SLOT_REBUILD_ORDER}",
        ])
    lines.append("period | ready | stale | building | failed")
    for kind in ("day", "week", "month"):
        counts = status["counts"][kind]
        lines.append(
            f"{kind} | {counts['ready']} | {counts['stale']} | "
            f"{counts['building']} | {counts['failed']}"
        )
    oldest_age = status["oldest_stale_age_seconds"]
    lines.append(
        "oldest_stale_age_seconds: "
        + (str(oldest_age) if oldest_age is not None else "(none)")
    )
    lines.append(f"last_error: {status['last_error'] or '(none)'}")
    if status.get("query_error"):
        lines.append(f"query_error: {status['query_error']}")
    if status.get("truncated_fields"):
        lines.append("truncated: true")
        lines.append("truncated_fields: " + ", ".join(status["truncated_fields"]))
    if not status["enabled"]:
        lines.append("note: temporal rollups are disabled; set LCM_TEMPORAL_ROLLUPS_ENABLED=true and restart Hermes to enable them")
    return "\n".join(lines)


def _rollup_period_targets(kind: str, target_date: date) -> list[tuple[str, date]]:
    week_start = target_date.fromordinal(target_date.toordinal() - target_date.weekday())
    month_start = target_date.replace(day=1)
    starts = {
        "day": target_date,
        "week": week_start,
        "month": month_start,
    }
    kinds = ("day", "week", "month") if kind == "all" else (kind,)
    return [(period_kind, starts[period_kind]) for period_kind in kinds]


def _classify_rollup_build_outcome(
    result: dict[str, object] | None,
    row: dict[str, object] | None,
) -> tuple[_RollupBuildOutcome, str | None]:
    """Map a completed builder call to an honest typed operator outcome."""
    if result is not None and str(result.get("status") or "") == "ready":
        return _RollupBuildOutcome.READY, None
    if row is None:
        return _RollupBuildOutcome.NO_SOURCE, None

    status = str(row.get("status") or "missing")
    error = rollup_builder.rollup_error_detail(str(row.get("error") or "")).strip() or None
    if status == "ready":
        return _RollupBuildOutcome.READY, None
    if status == "failed":
        return _RollupBuildOutcome.FAILED, error
    if status == "stale" and error and error.startswith("incomplete:"):
        return _RollupBuildOutcome.DEFERRED, error
    # A builder that returns with its claimed row stale/building/missing a
    # success result no longer owns a publishable terminal transition.
    return _RollupBuildOutcome.SUPERSEDED, status


def _rollups_rebuild_text(tokens: list[str], engine) -> str:
    if not engine._config.temporal_rollups_enabled:
        return "\n".join([
            "LCM temporal rollup rebuild",
            "status: disabled",
            "error: temporal rollups are disabled",
            "note: set LCM_TEMPORAL_ROLLUPS_ENABLED=true and restart Hermes before rebuilding",
        ])
    if not engine.current_session_id:
        return "\n".join([
            "LCM temporal rollup rebuild",
            "status: refused",
            "error: no active session",
        ])
    # Only a profile that allows one compression call at a time asks for `apply`; the others accept it.
    one_slot = hermes_auxiliary_compression_max_concurrency(str(getattr(engine, "_hermes_home", "") or "")) == 1
    apply = bool(tokens) and tokens[-1].lower() in {"apply", "--apply"}
    if apply:
        tokens = tokens[:-1]
    if not tokens or len(tokens) > 2:
        return _help_text("`/lcm rollups rebuild` requires <day|week|month|all> and accepts one optional YYYY-MM-DD date and `apply`.")

    kind = tokens[0].lower()
    if kind not in {"day", "week", "month", "all"}:
        return _help_text("`/lcm rollups rebuild` period must be one of: day, week, month, all.")
    calendar = engine_calendar(engine)
    if len(tokens) == 2:
        try:
            target_date = date.fromisoformat(tokens[1])
        except ValueError:
            return _help_text(f"`/lcm rollups rebuild` date must be a valid YYYY-MM-DD {calendar.name} date.")
    else:
        target_date = calendar.day(datetime.now(timezone.utc))

    if one_slot and not apply:
        conn, timing = engine._dag.connection, []
        try:
            if conn is not None:  # a closed or unreadable store: the warning comes without a time
                longest = rollup_builder.longest_build_seconds(
                    "day" if kind == "day" else "week", resolve_first_level(conn, engine._config))
                timing = [
                    f"time_per_period: about {longest / 60:g} minutes if every call runs into its limit, sometimes "
                    "much longer: when Hermes falls back to another provider, an answer keeps streaming, or it is too "
                    "long and is summarised again"]
        except sqlite3.Error:
            pass
        return "\n".join([
            "LCM temporal rollup rebuild",
            "status: not started",
            "warning: auxiliary.compression.max_concurrency is 1, so a compaction that starts during this rebuild "
            "may have to wait until the rebuild ends",
            *timing,
            f"note: to rebuild anyway, run `/lcm rollups rebuild {kind} {target_date.isoformat()} apply`",
            *([] if kind == "day" else [
                f"note: no background pass renews rollups here, so rebuild {_ONE_SLOT_REBUILD_ORDER}",
            ]),
        ])

    scope = engine.current_session_id
    targets = _rollup_period_targets(kind, target_date)
    limit = max(0, int(engine._config.rollup_builds_per_pass))
    lease_key = engine.try_acquire_rollup_operator_lease(scope)
    if lease_key is None:
        return "\n".join([
            "LCM temporal rollup rebuild",
            "status: busy",
            "error: background temporal rollup maintenance is active for this session",
            "note: retry after the current maintenance pass completes",
        ])
    store = None
    outcomes: list[_RollupRebuildResult] = []
    try:
        store = RollupStore(engine._dag.db_path, calendar)
        if store.connection is None:  # pragma: no cover - RollupStore initialization contract
            raise RuntimeError("temporal rollup store is unavailable")
        # Seed only after the store is on this calendar.
        store.reconcile_calendar()
        config = store.resolve_first_level(engine._config)
        # Durably seed a stale row for EVERY requested target BEFORE applying the
        # per-pass build budget, so targets beyond the budget remain durably
        # 'stale' (not absent) and are built by later maintenance (maintainer #391
        # blocker). The whole multi-target seed is ONE transaction so a mid-batch
        # failure cannot leave some targets seeded and others absent — e.g. a
        # missing month with no row (maintainer #391 D2). upsert_stale_many leaves
        # a currently-'building' row untouched.
        store.upsert_stale_many(
            [
                (period_kind, period_start.isoformat(), scope)
                for period_kind, period_start in targets
            ],
            reset_retry=config.rollup_from_first_level,
        )

        builders = {
            "day": rollup_builder.build_day,
            "week": rollup_builder.build_week,
            "month": rollup_builder.build_month,
        }
        def readback(period_kind, period_key):
            # Read the row with the zone note: a row of another zone is never reported ready.
            with store._write_lock, _sqlite_savepoint(store.connection):
                return (store.get_rollup(period_kind, period_key, scope),
                        (stored_rollup_zone(store.connection) or "UTC") != calendar.name)

        for index, (period_kind, period_start) in enumerate(targets):
            period_key = period_start.isoformat()
            if index >= limit:
                row, moved = readback(period_kind, period_key)
                status = "time_zone" if moved else str(row["status"]) if row else "missing"
                outcomes.append(
                    _RollupRebuildResult(
                        period_kind,
                        period_key,
                        _RollupBuildOutcome.QUEUED,
                        attempted=False,
                        detail=status,
                    )
                )
                continue
            result = builders[period_kind](
                store,
                engine._dag,
                config,
                scope,
                period_start,
                circuit_breaker=engine._summary_circuit_breaker,
                spend_guard=engine._rollup_spend_guard,  # #605 D3: rollups count on their own guard
                **({"hermes_home": str(getattr(engine, "_hermes_home", "") or "")} if period_kind == "day" else {}),
            )
            row, moved = readback(period_kind, period_key)
            outcome, detail = _classify_rollup_build_outcome(result, row)
            # Ready is only a build of one's own that published, in the zone the store has.
            if moved or ((calendar.enabled or store.noted) and result is None and outcome is _RollupBuildOutcome.READY):
                outcome, detail = _RollupBuildOutcome.SUPERSEDED, "time_zone" if moved else None
            outcomes.append(
                _RollupRebuildResult(
                    period_kind,
                    period_key,
                    outcome,
                    attempted=True,
                    detail=detail,
                )
            )
        # A rebuilt day outdates its week and month, and at one call at a time no pass renews them.
        left_open = one_slot and any(
            row is not None and str(row["status"]) in {"stale", "failed"}
            for row, _moved in (
                readback(period_kind, period_start.isoformat())
                for period_kind, period_start in _rollup_period_targets("all", target_date)
            )
        )
    except Exception as exc:  # pragma: no cover - defensive operator surface
        return "\n".join([
            "LCM temporal rollup rebuild",
            "status: error",
            f"error: {type(exc).__name__}: {exc}",
        ])
    finally:
        try:
            if store is not None:
                store.close()
        finally:
            engine.release_rollup_operator_lease(lease_key)

    # ``complete`` is reserved for attempted targets that all reached ready.
    # Explicitly bounded, unattempted queued debt may coexist with complete.
    attempted_incomplete = any(
        outcome.attempted and outcome.outcome is not _RollupBuildOutcome.READY
        for outcome in outcomes
    )
    top_status = "partial" if attempted_incomplete else "complete"
    lines = [
        "LCM temporal rollup rebuild",
        f"status: {top_status}",
        f"scope: {scope}",
        f"requested: {kind}",
        *([f"date: {target_date.isoformat()}", f"time_zone: {calendar.name}"] if calendar.enabled
          else [f"date_utc: {target_date.isoformat()}"]),
        f"build_limit: {limit}",
        "outcomes:",
    ]
    for outcome in outcomes:
        if not outcome.attempted:
            rendered = f"{outcome.detail or 'missing'} (bounded; not attempted)"
        else:
            rendered = outcome.outcome.value
            if outcome.detail:
                rendered += f" ({outcome.detail})"
        lines.append(f"- {outcome.period_kind} {outcome.period_start}: {rendered}")
    if left_open:
        lines.append(
            f"note: no background pass renews rollups here; next, {_ONE_SLOT_REBUILD_ORDER}; "
            "if a build failed and no day is missing, run the same command again"
        )
    return "\n".join(lines)


def _rollups_text(tokens: list[str], engine) -> str:
    if not tokens:
        result = _rollups_status_text(engine)
    elif tokens[0].lower() == "rebuild":
        result = _rollups_rebuild_text(tokens[1:], engine)
    else:
        result = _help_text("`/lcm rollups` accepts only `rebuild <day|week|month|all> [date] [apply]`.")
    return _bounded_rollups_text(result)


def _resolve_storage_dtype(config, override: str | None = None) -> str:
    """Resolve the vector storage dtype: an explicit --dtype flag, else config.

    SPEC C1: float32 (default) keeps vectors byte-identical; int8 stores
    quantized vectors + a sign-bit prescreen and unlocks two-stage full-corpus
    KNN. Any unrecognized value degrades to float32.
    """
    value = str(
        override
        if override is not None
        else getattr(config, "embedding_storage_dtype", "float32")
    ).strip().lower()
    return value if value in config_choices.EMBEDDING_STORAGE_DTYPES else "float32"


def _resolve_store_dim(config, provider_dim: int, override: int | None = None) -> int:
    """Resolve the Matryoshka store dim: --store-dim flag or config, capped to provider dim.

    0 (default) or any value >= the provider dim means "store the full dim".
    """
    raw = override if override is not None else getattr(config, "embedding_store_dim", 0)
    try:
        store_dim = int(raw or 0)
    except (TypeError, ValueError):
        store_dim = 0
    if store_dim <= 0 or store_dim >= int(provider_dim):
        return int(provider_dim)
    return store_dim


def _configured_cloud_embedding_profiles(config) -> tuple[dict[str, str], dict[str, str]]:
    """Derive warmup's cloud identity fields that do not require a probe."""
    provider = embedding_provider_id(str(config.embedding_provider or "").strip().lower())
    model = effective_embedding_model(provider, config.embedding_model)
    suffix = embedding_prefix_suffix(config, provider)
    # Cloud registrations have a nonempty privacy revision, so the store's
    # float32 prescreen tag (for empty revisions) never applies.
    shared = dict(provider=provider, revision=embedding_privacy_revision(config) + suffix,
                  dtype=_resolve_storage_dtype(config), byteorder="little")
    task_suffix = "+prefix" if suffix else ""
    return (
        dict(shared, model_name=model, task="summary" + task_suffix),
        dict(shared, model_name=default_chunk_model(provider, model), task="chunk" + task_suffix),
    )


def _embedding_register_profiles(config, db_path, *, allow_download: bool) -> str | dict[str, Any]:
    """Register both profiles; return probe metadata and the unchanged warmup text."""
    try:
        if not bool(getattr(config, "embeddings_enabled", False)):
            return (
                "LCM embedding warmup\n"
                "status: disabled\n"
                "error: embeddings are disabled; set LCM_EMBEDDINGS_ENABLED=true"
            )
        provider = resolve_provider(config)
        if provider is None:
            return (
                "LCM embedding warmup\n"
                "status: error\n"
                "error: embedding provider is not configured; set "
                "LCM_EMBEDDING_PROVIDER and LCM_EMBEDDING_MODEL"
            )

        privacy_revision = ""
        warmup_text = "warmup"
        if embedding_provider_requires_privacy(provider.provider_id):
            privacy_revision = embedding_privacy_revision(config)
            warmup_text, _revision, _changed = protect_embedding_text(
                warmup_text,
                config,
                expected_revision=privacy_revision,
            )
            validate_embedding_privacy_dispatch(
                [warmup_text],
                config,
                expected_revision=privacy_revision,
            )

        if provider.provider_id == FastembedProvider.provider_id:
            if not allow_download:
                # Load the cached model outside the query deadline, as warmup() does.
                provider._ensure_local()
            vector = provider.warmup() if allow_download else provider.embed_query(warmup_text)
            progress = (
                f"download: ready ({fastembed_download_size_note(provider.model_id)})"
            )
            cost_note = "local model; no per-call API charge"
        else:
            vector = provider.embed_query(warmup_text)
            progress = "probe: complete"
            cost_note = (
                "API usage may incur provider charges"
                if provider.provider_id == "voyage"
                else "local Ollama model; no per-call API charge"
            )

        dim = len(vector)
        if dim < 1:
            raise ValueError("provider returned an empty warmup embedding")
        storage_dtype = _resolve_storage_dtype(config)
        store_dim = _resolve_store_dim(config, dim)
        chunk_model = default_chunk_model(provider.provider_id, provider.model_id)
        chunk_provider = provider
        chunk_dim = dim
        chunk_progress = "shared summary probe"
        chunk_privacy_revision = privacy_revision
        if chunk_model != provider.model_id:
            chunk_config = dataclasses.replace(
                config,
                embedding_provider=provider.provider_id,
                embedding_model=chunk_model,
            )
            chunk_provider = resolve_provider(chunk_config)
            if chunk_provider is None:
                raise ValueError("chunk embedding provider is not configured")
            chunk_warmup_text = "warmup"
            chunk_privacy_revision = ""
            if embedding_provider_requires_privacy(chunk_provider.provider_id):
                chunk_privacy_revision = embedding_privacy_revision(
                    config
                )
                chunk_warmup_text, _revision, _changed = protect_embedding_text(
                    chunk_warmup_text,
                    config,
                    expected_revision=chunk_privacy_revision,
                )
                validate_embedding_privacy_dispatch(
                    [chunk_warmup_text],
                    config,
                    expected_revision=chunk_privacy_revision,
                )
            chunk_vector = chunk_provider.embed_query(chunk_warmup_text)
            chunk_dim = len(chunk_vector)
            if chunk_dim < 1:
                raise ValueError("chunk provider returned an empty warmup embedding")
            chunk_progress = "probe: complete"
        chunk_store_dim = _resolve_store_dim(config, chunk_dim)
        store = VectorStore(db_path, config=config)
        try:
            store.register_profile(
                provider.model_id,
                provider.provider_id,
                store_dim,
                revision=privacy_revision,
                revision_suffix=getattr(provider, "identity_revision_suffix", ""),
                dtype=storage_dtype,
            )
            store.register_profile(
                chunk_provider.model_id,
                chunk_provider.provider_id,
                chunk_store_dim,
                revision=chunk_privacy_revision,
                revision_suffix=getattr(chunk_provider, "identity_revision_suffix", ""),
                dtype=storage_dtype,
                task="chunk",
            )
        finally:
            store.close()
        # Semantic search caches provider instances by configured provider and
        # model. Replace any pre-warmup instance (which may have an open
        # breaker) with the provider that just completed warmup successfully.
        provider_cache = (
            (
                str(getattr(config, "embedding_provider", "") or "")
                .strip()
                .lower(),
                effective_embedding_model(getattr(config, "embedding_provider", ""), getattr(config, "embedding_model", "")),
            ),
            provider,
        )
        text = "\n".join([
            "LCM embedding warmup",
            "status: ready",
            progress,
            f"provider: {provider.provider_id}",
            f"model: {provider.model_id}",
            f"dim: {store_dim}",
            f"chunk_model: {chunk_provider.model_id}",
            f"chunk_dim: {chunk_store_dim}",
            f"chunk_probe: {chunk_progress}",
            f"dtype: {storage_dtype}",
            f"privacy_revision: {privacy_revision or '(local)'}",
            f"cost_note: {cost_note}",
        ])
        return {
            "provider": provider, "chunk_provider": chunk_provider,
            "dim": store_dim, "chunk_dim": chunk_store_dim, "dtype": storage_dtype,
            "privacy_revision": privacy_revision, "chunk_privacy_revision": chunk_privacy_revision,
            "progress": progress, "chunk_progress": chunk_progress, "text": text,
            "provider_cache": provider_cache,
        }
    except Exception as exc:
        return "\n".join([
            "LCM embedding warmup",
            "status: error",
            f"error: {exc}",
        ])


def _embedding_warmup_text(engine) -> str:
    """Warm and dimension-lock both summary and chunk vector profiles."""
    try:
        from .retrieval_core import _store_resolved_db_path

        result = _embedding_register_profiles(
            engine._config, _store_resolved_db_path(engine._store), allow_download=True,
        )
        if isinstance(result, dict):
            from .embedding_maintenance import note_local_model_present

            note_local_model_present(engine._config)
            engine._lcm_embedding_provider_cache = result["provider_cache"]
        return result["text"] if isinstance(result, dict) else result
    except Exception as exc:
        return "\n".join(["LCM embedding warmup", "status: error", f"error: {exc}"])


def _embedding_read_connection(db_path: str | Path) -> sqlite3.Connection:
    """Open the existing database without allowing a dry run to create it."""
    uri = f"{Path(db_path).resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    conn.row_factory = sqlite3.Row
    return conn


def _embedding_current_profile(conn: sqlite3.Connection) -> sqlite3.Row | None:
    try:
        return conn.execute(
            """
            SELECT identity_hash, model_name, provider, revision, dim, dtype,
                   byteorder, task, registered_at
            FROM lcm_embedding_profile
            WHERE active = 1 AND archived_at IS NULL AND task IN ('summary', 'summary+prefix')
            ORDER BY registered_at DESC, identity_hash DESC
            LIMIT 1
            """
        ).fetchone()
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc).lower():
            return None
        raise


def _register_summary_has_text(conn: sqlite3.Connection) -> None:
    """Expose Python's Unicode whitespace semantics to summary discovery SQL."""
    conn.create_function(
        "lcm_summary_has_text",
        1,
        lambda value: int(isinstance(value, str) and bool(value.strip()) and not is_cover_note(value)),
        deterministic=True,
    )


def _embedding_pending_rows(
    conn: sqlite3.Connection,
    identity_hash: str,
    limit: int,
    *, deferred: frozenset[str] = frozenset(),
) -> tuple[int, list[sqlite3.Row]]:
    # Discovery excludes both recorded rows and every durable in-flight state.
    # A dispatched/uncertain row may already have been accepted remotely, so it
    # must never be silently resent; only explicit --retry-uncertain operator
    # authorization can return it to discovery.
    _register_summary_has_text(conn)
    inflight_exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' "
        "AND name='lcm_embedding_backfill_inflight'"
    ).fetchone() is not None
    inflight_clause = (
        """
        AND NOT EXISTS (
            SELECT 1 FROM lcm_embedding_backfill_inflight AS f
            WHERE f.embedded_id = CAST(n.node_id AS TEXT)
              AND f.identity_hash = ?
        )
        """
        if inflight_exists
        else ""
    )
    where = """
        n.depth = 0
        AND lcm_summary_has_text(n.summary) = 1
        AND NOT EXISTS (
            SELECT 1
            FROM lcm_embedding_meta AS m
            WHERE m.embedded_id = CAST(n.node_id AS TEXT)
              AND m.embedded_kind = 'summary'
              AND m.identity_hash = ?
        )
    """ + inflight_clause
    args: tuple[object, ...] = (
        (identity_hash, identity_hash) if inflight_exists else (identity_hash,)
    )
    total = int(conn.execute(
        f"SELECT COUNT(*) FROM summary_nodes AS n WHERE {where}",
        args,
    ).fetchone()[0])
    if deferred:
        conn.create_function("lcm_summary_deferred", 1, deferred.__contains__, deterministic=True)
        where += " AND NOT lcm_summary_deferred(CAST(n.node_id AS TEXT))"
    rows = conn.execute(
        f"""
        SELECT n.node_id, n.summary
        FROM summary_nodes AS n
        WHERE {where}
        ORDER BY COALESCE(n.latest_at, n.created_at) DESC, n.node_id DESC
        LIMIT ?
        """,
        (*args, limit),
    ).fetchall()
    return total, rows


def _embedding_authorized_uncertain_rows(
    conn: sqlite3.Connection,
    identity_hash: str,
    limit: int,
    retry_before: float | None = None,
    set_aside: bool = False,
) -> tuple[int, list[sqlite3.Row]]:
    """Select exact uncertain rows without consuming their durable markers."""
    _register_summary_has_text(conn)
    where = """
        f.identity_hash = ?
        AND f.state = 'uncertain'
        AND n.depth = 0
        AND lcm_summary_has_text(n.summary) = 1
        AND NOT EXISTS (
            SELECT 1
            FROM lcm_embedding_meta AS m
            WHERE m.embedded_id = f.embedded_id
              AND m.embedded_kind = 'summary'
              AND m.identity_hash = f.identity_hash
        )
    """
    if retry_before is not None:
        where += f" AND COALESCE(f.updated_at, 0) <= {float(retry_before)}"
    if not set_aside:
        where += f" AND {_open_inflight(conn)}"
    total = int(
        conn.execute(
            "SELECT COUNT(*) "
            "FROM lcm_embedding_backfill_inflight AS f "
            "JOIN summary_nodes AS n ON n.node_id = CAST(f.embedded_id AS INTEGER) "
            f"WHERE {where}",
            (identity_hash,),
        ).fetchone()[0]
    )
    rows = conn.execute(
        "SELECT n.node_id, n.summary "
        "FROM lcm_embedding_backfill_inflight AS f "
        "JOIN summary_nodes AS n ON n.node_id = CAST(f.embedded_id AS INTEGER) "
        f"WHERE {where} "
        "ORDER BY f.updated_at, f.embedded_id LIMIT ?",
        (identity_hash, max(0, int(limit))),
    ).fetchall()
    return total, rows


def _embedding_batch_estimate(
    provider: str, token_counts: list[int], max_batch_items: int | None = None
) -> int:
    if not token_counts:
        return 0
    batch_size = _embedding_backfill_batch_size(max_batch_items)
    if provider.lower() != "voyage":
        return int(math.ceil(len(token_counts) / batch_size))
    estimated = 0
    for offset in range(0, len(token_counts), batch_size):
        batch_tokens = 0
        for tokens in token_counts[offset:offset + batch_size]:
            if tokens > _VOYAGE_MAX_DOCUMENT_TOKENS:
                continue
            if batch_tokens and batch_tokens + tokens > _VOYAGE_MAX_BATCH_TOKENS:
                estimated += 1
                batch_tokens = 0
            batch_tokens += tokens
        if batch_tokens:
            estimated += 1
    return estimated


def _chunk_context_estimates(
    documents: list[tuple[str, str, int]], max_batch_items: int | None = None
) -> tuple[int, int, int]:
    """Estimate tokens/billable-tokens/requests for the contextualized chunk path.

    The dry-run estimate must match what the grouped apply path actually sends
    (FIX 4). Apply slices the selected documents into batch-size
    batches, groups each batch's chunks per source message
    (``group_by_store_id``), drops any single chunk over the per-chunk context cap
    (``_VOYAGE_CONTEXT_MAX_CHUNK_TOKENS`` = 32K, NOT the flat 27K per-document cap),
    and packs the surviving per-message documents into requests via
    ``_plan_contextualized_requests``. Mirror that flow exactly so the request
    count and billable tokens preview equal apply's, rather than the pre-C2 flat
    per-document packing (``_embedding_batch_estimate``).
    """
    total_tokens = sum(int(document[2]) for document in documents)
    billable_tokens = 0
    total_requests = 0
    batch_size = _embedding_backfill_batch_size(max_batch_items)
    for offset in range(0, len(documents), batch_size):
        batch = documents[offset:offset + batch_size]
        store_ids = [str(item[0]).split(":", 1)[0] for item in batch]
        per_document_tokens: list[list[int]] = []
        for group_indexes in group_by_store_id(store_ids):
            kept: list[int] = []
            for index in group_indexes:
                tokens = int(batch[index][2])
                # A single chunk above the per-chunk cap is non-embeddable and is
                # skipped by the provider before grouping -> not sent, not billed.
                if tokens > _VOYAGE_CONTEXT_MAX_CHUNK_TOKENS:
                    continue
                kept.append(tokens)
                billable_tokens += tokens
            if kept:
                per_document_tokens.append(kept)
        if per_document_tokens:
            total_requests += len(
                _plan_contextualized_requests(
                    per_document_tokens,
                    doc_token_budget=_VOYAGE_CONTEXT_DOCUMENT_TOKEN_BUDGET,
                    request_token_budget=_VOYAGE_CONTEXT_REQUEST_TOKEN_BUDGET,
                    request_chunk_budget=_VOYAGE_CONTEXT_MAX_REQUEST_CHUNKS,
                    max_inputs=_VOYAGE_MAX_BATCH_ITEMS,
                )
            )
    return total_tokens, billable_tokens, total_requests


def _embedding_estimated_cost(provider: str, model: str, tokens: int) -> float:
    if provider.lower() != "voyage":
        return 0.0
    rate = _VOYAGE_USD_PER_MILLION_TOKENS.get(model, 0.18)
    return (max(0, tokens) / 1_000_000.0) * rate


def _embedding_lease_heartbeat(raw: str) -> float:
    try:
        payload = json.loads(raw)
        if isinstance(payload, dict):
            # Tolerate the pre-heartbeat claim shape ({owner, claimed_at}).
            return float(
                payload.get("heartbeat_at", payload.get("claimed_at", 0.0)) or 0.0
            )
        return float(payload)
    except (TypeError, ValueError, json.JSONDecodeError):
        return 0.0


class _BackfillLeaseLost(RuntimeError):
    """The caller no longer owns the exact backfill lease generation."""


class _BackfillRefusal(str):
    """Refusal text that also carries a machine-readable reason (#1014).

    It renders exactly like the plain refusal string, so command output is
    unchanged; the incremental pass reads ``reason`` to skip a held lease quietly.
    """

    def __new__(cls, text: str, *, reason: str) -> "_BackfillRefusal":
        refusal = super().__new__(cls, text)
        refusal.reason = reason
        return refusal


class _LocalPublishError(RuntimeError):
    """The batch-publish CALL itself failed locally (e.g. SQLITE_BUSY on BEGIN
    IMMEDIATE, or a commit I/O error), as opposed to a provider/network error.

    Carries the operator-facing ``local_error:`` reason so the outer handler
    routes the quarantine reason text correctly and counts the rows, instead of
    mislabeling a local storage/lock failure as a provider error and omitting the
    unpublished rows from the run's ``failed`` count.
    """

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class _BackfillLease:
    """A renewable owner-CAS lease for the one-shot embedding backfill worker.

    Only a *truly-expired* lease is stealable: while an owner heartbeats within
    the TTL, a second worker's acquire is refused. Renewal is a compare-and-swap
    on the owner id, so if this lease was stolen (its TTL lapsed and another
    worker took over), ``renew`` returns False and the run aborts instead of
    writing under a lease it no longer holds.
    """

    def __init__(
        self,
        conn: sqlite3.Connection,
        lease_id: str,
        generation: int,
        *,
        ttl_s: float,
        heartbeat_s: float,
        now: float,
    ) -> None:
        self.conn = conn
        self.lease_id = lease_id
        self.generation = generation
        self.ttl_s = ttl_s
        self.heartbeat_s = heartbeat_s
        self._last_heartbeat = now

    def _value(self, heartbeat_at: float) -> str:
        return json.dumps(
            {
                "owner": self.lease_id,
                "generation": self.generation,
                "heartbeat_at": heartbeat_at,
            },
            sort_keys=True,
        )

    def renew(self, *, now: float | None = None, force: bool = False) -> bool:
        now = time.time() if now is None else float(now)
        if not force and (now - self._last_heartbeat) < self.heartbeat_s:
            return True
        cur = self.conn.execute(
            """
            UPDATE metadata
            SET value = ?
            WHERE key = ?
              AND json_extract(value, '$.owner') = ?
              AND CAST(json_extract(value, '$.generation') AS INTEGER) = ?
            """,
            (
                self._value(now),
                _EMBEDDING_BACKFILL_CLAIM_KEY,
                self.lease_id,
                self.generation,
            ),
        )
        if not cur.rowcount:
            return False
        self._last_heartbeat = now
        return True

    def release(self) -> None:
        self.conn.execute(
            """
            DELETE FROM metadata
            WHERE key = ?
              AND json_extract(value, '$.owner') = ?
              AND CAST(json_extract(value, '$.generation') AS INTEGER) = ?
            """,
            (_EMBEDDING_BACKFILL_CLAIM_KEY, self.lease_id, self.generation),
        )


def _acquire_embedding_backfill_lease(
    conn: sqlite3.Connection,
    *,
    ttl_s: float,
    heartbeat_s: float,
    now: float | None = None,
) -> _BackfillLease | None:
    """Atomically acquire the lease, stealing only a truly-expired one."""
    now = time.time() if now is None else float(now)
    lease_id = uuid.uuid4().hex
    generation = 1
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT value FROM metadata WHERE key = ?",
            (_EMBEDDING_BACKFILL_CLAIM_KEY,),
        ).fetchone()
        if row is not None:
            heartbeat_at = _embedding_lease_heartbeat(str(row[0]))
            if (now - heartbeat_at) < ttl_s:
                conn.rollback()
                return None
            try:
                prior = json.loads(str(row[0]))
                generation = int(prior.get("generation", 0) or 0) + 1
            except (TypeError, ValueError, json.JSONDecodeError):
                generation = 1
        lease = _BackfillLease(
            conn, lease_id, generation, ttl_s=ttl_s, heartbeat_s=heartbeat_s, now=now
        )
        conn.execute(
            """
            INSERT INTO metadata(key, value) VALUES(?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (_EMBEDDING_BACKFILL_CLAIM_KEY, lease._value(now)),
        )
        conn.commit()
        return lease
    except Exception:
        conn.rollback()
        raise


# A text the local model cannot encode keeps its in-flight row, with this mark in front of ``last_error``
# (#3938). Discovery then never picks it again, it is no open work, and only an operator retry sends it.
# One failure can be a passing one (e.g. no memory), so the text must fail alone in two passes in a row.
_FAILED_ALONE_MARK = "failed_alone: "
_NOT_INDEXABLE_MARK = "not_indexable: "
_OPEN_INFLIGHT = f"substr(COALESCE(last_error, ''), 1, {len(_NOT_INDEXABLE_MARK)}) != '{_NOT_INDEXABLE_MARK}'"


def _open_inflight(conn) -> str:
    """SQL condition for in-flight rows that are still open work; a table older than ``last_error`` has only those."""
    columns = {row[1] for row in conn.execute("PRAGMA table_info(lcm_embedding_backfill_inflight)")}
    return _OPEN_INFLIGHT if "last_error" in columns else "1"


def _not_indexable_count(conn, identity_hash) -> int:
    return int(conn.execute(
        f"SELECT COUNT(*) FROM lcm_embedding_backfill_inflight WHERE identity_hash=? AND NOT ({_open_inflight(conn)})",
        (identity_hash,),
    ).fetchone()[0])


def _local_model_encodes(provider, document) -> bool:
    """Whether the model encodes a neutral text about as long as ``document``, so that its content is at fault.

    A single test word would pass while every long text fails, e.g. for lack of memory. In that case the shorter
    texts must still go out in this pass: two failures in a row open the provider's circuit breaker, so the word is
    encoded before the long text and once more after it has failed.
    """
    def encodes(words):
        try:
            return bool(provider.embed_documents([" ".join(["word"] * words)]))
        except Exception:
            return False

    _embedded_id, text, tokens = document
    if not encodes(1):
        return False
    if encodes(max(1, tokens, len(text) // len("word "))):
        return True
    encodes(1)
    return False


def _failed_alone_reason(conn, identity_hash, document, provider, exc: Exception, reason: str) -> str:
    """Mark the reason of a text that was sent alone: first as failed alone, the next time as not indexable."""
    never_judged = (ProviderPreDispatchError, LocalEmbeddingTimeout, ProviderRateLimited, ProviderCircuitOpen)
    if isinstance(exc, never_judged) or not _local_model_encodes(provider, document):
        return reason
    before = conn.execute(
        "SELECT last_error FROM lcm_embedding_backfill_inflight WHERE identity_hash=? AND embedded_id=?",
        (identity_hash, document[0]),
    ).fetchone()
    again = before is not None and str(before[0] or "").startswith(_FAILED_ALONE_MARK)
    return (_NOT_INDEXABLE_MARK if again else _FAILED_ALONE_MARK) + reason


def _embedding_inflight_count_rows(conn, identity_hash, eligible=""):
    def count(open_work):  # recall asks this for every question: one query, no look at the columns first
        return conn.execute(
            "SELECT state, lease_id, generation, COUNT(*) FROM lcm_embedding_backfill_inflight "
            f"WHERE identity_hash=? AND {open_work} "
            "AND state IN ('claimed','dispatched','uncertain') " + eligible + " GROUP BY state, lease_id, generation",
            (identity_hash,),
        )

    try:
        return count(_OPEN_INFLIGHT)
    except sqlite3.OperationalError as exc:
        if "last_error" not in str(exc):
            raise
        return count("1")


def _embedding_inflight_counts(conn, identity_hash, rows=None, *, eligible="") -> tuple[int, int]:
    """Count unsent claims as in flight; split dispatches by live lease ownership."""
    try:
        raw = conn.execute("SELECT value FROM metadata WHERE key=?", (_EMBEDDING_BACKFILL_CLAIM_KEY,)).fetchone()
        lease = json.loads(raw[0]) if raw else {}
        live = time.time() - _embedding_lease_heartbeat(raw[0]) < _embedding_backfill_lease_ttl_s() if raw else False
        owner = (lease.get("owner"), int(lease.get("generation", 0))) if live else (None, None)
    except (TypeError, ValueError, AttributeError, sqlite3.OperationalError):
        owner = (None, None)
    if rows is None:
        try:
            rows = _embedding_inflight_count_rows(conn, identity_hash, eligible)
        except sqlite3.OperationalError:
            return (0, 0)
    counts = [0, 0]
    for state, lease_id, generation, count in rows:
        if state == "claimed":
            counts[0] += count  # Unsent work is safely retryable even without a live owner.
        if state in {"dispatched", "uncertain"}:
            counts[0 if state == "dispatched" and owner[0] is not None and (lease_id, generation) == owner else 1] += count
    return tuple(counts)


def _prepare_inflight_for_lease(
    conn: sqlite3.Connection,
    identity_hash: str,
    lease: "_BackfillLease",
) -> bool:
    """Recover one page under the current lease CAS and report if it filled."""
    # ``claimed`` is written before dispatch. If an older lease died in that
    # state, no provider call had begun and retry is safe. ``dispatched`` is the
    # opposite: remote acceptance is unknowable after a crash, so convert it to
    # the durable operator state instead of auto-clearing it.
    maintenance_limit = 256
    try:
        conn.execute("BEGIN IMMEDIATE")
        owner = conn.execute(
            "SELECT 1 FROM metadata WHERE key=? "
            "AND json_extract(value, '$.owner')=? "
            "AND CAST(json_extract(value, '$.generation') AS INTEGER)=?",
            (
                _EMBEDDING_BACKFILL_CLAIM_KEY,
                lease.lease_id,
                lease.generation,
            ),
        ).fetchone()
        if owner is None:
            raise _BackfillLeaseLost("embedding backfill lease lost before maintenance")

        # Freeze the exact predecessor ownership tuples before changing any
        # row. BEGIN IMMEDIATE prevents a real successor from appearing while
        # this transaction is open; the tuple predicates additionally ensure
        # a replaced row can never be mistaken for the staged predecessor.
        conn.execute(
            "CREATE TEMP TABLE IF NOT EXISTS "
            "lcm_embedding_backfill_predecessor_batch("
            "source_rowid INTEGER PRIMARY KEY, embedded_id TEXT, "
            "identity_hash TEXT, lease_id TEXT, generation INTEGER, "
            "state TEXT, request_id TEXT, sort_updated_at REAL)"
        )
        conn.execute(
            "DELETE FROM lcm_embedding_backfill_predecessor_batch"
        )
        state_limits = [
            ("claimed", maintenance_limit),
            ("dispatched", maintenance_limit),
        ]
        page_full = False
        for state, state_limit in state_limits:
            # idx_lcm_embedding_inflight_maintenance serves the complete
            # identity/state/order prefix, so each predecessor class is both
            # SQL-limited and index-bounded rather than corpus-sorted.
            staged = conn.execute(
                "INSERT INTO lcm_embedding_backfill_predecessor_batch("
                "source_rowid, embedded_id, identity_hash, lease_id, generation, "
                "state, request_id, sort_updated_at) "
                "SELECT rowid, embedded_id, identity_hash, lease_id, generation, "
                "state, request_id, updated_at "
                "FROM lcm_embedding_backfill_inflight "
                "WHERE identity_hash = ? AND state = ? "
                "AND (lease_id IS NOT ? OR generation IS NOT ?) "
                "ORDER BY updated_at, embedded_id LIMIT ?",
                (
                    identity_hash,
                    state,
                    lease.lease_id,
                    lease.generation,
                    state_limit,
                ),
            )
            page_full |= staged.rowcount == state_limit
        conn.execute(
            "DELETE FROM lcm_embedding_backfill_inflight "
            "WHERE rowid IN (SELECT source_rowid "
            "FROM lcm_embedding_backfill_predecessor_batch "
            "WHERE state = 'claimed') AND state = 'claimed' AND EXISTS ("
            "SELECT 1 FROM lcm_embedding_backfill_predecessor_batch staged "
            "WHERE staged.source_rowid = lcm_embedding_backfill_inflight.rowid "
            "AND staged.embedded_id IS lcm_embedding_backfill_inflight.embedded_id "
            "AND staged.identity_hash IS lcm_embedding_backfill_inflight.identity_hash "
            "AND staged.lease_id IS lcm_embedding_backfill_inflight.lease_id "
            "AND staged.generation IS lcm_embedding_backfill_inflight.generation "
            "AND staged.request_id IS lcm_embedding_backfill_inflight.request_id "
            "AND staged.state = 'claimed')"
        )
        conn.execute(
            "UPDATE lcm_embedding_backfill_inflight "
            "SET state = 'uncertain', updated_at = ?, "
            "last_error = COALESCE(last_error, 'prior lease ended after dispatch') "
            "WHERE rowid IN (SELECT source_rowid "
            "FROM lcm_embedding_backfill_predecessor_batch "
            "WHERE state = 'dispatched') AND state = 'dispatched' AND EXISTS ("
            "SELECT 1 FROM lcm_embedding_backfill_predecessor_batch staged "
            "WHERE staged.source_rowid = lcm_embedding_backfill_inflight.rowid "
            "AND staged.embedded_id IS lcm_embedding_backfill_inflight.embedded_id "
            "AND staged.identity_hash IS lcm_embedding_backfill_inflight.identity_hash "
            "AND staged.lease_id IS lcm_embedding_backfill_inflight.lease_id "
            "AND staged.generation IS lcm_embedding_backfill_inflight.generation "
            "AND staged.request_id IS lcm_embedding_backfill_inflight.request_id "
            "AND staged.state = 'dispatched')",
            (time.time(),),
        )
        conn.commit()
        return page_full
    except Exception:
        conn.rollback()
        raise


def _mark_inflight(
    conn: sqlite3.Connection,
    identity_hash: str,
    lease: "_BackfillLease",
    embedded_ids: list[str],
    *,
    authorized_uncertain_ids: set[str] | frozenset[str] = frozenset(),
    now: float | None = None,
) -> None:
    """Reserve the exact selected rows without consuming retry authorization."""
    now = time.time() if now is None else float(now)
    authorized = {str(embedded_id) for embedded_id in authorized_uncertain_ids}
    try:
        conn.execute("BEGIN IMMEDIATE")
        owner = conn.execute(
            "SELECT 1 FROM metadata WHERE key=? "
            "AND json_extract(value, '$.owner')=? "
            "AND CAST(json_extract(value, '$.generation') AS INTEGER)=?",
            (
                _EMBEDDING_BACKFILL_CLAIM_KEY,
                lease.lease_id,
                lease.generation,
            ),
        ).fetchone()
        if owner is None:
            raise _BackfillLeaseLost("embedding backfill lease lost before reservation")

        for raw_embedded_id in embedded_ids:
            embedded_id = str(raw_embedded_id)
            if embedded_id in authorized:
                # Keep the durable state uncertain until the exact provider
                # request begins. A crash, budget expiry, or lease loss before
                # dispatch therefore cannot turn an authorized retry into an
                # ordinary automatically-discoverable row.
                cur = conn.execute(
                    "UPDATE lcm_embedding_backfill_inflight "
                    "SET lease_id=?, generation=?, claimed_at=?, request_id=NULL, "
                    "updated_at=? WHERE embedded_id=? AND identity_hash=? "
                    "AND state='uncertain'",
                    (
                        lease.lease_id,
                        lease.generation,
                        now,
                        now,
                        embedded_id,
                        identity_hash,
                    ),
                )
                if int(cur.rowcount or 0) != 1:
                    raise RuntimeError(
                        "authorized uncertain embedding changed before reservation"
                    )
                continue

            cur = conn.execute(
                "INSERT OR IGNORE INTO lcm_embedding_backfill_inflight("
                "embedded_id, identity_hash, lease_id, generation, claimed_at, "
                "state, request_id, updated_at, last_error) "
                "VALUES(?, ?, ?, ?, ?, 'claimed', NULL, ?, NULL)",
                (
                    embedded_id,
                    identity_hash,
                    lease.lease_id,
                    lease.generation,
                    now,
                    now,
                ),
            )
            if int(cur.rowcount or 0) != 1:
                raise RuntimeError("embedding candidate changed before reservation")
        conn.commit()
    except Exception:
        conn.rollback()
        raise


def _mark_dispatched(
    conn: sqlite3.Connection,
    identity_hash: str,
    lease: "_BackfillLease",
    embedded_ids: list[str],
    request_id: str,
    *,
    authorized_uncertain_ids: set[str] | frozenset[str] = frozenset(),
) -> int:
    if not embedded_ids:
        return 0
    authorized = {str(embedded_id) for embedded_id in authorized_uncertain_ids}
    try:
        conn.execute("BEGIN IMMEDIATE")
        owner = conn.execute(
            "SELECT 1 FROM metadata WHERE key=? "
            "AND json_extract(value, '$.owner')=? "
            "AND CAST(json_extract(value, '$.generation') AS INTEGER)=?",
            (
                _EMBEDDING_BACKFILL_CLAIM_KEY,
                lease.lease_id,
                lease.generation,
            ),
        ).fetchone()
        if owner is None:
            conn.rollback()
            return 0
        now = time.time()
        for raw_embedded_id in embedded_ids:
            embedded_id = str(raw_embedded_id)
            prior_state = "uncertain" if embedded_id in authorized else "claimed"
            cur = conn.execute(
                "UPDATE lcm_embedding_backfill_inflight "
                "SET state='dispatched', request_id=?, updated_at=?, "
                f"last_error=CASE WHEN {_OPEN_INFLIGHT} THEN last_error ELSE ? || substr(last_error, ?) END "
                "WHERE embedded_id=? AND identity_hash=? AND lease_id=? "
                "AND generation=? AND state=? AND request_id IS NULL",
                (
                    request_id,
                    now,
                    _FAILED_ALONE_MARK,  # an operator retry: no longer set aside once it is really sent
                    len(_NOT_INDEXABLE_MARK) + 1,
                    embedded_id,
                    identity_hash,
                    lease.lease_id,
                    lease.generation,
                    prior_state,
                ),
            )
            if int(cur.rowcount or 0) != 1:
                conn.rollback()
                return 0
        conn.commit()
        return len(embedded_ids)
    except Exception:
        conn.rollback()
        raise


def _owned_inflight_transition(
    conn: sqlite3.Connection,
    identity_hash: str,
    lease: "_BackfillLease",
    request_id: str | None,
    *,
    embedded_id: str | None = None,
    error: str | None = None,
    retryable: bool = False,
    authorized_uncertain_ids: set[str] | frozenset[str] = frozenset(),
) -> bool:
    """Mutate only the caller-owned exact request under the lease CAS."""
    authorized = {str(item) for item in authorized_uncertain_ids}
    try:
        conn.execute("BEGIN IMMEDIATE")
        owner = conn.execute(
            "SELECT 1 FROM metadata WHERE key=? "
            "AND json_extract(value, '$.owner')=? "
            "AND CAST(json_extract(value, '$.generation') AS INTEGER)=?",
            (
                _EMBEDDING_BACKFILL_CLAIM_KEY,
                lease.lease_id,
                lease.generation,
            ),
        ).fetchone()
        if owner is None:
            conn.rollback()
            return False
        if embedded_id is not None:
            embedded_id = str(embedded_id)
            if embedded_id in authorized and request_id is None:
                # Reservation deliberately leaves authorized rows uncertain;
                # no provider dispatch occurred, so there is nothing to undo.
                pass
            elif embedded_id in authorized:
                conn.execute(
                    "UPDATE lcm_embedding_backfill_inflight "
                    "SET state='uncertain', request_id=NULL, updated_at=?, "
                    "last_error=? WHERE embedded_id=? AND identity_hash=? "
                    "AND lease_id=? AND generation=? AND request_id=? "
                    "AND state='dispatched'",
                    (
                        time.time(),
                        str(error or "authorized retry was not published"),
                        embedded_id,
                        identity_hash,
                        lease.lease_id,
                        lease.generation,
                        request_id,
                    ),
                )
            elif request_id is None:
                conn.execute(
                    "DELETE FROM lcm_embedding_backfill_inflight "
                    "WHERE embedded_id=? AND identity_hash=? AND lease_id=? "
                    "AND generation=? AND state='claimed'",
                    (
                        embedded_id,
                        identity_hash,
                        lease.lease_id,
                        lease.generation,
                    ),
                )
            else:
                conn.execute(
                    "DELETE FROM lcm_embedding_backfill_inflight "
                    "WHERE embedded_id=? AND identity_hash=? AND lease_id=? "
                    "AND generation=? AND request_id=? AND state='dispatched'",
                    (
                        embedded_id,
                        identity_hash,
                        lease.lease_id,
                        lease.generation,
                        request_id,
                    ),
                )
        elif retryable:
            for authorized_id in authorized:
                conn.execute(
                    "UPDATE lcm_embedding_backfill_inflight "
                    "SET state='uncertain', request_id=NULL, updated_at=?, "
                    "last_error=? WHERE embedded_id=? AND identity_hash=? "
                    "AND lease_id=? AND generation=? AND request_id=? "
                    "AND state='dispatched'",
                    (
                        time.time(),
                        str(error or "authorized retry was definitively rejected"),
                        authorized_id,
                        identity_hash,
                        lease.lease_id,
                        lease.generation,
                        request_id,
                    ),
                )
            if authorized:
                placeholders = ",".join("?" for _ in authorized)
                conn.execute(
                    "DELETE FROM lcm_embedding_backfill_inflight "
                    "WHERE identity_hash=? AND lease_id=? AND generation=? "
                    f"AND request_id=? AND state='dispatched' "
                    f"AND embedded_id NOT IN ({placeholders})",
                    (
                        identity_hash,
                        lease.lease_id,
                        lease.generation,
                        request_id,
                        *sorted(authorized),
                    ),
                )
            else:
                conn.execute(
                    "DELETE FROM lcm_embedding_backfill_inflight "
                    "WHERE identity_hash=? AND lease_id=? AND generation=? "
                    "AND request_id=? AND state='dispatched'",
                    (
                        identity_hash,
                        lease.lease_id,
                        lease.generation,
                        request_id,
                    ),
                )
        else:
            conn.execute(
                "UPDATE lcm_embedding_backfill_inflight "
                "SET state='uncertain', updated_at=?, last_error=? "
                "WHERE identity_hash=? AND lease_id=? AND generation=? "
                "AND request_id=? AND state='dispatched'",
                (
                    time.time(),
                    str(error or "remote acceptance could not be verified"),
                    identity_hash,
                    lease.lease_id,
                    lease.generation,
                    request_id,
                ),
            )
        conn.commit()
        return True
    except Exception:
        conn.rollback()
        raise


def _embedding_backfill_options(
    tokens: list[str],
) -> tuple[bool, int, bool, str, str, bool, str | None] | str:
    apply = False
    limit = 200
    retry_uncertain = False
    corpus = "summary"
    policy = ""
    confirm_raw_text = False
    expected_dtype: str | None = None
    seen_corpus = False
    seen_policy = False
    seen_dtype = False
    index = 0
    while index < len(tokens):
        token = tokens[index].lower()
        if token == "--apply" and not apply:
            apply = True
            index += 1
            continue
        if token == "--dtype" and index + 1 < len(tokens) and not seen_dtype:
            expected_dtype = tokens[index + 1].lower()
            if expected_dtype not in config_choices.EMBEDDING_STORAGE_DTYPES:
                return "`--dtype` must be one of `float32` or `int8`."
            seen_dtype = True
            index += 2
            continue
        if token == "--retry-uncertain" and not retry_uncertain:
            retry_uncertain = True
            index += 1
            continue
        if token == "--confirm-raw-text" and not confirm_raw_text:
            confirm_raw_text = True
            index += 1
            continue
        if token == "--limit" and index + 1 < len(tokens):
            try:
                limit = int(tokens[index + 1])
            except ValueError:
                return "`--limit` must be a positive integer."
            if limit < 1:
                return "`--limit` must be a positive integer."
            index += 2
            continue
        if token == "--corpus" and index + 1 < len(tokens) and not seen_corpus:
            corpus = tokens[index + 1].lower()
            if corpus not in {"summary", "chunks", "both"}:
                return "`--corpus` must be one of `summary`, `chunks`, or `both`."
            seen_corpus = True
            index += 2
            continue
        if token == "--policy" and index + 1 < len(tokens) and not seen_policy:
            policy = tokens[index + 1].lower()
            if policy not in VALID_CONTENT_POLICIES:
                return "`--policy` must be one of `conversational`, `heads`, or `full`."
            seen_policy = True
            index += 2
            continue
        return (
            "`/lcm embed backfill` accepts only `--apply`, `--retry-uncertain`, "
            "`--confirm-raw-text`, `--limit N`, `--corpus summary|chunks|both`, "
            "`--policy conversational|heads|full`, and `--dtype float32|int8`."
        )
    if retry_uncertain and not apply:
        return "`--retry-uncertain` requires `--apply` because it may incur charges."
    if policy and corpus == "summary":
        return "`--policy` only applies to the chunk corpus; add `--corpus chunks`."
    if confirm_raw_text and corpus == "summary":
        return (
            "`--confirm-raw-text` only applies to the chunk corpus; add "
            "`--corpus chunks` or `--corpus both`."
        )
    return apply, limit, retry_uncertain, corpus, policy, confirm_raw_text, expected_dtype


def _embedding_backfill_report(
    *,
    mode: str,
    status: str,
    provider: str,
    model: str,
    pending: int,
    selected: int,
    estimated_tokens: int,
    estimated_cost_tokens: int,
    estimated_batches: int,
    embedded: int,
    skipped: list[tuple[str, str]],
    failed: list[tuple[str, str]],
    remaining: int,
    duration: float,
    consumed_tokens: int,
    error: str | None = None,
    in_flight: int = 0,
    uncertain: int = 0,
    stop_reason: str | None = None,
    corpus: str | None = None,
    policy: str | None = None,
    include_next_hint: bool = True,
    privacy_revision: str | None = None,
    privacy_transformed: int = 0,
    privacy_blocked: int = 0,
    privacy_withheld: int = 0,
) -> str:
    header = "LCM embedding backfill" if corpus is None else f"LCM {corpus} backfill"
    lines = [header, f"mode: {mode}"]
    if corpus is not None:
        lines.append(f"corpus: {corpus}")
    if policy is not None:
        lines.append(f"policy: {policy}")
    lines += [
        f"status: {status}",
        f"provider: {provider}",
        f"model: {model}",
        f"pending: {pending}",
        f"selected: {selected}",
        f"estimated_tokens: {estimated_tokens}",
        f"estimated_batches: {estimated_batches}",
        f"estimated_cost_usd: ${_embedding_estimated_cost(provider, model, estimated_cost_tokens):.6f}",
        f"embedded: {embedded}",
        f"skipped_overcap: {len(skipped)}",
        f"failed: {len(failed)}",
        f"in_flight: {in_flight}",
        f"uncertain_remote_acceptance: {uncertain}",
        f"remaining: {remaining}",
        f"duration_seconds: {duration:.3f}",
        f"tokens_consumed: {consumed_tokens}",
    ]
    if privacy_revision is not None:
        lines.extend([
            f"privacy_revision: {privacy_revision}",
            f"privacy_transformed: {privacy_transformed}",
            f"privacy_blocked: {privacy_blocked}",
        ])
    if stop_reason:
        lines.append(f"stop_reason: {stop_reason}")
    if privacy_withheld:
        lines.append(
            f"privacy_withheld: {privacy_withheld} document(s) refused by the "
            "privacy policy; not sent, they stay pending (an uncertain row "
            "retried with --retry-uncertain keeps its in-flight marker)"
        )
    if error:
        lines.append(f"error: {error}")
    if uncertain:
        lines.append(
            "warning: remote acceptance is uncertain; rows are excluded from "
            "automatic retry to prevent duplicate billing"
        )
        lines.append(
            "next: inspect provider records, then use `--apply --retry-uncertain` "
            "only if re-embedding is explicitly authorized"
        )
    lines.extend(
        f"skipped_detail: node_id={node_id} reason={reason}"
        for node_id, reason in skipped
    )
    lines.extend(
        f"failed_detail: node_id={node_id} reason={reason}"
        for node_id, reason in failed
    )
    if mode == "dry-run":
        lines.append("note: preview only; no provider calls or database writes were made")
        # In a `--corpus both` preview the caller emits ONE combined next-hint for
        # the whole run, so the per-corpus reports suppress their own (F6).
        if include_next_hint:
            apply_hint = (
                "/lcm embed backfill --apply"
                if corpus is None
                else f"/lcm embed backfill --corpus {corpus} --apply"
            )
            lines.append(f"next: run `{apply_hint}` to populate embeddings")
    return "\n".join(lines)


def _embedding_batches_until_stopped(batches, stop_event):
    """Check before advancing a provider generator, never during publication."""
    batches = iter(batches)
    while stop_event is None or not stop_event.is_set():
        try:
            batch = next(batches)
        except StopIteration:
            return
        yield batch


def _provider_document_batches(provider, texts: list[str], *, before_dispatch, stop_event=None):
    """Yield accepted provider requests, adapting legacy deterministic fakes."""
    method = getattr(provider, "embed_document_batches", None)
    if callable(method):
        yield from _embedding_batches_until_stopped(
            method(texts, before_dispatch=before_dispatch), stop_event,
        )
        return
    if stop_event is not None and stop_event.is_set():
        return
    before_dispatch(tuple(range(len(texts))))
    vectors = provider.embed_documents(texts)
    skipped = {
        int(index)
        for index in getattr(provider, "last_skipped_documents", [])
        if 0 <= int(index) < len(texts)
    }
    indexes = tuple(index for index in range(len(texts)) if index not in skipped)
    yield EmbeddedDocumentBatch(
        indexes=indexes,
        vectors=tuple(tuple(vector) for vector in vectors),
    )


def _prepare_embedding_provider_documents(
    documents: list[tuple[str, str, int]],
    *,
    config,
    provider_name: str,
    expected_revision: str,
) -> tuple[list[tuple[str, str, int]], str | None, int, int, str | None]:
    """Prepare provider-only text and aggregate privacy accounting."""
    if not embedding_provider_requires_privacy(provider_name):
        return documents, None, 0, 0, None
    try:
        revision = embedding_privacy_revision(config)
    except EmbeddingPrivacyPolicyError as exc:
        return [], None, 0, len(documents), str(exc)
    if revision != str(expected_revision):
        return (
            [],
            revision,
            0,
            len(documents),
            "cloud embedding privacy policy differs from registered vector "
            "identity; run `/lcm embed warmup` before dispatch",
        )
    protected_documents: list[tuple[str, str, int]] = []
    transformed = 0
    blocked = 0
    first_error: str | None = None
    for embedded_id, text, _tokens in documents:
        try:
            protected, _revision, changed = protect_embedding_text(
                text,
                config,
                expected_revision=revision,
            )
        except EmbeddingPrivacyPolicyError as exc:
            blocked += 1
            if first_error is None:
                first_error = str(exc)
            continue
        transformed += int(changed)
        protected_documents.append(
            (embedded_id, protected, count_tokens(protected))
        )
    if blocked:
        return (
            protected_documents,
            revision,
            transformed,
            blocked,
            f"cloud embedding privacy blocked {blocked} document(s): {first_error}",
        )
    return protected_documents, revision, transformed, 0, None


def _provider_chunk_document_batches(
    provider, batch, chunk_meta, *, before_dispatch, stop_event=None
):
    """Yield accepted provider requests for a chunk backfill batch.

    A contextualized provider (voyage-context-*) groups each message's chunks
    into one inputs inner-list so the context model embeds them together; every
    accepted batch still carries per-chunk flat indexes + vectors, so the
    downstream publish/lease/inflight path stays per-chunk and unchanged.
    Non-context / local providers keep the flat per-chunk document path.
    """
    if getattr(provider, "supports_contextualized_grouping", False):
        store_ids = [chunk_meta[item[0]][0] for item in batch]
        groups = [
            [(index, batch[index][1]) for index in group_indexes]
            for group_indexes in group_by_store_id(store_ids)
        ]
        yield from _embedding_batches_until_stopped(
            provider.embed_chunk_group_batches(groups, before_dispatch=before_dispatch), stop_event,
        )
        return
    yield from _provider_document_batches(
        provider, [item[1] for item in batch], before_dispatch=before_dispatch, stop_event=stop_event,
    )


def _embedding_backfill_text(tokens: list[str], engine) -> str:
    parsed = _embedding_backfill_options(tokens)
    if isinstance(parsed, str):
        return _help_text(parsed)
    apply, limit, retry_uncertain, corpus, policy, confirm_raw_text, expected_dtype = parsed
    if corpus == "chunks":
        return _chunk_backfill_text(
            engine, apply=apply, limit=limit,
            retry_uncertain=retry_uncertain, policy=policy,
            confirm_raw_text=confirm_raw_text, expected_dtype=expected_dtype,
        )
    if corpus == "both":
        summary_report = _embedding_backfill_summary_text(
            engine, apply=apply, limit=limit, retry_uncertain=retry_uncertain,
            include_next_hint=False, expected_dtype=expected_dtype,
        )
        chunk_report = _chunk_backfill_text(
            engine, apply=apply, limit=limit,
            retry_uncertain=retry_uncertain, policy=policy,
            confirm_raw_text=confirm_raw_text,
            include_next_hint=False, expected_dtype=expected_dtype,
        )
        combined = summary_report + "\n\n" + chunk_report
        if not apply:
            # One coherent next-hint matching the actual `--corpus both` invocation,
            # instead of the two contradictory per-corpus hints (F6).
            combined += (
                "\n\nnext: run `/lcm embed backfill --corpus both --apply` to "
                "populate both corpora (add `--confirm-raw-text` to authorize the "
                "chunk corpus on a cloud provider)"
            )
        return combined
    return _embedding_backfill_summary_text(
        engine, apply=apply, limit=limit, retry_uncertain=retry_uncertain,
        expected_dtype=expected_dtype,
    )


def _embedding_backfill_summary_text(
    engine, *, apply: bool, limit: int, retry_uncertain: bool,
    include_next_hint: bool = True, expected_dtype: str | None = None,
) -> str:
    from .retrieval_core import _store_resolved_db_path

    resolved_db = _store_resolved_db_path(engine._store)
    result = _embedding_backfill_summary_run(
        engine._config, resolved_db, apply=apply, limit=limit,
        retry_uncertain=retry_uncertain, include_next_hint=include_next_hint,
        expected_dtype=expected_dtype,
    )
    if isinstance(result, str):
        return result
    if apply and not result["error"] and (result["embedded"] or result["status"] == "complete"):
        # Operator progress supersedes an older automatic-pass failure in /lcm doctor (#1959).
        clear_incremental_embedding_failures(resolved_db)
    return _embedding_backfill_report(**result)


def _summary_backfill_estimates(
    *, documents: list[tuple[str, str, int]], provider_name, config,
) -> tuple[int, int, int]:
    est_tokens = sum(document[2] for document in documents)
    est_cost_tokens = sum(
        document[2]
        for document in documents
        if provider_name.lower() != "voyage"
        or document[2] <= _VOYAGE_MAX_DOCUMENT_TOKENS
    )
    est_batches = _embedding_batch_estimate(
        provider_name,
        [document[2] for document in documents],
        getattr(config, "embedding_max_batch_items", None),
    )
    return est_tokens, est_cost_tokens, est_batches


def _record_embedding_catchup(db_path, task: str, identity: str, remaining: int | bool, *, operator_retry: int = 0,
                              scan_state=None) -> None:
    """Best-effort advisory state after publication; never fail embedding work."""
    try:
        conn = writer_connection(db_path, timeout=5.0)
        try:
            with conn:
                if scan_state is None:
                    conn.execute(
                        "INSERT INTO metadata(key, value) VALUES(?, ?) "
                        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                        (f"embedding_catchup:{task}:{identity}",
                         json.dumps({"remaining": remaining, "operator_retry": operator_retry, "updated_at": time.time()})),
                    )
                    return
                state = scan_state or {}
                record = {"remaining": remaining, "operator_retry": operator_retry,
                          "updated_at": time.time(), "inflight_cursor": state.get("inflight_cursor", ""),
                          "inflight_actionable_seen": state.get("inflight_actionable_seen", False),
                          "inflight_uncertain_count": state.get("inflight_uncertain_count", 0),
                          "inflight_cycle_started_at": state.get("inflight_cycle_started_at", 0)}
                if task == "chunk":
                    record["scan_max_store_id"] = state.get("max_store_id")
                    record["pending_at_scan"] = state.get("pending_at_scan")
                    # Oldest and newest message of the finished part: recall uses it while the rest is missing.
                    record["indexed_from"], record["indexed_through"] = state.get("bounds") or (None, None)
                value = json.dumps(record)
                conn.execute(
                    "INSERT INTO metadata(key, value) SELECT ?, CASE WHEN ? IS NOT NULL AND "
                    "EXISTS (SELECT 1 FROM messages WHERE store_id > ?) "
                    "THEN json_set(?, '$.remaining', json('true')) ELSE ? END "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    (f"embedding_catchup:{task}:{identity}", state.get("max_store_id"),
                     state.get("max_store_id"), value, value),
                )
        finally:
            conn.close()
    except Exception:
        logging.getLogger(__name__).debug("Could not record embedding catch-up state", exc_info=True)


def _summary_backfill_privacy_migration(
    config, profile: sqlite3.Row, *, retry_uncertain: bool,
) -> EmbeddingIdentity | None:
    """Plan the replacement identity for an ordinary backfill of filtered summaries."""
    if retry_uncertain or getattr(config, "embedding_privacy_enabled", None) is True:
        return None
    revision, suffix = split_prefix_revision(str(profile["revision"] or ""))
    if not revision.startswith("privacy:v"):
        return None

    provider_name = str(profile["provider"])
    configured_provider = config_choices.normalize_embedding_provider(config.embedding_provider)
    model = str(profile["model_name"])
    dtype = str(profile["dtype"] or "float32")
    if (
        provider_name != embedding_provider_id(configured_provider)
        or not embedding_provider_requires_privacy(provider_name)
        or model != effective_embedding_model(configured_provider, config.embedding_model)
        or suffix != embedding_prefix_suffix(config, provider_name)
        or dtype != _resolve_storage_dtype(config)
    ):
        return None

    return EmbeddingIdentity.canonical(
        provider_name, model, "privacy:off" + suffix, profile["dim"], dtype,
        profile["byteorder"], "summary+prefix" if suffix else "summary",
    )


def _embedding_backfill_summary_run(
    config, db_path, *, apply: bool, limit: int, retry_uncertain: bool,
    include_next_hint: bool = True, expected_dtype: str | None = None, stop_event=None,
    maintenance_slice: float = 0.0, cloud_catchup: bool = False, retry_before=None,
) -> str | dict[str, Any]:
    """Summary backfill core: refusal text, or the report fields (#1014).

    Shared by `/lcm embed backfill` and the incremental maintenance pass.
    """
    mode = "apply" if apply else "dry-run"
    started = time.monotonic()

    if not bool(getattr(config, "embeddings_enabled", False)):
        return "\n".join([
            "LCM embedding backfill",
            f"mode: {mode}",
            "status: refused",
            "error: embeddings are disabled; set LCM_EMBEDDINGS_ENABLED=true, then run `/lcm embed warmup`",
        ])

    # Resolve the active profile (read-only) — needed by both modes. The
    # *pending* set for apply is (re-)discovered AFTER the lease is claimed.
    try:
        read_conn = _embedding_read_connection(db_path)
    except sqlite3.Error as exc:
        return "\n".join([
            "LCM embedding backfill",
            f"mode: {mode}",
            "status: refused",
            f"error: embedding database is unavailable ({exc}); run `/lcm embed warmup` first",
        ])
    try:
        profile = _embedding_current_profile(read_conn)
        if profile is None:
            return "\n".join([
                "LCM embedding backfill",
                f"mode: {mode}",
                "status: refused",
                "error: no current embedding profile is registered; run `/lcm embed warmup` first",
            ])
        identity = str(profile["identity_hash"])
        model = str(profile["model_name"])
        provider_name = str(profile["provider"])
        profile_revision, profile_suffix = split_prefix_revision(str(profile["revision"] or ""))
        profile_dtype = str(profile["dtype"] or "float32")
        if expected_dtype is not None and expected_dtype != profile_dtype:
            return "\n".join([
                "LCM embedding backfill",
                f"mode: {mode}",
                "status: refused",
                f"error: --dtype {expected_dtype} does not match the registered "
                f"summary profile dtype ({profile_dtype}); re-run `/lcm embed warmup` "
                f"with LCM_EMBEDDING_STORAGE_DTYPE={expected_dtype} to register that identity",
            ])
        if apply and (profile_suffix or config.embedding_query_prefix or config.embedding_document_prefix):
            try:
                prefix_provider = resolve_provider(config, for_backfill=True)
            except Exception as exc:
                return "\n".join(["LCM embedding backfill", "mode: apply", "status: error", f"error: {exc}"])
            if profile_suffix != getattr(prefix_provider, "identity_revision_suffix", ""):
                return "configured provider does not match the current profile: embedding prefix settings changed; run /lcm embed warmup, then backfill"
        if not apply:
            replacement = _summary_backfill_privacy_migration(config, profile, retry_uncertain=retry_uncertain)
            if replacement is not None:
                identity = replacement.identity_hash
                profile_revision, _ = split_prefix_revision(replacement.revision)
            pending, rows = _embedding_pending_rows(read_conn, identity, limit)
    except sqlite3.Error as exc:
        return "\n".join([
            "LCM embedding backfill",
            f"mode: {mode}",
            "status: error",
            f"error: could not discover pending summaries ({exc})",
        ])
    finally:
        read_conn.close()

    if not apply:
        raw_documents = [
            (str(row["node_id"]), str(row["summary"]), count_tokens(row["summary"]))
            for row in rows
        ]
        (
            documents,
            privacy_revision,
            privacy_transformed,
            privacy_blocked,
            privacy_error,
        ) = _prepare_embedding_provider_documents(
            raw_documents,
            config=config,
            provider_name=provider_name,
            expected_revision=profile_revision,
        )
        privacy_withheld = (
            privacy_blocked
            if privacy_revision is not None and privacy_revision == profile_revision
            else 0
        )
        if privacy_withheld:
            privacy_error = None
        estimated_tokens, estimated_cost_tokens, estimated_batches = _summary_backfill_estimates(
            documents=documents, provider_name=provider_name, config=config,
        )
        return dict(
            mode=mode,
            status="refused" if privacy_error else "dry-run",
            provider=provider_name,
            model=model,
            pending=pending,
            selected=len(raw_documents),
            estimated_tokens=estimated_tokens,
            estimated_cost_tokens=estimated_cost_tokens,
            estimated_batches=estimated_batches,
            embedded=0,
            skipped=[],
            failed=[],
            remaining=pending,
            duration=time.monotonic() - started,
            consumed_tokens=0,
            error=privacy_error,
            include_next_hint=include_next_hint and privacy_error is None,
            privacy_revision=privacy_revision,
            privacy_transformed=privacy_transformed,
            privacy_blocked=privacy_blocked,
            privacy_withheld=privacy_withheld,
        )

    ttl_s = _embedding_backfill_lease_ttl_s()
    heartbeat_s = _embedding_backfill_heartbeat_s()
    budget_s = min(1.0, maintenance_slice) if maintenance_slice else _embedding_backfill_budget_s()

    store: VectorStore | None = None
    lease: _BackfillLease | None = None
    documents: list[tuple[str, str, int]] = []
    pending = 0
    embedded = 0
    skipped: list[tuple[str, str]] = []
    failed: list[tuple[str, str]] = []
    consumed_tokens = 0
    error: str | None = None
    stop_reason: str | None = None
    retry_after_s, request_by_index = None, {}
    lease_lost = False
    identity_superseded = False
    budget_exhausted = False
    privacy_revision: str | None = None
    privacy_transformed = 0
    privacy_blocked = 0
    privacy_withheld = 0
    try:
        store = VectorStore(db_path, config=config)
        conn = store.connection
        _ensure_inflight_table(conn)
        # Claim BEFORE discovery: acquire the lease, then re-query pending rows
        # so the batch reflects the state at claim time, not a stale pre-claim
        # snapshot another writer may have since drained.
        lease = _acquire_embedding_backfill_lease(
            conn, ttl_s=ttl_s, heartbeat_s=heartbeat_s
        )
        if lease is None:
            return _BackfillRefusal("\n".join([
                "LCM embedding backfill",
                "mode: apply",
                "status: refused",
                "error: another embedding backfill holds the lease; retry after it exits or after the lease TTL expires",
            ]), reason="lease_held")
        # Register the default-off summary identity alongside the old vectors.
        # Ordinary backfill discovers the summaries as pending under it.
        replacement = _summary_backfill_privacy_migration(config, profile, retry_uncertain=retry_uncertain)
        if replacement is not None:
            with store._write_transaction():
                if _embedding_current_profile(conn) == profile and lease.renew(force=True):
                    profile_revision, _ = split_prefix_revision(replacement.revision)
                    identity = store.register_profile(
                        replacement.model_name, replacement.provider, replacement.dim, revision=profile_revision,
                        revision_suffix=profile_suffix, dtype=replacement.dtype, byteorder=replacement.byteorder,
                    )
        _prepare_inflight_for_lease(conn, identity, lease)
        captured_identity = store.capture_identity(model, provider=provider_name)
        if captured_identity.identity_hash != identity:
            raise ValueError(
                "active embedding identity changed before backfill dispatch; "
                "run `/lcm embed warmup` and retry"
            )
        # A risky retry invocation is an exact, exclusive authorization for
        # the bounded uncertain rows selected here. Ordinary pending work is
        # deliberately left for a normal invocation, so a newer ordinary row
        # can never displace an older authorized row under --limit.
        deferred = cloud_bad_requests(db_path, identity) if cloud_catchup else frozenset()
        if retry_uncertain:
            # An operator retry also sends what automatic passes have set aside.
            set_aside = stop_event is None and _not_indexable_count(conn, identity) > 0
            cutoff = time.time() - 600.0 if maintenance_slice else retry_before
            pending, rows = _embedding_authorized_uncertain_rows(
                conn, identity, limit, **({"retry_before": cutoff} if cutoff is not None else {}),
                **({"set_aside": True} if set_aside else {}),
            )
            rows = [row for row in rows if str(row["node_id"]) not in deferred]
            authorized_uncertain_ids = {
                str(row["node_id"]) for row in rows
            }
        else:
            pending, rows = _embedding_pending_rows(conn, identity, limit, **({"deferred": deferred} if deferred else {}))
            authorized_uncertain_ids = set()
        # A failed local batch goes out again text by text, so that a bad one keeps no others back (#3938).
        one_by_one = retry_uncertain and embedding_provider_id(provider_name) == "fastembed"
        raw_documents = [
            (str(row["node_id"]), str(row["summary"]), count_tokens(row["summary"]))
            for row in rows
        ]
        (
            documents,
            privacy_revision,
            privacy_transformed,
            privacy_blocked,
            privacy_error,
        ) = _prepare_embedding_provider_documents(
            raw_documents,
            config=config,
            provider_name=provider_name,
            expected_revision=profile_revision,
        )
        privacy_withheld = (
            privacy_blocked
            if privacy_revision is not None and privacy_revision == profile_revision
            else 0
        )
        if privacy_withheld:
            privacy_error = None
        if privacy_error is not None:
            error = privacy_error
            stop_reason = "privacy_refused"

        # Bulk backfill bypasses the interactive per-minute spend guard (it has
        # its own op budget + lease); otherwise a large --apply run trips the
        # 60/min guard mid-way and stalls.
        provider = (
            None
            if privacy_error is not None or (privacy_withheld and not documents)
            else resolve_provider(config, for_backfill=True)
        )
        if privacy_error is not None or (privacy_withheld and not documents):
            pass
        elif provider is None:
            error = "embedding provider is not configured; run `/lcm embed warmup`"
        elif (
            provider.model_id != model
            or str(provider.provider_id).lower() != provider_name.lower()
            or profile_suffix != getattr(provider, "identity_revision_suffix", "")
        ):
            error = "configured provider does not match the current profile; run `/lcm embed warmup`"
        else:
            batch_size = 1 if one_by_one else _embedding_backfill_batch_size(
                getattr(config, "embedding_max_batch_items", None)
            )
            for offset in range(0, len(documents), batch_size):
                if stop_event is not None and stop_event.is_set():
                    stop_reason = "process_exit"
                    break
                # Renew the heartbeat lease; if it was stolen (TTL lapsed and a
                # second owner took over), stop rather than write under a lease
                # we no longer hold.
                if not lease.renew():
                    lease_lost = True
                    stop_reason = "lease_lost"
                    break
                if (budget_s > 0 and (time.monotonic() - started) > budget_s
                        and not (maintenance_slice and offset == 0)):
                    budget_exhausted = True
                    stop_reason = "op_budget_exhausted"
                    break
                batch = documents[offset:offset + batch_size]
                # Claim the bounded outer batch. The provider invokes the
                # callback immediately before EACH real sub-request, and only
                # those exact indexes become dispatched under that request's
                # distinct durable id.
                batch_authorized_ids = {
                    item[0]
                    for item in batch
                    if item[0] in authorized_uncertain_ids
                }
                _mark_inflight(
                    conn,
                    identity,
                    lease,
                    [item[0] for item in batch],
                    authorized_uncertain_ids=batch_authorized_ids,
                )
                request_by_index: dict[int, str] = {}
                indexes_by_request: dict[str, set[int]] = {}
                transitioned_requests: set[str] = set()
                latest_request_id: str | None = None

                def before_dispatch(indexes: tuple[int, ...]) -> None:
                    nonlocal latest_request_id
                    normalized = _normalize_summary_backfill_indexes(
                        indexes=indexes, batch=batch, request_by_index=request_by_index,
                    )
                    if privacy_revision is not None:
                        try:
                            validate_embedding_privacy_dispatch(
                                [batch[index][1] for index in normalized],
                                config,
                                expected_revision=privacy_revision,
                            )
                        except EmbeddingPrivacyPolicyError as exc:
                            raise ProviderPreDispatchError(str(exc)) from exc
                    request_id = uuid.uuid4().hex
                    ids = [batch[index][0] for index in normalized]
                    if _mark_dispatched(
                        conn,
                        identity,
                        lease,
                        ids,
                        request_id,
                        authorized_uncertain_ids=batch_authorized_ids,
                    ) != len(ids):
                        raise EmbeddingProviderError(
                            "embedding lease lost before provider dispatch"
                        )
                    indexes_by_request[request_id] = set(normalized)
                    request_by_index.update(
                        (index, request_id) for index in normalized
                    )
                    latest_request_id = request_id

                try:
                    accepted_indexes: set[int] = set()
                    for accepted_batch in _provider_document_batches(
                        provider,
                        [item[1] for item in batch],
                        before_dispatch=before_dispatch, stop_event=stop_event,
                    ):
                        if len(accepted_batch.indexes) != len(accepted_batch.vectors):
                            raise EmbeddingProviderError(
                                "provider returned a different number of indexes and embeddings"
                            )
                        publish_rows = []
                        publish_items = []
                        for batch_index, vector in zip(
                            accepted_batch.indexes, accepted_batch.vectors
                        ):
                            index = int(batch_index)
                            if index < 0 or index >= len(batch) or index in accepted_indexes:
                                raise EmbeddingProviderError(
                                    "provider returned an invalid accepted document index"
                                )
                            accepted_indexes.add(index)
                            item = batch[index]
                            request_id = request_by_index.get(index)
                            if request_id is None:
                                raise EmbeddingProviderError(
                                    "provider returned an embedding before durable dispatch"
                                )
                            publish_rows.append(
                                (item[0], "summary", model, vector, request_id)
                            )
                            publish_items.append((item, request_id))
                        # One BEGIN IMMEDIATE per accepted network batch (one fsync)
                        # instead of one per row; each row still runs the full CAS
                        # under its own savepoint, so a mid-batch failure quarantines
                        # only its request while the committed siblings survive.
                        try:
                            published_results = store.publish_embedding_batch_under_lease(
                                publish_rows,
                                identity=captured_identity,
                                claim_key=_EMBEDDING_BACKFILL_CLAIM_KEY,
                                lease_id=lease.lease_id,
                                generation=lease.generation,
                            )
                        except Exception as publish_exc:
                            # The batch publish CALL itself failed locally (e.g.
                            # SQLITE_BUSY on BEGIN IMMEDIATE, or a commit I/O
                            # error) -- NOT a provider error. The generic handler
                            # below would mislabel it provider_error and omit
                            # these rows from `failed` (accepted_indexes already
                            # holds them, so failed_indexes is empty). Record
                            # every accepted-batch row as a local_error failure
                            # here; the rows still go uncertain via the inflight
                            # fallback in the outer handler, now carrying the
                            # correct local_error reason text.
                            local_reason = f"local_error:{publish_exc}"
                            failed.extend(
                                (item[0], local_reason) for item, _rid in publish_items
                            )
                            raise _LocalPublishError(local_reason) from publish_exc
                        for result, (item, request_id) in zip(
                            published_results,
                            publish_items,
                        ):
                            if result.error is not None:
                                exc = result.error
                                failed.append((item[0], f"record_error:{exc}"))
                                if not _owned_inflight_transition(
                                    conn,
                                    identity,
                                    lease,
                                    request_id,
                                    error=f"accepted remotely; local publish failed: {exc}",
                                    authorized_uncertain_ids=batch_authorized_ids,
                                ):
                                    lease_lost = True
                                    stop_reason = "lease_lost"
                                else:
                                    transitioned_requests.add(request_id)
                                    raise EmbeddingProviderError(
                                        "accepted remotely; local publication failed"
                                    ) from exc
                                break
                            publish_outcome = result.outcome
                            if publish_outcome is EmbeddingPublishOutcome.OWNERSHIP_LOST:
                                lease_lost = True
                                stop_reason = "lease_lost"
                                break
                            if (
                                publish_outcome
                                is EmbeddingPublishOutcome.IDENTITY_SUPERSEDED
                            ):
                                identity_superseded = True
                                stop_reason = "identity_superseded"
                                failed.append(
                                    (
                                        item[0],
                                        "identity_superseded_after_remote_acceptance",
                                    )
                                )
                                transitioned_requests.add(request_id)
                                break
                            embedded += 1
                            consumed_tokens += item[2]
                        if lease_lost or identity_superseded:
                            break
                    if lease_lost or identity_superseded:
                        break
                    if stop_event is not None and stop_event.is_set():
                        stop_reason = "process_exit"
                        # The accepted batch is committed. Only un-dispatched
                        # claims may be cleared; ordinary discovery resumes them.
                        for index, item in enumerate(batch):
                            if index not in request_by_index and not _owned_inflight_transition(
                                conn, identity, lease, None, embedded_id=item[0],
                                authorized_uncertain_ids=batch_authorized_ids,
                            ):
                                lease_lost = True
                                stop_reason = "lease_lost"
                                break
                        break
                    skipped_indexes = {
                        int(index)
                        for index in getattr(provider, "last_skipped_documents", [])
                        if 0 <= int(index) < len(batch)
                    }
                    for index in sorted(skipped_indexes):
                        skipped.append((batch[index][0], "provider_document_token_cap"))
                        request_id = request_by_index.get(index)
                        if not _owned_inflight_transition(
                            conn,
                            identity,
                            lease,
                            request_id,
                            embedded_id=batch[index][0],
                            error="provider document token cap",
                            authorized_uncertain_ids=batch_authorized_ids,
                        ):
                            lease_lost = True
                            stop_reason = "lease_lost"
                            break
                    unresolved = set(range(len(batch))) - accepted_indexes - skipped_indexes
                    if unresolved:
                        raise EmbeddingProviderError(
                            "provider did not resolve every dispatched document"
                        )
                except Exception as exc:
                    if isinstance(exc, _LocalPublishError):
                        # Local storage/lock failure of the batch publish call:
                        # the accepted rows were already appended to `failed` with
                        # this reason; do not relabel it a provider error.
                        reason = exc.reason
                    elif isinstance(exc, VoyageError):
                        reason = f"provider_{exc.kind}:{exc}"
                    else:
                        reason = f"provider_error:{exc}"
                    status_code = getattr(exc, "status_code", None)
                    cloud_rejection = cloud_catchup and status_code in (400, 401, 403, 429)
                    definitive_rejection = (
                        isinstance(exc, ProviderPreDispatchError)
                        or cloud_rejection
                        or (
                            isinstance(exc, VoyageError)
                            and exc.kind in {"auth", "bad_request", "rate_limit"}
                        )
                    )
                    if latest_request_id is not None:
                        failed_indexes = indexes_by_request[latest_request_id] - accepted_indexes
                        failed.extend((batch[index][0], reason) for index in failed_indexes)
                        inflight_error = (
                            _failed_alone_reason(conn, identity, batch[0], provider, exc, reason)
                            if one_by_one and failed_indexes else reason
                        )
                        if cloud_rejection and status_code == 400:
                            cloud_bad_requests(db_path, identity, (batch[index][0] for index in failed_indexes))
                        if (
                            not lease_lost
                            and latest_request_id not in transitioned_requests
                            and not _owned_inflight_transition(
                                conn,
                                identity,
                                lease,
                                latest_request_id,
                                error=inflight_error,
                                retryable=definitive_rejection,
                                authorized_uncertain_ids=batch_authorized_ids,
                            )
                        ):
                            lease_lost = True
                            stop_reason = "lease_lost"
                    # Exact rows not yet handed to a provider remain provably
                    # unsent; clear their claims so ordinary discovery can
                    # retry them without operator billing authorization.
                    if not lease_lost:
                        for index, item in enumerate(batch):
                            if index in request_by_index:
                                continue
                            if not _owned_inflight_transition(
                                conn,
                                identity,
                                lease,
                                None,
                                embedded_id=item[0],
                                authorized_uncertain_ids=batch_authorized_ids,
                            ):
                                lease_lost = True
                                stop_reason = "lease_lost"
                                break
                    if (cloud_rejection and status_code in (401, 403)) or isinstance(exc, VoyageError) and exc.kind == "auth":
                        error = f"provider authentication failed; {exc}"
                        break
                    if cloud_rejection and not lease_lost and status_code == 429:
                        stop_reason, retry_after_s = "rate_limit", getattr(exc, "retry_after_s", None)
                        break
                    if (
                        isinstance(exc, ProviderPreDispatchError)
                        and "cloud embedding privacy" in str(exc).lower()
                    ):
                        error = str(exc)
                        stop_reason = "privacy_refused"
                        break
    except _BackfillLeaseLost:
        lease_lost = True
        stop_reason = "lease_lost"
    except Exception as exc:
        error = str(exc)
    finally:
        if store is not None:
            if lease is not None and not lease_lost and not identity_superseded:
                try:
                    lease.release()
                except Exception as exc:
                    error = (
                        f"{error}; lease release failed: {exc}"
                        if error
                        else f"lease release failed: {exc}"
                    )
            store.close()

    remaining, in_flight_count, uncertain_count = _embedding_backfill_remaining(
        db_path, identity, pending, embedded
    )
    operator_retry = uncertain_count if embedding_provider_id(provider_name) != "fastembed" else 0
    _record_embedding_catchup(db_path, "summary", identity, remaining + in_flight_count + uncertain_count - operator_retry, operator_retry=operator_retry)
    selected_embeddable = len(documents) - len(skipped)
    status = _embedding_backfill_status(
        error=error,
        lease_lost=lease_lost,
        budget_exhausted=budget_exhausted,
        embedded=embedded,
        selected_embeddable=selected_embeddable,
        failed=failed,
        uncertain=uncertain_count,
        skipped=len(skipped),
        privacy_withheld=privacy_withheld,
    )
    estimated_tokens, estimated_cost_tokens, estimated_batches = _summary_backfill_estimates(
        documents=documents, provider_name=provider_name, config=config,
    )
    return dict(
        mode=mode,
        status=status,
        provider=provider_name,
        model=model,
        pending=pending,
        selected=len(documents) + privacy_withheld,
        estimated_tokens=estimated_tokens,
        estimated_cost_tokens=estimated_cost_tokens,
        estimated_batches=estimated_batches,
        embedded=embedded,
        skipped=skipped,
        failed=failed,
        remaining=remaining,
        duration=time.monotonic() - started,
        consumed_tokens=consumed_tokens,
        error=error,
        in_flight=in_flight_count,
        uncertain=uncertain_count,
        stop_reason=stop_reason,
        **({"retry_after_s": retry_after_s, "dispatched": bool(request_by_index or failed)} if cloud_catchup else {}),
        privacy_revision=privacy_revision,
        privacy_transformed=privacy_transformed,
        privacy_blocked=privacy_blocked,
        privacy_withheld=privacy_withheld,
    )


def _normalize_summary_backfill_indexes(
    *, indexes: tuple[int, ...], batch: list[tuple[str, str, int]],
    request_by_index: dict[int, str],
) -> tuple[int, ...]:
    """Normalize and validate one summary backfill request's page indexes."""
    normalized = tuple(int(index) for index in indexes)
    if (
        not normalized
        or len(set(normalized)) != len(normalized)
        or any(index < 0 or index >= len(batch) for index in normalized)
        or any(index in request_by_index for index in normalized)
    ):
        raise EmbeddingProviderError(
            "provider dispatched invalid or duplicate document indexes"
        )
    return normalized


def _embedding_backfill_remaining(
    db_path, identity_hash: str, pending: int, embedded: int
) -> tuple[int, int, int]:
    """Re-read pending + in_flight counts after an apply run for a truthful report."""
    try:
        check_conn = _embedding_read_connection(db_path)
        try:
            remaining, _ = _embedding_pending_rows(check_conn, identity_hash, 1)
            try:
                in_flight, uncertain = _embedding_inflight_counts(check_conn, identity_hash, eligible=
                    "AND embedded_id IN (SELECT CAST(node_id AS TEXT) FROM summary_nodes WHERE depth=0 AND lcm_summary_has_text(summary)=1)")
            except sqlite3.OperationalError:
                in_flight = 0
                uncertain = 0
        finally:
            check_conn.close()
    except sqlite3.Error:
        remaining = max(0, pending - embedded)
        in_flight = 0
        uncertain = 0
    return remaining, in_flight, uncertain


# -- Chunk corpus backfill -------------------------------------------------
#
# The chunk corpus reuses the shipped lease/inflight/uncertain MACHINERY
# unchanged (``_ensure_inflight_table``, ``_acquire_embedding_backfill_lease``,
# ``_prepare_inflight_for_lease``, ``_mark_inflight``, ``_mark_dispatched``,
# ``_owned_inflight_transition``, ``_provider_document_batches``) — those
# functions key on ``(embedded_id, identity_hash)`` and are corpus-agnostic, so
# a chunk's ``store_id:chunk_index`` id and its distinct task='chunk' identity
# share the one inflight table with summaries without collision. Only discovery
# (policy-chunked messages vs summary_nodes) and the publish call differ.


def _chunk_current_profile(conn: sqlite3.Connection) -> sqlite3.Row | None:
    try:
        return conn.execute(
            """
            SELECT identity_hash, model_name, provider, revision, dim, dtype,
                   byteorder, task, registered_at
            FROM lcm_embedding_profile
            WHERE active = 1 AND archived_at IS NULL AND task IN ('chunk', 'chunk+prefix')
            ORDER BY registered_at DESC, identity_hash DESC
            LIMIT 1
            """
        ).fetchone()
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc).lower():
            return None
        raise


def _chunk_embedded_ids(conn: sqlite3.Connection, identity_hash: str | None) -> set[str]:
    if not identity_hash:
        return set()
    exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='lcm_chunk_meta'"
    ).fetchone()
    if exists is None:
        return set()
    return {
        str(row[0])
        for row in conn.execute(
            "SELECT chunk_id FROM lcm_chunk_meta WHERE identity_hash = ?",
            (identity_hash,),
        ).fetchall()
    }


def _chunk_inflight_ids(conn: sqlite3.Connection, identity_hash: str | None) -> set[str]:
    if not identity_hash:
        return set()
    exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' "
        "AND name='lcm_embedding_backfill_inflight'"
    ).fetchone()
    if exists is None:
        return set()
    return {
        str(row[0])
        for row in conn.execute(
            "SELECT embedded_id FROM lcm_embedding_backfill_inflight "
            "WHERE identity_hash = ?",
            (identity_hash,),
        ).fetchall()
    }


def _not_indexable_chunks(conn: sqlite3.Connection, identity_hash: str | None) -> dict[str, int]:
    """Chunks the local model cannot encode, with their message: settled for coverage without a vector (#3938)."""
    try:
        return {str(row[0]): int(row[1]) for row in conn.execute(
            "SELECT embedded_id, CAST(embedded_id AS INTEGER) FROM lcm_embedding_backfill_inflight "
            f"WHERE identity_hash = ? AND instr(embedded_id, ':') > 1 AND NOT ({_open_inflight(conn)})", (identity_hash,),
        )}
    except sqlite3.OperationalError:
        return {}  # table not created yet


def _not_indexable_messages(conn: sqlite3.Connection, identity_hash: str | None) -> set[int]:
    return set(_not_indexable_chunks(conn, identity_hash).values())


_CHUNK_PARTIAL_WARNED = set()


def _chunk_partial_ids(conn, identity_hash, *, backlog=False):
    saved = conn.execute(
        "SELECT value FROM metadata WHERE key=?", (f"chunk_partial_messages:{identity_hash}",),
    ).fetchone()
    warning_value = saved[0] if saved else None
    try:
        ids = json.loads(saved[0]) if saved else []
        if isinstance(ids, dict):
            if any(type(ids.get(k)) is not int or ids[k] < 0 for k in ("cursor", "turn")):
                raise ValueError("invalid partial cursor")
            if "repair_pending" in ids:
                marker = ids["repair_pending"]
                if not isinstance(marker, str) or len(marker) != 16 or any(c not in "0123456789abcdef" for c in marker):
                    raise ValueError("invalid partial repair marker")
                if backlog:
                    warning_value = marker
                    raise ValueError("pending partial repair")
            ids = ids.get("ids")
        if not isinstance(ids, list) or any(type(i) is not int for i in ids):
            raise ValueError("invalid message ids")
        return set(ids)
    except (ValueError, TypeError):
        warning_key = (identity_hash, warning_value)
        if warning_key not in _CHUNK_PARTIAL_WARNED:
            logging.getLogger("hermes_lcm").warning(
                "Preserving partial-message record with unknown backlog; repair with "
                "`/lcm embed backfill --corpus chunks --apply` (cloud providers also require --confirm-raw-text)"
            )
            _CHUNK_PARTIAL_WARNED.add(warning_key)
        return None


def _repair_chunk_partial_messages(conn, identity_hash, lease):
    """Only a full operator scan can safely rediscover malformed intent coverage."""
    try:
        conn.execute("BEGIN IMMEDIATE")
        if _chunk_partial_ids(conn, identity_hash) is None:
            key = f"chunk_partial_messages:{identity_hash}"
            value = conn.execute("SELECT value FROM metadata WHERE key=?", (key,)).fetchone()[0]
            digest = hashlib.sha256(value.encode()).hexdigest()[:16]
            fence = ("EXISTS (SELECT 1 FROM metadata WHERE key=? AND json_extract(value, '$.owner')=? "
                     "AND CAST(json_extract(value, '$.generation') AS INTEGER)=?)")
            owner = (_EMBEDDING_BACKFILL_CLAIM_KEY, lease.lease_id, lease.generation)
            conn.execute(
                "INSERT OR IGNORE INTO metadata(key, value) SELECT ?, value FROM metadata WHERE key=? AND " + fence,
                (f"chunk_partial_messages_malformed:{identity_hash}:{digest}", key, *owner),
            )
            conn.execute("UPDATE metadata SET value=? WHERE key=? AND " + fence,
                         (json.dumps(dict(ids=[], cursor=0, turn=0, repair_pending=digest)), key, *owner))
        conn.commit()
    except Exception:
        conn.rollback()
        raise


def _prune_chunk_partial_messages(conn, identity_hash, lease, chunk_cache, policy=""):
    """Drop discoverable unpublished intents and proven completions without re-chunking."""
    ids = _chunk_partial_ids(conn, identity_hash)
    if ids is None:
        return  # Unknown coverage must survive byte-for-byte.
    published = {}
    for sid, cid in conn.execute(
        "SELECT store_id, chunk_id FROM lcm_chunk_meta JOIN messages USING (store_id) WHERE identity_hash=? "
        "AND store_id IN (SELECT value FROM json_each(?))", (identity_hash, json.dumps(sorted(ids))),
    ):
        published.setdefault(sid, set()).add(cid)
    for cid, sid in _not_indexable_chunks(conn, identity_hash).items():
        if sid in ids:  # Settled as well; the message's other chunks may still be open.
            published.setdefault(sid, set()).add(cid)
    complete = {sid for sid, chunks in chunk_cache.items()
                if all(c.chunk_id in published.get(sid, ()) for c in chunks if c.char_end > c.char_start)}
    retained = {r[0] for r in conn.execute(
        "SELECT store_id FROM messages WHERE store_id IN (SELECT value FROM json_each(?))",
        (json.dumps(sorted(ids)),),
    )} if normalize_content_policy(policy) == "full" else ids & published.keys()
    value = json.dumps(sorted(retained - complete))
    conn.execute(
        "UPDATE metadata SET value=CASE WHEN json_type(value)='object' "
        "THEN json_set(value, '$.ids', json(?)) ELSE ? END WHERE key=? "
        "AND CASE WHEN json_type(value)='object' THEN json_extract(value, '$.ids') ELSE value END !=? "
        "AND EXISTS (SELECT 1 FROM metadata WHERE key=? AND json_extract(value, '$.owner')=? "
        "AND CAST(json_extract(value, '$.generation') AS INTEGER)=?)",
        (value, value, f"chunk_partial_messages:{identity_hash}", value,
         _EMBEDDING_BACKFILL_CLAIM_KEY, lease.lease_id, lease.generation),
    )


def _record_chunk_partial_messages(conn, identity_hash, lease, store_ids, *, progress=None):
    """Persist before dispatch, so publication/exit/lease loss cannot strand a message."""
    if not store_ids and progress is None:
        return
    ids = _chunk_partial_ids(conn, identity_hash)
    if ids is None:
        raise ValueError("malformed partial-message record requires repair before dispatch")
    saved = conn.execute("SELECT value FROM metadata WHERE key=?",
                         (f"chunk_partial_messages:{identity_hash}",)).fetchone()
    state = json.loads(saved[0]) if saved else []
    value = sorted(ids | store_ids)
    if isinstance(state, dict) or progress is not None:
        value = dict(state if isinstance(state, dict) else {}, ids=value, **(progress or {}))
    cur = conn.execute(
        "INSERT INTO metadata(key, value) SELECT ?, ? WHERE EXISTS "
        "(SELECT 1 FROM metadata WHERE key=? AND json_extract(value, '$.owner')=? "
        "AND CAST(json_extract(value, '$.generation') AS INTEGER)=?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value WHERE metadata.value!=excluded.value",
        (f"chunk_partial_messages:{identity_hash}", json.dumps(value),
         _EMBEDDING_BACKFILL_CLAIM_KEY, lease.lease_id, lease.generation),
    )
    if not cur.rowcount and not conn.execute(
        "SELECT 1 FROM metadata WHERE key=? AND json_extract(value, '$.owner')=? "
        "AND CAST(json_extract(value, '$.generation') AS INTEGER)=?",
        (_EMBEDDING_BACKFILL_CLAIM_KEY, lease.lease_id, lease.generation),
    ).fetchone():
        raise _BackfillLeaseLost("embedding backfill lease lost before recording message intents")


def _chunk_partial_window(conn, identity_hash, lease, limit, chunk_cache, policy, *, advance=True):
    """Rotate bounded source reads; keep progress in the existing intent record."""
    ids = _chunk_partial_ids(conn, identity_hash)
    if not ids:
        return set(), 0
    state = json.loads(conn.execute("SELECT value FROM metadata WHERE key=?",
                                   (f"chunk_partial_messages:{identity_hash}",)).fetchone()[0])
    cursor, turn = (state["cursor"], state["turn"]) if isinstance(state, dict) else (0, 0)
    ordered = sorted(ids)
    ordered = [i for i in ordered if i > cursor] + [i for i in ordered if i <= cursor]
    window = ordered[:4 * max(1, limit // 2) - 2]  # Reserve the two frontier boundary reads.
    if advance:  # An uncertain retry between ordinary passes must not consume their parity.
        _record_chunk_partial_messages(conn, identity_hash, lease, set(),
                                       progress={"cursor": window[-1], "turn": turn + 1})
    for row in conn.execute("SELECT store_id, role, content FROM messages WHERE store_id IN "
                            "(SELECT value FROM json_each(?))", (json.dumps(window),)):
        chunk_cache[row[0]] = chunk_message(*row, policy=policy)
    return set(window), turn


def _chunk_pending_rows(
    conn: sqlite3.Connection,
    identity_hash: str | None,
    policy: str,
    limit: int,
    *,
    incremental: bool = False,
    whole_messages: bool = False,
    record_progress: bool = False,
    include_boundaries: bool = True, include_partials: bool = True, chunk_cache=None,
    partial_window=None, partial_turn=0, gap_scan_state=None, deferred=frozenset(),
) -> tuple[int, list[tuple[str, str, int]], dict[str, tuple[int, int, int, int]]]:
    """Discover policy-chunked messages whose chunks are not yet embedded.

    Streams messages most-recent-first (so ``--limit`` selects recent chunks,
    mirroring the summary path's ``latest_at DESC``), chunks each under the
    active policy, and excludes chunk ids already embedded under the identity or
    held in-flight. Returns the total pending count, up to ``limit`` documents
    as ``(chunk_id, text, tokens)``, and a metadata map for the selected chunks.
    ``whole_messages`` lets manual selection finish the last selected message.

    ``incremental`` (the #1014 automatic pass) reads the frontier of
    ``_chunk_frontier_rows``: new messages first, then revision gaps and history
    newest first. ``record_progress`` is only used under the writer's lease.
    It stops at a message boundary once ``limit`` chunks are found, so its cost
    tracks new messages rather than the store; the returned total then counts
    only what it saw.
    """
    chunk_cache = {} if chunk_cache is None else chunk_cache
    partial_ids = (_chunk_partial_ids(conn, identity_hash) or set()) if incremental else set()
    partial_limit, partial_selected = (0 if limit == 1 and partial_turn % 2 else max(1, limit // 2)), 0
    if incremental:
        seen_rows = set()
        already = set()
        inflight = _chunk_inflight_ids(conn, identity_hash)
        boundary_ids = set(_chunk_cursor(conn, identity_hash) or ()) if include_boundaries else set()
        revisit_ids = boundary_ids | partial_ids
        rows = _chunk_frontier_rows(
            conn, identity_hash, policy=policy, record_progress=record_progress,
            include_boundaries=include_boundaries, partial_limit=partial_limit if include_partials else 0,
            partial_window=partial_window, gap_page_size=32, gap_scan_state=gap_scan_state,
        )
    else:
        already = _chunk_embedded_ids(conn, identity_hash)
        inflight = _chunk_inflight_ids(conn, identity_hash)
        rows = conn.execute(
            "SELECT store_id, role, content FROM messages ORDER BY store_id DESC"
        )
    total = 0
    documents: list[tuple[str, str, int]] = []
    meta: dict[str, tuple[int, int, int, int]] = {}
    for row in rows:
        if gap_scan_state and gap_scan_state.get("stop", lambda: False)():
            break
        if incremental and len(documents) >= limit:
            break
        if incremental:
            # A cursor boundary can also be a revision-gap row.
            if row[0] in seen_rows:
                continue
            seen_rows.add(row[0])
            if row[0] in partial_ids and (not include_partials or partial_selected >= partial_limit
                                         or (partial_window is not None and row[0] not in partial_window)):
                continue
            already = set()
            if row[0] in revisit_ids:
                # Exit may have published only the first batch of this message.
                # Revisit its remaining chunks without re-embedding committed ones.
                already = {str(item[0]) for item in conn.execute(
                    "SELECT chunk_id FROM lcm_chunk_meta WHERE store_id=? AND identity_hash=?",
                    (row[0], identity_hash),
                )}
        chunks = chunk_cache.get(row[0])
        if chunks is None:
            chunks = chunk_message(*row, policy=policy)
        selected_before = len(documents)
        for chunk in chunks:
            chunk_id = chunk.chunk_id
            if chunk_id in already or chunk_id in inflight:
                continue
            # Write-seam guard: a degenerate/zero span is non-embeddable and would
            # persist an empty snippet + bogus lcm_expand offset (F3).
            if chunk.char_end <= chunk.char_start:
                continue
            if chunk_id in deferred:
                total += 1
                continue
            if incremental and row[0] in partial_ids:
                if partial_selected >= partial_limit:
                    break
                partial_selected += 1
            total += 1
            if len(documents) < limit or incremental or (whole_messages and selected_before < limit):
                documents.append((chunk_id, chunk.text, chunk.token_estimate))
                meta[chunk_id] = (
                    chunk.store_id,
                    chunk.chunk_index,
                    chunk.char_start,
                    chunk.char_end,
                )
        # Manual scans stream the rest; retain only rows needed by the record.
        if row[0] in partial_ids or len(documents) > selected_before:
            chunk_cache[row[0]] = chunks
    return total, documents, meta


def _chunk_cursor(
    conn: sqlite3.Connection, identity_hash: str | None
) -> tuple[int, int] | None:
    """Oldest and newest message ids with a chunk embedded or in flight under the identity."""
    low = high = None
    for sql in (
        # Separate MIN and MAX so each can walk the store_id index instead of scanning the whole table.
        "SELECT (SELECT MIN(store_id) FROM lcm_chunk_meta WHERE identity_hash = ?1), "
        "(SELECT MAX(store_id) FROM lcm_chunk_meta WHERE identity_hash = ?1)",
        "SELECT MIN(id), MAX(id) FROM (SELECT CAST(substr(embedded_id, 1, "
        "instr(embedded_id, ':') - 1) AS INTEGER) AS id FROM "
        "lcm_embedding_backfill_inflight WHERE identity_hash = ?1 "
        "AND instr(embedded_id, ':') > 1) WHERE id > 0",
    ):
        try:
            first, last = conn.execute(sql, (identity_hash,)).fetchone()
        except sqlite3.OperationalError:
            continue  # table not created yet
        if first is not None:
            low = int(first) if low is None else min(low, int(first))
            high = int(last) if high is None else max(high, int(last))
    return None if low is None else (low, high)


_CHUNK_HISTORY_SCAN_MESSAGES = 2_000  # history rows one discovery reads; rows that never chunk are re-read


def _chunk_policy_revision(conn: sqlite3.Connection, identity_hash: str | None) -> int:
    """An unstamped populated identity used revision 1; an empty one needs no fill."""
    if not identity_hash:
        return CHUNK_POLICY_REVISION
    row = conn.execute(
        "SELECT value FROM metadata WHERE key = ?",
        (f"chunk_policy_revision:{identity_hash}",),
    ).fetchone()
    if row is not None:
        return int(row[0])
    try:
        populated = conn.execute(
            "SELECT 1 FROM lcm_chunk_meta WHERE identity_hash = ? LIMIT 1", (identity_hash,)
        ).fetchone()
    except sqlite3.OperationalError:
        populated = None  # chunk tables not created yet
    return 1 if populated else CHUNK_POLICY_REVISION


def _chunk_coverage(conn, identity_hash, low):
    """Legacy integers prove today's cursor range under the original default policy."""
    row = conn.execute("SELECT value FROM metadata WHERE key = ?",
                       (f"chunk_policy_revision_through:{identity_hash}",)).fetchone()
    try:
        value = json.loads(row[0]) if row else None
        if type(value) is int:
            return (_chunk_cursor(conn, identity_hash) or (low, value))[0], value, "conversational", "legacy"
        if (isinstance(value, dict) and type(value.get("from")) is int
                and type(value.get("through")) is int and isinstance(value.get("policy"), str)):
            return value["from"], value["through"], value["policy"]
    except (TypeError, ValueError):
        pass
    return None


def _proven_chunk_range(conn, identity_hash) -> tuple[int, int] | None:
    """Oldest and newest message of the finished part, as the last pass noted them.

    ``None`` too once their proof is gone: a deleted vector deletes the proof, not the note.
    """
    row = conn.execute(
        "SELECT json_extract(value, '$.indexed_from'), json_extract(value, '$.indexed_through') FROM metadata "
        "WHERE key = ? AND EXISTS (SELECT 1 FROM metadata WHERE key = ?)",
        (f"embedding_catchup:chunk:{identity_hash}", f"chunk_policy_revision_through:{identity_hash}"),
    ).fetchone()
    return (int(row[0]), int(row[1])) if row and row[0] is not None and row[1] is not None else None


def _chunk_coverage_value(conn, identity_hash, low, through, policy):
    previous = _chunk_coverage(conn, identity_hash, low)
    if previous and previous[2] == policy:
        first, last, _ = previous[:3]
        if low <= last + 1 and first <= through + 1:
            low, through = min(low, first), max(through, last)
        elif low < first:
            # A pending low band cannot replace the already-certified upper range.
            low, through = first, last
    return json.dumps({"from": low, "through": through, "policy": policy}, separators=(",", ":"))


def _record_chunk_policy_revision(conn: sqlite3.Connection, identity_hash: str, bounds, policy) -> None:
    if policy == "full":
        conn.execute("INSERT INTO metadata(key,value) VALUES(?,?) "
                     "ON CONFLICT(key) DO UPDATE SET value=excluded.value WHERE value!=excluded.value",
                     (f"chunk_policy_revision:{identity_hash}", str(CHUNK_POLICY_REVISION)))
        return  # A complete manual full pass proves revision, not policy coverage.
    # Keep the revision an integer for older readers; coverage has its own key.
    conn.executemany(
        "INSERT INTO metadata(key, value) VALUES(?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value WHERE value != excluded.value",
        [(f"chunk_policy_revision:{identity_hash}", str(CHUNK_POLICY_REVISION)),
         (f"chunk_policy_revision_through:{identity_hash}",
          _chunk_coverage_value(conn, identity_hash, *bounds, policy))],
    )


def _chunk_gapfill_bounds(conn, identity_hash, bounds, revision, policy="conversational", *, coverage=...):
    """Validate a newly exposed low band before extending matching upper coverage."""
    if bounds is None:
        return None
    low, high = bounds
    if coverage is ...:
        coverage = _chunk_coverage(conn, identity_hash, low)
    if revision >= CHUNK_POLICY_REVISION and coverage and coverage[2] == policy:
        first, through, _ = coverage[:3]
        if low < first:
            return low, min(high, first - 1)
        low = max(low, through + 1)
    return (low, high) if low <= high else None


def _chunk_gapfill_ranges(conn, identity_hash, bounds, revision, policy, *, coverage=...):
    """Upper work stays visible while a disjoint low band is awaiting validation."""
    if bounds is None or policy == "full":
        return ()
    if coverage is ...:
        coverage = _chunk_coverage(conn, identity_hash, bounds[0])
    band = _chunk_gapfill_bounds(conn, identity_hash, bounds, revision, policy, coverage=coverage)
    if band is None:
        return ()
    if (revision >= CHUNK_POLICY_REVISION and coverage and coverage[2] == policy
            and bounds[0] < coverage[0] and coverage[1] < bounds[1]):
        return ((max(bounds[0], coverage[1] + 1), bounds[1]), band)
    return (band,)


def _chunk_gapfill_rows(conn, identity_hash, bounds, policy, limit, *, record_progress=False,
                        gap_page_size=None, gap_scan_state=None):
    """Scan new territory once; revisit unpublished candidates by id until covered.

    ``gap_scan_state["not_indexable"]`` are the messages with a chunk that cannot be encoded: they are no gap, and
    their other chunks stay in the partial-message record. The caller reads them, so that the walk costs no more."""
    low, high = bounds
    coverage = (gap_scan_state or {}).get("coverage")
    low_band = coverage and coverage[2] == policy and low < coverage[0]
    scan_key = f"chunk_gapfill_scan:{identity_hash}"
    saved = conn.execute("SELECT value FROM metadata WHERE key = ?", (scan_key,)).fetchone()
    gap_scan_state = gap_scan_state if gap_scan_state is not None else {}
    if low_band:
        try:
            parent = json.loads(saved[0]) if saved else {}
        except ValueError:
            parent = {}
        parent = parent if isinstance(parent, dict) else {}
        if record_progress and not parent.get("epoch"):
            initial = {"scan_value": saved[0] if saved else None}
            _record_chunk_gapfill_progress(conn, identity_hash, initial, parent)
            saved = conn.execute("SELECT value FROM metadata WHERE key=?", (scan_key,)).fetchone()
            parent = json.loads(saved[0]) if saved else {}
        gap_scan_state.update(parent_value=saved[0] if saved else None,
                              parent_epoch=parent.get("epoch"), turn=parent.get("turn", 0))
        if record_progress and gap_scan_state["parent_value"] is None:
            gap_scan_state["unproven"] = True
            return  # A writable low walk needs a captured parent fence.
        scan_key += ":low"
        saved = conn.execute("SELECT value FROM metadata WHERE key=?", (scan_key,)).fetchone()
    gap_scan_state["scan_key"] = scan_key
    while record_progress and saved is None:
        # Give first selection an observable token too: deletion must not turn
        # absence into absence and let a stale first walk pass its CAS.
        initial = dict(gap_scan_state, scan_value=None)
        _record_chunk_gapfill_progress(conn, identity_hash, initial, {"epoch": uuid.uuid4().hex})
        if low_band and initial["scan_value"] is None:
            gap_scan_state["unproven"] = True
            return  # The parent changed; a later call must capture a fresh fence.
        saved = ((initial["scan_value"],) if initial["scan_value"] is not None else
                 conn.execute("SELECT value FROM metadata WHERE key = ?", (scan_key,)).fetchone())
    gap_scan_state["scan_value"] = saved[0] if saved else None
    try:
        scan = json.loads(saved[0]) if saved else {}
        if low_band and (not gap_scan_state["parent_epoch"] or scan.get("epoch") != gap_scan_state["parent_epoch"]):
            scan = {}
        valid = (
            isinstance(scan, dict)
            and type(scan.get("revision")) is int and type(scan.get("high")) is int
            and isinstance(scan.get("policy"), str)
            and ("pending" not in scan or (isinstance(scan["pending"], list)
                 and all(type(i) is int for i in scan["pending"])))
            and ("ceiling" not in scan or type(scan["ceiling"]) is int)
            and ("walk" not in scan or (isinstance(scan["walk"], dict)
                 and type(scan["walk"].get("below")) is int
                 and isinstance(scan["walk"].get("pending"), list)
                 and all(type(i) is int for i in scan["walk"]["pending"])))
        )
        if not valid:
            scan = {}
    except Exception:
        scan = {}  # Unusable progress metadata requires the full gap revalidation.
    if (scan.get("revision") != CHUNK_POLICY_REVISION or scan.get("policy") != policy
            or (coverage and len(coverage) > 3 and scan.get("high", coverage[1]) > coverage[1])):
        scan = {}  # An integer rewrite cannot authenticate a wider saved band scan.
    pending_ids = []
    ceiling = high + 1
    if "pending" in scan and scan["high"] <= high and not low_band:
        pending_ids = sorted({i for i in scan["pending"] if i >= low}, reverse=True)
        low = max(low, scan["high"] + 1)
    elif scan.get("high") == high:
        # Only our own scan can certify a zero-chunk prefix.
        ceiling = scan.get("ceiling", ceiling)
    roles = "'assistant', 'user', 'tool'" if policy == "heads" else "'assistant', 'user'"
    page_size = max(1, min(gap_page_size or limit, limit))
    not_indexable = (gap_scan_state or {}).get("not_indexable")
    settled = f"AND store_id NOT IN ({','.join(map(str, sorted(not_indexable)))}) " if not_indexable else ""
    if gap_scan_state is not None:
        gap_scan_state["unproven"] = True
    candidates = []
    metadata_only = gap_scan_state.get("metadata_only", False)

    def record(progress, values=()):
        if not record_progress:
            return
        _record_chunk_gapfill_progress(conn, identity_hash, gap_scan_state, progress, values)

    def record_ceiling(*, pending_complete=False):
        # Keep unread pending ids. A fully replayed, empty list needs no skip
        # certificate; dropping it reopens the whole range below the ceiling.
        if ceiling < high + 1 and ("pending" not in scan or not pending_ids or pending_complete):
            record({"revision": CHUNK_POLICY_REVISION, "policy": policy, "high": high, "ceiling": ceiling})

    reached = 0
    walk = scan.get("walk", {}) if scan.get("high", high) <= high and "pending" not in scan else {}
    page_ceiling = walk.get("below", ceiling)
    replay = sorted({i for i in walk.get("pending", []) if i >= low}, reverse=True)
    unpublished = []
    range_complete = low > high
    if walk and scan["high"] < high:
        # Check arrivals before resuming the old walk. Until this segment is
        # exhausted, leave the old proof intact; publication makes retries advance.
        top_ceiling = high + 1
        while reached < limit:
            rows = conn.execute(
                "SELECT store_id, role, content FROM messages AS m "
                f"WHERE store_id > ? AND store_id < ? AND lower(trim(role)) IN ({roles}) "
                "AND trim(COALESCE(content, '')) != '' AND NOT EXISTS "
                "(SELECT 1 FROM lcm_chunk_meta c WHERE c.store_id=m.store_id AND c.identity_hash=?) "
                f"{settled}"
                "ORDER BY store_id DESC LIMIT ?",
                (max(low - 1, scan["high"]), top_ceiling, identity_hash, min(page_size, limit - reached)),
            ).fetchall()
            for row in rows:
                if gap_scan_state.get("stop", lambda: False)():
                    return
                reached += 1
                top_ceiling = row[0]
                if metadata_only or any(c.char_end > c.char_start for c in chunk_message(*row, policy=policy)):
                    unpublished.append(row[0])
                    candidates.append(row[0])
                    yield row
            if reached == limit:
                # The old walk lies below this boundary, so rescan it naturally;
                # only unpublished top candidates need explicit replay.
                gap_scan_state["walk_progress"] = {
                    "revision": CHUNK_POLICY_REVISION, "policy": policy, "high": high,
                    "ceiling": ceiling,
                    "walk": {"below": top_ceiling, "pending": unpublished},
                }
                return
            if len(rows) < page_size:
                break
    # Fetch each page completely: no SQLite cursor survives a yield to a writer.
    while (replay or not range_complete) and reached < limit:
        take = min(page_size, limit - reached)
        if replay:
            batch, replay = replay[:take], replay[take:]
            rows = conn.execute(
                "SELECT store_id, role, content FROM messages AS m "
                f"WHERE store_id IN ({','.join('?' for _ in batch)}) "
                "AND NOT EXISTS (SELECT 1 FROM lcm_chunk_meta AS c "
                f"WHERE c.store_id=m.store_id AND c.identity_hash=?) {settled}ORDER BY store_id DESC",
                (*batch, identity_hash),
            ).fetchall()
        else:
            rows = conn.execute(
                f"SELECT store_id, role, content FROM messages AS m "
                f"WHERE store_id >= ? AND store_id <= ? AND store_id < ? "
                f"AND lower(trim(role)) IN ({roles}) AND trim(COALESCE(content, '')) != '' "
                "AND NOT EXISTS (SELECT 1 FROM lcm_chunk_meta AS c "
                "WHERE c.store_id = m.store_id AND c.identity_hash = ?) "
                f"{settled}ORDER BY store_id DESC LIMIT ?",
                (low, min(high, page_ceiling - 1), page_ceiling, identity_hash, take),
            ).fetchall()
            range_complete = len(rows) < take
            if rows:
                page_ceiling = rows[-1][0]
        unpublished.extend(row[0] for row in rows)
        if "pending" not in scan:
            gap_scan_state["walk_progress"] = {
                "revision": CHUNK_POLICY_REVISION, "policy": policy, "high": high,
                "ceiling": ceiling, "walk": {"below": page_ceiling, "pending": [*unpublished, *replay]},
            }
        for row in rows:
            if gap_scan_state.get("stop", lambda: False)():
                return
            reached += 1
            if metadata_only or any(c.char_end > c.char_start for c in chunk_message(*row, policy=policy)):
                if not candidates:
                    record_ceiling()  # Deterministic, before the first candidate escapes.
                candidates.append(row[0])
                yield row
            else:
                unpublished.remove(row[0])  # Message edits invalidate the proof if this becomes chunkable.
                if not candidates:
                    ceiling = min(ceiling, row[0])
    # A saved pending range is older than the new range; replay it newest first.
    for start in range(0, len(pending_ids), min(500, page_size)):
        batch = pending_ids[start:start + min(500, page_size)]
        rows = conn.execute(
            "SELECT store_id, role, content FROM messages AS p "
            f"WHERE store_id IN ({','.join('?' for _ in batch)}) "
            "AND NOT EXISTS (SELECT 1 FROM lcm_chunk_meta AS c "
            f"WHERE c.store_id = p.store_id AND c.identity_hash = ?) {settled}ORDER BY store_id DESC",
            (*batch, identity_hash),
        ).fetchall()
        for row in rows:
            if gap_scan_state.get("stop", lambda: False)():
                return
            if metadata_only or any(c.char_end > c.char_start for c in chunk_message(*row, policy=policy)):
                if not candidates:
                    record_ceiling()
                candidates.append(row[0])
                yield row
            elif not candidates and range_complete:
                ceiling = min(ceiling, row[0])
    if range_complete:
        if gap_scan_state is not None:
            gap_scan_state["unproven"] = False
        if len(candidates) < limit:
            if gap_scan_state is not None:
                gap_scan_state.pop("walk_progress", None)
            # Only natural exhaustion certifies every range row and pending id.
            progress = {"revision": CHUNK_POLICY_REVISION, "policy": policy, "high": high,
                        "pending": candidates}
            values = [(f"chunk_policy_revision_through:{identity_hash}",
                       _chunk_coverage_value(conn, identity_hash, bounds[0],
                                             min(candidates, default=high + 1) - 1, policy))]
            if not candidates and not metadata_only:
                values.append((f"chunk_policy_revision:{identity_hash}", str(CHUNK_POLICY_REVISION)))
            record(progress, values)
    if not range_complete:
        record_ceiling(pending_complete=True)
        if not candidates and "pending" not in scan:
            # Exhausting the row budget proves no coverage below the page.
            # Retain this empty walk so a new high cannot restart the prefix.
            gap_scan_state["walk_progress"] = {
                "revision": CHUNK_POLICY_REVISION, "policy": policy, "high": high,
                "ceiling": ceiling,
                "walk": {"below": page_ceiling, "pending": [*unpublished, *replay]},
            }


def _record_chunk_gapfill_progress(conn, identity_hash, state, progress, values=()):
    """CAS the exact selection proof; certificates share the same write transaction."""
    parent_key = f"chunk_gapfill_scan:{identity_hash}"
    key = state.get("scan_key", parent_key)
    try:
        previous = json.loads(state["scan_value"]) if state["scan_value"] else {}
    except ValueError:
        previous = {}
    previous = previous if isinstance(previous, dict) else {}
    progress = dict(progress, epoch=state.get("parent_epoch") or previous.get("epoch") or uuid.uuid4().hex,
                    turn=state.get("turn", previous.get("turn", 0) + 1))
    if state.get("deferred_low"):
        progress["deferred_low"] = True
    value = json.dumps(progress)
    conn.execute("SAVEPOINT chunk_gapfill_progress")
    try:
        written = conn.execute(
            "INSERT INTO metadata(key,value) SELECT ?,? "
            "WHERE (SELECT value FROM metadata WHERE key=?) IS ? "
            "AND (? IS NULL OR (SELECT value FROM metadata WHERE key=?) IS ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, value, key, state["scan_value"], state.get("parent_value"), parent_key, state.get("parent_value")),
        ).rowcount
        if written:
            state["scan_value"] = value
            conn.executemany(
                "INSERT INTO metadata(key,value) VALUES(?,?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value WHERE value!=excluded.value", values,
            )
    except BaseException:
        conn.execute("ROLLBACK TO chunk_gapfill_progress")
        raise
    finally:
        conn.execute("RELEASE chunk_gapfill_progress")


def _record_chunk_gapfill_walk(conn, identity_hash, state):
    """Writer-only: persist selection's replay proof before any provider work."""
    if progress := state.get("walk_progress"):
        _record_chunk_gapfill_progress(conn, identity_hash, state, progress)


def _chunk_gapfill_order(conn, identity, ranges, state, record_progress):
    """Share the writable upper/low turn fence across frontier and cloud scans."""
    if record_progress and len(ranges) > 1:
        try:
            key = f"chunk_gapfill_scan:{identity}"
            records = dict(conn.execute("SELECT key,value FROM metadata WHERE key IN (?,?)", (key, key + ":low")))
            upper, lower = (json.loads(records.get(k, "{}")) for k in (key, key + ":low"))
            if upper.get("deferred_low") and upper.get("epoch") and (lower.get("epoch") != upper["epoch"] or lower.get("turn", -1) < upper.get("turn", 0)):
                ranges = ranges[::-1]
        except (ValueError, AttributeError):
            pass
    state["deferred_low"] = record_progress and len(ranges) > 1
    return ranges


def _validate_cloud_chunk_metadata(config, db_path):
    """Writer-only metadata coverage; neither chunk text nor resolve a provider."""
    store = VectorStore(db_path, config=config)
    lease = None
    try:
        conn = store.connection
        profile = _chunk_current_profile(conn)
        if profile is None:
            return
        lease = _acquire_embedding_backfill_lease(
            conn, ttl_s=_embedding_backfill_lease_ttl_s(), heartbeat_s=_embedding_backfill_heartbeat_s())
        if lease is None:
            return
        identity = profile["identity_hash"]
        policy = normalize_content_policy(getattr(config, "embedding_content_policy", ""))
        bounds = _chunk_cursor(conn, identity)
        coverage = _chunk_coverage(conn, identity, bounds[0]) if bounds else None
        state = {"metadata_only": True, "coverage": coverage,
                 "not_indexable": _not_indexable_messages(conn, identity)}
        ranges = _chunk_gapfill_ranges(conn, identity, bounds, _chunk_policy_revision(conn, identity),
                                       policy, coverage=coverage)
        for band in _chunk_gapfill_order(conn, identity, ranges, state, True):
            list(_chunk_gapfill_rows(conn, identity, band, policy, _CHUNK_HISTORY_SCAN_MESSAGES,
                                    record_progress=True, gap_scan_state=state))
            _record_chunk_gapfill_walk(conn, identity, state)
            break
    finally:
        if lease is not None:
            lease.release()
        store.close()


def _chunk_frontier_rows(
    conn: sqlite3.Connection, identity_hash: str | None, history_limit: int | None = None, policy: str = "",
    *, record_progress: bool = False, include_boundaries: bool = False, partial_limit: int = 0,
    partial_window=None, gap_page_size=None, gap_scan_state=None,
):
    """Messages the automatic chunk pass has not reached. New messages come first, oldest first; then missing
    eligible rows inside unproven cursor bounds, newest first and bounded; then up to
    ``_CHUNK_HISTORY_SCAN_MESSAGES`` of the history below the oldest embedded message, newest first. A store with no
    chunk under the identity reads that many of its newest messages, so turning embeddings on for an existing store
    covers recent messages before old history; `/lcm embed backfill` reaches the rest in one go. Under the
    conversational policy only non-empty user and assistant rows can chunk, so the bound counts only those: a long
    run of tool rows cannot hold the walk in place."""
    def query(sql, params):
        # An abandoned frontier can outlive its connection. Closing this iterator
        # must not delegate to SQLite's cursor.close() on a closed database.
        return (row for row in conn.execute(sql, params))

    history_limit = _CHUNK_HISTORY_SCAN_MESSAGES if history_limit is None else history_limit
    policy = normalize_content_policy(policy)
    if partial_limit:
        # Uncertain-only rows must not consume slots before selection's quota.
        yield from query(
            "SELECT store_id, role, content FROM messages WHERE store_id IN "
            "(SELECT value FROM json_each(?)) ORDER BY store_id DESC",
            (json.dumps(sorted(partial_window) if partial_window is not None else
                        sorted(_chunk_partial_ids(conn, identity_hash) or ())[:4 * partial_limit]),),
        )
    revision = _chunk_policy_revision(conn, identity_hash)
    eligible = ""
    if normalize_content_policy(policy) == "conversational":
        roles = ", ".join(f"'{role}'" for role in sorted(_CONVERSATIONAL_ROLES))
        eligible = f" AND lower(trim(role)) IN ({roles}) AND COALESCE(content, '') != ''"
    bounds = _chunk_cursor(conn, identity_hash)
    if bounds is None:
        if record_progress and identity_hash and revision >= CHUNK_POLICY_REVISION and policy != "full":
            _record_chunk_policy_revision(conn, identity_hash, (0, 0), policy)
        yield from query(
            f"SELECT store_id, role, content FROM messages WHERE 1{eligible} ORDER BY store_id DESC LIMIT ?",
            (history_limit,),
        )
        return
    low, high = bounds
    # A stop at a provider boundary can leave either frontier message partial.
    # The caller filters its already-published/in-flight chunks by exact id.
    if include_boundaries:
        yield from query(
            f"SELECT store_id, role, content FROM messages WHERE store_id = ?{eligible}", (high,)
        )
    yield from query(
        f"SELECT store_id, role, content FROM messages WHERE store_id > ?{eligible} ORDER BY store_id", (high,)
    )
    coverage = _chunk_coverage(conn, identity_hash, low) if policy != "full" else None
    gap_ranges = _chunk_gapfill_ranges(
        conn, identity_hash, bounds, revision, policy, coverage=coverage,
    )
    if gap_ranges and coverage and len(coverage) > 3 and record_progress and revision >= CHUNK_POLICY_REVISION:
        # Preserve the trusted integer's range, but discard stale band progress
        # once before using its new-format certificate on the next call.
        _record_chunk_policy_revision(conn, identity_hash, coverage[:2], coverage[2])
    if not gap_ranges and record_progress and revision >= CHUNK_POLICY_REVISION and policy != "full":
        # Restamp trusted legacy integers without a scan or a status-side write.
        _record_chunk_policy_revision(conn, identity_hash, bounds, policy)
    gap_scan_state = gap_scan_state if gap_scan_state is not None else {}
    unproven = False
    gap_ranges = _chunk_gapfill_order(conn, identity_hash, gap_ranges, gap_scan_state, record_progress)
    for band in gap_ranges:
        gap_scan_state.update(coverage=coverage, not_indexable=_not_indexable_messages(conn, identity_hash))
        for row in _chunk_gapfill_rows(
            conn, identity_hash, band, policy, min(history_limit, _CHUNK_HISTORY_SCAN_MESSAGES),
            record_progress=record_progress, gap_page_size=gap_page_size, gap_scan_state=gap_scan_state,
        ):
            yield row
        unproven |= gap_scan_state.get("unproven", False)
        if record_progress and len(gap_ranges) > 1:
            # Defer writable low work until the next call: publication can grow
            # high again, leaving both bands for the read-only remaining query.
            break
    if unproven:
        gap_scan_state["unproven"] = True
    if include_boundaries and low != high:
        yield from query(
            f"SELECT store_id, role, content FROM messages WHERE store_id = ?{eligible}", (low,)
        )
    yield from query(
        f"SELECT store_id, role, content FROM messages WHERE store_id < ?{eligible} ORDER BY store_id DESC LIMIT ?",
        (low, history_limit),
    )


_STATUS_CHUNK_SCAN_MESSAGES = 2_000  # /lcm status chunks at most this many messages; a larger backlog ends in "+"


def _chunk_backlog_estimate(conn: sqlite3.Connection, identity_hash: str | None, policy: str) -> str:
    """The automatic pass's pending chunks, read along its frontier and bounded for the status page."""
    ids = _chunk_partial_ids(conn, identity_hash, backlog=True)
    total = len(ids) if ids is not None else 1
    gap_ranges = _chunk_gapfill_ranges(
        conn, identity_hash, _chunk_cursor(conn, identity_hash), _chunk_policy_revision(conn, identity_hash),
        normalize_content_policy(policy),
    )
    suffix = ""
    inflight = _chunk_inflight_ids(conn, identity_hash) if gap_ranges else set()
    rows = _chunk_frontier_rows(
        conn, identity_hash, history_limit=_STATUS_CHUNK_SCAN_MESSAGES + 1, policy=policy
    )
    seen = set()
    partial_ids = ids or set()
    for scanned, row in enumerate(rows):
        if scanned >= _STATUS_CHUNK_SCAN_MESSAGES:
            return f"{total}+{suffix}"
        if row[0] in seen:
            continue
        seen.add(row[0])
        already = {str(item[0]) for item in conn.execute(
            "SELECT chunk_id FROM lcm_chunk_meta WHERE store_id=? AND identity_hash=?",
            (row[0], identity_hash),
        )} if row[0] in partial_ids else set()
        pending = sum(
            1 for chunk in chunk_message(row[0], row[1], row[2], policy=policy)
            if chunk.char_end > chunk.char_start and chunk.chunk_id not in inflight
            and chunk.chunk_id not in already
        )
        total += pending
        if pending and any(first <= row[0] <= last for first, last in gap_ranges):
            suffix = " (gap-fill)"
    return f"{total}{'+' if partial_ids or ids is None else ''}{suffix}"


def _rebuild_chunk_document(
    conn: sqlite3.Connection, chunk_id: str, policy: str, chunk_cache=None
) -> tuple[str, int, int, int] | None:
    """Reconstruct one chunk's text/tokens/span by re-chunking its source message.

    Returns ``(text, token_estimate, char_start, char_end)`` for the chunk whose
    index matches ``chunk_id`` (``store_id:chunk_index``), or None if the message
    is gone or no longer produces that chunk under ``policy`` (content changed).
    The real char span is carried so ``--retry-uncertain`` recovery persists a
    correct verbatim span instead of a ``(0, 0)`` placeholder (F3).
    """
    try:
        store_id_str, index_str = chunk_id.split(":", 1)
        store_id = int(store_id_str)
        chunk_index = int(index_str)
    except (ValueError, AttributeError):
        return None
    row = conn.execute(
        "SELECT role, content FROM messages WHERE store_id = ?", (store_id,)
    ).fetchone()
    if row is None:
        return None
    chunk_cache = {} if chunk_cache is None else chunk_cache
    if store_id not in chunk_cache:
        chunk_cache[store_id] = chunk_message(store_id, *row, policy=policy)
    for chunk in chunk_cache[store_id]:
        if chunk.chunk_index == chunk_index:
            return chunk.text, chunk.token_estimate, chunk.char_start, chunk.char_end
    return None


def _chunk_authorized_uncertain_rows(
    conn: sqlite3.Connection,
    identity_hash: str,
    policy: str,
    limit: int,
    retry_before: float | None = None, chunk_cache=None, set_aside: bool = False,
) -> tuple[int, list[tuple[str, str, int]], dict[str, tuple[int, int, int, int]]]:
    """Keep retry markers unless their source message is gone or empty."""
    rows = conn.execute(
        f"""
        SELECT f.embedded_id
        FROM lcm_embedding_backfill_inflight AS f
        WHERE f.identity_hash = ?
          AND f.state = 'uncertain'{" AND COALESCE(f.updated_at, 0) <= ?" if retry_before is not None else ""}
          AND {"1" if set_aside else _open_inflight(conn)}
          AND NOT EXISTS (
              SELECT 1 FROM lcm_chunk_meta AS m
              WHERE m.chunk_id = f.embedded_id
                AND m.identity_hash = f.identity_hash
          )
        ORDER BY f.updated_at, f.embedded_id
        LIMIT ?
        """,
        (identity_hash, *((retry_before,) if retry_before is not None else ()), max(0, int(limit))),
    ).fetchall()
    documents: list[tuple[str, str, int]] = []
    meta: dict[str, tuple[int, int, int, int]] = {}
    for row in rows:
        chunk_id = str(row[0])
        rebuilt = _rebuild_chunk_document(conn, chunk_id, policy, chunk_cache)
        if rebuilt is None or rebuilt[3] <= rebuilt[2]:
            conn.execute(
                "DELETE FROM lcm_embedding_backfill_inflight WHERE identity_hash=? AND embedded_id=? AND state='uncertain' "
                "AND NOT EXISTS (SELECT 1 FROM messages WHERE store_id=CAST(? AS INTEGER) AND COALESCE(content, '') != '')",
                (identity_hash, chunk_id, chunk_id.split(":", 1)[0]),
            )
            conn.commit()
            continue
        text, tokens, char_start, char_end = rebuilt
        # Write-seam guard: never persist a degenerate/zero span — it yields an
        # empty verbatim snippet and a bogus lcm_expand offset (F3).
        if char_end <= char_start:
            continue
        store_id_str, index_str = chunk_id.split(":", 1)
        documents.append((chunk_id, text, tokens))
        meta[chunk_id] = (int(store_id_str), int(index_str), char_start, char_end)
    # Rows are SELECTed by (updated_at, embedded_id) to pick WHICH uncertain
    # chunks fall inside the retry budget, but that interleaves store_ids.
    # ``group_by_store_id`` only merges ADJACENT equal store_ids, so an
    # interleaved order collapses every retry chunk into a singleton group,
    # defeating C2 cross-chunk contextualization on the retry path. Stably
    # re-sort the selected documents by (store_id, chunk_index) so a message's
    # chunks are contiguous and group into one contextualization document —
    # matching the discovery path's natural store_id-ordered emission (FIX 3).
    documents.sort(key=lambda item: meta[item[0]][:2])
    return len(documents), documents, meta


_CHUNK_INFLIGHT_SCAN_ROWS = 256


def _chunk_backfill_remaining(
    db_path, identity_hash: str | None, policy: str, pending: int, embedded: int,
    incremental: bool = False, *, include_boundaries: bool = False, inflight_policy: str | None = None, chunk_cache=None,
    deadline=None, scan_state=None,
) -> tuple[int, int, int]:
    try:
        check_conn = _embedding_read_connection(db_path)
        try:
            scan_state = scan_state if scan_state is not None else {}
            scan_state["max_store_id"] = check_conn.execute("SELECT COALESCE(MAX(store_id),0) FROM messages").fetchone()[0]
            gap_scan_state = {}
            remaining, _, _ = _chunk_pending_rows(
                check_conn, identity_hash, policy, 1, incremental=incremental,
                # Selection already revisited the boundaries. Only an exit
                # interrupt can leave part of this pass's message unfinished.
                include_boundaries=include_boundaries, include_partials=False, chunk_cache=chunk_cache,
                gap_scan_state=gap_scan_state,
            )
            # Only a range proven to have no gap under this policy; the "full" policy has no such proof.
            coverage = _chunk_coverage(check_conn, identity_hash, 0)
            scan_state["bounds"] = coverage[:2] if coverage and coverage[2] == normalize_content_policy(policy) else None
            if incremental and gap_scan_state.get("unproven"):
                remaining = max(remaining, 1)
            # Even held/uncertain chunks leave their recorded message incomplete.
            ids = _chunk_partial_ids(check_conn, identity_hash, backlog=True)
            remaining = max(remaining, len(ids) if ids is not None else 1)
            if identity_hash:
                try:
                    chunks_by_source = {}
                    actionable = []
                    saved = check_conn.execute("SELECT value FROM metadata WHERE key=?",
                                               (f"embedding_catchup:chunk:{identity_hash}",)).fetchone()
                    try:
                        cycle = json.loads(saved[0]) if saved else {}
                        cursor = str(cycle.get("inflight_cursor", ""))
                        actionable_seen = bool(cycle.get("inflight_actionable_seen", bool(cursor)))
                        uncertain_seen = int(cycle.get("inflight_uncertain_count", 0)) if cursor else 0
                        cycle_started = float(cycle.get("inflight_cycle_started_at", 0)) if cursor else time.time()
                    except (TypeError, ValueError, AttributeError):
                        cursor = ""
                        actionable_seen = False
                        uncertain_seen, cycle_started = 0, time.time()
                    scanned = 0
                    incomplete = False
                    scan_state["inflight_cursor"] = cursor
                    for row in check_conn.execute(
                        "SELECT embedded_id, state, lease_id, generation FROM lcm_embedding_backfill_inflight "
                        f"WHERE +identity_hash = ? AND {_open_inflight(check_conn)} AND embedded_id > ? ORDER BY embedded_id LIMIT ?",
                        (identity_hash, cursor, _CHUNK_INFLIGHT_SCAN_ROWS),
                    ):
                        if deadline is not None and time.monotonic() >= deadline:
                            incomplete = True
                            break
                        scanned += 1
                        scan_state["inflight_cursor"] = row[0]
                        try:
                            store_id = int(row[0].split(":", 1)[0])
                        except ValueError:
                            continue
                        if store_id not in chunks_by_source:
                            source = check_conn.execute("SELECT role, content FROM messages WHERE store_id=?", (store_id,)).fetchone()
                            chunks_by_source[store_id] = {c.chunk_id for c in chunk_message(store_id, *source, policy=inflight_policy or policy)
                                                         if c.char_end > c.char_start} if source else set()
                        if row[0] in chunks_by_source[store_id]:
                            actionable.append(row)
                    else:
                        if scanned < _CHUNK_INFLIGHT_SCAN_ROWS:
                            if check_conn.execute(
                                f"SELECT 1 FROM lcm_embedding_backfill_inflight WHERE identity_hash=? AND {_open_inflight(check_conn)} "
                                "AND state IN ('claimed','dispatched','uncertain') AND updated_at>=? "
                                "AND embedded_id<=? LIMIT 1",
                                (identity_hash, cycle_started, scan_state["inflight_cursor"]),
                            ).fetchone():
                                remaining = max(remaining, 1)  # A new row behind the cursor needs a fresh cycle.
                            scan_state["inflight_cursor"] = ""
                        else:
                            incomplete = True
                    if incomplete:
                        remaining = True  # Unknown backlog, never a completion certificate.
                        scan_state["inflight_incomplete"] = True
                    elif actionable_seen:
                        remaining = max(remaining, 1)  # Earlier pages still have actionable backlog.
                    scan_state["inflight_actionable_seen"] = incomplete and (actionable_seen or bool(actionable))
                    in_flight, uncertain = _embedding_inflight_counts(check_conn, identity_hash,
                        (tuple(row[1:]) + (1,) for row in actionable))
                    uncertain += uncertain_seen
                    scan_state["inflight_uncertain_count"] = uncertain if incomplete else 0
                    scan_state["inflight_cycle_started_at"] = cycle_started if incomplete else 0
                except sqlite3.OperationalError:
                    in_flight = 0
                    uncertain = 0
            else:
                in_flight = 0
                uncertain = 0
        finally:
            check_conn.close()
    except sqlite3.Error:
        remaining = max(0, pending - embedded)
        in_flight = 0
        uncertain = 0
    return remaining, in_flight, uncertain


def _chunk_backfill_text(
    engine, *, apply: bool, limit: int, retry_uncertain: bool, policy: str,
    confirm_raw_text: bool = False, include_next_hint: bool = True,
    expected_dtype: str | None = None,
) -> str:
    from .retrieval_core import _store_resolved_db_path

    result = _chunk_backfill_run(
        engine._config, _store_resolved_db_path(engine._store), apply=apply, limit=limit,
        retry_uncertain=retry_uncertain, policy=policy,
        confirm_raw_text=confirm_raw_text, include_next_hint=include_next_hint,
        expected_dtype=expected_dtype,
    )
    return str(result) if isinstance(result, str) else _chunk_backfill_report(**result)


def _chunk_backfill_report(*, outer_batches: int | None = None, **report) -> str:
    rendered = _embedding_backfill_report(**report)
    if outer_batches is not None:
        rendered += f"\nouter_batches: {outer_batches}"
    return rendered


def _chunk_backfill_estimates(
    *, documents: list[tuple[str, str, int]], provider_name, model, config,
) -> tuple[int, int, int]:
    # The contextualized (voyage-context) chunk apply path groups a message's
    # chunks into one document, skips a chunk only above the 32K per-chunk
    # context cap, and plans requests by the context budgets. Model that
    # exactly so the cost/consent preview matches apply (FIX 4). Plain-voyage
    # and local providers keep the flat per-document estimate.
    if (
        embedding_provider_id(provider_name.strip().lower()) == "voyage"
        and _is_voyage_context_model(model)
    ):
        return _chunk_context_estimates(
            documents, getattr(config, "embedding_max_batch_items", None)
        )
    est_tokens = sum(document[2] for document in documents)
    est_cost_tokens = sum(
        document[2]
        for document in documents
        if provider_name.lower() != "voyage"
        or document[2] <= _VOYAGE_MAX_DOCUMENT_TOKENS
    )
    est_batches = _embedding_batch_estimate(
        provider_name,
        [document[2] for document in documents],
        getattr(config, "embedding_max_batch_items", None),
    )
    return est_tokens, est_cost_tokens, est_batches


def _chunk_request_fill_batches(documents, chunk_meta, *, fill, contextualized, max_items):
    """Pack consecutive messages against the runner's Voyage request targets."""
    token_budget = (
        _VOYAGE_CONTEXT_REQUEST_TOKEN_BUDGET if contextualized else _VOYAGE_BATCH_TOKEN_BUDGET
    )
    token_target = fill * token_budget
    item_target = fill * max_items
    chunk_cap = 1000  # Hard outer-batch cap, independent of the endpoint's input limit.
    groups = group_by_store_id(chunk_meta[item[0]][0] for item in documents)
    batch = []
    batch_tokens = batch_items = 0
    for group in groups:
        message_end = group[-1] + 1
        # A message can exceed even the hard outer chunk ceiling. Keep its
        # chunks contiguous and let the provider apply its document cap to each piece.
        for offset in range(group[0], message_end, chunk_cap):
            message = documents[offset:min(offset + chunk_cap, message_end)]
            counts = [count_tokens(item[1]) for item in message]
            tokens = sum(counts)
            if contextualized and tokens > _VOYAGE_CONTEXT_DOCUMENT_TOKEN_BUDGET:
                plan = _plan_contextualized_requests(
                    [counts],
                    doc_token_budget=_VOYAGE_CONTEXT_DOCUMENT_TOKEN_BUDGET,
                    request_token_budget=token_budget,
                    request_chunk_budget=_VOYAGE_CONTEXT_MAX_REQUEST_CHUNKS,
                    max_inputs=max_items,
                )
                items = sum(map(len, plan))
            else:
                items = 1 if contextualized else len(message)
            if batch and (
                batch_tokens + tokens > token_target
                or batch_items + items > item_target
                or len(batch) + len(message) > chunk_cap
            ):
                yield batch
                batch = []
                batch_tokens = batch_items = 0
            batch.extend(message)
            batch_tokens += tokens
            batch_items += items
    if batch:
        yield batch


def _chunk_backfill_run(
    config, db_path, *, apply: bool, limit: int, retry_uncertain: bool, policy: str,
    confirm_raw_text: bool = False, include_next_hint: bool = True,
    expected_dtype: str | None = None, incremental: bool = False, stop_event=None,
    maintenance_slice: float = 0.0, cloud_catchup: bool = False, retry_before=None,
) -> str | dict[str, Any]:
    """Chunk backfill core: report fields (#1014), or rendered refusal/backoff text.

    ``incremental`` selects bounded cursor discovery for the automatic pass.
    """
    policy = normalize_content_policy(policy or getattr(
        config, "embedding_content_policy", "conversational"
    ))
    mode = "apply" if apply else "dry-run"
    started = time.monotonic()

    def _refused(message: str) -> str:
        return "\n".join([
            "LCM chunk backfill",
            f"mode: {mode}",
            "corpus: chunks",
            f"policy: {policy}",
            "status: refused",
            f"error: {message}",
        ])

    if not bool(getattr(config, "embeddings_enabled", False)):
        return _refused(
            "embeddings are disabled; set LCM_EMBEDDINGS_ENABLED=true, then run "
            "`/lcm embed warmup`"
        )

    configured_provider = str(
        getattr(config, "embedding_provider", "") or ""
    ).strip().lower()
    configured_model = effective_embedding_model(getattr(config, "embedding_provider", ""), getattr(config, "embedding_model", ""))

    try:
        read_conn = _embedding_read_connection(db_path)
    except sqlite3.Error as exc:
        return _refused(f"embedding database is unavailable ({exc})")
    try:
        profile = _chunk_current_profile(read_conn)
        if profile is not None:
            identity = str(profile["identity_hash"])
            model = str(profile["model_name"])
            provider_name = str(profile["provider"])
            profile_revision, profile_suffix = split_prefix_revision(str(profile["revision"] or ""))
            profile_dim = int(profile["dim"])
            profile_dtype = str(profile["dtype"] or "float32")
        else:
            # No chunk profile yet: a dry-run can still estimate pending/tokens/
            # cost using the default chunk model for the configured provider.
            identity = None
            provider_name = configured_provider
            model = default_chunk_model(configured_provider, configured_model)
            profile_revision = ""
            profile_dim = 0
            profile_dtype = "float32"
        if (
            expected_dtype is not None
            and profile is not None
            and expected_dtype != profile_dtype
        ):
            return _refused(
                f"--dtype {expected_dtype} does not match the registered chunk "
                f"profile dtype ({profile_dtype}); re-run `/lcm embed warmup` with "
                f"LCM_EMBEDDING_STORAGE_DTYPE={expected_dtype} to register that identity"
            )
        if apply and profile is not None and profile_suffix != embedding_prefix_suffix(config, configured_provider):
            return _refused("configured provider does not match the chunk profile: embedding prefix settings changed; run /lcm embed warmup, then backfill")
        request_fill = 0.0
        if not (retry_uncertain or incremental or maintenance_slice) and embedding_provider_id(provider_name) == "voyage":
            request_fill = getattr(config, "embedding_request_fill", 0.0)
        if not apply:
            # With fill off this call stays positional: tests stub this seam that way.
            fill_selection = {"whole_messages": True} if request_fill > 0 else {}
            pending, rows, _ = _chunk_pending_rows(read_conn, identity, policy, limit, **fill_selection)
    except sqlite3.Error as exc:
        return _refused(f"could not discover pending chunks ({exc})")
    finally:
        read_conn.close()

    if not apply:
        expected_privacy_revision = profile_revision
        if (
            profile is None
            and embedding_provider_requires_privacy(provider_name)
        ):
            try:
                expected_privacy_revision = embedding_privacy_revision(
                    config
                )
            except EmbeddingPrivacyPolicyError as exc:
                return _refused(str(exc))
        (
            documents,
            privacy_revision,
            privacy_transformed,
            privacy_blocked,
            privacy_error,
        ) = _prepare_embedding_provider_documents(
            rows,
            config=config,
            provider_name=provider_name,
            expected_revision=expected_privacy_revision,
        )
        privacy_withheld = (
            privacy_blocked
            if privacy_revision is not None and privacy_revision == expected_privacy_revision
            else 0
        )
        if privacy_withheld:
            privacy_error = None
        estimated_tokens, estimated_cost_tokens, estimated_batches = _chunk_backfill_estimates(
            documents=documents, provider_name=provider_name, model=model, config=config,
        )
        return dict(
            mode=mode,
            status="refused" if privacy_error else "dry-run",
            provider=provider_name,
            model=model,
            pending=pending,
            selected=len(rows),
            estimated_tokens=estimated_tokens,
            estimated_cost_tokens=estimated_cost_tokens,
            estimated_batches=estimated_batches,
            embedded=0,
            skipped=[],
            failed=[],
            remaining=pending,
            duration=time.monotonic() - started,
            consumed_tokens=0,
            error=privacy_error,
            corpus="chunks",
            policy=policy,
            include_next_hint=include_next_hint and privacy_error is None,
            privacy_revision=privacy_revision,
            privacy_transformed=privacy_transformed,
            privacy_blocked=privacy_blocked,
            privacy_withheld=privacy_withheld,
        )

    # -- apply --
    if profile is None:
        return _refused(
            "no chunk embedding profile is registered; register one before "
            "`--corpus chunks --apply`"
        )

    # Consent gate: unlike the summary corpus (which sends only generated
    # summaries), the chunk corpus sends RAW, VERBATIM message text — including
    # tool-result and error/traceback content, exactly the content most likely to
    # carry secrets — to the embedding provider. Require an explicit
    # acknowledgment for manual cloud runs. Automatic cloud runs use the
    # configured provider and catch-up switch instead.
    if not _is_local_embedding_provider(provider_name) and not (confirm_raw_text or cloud_catchup):
        try:
            consent_privacy_revision = embedding_privacy_revision(config)
        except EmbeddingPrivacyPolicyError as exc:
            return _refused(str(exc))
        if consent_privacy_revision == "privacy:off":
            # The filter is off by default (#2977): say plainly that nothing is removed.
            privacy_note = (
                "No provider-input privacy filter is applied, so the text is sent as stored. "
                "The filter is on only when LCM_EMBEDDING_PRIVACY_ENABLED is set to true. "
                "Re-run with `--confirm-raw-text` to acknowledge sending it, "
            )
        else:
            privacy_note = (
                "The v0.23.1 provider-input privacy transform removes configured "
                "detector matches but cannot classify every possible sensitive fact. "
                "Re-run with `--confirm-raw-text` to acknowledge the residual content boundary, "
            )
        return _refused(
            f"the chunk corpus derives provider input from RAW, VERBATIM message text — including "
            f"tool-result and error/traceback content that the summary corpus "
            f"never exposes — to the '{provider_name}' cloud embedding provider. "
            f"{privacy_note}"
            f"or switch to a local provider (fastembed/ollama)."
        )

    ttl_s = _embedding_backfill_lease_ttl_s()
    heartbeat_s = _embedding_backfill_heartbeat_s()
    budget_s = min(1.0, maintenance_slice) if maintenance_slice else _embedding_backfill_budget_s()

    store: VectorStore | None = None
    lease: _BackfillLease | None = None
    documents: list[tuple[str, str, int]] = []
    chunk_meta: dict[str, tuple[int, int, int, int]] = {}
    partial_messages = False
    chunk_cache = {}
    pending = 0
    embedded = 0
    skipped: list[tuple[str, str]] = []
    failed: list[tuple[str, str]] = []
    consumed_tokens = 0
    error: str | None = None
    stop_reason: str | None = None
    retry_after_s, request_by_index = None, {}
    dispatched_any = False
    # Automatic passes hold a rejected chunk for the hour, so it is neither resent nor
    # picked first again on every pass (#3751).
    hold_rejections = cloud_catchup or incremental
    backoff_lines: list[str] = []
    fallback_failures: dict[str, str] = {}
    built_batches = 0
    lease_lost = False
    identity_superseded = False
    lease_released_by_publish = False
    budget_exhausted = False
    privacy_revision: str | None = None
    privacy_transformed = 0
    privacy_blocked = 0
    privacy_withheld = 0
    try:
        store = VectorStore(db_path, config=config)
        store.ensure_chunk_schema()
        conn = store.connection
        _ensure_inflight_table(conn)
        lease = _acquire_embedding_backfill_lease(
            conn, ttl_s=ttl_s, heartbeat_s=heartbeat_s
        )
        if lease is None:
            store.close()
            return _BackfillRefusal(_refused(
                "another embedding backfill holds the lease; retry after it exits "
                "or after the lease TTL expires"
            ), reason="lease_held")
        # A full recovery page can hide more predecessor work from selection.
        while (
            _prepare_inflight_for_lease(conn, identity, lease)
            and not (incremental or maintenance_slice or retry_uncertain)
            and not (budget_s > 0 and time.monotonic() - started > budget_s)
            and conn.execute(
                "SELECT 1 FROM lcm_embedding_backfill_inflight "
                "WHERE identity_hash = ? AND state IN ('claimed', 'dispatched') "
                "AND (lease_id IS NOT ? OR generation IS NOT ?) LIMIT 1",
                (identity, lease.lease_id, lease.generation),
            ).fetchone() is not None
        ):
            pass
        if not incremental and not retry_uncertain:
            _repair_chunk_partial_messages(conn, identity, lease)
        _prune_chunk_partial_messages(conn, identity, lease, chunk_cache, policy=policy)
        partial_window, partial_turn = _chunk_partial_window(conn, identity, lease, limit, chunk_cache, policy,
                                                            advance=not retry_uncertain)
        captured_identity = EmbeddingIdentity.canonical(
            provider_name,
            model,
            str(profile["revision"] or ""),
            profile_dim,
            profile_dtype,
            str(profile["byteorder"] or "little"),
            str(profile["task"]),
        )
        if captured_identity.identity_hash != identity:
            raise ValueError(
                "active chunk embedding identity changed before backfill dispatch"
            )
        deferred = cloud_bad_requests(db_path, identity) if hold_rejections else frozenset()
        if retry_uncertain:
            # An operator retry also sends what automatic passes have set aside.
            set_aside = stop_event is None and _not_indexable_count(conn, identity) > 0
            cutoff = time.time() - 600.0 if maintenance_slice else retry_before
            pending, rows, chunk_meta = _chunk_authorized_uncertain_rows(
                conn, identity, policy, limit, chunk_cache=chunk_cache,
                **({"retry_before": cutoff} if cutoff is not None else {}),
                **({"set_aside": True} if set_aside else {}),
            )
            rows = [row for row in rows if row[0] not in deferred]
            authorized_uncertain_ids = {row[0] for row in rows}
        else:
            def discovery_stopped():
                nonlocal stop_reason, budget_exhausted
                if stop_event is not None and stop_event.is_set():
                    stop_reason = "process_exit"
                elif budget_s > 0 and time.monotonic() - started > budget_s:
                    budget_exhausted = True
                    stop_reason = "op_budget_exhausted"
                return stop_reason is not None

            gap_scan_state = {"stop": discovery_stopped}
            pending, rows, chunk_meta = _chunk_pending_rows(
                conn, identity, policy, limit, incremental=incremental,
                whole_messages=request_fill > 0,
                record_progress=incremental, chunk_cache=chunk_cache,
                partial_window=partial_window, partial_turn=partial_turn,
                # Base-install passes keep the base call shape while nothing is held.
                gap_scan_state=gap_scan_state, **({"deferred": deferred} if cloud_catchup or deferred else {}),
            )
            if incremental:
                _record_chunk_gapfill_walk(conn, identity, gap_scan_state)
            authorized_uncertain_ids = set()
        # A failed local batch goes out again text by text, so that a bad one keeps no others back (#3938).
        one_by_one = retry_uncertain and embedding_provider_id(provider_name) == "fastembed"
        if maintenance_slice:
            # Keep the existing whole-message slice selection.
            cut = min(len(rows), limit, 32)
            while 0 < cut < len(rows) and chunk_meta[rows[cut - 1][0]][0] == chunk_meta[rows[cut][0]][0]:
                cut -= 1
            if cut == 0 and rows:
                cut = 1
                while cut < len(rows) and chunk_meta[rows[cut][0]][0] == chunk_meta[rows[0][0]][0]:
                    cut += 1
            rows = rows[:cut]
        _record_chunk_partial_messages(
            conn, identity, lease, {chunk_meta[row[0]][0] for row in rows},
        )
        (
            documents,
            privacy_revision,
            privacy_transformed,
            privacy_blocked,
            privacy_error,
        ) = _prepare_embedding_provider_documents(
            rows,
            config=config,
            provider_name=provider_name,
            expected_revision=profile_revision,
        )
        privacy_withheld = (
            privacy_blocked
            if privacy_revision is not None and privacy_revision == profile_revision
            else 0
        )
        if privacy_withheld:
            privacy_error = None
        if privacy_error is not None:
            error = privacy_error
            stop_reason = "privacy_refused"

        chunk_provider_config = dataclasses.replace(
            config, embedding_model=model
        )
        provider = (
            None
            if stop_reason or privacy_error is not None or (privacy_withheld and not documents)
            else resolve_provider(chunk_provider_config, for_backfill=True)
        )
        if stop_reason or privacy_error is not None or (privacy_withheld and not documents):
            pass
        elif provider is None:
            error = "embedding provider is not configured; run `/lcm embed warmup`"
        elif (
            provider.model_id != model
            or str(provider.provider_id).lower() != provider_name.lower()
            or profile_suffix != getattr(provider, "identity_revision_suffix", "")
        ):
            error = "configured provider does not match the chunk profile; run `/lcm embed warmup`"
        else:
            if request_fill > 0:
                batches = _chunk_request_fill_batches(
                    documents, chunk_meta, fill=request_fill,
                    contextualized=_is_voyage_context_model(model),
                    max_items=provider.max_batch_items,
                )
            else:
                batch_size = 1 if one_by_one else _embedding_backfill_batch_size(
                    getattr(config, "embedding_max_batch_items", None)
                )
                batches = []
                offset = 0
                while offset < len(documents):
                    end = min(offset + batch_size, len(documents))
                    if maintenance_slice:
                        while offset < end < len(documents) and chunk_meta[documents[end - 1][0]][0] == chunk_meta[documents[end][0]][0]:
                            end -= 1
                        if end == offset:  # A single message needs several bounded batches.
                            end = min(offset + batch_size, len(documents))
                    batches.append(documents[offset:end])
                    offset = end
            previous_message = None
            batch_iterator = iter(batches)
            next_offset = 0
            while (batch := next(batch_iterator, None)) is not None:
                if request_fill > 0:
                    built_batches += 1
                next_offset += len(batch)
                if stop_event is not None and stop_event.is_set():
                    stop_reason = "process_exit"
                    break
                if not lease.renew():
                    lease_lost = True
                    stop_reason = "lease_lost"
                    break
                continuing_message = maintenance_slice and chunk_meta[batch[0][0]][0] == previous_message
                if (budget_s > 0 and (time.monotonic() - started) > budget_s
                        and not continuing_message and not (maintenance_slice and previous_message is None)):
                    budget_exhausted = True
                    stop_reason = "op_budget_exhausted"
                    break
                previous_message = chunk_meta[batch[-1][0]][0]
                batch_authorized_ids = {
                    item[0] for item in batch if item[0] in authorized_uncertain_ids
                }
                _mark_inflight(
                    conn, identity, lease, [item[0] for item in batch],
                    authorized_uncertain_ids=batch_authorized_ids,
                )
                request_by_index: dict[int, str] = {}
                indexes_by_request: dict[str, set[int]] = {}
                transitioned_requests: set[str] = set()
                latest_request_id: str | None = None
                published_ids: set[str] = set()
                split_retry = False

                def before_dispatch(indexes: tuple[int, ...]) -> None:
                    nonlocal latest_request_id, dispatched_any, identity_superseded, stop_reason
                    normalized = tuple(int(index) for index in indexes)
                    if (
                        not normalized
                        or len(set(normalized)) != len(normalized)
                        or any(index < 0 or index >= len(batch) for index in normalized)
                        or any(index in request_by_index for index in normalized)
                    ):
                        raise EmbeddingProviderError(
                            "provider dispatched invalid or duplicate document indexes"
                        )
                    if privacy_revision is not None:
                        try:
                            validate_embedding_privacy_dispatch(
                                [batch[index][1] for index in normalized],
                                config,
                                expected_revision=privacy_revision,
                            )
                        except EmbeddingPrivacyPolicyError as exc:
                            raise ProviderPreDispatchError(str(exc)) from exc
                    if split_retry:
                        # A split retry sends more text after the batch's first
                        # request: only while this chunk profile is still active.
                        current = _chunk_current_profile(conn)
                        if current is None or current["identity_hash"] != identity:
                            identity_superseded = True
                            stop_reason = "identity_superseded"
                            raise ProviderPreDispatchError(
                                "active chunk embedding identity changed before a split retry"
                            )
                    request_id = uuid.uuid4().hex
                    ids = [batch[index][0] for index in normalized]
                    if _mark_dispatched(
                        conn, identity, lease, ids, request_id,
                        authorized_uncertain_ids=batch_authorized_ids,
                    ) != len(ids):
                        raise EmbeddingProviderError(
                            "embedding lease lost before provider dispatch"
                        )
                    dispatched_any = True
                    indexes_by_request[request_id] = set(normalized)
                    request_by_index.update(
                        (index, request_id) for index in normalized
                    )
                    latest_request_id = request_id

                def after_rejection(exc: EmbeddingProviderError, will_retry: bool) -> None:
                    nonlocal latest_request_id, split_retry
                    request_id = latest_request_id
                    if request_id is None:
                        raise EmbeddingProviderError("provider rejected a request before dispatch")
                    indexes = sorted(indexes_by_request[request_id])
                    ids = [batch[index][0] for index in indexes]
                    reason = (
                        f"provider_{exc.kind}:{exc}"
                        if isinstance(exc, VoyageError)
                        else f"provider_error:{exc}"
                    )
                    if not _owned_inflight_transition(
                        conn, identity, lease, request_id,
                        error=reason, retryable=True,
                        authorized_uncertain_ids=batch_authorized_ids,
                    ):
                        raise _BackfillLeaseLost("embedding lease lost after provider rejection")
                    del indexes_by_request[request_id]
                    latest_request_id = None
                    for index in indexes:
                        del request_by_index[index]
                    if will_retry:
                        split_retry = True
                        _mark_inflight(
                            conn, identity, lease, ids,
                            authorized_uncertain_ids=batch_authorized_ids,
                        )
                    else:
                        if hold_rejections:
                            cloud_bad_requests(db_path, identity, ids)
                        rejected_indexes.update(indexes)
                        failed.extend((embedded_id, reason) for embedded_id in ids)

                try:
                    from .embedding_provider import ChunkDispatchCallbacks

                    accepted_indexes: set[int] = set()
                    rejected_indexes: set[int] = set()
                    # Providers that retry a rejected request in smaller pieces settle
                    # each rejection here, so one bad chunk fails alone (#3235, #3751).
                    dispatch_hook = (
                        ChunkDispatchCallbacks(
                            before_dispatch, after_rejection,
                            stop_event.is_set if stop_event is not None else None,
                        )
                        if getattr(provider, "supports_contextualized_grouping", False)
                        or getattr(provider, "splits_rejected_requests", False)
                        else before_dispatch
                    )
                    for accepted_batch in _provider_chunk_document_batches(
                        provider, batch, chunk_meta,
                        before_dispatch=dispatch_hook, stop_event=stop_event,
                    ):
                        if len(accepted_batch.indexes) != len(accepted_batch.vectors):
                            raise EmbeddingProviderError(
                                "provider returned a different number of indexes and embeddings"
                            )
                        publish_rows = []
                        publish_items = []
                        for batch_index, vector in zip(
                            accepted_batch.indexes, accepted_batch.vectors
                        ):
                            index = int(batch_index)
                            if index < 0 or index >= len(batch) or index in accepted_indexes:
                                raise EmbeddingProviderError(
                                    "provider returned an invalid accepted document index"
                                )
                            accepted_indexes.add(index)
                            item = batch[index]
                            request_id = request_by_index.get(index)
                            if request_id is None:
                                raise EmbeddingProviderError(
                                    "provider returned an embedding before durable dispatch"
                                )
                            store_id, chunk_index, char_start, char_end = chunk_meta[item[0]]
                            publish_rows.append({
                                "chunk_id": item[0], "vec": vector,
                                "store_id": store_id, "chunk_index": chunk_index,
                                "char_start": char_start, "char_end": char_end,
                                "token_estimate": item[2], "request_id": request_id,
                            })
                            publish_items.append((item, request_id))
                        # One BEGIN IMMEDIATE per accepted network batch (one fsync)
                        # instead of one per row; each row still runs the full CAS
                        # under its own savepoint (see the summary path).
                        try:
                            published_results = store.publish_chunk_embedding_batch_under_lease(
                                publish_rows,
                                model=model,
                                identity=captured_identity,
                                claim_key=_EMBEDDING_BACKFILL_CLAIM_KEY,
                                lease_id=lease.lease_id,
                                generation=lease.generation,
                            )
                        except Exception as publish_exc:
                            # Local storage/lock failure of the batch publish call
                            # itself (see the summary path) -- record every
                            # accepted-batch row as a local_error failure rather
                            # than letting the generic handler mislabel it a
                            # provider error and drop the count.
                            local_reason = f"local_error:{publish_exc}"
                            failed.extend(
                                (item[0], local_reason) for item, _rid in publish_items
                            )
                            raise _LocalPublishError(local_reason) from publish_exc
                        for result, (item, request_id) in zip(
                            published_results,
                            publish_items,
                        ):
                            if result.error is not None:
                                exc = result.error
                                failed.append((item[0], f"record_error:{exc}"))
                                if not _owned_inflight_transition(
                                    conn, identity, lease, request_id,
                                    error=f"accepted remotely; local publish failed: {exc}",
                                    authorized_uncertain_ids=batch_authorized_ids,
                                ):
                                    lease_lost = True
                                    stop_reason = "lease_lost"
                                else:
                                    transitioned_requests.add(request_id)
                                    raise EmbeddingProviderError(
                                        "accepted remotely; local publication failed"
                                    ) from exc
                                break
                            publish_outcome = result.outcome
                            if publish_outcome is EmbeddingPublishOutcome.OWNERSHIP_LOST:
                                lease_lost = True
                                stop_reason = "lease_lost"
                                break
                            if publish_outcome is EmbeddingPublishOutcome.IDENTITY_SUPERSEDED:
                                identity_superseded = True
                                lease_released_by_publish = True
                                stop_reason = "identity_superseded"
                                failed.append(
                                    (item[0], "identity_superseded_after_remote_acceptance")
                                )
                                transitioned_requests.add(request_id)
                                break
                            embedded += 1
                            consumed_tokens += item[2]
                            published_ids.add(item[0])
                            if fallback_failures:
                                fallback_failures.pop(item[0], None)
                        if lease_lost or identity_superseded:
                            break
                    if lease_lost or identity_superseded:
                        break
                    if stop_event is not None and stop_event.is_set():
                        stop_reason = "process_exit"
                        # The accepted batch is committed. Only un-dispatched
                        # claims may be cleared; ordinary discovery resumes them.
                        for index, item in enumerate(batch):
                            if index not in request_by_index and not _owned_inflight_transition(
                                conn, identity, lease, None, embedded_id=item[0],
                                authorized_uncertain_ids=batch_authorized_ids,
                            ):
                                lease_lost = True
                                stop_reason = "lease_lost"
                                break
                        break
                    skipped_indexes = {
                        int(index)
                        for index in getattr(provider, "last_skipped_documents", [])
                        if 0 <= int(index) < len(batch)
                    }
                    for index in sorted(skipped_indexes):
                        skipped.append((batch[index][0], "provider_document_token_cap"))
                        request_id = request_by_index.get(index)
                        if not _owned_inflight_transition(
                            conn, identity, lease, request_id,
                            embedded_id=batch[index][0],
                            error="provider document token cap",
                            authorized_uncertain_ids=batch_authorized_ids,
                        ):
                            lease_lost = True
                            stop_reason = "lease_lost"
                            break
                    unresolved = (
                        set(range(len(batch))) - accepted_indexes - skipped_indexes - rejected_indexes
                    )
                    if unresolved:
                        raise EmbeddingProviderError(
                            "provider did not resolve every dispatched document"
                        )
                except _BackfillLeaseLost:
                    raise
                except Exception as exc:
                    if isinstance(exc, _LocalPublishError):
                        # Local storage/lock failure of the batch publish call:
                        # rows already appended to `failed` with this reason.
                        reason = exc.reason
                    elif isinstance(exc, VoyageError):
                        reason = f"provider_{exc.kind}:{exc}"
                    else:
                        reason = f"provider_error:{exc}"
                    status_code = getattr(exc, "status_code", None)
                    cloud_rejection = cloud_catchup and status_code in (400, 401, 403, 429)
                    rejections_spent = isinstance(
                        exc, (VoyageChunkRejectionBudgetExhausted, ChunkRejectionBudgetExhausted)
                    )
                    # OpenAI-compatible or Ollama split tree out of rejections (#3751):
                    # an automatic pass holds every unresolved chunk of the batch for
                    # the hour; a manual run leaves them uncertain, as one rejected
                    # request does without the split, so later runs move past them.
                    spent_split = isinstance(exc, ChunkRejectionBudgetExhausted)
                    unsent_uncertain = (
                        spent_split and not hold_rejections and not lease_lost
                        and latest_request_id is not None
                    )
                    if unsent_uncertain:
                        unsent_ids = [batch[index][0] for index in exc.pending_indexes]
                        if _mark_dispatched(
                            conn, identity, lease, unsent_ids, latest_request_id,
                            authorized_uncertain_ids=batch_authorized_ids,
                        ) != len(unsent_ids):
                            lease_lost = True
                            stop_reason = "lease_lost"
                        indexes_by_request[latest_request_id].update(exc.pending_indexes)
                        request_by_index.update(
                            (index, latest_request_id) for index in exc.pending_indexes
                        )
                    definitive_rejection = (
                        isinstance(exc, ProviderPreDispatchError)
                        or cloud_rejection
                        or (rejections_spent and not unsent_uncertain)
                        or (
                            isinstance(exc, VoyageError)
                            and exc.kind in {"auth", "bad_request", "rate_limit"}
                        )
                    )
                    if latest_request_id is not None:
                        failed_indexes = indexes_by_request[latest_request_id] - accepted_indexes
                        failed.extend((batch[index][0], reason) for index in failed_indexes)
                        inflight_error = (
                            _failed_alone_reason(conn, identity, batch[0], provider, exc, reason)
                            if one_by_one and failed_indexes else reason
                        )
                        if (cloud_rejection and status_code == 400) or (spent_split and hold_rejections):
                            cloud_bad_requests(db_path, identity, (batch[index][0] for index in failed_indexes))
                        if (
                            not lease_lost
                            and latest_request_id not in transitioned_requests
                            and not _owned_inflight_transition(
                                conn, identity, lease, latest_request_id,
                                error=inflight_error, retryable=definitive_rejection,
                                authorized_uncertain_ids=batch_authorized_ids,
                            )
                        ):
                            lease_lost = True
                            stop_reason = "lease_lost"
                    if not lease_lost:
                        if rejections_spent and not unsent_uncertain:
                            failed.extend((batch[index][0], reason) for index in exc.pending_indexes)
                            if spent_split and hold_rejections:
                                cloud_bad_requests(
                                    db_path, identity, (batch[index][0] for index in exc.pending_indexes)
                                )
                        for index, item in enumerate(batch):
                            if index in request_by_index:
                                continue
                            if not _owned_inflight_transition(
                                conn, identity, lease, None,
                                embedded_id=item[0],
                                authorized_uncertain_ids=batch_authorized_ids,
                            ):
                                lease_lost = True
                                stop_reason = "lease_lost"
                                break
                    if (cloud_rejection and status_code in (401, 403)) or isinstance(exc, VoyageError) and exc.kind == "auth":
                        error = f"provider authentication failed; {exc}"
                        break
                    if cloud_rejection and not lease_lost and status_code == 429:
                        stop_reason, retry_after_s = "rate_limit", getattr(exc, "retry_after_s", None)
                        break
                    if (
                        isinstance(exc, ProviderPreDispatchError)
                        and "cloud embedding privacy" in str(exc).lower()
                    ):
                        error = str(exc)
                        stop_reason = "privacy_refused"
                        break
                    if identity_superseded:
                        break
                    if (
                        request_fill > 0 and not backoff_lines
                        and isinstance(exc, VoyageError)
                        and (
                            exc.kind == "rate_limit"
                            or (
                                exc.kind == "bad_request" and exc.status_code == 400
                                and latest_request_id is not None
                                and len(indexes_by_request[latest_request_id]) > 1
                                and not getattr(provider, "supports_contextualized_grouping", False)
                            )
                        )
                    ):
                        if lease_lost:
                            break
                        backoff_lines.append(f"request_fill_backed_off: {exc.kind}")
                        if exc.kind == "rate_limit":
                            retry_after_s = getattr(exc, "retry_after_s", None)
                            if retry_after_s is not None and 0 < retry_after_s <= 86_400:
                                backoff_lines.append(f"retry_after_s: {math.ceil(retry_after_s)}")
                        batch_size = _embedding_backfill_batch_size(
                            getattr(config, "embedding_max_batch_items", None)
                        )
                        unpublished = [
                            item for index, item in enumerate(batch)
                            if item[0] not in published_ids and index not in rejected_indexes
                        ]
                        retry_ids = {item[0] for item in unpublished}
                        # The old reason applies only until a fallback outcome replaces it.
                        fallback_failures = {
                            row_id: reason for row_id, reason in failed if row_id in retry_ids
                        }
                        failed = [failure for failure in failed if failure[0] not in retry_ids]
                        fallback_documents = unpublished + documents[next_offset:]
                        batch_iterator = (
                            fallback_documents[start:start + batch_size]
                            for start in range(0, len(fallback_documents), batch_size)
                        )
        if incremental and not retry_uncertain and pending == embedded and not (error or failed or skipped or stop_reason):
            bounds = _chunk_cursor(conn, identity)
            coverage = _chunk_coverage(conn, identity, bounds[0]) if bounds else None
            not_indexable = _not_indexable_chunks(conn, identity)
            if (coverage and coverage[2] == policy and coverage[0] <= bounds[0] and coverage[1] < bounds[1]
                    and _chunk_policy_revision(conn, identity) >= CHUNK_POLICY_REVISION
                    and _chunk_inflight_ids(conn, identity) <= not_indexable.keys()):
                state = {"metadata_only": True, "coverage": coverage,
                         "not_indexable": set(not_indexable.values())}
                list(_chunk_gapfill_rows(conn, identity, (coverage[1] + 1, bounds[1]), policy,
                                        _CHUNK_HISTORY_SCAN_MESSAGES, record_progress=True, gap_scan_state=state))
                _record_chunk_gapfill_walk(conn, identity, state)
        if (
            not incremental and not retry_uncertain and pending == embedded
            and not error and not failed and not fallback_failures and not skipped and not stop_reason
            and _chunk_inflight_ids(conn, identity) <= _not_indexable_chunks(conn, identity).keys()
        ):
            _record_chunk_policy_revision(conn, identity, _chunk_cursor(conn, identity) or (0, 0), policy)
            conn.execute(
                "UPDATE metadata SET value=json_remove(value, '$.repair_pending') WHERE key=? "
                "AND json_type(value)='object' AND json_extract(value, '$.repair_pending') IS NOT NULL "
                "AND EXISTS (SELECT 1 FROM metadata WHERE key=? AND json_extract(value, '$.owner')=? "
                "AND CAST(json_extract(value, '$.generation') AS INTEGER)=?)",
                (f"chunk_partial_messages:{identity}", _EMBEDDING_BACKFILL_CLAIM_KEY, lease.lease_id, lease.generation),
            )
    except _BackfillLeaseLost:
        lease_lost = True
        stop_reason = "lease_lost"
    except Exception as exc:
        error = str(exc)
    finally:
        if store is not None:
            if lease is not None:
                try:
                    _prune_chunk_partial_messages(conn, identity, lease, chunk_cache, policy=policy)
                    partial_messages = _chunk_partial_ids(conn, identity, backlog=True) != set()
                except Exception as exc:
                    logging.getLogger("hermes_lcm").warning("Partial-message prune failed: %s", exc)
                    partial_messages = True
                    error = f"{error}; partial-message prune failed: {exc}" if error else str(exc)
            if lease is not None and not lease_lost and not lease_released_by_publish:
                try:
                    lease.release()
                except Exception as exc:
                    error = (
                        f"{error}; lease release failed: {exc}"
                        if error else f"lease release failed: {exc}"
                    )
            store.close()

    if fallback_failures:
        for row_id, _ in failed:
            fallback_failures.pop(row_id, None)
        failed[:0] = fallback_failures.items()

    scan_state = {}
    configured_policy = normalize_content_policy(getattr(config, "embedding_content_policy", "conversational"))
    remaining, in_flight_count, uncertain_count = _chunk_backfill_remaining(
        db_path, identity, policy if incremental else configured_policy, pending, embedded, incremental,
        include_boundaries=stop_reason == "process_exit", chunk_cache=chunk_cache if policy == configured_policy else {},
        inflight_policy=configured_policy,
        deadline=started + budget_s if budget_s > 0 else None, scan_state=scan_state,
    )
    operator_retry = uncertain_count if embedding_provider_id(provider_name) != "fastembed" else 0
    backlog = True if scan_state.get("inflight_incomplete") else remaining + in_flight_count + uncertain_count - operator_retry
    if incremental and policy != configured_policy:
        backlog = True  # Override coverage cannot certify configured coverage; avoid a fresh full-history walk.
    # The in-flight scan sets its cycle state only after a successful read.
    # A boolean backlog (incomplete or override-policy) cannot certify coverage.
    if type(backlog) is int and "inflight_cycle_started_at" in scan_state:
        scan_state["pending_at_scan"] = backlog
    _record_embedding_catchup(db_path, "chunk", identity, bool(backlog) if incremental else backlog,
                              operator_retry=operator_retry, scan_state=scan_state)
    selected_embeddable = len(documents) - len(skipped)
    status = _embedding_backfill_status(
        error=error, lease_lost=lease_lost, budget_exhausted=budget_exhausted,
        embedded=embedded, selected_embeddable=selected_embeddable,
        failed=failed, uncertain=uncertain_count, skipped=len(skipped),
        privacy_withheld=privacy_withheld,
    )
    if status == "complete" and partial_messages:
        status = "partial"
    estimated_tokens, estimated_cost_tokens, estimated_batches = _chunk_backfill_estimates(
        documents=documents, provider_name=provider_name, model=model, config=config,
    )
    report = dict(
        mode=mode, status=status, provider=provider_name, model=model,
        pending=pending, selected=len(documents) + privacy_withheld,
        estimated_tokens=estimated_tokens, estimated_cost_tokens=estimated_cost_tokens,
        estimated_batches=estimated_batches, embedded=embedded, skipped=skipped,
        failed=failed, remaining=remaining, duration=time.monotonic() - started,
        consumed_tokens=consumed_tokens, error=error, in_flight=in_flight_count,
        uncertain=uncertain_count, stop_reason=stop_reason,
        corpus="chunks", policy=policy,
        privacy_revision=privacy_revision,
        privacy_transformed=privacy_transformed,
        privacy_blocked=privacy_blocked,
        privacy_withheld=privacy_withheld,
    )
    if request_fill > 0:
        report["outer_batches"] = built_batches
    if cloud_catchup:
        # A split retry can end before its first smaller request; the rejected
        # request still counts as dispatched (#3751).
        report.update(retry_after_s=retry_after_s, dispatched=bool(dispatched_any or request_by_index or failed))
        report["held_only"] = bool(not retry_uncertain and pending and not documents and not privacy_withheld)
    if backoff_lines:
        return "\n".join([_chunk_backfill_report(**report), *backoff_lines])
    return report


def _embedding_backfill_status(
    *,
    error: str | None,
    lease_lost: bool,
    budget_exhausted: bool,
    embedded: int,
    selected_embeddable: int,
    failed: list[tuple[str, str]],
    uncertain: int = 0,
    skipped: int = 0,
    privacy_withheld: int = 0,
) -> str:
    """Report the truthful terminal status — never a premature ``complete``."""
    if error:
        return "error"
    if lease_lost or budget_exhausted:
        return "partial"
    if uncertain or skipped:
        return "partial"
    if failed:
        return "failed" if embedded == 0 else "partial"
    if privacy_withheld:
        return "partial"
    if embedded >= selected_embeddable:
        return "complete"
    return "partial"


def _cold_database_path(home: Path) -> Path:
    from types import MappingProxyType

    env = config_choices.lcm_env()
    key = "LCM_DATABASE_PATH"
    if isinstance(env, MappingProxyType):
        if env.get("HERMES_HOME") != str(home):
            from agent import secret_scope

            env = secret_scope.build_profile_secret_scope(home)
    elif env.get(key):
        # Without routing, even the second engine inherits the launcher's override.
        raise ValueError("unscoped database override")
    raw = env.get(key)
    if not raw:
        return home / "lcm.db"
    if not Path(raw).is_absolute() or "${" in raw:
        raise ValueError("ambiguous profile path")
    return Path(raw)


def _cold_profile_read(invocation, engine, cold_scope):
    """Read only the facts available before the session's engine exists (#2125)."""
    from types import SimpleNamespace
    from .diagnostics import damaged_store_answer
    from .readonly_store import SchemaRefusedError, StoreOfflineError, read_profile_counts
    from .store_owner import opener_profile

    refused = Decision.PROFILE_MISMATCH.value
    try:
        from hermes_cli.profiles import get_profile_dir

        profile = invocation.session_profile
        if not cold_scope() or Path(profile).name != profile or profile in (".", ".."):
            return refused
        home = Path(get_profile_dir(profile)).resolve(strict=True)
        if not home.is_dir() or opener_profile(str(home)) != profile:
            return refused
        candidate = _cold_database_path(home)
        path = candidate.resolve()
        if path != candidate or len(str(path).splitlines()) != 1:
            return refused
        try:
            info = path.stat()
        except FileNotFoundError:
            return NO_PROFILE_DATABASE
        if not path.is_file() or info.st_nlink != 1 or path == Path(engine._db_path).resolve():
            return refused
    except Exception:
        # Host profile lookup can fail. Do not expose paths or .env diagnostics in a chat.
        return refused

    doctor = bool(invocation.command and invocation.command[0].lower() == "doctor")
    try:
        counts = read_profile_counts(path, home, profile, None if doctor else invocation.context_session_id)
    except sqlite3.DatabaseError as exc:
        return damaged_store_answer(SimpleNamespace(_db_path=path), exc) or OPEN_PROFILE
    except (OSError, StoreOfflineError, SchemaRefusedError, ValueError):
        return OPEN_PROFILE
    if counts is None:
        return refused
    version, messages, nodes = counts
    if doctor:
        # Full doctor probes FTS with INSERT, even on a successful check.
        answer = ("LCM doctor\nstatus: partial (schema checked, live settings and integrity checks unavailable)"
                  f"\nschema_version: {version}\nmessages_total: {messages}\nsummary_nodes_total: {nodes}")
    else:
        answer = (f"LCM status\nstore_messages: {messages}\ndag_nodes: {nodes}"
                  "\nnote: Live settings, context size and compaction counts are unavailable until this chat starts.")
    return f"{answer}\nstore: {path}" if cold_scope() else refused


def handle_lcm_command(
    raw_args: str | None, engine, *,
    session_engine_resolved: bool = True, session_context_present: bool = False,
    session_profile: str = "", engine_profile: str = "", context_session_id: str = "",
    context_conversation_id: str = "", cold_scope=None,
) -> str:
    tokens = [part.strip() for part in (raw_args or "").strip().split() if part.strip()]
    invocation = CommandInvocation(
        command=tuple(tokens),
        session_engine_resolved=session_engine_resolved,
        session_context_present=session_context_present,
        session_profile=session_profile, engine_profile=engine_profile,
        context_session_id=context_session_id,
        context_conversation_id=context_conversation_id,
        cold_profile_available=callable(cold_scope),
    )
    decision = authorize(invocation)
    if decision is Decision.READ_BINDINGS:
        invocation = dataclasses.replace(
            invocation,
            bound_session_id=str(getattr(engine, "_session_id", "") or ""),
            bound_conversation_id=str(getattr(engine, "_conversation_id", "") or ""),
        )
        decision = authorize(invocation)
    if decision is Decision.CHECK_RESIDENT:
        invocation = dataclasses.replace(
            invocation,
            resident_engine_present=has_resident_lcm_engine(),
        )
        decision = authorize(invocation)
    if decision in (Decision.PROFILE_MISMATCH, Decision.OWNERSHIP_UNPROVEN):
        return decision.value
    if decision is Decision.ALLOW_COLD_PROFILE_READ:
        return _cold_profile_read(invocation, engine, cold_scope)
    if tokens and tuple(part.lower() for part in tokens[:3]) == ("doctor", "repair", "stuck-window"):
        if ((session_context_present and not session_engine_resolved)
                or (context_session_id and context_session_id != engine._session_id)
                or (context_conversation_id and context_conversation_id != engine._conversation_id)):
            return Decision.OWNERSHIP_UNPROVEN.value
    def _is_store_owner_refused(exc: BaseException) -> bool:
        return (
            isinstance(exc, StoreOwnerRefused)
            or bool(getattr(exc, "_lcm_store_owner_refused", False))
            or any(cls.__name__ == "StoreOwnerRefused" for cls in type(exc).__mro__)
        )

    if tuple(part.lower() for part in tokens) == ("doctor", "repair", "stuck-window", "apply"):
        binding = engine._compaction_refusal_binding()

        def _validate_stuck(active):
            return (
                active._compaction_refusal_binding() == binding
                and (not context_session_id or context_session_id == active._session_id)
                and (not context_conversation_id or context_conversation_id == active._conversation_id)
            )

        try:
            if getattr(engine, "_stable_use_owner_thread", None) == threading.get_ident():
                if not _validate_stuck(engine):
                    return Decision.OWNERSHIP_UNPROVEN.value
                return route(tokens[0], tokens[1:], engine, globals())
            result = engine._run_stably(
                lambda active: route(tokens[0], tokens[1:], active, globals()),
                validate=_validate_stuck,
            )
            return result.value if result.used else Decision.OWNERSHIP_UNPROVEN.value
        except Exception as exc:
            if _is_store_owner_refused(exc):
                return str(exc)
            raise
    lease_method = getattr(type(engine), "_storage_lease", None)
    lease = lease_method(engine) if callable(lease_method) else nullcontext()
    try:
        with lease:
            if not session_engine_resolved:
                result = handle_lcm_command(raw_args, engine)
                if decision is Decision.ALLOW_WITH_STORE and tuple(part.lower() for part in tokens) != ("map", "json"):
                    return result + f"\nstore: {engine._store.db_path}"
                return result
            if not tokens:
                return _status_text(engine)
            return route(tokens[0], tokens[1:], engine, globals())
    except Exception as exc:
        if _is_store_owner_refused(exc):
            return str(exc)
        raise
