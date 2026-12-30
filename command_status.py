"""Collected runtime facts and pure rendering for /lcm status."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sqlite3
import time
from types import SimpleNamespace
from typing import Any

from .db_bootstrap import SQLITE_WAL_RESET_ACTION, sqlite_wal_reset_affected, sqlite_wal_reset_warning
from .diagnostics import compaction_progress_lines, cover_note_opportunity, format_utc_iso_timestamp, hidden_rows_left_observation


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StatusFacts:
    """A status read, detached from engine and database access for rendering."""

    status: dict[str, Any]
    db_path: Path
    db_exists: bool
    db_size: int
    sqlite_warning: str
    session_id: str
    session_platform: str
    engine_name: str
    model: str
    provider: str
    context_length_source: str
    context_length: int
    context_threshold: float
    threshold_tokens: int
    compression_count: int
    session_ignored: bool
    session_stateless: bool
    side_channel_active: bool
    protection: dict[str, Any]
    stem_index: str
    embedding_lines: tuple[str, ...]
    token_counter: dict[str, str]
    stuck_window_lines: tuple[str, ...] = ()
    cover_notes: str = ""
    cover_note_opportunity: str = ""


def cover_note_observation(engine: Any) -> str:
    dag = getattr(engine, "_dag", None)
    session_id = getattr(engine, "current_session_id", "")
    if not session_id or getattr(dag, "connection", None) is None:
        return ""
    try:
        stats = dag.cover_note_stats(session_id)
    except sqlite3.Error:
        return ""  # Leave database errors to the existing health probes.
    nodes, messages = stats["nodes"], stats["messages"]
    return f"cover_notes: {nodes} ({messages} messages stored without a summary)" if nodes else ""


def collect_status(engine: Any) -> StatusFacts:
    """Read live facts through command's existing, patchable helper locations."""
    from . import command
    from .stuck_window import status_lines
    from .tokens import token_counter_status

    status = engine.get_status()
    db_path = Path(engine._store.db_path)
    db_exists = db_path.exists()
    db_size = db_path.stat().st_size if db_exists else 0
    protection = status.get("ingest_protection") or command.sensitive_pattern_status(engine._config)
    stem_index = command.stem_index_status(engine._store.connection)
    return StatusFacts(
        status=status, db_path=db_path, db_exists=db_exists, db_size=db_size,
        sqlite_warning=sqlite_wal_reset_warning(sqlite3.sqlite_version) if sqlite_wal_reset_affected() else "",
        session_id=engine.current_session_id, session_platform=engine.current_session_platform,
        engine_name=engine.name, model=engine.model, provider=engine.provider,
        context_length_source=getattr(engine, "_context_length_source", ""),
        context_length=engine.context_length, context_threshold=engine._config.context_threshold,
        threshold_tokens=engine.threshold_tokens, compression_count=engine.compression_count,
        session_ignored=engine.current_session_ignored,
        session_stateless=engine.current_session_stateless, side_channel_active=engine.side_channel_active,
        protection=protection, stem_index=stem_index,
        embedding_lines=tuple(command._embedding_maintenance_status_lines(engine))
        if bool(getattr(engine._config, "embeddings_enabled", False)) else (),
        token_counter=token_counter_status(), stuck_window_lines=tuple(status_lines(engine)),
        cover_notes=cover_note_observation(engine),
        cover_note_opportunity=cover_note_opportunity(engine, status.get("hidden_only_last_pass") or {})
        if status.get("hidden_only_streak", 0) >= 1 else "",
    )


def render_status(facts: StatusFacts) -> str:
    """Format already-collected facts without engine, filesystem, or database reads."""
    from .command import _fmt_bool, _fmt_size

    status = facts.status
    hidden_streak = status.get("hidden_only_streak", 0)
    defer_ceiling = status.get("turn_start_defer_ceiling")
    db_path = facts.db_path
    db_exists = facts.db_exists
    db_size = facts.db_size
    session_bound = bool(facts.session_id)
    defer_ceiling_tokens = status.get("turn_start_defer_ceiling_tokens") if session_bound else None
    overflow_failed = bool(status.get("overflow_recovery_failed"))
    overflow_failed_at = format_utc_iso_timestamp(status.get("overflow_recovery_failed_at"))
    source_stats = status.get("source_lineage") or {}
    runtime_identity = status.get("runtime_identity") or {}
    source_stats = {
        "messages_total": int(source_stats.get("messages_total", 0) or 0),
        "attributed_messages": int(source_stats.get("attributed_messages", 0) or 0),
        "normalized_unknown_messages": int(source_stats.get("normalized_unknown_messages", 0) or 0),
        "legacy_blank_source_messages": int(source_stats.get("legacy_blank_source_messages", 0) or 0),
        "effective_unknown_messages": int(source_stats.get("effective_unknown_messages", 0) or 0),
        **({"error": source_stats.get("error")} if source_stats.get("error") else {}),
    }
    protection = facts.protection
    config_sources = status.get("config_sources") or {}
    config_source_warnings = status.get("config_source_warnings") or []
    ignored_config_yaml_lcm_keys = status.get("ignored_config_yaml_lcm_keys") or []

    uninitialized = "(uninitialized)"
    unknown = "(unknown)"
    model = (facts.model or unknown) if session_bound else uninitialized
    provider = (facts.provider or unknown) if session_bound else uninitialized
    context_length_source = (
        (facts.context_length_source or unknown)
        if session_bound
        else uninitialized
    )

    lines = [
        "LCM status",
        f"stem index: {facts.stem_index}",
        f"engine: {status.get('engine', facts.engine_name)}",
        f"plugin_name: {runtime_identity.get('plugin_name', '(unknown)')}",
        f"plugin_version: {runtime_identity.get('plugin_version', '(unknown)')}",
        f"plugin_path: {runtime_identity.get('plugin_path', '(unknown)')}",
        f"module_path: {runtime_identity.get('module_path', '(unknown)')}",
        f"plugin_git_commit: {runtime_identity.get('plugin_git_commit') or '(unavailable)'}",
        f"plugin_git_branch: {runtime_identity.get('plugin_git_branch') or '(unavailable)'}",
        f"plugin_git_dirty: {runtime_identity.get('plugin_git_dirty') if runtime_identity.get('plugin_git_dirty') is not None else '(unavailable)'}",
        f"hermes_home: {runtime_identity.get('hermes_home', '') or '(unset)'}",
        f"session_id: {facts.session_id or '(unbound)'}",
        f"session_platform: {facts.session_platform or ('(unbound)' if not session_bound else '(unknown)')}",
        f"model: {model}",
        f"provider: {provider}",
        f"database_path: {db_path}",
        f"database_path_source: {runtime_identity.get('database_path_source', '(unknown)')}",
        f"database_exists: {_fmt_bool(db_exists)}",
        f"database_size: {_fmt_size(db_size) if db_exists else 'missing'}",
        *([f"sqlite_wal_reset: warn {facts.sqlite_warning} {SQLITE_WAL_RESET_ACTION}"] if facts.sqlite_warning else []),
        f"compression_count: {facts.compression_count}",
        f"total_compactions: {status.get('total_compactions', 0)}",
        f"total_compactions_scope: {status.get('total_compactions_scope', 'current_conversation')}",
        *facts.stuck_window_lines,
        *compaction_progress_lines(status.get("zero_leaf_streak"), status.get("no_progress_hold")),
        *([facts.cover_notes] if facts.cover_notes else []),
        f"last_compression_status: {status.get('last_compression_status', 'idle')}",
        f"last_compression_noop_reason: {status.get('last_compression_noop_reason', '') or '(none)'}",
        *([
            f"hidden_only_streak: {hidden_streak}",
            hidden_rows_left_observation(status.get("hidden_only_last_pass") or {}),
            *([facts.cover_note_opportunity] if facts.cover_note_opportunity else []),
        ] if hidden_streak >= 1 else []),
        *([f"last_compression_failure_reason: {status['last_compression_failure_reason']}"]
          if status.get("last_compression_failure_reason") else []),
        *([
            f"overflow_recovery_failed: {_fmt_bool(overflow_failed)}",
            f"overflow_recovery_failed_at: {overflow_failed_at or '(unknown)'}",
        ] if overflow_failed or overflow_failed_at is not None else []),
        f"context_length: {facts.context_length if session_bound else '(uninitialized)'}",
        f"raw_context_length: {status.get('raw_context_length', 0) if session_bound else '(uninitialized)'}",
        f"context_length_source: {context_length_source}",
        f"configured_context_threshold: {status.get('configured_context_threshold', facts.context_threshold)}",
        f"context_threshold: {status.get('context_threshold', facts.context_threshold)}",
        f"context_threshold_source: {status.get('context_threshold_source', config_sources.get('context_threshold', 'manual_or_default'))}",
        f"context_threshold_autoraised: {status.get('context_threshold_autoraised') or '(none)'}",
        f"threshold_tokens: {facts.threshold_tokens if session_bound else '(uninitialized)'}",
        *([
            f"turn_start_defer_ceiling: {defer_ceiling}",
            f"turn_start_defer_ceiling_tokens: {defer_ceiling_tokens or uninitialized}",
            f"turn_start_deferred_checks: {status['turn_start_deferred_checks']}",
        ] if defer_ceiling else []),
        f"cache_metrics_available: {_fmt_bool(status.get('cache_metrics_available'))}",
        f"last_input_tokens: {status.get('last_input_tokens', 0)}",
        f"last_output_tokens: {status.get('last_output_tokens', 0)}",
        f"last_cache_read_tokens: {status.get('last_cache_read_tokens', 0)}",
        f"last_cache_write_tokens: {status.get('last_cache_write_tokens', 0)}",
        f"last_reasoning_tokens: {status.get('last_reasoning_tokens', 0)}",
        f"cache_read_ratio: {float(status.get('cache_read_ratio', 0.0) or 0.0) * 100:.1f}%",
        f"token_counter: {facts.token_counter['counter']}",
        f"token_counter_encoding: {facts.token_counter['encoding'] or '(none)'}",
        f"token_counter_state: {facts.token_counter['state']}",
        f"sensitive_patterns_enabled: {_fmt_bool(protection.get('enabled'))}",
        f"sensitive_patterns: {', '.join(protection.get('patterns') or []) or '(none)'}",
        f"sensitive_patterns_source: {protection.get('source', 'default')}",
        # Filter classification for current_session_id (the foreground view).
        # When a side channel is in flight, get_status() reports the bound
        # session's flags; collect_status reads the engine properties instead
        # so this row stays consistent with the session_id row above.
        f"session_ignored: {_fmt_bool(facts.session_ignored)}",
        f"session_stateless: {_fmt_bool(facts.session_stateless)}",
        f"side_channel_active: {_fmt_bool(facts.side_channel_active)}",
        f"conversation_id: {runtime_identity.get('conversation_id', '') or '(unbound)'}",
        f"lifecycle_current_session_id: {runtime_identity.get('lifecycle_current_session_id', '') or '(none)'}",
        f"lifecycle_last_finalized_session_id: {runtime_identity.get('lifecycle_last_finalized_session_id', '') or '(none)'}",
        f"source_messages_total: {source_stats['messages_total']}",
        f"source_attributed_messages: {source_stats['attributed_messages']}",
        f"source_unknown_messages: {source_stats['normalized_unknown_messages']}",
        f"source_legacy_blank_messages: {source_stats['legacy_blank_source_messages']}",
        f"source_effective_unknown_messages: {source_stats['effective_unknown_messages']}",
    ]

    if failures := status.get("sidecar_recovery_failure_count"):
        last_failure = datetime.fromtimestamp(status["sidecar_recovery_last_failure_at"], tz=timezone.utc)
        lines.extend([
            f"sidecar_recovery_failure_count: {failures}",
            f"sidecar_recovery_last_failure_at: {last_failure.isoformat(timespec='seconds')}",
        ])

    last_rotate_at = status.get("last_rotate_at")
    if last_rotate_at:
        lines.append(
            f"last_rotate_at: "
            f"{datetime.fromtimestamp(float(last_rotate_at), tz=timezone.utc).isoformat(timespec='seconds')}"
        )
        rotate_backup_size = int(status.get("rotate_backup_size", 0) or 0)
        if rotate_backup_size:
            lines.append(f"rotate_backup_size: {_fmt_size(rotate_backup_size)}")
    else:
        lines.append("last_rotate_at: (never)")
    if status.get("rotate_backup_path"):
        lines.append(f"rotate_backup_path: {status['rotate_backup_path']}")

    if session_bound:
        lines.extend([
            f"store_messages: {status.get('store_messages', 0)}",
            f"dag_nodes: {status.get('dag_nodes', 0)}",
        ])
    else:
        lines.append(
            "note: no active Hermes session has initialized LCM in this process yet — after a fresh restart, send one normal message first if you want live per-session runtime details"
        )

    if "ignore_session_patterns_source" in status:
        lines.append(
            f"ignore_session_patterns_source: {status.get('ignore_session_patterns_source')}"
        )
    if "stateless_session_patterns_source" in status:
        lines.append(
            f"stateless_session_patterns_source: {status.get('stateless_session_patterns_source')}"
        )
    if config_source_warnings:
        lines.append("config_source_warnings: " + "; ".join(config_source_warnings))
    if ignored_config_yaml_lcm_keys:
        lines.append(
            "ignored_config_yaml_lcm_keys: "
            + ", ".join(f"lcm.{key}" for key in ignored_config_yaml_lcm_keys)
        )
    if source_stats.get("error"):
        lines.append(f"source_lineage_error: {source_stats['error']}")
    lines.extend(facts.embedding_lines)
    return "\n".join(lines)


def _status_text(engine: Any) -> str:
    from .ingest_policy import embedding_prefix_status
    prefix = embedding_prefix_status(engine._config)
    reason = getattr(engine._config, "_preparation_off_reason", "")
    note = (f"\nBackground preparation is off because {reason}. "
            "To enable it anyway, set LCM_BACKGROUND_LEAF_PREP_ENABLED=true and restart Hermes." if reason else "")
    return render_status(collect_status(engine)) + note + "".join(
        f"\nembedding_prefix_{key}: {value}" for key, value in prefix.get("embedding_prefix", {}).items())


def _embedding_backlog_label(
    conn: sqlite3.Connection, identity: str, pending: int | str, *, strict: bool = False,
) -> str:
    from . import command

    # In-flight rows are not pending; a provider failure after dispatch
    # leaves them uncertain until an operator `--retry-uncertain` run.
    if strict:
        table_exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='lcm_embedding_backfill_inflight'"
        ).fetchone() is not None
        rows = command._embedding_inflight_count_rows(conn, identity) if table_exists else ()
        counts = command._embedding_inflight_counts(conn, identity, rows=rows)
    else:
        try:
            counts = command._embedding_inflight_counts(conn, identity)
        except sqlite3.OperationalError:
            counts = (0, 0)
    parts = [f"{label} {count}" for label, count in zip(("in flight", "uncertain"), counts) if count]
    return f"{pending} ({', '.join(parts)})" if parts else str(pending)


def local_index_note(engine: Any, conn: sqlite3.Connection, chunk_profile: Any) -> str:
    """What a person waits for while the local model's index is incomplete or cannot be used; empty once it answers."""
    from . import command, tools
    from .embedding_maintenance import local_model_state
    from .embedding_provider import effective_embedding_model, embedding_provider_id

    config = engine._config
    if not getattr(config, "embeddings_enabled", False) or embedding_provider_id(str(config.embedding_provider)) != "fastembed":
        return ""
    model = effective_embedding_model(config.embedding_provider, config.embedding_model)
    state = local_model_state(config)
    if state is not None and state[0] == "unavailable":
        what = f"model {model} cannot be used ({state[1]}); stored vectors are kept"
    elif chunk_profile is None or embedding_provider_id(str(chunk_profile["provider"])) != "fastembed":
        return ""
    elif chunk_profile["model_name"] != model:
        what = f"the store's vectors are from {chunk_profile['model_name']}, this process " + (
            f"is set to {model}" if str(config.embedding_model or "").strip() else "names no model; set LCM_EMBEDDING_MODEL "
            "(with LCM_EMBEDDING_PROVIDER=fastembed)")
    else:
        provider = SimpleNamespace(provider_id="fastembed", model_id=model, identity_revision_suffix="")
        reasons = {task: reason for task in ("chunk", "summary")
                   if (reason := tools._recall_catchup_reason(engine, provider, task))}
        waiting = list(reasons)
        if not waiting:
            return ""
        what = f"the {'messages' if 'chunk' in waiting else 'summaries'} are being indexed with {model}"
        roles = "" if command.normalize_content_policy(getattr(config, "embedding_content_policy", "")) == "full" else (
            "lower(trim(role)) IN ('user', 'assistant') AND ")
        deadline = time.monotonic() + 0.5
        conn.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
        used = "; lcm_recall already uses the finished ones"
        try:
            if "chunk" in waiting:
                used = ""  # without a proven range in the record lcm_recall keeps to words for every message
                if command._proven_chunk_range(conn, chunk_profile["identity_hash"]):
                    used = "; meanwhile lcm_recall finds the others by their words only"
                done = conn.execute("SELECT COUNT(DISTINCT store_id) FROM lcm_chunk_meta WHERE identity_hash = ?",
                                    (chunk_profile["identity_hash"],)).fetchone()[0]
                total = conn.execute(f"SELECT COUNT(*) FROM messages WHERE {roles}trim(COALESCE(content, '')) != ''").fetchone()[0]
                what = f"about {done} of {max(done, total)} messages indexed with {model}"
        except sqlite3.Error:
            pass  # too slow to count on this store: the sentence stands without numbers
        finally:
            conn.set_progress_handler(None, 0)
        if used and all(map(tools._index_still_filling, reasons.values())):
            return what + used
    return f"{what}; meanwhile lcm_recall finds messages by their words only"


def held_chunks_note(engine: Any, conn: sqlite3.Connection, chunk_profile: Any) -> str:
    """How many rejected chunks this process's automatic passes hold, until when, and the command that skips the wait."""
    from . import command
    from .embedding_maintenance import held_rejection_times

    if chunk_profile is None:
        return ""
    identity = str(chunk_profile["identity_hash"])
    held = held_rejection_times(engine._store.db_path, identity)
    if not held:
        return ""
    # A manual run leaves the holds alone: count only chunks that still wait for a vector, as the backlog does.
    waiting = {str(row[0]) for row in conn.execute(
        "SELECT value FROM json_each(?) AS held WHERE EXISTS "
        "(SELECT 1 FROM messages WHERE store_id = CAST(held.value AS INTEGER)) AND NOT EXISTS "
        "(SELECT 1 FROM lcm_chunk_meta WHERE chunk_id = held.value AND identity_hash = ?)",
        (json.dumps(list(held)), identity),
    )} - command._chunk_inflight_ids(conn, identity)
    if not waiting:
        return ""
    next_try = datetime.fromtimestamp(min(held[row] for row in waiting), tz=timezone.utc).isoformat(timespec="seconds")
    manual = "`/lcm embed backfill --corpus chunks --apply`"
    if not command._is_local_embedding_provider(str(chunk_profile["provider"])):
        manual = "`/lcm embed backfill --corpus chunks --apply --confirm-raw-text` (sends raw message text to the provider)"
    return (f"{len(waiting)} held after a rejected request; automatic passes wait until {next_try} to try the first again; "
            f"to skip the wait, run {manual}")


def _embedding_maintenance_status_lines(engine: Any) -> list[str]:
    """Unembedded backlog per corpus and the last incremental pass (#1014)."""
    from . import command

    db_path = engine._store.db_path
    backlog = {"summaries": "(no profile)", "chunks": "(no profile)"}
    setup_lines = []

    try:
        conn = command._embedding_read_connection(db_path)
        try:
            profile = command._embedding_current_profile(conn)
            if profile is not None:
                identity = str(profile["identity_hash"])
                backlog["summaries"] = _embedding_backlog_label(
                    conn, identity, command._embedding_pending_rows(conn, identity, 0)[0]
                )
            chunk_profile = command._chunk_current_profile(conn)
            if chunk_profile is not None:
                policy = command.normalize_content_policy(getattr(
                    engine._config, "embedding_content_policy", "conversational"
                ))
                identity = str(chunk_profile["identity_hash"])
                backlog["chunks"] = _embedding_backlog_label(conn, identity, command._chunk_backlog_estimate(conn, identity, policy))
            try:
                if note := local_index_note(engine, conn, chunk_profile):
                    setup_lines.append(f"embedding_local_index: {note}")
            except Exception:
                logger.debug("Local embedding index check failed", exc_info=True)
            try:
                if note := held_chunks_note(engine, conn, chunk_profile):
                    setup_lines.append(f"embedding_held_chunks: {note}")
            except Exception:
                logger.debug("Held embedding chunk check failed", exc_info=True)
            try:
                from .embedding_maintenance import cloud_embedding_status

                cloud_status = cloud_embedding_status(engine._config, db_path, conn, (profile, chunk_profile))
                if cloud_status:
                    setup_lines.append(f"embedding_cloud_setup: {cloud_status}")
            except Exception:
                logger.debug("Cloud embedding status check failed", exc_info=True)
        finally:
            conn.close()
    except sqlite3.Error as exc:
        backlog = {name: f"(unavailable: {exc})" for name in backlog}
    last, failures = command.incremental_embedding_state(db_path)
    last_text = "(never)" if last is None else (
        datetime.fromtimestamp(last[0], tz=timezone.utc).isoformat(timespec="seconds")
        + f" {last[1]}"
    )
    return [
        f"embedding_backlog_summaries: {backlog['summaries']}",
        f"embedding_backlog_chunks: {backlog['chunks']}",
        f"embedding_incremental_last_pass: {last_text}",
        f"embedding_incremental_failures: {failures}",
        *setup_lines,
    ]
