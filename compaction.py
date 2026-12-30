"""Leaf-compaction pipeline for the LCM engine (WS5 Seam 6).

The ``CompactionMixin`` holds the compaction gate + pipeline: ``should_compress``
/ ``should_compress_preflight`` (public), the leaf-candidate and chunk-selection
helpers, and the main ``compress`` entry point. These methods were lifted
verbatim out of ``LCMEngine`` and continue to run bound to the engine instance
(``self`` is the ``LCMEngine``), so they read and write the engine's runtime
state (``_ingest_cursor``, ``_store``, ``_dag``, ``_lifecycle``, status/telemetry
fields, per-turn caches) and call back into engine helpers (ingest,
reconciliation, placeholder-ledger, the summarize-with-rescue step, assembly,
lifecycle) through normal attribute lookup. ``LCMEngine`` mixes this in ahead of
``ContextEngine`` so the mixin's ``compress`` / ``should_compress`` /
``should_compress_preflight`` override the ContextEngine protocol defaults.
"""

from __future__ import annotations

import bisect
import copy
import json
import logging
import sqlite3
import sys
import time
from collections import Counter
from contextlib import contextmanager, nullcontext, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from decimal import Decimal
from functools import lru_cache, partial, wraps
from inspect import signature
from itertools import zip_longest
from threading import Lock, get_ident
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Literal, Optional

from .config import host_message_uid_mode, uid_recognition_enabled
from .dag import SummaryNode
from .config import ingest_ledger_mode
from .db_bootstrap import conversation_owns_stored_id, session_route_names_key
from .engine_registry import _UnloadedDatabaseMissingError
from .escalation import (
    _THRESHOLD_FULL_SWEEP_MIN_CALL_SECONDS,
    ForegroundBudget,
    SweepBudgetExhausted,
    UnattributedRescueRefused,
    _summary_call,
    larger_input_paused_until,
    pause_larger_input,
    work_of,
)
from .externalize import (
    _is_standalone_externalized_placeholder,
    extract_externalized_ref,
    has_embedded_externalized_placeholder,
    ingest_payload_writes,
    is_externalized_placeholder,
    payload_lookup_scope,
)
from .fresh_tail import tool_group_safe_end
from .host_uid import _STOPPED_TOOL_NOTICES, _uid_recognition_pass, _valid_uid
from .ingest_protection import redact_sensitive_value
from . import ingest_ledger, leaf_prep
from .stuck_window import ResetPass
from .lifecycle_state import (
    LifecycleBindingChangedError,
    LifecycleOtherWindowConflictError,
    LifecyclePublicationConflictError,
    provisional_publication_owners,
    select_unpublished_provisional_rows,
)
from .message_analysis import _is_codex_interim, _tool_call_id
from .message_content import _TEXT_PART_TYPES, _part_type, normalize_content_value, text_content_for_pattern_matching
from .reconcile import (
    _COMPACTION_COMMIT_PROOF_METADATA_PREFIX,
    _COMPACTION_COMMIT_PROOF_VERSION,
    _COMPACTION_COMMIT_PROOF_WIRE_VERSION,
    _PRESERVED_OBJECTIVE_CONTEXT_PREFIX,
    SessionRebound,
    _carrier_emission_key,
    _commit_proof_identity_digest,
    _emitted_user_replay_digest,
    _emission_identity,
    _finalize_emission_descriptors,
    _has_lossy_redacted_identity,
    _host_row_key,
    _project_emitted_occurrences,
    _proof_user_identity,
)
from .sanitize import _clean_active_assistant_message, _contains_sensitive_redaction
from .sqlite_util import PhaseSqlTrace, _is_sqlite_locked_error
from .store_complete import (_COVERED_ROWS, _MESSAGE_WEIGHT, _UID_COPY_SOURCES, _UID_DROP_INPUT, _CoverNoteWalk, _UidDropState,
                             _cover_note_prefix)
from .summary_prefix import COVER_NOTE_MODEL, COVER_NOTE_PREFIX, _LCM_SUMMARY_PART_HEADER_RE, summary_part_renderings
from .summary_stamps import (
    DateAudit,
    SenderOrigins,
    citation_dates_enabled,
    committed_stamp_times,
    merge_append_source_ids,
    message_stamps,
    origin_tags_enabled,
    record_summary_dates,
    stamped_leaf_cost,
    stamped_leaf_transcript_cap,
    summary_policy_context,
    warn_summary_annotation,
    with_coverage_line,
)
from .survival_fit import _RECOVERY_THRESHOLD_SHARE
from .tokens import count_message_tokens, count_messages_tokens, count_tokens

_UNPROVEN_FILTER_EXCLUSION = object()
_RETAINED_NOOP_REASON = "leaf would end before an unresolved retained occurrence"  # #581; #1162 names the row
_NO_LEAF_ASSEMBLY_SELECTION_ROOM = sys.maxsize

logger = logging.getLogger(__name__)
_strict_reset_attribution = ContextVar("_strict_reset_attribution", default=None)
_compaction_binding_check = ContextVar("_compaction_binding_check", default=(None, None))
_stamped_leaf_selection = ContextVar("_stamped_leaf_selection", default=(None, None))
_leaf_budget_scope = ContextVar("_leaf_budget_scope", default=(None, None))
_hidden_leaf_sizing = ContextVar("_hidden_leaf_sizing", default=None)

_THRESHOLD_FULL_SWEEP_MAX_PASSES = 12
_THRESHOLD_FULL_SWEEP_MAX_SECONDS = 120.0
_MAX_COVER_NOTES_PER_PASS = 8
_HIDDEN_LEAF_MAX_TOKENS = 80_000  # Upper target for a leaf made entirely of hidden rows.
_MAX_TAKEN_BACK_ROWS = 2_000  # #3802: how many stored rows that left the list a replayed run is read past
_LARGER_INPUT_PAUSE_LOCK = Lock()
_DEFAULT_SWEEP_TARGET_THRESHOLD_SHARE = 0.25
# Bound host row savings between the local count and four times that count.
_DEPTH_TOKEN_SCALE_MIN = 1.0
_DEPTH_TOKEN_SCALE_MAX = 4.0
_THRESHOLD_FULL_SWEEP_PARTIAL_STOP_REASONS = frozenset({
    "pass_budget_exhausted",
    "time_budget_exhausted",
    "soft_target_reached",
    "summary_route_unavailable",
    "summary_result_rejected",
    "leaf_summary_error",
    "condensation_error",
    "condensation_no_progress",
    "no_same_depth_condensation_group",
    "source_missing",
    "source_wrong_depth",
    "source_already_claimed",
})
# #3439: a pass that takes prepared merges only still reports that storing one failed.
_CACHED_MERGE_FAILURES = frozenset({
    "condensation_error", "source_missing", "source_wrong_depth", "source_already_claimed", "shutdown",
})


def _has_embedded_payload_marker(content):
    # Replay identity extracts the ref from the whole serialized content.
    replay_text = content if isinstance(content, str) else normalize_content_value(content)
    if not extract_externalized_ref(replay_text or ""):
        return False
    if isinstance(content, list) and len(content) == 1:
        content = content[0]
        if (isinstance(content, dict) and content.keys() <= {"type", "text", "cache_control"}
                and _part_type(content) in _TEXT_PART_TYPES):
            content = content.get("text")
    return not (isinstance(content, str) and _is_standalone_externalized_placeholder(content))


_PROGRESS_FIELDS = ("role", "content", "tool_call_id", "tool_calls")


def _progress_view(messages):
    """The fields a progress report compares; count_message_tokens reads only content and tool_calls from them."""
    try:
        return [{field: message.get(field) for field in _PROGRESS_FIELDS} for message in messages]
    except Exception:
        return None


def _made_progress(before, returned) -> bool:
    """#2863: true only when the returned list differs from the input by content and is smaller by the counter."""
    after = _progress_view(returned) if isinstance(returned, list) else None
    if before is None or after is None or after == before:
        return False
    try:
        return count_messages_tokens(after) < count_messages_tokens(before)
    except Exception:
        return False


@lru_cache(maxsize=1)
def _host_has_post_tool_reanchor() -> bool:
    """Hermes threads a new turn boundary back to request assembly through this parameter."""
    try:
        from agent.turn_preflight import compress_after_tool_results

        return "current_turn_user_idx" in signature(compress_after_tool_results).parameters
    except Exception:
        return False


def _reports_progress(operation):
    """#2863: the host arms its compaction-cleared re-check only when the engine reports progress
    (agent/conversation_compression.py 3b421578:4115-4117, 3420-3427); every exit reports, a raise as False. A call the
    one-owner guard refuses returns its own list and does not report on exit. Known limit: the flag is one per engine,
    so with overlapping calls on one engine it can be wrong once per overlap (one extra or one missing re-check, no data)."""
    @wraps(operation)
    def reporting(self, messages, *args, **kwargs):
        if not _host_has_post_tool_reanchor():
            return operation(self, messages, *args, **kwargs)
        refusals = self._compress_reentry_refusals
        if self._compress_owner in (None, get_ident()):  # another owner means this call is likely refused
            self._last_compression_made_progress = False
        before = _progress_view(messages)
        try:
            returned = operation(self, messages, *args, **kwargs)
        except BaseException:
            self._last_compression_made_progress = False
            raise
        if returned is not messages or self._compress_reentry_refusals == refusals:  # else refused
            self._last_compression_made_progress = _made_progress(before, returned)
        return returned
    return reporting


@dataclass
class _CompactionUidDropState(_UidDropState):
    adopt_before_stop: bool = False
    drop_stage_reached: bool = False


@dataclass
class _LeafBudgetCache:
    rows: dict = field(default_factory=dict)
    labels: dict = field(default_factory=dict)
    quotes: dict = field(default_factory=dict)
    selection: dict = field(default_factory=dict)
    ancestry: dict = field(default_factory=dict)
    merge_bases: dict[int, int] = field(default_factory=dict)
    merge_checked: set[int] = field(default_factory=set)
    focus_topic: str | None = None
    frontier: int = 0
    failed: bool = False


@dataclass
class _CompressionState:
    """Per-invocation phase results; engine-owned state stays on the engine."""

    boundary_cleanup_only_requested: bool = False
    below_threshold_cleanup_only_requested: bool = False
    automatic_preflight_requested: bool = False
    hold_fit_only_requested: bool = False
    host_messages: List[Dict[str, Any]] = field(default_factory=list)
    _compress_started: float = 0.0
    observed_prompt_tokens: Optional[int] = None
    force_overflow: bool = False
    forced: bool = False
    typed_on_prepared: bool = False
    typed_with_prep: bool = False  # a typed /compress without a topic, with both preparations and a depth target
    recovery_assembly_cap: Optional[int] = None
    working_messages: List[Dict[str, Any]] = field(default_factory=list)
    replayed_head_parts: List[Dict[str, Any]] = field(default_factory=list)
    synthesized_head_ids: set[int] = field(default_factory=set)
    ingest_cleanup_changed_active_context: bool = False
    fit_would_strand: bool = False
    anchor_source_messages: List[Dict[str, Any]] = field(default_factory=list)
    window_reset_input: tuple = ()
    window_reset: ResetPass | None = None
    replay_messages: List[Dict[str, Any]] = field(default_factory=list)  # #2819: the full post-ingest view
    pressure_messages: List[Dict[str, Any]] = field(default_factory=list)
    estimated_active_tokens: int = 0
    threshold_full_sweep_active: bool = False
    budget: Optional[ForegroundBudget] = None
    sweep_deadline: float = 0.0
    deadline_eligible: bool = False  # #2924: an automatic pre-API pass may yield at the ingest deadline
    walk_before: tuple = (0.0, 0)  # #2924: restart-walk seconds and reruns before this pass's ingest
    sweep_target_tokens: int = 0
    room_tokens: int = 0
    prompt_overhead: int = 0
    sweep_summary_prefix_before: int = 0
    started_oversized: bool = False
    depth_target_tokens: int = 0
    prepared_depth_only: bool = False
    prepared_since_pass: bool = False
    depth_load_addend: int = 0
    depth_token_scale: float = 1.0
    stub_first_fallback: Callable[[], Optional[List[Dict[str, Any]]]] | None = None
    critical_budget_pressure: bool = False
    deferred_maintenance_active: bool = False
    max_leaf_passes: int = 0
    pre_leaf_condensation_passes: int = 0
    pre_leaf_cached_condensation_passes: int = 0
    pre_leaf_condensation_reason: str = ""
    dropped_replayed_scaffold_messages: bool = False
    skipped_unprojected_summary_head: bool = False
    head_in_order: bool = False  # #3548: the leaf loop chose again, without a late row for the first message's text
    covered_replies: frozenset = frozenset()  # #1162: a reply that Hermes put back behind the block that covers it, by id()
    late_messages: frozenset = frozenset()  # #1162: that choice left these out too, by id() (not with host ids "on")
    resumed_prefix: bool = False
    resumed_ahead: int = 0
    noop_reason: str = ""
    sweep_stop_reason: str = ""
    sweep_raw_drained: bool = False
    no_call_only: bool = False
    sender_origins: SenderOrigins | None = None
    larger_leaf_tried: bool = False  # #3081: this pass asked for a larger leaf, or had no time left to ask
    refused_input: Optional[tuple[List[Dict[str, Any]], List[Dict[str, Any]], bool]] = None

    leaf_passes: int = 0
    cover_notes_written: int = 0
    cover_note_boundary: int | None = None
    cover_note_declined_at: int | None = None
    pre_condensation_context: List[Dict[str, Any]] = field(default_factory=list)
    condensation_passes: int = 0
    post_drain_condensation_skipped: str = ""

    level3_leaves: int = 0
    promoted_leaves: int = 0
    refused_piece_end: int | None = None  # the pass makes one leaf here, even if it could stop
    slow_leaf: float = 0.0  # #3450: the usual time of one call, when two do not fit into this pass
    merge_waits: bool = False  # #3450: the merge left this pass to a leaf
    slow_merge_asked: bool = False  # #3450: a merge used time of this pass

    leaf_compacted_this_turn: bool = False
    prep_freed: int = 0
    prep_low_water: float = 0.0
    promoted_message_tokens: int = 0
    typed_passes: int = 0  # calls of a deferred maintenance pass, which can be more than one
    # The messages that each call would take without this rule, chosen before the first prepared leaf is used.
    typed_calls: Optional[List[List[Dict[str, Any]]]] = None
    typed_opened_sweep: bool = False
    typed_low_water: float = 0.0
    sweep_status_before: Any = None
    prep_stop_line: float = 0.0  # #3439: set once the pass ends on prepared work alone

    sweep_step_seconds: Dict[str, float] = field(default_factory=dict)
    preexisting_dependent_reply_records: list[dict[str, str]] = field(default_factory=list)
    unattributed_leaf_refused: bool = False

    focus_topic: Optional[str] = None
    prep_enabled: bool = False
    preparing_promotion: bool = False


# #3439: a merge that is due but not prepared waits for the background until the summaries are this many times their target.
_DUE_MERGE_WAITS_BELOW = 2
_FREE_EXIT_CHUNK_TOKENS = 24_000  # the free exit's room beside prepared pieces of any size (#3439)


def _should_condense_before_foreground(
    *, leaf_prep_enabled: bool, merge_prep_enabled: bool, sweep_active: bool,
    started_oversized: bool, still_oversized: bool,
) -> bool:
    """Reserve time for foreground prefix repair when the pass needs it."""
    return sweep_active and still_oversized and (
        not (leaf_prep_enabled and merge_prep_enabled) or started_oversized
    )


@dataclass
class _CoverNote:
    boundary: int
    anchored_input: list
    excluded: list
    copy_proofs: dict
    text: str
    source_tokens: int
    time_bounds: tuple
    ownership: tuple


@dataclass
class _LeafState:
    """Scratch for one leaf iteration; fields become valid in their owning phase."""

    fresh_tail_start: int = 0
    leading_anchor_count: int = 0
    publication_excluded_store_ids: List[int] = field(default_factory=list)
    filter_exclusion_proofs: Dict[int, Any] = field(default_factory=dict)
    can_be_stored: Any = None  # #3548: set for the second choice; asked before every call
    hidden_backlog: Any = False
    copy_lookup: List[Any] = field(default_factory=list)
    candidate_start: int = 0
    premapped_store_ids: Optional[Dict[int, int]] = None
    stamped_budget: int | None = None
    ordinary_budget: int | None = None

    summary_input_chunk: List[Dict[str, Any]] = field(default_factory=list)
    hidden_summary_budget: int | None = None
    cover_note: _CoverNote | None = None
    hidden_summary_route: str | None = None
    summary_order: Optional[Dict[int, int]] = None  # #2007: id(summary input row) -> store-order rank
    selected_raw_chunk: List[Dict[str, Any]] = field(default_factory=list)
    prepared: Any = None
    pending_escapes: list = field(default_factory=list)
    sources: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    anchor_claims: Dict[int, List[int]] = field(default_factory=dict)
    compacted_chunk: List[Dict[str, Any]] = field(default_factory=list)
    source_tokens: int = 0
    summary_text: str = ""
    level: int = 0
    rescue_attempts: int = 0
    date_audit: DateAudit | None = None

    summary_tokens: int = 0
    anchored_input: Any = None
    compacted_positions: List[int] = field(default_factory=list)
    source_lookup_chunk: List[Dict[str, Any]] = field(default_factory=list)
    source_store_ids: List[int] = field(default_factory=list)
    consumed_store_ids: List[int] = field(default_factory=list)
    selected_raw_len: int = 0
    remaining_messages: List[Dict[str, Any]] = field(default_factory=list)
    node: Optional[SummaryNode] = None
    published_frontier: int = 0
    expected_frontier: int = 0
    carried_ranges: List[tuple[str, int, int]] = field(default_factory=list)

    to_compact: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class _PreparedLeafProbe:
    """Local log evidence from one prepared-leaf input check."""

    consumption: tuple[list[int], list[int]] | None = None
    none_reason: str = ""
    walk_empty_reason: str = ""
    blocked_row: tuple | None = None
    excluded: int = 0
    hole: int | Literal["na"] | None = None


@dataclass
class _PreparedLeafRefusal:
    tried: list[tuple[int, str]] = field(default_factory=list)
    probe: _PreparedLeafProbe | None = None
    error: str | None = None

    @contextmanager
    def guard(self, *, report_failure: bool = False):
        """Protect capture and emission, reporting only if the chain is refused."""
        try:
            yield self.error is None
        except Exception as exc:
            self.error = type(exc).__name__
        if report_failure and self.error is not None:
            with suppress(Exception):
                logger.debug("LCM prepared leaf refusal detail unavailable: %s", self.error)


def _format_prepared_leaf_tried(tried: list[tuple[int, str]]) -> str:
    entries = [f"{k}:{reason}" for k, reason in tried[:16]]
    if len(tried) > 16:
        entries.append(f"+{len(tried) - 16}more")
    return ",".join(entries) or "na"


def select_oldest_leaf_chunk(
    candidate_raw: List[Dict[str, Any]],
    working_leaf_chunk_tokens: int,
    carrier_remainder: Optional[Callable[[Dict[str, Any]], Optional[str]]] = None,
) -> List[Dict[str, Any]]:
    def cost(msg):
        # #2901: charge a generated carrier at the row the summarizer reads.
        remainder = carrier_remainder(msg) if carrier_remainder is not None else None
        return count_message_tokens(msg if remainder is None else {**msg, "content": remainder})

    return select_leaf_by_cost(candidate_raw, working_leaf_chunk_tokens, cost)


def select_leaf_by_cost(candidate_raw, budget, row_cost):
    selected: list[Dict[str, Any]] = []
    used = 0
    for msg in candidate_raw:
        msg_tokens = row_cost(msg)
        if used + msg_tokens > budget and selected:
            break
        selected.append(msg)
        used += msg_tokens
    return list(candidate_raw[: tool_group_safe_end(candidate_raw, len(selected))])


# #3450: after so many passes a merge that waits is tried beside the leaf again, whatever the last one took.
_MERGE_RETRY_PASSES = 5

# The host kinds a refusal log line may print; any other value prints "other" (the field is host data).
_REFUSAL_LOG_DISPLAY_KINDS = frozenset({
    "internal_notification", "process_complete", "async_delegation_complete", "background_result", "steer",
    "failed_turn", "auto_continue", "model_switch", "personality_switch", "skill_invocation", "plugin_card",
    "compaction_summary", "content_refused", "hidden", "note", "synthesized",
})


class CompactionMixin:
    def _warn_unattributed_leaf(self, rows) -> None:
        # #1147 r1: share the warn-once refusal across admission, rescue and publication.
        frontier = self._store_complete_frontier()
        warning_key = (self._conversation_id, frontier)
        if warning_key not in self._unattributed_leaf_warned:
            self._unattributed_leaf_warned.add(warning_key)
            leaf_map = self._compress_run.store_ids_by_message_id or {}
            first_mapped = min((sid for sid in leaf_map.values() if sid > frontier), default="none")
            logger.warning(
                "LCM leaf chunk has no durable source above the frontier: frontier=%d rows=%d "
                "first_mapped_store_id=%s", frontier, len(rows), first_mapped,
            )

    def _maybe_reclassify_late_auxiliary_before_compaction_write(self) -> None:
        maybe_reclassify = getattr(
            self,
            "_maybe_reclassify_current_session_as_auxiliary_before_message_ingest",
            None,
        )
        if callable(maybe_reclassify):
            maybe_reclassify()

    @staticmethod
    def _turn_start_defer_ceiling_tokens(ceiling: float, context_length: int) -> Decimal:
        return Decimal(str(ceiling)) * context_length

    def _end_turn_start_defer_episode(self) -> None:
        # Reset sites also run on half-built engines (tests/test_frontier_state.py); only a gate hit sets the flag.
        if getattr(self, "_turn_start_defer_logged", False):
            with self._compaction_gate:
                self._turn_start_defer_logged = False

    def should_compress(self, prompt_tokens: int = None) -> bool:
        lease_fn = getattr(self, "_storage_lease", None)
        with (lease_fn() if callable(lease_fn) else nullcontext()):
            try:
                return self._should_compress_impl(prompt_tokens)
            except _UnloadedDatabaseMissingError:
                return False

    def _should_compress_impl(self, prompt_tokens: int = None) -> bool:
        if self._bypasses_lcm_context_management():
            if self._compression_boundary_cooldown_active():
                return False
            if prompt_tokens is not None:
                tokens = prompt_tokens
            else:
                auxiliary_session_id = self._thread_context_session_id()
                if auxiliary_session_id:
                    tokens = self._current_auxiliary_prompt_tokens(auxiliary_session_id)
                else:
                    tokens = self.last_prompt_tokens
            self._last_gate_tokens = int(tokens or 0)  # #651: the gate never reads another traffic class's value
            if self._should_force_overflow_recovery(observed_tokens=tokens):
                return True
            if self.threshold_tokens <= 0:
                return False
            return tokens >= self.threshold_tokens
        if self._compression_boundary_cooldown_active():
            self._end_turn_start_defer_episode()
            return False
        tokens = prompt_tokens if prompt_tokens is not None else self.last_prompt_tokens
        self._last_gate_tokens = int(tokens or 0)
        self._no_progress_observed_tokens = int(tokens or 0)
        if self._should_force_overflow_recovery(observed_tokens=tokens):
            self._end_turn_start_defer_episode()
            return True
        if self.threshold_tokens <= 0:
            self._end_turn_start_defer_episode()
            return False
        ceiling = self._config.turn_start_defer_ceiling
        if ceiling and self.context_length > 0:
            self._warn_turn_start_defer_ceiling()
            if tokens >= self.threshold_tokens and self._turn_start_defer_is_mid_turn():
                ceiling_tokens = self._turn_start_defer_ceiling_tokens(ceiling, self.context_length)
                if tokens < ceiling_tokens:
                    with self._compaction_gate:
                        # A turn that ended without a completion callback must not lend its logged flag to the next.
                        armed = self._turn_start_defer_mid_turn_id
                        same_turn = getattr(self, "_turn_start_defer_logged_turn_id", None) == armed
                        level = logging.DEBUG if self._turn_start_defer_logged and same_turn else logging.INFO
                        self._turn_start_defer_logged = True
                        self._turn_start_defer_logged_turn_id = armed
                        self._turn_start_deferred_checks += 1
                    try:
                        logger.log(
                            level, "LCM automatic compaction deferred: turn_start_defer_ceiling=%s phase=mid-turn "
                            "prompt_tokens=%d ceiling_tokens=%s",
                            ceiling, tokens, ceiling_tokens,
                        )
                    except Exception:
                        pass  # A diagnostic handler cannot change the gate result.
                    return False
        self._end_turn_start_defer_episode()
        return tokens >= self.threshold_tokens and not self._sweep_budget_hold_applies(tokens, managed_scope=True)

    def should_compress_preflight(self, messages):
        """Pre-flight check — also ingests messages into the store."""
        lease_fn = getattr(self, "_storage_lease", None)
        with (lease_fn() if callable(lease_fn) else nullcontext()):
            try:
                with self._fresh_tail_pressure_yield_invocation():
                    return self._should_compress_preflight_impl(messages)
            except _UnloadedDatabaseMissingError:
                return False

    def _should_compress_preflight_impl(self, messages):
        try:
            messages, host_view = self._canonical_host_view(messages)
        except Exception as exc:
            self._record_ingest_failure("preflight", exc)
            return self._should_force_overflow_recovery(observed_tokens=self.last_prompt_tokens)
        self._compaction_request.cleanup_only_due_to_boundary_cooldown = False
        self._compaction_request.below_threshold_cleanup_only = False
        self._compaction_request.automatic_request = False
        self._maybe_reclassify_late_auxiliary_before_compaction_write()
        if self._bypasses_lcm_context_management():
            # Bypassed traffic observes nothing about the pressured session's
            # tail: it must neither extend nor reset the blocked streak.
            self._pressure_yield_invocation_verdict = "neutral"
            self._remember_lcm_bypass_message_prefix(self._bypass_lcm_session_id(), messages)
            rough = count_messages_tokens(messages)
            self._last_gate_tokens = rough
            if self._compression_boundary_cooldown_active():
                return False
            if self._should_force_overflow_recovery(observed_tokens=rough, messages=messages):
                return True
            return self.threshold_tokens > 0 and rough >= self.threshold_tokens
        rough = count_messages_tokens(messages)
        self._last_gate_tokens = rough
        self._no_progress_observed_tokens = rough
        if self.threshold_tokens > 0 and rough < self.threshold_tokens:
            self._note_fresh_tail_pressure_relieved()
            self._clear_compaction_streaks_below_threshold()
        # #3774: the list is sized as the host sends it, and read as it is stored.
        try:
            rows, host_pairs = self._with_send_times_as_stored(messages, host_view.get("host_pairs", ()))
        except SessionRebound as exc:
            self._record_ingest_failure("preflight", exc)
            return False
        if rows is not messages:
            messages, host_view = rows, {"host_pairs": host_pairs}
        pre_ingest_placeholder_ambiguous_noop = False
        pre_ingest_noop_reason = ""
        pre_ingest_placeholder_cleanup_requested = False
        if (
            self.threshold_tokens > 0
            and rough >= self.threshold_tokens
            and not self._compiled_ignore_message_patterns
            and any(
                self._is_ignored_active_replay_placeholder(
                    msg,
                    text_content_for_pattern_matching(msg.get("content")) or "",
                )
                for msg in messages
            )
        ):
            # Yield-aware (observed_tokens): a persisted-placeholder session
            # whose only blocker is the fresh tail must not park in the
            # ambiguous-noop state while compress() would engage the pressure
            # yield and make progress.
            eligible, reason = self._leaf_compaction_candidate_status(
                messages,
                allow_partial_leaf=self._config.threshold_full_sweep_enabled,
                observed_tokens=rough,
            )
            pre_ingest_placeholder_cleanup_requested = bool(
                not eligible and self._pressure_yield_tail_token_limit > 0
            )
            pre_ingest_placeholder_ambiguous_noop = not eligible
            pre_ingest_noop_reason = reason
        replay_messages = None
        # A skipped/replaced ingest cannot reuse another call's classification.
        self._ingest_replay_redaction_changes = {}
        if self._session_id and messages:
            try:
                with self._attribution_span("preflight", len(messages)):
                    replay_messages = self._ingest_messages(messages, **host_view)
                self._prepare_retained_user_anchor(replay_messages)
                self._record_ingest_success()
            except Exception as e:
                # Fail closed for NORMAL threshold compaction: the store did not
                # accept this turn, so do not compact against a store missing the
                # latest messages - that could rebuild active context without
                # them. But still honor emergency overflow recovery, whose whole
                # job is to keep the prompt under the provider limit; it converges
                # via deterministic L3 truncation without needing the store write.
                self._record_ingest_failure("preflight", e)
                if self._should_force_overflow_recovery(observed_tokens=rough):
                    return True
                return False
        if replay_messages is not None and replay_messages != messages:
            replay_rough = count_messages_tokens(replay_messages)
            self._last_gate_tokens = max(rough, replay_rough)
            cleanup_requested = self._replay_diff_requests_ingest_cleanup(
                messages,
                replay_messages,
            )
            force_overflow_requested = self._should_force_overflow_recovery(
                observed_tokens=rough,
                messages=messages,
            ) or self._should_force_overflow_recovery(
                observed_tokens=replay_rough,
                messages=replay_messages,
            )
            if (
                cleanup_requested
                and not force_overflow_requested
                and max(rough, replay_rough) < self.threshold_tokens
                and not self._replay_diff_requests_ingest_cleanup(
                    messages, replay_messages, include_size_only=False,
                )
            ):
                # Ingest made the size reduction durable; independent real
                # maintenance triggers below must still get their normal vote.
                logger.debug("LCM preflight: deferred_size_only_cleanup")
                cleanup_requested = False
            if cleanup_requested:
                if (
                    not force_overflow_requested
                    and self._compression_boundary_cooldown_active()
                ):
                    self._compaction_request.cleanup_only_due_to_boundary_cooldown = True
                if not force_overflow_requested and max(rough, replay_rough) < self.threshold_tokens:
                    return self._mark_below_threshold_maintenance()
                return self._mark_preflight_compression_requested()
            if force_overflow_requested:
                return self._mark_preflight_compression_requested()
            # A boundary skip cools down summary-producing leaf/condensation
            # work. It must not prevent the host from adopting a replay cleanup
            # that ingest has already made durable (for example a live tool
            # result stub); those returns above are deterministic and add no
            # summarizer spend.
            if self._compression_boundary_cooldown_active():
                return False
            if (
                self.threshold_tokens > 0
                and max(rough, replay_rough) >= self.threshold_tokens
                and self._sweep_budget_hold_applies(max(rough, replay_rough, self.last_prompt_tokens or 0))
            ):
                return False
            if pre_ingest_placeholder_cleanup_requested:
                return self._mark_preflight_compression_requested(
                    depends_on_pressure_yield=True,
                )
            if pre_ingest_placeholder_ambiguous_noop:
                self._last_compression_status = "noop"
                self._last_compression_noop_reason = pre_ingest_noop_reason
                logger.info("LCM preflight compression no-op: %s", pre_ingest_noop_reason)
                return False
            eligible, reason = self._leaf_compaction_candidate_status(
                replay_messages,
                allow_partial_leaf=bool(
                    self._config.threshold_full_sweep_enabled
                    and self.threshold_tokens > 0
                    and replay_rough >= self.threshold_tokens
                ),
                observed_tokens=replay_rough,
            )
            if eligible:
                if self.threshold_tokens > 0 and replay_rough >= self.threshold_tokens:
                    return self._mark_preflight_compression_requested(
                        depends_on_pressure_yield=self._pressure_yield_preflight_candidate,
                    )
                self._refresh_raw_backlog_debt(
                    replay_messages,
                    observed_tokens=replay_rough,
                )
                if self._critical_budget_pressure_reached(
                    observed_tokens=replay_rough,
                    messages=replay_messages,
                ):
                    return self._mark_below_threshold_maintenance(
                        depends_on_pressure_yield=self._pressure_yield_preflight_candidate,
                    )
                return False
            if self._has_ignored_backlog_outside_fresh_tail(replay_messages):
                if max(rough, replay_rough) < self.threshold_tokens:
                    return self._mark_below_threshold_maintenance()
                return self._mark_preflight_compression_requested()
            if self.threshold_tokens > 0 and replay_rough >= self.threshold_tokens:
                if self._should_run_deferred_maintenance(replay_messages, observed_tokens=replay_rough):
                    return self._mark_preflight_compression_requested()
                self._last_compression_status = "noop"
                self._last_compression_noop_reason = reason
                logger.info("LCM preflight compression no-op: %s", reason)
                return False
            self._refresh_raw_backlog_debt(replay_messages, observed_tokens=replay_rough)
            # A disabled critical-pressure ratio intentionally leaves this debt
            # deferred until threshold, overflow, cleanup, ignored-backlog, or
            # another explicit required trigger makes preflight synchronous.
            if self._critical_budget_pressure_reached(
                observed_tokens=replay_rough,
                messages=replay_messages,
            ) and self._should_run_deferred_maintenance(
                replay_messages,
                observed_tokens=replay_rough,
            ):
                return self._mark_below_threshold_maintenance()
            return False
        if self._compression_boundary_cooldown_active():
            return False
        if self._should_force_overflow_recovery(observed_tokens=rough):
            return self._mark_preflight_compression_requested()
        if self.threshold_tokens > 0 and rough >= self.threshold_tokens:
            if self._sweep_budget_hold_applies(max(rough, self.last_prompt_tokens or 0)):
                return False
            if pre_ingest_placeholder_cleanup_requested:
                return self._mark_preflight_compression_requested(
                    depends_on_pressure_yield=True,
                )
            if pre_ingest_placeholder_ambiguous_noop:
                self._last_compression_status = "noop"
                self._last_compression_noop_reason = pre_ingest_noop_reason
                logger.info("LCM preflight compression no-op: %s", pre_ingest_noop_reason)
                return False
            eligible, reason = self._leaf_compaction_candidate_status(
                messages,
                allow_partial_leaf=self._config.threshold_full_sweep_enabled,
                observed_tokens=rough,
            )
            if eligible:
                return self._mark_preflight_compression_requested(
                    depends_on_pressure_yield=self._pressure_yield_preflight_candidate,
                )
            if self._has_ignored_backlog_outside_fresh_tail(messages):
                return self._mark_preflight_compression_requested()
            if self._should_run_deferred_maintenance(messages, observed_tokens=rough):
                return self._mark_preflight_compression_requested()
            self._last_compression_status = "noop"
            self._last_compression_noop_reason = reason
            logger.info("LCM preflight compression no-op: %s", reason)
            return False
        self._refresh_raw_backlog_debt(messages, observed_tokens=rough)
        # With critical pressure disabled, routine debt remains recorded until
        # another required preflight trigger is reached.
        if self._critical_budget_pressure_reached(
            observed_tokens=rough,
            messages=messages,
        ) and self._should_run_deferred_maintenance(
            messages,
            observed_tokens=rough,
        ):
            return self._mark_below_threshold_maintenance()
        return False

    def _mark_below_threshold_maintenance(self, **kwargs: Any) -> bool:
        """#651: a request below the host threshold is maintenance; the automatic compress() it asks for is
        cleanup-only (compress() rechecks its own tokens against the threshold)."""
        self._compaction_request.below_threshold_cleanup_only = self.threshold_tokens > 0
        return self._mark_preflight_compression_requested(**kwargs)

    def _replay_diff_requests_ingest_cleanup(
        self,
        original_messages: List[Dict[str, Any]],
        replay_messages: List[Dict[str, Any]],
        *,
        include_size_only: bool = True,
    ) -> bool:
        """Match cleanup classes; exclude payload-size classes to detect mandatory adoption."""
        if len(original_messages) != len(replay_messages):
            return True
        for idx, (original_msg, replay_msg) in enumerate(zip(original_messages, replay_messages)):
            original_text = text_content_for_pattern_matching(original_msg.get("content")) or ""
            replay_text = text_content_for_pattern_matching(replay_msg.get("content")) or ""
            if original_text != replay_text:
                if replay_text.startswith("[Externalized LCM ingest payload: assistant output quarantined;"):
                    return True
                if replay_text.startswith(("[Externalized LCM ingest payload:",
                                           "[Externalized payload: kind=raw_payload;",
                                           "[Externalized tool output:")):
                    if include_size_only or getattr(self, "_ingest_replay_redaction_changes", {}).get(idx) is not False:
                        return True
                if replay_text.startswith("[LCM active replay placeholder: assistant output quarantined;"):
                    return True
                if replay_text.startswith("[LCM active replay placeholder: message ignored;"):
                    return True
                if "[LCM sensitive redaction:" in replay_text:
                    return True
            if original_msg.get("content") != replay_msg.get("content") and _contains_sensitive_redaction(
                replay_msg.get("content")
            ):
                return True
            if original_msg.get("tool_calls") != replay_msg.get("tool_calls") and _contains_sensitive_redaction(
                replay_msg.get("tool_calls")
            ):
                return True
        return False

    def _has_ignored_backlog_outside_fresh_tail(self, messages: List[Dict[str, Any]]) -> bool:
        if not self._compiled_ignore_message_patterns or not messages:
            return False
        fresh_tail_start = self._fresh_tail_start(messages)
        leading_anchor_count = self._leading_anchor_count(messages)
        if fresh_tail_start <= leading_anchor_count:
            return False
        store_id_scope = self._compress_run.preserve_store_ids()
        occurrences, v4 = self._replay_occurrences(messages)  # the complete list, sliced (A2, F5)
        self._compress_run.store_ids_by_message_id = self._get_store_id_map_for_messages(
            messages[leading_anchor_count:fresh_tail_start],
            occurrences[leading_anchor_count:fresh_tail_start] if v4 else None,
        )
        with store_id_scope:
            return any(
                self._matches_ignore_message_patterns(msg)
                or self._mapped_stored_row_matches_ignore_message_patterns(msg)
                for msg in messages[leading_anchor_count:fresh_tail_start]
            )

    def _leaf_compaction_candidate_status(
        self,
        messages: List[Dict[str, Any]],
        *,
        force_overflow: bool = False,
        allow_partial_leaf: bool = False,
        observed_tokens: Optional[int] = None,
    ) -> tuple[bool, str]:
        """Return whether a normal leaf compaction pass can actually run.

        The host asks ``should_compress_preflight`` before it emits user-visible
        compression status. A session can be over the global context threshold
        while all pressure sits in the protected fresh tail, or while the raw
        backlog outside that tail is still smaller than the configured leaf
        chunk. In that case ``compress()`` would immediately no-op, so preflight
        should not advertise a compaction attempt yet.

        When ``observed_tokens`` reports host-observed over-threshold pressure
        and the protected tail itself is why no pass can run, the fresh-tail
        pressure yield re-resolves the tail with a derived token bound and the
        check runs once more (see ``_maybe_engage_fresh_tail_pressure_yield``;
        the yield arms only once that pressure is sustained).
        """
        eligible, reason, filtered_eligible_tokens = self._leaf_compaction_candidate_status_once(
            messages,
            force_overflow=force_overflow,
            allow_partial_leaf=allow_partial_leaf,
        )
        if eligible:
            return eligible, reason
        if reason in (
            "no eligible raw backlog outside fresh tail",
            "raw backlog outside fresh tail is below leaf chunk threshold",
        ) and self._maybe_engage_fresh_tail_pressure_yield(
            messages,
            observed_tokens,
            eligible_tokens=filtered_eligible_tokens,
        ):
            eligible, reason, _ = self._leaf_compaction_candidate_status_once(
                messages,
                force_overflow=force_overflow,
                allow_partial_leaf=allow_partial_leaf,
            )
            if eligible:
                self._pressure_yield_preflight_candidate = True
        return eligible, reason

    def _leaf_compaction_candidate_status_once(
        self,
        messages: List[Dict[str, Any]],
        *,
        force_overflow: bool = False,
        allow_partial_leaf: bool = False,
    ) -> tuple[bool, str, int]:
        """Single candidate-status pass.

        Returns ``(eligible, reason, eligible_tokens)`` where
        ``eligible_tokens`` is the token count of the FILTERED raw backlog
        outside the resolved tail — the same view ``compress()`` operates on —
        so the pressure-yield gate judges tail blockage from the numbers the
        compaction pass would actually see.
        """
        replayed_head_parts, carrier_sources, recovered_sources = [], {}, []
        messages = self._without_known_head_copies(
            messages, resolve_uids=True, rebuilt_heads=replayed_head_parts,
            carrier_sources=carrier_sources, recovered_sources=recovered_sources,
        )
        if not messages:
            return False, "empty message list", 0
        fresh_tail_start = self._fresh_tail_start(messages)
        leading_anchor_count = self._leading_anchor_count(messages)
        if fresh_tail_start <= leading_anchor_count:
            return False, "no eligible raw backlog outside fresh tail", 0

        candidate_start = leading_anchor_count
        if carrier_sources:
            # Compress skips only the leading scaffold before selecting a leaf.
            head_ids = {id(head) for head in replayed_head_parts}
            while candidate_start < fresh_tail_start:
                row = messages[candidate_start]
                if id(row) not in head_ids and not self._is_regenerated_context_message(row):
                    break
                candidate_start += 1
        candidate_indexes = list(range(candidate_start, fresh_tail_start))
        if carrier_sources:
            # The carrier proves whose text to replay, but that predecessor row
            # can enter a leaf only through the usual raw store lineage.
            restored_ids = {id(row) for _, row in recovered_sources}
            addresses = {
                (source["store_id"], source["session_id"]): source["content"] for source in carrier_sources.values()
            }
            needs_lineage = {
                i for i in candidate_indexes if id(messages[i]) in restored_ids
                or (type(messages[i].get("store_id")) is int and isinstance(messages[i].get("session_id"), str)
                    and addresses.get((messages[i]["store_id"], messages[i]["session_id"])) ==
                    (normalize_content_value(messages[i].get("content")) or ""))
            }
            if needs_lineage:
                mapped = self._get_store_id_map_for_messages([messages[i] for i in candidate_indexes])
                candidate_indexes = [i for i in candidate_indexes if i not in needs_lineage or id(messages[i]) in mapped]
        candidate_raw = [messages[i] for i in candidate_indexes]
        if not candidate_raw:
            return False, "no eligible raw backlog outside fresh tail", 0
        generated_placeholder_hashes = self._load_generated_ignored_placeholder_hashes()
        if self._compiled_ignore_message_patterns or generated_placeholder_hashes:
            store_id_scope = self._compress_run.preserve_store_ids()
            occurrences, v4 = self._replay_occurrences(messages)  # the complete list, sliced (A2, F5)
            self._compress_run.store_ids_by_message_id = self._get_store_id_map_for_messages(
                candidate_raw, [occurrences[i] for i in candidate_indexes] if v4 else None,
            )
            with store_id_scope:
                filtered_candidate_raw: list[Dict[str, Any]] = []
                for msg in candidate_raw:
                    content_text = text_content_for_pattern_matching(msg.get("content")) or ""
                    volatile_digest = self._active_replay_placeholder_digest(content_text)
                    generated_volatile_placeholder = (
                        self._is_volatile_ignored_quarantine_placeholder(msg, content_text)
                        and volatile_digest is not None
                        and volatile_digest in generated_placeholder_hashes
                    )
                    if (
                        self._matches_ignore_message_patterns(msg)
                        or self._mapped_stored_row_matches_ignore_message_patterns(msg)
                        or self._is_ignored_active_replay_placeholder(msg, content_text)
                        or generated_volatile_placeholder
                    ):
                        continue
                    filtered_candidate_raw.append(msg)
            candidate_raw = filtered_candidate_raw
            if not candidate_raw:
                return False, "no eligible raw backlog outside fresh tail", 0

        if force_overflow:
            return True, "forced overflow recovery", 0

        raw_tokens_outside_tail = count_messages_tokens(candidate_raw)
        if allow_partial_leaf:
            return True, "eligible partial threshold-sweep leaf", raw_tokens_outside_tail
        if self._config.dynamic_leaf_chunk_enabled:
            working_leaf_chunk_tokens = self._working_leaf_chunk_tokens(raw_tokens_outside_tail)
        else:
            working_leaf_chunk_tokens = self._foreground_leaf_minimum(self._config.leaf_chunk_tokens)
            ctx_cap = self._context_aware_leaf_cap()
            if ctx_cap is not None and working_leaf_chunk_tokens > ctx_cap:
                working_leaf_chunk_tokens = ctx_cap
        if (
            raw_tokens_outside_tail < working_leaf_chunk_tokens
            and self._pressure_yield_tail_token_limit <= 0
        ):
            return (
                False,
                "raw backlog outside fresh tail is below leaf chunk threshold",
                raw_tokens_outside_tail,
            )
        return True, "eligible raw backlog outside fresh tail", raw_tokens_outside_tail

    def _foreground_leaf_minimum(self, minimum: int) -> int:
        # The worker's piece size must not block a smaller follow-up pass, including its preflight.
        if (not self._config.dynamic_leaf_chunk_enabled and self._config.leaf_chunk_tokens == 40_000
                and self._config.config_sources.get("leaf_chunk_tokens", "default") == "default"):
            return min(minimum, _FREE_EXIT_CHUNK_TOKENS)
        return minimum

    def _context_aware_leaf_cap(self) -> int | None:
        """Return a context-proportional cap for leaf chunk sizing.

        When context_length is known and large enough to matter (> 50K),
        leaf chunks should never exceed ~40% of the model window —
        otherwise the fresh tail alone can consume the entire context
        and compression becomes impossible.
        Returns None when context_length is unknown or too small to
        warrant clamping (test fixtures, tiny models).
        """
        ctx = getattr(self, "context_length", 0) or 0
        if ctx < 50_000:
            return None
        return max(1, int(ctx * 0.4))

    def _working_leaf_chunk_tokens(self, raw_tokens_outside_tail: int) -> int:
        base = max(1, self._config.leaf_chunk_tokens)
        ctx_cap = self._context_aware_leaf_cap()
        if (ctx_cap is not None and getattr(self._config, "summary_input_stamps", False)
                and self._stamp_budget_enabled()):
            cache = self._active_leaf_budget_cache()
            ctx_cap = stamped_leaf_transcript_cap(
                self._config, ctx_cap, focus_topic=cache.focus_topic if cache is not None else None,
            )
        if ctx_cap is not None and base > ctx_cap:
            base = ctx_cap
        if not self._config.dynamic_leaf_chunk_enabled:
            return base
        ceiling = max(base, self._config.dynamic_leaf_chunk_max)
        if ctx_cap is not None and ceiling > ctx_cap:
            ceiling = ctx_cap
        working = base
        while working < ceiling and raw_tokens_outside_tail > working * 2:
            working = min(ceiling, working * 2)
        return working

    def _select_oldest_leaf_chunk(
        self,
        candidate_raw: List[Dict[str, Any]],
        working_leaf_chunk_tokens: int,
    ) -> List[Dict[str, Any]]:
        if self._stamp_budget_enabled():
            owner, cost = _stamped_leaf_selection.get()
            if owner is not self:
                cost = self._stamped_selection_cost(candidate_raw)
            if cost is not None:
                return select_leaf_by_cost(candidate_raw, working_leaf_chunk_tokens, cost)
        return select_oldest_leaf_chunk(candidate_raw, working_leaf_chunk_tokens, self._generated_context_carrier_remainder)

    def _active_leaf_budget_cache(self):
        owner, cache = _leaf_budget_scope.get()
        return cache if owner is self else None

    def _stamp_budget_enabled(self):
        if not getattr(self._config, "summary_input_stamps", False):
            return False
        cache = self._active_leaf_budget_cache()
        return cache is None or not cache.failed

    def _stamped_selection_cost(self, messages):
        full_map = self._compress_run.store_ids_by_message_id or {}
        direct = {id(message): full_map.get(id(message)) for message in messages}
        return self._stamped_budget_cost(direct, selection=True)

    def _stamped_budget_cost(self, direct, claims=None, *, selection=False):
        cache = self._active_leaf_budget_cache()
        if cache is not None and cache.failed:
            return None
        charges = cache.selection if selection and cache is not None else {}
        try:
            groups = self._leaf_source_groups(direct, claims or {})
            pending = {identity: ids for identity, ids in groups.items() if (identity, ids) not in charges}
            stamps = {}
            if pending:
                stamps = message_stamps(
                    self._store.connection, pending,
                    **({"row_cache": cache.rows, "include_sender": origin_tags_enabled(self._config)} if cache else {}),
                )
        except Exception as exc:
            warn_summary_annotation("selected leaf stamps", exc)
            if cache is not None:
                cache.failed = True
            return None
        cost = stamped_leaf_cost(self._config, stamps, reserve_user_tag=True,
                                 label_charges=cache.labels if cache else None,
                                 quote_charges=cache.quotes if cache else None)
        if not selection:
            return cost

        def charge(message):
            key = (id(message), groups[id(message)])
            if key not in charges:
                remainder = self._generated_context_carrier_remainder(message)
                charged = None if remainder is None else {**message, "content": remainder}
                # Retain the object so its id cannot be reused during the pass.
                tokens = cost(message, charged)
                charges[key] = (message, tokens)
                return tokens
            return charges[key][1]

        return charge

    def _stop_pass_for_shutdown(self) -> None:
        """#2101: a pass that stops for shutdown leaves the state of an identity no-op."""
        self._compress_occurrences = None
        self._last_compression_status = "noop"
        self._last_compression_noop_reason = "engine shutting down"
        self._ingest_cursor_needs_reconcile = True  # the pass may have moved the cursor for a result it drops

    def _compress_binding_changed(self) -> bool:
        engine, changed = _compaction_binding_check.get()
        return engine is self and changed()

    def _claim_compress_owner(self, caller: int) -> bool:
        """Claim under the compaction gate, preserving same-thread nesting."""
        if self._compress_owner not in (None, caller):
            self._compress_reentry_refusals += 1
            logger.info("LCM compression skipped: another pass owns this engine")
            return False
        self._compress_owner = caller
        self._compress_owner_depth += 1
        return True

    def _release_compress_owner(self) -> None:
        """Release one claim under the compaction gate."""
        self._compress_owner_depth -= 1
        if not self._compress_owner_depth:
            self._compress_owner = None

    @_reports_progress
    def compress(self, messages: List[Dict[str, Any]],
                 current_tokens: int = None,
                 focus_topic: Optional[str] = None,
                 force: bool = False,
                 bypass_cooldown: bool = False, *, host_pairs=(), caller_messages=None, _lcm_admission=None) -> List[Dict[str, Any]]:
        """Run compaction and leave a terminal public status on every failure. ``bypass_cooldown`` is the
        host's mark of a recovery attempt (#608): the returned list fits under the compaction threshold."""
        if (
            getattr(self._thread_context, "storage_lease_depth", 0) == 0
            and self._pending_host_session_id
            and not self._session_id
            and not self._bypasses_lcm_context_management()
        ):
            if reason := self._bind_cold_compress_session():
                self._last_compression_status = "noop"
                self._last_compression_noop_reason = reason
                logger.info('LCM compaction stop: reason=noop leaves=0 progress=none refused="%s"', reason)
                return messages
        caller = get_ident()
        # Bypass detection can inspect the auxiliary registry. Keep it outside the compaction gate.
        owned = not self._bypasses_lcm_context_management()
        with self._compaction_gate:
            if self._compaction_closing or (owned and not self._claim_compress_owner(caller)):
                return messages
            if owned and not (getattr(self, "_compress_refusal", None) or {}).get("refused"):
                self._compress_refusal = None
            self._compaction_inflight += 1
        try:
            self._maybe_reclassify_late_auxiliary_before_compaction_write()
            with self._bypass_compression_binding() as bypassed:
                if _lcm_admission is not None:
                    _lcm_admission.append(bypassed)
                if not bypassed:
                    if not owned:  # A bypass may have ended while the call was preparing.
                        with self._compaction_gate:
                            owned = self._claim_compress_owner(caller)
                            if not owned:
                                return messages
                    self._pending_after_pass_prompt = None
                    # Clear at foreground pass entry so even an early exit drops deferral for the host's overflow recheck.
                    self._turn_start_defer_mid_turn_id = None
                    self._end_turn_start_defer_episode()
                caller_messages = messages
                try:
                    messages, host_view = self._canonical_host_view(caller_messages)
                except Exception as exc:
                    self._last_compression_status = "error"
                    self._record_ingest_failure("compress", exc)
                    return caller_messages
                # Generated pairs match the copy made here and take precedence.
                host_pairs = host_view.get("host_pairs", host_pairs)
                if self._compaction_is_closing():
                    return messages
                if bypassed:
                    if owned:  # First-ingest reclassification found a late auxiliary caller.
                        with self._compaction_gate:
                            self._release_compress_owner()
                            owned = False
                    handle = self._emission_handle
                    if handle is not None and handle.session_id == self._bypass_lcm_session_id():
                        self._emission_handle = None
                    # #1931: store a delegated child's rows before the host rewrites its view.
                    return self._compress_delegate_child_bypassed(messages, current_tokens, focus_topic, force)
            # #3774: the rows are read as they are stored, and sized and handed back as the host shows them.
            budget, old_proof = self._new_foreground_budget(), self._compress_commit_proof  # #605 K1: the clock starts here
            try:
                rows, host_pairs = self._with_send_times_as_stored(messages, host_pairs, budget)
            except SessionRebound:
                return caller_messages
            result = self._compress_owned(rows, current_tokens, focus_topic, force, bypass_cooldown, budget,
                                          host_pairs=host_pairs, caller_messages=caller_messages)
            if rows is messages or result is caller_messages:
                return result
            if (proof := self._compress_commit_proof) is not None and proof is not old_proof:
                proof["input_read"] = {index: (message["content"], row["content"])
                                       for index, (message, row) in enumerate(zip(messages, rows)) if row is not message}
            return messages if result is rows else budget.as_shown(result)
        finally:
            # Keep the store open and the owner held through the pass's finalizers.
            with self._compaction_gate:
                if owned:
                    self._release_compress_owner()
                self._compaction_inflight -= 1
                self._compaction_gate.notify_all()

    def _recovery_store_mark(self):
        try:
            return self._commit_proof_last_store_id()
        except sqlite3.Error:
            return None

    def _recovery_attempt(self, messages, bypass_cooldown):
        previous = getattr(self, "_recovery_streak", None)
        same_conversation = previous and previous[0] == self._conversation_id
        if not self._session_id or not (bypass_cooldown or same_conversation):
            return None, None
        mark = self._recovery_store_mark()
        if same_conversation and mark is not None and mark == previous[1] and len(messages) <= previous[2]:
            return previous[3] + 1, mark
        return (1 if bypass_cooldown else None), mark

    @_uid_recognition_pass
    def _compress_owned(self, messages, current_tokens, focus_topic, force, bypass_cooldown, budget, *,
                        host_pairs, caller_messages):
        handle = self._emission_handle
        if handle is not None and handle.session_id == self._session_id:
            self._emission_handle = None
        # The session reset epoch also detects a reset or a rebind back to the same IDs.
        binding = (self._session_id, self._conversation_id, self._pressure_yield_reset_epoch)

        def binding_changed():
            return binding != (self._session_id, self._conversation_id, self._pressure_yield_reset_epoch)

        self._last_compress_leaves = None
        self._last_hidden_backlog = None
        self._compress_escaped = []
        self._compress_forced_overflow = False
        self._recovery_floor_shortfall = False
        self._last_compression_noop_reason = ""  # #1162: a fit's cause belongs to this pass
        _summary_call.error = None  # the thread-local summary failure must not outlive its pass
        self._foreground_budget = budget
        thread_context = getattr(self, "_thread_context", None)  # D5: per thread; the engine is shared with live children
        outer_refusal = getattr(thread_context, "compress_refusal", None)
        refusal = None
        if thread_context is not None:
            thread_context.foreground_budget = budget
        returned = None
        attempt, mark = None, None
        exit_capture = None
        # #2344: the pass maps id() of its own working copies to store ids; those copies die with the pass, so the
        # map must too, or a later ingest can match a reused address and store a carried ignored placeholder.
        store_id_scope = self._compress_run.preserve_store_ids()
        store_id_scope.__enter__()
        uid_binding = self._uid_recognition_binding() if uid_recognition_enabled(self) else None
        binding_scope = _compaction_binding_check.set((self, binding_changed))
        uid_drop_scope = _UID_DROP_INPUT.set(
            _CompactionUidDropState(self, [], uid_binding) if uid_binding is not None else None
        )
        copy_sources_scope = _UID_COPY_SOURCES.set({} if uid_binding is not None else None)
        covered_rows_scope = _COVERED_ROWS.set({})
        leaf_budget_scope = None
        if getattr(self._config, "summary_input_stamps", False):
            leaf_budget_cache = _LeafBudgetCache()
            leaf_budget_cache.focus_topic = focus_topic
            leaf_budget_scope = _leaf_budget_scope.set((self, leaf_budget_cache))
        try:
            budget.pre_leaf = PhaseSqlTrace()  # #1127: timed until the first leaf call, or the stop before one
            budget.pre_leaf.install([(self._store, "_conn"), (self._store, "_write_lock"), (self._dag, "_conn"),
                                     (self._dag, "_db_lock"), (self._lifecycle, "_conn"), (self._lifecycle, "_lock")])
            self._pending_emission_candidates = []
            self._survival_fit_emission = None
            self._compress_occurrences = None
            self._survival_fit_reason = None
            self._no_progress_candidate = False
            self._no_progress_proof_complete = False
            self._stub_first_exit_now = self._last_stub_first_exit = None  # #671: the latest compaction only
            snapshot = getattr(self, "_compress_refusal", None)
            if snapshot and snapshot.get("refused"):
                # This pass will ingest too. Restore while the previous call still owns the proof.
                store = self._store
                with store._write_lock:
                    self._restore_refused_compaction(snapshot, store, deferred=True)
            self._compress_calls += 1  # #1116: a stub-first proof becomes durable only for the latest call
            refusal = self._snapshot_compression_input()
            thread_context.compress_refusal = refusal
            if bypass_cooldown:  # #651: a host recovery attempt is never cleanup-only maintenance
                self._compaction_request.below_threshold_cleanup_only = self._compaction_request.automatic_request = False
                # #684: nor held by a boundary cooldown.
                self._compaction_request.cleanup_only_due_to_boundary_cooldown = False
            elif (
                not force
                and (self._retained_stop_hold_active() or (
                    (hold := self._no_progress_hold) is not None
                    and (hold[1] != "no_progress" or not getattr(self, "_no_progress_hold_persisted", False))
                ))
                and self._no_progress_hold_blocks(
                    current_tokens if current_tokens is not None else count_messages_tokens(self._as_the_host_shows(messages)))
            ):
                # #677: an automatic call the #651 hold blocks (a caller that skipped the host gate) is held
                # maintenance; the survival ceiling and forced overflow are never blocked, so they summarise.
                self._compaction_request.below_threshold_cleanup_only = True
            # #618 item 3: at or over the survival ceiling a held automatic call runs no sweep, only the fit below
            # (forced overflow is decided in _compress_impl and still summarises).
            self._compaction_request.hold_fit_only_requested = bool(not force and not bypass_cooldown and self._hold_fit_only_applies(
                current_tokens if current_tokens is not None else count_messages_tokens(self._as_the_host_shows(messages))))
            with self._fresh_tail_pressure_yield_invocation(binding_changed):
                strict_scope = _strict_reset_attribution.set(None)
                try:
                    result = self._compress_impl(
                        messages,
                        current_tokens=current_tokens,
                        focus_topic=focus_topic,
                        force=force,
                        recovery_attempt=bypass_cooldown,
                        **({"host_pairs": host_pairs} if host_pairs else {}),
                    )
                    reset = getattr(budget, "window_reset", None)
                    if reset is not None and reset.masked and not (reset.published or reset.retry):
                        self._ingest_cursor = len(reset.view)
                        result = messages if reset.view == messages else self._sanitize_active_context_messages(reset.view)
                finally:
                    _strict_reset_attribution.reset(strict_scope)
                    reset = getattr(budget, "window_reset", None)
                    if reset is not None:
                        reset.finish()
            if uid_binding is None and binding_changed():  # #2851: main's place when the uid mode is not active
                return caller_messages
            if self._compaction_is_closing():
                self._stop_pass_for_shutdown()
                returned = messages
                return messages
            occurrences = self._compress_occurrences
            self._compress_occurrences = None
            scope = _UID_DROP_INPUT.get()
            guarded_restore = stubbed_guard_restore = None
            if scope is not None and scope.matches_binding():
                restore_trimmed = False
                if budget.leaves:
                    guarded = self._guard_uid_covered_drop(result)
                    restore_trimmed = scope.uid_trimmed and guarded is not result
                    if restore_trimmed:
                        guarded_restore = guarded
                    result = guarded
                    if binding_changed():
                        return caller_messages
                # The stub-first fallback assembles from pre-trim rows, as the ratio-0 immediate exit does.
                elif scope.uid_trimmed and result is not messages and not self._stub_first_exit_now:
                    restore_trimmed = True
                if restore_trimmed:
                    result = self._sanitize_active_context_messages(
                        scope.before,
                        insert_missing_tool_stubs=guarded_restore is not None or self._uid_restore_needs_tool_stubs(
                            scope, adopt_before_stop=False, occurrences=occurrences,
                        ),
                    )
                    if binding_changed():
                        return caller_messages
                    if guarded_restore is not None:
                        stubbed_guard_restore = result
                    if scope.matches_binding():
                        self._ingest_cursor = len(result)
                        self._compress_host_rows_consumed = 0
            if uid_binding is not None and binding_changed():  # #2851: under the uid mode, after its block above
                return caller_messages
            if (
                isinstance(result, list)
                and result is not messages
                and self._last_compression_status != "error"
                and len(result) == len(messages)
                and all(
                    self._compression_rows_equal(result_row, input_row)
                    for result_row, input_row in zip(result, messages)
                )
            ):
                result = messages
            if not force:
                attempt, mark = self._recovery_attempt(caller_messages, bypass_cooldown)
            reason = self._survival_fit_reason or str(self._last_compression_status or "unknown")
            def restore_escape_leaves(rows):
                if not binding_changed() and (omission := getattr(budget, "escape_omission", None)):
                    witnesses, render_escape_leaves = omission
                    # Check the host restoration in LCMEngine.compress as well as this fit.
                    if not self._escape_witnesses_remain(witnesses, self._keep_host_compress_rows(messages, rows)):
                        restored = render_escape_leaves()
                        if budget.leaves and (guarded := self._guard_uid_covered_drop(restored)) is not restored:
                            restored = self._sanitize_active_context_messages(scope.before) if scope.uid_trimmed else guarded
                        self._ingest_cursor = len(restored)
                        self._survival_fit_emission = None
                        return restored
                return None

            drop_steps = (not force and not bypass_cooldown
                          and self._count_pass_over_threshold(current_tokens, budget.leaves or budget.progress))

            def fit(candidate, **kwargs):
                return self._survival_fit(messages, candidate, current_tokens,
                    summary_failure=budget.summary_failure if not self._survival_fit_reason else "",
                    fit_cause=self._last_compression_noop_reason if not self._survival_fit_reason else "",
                    **self._survival_fit_args(messages, current_tokens, reason, bypass_cooldown or attempt is not None,
                                             attempt=attempt, drop_steps=drop_steps,
                                             automatic=not force and not self._compress_forced_overflow
                                             and self._last_compression_status != "error"), **kwargs)

            def refit_without_omission(rows):
                restored = restore_escape_leaves(rows)
                return fit(restored) if restored is not None else None

            before_survival_fit = result
            result = fit(result, **({"refit_without_omission": refit_without_omission}
                                   if getattr(budget, "escape_omission", None) else {}))
            if binding_changed():
                return caller_messages
            comparison = guarded_restore if guarded_restore is not None and result is stubbed_guard_restore else result
            hidden_only = (budget.leaves >= 1 and self._compress_host_rows_consumed == 0
                           and len(comparison) >= len(messages)
                           and count_messages_tokens(comparison) >= count_messages_tokens(messages))
            if hidden_only:
                # #904: published hidden leaves advance the frontier, not the host-visible list.
                budget.hidden_only = True
                sanitized = self._sanitize_active_context_messages(messages)
                result = messages if sanitized == messages else sanitized
                self._ingest_cursor = len(result)
                if not force and not bypass_cooldown and not self._compress_forced_overflow:
                    self._start_no_progress_hold("hidden_only")
            restore_no_progress_host_rows = (
                budget.leaves == 0 and not budget.progress and not force and not bypass_cooldown
                and not self._compress_forced_overflow and self._last_compression_status in {"sanitized", "noop"}
                and not self._stub_first_exit_now and result is before_survival_fit
                and getattr(self, "_compress_host_rows_consumed", 0) == 0
            )
            result = self._keep_host_compress_rows(messages, result, no_progress=restore_no_progress_host_rows)
            if restore_no_progress_host_rows:
                self._ingest_cursor = len(result)
            if not hidden_only and (restored := restore_escape_leaves(result)) is not None:
                result = self._keep_host_compress_rows(messages, fit(restored))
            # #2924 (T1-674): a deadline yield arms no hold; the host's next attempt resumes from committed ingest.
            pending_no_progress = (self._no_progress_candidate and not bypass_cooldown
                    and not getattr(budget, "deadline_yield", False)
                    and self._last_compression_status != "error" and len(result) >= len(messages)) and (
                    count_messages_tokens(result) >= count_messages_tokens(messages))
            if binding_changed():
                return caller_messages
            if self._compaction_is_closing():
                self._stop_pass_for_shutdown()
                returned = messages
                return messages
            exit_capture = self._record_compress_commit_proof(messages, result)
            if self._compress_commit_proof is None:  # #1000: no proof recorded the fit's carrier
                exit_capture = self._bind_survival_fit_emission(messages, result) or exit_capture
            self._host_uid_record_engine(result)
            self._host_uid_log_compaction_summary()
            logger.debug("LCM compaction emission descriptor count=%d",
                         len((self._compress_commit_proof or {}).get("emissions") or ()))
            self._rekey_host_rewrite_watch(messages, result, host_pairs=host_pairs)
            if pending_no_progress:
                # Persist only after the complete successful pass, including proof bookkeeping.
                self._start_no_progress_hold("objective_only" if self._objective_only_noop else "no_progress",
                                             persist=self._no_progress_proof_complete)
            try:
                if hidden_only:
                    hidden_rows_left = self._count_hidden_rows_left(
                        self._last_compacted_store_id, getattr(budget, "hidden_visible_ids", {}),
                        getattr(budget, "hidden_count_ownership", None),
                    )
                    logger.info("LCM hidden-only compaction kept host list unchanged: "
                                "leaves=%d hidden_rows=%d hidden_rows_left=%s",
                                budget.leaves, self._compress_hidden_rows_consumed,
                                "unknown" if hidden_rows_left is None else hidden_rows_left)
                if budget.leaves:
                    streaks, key = self.__dict__.setdefault("_hidden_only_streaks", {}), self._hold_conversation_key()
                    if hidden_only:
                        streaks[key] = {
                            "passes": streaks.get(key, {}).get("passes", 0) + 1,
                            # The last committed leaf already advanced this marker.
                            "frontier_store_id": self._last_compacted_store_id,
                            "leaves": budget.leaves,
                            "hidden_rows": self._compress_hidden_rows_consumed,
                            "hidden_rows_left": hidden_rows_left,
                        }
                    elif self._compress_host_rows_consumed > 0:
                        streaks.pop(key, None)
            except Exception:
                logger.debug("LCM hidden-only streak update failed", exc_info=True)
            returned = result
            return result
        except BaseException as exc:
            if binding_changed():
                if isinstance(exc, Exception):
                    return caller_messages
                raise
            self._compress_occurrences = None
            if isinstance(exc, Exception) and self._compaction_is_closing():
                try:  # #582: the gate keeps the connection open, so no partial write outlives the pass
                    self._store.rollback_pending_write()
                except Exception:
                    logger.debug("LCM rollback after a closing compress exception failed", exc_info=True)
                self._stop_pass_for_shutdown()
                logger.warning("LCM compress failed while shutting down (%s); returning the host messages",
                               type(exc).__name__, exc_info=True)
                returned = messages
                return messages
            self._last_compression_status = "error"
            self._last_compression_noop_reason = ""
            self._survival_fit_reason = f"exception:{type(exc).__name__}"
            if isinstance(exc, Exception):  # #582: an over-window list survives the failure, fitted
                rolled_back = False
                try:
                    self._store.rollback_pending_write()
                    rolled_back = True
                    if not force and attempt is None:
                        attempt, mark = self._recovery_attempt(caller_messages, bypass_cooldown)
                    reason = self._survival_fit_reason
                    fitted = self._survival_fit(messages, messages, current_tokens, after_exception=True,
                                                summary_failure=budget.summary_failure,
                                                **self._survival_fit_args(messages, current_tokens, reason,
                                                                          bypass_cooldown or attempt is not None,
                                                                          attempt=attempt))
                except Exception:
                    logger.debug("LCM survival fit after a compress exception failed", exc_info=True)
                    fitted = messages
                if binding_changed():
                    return caller_messages
                if fitted is not messages:
                    exit_capture = self._bind_survival_fit_emission(messages, fitted)  # #1000: no proof on this path
                    self._host_uid_record_engine(fitted)
                    logger.warning("LCM compress failed (%s); returning the survival-fitted list",
                                   type(exc).__name__, exc_info=True)
                    returned = fitted
                    return fitted
                if (rolled_back and _is_sqlite_locked_error(exc)
                        and not force and not bypass_cooldown and not self._compress_forced_overflow
                        and not self._should_force_overflow_recovery(observed_tokens=current_tokens, messages=messages)):
                    try:
                        fit_budget = self._survival_fit_budget(messages, current_tokens)
                        host_fits = fit_budget is not None and self._survival_measure(messages) <= fit_budget
                        host_fits = host_fits and not any(
                            redact_sensitive_value(message.get(field), self._config, parse_json_strings=parse_json)
                            != message.get(field)
                            for message in messages
                            for field, parse_json in (("content", False), ("tool_calls", True)))
                    except Exception:
                        host_fits = False  # Preserve the original exception when fit cannot be established.
                    if host_fits:
                        logger.warning("LCM automatic compress failed (%s); returning the host messages",
                                       type(exc).__name__, exc_info=True)
                        returned = messages
                        return messages
            raise
        finally:
            try:
                self._end_pre_leaf_phase(budget, "stopped")
                if self._foreground_budget is budget:
                    self._foreground_budget = None
                    if binding_changed():  # an ordinary pass keeps its registry, as before
                        self._compress_occurrences = None
                if thread_context is not None:
                    thread_context.foreground_budget = None
                if binding_changed():
                    # The dropped pass may already have moved the current session's cursor.
                    self._ingest_cursor_needs_reconcile = True
                    logger.info("LCM compaction stopped because the session binding changed")
                else:
                    if not force:
                        self._recovery_streak = (
                            (self._conversation_id, mark, len(returned), attempt)
                            if mark is not None and attempt is not None and returned is not None else None
                        )
                    self._last_compress_leaves = (self._hold_conversation_key(), budget.leaves)
                    automatic = not force and not bypass_cooldown and not self._compress_forced_overflow
                    self._compress_forced_overflow = False
                    exit_written = False
                    try:
                        if returned is not None and returned is not messages:
                            self._compress_exit_write(returned, exit_capture)
                        if returned is not None and refusal is not None and self._compress_calls == refusal["call"]:
                            refusal["output_proof"] = self._compress_commit_proof
                            self._compress_refusal = refusal
                        exit_written = True
                    finally:
                        if returned is not None and budget.sweep_active and "depth_target_tokens" in self._last_threshold_full_sweep:
                            sweep = self._last_threshold_full_sweep
                            whole_prompt = self._survival_measure(returned, budget) + sweep["fixed_load_tokens"]
                            sweep["whole_prompt_tokens_after"] = whole_prompt
                            sweep["provider_prompt_tokens_next_request"] = None
                            self._pending_after_pass_prompt = (sweep, whole_prompt, sweep["depth_target_tokens"])
                            if sweep["stop_reason"] == "prepared_leaves_promoted":  # #3440: meant, not missed
                                logger.info(
                                    "LCM compaction ended on prepared summaries: stop_line=%d target=%d whole_prompt_after=%d "
                                    "leaves=%d figure=estimate", sweep["prepared_stop_line_tokens"],
                                    sweep["depth_target_tokens"], whole_prompt, sweep["leaf_passes"],
                                )
                            elif not sweep["depth_target_met"]:
                                logger.info(
                                    "LCM depth target missed: target=%d whole_prompt_after=%d leaves=%d reason=%s figure=estimate",
                                    sweep["depth_target_tokens"], whole_prompt, sweep["leaf_passes"], sweep["stop_reason"],
                                )
                        observed = current_tokens if (current_tokens or 0) > 0 else self._as_the_host_shows(messages, budget)
                        self._finish_foreground_budget(budget, returned, observed,
                                                       automatic=automatic and exit_written and not self._compaction_is_closing())
            finally:
                if thread_context is not None:
                    thread_context.compress_refusal = outer_refusal
                _COVERED_ROWS.reset(covered_rows_scope)
                _UID_COPY_SOURCES.reset(copy_sources_scope)
                _UID_DROP_INPUT.reset(uid_drop_scope)
                _compaction_binding_check.reset(binding_scope)
                if leaf_budget_scope is not None:
                    _leaf_budget_scope.reset(leaf_budget_scope)
                store_id_scope.__exit__(None, None, None)  # #2344: last, even if the cleanup above raises

    def _compress_bypassed(self, messages, current_tokens, focus_topic, force):
        """Bypassed calls own a local budget; only child diagnostics are thread-local."""
        if self._compaction_is_closing():
            return messages
        context = self._thread_context
        state = self._bypass_compress_state()
        budget = context.foreground_budget = self._new_foreground_budget()
        outer_minted = vars(context).get("bypass_minted_engine_uids")  # a nested pass restores the enclosing tracker
        context.bypass_minted_engine_uids = []  # never recorded: this pass drops only the uids it minted
        returned = None
        state["_last_compression_status"] = "running"
        state["_last_compression_noop_reason"] = ""
        try:
            if not messages:
                state["_last_compression_status"] = "noop"
                state["_last_compression_noop_reason"] = "empty message list"
                result = messages
            else:
                if current_tokens is None or current_tokens <= 0:
                    auxiliary_session_id = self._thread_context_session_id()
                    if auxiliary_session_id:
                        auxiliary_prompt_tokens = self._current_auxiliary_prompt_tokens(auxiliary_session_id)
                        if auxiliary_prompt_tokens > 0:
                            current_tokens = auxiliary_prompt_tokens
                result = self._compress_lcm_bypassed_session(
                    messages, current_tokens=current_tokens, focus_topic=focus_topic, force=force,
                )
                if self._compaction_is_closing():
                    state["_last_compression_status"] = "noop"
                    state["_last_compression_noop_reason"] = "engine shutting down"
                    returned = messages
                    return messages
                if (isinstance(result, list) and result is not messages and len(result) == len(messages)
                        and all(self._compression_rows_equal(result_row, input_row)
                                for result_row, input_row in zip(result, messages))):
                    result = messages
            self._host_uid_log_compaction_summary()
            logger.debug("LCM compaction emission descriptor count=%d", 0)
            returned = result
            return result
        except BaseException as exc:
            if isinstance(exc, Exception) and self._compaction_is_closing():
                try:  # #582: the gate keeps the connection open, so no partial write outlives the pass
                    self._store.rollback_pending_write()
                except Exception:
                    logger.debug("LCM rollback after a closing bypassed compress exception failed", exc_info=True)
                state["_last_compression_status"] = "noop"
                state["_last_compression_noop_reason"] = "engine shutting down"
                logger.warning("LCM bypassed compress failed while shutting down (%s); returning the host messages",
                               type(exc).__name__, exc_info=True)
                returned = messages
                return messages
            state["_last_compression_status"] = "error"
            state["_last_compression_noop_reason"] = ""
            raise
        finally:
            context.foreground_budget = None
            minted = vars(context).pop("bypass_minted_engine_uids", None) or ()
            if outer_minted is not None:
                context.bypass_minted_engine_uids = outer_minted
            pending = self.__dict__.get("_engine_uids_pending")
            if pending is not None:
                for uid in minted:
                    pending.pop(uid, None)
            self._finish_foreground_budget(budget, returned)

    def _pre_leaf_span(self, name: str, started: float) -> None:
        trace = getattr(self._foreground_budget, "pre_leaf", None)
        if trace is not None:
            trace.spans[name] = trace.spans.get(name, 0.0) + time.monotonic() - started

    def _end_pre_leaf_phase(self, budget: ForegroundBudget, reached: str) -> None:
        """#1127: one WARNING when the pre-leaf phase ran past the hard bound: its timed steps, the spans the steps
        do not time, the seconds neither accounts for, and this thread's lock waits and slow SQL statements."""
        trace, budget.pre_leaf = budget.pre_leaf, None
        if trace is None:
            return
        trace.uninstall()
        total = time.monotonic() - budget.t0
        if total <= budget.hard:
            return
        spans = trace.spans
        spans.setdefault("pre_loop", total)  # the phase ended before the leaf loop
        accounted = spans["pre_loop"] + sum(trace.steps.values())
        logger.warning(
            "LCM pre-leaf phase ran past the hard bound: total=%.1fs (budget %gs) reached=%s; steps: %s; spans: %s "
            "lock_wait=%.1fs; unaccounted=%.1fs; slow_sql=%d/%.1fs slowest=%.1fs \"%s\"",
            total, budget.hard, reached, ", ".join(f"{step}={sec:.1f}s" for step, sec in trace.steps.items()) or "none",
            " ".join(f"{name}={spans.get(name, 0.0):.1f}s" for name in ("pre_loop", "ingest", "condensation")),
            trace.lock_wait, max(0.0, total - accounted), trace.slow_count, trace.slow_seconds, trace.slowest,
            trace.slowest_sql,
        )

    def _new_foreground_budget(self) -> ForegroundBudget:
        soft, hard = self._foreground_budget_seconds()
        idle = self._config.hermes_context_timeout_seconds
        host_hard = float("inf")
        if idle > 0:  # a short host limit keeps half of itself rather than a non-positive bound (#2924 review)
            host_hard = max(idle - max(30.0, 0.1 * idle), 0.5 * idle)
            hard = min(hard, host_hard)
        return ForegroundBudget(soft=min(soft, hard), hard=hard, configured_timeout=self._config.summary_timeout_ms / 1000,
                                estimates=self._estimates_of_this_route(),
                                host_hard=host_hard)

    def _finish_foreground_budget(self, budget: ForegroundBudget, result, observed=None, *, automatic=False) -> None:
        """#605 K8: one INFO stop line per compaction, its seconds adding up to the elapsed time; a compaction
        that made a summariser call records its finalize wall (last call end to return) for the next reserve."""
        reason, yielded = "", False
        try:
            ended = time.monotonic()
            elapsed = ended - budget.t0
            pre, calls, finalize = elapsed - budget.host, 0.0, 0.0  # D5: the host's wait is host=, not pre=
            if budget.last_call_ended is not None:
                pre, calls = budget.first_call_started - budget.t0, budget.last_call_ended - budget.first_call_started
                finalize = ended - budget.last_call_ended
                budget.estimates.record_finalize(finalize)
            reason = str(self.last_compression_status or "unknown")
            if budget.sweep_active and reason != "error":
                reason = str(self._last_threshold_full_sweep.get("stop_reason") or reason)
            elif reason != "error" and budget.stop_reason:  # a time stop with the sweep off (#605)
                reason = budget.stop_reason
            bypassed = self._bypasses_lcm_context_management()  # B5: never report the bound conversation's rows
            retained = any(str(text or "").startswith(_RETAINED_NOOP_REASON)
                           for text in (reason, self.last_compression_noop_reason if bypassed
                                        else self._last_compression_noop_reason))
            if reason.startswith(_RETAINED_NOOP_REASON):  # sweep on: base's #581 text exactly; the row is blocked=
                reason = _RETAINED_NOOP_REASON  # (also after leaves of the same sweep, whose no-op reason is empty)
            empty_reason = getattr(self, "_store_complete_empty_reason", "")
            empty_input = ""
            if (empty_reason and budget.selected and not bypassed and reason != "error"
                    and empty_reason in (reason, self._last_compression_noop_reason)):
                if reason == empty_reason:  # sweep on: the base text; sweep off keeps the status token
                    reason = empty_reason.split(" (", 1)[0]
                empty_input = " empty_input=contiguity"
                if empty_reason.startswith("leaf input has no stored source rows ("):
                    empty_input = " empty_input=no_source,rows:" + empty_reason.rsplit("=", 1)[1][:-1]
            blocked = (getattr(self, "_store_complete_blocked", None)
                       if budget.selected and retained and not bypassed else None)
            if automatic and not bypassed and reason != "error":
                if budget.leaves:
                    self._record_retained_stop(None)
                elif budget.selected:
                    signature = ((self._store_complete_frontier(), blocked[0],
                                  getattr(self, "_store_complete_hole", None)) if blocked else None)
                    self._record_retained_stop(signature)
            exited = getattr(self, "_stub_first_exit_now", None) if reason != "error" and not bypassed else None
            escaped = getattr(self, "_compress_escaped", []) if not bypassed else []
            if exited:  # #671: the free cuts reached the target before any model call
                reason = "stub_first_exit"
            # #2924 (T1-674): the pass reached its deadline after ingest and took the ordinary no-leaf exit.
            yielded = bool(getattr(budget, "deadline_yield", False)) and not budget.leaves and reason != "error"
            if yielded:
                reason = self._last_compression_status = "deadline_yield"
            progress = "leaf" if getattr(budget, "prioritized_leaf_first", False) else budget.progress or "none"
            refused = ""
            if budget.selected and not budget.leaves and not bypassed and reason != "error":
                noop_reason = self._last_compression_noop_reason
                # The pass starts with this text. It is false here, because a chunk was chosen.
                untouched = noop_reason == "no eligible raw backlog outside fresh tail"
                if noop_reason and noop_reason not in reason and not untouched:
                    refused = f" refused={json.dumps(noop_reason, ensure_ascii=False)}"
            logger.info("LCM compaction stop: reason=%s leaves=%d progress=%s elapsed=%.1fs pre=%.1fs calls=%.1fs "
                        "finalize=%.1fs backlog_tokens=%d%s%s%s%s%s%s", reason, budget.leaves, progress, elapsed,
                        pre, calls, finalize,
                        self._raw_backlog_tokens(result) if isinstance(result, list) and not bypassed else 0,
                        f" host={budget.host:.1f}s" if budget.host > 0 else "",
                        " tokens_before={tokens_before} tokens_after={tokens_after} target={target_tokens} "
                        "backlog_rows={backlog_rows}".format(**exited) if exited else "",
                        # T1-671: the walk sits before the #1162 tail fields, which readers take as the line's end.
                        " walk=%.2fs reruns=%d" % walk if (walk := getattr(budget, "walk", None)) else "",
                        " blocked=store_id:%d,role:%s,kind:%s" % blocked[:3] if blocked else empty_input,  # #1162
                        f" failure={self._survival_fit_reason}" if reason == "error" and self._survival_fit_reason else "",
                        (" escaped=store_id:%d,role:%s,kind:%s,n:%d" % (*escaped[0], len(escaped))
                         if escaped else "") + refused)
            work = work_of(budget)
            if set(work) - {"calls"} and not bypassed:  # merges and prepared leaves stand in no other line
                logger.info("LCM compaction work: merges_made=%d merges_ready=%d pieces_used=%d pieces_refused=%d calls=%d "
                            "summary_tokens=%d", *(work[name] for name in (
                                "merges_made", "merges_ready", "pieces_used", "pieces_refused", "calls")),
                            self._summary_frontier_tokens())
        except Exception:
            logger.debug("LCM compaction stop line failed", exc_info=True)
        if yielded or self._bypasses_lcm_context_management():
            return  # A yield or a bypass adds no observation to the conversation's zero-leaf streak.
        try:  # #1162: consecutive over-threshold passes that ran a leaf selection and stored no leaf (in memory)
            streaks, key = self.__dict__.setdefault("_zero_leaf_streaks", {}), self._hold_conversation_key()
            if budget.leaves or (observed if isinstance(observed, (int, float)) else count_messages_tokens(
                    observed or [])) <= self.threshold_tokens:
                streaks.pop(key, None)  # a leaf, or a pass at or under the threshold (0 tokens: unknown): fresh
            elif self.threshold_tokens > 0 and budget.selected:  # held, cleanup-only and no-chunk calls never count
                streaks[key] = {"passes": streaks.get(key, {}).get("passes", 0) + 1, "last_reason": str(
                    self._last_compression_noop_reason or reason or self._last_compression_status or "unknown")}
        except Exception:
            logger.debug("LCM zero-leaf streak update failed", exc_info=True)

    @staticmethod
    def _public_compression_row(message: Any) -> Any:
        if not isinstance(message, dict):
            return message
        return {key: value for key, value in message.items()
                if key != "timestamp" and not str(key).startswith("_")}

    def _compression_rows_equal(self, result_row: Any, input_row: Any) -> bool:
        """Ignore newly stamped hide keys when Hermes has projected them out (#2818)."""
        result = self._public_compression_row(result_row)
        original = self._public_compression_row(input_row)
        if result == original:
            return True
        if not isinstance(result, dict) or not isinstance(original, dict):
            return False

        result_metadata = result.pop("display_metadata", {})
        input_metadata = original.pop("display_metadata", {})
        if result != original or not isinstance(result_metadata, dict) or not isinstance(input_metadata, dict):
            return False
        if result_metadata == input_metadata:
            return True

        from .engine import _model_only_display_metadata_keys

        added_hide_keys = _model_only_display_metadata_keys() - input_metadata.keys()
        return {
            key: value for key, value in result_metadata.items()
            if key not in added_hide_keys or value is not True
        } == input_metadata

    def _record_compress_commit_proof(self, messages, result):
        """Remember the exact host input of this compress() call (process-local).

        Hermes commits a compaction by calling ``on_session_end(sid, <this input>)``
        before it adopts ``result``. Every row of that input was ingested here,
        and ``_ingest_cursor`` now indexes ``result``, so the session-end hook skips
        the re-ingest; it still finalizes the session with its own frontier (#483).
        """
        if self._bypasses_lcm_context_management():
            return
        try:
            self._compress_commit_proof = None
            self._compress_commit_publication = "local"
            self._compress_commit_reason = (
                "no_session" if not self._session_id else "non_list_output" if not isinstance(result, list)
                else "reconcile_pending" if self._ingest_cursor_needs_reconcile
                else "cursor_mismatch" if self._ingest_cursor != len(result) else "ready")
            if self._compress_commit_reason != "ready":
                return result, [], self._compress_commit_reason
            emission_binding = self._emission_binding()
            emissions = _finalize_emission_descriptors(
                result, getattr(self, "_pending_emission_candidates", ()), emission_binding
            )
            fit = getattr(self, "_survival_fit_emission", None)
            if fit is not None:  # #1000: on its own; the pending candidates' monotonic search may be past its row
                taken = {item["output_occurrence"]["index"] for item in emissions}
                emissions.extend(item for item in _finalize_emission_descriptors(result, [fit], emission_binding)
                                 if item["output_occurrence"]["index"] not in taken)
            fresh = list(emissions)
            self._carry_prior_emissions(messages, result, emissions, emission_binding)
            # The output's rows map through THIS proof's emissions (A3), never a DAG-shaped strip (F1).
            occurrences, _v4 = self._replay_occurrences(result, {"version": 4, **emission_binding, "emissions": emissions})
            recognize = uid_recognition_enabled(self)
            held = getattr(self._compress_run.store_ids_by_message_id, "held", {}) if recognize else {}
            store_ids = self._get_store_id_map_for_messages(
                result, occurrences, **({"uid_first": False} if recognize else {}),
                **({"exclude_store_ids": held} if held else {}))
            budget = getattr(getattr(self, "_thread_context", None), "foreground_budget", None)
            if getattr(budget, "hidden_only", False):
                budget.hidden_visible_ids = store_ids
                if recognize:  # the count below finds a visible row the way the leaf selection does, by message id first
                    budget.hidden_visible_ids = None  # unknown, unless the mapping by id succeeds
                    with suppress(Exception):
                        budget.hidden_visible_ids = self._get_store_id_map_for_messages(result, occurrences)
            visible = {store_ids[id(m)] for m in result if id(m) in store_ids}
            behind = result[next((i for i, m in enumerate(result) if id(m) in store_ids), len(result)):]
            for _ in range(0 if recognize else 3):
                # #1162: a message that was stored late takes the rows of all messages behind it out of the map. A new session
                # would not know them, and its first summary would move F past them: match them again on their own. Not with
                # LCM_HOST_MESSAGE_UID=on, where late messages are handled as before.
                behind = [m for m in behind if id(m) not in store_ids]
                again = self._get_store_id_map_for_messages(behind, exclude_store_ids=frozenset(visible)) if behind else {}
                if not again:
                    break
                visible.update(again.values())
                behind = [m for m in behind if id(m) not in again]
            carried_rows = self._store.get_batch(sorted(visible))
            proof = {
                "version": _COMPACTION_COMMIT_PROOF_VERSION,
                **emission_binding,
                "session_id": self._session_id,
                "conversation_id": self._conversation_id,
                # Full identities: the multiplicity witness (F4); output_effective is the projection.
                "input": [self._proof_replay_identity(m, strip_carrier=False) for m in messages],
                "output": [self._proof_replay_identity(m, strip_carrier=False) for m in result],
                "end_consumed": False,
                "carry_ranges": self._coalesce_compression_carry_ranges(
                    (str(row["session_id"]), store_id - 1, store_id)
                    for store_id, row in sorted(carried_rows.items())
                    if row.get("session_id")
                ),
                "emissions": emissions,
            }
            for item in emissions:  # multiplicity witness for carried-forward proofs, which omit "output"
                item["output_multiplicity"] = proof["output"].count(proof["output"][item["output_occurrence"]["index"]])
            # #1286: a cleanup-only rewrite (status sanitized: an externalized stub swapped in) keeps the replay
            # identities but differs in public bytes, so Hermes commits it. Any other copy with the same identities,
            # such as a failed rotation-child publication's (#2128), is still the no-op it was in v0.29.0.
            if proof["output"] == proof["input"] and (result is messages or self._last_compression_status != "sanitized"):
                self._compress_commit_reason = "identity_noop"
                # No-progress compress: Hermes has nothing to commit, and an
                # end call with this list must stay a real session end.
                return result, [], self._compress_commit_reason
            _projection, output_identities = self._occurrence_replay_identities(
                result, {**proof, **emission_binding}
            )
            proof["output_effective"] = [
                _proof_user_identity(identity) for identity in output_identities if identity is not None
            ]
            # v0.24.0's own digests (b9ad016e: stripped identities, scaffold-filtered), which its
            # reader recomputes after a rollback (#517); the durable record carries both sets.
            proof["output_sha256_v3"] = [_commit_proof_identity_digest(self._proof_replay_identity(m)) for m in result]
            proof["effective_sha256_v3"] = [
                digest for m, digest in zip(result, proof["output_sha256_v3"])
                if not self._is_replayed_context_scaffold_message(m)
            ]
            proof["native"] = False
            proof["published"] = self._last_compression_status == "compacted"
            proof["recovery"] = self._last_compression_status == "overflow_recovery"
            # #671: a stub-first exit hands the host a rewritten list (summary prefix re-emitted from the DAG, stubs);
            # once the host commits it, the durable proof must describe that list, or a cold rebind reads a stale one.
            proof["stub_first"] = bool(getattr(self, "_stub_first_exit_now", None))
            if len(result) == len(messages) and (proof["stub_first"] or (
                    proof["published"] and getattr(self, "_compress_host_rows_consumed", None) == 0)):
                # A same-length reassembly can replace the occurrence at the old
                # head's index. Keep literal identities of its fresh user emissions
                # for the warm ingest check, separate from the normalized replay keys.
                for item in fresh:
                    if item["role"] == "user" and item["kind"] in {"summary", "carrier", "objective"}:
                        index = item["output_occurrence"]["index"]
                        proof.setdefault("emitted_user_digests", {})[index] = _emitted_user_replay_digest(result[index])
            # #1013: an output that dropped ignored rows with no leaf is still a rewrite the host
            # adopts; a cold rebind needs this proof to tell its replay from a new turn. Same text is
            # not identity (a gateway may send only a new turn), so the proof binds each row's host key
            # (its platform message id, else its timestamp) and is not written when a row has neither:
            # an unprovable row is stored again rather than lost.
            proof["filtered"] = False
            if (getattr(self, "_compress_dropped_ignored_rows", False) and self._last_compression_status != "error"
                    and not (proof["published"] or proof["recovery"])):
                keys = [_host_row_key(m) for m, identity in zip(result, output_identities) if identity is not None]
                if keys and None not in keys:
                    proof["filtered"], proof["filtered_row_keys"] = True, keys
            remapped = dict(store_ids)  # the coverage guard maps the rows the in-order map missed into this copy
            effective = [m for m, identity in zip(result, output_identities) if identity is not None]
            if (self._last_compression_status == "sanitized" and result is not messages
                    and not getattr(self, "_compress_dropped_ignored_rows", False) and not (
                        proof["published"] or proof["recovery"] or proof["stub_first"] or proof["filtered"])
                    and not (len(effective) == 1 and not self._host_occurrence_known(effective[0]))
                    and not self._rekey_unstored_rows(result, occurrences, output_identities, remapped)
                    and self._covers_the_session_after_the_frontier(result, remapped, output_identities)):
                # #1286: a cleanup-only pass (replay stubs, stripped reasoning) hands the host a rewritten list too: a
                # restart after the host commits it must not leave the cold rebind a stale proof. Absent unless true
                # (traces dump it). A held pass's survival fit stays local: a durable claim of its carrier would
                # bypass the anchor's retirement of that carrier (#1000). So does a list with a row no stored row
                # holds (I1, the re-key's rule: the cold rebind's broken walk stores it), and an output that dropped
                # ignored rows: #1013's host keys alone prove that one (same text is not identity). Round 7: so does
                # a list of one effective row no host stamp or uid witnesses: a stub's identity restores its payload,
                # so a new message with the same text, delivered alone after a restart, would match it and be lost
                # (the tail path's singleton rule stores it). A stamped or uid row stays durable: the proof's
                # host-occurrence snapshot tells the two occurrences apart (_host_occurrence_changed). Round 7c: so does
                # a list that does not cover this session after the compaction frontier (a stored identity it does not
                # carry): a delta of new rows, even behind the system prompt every host list carries, whose new copies
                # after a restart would match it (the tail path's rule: replay is proven only by covering the session).
                # Round 7d: one occurrence covers one stored identity, never its mapped row's and its own at once.
                proof["cleanup_rewrite"] = True
                # Round 7: its carry is the re-key's (the rows the guard mapped again, the previous proof's parent
                # ranges), or a compression child's committed cleanup drops the parent rows after an out-of-order row.
                self._keep_recovered_and_inherited_carry(
                    proof, result, remapped, carried_rows, self._durable_commit_proof_payload())
            self._last_emission_descriptors = {
                "version": _COMPACTION_COMMIT_PROOF_VERSION,
                **emission_binding,
                "emissions": copy.deepcopy(emissions),
            }
            self._compress_commit_proof, self._compress_commit_call = proof, self._compress_calls
            self._prepare_compress_commit_proof(proof, result)
            if any(d.get("kind") == "recovery" for d in getattr(self, "_pending_emission_candidates", ())):
                self._identity_anchor_record_recovery(result, emissions, messages)
            if proof["published"] or proof["native"] or proof["recovery"] or proof["filtered"]:
                self._persist_compress_commit_proof(proof)
            elif proof["stub_first"] or proof.get("cleanup_rewrite"):
                # #1116, #1286: the host can still refuse or roll back the list, so the proof becomes durable only on
                # its commit signal (the compression boundary), with the store tail of this compress().
                proof["stub_first_last_store_id"] = self._commit_proof_last_store_id()
                proof["stub_first_compress_call"] = self._compress_calls
            return result, fresh, None
        except Exception:
            self._compress_commit_proof = None
            self._compress_commit_reason = "construction_error"
            logger.warning("LCM occurrence-proof construction failed; proof unavailable", exc_info=True)
            return result, [], self._compress_commit_reason

    def _carry_prior_emissions(self, messages, result, emissions, emission_binding) -> None:
        """Extend ``emissions`` with the prior proof's descriptors still emitted once in ``result``; sorted."""
        prior_proof = getattr(self, "_last_emission_descriptors", None)
        if not self._emission_proof_matches_binding(prior_proof, emission_binding):
            prior_proof = None
        if not prior_proof:
            try:
                durable_proof = self._durable_commit_proof_payload()
            except Exception:  # malformed durable history never blocks a fresh proof
                durable_proof = None
            prior_proof = durable_proof if durable_proof and durable_proof.get("emissions") else None
        if prior_proof:
            fresh_count = len(emissions)
            try:
                prior_projection = _project_emitted_occurrences(messages, proof=prior_proof)
                result_identities = [_emission_identity(message) for message in result]
                retired = getattr(self, "_emitted_carriers_retired", None) or {}
                for index, entry in enumerate(prior_projection.entries):
                    if entry.generated_span is None or result_identities.count(entry.full_identity) != 1:
                        continue
                    if entry.kind == "carrier" and (entry.output_index != index
                                                    or _carrier_emission_key(entry) in retired):
                        continue  # #1000: only the occurrence LCM emitted, where it emitted it, carries forward
                    carried = _finalize_emission_descriptors(result, [{
                        "kind": entry.kind,
                        "span": entry.generated_span,
                        "retained_source": dict(entry.retained_source) if entry.retained_source is not None else None,
                        "full_identity": entry.full_identity,
                    }], emission_binding)
                    if carried and all(
                        item["output_occurrence"]["index"] != carried[0]["output_occurrence"]["index"]
                        for item in emissions
                    ):
                        emissions.extend(carried)
            except Exception as exc:  # a bad prior proof costs its carry-forward, never the fresh proof (#514)
                logger.warning("LCM prior-proof carry-forward skipped: %r", exc)
                del emissions[fresh_count:]
        emissions.sort(key=lambda item: item["output_occurrence"]["index"])

    def _bind_survival_fit_emission(self, messages, result):
        """#1000: a fitted list no commit proof records (the exception path, or a cursor that does not index
        it) still binds the fit's re-formed carrier in memory, with the prior descriptors it still emits.
        Process-local, as the proof's own descriptors; nothing is persisted."""
        candidate = getattr(self, "_survival_fit_emission", None)
        if candidate is None or not self._session_id or not isinstance(result, list) or not any(
                message is candidate.get("row") for message in result):
            return
        try:
            emission_binding = self._emission_binding()
            emissions = _finalize_emission_descriptors(result, [candidate], emission_binding)
            if not emissions:
                return
            fresh = list(emissions)
            self._carry_prior_emissions(messages, result, emissions, emission_binding)
            self._last_emission_descriptors = {
                "version": _COMPACTION_COMMIT_PROOF_VERSION,
                **emission_binding,
                "emissions": emissions,
            }
            return result, fresh, None
        except Exception:  # the carrier stays unbound: a replay of it is stored again, never lost
            logger.debug("LCM survival-fit carrier binding failed", exc_info=True)

    def _commit_proof_last_store_id(self) -> int:
        tail = self._store.get_session_tail(self._session_id, limit=1)
        return int(tail[-1]["store_id"]) if tail else 0

    def _persist_compress_commit_proof(self, proof, last_store_id: Optional[int] = None) -> None:
        """Durable twin of the process-local proof: lets a restarted/resumed
        process re-index the host's post-compaction list without guessing.

        Written for a published LCM compaction, adopted native recovery, an
        output that dropped ignored rows (#1013), or a stub-first (#1116) or cleanup-only
        (#1286) list the host committed (from the compression boundary, never from compress());
        ``last_store_id`` marks where later rows begin (default: the store tail now).
        """
        try:
            own_store = self._is_own_home_store(str(self._hermes_home or ""))
            self._write_compress_commit_proof_payload(
                proof, self._compress_commit_proof_payload(proof, last_store_id, own_store=own_store),
            )
            self._compress_commit_reason, self._compress_commit_publication = "ready", "durable"
            if "durable" in proof:
                proof["durable"] = True
        except Exception:
            proof["durable"] = False
            self._compress_commit_reason, self._compress_commit_publication = "publication_failed", "local"
            logger.warning("LCM occurrence-proof publication failed; proof not durable", exc_info=True)

    def _compress_commit_proof_payload(
        self, proof, last_store_id: Optional[int] = None, *, own_store: bool = False,
    ) -> dict:
        """The durable record of ``proof`` that _persist_compress_commit_proof writes."""
        effective = [_commit_proof_identity_digest(identity) for identity in proof["output_effective"]]
        full = [_commit_proof_identity_digest(identity) for identity in proof["output"]]
        payload = {
            "version": _COMPACTION_COMMIT_PROOF_WIRE_VERSION,
            "descriptor_version": _COMPACTION_COMMIT_PROOF_VERSION,
            # Scope: the Hermes home that wrote it (a configured shared
            # database_path serves several homes) and its creation time,
            # so a proof older than a lifecycle reset is ignored.
            "hermes_home": str(self._hermes_home or ""),
            "session_id": proof.get("session_id") or "",
            "conversation_id": proof.get("conversation_id") or "",
            "reset_epoch": proof.get("reset_epoch"),
            "created_at": time.time(),
            # effective_sha256/scaffold_sha256 are what v0.24.0 compares; the *_v4 twins are
            # this reader's projection digests, swapped in for a bound record (#517).
            "effective_sha256": proof.get("effective_sha256_v3", effective),
            "effective_sha256_v4": effective,
            "last_store_id": self._commit_proof_last_store_id() if last_store_id is None else int(last_store_id),
            "native": bool(proof.get("native")),
            "droppable": list(proof.get("droppable") or []),
            "skip_landing": list(proof.get("skip_landing") or []),
            "native_summary_index": proof.get("native_summary_index"),
            "carry_ranges": [
                list(item)
                for item in self._coalesce_compression_carry_ranges(
                    proof.get("carry_ranges") or []
                )
            ],
            "emissions": copy.deepcopy(proof.get("emissions") or []),
        }
        # A text that quotes a file mark is itself in these digests. An older version took it for the file and wrote no such key.
        payload["quoted_marks"] = any(has_embedded_externalized_placeholder(identity[1]) for identity in proof["output"])
        if proof.get("filtered_row_keys") is not None:
            payload["filtered_row_keys"] = [list(key) for key in proof["filtered_row_keys"]]
        if not payload["effective_sha256"]:
            # Scaffold-only output: bind the proof to the emitted rows (#484 item 11l).
            payload["scaffold_sha256"] = proof.get("output_sha256_v3", full)
        if not effective:
            payload["scaffold_sha256_v4"] = full
        if own_store:
            payload["own_store"] = True
        return payload

    def _rekey_durable_commit_proof(self, messages) -> None:
        """#1286: re-key the bound durable proof to the host's list ``messages``, later rows from the store tail now.

        Called after an ingest stored a row out of host order (a row the host changed or inserted before the proven
        end goes to the store tail). When the old proof no longer proves the host list (its after-walk fails), a
        restart would bind cold at cursor 0 and store the session again. A list it still proves (a #535 merge
        behind the last output row, a carrier off its index) keeps it. The rows are stored first (I1): a failure
        here keeps the old proof, which can duplicate but loses nothing; it is raised, so the caller's savepoint
        rolls back a half-written proof and snapshot. Built as compress() would build it for this list returned
        unchanged; nothing process-local changes.
        """
        previous = self._durable_commit_proof_payload()
        if previous is None:
            return
        if self._cursor_from_durable_commit_proof(messages) == len(messages):
            return
        emission_binding = self._emission_binding()
        emissions: list = []
        self._carry_prior_emissions(messages, messages, emissions, emission_binding)
        occurrences, _v4 = self._replay_occurrences(messages, {"version": 4, **emission_binding, "emissions": emissions})
        store_ids = self._get_store_id_map_for_messages(
            messages, occurrences, **({"uid_first": False} if uid_recognition_enabled(self) else {}))
        carried_rows = self._store.get_batch(sorted({store_ids[id(m)] for m in messages if id(m) in store_ids}))
        output = [self._proof_replay_identity(m, strip_carrier=False) for m in messages]
        for item in emissions:
            item["output_multiplicity"] = output.count(output[item["output_occurrence"]["index"]])
        proof = {
            "version": _COMPACTION_COMMIT_PROOF_VERSION,
            **emission_binding,
            "session_id": self._session_id,
            "conversation_id": self._conversation_id,
            "input": output,
            "output": output,
            "end_consumed": False,
            "carry_ranges": self._coalesce_compression_carry_ranges(
                (str(row["session_id"]), store_id - 1, store_id)
                for store_id, row in sorted(carried_rows.items())
                if row.get("session_id")
            ),
            "emissions": emissions,
            "native": False,
        }
        _projection, output_identities = self._occurrence_replay_identities(messages, {**proof, **emission_binding})
        proof["output_effective"] = [
            _proof_user_identity(identity) for identity in output_identities if identity is not None
        ]
        if any(_has_lossy_redacted_identity(identity) for identity in proof["output_effective"]):
            return  # the reader proves nothing through such a row: the old proof stays
        unstored = self._rekey_unstored_rows(messages, occurrences, output_identities, store_ids)
        if unstored:
            logger.info("LCM durable commit proof not re-keyed: %d host rows have no stored occurrence; the "
                        "previous proof stays: session=%s", unstored, self._session_id)
            return
        self._keep_recovered_and_inherited_carry(proof, messages, store_ids, carried_rows, previous)
        proof["output_sha256_v3"] = [_commit_proof_identity_digest(self._proof_replay_identity(m)) for m in messages]
        proof["effective_sha256_v3"] = [
            digest for m, digest in zip(messages, proof["output_sha256_v3"])
            if not self._is_replayed_context_scaffold_message(m)
        ]
        self._prepare_compress_commit_proof(proof, messages)
        own_store = self._is_own_home_store(str(self._hermes_home or ""))
        self._write_compress_commit_proof_payload(
            proof, self._compress_commit_proof_payload(proof, own_store=own_store),
        )
        logger.info("LCM durable commit proof re-keyed after an out-of-order store: session=%s rows=%d",
                    self._session_id, len(messages))

    def _keep_recovered_and_inherited_carry(self, proof, messages, store_ids, carried_rows, previous) -> None:
        """#1286: extend ``proof["carry_ranges"]`` (built from the in-order map's ``carried_rows``) with the rows the
        coverage guard mapped again (``store_ids``, after ``_rekey_unstored_rows``) and ``previous``'s ranges for other
        sessions. Shared by the re-key and a cleanup-only proof (round 7): a proof that proves those rows must carry
        them, or a later compaction consumes their host rows without their store ids (I1, summary provenance)."""
        recovered = {store_ids[id(m)] for m in messages if id(m) in store_ids} - carried_rows.keys()
        # A compression child's inherited parent ranges stay above the compaction frontier: a parent row whose host
        # row now maps to a copy in this session (or not at all) is still uncovered, and only a summary consumes it.
        frontier = int(self._last_compacted_store_id or 0)
        inherited = [(str(source), max(int(start), frontier), int(end))
                     for source, start, end in (previous or {}).get("carry_ranges") or ()
                     if str(source) != str(self._session_id)]
        if recovered or inherited:  # recovered: rows the re-map found (the parent rows after the out-of-order one)
            if recovered:
                carried_rows.update(self._store.get_batch(sorted(recovered)))
            proof["carry_ranges"] = self._coalesce_compression_carry_ranges([
                *((str(row["session_id"]), store_id - 1, store_id)
                  for store_id, row in sorted(carried_rows.items()) if row.get("session_id")),
                *inherited,
            ])

    def _covers_the_session_after_the_frontier(self, messages, store_ids, identities) -> bool:
        """#1286 (I1): whether a cleanup list covers this session's stored rows after the compaction frontier.

        Every distinct replay identity among those rows (the reader's stored-row identity; rows the reader ignores,
        ignore-pattern matches and LCM's own system and todo scaffolds, aside) needs an occurrence of the list: first
        one the list mapped to a row with that identity (the in-order map admits a row's cleanup form, a stripped
        reasoning block), then one left over whose effective output identity it is. Identities, not store ids: an old
        writer's duplicate copies share one identity, and a full replay maps one copy of each. Round 7d: one occurrence
        covers one identity (a greedy assignment: a list it refuses keeps its proof local, which only duplicates). A
        session with no such row is covered.
        """
        need, by_store_id, after = set(), {}, int(self._last_compacted_store_id or 0)
        while page := self._store.get_session_messages_after(self._session_id, after_store_id=after):
            after = int(page[-1]["store_id"])
            for row in page:
                if self._matches_ignore_message_patterns(row, stored_row=True) or (
                        self._is_replayed_context_scaffold_message(row)
                        and (row.get("role") == "system" or self._is_preserved_todo_context_message(row))):
                    continue
                identity = _proof_user_identity(self._message_replay_identity(row, stored_row=True))
                need.add(identity)
                by_store_id[int(row["store_id"])] = identity
        covered, unused = set(), []
        for message, identity in zip(messages, identities):
            row_identity = by_store_id.get(store_ids.get(id(message)))
            if row_identity is not None and row_identity not in covered:
                covered.add(row_identity)
            else:
                unused.append(identity)
        for identity in unused:
            identity = None if identity is None else _proof_user_identity(identity)
            if identity in need:
                covered.add(identity)
        return need <= covered

    def _rekey_unstored_rows(self, messages, occurrences, identities, store_ids) -> int:
        """#1286 (I1): how many rows the re-key would prove that no stored row holds.

        Ingest can leave a host row unstored: an unstamped reply the host replaced below the cursor stays a
        positional replay. A proof of that row hides it from every later cold bind, where the old proof's broken
        walk stores it (with duplicates), so such a list is never re-keyed. Rows ingest never stores on purpose
        (LCM's own DAG-verified scaffolds and placeholders, ignore-pattern matches) are not counted; summary-shaped
        text that is not verified is real content (#486). The in-order map leaves the rows after one stored out of
        host order unmapped (the case the re-key exists for), so unmapped rows are mapped again on their own,
        against the stored rows not yet claimed: each stored row is claimed once, and a repeated message cannot
        take an earlier row's copy. The rows mapped again join ``store_ids``.
        """
        claimed = set(store_ids.values())
        pending = []
        for idx, (message, identity) in enumerate(zip(messages, identities)):
            if identity is None or id(message) in store_ids:
                continue
            text = text_content_for_pattern_matching(message.get("content")) or ""
            if not (self._is_verified_replay_scaffold_message(message)
                    or self._matches_ignore_message_patterns(message)
                    or self._is_ignored_active_replay_placeholder(message, text)
                    or self._is_volatile_ignored_quarantine_placeholder(message, text)):
                pending.append(idx)
        for _attempt in range(3):
            if not pending:
                break
            mapped = self._get_store_id_map_for_messages(
                [messages[idx] for idx in pending],
                None if occurrences is None else [occurrences[idx] for idx in pending],
                exclude_store_ids=claimed,
            )
            found = {idx: mapped[id(messages[idx])] for idx in pending if id(messages[idx]) in mapped}
            if not found:
                break
            claimed.update(found.values())
            store_ids.update((id(messages[idx]), store_id) for idx, store_id in found.items())
            pending = [idx for idx in pending if idx not in found]
        return len(pending)

    def _prepare_compress_commit_proof(self, proof, result) -> None:
        """Attach engine-specific evidence before the proof's publication point."""

    def _write_compress_commit_proof_payload(self, proof, payload) -> None:
        self._write_compaction_metadata(
            self._replay_snapshot_metadata_key(_COMPACTION_COMMIT_PROOF_METADATA_PREFIX),
            json.dumps(payload, sort_keys=True), skip_unchanged=True,
        )

    def _publish_leaf_node(
        self,
        node: SummaryNode,
        *,
        level: int,
        model: str,
        expected_frontier: int,
        consumed_store_ids: List[int],
        publication_excluded_store_ids: List[int],
        filter_exclusion_proofs: Dict[int, Any],
        carried_ranges: List[tuple[str, int, int]],
        store_complete: bool,
        before_publication=None,
        window_reset=None,
    ) -> None:
        """Write one leaf and stage its fenced frontier advance in one transaction (lifecycle_state.py
        ``stage_compaction_publication``). ``before_publication(conn)`` (#787 promotion) re-validates first, in
        that transaction; it raises to reject."""
        before_commit = None
        reowned_store_ids: list[int] = []
        if self._session_id and self._conversation_id:
            publication_session_id = self._session_id
            publication_conversation_id = self._conversation_id
            def stage_frontier(conn, node_id) -> None:
                if before_publication is not None:
                    before_publication(conn)
                self._lifecycle.stage_compaction_publication(
                    conn,
                    publication_conversation_id,
                    publication_session_id,
                    node_id,
                    expected_frontier,
                    consumed_store_ids,
                    publication_excluded_store_ids,
                    filter_exclusion_proofs,
                    carried_ranges,
                    copy_exclusion_proofs=self._store_complete_copy_exclusion_proofs,
                    reowned_store_ids=reowned_store_ids,
                    publisher_is_delegate=self._current_binding_is_delegate,
                    store_complete=store_complete,
                    **({"copy_matches": self._store_complete_uid_copy_publication_match}
                       if uid_recognition_enabled(self) else {}),
                )
                if window_reset is not None:
                    window_reset.stage_publication(conn, node_id, max(consumed_store_ids))
            before_commit = stage_frontier
        self._dag.add_node(
            node,
            before_commit=before_commit,
            escalation_level=level if model == COVER_NOTE_MODEL else level or None,  # #441; placeholders omit provenance
            model=model,
        )
        if window_reset is not None:
            window_reset.publication_committed(node.node_id, max(consumed_store_ids))
        self._session_owner_backoff = None
        self._session_owner_warning_keys.clear()
        if reowned_store_ids:
            logger.info(
                "LCM publication re-owned provisional rows: conversation=%s session=%s count=%d store_ids=%d-%d",
                publication_conversation_id, publication_session_id, len(reowned_store_ids),
                reowned_store_ids[0], reowned_store_ids[-1],
            )

    def _leaf_leaves_a_gap(self, leaf: _LeafState, consumed_store_ids: List[int]) -> bool:
        """#1555: True when a stored row above the frontier and below the last consumed row is neither consumed nor
        left out on purpose. ``stage_compaction_publication`` refuses such a leaf, so it never could be stored."""
        if not (consumed_store_ids and self._session_id and self._conversation_id):
            return False
        accounted = {*consumed_store_ids, *leaf.publication_excluded_store_ids}
        rows, _truncated = self._store_complete_owned_rows(
            self._store_complete_frontier(), max(consumed_store_ids), self._load_compression_carry_ranges(),
            excluded_ids=accounted,
        )
        return any(int(row["store_id"]) not in accounted and not self._matches_ignore_message_patterns(row, stored_row=True)
                   for row in rows)

    def _leaf_consumption(self, selected_raw_chunk, compacted_chunk, sources, anchored_input, anchor_claims,
                          dependent_reply_message_ids, *, placed_only: bool = False):
        """What a leaf summarised from ``compacted_chunk`` consumes (the leaf loop's derivation; #787 promotion
        matches a prepared leaf with it): the compacted rows as host rows, their positions in the selected chunk,
        the consumed host prefix, the summary lineage ids and the consumed store ids. ``placed_only`` takes
        each message's row from the match of the whole list and leaves out the unplaced ones (#1555, #3761)."""
        anchor_claimed_ids = sorted({  # #436 R4: only claims whose text the summarizer actually read
            store_id for message in compacted_chunk for store_id in anchor_claims.get(id(message), ())
        })
        compacted_chunk = [sources.get(id(message), message) for message in compacted_chunk]
        compacted_summary_ids = {id(message) for message in compacted_chunk}
        compacted_positions = [
            idx for idx, message in enumerate(selected_raw_chunk) if id(message) in compacted_summary_ids
        ]
        last_compacted_raw_pos = max(compacted_positions) if compacted_positions else len(compacted_chunk) - 1
        if anchored_input and not compacted_positions:
            # #436 T6 / #581: a leaf of stored rows alone (hidden rows, or a rescue prefix of them)
            # consumes no raw row; the boundary fallback never consumes rows the summarizer did not read.
            last_compacted_raw_pos = -1
        last_consumed_raw_pos = last_compacted_raw_pos
        while (
            not self._store_complete_cut
            and last_consumed_raw_pos >= 0
            and last_consumed_raw_pos + 1 < len(selected_raw_chunk)
            and id(selected_raw_chunk[last_consumed_raw_pos + 1]) in dependent_reply_message_ids
        ):
            last_consumed_raw_pos += 1
        source_lookup_chunk = selected_raw_chunk[: last_consumed_raw_pos + 1]
        source_lineage_chunk = [
            message for message in source_lookup_chunk if id(message) not in dependent_reply_message_ids
        ]
        full_map = self._compress_run.store_ids_by_message_id  # #535: the pass maps the whole list
        consumed_chunk = source_lookup_chunk
        if placed_only:
            source_lineage_chunk, consumed_chunk = (
                [message for message in rows if id(message) in full_map] for rows in (source_lineage_chunk, consumed_chunk))
        source_store_ids = self._get_store_ids_for_messages(source_lineage_chunk, full_map, placed_only=placed_only)
        source_store_ids = sorted(dict.fromkeys(source_store_ids + anchor_claimed_ids))
        consumed_store_ids = self._get_store_ids_for_messages(consumed_chunk, full_map, placed_only=placed_only)
        consumed_store_ids = sorted(dict.fromkeys(consumed_store_ids + anchor_claimed_ids))
        return compacted_chunk, compacted_positions, source_lookup_chunk, source_store_ids, consumed_store_ids

    def _leaf_summary_input(self, anchored_input, selected_input):
        """The leaf loop's summariser input for a selected chunk: (rows, carrier rows by input row id, claims by
        input row id). A carrier row is read as the real row glued behind its summary prefix."""
        summary_input_chunk, sources = [], {}
        anchor_claims: dict[int, list[int]] = {}  # #436 R4: id(input row) -> the store ids its text covers
        substitutes = getattr(self, "_store_complete_substitutes", {}) if uid_recognition_enabled(self) else {}
        for message, claims in anchored_input or [(message, []) for message in selected_input]:
            remainder = self._generated_context_carrier_remainder(message)
            substitute = substitutes.get(id(message))
            if substitute is not None:
                remainder = substitute.get("content", "")
            if remainder is not None:
                original = message
                message = {**message, "content": remainder}
                sources[id(message)] = original
            if claims:
                anchor_claims[id(message)] = claims
            summary_input_chunk.append(message)
        return summary_input_chunk, sources, anchor_claims

    @staticmethod
    def _prepared_leaf_prefix_bounds(mapped, last):
        # End before the first mapping past the slice, or just after the last mapping inside it.
        k_high = next((i for i, store_id in enumerate(mapped) if store_id is not None and store_id > last),
                      len(mapped))
        k_low = 1 + max((i for i, store_id in enumerate(mapped[:k_high]) if store_id is not None), default=-1)
        return k_high, k_low

    def _match_prepared_leaf(self, candidate_raw, working_messages, accounted_ids, dependent_reply_message_ids,
                             estimated_active_tokens: int, raw_tokens_outside_tail: int, *,
                             depth_target_tokens: int = 0, depth_load_addend: int = 0,
                             fresh_tail_start: int | None = None, keep_suffix=False):
        """#787 (amendment M-1): the prepared leaf at the durable frontier and the host range ``candidate_raw[:k]``
        whose consumption, derived exactly as the leaf loop derives it (claims included), equals the leaf's covered
        rows at a tool-group-safe end: (leaf, chunk, L). None when nothing is ready, the conversation is at or
        below the active depth target or low water L, or the chain was rejected (counted by reason)."""
        if not self._session_id or not self._conversation_id or not candidate_raw:
            return None
        db_path, conversation_id = str(self._store.db_path), self._conversation_id
        state = self._lifecycle.get_by_conversation(conversation_id)
        chain = leaf_prep.ready_chain(db_path, conversation_id, int(getattr(state, "current_frontier_store_id", 0) or 0))
        bounds = leaf_prep.levels(
            self.threshold_tokens, self.context_length, self._working_leaf_chunk_tokens(raw_tokens_outside_tail),
        )
        if not chain or bounds is None:
            return None
        promotion_target = depth_target_tokens or bounds[1]
        if estimated_active_tokens + depth_load_addend <= promotion_target:
            return None
        leaf = chain[0]
        if leaf.session_id != self._session_id:
            reason = "binding_changed"
        elif leaf.route_fingerprint != leaf_prep.route_fingerprint(self._config):
            reason = "route_fingerprint_mismatch"
        else:
            full_map, last = self._compress_run.store_ids_by_message_id or {}, leaf.covered_store_ids[-1]
            mapped = [full_map.get(id(message)) for message in candidate_raw]
            k_high, k_low = self._prepared_leaf_prefix_bounds(mapped, last)
            detail = _PreparedLeafRefusal()
            for k in dict.fromkeys((k_high, k_low)):
                if k <= 0 or tool_group_safe_end(candidate_raw, k) != k:
                    with detail.guard() as capture:
                        if capture and logger.isEnabledFor(logging.INFO):
                            detail.tried.append((k, "k<=0" if k <= 0 else "tool_group"))
                    continue
                chunk = self._identity_anchor_extend_chunk(list(candidate_raw[:k]), candidate_raw)
                covered = list(leaf.covered_store_ids)  # review r1 F1: the summary's text and the consumption
                if self._prepared_chunk_consumption(
                    chunk, working_messages, accounted_ids, dependent_reply_message_ids,
                    prepared_end=last, fresh_tail_start=fresh_tail_start, detail=detail, k=k,
                ) == (covered, covered):
                    return leaf, chunk, promotion_target
            # A new leaf here helps if the list goes on in order behind it. A message whose row was stored later would stay in
            # front of the list, whatever that leaf covers; the messages behind it have no row here.
            behind = mapped[k_high:k_high + 2]
            self._reject_prepared_chain(leaf, "host_unit_split", keep_suffix=keep_suffix, new_leaf_helps=(
                len(behind) == 2 and behind[1] is not None and behind[1] > behind[0]))
            with detail.guard(report_failure=True) as emit:
                if emit and logger.isEnabledFor(logging.INFO):
                    self._log_prepared_leaf_refusal(
                        "match", leaf, working_messages, candidate_raw, mapped, fresh_tail_start, (k_high, k_low), detail,
                    )
            return None
        self._reject_prepared_chain(leaf, reason)
        return None

    @staticmethod
    def _prepared_host_group_intact(removed, working_messages, anchored_input=None):
        """Check tool pairs across the prefix the prepared leaf reads or removes."""
        if not removed:
            return True
        rows = removed
        host_positions = None
        if anchored_input:
            # The anchor walk keeps the host rows in order and inserts stored rows.
            # Merge in unread removals at their positions among the host rows.
            host_positions = {id(row): i for i, row in enumerate(removed)}
            rows, host_start = [], 0
            for row, _ in anchored_input:
                if (host_position := host_positions.get(id(row))) is not None:
                    rows.extend(removed[host_start:host_position])
                    host_start = host_position + 1
                rows.append(row)
            rows.extend(removed[host_start:])

        open_calls, closed_calls, orphan_results = set(), set(), set()
        for row in rows:
            role = row.get("role")
            if role in ("user", "system") and (host_positions is None or id(row) in host_positions):
                open_calls.clear()
                closed_calls.clear()
                orphan_results.clear()
            elif role == "assistant":
                opens = {_tool_call_id(call) for call in row.get("tool_calls") or ()} - {""}
                open_calls.update(opens)
                closed_calls.difference_update(opens)
                orphan_results.difference_update(opens)
            elif role == "tool":
                result = str(row.get("tool_call_id") or "").strip()
                if result in open_calls:
                    open_calls.remove(result)
                    closed_calls.add(result)
                elif result and result not in closed_calls:
                    orphan_results.add(result)
        if not open_calls and not orphan_results:
            return True
        end = next(i + 1 for i, row in enumerate(working_messages) if row is removed[-1])
        pending_calls = set()
        for row in working_messages[end:]:
            role = row.get("role")
            if role in ("user", "system"):
                break
            if role == "assistant":
                opens = {_tool_call_id(call) for call in row.get("tool_calls") or ()} - {""}
                if opens & pending_calls:
                    return False
                # The first retained caller takes the orphan's ID until its own result arrives.
                pending_calls.update(opens & orphan_results)
                orphan_results.difference_update(opens)
                open_calls.difference_update(opens)  # a reused ID belongs to the newer caller
            elif role == "tool":
                result = str(row.get("tool_call_id") or "").strip()
                if result in open_calls:
                    return False
                pending_calls.discard(result)
        return not pending_calls

    def _marker_text_is_represented(self, row, store_id, represented) -> bool:
        """A payload marker inside ``row`` hides no text from the prepared leaf: the mapped stored row, a source of the leaf,
        holds the same words, letter for letter. LCM's own verified summary in front of them is not part of them.
        The replay identity of the whole row proves nothing here: it may put another row's payload in its place (#3191).
        Words without a marker may also differ by what the host adds: their identity is compared with that of the text the
        leaf's worker read for the stored row. It opens a marker only where that is the whole row, of the same role and
        session; a row that quotes one was read as the quotation."""
        stored = self._store.get(store_id) if store_id in represented else None
        if stored is None or stored.get("role") != row.get("role"):
            return False
        words = self._generated_context_carrier_remainder(row)
        if words is None:
            words = normalize_content_value(row.get("content"))
        if stored.get("content") == words or self._own_file_holds(stored, words):
            return True  # a mark in it is only quoted
        read = self._text_prepared_from(stored)
        if read is None or extract_externalized_ref(words) or extract_externalized_ref(read):
            return False
        try:
            return (self._message_replay_identity(dict(row, content=words), strip_carrier=False)
                    == self._message_replay_identity(dict(stored, content=read), stored_row=True))
        except RecursionError:  # a pasted text that looks like very deep JSON
            return False

    def _prepared_rows_represented(self, removed, anchored, dependents, coverage, witnesses):
        """Check each removed host row against the prepared leaf's sources."""
        full_map = self._compress_run.store_ids_by_message_id or {}
        represented = set(coverage)
        claimed = {id(row): ids for row, ids in anchored or () if ids}
        for row in removed:
            row_id = id(row)
            if row_id in dependents:
                continue
            # Replay identity can replace the whole row with the marker's payload.
            if _has_embedded_payload_marker(row.get("content")) and not self._marker_text_is_represented(
                    row, full_map.get(row_id), represented):
                return False
            witness = witnesses.get(row_id, ())
            if witness is None or not represented.issuperset(witness):
                return False
            if full_map.get(row_id) in represented:
                continue
            if (ids := claimed.get(row_id)) and represented.issuperset(ids):
                continue
            # A row Hermes joined, stored in parts only, which are its text word for word: every part is a source of the leaf
            # or of an earlier summary of this session.
            if (ids := self._host_uid_joined_parts([row]).get(row_id)) and (
                    not (rest := ids - represented) or rest <= self._dag.covered_leaf_source_ids(self._session_id, sorted(rest))):
                continue
            if not self._retained_escape_covered_view(row):
                return False
        return True

    def _prepared_chunk_consumption(self, chunk, working_messages, accounted_ids, dependent_reply_message_ids, *,
                                    prepared_end: int | None = None, fresh_tail_start: int | None = None,
                                    detail: _PreparedLeafRefusal | None = None, k: int = 0):
        """(summary lineage ids, consumed ids) of a leaf over ``chunk``, built as the leaf loop builds its input and
        claims; None when no leaf can start there. The loop's store-complete state is restored afterwards."""
        saved = getattr(self, "_store_complete_excluded", []), getattr(self, "_store_complete_cut", False)
        saved_diagnostics = (getattr(self, "_store_complete_blocked", None),
                             getattr(self, "_store_complete_empty_reason", ""), getattr(self, "_store_complete_escaped", []),
                             getattr(self, "_store_complete_order", {}), getattr(self, "_store_complete_hole", None))
        recognize = uid_recognition_enabled(self)
        saved_substitutes = getattr(self, "_store_complete_substitutes", {}) if recognize else None
        selected_input = [message for message in chunk if id(message) not in dependent_reply_message_ids]
        initial_exclusions = []
        self._store_complete_excluded, self._store_complete_cut = initial_exclusions, False
        if recognize:
            self._store_complete_substitutes = {}
        consumption = None
        none_reason = "empty_input"
        try:
            witnesses = {}
            anchored_input = self._identity_anchor_summary_input(
                selected_input, self._compress_run.store_ids_by_message_id, working_messages, chunk,
                budget=max(1, int(self._config.leaf_chunk_tokens)), accounted_ids=list(accounted_ids),
                prepared_witnesses=witnesses, prepared_end=prepared_end, fresh_tail_start=fresh_tail_start,
            )
            if anchored_input == []:
                return None
            summary_input_chunk, sources, anchor_claims = self._leaf_summary_input(anchored_input, selected_input)
            if not summary_input_chunk:
                none_reason = "empty_summary_input"
                return None
            _, _, removed, lineage, consumed = self._leaf_consumption(
                chunk, summary_input_chunk, sources, anchored_input, anchor_claims, dependent_reply_message_ids,
            )
            if prepared_end is not None and not self._prepared_host_group_intact(
                removed, working_messages, anchored_input,
            ):
                none_reason = "removed_tool_group"
                return None
            if not self._prepared_rows_represented(
                removed, anchored_input, dependent_reply_message_ids, lineage, witnesses,
            ):
                none_reason = "row_unrepresented"
                return None
            # #1142 r3/r4: an unmapped start must resolve to durable rows the prepared leaf read.
            full_map = self._compress_run.store_ids_by_message_id or {}
            claiming = {id(m) for m, claims in anchored_input or () if claims}
            if selected_input and id(selected_input[0]) not in full_map and id(selected_input[0]) not in claiming:
                first_ids = self._get_store_ids_for_messages([selected_input[0]], full_map)
                if not first_ids and self._generated_context_carrier_remainder(selected_input[0]) is not None:
                    first_identity = self._message_replay_identity(self._leaf_summary_input(None, selected_input[:1])[0][0])
                    first_ids = [store_id for message in summary_input_chunk
                                 if self._message_replay_identity(message) == first_identity
                                 for store_id in anchor_claims.get(id(message), ())]
                if not first_ids or not set(first_ids).issubset(consumed):
                    none_reason = "first_row_unclaimed"
                    return None
            consumption = lineage, consumed
            return consumption
        finally:
            if detail is not None:
                with detail.guard() as capture:
                    if capture and logger.isEnabledFor(logging.INFO):
                        # A completed consumption appears in the log only if it failed the match.
                        detail.tried.append((k, "unequal" if consumption is not None else f"none:{none_reason}"))
                        if detail.probe is None or (detail.probe.consumption is None and consumption is not None):
                            probe = _PreparedLeafProbe(consumption, none_reason if consumption is None else "")
                            # The walk replaces the exclusions list on entry. If it was bypassed, its
                            # diagnostics can still refer to the preceding probe or leaf.
                            if self._store_complete_excluded is not initial_exclusions:
                                self._capture_prepared_leaf_walk(probe)
                                if probe.hole is not None and probe.hole == saved_diagnostics[-1]:
                                    # The walk does not say whether it wrote the same hole id again.
                                    probe.hole = "na"
                            detail.probe = probe
            self._store_complete_excluded, self._store_complete_cut = saved
            (self._store_complete_blocked, self._store_complete_empty_reason, self._store_complete_escaped,
             self._store_complete_order, self._store_complete_hole) = saved_diagnostics
            if recognize:
                self._store_complete_substitutes = saved_substitutes

    def _capture_prepared_leaf_walk(self, probe: _PreparedLeafProbe) -> None:
        probe.blocked_row = getattr(self, "_store_complete_blocked", None)
        probe.excluded = len(self._store_complete_excluded)
        probe.walk_empty_reason = getattr(self, "_store_complete_empty_reason", "")
        probe.hole = getattr(self, "_store_complete_hole", None)

    def _log_prepared_leaf_refusal(self, site, leaf, working_messages, candidate_raw, mapped, fresh_tail_start, bounds,
                                   detail: _PreparedLeafRefusal) -> None:
        probe = detail.probe or _PreparedLeafProbe()
        covered = leaf.covered_store_ids
        k_high, k_low = bounds
        high_id = mapped[k_high] if k_high < len(mapped) else None
        high_has_uid = k_high < len(candidate_raw) and bool(candidate_raw[k_high].get("message_uid"))
        lineage, consumed = probe.consumption if probe.consumption is not None else ((), None)
        first_diff, diff_side = None, "none"
        if consumed is not None:
            for slice_id, consumed_id in zip_longest(covered, consumed):
                if slice_id == consumed_id:
                    continue
                if slice_id is not None and slice_id not in consumed:
                    first_diff, diff_side = slice_id, "slice_only"
                elif consumed_id is not None and consumed_id not in covered:
                    first_diff, diff_side = consumed_id, "consumed_only"
                else:
                    first_diff, diff_side = slice_id, "order"
                break

        full_map = self._compress_run.store_ids_by_message_id or {}
        host_store_ids = [full_map.get(id(message)) for message in working_messages]
        diff_index, diff_has_uid, role = None, False, "na"
        if first_diff is not None:
            if first_diff in host_store_ids:
                diff_index = host_store_ids.index(first_diff)
                diff_row = working_messages[diff_index]
                role = diff_row.get("role")
                diff_has_uid = bool(diff_row.get("message_uid"))
            elif probe.blocked_row and probe.blocked_row[0] == first_diff:
                role = probe.blocked_row[1]
            else:
                row = self._store.connection.execute(
                    "SELECT role FROM messages WHERE store_id = ?", (first_diff,),
                ).fetchone()
                if row is not None:
                    role = row[0]
            if role not in ("user", "assistant", "tool", "system", "developer", "function"):
                role = "na"

        empty_reason = probe.none_reason or "none"
        if probe.walk_empty_reason == "leaf input cannot form a contiguous stored prefix":
            empty_reason = "contiguity"
        elif probe.walk_empty_reason.startswith("leaf input has no stored source rows"):
            empty_reason = "no_stored_sources"
        elif probe.walk_empty_reason:
            empty_reason = "na"

        def span(ids):
            return f"{ids[0]}..{ids[-1]}/{len(ids)}" if ids else "none"

        hidden_ids = set(covered).difference(host_store_ids)
        prefix = mapped[:k_high]
        unmapped_count = prefix.count(None)
        logger.info(
            "LCM prepared leaf refusal detail: site=%s slice=%s frontier=%d candidate_rows=%d fresh_tail_start=%s "
            "k_high=%d k_low=%d k_high_mapped_id=%s k_high_has_uid=%d tried=%s consumed=%s lineage_n=%s first_diff=%s "
            "diff_side=%s diff_role=%s diff_host_index=%s diff_mapped=%d diff_has_uid=%d unmapped_in_prefix=%d "
            "mapped_above_slice_in_prefix=%d hidden_in_slice=%d blocked=%d excluded=%d empty_reason=%s hole=%s",
            site, span(covered), leaf.start_frontier, len(mapped),
            fresh_tail_start if fresh_tail_start is not None else "na",
            k_high, k_low, high_id if high_id is not None else "none", high_has_uid,
            _format_prepared_leaf_tried(detail.tried), span(consumed), len(lineage) if consumed is not None else "na",
            first_diff if first_diff is not None else "none", diff_side, role,
            diff_index if diff_index is not None else "none", diff_index is not None, diff_has_uid,
            unmapped_count,
            # Include the boundary row. Strictly before k_high there are no above-slice mappings.
            sum(store_id is not None and store_id > covered[-1] for store_id in mapped[:k_high + 1]),
            len(hidden_ids), bool(probe.blocked_row), probe.excluded, empty_reason,
            probe.hole if probe.hole is not None else "none",
        )
        if unmapped_count:
            self._log_prepared_leaf_unmapped_rows(site, span(covered), candidate_raw, prefix, unmapped_count, hidden_ids)

    def _log_prepared_leaf_unmapped_rows(self, site, slice_span, candidate_raw, prefix, unmapped_count, hidden_ids):
        limited = len(hidden_ids) > 64
        hidden = []
        if hidden_ids and not limited:
            hidden = self._store.connection.execute(
                "SELECT store_id, role, content FROM messages WHERE store_id IN (SELECT value FROM json_each(?))",
                (json.dumps(sorted(hidden_ids)),),
            ).fetchall()

        emitted = 0
        for index, mapped_id in enumerate(prefix):
            if mapped_id is not None:
                continue
            row = candidate_raw[index]
            row_role, content, api_content = row.get("role"), row.get("content"), row.get("api_content")
            role = row_role if row_role in ("user", "assistant", "tool", "system", "developer", "function") else "na"
            is_text = isinstance(content, str)
            content_kind = "str" if is_text else "list" if isinstance(content, list) else "other"
            display_kind = row.get("display_kind")
            if display_kind is None:
                display_kind = "none"
            elif not isinstance(display_kind, str) or display_kind not in _REFUSAL_LOG_DISPLAY_KINDS:
                display_kind = "other"  # only a known host kind is printed: the field is host data

            prefixes = []
            equal_count = -1 if limited else 0
            if is_text:
                for store_id, stored_role, stored_text in hidden:
                    if stored_role != row_role or not isinstance(stored_text, str):
                        continue
                    if stored_text == content:
                        equal_count += 1
                    elif 0 < len(stored_text) < len(content) and content.startswith(stored_text):
                        prefixes.append(store_id)
            logger.info(
                "LCM prepared leaf refusal unmapped row: site=%s slice=%s prefix_index=%d role=%s "
                "content_kind=%s content_len=%d has_uid=%d has_api_content=%d api_len=%d display_kind=%s "
                "hidden_prefix_n=%d hidden_prefix_id=%s hidden_equal_n=%d",
                site, slice_span, index, role, content_kind, len(content) if is_text else -1,
                bool(row.get("message_uid")), "api_content" in row,
                len(api_content) if isinstance(api_content, str) else -1, display_kind,
                -1 if limited else len(prefixes), prefixes[0] if len(prefixes) == 1 else "none", equal_count,
            )
            emitted += 1
            if emitted == 8:
                break
        if unmapped_count > emitted:
            logger.info("LCM prepared leaf refusal unmapped rows omitted: site=%s slice=%s omitted=%d",
                        site, slice_span, unmapped_count - emitted)

    def _reject_prepared_chain(self, leaf, reason: str, new_leaf_helps: bool = False, *, keep_suffix=False) -> None:
        """#787: reject the chain unless a shorter foreground leaf can leave the suffix for preparation."""
        db_path, conversation_id = str(self._store.db_path), str(self._conversation_id or "")
        chain = leaf_prep.ready_chain(db_path, conversation_id, leaf.start_frontier) or [leaf]
        if new_leaf_helps and keep_suffix:
            chain = chain[:1]
        leaf_prep.reject(db_path, conversation_id, chain, reason)
        leaf_prep.note_refused_piece(leaf, new_leaf_helps)
        if (budget := self._foreground_budget) is not None:
            work_of(budget)["pieces_refused"] += len(chain)
        logger.info("LCM prepared leaf promotion rejected: reason=%s leaves=%d", reason, len(chain))

    def _prepared_leaf_summary(self, leaf):
        """#787: the summariser step for a matched prepared leaf: its stored summary over the whole input, no call
        (the worker keeps a level 3 leaf only when it is the verbatim source)."""
        def summarize(chunk, **_kwargs):
            self._last_leaf_summary_model, self._last_leaf_level_3_verbatim = leaf.model, leaf.level == 3
            return chunk, count_messages_tokens(chunk), leaf.summary, leaf.level, 0
        return summarize

    def _prepared_leaf_for_publication(self, selected):
        prepared = selected.prepared
        if origin_tags_enabled(self._config) and isinstance(prepared, leaf_prep._AnnotatedPreparedLeaf):
            try:
                groups = self._selected_leaf_source_ids(selected)
                user_groups = {
                    id(message): groups[id(message)] for message in selected.summary_input_chunk
                    if message.get("role") == "user"
                } if any(groups.values()) else {}
                return replace(prepared, promotion_user_groups=user_groups)
            except Exception as exc:
                warn_summary_annotation("selected leaf stamps", exc)
        return prepared

    def _prepared_leaf_revalidation(self, leaf):
        """#787 (D-4): check covered rows, route, sender tags and times in the publication transaction."""
        def revalidate(conn) -> None:
            if leaf_prep.route_fingerprint(self._config) != leaf.route_fingerprint:
                raise leaf_prep.PromotionRejected("route_fingerprint_mismatch")
            if leaf_prep.committed_coverage_digest(conn, leaf.covered_store_ids) != leaf.coverage_digest:
                raise leaf_prep.PromotionRejected("coverage_digest_mismatch")
            if origin_tags_enabled(self._config):
                user_groups = getattr(leaf, "promotion_user_groups", None)
                if user_groups is None:
                    raise leaf_prep.PromotionRejected("origin_changed")
                try:
                    database = str(self._store.db_path)
                    origins = SenderOrigins(
                        conn if database == ":memory:" else database, leaf.conversation_id,
                        platforms=self._config.summary_sender_platforms,
                    )
                    current_origins = leaf_prep.committed_user_origins(conn, user_groups, origins)
                    if current_origins and not summary_policy_context(self._config, merge=False):
                        current_origins = ()
                except Exception as exc:
                    warn_summary_annotation("selected leaf stamps", exc)
                    raise leaf_prep.PromotionRejected("origin_changed") from exc
                if current_origins != getattr(leaf, "user_origins", ()):
                    raise leaf_prep.PromotionRejected("origin_changed")
            if getattr(self._config, "summary_input_stamps", False):
                prepared_times = getattr(leaf, "stamp_times", None)
                if prepared_times is not None:
                    try:
                        source_ids = [store_id for store_id, _, _ in prepared_times]
                        current_times = committed_stamp_times(conn, source_ids)
                    except Exception as exc:
                        warn_summary_annotation("prepared stamp revalidation", exc)
                        raise leaf_prep.PromotionRejected("stamps_changed") from exc
                    if current_times != prepared_times:
                        raise leaf_prep.PromotionRejected("stamps_changed")
        return revalidate

    def _other_window_publication_backoff(
        self, working_messages: List[Dict[str, Any]],
    ) -> LifecycleOtherWindowConflictError | None:
        """Skip only while the current view still maps to rows from the ownership refusal."""
        if self._session_owner_backoff is None:
            return None
        session, conversation, other_conversation, store_ids = self._session_owner_backoff
        if (session, conversation) == (self._session_id, self._conversation_id):
            try:
                provisional_sessions = [session, *self._rotation_predecessor_session_ids(session)]
                conflict_sessions = provisional_sessions if conversation in provisional_sessions else [session]
                if not self._current_binding_is_delegate():
                    mapped = store_ids.intersection(self._get_store_id_map_for_messages(working_messages).values())
                    if mapped and self._store.connection.execute(
                        "SELECT 1 FROM json_each(?) AS source CROSS JOIN messages AS m "
                        "WHERE m.store_id = source.value AND m.session_id IN (SELECT value FROM json_each(?)) "
                        "AND m.conversation_id = ? "
                        "AND EXISTS (SELECT 1 FROM lcm_lifecycle_state WHERE conversation_id = m.conversation_id) "
                        "LIMIT 1",
                        (json.dumps(sorted(mapped)), json.dumps(conflict_sessions), other_conversation),
                    ).fetchone():
                        return LifecycleOtherWindowConflictError(other_conversation, store_ids)
            except sqlite3.Error:
                logger.debug("LCM could not recheck the competing conversation's publication conflict", exc_info=True)
        self._session_owner_backoff = None
        return None

    def _fail_open_after_publication_failure(
        self,
        active_context: List[Dict[str, Any]],
        exc: BaseException,
        *,
        compress_started: float,
        threshold_full_sweep_active: bool,
        recovery_assembly_cap: int | None,
        leaf_passes: int,
        condensation_passes: int = 0,
        context_is_assembled: bool = False,
    ) -> List[Dict[str, Any]]:
        """Return a replay-safe active view after publication cannot finish."""
        if self._compress_binding_changed():
            return active_context
        self._store.rollback_pending_write()
        self._compress_dropped_ignored_rows = False  # #1013: no proof outlives a rolled-back publication
        fallback = active_context
        if recovery_assembly_cap is not None and not context_is_assembled:
            leading_anchor_count = self._leading_anchor_count(active_context)
            fallback = self._assemble_overflow_recovery_context(
                active_context[0] if leading_anchor_count else None,
                active_context[leading_anchor_count:],
                assembly_cap_override=recovery_assembly_cap,
                preserve_latest_user=True,
                **(
                    {"retained_user_message": active_context[1]}
                    if leading_anchor_count == 2
                    else {}
                ),
            )
        self._last_compression_status = "error"
        warn = True
        binding_changed = isinstance(exc, LifecycleBindingChangedError)
        if binding_changed:
            failure_reason, noop_reason = (
                "lifecycle_binding_changed",
                "summary publication lost its lifecycle binding"
            )
        elif isinstance(exc, LifecycleOtherWindowConflictError):
            failure_reason = exc.reason
            noop_reason = (
                "Rows of this session are owned by another conversation. "
                "This window cannot summarize those rows. "
                "Only one window should compact a session (issue 1250)."
            )
            other = exc.other_conversation_id
            backoff = (self._session_id, self._conversation_id, other, exc.store_ids)
            if backoff != self._session_owner_backoff:
                try:
                    if not self._current_binding_is_delegate():
                        self._session_owner_backoff = backoff
                except sqlite3.Error:
                    logger.debug("LCM could not check delegate identity for publication back-off", exc_info=True)
            warning_key = (self._session_id, other)
            if warning_key not in self._session_owner_warning_keys:
                self._session_owner_warning_keys.add(warning_key)
                logger.warning("LCM summary publication refused (failure=publication_invariant_conflict "
                               "reason=%s, session=%s, "
                               "other_conversation=%s, rows=%d). %s",
                               failure_reason, self._session_id, other, exc.row_count, noop_reason)
            warn = False
        elif isinstance(exc, LifecyclePublicationConflictError):
            failure_reason, noop_reason = (
                "publication_invariant_conflict",
                "summary publication could not prove contiguous source coverage"
            )
        else:
            failure_reason, noop_reason = (
                "sqlite_publication_locked",
                "summary publication blocked by SQLite lock"
            )
        self._last_compression_noop_reason = noop_reason
        self._survival_fit_reason = failure_reason
        self._ingest_cursor = len(fallback)
        self._ingest_cursor_needs_reconcile = False
        self._last_compaction_duration_ms = (
            time.perf_counter() - compress_started
        ) * 1000.0
        if recovery_assembly_cap is not None:
            self._last_overflow_recovery_failed = (
                getattr(self, "_recovery_floor_shortfall", False)
                or count_messages_tokens(fallback) > recovery_assembly_cap + self._kept_reply_tokens(fallback)
            )
        if threshold_full_sweep_active:
            self._last_threshold_full_sweep = {
                **self._last_threshold_full_sweep,
                "status": "error",
                "leaf_passes": leaf_passes,
                "condensation_passes": condensation_passes,
                "total_passes": leaf_passes + condensation_passes,
                "duration_ms": round(self._last_compaction_duration_ms, 3),
                "stop_reason": failure_reason,
            }
        if warn:
            logger.warning(
                "LCM summary publication could not finish; preserving replay-safe "
                "context (reason=%s, code=%s, name=%s, detail=%s)",
                failure_reason,
                getattr(exc, "sqlite_errorcode", None),
                getattr(exc, "sqlite_errorname", None),
                str(exc)[:500],  # #519: the raise site's ids (never message content)
            )
        return fallback

    def _assemble_committed_compaction_context(
        self,
        working_messages: List[Dict[str, Any]],
        anchor_source_messages: List[Dict[str, Any]],
        recovery_assembly_cap: int | None,
        persist: bool = True,
        choose_stub_replay: Callable | None = None,
    ) -> List[Dict[str, Any]]:
        """Assemble and register replay proof for every committed leaf (``persist=False``: a no-write trial)."""
        leading_anchor_count = self._leading_anchor_count(working_messages)
        system = working_messages[0] if leading_anchor_count else None
        tail = working_messages[leading_anchor_count:]
        retained = {"retained_user_message": working_messages[1]} if leading_anchor_count == 2 else {}
        anchor_leading_count = self._leading_anchor_count(anchor_source_messages)
        self._pending_context_anchor_messages = anchor_source_messages[anchor_leading_count:]
        no_write = None if persist else ingest_payload_writes.set(False)  # #726: sanitizing writes no payload file
        try:
            assembled = self._assemble_context(
                system,
                tail,
                assembly_cap_override=recovery_assembly_cap,
                **({} if persist else {"persist": False}),  # the leaf path's call is unchanged
                **({"_choose_stub_replay": choose_stub_replay} if choose_stub_replay is not None else {}),
                **retained,
            )
            # Stub-first uses sys.maxsize to prevent tail eviction, outside forced recovery.
            if recovery_assembly_cap not in (None, sys.maxsize) and persist:
                newest_user = next((row for row in reversed(tail) if row.get("role") == "user"), None)
                if (
                    not any(row.get("role") not in {"system", "tool"} for row in assembled)
                    or (newest_user is not None and not self._assembled_keeps_newest_user(
                        assembled, newest_user, working_messages,
                    ))
                ):
                    self._recovery_floor_shortfall = True
                    logger.warning(
                        "LCM overflow recovery: leaf assembly at cap=%d lost conversation context; using recovery floor",
                        recovery_assembly_cap,
                    )
                    return self._assemble_overflow_recovery_context(
                        system, tail, assembly_cap_override=recovery_assembly_cap, preserve_latest_user=True, **retained,
                    )
            return assembled
        finally:
            self._pending_context_anchor_messages = None
            if no_write is not None:
                ingest_payload_writes.reset(no_write)

    def _assembled_keeps_newest_user(self, assembled, newest_user, source_rows) -> bool:
        content = newest_user.get("content")
        older = [row for row in source_rows if row is not newest_user and row.get("role") == "user"]
        repeated = any(row.get("content") == content for row in older)
        identity = next(
            ((key, newest_user[key]) for key in ("store_id", "message_uid")
             if newest_user.get(key) and all(row.get(key) != newest_user[key] for row in older)),
            None,
        )
        # A same-turn recovery can receive the previous assembly's objective row.
        carried = self._preserved_objective_context_content(newest_user).lstrip()
        objective = carried
        if carried:
            objective, _, _ = self._split_preserved_objective_summary_suffix(carried)
            request = objective.removeprefix(_PRESERVED_OBJECTIVE_CONTEXT_PREFIX).removeprefix("\n")
            repeated = repeated or any(
                row.get("content") == request
                or self._split_preserved_objective_summary_suffix(
                    self._preserved_objective_context_content(row).lstrip(),
                )[0] == objective
                for row in older
            )
        elif isinstance(content, str) and content:
            objective = f"{_PRESERVED_OBJECTIVE_CONTEXT_PREFIX}\n{content}"
        for row in reversed(assembled):
            if row.get("role") != "user":
                continue
            if row is newest_user or (identity is not None and row.get(identity[0]) == identity[1]):
                return True
            if repeated:
                continue  # Equal text alone cannot identify a repeated turn.
            if carried and not request.strip():
                continue
            if objective:
                preserved = self._preserved_objective_context_content(row).lstrip()
                if carried:
                    preserved, _, _ = self._split_preserved_objective_summary_suffix(preserved)
                if preserved == objective or (not carried and preserved.startswith(objective + "\n\n---\n\n")):
                    return True
            if (row.get("display_metadata") or {}).get("model_only"):
                continue
            rendered = row.get("content")
            if rendered == content:
                return True
            # Assembly can prepend a summary or generated context to this user turn.
            if isinstance(content, str) and isinstance(rendered, str) and rendered.endswith("\n\n" + content):
                return True
            if isinstance(rendered, list) and rendered[1:] == (content if isinstance(content, list) else [content]):
                return True
        return False

    def _splice_stub_replay(self, messages, assembled, summary, carried_tail):
        """Use the host's rows when assembly proved the same replay with tool stubs."""
        head_index = 1 if messages and messages[0].get("role") == "system" else 0
        split = carried_tail is not None and len(messages) == len(assembled) + 1
        if split:
            if (summary is None or len(assembled) <= head_index
                    or not self._is_verified_replay_scaffold_message(messages[head_index])
                    or assembled[head_index].get("content") != f"{summary['content']}\n\n{carried_tail['content']}"):
                return None
            assembled = [*assembled[:head_index], summary, carried_tail, *assembled[head_index + 1:]]
        if len(messages) != len(assembled):
            return None

        spliced = []
        for index, (original, rendered) in enumerate(zip(messages, assembled)):
            comparison = rendered
            if index == 0 and original.get("role") == "system" and rendered.get("role") == "system":
                if rendered.get("content") == self._append_lcm_note_to_content(original.get("content")):
                    comparison = {**rendered, "content": original.get("content")}
            if index == head_index and (
                carried_tail is not None
                or (head_index == 1 and summary is not None and rendered.get("content") == summary["content"]
                    and self._is_verified_replay_scaffold_message(original))
            ):
                # The renderer may use a different UID for the generated row. Keep the host occurrence.
                comparison = {**comparison, "message_uid": original.get("message_uid")}
                original_for_comparison = {**original, "message_uid": original.get("message_uid")}
            else:
                original_for_comparison = original
            if self._compression_rows_equal(comparison, original_for_comparison):
                spliced.append(original)
                continue
            content = rendered.get("content")
            if (
                original.get("role") != "tool"
                or not is_externalized_placeholder(text_content_for_pattern_matching(content) or "")
                or is_externalized_placeholder(text_content_for_pattern_matching(original.get("content")) or "")
            ):
                return None
            replacement = {**original, "content": content}
            if rendered != replacement:
                return None
            spliced.append(replacement)
        return spliced if any(a is not b for a, b in zip(spliced, messages)) else None

    def _choose_stub_replay(self, messages, cap, overhead, target, assembled, summary, carried_tail):
        replay = self._splice_stub_replay(messages, assembled, summary, carried_tail)
        if (
            replay is None or self._survival_measure(replay) + overhead > target
            or (cap is not None and count_messages_tokens(replay) > cap)
        ):
            return None
        return replay

    @payload_lookup_scope()
    def _stub_first_exit(
        self,
        messages: List[Dict[str, Any]],
        working_messages: List[Dict[str, Any]],
        anchor_source_messages: List[Dict[str, Any]],
        pressure_messages: List[Dict[str, Any]],
        observed_tokens: int,
        *,
        depth_target_tokens: int = 0,
        fallback_state: _CompressionState | None = None,
    ) -> Optional[List[Dict[str, Any]]]:
        """#671: the list the leaf path returns when no leaf runs (summary prefix, externalized placeholders, the
        aged stub tier), assembled without a model call, when the survival fit's host measure puts it at or under
        min(threshold - leaf chunk, 0.95 x threshold), lowered to int(ratio x threshold) by a set
        ``stub_first_exit_target_ratio`` or further capped by the active depth target; else None. No row is
        deleted: the rows no leaf summarised stay stored and are recorded as backlog."""
        if not (self._config.large_output_active_replay_stubbing_enabled
                and self._config.large_output_externalization_enabled):
            return None
        threshold = int(self.threshold_tokens or 0)
        # Larger pieces must not turn a free exit into a paid leaf, even when the depth target is inactive.
        chunk = min(int(self._config.leaf_chunk_tokens), _FREE_EXIT_CHUNK_TOKENS)
        target = min(threshold - chunk, int(threshold * _RECOVERY_THRESHOLD_SHARE))
        ratio = getattr(self._config, "stub_first_exit_target_ratio", 0.0)
        if 0 < ratio <= 1:  # 0 (unset) keeps the built-in target; a ratio only ever lowers it
            target = min(target, int(threshold * ratio))
        if depth_target_tokens and fallback_state is None:
            target = min(target, depth_target_tokens)
        if target <= 0:
            return None
        leading = self._leading_anchor_count(working_messages)
        fresh_tail_start = self._fresh_tail_start(pressure_messages)
        start = leading  # the replayed summary prefix: assembly emits it again from the DAG
        while start < fresh_tail_start and (
            self._is_regenerated_context_message(working_messages[start])
            if self._compress_occurrences is None
            else self._compress_occurrences.get(id(working_messages[start]), (None, ()))[1] is None
        ):
            start += 1
        kept = working_messages[start:]
        remainder = self._generated_context_carrier_remainder(kept[0]) if kept else None
        if remainder is not None:  # a carrier's summary prefix is assembly's to emit once: keep only its user row
            kept = [{**kept[0], "content": remainder}, *kept[1:]]  # (the #650 survival-fit split)
        rows = self._drop_preexisting_generated_ignored_dependent_eof_replies(
            working_messages[:leading] + kept,
            self._load_generated_ignored_dependent_reply_records(),
        )
        cap = self._effective_assembly_token_cap()
        # Only free cuts count: an assembly cap must not drop unsummarised rows to reach the target. The trial
        # writes nothing; a taken exit assembles once more with the writes.
        override = None if cap is None else sys.maxsize
        overhead = self._survival_host_overhead(messages, observed_tokens)
        if fallback_state is not None and fallback_state.prompt_overhead:
            # The survival ceiling distrusts very large observations. A free exit must still pay
            # for everything the host actually added or even an unchanged list can appear to fit.
            overhead = max(overhead, fallback_state.prompt_overhead)
        # Prefer a splice that fits the depth target. If the regular rendering fits there instead,
        # it can exit now. Otherwise keep the existing, less restrictive zero-leaf fallback.
        trial_target = min(target, depth_target_tokens) if fallback_state is not None else target
        candidate = self._assemble_committed_compaction_context(
            rows, anchor_source_messages, override, persist=False,
            choose_stub_replay=partial(self._choose_stub_replay, messages, cap, overhead, trial_target),
        )
        candidate_tokens = trial_tokens = self._survival_measure(candidate) + overhead
        if trial_target < target and trial_tokens > target:
            # The depth chooser may have rejected a host splice that fits the ordinary target.
            candidate = self._assemble_committed_compaction_context(
                rows, anchor_source_messages, override, persist=False,
                choose_stub_replay=partial(self._choose_stub_replay, messages, cap, overhead, target),
            )
            candidate_tokens = self._survival_measure(candidate) + overhead
        if (
            candidate_tokens > target
            or (cap is not None and count_messages_tokens(candidate) > cap)
            or self._committed_replay_drops(working_messages, start, **(
                {"uid_first": False} if uid_recognition_enabled(self) else {}))[0]  # #457
        ):
            return None
        if fallback_state is not None and depth_target_tokens < target:
            # Keep the validated free cuts; write their assembly only if no leaf lands.
            fallback_state.stub_first_fallback = partial(
                self._finalize_stub_first_exit, rows, anchor_source_messages, observed_tokens, cap, overhead, target,
                messages=messages,
            )
            if trial_tokens > depth_target_tokens:
                return None
            target = depth_target_tokens
        return self._finalize_stub_first_exit(
            rows, anchor_source_messages, observed_tokens, cap, overhead, target, messages=messages,
        )

    @payload_lookup_scope()
    def _finalize_stub_first_exit(self, rows, anchor_source_messages, observed_tokens, cap, overhead, target, *,
                                  messages):
        if self._compress_binding_changed():
            return None
        override = None if cap is None else sys.maxsize
        # #726: a write that fails in the final assembly keeps a full result; re-check the list it returns.
        keys = [self._folded_tail_lineage_metadata_key(), self._active_replay_snapshot_metadata_key()]
        saved = [self._store.read_metadata_json(key) for key in keys]
        pending = list(getattr(self, "_pending_emission_candidates", None) or [])
        candidate = self._assemble_committed_compaction_context(
            rows, anchor_source_messages, override,
            choose_stub_replay=partial(self._choose_stub_replay, messages, cap, overhead, target),
        )
        after = self._survival_measure(candidate) + overhead
        if after > target or (cap is not None and count_messages_tokens(candidate) > cap):
            for key, value in zip(keys, saved):
                self._write_compaction_metadata(key, json.dumps(value, sort_keys=True), skip_unchanged=True)
            self._pending_emission_candidates = pending
            logger.warning("LCM stub-first exit: the final assembly missed the target (tokens=%d, target=%d); "
                           "taking the normal path", after, target)
            return None
        backlog_rows = len(self._raw_backlog_messages(rows))
        self._refresh_raw_backlog_debt(rows, observed_tokens=observed_tokens)
        self._ingest_cursor = len(candidate)
        self._last_compression_status = "sanitized"
        self._last_compression_noop_reason = ""
        self._note_fresh_tail_pressure_relieved()
        self._write_generated_ignored_placeholder_hash_counts(
            self._generated_placeholder_digest_budget_for_active_replay(candidate)
        )
        self._write_generated_ignored_placeholder_hash_ordinals(
            self._generated_placeholder_digest_ordinals_for_active_replay(candidate)
        )
        self._stub_first_exit_now = self._last_stub_first_exit = {
            "tokens_before": int(observed_tokens or 0),
            "tokens_after": int(after),
            "target_tokens": target,
            "backlog_rows": backlog_rows,
        }
        return candidate

    def _use_stub_first_fallback(self, state: _CompressionState) -> Optional[List[Dict[str, Any]]]:
        if (state.leaf_passes or not state.stub_first_fallback
                or self._compress_binding_changed() or self._compaction_is_closing()):
            return None
        stub_first_sweep = self._last_threshold_full_sweep.copy()
        fallback, state.stub_first_fallback = state.stub_first_fallback, None
        exited = fallback()
        if exited is not None:
            self._no_progress_candidate = self._compress_dropped_ignored_rows = state.budget.selected = False
            if state.budget.hung_route is not None:
                self._hung_summary_strike = (self._hold_conversation_key(), state.budget.hung_route)
            stub_first_sweep.update(
                status="partial", stop_reason="stub_first_exit", tokens_after=count_messages_tokens(exited),
                duration_ms=round((time.perf_counter() - state._compress_started) * 1000.0, 3),
            )
            try:  # the exit is committed: a failed status read must not turn it into a fail-open
                stub_first_sweep["summary_prefix_tokens_after"] = self._summary_frontier_tokens()
            except Exception:
                logger.debug("LCM stub-first exit: summary prefix read failed", exc_info=True)
            self._last_threshold_full_sweep = stub_first_sweep
        return exited

    def _stored_publication_filter_exclusions(
        self,
        expected_frontier: int,
        covered_end: int,
        already_proven_store_ids: List[int],
        initial_proofs: Dict[int, Any],
        carried_ranges: List[tuple[str, int, int]] | None = None,
        *,
        store_complete: bool = True,
    ) -> Dict[int, Any]:
        proven = {int(store_id) for store_id in already_proven_store_ids}
        proofs = dict(initial_proofs)
        scan_ranges = [(self._session_id, expected_frontier, covered_end)]
        scan_ranges.extend(
            (source, max(expected_frontier, start), min(covered_end, end))
            for source, start, end in (carried_ranges or [])
        )
        conn = self._store.connection
        provisional_owners = (provisional_publication_owners(
            conn, self._conversation_id, self._session_id, store_complete=store_complete,
        ) if self._config.ignore_message_patterns else {})
        for source_session_id, range_start, range_end in scan_ranges:
            provisional_ids = set()
            if (owners := provisional_owners.get(source_session_id)) and range_start < range_end:
                provisional_ids = {row[0] for row in select_unpublished_provisional_rows(
                    conn, "store_id", source_session_id, owners, range_start, range_end,
                )}
            after_store_id = range_start
            while after_store_id < range_end:
                rows = self._store.get_session_messages_after(
                    source_session_id,
                    after_store_id=after_store_id,
                )
                if not rows:
                    break
                for row in rows:
                    store_id = int(row.get("store_id") or 0)
                    if store_id > range_end:
                        break
                    if (
                        store_id not in proven
                        and store_id not in proofs
                        and (store_id in provisional_ids
                             or str(row.get("conversation_id") or "").strip() in ("", str(self._conversation_id or "")))
                        and self._matches_ignore_message_patterns(row, stored_row=True)
                    ):
                        proofs[store_id] = row.get("content")
                after_store_id = int(rows[-1].get("store_id") or after_store_id)
        return proofs

    @staticmethod
    def _plain_assistant_replay_text(row, *, stored_row=False):
        content = row.get("content")
        if (row.get("role") != "assistant" or not isinstance(content, str)
                or (not stored_row and row.get("tool_calls")) or row.get("tool_call_id") or _is_codex_interim(row)):
            return None
        text = content.strip()
        if _contains_sensitive_redaction(text):
            return None
        # The store serializes structured content as JSON.
        if stored_row and text.startswith(("[", "{")):
            try:
                if isinstance(json.loads(text), (list, dict)):
                    return None
            except json.JSONDecodeError:
                pass
            except (ValueError, RecursionError):
                return None
        if stored_row:
            cleaned = _clean_active_assistant_message(row)
            if cleaned is None and row.get("api_content"):
                return None
            return cleaned["content"].strip() if cleaned is not None else ""
        return text

    def _refused_assistant_run_start(self, text, raw_tail, upper):
        """Walk the assembly join backwards, retaining its contiguous raw span."""
        remaining = len(text)
        tool_results = set()
        seen_text = False
        for lower in range(upper - 1, -1, -1):
            row = raw_tail[lower]
            if row.get("role") == "tool":
                tool_results.add(str(row.get("tool_call_id") or "").strip())
                continue
            part = self._plain_assistant_replay_text(row, stored_row=True)
            calls = row.get("tool_calls") or ()
            # A stripped call must be part of a dropped tool group. At the end
            # of the run, tool results must belong to its last assistant row.
            if part is None or (calls and (not isinstance(calls, list) or any(
                not (call_id := _tool_call_id(call)) or call_id not in tool_results for call in calls
            ))) or (not seen_text and tool_results and not calls):
                break
            tool_results.clear()
            if not part and seen_text:
                continue
            if not part or not text.endswith(part, 0, remaining):
                break
            remaining -= len(part)
            if not remaining:
                return lower if seen_text else None
            # _merge_adjacent_assistant_messages joins the stripped nonempty
            # parts with a single newline. Empty parts add no separator.
            if text[remaining - 1] != "\n":
                break
            remaining -= 1
            seen_text = True
        return None

    def _match_refused_assistant_replay(self, working, raw_tail, *, carrier):
        """Match the suffix through the frontier, retaining every id a reply absorbed."""
        self._load_host_rewrite_overrides(raw_tail)
        upper = len(raw_tail)
        merged_ids = set()
        matched = []
        for offset in range(len(working) - 1, -1, -1):
            if upper == 0:
                return [], set()
            message, row = working[offset], raw_tail[upper - 1]
            try:
                exact = self._replay_row_admits(message, row, carrier=carrier and offset == 0)
            except RecursionError:
                return [], set()
            if exact:
                upper -= 1
            elif self._plain_assistant_replay_text(message):
                lower = self._refused_assistant_run_start(message["content"], raw_tail, upper)
                if lower is None:
                    return [], set()
                merged_ids.update(int(source["store_id"]) for source in raw_tail[lower:upper])
                upper = lower
            else:
                return [], set()
            matched.append(row)
        return matched[::-1], merged_ids

    def _match_replay_with_gaps(self, working, stored, spare, parts, *, carrier):
        """#3802: the run's rows when the store holds more than the list: what /undo or /retry took out of the chat stays
        stored. Read from the end; a row that is not in the list may be passed over only if it is in ``spare``.
        Returns the rows and every other id the run stands for, or two empties."""
        self._load_host_rewrite_overrides(stored)
        matched, passed, offset = [], set(), len(working) - 1
        try:
            for row in reversed(stored):
                if offset < 0:
                    break
                message, store_id = working[offset], int(row["store_id"])
                held = parts.get(id(message), set())
                if store_id in held or self._replay_row_admits(message, row, carrier=carrier and not offset):
                    matched.append(row)
                    passed |= held
                    offset -= 1
                elif store_id in spare:
                    passed.add(store_id)
                else:
                    return [], set()
        except RecursionError:
            return [], set()
        return (matched[::-1], passed) if offset < 0 else ([], set())

    def _match_replay_in_any_order(self, working, stored, covered):
        """#1162: the run's rows when a summary covers a message that was stored late: list and store hold the same messages in
        another order. Each needs a covered row of its own that says the same, and no row between them may be uncovered. Words
        behind a payload marker say more than the payload's row, which is all that the comparison sees (#3191)."""
        if any(_has_embedded_payload_marker(message.get("content")) for message in working):
            return []
        self._load_host_rewrite_overrides(stored)
        said, used, rows = {}, set(), []
        try:
            for row in stored:
                if int(row["store_id"]) in covered:
                    for form in self._stored_row_forms(row):
                        said.setdefault(form, []).append(row)
            for message in working:
                same = said.get(self._message_replay_identity(message, strip_carrier=False), [])
                while same and int(same[-1]["store_id"]) in used:
                    same.pop()
                if not same:
                    return []
                rows.append(same.pop())
                used.add(int(rows[-1]["store_id"]))
        except RecursionError:
            return []
        first = min(used, default=0)
        return rows if all(int(row["store_id"]) in covered for row in stored if int(row["store_id"]) > first) else []

    def _match_replay_by_host_id(self, working, stored, spare, parts, *, carrier):
        """#3802: the run's rows when the chat holds the same messages as the store in another order or form: a message sent
        into a running turn, a picture question, a stopped tool call whose result Hermes shows as a notice. Hermes' id names
        each message's rows; one that a leaf holds has to say what the message says now. A row that no leaf holds, listed or
        not, may only be the second copy of a tool call or result that a leaf holds: a restart stores a stopped one again."""
        uids = [message.get("message_uid") for message in working]
        known = [uid for uid in uids if _valid_uid(uid)]
        # The notice that Hermes puts in for the lost result of a cut tool call has no id.
        notices = [message.get("role") == "tool" and str(message.get("content")) in _STOPPED_TOOL_NOTICES for message in working]
        if (host_message_uid_mode() == "off" or not self._uid_recognition_allowed() or not known or len(set(known)) < len(known)
                or any(not _valid_uid(uid) and not notice for uid, notice in zip(uids, notices))
                or (key := self._host_uid_lineage_key()[0]) is None):
            return [], set()
        carried = working[0].get("_absorbed_message_uids") if carrier else ()  # the question our summary is joined to
        names = [{uid} if _valid_uid(uid) else set() for uid in uids]
        names[0].update(filter(_valid_uid, carried or ()))
        bound, by_id = self._store.host_uid_bindings_for(key, set().union(*names)), {int(row["store_id"]): row for row in stored}
        held = [{store_id for uid in names[offset] for store_id, _kind in bound.get(uid, ())} | parts.get(id(message), set())
                for offset, message in enumerate(working)]
        early = sorted(set().union(*held) - by_id.keys())  # under the summary the list shows: a sent message joined to a reply
        # A resumed parent cannot have covered its child's copies (#3304). Keep every actual source.
        if host_message_uid_mode() == "on" and (extra := set(early) - spare):
            other = self._store.get_batch_chunked(sorted(extra))
            early = [sid for sid in early if sid not in other or other[sid]["session_id"] == self._session_id]
        if not set(early) <= spare or len(older := self._store.get_batch_chunked(early)) < len(early):
            return [], set()
        self._load_host_rewrite_overrides(list(older.values()))
        by_id.update(older)
        def words(row):
            return tuple(str(row.get(name) or "") for name in ("role", "content", "tool_calls", "tool_call_id"))
        held_words = {words(row) for store_id, row in by_id.items()
                      if store_id in spare and (row.get("tool_calls") or row.get("tool_call_id"))}
        if any(words(row) not in held_words for store_id, row in by_id.items() if store_id not in spare):
            return [], set()
        rows = []
        for offset, message in enumerate(working):
            def said_by(store_id):
                return (self._replay_row_admits(message, by_id[store_id], carrier=carrier and not offset)
                        or self._host_uid_says_the_same(message, by_id[store_id])
                        or self._host_uid_shows_notice(message, by_id[store_id]))
            in_parts = parts.get(id(message))
            named = held[offset] or {store_id for store_id, row in by_id.items() if notices[offset]
                                     and not _valid_uid(uids[offset]) and row.get("role") == "tool"
                                     and row.get("tool_call_id") == message.get("tool_call_id")}
            if in_parts:
                row = by_id[min(in_parts)] if in_parts <= spare else None
            else:
                row = next((by_id[store_id] for store_id in sorted(named & spare, reverse=True) if said_by(store_id)), None)
            if row is None:
                return [], set()
            rows.append(row)
        return rows, spare & by_id.keys()

    def _latest_compaction_was_refused(self):
        # The existing emission mark survives a clean restart. It gates only
        # this compaction fallback and never changes cold ingest's proof.
        try:
            self._retry_refused_emissions()
            if ingest_ledger_mode() == "off" or self._store.ingest_ledger_state() != "ready":
                return False
            conn = self._store._conn
            lineage = ingest_ledger.persisted_lineage(conn, self._session_id, None)
            if lineage is None:
                resolved, _ = self._host_uid_lineage_key(self._session_id, require_complete=True)
                lineage = ingest_ledger.lineage_key(resolved, self._session_id)
            view = ingest_ledger.newest_view(conn, lineage, "emission")
            return bool(view and view["state"] == "refused")
        except Exception:
            logger.debug("LCM refused emission proof unavailable during compaction replay", exc_info=True)
            return False

    def _committed_replay_drops(
        self,
        working: List[Dict[str, Any]],
        start: int,
        *,
        uid_first: bool = True,
        exclude_store_ids=(),
        tries: int = 3,
    ) -> tuple[list[int], Optional[dict[int, int]], int, int]:
        """(#457) Positions of the replayed run at ``start`` that committed lineage accounts
        for, the store-id map of ``working[start:]`` when computed, the token cost of the
        covering leaves, and how many run rows stay. The run must be exactly this session's
        durable rows ending at the lifecycle frontier F and followed by F+1 (or nothing), or
        every later message must have a row behind F (#3802); a
        rotation child's run behind a verified summary head is its lineage (C, F] (#526).
        A row is consumed only when a leaf's ``source_ids`` hold it, or when it is an
        assistant/tool reply the publication folded in after the first lineage row (a run
        trailing the lineage must hold only such replies). Every other row stays in place:
        a user row outside lineage is never consumed. Rows that /undo or /retry took out of the
        list may stand between them if a leaf holds them (#3802). A message that was stored late, behind F, may stand between
        them too and stays (#1162). Any failed check consumes nothing:
        today's behaviour. Leaf nodes are deleted only by a session reset or purge, which
        can only shrink the lineage and so keep more rows."""
        state = self._lifecycle.get_by_conversation(self._conversation_id)
        frontier = int(getattr(state, "current_frontier_store_id", 0) or 0)
        if (
            state is None
            or not self._session_id
            or str(state.current_session_id or "") != self._session_id
            or frontier <= 0
            or int(self._last_compacted_store_id or 0) != frontier
        ):
            return [], None, 0, 0
        ids = (self._get_store_id_map_for_messages(
            working[start:], uid_first=False, **({"exclude_store_ids": exclude_store_ids} if exclude_store_ids else {}))
            if not uid_first else self._get_store_id_map_for_messages(working[start:]))
        # #524: LCM scaffold heading a superseded emission drops with the run it heads.
        head = (start, *self._replay_head(working, start, frontier))
        mapped = [ids.get(id(row), 0) for row in working]
        end = next((i for i in range(head[1], len(working)) if mapped[i] > frontier), len(working))
        found = self._committed_run_drops(working, *head, end, frontier, ids, by_id=uid_first)
        if not found[0] and any(store_id <= frontier for store_id in mapped[end:]):
            # #3802: the map can take an early "ok" for the later "ok" that /undo took out of the chat, and then it knows
            # hardly any message. Ask row by row where the run ends.
            own = self._rows_of_replay(working, *head[1:], frontier)
            end = next((i for i, store_id in enumerate(own, head[1]) if store_id > frontier), len(working)) if own else end
            if own and end > head[1]:
                own = {id(message): store_id for message, store_id in zip(working[head[1]:], own)}
                found = self._committed_run_drops(working, *head, end, frontier, own)
                if found[0]:
                    ids.update(own)
                found = (found[0], ids, *found[2:])
        if not found[0] and tries and not uid_recognition_enabled(self):
            # #1162: a message that was stored late stands before the end of the run, and its row lies behind F. It stays in
            # the list, and the others are looked at without it. A tool group stays whole: a call or a result alone is lost.
            # Not with LCM_HOST_MESSAGE_UID=on: there the next leaf can hold the late message alone, and F jumps over the rest.
            # A message without a row counts as covered: the map names no row for most of those that a summary holds.
            last = next((i for i in range(len(working) - 1, head[1], -1) if mapped[i] <= frontier), 0)
            late = {i for i in range(head[1], last) if mapped[i] > frontier}
            for i in sorted(late):
                call = next((at for at in range(i, head[1] - 1, -1) if working[at].get("role") != "tool"), i)
                while working[call].get("tool_calls") and i + 1 < len(working) and working[i + 1].get("role") == "tool":
                    i += 1
                late.update(range(call, i + 1))
            rest = [i for i in range(len(working)) if i not in late]
            # Nearly all late: an ordinary chat with a message near its end that no row holds, and nothing to find.
            # Our own block, joined to a late question, is not set aside if it shows all summaries: it would stand there twice.
            if (0 < len(late) <= 4 * (last + 1 - head[1] - len(late))
                    and all(self._shown_coverage_end([working[i]]) < frontier for i in late)):
                again = self._committed_replay_drops([working[i] for i in rest], start, uid_first=uid_first,
                                                     exclude_store_ids=exclude_store_ids, tries=tries - 1)
                # Words behind a payload marker: the message counts as the payload's row, and they would go unread (#3191).
                if again[0] and not any(_has_embedded_payload_marker(working[rest[i]].get("content")) for i in again[0]):
                    found = ([rest[i] for i in again[0]], *again[1:])
        return found

    def _shown_coverage_end(self, scaffold):
        """The last stored row under the summaries that the head of the list shows, 0 without one."""
        shown = [node for row in scaffold
                 for node in self._verified_lcm_summary_prefix(normalize_content_value(row.get("content")) or "")[1]]
        return (self._dag.coverage_end(shown) or 0) if shown else 0

    def _rows_of_replay(self, working, start, carrier, frontier) -> list[int]:
        """#3802: the stored row of every message from ``start`` on, read from the end, or nothing if one has none. Rows that
        are not in the list may be passed over: behind the frontier any, up to it only those that a leaf holds."""
        replay, begin = working[start:], self._shown_coverage_end(working[:start + carrier])
        if begin >= frontier:
            return []
        stored = self._store.get_session_messages_after(self._session_id, begin, limit=len(replay) + _MAX_TAKEN_BACK_ROWS)
        spare = {store_id for _node, _tokens, store_id in self._dag.get_leaf_sources_through(self._session_id, frontier)}
        spare.update(store_id for row in stored if (store_id := int(row["store_id"])) > frontier)
        rows, _passed = self._match_replay_with_gaps(replay, stored, spare, self._host_uid_joined_parts(replay), carrier=carrier)
        return [int(row["store_id"]) for row in rows]

    def _committed_run_drops(self, working, scaffold, start, carrier, end, frontier, ids, *, by_id=False):
        """``_committed_replay_drops`` for the run ``working[start:end]``."""
        keep = end
        if end < len(working) and working[end].get("role") == "tool":
            # #3802: the result behind the run belongs to a call in it. That tool group stays in the list, whole.
            keep = next((i for i in range(end - 1, start - 1, -1) if working[i].get("role") != "tool"), start)
        # #2116: a row Hermes joined can be stored in parts; the first part stands in its place, the others anywhere up to F.
        parts = self._host_uid_joined_parts(working[start:end])
        others = {store_id for held in parts.values() for store_id in held - {min(held)}}
        merged_ids: set[int] = set()
        refused_replay, replay = False, None
        for collapse in (False, True):  # #535: raw rows first, then a stored merge-append pair as one row
            raw_tail = rows = self._store.get_session_rows_through(
                self._session_id, frontier, (1 + collapse) * (end - start) + len(others))
            if others and rows and int(rows[-1]["store_id"]) == frontier:
                rows = [row for row in rows if int(row["store_id"]) not in others][-(1 + collapse) * (end - start):]
            rows = self._collapse_merge_append_bases(rows)[-(end - start):] if collapse and end > start else rows
            # #526: a rotation child's run is its lineage. Not with a row in parts (#2116): no summary may name its first part.
            if not others and (carrier or start > scaffold) and (collapse or len(rows) != end - start):
                lineage = self._head_lineage_rows(working[start if carrier else start - 1], frontier, (1 + collapse) * (end - start)) or []
                merged = self._collapse_merge_append_bases(lineage) if collapse else lineage  # collapsed only when a pair is
                rows = merged if merged and (not collapse or len(merged) < len(lineage)) else rows
            self._load_host_rewrite_overrides(rows)
            if not rows or len(rows) != end - start or int((raw_tail if others else rows)[-1]["store_id"]) != frontier:
                continue
            try:
                if all(
                    int(row["store_id"]) in parts.get(id(message), ())
                    or self._replay_row_admits(message, row, carrier=carrier and not offset)
                    for offset, (message, row) in enumerate(zip(working[start:end], rows))
                ):
                    merged_ids = others
                    break
            except RecursionError:
                # Exact comparison can also decode stored JSON to recover payload identities.
                return [], ids, 0, 0
        else:
            replay = working[start:end]
            if not replay or len(raw_tail) < len(replay) or int(raw_tail[-1]["store_id"]) != frontier:
                return [], ids, 0, 0
            has_joined_reply = any(
                row.get("role") == "assistant" and isinstance(row.get("content"), str)
                and "\n" in row["content"] for row in replay
            )
            refused_replay = has_joined_reply and self._latest_compaction_was_refused()
        # #3802: the row right behind F can be one that left the list. That every later message has its own row proves as much.
        if end == len(working) or any(ids.get(id(message), 0) <= frontier for message in working[end:]):
            if keep < end:  # rows that a summary covers stand behind the result, too: they are found without the tool group
                return [], ids, 0, 0
            after = self._store.get_session_messages_after(self._session_id, frontier, limit=1)
            if [int(row["store_id"]) for row in after] != ([ids[id(working[end])]] if end < len(working) else []):
                return [], ids, 0, 0
        leaf_sources = self._dag.get_leaf_sources_through(self._session_id, frontier)
        lineage = {store_id for _node, _tokens, store_id in leaf_sources}
        if refused_replay:
            # Extra rows are admissible only inside a fully covered merge.
            limit = len(replay) + len(lineage)
            if limit > 2 * len(replay):
                raw_tail = self._store.get_session_rows_through(self._session_id, frontier, limit)
            rows, merged_ids = self._match_refused_assistant_replay(replay, raw_tail, carrier=carrier)
        gaps = replay is not None and not merged_ids
        if gaps:
            begin = self._shown_coverage_end(working[:start + carrier])  # #3802: the run begins behind it
            stored = [row for row in self._store.get_session_messages_after(
                self._session_id, begin, limit=len(replay) + _MAX_TAKEN_BACK_ROWS) if int(row["store_id"]) <= frontier]
            if stored and int(stored[-1]["store_id"]) == frontier:
                rows, merged_ids = self._match_replay_with_gaps(replay, stored, lineage, parts, carrier=carrier)
                if by_id := by_id and not rows:
                    rows, merged_ids = self._match_replay_by_host_id(replay, stored, lineage, parts, carrier=carrier)
                if not rows and not parts and not carrier and keep == end and not uid_recognition_enabled(self):
                    rows = self._match_replay_in_any_order(replay, stored, lineage)
            else:
                rows = []
            if not rows:
                return [], ids, 0, 0
        replies = {"assistant", "tool"}
        asked = any(row.get("role") == "user" for row in working[start:end] if id(row) in parts)
        high = max(lineage, default=0)
        if not lineage or not merged_ids <= lineage or any(
            int(row["store_id"]) > high and str(row.get("role") or "") not in replies
            for row in rows
        ):
            return [], ids, 0, 0
        # A previous compaction may already have a summary in the list. Its sources cannot prove that
        # an uncovered reply at the very start of this replay was folded into the new publication.
        low = min((int(row["store_id"]) for row in rows if int(row["store_id"]) in lineage), default=frontier)
        dropped = {
            start + offset: int(row["store_id"])
            for offset, row in enumerate(rows)
            if start + offset < keep and (
                int(row["store_id"]) in lineage
                # After a refusal, with gaps or joined questions, consume only rows leaf lineage covers (#3006), never an uncovered reply.
                or (not (refused_replay or gaps or asked) and int(row["store_id"]) > low and str(row.get("role") or "") in replies))
        }
        if gaps and by_id:  # with LCM_HOST_MESSAGE_UID=on every dropped message is checked by its row once more
            ids.update((id(message), int(row["store_id"])) for message, row in zip(replay, rows))
        dropped_ids = set(dropped.values()) | merged_ids
        covering = {node: tokens for node, tokens, store_id in leaf_sources if store_id in dropped_ids}
        return [*range(scaffold, start), *sorted(dropped)], ids, sum(covering.values()), len(rows) - len(dropped)

    def _begin_compression(self, state: _CompressionState,
                           messages: List[Dict[str, Any]],
                           current_tokens: int = None,
                           focus_topic: Optional[str] = None,
                           force: bool = False) -> tuple[Literal["next", "return"], Optional[List[Dict[str, Any]]]]:
        """Consume the invocation request and handle empty or bypassed inputs."""
        state.host_messages, state.forced, state.focus_topic = messages, force, focus_topic
        if self._compaction_is_closing():
            return "return", messages
        self._objective_only_noop = False
        self._compress_dropped_ignored_rows = False
        self._compress_host_rows_consumed = self._compress_hidden_rows_consumed = 0
        self._compress_escaped = []
        # Preflight handoffs are one-shot instructions for this invocation.
        # Consume them before every early return so a later unrelated turn can
        # never inherit stale cleanup-only state.
        state.boundary_cleanup_only_requested = bool(
            self._compaction_request.cleanup_only_due_to_boundary_cooldown
        )
        state.below_threshold_cleanup_only_requested = bool(
            self._compaction_request.below_threshold_cleanup_only
        )
        state.automatic_preflight_requested = bool(self._compaction_request.automatic_request)
        state.hold_fit_only_requested = bool(self._compaction_request.hold_fit_only_requested)
        self._compaction_request.cleanup_only_due_to_boundary_cooldown = False
        self._compaction_request.below_threshold_cleanup_only = False
        self._compaction_request.automatic_request = False
        self._compaction_request.hold_fit_only_requested = False
        published = self.__dict__.pop("_prepared_publication", None)
        state.prepared_since_pass = published is not None and published == self._emission_binding()

        if not messages:
            self._last_compression_status = "noop"
            self._last_compression_noop_reason = "empty message list"
            return "return", messages

        self._last_compression_status = "running"
        self._last_compression_noop_reason = ""
        state._compress_started = time.perf_counter()

        if self._compaction_is_closing():
            return "return", messages
        self._maybe_reclassify_late_auxiliary_before_compaction_write()
        with self._bypass_compression_binding() as bypassed:
            if bypassed:
                # Bypassed traffic observes nothing about the pressured session's
                # tail: it must neither extend nor reset the blocked streak.
                self._pressure_yield_invocation_verdict = "neutral"
                bypass_current_tokens = current_tokens
                if bypass_current_tokens is None or bypass_current_tokens <= 0:
                    auxiliary_session_id = self._thread_context_session_id()
                    if auxiliary_session_id:
                        auxiliary_prompt_tokens = self._current_auxiliary_prompt_tokens(
                            auxiliary_session_id
                        )
                        if auxiliary_prompt_tokens > 0:
                            bypass_current_tokens = auxiliary_prompt_tokens
                return "return", self._compress_lcm_bypassed_session(
                    messages,
                    current_tokens=bypass_current_tokens,
                    focus_topic=focus_topic,
                    force=force,
                )
        self._rebind_after_unadopted_compaction_commit()
        # #1012 F4: observe foreground passes only, after classification and rebinding. Without the host's
        # figure there is nothing to observe; this pass's assembly then measures, as before (#1107).
        self._survival_pass_observed = (current_tokens or 0) > 0
        if self._survival_pass_observed:
            self._survival_host_overhead(messages, current_tokens)

        # ``current_tokens`` is optional in the ContextEngine contract. After a
        # yield-aware preflight, use the current active messages as the
        # pressure observation when the host calls ``compress(messages)`` so
        # the follow-up invocation can re-arm the advertised bounded yield.
        state.observed_prompt_tokens = (
            current_tokens
            if current_tokens is not None
            else count_messages_tokens(self._as_the_host_shows(messages))
        )
        self._no_progress_observed_tokens = int(state.observed_prompt_tokens or 0)
        state.force_overflow = self._should_force_overflow_recovery(
            observed_tokens=state.observed_prompt_tokens,
            messages=messages,
        )
        self._compress_forced_overflow = state.force_overflow
        # NOTE: deliberately do NOT clear the spend guard on force_overflow.
        # force_overflow is automatic (set every turn the prompt exceeds the
        # assembly cap), which is exactly the sustained-over-cap state a runaway
        # compaction loop produces - clearing it per turn would defeat the guard
        # in the case it exists for. A tripped guard still converges the
        # emergency via deterministic L3 truncation (no LLM spend).
        state.recovery_assembly_cap = (
            self._overflow_recovery_assembly_cap(
                observed_tokens=state.observed_prompt_tokens,
                messages=messages,
            )
            if state.force_overflow
            else None
        )
        return "next", None

    def _is_host_pre_api_compression(self) -> bool:
        # Hermes sets the seed under its compression lease, then sets the dispatch generation
        # for the worker's call to compress(). A seed can outlive its attempt or be replaced
        # by a retry, so require the active dispatch and its generation on this engine.
        seed = getattr(self, "_compression_telemetry_seed", None)
        if self._compress_owner_depth != 1 or not isinstance(seed, dict) or seed.get("trigger_source") != "pre_api":
            return False
        host = sys.modules.get("agent.conversation_compression")
        dispatch = getattr(host, "_COMPRESSOR_ATTEMPT_GENERATION", None)
        if not isinstance(dispatch, ContextVar):
            return False
        generation = dispatch.get(None)
        return bool(generation and generation == getattr(self, "_compression_cancelled_check_owner", None)
                    == getattr(self, "_compression_working_attempt_generation", None)
                    == getattr(self, "_compression_attempt_generation", None))

    def _deadline_yield_eligible(self, state: _CompressionState, messages, force: bool, recovery_attempt: bool) -> bool:
        """#2924: decided before ingest from what _begin_compression set. A held or over-window request keeps the
        ordinary exit fit; post-tool unchanged output spends a host attempt, so only automatic pre-API passes yield."""
        if force or recovery_attempt or state.force_overflow or state.hold_fit_only_requested:
            return False
        if not self._is_host_pre_api_compression():
            return False
        if self._config.survival_fit and (ceiling := self._survival_ceiling()) is not None and (
                (state.observed_prompt_tokens or 0) >= ceiling or self._survival_measure(messages) >= ceiling):
            return False  # the host's estimate or the list itself is at the ceiling: the exit fit runs
        return True

    def _note_deadline_after_ingest(self, state: _CompressionState) -> None:
        """#2924 (T1-674): an eligible pass past its deadline after ingest takes the ordinary no-leaf exit (the budget
        admits no summary call); the finish reports it as a deadline yield and adds nothing to the zero-leaf streak."""
        now = time.monotonic()
        if not state.deadline_eligible or now < state.sweep_deadline:
            return
        state.budget.deadline_yield = True
        self._pressure_yield_invocation_verdict = "neutral"  # unless the rest of the pass observes the tail
        walk_seconds, walk_reruns = getattr(state.budget, "walk", (0.0, 0))
        self._last_deadline_yield = {"walk_seconds": walk_seconds, "walk_reruns": walk_reruns}
        logger.info("LCM compaction deadline yield: check=after_ingest elapsed=%.1fs walk=%.2fs reruns=%d",
                    now - state.budget.t0, walk_seconds, walk_reruns)

    def _ingest_compression_view(self, state: _CompressionState,
                                 messages: List[Dict[str, Any]],
                                 current_tokens: int = None,
                                 force: bool = False,
                                 recovery_attempt: bool = False, *, host_pairs=()) -> tuple[Literal["next", "return"], Optional[List[Dict[str, Any]]]]:
        """Ingest the replay view and honor cleanup-only or held requests."""
        if self._compaction_is_closing():
            return "return", messages
        # #2924: the same clock governs the post-ingest check and summary admission.
        state.budget = self._foreground_budget or self._new_foreground_budget()
        state.sweep_deadline = state.budget.t0 + state.budget.hard
        state.deadline_eligible = self._deadline_yield_eligible(state, messages, force, recovery_attempt)
        state.walk_before = (getattr(self, "_walk_seconds", 0.0), getattr(self, "_walk_reruns", 0))
        # Step 1: Ingest new messages into the immutable store. Work from a
        # replay-safe view so quarantined assistant loops do not enter summaries
        # or provider context after the durable row has been written.
        span_started = time.monotonic()
        prior_carry = self._load_compression_carry_ranges() if self._compression_boundary_ingest_pending else ()
        try:
            state.working_messages = self._ingest_messages(messages, **({"host_pairs": host_pairs} if host_pairs else {}))
            state.replay_messages = state.working_messages
            self._record_ingest_success()
        finally:  # #1127: ingest and reconcile, untimed by the sweep steps; a raised lock wait is theirs too
            self._pre_leaf_span("ingest", span_started)
            # T1-671: this pass's restart-walk cost, for the stop line of every pass that ingested.
            state.budget.walk = (getattr(self, "_walk_seconds", 0.0) - state.walk_before[0],
                                 getattr(self, "_walk_reruns", 0) - state.walk_before[1])
        if self._compress_binding_changed():
            return "return", messages
        self._snapshot_compression_input(getattr(self._thread_context, "compress_refusal", None))
        self._note_deadline_after_ingest(state)
        replay_messages = state.working_messages
        recovered_sources = []
        state.working_messages = self._without_known_head_copies(
            replay_messages, resolve_uids=True, rebuilt_heads=state.replayed_head_parts,
            recovered_sources=recovered_sources,
        )
        recovered_rows = getattr(self._thread_context, "recovered_head_copy_rows", None)
        if recovered_rows is not None:
            recovered_rows.update((id(original), original) for _, original in recovered_sources)
        if prior_carry and recovered_sources:
            # Empty-child ingest can trim the original from carry when the host only
            # showed its copy. The copy proof restores that occurrence's prior coverage.
            self._register_identity_anchor_carry(
                source for source, _ in recovered_sources
                if source["session_id"] != self._session_id and self._identity_anchor_owned(source, prior_carry)
            )
        if state.replayed_head_parts:
            budget = getattr(self._thread_context, "foreground_budget", None)
            if budget is not None:
                budget.replayed_head_parts = state.replayed_head_parts
            replay_ids = {id(row) for row in replay_messages}
            state.synthesized_head_ids = {id(row) for row in state.replayed_head_parts} - replay_ids
            # A cleanup-only return can emit the reconstructed head without
            # assembly. Bind that exact occurrence for the next host replay.
            self._pending_emission_candidates = [
                *getattr(self, "_pending_emission_candidates", ()),
                *({"kind": "summary", "span": row["content"], "full_identity": _emission_identity(row), "row": row}
                  for row in state.replayed_head_parts),
            ]
        if self._stuck_window_reset_enabled:
            state.window_reset_input = (state.working_messages, messages, host_pairs)
            if _compaction_binding_check.get()[0] is self:
                state.window_reset = ResetPass.after_ingest(self, *state.window_reset_input)
                if state.window_reset is not None:
                    state.budget.window_reset = state.window_reset
        retained_hold = (not force and not recovery_attempt and not state.force_overflow
                         and self._retained_stop_hold_active())
        if (not force and not recovery_attempt and not state.force_overflow
                and self._no_progress_hold_blocks(state.observed_prompt_tokens or 0)
                and (retained_hold or ((hold := self._no_progress_hold) is not None and hold[1] == "no_progress"))):
            # A cold direct caller now has current replay proof. Ingest cleanup
            # is adopted, but no attribution/leaf/condensation work is repeated.
            self._ingest_cursor = len(state.working_messages)
            self._last_compression_status = "sanitized"
            return "return", state.working_messages
        # #488: project the complete admitted list ONCE; subset consumers read a row's occurrence
        # here. Only a row at exactly one position is registered (F6): a copy or an aliased row
        # is unproven (full identity).
        occurrences, v4 = self._replay_occurrences(state.working_messages)
        positions = Counter(id(m) for m in state.working_messages)
        self._compress_occurrences = {
            id(m): occurrence for m, occurrence in zip(state.working_messages, occurrences) if positions[id(m)] == 1
        } if v4 else None
        self._prepare_retained_user_anchor(state.working_messages)
        state.ingest_cleanup_changed_active_context = state.working_messages != messages
        # #651: below the host threshold, the automatic compress() a preflight
        # maintenance request asked for runs no summariser leaf pass.
        # A held pass stays cleanup-only when the host's tokens reach the
        # threshold, except at the survival ceiling or on forced overflow.
        # #677: the host count decides: after ANY preflight request, a known
        # host count below the threshold makes the call cleanup-only too.
        below_threshold_cleanup_only = bool(
            (
                state.below_threshold_cleanup_only_requested
                or (state.automatic_preflight_requested and (current_tokens or 0) > 0)
            )
            and not force
            and self.threshold_tokens > 0
            and (
                (state.observed_prompt_tokens or 0) < self.threshold_tokens
                or self._no_progress_hold_blocks(state.observed_prompt_tokens or 0)
            )
        )
        cleanup_only_requested = bool(
            (
                state.boundary_cleanup_only_requested
                or below_threshold_cleanup_only
                # #909: replay cleanup may request compress() through an armed hold. Adopt the
                # durable cleanup, but do no summary work while that automatic hold applies.
                or (state.automatic_preflight_requested and not force and not recovery_attempt
                    and self._sweep_budget_hold_applies(state.observed_prompt_tokens))
            )
            and not state.force_overflow
        )
        if cleanup_only_requested:
            sanitized_messages = self._sanitize_active_context_messages(
                state.working_messages,
                insert_missing_tool_stubs=False,
            )
            self._refresh_raw_backlog_debt(
                sanitized_messages,
                observed_tokens=state.observed_prompt_tokens,
            )
            self._ingest_cursor = len(sanitized_messages)
            self._last_compression_status = "sanitized"
            self._last_compression_noop_reason = ""
            self._note_fresh_tail_pressure_relieved()
            self._write_generated_ignored_placeholder_hash_counts(
                self._generated_placeholder_digest_budget_for_active_replay(
                    sanitized_messages
                )
            )
            self._write_generated_ignored_placeholder_hash_ordinals(
                self._generated_placeholder_digest_ordinals_for_active_replay(
                    sanitized_messages
                )
            )
            return "return", sanitized_messages
        # #738: an automatic threshold pass with the full sweep off that would end in the #668 exit fit summarises
        # the raw backlog outside the fresh tail it has: the leaf-chunk minimum does not block that leaf.
        state.fit_would_strand = bool(
            not force and not state.force_overflow and not recovery_attempt and not self._config.threshold_full_sweep_enabled
            and 0 < self.threshold_tokens <= state.observed_prompt_tokens
            and self._config.survival_fit and int(self.context_length or 0) > 0)
        if state.hold_fit_only_requested and not force and not state.force_overflow:
            # #618 item 3: a hold of this conversation is active at the survival ceiling: no sweep and no
            # summariser call; compress() fits the sanitized list.
            sanitized_messages = self._sanitize_active_context_messages(
                state.working_messages,
                insert_missing_tool_stubs=False,
            )
            if state.prepared_since_pass:
                # Assembly regenerates the head. Keep the real user part of a joined carrier (#650). A row of
                # parts can hold a picture and the person's words behind our summary: it stays as it is.
                leading = start = self._leading_anchor_count(sanitized_messages)
                while (start < len(sanitized_messages) and isinstance(sanitized_messages[start].get("content"), str)
                       and self._is_regenerated_context_message(sanitized_messages[start])):
                    start += 1
                kept = sanitized_messages[start:]
                remainder = self._generated_context_carrier_remainder(kept[0]) if kept else None
                if remainder is not None:
                    kept[0] = {**kept[0], "content": remainder}
                sanitized_messages = self._assemble_committed_compaction_context(
                    sanitized_messages[:leading] + kept, state.working_messages, sys.maxsize,
                )
            self._ingest_cursor = len(sanitized_messages)
            self._last_compression_status = "noop"
            self._last_compression_noop_reason = "held"
            logger.info("LCM compression no-op: held at the survival ceiling; survival fit only")
            self._write_generated_ignored_placeholder_hash_counts(
                self._generated_placeholder_digest_budget_for_active_replay(sanitized_messages)
            )
            self._write_generated_ignored_placeholder_hash_ordinals(
                self._generated_placeholder_digest_ordinals_for_active_replay(sanitized_messages)
            )
            return "return", sanitized_messages
        return "next", None

    def _allow_for_fixed_text(self, state: _CompressionState) -> None:
        """#2879: leave half the space below the trigger for new turns, including on a cold pass."""
        config = self._config
        if (state.forced or not self._survival_pass_observed or config.depth_target_ratio != .60
                or config.config_sources.get("depth_target_ratio", "default") != "default"):
            return
        # A custom cut can be smaller than the work left after a refused summary.
        # Preserve its existing replay and depth policy.
        if (config.fresh_tail_count, config.fresh_tail_max_tokens, config.leaf_chunk_tokens) != (24, 24_000, 40_000):
            return
        # If the tail already fills the trigger without any fixed text, keep the small
        # window's existing summary and user-row assembly (#2895).
        if self.threshold_tokens <= config.fresh_tail_max_tokens:
            return
        rows = state.host_messages
        # Use this request, not the peak of an earlier request with different tools.
        overhead = max(0, state.observed_prompt_tokens - self._survival_measure(rows))
        # If the observation leaves no room even for an empty list, keep the existing
        # capped estimate. A stale host count must not turn a free exit into paid work.
        if overhead >= self.threshold_tokens:
            return
        state.prompt_overhead = overhead
        system = sum(count_message_tokens(row) for row in rows if row.get("role") == "system")
        fixed = state.prompt_overhead + system
        room = self.threshold_tokens - fixed
        if (not fixed or not 0 < room < config.fresh_tail_max_tokens + config.leaf_chunk_tokens
                or not config.fresh_tail_pressure_yield_enabled):
            return
        live = state.working_messages
        running_tool = bool(live and live[-1].get("role") == "tool")
        question = next((i for i in reversed(range(len(live))) if live[i].get("role") == "user"), None)
        limit = max(1, room // 4)
        # Keep normal tool replay if the full tail fits (#2863) or the question alone
        # would exceed its new share (#1221). Rewriting the objective cannot buy that space.
        if running_tool and (room > config.fresh_tail_max_tokens
                             or question is not None and count_message_tokens(live[question]) > limit):
            return
        state.room_tokens = room
        state.depth_target_tokens = fixed + room // 2
        # Share the landing space between summaries and recent messages. The existing per-pass
        # bound retreats to the opening call if it lands between results. During a long tool turn
        # assembly also carries the active objective, so earlier completed steps can be summarized.
        if not running_tool and question is not None:
            limit = max(limit, count_messages_tokens(live[question:]))
        self._pressure_yield_tail_token_limit = min(config.fresh_tail_max_tokens, limit)

    def _sweep_prefix_limit(self, state: _CompressionState, **kwargs) -> int:
        target = self._summary_sweep_target_tokens(state.working_messages, **kwargs)
        if (state.room_tokens and not self._config.summary_prefix_target_tokens
                and not self._config.summary_prefix_target_ratio):
            return min(target, max(1, state.room_tokens // 4))
        return target

    def _resolve_depth_target(self, state: _CompressionState, *, force: bool, recovery_attempt: bool) -> int:
        ratio = self._config.depth_target_ratio
        if (not 0 < ratio < 1 or self.context_length <= 0 or self.threshold_tokens <= 0
                or not state.threshold_full_sweep_active or state.force_overflow or recovery_attempt
                or ((force or state.observed_prompt_tokens < self.threshold_tokens) and not state.typed_on_prepared)):
            return 0
        target = int(round(ratio * self.context_length, 6))
        if target >= self.threshold_tokens:
            logger.info("LCM depth target is at or above the trigger: target=%d trigger=%d",
                        target, self.threshold_tokens)
            return 0
        strike = self._hung_summary_strike
        if self._compression_block_reason() or (
                strike is not None and strike[0] == self._hold_conversation_key() and (
                    not self._summary_route_available()
                    or self._hung_summary_route_has_fallback(SimpleNamespace(hung_route=strike[1]))
                )):
            return 0
        return target

    def _depth_target_reached(self, state: _CompressionState, estimate: int | None = None) -> bool:
        if not state.depth_target_tokens or self._covers_less_than_its_calls(state):
            return False
        if estimate is None:
            estimate = state.estimated_active_tokens
        return estimate + state.depth_load_addend <= state.depth_target_tokens

    def _runs_on_prepared_work(self, state: _CompressionState) -> bool:
        """#3439: an automatic pass, or a typed /compress without a topic, that used prepared leaves, with leaves and
        merges prepared between turns and a depth target."""
        return bool(state.promoted_leaves and state.depth_target_tokens and state.prep_enabled
                    and self._config.background_merge_prep_enabled and (not state.forced or state.typed_on_prepared)
                    and state.focus_topic is None)

    def _typed_compress_uses_prepared(self, state: _CompressionState, recovery_attempt: bool) -> bool:
        """A typed /compress without a topic takes the prepared leaves down to the depth target, as an automatic pass does."""
        config = self._config
        state.typed_with_prep = bool(
            state.forced and state.focus_topic is None and not state.force_overflow and not recovery_attempt
            and 0 < config.depth_target_ratio < 1
            and config.threshold_full_sweep_enabled and config.background_leaf_prep_enabled
            and config.background_merge_prep_enabled and self._session_id and self._conversation_id)
        if not state.typed_with_prep:
            return False
        self._last_condensation_suppressed_reason = ""  # that of an earlier pass; this one may ask for no merge at all
        key = str(self._store.db_path), self._conversation_id
        if not leaf_prep.has_cached_leaf(*key):
            return False
        try:
            binding = self._lifecycle.get_by_conversation(self._conversation_id)
        except sqlite3.Error as exc:
            if not _is_sqlite_locked_error(exc):
                raise
            return False
        return leaf_prep.has_cached_leaf(*key, int(getattr(binding, "current_frontier_store_id", 0) or 0))

    @staticmethod
    def _left_of_the_typed_call(state: _CompressionState, rows: List[Dict[str, Any]]) -> int:
        """How far into ``rows`` the next of those calls reaches; 0 once nothing of them is left."""
        for call in state.typed_calls or ():
            chosen = {id(row) for row in call}
            if end := max((position for position, row in enumerate(rows, 1) if id(row) in chosen), default=0):
                return end
        return 0

    def _covers_less_than_its_calls(self, state: _CompressionState) -> bool:
        """A typed /compress goes on with ready leaves, also under the depth target, as long as something is left of what its
        calls would take."""
        return state.typed_on_prepared and state.typed_opened_sweep and (
            state.typed_calls is None or self._left_of_the_typed_call(state, state.working_messages) > 0)

    def _ordinary_low_water(self, raw_tokens_outside_tail: int) -> float:
        levels = leaf_prep.levels(
            self.threshold_tokens, self.context_length, self._working_leaf_chunk_tokens(raw_tokens_outside_tail))
        return levels[1] if levels else 0.0

    def _typed_compress_goes_on(self, state: _CompressionState) -> None:
        """No prepared leaf fitted, or they reached less than a typed /compress reaches with calls: it goes on as it does
        without preparation and asks the model."""
        state.typed_on_prepared, state.depth_target_tokens = False, 0
        if state.typed_opened_sweep:
            state.threshold_full_sweep_active = state.budget.sweep_active = False
            state.sweep_summary_prefix_before = 0
            self._last_threshold_full_sweep = state.sweep_status_before
            self._set_leaf_pass_limit(state)
            state.max_leaf_passes += state.leaf_passes

    def _prepared_work_is_enough(self, state: _CompressionState, *, saved: int = 0) -> bool:
        """#3439: such a pass asks the model for nothing more once the prompt is at or under the ordinary low water (or
        the target, if higher). ``saved``: summary tokens that prepared merges saved and the estimate does not have yet."""
        if not self._runs_on_prepared_work(state):
            return False
        if state.prepared_depth_only and state.stub_first_fallback:
            # Free cuts alone would have sufficed. Keep the promoted prefix and leave the rest raw.
            state.prep_stop_line = self.threshold_tokens
            return True
        if state.typed_on_prepared:  # enough once it got as far as it gets without this rule
            state.prep_stop_line = state.depth_target_tokens
            if state.typed_low_water:
                return state.estimated_active_tokens <= state.typed_low_water
            return state.promoted_message_tokens > 0 and not self._covers_less_than_its_calls(state)
        levels = leaf_prep.levels(self.threshold_tokens, self.context_length, self._working_leaf_chunk_tokens(0))
        line = max(state.depth_target_tokens, levels[1] if levels else 0)
        prompt = state.estimated_active_tokens + state.depth_load_addend
        if prompt - int(round(max(0, saved) * state.depth_token_scale)) > line:
            return False
        state.prep_stop_line = line
        return True

    def _refused_piece_ahead(self, state: _CompressionState) -> Optional[int]:
        """#3439: the pass used ready leaves, and the one behind them was refused. It makes one leaf there itself.
        A capped leaf can leave the end of the piece to be prepared again from the new frontier."""
        if state.forced:
            return None  # a typed /compress answers at once
        if state.prepared_depth_only and state.stub_first_fallback:
            return None  # Free cuts suffice even if the piece after a promotion was refused.
        try:
            binding = self._lifecycle.get_by_conversation(self._conversation_id)
        except sqlite3.Error:
            return None
        return leaf_prep.refused_piece_ahead(getattr(binding, "current_frontier_store_id", None))

    def _due_merge_waits(self, state: _CompressionState) -> bool:
        return (state.typed_on_prepared
                or (state.prepared_depth_only and state.stub_first_fallback is not None)
                or self._summary_frontier_tokens() <= _DUE_MERGE_WAITS_BELOW * state.sweep_target_tokens)

    def _update_depth_catchup(self, state: _CompressionState) -> None:
        budget = state.budget
        if (state.depth_target_tokens <= 0 or (budget.soft, budget.hard) != (60.0, 120.0)
                or budget.catchup_ended):
            return
        if state.prepared_depth_only:
            # #4026: hidden leaves advance the store but leave the list unchanged. Keep catch-up
            # open only from the first hidden publication to the first visible saving.
            if self._compress_host_rows_consumed:
                budget.end_catchup()
                return
            if not self._compress_hidden_rows_consumed:
                return
        strike = self._hung_summary_strike
        if strike is not None and strike[0] == self._hold_conversation_key():
            budget.end_catchup()
            return
        if not budget.progress:
            return
        if self._depth_target_reached(state):
            budget.end_catchup()
        else:
            budget.catchup_open = True

    @staticmethod
    def _credit_condensation_saving(state: _CompressionState, before: int, after: int) -> None:
        saving = int(round(max(0, before - after) * state.depth_token_scale))
        state.estimated_active_tokens = max(0, state.estimated_active_tokens - saving)

    def _prepare_compression_sweep(self, state: _CompressionState,
                                   messages: List[Dict[str, Any]],
                                   force: bool = False,
                                   recovery_attempt: bool = False) -> tuple[Literal["next", "return"], Optional[List[Dict[str, Any]]]]:
        """Prepare sweep views, budget and pass limits, or take the free exit."""
        leaf_prep.restore(self)  # the end of another chat's engine empties the memory for the whole database
        # #651: an automatic threshold pass that stores no leaf is a no-progress
        # candidate; compress() arms the hold if neither rows nor tokens fell.
        self._no_progress_candidate = bool(
            not force
            and not state.force_overflow
            and self.threshold_tokens > 0
            and state.observed_prompt_tokens >= self.threshold_tokens
        )
        state.anchor_source_messages = list(state.working_messages)
        state.pressure_messages = (
            messages if not state.replayed_head_parts and len(messages) == len(state.working_messages)
            else state.working_messages
        )
        state.estimated_active_tokens = (
            state.observed_prompt_tokens
            if state.observed_prompt_tokens is not None and state.observed_prompt_tokens > 0
            else count_messages_tokens(messages)
        )
        state.typed_on_prepared = self._typed_compress_uses_prepared(state, recovery_attempt)
        state.typed_opened_sweep = state.typed_on_prepared and state.estimated_active_tokens < self.threshold_tokens
        state.sweep_status_before = self._last_threshold_full_sweep
        state.threshold_full_sweep_active = bool(
            self._config.threshold_full_sweep_enabled
            and not state.force_overflow
            and self.threshold_tokens > 0
            and (state.estimated_active_tokens >= self.threshold_tokens or state.typed_on_prepared)
        )
        state.depth_target_tokens = self._resolve_depth_target(state, force=force, recovery_attempt=recovery_attempt)
        state.prepared_depth_only = bool(state.depth_target_tokens and not force
                                         and self._config.background_leaf_prep_enabled
                                         and self._config.background_merge_prep_enabled)
        depth_status = {}
        if state.depth_target_tokens:
            fixed_load = self._survival_host_overhead(state.host_messages, state.observed_prompt_tokens)
            self._allow_for_fixed_text(state)
            if state.room_tokens:
                fixed_load = state.prompt_overhead
            # A host observation already includes the fixed load. The list-only fallback needs it added.
            state.depth_load_addend = 0 if self._survival_pass_observed else fixed_load
            if state.observed_prompt_tokens > 0 and self._survival_pass_observed:
                counted = count_messages_tokens(state.host_messages)
                if counted > 0:
                    rows_host = max(0, state.observed_prompt_tokens - fixed_load)
                    scale = rows_host / counted
                    state.depth_token_scale = max(_DEPTH_TOKEN_SCALE_MIN, min(_DEPTH_TOKEN_SCALE_MAX, scale))
            if state.typed_on_prepared:
                # Never above what the same /compress reaches without this rule. Above the ordinary low water it uses ready
                # leaves down to that; below it they cover at least what its calls would (``typed_calls``).
                if self._config.dynamic_leaf_chunk_enabled and self._should_run_deferred_maintenance(
                        state.working_messages, observed_tokens=state.observed_prompt_tokens):
                    state.typed_passes = max(1, int(self._config.deferred_maintenance_max_passes))
                low_water = int(self._ordinary_low_water(self._raw_backlog_tokens(state.working_messages)))
                if 0 < low_water < state.estimated_active_tokens:
                    state.typed_low_water = low_water
                    state.depth_target_tokens = max(1, min(state.depth_target_tokens, low_water))
            depth_status = {
                "depth_target_tokens": state.depth_target_tokens,
                "fixed_load_tokens": fixed_load,
                "whole_prompt_tokens_after": state.estimated_active_tokens + state.depth_load_addend,
                "depth_target_met": False,
                "depth_token_scale": round(state.depth_token_scale, 4),
            }
        # #605: one clock from compress() entry (set before ingest, #2924); the hard bound keeps today's step checks.
        state.budget.sweep_active = state.threshold_full_sweep_active
        if force or state.force_overflow:  # #605: the soft target is for automatic compactions; these keep the hard bound
            state.budget.soft = 0.0
        self._update_depth_catchup(state)
        state.sweep_target_tokens = self._sweep_prefix_limit(state)
        state.sweep_summary_prefix_before = (
            self._summary_frontier_tokens() if state.threshold_full_sweep_active else 0
        )
        state.started_oversized = state.sweep_summary_prefix_before > state.sweep_target_tokens
        if state.threshold_full_sweep_active:
            self._last_threshold_full_sweep = {
                "status": "running",
                "leaf_passes": 0,
                "condensation_passes": 0,
                "total_passes": 0,
                "duration_ms": 0.0,
                "tokens_before": state.estimated_active_tokens,
                "tokens_after": state.estimated_active_tokens,
                "summary_prefix_tokens_before": state.sweep_summary_prefix_before,
                "summary_prefix_tokens_after": state.sweep_summary_prefix_before,
                "summary_prefix_target_tokens": state.sweep_target_tokens,
                "stop_reason": "",
                "budget_exhausted": False,
                **depth_status,
            }
        # #671: an automatic threshold pass (the #651 candidate; never a recovery attempt) first tries the free
        # cuts: no leaf, no condensation, no model call when they reach the target.
        if self._no_progress_candidate and not recovery_attempt:
            exited = self._stub_first_exit(
                messages, state.working_messages, state.anchor_source_messages, state.pressure_messages,
                state.observed_prompt_tokens,
                **({"depth_target_tokens": state.depth_target_tokens, "fallback_state": state}
                   if state.depth_target_tokens else {}),
            )
            if exited is not None:
                if state.threshold_full_sweep_active:
                    self._last_threshold_full_sweep.update(
                        status="partial",
                        stop_reason="stub_first_exit",
                        duration_ms=round((time.perf_counter() - state._compress_started) * 1000.0, 3),
                        tokens_after=count_messages_tokens(exited),
                    )
                    if state.depth_target_tokens:
                        self._last_threshold_full_sweep["depth_target_met"] = True
                return "return", exited
        state.critical_budget_pressure = self._critical_budget_pressure_reached(
            observed_tokens=state.observed_prompt_tokens,
            messages=state.working_messages,
        )
        if self._set_leaf_pass_limit(state) == "return":
            return "return", messages
        return "next", None

    def _set_leaf_pass_limit(self, state: _CompressionState) -> Literal["next", "return"]:
        """How many leaves this pass may make, and whether it is a deferred maintenance pass."""
        state.deferred_maintenance_active = (
            not state.force_overflow
            and not state.threshold_full_sweep_active
            and self._should_run_deferred_maintenance(
                state.working_messages,
                observed_tokens=state.observed_prompt_tokens,
            )
        )
        if state.deferred_maintenance_active:
            if self._compaction_is_closing():
                return "return"
            self._lifecycle.record_maintenance_attempt(self._conversation_id)
        base_max_leaf_passes = 4 if self._config.dynamic_leaf_chunk_enabled else 1
        state.max_leaf_passes = base_max_leaf_passes
        if state.threshold_full_sweep_active:
            state.max_leaf_passes = _THRESHOLD_FULL_SWEEP_MAX_PASSES
        if state.deferred_maintenance_active:
            state.max_leaf_passes = max(1, self._config.deferred_maintenance_max_passes)
        return "next"

    def _time_kept_for_leaf(self, state: _CompressionState) -> float:
        """#909: what a merge before the leaves must leave: the usual time of one call. #3450: on a slow route the rest
        can be too short for a merge. Once one was cut there, or when none can start, the two take turns: the leaf goes
        first, because it frees several times as much. A merge that waited gets a whole pass when it is due, or at once
        in a pass that asked for no leaf; after some passes it is tried beside the leaf again."""
        budget = state.budget
        estimate, left = budget.estimate(self._primary_summary_route()), budget.usable_deadline - time.monotonic()
        if 2 * estimate <= left or budget.progress or state.promoted_leaves:
            return estimate
        estimates, conversation, state.slow_leaf = budget.estimates, self._hold_conversation_key(), estimate
        estimates.merges_waiting = waiting = estimates.merges_waiting or {}
        waited = waiting.pop(conversation, 0)
        if state.merge_waits or (waited and self._merge_is_due(state)):
            state.merge_waits = False
            return 0.0
        needs = _THRESHOLD_FULL_SWEEP_MIN_CALL_SECONDS
        if waited < _MERGE_RETRY_PASSES:
            needs = max(needs, estimates.merge_wall)
        if needs <= left - estimate:
            return estimate
        state.merge_waits, waiting[conversation] = True, waited + 1
        return max(estimate, left)

    def _merge_is_due(self, state: _CompressionState) -> bool:
        """#3450: half a leaf is enough to get under the threshold, or less than a full one waits and would free little."""
        leaf, waiting = self._working_leaf_chunk_tokens(0), 0
        if 2 * (state.estimated_active_tokens - self.threshold_tokens) < leaf:
            return True
        for row in self._raw_backlog_messages(state.working_messages):
            if (rest := self._generated_context_carrier_remainder(row)) is not None:
                row = {**row, "content": rest}  # the host joined a message to the old summaries
            elif self._is_regenerated_context_message(row):
                continue
            if (waiting := waiting + count_message_tokens(row)) >= leaf:
                return False
        return True

    @staticmethod
    def _note_merge_time(state: _CompressionState, merges: int) -> None:
        """#3450: what a merge takes on a slow route. One that brought nothing counts at least as a usual call."""
        budget = state.budget
        if state.slow_leaf and budget.first_call_started is not None:
            state.slow_merge_asked = True
            took = budget.last_call_ended - budget.first_call_started
            budget.estimates.merge_wall = took / merges if merges > 0 else max(took, state.slow_leaf)

    def _condense_before_leaves(
        self, state: _CompressionState, focus_topic: Optional[str] = None, *,
        pre_promotion_messages: Optional[List[Dict[str, Any]]] = None,
    ) -> tuple[Literal["next", "return"], Optional[List[Dict[str, Any]]]]:
        """Publish prepared merges and decide whether to reserve time for prefix repair."""
        if self._compaction_is_closing():
            return "return", state.host_messages
        if state.prepared_depth_only and not state.leaf_passes and state.stub_first_fallback:
            # Nothing ready survived validation. Take the ordinary free exit before a merge or leaf can spend.
            exited = self._use_stub_first_fallback(state)
            if exited is not None:
                return "return", exited
        state.pre_leaf_condensation_passes, state.pre_leaf_condensation_reason = 0, ""
        cached_passes = 0
        leaf_prep_enabled = state.focus_topic is None and self._config.background_leaf_prep_enabled
        merge_prep_enabled = state.focus_topic is None and self._config.background_merge_prep_enabled
        prepared_first = leaf_prep_enabled and merge_prep_enabled and state.threshold_full_sweep_active
        legacy_admitted = (
            not prepared_first and state.threshold_full_sweep_active
            and (state.promoted_leaves or state.sweep_summary_prefix_before > state.sweep_target_tokens)
            and self._summary_route_available()
        )
        # A focus topic bypasses the caches, but still needs the ordinary schedule below.
        if prepared_first or legacy_admitted or state.prepared_depth_only:
            if legacy_admitted:
                state.budget.leaf_reserve = self._time_kept_for_leaf(state)

            def record_frontier(_before: int, after: int) -> None:
                nonlocal frontier_after
                frontier_after = after

            def record_cached_merge() -> None:
                nonlocal cached_passes
                cached_passes += 1

            span_started = time.monotonic()
            try:
                frontier_before = (
                    self._summary_frontier_tokens()
                    if state.promoted_leaves and (legacy_admitted or state.depth_target_tokens)
                    else state.sweep_summary_prefix_before
                )
                frontier_after = frontier_before
                if prepared_first:
                    state.pre_leaf_condensation_passes, _ = self._run_threshold_sweep_condensation(
                        target_tokens=state.sweep_target_tokens,
                        pass_budget=0,
                        deadline=state.sweep_deadline,
                        focus_topic=focus_topic,
                        on_cached_merge=record_cached_merge,
                        cached_only=True,
                        count_as_progress=state.started_oversized,
                        **({"any_depth": True} if self._runs_on_prepared_work(state) else {}),
                    )
                    if self._compress_binding_changed() or self._compaction_is_closing():
                        return "return", state.host_messages
                    frontier_after = self._summary_frontier_tokens()
                # Here the first promotion has either committed or been refused, and cached merges
                # have been tried. A queued job or an unusable piece bought no foreground time.
                if ((state.prepared_depth_only or (prepared_first and not state.forced))
                        and not state.promoted_leaves and not cached_passes
                        and not state.prepared_since_pass):
                    state.prepared_depth_only = False
                    # The worker's larger default piece must not postpone an ordinary prefix merge.
                    if (self._config.leaf_chunk_tokens == 40_000
                            and self._config.config_sources.get("leaf_chunk_tokens", "default") == "default"):
                        state.sweep_target_tokens = self._sweep_prefix_limit(state, leaf_chunk_tokens=24_000)
                        state.started_oversized = state.sweep_summary_prefix_before > state.sweep_target_tokens
                        self._last_threshold_full_sweep["summary_prefix_target_tokens"] = state.sweep_target_tokens
                    if (not state.room_tokens and self._config.depth_target_ratio == .60
                            and self._config.config_sources.get("depth_target_ratio", "default") == "default"):
                        state.depth_target_tokens = 0
                        state.depth_token_scale = 1.0
                        state.depth_load_addend = 0
                        for key in ("depth_target_tokens", "fixed_load_tokens", "whole_prompt_tokens_after",
                                    "depth_target_met", "depth_token_scale"):
                            self._last_threshold_full_sweep.pop(key, None)
                # A typed /compress that is still on prepared leaves here had no call to make: it asks for no merge either.
                merge_waits = prepared_first and (self._prepared_work_is_enough(
                    state, saved=frontier_before - frontier_after,
                ) and self._due_merge_waits(state) or state.typed_on_prepared)
                if not merge_waits and _should_condense_before_foreground(
                    leaf_prep_enabled=leaf_prep_enabled, merge_prep_enabled=merge_prep_enabled,
                    sweep_active=state.threshold_full_sweep_active,
                    started_oversized=state.started_oversized, still_oversized=frontier_after > state.sweep_target_tokens,
                ) and (legacy_admitted or self._summary_route_available()):
                    if prepared_first:
                        state.budget.leaf_reserve = self._time_kept_for_leaf(state)
                    passes, state.pre_leaf_condensation_reason = (
                        self._run_threshold_sweep_condensation(
                            target_tokens=state.sweep_target_tokens,
                            pass_budget=_THRESHOLD_FULL_SWEEP_MAX_PASSES - 1,
                            deadline=state.sweep_deadline,
                            focus_topic=focus_topic,
                            allow_prepared=state.focus_topic is None,
                            on_cached_merge=record_cached_merge,
                            **({"on_stored": record_frontier} if state.depth_target_tokens else {}),
                        )
                    )
                    state.pre_leaf_condensation_passes += passes
                    self._note_merge_time(state, state.pre_leaf_condensation_passes - cached_passes)
            except Exception as exc:
                if self._compress_binding_changed():
                    return "return", state.host_messages
                if not _is_sqlite_locked_error(exc):
                    raise
                state.pre_leaf_condensation_passes += int(getattr(exc, "lcm_completed_condensation_passes", 0))
                if prepared_first:
                    state.pre_leaf_condensation_passes = max(state.pre_leaf_condensation_passes, cached_passes)
                    state.pre_leaf_cached_condensation_passes = cached_passes
                passes = state.pre_leaf_condensation_passes
                if passes and cached_passes:
                    state.max_leaf_passes -= passes - cached_passes
                if prepared_first and passes:
                    self._last_threshold_full_sweep["pre_leaf_condensation_passes"] = passes
                fallback = state.working_messages if pre_promotion_messages is None else pre_promotion_messages
                if not state.leaf_passes and pre_promotion_messages is not None:
                    state.budget.selected = False
                    _UID_DROP_INPUT.set(None)  # The deferred lock exits before the base UID/replay stages.
                if not state.leaf_passes and state.stub_first_fallback:
                    self._last_threshold_full_sweep.update(
                        condensation_passes=passes, total_passes=passes, pre_leaf_condensation_passes=passes,
                        pre_leaf_condensation_stop_reason="sqlite_publication_locked",
                    )
                    self._store.rollback_pending_write()
                    try:
                        exited = self._use_stub_first_fallback(state)
                    except Exception as fallback_exc:
                        logger.warning("LCM stub-first fallback failed after condensation lock (%s)",
                                       type(fallback_exc).__name__)
                        self._store.rollback_pending_write()
                    else:
                        if exited is not None:
                            return "return", exited
                if state.leaf_passes:
                    self._store.rollback_pending_write()
                    fallback = self._assemble_committed_compaction_context(
                        fallback, state.anchor_source_messages, state.recovery_assembly_cap,
                    )
                return "return", self._fail_open_after_publication_failure(
                    fallback,
                    exc,
                    compress_started=state._compress_started,
                    threshold_full_sweep_active=state.threshold_full_sweep_active,
                    recovery_assembly_cap=state.recovery_assembly_cap,
                    leaf_passes=state.leaf_passes,
                    condensation_passes=passes,
                    context_is_assembled=bool(state.leaf_passes),
                )
            finally:
                state.budget.leaf_reserve = 0.0
                self._pre_leaf_span("condensation", span_started)
            if state.pre_leaf_condensation_passes:
                state.max_leaf_passes -= state.pre_leaf_condensation_passes - cached_passes
            if state.depth_target_tokens and state.pre_leaf_condensation_passes:
                self._credit_condensation_saving(state, frontier_before, frontier_after)
        state.pre_leaf_cached_condensation_passes = cached_passes
        if self._compress_binding_changed() or self._compaction_is_closing():
            return "return", state.host_messages
        if state.threshold_full_sweep_active:
            self._last_threshold_full_sweep.update(
                condensation_passes=state.pre_leaf_condensation_passes,
                total_passes=state.leaf_passes + state.pre_leaf_condensation_passes,
                pre_leaf_condensation_passes=state.pre_leaf_condensation_passes,
                pre_leaf_condensation_stop_reason=state.pre_leaf_condensation_reason,
            )
        return "next", None

    def _cut_would_hide_raw_rows(self, state: _CompressionState) -> bool:
        """Only an at-risk cut can remove unsummarized turns. Mere exit headroom cannot (#738)."""
        messages, observed = state.host_messages, state.observed_prompt_tokens
        ceiling = self._survival_fit_budget(messages, observed)
        if ceiling is None:
            return False
        trial = self._assemble_committed_compaction_context(
            state.working_messages, state.anchor_source_messages, state.recovery_assembly_cap, persist=False,
        )
        size = self._survival_measure(trial)
        if size <= ceiling:
            return False
        # The exit first tries whole turns down to the headroom line, then a plain window fit.
        cap = int(self.threshold_tokens * _RECOVERY_THRESHOLD_SHARE)
        budget = self._survival_fit_budget(messages, observed, request_cap=cap)
        carrier = getattr(self, "_survival_cut_carrier", None)
        read = getattr(self, "_survival_view_read", None)
        cursor = self._ingest_cursor, self._ingest_cursor_needs_reconcile
        try:
            # The real exit has already bound the cursor to its assembled list.
            self._ingest_cursor, self._ingest_cursor_needs_reconcile = len(trial), False
            plan, _ = self._plan_survival_fit(
                messages, trial, observed, size, budget, "compressed", exit_fit=True, request_cap=cap, log_skip=False,
            )
            if plan is None:
                plan, _ = self._plan_survival_fit(
                    messages, trial, observed, size, ceiling, "compressed", exit_fit=False, log_skip=False,
                )
            return (plan is None or plan.count > len(plan.ids)
                    or bool(set(plan.ids) - self._store_complete_node_covered(plan.ids)))
        finally:
            self._ingest_cursor, self._ingest_cursor_needs_reconcile = cursor
            self._survival_cut_carrier, self._survival_view_read = carrier, read

    def _admit_foreground_leaf_call(self, state: _CompressionState, leaf_passes: int) -> bool:
        if state.budget.progress:
            if state.prepared_depth_only and leaf_passes > state.promoted_leaves + state.cover_notes_written:
                # A hidden prefix still owes the first visible leaf (#904). Above the trigger
                # continue on the ordinary clock. Only a threatened cut can override its soft stop.
                owed = not self._compress_host_rows_consumed
                if not owed:
                    above = state.estimated_active_tokens + state.depth_load_addend >= self.threshold_tokens
                    ceiling = self._survival_fit_budget(state.host_messages, state.observed_prompt_tokens)
                    rows = state.working_messages
                    estimate = self._survival_measure(rows) + self._rendered_summary_frontier_tokens()
                    if not self.compression_count and rows and rows[0].get("role") == "system":
                        estimate += count_message_tokens({"content": self._append_lcm_note_to_content("")})
                    if ceiling is not None and estimate > ceiling:
                        # No trial can save the next call above the trigger. Below it, check the
                        # assembled list before spending time on a leaf the user may not need.
                        # The depth target can't end it here: no message leaves without a summary while a call fits.
                        owed = above or self._cut_would_hide_raw_rows(state)
                    if not above and not owed:
                        state.sweep_stop_reason = "soft_target_reached"
                        return False
                if owed and (state.budget.soft, state.budget.hard) == (60.0, 120.0):
                    state.budget.first_leaf_owed = True
            if leaf_passes == 0:
                # #2955: only a leaf takes messages out of the prompt. After merges alone the next turn would compact
                # again, so the soft target does not stop the first leaf; the hard bound does.
                state.budget.first_leaf_owed = True
            try:  # #605: no pass work for a later leaf whose call could not start (sweep on or off)
                state.budget.admit(self._primary_summary_route())
            except SweepBudgetExhausted as exc:
                state.sweep_stop_reason = exc.reason
                if leaf_passes == 0:
                    state.noop_reason = f"foreground budget stop before a leaf ({exc.reason})"
                return False
        return True

    def _full_tail_ends_pass(self, state: _CompressionState, leaf: _LeafState,
                             sweep_step_done: Callable[[str, float], float]) -> bool:
        """Only the fresh tail is left: look for owned stored rows the view does not show (#581). True ends the pass."""
        reset = state.window_reset
        step_started = time.monotonic() if state.threshold_full_sweep_active else 0.0
        leaf.hidden_backlog = self._store_complete_backlog(
            state.working_messages, leaf.leading_anchor_count, leaf.copy_lookup,
            **({"full_map": reset.direct_map(state.working_messages)} if reset is not None and reset.masked else {}),
        )
        if state.threshold_full_sweep_active and sweep_step_done("store_complete", step_started) >= state.budget.step_deadline:
            state.sweep_stop_reason = "time_budget_exhausted"
            return True
        if leaf.hidden_backlog:
            return False
        state.noop_reason = "no eligible raw backlog outside fresh tail"
        if state.threshold_full_sweep_active:
            state.sweep_raw_drained = True
            state.sweep_stop_reason = "raw_prefix_drained"
        return True

    def _admit_leaf_and_adopt_replay(
        self, state: _CompressionState, leaf: _LeafState,
        leaf_passes: int, sweep_step_done: Callable[[str, float], float],
    ) -> tuple[Literal["next", "break", "continue", "return"], Optional[List[Dict[str, Any]]]]:
        """Admit one leaf pass and adopt already committed replay."""
        if self._compaction_is_closing() or (state.preparing_promotion and self._compress_binding_changed()):
            return "return", state.host_messages
        self._update_depth_catchup(state)
        if state.threshold_full_sweep_active and time.monotonic() >= state.budget.step_deadline:
            state.sweep_stop_reason = "time_budget_exhausted"
            return "break", None
        if not state.preparing_promotion and not self._admit_foreground_leaf_call(state, leaf_passes):
            return "break", None
        route_stop = self._summary_route_stop_applies(state.force_overflow)
        # #640: the first pass adopts a committed summary (#457) before the route stop; adoption needs no route.
        adopt_before_stop = route_stop and leaf_passes == 0 and not state.resumed_prefix
        if (scope := _UID_DROP_INPUT.get()) is not None and scope.owner is self:
            scope.adopt_before_stop = adopt_before_stop
        # #628: no level 3 leaf while every route is refused; a source stored whole with no call (#605 F2)
        # needs no route, so the stop is decided at the selected source.
        state.no_call_only = route_stop and not adopt_before_stop
        # review of #723: the input of refused passes since the last stored leaf, returned if none stores one
        state.refused_input = (state.refused_input or (state.working_messages, state.pressure_messages,
                                           state.dropped_replayed_scaffold_messages)) if route_stop else None
        # #1013: the tail's token cap measures what the active context replays (a quarantined
        # row as its placeholder), not the raw host text; pressure stays on the raw view.
        reset = state.window_reset
        masked = reset is not None and reset.masked
        leaf.fresh_tail_start = (reset.fresh_tail_start(state.working_messages) if masked
                                 else self._fresh_tail_start(state.working_messages))

        # Keep only a real system prompt anchored. Gateway sessions may
        # pass only conversation messages, so index 0 can be an old user
        # turn; that must remain eligible for compaction instead of being
        # replayed forever as fresh-looking intent.
        leaf.leading_anchor_count = reset.start if masked else self._leading_anchor_count(state.working_messages)
        step_started = time.monotonic() if state.threshold_full_sweep_active else 0.0
        leaf.publication_excluded_store_ids = self._get_store_ids_for_messages(
            state.working_messages[:leaf.leading_anchor_count]
        ) if leaf.leading_anchor_count else []  # #608: an empty slice maps to nothing
        if state.threshold_full_sweep_active and sweep_step_done("anchor_ids", step_started) >= state.budget.step_deadline:
            state.sweep_stop_reason = "time_budget_exhausted"
            return "break", None
        if leaf_passes == 0 and scope is not None and scope.owner is self:
            scope.drop_stage_reached = True
        leaf.filter_exclusion_proofs: Dict[int, Any] = {}
        leaf.hidden_backlog = False
        leaf.copy_lookup = []  # per-leaf only: backlog and input share one bounded twin read
        # #695: adoption checks committed lineage even when the retry's normal tail covers the whole list.
        if leaf.fresh_tail_start <= leaf.leading_anchor_count and not adopt_before_stop:
            # Also reached with threshold_full_sweep_active: a sweep whose
            # "drained" raw prefix is really a tail covering the whole
            # session must yield like any other blocked pass, or the sweep
            # condenses nothing and the deadlock survives in sweep mode.
            if self._maybe_engage_fresh_tail_pressure_yield(
                state.pressure_messages,
                state.observed_prompt_tokens,
                eligible_tokens=0,
            ):
                return "continue", None
            if self._full_tail_ends_pass(state, leaf, sweep_step_done):
                return "break", None

        leaf.candidate_start = leaf.leading_anchor_count
        replayed_head_ids = {id(row) for row in state.replayed_head_parts}
        while leaf.candidate_start < leaf.fresh_tail_start and (
            id(row := state.working_messages[leaf.candidate_start]) in replayed_head_ids
            or (self._is_regenerated_context_message(row)
                if self._compress_occurrences is None  # no v4 proof in force: the rc4 contract
                else self._compress_occurrences.get(id(row), (None, ()))[1] is None)
        ):
            leaf.candidate_start += 1
        # #457: a retry replays rows a cancelled attempt already committed; drop
        # those with the scaffold, keeping any row committed lineage does not hold.
        # Reuse the map when the pass maps this same list.
        drops, leaf.premapped_store_ids, kept = set(range(leaf.leading_anchor_count, leaf.candidate_start)), None, 0
        if state.covered_replies:
            drops.update(i for i, row in enumerate(state.working_messages) if id(row) in state.covered_replies)
        resumed = []
        if leaf_passes == 0 and not state.resumed_prefix and not leaf.hidden_backlog:
            step_started = time.monotonic() if state.threshold_full_sweep_active else 0.0
            resumed, store_ids, summary_tokens, kept = self._committed_replay_drops(
                state.working_messages, leaf.candidate_start
            )
            if state.threshold_full_sweep_active and sweep_step_done("replay_drops", step_started) >= state.budget.step_deadline:
                state.sweep_stop_reason = "time_budget_exhausted"
                if scope is not None and scope.owner is self:
                    scope.drop_stage_reached = False
                return "break", None
            if ((scope := _UID_DROP_INPUT.get()) is not None and scope.owner is self and scope.before
                    and scope.matches_binding() and not self._compress_binding_changed()):
                working, start = state.working_messages, leaf.candidate_start
                scaffold = {i for i in resumed if leaf.leading_anchor_count <= i < leaf.fresh_tail_start
                            and self._host_uid_whole_scaffold(working[i], allow_task_list=False)}
                replay = {i: None if i in scaffold else (store_ids or {}).get(id(working[i])) for i in resumed}
                held = getattr(store_ids, "held", {})
                base = (self._committed_replay_drops(
                    working, start, uid_first=False, **({"exclude_store_ids": held} if held else {}))[0]
                        if None in replay.values() or (not scope.uid_trimmed and hasattr(store_ids, "legacy_id")) else resumed)
                exempt = set(base) | scaffold
                scope.removed.update((id(working[i]), (sid, False, sid is None and i in exempt)) for i, sid in replay.items())
                if scope.uid_trimmed and scope.legacy_replay is None:
                    scope.legacy_replay = self._uid_trimmed_base_replay(scope.before, adopt_before_stop)
                elif not scope.uid_trimmed and base != resumed:
                    base_drops = set() if adopt_before_stop and not base else drops.union(base)
                    scope.legacy_replay = ([row for i, row in enumerate(working) if i not in base_drops],
                                           bool(base_drops), bool(base), base[0] - start if base else 0)
            state.resumed_prefix = bool(resumed)
            state.resumed_ahead = resumed[0] - leaf.candidate_start if resumed else 0  # kept rows before lineage
            leaf.premapped_store_ids = None if drops or resumed else store_ids
            if resumed:  # the committed summary replaces the dropped rows in the estimate
                resumed_tokens = count_messages_tokens([state.working_messages[index] for index in resumed])
                if state.depth_target_tokens:
                    freed = resumed_tokens - summary_tokens
                    if freed > 0:
                        freed = int(round(freed * state.depth_token_scale))
                    state.estimated_active_tokens = max(0, state.estimated_active_tokens - freed)
                else:
                    state.estimated_active_tokens = max(0, state.estimated_active_tokens - resumed_tokens + summary_tokens)
            drops.update(resumed)
        if adopt_before_stop and not state.resumed_prefix:  # #640: nothing adopted, so the #628 stop applies now
            if leaf.fresh_tail_start <= leaf.leading_anchor_count:  # a full tail stops here, as before the no-call source
                state.sweep_stop_reason = "summary_route_unavailable"
                return "break", None
            state.no_call_only, adopt_before_stop = True, False
        if drops:
            scaffold = state.working_messages[leaf.leading_anchor_count:leaf.candidate_start]
            if state.synthesized_head_ids:
                # Only a synthesized head has no durable row to exclude.
                scaffold = [row for row in scaffold if id(row) not in state.synthesized_head_ids]
            if scaffold or not replayed_head_ids:
                leaf.publication_excluded_store_ids.extend(self._get_store_ids_for_messages(scaffold))
            state.dropped_replayed_scaffold_messages = True
            state.working_messages = [message for index, message in enumerate(state.working_messages) if index not in drops]
            state.pressure_messages = [message for index, message in enumerate(state.pressure_messages) if index not in drops]
            leaf.candidate_start = leaf.leading_anchor_count
            leaf.fresh_tail_start = (reset.fresh_tail_start(state.working_messages) if masked
                                     else self._fresh_tail_start(state.working_messages))
            if leaf.fresh_tail_start <= leaf.leading_anchor_count and not state.resumed_prefix:
                # Only the summary head stood before the fresh tail. Stored rows that a survival fit cut before any
                # summary covered them can wait behind it, as behind a tail that covers the whole list.
                if self._full_tail_ends_pass(state, leaf, sweep_step_done):
                    return "break", None
            # A kept row at or below F has no raw store lineage for a new leaf: return it
            # raw after the committed summary instead of a pass that cannot publish.
            elif leaf.fresh_tail_start <= leaf.leading_anchor_count or (state.resumed_prefix and kept):
                state.noop_reason = "selected leaf chunk lacks raw store lineage"
                self._remember_stuck_window_refusal(state)
                return "break", None
        if adopt_before_stop:  # #640: the committed summary is adopted; no new leaf while every route is refused
            state.sweep_stop_reason = "summary_route_unavailable"
            return "break", None
        if resumed and state.depth_target_tokens and self._depth_target_reached(state):
            state.sweep_stop_reason = "depth_target_reached"
            self._last_threshold_full_sweep["depth_target_met"] = True
            return "break", None
        return "next", None

    def _filter_leaf_backlog(
        self, state: _CompressionState, leaf: _LeafState,
        dependent_reply_message_ids: set[int], sweep_step_done: Callable[[str, float], float],
    ) -> tuple[Literal["next", "break", "continue", "return"], Optional[List[Dict[str, Any]]]]:
        """Filter the leaf backlog while preserving exclusion and dependent proofs."""
        if leaf.candidate_start < leaf.fresh_tail_start:
            step_started = time.monotonic() if state.threshold_full_sweep_active else 0.0
            self._compress_run.store_ids_by_message_id = (
                state.window_reset.direct_map(state.working_messages)
                if state.window_reset is not None and state.window_reset.masked
                else leaf.premapped_store_ids
                if leaf.premapped_store_ids is not None and not state.head_in_order
                else self._get_store_id_map_for_messages(
                    state.working_messages[leaf.leading_anchor_count:],
                    **({"head_in_order": True, "late_messages": state.late_messages} if state.head_in_order else {}))
            )
            if state.threshold_full_sweep_active and sweep_step_done("store_id_map", step_started) >= state.budget.step_deadline:
                state.sweep_stop_reason = "time_budget_exhausted"
                return "break", None
            compactable_pairs = list(
                zip(
                    state.working_messages[leaf.candidate_start:leaf.fresh_tail_start],
                    state.pressure_messages[leaf.candidate_start:leaf.fresh_tail_start],
                )
            )
            kept_working: list[Dict[str, Any]] = []
            kept_pressure: list[Dict[str, Any]] = []
            dropped_ignored_backlog = False
            drop_dependent_reply = False
            for working_msg, pressure_msg in compactable_pairs:
                role = str(working_msg.get("role") or "")
                content_text = text_content_for_pattern_matching(working_msg.get("content")) or ""
                generated_dependent_reply = self._is_generated_ignored_dependent_reply(
                    working_msg,
                    content_text,
                )
                volatile_digest = self._active_replay_placeholder_digest(content_text)
                generated_volatile_placeholder = (
                    self._is_volatile_ignored_quarantine_placeholder(working_msg, content_text)
                    and volatile_digest is not None
                    and volatile_digest in self._load_generated_ignored_placeholder_hashes()
                )
                configured_filter_match = (
                    self._matches_ignore_message_patterns(working_msg)
                    or self._matches_ignore_message_patterns(pressure_msg)
                    or self._mapped_stored_row_matches_ignore_message_patterns(working_msg)
                )
                if (
                    configured_filter_match
                    or self._is_ignored_active_replay_placeholder(working_msg, content_text)
                    or generated_volatile_placeholder
                ):
                    mapped_store_id = (
                        self._compress_run.store_ids_by_message_id.get(
                            id(working_msg)
                        )
                    )
                    if mapped_store_id is not None:
                        store_id = int(mapped_store_id)
                        leaf.publication_excluded_store_ids.append(store_id)
                        stored = self._store.get(store_id)
                        if configured_filter_match:
                            leaf.filter_exclusion_proofs[store_id] = (
                                stored.get("content")
                                if stored is not None
                                and self._matches_ignore_message_patterns(
                                    stored,
                                    stored_row=True,
                                )
                                else _UNPROVEN_FILTER_EXCLUSION
                            )
                    dropped_ignored_backlog = True
                    if role in {"user", "system", "tool", "assistant"}:
                        drop_dependent_reply = True
                    continue
                if generated_dependent_reply:
                    dependent_reply_message_ids.add(id(working_msg))
                    if role in {"assistant", "tool"}:
                        drop_dependent_reply = True
                if drop_dependent_reply and role in {"assistant", "tool"}:
                    dependent_reply_message_ids.add(id(working_msg))
                    self._remember_generated_ignored_dependent_reply(working_msg, content_text)
                if role in {"user", "system"}:
                    drop_dependent_reply = False
                kept_working.append(working_msg)
                kept_pressure.append(pressure_msg)
            drop_dependent_reply_into_tail = drop_dependent_reply
            if dropped_ignored_backlog:
                state.dropped_replayed_scaffold_messages = True
                self._compress_dropped_ignored_rows = True  # #1013: the output needs a durable proof
                state.working_messages = (
                    state.working_messages[:leaf.candidate_start]
                    + kept_working
                    + state.working_messages[leaf.fresh_tail_start:]
                )
                state.pressure_messages = (
                    state.pressure_messages[:leaf.candidate_start]
                    + kept_pressure
                    + state.pressure_messages[leaf.fresh_tail_start:]
                )
                reset = state.window_reset
                leaf.fresh_tail_start = (reset.fresh_tail_start(state.working_messages)
                                         if reset is not None and reset.masked
                                         else self._fresh_tail_start(state.working_messages))
            if drop_dependent_reply_into_tail:
                tail_scan_start = max(leaf.fresh_tail_start, leaf.leading_anchor_count)
                pending_tail_dependents: list[tuple[Dict[str, Any], str]] = []
                saw_tail_boundary = False
                for tail_msg in state.working_messages[tail_scan_start:]:
                    if not isinstance(tail_msg, dict):
                        continue
                    tail_role = str(tail_msg.get("role") or "")
                    if tail_role in {"user", "system"}:
                        saw_tail_boundary = True
                        break
                    if tail_role in {"assistant", "tool"}:
                        tail_text = text_content_for_pattern_matching(tail_msg.get("content")) or ""
                        self._remember_generated_ignored_dependent_reply(tail_msg, tail_text)
                        pending_tail_dependents.append((tail_msg, tail_text))
                if saw_tail_boundary or leaf.leading_anchor_count > 0 or kept_working:
                    for tail_msg, _tail_text in pending_tail_dependents:
                        dependent_reply_message_ids.add(id(tail_msg))
            if dropped_ignored_backlog and leaf.fresh_tail_start <= leaf.leading_anchor_count:
                state.noop_reason = "selected leaf chunk lacks raw store lineage"
                self._remember_stuck_window_refusal(state)
                return "break", None
        return "next", None

    def _settle_leaf_stop(
        self, state: _CompressionState, warn_rejected: Callable[[], None],
    ) -> None:
        """Settle the leaf stop without changing a committed partial result."""
        if state.promoted_leaves:
            estimated_prompt = state.estimated_active_tokens + state.depth_load_addend
            low_water = state.prep_stop_line or state.prep_low_water
            logger.info("LCM promoted %d prepared leaves: tokens_freed=%d low_water=%d at_low_water=%s",
                        state.promoted_leaves, state.prep_freed, int(low_water), estimated_prompt <= low_water)
        self._end_pre_leaf_phase(state.budget, "leaf" if state.leaf_compacted_this_turn else "stopped")
        if state.no_call_only:  # #628: this pass stored no leaf while every route is refused
            state.sweep_stop_reason, state.sweep_raw_drained = "summary_route_unavailable", False
            # review of #723: and returns the list it started with (no scaffold or ignored-backlog edit of its own)
            state.working_messages, state.pressure_messages, state.dropped_replayed_scaffold_messages = state.refused_input
        if (
            state.threshold_full_sweep_active
            and not state.sweep_raw_drained
            and not state.sweep_stop_reason
            and state.leaf_passes >= state.max_leaf_passes
        ):
            state.sweep_stop_reason = "pass_budget_exhausted"

        if state.sweep_stop_reason == "summary_route_unavailable":
            seconds_left = self._summary_route_seconds_left()
            logger.warning(
                "LCM compaction stopped: summary route unavailable (circuit open, %ds left); %d leaves written, "
                "backlog kept",
                seconds_left,
                state.leaf_passes,
            )
            if not state.leaf_compacted_this_turn:
                state.noop_reason = "summary route unavailable"
                self._start_sweep_budget_hold(seconds_left, turn_paced=(
                    self._sweep_budget_hold_turn_paced
                    and self._sweep_budget_hold_active()
                    and (strike := self._hung_summary_strike) is not None
                    and strike[0] == self._hold_conversation_key()
                ))
        elif state.sweep_stop_reason == "summary_result_rejected":
            warn_rejected()
            if not state.leaf_compacted_this_turn:
                state.noop_reason = state.budget.summary_rejection_reason()

        if state.budget.hung_route is not None:
            first_hang = (
                (strike := self._hung_summary_strike) is None
                or strike[0] != self._hold_conversation_key())
            if not first_hang:
                # #1369: even an exempt forced retry consumes the pending turn-end release.
                self._sweep_budget_hold_turn_paced = False
            if not state.force_overflow:
                if first_hang:
                    self._hung_summary_strike = (self._hold_conversation_key(), state.budget.hung_route)
                if self._hung_summary_route_has_fallback(state.budget):
                    self._no_progress_candidate = False  # let the next automatic pass try the fallback
                    logger.info(
                        "LCM skipping sweep budget hold: hung summary route %s opened its circuit; "
                        "fallback route available", state.budget.hung_route,
                    )
                else:
                    if first_hang:
                        self._no_progress_candidate = False
                    self._start_sweep_budget_hold(turn_paced=first_hang)


    def _uid_pretrim_replay_drops(
        self, before: List[Dict[str, Any]], adopt_before_stop: bool, occurrences=None,
    ) -> tuple[set[int], int, int, list[int]]:
        """Return the mode-unset replay drops and the indexes used for adoption."""
        leading, tail = self._leading_anchor_count(before), self._fresh_tail_start(before)
        if tail <= leading:
            return set(), leading, leading, []
        start = leading
        if occurrences is None:
            occurrences = self._compress_occurrences
        while start < tail and (
            self._is_regenerated_context_message(before[start])
            if occurrences is None
            else occurrences.get(id(before[start]), (None, ()))[1] is None
        ):
            start += 1
        resumed = self._committed_replay_drops(before, start, uid_first=False)[0]
        drops = set() if adopt_before_stop and not resumed else set(range(leading, start)).union(resumed)
        return drops, leading, start, resumed

    def _uid_restore_needs_tool_stubs(
        self, scope: _CompactionUidDropState, *, adopt_before_stop: bool, occurrences=None,
    ) -> bool:
        if scope.legacy_replay is not None:
            return True
        return scope.drop_stage_reached and bool(
            self._uid_pretrim_replay_drops(scope.before, adopt_before_stop, occurrences=occurrences)[0]
        )

    def _uid_trimmed_base_replay(
        self, before: List[Dict[str, Any]], adopt_before_stop: bool,
    ) -> Optional[tuple[List[Dict[str, Any]], bool, bool, int]]:
        """Reconstruct the mode-unset replay decision from the pre-trim view."""
        drops, leading, start, resumed = self._uid_pretrim_replay_drops(before, adopt_before_stop)
        if not drops:
            return None
        working = [row for index, row in enumerate(before) if index not in drops]
        if leading < len(working) and (remainder := self._generated_context_carrier_remainder(working[leading])) is not None:
            row = working[leading]
            own = row.get("message_uid")
            absorbed = row.get("_absorbed_message_uids", ())
            if not isinstance(own, str) or not own or not isinstance(absorbed, (list, tuple)) or len(absorbed) > 1:
                return None
            if absorbed and (not isinstance(absorbed[0], str) or not absorbed[0] or absorbed[0] == own):
                return None
            if self._host_uid_engine_uids({own, *absorbed}) != {own}:
                return None
            working[leading] = {"role": "user", "content": remainder}
            if absorbed:
                # Deliberately differ from survival fit: the opening user's
                # stored row can lack a UID binding until the next cold bind.
                working[leading]["message_uid"] = absorbed[0]
        return working, True, bool(resumed), resumed[0] - start if resumed else 0

    def _replayed_head_covers_frontier(self, state: _CompressionState) -> bool:
        occurrences = getattr(self, "_compress_occurrences", None)
        if not occurrences or not self._emission_proof_matches_binding(
            self._active_emission_proof(), self._emission_binding(),
        ):
            return False
        anchor = state.anchor_source_messages
        start = self._leading_anchor_count(anchor)
        end = start + len(anchor) - len(state.working_messages)
        separator = "\n\n---\n\n"
        spans = []
        for index, row in enumerate(anchor[start:end], start):
            entry, identity = occurrences.get(id(row), (None, ()))
            if (identity is not None or not entry.generated_span or entry.output_index != index
                    or entry.kind not in {"summary", "objective"}):
                return False
            spans.append(separator + entry.generated_span + separator)
        load_coverage = getattr(self, "_load_legacy_coverage_line", None)
        if load_coverage is not None and not any("\nCovers: " in span for span in spans):
            load_coverage = None
        for node in self._summary_frontier_nodes():
            if load_coverage is not None:
                node = load_coverage(node)
            if not any(separator + part + separator in span
                       for part in summary_part_renderings(node) for span in spans):
                return False
        return True

    def _finish_without_leaf(
        self, state: _CompressionState, messages: List[Dict[str, Any]],
        warn_rejected: Callable[[], None],
    ) -> tuple[Literal["next", "return"], Optional[List[Dict[str, Any]]]]:
        """Finish a no-leaf run, or continue to post-leaf condensation."""
        if self._compress_binding_changed():
            return "return", messages
        if not state.leaf_compacted_this_turn:
            keep_host_view = state.skipped_unprojected_summary_head
            if state.window_reset is not None and state.window_reset.masked:
                state.working_messages = state.window_reset.view
                state.pressure_messages = messages
                state.dropped_replayed_scaffold_messages = state.resumed_prefix = False
            uid_base = restored_uid_trim = False
            if (scope := _UID_DROP_INPUT.get()) is not None and scope.owner is not self:
                scope = None
            if keep_host_view:
                # The retry never published a leaf. Clean the ingest replay
                # with its summary head still attached.
                state.working_messages = state.pressure_messages = state.replay_messages
                state.dropped_replayed_scaffold_messages = state.resumed_prefix = False
            elif scope is not None and scope.uid_trimmed:
                if scope.legacy_replay is not None and scope.matches_binding() and not state.force_overflow:
                    (state.working_messages, state.dropped_replayed_scaffold_messages,
                     state.resumed_prefix, state.resumed_ahead) = scope.legacy_replay
                    state.pressure_messages = state.working_messages
                    uid_base = True
                else:
                    state.working_messages = scope.before
                    state.dropped_replayed_scaffold_messages = state.resumed_prefix = False
                    restored_uid_trim = True
                if scope.matches_binding():
                    self._compress_host_rows_consumed = 0
                    if state.sweep_stop_reason == "time_budget_exhausted":
                        self._no_progress_candidate = False
                if not uid_base:
                    _UID_DROP_INPUT.set(None)
            elif scope is not None and scope.legacy_replay is not None:
                (state.working_messages, state.dropped_replayed_scaffold_messages,
                 state.resumed_prefix, state.resumed_ahead) = scope.legacy_replay
            if state.pre_leaf_condensation_reason == "summary_result_rejected":
                warn_rejected()
            if state.sweep_stop_reason == "time_budget_exhausted":
                state.noop_reason = "threshold sweep time budget spent before the first leaf"
                logger.warning(
                    "LCM threshold sweep spent its time budget before the first leaf: %.1fs (budget %.0fs); steps: %s",
                    time.monotonic() - state.budget.t0,
                    state.budget.hard,
                    ", ".join(f"{step}={seconds:.1f}s" for step, seconds in state.sweep_step_seconds.items()),
                )
                if (not state.force_overflow and state.pre_leaf_condensation_passes == 0
                        and state.budget.hung_route is None  # #909: stored condensation is progress
                        and not getattr(state.budget, "deadline_yield", False)):  # #2924: a yield arms no hold
                    # #3450: the next pass keeps its time for a leaf. #3081: it asks for a leaf of the usual size.
                    if state.slow_merge_asked or state.larger_leaf_tried:
                        self._no_progress_candidate = False
                    else:
                        self._start_sweep_budget_hold()
            self._refresh_raw_backlog_debt(
                state.working_messages,
                observed_tokens=state.observed_prompt_tokens,
            )
            if not keep_host_view and state.force_overflow and len(messages) >= 1:
                leading_anchor_count = self._leading_anchor_count(state.working_messages)
                compressed = self._assemble_overflow_recovery_context(
                    state.working_messages[0] if leading_anchor_count else None,
                    state.working_messages[leading_anchor_count:],
                    assembly_cap_override=state.recovery_assembly_cap,
                    preserve_latest_user=True,
                    **(
                        {"retained_user_message": state.working_messages[1]}
                        if leading_anchor_count == 2
                        else {}
                    ),
                )
                return "return", self._finalize_forced_overflow_result(
                    state.working_messages,
                    compressed,
                    assembly_cap_override=state.recovery_assembly_cap,
                    ingest_cleanup_changed_active_context=state.ingest_cleanup_changed_active_context,
                )
            active_context_messages = self._drop_preexisting_generated_ignored_dependent_eof_replies(
                state.working_messages,
                state.preexisting_dependent_reply_records,
                **({"paired_host_view": messages} if keep_host_view else {}),
            )
            adopted_assembly_cap = None
            kept_host_view = (  # #2854; under the uid mode the base's replay decision below stays
                (not uid_recognition_enabled(self) or uid_base)
                and state.dropped_replayed_scaffold_messages and not state.pre_leaf_condensation_passes
                and not (state.resumed_prefix or state.ingest_cleanup_changed_active_context
                         or self._compress_dropped_ignored_rows or self._ingest_cursor_needs_reconcile)
                and self._ingest_cursor == len(messages)
                and active_context_messages is state.working_messages and self._replayed_head_covers_frontier(state)
                and state.recovery_assembly_cap is None
                and ((assembly_cap := self._effective_assembly_token_cap()) is None
                     or count_messages_tokens(messages) <= assembly_cap)
                and self._sanitize_active_context_messages(active_context_messages) == active_context_messages
                and (active_tail := active_context_messages[self._leading_anchor_count(active_context_messages):])
                == self._stub_large_tool_results_for_active_replay(active_tail, write=False)
            )
            leading_anchor_count = (
                self._leading_anchor_count(active_context_messages)
                if uid_base or (not kept_host_view and state.dropped_replayed_scaffold_messages) else 0
            )
            if kept_host_view:
                sanitized_messages = messages
            elif state.dropped_replayed_scaffold_messages:
                if state.resumed_ahead == 1 and leading_anchor_count == 1 and active_context_messages[1].get("role") == "user":
                    leading_anchor_count = 2  # #457: attempt 1's retained anchor, kept, goes back ahead of its summary
                anchor_leading_count = self._leading_anchor_count(state.anchor_source_messages)
                self._pending_context_anchor_messages = state.anchor_source_messages[anchor_leading_count:]
                try:
                    if uid_base:
                        adopted_assembly_cap = self._effective_assembly_token_cap()
                    sanitized_messages = self._assemble_context(
                        active_context_messages[0] if leading_anchor_count else None,
                        active_context_messages[leading_anchor_count:],
                        assembly_cap_override=(
                            _NO_LEAF_ASSEMBLY_SELECTION_ROOM if adopted_assembly_cap is not None
                            else state.recovery_assembly_cap
                        ),
                        **(
                            {"retained_user_message": active_context_messages[1]}
                            if leading_anchor_count == 2
                            else {}
                        ),
                    )
                finally:
                    self._pending_context_anchor_messages = None
            else:
                sanitized_messages = self._sanitize_active_context_messages(
                    active_context_messages,
                    insert_missing_tool_stubs=restored_uid_trim and self._uid_restore_needs_tool_stubs(
                        scope, adopt_before_stop=scope.adopt_before_stop,
                    ),
                )
                if keep_host_view and sanitized_messages == messages:
                    sanitized_messages = messages
                if restored_uid_trim and scope.matches_binding():
                    self._ingest_cursor = len(sanitized_messages)
            if uid_base:
                if not kept_host_view:
                    guarded = self._guard_uid_covered_drop(sanitized_messages)
                    # The assembly cap cannot drop uncovered tail rows in a no-leaf pass.
                    tail_uids = {uid for row in state.working_messages[leading_anchor_count:]
                                 if isinstance(uid := row.get("message_uid"), str) and uid}
                    emitted_uids = {uid for row in sanitized_messages
                                    for uid in (row.get("message_uid"), *(row.get("_absorbed_message_uids") or ()))
                                    if isinstance(uid, str) and uid}
                    if (guarded is not sanitized_messages or not tail_uids <= emitted_uids
                            or (adopted_assembly_cap is not None
                                and count_messages_tokens(sanitized_messages) > adopted_assembly_cap)):
                        sanitized_messages = self._sanitize_active_context_messages(
                            scope.before, insert_missing_tool_stubs=True,
                        )
                        self._ingest_cursor = len(sanitized_messages)
                        state.working_messages = scope.before
                        state.dropped_replayed_scaffold_messages = state.resumed_prefix = False
                _UID_DROP_INPUT.set(None)
            if not kept_host_view and (sanitized_messages != state.working_messages
                                       or state.ingest_cleanup_changed_active_context):
                # _ingest_messages() already advanced the cursor to the original
                # active-context length. If the host continues from a sanitized
                # or reassembled context, keeping the old cursor could make the
                # next appended messages look already ingested. This applies to
                # content-only cleanup as well as dropped-message cleanup.
                self._ingest_cursor = len(sanitized_messages)
                # A resumed committed prefix returns that compaction's output.
                self._last_compression_status = "compacted" if state.resumed_prefix else "sanitized"
                if state.unattributed_leaf_refused:  # #1147: the refusal reason stays visible
                    self._last_compression_noop_reason = state.noop_reason
                    self._note_fresh_tail_pressure_relieved()
                elif (state.noop_reason.startswith(_RETAINED_NOOP_REASON)
                      or (state.noop_reason and state.noop_reason == getattr(self, "_store_complete_empty_reason", ""))):
                    self._last_compression_noop_reason = state.noop_reason
                    logger.info("LCM compression no-op: %s", state.noop_reason)
                else:
                    self._last_compression_noop_reason = ""
                    self._note_fresh_tail_pressure_relieved()
            else:
                if state.dropped_replayed_scaffold_messages:
                    # The active context changed even though no new leaf node was
                    # written. Keep the cursor aligned with the returned context
                    # so the next appended turn is ingested instead of skipped.
                    self._ingest_cursor = len(sanitized_messages)
                self._last_compression_status = "noop"
                self._last_compression_noop_reason = state.noop_reason
                hidden_label = self._hidden_backlog_label()
                logger.info("LCM compression no-op: %s%s", state.noop_reason,
                            f", hidden_rows={hidden_label}" if hidden_label is not None else "")
            if state.threshold_full_sweep_active:
                duration_ms = (time.perf_counter() - state._compress_started) * 1000.0
                # #605: a stored pre-leaf condensation is progress, so its stop is a partial one, not a no-op.
                condensed_then_stopped = (
                    state.pre_leaf_condensation_passes > 0
                    and state.sweep_stop_reason in _THRESHOLD_FULL_SWEEP_PARTIAL_STOP_REASONS
                )
                self._last_threshold_full_sweep = {
                    **self._last_threshold_full_sweep,
                    "status": "partial" if condensed_then_stopped else "noop",
                    "duration_ms": round(duration_ms, 3),
                    "stop_reason": state.sweep_stop_reason or state.noop_reason,
                    "budget_exhausted": state.sweep_stop_reason
                    in {"pass_budget_exhausted", "time_budget_exhausted"},
                    **self._hidden_backlog_status(),
                }
            self._write_generated_ignored_placeholder_hash_counts(
                self._generated_placeholder_digest_budget_for_active_replay(sanitized_messages)
            )
            self._write_generated_ignored_placeholder_hash_ordinals(
                self._generated_placeholder_digest_ordinals_for_active_replay(sanitized_messages)
            )
            # Only a classified ordinary terminal result proves unchanged work.
            # Budget/route/rejection/error stops leave the scan incomplete and
            # retain their separate process-local pacing instead.
            self._no_progress_proof_complete = bool(
                state.sweep_stop_reason in {"", "raw_prefix_drained"}
                and state.pre_leaf_condensation_reason in {"", "summary_prefix_target_reached"}
                and not state.unattributed_leaf_refused
                and state.noop_reason != "selected leaf chunk lacks raw store lineage"
                and not state.budget.summary_failure and state.budget.hung_route is None
            )
            self._no_progress_proof_fingerprint = (
                self._no_progress_fingerprint() if self._no_progress_proof_complete else None
            )
            return "return", sanitized_messages
        return "next", None


    def _condense_after_leaves(
        self, state: _CompressionState, focus_topic: Optional[str], warn_rejected: Callable[[], None],
    ) -> tuple[Literal["next", "return"], Optional[List[Dict[str, Any]]]]:
        # Step 6: Check if condensation is needed. A threshold full sweep only
        # condenses after the eligible raw prefix has been drained, and shares
        # the same total pass/deadline budget as its leaf work.
        if self._compaction_is_closing():
            return "return", state.host_messages
        state.pre_condensation_context = self._assemble_committed_compaction_context(
            state.working_messages,
            state.anchor_source_messages,
            state.recovery_assembly_cap,
        )
        state.condensation_passes = 0
        # #652: a route that just rejected the pre-leaf condensation is not asked again in this call.
        state.post_drain_condensation_skipped = ""
        try:
            if state.threshold_full_sweep_active:
                post_leaf_condensation = state.sweep_raw_drained or state.sweep_stop_reason == "depth_target_reached" or (
                    state.sweep_stop_reason == "prepared_leaves_promoted" and state.prep_stop_line > 0)
                cached_only = post_leaf_condensation and (
                    self._prepared_work_is_enough(state) and self._due_merge_waits(state)
                    or state.typed_on_prepared)
                if post_leaf_condensation and state.pre_leaf_condensation_reason == "summary_result_rejected":
                    state.post_drain_condensation_skipped = "pre_leaf_rejected"
                    state.sweep_stop_reason = "summary_result_rejected"
                elif post_leaf_condensation:
                    cached_passes = state.pre_leaf_cached_condensation_passes
                    foreground_pre_leaf_passes = state.pre_leaf_condensation_passes - cached_passes
                    remaining_passes = max(
                        0,
                        _THRESHOLD_FULL_SWEEP_MAX_PASSES - state.leaf_passes + state.cover_notes_written - foreground_pre_leaf_passes,
                    )
                    if (state.focus_topic is None and self._config.background_leaf_prep_enabled
                            and self._config.background_merge_prep_enabled
                            and not state.started_oversized and cached_passes and not state.budget.progress):
                        state.budget.progress = "condensation"
                    self._update_depth_catchup(state)

                    def credit_group(before: int, after: int) -> None:
                        self._credit_condensation_saving(state, before, after)
                        self._update_depth_catchup(state)
                        if self._depth_target_reached(state):
                            self._last_threshold_full_sweep["depth_target_met"] = True

                    def record_cached_merge() -> None:
                        nonlocal cached_passes
                        cached_passes += 1

                    state.condensation_passes, condensation_reason = (
                        self._run_threshold_sweep_condensation(
                            target_tokens=state.sweep_target_tokens,
                            pass_budget=remaining_passes,
                            deadline=state.budget.step_deadline,
                            focus_topic=focus_topic,
                            allow_prepared=state.focus_topic is None,
                            on_cached_merge=record_cached_merge,
                            **({"cached_only": True, "any_depth": True} if cached_only else {}),
                            **({"on_stored": credit_group} if state.depth_target_tokens else {}),
                        )
                    )
                    preserve_depth_stop = state.sweep_stop_reason == "depth_target_reached" and (
                        condensation_reason == "time_budget_exhausted"
                        or (not state.condensation_passes and condensation_reason == "summary_prefix_target_reached")
                    )
                    target_reached = self._depth_target_reached(state)
                    if target_reached:  # also by merges that were stored before the leaves were counted
                        self._last_threshold_full_sweep["depth_target_met"] = True
                    if cached_only and condensation_reason not in _CACHED_MERGE_FAILURES:
                        state.sweep_stop_reason = "depth_target_reached" if target_reached else "prepared_leaves_promoted"
                    elif not preserve_depth_stop:
                        state.sweep_stop_reason = condensation_reason
            elif state.typed_with_prep:
                # It stores the merges that are ready. It asks for one that is due only if it found no ready leaf and the
                # summaries take more than twice their target: nobody else merges in a chat that is only compacted by hand.
                state.condensation_passes, _ = self._run_threshold_sweep_condensation(
                    target_tokens=state.sweep_target_tokens, pass_budget=0, deadline=state.sweep_deadline,
                    focus_topic=focus_topic, cached_only=True, any_depth=True,
                )
                if state.leaf_passes and not state.promoted_leaves and not self._due_merge_waits(state):
                    state.condensation_passes += self._maybe_condense(focus_topic=focus_topic, at_most=1)
            else:
                state.condensation_passes = self._maybe_condense(
                    focus_topic=focus_topic,
                    force_overflow=state.force_overflow,
                    allow_prepared=state.focus_topic is None,
                )
        except Exception as exc:
            if self._compress_binding_changed():
                return "return", state.host_messages
            if not _is_sqlite_locked_error(exc):
                raise
            return "return", self._fail_open_after_publication_failure(
                state.pre_condensation_context,
                exc,
                compress_started=state._compress_started,
                threshold_full_sweep_active=state.threshold_full_sweep_active,
                recovery_assembly_cap=state.recovery_assembly_cap,
                leaf_passes=state.leaf_passes,
                condensation_passes=state.pre_leaf_condensation_passes + int(
                    getattr(exc, "lcm_completed_condensation_passes", 0)
                ),
                context_is_assembled=True,
            )
        if self._compress_binding_changed() or self._compaction_is_closing():
            return "return", state.host_messages
        if (
            state.sweep_stop_reason == "summary_result_rejected"
            or state.pre_leaf_condensation_reason == "summary_result_rejected"
            or (not state.threshold_full_sweep_active  # _maybe_condense sets it fresh on this path only
                and self._last_condensation_suppressed_reason == "summary_result_rejected")
        ):
            warn_rejected()

        return "next", None

    def _finish_with_leaf(
        self, state: _CompressionState, messages: List[Dict[str, Any]], current_tokens: Optional[int],
    ) -> List[Dict[str, Any]]:
        if self._compress_binding_changed():
            return messages
        # Step 7: Assemble new active context
        self._refresh_raw_backlog_debt(
            state.working_messages,
            observed_tokens=state.observed_prompt_tokens,
        )
        compressed = state.pre_condensation_context
        if state.condensation_passes:
            compressed = self._assemble_committed_compaction_context(
                state.working_messages,
                state.anchor_source_messages,
                state.recovery_assembly_cap,
            )
        self.compression_count += 1
        self._last_compaction_duration_ms = (time.perf_counter() - state._compress_started) * 1000.0
        logger.info(
            "LCM leaf compaction finished in %.1fms", self._last_compaction_duration_ms
        )
        self._last_compression_status = "compacted"
        self._last_compression_noop_reason = ""
        self._note_fresh_tail_pressure_relieved()
        if self._compress_binding_changed():
            return messages
        if state.recovery_assembly_cap is None:
            self._last_overflow_recovery_failed = False
        else:
            self._last_overflow_recovery_failed = (
                getattr(self, "_recovery_floor_shortfall", False)
                or count_messages_tokens(compressed) > state.recovery_assembly_cap + self._kept_reply_tokens(compressed)
            )
            if self._last_overflow_recovery_failed:
                logger.warning(
                    "LCM overflow recovery could not get under cap=%d after compaction; returning best-effort context (%d tokens)",
                    state.recovery_assembly_cap,
                    count_messages_tokens(compressed),
                )
        # Reset cursor to the length of the compressed context so that
        # only messages appended *after* this point get ingested next time.
        self._ingest_cursor = len(compressed)
        self._ingest_cursor_needs_reconcile = False

        logger.info(
            "LCM compaction #%d: %d messages → %d (%d leaf pass%s, %d→%d tokens%s, %d DAG nodes%s%s)%s",
            self.compression_count,
            len(messages),
            len(compressed),
            state.leaf_passes,
            "es" if state.leaf_passes != 1 else "",
            count_messages_tokens(messages),
            count_messages_tokens(compressed),
            f", host_tokens={current_tokens}" if current_tokens is not None and current_tokens > 0 else "",  # #627
            len(self._dag.get_session_nodes(self._session_id)),
            f", {state.level3_leaves} level 3 leaves" if state.level3_leaves else "",
            ", forced overflow recovery" if state.force_overflow else "",
            f", hidden_rows={self._hidden_backlog_label()}" if self._last_hidden_backlog is not None else "",
        )

        # ── Active-context cleanup / tool-pair guardrail (same as _assemble_context) ──
        # compress() output is consumed directly by the main loop in some
        # edge cases (e.g. forced overflow recovery bypassing _assemble_context).
        compressed = self._sanitize_active_context_messages(compressed)
        if state.threshold_full_sweep_active:
            total_passes = state.leaf_passes + state.pre_leaf_condensation_passes + state.condensation_passes
            duration_ms = (time.perf_counter() - state._compress_started) * 1000.0
            final_stop_reason = state.sweep_stop_reason or "raw_prefix_drained"
            running_sweep = self._last_threshold_full_sweep
            self._last_threshold_full_sweep = {
                "status": (
                    "partial" if final_stop_reason in _THRESHOLD_FULL_SWEEP_PARTIAL_STOP_REASONS else "completed"
                ),
                "leaf_passes": state.leaf_passes,
                **({"promoted_leaves": state.promoted_leaves} if state.promoted_leaves else {}),  # #787
                "condensation_passes": state.pre_leaf_condensation_passes + state.condensation_passes,
                "pre_leaf_condensation_passes": state.pre_leaf_condensation_passes,
                "pre_leaf_condensation_stop_reason": state.pre_leaf_condensation_reason,
                "post_drain_condensation_skipped": state.post_drain_condensation_skipped,
                "total_passes": total_passes,
                "duration_ms": round(duration_ms, 3),
                "tokens_before": self._last_threshold_full_sweep["tokens_before"],
                "tokens_after": count_messages_tokens(compressed),
                "summary_prefix_tokens_before": state.sweep_summary_prefix_before,
                "summary_prefix_tokens_after": self._summary_frontier_tokens(),
                "summary_prefix_target_tokens": state.sweep_target_tokens,
                "stop_reason": final_stop_reason,
                "budget_exhausted": final_stop_reason
                in {"pass_budget_exhausted", "time_budget_exhausted"},
                **({key: running_sweep[key] for key in (
                    "depth_target_tokens", "fixed_load_tokens", "whole_prompt_tokens_after", "depth_target_met",
                    "depth_token_scale",
                )} if state.depth_target_tokens else {}),
                **({"prepared_stop_line_tokens": int(state.prep_stop_line)}
                   if state.depth_target_tokens and final_stop_reason == "prepared_leaves_promoted" else {}),
                **self._hidden_backlog_status(),
            }
        self._write_generated_ignored_placeholder_hash_counts(
            self._generated_placeholder_digest_budget_for_active_replay(compressed)
        )
        self._write_generated_ignored_placeholder_hash_ordinals(
            self._generated_placeholder_digest_ordinals_for_active_replay(compressed)
        )
        record_successful_compaction = getattr(
            self,
            "_record_successful_compaction_telemetry",
            None,
        )
        if callable(record_successful_compaction):
            record_successful_compaction()

        return compressed

    def _selected_leaf_source_ids(self, leaf: _LeafState) -> dict[int, tuple[int, ...]]:
        """Return the durable source IDs for each input object, including merged rows."""
        full_map = self._compress_run.store_ids_by_message_id or {}
        direct = {
            id(message): full_map.get(id(leaf.sources.get(id(message), message)))
            for message in leaf.summary_input_chunk
        }
        return self._leaf_source_groups(direct, leaf.anchor_claims)

    def _leaf_source_groups(self, direct, claims):
        full_map = self._compress_run.store_ids_by_message_id or {}
        bases = {}
        ancestry = {}
        frontier = int(self._last_compacted_store_id or 0)
        if _strict_reset_attribution.get() is not self:
            claimed = [store_id for row_ids in claims.values() for store_id in row_ids]
            candidates = dict.fromkeys([*(source_id for source_id in direct.values() if source_id is not None), *claimed])
            cache = self._active_leaf_budget_cache()
            if cache is not None:
                if frontier < cache.frontier:
                    cache.ancestry.clear()
                    cache.merge_bases.clear()
                    cache.merge_checked.clear()
                cache.frontier = frontier
                ancestry = cache.ancestry
                bases = cache.merge_bases
            missing = [sid for sid in candidates if sid not in ancestry]
            if missing:
                self._with_merge_append_bases(
                    missing, set(full_map.values()), bases=bases,
                    **({"checked": cache.merge_checked} if cache is not None else {}),
                )
                ancestry.update((sid, merge_append_source_ids(sid, bases)) for sid in missing)
        groups = {}
        for identity, source_id in direct.items():
            ids = set(claims.get(identity, ()))
            if source_id is not None:
                ids.add(source_id)
            groups[identity] = tuple(sorted({
                ancestor for row_id in ids for ancestor in ancestry.get(row_id, (row_id,))
                if ancestor == row_id or ancestor > frontier
            }))
        return groups

    def _selected_leaf_stamps(self, leaf: _LeafState, *, user_origins: SenderOrigins | None = None):
        """Keep stamps with the input objects through sorting and rescue."""
        cache = self._active_leaf_budget_cache()
        if cache is not None and cache.failed:
            return {}
        ids_by_message = self._selected_leaf_source_ids(leaf)
        rows = {"row_cache": cache.rows} if cache is not None else {}
        if user_origins is None:
            return message_stamps(self._store.connection, ids_by_message, **rows)
        return message_stamps(
            self._store.connection, ids_by_message, user_origins=user_origins,
            user_messages={id(message) for message in leaf.summary_input_chunk if message.get("role") == "user"},
            **rows,
        )

    def _summarize_selected_leaf(
        self, state: _CompressionState, leaf: _LeafState,
        sweep_step_done: Callable[[str, float], float],
    ) -> tuple[Literal["next", "break", "continue", "return"], Optional[List[Dict[str, Any]]]]:
        """Summarize this selected leaf, preserving its call-scoped rescue hook."""
        if leaf.cover_note is not None:
            leaf.compacted_chunk = leaf.summary_input_chunk
            leaf.summary_text = leaf.cover_note.text
            leaf.level, leaf.rescue_attempts = 0, 0
            return "next", None
        sources, anchor_claims = leaf.sources, leaf.anchor_claims
        if not leaf.summary_input_chunk:
            leaf.compacted_chunk = leaf.selected_raw_chunk
            leaf.source_tokens = count_messages_tokens(leaf.selected_raw_chunk)
            leaf.summary_text = (
                "Filtered replies derived from ignored messages.\n"
                "[Expand for details: ignored-dependent reply]"
            )
            leaf.level = 0
            leaf.rescue_attempts = 0
        else:
            stamps = None
            policy_context = ""
            if getattr(self._config, "summary_input_stamps", False):
                try:
                    if origin_tags_enabled(self._config):
                        if state.sender_origins is None:
                            database = str(self._store.db_path)
                            if database == ":memory:":
                                database = self._store.connection
                            state.sender_origins = SenderOrigins(
                                database, self._conversation_id, platforms=self._config.summary_sender_platforms,
                            )
                        stamps = self._selected_leaf_stamps(leaf, user_origins=state.sender_origins)
                    else:
                        stamps = self._selected_leaf_stamps(leaf)
                except Exception as exc:
                    warn_summary_annotation("selected leaf stamps", exc)
                if stamps:
                    policy_context = summary_policy_context(self._config, merge=False)
                    if not policy_context:
                        stamps = None
            if state.no_call_only:
                batch = leaf.summary_input_chunk
                order = leaf.summary_order
                if stamps and order and all(id(message) in order for message in batch):
                    batch = sorted(batch, key=lambda message: order[id(message)])
                serialized, clipped = self._serialize_messages_with_clip(
                    batch, **({"stamps": [stamps.get(id(message)) for message in batch]} if stamps else {}),
                )
                if self._summary_route_stop_applies(state.force_overflow, None if clipped else serialized):
                    state.sweep_stop_reason = "summary_route_unavailable"
                    return "break", None
            promoting = state.preparing_promotion and leaf.prepared is not None
            if not promoting:
                self._end_pre_leaf_phase(state.budget, "first_leaf")
            step_started = time.monotonic() if state.threshold_full_sweep_active else 0.0
            self._last_leaf_level_3_verbatim = False
            self._last_leaf_content_filter_error = False
            try:
                full_map = self._compress_run.store_ids_by_message_id  # #1147 r1: use the full pass lineage.
                # A retry writes large results to files under the session of the moment: not after the chat has changed.
                def admit_rescue(chunk):
                    if self._compress_binding_changed():
                        return False
                    if leaf.can_be_stored is not None:
                        return leaf.can_be_stored(chunk)
                    return any(anchor_claims.get(id(m)) for m in chunk) or bool(
                        self._get_store_ids_for_messages([sources.get(id(m), m) for m in chunk], full_map))

                self._leaf_rescue_admit = admit_rescue
                self._leaf_summary_order = leaf.summary_order  # #2007: the serializer reads this leaf in store order
                summary_kwargs: dict[str, Any] = {"focus_topic": state.focus_topic}
                if leaf.prepared is None and stamps and policy_context:
                    summary_kwargs.update(stamps=stamps, policy_context=policy_context)
                if leaf.hidden_summary_budget is not None:
                    summary_kwargs["hidden_summary_budget"] = leaf.hidden_summary_budget
                    summary_kwargs["hidden_summary_route"] = leaf.hidden_summary_route
                if leaf.ordinary_budget and leaf.prepared is None:
                    summary_kwargs["ordinary_budget"] = leaf.ordinary_budget
                if state.threshold_full_sweep_active:
                    summary_kwargs["deadline"] = state.sweep_deadline
                date_audits: list[DateAudit] = []
                if leaf.prepared is None and getattr(self._config, "summary_prompt_version", 1) == 5:
                    summary_kwargs["date_audit_out"] = date_audits
                (
                    leaf.compacted_chunk,
                    leaf.source_tokens,
                    leaf.summary_text,
                    leaf.level,
                    leaf.rescue_attempts,
                ) = (self._summarize_leaf_chunk_with_rescue if leaf.prepared is None
                     else self._prepared_leaf_summary(leaf.prepared))(
                    leaf.summary_input_chunk,
                    **summary_kwargs,
                )
                leaf.date_audit = date_audits[0] if date_audits else getattr(leaf.prepared, "date_audit", None)
            except Exception as exc:
                if self._compress_binding_changed():
                    return "return", state.host_messages
                if isinstance(exc, SweepBudgetExhausted):
                    state.sweep_stop_reason = exc.reason  # #608: a stop, with or without a leaf (#605: or soft; any path)
                    return "break", None
                if isinstance(exc, UnattributedRescueRefused):  # #1147 r1: a safe no-op, before another call.
                    self._warn_unattributed_leaf(leaf.summary_input_chunk)
                    state.noop_reason, state.unattributed_leaf_refused = "selected leaf chunk lacks raw store lineage", True
                    self._remember_stuck_window_refusal(state)
                    return "break", None
                if (state.threshold_full_sweep_active and state.leaf_compacted_this_turn
                        or (state.cover_notes_written and state.cover_notes_written == state.leaf_passes
                            and not isinstance(exc, (LifecycleBindingChangedError, LifecyclePublicationConflictError)))):
                    state.sweep_stop_reason = "leaf_summary_error"
                    logger.warning(
                        "LCM threshold full sweep stopped after %d persisted leaf pass(es): %s",
                        state.leaf_passes,
                        exc,
                    )
                    return "break", None
                raise
            finally:
                self._leaf_rescue_admit = self._leaf_summary_order = None  # #1147 r1 / #2007: hooks for this call only
                if state.threshold_full_sweep_active:
                    sweep_step_done("summariser", step_started)
            if self._compress_binding_changed() or self._compaction_is_closing():
                return "return", state.host_messages
            # #652: no truncated level 3 leaf while the fit can rescue; the backlog stays. A level 3 that
            # is the whole source (it already fits the truncation budget) loses nothing and is written.
            if leaf.level == 3 and self._fit_can_rescue(state.force_overflow) and not (
                    self._last_leaf_level_3_verbatim or self._last_leaf_content_filter_error):
                state.sweep_stop_reason = "summary_result_rejected"
                return "break", None
        return "next", None

    def _matched_leaf_consumption(self, leaf: _LeafState, compacted_chunk, dependents: set[int]):
        """What the leaf consumes, and whether its rows were taken from the match of the whole list instead."""
        arguments = (leaf.selected_raw_chunk, compacted_chunk, leaf.sources, leaf.anchored_input, leaf.anchor_claims, dependents)
        consumption = self._leaf_consumption(*arguments)
        placed, consumed = self._compress_run.store_ids_by_message_id or {}, set(consumption[4])
        # Unplaced (None), or placed on another row than the chunk alone found; otherwise there is nothing to take over.
        rematched = (leaf.prepared is None and bool(leaf.summary_input_chunk)
                     and any(placed.get(id(message)) not in consumed for message in consumption[2])
                     and self._leaf_leaves_a_gap(leaf, consumption[4]))
        if rematched:
            # #1555: the chunk alone is matched a second time, and a copy that a summary already covers can take the row of
            # a later message with the same text. #3761: so can a large tool result that is stored twice, because alone it
            # prefers its latest copy. The rows between are then skipped, and the publication refuses the leaf.
            again = self._leaf_consumption(*arguments, placed_only=True)
            if self._rows_of_another_conversation(sorted({*again[4]} - consumed)):
                return consumption, False  # the publication would refuse those rows too, after a paid call
            consumption = again
        return consumption, rematched

    def _rows_of_another_conversation(self, store_ids: List[int]) -> bool:
        """The match of the whole list reads a session's rows whatever their conversation; a leaf may not cover them."""
        rows = [row for row in self._store.get_batch(store_ids).values()
                if not conversation_owns_stored_id(str(self._conversation_id or ""), row.get("conversation_id"))]
        if not rows:
            return False
        owners = provisional_publication_owners(self._store.connection, self._conversation_id, self._session_id)
        return any(row.get("conversation_id") not in owners.get(row["session_id"], ()) for row in rows)

    def _leaf_can_be_stored(self, leaf: _LeafState, chunk, dependents: set[int]) -> bool:
        """Ask before a call what the publication asks after it."""
        (_, _, _, sources, consumed), rematched = self._matched_leaf_consumption(leaf, chunk, dependents)
        return bool(consumed) and not (rematched and not sources) and not self._leaf_leaves_a_gap(leaf, consumed)

    def _build_leaf_publication(
        self, state: _CompressionState, leaf: _LeafState,
        dependent_reply_message_ids: set[int],
    ) -> tuple[Literal["next", "break", "continue", "return"], Optional[List[Dict[str, Any]]]]:
        """Build publication inputs only after confirming durable leaf coverage."""
        consumption, rematched = self._matched_leaf_consumption(leaf, leaf.compacted_chunk, dependent_reply_message_ids)
        leaf.compacted_chunk, leaf.compacted_positions, leaf.source_lookup_chunk, leaf.source_store_ids, leaf.consumed_store_ids = consumption
        leaf.selected_raw_len = len(leaf.source_lookup_chunk)
        note = leaf.cover_note
        leaf.source_tokens = note.source_tokens if note is not None else count_messages_tokens(leaf.source_lookup_chunk)
        if not leaf.consumed_store_ids or (rematched and not leaf.source_store_ids):
            # #1141: oldest-prefix rescue can discard the last durable source.
            self._warn_unattributed_leaf(leaf.compacted_chunk)  # #1147 r1: keep the publication backstop.
            state.noop_reason, state.unattributed_leaf_refused = "selected leaf chunk lacks raw store lineage", True
            self._remember_stuck_window_refusal(state)
            return "break", None
        if state.window_reset is not None and state.window_reset.masked:
            # Strict attribution can leave a mixed chunk with valid sources and a raw
            # row the walk did not tie to any stored occurrence. Keep that row (and
            # the rest of its host prefix) live even when the summary can publish.
            direct = self._compress_run.store_ids_by_message_id or {}
            proved = {id(leaf.sources.get(id(row), row)) for row in leaf.summary_input_chunk
                      if leaf.anchor_claims.get(id(row))}
            consumed = set(leaf.consumed_store_ids)
            first_unproved = next((i for i, row in enumerate(leaf.source_lookup_chunk)
                                   if direct.get(id(row)) not in consumed and id(row) not in proved),
                                  leaf.selected_raw_len)
            if first_unproved < leaf.selected_raw_len:
                end = tool_group_safe_end(leaf.selected_raw_chunk, first_unproved)
                leaf.selected_raw_len = end if end <= first_unproved else 0
        leaf.remaining_messages = state.working_messages[leaf.leading_anchor_count + leaf.selected_raw_len:]
        earliest_at, latest_at = note.time_bounds if note is not None else self._store.get_time_bounds(leaf.source_store_ids)
        unannotated_summary = leaf.summary_text
        if note is None and getattr(self._config, "summary_coverage_line", False) and leaf.summary_input_chunk:
            try:
                leaf.summary_text = with_coverage_line(
                    self._store.connection, leaf.source_store_ids, "messages", leaf.summary_text,
                    getattr(self._config, "summary_time_zone", "UTC"),
                    **({"deterministic": True} if leaf.level == 3 else {}),
                    **({"citation_dates": True} if citation_dates_enabled(self._config) else {}),
                )
            except Exception as exc:
                warn_summary_annotation("leaf coverage line", exc)
        leaf.summary_tokens = count_tokens(leaf.summary_text)

        leaf.node = SummaryNode(
            session_id=self._session_id,
            depth=0,
            summary=leaf.summary_text,
            token_count=leaf.summary_tokens,
            source_token_count=leaf.source_tokens,
            source_ids=leaf.source_store_ids,
            source_type="messages",
            created_at=time.time(),
            earliest_at=earliest_at,
            latest_at=latest_at,
            expand_hint=self._extract_expand_hint(unannotated_summary),
        )
        leaf.published_frontier = (
            max(leaf.consumed_store_ids) if leaf.consumed_store_ids else 0
        )
        publication_state = self._lifecycle.get_by_conversation(
            self._conversation_id
        )
        leaf.expected_frontier = int(
            getattr(publication_state, "current_frontier_store_id", 0)
        )
        leaf.carried_ranges = self._load_compression_carry_ranges()
        # An ignored-reply placeholder has no summary input and never scans hidden rows.
        leaf.filter_exclusion_proofs = self._stored_publication_filter_exclusions(
            leaf.expected_frontier,
            leaf.published_frontier,
            leaf.consumed_store_ids,
            leaf.filter_exclusion_proofs,
            leaf.carried_ranges,
            store_complete=bool(leaf.summary_input_chunk),
        )
        leaf.publication_excluded_store_ids.extend(leaf.filter_exclusion_proofs)
        return "next", None

    def _publish_selected_leaf(
        self, state: _CompressionState, leaf: _LeafState,
    ) -> tuple[Literal["next", "break", "continue", "return"], Optional[List[Dict[str, Any]]]]:
        """Publish one selected leaf without advancing uncommitted state."""
        if self._compress_binding_changed() or self._compaction_is_closing():
            return "return", state.host_messages
        try:
            self._publish_leaf_node(
                leaf.node,
                level=leaf.level,
                model=COVER_NOTE_MODEL if leaf.cover_note is not None else self._take_leaf_summary_model(),
                expected_frontier=leaf.expected_frontier,
                consumed_store_ids=leaf.consumed_store_ids,
                publication_excluded_store_ids=leaf.publication_excluded_store_ids,
                filter_exclusion_proofs=leaf.filter_exclusion_proofs,
                carried_ranges=leaf.carried_ranges,
                store_complete=bool(leaf.summary_input_chunk),
                before_publication=None if leaf.prepared is None else self._prepared_leaf_revalidation(
                    self._prepared_leaf_for_publication(leaf)),
                **({"window_reset": state.window_reset} if state.window_reset is not None else {}),
            )
        except Exception as exc:
            if self._compress_binding_changed():
                return "return", state.host_messages
            if leaf.prepared is not None:  # #787: counted by reason; a failed revalidation reruns the pass
                if isinstance(exc, leaf_prep.PromotionRejected):
                    self._reject_prepared_chain(leaf.prepared, exc.reason)
                    return "continue", None
                if isinstance(exc, (LifecycleBindingChangedError, LifecyclePublicationConflictError)):
                    self._reject_prepared_chain(leaf.prepared, "binding_changed" if isinstance(
                        exc, LifecycleBindingChangedError) else "frontier_moved" if "frontier generation changed"
                        in str(exc) else "fence_conflict")
            if (
                not _is_sqlite_locked_error(exc)
                and not isinstance(exc, LifecycleBindingChangedError)
                and not isinstance(exc, LifecyclePublicationConflictError)
            ):
                raise
            if _is_sqlite_locked_error(exc) and not state.leaf_passes and state.stub_first_fallback:
                self._store.rollback_pending_write()
                try:
                    exited = self._use_stub_first_fallback(state)
                except Exception as fallback_exc:
                    logger.warning("LCM stub-first fallback failed after leaf publication lock (%s)",
                                   type(fallback_exc).__name__)
                    self._store.rollback_pending_write()
                else:
                    if exited is not None:
                        return "return", exited
            fallback = state.working_messages
            context_is_assembled = False
            if state.leaf_passes or state.dropped_replayed_scaffold_messages:
                fallback = self._assemble_committed_compaction_context(
                    state.working_messages,
                    state.anchor_source_messages,
                    state.recovery_assembly_cap,
                )
                context_is_assembled = True
            return "return", self._fail_open_after_publication_failure(
                fallback,
                exc,
                compress_started=state._compress_started,
                threshold_full_sweep_active=state.threshold_full_sweep_active,
                recovery_assembly_cap=state.recovery_assembly_cap,
                leaf_passes=state.leaf_passes,
                condensation_passes=state.pre_leaf_condensation_passes,  # #653: completed pre-leaf passes
                context_is_assembled=context_is_assembled,
            )
        if leaf.date_audit is not None:
            record_summary_dates(
                leaf.date_audit, depth=leaf.node.depth, time_zone=getattr(self._config, "summary_time_zone", "UTC"),
                earliest_at=leaf.node.earliest_at, latest_at=leaf.node.latest_at,
            )
        return "next", None


    def _advance_after_leaf(
        self, state: _CompressionState, leaf: _LeafState,
        sweep_step_done: Callable[[str, float], float],
    ) -> tuple[Literal["next", "break", "continue", "return"], Optional[List[Dict[str, Any]]]]:
        """Advance the committed leaf and choose the next loop transfer."""
        if self._compress_binding_changed():
            return "return", state.host_messages
        state.head_in_order, state.late_messages = False, frozenset()  # #3548: the second choice was for this leaf only
        self._last_compacted_store_id = leaf.published_frontier
        published_ids = set(leaf.source_store_ids)
        escaped = [row for row in leaf.pending_escapes if row[0] in published_ids]
        # #2819: copies in view keep coverage. Selection reads the replay view, which ingest may rewrite
        # (redaction, placeholders); the host list covers forms it does not.
        self._record_retained_escape(escaped, [*state.host_messages, *state.replay_messages])
        if escaped and not self._compress_escaped:
            sid, role, kind = escaped[0]
            more = ", +%d more: %s" % (len(escaped) - 1, ",".join(str(s[0]) for s in escaped[1:])) if len(escaped) > 1 else ""
            logger.warning("LCM retained-occurrence fallback: leaf includes %d retained row(s) whole "
                           "(store_id=%d role=%s kind=%s%s) frontier=%d; the host view still holds them, "
                           "so their content is also summarised; source rows stay stored; cause: "
                           "host order disagrees with store order (#1162)",
                           len(escaped), sid, role, kind, more, self._store_complete_frontier())
        self._compress_escaped.extend(row for row in escaped if row not in self._compress_escaped)
        self._compress_host_rows_consumed += leaf.selected_raw_len
        self._compress_hidden_rows_consumed += len(leaf.compacted_chunk) - len(leaf.compacted_positions)
        note = leaf.cover_note
        if note is None:
            self._invalidate_rollups_for_published_node(leaf.node)
        elif state.prep_enabled:
            leaf_prep.ready_chain(str(self._store.db_path), str(self._conversation_id or ""), leaf.published_frontier)

        pressure_remaining_messages = state.pressure_messages[leaf.leading_anchor_count + leaf.selected_raw_len:]
        state.working_messages = state.working_messages[:leaf.leading_anchor_count] + leaf.remaining_messages
        state.pressure_messages = state.pressure_messages[:leaf.leading_anchor_count] + pressure_remaining_messages
        state.leaf_compacted_this_turn, state.no_call_only, state.refused_input = True, False, None
        state.budget.leaves += 1
        if note is None:
            state.budget.first_leaf_owed = False
            if state.preparing_promotion and leaf.prepared is not None:
                # Preserve first-publication telemetry without advancing call admission.
                if not state.budget.progress:
                    state.budget.prioritized_leaf_first = True
            else:
                state.budget.progress = state.budget.progress or "leaf"
            self._sweep_budget_hold_until = 0.0  # #608: a stored leaf ends the hold
            self._hung_summary_strike, self._sweep_budget_hold_turn_paced = None, False
            self._no_progress_hold, self._no_progress_candidate = None, False  # #651: hidden-only leaves too
            self._clear_persisted_no_progress_hold()
        else:
            state.cover_note_boundary = note.boundary
            state.cover_notes_written += 1
            state.max_leaf_passes += 1
        state.leaf_passes += 1
        # A carrier's summary prefix is rendered again after the leaf.
        credited_rows = []
        for row in leaf.source_lookup_chunk:
            remainder = self._generated_context_carrier_remainder(row)
            credited_rows.append(row if remainder is None else {**row, "content": remainder})
        credited = count_messages_tokens(credited_rows)
        freed = credited - leaf.summary_tokens
        if leaf.prepared is not None:  # #787: a promoted pass spends no summariser pass
            leaf_prep.promoted(str(self._store.db_path), self._conversation_id, leaf.prepared)
            state.promoted_leaves, state.max_leaf_passes = state.promoted_leaves + 1, state.max_leaf_passes + 1
            work_of(state.budget)["pieces_used"] += 1
            state.prep_freed += freed
            state.promoted_message_tokens += freed + leaf.summary_tokens
        state.level3_leaves += leaf.level == 3
        if state.depth_target_tokens:
            if freed > 0:
                freed = int(round(freed * state.depth_token_scale))
            state.estimated_active_tokens = max(0, state.estimated_active_tokens - freed)
            if note is None and self._depth_target_reached(state):
                state.sweep_stop_reason = "depth_target_reached"
                self._last_threshold_full_sweep["depth_target_met"] = True
                return "break", None
        else:
            state.estimated_active_tokens = max(0, state.estimated_active_tokens - freed)
        if note is not None:
            return "continue", None
        if leaf.prepared is not None:
            if not state.depth_target_tokens and state.estimated_active_tokens <= state.prep_low_water:
                state.sweep_stop_reason = "prepared_leaves_promoted"
                return "break", None
            if not state.threshold_full_sweep_active:
                return "continue", None  # the next prepared leaf, else the leaf path's own pass
        reset = state.window_reset
        masked = reset is not None and reset.masked
        if state.threshold_full_sweep_active:
            leaf.leading_anchor_count = self._leading_anchor_count(state.working_messages)
            remaining_fresh_tail_start = (reset.fresh_tail_start(state.working_messages) if masked
                                          else self._fresh_tail_start(state.working_messages))
            remaining_raw = state.working_messages[
                leaf.leading_anchor_count:remaining_fresh_tail_start
            ]
            if not remaining_raw:
                # #597: owned hidden backlog left above the frontier is not drained; the next pass takes it
                # (the loop's admission, deadline and pass budget still bound it).
                step_started = time.monotonic()
                hidden_left = self._store_complete_backlog(
                    state.working_messages, leaf.leading_anchor_count,
                    **({"full_map": reset.direct_map(state.working_messages)} if masked else {}),
                )
                sweep_step_done("store_complete", step_started)
                if hidden_left:
                    return "continue", None
                state.sweep_raw_drained = True
                state.sweep_stop_reason = "raw_prefix_drained"
                return "break", None
            return "continue", None

        if (not self._compress_host_rows_consumed and state.leaf_passes < _THRESHOLD_FULL_SWEEP_MAX_PASSES
                and self._store.read_metadata_json(session_route_names_key(self._session_id))):
            # #1250: a chat that moved can hold messages twice. A leaf of copies alone frees nothing in the list and holds
            # the next pass, so this pass goes on, as a full sweep does.
            state.max_leaf_passes = max(state.max_leaf_passes, state.leaf_passes + 1)
            return "continue", None

        # A typed /compress that went on behind ready leaves: something is left of what its calls would take. Never more calls
        # than those, also when the model refuses a long text and a call takes less.
        if (state.promoted_leaves and state.leaf_passes - state.promoted_leaves < len(state.typed_calls or ())
                and self._left_of_the_typed_call(state, state.working_messages)):
            return "continue", None

        if not self._config.dynamic_leaf_chunk_enabled:
            return "break", None

        if not state.force_overflow:
            if (not state.deferred_maintenance_active) and self.threshold_tokens > 0 and state.estimated_active_tokens < self.threshold_tokens:
                return "break", None
            leaf.leading_anchor_count = self._leading_anchor_count(state.working_messages)
            remaining_fresh_tail_start = (reset.fresh_tail_start(state.working_messages) if masked
                                          else self._fresh_tail_start(state.working_messages))
            remaining_raw = state.working_messages[
                leaf.leading_anchor_count:remaining_fresh_tail_start
            ]
            if not remaining_raw:
                return "break", None
            pressure_remaining_raw = state.pressure_messages[
                leaf.leading_anchor_count:remaining_fresh_tail_start
            ]
            remaining_raw_tokens = count_messages_tokens(pressure_remaining_raw)
            if self._stamp_budget_enabled():
                cost = self._stamped_selection_cost(remaining_raw)
                if cost is not None:
                    remaining_raw_tokens = sum(cost(row) for row in remaining_raw)
            remaining_threshold = self._working_leaf_chunk_tokens(remaining_raw_tokens)
            if remaining_raw_tokens < remaining_threshold:
                if not (state.deferred_maintenance_active and state.critical_budget_pressure):
                    return "break", None
        return "next", None


    def _cover_note_threshold(self, focus_topic=None):
        stamped = self._stamp_budget_enabled()
        budget = self._working_leaf_chunk_tokens(0) if stamped else max(1, int(self._config.leaf_chunk_tokens))
        ceiling = min(_HIDDEN_LEAF_MAX_TOKENS, budget * 10 // 3)
        if window := getattr(self, "context_length", 0):
            cap = int(window * 0.4)
            if stamped:
                cap = stamped_leaf_transcript_cap(self._config, cap, focus_topic=focus_topic)
            ceiling = min(ceiling, cap)
        return max(2 * budget, ceiling)

    def _probe_cover_note(self, state: _CompressionState, leaf: _LeafState) -> _CoverNote | None:
        if not getattr(self._config, "cover_notes_enabled", False):
            return None
        if (state.no_call_only or (state.window_reset is not None and state.window_reset.masked)
                or state.cover_notes_written >= _MAX_COVER_NOTES_PER_PASS or not self._summary_route_available()):
            return None
        full_map = self._compress_run.store_ids_by_message_id
        if not full_map:
            return None
        frontier = self._store_complete_frontier()
        if state.cover_note_declined_at == frontier:
            return None
        accounted = set(leaf.publication_excluded_store_ids)
        boundary = min((sid for sid in full_map.values() if sid > frontier and sid not in accounted), default=None)
        if boundary is None:
            return None

        # The selection walk must leave a declined leaf with the original caches
        # and diagnostics so the normal walk observes its own first read.
        data = vars(self)
        keys = {
            "_identity_anchor_text_memo", "_identity_anchor_chain_cache",
            "_host_rewrite_store", "_host_rewrite_watch", "_host_rewrite_overrides",
            "_generated_ignored_active_replay_placeholder_message_ids",
            "_generated_ignored_active_replay_placeholder_messages",
        } | {key for key in data if key.startswith("_store_complete_") and not callable(data[key])}
        saved = {key: data[key] for key in keys if key in data}
        for key in saved.keys() & {
            "_host_rewrite_overrides", "_host_rewrite_watch", "_generated_ignored_active_replay_placeholder_message_ids",
            "_generated_ignored_active_replay_placeholder_messages",
        }:
            data[key] = saved[key].copy()
        budget_data = vars(state.budget)
        prior_ownership = budget_data.get("hidden_count_ownership")
        uid_sources = _UID_COPY_SOURCES.get()
        uid_scope = _UID_COPY_SOURCES.set(uid_sources.copy()) if uid_sources is not None else None
        try:
            continuing = state.cover_note_boundary == boundary
            threshold = self._cover_note_threshold(state.focus_topic)
            ownership = self._load_compression_carry_ranges(), provisional_publication_owners(
                self._store.connection, self._conversation_id, self._session_id,
            )
            if not continuing and self._hidden_rows_value(frontier, boundary, ownership, tokens=True) <= threshold:
                return None
            state.cover_note_declined_at = frontier
            scan = _CoverNoteWalk()
            walk = self._identity_anchor_summary_input(
                [], full_map, state.working_messages, [], budget=10**9, accounted_ids=accounted,
                copy_lookup=leaf.copy_lookup[0] if leaf.copy_lookup else None, note_walk=scan,
            )
            if not walk or self._store_complete_escaped:
                return None
            boundary = min(boundary, self._store_complete_blocked[0]) if self._store_complete_blocked else boundary
            last_read = int(scan.rows[-1]["store_id"])
            if scan.truncated:
                # The last answer read may be followed by another result for the
                # same call. Check one owned row at the page edge, with no second walk.
                following = self._hidden_rows_value(last_read, boundary, ownership, next_row=True)
                if following and following[1] == "tool":
                    scan.rows.append(dict(zip(("store_id", "role", "tool_call_id"), following)))
            prefix = _cover_note_prefix(walk, state.working_messages, full_map, scan)
            if not prefix:
                return None
            ids = [sid for _, claims in prefix for sid in claims]
            if not ids:
                return None
            counts = self._cover_note_counts(ids)
            if not continuing and counts[1] <= threshold and len(prefix) == len(walk):
                reached = self._store_complete_blocked or (
                    not scan.stopped and (not scan.truncated
                        or not self._hidden_rows_value(last_read, boundary, ownership, tokens=True))
                )
                if reached:
                    return None
            bounds = self._store.get_time_bounds_json(ids)
            first, last = (
                datetime.fromtimestamp(stamp, timezone.utc).strftime("%Y-%m-%d %H:%M")
                for stamp in bounds
            )
            count, distinct = len(ids), counts[0]
            repeats = f" ({distinct:,} different texts; the others are stored repeats)" if distinct != count else ""
            text = (
                f"{COVER_NOTE_PREFIX} {count:,} stored messages{repeats} from {first} to {last} UTC left this chat "
                "before they could be summarised. Nothing of their content is in this note. They are stored in full: "
                "page through them with lcm_expand on this node, or search them with lcm_grep.\n"
                f"Expand for details about: {count:,} stored messages without a summary (store ids {min(ids)}..{max(ids)})"
            )
            limit = max(ids)
            return _CoverNote(
                boundary, prefix, [sid for sid in self._store_complete_excluded if sid < limit],
                {sid: twin for sid, twin in self._store_complete_copy_exclusion_proofs.items() if sid < limit},
                text, counts[1], bounds, ownership,
            )
        except (sqlite3.Error, TypeError, OverflowError, ValueError):
            return None
        finally:
            for key in tuple(data):
                if key in keys or key.startswith("_store_complete_"):
                    if key not in saved and not callable(data[key]):
                        data.pop(key)
            data.update(saved)
            budget_data.pop("hidden_count_ownership", None)
            if prior_ownership is not None:
                budget_data["hidden_count_ownership"] = prior_ownership
            if uid_scope is not None:
                _UID_COPY_SOURCES.reset(uid_scope)

    def _cover_note_counts(self, store_ids):
        return self._store.connection.execute(
            f"""WITH sources AS (
                SELECT m.* FROM messages AS m JOIN json_each(?) AS sid ON m.store_id = sid.value
            )
            SELECT (SELECT COUNT(*) FROM (
                SELECT DISTINCT role, content, tool_call_id, tool_calls, tool_name FROM sources
            )), COALESCE(SUM({_MESSAGE_WEIGHT}), 0) FROM sources AS m""",
            (json.dumps(store_ids),),
        ).fetchone()

    def _select_leaf_candidate(
        self, state: _CompressionState, leaf: _LeafState,
        dependent_reply_message_ids: set[int],
    ) -> tuple[Literal["next", "break", "continue", "return"], Optional[List[Dict[str, Any]]]]:
        """Select the next raw chunk and match an eligible prepared leaf."""
        candidate_raw = state.working_messages[leaf.leading_anchor_count:leaf.fresh_tail_start]
        # #922: when assembly can repeat the current objective verbatim, a leaf
        # containing only that prompt cannot reduce the active context.
        # Keep filtering/publication and assistant-tail bookkeeping on their existing paths.
        if (
            len(candidate_raw) == 1
            and not leaf.hidden_backlog
            and not state.dropped_replayed_scaffold_messages
            and any(msg.get("role") == "tool" for msg in state.working_messages[leaf.fresh_tail_start:])
            and candidate_raw[0].get("role") == "user"
            and self._latest_user_context_anchor(
                state.anchor_source_messages, state.working_messages[leaf.fresh_tail_start:]
            ) == (anchor := self._build_preserved_objective_summary_part(candidate_raw[0]))
            and (
                # Forced-overflow recovery assembles under the smaller recovery cap.
                (cap := state.recovery_assembly_cap if state.recovery_assembly_cap is not None
                 else self._effective_assembly_token_cap()) is None
                or (
                    count_messages_tokens(state.working_messages[:leaf.leading_anchor_count])
                    + count_message_tokens({"role": "user", "content": anchor})
                    + count_messages_tokens(state.working_messages[leaf.fresh_tail_start:])
                    <= cap
                )
            )
        ):
            self._objective_only_noop = True
            state.noop_reason = "no eligible raw backlog outside fresh tail"
            if state.threshold_full_sweep_active:
                state.sweep_raw_drained = True
                state.sweep_stop_reason = "raw_prefix_drained"
            return "break", None
        if not candidate_raw and not leaf.hidden_backlog:  # #581: owned hidden backlog is scheduled, not a no-op
            leaf.hidden_backlog = self._store_complete_backlog(state.working_messages, leaf.leading_anchor_count, leaf.copy_lookup)
        if not candidate_raw and not leaf.hidden_backlog:
            if self._maybe_engage_fresh_tail_pressure_yield(
                state.pressure_messages,
                state.observed_prompt_tokens,
                eligible_tokens=0,
            ):
                return "continue", None
            state.noop_reason = "no eligible raw backlog outside fresh tail"
            if state.threshold_full_sweep_active:
                state.sweep_raw_drained = True
                state.sweep_stop_reason = "raw_prefix_drained"
            return "break", None

        pressure_candidate_raw = state.pressure_messages[leaf.leading_anchor_count:leaf.fresh_tail_start]
        raw_tokens_outside_tail = count_messages_tokens(pressure_candidate_raw)
        stamped = self._stamp_budget_enabled()
        select = self._select_oldest_leaf_chunk
        cost = self._stamped_selection_cost(candidate_raw) if stamped and not leaf.hidden_backlog else None
        stamped = stamped and (leaf.hidden_backlog or cost is not None)

        def waiting_tokens(start):
            tokens = count_messages_tokens(pressure_candidate_raw[start:]) if start else raw_tokens_outside_tail
            if cost is not None and (
                    self._config.dynamic_leaf_chunk_enabled or tokens < self._working_leaf_chunk_tokens(tokens)):
                tokens = sum(cost(row) for row in candidate_raw[start:])
            return tokens

        leaf_tokens = waiting_tokens(0)
        if cost is not None:
            def select(rows, budget):
                leaf.stamped_budget = budget
                scope = _stamped_leaf_selection.set((self, cost))
                try:
                    selected = self._select_oldest_leaf_chunk(rows, budget)
                finally:
                    _stamped_leaf_selection.reset(scope)
                if not selected or len(selected) == len(rows):
                    return selected

                # Defer a split merge-append pair to the next leaf unless it starts this one.
                end = len(selected)
                while end and self._merged_pair_row(rows[end - 1], rows[end]):
                    end -= 1
                if end:
                    return selected[:end]
                end = len(selected) + 1
                while end < len(rows) and self._merged_pair_row(rows[end - 1], rows[end]):
                    end += 1
                leaf.stamped_budget = max(budget, sum(cost(row) for row in rows[:end]))
                return list(rows[:end])

        def enough_for_a_leaf(waiting):
            minimum = self._foreground_leaf_minimum(self._working_leaf_chunk_tokens(waiting))
            return (waiting >= minimum or self._pressure_yield_tail_token_limit > 0
                    or state.fit_would_strand or state.critical_budget_pressure and (
                        state.deferred_maintenance_active or state.typed_on_prepared and state.typed_passes > 0))

        def call_budget(waiting):
            """The size of one leaf outside a full sweep."""
            if self._config.dynamic_leaf_chunk_enabled or stamped and self._pressure_yield_tail_token_limit > 0:
                return self._working_leaf_chunk_tokens(waiting)
            if stamped:
                return leaf_prep.stamped_static_leaf_ceiling(
                    self._config, self._context_aware_leaf_cap(), focus_topic=state.focus_topic)
            if self._pressure_yield_tail_token_limit > 0:
                return max(1, int(self._config.leaf_chunk_tokens))
            # #605 D2: one leaf is bounded, so its call fits the time budget (40% of a known window at most)
            ceiling = max(int(self._config.leaf_chunk_tokens), int(self._config.dynamic_leaf_chunk_max))
            window_cap = self._context_aware_leaf_cap()
            return max(1, min(ceiling, window_cap) if window_cap else ceiling)

        if state.typed_opened_sweep and state.typed_calls is None and candidate_raw and not leaf.hidden_backlog:
            state.typed_calls, rest, waiting = [], candidate_raw, leaf_tokens
            while rest and len(state.typed_calls) < max(1, state.typed_passes) and enough_for_a_leaf(waiting):
                state.typed_calls.append(self._identity_anchor_extend_chunk(select(rest, call_budget(waiting)), rest))
                rest = rest[len(state.typed_calls[-1]):]
                waiting = waiting_tokens(len(candidate_raw) - len(rest))

        # Ready pieces keep their own boundaries. Cap the call, including stored rows and saved previews.
        # A typed /compress keeps explicit sizes, even on a full sweep.
        if state.forced and not state.force_overflow and not state.preparing_promotion:
            chunk = self._config.leaf_chunk_tokens
            if self._foreground_leaf_minimum(chunk) < chunk:
                leaf.ordinary_budget = _FREE_EXIT_CHUNK_TOKENS
        elif (not state.forced and not state.force_overflow and not state.preparing_promotion
                and self._config.background_leaf_prep_enabled and self._config.background_merge_prep_enabled
                and self._config.config_sources.get("leaf_chunk_tokens", "default") == "default"
                and self._config.leaf_chunk_tokens > _FREE_EXIT_CHUNK_TOKENS
                and (state.threshold_full_sweep_active
                     or self._foreground_leaf_minimum(self._config.leaf_chunk_tokens) == _FREE_EXIT_CHUNK_TOKENS)):
            leaf.ordinary_budget = _FREE_EXIT_CHUNK_TOKENS
        if leaf.hidden_backlog:
            leaf.to_compact = []
        elif state.threshold_full_sweep_active:
            chunk = self._working_leaf_chunk_tokens(leaf_tokens)
            leaf.to_compact = select(candidate_raw, min(chunk, leaf.ordinary_budget or chunk))
            if state.refused_piece_end is not None and not leaf.ordinary_budget:
                full_map = self._compress_run.store_ids_by_message_id or {}
                end, _ = self._prepared_leaf_prefix_bounds(
                    [full_map.get(id(message)) for message in candidate_raw], state.refused_piece_end)
                if end > len(leaf.to_compact) and tool_group_safe_end(candidate_raw, end) == end:
                    leaf.to_compact = candidate_raw[:end]
                    leaf.stamped_budget = sum(cost(row) for row in leaf.to_compact) if cost is not None else None
        else:
            rest = self._left_of_the_typed_call(state, candidate_raw) if state.promoted_leaves else 0
            # An armed pressure yield waives the leaf-chunk minimum: the whole point of the yield is progress, and the
            # freed backlog can legitimately be smaller than one configured chunk.
            if not enough_for_a_leaf(leaf_tokens) and not state.force_overflow and not rest:
                if self._maybe_engage_fresh_tail_pressure_yield(
                    state.pressure_messages,
                    state.observed_prompt_tokens,
                    eligible_tokens=raw_tokens_outside_tail,
                ):
                    return "continue", None
                state.noop_reason = (
                    "raw backlog outside fresh tail is below leaf chunk threshold"
                )
                return "break", None
            leaf.to_compact = candidate_raw if state.force_overflow else select(candidate_raw, call_budget(leaf_tokens))
            if rest > len(leaf.to_compact):  # with the ready leaves it covers what the call would have covered alone
                leaf.to_compact = candidate_raw[:rest]
                leaf.stamped_budget = sum(cost(row) for row in leaf.to_compact) if cost is not None else None

        if state.force_overflow and leaf.to_compact is candidate_raw and cost is not None:
            leaf.stamped_budget = sum(cost(row) for row in candidate_raw)
        if not leaf.to_compact and not leaf.hidden_backlog:
            state.noop_reason = "no eligible leaf chunk selected"
            return "break", None
        state.budget.selected = True  # #1162: a chunk is selected; a pass that then stores no leaf counts
        leaf.to_compact = self._identity_anchor_extend_chunk(leaf.to_compact, candidate_raw)  # #563
        leaf.prepared = None
        if (note := self._probe_cover_note(state, leaf)) is not None:
            leaf.cover_note, leaf.to_compact = note, []
            return "next", None
        if state.refused_piece_end is not None and leaf.ordinary_budget:
            return "next", None  # Looking up the refused piece again would prune the ones behind it.
        if state.prep_enabled and leaf.to_compact and not (leaf.hidden_backlog or state.force_overflow or state.no_call_only):
            keep_suffix = state.prepared_depth_only and state.promoted_leaves and (
                self._config.leaf_chunk_tokens > _FREE_EXIT_CHUNK_TOKENS)
            match = self._match_prepared_leaf(candidate_raw, state.working_messages, leaf.publication_excluded_store_ids,
                                              dependent_reply_message_ids, state.estimated_active_tokens,
                                              leaf_tokens, depth_target_tokens=(
                                                  1 if self._covers_less_than_its_calls(state) else state.depth_target_tokens),
                                              depth_load_addend=state.depth_load_addend,
                                              fresh_tail_start=leaf.fresh_tail_start, keep_suffix=bool(keep_suffix))
            if match is not None:
                leaf.prepared, leaf.to_compact, state.prep_low_water = match
                if state.typed_low_water:
                    state.typed_low_water = self._ordinary_low_water(leaf_tokens)  # it follows the chunk size
        return "next", None


    def _takes_out_a_covered_reply(self, state: _CompressionState, leaf: _LeafState) -> bool:
        """After a compaction Hermes puts the reply it has just delivered back, behind our block, though a summary in the block
        covers it. Alone in a leaf (a large picture stands behind it) it has no row left to take, and the pass would stop.
        It leaves the list, if the block covers all rows up to the frontier and each of its messages is one of them."""
        chunk, frontier = leaf.selected_raw_chunk, self._store_complete_frontier()
        if leaf.prepared is not None or not chunk or any(
                row.get("role") not in {"assistant", "tool"} or _has_embedded_payload_marker(row.get("content")) for row in chunk):
            return False
        at = next((i for i, row in enumerate(state.anchor_source_messages) if row is chunk[0]), 0)
        if self._shown_coverage_end(state.anchor_source_messages[:at]) != frontier:
            return False
        lineage = {store_id for _node, _tokens, store_id in self._dag.get_leaf_sources_through(self._session_id, frontier)}
        stored = self._store.get_session_rows_through(self._session_id, frontier, len(chunk) + _MAX_TAKEN_BACK_ROWS)
        rows, passed = self._match_replay_with_gaps(chunk, stored, lineage, self._host_uid_joined_parts(chunk), carrier=False)
        if not rows or not {int(row["store_id"]) for row in rows} | passed <= lineage:
            return False
        placed = set((self._compress_run.store_ids_by_message_id or {}).values())
        later = [row for row in self._store.get_session_messages_after(
            self._session_id, frontier, limit=len(state.working_messages) + _MAX_TAKEN_BACK_ROWS) if int(row["store_id"]) not in placed]
        if any(self._replay_row_admits(message, row) for message in chunk for row in later):
            return False  # the same words again, in a row that no summary covers and no other message of the list has
        state.covered_replies |= {id(row) for row in chunk}
        logger.info("LCM took %d messages of a reply out of the list that the summaries in front of it cover", len(chunk))
        return True

    def _skip_unprojected_summary_head(self, head: dict) -> bool:
        """Recognize a durable engine summary for this pass's candidate selection. The emission mark may be missing or older
        than the block (a later pass added a summary): the checks below read the whole block."""
        registry = self._compress_occurrences
        entry, identity = (registry or {}).get(id(head), (None, None))
        uid, content = head.get("message_uid"), head.get("content")
        if (entry is None or identity is None
                or not isinstance(uid, str) or not uid
                or head.get("role") != "user"
                or any(head.get(key) for key in (
                    "api_content", "name", "tool_calls", "tool_call_id", "store_id", "_absorbed_message_uids",
                ))):
            return False
        if isinstance(content, list) and all(_part_type(part) in _TEXT_PART_TYPES for part in content):
            content = text_content_for_pattern_matching(content)
        if not isinstance(content, str) or not self._conversation_id or self._is_registered_folded_tail_message(head):
            return False
        frontier = self._store_complete_frontier()
        objective_prefix = _PRESERVED_OBJECTIVE_CONTEXT_PREFIX + "\n"
        if content.startswith(objective_prefix):
            separator = "\n\n---\n\n"
            for header in _LCM_SUMMARY_PART_HEADER_RE.finditer(content, len(objective_prefix) + len(separator)):
                cut = header.start() - len(separator)
                if not content.startswith(separator, cut):
                    continue
                objective = {"role": "user", "content": content[len(objective_prefix):cut]}
                suffix = content[header.start():]
                end, nodes = self._verified_lcm_summary_prefix(suffix)
                if end == len(suffix) and self._matches_stored_objective_source(objective, frontier):
                    break
            else:
                return False
        else:
            end, nodes = self._verified_lcm_summary_prefix(content)
            if end != len(content):
                return False
        if entry.generated_span is not None and len(set(nodes)) != len(nodes):
            return False  # behind the marked part a summary stands a second time: somebody quotes it
        covered = self._dag.coverage_end(
            nodes, conversation_id=self._conversation_id, session_id=self._session_id,
        )
        if not covered or covered > frontier:
            return False
        bindings = {}
        self._host_uid_engine_uids({uid}, bound_uids=bindings)
        if bindings.get(uid) != [(0, "engine")]:
            return False
        registry[id(head)] = (entry, None)
        logger.info("LCM skipped a DAG-verified summary head without an emission descriptor")
        return True

    def _larger_hidden_leaf_tokens(self, budget: int) -> int:
        """#3081: four fifths of the remaining time at the slowest recent leaf pace of the route that is asked next. 0: no
        larger leaf, because the pace is not known or a larger one brought no summary on this route lately."""
        run = self._foreground_call_budget()
        if run is None or not run.estimates.leaf_seconds_per_token:
            return 0
        route = self._primary_summary_route()
        if (not (samples := run.estimates.leaf_seconds_per_token.get(route))
                or larger_input_paused_until.get(route, 0.0) > time.monotonic()):
            return 0
        # Size the hidden-only try against the same extended clock that admitted it. The ordinary
        # leaf and the retry after a refusal still have their original cap.
        leaf = _hidden_leaf_sizing.get()
        deadline = run.step_deadline if run.catchup_open and leaf and leaf.ordinary_budget else run.usable_deadline
        left = min(run.configured_timeout, deadline - time.monotonic())
        if left <= 0:
            return 0
        cap = min(_HIDDEN_LEAF_MAX_TOKENS, budget * 10 // 3)
        pace = max(samples)
        if leaf is not None:
            leaf.hidden_summary_route = route
        return int(min(cap, 0.8 * left / pace)) if pace else cap

    def _head_waits_for_a_late_row(self, state: _CompressionState, leaf: _LeafState) -> bool:
        """#3548: the text behind our own summary is tied to a stored row behind the rows of later messages, and the
        whole list waits for that row."""
        working = state.working_messages[leaf.leading_anchor_count:]
        late = (self._compress_run.store_ids_by_message_id or {}).get(id(working[0])) if working else None
        return (late is not None and self._generated_context_carrier_remainder(working[0]) is not None
                and self._get_store_id_map_for_messages(working, head_in_order=True).get(id(working[0])) != late)

    def _chooses_again(self, state: _CompressionState, leaf: _LeafState) -> bool:
        """Nothing here can be stored. Choose again without a late row for that text (#3548); when that does not apply or
        does not help, without a row for any late message (#1162). Not with host ids "on": there more tool results would
        leave the chat without a summary (#2934)."""
        if leaf.prepared is not None or state.late_messages:
            return False
        if not state.head_in_order and self._head_waits_for_a_late_row(state, leaf):
            state.head_in_order = True
            return True
        if host_message_uid_mode() != "on":
            state.late_messages = self._late_messages(state, leaf)
            state.head_in_order = state.head_in_order or bool(state.late_messages)
        return bool(state.late_messages)

    def _late_messages(self, state: _CompressionState, leaf: _LeafState) -> frozenset:
        """The messages, by id(), that are tied to a stored row behind the rows of later messages (a copy, or a message
        that was stored late). The whole list waits for such a row. When these messages take none, the later ones find
        theirs, and a later summary covers the row. A message takes its first equal row, so its other copies are late too.

        A row is late when it stands outside the longest rising run of rows and before a smaller row of that run."""
        working = state.working_messages[leaf.leading_anchor_count:]
        row_of, rest = {}, working
        for _ in range(4):  # a late row hides the rows of the messages behind it: match those again on their own
            found = self._get_store_id_map_for_messages(rest, exclude_store_ids=frozenset(row_of.values())) if rest else {}
            if not found:
                break
            row_of.update(found)
            rest = [m for m in rest if id(m) not in found]
        placed = [id(m) for m in working if id(m) in row_of]
        rows = [row_of[message] for message in placed]
        ends, places, before = [], [], []  # the smallest end of a rising run of each length, and where it stands
        for at, row in enumerate(rows):
            length = bisect.bisect_left(ends, row)
            ends[length:length + 1], places[length:length + 1] = [row], [at]
            before.append(places[length - 1] if length else None)
        run, at = set(), places[-1] if places else None
        while at is not None:
            run.add(at)
            at = before[at]
        smallest, late = None, set()
        for at in reversed(range(len(rows))):
            if at in run:
                smallest = rows[at]
            elif smallest is not None and rows[at] > smallest:
                late.add(placed[at])
        return frozenset(late)

    def _prepare_leaf_input(
        self, state: _CompressionState, leaf: _LeafState,
        dependent_reply_message_ids: set[int], sweep_step_done: Callable[[str, float], float],
    ) -> tuple[Literal["next", "break", "continue", "return"], Optional[List[Dict[str, Any]]]]:
        """Build attributed summary input and reject a changed prepared chunk."""
        leaf.selected_raw_chunk = leaf.to_compact
        if (note := leaf.cover_note) is not None:
            leaf.anchored_input = note.anchored_input
            leaf.publication_excluded_store_ids.extend(note.excluded)
            self._store_complete_cut = False
            self._store_complete_copy_exclusion_proofs = note.copy_proofs
            self._store_complete_substitutes = {}
            state.budget.hidden_count_ownership = note.ownership
            leaf.summary_input_chunk, leaf.sources, leaf.anchor_claims = self._leaf_summary_input(note.anchored_input, [])
            return "next", None
        selected_input = [message for message in leaf.selected_raw_chunk if id(message) not in dependent_reply_message_ids]
        step_started = time.monotonic() if state.threshold_full_sweep_active else 0.0
        witnesses = {} if leaf.prepared is not None else None
        budget = leaf.stamped_budget
        if budget is None:
            budget = (self._working_leaf_chunk_tokens(0) if self._stamp_budget_enabled()
                      else max(1, int(self._config.leaf_chunk_tokens)))
        hidden_budget = None
        if (leaf.prepared is None and not (state.window_reset is not None and state.window_reset.masked)):
            sizing = _hidden_leaf_sizing.set(leaf)
            try:
                target = self._larger_hidden_leaf_tokens(budget)
            finally:
                _hidden_leaf_sizing.reset(sizing)
            if window := getattr(self, "context_length", 0):
                cap = int(window * 0.4)
                if self._stamp_budget_enabled():
                    cap = stamped_leaf_transcript_cap(self._config, cap, focus_topic=state.focus_topic)
                target = min(target, cap)
            if target > budget and leaf.hidden_summary_route is not None and self._summary_route_available():
                hidden_budget = target

        # A stamped typed call already selected whole rows with label charges. Clip only their bodies.
        if leaf.ordinary_budget and leaf.prepared is None and not (state.forced and leaf.stamped_budget is not None):
            budget = min(budget, leaf.ordinary_budget)
        larger = False
        for limit in (hidden_budget, None):
            self._store_complete_excluded, self._store_complete_cut, self._store_complete_blocked = [], False, None
            self._store_complete_copy_exclusion_proofs = {}
            self._store_complete_empty_reason = ""
            self._store_complete_hole = None  # Refs #2815: this leaf's diagnostic, including nested escape walks.
            self._store_complete_escaped = []
            self._store_complete_order = {}  # #2007: also when identity anchoring is off (a stale id() could recur)
            self._store_complete_larger = False  # #3081: a row went in that only the larger limit allows
            self._store_complete_larger_stamp_charge = None
            if uid_recognition_enabled(self):
                self._store_complete_substitutes = {}
            leaf.anchored_input = self._identity_anchor_summary_input(
                selected_input, self._compress_run.store_ids_by_message_id, state.working_messages, leaf.selected_raw_chunk,
                budget=budget, accounted_ids=leaf.publication_excluded_store_ids, hidden_budget=limit,
                copy_lookup=leaf.copy_lookup[0] if leaf.copy_lookup else None,
                **({"prepared_witnesses": witnesses, "prepared_end": leaf.prepared.covered_store_ids[-1],
                    "fresh_tail_start": leaf.fresh_tail_start or None} if leaf.prepared is not None else {}),
            )
            tokens = 0
            if self._store_complete_larger and leaf.anchored_input:
                tokens = self._store_complete_larger_stamp_charge
                if tokens is None:
                    tokens = count_messages_tokens([row for row, _ in leaf.anchored_input])
            larger = tokens > budget
            if not larger or tokens <= limit:
                break  # #3081: no limit stops an unanswered tool result. What cannot be sent whole is chosen again as usual.
            with _LARGER_INPUT_PAUSE_LOCK:  # #3081: an overshoot is this model's larger try for the day
                pause_larger_input(leaf.hidden_summary_route)
        if larger:
            leaf.hidden_summary_budget, state.larger_leaf_tried = hidden_budget, True
        # Charge the entire selection, including both walks if the first overshot.
        if state.threshold_full_sweep_active and sweep_step_done("identity_anchor", step_started) >= state.budget.step_deadline:
            if larger:
                with _LARGER_INPUT_PAUSE_LOCK:
                    pause_larger_input(leaf.hidden_summary_route)
            state.sweep_stop_reason = "time_budget_exhausted"
            return "break", None
        if leaf.anchored_input == []:
            if self._chooses_again(state, leaf):
                return "continue", None
            blocked = self._store_complete_blocked
            state.noop_reason = (_RETAINED_NOOP_REASON + " (store_id=%d role=%s kind=%s)" % blocked[:3]
                                 if blocked else self._store_complete_empty_reason or "leaf input is empty")
            return "break", None
        leaf.pending_escapes = list(self._store_complete_escaped)
        leaf.publication_excluded_store_ids.extend(self._store_complete_excluded)
        leaf_map = self._compress_run.store_ids_by_message_id or {}
        if not any(claims for _message, claims in leaf.anchored_input or ()) and not any(
            id(message) in leaf_map for message in leaf.selected_raw_chunk
        ) and not self._get_store_ids_for_messages(leaf.selected_raw_chunk, leaf_map):
            # #3248: retry selection only when the old head fills a leaf by itself.
            if (len(leaf.selected_raw_chunk) == 1
                    and leaf.leading_anchor_count + 1 < leaf.fresh_tail_start
                    and (head := leaf.selected_raw_chunk[0]) is state.working_messages[leaf.leading_anchor_count]
                    and self._skip_unprojected_summary_head(head)):
                state.skipped_unprojected_summary_head = True
                return "continue", None
            if self._takes_out_a_covered_reply(state, leaf):
                return "continue", None
            self._warn_unattributed_leaf(leaf.selected_raw_chunk)  # #1147 r1: refuse before the first call.
            state.noop_reason, state.unattributed_leaf_refused = "selected leaf chunk lacks raw store lineage", True
            self._remember_stuck_window_refusal(state)
            return "break", None
        leaf.summary_input_chunk, leaf.sources, leaf.anchor_claims = self._leaf_summary_input(leaf.anchored_input, selected_input)
        rank = self._store_complete_order  # #2007: carrier rows are new dicts; rank their source rows
        order = {id(m): rank.get(id(leaf.sources.get(id(m), m))) for m in leaf.summary_input_chunk}
        leaf.summary_order = order if rank and None not in order.values() else None
        if leaf.prepared is not None:
            consumption = None
            reason = "empty_summary_input"
            if leaf.summary_input_chunk:
                _, _, removed, lineage, consumed = self._leaf_consumption(
                    leaf.selected_raw_chunk, leaf.summary_input_chunk, leaf.sources, leaf.anchored_input,
                    leaf.anchor_claims, dependent_reply_message_ids,
                )
                covered = list(leaf.prepared.covered_store_ids)
                consumption = lineage, consumed
                reason = ""
                if lineage == consumed == covered:
                    if not self._prepared_host_group_intact(removed, state.working_messages, leaf.anchored_input):
                        reason = "removed_tool_group"
                    elif self._prepared_rows_represented(
                        removed, leaf.anchored_input, dependent_reply_message_ids, covered, witnesses,
                    ):
                        return "next", None
            self._reject_prepared_chain(leaf.prepared, "host_unit_split")  # the pass reruns on its own chunk
            detail = _PreparedLeafRefusal()
            with detail.guard(report_failure=True) as emit:
                if emit and logger.isEnabledFor(logging.INFO):
                    probe = _PreparedLeafProbe(consumption, reason)
                    self._capture_prepared_leaf_walk(probe)
                    detail.probe = probe
                    candidate = state.working_messages[leaf.leading_anchor_count:leaf.fresh_tail_start]
                    mapped = [leaf_map.get(id(message)) for message in candidate]
                    bounds = self._prepared_leaf_prefix_bounds(mapped, leaf.prepared.covered_store_ids[-1])
                    self._log_prepared_leaf_refusal(
                        "input", leaf.prepared, state.working_messages, candidate, mapped, leaf.fresh_tail_start, bounds,
                        detail,
                    )
            return "continue", None
        if (leaf.prepared is None and not any(id(message) in leaf_map for message in leaf.selected_raw_chunk)
                and not self._leaf_can_be_stored(leaf, leaf.summary_input_chunk, dependent_reply_message_ids)
                and self._takes_out_a_covered_reply(state, leaf)):
            return "continue", None  # its text comes again later in the chat, so the chunk alone found that row
        if state.head_in_order:
            # #3548: the second choice never pays for a summary that the publication would refuse, in no try.
            leaf.can_be_stored = lambda chunk: self._leaf_can_be_stored(leaf, chunk, dependent_reply_message_ids)
            if not leaf.can_be_stored(leaf.summary_input_chunk):
                if self._chooses_again(state, leaf):
                    return "continue", None
                state.noop_reason, state.unattributed_leaf_refused = "selected leaf chunk lacks raw store lineage", True
                self._remember_stuck_window_refusal(state)
                return "break", None
        return "next", None


    def _remember_stuck_window_refusal(self, state):
        if not state.window_reset_input:
            return
        if state.window_reset is None:
            state.window_reset = ResetPass.for_view(self, *state.window_reset_input)
        if state.window_reset is not None:
            try:
                backlog_tokens = self._raw_backlog_tokens(state.working_messages)
            except Exception:
                logger.debug("LCM stuck-window backlog size unavailable", exc_info=True)
                backlog_tokens = None
            state.window_reset.remember_refusal(backlog_tokens=backlog_tokens)

    def _compress_impl(self, messages: List[Dict[str, Any]],
                       current_tokens: int = None,
                       focus_topic: Optional[str] = None,
                       force: bool = False,
                       recovery_attempt: bool = False, *, host_pairs=()) -> List[Dict[str, Any]]:
        """Main compaction entry point.

        1. Ingest any new messages into the store
        2. Identify messages outside the fresh tail
        3. Summarize them into DAG leaf nodes
        4. Check if condensation is needed
        5. Assemble new active context: summaries + fresh tail
        """
        state = _CompressionState()
        action, result = self._begin_compression(state, messages, current_tokens, focus_topic, force)
        if action == "return":
            return result
        _compress_started = state._compress_started
        observed_prompt_tokens = state.observed_prompt_tokens
        force_overflow = state.force_overflow
        recovery_assembly_cap = state.recovery_assembly_cap

        action, result = self._ingest_compression_view(state, messages, current_tokens, force, recovery_attempt, host_pairs=host_pairs)
        reset = state.window_reset
        if action == "return":
            if reset is not None:
                reset.validate(select=False)
            return result
        working_messages = state.working_messages
        ingest_cleanup_changed_active_context = state.ingest_cleanup_changed_active_context
        # Recheck on the ingested view even if the stub-first exit takes the pass.
        other_window_conflict = (
            self._other_window_publication_backoff(working_messages)
            if recovery_assembly_cap is None else None
        )
        action, result = self._prepare_compression_sweep(state, messages, force, recovery_attempt)
        if reset is not None:
            reset.validate(select=action != "return" and other_window_conflict is None)
            if reset.masked:
                state.working_messages = working_messages = working_messages[:reset.start] + working_messages[reset.boundary:]
                state.pressure_messages = state.pressure_messages[:reset.start] + state.pressure_messages[reset.boundary:]
                if reset.retry:
                    # The verified carrier stays before the replayed run at B.
                    replay, _, _, _ = self._committed_replay_drops(working_messages, reset.start)
                    tail = reset.fresh_tail_start(working_messages)
                    drops = {index for index in replay if index < tail}
                    working_messages = [row for index, row in enumerate(working_messages) if index not in drops]
                    result = self._assemble_committed_compaction_context(
                        working_messages, state.anchor_source_messages, recovery_assembly_cap,
                    )
                    self._ingest_cursor = len(result)
                    self._last_compression_status = "sanitized"
                    if recovery_assembly_cap is not None:
                        self._last_overflow_recovery_failed = (
                            self._recovery_floor_shortfall
                            or count_messages_tokens(result) > recovery_assembly_cap + self._kept_reply_tokens(result)
                        )
                    return result
                _strict_reset_attribution.set(self)
                self._compress_run.store_ids_by_message_id = reset.full_map
        if action == "return":
            return result
        anchor_source_messages = state.anchor_source_messages
        pressure_messages = state.pressure_messages
        estimated_active_tokens = state.estimated_active_tokens
        threshold_full_sweep_active = state.threshold_full_sweep_active
        budget = state.budget
        sweep_deadline = state.sweep_deadline
        sweep_summary_prefix_before = state.sweep_summary_prefix_before
        critical_budget_pressure = state.critical_budget_pressure
        deferred_maintenance_active = state.deferred_maintenance_active
        max_leaf_passes = state.max_leaf_passes
        leaf_compacted_this_turn = False
        dropped_replayed_scaffold_messages = False
        resumed_prefix, resumed_ahead = False, 0
        leaf_passes = 0

        noop_reason = "no eligible raw backlog outside fresh tail"
        sweep_stop_reason = ""
        sweep_raw_drained = False
        level3_leaves = 0
        dependent_reply_message_ids: set[int] = set()
        preexisting_dependent_reply_records = self._load_generated_ignored_dependent_reply_records()
        sweep_step_seconds: Dict[str, float] = {}

        def sweep_step_done(step: str, started: float) -> float:
            """#608: add the step's seconds to its total; return the clock after it."""
            now = time.monotonic()
            sweep_step_seconds[step] = sweep_step_seconds.get(step, 0.0) + now - started
            return now

        rejection_warned = False

        def warn_rejected() -> None:
            """#652: the stop line, once per compaction, whichever step got the level 3 result."""
            nonlocal rejection_warned
            if not rejection_warned:
                rejection_warned = True
                if budget.summary_failure:
                    logger.warning("LCM compaction stopped: %s; %d leaves written, backlog kept",
                                   budget.summary_rejection_reason(), leaf_passes)
                else:
                    logger.warning(
                        "LCM compaction stopped: summary result rejected at level 3; %d leaves written, backlog kept",
                        leaf_passes,
                    )

        # #3240: with both switches on, finish the prepared leaf chain before trying prepared merges.
        leaf_prep_enabled = state.focus_topic is None and self._config.background_leaf_prep_enabled
        state.prep_enabled = leaf_prep_enabled and not (
            reset is not None and reset.masked
        )
        prepared_first = leaf_prep_enabled and self._config.background_merge_prep_enabled
        promotion_frontier = None
        prepared_key = None
        if (state.prep_enabled
                and threshold_full_sweep_active and other_window_conflict is None
                and self._session_id and self._conversation_id):
            prepared_key = (self._store.db_path, self._conversation_id)
            if leaf_prep.has_cached_leaf(*prepared_key):
                try:
                    binding = self._lifecycle.get_by_conversation(self._conversation_id)
                except sqlite3.Error as exc:
                    if not _is_sqlite_locked_error(exc):
                        raise
                    # Keep the ordinary schedule if the probe cannot establish readiness.
                else:
                    frontier = int(getattr(binding, "current_frontier_store_id", 0) or 0)
                    if leaf_prep.has_cached_leaf(*prepared_key, frontier):
                        promotion_frontier = frontier
        condensation_pending = promotion_frontier is not None and (prepared_first or state.started_oversized)
        if promotion_frontier is None and state.typed_on_prepared:
            self._typed_compress_goes_on(state)
            threshold_full_sweep_active, deferred_maintenance_active, sweep_summary_prefix_before = (
                state.threshold_full_sweep_active, state.deferred_maintenance_active, state.sweep_summary_prefix_before)
        if not condensation_pending:
            action, result = self._condense_before_leaves(state, focus_topic)
            if action == "return":
                return result
        # Back off the conflicting leaf after the independent stub and condensation work.
        if other_window_conflict is not None:
            # A depth target staged the validated free cuts instead of exiting; apply them before backing off.
            if state.stub_first_fallback:
                try:
                    exited = self._use_stub_first_fallback(state)
                except Exception as fallback_exc:
                    logger.warning("LCM stub-first fallback failed before the other-window back-off (%s)",
                                   type(fallback_exc).__name__)
                    self._store.rollback_pending_write()
                else:
                    if exited is not None:
                        return exited
            return self._fail_open_after_publication_failure(
                working_messages,
                other_window_conflict,
                compress_started=_compress_started,
                threshold_full_sweep_active=threshold_full_sweep_active,
                recovery_assembly_cap=recovery_assembly_cap,
                leaf_passes=0,
                condensation_passes=state.pre_leaf_condensation_passes,
            )
        estimated_active_tokens = state.estimated_active_tokens
        pre_leaf_condensation_passes = state.pre_leaf_condensation_passes
        pre_leaf_condensation_reason = state.pre_leaf_condensation_reason
        pre_promotion_messages = working_messages

        def condense_before_foreground():
            nonlocal condensation_pending, estimated_active_tokens, max_leaf_passes
            nonlocal pre_leaf_condensation_passes, pre_leaf_condensation_reason
            condensation_pending = False
            if self._compress_binding_changed():
                return "return", state.host_messages
            started = time.monotonic()
            action, result = self._condense_before_leaves(
                state, focus_topic, pre_promotion_messages=pre_promotion_messages,
            )
            self._pre_leaf_span("pre_loop", started)
            estimated_active_tokens = state.estimated_active_tokens
            max_leaf_passes = state.max_leaf_passes
            pre_leaf_condensation_passes = state.pre_leaf_condensation_passes
            pre_leaf_condensation_reason = state.pre_leaf_condensation_reason
            return action, result

        if ((scope := _UID_DROP_INPUT.get()) is not None and scope.owner is self and scope.matches_binding()
                and not self._compress_binding_changed() and uid_recognition_enabled(self)
                and not (reset is not None and reset.masked)):
            scope.before = working_messages
            trimmed = self._drop_uid_covered_live_rows(working_messages)
            if trimmed is not working_messages:
                scope.uid_trimmed = True
                working_messages = pressure_messages = trimmed
                dropped_replayed_scaffold_messages = True
        max_leaf_passes = state.max_leaf_passes

        if condensation_pending:
            # A refused first promotion has no publication to carry into the foreground pass.
            promotion_view = working_messages, pressure_messages, dropped_replayed_scaffold_messages
            promotion_estimate, selected_before_promotion = estimated_active_tokens, budget.selected
            ignored_before_promotion = self._compress_dropped_ignored_rows
            promotion_scope = copy.copy(scope) if scope is not None and scope.owner is self else None
            if promotion_scope is not None:
                promotion_scope.removed = promotion_scope.removed.copy()
                promotion_scope.scaffold_ids = promotion_scope.scaffold_ids.copy()

        def restore_first_promotion():
            nonlocal working_messages, pressure_messages, dropped_replayed_scaffold_messages
            nonlocal resumed_prefix, resumed_ahead, noop_reason, sweep_stop_reason
            nonlocal no_call_only, refused_input, sweep_raw_drained
            working_messages, pressure_messages, dropped_replayed_scaffold_messages = promotion_view
            budget.selected = selected_before_promotion
            self._compress_dropped_ignored_rows = ignored_before_promotion
            dependent_reply_message_ids.clear()
            _UID_DROP_INPUT.set(promotion_scope)
            resumed_prefix, resumed_ahead = False, 0
            noop_reason, sweep_stop_reason = "no eligible raw backlog outside fresh tail", ""
            no_call_only, refused_input, sweep_raw_drained = False, None, False

        # #787 (amendment M-1): a leaf pass whose chunk matches a prepared leaf publishes it without the call
        promoted_leaves = prep_freed = prep_low_water = 0
        no_call_only, refused_input, unattributed_leaf_refused = False, None, False
        self._pre_leaf_span("pre_loop", budget.t0)
        if budget.pre_leaf is not None:
            budget.pre_leaf.steps = sweep_step_seconds
        while leaf_passes < max_leaf_passes:
            if promotion_frontier is not None and not leaf_prep.has_cached_leaf(*prepared_key, promotion_frontier):
                promotion_frontier = None
            if promotion_frontier is None and state.typed_on_prepared and not self._prepared_work_is_enough(state):
                self._typed_compress_goes_on(state)
                threshold_full_sweep_active, max_leaf_passes = state.threshold_full_sweep_active, state.max_leaf_passes
                deferred_maintenance_active = state.deferred_maintenance_active
                sweep_summary_prefix_before = state.sweep_summary_prefix_before
            if promotion_frontier is None and condensation_pending:
                if not leaf_passes:
                    state.estimated_active_tokens = promotion_estimate
                    if prepared_first:
                        restore_first_promotion()
                action, result = condense_before_foreground()
                if action == "return":
                    return result
                if not leaf_passes and not prepared_first:
                    restore_first_promotion()
                if leaf_passes >= max_leaf_passes:
                    break
            if promotion_frontier is None:
                enough = self._prepared_work_is_enough(state)
                # Above low water the retry must also skip the gap, or matching prunes the kept suffix.
                if enough or (state.prepared_depth_only and state.promoted_leaves
                              and self._config.leaf_chunk_tokens > _FREE_EXIT_CHUNK_TOKENS):
                    state.refused_piece_end = self._refused_piece_ahead(state)
                if enough and state.refused_piece_end is None:
                    sweep_stop_reason = "prepared_leaves_promoted"
                    break
            try:
                leaf = _LeafState()
                state.working_messages = working_messages
                state.pressure_messages = pressure_messages
                state.estimated_active_tokens = estimated_active_tokens
                state.dropped_replayed_scaffold_messages = dropped_replayed_scaffold_messages
                state.resumed_prefix = resumed_prefix
                state.resumed_ahead = resumed_ahead
                state.noop_reason = noop_reason
                state.sweep_stop_reason = sweep_stop_reason
                state.sweep_raw_drained = sweep_raw_drained
                state.no_call_only = no_call_only
                state.refused_input = refused_input
                state.preparing_promotion = promotion_frontier is not None
                if state.preparing_promotion:
                    prior_no_call_only = no_call_only
                action, result = self._admit_leaf_and_adopt_replay(
                    state, leaf, leaf_passes, sweep_step_done,
                )
                working_messages = state.working_messages
                pressure_messages = state.pressure_messages
                estimated_active_tokens = state.estimated_active_tokens
                dropped_replayed_scaffold_messages = state.dropped_replayed_scaffold_messages
                resumed_prefix = state.resumed_prefix
                resumed_ahead = state.resumed_ahead
                noop_reason = state.noop_reason
                sweep_stop_reason = state.sweep_stop_reason
                sweep_raw_drained = state.sweep_raw_drained
                no_call_only = state.no_call_only
                refused_input = state.refused_input
                if action == "break":
                    break
                if action == "continue":
                    continue
                if action == "return":
                    return result
                leading_anchor_count = leaf.leading_anchor_count

                action, result = self._filter_leaf_backlog(
                    state, leaf, dependent_reply_message_ids, sweep_step_done,
                )
                working_messages = state.working_messages
                pressure_messages = state.pressure_messages
                dropped_replayed_scaffold_messages = state.dropped_replayed_scaffold_messages
                noop_reason = state.noop_reason
                sweep_stop_reason = state.sweep_stop_reason
                if action == "break":
                    break
                if action == "continue":
                    continue
                if action == "return":
                    return result

                state.prep_low_water = prep_low_water
                state.sweep_raw_drained = sweep_raw_drained
                action, result = self._select_leaf_candidate(state, leaf, dependent_reply_message_ids)
                noop_reason = state.noop_reason
                sweep_stop_reason = state.sweep_stop_reason
                sweep_raw_drained = state.sweep_raw_drained
                prep_low_water = state.prep_low_water
                if action == "break":
                    break
                if action == "continue":
                    continue
                if action == "return":
                    return result
                prepared = leaf.prepared
                if state.preparing_promotion and prepared is None:
                    promotion_frontier = None
                    if condensation_pending:
                        continue  # Condense first, then resume through the standard leaf admission.
                    if time.monotonic() >= state.budget.step_deadline:
                        sweep_stop_reason = "time_budget_exhausted"
                        no_call_only = prior_no_call_only
                        break
                    if not self._admit_foreground_leaf_call(state, leaf_passes):
                        sweep_stop_reason, noop_reason = state.sweep_stop_reason, state.noop_reason
                        no_call_only = prior_no_call_only
                        break

                state.unattributed_leaf_refused = unattributed_leaf_refused
                action, result = self._prepare_leaf_input(state, leaf, dependent_reply_message_ids, sweep_step_done)
                sweep_stop_reason = state.sweep_stop_reason
                noop_reason = state.noop_reason
                unattributed_leaf_refused = state.unattributed_leaf_refused
                if action == "break":
                    break
                if action == "continue":
                    continue
                if action == "return":
                    return result
                selected_raw_chunk = leaf.selected_raw_chunk
                anchored_input = leaf.anchored_input
                summary_input_chunk = leaf.summary_input_chunk
                sources = leaf.sources
                anchor_claims = leaf.anchor_claims
                state.leaf_compacted_this_turn = leaf_compacted_this_turn
                state.leaf_passes = leaf_passes
                state.noop_reason = noop_reason
                state.sweep_stop_reason = sweep_stop_reason
                state.unattributed_leaf_refused = unattributed_leaf_refused
                leaf.summary_input_chunk = summary_input_chunk
                leaf.selected_raw_chunk = selected_raw_chunk
                leaf.prepared = prepared
                leaf.sources = sources
                leaf.anchor_claims = anchor_claims
                action, result = self._summarize_selected_leaf(state, leaf, sweep_step_done)
                sweep_stop_reason = state.sweep_stop_reason
                noop_reason = state.noop_reason
                unattributed_leaf_refused = state.unattributed_leaf_refused
                if action == "break":
                    break
                if action == "continue":
                    continue
                if action == "return":
                    return result
                _level = leaf.level
                _rescue_attempts = leaf.rescue_attempts
                leaf.anchored_input = anchored_input
                action, result = self._build_leaf_publication(state, leaf, dependent_reply_message_ids)
                noop_reason = state.noop_reason
                unattributed_leaf_refused = state.unattributed_leaf_refused
                if action == "break":
                    break
                if action == "continue":
                    continue
                if action == "return":
                    return result
                # The frontier consumes every durable row removed from the active
                # prefix, including trailing dependent replies. Summary lineage
                # excludes those replies; their durable ledger drives replay cleanup.
                if prepared is not None and state.preparing_promotion and time.monotonic() >= budget.step_deadline:
                    sweep_stop_reason = "time_budget_exhausted"
                    break
                state._compress_started = _compress_started
                state.anchor_source_messages = anchor_source_messages
                state.dropped_replayed_scaffold_messages = dropped_replayed_scaffold_messages
                state.leaf_passes = leaf_passes
                state.pre_leaf_condensation_passes = pre_leaf_condensation_passes
                state.recovery_assembly_cap = recovery_assembly_cap
                state.threshold_full_sweep_active = threshold_full_sweep_active
                state.working_messages = working_messages
                action, result = self._publish_selected_leaf(state, leaf)
                if action == "break":
                    break
                if action == "continue":
                    continue
                if action == "return":
                    return result
            except Exception as exc:
                if self._compress_binding_changed():
                    return messages
                if leaf_passes or not state.stub_first_fallback:
                    raise
                # The staged free cuts belong to the old binding after a lifecycle failure.
                if isinstance(exc, (LifecycleBindingChangedError, LifecyclePublicationConflictError)):
                    return self._fail_open_after_publication_failure(
                        state.working_messages, exc, compress_started=_compress_started,
                        threshold_full_sweep_active=threshold_full_sweep_active,
                        recovery_assembly_cap=recovery_assembly_cap, leaf_passes=0,
                        condensation_passes=pre_leaf_condensation_passes,
                    )
                self._store.rollback_pending_write()
                exited = self._use_stub_first_fallback(state)
                if exited is None:
                    raise
                logger.warning("LCM stub-first fallback: leaf_summary_error (%s)", type(exc).__name__)
                return exited
            state._compress_started = _compress_started
            state.anchor_source_messages = anchor_source_messages
            state.budget = budget
            state.critical_budget_pressure = critical_budget_pressure
            state.deferred_maintenance_active = deferred_maintenance_active
            state.estimated_active_tokens = estimated_active_tokens
            state.force_overflow = force_overflow
            state.leaf_compacted_this_turn = leaf_compacted_this_turn
            state.leaf_passes = leaf_passes
            state.level3_leaves = level3_leaves
            state.max_leaf_passes = max_leaf_passes
            state.no_call_only = no_call_only
            state.pre_leaf_condensation_passes = pre_leaf_condensation_passes
            state.prep_freed = prep_freed
            state.prep_low_water = prep_low_water
            state.pressure_messages = pressure_messages
            state.promoted_leaves = promoted_leaves
            state.recovery_assembly_cap = recovery_assembly_cap
            state.refused_input = refused_input
            state.sweep_raw_drained = sweep_raw_drained
            state.sweep_stop_reason = sweep_stop_reason
            state.threshold_full_sweep_active = threshold_full_sweep_active
            state.working_messages = working_messages
            leaf.leading_anchor_count = leading_anchor_count
            action, result = self._advance_after_leaf(state, leaf, sweep_step_done)
            estimated_active_tokens = state.estimated_active_tokens
            leading_anchor_count = leaf.leading_anchor_count
            leaf_compacted_this_turn = state.leaf_compacted_this_turn
            leaf_passes = state.leaf_passes
            level3_leaves = state.level3_leaves
            max_leaf_passes = state.max_leaf_passes
            no_call_only = state.no_call_only
            prep_freed = state.prep_freed
            pressure_messages = state.pressure_messages
            promoted_leaves = state.promoted_leaves
            refused_input = state.refused_input
            sweep_raw_drained = state.sweep_raw_drained
            sweep_stop_reason = state.sweep_stop_reason
            working_messages = state.working_messages
            if prepared is not None and promotion_frontier is not None:
                promotion_frontier = leaf.published_frontier
                pre_promotion_messages = working_messages
            if action == "break":
                break
            if action == "continue":
                continue
            if action == "return":
                return result

        if (condensation_pending and (
            state.started_oversized or promotion_frontier is None
            or not leaf_prep.has_cached_leaf(*prepared_key, promotion_frontier)
        )) or (state.merge_waits and not (leaf_passes or pre_leaf_condensation_passes)
               and budget.first_call_started is None):
            action, result = condense_before_foreground()
            if action == "return":
                return result

        state.promoted_leaves = promoted_leaves
        state.prep_freed = prep_freed
        state.prep_low_water = prep_low_water
        state.estimated_active_tokens = estimated_active_tokens
        state.budget = budget
        state.leaf_compacted_this_turn = leaf_compacted_this_turn
        state.no_call_only = no_call_only
        state.sweep_stop_reason = sweep_stop_reason
        state.sweep_raw_drained = sweep_raw_drained
        state.working_messages = working_messages
        state.pressure_messages = pressure_messages
        state.dropped_replayed_scaffold_messages = dropped_replayed_scaffold_messages
        state.refused_input = refused_input
        state.threshold_full_sweep_active = threshold_full_sweep_active
        state.leaf_passes = leaf_passes
        state.max_leaf_passes = max_leaf_passes
        state.noop_reason = noop_reason
        state.force_overflow = force_overflow
        exited = self._use_stub_first_fallback(state)
        if exited is not None:
            return exited
        if self._compress_binding_changed():
            return messages
        self._settle_leaf_stop(state, warn_rejected)
        working_messages = state.working_messages
        pressure_messages = state.pressure_messages
        dropped_replayed_scaffold_messages = state.dropped_replayed_scaffold_messages
        sweep_stop_reason = state.sweep_stop_reason
        sweep_raw_drained = state.sweep_raw_drained
        noop_reason = state.noop_reason

        state.leaf_compacted_this_turn = leaf_compacted_this_turn
        state.pre_leaf_condensation_reason = pre_leaf_condensation_reason
        state.sweep_stop_reason = sweep_stop_reason
        state.noop_reason = noop_reason
        state.budget = budget
        state.sweep_step_seconds = sweep_step_seconds
        state.force_overflow = force_overflow
        state.pre_leaf_condensation_passes = pre_leaf_condensation_passes
        state.working_messages = working_messages
        state.observed_prompt_tokens = observed_prompt_tokens
        state.recovery_assembly_cap = recovery_assembly_cap
        state.ingest_cleanup_changed_active_context = ingest_cleanup_changed_active_context
        state.preexisting_dependent_reply_records = preexisting_dependent_reply_records
        state.dropped_replayed_scaffold_messages = dropped_replayed_scaffold_messages
        state.resumed_ahead = resumed_ahead
        state.anchor_source_messages = anchor_source_messages
        state.resumed_prefix = resumed_prefix
        state.unattributed_leaf_refused = unattributed_leaf_refused
        state.threshold_full_sweep_active = threshold_full_sweep_active
        state._compress_started = _compress_started
        transfer, returned = self._finish_without_leaf(state, messages, warn_rejected)
        if transfer == "return":
            return returned

        state._compress_started = _compress_started
        state.anchor_source_messages = anchor_source_messages
        state.critical_budget_pressure = critical_budget_pressure
        state.force_overflow = force_overflow
        state.leaf_passes = leaf_passes
        state.pre_leaf_condensation_passes = pre_leaf_condensation_passes
        state.pre_leaf_condensation_reason = pre_leaf_condensation_reason
        state.recovery_assembly_cap = recovery_assembly_cap
        state.sweep_deadline = sweep_deadline
        state.sweep_raw_drained = sweep_raw_drained
        state.sweep_stop_reason = sweep_stop_reason
        state.threshold_full_sweep_active = threshold_full_sweep_active
        state.working_messages = working_messages
        transfer, returned = self._condense_after_leaves(state, focus_topic, warn_rejected)
        if getattr(budget, "prioritized_leaf_first", False):
            # Admission is finished. Expose the first stored progress to diagnostics.
            budget.progress = "leaf"
            del budget.prioritized_leaf_first
        if transfer == "return":
            return returned

        state._compress_started = _compress_started
        state.anchor_source_messages = anchor_source_messages
        state.force_overflow = force_overflow
        state.leaf_passes = leaf_passes
        state.level3_leaves = level3_leaves
        state.observed_prompt_tokens = observed_prompt_tokens
        state.pre_leaf_condensation_passes = pre_leaf_condensation_passes
        state.pre_leaf_condensation_reason = pre_leaf_condensation_reason
        state.promoted_leaves = promoted_leaves
        state.recovery_assembly_cap = recovery_assembly_cap
        state.sweep_summary_prefix_before = sweep_summary_prefix_before
        state.threshold_full_sweep_active = threshold_full_sweep_active
        state.working_messages = working_messages
        return self._finish_with_leaf(state, messages, current_tokens)
