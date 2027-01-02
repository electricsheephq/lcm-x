"""#787 slice 1: prepare leaf summaries from completed turns, publish them at the threshold crossing.

Turn end (the post_llm_call hook, after its ingest) only enqueues a snapshot: the binding, the durable frontier,
a copy of the config, the host token count and a ``contextvars.copy_context()``. One daemon thread per process
runs the jobs, each inside its enqueue-time context. For preparation it opens its own
read-only SQLite connection, reads the owned rows above the durable frontier (never the fresh tail), and
summarises one chunk per leaf through the foreground's
summariser with that snapshot, its own breaker keys (``prep:``), its own spend guard and no foreground budget.
Stored preserved context can appear inside a leaf. At a leaf head the worker stops and lets the foreground decide.

Prepared leaves live in a bounded in-memory cache. At the crossing, compress() promotes the longest chain that
starts at the durable frontier through the fenced publication, re-checking each leaf's coverage digest, route
fingerprint and any stamp times and sender tags inside the publication transaction; a rejected leaf ends the chain and the foreground
path runs as before. A shutdown or a storage rebind empties the cache. ``prep_file`` keeps a copy
beside the database for the next start (``restore``). Only a proven survival-cut prefix can publish off-turn.
"""

from __future__ import annotations

import contextvars
import copy
import hashlib
import json
import logging
import math
import os
import re
import sqlite3
import threading
import time
import weakref
from collections import Counter, OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import prep_file, tokens
from .config import LCMConfig, hermes_auxiliary_compression_max_concurrency
from .dag import CondensationPublicationRejected, SummaryDAG, SummaryNode
from .db_bootstrap import select_conversation_range
from .externalize import _is_standalone_externalized_placeholder
from .fresh_tail import resolve_fresh_tail_boundary, tool_group_safe_end
from .message_analysis import _tool_call_id
from .message_content import canonical_value, text_content_for_pattern_matching
from .ingest_protection import (
    quarantine_suspicious_assistant_messages,
    redact_sensitive_value,
)
from .sidecar_ingest import SIDECAR_SESSION_PREFIX
from .summary_attempt import is_summary_context_length_error, is_summary_quota_error
from .summary_input_clip import share_previews
from .summary_prefix import is_cover_note
from .summary_stamps import (
    StampedLeafText, dates_by_default, leaf_label_cap, summary_zone_name, with_span,
    DateAudit, SenderOrigins, TimeStamp, UserOriginTags, merge_append_source_ids, origin_tags_enabled,
    stamped_leaf_cost, stamped_leaf_transcript_cap, user_origin_flags, user_origin_snapshot, warn_summary_annotation,
)
from .tokens import count_message_tokens, count_messages_tokens, count_tokens

logger = logging.getLogger(__name__)

REJECT_REASONS = (
    "frontier_moved",
    "binding_changed",
    "coverage_digest_mismatch",
    "route_fingerprint_mismatch",
    "origin_changed",
    "stamps_changed",
    "host_unit_split",
    "fence_conflict",
    "stale_evicted",
)
ROUTE_KEY_PREFIX = "prep:"
_PER_CONVERSATION = 16
_PER_CONVERSATION_EARLY = 32  # if it starts early: enough for a pass from the trigger to a low depth target
_LEAVES_PER_PROCESS = 256
_PER_PROCESS = 64
_MERGES_PER_CONVERSATION = 4
_MERGES_WITH_DEPTH_TARGET = 8  # #3439
_MERGE_CONVERSATIONS_PER_PROCESS = 64
_BRAKE_AFTER_PASSES = 2
_SCAN_LIMIT = 2000
_MIN_FOREGROUND_SLOTS = 2
_TRIES_PER_JOB = 2  # a job that waits comes back: a summary that fails is not asked for again and again
_TURN_MARK_MAX_SECONDS = 3600
_ROW_COLUMNS = (
    "store_id, session_id, source, role, content, tool_call_id, "
    "tool_calls, tool_name, timestamp, token_estimate, pinned, conversation_id, "
    "ingested_at, observed_at, observed_at_source"
)


class PromotionRejected(RuntimeError):
    """A prepared leaf failed its re-validation inside the publication transaction."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class PreparedLeaf:
    session_id: str
    conversation_id: str
    start_frontier: int
    covered_store_ids: tuple
    coverage_digest: str
    route_fingerprint: str
    summary: str
    level: int
    model: str
    source_tokens: int
    summary_tokens: int
    excluded_store_ids: tuple = ()  # stored system prompts between the start frontier and the first covered row

    @property
    def covered_end(self) -> int:
        return max(self.start_frontier, max(self.covered_store_ids))


@dataclass(frozen=True)
class _AnnotatedPreparedLeaf(PreparedLeaf):
    date_audit: DateAudit | None = field(kw_only=True, default=None)
    user_origins: UserOriginTags = field(kw_only=True, default=())
    stamp_times: tuple[TimeStamp, ...] | None = field(kw_only=True, default=None)
    promotion_user_groups: dict[int, tuple[int, ...]] | None = field(kw_only=True, default=None)


@dataclass(frozen=True)
class PreparedMerge:
    source_ids: tuple[int, ...]
    source_depth: int
    source_digest: str
    route_fingerprint: str
    summary: str
    level: int
    model: str


def merge_source_digest(nodes) -> str:
    """Hash the ordered source IDs and summary text."""
    pairs = [(node.node_id, node.summary) for node in nodes]
    return hashlib.sha256(
        json.dumps(pairs, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


@dataclass(frozen=True)
class _MergeSource:
    node_id: int
    depth: int
    summary: str
    token_count: int


@dataclass
class _Job:
    db_path: str
    hermes_home: str
    session_id: str
    conversation_id: str
    frontier: int
    generation: int
    config: Any
    fingerprint: str
    tokens: int
    threshold_tokens: int
    context_length: int
    fresh_tail_max_tokens: int
    breaker: Any
    foreground_guard: Any
    context: contextvars.Context = field(repr=False)
    route_identity: tuple = ()
    end_store_id: int | None = None  # hosted jobs read only what was already stored at turn end
    leaf_paces: dict[str, list[float]] = field(default_factory=dict)
    dependent_records: tuple = ()  # the session's marked ignored-dependent replies, read at enqueue
    hidden_end: int = 0
    publisher: Any = None
    merge_plan: tuple[tuple[_MergeSource, ...], ...] = ()
    merges_first: bool = False
    whole_turns: bool = False  # the next list shows no tool rows (#4135), so a piece that ends at one never matches it
    early: bool = False  # more than 15 % of the window below the trigger
    interrupted: bool = False  # by a turn, or an early job by a chat near its trigger; it goes on afterwards
    dropped: bool = False  # its chat's route is gone: the piece it is on is the last
    again_at: float = 0.0  # it found no background call left; it goes on at this time
    tries: Counter = field(default_factory=Counter)  # how often a leaf or merge was begun, unless a turn stopped it before its first call
    owner: object | None = None

    @property
    def key(self) -> tuple:
        return (self.db_path, self.conversation_id)

def route_fingerprint(config) -> str:
    """Settings that shape a prepared leaf. A typed topic bypasses preparation."""
    values = [
        getattr(config, name, None)
        for name in (
            "summary_model",
            "summary_fallback_models",
            "summary_reasoning_effort",
            "custom_instructions",
            "summary_prompt_version",
            "l2_budget_ratio",
            "l3_truncate_tokens",
            "leaf_target_ratio",
            "leaf_target_min_tokens",
            "leaf_target_max_tokens",
            "leaf_chunk_tokens",
            "large_output_externalization_enabled",
            "large_output_externalization_threshold_chars",
            "large_output_externalization_path",
            "sensitive_patterns_enabled",
            "sensitive_patterns",
        )
    ]
    if getattr(config, "summary_input_stamps", False):
        values.extend((True, summary_zone_name(config)))
    if origin_tags_enabled(config):
        values.append(config.summary_sender_platforms)
    payload = json.dumps(values, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def route_matches(piece, config, fingerprint: str) -> bool:
    """Keep the original fingerprint, including for a v1 piece carried across the date switch."""
    if piece.route_fingerprint == fingerprint:
        return True
    if not (config.summary_prompt_version == 4 and config.summary_input_stamps):
        return False
    # Change only the old date defaults. The model, sizing, policy, privacy settings and all source checks still apply.
    previous = copy.copy(config)
    previous.summary_prompt_version = 1
    previous.summary_input_stamps = False
    return piece.route_fingerprint == route_fingerprint(previous)


def _decoded(calls):
    """Tool calls down to the value itself, from the stored text or as ``_decode_row`` gives them: a host can hand them
    over as text, which is stored as text in text."""
    while isinstance(calls, str):
        try:
            calls = canonical_value(json.loads(calls))
        except ValueError:
            break
    return calls


def coverage_digest(rows) -> str:
    """sha256 over the covered rows' (store_id, content, tool calls if any) in store order (the reconcile.py:439 idiom)."""
    pairs = sorted([int(store_id), content, *([value] if (value := _decoded(calls)) else [])]
                   for store_id, content, calls in rows)
    return hashlib.sha256(
        json.dumps(pairs, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def committed_coverage_digest(conn: sqlite3.Connection, store_ids) -> Optional[str]:
    """The digest of the rows as ``conn`` sees them; None when one is missing."""
    ids = sorted({int(store_id) for store_id in store_ids})
    rows = conn.execute(
        "SELECT m.store_id, m.content, m.tool_calls FROM json_each(?) AS source CROSS JOIN messages AS m "
        "WHERE m.store_id = source.value ORDER BY m.store_id",
        (json.dumps(ids),),
    ).fetchall()
    if [int(row[0]) for row in rows] != ids:
        return None
    return coverage_digest(rows)


def committed_user_origins(
    conn: sqlite3.Connection, user_groups: dict[int, tuple[int, ...]], origins: SenderOrigins,
) -> UserOriginTags:
    """Compute the current tag state for the same source groups the foreground would stamp."""
    if not user_groups:
        return ()
    store_ids = sorted({source_id for ids in user_groups.values() for source_id in ids})
    rows = conn.execute(
        "SELECT m.store_id, m.role, m.sender_source, m.sender_id FROM json_each(?) AS source CROSS JOIN messages AS m "
        "WHERE m.store_id = source.value",
        (json.dumps(store_ids),),
    )
    recorded_senders, non_user_ids = {}, set()
    for store_id, role, sender_source, sender_id in rows:
        if role != "user":
            non_user_ids.add(store_id)
        elif sender_source:
            recorded_senders[store_id] = sender_id
    flags = user_origin_flags(user_groups, recorded_senders, non_user_ids, conn, origins)
    return user_origin_snapshot(user_groups, flags)


def working_leaf_chunk_tokens(config, context_length: int) -> int:
    """The foreground's sweep chunk (compaction.py ``_working_leaf_chunk_tokens``) from a snapshot."""
    base = max(1, config.leaf_chunk_tokens)
    ctx_cap = max(1, int(context_length * 0.4)) if context_length >= 50_000 else None
    if ctx_cap is not None and getattr(config, "summary_input_stamps", False) and not dates_by_default(config):
        ctx_cap = stamped_leaf_transcript_cap(config, ctx_cap)
    if ctx_cap is not None and base > ctx_cap:
        base = ctx_cap
    return base


def stamped_static_leaf_ceiling(config, context_cap: int | None, *, focus_topic=None) -> int:
    """The one-pass static leaf ceiling shared by live compaction and preparation."""
    ceiling = max(1, int(config.leaf_chunk_tokens), int(config.dynamic_leaf_chunk_max))
    if context_cap is None:
        return ceiling
    return min(ceiling, stamped_leaf_transcript_cap(config, context_cap, focus_topic=focus_topic))


_SUMMARY_SCAFFOLD = re.compile(
    r"\[(?:Recent|Session Arc|Durable|Depth-\d+) Summary \(d\d+, node \d+\)\]"
)


def _is_stored_preserved_context(row: Dict[str, Any]) -> bool:
    from .reconcile import (
        _PRESERVED_OBJECTIVE_CONTEXT_PREFIX,
        _PRESERVED_TODO_CONTEXT_PREFIX,
    )

    text = text_content_for_pattern_matching(row.get("content")) or ""
    return row.get("role") != "tool" and text.lstrip().startswith(
        (_PRESERVED_OBJECTIVE_CONTEXT_PREFIX, _PRESERVED_TODO_CONTEXT_PREFIX)
    )


def excluded_from_summary_input(
    row: Dict[str, Any], session_id: str, dependent_records
) -> bool:
    """Stop the eligible prefix at a marked ignored-dependent reply, active-replay placeholder or summary scaffold."""
    from .compress_run import CompressRun
    from .placeholder_ledger import PlaceholderLedgerMixin
    from .reconcile import ReconcileMixin

    role = str(row.get("role") or "")
    text = text_content_for_pattern_matching(row.get("content")) or ""
    if text.strip().startswith("[LCM active replay placeholder:"):
        return True
    if role != "tool" and "[Expand for details:" in text and _SUMMARY_SCAFFOLD.search(text):
        return True
    if role not in ("assistant", "tool") or not dependent_records:
        return False
    probe = type(
        "_Probe",
        (),
        {
            "_session_id": session_id,
            "_compress_run": CompressRun(),
            "_stable_tool_calls_identity": staticmethod(
                ReconcileMixin._stable_tool_calls_identity
            ),
        },
    )()  # the foreground's own fingerprints, without the engine
    store = PlaceholderLedgerMixin._ignored_dependent_reply_store_fingerprint(
        probe, row
    )
    content = PlaceholderLedgerMixin._ignored_dependent_reply_content_fingerprint(
        probe, row, text
    )
    return any(
        (store and record.get("store") == store)
        or (content and record.get("content") == content)
        for record in dependent_records
    )


def host_unit_boundary(
    previous: Optional[Dict[str, Any]], following: Optional[Dict[str, Any]]
) -> bool:
    """Amendment M-1 item 5: a prepared chunk ends between two stored rows only where the host cannot merge
    them into one message: before a user or system row, or after a tool result that no further result follows.
    Never inside one assistant emission (its content and tool-call rows) or a tool group."""
    if previous is None or following is None:
        return False
    role = following.get("role")
    return role in ("user", "system") or (
        previous.get("role") == "tool" and role != "tool"
    )


def leaf_host_unit_end(position, end, limit, unit_end):
    """Keep the budget's prefix at a host boundary, extending only the first unit."""
    while end > position and not unit_end(end):
        end -= 1
    if end == position:
        end += 1
        while end < limit and not unit_end(end):
            end += 1
        if not unit_end(end):
            return None
    return end


def levels(
    threshold_tokens: int, context_length: int, chunk_tokens: int, *,
    depth_target_ratio: float = 0.0, start_early: bool = False,
) -> Optional[tuple[float, float]]:
    """(P, L) in host units, or None when preparation is off for this window (D-10)."""
    window, threshold = int(context_length or 0), int(threshold_tokens or 0)
    if window <= 0 or threshold <= 0:
        return None
    prepare = threshold - 0.15 * window
    low_water = threshold - max(2 * chunk_tokens, 0.1 * window)
    if prepare <= 0.30 * window or low_water <= 0:
        return None
    if 0 < depth_target_ratio < 1:
        target = round(depth_target_ratio * window)
        if 0 < target < low_water:
            low_water = target
            if start_early:  # with both preparations: as soon as one whole leaf lies above the target
                prepare = min(prepare, target + chunk_tokens)
    return prepare, low_water


def _decode_row(row) -> Dict[str, Any]:
    from .store import MessageStore

    return MessageStore._row_to_dict(
        None, row
    )  # stateless decoder (store.py); no live store is touched


def _stored_merge_append_bases(rows) -> dict[int, int]:
    """Recognize plain adjacent user merge-appends in the worker's own row snapshot."""
    bases = {}
    for base, row in zip(rows, rows[1:]):
        if base["role"] != "user" or row["role"] != "user":
            continue
        if base["session_id"] != row["session_id"]:
            continue
        earlier, merged = base.get("content"), row.get("content")
        if not isinstance(earlier, str) or not isinstance(merged, str) or not earlier.strip():
            continue
        for prefix in (earlier, earlier.rstrip()):
            if merged.startswith(prefix + "\n\n") and merged[len(prefix) + 2:].strip():
                bases[row["store_id"]] = base["store_id"]
                break
    return bases


def _summary_input(
    rows, config, hermes_home: str, session_id: str
) -> List[Dict[str, Any]]:
    """Stored rows as summariser input through the replay protections (store_complete.py's path), no writes."""
    from .store import MessageStore

    messages = [MessageStore.to_openai_msg(None, row) for row in rows]
    messages = quarantine_suspicious_assistant_messages(
        messages,
        config=config,
        hermes_home=hermes_home,
        session_id=session_id,
        externalize=[False] * len(messages),
    )
    redacted = []
    for message in messages:
        message = dict(message)
        if "content" in message:
            message["content"] = redact_sensitive_value(
                message.get("content"), config, parse_json_strings=False
            )
        if "tool_calls" in message:
            message["tool_calls"] = redact_sensitive_value(
                message.get("tool_calls"), config, parse_json_strings=True
            )
        redacted.append(message)
    return redacted


def _single_slot_hold(job: _Job) -> bool:
    # Recheck the live host limit before work, except when the profile explicitly opted in.
    return ("background_leaf_prep_enabled" not in job.config.config_sources
            and hermes_auxiliary_compression_max_concurrency(job.hermes_home) == 1)


class _LeafPrep:
    """The process-wide queue, worker, cache and counters."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._jobs: "OrderedDict[tuple, _Job]" = OrderedDict()
        self._cache: "OrderedDict[tuple, List[PreparedLeaf]]" = OrderedDict()
        self._merges: dict[tuple, dict[tuple[int, ...], PreparedMerge]] = {}
        self._merge_plans: dict[tuple, tuple[tuple, tuple[tuple[_MergeSource, ...], ...]]] = {}
        self._level_three_merges: dict[tuple, dict[tuple[int, ...], tuple[str, str]]] = {}
        self._merge_recency: OrderedDict[tuple, None] = OrderedDict()
        self._generations: Dict[str, int] = {}
        self._open: "weakref.WeakKeyDictionary[Any, str]" = weakref.WeakKeyDictionary()  # engines and their database
        self._worker: Optional[threading.Thread] = None
        self._running = False
        self._active_db_path: Optional[str] = None
        self._active_owner: object | None = None
        self._stop_worker_when_idle = False
        self._call_slot = threading.BoundedSemaphore(1)
        self._turns: dict[tuple[str, str], float] = {}
        self._compressing = 0
        self._idle_only: OrderedDict[tuple, None] = OrderedDict()  # routes that refused a busy call
        self._changed: dict[tuple, bool] = {}  # chats whose file beside the database is behind the memory
        self._unsaved: dict[tuple, Optional[int]] = {}  # those whose last save failed, and how old their file is
        self._restored: set[tuple] = set()  # chats whose file this process has read
        self._job: Optional[_Job] = None  # the running job
        self._expected: list[tuple] = []  # chats that have looked for their file and are about to wait for a job
        self._turn_ends: "OrderedDict[tuple, float]" = OrderedDict()  # when a chat last ended a turn
        self._called: "OrderedDict[tuple, float]" = OrderedDict()  # when a chat's job last made a call
        self._files = threading.Lock()  # one writer at a time, so an older state never replaces a newer one
        # .used: per conversation, did this thread's compress() use a prepared leaf; .refused: see refused_piece_ahead()
        self._pass = threading.local()
        # times in a row that a chat's leaves were lost unused; kept by discard(), or any engine's shutdown would end a brake
        self._refused_passes: OrderedDict[tuple, int] = OrderedDict()
        # Last idle gap, and consecutive pieces overtaken by this chat's foreground.
        self._idle_gaps: dict[tuple, float] = {}
        self._overtaken: dict[tuple, int] = {}
        # one worker spend guard per profile (Hermes home, store), kept across other profiles' jobs
        self._spend_guards: "OrderedDict[tuple, tuple]" = OrderedDict()
        self._piece_limits: OrderedDict[tuple, int] = OrderedDict()  # only the worker reads and writes these
        self._quota_until: dict[tuple[str, str], float] = {}  # same identities as _spend_guards
        # #3443: (time, window) of each profile's last logged hold; kept across guard eviction, dropped a window later
        self._held_logged: dict[tuple[str, str], tuple[float, float]] = {}
        self._job_held = False  # the running job was held back by its own guard (counted once per job)
        # tokens that a message's saved file adds to its placeholder; only the worker thread uses this. It decides
        # where a chunk ends, never what a summary says: the chosen chunk's files are read again.
        self._saved_sizes: dict[tuple, int] = {}
        self._preview_sizes: dict[tuple, int] = {}
        self._extended: OrderedDict[tuple, None] = OrderedDict()  # starts tried even if the job had to yield
        self.counters: Counter = Counter()

    # -- turn thread ---------------------------------------------------------------------------------------

    def mark_turn(self, session_id, turn_id=None, *, active=False):
        with self._condition:
            if active:
                now = time.monotonic()
                self._prune_turns(now)
                # One turn runs per session: a new turn ends any mark its last turn left. Hermes ends some
                # turns (an interrupt mid-call, exhausted retries) without post_llm_call or on_turn_complete.
                for key in [key for key in self._turns if key[0] == session_id]:
                    del self._turns[key]
                self._turns[session_id, turn_id] = now + _TURN_MARK_MAX_SECONDS
            elif turn_id is None:  # session end balances all remaining marks for this session
                for key in [key for key in self._turns if key[0] == session_id]:
                    del self._turns[key]
            else:
                self._turns.pop((session_id, turn_id), None)
            self._condition.notify_all()

    def rotate_turn(self, old_session_id, session_id):
        # With in_place off, the matching post-call hook carries the new session id.
        with self._condition:
            for key in list(self._turns):
                if key[0] == old_session_id:
                    self._turns[session_id, key[1]] = self._turns.pop(key)

    def _prune_turns(self, now):
        for key in [key for key, deadline in self._turns.items() if deadline <= now]:
            del self._turns[key]

    def _foreground_active(self):
        with self._condition:
            self._prune_turns(time.monotonic())
            return bool(self._turns or self._compressing)

    def _blocked(self, job: _Job) -> bool:
        # A survival cut can take the writer. Only read-only jobs may overlap a turn.
        return self._foreground_active() and (
            self._compressing or getattr(job, "end_store_id", None) is None or job.publisher is not None
            or not job.config._preparation_hosted
            or (job.db_path, job.config._preparation_route) in self._idle_only
        )

    def _jobs_due(self) -> list[_Job]:
        now = time.monotonic()
        return [job for job in self._jobs.values() if job.again_at <= now and not self._blocked(job)]

    def _next_job(self) -> Optional[_Job]:
        """Wake for the next eligible job, including a hosted job whose budget frees up during a turn.
        A chat near its trigger goes first,
        then the one whose last call is longest ago, or one chat would take the calls of every window."""
        while True:
            if self._stop_worker_when_idle and not self._jobs:
                return None
            jobs = self._jobs_due()
            if jobs:
                job = self._jobs.pop(min(jobs, key=lambda job: (job.early, self._called.get(job.key, 0.0))).key)
                job.again_at = 0.0
                return job
            self._prune_turns(time.monotonic())
            times = list(self._turns.values()) + [job.again_at for job in self._jobs.values() if not self._blocked(job)]
            self._condition.wait(min(threading.TIMEOUT_MAX, max(1.0, min(times) - time.monotonic()))
                                 if times and not self._compressing else None)

    def _goes_on_with_calls(self, job: _Job, guard, calls: int = 1) -> None:
        """The job found no background call left: it goes on when that many are free, without a new turn of its chat."""
        if calls <= guard.max_calls:
            at = max(time.monotonic(), guard.free_at(calls)) + 1.0
            job.again_at = min(job.again_at or at, at)

    def generation(self, db_path: str) -> int:
        with self._condition:
            return self._generations.get(db_path, 0)

    def _pause_seconds(self, key: tuple) -> float:
        return min(600.0, max(1.0, self._idle_gaps[key] * 1.5))

    def turn_started(self, key: tuple, *, hosted=False) -> None:
        # Local jobs can use only the gap. Hosted jobs also check elapsed time at turn end.
        with self._condition:
            # Keep the last complete interval until we know the length of this hosted turn.
            if key not in self._turn_ends or (hosted and key in self._idle_gaps):
                return
            gap = time.monotonic() - self._turn_ends[key]
            if self._overtaken.get(key, 0) >= _BRAKE_AFTER_PASSES:
                if gap < self._pause_seconds(key):
                    self.drop_job(key)
                    return
                self._overtaken.pop(key)
            self._idle_gaps[key] = gap

    def _passed_over(self, key: tuple) -> None:
        with self._condition:
            if key in self._idle_gaps:
                self._overtaken[key] = self._overtaken.get(key, 0) + 1

    def turn_ended(self, key: tuple) -> None:
        with self._condition:
            self._turn_ends[key] = time.monotonic()
            self._turn_ends.move_to_end(key)
            if len(self._turn_ends) > _PER_PROCESS:
                old, _ = self._turn_ends.popitem(last=False)
                self._idle_gaps.pop(old, None)
                self._overtaken.pop(old, None)

    @contextmanager
    def expects_a_job(self, key: tuple):
        with self._condition:
            self._expected.append(key)
        try:
            yield
        finally:
            with self._condition:
                self._expected.remove(key)

    def enqueue(self, job: _Job) -> bool:
        with self._condition:
            if job.owner is not None:
                closing = getattr(job.owner, "closing", None)
                if closing is not None and closing.is_set():
                    return False
            if job.generation != self._generations.get(job.db_path, 0):
                return False
            remembered = self._merge_plans.get(job.key)
            if job.merge_plan and (remembered is None or remembered[1] is not job.merge_plan):
                # Caching an earlier merge can restore recency without restoring the plan.
                job.merge_plan = ()
            if self._jobs.pop(job.key, None) is not None:
                self.counters["jobs_superseded"] += 1
            self._jobs[job.key] = job
            self.counters["jobs_enqueued"] += 1
            self._stop_worker_when_idle = False
            if len(self._jobs) > _PER_PROCESS:  # the longest waiting chat; its next turn enqueues a new job
                self._jobs.popitem(last=False)
                self.counters["jobs_dropped"] += 1
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(
                    target=self._run, name="lcm-leaf-prep", daemon=True
                )
                self._worker.start()
            self._condition.notify_all()
            return True

    def engine_opened(self, engine, db_path: str) -> None:
        with self._condition:
            self._open[engine] = str(db_path)

    def engine_left(self, engine, db_path: str) -> None:
        """Shutdown or storage rebind. The last engine of a database takes everything along; an earlier one only its own chat,
        unless another engine has the same chat: nothing of the other chats ends."""
        with self._condition:
            self._open.pop(engine, None)
            others = [other for other, path in self._open.items() if path == str(db_path)]
            if not others:
                self.discard(db_path)
                return
            chat = getattr(engine, "_conversation_id", "")
            if not chat or any(getattr(other, "_conversation_id", "") == chat for other in others):
                return
            key = (str(db_path), chat)
            self._jobs.pop(key, None)
            if self._job is not None and self._job.key == key:
                self._job.generation = -1  # what it is making is not kept
            self._condition.notify_all()

    def discard(self, db_path: str) -> None:
        """Drop the queued jobs and prepared leaves of a database; a running job is discarded."""
        db_path = str(db_path)
        with self._condition:
            self._generations[db_path] = self._generations.get(db_path, 0) + 1
            self._restored = {key for key in self._restored if key[0] != db_path}
            self._changed = {key: True for key in self._changed if key[0] != db_path}  # the files stay for the next start
            self._unsaved = {key: age for key, age in self._unsaved.items() if key[0] != db_path}
            for key in [key for key in self._jobs if key[0] == db_path]:
                del self._jobs[key]
            for key in [key for key in self._cache if key[0] == db_path]:
                self.counters["wasted"] += len(self._cache.pop(key))
            for key in [key for key in self._merge_recency if key[0] == db_path]:
                self._drop_merge_state_locked(key)
            self._condition.notify_all()

    def _drop_merge_state_locked(self, key: tuple) -> None:
        del self._merge_recency[key]
        merges = self._merges.pop(key, None)
        if merges:
            self.counters["dropped_merges"] += len(merges)
        self._merge_plans.pop(key, None)
        self._level_three_merges.pop(key, None)
        queued = self._jobs.get(key)
        if queued is not None:
            queued.merge_plan = ()

    def _touch_merge_state_locked(self, key: tuple) -> None:
        self._merge_recency[key] = None
        self._merge_recency.move_to_end(key)
        if len(self._merge_recency) > _MERGE_CONVERSATIONS_PER_PROCESS:
            oldest = next(iter(self._merge_recency))
            self._drop_merge_state_locked(oldest)
            if oldest not in self._changed:  # a file behind the memory still holds what was used or refused
                self._restored.discard(oldest)  # it is read again when nothing of this chat is in the memory

    def _remove_empty_merges_locked(self, key: tuple) -> None:
        del self._merges[key]
        if key not in self._merge_plans and key not in self._level_three_merges:
            del self._merge_recency[key]

    def cache_merge(self, db_path, conversation_id: str, generation: int, merge: PreparedMerge,
                    keep: int = _MERGES_PER_CONVERSATION) -> bool:
        db_path = str(db_path)
        with self._condition:
            if merge.level == 3 or generation != self._generations.get(db_path, 0):
                return False
            key = (db_path, conversation_id)
            merges = self._merges.setdefault(key, {})
            merges.pop(merge.source_ids, None)
            merges[merge.source_ids] = merge
            if len(merges) > keep:
                del merges[next(iter(merges))]
                self.counters["dropped_merges"] += 1
            self._touch_merge_state_locked(key)
            self._changed[key] = True
            return True

    def has_cached_merge(self, db_path, conversation_id: str) -> bool:
        with self._condition:
            return bool(self._merges.get((str(db_path), conversation_id)))

    def matching_merge(self, db_path, conversation_id: str, nodes, frontier, config) -> PreparedMerge | None:
        key = (str(db_path), conversation_id)
        with self._condition:
            merges = self._merges.get(key)
            if not merges:
                return None
            current = {node.node_id: node for node in frontier}
            selected = tuple(node.node_id for node in nodes)
            fingerprint = route_fingerprint(config)
            for ids, merge in list(merges.items()):
                sources = [current.get(node_id) for node_id in ids]
                if (
                    not route_matches(merge, config, fingerprint)
                    or any(node is None or node.depth != merge.source_depth for node in sources)
                    or merge.source_digest != merge_source_digest(sources)
                    or (selected != ids and set(selected) == set(ids))
                    or (selected == ids and merge.source_digest != merge_source_digest(nodes))
                ):
                    del merges[ids]
                    self._changed[key] = True
                    self.counters["dropped_merges"] += 1
            if not merges:
                self._remove_empty_merges_locked(key)
            matched = merges.get(selected)
            if matched is not None:
                self._merge_recency.move_to_end(key)
            return matched

    def prepared_group(self, db_path, conversation_id: str, frontier, config) -> list:
        """#3439: the sources of a prepared merge that can be stored now, at whatever depth; empty if there is none."""
        self.matching_merge(db_path, conversation_id, (), frontier, config)  # drops what no longer fits
        with self._condition:
            for ids, merge in self._merges.get((str(db_path), conversation_id), {}).items():
                if oldest_of_their_depth(merge, frontier):
                    return [node for node in frontier if node.node_id in ids]
        return []

    def merge_published(self, db_path, conversation_id: str, merge: PreparedMerge) -> None:
        key = (str(db_path), conversation_id)
        with self._condition:
            merges = self._merges.get(key)
            if merges is not None and merges.get(merge.source_ids) is merge:
                del merges[merge.source_ids]
                self._changed[key] = True
                if not merges:
                    self._remove_empty_merges_locked(key)
            if key in self._merge_recency:
                self._merge_recency.move_to_end(key)
            self.counters["published_merges"] += 1

    def has_cached_leaf(self, db_path: str, conversation_id: str, frontier: int | None) -> bool:
        """Probe the cache without refreshing recency or evicting stale leaves."""
        with self._condition:
            leaves = self._cache.get((str(db_path), conversation_id), ())
            return any(frontier is None or leaf.start_frontier == frontier for leaf in leaves)

    def ready_chain(
        self, db_path: str, conversation_id: str, frontier: int
    ) -> List[PreparedLeaf]:
        """The cached chain starting at ``frontier``; leaves no longer reachable from it are dropped."""
        key = (str(db_path), conversation_id)
        with self._condition:
            leaves = self._cache.get(key)
            if not leaves:
                return []
            self._cache.move_to_end(key)
            by_start = {leaf.start_frontier: leaf for leaf in leaves}
            chain, cursor = [], int(frontier)
            while cursor in by_start:
                chain.append(by_start[cursor])
                cursor = by_start[cursor].covered_end
            stale = [leaf for leaf in leaves if leaf not in chain]
            if stale:
                self._remove_locked(key, stale, "frontier_moved")
                if not chain:  # passes went over the whole chain without looking at it: as useless as a refusal
                    self._passed_over(key)
                    self._note_refused(key)
            return chain

    def peek_leaf_chain(self, job: _Job, frontier: Optional[int] = None) -> tuple[PreparedLeaf, ...]:
        """Read the chain reachable from ``frontier``, or the job's, without refreshing or pruning the cache."""
        with self._condition:
            by_start = {leaf.start_frontier: leaf for leaf in self._cache.get(job.key, ())}
            chain, cursor = [], job.frontier if frontier is None else frontier
            while cursor in by_start:
                leaf = by_start[cursor]
                chain.append(leaf)
                cursor = leaf.covered_end
            return tuple(chain)

    def reject(self, db_path: str, conversation_id: str, leaves, reason: str) -> None:
        key = (str(db_path), conversation_id)
        with self._condition:
            self._remove_locked(key, list(leaves), reason)
        self._note_refused(key)

    def _note_refused(self, key: tuple) -> None:
        """For the running pass of this thread, settled at its end; the worker finds an overtaken chain after the pass."""
        if (used := getattr(self._pass, "used", None)) is not None:
            used.setdefault(key, False)
        else:
            self.settle_pass({key: False})

    def promoted(self, db_path: str, conversation_id: str, leaf: PreparedLeaf) -> None:
        key = (str(db_path), conversation_id)
        with self._condition:
            self._remove_locked(key, [leaf], None)
            self._overtaken.pop(key, None)
            self.counters["promoted"] += 1
        if (used := getattr(self._pass, "used", None)) is not None:
            used[key] = True

    def settle_pass(self, used: dict[tuple, bool]) -> None:
        """Count a pass: one that used a leaf ends the brake, the second in a row that only lost leaves starts it.
        A pass that did neither is not in ``used`` and changes nothing."""
        with self._condition:
            for key, was_used in used.items():
                refused = self._refused_passes.pop(key, 0)
                if was_used:
                    if refused >= _BRAKE_AFTER_PASSES:
                        logger.info("LCM background leaf preparation brake released: conversation=%s", key[1])
                    continue
                self._refused_passes[key] = refused + 1
                if refused + 1 == _BRAKE_AFTER_PASSES:
                    self.counters["brake_trips"] += 1
                    logger.info(
                        "LCM background leaf preparation brake on: conversation=%s refused_passes=%d; "
                        "one leaf at a time until one is used", key[1], refused + 1,
                    )
                if len(self._refused_passes) > _PER_PROCESS:
                    self._refused_passes.popitem(last=False)

    def _leaf_limit(self, key: tuple, starts_early: bool = False) -> int:
        """How many prepared leaves may wait for this conversation."""
        with self._condition:
            return 1 if self._refused_passes.get(key, 0) >= _BRAKE_AFTER_PASSES else (
                _PER_CONVERSATION_EARLY if starts_early else _PER_CONVERSATION)

    def status(self) -> Dict[str, Any]:
        with self._condition:
            return {
                "queued_jobs": len(self._jobs),
                "cached_leaves": sum(len(leaves) for leaves in self._cache.values()),
                "cached_merges": sum(len(merges) for merges in self._merges.values()),
                **{
                    name: int(self.counters.get(name, 0))
                    for name in (
                        "jobs_enqueued",
                        "jobs_superseded",
                        "jobs_dropped",
                        "prepared",
                        "promoted",
                        "wasted",
                        "failed",
                        "prep_guard_full",
                        "held_by_spend_guard",
                        "brake_trips",
                        "prepared_merges",
                        "published_merges",
                        "dropped_merges",
                        "late_leaf_kept",
                        "late_leaf_dropped",
                        "late_merge_kept",
                        "late_merge_dropped",
                    )
                },
                "rejected": {
                    reason: int(self.counters.get(f"rejected_{reason}", 0))
                    for reason in REJECT_REASONS
                },
            }

    def _count(self, name: str) -> None:
        with self._condition:
            self.counters[name] += 1

    def _remove_locked(
        self, key: tuple, leaves: List[PreparedLeaf], reason: Optional[str]
    ) -> None:
        cached = self._cache.get(key)
        if not cached:
            return
        self._changed[key] = True
        self._restored.add(key)  # its file isn't read any more, or a refused leaf would come back before the file is written
        drop = [leaf for leaf in cached if leaf in leaves]
        if reason is not None:
            self.counters[f"rejected_{reason}"] += len(drop)
        remaining = [leaf for leaf in cached if leaf not in leaves]
        if remaining:
            self._cache[key] = remaining
        else:
            del self._cache[key]

    def save_changed(self) -> None:
        """Bring the files beside the databases up to date. They only serve a restart; a pass never reads them."""
        with self._files:
            with self._condition:
                changed = [(key, list(self._cache.get(key, ())), list(self._merges.get(key, {}).values()))
                           for key in self._changed]
                self._changed.clear()
            for key, leaves, merges in changed:
                # A leaf that closes a gap was prepared last. Restore walks from the frontier.
                leaves.sort(key=lambda leaf: leaf.start_frontier)
                newer = key in self._unsaved and prep_file.written_at(*key) != self._unsaved[key]  # by another process
                saved = newer or prep_file.save(*key, leaves, merges, quiet=bool(self._unsaved))  # one warning for all in a row
                with self._condition:  # it stays in the memory and is saved again, unless its engine has ended meanwhile
                    self._unsaved.pop(key, None)
                    if not saved and (key in self._cache or key in self._merges):
                        self._unsaved[key] = prep_file.written_at(*key)
                        self._changed[key] = True

    def forget(self, real_path: str, surviving=None) -> None:
        """Drop what is prepared for this database, in memory and on disk; no write that has begun brings it back."""
        with self._files:
            with self._condition:
                paths = {key[0] for known in (self._cache, self._merge_recency, self._jobs, self._changed) for key in known}
                if self._job is not None:  # a chat's first leaf is being made
                    paths.add(self._job.db_path)
            for db_path in paths:
                if os.path.realpath(db_path) == real_path:
                    self.discard(db_path)
            prep_file.clear(real_path, surviving)

    def restore_once(self, key: tuple) -> bool:
        """True for the first look at this chat's file, unless this process prepared something itself already."""
        with self._condition:
            first = key not in self._restored
            self._restored.add(key)
            return first and not self._cache.get(key) and not self._merges.get(key)

    def restore(self, key: tuple, leaves: List[PreparedLeaf], merges: List[PreparedMerge], complete: bool) -> None:
        with self._condition:
            if leaves:
                self._cache[key] = leaves
                self._make_room_locked(key)
            if merges:
                self._merges[key] = {merge.source_ids: merge for merge in merges}
                self._touch_merge_state_locked(key)
            if not complete:
                self._changed[key] = True
        self.save_changed()

    # -- worker --------------------------------------------------------------------------------------------

    def wait_idle(self, timeout: float) -> bool:
        """True once no job runs or could run now: those that wait for the end of a turn or for a background call don't count
        (tests, diagnostics)."""
        with self._condition:
            return self._condition.wait_for(
                lambda: not self._running and not self._jobs_due(), timeout
            )

    def drop_job(self, key: tuple) -> None:
        """This chat's route is gone: its waiting job goes, a running one ends with its piece, what is ready stays."""
        with self._condition:
            self._jobs.pop(key, None)
            if self._job is not None and self._job.key == key:
                self._job.dropped = True
            self._condition.notify_all()

    def discard_for_owner(self, owner: object) -> None:
        """Plugin unload: drop only queued jobs owned by ``owner`` without disturbing other registrations."""
        if owner is None:
            return
        with self._condition:
            for key in [key for key, job in self._jobs.items() if job.owner is owner]:
                del self._jobs[key]
            self._condition.notify_all()

    def wait_idle_for_owner(self, owner: object, timeout: float) -> bool:
        """True once no job owned by ``owner`` is queued or running."""
        if owner is None:
            return True
        with self._condition:
            return self._condition.wait_for(
                lambda: (
                    self._active_owner is not owner
                    and not any(job.owner is owner for job in self._jobs.values())
                ),
                max(0.0, float(timeout)),
            )

    def wait_idle_for_paths(self, db_paths, timeout: float) -> bool:
        """The profile's last unload: True once no job for any path in ``db_paths`` is queued or running."""
        targets = {str(p) for p in db_paths if p and str(p) != ":memory:"}
        if not targets:
            return True
        with self._condition:
            # A surviving chat's job that waits for a background call, for up to ten minutes, must not outlive the plugin.
            for key in [key for key, job in self._jobs.items()
                        if key[0] in targets and job.owner is None and job.again_at > time.monotonic()]:
                del self._jobs[key]
            return self._condition.wait_for(
                lambda: (
                    self._active_db_path not in targets
                    and not any(key[0] in targets for key in self._jobs)
                ),
                max(0.0, float(timeout)),
            )

    def stop_if_idle(self, timeout: float = 0.0) -> bool:
        """Request worker exit once idle so evicted module copies never leak daemon threads."""
        with self._condition:
            worker = self._worker
            if worker is None or not worker.is_alive():
                self._worker = None
                self._stop_worker_when_idle = False
                return True
            self._stop_worker_when_idle = True
            self._condition.notify_all()
        if worker is not threading.current_thread():
            worker.join(max(0.0, float(timeout)))
        return not worker.is_alive()

    def _run(self) -> None:
        while True:
            job = None
            with self._condition:
                self._running, self._job = False, None
                self._active_db_path = self._active_owner = None
                self._condition.notify_all()
                job = self._next_job()
                if job is None:
                    self._worker = None
                    self._stop_worker_when_idle = False
                    return
                self._running, self._job = True, job
                self._active_db_path, self._active_owner = job.db_path, job.owner
            try:
                job.context.run(
                    self._prepare, job
                )  # D-11: the enqueue-time context (secret scope)
            except Exception:
                self._count("failed")
                logger.warning(
                    "LCM background leaf preparation failed for conversation=%s",
                    job.conversation_id,
                    exc_info=True,
                )
            self.save_changed()
            if (job.interrupted or job.again_at) and not job.dropped:
                job.interrupted = False
                with self._condition:  # it goes on after that, unless its own next turn has asked meanwhile
                    if (self._generations.get(job.db_path, 0) == job.generation
                            and (job.owner is None or not job.owner.closing.is_set())):
                        self._jobs.setdefault(job.key, job)
            if job.owner is None:
                try:
                    from .engine_registry import has_completed_unload_and_no_live_groups
                except ImportError:
                    pass
                else:
                    if has_completed_unload_and_no_live_groups():
                        self.stop_if_idle(timeout=0.0)

    def _frontier_now(self, job: _Job, conn: sqlite3.Connection) -> Optional[int]:
        """The chat's frontier; None once the job's binding is gone or a shutdown/rebind intervened."""
        if self.generation(job.db_path) != job.generation:
            return None
        if job.owner is not None:
            closing = getattr(job.owner, "closing", None)
            if closing is not None and closing.is_set():
                return None
        row = conn.execute(
            "SELECT current_session_id, current_frontier_store_id FROM lcm_lifecycle_state WHERE conversation_id = ?",
            (job.conversation_id,),
        ).fetchone()
        return int(row[1] or 0) if row is not None and str(row[0] or "") == job.session_id else None

    def _current(self, job: _Job, conn: sqlite3.Connection) -> bool:
        """The job's binding and frontier still hold, and no shutdown/rebind intervened."""
        return self._frontier_now(job, conn) == job.frontier

    def _still_fits(self, job: _Job, work: PreparedLeaf | PreparedMerge, conn: sqlite3.Connection) -> bool:
        """#3439: a compaction moved the frontier while ``work`` was being made. It is paid for, so it is kept if it still
        fits: a leaf that starts where the ready leaves end, a merge whose sources all stand and are in no other merge.
        Text, order, model and settings are checked where every prepared leaf and merge is checked, before its use."""
        frontier, kind, reason = self._frontier_now(job, conn), "leaf", ""
        if isinstance(work, PreparedMerge):
            kind = "merge"
        if frontier is None:
            reason = "chat_closed_or_changed"
        elif kind == "merge":
            if work.level == 3:
                reason = "last_resort_text"
            else:
                try:
                    SummaryDAG.validate_condensation_sources(conn, SummaryNode(
                        session_id=job.session_id, depth=work.source_depth + 1, source_ids=list(work.source_ids)), 0)
                except CondensationPublicationRejected as exc:
                    reason = exc.reason
        else:
            chain = self.peek_leaf_chain(job, frontier)
            if work.start_frontier != (chain[-1].covered_end if chain else frontier):
                reason = "compaction_went_past"
                self._passed_over(job.key)
        self._count(f"late_{kind}_{'dropped' if reason else 'kept'}")
        logger.info("LCM background %s preparation ended after a compaction: conversation=%s outcome=%s",
                    kind, job.conversation_id, reason or "kept")
        return not reason

    def _guard(self, job: _Job):
        config = job.config
        window = float(config.background_leaf_prep_window_s)
        if math.isnan(window) or window == math.inf:  # #3443: never pruned and no backoff: prep would stop for good
            window = LCMConfig.background_leaf_prep_window_s
        shape = (
            int(config.background_leaf_prep_max_calls),
            window,
            float(config.summary_spend_backoff_seconds),
        )
        identity = (job.hermes_home, job.db_path)
        if (
            identity not in self._spend_guards
            and len(self._spend_guards) >= _PER_PROCESS
        ):
            now = time.monotonic()
            free = next(  # only a guard with no call in its window and no backoff left goes
                (
                    key
                    for key, (_shape, guard) in self._spend_guards.items()
                    if self._quota_until.get(key, 0) <= now and guard.remaining() >= guard.max_calls
                ),
                None,
            )
            if free is None:
                self._count("prep_guard_full")
                return (
                    None  # every kept guard still carries a spend or backoff obligation
                )
            del self._spend_guards[free]
            self._quota_until.pop(free, None)
        kept = self._spend_guards.get(identity)
        if kept is None or kept[0] != shape:  # a new profile, or its own limits changed
            from .escalation import SummarySpendGuard

            kept = (
                shape,
                SummarySpendGuard(
                    max_calls=shape[0],
                    window_seconds=shape[1],
                    backoff_seconds=shape[2],  # read by the quota stop
                    backoff_on_limit=False,  # #3443: a rate limit, not a breaker
                ),
            )
            self._spend_guards[identity] = kept
        self._spend_guards.move_to_end(identity)
        return kept[1]

    def _calls_kept_for_others(self, guard, key: tuple) -> int:
        """Half of the calls, while another chat of this database ended a turn during the last call window: it can come
        near its trigger within that window, and calls that are spent by then don't come back in time."""
        since = time.monotonic() - guard.window_seconds
        with self._condition:
            others = any(other != key and other[0] == key[0] and at >= since for other, at in self._turn_ends.items())
        return guard.max_calls // 2 if others else 0

    def _gives_way(self, job: _Job) -> bool:
        """To compaction, to a turn on a constrained route, and to runnable chats near their trigger."""
        with self._condition:
            # Looking up the chain in this job can itself discover the second late piece.
            if job.dropped:
                return True
            if self._overtaken.get(job.key, 0) >= _BRAKE_AFTER_PASSES:
                until = self._turn_ends[job.key] + self._pause_seconds(job.key)
                if time.monotonic() < until:
                    job.again_at = until  # The chat may stay quiet past the pause.
                    return True
                self._overtaken.pop(job.key)
            if self._blocked(job) or job.early and any(not other.early for other in self._jobs_due()):
                job.interrupted = True  # only the dispatcher takes it back, so the merges don't begin after interrupted leaves
            return job.interrupted

    def _held_by_spend_guard(self, profile: tuple[str, str], conversation_id: str, guard) -> None:
        """#3443: the job returns because its own guard has no room; it goes on when there is some."""
        now = time.monotonic()
        with self._condition:
            if not self._job_held:
                self._job_held = True
                self.counters["held_by_spend_guard"] += 1
            for key, (at, window) in list(self._held_logged.items()):  # bounded: a stamp lives one window
                if now - at >= window:
                    del self._held_logged[key]
            if profile in self._held_logged:
                return  # one line per window while holding back
            self._held_logged[profile] = (now, guard.window_seconds)
        logger.info(
            "LCM background preparation held by its spend guard: conversation=%s max_calls=%d window_seconds=%g",
            conversation_id, guard.max_calls, guard.window_seconds,
        )

    def _prepare(self, job: _Job) -> None:
        self._job_held = False
        if self.generation(job.db_path) != job.generation:
            return
        quota = self._quota_until.get((job.hermes_home, job.db_path), 0)
        if time.monotonic() < quota:
            job.again_at = quota  # another chat ran into it: this one tries for itself afterwards
            return
        if _single_slot_hold(job):
            return
        if job.db_path != ":memory:" and not Path(job.db_path).is_file():
            return
        uri = Path(job.db_path).resolve().as_uri() + "?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=5.0, check_same_thread=False)
        try:
            job.merges_first = self._merges_go_first(job)
            if job.merges_first:
                self._prepare_merges(job, conn)
            self._prepare_on(job, conn)
            if job.merge_plan and not job.merges_first:
                self._prepare_merges(job, conn)
        finally:
            conn.close()

    def _merges_go_first(self, job: _Job) -> bool:
        """#3439: with a depth target, as soon as the prepared leaves alone take a pass from the threshold to the low water.
        Otherwise leaves use up the calls of a chat with short pauses, and the summaries grow until a pass has to merge."""
        if not job.merge_plan or job.config.depth_target_ratio <= 0:
            return False
        bounds = levels(job.threshold_tokens, job.context_length, job.config.leaf_chunk_tokens)
        freed = sum(leaf.source_tokens - leaf.summary_tokens for leaf in self.peek_leaf_chain(job)
                    if route_matches(leaf, job.config, job.fingerprint))
        return bounds is not None and freed >= job.threshold_tokens - bounds[1]

    def _prepare_merges(self, job: _Job, conn: sqlite3.Connection) -> None:
        from .engine import LeafPrepUnavailable, _condensation_summary_args
        from .escalation import summarize_with_escalation, summary_route_available

        config, profile = job.config, (job.hermes_home, job.db_path)
        for index, group in enumerate(job.merge_plan, 1):
            ids = tuple(node.node_id for node in group)
            digest = merge_source_digest(group)
            signature = (digest, job.fingerprint)
            with self._condition:
                merges = self._merges.get(job.key, {})
                cached = merges.get(ids)
                if cached and cached.source_digest == digest and route_matches(cached, config, job.fingerprint):
                    if self._generations.get(job.db_path, 0) != job.generation:
                        return
                    merges[ids] = merges.pop(ids)
                    self._merge_recency.move_to_end(job.key)
                    continue
                if self._level_three_merges.get(job.key, {}).get(ids) == signature:
                    continue
            if self._gives_way(job):
                return
            if job.foreground_guard.remaining() < _MIN_FOREGROUND_SLOTS:
                self._goes_on_with_calls(job, job.foreground_guard, _MIN_FOREGROUND_SLOTS)
                return
            if (
                not self._current(job, conn)  # includes the generation check
                or time.monotonic() < self._quota_until.get(profile, 0)
                or _single_slot_hold(job)
                or not summary_route_available(config.summary_model, config.summary_fallback_models, job.breaker, prune=False)
            ):
                return
            guard = self._guard(job)
            if guard is None:
                return
            first = job.merges_first and not (job.early and self._calls_kept_for_others(guard, job.key))
            if guard.remaining() <= _calls_kept_for_leaves(guard, first):
                if not guard.allows():
                    self._held_by_spend_guard((job.hermes_home, job.db_path), job.conversation_id, guard)
                self._goes_on_with_calls(job, guard, _calls_kept_for_leaves(guard, first) + 1)
                return
            if job.tries[True, index] >= _TRIES_PER_JOB or not self._call_slot.acquire(blocking=False):
                return
            job.tries[True, index] += 1
            provenance: dict[str, str] = {}
            try:
                summary, level = summarize_with_escalation(
                    **_condensation_summary_args(group, config, None),
                    circuit_breaker=job.breaker, timeout=config.summary_timeout_ms / 1000,
                    spend_guard=_PrepCall(self, guard, job.conversation_id, index, profile, job, sources=len(ids),
                                          first=first),
                    route_key_prefix=ROUTE_KEY_PREFIX, provenance=provenance,
                )
            except LeafPrepUnavailable:
                return
            except Exception:
                self._count("failed")
                logger.debug("LCM background merge preparation summary failed", exc_info=True)
                return
            finally:
                self._call_slot.release()
            summary = with_span(conn, ids, "nodes", summary, config, sum(n.token_count for n in group))
            merge = PreparedMerge(ids, group[0].depth, digest, job.fingerprint, summary, level, provenance.get("model", ""))
            if not self._current(job, conn) and not self._still_fits(job, merge, conn):
                return
            if level == 3:
                with self._condition:
                    if self.generation(job.db_path) != job.generation:
                        return
                    skipped = self._level_three_merges.setdefault(job.key, {})
                    skipped.pop(ids, None)
                    skipped[ids] = signature
                    if len(skipped) > _merges_kept(config):
                        del skipped[next(iter(skipped))]
                    if job.key not in self._merge_recency:
                        self._touch_merge_state_locked(job.key)
                continue
            if self.cache_merge(job.db_path, job.conversation_id, job.generation, merge, _merges_kept(config)):
                self._count("prepared_merges")
                self.save_changed()

    def _prepare_on(self, job: _Job, conn: sqlite3.Connection) -> None:
        from .compaction import _FREE_EXIT_CHUNK_TOKENS, _HIDDEN_LEAF_MAX_TOKENS, select_oldest_leaf_chunk
        from .engine import (
            LeafPrepUnavailable,
            _is_retry_worthy_leaf_summary_error,
            _leaf_target_tokens_for,
            _next_leaf_rescue_chunk_for,
            _primary_summary_route_for,
            _serialize_leaf_input,
            restore_saved_media,
            stamped_rescue_budget,
            summarize_leaf_chunk_with_rescue,
        )
        from .escalation import _summary_model_chain, larger_input_paused_until, summary_route_available
        from .head_copy import is_known_head_copy
        from .summary_stamps import (
            best_row_time,
            carried_stamp_ids,
            leaf_policy_context,
            stamps_from_row_times,
            summary_policy_context,
            tag_user_stamps,
        )

        config = job.config
        if not self._current(job, conn):
            return
        use_origins = origin_tags_enabled(config)
        origins = (
            SenderOrigins(job.db_path, job.conversation_id, platforms=config.summary_sender_platforms)
            if use_origins else None
        )

        def read_rows(columns):
            return select_conversation_range(
                conn, columns, job.session_id, job.conversation_id, job.frontier, job.end_store_id, _SCAN_LIMIT,
            )

        if use_origins:
            try:
                raw = read_rows(_ROW_COLUMNS + ", sender_source, sender_id")
            except Exception as exc:
                warn_summary_annotation("prepared leaf stamps", exc)
                origins = None
                raw = read_rows(_ROW_COLUMNS)
        else:
            raw = read_rows(_ROW_COLUMNS)
        if len(raw) >= _SCAN_LIMIT:
            return  # the newest rows (the fresh tail) were not read
        rows = [row for raw_row in raw if not is_known_head_copy(conn, row := _decode_row(raw_row))]
        recorded_senders = {
            row[0]: row[-1] for row in raw if row[3] == "user" and row[-2]
        } if origins is not None else {}
        following = {  # the next stored row, tail included: what the host could merge a chunk end with
            int(row["store_id"]): rows[index + 1] if index + 1 < len(rows) else None
            for index, row in enumerate(rows)
        }
        # A piece that ends behind one of these rows can cut a row that Hermes joins: from two questions in a row, or from a
        # message that was sent into a turn, which is stored behind the turn's answer, and the row it stood beside.
        # Or it cuts a call from a result that was stored behind the next question: the list has it at its call.
        joined_behind, sent, results, answered = set(), False, {}, {}
        for row in reversed(rows):
            if row["role"] == "tool" and row.get("tool_call_id"):
                results[str(row["tool_call_id"]).strip()] = row["store_id"]
            for call in row.get("tool_calls") or ():  # one that never gets its result holds nothing back
                answered[row["store_id"]] = max(answered.get(row["store_id"], 0), results.pop(_tool_call_id(call), 0))
            after = (following[row["store_id"]] or {}).get("role", "user")
            sent = after != "user" and (sent or row["role"] == after == "assistant")
            if sent or following[row["store_id"]] and row["role"] == after == "user":
                joined_behind.add(row["store_id"])
        # Hermes puts a late result back at its call and joins the answers on either side.
        # With joined questions next, neither host row maps singly to mark the cut between them.
        left = None
        for result, right in zip(rows, rows[1:]):
            if result["role"] != "tool":
                left = result
            elif left and left["role"] == right["role"] == "assistant" and not left.get("tool_calls"):
                joined_behind.add(result["store_id"])
                question = following[right["store_id"]]
                if question and question["role"] == "user" and question["store_id"] in joined_behind:
                    joined_behind.add(right["store_id"])
        open_until, splits_call = 0, set()
        for row in rows:
            open_until = max(open_until, answered.get(row["store_id"], 0))
            if row["store_id"] < open_until:
                splits_call.add(row["store_id"])
        joined_behind.update(splits_call)
        merge_append_bases = _stored_merge_append_bases(rows) if config.summary_input_stamps else {}
        stamp_rows = {row["store_id"]: row for row in rows} if config.summary_input_stamps else {}
        messages = _summary_input(rows, config, job.hermes_home, job.session_id)
        tail = resolve_fresh_tail_boundary(
            messages,
            fresh_tail_count=config.fresh_tail_count,
            fresh_tail_max_tokens=job.fresh_tail_max_tokens,
        )
        rows, messages = rows[: tail.start], messages[: tail.start]
        anchors, rows, messages = self._eligible_prefix(conn, job, rows, messages)
        if not rows:
            return
        stamp_groups, times, budget_stamps = {}, {}, {}
        stored_charges = None
        if config.summary_input_stamps and (not use_origins or origins is not None):
            try:
                # Restoring a saved picture replaces its message dict. Keep the
                # stored-row metadata keyed by position until the chunk is restored.
                stamp_groups = {
                    index: merge_append_source_ids(row["store_id"], merge_append_bases)
                    for index, row in enumerate(rows)
                }
                carried = carried_stamp_ids(conn, list(stamp_rows))
                times = {
                    source_id: best_row_time(stamp_rows[source_id].get("timestamp"),
                                             stamp_rows[source_id].get("observed_at"), carried=source_id in carried)
                    for source_id in {sid for ids in stamp_groups.values() for sid in ids}
                }
                budget_stamps = stamps_from_row_times(stamp_groups, times)
            except Exception as exc:
                warn_summary_annotation("prepared leaf stamps", exc)
            else:
                cost = stamped_leaf_cost(config, budget_stamps, reserve_user_tag=True)
                if not dates_by_default(config):
                    stored_charges = [cost(message, stamp_key=index) for index, message in enumerate(messages)]
        sizing_config = (
            replace(config, summary_input_stamps=False)
            if config.summary_input_stamps and stored_charges is None else config
        )
        chunk_tokens = working_leaf_chunk_tokens(sizing_config, job.context_length)
        bounds = levels(
            job.threshold_tokens, job.context_length, chunk_tokens,
            depth_target_ratio=config.depth_target_ratio if config.threshold_full_sweep_enabled else 0.0,
            start_early=config.background_merge_prep_enabled,
        )
        if bounds is None or job.tokens < bounds[0]:
            return
        need = (
            job.tokens - bounds[1] + chunk_tokens
        )  # D-10: down to L, plus one chunk of lookahead

        hidden = sum(row["store_id"] <= job.hidden_end for row in rows)
        position, freed, published = 0, 0, 0
        # A capped foreground leaf can end inside a refused piece. Prepare just the gap to the saved suffix.
        resume = job.frontier
        if config.background_merge_prep_enabled and config.leaf_chunk_tokens > _FREE_EXIT_CHUNK_TOKENS:
            with self._condition:
                resume = min((leaf.start_frontier for leaf in self._cache.get(job.key, ())), default=job.frontier)
        chain = [] if resume > job.frontier else self.ready_chain(job.db_path, job.conversation_id, job.frontier)
        for index, leaf in enumerate(chain):
            covered = [
                int(row["store_id"])
                for row in rows[position : position + len(leaf.covered_store_ids)]
            ]
            current = coverage_digest(
                (row["store_id"], row.get("content"), row.get("tool_calls"))
                for row in rows[position : position + len(covered)]
            )
            if (
                tuple(covered) != leaf.covered_store_ids
                or current != leaf.coverage_digest
                or not route_matches(leaf, job.config, job.fingerprint)
            ):
                with self._condition:
                    self.counters["wasted"] += len(chain) - index
                    self._remove_locked(job.key, chain[index:], None)
                chain = chain[:index]
                break
            if position < hidden:
                if position + len(covered) > hidden or leaf.covered_end in splits_call:
                    self.reject(*job.key, chain[index:], "host_unit_split")
                    chain = chain[:index]
                    break
                if not job.publisher(leaf, rows[position:position + len(covered)]):
                    return
                published += 1
            else:
                freed += leaf.source_tokens - leaf.summary_tokens
            position += len(covered)
        guard = self._guard(job)
        if guard is None:
            return

        restored: set[int] = set()
        unavailable = len(messages)  # the first message whose saved file cannot be read; maybe behind the chosen leaf
        saved_tools: dict[int, str | None] = {}  # keep only the preview text for retries

        def saved_key(index: int) -> tuple | None:
            message, content = messages[index], messages[index].get("content")
            if index in restored or not isinstance(content, str) or not _is_standalone_externalized_placeholder(content):
                return None
            return (job.db_path, job.session_id, message.get("role"), message.get("tool_call_id"), content,
                    tokens.image_token_cost(), tokens._encoder_generation)

        def restore(index: int) -> None:
            nonlocal unavailable
            if index in restored or index >= unavailable:
                return
            try:
                messages[index] = restore_saved_media(
                    messages[index], config=config, hermes_home=job.hermes_home,
                    session_id=job.session_id, saved_tool_payloads=saved_tools,
                )
                restored.add(index)
            except LeafPrepUnavailable:
                unavailable = index
                self._saved_sizes.pop(saved_key(index), None)
                self._preview_sizes.pop(saved_key(index), None)

        def cached_size(index: int) -> int:
            return count_message_tokens(messages[index]) + self._saved_sizes.get(saved_key(index), 0)

        def size(index: int) -> int:
            """Count restored messages as the turn does and tool text as its placeholder.
            A saved file is opened once for this, over all jobs."""
            key = saved_key(index)
            stored = count_message_tokens(messages[index]) if key else 0
            if key in self._saved_sizes:
                return stored + self._saved_sizes[key]
            restore(index)
            count = count_message_tokens(messages[index])
            if key and index in restored:
                if len(self._saved_sizes) >= 4096:
                    self._saved_sizes.clear()
                    self._preview_sizes.clear()
                self._saved_sizes[key] = count - stored
                self._preview_sizes[key] = preview_size(index)
            return count

        def preview_size(index: int) -> int:
            """What the summary reads of a tool text in a file; opens no file."""
            if key := saved_key(index):
                return self._preview_sizes.get(key, 0)
            return count_tokens(saved_tools.get(id(messages[index])) or "")

        def starts_next_merge(previous, next_row):
            return next_row is not None and merge_append_bases.get(next_row["store_id"]) == previous["store_id"]

        def unit_end(end: int, *, keep_merge_pair: bool = True) -> bool:
            previous = rows[end - 1]
            next_row = following.get(previous["store_id"])
            if keep_merge_pair and starts_next_merge(previous, next_row):
                return False
            if job.whole_turns and next_row is not None and next_row["role"] not in ("user", "system"):
                return False
            return host_unit_boundary(previous, next_row)

        def measure(index: int, *, cached: bool = False) -> int:
            base = cached_size(index) if cached else size(index)
            if stored_charges is None:
                return base
            return cost(messages[index], stamp_key=index, base_tokens=base)

        def boundary(end: int) -> bool:
            return unit_end(end) and rows[end - 1]["store_id"] not in joined_behind

        def chunk_end(measure) -> int:
            nonlocal extended_budget, least, fallback, route
            extended_budget = None
            minimum = limit = chunk_tokens
            if stored_charges is not None:
                minimum = limit = working_leaf_chunk_tokens(config, job.context_length)
                if not config.threshold_full_sweep_enabled:
                    context_cap = int(job.context_length * 0.4) if job.context_length >= 50_000 else None
                    limit = stamped_static_leaf_ceiling(config, context_cap)
            minimum, limit = min(minimum, piece_limit), min(limit, piece_limit)
            # #1409: previews over an eighth of the input take the room of messages, so it grows no larger than for a chunk
            # of text. The chunk then ends at the last boundary before that, or the first one after it, with twice the
            # summary we ask for in front, which must be shorter. Without such a boundary it ends as if there were none.
            least = 2 * max(config.l3_truncate_tokens, _leaf_target_tokens_for(config, minimum))
            used, over, good, end, sums = 0, -(config.leaf_chunk_tokens // 8), position, position, [0]
            while end < len(messages):
                used += measure(end)
                over += preview_size(end)
                full = over > 0 and used + over > min(chunk_tokens, config.leaf_chunk_tokens)
                # Even a short gap is worth closing when it unlocks the saved pieces behind it.
                if rows[end]["store_id"] == resume and used <= limit and boundary(end + 1):
                    return end + 1
                if least <= used <= limit and not (full and good > position) and boundary(end + 1):
                    good = end + 1
                if full and good > position:
                    return good
                sums.append(used)
                if used > limit and end > position:
                    break
                end += 1
                if used >= limit:
                    break
            if used < minimum:
                # Pictures can fill the host window before a whole leaf clears the fresh tail.
                # Take a complete group near the trigger, keeping the same minimum useful saving.
                if (config.background_merge_prep_enabled and minimum > _FREE_EXIT_CHUNK_TOKENS
                        and not job.early and good > position and sums[good - position] >= minimum // 3
                        and any(tokens.split_image_parts(m.get("content"))[1] for m in messages[position:good])):
                    return good
                return position
            safe_end = position + tool_group_safe_end(messages[position:], end - position)
            whole = next((at for at in range(safe_end, position, -1) if boundary(at)), position)
            if 2 * sums[min(whole - position, len(sums) - 1)] >= minimum:  # not a call for a few words
                return whole

            # #3405: only reconsider the fallback. A shorter safe prefix can still support the summary.
            if sums[whole - position] >= least:
                return whole

            # Look through the first row that didn't fit (already in sums), up to #3081's
            # larger input limit. Beyond it keep the old cut so the next piece can still start.
            fallback = leaf_host_unit_end(position, safe_end, len(rows), unit_end) or position
            route = _primary_summary_route_for(config, job.breaker)
            if (not (rates := job.leaf_paces.get(route)) or start_key in self._extended or guard.remaining() <= kept + 1
                    or larger_input_paused_until.get(route, 0) > time.monotonic()):
                return fallback
            # Split off a viable prefix only if the following group alone overfills the preview share.
            # Previews already in the prefix are no reason to stop before a long stretch of text.
            if over > 0 and fallback == whole and sums[whole - position] >= least // 2:
                if over > sum(preview_size(i) for i in range(position, whole)):
                    return fallback
            cap = int(job.context_length * 0.4)
            if stored_charges is not None:
                cap = stamped_leaf_transcript_cap(config, cap)
            cap = min(cap, _HIDDEN_LEAF_MAX_TOKENS, config.leaf_chunk_tokens * 10 // 3)
            at = position + len(sums) - 1
            while used <= min(cap, piece_limit) and used * max(rates) <= 0.8 * config.summary_timeout_ms / 1000:
                if used >= least and boundary(at):
                    if at != fallback:
                        extended_budget = used
                    return at
                if at == len(messages):
                    break
                used += measure(at)
                at += 1
            return fallback

        least, extended_budget, fallback, route = 0, None, 0, None
        starts_early = bounds[0] < job.threshold_tokens - 0.15 * job.context_length
        while position < hidden or (freed < need and position < len(rows)
                                    and len(chain) - published < self._leaf_limit(job.key, starts_early)):
            if self._gives_way(job):
                return
            if _is_stored_preserved_context(rows[position]):
                return  # the foreground decides whether to exclude or cover a preserved row at the head
            # D-6: skip while the live route is open, the foreground guard is short or the own guard is spent
            if not summary_route_available(
                config.summary_model,
                config.summary_fallback_models,
                job.breaker,
                prune=False,  # a read of the live breaker, never a write
            ):
                return
            if job.foreground_guard.remaining() < _MIN_FOREGROUND_SLOTS:
                self._goes_on_with_calls(job, job.foreground_guard, _MIN_FOREGROUND_SLOTS)
                return
            # Recheck between leaves: the previous one may have supplied the first pace or a smaller limit.
            models = _summary_model_chain(config.summary_model, config.summary_fallback_models)
            model = next((m for m in models if job.breaker.allows(ROUTE_KEY_PREFIX + m, prune=False)), models[0])
            pace = max(job.leaf_paces.get(model) or [0])
            piece_limit = self._piece_limits.get((job.route_identity, model), math.inf)
            if pace:
                piece_limit = min(piece_limit, int(0.8 * config.summary_timeout_ms / 1000 / pace))
            if piece_limit <= 0:
                return
            kept = self._calls_kept_for_others(guard, job.key) if job.early else 0
            start_key = (job.key, job.generation, rows[position]["store_id"])
            if guard.remaining() <= kept:  # what is kept is for the chats that come close to their trigger
                if chunk_end(lambda index: measure(index, cached=True)) > position:  # opens no file
                    if not guard.allows():
                        self._held_by_spend_guard((job.hermes_home, job.db_path), job.conversation_id, guard)
                    self._goes_on_with_calls(job, guard, kept + 1)
                return
            # Published leaves leave the chain when this job resumes. Only the log uses their ordinal.
            first_id = rows[position]["store_id"]
            if job.tries[False, first_id] >= _TRIES_PER_JOB or not self._call_slot.acquire(
                blocking=False
            ):  # D-7: one worker model call per process
                return
            job.tries[False, first_id] += 1
            date_audits: list[DateAudit] = []
            try:
                if self.generation(job.db_path) != job.generation:
                    return
                end = chunk_end(measure)
                if position < hidden:
                    if extended_budget is not None and end > hidden:
                        end, extended_budget = fallback, None  # a longer piece never crosses the cut
                    if end == position or end >= hidden:
                        # A cut can split a host turn. Pay only for the last complete prefix before it.
                        end = next((i for i in range(hidden, position, -1) if boundary(i)), position)
                if extended_budget is not None:
                    self._extended[start_key] = None
                    if len(self._extended) > _LEAVES_PER_PROCESS:
                        self._extended.popitem(last=False)
                    if end > unavailable:  # known to be gone: open only what the ordinary piece needs
                        end, extended_budget = fallback, None
                if end == position or end > unavailable:
                    return
                if position < hidden and rows[end - 1]["store_id"] in splits_call:
                    return  # The complete group still does not fit. Do not pay again for an unusable piece.
                for index in range(position, end):
                    restore(index)
                if end > unavailable and extended_budget is not None:
                    end, extended_budget = fallback, None
                if end > unavailable:
                    return
                chunk = messages[position:end]
                if piece_limit < math.inf and count_messages_tokens(chunk) > piece_limit:
                    return  # neither a hidden prefix nor an indivisible host unit can override a learned limit
                has_annotations = not config.summary_input_stamps or bool(budget_stamps)
                policy_context = (
                    summary_policy_context(config, merge=False) if has_annotations and (not use_origins or origins) else ""
                )
                stamps = {}
                source_groups = {}
                if policy_context:
                    try:
                        source_groups = {id(messages[index]): stamp_groups[index] for index in range(position, end)}
                        stamps = {id(messages[index]): budget_stamps[index] for index in range(position, end)}
                        if origins is not None:
                            groups = {id(message): source_groups[id(message)] for message in chunk
                                      if message.get("role") == "user"}
                            stamps = tag_user_stamps(stamps, groups, recorded_senders, set(), conn, origins)
                            policy_context = leaf_policy_context(policy_context, stamps)
                    except LeafPrepUnavailable:
                        raise
                    except Exception as exc:
                        warn_summary_annotation("prepared leaf stamps", exc)
                        stamps = {}
                        policy_context = ""
                charges = (
                    {id(messages[index]): cost(messages[index], stamp_key=index) for index in range(position, end)}
                    if stored_charges is not None else None
                )
                rescue_cost = (lambda row: charges[id(row)]) if charges is not None else None
                stamped_rescue = rescue_cost is not None or (dates_by_default(config) and bool(stamps))

                def next_rescue_chunk(batch, tokens, final=False):
                    smaller = _next_leaf_rescue_chunk_for(
                        config, select_oldest_leaf_chunk, batch, tokens, final=final,
                        **({"boundary": lambda _batch, end: unit_end(position + end)} if rescue_cost is not None else {}),
                    )
                    if start_key in self._extended:
                        return smaller  # after an extension, keep the ordinary rescue cuts too
                    # The smaller budget is fixed. Keep the original retry if no usable prefix fits.
                    stop = next((i for i in range(len(smaller), 0, -1) if boundary(position + i)), 0)
                    prefix = smaller[:stop]
                    return prefix if sum(map(rescue_cost or count_message_tokens, prefix)) >= least else smaller

                def serialize(batch, budget_tokens=None, previews=True, plain=False):
                    if piece_limit < (budget_tokens or config.leaf_chunk_tokens):
                        budget_tokens = piece_limit
                    saved, budget = {}, budget_tokens or config.leaf_chunk_tokens
                    if saved_tools:
                        text = count_messages_tokens(batch) if rescue_cost is None else sum(map(rescue_cost, batch))
                        room = budget // 8 + (max(0, min(budget, chunk_tokens) - text) if previews else 0)  # less after a refusal
                        saved = {"saved_tool_payloads": share_previews(saved_tools, map(id, batch), room),
                                 "saved_preview_tokens": room}
                    return _serialize_leaf_input(
                        batch,
                        config=config,
                        hermes_home=job.hermes_home,
                        session_id=job.session_id,
                        externalize_write=False,
                        budget_tokens=budget_tokens,
                        **({"previews": False} if not previews else {}),
                        **saved,
                        **({"stamps": [stamps.get(id(message)) for message in batch]} if stamps and not plain else {}),
                    )

                def label_cap():
                    # A size refusal can lower the model's limit before the very next attempt.
                    limit = min(piece_limit, self._piece_limits.get((job.route_identity, model), math.inf))
                    return leaf_label_cap(job.context_length, limit if math.isfinite(limit) else None)

                with stamped_rescue_budget(config, stamps, cost=rescue_cost):
                    result = summarize_leaf_chunk_with_rescue(
                        chunk,
                        config=config,
                        focus_topic=None,
                        circuit_breaker=job.breaker,
                        spend_guard=_PrepCall(self, guard, job.conversation_id, len(chain) + 1, (job.hermes_home, job.db_path),
                                              job, kept=kept, first_id=first_id),
                        serialize=serialize,
                        leaf_paces=job.leaf_paces,
                        **({"label_cap": label_cap}
                           if dates_by_default(config) and stamps else {}),
                        **({"hidden_summary_budget": max(config.leaf_chunk_tokens, extended_budget),
                            "hidden_summary_route": route, "prepared_fallback": fallback - position}
                           if extended_budget is not None else {}),
                        leaf_target_tokens=lambda tokens: _leaf_target_tokens_for(
                            config, tokens
                        ),
                        next_rescue_chunk=next_rescue_chunk,
                        primary_route=lambda: _primary_summary_route_for(
                            config, job.breaker
                        ),
                        retry_worthy=_is_retry_worthy_leaf_summary_error,
                        route_key_prefix=ROUTE_KEY_PREFIX,
                        **({"policy_context": policy_context} if policy_context else {}),
                        **({"date_audit_out": date_audits} if getattr(config, "summary_prompt_version", 1) == 5 else {}),
                        **({"starts_with_merge_pair": lambda _batch: starts_next_merge(rows[position], rows[position + 1])}
                           if stamped_rescue and position + 1 < end else {}),
                    )
            except LeafPrepUnavailable:
                if extended_budget is not None and not job.again_at:  # set by a quota stop: ask nothing more now
                    continue  # the longer piece holds something unusable: the ordinary one at once
                return
            except Exception:
                self._count("failed")
                logger.debug(
                    "LCM background leaf preparation summary failed", exc_info=True
                )
                return
            finally:
                self._call_slot.release()
            if result.level == 3 and not result.level_3_verbatim:
                return  # a truncation is never prepared; the foreground decides about level 3 (#652)
            covered_rows = rows[position : position + len(result.chunk)]
            # The stamped rescue can split a leading merge-append pair after a size refusal.
            # Its prefix must still end at a host boundary before it can be promoted.
            if not unit_end(
                position + len(covered_rows), keep_merge_pair=not stamped_rescue,
            ):
                return  # a rescue prefix that ends inside a host unit could never be promoted
            start = chain[-1].covered_end if chain else job.frontier
            user_origins = user_origin_snapshot(source_groups, {
                id(message): stamp[3] for message in result.chunk
                if len(stamp := stamps.get(id(message), ())) == 4
            }) if origins is not None else ()
            annotations = {}
            if config.summary_input_stamps or date_audits:
                stamp_times = None
                if stamps:
                    stamped_ids = {source_id for message in result.chunk for source_id in source_groups[id(message)]}
                    stamp_times = tuple((source_id, *times[source_id]) for source_id in sorted(stamped_ids))
                annotations = {
                    "date_audit": date_audits[0] if date_audits else None,
                    "user_origins": user_origins,
                    "stamp_times": stamp_times,
                }
            leaf_type = _AnnotatedPreparedLeaf if annotations else PreparedLeaf
            ids = tuple(int(row["store_id"]) for row in covered_rows)
            summary = with_span(conn, ids, "messages", result.summary, config, result.source_tokens)
            leaf = leaf_type(
                session_id=job.session_id,
                conversation_id=job.conversation_id,
                start_frontier=start,
                covered_store_ids=ids,
                excluded_store_ids=() if chain else anchors,
                coverage_digest=coverage_digest(
                    (row["store_id"], row.get("content"), row.get("tool_calls")) for row in covered_rows
                ),
                route_fingerprint=job.fingerprint,
                summary=summary,
                level=result.level,
                model=result.model,
                source_tokens=result.source_tokens,
                summary_tokens=count_tokens(summary),
                **annotations,
            )
            late = not self._current(job, conn)  # D-9: the binding or frontier moved while the call ran
            if late and not self._still_fits(job, leaf, conn):
                return
            if not self._cache_leaf(job, leaf):
                return
            self.save_changed()
            if late:
                return  # this job's picture of the chat is old; the next turn's job goes on behind the leaf
            if position < hidden and (leaf.covered_end > job.hidden_end or not job.publisher(leaf, covered_rows)):
                return
            if leaf.covered_end == resume:
                return  # Publish a hidden gap before stopping at the pieces already prepared.
            for message in result.chunk:
                saved_tools.pop(id(message), None)
            chain.append(leaf)
            if position < hidden:
                published += 1
            else:
                freed += leaf.source_tokens - leaf.summary_tokens
            position += len(covered_rows)

    def _eligible_prefix(self, conn, job: _Job, rows, messages):
        """Return leading system IDs and candidate rows up to the first unsupported row.

        Preserved context stays eligible here. The worker checks for it at each leaf start.
        """
        if not rows:
            return (), rows, messages
        ids = [int(row["store_id"]) for row in rows]
        covered = {
            int(row[0])
            for row in conn.execute(
                "SELECT DISTINCT source.value FROM summary_nodes AS node, json_each(node.source_ids) AS source "
                "WHERE node.source_type = 'messages' AND source.value IN (SELECT value FROM json_each(?))",
                (json.dumps(ids),),
            ).fetchall()
        }
        foreign = conn.execute(
            "SELECT MIN(store_id) FROM messages WHERE store_id > ? AND store_id <= ? AND session_id != ? "
            "AND conversation_id = ? AND session_id NOT GLOB ?",
            (job.frontier, ids[-1], job.session_id, job.conversation_id, SIDECAR_SESSION_PREFIX + "*"),
        ).fetchone()
        foreign_id = int(foreign[0]) if foreign and foreign[0] is not None else None
        lead = 0  # a stored system prompt right above the frontier is the host's anchor: excluded, as there
        while lead < len(rows) and rows[lead].get("role") == "system":
            lead += 1
        end = lead
        for row in rows[lead:]:
            store_id = int(row["store_id"])
            if (
                row.get("role") == "system"
                or store_id in covered
                or (foreign_id is not None and store_id > foreign_id)
                or excluded_from_summary_input(
                    row, job.session_id, job.dependent_records
                )
            ):
                break
            end += 1
        return tuple(ids[:lead]), rows[lead:end], messages[lead:end]

    def _cache_leaf(self, job: _Job, leaf: PreparedLeaf) -> bool:
        with self._condition:
            if self._generations.get(job.db_path, 0) != job.generation:
                return False
            leaves = self._cache.setdefault(job.key, [])
            leaves.append(leaf)
            self._cache.move_to_end(job.key)
            self._changed[job.key] = True
            self.counters["prepared"] += 1
            self._make_room_locked(job.key)
            return True

    def _make_room_locked(self, key: tuple) -> None:
        """Too many leaves for the process: the oldest chats leave the memory, not their files, and read them again at their
        next turn or compaction. Not a chat whose coming, waiting or running job counts on what is there, nor one whose file is
        behind the memory; but if nobody else can go and its file can't be written, it is lost."""
        busy = {key, *self._expected, *self._jobs, *([self._job.key] if self._job else [])}
        while sum(len(cached) for cached in self._cache.values()) > _LEAVES_PER_PROCESS:
            free = [chat for chat in self._cache if chat not in busy]
            oldest = next((chat for chat in free if chat not in self._changed), None) or next(
                (chat for chat in free if chat in self._unsaved), None)
            if oldest is None:
                break
            self.counters["rejected_stale_evicted"] += len(self._cache.pop(oldest))
            if oldest in self._merge_recency:
                self._drop_merge_state_locked(oldest)
            if oldest in self._unsaved:
                del self._unsaved[oldest]
                self._changed.pop(oldest, None)  # its old file is not read again: it holds what was used or refused
            else:
                self._restored.discard(oldest)


@dataclass
class _PrepCall:
    state: _LeafPrep
    guard: Any
    conversation_id: str
    leaf: int
    profile: tuple[str, str]
    job: _Job
    sources: int = 0  # positive for a merge group
    first: bool = False  # a merge that goes before further leaves
    kept: int = 0  # calls that an early leaf leaves to other chats, also on its second and third try
    asked: bool = False  # this try has made a call
    during_turn: bool = False
    first_id: int = 0  # leaf retries follow the first store ID; merges keep their group number

    def try_record_call(self):
        from .engine import LeafPrepUnavailable

        job = self.job
        if job.end_store_id is not None:
            job.config._preparation_hosted = job.config.preparation_during_turn(job.hermes_home)
        with self.state._condition:
            if job.dropped or self.state._blocked(job):
                job.interrupted = True
                job.tries[self.sources > 0, self.leaf if self.sources else self.first_id] -= not self.asked
                raise LeafPrepUnavailable("foreground turn in flight")
            reserve = _calls_kept_for_leaves(self.guard, self.first) if self.sources else self.kept
            if self.guard.remaining() > reserve and self.guard.try_record_call():
                self.during_turn = bool(self.state._turns)
                self.asked, self.state._called[job.key] = True, time.monotonic()
                self.state._called.move_to_end(job.key)
                if len(self.state._called) > _PER_PROCESS:
                    self.state._called.popitem(last=False)
                return True
            self.state._goes_on_with_calls(job, self.guard, self.guard.max_calls)  # it begins again with all calls free
        if self.guard.allows():
            raise LeafPrepUnavailable("the remaining background calls are kept for others")
        # #3443: a later attempt of an admitted call found no room: a hold, not a level-3 truncation
        self.state._held_by_spend_guard(self.profile, self.conversation_id, self.guard)
        raise LeafPrepUnavailable("background preparation spend guard full")

    def wrap_attempt(self, invoke, source_tokens, accepts_result):
        from .engine import LeafPrepUnavailable

        def attempt(prompt, max_tokens, **kwargs):
            result = invoke(prompt, max_tokens, **kwargs)
            quota_stop = not result.text and is_summary_quota_error(result.error)
            accepted = result.text and (accepts_result is None or accepts_result(result.text))
            kind, ordinal, size_field = ("merge", "group", "sources") if self.sources else ("leaf", "leaf", "input_tokens")
            logger.info(
                "LCM background %s preparation call: conversation=%s %s=%d %s=%d "
                "source_tokens=%d summary_tokens=%d seconds=%.3f outcome=%s",
                kind, self.conversation_id, ordinal, self.leaf, size_field, self.sources or count_tokens(prompt), source_tokens or 0,
                count_tokens(result.text or ""), time.monotonic() - result.timing.started,
                "quota_stop" if quota_stop else "accepted" if accepted else "failed",
            )
            if not self.sources and result.error and source_tokens and not quota_stop:
                from .compaction import _FREE_EXIT_CHUNK_TOKENS

                model = kwargs["model"]
                key = self.job.route_identity, model
                limits = self.state._piece_limits
                refused = is_summary_context_length_error(result.error)
                # A refusal of optional labels says nothing about the limit for plain pieces.
                if refused and dates_by_default(self.job.config) and isinstance(prompt, StampedLeafText):
                    return result
                error = str(result.error).lower()
                timeout = isinstance(result.error, TimeoutError) or "timed out" in error or "timeout" in error
                if refused or (timeout and not self.job.leaf_paces.get(model)
                               and source_tokens > _FREE_EXIT_CHUNK_TOKENS):
                    # Keep the existing size rescue. A cold timeout instead gets one smaller piece next time.
                    smaller = source_tokens * 3 // 4 if refused else max(_FREE_EXIT_CHUNK_TOKENS, source_tokens // 2)
                    limits[key] = min(limits.get(key, smaller), smaller)
                    if len(limits) > _PER_PROCESS:
                        limits.popitem(last=False)
                    if not refused:
                        self.job.breaker.record_failure(ROUTE_KEY_PREFIX + model)
                        raise LeafPrepUnavailable("prepare a smaller leaf next turn")
            if quota_stop:
                with self.state._condition:
                    if self.job.end_store_id is not None and (self.during_turn or self.state._turns):
                        routes = self.state._idle_only
                        routes[self.job.db_path, self.job.config._preparation_route] = None
                        if len(routes) > _PER_PROCESS:
                            routes.popitem(last=False)
                backoff = max(0.0, self.guard.backoff_seconds)
                self.state._quota_until[self.profile] = self.job.again_at = time.monotonic() + backoff  # as the other chats' jobs
                logger.warning(
                    "LCM background %s preparation quota stop: conversation=%s %s=%d backoff_seconds=%g",
                    kind, self.conversation_id, ordinal, self.leaf, backoff,
                )
                raise LeafPrepUnavailable("background preparation quota stop")
            return result
        return attempt


_LEAF_PREP = _LeafPrep()


def oldest_of_their_depth(merge: PreparedMerge, frontier) -> bool:
    """#3439: the prompt shows summaries in the order in which they were stored, so a merge must not overtake an older group."""
    same = [node.node_id for node in frontier if node.depth == merge.source_depth and not is_cover_note(node.summary)]
    return tuple(same[:len(merge.source_ids)]) == merge.source_ids


def _merges_kept(config) -> int:
    """#3439: a pass can use 16 leaves, and every three of them need a merge. With a depth target it makes none itself."""
    return _MERGES_WITH_DEPTH_TARGET if config.depth_target_ratio > 0 else _MERGES_PER_CONVERSATION


def _calls_kept_for_leaves(guard, first: bool = False) -> int:
    # Keep at least one slot even when a one-call window rounds half down to zero.
    return 0 if first else max(1, guard.max_calls // 2)


def note_refused_piece(leaf, new_leaf_helps: bool) -> None:
    """#3439: this thread's pass refused a prepared leaf; does the list go on behind it once a new leaf covers its rows?"""
    _LEAF_PREP._pass.refused = (leaf.start_frontier, leaf.covered_store_ids[-1]) if new_leaf_helps else None


def refused_piece_ahead(frontier) -> Optional[int]:
    """The last row of the prepared leaf that this thread's pass refused at ``frontier``."""
    start, end = getattr(_LEAF_PREP._pass, "refused", None) or (None, None)
    return end if start is not None and start == frontier else None


class compress_in_flight:
    """Marks a foreground ``compress()`` pass even if only another profile prepares,
    and settles at its end whether it used or refused the prepared leaves (``settle_pass``).

    A context manager rather than a decorator: ``compress`` keeps its own code object and frame, which the
    recorder watches and walks for ``self``."""

    __slots__ = ("_on", "_outer")

    def __init__(self, config):
        self._on = bool(getattr(config, "background_leaf_prep_enabled", False))

    def __enter__(self):
        with _LEAF_PREP._condition:
            _LEAF_PREP._compressing += 1
        if self._on:
            self._outer = getattr(_LEAF_PREP._pass, "used", None)  # compress() may run inside a pass on this thread
            _LEAF_PREP._pass.used, _LEAF_PREP._pass.refused = {}, None
        return self

    def __exit__(self, *_exc):
        with _LEAF_PREP._condition:
            _LEAF_PREP._compressing -= 1
            _LEAF_PREP._condition.notify_all()
            if self._on:
                # still under the lock, so before a waiting job goes on: its next leaf already follows the brake
                used, _LEAF_PREP._pass.used = _LEAF_PREP._pass.used, self._outer
                _LEAF_PREP.settle_pass(used)
        if self._on:
            _LEAF_PREP.save_changed()
        return False


def _plan_merges(engine, job: _Job) -> tuple[tuple[_MergeSource, ...], ...]:
    working = engine._summary_frontier_nodes()
    target = engine._summary_sweep_target_tokens()
    with _LEAF_PREP._condition:
        leaves = _LEAF_PREP.peek_leaf_chain(job)
        inputs = (
            tuple((node.node_id, node.token_count) for node in working),
            tuple((leaf.start_frontier, leaf.covered_end) for leaf in leaves),
            target,
        )
        remembered = _LEAF_PREP._merge_plans.get(job.key)
        if remembered is not None:
            _LEAF_PREP._merge_recency.move_to_end(job.key)
            if remembered[0] == inputs:
                return remembered[1]
    working.extend(
        SummaryNode(summary=leaf.summary, token_count=leaf.summary_tokens,
                    expand_hint=engine._extract_expand_hint(leaf.summary))
        for leaf in leaves
    )
    projected = sum(node.token_count for node in working)
    plan = []
    while projected > target and len(plan) < _merges_kept(engine._config):
        group = engine._select_sweep_condensation_group(working)
        if group and any(node.node_id == 0 for node in group):  # simulated nodes have no durable ID
            # #3439: with a depth target the pass leaves due merges to the worker, so a group that has to wait for a
            # leaf doesn't hold up the stored summaries behind it, deeper ones included. Only a full group is made of those.
            stored = [node for node in working if node.node_id] if engine._config.depth_target_ratio > 0 else []
            group = engine._select_sweep_condensation_group(stored)
            if len(group) < max(2, engine._config.condensation_fanin):
                break
        if not group:
            break
        plan.append(tuple(_MergeSource(node.node_id, node.depth, node.summary, node.token_count) for node in group))
        source_tokens = sum(node.token_count for node in group)
        estimate = max(1000, int(0.40 * source_tokens))
        ids = {node.node_id for node in group}
        working = [node for node in working if node.node_id not in ids]
        working.append(SummaryNode(depth=group[0].depth + 1, summary=group[0].summary,
                                   token_count=estimate, expand_hint=group[0].expand_hint))
        projected -= source_tokens - estimate
    result = tuple(plan)
    with _LEAF_PREP._condition:
        if _LEAF_PREP.generation(job.db_path) == job.generation:
            _LEAF_PREP._merge_plans[job.key] = (inputs, result)
            _LEAF_PREP._touch_merge_state_locked(job.key)
    return result


def enqueue_after_turn(engine, history) -> bool:
    """Turn thread, after a successful ingest: capture the snapshot and enqueue one job (D-1, D-11)."""
    if (
        engine._bypasses_lcm_context_management()
        or not engine._session_id
        or not engine._conversation_id
        or getattr(engine, "_consecutive_ingest_failures", 0)
    ):
        return False
    if engine._compiled_ignore_message_patterns:
        return False  # ignored rows need exclusion proofs and dependent-reply handling: foreground only
    threshold, window = (
        int(engine.threshold_tokens or 0),
        int(engine.context_length or 0),
    )
    tokens = int(engine.last_prompt_tokens or 0)
    if threshold <= 0 or window <= 0:
        return False
    bounds = levels(
        threshold, window, engine._config.leaf_chunk_tokens, start_early=engine._config.background_merge_prep_enabled,
        depth_target_ratio=engine._config.depth_target_ratio if engine._config.threshold_full_sweep_enabled else 0.0)
    key = str(engine._store.db_path), engine._conversation_id
    if hasattr(engine._config, "_preparation_hosted"):
        engine._config._preparation_chat = engine.provider, engine.model, engine.base_url
        engine._config._preparation_hosted = engine._config.preparation_during_turn(engine._hermes_home)
    if getattr(engine._config, "_preparation_hosted", False):
        _LEAF_PREP.turn_started(key)  # count the turn before resetting the clock for this chat
    _LEAF_PREP.turn_ended(key)
    if tokens < (bounds[0] if bounds else threshold - 0.15 * window):
        return False  # below P: nothing to prepare yet
    with _LEAF_PREP.expects_a_job((str(engine._store.db_path), engine._conversation_id)):
        # the file is looked for here too, for a host that sent no session start
        return restore(engine) and _enqueue(engine, history, tokens, threshold, window)


def _enqueue(engine, history, tokens: int, threshold: int, window: int) -> bool:
    state = engine._lifecycle.get_by_conversation(engine._conversation_id)
    if (
        state is None
        or str(getattr(state, "current_session_id", "") or "") != engine._session_id
    ):
        return False
    db_path = str(engine._store.db_path)
    if db_path != ":memory:" and not Path(db_path).is_file():
        return False
    config = copy.copy(engine._config)
    raw_owner = getattr(engine, "_unload_group", None)
    owner = raw_owner if getattr(raw_owner, "_is_lcm_unload_group", False) is True else None
    if owner is not None and owner.closing.is_set():
        from .engine_registry import has_live_plugin_registration
        if (
            getattr(engine, "_built_during_unload", False) or owner.unloaded.is_set()
        ) and has_live_plugin_registration(str(engine._hermes_home or "")):
            owner = None
    estimates, fingerprint = engine._estimates_of_this_route(), route_fingerprint(config)
    job = _Job(
        db_path=db_path,
        hermes_home=str(engine._hermes_home or ""),
        session_id=engine._session_id,
        conversation_id=engine._conversation_id,
        frontier=int(getattr(state, "current_frontier_store_id", 0) or 0),
        generation=_LEAF_PREP.generation(db_path),
        config=config,
        fingerprint=fingerprint,
        tokens=tokens,
        threshold_tokens=threshold,
        context_length=window,
        fresh_tail_max_tokens=int(engine._effective_fresh_tail_max_tokens()),
        breaker=engine._summary_circuit_breaker,
        foreground_guard=engine._summary_spend_guard,
        # A chat that never waits learns only from preparation. Share just the leaf rates, never the turn budget.
        leaf_paces=estimates.leaf_seconds_per_token,
        route_identity=(estimates.route, fingerprint, config.summary_timeout_ms),
        end_store_id=engine._store.max_store_id() if getattr(config, "_preparation_hosted", False) else None,
        context=contextvars.copy_context(),
        dependent_records=tuple(
            engine._load_generated_ignored_dependent_reply_records()
        ),
        owner=owner,
        whole_turns=getattr(engine, "_client_chat", None) == engine._session_id,
    )
    job.early = tokens < threshold - 0.15 * window
    cut = getattr(engine, "_prep_cut", None)
    if cut and cut[1] > job.frontier and cut[0] == engine._emission_binding():
        # A failed match is not evidence of absence. Account for the whole retained view, including late results.
        live = [m for m in history if m.get("role") != "system" and not engine._is_verified_replay_scaffold_message(m)]
        # The worker declines a full page. Bound the mapper's session and carried rows before opening payloads.
        start = int(engine._last_compacted_store_id or 0)
        ranges = engine._load_compression_carry_ranges()
        room = _SCAN_LIMIT - sum(max(0, end - max(start, first)) for _, first, end in ranges)
        full = room <= 0 or engine._store.connection.execute(
            "SELECT 1 FROM messages WHERE session_id = ? AND store_id > ? LIMIT 1 OFFSET ?",
            (job.session_id, start, room - 1)).fetchone()
        mapped = {} if full else engine._get_store_id_map_for_messages(live)
        if live and all(mapped.get(id(m), 0) > cut[1] for m in live) and not getattr(mapped, "held", None):
            job.hidden_end = cut[1]
            job.publisher = _cut_publisher(engine, job, cut)
    if config.background_leaf_prep_enabled and config.background_merge_prep_enabled:
        try:
            job.merge_plan = _plan_merges(engine, job)
        except Exception:
            logger.debug("LCM background merge planning failed", exc_info=True)
    return _LEAF_PREP.enqueue(job)


def _cut_publisher(engine, job, cut):
    from .sqlite_util import _is_ingest_busy_error, _temporary_sqlite_busy_timeout

    owner, call, turn = weakref.ref(engine), engine._compress_calls, _LEAF_PREP._turn_ends.get(job.key)
    def publish(leaf, rows):
        engine = owner()
        if not engine or leaf.session_id != job.session_id or _LEAF_PREP._gives_way(job):
            return False
        ids = list(leaf.covered_store_ids)
        calls = Counter(_tool_call_id(c) for r in rows for c in r.get("tool_calls") or ())
        if calls != Counter(r.get("tool_call_id") for r in rows if r["role"] == "tool"):
            return False
        cached = leaf
        if origin_tags_enabled(job.config):
            bases = _stored_merge_append_bases(rows)
            leaf = replace(leaf, promotion_user_groups={r["store_id"]: merge_append_source_ids(r["store_id"], bases)
                                                       for r in rows if r["role"] == "user"})
        def verify(conn):
            engine._prepared_leaf_revalidation(leaf)(conn)
            current = select_conversation_range(conn, "store_id, role, tool_call_id", job.session_id,
                                                job.conversation_id, job.frontier, leaf.covered_end)
            shape = [(r["store_id"], r["role"], r.get("tool_call_id")) for r in rows]
            if ([tuple(r) for r in current if r[0] in ids] != shape
                    or engine._compress_calls != call or engine._prep_cut is not cut or _LEAF_PREP._gives_way(job)
                    or not _LEAF_PREP._current(job, conn) or _LEAF_PREP._turn_ends.get(job.key) != turn):
                raise PromotionRejected("binding_changed")
        def commit(e):
            if (e._emission_binding() != cut[0] or str(e._store.db_path) != job.db_path or e._compaction_is_closing()
                    or _LEAF_PREP._turn_ends.get(job.key) != turn or not e._config.background_leaf_prep_enabled):
                return False
            text = leaf.summary
            first, last = e._store.get_time_bounds(ids)
            node = SummaryNode(session_id=job.session_id, summary=text, source_ids=ids, token_count=count_tokens(text),
                               source_token_count=leaf.source_tokens, earliest_at=first, latest_at=last,
                               created_at=time.time(), expand_hint=e._extract_expand_hint(leaf.summary))
            if not (dag := e._dag)._db_lock.acquire(blocking=False):
                return False
            try:
                # Reserve the writer before add_node's normal lock warning. A busy leaf stays cached.
                if (conn := dag.connection).in_transaction:
                    return False
                with _temporary_sqlite_busy_timeout([conn], 0), conn:
                    conn.execute("BEGIN IMMEDIATE")
                    e._publish_leaf_node(node, level=leaf.level, model=leaf.model,
                                         expected_frontier=leaf.start_frontier, consumed_store_ids=ids,
                                         publication_excluded_store_ids=list(leaf.excluded_store_ids),
                                         filter_exclusion_proofs={}, carried_ranges=e._load_compression_carry_ranges(),
                                         store_complete=True, before_publication=verify)
            except PromotionRejected as exc:
                if exc.reason != "binding_changed":
                    _LEAF_PREP.reject(*job.key, [cached], exc.reason)
                return False
            except sqlite3.OperationalError as exc:
                if _is_ingest_busy_error(exc):
                    return False
                raise
            finally:
                dag._db_lock.release()
            e._last_compacted_store_id = job.frontier = leaf.covered_end
            e._prepared_publication = cut[0]
            _LEAF_PREP.promoted(*job.key, cached)
            e._schedule_embedding_maintenance()
            # The insert committed the days and scope to the outbox. Let maintenance take the writer.
            if e._config.temporal_rollups_enabled:
                e._schedule_rollup_maintenance(node.session_id)
            return True
        return engine._run_stably(commit, timeout=0).value
    return publish


def forget(real_path, surviving=None) -> None:
    _LEAF_PREP.forget(os.path.realpath(real_path), surviving)


def restore(engine) -> bool:
    """Take back what an earlier process or engine prepared for this chat, as far as it still fits. The rest is dropped
    here, so the next turn's job prepares it again and no compaction finds it out. False: the database was busy or the
    file could not be read just now, so what lies in it is still unknown and must not be prepared again."""
    if not engine._session_id or not engine._conversation_id or engine._bypasses_lcm_context_management():
        return True
    db_path, conversation_id = str(engine._store.db_path), engine._conversation_id
    if not prep_file.folder(db_path).is_dir():
        return True
    if getattr(engine._config, "_preparation_off_reason", ""):
        return True  # off for this chat's model only: another chat of this database can still use its file
    if not engine._config.background_leaf_prep_enabled:
        try:
            prep_file.clear(db_path)  # switched off since: the files go
        except OSError as exc:
            logger.warning("LCM could not delete its prepared summaries: %s", type(exc).__name__)
        return True
    if not _LEAF_PREP.restore_once((db_path, conversation_id)):
        return True
    try:
        with _LEAF_PREP._files:  # a write that has begun ends first, or what it takes out would come back
            saved_leaves, saved_merges = prep_file.load(db_path, conversation_id)
    except OSError as exc:
        logger.warning("LCM could not read its prepared summaries: %s", type(exc).__name__)
        with _LEAF_PREP._condition:  # the next turn looks again
            _LEAF_PREP._restored.discard((db_path, conversation_id))
        return False
    if not saved_leaves and not saved_merges:
        return True
    leaves, merges, fingerprint = [], [], route_fingerprint(engine._config)
    try:
        state = engine._lifecycle.get_by_conversation(conversation_id)
        cursor = int(getattr(state, "current_frontier_store_id", 0) or 0)
        for fields in saved_leaves:
            leaf = (_AnnotatedPreparedLeaf if "stamp_times" in fields else PreparedLeaf)(**fields)
            if leaf.covered_end <= cursor and not leaves:
                continue  # used just before the process ended
            if (leaf.session_id != engine._session_id or leaf.start_frontier != cursor
                    or not route_matches(leaf, engine._config, fingerprint)
                    or committed_coverage_digest(engine._store.connection, leaf.covered_store_ids) != leaf.coverage_digest):
                break
            leaves.append(leaf)
            cursor = leaf.covered_end
        frontier = {node.node_id: node for node in engine._summary_frontier_nodes()}
        for merge in (PreparedMerge(**fields) for fields in saved_merges):
            sources = [frontier.get(node_id) for node_id in merge.source_ids]
            if route_matches(merge, engine._config, fingerprint) and None not in sources and (
                    merge.source_digest == merge_source_digest(sources)):
                merges.append(merge)
    except sqlite3.Error as exc:
        logger.warning("LCM could not check its prepared summaries: %s", type(exc).__name__)
        with _LEAF_PREP._condition:  # the next turn looks again
            _LEAF_PREP._restored.discard((db_path, conversation_id))
        return False
    except (TypeError, ValueError, AttributeError) as exc:
        logger.warning("LCM could not read its prepared summaries: %s", type(exc).__name__)
        leaves, merges = [], []
    logger.info("LCM took back prepared summaries after a restart: conversation=%s leaves=%d/%d merges=%d/%d",
                conversation_id, len(leaves), len(saved_leaves), len(merges), len(saved_merges))
    _LEAF_PREP.restore((db_path, conversation_id), leaves, merges,
                       complete=(len(leaves), len(merges)) == (len(saved_leaves), len(saved_merges)))
    return True


def discard(db_path) -> None:
    _LEAF_PREP.discard(str(db_path))


def discard_for_owner(owner: object) -> None:
    _LEAF_PREP.discard_for_owner(owner)


def wait_idle_for_owner(owner: object, timeout: float) -> bool:
    return _LEAF_PREP.wait_idle_for_owner(owner, timeout)


def wait_idle_for_paths(db_paths, timeout: float) -> bool:
    return _LEAF_PREP.wait_idle_for_paths(db_paths, timeout)


def stop_if_idle(timeout: float = 0.0) -> bool:
    return _LEAF_PREP.stop_if_idle(timeout)


def engine_opened(engine, db_path) -> None:
    _LEAF_PREP.engine_opened(engine, str(db_path))


def engine_left(engine, db_path) -> None:
    _LEAF_PREP.engine_left(engine, str(db_path))


def ready_chain(db_path, conversation_id: str, frontier: int) -> List[PreparedLeaf]:
    return _LEAF_PREP.ready_chain(str(db_path), conversation_id, frontier)


def has_cached_leaf(db_path, conversation_id: str, frontier: int | None = None) -> bool:
    return _LEAF_PREP.has_cached_leaf(str(db_path), conversation_id, frontier)


def reject(db_path, conversation_id: str, leaves, reason: str) -> None:
    _LEAF_PREP.reject(str(db_path), conversation_id, leaves, reason)


def promoted(db_path, conversation_id: str, leaf: PreparedLeaf) -> None:
    _LEAF_PREP.promoted(str(db_path), conversation_id, leaf)


def status(*, include_stamp_rejections: bool = True) -> Dict[str, Any]:
    result = _LEAF_PREP.status()
    if not include_stamp_rejections:
        rejected = result["rejected"]
        del rejected["origin_changed"], rejected["stamps_changed"]
    return result
