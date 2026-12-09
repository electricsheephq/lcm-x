"""#787 slice 1: prepare leaf summaries off-turn, publish them at the threshold crossing (default off).

Turn end (the post_llm_call hook, after its ingest) only enqueues a snapshot: the binding, the durable frontier,
a copy of the config, the host token count and a ``contextvars.copy_context()``. One daemon thread per process
runs the jobs, each inside its enqueue-time context. A job never touches the live engine: it opens its own
read-only SQLite connection, reads the owned rows above the durable frontier (never the fresh tail), and
summarises one chunk per leaf through the foreground's
summariser with that snapshot, its own breaker keys (``prep:``), its own spend guard and no foreground budget.
Stored preserved context can appear inside a leaf. At a leaf head the worker stops and lets the foreground decide.

Prepared leaves live in a bounded in-memory cache. At the crossing, compress() promotes the longest chain that
starts at the durable frontier through the fenced publication, re-checking each leaf's coverage digest and route
fingerprint inside the publication transaction; a rejected leaf ends the chain and the foreground path runs as
before. A restart, a shutdown or a storage rebind loses the cache; nothing durable is written off-turn.
"""

from __future__ import annotations

import contextvars
import copy
import hashlib
import json
import logging
import re
import sqlite3
import threading
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import hermes_auxiliary_compression_max_concurrency
from .dag import SummaryNode
from .db_bootstrap import select_conversation_range
from .fresh_tail import resolve_fresh_tail_boundary
from .message_content import canonical_value, text_content_for_pattern_matching
from .ingest_protection import (
    quarantine_suspicious_assistant_messages,
    redact_sensitive_value,
)
from .sidecar_ingest import SIDECAR_SESSION_PREFIX
from .summary_attempt import is_summary_quota_error
from .tokens import count_messages_tokens, count_tokens

logger = logging.getLogger(__name__)

REJECT_REASONS = (
    "frontier_moved",
    "binding_changed",
    "coverage_digest_mismatch",
    "route_fingerprint_mismatch",
    "host_unit_split",
    "fence_conflict",
    "stale_evicted",
)
ROUTE_KEY_PREFIX = "prep:"
_PER_CONVERSATION = 16
_PER_PROCESS = 64
_MERGES_PER_CONVERSATION = 4
_SCAN_LIMIT = 2000
_MIN_FOREGROUND_SLOTS = 2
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
    focus_topic: Optional[str]
    breaker: Any
    foreground_guard: Any
    context: contextvars.Context = field(repr=False)
    dependent_records: tuple = ()  # the session's marked ignored-dependent replies, read at enqueue
    merge_plan: tuple[tuple[_MergeSource, ...], ...] = ()
    owner: Any = None  # the plugin registration, when Hermes supports unload

    @property
    def key(self) -> tuple:
        return _cache_key(self.db_path, self.conversation_id, self.owner)


def _cache_key(db_path: str, conversation_id: str, owner=None) -> tuple:
    return (str(db_path), conversation_id) if owner is None else (str(db_path), conversation_id, owner)


def _key_owner(key: tuple):
    return key[2] if len(key) > 2 else None

def route_fingerprint(config) -> str:
    """Everything that shapes a leaf's summary except the focus topic, which every pass re-derives (D-4)."""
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
    payload = json.dumps(values, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def coverage_digest(rows) -> str:
    """sha256 over the covered rows' (store_id, content) in store order (the reconcile.py:439 idiom)."""
    pairs = sorted([int(store_id), content] for store_id, content in rows)
    return hashlib.sha256(
        json.dumps(pairs, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def committed_coverage_digest(conn: sqlite3.Connection, store_ids) -> Optional[str]:
    """The digest of the rows as ``conn`` sees them; None when one is missing."""
    ids = sorted({int(store_id) for store_id in store_ids})
    rows = conn.execute(
        "SELECT m.store_id, m.content FROM json_each(?) AS source CROSS JOIN messages AS m "
        "WHERE m.store_id = source.value ORDER BY m.store_id",
        (json.dumps(ids),),
    ).fetchall()
    if [int(row[0]) for row in rows] != ids:
        return None
    return coverage_digest(rows)


def working_leaf_chunk_tokens(config, context_length: int, raw_tokens: int) -> int:
    """The foreground's sweep chunk (compaction.py ``_working_leaf_chunk_tokens``) from a snapshot."""
    base = max(1, config.leaf_chunk_tokens)
    ctx_cap = max(1, int(context_length * 0.4)) if context_length >= 50_000 else None
    if ctx_cap is not None and base > ctx_cap:
        base = ctx_cap
    if not config.dynamic_leaf_chunk_enabled:
        return base
    ceiling = max(base, config.dynamic_leaf_chunk_max)
    if ctx_cap is not None and ceiling > ctx_cap:
        ceiling = ctx_cap
    working = base
    while working < ceiling and raw_tokens > working * 2:
        working = min(ceiling, working * 2)
    return working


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


def levels(
    threshold_tokens: int, context_length: int, chunk_tokens: int, *,
    depth_target_ratio: float = 0.0,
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
    return prepare, low_water


def _decode_row(row) -> Dict[str, Any]:
    from .store import MessageStore

    return MessageStore._row_to_dict(
        None, row
    )  # stateless decoder (store.py); no live store is touched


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


class _LeafPrep:
    """The process-wide queue, worker, cache and counters."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._jobs: "OrderedDict[tuple, _Job]" = OrderedDict()
        self._cache: "OrderedDict[tuple, List[PreparedLeaf]]" = OrderedDict()
        self._merges: dict[tuple, dict[tuple[int, ...], PreparedMerge]] = {}
        self._merge_plans: dict[tuple, tuple[tuple, tuple[tuple[_MergeSource, ...], ...]]] = {}
        self._level_three_merges: dict[tuple, dict[tuple[int, ...], tuple[str, str]]] = {}
        self._generations: Dict[tuple, int] = {}
        self._worker: Optional[threading.Thread] = None
        self._running = False
        self._running_owner = None
        self._call_slot = threading.BoundedSemaphore(1)
        self._turns: dict[tuple[str, str], float] = {}
        self._compressing = 0
        # one worker spend guard per profile (Hermes home, store), kept across other profiles' jobs
        self._spend_guards: "OrderedDict[tuple, tuple]" = OrderedDict()
        self._quota_until: dict[tuple[str, str], float] = {}  # same identities as _spend_guards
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

    def _prune_turns(self, now):
        for key in [key for key, deadline in self._turns.items() if deadline <= now]:
            del self._turns[key]

    def _foreground_active(self):
        with self._condition:
            self._prune_turns(time.monotonic())
            return bool(self._turns or self._compressing)

    def generation(self, db_path: str, owner=None) -> int:
        with self._condition:
            return self._generations.get((db_path, owner), 0)

    def _matches_generation(self, job: _Job) -> bool:
        owner = getattr(job, "owner", None)
        return (
            (owner is None or not owner.closing.is_set())
            and job.generation == self._generations.get((job.db_path, owner), 0)
        )

    def enqueue(self, job: _Job) -> bool:
        with self._condition:
            if not self._matches_generation(job):
                return False
            if self._jobs.pop(job.key, None) is not None:
                self.counters["jobs_superseded"] += 1
            self._jobs[job.key] = job
            self.counters["jobs_enqueued"] += 1
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(
                    target=self._run, name="lcm-leaf-prep", daemon=True
                )
                self._worker.start()
            self._condition.notify_all()
            return True

    def discard(self, db_path: str, owner=None) -> None:
        """Shutdown or storage rebind: drop the queued jobs and prepared leaves; a running job is discarded."""
        db_path = str(db_path)
        with self._condition:
            if owner is not None and owner.closing.is_set():
                return  # plugin unload retires this owner's jobs across all its databases
            generation_key = (db_path, owner)
            self._generations[generation_key] = self._generations.get(generation_key, 0) + 1
            for key in [key for key in self._jobs if key[0] == db_path and _key_owner(key) is owner]:
                del self._jobs[key]
            for key in [key for key in self._cache if key[0] == db_path and _key_owner(key) is owner]:
                self.counters["wasted"] += len(self._cache.pop(key))
            for key in [key for key in self._merges if key[0] == db_path and _key_owner(key) is owner]:
                self.counters["dropped_merges"] += len(self._merges.pop(key))
            for memory in (self._merge_plans, self._level_three_merges):
                for key in [key for key in memory if key[0] == db_path and _key_owner(key) is owner]:
                    del memory[key]
            self._condition.notify_all()

    def cache_merge(self, db_path, conversation_id: str, generation: int, merge: PreparedMerge, owner=None) -> bool:
        db_path = str(db_path)
        with self._condition:
            if (
                merge.level == 3
                or (owner is not None and owner.closing.is_set())
                or generation != self._generations.get((db_path, owner), 0)
            ):
                return False
            merges = self._merges.setdefault(_cache_key(db_path, conversation_id, owner), {})
            merges.pop(merge.source_ids, None)
            merges[merge.source_ids] = merge
            if len(merges) > _MERGES_PER_CONVERSATION:
                del merges[next(iter(merges))]
                self.counters["dropped_merges"] += 1
            return True

    def has_cached_merge(self, db_path, conversation_id: str, owner=None) -> bool:
        with self._condition:
            return bool(self._merges.get(_cache_key(db_path, conversation_id, owner)))

    def matching_merge(self, db_path, conversation_id: str, nodes, frontier, config, owner=None) -> PreparedMerge | None:
        key = _cache_key(db_path, conversation_id, owner)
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
                    merge.route_fingerprint != fingerprint
                    or any(node is None or node.depth != merge.source_depth for node in sources)
                    or merge.source_digest != merge_source_digest(sources)
                    or (selected != ids and set(selected) == set(ids))
                    or (selected == ids and merge.source_digest != merge_source_digest(nodes))
                ):
                    del merges[ids]
                    self.counters["dropped_merges"] += 1
            if not merges:
                del self._merges[key]
            return merges.get(selected)

    def merge_published(self, db_path, conversation_id: str, merge: PreparedMerge, owner=None) -> None:
        key = _cache_key(db_path, conversation_id, owner)
        with self._condition:
            merges = self._merges.get(key)
            if merges is not None and merges.get(merge.source_ids) is merge:
                del merges[merge.source_ids]
                if not merges:
                    del self._merges[key]
            self.counters["published_merges"] += 1

    def has_cached_leaf(self, db_path: str, conversation_id: str, frontier: int | None, owner=None) -> bool:
        """Probe the cache without refreshing recency or evicting stale leaves."""
        with self._condition:
            leaves = self._cache.get(_cache_key(db_path, conversation_id, owner), ())
            return any(frontier is None or leaf.start_frontier == frontier for leaf in leaves)

    def retire_owner(self, owner, *, timeout: float) -> bool:
        """Cancel this registration's queued work and wait for its running job to close SQLite."""
        with self._condition:
            for key in [key for key in self._jobs if _key_owner(key) is owner]:
                del self._jobs[key]
            for key in [key for key in self._cache if _key_owner(key) is owner]:
                self.counters["wasted"] += len(self._cache.pop(key))
            for key in [key for key in self._merges if _key_owner(key) is owner]:
                self.counters["dropped_merges"] += len(self._merges.pop(key))
            for memory in (self._merge_plans, self._level_three_merges):
                for key in [key for key in memory if _key_owner(key) is owner]:
                    del memory[key]
            for key in [key for key in self._generations if key[1] is owner]:
                del self._generations[key]
            self._condition.notify_all()
            return self._condition.wait_for(lambda: self._running_owner is not owner, timeout)

    def ready_chain(
        self, db_path: str, conversation_id: str, frontier: int, owner=None
    ) -> List[PreparedLeaf]:
        """The cached chain starting at ``frontier``; leaves no longer reachable from it are dropped."""
        key = _cache_key(db_path, conversation_id, owner)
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
            return chain

    def peek_leaf_chain(self, job: _Job) -> tuple[PreparedLeaf, ...]:
        """Read the reachable chain without refreshing or pruning the cache."""
        with self._condition:
            by_start = {leaf.start_frontier: leaf for leaf in self._cache.get(job.key, ())}
            chain, cursor = [], job.frontier
            while cursor in by_start:
                leaf = by_start[cursor]
                chain.append(leaf)
                cursor = leaf.covered_end
            return tuple(chain)

    def reject(self, db_path: str, conversation_id: str, leaves, reason: str, owner=None) -> None:
        with self._condition:
            self._remove_locked(_cache_key(db_path, conversation_id, owner), list(leaves), reason)

    def promoted(self, db_path: str, conversation_id: str, leaf: PreparedLeaf, owner=None) -> None:
        with self._condition:
            self._remove_locked(_cache_key(db_path, conversation_id, owner), [leaf], None)
            self.counters["promoted"] += 1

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
                        "prepared",
                        "promoted",
                        "wasted",
                        "failed",
                        "prep_guard_full",
                        "prepared_merges",
                        "published_merges",
                        "dropped_merges",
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
        drop = [leaf for leaf in cached if leaf in leaves]
        if reason is not None:
            self.counters[f"rejected_{reason}"] += len(drop)
        remaining = [leaf for leaf in cached if leaf not in leaves]
        if remaining:
            self._cache[key] = remaining
        else:
            del self._cache[key]

    # -- worker --------------------------------------------------------------------------------------------

    def wait_idle(self, timeout: float) -> bool:
        """True once no job is queued or running (tests and diagnostics)."""
        with self._condition:
            return self._condition.wait_for(
                lambda: not self._jobs and not self._running, timeout
            )

    def _run(self) -> None:
        while True:
            with self._condition:
                self._running = False
                self._running_owner = None
                self._condition.notify_all()
                while not self._jobs:
                    self._condition.wait()
                job = self._jobs.popitem(last=False)[1]
                self._running = True
                self._running_owner = job.owner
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
            finally:
                del job

    def _current(self, job: _Job, conn: sqlite3.Connection) -> bool:
        """The job's binding and frontier still hold, and no shutdown/rebind intervened."""
        with self._condition:
            if not self._matches_generation(job):
                return False
        row = conn.execute(
            "SELECT current_session_id, current_frontier_store_id FROM lcm_lifecycle_state WHERE conversation_id = ?",
            (job.conversation_id,),
        ).fetchone()
        return (
            row is not None
            and str(row[0] or "") == job.session_id
            and int(row[1] or 0) == job.frontier
        )

    def _guard(self, job: _Job):
        config = job.config
        shape = (
            int(config.background_leaf_prep_max_calls),
            float(config.background_leaf_prep_window_s),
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
                    backoff_seconds=shape[2],
                ),
            )
            self._spend_guards[identity] = kept
        self._spend_guards.move_to_end(identity)
        return kept[1]

    def _prepare(self, job: _Job) -> None:
        with self._condition:
            if not self._matches_generation(job):
                return
        if time.monotonic() < self._quota_until.get((job.hermes_home, job.db_path), 0):
            return
        if (
            hermes_auxiliary_compression_max_concurrency(job.hermes_home) == 1
        ):  # D-7: the host's single aux slot
            return
        uri = Path(job.db_path).resolve().as_uri() + "?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=5.0, check_same_thread=False)
        try:
            self._prepare_on(job, conn)
            if job.merge_plan:
                self._prepare_merges(job, conn)
        finally:
            conn.close()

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
                if cached and (cached.source_digest, cached.route_fingerprint) == signature:
                    if not self._matches_generation(job):
                        return
                    merges[ids] = merges.pop(ids)
                    continue
                if self._level_three_merges.get(job.key, {}).get(ids) == signature:
                    continue
            if (
                not self._current(job, conn)  # includes the generation check
                or self._foreground_active()
                or time.monotonic() < self._quota_until.get(profile, 0)
                or hermes_auxiliary_compression_max_concurrency(job.hermes_home) == 1
                or not summary_route_available(config.summary_model, config.summary_fallback_models, job.breaker, prune=False)
                or job.foreground_guard.remaining() < _MIN_FOREGROUND_SLOTS
            ):
                return
            guard = self._guard(job)
            if (guard is None or not guard.allows() or not _merge_call_available(guard)
                    or not self._call_slot.acquire(blocking=False)):
                return
            provenance: dict[str, str] = {}
            try:
                summary, level = summarize_with_escalation(
                    **_condensation_summary_args(group, config, job.focus_topic),
                    circuit_breaker=job.breaker, timeout=config.summary_timeout_ms / 1000,
                    spend_guard=_PrepCall(self, guard, job.conversation_id, index, profile, sources=len(ids)),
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
            if not self._current(job, conn):
                return
            if level == 3:
                with self._condition:
                    if not self._matches_generation(job):
                        return
                    skipped = self._level_three_merges.setdefault(job.key, {})
                    skipped.pop(ids, None)
                    skipped[ids] = signature
                    if len(skipped) > _MERGES_PER_CONVERSATION:
                        del skipped[next(iter(skipped))]
                continue
            merge = PreparedMerge(ids, group[0].depth, digest, job.fingerprint, summary, level, provenance.get("model", ""))
            if self.cache_merge(job.db_path, job.conversation_id, job.generation, merge, job.owner):
                self._count("prepared_merges")

    def _prepare_on(self, job: _Job, conn: sqlite3.Connection) -> None:
        from .compaction import select_oldest_leaf_chunk
        from .engine import (
            LeafPrepUnavailable,
            _is_retry_worthy_leaf_summary_error,
            _leaf_target_tokens_for,
            _next_leaf_rescue_chunk_for,
            _primary_summary_route_for,
            _serialize_leaf_input,
            summarize_leaf_chunk_with_rescue,
        )
        from .escalation import summary_route_available
        from .head_copy import is_known_head_copy

        config = job.config
        if not self._current(job, conn):
            return
        raw = select_conversation_range(
            conn,
            _ROW_COLUMNS,
            job.session_id,
            job.conversation_id,
            job.frontier,
            None,
            _SCAN_LIMIT,
        )
        if len(raw) >= _SCAN_LIMIT:
            return  # the newest rows (the fresh tail) were not read
        rows = [row for raw_row in raw if not is_known_head_copy(conn, row := _decode_row(raw_row))]
        following = {  # the next stored row, tail included: what the host could merge a chunk end with
            int(row["store_id"]): rows[index + 1] if index + 1 < len(rows) else None
            for index, row in enumerate(rows)
        }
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
        chunk_tokens = working_leaf_chunk_tokens(
            config, job.context_length, count_messages_tokens(messages)
        )
        bounds = levels(
            job.threshold_tokens, job.context_length, chunk_tokens,
            depth_target_ratio=config.depth_target_ratio if config.threshold_full_sweep_enabled else 0.0,
        )
        if bounds is None or job.tokens < bounds[0]:
            return
        need = (
            job.tokens - bounds[1] + chunk_tokens
        )  # D-10: down to L, plus one chunk of lookahead

        position, freed = 0, 0
        chain = self.ready_chain(job.db_path, job.conversation_id, job.frontier, job.owner)
        for index, leaf in enumerate(chain):
            covered = [
                int(row["store_id"])
                for row in rows[position : position + len(leaf.covered_store_ids)]
            ]
            current = coverage_digest(
                (row["store_id"], row.get("content"))
                for row in rows[position : position + len(covered)]
            )
            if (
                tuple(covered) != leaf.covered_store_ids
                or current != leaf.coverage_digest
                or leaf.route_fingerprint != job.fingerprint
            ):
                with self._condition:
                    self.counters["wasted"] += len(chain) - index
                    self._remove_locked(job.key, chain[index:], None)
                chain = chain[:index]
                break
            position += len(covered)
            freed += leaf.source_tokens - leaf.summary_tokens
        guard = self._guard(job)
        if guard is None:
            return
        while freed < need and len(chain) < _PER_CONVERSATION and position < len(rows):
            if self._foreground_active():
                return
            if _is_stored_preserved_context(rows[position]):
                return  # the foreground decides whether to exclude or cover a preserved row at the head
            remaining = messages[position:]
            if count_messages_tokens(remaining) < chunk_tokens:
                return  # never a partial chunk: the next turn brings more rows
            end = position + len(select_oldest_leaf_chunk(remaining, chunk_tokens))

            def unit_end(end: int) -> bool:
                return host_unit_boundary(
                    rows[end - 1], following.get(int(rows[end - 1]["store_id"]))
                )

            while end > position and not unit_end(end):  # back to a host-unit boundary,
                end -= 1
            if end == position:  # else forward to the next one inside the eligible rows
                end = position + 1
                while end < len(rows) and not unit_end(end):
                    end += 1
                if not unit_end(end):
                    return
            chunk = messages[position:end]
            # D-6: skip while the live route is open, the foreground guard is short or the own guard is spent
            if not summary_route_available(
                config.summary_model,
                config.summary_fallback_models,
                job.breaker,
                prune=False,  # a read of the live breaker, never a write
            ):
                return
            if (
                job.foreground_guard.remaining() < _MIN_FOREGROUND_SLOTS
                or not guard.allows()
            ):
                return
            if not self._call_slot.acquire(
                blocking=False
            ):  # D-7: one worker model call per process
                return
            try:
                with self._condition:
                    if not self._matches_generation(job):
                        return
                result = summarize_leaf_chunk_with_rescue(
                    chunk,
                    config=config,
                    focus_topic=job.focus_topic,
                    circuit_breaker=job.breaker,
                    spend_guard=_PrepCall(self, guard, job.conversation_id, len(chain) + 1, (job.hermes_home, job.db_path)),
                    serialize=lambda batch, budget_tokens=None: _serialize_leaf_input(
                        batch,
                        config=config,
                        hermes_home=job.hermes_home,
                        session_id=job.session_id,
                        externalize_write=False,
                        budget_tokens=budget_tokens,
                    ),
                    leaf_target_tokens=lambda tokens: _leaf_target_tokens_for(
                        config, tokens
                    ),
                    next_rescue_chunk=lambda batch, tokens, final=False: (
                        _next_leaf_rescue_chunk_for(
                            config, select_oldest_leaf_chunk, batch, tokens, final=final
                        )
                    ),
                    primary_route=lambda: _primary_summary_route_for(
                        config, job.breaker
                    ),
                    retry_worthy=_is_retry_worthy_leaf_summary_error,
                    route_key_prefix=ROUTE_KEY_PREFIX,
                )
            except LeafPrepUnavailable:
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
            if not unit_end(position + len(covered_rows)):
                return  # a rescue prefix that ends inside a host unit could never be promoted
            start = chain[-1].covered_end if chain else job.frontier
            leaf = PreparedLeaf(
                session_id=job.session_id,
                conversation_id=job.conversation_id,
                start_frontier=start,
                covered_store_ids=tuple(int(row["store_id"]) for row in covered_rows),
                excluded_store_ids=() if chain else anchors,
                coverage_digest=coverage_digest(
                    (row["store_id"], row.get("content")) for row in covered_rows
                ),
                route_fingerprint=job.fingerprint,
                summary=result.summary,
                level=result.level,
                model=result.model,
                source_tokens=result.source_tokens,
                summary_tokens=count_tokens(result.summary),
            )
            if not self._current(job, conn):
                return  # D-9: the binding or frontier moved while the call ran
            if not self._cache_leaf(job, leaf):
                return
            chain.append(leaf)
            position += len(covered_rows)
            freed += leaf.source_tokens - leaf.summary_tokens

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
            if not self._matches_generation(job):
                return False
            leaves = self._cache.setdefault(job.key, [])
            leaves.append(leaf)
            self._cache.move_to_end(job.key)
            self.counters["prepared"] += 1
            while sum(len(cached) for cached in self._cache.values()) > _PER_PROCESS:
                oldest = next(iter(self._cache))
                if oldest == job.key:
                    break
                self._remove_locked(oldest, list(self._cache[oldest]), "stale_evicted")
            return True


@dataclass
class _PrepCall:
    state: _LeafPrep
    guard: Any
    conversation_id: str
    leaf: int
    profile: tuple[str, str]
    sources: int = 0  # positive for a merge group

    def try_record_call(self):
        from .engine import LeafPrepUnavailable

        with self.state._condition:
            if self.state._foreground_active():
                raise LeafPrepUnavailable("foreground turn in flight")
            if self.sources and not _merge_call_available(self.guard):
                raise LeafPrepUnavailable("background merge call reserve reached")
            return self.guard.try_record_call()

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
            if quota_stop:
                backoff = max(0.0, self.guard.backoff_seconds)
                self.state._quota_until[self.profile] = time.monotonic() + backoff
                logger.warning(
                    "LCM background %s preparation quota stop: conversation=%s %s=%d backoff_seconds=%g",
                    kind, self.conversation_id, ordinal, self.leaf, backoff,
                )
                raise LeafPrepUnavailable("background preparation quota stop")
            return result
        return attempt


_LEAF_PREP = _LeafPrep()


def _merge_call_available(guard) -> bool:
    # Keep at least one slot even when a one-call window rounds half down to zero.
    return guard.remaining() > max(1, guard.max_calls // 2)


class compress_in_flight:
    """Marks a foreground ``compress()`` pass in flight while preparation is on, so no prep call starts during it.

    A context manager rather than a decorator: ``compress`` keeps its own code object and frame, which the
    recorder watches and walks for ``self``."""

    __slots__ = ("_on",)

    def __init__(self, config):
        self._on = bool(getattr(config, "background_leaf_prep_enabled", False))

    def __enter__(self):
        if self._on:
            with _LEAF_PREP._condition:
                _LEAF_PREP._compressing += 1
        return self

    def __exit__(self, *_exc):
        if self._on:
            with _LEAF_PREP._condition:
                _LEAF_PREP._compressing -= 1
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
        if remembered is not None and remembered[0] == inputs:
            return remembered[1]
    working.extend(
        SummaryNode(summary=leaf.summary, token_count=leaf.summary_tokens,
                    expand_hint=engine._extract_expand_hint(leaf.summary))
        for leaf in leaves
    )
    projected = sum(node.token_count for node in working)
    plan = []
    while projected > target and len(plan) < _MERGES_PER_CONVERSATION:
        group = engine._select_sweep_condensation_group(working)
        if not group or any(node.node_id == 0 for node in group):  # simulated nodes have no durable ID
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
        if _LEAF_PREP._matches_generation(job):
            _LEAF_PREP._merge_plans[job.key] = (inputs, result)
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
    if threshold <= 0 or window <= 0 or tokens < threshold - 0.15 * window:
        return False  # below P: nothing to prepare yet
    state = engine._lifecycle.get_by_conversation(engine._conversation_id)
    if (
        state is None
        or str(getattr(state, "current_session_id", "") or "") != engine._session_id
    ):
        return False
    db_path = str(engine._store.db_path)
    owner = getattr(engine, "_unload_group", None)
    config = copy.copy(engine._config)
    recent = engine._redact_active_replay_messages(canonical_value(list(history or [])[-64:]))
    job = _Job(
        db_path=db_path,
        hermes_home=str(engine._hermes_home or ""),
        session_id=engine._session_id,
        conversation_id=engine._conversation_id,
        frontier=int(getattr(state, "current_frontier_store_id", 0) or 0),
        generation=_LEAF_PREP.generation(db_path, owner),
        config=config,
        fingerprint=route_fingerprint(config),
        tokens=tokens,
        threshold_tokens=threshold,
        context_length=window,
        fresh_tail_max_tokens=int(engine._effective_fresh_tail_max_tokens()),
        # the foreground's own steering hint from recent turns (it steers; it is not summarised content)
        focus_topic=engine._derive_auto_focus_topic(recent),
        breaker=engine._summary_circuit_breaker,
        foreground_guard=engine._summary_spend_guard,
        context=contextvars.copy_context(),
        dependent_records=tuple(
            engine._load_generated_ignored_dependent_reply_records()
        ),
        owner=owner,
    )
    if config.background_leaf_prep_enabled and config.background_merge_prep_enabled:
        try:
            job.merge_plan = _plan_merges(engine, job)
        except Exception:
            logger.debug("LCM background merge planning failed", exc_info=True)
    return _LEAF_PREP.enqueue(job)


def discard(db_path, owner=None) -> None:
    _LEAF_PREP.discard(str(db_path), owner)


def retire_owner(owner, *, timeout: float) -> bool:
    return _LEAF_PREP.retire_owner(owner, timeout=timeout)


def ready_chain(db_path, conversation_id: str, frontier: int, owner=None) -> List[PreparedLeaf]:
    return _LEAF_PREP.ready_chain(str(db_path), conversation_id, frontier, owner)


def has_cached_leaf(db_path, conversation_id: str, frontier: int | None = None, owner=None) -> bool:
    return _LEAF_PREP.has_cached_leaf(str(db_path), conversation_id, frontier, owner)


def reject(db_path, conversation_id: str, leaves, reason: str, owner=None) -> None:
    _LEAF_PREP.reject(str(db_path), conversation_id, leaves, reason, owner)


def promoted(db_path, conversation_id: str, leaf: PreparedLeaf, owner=None) -> None:
    _LEAF_PREP.promoted(str(db_path), conversation_id, leaf, owner)


def status() -> Dict[str, Any]:
    return _LEAF_PREP.status()
