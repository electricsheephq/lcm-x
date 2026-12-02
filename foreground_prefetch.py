"""Per-pass lookahead for foreground leaf summaries."""

import copy
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass, field
from threading import Lock, Timer
from types import SimpleNamespace

from . import leaf_prep
from .config import hermes_auxiliary_compression_max_concurrency, profile_bound
from .escalation import (
    SweepBudgetExhausted,
    _active_host_stream_deadline,
    _summary_call,
    _summary_model_chain,
    summarize_with_escalation,
    verbatim_source,
)
from .store import MessageStore
from .tokens import count_messages_tokens

logger = logging.getLogger(__name__)

_PREFETCH_ACTIVITY = SimpleNamespace(background_leaf_prep_enabled=True)
_DIRECT_CALL_HEADROOM = 1.0  # Leave time to dispatch the direct call after a wait expires.
_PREPARATION_GRACE = 0.25
_WORKER_LOCK = Lock()
_ACTIVE_WORKERS = 0
_ACTIVE_PREPARATIONS = 0


def _widths(configured_width, hermes_home):
    width = max(1, min(4, configured_width))
    if width == 1:
        return 1, None
    host_width = hermes_auxiliary_compression_max_concurrency(hermes_home)
    return (width if host_width is None else max(1, min(width, host_width))), host_width


def effective_width(config, hermes_home):
    return _widths(getattr(config, "foreground_prefetch_width", 1), hermes_home)[0]


def reserve_preparation_slot(host_width):
    global _ACTIVE_PREPARATIONS

    with _WORKER_LOCK:
        # Leave one host slot for a new direct call, even after the
        # watchdog has released preparation's foreground exclusion mark.
        if host_width is not None and host_width > 1 and _ACTIVE_WORKERS + _ACTIVE_PREPARATIONS >= host_width - 1:
            return False
        _ACTIVE_PREPARATIONS += 1
        return True


def release_preparation_slot():
    global _ACTIVE_PREPARATIONS

    with _WORKER_LOCK:
        _ACTIVE_PREPARATIONS -= 1


def is_planning(engine):
    return getattr(engine, "_foreground_prefetch_planning", False)


def leaf_request(config, text, source_tokens, token_budget, focus, clipped):
    """The stable inputs to escalation, shared by the real and predicted leaves."""
    return dict(
        text=text, source_tokens=source_tokens, token_budget=token_budget, depth=0,
        model=config.summary_model, fallback_models=config.summary_fallback_models,
        reasoning_effort=config.summary_reasoning_effort, l2_budget_ratio=config.l2_budget_ratio,
        l3_truncate_tokens=config.l3_truncate_tokens, focus_topic=focus or "",
        custom_instructions=config.custom_instructions,
        prompt_version=getattr(config, "summary_prompt_version", 1),
        verbatim_small_source=not clipped,
    )


def _key(request):
    return (
        request["text"], request["source_tokens"], request["token_budget"], request["depth"],
        tuple(_summary_model_chain(request["model"], request["fallback_models"])),
        request["reasoning_effort"], request["l2_budget_ratio"], request["l3_truncate_tokens"],
        request["focus_topic"], request["custom_instructions"], request["prompt_version"],
        request["verbatim_small_source"],
    )


class _PlanDeclined(Exception):
    """The real path requires a side effect lookahead must leave to the caller."""


class _ReadOnlyConnection:
    """Borrow a connection without letting the planner change its transaction."""

    def __init__(self, connection):
        self._connection = connection
        self.refused = False

    def execute(self, sql, parameters=()):
        query = sql.lstrip().upper()
        if not query.startswith("SELECT ") and query not in ("PRAGMA DATABASE_LIST", "PRAGMA DATA_VERSION"):
            self._refuse()
        return self._connection.execute(sql, parameters)

    @property
    def total_changes(self):
        return self._connection.total_changes

    def _refuse(self, *_args, **_kwargs):
        self.refused = True
        raise _PlanDeclined()

    def __getattr__(self, name):
        self._refuse()


class _PlanningStore(MessageStore):
    def __init__(self, store):
        vars(self).update(vars(store))
        self._conn = _ReadOnlyConnection(store.connection)
        for name in ("_ingest_folded_tail_reads", "_carried_relation_connections",
                     "_memory_relation_connections", "_memory_relation_generations"):
            if name in vars(store):
                vars(self)[name] = copy.copy(vars(store)[name])

    def close(self):
        pass  # The live MessageStore owns the connection.

    def _ensure_identity_anchor_schema(self):
        if not getattr(self, "_identity_anchor_schema_ready", False):
            self._identity_anchor_schema_ready = bool(self.connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='message_relations'"
            ).fetchone())
        if not self._identity_anchor_schema_ready:
            self._conn._refuse()

    def add_message_relations(self, groups):
        self._conn._refuse()


def _planning_engine(engine):
    shadow = copy.copy(engine)  # LCMEngine.__copy__ also separates its FrontierState.
    shadow._foreground_prefetch_planning = True
    shadow._compress_run = copy.copy(engine._compress_run)
    shadow._store = _PlanningStore(engine._store)
    for name in ("_dag", "_lifecycle"):
        owner = copy.copy(getattr(engine, name))
        owner._conn = _ReadOnlyConnection(owner._conn)
        owner.close = lambda: None  # The shadow does not own the borrowed connection.
        setattr(shadow, name, owner)
    shadow._replay_identity_memo = None
    for name in (
        "_host_rewrite_overrides", "_host_uid_lineage_cache", "_retained_escape_memos",
        "_identity_anchor_text_memo", "_pruned_tool_source_identities", "_unattributed_leaf_warned",
        "_hidden_backlog_unknown_warned", "_open_tool_group_cut_logged", "_contiguity_hole_logged",
        "_zero_leaf_streaks", "_hidden_only_streaks",
    ):
        if name in vars(engine):
            vars(shadow)[name] = copy.copy(vars(engine)[name])
    for name in ("_host_rewrite_store", "_pruned_tool_source_store"):
        if vars(engine).get(name) is engine._store:
            vars(shadow)[name] = shadow._store
    recognize = engine._uid_recognition_enabled()
    shadow._uid_recognition_enabled = lambda: recognize
    shadow._write_generated_ignored_dependent_reply_records = shadow._store._conn._refuse
    return shadow


def plan_successors(engine, state, leaf, dependent_ids, limit):
    """Reuse the foreground input path on a private view with a virtual frontier."""
    return _plan_read_only(
        engine, state, dependent_ids,
        lambda shadow, state, ids: _plan_successors(shadow, state, leaf, ids, limit),
    ) or []


def _plan_read_only(engine, state, dependent_ids, plan):
    from .externalize import _payload_lookup_memo
    from .store_complete import _UID_COPY_SOURCES, _UID_DROP_INPUT

    def run():
        _payload_lookup_memo.set({})
        _UID_COPY_SOURCES.set({} if _UID_COPY_SOURCES.get() is not None else None)
        shadow = _planning_engine(engine)
        if (scope := _UID_DROP_INPUT.get()) is not None and scope.owner is engine:
            scope = copy.copy(scope)
            scope.owner = shadow
            scope.removed = scope.removed.copy()
            scope.scaffold_ids = scope.scaffold_ids.copy()
            _UID_DROP_INPUT.set(scope)
        state_copy = copy.copy(state)
        state_copy.budget = copy.copy(state.budget)
        return plan(shadow, state_copy, set(dependent_ids))

    # A speculative input that cannot be read is disposable. Let the real loop
    # run its normal input path, including any diagnostics and required writes.
    try:
        return copy_context().run(run)
    except Exception:
        return None


def _prediction_request(engine, state, leaf):
    if leaf.prepared is not None or not leaf.summary_input_chunk:
        return None
    text, clipped = engine._serialize_ordered_leaf_input(leaf.summary_input_chunk, leaf.summary_order, dry_run=True)
    if not clipped and verbatim_source(text, engine._config.l3_truncate_tokens):
        return None
    source_tokens = count_messages_tokens(leaf.summary_input_chunk)
    return leaf_request(
        engine._config, text, source_tokens, engine._leaf_target_tokens(source_tokens), state.focus_topic, clipped,
    )


def _plan_successors(engine, state, leaf, dependent_ids, limit):
    requests = []
    for _ in range(limit):
        if not _advance_virtual_frontier(engine, state, leaf, dependent_ids):
            break
        next_leaf = type(leaf)()
        if not _plan_input(engine, state, next_leaf, dependent_ids):
            break
        if any(owner._conn.refused for owner in (engine._store, engine._dag, engine._lifecycle)):
            break
        leaf = next_leaf
        request = _prediction_request(engine, state, leaf)
        if request is None:
            break
        requests.append(request)
    return requests


def _advance_virtual_frontier(engine, state, leaf, dependent_ids):
    compacted = leaf.summary_input_chunk or leaf.selected_raw_chunk
    _, _, consumed_host, _, consumed_ids = engine._leaf_consumption(
        leaf.selected_raw_chunk, compacted, leaf.sources, leaf.anchored_input, leaf.anchor_claims, dependent_ids,
    )
    if not consumed_ids:
        return False
    engine._last_compacted_store_id = engine._foreground_prefetch_frontier = max(consumed_ids)
    start = leaf.leading_anchor_count
    end = start + len(consumed_host)
    state.working_messages = state.working_messages[:start] + state.working_messages[end:]
    state.pressure_messages = state.pressure_messages[:start] + state.pressure_messages[end:]
    state.no_call_only = False

    # Forecast the remaining pressure before the unknown summary is added.
    # An early stop here only leaves the next real leaf to the direct path.
    freed = count_messages_tokens(consumed_host)
    if state.depth_target_tokens:
        freed = int(round(freed * state.depth_token_scale))
    state.estimated_active_tokens = max(0, state.estimated_active_tokens - freed)
    if engine._depth_target_reached(state):
        return False
    if state.threshold_full_sweep_active:
        return True  # _plan_input checks both raw and hidden backlog.
    if not engine._config.dynamic_leaf_chunk_enabled:
        return False
    if state.force_overflow:
        return True
    if (not state.deferred_maintenance_active and 0 < engine.threshold_tokens
            and state.estimated_active_tokens < engine.threshold_tokens):
        return False
    leading = engine._leading_anchor_count(state.working_messages)
    tail = engine._fresh_tail_start(state.working_messages)
    if tail <= leading:
        return False
    raw_tokens = count_messages_tokens(state.pressure_messages[leading:tail])
    return (raw_tokens >= engine._working_leaf_chunk_tokens(raw_tokens)
            or (state.deferred_maintenance_active and state.critical_budget_pressure))


def _plan_input(engine, state, leaf, dependent_ids):
    def ignore_sweep_clock(_step, _started):
        return float("-inf")

    working = state.working_messages
    leading = leaf.candidate_start = leaf.leading_anchor_count = engine._leading_anchor_count(working)
    leaf.fresh_tail_start = engine._fresh_tail_start(working)
    leaf.publication_excluded_store_ids = engine._get_store_ids_for_messages(working[:leading]) if leading else []
    if leaf.fresh_tail_start <= leading:
        if engine._maybe_engage_fresh_tail_pressure_yield(state.pressure_messages, state.observed_prompt_tokens, 0):
            return False
        leaf.hidden_backlog = engine._store_complete_backlog(working, leading, leaf.copy_lookup)
        if not leaf.hidden_backlog:
            return False
    if leading < leaf.fresh_tail_start:
        head = working[leading]
        occurrences = engine._compress_occurrences
        scaffold = (engine._is_replayed_context_scaffold_message(head) if occurrences is None else
                    occurrences.get(id(head), (None, ()))[1] is None)
        if scaffold:
            return False
    if engine._filter_leaf_backlog(state, leaf, dependent_ids, ignore_sweep_clock)[0] != "next":
        return False
    if engine._select_leaf_candidate(state, leaf, dependent_ids)[0] != "next" or leaf.prepared is not None:
        return False
    return engine._prepare_leaf_input(state, leaf, dependent_ids, ignore_sweep_clock)[0] == "next"


@dataclass
class _Speculation:
    owner: "ForegroundPrefetch"
    attempt: object = None
    model: str = ""
    deadline: float = 0.0
    started: bool = False
    activity: object = None
    activity_lock: Lock = field(default_factory=Lock)
    timer: Timer | None = None

    def begin(self, budget, route_key, timeout, spend_guard):
        global _ACTIVE_WORKERS

        # Share the slot the foreground already acquired. Read the current
        # route estimate here, after the worker has reached the call boundary.
        with self.owner.lock:
            if self.owner.disabled or (spend_guard is not None and not budget.slot_taken):
                raise SweepBudgetExhausted("speculative summary unavailable")
            budget.admit(route_key)
            now = time.monotonic()
            self.deadline = budget.summary_deadline()
            if timeout is not None:
                self.deadline = min(self.deadline, now + timeout)
            if self.deadline <= now:
                raise SweepBudgetExhausted("speculative summary unavailable")
            with _WORKER_LOCK:
                # Count even timed-out providers until they physically return.
                # One slot stays available for the foreground call.
                if self.owner._worker_capacity() <= 0:
                    raise SweepBudgetExhausted("speculative summary capacity unavailable")
                _ACTIVE_WORKERS += 1
                self.started = True
            self.activity = leaf_prep.compress_in_flight(_PREFETCH_ACTIVITY)
            self.activity.__enter__()
            self.timer = Timer(max(0.0, self.deadline - time.monotonic()) + _PREPARATION_GRACE,
                               self.release_preparation)
            self.timer.daemon = True
            self.timer.start()
            remaining = self.deadline - time.monotonic()
            if remaining <= 0:
                raise SweepBudgetExhausted("speculative summary unavailable")
            self.owner.planned += 1
            return remaining

    def release_preparation(self):
        # A provider may ignore its deadline. Release only the preparation
        # exclusion here, independently of the pass and worker capacity.
        with self.activity_lock:
            if self.activity is not None:
                self.activity.__exit__(None, None, None)
                self.activity = None

    def finish(self):
        global _ACTIVE_WORKERS

        if self.started:
            if self.timer is not None:
                self.timer.cancel()
            self.release_preparation()
            with _WORKER_LOCK:
                _ACTIVE_WORKERS -= 1


class ForegroundPrefetch:
    def __init__(self, width, host_width=None):
        self.width = width
        self.host_width = host_width
        self.lock = Lock()
        self.pool = None
        self.jobs = {}
        self.pending = []
        self.disabled = False
        self.planned = self.hits = 0

    @classmethod
    def for_config(cls, config, hermes_home):
        configured_width = getattr(config, "foreground_prefetch_width", 1)
        if configured_width <= 1:
            return None
        if getattr(config, "extraction_enabled", False):
            # The active pass binds the engine even when config is shared by several engines.
            from .compaction import _compaction_binding_check

            engine, _ = _compaction_binding_check.get()
            if engine is not None and not getattr(engine, "_foreground_prefetch_extraction_logged", False):
                engine._foreground_prefetch_extraction_logged = True
                logger.info(
                    "LCM foreground prefetch: off while decision extraction is on "
                    "(width forced to 1; configured width=%d)", configured_width,
                )
            return None
        width, host_width = _widths(configured_width, hermes_home)
        return cls(width, host_width) if width > 1 else None

    def _worker_capacity(self):
        # Call under _WORKER_LOCK. Width limits speculative workers; the
        # configured host limit also counts the background preparer.
        capacity = self.width - 1 - _ACTIVE_WORKERS
        if self.host_width is not None:
            capacity = min(capacity, self.host_width - 1 - _ACTIVE_WORKERS - _ACTIVE_PREPARATIONS)
        return capacity

    def prepare(self, engine, state, leaf, dependent_ids):
        self.pending = []
        if self.disabled or state.budget.catchup_open:
            return
        with _WORKER_LOCK:
            capacity = self._worker_capacity()
        limit = min(capacity, state.max_leaf_passes - state.leaf_passes - 1)
        if limit > 0:
            self.pending = plan_successors(engine, state, leaf, dependent_ids, limit)

    def _start(self, budget, breaker, spend_guard, *, reserved=0):
        pending, self.pending = self.pending, []
        with self.lock:
            if self.disabled or not pending or budget.catchup_open:
                return
            if self.pool is None:
                try:
                    self.pool = ThreadPoolExecutor(max_workers=self.width - 1, thread_name_prefix="lcm-foreground-prefetch")
                except Exception:
                    self.disabled = True
                    return
            run = profile_bound(self._run)
            for request in pending:
                if len(self.jobs) + reserved >= self.width - 1:
                    break
                key = _key(request)
                if key not in self.jobs:
                    # The pass fields are private to each worker. The shared
                    # route history synchronizes reads with foreground samples.
                    local_budget = copy.copy(budget)
                    local_budget.progress = "leaf"
                    local_budget.prefetch = None
                    request["fallback_models"] = tuple(request["fallback_models"] or ())
                    try:
                        self.jobs[key] = self.pool.submit(run, request, local_budget, breaker, spend_guard)
                    except Exception:
                        self.disabled = True
                        break

    def _run(self, request, budget, breaker, spend_guard):
        speculation = budget.speculation = _Speculation(self)
        _summary_call.speculative = True
        try:
            result = summarize_with_escalation(
                **request, timeout=budget.configured_timeout, budget=budget,
                circuit_breaker=breaker, spend_guard=spend_guard,
            )
            if speculation.attempt is None:
                raise _PlanDeclined()
            with self.lock:
                return None if self.disabled else (result, speculation)
        except SweepBudgetExhausted:
            if speculation.started:
                self.stop()
            return None
        except BaseException:
            self.stop()
            return None
        finally:
            speculation.finish()
            _summary_call.speculative = False

    def has_candidates(self, budget):
        return (bool(self.jobs) and not self.disabled and not budget.catchup_open
                and time.monotonic() <= budget.summary_deadline())

    def reserve_leaf(self, engine, state, leaf, dependent_ids):
        """Resolve a matching paid-for result before a refused iteration runs live selection."""
        def preview(shadow, preview_state, ids):
            preview_leaf = type(leaf)()
            if not _plan_input(shadow, preview_state, preview_leaf, ids):
                return None
            if any(owner._conn.refused for owner in (shadow._store, shadow._dag, shadow._lifecycle)):
                return None
            return _prediction_request(shadow, preview_state, preview_leaf)

        request = _plan_read_only(engine, state, dependent_ids, preview)
        if request is None:
            return None
        key = _key(request)
        future = self.jobs.pop(key, None)
        if future is None:
            return None
        breaker = engine._summary_circuit_breaker
        cached = self._wait_for_prediction(key, future, state.budget, breaker, prediction_only=True)
        with self.lock:
            return (key, cached) if self._can_replay(key, cached, state.budget, breaker) else None

    def confirm_leaf(self, engine, state, leaf):
        """Check the actual selection again before extraction or payload writes."""
        key, cached = leaf.prediction
        try:
            request = _prediction_request(engine, state, leaf)
        except Exception:
            return None
        with self.lock:
            if request is not None and _key(request) == key and self._can_replay(
                key, cached, state.budget, engine._summary_circuit_breaker,
            ):
                return cached
        return None

    def replay_leaf(self, engine, key, cached, budget):
        breaker = engine._summary_circuit_breaker
        provenance = {}
        with self.lock:
            if not self._can_replay(key, cached, budget, breaker):
                return None
            (summary, level), speculation = cached
            self._replay(speculation, budget, breaker, provenance)
            self.hits += 1
        return summary, level, provenance["model"]

    def _wait_for_prediction(self, key, future, budget, breaker, primary_route=None, *, prediction_only=False):
        route = self._eligible_model(key, breaker)
        host_deadline = float("inf") if future.done() else _active_host_stream_deadline()
        now = time.monotonic()
        wait = 0.0
        if route is not None:
            cutoff = budget.latest_summary_start(route)
            if primary_route is not None:
                cutoff = min(cutoff, budget.latest_summary_start(primary_route))
            # Past the direct cutoff the cache is the only way this leaf
            # can finish. Otherwise preserve time for the direct fallback.
            deadline = budget.summary_deadline() if prediction_only or now > cutoff else cutoff - _DIRECT_CALL_HEADROOM
            wait = min(deadline, host_deadline) - now
        try:
            cached = future.result(timeout=max(0.0, wait))
        except Exception:
            self.stop()
            return None
        if time.monotonic() > host_deadline:
            self.stop()
            return None
        return cached

    def _can_replay(self, key, cached, budget, breaker):
        return (cached is not None and not self.disabled
                and self._eligible_model(key, breaker) == cached[1].model
                and time.monotonic() <= budget.summary_deadline())

    def summarize(self, summarize, *, budget, circuit_breaker, spend_guard, provenance, primary_route=None, **kwargs):
        arguments = dict(budget=budget, circuit_breaker=circuit_breaker, spend_guard=spend_guard, provenance=provenance)
        if self.disabled or budget.catchup_open:
            if primary_route is not None:
                budget.admit(primary_route)
            return summarize(**arguments, **kwargs)

        key = _key(kwargs)
        future = self.jobs.pop(key, None)
        if future is not None:
            if not future.done() and self.jobs:
                self._start(budget, circuit_breaker, spend_guard, reserved=1)
            cached = self._wait_for_prediction(key, future, budget, circuit_breaker, primary_route)
            with self.lock:
                if self._can_replay(key, cached, budget, circuit_breaker):
                    result, speculation = cached
                    self._replay(speculation, budget, circuit_breaker, provenance)
                    self.hits += 1
                    return result
            if cached is not None or self.jobs:
                self.stop()
        elif self.jobs:
            # A rescue or a different selection invalidated this window. A
            # fresh window could repeatedly waste calls on the same pass.
            self.stop()
        if primary_route is not None:
            budget.admit(primary_route)
        return summarize(
            **arguments, **kwargs,
            on_admitted=lambda: self._start(budget, circuit_breaker, spend_guard),
        )

    @staticmethod
    def _eligible_model(key, breaker):
        return next((model for model in key[4] if breaker is None or breaker.allows(model, prune=False)), None)

    @staticmethod
    def _replay(speculation, budget, breaker, provenance):
        attempt, model = speculation.attempt, speculation.model
        _summary_call.route, _summary_call.error, _summary_call.contract = (
            dict(attempt.route), attempt.error, attempt.contract,
        )
        _summary_call.stream_deadline = None
        if breaker is not None:
            if attempt.route:
                breaker.note_route(model, attempt.route)
            breaker.record_success(model)
        provenance["model"] = model
        started, ended = attempt.timing.started, attempt.timing.ended
        budget.estimates.record_call(model, ended - started)
        budget.first_call_started = min(budget.first_call_started if budget.first_call_started is not None else started, started)
        budget.last_call_ended = max(budget.last_call_ended if budget.last_call_ended is not None else ended, ended)

    def stop(self):
        with self.lock:
            self.disabled = True

    def discard(self):
        self.stop()
        if self.pool is not None:
            self.pool.shutdown(wait=False, cancel_futures=True)
            self.pool = None
        self.jobs.clear()
        self.pending.clear()

    def close(self):
        self.discard()
        logger.info("LCM foreground prefetch: width=%d planned=%d hits=%d wasted=%d",
                    self.width, self.planned, self.hits, self.planned - self.hits)
