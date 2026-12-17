"""Process-wide registry of active LCM runtime clones by session/lane.

Isolated from ``engine.py`` (WS5 seam): LCM clones register their own
session/conversation binding so post-turn ingest can follow the active clone
instead of the process-wide plugin singleton. The lock and the two weak
registries live here alongside the pure resolver/matcher helpers that read
them. ``engine.py`` imports the shared lock, the two registries, the removal
helper, and the public ``resolve_active_lcm_engine`` entry point; the binding
methods on ``LCMEngine`` mutate the same shared objects by reference.
"""

from __future__ import annotations

from contextvars import ContextVar
import logging
import threading
import time
import weakref
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable

from .plugin_identity import is_lcm_engine_name

logger = logging.getLogger(__name__)

_ACTIVE_ENGINE_REGISTRY_LOCK = threading.RLock()
_ACTIVE_ENGINE_COLD_START_LOCK = threading.RLock()
_ACTIVE_ENGINES_BY_SESSION_ID = weakref.WeakValueDictionary()
_ACTIVE_ENGINES_BY_CONVERSATION_ID = weakref.WeakValueDictionary()
_LIVE_UNLOAD_GROUPS_LOCK = threading.Lock()
_LIVE_UNLOAD_GROUPS: set["EngineUnloadGroup"] = set()
_CURRENT_UNLOAD_GROUP: ContextVar["EngineUnloadGroup | None"] = ContextVar(
    "lcm_current_unload_group", default=None,
)


def _unload_deadline_seconds() -> float:
    from .config import lcm_env_get

    raw = lcm_env_get("LCM_SHUTDOWN_COMPACTION_WAIT_S", "")
    if raw:
        try:
            value = float(raw)
            if value >= 0:
                return value
        except ValueError:
            pass
    return 5.0


class EngineUnloadGroup:
    """Own one plugin registration's engines, workers, and shared-deadline unload."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.closing = threading.Event()
        self.unloaded = threading.Event()
        self._engines: "weakref.WeakSet[Any]" = weakref.WeakSet()
        self._workers: dict[threading.Thread, Callable[[], None] | None] = {}
        self._unload_started = False
        with _LIVE_UNLOAD_GROUPS_LOCK:
            _LIVE_UNLOAD_GROUPS.add(self)

    @classmethod
    def for_engine(cls, engine: Any) -> "EngineUnloadGroup | None":
        group = getattr(engine, "_unload_group", None) if engine is not None else None
        return group if isinstance(group, cls) else None

    @classmethod
    def current(cls, engine: Any = None) -> "EngineUnloadGroup | None":
        group = cls.for_engine(engine)
        if group is not None:
            return group
        active = _CURRENT_UNLOAD_GROUP.get()
        return active if isinstance(active, cls) else None

    def register_engine(self, engine: Any) -> bool:
        with self._lock:
            if self.closing.is_set():
                return False
            self._engines.add(engine)
            engine._unload_group = self
            return True

    def start_worker(
        self,
        worker: threading.Thread,
        *,
        cancel: Callable[[], None] | None = None,
    ) -> bool:
        with self._lock:
            if self.closing.is_set():
                return False
            self._workers[worker] = cancel
        try:
            worker.start()
        except BaseException:
            with self._lock:
                self._workers.pop(worker, None)
            raise
        return True

    def finish_worker(self, worker: threading.Thread) -> None:
        with self._lock:
            self._workers.pop(worker, None)

    def unload(self) -> None:
        """Release this registration's workers and physical handles within one shared deadline."""
        with self._lock:
            if self._unload_started:
                already_done = self.unloaded.is_set()
                wait_event = self.unloaded
            else:
                self._unload_started = True
                self.closing.set()
                already_done = False
                wait_event = None
                engines = list(self._engines)
                workers = list(self._workers.items())
        if wait_event is not None:
            if not already_done:
                wait_event.wait(timeout=_unload_deadline_seconds())
            return

        with _LIVE_UNLOAD_GROUPS_LOCK:
            _LIVE_UNLOAD_GROUPS.discard(self)

        deadline = time.monotonic() + _unload_deadline_seconds()

        def remaining() -> float:
            return max(0.0, deadline - time.monotonic())

        try:
            opened_paths: set[str] = set()
            for engine in engines:
                begin = getattr(engine, "_begin_plugin_unload", None)
                if callable(begin):
                    try:
                        opened_path = begin()
                        if opened_path:
                            opened_paths.add(opened_path)
                    except Exception:
                        logger.debug("LCM begin plugin unload failed", exc_info=True)

            # Cancel and drain active deadline workers registered under this group.
            for worker, cancel in workers:
                if callable(cancel):
                    try:
                        cancel()
                    except Exception:
                        pass
            for worker, _cancel in workers:
                if worker.is_alive() and worker is not threading.current_thread():
                    worker.join(remaining())

            # Drain registration-owned live delegated-child stores.
            from . import aux_session, db_bootstrap, leaf_prep, maintenance_scheduler, retrieval_core

            aux_session.drain_live_child_stores_for_owner(self, remaining())

            # Retire per-engine rollup & embedding maintenance, and drain already-accepted host recovery.
            for engine in engines:
                emb_owner = getattr(engine, "_embedding_maintenance_owner", None)
                if emb_owner is not None:
                    maintenance_scheduler._EMBEDDING_MAINTENANCE_SCHEDULER.retire_owner(
                        emb_owner, timeout=remaining(),
                    )
                rollup_owner = getattr(engine, "_rollup_maintenance_owner", None)
                if rollup_owner is not None:
                    maintenance_scheduler._ROLLUP_MAINTENANCE_SCHEDULER.retire_owner(
                        rollup_owner, timeout=remaining(),
                    )
                recovery_owner = getattr(engine, "_host_recovery_owner", None)
                if recovery_owner is not None:
                    maintenance_scheduler._HOST_ROW_RECOVERY_SCHEDULER.drain_owner(
                        recovery_owner, timeout=remaining(),
                    )
                assertion_idle = getattr(engine, "_assertion_extraction_idle", None)
                if assertion_idle is not None and not assertion_idle.is_set():
                    assertion_idle.wait(remaining())

            if opened_paths:
                leaf_prep.wait_idle_for_paths(opened_paths, remaining())
                db_bootstrap.join_background_db_workers_for_paths(opened_paths, remaining())

            retrieval_core.retire_vector_stores_for_owner(self, timeout=remaining())

            # Release physical SQLite handles on every owned engine without shutting down its logical state.
            for engine in engines:
                release = getattr(engine, "_unload_release_connections", None)
                if callable(release):
                    try:
                        release(deadline=deadline)
                    except Exception:
                        logger.warning("LCM plugin unload handle release failed", exc_info=True)

            # When no live registration remains in this module, stop idle daemon threads and atexit hooks.
            with _LIVE_UNLOAD_GROUPS_LOCK:
                module_idle = not _LIVE_UNLOAD_GROUPS
            if module_idle:
                stop_wait = min(0.25, max(0.05, remaining()))
                for scheduler in (
                    maintenance_scheduler._ROLLUP_MAINTENANCE_SCHEDULER,
                    maintenance_scheduler._HOST_ROW_RECOVERY_SCHEDULER,
                    maintenance_scheduler._EMBEDDING_MAINTENANCE_SCHEDULER,
                ):
                    scheduler.stop_if_idle(timeout=stop_wait)
                leaf_prep.stop_if_idle(timeout=stop_wait)
                maintenance_scheduler._unregister_exit_hooks_if_idle()
        finally:
            self.unloaded.set()


class ActiveEngineUseStatus(str, Enum):
    """Terminal result of one stable active-engine use attempt."""

    USED = "used"
    ENGINE_NOT_RESIDENT = "engine_not_resident"
    RESIDENT_ENGINE_CONFLICT = "resident_engine_conflict"
    BINDING_CHANGED = "binding_changed"
    CLOSED_ENGINE = "closed_engine"
    BUSY = "busy"
    UNSUPPORTED_ENGINE = "unsupported_engine"
    REENTRANT_LIFECYCLE = "reentrant_lifecycle"


@dataclass(frozen=True)
class ActiveEngineUseResult:
    status: ActiveEngineUseStatus
    value: Any = None

    @property
    def used(self) -> bool:
        return self.status is ActiveEngineUseStatus.USED


def _is_usable_lcm_engine(engine: Any) -> bool:
    return bool(
        engine is not None
        and is_lcm_engine_name(getattr(engine, "name", None))
        and hasattr(engine, "ingest")
    )


def _engine_matches_session_binding(engine: Any, session_id: str) -> bool:
    return bool(
        _is_usable_lcm_engine(engine)
        and session_id
        and str(getattr(engine, "_session_id", "") or "") == session_id
    )


def _engine_matches_conversation_binding(engine: Any, conversation_id: str) -> bool:
    return bool(
        _is_usable_lcm_engine(engine)
        and conversation_id
        and str(getattr(engine, "_conversation_id", "") or "") == conversation_id
    )


def _engine_matches_foreground_binding(
    engine: Any,
    session_id: str,
    conversation_id: str,
) -> bool:
    """Return whether an engine's operator-facing foreground matches the lane.

    A stateless/ignored side channel can temporarily own the engine's bound
    session while ``current_session_id`` and ``current_conversation_id`` keep
    pointing at the foreground conversation. The direct registries intentionally
    follow the bound session for ingest dispatch, so operator commands need this
    bounded fallback scan to recover the same clone without rebinding it.
    """
    if not _is_usable_lcm_engine(engine) or not (session_id or conversation_id):
        return False
    try:
        foreground_session_id = str(
            getattr(engine, "current_session_id", "") or ""
        )
        foreground_conversation_id = str(
            getattr(engine, "current_conversation_id", "") or ""
        )
    except Exception:
        return False
    return bool(
        (not session_id or foreground_session_id == session_id)
        and (
            not conversation_id
            or foreground_conversation_id == conversation_id
        )
    )


def _remove_registry_entries_for_engine(
    engine: Any,
    *,
    keep_session_id: str = "",
    keep_conversation_id: str = "",
) -> None:
    for registered_session_id, registered_engine in list(_ACTIVE_ENGINES_BY_SESSION_ID.items()):
        if registered_engine is engine and registered_session_id != keep_session_id:
            _ACTIVE_ENGINES_BY_SESSION_ID.pop(registered_session_id, None)
    for registered_conversation_id, registered_engine in list(
        _ACTIVE_ENGINES_BY_CONVERSATION_ID.items()
    ):
        if registered_engine is engine and registered_conversation_id != keep_conversation_id:
            _ACTIVE_ENGINES_BY_CONVERSATION_ID.pop(registered_conversation_id, None)


def resolve_active_lcm_engine(session_id: str = "", conversation_id: str = "") -> Any:
    """Return a point-in-time LCM runtime clone bound to a session/lane.

    Hermes passes ``post_llm_call`` hooks session/lane ids, not the active
    per-agent context engine (v1.0.3 ``agent/turn_finalizer.py``). LCM
    clones register their own session binding when ``on_session_start`` runs so
    post-turn ingest can still follow the active clone instead of rebinding the
    process-wide plugin singleton. Mutation callers must use
    ``use_active_lcm_engine`` so the binding is revalidated while the selected
    engine cannot be rebound or closed.
    """
    session_id = str(session_id or "")
    conversation_id = str(conversation_id or "")
    with _ACTIVE_ENGINE_REGISTRY_LOCK:
        if session_id:
            engine = _ACTIVE_ENGINES_BY_SESSION_ID.get(session_id)
            if _engine_matches_session_binding(engine, session_id):
                return engine
            if engine is not None:
                _ACTIVE_ENGINES_BY_SESSION_ID.pop(session_id, None)
        if conversation_id:
            engine = _ACTIVE_ENGINES_BY_CONVERSATION_ID.get(conversation_id)
            conversation_matches = _engine_matches_conversation_binding(
                engine,
                conversation_id,
            )
            session_matches = not session_id or _engine_matches_session_binding(
                engine,
                session_id,
            )
            if conversation_matches and session_matches:
                return engine
            if engine is not None and not conversation_matches:
                _ACTIVE_ENGINES_BY_CONVERSATION_ID.pop(conversation_id, None)
        # Direct lookups above follow the engine's actively-bound ingest lane.
        # If that lane is a side channel, find the same engine by its stable
        # operator-facing foreground view. Registry size is bounded by live
        # AIAgent clones and values are weak, so this scan does not retain stale
        # runtimes or grow with historical sessions.
        seen: set[int] = set()
        for engine in (
            list(_ACTIVE_ENGINES_BY_SESSION_ID.values())
            + list(_ACTIVE_ENGINES_BY_CONVERSATION_ID.values())
        ):
            engine_id = id(engine)
            if engine_id in seen:
                continue
            seen.add(engine_id)
            if _engine_matches_foreground_binding(
                engine,
                session_id,
                conversation_id,
            ):
                return engine
    return None


def has_resident_lcm_engine() -> bool:
    """Return whether any live LCM runtime is currently registered."""
    with _ACTIVE_ENGINE_REGISTRY_LOCK:
        return bool(
            list(_ACTIVE_ENGINES_BY_SESSION_ID.values())
            or list(_ACTIVE_ENGINES_BY_CONVERSATION_ID.values())
        )


def live_bound_session_ids() -> set[str]:
    """Session ids the active-engine registry lists for this process (#753).

    Empty-lifecycle GC must not delete the row of a session another clone in
    this process has bound but not ingested into yet. The registry holds only
    live engines (weak values; shutdown and profile switches unregister), so
    rows left by dead processes or shut-down engines stay collectable. It keeps
    one engine per session id (the last to bind): if two engines bind the same
    id and the later one moves on, the earlier one's id is not listed.
    """
    with _ACTIVE_ENGINE_REGISTRY_LOCK:
        return {
            str(session_id)
            for session_id, engine in list(_ACTIVE_ENGINES_BY_SESSION_ID.items())
            if session_id and engine is not None
        }


def _binding_still_selects(
    engine: Any,
    *,
    session_id: str,
    conversation_id: str,
) -> bool:
    """Revalidate with the resolver's established session-first semantics."""
    with _ACTIVE_ENGINE_REGISTRY_LOCK:
        if session_id:
            return bool(
                _ACTIVE_ENGINES_BY_SESSION_ID.get(session_id) is engine
                and _engine_matches_session_binding(engine, session_id)
            )
        if conversation_id:
            return bool(
                _ACTIVE_ENGINES_BY_CONVERSATION_ID.get(conversation_id) is engine
                and _engine_matches_conversation_binding(engine, conversation_id)
            )
    return False


def use_active_lcm_engine(
    operation,
    *,
    session_id: str = "",
    conversation_id: str = "",
    timeout: float | None = 5.0,
) -> ActiveEngineUseResult:
    """Resolve and use one engine while its validated binding stays stable."""
    session_id = str(session_id or "")
    conversation_id = str(conversation_id or "")
    engine = resolve_active_lcm_engine(
        session_id=session_id,
        conversation_id=conversation_id,
    )
    if engine is None:
        return ActiveEngineUseResult(ActiveEngineUseStatus.ENGINE_NOT_RESIDENT)
    run_stably = getattr(engine, "_run_stably", None)
    if not callable(run_stably):
        return ActiveEngineUseResult(ActiveEngineUseStatus.UNSUPPORTED_ENGINE)
    return run_stably(
        operation,
        validate=lambda selected: _binding_still_selects(
            selected,
            session_id=session_id,
            conversation_id=conversation_id,
        ),
        timeout=timeout,
    )


def use_lcm_engine(
    engine: Any,
    operation,
    *,
    timeout: float | None = 5.0,
) -> ActiveEngineUseResult:
    """Use a host-supplied or cold prototype engine with stable lifetime."""
    if not _is_usable_lcm_engine(engine):
        return ActiveEngineUseResult(ActiveEngineUseStatus.UNSUPPORTED_ENGINE)
    run_stably = getattr(engine, "_run_stably", None)
    if not callable(run_stably):
        return ActiveEngineUseResult(ActiveEngineUseStatus.UNSUPPORTED_ENGINE)
    return run_stably(operation, timeout=timeout)


def use_cold_lcm_engine(
    engine: Any,
    operation,
    *,
    timeout: float | None = 5.0,
) -> ActiveEngineUseResult:
    """Use an unbound prototype only while no other runtime can register."""
    def claim_and_use(selected):
        with _ACTIVE_ENGINE_COLD_START_LOCK:
            if has_resident_lcm_engine():
                return ActiveEngineUseResult(
                    ActiveEngineUseStatus.RESIDENT_ENGINE_CONFLICT
                )
            if str(getattr(selected, "_session_id", "") or ""):
                return ActiveEngineUseResult(ActiveEngineUseStatus.BINDING_CHANGED)
            return ActiveEngineUseResult(
                ActiveEngineUseStatus.USED,
                operation(selected),
            )

    outer = use_lcm_engine(engine, claim_and_use, timeout=timeout)
    return outer.value if outer.used else outer
