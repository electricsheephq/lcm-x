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
import math
import os
from pathlib import Path
import sqlite3
import sys
import threading
import time
import types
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
_MODULE_BY_SESSION_SENTINEL = _ACTIVE_ENGINES_BY_SESSION_ID
_MODULE_BY_CONVERSATION_SENTINEL = _ACTIVE_ENGINES_BY_CONVERSATION_ID
_ACTIVE_ENGINES_BY_HOME_SESSION_ID = weakref.WeakValueDictionary()
_ACTIVE_ENGINES_BY_HOME_CONVERSATION_ID = weakref.WeakValueDictionary()
_MODULE_BY_HOME_SESSION_SENTINEL = _ACTIVE_ENGINES_BY_HOME_SESSION_ID
_MODULE_BY_HOME_CONVERSATION_SENTINEL = _ACTIVE_ENGINES_BY_HOME_CONVERSATION_ID
_LIVE_UNLOAD_GROUPS_LOCK = threading.Lock()
_LIVE_UNLOAD_GROUPS: set["EngineUnloadGroup"] = set()
_COMPLETED_UNLOAD_GROUPS = 0
_CURRENT_UNLOAD_GROUP: ContextVar["EngineUnloadGroup | None"] = ContextVar(
    "lcm_current_unload_group", default=None,
)
_ENGINE_MANAGER_REGISTRIES: "weakref.WeakKeyDictionary[Any, _ManagerEngineRegistry]" = weakref.WeakKeyDictionary()


def _normalize_home_path(value: Any) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    expanded = os.path.expandvars(os.path.expanduser(raw))
    try:
        return str(Path(expanded).resolve())
    except OSError:
        return os.path.abspath(expanded)


def _engine_home_key(engine: Any) -> str:
    return _normalize_home_path(getattr(engine, "_hermes_home", ""))


class _UnloadedDatabaseMissingError(sqlite3.OperationalError):
    """Raised when a late call on an unloaded engine finds its database removed."""

    _lcm_unloaded_db_missing = True


class _ManagerEngineRegistry:
    """Cross-generation weak engine registry scoped to one host PluginManager."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.cold_start_lock = threading.RLock()
        self.by_session: "weakref.WeakValueDictionary[str, Any]" = weakref.WeakValueDictionary()
        self.by_conversation: "weakref.WeakValueDictionary[str, Any]" = weakref.WeakValueDictionary()
        self.by_home_session: "weakref.WeakValueDictionary[tuple[str, str], Any]" = weakref.WeakValueDictionary()
        self.by_home_conversation: "weakref.WeakValueDictionary[tuple[str, str], Any]" = weakref.WeakValueDictionary()
        self.pending_tail_engines: "weakref.WeakSet[Any]" = weakref.WeakSet()
        lock, all_regs = _all_manager_registries_store()
        with lock:
            all_regs.add(self)


_ENGINE_REGISTRY_STATE = "_lcm_x_engine_registry_state"


def _engine_registry_state() -> types.ModuleType:
    """Return the process-wide private state module shared across plugin reloads."""
    state = sys.modules.get(_ENGINE_REGISTRY_STATE)
    if state is None:
        state = types.ModuleType(_ENGINE_REGISTRY_STATE)
        state.lock = threading.RLock()
        state.by_manager = weakref.WeakKeyDictionary()
        state.all_registries = weakref.WeakSet()
        state = sys.modules.setdefault(_ENGINE_REGISTRY_STATE, state)
    return state


def _all_manager_registries_store() -> tuple[threading.RLock, "weakref.WeakSet[_ManagerEngineRegistry]"]:
    state = _engine_registry_state()
    return state.lock, state.all_registries


def _manager_registry_store() -> tuple[threading.RLock, "weakref.WeakKeyDictionary[Any, dict[str, _ManagerEngineRegistry]]"]:
    state = _engine_registry_state()
    return state.lock, state.by_manager


def manager_engine_registry(ctx: Any) -> _ManagerEngineRegistry | None:
    """Return the cross-generation registry for ``ctx._manager``, or ``None`` if absent.

    Real Hermes ``PluginManager`` instances are weak-referenceable, so their
    registry lives in a ``WeakKeyDictionary`` without adding any attributes to
    the host object. Non-weakref test doubles (such as ``SimpleNamespace``)
    fall back to a private per-plugin mapping on the mock object.
    """
    manager = getattr(ctx, "_manager", None) if ctx is not None else None
    if manager is None:
        return None
    plugin_key = str(getattr(ctx, "plugin_name", "") or "hermes-lcm-x")
    lock, store = _manager_registry_store()
    with lock:
        try:
            by_plugin = store.get(manager)
            if by_plugin is None:
                by_plugin = {}
                store[manager] = by_plugin
        except TypeError:
            by_plugin = getattr(manager, "_lcm_x_engine_registries", None)
            if not isinstance(by_plugin, dict):
                by_plugin = {}
                try:
                    setattr(manager, "_lcm_x_engine_registries", by_plugin)
                except Exception:
                    return None
        registry = by_plugin.get(plugin_key)
        if registry is None:
            registry = _ManagerEngineRegistry()
            by_plugin[plugin_key] = registry
        return registry


def bind_engine_manager_registry(engine: Any, registry: _ManagerEngineRegistry | None) -> None:
    """Associate ``engine`` with a cross-generation manager registry without touching ingest-traced state."""
    if engine is None or registry is None:
        return
    try:
        _ENGINE_MANAGER_REGISTRIES[engine] = registry
    except TypeError:
        pass
    try:
        engine._manager_registry = registry
    except Exception:
        pass


def engine_manager_registry(engine: Any) -> _ManagerEngineRegistry | None:
    if engine is None:
        return None
    try:
        found = _ENGINE_MANAGER_REGISTRIES.get(engine)
    except TypeError:
        found = None
    if found is not None:
        return found
    return getattr(engine, "_manager_registry", None)


def track_pending_tail_engine(engine: Any) -> None:
    registry = engine_manager_registry(engine)
    if registry is None:
        return
    with registry.lock:
        try:
            registry.pending_tail_engines.add(engine)
        except TypeError:
            pass


def untrack_pending_tail_engine(engine: Any) -> None:
    registry = engine_manager_registry(engine)
    if registry is None:
        return
    with registry.lock:
        try:
            registry.pending_tail_engines.discard(engine)
        except TypeError:
            pass


_UNLOAD_WAIT_MAX_S = 86400.0


def no_live_unload_groups() -> bool:
    """True when no active plugin registration remains in this module copy."""
    with _LIVE_UNLOAD_GROUPS_LOCK:
        return not _LIVE_UNLOAD_GROUPS


def has_completed_unload_and_no_live_groups() -> bool:
    """True only after at least one ctx.on_unload ran and no live registration remains."""
    with _LIVE_UNLOAD_GROUPS_LOCK:
        return _COMPLETED_UNLOAD_GROUPS > 0 and not _LIVE_UNLOAD_GROUPS


def _unload_deadline_seconds() -> float:
    from .config import _parse_float_env

    value = _parse_float_env("LCM_SHUTDOWN_COMPACTION_WAIT_S", 5.0)
    if not math.isfinite(value) or value < 0:
        return 5.0
    return min(value, _UNLOAD_WAIT_MAX_S)


class EngineUnloadGroup:
    """Own one plugin registration's engines, workers, and shared-deadline unload."""

    _is_lcm_unload_group = True

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.closing = threading.Event()
        self.unloaded = threading.Event()
        self._engines: "weakref.WeakSet[Any]" = weakref.WeakSet()
        self._strong_engines: list[Any] = []
        self._opened_db_paths: set[str] = set()
        self._workers: dict[threading.Thread, Callable[[], None] | None] = {}
        self._unload_started = False
        with _LIVE_UNLOAD_GROUPS_LOCK:
            _LIVE_UNLOAD_GROUPS.add(self)

    def record_opened_db_path(self, db_path: str) -> None:
        """Keep opened database identities at registration scope even if a clone is collected."""
        if not db_path or str(db_path).startswith(":memory:"):
            return
        with self._lock:
            self._opened_db_paths.add(str(db_path))

    @classmethod
    def for_engine(cls, engine: Any) -> "EngineUnloadGroup | None":
        group = getattr(engine, "_unload_group", None) if engine is not None else None
        if isinstance(group, cls) or getattr(group, "_is_lcm_unload_group", False) is True:
            return group
        return None

    @classmethod
    def current(cls, engine: Any = None) -> "EngineUnloadGroup | None":
        group = cls.for_engine(engine)
        if group is not None:
            return group
        active = _CURRENT_UNLOAD_GROUP.get()
        if isinstance(active, cls) or getattr(active, "_is_lcm_unload_group", False) is True:
            return active
        return None

    def register_engine(self, engine: Any) -> bool:
        with self._lock:
            if self.closing.is_set():
                return False
            try:
                self._engines.add(engine)
            except TypeError:
                if not any(existing is engine for existing in self._strong_engines):
                    self._strong_engines.append(engine)
            engine._unload_group = self
            return True

    def start_worker(
        self,
        worker: threading.Thread,
        *,
        cancel: Callable[[], None] | None = None,
        allow_after_unload: bool = True,
    ) -> bool:
        with self._lock:
            if self.closing.is_set():
                if not allow_after_unload:
                    return False
                # Unload is draining or finished; allow foreground read workers on
                # retained clones to run ephemerally under their caller's lease.
                worker.start()
                return True
            self._workers[worker] = cancel
            try:
                worker.start()
            except BaseException:
                self._workers.pop(worker, None)
                raise
            return True

    def finish_worker(self, worker: threading.Thread) -> None:
        with self._lock:
            self._workers.pop(worker, None)

    def schedule_host_recovery(self, scheduler: Any, key: tuple[str, str], job: Callable[[], None]) -> bool:
        """Enqueue host-row recovery owned by this group while live and self-draining after unload."""
        with self._lock:
            if not self.closing.is_set():
                return bool(scheduler.schedule(key, job, owner=self))
            unloaded = self.unloaded.is_set()

        def _run_and_release() -> None:
            try:
                job()
            finally:
                if has_completed_unload_and_no_live_groups():
                    scheduler.stop_if_idle(timeout=0.0)

        scheduled = bool(
            scheduler.schedule(
                key,
                _run_and_release,
                owner=None if unloaded else self,
                allow_closing=not unloaded,
            )
        )
        if scheduled and self.unloaded.is_set() and has_completed_unload_and_no_live_groups():
            scheduler.stop_if_idle(timeout=0.0)
        return scheduled

    def detach(self) -> None:
        """Disassociate tracked engines when a host lacks or rejects ``ctx.on_unload``."""
        with self._lock:
            engines = list(self._engines) + list(self._strong_engines)
            self._engines.clear()
            self._strong_engines.clear()
        with _LIVE_UNLOAD_GROUPS_LOCK:
            _LIVE_UNLOAD_GROUPS.discard(self)
        for engine in engines:
            if getattr(engine, "_unload_group", None) is self:
                engine._unload_group = None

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
                engines = list(self._engines) + list(self._strong_engines)
                self._strong_engines.clear()
                opened_paths = set(self._opened_db_paths)
                workers = list(self._workers.items())
        if wait_event is not None:
            if not already_done:
                wait_event.wait(timeout=_unload_deadline_seconds())
            return

        global _COMPLETED_UNLOAD_GROUPS
        with _LIVE_UNLOAD_GROUPS_LOCK:
            _LIVE_UNLOAD_GROUPS.discard(self)
            _COMPLETED_UNLOAD_GROUPS += 1

        deadline = time.monotonic() + _unload_deadline_seconds()

        def remaining() -> float:
            return max(0.0, deadline - time.monotonic())

        try:
            for engine in engines:
                begin = getattr(engine, "_begin_plugin_unload", None)
                if callable(begin):
                    try:
                        opened = begin(deadline=deadline)
                        if isinstance(opened, str):
                            if opened:
                                opened_paths.add(opened)
                        elif opened:
                            opened_paths.update(p for p in opened if p)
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
                if worker is not threading.current_thread():
                    try:
                        worker.join(remaining())
                    except RuntimeError:
                        pass

            from . import aux_session, db_bootstrap, leaf_prep, maintenance_scheduler, retrieval_core

            # Drop queued registration-owned leaf prep immediately without disturbing sibling registrations.
            leaf_prep.discard_for_owner(self)

            # Drain registration-owned live delegated-child stores before releasing engine handles.
            aux_session.drain_live_child_stores_for_owner(self, remaining())

            # Wait for active compactions / storage leases to finish and release physical SQLite
            # handles FIRST so in-flight compress() or lazy _bind_storage() cannot spawn new
            # background workers after we drain them.
            for engine in engines:
                release = getattr(engine, "_unload_release_connections", None)
                if callable(release):
                    try:
                        release(deadline=deadline)
                    except Exception:
                        logger.warning("LCM plugin unload handle release failed", exc_info=True)
                collect_paths = getattr(engine, "_opened_db_paths_for_unload", None)
                if callable(collect_paths):
                    opened_paths.update(p for p in collect_paths() if p)

            # Now drain all background workers (including any spawned by in-flight ops before they ended).
            maintenance_scheduler._HOST_ROW_RECOVERY_SCHEDULER.drain_owner(self, timeout=remaining())

            for engine in engines:
                emb_owners: list[Any] = []
                for snap_owner in list(getattr(engine, "_unloading_embedding_owners", ()) or ()):
                    if snap_owner is not None and not any(o is snap_owner for o in emb_owners):
                        emb_owners.append(snap_owner)
                cur_emb_owner = getattr(engine, "_embedding_maintenance_owner", None)
                if cur_emb_owner is not None and not any(o is cur_emb_owner for o in emb_owners):
                    emb_owners.append(cur_emb_owner)
                for emb_owner in emb_owners:
                    retired = maintenance_scheduler._EMBEDDING_MAINTENANCE_SCHEDULER.retire_owner(
                        emb_owner, timeout=remaining(),
                    )
                    if retired:
                        emb_lock = getattr(engine, "_embedding_maintenance_lock", None)
                        unloading = getattr(engine, "_unloading_embedding_owners", None)
                        if isinstance(unloading, list) and emb_lock is not None:
                            with emb_lock:
                                unloading[:] = [o for o in unloading if o is not emb_owner]
                rollup_owner = getattr(engine, "_rollup_maintenance_owner", None)
                if rollup_owner is not None:
                    maintenance_scheduler._ROLLUP_MAINTENANCE_SCHEDULER.retire_owner(
                        rollup_owner, timeout=remaining(),
                    )
                assertion_idle = getattr(engine, "_assertion_extraction_idle", None)
                if assertion_idle is not None and not assertion_idle.is_set():
                    assertion_idle.wait(remaining())

            leaf_prep.discard_for_owner(self)
            leaf_prep.wait_idle_for_owner(self, remaining())
            if opened_paths:
                db_bootstrap.join_background_db_workers_for_paths(opened_paths, remaining())

            retrieval_core.retire_vector_stores_for_owner(self, timeout=remaining())

            # Final non-blocking release pass in case a draining background worker touched an engine.
            for engine in engines:
                release = getattr(engine, "_unload_release_connections", None)
                if callable(release):
                    try:
                        release(deadline=deadline)
                    except Exception:
                        logger.debug("LCM plugin unload final release check failed", exc_info=True)

            # Final drain for any host-row recovery / unended catch-up queued during the drain window.
            maintenance_scheduler._HOST_ROW_RECOVERY_SCHEDULER.drain_owner(self, timeout=remaining())

            # When no live registration remains in this module, request idle worker exit and drop atexit hooks.
            with _LIVE_UNLOAD_GROUPS_LOCK:
                module_idle = not _LIVE_UNLOAD_GROUPS
            if module_idle:
                for scheduler in (
                    maintenance_scheduler._ROLLUP_MAINTENANCE_SCHEDULER,
                    maintenance_scheduler._HOST_ROW_RECOVERY_SCHEDULER,
                    maintenance_scheduler._EMBEDDING_MAINTENANCE_SCHEDULER,
                ):
                    scheduler.stop_if_idle(timeout=min(0.25, remaining()))
                leaf_prep.stop_if_idle(timeout=min(0.25, remaining()))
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


def _engine_matches_home(engine: Any, home_key: str) -> bool:
    if not home_key:
        return True
    return _engine_home_key(engine) == home_key


def _remove_entries_from_maps(
    engine: Any,
    *,
    by_session: "weakref.WeakValueDictionary",
    by_conversation: "weakref.WeakValueDictionary",
    by_home_session: "weakref.WeakValueDictionary",
    by_home_conversation: "weakref.WeakValueDictionary",
    keep_session_id: str = "",
    keep_conversation_id: str = "",
    keep_home_key: str = "",
) -> None:
    for registered_session_id, registered_engine in list(by_session.items()):
        if registered_engine is engine and registered_session_id != keep_session_id:
            by_session.pop(registered_session_id, None)
    for registered_conversation_id, registered_engine in list(by_conversation.items()):
        if registered_engine is engine and registered_conversation_id != keep_conversation_id:
            by_conversation.pop(registered_conversation_id, None)
    keep_home_session = (keep_home_key, keep_session_id) if (keep_home_key and keep_session_id) else None
    for key, registered_engine in list(by_home_session.items()):
        if registered_engine is engine and key != keep_home_session:
            by_home_session.pop(key, None)
    keep_home_conv = (keep_home_key, keep_conversation_id) if (keep_home_key and keep_conversation_id) else None
    for key, registered_engine in list(by_home_conversation.items()):
        if registered_engine is engine and key != keep_home_conv:
            by_home_conversation.pop(key, None)


def _remove_registry_entries_for_engine(
    engine: Any,
    *,
    keep_session_id: str = "",
    keep_conversation_id: str = "",
) -> None:
    home_key = _engine_home_key(engine)
    _remove_entries_from_maps(
        engine,
        by_session=_ACTIVE_ENGINES_BY_SESSION_ID,
        by_conversation=_ACTIVE_ENGINES_BY_CONVERSATION_ID,
        by_home_session=_ACTIVE_ENGINES_BY_HOME_SESSION_ID,
        by_home_conversation=_ACTIVE_ENGINES_BY_HOME_CONVERSATION_ID,
        keep_session_id=keep_session_id,
        keep_conversation_id=keep_conversation_id,
        keep_home_key=home_key,
    )


def register_engine_binding(engine: Any, session_id: str, conversation_id: str) -> None:
    """Register ``engine`` in the module registry and its cross-generation manager registry."""
    home_key = _engine_home_key(engine)
    mgr = engine_manager_registry(engine)
    if mgr is not None:
        # Global lock DAG: mgr.cold_start_lock -> _ACTIVE_ENGINE_COLD_START_LOCK
        # -> mgr.lock -> _ACTIVE_ENGINE_REGISTRY_LOCK (matches use_cold_lcm_engine).
        with mgr.cold_start_lock, _ACTIVE_ENGINE_COLD_START_LOCK, mgr.lock, _ACTIVE_ENGINE_REGISTRY_LOCK:
            _remove_entries_from_maps(
                engine,
                by_session=mgr.by_session,
                by_conversation=mgr.by_conversation,
                by_home_session=mgr.by_home_session,
                by_home_conversation=mgr.by_home_conversation,
                keep_session_id=session_id,
                keep_conversation_id=conversation_id,
                keep_home_key=home_key,
            )
            mgr.by_session[session_id] = engine
            if conversation_id:
                mgr.by_conversation[conversation_id] = engine
            if home_key:
                mgr.by_home_session[(home_key, session_id)] = engine
                if conversation_id:
                    mgr.by_home_conversation[(home_key, conversation_id)] = engine
            _remove_registry_entries_for_engine(
                engine,
                keep_session_id=session_id,
                keep_conversation_id=conversation_id,
            )
            _ACTIVE_ENGINES_BY_SESSION_ID[session_id] = engine
            if conversation_id:
                _ACTIVE_ENGINES_BY_CONVERSATION_ID[conversation_id] = engine
            if home_key:
                _ACTIVE_ENGINES_BY_HOME_SESSION_ID[(home_key, session_id)] = engine
                if conversation_id:
                    _ACTIVE_ENGINES_BY_HOME_CONVERSATION_ID[(home_key, conversation_id)] = engine
        return
    with _ACTIVE_ENGINE_COLD_START_LOCK, _ACTIVE_ENGINE_REGISTRY_LOCK:
        _remove_registry_entries_for_engine(
            engine,
            keep_session_id=session_id,
            keep_conversation_id=conversation_id,
        )
        _ACTIVE_ENGINES_BY_SESSION_ID[session_id] = engine
        if conversation_id:
            _ACTIVE_ENGINES_BY_CONVERSATION_ID[conversation_id] = engine
        if home_key:
            _ACTIVE_ENGINES_BY_HOME_SESSION_ID[(home_key, session_id)] = engine
            if conversation_id:
                _ACTIVE_ENGINES_BY_HOME_CONVERSATION_ID[(home_key, conversation_id)] = engine


def unregister_engine_binding(engine: Any) -> None:
    """Remove ``engine`` from the module registry and its cross-generation manager registry."""
    mgr = engine_manager_registry(engine)
    if mgr is not None:
        with mgr.lock, _ACTIVE_ENGINE_REGISTRY_LOCK:
            _remove_entries_from_maps(
                engine,
                by_session=mgr.by_session,
                by_conversation=mgr.by_conversation,
                by_home_session=mgr.by_home_session,
                by_home_conversation=mgr.by_home_conversation,
            )
            _remove_registry_entries_for_engine(engine)
        return
    with _ACTIVE_ENGINE_REGISTRY_LOCK:
        _remove_registry_entries_for_engine(engine)


def _engine_matches_home_scope(
    engine: Any, home_key: str, unloaded_home_key: str = "",
) -> bool:
    if home_key:
        return _engine_matches_home(engine, home_key)
    if unloaded_home_key and getattr(engine, "_unloaded_from_plugin", False):
        return _engine_matches_home(engine, unloaded_home_key)
    return True


def _resolve_in_maps(
    session_id: str,
    conversation_id: str,
    home_key: str,
    *,
    by_session: "weakref.WeakValueDictionary",
    by_conversation: "weakref.WeakValueDictionary",
    by_home_session: "weakref.WeakValueDictionary",
    by_home_conversation: "weakref.WeakValueDictionary",
    unloaded_home_key: str = "",
) -> Any:
    if home_key:
        if session_id:
            engine = by_home_session.get((home_key, session_id))
            if _engine_matches_session_binding(engine, session_id) and _engine_matches_home(engine, home_key):
                return engine
            if engine is not None:
                by_home_session.pop((home_key, session_id), None)
        if conversation_id:
            engine = by_home_conversation.get((home_key, conversation_id))
            conversation_matches = (
                _engine_matches_conversation_binding(engine, conversation_id)
                and _engine_matches_home(engine, home_key)
            )
            session_matches = not session_id or _engine_matches_session_binding(engine, session_id)
            if conversation_matches and session_matches:
                return engine
            if engine is not None and not conversation_matches:
                by_home_conversation.pop((home_key, conversation_id), None)
    if session_id:
        engine = by_session.get(session_id)
        if _engine_matches_session_binding(engine, session_id):
            if _engine_matches_home_scope(engine, home_key, unloaded_home_key):
                return engine
        elif engine is not None:
            by_session.pop(session_id, None)
    if conversation_id:
        engine = by_conversation.get(conversation_id)
        conversation_matches = _engine_matches_conversation_binding(engine, conversation_id)
        session_matches = not session_id or _engine_matches_session_binding(engine, session_id)
        if conversation_matches and session_matches:
            if _engine_matches_home_scope(engine, home_key, unloaded_home_key):
                return engine
        elif engine is not None and not conversation_matches:
            by_conversation.pop(conversation_id, None)
    if not home_key and unloaded_home_key:
        if session_id:
            engine = by_home_session.get((unloaded_home_key, session_id))
            if (
                _engine_matches_session_binding(engine, session_id)
                and _engine_matches_home_scope(engine, home_key, unloaded_home_key)
            ):
                return engine
        if conversation_id:
            engine = by_home_conversation.get((unloaded_home_key, conversation_id))
            conversation_matches = (
                _engine_matches_conversation_binding(engine, conversation_id)
                and _engine_matches_home_scope(engine, home_key, unloaded_home_key)
            )
            session_matches = not session_id or _engine_matches_session_binding(engine, session_id)
            if conversation_matches and session_matches:
                return engine
    seen: set[int] = set()
    candidates = (
        list(by_home_session.values())
        + list(by_home_conversation.values())
        + list(by_session.values())
        + list(by_conversation.values())
    )
    for engine in candidates:
        engine_id = id(engine)
        if engine_id in seen:
            continue
        seen.add(engine_id)
        if not _engine_matches_home_scope(engine, home_key, unloaded_home_key):
            continue
        if session_id and _engine_matches_session_binding(engine, session_id):
            return engine
        if conversation_id and _engine_matches_conversation_binding(engine, conversation_id) and (
            not session_id or _engine_matches_session_binding(engine, session_id)
        ):
            return engine
        if _engine_matches_foreground_binding(engine, session_id, conversation_id):
            return engine
    return None


def _engine_visible_to_registry(
    engine: Any, registry: _ManagerEngineRegistry | None,
) -> bool:
    if registry is None:
        return True
    engine_reg = engine_manager_registry(engine)
    return engine_reg is None or engine_reg is registry


def resolve_active_lcm_engine(
    session_id: str = "",
    conversation_id: str = "",
    *,
    registry: _ManagerEngineRegistry | None = None,
    hermes_home: str = "",
    unloaded_hermes_home: str = "",
    scope_fn: Callable[[], tuple[bool, str]] | None = None,
) -> Any:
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
    unloaded_home_key = _normalize_home_path(unloaded_hermes_home)

    def _effective_home_key() -> tuple[bool, str]:
        if callable(scope_fn):
            ok, live_home = scope_fn()
            if not ok:
                return False, ""
            if live_home:
                return True, _normalize_home_path(live_home)
        return True, _normalize_home_path(hermes_home)

    ok, home_key = _effective_home_key()
    if not ok:
        return None
    if registry is not None:
        with registry.lock:
            ok, home_key = _effective_home_key()
            if not ok:
                return None
            found = _resolve_in_maps(
                session_id,
                conversation_id,
                home_key,
                by_session=registry.by_session,
                by_conversation=registry.by_conversation,
                by_home_session=registry.by_home_session,
                by_home_conversation=registry.by_home_conversation,
                unloaded_home_key=unloaded_home_key,
            )
            if found is not None:
                return found
        # Check sibling manager registries (one lock at a time, filtered by home_key)
        # so two managers serving the same profile and session share the bound engine
        # instead of cold-binding a competing writer on the same lcm.db.
        reg_lock, all_regs = _all_manager_registries_store()
        with reg_lock:
            other_regs = [reg for reg in all_regs if reg is not registry]
        for other_reg in other_regs:
            with other_reg.lock:
                ok, home_key = _effective_home_key()
                if not ok:
                    return None
                found = _resolve_in_maps(
                    session_id,
                    conversation_id,
                    home_key,
                    by_session=other_reg.by_session,
                    by_conversation=other_reg.by_conversation,
                    by_home_session=other_reg.by_home_session,
                    by_home_conversation=other_reg.by_home_conversation,
                    unloaded_home_key=unloaded_home_key,
                )
                if found is not None:
                    return found
    with _ACTIVE_ENGINE_REGISTRY_LOCK:
        ok, home_key = _effective_home_key()
        if not ok:
            return None
        found = _resolve_in_maps(
            session_id,
            conversation_id,
            home_key,
            by_session=_ACTIVE_ENGINES_BY_SESSION_ID,
            by_conversation=_ACTIVE_ENGINES_BY_CONVERSATION_ID,
            by_home_session=_ACTIVE_ENGINES_BY_HOME_SESSION_ID,
            by_home_conversation=_ACTIVE_ENGINES_BY_HOME_CONVERSATION_ID,
            unloaded_home_key=unloaded_home_key,
        )
        if found is not None and registry is not None:
            # Never resurrect a superseded engine belonging to this authoritative registry.
            if engine_manager_registry(found) is registry:
                return None
        return found


def _maps_have_resident(
    home_key: str,
    *,
    by_session: "weakref.WeakValueDictionary",
    by_conversation: "weakref.WeakValueDictionary",
    by_home_session: "weakref.WeakValueDictionary",
    by_home_conversation: "weakref.WeakValueDictionary",
    registry: _ManagerEngineRegistry | None = None,
    unmanaged_only: bool = False,
) -> bool:
    def _is_active_resident(engine: Any) -> bool:
        if engine is None or getattr(engine, "_unloaded_from_plugin", False):
            return False
        if unmanaged_only:
            return engine_manager_registry(engine) is None
        return _engine_visible_to_registry(engine, registry)

    candidates = (
        list(by_home_session.values())
        + list(by_home_conversation.values())
        + list(by_session.values())
        + list(by_conversation.values())
    )
    if home_key:
        return any(
            _is_active_resident(engine) and _engine_matches_home(engine, home_key)
            for engine in candidates
        )
    return any(_is_active_resident(engine) for engine in candidates)


def has_resident_lcm_engine(
    *,
    registry: _ManagerEngineRegistry | None = None,
    hermes_home: str = "",
) -> bool:
    """Return whether any live LCM runtime is currently registered.

    When ``registry`` is omitted, checks process-wide across all manager
    registries and the module-local registry (preserving #852 refusal across
    sibling managers and profiles while excluding unloaded engines). When
    ``registry`` is provided, checks all live residents in that manager
    home-agnostically plus any matching unmanaged module-local engines.
    """
    legacy_maps_patched = (
        _ACTIVE_ENGINES_BY_SESSION_ID is not _MODULE_BY_SESSION_SENTINEL
        or _ACTIVE_ENGINES_BY_CONVERSATION_ID is not _MODULE_BY_CONVERSATION_SENTINEL
    )
    home_maps_patched = (
        _ACTIVE_ENGINES_BY_HOME_SESSION_ID is not _MODULE_BY_HOME_SESSION_SENTINEL
        or _ACTIVE_ENGINES_BY_HOME_CONVERSATION_ID is not _MODULE_BY_HOME_CONVERSATION_SENTINEL
    )
    legacy_only_patched = legacy_maps_patched and not home_maps_patched
    home_key = _normalize_home_path(hermes_home)
    if registry is not None:
        with registry.lock:
            if _maps_have_resident(
                "",
                by_session=registry.by_session,
                by_conversation=registry.by_conversation,
                by_home_session=registry.by_home_session,
                by_home_conversation=registry.by_home_conversation,
            ):
                return True
        if not legacy_maps_patched and not home_maps_patched:
            reg_lock, all_regs = _all_manager_registries_store()
            with reg_lock:
                other_regs = [reg for reg in all_regs if reg is not registry]
            for reg in other_regs:
                with reg.lock:
                    if _maps_have_resident(
                        home_key,
                        by_session=reg.by_session,
                        by_conversation=reg.by_conversation,
                        by_home_session=reg.by_home_session,
                        by_home_conversation=reg.by_home_conversation,
                    ):
                        return True
    elif not legacy_maps_patched and not home_maps_patched:
        reg_lock, all_regs = _all_manager_registries_store()
        with reg_lock:
            registries = list(all_regs)
        for reg in registries:
            with reg.lock:
                if _maps_have_resident(
                    home_key,
                    by_session=reg.by_session,
                    by_conversation=reg.by_conversation,
                    by_home_session=reg.by_home_session,
                    by_home_conversation=reg.by_home_conversation,
                ):
                    return True
    with _ACTIVE_ENGINE_REGISTRY_LOCK:
        return _maps_have_resident(
            home_key,
            by_session=_ACTIVE_ENGINES_BY_SESSION_ID,
            by_conversation=_ACTIVE_ENGINES_BY_CONVERSATION_ID,
            by_home_session={} if legacy_only_patched else _ACTIVE_ENGINES_BY_HOME_SESSION_ID,
            by_home_conversation={} if legacy_only_patched else _ACTIVE_ENGINES_BY_HOME_CONVERSATION_ID,
            registry=registry,
            unmanaged_only=registry is not None,
        )


def live_bound_session_ids(*, registry: _ManagerEngineRegistry | None = None) -> set[str]:
    """Session ids the active-engine registry lists for this process (#753).

    Empty-lifecycle GC must not delete the row of a session another clone in
    this process has bound but not ingested into yet. The registry holds only
    live engines (weak values; shutdown and profile switches unregister), so
    rows left by dead processes or shut-down engines stay collectable. It keeps
    one engine per session id (the last to bind): if two engines bind the same
    id and the later one moves on, the earlier one's id is not listed.
    """
    result: set[str] = set()
    registries: list[_ManagerEngineRegistry] = []
    if registry is not None:
        registries.append(registry)
    reg_lock, all_regs = _all_manager_registries_store()
    with reg_lock:
        for reg in list(all_regs):
            if not any(existing is reg for existing in registries):
                registries.append(reg)
    for reg in registries:
        with reg.lock:
            result.update(
                str(session_id)
                for session_id, engine in list(reg.by_session.items())
                if session_id and engine is not None
            )
            result.update(
                str(session_id)
                for (_home, session_id), engine in list(reg.by_home_session.items())
                if session_id and engine is not None
            )
    with _ACTIVE_ENGINE_REGISTRY_LOCK:
        result.update(
            str(session_id)
            for session_id, engine in list(_ACTIVE_ENGINES_BY_SESSION_ID.items())
            if session_id and engine is not None
        )
        result.update(
            str(session_id)
            for (_home, session_id), engine in list(_ACTIVE_ENGINES_BY_HOME_SESSION_ID.items())
            if session_id and engine is not None
        )
    return result


def _binding_selects_in_maps(
    engine: Any,
    *,
    session_id: str,
    conversation_id: str,
    home_key: str,
    by_session: "weakref.WeakValueDictionary",
    by_conversation: "weakref.WeakValueDictionary",
    by_home_session: "weakref.WeakValueDictionary",
    by_home_conversation: "weakref.WeakValueDictionary",
    unloaded_home_key: str = "",
) -> bool:
    if not _engine_matches_home_scope(engine, home_key, unloaded_home_key):
        return False
    if home_key:
        if session_id:
            current_home = by_home_session.get((home_key, session_id))
            if current_home is engine and _engine_matches_session_binding(engine, session_id):
                return True
            if (
                current_home is not None
                and _engine_matches_session_binding(current_home, session_id)
                and _engine_matches_home(current_home, home_key)
            ):
                return False
        elif conversation_id:
            current_home = by_home_conversation.get((home_key, conversation_id))
            if current_home is engine and _engine_matches_conversation_binding(engine, conversation_id):
                return True
            if (
                current_home is not None
                and _engine_matches_conversation_binding(current_home, conversation_id)
                and _engine_matches_home(current_home, home_key)
            ):
                return False
    if session_id:
        current = by_session.get(session_id)
        if current is engine and _engine_matches_session_binding(engine, session_id):
            return True
        # Preserve resolver precedence: a live/in-scope replacement in by_session
        # supersedes any older home-scoped entry for the same session_id.
        if (
            current is not None
            and _engine_matches_session_binding(current, session_id)
            and _engine_matches_home_scope(current, home_key, unloaded_home_key)
        ):
            return False
        if not home_key:
            fallback_home = (
                unloaded_home_key
                if getattr(engine, "_unloaded_from_plugin", False)
                else _engine_home_key(engine)
            )
            if (
                fallback_home
                and by_home_session.get((fallback_home, session_id)) is engine
                and _engine_matches_session_binding(engine, session_id)
            ):
                return True
        return False
    if conversation_id:
        current = by_conversation.get(conversation_id)
        if current is engine and _engine_matches_conversation_binding(engine, conversation_id):
            return True
        if (
            current is not None
            and _engine_matches_conversation_binding(current, conversation_id)
            and _engine_matches_home_scope(current, home_key, unloaded_home_key)
        ):
            return False
        if not home_key:
            fallback_home = (
                unloaded_home_key
                if getattr(engine, "_unloaded_from_plugin", False)
                else _engine_home_key(engine)
            )
            if (
                fallback_home
                and by_home_conversation.get((fallback_home, conversation_id)) is engine
                and _engine_matches_conversation_binding(engine, conversation_id)
            ):
                return True
        return False
    return False


def _binding_still_selects(
    engine: Any,
    *,
    session_id: str,
    conversation_id: str,
    registry: _ManagerEngineRegistry | None = None,
    hermes_home: str = "",
    unloaded_hermes_home: str = "",
    scope_fn: Callable[[], tuple[bool, str]] | None = None,
) -> bool:
    """Revalidate with the resolver's established session-first semantics."""
    unloaded_home_key = _normalize_home_path(unloaded_hermes_home)

    def _effective_home_key() -> tuple[bool, str]:
        if callable(scope_fn):
            ok, live_home = scope_fn()
            if not ok:
                return False, ""
            if live_home:
                return True, _normalize_home_path(live_home)
        return True, _normalize_home_path(hermes_home)

    ok, home_key = _effective_home_key()
    if not ok:
        return False
    if registry is not None:
        engine_reg = engine_manager_registry(engine)
        with registry.lock:
            ok, home_key = _effective_home_key()
            if not ok:
                return False
            if _binding_selects_in_maps(
                engine,
                session_id=session_id,
                conversation_id=conversation_id,
                home_key=home_key,
                by_session=registry.by_session,
                by_conversation=registry.by_conversation,
                by_home_session=registry.by_home_session,
                by_home_conversation=registry.by_home_conversation,
                unloaded_home_key=unloaded_home_key,
            ):
                return True
            if (
                engine_reg is not registry
                and _resolve_in_maps(
                    session_id,
                    conversation_id,
                    home_key,
                    by_session=registry.by_session,
                    by_conversation=registry.by_conversation,
                    by_home_session=registry.by_home_session,
                    by_home_conversation=registry.by_home_conversation,
                    unloaded_home_key=unloaded_home_key,
                )
                is not None
            ):
                # Own manager registry takes precedence over sibling/unmanaged fallbacks.
                return False
        # An engine owned by this authoritative manager is validated solely against it
        # so a superseded generation can never be re-accepted via module-local maps.
        if engine_reg is registry:
            return False
        if engine_reg is not None:
            with engine_reg.lock:
                ok, home_key = _effective_home_key()
                if not ok:
                    return False
                return _binding_selects_in_maps(
                    engine,
                    session_id=session_id,
                    conversation_id=conversation_id,
                    home_key=home_key,
                    by_session=engine_reg.by_session,
                    by_conversation=engine_reg.by_conversation,
                    by_home_session=engine_reg.by_home_session,
                    by_home_conversation=engine_reg.by_home_conversation,
                    unloaded_home_key=unloaded_home_key,
                )
        reg_lock, all_regs = _all_manager_registries_store()
        with reg_lock:
            other_regs = [reg for reg in all_regs if reg is not registry]
        for other_reg in other_regs:
            with other_reg.lock:
                ok, home_key = _effective_home_key()
                if not ok:
                    return False
                if (
                    _resolve_in_maps(
                        session_id,
                        conversation_id,
                        home_key,
                        by_session=other_reg.by_session,
                        by_conversation=other_reg.by_conversation,
                        by_home_session=other_reg.by_home_session,
                        by_home_conversation=other_reg.by_home_conversation,
                        unloaded_home_key=unloaded_home_key,
                    )
                    is not None
                ):
                    return False
    with _ACTIVE_ENGINE_REGISTRY_LOCK:
        ok, home_key = _effective_home_key()
        if not ok:
            return False
        return _binding_selects_in_maps(
            engine,
            session_id=session_id,
            conversation_id=conversation_id,
            home_key=home_key,
            by_session=_ACTIVE_ENGINES_BY_SESSION_ID,
            by_conversation=_ACTIVE_ENGINES_BY_CONVERSATION_ID,
            by_home_session=_ACTIVE_ENGINES_BY_HOME_SESSION_ID,
            by_home_conversation=_ACTIVE_ENGINES_BY_HOME_CONVERSATION_ID,
            unloaded_home_key=unloaded_home_key,
        )


def use_active_lcm_engine(
    operation,
    *,
    session_id: str = "",
    conversation_id: str = "",
    timeout: float | None = 5.0,
    registry: _ManagerEngineRegistry | None = None,
    hermes_home: str = "",
    unloaded_hermes_home: str = "",
    scope_fn: Callable[[], tuple[bool, str]] | None = None,
) -> ActiveEngineUseResult:
    """Resolve and use one engine while its validated binding stays stable."""
    session_id = str(session_id or "")
    conversation_id = str(conversation_id or "")
    engine = resolve_active_lcm_engine(
        session_id=session_id,
        conversation_id=conversation_id,
        registry=registry,
        hermes_home=hermes_home,
        unloaded_hermes_home=unloaded_hermes_home,
        scope_fn=scope_fn,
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
            registry=registry,
            hermes_home=hermes_home,
            unloaded_hermes_home=unloaded_hermes_home,
            scope_fn=scope_fn,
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
    registry: _ManagerEngineRegistry | None = None,
    hermes_home: str = "",
    scope_fn: Callable[[], tuple[bool, str]] | None = None,
) -> ActiveEngineUseResult:
    """Use an unbound prototype only while no other runtime can register."""
    def claim_and_use(selected):
        from contextlib import nullcontext

        effective_home = hermes_home
        if callable(scope_fn):
            ok, live_home = scope_fn()
            if not ok:
                return ActiveEngineUseResult(ActiveEngineUseStatus.BINDING_CHANGED)
            if live_home:
                effective_home = live_home
        effective_registry = (
            registry if registry is not None else engine_manager_registry(selected)
        )
        mgr_lock = effective_registry.cold_start_lock if effective_registry is not None else nullcontext()
        with mgr_lock, _ACTIVE_ENGINE_COLD_START_LOCK:
            if callable(scope_fn):
                ok, live_home = scope_fn()
                if not ok:
                    return ActiveEngineUseResult(ActiveEngineUseStatus.BINDING_CHANGED)
                if live_home:
                    effective_home = live_home
            if has_resident_lcm_engine(registry=effective_registry, hermes_home=effective_home):
                return ActiveEngineUseResult(
                    ActiveEngineUseStatus.RESIDENT_ENGINE_CONFLICT
                )
            # Re-check after has_resident_lcm_engine(), which may have blocked on a registry
            # lock while the host switched profiles.
            if callable(scope_fn):
                ok, live_home = scope_fn()
                if not ok:
                    return ActiveEngineUseResult(ActiveEngineUseStatus.BINDING_CHANGED)
                if live_home and _normalize_home_path(live_home) != _normalize_home_path(effective_home):
                    effective_home = live_home
                    if has_resident_lcm_engine(registry=effective_registry, hermes_home=effective_home):
                        return ActiveEngineUseResult(
                            ActiveEngineUseStatus.RESIDENT_ENGINE_CONFLICT
                        )
                    ok_after, _ = scope_fn()
                    if not ok_after:
                        return ActiveEngineUseResult(ActiveEngineUseStatus.BINDING_CHANGED)
            if str(getattr(selected, "_session_id", "") or ""):
                return ActiveEngineUseResult(ActiveEngineUseStatus.BINDING_CHANGED)
            return ActiveEngineUseResult(
                ActiveEngineUseStatus.USED,
                operation(selected),
            )

    outer = use_lcm_engine(engine, claim_and_use, timeout=timeout)
    return outer.value if outer.used else outer
