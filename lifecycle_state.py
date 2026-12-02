"""Durable lifecycle/checkpoint state for hermes-lcm.

This is the smallest viable substrate for cross-turn/session lifecycle state:
- which logical conversation a session belongs to
- which session is currently bound
- which session was last finalized
- the active session frontier/checkpoint marker
- the last finalized frontier marker
"""

from __future__ import annotations

import functools
import json
import math
import os
import socket
import sqlite3
import threading
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from .aux_session import _DELEGATE_SOURCE
from .config import identity_anchor_enabled
from .db_bootstrap import (
    SQLITE_BUSY_TIMEOUT_MS,
    configure_connection,
    owned_conversation_clause,
    refuse_schema_version_too_new,
    rotation_predecessor_session_ids,
    run_versioned_migrations,
)
from .sqlite_session import ConnectionPolicy, open_connection
from .head_copy import known_head_copy_ids


_OWNERSHIP_QUERY_MAX_RANGES = 200
_BIND_CAS_ATTEMPTS = 8
COMPACTION_COMMIT_PROOF_METADATA_PREFIX = "compaction_commit_proof"
HOST_OCCURRENCE_SNAPSHOT_PREFIX = "host_occurrence_snapshot"


def reowned_session_rows_key(session_id: str) -> str:
    return f"reowned_session_rows:{session_id}"


def reowned_emission_prefix(prefix: str) -> str:
    return f"reowned_{prefix}"


def provisional_publication_owners(
    conn: sqlite3.Connection,
    conversation_id: str | None,
    session_id: str | None,
    predecessors: list[str] | None = None,
    *,
    store_complete: bool = True,
) -> dict[str, list[str]]:
    """Session-id owners whose skipped rows a store-complete leaf can cover."""
    if not store_complete or not identity_anchor_enabled():
        return {}
    if not conversation_id or not session_id or conversation_id == session_id:
        return {}
    if predecessors is None:
        predecessors = rotation_predecessor_session_ids(conn, session_id)
    chain = [session_id, *predecessors]
    if conversation_id in chain:
        return {}
    binding = conn.execute(
        "SELECT current_session_id FROM lcm_lifecycle_state WHERE conversation_id = ?",
        (conversation_id,),
    ).fetchone()
    if binding is None or binding[0] != session_id:
        return {}
    return {source: chain[index:] for index, source in enumerate(chain)}


def select_unpublished_provisional_rows(
    conn: sqlite3.Connection,
    columns: str,
    source: str,
    owners: list[str],
    start: int,
    end: int | None,
    limit: int = -1,
    *,
    publishing_node_id: int = 0,
) -> list:
    """Read eligible provisional rows; a prior leaf is proof for leaving its sources in place."""
    return conn.execute(
        f"""
        WITH candidates AS MATERIALIZED (
            SELECT store_id FROM messages
            WHERE session_id = ? AND conversation_id IN (SELECT value FROM json_each(?))
              AND store_id > ? AND store_id <= ? AND COALESCE(source, '') != ?
        )
        SELECT {columns} FROM candidates AS c CROSS JOIN messages USING (store_id)
        WHERE c.store_id NOT IN (
            SELECT source.value FROM summary_nodes AS node, json_each(node.source_ids) AS source
            WHERE node.source_type = 'messages' AND node.node_id != ?
              AND source.value IN (SELECT store_id FROM candidates)
        )
        ORDER BY c.store_id LIMIT ?
        """,
        (source, json.dumps(owners), start, end if end is not None else (1 << 63) - 1,
         _DELEGATE_SOURCE, publishing_node_id, limit),
    ).fetchall()


# #2938: a window of a session may adopt the published frontier of another window of the same session only when
# that window served no turn for this long, its process is gone, or it is this engine's own earlier binding.
FRONTIER_ADOPTION_GRACE_S = 600.0
# #2938: the window-binding record is written without waiting on another connection's write lock.
WINDOW_BINDING_BUSY_TIMEOUT_MS = 50
WINDOW_BINDING_RETRY_S = 0.1


class DeferredWindowBindingWrite:
    """#2938 (T1-750 add8): finish a window-binding record write that the no-wait attempt skipped.

    One daemon thread, bound to the lifecycle store it was spawned for. It repeats the guarded write in short attempts
    until the store's normal busy budget (`SQLITE_BUSY_TIMEOUT_MS`) runs out, so the engine can drop it between
    attempts (profile reset, shutdown). `replace()` hands it the engine's latest bind; the write never puts an older
    bind over a newer record.
    """

    def __init__(self, store: "LifecycleStateStore", conversation_id: str, session_id: str, engine_token: str,
                 bound_at: float) -> None:
        self.store = store
        self._lock = threading.Lock()
        self._args = (conversation_id, session_id, engine_token, bound_at)
        self._done = False
        self._dropped = threading.Event()
        self.thread = threading.Thread(target=self._run, name="lcm-window-binding-write", daemon=True)

    def start(self) -> "DeferredWindowBindingWrite":
        self.thread.start()
        return self

    def replace(self, conversation_id: str, session_id: str, engine_token: str, bound_at: float) -> bool:
        """Write this bind instead of the pending one; False when the writer has finished or was dropped."""
        with self._lock:
            if self._done or self._dropped.is_set():
                return False
            self._args = (conversation_id, session_id, engine_token, bound_at)
            return True

    def drop(self) -> None:
        self._dropped.set()

    def join(self, timeout: float) -> bool:
        self.thread.join(timeout)
        return not self.thread.is_alive()

    def _run(self) -> None:
        budget = SQLITE_BUSY_TIMEOUT_MS / 1000.0
        with self._lock:
            args, deadline = self._args, time.monotonic() + budget
        try:
            while not self._dropped.is_set():
                try:
                    self.store.record_window_binding(*args[:3], bound_at=args[3])
                except sqlite3.Error as exc:
                    with self._lock:  # add10 (R2): finishing and replace() are decided under one lock
                        if self._args is not args:
                            args, deadline = self._args, time.monotonic() + budget  # a newer bind: its own budget
                            continue
                        if not is_busy_error(exc) or time.monotonic() >= deadline:
                            self._done = True
                            return  # the previous record stays; adoption reads it as no proof (the freshness check)
                    self._dropped.wait(WINDOW_BINDING_RETRY_S)
                    continue
                with self._lock:
                    if self._args is args:
                        self._done = True
                        return
                    args, deadline = self._args, time.monotonic() + budget
        finally:
            with self._lock:
                self._done = True


def is_busy_error(exc: BaseException) -> bool:
    """add10 (N3): only a lock held by another connection is worth a deferred retry."""
    text = str(exc).lower()
    return isinstance(exc, sqlite3.OperationalError) and ("locked" in text or "busy" in text)


def window_binding_key(conversation_id: str) -> str:
    return f"window_binding:{conversation_id}"


def adopted_frontier_key(conversation_id: str) -> str:
    return f"adopted_frontier:{conversation_id}"


def _process_host() -> str:
    """Host name plus the pid namespace, so a pid is only compared inside the namespace that issued it."""
    try:
        namespace = os.readlink("/proc/self/ns/pid")
    except OSError:
        namespace = ""
    return f"{socket.gethostname()}|{namespace}"


def _pid_running(pid: int) -> bool:
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except (OSError, ValueError, OverflowError):
        return True  # PermissionError and anything unexpected: treat as running (refuse, never adopt)
    return True


class LifecycleBindingChangedError(RuntimeError):
    """Raised when publication loses its active session binding."""


class LifecyclePublicationConflictError(RuntimeError):
    """Raised when compaction publication cannot prove its source frontier."""


class LifecycleOtherWindowConflictError(LifecyclePublicationConflictError):
    """The session's own publication met rows owned by another conversation."""

    reason = "session_owned_by_other_window"

    def __init__(self, other_conversation_id: str, store_ids: frozenset[int]) -> None:
        super().__init__("Compaction publication source ownership changed")
        self.other_conversation_id = other_conversation_id
        self.store_ids = store_ids
        self.row_count = len(store_ids)


def _compaction_coverage_conflict_message(
    expected_frontier: int,
    authoritative_ids: list[int],
    covered_ids: list[int],
    excluded_ids: list[int],
) -> str:
    proven_ids = covered_ids + excluded_ids
    missing = sorted(set(authoritative_ids) - set(proven_ids))
    extra = sorted(set(proven_ids) - set(authoritative_ids))
    double = sorted(
        (set(covered_ids) & set(excluded_ids))
        | {store_id for store_id, count in Counter(covered_ids).items() if count > 1}
        | {store_id for store_id, count in Counter(excluded_ids).items() if count > 1}
    )
    return (
        "Compaction publication source coverage is not contiguous "
        f"(expected_frontier={expected_frontier}, owned={len(authoritative_ids)} "
        f"covered={len(covered_ids)} excluded={len(excluded_ids)}; "
        f"missing={len(missing)} {missing[:8]}; extra={len(extra)} {extra[:8]}; "
        f"double={len(double)} {double[:8]}; authoritative={authoritative_ids}, "
        f"covered={covered_ids}, excluded={excluded_ids})"
    )


def _synchronized(method):
    """Serialize a read-modify-write method on the store's reentrant lock.

    The lifecycle connection is shared across threads (check_same_thread=False,
    autocommit). Without serialization, two callers reading state and then
    writing can interleave and clobber each other's update.
    """
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return wrapper


@dataclass
class LifecycleState:
    conversation_id: str
    current_session_id: str | None
    last_finalized_session_id: str | None
    current_frontier_store_id: int
    last_finalized_frontier_store_id: int
    debt_kind: str | None
    debt_size_estimate: int
    current_bound_at: float | None
    last_finalized_at: float | None
    debt_updated_at: float | None
    last_maintenance_attempt_at: float | None
    last_rollover_at: float | None
    last_reset_at: float | None
    updated_at: float


class LifecycleStateStore:
    def __init__(self, db_path: str | Path, *, stuck_window_keys: dict[str, bool] | None = None):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: Optional[sqlite3.Connection] = None
        # The connection is opened check_same_thread=False in autocommit mode
        # and is shared across the gateway thread, dispatcher, and sub-agents.
        # Serialize read-modify-write flows so concurrent binds/frontier
        # advances cannot interleave and regress the checkpoint.
        self._lock = threading.RLock()
        self._stuck_window_keys = stuck_window_keys if stuck_window_keys is not None else {}
        self._init_db()

    def _init_db(self) -> None:
        open_connection(ConnectionPolicy(
            database=str(self.db_path),
            connect_kwargs=(
                ("timeout", 30.0), ("check_same_thread", False), ("isolation_level", None),
            ),
            before_row_factory=(refuse_schema_version_too_new, configure_connection),
            row_factory=sqlite3.Row,
            on_open=lambda conn: setattr(self, "_conn", conn),
            on_setup_error=None,
        ))
        run_versioned_migrations(self._conn)
        self._conn.commit()

    def close(self) -> None:
        conn = getattr(self, "_conn", None)
        if conn is not None:
            try:
                conn.execute("PRAGMA wal_checkpoint(PASSIVE)")
            except sqlite3.Error:
                pass
            conn.close()
            self._conn = None

    def __del__(self) -> None:  # pragma: no cover - defensive resource cleanup
        try:
            self.close()
        except Exception:
            pass

    @property
    def connection(self) -> sqlite3.Connection | None:
        """The live SQLite connection, or ``None`` once :meth:`close` has run.

        Exposed for read-oriented diagnostics -- for example the doctor's
        maintenance-debt scan -- that need ad-hoc queries the store does not wrap
        in a purpose-built method. Callers must treat it as read-only; writes go
        through the store's own methods.
        """
        return getattr(self, "_conn", None)

    def row_count(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) AS count FROM lcm_lifecycle_state").fetchone()
        return int(row["count"] if row else 0)

    def _row_to_state(self, row: sqlite3.Row | None) -> LifecycleState | None:
        if row is None:
            return None
        return LifecycleState(
            conversation_id=row["conversation_id"],
            current_session_id=row["current_session_id"],
            last_finalized_session_id=row["last_finalized_session_id"],
            current_frontier_store_id=int(row["current_frontier_store_id"] or 0),
            last_finalized_frontier_store_id=int(row["last_finalized_frontier_store_id"] or 0),
            debt_kind=row["debt_kind"],
            debt_size_estimate=int(row["debt_size_estimate"] or 0),
            current_bound_at=row["current_bound_at"],
            last_finalized_at=row["last_finalized_at"],
            debt_updated_at=row["debt_updated_at"],
            last_maintenance_attempt_at=row["last_maintenance_attempt_at"],
            last_rollover_at=row["last_rollover_at"],
            last_reset_at=row["last_reset_at"],
            updated_at=float(row["updated_at"] or 0.0),
        )

    def get_by_conversation(self, conversation_id: str | None) -> LifecycleState | None:
        if not conversation_id:
            return None
        row = self._conn.execute(
            "SELECT * FROM lcm_lifecycle_state WHERE conversation_id = ?",
            (conversation_id,),
        ).fetchone()
        return self._row_to_state(row)

    def get_by_session(self, session_id: str | None) -> LifecycleState | None:
        if not session_id:
            return None
        row = self._conn.execute(
            """
            SELECT *
            FROM lcm_lifecycle_state
            WHERE current_session_id = ? OR last_finalized_session_id = ?
            ORDER BY CASE WHEN current_session_id = ? THEN 0 ELSE 1 END, updated_at DESC
            LIMIT 1
            """,
            (session_id, session_id, session_id),
        ).fetchone()
        return self._row_to_state(row)

    @_synchronized
    def bind_session(
        self,
        session_id: str,
        *,
        conversation_id: str | None = None,
    ) -> LifecycleState:
        """#634 compare-and-swap; a stale read never overwrites a newer write."""
        resolved = conversation_id
        for _ in range(_BIND_CAS_ATTEMPTS):
            existing = self.get_by_conversation(resolved) if resolved else self.get_by_session(session_id)
            resolved = resolved or (existing.conversation_id if existing else session_id)
            if existing is not None and existing.current_session_id == session_id:
                return existing
            cursor = self._conn.execute(*self._bind_plan(existing, session_id, resolved, time.time()))
            self._conn.commit()
            if cursor.rowcount == 1:
                state = self.get_by_conversation(resolved)
                assert state is not None
                return state
        return self._bind_session_in_write_transaction(session_id, resolved)

    @staticmethod
    def _bind_plan(
        existing: LifecycleState | None, session_id: str, conversation_id: str, now: float,
    ) -> tuple[str, tuple[Any, ...]]:
        """Build the same bind decision for CAS and the write-transaction fallback."""
        current_frontier = 0
        current_bound_at = now
        last_finalized_session_id = None
        last_finalized_frontier = 0
        debt_kind = None
        debt_size_estimate = 0
        last_finalized_at = None
        debt_updated_at = None
        last_maintenance_attempt_at = None
        last_rollover_at = None
        last_reset_at = None

        if existing is not None:
            # A session rebinding after its OWN finalize (same id; Hermes in-place
            # compaction, restart/resume) resumes its published frontier: its DAG
            # still claims every source row up to it (#483, #247 class).
            current_frontier = (
                existing.last_finalized_frontier_store_id
                if existing.current_session_id is None
                and existing.last_finalized_session_id == session_id
                and (
                    existing.last_reset_at is None
                    or (existing.last_finalized_at or 0) >= existing.last_reset_at
                )
                else 0
            )
            last_rollover_at = (
                now
                if (
                    (existing.current_session_id and existing.current_session_id != session_id)
                    or (
                        existing.current_session_id is None
                        and existing.last_finalized_session_id
                        and existing.last_finalized_session_id != session_id
                    )
                )
                else existing.last_rollover_at
            )

            return (
                """
                UPDATE lcm_lifecycle_state
                SET current_session_id = ?, current_frontier_store_id = ?, current_bound_at = ?,
                    last_rollover_at = ?, updated_at = ?
                WHERE conversation_id = ?
                  AND current_session_id IS ?
                  AND last_finalized_session_id IS ?
                  AND last_finalized_frontier_store_id = ?
                  AND last_finalized_at IS ?
                  AND last_reset_at IS ?
                """,
                (session_id, current_frontier, now, last_rollover_at, now, conversation_id,
                 existing.current_session_id, existing.last_finalized_session_id,
                 existing.last_finalized_frontier_store_id, existing.last_finalized_at,
                 existing.last_reset_at),
            )

        return (
            """
            INSERT INTO lcm_lifecycle_state(
                conversation_id,
                current_session_id,
                last_finalized_session_id,
                current_frontier_store_id,
                last_finalized_frontier_store_id,
                debt_kind,
                debt_size_estimate,
                current_bound_at,
                last_finalized_at,
                debt_updated_at,
                last_maintenance_attempt_at,
                last_rollover_at,
                last_reset_at,
                updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(conversation_id) DO NOTHING
            """,
            (
                conversation_id,
                session_id,
                last_finalized_session_id,
                current_frontier,
                last_finalized_frontier,
                debt_kind,
                debt_size_estimate,
                current_bound_at,
                last_finalized_at,
                debt_updated_at,
                last_maintenance_attempt_at,
                last_rollover_at,
                last_reset_at,
                now,
            ),
        )

    def _bind_session_in_write_transaction(self, session_id: str, conversation_id: str) -> LifecycleState:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            existing = self.get_by_conversation(conversation_id)
            if existing is None or existing.current_session_id != session_id:
                self._conn.execute(*self._bind_plan(existing, session_id, conversation_id, time.time()))
            state = self.get_by_conversation(conversation_id)
            assert state is not None
            self._conn.commit()
            return state
        except BaseException:
            self._conn.rollback()
            raise

    @_synchronized
    def rebind_own_finalized(self, session_id: str, conversation_id: str) -> LifecycleState | None:
        """Compare-and-bind (R6-2): bind ``session_id`` at its own finalized frontier only if the row is
        STILL unbound, last finalized by this session, and not reset since that finalize, checked and
        written by ONE conditional UPDATE (atomic across engines and processes). Same fields as
        :meth:`bind_session`'s own-finalize branch. None (nothing written) when another session bound it
        first or the row no longer qualifies."""
        now = time.time()
        cursor = self._conn.execute(
            """
            UPDATE lcm_lifecycle_state
            SET current_session_id = ?,
                current_frontier_store_id = last_finalized_frontier_store_id,
                current_bound_at = ?,
                updated_at = ?
            WHERE conversation_id = ?
              AND current_session_id IS NULL
              AND last_finalized_session_id = ?
              AND (last_reset_at IS NULL OR COALESCE(last_finalized_at, 0) >= last_reset_at)
            """,
            (session_id, now, now, conversation_id, session_id),
        )
        self._conn.commit()
        return self.get_by_conversation(conversation_id) if cursor.rowcount == 1 else None

    @_synchronized
    def finalize_session(
        self,
        conversation_id: str | None,
        session_id: str,
        frontier_store_id: int = 0,
    ) -> LifecycleState | None:
        if not conversation_id:
            return None
        now = time.time()
        frontier = int(frontier_store_id or 0)
        cursor = self._conn.execute(
            """
            UPDATE lcm_lifecycle_state
            SET current_session_id = CASE WHEN current_session_id = :sid THEN NULL ELSE current_session_id END,
                current_frontier_store_id = CASE WHEN current_session_id = :sid THEN 0
                                                 ELSE current_frontier_store_id END,
                last_finalized_frontier_store_id = CASE
                    WHEN last_finalized_session_id = :sid
                     AND (last_reset_at IS NULL OR COALESCE(last_finalized_at, 0) >= last_reset_at)
                    THEN MAX(:frontier, COALESCE(last_finalized_frontier_store_id, 0))
                    ELSE :frontier END,
                last_finalized_session_id = :sid,
                last_finalized_at = :now,
                updated_at = :now
            WHERE conversation_id = :cid
            """,
            {"sid": session_id, "frontier": frontier, "now": now, "cid": conversation_id},
        )
        self._conn.commit()
        if cursor.rowcount == 0:
            return None
        return self.get_by_conversation(conversation_id)

    @_synchronized
    def record_rollover(
        self,
        conversation_id: str,
        *,
        old_session_id: str,
        new_session_id: str,
        finalized_frontier_store_id: int = 0,
    ) -> LifecycleState:
        state = self.get_by_conversation(conversation_id)
        if (
            state is not None
            and state.current_session_id == new_session_id
            and state.last_finalized_session_id == old_session_id
        ):
            return state

        now = time.time()
        last_finalized_frontier = max(
            int(finalized_frontier_store_id or 0),
            state.last_finalized_frontier_store_id if state else 0,
        )
        self._conn.execute(
            """
            INSERT INTO lcm_lifecycle_state(
                conversation_id,
                current_session_id,
                last_finalized_session_id,
                current_frontier_store_id,
                last_finalized_frontier_store_id,
                current_bound_at,
                last_finalized_at,
                last_rollover_at,
                last_reset_at,
                updated_at
            ) VALUES (?, ?, ?, 0, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(conversation_id) DO UPDATE SET
                current_session_id = excluded.current_session_id,
                last_finalized_session_id = excluded.last_finalized_session_id,
                current_frontier_store_id = 0,
                last_finalized_frontier_store_id = excluded.last_finalized_frontier_store_id,
                current_bound_at = excluded.current_bound_at,
                last_finalized_at = excluded.last_finalized_at,
                last_rollover_at = excluded.last_rollover_at,
                last_reset_at = excluded.last_reset_at,
                updated_at = excluded.updated_at
            """,
            (
                conversation_id,
                new_session_id,
                old_session_id,
                last_finalized_frontier,
                now,
                now,
                now,
                now,
                now,
            ),
        )
        self._conn.commit()
        updated = self.get_by_conversation(conversation_id)
        assert updated is not None
        return updated

    def get_fragmentation_stats(self, state_db_path: str | Path | None = None) -> dict[str, Any]:
        """Return read-only lifecycle/session fragmentation diagnostics.

        This intentionally reports mismatches only. It does not infer that every
        mismatch is corrupt, and it never rewrites lifecycle, message, DAG, or
        Hermes host state. Repair/cleanup flows must stay explicit and separate.
        """
        conn = self._conn
        assert conn is not None

        def _count(query: str, params: tuple[Any, ...] = ()) -> int:
            row = conn.execute(query, params).fetchone()
            return int(row[0] if row else 0)

        def _session_ids(query: str) -> set[str]:
            return {
                str(row[0])
                for row in conn.execute(query).fetchall()
                if row[0]
            }

        message_sessions = _session_ids("SELECT DISTINCT session_id FROM messages WHERE session_id IS NOT NULL")
        node_sessions = _session_ids("SELECT DISTINCT session_id FROM summary_nodes WHERE session_id IS NOT NULL")
        lcm_any_sessions = message_sessions | node_sessions
        state_sessions: set[str] = set()
        state_db_read_success = False
        lifecycle_current_sessions = _session_ids(
            "SELECT DISTINCT current_session_id FROM lcm_lifecycle_state WHERE current_session_id IS NOT NULL"
        )
        lifecycle_last_finalized_sessions = _session_ids(
            "SELECT DISTINCT last_finalized_session_id FROM lcm_lifecycle_state WHERE last_finalized_session_id IS NOT NULL"
        )
        lifecycle_referenced_sessions = lifecycle_current_sessions | lifecycle_last_finalized_sessions

        empty_lifecycle_rows = 0
        for row in conn.execute(
            """
            SELECT current_session_id, last_finalized_session_id
            FROM lcm_lifecycle_state
            """
        ).fetchall():
            refs = {
                str(value)
                for value in (row["current_session_id"], row["last_finalized_session_id"])
                if value
            }
            if not refs or refs.isdisjoint(lcm_any_sessions):
                empty_lifecycle_rows += 1

        stats: dict[str, Any] = {
            "read_only": True,
            "lifecycle_rows": _count("SELECT COUNT(*) FROM lcm_lifecycle_state"),
            "empty_lifecycle_rows": empty_lifecycle_rows,
            "messages_total": _count("SELECT COUNT(*) FROM messages"),
            "summary_nodes_total": _count("SELECT COUNT(*) FROM summary_nodes"),
            "distinct_message_sessions": len(message_sessions),
            "distinct_node_sessions": len(node_sessions),
            "distinct_lcm_any_sessions": len(lcm_any_sessions),
            "lifecycle_current_sessions": len(lifecycle_current_sessions),
            "lifecycle_last_finalized_sessions": len(lifecycle_last_finalized_sessions),
            "lifecycle_current_missing_in_messages": len(lifecycle_current_sessions - message_sessions),
            "lifecycle_current_missing_in_nodes": len(lifecycle_current_sessions - node_sessions),
            "lifecycle_current_missing_in_lcm_any": len(lifecycle_current_sessions - lcm_any_sessions),
            "lifecycle_last_finalized_missing_in_messages": len(lifecycle_last_finalized_sessions - message_sessions),
            "lifecycle_last_finalized_missing_in_nodes": len(lifecycle_last_finalized_sessions - node_sessions),
            "lifecycle_last_finalized_missing_in_lcm_any": len(lifecycle_last_finalized_sessions - lcm_any_sessions),
            "message_sessions_without_lifecycle_current": len(message_sessions - lifecycle_current_sessions),
            "message_sessions_without_lifecycle_reference": len(message_sessions - lifecycle_referenced_sessions),
            "node_sessions_without_lifecycle_reference": len(node_sessions - lifecycle_referenced_sessions),
            "state_db_checked": False,
            "state_db_error": "",
            "state_sessions_total": 0,
            "lifecycle_current_missing_in_state": 0,
            "lifecycle_last_finalized_missing_in_state": 0,
            "lcm_message_sessions_missing_in_state": 0,
            "lcm_node_sessions_missing_in_state": 0,
            "state_sessions_missing_in_lcm_messages": 0,
            "state_sessions_missing_in_lcm_any": 0,
        }

        if state_db_path:
            path = Path(state_db_path).expanduser()
            if path.exists():
                stats["state_db_checked"] = True
                try:
                    state_uri = path.resolve().as_uri() + "?mode=ro"
                    state_conn = sqlite3.connect(state_uri, uri=True)
                    try:
                        state_rows = state_conn.execute("SELECT id FROM sessions WHERE id IS NOT NULL").fetchall()
                    finally:
                        state_conn.close()
                    state_sessions = {str(row[0]) for row in state_rows if row[0]}
                    state_db_read_success = True
                    stats.update({
                        "state_sessions_total": len(state_sessions),
                        "lifecycle_current_missing_in_state": len(lifecycle_current_sessions - state_sessions),
                        "lifecycle_last_finalized_missing_in_state": len(
                            lifecycle_last_finalized_sessions - state_sessions
                        ),
                        "lcm_message_sessions_missing_in_state": len(message_sessions - state_sessions),
                        "lcm_node_sessions_missing_in_state": len(node_sessions - state_sessions),
                        "state_sessions_missing_in_lcm_messages": len(state_sessions - message_sessions),
                        "state_sessions_missing_in_lcm_any": len(state_sessions - lcm_any_sessions),
                    })
                except Exception as exc:  # pragma: no cover - defensive
                    stats["state_db_error"] = str(exc)
            else:
                stats["state_db_error"] = f"state database not found: {path}"

        stats["classification"] = self._classify_fragmentation(
            lifecycle_rows=stats["lifecycle_rows"],
            lifecycle_current_sessions=lifecycle_current_sessions,
            lifecycle_last_finalized_sessions=lifecycle_last_finalized_sessions,
            message_sessions=message_sessions,
            node_sessions=node_sessions,
            lcm_any_sessions=lcm_any_sessions,
            lifecycle_referenced_sessions=lifecycle_referenced_sessions,
            state_sessions=state_sessions,
            state_db_read_success=state_db_read_success,
        )

        return stats

    @staticmethod
    def _classify_fragmentation(
        *,
        lifecycle_rows: int,
        lifecycle_current_sessions: set[str],
        lifecycle_last_finalized_sessions: set[str],
        message_sessions: set[str],
        node_sessions: set[str],
        lcm_any_sessions: set[str],
        lifecycle_referenced_sessions: set[str],
        state_sessions: set[str],
        state_db_read_success: bool,
    ) -> dict[str, Any]:
        """Bucket lifecycle mismatches into operator-readable read-only categories."""

        def sample(session_ids: set[str], limit: int = 5) -> list[str]:
            return sorted(session_ids)[:limit]

        categories: list[dict[str, Any]] = []

        def add_category(
            name: str,
            session_ids: set[str],
            *,
            severity: str,
            description: str,
            recommended_action: str,
        ) -> None:
            if not session_ids:
                return
            categories.append({
                "name": name,
                "severity": severity,
                "count": len(session_ids),
                "sample_session_ids": sample(session_ids),
                "description": description,
                "recommended_action": recommended_action,
            })

        add_category(
            "stale_lifecycle_current",
            lifecycle_current_sessions - lcm_any_sessions,
            severity="warn",
            description="Lifecycle current-session references that no longer have raw messages or summary nodes in LCM.",
            recommended_action="Inspect samples before cleanup; these are often old or ephemeral lifecycle rows, not automatic corruption.",
        )
        add_category(
            "stale_lifecycle_finalized",
            lifecycle_last_finalized_sessions - lcm_any_sessions,
            severity="warn",
            description="Lifecycle finalized-session references that no longer have raw messages or summary nodes in LCM.",
            recommended_action="Inspect samples before cleanup; only remove with an explicit backup-first lifecycle cleanup flow.",
        )
        if lifecycle_rows > 0:
            add_category(
                "lcm_message_sessions_without_lifecycle_reference",
                message_sessions - lifecycle_referenced_sessions,
                severity="notice",
                description="Raw-message sessions exist in LCM but are not referenced by current or finalized lifecycle state.",
                recommended_action="Usually safe as historical retained context; investigate only if the sessions should belong to an active conversation.",
            )
            add_category(
                "lcm_node_sessions_without_lifecycle_reference",
                node_sessions - lifecycle_referenced_sessions,
                severity="notice",
                description="Summary-node sessions exist in LCM but are not referenced by current or finalized lifecycle state.",
                recommended_action="Usually safe as historical retained context; verify expand/search still work before considering cleanup.",
            )

        if state_db_read_success:
            add_category(
                "lcm_message_sessions_missing_in_state",
                message_sessions - state_sessions,
                severity="notice",
                description="LCM raw-message sessions are absent from the Hermes session database.",
                recommended_action="Treat as retained or imported context unless the session should still be browsable in host session history.",
            )
            add_category(
                "lcm_node_sessions_missing_in_state",
                node_sessions - state_sessions,
                severity="notice",
                description="LCM summary-node sessions are absent from the Hermes session database.",
                recommended_action="Keep read-only; this can happen after host session pruning while LCM retained summaries remain useful.",
            )
            add_category(
                "state_only_sessions",
                state_sessions - lcm_any_sessions,
                severity="notice",
                description="Hermes host sessions exist without raw messages or summary nodes in LCM.",
                recommended_action="Usually benign for sessions outside LCM scope, ignored sessions, or sessions that never reached durable LCM ingest.",
            )

        warn_count = sum(1 for item in categories if item["severity"] == "warn")
        status = "warn" if warn_count else ("notice" if categories else "pass")
        summary = (
            "no lifecycle fragmentation categories detected"
            if not categories
            else f"{len(categories)} lifecycle fragmentation categories need review"
        )
        return {
            "read_only": True,
            "status": status,
            "summary": summary,
            "categories": categories,
        }

    @_synchronized
    def record_debt(
        self,
        conversation_id: str | None,
        *,
        kind: str,
        size_estimate: int,
    ) -> LifecycleState | None:
        if not conversation_id:
            return None
        state = self.get_by_conversation(conversation_id)
        if state is None:
            return None
        now = time.time()
        self._conn.execute(
            """
            UPDATE lcm_lifecycle_state
            SET debt_kind = ?,
                debt_size_estimate = ?,
                debt_updated_at = ?,
                updated_at = ?
            WHERE conversation_id = ?
            """,
            (kind, max(0, int(size_estimate or 0)), now, now, conversation_id),
        )
        self._conn.commit()
        return self.get_by_conversation(conversation_id)

    def clear_debt(self, conversation_id: str | None) -> LifecycleState | None:
        if not conversation_id:
            return None
        state = self.get_by_conversation(conversation_id)
        if state is None:
            return None
        now = time.time()
        self._conn.execute(
            """
            UPDATE lcm_lifecycle_state
            SET debt_kind = NULL,
                debt_size_estimate = 0,
                debt_updated_at = ?,
                updated_at = ?
            WHERE conversation_id = ?
            """,
            (now, now, conversation_id),
        )
        self._conn.commit()
        return self.get_by_conversation(conversation_id)

    @_synchronized
    def record_maintenance_attempt(self, conversation_id: str | None) -> LifecycleState | None:
        if not conversation_id:
            return None
        state = self.get_by_conversation(conversation_id)
        if state is None:
            return None
        now = time.time()
        self._conn.execute(
            """
            UPDATE lcm_lifecycle_state
            SET last_maintenance_attempt_at = ?,
                updated_at = ?
            WHERE conversation_id = ?
            """,
            (now, now, conversation_id),
        )
        self._conn.commit()
        return self.get_by_conversation(conversation_id)

    @_synchronized
    def record_reset(self, conversation_id: str | None) -> LifecycleState | None:
        if not conversation_id:
            return None
        state = self.get_by_conversation(conversation_id)
        if state is None:
            return None
        now = time.time()
        self._conn.execute(
            """
            UPDATE lcm_lifecycle_state
            SET last_reset_at = ?,
                debt_kind = NULL,
                debt_size_estimate = 0,
                debt_updated_at = ?,
                updated_at = ?
            WHERE conversation_id = ?
            """,
            (now, now, now, conversation_id),
        )
        self._conn.commit()
        return self.get_by_conversation(conversation_id)

    @_synchronized
    def prune_empty_sessions(
        self,
        *,
        protected_session_ids: set[str] | list[str] | tuple[str, ...] | None = None,
        max_age_hours: float | None = None,
    ) -> int:
        """Delete lifecycle rows for sessions with no stored data.

        A row is eligible when BOTH referenced session IDs
        (``current_session_id`` and ``last_finalized_session_id``)
        have zero messages AND zero summary_nodes in the main store.

        Only the lifecycle table is modified — messages, nodes, and FTS
        indexes are untouched (they already contain no data for these sessions).

        Args:
            protected_session_ids: Sessions that must never be deleted
                (typically the actively-bound engine session).
            max_age_hours: Only delete rows older than this many hours.
                ``None`` means delete all eligible rows regardless of age.

        Returns:
            Number of rows deleted.
        """
        conn = self._conn
        assert conn is not None
        protected = {str(s) for s in (protected_session_ids or ()) if s}

        conn.execute("BEGIN IMMEDIATE")
        try:
            sessions_with_data: set[str] = set()
            tables = {
                row[0] for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }

            def _session_has_data(session_id: str) -> bool:
                if not session_id:
                    return False
                if "messages" in tables and conn.execute(
                    "SELECT 1 FROM messages WHERE session_id = ? LIMIT 1",
                    (session_id,),
                ).fetchone():
                    return True
                if "summary_nodes" in tables and conn.execute(
                    "SELECT 1 FROM summary_nodes WHERE session_id = ? LIMIT 1",
                    (session_id,),
                ).fetchone():
                    return True
                return False

            if "messages" in tables:
                for row in conn.execute(
                    "SELECT DISTINCT session_id FROM messages"
                ).fetchall():
                    sessions_with_data.add(str(row[0]))
            if "summary_nodes" in tables:
                for row in conn.execute(
                    "SELECT DISTINCT session_id FROM summary_nodes"
                ).fetchall():
                    sessions_with_data.add(str(row[0]))

            now = time.time()
            max_age_seconds = (
                float(max_age_hours) * 3600.0
                if max_age_hours is not None
                else None
            )
            deleted = 0

            rows = conn.execute(
                "SELECT * FROM lcm_lifecycle_state"
            ).fetchall()
            for row in rows:
                cur = str(row["current_session_id"] or "")
                fin = str(row["last_finalized_session_id"] or "")

                if ((cur and cur in sessions_with_data)
                        or (fin and fin in sessions_with_data)):
                    continue

                refs = {r for r in (cur, fin) if r}
                if refs & protected:
                    continue

                if max_age_seconds is not None:
                    row_age = (
                        row["current_bound_at"]
                        or row["last_finalized_at"]
                        or row["updated_at"]
                    )
                    if row_age is not None and (now - float(row_age)) < max_age_seconds:
                        continue

                # Recheck against the tables right before deletion. BEGIN
                # IMMEDIATE blocks concurrent writers while this transaction is
                # open; this fresh query also keeps the safety check honest if
                # the broad snapshot logic above changes later.
                if _session_has_data(cur) or _session_has_data(fin):
                    continue

                conn.execute(
                    "DELETE FROM lcm_lifecycle_state WHERE conversation_id = ?",
                    (row["conversation_id"],),
                )
                deleted += 1

            if deleted:
                conn.commit()
            else:
                conn.rollback()
            return deleted
        except Exception:
            conn.rollback()
            raise

    def _clear_stuck_window_candidate(self, conn, session_id, *, before=None):
        """Keep the one recorded refusal in step with the durable frontier (#3211)."""
        key = f"stuck_window_candidate:{session_id}"
        if key not in self._stuck_window_keys:
            return False
        if before is None:
            conn.execute("DELETE FROM metadata WHERE key=?", (key,))
            return True
        else:
            return bool(conn.execute(
                "DELETE FROM metadata WHERE key=? AND "
                "CASE WHEN json_valid(value) THEN json_extract(value, '$.frontier') < ? ELSE 0 END",
                (key, before),
            ).rowcount)

    def advance_frontier(
        self,
        conversation_id: str | None,
        session_id: str,
        frontier_store_id: int,
    ) -> LifecycleState | None:
        if not conversation_id:
            return None
        with self._lock:
            state = self.get_by_conversation(conversation_id)
            if state is None or state.current_session_id != session_id:
                return state
            frontier = int(frontier_store_id or 0)
            now = time.time()
            conn = self._conn
            assert conn is not None
            # MAX() in SQL keeps the advance monotonic even if a concurrent
            # writer bumped the frontier between the read above and this write.
            # A Python-side max() over the stale read could otherwise regress
            # the checkpoint and force the same range to be compacted twice.
            cursor = conn.execute(
                """
                UPDATE lcm_lifecycle_state
                SET current_frontier_store_id = MAX(current_frontier_store_id, ?),
                    updated_at = ?
                WHERE conversation_id = ? AND current_session_id = ?
                """,
                (frontier, now, conversation_id, session_id),
            )
            if cursor.rowcount == 0:
                return self.get_by_conversation(conversation_id)
            cleared = frontier > state.current_frontier_store_id and self._clear_stuck_window_candidate(
                conn, session_id, before=frontier)
            conn.commit()
            if cleared:
                self._stuck_window_keys.pop(f"stuck_window_candidate:{session_id}", None)
            return self.get_by_conversation(conversation_id)

    @_synchronized
    def record_window_binding(
        self, conversation_id: str | None, session_id: str | None, engine_token: str, *, bound_at: float | None = None,
    ) -> None:
        """#2938: name the process and engine that bound this conversation for this session (no DDL).

        The write never waits on another connection's write lock: a session start must not stall for the busy
        timeout. Under a held lock it raises at once and the previous record stays; adoption treats a record older
        than the window's latest bind as no evidence of a gone or left window (`_window_adoption_reason`), and the
        engine finishes the write later (`DeferredWindowBindingWrite`). `bound_at` is the binding process's own bind
        time; a write never replaces a record with a later `bound_at` (T1-750 add8), and on an equal one the later
        write wins (add9: one clock tick, the natural order within one process).
        """
        if not conversation_id or not session_id:
            return
        record = {"v": 1, "session_id": session_id, "pid": os.getpid(), "host": _process_host(),
                  "engine": engine_token, "bound_at": time.time() if bound_at is None else bound_at}
        conn = sqlite3.connect(str(self.db_path), timeout=WINDOW_BINDING_BUSY_TIMEOUT_MS / 1000.0,
                               isolation_level=None)
        try:
            conn.execute(f"PRAGMA busy_timeout={WINDOW_BINDING_BUSY_TIMEOUT_MS}")
            conn.execute(
                "INSERT INTO metadata (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value "
                "WHERE CASE WHEN json_valid(metadata.value) "
                "THEN COALESCE(CAST(json_extract(metadata.value, '$.bound_at') AS REAL) "
                "BETWEEN -1e300 AND 1e300, 0) = 0 "
                "OR CAST(json_extract(excluded.value, '$.bound_at') AS REAL) "
                ">= CAST(json_extract(metadata.value, '$.bound_at') AS REAL) ELSE 1 END",
                (window_binding_key(conversation_id), json.dumps(record, sort_keys=True)),
            )
        finally:
            conn.close()

    def _window_adoption_reason(
        self, conn: sqlite3.Connection, other: LifecycleState, session_id: str, engine_token: str, now: float,
        bound_elsewhere=None,
    ) -> str | None:
        """Why another binding of this session is not live, or None when it is (never adopt from it)."""
        row = conn.execute("SELECT value FROM metadata WHERE key = ?",
                           (window_binding_key(other.conversation_id),)).fetchone()
        try:
            record = json.loads(row[0]) if row and row[0] else None
        except ValueError:
            record = None
        if not (isinstance(record, dict) and record.get("v") == 1 and record.get("session_id") == session_id):
            record = None
        bound_at = None
        if record is not None:
            try:
                bound_at = float(record.get("bound_at"))
                pid = int(record.get("pid"))
                if not math.isfinite(bound_at):
                    raise ValueError(bound_at)
            except (TypeError, ValueError, OverflowError):
                record, bound_at = None, None  # add10 (R7, N4): no record, and no activity from it
        if record is not None and record.get("host") == _process_host():
            if (pid == os.getpid() and record.get("engine") == engine_token
                    and (other.current_bound_at or 0) <= bound_at
                    and not (bound_elsewhere and bound_elsewhere(session_id, other.conversation_id))):
                return "left"  # this engine made the latest bind of that window, has rebound since, and no other
                # live engine of this process is bound to it
            if pid != os.getpid() and not _pid_running(pid) and (other.current_bound_at or 0) <= bound_at:
                return "gone"  # a record older than the window's latest bind (its write was skipped) proves nothing
        stored = conn.execute(
            "SELECT MAX(ingested_at) FROM messages WHERE session_id = ? AND conversation_id = ?",
            (session_id, other.conversation_id),
        ).fetchone()[0]
        activity = max(float(stored or 0), float(other.current_bound_at or 0), float(bound_at or 0),
                       float(other.last_finalized_at or 0) if other.current_session_id is None else 0.0)
        if now - activity > FRONTIER_ADOPTION_GRACE_S:
            return "idle"
        return None

    @_synchronized
    def adopt_idle_window_frontier(
        self, conversation_id: str | None, session_id: str | None, engine_token: str, *, now: float | None = None,
        bound_elsewhere=None,
    ) -> dict[str, Any] | None:
        """#2938: take over the published frontier of a non-live window of the same session.

        One write transaction: the adopting window's frontier moves to the other window's published
        frontier (cut at the first row no summary node of the session covers), and a still-current other
        binding is retired as F3's re-own retires it. No messages row changes. Returns what was adopted.
        """
        if not conversation_id or not session_id:
            return None
        conn = self._conn
        now = time.time() if now is None else now
        mine = self.get_by_conversation(conversation_id)
        if mine is None or mine.current_session_id != session_id or not conn.execute(
            "SELECT 1 FROM lcm_lifecycle_state WHERE conversation_id != ? AND (current_session_id = ? "
            "OR (current_session_id IS NULL AND last_finalized_session_id = ?)) AND MAX("
            "COALESCE(current_frontier_store_id, 0), COALESCE(last_finalized_frontier_store_id, 0)) > ? LIMIT 1",
            (conversation_id, session_id, session_id, int(mine.current_frontier_store_id or 0)),
        ).fetchone():
            return None  # read-only pre-check: no write lock unless a window of this session is ahead
        conn.execute("BEGIN IMMEDIATE")
        try:
            mine = self.get_by_conversation(conversation_id)
            if mine is None or mine.current_session_id != session_id:
                conn.rollback()
                return None
            start = int(mine.current_frontier_store_id or 0)
            candidates = []
            for row in conn.execute(
                "SELECT * FROM lcm_lifecycle_state WHERE conversation_id != ? "
                "AND (current_session_id = ? OR (current_session_id IS NULL AND last_finalized_session_id = ?))",
                (conversation_id, session_id, session_id),
            ).fetchall():
                other = self._row_to_state(row)
                if other.current_session_id == session_id:
                    frontier = int(other.current_frontier_store_id or 0)
                elif other.last_reset_at is None or (other.last_finalized_at or 0) >= other.last_reset_at:
                    frontier = int(other.last_finalized_frontier_store_id or 0)
                else:
                    continue
                if frontier > start:
                    candidates.append((frontier, other))
            if not candidates:
                conn.rollback()
                return None
            frontier, other = max(candidates, key=lambda item: (item[0], item[1].conversation_id))
            reason = self._window_adoption_reason(conn, other, session_id, engine_token, now, bound_elsewhere)
            if reason is None:
                conn.rollback()
                return None
            # Rule 44: adopt only the prefix every row of which a summary node of this session covers.
            covered = """
                SELECT source.value FROM summary_nodes AS node, json_each(node.source_ids) AS source
                WHERE node.session_id = ? AND node.source_type = 'messages'
            """  # evaluated once (uncorrelated), as the re-own selection does
            gap = conn.execute(
                "SELECT MIN(store_id) FROM messages WHERE session_id = ? AND store_id > ? AND store_id <= ? "
                f"AND store_id NOT IN ({covered})",
                (session_id, start, frontier, session_id),
            ).fetchone()[0]
            if gap is not None:
                # Cut on the session's last covered row before the gap (store ids are global across sessions).
                last = conn.execute(
                    "SELECT MAX(store_id) FROM messages WHERE session_id = ? AND store_id > ? AND store_id < ?",
                    (session_id, start, int(gap)),
                ).fetchone()[0]
                frontier = int(last) if last is not None else start
            if frontier <= start:
                conn.rollback()
                return None
            updated = conn.execute(
                "UPDATE lcm_lifecycle_state SET current_frontier_store_id = ?, updated_at = ? "
                "WHERE conversation_id = ? AND current_session_id = ? AND current_frontier_store_id = ?",
                (frontier, now, conversation_id, session_id, start),
            ).rowcount
            if updated != 1:
                conn.rollback()
                return None
            if other.current_session_id == session_id:
                published = int(other.current_frontier_store_id or 0)
                conn.execute(
                    """
                    UPDATE lcm_lifecycle_state
                    SET current_session_id = NULL, current_frontier_store_id = 0,
                        last_finalized_session_id = :sid, last_finalized_at = :now, updated_at = :now,
                        last_finalized_frontier_store_id = CASE
                            WHEN last_finalized_session_id = :sid
                             AND (last_reset_at IS NULL OR COALESCE(last_finalized_at, 0) >= last_reset_at)
                            THEN MAX(:published, last_finalized_frontier_store_id)
                            ELSE :published END
                    WHERE conversation_id = :other AND current_session_id = :sid
                    """,
                    {"sid": session_id, "now": now, "published": published, "other": other.conversation_id},
                )
            adoption = {"from": other.conversation_id, "frontier": frontier, "prior": start, "reason": reason,
                        "at": now}
            conn.execute(
                "INSERT INTO metadata (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (adopted_frontier_key(conversation_id), json.dumps(adoption, sort_keys=True)),
            )
            conn.commit()
            return adoption
        except BaseException:
            conn.rollback()
            raise

    @staticmethod
    def stage_frontier_advance(
        conn: sqlite3.Connection,
        conversation_id: str,
        session_id: str,
        frontier_store_id: int,
    ) -> None:
        """Stage a monotonic frontier advance in a caller-owned transaction.

        This intentionally uses the publishing DAG connection rather than the
        lifecycle connection or ``self._lock``. SQLite serializes the whole
        node/frontier write transaction; the conditional UPDATE linearizes it
        against bind/rollover writers, while MAX keeps same-session advances
        monotonic.
        """
        cursor = conn.execute(
            """
            UPDATE lcm_lifecycle_state
            SET current_frontier_store_id = MAX(current_frontier_store_id, ?),
                updated_at = ?
            WHERE conversation_id = ? AND current_session_id = ?
            """,
            (
                int(frontier_store_id or 0),
                time.time(),
                conversation_id,
                session_id,
            ),
        )
        if cursor.rowcount == 1:
            return
        row = conn.execute(
            "SELECT current_session_id FROM lcm_lifecycle_state "
            "WHERE conversation_id = ?",
            (conversation_id,),
        ).fetchone()
        if row is None:
            raise RuntimeError(
                "Cannot publish summary without lifecycle state"
            )
        raise LifecycleBindingChangedError(
            "Lifecycle session binding changed during summary publication"
        )

    def stage_compaction_publication(
        self,
        conn: sqlite3.Connection,
        conversation_id: str,
        session_id: str,
        publication_node_id: int,
        expected_frontier_store_id: int,
        covered_store_ids: list[int],
        excluded_store_ids: list[int] | None = None,
        filter_exclusion_proofs: dict[int, Any] | None = None,
        carried_ranges: list[tuple[str, int, int]] | None = None,
        copy_exclusion_proofs: dict[int, int] | None = None,
        copy_matches=None,
        reowned_store_ids: list[int] | None = None,
        publisher_is_delegate=None,
        *,
        store_complete: bool = True,
    ) -> int:
        """Validate and stage one contiguous compaction-frontier advance.

        The caller owns the node/frontier transaction. The expected frontier is
        its optimistic publication generation.
        """
        expected_frontier = max(0, int(expected_frontier_store_id or 0))
        all_covered_ids = sorted(
            {int(store_id) for store_id in covered_store_ids if int(store_id) > 0}
        )
        if not all_covered_ids:
            raise LifecyclePublicationConflictError(
                "Compaction publication has no durable source coverage"
            )
        covered_end = max(expected_frontier, all_covered_ids[-1])
        covered_ids = [
            store_id
            for store_id in all_covered_ids
            if store_id > expected_frontier
        ]
        excluded_ids = sorted(
            {
                int(store_id)
                for store_id in (excluded_store_ids or [])
                if expected_frontier < int(store_id) <= covered_end
            }
        )
        if set(covered_ids) & set(excluded_ids):
            raise LifecyclePublicationConflictError(
                "Compaction publication coverage overlaps an explicit exclusion"
            )
        exclusion_proofs = filter_exclusion_proofs or {}
        copy_proofs = {int(c): int(t) for c, t in (copy_exclusion_proofs or {}).items()
                       if expected_frontier < int(c) <= covered_end}
        if not set(copy_proofs) <= set(excluded_ids):
            raise LifecyclePublicationConflictError("Compaction publication copy proof is not excluded")
        allowed_carry_ranges = [
            (str(source_session_id), int(start), int(end))
            for source_session_id, start, end in (carried_ranges or [])
            if source_session_id and 0 <= int(start) < int(end)
        ]

        def row_is_owned(row: Any) -> bool:
            store_id, owner_session_id = int(row[0]), str(row[1] or "")
            return owner_session_id == session_id or any(
                owner_session_id == source_session_id
                and start < store_id <= end
                for source_session_id, start, end in allowed_carry_ranges
            )

        snapshot_ids = sorted(
            set(all_covered_ids + excluded_ids + list(exclusion_proofs) + list(copy_proofs.values()))
        )
        snapshot_sql = """
            SELECT m.store_id, m.session_id, m.conversation_id, m.content, m.role,
                   m.tool_call_id, m.tool_calls, m.tool_name
            FROM json_each(?) AS source
            CROSS JOIN messages AS m
            WHERE m.store_id = source.value
            ORDER BY m.store_id
        """
        snapshot_rows = conn.execute(snapshot_sql, (str(snapshot_ids),)).fetchall()
        if (
            [int(row[0]) for row in snapshot_rows] != snapshot_ids
            or not all(row_is_owned(row) for row in snapshot_rows)
        ):
            raise LifecyclePublicationConflictError(
                "Compaction publication source ownership changed"
            )
        reowned_ids = []
        reowned_from = set()
        predecessors = None
        if conversation_id != session_id and any(
            str(row[2] or "").strip() not in {"", conversation_id} for row in snapshot_rows
        ):
            binding = conn.execute(
                "SELECT current_session_id FROM lcm_lifecycle_state WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            if binding is not None and binding[0] == session_id:
                predecessors = rotation_predecessor_session_ids(conn, session_id)
                chain = [session_id, *predecessors]
                position = {source: index for index, source in enumerate(chain)}
                provisional_ids = [
                    int(row[0]) for row in snapshot_rows
                    if row[1] in position and row[2] in position
                    and position[row[1]] <= position[row[2]]
                ] if conversation_id not in position else []
            else:
                provisional_ids = []
            if provisional_ids:
                selected = conn.execute(
                    """
                    SELECT store_id, conversation_id, session_id FROM messages
                    WHERE COALESCE(source, '') != ?
                      AND store_id IN (SELECT value FROM json_each(?))
                      AND store_id NOT IN (
                          SELECT source.value
                          FROM summary_nodes AS node, json_each(node.source_ids) AS source
                          WHERE node.source_type = 'messages' AND node.node_id != ?
                            AND source.value IN (SELECT value FROM json_each(?))
                      )
                    ORDER BY store_id
                    """,
                    (_DELEGATE_SOURCE, str(provisional_ids), publication_node_id, str(provisional_ids)),
                ).fetchall()
                reowned_ids = [int(row[0]) for row in selected]
                if reowned_ids:
                    updated = conn.execute(
                        "UPDATE messages SET conversation_id = ? "
                        "WHERE store_id IN (SELECT value FROM json_each(?))",
                        (conversation_id, str(reowned_ids)),
                    ).rowcount
                    if updated != len(reowned_ids):
                        raise LifecyclePublicationConflictError("Compaction publication re-owned row count changed")
                    reowned_from = {row[1] for row in selected}
                    # Keep the exact occurrences for a later bind to the original session-id
                    # conversation. The receipt rolls back with the ownership and frontier.
                    own_session_rows: dict[str, list[int]] = {}
                    for store_id, old_owner, source_session in selected:
                        if old_owner == source_session:
                            own_session_rows.setdefault(source_session, []).append(store_id)
                    for source_session, store_ids in own_session_rows.items():
                        conn.execute(
                            """
                            INSERT INTO metadata (key, value) VALUES (?, ?)
                            ON CONFLICT(key) DO UPDATE SET value = CASE WHEN
                                json_type(CASE WHEN json_valid(metadata.value) THEN metadata.value END) = 'array'
                            THEN (
                                SELECT json_group_array(value) FROM (
                                    SELECT value FROM json_each(metadata.value) WHERE type = 'integer'
                                    UNION SELECT value FROM json_each(excluded.value)
                                )
                            ) ELSE excluded.value END
                            """,
                            (reowned_session_rows_key(source_session), json.dumps(store_ids)),
                        )
                        # The gateway can replace the session-keyed proof after this
                        # commit. Keep the old window's proof and its digest twin together.
                        proof_key = f"{COMPACTION_COMMIT_PROOF_METADATA_PREFIX}:{source_session}"
                        snapshot_key = f"{HOST_OCCURRENCE_SNAPSHOT_PREFIX}:{source_session}"
                        conn.execute(
                            """
                            INSERT INTO metadata (key, value)
                            SELECT 'reowned_' || saved.key, saved.value
                            FROM metadata AS saved, metadata AS proof
                            WHERE saved.key IN (?, ?) AND proof.key = ? AND json_extract(
                                CASE WHEN json_valid(proof.value) THEN proof.value END, '$.conversation_id'
                            ) = ?
                            ON CONFLICT(key) DO UPDATE SET value = excluded.value
                            """,
                            (proof_key, snapshot_key, proof_key, source_session),
                        )
                    snapshot_rows = conn.execute(snapshot_sql, (str(snapshot_ids),)).fetchall()
        offending = [row for row in snapshot_rows if str(row[2] or "").strip() not in {"", conversation_id}]
        if offending:
            if predecessors is None:
                predecessors = rotation_predecessor_session_ids(conn, session_id)
            provisional_sessions = {session_id, *predecessors}
            conflict_sessions = provisional_sessions if conversation_id in provisional_sessions else {session_id}
            if all(row[1] in conflict_sessions for row in offending):
                owners = {row[2] for row in offending}
                if len(owners) == 1 and not (publisher_is_delegate and publisher_is_delegate()):
                    other_conversation_id, = owners
                    if conn.execute(
                        "SELECT 1 FROM lcm_lifecycle_state WHERE conversation_id = ?", (other_conversation_id,),
                    ).fetchone():
                        raise LifecycleOtherWindowConflictError(
                            other_conversation_id, frozenset(int(row[0]) for row in offending),
                        )
            raise LifecyclePublicationConflictError(
                "Compaction publication source ownership changed"
            )
        snapshot_by_id = {int(row[0]): row for row in snapshot_rows}
        if any(
            snapshot_by_id[store_id][3] != proof
            for store_id, proof in exclusion_proofs.items()
        ):
            raise LifecyclePublicationConflictError(
                "Compaction publication filter exclusion changed"
            )
        if copy_proofs:
            twin_ids = sorted(set(copy_proofs.values()))
            node_covered = {int(row[0]) for row in conn.execute(
                "SELECT source.value FROM summary_nodes AS node, json_each(node.source_ids) AS source "
                "WHERE node.source_type='messages' "
                "AND source.value IN (SELECT value FROM json_each(?))",
                (str(twin_ids),),
            ).fetchall()}
            for copy, twin in copy_proofs.items():
                same = tuple(snapshot_by_id[copy][3:]) == tuple(snapshot_by_id[twin][3:])
                if (twin >= copy or twin not in node_covered or not (
                        same or copy_matches and copy_matches(conn, snapshot_by_id[copy], snapshot_by_id[twin]))):
                    raise LifecyclePublicationConflictError("Compaction publication copy exclusion changed")
        owned_ranges = [(session_id, expected_frontier, covered_end)]
        owned_ranges.extend(
            (source, max(expected_frontier, start), min(covered_end, end))
            for source, start, end in allowed_carry_ranges
            if max(expected_frontier, start) < min(covered_end, end)
        )
        rows_by_store_id = {}
        for offset in range(0, len(owned_ranges), _OWNERSHIP_QUERY_MAX_RANGES):
            range_batch = owned_ranges[offset:offset + _OWNERSHIP_QUERY_MAX_RANGES]
            ownership_clause = " OR ".join(
                "(session_id = ? AND store_id > ? AND store_id <= ?)"
                for _item in range_batch
            )
            ownership_args = [value for item in range_batch for value in item]
            # #581: the obligation is this conversation's rows (and blank ones); another
            # conversation's rows under the same session follow that conversation's lifecycle
            # and are never accepted as coverage (checked above). `IN (?, '')` keeps every
            # range a seek on idx_msg_conversation_session (writes store the id stripped, '' blank);
            # a store holding legacy unnormalized ids adds those values, so no owned row is missed.
            owned_clause, owned_args = owned_conversation_clause(conn, conversation_id)
            for row in conn.execute(
                "SELECT store_id, session_id FROM messages WHERE ("
                + ownership_clause
                + ") AND "
                + owned_clause,
                [*ownership_args, *owned_args],
            ).fetchall():
                rows_by_store_id[int(row[0])] = row
        # A store-complete leaf may read skipped provisional rows. Recheck the
        # interval here too: a row discovered only now must roll back this leaf.
        provisional_owners = provisional_publication_owners(
            conn, conversation_id, session_id, predecessors, store_complete=store_complete,
        )
        for source, start, end in owned_ranges:
            if owners := provisional_owners.get(source):
                for row in select_unpublished_provisional_rows(
                    conn, "store_id, session_id", source, owners, start, end, publishing_node_id=publication_node_id,
                ):
                    rows_by_store_id[int(row[0])] = row
        rows = [rows_by_store_id[store_id] for store_id in sorted(rows_by_store_id)]
        authoritative_ids = [int(row[0]) for row in rows]
        proven_ids = sorted(covered_ids + excluded_ids)
        # A covered or explicitly excluded row is already accounted for.
        # Only the remaining rows can change the authoritative coverage.
        unproven_ids = rows_by_store_id.keys() - set(all_covered_ids) - set(excluded_ids)
        copies = known_head_copy_ids(conn, store_ids=sorted(unproven_ids))
        authoritative_ids = [store_id for store_id in authoritative_ids if store_id not in copies]
        if authoritative_ids != proven_ids:
            raise LifecyclePublicationConflictError(
                _compaction_coverage_conflict_message(
                    expected_frontier, authoritative_ids, covered_ids, excluded_ids
                )
            )
        if conn.execute(
            """
            SELECT 1
            FROM summary_nodes AS node, json_each(node.source_ids) AS source
            WHERE node.session_id = ? AND node.source_type = 'messages'
              AND node.node_id != ?
              AND source.value IN (SELECT value FROM json_each(?))
            LIMIT 1
            """,
            (session_id, publication_node_id, str(all_covered_ids)),
        ).fetchone():
            raise LifecyclePublicationConflictError(
                "Compaction publication source lineage is already claimed"
            )
        row = conn.execute(
            """
            SELECT current_session_id, current_frontier_store_id
            FROM lcm_lifecycle_state
            WHERE conversation_id = ?
            """,
            (conversation_id,),
        ).fetchone()
        if row is None:
            raise RuntimeError("Cannot publish summary without lifecycle state")
        if str(row[0] or "") != session_id:
            raise LifecycleBindingChangedError(
                "Lifecycle session binding changed during summary publication"
            )
        actual_frontier = int(row[1] or 0)
        if actual_frontier != expected_frontier:
            raise LifecyclePublicationConflictError(
                "Compaction publication frontier generation changed "
                f"(expected={expected_frontier}, actual={actual_frontier})"
            )
        self.stage_frontier_advance(
            conn,
            conversation_id,
            session_id,
            covered_end,
        )
        self._clear_stuck_window_candidate(conn, session_id)
        if reowned_ids:
            # Preserve the provisional frontier for its old nodes without leaving S current
            # twice. A stale engine can still write new provisional rows for a later leaf.
            now = time.time()
            conn.execute(
                """
                UPDATE lcm_lifecycle_state
                SET current_session_id = NULL, current_frontier_store_id = 0,
                    last_finalized_session_id = :sid, last_finalized_at = :now, updated_at = :now,
                    last_finalized_frontier_store_id = CASE
                        WHEN last_finalized_session_id = :sid
                         AND (last_reset_at IS NULL OR COALESCE(last_finalized_at, 0) >= last_reset_at)
                        THEN MAX(current_frontier_store_id, last_finalized_frontier_store_id)
                        ELSE current_frontier_store_id END
                WHERE conversation_id IN (SELECT value FROM json_each(:owners)) AND current_session_id = :sid
                """,
                {"sid": session_id, "now": now, "owners": json.dumps(sorted(reowned_from))},
            )
        if reowned_store_ids is not None:
            reowned_store_ids[:] = reowned_ids
        return covered_end
