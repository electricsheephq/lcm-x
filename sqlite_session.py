"""Explicit SQLite open recipes; schema and connection lifetime stay with stores."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import sqlite3
import threading
import logging

from .db_bootstrap import SharedConnection, existing_sqlite_target, require_existing_db, writer_connection


@dataclass(frozen=True)
class ConnectionPolicy:
    """An exact connect call and the ordered operations before its row factory.

    Keyword pairs deliberately distinguish an omitted SQLite default from an
    explicitly supplied value (especially isolation_level=None and uri=True).
    A None row_factory leaves SQLite's default tuple rows untouched.
    Callbacks retain the caller's live bootstrap bindings and ownership timing.
    No schema, retries, transaction or close policy is added here.
    """

    database: str
    connect_kwargs: tuple[tuple[str, object], ...]
    before_row_factory: tuple[str | Callable[[sqlite3.Connection], None], ...]
    row_factory: type[sqlite3.Row] | None
    on_open: Callable[[sqlite3.Connection], None] | None
    on_setup_error: Callable[[Exception], None] | None


_OPENED_CONNS_ON_ERROR: ContextVar[list[sqlite3.Connection] | None] = ContextVar(
    "lcm_opened_conns_on_error", default=None,
)


@contextmanager
def close_opened_connections_on_error() -> Iterator[None]:
    """Close every SQLite handle opened inside this block if initialization raises."""
    opened: list[sqlite3.Connection] = []
    token = _OPENED_CONNS_ON_ERROR.set(opened)
    try:
        yield
    except BaseException:
        for conn in reversed(opened):
            try:
                conn.close()
            except Exception:
                pass
        raise
    finally:
        _OPENED_CONNS_ON_ERROR.reset(token)


def open_connection(policy: ConnectionPolicy) -> sqlite3.Connection:
    """Run exactly the supplied recipe, preserving caller-owned error cleanup."""
    kwargs = dict(policy.connect_kwargs)
    read_only = kwargs.get("uri") and "mode=ro" in policy.database
    database = policy.database
    if not read_only and not kwargs.get("uri") and database != ":memory:" and require_existing_db():
        database, use_uri = existing_sqlite_target(database)
        if use_uri:
            kwargs["uri"] = True
    if read_only and kwargs.get("check_same_thread") is False:
        kwargs.setdefault("factory", SharedConnection)
    conn = (sqlite3.connect if read_only else writer_connection)(database, **kwargs)
    tracked = _OPENED_CONNS_ON_ERROR.get()
    if tracked is not None:
        tracked.append(conn)
    # Some stores publish the handle (and create their lock) before setup.
    # Those operations were outside their setup exception handler as well.
    if policy.on_open is not None:
        policy.on_open(conn)
    try:
        for operation in policy.before_row_factory:
            if isinstance(operation, str):
                conn.execute(operation)
            else:
                operation(conn)
        if policy.row_factory is not None:
            conn.row_factory = policy.row_factory
    except Exception as exc:
        if policy.on_setup_error is not None:
            policy.on_setup_error(exc)
        raise
    return conn


class TransactionOwner:
    """Join transactions on one store connection under its existing lock.

    The default retains implicit first-write opening. Explicit owners request
    BEGIN IMMEDIATE at entry. Savepoints, retry policies and schema scripts
    retain their existing owners; this primitive does not absorb those paths.
    """

    _active_owners = ContextVar("sqlite_transaction_owners", default=())

    @classmethod
    def owns_connection(cls, conn: sqlite3.Connection) -> bool:
        """Connection-level helpers must join an owner in this execution context."""
        return any(owner.owns(conn) and owner._owner_thread == threading.get_ident()
                   for owner in cls._active_owners.get())

    @classmethod
    def ingest_state_for(cls, conn):
        """The foreground attempt in this thread, including its unbegun owner."""
        return next((owner.ingest_state for owner in cls._active_owners.get()
                     if owner.owns(conn) and owner._owner_thread == threading.get_ident()), None)

    def __init__(self, lock: AbstractContextManager[object]) -> None:
        self._lock = lock
        self._active_connection: sqlite3.Connection | None = None
        self._owner_thread: int | None = None
        self.rollback_failures = 0
        self.callback_failures = 0
        self.on_commit: list[Callable[[], None]] = []
        self.on_rollback: list[Callable[[], None]] = []
        self.ingest_state = None

    def owns(self, conn: sqlite3.Connection) -> bool:
        """Whether an enclosing atomic scope owns this connection, even before a write."""
        return self._active_connection is conn

    def commit(self, conn: sqlite3.Connection) -> None:
        """Flush standalone helper writes; an enclosing atomic block flushes itself."""
        if self._active_connection is None or self._active_connection is not conn:
            conn.commit()
        elif self.ingest_state is not None:
            self.ingest_state.sync()

    @contextmanager
    def atomic(self, conn: sqlite3.Connection, *, immediate: bool = False) -> Iterator[None]:
        with self._lock:
            if self._active_connection is conn:
                state = self.ingest_state
                if state is not None:
                    state.sync()
                if state is not None and state.phase == "prelock":
                    state.acquire()
                elif immediate and not conn.in_transaction:
                    # An empty enclosing scope has not reserved the database yet; reserve it here so a nested
                    # read-before-write keeps BEGIN IMMEDIATE semantics. The enclosing owner still commits.
                    conn.execute("BEGIN IMMEDIATE")
                yield
                return
            if immediate:
                conn.execute("BEGIN IMMEDIATE")
            self._active_connection = conn
            self._owner_thread = threading.get_ident()
            token = self._active_owners.set((*self._active_owners.get(), self))
            self.on_commit, self.on_rollback = [], []
            committed = rolled_back = False
            try:
                yield
                conn.commit()
                committed = True
            except BaseException as exc:
                try:
                    conn.rollback()
                    rolled_back = True
                except Exception:
                    self.rollback_failures += 1
                    logging.getLogger(__name__).warning("SQLite rollback failed; preserving original exception", exc_info=True)
                raise exc
            finally:
                self._active_connection = None
                self._owner_thread = None
                try:
                    self._active_owners.reset(token)
                except ValueError:
                    pass
                callbacks = self.on_commit if committed else self.on_rollback if rolled_back else ()
                self.on_commit, self.on_rollback = [], []
                for callback in callbacks:
                    try:
                        callback()
                    except Exception:
                        self.callback_failures += 1
                        logging.getLogger(__name__).warning("SQLite completion callback failed", exc_info=True)
