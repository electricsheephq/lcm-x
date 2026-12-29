"""Shared SQLite bootstrap helpers for hermes-lcm.

This module keeps startup DB initialization in one place so store/DAG use the
same schema-version marker, PRAGMA settings, and FTS repair behavior.
"""

from __future__ import annotations

import errno
import json
from functools import lru_cache
import logging
import math
import os
import re
import shutil
import sqlite3
import struct
import sys
import threading
import time
import types
import unicodedata
import uuid
import weakref
from contextlib import closing, contextmanager, suppress
from contextvars import ContextVar
from pathlib import Path
from typing import Callable, Iterable, Sequence
from urllib.parse import unquote

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None

from .config import _parse_bool_env, identity_anchor_enabled, lcm_env_get, sqlite_mmap_size
from .schema_families import SchemaFinding

logger = logging.getLogger(__name__)
_wal_reset_warned = False  # no lock: a rare duplicate warning beats a lock a forked child could inherit held
_stores_on_host_list: set[tuple[int, str]] = set()  # no lock either: an entry made twice does no harm
LEGACY_COVERAGE_LINE_PREFIX = "legacy_coverage_line:"
SQLITE_WAL_RESET_ACTION = (
    "Upgrade to a Python whose SQLite is 3.51.3 or newer "
    "(or 3.50.7+ on the 3.50 branch, 3.44.6+ on the 3.44 branch)."
)


def rotation_predecessor_metadata_key(session_id: str) -> str:
    return f"rotation_predecessor_session:{session_id}"


def rotation_predecessor_session_ids(
    conn: sqlite3.Connection, session_id: str, max_hops: int = 32,
) -> list[str]:
    """Read the recorded compression-boundary chain, nearest predecessor first."""
    def read_metadata(key):
        row = conn.execute(
            "SELECT value FROM metadata WHERE key = ?", (key,),
        ).fetchone()
        return json.loads(row[0]) if row and row[0] else None

    return walk_rotation_predecessors(read_metadata, session_id, max_hops)


SESSION_BEGAN_SINCE_KEY = "session_began_since"  # when this store wrote its first note of the next kind


def session_began_key(session_id: str) -> str:
    return f"session_began:{session_id}"


def session_route_names_key(session_id: str) -> str:
    return f"session_route_names:{session_id}"


def session_route_names(conn: sqlite3.Connection, conversation_id: str, session_id: str) -> list[str]:
    """#1250: the other conversation ids that Hermes gave this same session (``/handoff``).

    The bind records them (``LCMEngine._record_session_route_names``), for one conversation; any other gets none.
    ``LCM_IDENTITY_ANCHOR=false`` turns the takeover off, so then there are none."""
    if not identity_anchor_enabled():
        return []
    row = conn.execute("SELECT value FROM metadata WHERE key = ?", (session_route_names_key(session_id),)).fetchone()
    try:
        record = json.loads(row[0]) if row and row[0] else {}
        return list(record["names"]) if record.get("conversation") == conversation_id else []
    except (AttributeError, KeyError, TypeError, ValueError):
        return []


def walk_rotation_predecessors(read_metadata, session_id: str, max_hops: int) -> list[str]:
    predecessors = []
    current = session_id
    for _ in range(max_hops):
        try:
            predecessor = read_metadata(rotation_predecessor_metadata_key(current))
        except Exception:
            break
        if not isinstance(predecessor, str) or not predecessor or predecessor == session_id or predecessor in predecessors:
            break
        predecessors.append(predecessor)
        current = predecessor
    return predecessors


def sqlite_wal_reset_affected(version_info=None) -> bool:
    """Whether the linked SQLite version lacks the WAL-reset fix/backports."""
    v = sqlite3.sqlite_version_info if version_info is None else version_info
    return ((3, 7, 0) <= v < (3, 51, 3)
            and not (3, 50, 7) <= v < (3, 51, 0)
            and not (3, 44, 6) <= v < (3, 45, 0))


def sqlite_wal_reset_warning(version: str) -> str:
    return (
        f"Linked SQLite {version} has the WAL-reset bug (#1085). "
        "In WAL mode with several connections, whole recently committed transactions can vanish. "
        "Fixed in SQLite 3.51.3."
    )


class SchemaVersionTooNewError(RuntimeError):
    """Raised when a database was written by a newer LCM schema than this build.

    Opening and migrating such a database with older code risks silently
    corrupting data written under semantics this build does not understand, so
    we refuse rather than degrade.
    """


# The core schema ladder stops at 5. Optional embedding tables are NOT part of
# this counter: they are created lazily+idempotently by VectorStore on first use
# (see ``ensure_embedding_tables`` / ``VectorStore._ensure_embedding_schema``) and
# recorded via the named ``embeddings_v1`` migration-state marker instead of a
# numeric bump. This keeps a disabled install at schema_version 5 with no
# embedding tables, fully openable by a base build, and leaves the numeric
# counter free for the temporal train so neither collides on a v6.
SCHEMA_VERSION = 5
SQLITE_BUSY_TIMEOUT_MS = 30_000
WAL_AUTOCHECKPOINT_PAGES = 500  # about 2 MB
_MIN_DISK_SPACE_BYTES = 50 * 1024 * 1024
REQUIRED_CORE_TABLES = (
    "messages",
    "metadata",
    "summary_nodes",
    "lcm_lifecycle_state",
    "lcm_migration_state",
    "messages_fts",
    "nodes_fts",
)


class ExternalContentFtsSpec:
    def __init__(
        self,
        *,
        table_name: str,
        content_table: str,
        content_rowid: str,
        indexed_column: str,
        trigger_sqls: Sequence[str],
        tokenize: str = "",
    ) -> None:
        self.table_name = table_name
        self.content_table = content_table
        self.content_rowid = content_rowid
        self.indexed_column = indexed_column
        self.trigger_sqls = tuple(trigger_sqls)
        self.tokenize = tokenize


def _is_sqlite_lock_error(exc: BaseException) -> bool:
    """Return True when an exception chain represents SQLite lock contention."""
    lock_codes = {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED}
    lock_messages = (
        "database is locked",
        "database table is locked",
        "database schema is locked",
        "database is busy",
        "database table is busy",
        "database schema is busy",
    )
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, sqlite3.Error):
            error_code = getattr(current, "sqlite_errorcode", None)
            if isinstance(error_code, int) and (error_code & 0xFF) in lock_codes:
                return True
            detail = str(current).lower()
            if any(message in detail for message in lock_messages):
                return True
        current = current.__cause__ or current.__context__
    return False


class HeldCheckpointConnection(sqlite3.Connection):
    """A writer on an SQLite with the WAL-reset bug (#1085).

    There, a checkpoint that starts while another connection commits can skip part of the WAL, and the
    database is damaged. So SQLite's automatic checkpoint is off for this connection. A commit that leaves
    a large WAL behind runs the checkpoint here, at the same size and in the same thread, but only while
    nobody can commit: see ``held_checkpoint``.
    """

    _lcm_path = ""

    def commit(self) -> None:
        super().commit()
        self._checkpoint_large_wal()

    def __exit__(self, *exc_info):
        result = super().__exit__(*exc_info)
        self._checkpoint_large_wal()
        return result

    def execute(self, sql, *args):
        cursor = super().execute(sql, *args)
        # Releasing the outermost savepoint commits too.
        if sql.startswith(("COMMIT", "RELEASE")) and not self.in_transaction:
            self._checkpoint_large_wal()
        return cursor

    def _checkpoint_large_wal(self) -> None:
        try:
            if self._lcm_path and _wal_holds(self._lcm_path + "-wal", WAL_AUTOCHECKPOINT_PAGES):
                held_checkpoint(self, wait=0)
        except (OSError, sqlite3.Error):
            pass  # No WAL file yet, or no checkpoint possible now. The next commit or close tries again.


def _wal_holds(wal: str, pages: int) -> bool:
    """Whether at least ``pages`` pages were written since the WAL last started over.

    That is when SQLite's automatic checkpoint runs. The file size cannot tell, because a checkpoint does not
    shorten the file. Pages written since the last start carry the two salts of the file's header.
    SQLite never locks this file. Do not read the -shm file or the database this way: closing them here
    would drop the locks that SQLite holds on them for this process.
    """
    with open(wal, "rb", buffering=0) as file:
        header = file.read(32)
        file.seek(32 + (pages - 1) * (24 + int.from_bytes(header[8:12], "big")))
        page = file.read(24)
    return len(page) == 24 and page[8:16] == header[16:24]


def put_store_on_host_list(path: str) -> None:
    """Enter this store in Hermes' list of databases that are open in its process, once per process (#3534).

    SQLite's locks on a file belong to the whole process. When any code in it opens the file directly and closes it
    again, they are all gone, and SQLite does not notice: another process can write at the same time, and the store is
    damaged. Hermes reads files in this process for ``@folder:``, ``@file:`` and its file browser, but leaves the files
    of a database on this list alone.

    The entry stays until the process ends. One entry too many costs the user a message, one too few can cost the store.
    A thread makes it: Hermes holds the list's lock while it reads a file, and opening a store must not wait for that.
    When it fails, the next opening tries again.
    """
    entry = (os.getpid(), path)  # a forked process has the parent's entries, but not its threads
    if entry in _stores_on_host_list or "hermes_cli" not in sys.modules or not os.path.isfile(path):
        return
    _stores_on_host_list.add(entry)

    def failed(exc: Exception) -> None:
        _stores_on_host_list.discard(entry)
        logger.debug("LCM store is not on Hermes' list of open databases: %s", exc)

    def enter() -> None:
        try:
            from hermes_cli.sqlite_safe_read import track_connection

            track_connection(path)
        except Exception as exc:
            failed(exc)

    try:
        threading.Thread(target=enter, name="lcm-host-list", daemon=True).start()
    except RuntimeError as exc:  # no thread left, or the process is ending
        failed(exc)


# The two shared locks that SQLite keeps while a connection in WAL mode is open (os_unix.c): the byte of -shm that says
# "somebody uses this file", and the shared range of the database.
_STORE_LOCKS = {"-shm": (128, 1), "": (0x40000000 + 2, 510)}

_File = tuple[int, int]  # device and inode
_StoreLocks = dict[_File, tuple[int, int]]  # a store's files, each with the place to lock
_store_locks: list[_StoreLocks] = []  # one entry for each store that this process has open
_store_lock_names: dict[int, frozenset[str]] = {}  # keyed by the identity of each locks record
_configured_store_names: set[str] = set()  # names this copy opens, even if it has no locks on them


# Unlocking touches every handle in the process. Keep each import's audit check local, but decide the last close together.
def _process_lock_state():
    name = "_lcm_x_store_owners"
    state = sys.modules.setdefault(name, types.ModuleType(name))
    return vars(state).setdefault(str(os.getpid()), (threading.RLock(), {}, set()))


_store_locks_guard, _process_owners, _inherited_files = _process_lock_state()


def _forget_inherited_store_locks() -> None:
    """In a forked process: SQLite's handles are its parent's too, and an unlock here would unlock them for the parent."""
    global _store_locks_guard, _process_owners, _inherited_files
    inherited = _inherited_files
    _store_locks_guard, _process_owners, _inherited_files = _process_lock_state()
    _inherited_files.update(inherited)
    registry = sys.modules.get(_AUDIT_REGISTRY)
    if registry is not None:
        registry.guard = threading.RLock()
    with _store_locks_guard:
        for locks in _store_locks:
            _inherited_files.update(locks)
            locks.clear()
        _store_locks.clear()
        _store_lock_names.clear()
        _stop_watching_if_idle()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget_inherited_store_locks)


def _lock_handles(locks: _StoreLocks, kind: int) -> set:
    """Set or lift our lock on every handle that this process has of these files. SQLite's own handles are among them.

    The lock belongs to the open handle and ends with it. SQLite's own locks belong to the process; nothing here changes
    them. Returns the files that had a handle.
    """
    found = set()
    for handle in range(8192):  # they are given out lowest first, and Hermes allows itself 4,096 open files
        try:
            os.get_inheritable(handle)  # fails for a number that is not open; os.fstat would let other threads run each time
            file = os.fstat(handle)
        except OSError:  # not open, or not a file of ours
            continue
        place = locks.get((file.st_dev, file.st_ino))
        if place is None:
            continue
        # F_OFD_SETLK by number: the standalone Python that Hermes installs has no name for it.
        if sys.platform == "darwin":
            command, record = 90, struct.pack("qqihh", *place, 0, kind, 0)
        else:
            command, record = 37, struct.pack("hhqqi4x", kind, 0, *place, 0)
        try:
            fcntl.fcntl(handle, command, record)
            found.add((file.st_dev, file.st_ino))
        except OSError as exc:
            if exc.errno != errno.EBADF and kind != fcntl.F_UNLCK:  # closed in the meantime, or open for writing only
                raise
    return found


def _store_check_name(path: str) -> str:
    return unicodedata.normalize("NFC", os.path.basename(os.path.normpath(path))).casefold()


def register_store_check_name(database: str | Path) -> None:
    """Remember the name before a store open, including a first open through a link."""
    path = os.fsdecode(database)
    if path.startswith("file:"):
        uri = path
        path = _path_of_uri(uri)
        if "mode=memory" in uri.partition("#")[0].partition("?")[2].split("&"):
            return
    if path and path != ":memory:":
        _configured_store_names.add(_store_check_name(path))


def hold_store_locks(conn: sqlite3.Connection, path: str, locks: _StoreLocks) -> None:
    """Hold SQLite's two long-lived locks on the store a second time, where no other code can drop them (#3534).

    SQLite's own locks belong to the process. Any code in it that opens lcm.db or lcm.db-shm directly and closes it again
    drops them. The next other process that closes the store then takes itself for the last one and deletes the WAL that
    is in use here. What is written after that goes to a deleted file, and the store is damaged.

    The second ones belong to SQLite's own file handles. Hermes guards its state.db in the same way (lockguard.py).

    Fills ``locks`` for ``release_store_locks``. It stays empty outside WAL mode, or where the system refuses such locks.
    """
    if fcntl is None:
        return
    try:
        if conn.execute("PRAGMA journal_mode").fetchone()[0] != "wal":
            return  # every commit needs the database for itself then
        files = {}
        for suffix, place in _STORE_LOCKS.items():
            file = os.stat(path + suffix)
            files[file.st_dev, file.st_ino] = place
        names = frozenset(_store_check_name(name) for name in (
            path, os.path.realpath(path), getattr(conn, "_lcm_opened_name", ""),
        ) if name)
        with _store_locks_guard:
            _store_locks.append(locks)
            _process_owners[id(locks)] = locks
            _store_lock_names[id(locks)] = names
            _watch_for_replaced_stores()
            locks.update(files)  # before the first lock is set: the close cleans up after an interrupt
            if _lock_handles(locks, fcntl.F_RDLCK) != set(files):
                # As Hermes' lockguard: only files that this process has open. Otherwise somebody replaced the store
                # since it opened, and a lock on its old -shm would only keep SQLite from resetting it.
                raise OSError(errno.ENOENT, "a file of the store has no handle here")
    except Exception as exc:
        release_store_locks(locks)  # first: a log handler may fail
        with suppress(Exception):
            logger.debug("LCM store: no locks of its own: %s", type(exc).__name__)  # no path in a log


def release_store_locks(locks: _StoreLocks) -> None:
    """Undo ``hold_store_locks``, right before the connection closes: SQLite's last one removes the WAL."""
    with _store_locks_guard:
        _store_locks[:] = [other for other in _store_locks if other is not locks]
        _store_lock_names.pop(id(locks), None)
        _process_owners.pop(id(locks), None)
        last = {file: place for file, place in locks.items()
                if file not in _inherited_files and not any(file in other for other in list(_process_owners.values()))}
        if last:
            with suppress(OSError):
                _lock_handles(last, fcntl.F_UNLCK)
        locks.clear()
        _stop_watching_if_idle()


def _let_go_of_a_replaced_store(event: str, args: tuple) -> None:
    """Before SQLite opens a file in this process: let go of our locks on a store that somebody replaced (#3534).

    Somebody put a backup over ``lcm.db`` while an agent had the store open, and its ``-shm`` stayed. SQLite resets an
    old ``-shm`` only when no lock is set on its byte 128, and it does not see its own process' locks there, but it sees
    ours. So the opening would use the old index with the new file, and the store would be damaged. The locks belong to
    a file that is gone from the path: without them, this process is where it is without the guard.

    Only ``os.stat``: opening and closing the files would drop SQLite's locks, which is the fault itself.
    """
    if event != "sqlite3.connect" or not _store_locks:
        return
    replaced = []
    try:
        path = os.fsdecode(args[0])
        if path.startswith("file:"):
            path = _path_of_uri(path)
        name = _store_check_name(path)
        if name not in _configured_store_names and not any(
            name in names for names in tuple(_store_lock_names.values())
        ):
            return
        path = os.path.realpath(path)  # as SQLite: links followed, "." and ".." taken out
        with _store_locks_guard:  # the files as they are now, not before another thread changed the records
            try:
                shm = os.stat(path + "-shm")
            except FileNotFoundError:
                return  # SQLite makes a new -shm, which none of our locks is on
            try:
                database = os.stat(path)
                file = (database.st_dev, database.st_ino)
            except FileNotFoundError:
                file = None  # SQLite makes a new one
            if any(file in locks for locks in _store_locks):
                return  # the store at the path is one we hold
            replaced = [locks for locks in _store_locks if (shm.st_dev, shm.st_ino) in locks]
            for locks in replaced:
                release_store_locks(locks)
    except Exception as exc:  # an audit hook that raises would stop every opening in the process
        replaced = []
        with suppress(Exception):
            logger.debug("LCM store: no check for a replaced store: %s", type(exc).__name__)  # no path in a log
    if replaced:  # after the release and outside the guard: a log handler may fail, or open a database itself
        with suppress(Exception):
            logger.warning("LCM store was replaced while it was open; its old locks are released")


def _path_of_uri(uri: str) -> str:
    """The file of an SQLite ``file:`` URI, read as SQLite reads it (``urlsplit`` drops tabs and line breaks)."""
    rest = uri[len("file:"):].split("?", 1)[0].split("#", 1)[0]
    if rest.startswith("//"):
        slash = rest.find("/", 2)
        rest = rest[slash:] if slash != -1 else ""
    return unquote(rest).split("\0", 1)[0]  # SQLite's name ends at an encoded NUL


_AUDIT_REGISTRY = "_lcm_x_sqlite_audit"
_watching_for_replaced_stores = False
_registered_store_checks: list[weakref.ReferenceType] | None = None


def _prune_store_checks(checks: list, remove=None) -> None:
    for ref in tuple(checks):
        check = ref()
        if check is None or check is remove:
            with suppress(ValueError):
                checks.remove(ref)


def _stop_watching_if_idle() -> None:
    global _registered_store_checks, _watching_for_replaced_stores
    if not _store_locks and _watching_for_replaced_stores:
        checks, _registered_store_checks = _registered_store_checks, None
        _watching_for_replaced_stores = False
        if checks is not None:
            _prune_store_checks(checks, remove=_let_go_of_a_replaced_store)


def _store_audit_hook(event, args, checks):
    if event == "sqlite3.connect":
        for ref in tuple(checks):
            try:
                check = ref()
                if check is not None:
                    check(event, args)
            except BaseException:
                pass  # a check must never veto a SQLite open


def _watch_for_replaced_stores() -> None:
    """Register this copy with the process hook before taking its first store locks."""
    global _registered_store_checks, _watching_for_replaced_stores
    if _watching_for_replaced_stores:
        return
    registry = sys.modules.get(_AUDIT_REGISTRY)
    if registry is None:
        registry = types.ModuleType(_AUDIT_REGISTRY)
        registry.__builtins__ = __builtins__
        registry.guard = threading.RLock()
        registry = sys.modules.setdefault(_AUDIT_REGISTRY, registry)
    with registry.guard:
        # Keep the list itself when updating in place: the old hook already reads it.
        for name in ("_lcm_x_store_checks", "_lcm_x_store_hook_refused"):
            if name in vars(sqlite3):
                setattr(registry, name, vars(sqlite3).pop(name))
        if getattr(registry, "_lcm_x_store_hook_refused", False):
            raise RuntimeError("no audit hook")
        checks = getattr(registry, "_lcm_x_store_checks", None)
        if checks is None:
            checks = []
            # addaudithook can return without adding a hook. Probe without opening a connection.
            heard = []

            def answer(event: str, args: tuple) -> None:
                heard.append(event)

            try:
                # The hook keeps only registry globals and weak references to checks.
                hook = types.FunctionType(_store_audit_hook.__code__, vars(registry), "watch", (checks,))
                sys.addaudithook(hook)
                checks.append(weakref.ref(answer))
                sys.audit("sqlite3.connect", ":memory:")
                if not heard:
                    raise RuntimeError("no audit hook")
            except BaseException:
                registry._lcm_x_store_hook_refused = True
                raise
            finally:
                checks.clear()
            registry._lcm_x_store_checks = checks
            registry._lcm_x_store_hook_refused = False
        _prune_store_checks(checks)
        if not any(check() is _let_go_of_a_replaced_store for check in tuple(checks)):
            checks.append(weakref.ref(_let_go_of_a_replaced_store))
        _registered_store_checks = checks
        _watching_for_replaced_stores = True


class _LinkedStoreConnection(sqlite3.Connection):
    """Retains the opening name when SQLite and the store use the resolved path."""


def writer_connection(database: str, **kwargs) -> sqlite3.Connection:
    """``sqlite3.connect`` for a connection that can write to the store."""
    register_store_check_name(database)
    linked = os.path.islink(database)
    affected = sqlite_wal_reset_affected()
    if not affected and (not linked or "factory" in kwargs):
        return sqlite3.connect(database, **kwargs)
    factory = HeldCheckpointConnection if affected else _LinkedStoreConnection
    conn = sqlite3.connect(database, factory=factory, **kwargs)
    if linked:
        conn._lcm_opened_name = os.path.basename(os.fsdecode(database))
    if affected:
        conn.execute("PRAGMA wal_autocheckpoint=0")
        conn._lcm_path = _database_path_for_connection(conn)
    return conn


_REQUIRE_EXISTING_DB: ContextVar[bool | Callable[[], bool]] = ContextVar(
    "lcm_require_existing_db", default=False,
)
_SUPPRESS_BACKGROUND_DB_WORKERS: ContextVar[bool | Callable[[], bool]] = ContextVar(
    "lcm_suppress_background_db_workers", default=False,
)


def require_existing_db() -> bool:
    """True inside a bounded existing-only first-open scope (e.g., unloaded lazy clone)."""
    val = _REQUIRE_EXISTING_DB.get()
    return bool(val()) if callable(val) else bool(val)


def background_db_workers_suppressed() -> bool:
    """True inside a bounded scope that must not spawn detached FTS/stem daemon threads."""
    val = _SUPPRESS_BACKGROUND_DB_WORKERS.get()
    return bool(val()) if callable(val) else bool(val)


@contextmanager
def existing_db_only(predicate: Callable[[], bool] | None = None):
    """Force SQLite opens in this context to fail atomically if the target file is absent."""
    token = _REQUIRE_EXISTING_DB.set(predicate if callable(predicate) else True)
    try:
        yield
    finally:
        _REQUIRE_EXISTING_DB.reset(token)


@contextmanager
def suppress_background_db_workers(predicate: Callable[[], bool] | None = None):
    """Skip spawning detached FTS integrity/stem daemon threads during unloaded ephemeral opens."""
    token = _SUPPRESS_BACKGROUND_DB_WORKERS.set(predicate if callable(predicate) else True)
    try:
        yield
    finally:
        _SUPPRESS_BACKGROUND_DB_WORKERS.reset(token)


def existing_sqlite_target(path: str | Path) -> tuple[str, bool]:
    """Return ``(connect_target, use_uri)`` for opening an existing SQLite file without creating it.

    Uses an atomic ``?mode=rw`` URI for POSIX paths, local Windows drive paths
    (``file:///...``), and Windows UNC paths (rewritten from ``file://host/share/...``
    to empty-authority ``file:////host/share/...`` so SQLite's win32 VFS opens the
    UNC file atomically with ``?mode=rw`` without ``invalid uri authority``).
    """
    raw = str(path)
    if raw == ":memory:":
        return raw, False
    candidate = Path(path)
    if not candidate.is_file():
        raise sqlite3.OperationalError(f"unable to open database file: {raw}")
    try:
        uri = candidate.resolve().as_uri()
    except ValueError:
        return raw, False
    if uri.startswith("file:///"):
        return f"{uri}?mode=rw", True
    if uri.startswith("file://"):
        return f"file:////{uri[len('file://'):]}?mode=rw", True
    return raw, False


def held_checkpoint(conn: sqlite3.Connection, wait: float = 0.2, mode: str = "PASSIVE") -> None:
    """Checkpoint. With the WAL-reset bug: PASSIVE, and only while a private connection holds the write lock.

    A busy write lock skips the checkpoint. It never runs without the lock, as a TRUNCATE could after its wait.
    The checkpoint has a private connection too. Another thread may be writing on ``conn``: that write would
    wait for the lock, and a checkpoint on ``conn`` would wait for that write.
    """
    if not sqlite_wal_reset_affected():
        conn.execute(f"PRAGMA wal_checkpoint({mode})")
        return
    path = getattr(conn, "_lcm_path", "")
    if conn.in_transaction or not path:
        return
    # Existing-file open: a store that was moved away is not created again, and UNC paths stay valid.
    target, use_uri = existing_sqlite_target(path)
    options = {"timeout": wait, "isolation_level": None}
    if use_uri:
        options["uri"] = True
    with closing(sqlite3.connect(target, **options)) as holder, closing(sqlite3.connect(target, **options)) as checkpointer:
        holder.execute("PRAGMA wal_autocheckpoint=0")
        holder.execute("BEGIN IMMEDIATE")
        try:
            checkpointer.execute("PRAGMA wal_checkpoint(PASSIVE)")
        finally:
            holder.execute("ROLLBACK")


def configure_connection(conn: sqlite3.Connection) -> None:
    """Configure SQLite connection for WAL durability and hygiene.

    In a multi-agent deployment (gateway process + CLI sessions + sub-agents),
    every process opens its own sqlite3.Connection pointing at the same
    lcm.db file.  These settings improve committed-write durability and WAL
    hygiene, but do NOT make sibling processes safe from an unexpected process
    death.  Abnormal exit still depends on normal SQLite WAL recovery;
    application-level checkpoints only run during graceful shutdown (see
    ``MessageStore.close()`` etc.).

    Key design decisions:
    - journal_mode=WAL  : writes go to a separate log; readers never block.
    - synchronous=FULL  : fsync both the WAL and the WAL index before every
                          write transaction commit.  WAL + FULL is the only
                          combination SQLite guarantees survives power loss
                          without data loss (NORMAL may lose the WAL index).
    - wal_autocheckpoint=500 : after 500 WAL pages (~2 MB) SQLite will try
                               an automatic passive checkpoint.  This is a
                               best-effort hint — it is silently skipped when
                               another connection holds a read transaction.
                               On an SQLite with the WAL-reset bug it is 0:
                               see ``HeldCheckpointConnection``.
                               Under checkpoint starvation WAL can grow well
                               beyond this trigger.
    - journal_size_limit=67108864 (64 MiB) : limits the WAL file size after
                                             a successful checkpoint or reset.
                                             It does NOT force a checkpoint
                                             or cap growth while another
                                             connection holds an old WAL
                                             end mark.
    - mmap_size=LCM_SQLITE_MMAP_SIZE      : main-database mapped reads;
                                          default 256 MiB, 0 disables mapping.
    """
    conn.execute(f"PRAGMA busy_timeout={SQLITE_BUSY_TIMEOUT_MS}")
    _execute_wal_conversion_with_lock_retry(conn)
    global _wal_reset_warned
    if not _wal_reset_warned and sqlite_wal_reset_affected():
        _wal_reset_warned = True
        logger.warning(
            "LCM-X: %s %s See https://github.com/electricsheephq/lcm-x/issues/1085 "
            "and https://sqlite.org/wal.html#walresetbug.",
            sqlite_wal_reset_warning(sqlite3.sqlite_version), SQLITE_WAL_RESET_ACTION,
        )
    conn.execute("PRAGMA synchronous=FULL")
    pages = 0 if sqlite_wal_reset_affected() else WAL_AUTOCHECKPOINT_PAGES
    conn.execute(f"PRAGMA wal_autocheckpoint={pages}")
    conn.execute("PRAGMA journal_size_limit=67108864")
    conn.execute(f"PRAGMA mmap_size={sqlite_mmap_size()}")


def _execute_wal_conversion_with_lock_retry(
    conn: sqlite3.Connection,
    *,
    budget_ms: int = SQLITE_BUSY_TIMEOUT_MS,
) -> None:
    """Run ``PRAGMA journal_mode=WAL`` with a bounded lock-contention retry.

    Converting a rollback-journal database to WAL needs the exclusive lock,
    and SQLite can return ``SQLITE_BUSY`` for that upgrade without consulting
    the busy handler when other connections are mid-setup on the same file.
    Concurrent process startup (gateway + CLI + sub-agents) on a not-yet-WAL
    database therefore crashed sporadically with ``database is locked``.
    Once the database is in WAL mode the pragma is a plain read and never
    takes this path, so the retry only matters on first boot after an
    install/upgrade or on a rollback-journal restore.
    """
    deadline = time.monotonic() + budget_ms / 1000.0
    delay_seconds = 0.005
    while True:
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            return
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc).lower() or time.monotonic() >= deadline:
                raise
        time.sleep(delay_seconds)
        delay_seconds = min(delay_seconds * 2, 0.25)


def add_column_if_missing(
    conn: sqlite3.Connection,
    existing_columns: set[str],
    column: str,
    alter_sql: str,
) -> None:
    """Idempotently add a column, tolerating a concurrent process that won the race.

    In the multi-agent deployment (gateway + CLI sessions + sub-agents) every
    process opens its own connection to the same ``lcm.db`` and runs startup
    migrations concurrently.  A plain check-``PRAGMA table_info``-then-``ALTER``
    races: two processes both observe the column as absent (each within its own
    connection snapshot) and both issue ``ALTER TABLE ... ADD COLUMN``.  The loser
    then raised ``sqlite3.OperationalError: duplicate column name``, which
    propagated out of ``_init_db`` and crashed store construction.  Swallowing
    exactly that error makes the migration idempotent under concurrency; any other
    OperationalError still propagates.
    """
    if column in existing_columns:
        return
    try:
        conn.execute(alter_sql)
    except sqlite3.OperationalError as exc:
        if "duplicate column name" not in str(exc).lower():
            raise


def ensure_metadata_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS metadata (
            key TEXT PRIMARY KEY,
            value TEXT
        )
        """
    )


def get_schema_version(conn: sqlite3.Connection) -> int:
    ensure_metadata_table(conn)
    row = conn.execute(
        "SELECT value FROM metadata WHERE key = 'schema_version'"
    ).fetchone()
    if not row or row[0] is None:
        return 0
    try:
        return int(str(row[0]))
    except (TypeError, ValueError):
        return 0




def read_existing_schema_version(conn: sqlite3.Connection) -> int:
    """Return schema_version without creating or modifying schema objects."""
    metadata_exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='metadata'"
    ).fetchone()
    if not metadata_exists:
        return 0
    row = conn.execute(
        "SELECT value FROM metadata WHERE key = 'schema_version'"
    ).fetchone()
    if not row or row[0] is None:
        return 0
    try:
        return int(str(row[0]))
    except (TypeError, ValueError):
        return 0


def refuse_schema_version_too_new(conn: sqlite3.Connection) -> None:
    """Raise before any startup DDL when a newer build owns the DB."""
    current_version = read_existing_schema_version(conn)
    if current_version <= SCHEMA_VERSION:
        return
    if classify_version_mismatch(conn) == VERSION_MISMATCH_INTERIM_STAMP:
        raise SchemaVersionTooNewError(
            f"LCM database is stamped schema_version {current_version}, but its "
            f"actual schema is the v{SCHEMA_VERSION} shape plus named feature "
            f"markers — the signature of an interim development build that "
            f"recorded a numeric version it never migrated to. There is no newer "
            f"LCM-X to upgrade to; do NOT upgrade the plugin. Run "
            f"`/lcm doctor repair schema-stamp` to preview a backup-first reset "
            f"of the stamp to v{SCHEMA_VERSION} (add `apply` to execute)."
        )
    raise SchemaVersionTooNewError(
        f"LCM database schema version {current_version} is newer than this "
        f"build supports (v{SCHEMA_VERSION}). Refusing to open to avoid "
        f"corrupting data written by a newer LCM-X. Upgrade the plugin "
        f"or restore a pre-upgrade backup (.db/-wal/-shm)."
    )


# --- interim-build schema-stamp remediation (fix #7) ------------------------
#
# Some databases touched by interim development builds carry a numeric
# ``schema_version`` ahead of this build's ladder even though their actual shape
# is the v5 core plus the named opt-in feature markers (the trains reverted the
# numeric bump in favour of markers). Such a DB is safe to re-stamp back to
# ``SCHEMA_VERSION``; a genuinely newer DB is not. Classification is read-only
# and errs toward ``genuinely_newer`` so an ambiguous shape is never downgraded.

VERSION_MISMATCH_INTERIM_STAMP = "interim_stamp"
VERSION_MISMATCH_GENUINELY_NEWER = "genuinely_newer"

# The exact v5 column contract for every core table that carries one. A missing
# OR an unexpected column both disqualify a DB from the interim-stamp path.
_V5_CORE_TABLE_COLUMNS: dict[str, frozenset[str]] = {
    "messages": frozenset({
        "store_id", "session_id", "source", "conversation_id", "role",
        "content", "tool_call_id", "tool_calls", "tool_name", "timestamp",
        "token_estimate", "pinned",
    }),
    "summary_nodes": frozenset({
        "node_id", "session_id", "depth", "summary", "token_count",
        "source_token_count", "source_ids", "source_type", "created_at",
        "earliest_at", "latest_at", "expand_hint",
    }),
    "metadata": frozenset({"key", "value"}),
    "lcm_migration_state": frozenset({"step_name", "completed_at"}),
    "lcm_lifecycle_state": frozenset({
        "conversation_id", "current_session_id", "last_finalized_session_id",
        "current_frontier_store_id", "last_finalized_frontier_store_id",
        "debt_kind", "debt_size_estimate", "current_bound_at",
        "last_finalized_at", "debt_updated_at", "last_maintenance_attempt_at",
        "last_rollover_at", "last_reset_at", "updated_at",
    }),
}

# Marker-gated, backward-compatible source-time sidecars. They are optional in
# the v5 core-shape classifier because a legitimate pre-V4.2 database will not
# have them until MessageStore opens it. Their presence is recognised, but an
# unrelated extra core column still fails closed as a genuinely newer shape.
_V5_CORE_TOLERATED_COLUMNS = {"messages": frozenset({"sender_id", "sender_source"})}
_V5_CORE_OPTIONAL_COLUMNS: dict[str, frozenset[str]] = {
    "messages": frozenset({"ingested_at", "observed_at", "observed_at_source"}),
    "summary_nodes": frozenset({"event_earliest_at", "event_latest_at", "event_span_state"}),
}

# Core FTS5 virtual tables: presence is enough — their column layout is owned by
# the FTS5 module, not by this schema contract.
_V5_CORE_PRESENCE_ONLY = ("messages_fts", "nodes_fts")

# Extra tables are tolerated only when they belong to a known opt-in feature
# family (temporal-rollup / embedding / chunk / assertion / query-view /
# trajectory) or are FTS5 shadow tables of the core FTS indexes. Anything else
# means a newer build owns the schema.
_KNOWN_FEATURE_TABLE_PREFIXES = (
    "lcm_rollup",
    "lcm_embedding",
    "lcm_chunk",
    "lcm_assertion",
    "lcm_query",
    "lcm_trajectory",
    "lcm_entit", "lcm_memory_",
    "summary_node_provenance",  # #441 per-node level/model sidecar, not a derived cache
)

# #2055 ingest ledger (additive named step ingest_ledger_v1; exact names)
_KNOWN_FEATURE_TABLE_NAMES = frozenset({
    "ledger_meta",
    "occurrence_bindings",
    "ledger_emissions",
    "stamp_observations",
    "ingest_views",
    "lineage_marks",
    "session_lineage",  # #1931 additive delegated-child links
})

# The known opt-in feature families whose derived tables an interim build may
# have created in an EARLY variant (missing later-added columns/tables). Each is
# validated by its own final-shape verifier (resolved at call time in
# :func:`_family_verifier` — the verifiers are defined later in this module); a
# family that fails verification is a rebuildable derived cache that remediation
# drops so the feature's own marker-gated init recreates it in the final shape.
_INTERIM_FEATURE_FAMILIES: tuple[dict[str, str], ...] = (
    {
        "name": "temporal_rollup",
        "prefix": "lcm_rollup",
        "rebuild_hint": "derived rollup cache — rebuild via `/lcm rollups rebuild`",
    },
    {
        "name": "embedding",
        "prefix": "lcm_embedding",
        "rebuild_hint": "derived embedding cache — re-run `/lcm embed backfill --apply`",
    },
    {
        "name": "chunk",
        "prefix": "lcm_chunk",
        "rebuild_hint": "derived chunk cache — re-run `/lcm embed backfill --corpus chunks --apply`",
    },
    {
        "name": "assertion",
        "prefix": "lcm_assertion",
        "rebuild_hint": "derived assertion state — re-run the bounded assertion rebuild workflow",
    },
)

_PRESERVED_FEATURE_FAMILIES = ("lcm_query", "lcm_trajectory", "lcm_entit", "lcm_memory_")


def _family_verifier(prefix: str):
    """Return the final-shape verifier for a feature-family prefix, or ``None``
    when the family has no verifier (its early variants cannot be judged, so it
    is left untouched)."""
    if prefix == "lcm_rollup":
        return verify_temporal_rollup_schema
    if prefix == "lcm_embedding":
        return verify_embedding_schema
    if prefix == "lcm_chunk":
        return verify_chunk_schema
    if prefix in ("lcm_entit", "lcm_memory_"):
        return verify_entity_schema
    if prefix == "lcm_assertion":
        return verify_assertion_schema
    if prefix == "lcm_query":
        from .query_view_store import _verify_query_view_schema

        return _verify_query_view_schema
    if prefix == "lcm_trajectory":
        from .trajectory_store import _verify_trajectory_schema

        return _verify_trajectory_schema
    return None


# Verifier findings that name an *extra* piece this build does not recognise —
# the signature of a genuinely-newer build, never of an early interim variant.
# An interim variant only ever OMITS later-added pieces (reported as ``table:`` /
# ``index:`` / ``column:`` / ``missing object:`` findings); a column the build
# has never heard of means a newer release owns the DB. Such a family must never
# be dropped, and its presence downgrades the whole DB to ``genuinely_newer``.
# (An early column that was later *renamed* surfaces as a collapsed
# ``malformed table:`` finding on the embedding/chunk verifiers — not as
# ``unexpected-column:`` — so it correctly stays on the safe early-variant path.)
_NEWER_BUILD_FINDING_PREFIXES = (
    "unexpected-column:",
    "unexpected-table:",
    "unexpected-index:",
    "unexpected-trigger:",
)

# The assertion family has no shipped legacy shape. A same-name table, index,
# or trigger whose semantics differ from this build therefore cannot be safely
# identified as an early, rebuildable variant: it may belong to a future build.
# Missing assertion objects remain an allowlisted interim signature, while
# malformed same-name objects fail closed and are never dropped by downgrade
# remediation. Older embedding/chunk families retain their established rename
# handling.
_ASSERTION_NEWER_BUILD_FINDING_PREFIXES = (
    "malformed table:",
    "malformed index:",
    "malformed trigger:",
)


def _family_reports_newer_shape(
    findings: Iterable[str], *, family_prefix: str | None = None
) -> bool:
    """True when verifier findings cannot be safely treated as an early shape."""
    prefixes = _NEWER_BUILD_FINDING_PREFIXES
    if family_prefix == "lcm_assertion":
        prefixes += _ASSERTION_NEWER_BUILD_FINDING_PREFIXES
    return any(str(finding).startswith(prefixes) for finding in findings)


def _user_table_names(conn: sqlite3.Connection) -> set[str]:
    return {
        str(row[0])
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
    }


def classify_version_mismatch(conn: sqlite3.Connection) -> str:
    """Classify a DB whose stored ``schema_version`` exceeds ``SCHEMA_VERSION``.

    The numeric ``schema_version`` stamp only certifies the *core* schema shape;
    the internal shape of each opt-in feature family (temporal-rollup /
    embedding / chunk) is owned by that feature's own marker-gated init/verify,
    not by the numeric counter. So classification only inspects the core tables
    and the *names* of the extras:

    * :data:`VERSION_MISMATCH_INTERIM_STAMP` — the core v5 shape matches exactly
      AND every extra table matches a known feature-family prefix (or is an FTS5
      shadow table). This is the signature of an interim development build that
      stamped a numeric version it never migrated to; the feature tables may be
      early variants and are remediated separately (see
      :func:`remediate_interim_schema_stamp`).
    * :data:`VERSION_MISMATCH_GENUINELY_NEWER` — any core table/column is missing
      or unexpected, OR any extra table is not a known feature family. A newer
      build genuinely owns this DB.

    Never mutates schema; the safe default is ``genuinely_newer`` so an
    unrecognised shape is never re-stamped/downgraded.
    """
    try:
        tables = _user_table_names(conn)
    except sqlite3.DatabaseError:
        return VERSION_MISMATCH_GENUINELY_NEWER

    # Every v5 core table must be present.
    for table in (*_V5_CORE_TABLE_COLUMNS, *_V5_CORE_PRESENCE_ONLY):
        if table not in tables:
            return VERSION_MISMATCH_GENUINELY_NEWER

    # Core tables must contain every v5 column. Only explicitly recognised,
    # backward-compatible sidecars may additionally be present.
    for table, expected in _V5_CORE_TABLE_COLUMNS.items():
        try:
            actual = {
                str(row[1])
                for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
            }
        except sqlite3.DatabaseError:
            return VERSION_MISMATCH_GENUINELY_NEWER
        optional = set(_V5_CORE_OPTIONAL_COLUMNS.get(table, ())) | set(_V5_CORE_TOLERATED_COLUMNS.get(table, ()))
        if not set(expected).issubset(actual) or not actual.issubset(set(expected) | optional):
            return VERSION_MISMATCH_GENUINELY_NEWER

    # Any extra table must belong to a known feature family or be an FTS5 shadow.
    # The feature table's *internal* shape is intentionally NOT checked here — an
    # early-variant feature table is still an interim stamp, repaired on apply.
    allowed = set(_V5_CORE_TABLE_COLUMNS) | set(_V5_CORE_PRESENCE_ONLY)
    allowed.add("messages_fts_stem")
    for fts in (*_V5_CORE_PRESENCE_ONLY, "messages_fts_stem"):
        allowed.update(get_fts_shadow_table_names(fts))
    for table in tables:
        if table in allowed:
            continue
        if table in _KNOWN_FEATURE_TABLE_NAMES:
            continue
        if any(table.startswith(prefix) for prefix in _KNOWN_FEATURE_TABLE_PREFIXES):
            continue
        return VERSION_MISMATCH_GENUINELY_NEWER

    # A present feature-family table that carries an EXTRA column this build does
    # not recognise is a newer-build signature, not an early interim variant —
    # re-stamping (and dropping the family) would destroy real data. Early
    # variants only ever OMIT later-added pieces, which the verifiers report as
    # distinct "missing" findings; only an ``unexpected-column`` finding flips the
    # classification to genuinely-newer.
    for family in _INTERIM_FEATURE_FAMILIES:
        prefix = family["prefix"]
        if not any(table.startswith(prefix) for table in tables):
            continue
        verify = _family_verifier(prefix)
        if verify is None:
            continue
        try:
            findings = verify(conn)
        except sqlite3.DatabaseError:
            return VERSION_MISMATCH_GENUINELY_NEWER
        if _family_reports_newer_shape(findings, family_prefix=prefix):
            return VERSION_MISMATCH_GENUINELY_NEWER

    # Query views and trajectories are preserved source/derived records, not
    # disposable caches. Their init paths cannot safely rebuild an unknown or
    # partial shape after this routine lowers the numeric stamp, so every
    # present family must match this build exactly before downgrade.
    for prefix in _PRESERVED_FEATURE_FAMILIES:
        if not any(table.startswith(prefix) for table in tables):
            continue
        verify = _family_verifier(prefix)
        if verify is None:
            return VERSION_MISMATCH_GENUINELY_NEWER
        try:
            findings = verify(conn)
        except (ImportError, sqlite3.DatabaseError):
            return VERSION_MISMATCH_GENUINELY_NEWER
        if findings:
            return VERSION_MISMATCH_GENUINELY_NEWER

    return VERSION_MISMATCH_INTERIM_STAMP


def _interim_family_drops(conn: sqlite3.Connection) -> list[dict[str, object]]:
    """Return per-family drop plans for early-variant feature tables.

    A feature family whose final-shape verifier reports NO findings is already
    current and is left untouched. A family that fails verification is a
    rebuildable derived cache: its tables (and any family-owned triggers, e.g.
    the rollup invalidation triggers on ``summary_nodes``) are scheduled for a
    drop so the feature's own init recreates the final shape on next use.
    """
    try:
        tables = _user_table_names(conn)
    except sqlite3.DatabaseError:
        return []
    plans: list[dict[str, object]] = []
    for family in _INTERIM_FEATURE_FAMILIES:
        prefix = family["prefix"]
        present = sorted(t for t in tables if t.startswith(prefix))
        if not present:
            continue
        verify = _family_verifier(prefix)
        if verify is None:
            continue
        findings = verify(conn)
        if not findings:
            # Verifier clean — the family is at the final shape; keep it.
            continue
        if _family_reports_newer_shape(findings, family_prefix=prefix):
            # An extra/unknown column is a newer-build signature, never an early
            # interim variant — never drop it (defense in depth; the DB is
            # already classified genuinely-newer and remediation has refused).
            continue
        triggers = sorted(
            str(row[0])
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='trigger' AND name LIKE ?",
                (prefix + "%",),
            ).fetchall()
        )
        plans.append({
            "family": family["name"],
            "tables": present,
            "triggers": triggers,
            "rebuild_hint": family["rebuild_hint"],
        })
    return plans


def remediate_interim_schema_stamp(
    conn: sqlite3.Connection, *, apply: bool = False
) -> dict[str, object]:
    """Reset an interim-build schema stamp back to ``SCHEMA_VERSION``.

    Dry-run by default: classifies and reports the drop plan without mutating.
    With ``apply=True`` and an ``interim_stamp`` classification it (1) drops any
    early-variant feature-family tables that fail their own final-shape verifier
    — derived caches that each feature's marker-gated init rebuilds — and then
    (2) rewrites ``metadata.schema_version`` to ``SCHEMA_VERSION``. Refuses —
    never mutates — a ``genuinely_newer`` DB. Callers are responsible for taking
    a backup before ``apply`` (see
    :func:`hermes_lcm.maintenance.backup_database`).
    """
    current_version = read_existing_schema_version(conn)
    result: dict[str, object] = {
        "current_version": current_version,
        "target_version": SCHEMA_VERSION,
        "classification": None,
        "applied": False,
        "status": "noop",
        "drop_plan": [],
        "dropped_tables": [],
    }
    if current_version <= SCHEMA_VERSION:
        return result
    classification = classify_version_mismatch(conn)
    result["classification"] = classification
    if classification != VERSION_MISMATCH_INTERIM_STAMP:
        result["status"] = "refused"
        return result
    drop_plan = _interim_family_drops(conn)
    result["drop_plan"] = drop_plan
    if not apply:
        result["status"] = "dry-run"
        return result

    dropped: list[str] = []
    for plan in drop_plan:
        for trigger in plan["triggers"]:  # type: ignore[index]
            conn.execute(f"DROP TRIGGER IF EXISTS {quote_sql_identifier(str(trigger))}")
        for table in plan["tables"]:  # type: ignore[index]
            conn.execute(f"DROP TABLE IF EXISTS {quote_sql_identifier(str(table))}")
            dropped.append(str(table))
    set_schema_version(conn, SCHEMA_VERSION)
    conn.commit()
    result["dropped_tables"] = dropped
    result["applied"] = True
    result["status"] = "ok"
    logger.info(
        "Reset interim schema stamp from v%s to v%s (dropped %d early feature "
        "table(s): %s)",
        current_version,
        SCHEMA_VERSION,
        len(dropped),
        ", ".join(dropped) or "none",
    )
    return result


def ensure_migration_state_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS lcm_migration_state (
            step_name TEXT PRIMARY KEY,
            completed_at REAL NOT NULL
        )
        """
    )


# #581: per store, the stored conversation ids that are not in their written form (NULL, or not equal to
# their strip()), keyed by the normalized id they stand for. Writes strip with default '' (store.py), so
# only legacy rows can land here; an empty map (every store written by this code) keeps the fast path.
_LEGACY_CONVERSATION_IDS: dict[str, dict[str, list]] = {}


def _conversation_store_key(conn: sqlite3.Connection) -> str:
    try:
        row = conn.execute("PRAGMA database_list").fetchone()
    except sqlite3.Error:
        row = None
    return str(row[2]) if row and row[2] else f"memory:{id(conn)}"


def _stored_conversation_ids(conn: sqlite3.Connection) -> list:
    """The distinct stored conversation ids (None for NULL): one index seek each when the conversation
    index exists (``MIN(conversation_id) > previous``), else one DISTINCT scan."""
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'index' "
                        "AND name = 'idx_msg_conversation_session'").fetchone():
        return [row[0] for row in conn.execute("SELECT DISTINCT conversation_id FROM messages")]
    values: list = [None] if conn.execute(
        "SELECT 1 FROM messages WHERE conversation_id IS NULL LIMIT 1").fetchone() else []
    value = conn.execute("SELECT MIN(conversation_id) FROM messages WHERE conversation_id IS NOT NULL").fetchone()[0]
    while value is not None:
        values.append(value)
        value = conn.execute("SELECT MIN(conversation_id) FROM messages WHERE conversation_id > ?", (value,)).fetchone()[0]
    return values


def refresh_legacy_conversation_ids(conn: sqlite3.Connection) -> dict[str, list] | None:
    """ONE probe per store (engine bind) over the distinct stored conversation ids (eva's 1.4 GB store:
    261 ids by index seeks in ~7 ms; a DISTINCT scan takes ~1.4 s). None when the probe failed (a lock):
    nothing is cached, so the next read probes again (R6-3: never "no legacy ids" by failure)."""
    legacy: dict[str, list] = {}
    try:
        values = _stored_conversation_ids(conn)
    except sqlite3.OperationalError:
        return None
    for value in values:
        if value is None or str(value) != str(value).strip():
            legacy.setdefault(str(value or "").strip(), []).append(value)
    _LEGACY_CONVERSATION_IDS[_conversation_store_key(conn)] = legacy
    return legacy


def conversation_owns_stored_id(conversation_id: str, stored_id: str | None) -> bool:
    """Test a raw owner in the current snapshot, including legacy blank values."""
    return str(stored_id or "").strip() in {"", conversation_id}


def owned_conversation_values(conn: sqlite3.Connection, conversation_id: str) -> list:
    """The stored ``conversation_id`` values owned by ``conversation_id``: it and '' (blank), plus any
    legacy value that normalizes (strip, NULL -> '') to either. None stands for NULL."""
    legacy = _LEGACY_CONVERSATION_IDS.get(_conversation_store_key(conn))
    if legacy is None:
        legacy = refresh_legacy_conversation_ids(conn)
    if legacy is None:  # the probe failed: this read cannot rule legacy values out, so it fails too
        raise sqlite3.OperationalError("legacy conversation-id probe failed; retried on the next read")
    wanted = dict.fromkeys((str(conversation_id or "").strip(), ""))
    return list(wanted) + [value for key in wanted for value in legacy.get(key, ())]


def owned_conversation_clause(conn: sqlite3.Connection, conversation_id: str, column: str = "conversation_id"):
    """(``column IN (...)`` [OR ``column IS NULL``], args) for :func:`owned_conversation_values`."""
    values = owned_conversation_values(conn, conversation_id)
    given = [value for value in values if value is not None]
    clause = f"{column} IN ({', '.join('?' for _ in given)})"
    if len(given) < len(values):
        clause = f"({clause} OR {column} IS NULL)"
    return clause, given


def select_conversation_range(conn: sqlite3.Connection, columns: str, session_id: str, conversation_id: str,
                              after_store_id: int, end_store_id: int | None = None,
                              limit: int | None = None) -> list:
    """#581: a session's rows in ``(after_store_id, end_store_id]`` whose conversation is ``conversation_id``
    or blank, in store order (``columns`` starts with ``store_id``). One seek per owned value on
    idx_msg_conversation_session, so another conversation's rows under the same session are never
    walked; a legacy unnormalized id (NULL, padded, whitespace-only) is one more seek, never a miss."""
    rows: list = []
    for value in owned_conversation_values(conn, conversation_id):
        sql = (f"SELECT {columns} FROM messages INDEXED BY idx_msg_conversation_session "
               + ("WHERE conversation_id IS NULL" if value is None else "WHERE conversation_id = ?")
               + " AND session_id = ? AND store_id > ?")
        args: list = ([] if value is None else [value]) + [session_id, int(after_store_id)]
        if end_store_id is not None:
            sql += " AND store_id <= ?"
            args.append(int(end_store_id))
        sql += " ORDER BY store_id"
        if limit is not None:
            sql += " LIMIT ?"
            args.append(int(limit))
        try:
            rows.extend(conn.execute(sql, args).fetchall())
        except sqlite3.OperationalError as exc:  # a store opened without the index: same rows, walked
            if "no such index" not in str(exc):
                raise
            rows.extend(conn.execute(sql.replace(" INDEXED BY idx_msg_conversation_session", ""), args).fetchall())
    rows.sort(key=lambda row: int(row[0]))
    return rows if limit is None else rows[:limit]


def ensure_lifecycle_state_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS lcm_lifecycle_state (
            conversation_id TEXT PRIMARY KEY,
            current_session_id TEXT,
            last_finalized_session_id TEXT,
            current_frontier_store_id INTEGER NOT NULL DEFAULT 0,
            last_finalized_frontier_store_id INTEGER NOT NULL DEFAULT 0,
            debt_kind TEXT,
            debt_size_estimate INTEGER NOT NULL DEFAULT 0,
            current_bound_at REAL,
            last_finalized_at REAL,
            debt_updated_at REAL,
            last_maintenance_attempt_at REAL,
            last_rollover_at REAL,
            last_reset_at REAL,
            updated_at REAL NOT NULL DEFAULT (strftime('%s','now'))
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_lcm_lifecycle_current_session ON lcm_lifecycle_state(current_session_id)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_lcm_lifecycle_last_finalized_session ON lcm_lifecycle_state(last_finalized_session_id)"
    )


def ensure_lifecycle_state_columns(conn: sqlite3.Connection) -> None:
    ensure_lifecycle_state_table(conn)
    columns = {
        row[1] for row in conn.execute("PRAGMA table_info(lcm_lifecycle_state)").fetchall()
    }
    add_column_if_missing(
        conn, columns, "debt_kind",
        "ALTER TABLE lcm_lifecycle_state ADD COLUMN debt_kind TEXT",
    )
    add_column_if_missing(
        conn, columns, "debt_size_estimate",
        "ALTER TABLE lcm_lifecycle_state ADD COLUMN debt_size_estimate INTEGER NOT NULL DEFAULT 0",
    )
    add_column_if_missing(
        conn, columns, "debt_updated_at",
        "ALTER TABLE lcm_lifecycle_state ADD COLUMN debt_updated_at REAL",
    )
    add_column_if_missing(
        conn, columns, "last_maintenance_attempt_at",
        "ALTER TABLE lcm_lifecycle_state ADD COLUMN last_maintenance_attempt_at REAL",
    )
    add_column_if_missing(
        conn, columns, "last_rollover_at",
        "ALTER TABLE lcm_lifecycle_state ADD COLUMN last_rollover_at REAL",
    )
    add_column_if_missing(
        conn, columns, "last_reset_at",
        "ALTER TABLE lcm_lifecycle_state ADD COLUMN last_reset_at REAL",
    )


def ensure_message_origin_columns(conn: sqlite3.Connection) -> None:
    table_row = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='messages'"
    ).fetchone()
    if not table_row:
        return
    columns = {
        row[1] for row in conn.execute("PRAGMA table_info(messages)").fetchall()
    }
    add_column_if_missing(
        conn, columns, "conversation_id",
        "ALTER TABLE messages ADD COLUMN conversation_id TEXT DEFAULT ''",
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_msg_conversation_session ON messages(conversation_id, session_id, store_id)"
    )


def ensure_temporal_rollup_tables(conn: sqlite3.Connection) -> None:
    """Lazily create the opt-in temporal-rollup feature tables.

    These tables are NOT part of the core numeric ``schema_version`` migration:
    they are created idempotently from :class:`RollupStore`'s own init on the
    enabled path (recorded as the named ``temporal_rollups_v1`` migration step),
    so a disabled install leaves ``schema_version`` untouched and stays readable
    by a base build. Keep every statement ``IF NOT EXISTS`` / additive so a
    concurrent enabled process can run this at the same time without racing.

    ``generation`` is an optimistic-concurrency counter bumped on every
    invalidation; ``lease_expires_at`` bounds a ``building`` row so a crashed
    build can be reclaimed. See :mod:`hermes_lcm.rollup_store`.
    """
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS lcm_rollups (
            rollup_id INTEGER PRIMARY KEY AUTOINCREMENT,
            period_kind TEXT NOT NULL CHECK (period_kind IN ('day', 'week', 'month')),
            period_start TEXT NOT NULL,
            scope TEXT NOT NULL,
            summary TEXT,
            token_count INTEGER,
            status TEXT NOT NULL DEFAULT 'building'
                CHECK (status IN ('building', 'ready', 'stale', 'failed')),
            built_at TEXT,
            source_fingerprint TEXT,
            error TEXT,
            generation INTEGER NOT NULL DEFAULT 0,
            lease_expires_at TEXT,
            lease_nonce TEXT NOT NULL DEFAULT '',
            failed_at TEXT,
            UNIQUE(period_kind, period_start, scope)
        );

        CREATE TABLE IF NOT EXISTS lcm_rollup_sources (
            rollup_id INTEGER NOT NULL,
            node_id INTEGER NOT NULL,
            PRIMARY KEY(rollup_id, node_id)
        );

        -- A node_id index for lookups by source node. Its reader (the purge by
        -- deleted source node) has been removed; the schema keeps the index.
        CREATE INDEX IF NOT EXISTS idx_lcm_rollup_sources_node
            ON lcm_rollup_sources(node_id);

        CREATE TABLE IF NOT EXISTS lcm_rollup_invalidations (
            event_id INTEGER PRIMARY KEY AUTOINCREMENT,
            node_id INTEGER,
            scope TEXT NOT NULL,
            covered_start REAL NOT NULL,
            covered_end REAL NOT NULL,
            next_day TEXT,
            operation TEXT NOT NULL CHECK(operation IN ('insert', 'delete', 'update')),
            created_at REAL NOT NULL DEFAULT (strftime('%s','now'))
        );

        CREATE INDEX IF NOT EXISTS idx_lcm_rollup_invalidations_pending
            ON lcm_rollup_invalidations(event_id);

        CREATE INDEX IF NOT EXISTS idx_lcm_rollup_invalidations_scope_event
            ON lcm_rollup_invalidations(scope, event_id);

        CREATE INDEX IF NOT EXISTS idx_lcm_rollup_invalidations_scope_coverage
            ON lcm_rollup_invalidations(scope, covered_start, covered_end, event_id);
        """
    )
    # Backfill the generation/lease columns for a table created by an earlier
    # lazy revision that predates optimistic concurrency.
    rollup_columns = {
        row[1] for row in conn.execute("PRAGMA table_info(lcm_rollups)").fetchall()
    }
    add_column_if_missing(
        conn, rollup_columns, "generation",
        "ALTER TABLE lcm_rollups ADD COLUMN generation INTEGER NOT NULL DEFAULT 0",
    )
    add_column_if_missing(
        conn, rollup_columns, "lease_expires_at",
        "ALTER TABLE lcm_rollups ADD COLUMN lease_expires_at TEXT",
    )
    add_column_if_missing(
        conn, rollup_columns, "lease_nonce",
        "ALTER TABLE lcm_rollups ADD COLUMN lease_nonce TEXT NOT NULL DEFAULT ''",
    )
    add_column_if_missing(
        conn, rollup_columns, "failed_at",
        "ALTER TABLE lcm_rollups ADD COLUMN failed_at TEXT",
    )
    for column, ddl in (
        ("summary", "ALTER TABLE lcm_rollups ADD COLUMN summary TEXT"),
        ("token_count", "ALTER TABLE lcm_rollups ADD COLUMN token_count INTEGER"),
        ("built_at", "ALTER TABLE lcm_rollups ADD COLUMN built_at TEXT"),
        ("source_fingerprint", "ALTER TABLE lcm_rollups ADD COLUMN source_fingerprint TEXT"),
        ("error", "ALTER TABLE lcm_rollups ADD COLUMN error TEXT"),
    ):
        add_column_if_missing(conn, rollup_columns, column, ddl)

    invalidation_columns = {
        row[1]
        for row in conn.execute(
            "PRAGMA table_info(lcm_rollup_invalidations)"
        ).fetchall()
    }
    add_column_if_missing(
        conn,
        invalidation_columns,
        "next_day",
        "ALTER TABLE lcm_rollup_invalidations ADD COLUMN next_day TEXT",
    )
    # Probe before the UPDATE: an UPDATE takes the write lock even when it
    # matches nothing, and this runs on every rollups-on store open (#622).
    if conn.execute(
        "SELECT 1 FROM lcm_rollup_invalidations WHERE covered_start > covered_end LIMIT 1"
    ).fetchone():
        conn.execute(
            """
            UPDATE lcm_rollup_invalidations
            SET covered_start = MIN(covered_start, covered_end),
                covered_end = MAX(covered_start, covered_end)
            WHERE covered_start > covered_end
            """
        )

    def ensure_index(name: str, create_sql: str) -> None:
        def normalize(value: object) -> str:
            return " ".join(str(value or "").lower().split())
        for attempt in range(5):  # A delayed peer DROP can remove a winning index.
            existing = conn.execute(
                "SELECT sql FROM sqlite_master WHERE type='index' AND name=?", (name,),
            ).fetchone()
            if existing is not None and normalize(existing[0]) == normalize(create_sql):
                return
            if existing is not None:
                conn.execute(f"DROP INDEX IF EXISTS {name}")
            try:
                conn.execute(create_sql)
                return
            except sqlite3.OperationalError as exc:
                if str(exc) != f"index {name} already exists":
                    raise
                concurrent = conn.execute(
                    "SELECT sql FROM sqlite_master WHERE type='index' AND name=?", (name,),
                ).fetchone()
                if concurrent is not None and normalize(concurrent[0]) == normalize(create_sql):
                    return
                if attempt == 4:
                    raise

    ensure_index(
        "idx_lcm_rollups_ready_period",
        "CREATE INDEX idx_lcm_rollups_ready_period "
        "ON lcm_rollups(scope, period_kind, period_start DESC) "
        "WHERE status = 'ready'",
    )
    ensure_index(
        "idx_lcm_rollups_pending",
        "CREATE INDEX idx_lcm_rollups_pending "
        "ON lcm_rollups(scope, status, failed_at, period_start) "
        "WHERE status IN ('stale', 'failed')",
    )
    ensure_index(
        "idx_lcm_rollups_expired_lease",
        "CREATE INDEX idx_lcm_rollups_expired_lease "
        "ON lcm_rollups(lease_expires_at, rollup_id) "
        "WHERE status = 'building'",
    )
    ensure_index(
        "idx_lcm_rollups_stale_day",
        "CREATE INDEX idx_lcm_rollups_stale_day "
        "ON lcm_rollups(scope, period_start) "
        "WHERE status = 'stale' AND period_kind = 'day'",
    )
    ensure_index(
        "idx_lcm_rollups_stale_aggregate",
        "CREATE INDEX idx_lcm_rollups_stale_aggregate "
        "ON lcm_rollups(scope, period_start, period_kind) "
        "WHERE status = 'stale' AND period_kind IN ('week', 'month')",
    )
    ensure_index(
        "idx_lcm_rollups_failed_day",
        "CREATE INDEX idx_lcm_rollups_failed_day "
        "ON lcm_rollups(scope, failed_at, period_start) "
        "WHERE status = 'failed' AND period_kind = 'day'",
    )
    ensure_index(
        "idx_lcm_rollups_failed_aggregate",
        "CREATE INDEX idx_lcm_rollups_failed_aggregate "
        "ON lcm_rollups(scope, failed_at, period_start, period_kind) "
        "WHERE status = 'failed' AND period_kind IN ('week', 'month')",
    )
    ensure_index(
        "idx_lcm_rollup_invalidations_pending",
        "CREATE INDEX idx_lcm_rollup_invalidations_pending "
        "ON lcm_rollup_invalidations(event_id)",
    )
    ensure_index(
        "idx_lcm_rollup_invalidations_scope_event",
        "CREATE INDEX idx_lcm_rollup_invalidations_scope_event "
        "ON lcm_rollup_invalidations(scope, event_id)",
    )
    ensure_index(
        "idx_lcm_rollup_invalidations_scope_coverage",
        "CREATE INDEX idx_lcm_rollup_invalidations_scope_coverage "
        "ON lcm_rollup_invalidations(scope, covered_start, covered_end, event_id)",
    )
    # Cursor state is keyed per (period_kind, scope). No production path writes it
    # (its only writer, a test-only helper, has been removed). A pre-scope table (from
    # an earlier revision) only cached vestigial introspection data, so recreate
    # it rather than attempt an unsupported PRIMARY KEY migration.
    state_exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='lcm_rollup_state'"
    ).fetchone()
    if state_exists:
        state_columns = {
            row[1] for row in conn.execute("PRAGMA table_info(lcm_rollup_state)").fetchall()
        }
        if "scope" not in state_columns:
            conn.execute("DROP TABLE lcm_rollup_state")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS lcm_rollup_state (
            period_kind TEXT NOT NULL,
            scope TEXT NOT NULL DEFAULT '',
            last_build_cursor TEXT,
            last_built_at TEXT,
            PRIMARY KEY(period_kind, scope)
        )
        """
    )
    ensure_temporal_rollup_invalidation_triggers(conn)


def ensure_temporal_rollup_invalidation_triggers(conn: sqlite3.Connection) -> None:
    """Install transaction-coupled summary mutation outbox triggers when possible."""
    if conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='summary_nodes'"
    ).fetchone() is None:
        return
    trigger_sql = {
        "lcm_rollup_node_insert": """
            CREATE TRIGGER lcm_rollup_node_insert
            AFTER INSERT ON summary_nodes WHEN new.depth = 0 BEGIN
                INSERT INTO lcm_rollup_invalidations(
                    node_id, scope, covered_start, covered_end, operation
                ) VALUES(
                    new.node_id, new.session_id,
                    MIN(COALESCE(new.earliest_at, new.created_at),
                        COALESCE(new.latest_at, new.created_at)),
                    MAX(COALESCE(new.earliest_at, new.created_at),
                        COALESCE(new.latest_at, new.created_at)), 'insert'
                );
            END
        """,
        "lcm_rollup_node_delete": """
            CREATE TRIGGER lcm_rollup_node_delete
            BEFORE DELETE ON summary_nodes BEGIN
                INSERT INTO lcm_rollup_invalidations(
                    node_id, scope, covered_start, covered_end, operation
                ) VALUES(
                    old.node_id, old.session_id,
                    MIN(COALESCE(old.earliest_at, old.created_at),
                        COALESCE(old.latest_at, old.created_at)),
                    MAX(COALESCE(old.earliest_at, old.created_at),
                        COALESCE(old.latest_at, old.created_at)), 'delete'
                );
            END
        """,
        "lcm_rollup_node_update": """
            CREATE TRIGGER lcm_rollup_node_update
            AFTER UPDATE OF session_id, depth, summary, token_count,
                            source_token_count, source_ids, source_type, created_at,
                            earliest_at, latest_at, expand_hint ON summary_nodes BEGIN
                INSERT INTO lcm_rollup_invalidations(
                    node_id, scope, covered_start, covered_end, operation
                ) VALUES(
                    old.node_id, old.session_id,
                    MIN(COALESCE(old.earliest_at, old.created_at),
                        COALESCE(old.latest_at, old.created_at)),
                    MAX(COALESCE(old.earliest_at, old.created_at),
                        COALESCE(old.latest_at, old.created_at)), 'update'
                );
                INSERT INTO lcm_rollup_invalidations(
                    node_id, scope, covered_start, covered_end, operation
                ) VALUES(
                    new.node_id, new.session_id,
                    MIN(COALESCE(new.earliest_at, new.created_at),
                        COALESCE(new.latest_at, new.created_at)),
                    MAX(COALESCE(new.earliest_at, new.created_at),
                        COALESCE(new.latest_at, new.created_at)), 'update'
                );
            END
        """,
    }

    def normalized(sql: object) -> str:
        return re.sub(r"\s+", "", str(sql or "").lower()).rstrip(";")

    # Healthy opens must remain read-only behind another WAL writer (#622).
    # A repair still re-reads every definition after acquiring write ownership.
    if all(
        (row := conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='trigger' AND name=?",
            (trigger_name,),
        ).fetchone()) is not None
        and normalized(row[0]) == normalized(expected_sql)
        for trigger_name, expected_sql in trigger_sql.items()
    ):
        return

    # Reuse schema-repair ownership: BEGIN IMMEDIATE before the decisive read,
    # or a savepoint that leaves an existing caller transaction uncommitted.
    with _fts_repair_ownership(conn):
        for trigger_name, expected_sql in trigger_sql.items():
            row = conn.execute(
                "SELECT sql FROM sqlite_master WHERE type='trigger' AND name=?",
                (trigger_name,),
            ).fetchone()
            if row is not None and normalized(row[0]) != normalized(expected_sql):
                conn.execute(f"DROP TRIGGER {trigger_name}")
                row = None
            if row is None:
                conn.execute(expected_sql)


REQUIRED_TEMPORAL_ROLLUP_TABLES = (
    "lcm_rollups",
    "lcm_rollup_sources",
    "lcm_rollup_state",
    "lcm_rollup_invalidations",
)
REQUIRED_TEMPORAL_ROLLUP_INDEXES = (
    "idx_lcm_rollups_ready_period",
    "idx_lcm_rollups_pending",
    "idx_lcm_rollups_expired_lease",
    "idx_lcm_rollups_stale_day",
    "idx_lcm_rollups_stale_aggregate",
    "idx_lcm_rollups_failed_day",
    "idx_lcm_rollups_failed_aggregate",
    "idx_lcm_rollup_sources_node",
    "idx_lcm_rollup_invalidations_pending",
    "idx_lcm_rollup_invalidations_scope_event",
    "idx_lcm_rollup_invalidations_scope_coverage",
)


def verify_temporal_rollup_schema(conn: sqlite3.Connection) -> list[str]:
    """Return the temporal-rollup tables/indexes that are absent.

    The named ``temporal_rollups_v1`` migration marker records only that the
    feature was once enabled; it is NOT proof the tables still exist. A marker
    can outlive its tables (a crash mid-create, or a DB whose rollup tables were
    dropped), so callers must verify the objects themselves rather than trusting
    the marker (maintainer #387 A3). Returns a list of ``"table:<name>"`` /
    ``"index:<name>"`` entries for every required object that is missing; an
    empty list means the schema is present and consistent.
    """
    missing: list[str] = []
    for name in REQUIRED_TEMPORAL_ROLLUP_TABLES:
        row = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name = ?",
            (name,),
        ).fetchone()
        if row is None:
            missing.append(f"table:{name}")
    for name in REQUIRED_TEMPORAL_ROLLUP_INDEXES:
        row = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='index' AND name = ?",
            (name,),
        ).fetchone()
        if row is None:
            missing.append(f"index:{name}")
    expected_column_shapes = {
        "lcm_rollups": {
            "rollup_id": ("INTEGER", 0, None, 1),
            "period_kind": ("TEXT", 1, None, 0),
            "period_start": ("TEXT", 1, None, 0),
            "scope": ("TEXT", 1, None, 0),
            "summary": ("TEXT", 0, None, 0),
            "token_count": ("INTEGER", 0, None, 0),
            "status": ("TEXT", 1, "'building'", 0),
            "built_at": ("TEXT", 0, None, 0),
            "source_fingerprint": ("TEXT", 0, None, 0),
            "error": ("TEXT", 0, None, 0),
            "generation": ("INTEGER", 1, "0", 0),
            "lease_expires_at": ("TEXT", 0, None, 0),
            "lease_nonce": ("TEXT", 1, "''", 0),
            "failed_at": ("TEXT", 0, None, 0),
        },
        "lcm_rollup_sources": {
            "rollup_id": ("INTEGER", 1, None, 1),
            "node_id": ("INTEGER", 1, None, 2),
        },
        "lcm_rollup_state": {
            "period_kind": ("TEXT", 1, None, 1),
            "scope": ("TEXT", 1, "''", 2),
            "last_build_cursor": ("TEXT", 0, None, 0),
            "last_built_at": ("TEXT", 0, None, 0),
        },
        "lcm_rollup_invalidations": {
            "event_id": ("INTEGER", 0, None, 1),
            "node_id": ("INTEGER", 0, None, 0),
            "scope": ("TEXT", 1, None, 0),
            "covered_start": ("REAL", 1, None, 0),
            "covered_end": ("REAL", 1, None, 0),
            "next_day": ("TEXT", 0, None, 0),
            "operation": ("TEXT", 1, None, 0),
            "created_at": ("REAL", 1, "strftime('%s','now')", 0),
        },
    }
    for table, expected in expected_column_shapes.items():
        if f"table:{table}" in missing:
            continue
        actual = {
            str(row[1]): (
                str(row[2]).upper(), int(row[3] or 0),
                None if row[4] is None else str(row[4]), int(row[5] or 0),
            )
            for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
        }
        for column in sorted(expected.keys() - actual.keys()):
            missing.append(f"column:{table}.{column}")
        for column in sorted(actual.keys() - expected.keys()):
            missing.append(f"unexpected-column:{table}.{column}")
        for column, shape in expected.items():
            if column in actual and actual[column] != shape:
                missing.append(f"column-shape:{table}.{column}")

    # These keys are correctness-bearing, not optional query accelerators.
    for table, expected_pk in (
        ("lcm_rollup_sources", ["rollup_id", "node_id"]),
        ("lcm_rollup_state", ["period_kind", "scope"]),
    ):
        if f"table:{table}" in missing:
            continue
        pk = [
            str(row[1])
            for row in sorted(
                conn.execute(f"PRAGMA table_info({table})").fetchall(),
                key=lambda row: int(row[5] or 0),
            )
            if int(row[5] or 0) > 0
        ]
        if pk != expected_pk:
            missing.append(f"primary-key:{table}")
    if "table:lcm_rollups" not in missing:
        unique_ok = False
        for index in conn.execute("PRAGMA index_list(lcm_rollups)").fetchall():
            if not int(index[2] or 0):
                continue
            columns = [
                str(row[2])
                for row in conn.execute(f"PRAGMA index_info({index[1]})").fetchall()
            ]
            if columns == ["period_kind", "period_start", "scope"]:
                unique_ok = True
                break
        if not unique_ok:
            missing.append("unique:lcm_rollups.period_kind,period_start,scope")

    table_checks = {
        "lcm_rollups": (
            "check(period_kindin('day','week','month'))",
            "check(statusin('building','ready','stale','failed'))",
        ),
        "lcm_rollup_invalidations": (
            "check(operationin('insert','delete','update'))",
        ),
    }
    for table, snippets in table_checks.items():
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (table,)
        ).fetchone()
        normalized = re.sub(r"\s+", "", str(row[0] if row else "").lower())
        for snippet in snippets:
            if snippet not in normalized:
                missing.append(f"check:{table}")
                break

    expected_indexes = {
        "idx_lcm_rollups_ready_period": (
            "lcm_rollups",
            [("scope", 0), ("period_kind", 0), ("period_start", 1)],
            "where status = 'ready'",
        ),
        "idx_lcm_rollups_pending": (
            "lcm_rollups",
            [("scope", 0), ("status", 0), ("failed_at", 0), ("period_start", 0)],
            "where status in ('stale', 'failed')",
        ),
        "idx_lcm_rollups_expired_lease": (
            "lcm_rollups",
            [("lease_expires_at", 0), ("rollup_id", 0)],
            "where status = 'building'",
        ),
        "idx_lcm_rollups_stale_day": (
            "lcm_rollups",
            [("scope", 0), ("period_start", 0)],
            "where status = 'stale' and period_kind = 'day'",
        ),
        "idx_lcm_rollups_stale_aggregate": (
            "lcm_rollups",
            [("scope", 0), ("period_start", 0), ("period_kind", 0)],
            "where status = 'stale' and period_kind in ('week', 'month')",
        ),
        "idx_lcm_rollups_failed_day": (
            "lcm_rollups",
            [("scope", 0), ("failed_at", 0), ("period_start", 0)],
            "where status = 'failed' and period_kind = 'day'",
        ),
        "idx_lcm_rollups_failed_aggregate": (
            "lcm_rollups",
            [
                ("scope", 0), ("failed_at", 0), ("period_start", 0),
                ("period_kind", 0),
            ],
            "where status = 'failed' and period_kind in ('week', 'month')",
        ),
        "idx_lcm_rollup_sources_node": (
            "lcm_rollup_sources", [("node_id", 0)], ""
        ),
        "idx_lcm_rollup_invalidations_pending": (
            "lcm_rollup_invalidations", [("event_id", 0)], ""
        ),
        "idx_lcm_rollup_invalidations_scope_event": (
            "lcm_rollup_invalidations",
            [("scope", 0), ("event_id", 0)], ""
        ),
        "idx_lcm_rollup_invalidations_scope_coverage": (
            "lcm_rollup_invalidations",
            [
                ("scope", 0), ("covered_start", 0), ("covered_end", 0),
                ("event_id", 0),
            ], ""
        ),
    }
    def normalized_predicate(sql: object) -> str:
        match = re.search(r"\bwhere\b(.+)$", str(sql or ""), re.IGNORECASE | re.DOTALL)
        if match is None:
            return ""
        return re.sub(r"\s+", "", match.group(1).lower()).rstrip(";")

    for name, (table, columns, predicate) in expected_indexes.items():
        if f"index:{name}" in missing:
            continue
        metadata = conn.execute(
            "SELECT tbl_name, sql FROM sqlite_master WHERE type='index' AND name=?",
            (name,),
        ).fetchone()
        index_list_row = next(
            (
                row
                for row in conn.execute(f"PRAGMA index_list({table})").fetchall()
                if str(row[1]) == name
            ),
            None,
        )
        actual_columns = [
            (str(row[2]), int(row[3] or 0))
            for row in conn.execute(f"PRAGMA index_xinfo({name})").fetchall()
            if int(row[5] or 0) == 1 and row[2] is not None
        ]
        expected_predicate = normalized_predicate(predicate)
        actual_predicate = normalized_predicate(metadata[1] if metadata else "")
        expected_partial = int(bool(expected_predicate))
        if (
            metadata is None
            or str(metadata[0]) != table
            or index_list_row is None
            or int(index_list_row[2] or 0) != 0
            or int(index_list_row[4] or 0) != expected_partial
            or actual_columns != columns
            or actual_predicate != expected_predicate
        ):
            missing.append(f"index-shape:{name}")

    if conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='summary_nodes'"
    ).fetchone() is not None:
        temp = sqlite3.connect(":memory:")
        try:
            temp.executescript(
                """
                CREATE TABLE summary_nodes(
                    node_id INTEGER, session_id TEXT, depth INTEGER, summary TEXT,
                    token_count INTEGER, source_token_count INTEGER,
                    source_ids TEXT, source_type TEXT, created_at REAL,
                    earliest_at REAL, latest_at REAL, expand_hint TEXT
                );
                CREATE TABLE lcm_rollup_invalidations(
                    node_id INTEGER, scope TEXT, covered_start REAL,
                    covered_end REAL, operation TEXT
                );
                """
            )
            ensure_temporal_rollup_invalidation_triggers(temp)
            expected_triggers = {
                str(row[0]): re.sub(r"\s+", "", str(row[1]).lower()).rstrip(";")
                for row in temp.execute(
                    "SELECT name, sql FROM sqlite_master WHERE type='trigger'"
                ).fetchall()
            }
        finally:
            temp.close()
        for name, expected in expected_triggers.items():
            row = conn.execute(
                "SELECT sql FROM sqlite_master WHERE type='trigger' AND name=?", (name,)
            ).fetchone()
            actual = re.sub(
                r"\s+", "", str(row[0] if row else "").lower()
            ).rstrip(";")
            if actual != expected:
                missing.append(f"trigger-shape:{name}")
    return missing
def ensure_embedding_tables(conn: sqlite3.Connection) -> None:
    """Create the opt-in embedding tables idempotently.

    These tables are NOT part of the core ``schema_version`` ladder. They are
    created only when embeddings are actually used (VectorStore construction),
    so an install with embeddings disabled never materializes them and stays at
    schema_version 5, openable by a base build.

    Profiles and vectors are keyed on a canonical *identity* — the sha256 of
    ``(provider, model_name, revision, dim, dtype, byteorder, task)`` — rather
    than on ``model_name`` alone. Re-registering the same model under a
    different provider is therefore a new profile row (no metadata clobber),
    and switching config back to a previously-registered identity reactivates
    that profile with its vectors still valid. ``data_version`` is a durable
    per-identity counter bumped inside every vector write/delete transaction so
    the in-process NumPy matrix cache cannot serve cross-process-stale results.
    """
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS lcm_embedding_profile (
            identity_hash TEXT PRIMARY KEY,
            provider TEXT NOT NULL,
            model_name TEXT NOT NULL,
            revision TEXT NOT NULL DEFAULT '',
            dim INTEGER CHECK(dim BETWEEN 1 AND 4096),
            dtype TEXT NOT NULL DEFAULT 'float32',
            byteorder TEXT NOT NULL DEFAULT 'little',
            task TEXT NOT NULL DEFAULT 'summary',
            registered_at TEXT,
            active INTEGER DEFAULT 1,
            archived_at TEXT NULL,
            data_version INTEGER NOT NULL DEFAULT 0
        );

        CREATE INDEX IF NOT EXISTS idx_lcm_embedding_profile_model
            ON lcm_embedding_profile(model_name, provider);

        CREATE TABLE IF NOT EXISTS lcm_embedding_meta (
            embedded_id TEXT,
            embedded_kind TEXT CHECK(embedded_kind IN ('summary')),
            identity_hash TEXT,
            embedded_at TEXT,
            source_token_count INTEGER,
            archived INTEGER DEFAULT 0,
            PRIMARY KEY(embedded_id, embedded_kind, identity_hash)
        );

        CREATE INDEX IF NOT EXISTS idx_lcm_embedding_meta_identity_embedded_at
            ON lcm_embedding_meta(identity_hash, embedded_at DESC)
            WHERE archived = 0;

        CREATE TABLE IF NOT EXISTS lcm_embedding_vectors (
            embedded_id TEXT,
            identity_hash TEXT,
            vec BLOB NOT NULL,
            PRIMARY KEY(embedded_id, identity_hash)
        );

        CREATE TABLE IF NOT EXISTS lcm_embedding_binary (
            embedded_id TEXT,
            identity_hash TEXT,
            bits BLOB NOT NULL,
            PRIMARY KEY(embedded_id, identity_hash)
        );
        """
    )


# The tables and indexes ``ensure_embedding_tables`` is responsible for. Used to
# VERIFY the schema on VectorStore init rather than trusting the ``embeddings_v1``
# marker alone: the named marker can be present while a table/index is absent
# (e.g. a table was dropped after the marker was written), so init re-ensures and
# confirms these objects exist rather than assuming the marker implies them.
_REQUIRED_EMBEDDING_TABLES = (
    "lcm_embedding_profile",
    "lcm_embedding_meta",
    "lcm_embedding_vectors",
    # Sign-bit prescreen for the two-stage KNN. Present on every embedding
    # schema (empty for float32 identities), populated only for int8 identities.
    "lcm_embedding_binary",
)
_REQUIRED_EMBEDDING_INDEXES = (
    "idx_lcm_embedding_profile_model",
    "idx_lcm_embedding_meta_identity_embedded_at",
)

_EMBEDDING_TABLE_SHAPES: dict[
    str, tuple[tuple[str, str, int, int, str | None], ...]
] = {
    "lcm_embedding_profile": (
        ("identity_hash", "TEXT", 0, 1, None),
        ("provider", "TEXT", 1, 0, None),
        ("model_name", "TEXT", 1, 0, None),
        ("revision", "TEXT", 1, 0, "''"),
        ("dim", "INTEGER", 0, 0, None),
        ("dtype", "TEXT", 1, 0, "'float32'"),
        ("byteorder", "TEXT", 1, 0, "'little'"),
        ("task", "TEXT", 1, 0, "'summary'"),
        ("registered_at", "TEXT", 0, 0, None),
        ("active", "INTEGER", 0, 0, "1"),
        ("archived_at", "TEXT", 0, 0, None),
        ("data_version", "INTEGER", 1, 0, "0"),
    ),
    "lcm_embedding_meta": (
        ("embedded_id", "TEXT", 0, 1, None),
        ("embedded_kind", "TEXT", 0, 2, None),
        ("identity_hash", "TEXT", 0, 3, None),
        ("embedded_at", "TEXT", 0, 0, None),
        ("source_token_count", "INTEGER", 0, 0, None),
        ("archived", "INTEGER", 0, 0, "0"),
    ),
    "lcm_embedding_vectors": (
        ("embedded_id", "TEXT", 0, 1, None),
        ("identity_hash", "TEXT", 0, 2, None),
        ("vec", "BLOB", 1, 0, None),
    ),
    "lcm_embedding_binary": (
        ("embedded_id", "TEXT", 0, 1, None),
        ("identity_hash", "TEXT", 0, 2, None),
        ("bits", "BLOB", 1, 0, None),
    ),
}

_EMBEDDING_INDEX_SHAPES: dict[
    str, tuple[str, tuple[tuple[str, int], ...], str | None]
] = {
    "idx_lcm_embedding_profile_model": (
        "lcm_embedding_profile",
        (("model_name", 0), ("provider", 0)),
        None,
    ),
    "idx_lcm_embedding_meta_identity_embedded_at": (
        "lcm_embedding_meta",
        (("identity_hash", 0), ("embedded_at", 1)),
        "archived=0",
    ),
}

_EMBEDDING_CHECKS = {
    "lcm_embedding_profile": {"dimbetween1and4096"},
    "lcm_embedding_meta": {"embedded_kindin('summary')"},
    "lcm_embedding_vectors": set(),
    "lcm_embedding_binary": set(),
}


def _sql_check_expressions(sql: str) -> set[str]:
    """Extract normalized CHECK bodies while respecting nested parentheses."""
    lowered = sql.lower()
    expressions: set[str] = set()
    offset = 0
    while True:
        start = lowered.find("check(", offset)
        if start < 0:
            return expressions
        body_start = start + len("check(")
        depth = 1
        cursor = body_start
        while cursor < len(lowered) and depth:
            if lowered[cursor] == "(":
                depth += 1
            elif lowered[cursor] == ")":
                depth -= 1
            cursor += 1
        if depth:
            return {"<malformed>"}
        expressions.add(re.sub(r"\s+", "", lowered[body_start:cursor - 1]))
        offset = cursor


def embedding_schema_missing(conn: sqlite3.Connection) -> set[str]:
    """Return the names of required embedding tables/indexes that do not exist.

    An empty set means the embedding schema is fully materialized. A non-empty
    set means the ``embeddings_v1`` marker cannot be trusted on its own and
    ``ensure_embedding_tables`` must (re-)run to repair the gap.
    """
    present = {
        str(row[0])
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table', 'index')"
        ).fetchall()
    }
    required = set(_REQUIRED_EMBEDDING_TABLES) | set(_REQUIRED_EMBEDDING_INDEXES)
    return required - present


def embedding_schema_findings(conn: sqlite3.Connection) -> list[SchemaFinding]:
    """Return structural embedding-schema errors, not just missing names.

    Feature state is derived and rebuildable, but silently accepting a table
    with the right name and the wrong columns lets profile activation or vector
    publication fail halfway through.  Missing objects are repaired by
    ``ensure_embedding_tables``; incompatible same-name objects are rejected
    before the named migration marker is published.
    """
    errors = [SchemaFinding("missing object", name) for name in sorted(embedding_schema_missing(conn))]
    if errors:
        return errors

    for table, expected in _EMBEDDING_TABLE_SHAPES.items():
        actual = tuple(
            (
                str(row[1]),
                str(row[2]).upper(),
                int(row[3]),
                int(row[5]),
                None if row[4] is None else str(row[4]).lower(),
            )
            for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
        )
        if actual != expected:
            errors.append(SchemaFinding("malformed table", table))

    # CHECK expressions are not exposed by PRAGMA table_info, so fingerprint
    # their normalized expressions exactly rather than looking for a loose
    # substring. PK order/nullability/types/defaults were checked above.
    table_sql = {
        str(row[0]): " ".join(str(row[1] or "").lower().split())
        for row in conn.execute(
            "SELECT name, sql FROM sqlite_master WHERE type = 'table' "
            "AND name IN (%s)" % ",".join("?" for _ in _REQUIRED_EMBEDDING_TABLES),
            _REQUIRED_EMBEDDING_TABLES,
        ).fetchall()
    }
    for table, expected_checks in _EMBEDDING_CHECKS.items():
        sql = table_sql.get(table, "")
        actual_checks = _sql_check_expressions(sql)
        if actual_checks != expected_checks:
            errors.append(SchemaFinding("malformed constraints", table))

    for index, (table, expected_columns, predicate) in _EMBEDDING_INDEX_SHAPES.items():
        index_shape = tuple(
            (
                None if row[2] is None else str(row[2]),
                int(row[3]),
                str(row[4]).upper(),
                int(row[5]),
            )
            for row in conn.execute(f"PRAGMA index_xinfo({index})").fetchall()
        )
        expected_shape = tuple(
            (column, desc, "BINARY", 1) for column, desc in expected_columns
        ) + ((None, 0, "BINARY", 0),)
        index_list = {
            str(row[1]): (int(row[2]), int(row[4]))
            for row in conn.execute(f"PRAGMA index_list({table})").fetchall()
        }
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'index' AND name = ?",
            (index,),
        ).fetchone()
        sql = " ".join(str(row[0] or "").lower().split()) if row else ""
        actual_predicate = None
        if " where " in sql:
            actual_predicate = re.sub(r"\s+", "", sql.split(" where ", 1)[1])
        unique, partial = index_list.get(index, (-1, -1))
        if (
            index_shape != expected_shape
            or unique != 0
            or partial != int(predicate is not None)
            or actual_predicate != predicate
        ):
            errors.append(SchemaFinding("malformed index", index))
    return sorted(set(errors), key=str)


def verify_embedding_schema(conn: sqlite3.Connection) -> list[str]:
    """Return the historical string findings in their original order."""
    return [str(f) for f in embedding_schema_findings(conn)]


def ensure_chunk_tables(conn: sqlite3.Connection) -> None:
    """Create the opt-in raw-history chunk tables idempotently.

    Like the embedding tables, these are NOT part of the core
    ``schema_version`` ladder — they are materialized only when the chunk
    corpus is actually used (a chunk-corpus VectorStore is constructed), so an
    install that never runs ``embed backfill --corpus chunks`` stays at
    schema_version 5 with none of them and remains openable by a base build.

    Chunk profiles live in the SHARED ``lcm_embedding_profile`` table under
    ``task='chunk'`` (coexisting with summary profiles), so ``ensure_embedding_tables``
    must have run first. These two tables hold only the per-chunk metadata and
    vectors, keyed on ``(chunk_id, identity_hash)`` where ``chunk_id`` is
    ``store_id:chunk_index``.
    """
    ensure_metadata_table(conn)
    has_messages = conn.execute("SELECT 1 FROM sqlite_master WHERE name='messages' AND type='table'").fetchone()
    observed = conn.execute(
        "SELECT COUNT(*) FROM sqlite_master WHERE type='trigger' "
        "AND name IN ('lcm_chunk_gapfill_delete', 'lcm_chunk_gapfill_update', 'lcm_chunk_gapfill_message')",
    ).fetchone()[0]
    if observed != (3 if has_messages else 2):
        # Legacy proof predates mutation observation; revalidate it once.
        conn.execute("DELETE FROM metadata WHERE key LIKE 'chunk_gapfill_scan:%' "
                     "OR key LIKE 'chunk_policy_revision_through:%'")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS lcm_chunk_meta (
            chunk_id TEXT,
            identity_hash TEXT,
            store_id INTEGER,
            chunk_index INTEGER,
            char_start INTEGER,
            char_end INTEGER,
            token_estimate INTEGER,
            embedded_at TEXT,
            archived INTEGER DEFAULT 0,
            PRIMARY KEY(chunk_id, identity_hash)
        );

        CREATE INDEX IF NOT EXISTS idx_lcm_chunk_meta_identity_embedded_at
            ON lcm_chunk_meta(identity_hash, embedded_at DESC)
            WHERE archived = 0;

        CREATE INDEX IF NOT EXISTS idx_lcm_chunk_meta_store
            ON lcm_chunk_meta(store_id);

        CREATE TABLE IF NOT EXISTS lcm_chunk_vectors (
            chunk_id TEXT,
            identity_hash TEXT,
            vec BLOB NOT NULL,
            PRIMARY KEY(chunk_id, identity_hash)
        );

        CREATE TABLE IF NOT EXISTS lcm_chunk_binary (
            chunk_id TEXT,
            identity_hash TEXT,
            bits BLOB NOT NULL,
            PRIMARY KEY(chunk_id, identity_hash)
        );

        -- A skip proof certifies derived coverage, never immutable source data.
        -- Raw SQL repair and chunk replacement must invalidate it atomically.
        CREATE TRIGGER IF NOT EXISTS lcm_chunk_gapfill_delete
        AFTER DELETE ON lcm_chunk_meta BEGIN
            DELETE FROM metadata WHERE key IN (
                'chunk_gapfill_scan:' || OLD.identity_hash,
                'chunk_policy_revision_through:' || OLD.identity_hash);
        END;
        CREATE TRIGGER IF NOT EXISTS lcm_chunk_gapfill_update
        AFTER UPDATE OF store_id, identity_hash, chunk_id, char_start, char_end ON lcm_chunk_meta BEGIN
            DELETE FROM metadata WHERE key IN (
                'chunk_gapfill_scan:' || OLD.identity_hash,
                'chunk_policy_revision_through:' || OLD.identity_hash,
                'chunk_gapfill_scan:' || NEW.identity_hash,
                'chunk_policy_revision_through:' || NEW.identity_hash);
        END;
        """
    )
    if has_messages:
        conn.executescript("""
        CREATE TRIGGER IF NOT EXISTS lcm_chunk_gapfill_message
        AFTER UPDATE OF role, content ON messages
        WHEN lower(trim(OLD.role)) IN ('user', 'assistant')
          OR lower(trim(NEW.role)) IN ('user', 'assistant')
          OR (OLD.role IS NOT NEW.role AND
              (lower(trim(OLD.role)) = 'tool' OR lower(trim(NEW.role)) = 'tool'))
          OR (lower(trim(OLD.role)) = 'tool' AND lower(trim(NEW.role)) = 'tool'
              AND (trim(COALESCE(OLD.content, ''), char(9,10,11,12,13,32)) = '')
                  != (trim(COALESCE(NEW.content, ''), char(9,10,11,12,13,32)) = ''))
        BEGIN
            DELETE FROM metadata WHERE key LIKE 'chunk_gapfill_scan:%'
                OR key LIKE 'chunk_policy_revision_through:%';
        END;
        """)


# The tables and indexes ``ensure_chunk_tables`` owns. Verified on chunk-corpus
# VectorStore init rather than trusting the ``chunk_vectors_v1`` marker alone —
# the same discipline as the embedding schema: a set marker over a dropped table
# is repaired rather than believed.
_REQUIRED_CHUNK_TABLES = (
    "lcm_chunk_meta",
    "lcm_chunk_vectors",
    # Sign-bit prescreen for the two-stage chunk KNN. Present on every chunk
    # schema (empty for float32 identities), populated only for int8 identities.
    "lcm_chunk_binary",
)
_REQUIRED_CHUNK_INDEXES = (
    "idx_lcm_chunk_meta_identity_embedded_at",
    "idx_lcm_chunk_meta_store",
)

_CHUNK_TABLE_SHAPES: dict[
    str, tuple[tuple[str, str, int, int, str | None], ...]
] = {
    "lcm_chunk_meta": (
        ("chunk_id", "TEXT", 0, 1, None),
        ("identity_hash", "TEXT", 0, 2, None),
        ("store_id", "INTEGER", 0, 0, None),
        ("chunk_index", "INTEGER", 0, 0, None),
        ("char_start", "INTEGER", 0, 0, None),
        ("char_end", "INTEGER", 0, 0, None),
        ("token_estimate", "INTEGER", 0, 0, None),
        ("embedded_at", "TEXT", 0, 0, None),
        ("archived", "INTEGER", 0, 0, "0"),
    ),
    "lcm_chunk_vectors": (
        ("chunk_id", "TEXT", 0, 1, None),
        ("identity_hash", "TEXT", 0, 2, None),
        ("vec", "BLOB", 1, 0, None),
    ),
    "lcm_chunk_binary": (
        ("chunk_id", "TEXT", 0, 1, None),
        ("identity_hash", "TEXT", 0, 2, None),
        ("bits", "BLOB", 1, 0, None),
    ),
}

_CHUNK_INDEX_SHAPES: dict[
    str, tuple[str, tuple[tuple[str, int], ...], str | None]
] = {
    "idx_lcm_chunk_meta_identity_embedded_at": (
        "lcm_chunk_meta",
        (("identity_hash", 0), ("embedded_at", 1)),
        "archived=0",
    ),
    "idx_lcm_chunk_meta_store": (
        "lcm_chunk_meta",
        (("store_id", 0),),
        None,
    ),
}


def chunk_schema_missing(conn: sqlite3.Connection) -> set[str]:
    """Return names of required chunk tables/indexes that do not exist.

    An empty set means the chunk schema is fully materialized; a non-empty set
    means the ``chunk_vectors_v1`` marker cannot be trusted on its own and
    ``ensure_chunk_tables`` must (re-)run to repair the gap.
    """
    present = {
        str(row[0])
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table', 'index')"
        ).fetchall()
    }
    required = set(_REQUIRED_CHUNK_TABLES) | set(_REQUIRED_CHUNK_INDEXES)
    return required - present


def verify_chunk_schema(conn: sqlite3.Connection) -> list[str]:
    """Return structural chunk-schema errors, mirroring ``verify_embedding_schema``.

    Missing objects are repaired by ``ensure_chunk_tables``; incompatible
    same-name objects are rejected before the ``chunk_vectors_v1`` marker is
    published so a wrong-shaped table cannot masquerade as a valid corpus.
    """
    errors = [f"missing object: {name}" for name in sorted(chunk_schema_missing(conn))]
    if errors:
        return errors

    for table, expected in _CHUNK_TABLE_SHAPES.items():
        actual = tuple(
            (
                str(row[1]),
                str(row[2]).upper(),
                int(row[3]),
                int(row[5]),
                None if row[4] is None else str(row[4]).lower(),
            )
            for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
        )
        if actual != expected:
            errors.append(f"malformed table: {table}")

    for index, (table, expected_columns, predicate) in _CHUNK_INDEX_SHAPES.items():
        index_shape = tuple(
            (
                None if row[2] is None else str(row[2]),
                int(row[3]),
                str(row[4]).upper(),
                int(row[5]),
            )
            for row in conn.execute(f"PRAGMA index_xinfo({index})").fetchall()
        )
        expected_shape = tuple(
            (column, desc, "BINARY", 1) for column, desc in expected_columns
        ) + ((None, 0, "BINARY", 0),)
        index_list = {
            str(row[1]): (int(row[2]), int(row[4]))
            for row in conn.execute(f"PRAGMA index_list({table})").fetchall()
        }
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'index' AND name = ?",
            (index,),
        ).fetchone()
        sql = " ".join(str(row[0] or "").lower().split()) if row else ""
        actual_predicate = None
        if " where " in sql:
            actual_predicate = re.sub(r"\s+", "", sql.split(" where ", 1)[1])
        unique, partial = index_list.get(index, (-1, -1))
        if (
            index_shape != expected_shape
            or unique != 0
            or partial != int(predicate is not None)
            or actual_predicate != predicate
        ):
            errors.append(f"malformed index: {index}")
    return sorted(set(errors))


ASSERTION_MIGRATION_STEP = "assertion_store_v1"

_ASSERTION_TABLE_COLUMNS: dict[str, frozenset[str]] = {
    "lcm_assertion_sources": frozenset({
        "source_store_id", "extraction_version", "source_content_sha256",
        "source_session_id", "source_role", "source_name", "source_timestamp",
        "candidate_digest", "assertion_count", "relation_count", "processed_at",
        "invalidated_at", "invalidation_reason",
    }),
    "lcm_assertions": frozenset({
        "assertion_id", "source_store_id", "extraction_version",
        "source_content_sha256", "subject_key", "predicate_key", "object_json",
        "value_text", "kind", "polarity", "strength", "scope_key",
        "speaker_role", "observed_at", "event_at", "valid_from", "valid_to",
        "source_span_start", "source_span_end", "source_quote", "confidence",
        "created_at",
    }),
    "lcm_assertion_relations": frozenset({
        "relation_id", "source_store_id", "extraction_version",
        "source_content_sha256", "from_assertion_id", "relation_type",
        "to_assertion_id", "source_span_start", "source_span_end",
        "source_quote", "confidence", "created_at",
    }),
}

_ASSERTION_INDEX_SHAPES: dict[
    str,
    tuple[str, tuple[tuple[str, int], ...], int, int, str | None],
] = {
    "idx_lcm_assertion_sources_current": (
        "lcm_assertion_sources",
        (("source_store_id", 0), ("extraction_version", 0)),
        1,
        1,
        "invalidated_atisnull",
    ),
    "idx_lcm_assertions_source": (
        "lcm_assertions",
        (
            ("source_store_id", 0),
            ("extraction_version", 0),
            ("source_content_sha256", 0),
        ),
        0,
        0,
        None,
    ),
    "idx_lcm_assertions_state": (
        "lcm_assertions",
        (
            ("subject_key", 0),
            ("predicate_key", 0),
            ("kind", 0),
            ("scope_key", 0),
            ("observed_at", 1),
        ),
        0,
        0,
        None,
    ),
    "idx_lcm_assertion_relations_source": (
        "lcm_assertion_relations",
        (
            ("source_store_id", 0),
            ("extraction_version", 0),
            ("source_content_sha256", 0),
        ),
        0,
        0,
        None,
    ),
    "idx_lcm_assertion_relations_from": (
        "lcm_assertion_relations",
        (("from_assertion_id", 0), ("relation_type", 0)),
        0,
        0,
        None,
    ),
    "idx_lcm_assertion_relations_to": (
        "lcm_assertion_relations",
        (("to_assertion_id", 0), ("relation_type", 0)),
        0,
        0,
        None,
    ),
}

_ASSERTION_TRIGGER_FRAGMENTS: dict[str, tuple[str, ...]] = {
    "lcm_assertion_source_insert_guard": (
        "before insert on lcm_assertion_sources",
        "from messages",
        "coalesce(m.observed_at, m.timestamp) = new.source_timestamp",
        "raise(abort, 'assertion source row is missing or metadata changed')",
    ),
    "lcm_assertion_row_insert_guard": (
        "before insert on lcm_assertions",
        "join lcm_assertion_sources",
        "substr(coalesce(m.content, ''), new.source_span_start + 1",
        "raise(abort, 'assertion source provenance mismatch')",
    ),
    "lcm_assertion_relation_insert_guard": (
        "before insert on lcm_assertion_relations",
        "from lcm_assertions",
        "join lcm_assertion_sources",
        "raise(abort, 'assertion relation provenance mismatch')",
    ),
    "lcm_assertion_message_update": (
        "after update of content on messages",
        "invalidation_reason = 'source_updated'",
    ),
    "lcm_assertion_message_delete": (
        "after delete on messages",
        "invalidation_reason = 'source_deleted'",
    ),
    "lcm_assertion_source_delete": (
        "after delete on lcm_assertion_sources",
        "delete from lcm_assertion_relations",
        "delete from lcm_assertions",
    ),
}


@lru_cache(maxsize=1)
def _assertion_schema_statements() -> dict[str, str]:
    """Keep initialization and schema verification on the same DDL contract."""
    schema_sql = """
        CREATE TABLE IF NOT EXISTS lcm_assertion_sources (
            source_store_id INTEGER NOT NULL,
            extraction_version TEXT NOT NULL
                CHECK(length(trim(extraction_version)) BETWEEN 1 AND 128),
            source_content_sha256 TEXT NOT NULL
                CHECK(length(source_content_sha256) = 64),
            source_session_id TEXT NOT NULL,
            source_role TEXT NOT NULL,
            source_name TEXT NOT NULL DEFAULT '',
            source_timestamp REAL NOT NULL,
            candidate_digest TEXT NOT NULL CHECK(length(candidate_digest) = 64),
            assertion_count INTEGER NOT NULL DEFAULT 0 CHECK(assertion_count >= 0),
            relation_count INTEGER NOT NULL DEFAULT 0 CHECK(relation_count >= 0),
            processed_at REAL NOT NULL DEFAULT (strftime('%s','now')),
            invalidated_at REAL,
            invalidation_reason TEXT,
            PRIMARY KEY(source_store_id, extraction_version, source_content_sha256),
            CHECK(
                (invalidated_at IS NULL AND invalidation_reason IS NULL)
                OR (invalidated_at IS NOT NULL AND length(trim(invalidation_reason)) > 0)
            )
        );

        CREATE UNIQUE INDEX IF NOT EXISTS idx_lcm_assertion_sources_current
            ON lcm_assertion_sources(source_store_id, extraction_version)
            WHERE invalidated_at IS NULL;

        CREATE TABLE IF NOT EXISTS lcm_assertions (
            assertion_id TEXT PRIMARY KEY CHECK(length(assertion_id) = 64),
            source_store_id INTEGER NOT NULL,
            extraction_version TEXT NOT NULL,
            source_content_sha256 TEXT NOT NULL CHECK(length(source_content_sha256) = 64),
            subject_key TEXT NOT NULL CHECK(length(trim(subject_key)) > 0),
            predicate_key TEXT NOT NULL CHECK(length(trim(predicate_key)) > 0),
            object_json TEXT NOT NULL,
            value_text TEXT NOT NULL DEFAULT '',
            kind TEXT NOT NULL CHECK(kind IN (
                'fact', 'event', 'preference', 'recommendation', 'commitment',
                'action', 'status', 'quotation'
            )),
            polarity TEXT NOT NULL CHECK(polarity IN ('positive', 'negative', 'unknown')),
            strength REAL CHECK(strength IS NULL OR (strength >= 0.0 AND strength <= 1.0)),
            scope_key TEXT NOT NULL DEFAULT '',
            speaker_role TEXT NOT NULL DEFAULT '',
            observed_at REAL NOT NULL,
            event_at REAL,
            valid_from REAL,
            valid_to REAL,
            source_span_start INTEGER NOT NULL CHECK(source_span_start >= 0),
            source_span_end INTEGER NOT NULL CHECK(source_span_end > source_span_start),
            source_quote TEXT NOT NULL,
            confidence REAL NOT NULL CHECK(confidence >= 0.0 AND confidence <= 1.0),
            created_at REAL NOT NULL DEFAULT (strftime('%s','now')),
            CHECK(valid_from IS NULL OR valid_to IS NULL OR valid_to > valid_from)
        );

        CREATE INDEX IF NOT EXISTS idx_lcm_assertions_source
            ON lcm_assertions(source_store_id, extraction_version, source_content_sha256);
        CREATE INDEX IF NOT EXISTS idx_lcm_assertions_state
            ON lcm_assertions(subject_key, predicate_key, kind, scope_key, observed_at DESC);

        CREATE TABLE IF NOT EXISTS lcm_assertion_relations (
            relation_id TEXT PRIMARY KEY CHECK(length(relation_id) = 64),
            source_store_id INTEGER NOT NULL,
            extraction_version TEXT NOT NULL,
            source_content_sha256 TEXT NOT NULL CHECK(length(source_content_sha256) = 64),
            from_assertion_id TEXT NOT NULL,
            relation_type TEXT NOT NULL CHECK(relation_type IN (
                'confirms', 'supersedes', 'contradicts', 'narrows', 'weakens',
                'reverses', 'cancels', 'fulfills', 'quotes'
            )),
            to_assertion_id TEXT NOT NULL,
            source_span_start INTEGER NOT NULL CHECK(source_span_start >= 0),
            source_span_end INTEGER NOT NULL CHECK(source_span_end > source_span_start),
            source_quote TEXT NOT NULL,
            confidence REAL NOT NULL CHECK(confidence >= 0.0 AND confidence <= 1.0),
            created_at REAL NOT NULL DEFAULT (strftime('%s','now')),
            CHECK(from_assertion_id <> to_assertion_id)
        );

        CREATE INDEX IF NOT EXISTS idx_lcm_assertion_relations_source
            ON lcm_assertion_relations(source_store_id, extraction_version, source_content_sha256);
        CREATE INDEX IF NOT EXISTS idx_lcm_assertion_relations_from
            ON lcm_assertion_relations(from_assertion_id, relation_type);
        CREATE INDEX IF NOT EXISTS idx_lcm_assertion_relations_to
            ON lcm_assertion_relations(to_assertion_id, relation_type);

        CREATE TRIGGER IF NOT EXISTS lcm_assertion_source_insert_guard
        BEFORE INSERT ON lcm_assertion_sources
        WHEN NOT EXISTS (
            SELECT 1 FROM messages AS m
            WHERE m.store_id = NEW.source_store_id
              AND m.session_id = NEW.source_session_id
              AND m.role = NEW.source_role
              AND m.source = NEW.source_name
              AND COALESCE(m.observed_at, m.timestamp) = NEW.source_timestamp
        )
        BEGIN
            SELECT RAISE(ABORT, 'assertion source row is missing or metadata changed');
        END;

        CREATE TRIGGER IF NOT EXISTS lcm_assertion_row_insert_guard
        BEFORE INSERT ON lcm_assertions
        WHEN NOT EXISTS (
            SELECT 1
            FROM messages AS m
            JOIN lcm_assertion_sources AS s
              ON s.source_store_id = NEW.source_store_id
             AND s.extraction_version = NEW.extraction_version
             AND s.source_content_sha256 = NEW.source_content_sha256
             AND s.invalidated_at IS NULL
            WHERE m.store_id = NEW.source_store_id
              AND NEW.source_span_end <= length(coalesce(m.content, ''))
              AND substr(
                    coalesce(m.content, ''),
                    NEW.source_span_start + 1,
                    NEW.source_span_end - NEW.source_span_start
                  ) = NEW.source_quote
        )
        BEGIN
            SELECT RAISE(ABORT, 'assertion source provenance mismatch');
        END;

        CREATE TRIGGER IF NOT EXISTS lcm_assertion_relation_insert_guard
        BEFORE INSERT ON lcm_assertion_relations
        WHEN NOT EXISTS (
            SELECT 1
            FROM messages AS m
            JOIN lcm_assertion_sources AS s
              ON s.source_store_id = NEW.source_store_id
             AND s.extraction_version = NEW.extraction_version
             AND s.source_content_sha256 = NEW.source_content_sha256
             AND s.invalidated_at IS NULL
            WHERE m.store_id = NEW.source_store_id
              AND NEW.source_span_end <= length(coalesce(m.content, ''))
              AND substr(
                    coalesce(m.content, ''),
                    NEW.source_span_start + 1,
                    NEW.source_span_end - NEW.source_span_start
                  ) = NEW.source_quote
              AND EXISTS (
                    SELECT 1
                    FROM lcm_assertions AS endpoint
                    JOIN lcm_assertion_sources AS endpoint_source
                      ON endpoint_source.source_store_id = endpoint.source_store_id
                     AND endpoint_source.extraction_version = endpoint.extraction_version
                     AND endpoint_source.source_content_sha256 = endpoint.source_content_sha256
                     AND endpoint_source.invalidated_at IS NULL
                    WHERE endpoint.assertion_id = NEW.from_assertion_id
                  )
              AND EXISTS (
                    SELECT 1
                    FROM lcm_assertions AS endpoint
                    JOIN lcm_assertion_sources AS endpoint_source
                      ON endpoint_source.source_store_id = endpoint.source_store_id
                     AND endpoint_source.extraction_version = endpoint.extraction_version
                     AND endpoint_source.source_content_sha256 = endpoint.source_content_sha256
                     AND endpoint_source.invalidated_at IS NULL
                    WHERE endpoint.assertion_id = NEW.to_assertion_id
                  )
        )
        BEGIN
            SELECT RAISE(ABORT, 'assertion relation provenance mismatch');
        END;

        CREATE TRIGGER IF NOT EXISTS lcm_assertion_message_update
        AFTER UPDATE OF content ON messages
        WHEN OLD.content IS NOT NEW.content
        BEGIN
            UPDATE lcm_assertion_sources
               SET invalidated_at = CAST(strftime('%s','now') AS REAL),
                   invalidation_reason = 'source_updated'
             WHERE source_store_id = OLD.store_id
               AND invalidated_at IS NULL;
        END;

        CREATE TRIGGER IF NOT EXISTS lcm_assertion_message_delete
        AFTER DELETE ON messages
        BEGIN
            UPDATE lcm_assertion_sources
               SET invalidated_at = CAST(strftime('%s','now') AS REAL),
                   invalidation_reason = 'source_deleted'
             WHERE source_store_id = OLD.store_id
               AND invalidated_at IS NULL;
        END;

        CREATE TRIGGER IF NOT EXISTS lcm_assertion_source_delete
        AFTER DELETE ON lcm_assertion_sources
        BEGIN
            DELETE FROM lcm_assertion_relations
             WHERE (
                    source_store_id = OLD.source_store_id
                AND extraction_version = OLD.extraction_version
                AND source_content_sha256 = OLD.source_content_sha256
             )
                OR from_assertion_id IN (
                    SELECT assertion_id FROM lcm_assertions
                     WHERE source_store_id = OLD.source_store_id
                       AND extraction_version = OLD.extraction_version
                       AND source_content_sha256 = OLD.source_content_sha256
                )
                OR to_assertion_id IN (
                    SELECT assertion_id FROM lcm_assertions
                     WHERE source_store_id = OLD.source_store_id
                       AND extraction_version = OLD.extraction_version
                       AND source_content_sha256 = OLD.source_content_sha256
                );
            DELETE FROM lcm_assertions
             WHERE source_store_id = OLD.source_store_id
               AND extraction_version = OLD.extraction_version
               AND source_content_sha256 = OLD.source_content_sha256;
        END;
        """
    statements = {}
    statement = ""
    for line in schema_sql.splitlines(keepends=True):
        statement += line
        if sqlite3.complete_statement(statement):
            match = re.match(
                r"\s*CREATE (?:TABLE|(?:UNIQUE )?INDEX|TRIGGER) IF NOT EXISTS (\w+)",
                statement,
            )
            assert match is not None
            statements[match[1]] = statement.strip()
            statement = ""
    assert not statement.strip()
    return statements


def ensure_assertion_tables(conn: sqlite3.Connection) -> None:
    """Materialize missing assertion objects; replace the source guard atomically."""
    statements = _assertion_schema_statements()
    guard = "lcm_assertion_source_insert_guard"

    def pending() -> list[str]:
        placeholders = ",".join("?" for _ in statements)
        existing = dict(conn.execute(
            f"SELECT name, sql FROM sqlite_master WHERE name IN ({placeholders})",
            tuple(statements),
        ).fetchall())
        # Only the source-time guard has an in-place upgrade. Other malformed
        # objects remain untouched and are rejected by verify_assertion_schema.
        return [
            name for name, sql in statements.items()
            if name not in existing or (
                name == guard
                and _normalize_trigger_sql(existing[name]) != _normalize_trigger_sql(sql)
            )
        ]

    if not pending():
        return
    # Do not use executescript here: its implicit commit would expose the gap
    # between the DROP and CREATE to concurrent assertion/FTS connections.
    conn.execute("BEGIN IMMEDIATE")
    try:
        # Another opener may have completed initialization while we waited.
        for name in pending():
            if name == guard:
                conn.execute(f"DROP TRIGGER IF EXISTS {guard}")
            conn.execute(statements[name])
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


@lru_cache(maxsize=1)
def _expected_assertion_schema_contract() -> tuple[
    dict[str, tuple[tuple[object, ...], ...]],
    dict[str, frozenset[str]],
    dict[str, str],
]:
    """Build the exact contract from this build's own idempotent DDL."""
    scratch = sqlite3.connect(":memory:")
    try:
        scratch.execute(
            """
            CREATE TABLE messages(
                store_id INTEGER PRIMARY KEY,
                session_id TEXT NOT NULL,
                source TEXT DEFAULT '',
                role TEXT NOT NULL,
                content TEXT,
                timestamp REAL NOT NULL
            )
            """
        )
        ensure_assertion_tables(scratch)
        table_shapes = {
            table: tuple(
                (
                    str(row[1]),
                    str(row[2]).upper(),
                    int(row[3]),
                    int(row[5]),
                    None if row[4] is None else str(row[4]).lower(),
                )
                for row in scratch.execute(f"PRAGMA table_info({table})")
            )
            for table in _ASSERTION_TABLE_COLUMNS
        }
        table_checks = {
            table: frozenset(_sql_check_expressions(str(row[0] or "")))
            for table in _ASSERTION_TABLE_COLUMNS
            if (
                row := scratch.execute(
                    "SELECT sql FROM sqlite_master WHERE type='table' AND name=?",
                    (table,),
                ).fetchone()
            )
        }
        trigger_sql = {
            str(row[0]): re.sub(r"\s+", "", str(row[1] or "").lower()).rstrip(";")
            for row in scratch.execute(
                "SELECT name, sql FROM sqlite_master "
                "WHERE type='trigger' AND name LIKE 'lcm_assertion%'"
            )
        }
        return table_shapes, table_checks, trigger_sql
    finally:
        scratch.close()


def verify_assertion_schema(conn: sqlite3.Connection) -> list[str]:
    """Return shape findings for the optional assertion tables and triggers."""
    findings: list[str] = []
    expected_table_shapes, expected_table_checks, expected_trigger_sql = (
        _expected_assertion_schema_contract()
    )
    present_assertion_tables = {
        str(row[0])
        for row in conn.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type='table' AND name LIKE 'lcm_assertion%'"
        )
    }
    present_assertion_indexes = {
        str(row[0])
        for row in conn.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type='index' AND name LIKE 'idx_lcm_assertion%'"
        )
    }
    present_assertion_triggers = {
        str(row[0])
        for row in conn.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type='trigger' AND name LIKE 'lcm_assertion%'"
        )
    }
    for table in sorted(present_assertion_tables - set(_ASSERTION_TABLE_COLUMNS)):
        findings.append(f"unexpected-table:{table}")
    for index in sorted(present_assertion_indexes - set(_ASSERTION_INDEX_SHAPES)):
        findings.append(f"unexpected-index:{index}")
    for trigger in sorted(present_assertion_triggers - set(_ASSERTION_TRIGGER_FRAGMENTS)):
        findings.append(f"unexpected-trigger:{trigger}")
    for table, expected_columns in _ASSERTION_TABLE_COLUMNS.items():
        row = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name = ?", (table,)
        ).fetchone()
        if row is None:
            findings.append(f"table:{table}")
            continue
        actual_columns = {
            str(column[1]) for column in conn.execute(f"PRAGMA table_info({table})")
        }
        for missing in sorted(expected_columns - actual_columns):
            findings.append(f"column:{table}.{missing}")
        for extra in sorted(actual_columns - expected_columns):
            findings.append(f"unexpected-column:{table}.{extra}")
        actual_shape = tuple(
            (
                str(column[1]),
                str(column[2]).upper(),
                int(column[3]),
                int(column[5]),
                None if column[4] is None else str(column[4]).lower(),
            )
            for column in conn.execute(f"PRAGMA table_info({table})")
        )
        sql_row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (table,)
        ).fetchone()
        actual_checks = frozenset(
            _sql_check_expressions(str(sql_row[0] if sql_row else ""))
        )
        if (
            actual_shape != expected_table_shapes[table]
            or actual_checks != expected_table_checks[table]
        ):
            findings.append(f"malformed table:{table}")

    for index, (
        table,
        expected_columns,
        expected_unique,
        expected_partial,
        expected_predicate,
    ) in (
        _ASSERTION_INDEX_SHAPES.items()
    ):
        row = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='index' AND name = ?", (index,)
        ).fetchone()
        if row is None:
            findings.append(f"index:{index}")
            continue
        actual_columns = tuple(
            (str(item[2]), int(item[3]))
            for item in conn.execute(f"PRAGMA index_xinfo({index})")
            if int(item[5]) == 1 and item[2] is not None
        )
        index_meta = {
            str(item[1]): (int(item[2]), int(item[4]))
            for item in conn.execute(f"PRAGMA index_list({table})")
        }
        sql_row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='index' AND name = ?", (index,)
        ).fetchone()
        sql = " ".join(str(sql_row[0] if sql_row else "").lower().split())
        actual_predicate = None
        if " where " in sql:
            actual_predicate = re.sub(r"\s+", "", sql.split(" where ", 1)[1]).rstrip(";")
        if (
            actual_columns != expected_columns
            or index_meta.get(index) != (expected_unique, expected_partial)
            or actual_predicate != expected_predicate
        ):
            findings.append(f"malformed index:{index}")

    for trigger, required_fragments in _ASSERTION_TRIGGER_FRAGMENTS.items():
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='trigger' AND name = ?",
            (trigger,),
        ).fetchone()
        if row is None:
            findings.append(f"trigger:{trigger}")
            continue
        normalized = re.sub(r"\s+", "", str(row[0] or "").lower()).rstrip(";")
        if (
            normalized != expected_trigger_sql.get(trigger, "")
            or any(
                re.sub(r"\s+", "", fragment.lower()).rstrip(";") not in normalized
                for fragment in required_fragments
            )
        ):
            findings.append(f"malformed trigger:{trigger}")
    return sorted(set(findings))


def mark_migration_step_complete(conn: sqlite3.Connection, step_name: str) -> None:
    ensure_migration_state_table(conn)
    conn.execute(
        """
        INSERT INTO lcm_migration_state(step_name, completed_at)
        VALUES(?, strftime('%s','now'))
        ON CONFLICT(step_name) DO UPDATE SET completed_at = excluded.completed_at
        """,
        (step_name,),
    )


STORE_UUID_METADATA_KEY = "store_uuid"


def ensure_store_uuid(conn: sqlite3.Connection) -> None:
    """Stamp a stable per-store id once (#1192); readers outside Hermes qualify ids with it.

    Hermes' migration chain never calls this, so a Hermes store stays byte-identical
    and the reader derives its id from the file identity instead. A writer that
    creates its own store may call it. The SELECT keeps a repeat call free of write
    locks (#622); OR IGNORE makes a racing second writer a no-op. Not a
    schema-version step: older builds simply ignore the extra metadata row.
    """
    if conn.execute(
        "SELECT 1 FROM metadata WHERE key = ?", (STORE_UUID_METADATA_KEY,)
    ).fetchone():
        return
    conn.execute(
        "INSERT OR IGNORE INTO metadata(key, value) VALUES(?, ?)",
        (STORE_UUID_METADATA_KEY, uuid.uuid4().hex),
    )


def read_store_uuid(conn: sqlite3.Connection) -> str:
    """Return the stamped store_uuid, or '' when absent; never creates anything."""
    if not conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='metadata'"
    ).fetchone():
        return ""
    row = conn.execute(
        "SELECT value FROM metadata WHERE key = ?", (STORE_UUID_METADATA_KEY,)
    ).fetchone()
    return str(row[0] or "") if row else ""


def set_schema_version(conn: sqlite3.Connection, version: int = SCHEMA_VERSION) -> None:
    ensure_metadata_table(conn)
    conn.execute(
        """
        INSERT INTO metadata(key, value)
        VALUES('schema_version', ?)
        ON CONFLICT(key) DO UPDATE SET value = excluded.value
        """,
        (str(version),),
    )


def get_existing_table_names(conn: sqlite3.Connection, names: Iterable[str]) -> set[str]:
    existing: set[str] = set()
    for name in names:
        row = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name = ?",
            (name,),
        ).fetchone()
        if row and row[0]:
            existing.add(row[0])
    return existing


def _database_path_for_connection(conn: sqlite3.Connection | None, fallback: str = "") -> str:
    if conn is None:
        return fallback
    try:
        rows = conn.execute("PRAGMA database_list").fetchall()
    except sqlite3.DatabaseError:
        return fallback
    for row in rows:
        if len(row) >= 3 and row[1] == "main" and row[2]:
            return str(row[2])
    return fallback


def inspect_lcm_schema_health(
    conn: sqlite3.Connection | None,
    *,
    database_path: str = "",
    required_tables: Iterable[str] = REQUIRED_CORE_TABLES,
) -> dict[str, object]:
    """Return read-only health metadata for the core LCM-X SQLite schema."""
    required = tuple(required_tables)
    resolved_path = _database_path_for_connection(conn, database_path)
    detail: dict[str, object] = {
        "database_path": resolved_path,
        "required_tables": list(required),
        "existing_tables": [],
        "missing_tables": [],
    }
    if conn is None:
        detail["error"] = "LCM store connection is not initialized"
        return detail

    try:
        rows = conn.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type='table'
            ORDER BY name
            """
        ).fetchall()
    except sqlite3.DatabaseError as exc:
        detail["error"] = str(exc)
        return detail

    existing = sorted(str(row[0]) for row in rows if row and row[0])
    existing_set = set(existing)
    missing = [name for name in required if name not in existing_set]
    detail["existing_tables"] = existing
    detail["missing_tables"] = missing
    return detail


def get_fts_shadow_table_names(table_name: str) -> list[str]:
    return [
        f"{table_name}_data",
        f"{table_name}_idx",
        f"{table_name}_docsize",
        f"{table_name}_config",
    ]


def quote_sql_identifier(identifier: str) -> str:
    if not identifier or not identifier.replace("_", "a").isalnum() or identifier[0].isdigit():
        raise ValueError(f"invalid SQL identifier: {identifier}")
    return f'"{identifier}"'


def _fts_needs_rebuild_structural(
    conn: sqlite3.Connection, spec: ExternalContentFtsSpec, *, _retry_schema: bool = True,
) -> bool:
    shadow_tables = get_fts_shadow_table_names(spec.table_name)
    existing_tables = get_existing_table_names(conn, [spec.table_name, *shadow_tables])
    if spec.table_name not in existing_tables:
        return True
    if any(name not in existing_tables for name in shadow_tables):
        return True

    try:
        info = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name = ?",
            (spec.table_name,),
        ).fetchone()
        sql = (info[0] if info else "") or ""
        normalized = sql.lower()
        if "virtual table" not in normalized or "using fts5" not in normalized:
            return True

        if spec.tokenize and not re.search(
            r"tokenize\s*=\s*[\"']" + re.escape(spec.tokenize) + r"[\"']", normalized
        ):
            return True

        columns = conn.execute(
            f"PRAGMA table_info({quote_sql_identifier(spec.table_name)})"
        ).fetchall()
        column_names = {row[1] for row in columns if len(row) > 1}
        if spec.indexed_column not in column_names:
            return True

        content_count = conn.execute(
            f"SELECT COUNT(*) FROM {quote_sql_identifier(spec.content_table)}"
        ).fetchone()[0]
        # For an external-content FTS5 table, ``COUNT(*) FROM <fts>`` reads
        # through to the content table (so it can never reveal a lagging index)
        # and is O(index size). The ``<fts>_docsize`` shadow table holds the
        # true indexed-document count and is a cheap ordinary-table count. Its
        # existence is already guaranteed by the shadow-table check above.
        docsize_table = f"{spec.table_name}_docsize"
        fts_count = conn.execute(
            f"SELECT COUNT(*) FROM {quote_sql_identifier(docsize_table)}"
        ).fetchone()[0]
        if int(content_count or 0) != int(fts_count or 0):
            return True
    except sqlite3.DatabaseError as exc:
        # A busy/locked snapshot is an availability problem, not FTS
        # corruption. Let the bounded caller transaction report it instead of
        # turning lock exhaustion into destructive repair.
        if _is_sqlite_lock_error(exc):
            raise
        # #1112: a racing schema change can make a healthy FTS5 connect fail.
        if _retry_schema and (
            getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_SCHEMA
            or "vtable constructor failed" in str(exc).lower()
        ):
            return _fts_needs_rebuild_structural(conn, spec, _retry_schema=False)
        return True

    return False


INTEGRITY_CHECK_INTERVAL_ENV = "LCM_FTS_INTEGRITY_CHECK_INTERVAL_HOURS"
DEFAULT_INTEGRITY_CHECK_INTERVAL_HOURS = 24.0


def _integrity_check_interval_hours() -> float:
    """Hours between startup FTS deep integrity-checks.

    ``0`` checks on every startup (previous behavior); a negative value never
    checks on startup (relies on structural checks + LIKE fallback + doctor).
    """
    raw = lcm_env_get(INTEGRITY_CHECK_INTERVAL_ENV)
    if raw is None:
        return DEFAULT_INTEGRITY_CHECK_INTERVAL_HOURS
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return DEFAULT_INTEGRITY_CHECK_INTERVAL_HOURS
    if not math.isfinite(value):
        # nan/inf would suppress startup checks indefinitely once a marker
        # exists; treat non-finite values as invalid.
        return DEFAULT_INTEGRITY_CHECK_INTERVAL_HOURS
    return value


def _integrity_marker_key(spec: ExternalContentFtsSpec) -> str:
    return f"fts_integrity_checked_at:{spec.table_name}"


def _load_integrity_checked_at(
    conn: sqlite3.Connection, spec: ExternalContentFtsSpec
) -> float | None:
    ensure_metadata_table(conn)
    row = conn.execute(
        "SELECT value FROM metadata WHERE key = ?",
        (_integrity_marker_key(spec),),
    ).fetchone()
    if not row or row[0] is None:
        return None
    try:
        return float(row[0])
    except (TypeError, ValueError):
        return None


def _record_integrity_checked(
    conn: sqlite3.Connection, spec: ExternalContentFtsSpec, *, now: float | None = None
) -> None:
    ensure_metadata_table(conn)
    current = time.time() if now is None else now
    conn.execute(
        """
        INSERT INTO metadata(key, value)
        VALUES(?, ?)
        ON CONFLICT(key) DO UPDATE SET value = excluded.value
        """,
        (_integrity_marker_key(spec), str(current)),
    )


def _should_run_integrity_check(
    conn: sqlite3.Connection, spec: ExternalContentFtsSpec, *, now: float | None = None
) -> bool:
    hours = _integrity_check_interval_hours()
    if hours == 0:
        return True
    if hours < 0:
        return False
    last = _load_integrity_checked_at(conn, spec)
    if last is None:
        return True
    current = time.time() if now is None else now
    return (current - last) >= hours * 3600.0


# --- Non-blocking startup integrity scan (issue #6 / #235) -----------------
#
# Even throttled, the O(index-size) FTS5 deep integrity-check still blocked the
# bind on every cache-miss (first bind + each interval expiry): ~2min on a cold
# production DB. When a deep check is due on the startup path we now run only the
# cheap structural check synchronously and dispatch the deep scan to a daemon
# thread that opens its OWN sqlite connection (never the store's — that
# connection is not safe to drive from another thread). The background scan does
# NOT rebuild: on corruption it records a ``fts_integrity_failed:<table>`` marker
# that ``/lcm doctor`` surfaces, pointing operators at the explicit repair path.

BACKGROUND_INTEGRITY_ENV = "LCM_FTS_INTEGRITY_BACKGROUND"

# A ``fts_integrity_scan_started_at`` metadata stamp older than this (seconds) is
# treated as a crashed scan, so a later bind re-dispatches instead of wedging
# forever behind a stamp no live thread will ever clear.
INTEGRITY_SCAN_STALE_SECONDS = 15 * 60.0

# The startup claim for a due deep scan waits at most this long for the write
# lock before skipping the scan for this open (#622).
INTEGRITY_SCAN_CLAIM_BUSY_TIMEOUT_MS = 50

# Guards the in-process registry and the one-scan-at-a-time decision below.
_integrity_scan_lock = threading.Lock()
# (db_path, table_name) -> daemon Thread. Exposed so tests can join a dispatched
# scan deterministically; entries are removed when the scan thread exits.
_integrity_scan_threads: dict[tuple[str, str], threading.Thread] = {}


def _background_integrity_enabled() -> bool:
    """Kill-switch: ``LCM_FTS_INTEGRITY_BACKGROUND=false`` restores the exact old
    synchronous integrity-check behavior on the startup path."""
    return _parse_bool_env(BACKGROUND_INTEGRITY_ENV, True, unknown=True, true_values=())


def _integrity_failed_key(spec: ExternalContentFtsSpec) -> str:
    return f"fts_integrity_failed:{spec.table_name}"


def _integrity_scan_started_key(spec: ExternalContentFtsSpec) -> str:
    return f"fts_integrity_scan_started_at:{spec.table_name}"


def _record_integrity_failed(
    conn: sqlite3.Connection,
    spec: ExternalContentFtsSpec,
    *,
    detail: str,
    now: float | None = None,
) -> None:
    ensure_metadata_table(conn)
    current = time.time() if now is None else now
    payload = json.dumps({"at": current, "detail": str(detail)[:2000]})
    conn.execute(
        """
        INSERT INTO metadata(key, value)
        VALUES(?, ?)
        ON CONFLICT(key) DO UPDATE SET value = excluded.value
        """,
        (_integrity_failed_key(spec), payload),
    )


def _clear_integrity_failed(conn: sqlite3.Connection, spec: ExternalContentFtsSpec) -> None:
    ensure_metadata_table(conn)
    conn.execute("DELETE FROM metadata WHERE key = ?", (_integrity_failed_key(spec),))


def load_integrity_failed(
    conn: sqlite3.Connection, spec: ExternalContentFtsSpec
) -> dict[str, object] | None:
    """Return ``{'at': float, 'detail': str}`` when a background scan flagged the
    index as corrupt, else ``None``. Used by ``/lcm doctor`` to surface the flag."""
    ensure_metadata_table(conn)
    row = conn.execute(
        "SELECT value FROM metadata WHERE key = ?",
        (_integrity_failed_key(spec),),
    ).fetchone()
    if not row or row[0] is None:
        return None
    try:
        data = json.loads(row[0])
        if isinstance(data, dict):
            return {"at": float(data.get("at") or 0.0), "detail": str(data.get("detail") or "")}
    except (TypeError, ValueError):
        pass
    return {"at": 0.0, "detail": str(row[0])}


def _load_scan_started_at(
    conn: sqlite3.Connection, spec: ExternalContentFtsSpec
) -> float | None:
    ensure_metadata_table(conn)
    row = conn.execute(
        "SELECT value FROM metadata WHERE key = ?",
        (_integrity_scan_started_key(spec),),
    ).fetchone()
    if not row or row[0] is None:
        return None
    try:
        return float(row[0])
    except (TypeError, ValueError):
        return None


def _record_scan_started(
    conn: sqlite3.Connection, spec: ExternalContentFtsSpec, *, now: float
) -> None:
    ensure_metadata_table(conn)
    conn.execute(
        """
        INSERT INTO metadata(key, value)
        VALUES(?, ?)
        ON CONFLICT(key) DO UPDATE SET value = excluded.value
        """,
        (_integrity_scan_started_key(spec), str(now)),
    )


def _clear_scan_started(
    conn: sqlite3.Connection,
    spec: ExternalContentFtsSpec,
    *,
    expected: float | None = None,
) -> None:
    if expected is None:
        ensure_metadata_table(conn)
        conn.execute(
            "DELETE FROM metadata WHERE key = ?", (_integrity_scan_started_key(spec),)
        )
    else:
        # Only clear our own stamp so a newer scan's stamp survives.
        conn.execute(
            "DELETE FROM metadata WHERE key = ? AND value = ?",
            (_integrity_scan_started_key(spec), str(expected)),
        )


def _run_background_integrity_scan(
    db_path: str, spec: ExternalContentFtsSpec, started_at: float
) -> None:
    """Daemon-thread body: deep-check ``spec`` on a private connection.

    Opens its own read/write connection for the scan (the FTS5 integrity-check is
    issued as an INSERT command that rolls back inside a savepoint, so it never
    mutates data, but it does require a writable handle) and a separate brief
    connection to stamp the result. On corruption it flags rather than rebuilds.
    """
    key = (db_path, spec.table_name)
    timeout = SQLITE_BUSY_TIMEOUT_MS / 1000.0
    claim_args = (_integrity_scan_started_key(spec), str(started_at))
    try:
        if not os.path.exists(db_path):
            return
        scan_conn = writer_connection(db_path, timeout=timeout, check_same_thread=False)
        try:
            scan_conn.execute(f"PRAGMA busy_timeout={SQLITE_BUSY_TIMEOUT_MS}")
            # Dispatch committed the claim in this database before starting the
            # thread, so a missing metadata table means the path now leads to a
            # different database (#3330): leave it to its initializer and create
            # nothing.
            if not get_existing_table_names(scan_conn, ("metadata",)):
                return
            # Record the claim again before scanning, without creating the
            # table. A repair that ran after dispatch (the throttled startup
            # trigger repair) cleared it; claiming again orders this scan after
            # that repair, so its pass may publish. A repair during the scan
            # clears the claim again, and the fence below keeps that pass out.
            # The value is the dispatch's, so the staleness window still counts
            # from dispatch and a crash mid-scan stays detectable cross-process.
            scan_conn.execute(
                """
                INSERT INTO metadata(key, value)
                VALUES(?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                claim_args,
            )
            scan_conn.commit()
            result = check_external_content_fts_integrity(scan_conn, spec)
        finally:
            scan_conn.close()

        meta_conn = writer_connection(db_path, timeout=timeout, check_same_thread=False)
        try:
            meta_conn.execute(f"PRAGMA busy_timeout={SQLITE_BUSY_TIMEOUT_MS}")
            status = result.get("status")
            # Fence the publish on our own scan-started stamp (compare-and-
            # swap): a repair that mutated triggers/index while this scan was
            # in flight DELETES the stamp, which invalidates the snapshot this
            # result was computed from. Publishing a stale 'pass' would restore
            # a fresh 24h marker over an index the repair just proved was
            # behind. Claim first, publish only if the claim succeeded, all in
            # ONE transaction so repair cannot interleave.
            meta_conn.execute("BEGIN IMMEDIATE")
            claim = meta_conn.execute(
                "DELETE FROM metadata WHERE key = ? AND value = ?",
                claim_args,
            )
            claimed = claim.rowcount == 1
            if status == "pass":
                # A 'pass' may publish ONLY when our claim survived: a repair
                # that mutated triggers/index while this scan was in flight
                # deletes the stamp, and a pass computed on the pre-repair
                # snapshot could restore a fresh 24h marker over an index that
                # went stale during the missing-trigger window.
                if claimed:
                    _record_integrity_checked(meta_conn, spec, now=started_at)
                    _clear_integrity_failed(meta_conn, spec)
            elif status == "fail":
                # A 'fail' publishes even when the claim was invalidated:
                # trigger recreation does not repair token drift, so the
                # evidence stays valid — and if a rebuild DID fix it, the next
                # verified-pass clear removes the flag properly. Erring toward
                # a recorded flag is the fail-safe direction.
                _record_integrity_failed(
                    meta_conn, spec, detail=result.get("detail", ""), now=started_at
                )
                logger.warning(
                    "Background FTS integrity-check found corruption in '%s': %s. "
                    "Run `/lcm doctor repair apply` to rebuild the index.",
                    spec.table_name,
                    result.get("detail", ""),
                )
            # 'unchecked' (e.g. a read-only DB): leave the throttle marker
            # unset so the next bind retries; do not stamp or flag.
            meta_conn.commit()
        finally:
            meta_conn.close()
    except Exception:  # pragma: no cover - defensive
        logger.exception(
            "Background FTS integrity-check for '%s' failed", spec.table_name
        )
        try:
            cleanup = writer_connection(db_path, timeout=timeout, check_same_thread=False)
            try:
                _clear_scan_started(cleanup, spec, expected=started_at)
                cleanup.commit()
            finally:
                cleanup.close()
        except sqlite3.DatabaseError:
            pass
    finally:
        with _integrity_scan_lock:
            if _integrity_scan_threads.get(key) is threading.current_thread():
                _integrity_scan_threads.pop(key, None)


def _dispatch_background_integrity_scan(
    conn: sqlite3.Connection, spec: ExternalContentFtsSpec, *, now: float | None = None
) -> bool:
    """Try to run the deep FTS integrity-check on a daemon thread.

    Returns ``True`` when the caller should NOT run the check synchronously —
    either a scan was dispatched here or one is already in flight (in-process, or
    in another process per a fresh ``fts_integrity_scan_started_at`` stamp), or
    the scan was skipped for this open because the claim could not get the lock.
    Returns ``False`` to fall back to the synchronous check (e.g. an in-memory or
    anonymous DB that cannot be reopened from another thread).
    """
    if background_db_workers_suppressed():
        return True
    db_path = _database_path_for_connection(conn)
    if not db_path or db_path == ":memory:":
        return False
    current = time.time() if now is None else now
    key = (db_path, spec.table_name)
    with _integrity_scan_lock:
        if background_db_workers_suppressed():
            return True
        existing = _integrity_scan_threads.get(key)
        if existing is not None and existing.is_alive():
            return True
        started = _load_scan_started_at(conn, spec)
        if started is not None and (current - started) < INTEGRITY_SCAN_STALE_SECONDS:
            # A recent scan (this or another process) owns this table; let it
            # stamp the marker. The bind returns fast without a duplicate scan.
            return True
        # Durably claim the scan cross-process BEFORE starting the thread. The
        # spawned thread stamps ``scan_started_at`` on its own connection, but
        # ``thread.start()`` returns before that stamp is committed — a second
        # process racing ``ensure_external_content_fts`` in that window would read
        # no stamp and dispatch a duplicate deep scan (F6). Writing the stamp here
        # under BEGIN IMMEDIATE closes that window. The claim waits only
        # briefly: this runs inside plugin register(), which Hermes abandons
        # after plugins.load_timeout_seconds (#622). When another writer (often
        # a running deep scan) holds the lock, skip the check for this open; the
        # marker stays due and a later open runs it.
        try:
            claim_conn = writer_connection(
                db_path,
                timeout=INTEGRITY_SCAN_CLAIM_BUSY_TIMEOUT_MS / 1000.0,
                check_same_thread=False,
            )
            try:
                claim_conn.execute(
                    f"PRAGMA busy_timeout={INTEGRITY_SCAN_CLAIM_BUSY_TIMEOUT_MS}"
                )
                claim_conn.execute("BEGIN IMMEDIATE")
                claim_conn.execute(f"PRAGMA busy_timeout={SQLITE_BUSY_TIMEOUT_MS}")
                _record_scan_started(claim_conn, spec, now=current)
                claim_conn.commit()
            finally:
                claim_conn.close()
        except sqlite3.DatabaseError:
            return True

        if background_db_workers_suppressed():
            return True
        thread = threading.Thread(
            target=_run_background_integrity_scan,
            args=(db_path, spec, current),
            name=f"lcm-fts-integrity-{spec.table_name}",
            daemon=True,
        )
        _integrity_scan_threads[key] = thread
        thread.start()
        return True


def join_background_integrity_scans(timeout: float | None = None) -> None:
    """Block until in-flight background integrity scans finish.

    Test/diagnostic helper so callers can deterministically observe the marker or
    failure flag a dispatched scan writes."""
    with _integrity_scan_lock:
        threads = list(_integrity_scan_threads.values())
    for thread in threads:
        thread.join(timeout)
    join_background_stem_backfills(timeout)


def _fts_needs_rebuild(
    conn: sqlite3.Connection,
    spec: ExternalContentFtsSpec,
    *,
    now: float | None = None,
    throttle: bool = False,
) -> bool:
    if _fts_needs_rebuild_structural(conn, spec):
        return True
    # Structurally sound: the FTS5 integrity-check is O(index size) and was the
    # dominant startup cost on large databases (issue #235). On the startup path
    # (``throttle=True``) skip it when already checked within the interval.
    # Explicit repair (e.g. ``/lcm doctor repair apply``) uses ``throttle=False``
    # so it always runs the deep check and can fix same-row-count drift that the
    # structural checks cannot see.
    if throttle and not _should_run_integrity_check(conn, spec, now=now):
        return False
    # The deep check is due. On the startup path, dispatch it to a background
    # thread so the bind returns immediately (issue #6); the scan flags any
    # corruption via metadata rather than rebuilding here. The kill-switch and
    # non-file DBs fall back to the exact old synchronous behavior below.
    if throttle and _background_integrity_enabled():
        if _dispatch_background_integrity_scan(conn, spec, now=now):
            return False
    result = check_external_content_fts_integrity(conn, spec)
    if result["status"] == "pass":
        _record_integrity_checked(conn, spec, now=now)
    return result["status"] == "fail"


# SQLite/FTS5 error substrings that denote genuine corruption or index drift
# (SQLITE_CORRUPT / SQLITE_NOTADB, and the FTS5 integrity-check's own
# ``checksum mismatch`` for same-row-count stale drift). Everything else a
# writable integrity-check can raise — SQLITE_BUSY / SQLITE_LOCKED "database is
# locked", timeouts — is transient and must classify as ``unchecked``, never
# ``fail`` (which records a corruption flag).
_FTS_CORRUPTION_SIGNATURES = (
    "malformed",
    "disk image",
    "not a database",
    "corrupt",
    "checksum mismatch",
)

# A single-quoted SQL string literal, with '' as the escaped quote.
_SQL_STRING_LITERAL_PATTERN = r"'(?:[^']|'')*'"


def _is_fts_corruption_error(detail: str) -> bool:
    lowered = detail.lower()
    return any(signature in lowered for signature in _FTS_CORRUPTION_SIGNATURES)


def check_external_content_fts_structure(
    conn: sqlite3.Connection,
    spec: ExternalContentFtsSpec,
) -> dict[str, str]:
    """Check tables, columns and row counts of the index. Reads only: it never takes SQLite's write lock.

    The savepoint makes it one snapshot (#3941): a message that another connection stores between counting the
    messages and counting the index rows is no broken index."""
    savepoint_sql = quote_sql_identifier(f"lcm_fts_structure_{spec.table_name}")
    try:
        conn.execute(f"SAVEPOINT {savepoint_sql}")
        try:
            broken = _fts_needs_rebuild_structural(conn, spec)
        finally:
            conn.execute(f"RELEASE {savepoint_sql}")
        if broken:
            return {"status": "fail", "detail": "structural repair needed"}
    except sqlite3.DatabaseError as exc:
        # The structural probe re-raises lock contention rather than reporting it
        # as corruption. This is a read-only DIAGNOSTIC boundary, so apply the
        # same rule the savepoint branch below already applies: a busy/locked
        # snapshot is 'unchecked', never 'fail'. Without this the background scan
        # loses its result and `/lcm doctor` reports a transient lock as FTS
        # corruption. Repair paths keep the raise: they reach
        # `_fts_needs_rebuild_structural` directly, not through here.
        if not _is_sqlite_lock_error(exc):
            raise
        return {"status": "unchecked", "detail": str(exc)}
    return {"status": "pass", "detail": "structure only"}


def check_external_content_fts_integrity(
    conn: sqlite3.Connection,
    spec: ExternalContentFtsSpec,
) -> dict[str, str]:
    """Run SQLite's FTS5 integrity-check for an external-content table.

    FTS5 exposes this as a special INSERT command. Wrap it in a savepoint and
    roll it back so diagnostics can verify the index without leaving any state
    behind on the shared connection.
    """

    structure = check_external_content_fts_structure(conn, spec)
    if structure["status"] != "pass":
        return structure

    savepoint = f"lcm_fts_integrity_{spec.table_name}"
    savepoint_sql = quote_sql_identifier(savepoint)
    try:
        conn.execute(f"SAVEPOINT {savepoint_sql}")
        conn.execute(
            f"INSERT INTO {quote_sql_identifier(spec.table_name)}({quote_sql_identifier(spec.table_name)}, rank) VALUES('integrity-check', 1)"
        )
    except sqlite3.DatabaseError as exc:
        try:
            conn.execute(f"ROLLBACK TO {savepoint_sql}")
            conn.execute(f"RELEASE {savepoint_sql}")
        except sqlite3.DatabaseError:
            pass
        detail = str(exc)
        lowered = detail.lower()
        if "readonly" in lowered or "read-only" in lowered:
            return {"status": "unchecked", "detail": detail}
        if _is_fts_corruption_error(detail):
            return {"status": "fail", "detail": detail}
        # A transient lock/busy/timeout — or any other non-corruption error — must
        # NOT be reported as corruption: the background scan would otherwise wedge
        # a false ``fts_integrity_failed`` flag (F3). Only an actual corruption
        # signature (malformed / disk image / not-a-database) fails the check.
        return {"status": "unchecked", "detail": detail}

    try:
        conn.execute(f"ROLLBACK TO {savepoint_sql}")
        conn.execute(f"RELEASE {savepoint_sql}")
    except sqlite3.DatabaseError as exc:
        return {"status": "fail", "detail": str(exc)}

    return {"status": "pass", "detail": "ok"}


def _drop_fts_table(conn: sqlite3.Connection, table_name: str) -> None:
    conn.execute(f"DROP TABLE IF EXISTS {quote_sql_identifier(table_name)}")
    for shadow_name in get_fts_shadow_table_names(table_name):
        conn.execute(f"DROP TABLE IF EXISTS {quote_sql_identifier(shadow_name)}")


def _extract_trigger_name(trigger_sql: str) -> str | None:
    match = re.search(
        r"CREATE\s+TRIGGER\s+(?:IF\s+NOT\s+EXISTS\s+)?(?:\"([^\"]+)\"|([A-Za-z_][A-Za-z0-9_]*))",
        trigger_sql,
        re.IGNORECASE | re.DOTALL,
    )
    if not match:
        return None
    return match.group(1) or match.group(2)


def _drop_fts_triggers(conn: sqlite3.Connection, trigger_sqls: Sequence[str]) -> None:
    for trigger_sql in trigger_sqls:
        trigger_name = _extract_trigger_name(trigger_sql)
        if trigger_name:
            conn.execute(f"DROP TRIGGER IF EXISTS {quote_sql_identifier(trigger_name)}")


def _drop_fts_artifacts(conn: sqlite3.Connection, spec: ExternalContentFtsSpec) -> None:
    _drop_fts_triggers(conn, spec.trigger_sqls)
    _drop_fts_table(conn, spec.table_name)


def _fts_tokenize_clause(spec: ExternalContentFtsSpec) -> str:
    return ", tokenize='" + spec.tokenize.replace("'", "''") + "'" if spec.tokenize else ""


def _create_stem_fts(conn: sqlite3.Connection, spec: ExternalContentFtsSpec) -> None:
    conn.execute(
        f"CREATE VIRTUAL TABLE IF NOT EXISTS {spec.table_name} USING fts5("
        f"content, content='messages', content_rowid='store_id'{_fts_tokenize_clause(spec)})"
    )
    for sql in spec.trigger_sqls:
        conn.execute(sql)


def _stem_metadata(conn: sqlite3.Connection, key: str, value: str | None = None) -> str:
    if value is not None:
        conn.execute("INSERT OR REPLACE INTO metadata(key, value) VALUES(?, ?)", (key, value))
    row = conn.execute("SELECT value FROM metadata WHERE key = ?", (key,)).fetchone()
    return str(row[0]) if row else ""


def _mark_stem_ready(conn: sqlite3.Connection) -> None:
    _stem_metadata(conn, "fts_stem_state", "ready")
    if not get_existing_table_names(conn, ["lcm_migration_state"]):
        logger.warning("Stem index ready; migration history table missing, skipping marker")
        return
    conn.execute(
        "INSERT OR IGNORE INTO lcm_migration_state(step_name, completed_at) "
        "VALUES('fts_stem_v1', strftime('%s','now'))"
    )


def ensure_message_stem_fts(conn: sqlite3.Connection, spec: ExternalContentFtsSpec) -> bool:
    """DDL and constant-size state checks only; never populate on the open path.

    Returns False when a busy writer deferred the work to the next open: the caller must not
    read the stem index on this handle, whose state may claim ``ready`` over missing triggers."""
    if conn.execute("PRAGMA query_only").fetchone()[0]:
        return True
    state = _stem_metadata(conn, "fts_stem_state")
    if (state in ("ready", "backfilling")
            and get_existing_table_names(conn, [spec.table_name])
            and not _fts_missing_triggers(conn, spec)):
        # Nothing to repair: a steady-state open takes no write lock (#622). A backfill still in
        # flight, or one skipped for low disk, is re-dispatched; the dispatch claims on its own.
        if state == "backfilling":
            dispatch_background_stem_backfill(conn, spec)
        return True
    previous_timeout = int(conn.execute("PRAGMA busy_timeout").fetchone()[0])
    try:
        with conn:
            # Acquire write ownership before any DDL: read-only handles skip the
            # optional index, and restored triggers commit with the reset flags.
            # The index is optional, so a busy writer gets a short wait, not the
            # open's full busy timeout (#622); the next open retries.
            conn.execute(f"PRAGMA busy_timeout={INTEGRITY_SCAN_CLAIM_BUSY_TIMEOUT_MS}")
            try:
                conn.execute("BEGIN IMMEDIATE")
            finally:
                conn.execute(f"PRAGMA busy_timeout={previous_timeout}")
            state = _stem_metadata(conn, "fts_stem_state")
            table_existed = bool(get_existing_table_names(conn, [spec.table_name]))
            missing = not table_existed or _fts_missing_triggers(conn, spec)
            _create_stem_fts(conn, spec)
            if missing and (state or table_existed):
                # Writes skipped the index while a trigger was absent, whatever the prior state; an
                # unreset backfill would skip those rows (their docsize exists) and still go ready.
                _stem_metadata(conn, "fts_stem_reset", "1")
                _stem_metadata(conn, "fts_stem_state", "backfilling")
            elif (state != "ready" and _stem_metadata(conn, "fts_stem_reset") != "1"
                  and not conn.execute("SELECT 1 FROM messages LIMIT 1").fetchone()):
                _mark_stem_ready(conn)
            elif not state:
                _stem_metadata(conn, "fts_stem_state", "backfilling")
    except sqlite3.OperationalError as exc:
        if _is_sqlite_lock_error(exc):
            logger.warning("Database busy: stem index initialization deferred to the next open")
            return False
        if "readonly" not in str(exc).lower() and "read-only" not in str(exc).lower():
            raise
        logger.info("Read-only database: skipping optional stem index initialization")
        return True
    if _stem_metadata(conn, "fts_stem_state") == "backfilling":
        dispatch_background_stem_backfill(conn, spec)
    return True


_stem_threads: dict[str, threading.Thread] = {}
_stem_lock = threading.Lock()


def _run_stem_backfill(db_path: str, spec: ExternalContentFtsSpec, stamp: str) -> None:
    try:
        with closing(writer_connection(db_path, timeout=30)) as conn:
            def disk_available() -> bool:
                if _check_disk_space(db_path):
                    return True
                logger.warning("Low disk space: stem backfill skipped")
                return False

            if not disk_available():
                return
            conn.execute("BEGIN IMMEDIATE")
            if _stem_metadata(conn, "fts_stem_reset") == "1":
                conn.execute("INSERT INTO messages_fts_stem(messages_fts_stem) VALUES('delete-all')")
                conn.execute("DELETE FROM metadata WHERE key='fts_stem_reset'")
            conn.commit()
            for _ in range(2):
                # Page by key, 1000 existing rows at a time: sparse or imported store_ids cost no
                # empty batches, so the run scales with the message count, not the id span.
                last = conn.execute("SELECT COALESCE(MIN(store_id), 1) - 1 FROM messages").fetchone()[0]
                while True:
                    end = conn.execute(
                        "SELECT MAX(store_id) FROM (SELECT store_id FROM messages WHERE store_id > ? "
                        "ORDER BY store_id LIMIT 1000)", (last,),
                    ).fetchone()[0]
                    if end is None:
                        break
                    if not disk_available():
                        return
                    conn.execute("BEGIN IMMEDIATE")
                    conn.execute(
                        "INSERT INTO messages_fts_stem(rowid, content) "
                        "SELECT store_id, content FROM messages WHERE store_id > ? AND store_id <= ? "
                        "AND NOT EXISTS (SELECT 1 FROM messages_fts_stem_docsize WHERE id=store_id)",
                        (last, end),
                    )
                    conn.commit()
                    time.sleep(0.03)
                    last = end
                if not disk_available():
                    return
                conn.execute("BEGIN IMMEDIATE")
                indexed = conn.execute("SELECT COUNT(*) FROM messages_fts_stem_docsize").fetchone()[0]
                total = conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
                if indexed == total and _stem_metadata(conn, "fts_stem_reset") != "1":
                    _mark_stem_ready(conn)
                    conn.commit()
                    return
                conn.commit()
            logger.warning("Stem backfill count mismatch; leaving state backfilling")
    except Exception:
        logger.exception("Background stem backfill failed; leaving state backfilling")
    finally:
        try:
            with closing(writer_connection(db_path, timeout=0.05)) as cleanup:
                cleanup.execute("DELETE FROM metadata WHERE key='fts_stem_claim' AND value=?", (stamp,))
                cleanup.commit()
        except sqlite3.Error:
            logger.warning("Could not clear stem backfill claim; it will expire")
        with _stem_lock:
            if _stem_threads.get(db_path) is threading.current_thread():
                _stem_threads.pop(db_path, None)


def dispatch_background_stem_backfill(conn: sqlite3.Connection, spec: ExternalContentFtsSpec) -> None:
    if background_db_workers_suppressed():
        return
    db_path = _database_path_for_connection(conn)
    if not db_path or db_path == ":memory:":
        return
    with _stem_lock:
        if background_db_workers_suppressed():
            return
        if db_path in _stem_threads and _stem_threads[db_path].is_alive():
            return
        stamp = str(time.time())
        try:
            with closing(writer_connection(db_path, timeout=INTEGRITY_SCAN_CLAIM_BUSY_TIMEOUT_MS / 1000)) as claim:
                claim.execute("BEGIN IMMEDIATE")
                previous = _stem_metadata(claim, "fts_stem_claim")
                if previous and float(stamp) - float(previous) < INTEGRITY_SCAN_STALE_SECONDS:
                    return
                _stem_metadata(claim, "fts_stem_claim", stamp)
                claim.commit()
        except sqlite3.Error:
            logger.warning("Stem backfill claim locked; skipped for this open")
            return
        if background_db_workers_suppressed():
            return
        thread = threading.Thread(target=_run_stem_backfill, args=(db_path, spec, stamp), daemon=True)
        _stem_threads[db_path] = thread
        thread.start()


def join_background_stem_backfills(timeout: float | None = None) -> None:
    with _stem_lock:
        threads = list(_stem_threads.values())
    for thread in threads:
        thread.join(timeout)


def join_background_db_workers_for_paths(db_paths: Iterable[str | Path], timeout: float) -> bool:
    """Join active FTS integrity scans and stem backfills for ``db_paths`` within one shared timeout."""
    targets: set[str] = set()
    for raw in db_paths:
        if not raw or str(raw) == ":memory:":
            continue
        targets.add(str(raw))
        try:
            targets.add(str(Path(raw).resolve()))
        except OSError:
            pass
    if not targets:
        return True
    deadline = time.monotonic() + max(0.0, float(timeout))
    threads: list[threading.Thread] = []
    all_checked = True
    if _integrity_scan_lock.acquire(timeout=max(0.0, deadline - time.monotonic())):
        try:
            for (scan_path, _table), thread in _integrity_scan_threads.items():
                if scan_path in targets and thread.is_alive():
                    threads.append(thread)
        finally:
            _integrity_scan_lock.release()
    else:
        all_checked = False
    if _stem_lock.acquire(timeout=max(0.0, deadline - time.monotonic())):
        try:
            for stem_path, thread in _stem_threads.items():
                if stem_path in targets and thread.is_alive():
                    threads.append(thread)
        finally:
            _stem_lock.release()
    else:
        all_checked = False
    for thread in threads:
        remaining = max(0.0, deadline - time.monotonic())
        thread.join(remaining)
    return all_checked and all(not thread.is_alive() for thread in threads)


def stem_index_status(conn: sqlite3.Connection | None) -> str:
    try:
        state = _stem_metadata(conn, "fts_stem_state")
        if state == "backfilling":
            indexed = conn.execute("SELECT COUNT(*) FROM messages_fts_stem_docsize").fetchone()[0]
            total = conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
            return f"backfilling {indexed}/{total}"
        return state or "absent"
    except (sqlite3.Error, AttributeError, TypeError):
        return "absent"


def _check_disk_space(db_path: str) -> bool:
    try:
        parent = os.path.dirname(os.path.abspath(db_path)) or "."
        return shutil.disk_usage(parent).free >= _MIN_DISK_SPACE_BYTES
    except (OSError, AttributeError):
        return True


def _fts_missing_triggers(conn: sqlite3.Connection, spec: ExternalContentFtsSpec) -> bool:
    expected = {
        trigger_name
        for trigger_name in (_extract_trigger_name(sql) for sql in spec.trigger_sqls)
        if trigger_name
    }
    if not expected:
        return False
    placeholders = ",".join("?" for _ in expected)
    rows = conn.execute(
        f"SELECT name FROM sqlite_master WHERE type='trigger' AND name IN ({placeholders})",
        tuple(sorted(expected)),
    ).fetchall()
    existing = {str(row[0]) for row in rows if row and row[0]}
    return bool(expected - existing)


def _normalize_trigger_sql(sql: str) -> str:
    """Canonicalize a CREATE TRIGGER statement for body comparison.

    SQLite stores a trigger's source with ``IF NOT EXISTS`` stripped and the
    trailing ``;`` removed, so a byte compare against the spec's SQL always
    mismatches. Normalize both sides (drop ``IF NOT EXISTS``, collapse
    whitespace, strip the terminator, casefold) so that the only differences
    which survive are real ones — e.g. a body that still references a column
    that has since been renamed.

    Quoted string literals are held out of every one of those steps. SQLite
    string values are not case-insensitive, and these triggers carry literals
    that are FTS5 commands (``VALUES('delete', ...)``), so lowercasing or
    reflowing inside quotes would make a genuinely drifted body compare equal
    and leave the broken trigger installed — the exact failure this detection
    exists to catch.
    """
    chunks: list[str] = []
    cursor = 0
    source = sql or ""
    for literal in re.finditer(_SQL_STRING_LITERAL_PATTERN, source):
        chunks.append(_normalize_trigger_sql_syntax(source[cursor:literal.start()]))
        chunks.append(literal.group(0))
        cursor = literal.end()
    chunks.append(_normalize_trigger_sql_syntax(source[cursor:]))
    return "".join(chunks).strip().rstrip(";").strip()


def _normalize_trigger_sql_syntax(text: str) -> str:
    """Normalize one non-literal span of a trigger statement."""
    text = re.sub(r"(?i)\bIF\s+NOT\s+EXISTS\s+", "", text)
    return re.sub(r"\s+", " ", text).lower()


def _fts_stale_triggers(conn: sqlite3.Connection, spec: ExternalContentFtsSpec) -> bool:
    """True if a trigger exists by name but its body has drifted from the spec.

    ``_fts_missing_triggers`` only checks existence by name, so a trigger left
    behind by an older schema passes that check while aborting every write to
    the content table at runtime.
    """
    for trigger_sql in spec.trigger_sqls:
        name = _extract_trigger_name(trigger_sql)
        if not name:
            continue
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='trigger' AND name = ?",
            (name,),
        ).fetchone()
        if row is None or row[0] is None:
            # Absent entirely — that is _fts_missing_triggers' job, not "stale".
            continue
        if _normalize_trigger_sql(str(row[0])) != _normalize_trigger_sql(trigger_sql):
            return True
    return False


def external_content_fts_needs_repair(conn: sqlite3.Connection, spec: ExternalContentFtsSpec) -> bool:
    return (
        _fts_needs_rebuild_structural(conn, spec)
        or _fts_missing_triggers(conn, spec)
        or _fts_stale_triggers(conn, spec)
    )


@contextmanager
def _fts_repair_ownership(conn: sqlite3.Connection):
    """Own the short FTS structural-repair transaction.

    Fresh startup connections are normally outside a transaction, so
    ``BEGIN IMMEDIATE`` serializes the structural recheck and all FTS DDL
    across independent processes. A caller that already owns a transaction
    gets a savepoint instead; committing that caller-owned transaction remains
    the historical behavior of the repair helper.
    """
    if conn.in_transaction:
        savepoint = quote_sql_identifier("lcm_fts_repair_ownership")
        conn.execute(f"SAVEPOINT {savepoint}")
        try:
            yield False
        except BaseException:
            try:
                conn.execute(f"ROLLBACK TO {savepoint}")
            finally:
                conn.execute(f"RELEASE {savepoint}")
            raise
        else:
            conn.execute(f"RELEASE {savepoint}")
        return

    previous_timeout = conn.execute("PRAGMA busy_timeout").fetchone()
    previous_timeout_ms = int(previous_timeout[0]) if previous_timeout else 0
    conn.execute(f"PRAGMA busy_timeout={SQLITE_BUSY_TIMEOUT_MS}")
    try:
        # A loser waits for the winner, then takes a current write snapshot and
        # rechecks the complete FTS state before deciding whether to repair.
        conn.execute("BEGIN IMMEDIATE")
        try:
            yield True
        except BaseException:
            conn.rollback()
            raise
        else:
            try:
                conn.commit()
            except BaseException:
                conn.rollback()
                raise
    finally:
        conn.execute(f"PRAGMA busy_timeout={previous_timeout_ms}")


def _fts_verified_pass(
    conn: sqlite3.Connection, spec: ExternalContentFtsSpec, *, now: float | None = None
) -> bool:
    """True only when the deep check RAN here, NOW, and returned 'pass'.

    'unchecked' (read-only handle, transient non-corruption error) proves
    nothing and must never authorize clearing ``fts_integrity_failed`` —
    and neither may a pass computed BEFORE the caller held the write lock
    (a background scan can record corruption in that window). Callers run
    this inside their own write transaction.
    """
    result = check_external_content_fts_integrity(conn, spec)
    if result.get("status") != "pass":
        return False
    _record_integrity_checked(conn, spec, now=now)
    return True


def repair_external_content_fts(
    conn: sqlite3.Connection,
    spec: ExternalContentFtsSpec,
    *,
    now: float | None = None,
    throttle: bool = False,
) -> dict[str, bool]:
    rebuilt = False
    degraded = False
    # Only a full structural REBUILD subsumes the deep check, so only that case
    # may skip it on the cheap startup path. A trigger-only defect must NOT skip
    # it: `_fts_needs_rebuild_structural` cannot see same-row-count token drift,
    # so skipping there would recreate the triggers, report success, and leave
    # the stale index in place with no background integrity scan dispatched and
    # (with background scans disabled) no synchronous rebuild either.
    structural_rebuild_needed = _fts_needs_rebuild_structural(conn, spec)
    deep_repair_needed = False
    if not structural_rebuild_needed or not throttle:
        # Preserve the cheap startup path and its background integrity-scan
        # behavior. Explicit repair remains unthrottled even when a structural
        # trigger repair is also needed, so same-row-count index drift is not
        # hidden behind the trigger-only path.
        deep_repair_needed = _fts_needs_rebuild(conn, spec, now=now, throttle=throttle)
        if not deep_repair_needed:
            # A trigger can disappear (or drift) after the initial complete-state
            # check. Return on the healthy fast path only while it is still
            # complete AND undrifted; any observed trigger repair must pass
            # through write ownership below.
            if not _fts_missing_triggers(conn, spec) and not _fts_stale_triggers(
                conn, spec
            ):
                # Clearing requires a VERIFIED PASS inside our own write
                # transaction — `not throttle` was not proof (an 'unchecked'
                # deep check is indistinguishable from a pass at this point,
                # and a pre-lock pass races the background scan's flag write).
                if not throttle:
                    if conn.in_transaction:
                        conn.commit()
                    conn.execute("BEGIN IMMEDIATE")
                    if _fts_verified_pass(conn, spec, now=now):
                        _clear_integrity_failed(conn, spec)
                conn.commit()
                return {
                    "rebuilt": False,
                    "degraded": False,
                    "triggers_recreated": False,
                }

    with _fts_repair_ownership(conn) as owns_transaction:
        # This is the decisive cross-process recheck. If another process won
        # while we waited, accept its complete table/shadow/trigger state and do
        # not drop or recreate it.
        winner_state_needs_repair = external_content_fts_needs_repair(conn, spec)
        owner_rebuild_needed = (
            _fts_needs_rebuild_structural(conn, spec) if winner_state_needs_repair else False
        )
        if not owner_rebuild_needed and deep_repair_needed:
            # Explicit repair (and synchronous startup when background scans are
            # disabled) must revalidate same-row-count token drift while owning
            # the write boundary. A repaired winner is accepted without a second
            # destructive rebuild.
            owner_rebuild_needed = _fts_needs_rebuild(
                conn, spec, now=now, throttle=False
            )
        if owner_rebuild_needed:
            # Use the shared helper: it selects the row whose schema is 'main'
            # (an ATTACHed schema can otherwise come first), length-checks the
            # row, and contains a PRAGMA failure instead of letting it abort the
            # repair transaction we currently own.
            db_file = _database_path_for_connection(conn)
            low_disk = bool(db_file and not _check_disk_space(db_file))
            if low_disk:
                logger.warning(
                    "Low disk space for FTS rebuild of '%s' (%d MB needed), degrading to LIKE search",
                    spec.table_name,
                    _MIN_DISK_SPACE_BYTES // (1024 * 1024),
                )
                _drop_fts_artifacts(conn, spec)
                degraded = True
            else:
                _drop_fts_table(conn, spec.table_name)
                conn.execute(
                    f"""
                    CREATE VIRTUAL TABLE {quote_sql_identifier(spec.table_name)} USING fts5(
                        {quote_sql_identifier(spec.indexed_column)},
                        content={quote_sql_identifier(spec.content_table)},
                        content_rowid={quote_sql_identifier(spec.content_rowid)}{_fts_tokenize_clause(spec)}
                    )
                    """
                )
                conn.execute(
                    f"INSERT INTO {quote_sql_identifier(spec.table_name)}({quote_sql_identifier(spec.table_name)}) VALUES('rebuild')"
                )
                rebuilt = True

        if degraded:
            # The degraded path already dropped the triggers along with the
            # index; recreating them here would reference a table that no longer
            # exists. Matches the historical early-return's `triggers_recreated`.
            triggers_were_missing = False
            triggers_were_stale = False
        else:
            triggers_were_missing = _fts_missing_triggers(conn, spec)
            triggers_were_stale = _fts_stale_triggers(conn, spec)
            if triggers_were_stale:
                # A stale trigger exists by name with a drifted body, so the
                # spec's bare `CREATE TRIGGER IF NOT EXISTS` would no-op and
                # leave the broken trigger in place. Drop first so the body is
                # guaranteed to be recreated fresh.
                _drop_fts_triggers(conn, spec.trigger_sqls)
            for trigger_sql in spec.trigger_sqls:
                conn.execute(trigger_sql)
        if rebuilt:
            # A freshly rebuilt index is known-consistent; record the marker so
            # the next startup can skip the deep integrity-check within the
            # interval.
            _record_integrity_checked(conn, spec, now=now)
        elif triggers_were_missing or triggers_were_stale:
            # A recreated trigger is EVIDENCE of an unindexed-write window:
            # while it was missing/drifted, same-row-count content changes
            # bypassed the index, which only the deep check can see. A fresh
            # marker would suppress that check for the rest of the interval,
            # so invalidate it — the next startup (or explicit repair) runs or
            # dispatches the deep check immediately.
            conn.execute(
                "DELETE FROM metadata WHERE key = ?", (_integrity_marker_key(spec),)
            )
        if rebuilt or triggers_were_missing or triggers_were_stale:
            # Any index/trigger mutation invalidates an IN-FLIGHT background
            # scan's claim: its result was computed against the pre-repair
            # snapshot, and its publish is CAS-fenced on this stamp — deleting
            # it here (inside the ownership transaction) makes a stale 'pass'
            # unpublishable over the repaired state.
            _clear_scan_started(conn, spec)
        # A completed repair resolves any prior background-scan corruption flag:
        # clear it in the SAME transaction that commits the rebuild so
        # `/lcm doctor` stops reporting issues-found (and the next self-healing
        # scan is not pushed out a full interval). Without this an explicit
        # `repair apply` left the flag stuck.
        #
        # But only a repair that VERIFIED integrity may clear. A rebuild is
        # known-consistent. Anything else must prove a pass HERE, inside the
        # ownership transaction — `not throttle` was not proof: an 'unchecked'
        # deep check (read-only handle, transient error) is indistinguishable
        # from a pass upstream, and the pre-lock deep check races the
        # background scan's flag write.
        if rebuilt:
            _clear_integrity_failed(conn, spec)
        elif not throttle and _fts_verified_pass(conn, spec, now=now):
            _clear_integrity_failed(conn, spec)

    if not owns_transaction:
        # Preserve the helper's historical behavior for callers that supplied an
        # already-active transaction while keeping the startup path's ownership
        # boundary isolated and rollback-safe.
        conn.commit()
    return {
        "rebuilt": rebuilt,
        "degraded": degraded,
        "triggers_recreated": triggers_were_missing or triggers_were_stale,
    }


def ensure_external_content_fts(
    conn: sqlite3.Connection, spec: ExternalContentFtsSpec, *, now: float | None = None
) -> None:
    # Startup path: throttle the deep integrity-check. Explicit repair callers
    # use ``repair_external_content_fts(..., throttle=False)`` for a forced check.
    repair_external_content_fts(conn, spec, now=now, throttle=True)


def run_versioned_migrations(conn: sqlite3.Connection) -> None:
    refuse_schema_version_too_new(conn)

    ensure_metadata_table(conn)
    ensure_migration_state_table(conn)

    refuse_schema_version_too_new(conn)
    current_version = get_schema_version(conn)
    initial_version = current_version
    if current_version < 2:
        mark_migration_step_complete(conn, "v2_external_content_fts_triggers")
        current_version = 2

    if current_version < 3:
        ensure_lifecycle_state_table(conn)
        mark_migration_step_complete(conn, "v3_lifecycle_state")
        current_version = 3
    else:
        ensure_lifecycle_state_table(conn)

    ensure_lifecycle_state_columns(conn)
    if current_version < 4:
        mark_migration_step_complete(conn, "v4_lifecycle_debt_columns")
        current_version = 4

    ensure_message_origin_columns(conn)
    if current_version < 5:
        mark_migration_step_complete(conn, "v5_message_conversation_id")
        current_version = 5

    # NOTE: the opt-in temporal-rollup tables are deliberately NOT created here.
    # Creating them would advance the core schema for every install (even with
    # the feature off) and make the DB unreadable by a base build. They are
    # created lazily by RollupStore on the enabled path via a NAMED migration
    # step (``temporal_rollups_v1``), independent of this numeric counter.
    # Embedding tables are intentionally NOT created here: they are an opt-in
    # feature materialized lazily by VectorStore (recorded via the named
    # ``embeddings_v1`` marker), so a disabled install stays at v5 with no
    # embedding tables and the numeric counter is free for the temporal train.
    # A current-schema open is read-only at the version-marker boundary. This
    # lets parallel engine clones coexist with legitimate WAL writers.
    if current_version != initial_version:
        set_schema_version(conn, current_version)
# Entity source records are preserved even when the feature is disabled.
ENTITY_MIGRATION_STEP = "entity_memory_v1"


@lru_cache(maxsize=1)
def _entity_schema_statements() -> dict[str, str]:
    sql = """
CREATE TABLE IF NOT EXISTS lcm_entities (
 entity_id TEXT PRIMARY KEY CHECK(length(entity_id)=36 AND substr(entity_id,1,4)='ent_' AND substr(entity_id,5) NOT GLOB '*[^0-9a-f]*'),
 scope_key TEXT NOT NULL, kind TEXT NOT NULL CHECK(kind IN ('person','agent','org','project','place','thing','topic','other')),
 display_name TEXT NOT NULL, status TEXT NOT NULL CHECK(status IN ('active','merged','forgotten')),
 merged_into TEXT, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS lcm_entity_aliases (
 alias_id INTEGER PRIMARY KEY AUTOINCREMENT, entity_id TEXT NOT NULL, scope_key TEXT NOT NULL,
 alias_norm TEXT NOT NULL, alias_display TEXT NOT NULL,
 alias_kind TEXT NOT NULL CHECK(alias_kind IN ('name','nickname','relation_phrase','platform_id')),
 owner_entity_id TEXT, source_store_ids TEXT NOT NULL CHECK(json_type(source_store_ids)='array'),
 created_at REAL NOT NULL, retired_at REAL);
CREATE TABLE IF NOT EXISTS lcm_entity_keys (
 key_id INTEGER PRIMARY KEY AUTOINCREMENT, subject_key TEXT NOT NULL, owner_entity_id TEXT,
 entity_id TEXT NOT NULL, method TEXT NOT NULL CHECK(method IN ('alias_match','override')),
 source_store_ids TEXT NOT NULL CHECK(json_type(source_store_ids)='array'), scope_key TEXT NOT NULL,
 created_at REAL NOT NULL, retired_at REAL);
CREATE TABLE IF NOT EXISTS lcm_memory_notes (
 note_id TEXT PRIMARY KEY CHECK(length(note_id)=37 AND substr(note_id,1,5)='note_' AND substr(note_id,6) NOT GLOB '*[^0-9a-f]*'),
 scope_key TEXT NOT NULL, entity_id TEXT, about_entity_id TEXT,
 kind TEXT NOT NULL CHECK(kind IN ('relationship','preference','fact','context','instruction','retraction','history')),
 text TEXT NOT NULL, asserted_by_entity_id TEXT,
 cites TEXT NOT NULL CHECK(json_type(cites)='array'),
 cites_file_revisions TEXT NOT NULL CHECK(json_type(cites_file_revisions)='array'),
 author TEXT NOT NULL CHECK(author IN ('agent','consolidator','user','host_memory_file','detector')),
 superseded_by TEXT, retracts_note_id TEXT, retracts_store_ids TEXT NOT NULL CHECK(json_type(retracts_store_ids)='array'),
 created_at REAL NOT NULL, CHECK(json_array_length(cites)>0 OR json_array_length(cites_file_revisions)>0));
CREATE TABLE IF NOT EXISTS lcm_memory_events (
 event_id INTEGER PRIMARY KEY AUTOINCREMENT, scope_key TEXT NOT NULL,
 op TEXT NOT NULL CHECK(op IN ('create_entity','add_alias','retire_alias','change_kind','merge','split','add_note','supersede_note','forget','override_key','undo','host_file_revision','restore_alias','set_entity_status')),
 payload_json TEXT NOT NULL, actor TEXT NOT NULL, created_at REAL NOT NULL,
 target_event_id INTEGER CHECK(target_event_id IS NULL OR op='undo'));
CREATE TABLE IF NOT EXISTS lcm_memory_host_file_revisions (
 revision_id TEXT PRIMARY KEY CHECK(length(revision_id)=36 AND substr(revision_id,1,4)='rev_' AND substr(revision_id,5) NOT GLOB '*[^0-9a-f]*'),
 scope_key TEXT NOT NULL, path TEXT NOT NULL, revision_sha TEXT NOT NULL, content_hash TEXT NOT NULL,
 captured_at REAL NOT NULL, profile_key TEXT NOT NULL);
CREATE UNIQUE INDEX IF NOT EXISTS idx_lcm_entity_platform_id ON lcm_entity_aliases(scope_key,alias_norm)
 WHERE alias_kind='platform_id' AND retired_at IS NULL;
CREATE UNIQUE INDEX IF NOT EXISTS idx_lcm_entity_key_active ON lcm_entity_keys(scope_key,subject_key,ifnull(owner_entity_id,'')) WHERE retired_at IS NULL;
CREATE UNIQUE INDEX IF NOT EXISTS idx_lcm_memory_host_file_rev_content ON lcm_memory_host_file_revisions(profile_key,path,content_hash);
CREATE TRIGGER IF NOT EXISTS lcm_memory_events_no_update BEFORE UPDATE ON lcm_memory_events
 BEGIN SELECT RAISE(ABORT, 'lcm_memory_events is append-only'); END;
CREATE TRIGGER IF NOT EXISTS lcm_memory_events_no_delete BEFORE DELETE ON lcm_memory_events
 BEGIN SELECT RAISE(ABORT, 'lcm_memory_events is append-only'); END;
"""
    statements, statement = {}, ""
    for line in sql.splitlines(keepends=True):
        statement += line
        if sqlite3.complete_statement(statement):
            name = re.search(r"(?:TABLE|INDEX|TRIGGER) IF NOT EXISTS (\w+)", statement)[1]
            statements[name] = statement.strip()
            statement = ""
    return statements


@lru_cache(maxsize=1)
def _expected_entity_schema_contract():
    with closing(sqlite3.connect(":memory:")) as scratch:
        for sql in _entity_schema_statements().values():
            scratch.execute(sql)
        return {name: (kind, _normalize_trigger_sql(sql)) for kind, name, sql in scratch.execute(
            "SELECT type,name,sql FROM sqlite_master WHERE sql IS NOT NULL AND name!='sqlite_sequence'")}


_ENTITY_TABLE_COLUMNS = {name: frozenset(re.findall(r"(?:^|[,\n])\s*(\w+) (?:TEXT|INTEGER|REAL)", sql))
                         for name, sql in _entity_schema_statements().items() if sql.startswith("CREATE TABLE")}
_ENTITY_INDEX_SHAPES = {name: sql for name, sql in _entity_schema_statements().items() if " INDEX " in sql}
_ENTITY_TRIGGER_FRAGMENTS = {name: ("lcm_memory_events is append-only",) for name, sql in
                             _entity_schema_statements().items() if sql.startswith("CREATE TRIGGER")}


def ensure_entity_tables(conn: sqlite3.Connection) -> None:
    statements = _entity_schema_statements()

    def pending():
        present = {row[0] for row in conn.execute("SELECT name FROM sqlite_master")}
        return [name for name in statements if name not in present]

    if not pending():
        return
    conn.execute("BEGIN IMMEDIATE")
    try:
        for name in pending():
            conn.execute(statements[name])
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


def verify_entity_schema(conn: sqlite3.Connection) -> list[str]:
    expected = _expected_entity_schema_contract()
    actual = {name: (kind, _normalize_trigger_sql(sql)) for kind, name, sql in conn.execute(
        "SELECT type,name,sql FROM sqlite_master WHERE name LIKE 'lcm_entit%' OR name LIKE 'lcm_memory_%' "
        "OR name LIKE 'idx_lcm_entit%' OR name LIKE 'idx_lcm_memory_%'")}
    return sorted([f"unexpected-{actual[name][0]}:{name}" for name in actual.keys() - expected.keys()]
                  + [f"{expected[name][0]}:{name}" for name in expected.keys() - actual.keys()]
                  + [f"malformed {expected[name][0]}:{name}" for name in expected.keys() & actual.keys()
                     if expected[name] != actual[name]])
