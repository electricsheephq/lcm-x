"""Private input handling and content-free output checks."""

import fcntl
import os
import sqlite3
import sys
from contextlib import closing, contextmanager
from hashlib import file_digest
from pathlib import Path
from threading import Event

PRIVATE = "private-queries.json"
COPY = "private-store.sqlite3"
# SQLite's rollback-mode RESERVED_BYTE. Hold a shared OS lock on it while the
# read-only connection is open so a separate writer cannot start a transaction.
RESERVED_BYTE = 0x40000001


class RehearsalError(Exception):
    """Fixed diagnostic chosen by the instrument, safe to report."""


class NetworkBlocked(RehearsalError):
    def __init__(self):
        super().__init__("socket attempt blocked")


class SocketGuard:
    def __init__(self):
        self.attempted = Event()

    def install(self):
        sys.addaudithook(self.audit)
        return self

    def audit(self, event, _args):
        if event.startswith("socket."):
            self.attempted.set()
            raise NetworkBlocked

    def check(self):
        # The recall path can catch provider failures. A blocked socket still
        # invalidates the run even when the product produced a response.
        if self.attempted.is_set():
            raise NetworkBlocked


def stat_signature(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def refuse_live(path):
    home = Path(os.environ.get("HERMES_HOME") or Path.home() / ".hermes").resolve()
    for parent in path.parents:
        if parent == home or parent.name in {".hermes", "profiles"} or (parent / "config.yaml").exists():
            raise RehearsalError("source is in a possible live profile directory")
    if any(path.with_name(path.name + suffix).exists() for suffix in ("-wal", "-shm", "-journal")):
        raise RehearsalError("source has SQLite sidecars; use a closed, standalone snapshot")


@contextmanager
def source_store(path):
    path = path.resolve(strict=True)
    refuse_live(path)
    with path.open("rb") as file:
        try:
            fcntl.lockf(file, fcntl.LOCK_SH | fcntl.LOCK_NB, 1, RESERVED_BYTE)
        except BlockingIOError:
            raise RehearsalError("source has an active SQLite writer") from None
        before = stat_signature(os.fstat(file.fileno()))
        refuse_live(path)
        # Immutable mode prevents SQLite creating WAL sidecars for a clean
        # database whose header is still marked WAL. Check for changes anyway.
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True, timeout=0)) as conn:
            yield conn, file
            refuse_live(path)
            if before != stat_signature(path.stat()):
                raise RehearsalError("source changed during the operation")


def source_digest(file):
    file.seek(0)
    return file_digest(file, "sha256").hexdigest()


def backup(source, destination, expected):
    with source_store(source) as (original, file):
        if source_digest(file) != expected:
            raise RehearsalError("source changed since draw")
        with private_file(destination), closing(sqlite3.connect(destination)) as copied:
            original.backup(copied)


def private_file(path):
    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    return os.fdopen(descriptor, "w", encoding="utf-8")
