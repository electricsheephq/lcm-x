"""Private input handling and content-free output checks."""

import fcntl
import json
import os
import re
import sqlite3
import sys
from contextlib import closing, contextmanager
from functools import lru_cache
from hashlib import file_digest
from itertools import groupby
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


def leak_check(conn, queries, outputs, fixed=()):
    leak_scan((content for (content,) in conn.execute(
        "SELECT content FROM messages WHERE content IS NOT NULL"
    )), queries, outputs, fixed)


def query_values(value, fixed, field=None):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from query_values(item, fixed, key)
    elif isinstance(value, list):
        for item in value:
            yield from query_values(item, fixed, field)
    elif not (field == "hash" and value in fixed or field == "reasons" and json.dumps(value) in fixed):
        yield value if isinstance(value, str) else json.dumps(value)


def query_fields(output, fixed):
    if output.lstrip().startswith(("{", "[")):
        for line in output.split("\n"):
            if line.strip():
                yield from query_values(json.loads(line), fixed)
    else:
        labels = (r"Reading \| Off \| On \| Bar \| Result|Reach [RD]|D short bands|Cut without targets \(indices\)|"
                  r"Enough data|Help|Harm|Time, (?:cut queries \(p95\)|other queries \(median\))|Four at once")
        table = re.sub(rf"(?m)^\| (?:{labels}) \|", "|", output)
        yield re.sub(r"(?m)^Rule SHA-256 ([0-9a-f]{64})$", lambda hit: "" if hit[1] in fixed else hit[0], table)


def leak_scan(messages, queries, outputs, fixed=()):
    """Index public windows, then scan stored messages once."""
    windows = set()
    fixed_words = re.compile("|".join(map(re.escape, sorted(set(fixed), key=lambda word: (-len(word), word)))))
    for output in outputs:
        fields = tuple(query_fields(output, fixed)) if queries else ()
        for query in queries:
            escaped = tuple(json.dumps(query, ensure_ascii=ascii_only)[1:-1] for ascii_only in (True, False))
            if any(query in field or any(value in field for value in escaped) for field in fields):
                raise RehearsalError("output failed query leak check")
        exempt = (i for hit in fixed_words.finditer(output) for i in range(hit.start(), hit.end() - 19))
        skip = next(exempt, -1)
        for start in range(len(output) - 19):
            if start == skip:
                skip = next(exempt, -1)
            else:
                windows.add(output[start:start + 20])
    if not windows:
        return
    prefixes = sorted({window[:4] for window in windows})
    pattern = re.compile("|".join(re.escape(first) + "(?:" + "|".join(re.escape(p[1:]) for p in group) + ")"
                                  for first, group in groupby(prefixes, key=lambda prefix: prefix[0])))

    @lru_cache(maxsize=32)
    def leaks(text):
        pos = 0
        while match := pattern.search(text, pos):
            start = match.start()
            if text[start:start + 20] in windows:
                return True
            pos = start + 1
        return False

    for content in messages:
        if isinstance(content, str) and leaks(content):
            raise RehearsalError("output failed stored-message leak check")
