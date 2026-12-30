"""What is prepared for a chat, in a small file beside the database, so that a restart doesn't lose it (#3439).

One JSON file per chat in ``<database>.prepared``. It holds text of the chat, so only its owner can read it, and it goes
when a session is deleted. It may go at any other moment too: without it the background prepares again."""

from __future__ import annotations

import hashlib
import errno
import json
import logging
import os
import re
import sqlite3
import time
from contextlib import closing, suppress
from dataclasses import asdict
from datetime import date
from pathlib import Path

from .store import register_session_purge
from .summary_stamps import DateAudit

logger = logging.getLogger(__name__)

_FORMAT = 2  # A topic could have guided format 1 summaries without being part of the route fingerprint.
_PASSES = {errno.EMFILE, errno.ENFILE, errno.EAGAIN, errno.EBUSY, errno.ENOMEM, errno.EIO}  # errors that can end by themselves
_OUR_NAMES = re.compile(r"[0-9a-f]{32}\.(json|\d+\.tmp)")  # what ``_file`` and ``save`` make; a folder of this name can be somebody's


def folder(db_path) -> Path:
    """Beside the real file, as SQLite does with its own: the deletion of a session only knows that place."""
    return Path(f"{os.path.realpath(db_path)}.prepared")


def _file(db_path, conversation_id: str) -> Path:
    return folder(db_path) / f"{hashlib.sha256(conversation_id.encode('utf-8')).hexdigest()[:32]}.json"


def save(db_path, conversation_id: str, leaves, merges, quiet: bool = False) -> bool:
    """Replace the chat's file as a whole; with nothing prepared there is none. False: it couldn't be written."""
    if str(db_path) == ":memory:":
        return True
    path = _file(db_path, conversation_id)
    try:
        if not leaves and not merges:
            path.unlink(missing_ok=True)
            return True
        path.parent.mkdir(mode=0o700, exist_ok=True)
        text = json.dumps({
            "format": _FORMAT, "leaves": [asdict(leaf) for leaf in leaves], "merges": [asdict(merge) for merge in merges],
        }, ensure_ascii=False, default=date.isoformat)
        temporary = path.with_suffix(f".{os.getpid()}.tmp")
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8", errors="surrogatepass") as handle:
            handle.write(text)
        os.replace(temporary, path)
        if not _still_stored(db_path, leaves, merges):
            path.unlink(missing_ok=True)
    except (OSError, ValueError, TypeError) as exc:
        if not quiet:
            logger.warning("LCM could not keep its prepared summaries for a restart: %s", type(exc).__name__)
        return False
    return True


def written_at(db_path, conversation_id: str):
    """When the chat's file was written; None when there is none."""
    try:
        return _file(db_path, conversation_id).stat().st_mtime_ns
    except OSError:
        return None


def _still_stored(db_path, leaves, merges) -> bool:
    """False if the messages or summaries were deleted while the file was being written, also by another process."""
    first = [("messages", "store_id", leaf.covered_store_ids[0]) for leaf in leaves]
    first += [("summary_nodes", "node_id", merge.source_ids[0]) for merge in merges]
    try:
        with closing(sqlite3.connect(f"{Path(db_path).resolve().as_uri()}?mode=ro", uri=True, timeout=1)) as conn:
            return all(conn.execute(f"SELECT 1 FROM {table} WHERE {column} = ?", (row_id,)).fetchone()
                       for table, column, row_id in first)
    except sqlite3.Error:
        return True  # unknown; the next start checks each of them


def load(db_path, conversation_id: str) -> tuple[list[dict], list[dict]]:
    """The fields of the saved leaves and merges; nothing when there is no file or it is of no use. An error that can
    end by itself, as with too many open files, goes to the caller."""
    path = _file(db_path, conversation_id)
    try:
        for left in path.parent.glob(f"{path.stem}.*.tmp"):  # a write that a crash cut off
            if _OUR_NAMES.fullmatch(left.name) and time.time() - left.stat().st_mtime > 60:
                left.unlink(missing_ok=True)
        saved = json.loads(path.read_text(encoding="utf-8", errors="surrogatepass"))
        if saved["format"] != _FORMAT:
            return [], []
        leaves, merges = [_tuples(leaf) for leaf in saved["leaves"]], [_tuples(merge) for merge in saved["merges"]]
        for leaf in leaves:
            if leaf.get("date_audit"):
                audit = leaf["date_audit"]
                leaf["date_audit"] = DateAudit(audit["seen"], tuple(map(date.fromisoformat, audit["unsourced"])))
        return leaves, merges
    except FileNotFoundError:
        return [], []
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        if isinstance(exc, OSError) and exc.errno in _PASSES:
            raise
        logger.warning("LCM could not read its prepared summaries: %s", type(exc).__name__)
        return [], []


def _tuples(fields: dict) -> dict:
    def convert(value):
        return tuple(map(convert, value)) if isinstance(value, list) else value
    return {name: convert(value) for name, value in fields.items()}


def clear(db_path, surviving=None) -> None:
    """Drop the files of all chats of this database, and nothing else that lies there."""
    if folder(db_path).is_dir():
        for file in folder(db_path).iterdir():
            if _OUR_NAMES.fullmatch(file.name):
                if surviving is not None and file.suffix == ".json":
                    with suppress(ValueError, KeyError, TypeError):
                        data = json.loads(file.read_text(encoding="utf-8", errors="surrogatepass"))
                        if all(surviving.execute(f"SELECT 1 FROM {table} WHERE {column}=?", (i,)).fetchone()
                               for group, field, table, column in (
                                   ("leaves", "covered_store_ids", "messages", "store_id"),
                                   ("merges", "source_ids", "summary_nodes", "node_id"))
                               for piece in data[group] for i in piece[field]):
                            continue
                file.unlink(missing_ok=True)


def _purge(conn, _sessions_sql, _args) -> None:
    """A session is deleted: drop what is prepared for all chats, the others prepare again. If a file can't be deleted,
    the deletion fails as a whole; nobody is told that a text is gone while it isn't."""
    from .leaf_prep import forget  # this module is imported by it

    for _, name, path in conn.execute("PRAGMA database_list").fetchall():
        if name == "main" and path:
            forget(path)


def _purge_again(conn) -> None:
    """Another process that wrote its file before the deletion was stored still saw the messages, and kept it."""
    try:
        _purge(conn, "", ())
    except OSError as exc:
        logger.warning("LCM could not delete its prepared summaries: %s", type(exc).__name__)


_purge.after_commit = _purge_again
register_session_purge("prepared_summaries", _purge)
