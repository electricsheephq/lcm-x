"""Resolve a recorded Hermes message key against one LCM store."""

import hashlib
import logging
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Callable

from .db_bootstrap import read_existing_schema_version
from .readonly_store import MIN_SCHEMA_VERSION, open_readonly_connection

logger = logging.getLogger(__name__)

_MAX_KEY_LENGTH = 1_000_000  # Reject oversized inputs before splitting.
_MAX_STAMP_MS = 253_402_300_799_999  # End of year 9999 in UTC.
_SKEW_MS = 5_000
_DAY_MS = 86_400_000
_ROW_LIMIT = 5_000
_QUERY = """
    SELECT store_id, role, content
    FROM messages INDEXED BY idx_msg_session_ts
    WHERE session_id = ? AND timestamp BETWEEN ? AND ?
    ORDER BY timestamp {order}, store_id {order}
    LIMIT ?
"""


def _parse_key(key: str) -> tuple[str, str, int, str] | None:
    if not isinstance(key, str) or len(key) >= _MAX_KEY_LENGTH or not key.startswith("hermes:"):
        return None
    fields = key[7:].rsplit(":", 3)
    if len(fields) != 4:
        return None
    session_id, digest, stamp, direction = fields
    if not session_id or direction not in ("b", "a"):
        return None
    if not re.fullmatch(r"[0-9a-f]{12}", digest) or not re.fullmatch(r"[0-9]{1,15}", stamp):
        return None
    stamp_ms = int(stamp)
    if stamp_ms > _MAX_STAMP_MS:
        return None
    return session_id, digest, stamp_ms, direction


def resolve_message_key(
    db_path: str | Path, key: str, check_owner: Callable[[str, sqlite3.Connection], None],
) -> str | None:
    """Return the first eligible match in the key's scan order. ``check_owner`` raises for a store of another profile."""
    parsed = _parse_key(key)
    if parsed is None:
        return None
    session_id, digest, stamp_ms, direction = parsed
    if direction == "b":
        before, after, order = _SKEW_MS, _DAY_MS, "ASC"
    else:
        before, after, order = _DAY_MS, _SKEW_MS, "DESC"
    bounds = ((stamp_ms - before) / 1000, (stamp_ms + after) / 1000)
    try:
        path = Path(db_path).resolve()  # SQLite keeps the -wal and -shm beside a link's target.
        with closing(open_readonly_connection(path, timeout=0.5)) as conn:
            check_owner(str(path), conn)
            if read_existing_schema_version(conn) < MIN_SCHEMA_VERSION:
                logger.debug("Message key lookup unavailable")
                return None
            rows = conn.execute(_QUERY.format(order=order), (session_id, *bounds, _ROW_LIMIT))
            for count, (store_id, role, content) in enumerate(rows, start=1):
                text = role + "\n" + (content if content is not None else "")
                if hashlib.sha256(text.encode("utf-8")).hexdigest()[:12] == digest:
                    return f"lcm:{store_id}"
                if count == _ROW_LIMIT:
                    logger.debug("Message key lookup reached its row limit")
    except (sqlite3.Error, OSError, RuntimeError, TypeError, ValueError):
        logger.debug("Message key lookup unavailable")
    return None
