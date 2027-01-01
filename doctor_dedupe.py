"""`/lcm doctor dedupe`: report and mark exact copies of stored messages. Nothing is deleted."""

from contextlib import closing
import json
import sqlite3

from .message_copy import copy_census, mark_copies


def _read_only_uri(engine):
    from .retrieval_core import _store_resolved_db_path

    return _store_resolved_db_path(engine._store).as_uri() + "?mode=ro"


def _doctor_dedupe_text(engine):
    lines = ["LCM doctor dedupe"]
    try:
        with closing(sqlite3.connect(_read_only_uri(engine), uri=True)) as conn:
            conn.execute("BEGIN")
            census = copy_census(conn)
        lines.extend(f"{key}: {json.dumps(value, ensure_ascii=False)}" for key, value in census.items())
        lines.append("Run /lcm doctor dedupe mark to backfill copy markers.")
    except sqlite3.Error as exc:
        lines.extend(("status: error", f"error: {exc}"))
    return "\n".join(lines)


def _doctor_dedupe_mark_text(engine):
    lines = ["LCM doctor dedupe mark"]
    try:
        result = mark_copies(engine._store, time_budget_s=20)
        lines.extend(f"{key}: {json.dumps(value)}" for key, value in result.items())
        if not result["complete"]:
            lines.append("Run /lcm doctor dedupe mark again to resume.")
    except sqlite3.Error as exc:
        lines.extend(("status: error", f"error: {exc}"))
    return "\n".join(lines)
