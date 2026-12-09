"""Resumable doctor backfill and read-only census of exact message copies."""

import hashlib
import json
import time

from .store import (
    MESSAGE_COPY_TABLE,
    ensure_message_copy_table,
    hidden_copy_clause,
    message_copy_table_exists,
    same_message_copy_sql,
)


def _encode_blob(value):
    # Legacy SQLite BLOB values are distinct from text and have no native JSON type.
    if isinstance(value, bytes):
        return {"blob_hex": value.hex()}
    raise TypeError(f"unsupported stored message value: {type(value).__name__}")


def content_hash(role, content, tool_call_id, tool_calls, tool_name) -> str:
    encoded = json.dumps(
        [role, content, tool_call_id, tool_calls, tool_name],
        ensure_ascii=False, separators=(",", ":"), default=_encode_blob,
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def copy_key(session_id, conversation_id, source, sender_id, sender_source, digest) -> str:
    """The marking lookup key: the copy scope plus the content hash. Columns are still compared live."""
    encoded = json.dumps([session_id, conversation_id, source, sender_id, sender_source, digest],
                         ensure_ascii=False, separators=(",", ":"), default=_encode_blob)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _prune_orphan_markers(store, chunk=1000):
    """An older release deletes rows without their markers; drop markers whose own row is gone.

    The orphans are found with a plain read (no write lock), then deleted in short transactions."""
    conn = store.connection
    if not message_copy_table_exists(conn):
        return
    orphans = [row[0] for row in conn.execute(
        f"SELECT c.store_id FROM {MESSAGE_COPY_TABLE} c "
        "WHERE NOT EXISTS (SELECT 1 FROM messages m WHERE m.store_id = c.store_id)"
    )]
    for offset in range(0, len(orphans), chunk):
        with store.atomic(immediate=True):
            conn.execute(
                f"DELETE FROM {MESSAGE_COPY_TABLE} WHERE store_id IN (SELECT value FROM json_each(?)) "
                "AND NOT EXISTS (SELECT 1 FROM messages m WHERE m.store_id = lcm_message_copy.store_id)",
                (json.dumps(orphans[offset:offset + chunk]),),
            )


def mark_copies(store, *, batch_rows=2000, max_batches=None, time_budget_s=None) -> dict:
    """Hash new rows in short transactions, advancing the cursor with each commit."""
    if batch_rows <= 0:
        raise ValueError("batch_rows must be positive")
    conn = store.connection
    deadline = None if time_budget_s is None else time.monotonic() + time_budget_s
    rows_hashed = copies_marked = batches = 0
    cursor_sql = f"(SELECT COALESCE(MAX(store_id), 0) FROM {MESSAGE_COPY_TABLE})"
    canonical_sql = f"""
        SELECT k.store_id
        FROM {MESSAGE_COPY_TABLE} c
        JOIN messages k ON k.store_id = c.store_id
        JOIN messages m ON m.store_id = ?
        WHERE c.copy_key = ? AND c.copy_of IS NULL AND k.store_id < m.store_id
          AND {same_message_copy_sql('k', 'm')}
        ORDER BY c.store_id LIMIT 1
    """
    while (max_batches is None or batches < max_batches) and (deadline is None or time.monotonic() < deadline):
        with store.atomic(immediate=True):
            if not batches:
                ensure_message_copy_table(conn)
            rows = conn.execute(
                f"SELECT store_id, session_id, conversation_id, source, sender_id, sender_source, "
                f"role, content, tool_call_id, tool_calls, tool_name FROM messages "
                f"WHERE store_id > {cursor_sql} ORDER BY store_id LIMIT ?", (batch_rows,),
            ).fetchall()
            marked_at = time.time()
            for store_id, *scope_and_fields in rows:
                scope, fields = scope_and_fields[:5], scope_and_fields[5:]
                digest = content_hash(*fields)
                key = copy_key(*scope, digest)
                canonical = conn.execute(canonical_sql, (store_id, key)).fetchone()
                conn.execute(
                    f"INSERT INTO {MESSAGE_COPY_TABLE} (store_id, content_hash, copy_key, copy_of, marked_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (store_id, digest, key, canonical[0] if canonical else None, marked_at),
                )
                copies_marked += canonical is not None
        if not rows:
            break
        rows_hashed += len(rows)
        batches += 1
        if len(rows) < batch_rows:
            break
    cursor = cursor_sql if message_copy_table_exists(conn) else "0"
    remaining = conn.execute(f"SELECT COUNT(*) FROM messages WHERE store_id > {cursor}").fetchone()[0]
    if not remaining:
        # Only once marking is complete, so the orphan scan never takes a run's budget from marking.
        _prune_orphan_markers(store)
    return dict(rows_hashed=rows_hashed, copies_marked=copies_marked, rows_remaining=remaining,
                batches=batches, complete=remaining == 0)


def copy_census(conn) -> dict:
    total = conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
    visible, _ = hidden_copy_clause(conn)
    if not visible:
        return dict(rows_total=total, rows_hashed=0, rows_unhashed=total, copies_marked=0,
                    copies_by_role={}, stale_markers=0, table_present=False)
    hashed, marked = conn.execute(
        # Markers of rows that no longer exist (forget, purge) are neither hashed rows nor stale markers.
        f"SELECT COUNT(m.store_id), COUNT(CASE WHEN m.store_id IS NOT NULL THEN c.copy_of END) FROM {MESSAGE_COPY_TABLE} c "
        "LEFT JOIN messages m ON m.store_id = c.store_id"
    ).fetchone()
    by_role = dict(conn.execute(
        f"SELECT m.role, COUNT(*) FROM {MESSAGE_COPY_TABLE} marker "
        f"JOIN messages m ON m.store_id = marker.store_id "
        f"WHERE marker.copy_of IS NOT NULL AND NOT ({visible}) GROUP BY m.role ORDER BY m.role"
    ))
    copies = sum(by_role.values())
    return dict(rows_total=total, rows_hashed=hashed, rows_unhashed=total - hashed, copies_marked=copies,
                copies_by_role=by_role, stale_markers=marked - copies, table_present=True)


def _same_observed_at_sql(same_observed_at) -> str:
    # The same rule as hidden_copy_clause's same_observed_at (issue 1681): NULL never matches.
    return " AND k.observed_at = m.observed_at" if same_observed_at else ""


def copy_occurrences(conn, canonical_ids, *, same_observed_at=False) -> dict:
    """For kept rows, the live copies marked against them: ``{id: (count, latest_store_id, latest_timestamp)}``.

    A copy counts only while it is still the same message as its kept row (the check the search filter
    uses), so a stale marker never inflates the count. With ``same_observed_at`` a copy counts only when it
    and its kept row have the same known host time, so the count matches what that filter mode hides.
    Ids with no live copy are absent."""
    ids = sorted({int(store_id) for store_id in canonical_ids})
    if not ids or not message_copy_table_exists(conn):
        return {}
    rows = conn.execute(
        f"""
        SELECT c.copy_of, COUNT(*), MAX(m.store_id), m.timestamp
        FROM json_each(?) wanted
        JOIN {MESSAGE_COPY_TABLE} c ON c.copy_of = wanted.value
        JOIN messages k ON k.store_id = c.copy_of
        JOIN messages m ON m.store_id = c.store_id
        WHERE m.store_id > k.store_id AND {same_message_copy_sql('k', 'm')}{_same_observed_at_sql(same_observed_at)}
        GROUP BY c.copy_of
        """,
        (json.dumps(ids),),
    )
    # SQLite takes a bare column next to a single MAX() from the row that holds the maximum.
    return {int(kept): (int(count), int(latest), timestamp) for kept, count, latest, timestamp in rows}


def hidden_copies(conn, store_ids, time_from=None, time_to=None, *, same_observed_at=False) -> set:
    """The ids among ``store_ids`` that the copy filter would hide: rows whose earlier, byte-equal kept row
    exists and falls inside the time window. For rows that never pass through ``MessageStore.search``
    (summary sources, for example); it re-applies only the time window to the kept row."""
    ids = sorted({int(store_id) for store_id in store_ids})
    if not ids:
        return set()
    visible, args = hidden_copy_clause(conn, "m", time_from, time_to, same_observed_at=same_observed_at)
    if not visible:
        return set()
    return {int(row[0]) for row in conn.execute(
        f"SELECT m.store_id FROM json_each(?) wanted JOIN messages m ON m.store_id = wanted.value "
        f"WHERE NOT ({visible})",
        (json.dumps(ids), *args),
    )}


def canonical_of(conn, store_ids, *, same_observed_at=False) -> dict:
    """For the ids among ``store_ids`` that are live marked copies, the id of their kept row:
    ``{copy_id: kept_id}``. Ids that are not copies, or whose marker is stale, are absent.

    It uses the copy filter's own live check (an earlier, byte-equal kept row that still exists in the same
    session, conversation, source and sender) and no time window, so the mapped ids are exactly the ones
    ``hidden_copies`` returns without a window. A caller that folds copies after ranking can use it to keep
    one row per copy family. Read-only.

    The kept row may lie outside the caller's own scope (a time window, a keyword match the index lacks for
    it), so a caller that folds must pick the family's representative among the rows it actually has, never
    assume the kept row is one of them. ``kept_id`` is the row the marker points at; ``mark_copies`` only
    points a copy at a row that is not itself a copy, so families are one level deep."""
    ids = sorted({int(store_id) for store_id in store_ids})
    if not ids or not message_copy_table_exists(conn):
        return {}
    # CROSS JOIN keeps the wanted ids outermost: SQLite does not reorder it, so a small analyzed store
    # cannot flip the plan into a walk of the marker index.
    rows = conn.execute(
        f"""
        SELECT c.store_id, c.copy_of
        FROM json_each(?) wanted
        CROSS JOIN {MESSAGE_COPY_TABLE} c ON c.store_id = wanted.value
        CROSS JOIN messages m ON m.store_id = c.store_id
        CROSS JOIN messages k ON k.store_id = c.copy_of
        WHERE c.copy_of IS NOT NULL AND k.store_id < m.store_id
          AND {same_message_copy_sql('k', 'm')}{_same_observed_at_sql(same_observed_at)}
        """,
        (json.dumps(ids),),
    )
    return {int(copy): int(kept) for copy, kept in rows}
