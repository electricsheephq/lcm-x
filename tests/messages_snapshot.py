"""Physical table projections for trace snapshot contracts."""
_EXCLUDED = frozenset({"sender_id", "sender_source"})
_SUMMARY_NODES_EXCLUDED = frozenset({"event_earliest_at", "event_latest_at", "event_span_state"})


def messages_snapshot_columns(conn):
    return ", ".join(f'"{row[1]}"' for row in conn.execute("PRAGMA table_info(messages)")
                     if row[1] not in _EXCLUDED)


def summary_nodes_snapshot_columns(conn):
    return ", ".join(f'"{row[1]}"' for row in conn.execute("PRAGMA table_info(summary_nodes)")
                     if row[1] not in _SUMMARY_NODES_EXCLUDED)
