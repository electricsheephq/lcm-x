"""Verify the optional evidence-view schema left in existing stores."""

import sqlite3


_REQUIRED_SCHEMA: dict[str, frozenset[str]] = {
    "lcm_query_corpus_state": frozenset({
        "singleton", "generation", "max_store_id", "row_count", "changed_at"
    }),
    "lcm_query_corpus_events": frozenset({
        "generation", "store_id", "mutation", "session_id", "conversation_id",
        "source", "role", "source_timestamp", "changed_at"
    }),
    "lcm_query_views": frozenset({
        "view_id", "identity_json", "status", "generation", "current_version",
        "build_nonce", "lease_expires_at", "stale_reason", "hit_count",
        "promotion_status", "created_at", "updated_at", "expires_at"
    }),
    "lcm_query_view_versions": frozenset({
        "view_id", "version", "manifest_json", "trace_json", "completeness",
        "search_policy_version", "corpus_generation", "coverage_store_id",
        "published_at", "expires_at", "supersedes_version"
    }),
    "lcm_query_view_sources": frozenset({
        "view_id", "version", "source_store_id", "source_content_sha256",
        "source_session_id", "source_conversation_id", "source_role",
        "source_name", "source_timestamp", "span_start", "span_end", "quote",
        "assertion_id"
    }),
}


def _verify_query_view_schema(conn: sqlite3.Connection) -> list[str]:
    missing: list[str] = []
    tables = {
        str(row[0])
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' "
            "AND name LIKE 'lcm_query%'"
        )
    }
    missing.extend(
        f"unexpected-table:{table}"
        for table in sorted(tables - set(_REQUIRED_SCHEMA))
    )
    for table, columns in _REQUIRED_SCHEMA.items():
        actual = {
            str(row[1]) for row in conn.execute(f"PRAGMA table_info({table})")
        }
        if not actual:
            missing.append(f"table:{table}")
        else:
            missing.extend(
                f"column:{table}.{column}" for column in sorted(columns - actual)
            )
            missing.extend(
                f"unexpected-column:{table}.{column}"
                for column in sorted(actual - columns)
            )
    required_objects = {
        "index": {
            "idx_lcm_query_view_sources_store",
            "idx_lcm_query_view_versions_coverage",
            "idx_lcm_query_views_lifecycle",
        },
        "trigger": {
            "lcm_query_corpus_message_insert",
            "lcm_query_corpus_message_update",
            "lcm_query_corpus_message_delete",
        },
    }
    for object_type, names in required_objects.items():
        actual = {
            str(row[0])
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = ?", (object_type,)
            )
        }
        missing.extend(
            f"{object_type}:{name}" for name in sorted(names - actual)
        )
        # Real index names carry the idx_ prefix (idx_lcm_query_*); gating on
        # the bare table prefix would make the index half of this fail-closed
        # check unable to match any legitimately-named extra index.
        gate_prefix = "idx_lcm_query" if object_type == "index" else "lcm_query"
        gated = {name for name in actual if name.startswith(gate_prefix)}
        missing.extend(
            f"unexpected-{object_type}:{name}"
            for name in sorted(gated - names)
        )
    return missing
