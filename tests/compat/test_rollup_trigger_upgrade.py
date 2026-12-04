"""Forward and rollback compatibility for the leaf-only rollup insert trigger."""

from contextlib import closing
from datetime import datetime, timezone
import sqlite3

import pytest

from hermes_lcm.dag import SummaryDAG, SummaryNode
from hermes_lcm.rollup_store import RollupStore
from tests.compat.helpers import PREVIOUS_GA, run_old
from tests.compat.storage_fixtures import SESSION, table_hashes


# The insert trigger from db_bootstrap.py at 0704d9151, before the depth guard.
OLD_INSERT = """
            CREATE TRIGGER lcm_rollup_node_insert
            AFTER INSERT ON summary_nodes BEGIN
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
"""
NEW_INSERT = OLD_INSERT.replace("summary_nodes BEGIN", "summary_nodes WHEN new.depth = 0 BEGIN")
PERIOD = "2026-06-01"  # Monday and the first of the month.
KINDS = ("day", "week", "month")
ROW_TABLES = ("lcm_rollups", "lcm_rollup_sources", "lcm_rollup_state", "lcm_rollup_invalidations")

OLD_OPEN = r'''
from hermes_lcm import rollup_store
assert Path(rollup_store.__file__).resolve().parent == Path(old).resolve()
store = rollup_store.RollupStore(db)
try:
    assert store.connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    print(json.dumps({"sql": store.connection.execute(
        "SELECT sql FROM sqlite_master WHERE name='lcm_rollup_node_insert'"
    ).fetchone()[0]}))
finally:
    store.close()
'''


def _insert_sql(conn):
    return conn.execute(
        "SELECT sql FROM sqlite_master WHERE name='lcm_rollup_node_insert'"
    ).fetchone()[0]


def _other_schema(conn):
    # Include the table DDL (and thus column definitions), indexes and both other triggers.
    return [tuple(row) for row in conn.execute(
        "SELECT type, name, tbl_name, sql FROM sqlite_master "
        "WHERE (tbl_name GLOB 'lcm_rollup*' OR name GLOB 'lcm_rollup_node_*') "
        "AND name != 'lcm_rollup_node_insert' ORDER BY name"
    )]


def _outbox(store):
    return [tuple(row) for row in store.connection.execute(
        "SELECT node_id, operation FROM lcm_rollup_invalidations ORDER BY event_id"
    )]


def _publish(dag, text, sources, *, depth=0):
    when = datetime(2026, 6, 1, 12, tzinfo=timezone.utc).timestamp()
    return dag.add_node(SummaryNode(
        session_id=SESSION, depth=depth, summary=text, token_count=4,
        source_token_count=8, source_ids=sources, source_type="nodes" if depth else "messages",
        created_at=when, earliest_at=when, latest_at=when,
    ))


def _ready_periods(store, leaves):
    for kind in KINDS:
        token = store.upsert_building(kind, PERIOD, SESSION)
        assert store.mark_ready(token, f"Published {kind} facts", 4, leaves, f"{kind}-fingerprint")


def _period_rows(store):
    return {kind: store.get_rollup(kind, PERIOD, SESSION) for kind in KINDS}


@pytest.fixture
def old_store(tmp_path):
    path = tmp_path / "lcm.db"
    with closing(SummaryDAG(path)) as dag, closing(RollupStore(path)) as store:
        conn = store.connection
        with conn:
            conn.execute("DROP TRIGGER lcm_rollup_node_insert")
            conn.execute(OLD_INSERT)
        assert _insert_sql(conn) == OLD_INSERT.strip()
        yield dag, store


@pytest.fixture
def old_store_with_rollups(old_store):
    dag, store = old_store
    leaves = [_publish(dag, f"Leaf {index}", [index]) for index in (1, 2)]
    assert store.drain_invalidations() == 2
    _ready_periods(store, leaves)
    # Keep successfully published text and fingerprints in the stale and failed rows.
    store.mark_stale_for_day(PERIOD, SESSION)
    day = store.upsert_building("day", PERIOD, SESSION)
    assert store.mark_ready(day, "Published day facts", 4, leaves, "day-fingerprint")
    assert store.mark_failed(store.upsert_building("week", PERIOD, SESSION), "Stand-in build failed")
    assert {kind: row["status"] for kind, row in _period_rows(store).items()} == {
        "day": "ready", "week": "failed", "month": "stale",
    }
    assert not store.has_pending_invalidations()
    return dag, store, leaves


def test_upgrade_drains_queued_merge_once(old_store):
    """The queued merge still stales its day, week and month once, then leaves the outbox."""
    dag, old = old_store
    leaves = [_publish(dag, f"Leaf {index}", [index]) for index in (1, 2)]
    assert _outbox(old) == [(leaf, "insert") for leaf in leaves]
    assert old.drain_invalidations() == 2
    _ready_periods(old, leaves)
    merged = _publish(dag, "Queued merge", leaves, depth=1)
    assert _outbox(old) == [(merged, "insert")]
    schema = _other_schema(old.connection)
    ready = _period_rows(old)
    old.close()

    with closing(RollupStore(dag.db_path)) as upgraded:
        assert _insert_sql(upgraded.connection) == NEW_INSERT.strip()
        assert _other_schema(upgraded.connection) == schema
        assert _outbox(upgraded) == [(merged, "insert")]
        assert _period_rows(upgraded) == ready
        assert upgraded.drain_invalidations() == 1
        assert not upgraded.has_pending_invalidations()
        stale = _period_rows(upgraded)
        for kind, row in stale.items():
            assert row["status"] == "stale"
            assert row["generation"] == ready[kind]["generation"] + 1
            assert row["summary"] == ready[kind]["summary"]
            assert row["source_fingerprint"] == ready[kind]["source_fingerprint"]
        assert upgraded.drain_invalidations() == 0
        assert _period_rows(upgraded) == stale


def test_upgrade_preserves_rollups_and_filters_new_merge_events(tmp_path, old_store_with_rollups):
    dag, old, leaves = old_store_with_rollups
    schema = _other_schema(old.connection)
    rows = table_hashes(tmp_path, ROW_TABLES)
    old.close()

    with closing(RollupStore(dag.db_path)) as upgraded:
        assert _insert_sql(upgraded.connection) == NEW_INSERT.strip()
        assert _other_schema(upgraded.connection) == schema
        assert table_hashes(tmp_path, ROW_TABLES) == rows
        schema_version = upgraded.connection.execute("PRAGMA schema_version").fetchone()[0]
        _publish(dag, "New merge", leaves, depth=1)
        assert not upgraded.has_pending_invalidations()
        assert upgraded.drain_invalidations() == 0
        assert table_hashes(tmp_path, ROW_TABLES) == rows

        leaf = _publish(dag, "New leaf", [3])
        assert _outbox(upgraded) == [(leaf, "insert")]
        assert upgraded.drain_invalidations() == 1
        assert not upgraded.has_pending_invalidations()
        assert {row["status"] for row in _period_rows(upgraded).values()} == {"stale"}
        drained_rows = table_hashes(tmp_path, ROW_TABLES)

    with closing(RollupStore(dag.db_path)) as reopened:
        assert _insert_sql(reopened.connection) == NEW_INSERT.strip()
        assert reopened.connection.execute("PRAGMA schema_version").fetchone()[0] == schema_version
        assert _other_schema(reopened.connection) == schema
        assert table_hashes(tmp_path, ROW_TABLES) == drained_rows


def test_upgrade_while_legacy_insert_trigger_is_visible_to_an_open_reader(old_store):
    dag, old = old_store
    reader = old.connection
    reader.execute("BEGIN")
    assert _insert_sql(reader) == OLD_INSERT.strip()
    with closing(RollupStore(dag.db_path)) as upgraded:
        assert _insert_sql(upgraded.connection) == NEW_INSERT.strip()
        assert _insert_sql(reader) == OLD_INSERT.strip()
    reader.rollback()
    assert _insert_sql(reader) == NEW_INSERT.strip()


@pytest.mark.parametrize("reader", [PREVIOUS_GA, "base"])
def test_legacy_bootstrap_rolls_back_trigger_and_preserves_rows(
    tmp_path, old_tree, host_root, old_store_with_rollups, reader,
):
    dag, old, _ = old_store_with_rollups
    old.close()
    with closing(RollupStore(dag.db_path)) as upgraded:
        assert _insert_sql(upgraded.connection) == NEW_INSERT.strip()
        schema = _other_schema(upgraded.connection)
    rows = table_hashes(tmp_path, ROW_TABLES)

    tree = old_tree(reader) if reader == PREVIOUS_GA else old_tree(reader, {"base": "0704d9151"})
    assert run_old(tree, tmp_path, host_root, OLD_OPEN)["sql"] == OLD_INSERT.strip()
    with closing(sqlite3.connect(dag.db_path)) as restored:
        assert _insert_sql(restored) == OLD_INSERT.strip()
        assert _other_schema(restored) == schema
    assert table_hashes(tmp_path, ROW_TABLES) == rows

    with closing(RollupStore(dag.db_path)) as upgraded:
        assert _insert_sql(upgraded.connection) == NEW_INSERT.strip()
        assert _other_schema(upgraded.connection) == schema
        assert table_hashes(tmp_path, ROW_TABLES) == rows
