"""Contract tests for the shared read-only UTC source and message probes."""

import json
import sqlite3

import pytest

from hermes_lcm.day_sources import day_coverage, day_sources


@pytest.fixture
def conn():
    db = sqlite3.connect(":memory:")
    db.executescript("""
        CREATE TABLE summary_nodes (
            node_id INTEGER PRIMARY KEY, session_id TEXT, summary TEXT,
            created_at REAL, earliest_at REAL, latest_at REAL, source_type TEXT, source_ids TEXT
        );
        CREATE INDEX source_window ON summary_nodes(session_id, latest_at);
        CREATE TABLE messages (store_id INTEGER PRIMARY KEY, session_id TEXT, timestamp REAL);
        CREATE INDEX message_window ON messages(session_id, timestamp);
    """)
    yield db
    db.close()


def _save(conn, node_id, start, end, links, source_type="messages", session="current"):
    conn.execute(
        "INSERT INTO summary_nodes VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (node_id, session, f"node {node_id}", end, start, end, source_type, json.dumps(links)),
    )


def test_finest_sources_use_real_message_days(conn):
    conn.executemany("INSERT INTO messages VALUES (?, ?, ?)", [(1, "old", 4), (2, "current", 24)])
    _save(conn, 10, 4, 24, [1, 2])
    _save(conn, 20, 4, 24, [10], "nodes")
    first = day_sources(conn, ["current", "old"], 0, 10, cap=20)
    assert [node.node_id for node in first.nodes] == [10]
    assert first.covered_ids == {1}
    assert not day_coverage(conn, ["current", "old"], 0, 10, first, sample=16).uncovered
    middle = day_sources(conn, ["current", "old"], 10, 20, cap=20)
    assert middle.nodes == ()
    assert not middle.uncertain


def test_missing_child_keeps_parent_and_reports_lost_message(conn):
    conn.executemany("INSERT INTO messages VALUES (?, 'current', ?)", [(1, 4), (2, 5)])
    _save(conn, 10, 4, 4, [1])
    _save(conn, 20, 4, 5, [10, 11], "nodes")
    nodes = day_sources(conn, ["current"], 0, 10, cap=20)
    assert [node.node_id for node in nodes.nodes] == [20]
    coverage = day_coverage(conn, ["current"], 0, 10, nodes, sample=16)
    assert coverage.uncovered == ((2, 5.0),)
    assert coverage.proof == "uncertain"


def test_outside_family_child_is_missing_for_source_selection(conn):
    conn.executemany("INSERT INTO messages VALUES (?, 'current', ?)", [(1, 4), (2, 5)])
    _save(conn, 10, 4, 4, [1])
    _save(conn, 11, 5, 5, [2], session="outside")
    _save(conn, 20, 4, 5, [10, 11], "nodes")
    sources = day_sources(conn, ["current"], 0, 10, cap=20)
    assert [node.node_id for node in sources.nodes] == [20]
    assert sources.covered_ids == {1, 2}
    coverage = day_coverage(conn, ["current"], 0, 10, sources, sample=16)
    assert coverage.uncovered == ()
    assert coverage.proof == "exact"


def test_candidate_overflow_keeps_proof_uncertain(conn):
    for index in range(1, 4):
        conn.execute("INSERT INTO messages VALUES (?, 'current', ?)", (index, index))
        _save(conn, index, index, index, [index])
    sources = day_sources(conn, ["current"], 0, 10, cap=2)
    assert [node.node_id for node in sources.nodes] == [3, 2]
    coverage = day_coverage(conn, ["current"], 0, 10, sources, sample=16)
    assert coverage.uncovered == ((1, 1.0),)
    assert coverage.proof == "uncertain"


def test_sample_is_bounded_per_session_and_ordered_globally(conn, monkeypatch):
    monkeypatch.setattr("hermes_lcm.day_sources._EXACT_MESSAGES_PER_SESSION", 2)
    conn.executemany("INSERT INTO messages VALUES (?, ?, ?)", [
        (1, "current", 1), (2, "current", 9), (3, "current", 9), (4, "old", 7),
    ])
    sources = day_sources(conn, ["current", "old"], 0, 10, cap=20)
    coverage = day_coverage(conn, ["current", "old"], 0, 10, sources, sample=2)
    assert coverage.sessions_with_messages == {"current", "old"}
    assert coverage.proof == "sampled"
    assert coverage.uncovered == ((3, 9.0), (2, 9.0), (4, 7.0))


def test_missing_summary_table_still_probes_raw(conn):
    conn.execute("DROP TABLE summary_nodes")
    conn.execute("INSERT INTO messages VALUES (1, 'current', 4)")
    sources = day_sources(conn, ["current"], 0, 10, cap=20)
    coverage = day_coverage(conn, ["current"], 0, 10, sources, sample=16)
    assert coverage.uncovered == ((1, 4.0),)
    assert coverage.proof == "uncertain"


def test_old_summary_columns_keep_the_node_and_raw_handles(conn):
    conn.execute("INSERT INTO messages VALUES (1, 'current', 4)")
    _save(conn, 10, 4, 4, [1])
    conn.execute("ALTER TABLE summary_nodes DROP COLUMN source_ids")
    sources = day_sources(conn, ["current"], 0, 10, cap=20)
    coverage = day_coverage(conn, ["current"], 0, 10, sources, sample=16)
    assert [node.node_id for node in sources.nodes] == [10]
    assert coverage.uncovered == ((1, 4.0),)
    assert coverage.proof == "uncertain"
