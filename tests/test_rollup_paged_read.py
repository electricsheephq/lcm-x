"""Proofs for the opt-in whole-session rollup reads."""

import json
import logging
import sqlite3
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from typing import NamedTuple

import pytest

from hermes_lcm import rollup_builder as builder
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryDAG
from hermes_lcm.rollup_periods import load_source_lineage
from hermes_lcm.rollup_store import RollupStore

DAY = date(2026, 8, 12)
STAMP = datetime(2026, 8, 12, 12, tzinfo=timezone.utc).timestamp()
SCOPE = "paged-scope"
BUILDERS = (builder.build_day, builder.build_week, builder.build_month)
WEEK = DAY - timedelta(days=DAY.weekday())
MONTH = DAY.replace(day=1)


class Statement(NamedTuple):
    sql: str
    params: tuple
    count: int


class ReadCursor:
    def __init__(self, rows):
        self.rows = iter(rows)

    def fetchone(self):
        return next(self.rows, None)

    def fetchall(self):
        return list(self.rows)

    def __iter__(self):
        return self.rows


class ObservedConnection:
    """Record all rows a SELECT returns, even when its caller fetches only one."""

    def __init__(self, connection, after_read=None):
        self.connection = connection
        self.after_read = after_read
        self.statements = []

    def execute(self, sql, params=()):
        cursor = self.connection.execute(sql, params)
        if cursor.description is None:
            return cursor
        rows = cursor.fetchall()
        statement = Statement(" ".join(sql.split()), tuple(params), len(rows))
        self.statements.append(statement)
        if self.after_read is not None:
            self.after_read(statement)
        return ReadCursor(rows)

    def __getattr__(self, name):
        return getattr(self.connection, name)

    def __enter__(self):
        self.connection.__enter__()
        return self

    def __exit__(self, *exc):
        return self.connection.__exit__(*exc)


@pytest.fixture
def parts(tmp_path):
    path = tmp_path / "paged-rollups.db"
    with closing(SummaryDAG(path)) as dag, closing(RollupStore(path)) as store:
        yield store, dag, LCMConfig(database_path=str(path), rollup_paged_read_enabled=True)


def _seed(store, dag, count, *, in_day=None):
    if in_day is None:
        in_day = count
    dag.connection.executemany(
        "INSERT INTO summary_nodes(session_id, summary, created_at, earliest_at, latest_at) VALUES (?, ?, ?, ?, ?)",
        (
            (
                SCOPE, f"Summary {index}",
                (stamp := STAMP if index < in_day else STAMP - 40 * 86_400) + (index % 7),
                stamp - (index % 5) if index % 2 else None,
                stamp + (index % 3) if index % 2 else None,
            )
            for index in range(count)
        ),
    )
    dag.connection.commit()
    store.drain_invalidations(event_limit=count, day_budget=count)
    assert not store.has_pending_invalidations(SCOPE)


def _summarize(_text, **_kwargs):
    return "synthetic rollup", 1


def _build_all(store, dag, config, **kwargs):
    return [build(store, dag, config, SCOPE, DAY, **kwargs) for build in BUILDERS]


def _options(*, page_size=None, total_limit=None):
    return {
        "page_size": builder._FRONTIER_WORK_LIMIT if page_size is None else page_size,
        "total_limit": builder._FRONTIER_TOTAL_LIMIT if total_limit is None else total_limit,
    }


def _sources(rows):
    assert all(row and row["status"] == "ready" for row in rows), rows
    return [row["source_node_ids"] for row in rows]


def test_scope_with_4099_nodes_builds_day_week_and_month(parts):
    store, dag, config = parts
    _seed(store, dag, 4_099, in_day=2)
    assert _sources(_build_all(store, dag, config, summarizer=_summarize)) == [[1, 2]] * 3


def test_scope_probe_uses_index_seek_without_temp_sort(parts, monkeypatch):
    store, dag, _ = parts
    _seed(store, dag, 5)
    raw = dag.connection
    observed = ObservedConnection(raw)
    monkeypatch.setattr(dag, "_conn", observed)
    builder._scope_frontier(dag, SCOPE, **_options(page_size=2))
    probes = [s for s in observed.statements if s.sql.startswith("SELECT node_id FROM summary_nodes")]
    assert len(probes) == 3
    for sql, params, count in probes:
        assert count <= 3
        plan = " ".join(row[3].upper() for row in raw.execute("EXPLAIN QUERY PLAN " + sql, params))
        assert "SEARCH SUMMARY_NODES USING COVERING INDEX IDX_NODES_SESSION_NODE" in plan
        assert "SESSION_ID=? AND NODE_ID>?" in plan
        assert "TEMP B-TREE" not in plan


def test_scope_and_ordered_aggregate_match_raised_limit(parts, monkeypatch):
    store, dag, _ = parts
    _seed(store, dag, 4_099)
    options = _options()
    paged = builder._scope_frontier(dag, SCOPE, **options)
    ids = [row["node_id"] for row in reversed(paged)]
    aggregate = builder._canonical_aggregate_sources(dag, ids + ids[:5], **options)
    assert [row["node_id"] for row in aggregate] == sorted(ids)
    monkeypatch.setattr(builder, "_FRONTIER_WORK_LIMIT", len(ids))
    assert paged == builder._scope_frontier(dag, SCOPE)
    assert aggregate == builder._canonical_aggregate_sources(dag, ids + ids[:5])


def test_scope_at_and_above_total_cap(parts, monkeypatch, caplog):
    store, dag, config = parts
    monkeypatch.setattr(builder, "_FRONTIER_TOTAL_LIMIT", 4_200)
    _seed(store, dag, 4_200, in_day=1)
    assert _sources([builder.build_day(store, dag, config, SCOPE, DAY, summarizer=_summarize)]) == [[1]]
    dag.connection.execute(
        "INSERT INTO summary_nodes(session_id, summary, created_at) VALUES (?, 'extra', ?)", (SCOPE, STAMP)
    )
    dag.connection.commit()
    message = "scope frontier exceeds bounded work limit (4200)"
    with pytest.raises(builder.RollupWorkLimitExceeded) as error:
        builder._scope_frontier(dag, SCOPE, **_options())
    assert str(error.value) == message
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=builder.logger.name):
        assert builder.build_day(store, dag, config, SCOPE, DAY, summarizer=_summarize) is None
    failed = store.get_rollup("day", DAY.isoformat(), SCOPE)
    assert failed["status"] == "failed"
    assert failed["error"] == f"RollupWorkLimitExceeded: {message}"
    assert [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING] == [
        f"LCM temporal rollup build failed for day {DAY} (RollupWorkLimitExceeded, rollup {failed['rollup_id']})"
    ]


def test_scope_pages_share_wal_snapshot(parts, monkeypatch):
    store, dag, _ = parts
    _seed(store, dag, 5)
    reader = dag.connection

    with closing(sqlite3.connect(store.db_path)) as writer:
        def after_read(statement):
            if "FROM summary_nodes WHERE session_id = ? AND node_id > ?" in statement.sql:
                observed_pages.append(statement)
                assert reader.in_transaction
                if len(observed_pages) == 1:
                    with writer:
                        writer.execute(
                            "INSERT INTO summary_nodes(session_id, summary, created_at) VALUES (?, 'extra', ?)",
                            (SCOPE, STAMP),
                        )

        observed_pages = []
        monkeypatch.setattr(dag, "_conn", ObservedConnection(reader, after_read))
        before = builder._scope_frontier(dag, SCOPE, **_options(page_size=2))
        assert len(observed_pages) == 3
        assert sorted(row["node_id"] for row in before) == list(range(1, 6))
        assert not reader.in_transaction
        after = builder._scope_frontier(dag, SCOPE, **_options(page_size=2))
        assert sorted(row["node_id"] for row in after) == list(range(1, 7))


@pytest.mark.parametrize("operation", ["union", "readback", "readback-parent"])
def test_store_pages_share_wal_snapshot(parts, monkeypatch, operation):
    store, dag, config = parts
    _seed(store, dag, 6)
    row = builder.build_day(store, dag, config, SCOPE, DAY, summarizer=_summarize)
    assert row and row["status"] == "ready"
    rollup_id = row["rollup_id"]
    reader = store.connection
    changed = False
    observed_pages = []

    with closing(sqlite3.connect(store.db_path)) as writer:
        def after_read(statement):
            nonlocal changed
            is_page = "FROM lcm_rollup_sources" in statement.sql and "node_id > ?" in statement.sql
            is_parent = statement.sql.startswith("SELECT * FROM lcm_rollups")
            if is_page:
                assert reader.in_transaction
                observed_pages.append(statement)
            if changed or not (is_parent if operation == "readback-parent" else is_page):
                return
            assert reader.in_transaction
            with writer:
                writer.execute("UPDATE lcm_rollups SET summary = 'changed' WHERE rollup_id = ?", (rollup_id,))
                writer.execute("DELETE FROM lcm_rollup_sources WHERE rollup_id = ? AND node_id = 4", (rollup_id,))
                writer.execute("INSERT INTO lcm_rollup_sources VALUES (?, 9)", (rollup_id,))
            changed = True

        monkeypatch.setattr(store, "_conn", ObservedConnection(reader, after_read))

        def read():
            if operation == "union":
                return builder._rollup_source_ids(store, [rollup_id], **_options(page_size=2))
            result = store.get_rollup("day", DAY.isoformat(), SCOPE, page_size=2)
            assert result is not None
            return result["summary"], result["source_node_ids"]

        before = read()
        assert changed and len(observed_pages) >= 3
        assert not reader.in_transaction
        after = read()
        assert not reader.in_transaction
        before_ids, after_ids = list(range(1, 7)), [1, 2, 3, 5, 6, 9]
        if operation == "union":
            assert (before, after) == (before_ids, after_ids)
            with pytest.raises(builder.RollupWorkLimitExceeded, match=r"source union.*\(5\)"):
                builder._rollup_source_ids(store, [rollup_id], **_options(page_size=2, total_limit=5))
            assert not reader.in_transaction
        else:
            assert before == (_summarize(None)[0], before_ids)
            assert after == ("changed", after_ids)


def test_lineage_pages_repeated_edges_and_checks_zero_remaining_budget(parts):
    store, dag, _ = parts
    _seed(store, dag, 257)
    connection = dag.connection
    first = [3, 2, 2, 3] * 1_025
    second = [2, 3, 2]
    with connection:
        connection.executemany(
            "UPDATE summary_nodes SET source_type = 'nodes', source_ids = ? WHERE node_id = ?",
            [(json.dumps(first), 1), (json.dumps(second), 4)],
        )
    roots = list(range(1, 258))
    limit = len(first) + len(second)
    baseline = load_source_lineage(connection, roots, limit=limit)
    observed = ObservedConnection(connection)
    page_size = builder._FRONTIER_WORK_LIMIT

    assert baseline[1] == tuple(first) and baseline[4] == tuple(second)
    assert load_source_lineage(observed, roots, limit=limit, page_size=page_size) == baseline
    edges = [s for s in observed.statements if "JOIN json_each(parent.source_ids)" in s.sql]
    assert [s.count for s in edges] == [4_097, 7, 0]
    assert edges[-1].params[-1] == 1

    with connection:
        connection.execute("UPDATE summary_nodes SET source_type = 'nodes', source_ids = '[2]' WHERE node_id = 257")
    observed.statements.clear()
    with pytest.raises(RuntimeError, match=rf"source lineage exceeds bounded work limit \({limit}\)"):
        load_source_lineage(observed, roots, limit=limit, page_size=page_size)
    edge_probe = next(s for s in reversed(observed.statements) if "JOIN json_each(parent.source_ids)" in s.sql)
    assert edge_probe.params[-1] == edge_probe.count == 1
    assert not connection.in_transaction


def test_switch_off_preserves_failure(parts):
    store, dag, config = parts
    config.rollup_paged_read_enabled = False
    _seed(store, dag, 4_097, in_day=2)
    assert builder.build_day(store, dag, config, SCOPE, DAY, summarizer=_summarize) is None
    failed = store.get_rollup("day", DAY.isoformat(), SCOPE)
    assert failed["status"] == "failed"
    assert failed["error"] == "RollupWorkLimitExceeded: scope frontier exceeds bounded work limit (4096)"


def test_many_sources_page_through_publication_and_unchanged_restore(parts, monkeypatch):
    store, dag, config = parts
    _seed(store, dag, 4_098)
    dag_reads = ObservedConnection(dag.connection)
    store_reads = ObservedConnection(store.connection)
    monkeypatch.setattr(dag, "_conn", dag_reads)
    monkeypatch.setattr(store, "_conn", store_reads)
    published = _sources(_build_all(store, dag, config, summarizer=_summarize))
    assert published == [list(range(1, 4_099))] * 3

    def unexpected_summary(*_args, **_kwargs):
        pytest.fail("unchanged rollup called the summarizer")

    for readback_build, period in zip(BUILDERS, (DAY, WEEK, MONTH), strict=True):
        store.mark_stale_for_day(DAY, SCOPE)
        if period != DAY:
            # Put the day back before restoring its aggregates.
            _sources([builder.build_day(store, dag, config, SCOPE, DAY, summarizer=unexpected_summary,
                                        attempt_cutoff="2100-01-01")])
        restored = readback_build(store, dag, config, SCOPE, DAY, summarizer=unexpected_summary,
                                  attempt_cutoff="2100-01-01")
        assert restored["period_start"] == period.isoformat()
        assert _sources([restored]) == published[:1]

    assert dag_reads.statements and store_reads.statements
    assert max(s.count for s in dag_reads.statements + store_reads.statements) <= 4_097
    assert any("ORDER BY node.node_id LIMIT ?" in s.sql for s in dag_reads.statements)
    assert any(s.sql.startswith("SELECT DISTINCT node_id") and s.count == 4_097 for s in store_reads.statements)
    assert any(s.sql.startswith("SELECT node_id FROM lcm_rollup_sources") and s.count == 4_096
               for s in store_reads.statements)
    config.rollup_paged_read_enabled = False
    monkeypatch.setattr(builder, "_FRONTIER_WORK_LIMIT", 4_098)
    assert _sources(_build_all(store, dag, config, summarizer=_summarize)) == published


def test_merged_parents_across_page_boundaries_match_unpaged(parts, monkeypatch):
    # Parents get higher node ids than their children, so with small pages a parent
    # and the children it suppresses are read on different pages.
    store, dag, config = parts
    _seed(store, dag, 40)
    insert = (
        "INSERT INTO summary_nodes(session_id, summary, created_at, depth, source_type, source_ids)"
        " VALUES (?, ?, ?, ?, 'nodes', ?)"
    )
    with dag.connection:
        dag.connection.execute(insert, (SCOPE, "Parent of 3-10", STAMP, 1, json.dumps(list(range(3, 11)))))
        dag.connection.execute(insert, (SCOPE, "Parent of 20-25", STAMP, 1, json.dumps(list(range(20, 26)))))
        first_parent = dag.connection.execute(
            "SELECT node_id FROM summary_nodes WHERE summary = 'Parent of 3-10'"
        ).fetchone()[0]
        # Three more leaves put the grandparent on a later page than the parent it suppresses.
        dag.connection.executemany(
            "INSERT INTO summary_nodes(session_id, summary, created_at) VALUES (?, ?, ?)",
            [(SCOPE, f"Late leaf {index}", STAMP) for index in range(3)],
        )
        dag.connection.execute(insert, (SCOPE, "Grandparent", STAMP, 2, json.dumps([first_parent, 11, 12])))
    store.drain_invalidations(event_limit=50, day_budget=50)
    assert not store.has_pending_invalidations(SCOPE)

    unpaged = builder._scope_frontier(dag, SCOPE)
    raw = dag.connection
    observed = ObservedConnection(raw)
    monkeypatch.setattr(dag, "_conn", observed)
    paged = builder._scope_frontier(dag, SCOPE, **_options(page_size=4))
    monkeypatch.setattr(dag, "_conn", raw)

    probes = [s for s in observed.statements if s.sql.startswith("SELECT node_id FROM summary_nodes")]
    assert len(probes) == 12
    assert paged == unpaged
    frontier = sorted(row["node_id"] for row in paged)
    assert first_parent not in frontier
    assert not set(frontier) & (set(range(3, 13)) | set(range(20, 26)))
    assert len(frontier) == 40 - 16 + 3 + 2

    monkeypatch.setattr(builder, "_FRONTIER_WORK_LIMIT", 4)
    assert _sources(_build_all(store, dag, config, summarizer=_summarize)) == [frontier] * 3
