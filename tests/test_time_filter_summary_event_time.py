"""Full-text time bounds should use the events covered by a summary."""

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryDAG, SummaryNode
from hermes_lcm.store import MessageStore
from hermes_lcm.tools import lcm_grep


DAY = datetime(2026, 7, 15, tzinfo=timezone.utc)
WINDOW = {
    "time_from": DAY.isoformat(),
    "time_to": (DAY + timedelta(days=1)).isoformat(),
}
QUERY = "zindlequartz"


@pytest.fixture
def grep_engine(tmp_path):
    db_path = tmp_path / "grep.db"
    store = MessageStore(db_path)
    dag = SummaryDAG(db_path)
    try:
        yield SimpleNamespace(
            _config=LCMConfig(database_path=str(db_path)),
            _store=store,
            _dag=dag,
            current_session_id="grep-session",
        )
    finally:
        dag.close()
        store.close()


def _add_summary(engine, *, event_day=DAY, created_at=None, span=None, summary=QUERY):
    earliest, latest = span or (event_day + timedelta(hours=9), event_day + timedelta(hours=10))
    source_ids = [
        engine._store.append(
            engine.current_session_id,
            {"role": "user", "content": "quobrix plezvun", "timestamp": stamp.timestamp()},
        )
        for stamp in (earliest, latest)
    ]
    return engine._dag.add_node(
        SummaryNode(
            session_id=engine.current_session_id,
            depth=0,
            summary=summary,
            token_count=1,
            source_token_count=4,
            source_ids=source_ids,
            source_type="messages",
            earliest_at=earliest.timestamp(),
            latest_at=latest.timestamp(),
            created_at=(created_at or latest).timestamp(),
        )
    )


def _grep(engine, query=QUERY, **args):
    result = json.loads(
        lcm_grep(
            {"query": query, "mode": "full_text", "session_scope": "current", **args},
            engine=engine,
        )
    )
    assert "error" not in result and "message_search_error" not in result, result
    return result


def _summary_ids(result):
    return [hit["node_id"] for hit in result["results"] if hit["type"] == "summary"]


def _summary_outcome(result):
    return _summary_ids(result), result.get("summary_results_omitted", False)


def test_summary_inside_both_time_bounds(grep_engine):
    node_id = _add_summary(grep_engine)

    result = _grep(grep_engine, **WINDOW)

    assert _summary_outcome(result) == ([node_id], False)


def test_summary_outside_both_time_bounds_is_excluded(grep_engine):
    node_id = _add_summary(
        grep_engine, event_day=DAY - timedelta(days=1), created_at=DAY + timedelta(hours=1)
    )
    assert _summary_ids(_grep(grep_engine)) == [node_id]

    assert _summary_ids(_grep(grep_engine, **WINDOW)) == []


def test_summary_created_later_uses_covered_event_time(grep_engine):
    node_id = _add_summary(grep_engine, created_at=DAY + timedelta(days=3))

    assert _summary_ids(_grep(grep_engine, **WINDOW)) == [node_id]


def test_summary_inside_either_one_sided_time_bound(grep_engine):
    node_id = _add_summary(grep_engine)

    lower_only = _grep(grep_engine, time_from=WINDOW["time_from"])
    upper_only = _grep(grep_engine, time_to=WINDOW["time_to"])

    assert (_summary_outcome(lower_only), _summary_outcome(upper_only)) == (
        ([node_id], False),
        ([node_id], False),
    )


def test_summary_is_found_without_a_time_bound(grep_engine):
    node_id = _add_summary(grep_engine)

    result = _grep(grep_engine)

    assert [(hit["type"], hit["node_id"]) for hit in result["results"]] == [
        ("summary", node_id)
    ]


def test_summary_overlap_includes_both_window_edges(grep_engine):
    end = DAY + timedelta(days=1)
    second = timedelta(seconds=1)
    ends_at_start = _add_summary(grep_engine, span=(DAY - second, DAY))
    starts_at_end = _add_summary(grep_engine, span=(end, end + second))
    _add_summary(grep_engine, span=(end + second, end + 2 * second))

    assert set(_summary_ids(_grep(grep_engine, **WINDOW))) == {ends_at_start, starts_at_end}


@pytest.mark.parametrize("filters", [{"role": "user"}, {"conversation_id": "grep-thread"}],
                         ids=["role", "conversation"])
def test_summary_omission_with_message_filters_and_time_bounds(grep_engine, filters):
    _add_summary(grep_engine)

    assert _summary_outcome(_grep(grep_engine, **WINDOW, **filters)) == ([], True)


def test_summary_time_filter_reaches_past_newer_matches(grep_engine):
    inside = _add_summary(grep_engine)
    for day in range(1, 61):
        _add_summary(grep_engine, event_day=DAY + timedelta(days=day))
    assert inside not in _summary_ids(_grep(grep_engine))

    statements = []
    conn = grep_engine._dag.connection
    conn.set_trace_callback(statements.append)
    try:
        result = _grep(grep_engine, **WINDOW)
    finally:
        conn.set_trace_callback(None)

    assert result["limit"] == 10
    assert _summary_ids(result) == [inside]
    match_query = next(sql for sql in statements if "nodes_fts MATCH" in sql)
    before_limit = match_query.split("LIMIT", 1)[0]
    assert "COALESCE(n.earliest_at, n.latest_at, n.created_at) <=" in before_limit
    assert "COALESCE(n.latest_at, n.earliest_at, n.created_at) >=" in before_limit


def test_summary_that_spans_the_entire_window_is_found(grep_engine):
    node_id = _add_summary(grep_engine, span=(DAY - timedelta(days=1), DAY + timedelta(days=2)))

    assert _summary_ids(_grep(grep_engine, **WINDOW)) == [node_id]


@pytest.mark.parametrize("query", ["記憶", QUERY], ids=["cjk", "fts-error"])
def test_summary_like_search_honors_time_bounds(grep_engine, query, caplog):
    inside = _add_summary(grep_engine, summary=query)
    _add_summary(grep_engine, summary=query, event_day=DAY + timedelta(days=2))

    conn = grep_engine._dag.connection
    if query == QUERY:
        # Reject the FTS read without changing the table or its rows.
        def deny_fts_read(action, table, *_):
            if action == sqlite3.SQLITE_READ and table == "nodes_fts":
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        conn.set_authorizer(deny_fts_read)
    try:
        result = _grep(grep_engine, query, **WINDOW)
    finally:
        conn.set_authorizer(None)

    assert _summary_ids(result) == [inside]
    assert ("FTS node search failed, falling back to LIKE" in caplog.text) == (query == QUERY)


def test_unscoped_dag_search_uses_created_at_for_missing_event_times(grep_engine):
    dag = grep_engine._dag
    inside = dag.add_node(SummaryNode(summary=QUERY, session_id="inside", created_at=DAY.timestamp()))
    dag.add_node(SummaryNode(
        summary=QUERY, session_id="outside", created_at=(DAY - timedelta(seconds=1)).timestamp(),
    ))

    assert [node.node_id for node in dag.search(QUERY, time_from=DAY.timestamp())] == [inside]


@pytest.mark.parametrize("endpoint", ["earliest_at", "latest_at"])
def test_summary_time_bounds_use_the_only_recorded_endpoint(grep_engine, endpoint):
    start = DAY.timestamp()
    end = (DAY + timedelta(days=1)).timestamp()
    created_at = start - 100 if endpoint == "earliest_at" else end + 100
    inside = grep_engine._dag.add_node(SummaryNode(
        session_id=grep_engine.current_session_id, summary=QUERY, created_at=created_at,
        **{endpoint: (start + end) / 2},
    ))
    for outside in (start - 1, end + 1):
        grep_engine._dag.add_node(SummaryNode(
            session_id=grep_engine.current_session_id, summary=QUERY, created_at=start + 1,
            **{endpoint: outside},
        ))

    assert _summary_ids(_grep(grep_engine, **WINDOW)) == [inside]


def test_unbounded_dag_search_keeps_the_existing_recency_order(grep_engine):
    dag = grep_engine._dag
    written_later = dag.add_node(SummaryNode(summary=QUERY, earliest_at=100, created_at=500))
    covered_later = dag.add_node(SummaryNode(summary=QUERY, latest_at=300, created_at=600))
    statements = []
    dag.connection.set_trace_callback(statements.append)
    try:
        nodes = dag.search(QUERY)
    finally:
        dag.connection.set_trace_callback(None)

    assert [node.node_id for node in nodes] == [written_later, covered_later]
    match_query = next(sql for sql in statements if "nodes_fts MATCH" in sql)
    assert "AND COALESCE" not in match_query
    assert "ORDER BY COALESCE(n.latest_at, n.created_at) DESC LIMIT" in match_query


@pytest.mark.parametrize("mode", ["semantic", "hybrid"])
def test_time_scoped_modes_can_return_summaries_via_full_text(grep_engine, mode):
    grep_engine._config.embeddings_enabled = True
    inside = _add_summary(grep_engine)
    _add_summary(grep_engine, event_day=DAY + timedelta(days=2))

    result = _grep(grep_engine, mode=mode, **WINDOW)

    assert result["degraded_to_fts"] is True
    assert _summary_ids(result) == [inside]
