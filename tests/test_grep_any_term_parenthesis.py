"""Full-text any-term retry, including parenthesized queries and sort order."""

import json
from types import SimpleNamespace

import pytest

from hermes_lcm import tools
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryDAG
from hermes_lcm.externalize import DEFAULT_LARGE_OUTPUT_DIRNAME
from hermes_lcm.mcp_reader import StoreReader
from hermes_lcm.store import MessageStore
from hermes_lcm.tools import lcm_grep


@pytest.fixture
def grep_engine(tmp_path):
    config = LCMConfig(database_path=str(tmp_path / "grep.db"))
    store = MessageStore(config.database_path)
    dag = SummaryDAG(config.database_path)
    try:
        yield SimpleNamespace(
            _config=config, _store=store, _dag=dag, current_session_id="grep-session",
        )
    finally:
        dag.close()
        store.close()


@pytest.fixture
def trip_rows(grep_engine):
    store = grep_engine._store
    session = grep_engine.current_session_id
    targets = [
        store.append(session, {"role": "user", "content": content})
        for content in ("trip home", "flight AB123")
    ]
    fillers = [
        store.append(session, {"role": "user", "content": f"filler note {i} written in the log"})
        for i in range(40)
    ]
    return targets, fillers


@pytest.mark.parametrize("query", ["trip home in March flight AB123", "trip home in March (flight AB123)"])
def test_grep_any_term_defaults_to_relevance(grep_engine, trip_rows, query):
    targets, _ = trip_rows
    args = {"query": query, "mode": "full_text", "limit": 40}
    payload = json.loads(lcm_grep(args, engine=grep_engine))

    assert payload["retried"] == "any_term"
    assert len(payload["results"]) == 40
    hits = {hit["store_id"] for hit in payload["results"]}
    assert set(targets) <= hits, (payload["sort"], sorted(set(targets) - hits))
    assert payload["sort"] == "relevance"


@pytest.mark.parametrize("blank_sort", [None, "", "  "])
def test_grep_any_term_treats_blank_sort_as_no_order(grep_engine, trip_rows, blank_sort):
    targets, _ = trip_rows
    args = {
        "query": "trip home in March flight AB123", "mode": "full_text",
        "limit": 40, "sort": blank_sort,
    }
    payload = json.loads(lcm_grep(args, engine=grep_engine))

    assert payload["retried"] == "any_term"
    assert payload["sort"] == "relevance"
    assert set(targets) <= {hit["store_id"] for hit in payload["results"]}


def test_grep_any_term_keeps_unknown_sort_on_default_order(grep_engine, trip_rows):
    _, fillers = trip_rows
    args = {
        "query": "trip home in March flight AB123", "mode": "full_text",
        "limit": 40, "sort": "newest",
    }
    payload = json.loads(lcm_grep(args, engine=grep_engine))

    assert payload["retried"] == "any_term"
    assert payload["sort"] == "recency"
    assert [hit["store_id"] for hit in payload["results"]] == fillers[::-1]


def test_grep_any_term_keeps_explicit_recency(grep_engine, trip_rows):
    _, fillers = trip_rows
    args = {
        "query": "trip home in March flight AB123", "mode": "full_text",
        "limit": 40, "sort": "recency",
    }
    payload = json.loads(lcm_grep(args, engine=grep_engine))

    assert payload["retried"] == "any_term"
    assert payload["sort"] == "recency"
    assert [hit["store_id"] for hit in payload["results"]] == fillers[::-1]


def test_grep_any_term_keeps_explicit_relevance(grep_engine, trip_rows):
    targets, _ = trip_rows
    args = {
        "query": "trip home in March flight AB123", "mode": "full_text",
        "limit": 40, "sort": "relevance",
    }
    payload = json.loads(lcm_grep(args, engine=grep_engine))

    assert payload["retried"] == "any_term"
    assert payload["sort"] == "relevance"
    assert set(targets) <= {hit["store_id"] for hit in payload["results"]}


def test_grep_first_pass_keeps_default_recency(grep_engine, trip_rows):
    _, fillers = trip_rows
    args = {"query": "written in the log", "mode": "full_text", "limit": 40}
    payload = json.loads(lcm_grep(args, engine=grep_engine))

    assert "retried" not in payload
    assert payload["sort"] == "recency"
    assert [hit["store_id"] for hit in payload["results"]] == fillers[::-1]


def test_grep_prose_parenthesis_retries_as_any_term(grep_engine):
    for content in ("trip home", "flight AB123"):
        grep_engine._store.append(grep_engine.current_session_id, {"role": "user", "content": content})

    query = "trip home in March (flight AB123)"
    control_query = query.replace("(", "").replace(")", "")
    control = json.loads(lcm_grep({"query": control_query, "mode": "full_text"}, engine=grep_engine))
    assert control["total_results"] == 2
    assert control["retried"] == "any_term"

    payload = json.loads(lcm_grep({"query": query, "mode": "full_text"}, engine=grep_engine))
    assert payload["query"] == query
    assert (payload["total_results"], payload.get("retried")) == (2, "any_term"), {
        "total_results": payload["total_results"],
        "retried_present": "retried" in payload,
        "control_total_results": control["total_results"],
        "control_retried": control["retried"],
    }


@pytest.mark.parametrize(("query", "retry"), [
    ("alpha () (missing words)", "alpha OR missing OR words"),
    ("alpha (missing words", "alpha OR missing OR words"),
    ("(alpha) missing", "alpha OR missing"),
    ("alpha missing", "alpha OR missing"),
])
def test_grep_retry_builds_safe_operands(grep_engine, monkeypatch, query, retry):
    store = grep_engine._store
    target = store.append(grep_engine.current_session_id, {"role": "user", "content": "alpha"})
    search = store.search
    queries = []

    def capture(query, **kwargs):
        queries.append(query)
        return search(query, **kwargs)

    monkeypatch.setattr(store, "search", capture)
    payload = json.loads(lcm_grep({"query": query, "mode": "full_text"}, engine=grep_engine))

    assert payload["query"] == query
    assert payload["total_results"] == 1
    assert [hit["store_id"] for hit in payload["results"]] == [target]
    assert payload["retried"] == "any_term"
    assert "message_search_error" not in payload
    assert queries == [query, retry, retry]  # the last one in the stemmed index


def test_grep_retry_keeps_parenthesis_inside_phrase(grep_engine, monkeypatch):
    store = grep_engine._store
    phrase = '"road (OR loop)"'
    target = store.append(grep_engine.current_session_id, {"role": "user", "content": "road (OR loop)"})
    store.append(grep_engine.current_session_id, {"role": "user", "content": "road extra or loop"})
    search = store.search
    queries = []

    def capture(query, **kwargs):
        queries.append(query)
        return search(query, **kwargs)

    monkeypatch.setattr(store, "search", capture)
    query = f"{phrase} (missing)"
    payload = json.loads(lcm_grep({"query": query, "mode": "full_text"}, engine=grep_engine))

    assert payload["query"] == query
    assert payload["retried"] == "any_term"
    assert [hit["store_id"] for hit in payload["results"]] == [target]
    assert queries == [query, f"{phrase} OR missing"]


@pytest.mark.parametrize("operator", ["OR", "NOT", "AND", "NEAR"])
def test_grep_parenthesized_operator_query_keeps_zero_hits(grep_engine, operator):
    grep_engine._store.append(grep_engine.current_session_id, {"role": "user", "content": "alpha"})
    query = f"(alpha {operator} beta) gamma"
    payload = json.loads(lcm_grep({"query": query, "mode": "full_text"}, engine=grep_engine))

    assert payload["query"] == query
    assert payload["total_results"] == 0
    assert "message_search_error" not in payload
    assert "retried" not in payload


def test_grep_reader_any_term_ranks_history_without_rescanning_payloads(
    grep_engine, trip_rows, tmp_path, monkeypatch,
):
    targets, _ = trip_rows
    config = grep_engine._config
    reader = StoreReader(config.database_path, tmp_path, config=config)
    search = tools._lcm_grep_full_text
    passes = []

    def capture(args, **kwargs):
        passes.append(dict(args))
        return search(args, **kwargs)

    monkeypatch.setattr(tools, "_lcm_grep_full_text", capture)
    text, is_error = reader.call("lcm_grep", {
        "query": "trip home in March (flight AB123)", "limit": 40, "externalized_refs": [],
    })
    assert not is_error, text
    payload = json.loads(text)

    first_pass, retry, forms = passes
    assert forms["content_scope"] == "history" and forms["_stemmed"] and "externalized_refs" not in forms
    assert first_pass["_reader_default_payloads"] is True
    assert first_pass["externalized_refs"] == []
    assert retry["content_scope"] == "history"
    assert retry["_reader_default_payloads"] is False
    assert "externalized_refs" not in retry
    assert payload["content_scope"] == "both"
    assert payload["retried"] == "any_term"
    assert payload["sort"] == "relevance"
    assert len(payload["results"]) == 40
    assert set(targets) <= {hit["store_id"] for hit in payload["results"]}


@pytest.fixture
def payload_reader(grep_engine, tmp_path):
    session = grep_engine.current_session_id
    grep_engine._store.append(session, {"role": "user", "content": "Unrelated inventory log"})
    payload_dir = tmp_path / DEFAULT_LARGE_OUTPUT_DIRNAME
    payload_dir.mkdir()
    for ref, created_at, content in (
        ("older.json", 1, "quartz"),
        ("middle.json", 2, "sample quartz"),
        ("newer.json", 3, "another sample quartz"),
    ):
        (payload_dir / ref).write_text(json.dumps({
            "kind": "tool_result", "role": "tool", "tool_call_id": ref,
            "session_id": session, "content": content, "created_at": created_at,
            "content_chars": len(content), "content_bytes": len(content.encode("utf-8")),
        }), encoding="utf-8")
    config = grep_engine._config
    return StoreReader(config.database_path, tmp_path, config=config)


def test_grep_reader_any_term_defaults_to_relevance_for_payloads(payload_reader):
    args = {"query": "quartz zephyr", "limit": 2}
    default_text, default_error = payload_reader.call("lcm_grep", args)
    explicit_text, explicit_error = payload_reader.call("lcm_grep", {**args, "sort": "relevance"})
    assert not default_error, default_text
    assert not explicit_error, explicit_text

    default, explicit = json.loads(default_text), json.loads(explicit_text)
    for payload in (default, explicit):
        assert payload["retried"] == "any_term"
        assert payload["sort"] == "relevance"
        assert all(hit["type"] == "externalized" for hit in payload["results"])
    explicit_refs = [hit["ref"] for hit in explicit["results"]]
    assert explicit_refs == ["older.json", "middle.json"]
    assert [hit["ref"] for hit in default["results"]] == explicit_refs


@pytest.mark.parametrize(("args", "retried"), [
    ({"query": "quartz zephyr", "sort": "recency"}, "any_term"),
    ({"query": "quartz zephyr", "sort": "recency", "_payload_any_term_sort": "relevance"}, "any_term"),
    ({"query": "quartz sample"}, None),
])
def test_grep_reader_payloads_keep_recency(payload_reader, args, retried):
    text, is_error = payload_reader.call("lcm_grep", {**args, "limit": 2})
    assert not is_error, text
    payload = json.loads(text)
    assert payload.get("retried") == retried
    assert payload["sort"] == "recency"
    assert [hit["ref"] for hit in payload["results"]] == ["newer.json", "middle.json"]
