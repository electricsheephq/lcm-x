"""Full-text any-term retry on parenthesized queries."""

import json
from types import SimpleNamespace

import pytest

from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryDAG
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
    assert queries == [query, retry]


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
