"""Tests for lcm_recall — the cross-conversation forever-memory recall tool.

Seeds summaries + chunks + raw messages across three synthetic sessions and
asserts the fused pipeline recalls cross-session WITHOUT a session filter, that
scope_bias and recency are soft ranking boosts (never filters), that chunk hits
dedupe against FTS by store_id, that rerank failures skip silently, and that the
degrade matrix (embeddings-off) still returns the FTS arm.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import sqlite3
import time
from types import SimpleNamespace

import pytest

from hermes_lcm import recall_delivery
import hermes_lcm.tools as lcm_tools
import hermes_lcm.vector_store as vector_store_module
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryDAG, SummaryNode
from hermes_lcm.embedding_provider import (
    VoyageError,
    resolve_provider as real_resolve_provider,
)
from hermes_lcm.ingest_protection import (
    EmbeddingPrivacyPolicyError,
    EmbeddingPrivacyResidualRefused,
    embedding_privacy_revision,
    embedding_provider_requires_privacy,
)
from hermes_lcm.store import MessageStore
from hermes_lcm.vector_store import EmbeddingIdentity, VectorStore

CURRENT = "session-cur"


class MockProvider:
    provider_id = "mock"
    model_id = "mock-model"
    dim = 2

    def __init__(self, vector=(1.0, 0.0)):
        self.vector = list(vector)
        self.queries: list[str] = []
        self.last_usage_tokens = 7

    def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return list(self.vector)


@pytest.fixture
def recall_engine(tmp_path):
    config = LCMConfig(
        database_path=str(tmp_path / "recall.db"),
        embeddings_enabled=True,
        embedding_provider="mock",
        embedding_model="mock-model",
        embedding_query_timeout_s=2.0,
        sensitive_patterns_enabled=True,
    )
    store = MessageStore(config.database_path, ingest_protection_config=config)
    dag = SummaryDAG(config.database_path)
    engine = SimpleNamespace(
        _config=config,
        _store=store,
        _dag=dag,
        _hermes_home=str(tmp_path),
        current_session_id=CURRENT,
    )
    try:
        yield engine
    finally:
        dag.close()
        store.close()


@pytest.mark.parametrize("query", ["VALUE_S1586_SHARD000007_0000", "api:v2", "part-42", "alpha_beta", "3.14"])
def test_recall_fts_arm_identifier_queries_literal_phrase_first(recall_engine, monkeypatch, query):
    engine = recall_engine
    target = engine._store.append("session-old", {"role": "user", "content": query})
    for i in range(80):
        engine._store.append(f"noise-{i}", {
            "role": "user", "content": "VALUE S1586 unrelated SHARD000007 different 0000 api part alpha 3",
        })
    original = lcm_tools._lcm_grep_full_text_with_deadline
    calls = []
    statements = []
    original_connect = sqlite3.connect

    def connect(*args, **kwargs):
        conn = original_connect(*args, **kwargs)
        conn.set_trace_callback(statements.append)
        return conn

    def capture(args, **kwargs):
        calls.append((dict(args), kwargs))
        return original(args, **kwargs)

    monkeypatch.setattr(lcm_tools, "_lcm_grep_full_text_with_deadline", capture)
    monkeypatch.setattr(sqlite3, "connect", connect)
    deadline = time.monotonic() + 5.0
    hits, error = lcm_tools._lcm_recall_fts_arm(
        engine, query, candidate_limit=10, deadline=deadline, excluded_session_ids=set(),
    )
    assert error is None
    assert len(calls) == 1
    assert calls[0][0]["query"] == f'"{query}"'
    assert calls[0][0]["_stemmed"] is True
    assert calls[0][0]["sort"] == "relevance"
    assert calls[0][1]["deadline"] == deadline
    assert [hit["store_id"] for hit in hits] == [target]
    assert hits.fts_index == "stem"
    from hermes_lcm.search_query import sanitize_fts5_query

    phrase = sanitize_fts5_query(f'"{query}"')
    assert any(" MATCH " in sql and phrase in sql for sql in statements)


def test_recall_fts_arm_identifier_literal_miss_falls_back_to_or_query(recall_engine, monkeypatch):
    engine = recall_engine
    engine._store.append("session-old", {"role": "user", "content": "VALUE scattered S1586"})
    deadline = time.monotonic() + 5.0
    expected = lcm_tools._lcm_recall_fts_arm(
        engine, "VALUE S1586", candidate_limit=10, deadline=deadline, excluded_session_ids=set(),
    )
    original = lcm_tools._lcm_grep_full_text_with_deadline
    calls = []

    def capture(args, **kwargs):
        calls.append((dict(args), kwargs))
        return original(args, **kwargs)

    monkeypatch.setattr(lcm_tools, "_lcm_grep_full_text_with_deadline", capture)
    actual = lcm_tools._lcm_recall_fts_arm(
        engine, "VALUE_S1586", candidate_limit=10, deadline=deadline, excluded_session_ids=set(),
    )
    assert [args["query"] for args, _ in calls] == ['"VALUE_S1586"', "VALUE OR S1586"]
    assert all(kwargs["deadline"] == deadline for _, kwargs in calls)
    assert calls[-1][0]["_allow_operators"] is True
    assert actual == expected
    assert actual[0].fts_index == expected[0].fts_index


@pytest.mark.parametrize("failure", [
    {"error": "full-text query timed out", "timeout": True},
    {"error": "full-text worker capacity exhausted"},
    {"message_search_error": "interrupted", "results": []},
])
def test_recall_fts_arm_identifier_literal_timeout_skips_or_fallback(recall_engine, monkeypatch, failure):
    calls = []

    def fail(args, **kwargs):
        calls.append(args["query"])
        return failure

    monkeypatch.setattr(lcm_tools, "_lcm_grep_full_text_with_deadline", fail)
    hits, error = lcm_tools._lcm_recall_fts_arm(
        recall_engine, "VALUE_S1586", candidate_limit=10,
        deadline=time.monotonic() + 2.0, excluded_session_ids=set(),
    )
    assert calls == ['"VALUE_S1586"']
    assert hits == []
    if "error" in failure:
        assert error is failure
    else:
        assert error == {"error": "full-text message search failed: interrupted"}


@pytest.mark.parametrize("literal_hit", [True, False])
def test_recall_fts_arm_identifier_literal_honors_exclusions(recall_engine, monkeypatch, literal_hit):
    engine = recall_engine
    engine._store.append("excluded", {"role": "user", "content": "VALUE_S1586"})
    target = engine._store.append("allowed", {
        "role": "user", "content": "VALUE_S1586" if literal_hit else "VALUE scattered S1586",
    })
    original = lcm_tools._lcm_grep_full_text_with_deadline
    calls = []
    excluded = {"excluded"}

    def capture(args, **kwargs):
        calls.append(dict(args))
        assert args["_excluded_session_ids"] is excluded
        return original(args, **kwargs)

    monkeypatch.setattr(lcm_tools, "_lcm_grep_full_text_with_deadline", capture)
    hits, error = lcm_tools._lcm_recall_fts_arm(
        engine, "VALUE_S1586", candidate_limit=10,
        deadline=time.monotonic() + 5.0, excluded_session_ids=excluded,
    )
    assert error is None
    assert calls[0]["query"] == '"VALUE_S1586"'
    assert len(calls) == (1 if literal_hit else 2)
    assert [hit["store_id"] for hit in hits] == [target]
    assert all(hit["session_id"] == "allowed" for hit in hits)


@pytest.mark.parametrize(("query", "expected_query", "operators", "sort"), [
    ("What name did we give the beagle puppy?", "name OR we OR give OR beagle OR puppy", True, "relevance"),
    ("art-related", "art OR related", True, "relevance"),
    ('"VALUE_S1586"', '"VALUE S1586"', True, "relevance"),
    ("東京_42", "東京 OR 42", True, "relevance"),
    ("🚀_42", "🚀_42", False, "relevance"),
    ("VALUE_S1586 extra", "VALUE OR S1586 OR extra", True, "relevance"),
    ("single42", "single42", True, "relevance"),
    ("what did the?", "what did the?", False, "recency"),
])
def test_recall_fts_arm_natural_language_and_hyphenated_queries_unchanged(
    recall_engine, monkeypatch, query, expected_query, operators, sort,
):
    # Golden request and complete arm payload from the pre-fix route.
    calls = []
    excluded = {"excluded"}
    deadline = time.monotonic() + 5.0

    def respond(args, **kwargs):
        calls.append((args, kwargs))
        return {"fts_index": "stem", "results": [{
            "store_id": 7, "session_id": "old", "role": "user", "timestamp": 123,
            "snippet": "fixed source excerpt", "source": "fixture",
        }]}

    monkeypatch.setattr(lcm_tools, "_lcm_grep_full_text_with_deadline", respond)
    hits, error = lcm_tools._lcm_recall_fts_arm(
        recall_engine, query, candidate_limit=10, deadline=deadline, excluded_session_ids=excluded,
    )
    assert error is None
    assert calls == [({
        "query": expected_query, "_allow_operators": operators, "_stemmed": True,
        "sort": sort, "mode": "recall", "session_scope": "all", "limit": 10,
        "_excluded_session_ids": excluded,
    }, {"engine": recall_engine, "deadline": deadline, "limit_cap": lcm_tools._LCM_GREP_HYBRID_CANDIDATE_CAP})]
    assert hits.fts_index == "stem"
    assert hits == [{
        "kind": "message_excerpt", "store_id": 7, "session_id": "old", "source": "fixture",
        "role": "user", "timestamp": 123, "content_offset": 0,
        "snippet": "fixed source excerpt", "_fts_snippet": "fixed source excerpt",
        "from_current_session": False, "expand_hint": lcm_tools._lcm_recall_excerpt_expand_hint({
            "session_id": "old", "store_id": 7, "content_offset": 0,
        }),
    }]


def test_fulltext_recall_natural_language_question(recall_engine):
    engine = recall_engine
    engine._config.embeddings_enabled = False
    engine._store.append("session-old", {
        "role": "user",
        "content": "We adopted a beagle puppy last spring and named him Biscuit.",
    })
    engine._store.append("session-other", {
        "role": "user", "content": "Quarterly budget review moved to Thursday afternoon.",
    })

    payload = json.loads(lcm_tools.lcm_recall(
        {"query": "What name did we give the beagle puppy?"}, engine=engine,
    ))
    assert payload["hits"]
    assert payload["hits"][0]["session_id"] == "session-old"
    assert payload["provenance"]["coverage"]["fts"] == "ok"
    assert payload["degraded"] is True


@pytest.mark.parametrize("query", ["what did the?", "?!,", "and OR the!"])
def test_fulltext_recall_empty_content_query_keeps_raw_path(recall_engine, monkeypatch, query):
    from hermes_lcm.search_query import build_recall_or_query

    assert build_recall_or_query(query) == ""
    engine = recall_engine
    engine._config.embeddings_enabled = False
    engine._store.append("session-old", {"role": "user", "content": "what did the"})
    original = lcm_tools._lcm_grep_full_text_with_deadline
    calls = []

    def capture(args, **kwargs):
        calls.append(dict(args))
        return original(args, **kwargs)

    monkeypatch.setattr(lcm_tools, "_lcm_grep_full_text_with_deadline", capture)
    payload = json.loads(lcm_tools.lcm_recall({"query": query}, engine=engine))
    assert calls[0]["query"] == query
    assert not calls[0].get("_allow_operators", False)
    assert calls[0].get("sort", "recency") == "recency"
    expected = json.loads(lcm_tools._lcm_grep_full_text(
        {"query": query, "session_scope": "all"}, engine=engine,
    ))
    assert [hit["store_id"] for hit in payload["hits"]] == [
        hit["store_id"] for hit in expected["results"]
    ]
    assert payload["provenance"]["coverage"]["fts"] == "ok"
    assert payload["degraded"] is True


@pytest.mark.parametrize("mode", ["full_text", "semantic", "hybrid"])
def test_public_grep_cannot_enable_recall_operators(recall_engine, monkeypatch, mode):
    engine = recall_engine
    engine._config.embeddings_enabled = False
    engine._store.append("session-old", {"role": "user", "content": "beagle puppy"})
    original = engine._store.search
    operator_flags = []

    def capture(query, **kwargs):
        operator_flags.append(kwargs.get("allow_operators"))
        return original(query, **kwargs)

    monkeypatch.setattr(engine._store, "search", capture)
    hits, error = lcm_tools._lcm_recall_fts_arm(
        engine, "beagle puppy", candidate_limit=10,
        deadline=time.monotonic() + 2.0, excluded_session_ids=set(),
    )
    assert error is None
    assert hits
    assert operator_flags == [True]

    args = {"query": "beagle OR puppy", "session_scope": "all", "mode": mode}
    ordinary = json.loads(lcm_tools.lcm_grep(args, engine=engine))
    crafted = json.loads(lcm_tools.lcm_grep(
        {**args, "_allow_operators": True}, engine=engine,
    ))
    assert crafted == ordinary
    assert crafted["results"]
    assert operator_flags == [True, False, False]


@pytest.fixture
def grep_operator_engine(recall_engine):
    for content in ("alpha", "beta", "alpha or beta"):
        recall_engine._store.append(CURRENT, {"role": "user", "content": content})
    return recall_engine


def test_grep_agent_or_matches_all_three_rows(grep_operator_engine):
    payload = json.loads(lcm_tools.lcm_grep({"query": "alpha OR beta"}, engine=grep_operator_engine))
    assert {hit["snippet"].replace(">>>", "").replace("<<<", "") for hit in payload["results"]} == {
        "alpha", "beta", "alpha or beta",
    }
    assert payload["total_results"] == 3
    assert payload["sort"] == "recency"
    assert "retried" not in payload


def test_grep_agent_prefix_matches_deployment(recall_engine):
    target = recall_engine._store.append(CURRENT, {"role": "user", "content": "deployment"})
    payload = json.loads(lcm_tools.lcm_grep({"query": "deploy*"}, engine=recall_engine))
    assert [hit["store_id"] for hit in payload["results"]] == [target]
    assert "retried" not in payload


def test_grep_agent_not_excludes_both_row(grep_operator_engine):
    payload = json.loads(lcm_tools.lcm_grep({"query": "alpha NOT beta"}, engine=grep_operator_engine))
    assert len(payload["results"]) == 1
    assert "beta" not in payload["results"][0]["snippet"]
    assert "retried" not in payload


@pytest.mark.parametrize("layer", ["store", "dag"])
def test_grep_zero_hit_not_never_retries(recall_engine, layer):
    for content in (
        "deploy staging done", "staging cluster rebooted", "this is not related at all",
    ):
        if layer == "store":
            recall_engine._store.append(CURRENT, {"role": "user", "content": content})
        else:
            recall_engine._dag.add_node(SummaryNode(
                session_id=CURRENT, depth=0, summary=content,
                token_count=6, source_ids=[], source_type="messages",
            ))
    payload = json.loads(lcm_tools.lcm_grep({"query": "deploy NOT staging"}, engine=recall_engine))
    assert payload["results"] == []
    assert payload["total_results"] == 0
    assert "retried" not in payload


@pytest.mark.parametrize("query", ["OR", "NOT", "NEAR", "OR NOT"])
def test_grep_operator_only_queries_stay_on_fts(recall_engine, monkeypatch, query):
    for target in (recall_engine._store, recall_engine._dag):
        monkeypatch.setattr(target, "_search_like", lambda *a, **kw: pytest.fail("operator-only LIKE scan"))
    payload = json.loads(lcm_tools.lcm_grep({"query": query}, engine=recall_engine))
    assert payload["results"] == []
    assert "message_search_error" not in payload
    assert "retried" not in payload


@pytest.mark.parametrize(("query", "contents"), [
    ("(alpha OR gamma) beta", ("alpha beta", "gamma beta", "alpha gamma")),
    ("alpha NEAR beta", ("alpha beta", "alpha near beta", "alpha", "beta")),
])
@pytest.mark.parametrize("layer", ["store", "dag"])
def test_grep_neutralized_forms_match_main(recall_engine, query, contents, layer):
    for content in contents:
        if layer == "store":
            recall_engine._store.append(CURRENT, {"role": "user", "content": content})
        else:
            recall_engine._dag.add_node(SummaryNode(
                session_id=CURRENT, depth=0, summary=content,
                token_count=4, source_ids=[], source_type="messages",
            ))
    target = getattr(recall_engine, "_" + layer)
    identity = (lambda hit: hit["store_id"]) if layer == "store" else (lambda hit: hit.node_id)
    expected = [identity(hit) for hit in target.search(query, session_id=CURRENT, sort="recency")]
    actual = [identity(hit) for hit in target.search(
        query, session_id=CURRENT, sort="recency", agent_operators=True,
    )]
    assert actual == expected
    payload = json.loads(lcm_tools.lcm_grep({"query": query}, engine=recall_engine))
    key = "store_id" if layer == "store" else "node_id"
    assert [hit[key] for hit in payload["results"]] == expected
    assert "retried" not in payload


@pytest.mark.parametrize("word", ["NOT", "NEAR", "OR", "AND"])
def test_grep_retry_keeps_quoted_operator_words_literal(recall_engine, monkeypatch, word):
    recall_engine._store.append(CURRENT, {"role": "user", "content": "alpha beta"})
    original = recall_engine._store.search
    queries = []

    def capture(query, **kwargs):
        queries.append(query)
        return original(query, **kwargs)

    monkeypatch.setattr(recall_engine._store, "search", capture)
    payload = json.loads(lcm_tools.lcm_grep({"query": f'alpha "{word}" beta'}, engine=recall_engine))
    assert payload["total_results"] == 1
    assert payload["retried"] == "any_term"
    assert queries == [f'alpha "{word}" beta', f'alpha OR "{word}" OR beta']


@pytest.mark.parametrize(("query", "content", "retry"), [
    ("deploy* missing", "deployment", "deploy* OR missing"),
    ("the launch", "the", "the OR launch"),
    ('"alpha OR beta" gamma', "alpha or beta", '"alpha OR beta" OR gamma'),
    ('"not now" gamma', "not now", '"not now" OR gamma'),
    ('alpha "NOT" beta', "not", 'alpha OR "NOT" OR beta'),
    ("deploy* missing deploy*", "deployment", "deploy* OR missing"),
])
@pytest.mark.parametrize("layer", ["store", "dag"])
def test_grep_retry_preserves_own_operands(recall_engine, monkeypatch, query, content, retry, layer):
    target = getattr(recall_engine, "_" + layer)
    if layer == "store":
        target.append(CURRENT, {"role": "user", "content": content})
    else:
        target.add_node(SummaryNode(
            session_id=CURRENT, depth=0, summary=content,
            token_count=4, source_ids=[], source_type="messages",
        ))
    original = target.search
    queries = []

    def capture(query, **kwargs):
        queries.append(query)
        return original(query, **kwargs)

    monkeypatch.setattr(target, "search", capture)
    payload = json.loads(lcm_tools.lcm_grep({"query": query}, engine=recall_engine))
    assert payload["query"] == query
    assert payload["total_results"] == 1
    assert payload["retried"] == "any_term"
    # Plain words go to the stemmed message index once more; summaries have none.
    assert queries == [query, retry] + [retry] * (layer == "store" and query == "the launch")


@pytest.mark.parametrize("layer", ["store", "dag"])
def test_grep_quoted_parentheses_preserve_or(recall_engine, layer):
    for content in ("function(foo)", "alpha"):
        if layer == "store":
            recall_engine._store.append(CURRENT, {"role": "user", "content": content})
        else:
            recall_engine._dag.add_node(SummaryNode(
                session_id=CURRENT, depth=0, summary=content,
                token_count=3, source_ids=[], source_type="messages",
            ))
    payload = json.loads(lcm_tools.lcm_grep(
        {"query": '"function(foo)" OR alpha'}, engine=recall_engine,
    ))
    assert payload["total_results"] == 2
    assert "retried" not in payload


def test_grep_bare_near_retry_omits_near(recall_engine, monkeypatch):
    recall_engine._store.append(CURRENT, {"role": "user", "content": "alpha beta"})
    original = recall_engine._store.search
    queries = []

    def capture(query, **kwargs):
        queries.append(query)
        return original(query, **kwargs)

    monkeypatch.setattr(recall_engine._store, "search", capture)
    payload = json.loads(lcm_tools.lcm_grep({"query": "alpha NEAR beta"}, engine=recall_engine))
    assert payload["total_results"] == 1
    assert payload["retried"] == "any_term"
    assert queries == ["alpha NEAR beta", "alpha OR beta", "alpha OR beta"]  # the last one in the stemmed index


@pytest.mark.parametrize(("query", "count"), [
    ("OR alpha", 2), ("alpha OR", 2), ("NOT alpha", 2),
    ("alpha OR OR beta", 1), ("alpha*beta", 1), ("*", 0),
    ('alpha OR "beta', 1), ("alpha OR (beta", 1),
])
def test_grep_invalid_operator_forms_are_safe(grep_operator_engine, query, count):
    payload = json.loads(lcm_tools.lcm_grep({"query": query}, engine=grep_operator_engine))
    assert "error" not in payload
    assert "message_search_error" not in payload
    assert payload["total_results"] == count


@pytest.mark.parametrize(("query", "retried", "count"), [
    ("alpha gamma", True, 1), ("alpha", False, 1), ("alpha beta", False, 1),
    ("alpha OR gamma", False, 1), ("gamma OR delta", False, 0),
    ("alpha 東京", False, 1), ("alpha 🚀", False, 1),
])
def test_grep_zero_hit_retry_is_bounded(recall_engine, monkeypatch, query, retried, count):
    recall_engine._store.append(CURRENT, {"role": "user", "content": "alpha beta"})
    original = recall_engine._store.search
    calls = []

    def capture(query, **kwargs):
        calls.append((query, kwargs))
        return original(query, **kwargs)

    monkeypatch.setattr(recall_engine._store, "search", capture)
    payload = json.loads(lcm_tools.lcm_grep({"query": query}, engine=recall_engine))
    assert payload["query"] == query
    assert payload["total_results"] == count
    assert (payload.get("retried") == "any_term") is retried
    # The third search reads the stems and adds other forms of the words behind the hits as typed.
    assert len(calls) == (3 if retried else 1)
    if retried:
        assert [(query, bool(kw.get("stemmed"))) for query, kw in calls[1:]] == [
            ("alpha OR gamma", False), ("alpha OR gamma", True)]
        assert calls[1][1]["allow_operators"] is True


def test_grep_one_word_without_a_hit_searches_once_more(recall_engine, monkeypatch):
    recall_engine._store.append(CURRENT, {"role": "user", "content": "alpha beta"})
    original, stems = recall_engine._store.search, []
    monkeypatch.setattr(recall_engine._store, "search", lambda query, **kwargs: (
        stems.append(bool(kwargs.get("stemmed"))) or original(query, **kwargs)))
    payload = json.loads(lcm_tools.lcm_grep({"query": "gamma"}, engine=recall_engine))
    assert (payload["total_results"], "retried" in payload, stems) == (0, False, [False, True])


@pytest.mark.parametrize(("query", "count", "retried"), [
    ("alpha OR beta", 3, False), ("alpha NOT beta", 1, False),
    ("deploy*", 1, False), ("alpha gamma", 2, True),
])
def test_grep_summary_operator_and_retry_parity(recall_engine, query, count, retried):
    for content in ("alpha", "beta", "alpha or beta", "deployment"):
        recall_engine._dag.add_node(SummaryNode(
            session_id=CURRENT, depth=0, summary=content,
            token_count=3, source_ids=[], source_type="messages",
        ))
    payload = json.loads(lcm_tools.lcm_grep({"query": query}, engine=recall_engine))
    assert len(payload["results"]) == count
    assert all(hit["type"] == "summary" for hit in payload["results"])
    assert (payload.get("retried") == "any_term") is retried
    # Existing direct DAG consumers still neutralize OR and strip prefixes.
    assert len(recall_engine._dag.search("alpha OR beta", session_id=CURRENT)) == 1
    assert recall_engine._dag.search("deploy*", session_id=CURRENT) == []


@pytest.mark.parametrize("layer", ["store", "dag"])
def test_grep_match_syntax_error_retries_neutralized_fts_once(recall_engine, monkeypatch, layer):
    import hermes_lcm.dag as dag_module
    import hermes_lcm.store as store_module

    recall_engine._store.append(CURRENT, {"role": "user", "content": "alpha or beta"})
    recall_engine._dag.add_node(SummaryNode(
        session_id=CURRENT, depth=0, summary="alpha or beta",
        token_count=3, source_ids=[], source_type="messages",
    ))
    target = getattr(recall_engine, "_" + layer)
    module = store_module if layer == "store" else dag_module
    original = module.sanitize_fts5_query
    queries = []

    def broken_operator(query, **kwargs):
        return "alpha OR" if kwargs.get("agent_operators") else original(query, **kwargs)

    monkeypatch.setattr(module, "sanitize_fts5_query", broken_operator)
    monkeypatch.setattr(target, "_search_like", lambda *a, **kw: pytest.fail("syntax error reached LIKE"))
    target._conn.set_trace_callback(queries.append)
    assert len(target.search("alpha OR beta", session_id=CURRENT, agent_operators=True)) == 1
    table = "messages_fts" if layer == "store" else "nodes_fts"
    match_queries = [sql for sql in queries if f"WHERE {table} MATCH" in sql]
    assert len(match_queries) == 2
    assert "MATCH 'alpha OR'" in match_queries[0]
    assert "MATCH 'alpha or beta'" in match_queries[1]


@pytest.mark.parametrize("layer", ["store", "dag"])
def test_grep_second_match_syntax_error_falls_back_like_main(recall_engine, monkeypatch, layer):
    import hermes_lcm.dag as dag_module
    import hermes_lcm.store as store_module

    recall_engine._store.append(CURRENT, {"role": "user", "content": "alpha beta"})
    recall_engine._dag.add_node(SummaryNode(
        session_id=CURRENT, depth=0, summary="alpha beta",
        token_count=2, source_ids=[], source_type="messages",
    ))
    target = getattr(recall_engine, "_" + layer)
    module = store_module if layer == "store" else dag_module
    expected = target._search_like("alpha beta", session_id=CURRENT)
    original = target._search_like
    like_queries = []
    match_queries = []

    def capture_like(query, **kwargs):
        like_queries.append(query)
        return original(query, **kwargs)

    # Both the agent form and the neutralized retry produce MATCH syntax errors.
    monkeypatch.setattr(module, "sanitize_fts5_query", lambda *a, **kw: "alpha OR")
    monkeypatch.setattr(target, "_search_like", capture_like)
    target._conn.set_trace_callback(match_queries.append)
    assert target.search("alpha beta", session_id=CURRENT, agent_operators=True) == expected
    assert like_queries == ["alpha beta"]
    table = "messages_fts" if layer == "store" else "nodes_fts"
    assert len([sql for sql in match_queries if f"WHERE {table} MATCH" in sql]) == 2


def test_recall_portland_or_keeps_existing_composition(recall_engine, monkeypatch):
    from hermes_lcm.search_query import sanitize_fts5_query

    recall_engine._config.embeddings_enabled = False
    recall_engine._store.append(CURRENT, {"role": "user", "content": "Portland or hotel"})
    original = recall_engine._store.search
    queries = []

    def capture(query, **kwargs):
        queries.append((query, kwargs))
        return original(query, **kwargs)

    monkeypatch.setattr(recall_engine._store, "search", capture)
    payload = json.loads(lcm_tools.lcm_recall({"query": "Portland, OR hotel"}, engine=recall_engine))
    assert payload["hits"]
    assert queries[0][0] == "Portland OR hotel"  # Recall's existing content-term OR composition.
    assert queries[0][1]["allow_operators"] is True
    assert not queries[0][1].get("agent_operators")
    assert sanitize_fts5_query("Portland, OR hotel") == "Portland or hotel"


def test_recall_or_emoji_signal_survives_launch_distractors(recall_engine, monkeypatch):
    engine = recall_engine
    target = engine._store.append("emoji", {"role": "user", "content": "launch 🚀"})
    for index in range(40):
        engine._store.append(f"launch-{index}", {"role": "user", "content": "launch"})
    original = engine._store._search_like
    like_queries = []

    def capture(query, **kwargs):
        like_queries.append(query)
        return original(query, **kwargs)

    monkeypatch.setattr(engine._store, "_search_like", capture)
    hits, error = lcm_tools._lcm_recall_fts_arm(
        engine, "launch 🚀", candidate_limit=5,
        deadline=time.monotonic() + 2.0, excluded_session_ids=set(),
    )
    assert error is None
    assert target in [hit["store_id"] for hit in hits]
    assert len(hits) <= 5
    assert like_queries == ["launch 🚀"]


def test_recall_or_cjk_keeps_existing_like_route(recall_engine, monkeypatch):
    from hermes_lcm.search_query import build_recall_or_query

    target = recall_engine._store.append("cjk", {"role": "user", "content": "launch 東京"})
    original = recall_engine._store._search_like
    like_queries = []

    def capture(query, **kwargs):
        like_queries.append(query)
        return original(query, **kwargs)

    monkeypatch.setattr(recall_engine._store, "_search_like", capture)
    hits, error = lcm_tools._lcm_recall_fts_arm(
        recall_engine, "launch 東京", candidate_limit=5,
        deadline=time.monotonic() + 2.0, excluded_session_ids=set(),
    )
    assert error is None
    assert [hit["store_id"] for hit in hits] == [target]
    assert like_queries == [build_recall_or_query("launch 東京")] == ["launch OR 東京"]


@pytest.mark.parametrize("delta", [False, True])
def test_recall_or_answer_ready_centers_content_term(recall_engine, delta):
    recall_engine._config.embeddings_enabled = False
    content = "somewhere Zebrawood " + "filler " * 500 + "zEBra now " + "tail " * 500
    store_id = recall_engine._store.append("late-term", {"role": "user", "content": content})
    store_ids = {store_id}
    if delta:
        store_ids.add(recall_engine._store.append("late-term-other", {"role": "user", "content": content}))
    payload = json.loads(lcm_tools.lcm_recall({
        "query": "where is Zebra now", "detail": "answer_ready", "limit": 1,
        **({"seen_refs": []} if delta else {}),
    }, engine=recall_engine))
    hit = payload["hits"][0]
    assert hit["store_id"] in store_ids
    assert "zEBra now" in hit["content"]
    assert hit["evidence_span"]["char_start"] == content.index("zEBra")
    if delta:
        refill = json.loads(lcm_tools.lcm_recall({
            "query": "where is Zebra now", "detail": "answer_ready", "limit": 1,
            "seen_refs": [hit["exact_ref"]],
        }, engine=recall_engine))["hits"][0]
        assert refill["store_id"] in store_ids - {hit["store_id"]}
        assert "zEBra now" in refill["content"]
        assert refill["evidence_span"]["char_start"] == content.index("zEBra")


def _add_summary(
    engine,
    summary,
    *,
    session_id,
    created_at,
    latest_at=None,
    source_ids=None,
):
    return engine._dag.add_node(
        SummaryNode(
            session_id=session_id,
            depth=0,
            summary=summary,
            token_count=20,
            source_token_count=40,
            source_ids=list(source_ids or []),
            source_type="messages",
            created_at=created_at,
            earliest_at=created_at,
            latest_at=latest_at if latest_at is not None else created_at,
            expand_hint=f"Expand {summary[:20]}",
        )
    )


def _seed_summary_vectors(engine, rows, *, provider="mock", model="mock-model"):
    store = VectorStore(engine._store.db_path, config=engine._config)
    try:
        revision = (
            embedding_privacy_revision(engine._config)
            if embedding_provider_requires_privacy(provider)
            else ""
        )
        store.register_profile(model, provider, 2, revision=revision)
        identity = store.capture_identity(model, provider=provider)
        for node_id, vector in rows:
            store.record_embedding(str(node_id), "summary", model, vector, identity=identity)
    finally:
        store.close()


def _chunk_identity():
    return EmbeddingIdentity.canonical("mock", "mock-model", "", 2, "float32", "little", "chunk")


def _seed_chunk_vectors(engine, rows):
    """rows: (store_id, chunk_index, char_start, char_end, vector)."""
    store = VectorStore(engine._store.db_path, config=engine._config)
    try:
        store.register_profile("mock-model", "mock", 2, task="chunk")
        identity = _chunk_identity()
        for store_id, chunk_index, char_start, char_end, vector in rows:
            store.record_chunk_embedding(
                f"{store_id}:{chunk_index}",
                "mock-model",
                vector,
                store_id=store_id,
                chunk_index=chunk_index,
                char_start=char_start,
                char_end=char_end,
                token_estimate=5,
                identity=identity,
            )
    finally:
        store.close()


@pytest.mark.parametrize("include", ["all", "summaries"])
def test_recall_empty_summary_scope_preserves_full_text_order(recall_engine, monkeypatch, include):
    engine = recall_engine
    for session in (CURRENT, "session-other"):
        engine._store.append(session, {"role": "user", "content": "unique recall marker"})
    # Excluding the nonmatching session sends a real session filter to both KNNs.
    engine._store.append("excluded", {"role": "user", "content": "unrelated text"})
    _seed_summary_vectors(engine, [])
    _seed_chunk_vectors(engine, [])
    monkeypatch.setattr(lcm_tools, "resolve_provider", lambda _config: MockProvider())
    args = {"query": "unique recall marker", "exclude_session_ids": ["excluded"], "limit": 5}
    baseline = json.loads(lcm_tools.lcm_recall({**args, "include": "verbatim"}, engine=engine))
    result = json.loads(lcm_tools.lcm_recall({**args, "include": include}, engine=engine))

    assert len(baseline["hits"]) == 2
    assert result["hits"] == baseline["hits"]
    assert result["provenance"]["coverage"]["summary"] == "full"
    assert "summary vectors are unavailable" not in result.get("degraded_reason", "")


def _freeze_vector_store_clock(monkeypatch, clock):
    """Put the vector store on the same synthetic clock as the tool.

    The recall budget is one absolute deadline read by both ``tools`` and the
    store's full-corpus scan. Freezing only the tool's clock leaves the store on
    real time, so it sees the synthetic deadline as already expired and reports
    ``coverage='bounded'`` before scoring a single batch.
    """
    monkeypatch.setattr(vector_store_module, "_monotonic", lambda: clock[0])


def _recall(engine, monkeypatch, provider=None, **args):
    provider = provider or MockProvider()
    if embedding_provider_requires_privacy(provider.provider_id):
        store = VectorStore(engine._store.db_path, config=engine._config)
        try:
            store.register_profile(
                provider.model_id,
                provider.provider_id,
                2,
                revision=embedding_privacy_revision(engine._config),
            )
            store.register_profile(
                provider.model_id,
                provider.provider_id,
                2,
                revision=embedding_privacy_revision(engine._config),
                task="chunk",
            )
        finally:
            store.close()
    monkeypatch.setattr(lcm_tools, "resolve_provider", lambda _config: provider)
    query = str(args.pop("query", "kanban dashboard sprint"))
    payload = json.loads(lcm_tools.lcm_recall({"query": query, **args}, engine=engine))
    return payload


def _summary_hit(engine, node_id):
    node = engine._dag.get_node(node_id)
    assert node is not None
    return {
        "kind": "summary",
        "node_id": node.node_id,
        "session_id": node.session_id,
        "timestamp": node.latest_at or node.created_at or 0,
        "snippet": node.summary[:300],
        "from_current_session": node.session_id == engine.current_session_id,
        "expand_hint": f"lcm_load_session(session_id='{node.session_id}')",
    }


def _non_strict(engine):
    """Pin a case to the pre-F35 delivery by disabling reference-strict.

    These cases exercise answer_ready MECHANICS (session diversity, the
    hydration budget, the response cap) using summary hits, which the default
    reference-strict delivery no longer hands out as evidence. Running them on
    the disabled path keeps them exercising the mechanic they were written for
    and doubles as the byte-identity guarantee for the opt-out.
    """
    engine._config.recall_reference_strict = False
    return engine


def _patch_summary_arm(monkeypatch, hits):
    monkeypatch.setattr(
        lcm_tools,
        "_lcm_recall_summary_arm",
        lambda *_args, **_kwargs: (list(hits), "full", len(hits), len(hits), [], None),
    )


def test_voyage_chunk_recall_uses_context_model(recall_engine, monkeypatch):
    summary = MockProvider()
    summary.provider_id = "voyage"
    summary.model_id = "voyage-3"
    chunk = MockProvider(vector=(0.0, 1.0))
    chunk.provider_id = "voyage"
    chunk.model_id = "voyage-context-4"
    recall_engine._config.embedding_provider = "voyage"
    recall_engine._config.embedding_model = "voyage-3"
    store = VectorStore(recall_engine._store.db_path, config=recall_engine._config)
    try:
        store.register_profile(
            "voyage-context-4",
            "voyage",
            2,
            revision=embedding_privacy_revision(recall_engine._config),
            task="chunk",
        )
    finally:
        store.close()

    def resolve(config):
        return chunk if config.embedding_model == "voyage-context-4" else summary

    captured = {}

    def chunk_arm(_engine, *, query_vector, provider, **_kwargs):
        captured["model"] = provider.model_id
        captured["query_vector"] = query_vector
        return [], "none", None, None

    monkeypatch.setattr(lcm_tools, "resolve_provider", resolve)
    monkeypatch.setattr(lcm_tools, "_lcm_recall_fts_arm", lambda *_a, **_k: ([], None))
    monkeypatch.setattr(lcm_tools, "_lcm_recall_chunk_arm", chunk_arm)

    json.loads(
        lcm_tools.lcm_recall(
            {"query": "context query", "include": "verbatim"},
            engine=recall_engine,
        )
    )

    assert summary.queries == []
    assert chunk.queries == ["context query"]
    assert captured == {
        "model": "voyage-context-4",
        "query_vector": [0.0, 1.0],
    }


def test_recall_cloud_summary_query_is_protected_with_durable_redaction_off(
    recall_engine, monkeypatch
):
    recall_engine._config.embedding_provider = "voyage"
    recall_engine._config.embedding_model = "voyage-4-large"
    recall_engine._config.sensitive_patterns_enabled = False
    recall_engine._config.embedding_privacy_enabled = True
    secret = "abcdefghijklmnop"
    raw_query = f"summary privacy api_key={secret}"
    recall_engine._store.append(CURRENT, {"role": "user", "content": raw_query})
    provider = MockProvider()
    provider.provider_id = "voyage"
    provider.model_id = "voyage-4-large"
    _recall(
        recall_engine,
        monkeypatch,
        provider=provider,
        query=raw_query,
        include="summaries",
    )

    assert len(provider.queries) == 1
    assert secret not in provider.queries[0]
    assert "[LCM embedding privacy: name=api_key]" in provider.queries[0]


def test_recall_cloud_privacy_opt_out_sends_raw_query_without_policy_error(
    recall_engine, monkeypatch
):
    recall_engine._config.embedding_provider = "voyage"
    recall_engine._config.embedding_model = "voyage-4-large"
    recall_engine._config.sensitive_patterns_enabled = False
    recall_engine._config.embedding_privacy_enabled = False
    raw_query = "summary privacy api_key=abcdefghijklmnop"
    provider = MockProvider()
    provider.provider_id = "voyage"
    provider.model_id = "voyage-4-large"

    _recall(
        recall_engine,
        monkeypatch,
        provider=provider,
        query=raw_query,
        include="summaries",
    )

    assert provider.queries == [raw_query]


def test_recall_voyage_error_still_degrades_to_fts(recall_engine, monkeypatch):
    recall_engine._config.embedding_provider = "voyage"
    recall_engine._config.embedding_model = "voyage-4-large"
    recall_engine._store.append(
        CURRENT,
        {
            "role": "user",
            "content": "kanban dashboard sprint transient voyage failure fallback",
        },
    )

    class FailingVoyageProvider(MockProvider):
        provider_id = "voyage"
        model_id = "voyage-4-large"

        def embed_query(self, _text):
            raise VoyageError("network", "temporary network failure")

    payload = _recall(
        recall_engine,
        monkeypatch,
        provider=FailingVoyageProvider(),
        include="all",
    )

    assert payload["degraded"] is True
    assert "query embedding failed: temporary network failure" in payload[
        "degraded_reason"
    ]
    assert payload["hits"]
    assert all(hit["kind"] == "message_excerpt" for hit in payload["hits"])


def test_recall_cloud_chunk_query_is_protected_with_durable_redaction_off(
    recall_engine, monkeypatch
):
    recall_engine._config.embedding_provider = "voyage"
    recall_engine._config.embedding_model = "voyage-4-large"
    recall_engine._config.sensitive_patterns_enabled = False
    recall_engine._config.embedding_privacy_enabled = True
    secret = "abcdefghijklmnop"
    raw_query = f"chunk privacy api_key={secret}"
    recall_engine._store.append(CURRENT, {"role": "user", "content": raw_query})
    provider = MockProvider()
    provider.provider_id = "voyage"
    provider.model_id = "voyage-4-large"
    _recall(
        recall_engine,
        monkeypatch,
        provider=provider,
        query=raw_query,
        include="verbatim",
    )

    assert len(provider.queries) == 1
    assert secret not in provider.queries[0]
    assert "[LCM embedding privacy: name=api_key]" in provider.queries[0]


def test_recall_returns_cross_session_summaries_without_a_filter(recall_engine, monkeypatch):
    other_a = _add_summary(recall_engine, "kanban board dashboard sprint plan", session_id="session-a", created_at=10.0)
    other_b = _add_summary(recall_engine, "fleet archive sprint board", session_id="session-b", created_at=11.0)
    here = _add_summary(recall_engine, "unrelated current note", session_id=CURRENT, created_at=12.0)
    _seed_summary_vectors(
        recall_engine,
        [(other_a, [1.0, 0.0]), (other_b, [0.9, 0.436]), (here, [0.0, 1.0])],
    )

    payload = _recall(recall_engine, monkeypatch, include="summaries", scope_bias=0.0, limit=5)

    node_ids = [hit["node_id"] for hit in payload["hits"]]
    assert node_ids[0] == other_a and other_b in node_ids
    # The strongest hits come from OTHER conversations — no session filter applied.
    sessions = {hit["session_id"] for hit in payload["hits"][:2]}
    assert sessions == {"session-a", "session-b"}
    assert all(hit["kind"] == "summary" for hit in payload["hits"])
    assert payload["provenance"]["arms_run"] == ["summary"]


def test_summary_hit_carries_direct_source_store_id(recall_engine, monkeypatch):
    store_id = recall_engine._store.append(
        "session-a",
        {"role": "user", "content": "kanban dashboard sprint source row"},
    )
    node_id = _add_summary(
        recall_engine,
        "kanban dashboard sprint summary",
        session_id="session-a",
        created_at=10.0,
        source_ids=[store_id],
    )
    _seed_summary_vectors(recall_engine, [(node_id, [1.0, 0.0])])

    payload = _recall(
        recall_engine,
        monkeypatch,
        include="summaries",
        scope_bias=0.0,
        limit=5,
    )

    hit = next(hit for hit in payload["hits"] if hit["node_id"] == node_id)
    assert hit["kind"] == "summary"
    assert hit["store_id"] == store_id


def test_recall_excludes_sessions_from_lexical_summary_and_chunk_candidates(
    recall_engine, monkeypatch
):
    for session_id in (CURRENT, "session-a", "session-b"):
        store_id = recall_engine._store.append(
            session_id,
            {"role": "user", "content": "kanban dashboard sprint retained detail"},
        )
        node_id = _add_summary(
            recall_engine,
            "kanban dashboard sprint retained summary",
            session_id=session_id,
            created_at=5.0,
        )
        _seed_summary_vectors(recall_engine, [(node_id, [1.0, 0.0])])
        _seed_chunk_vectors(recall_engine, [(store_id, 0, 0, 39, [1.0, 0.0])])

    payload = _recall(
        recall_engine,
        monkeypatch,
        include="all",
        scope_bias=0.0,
        limit=25,
        exclude_current_session=True,
        exclude_session_ids=["session-a"],
    )

    assert payload["hits"]
    assert {hit["session_id"] for hit in payload["hits"]} == {"session-b"}
    assert {arm for hit in payload["hits"] for arm in hit["arms"]} == {
        "fts",
        "summary",
        "chunk",
    }


def test_recall_rejects_non_list_session_exclusions(recall_engine):
    payload = json.loads(
        lcm_tools.lcm_recall(
            {"query": "kanban", "exclude_session_ids": "session-a"},
            engine=recall_engine,
        )
    )

    assert payload == {"error": "exclude_session_ids must be an array of strings"}


@pytest.mark.parametrize("invalid_id", ["", "   ", 7, None])
def test_recall_rejects_invalid_session_exclusion_entries(recall_engine, invalid_id):
    payload = json.loads(
        lcm_tools.lcm_recall(
            {"query": "kanban", "exclude_session_ids": [invalid_id]},
            engine=recall_engine,
        )
    )

    assert payload == {
        "error": "exclude_session_ids must contain only non-empty strings"
    }


def test_recall_excludes_sessions_before_the_summary_candidate_cap(
    recall_engine, monkeypatch
):
    vectors = []
    for index in range(50):
        node_id = _add_summary(
            recall_engine,
            f"crowding summary {index}",
            session_id="crowding-session",
            created_at=float(index + 2),
        )
        vectors.append((node_id, [1.0, 0.0]))
    kept = _add_summary(
        recall_engine,
        "eligible lower-ranked summary",
        session_id="kept-session",
        created_at=1.0,
    )
    vectors.append((kept, [0.5, 0.8660254]))
    _seed_summary_vectors(recall_engine, vectors)

    payload = _recall(
        recall_engine,
        monkeypatch,
        include="summaries",
        scope_bias=0.0,
        limit=1,
        exclude_session_ids=["crowding-session"],
    )

    assert [hit["node_id"] for hit in payload["hits"]] == [kept]


def test_recall_excludes_sessions_before_the_chunk_candidate_cap(
    recall_engine, monkeypatch
):
    vectors = []
    for index in range(50):
        store_id = recall_engine._store.append(
            "crowding-session",
            {"role": "user", "content": f"unrelated crowding chunk {index}"},
        )
        vectors.append((store_id, 0, 0, 20, [1.0, 0.0]))
    kept = recall_engine._store.append(
        "kept-session",
        {"role": "user", "content": "eligible lower-ranked chunk"},
    )
    vectors.append((kept, 0, 0, 20, [0.5, 0.8660254]))
    _seed_chunk_vectors(recall_engine, vectors)

    payload = _recall(
        recall_engine,
        monkeypatch,
        include="verbatim",
        scope_bias=0.0,
        limit=1,
        exclude_session_ids=["crowding-session"],
    )

    assert [hit["store_id"] for hit in payload["hits"]] == [kept]


def test_recall_rejects_non_boolean_current_session_exclusion(recall_engine):
    payload = json.loads(
        lcm_tools.lcm_recall(
            {"query": "kanban", "exclude_current_session": "false"},
            engine=recall_engine,
        )
    )

    assert payload == {"error": "exclude_current_session must be a boolean"}


def test_exclusion_session_scope_never_scans_the_whole_archive(recall_engine):
    """The eligible-session whitelist resolves by indexed seek, not a corpus scan.

    Both scope tables carry a session_id-leading index, so DISTINCT session_id
    must come from a skip-scan. A plan that SCANs either table, or sorts a
    temp B-tree, makes an exclusion cost O(rows) on a large archive.
    """
    connection = recall_engine._store.connection
    for table in lcm_tools._RETRIEVAL_SESSION_SCOPE_TABLES:
        sql = lcm_tools._RETRIEVAL_DISTINCT_SESSIONS_SQL.format(table=table)
        plan = " | ".join(
            str(row[3])
            for row in connection.execute("EXPLAIN QUERY PLAN " + sql).fetchall()
        )
        assert f"SEARCH {table}" in plan, plan
        assert f"SCAN {table}" not in plan, plan
        assert "TEMP B-TREE" not in plan, plan


def test_exclusion_session_scope_matches_not_in_semantics(recall_engine):
    """The Python set difference is exactly the SQL NOT IN it replaced."""
    for session_id in ("session-a", "session-b", "session-c"):
        recall_engine._store.append(
            session_id, {"role": "user", "content": "kanban detail"}
        )
    _add_summary(
        recall_engine, "kanban summary", session_id="session-d", created_at=5.0
    )

    candidates, timed_out = lcm_tools._retrieval_candidate_session_ids(
        recall_engine, {"session-b", "unknown-session"}
    )

    assert timed_out is False
    # session-d is summary-only, so both scope tables must contribute.
    assert candidates == ["session-a", "session-c", "session-d"]


def test_exclusion_session_scope_returns_none_only_without_exclusions(recall_engine):
    assert lcm_tools._retrieval_candidate_session_ids(recall_engine, set()) == (
        None,
        False,
    )


def test_exclusion_session_scope_fails_closed_on_an_expired_deadline(recall_engine):
    """An interrupted enumeration must never drop the caller's hard filter.

    Returning None here would widen the scope back to the whole archive and
    silently surface the very sessions the caller excluded.
    """
    for session_id in ("session-a", "session-b"):
        recall_engine._store.append(
            session_id, {"role": "user", "content": "kanban detail"}
        )

    candidates, timed_out = lcm_tools._retrieval_candidate_session_ids(
        recall_engine, {"session-a"}, deadline=time.monotonic() - 1.0
    )

    assert timed_out is True
    assert candidates == []
    assert candidates is not None


def test_exclusion_scope_does_not_share_a_deadline_with_a_concurrent_operation(
    recall_engine,
):
    """Two interleaved ops on one engine must not share progress-handler state.

    ``MessageStore._conn`` is opened ``check_same_thread=False`` and is shared
    across threads, and a SQLite progress handler is CONNECTION-global. If the
    exclusion enumeration installed its handler there, (a) it would execute its
    own statements under a concurrent operation's already-lapsed deadline and
    take a spurious SQLITE_INTERRUPT, and (b) its teardown would clear that
    concurrent operation's handler, silently disabling the other request's
    timeout. Both arms below are on the SHARED connection; the enumeration must
    be invisible to it.
    """
    for session_id in ("session-a", "session-b"):
        recall_engine._store.append(
            session_id, {"role": "user", "content": "kanban detail"}
        )
    shared = recall_engine._store.connection

    # Concurrent operation B owns the shared connection's progress handler, and
    # its budget has already lapsed (it will interrupt the next statement run
    # on that connection).
    ticks: list[int] = []
    b_expired = [True]

    def operation_b_handler() -> int:
        ticks.append(1)
        return 1 if b_expired[0] else 0

    shared.set_progress_handler(operation_b_handler, 1)
    try:
        # Arm (a): operation A runs with no deadline of its own. It must not
        # inherit B's lapsed deadline, so it must not touch the shared
        # connection at all.
        candidates, timed_out = lcm_tools._retrieval_candidate_session_ids(
            recall_engine, {"session-b"}
        )
        assert timed_out is False
        assert candidates == ["session-a"]
        assert ticks == [], "enumeration ran a statement under operation B's handler"

        # Arm (b): operation A runs under its own (live) deadline. Its teardown
        # must leave B's handler installed and still firing.
        candidates, timed_out = lcm_tools._retrieval_candidate_session_ids(
            recall_engine, {"session-b"}, deadline=time.monotonic() + 30.0
        )
        assert timed_out is False
        assert candidates == ["session-a"]
        assert ticks == [], "enumeration ran a statement under operation B's handler"

        b_expired[0] = False
        shared.execute("SELECT COUNT(*) FROM messages").fetchall()
        assert ticks, "the enumeration cleared operation B's progress handler"
    finally:
        shared.set_progress_handler(None, 0)


def test_recall_scope_timeout_is_not_reported_as_a_complete_empty_scope(
    recall_engine, monkeypatch
):
    """A timed-out scope resolution degrades; it never claims 'full' coverage.

    Both a timeout and a genuinely empty eligible scope yield [], so ordering
    the timeout branch first is what keeps a deadline miss from being read as
    a complete, authoritative empty answer.
    """
    recall_engine._store.append(
        "session-a", {"role": "user", "content": "kanban dashboard sprint detail"}
    )
    monkeypatch.setattr(
        lcm_tools,
        "_retrieval_candidate_session_ids",
        lambda *_args, **_kwargs: ([], True),
    )

    payload = _recall(
        recall_engine, monkeypatch, include="all", exclude_session_ids=["session-b"]
    )

    coverage = payload["provenance"]["coverage"]
    assert coverage["summary"] == "none"
    assert coverage["chunk"] == "none"
    assert payload["timeout"] is True
    assert payload["degraded"] is True
    assert (
        "session exclusion scope resolution timed out"
        in payload["degraded_reason"]
    ), payload["degraded_reason"]


def test_recall_all_known_sessions_excluded_is_not_degraded(recall_engine, monkeypatch):
    store_id = recall_engine._store.append(
        CURRENT,
        {"role": "user", "content": "kanban dashboard sprint detail"},
    )
    node_id = _add_summary(
        recall_engine,
        "kanban dashboard sprint summary",
        session_id=CURRENT,
        created_at=5.0,
    )
    _seed_summary_vectors(recall_engine, [(node_id, [1.0, 0.0])])
    _seed_chunk_vectors(recall_engine, [(store_id, 0, 0, 30, [1.0, 0.0])])

    payload = _recall(
        recall_engine,
        monkeypatch,
        include="all",
        exclude_current_session=True,
    )

    assert payload["hits"] == []
    assert payload["degraded"] is False


def test_recall_exclusions_hold_through_reference_strict_answer_ready(
    recall_engine, monkeypatch
):
    """Exclusions are enforced at the summary KNN, so the strict path inherits them.

    ``detail='answer_ready'`` with reference-strict delivery does not hand out
    summary nodes: it carries their relevance onto the nodes' SOURCE MESSAGES.
    The exclusion set is applied one step earlier, as the candidate session list
    the summary/chunk KNN scans, so no excluded session can reach that expansion
    -- this pins that seam between the two mechanisms.
    """
    for session_id in (CURRENT, "session-a", "session-b"):
        store_id = recall_engine._store.append(
            session_id,
            {"role": "user", "content": "kanban dashboard sprint retained detail"},
        )
        node_id = _add_summary(
            recall_engine,
            "kanban dashboard sprint retained summary",
            session_id=session_id,
            created_at=5.0,
            source_ids=[store_id],
        )
        _seed_summary_vectors(recall_engine, [(node_id, [1.0, 0.0])])
        _seed_chunk_vectors(recall_engine, [(store_id, 0, 0, 39, [1.0, 0.0])])

    assert getattr(recall_engine._config, "recall_reference_strict", True) is True

    payload = _recall(
        recall_engine,
        monkeypatch,
        include="all",
        scope_bias=0.0,
        limit=25,
        detail="answer_ready",
        exclude_current_session=True,
        exclude_session_ids=["session-a"],
    )

    assert payload["hits"]
    assert {hit["session_id"] for hit in payload["hits"]} == {"session-b"}
    leads = payload["provenance"]["answer_ready"].get("summary_leads", [])
    assert {lead["session_id"] for lead in leads} <= {"session-b"}


def test_scope_bias_boosts_current_conversation_without_filtering(recall_engine, monkeypatch):
    cross = _add_summary(recall_engine, "cross conversation kanban", session_id="session-a", created_at=5.0)
    here = _add_summary(recall_engine, "current conversation kanban", session_id=CURRENT, created_at=5.0)
    # cross scores higher (rank 1); current is rank 2.
    _seed_summary_vectors(recall_engine, [(cross, [1.0, 0.0]), (here, [0.95, 0.312])])

    neutral = _recall(recall_engine, monkeypatch, include="summaries", scope_bias=0.0, limit=5)
    biased = _recall(recall_engine, monkeypatch, include="summaries", scope_bias=1.0, limit=5)

    assert [h["node_id"] for h in neutral["hits"][:2]] == [cross, here]
    # A full scope bias lifts the current-conversation hit above the cross one,
    # yet the cross hit is still returned (boost, not filter).
    assert biased["hits"][0]["node_id"] == here
    assert cross in {h["node_id"] for h in biased["hits"]}


def test_recency_boost_moves_ranking(recall_engine, monkeypatch):
    old_strong = _add_summary(recall_engine, "old kanban board", session_id="session-a", created_at=1.0, latest_at=1.0)
    new_weak = _add_summary(recall_engine, "new kanban board", session_id="session-b", created_at=1.0, latest_at=time.time())
    # old_strong scores higher on cosine (rank 1) but is ancient; new_weak is rank 2 but fresh.
    _seed_summary_vectors(recall_engine, [(old_strong, [1.0, 0.0]), (new_weak, [0.95, 0.312])])

    payload = _recall(recall_engine, monkeypatch, include="summaries", scope_bias=0.0, limit=5)

    assert payload["hits"][0]["node_id"] == new_weak
    assert old_strong in {h["node_id"] for h in payload["hits"]}


def test_chunk_hit_dedupes_against_fts_by_store_id(recall_engine, monkeypatch):
    store_id = recall_engine._store.append(
        CURRENT, {"role": "user", "content": "kanban dashboard sprint verbatim detail"}
    )
    _seed_chunk_vectors(recall_engine, [(store_id, 0, 0, 39, [1.0, 0.0])])

    payload = _recall(recall_engine, monkeypatch, include="verbatim", limit=10)

    excerpt_hits = [h for h in payload["hits"] if h.get("store_id") == store_id]
    assert len(excerpt_hits) == 1
    hit = excerpt_hits[0]
    # The same message surfaced via both arms fuses into one entry carrying the
    # chunk span, and the expand handle points at the exact offset.
    assert set(hit["arms"]) == {"fts", "chunk"}
    assert hit["chunk_span"]["char_start"] == 0
    assert "content_offset=0" in hit["expand_hint"]


def test_summary_and_chunk_for_same_session_coexist_no_swamp(recall_engine, monkeypatch):
    """C6 pathology assessment: the harness turn-level collapse (a summary marker
    swamping precise chunk keys under a fixed top-k coverage budget) does NOT exist
    in lcm_recall's rrf_fuse.

    A summary hit keys as ("node", node_id) and a chunk/message hit as
    ("message", store_id), so a summary and the chunks of its own session are
    DISTINCT fused entries that coexist in the heterogeneous result — one never
    suppresses the other, and lcm_recall has no per-turn coverage budget to dilute.
    Both granularities surface for the same session, both scoring perfectly.
    """
    node = _add_summary(recall_engine, "kanban dashboard sprint overview", session_id="session-a", created_at=5.0)
    _seed_summary_vectors(recall_engine, [(node, [1.0, 0.0])])
    store_id = recall_engine._store.append(
        "session-a", {"role": "user", "content": "kanban dashboard sprint precise verbatim detail"}
    )
    _seed_chunk_vectors(recall_engine, [(store_id, 0, 0, 45, [1.0, 0.0])])

    payload = _recall(recall_engine, monkeypatch, include="all", scope_bias=0.0, limit=10)

    summary_hits = [h for h in payload["hits"] if h["kind"] == "summary"]
    excerpt_hits = [h for h in payload["hits"] if h["kind"] == "message_excerpt"]
    # Both granularities survive fusion as separate entries (no swamp/suppression).
    assert any(h["node_id"] == node for h in summary_hits)
    assert any(h["store_id"] == store_id for h in excerpt_hits)
    # The precise chunk carries the chunk arm; the summary carries the summary arm.
    precise = next(h for h in excerpt_hits if h["store_id"] == store_id)
    assert "chunk" in precise["arms"]


def test_include_verbatim_excludes_summaries(recall_engine, monkeypatch):
    node = _add_summary(recall_engine, "kanban summary only", session_id="session-a", created_at=5.0)
    _seed_summary_vectors(recall_engine, [(node, [1.0, 0.0])])
    recall_engine._store.append(CURRENT, {"role": "user", "content": "kanban dashboard sprint raw"})

    payload = _recall(recall_engine, monkeypatch, include="verbatim", limit=10)

    assert "summary" not in payload["provenance"]["arms_run"]
    assert all(h["kind"] == "message_excerpt" for h in payload["hits"])


def test_embeddings_off_degrades_to_fts_arm(recall_engine, monkeypatch):
    recall_engine._config.embeddings_enabled = False
    recall_engine._store.append(CURRENT, {"role": "user", "content": "kanban dashboard sprint fallback"})

    payload = _recall(recall_engine, monkeypatch, include="all", limit=10)

    assert payload["degraded"] is True
    assert "disabled" in payload["degraded_reason"]
    assert payload["provenance"]["coverage"].get("summary") == "disabled"
    assert payload["hits"]
    assert all(h["kind"] == "message_excerpt" for h in payload["hits"])


def test_summaries_include_degrades_to_fts_when_embeddings_off(recall_engine, monkeypatch):
    """F4-degrade-to-fts: include='summaries' with embeddings disabled must still
    run the FTS arm (its only vector arm is dead) rather than returning nothing."""
    recall_engine._config.embeddings_enabled = False
    recall_engine._store.append(CURRENT, {"role": "user", "content": "kanban dashboard sprint summaries fallback"})

    payload = _recall(recall_engine, monkeypatch, include="summaries", limit=10)

    assert "fts" in payload["provenance"]["arms_run"]
    assert payload["hits"]
    assert all(h["kind"] == "message_excerpt" for h in payload["hits"])


def test_missing_vectors_report_coverage_none(recall_engine, monkeypatch):
    recall_engine._store.append(CURRENT, {"role": "user", "content": "kanban dashboard sprint only fts"})
    _add_summary(recall_engine, "a summary without a vector", session_id="session-a", created_at=5.0)

    payload = _recall(recall_engine, monkeypatch, include="all", limit=10)

    # Vectors are missing (none seeded) -> coverage none, but
    # the FTS arm still returns a hit, so the tool never bare-errors.
    assert payload["provenance"]["coverage"].get("summary") == "none"
    assert payload["degraded"] is True
    assert payload["degraded_reason"] == "summary vectors are unavailable; chunk vectors are unavailable"
    assert payload["hits"]


@pytest.mark.parametrize("include", ["all", "summaries"])
def test_a_store_without_summaries_is_not_degraded(recall_engine, monkeypatch, include):
    """#3430: a new store has messages and their vectors for a while before its first summary."""
    row = recall_engine._store.append(CURRENT, {"role": "user", "content": "kanban dashboard sprint"})
    _seed_chunk_vectors(recall_engine, [(row, 0, 0, 20, [1.0, 0.0])])

    payload = _recall(recall_engine, monkeypatch, include=include, limit=10)

    assert payload["degraded"] is False and "degraded_reason" not in payload
    assert payload["provenance"]["coverage"]["summary"] == "full"
    assert [hit["store_id"] for hit in payload["hits"]] == [row]


def test_rerank_disabled_by_default(recall_engine, monkeypatch):
    node = _add_summary(recall_engine, "kanban rerank off", session_id="session-a", created_at=5.0)
    _seed_summary_vectors(recall_engine, [(node, [1.0, 0.0])])

    payload = _recall(recall_engine, monkeypatch, include="summaries", limit=5)
    assert payload["provenance"]["rerank"] == "disabled"


def test_rerank_skips_silently_on_non_voyage_provider(recall_engine, monkeypatch):
    recall_engine._config.rerank_enabled = True
    node = _add_summary(recall_engine, "kanban rerank skip", session_id="session-a", created_at=5.0)
    _seed_summary_vectors(recall_engine, [(node, [1.0, 0.0])])

    payload = _recall(recall_engine, monkeypatch, include="summaries", limit=5)
    assert payload["provenance"]["rerank"].startswith("skipped")
    assert payload["hits"]  # order preserved from RRF, not dropped


def test_rerank_protects_cloud_payload_and_reorders_original_hits(
    recall_engine, monkeypatch
):
    recall_engine._config.rerank_enabled = True
    recall_engine._config.embedding_privacy_enabled = True
    recall_engine._config.rerank_model = "rerank-2.5"
    query_secret = "query-secret-abcdefghijklmnop"
    alpha_secret = "alpha-secret-abcdefghijklmnop"
    beta_secret = "beta-secret-abcdefghijklmnop"
    a = _add_summary(
        recall_engine,
        f"kanban alpha api_key={alpha_secret}",
        session_id="session-a",
        created_at=5.0,
    )
    b = _add_summary(
        recall_engine,
        f"kanban beta api_key={beta_secret}",
        session_id="session-b",
        created_at=5.0,
    )
    # a is RRF rank 1, b rank 2 (seeded under the voyage identity the rerank
    # provider resolves KNN against).
    _seed_summary_vectors(recall_engine, [(a, [1.0, 0.0]), (b, [0.95, 0.312])], provider="voyage")

    class RerankProvider(MockProvider):
        provider_id = "voyage"
        observed_model = None
        observed_query = None
        observed_documents = None

        def rerank(self, query, documents, *, top_k=None, timeout, model="rerank-2.5-lite"):
            self.observed_model = model
            self.observed_query = query
            self.observed_documents = list(documents)
            # Flip relevance: the LAST document scores highest (index i -> score i),
            # returned in descending-relevance order as the real API does.
            return sorted(
                ((i, float(i)) for i in range(len(documents))), key=lambda item: -item[1]
            )

    provider = RerankProvider()
    payload = _recall(
        recall_engine,
        monkeypatch,
        provider=provider,
        query=f"kanban api_key={query_secret}",
        include="summaries",
        scope_bias=0.0,
        limit=5,
    )
    assert payload["provenance"]["rerank"] == "applied"
    assert payload["hits"][0]["node_id"] == b
    assert beta_secret in payload["hits"][0]["snippet"]
    assert provider.observed_model == "rerank-2.5"
    assert query_secret not in provider.observed_query
    assert provider.observed_query.endswith("[LCM embedding privacy: name=api_key]")
    assert all(
        "[LCM embedding privacy: name=api_key]" in doc
        for doc in provider.observed_documents
    )
    assert all(
        secret not in " ".join(provider.observed_documents)
        for secret in (alpha_secret, beta_secret)
    )


def test_rerank_privacy_opt_out_keeps_raw_payload(recall_engine, monkeypatch):
    recall_engine._config.rerank_enabled = True
    recall_engine._config.embedding_privacy_enabled = False
    query = "kanban api_key=query-secret-abcdefghijklmnop"
    snippet = "kanban raw api_key=snippet-secret-abcdefghijklmnop"
    node = _add_summary(
        recall_engine, snippet, session_id="session-a", created_at=5.0
    )
    _seed_summary_vectors(
        recall_engine, [(node, [1.0, 0.0])], provider="voyage"
    )

    class CaptureRerankProvider(MockProvider):
        provider_id = "voyage"

        def __init__(self):
            super().__init__()
            self.payload = None

        def rerank(
            self, query, documents, *, top_k=None, timeout, model="rerank-2.5-lite"
        ):
            self.payload = (query, list(documents))
            return [(0, 1.0)]

    provider = CaptureRerankProvider()
    payload = _recall(
        recall_engine,
        monkeypatch,
        provider=provider,
        query=query,
        include="summaries",
        scope_bias=0.0,
        limit=5,
    )

    assert payload["provenance"]["rerank"] == "applied"
    assert provider.payload == (query, [snippet])


def test_rerank_privacy_policy_error_propagates(recall_engine, monkeypatch):
    recall_engine._config.rerank_enabled = True
    node = _add_summary(
        recall_engine, "kanban policy", session_id="session-a", created_at=5.0
    )
    _seed_summary_vectors(
        recall_engine, [(node, [1.0, 0.0])], provider="voyage"
    )

    class RerankProvider(MockProvider):
        provider_id = "voyage"

        def rerank(
            self, query, documents, *, top_k=None, timeout, model="rerank-2.5-lite"
        ):
            return [(0, 1.0)]

    real_validate = lcm_tools.validate_embedding_privacy_dispatch
    validation_count = 0

    def fail_at_rerank_dispatch(texts, config, *, expected_revision):
        nonlocal validation_count
        validation_count += 1
        if validation_count == 2:
            raise EmbeddingPrivacyPolicyError("policy changed before rerank dispatch")
        return real_validate(texts, config, expected_revision=expected_revision)

    monkeypatch.setattr(
        lcm_tools,
        "validate_embedding_privacy_dispatch",
        fail_at_rerank_dispatch,
    )

    with pytest.raises(
        EmbeddingPrivacyPolicyError, match="policy changed before rerank dispatch"
    ):
        _recall(
            recall_engine,
            monkeypatch,
            provider=RerankProvider(),
            include="summaries",
            scope_bias=0.0,
            limit=5,
        )


# #3122: two commit-id-shaped hex lines trip the markerless orphan-line check of
# the embedding privacy residual detector (random values, not real commits).
_REFUSED_HEX_LINES = (
    "eface7551ffb2535d958a3a3bb477b37108ed872\n"
    "0df693e947b292326e99b68e5c9c67f948ddb67f"
)


class _RecordingRerankProvider(MockProvider):
    """Voyage-shaped rerank double that records every outbound call."""

    provider_id = "voyage"

    def __init__(self):
        super().__init__()
        self.rerank_calls: list[tuple[str, list[str]]] = []

    def rerank(self, query, documents, *, top_k=None, timeout, model="rerank-2.5-lite"):
        self.rerank_calls.append((query, list(documents)))
        # Reverse the window, so an applied rerank would visibly change the order.
        return [(i, float(i)) for i in reversed(range(len(documents)))]


def _privacy_rerank_config(**overrides):
    values = {
        "sensitive_patterns": ["api_key", "bearer_token", "password_assignment", "private_key"],
        "embedding_privacy_enabled": True,
        "rerank_enabled": True,
        "rerank_model": "rerank-2.5-lite",
        "rerank_margin": 0.0,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _rerank_head(*snippets):
    return [
        {"hit": {"snippet": snippet, "session_id": f"session-{index}"}}
        for index, snippet in enumerate(snippets)
    ]


@pytest.mark.parametrize("rerank_margin", [0.0, 0.3])
def test_rerank_skips_when_a_candidate_is_privacy_withheld(
    recall_engine, monkeypatch, rerank_margin
):
    """#3122: one refused candidate skips the rerank instead of failing the recall."""
    recall_engine._config.rerank_enabled = True
    recall_engine._config.embedding_privacy_enabled = True
    recall_engine._config.rerank_margin = rerank_margin
    refused = _add_summary(
        recall_engine,
        f"kanban deploy log\n{_REFUSED_HEX_LINES}",
        session_id="session-a",
        created_at=5.0,
    )
    clean = _add_summary(
        recall_engine, "kanban harmless note", session_id="session-b", created_at=5.0
    )
    _seed_summary_vectors(
        recall_engine, [(refused, [1.0, 0.0]), (clean, [0.95, 0.312])], provider="voyage"
    )
    provider = _RecordingRerankProvider()
    query = "kanban dashboard sprint"

    payload = _recall(
        recall_engine,
        monkeypatch,
        provider=provider,
        query=query,
        include="summaries",
        scope_bias=0.0,
        limit=5,
    )

    assert payload["provenance"]["rerank"] == "skipped: privacy-withheld candidate (1 of 2)"
    assert not payload["provenance"].get("rerank_scores")
    # Query embedding already ran; no candidate went to the reranker.
    assert provider.queries == [query]
    assert provider.rerank_calls == []
    # The incoming order is kept and the refused candidate stays in the local results.
    assert [hit["node_id"] for hit in payload["hits"][:2]] == [refused, clean]
    assert _REFUSED_HEX_LINES in payload["hits"][0]["snippet"]


def test_rerank_skip_keeps_incoming_order_without_sending():
    """#3122: direct call; every candidate's text stays local and order is unchanged."""
    provider = _RecordingRerankProvider()
    ordered = _rerank_head("an unrelated harmless candidate", _REFUSED_HEX_LINES, "another one")
    ordered.append({"hit": {"snippet": "outside the window", "session_id": "tail"}})
    incoming = [entry["hit"]["session_id"] for entry in ordered]

    result, status, scores = lcm_tools._lcm_recall_rerank(
        provider,
        "which commit is the branch on",
        ordered,
        window=3,
        deadline=time.monotonic() + 5,
        config=_privacy_rerank_config(),
    )

    assert status == "skipped: privacy-withheld candidate (1 of 3)"
    assert [entry["hit"]["session_id"] for entry in result] == incoming
    assert scores == []
    assert provider.rerank_calls == []


@pytest.mark.parametrize("candidate", ["an unrelated harmless candidate", _REFUSED_HEX_LINES])
def test_rerank_refused_query_still_raises(candidate):
    """#3122 keeps #370: a refused rerank query is never sent and fails the call."""
    provider = _RecordingRerankProvider()
    with pytest.raises(EmbeddingPrivacyResidualRefused, match="residual detector"):
        lcm_tools._lcm_recall_rerank(
            provider,
            _REFUSED_HEX_LINES,
            _rerank_head(candidate),
            window=1,
            deadline=time.monotonic() + 5,
            config=_privacy_rerank_config(),
        )
    assert provider.rerank_calls == []


def test_rerank_candidate_revision_mismatch_still_raises(monkeypatch):
    """#3122 keeps #370: a policy revision mismatch while preparing candidates stays loud."""
    real_protect = lcm_tools.protect_embedding_text

    def protect_with_stale_query_revision(text, config, *, expected_revision=None):
        protected, revision, changed = real_protect(
            text, config, expected_revision=expected_revision
        )
        if expected_revision is None:  # the query: hand back a revision the policy no longer has
            return protected, "stale-revision", changed
        return protected, revision, changed

    monkeypatch.setattr(lcm_tools, "protect_embedding_text", protect_with_stale_query_revision)
    provider = _RecordingRerankProvider()

    with pytest.raises(EmbeddingPrivacyPolicyError, match="differs from registered vector identity") as raised:
        lcm_tools._lcm_recall_rerank(
            provider,
            "which commit is the branch on",
            _rerank_head("an unrelated harmless candidate"),
            window=1,
            deadline=time.monotonic() + 5,
            config=_privacy_rerank_config(),
        )
    assert not isinstance(raised.value, EmbeddingPrivacyResidualRefused)
    assert provider.rerank_calls == []


def test_rerank_dispatch_time_residual_still_raises(monkeypatch):
    """#3122 keeps #370: the dispatch-time check stays loud even if preparation let text through.

    Candidate preparation is replaced with a pass-through, so the real
    ``validate_embedding_privacy_dispatch`` is the only guard left; it must
    raise the base class (not the skippable subclass) and nothing is sent.
    """

    def pass_through(text, config, *, expected_revision=None):
        return str(text), embedding_privacy_revision(config), False

    monkeypatch.setattr(lcm_tools, "protect_embedding_text", pass_through)
    provider = _RecordingRerankProvider()

    with pytest.raises(EmbeddingPrivacyPolicyError, match="residual detector") as raised:
        lcm_tools._lcm_recall_rerank(
            provider,
            "which commit is the branch on",
            _rerank_head("an unrelated harmless candidate", _REFUSED_HEX_LINES),
            window=2,
            deadline=time.monotonic() + 5,
            config=_privacy_rerank_config(),
        )
    assert not isinstance(raised.value, EmbeddingPrivacyResidualRefused)
    assert provider.rerank_calls == []


def test_rerank_margin_holds_incumbent_and_reports_scores(recall_engine, monkeypatch):
    recall_engine._config.rerank_enabled = True
    recall_engine._config.rerank_margin = 0.3
    nodes = [
        _add_summary(recall_engine, f"kanban margin {name}", session_id=f"session-{name}", created_at=5.0)
        for name in ("a", "b", "c")
    ]
    _seed_summary_vectors(recall_engine, [(node, [1.0, 0.0]) for node in nodes], provider="voyage")

    class RerankProvider(MockProvider):
        provider_id = "voyage"

        def rerank(self, query, documents, *, top_k=None, timeout, model="rerank-2.5-lite"):
            return [(1, 0.8), (2, 0.7), (0, 0.6)]

    payload = _recall(
        recall_engine, monkeypatch, provider=RerankProvider(), include="summaries", scope_bias=0.0, limit=5
    )
    assert payload["provenance"]["rerank"] == "applied: rank1-held"
    assert [hit["node_id"] for hit in payload["hits"][:3]] == [nodes[2], nodes[1], nodes[0]]
    # Provider-order triples [input_index, session_id, relevance]: the input
    # index pins the EXACT incumbent item (index 0) even when a session id
    # appears multiple times in the window — margin audits need exact gaps.
    assert payload["provenance"]["rerank_scores"] == [
        [1, "session-b", 0.8],
        [2, "session-a", 0.7],
        [0, "session-c", 0.6],
    ]


def test_rerank_margin_overrides_when_gap_reaches_margin(recall_engine, monkeypatch):
    recall_engine._config.rerank_enabled = True
    recall_engine._config.rerank_margin = 0.3
    nodes = [
        _add_summary(recall_engine, f"kanban margin override {name}", session_id=f"session-{name}", created_at=5.0)
        for name in ("a", "b")
    ]
    _seed_summary_vectors(recall_engine, [(node, [1.0, 0.0]) for node in nodes], provider="voyage")

    class RerankProvider(MockProvider):
        provider_id = "voyage"

        def rerank(self, query, documents, *, top_k=None, timeout, model="rerank-2.5-lite"):
            return [(1, 0.9), (0, 0.6)]

    payload = _recall(
        recall_engine, monkeypatch, provider=RerankProvider(), include="summaries", scope_bias=0.0, limit=5
    )
    assert payload["provenance"]["rerank"] == "applied"
    assert payload["hits"][0]["node_id"] == nodes[0]


def test_rerank_margin_partial_result_fails_open(recall_engine, monkeypatch):
    recall_engine._config.rerank_enabled = True
    recall_engine._config.rerank_margin = 0.3
    nodes = [
        _add_summary(recall_engine, f"kanban partial margin {name}", session_id=f"session-{name}", created_at=5.0)
        for name in ("a", "b")
    ]
    _seed_summary_vectors(recall_engine, [(node, [1.0, 0.0]) for node in nodes], provider="voyage")

    class RerankProvider(MockProvider):
        provider_id = "voyage"

        def rerank(self, query, documents, *, top_k=None, timeout, model="rerank-2.5-lite"):
            return [(1, 0.9)]

    payload = _recall(
        recall_engine, monkeypatch, provider=RerankProvider(), include="summaries", scope_bias=0.0, limit=5
    )
    assert payload["provenance"]["rerank"] == "skipped: partial rerank result"
    assert payload["hits"][0]["node_id"] == nodes[1]


def test_rerank_window_limit_clamps_provider_documents(recall_engine, monkeypatch):
    class CountingRerankProvider(MockProvider):
        provider_id = "voyage"

        def __init__(self):
            super().__init__()
            self.document_counts = []

        def rerank(self, query, documents, *, top_k=None, timeout, model="rerank-2.5-lite"):
            self.document_counts.append(len(documents))
            return [(index, float(len(documents) - index)) for index in range(len(documents))]

    provider = CountingRerankProvider()
    recall_engine._config.embeddings_enabled = True
    recall_engine._config.rerank_enabled = True
    recall_engine._config.embedding_provider = "voyage"
    recall_engine._config.embedding_model = "voyage-3"
    store = VectorStore(recall_engine._store.db_path, config=recall_engine._config)
    try:
        store.register_profile(
            "mock-model",
            "voyage",
            2,
            revision=embedding_privacy_revision(recall_engine._config),
        )
    finally:
        store.close()
    hits = [
        {
            "kind": "summary",
            "node_id": index,
            "session_id": f"session-{index}",
            "timestamp": 5.0,
            "snippet": f"kanban dashboard sprint {index}",
        }
        for index in range(60)
    ]
    monkeypatch.setattr(
        lcm_tools,
        "_resolve_recall_provider",
        lambda *_args, **_kwargs: provider,
    )
    monkeypatch.setattr(
        lcm_tools,
        "_lcm_recall_summary_arm",
        lambda *_args, **_kwargs: (list(hits), "full", len(hits), len(hits), [], None),
    )

    lcm_tools.lcm_recall(
        {"query": "kanban dashboard sprint", "include": "summaries", "limit": 25},
        engine=recall_engine,
    )
    assert provider.document_counts == [50]

    recall_engine._config.rerank_window_limit = 10
    lcm_tools.lcm_recall(
        {"query": "kanban dashboard sprint", "include": "summaries", "limit": 25},
        engine=recall_engine,
    )
    assert provider.document_counts == [50, 10]


def test_rerank_failure_falls_back_to_rrf_order(recall_engine, monkeypatch):
    recall_engine._config.rerank_enabled = True
    a = _add_summary(recall_engine, "kanban gamma", session_id="session-a", created_at=5.0)
    b = _add_summary(recall_engine, "kanban delta", session_id="session-b", created_at=5.0)
    _seed_summary_vectors(recall_engine, [(a, [1.0, 0.0]), (b, [0.95, 0.312])], provider="voyage")

    class BrokenRerank(MockProvider):
        provider_id = "voyage"

        def rerank(self, *args, **kwargs):
            raise RuntimeError("rerank endpoint down")

    payload = _recall(
        recall_engine, monkeypatch, provider=BrokenRerank(), include="summaries", scope_bias=0.0, limit=5
    )
    assert payload["provenance"]["rerank"].startswith("skipped")
    assert payload["hits"][0]["node_id"] == a  # RRF order intact


def test_limit_is_capped_and_reported(recall_engine, monkeypatch):
    recall_engine._store.append(CURRENT, {"role": "user", "content": "kanban dashboard sprint cap"})
    payload = _recall(recall_engine, monkeypatch, include="verbatim", limit=1000)
    assert payload["limit"] == 25
    assert payload["limit_clamped_from"] == 1000


def test_missing_query_is_rejected(recall_engine):
    payload = json.loads(lcm_tools.lcm_recall({"query": "   "}, engine=recall_engine))
    assert "error" in payload


def test_answer_ready_is_opt_in_and_default_response_is_byte_compatible(
    recall_engine, monkeypatch
):
    summary = "kanban dashboard sprint " + "compact-default " * 240
    node = _add_summary(
        recall_engine,
        summary,
        session_id="session-a",
        created_at=10.0,
    )
    _seed_summary_vectors(recall_engine, [(node, [1.0, 0.0])])
    monkeypatch.setattr(lcm_tools, "resolve_provider", lambda _config: MockProvider())
    monkeypatch.setattr(lcm_tools.time, "time", lambda: 10.0)

    base_args = {
        "query": "kanban dashboard sprint",
        "include": "summaries",
        "limit": 1,
    }
    implicit_raw = lcm_tools.lcm_recall(base_args, engine=recall_engine)
    explicit_raw = lcm_tools.lcm_recall(
        {**base_args, "detail": "snippets"},
        engine=recall_engine,
    )
    payload = json.loads(implicit_raw)

    assert implicit_raw == explicit_raw
    assert "detail" not in payload
    assert len(payload["hits"][0]["snippet"]) == 300
    assert "content" not in payload["hits"][0]
    assert "answer_ready" not in payload["provenance"]


def test_answer_ready_delta_is_opt_in_and_returns_only_novel_exact_refs(
    recall_engine, monkeypatch
):
    first = recall_engine._store.append(
        "session-a", {"role": "user", "content": "kanban dashboard sprint alpha"}
    )
    second = recall_engine._store.append(
        "session-b", {"role": "user", "content": "kanban dashboard sprint beta"}
    )
    monkeypatch.setattr(lcm_tools, "resolve_provider", lambda _config: MockProvider())
    monkeypatch.setattr(lcm_tools, "_lcm_recall_summary_arm", lambda *_a, **_k: ([], "none", 0, 0, [], None))
    monkeypatch.setattr(lcm_tools, "_lcm_recall_chunk_arm", lambda *_a, **_k: ([], "none", 0, 0))

    primary = _recall(
        recall_engine,
        monkeypatch,
        include="verbatim",
        detail="answer_ready",
        limit=2,
        seen_refs=[],
    )
    refs = [hit["exact_ref"] for hit in primary["hits"]]
    assert {hit["store_id"] for hit in primary["hits"]} == {first, second}
    assert len(refs) == len(set(refs)) == 2

    delta = _recall(
        recall_engine,
        monkeypatch,
        include="verbatim",
        detail="answer_ready",
        limit=2,
        seen_refs=[refs[0]],
    )
    assert [hit["exact_ref"] for hit in delta["hits"]] == [refs[1]]
    assert delta["delta"]["novel_refs"] == [refs[1]]
    assert delta["delta"]["progress"] is True

    exhausted = _recall(
        recall_engine,
        monkeypatch,
        include="verbatim",
        detail="answer_ready",
        limit=2,
        seen_refs=refs,
    )
    assert exhausted["hits"] == []
    assert exhausted["delta"]["termination_reason"] == "no_novel_exact_ref"


def test_answer_ready_delta_refs_match_hits_after_response_cap_eviction(
    recall_engine, monkeypatch
):
    contents = [
        f"kanban dashboard sprint evidence-{index} " + (str(index) * 2_300)
        for index in range(3)
    ]
    store_ids = [
        recall_engine._store.append(
            f"session-{index}", {"role": "user", "content": content}
        )
        for index, content in enumerate(contents)
    ]
    all_refs = {
        f"lcm:{store_id}:0-{len(content)}"
        for store_id, content in zip(store_ids, contents)
    }
    monkeypatch.setattr(lcm_tools, "_LCM_RECALL_RESPONSE_CHAR_CAP", 6_000)
    monkeypatch.setattr(
        lcm_tools,
        "_lcm_recall_summary_arm",
        lambda *_a, **_k: ([], "none", 0, 0, [], None),
    )
    monkeypatch.setattr(
        lcm_tools,
        "_lcm_recall_chunk_arm",
        lambda *_a, **_k: ([], "none", 0, 0),
    )

    payload = _recall(
        recall_engine,
        monkeypatch,
        include="verbatim",
        detail="answer_ready",
        limit=3,
        seen_refs=[],
    )

    delivered_refs = [hit["exact_ref"] for hit in payload["hits"]]
    assert payload["provenance"]["answer_ready"]["response_truncated"] is True
    assert payload["delta"]["novel_refs"] == delivered_refs
    assert payload["delta"]["novel_ref_count"] == len(delivered_refs)
    assert all_refs - set(delivered_refs)
    assert not (all_refs - set(delivered_refs)) & set(payload["delta"]["novel_refs"])


def test_answer_ready_response_cap_evicts_summary_leads_without_delta_refs(
    recall_engine, monkeypatch
):
    response_cap = 6_000
    summary_leads = [
        {
            "node_id": index,
            "session_id": f"session-{index}-" + ("s" * 2_000),
            "expand_hint": "x" * 2_000,
        }
        for index in range(3)
    ]
    monkeypatch.setattr(lcm_tools, "_LCM_RECALL_RESPONSE_CHAR_CAP", response_cap)
    monkeypatch.setattr(
        lcm_tools,
        "_lcm_recall_summary_arm",
        lambda *_a, **_k: (
            [],
            "full",
            len(summary_leads),
            len(summary_leads),
            list(summary_leads),
            None,
        ),
    )
    monkeypatch.setattr(
        lcm_tools,
        "_lcm_recall_chunk_arm",
        lambda *_a, **_k: ([], "none", 0, 0),
    )

    payload = _recall(
        recall_engine,
        monkeypatch,
        include="summaries",
        detail="answer_ready",
        limit=3,
        seen_refs=[],
    )

    expansion = payload["provenance"]["answer_ready"]
    assert payload["hits"] == []
    assert len(expansion["summary_leads"]) < len(summary_leads)
    assert len(json.dumps(payload, ensure_ascii=False)) <= response_cap
    assert expansion["response_truncated"] is True
    assert payload["delta"]["novel_refs"] == []
    assert payload["delta"]["novel_ref_count"] == 0


def test_answer_ready_baseline_bytes_ignore_disabled_occurrence_extension(
    recall_engine, monkeypatch
):
    recall_engine._store.append(
        "session-a", {"role": "user", "content": "kanban dashboard sprint alpha"}
    )
    monkeypatch.setattr(lcm_tools, "resolve_provider", lambda _config: MockProvider())
    monkeypatch.setattr(lcm_tools.time, "time", lambda: 10.0)
    args = {
        "query": "kanban dashboard sprint",
        "include": "verbatim",
        "detail": "answer_ready",
        "limit": 1,
    }
    baseline = lcm_tools.lcm_recall(args, engine=recall_engine)
    explicitly_disabled = lcm_tools.lcm_recall(
        {**args, "include_occurrence_time": False}, engine=recall_engine
    )
    assert baseline == explicitly_disabled
    assert "occurrence_time" not in baseline
    assert "exact-ref-delta-v1" not in baseline


def test_occurrence_time_is_opt_in_and_uses_source_session_date(
    recall_engine, monkeypatch
):
    recall_engine._store.append(
        "session-a",
        {
            "role": "user",
            "content": "I finished the kanban dashboard sprint 5 days ago.",
        },
    )
    recall_engine._session_occurrence_dates = {"session-a": "2023-03-20"}
    payload = _recall(
        recall_engine,
        monkeypatch,
        include="verbatim",
        detail="answer_ready",
        limit=1,
        seen_refs=[],
        include_occurrence_time=True,
    )
    occurrence = payload["hits"][0]["occurrence_time"]
    assert occurrence["event_date"] == "2023-03-15"
    assert occurrence["event_time_source"] == "relative_to_session"
    assert occurrence["observed_at"] != occurrence["event_at"]


def test_occurrence_time_uses_host_observation_without_benchmark_sidecar(
    recall_engine, monkeypatch
):
    observed_at = datetime(2024, 3, 20, tzinfo=timezone.utc).timestamp()
    recall_engine._store.append(
        "session-a",
        {
            "role": "user",
            "content": "I finished the kanban dashboard sprint 5 days ago.",
            "timestamp": observed_at,
        },
    )
    payload = _recall(
        recall_engine,
        monkeypatch,
        include="verbatim",
        detail="answer_ready",
        limit=1,
        seen_refs=[],
        include_occurrence_time=True,
    )
    hit = payload["hits"][0]
    assert hit["occurrence_time"]["event_date"] == "2024-03-15"
    assert hit["observation_time"]["observed_at"] == observed_at
    assert hit["observation_time"]["source"] == "host_message_timestamp"


def test_occurrence_time_legacy_row_uses_ingest_fallback_without_relative_event(
    recall_engine, monkeypatch
):
    recall_engine._store.append(
        "session-a",
        {
            "role": "user",
            "content": "I finished the kanban dashboard sprint 5 days ago.",
        },
    )
    payload = _recall(
        recall_engine,
        monkeypatch,
        include="verbatim",
        detail="answer_ready",
        limit=1,
        seen_refs=[],
        include_occurrence_time=True,
    )
    hit = payload["hits"][0]
    assert hit["occurrence_time"]["event_time_source"] == "unknown"
    assert hit["occurrence_time"]["event_date"] is None
    assert hit["observation_time"]["observed_at"] is None
    assert hit["observation_time"]["source"] == "ingest_fallback"


_EVENT_TIME_KEYS = ("event_time", "event_time_source")


def _seed_event_time_rows(engine):
    """Rows with and without a host observation, all matching one query.

    The observed rows carry sub-second host stamps so the second-precision
    rendering is exercised; the bare rows have ``observed_at`` NULL.
    """
    engine._config.embeddings_enabled = False
    observed = {}
    bare = []
    for index in range(12):
        content = f"kanban dashboard sprint note {index} " + ("detail " * (index * 40))
        if index % 2 == 0:
            stamp = datetime(2024, 3, 20, 13, 45, index, 750_000, tzinfo=timezone.utc)
            store_id = engine._store.append(
                f"session-{index}",
                {"role": "user", "content": content, "timestamp": stamp.timestamp()},
            )
            observed[store_id] = stamp.strftime("%Y-%m-%dT%H:%M:%SZ")
        else:
            bare.append(
                engine._store.append(
                    f"session-{index}", {"role": "assistant", "content": content}
                )
            )
    return observed, bare


def _strip_event_time(payload):
    payload = json.loads(json.dumps(payload))
    for hit in payload.get("hits", []):
        for key in _EVENT_TIME_KEYS:
            hit.pop(key, None)
    return payload


_EVENT_TIME_SQL = "SELECT store_id, observed_at, observed_at_source FROM messages"


class _EventTimeReadConnection:
    """Wrap the event-time read's private connection to observe or slow it.

    ``before_read`` runs on the real connection just before the event-time
    statement; ``fetch_delay_s`` sleeps after the rows are fetched, in Python,
    where the SQLite progress handler cannot interrupt.
    """

    def __init__(self, conn, statements, *, before_read=None, fetch_delay_s=0.0):
        self._conn = conn
        self._statements = statements
        self._before_read = before_read
        self._fetch_delay_s = fetch_delay_s

    def __getattr__(self, name):
        return getattr(self._conn, name)

    def execute(self, sql, *params):
        self._statements.append(sql)
        if not sql.startswith(_EVENT_TIME_SQL):
            return self._conn.execute(sql, *params)
        if self._before_read is not None:
            self._before_read(self._conn)
        rows = self._conn.execute(sql, *params).fetchall()
        delay = self._fetch_delay_s
        return SimpleNamespace(fetchall=lambda: (time.sleep(delay), rows)[1])


class _SqliteWithConnect:
    """The ``sqlite3`` module as ``tools`` sees it, with ``connect`` replaced."""

    def __init__(self, connect):
        self.connect = connect

    def __getattr__(self, name):
        return getattr(sqlite3, name)


def _patched_event_time_rows(monkeypatch, *, connect=None, path=None):
    """Run the real event-time read with its ``connect`` or ``Path`` replaced."""
    real_rows = lcm_tools._lcm_recall_event_time_rows

    def rows(engine, store_ids, *, deadline):
        with monkeypatch.context() as patch:
            if connect is not None:
                patch.setattr(lcm_tools, "sqlite3", _SqliteWithConnect(connect))
            if path is not None:
                patch.setattr(lcm_tools, "Path", path)
            return real_rows(engine, store_ids, deadline=deadline)

    monkeypatch.setattr(lcm_tools, "_lcm_recall_event_time_rows", rows)


@pytest.mark.parametrize("detail", ["snippets", "answer_ready", "answer_ready_non_strict"])
def test_recall_message_hits_carry_event_time_only_from_observed_at(
    recall_engine, monkeypatch, detail
):
    observed, bare = _seed_event_time_rows(recall_engine)
    if detail == "answer_ready_non_strict":
        _non_strict(recall_engine)
        detail = "answer_ready"
    monkeypatch.setattr(lcm_tools.time, "time", lambda: 2_000_000_000.0)
    payload = json.loads(
        lcm_tools.lcm_recall(
            {"query": "kanban dashboard sprint", "detail": detail, "limit": 25},
            engine=recall_engine,
        )
    )
    hits = [hit for hit in payload["hits"] if hit["kind"] != "summary"]
    assert {hit["store_id"] for hit in hits} <= set(observed) | set(bare)
    assert any(hit["store_id"] in observed for hit in hits)
    assert any(hit["store_id"] in bare for hit in hits)
    for hit in hits:
        if hit["store_id"] in observed:
            assert hit["event_time"] == observed[hit["store_id"]]
            assert hit["event_time_source"] == "host_message_timestamp"
        else:
            # LCM's write time (messages.timestamp) is never relabelled as event time.
            assert "event_time" not in hit
            assert "event_time_source" not in hit
    if not recall_engine._config.recall_reference_strict:
        # Hits past the hydration limit are covered too, not only expanded ones.
        assert len(hits) == len(observed) + len(bare)
        assert any("content" not in hit and "event_time" in hit for hit in hits)


def test_recall_event_time_without_source_label_emits_time_only(recall_engine, monkeypatch):
    recall_engine._config.embeddings_enabled = False
    store_id = recall_engine._store.append(
        "session-a",
        {"role": "user", "content": "kanban dashboard sprint", "timestamp": 1_710_942_330.9},
    )
    recall_engine._store._conn.execute(
        "UPDATE messages SET observed_at_source = NULL WHERE store_id = ?", (store_id,)
    )
    # The event-time read uses its own read-only connection, which sees
    # committed rows only, as every store write commits.
    recall_engine._store._conn.commit()
    payload = json.loads(
        lcm_tools.lcm_recall({"query": "kanban dashboard sprint"}, engine=recall_engine)
    )
    hit = payload["hits"][0]
    assert hit["event_time"] == "2024-03-20T13:45:30Z"
    assert "event_time_source" not in hit


@pytest.mark.parametrize(
    "args",
    [
        {"detail": "snippets", "limit": 25},
        {"detail": "answer_ready", "limit": 25},
        {"detail": "answer_ready", "limit": 25, "seen_refs": []},
        {"detail": "answer_ready", "limit": 25, "_non_strict": True},
    ],
)
def test_recall_event_time_leaves_order_ids_and_content_unchanged(
    recall_engine, monkeypatch, args
):
    _seed_event_time_rows(recall_engine)
    args = dict(args)
    if args.pop("_non_strict", False):
        _non_strict(recall_engine)
    monkeypatch.setattr(lcm_tools.time, "time", lambda: 2_000_000_000.0)
    request = {"query": "kanban dashboard sprint", **args}
    with_fields = json.loads(lcm_tools.lcm_recall(request, engine=recall_engine))
    # Disabling the field helper reproduces main's response for the same store.
    monkeypatch.setattr(lcm_tools, "_lcm_recall_event_time", lambda _stored: {})
    without_fields = json.loads(lcm_tools.lcm_recall(request, engine=recall_engine))

    assert any("event_time" in hit for hit in with_fields["hits"])
    assert not any("event_time" in hit for hit in without_fields["hits"])
    assert _strip_event_time(with_fields) == without_fields
    assert [(hit["kind"], hit.get("store_id")) for hit in with_fields["hits"]] == [
        (hit["kind"], hit.get("store_id")) for hit in without_fields["hits"]
    ]
    for new, old in zip(with_fields["hits"], without_fields["hits"]):
        assert new.get("content") == old.get("content")
        assert new["snippet"] == old["snippet"]


def test_recall_event_time_content_is_a_verbatim_slice(recall_engine, monkeypatch):
    observed, _bare = _seed_event_time_rows(recall_engine)
    payload = json.loads(
        lcm_tools.lcm_recall(
            {"query": "kanban dashboard sprint", "detail": "answer_ready", "limit": 25},
            engine=recall_engine,
        )
    )
    expanded = [hit for hit in payload["hits"] if "content" in hit]
    assert expanded
    for hit in expanded:
        row = recall_engine._store.get(hit["store_id"])
        start = hit["content_offset"]
        assert hit["content"] == row["content"][start:start + hit["content_returned_chars"]]
        assert ("event_time" in hit) == (hit["store_id"] in observed)


def test_recall_snippets_event_time_costs_one_batched_read(recall_engine, monkeypatch):
    _seed_event_time_rows(recall_engine)
    calls = {"search": 0, "get_batch": 0, "event_time_rows": 0}
    real_search = MessageStore.search
    real_get_batch = MessageStore.get_batch
    real_rows = lcm_tools._lcm_recall_event_time_rows

    def counted_rows(*args, **kwargs):
        calls["event_time_rows"] += 1
        return real_rows(*args, **kwargs)

    def counted_search(self, *args, **kwargs):
        calls["search"] += 1
        return real_search(self, *args, **kwargs)

    def counted_get_batch(self, *args, **kwargs):
        calls["get_batch"] += 1
        return real_get_batch(self, *args, **kwargs)

    monkeypatch.setattr(MessageStore, "search", counted_search)
    monkeypatch.setattr(MessageStore, "get_batch", counted_get_batch)
    monkeypatch.setattr(lcm_tools, "_lcm_recall_event_time_rows", counted_rows)
    payload = json.loads(
        lcm_tools.lcm_recall(
            {"query": "kanban dashboard sprint", "limit": 25}, engine=recall_engine
        )
    )
    assert any("event_time" in hit for hit in payload["hits"])
    # The event-time read is its own narrow statement, not a full-row get_batch.
    assert calls == {"search": 1, "get_batch": 0, "event_time_rows": 1}


def test_recall_event_time_read_selects_only_its_three_columns(
    recall_engine, monkeypatch
):
    observed, _bare = _seed_event_time_rows(recall_engine)
    statements = []

    def recorded_connect(*args, **kwargs):
        return _EventTimeReadConnection(sqlite3.connect(*args, **kwargs), statements)

    def no_get_batch(self, *args, **kwargs):
        raise AssertionError("the event-time read must not fetch full rows")

    monkeypatch.setattr(MessageStore, "get_batch", no_get_batch)
    _patched_event_time_rows(monkeypatch, connect=recorded_connect)
    payload = json.loads(
        lcm_tools.lcm_recall(
            {"query": "kanban dashboard sprint", "limit": 25}, engine=recall_engine
        )
    )
    reads = [sql for sql in statements if "FROM messages" in sql]
    assert len(reads) == 1 and reads[0].startswith(_EVENT_TIME_SQL + " WHERE store_id IN")
    for column in ("content", "tool_calls", "*"):
        assert column not in reads[0].split("FROM")[0]
    for hit in payload["hits"]:
        if hit["store_id"] in observed:
            assert hit["event_time"] == observed[hit["store_id"]]
    assert "event_time_unavailable" not in payload


def test_recall_event_time_read_finished_past_the_deadline_is_dropped(
    recall_engine, monkeypatch
):
    observed, _bare = _seed_event_time_rows(recall_engine)
    statements = []

    def slow_fetch_connect(*args, **kwargs):
        return _EventTimeReadConnection(
            sqlite3.connect(*args, **kwargs), statements, fetch_delay_s=0.3
        )

    # Unpatched, the same read returns every observed row.
    rows, reason = lcm_tools._lcm_recall_event_time_rows(
        recall_engine, list(observed), deadline=time.monotonic() + 30.0
    )
    assert reason is None and set(rows) == set(observed)
    monkeypatch.setattr(lcm_tools, "sqlite3", _SqliteWithConnect(slow_fetch_connect))
    rows, reason = lcm_tools._lcm_recall_event_time_rows(
        recall_engine, list(observed), deadline=time.monotonic() + 0.1
    )
    # The rows were fetched, but only after the budget ran out: the partial
    # result is dropped and reported as a deadline skip, never returned late.
    assert any(sql.startswith(_EVENT_TIME_SQL) for sql in statements)
    assert (rows, reason) == ({}, "deadline")


def test_recall_event_time_read_failure_sets_the_unavailable_marker(
    recall_engine, monkeypatch
):
    _seed_event_time_rows(recall_engine)
    monkeypatch.setattr(lcm_tools.time, "time", lambda: 2_000_000_000.0)
    request = {"query": "kanban dashboard sprint", "limit": 25}
    expected = _strip_event_time(
        json.loads(lcm_tools.lcm_recall(request, engine=recall_engine))
    )
    assert "event_time_unavailable" not in expected

    def failing_read(conn):
        raise sqlite3.OperationalError("disk I/O error")

    _patched_event_time_rows(
        monkeypatch,
        connect=lambda *args, **kwargs: _EventTimeReadConnection(
            sqlite3.connect(*args, **kwargs), [], before_read=failing_read
        ),
    )
    payload = json.loads(lcm_tools.lcm_recall(request, engine=recall_engine))
    # A failed read is reported, never passed off as "no recorded event time".
    assert payload.pop("event_time_unavailable") is True
    assert payload.pop("event_time_unavailable_reason") == "read_error"
    assert payload == expected


def test_recall_event_time_read_is_skipped_once_the_deadline_is_spent(
    recall_engine, monkeypatch
):
    _seed_event_time_rows(recall_engine)
    monkeypatch.setattr(lcm_tools.time, "time", lambda: 2_000_000_000.0)
    request = {"query": "kanban dashboard sprint", "limit": 25}
    expected = _strip_event_time(
        json.loads(lcm_tools.lcm_recall(request, engine=recall_engine))
    )
    reads = {"connect": 0}
    real_rows = lcm_tools._lcm_recall_event_time_rows
    real_connect = lcm_tools.sqlite3.connect

    def counted_connect(*args, **kwargs):
        reads["connect"] += 1
        return real_connect(*args, **kwargs)

    def spent_rows(engine, store_ids, *, deadline):
        # The rest of the pipeline ran inside its budget; only this read sees
        # it spent, so the hits are otherwise exactly the baseline.
        with monkeypatch.context() as patch:
            patch.setattr(lcm_tools.sqlite3, "connect", counted_connect)
            return real_rows(
                engine, store_ids, deadline=lcm_tools.time.monotonic() - 1.0
            )

    monkeypatch.setattr(lcm_tools, "_lcm_recall_event_time_rows", spent_rows)
    payload = json.loads(lcm_tools.lcm_recall(request, engine=recall_engine))
    assert reads == {"connect": 0}
    assert payload.pop("event_time_unavailable") is True
    assert payload.pop("event_time_unavailable_reason") == "deadline"
    assert payload == expected


def test_recall_event_time_read_cannot_outlive_the_deadline(recall_engine, monkeypatch, latency_check):
    _seed_event_time_rows(recall_engine)
    recall_engine._config.recall_query_timeout_s = 1.0
    connect_timeouts = []
    read_errors = []
    now = [0.0]
    if not latency_check:
        monkeypatch.setattr(time, "monotonic", lambda: now[0])

    def blocked_read(conn):
        # Only the private connection's progress handler can end the timed read.
        # The logical-clock case has a cap as a hang guard for a missing handler.
        if not latency_check:
            now[0] += 2.0
        guard = " WHERE x < 10000000" if not latency_check else ""
        try:
            conn.execute(
                "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n" + guard + ") "
                "SELECT count(*) FROM n"
            ).fetchall()
        except sqlite3.OperationalError as exc:
            read_errors.append(str(exc))
            raise

    def recorded_connect(*args, **kwargs):
        connect_timeouts.append(kwargs.get("timeout"))
        return _EventTimeReadConnection(
            sqlite3.connect(*args, **kwargs), [], before_read=blocked_read
        )

    _patched_event_time_rows(monkeypatch, connect=recorded_connect)
    started = time.monotonic() if latency_check else None
    payload = json.loads(
        lcm_tools.lcm_recall(
            {"query": "kanban dashboard sprint", "limit": 25}, engine=recall_engine
        )
    )
    if latency_check:
        assert time.monotonic() - started < 1.0 + 0.5
    else:
        assert len(read_errors) == 1 and "interrupt" in read_errors[0].lower()
    assert payload["hits"]
    assert not any("event_time" in hit for hit in payload["hits"])
    assert payload["event_time_unavailable"] is True
    assert payload["event_time_unavailable_reason"] == "deadline"
    # The busy wait is the remaining budget, never the store's 30 s timeout.
    assert len(connect_timeouts) == 1 and 0 < connect_timeouts[0] <= 1.0


def test_recall_event_time_path_error_sets_the_read_error_marker(
    recall_engine, monkeypatch
):
    _seed_event_time_rows(recall_engine)
    monkeypatch.setattr(lcm_tools.time, "time", lambda: 2_000_000_000.0)
    request = {"query": "kanban dashboard sprint", "limit": 25}
    expected = _strip_event_time(
        json.loads(lcm_tools.lcm_recall(request, engine=recall_engine))
    )

    class UnresolvablePath:
        def __init__(self, *args):
            pass

        def resolve(self):
            raise OSError(40, "Too many levels of symbolic links")

    _patched_event_time_rows(monkeypatch, path=UnresolvablePath)
    payload = json.loads(lcm_tools.lcm_recall(request, engine=recall_engine))
    assert payload.pop("event_time_unavailable") is True
    assert payload.pop("event_time_unavailable_reason") == "read_error"
    assert payload == expected


def test_recall_event_time_read_does_not_swallow_unrelated_errors(
    recall_engine, monkeypatch
):
    observed, _bare = _seed_event_time_rows(recall_engine)

    class BrokenPath:
        def __init__(self, *args):
            raise ValueError("not a filesystem error")

    monkeypatch.setattr(lcm_tools, "Path", BrokenPath)
    with pytest.raises(ValueError, match="not a filesystem error"):
        lcm_tools._lcm_recall_event_time_rows(
            recall_engine, list(observed), deadline=time.monotonic() + 30.0
        )


def _hit_order(payload):
    return [(hit["kind"], hit.get("store_id")) for hit in payload["hits"]]


def _without_event_time_marker(payload):
    payload = _strip_event_time(payload)
    payload.pop("event_time_unavailable", None)
    payload.pop("event_time_unavailable_reason", None)
    return payload


def _event_time_cap_baseline(engine, monkeypatch, request):
    """Main's response for ``request`` (no event-time fields) and its exact fit.

    Both details size the whole serialized response, including its envelope.
    """
    with monkeypatch.context() as patch:
        patch.setattr(lcm_tools, "_lcm_recall_event_time", lambda _stored: {})
        encoded = lcm_tools.lcm_recall(request, engine=engine)
        main = json.loads(encoded)
        if request["detail"] == "answer_ready":
            assert not main["provenance"]["answer_ready"]["response_truncated"]
        exact = len(encoded)
        # Sized to fit exactly, main still delivers every hit unchanged.
        patch.setattr(lcm_tools, "_LCM_RECALL_RESPONSE_CHAR_CAP", exact)
        refit_encoded = lcm_tools.lcm_recall(request, engine=engine)
    refit = json.loads(refit_encoded)
    assert refit["hits"] == main["hits"]
    if request["detail"] == "answer_ready":
        assert len(refit_encoded) == exact
        assert not refit["provenance"]["answer_ready"]["response_truncated"]
    return refit, exact


@pytest.mark.parametrize("detail", ["snippets", "answer_ready"])
def test_recall_event_time_never_evicts_a_hit_that_fits_exactly_on_main(
    recall_engine, monkeypatch, detail
):
    observed, _bare = _seed_event_time_rows(recall_engine)
    monkeypatch.setattr(lcm_tools.time, "time", lambda: 2_000_000_000.0)
    request = {"query": "kanban dashboard sprint", "detail": detail, "limit": 25}
    main, exact = _event_time_cap_baseline(recall_engine, monkeypatch, request)
    assert any(store_id in observed for _kind, store_id in _hit_order(main))

    monkeypatch.setattr(lcm_tools, "_LCM_RECALL_RESPONSE_CHAR_CAP", exact)
    encoded = lcm_tools.lcm_recall(request, engine=recall_engine)
    payload = json.loads(encoded)
    # The rows carry event time, yet the same hits come back in the same order:
    # the optional fields give way, never a hit.
    assert _hit_order(payload) == _hit_order(main)
    assert _without_event_time_marker(payload) == main
    if detail == "snippets":
        # At this exact bare-envelope boundary no optional marker fits.
        assert "event_time_unavailable" not in payload
        assert "event_time_unavailable_reason" not in payload
    assert len(encoded) <= exact


def test_recall_event_time_evicts_only_what_main_evicts(recall_engine, monkeypatch):
    observed, _bare = _seed_event_time_rows(recall_engine)
    monkeypatch.setattr(lcm_tools.time, "time", lambda: 2_000_000_000.0)
    request = {"query": "kanban dashboard sprint", "detail": "answer_ready", "limit": 25}
    _fit, exact = _event_time_cap_baseline(recall_engine, monkeypatch, request)
    # One character short: main itself must evict its lowest-ranked hit.
    monkeypatch.setattr(lcm_tools, "_LCM_RECALL_RESPONSE_CHAR_CAP", exact - 1)
    with monkeypatch.context() as patch:
        patch.setattr(lcm_tools, "_lcm_recall_event_time", lambda _stored: {})
        main = json.loads(lcm_tools.lcm_recall(request, engine=recall_engine))
    assert main["provenance"]["answer_ready"]["response_truncated"]

    encoded = lcm_tools.lcm_recall(request, engine=recall_engine)
    payload = json.loads(encoded)
    assert len(encoded) <= exact - 1
    assert _hit_order(payload) == _hit_order(main)
    assert _without_event_time_marker(payload) == main
    # The eviction freed room, so the stripped fields are reported after all.
    assert payload["event_time_unavailable_reason"] == "response_cap"
    assert any(hit["store_id"] in observed for hit in payload["hits"])


@pytest.mark.parametrize("detail", ["snippets", "answer_ready"])
def test_recall_event_time_over_the_cap_is_stripped_lowest_rank_first(
    recall_engine, monkeypatch, detail
):
    observed, _bare = _seed_event_time_rows(recall_engine)
    monkeypatch.setattr(lcm_tools.time, "time", lambda: 2_000_000_000.0)
    request = {"query": "kanban dashboard sprint", "detail": detail, "limit": 25}
    main, exact = _event_time_cap_baseline(recall_engine, monkeypatch, request)
    full_encoded = lcm_tools.lcm_recall(request, engine=recall_engine)
    full = json.loads(full_encoded)
    assert "event_time_unavailable" not in full
    full_size = len(full_encoded)
    assert full_size > exact

    monkeypatch.setattr(lcm_tools, "_LCM_RECALL_RESPONSE_CHAR_CAP", full_size - 1)
    encoded = lcm_tools.lcm_recall(request, engine=recall_engine)
    payload = json.loads(encoded)
    assert _hit_order(payload) == _hit_order(main)
    assert payload["event_time_unavailable"] is True
    assert payload["event_time_unavailable_reason"] == "response_cap"
    assert len(encoded) <= full_size - 1
    kept = [
        "event_time" in hit for hit in payload["hits"] if hit.get("store_id") in observed
    ]
    # Higher-ranked hits keep their fields; the lowest-ranked lose them first.
    assert kept[0] and not kept[-1]
    assert kept == sorted(kept, reverse=True)
    for new, old in zip(payload["hits"], full["hits"]):
        if "event_time" in new:
            assert new == old


def _fail_event_time_read(monkeypatch, reason):
    """Make the event-time read end with ``reason``, the rest of the run in budget."""
    if reason == "read_error":

        def failing_read(conn):
            raise sqlite3.OperationalError("disk I/O error")

        _patched_event_time_rows(
            monkeypatch,
            connect=lambda *args, **kwargs: _EventTimeReadConnection(
                sqlite3.connect(*args, **kwargs), [], before_read=failing_read
            ),
        )
        return
    real_rows = lcm_tools._lcm_recall_event_time_rows

    def spent_rows(engine, store_ids, *, deadline):
        return real_rows(engine, store_ids, deadline=lcm_tools.time.monotonic() - 1.0)

    monkeypatch.setattr(lcm_tools, "_lcm_recall_event_time_rows", spent_rows)


def _event_time_marker_cap(main, exact, reason):
    """A cap with room for ``main`` plus the ``reason`` marker, and ``main`` at it."""
    # The two keys plus the ``", "`` that joins them to the rest of the response.
    capped = exact + len(
        json.dumps(
            {"event_time_unavailable": True, "event_time_unavailable_reason": reason},
            ensure_ascii=False,
        )
    )
    # The response reports its cap, so the same digit count keeps main's size.
    assert len(str(capped)) == len(str(exact))
    main = json.loads(json.dumps(main))
    main["provenance"]["answer_ready"]["response_char_cap"] = capped
    return capped, main


@pytest.mark.parametrize("reason", ["read_error", "deadline"])
def test_recall_failed_event_time_read_marker_never_evicts_a_hit(
    recall_engine, monkeypatch, reason
):
    _seed_event_time_rows(recall_engine)
    _non_strict(recall_engine)
    monkeypatch.setattr(lcm_tools.time, "time", lambda: 2_000_000_000.0)
    request = {"query": "kanban dashboard sprint", "detail": "answer_ready", "limit": 25}
    main, exact = _event_time_cap_baseline(recall_engine, monkeypatch, request)
    _fail_event_time_read(monkeypatch, reason)
    uncapped = json.loads(lcm_tools.lcm_recall(request, engine=recall_engine))
    assert uncapped["event_time_unavailable_reason"] == reason

    # Sized to fit exactly on main: the marker has no room, so it gives way.
    monkeypatch.setattr(lcm_tools, "_LCM_RECALL_RESPONSE_CHAR_CAP", exact)
    encoded = lcm_tools.lcm_recall(request, engine=recall_engine)
    payload = json.loads(encoded)
    assert len(encoded) <= exact
    assert _hit_order(payload) == _hit_order(main)
    assert "event_time_unavailable" not in payload
    assert "event_time_unavailable_reason" not in payload
    assert _strip_event_time(payload) == main

    # With room for it, the marker comes back with its original reason.
    capped, main = _event_time_marker_cap(main, exact, reason)
    monkeypatch.setattr(lcm_tools, "_LCM_RECALL_RESPONSE_CHAR_CAP", capped)
    encoded = lcm_tools.lcm_recall(request, engine=recall_engine)
    payload = json.loads(encoded)
    assert len(encoded) <= capped
    assert _hit_order(payload) == _hit_order(main)
    assert payload["event_time_unavailable"] is True
    assert payload["event_time_unavailable_reason"] == reason
    assert _without_event_time_marker(payload) == main


def test_recall_event_time_cap_strip_keeps_the_read_error_reason(
    recall_engine, monkeypatch
):
    observed, _bare = _seed_event_time_rows(recall_engine)
    _non_strict(recall_engine)
    monkeypatch.setattr(lcm_tools.time, "time", lambda: 2_000_000_000.0)
    request = {"query": "kanban dashboard sprint", "detail": "answer_ready", "limit": 25}
    main, exact = _event_time_cap_baseline(recall_engine, monkeypatch, request)
    _fail_event_time_read(monkeypatch, "read_error")
    partial = json.loads(lcm_tools.lcm_recall(request, engine=recall_engine))
    # The single provenance batch covers hydrated and unhydrated hits together;
    # failed disclosure must not publish a possibly carried time as certain.
    assert not any("event_time" in hit for hit in partial["hits"])
    assert any(
        hit["store_id"] in observed and "event_time" not in hit
        for hit in partial["hits"]
    )
    assert partial["event_time_unavailable_reason"] == "read_error"

    capped, main = _event_time_marker_cap(main, exact, "read_error")
    monkeypatch.setattr(lcm_tools, "_LCM_RECALL_RESPONSE_CHAR_CAP", capped)
    encoded = lcm_tools.lcm_recall(request, engine=recall_engine)
    payload = json.loads(encoded)
    assert len(encoded) <= capped
    # The cap keeps the read failure reason, never ``response_cap``.
    assert not any("event_time" in hit for hit in payload["hits"])
    assert payload["event_time_unavailable"] is True
    assert payload["event_time_unavailable_reason"] == "read_error"
    assert _hit_order(payload) == _hit_order(main)
    assert _without_event_time_marker(payload) == main


def test_recall_event_time_read_of_null_observed_at_sets_no_marker(recall_engine):
    recall_engine._config.embeddings_enabled = False
    recall_engine._store.append(
        "session-a", {"role": "assistant", "content": "kanban dashboard sprint"}
    )
    payload = json.loads(
        lcm_tools.lcm_recall({"query": "kanban dashboard sprint"}, engine=recall_engine)
    )
    assert payload["hits"]
    assert "event_time_unavailable" not in payload
    assert "event_time_unavailable_reason" not in payload
    for hit in payload["hits"]:
        assert "event_time" not in hit
        assert "event_time_source" not in hit


def test_invalid_recall_detail_is_rejected(recall_engine):
    payload = json.loads(
        lcm_tools.lcm_recall(
            {"query": "kanban", "detail": "full-transcript"},
            engine=recall_engine,
        )
    )
    assert payload["error"] == "detail must be one of: snippets, answer_ready"


def test_recall_schema_exposes_answer_ready_as_opt_in():
    from hermes_lcm.schemas import LCM_RECALL

    detail = LCM_RECALL["parameters"]["properties"]["detail"]
    assert detail["enum"] == ["snippets", "answer_ready"]
    assert detail["default"] == "snippets"


def test_recall_reports_query_embedding_provider_and_usage(recall_engine, monkeypatch):
    provider = MockProvider()
    payload = _recall(
        recall_engine,
        monkeypatch,
        provider=provider,
        include="summaries",
    )

    assert payload["metrics"] == {
        "embedding_query_calls": 1,
        "embedding_query_tokens": 7,
        "embedding_query_tokens_complete": True,
        "embedding_queries": [
            {"provider": "mock", "model": "mock-model", "usage_tokens": 7}
        ],
    }


def test_answer_ready_applies_stable_post_rank_session_diversity(
    recall_engine, monkeypatch
):
    _non_strict(recall_engine)
    node_ids = []
    for index in range(7):
        node_ids.append(
            _add_summary(
                recall_engine,
                f"kanban same-session evidence {index}",
                session_id="session-a",
                created_at=10.0,
            )
        )
    for index in range(3):
        node_ids.append(
            _add_summary(
                recall_engine,
                f"kanban diverse-session evidence {index}",
                session_id=f"session-{index + 1}",
                created_at=10.0,
            )
        )
    _patch_summary_arm(
        monkeypatch,
        [_summary_hit(recall_engine, node_id) for node_id in node_ids],
    )

    payload = _recall(
        recall_engine,
        monkeypatch,
        include="summaries",
        detail="answer_ready",
        scope_bias=0.0,
        limit=8,
    )

    assert [hit["node_id"] for hit in payload["hits"]] == node_ids[:5] + node_ids[7:10]
    assert [hit["session_id"] for hit in payload["hits"]].count("session-a") == 5
    policy = payload["provenance"]["answer_ready"]
    assert policy["per_session_limit"] == 5
    assert policy["diversity_dropped_count"] == 2


def test_answer_ready_keeps_missing_session_refs_independently_eligible():
    entries = [
        {
            "hit": {"kind": "message_excerpt", "store_id": index, "session_id": None}
        }
        for index in range(7)
    ]

    selected, dropped = recall_delivery._diverse_entries(
        entries,
        limit=7,
        per_session_limit=5,
    )

    assert [entry["hit"]["store_id"] for entry in selected] == list(range(7))
    assert dropped == 0


def test_answer_ready_centers_message_content_on_exact_chunk_span(
    recall_engine, monkeypatch
):
    match = "kanban dashboard sprint"
    content = "a" * 2_500 + match + "z" * 2_500
    store_id = recall_engine._store.append(
        "session-a",
        {"role": "user", "content": content},
        source="chat",
    )
    match_start = content.index(match)
    match_end = match_start + len(match)
    _seed_chunk_vectors(
        recall_engine,
        [(store_id, 0, match_start, match_end, [1.0, 0.0])],
    )

    payload = _recall(
        recall_engine,
        monkeypatch,
        include="verbatim",
        detail="answer_ready",
        scope_bias=0.0,
        limit=1,
    )

    hit = payload["hits"][0]
    expected_offset = (match_start + match_end) // 2 - 1_200
    assert hit["store_id"] == store_id
    assert hit["content_offset"] == expected_offset
    assert len(hit["content"]) == 2_400
    assert match in hit["content"]
    assert hit["content_chars"] == len(content)
    assert hit["content_truncated"] is True
    assert hit["content_source"] == "message"
    assert hit["role"] == "user"
    assert hit["source"] == "chat"
    assert hit["evidence_span"] == {
        "char_start": match_start,
        "char_end": match_end,
    }


def test_answer_ready_far_apart_chunk_and_fts_keep_their_windows(
    recall_engine, monkeypatch
):
    semantic = "visual workspace status panel"
    content = ("a" * 497 + " dashboard " + "b" * 8002 + " "
               + semantic + " " + "z" * 2000)
    start = content.index(semantic)
    end = start + len(semantic)
    store_id = recall_engine._store.append(
        "session-a", {"role": "user", "content": content}, source="chat",
    )
    _seed_chunk_vectors(recall_engine, [(store_id, 0, start, end, [1.0, 0.0])])
    args = dict(query="dashboard", include="verbatim", detail="answer_ready",
                scope_bias=0.0, limit=1)
    fused = _recall(recall_engine, monkeypatch, **args)["hits"][0]
    assert set(fused["arms"]) == {"fts", "chunk"}

    # Controls run before the regression assertion: chunk-only keeps its span,
    # and embeddings-off still uses B2's FTS span when there is no chunk.
    with monkeypatch.context() as patch:
        patch.setattr(lcm_tools, "_lcm_recall_fts_arm", lambda *a, **k: ([], None))
        chunk_only = _recall(recall_engine, monkeypatch, **args)["hits"][0]
    assert chunk_only["arms"] == ["chunk"]
    assert chunk_only["evidence_span"] == {"char_start": start, "char_end": end}
    assert semantic in chunk_only["content"]
    recall_engine._config.embeddings_enabled = False
    fts_only = _recall(recall_engine, monkeypatch, **args)["hits"][0]
    assert fts_only["arms"] == ["fts"]
    assert "chunk_span" not in fts_only
    assert fts_only["evidence_span"] == {"char_start": 498, "char_end": 507}
    assert fts_only["content_offset"] == 0

    assert fused["chunk_span"] == chunk_only["chunk_span"]
    assert fused["evidence_span"] == chunk_only["evidence_span"]
    assert fused["content_offset"] == chunk_only["content_offset"]
    assert fused["content"] == chunk_only["content"]


@pytest.mark.parametrize("content", ["a>>b c d", "x>b and stuff"])
def test_fts_match_span_excludes_adjacent_marker_characters(content):
    with sqlite3.connect(":memory:") as connection:
        connection.execute("CREATE VIRTUAL TABLE docs USING fts5(content)")
        connection.execute("INSERT INTO docs VALUES (?)", (content,))
        snippet, = connection.execute(
            "SELECT snippet(docs, 0, '>>>', '<<<', '...', 16) "
            "FROM docs WHERE docs MATCH 'b'",
        ).fetchone()
    start = content.index("b")
    assert lcm_tools._lcm_recall_fts_match_span(snippet, content) == (start, start + 1)


def test_strict_fts_fallback_drops_stale_fused_chunk_span(recall_engine, monkeypatch):
    content = "The dashboard is ready."
    store_id = recall_engine._store.append("session-a", {"role": "user", "content": content})
    chunk_hit = {
        "kind": "message_excerpt", "store_id": store_id, "session_id": "session-a",
        "snippet": "obsolete vector passage", "content_offset": 120,
        "chunk_span": {"char_start": 120, "char_end": 143},
        "_fts_snippet": "The >>>dashboard<<< is ready.",
    }
    monkeypatch.setattr(lcm_tools, "_LCM_RECALL_ANSWER_READY_EXPANDED_HIT_LIMIT", 0)
    monkeypatch.setattr(lcm_tools, "_lcm_recall_chunk_arm",
                        lambda *a, **k: ([dict(chunk_hit)], "full", 1, 1))
    # Supply the corpus metadata needed to run the mock vector arm.
    _seed_chunk_vectors(recall_engine, [(store_id, 0, 0, len(content), [1.0, 0.0])])
    hit = _recall(recall_engine, monkeypatch, query="dashboard", include="verbatim",
                  detail="answer_ready", limit=1)["hits"][0]
    assert set(hit["arms"]) == {"chunk", "fts"}
    assert hit["snippet"] == content
    assert hit["content_offset"] == 0
    assert "chunk_span" not in hit


def test_answer_ready_expands_summary_ref_with_2400_char_bound(
    recall_engine, monkeypatch
):
    _non_strict(recall_engine)
    summary = "kanban dashboard sprint " + "summary-evidence " * 240
    node = _add_summary(
        recall_engine,
        summary,
        session_id="session-a",
        created_at=10.0,
    )
    _seed_summary_vectors(recall_engine, [(node, [1.0, 0.0])])

    payload = _recall(
        recall_engine,
        monkeypatch,
        include="summaries",
        detail="answer_ready",
        limit=1,
    )

    hit = payload["hits"][0]
    assert hit["node_id"] == node
    assert hit["snippet"] == summary[:300]
    assert hit["content"] == summary[:2_400]
    assert hit["content_returned_chars"] == 2_400
    assert hit["content_truncated"] is True
    assert hit["content_source"] == "summary"
    assert hit["source"] == "summary"


def test_answer_ready_expands_only_first_eight_and_reports_policy(
    recall_engine, monkeypatch
):
    _non_strict(recall_engine)
    node_ids = [
        _add_summary(
            recall_engine,
            "kanban dashboard sprint " + (f"evidence-{index} " * 300),
            session_id=f"session-{index}",
            created_at=10.0,
        )
        for index in range(9)
    ]
    _patch_summary_arm(
        monkeypatch,
        [_summary_hit(recall_engine, node_id) for node_id in node_ids],
    )
    monkeypatch.setattr(lcm_tools, "resolve_provider", lambda _config: MockProvider())

    raw = lcm_tools.lcm_recall(
        {
            "query": "kanban dashboard sprint",
            "include": "summaries",
            "detail": "answer_ready",
            "scope_bias": 0.0,
            "limit": 9,
        },
        engine=recall_engine,
    )
    payload = json.loads(raw)

    assert len(raw) <= 64_000
    assert len(payload["hits"]) == 9
    assert all(len(hit["content"]) <= 2_400 for hit in payload["hits"][:8])
    assert "content" not in payload["hits"][8]
    policy = payload["provenance"]["answer_ready"]
    assert policy["expanded_hit_count"] == 8
    assert policy["expanded_hit_limit"] == 8
    assert policy["per_hit_char_cap"] == 2_400
    assert policy["snippet_char_cap"] == 300
    assert policy["response_char_cap"] == 64_000
    assert policy["response_truncated"] is False
    assert "whole hits only" in policy["response_policy"]
    assert "no additional retrieval search" in policy["hydration_policy"]


def test_answer_ready_enforces_complete_response_cap_and_marks_query_truncation(
    recall_engine, monkeypatch
):
    _non_strict(recall_engine)
    node = _add_summary(
        recall_engine,
        "bounded summary evidence",
        session_id="session-a",
        created_at=10.0,
    )
    _patch_summary_arm(monkeypatch, [_summary_hit(recall_engine, node)])
    monkeypatch.setattr(lcm_tools, "resolve_provider", lambda _config: MockProvider())

    raw = lcm_tools.lcm_recall(
        {
            "query": "q" * 70_000,
            "include": "summaries",
            "detail": "answer_ready",
            "limit": 1,
        },
        engine=recall_engine,
    )
    payload = json.loads(raw)

    assert len(raw) <= 64_000
    assert len(payload["query"]) == 4_096
    assert len(payload["hits"]) == 1
    assert payload["provenance"]["answer_ready"]["query_truncated"] is True


def test_answer_ready_hydration_uses_exact_reads_without_an_extra_search(
    recall_engine, monkeypatch
):
    match = "kanban dashboard sprint"
    content = "prefix " * 400 + match + " suffix" * 400
    store_id = recall_engine._store.append(
        "session-a",
        {"role": "user", "content": content},
    )
    start = content.index(match)
    _seed_chunk_vectors(
        recall_engine,
        [(store_id, 0, start, start + len(match), [1.0, 0.0])],
    )
    calls = {"search": 0, "get_batch": 0}
    real_search = MessageStore.search
    real_get_batch = MessageStore.get_batch

    def counted_search(self, *args, **kwargs):
        calls["search"] += 1
        return real_search(self, *args, **kwargs)

    def counted_get_batch(self, *args, **kwargs):
        calls["get_batch"] += 1
        return real_get_batch(self, *args, **kwargs)

    monkeypatch.setattr(MessageStore, "search", counted_search)
    monkeypatch.setattr(MessageStore, "get_batch", counted_get_batch)

    payload = _recall(
        recall_engine,
        monkeypatch,
        include="verbatim",
        detail="answer_ready",
        scope_bias=0.0,
        limit=1,
    )

    assert payload["hits"][0]["store_id"] == store_id
    assert calls == {"search": 1, "get_batch": 1}


def test_recall_scans_full_corpus_not_grep_recency_window(recall_engine, monkeypatch):
    """Recall must NOT inherit grep's 2000-recent bound, or 'all time' truncates."""
    recall_engine._config.recall_scan_rows = 25_000
    recall_engine._config.embedding_bounded_scan_rows = 2_000
    observed: list[int] = []

    from hermes_lcm.vector_store import KNNResult

    class BoundCapturingStore:
        def __init__(self, *_args, bounded_scan_rows=None, **_kwargs):
            observed.append(bounded_scan_rows)

        def knn(self, *_args, **_kwargs):
            return KNNResult(coverage="none")

        def knn_chunks(self, *_args, **_kwargs):
            return KNNResult(coverage="none")

        def close(self):
            pass

    monkeypatch.setattr(lcm_tools, "VectorStore", BoundCapturingStore)
    monkeypatch.setattr(lcm_tools, "resolve_provider", lambda _config: MockProvider())

    json.loads(lcm_tools.lcm_recall({"query": "anything", "include": "all"}, engine=recall_engine))

    # Both vector arms request the large recall bound, never the small grep one.
    assert observed and all(bound == 25_000 for bound in observed)


def test_chunk_hydrate_is_batched_not_n_plus_1(recall_engine, monkeypatch):
    """F4-chunk-hydrate-n-plus-1: hydrate_chunk_hits issues ONE batched JOIN over
    all ranked chunk ids, not a SELECT per hit, and preserves rank order."""
    import sqlite3 as _sqlite
    import hermes_lcm.retrieval_core as rc
    from hermes_lcm.retrieval_core import hydrate_chunk_hits

    contents = {}
    for i in range(5):
        sid = recall_engine._store.append(CURRENT, {"role": "user", "content": f"chunk excerpt number {i} body"})
        contents[sid] = i
    ranked = [(f"{sid}:0", 1.0 - 0.01 * n, "chunk") for n, sid in enumerate(contents)]
    # Seed the chunk meta rows the JOIN reads.
    _seed_chunk_vectors(recall_engine, [(sid, 0, 0, 15, [1.0, 0.0]) for sid in contents])

    select_count = {"n": 0}
    real_connect = _sqlite.connect

    class CountingConnection(_sqlite.Connection):
        def execute(self, sql, *args, **kw):
            if "lcm_chunk_meta" in sql:
                select_count["n"] += 1
            return super().execute(sql, *args, **kw)

    def counting_connect(*a, **k):
        k["factory"] = CountingConnection
        return real_connect(*a, **k)

    monkeypatch.setattr(rc.sqlite3, "connect", counting_connect)
    deadline = __import__("time").monotonic() + 30.0
    hits = hydrate_chunk_hits(recall_engine, ranked_rows=ranked, knn_limit=50, deadline=deadline, snippet_chars=200)

    assert len(hits) == 5
    assert select_count["n"] == 1  # single batched JOIN, not 5
    # Rank order preserved (highest score first).
    assert [h["store_id"] for h, _ in hits] == list(contents)


def test_recall_query_timeout_has_its_own_budget(monkeypatch, tmp_path):
    """sprint-opt-2: lcm_recall uses recall_query_timeout_s (default 8.0), env
    LCM_RECALL_QUERY_TIMEOUT_S, distinct from lcm_grep's 3.0s query deadline."""
    assert LCMConfig(database_path=str(tmp_path / "d.db")).recall_query_timeout_s == 8.0
    monkeypatch.setenv("LCM_RECALL_QUERY_TIMEOUT_S", "12.5")
    monkeypatch.setenv("LCM_EMBEDDING_QUERY_TIMEOUT_S", "3.0")
    cfg = LCMConfig.from_env()
    assert cfg.recall_query_timeout_s == 12.5
    assert cfg.embedding_query_timeout_s == 3.0  # grep's deadline untouched


def test_rerank_model_default_and_env_override(monkeypatch):
    assert LCMConfig().rerank_model == "rerank-2.5-lite"

    monkeypatch.setenv("LCM_RERANK_MODEL", "rerank-2.5")
    assert LCMConfig.from_env().rerank_model == "rerank-2.5"
def test_rerank_window_limit_defaults_to_zero_and_reads_env(monkeypatch, tmp_path):
    assert LCMConfig(database_path=str(tmp_path / "default.db")).rerank_window_limit == 0
    monkeypatch.setenv("LCM_RERANK_WINDOW_LIMIT", "10")
    assert LCMConfig.from_env().rerank_window_limit == 10


def test_rerank_margin_defaults_to_zero_and_reads_env(monkeypatch, tmp_path):
    assert LCMConfig(database_path=str(tmp_path / "default.db")).rerank_margin == 0.0
    monkeypatch.setenv("LCM_RERANK_MARGIN", "0.25")
    assert LCMConfig.from_env().rerank_margin == 0.25


def test_summary_source_expansion_refuses_an_expired_deadline(recall_engine):
    node = SimpleNamespace(
        node_id=1,
        session_id="session-a",
    )

    with pytest.raises(TimeoutError, match="summary source expansion"):
        lcm_tools._lcm_recall_summary_source_hits(
            recall_engine,
            [(node, 1.0)],
            current=CURRENT,
            candidate_limit=5,
            lead_limit=1,
            deadline=-1.0,
        )


def test_recall_arm_weights_default_and_env_lenient(monkeypatch, tmp_path):
    """B2: recall_arm_weights default to fts=0.5,summary=1,chunk=1 and the env
    override parses leniently -- unknown arms, malformed pairs, and non-numeric
    weights are dropped while unspecified arms keep their default."""
    assert LCMConfig(database_path=str(tmp_path / "d.db")).recall_arm_weights == {
        "fts": 0.5,
        "summary": 1.0,
        "chunk": 1.0,
    }
    monkeypatch.setenv("LCM_RECALL_ARM_WEIGHTS", "fts=0.7, chunk=0.9 ,bogus=1,summary=x,,junk")
    cfg = LCMConfig.from_env()
    assert cfg.recall_arm_weights == {"fts": 0.7, "summary": 1.0, "chunk": 0.9}


def test_recall_echoes_arm_weights_in_provenance(recall_engine, monkeypatch):
    """B2: the weights actually applied to the arms that ran are echoed back
    under provenance.arm_weights."""
    recall_engine._config.recall_arm_weights = {"fts": 0.5, "summary": 1.0, "chunk": 1.0}
    node = _add_summary(recall_engine, "kanban board dashboard sprint plan", session_id="session-a", created_at=10.0)
    _seed_summary_vectors(recall_engine, [(node, [1.0, 0.0])])

    payload = _recall(recall_engine, monkeypatch, include="summaries", limit=5)

    assert payload["provenance"]["arms_run"] == ["summary"]
    assert payload["provenance"]["arm_weights"] == {"summary": 1.0}


def test_recall_uses_recall_timeout_budget(recall_engine, monkeypatch):
    """lcm_recall builds its deadline from recall_query_timeout_s, not the grep one."""
    recall_engine._config.recall_query_timeout_s = 8.0
    recall_engine._config.embedding_query_timeout_s = 0.001  # would insta-timeout if used
    recall_engine._store.append(CURRENT, {"role": "user", "content": "kanban dashboard sprint budget"})

    payload = _recall(recall_engine, monkeypatch, include="verbatim", limit=5)
    assert payload.get("timeout") is not True
    assert payload["hits"]


def test_slow_fts_arm_cannot_starve_semantic_recall_and_rerank(recall_engine, monkeypatch):
    """A slow first arm degrades alone instead of consuming the whole recall budget."""
    recall_engine._config.recall_query_timeout_s = 8.0
    recall_engine._config.embedding_provider = "voyage"
    recall_engine._config.embedding_model = "voyage-4-large"
    recall_engine._config.rerank_enabled = True
    node = _add_summary(
        recall_engine,
        "semantic result survives slow full-text search",
        session_id="session-a",
        created_at=1.0,
    )
    _seed_summary_vectors(
        recall_engine,
        [(node, [1.0, 0.0])],
        provider="voyage",
        model="voyage-4-large",
    )

    clock = [100.0]
    captured: dict[str, float] = {}

    class VoyageProvider(MockProvider):
        provider_id = "voyage"
        model_id = "voyage-4-large"

        def rerank(self, _query, documents, *, top_k=None, timeout, model="rerank-2.5-lite"):
            return [(index, 1.0) for index, _document in enumerate(documents)]

    provider = VoyageProvider()

    def slow_fts(_engine, _query, *, candidate_limit, deadline, excluded_session_ids):
        del candidate_limit
        captured["fts_deadline"] = deadline
        clock[0] = deadline
        return [], {"error": "full-text deadline exhausted", "timeout": True}

    def summary_arm(_engine, **_kwargs):
        return (
            [
                {
                    "kind": "summary",
                    "node_id": 1,
                    "session_id": "session-a",
                    "timestamp": 1.0,
                    "snippet": "semantic result survives slow full-text search",
                    "from_current_session": False,
                    "expand_hint": "lcm_expand(node_id=1)",
                }
            ],
            "full",
            1,
            1,
            [],
            None,
        )

    monkeypatch.setattr(lcm_tools.time, "monotonic", lambda: clock[0])
    _freeze_vector_store_clock(monkeypatch, clock)
    monkeypatch.setattr(lcm_tools, "resolve_provider", lambda _config: provider)
    monkeypatch.setattr(lcm_tools, "_resolve_recall_chunk_provider", lambda *_a, **_k: provider)
    monkeypatch.setattr(lcm_tools, "_lcm_recall_fts_arm", slow_fts)
    monkeypatch.setattr(lcm_tools, "_lcm_recall_summary_arm", summary_arm)
    monkeypatch.setattr(lcm_tools, "_lcm_recall_chunk_arm", lambda *_a, **_k: ([], "none", 0, 0))

    payload = json.loads(
        lcm_tools.lcm_recall(
            {"query": "semantic deadline fairness", "include": "all", "limit": 5},
            engine=recall_engine,
        )
    )

    assert captured["fts_deadline"] < 108.0
    assert payload["provenance"]["arms_run"] == ["summary"]
    assert payload["provenance"]["coverage"] == {
        "fts": "none",
        "summary": "full",
        "chunk": "none",
    }
    assert payload["provenance"]["rerank"] == "applied"
    assert payload["hits"][0]["node_id"] == 1
    assert payload["degraded"] is True
    # The arm-local cap is deliberate, so its expiry degrades FTS coverage and
    # names itself in degraded_reason -- it never claims the REQUEST budget was
    # exhausted, which this run (semantic arm + rerank both completed) refutes.
    assert payload.get("timeout") is not True
    assert "full-text arm capped to preserve semantic recall budget" in [
        reason.strip() for reason in payload["degraded_reason"].split(";")
    ]
    assert "full-text arm unavailable" not in payload["degraded_reason"]


def test_capped_fts_expiry_reports_coverage_not_request_timeout(
    recall_engine, monkeypatch
):
    """REGRESSION: a slow FTS arm fenced by the sub-budget, with the semantic arm
    then succeeding inside the SAME request, must not report request-level
    ``timeout``.

    ``timeout`` is an agent-visible assertion that the recall budget ran out. A
    deliberate arm-local cap that expires while the request still has ~75% of
    its budget left -- and while the summary arm goes on to return hits with
    that budget -- did not exhaust anything. The honest disclosure is the FTS
    coverage vocabulary (``none``) plus a degraded_reason naming the cap.
    """
    recall_engine._config.recall_query_timeout_s = 8.0
    recall_engine._config.embedding_provider = "voyage"
    recall_engine._config.embedding_model = "voyage-4-large"
    node = _add_summary(
        recall_engine,
        "semantic hit lands while full-text is fenced",
        session_id="session-a",
        created_at=1.0,
    )
    _seed_summary_vectors(
        recall_engine,
        [(node, [1.0, 0.0])],
        provider="voyage",
        model="voyage-4-large",
    )

    clock = [100.0]
    captured: dict[str, float] = {}

    provider = MockProvider()
    provider.provider_id = "voyage"
    provider.model_id = "voyage-4-large"

    def slow_fts(_engine, _query, *, candidate_limit, deadline, excluded_session_ids):
        del candidate_limit
        captured["fts_deadline"] = deadline
        # Burn exactly the arm's sub-budget, nothing of the rest.
        clock[0] = deadline
        return [], {
            "error": "lcm_grep request deadline exceeded",
            "mode": "recall",
            "timeout": True,
            "timeout_stage": "full_text",
        }

    def summary_arm(_engine, **_kwargs):
        return (
            [
                {
                    "kind": "summary",
                    "node_id": node,
                    "session_id": "session-a",
                    "timestamp": 1.0,
                    "snippet": "semantic hit lands while full-text is fenced",
                    "from_current_session": False,
                    "expand_hint": f"lcm_expand(node_id={node})",
                }
            ],
            "full",
            1,
            1,
            [],
            None,
        )

    monkeypatch.setattr(lcm_tools.time, "monotonic", lambda: clock[0])
    _freeze_vector_store_clock(monkeypatch, clock)
    monkeypatch.setattr(lcm_tools, "resolve_provider", lambda _config: provider)
    monkeypatch.setattr(
        lcm_tools, "_resolve_recall_chunk_provider", lambda *_a, **_k: provider
    )
    monkeypatch.setattr(lcm_tools, "_lcm_recall_fts_arm", slow_fts)
    monkeypatch.setattr(lcm_tools, "_lcm_recall_summary_arm", summary_arm)
    monkeypatch.setattr(
        lcm_tools, "_lcm_recall_chunk_arm", lambda *_a, **_k: ([], "none", 0, 0)
    )

    payload = json.loads(
        lcm_tools.lcm_recall(
            {"query": "capped arm disclosure", "include": "all", "limit": 5},
            engine=recall_engine,
        )
    )

    # The cap really did fire, and it really did expire.
    assert captured["fts_deadline"] == 102.0
    assert payload["provenance"]["coverage"]["fts"] == "none"
    # ... yet the request had budget left and spent it on the semantic arm.
    assert payload["provenance"]["arms_run"] == ["summary"]
    assert payload["provenance"]["coverage"]["summary"] == "full"
    assert payload["hits"][0]["node_id"] == node
    # So the payload must NOT assert budget exhaustion.
    assert payload.get("timeout") is not True
    assert payload["degraded"] is True
    assert "full-text arm capped to preserve semantic recall budget" in [
        reason.strip() for reason in payload["degraded_reason"].split(";")
    ]
    assert "full-text arm unavailable" not in payload["degraded_reason"]


def test_uncapped_fts_timeout_still_reports_request_timeout(
    recall_engine, monkeypatch
):
    """The cap-aware suppression above is gated on the cap, not on FTS timeouts.

    With no usable vector corpus the arm keeps the FULL request deadline, so an
    FTS timeout there IS request-budget exhaustion and must still surface as
    ``timeout``. Without this, the fix would silently swallow real timeouts.
    """
    recall_engine._config.recall_query_timeout_s = 8.0
    recall_engine._config.embedding_provider = "voyage"
    recall_engine._config.embedding_model = "voyage-4-large"

    clock = [100.0]
    captured: dict[str, float] = {}

    def timing_out_fts(_engine, _query, *, candidate_limit, deadline, excluded_session_ids):
        del candidate_limit
        captured["fts_deadline"] = deadline
        return [], {
            "error": "lcm_grep request deadline exceeded",
            "mode": "recall",
            "timeout": True,
            "timeout_stage": "full_text",
        }

    monkeypatch.setattr(lcm_tools.time, "monotonic", lambda: clock[0])
    _freeze_vector_store_clock(monkeypatch, clock)
    monkeypatch.setattr(lcm_tools, "resolve_provider", lambda _config: MockProvider())
    monkeypatch.setattr(lcm_tools, "_lcm_recall_fts_arm", timing_out_fts)

    payload = json.loads(
        lcm_tools.lcm_recall(
            {"query": "uncapped timeout", "include": "all", "limit": 5},
            engine=recall_engine,
        )
    )

    assert captured["fts_deadline"] == 108.0
    assert payload["provenance"]["coverage"]["fts"] == "none"
    assert payload["timeout"] is True
    assert "full-text arm unavailable" in payload["degraded_reason"]


# Every non-canonical spelling ``resolve_provider`` accepts, paired with the
# ``provider_id`` warmup registers its profiles under. ``ollama`` has no alias.
_PROVIDER_ALIAS_PAIRS = [
    ("voyageai", "voyage"),
    ("fast-embed", "fastembed"),
    ("openai", "openai-compatible"),
    ("siliconflow", "openai-compatible"),
]


@pytest.mark.parametrize(("configured_provider", "canonical_provider"), _PROVIDER_ALIAS_PAIRS)
def test_provider_alias_resolves_to_its_canonical_provider_id(
    tmp_path, configured_provider, canonical_provider
):
    """The alias table above is what ``resolve_provider`` actually does.

    The recall preflight maps config spellings to canonical IDs by hand, so this
    pins the pairing to the resolver rather than to a remembered constant: an
    alias whose provider_id changes upstream fails here instead of silently
    disabling the FTS cap for that provider.
    """
    config = LCMConfig(
        database_path=str(tmp_path / "alias.db"),
        embeddings_enabled=True,
        embedding_provider=configured_provider,
        embedding_model="alias-model",
        embedding_base_url="http://localhost:8080/v1",
    )
    assert real_resolve_provider(config).provider_id == canonical_provider


@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("unreadable", [False, True])
def test_catchup_advisory_classification_never_masks_read_error(recall_engine, monkeypatch, local, unreadable):
    provider = SimpleNamespace(model_id="fixture-model")
    if local:
        provider.provider_id = "fastembed"
    store = VectorStore(recall_engine._store.db_path, config=recall_engine._config)
    try:
        store.register_profile("fixture-model", "fastembed", 2)
    finally:
        store.close()
    if unreadable:
        def fail(*args, **kwargs):
            raise sqlite3.OperationalError("synthetic metadata read failure")
        monkeypatch.setattr(lcm_tools.sqlite3, "connect", fail)
    reason = lcm_tools._lcm_recall_catchup_reason(recall_engine, provider, "summary")
    if local:
        assert "catching up" in reason and "coverage not certified" in reason
    else:
        assert reason is None


@pytest.mark.parametrize(("configured_provider", "canonical_provider"), _PROVIDER_ALIAS_PAIRS)
def test_provider_alias_uses_existing_vector_corpus_for_fts_fairness(
    recall_engine,
    monkeypatch,
    configured_provider,
    canonical_provider,
):
    """Supported provider aliases select the same corpus as provider resolution."""
    recall_engine._config.recall_query_timeout_s = 8.0
    recall_engine._config.embedding_provider = configured_provider
    node = _add_summary(
        recall_engine,
        "semantic result behind the provider alias",
        session_id="session-a",
        created_at=1.0,
    )
    _seed_summary_vectors(
        recall_engine,
        [(node, [1.0, 0.0])],
        provider=canonical_provider,
    )
    if canonical_provider == "fastembed":
        from hermes_lcm import command, embedding_maintenance
        embedding_maintenance.note_local_model_present(recall_engine._config)
        store = VectorStore(recall_engine._store.db_path, config=recall_engine._config)
        try:
            for task in ("summary", "chunk"):
                identity = store.register_profile("mock-model", "fastembed", 2, task=task)
                command._record_embedding_catchup(recall_engine._store.db_path, task, identity, 0)
        finally:
            store.close()

    provider = MockProvider()
    provider.provider_id = canonical_provider
    clock = [100.0]
    captured: dict[str, float] = {}

    def fts_arm(_engine, _query, *, candidate_limit, deadline, excluded_session_ids):
        del candidate_limit
        captured["fts_deadline"] = deadline
        return [], None

    monkeypatch.setattr(lcm_tools.time, "monotonic", lambda: clock[0])
    _freeze_vector_store_clock(monkeypatch, clock)
    monkeypatch.setattr(lcm_tools, "probe_provider_availability", lambda config: {"available": True, "detail": "synthetic backend"})
    monkeypatch.setattr(lcm_tools, "resolve_provider", lambda _config: provider)
    monkeypatch.setattr(lcm_tools, "_lcm_recall_fts_arm", fts_arm)

    payload = json.loads(
        lcm_tools.lcm_recall(
            {"query": "provider alias", "include": "all", "limit": 5},
            engine=recall_engine,
        )
    )

    assert captured["fts_deadline"] == 102.0
    assert payload["provenance"]["coverage"]["summary"] == "full"
    assert payload["hits"][0]["node_id"] == node


def test_preflight_scan_deadline_is_bounded():
    """The corpus preflight gets a small independent scan budget.

    A no-match probe over a fully-orphaned corpus must exhaust candidates
    despite ``LIMIT 1``; aborting it only at the REQUEST deadline would hand
    the FTS arm an already-expired budget -- the preflight would starve the
    very request it exists to protect. The scan deadline is therefore bounded
    by a small absolute cap, a fraction of the remaining budget, and the
    request deadline itself.
    """
    # Long request: the absolute cap binds.
    assert lcm_tools._lcm_recall_preflight_scan_deadline(100.0, 200.0) == pytest.approx(
        100.0 + lcm_tools._LCM_RECALL_PREFLIGHT_MAX_BUDGET_S
    )
    # Short request: the fractional bound binds.
    assert lcm_tools._lcm_recall_preflight_scan_deadline(100.0, 101.0) == pytest.approx(
        100.0 + 1.0 * lcm_tools._LCM_RECALL_PREFLIGHT_BUDGET_FRACTION
    )
    # Nearly-expired request: never extends past the request deadline.
    assert (
        lcm_tools._lcm_recall_preflight_scan_deadline(100.0, 100.0005) == 100.0005
    )
    # Already-expired request: scan is born expired, preflight fails open fast.
    assert lcm_tools._lcm_recall_preflight_scan_deadline(100.0, 99.0) <= 100.0


def test_preflight_scan_expiry_fails_open_to_full_fts_budget(
    recall_engine, monkeypatch
):
    """An expired preflight scan keeps the FULL budget with the FTS arm.

    Same live corpus as
    ``test_provider_alias_uses_existing_vector_corpus_for_fts_fairness`` (the
    engaged-cap control at 102.0): when the preflight's scan budget expires the
    preflight reports no semantic route, so FTS keeps the entire request budget
    (fail-open) -- and the semantic arms themselves still run and score, so the
    only cost of the expiry is the missing cap, never lost recall.
    """
    recall_engine._config.recall_query_timeout_s = 8.0
    node = _add_summary(
        recall_engine,
        "semantic result behind an expired preflight scan",
        session_id="session-a",
        created_at=1.0,
    )
    _seed_summary_vectors(recall_engine, [(node, [1.0, 0.0])])

    clock = [100.0]
    captured = _capture_fts_deadline(monkeypatch, clock)
    monkeypatch.setattr(
        lcm_tools,
        "_lcm_recall_preflight_scan_deadline",
        lambda now, deadline: now,
    )

    payload = json.loads(
        lcm_tools.lcm_recall(
            {"query": "expired preflight", "include": "all", "limit": 5},
            engine=recall_engine,
        )
    )

    assert captured["fts_deadline"] == 108.0
    assert payload["provenance"]["coverage"]["summary"] == "full"
    assert payload["hits"][0]["node_id"] == node


def test_excluded_summary_vectors_do_not_cap_the_fts_arm(recall_engine, monkeypatch):
    """Session eligibility is part of the scans' predicate, so the preflight mirrors it.

    The vector arms consume ``candidate_session_ids`` as a hard scope filter, so
    a corpus whose only live summary vectors sit in an EXCLUDED session cannot
    return an eligible semantic hit. Capping FTS on its account would shorten
    the only arm able to reach the eligible session's content.
    """
    recall_engine._config.recall_query_timeout_s = 8.0
    node = _add_summary(
        recall_engine,
        "summary vector living in the excluded session",
        session_id="session-a",
        created_at=1.0,
    )
    _seed_summary_vectors(recall_engine, [(node, [1.0, 0.0])])
    # Eligible FTS-only content keeps the candidate whitelist non-empty, so the
    # preflight's exclusion predicate itself is what must decline the corpus.
    recall_engine._store.append(
        "session-b", {"role": "user", "content": "eligible fts-only content"}
    )

    captured = _capture_fts_deadline(monkeypatch, [100.0])
    payload = json.loads(
        lcm_tools.lcm_recall(
            {
                "query": "excluded summary corpus",
                "include": "all",
                "limit": 5,
                "exclude_session_ids": ["session-a"],
            },
            engine=recall_engine,
        )
    )

    assert captured["fts_deadline"] == 108.0
    assert all(hit.get("node_id") != node for hit in payload["hits"])


def test_excluded_chunk_vectors_do_not_cap_the_fts_arm(recall_engine, monkeypatch):
    """Same fence on the chunk arm: its scan is scoped to eligible sessions."""
    recall_engine._config.recall_query_timeout_s = 8.0
    store_id = recall_engine._store.append(
        "session-a", {"role": "user", "content": "chunk vector in excluded session"}
    )
    _seed_chunk_vectors(recall_engine, [(store_id, 0, 0, 20, [1.0, 0.0])])
    recall_engine._store.append(
        "session-b", {"role": "user", "content": "eligible fts-only content"}
    )

    captured = _capture_fts_deadline(monkeypatch, [100.0])
    json.loads(
        lcm_tools.lcm_recall(
            {
                "query": "excluded chunk corpus",
                "include": "verbatim",
                "limit": 5,
                "exclude_session_ids": ["session-a"],
            },
            engine=recall_engine,
        )
    )

    assert captured["fts_deadline"] == 108.0


def test_worker_saturation_is_not_reported_as_the_fts_cap(recall_engine, monkeypatch):
    """A saturated worker pool returns the deadline-shaped payload without the
    arm ever running, so it must not be reported as the deliberate cap firing.

    ``_run_within_deadline`` raises ``_WorkerCapacityError`` when all slots are
    busy and ``_lcm_grep_full_text_with_deadline`` marks the deadline-shaped
    payload as worker saturation for recall. Recall reports the busy pool
    with no request timeout.
    """
    recall_engine._config.recall_query_timeout_s = 8.0
    node = _add_summary(
        recall_engine,
        "live corpus while the fts worker pool is saturated",
        session_id="session-a",
        created_at=1.0,
    )
    _seed_summary_vectors(recall_engine, [(node, [1.0, 0.0])])

    clock = [100.0]

    def saturated_fts(_engine, _query, *, candidate_limit, deadline, excluded_session_ids):
        del candidate_limit, deadline, excluded_session_ids
        # No clock advance: the arm never acquired a worker slot.
        return [], {
            "error": "lcm_grep request deadline exceeded",
            "mode": "recall",
            "timeout": True,
            "timeout_stage": "full_text",
            "_workers_busy": True,
        }

    monkeypatch.setattr(lcm_tools.time, "monotonic", lambda: clock[0])
    _freeze_vector_store_clock(monkeypatch, clock)
    monkeypatch.setattr(lcm_tools, "resolve_provider", lambda _config: MockProvider())
    monkeypatch.setattr(lcm_tools, "_lcm_recall_fts_arm", saturated_fts)

    payload = json.loads(
        lcm_tools.lcm_recall(
            {"query": "saturated workers", "include": "all", "limit": 5},
            engine=recall_engine,
        )
    )

    assert payload["provenance"]["coverage"]["fts"] == "none"
    reasons = [r.strip() for r in payload["degraded_reason"].split(";")]
    assert "full-text arm skipped: workers busy" in reasons
    assert "full-text arm capped to preserve semantic recall budget" not in reasons
    assert "timeout" not in payload


def test_scope_resolution_timeout_does_not_cap_the_fts_arm(recall_engine, monkeypatch):
    """A timed-out scope resolution drops the vector arms, so it must not cap FTS.

    ``_retrieval_candidate_session_ids`` failing closed means the semantic arms
    deliver nothing this request; FTS is the only arm left and keeps the full
    budget.
    """
    recall_engine._config.recall_query_timeout_s = 8.0
    node = _add_summary(
        recall_engine,
        "live corpus behind a timed-out scope resolution",
        session_id="session-a",
        created_at=1.0,
    )
    _seed_summary_vectors(recall_engine, [(node, [1.0, 0.0])])

    captured = _capture_fts_deadline(monkeypatch, [100.0])
    monkeypatch.setattr(
        lcm_tools,
        "_retrieval_candidate_session_ids",
        lambda _engine, _excluded, *, deadline=None: ([], True),
    )
    payload = json.loads(
        lcm_tools.lcm_recall(
            {
                "query": "timed out scope",
                "include": "all",
                "limit": 5,
                "exclude_session_ids": ["session-zz"],
            },
            engine=recall_engine,
        )
    )

    assert captured["fts_deadline"] == 108.0
    assert payload["provenance"]["coverage"]["summary"] == "none"


@pytest.mark.parametrize(
    ("embeddings_enabled", "provider_name", "model_name"),
    [
        (False, "voyage", "voyage-4-large"),
        (True, "", ""),
    ],
)
def test_fts_fallback_keeps_full_recall_budget_without_semantic_route(
    recall_engine,
    monkeypatch,
    embeddings_enabled,
    provider_name,
    model_name,
):
    recall_engine._config.recall_query_timeout_s = 8.0
    recall_engine._config.embeddings_enabled = embeddings_enabled
    recall_engine._config.embedding_provider = provider_name
    recall_engine._config.embedding_model = model_name

    clock = [100.0]
    captured: dict[str, float] = {}

    def fts_arm(_engine, _query, *, candidate_limit, deadline, excluded_session_ids):
        del candidate_limit
        captured["fts_deadline"] = deadline
        return [], None

    monkeypatch.setattr(lcm_tools.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(lcm_tools, "resolve_provider", lambda _config: None)
    monkeypatch.setattr(lcm_tools, "_lcm_recall_fts_arm", fts_arm)

    json.loads(
        lcm_tools.lcm_recall(
            {"query": "fts fallback budget", "include": "all", "limit": 5},
            engine=recall_engine,
        )
    )

    assert captured["fts_deadline"] == 108.0


def test_fts_keeps_full_budget_when_requested_vector_corpus_is_unbackfilled(
    recall_engine,
    monkeypatch,
):
    """Configured embeddings without requested vectors are still an FTS-only route."""
    recall_engine._config.recall_query_timeout_s = 8.0
    recall_engine._store.append(CURRENT, {"role": "user", "content": "a message without a vector"})

    clock = [100.0]
    captured: dict[str, float] = {}

    def fts_arm(_engine, _query, *, candidate_limit, deadline, excluded_session_ids):
        del candidate_limit
        captured["fts_deadline"] = deadline
        return [], None

    monkeypatch.setattr(lcm_tools.time, "monotonic", lambda: clock[0])
    _freeze_vector_store_clock(monkeypatch, clock)
    monkeypatch.setattr(lcm_tools, "resolve_provider", lambda _config: MockProvider())
    monkeypatch.setattr(lcm_tools, "_lcm_recall_fts_arm", fts_arm)

    payload = json.loads(
        lcm_tools.lcm_recall(
            {"query": "fts fallback budget", "include": "verbatim", "limit": 5},
            engine=recall_engine,
        )
    )

    assert captured["fts_deadline"] == 108.0
    assert payload["provenance"]["coverage"]["chunk"] == "none"


def _capture_fts_deadline(monkeypatch, clock):
    """Freeze both clocks, stub the FTS arm, and report the deadline it was given."""
    captured: dict[str, float] = {}

    def fts_arm(_engine, _query, *, candidate_limit, deadline, excluded_session_ids):
        del candidate_limit
        captured["fts_deadline"] = deadline
        return [], None

    monkeypatch.setattr(lcm_tools.time, "monotonic", lambda: clock[0])
    _freeze_vector_store_clock(monkeypatch, clock)
    monkeypatch.setattr(lcm_tools, "resolve_provider", lambda _config: MockProvider())
    monkeypatch.setattr(lcm_tools, "_lcm_recall_fts_arm", fts_arm)
    return captured


def test_orphaned_summary_vectors_do_not_cap_the_fts_arm(recall_engine, monkeypatch):
    """A vector whose ``summary_nodes`` row is gone is not a semantic route.

    ``LCMEngine._purge_embeddings_for_nodes`` swallows purge failures ON PURPOSE
    (engine.py:4116-4136 -- "the summary_nodes join still keeps orphaned vectors
    out of ranking"), so deleted-node + surviving-vector is a supported state.
    The real summary scan inner-joins ``summary_nodes``
    (vector_store.py:1414/1892), so the orphan scores nothing. Capping FTS to 25%
    on its account would leave the request with NO arm that can return anything:
    a recoverable slow-FTS run turned into an empty one.

    The live-node control is
    ``test_provider_alias_uses_existing_vector_corpus_for_fts_fairness``, which
    pins the same corpus at the capped 102.0 deadline.
    """
    recall_engine._config.recall_query_timeout_s = 8.0
    node = _add_summary(
        recall_engine,
        "summary behind an orphaned vector",
        session_id="session-a",
        created_at=1.0,
    )
    _seed_summary_vectors(recall_engine, [(node, [1.0, 0.0])])
    # The deletion path engine.py takes on session reset, WITHOUT the
    # best-effort embedding purge -- i.e. the purge that was allowed to fail.
    assert recall_engine._dag.delete_session_nodes("session-a") == 1

    captured = _capture_fts_deadline(monkeypatch, [100.0])
    payload = json.loads(
        lcm_tools.lcm_recall(
            {"query": "orphaned summary corpus", "include": "all", "limit": 5},
            engine=recall_engine,
        )
    )

    # Full 8s budget, not the 25% cap (102.0).
    assert captured["fts_deadline"] == 108.0
    # ...and the semantic arm really did produce nothing, which is exactly why
    # the cap would have been unrecoverable rather than merely conservative.
    # Nothing is left to search, which is no fault (#3430).
    assert payload["provenance"]["coverage"]["summary"] == "full"
    assert payload["hits"] == []


def test_orphaned_chunk_vectors_do_not_cap_the_fts_arm(recall_engine, monkeypatch):
    """Same fence on the chunk arm: its scan inner-joins ``messages``.

    ``MessageStore.delete_session_messages`` (store.py:554-563) drops rows
    without touching ``lcm_chunk_meta``, so chunk vectors outlive their source
    message. The bounded and full-corpus chunk scans both require the message row
    (vector_store.py:1839/2647), so those vectors cannot answer either.
    """
    recall_engine._config.recall_query_timeout_s = 8.0
    store_id = recall_engine._store.append(
        CURRENT, {"role": "user", "content": "kanban dashboard sprint chunk"}
    )
    _seed_chunk_vectors(recall_engine, [(store_id, 0, 0, 20, [1.0, 0.0])])
    assert recall_engine._store.delete_session_messages(CURRENT) == 1

    captured = _capture_fts_deadline(monkeypatch, [100.0])
    payload = json.loads(
        lcm_tools.lcm_recall(
            {"query": "orphaned chunk corpus", "include": "verbatim", "limit": 5},
            engine=recall_engine,
        )
    )

    assert captured["fts_deadline"] == 108.0
    # Nothing is left to search, which is no fault (#3430).
    assert payload["provenance"]["coverage"]["chunk"] == "full"
    assert payload["hits"] == []


def test_suppressed_summary_corpus_does_not_cap_the_fts_arm(recall_engine, monkeypatch):
    """Suppression is the scan's other liveness filter, so the preflight honors it.

    ``vector_store.py:1395-1396`` (and 1713/1872) drop suppressed nodes from every
    summary scan when the column exists. A corpus whose only vectors sit on
    suppressed nodes therefore returns nothing, so it must not shorten FTS either.
    """
    recall_engine._config.recall_query_timeout_s = 8.0
    node = _add_summary(
        recall_engine,
        "suppressed summary with a live vector",
        session_id="session-a",
        created_at=1.0,
    )
    _seed_summary_vectors(recall_engine, [(node, [1.0, 0.0])])
    conn = recall_engine._dag.connection
    conn.execute("ALTER TABLE summary_nodes ADD COLUMN suppressed_at TEXT")
    conn.execute(
        "UPDATE summary_nodes SET suppressed_at = '2026-08-20' WHERE node_id = ?",
        (node,),
    )
    conn.commit()

    captured = _capture_fts_deadline(monkeypatch, [100.0])
    payload = json.loads(
        lcm_tools.lcm_recall(
            {"query": "suppressed summary corpus", "include": "all", "limit": 5},
            engine=recall_engine,
        )
    )

    assert captured["fts_deadline"] == 108.0
    # Nothing is left to search, which is no fault (#3430).
    assert payload["provenance"]["coverage"]["summary"] == "full"
    assert payload["hits"] == []


def test_bounded_chunk_coverage_surfaces_as_degraded(recall_engine, monkeypatch):
    """SCAN-1: a chunk arm capped by recall_scan_max_rows reports a
    degraded_reasons entry naming the arm + scanned/total, instead of silently
    truncating."""
    recall_engine._config.recall_scan_max_rows = 1
    ids = []
    for i in range(3):
        sid = recall_engine._store.append(
            CURRENT, {"role": "user", "content": f"kanban dashboard sprint chunk {i}"}
        )
        ids.append(sid)
    _seed_chunk_vectors(
        recall_engine,
        [(sid, 0, 0, 20, [1.0, 0.0]) for sid in ids],
    )

    payload = _recall(recall_engine, monkeypatch, include="verbatim", limit=10)

    assert payload["provenance"]["coverage"].get("chunk") == "bounded"
    assert payload["degraded"] is True
    assert "chunk arm coverage bounded" in payload["degraded_reason"]
    assert "of 3 vectors" in payload["degraded_reason"]


def test_recall_scan_batches_the_whole_corpus_and_reaches_the_oldest(
    recall_engine, monkeypatch
):
    """F31 §2: recall_scan_rows is a BATCH SIZE, not a recency window.

    The gold vector is the OLDEST message in a corpus more than 2x the batch
    size — exactly the shape that collapsed all-gold recall to 0.000 when the
    scan only scored the most-recent rows.
    """
    recall_engine._config.recall_scan_rows = 2  # batch size; corpus is 7 vectors
    seeded = []
    # The gold message is appended FIRST, so every later filler is more recent:
    # under the old recency window it aged straight out of the scan.
    gold = recall_engine._store.append(
        CURRENT, {"role": "user", "content": "kanban dashboard sprint gold"}
    )
    seeded.append((gold, [1.0, 0.0]))
    for i in range(6):
        sid = recall_engine._store.append(
            CURRENT, {"role": "user", "content": f"unrelated filler note {i}"}
        )
        seeded.append((sid, [0.0, 1.0]))
    _seed_chunk_vectors(
        recall_engine,
        [(sid, 0, 0, 20, vector) for sid, vector in seeded],
    )

    payload = _recall(recall_engine, monkeypatch, include="verbatim", limit=1)

    assert payload["provenance"]["coverage"].get("chunk") == "full"
    assert [hit["store_id"] for hit in payload["hits"]] == [gold]


def test_a_cut_vector_scan_still_delivers_its_hits(recall_engine, monkeypatch):
    """The scan is cut by the clock and looking up the messages is slow, as beside a busy thread (#2748)."""
    recall_engine._config.recall_query_timeout_s = 3.0
    ids = [
        recall_engine._store.append(CURRENT, {"role": "user", "content": f"unrelated note {i}"})
        for i in range(60)
    ]
    _seed_chunk_vectors(recall_engine, [(sid, 0, 0, 10, [1.0, i / 1000]) for i, sid in enumerate(reversed(ids))])
    monkeypatch.setattr(vector_store_module, "_reading_plan", lambda *_args: (8, 1))  # One vector per piece.
    read, hydrate = VectorStore._read_piece, lcm_tools.hydrate_chunk_hits

    def slow_read(numpy, conn, head, *args):
        time.sleep(0.1 if head == "v.rowid" else 0.0)
        return read(numpy, conn, head, *args)

    def slow_hydrate(*args, **kwargs):
        time.sleep(0.35)
        return hydrate(*args, **kwargs)

    monkeypatch.setattr(VectorStore, "_read_piece", staticmethod(slow_read))
    monkeypatch.setattr(lcm_tools, "hydrate_chunk_hits", slow_hydrate)

    payload = _recall(recall_engine, monkeypatch, include="verbatim", limit=3, query="kanban")

    assert payload["provenance"]["coverage"]["chunk"] == "bounded"
    assert len(payload["hits"]) == 3


def test_recall_scan_reports_no_degraded_reason_by_default(recall_engine, monkeypatch):
    """Default config has no cap and no latency budget, so nothing truncates."""
    assert recall_engine._config.recall_scan_max_rows == 0
    assert recall_engine._config.recall_scan_budget_s == 0.0
    recall_engine._config.recall_scan_rows = 1  # one vector per batch
    ids = [
        recall_engine._store.append(
            CURRENT, {"role": "user", "content": f"kanban dashboard sprint chunk {i}"}
        )
        for i in range(5)
    ]
    _seed_chunk_vectors(
        recall_engine,
        [(sid, 0, 0, 20, [1.0, 0.0]) for sid in ids],
    )

    payload = _recall(recall_engine, monkeypatch, include="verbatim", limit=10)

    assert payload["provenance"]["coverage"].get("chunk") == "full"
    assert "degraded_reason" not in payload
    assert {hit["store_id"] for hit in payload["hits"]} == set(ids)


def test_two_stage_full_approx_coverage_surfaces_as_approximate(recall_engine, monkeypatch):
    """FIX 2: a two-stage (binary prescreen) summary arm reaches the whole corpus
    but ranks approximately, so it reports coverage='full_approx' and discloses
    the approximate prescreen in degraded_reason (like 'bounded' is disclosed),
    rather than passing as an exact 'full'."""
    recall_engine._config.embedding_binary_prescreen = True
    node = _add_summary(
        recall_engine, "kanban board dashboard sprint plan",
        session_id="session-a", created_at=10.0,
    )
    _seed_summary_vectors(recall_engine, [(node, [1.0, 0.0])])

    payload = _recall(recall_engine, monkeypatch, include="summaries", limit=5)

    assert payload["provenance"]["coverage"].get("summary") == "full_approx"
    assert payload["degraded"] is True
    assert "summary arm coverage full_approx" in payload["degraded_reason"]
    assert "approximate" in payload["degraded_reason"]
    # The corpus was still reached: the hit is returned, not dropped.
    assert node in {hit["node_id"] for hit in payload["hits"]}


def test_pooled_vector_store_survives_across_recall_calls(recall_engine, monkeypatch):
    """F2-matrix-cache-never-persists: back-to-back recalls reuse ONE pooled
    VectorStore whose matrix cache survives, instead of building+closing a fresh
    store (and clearing the cache) every call."""
    import hermes_lcm.retrieval_core as rc

    rc._reset_vector_store_pool()
    recall_engine._config.recall_scan_budget_s = 60.0  # The scan that keeps its matrix (#2748).
    try:
        node = _add_summary(recall_engine, "kanban pooled cache", session_id="session-a", created_at=5.0)
        _seed_summary_vectors(recall_engine, [(node, [1.0, 0.0])])

        _recall(recall_engine, monkeypatch, include="summaries", limit=5)
        key = (str(recall_engine._store.db_path), 25_000)
        assert key in rc._vector_store_pool
        pooled = rc._vector_store_pool[key]["store"]
        # The pooled store's matrix cache is populated (survived the call).
        assert pooled._matrix_cache

        _recall(recall_engine, monkeypatch, include="summaries", limit=5)
        # Same instance reused, not rebuilt.
        assert rc._vector_store_pool[key]["store"] is pooled
    finally:
        rc._reset_vector_store_pool()


def test_matrix_cache_is_bounded_lru_not_cleared_on_miss():
    """sprint-opt-6: distinct candidate sets coexist in a bounded LRU rather than
    each miss clearing the whole cache."""
    import numpy as np

    import tempfile
    from hermes_lcm.config import LCMConfig as _Cfg

    with tempfile.TemporaryDirectory() as d:
        vs = VectorStore(f"{d}/m.db", config=_Cfg(database_path=f"{d}/m.db", embeddings_enabled=True))
        try:
            vs.register_profile("mock-model", "mock", 2)
            identity = vs.capture_identity("mock-model", provider="mock")
            # Load several distinct candidate sets; all must remain cached (bounded).
            for i in range(3):
                vs._numpy_rows(np, identity.identity_hash, 2, [str(i)])
            assert len(vs._matrix_cache) == 3  # no clear-on-miss; all coexist
            # A fourth distinct set past the cap evicts the oldest, never all.
            for i in range(3, vs._MATRIX_CACHE_MAX_ENTRIES + 2):
                vs._numpy_rows(np, identity.identity_hash, 2, [str(i)])
            assert len(vs._matrix_cache) == vs._MATRIX_CACHE_MAX_ENTRIES
        finally:
            vs.close()


def test_json_doctor_surfaces_background_integrity_flag(recall_engine):
    """F1-json-doctor-background-flag-untested: the JSON lcm_doctor MCP tool (not
    just the text path) surfaces a pre-recorded background FTS-corruption flag."""
    from hermes_lcm.db_bootstrap import _record_integrity_failed
    from hermes_lcm.store import build_message_fts_spec

    # lcm_doctor reaches beyond the recall fixture's attribute set; supply the
    # few unguarded ones it touches (context-pressure short-circuits at 0).
    recall_engine.context_length = 0
    recall_engine.last_prompt_tokens = 0
    recall_engine.get_runtime_identity = lambda: {}

    conn = recall_engine._store.connection
    spec = build_message_fts_spec()
    _record_integrity_failed(conn, spec, detail="messages_fts malformed (background scan)")
    conn.commit()

    payload = json.loads(lcm_tools.lcm_doctor({}, engine=recall_engine))
    checks = {c["check"]: c for c in payload["checks"]}

    flag_check = checks.get("messages_fts_integrity_background_flag")
    assert flag_check is not None
    assert flag_check["status"] == "fail"
    assert "background integrity scan flagged" in flag_check["detail"]["guidance"]


def test_rrf_fuse_collapses_repeated_identity_within_arm():
    """RRF-1: a message chunked into several pieces must contribute ONE term per
    arm at its best rank, not one per chunk occurrence."""
    from hermes_lcm.retrieval_core import rrf_fuse

    # Arm 0 (chunk): message A appears 3x (ranks 2,3,4); message B once (rank 1).
    chunk_arm = [
        {"store_id": "B"},
        {"store_id": "A"},
        {"store_id": "A"},
        {"store_id": "A"},
    ]
    fused = rrf_fuse([chunk_arm], k=60)
    by_id = {entry["hit"]["store_id"]: entry for entry in fused}
    # A is collapsed to its best (first) rank 2 and counted once; B's genuine
    # rank-1 hit therefore out-scores it instead of losing to a 3x double-count.
    assert by_id["A"]["ranks"] == {0: 2}
    assert by_id["B"]["ranks"] == {0: 1}
    assert by_id["B"]["rrf_score"] > by_id["A"]["rrf_score"]
    assert fused[0]["hit"]["store_id"] == "B"


def test_rrf_fuse_default_weights_are_byte_identical_to_unweighted():
    """B2: passing explicit 1.0 weights must reproduce unweighted RRF bit-for-bit
    so lcm_grep's hybrid (which keeps 1.0 weights) is unchanged."""
    from hermes_lcm.retrieval_core import rrf_fuse

    fts_arm = [{"store_id": "A"}, {"store_id": "B"}]
    vec_arm = [{"store_id": "B"}, {"store_id": "C"}]
    arms = [fts_arm, vec_arm]

    unweighted = rrf_fuse(arms, k=60)
    weighted_ones = rrf_fuse(arms, k=60, weights=[1.0, 1.0])
    # A missing/short weights list falls back to 1.0 for every unspecified arm.
    weighted_short = rrf_fuse(arms, k=60, weights=[])

    def _scores(fused):
        return [(e["hit"].get("store_id"), e["rrf_score"], tuple(sorted(e["ranks"].items()))) for e in fused]

    assert _scores(weighted_ones) == _scores(unweighted)
    assert _scores(weighted_short) == _scores(unweighted)


def test_rrf_weights_rank_vector_best_first_on_weak_fts_corpus():
    """B2: on a strong-vector/weak-FTS shape, naive equal-weight RRF ranks a
    noise identity (that the weak FTS arm loves) above the vector-best one; the
    (0.5, 1, 1) arm weights restore the vector-best identity to the top --
    mirroring the −21 R@5 LongMemEval regression. k is shrunk so short arms
    spread rank terms far enough to exercise the flip cleanly."""
    from hermes_lcm.retrieval_core import rrf_fuse

    # Arm order is fts(0), summary(1), chunk(2) -- as lcm_recall builds it.
    # Noise N: FTS rank 1 (weak arm loves it) but only rank 5 in each vector arm.
    # Vector-best V: rank 1 in both vector arms, absent from FTS.
    fts_arm = [{"store_id": "N"}, {"store_id": "x1"}, {"store_id": "x2"}, {"store_id": "x3"}, {"store_id": "x4"}]
    summary_arm = [{"store_id": "V"}, {"store_id": "y1"}, {"store_id": "y2"}, {"store_id": "y3"}, {"store_id": "N"}]
    chunk_arm = [{"store_id": "V"}, {"store_id": "z1"}, {"store_id": "z2"}, {"store_id": "z3"}, {"store_id": "N"}]
    arms = [fts_arm, summary_arm, chunk_arm]

    naive = rrf_fuse(arms, k=10)
    assert naive[0]["hit"]["store_id"] == "N"  # equal weights get it wrong

    weighted = rrf_fuse(arms, k=10, weights=[0.5, 1.0, 1.0])
    assert weighted[0]["hit"]["store_id"] == "V"  # down-weighting FTS fixes it


def test_parse_arm_weights_rejects_negative_keeps_default(monkeypatch, caplog):
    """FIX-1: a negative env weight is invalid (it would invert RRF
    rank-monotonicity) -- the arm keeps its default and a warning is logged."""
    import logging as _logging

    monkeypatch.setenv("LCM_RECALL_ARM_WEIGHTS", "fts=-0.5,summary=1.0,chunk=0")
    with caplog.at_level(_logging.WARNING, logger="hermes_lcm.config"):
        cfg = LCMConfig.from_env()
    # fts falls back to its 0.5 default (negative dropped); chunk=0 is legal.
    assert cfg.recall_arm_weights == {"fts": 0.5, "summary": 1.0, "chunk": 0.0}
    assert any("negative weight" in rec.getMessage() for rec in caplog.records)


def test_rrf_fuse_clamps_negative_weight_no_inversion():
    """FIX-1: a negative arm weight in rrf_fuse is clamped to 0.0 (the arm drops
    out) rather than making a rank-1 hit score negative and inverting order."""
    from hermes_lcm.retrieval_core import rrf_fuse

    arm0 = [{"store_id": "A"}, {"store_id": "B"}]
    arm1 = [{"store_id": "C"}]
    # arm0 negative -> contributes 0; arm1 (weight 1.0) alone decides ordering.
    fused = rrf_fuse([arm0, arm1], k=60, weights=[-3.0, 1.0])
    by_id = {e["hit"]["store_id"]: e for e in fused}
    assert by_id["A"]["rrf_score"] == 0.0  # negative arm contributes nothing
    assert by_id["B"]["rrf_score"] == 0.0
    assert by_id["C"]["rrf_score"] > 0.0
    assert fused[0]["hit"]["store_id"] == "C"  # no negative-score inversion


def test_chunk_dedupe_keeps_best_ranked_span(recall_engine, monkeypatch):
    """F1-chunk-dedupe-wrong-span: when one message has several chunks, the merged
    hit keeps the BEST-ranked chunk's span, not the worst (last) one."""
    content = "kanban dashboard sprint verbatim detail tail segment here"
    store_id = recall_engine._store.append(CURRENT, {"role": "user", "content": content})
    # Chunk 0 (char 0-24) is the strong cosine-1.0 match; chunk 1 (char 33-57) is
    # a weak near-orthogonal match that must NOT overwrite the strong span.
    _seed_chunk_vectors(
        recall_engine,
        [
            (store_id, 0, 0, 24, [1.0, 0.0]),
            (store_id, 1, 33, 57, [0.05, 0.998]),
        ],
    )

    payload = _recall(recall_engine, monkeypatch, include="verbatim", limit=10)

    excerpt_hits = [h for h in payload["hits"] if h.get("store_id") == store_id]
    assert len(excerpt_hits) == 1
    hit = excerpt_hits[0]
    assert hit["chunk_span"]["char_start"] == 0 and hit["chunk_span"]["char_end"] == 24
    assert "content_offset=0" in hit["expand_hint"]


def test_chunk_fts_merge_snippet_and_offset_are_consistent(recall_engine, monkeypatch):
    """DEDUPE-1: the merged hit's snippet and content_offset describe the SAME
    span (both from the better-ranked chunk arm), never an FTS snippet glued to a
    chunk offset."""
    content = "prologue text then kanban dashboard sprint match zone trailing"
    match_start = content.index("kanban")
    match_end = match_start + len("kanban dashboard sprint match")
    store_id = recall_engine._store.append(CURRENT, {"role": "user", "content": content})
    _seed_chunk_vectors(recall_engine, [(store_id, 0, match_start, match_end, [1.0, 0.0])])

    payload = _recall(recall_engine, monkeypatch, include="verbatim", limit=10)

    hit = next(h for h in payload["hits"] if h.get("store_id") == store_id)
    assert set(hit["arms"]) == {"fts", "chunk"}
    # Snippet and expand offset both come from the chunk arm -> consistent.
    assert hit["snippet"] == content[match_start:match_end]
    assert f"content_offset={match_start}" in hit["expand_hint"]
    assert hit["chunk_span"]["char_start"] == match_start


def test_rerank_does_not_splice_voyage_score_onto_rrf_scale(recall_engine, monkeypatch):
    """RERANK-1: rerank only permutes the window; the reported score stays on the
    RRF scale rather than being replaced by the ~0-1 voyage relevance score."""
    recall_engine._config.rerank_enabled = True
    a = _add_summary(recall_engine, "kanban alpha", session_id="session-a", created_at=5.0)
    b = _add_summary(recall_engine, "kanban beta", session_id="session-b", created_at=5.0)
    _seed_summary_vectors(recall_engine, [(a, [1.0, 0.0]), (b, [0.95, 0.312])], provider="voyage")

    class RerankProvider(MockProvider):
        provider_id = "voyage"

        def rerank(self, query, documents, *, top_k=None, timeout, model="rerank-2.5-lite"):
            # Voyage-shaped scores in the 0..1 range, descending.
            return sorted(
                ((i, 0.9 - 0.1 * i) for i in range(len(documents))), key=lambda item: -item[1]
            )

    payload = _recall(
        recall_engine, monkeypatch, provider=RerankProvider(), include="summaries", scope_bias=0.0, limit=5
    )
    assert payload["provenance"]["rerank"] == "applied"
    # Had the 0.9 voyage score been spliced onto the RRF scale it would dwarf the
    # ~0.016 RRF score; the reported score must stay RRF-scaled.
    assert all(hit["score"] < 0.1 for hit in payload["hits"])


# -- Reference-strict delivery (FINDING-F35) ----------------------------------
#
# The #168 sanitization fix woke the summary arm's internal FTS queries, so
# uncitable kind:"summary" hits started reaching consumers that validate every
# evidence reference and fail CLOSED on an unreferenced card. These cases pin
# the invariant: no hit lacking a validated (store_id, char_start, char_end)
# source span is delivered, an omitted hit is backfilled by the next-ranked
# citable one, and the omission count is surfaced rather than silent.


def _stub_row_text(store_id):
    return f"row-{store_id} verbatim body text"


class _StubStore:
    """Minimal store for the selection unit tests; counts batched reads."""

    def __init__(self, store_ids):
        self._rows = {
            store_id: {"content": _stub_row_text(store_id)} for store_id in store_ids
        }
        self.batch_calls = []

    def get_batch(self, store_ids):
        self.batch_calls.append(list(store_ids))
        return {sid: self._rows[sid] for sid in store_ids if sid in self._rows}

    def drop(self, store_id):
        """Delete a row, as supported cleanup does mid-request."""
        self._rows.pop(store_id, None)


def _stub_engine(store_ids):
    return SimpleNamespace(_store=_StubStore(store_ids))


def _message_entry(
    store_id, *, session_id="session-a", chunk_span=None, citable=True, snippet=None
):
    """A ranked candidate.

    ``citable=False`` omits the offset a hit needs to be cited without hydration
    (the shape a pure-FTS hit has). ``snippet`` overrides the excerpt so a
    candidate can be citable-SHAPED yet fail verification against its row -- the
    case that forces the walk to keep reading.
    """
    hit = {
        "kind": "message_excerpt",
        "store_id": store_id,
        "session_id": session_id,
    }
    if citable:
        hit["content_offset"] = 0
        hit["snippet"] = _stub_row_text(store_id) if snippet is None else snippet
    if chunk_span is not None:
        hit["chunk_span"] = chunk_span
    return {"hit": hit}


def _summary_entry(node_id, *, session_id="session-s", store_id=None):
    hit = {"kind": "summary", "node_id": node_id, "session_id": session_id}
    if store_id is not None:
        hit["store_id"] = store_id
    return {"hit": hit}


def test_reference_strict_backfills_past_every_uncitable_candidate_shape():
    """The three uncitable shapes lose their slot to the next citable hit.

    Candidates 1 and 4 are uncitable summaries (the second carries the #164a
    ``store_id``, which names lineage rather than a citation); candidate 6 is a
    message that reached a post-hydration slot with no chunk span of its own.
    All three are skipped and the selection continues down the ranking, so the
    delivered count still reaches ``limit``.
    """
    span = {"char_start": 0, "char_end": 40}
    ordered = [
        _summary_entry(901),
        _message_entry(1, chunk_span=span),
        _message_entry(2, chunk_span=span),
        _summary_entry(902, store_id=7),
        _message_entry(3, chunk_span=span),
        _message_entry(4, citable=False),  # no offset, and slot 3 is past expanded_limit=2
        _message_entry(5, chunk_span=span),
        _message_entry(6, chunk_span=span),
    ]

    selected, dropped, unreferenced = lcm_tools._lcm_recall_citable_entries(
        ordered,
        limit=5,
        per_session_limit=5,
        expanded_limit=2,
        engine=_stub_engine(range(1, 10)),
    )

    assert [entry["hit"]["store_id"] for entry in selected] == [1, 2, 3, 5, 6]
    assert len(selected) == 5
    assert unreferenced == 3
    assert dropped == 0


def test_reference_strict_admits_an_unspanned_message_inside_the_hydration_budget():
    """Slot position decides: a chunk-span-less message is citable while the
    hydration budget still covers it (it will carry content_offset), and only
    becomes uncitable once it falls past that budget."""
    ordered = [_message_entry(index, citable=False) for index in range(1, 5)]

    selected, _dropped, unreferenced = lcm_tools._lcm_recall_citable_entries(
        ordered,
        limit=4,
        per_session_limit=5,
        expanded_limit=2,
        engine=_stub_engine(range(1, 5)),
    )

    assert [entry["hit"]["store_id"] for entry in selected] == [1, 2]
    assert unreferenced == 2


def test_reference_strict_skips_uncitable_before_it_consumes_session_quota():
    """An undelivered hit must not spend the per-session density budget it was
    never going to occupy."""
    ordered = [_summary_entry(900 + index, session_id="session-a") for index in range(3)]
    ordered += [_message_entry(index, session_id="session-a") for index in range(1, 6)]

    selected, dropped, unreferenced = lcm_tools._lcm_recall_citable_entries(
        ordered,
        limit=5,
        per_session_limit=5,
        expanded_limit=8,
        engine=_stub_engine(range(1, 6)),
    )

    assert [entry["hit"]["store_id"] for entry in selected] == [1, 2, 3, 4, 5]
    assert unreferenced == 3
    assert dropped == 0


def _only_vector_arms(monkeypatch):
    """Silence the FTS arm so summary-arm and chunk-arm ranks interleave.

    Seeded messages match the query lexically too, and that extra arm lifts them
    clear above the summary hits — which would leave the uncitable candidates
    below the cut and never exercise the backfill.
    """
    monkeypatch.setattr(lcm_tools, "_lcm_recall_fts_arm", lambda *_a, **_k: ([], None))


def _seed_citable_messages(engine, count, *, sessions=("session-a", "session-b")):
    """Seed messages that the chunk arm can retrieve with a verbatim span."""
    match = "kanban dashboard sprint"
    store_ids = []
    for index in range(count):
        content = f"{match} evidence body {index} " + "filler " * 20
        store_id = engine._store.append(
            sessions[index % len(sessions)],
            {"role": "user", "content": content},
            source="chat",
        )
        store_ids.append(store_id)
        _seed_chunk_vectors(engine, [(store_id, 0, 0, len(content), [1.0, 0.0])])
    return store_ids


def test_reference_strict_delivers_only_citable_hits_and_reports_the_omissions(
    recall_engine, monkeypatch
):
    """End-to-end: a mixed hit set delivers messages only, backfilled to LIMIT,
    with the uncitable summaries counted in provenance meta."""
    _only_vector_arms(monkeypatch)
    store_ids = _seed_citable_messages(recall_engine, 10)
    node_ids = [
        _add_summary(
            recall_engine,
            f"kanban dashboard sprint rollup {index}",
            session_id="session-s",
            created_at=10.0,
            latest_at=time.time(),
        )
        for index in range(3)
    ]
    _patch_summary_arm(
        monkeypatch,
        [_summary_hit(recall_engine, node_id) for node_id in node_ids],
    )

    payload = _recall(
        recall_engine,
        monkeypatch,
        detail="answer_ready",
        scope_bias=0.0,
        limit=6,
    )

    hits = payload["hits"]
    assert len(hits) == 6, "omitted summaries must be backfilled, not lost"
    assert {hit["kind"] for hit in hits} == {"message_excerpt"}
    assert all(hit["store_id"] in store_ids for hit in hits)
    # Every delivered hit PUBLISHES the span its text occupies, so a consumer
    # never has to guess an offset.
    assert all(
        isinstance(hit.get("content_offset"), int)
        and hit.get("content_returned_chars")
        for hit in hits
    )
    policy = payload["provenance"]["answer_ready"]
    assert policy["reference_strict"] is True
    assert policy["unreferenced_dropped_count"] == len(node_ids)
    assert policy["unreferenced_omitted_count"] == 0


def test_reference_strict_drops_the_164a_message_sourced_summary_too(
    recall_engine, monkeypatch
):
    """#164a populated store_id from ``source_ids[0]``. A leaf node's source_ids
    lists EVERY message it summarizes and its text is generated prose, so that
    store_id is lineage, not a citation — the hit stays undelivered."""
    _only_vector_arms(monkeypatch)
    store_ids = _seed_citable_messages(recall_engine, 4)
    node = _add_summary(
        recall_engine,
        "kanban dashboard sprint rollup",
        session_id="session-s",
        created_at=10.0,
        latest_at=time.time(),
        source_ids=store_ids,
    )
    summary_hit = _summary_hit(recall_engine, node)
    summary_hit["store_id"] = store_ids[0]
    _patch_summary_arm(monkeypatch, [summary_hit])

    payload = _recall(
        recall_engine,
        monkeypatch,
        detail="answer_ready",
        scope_bias=0.0,
        limit=4,
    )

    assert all(hit["kind"] == "message_excerpt" for hit in payload["hits"])
    assert payload["provenance"]["answer_ready"]["unreferenced_dropped_count"] == 1


def test_reference_strict_include_summaries_returns_nothing_rather_than_uncitable(
    recall_engine, monkeypatch
):
    """include='summaries' with the citation-bearing detail asks for citable
    delivery of non-citable material. The honest answer is an empty result plus
    the omission count — not a carve-out that reinstates the defect."""
    node_ids = [
        _add_summary(
            recall_engine,
            f"kanban dashboard sprint rollup {index}",
            session_id=f"session-{index}",
            created_at=10.0,
        )
        for index in range(3)
    ]
    _patch_summary_arm(
        monkeypatch,
        [_summary_hit(recall_engine, node_id) for node_id in node_ids],
    )

    payload = _recall(
        recall_engine,
        monkeypatch,
        include="summaries",
        detail="answer_ready",
        scope_bias=0.0,
        limit=5,
    )

    assert payload["hits"] == []
    assert payload["total_results"] == 0
    assert payload["provenance"]["answer_ready"]["unreferenced_dropped_count"] == 3


def test_reference_strict_leaves_the_snippets_default_untouched(
    recall_engine, monkeypatch
):
    """The default detail makes no source-span claim and carries no hydration,
    so strictness must not cost it evidence."""
    node = _add_summary(
        recall_engine,
        "kanban dashboard sprint rollup",
        session_id="session-a",
        created_at=10.0,
    )
    _seed_summary_vectors(recall_engine, [(node, [1.0, 0.0])])

    payload = _recall(recall_engine, monkeypatch, include="summaries", limit=5)

    assert [hit["node_id"] for hit in payload["hits"]] == [node]
    assert "answer_ready" not in payload["provenance"]


def test_reference_strict_disabled_never_enters_the_new_delivery_path(
    recall_engine, monkeypatch
):
    """Flag-off inertness: with the opt-out set, none of the reference-strict
    code runs and the response carries none of its provenance keys, so delivery
    is byte-identical to the pre-F35 path by construction."""
    _non_strict(recall_engine)
    _seed_citable_messages(recall_engine, 4)
    node_ids = [
        _add_summary(
            recall_engine,
            f"kanban dashboard sprint rollup {index}",
            session_id="session-s",
            created_at=10.0,
            latest_at=time.time(),
        )
        for index in range(2)
    ]
    _patch_summary_arm(
        monkeypatch,
        [_summary_hit(recall_engine, node_id) for node_id in node_ids],
    )

    def _forbidden(*_args, **_kwargs):
        raise AssertionError("reference-strict code ran on the disabled path")

    monkeypatch.setattr(lcm_tools, "_LcmRecallStrictSelector", _forbidden)
    monkeypatch.setattr(lcm_tools, "_lcm_recall_verified_span", _forbidden)

    payload = _recall(
        recall_engine,
        monkeypatch,
        detail="answer_ready",
        scope_bias=0.0,
        limit=6,
    )

    # The legacy path still delivers the (uncitable) summaries it always did.
    assert any(hit["kind"] == "summary" for hit in payload["hits"])
    policy = payload["provenance"]["answer_ready"]
    assert "reference_strict" not in policy
    assert "unreferenced_dropped_count" not in policy
    assert "unreferenced_omitted_count" not in policy
    assert "reference_policy" not in policy


# -- Cross-model review of PR #174 (four mandatory P2 findings) ---------------


def test_summary_only_session_still_yields_citable_evidence_in_strict_mode(
    recall_engine, monkeypatch
):
    """FINDING 1: strict mode must not amputate the summary arm.

    RRF keys a summary by node and a message by store_id, so dropping summary
    entries after fusion leaves message scores and order exactly as if the arm
    had never run. Here the gold session is reachable ONLY by summary
    similarity -- its messages share no query term and have no chunk vectors --
    so if the arm's influence were lost the session would contribute nothing.
    """
    store_ids = [
        recall_engine._store.append(
            "session-gold",
            {"role": "user", "content": f"the quarterly budget reconciliation note {index}"},
            source="chat",
        )
        for index in range(3)
    ]
    node = _add_summary(
        recall_engine,
        "kanban dashboard sprint rollup",
        session_id="session-gold",
        created_at=10.0,
        source_ids=store_ids,
    )
    _seed_summary_vectors(recall_engine, [(node, [1.0, 0.0])])

    payload = _recall(
        recall_engine,
        monkeypatch,
        detail="answer_ready",
        scope_bias=0.0,
        limit=5,
    )

    hits = payload["hits"]
    assert hits, "the summary-only session must still reach the caller"
    assert {hit["kind"] for hit in hits} == {"message_excerpt"}
    assert {hit["store_id"] for hit in hits} <= set(store_ids)
    # Real rows, cited truthfully -- not the node's generated prose.
    assert all(hit["session_id"] == "session-gold" for hit in hits)
    assert all(hit["content_offset"] == 0 for hit in hits)
    assert "kanban dashboard sprint rollup" not in json.dumps(hits)


def test_summary_nodes_come_back_as_non_evidence_leads(recall_engine, monkeypatch):
    """FINDING 1: adaptive retrieval's summary-lead path keeps working.

    ``_extract_search_leads`` walks the whole tool payload for locator handles,
    so surfacing the node ids in provenance restores the drill-down path that
    dropping summary hits would otherwise have closed -- without putting
    generated prose back into evidence.
    """
    node = _add_summary(
        recall_engine,
        "kanban dashboard sprint rollup",
        session_id="session-gold",
        created_at=10.0,
        source_ids=[
            recall_engine._store.append(
                "session-gold", {"role": "user", "content": "budget note"}, source="chat"
            )
        ],
    )
    _seed_summary_vectors(recall_engine, [(node, [1.0, 0.0])])

    payload = _recall(
        recall_engine, monkeypatch, detail="answer_ready", scope_bias=0.0, limit=5
    )

    leads = payload["provenance"]["answer_ready"]["summary_leads"]
    assert [lead["node_id"] for lead in leads] == [node]
    assert leads[0]["session_id"] == "session-gold"
    # A locator, never the summary text.
    assert "summary" not in leads[0]
    assert "snippet" not in leads[0]


def test_summary_leads_preserve_current_context_and_obey_response_limit(
    recall_engine, monkeypatch
):
    node_ids = []
    for index, session_id in enumerate((CURRENT, "session-a", "session-b")):
        source_id = recall_engine._store.append(
            session_id,
            {"role": "user", "content": f"budget note {index}"},
            source="chat",
        )
        node_ids.append(_add_summary(
            recall_engine,
            f"kanban dashboard sprint rollup {index}",
            session_id=session_id,
            created_at=float(index + 1),
            source_ids=[source_id],
        ))
    _seed_summary_vectors(
        recall_engine,
        [
            (node_ids[0], [1.0, 0.0]),
            (node_ids[1], [0.0, 1.0]),
            (node_ids[2], [0.0, 1.0]),
        ],
    )

    payload = _recall(
        recall_engine,
        monkeypatch,
        include="summaries",
        detail="answer_ready",
        scope_bias=0.0,
        limit=1,
    )

    leads = payload["provenance"]["answer_ready"]["summary_leads"]
    assert len(leads) == 1
    assert leads[0]["node_id"] == node_ids[0]
    assert leads[0]["from_current_session"] is True
    assert leads[0]["expand_hint"] == f"lcm_expand(node_id={node_ids[0]})"


def test_admitted_hit_publishes_the_true_chunk_offset_not_zero(
    recall_engine, monkeypatch
):
    """FINDING 2: a post-hydration hit must publish its real offset.

    ``__init__.py``'s ``_answer_ready_baseline`` substitutes ``content_offset``
    0 when the field is absent, which fabricates a reference for every excerpt
    that does not start at the beginning of its row.
    """
    match = "kanban dashboard sprint"
    content = "a" * 2_217 + match + "z" * 500
    store_id = recall_engine._store.append(
        "session-a", {"role": "user", "content": content}, source="chat"
    )
    _seed_chunk_vectors(
        recall_engine, [(store_id, 0, 2_217, len(content), [1.0, 0.0])]
    )
    # Push it past the hydration budget so it is admitted on its chunk span.
    filler = _seed_citable_messages(recall_engine, 9, sessions=("session-b", "session-c"))
    _only_vector_arms(monkeypatch)

    payload = _recall(
        recall_engine,
        monkeypatch,
        include="verbatim",
        detail="answer_ready",
        scope_bias=0.0,
        limit=25,
    )

    hit = next(h for h in payload["hits"] if h["store_id"] == store_id)
    assert "content" not in hit, "this case must exercise the un-hydrated path"
    assert hit["content_offset"] == 2_217
    assert hit["content_returned_chars"] == len(hit["snippet"])
    # The published span is where the text really is.
    start = hit["content_offset"]
    assert content[start:start + hit["content_returned_chars"]] == hit["snippet"]
    assert filler


def test_every_admitted_hit_publishes_a_public_offset(recall_engine, monkeypatch):
    """FINDING 2: no admitted hit may leave the offset for a consumer to guess."""
    _only_vector_arms(monkeypatch)
    _seed_citable_messages(recall_engine, 12)

    payload = _recall(
        recall_engine,
        monkeypatch,
        include="verbatim",
        detail="answer_ready",
        scope_bias=0.0,
        limit=12,
    )

    assert payload["hits"]
    for hit in payload["hits"]:
        assert isinstance(hit["content_offset"], int)
        assert hit["content_returned_chars"] > 0


def test_hydration_miss_refills_from_the_ranked_tail(recall_engine, monkeypatch):
    """FINDING 3: a row deleted between the reads must not underfill.

    Selection stops at ``limit``; if a selected row then vanishes, omitting it
    without drawing a replacement leaves the response short while citable
    candidates sit unexamined just below the cut.
    """
    _only_vector_arms(monkeypatch)
    _seed_citable_messages(recall_engine, 12)

    # Doom rows the run actually DELIVERS, so the refill is genuinely exercised
    # rather than the deletion landing on candidates below the cut.
    baseline = _recall(
        recall_engine,
        monkeypatch,
        include="verbatim",
        detail="answer_ready",
        scope_bias=0.0,
        limit=8,
    )
    assert len(baseline["hits"]) == 8
    doomed = {hit["store_id"] for hit in baseline["hits"][:2]}
    real_get_batch = recall_engine._store.get_batch

    def deleting_get_batch(ids):
        # Simulate delete_session_messages landing between the ranking read and
        # the hydration read: the rows are simply not there any more.
        return {
            key: value
            for key, value in real_get_batch(ids).items()
            if key not in doomed
        }

    monkeypatch.setattr(recall_engine._store, "get_batch", deleting_get_batch)

    payload = _recall(
        recall_engine,
        monkeypatch,
        include="verbatim",
        detail="answer_ready",
        scope_bias=0.0,
        limit=8,
    )

    assert len(payload["hits"]) == 8, "the count must survive a hydration miss"
    assert not (doomed & {hit["store_id"] for hit in payload["hits"]})
    assert payload["total_results"] == 8


def test_stale_chunk_span_never_becomes_a_strict_reference(
    recall_engine, monkeypatch
):
    """FINDING 4: a chunk index is not proof the row still says that.

    Cleanup can delete or rewrite the message after chunk hydration and before
    response shaping; without a check against the current row the stale hit
    would be delivered as reference-strict with a dangling span.
    """
    _only_vector_arms(monkeypatch)
    content = "kanban dashboard sprint " + "evidence " * 40
    store_id = recall_engine._store.append(
        "session-a", {"role": "user", "content": content}, source="chat"
    )
    _seed_chunk_vectors(recall_engine, [(store_id, 0, 0, len(content), [1.0, 0.0])])
    other = _seed_citable_messages(recall_engine, 9, sessions=("session-b", "session-c"))
    real_get_batch = recall_engine._store.get_batch

    def rewriting_get_batch(ids):
        rows = dict(real_get_batch(ids))
        if store_id in rows:
            # The row now holds different bytes than the chunk index recorded.
            rows[store_id] = {**rows[store_id], "content": "unrelated replacement"}
        return rows

    monkeypatch.setattr(recall_engine._store, "get_batch", rewriting_get_batch)

    payload = _recall(
        recall_engine,
        monkeypatch,
        include="verbatim",
        detail="answer_ready",
        scope_bias=0.0,
        limit=25,
    )

    delivered = {hit["store_id"] for hit in payload["hits"]}
    assert store_id not in delivered, "a stale span must not be delivered as strict"
    assert delivered <= set(other)
    for hit in payload["hits"]:
        assert isinstance(hit["content_offset"], int)


# -- Delta-2 review: verification folded INTO the selection walk --------------
#
# Findings 1, 2 and 4 all came from verification living AFTER admission as a
# separate refill pass: delta shaping could bypass the pass, a failed candidate
# had already spent its session quota, and each replacement paid its own read.
# Verifying before admitting removes all three by construction; finding 3 is the
# independent one -- fusion must keep every citable representation of a row.


def test_delta_mode_draws_replacements_from_the_ranked_tail(
    recall_engine, monkeypatch
):
    """FINDING 1: delta shaping must not silently return short.

    It discards entries whose refs the caller has already seen, which is the
    same underfill the resumable walk exists to prevent -- valid tail candidates
    were left unexamined while the response came back one hit light.
    """
    _only_vector_arms(monkeypatch)
    store_ids = _seed_citable_messages(
        recall_engine, 30, sessions=tuple(f"session-{i}" for i in range(6))
    )

    # Delta selects a 25-candidate wave up front, so the caller must have seen
    # enough of that wave that satisfying `limit` REQUIRES the ranked tail.
    first = _recall(
        recall_engine,
        monkeypatch,
        detail="answer_ready",
        include="verbatim",
        scope_bias=0.0,
        limit=25,
    )
    assert len(first["hits"]) == 25
    seen = [
        f"lcm:{hit['store_id']}:{hit['content_offset']}-"
        f"{hit['content_offset'] + hit['content_returned_chars']}"
        for hit in first["hits"][:20]
    ]

    delta = _recall(
        recall_engine,
        monkeypatch,
        detail="answer_ready",
        include="verbatim",
        scope_bias=0.0,
        limit=8,
        seen_refs=seen,
    )

    assert len(delta["hits"]) == 8, "seen refs must be replaced, not just removed"
    assert not ({hit["exact_ref"] for hit in delta["hits"]} & set(seen))
    assert {hit["store_id"] for hit in delta["hits"]} <= set(store_ids)


def test_failed_candidate_does_not_spend_session_quota():
    """FINDING 2: quota is for DELIVERED hits.

    Charging it at admission let five failing same-session candidates exhaust
    the per-session budget and block a valid sixth, returning nothing at all.
    """
    per_session = 5
    # Citable-SHAPED but unverifiable, so each one reaches the quota check --
    # a shape-rejected candidate never gets that far and proves nothing here.
    ordered = [
        _message_entry(index, session_id="session-a", snippet="not in the row")
        for index in range(1, 6)
    ]
    ordered.append(_message_entry(99, session_id="session-a"))

    selected, dropped, unreferenced = lcm_tools._lcm_recall_citable_entries(
        ordered,
        limit=5,
        per_session_limit=per_session,
        expanded_limit=0,
        engine=_stub_engine([*range(1, 6), 99]),
    )

    assert [entry["hit"]["store_id"] for entry in selected] == [99]
    assert unreferenced == 5
    assert dropped == 0, "a hit that was never delivered cannot be a diversity drop"


def test_fusion_keeps_a_rows_citable_representation_when_fts_is_the_base(
    recall_engine, monkeypatch
):
    """FINDING 3: fusion picks ONE base per row; it must not lose the others.

    Nine rows surface through BOTH the FTS arm and the summary-source arm, and
    none through the chunk arm -- so the existing chunk reconciliation cannot
    help. FTS wins the fused base by arm order, but an FTS snippet is a match
    window taken from deep inside the row while the hit claims offset 0, so past
    the hydration budget the ninth row was dropped even though the
    summary-source representation of that same row (its verbatim prefix) is
    perfectly citable.
    """
    match = "kanban dashboard sprint"
    contents = {}
    for index in range(9):
        session = f"session-{index}"
        store_id = recall_engine._store.append(
            session,
            {"role": "user", "content": "lead " * 60 + match + f" tail {index}"},
            source="chat",
        )
        contents[store_id] = recall_engine._store.get(store_id)["content"]
        node = _add_summary(
            recall_engine,
            f"{match} rollup {index}",
            session_id=session,
            created_at=10.0,
            source_ids=[store_id],
        )
        _seed_summary_vectors(recall_engine, [(node, [1.0, 0.0])])

    payload = _recall(
        recall_engine,
        monkeypatch,
        detail="answer_ready",
        scope_bias=0.0,
        limit=9,
    )

    assert len(payload["hits"]) == 9, "no row may be lost to its FTS representation"
    for hit in payload["hits"]:
        content = contents[hit["store_id"]]
        start = hit["content_offset"]
        text = hit.get("content") or hit["snippet"]
        assert content[start:start + len(text)] == text


def test_selection_reads_rows_in_batches_not_one_per_candidate():
    """FINDING 4: the single-batch contract must survive replacement.

    Verifying per replacement made the reader a query-per-candidate path (55
    singleton reads on an 80-candidate repro).
    """
    # Citable-SHAPED but unverifiable: each one must be read before it can be
    # rejected, which is exactly the path that used to read one row at a time.
    ordered = [
        _message_entry(index, session_id=f"session-{index}", snippet="not in the row")
        for index in range(1, 80)
    ]
    ordered.append(_message_entry(99, session_id="session-99"))
    engine = _stub_engine([*range(1, 80), 99])

    selected, _dropped, unreferenced = lcm_tools._lcm_recall_citable_entries(
        ordered,
        limit=1,
        per_session_limit=5,
        expanded_limit=0,
        engine=engine,
    )

    assert [entry["hit"]["store_id"] for entry in selected] == [99]
    assert unreferenced == 79
    calls = engine._store.batch_calls
    assert len(calls) <= 4, f"expected batched reads, got {len(calls)} for 80 candidates"
    assert max(len(call) for call in calls) > 1, "reads must actually be batched"


def test_hydration_reuses_the_rows_selection_already_read(
    recall_engine, monkeypatch
):
    """The verified snapshot is handed to hydration, so an admitted candidate
    cannot go unhydrated because the row vanished between two separate reads."""
    _only_vector_arms(monkeypatch)
    _seed_citable_messages(recall_engine, 10)
    calls = []
    real_get_batch = recall_engine._store.get_batch

    def counting_get_batch(ids):
        calls.append(list(ids))
        return real_get_batch(ids)

    monkeypatch.setattr(recall_engine._store, "get_batch", counting_get_batch)

    payload = _recall(
        recall_engine,
        monkeypatch,
        detail="answer_ready",
        include="verbatim",
        scope_bias=0.0,
        limit=8,
    )

    assert len(payload["hits"]) == 8
    # Selection's wave read is the only row read; hydration reuses it.
    assert len(calls) == 1, f"expected one batched read, got {len(calls)}"


# -- Delta-3 review ------------------------------------------------------------


def test_seen_delta_results_do_not_spend_session_quota(recall_engine, monkeypatch):
    """FINDING 1: an entry the caller already has was never delivered either.

    Quota is charged when the walk admits a candidate, but delta shaping drops
    already-seen references afterwards. With 20 citable rows in ONE session and
    the first five seen, the session budget was spent on those five and every
    replacement then failed the density check -- 0 results and 15 diversity
    drops with 15 novel rows still available.
    """
    _only_vector_arms(monkeypatch)
    store_ids = _seed_citable_messages(recall_engine, 20, sessions=("session-a",))

    first = _recall(
        recall_engine,
        monkeypatch,
        detail="answer_ready",
        include="verbatim",
        scope_bias=0.0,
        limit=5,
    )
    assert len(first["hits"]) == 5
    seen = [
        f"lcm:{hit['store_id']}:{hit['content_offset']}-"
        f"{hit['content_offset'] + hit['content_returned_chars']}"
        for hit in first["hits"]
    ]

    delta = _recall(
        recall_engine,
        monkeypatch,
        detail="answer_ready",
        include="verbatim",
        scope_bias=0.0,
        limit=5,
        seen_refs=seen,
    )

    assert len(delta["hits"]) == 5, "seen entries must refund the slot they never used"
    assert not ({hit["exact_ref"] for hit in delta["hits"]} & set(seen))
    assert {hit["store_id"] for hit in delta["hits"]} <= set(store_ids)


def test_a_missing_row_does_not_cascade_reads_or_retain_the_corpus():
    """FINDING 2: 'not prefetched' and 'prefetched but absent' are different.

    Without that distinction the walk kept calling for more waves looking for a
    row that will never arrive, loading every remaining wave and retaining all
    of it: 100 candidates with row 1 missing cost four reads [32,32,32,4] and
    held 99 rows just to select row 2.
    """
    ordered = [
        _message_entry(index, session_id=f"session-{index}")
        for index in range(1, 101)
    ]
    engine = _stub_engine(range(2, 101))  # row 1 is gone

    selector = lcm_tools._LcmRecallStrictSelector(
        ordered,
        engine=engine,
        per_session_limit=5,
        expanded_limit=0,
        wave_size=32,
    )
    selected = selector.take(1)

    assert [entry["hit"]["store_id"] for entry in selected] == [2]
    calls = engine._store.batch_calls
    assert len(calls) == 1, f"a missing row must not cascade waves: {[len(c) for c in calls]}"
    assert len(selector.rows) <= 32, f"retained {len(selector.rows)} rows, expected one wave"


def test_rejected_candidate_rows_are_not_retained():
    """FINDING 2 (retention half): rows outside the active wave are released.

    Reading in waves bounds the reads, but holding on to every row the walk
    rejected would still grow with the corpus. Only rows a delivered hit
    depends on -- hydration reads from this same snapshot -- need to survive.
    """
    ordered = [
        _message_entry(index, session_id=f"session-{index}", snippet="not in the row")
        for index in range(1, 100)
    ]
    ordered.append(_message_entry(100, session_id="session-100"))
    engine = _stub_engine(range(1, 101))

    selector = lcm_tools._LcmRecallStrictSelector(
        ordered,
        engine=engine,
        per_session_limit=5,
        expanded_limit=0,
        wave_size=32,
    )
    selected = selector.take(1)

    assert [entry["hit"]["store_id"] for entry in selected] == [100]
    assert selector.unreferenced_dropped == 99
    assert len(selector.rows) <= 2, (
        f"retained {len(selector.rows)} rows after rejecting 99 candidates"
    )


# -- Delta-4 review: the selection ledger --------------------------------------


def test_refund_reaches_the_ranking_when_limit_exceeds_the_session_cap(
    recall_engine, monkeypatch
):
    """FINDING 1: selection must not consume the ranking before refunds land.

    Asking for more than one session can supply made the first wave walk to
    EXHAUSTION -- admitting 5, density-dropping the other 15 -- so when delta
    shaping released the five seen entries there was nothing left to resume
    into. A density block is refundable, unlike a shape or verification
    failure, so those candidates are held in rank order instead of consumed.
    """
    _only_vector_arms(monkeypatch)
    store_ids = _seed_citable_messages(recall_engine, 20, sessions=("session-a",))

    first = _recall(
        recall_engine,
        monkeypatch,
        detail="answer_ready",
        include="verbatim",
        scope_bias=0.0,
        limit=10,
    )
    # One session, cap 5 -- the response can never exceed the cap.
    assert len(first["hits"]) == 5
    seen = [
        f"lcm:{hit['store_id']}:{hit['content_offset']}-"
        f"{hit['content_offset'] + hit['content_returned_chars']}"
        for hit in first["hits"]
    ]

    delta = _recall(
        recall_engine,
        monkeypatch,
        detail="answer_ready",
        include="verbatim",
        scope_bias=0.0,
        limit=10,
        seen_refs=seen,
    )

    assert len(delta["hits"]) == 5, "the refund must reach the deferred candidates"
    assert not ({hit["exact_ref"] for hit in delta["hits"]} & set(seen))
    assert {hit["store_id"] for hit in delta["hits"]} <= set(store_ids)


def test_double_release_is_a_counted_no_op_not_a_second_refund():
    """FINDING 2: refunds are per-entry, not aggregate decrements.

    Releasing one entry twice used to give the session two slots back, letting
    three hits through a cap of two.
    """
    ordered = [
        _message_entry(index, session_id="session-a") for index in range(1, 6)
    ]
    engine = _stub_engine(range(1, 6))
    selector = lcm_tools._LcmRecallStrictSelector(
        ordered, engine=engine, per_session_limit=2, expanded_limit=0
    )

    taken = selector.take(2)
    assert len(taken) == 2

    assert selector.release(taken[0]) is True
    assert selector.release(taken[0]) is False, "second release must be a no-op"
    assert selector.release(taken[0]) is False
    assert selector.ledger.double_releases == 2
    assert selector.ledger.live_count == 1
    assert selector.ledger.session_count("session-a") == 1

    # Exactly ONE slot came back, so the cap of two still holds.
    selector.take(2)
    assert selector.ledger.session_count("session-a") == 2


def test_released_entry_stops_pinning_its_row():
    """FINDING 2: retention is derived from the ledger, not a parallel set.

    Released stores stayed in the admitted-store set, so eviction never fired
    and 100 admitted-then-released entries retained all 100 rows.
    """
    ordered = [
        _message_entry(index, session_id=f"session-{index}")
        for index in range(1, 101)
    ]
    engine = _stub_engine(range(1, 101))
    selector = lcm_tools._LcmRecallStrictSelector(
        ordered, engine=engine, per_session_limit=5, expanded_limit=0, wave_size=32
    )

    for _ in range(100):
        taken = selector.take(selector.ledger.live_count + 1)
        if not taken:
            break
        selector.release(taken[0])

    assert selector.ledger.live_count == 0
    assert len(selector.rows) <= 32, (
        f"retained {len(selector.rows)} rows with nothing live"
    )


def _has_subsequence(history, pattern):
    """True when `pattern` appears in order (not necessarily adjacently)."""
    index = 0
    for event in history:
        if index < len(pattern) and pattern[index](event):
            index += 1
    return index == len(pattern)


def _is(name):
    return lambda event: event == name


def _startswith(prefix):
    return lambda event: event.startswith(prefix)


def test_ledger_invariants_hold_under_a_randomized_transition_sequence():
    """Property check: no interleaving of the lifecycle can break the books.

    Each review round found a different piece of walk state leaking at a
    different seam, so the accounting is exercised as a state machine rather
    than only at the seams already known to have failed.

    The reach assertions are on per-candidate HISTORIES, not on aggregate
    counters: a seed can easily satisfy "some row was deleted" and "some
    post-budget rejection happened" without those ever meeting in one
    candidate's life, which is precisely where the bugs have been living.
    """
    import random

    rng = random.Random(20260729)
    per_session_limit = 3
    wave_size = 16
    # expanded_limit > 0 so the SAME candidate can be judged in-budget or
    # post-budget as the live count crosses the threshold -- the transition that
    # makes a rejection's rule matter. A third of the candidates carry an excerpt
    # that does not match their row: admissible in-budget (where the text is cut
    # from the row) and not post-budget (where it must be found at its offset).
    expanded_limit = 4
    sessions = [f"session-{index % 7}" for index in range(1, 121)]
    ordered = [
        _message_entry(
            index,
            session_id=sessions[index - 1],
            snippet="not in the row" if index % 3 == 0 else None,
        )
        for index in range(1, 121)
    ]
    engine = _stub_engine(range(1, 121))
    selector = lcm_tools._LcmRecallStrictSelector(
        ordered,
        engine=engine,
        per_session_limit=per_session_limit,
        expanded_limit=expanded_limit,
        wave_size=wave_size,
    )
    ledger = selector.ledger
    admitted: list[dict] = []
    delivered: list[dict] = []
    released: list[dict] = []
    deleted: set[int] = set()
    by_store = {entry["hit"]["store_id"]: entry for entry in ordered}
    history: dict[int, list[str]] = {id(entry): ["untouched"] for entry in ordered}

    def status_of(entry):
        state = ledger.state(entry)
        if state is not None:
            return state
        if id(entry) in selector._blocked:
            return "blocked"
        rejected = selector._rejected.get(id(entry))
        if rejected is True:
            return "rejected-in"
        if rejected is False:
            return "rejected-post"
        return "untouched"

    def record(entry, event):
        log = history[id(entry)]
        if log[-1] != event:
            log.append(event)

    def observe():
        """Append each candidate's status change, and note released rows."""
        for entry in ordered:
            status = status_of(entry)
            record(entry, status)
            if status in ("blocked", "rejected-post"):
                if entry["hit"]["store_id"] not in selector.rows:
                    record(entry, "evicted")

    def check(step):
        for key in {selector._session_key(e["hit"]) for e in ordered}:
            assert ledger.session_count(key) <= per_session_limit, f"step {step}: {key}"
        live = [e for e in admitted if ledger.state(e) in ("admitted", "delivered")]
        assert ledger.live_count == len(live), f"step {step}: live drift"
        assert sum(ledger._session_counts.values()) == ledger.live_count, (
            f"step {step}: session totals drift"
        )
        for entry in released:
            assert ledger.state(entry) == "released", f"step {step}: state reversed"
        assert len(selector.rows) <= wave_size + ledger.live_count, (
            f"step {step}: retained {len(selector.rows)}"
        )

    def refund(entry):
        if selector.release(entry):
            released.append(entry)
            # A refund happened while every unsettled candidate waited.
            for other in ordered:
                if not selector._is_settled(other):
                    record(other, "refund")
            return True
        return False

    for step in range(200):
        action = rng.random()
        if action < 0.32:
            for entry in selector.take(ledger.live_count + rng.randint(1, 6)):
                store_id = entry["hit"]["store_id"]
                # Admission must rest on the row as it stands NOW.
                assert store_id in selector.rows, (
                    f"step {step}: admitted {store_id} without holding its row"
                )
                assert store_id not in deleted, (
                    f"step {step}: admitted {store_id} on a stale proof"
                )
                admitted.append(entry)
        elif action < 0.42:
            # Prefer deleting a row whose candidate is waiting with its row
            # already released -- the blocked -> evicted -> deleted path.
            waiting = [
                sid
                for sid, entry in by_store.items()
                if sid not in deleted
                and not ledger.holds_store(sid)
                and status_of(entry) in ("blocked", "rejected-post")
                and sid not in selector.rows
            ]
            pool = waiting or [
                sid
                for sid in by_store
                if sid not in deleted and not ledger.holds_store(sid)
            ]
            if pool:
                victim = rng.choice(pool)
                engine._store.drop(victim)
                selector.rows.pop(victim, None)
                deleted.add(victim)
                record(by_store[victim], "row-deleted")
        elif action < 0.54 and admitted:
            entry = rng.choice(admitted)
            if ledger.deliver(entry):
                delivered.append(entry)
        elif action < 0.80 and admitted:
            refund(rng.choice(admitted))
        elif action < 0.90 and admitted:
            # DRAIN: hand back every live slot at once. Without this the live
            # count rarely falls under the hydration budget, so a post-budget
            # rejection is only ever re-judged post-budget and the
            # rejected-then-revisited-in-budget transition stays unreachable.
            for entry in list(admitted):
                if ledger.state(entry) == "admitted":
                    refund(entry)
        elif released:
            before = ledger.live_count
            assert selector.release(rng.choice(released)) is False
            assert ledger.live_count == before, f"step {step}: double release refunded"
        observe()
        check(step)

    assert delivered, "the sequence must actually deliver something"
    assert set(map(id, ledger.delivered_entries())) == set(map(id, delivered))
    assert ledger.double_releases > 0, "the sequence must exercise double release"

    # -- Reach, proved on HISTORIES: the family must be inside the tested space,
    #    and aggregate counters cannot show that these events ever MET. --
    logs = list(history.values())
    assert any(
        _has_subsequence(
            log,
            [_is("blocked"), _is("evicted"), _is("row-deleted"), _is("refund"),
             _startswith("rejected")],
        )
        for log in logs
    ), "no candidate lived blocked -> evicted -> deleted -> refund -> re-examined"
    assert any(
        _has_subsequence(log, [_is("rejected-post"), _is("refund"), _is("admitted")])
        for log in logs
    ), "no candidate was post-budget rejected then revisited in-budget"


def test_take_tops_up_to_a_target_rather_than_adding_a_count():
    """A wave asks for what the response is still MISSING.

    Expressed as a count, a wave after a partial refund would admit a full
    count on top of what is already live and overshoot the response; expressed
    as a target, a refunded slot is exactly what the next wave refills.
    """
    ordered = [
        _message_entry(index, session_id=f"session-{index}")
        for index in range(1, 21)
    ]
    selector = lcm_tools._LcmRecallStrictSelector(
        ordered,
        engine=_stub_engine(range(1, 21)),
        per_session_limit=5,
        expanded_limit=0,
    )

    taken = selector.take(5)
    assert len(taken) == 5 and selector.ledger.live_count == 5
    assert selector.take(5) == [], "already at the target -- nothing to add"
    assert selector.ledger.live_count == 5

    assert selector.release(taken[0]) is True
    assert selector.ledger.live_count == 4
    assert len(selector.take(5)) == 1, "a wave refills exactly the freed slot"
    assert selector.ledger.live_count == 5


def test_long_seen_run_does_not_discard_novel_rows_behind_the_cap(
    recall_engine, monkeypatch
):
    """DELTA-5: refunds are sequential, so no bounded buffer can hold the queue.

    A reserve sized to "no more slots than were admitted" assumed refunds
    happen against SIMULTANEOUS admissions. Delta processing admits and
    releases in sequence, so a long run of already-seen references can refund
    far more slots than were ever live at once. With 100 ranked rows in one
    session, a cap of 5 and the first 30 references seen, the reserve filled
    with rows 6-30 and rows 31-100 were discarded outright -- the response came
    back EMPTY even though rows 31-35 were novel, citable and still ranked.

    Candidates are already rank-ordered, so a blocked one is rediscoverable by
    POSITION; nothing needs to be stored, and nothing can be dropped.
    """
    _only_vector_arms(monkeypatch)
    store_ids = _seed_citable_messages(recall_engine, 100, sessions=("session-a",))

    seen: list[str] = []
    while len(seen) < 30:
        page = _recall(
            recall_engine,
            monkeypatch,
            detail="answer_ready",
            include="verbatim",
            scope_bias=0.0,
            limit=10,
            **({"seen_refs": list(seen)} if seen else {}),
        )
        assert page["hits"], f"went empty after {len(seen)} seen refs"
        seen.extend(
            f"lcm:{hit['store_id']}:{hit['content_offset']}-"
            f"{hit['content_offset'] + hit['content_returned_chars']}"
            for hit in page["hits"]
        )

    after = _recall(
        recall_engine,
        monkeypatch,
        detail="answer_ready",
        include="verbatim",
        scope_bias=0.0,
        limit=10,
        seen_refs=seen[:30],
    )

    assert after["hits"], "novel rows behind the cap must remain reachable"
    assert not ({hit["exact_ref"] for hit in after["hits"]} & set(seen[:30]))
    assert {hit["store_id"] for hit in after["hits"]} <= set(store_ids)
    assert all(hit["content_offset"] is not None for hit in after["hits"])


# -- Delta-6 review: cache coherence across a rewind ---------------------------


def test_post_budget_rejection_does_not_bar_a_later_in_budget_admission():
    """DELTA-6 FINDING 1: a rejection is only as durable as its rule.

    The two budgets prove different things. In-budget, the delivered text is a
    window cut from the row, so the row existing IS the proof. Post-budget, the
    hit ships its own excerpt, which must be found at its offset. A candidate
    carrying an excerpt that does not match its row therefore fails post-budget
    and passes in-budget -- but the rejection was remembered without its rule,
    so once a refund made the candidate in-budget again it stayed skipped and
    the response underfilled.
    """
    # Excerpt does not match the row: post-budget it cannot be cited, in-budget
    # it can, because hydration cuts the text from the row itself.
    ordered = [
        _message_entry(1, session_id="session-a"),
        _message_entry(2, session_id="session-b", snippet="not in the row"),
    ]
    engine = _stub_engine([1, 2])
    selector = lcm_tools._LcmRecallStrictSelector(
        ordered, engine=engine, per_session_limit=5, expanded_limit=1
    )

    first = selector.take(1)
    assert [e["hit"]["store_id"] for e in first] == [1]
    # Live == expanded_limit, so candidate 2 is judged post-budget and rejected.
    assert selector.take(2) == []
    assert selector.unreferenced_dropped == 1

    # The refund puts the budget back; candidate 2 is now admissible in-budget.
    assert selector.release(first[0]) is True
    regained = selector.take(1)
    assert [e["hit"]["store_id"] for e in regained] == [2], (
        "a post-budget rejection must not bar an in-budget admission"
    )
    assert selector.unreferenced_dropped == 0


def test_row_deleted_while_blocked_is_reverified_before_admission():
    """DELTA-6 FINDING 2: cached proof is void once its row is let go.

    A blocked candidate releases its row. If that row is then deleted, a refund
    rewinding to the candidate must NOT admit it on the strength of the earlier
    verification -- the bytes it was proved against are gone.
    """
    ordered = [
        _message_entry(1, session_id="session-a"),
        _message_entry(2, session_id="session-a"),
        _message_entry(3, session_id="session-b"),
    ]
    engine = _stub_engine([1, 2, 3])
    selector = lcm_tools._LcmRecallStrictSelector(
        ordered, engine=engine, per_session_limit=1, expanded_limit=8
    )

    taken = selector.take(2)
    assert [e["hit"]["store_id"] for e in taken] == [1, 3]
    # Candidate 2 was verified, then blocked on session-a's cap, so its row was
    # released. Delete it from the store while it waits.
    assert 2 not in selector.rows
    engine._store.drop(2)

    assert selector.release(taken[0]) is True
    regained = selector.take(2)

    assert [e["hit"]["store_id"] for e in regained] == [], (
        "a deleted row must be re-proved, not admitted from a stale proof"
    )
    assert not selector.ledger.holds_store(2)
    assert selector.unreferenced_dropped == 1


def test_reversible_rejection_stays_reachable_after_a_partial_refund():
    """DELTA-7: the resume point must be DERIVED, not remembered.

    A stored resume cursor is state that outlives its precondition. The first
    rewind consumes it, and a later walk that SKIPS an already-rejected
    post-budget candidate never re-arms it -- so once the cursor has moved past
    that candidate, no subsequent refund can reach it and it is permanently
    unreachable although it is admissible again.

    The interleaving that exposes it: a density block earlier in the ranking
    takes the one stored resume slot, the rewind spends it, the next walk steps
    over the rejected candidate, and only then do the remaining refunds land.
    """
    # 2 carries an excerpt that does not match its row: rejected post-budget,
    # admissible in-budget where the text is cut from the row instead.
    ordered = [
        _message_entry(1, session_id="session-a"),
        _message_entry(2, session_id="session-a"),
        _message_entry(3, session_id="session-b", snippet="not in the row"),
        _message_entry(4, session_id="session-c"),
        _message_entry(5, session_id="session-d"),
    ]
    engine = _stub_engine([1, 2, 3, 4, 5])
    selector = lcm_tools._LcmRecallStrictSelector(
        ordered, engine=engine, per_session_limit=1, expanded_limit=1
    )

    first = selector.take(5)
    assert [e["hit"]["store_id"] for e in first] == [1, 4, 5]
    assert id(ordered[1]) in selector._blocked, "2 is held by the density cap"
    assert selector._rejected.get(id(ordered[2])) is False, "3 is post-budget rejected"

    # The density block takes the single stored resume slot; this refund spends it.
    assert selector.release(first[0]) is True
    assert [e["hit"]["store_id"] for e in selector.take(3)] == [2]

    # This walk stepped OVER candidate 3 without re-arming any stored resume.
    assert selector.release(first[1]) is True
    assert selector.take(3) == []
    assert selector.release(first[2]) is True
    assert selector.release(ordered[1]) is True
    assert selector.ledger.live_count == 0

    regained = selector.take(1)
    assert [e["hit"]["store_id"] for e in regained] == [3], (
        "a revisitable candidate must never become unreachable"
    )


# --- Salvaged from PR #191 (upstream stephenschoettler/hermes-lcm#461),
# --- originally authored by @stephenschoettler.
# --- The PR's own assertion that provenance.coverage.fts == "full" is a design
# --- fork: it belongs to the PR's new FTS coverage vocabulary ("full"/"bounded"),
# --- which main does not have (main emits only "none"/"ok" -- tools.py:4779,4784).
# --- Dropped here; the main-resident behavior below is what this pins.
def test_recall_fts_finds_oldest_matching_message_beyond_candidate_window(
    recall_engine, monkeypatch
):
    recall_engine._config.embeddings_enabled = False
    oldest = recall_engine._store.append(
        "session-old",
        {"role": "user", "content": "cobalt-orchid immutable recovery note"},
    )
    for index in range(75):
        recall_engine._store.append(
            f"session-new-{index}",
            {"role": "user", "content": f"ordinary recent note {index}"},
        )

    payload = _recall(
        recall_engine,
        monkeypatch,
        provider=MockProvider(),
        query="cobalt orchid",
        include="verbatim",
        limit=1,
    )

    assert payload["hits"][0]["store_id"] == oldest


def test_crashed_message_search_is_not_reported_as_ok_coverage(
    recall_engine, monkeypatch
):
    """A crashed FTS message search must surface as coverage 'none', not 'ok'.

    ``_lcm_grep_full_text`` deliberately degrades on a message-search crash
    (grep's other stages may still produce results), but the recall FTS arm
    consumes ONLY the message rows -- so before the disclosure existed, the
    crash was logged and swallowed, and recall reported ``coverage.fts: 'ok'``
    with zero hits. On an FTS-only install (embeddings disabled) that made a
    crashed search arm indistinguishable from an empty corpus (#256; the
    assertion ports the intent of #191's excluded coverage test to main's
    none/ok vocabulary).
    """
    recall_engine._config.embeddings_enabled = False

    def raising_search(*_a, **_k):
        raise RuntimeError("simulated FTS crash")

    # Instance-level patch: survives the shallow copy.copy(engine._store)
    # inside _lcm_grep_full_text_with_deadline's worker.
    recall_engine._store.search = raising_search

    payload = json.loads(
        lcm_tools.lcm_recall(
            {"query": "anything", "include": "verbatim", "limit": 5},
            engine=recall_engine,
        )
    )

    assert payload["provenance"]["coverage"]["fts"] == "none"
    assert "full-text arm unavailable" in [
        reason.strip() for reason in payload["degraded_reason"].split(";")
    ]
    assert payload["hits"] == []


def test_grep_payload_discloses_message_search_crash(recall_engine):
    """The grep payload itself carries the crash, not only the process log."""
    def raising_search(*_a, **_k):
        raise RuntimeError("simulated FTS crash")

    recall_engine._store.search = raising_search

    payload = json.loads(
        lcm_tools._lcm_grep_full_text(
            {"query": "anything", "session_scope": "all", "limit": 5},
            engine=recall_engine,
        )
    )

    assert "error" not in payload  # grep still degrades, it does not fail
    assert payload["message_search_error"] == "simulated FTS crash"


def test_describe_rejects_externalized_ref_with_session_id(recall_engine):
    """An explicit session_id alongside externalized_ref was silently ignored,
    so current-session payload content could be misattributed to the requested
    archive session. The combination is rejected before dereferencing."""
    payload = json.loads(
        lcm_tools.lcm_describe(
            {"externalized_ref": "some-ref", "session_id": "archived-session"},
            engine=recall_engine,
        )
    )

    assert "cannot be combined with session_id" in payload["error"]


def test_cross_session_summary_hint_targets_explicit_node_expansion():
    hint = lcm_tools._lcm_recall_summary_expand_hint(
        {
            "node_id": 42,
            "session_id": "archived-session",
            "from_current_session": False,
        }
    )

    assert hint == "lcm_expand(node_id=42, session_id='archived-session')"


def test_cross_session_summary_hint_quotes_hostile_session_ids():
    """An imported session ID may carry quotes/backslashes; the advertised
    handle must round-trip through lcm_expand's parser, so the hint uses !r
    quoting via _session_expand_hint instead of raw interpolation."""
    hostile = "o'brien\\import"
    hint = lcm_tools._lcm_recall_summary_expand_hint(
        {
            "node_id": 7,
            "session_id": hostile,
            "from_current_session": False,
        }
    )

    assert hint == f"lcm_expand(node_id=7, session_id={hostile!r})"


@pytest.mark.parametrize("late", ["New-York", "New\nYork"], ids=["hyphen", "newline"])
def test_recall_or_answer_ready_centers_phrase_across_separators(recall_engine, late):
    """An FTS5 phrase matches adjacent tokens across punctuation and line breaks; centring follows it."""
    recall_engine._config.embeddings_enabled = False
    content = "renewal notes " + "filler " * 500 + late + " office " + "tail " * 500
    recall_engine._store.append("late-phrase", {"role": "user", "content": content})
    hit = json.loads(lcm_tools.lcm_recall(
        {"query": '"New York"', "detail": "answer_ready", "limit": 1}, engine=recall_engine))["hits"][0]
    assert late in hit["content"]
    assert hit["evidence_span"]["char_start"] == content.index(late)


def test_recall_or_answer_ready_phrase_gap_never_splits_a_combining_mark(recall_engine):
    """unicode61 indexes "a\u0301b" as one token, so it is no phrase match for "a b"; centring skips it."""
    recall_engine._config.embeddings_enabled = False
    content = "a\u0301b " + "filler " * 500 + "a b " + "tail " * 500
    recall_engine._store.append("mark", {"role": "user", "content": content})
    hit = json.loads(lcm_tools.lcm_recall(
        {"query": '"a b"', "detail": "answer_ready", "limit": 1}, engine=recall_engine))["hits"][0]
    assert hit["evidence_span"]["char_start"] == content.index("a b ")


@pytest.mark.parametrize("inside", ["\ue000", "\U000f0000", "\u07fd", "\u0898"], ids=["pua", "pua-astral", "nko-mark", "arabic-mark"])
def test_recall_or_answer_ready_phrase_gap_never_crosses_a_token_character(recall_engine, inside):
    """unicode61 keeps these inside a token, so "New<c>York" is no match for "New York"; centring skips it."""
    recall_engine._config.embeddings_enabled = False
    content = f"New{inside}York " + "filler " * 500 + "New York office " + "tail " * 500
    recall_engine._store.append("token-char", {"role": "user", "content": content})
    hit = json.loads(lcm_tools.lcm_recall(
        {"query": '"New York"', "detail": "answer_ready", "limit": 1}, engine=recall_engine))["hits"][0]
    assert hit["evidence_span"]["char_start"] == content.index("New York office")
