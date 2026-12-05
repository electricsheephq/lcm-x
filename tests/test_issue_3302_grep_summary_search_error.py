import json
from unittest.mock import Mock

import pytest

from hermes_lcm.dag import SummaryNode
from tests.harness import engine_context


# Captured from the untouched tool with the synthetic store below.
SUMMARY_HIT = {
    "type": "summary",
    "depth": "d0",
    "node_id": 1,
    "session_id": "search-session",
    "snippet": "cobalt sextant",
    "token_count": 4,
    "expand_hint": "",
    "earliest_at": None,
    "latest_at": None,
    "from_current_session": True,
}
MESSAGE_HIT = {
    "type": "message",
    "depth": "raw",
    "store_id": 1,
    "session_id": "search-session",
    "source": "unknown",
    "conversation_id": "",
    "role": "user",
    "timestamp": 1000.0,
    "snippet": ">>>cobalt<<< astrolabe",
    "from_current_session": True,
}
# Message hits recorded from 6d8124e4 with the retry fixture.
RETRIED_MESSAGE_HITS = [
    {**MESSAGE_HIT, "store_id": 2, "timestamp": 1100.0, "snippet": ">>>quartz<<< lantern"},
    MESSAGE_HIT,
]
EMPTY_EXTERNALIZED_SCAN = {
    "candidate_files": 0,
    "discovery_files": 0,
    "discovery_truncated": False,
    "scanned_files": 0,
    "matched_files": 0,
    "rejected_symlink": 0,
    "rejected_invalid_or_unreadable": 0,
    "rejected_session_mismatch": 0,
    "file_limit": 256,
    "discovery_limit": 4096,
    "content_bytes_per_file": 512000,
    "response_char_limit": 64000,
    "active_session_only": True,
}


@pytest.fixture
def grep_engine(tmp_path):
    with engine_context(
        tmp_path,
        session_id="search-session",
        window=200_000,
        embeddings_enabled=False,
        temporal_rollups_enabled=False,
    ) as engine:
        store_id = engine._store.append(
            "search-session", {"role": "user", "content": "cobalt astrolabe"}
        )
        engine._store.connection.execute(
            "UPDATE messages SET timestamp = ? WHERE store_id = ?", (1000.0, store_id)
        )
        engine._store.connection.commit()
        engine._dag.add_node(
            SummaryNode(
                session_id="search-session",
                summary="cobalt sextant",
                token_count=4,
                source_token_count=4,
                source_ids=[store_id],
                created_at=2000.0,
            )
        )
        yield engine


@pytest.fixture
def grep_retry_engine(grep_engine):
    store = grep_engine._store
    store_id = store.append("search-session", {"role": "user", "content": "quartz lantern"})
    store.connection.execute(
        "UPDATE messages SET timestamp = ? WHERE store_id = ?", (1100.0, store_id)
    )
    store.connection.commit()
    return grep_engine


def test_summary_failure_reports_error_and_keeps_message_hits(grep_engine, monkeypatch, caplog):
    args = {"query": "cobalt"}
    expected = json.loads(grep_engine.handle_tool_call("lcm_grep", args))
    message_hits = [hit for hit in expected["results"] if hit["type"] == "message"]
    assert message_hits

    failure = "synthetic summary search failure"
    monkeypatch.setattr(grep_engine._dag, "search", Mock(side_effect=RuntimeError(failure)))
    response = json.loads(grep_engine.handle_tool_call("lcm_grep", args))

    assert response["results"] == message_hits
    assert response["total_results"] == len(message_hits)
    assert f"Node search failed: {failure}" in caplog.messages
    assert response["summary_search_error"] == failure


def test_empty_summary_error_uses_exception_type(grep_engine, monkeypatch):
    monkeypatch.setattr(grep_engine._dag, "search", Mock(side_effect=RuntimeError()))
    response = json.loads(grep_engine.handle_tool_call("lcm_grep", {"query": "cobalt"}))

    assert response["summary_search_error"] == "RuntimeError"


@pytest.mark.parametrize(
    ("args", "content_scope", "hits"),
    [
        ({"query": "cobalt"}, "history", [SUMMARY_HIT, MESSAGE_HIT]),
        (
            {"query": "astrolabe", "content_scope": "history"},
            "history",
            [{**MESSAGE_HIT, "snippet": "cobalt >>>astrolabe<<<"}],
        ),
        ({"query": "sextant", "content_scope": "history"}, "history", [SUMMARY_HIT]),
        ({"query": "zircon", "content_scope": "history"}, "history", []),
        ({"query": "cobalt", "content_scope": "both"}, "both", [SUMMARY_HIT, MESSAGE_HIT]),
        ({"query": "cobalt", "content_scope": "externalized"}, "externalized", []),
    ],
    ids=["both-arms", "message-only", "summary-only", "no-hit", "both-scopes", "externalized"],
)
def test_healthy_grep_response_matches_baseline(grep_engine, args, content_scope, hits):
    expected = {
        "query": args["query"],
        "sort": "recency",
        "session_scope": "current",
        "content_scope": content_scope,
        "source": None,
        "conversation_id": None,
        "limit": 10,
        "total_results": len(hits),
        "results": hits,
    }
    if content_scope != "history":
        expected["externalized_scan"] = EMPTY_EXTERNALIZED_SCAN

    assert grep_engine.handle_tool_call("lcm_grep", args) == json.dumps(expected)


def test_grep_reports_both_search_errors(grep_engine, monkeypatch):
    monkeypatch.setattr(grep_engine._store, "search", Mock(side_effect=RuntimeError("message failure")))
    monkeypatch.setattr(grep_engine._dag, "search", Mock(side_effect=RuntimeError("summary failure")))
    response = json.loads(grep_engine.handle_tool_call("lcm_grep", {"query": "cobalt"}))

    assert response["results"] == []
    assert response["message_search_error"] == "message failure"
    assert response["summary_search_error"] == "summary failure"


def test_any_term_retry_cannot_hide_summary_error(grep_engine, monkeypatch):
    search = Mock(side_effect=[RuntimeError("summary failure"), []])
    monkeypatch.setattr(grep_engine._dag, "search", search)
    response = json.loads(grep_engine.handle_tool_call("lcm_grep", {"query": "zircon quartz"}))

    assert response["summary_search_error"] == "summary failure"


@pytest.mark.parametrize("retry_error", [None, "retry summary failure"], ids=["recovers", "raises"])
def test_failed_summary_search_keeps_any_term_message_hits(grep_retry_engine, monkeypatch, retry_error):
    first_error = "first summary failure"
    search = Mock(side_effect=[RuntimeError(first_error), RuntimeError(retry_error) if retry_error else []])
    monkeypatch.setattr(grep_retry_engine._dag, "search", search)

    response = json.loads(grep_retry_engine.handle_tool_call("lcm_grep", {"query": "cobalt quartz"}))

    assert response["results"] == RETRIED_MESSAGE_HITS
    assert response["total_results"] == len(RETRIED_MESSAGE_HITS)
    assert response["retried"] == "any_term"
    assert response["summary_search_error"] == (retry_error or first_error)


def test_healthy_any_term_retry_matches_baseline(grep_retry_engine):
    # Captured from 6d8124e4, including serialized key order.
    expected = {
        "query": "cobalt quartz",
        "sort": "relevance",
        "session_scope": "current",
        "content_scope": "history",
        "source": None,
        "conversation_id": None,
        "limit": 10,
        "total_results": 3,
        "results": [*RETRIED_MESSAGE_HITS, SUMMARY_HIT],
        "retried": "any_term",
    }

    assert grep_retry_engine.handle_tool_call("lcm_grep", {"query": "cobalt quartz"}) == json.dumps(expected)
