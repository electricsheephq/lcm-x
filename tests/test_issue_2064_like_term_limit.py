"""Large LIKE searches still return hits and disclose the terms they skip."""

import json
import time
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from hermes_lcm import search_query, tools
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryDAG, SummaryNode
from hermes_lcm.mcp_reader import StoreReader
from hermes_lcm.readonly_store import ReadOnlyMessageStore, ReadOnlySummaryDAG
from hermes_lcm.store import MessageStore

SESSION = "synthetic-session"
NOW = 1_800_000_000
SORTS = ["recency", "relevance", "hybrid"]


@pytest.fixture
def engine(tmp_path, monkeypatch):
    monkeypatch.setattr(time, "time", lambda: NOW)
    db = tmp_path / "lcm.db"
    config = LCMConfig(database_path=str(db), embeddings_enabled=False, recall_query_timeout_s=15.0)
    store = MessageStore(db, ingest_protection_config=config, hermes_home=str(tmp_path))
    dag = SummaryDAG(db)
    try:
        yield SimpleNamespace(_store=store, _dag=dag, _config=config,
                              current_session_id=SESSION, _hermes_home=str(tmp_path))
    finally:
        dag.close()
        store.close()


def _words(count):
    return [f"東京word{i:05d}" for i in range(count)]


def _seed(engine, text):
    store_id = engine._store.append(SESSION, {"role": "user", "content": text, "timestamp": NOW})
    node_id = engine._dag.add_node(SummaryNode(
        node_id=0, session_id=SESSION, depth=0, summary=text, token_count=4,
        source_type="messages", source_ids=[store_id], created_at=NOW,
    ))
    return store_id, node_id


def _trace_like(monkeypatch, target):
    calls = []
    original = target._search_like

    def trace(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(target, "_search_like", trace)
    return calls


def _ids(engine, query, sort):
    return ([hit["store_id"] for hit in engine._store.search(query, session_id=SESSION, sort=sort)],
            [node.node_id for node in engine._dag.search(query, session_id=SESSION, sort=sort)])


def test_longest_terms_keep_early_ties_and_original_order():
    assert search_query.LIKE_TERM_LIMIT == 256
    short = ["a", "longer", "bbb"]
    assert search_query.limit_like_terms(short) == (short, 0)
    long = ["x" * (i + 2) for i in range(254)]
    full = ["a", *long, "b"]
    assert search_query.limit_like_terms(full) == (full, 0)
    assert search_query.limit_like_terms([*full, "longest" * 40, "c"]) == (
        ["a", *long, "longest" * 40], 2,
    )


@pytest.mark.parametrize("sort", SORTS)
def test_like_search_preserves_200_words_and_finds_hits_with_1200(engine, monkeypatch, sort):
    words = _words(1200)
    wanted = _seed(engine, words[12])
    _seed(engine, words[-1])
    message_like = _trace_like(monkeypatch, engine._store)
    summary_like = _trace_like(monkeypatch, engine._dag)

    short_query = " ".join(words[:200])
    short_messages = engine._store.search(short_query, session_id=SESSION, sort=sort)
    short_nodes = engine._dag.search(short_query, session_id=SESSION, sort=sort)
    with monkeypatch.context() as patch:
        patch.setattr(search_query, "LIKE_TERM_LIMIT", 100_000, raising=False)
        assert short_messages == engine._store.search(short_query, session_id=SESSION, sort=sort)
        assert short_nodes == engine._dag.search(short_query, session_id=SESSION, sort=sort)
    assert short_messages[0]["store_id"] == wanted[0]
    assert short_nodes[0].node_id == wanted[1]
    assert message_like and summary_like

    assert _ids(engine, " ".join(words), sort) == ([wanted[0]], [wanted[1]])
    assert len(message_like) == len(summary_like) == 3


def test_like_search_handles_40000_words(engine, monkeypatch):
    words = _words(40_000)
    message_id, node_id = _seed(engine, words[0])
    message_like = _trace_like(monkeypatch, engine._store)
    summary_like = _trace_like(monkeypatch, engine._dag)
    assert _ids(engine, " ".join(words), "recency") == ([message_id], [node_id])
    assert message_like and summary_like


def test_like_search_caps_quoted_phrases(engine, monkeypatch):
    phrases = [f"{word} phrase" for word in _words(300)]
    message_id, node_id = _seed(engine, phrases[0])
    _seed(engine, phrases[-1])
    indexed_id, indexed_node = _seed(engine, "indexedword299")
    message_like = _trace_like(monkeypatch, engine._store)
    summary_like = _trace_like(monkeypatch, engine._dag)
    indexed_query = " OR ".join(f"indexedword{i:03d}" for i in range(300))
    assert [row["store_id"] for row in engine._store.search(indexed_query, allow_operators=True)] == [indexed_id]
    assert [node.node_id for node in engine._dag.search(indexed_query, allow_operators=True)] == [indexed_node]
    assert not message_like and not summary_like

    query = " ".join(f'"{phrase}"' for phrase in phrases)
    assert _ids(engine, query, "recency") == ([message_id], [node_id])
    assert message_like and summary_like
    notes = {"skipped": 45}
    engine._store.search(query, term_notes=notes)
    engine._dag.search(query, term_notes=notes)
    assert notes == {"skipped": 45}


def _assert_disclosure(payload, name, skipped=944):
    if name == "lcm_recall":
        payload = payload["provenance"]["coverage"]
    assert payload["search_terms_skipped"] == skipped
    assert payload["search_terms_note"] == (
        f"This question has more than 256 different words. The {skipped} shortest were not searched."
    )


@pytest.mark.parametrize("name", ["lcm_grep", "lcm_recall"])
def test_tools_disclose_like_limit(engine, monkeypatch, name):
    words = _words(1200)
    message_id, _ = _seed(engine, words[0])
    message_like = _trace_like(monkeypatch, engine._store)
    tool = getattr(tools, name)
    short = tool({"query": words[0]}, engine=engine)
    assert "search_terms" not in short
    payload = json.loads(tool({"query": " ".join(words)}, engine=engine))
    assert message_like
    _assert_disclosure(payload, name)
    assert payload["hits" if name == "lcm_recall" else "results"][0]["store_id"] == message_id


@pytest.mark.parametrize("fts_usable", [True, False], ids=["index-usable", "index-unusable"])
@pytest.mark.parametrize("name", ["lcm_grep", "lcm_recall"])
def test_reader_discloses_like_limit(engine, monkeypatch, name, fts_usable):
    words = _words(1200)
    message_id, node_id = _seed(engine, words[0])
    if not fts_usable:
        engine._store.connection.execute("ALTER TABLE messages_fts RENAME TO fixture_messages_fts")
        engine._store.connection.execute("ALTER TABLE nodes_fts RENAME TO fixture_nodes_fts")
    reader = StoreReader(engine._config.database_path, engine._hermes_home, config=engine._config)
    open_call = reader._open_call

    @contextmanager
    def open_bound_call():
        with open_call() as (readonly_engine, context):
            readonly_engine.current_session_id = SESSION
            yield readonly_engine, context

    monkeypatch.setattr(reader, "_open_call", open_bound_call)
    message_like = _trace_like(monkeypatch, ReadOnlyMessageStore)
    summary_like = _trace_like(monkeypatch, ReadOnlySummaryDAG)
    args = {"session_scope": "current"} if name == "lcm_grep" else {}
    short, short_error = reader.call(name, {**args, "query": words[0]})
    assert not short_error, short
    assert "search_terms" not in short
    text, is_error = reader.call(name, {**args, "query": " ".join(words)})
    assert not is_error, text
    payload = json.loads(text)
    assert payload["reader"]["capabilities"]["fts_messages"] is fts_usable
    assert payload["reader"]["capabilities"]["fts_nodes"] is fts_usable
    assert message_like
    _assert_disclosure(payload, name)
    if name == "lcm_grep":
        assert summary_like
        assert {row["store_id"] for row in payload["results"] if "store_id" in row} == {message_id}
        assert {row["node_id"] for row in payload["results"] if "node_id" in row} == {node_id}
    else:
        assert [row["store_id"] for row in payload["hits"]] == [message_id]
