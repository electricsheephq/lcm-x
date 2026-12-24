"""lcm_grep's second try reads the stemmed index; everything the first try finds stays as it was."""

import json

import pytest

from hermes_lcm import mcp_reader, tools
from hermes_lcm.config import LCMConfig
from tests.harness import engine_context

TEXTS = ("The invoice from Marten was paid in March", "We repaired config_loader today", "note one txt", "Error 4471 in the log",
         "An exact phrase here", "Something else entirely", "organized shelves")


@pytest.fixture
def engine(tmp_path):
    with engine_context(tmp_path, window=128000, conversation_id="conv", embeddings_enabled=False) as engine:
        engine.ingest([dict(role="user" if i % 2 == 0 else "assistant", content=text, timestamp=1.0 + i)
                       for i, text in enumerate(TEXTS)])
        assert engine._store._stem_state() == "ready"
        yield engine


def grep(engine, query, **args):
    return json.loads(engine.handle_tool_call("lcm_grep", {"query": query, **args}))


def contents(engine, page):
    return [TEXTS[hit["store_id"] - 1] for hit in page["results"]]


@pytest.mark.parametrize("query", ["invoices", "Which invoices did we pay?", "paying invoices"])
def test_other_forms_are_found_when_no_message_holds_the_words(engine, query):
    page = grep(engine, query)
    assert TEXTS[0] in contents(engine, page)
    assert (page["retried"], page["fts_index"], page["sort"], page["query"]) == ("any_term", "stem", "relevance", query)


def test_the_reader_finds_them_too(engine, tmp_path):
    path = engine._config.database_path
    reader = mcp_reader.StoreReader(path, tmp_path, config=LCMConfig(database_path=path, embeddings_enabled=False))
    text, is_error = reader.call("lcm_grep", {"query": "invoices"})
    assert not is_error and [hit["store_id"] for hit in json.loads(text)["results"]] == [1]


@pytest.mark.parametrize("query", [
    "invoice", "invoice March", '"exact phrase"', "organized", "organiz*",  # hits as typed
    '"invoices"', '"exact phrases"', "invoices*", '"exact phrases" zzqx', "zzqx",  # nothing as typed, and no second meaning
    "config_loaders.py", "notes.txt", "ERR_4471", "Errors:", "/var/logs/errors",
    "invoices OR phrases", "phrases NOT exact",
])
def test_exact_queries_answer_byte_for_byte_as_before(engine, monkeypatch, query):
    now = engine.handle_tool_call("lcm_grep", {"query": query})
    monkeypatch.setattr(tools, "_asks_in_plain_words", lambda _query: False)
    assert now == engine.handle_tool_call("lcm_grep", {"query": query})


def test_a_hit_as_typed_keeps_other_forms_off_the_page(engine):
    engine.ingest([dict(role="user", content="two invoices are open", timestamp=20.0)])
    page = grep(engine, "invoices")
    assert len(page["results"]) == 1 and "retried" not in page


def test_an_index_that_is_not_ready_leaves_the_plain_answer(engine, monkeypatch):
    before = engine.handle_tool_call("lcm_grep", {"query": "zzqx"})
    monkeypatch.setattr(type(engine._store), "_stem_state", lambda _self: "backfilling")
    assert grep(engine, "invoices")["results"] == []
    page = grep(engine, "Which invoices did we lose in March?")
    assert (page["retried"], page["fts_index"], contents(engine, page)[0]) == ("any_term", "plain", TEXTS[0])
    assert engine.handle_tool_call("lcm_grep", {"query": "zzqx"}) == before


def test_an_explicit_order_is_kept(engine):
    assert grep(engine, "Which invoices did we pay?", sort="recency")["sort"] == "recency"
