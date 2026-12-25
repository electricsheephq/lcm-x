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
    '"invoices"', '"exact phrases"', "invoices*", "invoices* zzqx", '"exact phrases" zzqx', "zzqx",  # nothing as typed, and no second meaning
    "config_loaders.py", "notes.txt", "ERR_4471", "Errors:", "/var/logs/errors", "INVOICES", "fooInvoices",
    "invoices OR phrases", "phrases NOT exact", "near", "not", "OR NOT", "zzqx yyqx", "exact zzqx",
])
def test_exact_queries_answer_byte_for_byte_as_before(engine, monkeypatch, query):
    now = engine.handle_tool_call("lcm_grep", {"query": query})
    assert "error" not in json.loads(now) and "fts_index" not in json.loads(now)
    monkeypatch.setattr(tools, "_add_word_forms", lambda _payload, _forms: False)
    assert now == engine.handle_tool_call("lcm_grep", {"query": query})


def test_the_best_hits_as_typed_keep_their_place(engine, monkeypatch):
    """A rare word as typed is not drowned by a frequent word with the same stem ("important" and "import")."""
    engine.ingest([dict(role="user", content=f"import number {i}", timestamp=30.0 + i) for i in range(40)]
                  + [dict(role="user", content="this one is important because of the long and winding story behind it", timestamp=99.0)])
    page = grep(engine, "important Lisbon")
    assert "important" in page["results"][0]["snippet"] and len(page["results"]) == page["limit"] == 10
    now = [hit["store_id"] for hit in grep(engine, "Which invoices are important here?")["results"]]
    monkeypatch.setattr(tools, "_add_word_forms", lambda _payload, _forms: False)
    typed = [hit["store_id"] for hit in grep(engine, "Which invoices are important here?")["results"]]
    assert set(typed[:5]) <= set(now) and now[0] == typed[0] and 1 in now and 1 not in typed


def test_saved_outputs_on_the_page_stay_separate_hits():
    typed = [{"type": "externalized", "ref": f"{name}.json"} for name in "abc"]
    page = {"results": list(typed), "total_results": 3, "limit": 3}
    again = [{**hit, "snippet": "other marks"} for hit in reversed(typed)]
    assert not tools._add_word_forms(page, {"results": again, "total_results": 3, "fts_index": "stem"})
    assert page["results"] == typed and "fts_index" not in page
    form = {"type": "message", "store_id": 7}
    assert tools._add_word_forms(page, {"results": [form], "total_results": 20, "fts_index": "stem"})
    assert (page["results"], page["total_results"]) == ([typed[0], form, typed[1]], 20)


def test_a_hit_as_typed_keeps_other_forms_off_the_page(engine):
    engine.ingest([dict(role="user", content="two invoices are open", timestamp=20.0)])
    page = grep(engine, "invoices")
    assert len(page["results"]) == 1 and "retried" not in page


def test_an_index_that_is_not_ready_leaves_the_plain_answer(engine, monkeypatch):
    before = engine.handle_tool_call("lcm_grep", {"query": "zzqx"})
    monkeypatch.setattr(type(engine._store), "_stem_state", lambda _self: "backfilling")
    assert grep(engine, "invoices")["results"] == []
    page = grep(engine, "Which invoices did we lose in March?")
    assert (page["retried"], "fts_index" in page, contents(engine, page)[0]) == ("any_term", False, TEXTS[0])
    assert engine.handle_tool_call("lcm_grep", {"query": "zzqx"}) == before


def test_a_search_for_forms_that_takes_too_long_leaves_the_plain_answer(engine, monkeypatch):
    search, query = tools._lcm_grep_full_text, "Which invoices did we lose in March?"
    with monkeypatch.context() as patch:
        patch.setattr(tools, "_add_word_forms", lambda _payload, _forms: False)
        plain = engine.handle_tool_call("lcm_grep", {"query": query})

    def slow(args, **kwargs):
        if args.get("_messages_only"):
            # An endless statement on the connection of the search: only the deadline ends it.
            kwargs["engine"]._store._conn.execute(
                "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT COUNT(*) FROM n").fetchone()
        return search(args, **kwargs)

    monkeypatch.setattr(tools, "_lcm_grep_full_text", slow)
    monkeypatch.setattr(tools, "_LCM_GREP_WORD_FORMS_S", 0.2)
    assert engine.handle_tool_call("lcm_grep", {"query": query}) == plain


def test_a_page_with_room_for_one_hit_is_not_marked(engine):
    page = grep(engine, "Which invoices did we lose?", limit=1)
    assert len(page["results"]) == 1 and "fts_index" not in page
    assert grep(engine, "invoices", limit=1)["fts_index"] == "stem"


@pytest.mark.parametrize("sort", ["recency", "hybrid"])
def test_another_order_stays_with_the_words_as_typed(engine, sort):
    assert grep(engine, "Which invoices did we lose?")["fts_index"] == "stem"
    page = grep(engine, "Which invoices did we lose?", sort=sort)
    assert (page["sort"], "fts_index" in page) == (sort, False)


def test_an_order_by_date_still_widens_a_single_word(engine):
    page = grep(engine, "invoices", sort="recency")
    assert (page["sort"], page["fts_index"]) == ("recency", "stem")


def test_the_switch_that_stems_everything_adds_no_second_search(engine, monkeypatch):
    engine._config.recall_grep_stemmed = True
    calls = []
    search = tools._lcm_grep_full_text
    monkeypatch.setattr(tools, "_lcm_grep_full_text", lambda args, **kwargs: calls.append(1) or search(args, **kwargs))
    grep(engine, "zzqx")
    assert len(calls) == 1
