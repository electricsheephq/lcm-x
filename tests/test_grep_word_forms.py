"""lcm_grep's second try reads the stemmed index; everything the first try finds stays as it was."""

import json
import sqlite3

import pytest

from hermes_lcm import mcp_reader, tools
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryNode
from tests.harness import engine_context
from tests.test_issue_2225_reader_payload_search import archive  # noqa: F401 - pytest fixture
from tests.test_issue_3661_saved_outputs_all_chats import grep as hermes_grep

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
    monkeypatch.setattr(tools, "_add_word_forms", lambda *_args: False)
    assert now == engine.handle_tool_call("lcm_grep", {"query": query})


def test_the_best_hits_as_typed_keep_their_place(engine, monkeypatch):
    """A rare word as typed is not drowned by a frequent word with the same stem ("important" and "import")."""
    engine.ingest([dict(role="user", content=f"import number {i}", timestamp=30.0 + i) for i in range(40)]
                  + [dict(role="user", content="this one is important because of the long and winding story behind it", timestamp=99.0)])
    page = grep(engine, "important Lisbon")
    assert "important" in page["results"][0]["snippet"] and len(page["results"]) == page["limit"] == 10
    now = [hit["store_id"] for hit in grep(engine, "Which invoices are important here?")["results"]]
    monkeypatch.setattr(tools, "_add_word_forms", lambda *_args: False)
    typed = [hit["store_id"] for hit in grep(engine, "Which invoices are important here?")["results"]]
    assert set(typed[:5]) <= set(now) and now[0] == typed[0] and 1 in now and 1 not in typed


def test_saved_outputs_on_the_page_stay_separate_hits():
    typed = [{"type": "externalized", "ref": f"{name}.json"} for name in "abc"]
    page = {"results": list(typed), "total_results": 3, "limit": 3}
    again = [{**hit, "snippet": "other marks"} for hit in reversed(typed)]
    assert not tools._add_word_forms(page, {"results": again, "total_results": 3, "fts_index": "stem"}, [])
    assert page["results"] == typed and "fts_index" not in page
    form = {"type": "message", "store_id": 7}
    assert tools._add_word_forms(page, {"results": [form], "total_results": 20, "fts_index": "stem"}, [])
    assert (page["results"], page["total_results"]) == ([typed[0], form, typed[1]], 20)


def test_a_hit_as_typed_keeps_other_forms_off_the_page(engine):
    engine.ingest([dict(role="user", content="two invoices are open", timestamp=20.0)])
    page = grep(engine, "invoices")
    assert len(page["results"]) == 1 and "retried" not in page


@pytest.mark.parametrize("query", ["invoices", "Which invoices did we pay?"])
def test_the_second_time_the_stored_answer_does_not_hide_the_message(engine, query):
    """The first answer repeats the question, so it is found as typed; it is only a copy and stands last."""
    messages = [dict(role="user" if i % 2 == 0 else "assistant", content=text, timestamp=1.0 + i) for i, text in enumerate(TEXTS)]
    pages = []
    for number in range(3):
        answer = engine.handle_tool_call("lcm_grep", {"query": query})
        pages.append(json.loads(answer)["results"])
        call = {"id": f"call_{number}", "type": "function", "function": {"name": "lcm_grep", "arguments": json.dumps({"query": query})}}
        messages += [dict(role="assistant", content="", tool_calls=[call], timestamp=20.0 + 2 * number),
                     dict(role="tool", name="lcm_grep", tool_name="lcm_grep", tool_call_id=call["id"], content=answer, timestamp=21.0 + 2 * number)]
        engine.ingest(messages)
    own = [[tools.is_own_answer(hit) for hit in page] for page in pages]
    assert all(1 in [hit["store_id"] for hit in page] for page in pages) and [any(row) for row in own] == [False, True, True]
    assert all(row == sorted(row) for row in own)


@pytest.mark.parametrize("query", ["invoices", "Which invoices did we pay?", "invoices pay"])
def test_the_question_of_the_running_turn_does_not_hide_the_message(engine, query):
    """Hermes sends the chat with the call, so the question itself is stored and found as typed."""
    chat = [dict(role="user" if i % 2 == 0 else "assistant", content=text, timestamp=1.0 + i) for i, text in enumerate(TEXTS)]
    question = dict(role="user", content="Which invoices did we pay?", timestamp=50.0)
    for live in ([*chat, question], [question]):  # with and without the old messages in front of the model
        page = json.loads(engine.handle_tool_call("lcm_grep", {"query": query}, messages=live))
        found = [hit["store_id"] for hit in page["results"]]
        assert engine._store.get(found[0])["content"] == question["content"] and 1 in found
        assert (page["retried"], page["fts_index"]) == ("any_term", "stem")
    assert len(grep(engine, query)["results"]) == 1 and "retried" not in grep(engine, query)  # a call without the chat


def test_a_long_question_stays_in_front_of_shorter_messages(engine):
    engine.ingest([dict(role="user", content="pay pay pay", timestamp=40.0)])
    question = dict(role="user", content="Which invoices did we pay" + " or something like that" * 30, timestamp=50.0)
    page = json.loads(engine.handle_tool_call("lcm_grep", {"query": "invoices pay"}, messages=[question]))
    assert engine._store.get(page["results"][0]["store_id"])["content"] == question["content"] and len(page["results"]) > 1


def test_a_message_the_model_does_not_read_counts_as_found(engine):
    engine.ingest([dict(role="user", content=text, timestamp=30.0 + i) for i, text in enumerate(("two invoices are open", "Any invoices?"))])
    before = grep(engine, "invoices")
    live = [dict(role="user", content="Any invoices?", timestamp=31.0)]
    assert json.loads(engine.handle_tool_call("lcm_grep", {"query": "invoices"}, messages=live)) == before


QUESTION = dict(role="user", content="Which invoices did we pay?", timestamp=50.0)


def ask(engine, query, live=(QUESTION,), **args):
    return json.loads(engine.handle_tool_call("lcm_grep", {"query": query, **args}, messages=[dict(message) for message in live]))


def store_answers(engine, *contents):
    return engine._store.append_batch(engine.current_session_id, [
        dict(role="tool", tool_name="lcm_recall", tool_call_id=f"own{i}", content=content) for i, content in enumerate(contents)])


def test_an_own_answer_on_the_page_stays_when_the_search_goes_on(engine):
    engine.ingest([dict(role="user", content=f"spare number {i}", timestamp=60.0 + i) for i in range(12)])
    fact = store_answers(engine, json.dumps({"hits": [{"snippet": "the spare key for the shed is under the stone"}]}))[0]
    page = ask(engine, "spare key shed", [dict(role="user", content="where is the spare key for the shed", timestamp=90.0)])
    assert page["retried"] == "any_term" and len(page["results"]) == page["limit"] and page["results"][-1]["store_id"] == fact


@pytest.mark.parametrize("number", [3, 15])
def test_any_number_of_own_answers_does_not_end_the_search(engine, number):
    store_answers(engine, *(json.dumps({"query": "invoices", "number": i}) for i in range(number)))
    page = ask(engine, "invoices")
    assert [hit["store_id"] for hit in page["results"][1:2]] == [1]
    own = [tools.is_own_answer(hit) for hit in page["results"]]
    assert any(own) and own == sorted(own)


@pytest.mark.parametrize("number, goes_on", [(4, True), (12, True), (30, False)])
@pytest.mark.parametrize("query, message", [("invoices", TEXTS[0]), ("invoices topic", "one topic for March"),
                                            ('invoices "topic"', "one topic for March")])  # quoted: no other forms
def test_a_page_full_of_read_messages_does_not_end_the_search(engine, number, goes_on, query, message):
    """With 5 places 20 matches are read; what waits behind those is unknown, and then the page stays."""
    engine.ingest([dict(role="user", content="one topic for March", timestamp=40.0)])
    live = [dict(role="assistant" if i % 2 else "user", content=f"invoices topic {i}" + " and more" * 30, timestamp=60.0 + i)
            for i in range(number)]
    page = ask(engine, query, live, limit=5)
    found = [engine._store.get(hit["store_id"])["content"] for hit in page["results"]]
    assert len(found) == 5 and found[0].startswith("invoices topic")
    assert ("retried" in page, message in found) == (goes_on, goes_on)


@pytest.mark.parametrize("case", ["a message stored twice", "an own answer of a subagent"])
def test_a_match_that_a_cut_search_did_not_reach_keeps_the_page(engine, monkeypatch, case):
    session = engine.current_session_id
    engine._store.append(session, {"role": "user", "content": "the unread invoices of last year"})
    live = [dict(role="user", content=f"invoices topic {i}", timestamp=60.0 + i, observed_at=1_700_000_000.0 + i)
            for i in range(19 if case == "a message stored twice" else 25)]
    engine._store.append_batch(session, live)
    if case == "a message stored twice":
        engine._store.append_batch(session, live[-1:])
    else:
        monkeypatch.setattr(type(engine._store), "session_lineage_descendants", lambda _self, _session, limit=64: ["child"])
        engine._store.append_batch("child", [dict(role="tool", tool_name="lcm_grep", tool_call_id="c", content='{"query": "invoices"}')])
    page = json.loads(tools.lcm_grep({"query": "invoices", "limit": 5}, engine=engine, live_messages=live))
    assert len(page["results"]) == 5 and "retried" not in page


def test_a_limit_that_was_too_large_is_still_named(engine):
    page = ask(engine, "invoices pay", limit=500)
    assert (page["retried"], page["limit"], page["limit_clamped_from"]) == ("any_term", 200, 500)


def test_with_an_order_by_date_the_read_messages_stay_together(engine):
    live = [dict(role="assistant" if i % 2 else "user", content=f"invoices topic {i}", timestamp=60.0 + i) for i in range(3)]
    engine.ingest([dict(role="user", content=f"one topic {i}", timestamp=40.0 + i) for i in range(3)])
    page = ask(engine, "invoices topic", live, sort="recency")
    found = [engine._store.get(hit["store_id"])["content"] for hit in page["results"]]
    assert found == ["invoices topic 2", "invoices topic 1", "invoices topic 0", "one topic 2", "one topic 1", "one topic 0"]


def test_the_same_question_in_another_chat_counts_as_found(engine):
    engine._store.append("older", {"role": "user", "content": QUESTION["content"]}, conversation_id="older")
    assert "retried" not in ask(engine, "invoices", session_scope="all")
    assert ask(engine, "invoices")["retried"] == "any_term"


def test_an_order_by_date_is_not_mixed_with_other_forms(engine):
    assert "retried" not in ask(engine, "invoices", sort="recency")


def test_saved_outputs_beside_the_question_stay_separate_hits(engine):
    folder = tools.get_large_output_storage_dir(engine._config, hermes_home=engine._hermes_home, create=True)
    for i, text in enumerate(("the invoices list", "pay slips for all", "we pay invoices monthly")):
        (folder / f"p{i}.json").write_text(json.dumps({
            "kind": "tool_result", "role": "tool", "tool_call_id": f"p{i}", "session_id": engine.current_session_id, "content": text,
            "created_at": i + 1, "content_chars": len(text), "content_bytes": len(text)}))
    page = ask(engine, "invoices pay which", content_scope="both")
    assert {hit.get("ref") for hit in page["results"]} >= {"p0.json", "p1.json", "p2.json"}


def test_a_try_with_any_of_the_words_that_takes_too_long_leaves_the_page_and_says_so(engine, monkeypatch):
    ask(engine, "zzqx")  # stores the question
    plain = grep(engine, "invoices pay")
    search = tools._lcm_grep_full_text

    def slow(args, **kwargs):
        if args.get("_grep_any_term"):
            kwargs["engine"]._store._conn.execute(
                "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT COUNT(*) FROM n").fetchone()
        return search(args, **kwargs)

    monkeypatch.setattr(tools, "_lcm_grep_full_text", slow)
    monkeypatch.setattr(tools, "_LCM_GREP_ANY_TERM_S", 0.2)
    cut = ask(engine, "invoices pay")
    assert next(iter(cut)) == "incomplete" and "any of the words was cut off" in cut.pop("incomplete")
    assert cut == plain and len(cut["results"]) == 1


def test_a_try_with_any_of_the_words_that_fails_leaves_the_page_and_says_so(engine, monkeypatch):
    ask(engine, "zzqx")  # stores the question
    plain, search = grep(engine, "invoices pay"), type(engine._store).search

    def broken(store, query, *args, **kwargs):
        if " OR " in query:
            raise sqlite3.DatabaseError("database disk image is malformed")
        return search(store, query, *args, **kwargs)

    monkeypatch.setattr(type(engine._store), "search", broken)
    failed = ask(engine, "invoices pay")
    assert next(iter(failed)) == "incomplete" and "any of the words was cut off" in failed.pop("incomplete")
    assert failed == plain and len(failed["results"]) == 1


def test_a_chat_that_cannot_be_compared_leaves_the_plain_answer(engine, monkeypatch):
    def locked(*_args):
        raise sqlite3.OperationalError("database is locked")
    ask(engine, "zzqx")  # stores the question
    monkeypatch.setattr(type(engine._store), "get", locked)
    page = ask(engine, "invoices")
    assert len(page["results"]) == 1 and "retried" not in page


def test_own_answers_stay_behind_the_forms_and_the_kept_one_stays_on_the_page():
    def hits(*ids, **more):
        return [{"type": "message", "store_id": i, "role": "tool", **more} for i in ids]
    own = {"tool_name": "lcm_grep"}
    kept = hits(9, **own)
    page = {"results": hits(1, 2) + kept, "total_results": 9, "limit": 3}
    without = dict(page)
    assert not tools._add_word_forms(dict(page), {"results": hits(8, **own), "total_results": 1, "fts_index": "stem"}, kept)
    assert tools._add_word_forms(page, {"results": hits(3, 4) + hits(8, **own), "total_results": 9, "fts_index": "stem"}, kept)
    assert [hit["store_id"] for hit in page["results"]] == [1, 3, 9]
    # An own answer that did not find the words makes room.
    assert tools._add_word_forms(without, {"results": hits(3, 4), "total_results": 9, "fts_index": "stem"}, [])
    assert [hit["store_id"] for hit in without["results"]] == [1, 3, 2]
    one = {"results": list(kept), "total_results": 1, "limit": 1}
    assert tools._add_word_forms(one, {"results": hits(3), "total_results": 1, "fts_index": "stem"}, kept)
    assert [hit["store_id"] for hit in one["results"]] == [3]
    small = {"results": hits(1) + hits(9, **own), "total_results": 2, "limit": 2}
    assert not tools._add_word_forms(small, {"results": hits(3), "total_results": 1, "fts_index": "stem"}, kept)  # no room beside the kept one
    assert [hit["store_id"] for hit in small["results"]] == [1, 9] and small["total_results"] == 2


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
        patch.setattr(tools, "_add_word_forms", lambda *_args: False)
        plain = engine.handle_tool_call("lcm_grep", {"query": query})

    def slow(args, **kwargs):
        if args.get("_messages_only"):
            # An endless statement on the connection of the search: only the deadline ends it.
            kwargs["engine"]._store._conn.execute(
                "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT COUNT(*) FROM n").fetchone()
        return search(args, **kwargs)

    monkeypatch.setattr(tools, "_lcm_grep_full_text", slow)
    monkeypatch.setattr(tools, "_LCM_GREP_WORD_FORMS_S", 0.2)
    cut = json.loads(engine.handle_tool_call("lcm_grep", {"query": query}))
    assert next(iter(cut)) == "incomplete" and "other forms of the words was cut off" in cut.pop("incomplete")
    assert cut == json.loads(plain)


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


def test_a_stemmed_index_that_cannot_be_read_is_named(engine):
    with_forms = grep(engine, "invoices")
    engine._store._conn.execute("DROP TABLE messages_fts_stem")
    engine._store._conn.commit()
    assert engine._store._stem_state() == "ready" and with_forms["results"]
    page = grep(engine, "invoices")
    assert next(iter(page)) == "incomplete" and "other forms of the words was cut off" in page["incomplete"]
    assert page["results"] == [] and not [key for key in page if key.startswith("_")]
    assert "incomplete" not in grep(engine, "invoice")


@pytest.mark.parametrize("args", [{}, {"exclude_current_session": True}])
def test_a_search_for_forms_that_finds_nothing_is_complete(engine, args):
    page = grep(engine, "zzqx", **args)
    assert page["results"] == [] and "incomplete" not in page


@pytest.mark.parametrize("sort", ["recency", "hybrid"])
@pytest.mark.parametrize("query", ["not invoices", "invoices invoices"])
def test_words_are_counted_as_typed(engine, sort, query):
    assert "fts_index" not in grep(engine, query, sort=sort)
    assert grep(engine, "invoices", sort=sort)["fts_index"] == "stem"


@pytest.mark.parametrize("query, args", [("invoices\tpaying", {}), ("invoices\npaying", {}), ("invoices paying", {"sort": " Relevance "})])
def test_other_spaces_and_spellings_change_nothing(engine, query, args):
    assert grep(engine, query, **args)["results"] == grep(engine, "invoices paying")["results"] != []


def test_a_question_sorted_by_relevance_in_capitals_mixes_like_relevance(engine):
    live = [dict(role="user", content=f"invoices topic {i}", timestamp=60.0 + i) for i in range(4)]
    engine.ingest([dict(role="user", content="one topic for March", timestamp=40.0)])
    pages = [ask(engine, "invoices topic", live, limit=4, sort=sort) for sort in ("relevance", "Relevance")]
    assert pages[0]["results"] == pages[1]["results"] and len({hit["store_id"] for hit in pages[1]["results"]} & {1, 8}) > 0


def test_the_question_an_own_answer_and_a_summary_stand_on_one_page(engine):
    own = store_answers(engine, json.dumps({"hits": [{"snippet": "the spare key for the shed is under the stone"}]}))[0]
    node = engine._dag.add_node(SummaryNode(session_id=engine.current_session_id, depth=0, summary="shed maintenance", token_count=5,
                                            source_token_count=9, source_ids=[1], source_type="messages", created_at=1.0))
    page = ask(engine, "spare key shed", [dict(role="user", content="Where is the spare key for the shed?", timestamp=90.0)])
    assert node in [hit.get("node_id") for hit in page["results"]] and page["results"][-1]["store_id"] == own
    assert page["results"][0]["role"] == "user" and len(page["results"]) == 3


def test_a_message_that_the_assistant_repeats_still_counts_as_found(engine):
    """The model reads the words, but from the assistant: who said them first stands only in the store."""
    repeated = dict(role="assistant", content=TEXTS[0], timestamp=40.0)
    page = ask(engine, "invoice Marten", [repeated])
    assert sorted(engine._store.get(hit["store_id"])["role"] for hit in page["results"]) == ["assistant", "user"]
    assert "retried" not in page and "fts_index" not in page


def test_the_question_behind_openais_compaction_does_not_hide_the_message(engine):
    sealed = dict(role="assistant", content="Noted.", timestamp=40.0,
                  codex_reasoning_items=[{"type": "compaction", "encrypted_content": "sealed"}])
    assert ask(engine, "invoices", [sealed, QUESTION])["fts_index"] == "stem"
    assert "fts_index" not in ask(engine, "invoices", [QUESTION, sealed])  # before the item: the model may not read it


@pytest.mark.parametrize("message, query, text", [("The invoice was paid", "invoices", "all invoices of March"),
                                                  ("key number 4", "spare key", "the spare key")])
def test_the_marks_go_with_the_last_hit_they_stand_for(archive, message, query, text):  # noqa: F811
    archive.store.append("old", {"role": "user", "content": message})
    archive.save("other", "padding " * 1700 + text)
    page = hermes_grep(archive, query=query, limit=2)
    assert [hit["type"] for hit in page["results"]] == ["externalized", "message"]
    assert (page["retried"], page["sort"], "fts_index" in page) == ("any_term", "relevance", query == "invoices")
    page = hermes_grep(archive, query=query, limit=1)
    assert [hit["type"] for hit in page["results"]] == ["externalized"]
    assert not {"retried", "fts_index"} & page.keys() and page["sort"] == "recency"


def test_a_page_of_saved_outputs_alone_is_no_wider_page(archive):  # noqa: F811
    """The wider try found only the question again, and the files take its place."""
    question = {"role": "user", "content": "where is the spare key"}
    archive.store.append("now", question)
    files = [archive.save(session, "padding " * 1700 + "the spare key lies there")[0] for session in ("older", "newer")]
    page = hermes_grep(archive, query="spare key", limit=2, live_messages=[question])
    assert {hit.get("ref") for hit in page["results"]} == set(files) and page["total_results"] == 3
    assert not {"retried", "fts_index"} & page.keys() and page["sort"] == "recency"
