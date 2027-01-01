"""lcm_grep looks for the name in "Kit's", not for a word "s" beside it."""

import json

import pytest

from hermes_lcm.dag import SummaryNode
from hermes_lcm.search_query import agent_grep_operands
from tests.harness import engine_context

TEXTS = ("Kit has the spare key", "Kit's bag is in the loft", "It's raining again", "That's fine, let's go",
         "Raise the 5 s timeout", "O'Brien called")


@pytest.fixture
def engine(tmp_path):
    with engine_context(tmp_path, window=128000, conversation_id="conv", embeddings_enabled=False) as engine:
        engine.ingest([dict(role="user" if i % 2 == 0 else "assistant", content=text, timestamp=1.0 + i)
                       for i, text in enumerate(TEXTS)])
        yield engine


def found(engine, query):
    page = json.loads(engine.handle_tool_call("lcm_grep", {"query": query}))
    assert "error" not in page
    return {TEXTS[hit["store_id"] - 1] for hit in page["results"] if hit["type"] == "message"}


@pytest.mark.parametrize("query", ["Kit's", "Kit\u2019s", "KIT'S", "(Kit's)", "Kit's OR Marten's", "\"Kit's"])
def test_a_name_with_an_s_finds_every_message_about_it(engine, query):
    assert found(engine, query) == {TEXTS[0], TEXTS[1]}


def test_a_name_that_is_not_stored_finds_nothing(engine):
    assert found(engine, "Raj's") == set()


@pytest.mark.parametrize("query, texts", [
    ('"Kit\'s bag"', {TEXTS[1]}), ("timeout 5 s", {TEXTS[4]}), ("O'Brien", {TEXTS[5]}), ("Kit's loft", {TEXTS[1]})])
def test_the_rest_of_a_query_stays_as_typed(engine, query, texts):
    assert found(engine, query) == texts


def test_somethings_up_is_not_pushed_out_by_newer_messages(engine):
    engine.ingest([dict(role="user", content=text, timestamp=20.0 + i) for i, text in enumerate(
        ("Something's up with the lift", *(f"We set something up in room {i}" for i in range(12))))])
    page = json.loads(engine.handle_tool_call("lcm_grep", {"query": "something's up"}))
    assert [hit["store_id"] for hit in page["results"] if hit["type"] == "message"] == [len(TEXTS) + 1]


def test_a_summary_is_found_the_same_way(engine):
    engine._dag.add_node(SummaryNode(session_id=engine._session_id, depth=0, summary="Kit keeps the ladder",
                                     token_count=4, source_token_count=4, source_ids=[1], source_type="messages",
                                     created_at=10.0, earliest_at=1.0, latest_at=1.0))
    page = json.loads(engine.handle_tool_call("lcm_grep", {"query": "Kit's ladder"}))
    assert [hit["type"] for hit in page["results"]] == ["summary"]


@pytest.mark.parametrize("query, operands", [
    ("Tess' key", ["Tess", "key"]), ("Mary-Ann's", ["Mary", "Ann"]), ("O'Brien's", ["O", "Brien"]),
    ("IT's laptop", ["IT", "laptop"]), ("\u0418\u043b\u044c\u044f\u0301's", ["\u0418\u043b\u044c\u044f\u0301"]),
    # as before
    ("it's", ["it", "s"]), ("That\u2019s", ["That", "s"]), ("l'ami", ["l", "ami"]), ("user's_id", ["user", "s", "id"]),
    ("don't call", ["don", "t", "call"]), ("the kids' room", ["the", "kids", "room"]), ("'s", ["s"]), ("IT'S", ["IT", "S"]), ("something's up", ["something", "s", "up"]),
    ('"Kit\'s bag" Raj\'s', ['"Kit\'s bag"', "Raj"]), ("Kit's\"", ["Kit"]), ("Kit's* bag", ["Kit*", "bag"])])
def test_what_is_searched_for(query, operands):
    assert agent_grep_operands(query)[2] == operands
