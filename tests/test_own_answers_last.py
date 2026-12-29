"""An earlier answer of one of LCM-X's own tools never takes a place from what it was found in."""

import json
from copy import deepcopy

import pytest

from hermes_lcm import expand_query_tools, store as store_module, tools
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryNode
from hermes_lcm.engine import LCMEngine
from hermes_lcm.externalize import extract_externalized_ref
from hermes_lcm.search_query import agent_grep_operands
from hermes_lcm.store import _own_answer_sql, is_own_answer
from hermes_lcm.tool_registry import TOOL_REGISTRY
from tests.test_issue_2225_reader_payload_search import TOKEN, archive, payload_hits  # noqa: F401 - pytest fixture
from tests.test_issue_3661_saved_outputs_all_chats import grep as hermes_grep
from tests.test_lcm_recall import CURRENT, MockProvider, _seed_chunk_vectors, _seed_summary_vectors, recall_engine  # noqa: F401

FACT = {
    "en": "The spare key for the shed lies under the blue stone near the gate",
    "ru": "Секретный ключ от сарая лежит под синим камнем у ворот",
}
ASKED = {
    "en": ["key shed", "where is the spare key", "blue stone key", "key shed gate", "what lies under the stone",
           "shed key stone", "spare key gate", "stone near the gate", "key under stone", "shed gate"],
    "ru": ["ключ сарая", "где лежит ключ от сарая", "синим камнем ключ", "ключ сарая ворот", "что лежит под камнем",
           "сарая ключ камнем", "секретный ключ ворот", "камнем у ворот", "ключ под камнем", "сарая ворот"],
}


@pytest.fixture
def engine(tmp_path):
    made = LCMEngine(config=LCMConfig(database_path=str(tmp_path / "lcm.db"), embeddings_enabled=False),
                     hermes_home=str(tmp_path / "home"))
    yield made
    made.shutdown()


def letters(answer):
    """The answer with its real letters instead of codes, so that a word search can find Russian in it."""
    return json.dumps(json.loads(answer), ensure_ascii=False)


def talk(engine, facts, questions, tools=("lcm_recall",), prefix=""):
    """One chat as Hermes sends it: the facts, then one tool call per question, answered by the real tool."""
    messages = []
    for fact in facts:
        messages += [{"role": "user", "content": fact}, {"role": "assistant", "content": "Noted."}]
    engine.handle_tool_call("lcm_status", {}, messages=deepcopy(messages))
    for number, question in enumerate(questions):
        name = tools[number % len(tools)]
        answer = engine.handle_tool_call(name, {"query": question}, messages=deepcopy(messages))
        call = {"id": f"call_{number}", "type": "function",
                "function": {"name": prefix + name, "arguments": json.dumps({"query": question}, ensure_ascii=False)}}
        messages += [
            {"role": "user", "content": f"Request number {number}."},
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "name": prefix + name, "tool_name": prefix + name, "tool_call_id": call["id"],
             "content": letters(answer)},
            {"role": "assistant", "content": f"Done with number {number}."},
        ]
        engine.handle_tool_call("lcm_status", {}, messages=deepcopy(messages))
    return messages


def ask(engine, tool, query, messages=None, **args):
    kwargs = {} if messages is None else {"messages": deepcopy(messages)}
    answer = json.loads(engine.handle_tool_call(tool, {"query": query, **args}, **kwargs))
    assert "error" not in answer and not answer.get("timeout"), answer
    return answer.get("hits", answer.get("results"))


def place(engine, hits, fact):
    contents = [engine._store.get(hit["store_id"])["content"] if hit.get("store_id") else None for hit in hits]
    return contents.index(fact) + 1 if fact in contents else None


@pytest.mark.parametrize("language", ["en", "ru"])
@pytest.mark.parametrize("earlier", [0, 4, 8, 10, 20])
def test_the_message_stands_first_however_often_it_was_looked_up(engine, language, earlier):
    fact = FACT[language]
    engine.on_session_start("now", conversation_id="now", context_length=200_000)
    messages = talk(engine, [fact], [ASKED[language][number % 10] for number in range(earlier)], ("lcm_recall", "lcm_grep"))
    seen = {}
    for tool in ("lcm_recall", "lcm_grep"):
        for live in (None, messages):
            seen[tool, live is not None] = [place(engine, ask(engine, tool, question, live), fact) for question in ASKED[language]]
    assert all(set(places) == {1} for places in seen.values()), seen


@pytest.mark.parametrize("prefix", ["", "mcp__lcm-x__", "mcp_lcm_"])
def test_earlier_answers_from_another_chat_stand_behind_the_message_too(engine, prefix):
    engine.on_session_start("first", conversation_id="first", context_length=200_000)
    talk(engine, [FACT["en"]], [])
    engine.on_session_start("second", conversation_id="second", context_length=200_000)
    talk(engine, ["Something else."], ASKED["en"] * 2, ("lcm_recall",), prefix)
    engine.on_session_start("third", conversation_id="third", context_length=200_000)
    for question in ASKED["en"]:
        assert place(engine, ask(engine, "lcm_recall", question), FACT["en"]) == 1
        assert place(engine, ask(engine, "lcm_grep", question, session_scope="all"), FACT["en"]) == 1


CHINESE = "备用钥匙在大门旁边的蓝色石头下面"


def crowd(engine, count, text, session="now", name="lcm_recall"):
    """``count`` own answers that hold ``text`` word for word, each a little longer than the last."""
    return engine._store.append_batch(session, [
        {"role": "tool", "tool_name": name, "tool_call_id": f"own_{number}",
         "content": json.dumps({"query": text, "hits": [{"snippet": text}], "number": number}, ensure_ascii=False)}
        for number in range(count)])


@pytest.mark.parametrize("sort", ["recency", "relevance", "hybrid"])
@pytest.mark.parametrize("query, text, count", [("key shed", FACT["en"], 200), ("key shed", FACT["en"], 1000), ("蓝色石头", CHINESE, 1000)])
def test_the_message_is_found_behind_any_number_of_own_answers(engine, monkeypatch, sort, query, text, count):
    engine.on_session_start("now", conversation_id="now", context_length=200_000)
    message, = engine._store.append_batch("now", [{"role": "user", "content": f"{text}. {'More words follow. ' * 20}"}])
    own = set(crowd(engine, count, text))
    kept = []
    real = store_module._fetch_rank_first_rows
    monkeypatch.setattr(store_module, "_fetch_rank_first_rows", lambda *a, **k: kept.append(real(*a, **k)) or kept[-1])
    hits = ask(engine, "lcm_grep", query, sort=sort)
    assert hits[0]["store_id"] == message and len(hits) == 10
    assert {hit["store_id"] for hit in hits[1:]} <= own and {hit["tool_name"] for hit in hits[1:]} == {"lcm_recall"}
    hits = ask(engine, "lcm_recall", query)
    assert hits[0]["store_id"] == message and len(hits) == 8


def test_enough_messages_leave_own_answers_unread(engine, monkeypatch):
    engine.on_session_start("now", conversation_id="now", context_length=200_000)
    messages = set(engine._store.append_batch("now", [
        {"role": "user", "content": f"{FACT['en']}. {'More words follow. ' * (20 + number)}"} for number in range(300)]))
    crowd(engine, 300, FACT["en"])
    fetched = []
    real = store_module._fetch_rank_first_rows
    monkeypatch.setattr(store_module, "_fetch_rank_first_rows", lambda *a, **k: fetched.append(real(*a, **k)) or fetched[-1])
    for tool, args in (("lcm_recall", {}), ("lcm_grep", {"sort": "relevance"})):
        assert {hit["store_id"] for hit in ask(engine, tool, "key shed", **args)} <= messages
        rows = fetched.pop()  # not None: the ranked search answered without the full statement
        assert len(rows) >= 40 and {row[0] for row in rows} <= messages


@pytest.mark.parametrize("query, text", [("key shed", FACT["en"]), ("蓝色石头", CHINESE)])
def test_own_answers_come_when_nothing_else_does_and_when_asked_for(engine, query, text):
    engine.on_session_start("now", conversation_id="now", context_length=200_000)
    engine._store.append("now", {"role": "user", "content": "Nothing about it here."})
    other = engine._store.append("now", {"role": "tool", "tool_name": "terminal", "content": f"terminal: {text}"})
    unnamed = engine._store.append("now", {"role": "tool", "content": f"unnamed: {text}"})
    own = crowd(engine, 3, text)
    newest_first = [*reversed(own), unnamed, other]
    for sort in ("recency", "relevance"):
        found = [hit["store_id"] for hit in ask(engine, "lcm_grep", query, sort=sort)]
        assert set(found[:2]) == {other, unnamed} and set(found[2:]) == set(own)
    hits = ask(engine, "lcm_grep", query, role="tool")
    assert [hit["store_id"] for hit in hits] == newest_first and not any("tool_name" in hit for hit in hits)
    engine._store._conn.execute("DELETE FROM messages WHERE store_id IN (?, ?)", (other, unnamed))
    engine._store._conn.commit()
    for tool in ("lcm_grep", "lcm_recall"):
        assert {hit["store_id"] for hit in ask(engine, tool, query)} == set(own)
    loaded = json.loads(engine.handle_tool_call("lcm_load_session", {"session_id": "now"}))
    assert set(own) <= {row["store_id"] for row in loaded["messages"]}
    engine._store.append_batch("now", [
        {"role": "tool", "tool_name": "terminal", "content": f"terminal {number}: {text}"} for number in range(300)])
    newer = crowd(engine, 12, text)  # behind more than one fetch holds, if they went last
    assert [hit["store_id"] for hit in ask(engine, "lcm_grep", query, role="tool")] == newer[:-11:-1]


def test_a_question_an_own_answer_repeats_is_still_asked_with_any_of_its_words(engine):
    engine.on_session_start("now", conversation_id="now", context_length=200_000)
    engine._store.append("now", {"role": "user", "content": FACT["en"]})
    question = "where did I leave the spare key"
    before = json.loads(engine.handle_tool_call("lcm_grep", {"query": question}))
    crowd(engine, 1, question)
    after = json.loads(engine.handle_tool_call("lcm_grep", {"query": question}))
    assert before["retried"] == after["retried"] == "any_term"
    assert before["results"] == after["results"][:1] and len(after["results"]) == 2
    all_words = engine._store.append("now", {"role": "user", "content": question})
    enough = json.loads(engine.handle_tool_call("lcm_grep", {"query": question}))
    assert [hit["store_id"] for hit in enough["results"]][0] == all_words and "retried" not in enough


def test_the_only_row_with_every_word_keeps_the_last_place_when_it_is_an_own_answer(engine):
    engine.on_session_start("old", conversation_id="old", context_length=200_000)
    engine._store.append("old", {"role": "user", "content": FACT["en"]})
    engine.on_session_start("now", conversation_id="now", context_length=200_000)
    others = engine._store.append_batch("now", [{"role": "user", "content": f"key number {number}"} for number in range(12)])
    own = crowd(engine, 3, FACT["en"])  # found in the other chat, which this search does not read
    hits = ask(engine, "lcm_grep", "spare key shed")
    assert len(hits) == 10 and {hit["store_id"] for hit in hits[:9]} <= set(others) and hits[9]["store_id"] in own
    assert ask(engine, "lcm_grep", "spare key shed", limit=1)[0]["store_id"] in others
    for _ in range(12):  # answers that only repeat the question do not take that place
        engine._store.append("now", {"role": "tool", "tool_name": "lcm_grep", "content": json.dumps(
            {"query": "spare key shed", "results": [{"snippet": "key number 3"}]})})
    crowd(engine, 5, "key")
    for sort in ("relevance", "hybrid", None):
        hits = ask(engine, "lcm_grep", "spare key shed", limit=20, **({"sort": sort} if sort else {}))
        assert set(own) & {hit["store_id"] for hit in hits} and not any("_found" in hit for hit in hits)


@pytest.mark.parametrize("sort", ("relevance", "recency", "hybrid", None))
def test_an_own_answer_that_found_nothing_costs_no_message_its_place(engine, sort):
    engine.on_session_start("now", conversation_id="now", context_length=200_000)
    others = engine._store.append_batch("now", [{"role": "user", "content": f"key number {number}"} for number in range(12)])
    empty = engine._store.append("now", {"role": "tool", "tool_name": "lcm_grep", "content": json.dumps(
        {"query": "spare key shed", "results": []})})
    args = {"sort": sort} if sort else {}
    for limit in (1, 2, 10, 12):
        hits = [hit["store_id"] for hit in ask(engine, "lcm_grep", "spare key shed", limit=limit, **args)]
        assert len(hits) == limit and set(hits) <= set(others), limit
    hits = [hit["store_id"] for hit in ask(engine, "lcm_grep", "spare key shed", limit=20, **args)]
    assert set(hits[:12]) == set(others) and hits[12:] == [empty]


@pytest.mark.parametrize("query, answer, found", [
    ("spare key", {"names_searched": ["spare key", "shed"], "mention_count": 0, "sessions": []}, False),
    ("spare key", {"names_searched": ["Ann"], "sessions": [{"snippets": ["the >>>spare<<< key"]}]}, True),
    ("cat dog", {"query": "cat dog", "results": [{"snippet": "concatenate dog"}]}, False),
    ("cat dog", {"query": "cat dog", "results": [{"snippet": "a dog\nCat"}]}, True),
    ("session limit", {"query": "session limit", "session_scope": "current", "results": [], "limit": 10}, False),  # only names
    ("session limit", {"limit": 10, "results": [{"session_id": "s1", "snippet": "a new session"}]}, False),
    ("session limit", {"limit": 10, "results": [{"session_id": "s1", "snippet": "session: the limit is 5"}]}, True),
    ("archive retention", {"limit": 10, "results": [{"snippet": 'Choose "Archive": retention is 30 days.'}]}, True),
    ("max_tokens 4096", {"limit": 10, "results": [{"snippet": '{"temperature": 0.7, "max_tokens": 4096}'}]}, True),
    ("max_tokens 4096", {"query": '{"max_tokens":4096}', "results": [{"snippet": 'we set {"max_tokens":4096}'}]}, True),
    ("max_tokens 4096", {"prompt": '{"max_tokens":4096}', "results": [{"snippet": 'we set {"max_tokens":4096}'}]}, True),
    ("max_tokens 4096", {"query": '{"max_tokens":4096}', "results": [{"snippet": "nothing of that"}]}, False),
    ("archive limit", {"limit": 10, "results": [{"snippet": 'Choose "Archive": retention is 30 days.'}]}, False),
    ("invoices dog", {"query": "invoices dog", "results": [{"snippet": "one invoice of the dog"}]}, True),
    ("invo* dog", {"query": "invo* dog", "results": [{"snippet": "one invoice of the dog"}]}, True),
    ("organiz* shed", {"query": "organiz* shed", "results": [{"snippet": "the organization of the shed"}]}, True),
    ("reports notes", {"query": "reports notes", "results": [{"snippet": "C:\\reports\\notes"}]}, True),
    ('"spare keys" shed', {"query": "spare keys shed", "results": [{"snippet": "the spare key is in the shed"}]}, False),
    ('"spare key" shed', {"query": "spare key shed", "results": [{"snippet": "the key is spare, in the shed"}]}, False),
    ('"spare key" shed', {"query": "spare key shed", "results": [{"snippet": "the spare key is in the shed"}]}, True),
])
def test_an_own_answer_found_the_words_only_when_its_hits_hold_them_as_words(query, answer, found):
    text = json.dumps(answer)
    wrapped = json.dumps({"result": text})  # as an MCP client wraps it
    for content in (text, wrapped, f"<note>\n{wrapped}\n</note>", text[:-1], wrapped[:-2]):  # the last two are cut off
        assert tools._found_every_word(content, agent_grep_operands(query)[2]) is found, content


def test_an_empty_answer_whose_field_names_match_costs_no_message_its_place(engine):
    engine.on_session_start("now", conversation_id="now", context_length=200_000)
    talk(engine, ["Something else."], ["session limit"], ("lcm_grep",))
    messages = engine._store.append_batch("now", [{"role": "user", "content": f"The session number {n} went well."} for n in range(10)])
    assert {hit["store_id"] for hit in ask(engine, "lcm_grep", "session limit")} == set(messages)


def test_a_word_in_quotes_in_an_earlier_answer_keeps_its_place(engine):
    engine.on_session_start("now", conversation_id="now", context_length=200_000)
    shown = json.dumps({"query": "x", "limit": 10, "results": [{"snippet": 'Choose "Archive": retention is 30 days.'}]})
    own = engine._store.append("now", {"role": "tool", "tool_name": "lcm_grep", "tool_call_id": "c1", "content": shown})
    engine._store.append_batch("now", [{"role": "user", "content": f"retention number {n}"} for n in range(2)])
    hits = ask(engine, "lcm_grep", "archive retention", sort="recency", limit=2)
    assert len(hits) == 2 and hits[-1]["store_id"] == own


def test_an_own_answer_that_cannot_be_checked_has_not_found_the_words(monkeypatch):
    def refused(*_args):
        raise tools.sqlite3.OperationalError("out of memory")
    assert tools._found_every_word("the spare key", ["spare", "key"])
    monkeypatch.setattr(tools.sqlite3, "connect", refused)
    assert not tools._found_every_word("the spare key", ["spare", "key"])


@pytest.mark.parametrize("name", ["lcm_expand", "mcp__lcm-x__lcm_expand"])
def test_an_opened_saved_output_is_found_like_the_output_itself(engine, name):
    """The store holds only a stub of a saved output, so what ``lcm_expand`` opened is the one row with its text."""
    engine.on_session_start("now", conversation_id="now", context_length=200_000)
    stub = engine._store.append("now", {"role": "tool", "tool_name": "terminal", "tool_call_id": "call_1",
                                        "content": "line of a log\n" * 6000 + "error: zirconium valve failed\n" + "line of a log\n" * 6000})
    ref = extract_externalized_ref(engine._store.get(stub)["content"])
    opened = engine.handle_tool_call("lcm_expand", {"externalized_ref": ref, "max_tokens": 400, "content_offset": 83_500})
    assert "zirconium valve failed" in opened
    only = engine._store.append("now", {"role": "tool", "tool_name": name, "tool_call_id": "call_2",
                                        "content": opened if name == "lcm_expand" else json.dumps({"result": opened})})
    engine._store.append_batch("now", [{"role": "user", "content": f"The valve number {number}."} for number in range(12)])
    crowd(engine, 2, "zirconium valve failed")
    for tool in ("lcm_grep", "lcm_recall"):
        assert ask(engine, tool, "zirconium valve failed")[0]["store_id"] == only


def test_the_kept_place_survives_the_same_question_asked_again_and_again(engine):
    engine.on_session_start("now", conversation_id="now", context_length=200_000)
    engine._store.append_batch("now", [{"role": "user", "content": f"The valve number {number}."} for number in range(12)])
    engine._store.append("now", {"role": "tool", "tool_name": "lcm_grep", "content": json.dumps(
        {"query": "error", "results": [{"type": "externalized", "snippet": "error: >>>zirconium<<< >>>valve<<< failed"}]})})
    for number in range(9):  # with ten newer answers to the same question the first try's page ends before it
        answer = engine.handle_tool_call("lcm_grep", {"query": "zirconium valve", **({"sort": "recency"} if number % 2 else {})})
        results = json.loads(answer)["results"]
        assert len(results) == 10 and "valve" in results[0]["snippet"], number
        assert "zirconium" in engine._store.get(results[-1]["store_id"])["content"], number
        engine._store.append("now", {"role": "tool", "tool_name": "lcm_grep", "content": answer})
    engine._store.append("now", {"role": "tool", "tool_name": "lcm_expand_query", "content": json.dumps(
        {"prompt": "zirconium valve failed", "answer": "Nothing was found."})})
    for question in ("zirconium valve failed", '"zirconium valve" failed'):
        rows = [engine._store.get(hit["store_id"]) for hit in ask(engine, "lcm_grep", question)]
        assert any(row["tool_name"] == "lcm_grep" and "failed" in row["content"] for row in rows), question
    engine._store.append_batch("now", [{"role": "user", "content": f"The pump number {number} failed."} for number in range(12)])
    kept = engine._store.get(ask(engine, "lcm_grep", '"zirconium valve" failed')[-1]["store_id"])
    assert kept["tool_name"] == "lcm_grep" and "failed" in kept["content"]


def test_an_id_that_only_an_own_answer_holds_is_searched_in_its_words(engine):
    engine.on_session_start("now", conversation_id="now", context_length=200_000)
    message = engine._store.append("now", {"role": "user", "content": "The run with number 4471 ended with an ERR line."})
    own = crowd(engine, 2, "ERR_4471")
    assert [hit["store_id"] for hit in ask(engine, "lcm_recall", "ERR_4471")][0] == message
    exact = engine._store.append("now", {"role": "user", "content": "It said ERR_4471."})
    found = [hit["store_id"] for hit in ask(engine, "lcm_recall", "ERR_4471")]
    assert found[0] == exact and set(found[1:]) <= set(own)


def by_meaning(monkeypatch):
    monkeypatch.setattr(tools, "resolve_provider", lambda *a, **k: MockProvider())


def add_summary(engine, text, sources, **fields):
    return engine._dag.add_node(SummaryNode(
        session_id=CURRENT, depth=0, summary=text, token_count=5, source_token_count=5, source_ids=sources,
        source_type="messages", created_at=1.0, **fields))


@pytest.mark.parametrize("sort", ["recency", "relevance", "hybrid"])
def test_a_summary_stands_before_an_own_answer_in_lcm_grep(recall_engine, sort):  # noqa: F811
    source = recall_engine._store.append(CURRENT, {"role": "user", "content": "unrelated"})
    node = add_summary(recall_engine, "They spoke about the kiln.", [source])
    crowd(recall_engine, 12, "kiln", CURRENT)
    hits = json.loads(tools.lcm_grep({"query": "kiln", "sort": sort}, engine=recall_engine))["results"]
    assert hits[0].get("node_id") == node and len(hits) == 10


def test_an_own_answer_does_not_take_the_first_place_from_a_summary_with_sort_hybrid(recall_engine):  # noqa: F811
    """A summary that holds the question better than every message goes first, also when an own answer repeats the question."""
    message = recall_engine._store.append(CURRENT, {"role": "user", "content": "The kiln stood there."})
    node = add_summary(recall_engine, "The kiln has an old lid.", [message])

    def first():
        return json.loads(tools.lcm_grep({"query": 'kiln OR "old lid"', "sort": "hybrid"}, engine=recall_engine))["results"][0]

    assert first().get("node_id") == node
    crowd(recall_engine, 1, "kiln, old lid", CURRENT)
    assert first().get("node_id") == node


def test_a_summary_and_a_message_stand_before_own_answers_in_hybrid_mode(recall_engine, monkeypatch):  # noqa: F811
    by_meaning(monkeypatch)
    source = recall_engine._store.append(CURRENT, {"role": "user", "content": "The oven in the shed."})
    node = add_summary(recall_engine, "The oven.", [source])
    others = [add_summary(recall_engine, f"The stove {number}.", [source]) for number in range(3)]
    _seed_summary_vectors(recall_engine, [(node, [1.0, 0.0]), *((other, [0.5, 0.5]) for other in others)])
    message = recall_engine._store.append(CURRENT, {"role": "user", "content": "kiln " + "and many other words " * 30})
    crowd(recall_engine, 12, "kiln", CURRENT)
    answer = json.loads(tools.lcm_grep({"query": "kiln", "mode": "hybrid"}, engine=recall_engine))
    assert answer["degraded_to_fts"] is False
    assert {(hit.get("node_id"), hit.get("store_id")) for hit in answer["results"][:2]} == {(node, None), (None, message)}
    assert {hit.get("node_id") for hit in answer["results"][2:5]} == set(others)


def test_summaries_and_messages_found_by_meaning_stand_before_own_answers(recall_engine, monkeypatch):  # noqa: F811
    """Own answers with vectors (``embedding_content_policy`` other than the default), nearest to the question."""
    by_meaning(monkeypatch)
    own = crowd(recall_engine, 12, "kiln", CURRENT)
    messages = [recall_engine._store.append("older", {"role": "user", "content": f"fact {number}"}) for number in range(6)]
    node = add_summary(recall_engine, "A summary.", [messages[0]])
    _seed_summary_vectors(recall_engine, [(node, [0.5, 0.5])])
    _seed_chunk_vectors(recall_engine, [
        (store_id, 0, 0, 5, [1.0, position / 100]) for position, store_id in enumerate([*own, *messages])])
    answer = json.loads(tools.lcm_recall({"query": "kiln"}, engine=recall_engine))
    assert set(answer["provenance"]["arms_run"]) == {"fts", "summary", "chunk"}
    found = [(hit["kind"], hit.get("node_id", hit.get("store_id"))) for hit in answer["hits"]]
    assert set(found[:7]) == {("summary", node), *(("message_excerpt", store_id) for store_id in messages)}
    assert found[7][0] == "message_excerpt" and found[7][1] in own
    assert not answer["provenance"].get("fts_anchor", {}).get("fired")


def test_own_answers_found_by_words_go_last_when_the_names_cannot_be_read(engine, monkeypatch):
    engine.on_session_start("old", conversation_id="old", context_length=200_000)
    message = engine._store.append("old", {"role": "user", "content": FACT["en"]})
    engine.on_session_start("now", conversation_id="now", context_length=200_000)
    crowd(engine, 5, FACT["en"])  # the boost of the current chat would put them first
    monkeypatch.setattr(tools, "duplicate_identity_rows", lambda *a, **k: {})
    assert ask(engine, "lcm_recall", "key shed")[0]["store_id"] == message


def test_own_answers_do_not_stand_behind_the_window_but_the_window_before_them(engine):
    engine.on_session_start("now", conversation_id="now", context_length=200_000)
    crowd(engine, 2, FACT["en"], "older")
    older = engine._store.append("older", {"role": "user", "content": FACT["en"] + ", as said before."})
    messages = talk(engine, [FACT["en"]], ASKED["en"][:3])
    found = ask(engine, "lcm_recall", "key shed", messages)
    contents = [engine._store.get(hit["store_id"]) for hit in found]
    assert found[0]["store_id"] == older and contents[1]["content"] == FACT["en"]
    assert [row["tool_name"] for row in contents[2:]] == ["lcm_recall"] * 5


def test_a_saved_output_of_another_tool_stands_before_own_answers(archive):  # noqa: F811
    for number in range(12):
        archive.store.append("asked", {"role": "tool", "tool_name": "mcp__lcm-x__lcm_grep", "content": f"{TOKEN} {number}"})
    ref, _ = archive.save()
    archive.store.append("own", {"role": "tool", "tool_name": "lcm_load_session", "tool_call_id": "call-own",
                                 "content": TOKEN + "\n" + "padding " * 1700 + TOKEN})
    for args in ({}, {"content_scope": "both", "session_scope": "all"}):
        result = archive.grep(**args)
        assert result["results"][0].get("ref") == ref and len(result["results"]) == 10, result
    result = archive.grep(content_scope="externalized", session_scope="all")
    assert [hit.get("tool_name") for hit in payload_hits(result)] == [None, "lcm_load_session"]


@pytest.mark.parametrize("scope", ("externalized", "both"))
def test_hermes_too_shows_saved_own_answers_of_other_chats_last(archive, scope):  # noqa: F811
    ref, _ = archive.save("other", "padding " * 1700 + TOKEN)
    archive.store.append("own", {"role": "tool", "tool_name": "lcm_load_session", "tool_call_id": "call-own",
                                 "content": TOKEN + "\n" + "padding " * 1700 + TOKEN})
    hits = payload_hits(hermes_grep(archive, query=TOKEN, content_scope=scope))
    assert [hit.get("tool_name") for hit in hits] == [None, "lcm_load_session"] and hits[0]["ref"] == ref


@pytest.mark.parametrize("limit, kept", [(2, True), (3, True), (10, True), (1, False)])
def test_a_found_file_does_not_push_the_own_answer_that_found_the_words_off_the_page(archive, limit, kept):  # noqa: F811
    ref, _ = archive.save("other", "padding " * 1700 + FACT["en"])
    archive.store.append_batch("now", [{"role": "user", "content": f"shed number {number}"} for number in range(14)])
    own = archive.store.append("now", {"role": "tool", "tool_name": "lcm_recall", "content": json.dumps({"hits": [{"snippet": FACT["en"]}]})})
    hits = [hit.get("ref") or hit["store_id"] for hit in hermes_grep(archive, query="spare key shed", limit=limit)["results"]]
    assert len(hits) == limit and hits[0] == ref and (hits[-1] == own) is kept


def test_a_message_that_holds_the_words_stays_before_the_own_answer_when_files_join(archive):  # noqa: F811
    for chat in ("a", "b", "c"):
        archive.save(chat, f"padding {chat} " * 1700 + FACT["en"])
    messages = archive.store.append_batch("now", [{"role": "user", "content": f"{FACT['en']} {number}"} for number in range(2)])
    archive.store.append("now", {"role": "tool", "tool_name": "lcm_recall", "content": json.dumps({"hits": [{"snippet": FACT["en"]}]})})
    hits = hermes_grep(archive, query="spare key shed", limit=4)["results"]
    assert [hit["type"] for hit in hits] == ["externalized"] * 3 + ["message"] and hits[3]["store_id"] in messages


def test_an_opened_saved_output_does_not_keep_the_other_files_unread(archive):  # noqa: F811
    ref, _ = archive.save("other", "padding " * 1700 + TOKEN)
    opened = archive.store.append("asked", {"role": "tool", "tool_name": "lcm_expand", "tool_call_id": "c1", "content": json.dumps(
        {"externalized_ref": "20261225_log.json", "content": f"another file with {TOKEN}"})})
    hits = hermes_grep(archive, query=TOKEN)["results"]
    assert [hit.get("ref") or hit["store_id"] for hit in hits] == [ref, opened]


def test_saved_outputs_of_the_first_try_stay_and_own_ones_go_last(archive):  # noqa: F811
    def saved(session, words, **fields):
        archive.store.append(session, {"role": "tool", "tool_call_id": f"call-{session}",
                                       "content": "padding " * 1700 + words, **fields})
    own = {"tool_name": "lcm_load_session"}
    saved("own-all", f"{TOKEN} gamma", **own)  # the only text with both words
    result = archive.call(query=f"{TOKEN} gamma")
    assert result["retried"] == "any_term" and [hit["tool_name"] for hit in payload_hits(result)] == ["lcm_load_session"]
    saved("own-two", f"{TOKEN} gamma", **own)
    assert len(payload_hits(archive.call(query=f"{TOKEN} gamma"))) == 2
    saved("other-one", "gamma")
    result = archive.call(query=f"{TOKEN} gamma delta", limit=1)["results"]
    assert [hit["session_id"] for hit in result] == ["other-one"]
    archive.store.append("asked", {"role": "tool", "tool_name": "lcm_grep", "content": TOKEN})
    message = archive.store.append("asked", {"role": "user", "content": f"{TOKEN} is here."})
    result = archive.call(query=f"{TOKEN} gamma delta")["results"]
    assert result[0]["store_id"] == message and result[1]["session_id"] == "other-one"
    assert [hit.get("tool_name") for hit in result] == [None, None, "lcm_grep", "lcm_load_session", "lcm_load_session"]


@pytest.mark.parametrize("found", (True, False))
@pytest.mark.parametrize("where", ("reader", "all"))
def test_a_saved_own_answer_keeps_the_last_place_only_when_it_found_the_words(archive, where, found):  # noqa: F811
    others = archive.store.append_batch("now", [{"role": "user", "content": f"key number {number}"} for number in range(12)])
    archive.store.append("own", {
        "role": "tool", "tool_name": "lcm_load_session", "tool_call_id": "call-own", "content": json.dumps(
            {"query": "spare key shed", "results": ["padding " * 1700, FACT["en"] if found else "nothing"]})})
    ref, = (path.name for path in archive.storage.iterdir())
    for sort in ("relevance", "recency", "hybrid"):
        args = {"query": "spare key shed", "sort": sort}
        result = archive.call(**args) if where == "reader" else hermes_grep(
            archive, content_scope="both", **args)
        hits = [hit.get("ref") or hit["store_id"] for hit in result["results"]]
        assert result["retried"] == "any_term" and len(hits) == 10 and set(hits[:9]) <= set(others)
        assert (hits[9] == ref) is found and not any("_found" in hit for hit in result["results"])


def test_lcm_memory_counts_every_mention_when_own_answers_fill_its_window(engine):
    engine.on_session_start("one", conversation_id="one", context_length=200_000)
    message = engine._store.append("one", {"role": "user", "content": CHINESE})
    crowd(engine, 1000, CHINESE + CHINESE, "one")
    engine._config.entities_enabled = True
    card = json.loads(tools.lcm_memory({"action": "lookup", "name": "蓝色石头", "limit": 3}, engine=engine))
    assert card["mention_count"] == 1001
    assert card["sessions"][0]["snippets"][0]["store_id"] == message


def test_lcm_expand_query_and_lcm_memory_take_messages_first(engine):
    for session in ("one", "two"):
        crowd(engine, 8, FACT["en"], session)
    message = engine._store.append("two", {"role": "user", "content": FACT["en"] + ". " + "More words follow. " * 30})
    opened = engine._store.append("two", {"role": "tool", "tool_name": "lcm_expand", "content": json.dumps(
        {"externalized_ref": "a.json", "content": FACT["en"] + ". " + "More words follow. " * 30})})
    engine.on_session_start("one", conversation_id="one", context_length=200_000)
    _, rows = expand_query_tools._retrieve_expand_query_matches(
        engine=engine, query="key shed", raw_node_ids=[], session_ids=["one", "two"], max_results=4)
    assert {row["store_id"] for row in rows[:2]} == {message, opened} and len(rows) == 4
    engine._config.entities_enabled = True
    card = json.loads(tools.lcm_memory({"action": "lookup", "name": "shed", "limit": 3}, engine=engine))
    assert card["mention_count"] == 18
    assert message in [snippet["store_id"] for found in card["sessions"] for snippet in found["snippets"]]


NAMES = [None, "", "terminal", "lcm_recall", "lcm_status", "lcm_of", "xlcm_recall", "LCM_RECALL", "mcp__lcm__lcm_recall",
         "mcp_lcm_lcm_grep", "mcp__lcm-x__lcm_expand", "mcp__lcm__other", "mcp__math__lcm_gcd", "mcp_lcm_recall", "mcp__lcm_grep"]


def test_the_rule_in_sql_and_in_python_is_one(engine):
    opened = json.dumps({"externalized_ref": "a.json", "content": "text"})
    wrapped = json.dumps({"result": opened})  # how Hermes stores an answer that came through MCP
    served = [f"mcp__{server}__{spec.name}" for spec in TOOL_REGISTRY for server in ("lcm-x", "a_b")]
    rows = [{"role": role, "tool_name": name, "content": text}
            for name in [*NAMES, *served] for role in ("tool", "assistant", "user") for text in ("text", "", None, opened, wrapped)]
    for row in rows:
        for prefix in ("", "m."):
            in_sql = engine._store._conn.execute(
                f"SELECT {_own_answer_sql(prefix)} FROM (SELECT ? AS role, ? AS tool_name, ? AS content) m", tuple(row.values())).fetchone()[0]
            assert in_sql == is_own_answer(row), row
    assert {row["tool_name"] for row in rows if is_own_answer(row)} == {
        "lcm_recall", "lcm_status", "mcp__lcm__lcm_recall", "mcp_lcm_lcm_grep", "mcp__lcm-x__lcm_expand", "mcp__lcm_grep", *served}
    assert not any(is_own_answer(row) for row in rows if row["content"] in (opened, wrapped))
    assert all(is_own_answer({"role": "tool", "tool_name": spec.name}) for spec in TOOL_REGISTRY)
