"""``lcm_load_session`` and ``lcm_expand`` show what a person wrote behind LCM-X's own stored summary head."""

import json
from contextlib import ExitStack, closing
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from hermes_lcm import tools
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryDAG, SummaryNode
from hermes_lcm.engine import LCMEngine
from hermes_lcm.store import MessageStore
from hermes_lcm.summary_prefix import _summary_part_text

CHAT, NAME, START = "chat", "conversation", 1_700_000_000.0
MARK = "[summary taken off] "


@pytest.fixture
def engine(tmp_path):
    path = tmp_path / "chat.db"
    with ExitStack() as stack:
        store = stack.enter_context(closing(MessageStore(path)))
        dag = stack.enter_context(closing(SummaryDAG(path)))
        store._ensure_identity_anchor_schema()
        yield SimpleNamespace(_store=store, _dag=dag, _config=LCMConfig(database_path=str(path)),
                              current_session_id=CHAT, current_conversation_id=NAME)


def say(engine, minute, text, role="user", *, sent=None, session=CHAT, name=NAME, stamped=True):
    at = START + 60 * minute
    row = {"role": role, "content": text}
    if stamped:
        row["timestamp"] = at if sent is None else START + 60 * sent
    with patch("hermes_lcm.store.time.time", return_value=at):
        return engine._store.append(session, row, conversation_id=name)


def head(engine, ids, text="What was said so far.", session=CHAT):
    node_id = engine._dag.add_node(SummaryNode(session_id=session, summary=text, expand_hint="so far", source_ids=ids))
    return _summary_part_text(engine._dag.get_node(node_id))


def marked(engine, minute, text, **more):
    store_id = say(engine, minute, text, **more)
    engine._store.add_message_relations([[(store_id, "generated_unproven", None, None, None)]])
    return store_id


def load(engine, **args):
    return json.loads(tools.lcm_load_session({"session_id": CHAT, **args}, engine=engine))


def expand(engine, store_id, **args):
    return json.loads(tools.lcm_expand({"store_id": store_id, **args}, engine=engine))


def shown(page):
    assert page["returned_messages"] == len(page["messages"])
    return {row["store_id"]: row["content"] for row in page["messages"]}


@pytest.fixture
def chat(engine):
    """One old message, a summary of it, and the words "carry on" sent at minute 5."""
    old = say(engine, 0, "the first question")
    return engine, old, head(engine, [old]), say(engine, 5, "carry on")


@pytest.mark.parametrize("kind", ["changed", "foreign", "unmarked"])
def test_a_head_that_is_not_ours_stays_as_it_is(chat, kind):
    engine, old, ours, twin = chat
    text = {"changed": ours.replace("so far.", "so fax."), "unmarked": ours,
            "foreign": head(engine, [old], session="somebody else")}[kind] + "\n\ncarry on"
    row = (say if kind == "unmarked" else marked)(engine, 9, text, sent=5)

    page = load(engine)

    assert shown(page) == {old: "the first question", twin: "carry on", row: text}
    assert page["total_messages"] == 3
    assert "content_offset" not in page["messages"][-1]
    assert expand(engine, row)["content"] == text


@pytest.mark.parametrize("behind", ["", "\n\n"])
def test_a_head_alone_is_left_out(chat, behind):
    engine, old, ours, twin = chat
    alone = marked(engine, 9, ours + behind)

    page = load(engine)

    assert list(shown(page)) == [old, twin]
    assert page["total_messages"] == engine._store.count_session_load_messages(CHAT) == 2
    opened = expand(engine, alone)
    assert (opened["content"], opened["content_returned_chars"], opened["has_more"]) == (MARK, 0, False)


@pytest.mark.parametrize("line", ["\n\n", "\n\n---\n\n"])
@pytest.mark.parametrize("twin_name", [NAME, ""])
def test_words_that_stand_in_the_list_already_stand_once(engine, line, twin_name):
    old = say(engine, 0, "the first question")
    twin = say(engine, 5, "carry on", name=twin_name)
    copy = marked(engine, 9, head(engine, [old]) + line + "carry on", sent=5)
    after = say(engine, 10, "Done.", "assistant")

    page = load(engine)

    assert shown(page) == {old: "the first question", twin: "carry on", after: "Done."}
    assert page["total_messages"] == 3
    # The number still opens, with the words alone.
    assert expand(engine, copy)["content"] == MARK + "carry on"


@pytest.mark.parametrize("other", ["text", "time", "no time", "role", "later", "chat", "name"])
def test_words_without_a_twin_in_the_list_stay(engine, other):
    old = say(engine, 0, "the first question")
    text = head(engine, [old]) + "\n\ncarry on"
    stamped = other != "no time"
    if other != "later":
        say(engine, 5, "carry on, please" if other == "text" else "carry on", "assistant" if other == "role" else "user",
            sent=4 if other == "time" else 5, session="elsewhere" if other == "chat" else CHAT,
            name="another" if other == "name" else NAME, stamped=stamped)
    row = marked(engine, 9, text, sent=5, stamped=stamped)
    if other == "later":
        say(engine, 10, "carry on", sent=5)

    page = load(engine)

    assert shown(page)[row] == MARK + "carry on"
    assert page["total_messages"] == len(page["messages"]) == (2 if other == "chat" else 3)


def test_a_twin_that_the_filter_leaves_out_does_not_count(chat):
    engine, _, ours, twin = chat
    copy = marked(engine, 9, ours + "\n\ncarry on", sent=5)
    engine._store._event_time_dates = False  # the filter goes by the time of storing, where the two differ

    assert list(shown(load(engine)))[-1] == twin
    page = load(engine, time_from=START + 60 * 6)

    assert shown(page) == {copy: MARK + "carry on"}
    assert page["total_messages"] == 1
    assert shown(load(engine, roles=["assistant"])) == {}


def test_two_copies_of_words_that_stand_nowhere_else_show_them_once(chat):
    engine, old, ours, twin = chat
    first = marked(engine, 9, ours + "\n\ngo ahead", sent=8)
    marked(engine, 10, head(engine, [old, twin], "A later summary.") + "\n\ngo ahead", sent=8)
    third = marked(engine, 11, ours + "\n\ngo ahead", sent=11)

    page = load(engine)

    assert shown(page) == {old: "the first question", twin: "carry on", first: MARK + "go ahead", third: MARK + "go ahead"}
    assert page["total_messages"] == 4


def test_a_head_behind_a_head_goes_too(chat):
    engine, old, ours, twin = chat
    later = head(engine, [old, twin], "A later summary.")
    marked(engine, 9, f"{later}\n\n{ours}\n\ncarry on", sent=5)
    row = marked(engine, 10, f"{later}\n\n---\n\n{ours}\n\ngo ahead")

    assert shown(load(engine)) == {old: "the first question", twin: "carry on", row: MARK + "go ahead"}


@pytest.mark.parametrize("limit", [1, 2, 3])
def test_pages_count_and_continue_over_their_borders(chat, limit):
    engine, old, ours, twin = chat
    marked(engine, 6, ours)
    marked(engine, 7, ours + "\n\ncarry on", sent=5)
    own = marked(engine, 8, ours + "\n\ngo ahead")
    marked(engine, 9, ours + "\n\ncarry on", sent=5)
    last = say(engine, 10, "Done.", "assistant")
    marked(engine, 11, ours)

    found, page = [], {"next_cursor": 0}
    while page["next_cursor"] is not None:
        page = load(engine, limit=limit, after_store_id=page["next_cursor"])
        assert page["total_messages"] == 4
        assert page["has_more"] is (page["next_cursor"] is not None)
        found += shown(page)

    assert found == [old, twin, own, last]


def test_positions_are_those_of_the_stored_row(chat):
    engine, _, ours, _ = chat
    words = "".join(f"word {number} " for number in range(200))
    row = marked(engine, 9, f"{ours}\n\n{words}")
    begin = len(ours) + 2

    part = load(engine, max_content_chars=100, include_exact_ref=True)["messages"][-1]

    assert part["content"] == MARK + words[:100]
    assert (part["content_offset"], part["content_returned_chars"], part["content_chars"]) == (begin, 100, begin + len(words))
    assert (part["content_truncated"], part["next_content_offset"]) == (True, begin + 100)
    assert part["exact_ref"] == f"lcm:{row}:{begin}-{begin + 100}"
    rest = expand(engine, row, content_offset=part["next_content_offset"])
    assert words[:100] + rest["content"] == words and rest["has_more"] is False
    # Without a place the row opens at the first word. The offsets are always those of the stored row.
    for offset in (None, begin):
        opened = expand(engine, row, include_exact_ref=True, **({} if offset is None else {"content_offset": offset}))
        assert (opened["content"], opened["content_offset"]) == ((MARK if offset is None else "") + words, begin)
        assert opened["exact_ref"] == f"lcm:{row}:{begin}-{begin + len(words)}"


@pytest.mark.parametrize("offset", [0, 3])
def test_a_place_in_the_summary_shows_the_stored_text_and_says_whose_it_is(chat, offset):
    engine, old, ours, _ = chat
    row = marked(engine, 9, ours + "\n\ngo ahead")
    begin = len(ours) + 2

    opened = expand(engine, row, content_offset=offset, include_exact_ref=True)

    assert (opened["content"], opened["content_offset"]) == ((ours + "\n\ngo ahead")[offset:], offset)
    assert opened["exact_ref"] == f"lcm:{row}:{begin}-{begin + len('go ahead')}"  # it stands for the person's words
    whose = f"Everything before content_offset={begin} in this row is LCM-X's own summary, not the person's words."
    assert opened["summary_in_front"] == whose
    assert expand(engine, row)["summary_in_front"] == whose + " content_offset=0 shows it."
    for ordinary in (expand(engine, row, content_offset=begin), expand(engine, old), expand(engine, old, content_offset=0)):
        assert "summary_in_front" not in ordinary


@pytest.fixture
def other_chat(tmp_path, request):
    """Seen from another chat: a row whose words behind the summary have no provable original, so searches still show it."""
    summary = getattr(request, "param", "Ada keeps the quillwort key.")
    engine = LCMEngine(config=LCMConfig(database_path=str(tmp_path / "lcm.db"), embeddings_enabled=False), hermes_home=str(tmp_path))
    engine._store._ensure_identity_anchor_schema()
    ours = head(engine, [say(engine, 0, "the first question")], summary)
    row = marked(engine, 9, ours + "\n\nWhat about the garden?")
    engine.on_session_start("another", conversation_id="another", context_length=200_000)

    def ask(tool, **args):
        return json.loads(engine.handle_tool_call(tool, args))

    ask.engine = engine
    yield row, len(ours) + 2, ask
    engine.shutdown()


def follow(ask, hint, **more):
    return ask("lcm_expand", **eval(hint.replace("lcm_expand", "dict", 1)), **more)


def test_the_hint_of_a_word_hit_names_no_place_and_the_way_to_the_summary_is_told(other_chat):
    row, _, ask = other_chat
    hit, = ask("lcm_recall", query="quillwort")["hits"]
    assert hit["store_id"] == row and "quillwort" in hit["snippet"]

    assert hit["expand_hint"] == f"lcm_expand(store_id={row})"
    opened = follow(ask, hit["expand_hint"])

    assert opened["content"] == MARK + "What about the garden?" and "content_offset=0 shows it." in opened["summary_in_front"]
    assert "Ada keeps the quillwort key." in ask("lcm_expand", store_id=row, content_offset=0)["content"]


@pytest.mark.parametrize("other_chat", ["The hallway was measured twice. " * 900], indirect=True, ids=["long-summary"])
def test_a_word_of_the_person_is_on_the_page_that_the_hint_opens(other_chat):
    _, _, ask = other_chat
    hit, = ask("lcm_recall", query="garden")["hits"]

    assert "garden" in follow(ask, hit["expand_hint"])["content"]
    summary = ask("lcm_expand", store_id=hit["store_id"], content_offset=0, include_exact_ref=True)

    assert "garden" not in summary["content"] and summary["has_more"]
    assert "exact_ref" not in summary  # the page holds only LCM-X's own text


def test_an_exact_reference_never_cites_the_summary_as_the_persons_words(other_chat):
    row, begin, ask = other_chat
    opened = ask("lcm_expand", store_id=row, content_offset=0, include_exact_ref=True)
    assert "quillwort" in opened["content"]
    assert opened["exact_ref"] == f"lcm:{row}:{begin}-{begin + len('What about the garden?')}"

    assert pack(ask, begin, begin + 22, "Ada keeps the quillwort key.") == ([], ["quote_not_in_exact_ref"])
    assert pack(ask, begin, begin + 22, "What about the garden?")[0] == [(opened["exact_ref"], "What about the garden?", "user")]


SUMMARY_REFUSED = "quote_is_from_lcm_x_summary_not_from_the_person"


def pack(ask, start, end, quote="", row=2):
    """The evidence of a pack made of one reference, and why it was refused."""
    candidate = {"exact_ref": f"lcm:{row}:{start}-{end}", **({"quote": quote} if quote else {})}
    result = json.loads(tools.lcm_evidence_pack({"question": "Who keeps the key?", "baseline_refs": [candidate]}, engine=ask.engine))
    return ([(part["exact_ref"], part["quote"], part["role"]) for part in result["evidence"]],
            [part["reason_code"] for part in result["rejections"]])


@pytest.mark.parametrize("start", [0, 3])
def test_the_pack_cuts_a_reference_over_both_to_the_persons_words(other_chat, start):
    """lcm_recall gives such references, and an agent can still hold one that lcm_expand of v0.34.2 gave."""
    row, begin, ask = other_chat
    end = begin + len("What about the garden?")
    if start == 0:
        given = ask("lcm_recall", query="garden", detail="answer_ready", seen_refs=[])["hits"][0]["exact_ref"]
        assert given == f"lcm:{row}:0-{end}"

    assert pack(ask, start, end) == ([(f"lcm:{row}:{begin}-{end}", "What about the garden?", "user")], [])
    assert pack(ask, start, end, "the garden") == ([(f"lcm:{row}:{end - 11}-{end - 1}", "the garden", "user")], [])
    for quote in ("quillwort key", "[Expand for details: so far]\n\nWhat about"):
        assert pack(ask, start, end, quote) == ([], [SUMMARY_REFUSED])
    assert pack(ask, start, begin - 5) == pack(ask, start, begin - 5, "quillwort") == ([], [SUMMARY_REFUSED])
    assert pack(ask, start, end, "not there at all") == ([], ["quote_not_in_exact_ref"])
    assert pack(ask, begin, end, "the garden") == pack(ask, start, end, "the garden")


@pytest.mark.parametrize("other_chat", ["Ada asks about the garden."], indirect=True, ids=["same-words"])
def test_words_that_stand_in_the_summary_too_are_the_persons_behind_it(other_chat):
    _, begin, ask = other_chat
    assert pack(ask, 0, begin + 22, "about the garden")[0][0][0] == f"lcm:2:{begin + 5}-{begin + 21}"


@pytest.mark.parametrize("pasted, words", [("as it is", False), ("one letter changed", True), ("from another chat", True)])
def test_a_summary_that_the_person_pasted(other_chat, pasted, words):
    """Only LCM-X's own text of this chat, letter by letter, isn't taken for the person's words."""
    _, _, ask = other_chat
    engine = ask.engine
    first = engine._store.append("another", {"role": "user", "content": "the first question"}, conversation_id="another")
    ours = head(engine, [first], "The boiler comes on Friday.", session="chat" if pasted == "from another chat" else "another")
    text = (ours.replace("Friday", "Fridax") if pasted == "one letter changed" else ours) + "\n\nIs that right?"
    engine.ingest([{"role": "user", "content": text}])
    row, = [row for row, in engine._store.connection.execute("SELECT store_id FROM messages WHERE content = ?", (text,))]
    marks = engine._store.connection.execute("SELECT count(*) FROM message_relations WHERE store_id = ?", (row,)).fetchone()[0]
    assert marks == 1

    evidence, refused = pack(ask, 0, len(text), "The boiler comes on", row)

    assert (bool(evidence), refused) == (words, [] if words else [SUMMARY_REFUSED])
    assert pack(ask, 0, len(text), "Is that right?", row)[0]
    assert pack(ask, 0, len(text), row=row)[0][0][1] == (text if words else "Is that right?")


def test_a_retrieval_episode_takes_only_the_persons_words_as_evidence(other_chat):
    row, begin, ask = other_chat
    from hermes_lcm.adaptive_retrieval import _candidate_from_item
    item = ask("lcm_expand", store_id=row, content_offset=0)
    found = _candidate_from_item(item, engine=ask.engine)
    assert (found.quote, found.span_start) == ("What about the garden?", begin)
    assert _candidate_from_item({**item, "content": item["content"][:40]}, engine=ask.engine) is None


def test_a_grep_hit_from_the_summary_opens_with_a_word_on_whose_it_is(other_chat):
    row, begin, ask = other_chat
    hit, = ask("lcm_grep", query="quillwort", session_scope="all")["results"]
    assert (hit["type"], hit["store_id"], hit["role"]) == ("message", row, "user") and "quillwort" in hit["snippet"]

    opened = ask("lcm_expand", store_id=hit["store_id"])

    assert opened["content"] == MARK + "What about the garden?"
    assert opened["summary_in_front"] == (f"Everything before content_offset={begin} in this row is LCM-X's own summary, "
                                          "not the person's words. content_offset=0 shows it.")
    assert "quillwort" in ask("lcm_expand", store_id=row, content_offset=0)["content"]


@pytest.mark.parametrize("filters", [{}, {"roles": ["user"]}, {"time_from": START}])
def test_a_window_follows_the_same_rule(chat, filters):
    engine, old, ours, twin = chat
    alone = marked(engine, 6, ours)
    copy = marked(engine, 7, ours + "\n\ncarry on", sent=5)
    own = marked(engine, 8, ours + "\n\ngo ahead")
    expected = {old: "the first question", twin: "carry on", own: MARK + "go ahead"}

    for anchor in (alone, copy, own):
        page = load(engine, anchor_store_id=anchor, **filters)
        assert shown(page) == expected
        assert page["total_messages"] == 3 and not page["has_more"]
    assert shown(load(engine, anchor_store_id=alone, before=1, after=0, **filters)) == {
        twin: "carry on", own: MARK + "go ahead"}


def test_a_walk_from_a_window_shows_every_message_once(chat):
    engine, _, ours, _ = chat
    first = say(engine, 8, "the second question")
    copy = marked(engine, 9, ours + "\n\ncarry on", sent=5)
    rest = [say(engine, 10, "The answer.", "assistant"), say(engine, 11, "the third question"),
            say(engine, 12, "The last answer.", "assistant")]
    engine._store._event_time_dates = False  # so the filter leaves the original out and lets the copy through
    since = {"time_from": START + 60 * 6}

    found, page = [], load(engine, anchor_store_id=first, before=0, after=2, **since)
    while True:
        assert page["total_messages"] == 5
        found += shown(page)
        if not page["has_more"]:
            break
        page = load(engine, after_store_id=page["next_cursor"], **since)

    assert found == [first, copy, *rest]


def test_a_window_around_nothing_is_empty(engine):
    old = say(engine, 0, "the first question", session="elsewhere")
    alone = marked(engine, 1, head(engine, [old]))

    page = load(engine, anchor_store_id=alone, roles=["user"])

    assert (page["messages"], page["total_messages"], page["has_more"]) == ([], 0, False)


def test_without_the_index_the_row_stays(chat):
    engine, _, ours, _ = chat
    copy = marked(engine, 9, ours + "\n\ncarry on", sent=5)
    engine._store.connection.execute("DROP INDEX idx_msg_conversation_observed")

    assert shown(load(engine))[copy] == MARK + "carry on"


def steps(engine, **args):
    """SQLite's steps for one page, in hundreds."""
    counted = [0]
    conn = engine._store.connection
    conn.set_progress_handler(lambda: counted.__setitem__(0, counted[0] + 1), 100)
    try:
        assert load(engine, limit=5, **args)["returned_messages"] == 5
    finally:
        conn.set_progress_handler(None, 0)
    return counted[0]


@pytest.mark.parametrize("rows", [0, 1, 20])
@pytest.mark.parametrize("anchored", [False, True])
def test_the_length_of_the_chat_does_not_count(engine, rows, anchored):
    ids, cost = [], []
    for length in (300, 3000):
        ids += [say(engine, number, f"message {number}") for number in range(len(ids), length)]
        whole = head(engine, ids, f"All of the {length} messages.")
        for number in range(rows):
            marked(engine, 5000 + length + number, f"{whole}\n\nmessage {number}", sent=number)
        ids += [say(engine, 5100 + length + number, f"and message {number}") for number in range(3)]
        cost.append(steps(engine, **({"anchor_store_id": ids[-2], "before": 3, "after": 1} if anchored else {})))

    # Counting the chat's rows takes some steps for each of them, whatever is marked; a search takes far more.
    assert (cost[1] - cost[0]) * 100 / 2700 < 25, cost


def test_only_named_rows_are_read(chat):
    engine, _, ours, _ = chat
    marked(engine, 9, ours + "\n\ncarry on", sent=5)
    conn = engine._store.connection
    statements = []
    conn.set_trace_callback(statements.append)
    load(engine)
    conn.set_trace_callback(None)

    looks = [sql for sql in statements if "message_relations" in sql or "INDEXED BY" in sql]
    assert len(looks) >= 2
    for sql in looks:
        plan = [step[3] for step in conn.execute(f"EXPLAIN QUERY PLAN {sql}")]
        assert not any(step.startswith("SCAN") for step in plan), plan
        assert any("INTEGER PRIMARY KEY" in step or "idx_msg_conversation_observed (conversation_id=? AND observed_at=?" in step
                   or "idx_msg_relations_store" in step for step in plan), plan


def test_the_text_of_marked_rows_in_other_chats_is_not_read(chat):
    engine, _, ours, _ = chat
    own = marked(engine, 9, ours + "\n\ngo ahead")
    for number in range(5):
        marked(engine, 10 + number, f"{ours}\n\nelsewhere {number}", session=f"other {number}")
    read = []

    def glob(pattern, text):
        read.append(text)
        return text.startswith("[")

    engine._store.connection.create_function("glob", 2, glob)
    for args in ({}, {"anchor_store_id": own}):
        assert shown(load(engine, **args))[own] == MARK + "go ahead"

    assert any("go ahead" in text for text in read)
    assert not any("elsewhere" in text for text in read)


@pytest.mark.parametrize("anchored", [False, True])
def test_no_marked_row_of_another_chat_is_read(chat, anchored):
    engine, _, ours, twin = chat
    marked(engine, 9, ours + "\n\ncarry on", sent=5)
    marked(engine, 10, f"{ours}\n\nelsewhere", session="elsewhere")
    conn = engine._store.connection
    statements = []
    conn.set_trace_callback(statements.append)
    load(engine, **({"anchor_store_id": twin} if anchored else {}))
    conn.set_trace_callback(None)

    look, = [sql for sql in statements if "message_relations" in sql and sql.startswith("SELECT store_id")]
    # Which rows are read is a list that comes from the ledger and the index on chat and number alone.
    ids = look[look.index("(") + 1:look.index(f") AND +session_id = '{CHAT}'")]
    plan = [step[3] for step in conn.execute(f"EXPLAIN QUERY PLAN {ids}")]
    seek = "USING COVERING INDEX idx_msg_session (session_id=? AND store_id=?"  # Older SQLite writes "TABLE messages AS m" before it.
    assert any(step.startswith("SEARCH ") and seek in step for step in plan), plan
    assert conn.execute(ids).fetchall() == [(twin + 1,)]


@pytest.mark.parametrize("args", [{}, {"limit": 1}, {"roles": ["user"]}, {"roles": ["assistant"]}, {"time_from": START + 60 * 6}])
@pytest.mark.parametrize("anchored", [False, True])
def test_without_the_index_on_chats_the_answer_is_the_same(chat, args, anchored):
    engine, _, ours, twin = chat
    marked(engine, 6, ours)
    marked(engine, 7, ours + "\n\ncarry on", sent=5)
    say(engine, 8, "Done.", "assistant")
    marked(engine, 9, ours + "\n\ngo ahead")
    marked(engine, 10, f"{ours}\n\nelsewhere", session="elsewhere")
    if anchored:
        args = {**args, "anchor_store_id": twin}

    with_index = load(engine, **args)
    engine._store.connection.execute("DROP INDEX idx_msg_session")

    assert load(engine, **args) == with_index
    assert with_index["messages"]
