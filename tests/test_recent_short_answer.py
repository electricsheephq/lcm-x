"""A person's short message in a day's answer brings the message it followed, and never anybody else's (#3333)."""

from datetime import timedelta
from unittest.mock import patch

import pytest

from hermes_lcm import recent
from hermes_lcm.dag import SummaryNode
from tests.test_issue_3688_recent_rest import CONVERSATION, CURRENT, DAY, FINALIZED, read, section
from tests.test_issue_3688_recent_rest import reader as handles_only_reader  # noqa: F401
from tests.test_late_message_named_on_its_day import build, leaf

READ_MESSAGES = recent._recent_read_messages
QUESTION = "When does the bus to the cup leave?"
EVENING = 23 * 60 + 39
NEXT_MORNING = 33 * 60


@pytest.fixture(autouse=True)
def _no_hurry(monkeypatch):
    """On a slow machine the half second ends an answer early. Tests about time set the clock themselves."""
    monkeypatch.setattr(recent, "monotonic", lambda: 0.0)


@pytest.fixture
def engine(handles_only_reader, monkeypatch):  # noqa: F811
    monkeypatch.setattr(recent, "_recent_read_messages", READ_MESSAGES)
    return handles_only_reader[0]


def say(engine, minute, text, role="user", *, stored=None, session=CURRENT, conversation=CONVERSATION, **more):
    at, written = (DAY + timedelta(minutes=m) for m in (minute, minute if stored is None else stored))
    with patch("hermes_lcm.store.time.time", return_value=written.timestamp()):
        return engine._store.append(
            session, {"role": role, "content": text, "timestamp": at.timestamp(), **more}, conversation_id=conversation)


def summed(engine, source, text, session=CURRENT):
    at = DAY.timestamp() + EVENING * 60
    return engine._dag.add_node(SummaryNode(
        session_id=session, summary=text, token_count=4, source_token_count=40, source_ids=[source], source_type="messages",
        earliest_at=at, latest_at=at, created_at=at, expand_hint="node link"))


def between(engine):
    """A message of the chat before, so that the question doesn't stand right before the answer."""
    say(engine, EVENING + 0.5, "From the chat before.", session=FINALIZED)


def answered(engine, *before, text="5:55", **more):
    """The line of a short answer after ``before``, which a summary holds, so that its words stand nowhere else."""
    row = say(engine, EVENING + 1, text, **more)
    if before:
        leaf(engine, *before, text="A summary.")
    payload, result = read(engine)
    line, = [line for line in section(result)["messages"] if line.startswith(f"#{row} ")]
    return line.removeprefix(f"#{row} 23:40 user: "), payload


def test_the_agent_asks_and_the_answer_is_stored_the_next_day(engine):
    """The person answers at 23:40, Hermes stores it the next morning, and a new chat asks what was said that day."""
    chat = {"session": FINALIZED}
    asked = say(engine, EVENING, QUESTION, "assistant", **chat)
    summed(engine, asked, "The bus was asked about.", FINALIZED)
    answer = say(engine, EVENING + 1, "5:55", stored=NEXT_MORNING, **chat)

    day = section(read(engine)[1])

    assert "The bus was asked about." in day["content"]
    assert day["messages"][-1] == f"#{answer} 23:40 user: 5:55 (after #{asked} assistant: {QUESTION})"


def test_same_day_writes_do_not_hide_the_gap_between_sending_times(engine):
    asked = say(engine, 9 * 60, QUESTION, "assistant", stored=18 * 60)
    leaf(engine, asked, text="The bus was asked about.")
    answer = say(engine, 17 * 60, "5:55", stored=18 * 60)

    assert section(read(engine)[1])["messages"][-1] == f"#{answer} 17:00 user: 5:55"


@pytest.mark.parametrize("asked_at, shown", [(-2, " 2026-07-14 23:58"), (0, "")], ids=["the evening before", "at midnight"])
def test_a_question_of_the_evening_before_has_its_date(engine, asked_at, shown):
    asked = say(engine, asked_at, QUESTION, "assistant")
    leaf(engine, asked, text="The bus was asked about.")
    answer = say(engine, 2, "5:55")
    assert section(read(engine)[1])["messages"][-1] == f"#{answer} 00:02 user: 5:55 (after #{asked}{shown} assistant: {QUESTION})"


@pytest.mark.parametrize("cap, again, answered_at", [(-2, 6, 10), (540, 540, 540)], ids=["at once", "all in the morning"])
def test_an_old_message_stored_again_in_between_is_not_what_it_followed(engine, cap, again, answered_at):
    """"yes" at 00:10 answers the cap of 23:58, although the train of 23:50 was stored again right before it."""
    train = say(engine, -10, "Shall I book the train?", "assistant")
    leaf(engine, train, say(engine, -2, "Do you want the red cup?", "assistant", stored=cap))
    say(engine, -10, "Shall I book the train?", "assistant", stored=again)
    answer = say(engine, 10, "yes", stored=answered_at)
    assert section(read(engine)[1])["messages"][-1] == f"#{answer} 00:10 user: yes"


def test_if_only_the_persons_messages_come_late_nothing_wrong_is_shown(engine):
    """Stored right before "the blue one" is "5:55", but the agent's next question was said in between."""
    asked = [say(engine, EVENING, QUESTION, "assistant"), say(engine, EVENING + 2, "Red or blue?", "assistant")]
    first = say(engine, EVENING + 1, "5:55", stored=NEXT_MORNING)
    second = say(engine, EVENING + 3, "the blue one", stored=NEXT_MORNING)
    assert section(read(engine)[1])["messages"][1:] == [
        f"#{asked[0]} 23:39 assistant: {QUESTION}", f"#{first} 23:40 user: 5:55",
        f"#{asked[1]} 23:41 assistant: Red or blue?", f"#{second} 23:42 user: the blue one"]


def test_a_stored_text_and_the_answer_around_it_show_it_once(engine, handles_only_reader):  # noqa: F811
    """A finished day with a text, asked for alone, and one more message that no summary has yet."""
    asked = say(engine, EVENING, QUESTION, "assistant")
    leaf(engine, asked)
    engine._config.l3_truncate_tokens = 1  # A tiny day is asked too.
    row = say(engine, EVENING + 1, "5:55")
    build(handles_only_reader, DAY, model=lambda text, **_: ("The bus was asked about.", 5))
    say(engine, EVENING + 2, "A loose one that no summary has yet.", "assistant")
    lines = [line for part in read(engine)[1]["sections"] for line in part.get("messages", []) if line.startswith(f"#{row} ")]
    assert lines and all(line.count("(after") == 1 for line in lines), lines


# ---- never somebody else's talk
SECRET = "They will tell nobody about the divorce"
HEAD = "[Recent Summary (d0, node {})]\n" + SECRET + "\n[Expand for details: the divorce]"


def test_not_from_another_session(engine):
    own = say(engine, EVENING - 1, "The cup is on Saturday.", "assistant")
    say(engine, EVENING, SECRET, "assistant", session="somebody-else", conversation="other")

    line, payload = answered(engine, own)

    assert line == f"5:55 (after #{own} assistant: The cup is on Saturday.)"
    assert SECRET not in payload


@pytest.mark.parametrize("own, other", [(CONVERSATION, "other"), (CONVERSATION, ""), ("", "other")])
def test_not_from_another_conversation_in_the_same_session(engine, own, other):
    say(engine, EVENING - 1, QUESTION, "assistant", conversation=own)

    line, payload = answered(engine, say(engine, EVENING, SECRET, "assistant", conversation=other), conversation=own)

    assert line == "5:55"
    assert SECRET not in payload


@pytest.mark.parametrize("foreign", ["other", ""])
def test_both_rows_belong_to_the_askers_conversation(engine, foreign):
    say(engine, EVENING - 1, "The cup is on Saturday.", "assistant")
    asked = say(engine, EVENING, QUESTION, "assistant", conversation=foreign)

    line, payload = answered(engine, asked, conversation=foreign)

    assert line == "5:55"
    assert QUESTION not in payload

    if not foreign:
        engine.current_conversation_id = ""
        assert section(read(engine)[1])["messages"][-1].endswith(f" (after #{asked} assistant: {QUESTION})")


def test_only_the_short_answer_is_foreign(engine):
    asked = say(engine, EVENING, QUESTION, "assistant")
    leaf(engine, asked)
    answer = say(engine, EVENING + 1, "5:55", conversation="other")
    lines = [line for line in section(read(engine)[1]).get("messages", []) if line.startswith(f"#{answer} ")]
    assert all("(after" not in line for line in lines)


def test_not_the_note_of_a_picture(engine):
    note = '[{"type": "image_url", "image_url": {"url": "[Externalized LCM ingest payload: kind=image_url.url; chars=322; ref=a.json]"}}]'
    assert answered(engine, say(engine, EVENING, note))[0] == "5:55"


@pytest.mark.parametrize("role", ["user", "assistant"])
@pytest.mark.parametrize("marked", [True, False])
@pytest.mark.parametrize("content", [
    HEAD, HEAD + "\n\nand the words behind it", "Some words before it.\n\n" + HEAD, "[CONTEXT COMPACTION] " + SECRET,
    "[Externalized payload: kind=raw; role=user; preview=" + SECRET + "]",
], ids=["head", "carrier", "in the middle", "of Hermes", "kept as a file"])
def test_not_from_a_summary_of_another_chat(engine, content, marked, role):
    other = say(engine, 5, SECRET, session="somebody-else", conversation="other")
    node = summed(engine, other, SECRET, "somebody-else")
    row = say(engine, EVENING, content.replace("{}", str(node)), role)
    if marked:
        with engine._store.connection as conn:
            conn.execute("INSERT INTO message_relations(store_id,kind) VALUES (?,'generated_unproven')", (row,))

    line, payload = answered(engine, row)

    assert line == "5:55"
    assert "divorce" not in payload


# ---- the rules
@pytest.mark.parametrize("text, brings", [("y" * 40, True), ("y" * 41, False), ("  " + "y" * 40 + "\n", True)])
def test_a_message_of_few_words(engine, text, brings):
    asked = say(engine, EVENING, QUESTION, "assistant")
    line, _ = answered(engine, asked, text=text)
    assert line == text + (f" (after #{asked} assistant: {QUESTION})" if brings else "")


def test_only_a_persons_message(engine):
    asked = say(engine, EVENING, QUESTION)
    leaf(engine, asked)
    row = say(engine, EVENING + 1, "5:55", "assistant")
    assert section(read(engine)[1])["messages"][-1] == f"#{row} 23:40 assistant: 5:55"


@pytest.mark.parametrize("role", ["user", "assistant", "tool", "system"])
def test_it_followed_a_person_or_the_agent(engine, role):
    say(engine, EVENING - 1, "An earlier one.", "assistant")
    say(engine, EVENING - 0.5, "From the chat before.", session=FINALIZED)
    line, payload = answered(engine, say(engine, EVENING, "The bus.", role))
    assert line == ("5:55 (after #3 " + role + ": The bus.)" if role in ("user", "assistant") else "5:55")
    assert role in ("user", "assistant") or "The bus." not in payload


def test_a_message_without_words_has_nothing_to_show(engine):
    assert answered(engine, say(engine, EVENING, " \n ", "assistant"))[0] == "5:55"


@pytest.mark.parametrize("sent, stored, answer_stored, brings", [
    (EVENING - 59, None, None, True), (EVENING - 60, None, None, False),
    (EVENING - 59, None, NEXT_MORNING, True), (EVENING - 60, None, NEXT_MORNING, False),
    (EVENING - 59, NEXT_MORNING, NEXT_MORNING, True), (EVENING - 60, NEXT_MORNING, NEXT_MORNING, False),
    (NEXT_MORNING, None, NEXT_MORNING, False),
], ids=["an hour", "more", "late: an hour", "late: more", "both late: an hour", "both late: more", "it came later"])
def test_at_most_an_hour_by_the_times_that_count(engine, sent, stored, answer_stored, brings):
    asked = say(engine, sent, QUESTION, "assistant", stored=stored)
    between(engine)
    assert ("(after" in answered(engine, asked, stored=answer_stored)[0]) == brings


def test_a_time_carried_over_from_an_older_message_does_not_count(engine):
    asked = say(engine, EVENING - 180, QUESTION, "assistant", stored=EVENING)
    engine._store.add_message_relations([[(asked, "carried_stamp", None, 0, int(DAY.timestamp()))]])
    between(engine)
    assert answered(engine, asked)[0] == f"5:55 (after #{asked} assistant: {QUESTION})"


@pytest.mark.parametrize("seconds, brings", [(1, True), (120, True), (3601, False)])
def test_by_stored_times_alone_the_hour_counts_as_before(engine, seconds, brings):
    engine._config.event_time_dates = False
    asked = say(engine, NEXT_MORNING - seconds / 60, QUESTION, "assistant", timestamp=None)
    leaf(engine, asked)
    row = say(engine, EVENING + 1, "5:55", stored=NEXT_MORNING)
    line = section(read(engine, "date:2026-07-16")[1], "date:2026-07-16")["messages"][-1]
    assert line == f"#{row} 09:00 user: 5:55" + (f" (after #{asked} assistant: {QUESTION})" if brings else "")


def test_what_stands_right_before_is_not_repeated(engine):
    asked = say(engine, EVENING, QUESTION, "assistant")
    assert answered(engine)[0] == "5:55"
    called = say(engine, EVENING + 2, "Which bus?", "assistant", tool_calls=[
        {"id": "call-1", "type": "function", "function": {"name": "clarify", "arguments": "{}"}}])
    row = say(engine, EVENING + 3, "the red one")

    messages = section(read(engine)[1])["messages"]

    assert [line.split()[0] for line in messages[1:]] == [f"#{n}" for n in (asked, asked + 1, called, called, row)]
    assert messages[-1] == f"#{row} 23:42 user: the red one"


def test_a_message_stored_twice_did_not_follow_itself(engine):
    leaf(engine, say(engine, EVENING, "5:55"))
    row = say(engine, EVENING + 1, "5:55")
    assert section(read(engine)[1])["messages"][-1] == f"#{row} 23:40 user: 5:55"


def test_it_is_repeated_if_another_message_stands_between(engine):
    asked = say(engine, EVENING, QUESTION, "assistant")
    between(engine)
    assert answered(engine)[0] == f"5:55 (after #{asked} assistant: {QUESTION})"


@pytest.mark.parametrize("length", [160, 161])
def test_one_line_of_at_most_160_characters_the_end_of_it(engine, length):
    words = "The table\n\nstands.  " + "x" * (length - 19 - len(QUESTION)) + " " + QUESTION
    asked = say(engine, EVENING, words, "assistant")
    line, _ = answered(engine, asked)
    shown = line.removeprefix(f"5:55 (after #{asked} assistant: ").removesuffix(")")
    whole = " ".join(words.split())
    assert len(whole) == length and len(shown) == 160
    assert shown == (whole if length == 160 else "..." + whole[-157:])


def test_the_own_summary_in_front_of_it_is_taken_off(engine):
    covered = say(engine, 1, "covered")
    node = summed(engine, covered, "covered message summary")
    asked = say(engine, EVENING, (
        f"[Recent Summary (d0, node {node})]\ncovered message summary\n[Expand for details: node link]\n\nAnd the bus?"))
    with engine._store.connection as conn:
        conn.execute("INSERT INTO message_relations(store_id,kind) VALUES (?,'generated_unproven')", (asked,))
    between(engine)
    assert answered(engine)[0] == f"5:55 (after #{asked} user: And the bus?)"


def test_a_secret_is_masked_as_everywhere(engine):
    engine._store._ingest_protection_config = engine._config
    engine._config.sensitive_patterns_enabled = True
    engine._config.sensitive_patterns = ["api_key"]
    asked = say(engine, EVENING, "Is it api_key=sk-abcdefghijklmnopqrstuvwxyz123456 or not?", "assistant")
    line, payload = answered(engine, asked)
    assert "(after" in line and "abcdefghijklmnop" not in payload


# ---- the room
def test_it_goes_before_a_message_is_shortened(engine, monkeypatch):
    asked = say(engine, EVENING, QUESTION, "assistant")
    leaf(engine, asked)
    say(engine, EVENING + 1, "5:55")
    long = say(engine, EVENING + 2, "?")
    addition = f" (after #{asked} assistant: {QUESTION})"

    def answer(length):
        with engine._store.connection as conn:
            conn.execute("UPDATE messages SET content = ? WHERE store_id = ?", ("w" * length, long))
        payload, result = read(engine)
        return len(payload), addition in payload, section(result)["messages_shortened"], result["truncated"]

    size, *rest = answer(15_000)
    assert rest == [True, 0, False]
    fits = 15_000 + 20_000 - size
    assert answer(fits) == (20_000, True, 0, False)
    assert answer(fits + 1)[1:] == (False, 0, False)  # Without it all messages still stand whole.
    assert answer(fits + len(addition)) == (20_000, False, 0, False)
    assert answer(fits + len(addition) + 1)[1:] == (False, 1, True)


def test_a_summary_and_messages_that_just_fit_keep_every_byte(engine):
    asked = say(engine, EVENING, QUESTION, "assistant")
    node = leaf(engine, asked, text="what the summary says " * 1500)
    long_answer, short_answer = "x" * 41, "5:55".ljust(41)
    answer = say(engine, EVENING + 1, long_answer)
    last = say(engine, EVENING + 2, "w", "assistant")
    summary = section(read(engine)[1])["content"]
    with engine._dag.connection as conn:
        conn.execute("UPDATE summary_nodes SET summary = ? WHERE node_id = ?", (summary, node))
    payload, _ = read(engine)
    with engine._store.connection as conn:
        conn.execute("UPDATE messages SET content = ? WHERE store_id = ?", ("w" * (20_001 - len(payload)), last))
    base, result = read(engine)
    assert len(base) == 20_000 and not result["truncated"]

    with engine._store.connection as conn:
        conn.execute("UPDATE messages SET content = ? WHERE store_id = ?", (short_answer, answer))

    assert read(engine)[0] == base.replace(long_answer, short_answer)


def test_the_newest_addition_gets_the_room_first(engine):
    pairs = []
    for offset in (0, 3):
        asked = say(engine, EVENING + offset, QUESTION, "assistant")
        leaf(engine, asked)
        pairs.append((asked, say(engine, EVENING + offset + 1, "5:55")))
    last = say(engine, EVENING + 5, "w", "assistant")
    payload, _ = read(engine)
    oldest_suffix = f" (after #{pairs[0][0]} assistant: {QUESTION})"
    with engine._store.connection as conn:
        conn.execute("UPDATE messages SET content = ? WHERE store_id = ?", ("w" * (20_001 - len(payload) + len(oldest_suffix)), last))

    _, day = read(engine)
    older, newer = [line for line in section(day)["messages"] if "user: 5:55" in line]
    assert older == f"#{pairs[0][1]} 23:40 user: 5:55"
    assert newer == f"#{pairs[1][1]} 23:43 user: 5:55 (after #{pairs[1][0]} assistant: {QUESTION})"


def test_the_room_counts_every_character_as_it_is_sent(engine):
    """Quotation marks take two characters in the answer."""
    asked = say(engine, EVENING, 'He said "go" and "stay" and "wait" and "run" and "no".', "assistant")
    leaf(engine, asked)
    say(engine, EVENING + 1, "5:55")
    last = say(engine, EVENING + 2, "w", "assistant")
    full = len(read(engine)[0])
    with engine._store.connection as conn:
        conn.execute("UPDATE messages SET content = ? WHERE store_id = ?", ("w" * (20_001 - full), last))
    assert len(read(engine)[0]) == 20_000 and "(after" in read(engine)[0]
    with engine._store.connection as conn:
        conn.execute("UPDATE messages SET content = ? WHERE store_id = ?", ("w" * (20_002 - full), last))
    assert len(read(engine)[0]) <= 20_000 and "(after" not in read(engine)[0]


# ---- the reading, and everybody else's answers
def trace(engine):
    statements = []
    engine._dag.connection.set_trace_callback(statements.append)
    try:
        payload, _ = read(engine)
    finally:
        engine._dag.connection.set_trace_callback(None)
    return payload, len(statements)


def without(monkeypatch, engine):
    with monkeypatch.context() as off:
        off.setattr(recent, "_SHORT_ANSWER", -1)
        return trace(engine)


def test_one_query_for_all_short_answers(engine, monkeypatch):
    for n in range(50):
        say(engine, n, "yes")
    payload, count = trace(engine)
    assert (payload, count - 1) == without(monkeypatch, engine)


def test_and_one_more_if_there_is_something_to_show(engine, monkeypatch):
    for n in range(0, 60, 2):
        leaf(engine, say(engine, n, QUESTION, "assistant"))
        say(engine, n + 1, "yes")
    payload, count = trace(engine)
    assert payload.count("(after") == 30 and count - 2 == without(monkeypatch, engine)[1]


@pytest.mark.parametrize("words", ["Is there really no earlier bus for all of us?", "yes " * 11])
def test_other_answers_keep_their_bytes_and_cost_no_query(engine, monkeypatch, words):
    for n in range(500 if words.startswith("yes") else 5):
        say(engine, n, words)
        say(engine, n + 0.5, words if n else "Short, but the agent's.", "assistant")
    assert trace(engine) == without(monkeypatch, engine)


def test_a_day_too_long_to_stand_whole_is_not_asked(engine, monkeypatch):
    for n in range(400):
        say(engine, n, "yes")
        say(engine, n + 0.5, "word " * 20, "assistant")
    assert trace(engine) == without(monkeypatch, engine)


def test_without_the_index_the_line_stays(engine):
    asked = say(engine, EVENING, QUESTION, "assistant")
    engine._store._conn.execute("DROP INDEX idx_msg_session")
    assert answered(engine, asked)[0] == "5:55"


@pytest.mark.parametrize("words", ["é" * 20_001, "a\0" + "b" * 19_999], ids=["unicode", "embedded-nul"])
def test_sql_does_not_return_the_text_of_an_oversize_predecessor(engine, monkeypatch, words):
    asked = say(engine, EVENING, words, "assistant")
    execute = recent._RecentDayQueries.execute
    returned = []

    def observe(self, sql, params=()):
        cursor = execute(self, sql, params)
        if "WITH pair" in sql:
            def record(_, row):
                returned.append(row[-1])
                return row
            cursor.row_factory = record
        return cursor

    monkeypatch.setattr(recent._RecentDayQueries, "execute", observe)
    assert answered(engine, asked)[0] == "5:55"
    assert returned == [None, None]

    within_limit = words[:-1]
    with engine._store.connection as conn:
        conn.execute("UPDATE messages SET content = ? WHERE store_id = ?", (within_limit, asked))
    assert f" (after #{asked} assistant: ...{within_limit[-157:]})" in read(engine)[0]
    assert returned[-2:] == [None, within_limit]


def test_a_query_that_finishes_at_the_deadline_brings_nothing(engine, monkeypatch):
    asked = say(engine, EVENING, QUESTION, "assistant")
    execute = recent._RecentDayQueries.execute
    now = 0.0
    monkeypatch.setattr(recent, "monotonic", lambda: now)

    def late(self, sql, params=()):
        cursor = execute(self, sql, params)
        if "WITH pair" in sql:
            def finish(_, row):
                nonlocal now
                now = self.deadline
                return row
            cursor.row_factory = finish
        return cursor

    monkeypatch.setattr(recent._RecentDayQueries, "execute", late)
    assert answered(engine, asked)[0] == "5:55"
    assert now > 0


def test_beside_a_stored_text_and_without_time_for_it(engine, handles_only_reader, monkeypatch):  # noqa: F811
    asked = say(engine, EVENING, QUESTION, "assistant")
    leaf(engine, asked)
    engine._config.l3_truncate_tokens = 1  # A tiny day is asked too.
    build(handles_only_reader, DAY, model=lambda text, **_: ("The bus was asked about.", 5))
    row = say(engine, EVENING + 1, "5:55", stored=NEXT_MORNING)

    def last_line():
        day, = read(engine)[1]["sections"]
        assert day["kind"] == "rollup" and day["content"].endswith("The bus was asked about.")
        return day["messages"][-1]

    assert last_line() == f"#{row} 23:40 user: 5:55 (after #{asked} assistant: {QUESTION})"
    execute = recent._RecentDayQueries.execute

    def late(self, sql, params=()):
        if "WITH pair" in sql:
            raise recent._RecentQueryDeadline
        return execute(self, sql, params)
    monkeypatch.setattr(recent._RecentDayQueries, "execute", late)
    assert last_line() == f"#{row} 23:40 user: 5:55"
