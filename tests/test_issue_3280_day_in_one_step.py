"""``lcm_recent`` gives the words of the messages no summary covers in its first answer (#3280)."""

import json
from datetime import timedelta
from unittest.mock import patch

import pytest

from hermes_lcm import recent, tools
from hermes_lcm.dag import SummaryNode
from tests.test_issue_3688_recent_rest import CONVERSATION, CURRENT, DAY, append, follow, read, section
from tests.test_issue_3688_recent_rest import reader as handles_only_reader  # noqa: F401

PERIOD = "date:2026-07-15"
READ_MESSAGES = recent._recent_read_messages


@pytest.fixture
def reader(handles_only_reader, monkeypatch):  # noqa: F811
    monkeypatch.setattr(recent, "_recent_read_messages", READ_MESSAGES)
    return handles_only_reader


def say(engine, minute, text, role="user", **more):
    at = DAY + timedelta(minutes=minute)
    with patch("hermes_lcm.store.time.time", return_value=at.timestamp()):
        return engine._store.append(
            CURRENT, {"role": role, "content": text, "timestamp": at.timestamp(), **more}, conversation_id=CONVERSATION)


def call(name, arguments="{}"):
    return {"id": f"call-{name}", "type": "function", "function": {"name": name, "arguments": arguments}}


def summed(engine, ids, text="what the summary says"):
    first, last = DAY.timestamp(), (DAY + timedelta(hours=1)).timestamp()
    return engine._dag.add_node(SummaryNode(
        session_id=CURRENT, depth=0, summary=text, token_count=5, source_token_count=50, source_ids=ids,
        source_type="messages", created_at=last, earliest_at=first, latest_at=last))


def test_a_short_day_stands_whole_in_the_first_answer(reader):
    engine, _ = reader
    ids = [say(engine, 485, "the roof leaks again"), say(engine, 486, "Which corner?", "assistant"),
           say(engine, 487, "north\nby the chimney"), say(engine, 488, "I'll note it.", "assistant")]

    _, result = read(engine)

    day = section(result)
    assert day["messages"] == [
        "2026-07-15 (UTC)",
        f"#{ids[0]} 08:05 user: the roof leaks again",
        f"#{ids[1]} 08:06 assistant: Which corner?",
        f"#{ids[2]} 08:07 user: north\nby the chimney",
        f"#{ids[3]} 08:08 assistant: I'll note it.",
    ]
    assert (day["messages_left_out"], day["messages_shortened"], day["omitted"]) == (0, 0, 0)
    # Nothing is left to load, so no further call is named; the handles stay.
    assert day["uncovered"].keys() == {"store_ids", "count", "newest_timestamp", "oldest_timestamp"}
    assert result["truncated"] is False


def test_tool_calls_stand_by_name_and_their_outputs_as_a_count(reader):
    engine, _ = reader
    say(engine, 0, "which mail was it?")
    first = say(engine, 1, "Looking.", "assistant", tool_calls=[call("mail_search", '{"query": "SECRET-ARGUMENT"}')])
    say(engine, 2, "SECRET-OUTPUT one", "tool", tool_call_id="call-mail_search")
    say(engine, 3, "", "assistant", tool_calls=[call("mail_search"), call("read_file")])
    say(engine, 4, "SECRET-OUTPUT two", "tool", tool_call_id="call-mail_search")
    last = say(engine, 5, "SECRET-OUTPUT three", "tool", tool_call_id="call-read_file")
    say(engine, 6, "The one of Monday.", "assistant")

    payload, result = read(engine)

    assert section(result)["messages"][2:5] == [
        f"#{first} 00:01 assistant: Looking.",
        f"#{first} to #{last} 00:01 tools: mail_search 2 times, read_file; 3 tool outputs",
        f"#{last + 1} 00:06 assistant: The one of Monday.",
    ]
    assert "SECRET" not in payload


@pytest.mark.parametrize("calls", ['[1, "x", null]', "{broken", '[{"name": "flat"}]', '[{"name": 7}]', "[]"])
def test_odd_stored_calls_do_not_lose_the_day(reader, calls):
    engine, _ = reader
    say(engine, 0, "hello there")
    odd = say(engine, 1, "an answer", "assistant")
    with engine._store._write_lock:
        engine._store._conn.execute("UPDATE messages SET tool_calls = ? WHERE store_id = ?", (calls, odd))
        engine._store._conn.commit()

    messages = section(read(engine)[1])["messages"]

    assert messages[1].endswith("user: hello there")
    assert messages[2].endswith("assistant: an answer")


def test_a_full_day_keeps_every_stretch_and_says_what_is_missing(reader):
    engine, _ = reader
    for hour in range(18):
        for turn in range(15):
            say(engine, 60 * hour + 2 * turn, f"asked-{hour}-{turn} " + "please " * 40)
            say(engine, 60 * hour + 2 * turn + 1, f"answered-{hour}-{turn} " + "indeed " * 200, "assistant")

    payload, result = read(engine)

    day = section(result)
    shown = [line for line in day["messages"] if line.startswith("#")]
    for hour in range(18):
        assert any(f"asked-{hour}-" in line for line in shown), hour
    gaps = [int(line.split()[0][1:]) for line in day["messages"] if line.endswith(" left out]")]
    assert sum(gaps) == day["messages_left_out"] == 18 * 30 - len(shown) == day["omitted"]
    assert day["messages_shortened"] == sum(line.endswith(" more characters]") for line in shown) > 0
    # The person's words come before the answers.
    assert sum(" user: " in line for line in shown) > 5 * sum(" assistant: " in line for line in shown)
    assert len(follow(engine, day["uncovered"])[0]) == 18 * 30
    assert result["truncated"] is True
    assert 19_000 < len(payload) <= tools._LCM_RECENT_MAX_RESPONSE_CHARS


def test_a_day_with_very_many_messages_is_shown_from_morning_to_evening(reader):
    engine, _ = reader
    for number in range(1900):
        say(engine, number * 0.75, f"message {number} " + "word " * 60, "assistant" if number % 2 else "user")

    day = section(read(engine)[1])

    shown = [int(line.split()[0][1:]) - 1 for line in day["messages"] if line.startswith("#")]
    assert len(shown) > 50
    assert max(later - earlier for earlier, later in zip([0, *shown], [*shown, 1900])) <= 100
    assert len(shown) + day["messages_left_out"] == 1900


def test_a_shortened_message_says_how_much_is_missing(reader):
    engine, _ = reader
    for minute in range(5):
        say(engine, minute, f"short {minute}")
    long = say(engine, 6, "long " * 10_000)

    result = read(engine)[1]

    day = section(result)
    line = day["messages"][-1]
    text, _, missing = line.removeprefix(f"#{long} 00:06 user: ").partition(" [... ")
    assert len(text) + int(missing.split()[0].replace(",", "")) == 50_000
    assert (day["messages_left_out"], day["messages_shortened"]) == (0, 1)
    assert "load_rest" in day["uncovered"]
    assert result["truncated"] is True


def test_a_summary_keeps_its_text_and_only_the_rest_is_added(reader, monkeypatch):
    engine, _ = reader
    covered = [say(engine, minute, f"covered {minute}") for minute in range(6)]
    summed(engine, covered, "what the summary says " * 700)
    for minute in range(90, 96):
        say(engine, minute, f"rest {minute} " + "word " * 300)
    with monkeypatch.context() as without:
        without.setattr(recent, "_recent_read_messages", lambda *_: None)
        before = read(engine)[1]

    after = read(engine)[1]

    day, old = section(after), section(before)
    assert day["content"] == old["content"] and day["leads"] == old["leads"]
    text = "\n".join(day["messages"])
    assert "covered" not in text
    assert all(f"rest {minute}" in text for minute in range(90, 96))


def test_a_covered_day_keeps_its_bytes(reader, monkeypatch):
    engine, _ = reader
    summed(engine, [say(engine, minute, f"covered {minute}") for minute in range(6)])
    with monkeypatch.context() as without:
        without.setattr(recent, "_recent_read_messages", lambda *_: None)
        before = read(engine)[0]

    assert read(engine)[0] == before
    assert '"messages"' not in before


def test_a_longer_window_gives_only_its_newest_uncovered_day(reader):
    engine, _ = reader
    say(engine, -600, "said the day before")
    say(engine, 10, "said on the day")

    result = read(engine, "7d")[1]

    assert "said on the day" in section(result)["messages"][1]
    assert "messages" not in section(result, "date:2026-07-14")


def test_the_retrieval_episode_keeps_its_own_leads(reader):
    engine, _ = reader
    for minute in range(6):
        say(engine, minute, f"message {minute}")

    day = section(json.loads(tools._recent.lcm_recent({"period": PERIOD}, engine=engine, require_summary_leads=True)))

    assert "messages" not in day
    assert day["uncovered"]["load_rest"]


def test_a_day_that_was_not_read_to_the_end_still_names_the_call(reader, monkeypatch):
    engine, _ = reader
    monkeypatch.setattr("hermes_lcm.day_sources._EXACT_MESSAGES_PER_SESSION", 20)
    for minute in range(30):
        append(engine, DAY + timedelta(minutes=minute), content=f"message {minute}")

    day = section(read(engine)[1])

    assert day["coverage_proof"] == "sampled"
    assert "message 29" in day["messages"][-1]
    assert day["uncovered"]["load_rest"][0]["partial"] is True
