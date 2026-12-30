"""``lcm_recent`` gives the words of the messages no summary covers in its first answer (#3280)."""

from datetime import timedelta
from unittest.mock import patch

import pytest

from hermes_lcm import recent, tools
from hermes_lcm.dag import SummaryNode
from hermes_lcm.schemas import LCM_RECENT
from tests.test_issue_3688_recent_rest import CONVERSATION, CURRENT, DAY, FINALIZED, NOW, append, follow, leaf, read, section
from tests.test_issue_3688_recent_rest import reader as handles_only_reader  # noqa: F401

PERIOD = "date:2026-07-15"
READ_MESSAGES = recent._recent_read_messages


@pytest.fixture(autouse=True)
def _no_hurry(monkeypatch):
    """On a slow machine the half second ends an answer early. Tests about time set the clock themselves."""
    monkeypatch.setattr(recent, "monotonic", lambda: 0.0)


@pytest.fixture
def reader(handles_only_reader, monkeypatch):  # noqa: F811
    monkeypatch.setattr(recent, "_recent_read_messages", READ_MESSAGES)
    return handles_only_reader


def say(engine, minute, text, role="user", session=CURRENT, **more):
    at = DAY + timedelta(minutes=minute)
    with patch("hermes_lcm.store.time.time", return_value=at.timestamp()):
        return engine._store.append(
            session, {"role": role, "content": text, "timestamp": at.timestamp(), **more}, conversation_id=CONVERSATION)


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


def test_a_day_that_was_not_read_to_the_end_still_names_the_call(reader, monkeypatch):
    engine, _ = reader
    monkeypatch.setattr("hermes_lcm.day_sources._EXACT_MESSAGES_PER_SESSION", 20)
    for minute in range(30):
        append(engine, DAY + timedelta(minutes=minute), content=f"message {minute}")

    day = section(read(engine)[1])

    assert day["coverage_proof"] == "sampled"
    assert day["messages"][0] == "[earlier messages of this period were not read]"
    assert "messages_left_out" not in day
    assert "message 29" in day["messages"][-1]
    assert day["uncovered"]["load_rest"][0]["partial"] is True


def test_words_behind_a_nul_character_are_kept(reader):
    engine, _ = reader
    row = say(engine, 0, "placeholder")
    with engine._store._write_lock:
        engine._store._conn.execute(
            "UPDATE messages SET content = ? WHERE store_id = ?", ("before\x00behind " + "x" * 30_000, row))
        engine._store._conn.commit()

    day = section(read(engine)[1])

    line = day["messages"][-1]
    assert "before\x00behind" in line
    assert line.endswith(" more characters]")
    assert day["messages_shortened"] == 1


def test_the_text_of_tool_outputs_is_not_read(reader):
    engine, _ = reader
    say(engine, 0, "run it")
    say(engine, 1, "x" * 1000, "tool", tool_call_id="call-1")
    statements = []
    engine._dag.connection.set_trace_callback(statements.append)
    try:
        read(engine)
    finally:
        engine._dag.connection.set_trace_callback(None)

    reading = [sql for sql in statements if "json_valid(tool_calls)" in sql]
    assert len(reading) == 1
    assert "length(content)" not in reading[0]


def test_tool_outputs_left_out_are_named_and_make_the_answer_truncated(reader):
    engine, _ = reader
    for number in range(100):
        say(engine, 2 * number, f"message {number} ".ljust(140, "x"))
        say(engine, 2 * number + 1, "output", "tool", tool_call_id=f"call-{number}")

    result = read(engine)[1]

    day = section(result)
    assert (day["messages_left_out"], day["messages_shortened"]) == (0, 0)
    gaps = [line for line in day["messages"] if line.endswith(" left out]")]
    shown = [line for line in day["messages"] if line.endswith("tools: 1 tool output")]
    assert gaps and set(gaps) == {"[1 tool output left out]"}
    assert len(gaps) + len(shown) == 100
    assert "load_rest" in day["uncovered"]
    assert result["truncated"] is True


def test_the_description_names_the_way_to_a_tool_output(reader):
    engine, _ = reader
    say(engine, 0, "run it")
    say(engine, 1, "", "assistant", tool_calls=[call("terminal")])
    output = say(engine, 2, "what the command printed", "tool", tool_call_id="call-terminal")

    day = section(read(engine)[1])

    assert f"to #{output} 00:01 tools: terminal; 1 tool output" in day["messages"][-1]
    assert "Open one message or tool output with lcm_expand(store_id=...)." in LCM_RECENT["description"]
    assert "what the command printed" in tools.lcm_expand({"store_id": output}, engine=engine)


@pytest.mark.parametrize("letters", ["paste ", "ข้อความยาว", "長い文章です。"])
def test_a_long_paste_fills_the_room(reader, letters):
    engine, _ = reader
    say(engine, 0, "look at this")
    say(engine, 1, (letters * 25_000)[:25_000])

    payload, result = read(engine)

    line = section(result)["messages"][-1]
    text = line.split(" user: ", 1)[1].split(" [... ")[0]
    assert text == (letters * 25_000)[:15_000]
    assert line.endswith(" [... 10,000 more characters]")
    assert len(payload) <= tools._LCM_RECENT_MAX_RESPONSE_CHARS


def test_a_full_day_in_thai_stays_under_the_limit(reader):
    engine, _ = reader
    for number in range(200):
        say(engine, number, f"{number} " + 'วันนี้เราคุยเรื่อง "หลังคา"\n' * 8, "assistant" if number % 2 else "user")

    payload, result = read(engine)

    assert 19_000 < len(payload) <= tools._LCM_RECENT_MAX_RESPONSE_CHARS
    assert section(result)["messages_left_out"] > 0


def test_a_summary_copy_is_not_shown_twice(reader):
    engine, _ = reader
    _, node = leaf(engine, DAY)
    observed = DAY + timedelta(seconds=1)
    append(engine, observed, content="original next turn")
    copy = append(engine, DAY + timedelta(seconds=2), observed, content=(
        f"[Recent Summary (d0, node {node})]\ncovered message summary\n[Expand for details: node link]\n\noriginal next turn"))
    with engine._store.connection as conn:
        conn.execute("INSERT INTO message_relations(store_id,kind) VALUES (?,'generated_unproven')", (copy,))

    day = section(read(engine)[1])

    assert "\n".join(day["messages"]).count("original next turn") == 1
    assert day["content"] == "covered message summary"


def test_messages_of_several_sessions_stand_in_the_order_they_were_sent(reader):
    engine, _ = reader
    say(engine, 1, "first, before the chat was continued", session=FINALIZED)
    say(engine, 3, "third")
    say(engine, 2, "second", "assistant", session=FINALIZED)

    messages = section(read(engine)[1])["messages"]

    assert [line.split(": ")[1].split(",")[0] for line in messages[1:]] == ["first", "second", "third"]


def test_times_are_those_of_the_persons_own_zone(reader):
    engine, _ = reader
    engine._config.local_days, engine._config.summary_time_zone = True, "Asia/Bangkok"
    with engine._store.connection as conn:
        conn.execute("INSERT OR REPLACE INTO metadata(key,value) VALUES ('rollup_time_zone','Asia/Bangkok')")
    row = say(engine, -60, "late in UTC, morning here")

    messages = section(read(engine)[1])["messages"]

    assert messages == ["2026-07-15 (Asia/Bangkok)", f"#{row} 06:00 user: late in UTC, morning here"]


def test_a_replayed_message_stands_at_the_time_it_was_sent(reader):
    engine, _ = reader
    later = say(engine, 120, "said at two")
    replayed = append(engine, DAY + timedelta(days=1, hours=1), DAY + timedelta(hours=1), content="said at one")

    messages = section(read(engine)[1])["messages"]

    assert messages == ["2026-07-15 (UTC)", f"#{replayed} 01:00 user: said at one", f"#{later} 02:00 user: said at two"]


def test_the_last_hours_over_midnight_name_both_dates(reader):
    engine, _ = reader
    midnight = NOW.replace(hour=0)
    rows = [append(engine, midnight + timedelta(minutes=minute), content=f"minute {minute}") for minute in (-10, 10)]

    messages = section(read(engine, "last 20h")[1], "last 20h")["messages"]

    assert messages == ["2026-07-15 (UTC)", f"#{rows[0]} 23:50 user: minute -10",
                        "2026-07-16 (UTC)", f"#{rows[1]} 00:10 user: minute 10"]


def carrier(engine, node, words, minute, observed_minute):
    at, observed = (DAY + timedelta(minutes=m) for m in (minute, observed_minute))
    copy = append(engine, at, observed, content=(
        f"[Recent Summary (d0, node {node})]\ncovered message summary\n[Expand for details: node link]" + words))
    with engine._store.connection as conn:
        conn.execute("INSERT INTO message_relations(store_id,kind) VALUES (?,'generated_unproven')", (copy,))
    return copy


def test_a_stored_summary_head_is_taken_off_without_a_search_for_the_original(reader):
    engine, _ = reader
    _, node = leaf(engine, DAY)
    say(engine, 1, "go on with the roof")
    alone = carrier(engine, node, "\n\nwords that stand nowhere else", 5, 5)
    again = carrier(engine, node, "\n\ngo on with the roof", 9, 9)
    carrier(engine, node, "\n\ngo on with the roof", 2, 1)
    carrier(engine, node, "", 10, 10)
    glued = carrier(engine, node, " glued to the head", 11, 11)
    statements = []
    engine._dag.connection.set_trace_callback(statements.append)
    try:
        messages = section(read(engine)[1])["messages"]
    finally:
        engine._dag.connection.set_trace_callback(None)

    assert messages[1].endswith("00:01 user: go on with the roof (after #1 user: covered message)")
    # The same words at another time are another message, and unknown words are never lost.
    assert messages[2:4] == [f"#{alone} 00:05 user: words that stand nowhere else",
                             f"#{again} 00:09 user: go on with the roof"]
    assert messages[4].startswith(f"#{glued} 00:11 user: [Recent Summary (d0, node {node})]")
    assert len(messages) == 5
    # No statement looks for a text in the whole session (650,000 messages in a long chat).
    assert not [sql for sql in statements if "content=" in sql.replace(" ", "")]


def test_a_copy_stored_before_its_original_is_not_shown_twice(reader):
    engine, _ = reader
    _, node = leaf(engine, DAY)
    carrier(engine, node, "\n\nthe next turn", 3, 3)
    original = say(engine, 3, "the next turn")

    assert section(read(engine)[1])["messages"][1:] == [f"#{original} 00:03 user: the next turn"]


def test_the_zone_for_stamps_alone_changes_nothing_in_the_messages(reader):
    engine, _ = reader
    for hour in range(24):
        for turn in range(12):
            say(engine, 60 * hour + turn, f"{hour}-{turn} " + "word " * 40, "assistant" if turn % 2 else "user")
    before = read(engine)[0]
    engine._config.summary_time_zone = "Asia/Tokyo"

    after, result = read(engine)

    assert after == before
    assert section(result)["messages"][0] == "2026-07-15 (UTC)"


def test_a_grouped_output_can_be_found_again(reader):
    engine, _ = reader
    say(engine, 1, "", "assistant", tool_calls=[call("mail"), call("read")])
    output = say(engine, 2, "found", "tool", tool_call_id="call-mail")
    say(engine, 3, "read", "tool", tool_call_id="call-read")
    say(engine, 4, "done", "assistant")
    say(engine, 5, "thanks")
    handles = section(read(engine)[1])["uncovered"]
    assert output not in handles["store_ids"] and output in follow(engine, handles)[0]


@pytest.mark.parametrize("minute, session", [(1439, CURRENT), (1440, FINALIZED)])
def test_tool_runs_start_again_at_midnight_or_in_another_session(reader, minute, session):
    engine, _ = reader
    for at, where in ((minute, session), (1441, CURRENT)):
        say(engine, at, "output", "tool", session=where, tool_call_id=str(at))
    lines = section(read(engine, "last 20h")[1], "last 20h")["messages"]
    assert sum("tools:" in line for line in lines) == 2
    assert "2026-07-16 (UTC)" in lines


def test_a_deadline_during_a_day_of_pastes_stops_reading_rows(reader, monkeypatch):
    engine, _ = reader
    for at in range(10):
        say(engine, at, "paste" * 10000)
    execute, fetched = recent._RecentDayQueries.execute, []

    class Pastes:
        def __iter__(self):
            for row in cursor:
                fetched.append(row[0])
                yield row

        def fetchall(self):
            return list(self)

    def watch(self, sql, params=()):
        nonlocal cursor
        result = execute(self, sql, params)
        if "json_valid(tool_calls)" in sql:
            cursor = result
            return Pastes()
        return result

    cursor = None
    monkeypatch.setattr(recent._RecentDayQueries, "execute", watch)
    monkeypatch.setattr(recent, "monotonic", lambda: 10.0 if fetched else 0.0)
    day = section(read(engine)[1])
    assert len(fetched) == 1 and day["uncovered"]["count"] == 10
