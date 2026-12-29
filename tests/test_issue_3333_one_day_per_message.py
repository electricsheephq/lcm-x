"""Each message counts for one day, whoever asks (#3333): builder, reader, empty days and both ways to late messages."""

import json
import re
from datetime import timedelta

import pytest

from hermes_lcm import day_sources, recent, rollup_builder, tools
from hermes_lcm.adaptive_retrieval import _extract_search_leads
from hermes_lcm.dag import SummaryNode
from hermes_lcm.escalation import LargeSummaryInputRejected
from hermes_lcm.rollup_builder import build_day, build_month, build_week, run_rollup_maintenance
from hermes_lcm.rollup_periods import UTC_CALENDAR, RollupCalendar
from tests.test_issue_3688_recent_rest import CONVERSATION, CURRENT, FINALIZED, follow, read, section
from tests.test_issue_3688_recent_rest import reader as handles_only_reader  # noqa: F401
from tests.test_late_message_named_on_its_day import MONDAY, NEXT_MONDAY, SENT, TUESDAY, WEEK, again, leaf

WORDS = recent._recent_read_messages
WEDNESDAY, THURSDAY = MONDAY + timedelta(days=2), MONDAY + timedelta(days=3)
NINE = timedelta(hours=9)


@pytest.fixture(autouse=True)
def _no_hurry(monkeypatch):
    """On a slow machine the half second ends an answer early. Tests about time set the clock themselves."""
    monkeypatch.setattr(recent, "monotonic", lambda: 0.0)


def label(day):
    return f"date:{day.date()}"


class World:
    def __init__(self, engine, rollups):
        self.engine, self.rollups, self.requests = engine, rollups, []
        engine._config.rollup_from_first_level = True
        engine._config.l3_truncate_tokens = 1  # Tiny days are asked too.

    def model(self, text, **kwargs):
        """It tells whatever it is given, so an answer shows what the text was made of."""
        self.requests.append(text)
        return "Account: " + " / ".join(part.split("\n", 2)[-1].replace("\n", " ") for part in text.split("\n\n")), 5

    def say(self, stored, content, sent=None, **more):
        return again(self.engine, stored, sent or stored, content=content, **more)

    def leaf(self, *ids, text="A summary."):
        return leaf(self.engine, *ids, text=text)

    def build(self, *days, week=False, month=False):
        args = self.rollups, self.engine._dag, self.engine._config, CURRENT
        for day in days:
            row = build_day(*args, day.date(), summarizer=self.model)
            assert row is None or row["status"] == "ready"
        for wanted, build in ((week, build_week), (month, build_month)):
            if wanted:
                start = MONDAY.date() if build is build_week else MONDAY.date().replace(day=1)
                assert build(*args, start, summarizer=self.model)["status"] == "ready"

    def maintain(self, *days, monkeypatch):
        monkeypatch.setattr(rollup_builder, "summarize_with_escalation", self.model)
        run_rollup_maintenance(self.engine._dag, self.engine._config, CURRENT,
                               seed=[("day", day.date().isoformat()) for day in days])

    def status(self, kind, day):
        row = self.rollups.get_rollup(kind, day.date().isoformat(), CURRENT)
        return row and row["status"]

    def parts(self, day, period=None):
        """The sections of a day. A stored text that answers alone comes without the label of its day."""
        return [part for part in read(self.engine, period or label(day))[1]["sections"]
                if period in (None, label(day)) or part["period"] == label(day)]

    def day(self, day, period=None):
        """What an answer says of a day: its text and its messages."""
        return "\n".join("\n".join([part["content"], *part.get("messages", [])]) for part in self.parts(day, period))

    def text(self, period):
        return json.dumps(read(self.engine, period)[1]["sections"], ensure_ascii=False)


@pytest.fixture
def world(handles_only_reader, monkeypatch):  # noqa: F811
    monkeypatch.setattr(recent, "_recent_read_messages", WORDS)
    return World(*handles_only_reader)


@pytest.mark.parametrize("zone, midnight", [("UTC", "2026-07-07T00:00:00+00:00"), ("Europe/Berlin", "2026-03-30T00:00:00+02:00"),
                                            ("Europe/Berlin", "2026-10-26T00:00:00+01:00")], ids=["utc", "23-hours", "25-hours"])
def test_the_rule(zone, midnight):
    """A message of the last minute counts for the next day until 00:05, and for its own from then on."""
    from datetime import datetime
    end = datetime.fromisoformat(midnight).timestamp()
    calendar = UTC_CALENDAR if zone == "UTC" else RollupCalendar(zone, enabled=True)
    moment = lambda stored, sent: day_sources.message_moment(stored, sent, calendar)  # noqa: E731
    sent = end - 60
    assert moment(end + 299, sent) == end + 299
    assert moment(end + 300, sent) == sent
    assert moment(end + 300, None) == end + 300
    first_minute = calendar.bounds("day", calendar.day(sent))[0].timestamp() + 60
    assert moment(end - 1, first_minute) == end - 1  # Later on the same day.
    assert moment(end + 299, first_minute) == end + 299


CASES = {
    "on-time": (MONDAY + NINE, MONDAY + NINE, MONDAY),
    "over-midnight": (SENT, TUESDAY + timedelta(minutes=2), TUESDAY),
    "at-00:05": (SENT, TUESDAY + timedelta(minutes=5), MONDAY),
    "next-morning": (SENT, TUESDAY + NINE, MONDAY),
    "next-week": (SENT, NEXT_MONDAY + NINE, MONDAY),
    "clock-ahead": (TUESDAY + timedelta(minutes=1), TUESDAY - timedelta(minutes=1), MONDAY),
}


@pytest.mark.parametrize("index", [True, False], ids=["index", "no-index"])
@pytest.mark.parametrize("form", ["no summary", "summary", "mixed", "text"])
@pytest.mark.parametrize("case", CASES)
def test_everyone_finds_a_message_on_its_one_day(world, case, form, index):
    sent, stored, own = CASES[case]
    if not index:
        world.engine._dag.connection.execute("DROP INDEX idx_msg_conversation_observed")
    ids = [world.say(stored, "The key is under the third pot.", sent)]
    if form in ("mixed", "text"):
        ids += [world.say(day + timedelta(hours=12), f"Noon of {day:%A}.") for day in (MONDAY, TUESDAY, NEXT_MONDAY)]
    if form != "no summary":
        world.leaf(*ids, text="Under the third pot.")
    if form == "text":
        world.build(MONDAY, TUESDAY, NEXT_MONDAY)
    for day in (MONDAY, TUESDAY, NEXT_MONDAY):
        assert ("third pot" in world.day(day)) == (day == own), day
        result = read(world.engine, label(day))[1]
        assert (result["sections"] == []) == (day != own and form in ("no summary", "summary"))
        assert result.get("coverage", "complete") == "complete"
    assert world.text("14d").count("third pot") == 1


def test_a_day_text_holds_only_the_day(world):
    """Monday's correction was stored on Tuesday, in one summary with Tuesday's own news."""
    order = world.say(MONDAY + NINE, "Book the table for four.")
    world.leaf(order, text="A table for four.")
    world.leaf(world.say(TUESDAY + NINE, "Make it six.", SENT), world.say(TUESDAY + NINE, "The taxi is booked."), text="Six, and a taxi.")
    world.build(MONDAY, TUESDAY, week=True, month=True)
    assert "Make it six." not in "".join(world.requests) and "Six, and" not in "".join(world.requests)
    assert "six" not in world.day(TUESDAY) and "taxi is booked" in world.day(TUESDAY)
    monday, = world.parts(MONDAY)
    assert "for four" in monday["content"] and "six" not in monday["content"]
    assert monday["messages"][1].endswith("23:50 user: Make it six.") and monday["messages"][0].startswith("2026-07-06")
    part, = read(world.engine, WEEK)[1]["sections"]
    assert part["period_kind"] == "week" and "six" not in part["content"].lower()
    assert "Make it six." in "\n".join(part["messages"]) and part["uncovered"]["count"] == 1


def crossing(world, words=1, whole=False):
    ids = [world.say(MONDAY + timedelta(hours=20), "The boiler was ordered. " + "valve " * words),
           world.say(TUESDAY + timedelta(hours=8), "The plumber cancelled.")]
    if whole:
        world.leaf(world.say(MONDAY + NINE, "Raw early words."), text="The early summary.")
    return world.leaf(*ids, text="Boiler ordered, plumber cancelled.")


def test_a_shared_summary_that_does_not_fit_stands_beside_the_text(world):
    crossing(world, 900, whole=True)
    world.engine._config.leaf_chunk_tokens = 400
    world.build(MONDAY)
    request, = world.requests
    assert "The early summary." in request and "oiler" not in request and "cancelled" not in request
    monday, = world.parts(MONDAY)
    assert "The early summary." in monday["content"]
    assert "The boiler was ordered." in "\n".join(monday["messages"]) and "cancelled" not in json.dumps(monday)


def test_a_rejected_request_does_not_bring_the_shared_summary_back(world):
    crossing(world, whole=True)
    tell, world.model = world.model, None

    def model(text, **kwargs):
        if kwargs.get("one_try"):
            raise LargeSummaryInputRejected("too much")
        return tell(text)

    world.model = model
    world.build(MONDAY)
    request, = world.requests
    assert "The early summary." in request and "oiler" not in request
    assert "The boiler was ordered." in world.day(MONDAY) and "cancelled" not in world.day(MONDAY)


def test_a_day_of_one_shared_summary_still_gets_its_text(world):
    """Longer than one summary may read, and nothing else to tell: its messages are cut as in any summary."""
    crossing(world, 900)
    world.engine._config.leaf_chunk_tokens = 400
    world.build(MONDAY)
    request, = world.requests
    assert "The boiler was ordered." in request and "cancelled" not in request


def test_a_day_without_a_text_shows_no_shared_summary(world):
    crossing(world, whole=True)
    world.say(THURSDAY, "In no summary, so the long answer is made of days.")
    for day, own, other in ((MONDAY, "boiler was ordered", "cancelled"), (TUESDAY, "plumber cancelled", "ordered")):
        for period in (label(day), "14d"):
            text = world.day(day, period)
            assert own in text and other not in text and "Boiler ordered" not in text
    assert "The early summary." in world.day(MONDAY)


def test_hours_across_midnight_keep_the_summary_inside_them(world, monkeypatch):
    ids = [world.say(when, words) for when, words in (
        (TUESDAY - timedelta(hours=1), "Late words."), (TUESDAY + timedelta(hours=1), "Early words."))]
    world.leaf(*ids, text="The night.")
    now = TUESDAY + timedelta(hours=6)

    class Clock(recent.datetime):
        @classmethod
        def now(cls, tz=None):
            return now.astimezone(tz)

    monkeypatch.setattr(recent, "datetime", Clock)
    assert "The night." in world.text("last 12h")


# Copies.

@pytest.mark.parametrize("built", [False, True], ids=["summaries", "texts"])
def test_a_copy_is_no_news_of_the_day_it_was_stored_again(world, built):
    world.leaf(world.say(MONDAY + NINE, "The boiler was ordered."), text="The boiler.")
    copy = world.say(THURSDAY + NINE, "The boiler was ordered.", MONDAY + NINE)
    world.leaf(copy, text="The boiler again.")
    world.leaf(world.say(THURSDAY + NINE, "The boiler was ordered.", MONDAY + NINE), world.say(THURSDAY + NINE, "It is warm."),
               text="The boiler, and it is warm.")
    if built:
        world.build(MONDAY, THURSDAY, week=True)
        assert len(world.requests) == 3
    assert "oiler" not in world.day(THURSDAY) and "It is warm." in world.day(THURSDAY)
    assert world.text(label(MONDAY)).count("oiler") == 1 and "uncovered" not in world.text(label(MONDAY))
    if built:  # A copy that no summary holds kept the week from being served.
        world.say(THURSDAY + timedelta(hours=10), "The boiler was ordered.", MONDAY + NINE)
        part, = read(world.engine, WEEK)[1]["sections"]
        assert part["period_kind"] == "week" and "uncovered" not in part


@pytest.mark.parametrize("known", [True, False], ids=["original", "other-words"])
def test_a_copy_has_the_day_of_its_original(world, known):
    """Sent at 23:59, stored at 00:02 and again on Thursday."""
    sent = TUESDAY - timedelta(minutes=1)
    world.say(TUESDAY + timedelta(minutes=2), "Good night." if known else "Sleep well.", sent)
    world.say(THURSDAY + NINE, "Good night.", sent)
    assert ("Good night." in world.day(MONDAY)) != known
    assert ("Good night." in world.day(TUESDAY)) == known
    assert "Good night." not in world.day(THURSDAY)


def test_a_late_message_of_an_earlier_session_is_no_news_of_an_empty_day(world):
    world.engine._store.write_metadata_json([f"rotation_predecessor_session:{CURRENT}"], json.dumps("oldest"))
    world.say(TUESDAY + NINE, "Make it six.", SENT, session="oldest")
    world.say(WEDNESDAY + NINE, "It is warm.", session="oldest")
    assert "Make it six." in world.day(MONDAY) and "It is warm." in world.day(WEDNESDAY)
    assert read(world.engine, label(TUESDAY))[1]["sections"] == []


@pytest.mark.parametrize("held", [True, False], ids=["in-a-summary", "in-none"])
def test_a_copy_of_a_row_two_sessions_ago_has_its_day_only_if_that_day_has_it(world, held):
    """As above, but no answer lists that session's messages: without a summary the copy is the only way to the words."""
    world.engine._store.write_metadata_json([f"rotation_predecessor_session:{FINALIZED}"], json.dumps("oldest"))
    world.engine._store.write_metadata_json([f"rotation_predecessor_session:{CURRENT}"], json.dumps(FINALIZED))
    sent = TUESDAY - timedelta(minutes=1)
    first = world.say(TUESDAY + timedelta(minutes=2), "Good night.", sent, session="oldest")
    world.leaf(world.say(MONDAY + NINE, "It is warm."), *[first] * held)
    world.say(TUESDAY + NINE, "The taxi is booked.")
    world.say(THURSDAY + NINE, "Good night.", sent)
    assert ("Good night." in world.day(MONDAY)) != held
    assert ("Good night." in world.day(TUESDAY)) == held
    assert "Good night." not in world.day(THURSDAY)


def test_thousands_of_copies_hide_nothing(world):
    """On the day they were sent they are left out, and on the day of the copying they are no news."""
    engine = world.engine
    sent = [MONDAY + timedelta(hours=10, seconds=n) for n in range(1500)]
    with engine._store.connection as conn:
        conn.executemany(
            "INSERT INTO messages (session_id, conversation_id, role, content, timestamp, observed_at) VALUES (?, ?, 'user', ?, ?, ?)",
            [(CURRENT, CONVERSATION, f"Note {n}.", at.timestamp() + later, at.timestamp())
             for later in (0, 3 * 86_400, 3 * 86_400 + 7200) for n, at in enumerate(sent)])
        ids = [row[0] for row in conn.execute("SELECT store_id FROM messages ORDER BY store_id")]
    world.leaf(*ids[:1500], text="The notes.")
    thursday = world.say(THURSDAY + timedelta(hours=1), "It is warm.")
    late = world.say(THURSDAY + timedelta(hours=2), "Make it six.", SENT)
    result = read(engine, label(MONDAY))[1]
    assert result["sections"][0]["uncovered"]["store_ids"] == [late] and result["coverage"] == "complete"
    result = read(engine, label(THURSDAY))[1]
    assert result["sections"][0]["uncovered"]["store_ids"] == [thursday] and result["coverage"] == "complete"


# Times that can't be trusted.

def test_a_carried_time_does_not_move_a_message(world):
    """Hermes gave the new message the time of the one before it."""
    world.say(SENT, "Book the train.")
    new = world.say(TUESDAY + timedelta(minutes=12), "Cancel it.", SENT)
    with world.engine._store.connection as conn:
        conn.execute("INSERT INTO message_relations (store_id, kind) VALUES (?, 'carried_stamp')", (new,))
    assert "Cancel it." not in world.day(MONDAY)
    tuesday = section(read(world.engine, label(TUESDAY))[1], label(TUESDAY))
    assert tuesday["messages"] == ["2026-07-07 (UTC)", f"#{new} 00:12 user: Cancel it. (after #{new - 1} 2026-07-06 23:50 user: Book the train.)"]


def test_a_message_no_other_day_would_find_stays(world):
    """Two chats ago: the summary came along, its messages stayed in a session that no answer reaches."""
    world.leaf(world.say(TUESDAY + NINE, "Make it six.", SENT, session="long gone"), text="Six.")
    world.build(TUESDAY)
    assert "Make it six." not in world.day(MONDAY) and "Six." in world.day(TUESDAY)


# A text that turns out wrong.

def test_a_time_filled_in_later_moves_the_message(world, monkeypatch):
    world.leaf(world.say(MONDAY + NINE, "The boiler was ordered."), text="The boiler.")
    with world.engine._store.connection as conn:
        ids = [world.say(TUESDAY + NINE, "It was cancelled."), world.say(TUESDAY + NINE, "It is warm.")]
        conn.execute("UPDATE messages SET observed_at = NULL WHERE store_id = ?", ids[:1])
    world.leaf(*ids, text="Cancelled, warm.")
    world.build(MONDAY, TUESDAY, week=True, month=True)
    assert "cancelled" in world.day(TUESDAY).lower()
    asked = []
    world.engine._schedule_rollup_maintenance = lambda scope, seed=(): asked.append(seed)
    assert world.engine._store.backfill_observed_at(ids[0], SENT.timestamp())

    for period in (WEEK, "month:2026-07", label(TUESDAY)):
        text = world.text(period)
        assert '"week"' not in text and '"month"' not in text  # Their texts hold the wrong day's.
        assert "ancelled, warm" not in text and "It is warm." in text
    assert "It was cancelled." not in world.day(TUESDAY) and "It was cancelled." in world.day(MONDAY)
    assert asked == [(("day", "2026-07-07"),)] * len(asked) and asked

    world.requests.clear()
    world.maintain(MONDAY, TUESDAY, monkeypatch=monkeypatch)
    world.maintain(MONDAY, TUESDAY, monkeypatch=monkeypatch)
    assert [text.count("messages on this day") for text in world.requests] == [1, 0, 0]  # Tuesday, its week and its month.
    assert "2026-07-07T09" in world.requests[0] and "cancelled" not in "".join(world.requests).lower()
    assert world.status("month", MONDAY.replace(day=1)) == "ready"
    asked.clear()
    part, = read(world.engine, WEEK)[1]["sections"]
    assert part["period_kind"] == "week" and "It was cancelled." in "\n".join(part["messages"])
    world.maintain(MONDAY, TUESDAY, monkeypatch=monkeypatch)
    assert len(world.requests) == 3 and asked == []


def test_a_text_of_an_older_version_is_written_anew_once(world, monkeypatch):
    """It was made of whole summaries, and its fingerprint doesn't say so."""
    crossing(world, whole=True)
    world.build(MONDAY, TUESDAY, week=True)
    with world.rollups.connection as conn:
        nodes = [row[0] for row in conn.execute("SELECT node_id FROM summary_nodes")]
        rollup, mark = conn.execute(
            "SELECT rollup_id, source_fingerprint FROM lcm_rollups WHERE period_start = '2026-07-06' AND period_kind = 'day'").fetchone()
        assert mark.count(":") == 2
        conn.execute("UPDATE lcm_rollups SET source_fingerprint = ?, summary = 'Ordered and cancelled.' WHERE rollup_id = ?",
                     (mark.rpartition(":")[0], rollup))
        conn.execute("DELETE FROM lcm_rollup_sources WHERE rollup_id = ?", (rollup,))
        conn.executemany("INSERT INTO lcm_rollup_sources VALUES (?, ?)", [(rollup, node) for node in nodes])
    assert "cancelled" not in world.day(MONDAY)
    assert '"week"' not in world.text(WEEK)
    world.requests.clear()
    for _ in range(3):
        world.maintain(MONDAY, TUESDAY, monkeypatch=monkeypatch)
    assert sum("2026-07-06T20" in text for text in world.requests) == 1
    assert "The boiler was ordered." in world.day(MONDAY)


@pytest.mark.parametrize("why", ["earlier-session", "very-many"])
def test_a_wrong_text_is_not_served_where_the_day_would_not_take_a_text(world, why):
    """A stored section answers also for a day that two sessions share, or that has too many messages to count."""
    ids = [world.say(TUESDAY + NINE, "It was cancelled."), world.say(TUESDAY + NINE, "It is warm.", session=FINALIZED)]
    world.leaf(*ids, text="Cancelled, warm.")
    world.build(TUESDAY)
    with world.engine._store.connection as conn:
        conn.execute("UPDATE messages SET observed_at = ? WHERE store_id = ?", (SENT.timestamp(), ids[0]))
        if why == "very-many":
            conn.execute("UPDATE messages SET session_id = ?", (CURRENT,))
            conn.executemany("INSERT INTO messages (session_id, conversation_id, role, content, timestamp) VALUES (?, ?, 'tool', 'x', ?)",
                             [(CURRENT, CONVERSATION, TUESDAY.timestamp() + n) for n in range(2010)])
    asked = []
    world.engine._schedule_rollup_maintenance = lambda scope, seed=(): asked.append(seed)
    assert "ancelled" not in world.text(label(TUESDAY)) and asked == [(("day", "2026-07-07"),)]


def test_a_long_answer_takes_no_week_with_a_wrong_day(world, monkeypatch):
    days = [MONDAY + timedelta(days=n, hours=9) for n in range(7)]
    ids = [[world.say(day, f"Quiet {n}."), world.say(day, f"Calm {n}.")] for n, day in enumerate(days)]
    for pair in ids:
        world.leaf(*pair)
    world.build(*days, week=True)
    monkeypatch.setattr(tools, "_LCM_RECENT_MAX_RESPONSE_CHARS", 1500)
    assert [part["period"] for part in read(world.engine, "14d")[1]["sections"]] == [WEEK]
    with world.engine._store.connection as conn:
        conn.execute("UPDATE messages SET observed_at = ? WHERE store_id = ?", (SENT.timestamp(), ids[1][1]))
    sections = read(world.engine, "14d")[1]["sections"]
    assert sections and WEEK not in [part["period"] for part in sections]


def test_nothing_is_written_anew_because_a_message_came_late_or_again(world, monkeypatch):
    world.leaf(world.say(MONDAY + NINE, "The boiler was ordered."), text="The boiler.")
    world.build(MONDAY, week=True, month=True)
    world.requests.clear()
    asked = []
    world.engine._schedule_rollup_maintenance = lambda scope, seed=(): asked.append(seed)
    world.leaf(world.say(NEXT_MONDAY + NINE, "The boiler was ordered.", MONDAY + NINE),
               world.say(NEXT_MONDAY + NINE, "Make it six.", SENT), text="Late and again.")
    for period in (label(MONDAY), WEEK, label(NEXT_MONDAY)):
        read(world.engine, period)
    world.maintain(MONDAY, NEXT_MONDAY, monkeypatch=monkeypatch)
    assert world.requests == [] and asked == []
    assert world.status("day", MONDAY) == world.status("week", MONDAY) == "ready"
    assert "Make it six." in world.day(MONDAY)


# What stands beside the text.

def test_the_persons_words_keep_some_room_beside_a_full_text(world):
    world.leaf(world.say(MONDAY + NINE, "The boiler was ordered."), text="word " * 9000)
    world.model = lambda text, **kwargs: ("word " * 9000, 9000)
    world.build(MONDAY)
    world.say(TUESDAY + NINE, "Make it six.", SENT)
    payload, result = read(world.engine, label(MONDAY))
    monday, = result["sections"]
    assert monday["messages"][-1].endswith("user: Make it six.") and monday["content_truncated"]
    assert len(payload) > 19_500


@pytest.mark.parametrize("built", [False, True], ids=["summaries", "texts"])
def test_an_old_day_shows_its_late_words_also_when_a_newer_one_has_more(world, built):
    world.leaf(world.say(MONDAY + NINE, "Approved."), text="Approved.")
    if built:
        world.build(MONDAY)
    world.leaf(world.say(TUESDAY + NINE, "Withdrawn.", SENT), text="Withdrawn.")
    for n in range(60):
        world.say(THURSDAY + timedelta(hours=9, minutes=n), f"Friday's plan {n} " + "word " * 150)
    result = read(world.engine, WEEK)[1]
    assert "Withdrawn." in "\n".join(section(result, label(MONDAY))["messages"])
    assert section(result, label(THURSDAY))["messages"]


def test_what_does_not_fit_is_named_with_its_day_and_the_call(world):
    world.leaf(world.say(MONDAY + NINE, "Approved."), text="Approved.")
    world.build(MONDAY)
    late = [world.say(TUESDAY + timedelta(hours=9, seconds=n), f"{n} " + "word " * 3000, SENT) for n in range(4)]
    monday, = world.parts(MONDAY)
    assert monday["uncovered"]["store_ids"] == late[:0:-1] and monday["messages_shortened"] == 4
    assert follow(world.engine, monday["uncovered"])[0] >= set(late)


def test_of_very_many_messages_the_late_ones_are_read_first(world, monkeypatch):
    monkeypatch.setattr(recent, "_MOST_WORDS", 3)
    world.leaf(world.say(MONDAY + NINE, "Approved."), text="Approved.")
    world.build(MONDAY)
    late = world.say(MONDAY + timedelta(days=1, hours=1), "Withdrawn.", SENT)
    loose = [world.say(MONDAY + timedelta(hours=10, minutes=n), f"Note {n}.") for n in range(5)]
    monday, = world.parts(MONDAY)
    assert monday["messages"] == ["[3 messages left out]", "2026-07-06 (UTC)", f"#{loose[3]} 10:03 user: Note 3.",
                                  f"#{loose[4]} 10:04 user: Note 4.", f"#{late} 23:50 user: Withdrawn."]
    assert monday["messages_left_out"] == monday["omitted"] == 3 and monday["uncovered"]["count"] == 6
    assert follow(world.engine, monday["uncovered"])[0] >= {late, *loose}
    # Also in one section of several days, where others are newer.
    newer = [world.say(TUESDAY + timedelta(hours=10, minutes=n), f"Plan {n}.") for n in range(5)]

    class Clock(recent.datetime):
        @classmethod
        def now(cls, tz=None):
            return (TUESDAY + timedelta(hours=20)).astimezone(tz)

    monkeypatch.setattr(recent, "datetime", Clock)
    hours, = read(world.engine, "last 36h")[1]["sections"]
    assert [line.split()[0] for line in hours["messages"] if line[0] == "#"] == [f"#{row}" for row in (late, *newer[3:])]


def test_a_wrong_text_never_returns_when_the_room_runs_out(world, monkeypatch):
    crossing(world)
    world.leaf(world.say(WEDNESDAY + NINE, "Make it six.", SENT), world.say(WEDNESDAY + NINE, "It is warm."), text="Six and warm.")
    for period in (label(MONDAY), label(TUESDAY), label(WEDNESDAY)):
        full = read(world.engine, period)[0]
        for size in range(900, len(full), 40):
            monkeypatch.setattr(tools, "_LCM_RECENT_MAX_RESPONSE_CHARS", size)
            payload = tools.lcm_recent({"period": period}, engine=world.engine)
            assert "Six and warm" not in payload and "Boiler ordered" not in payload, size


def test_a_chat_that_changed_its_session(world):
    """The earlier session keeps its messages; a text is not served for a day that two sessions share."""
    engine = world.engine
    old = [world.say(MONDAY + NINE, "The boiler was ordered.", session=FINALIZED),
           world.say(TUESDAY + NINE, "Make it six.", SENT, session=FINALIZED),
           world.say(TUESDAY + NINE, "The taxi is booked.", session=FINALIZED)]
    engine._dag.add_node(SummaryNode(
        session_id=FINALIZED, summary="Boiler, six, taxi.", token_count=4, source_token_count=40, source_ids=old,
        source_type="messages", earliest_at=(MONDAY + NINE).timestamp(), latest_at=(TUESDAY + NINE).timestamp(),
        created_at=(TUESDAY + NINE).timestamp()))
    world.say(TUESDAY + timedelta(hours=10), "It is warm.")
    monday, tuesday = world.day(MONDAY), world.day(TUESDAY)
    assert "Make it six." in monday and "ordered" in monday and "taxi" not in monday
    assert "taxi is booked" in tuesday and "It is warm." in tuesday and "six" not in tuesday


# The second round of reviews (#3333).

def busy(world):
    """A Monday whose first and last hour stand in summaries with Sunday and Tuesday; one of them doesn't fit."""
    def many(start, tag):
        return [world.say(start + timedelta(minutes=n), f"{tag}{n} " + "word " * 100) for n in range(40)]

    for start, tag in ((MONDAY - timedelta(minutes=20), "a"), (MONDAY + NINE, "b"), (TUESDAY - timedelta(minutes=20), "c")):
        world.leaf(*many(start, tag), text=" ".join(f"{tag}{n}" for n in range(40)))
    world.engine._config.leaf_chunk_tokens = 3000


@pytest.mark.parametrize("why", ["no-room", "refused"])
@pytest.mark.parametrize("built_with", [False, True], ids=["built-off", "built-on"])
def test_with_the_switch_off_no_message_is_missing(world, monkeypatch, built_with, why):
    """Nobody names what a text lacks then, so a text holds its shared summaries whole, as before."""
    config = world.engine._config
    busy(world)
    if why == "refused":
        config.leaf_chunk_tokens = 20_000
        tell = world.model

        def model(text, **kwargs):
            if kwargs.get("one_try"):
                raise LargeSummaryInputRejected("too much")
            return tell(text)

        world.model = model
    config.event_time_dates = built_with
    world.build(MONDAY, TUESDAY, week=True)
    config.event_time_dates = False
    words = [f"a{n}" for n in range(20, 40)] + [f"b{n}" for n in range(40)] + [f"c{n}" for n in range(20)]
    asked = []
    world.engine._schedule_rollup_maintenance = lambda scope, seed=(): asked.append(seed)
    for period in (label(MONDAY), WEEK):
        text = world.text(period)
        assert [word for word in words if f"{word} " not in text and f'{word}"' not in text] == []
    assert bool(asked) == built_with  # A text made with the switch on lacks what stood beside it.
    if built_with:
        world.maintain(MONDAY, TUESDAY, monkeypatch=monkeypatch)
        asked.clear()
        assert read(world.engine, label(MONDAY))[1]["sections"][0]["kind"] == "rollup" and asked == []


def test_with_the_switch_off_a_text_without_the_late_ones_is_wrong(world, monkeypatch):
    """Tuesday has a summary with nothing but Monday's messages. With the switch on Tuesday's text says nothing of them."""
    world.leaf(world.say(MONDAY + NINE, "Book the table for four."), text="A table for four.")
    world.leaf(world.say(TUESDAY + NINE, "Make it six.", SENT), world.say(TUESDAY + NINE, "Cancel the taxi.", SENT), text="Six, no taxi.")
    world.leaf(world.say(TUESDAY + timedelta(hours=10), "It is warm."), text="It is warm.")
    world.build(MONDAY, TUESDAY, week=True, month=True)
    world.requests.clear()
    asked = []
    world.engine._schedule_rollup_maintenance = lambda scope, seed=(): asked.append(seed)
    assert "Six, no taxi." not in world.day(TUESDAY) and "Make it six." in world.day(MONDAY)
    world.maintain(MONDAY, TUESDAY, monkeypatch=monkeypatch)
    assert asked == [] and world.requests == []  # With the switch on it is right, and stays.
    world.engine._config.event_time_dates = False
    for _ in range(2):
        assert "Six, no taxi." in world.day(TUESDAY) and "Six, no taxi." in world.text(WEEK)
        world.maintain(MONDAY, TUESDAY, monkeypatch=monkeypatch)
    asked.clear()
    assert read(world.engine, WEEK)[1]["sections"][0]["kind"] == "rollup" and asked == []


@pytest.mark.parametrize("why", ["fits", "unknown-size", "many-behind-a-summary", "long-summary", "no-file"])
def test_with_the_switch_off_a_day_is_built_as_before(world, monkeypatch, why):
    """Its own messages in place of a shared summary, or all summaries whole."""
    from hermes_lcm import engine
    world.engine._config.event_time_dates = False
    crossing(world, whole=True)
    with world.engine._store.connection as conn:
        if why in ("unknown-size", "many-behind-a-summary"):
            conn.execute("UPDATE summary_nodes SET source_token_count = ? WHERE node_id = 1", (0 if why == "unknown-size" else 10**6,))
        if why == "long-summary":
            oversized = " word" * (world.engine._config.leaf_chunk_tokens + 1_000)
            conn.execute("UPDATE summary_nodes SET summary = summary || ? WHERE node_id = 1", (oversized,))
    if why == "no-file":
        def gone(*args, **kwargs):
            raise engine.LeafPrepUnavailable("no file")
        monkeypatch.setattr(engine, "_serialize_leaf_input", gone)
    world.build(MONDAY)
    assert ["The boiler was ordered." in world.requests[0], "Boiler ordered, plumber cancelled." in world.requests[0]] == [
        why == "fits", why != "fits"] and "The early summary." in world.requests[0]


@pytest.mark.parametrize("senders, two", [(("anna", "ben"), True), (("anna", "anna"), False), (("anna", None), False), ((None, "ben"), False)],
                         ids=["two", "one", "copy-unknown", "first-unknown"])
def test_the_same_word_of_two_people_is_no_copy(world, senders, two):
    rows = [world.say(day + NINE, "Yes.", MONDAY + NINE) for day in (MONDAY, THURSDAY)]
    with world.engine._store.connection as conn:
        conn.executemany("UPDATE messages SET sender_id = ?, sender_source = 'host' WHERE store_id = ?", list(zip(senders, rows)))
    monday, = world.parts(MONDAY)
    assert monday["uncovered"]["store_ids"] == (rows[::-1] if two else rows[:1])


@pytest.mark.parametrize("senders, copies", [((None, "anna", "ben"), [1]), ((None, "anna", "anna"), [1, 2]), ((None, "anna", "ben", "anna"), [1, 3]),
                                             (("anna", None, "ben"), [1])], ids=["two-people", "one", "two-and-a-copy", "copy-unknown"])
def test_a_row_without_a_sender_is_the_first_of_one_message_only(world, senders, copies):
    rows = [world.say(day + NINE, "Yes.", MONDAY + NINE) for day in (MONDAY, *[THURSDAY] * (len(senders) - 1))]
    with world.engine._store.connection as conn:
        conn.executemany("UPDATE messages SET sender_id = ?, sender_source = 'host' WHERE store_id = ?", list(zip(senders, rows)))
    monday, = world.parts(MONDAY)
    assert monday["uncovered"]["store_ids"] == [row for n, row in enumerate(rows) if n not in copies][::-1]


def test_a_carried_time_proves_no_copy(world):
    """The first "Yes." only got the time of the question; the second one was sent then."""
    world.say(MONDAY + NINE, "Shall we?")
    first = world.say(MONDAY + NINE + timedelta(minutes=20), "Yes.", MONDAY + NINE)
    with world.engine._store.connection as conn:
        conn.execute("INSERT INTO message_relations (store_id, kind) VALUES (?, 'carried_stamp')", (first,))
    second = world.say(THURSDAY + NINE, "Yes.", MONDAY + NINE)
    assert f"#{second} 09:00 user: Yes." in world.day(MONDAY)


def test_a_copy_of_a_row_two_sessions_ago_is_not_listed_beside_it(world):
    world.engine._store.write_metadata_json([f"rotation_predecessor_session:{CURRENT}"], json.dumps("oldest"))
    first = world.say(WEDNESDAY + NINE, "Good night.", session="oldest")
    world.say(THURSDAY + NINE, "Good night.", WEDNESDAY + NINE)
    wednesday, = world.parts(WEDNESDAY)
    assert wednesday["uncovered"]["store_ids"] == [first]


def test_a_text_of_cut_messages_can_turn_out_wrong_too(world, monkeypatch):
    ids = [world.say(TUESDAY + NINE, "The flight is cancelled."), world.say(TUESDAY + NINE, "valve " * 900), world.say(WEDNESDAY, "Next day.")]
    with world.engine._store.connection as conn:
        conn.execute("UPDATE messages SET observed_at = NULL WHERE store_id = ?", ids[:1])
    world.leaf(*ids, text="Cancelled, valves.")
    world.engine._config.leaf_chunk_tokens = 400
    world.build(TUESDAY)
    assert "cancelled" in world.parts(TUESDAY)[0]["content"]
    asked = []
    world.engine._schedule_rollup_maintenance = lambda scope, seed=(): asked.append(seed)
    world.day(TUESDAY)
    assert asked == []
    assert world.engine._store.backfill_observed_at(ids[0], SENT.timestamp())
    assert "cancelled" not in world.day(TUESDAY) and asked == [(("day", "2026-07-07"),)]
    world.maintain(TUESDAY, monkeypatch=monkeypatch)
    tuesday, = world.parts(TUESDAY)
    assert "valve" in tuesday["content"] and "cancelled" not in tuesday["content"] and len(asked) == 1


@pytest.mark.parametrize("limit, first", [(20_000, None), (9_000, 9_000)], ids=["refused", "too-long"])
def test_a_request_with_cut_messages_is_really_small(world, limit, first):
    """No single message is cut below 3,000 characters, so of many short ones some are left out, and named."""
    early = [world.say(MONDAY + NINE, "Early."), world.say(TUESDAY, "It is warm.")]
    world.leaf(*early, text="Early, warm.")  # Its message of Tuesday fits, uncut.
    ids = [world.say(TUESDAY + NINE + timedelta(minutes=n), f"n{n} " + "word " * 400) for n in range(40)]
    world.leaf(*ids, world.say(WEDNESDAY, "Next day."), text="Notes.")
    world.engine._config.leaf_chunk_tokens = limit
    sizes = []

    def model(text, **kwargs):
        sizes.append(rollup_builder.count_tokens(text))
        if kwargs.get("one_try"):
            raise LargeSummaryInputRejected("too much")
        return "Some notes.", 2

    world.model = model
    world.build(TUESDAY)
    assert 1000 < sizes[-1] <= 4000 and sizes[-2] <= (first or 20_000) and len(sizes) == 3 and sizes[0] <= 2 * limit + 200
    tuesday, = world.parts(TUESDAY)
    assert tuesday["content"].endswith("Some notes.") and tuesday["uncovered"]["count"] == 40


def refusing(world):
    """A model that takes no request with a day's own messages; the second request is the last one."""
    def model(text, **kwargs):
        world.requests.append(text)
        if kwargs.get("one_try"):
            raise LargeSummaryInputRejected("too much")
        return "Some notes.", 2

    world.model = model


def both_nights(world, night=(), words=900):
    """A day between two shared summaries, each with a question and ``night`` before the answer; the answers hold their fact in the middle."""
    def share(start, other, tag):
        ids = [world.say(start, f"What about {tag}?"), *(world.say(start, **one) for one in night),
               world.say(start, "word " * (words // 2) + f"The answer to {tag}. " + "word " * (words // 2), role="assistant"), world.say(other, "Other day.")]
        return world.leaf(*sorted(ids), text=f"All of {tag}.")

    world.leaf(world.say(TUESDAY + NINE, "Noon."), text="The noon.")
    return share(TUESDAY + timedelta(hours=1), MONDAY + timedelta(hours=23), "one"), share(
        TUESDAY + timedelta(hours=22), WEDNESDAY + timedelta(hours=1), "two")


def test_a_day_may_be_twice_as_long_as_a_first_level_summary(world):
    """What stands beside a day's text never gets into its week."""
    shared = both_nights(world)
    world.engine._config.leaf_chunk_tokens = 1500
    world.build(TUESDAY)
    request, = world.requests
    assert 1500 < rollup_builder.count_tokens(request) <= 3000
    assert all(words in request for words in ("The noon.", "The answer to one.", "The answer to two."))
    assert set(world.rollups.get_rollup("day", "2026-07-07", CURRENT)["source_node_ids"]) >= set(shared)
    assert not any("answer to" in "".join(part.get("messages", [])) for part in world.parts(TUESDAY))


@pytest.mark.parametrize("more", [0, 1, 4])
def test_a_day_trims_its_last_message_to_the_request_budget(world, more):
    world.engine._config.leaf_chunk_tokens = 120
    world.leaf(world.say(TUESDAY + NINE, "A long message " + "word " * 2_000),
               *(world.say(TUESDAY + NINE + timedelta(minutes=n), "Another one " + "word " * 2_000) for n in range(1, more + 1)),
               world.say(WEDNESDAY, "from another day"), text="Both days.")

    world.build(TUESDAY)
    request, = world.requests
    assert 0 < rollup_builder.count_tokens(request) <= 2 * world.engine._config.leaf_chunk_tokens
    assert "A long message" in request and "from another day" not in request


def test_what_tools_returned_gives_way_first(world):
    call = {"id": "call", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}
    night = [{"content": "", "role": "assistant", "tool_calls": [call]},
             {"content": "Exit code 0. " + "line of a log " * 700, "role": "tool", "tool_call_id": "call"}]
    both_nights(world, night)
    world.engine._config.leaf_chunk_tokens = 1500
    world.build(TUESDAY)
    request, = world.requests
    assert rollup_builder.count_tokens(request) <= 3000 and request.count("Exit code 0.") == 2 and request.count("line of a log") < 60
    assert all(words in request for words in ("The answer to one.", "The answer to two.")) and request.count("word " * 440) == 4


def small_window(world, tokens, refuse=()):
    """A model that refuses longer requests, and those with one of these words; else it tells the answers it was given."""
    def model(text, **kwargs):
        world.requests.append(text)
        if rollup_builder.count_tokens(text) > tokens or any(word in text for word in refuse):
            raise LargeSummaryInputRejected("context length exceeded")
        return " ".join(["Notes.", *re.findall(r"The (?:answer to \w+|noon)\.", text)]), 5

    world.model = model


def test_a_model_with_a_small_window_gets_each_night_in_a_request_of_its_own(world):
    """Cut to one request, the middle of each long answer would be missing in the day, its week and its month."""
    both_nights(world, words=4000)
    world.engine._config.leaf_chunk_tokens = 6000
    small_window(world, 6500)
    world.build(TUESDAY)
    wide, *nights, day = world.requests
    assert rollup_builder.count_tokens(wide) > 6500 and [text.count("The answer to") for text in nights] == [1, 1]
    assert rollup_builder.count_tokens(day) < 1000 and "Other day." not in "".join(world.requests)
    tuesday, = world.parts(TUESDAY)
    assert all(words in tuesday["content"] for words in ("The noon.", "The answer to one.", "The answer to two."))
    assert "uncovered" not in tuesday
    # A time that is filled in later for one of its messages makes the text wrong.
    question, = world.engine._dag.connection.execute("SELECT store_id FROM messages WHERE content = 'What about two?'").fetchone()
    asked = []
    world.engine._schedule_rollup_maintenance = lambda scope, seed=(): asked.append(seed)
    world.day(TUESDAY)
    assert asked == []
    with world.engine._store.connection as conn:
        conn.execute("UPDATE messages SET observed_at = ? WHERE store_id = ?", (SENT.timestamp(), question))
    assert "Notes." not in world.day(TUESDAY) and asked == [(("day", "2026-07-07"),)]


def test_what_is_cut_in_the_request_of_a_night_stands_beside_the_text(world):
    both_nights(world, words=7000)
    world.engine._config.leaf_chunk_tokens = 6000
    small_window(world, 6500)
    world.build(TUESDAY)
    assert len(world.requests) == 4 and all(rollup_builder.count_tokens(text) <= 6200 for text in world.requests[1:])
    # The long answer is cut a little more, not left out because of a few tokens.
    assert all("What about" in text and text.count("word") > 2000 for text in world.requests[1:3])
    tuesday, = world.parts(TUESDAY)
    assert "The noon." in tuesday["content"] and "The answer to" not in tuesday["content"] and tuesday["uncovered"]["count"] == 4


def test_a_day_with_many_shared_summaries_is_not_asked_for_one_by_one(world):
    """Each would cost a request, and compactions live on the same allowance (24 in ten minutes)."""
    world.leaf(world.say(TUESDAY + timedelta(hours=12), "The noon."), text="The noon.")
    for n in range(8):
        world.leaf(world.say(TUESDAY + NINE + timedelta(minutes=n), f"n{n} " + "word " * 1500),
                   world.say(TUESDAY + NINE + timedelta(minutes=n), f"Late {n}.", SENT), text="Notes.")
    world.engine._config.leaf_chunk_tokens = 6000
    small_window(world, 6500)
    world.build(TUESDAY)
    assert len(world.requests) == 2
    tuesday, = world.parts(TUESDAY)
    assert "The noon." in tuesday["content"] and tuesday["uncovered"]["count"] == 8


def test_a_night_that_is_refused_too_stands_beside_the_text(world):
    both_nights(world, words=4000)
    world.engine._config.leaf_chunk_tokens = 6000
    small_window(world, 6500, refuse=["What about one?"])
    world.build(TUESDAY)
    tuesday, = world.parts(TUESDAY)
    assert "The noon." in tuesday["content"] and "The answer to" not in tuesday["content"] and tuesday["uncovered"]["count"] == 4


def test_a_night_that_was_read_but_never_sent_stands_beside_the_text(world, monkeypatch):
    """One night fits; the second try, with short tool output, can't read the messages. Then the day's whole summaries go out alone."""
    both_nights(world, words=4000)
    world.engine._config.leaf_chunk_tokens = 3000
    read = rollup_builder._own_day_text

    def unreadable(*args):
        if args[-1]:
            raise OSError("gone")
        return read(*args)

    monkeypatch.setattr(rollup_builder, "_own_day_text", unreadable)
    world.build(TUESDAY)
    assert "The answer to" not in "".join(world.requests)
    tuesday, = world.parts(TUESDAY)
    assert "The noon." in tuesday["content"] and tuesday["uncovered"]["count"] == 4


def test_the_headings_count_for_the_size_of_the_second_request(world):
    """Many shared summaries with few words each."""
    for n in range(40):
        world.leaf(world.say(TUESDAY + NINE + timedelta(minutes=n), f"n{n} " + "word " * 60),
                   world.say(TUESDAY + NINE + timedelta(minutes=n), f"Late {n}.", SENT), text="Notes.")
    refusing(world)
    world.build(TUESDAY)
    assert 3000 < rollup_builder.count_tokens(world.requests[1]) <= 4000
    text = world.day(TUESDAY)
    assert all(f"n{n} " in world.requests[1] or f"n{n} " in text for n in range(40))


@pytest.mark.parametrize("first", ["user", "assistant"])
def test_the_second_request_keeps_both_sides(world, first):
    roles = [first, "assistant" if first == "user" else "user"]
    ids = [world.say(TUESDAY + NINE + timedelta(minutes=n), f"n{n} " + "word " * 200, role=roles[n % 2]) for n in range(40)]
    world.leaf(*ids, world.say(WEDNESDAY, "Next day."), text="Notes.")
    refusing(world)
    world.build(TUESDAY)
    said = [world.requests[1].count(side) for side in ("[USER]", "[ASSISTANT]")]
    assert said[0] == said[1] > 3


@pytest.mark.parametrize("built", [False, True], ids=["summaries", "texts"])
@pytest.mark.parametrize("loose", [False, True], ids=["all-in-summaries", "one-loose"])
def test_the_evidence_tool_still_gets_a_lead_to_a_shared_summary(world, built, loose):
    """It follows summaries and calls, not the numbers of single messages."""
    node = crossing(world)
    if loose:
        world.say(MONDAY + timedelta(hours=22), "Loose.")
    if built:
        world.build(MONDAY, TUESDAY)
    for period in (label(MONDAY), label(TUESDAY), WEEK):
        result = json.loads(tools.lcm_recent({"period": period}, engine=world.engine, require_summary_leads=True))
        assert not {"2026-07-06", "2026-07-07"}.intersection(gap["start"] for gap in result.get("empty_ranges", []))
        assert node in [lead.payload.get("node_id") for lead in _extract_search_leads(result, exact_store_ids=set())]


def test_a_wrong_text_does_not_return_when_the_time_runs_out(world, monkeypatch):
    ids = [world.say(TUESDAY + NINE, "It was cancelled."), world.say(TUESDAY + NINE, "It is warm.")]
    world.leaf(world.say(MONDAY + NINE, "The boiler was ordered."), text="The boiler.")
    world.leaf(*ids, text="Cancelled, warm.")
    world.build(MONDAY, TUESDAY, week=True)
    with world.engine._store.connection as conn:
        conn.execute("UPDATE messages SET observed_at = ? WHERE store_id = ?", (SENT.timestamp() - 3 * 86_400, ids[0]))
    probe = recent._probe_recent_day

    def until_monday(conn, family, start, *args, **kwargs):
        if start == MONDAY:
            raise recent._RecentQueryDeadline
        return probe(conn, family, start, *args, **kwargs)

    monkeypatch.setattr(recent, "_probe_recent_day", until_monday)
    result = read(world.engine, WEEK)[1]
    assert "ancelled" not in json.dumps(result) and result["incomplete"]
    assert [part["uncovered"]["store_ids"] for part in result["sections"]] == [ids[1:]]


@pytest.mark.xfail(strict=True, reason="Known (#3932 and v0.35.0 have it, too): the earlier chats of the same place close it.")
@pytest.mark.parametrize("sent, stored", [(TUESDAY + timedelta(hours=10),) * 2, (TUESDAY - timedelta(minutes=1), TUESDAY + timedelta(minutes=2))],
                         ids=["ordinary", "over-midnight"])
def test_a_loose_message_of_two_sessions_ago_on_a_day_with_other_news(world, sent, stored):
    for session, before in ((FINALIZED, "oldest"), (CURRENT, FINALIZED)):
        world.engine._store.write_metadata_json([f"rotation_predecessor_session:{session}"], json.dumps(before))
    world.say(TUESDAY + timedelta(hours=15), "The taxi is booked.")
    world.say(stored, "The key is under the third pot.", sent, session="oldest")
    assert "third pot" in world.day(TUESDAY)


def test_a_summary_without_an_end_is_found_like_the_others(world):
    """One look finds the summaries for all days of an answer."""
    nodes = [world.leaf(world.say(day + NINE, f"Noon of {day:%A}."), text=f"All of {day:%A}.") for day in (MONDAY, TUESDAY, WEDNESDAY)]
    world.say(THURSDAY, "In no summary, so the long answer is made of days.")
    before = world.text("14d")
    with world.engine._store.connection as conn:
        conn.execute("UPDATE summary_nodes SET latest_at = NULL, created_at = earliest_at WHERE node_id = ?", nodes[1:2])
    assert world.text("14d") == before and all(f"All of {day}." in before for day in ("Monday", "Tuesday", "Wednesday"))
