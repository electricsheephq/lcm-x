"""A message sent on one day and stored on a later one is named beside the stored text that does not hold it."""

import hashlib
import json
from datetime import timedelta
from unittest.mock import patch

import pytest

from hermes_lcm import day_sources, recent, tools
from hermes_lcm.dag import SummaryNode
from hermes_lcm.rollup_builder import build_day, build_week
from hermes_lcm.rollup_periods import RollupCalendar
from tests.test_issue_3688_recent_rest import CONVERSATION, CURRENT, DAY, FINALIZED, append, follow, read, reader, section  # noqa: F401

READ_MESSAGES = recent._recent_read_messages  # The shared ``reader`` answers without the words.
MONDAY = DAY - timedelta(days=9)  # 6 July 2026; the reader's own day is Thursday of the week after.
TUESDAY, NEXT_MONDAY = MONDAY + timedelta(days=1), MONDAY + timedelta(days=7)
SENT = MONDAY + timedelta(hours=23, minutes=50)
LATE = "The key is under the third pot."
MONDAY_LABEL, WEEK = "date:2026-07-06", "week:2026-W28"


def leaf(engine, *ids, text="A summary over midnight."):
    low, high = engine._dag.connection.execute(
        f"SELECT MIN(timestamp), MAX(timestamp) FROM messages WHERE store_id IN ({','.join('?' * len(ids))})", ids,
    ).fetchone()
    return engine._dag.add_node(SummaryNode(
        session_id=CURRENT, summary=text, token_count=4, source_token_count=40, source_ids=list(ids),
        source_type="messages", earliest_at=low, latest_at=high, created_at=high))


def no_model(*args, **kwargs):
    raise AssertionError("a quiet period is stored in its own words")


def build(world, *days, week=False, model=no_model, own=True):
    engine, rollups = world
    engine._config.rollup_from_first_level = own
    for day in days:
        assert build_day(rollups, engine._dag, engine._config, CURRENT, day.date(), summarizer=model)["status"] == "ready"
    if week:
        row = build_week(rollups, engine._dag, engine._config, CURRENT, MONDAY.date(), summarizer=model)
        assert row["status"] == "ready"


def monday(engine, stored=TUESDAY + timedelta(hours=9), late=1, words="The boiler was ordered."):
    """Monday's own message and the late ones in one summary, as a compaction after midnight leaves them."""
    first = append(engine, MONDAY + timedelta(hours=9), content=words)
    later = [append(engine, stored + timedelta(seconds=n), SENT + timedelta(seconds=n), content=LATE) for n in range(late)]
    return later, leaf(engine, first, *later)


@pytest.mark.parametrize("index", [True, False], ids=["index", "no-index"])
@pytest.mark.parametrize("zone", [None, "Asia/Bangkok"])
def test_a_late_message_is_named_beside_the_text_of_its_day(reader, index, zone):  # noqa: F811
    engine, rollups = reader
    if not index:
        engine._dag.connection.execute("DROP INDEX idx_msg_conversation_observed")
    if zone:
        engine._config.local_days, engine._config.summary_time_zone = True, zone
        rollups.calendar = RollupCalendar.from_config(engine._config)
        rollups.reconcile_calendar()
        shift = rollups.calendar.bounds("day", MONDAY.date())[0] - MONDAY
    else:
        shift = timedelta()
    first = append(engine, MONDAY + shift + timedelta(hours=9), content="The boiler was ordered.")
    late = append(engine, TUESDAY + shift + timedelta(hours=9), SENT + shift, content=LATE)
    leaf(engine, first, late)
    build(reader, MONDAY)
    _, result = read(engine, MONDAY_LABEL)
    day, = result["sections"]
    assert "The boiler was ordered." in day["content"] and LATE not in day["content"]
    stored = (TUESDAY + shift + timedelta(hours=9)).timestamp()
    assert day["uncovered"] == {
        "store_ids": [late], "newest_timestamp": stored, "count": 1, "oldest_timestamp": stored}
    assert not day["content_truncated"] and not result["truncated"]
    assert read(engine, "date:2026-07-07")[1]["sections"] == []  # It is no news of the day it was stored (#3333).


def test_the_summary_that_holds_it_covers_it(reader):  # noqa: F811
    engine, _ = reader
    monday(engine)
    _, result = read(engine, MONDAY_LABEL)
    day, = result["sections"]
    assert day["content"].endswith("A summary over midnight.") and "uncovered" not in day


@pytest.mark.parametrize("period, digest", [
    (MONDAY_LABEL, "6c0af94aab2e5809ec9f837ecf8f81ab6a3073123a800cbd4f324d9aa5a48a81"), (WEEK, "a8f255d59edb05c57529229902288ba27def44ea771935a2321dd6ba40491a2e"), ("14d", "122e25f8a3fb4847d1e9ca28e5c2f42adccc67e3d7c6761a978560d401ab0cd5")])
def test_without_a_late_message_the_answer_keeps_its_bytes(reader, period, digest):  # noqa: F811
    engine, _ = reader
    ids = [append(engine, when, content=words) for when, words in [
        (MONDAY + timedelta(hours=9), "The boiler was ordered."),
        # A turn over midnight: stored within five minutes, so it stays with Tuesday.
        (TUESDAY + timedelta(seconds=30), "It costs 900 crowns."), (TUESDAY + timedelta(hours=8), "It was cancelled.")]]
    with engine._store.connection as conn:
        conn.execute("UPDATE messages SET observed_at = ? WHERE store_id = ?", ((TUESDAY - timedelta(seconds=9)).timestamp(), ids[1]))
    leaf(engine, *ids)
    build(reader, MONDAY, TUESDAY, week=True)
    assert hashlib.sha256(read(engine, period)[0].encode()).hexdigest() == digest


@pytest.mark.parametrize("stored", [TUESDAY, NEXT_MONDAY], ids=["same-week", "next-week"])
def test_a_week_names_what_its_days_name(reader, stored):  # noqa: F811
    engine, _ = reader
    (late,), _ = monday(engine, stored + timedelta(hours=9))
    build(reader, MONDAY, week=True)
    _, result = read(engine, WEEK)
    week, = result["sections"]
    assert "The boiler was ordered." in week["content"] and week["period_kind"] == "week"
    assert LATE not in week["content"] and week["uncovered"]["store_ids"] == [late]


@pytest.mark.parametrize("stored", [TUESDAY, NEXT_MONDAY], ids=["same-week", "next-week"])
def test_a_long_window_still_takes_the_week(reader, monkeypatch, stored):  # noqa: F811
    """A late message must not cost a window that is too long for its days the text of the week."""
    engine, _ = reader
    (late,), _ = monday(engine, stored + timedelta(hours=9))
    days = [TUESDAY + timedelta(days=n) for n in range(6)]
    for day in days:
        leaf(engine, append(engine, day + timedelta(hours=12), content="Quiet."), append(engine, day + timedelta(hours=13)))
    model = lambda text, **kwargs: ("Dated account.", 1)  # noqa: E731
    build(reader, MONDAY, *days, week=True, model=model)
    monkeypatch.setattr(tools, "_LCM_RECENT_MAX_RESPONSE_CHARS", 1500)
    _, result = read(engine, "14d")
    week = section(result, WEEK)
    assert week["content"] and week["uncovered"]["store_ids"] == [late]


def test_more_late_messages_than_handles_can_all_be_loaded(reader):  # noqa: F811
    engine, _ = reader
    late, _ = monday(engine, late=5)
    build(reader, MONDAY)
    _, result = read(engine, MONDAY_LABEL)
    day, = result["sections"]
    assert day["uncovered"]["store_ids"] == late[:1:-1] and day["uncovered"]["count"] == 5
    assert set(late) <= follow(engine, day["uncovered"])[0]


def test_it_is_named_when_the_text_fills_the_answer(reader):  # noqa: F811
    engine, _ = reader
    (late,), _ = monday(engine, words="The boiler was ordered.")
    build(reader, MONDAY)
    plain = len(read(engine, MONDAY_LABEL)[0])
    with engine._dag.connection as conn:
        conn.execute("UPDATE lcm_rollups SET summary = summary || ?", ("x" * (20_000 - plain + 100),))
    _, result = read(engine, MONDAY_LABEL)
    day, = result["sections"]
    assert day["uncovered"]["store_ids"] == [late] and day["content_truncated"] and result["truncated"]
    assert len(day["content"]) > 19_000


@pytest.mark.parametrize("caught_up", [False, True], ids=["on-time", "caught-up"])
def test_it_stands_beside_a_message_no_summary_holds(reader, caught_up):  # noqa: F811
    engine, _ = reader
    (late,), _ = monday(engine)
    build(reader, MONDAY)
    if caught_up:  # The mark of a text that the catch-up built later.
        with engine._dag.connection as conn:
            conn.execute("UPDATE lcm_rollups SET source_fingerprint = 'catchup:' || source_fingerprint")
    loose = append(engine, MONDAY + timedelta(hours=12), content="In no summary.")
    _, result = read(engine, MONDAY_LABEL)
    day, = result["sections"]
    assert day["source"] == "rollup" and "The boiler was ordered." in day["content"]
    assert day["uncovered"]["store_ids"] == [late, loose] and day["uncovered"]["count"] == 2


@pytest.mark.parametrize("period, digest", [  # The bytes of main before late messages were named.
    (MONDAY_LABEL, "e4a3419e614c0935eb40f2e09b11a2bb38bfdc429d5e5d04e43ca7b17f1acda6"),
    (WEEK, "82562026c88062117143d829e8b396939f0d8822cb8c48d23851e785d0293d87"),
    ("14d", "3e8024f6716278522a511668e9c174a4655719ae78ff0a582d148f09e696ce8d")])
def test_beside_a_text_of_the_older_form_nothing_changes(reader, period, digest):  # noqa: F811
    """It is made of whole summaries, and these hold the late message."""
    engine, _ = reader
    monday(engine, NEXT_MONDAY + timedelta(hours=9))
    append(engine, DAY, content="In no summary, so the long answer is made of days.")
    build(reader, *(MONDAY + timedelta(days=n) for n in range(8)), week=True, own=False,
          model=lambda text, **kwargs: ("Dated account.", 1))
    payload, result = read(engine, period)
    assert any(part.get("kind") == "rollup" and "Dated account." in part["content"] for part in result["sections"])
    assert hashlib.sha256(payload.encode()).hexdigest() == digest


@pytest.mark.parametrize("sampled", [False, True], ids=["exact", "sampled"])
def test_a_nearly_full_week_stays_within_the_limit(reader, monkeypatch, sampled):  # noqa: F811
    engine, _ = reader
    leaf(engine, append(engine, MONDAY + timedelta(hours=8), content="Early."))
    (late,), _ = monday(engine, NEXT_MONDAY + timedelta(hours=9))
    build(reader, MONDAY, week=True)
    plain = len(read(engine, WEEK)[0])
    if sampled:
        monkeypatch.setattr(day_sources, "_EXACT_MESSAGES_PER_SESSION", 1)
    with engine._dag.connection as conn:  # Without the note the text would just fit.
        conn.execute("UPDATE lcm_rollups SET summary = summary || ? WHERE period_kind = 'week'", ("x" * (20_050 - plain),))
    _, result = read(engine, WEEK)
    week, = result["sections"]
    assert week["period_kind"] == "week" and week["uncovered"]["store_ids"] == [late]
    assert week["content_truncated"] and result["truncated"] and len(week["content"]) > 19_000
    assert week.get("coverage_proof") == ("sampled" if sampled else None)


def test_a_check_cut_short_says_so(reader, monkeypatch):  # noqa: F811
    engine, _ = reader
    monday(engine)
    build(reader, MONDAY)

    def cut(*args, **kwargs):
        raise recent._RecentQueryDeadline

    monkeypatch.setattr(recent, "late_rows", cut)
    _, result = read(engine, MONDAY_LABEL)
    assert result["coverage"] == "incomplete" and result["incomplete"]


def again(engine, stored, sent=SENT, *, content=LATE, role="user", conversation=CONVERSATION, session=CURRENT, **fields):
    """One row as Hermes stores it: ``sent`` is the message's own time, ``stored`` the time of this row."""
    message = {"role": role, "content": content, **fields} | ({"timestamp": sent.timestamp()} if sent else {})
    with patch("hermes_lcm.store.time.time", return_value=stored.timestamp()):
        return engine._store.append(session, message, conversation_id=conversation)


def named(engine, period):
    part, = read(engine, period)[1]["sections"]
    assert part["kind"] == "rollup" and "The boiler was ordered." in part["content"]
    return part.get("uncovered", {}).get("store_ids", [])


LATER = [TUESDAY + timedelta(hours=9), TUESDAY + timedelta(hours=11), NEXT_MONDAY + timedelta(hours=9)]


@pytest.mark.parametrize("copies", [1, 3])
def test_a_copy_of_a_message_of_the_day_is_not_named(reader, copies):  # noqa: F811
    """Hermes can store a message again later with its old time; the day holds it already."""
    engine, _ = reader
    leaf(engine, append(engine, MONDAY + timedelta(hours=9), content="The boiler was ordered."),
         again(engine, SENT), *(again(engine, stored) for stored in LATER[-copies:]))
    build(reader, MONDAY, week=True)
    assert LATE in read(engine, MONDAY_LABEL)[1]["sections"][0]["content"]
    assert named(engine, MONDAY_LABEL) == named(engine, WEEK) == []


def test_of_several_late_copies_the_first_is_named(reader):  # noqa: F811
    engine, _ = reader
    ids = [again(engine, stored) for stored in LATER]
    leaf(engine, append(engine, MONDAY + timedelta(hours=9), content="The boiler was ordered."), *ids)
    build(reader, MONDAY, week=True)
    assert named(engine, MONDAY_LABEL) == named(engine, WEEK) == ids[:1]


def test_the_same_words_sent_twice_are_two_messages(reader):  # noqa: F811
    engine, _ = reader
    ids = [again(engine, stored, SENT + timedelta(seconds=n), content="Yes.") for n, stored in enumerate(LATER[:2])]
    leaf(engine, append(engine, MONDAY + timedelta(hours=9), content="The boiler was ordered."), *ids)
    build(reader, MONDAY)
    assert named(engine, MONDAY_LABEL) == ids[::-1]


def test_a_first_row_without_a_chat_id_counts(reader):  # noqa: F811
    """The reader takes such a row of this session for the chat's own everywhere else, too."""
    engine, _ = reader
    leaf(engine, append(engine, MONDAY + timedelta(hours=9), content="The boiler was ordered."),
         again(engine, SENT, conversation=""), again(engine, LATER[0]))
    build(reader, MONDAY)
    assert named(engine, MONDAY_LABEL) == []


def test_the_same_words_on_two_days_are_two_messages(reader):  # noqa: F811
    engine, _ = reader
    sunday = MONDAY - timedelta(hours=4)
    ids = [again(engine, sunday, sunday, content="Yes."), append(engine, MONDAY + timedelta(hours=9), content="The boiler was ordered."),
           again(engine, LATER[0], content="Yes.")]
    leaf(engine, *ids)
    build(reader, MONDAY)
    assert named(engine, MONDAY_LABEL) == ids[2:]


@pytest.mark.parametrize("held", ["first", "copy", "none"])
def test_a_copy_outside_the_summary_is_no_second_message(reader, held):  # noqa: F811
    """The first late row is named once, whether a summary of the day holds it, its copy or neither."""
    engine, _ = reader
    sunday = append(engine, MONDAY - timedelta(hours=9))
    boiler = append(engine, MONDAY + timedelta(hours=9), content="The boiler was ordered.")
    ids = [again(engine, stored) for stored in LATER[:2]]
    leaf(engine, sunday, boiler, *({"first": ids[:1], "copy": ids[1:], "none": []}[held]))
    build(reader, MONDAY)
    assert named(engine, MONDAY_LABEL) == ids[:1]
    assert read(engine, MONDAY_LABEL)[1]["sections"][0]["uncovered"]["count"] == 1


def test_a_copy_is_not_listed_on_the_day_it_was_stored_again(reader):  # noqa: F811
    engine, _ = reader
    boiler = append(engine, MONDAY + timedelta(hours=9), content="The boiler was ordered.")
    leaf(engine, boiler, again(engine, SENT), append(engine, TUESDAY + timedelta(hours=8)))
    again(engine, LATER[0])
    build(reader, MONDAY, TUESDAY)
    assert "uncovered" not in read(engine, "date:2026-07-07")[1]["sections"][0]
    assert LATE in read(engine, MONDAY_LABEL)[1]["sections"][0]["content"] and named(engine, MONDAY_LABEL) == []


@pytest.mark.parametrize("sent, stored", [
    (MONDAY + timedelta(minutes=1), MONDAY - timedelta(minutes=1)), (TUESDAY - timedelta(minutes=1), TUESDAY + timedelta(minutes=1)),
], ids=["stored-before-the-day", "stored-after-it"])
def test_a_copy_has_the_day_of_its_first_row(reader, sent, stored):  # noqa: F811
    """That is the neighbouring day, where the first row counts; it is no late message of the day it was sent (#3333)."""
    engine, _ = reader
    first = again(engine, stored, sent)
    leaf(engine, append(engine, MONDAY - timedelta(hours=9)), first,
         append(engine, MONDAY + timedelta(hours=9), content="The boiler was ordered."), append(engine, TUESDAY + timedelta(hours=8)))
    again(engine, LATER[0], sent)
    build(reader, MONDAY)
    assert named(engine, MONDAY_LABEL) == []
    beside, = read(engine, f"date:{stored.date()}")[1]["sections"]
    assert first in beside["uncovered"]["store_ids"] and beside["uncovered"]["count"] == 2


@pytest.mark.parametrize("known", [False, True], ids=["message", "copy"])
def test_a_week_counts_a_row_of_two_days_once(reader, known):  # noqa: F811
    """A late row in no summary counts for the day it was sent; a copy of it is not counted."""
    engine, _ = reader
    wednesday = MONDAY + timedelta(days=2, hours=9)
    ids = [append(engine, MONDAY + timedelta(hours=9), content="The boiler was ordered.")]
    ids += [again(engine, SENT, content="The plumber comes at ten.")] if known else []
    early = again(engine, LATER[0], content="The plumber comes at ten.")
    late = again(engine, LATER[2], wednesday)
    leaf(engine, *ids, append(engine, wednesday), late)
    build(reader, MONDAY, wednesday, week=True)
    week = next(part for part in read(engine, WEEK)[1]["sections"] if part.get("period_kind") == "week")
    assert week["uncovered"]["store_ids"] == [late, early][:2 - known] and week["uncovered"]["count"] == 2 - known


@pytest.mark.parametrize("held", [True, False], ids=["held", "not-held"])
@pytest.mark.parametrize("linked", [True, False], ids=["earlier-session", "another-chat"])
def test_a_first_row_counts_only_if_the_day_has_it(reader, linked, held):  # noqa: F811
    """A row of an earlier session that no summary holds is in no list: the copy is the only way to the message."""
    engine, _ = reader
    if linked:
        engine._store.write_metadata_json([f"rotation_predecessor_session:{CURRENT}"], json.dumps("elsewhere"))
    boiler = append(engine, MONDAY + timedelta(hours=9), content="The boiler was ordered.")
    first = again(engine, SENT, session="elsewhere")
    copy = again(engine, LATER[0])
    leaf(engine, append(engine, MONDAY - timedelta(hours=9)), boiler, *[first] * held)
    build(reader, MONDAY)
    assert named(engine, MONDAY_LABEL) == [copy] * (not held)


def test_the_unsummarized_end_of_a_chat_stays_reachable_after_two_moves(reader):  # noqa: F811
    """80 of 100 messages are in a summary; after the first move Hermes stores the last 20 again, then the chat moves again."""
    engine, _ = reader
    engine._store.write_metadata_json([f"rotation_predecessor_session:{FINALIZED}"], json.dumps("oldest"))
    sent = [MONDAY + timedelta(hours=9, minutes=n) for n in range(100)]
    old = [again(engine, when, when, content=f"Note {n}.", session="oldest") for n, when in enumerate(sent)]
    leaf(engine, *old[:80], text="The boiler was ordered.")
    copies = [again(engine, TUESDAY + timedelta(hours=9, seconds=n), sent[n], content=f"Note {n}.", session=FINALIZED)
              for n in range(80, 100)]
    build(reader, MONDAY, model=lambda text, **kwargs: ("The boiler was ordered.", 5))
    assert named(engine, MONDAY_LABEL) == copies[:16:-1]
    uncovered = read(engine, MONDAY_LABEL)[1]["sections"][0]["uncovered"]
    assert uncovered["count"] == 20 and set(copies) <= follow(engine, uncovered)[0]


def test_two_thousand_copies_do_not_hide_the_one_late_message(reader):  # noqa: F811
    """No more than 2,000 late messages of a session are read; the copies are taken out before."""
    engine, _ = reader
    append(engine, MONDAY + timedelta(hours=9), content="The boiler was ordered.")
    late = again(engine, LATER[0])
    with engine._store.connection as conn:
        conn.executemany(
            "INSERT INTO messages (session_id, conversation_id, role, content, timestamp, observed_at) "
            "VALUES (?, ?, 'user', ?, ?, ?)",
            [(CURRENT, CONVERSATION, f"Note {n}.", stored.timestamp() + n, (MONDAY + timedelta(hours=10, seconds=n)).timestamp())
             for stored in (MONDAY + timedelta(hours=10), *(LATER[1] + timedelta(hours=hour) for hour in (0, 1, 2)))
             for n in range(700)])
        ids = [row[0] for row in conn.execute("SELECT store_id FROM messages ORDER BY store_id")]
    leaf(engine, *ids)
    build(reader, MONDAY, model=lambda text, **kwargs: ("The boiler was ordered.", 5))
    assert named(engine, MONDAY_LABEL) == [late]
    day, = read(engine, MONDAY_LABEL)[1]["sections"]
    assert day["uncovered"]["count"] == 1 and "coverage_proof" not in day


def test_a_message_that_is_listed_itself_stands_for_its_copy(reader):  # noqa: F811
    engine, _ = reader
    ids = [append(engine, MONDAY + timedelta(hours=9), content="The boiler was ordered."), again(engine, SENT)]
    leaf(engine, ids[0], again(engine, LATER[0]))
    build(reader, MONDAY)
    assert named(engine, MONDAY_LABEL) == ids[1:]


@pytest.mark.parametrize("first", [
    {"sent": SENT - timedelta(seconds=1)}, {"sent": None}, {"stored": SENT - timedelta(hours=1)}, {"role": "assistant"},
    {"conversation": "another chat"}, {"tool_name": "notes"}, {"content": LATE[:-5]}, {"content": f"{LATE}\n\nBring a lamp."},
], ids=["other-time", "no-time", "untrusted-time", "other-role", "other-chat", "other-tool", "shortened", "joined"])
def test_a_message_that_is_no_copy_is_named(reader, first):  # noqa: F811
    engine, _ = reader
    ids = [append(engine, MONDAY + timedelta(hours=9), content="The boiler was ordered."),
           again(engine, **{"stored": SENT, **first}), again(engine, LATER[0])]
    leaf(engine, *ids)
    build(reader, MONDAY)
    assert named(engine, MONDAY_LABEL) == ids[2:]


@pytest.mark.parametrize("lack", ["index", "time"])
def test_an_unfinished_check_names_the_copy(reader, monkeypatch, lack):  # noqa: F811
    engine, _ = reader
    ids = [append(engine, MONDAY + timedelta(hours=9), content="The boiler was ordered."),
           again(engine, SENT), again(engine, LATER[0])]
    leaf(engine, *ids)
    build(reader, MONDAY)
    if lack == "index":
        engine._dag.connection.execute("DROP INDEX idx_msg_conversation_observed")
    else:
        clock = [0.0]
        monkeypatch.setattr(recent, "monotonic", lambda: clock[0])

        def slow(*fields):
            clock[0] = recent._READ_SECONDS * 0.6  # More than the share of the check, less than the whole time.

        monkeypatch.setattr(recent, "content_hash", slow)
    assert named(engine, MONDAY_LABEL) == ids[2:]
    assert "incomplete" not in read(engine, MONDAY_LABEL)[1]


def test_two_hundred_copies_do_not_hide_the_one_late_message(reader):  # noqa: F811
    engine, _ = reader
    sent = [MONDAY + timedelta(hours=10, seconds=n) for n in range(200)]
    first = append(engine, MONDAY + timedelta(hours=9), content="The boiler was ordered.")
    originals = [again(engine, when, when, content=f"Note {n}.") for n, when in enumerate(sent)]
    copies = [again(engine, LATER[0] + timedelta(seconds=n), when, content=f"Note {n}.") for n, when in enumerate(sent)]
    late = again(engine, LATER[1])
    leaf(engine, first, *originals, *copies, late)
    build(reader, MONDAY, model=lambda text, **kwargs: ("The boiler was ordered.", 5))
    assert named(engine, MONDAY_LABEL) == [late]


@pytest.fixture
def words(reader, monkeypatch):  # noqa: F811
    monkeypatch.setattr(recent, "_recent_read_messages", READ_MESSAGES)
    return reader


def test_messages_stored_again_after_a_move_stand_once(words):
    """The chat moved to a new session after midnight, and its last four messages were stored again."""
    engine, _ = words
    sent = [MONDAY + timedelta(hours=21, minutes=n) for n in range(6)]
    ids = [again(engine, when, when, content=f"Note {n}.", session=FINALIZED) for n, when in enumerate(sent)]
    for n in range(2, 6):
        again(engine, TUESDAY + timedelta(minutes=30, seconds=n), sent[n], content=f"Note {n}.")
    day, = read(engine, MONDAY_LABEL)[1]["sections"]
    assert day["messages"] == ["2026-07-06 (UTC)", *(f"#{row} 21:0{n} user: Note {n}." for n, row in enumerate(ids))]
    assert day["uncovered"]["count"] == 6
    assert read(engine, "date:2026-07-07")[1]["sections"] == []


def test_the_words_of_a_late_and_a_loose_message_stand_beside_a_stored_text(words):
    """A summary holds the late one, and the text can't; a copy stands nowhere again."""
    engine, _ = words
    boiler = append(engine, MONDAY + timedelta(hours=9), content="The boiler was ordered.")
    late = again(engine, LATER[0])
    leaf(engine, boiler, late, again(engine, LATER[0], MONDAY + timedelta(hours=9), content="The boiler was ordered."))
    build(words, MONDAY)
    loose = append(engine, MONDAY + timedelta(hours=12), content="In no summary.")
    day, = read(engine, MONDAY_LABEL)[1]["sections"]
    assert "The boiler was ordered." in day["content"]
    assert day["messages"] == ["2026-07-06 (UTC)", f"#{loose} 12:00 user: In no summary.", f"#{late} 23:50 user: {LATE}"]


def test_a_very_long_chat_costs_no_more_steps(reader):  # noqa: F811
    engine, _ = reader
    leaf(engine, append(engine, MONDAY + timedelta(hours=9), content="The boiler was ordered."),
         again(engine, SENT), again(engine, LATER[0]))
    build(reader, MONDAY)
    conn, steps = engine._dag.connection, []

    def count():
        steps.append(0)
        conn.set_progress_handler(lambda: steps.append(1), 10)
        try:
            assert named(engine, MONDAY_LABEL) == []
        finally:
            conn.set_progress_handler(None, 0)
        size = len(steps)
        steps.clear()
        return size

    short = count()
    with conn:
        for name, in conn.execute("SELECT name FROM sqlite_master WHERE type = 'trigger' AND tbl_name = 'messages'").fetchall():
            conn.execute(f'DROP TRIGGER "{name}"')  # The words index takes no part here.
        conn.execute(
            "WITH RECURSIVE n(i) AS (VALUES (1) UNION ALL SELECT i + 1 FROM n WHERE i < 650000) "
            "INSERT INTO messages (session_id, conversation_id, role, content, timestamp, observed_at) "
            "SELECT ?, ?, 'user', ?, ? - i * 60, ? - i * 60 FROM n",
            (CURRENT, CONVERSATION, LATE, MONDAY.timestamp(), MONDAY.timestamp()))
    assert count() <= short * 1.2 + 10
