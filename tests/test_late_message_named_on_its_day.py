"""A message sent on one day and stored on a later one is named beside the stored text that does not hold it."""

import hashlib
from datetime import timedelta

import pytest

from hermes_lcm import day_sources, recent, tools
from hermes_lcm.dag import SummaryNode
from hermes_lcm.rollup_builder import build_day, build_week
from hermes_lcm.rollup_periods import RollupCalendar
from tests.test_issue_3688_recent_rest import CURRENT, DAY, append, follow, read, reader, section  # noqa: F401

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
    build(reader, MONDAY, TUESDAY)
    _, result = read(engine, MONDAY_LABEL)
    day, = result["sections"]
    assert "The boiler was ordered." in day["content"] and LATE not in day["content"]
    stored = (TUESDAY + shift + timedelta(hours=9)).timestamp()
    assert day["uncovered"] == {
        "store_ids": [late], "newest_timestamp": stored, "count": 1, "oldest_timestamp": stored}
    assert not day["content_truncated"] and not result["truncated"]
    _, result = read(engine, "date:2026-07-07")
    day, = result["sections"]
    assert LATE in day["content"] and "uncovered" not in day


def test_the_summary_that_holds_it_covers_it(reader):  # noqa: F811
    engine, _ = reader
    monday(engine)
    _, result = read(engine, MONDAY_LABEL)
    day, = result["sections"]
    assert day["content"] == "A summary over midnight." and "uncovered" not in day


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


@pytest.mark.parametrize("stored, named", [(TUESDAY, False), (NEXT_MONDAY, True)], ids=["same-week", "next-week"])
def test_a_week_names_only_what_was_stored_after_it(reader, stored, named):  # noqa: F811
    engine, _ = reader
    (late,), _ = monday(engine, stored + timedelta(hours=9))
    build(reader, MONDAY, stored, week=True)
    _, result = read(engine, WEEK)
    week, = result["sections"]
    assert "The boiler was ordered." in week["content"] and week["period_kind"] == "week"
    assert (LATE in week["content"]) != named
    assert week.get("uncovered", {}).get("store_ids", []) == [late] * named


@pytest.mark.parametrize("stored, named", [(TUESDAY, False), (NEXT_MONDAY, True)], ids=["same-week", "next-week"])
def test_a_long_window_still_takes_the_week(reader, monkeypatch, stored, named):  # noqa: F811
    """A late message must not cost a window that is too long for its days the text of the week."""
    engine, _ = reader
    (late,), _ = monday(engine, stored + timedelta(hours=9))
    days = [TUESDAY + timedelta(days=n) for n in range(6)]
    for day in days:
        leaf(engine, append(engine, day + timedelta(hours=12), content="Quiet."), append(engine, day + timedelta(hours=13)))
    model = lambda text, **kwargs: ("Dated account.", 1)  # noqa: E731
    build(reader, MONDAY, *days, *[stored] * named, week=True, model=model)
    monkeypatch.setattr(tools, "_LCM_RECENT_MAX_RESPONSE_CHARS", 1500)
    _, result = read(engine, "14d")
    week = section(result, WEEK)
    assert week["content"] and week.get("uncovered", {}).get("store_ids", []) == [late] * named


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
    build(reader, MONDAY, NEXT_MONDAY, week=True)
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

    monkeypatch.setattr(recent, "mixed_day_replays", cut)
    _, result = read(engine, MONDAY_LABEL)
    assert result["coverage"] == "incomplete" and result["incomplete"]
