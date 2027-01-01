"""A period with more active days than sections is answered with its stored text, and that text names what it lacks."""

from datetime import timedelta

import pytest

from hermes_lcm.dag import SummaryNode
from hermes_lcm.rollup_builder import build_day, build_month, build_week
from tests.test_issue_3688_recent_rest import CURRENT, append, follow, read, reader  # noqa: F401
from tests.test_late_message_named_on_its_day import MONDAY

LAST = MONDAY - timedelta(days=8)  # Sunday, 28 June 2026: June and its last whole week are over for the reader.


def model(text, **kwargs):
    return "Dated account.", 1


def june(world, days, loose, *, own=True, again=False):
    """*days* active days up to the 28th, each in a summary, with their stored texts, and *loose* messages in none."""
    engine, rollups = world
    engine._config.rollup_from_first_level = own
    dates = [LAST - timedelta(days=n) for n in reversed(range(days))]
    for day in dates:
        ids = [append(engine, day + timedelta(hours=9, minutes=n), content=f"The boiler, part {n}.") for n in range(2)]
        low, high = ((day + timedelta(hours=9, minutes=n)).timestamp() for n in range(2))
        engine._dag.add_node(SummaryNode(
            session_id=CURRENT, summary="The boiler.", token_count=4, source_token_count=40, source_ids=ids,
            source_type="messages", earliest_at=low, latest_at=high, created_at=high))
    if again:  # the message of nine o'clock on the 27th, stored once more on the 28th
        append(engine, LAST + timedelta(hours=10), LAST - timedelta(hours=15), content="The boiler, part 0.")
    left = [append(engine, LAST + timedelta(hours=22, minutes=n), content=f"Correction {n}.") for n in range(loose)]
    mondays = sorted({(day - timedelta(days=day.weekday())).date() for day in dates})
    for build, dates in ((build_day, [day.date() for day in dates]), (build_week, mondays),
                         (build_month, [LAST.date().replace(day=1)])):
        for date in dates:
            assert build(rollups, engine._dag, engine._config, CURRENT, date, summarizer=model)["status"] == "ready"
    return left


@pytest.mark.parametrize("own", [True, False], ids=["own-messages", "older-form"])
@pytest.mark.parametrize("days, period, limit", [(10, "month:2026-06", 10), (28, "month:2026-06", 10), (7, "week:2026-W26", 7)])
def test_the_stored_text_names_the_messages_no_summary_holds(reader, days, period, limit, own):  # noqa: F811
    engine, _ = reader
    left = june(reader, days, 4, own=own)
    _, result = read(engine, period, limit=limit)
    text, = result["sections"]
    assert text["content"] and text["period_kind"] == period.split(":")[0]
    assert text["uncovered"]["store_ids"] == left[:0:-1] and text["uncovered"]["count"] == 4
    assert set(left) <= follow(engine, text["uncovered"])[0]


def test_beside_its_days_the_month_does_not_name_them_again(reader):  # noqa: F811
    engine, _ = reader
    left = june(reader, 9, 4)
    _, result = read(engine, "month:2026-06")
    *days, month = result["sections"]
    assert len(days) == 9 and month["period_kind"] == "month" and "uncovered" not in month
    assert days[0]["uncovered"]["store_ids"] == left[:0:-1]


@pytest.mark.parametrize("own", [True, False], ids=["own-messages", "older-form"])
def test_a_message_that_was_only_stored_again_is_not_named(reader, own):  # noqa: F811
    """Its first row is in a summary, and the stored text has it from there."""
    engine, _ = reader
    june(reader, 10, 1, own=own, again=True)
    _, result = read(engine, "month:2026-06")
    text, = result["sections"]
    assert text["uncovered"]["count"] == 1


def test_a_text_that_lacks_nothing_says_nothing(reader):  # noqa: F811
    engine, _ = reader
    june(reader, 10, 0)
    _, result = read(engine, "month:2026-06")
    text, = result["sections"]
    assert "uncovered" not in text and not result["truncated"]
