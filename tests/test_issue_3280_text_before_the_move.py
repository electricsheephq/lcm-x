"""#3280: what a store that moves to its own days answers until the new texts are written: no less than before."""

import json
from datetime import date

from hermes_lcm.rollup_periods import store_calendar, stored_rollup_zone
from tests import test_issue_3280_local_days as days
from tests.test_issue_3280_existing_stores import older  # noqa: F401
from tests.test_issue_3280_own_day import BKK, host, opened  # noqa: F401


def test_a_busy_old_day_keeps_its_old_text_and_is_written_when_asked_for(older):  # noqa: F811
    """More messages than a read can check: such a day is never "stale" for the reader, only "sampled"."""
    h = older(60)
    day, noon = "2026-04-20", days._ts(date(2026, 4, 20), 5)
    h.leaf(noon, "Busy hour. " * 6_000, stamps=[noon + n / 10 for n in range(1, 4_200)])
    h.settle()
    h.update()
    h.settle()
    h.calls.clear()
    answer = h.recent(f"date:{day}")
    text = json.dumps(answer)
    assert "[2026-04-20T00:00:00Z to 2026-04-21T00:00:00Z, written before the days moved to Asia/Bangkok; can tell of days around it]\\nAccount of UTC." in text
    assert answer["window"]["start"] == "2026-04-19T17:00:00Z" and h.seeds == [(("day", day),)]
    h.run(seed=h.seeds.pop())
    assert len(h.calls) == 1 and set(h.served([f"date:{day}"])) == {BKK}
    h.seeds.clear()
    h.recent(f"date:{day}")
    assert not h.seeds


def test_a_question_asks_for_every_waiting_day_even_if_the_read_ends_early(older):  # noqa: F811
    h = older(120)
    h.update()
    h.settle()
    h.patch.setattr(days.recent, "MAX_DAY_PROBES", 2)
    h.recent("month:2026-03")
    seeds = h.seeds.pop()
    assert len(seeds) == 16 and seeds[0] == ("day", "2026-03-31") and seeds[-1] == ("day", "2026-03-16")
    h.run(seed=seeds)
    h.recent("month:2026-03")
    assert h.seeds.pop()[0] == ("day", "2026-03-15")


def test_with_rollups_off_a_moved_store_shows_no_old_text(older):  # noqa: F811
    h = older(12)
    h.update()
    h.config.temporal_rollups_enabled = False
    assert "Account of" not in json.dumps(h.recent("week:2026-W23"))


def test_a_week_keeps_its_old_text_with_its_hours_until_the_new_one_is_there(older):  # noqa: F811
    h = older(12)
    h.update()
    named = "[2026-06-01T00:00:00Z to 2026-06-08T00:00:00Z, written before the days moved to Asia/Bangkok; can tell of days around it]\\nAccount of UTC."

    def shown(period):
        text = json.dumps(h.recent(period))
        return named in text, "Account of UTC" in text, "Account of Asia/Bangkok" in text
    assert shown("week:2026-W23") == (True, True, False)
    assert h.recent("week:2026-W23")["window"]["start"] == "2026-05-31T17:00:00Z"
    assert not any(shown("date:2026-06-03"))
    h.run()  # The rollups have moved, the week is not written yet.
    assert stored_rollup_zone(h.store.connection) == BKK and shown("week:2026-W23") == (True, True, False)
    assert not shown("date:2026-06-03")[1]
    h.settle()
    assert shown("week:2026-W23") == (False, False, True)
    # An operator's rebuild takes the fingerprint away; the text is still one of the person's days.
    h.store.calendar = store_calendar(h.dag.connection, h.config)
    h.store.upsert_stale_many([("week", "2026-06-01", days.SCOPE)])
    assert shown("week:2026-W23") == (False, False, False)


def test_a_text_that_was_out_of_date_is_not_kept(older):  # noqa: F811
    h = older(12)
    h.leaf(days._ts(date(2026, 6, 3), 5), "Late entry.")
    h.store.drain_invalidations()
    h.update()
    assert "Account of" not in json.dumps(h.recent("week:2026-W23"))
    h.run()
    assert "Account of UTC" not in json.dumps(h.recent("week:2026-W23"))
