"""A store moving to its own days answers from the evidence in those days."""

import json
from datetime import date

from hermes_lcm.rollup_periods import stored_rollup_zone
from tests import test_issue_3280_local_days as days
from tests.test_issue_3280_existing_stores import older  # noqa: F401
from tests.test_issue_3280_own_day import BKK, host, opened  # noqa: F401


def test_a_busy_old_day_uses_dated_evidence_and_is_written_on_request(older):  # noqa: F811
    h = older(60)
    day, noon = "2026-04-20", days._ts(date(2026, 4, 20), 5)
    h.leaf(noon, "Busy hour. " * 6_000, stamps=[noon + n / 10 for n in range(1, 4_200)])
    h.settle()
    h.update()
    h.settle()
    h.calls.clear()
    answer = h.recent(f"date:{day}")
    assert "Account of UTC" not in json.dumps(answer)
    assert answer["window"]["start"] == "2026-04-19T17:00:00Z" and h.seeds == [(("day", day),)]
    h.run(seed=h.seeds.pop())
    assert len(h.calls) == 1
    assert "waits:" not in h.store.get_rollup("day", day, days.SCOPE)["source_fingerprint"]


def test_a_question_can_queue_older_days_beyond_its_probe_limit(older):  # noqa: F811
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


def test_a_week_answers_from_its_own_days_until_the_new_text_is_ready(older):  # noqa: F811
    h = older(12)
    h.update()
    for before_first_pass in (True, False):
        answer = h.recent("week:2026-W23")
        assert answer["window"]["start"] == "2026-05-31T17:00:00Z"
        text = json.dumps(answer)
        assert "Account of UTC" not in text and "Entry 2026-06-03" in text
        if before_first_pass:
            h.run()
            assert stored_rollup_zone(h.store.connection) == BKK
    h.settle()
    assert "Account of Asia/Bangkok" in json.dumps(h.recent("week:2026-W23"))


def test_the_first_build_counts_late_and_replayed_messages_on_their_sent_day(older):  # noqa: F811
    h = older(12)
    sent, saved = days._ts(date(2026, 6, 9), 20), days._ts(date(2026, 6, 11), 9)
    h.leaf(saved, "The late parcel was delivered.")
    h.leaf(saved + 60, "The late parcel was delivered.")
    with h.dag.connection as conn:
        conn.execute("UPDATE messages SET observed_at=? WHERE content=?", (sent, "The late parcel was delivered."))
    h.settle()  # The legacy texts already include the parcel on its save day.
    first = ("date:2026-06-10", "date:2026-06-11")

    def says_parcel():
        return ["The late parcel was delivered." in json.dumps(h.recent(period)) for period in first]

    def rows(table):
        return [tuple(row) for row in h.dag.connection.execute(f"SELECT * FROM {table} ORDER BY rowid")]

    messages, summaries = rows("messages"), rows("summary_nodes")
    h.update()
    assert says_parcel() == [True, False]
    h.settle()
    requested = [text for text, _ in h.calls if "[Target day" in text]
    # Main keeps messages saved after a day closed beside that day's text.
    assert requested and not any("The late parcel was delivered." in text for text in requested)
    assert says_parcel() == [True, False]
    assert len(requested) == len({text.splitlines()[0] for text in requested})
    assert rows("messages") == messages and rows("summary_nodes") == summaries
    h.calls.clear()
    for period in first:
        h.recent(period)
    h.run(seed=h.seeds[-1] if h.seeds else ())
    assert all(text.startswith("[Target day 2026-06-12") for text, _ in h.calls)
