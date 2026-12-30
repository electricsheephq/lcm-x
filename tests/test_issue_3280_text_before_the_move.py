"""A store moving to its own days answers from the evidence in those days."""

import json
import re
import sqlite3
from contextlib import closing
from datetime import date, datetime, timezone
from types import SimpleNamespace

import pytest

from hermes_lcm import recent, rollup_builder
from hermes_lcm.rollup_periods import RollupCalendar, stored_rollup_zone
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


@pytest.mark.parametrize("settled", [False, True], ids=["before-move", "after-move"])
def test_a_question_can_queue_older_days_beyond_its_probe_limit(older, settled):  # noqa: F811
    h = older(120, summary_spend_max_calls=0)
    engine = h.update()
    if settled:
        h.settle()
    h.patch.setattr(days.recent, "MAX_DAY_PROBES", 2)
    engine._session_id = days.SCOPE
    schedule = engine._schedule_rollup_maintenance

    def observe(scope, seed=(), **kwargs):
        if seed and not kwargs.get("continuation"):
            h.seeds.append(seed)
        schedule(scope, seed=seed, **kwargs)

    engine._schedule_rollup_maintenance = observe
    answer = json.loads(days.recent.lcm_recent({"period": "month:2026-03", "limit": 50}, engine=engine))
    assert answer["truncated"]
    seeds = h.seeds.pop()
    assert seeds == tuple(("day", f"2026-03-{day:02d}") for day in range(31, 0, -1))
    assert engine.drain_rollup_maintenance(10)
    assert all(h.store.get_rollup("day", start, days.SCOPE)["status"] == "ready" for _, start in seeds)


def test_a_finished_chat_without_old_day_texts_never_requests_a_build(older):  # noqa: F811
    h = older(2)
    closed = "no-old-day-texts"
    h.leaf(days._ts(date(2026, 6, 11), 2), "Notebook entry from a finished chat.", scope=closed)
    with h.dag.connection as conn:
        conn.execute("UPDATE messages SET conversation_id=session_id, source='cli'")
    with closing(sqlite3.connect(h.path.with_name("state.db"))) as conn, conn:
        conn.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, parent_session_id TEXT, source TEXT, model_config TEXT)")
        conn.execute("INSERT INTO sessions VALUES (?, NULL, 'cli', NULL)", (closed,))
    h.patch.setattr(days.recent, "_person_asks", lambda _: True)
    engine = h.update()
    engine._session_id, engine._session_platform, engine._conversation_id = days.SCOPE, "cli", days.SCOPE
    scheduled = []
    engine._schedule_rollup_maintenance = lambda scope, *, seed: scheduled.append((scope, seed))

    for fallback in (True, False):
        answer = json.loads(days.recent.lcm_recent({"period": "yesterday"}, engine=engine))
        assert "Notebook entry from a finished chat." in json.dumps(answer)
        assert (answer.get("fallback_reason") == "time_zone") == fallback
        assert not any(scope == closed for scope, _ in scheduled)
        if fallback:
            h.settle()
            assert h.store.get_rollup("day", "2026-06-11", closed)["source_fingerprint"] == "waits:"


def test_yesterday_recovers_all_60_facts_from_a_finished_computer_chat(older, opened):  # noqa: F811
    h = older(2)
    closed, yesterday = "finished", date(2026, 6, 11)
    facts = {f"fact-{n:02}" for n in range(60)}
    for n, fact in enumerate(sorted(facts)):
        details = "background detail " * 56
        h.leaf(days._ts(yesterday, 2) + n, fact + " " + details if n < 48 else details + fact, scope=closed)
    h.leaf(days._ts(yesterday, 20), "following-day-fact", scope=closed)
    with h.dag.connection as conn:
        conn.execute("UPDATE messages SET conversation_id=session_id, source='cli'")
    with closing(sqlite3.connect(h.path.with_name("state.db"))) as conn, conn:
        conn.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, parent_session_id TEXT, source TEXT, model_config TEXT)")
        conn.execute("INSERT INTO sessions VALUES (?, NULL, 'cli', NULL)", (closed,))
    h.patch.setattr(days.recent, "_person_asks", lambda _: True)
    calls = []

    def model(text, **_kwargs):
        calls.append(text)
        return " ".join(sorted(set(re.findall(r"fact-\d\d|following-day-fact", text)))) or "Entry.", 1

    h.patch.setattr(rollup_builder, "summarize_with_escalation", model)

    def maintain(scope, **kwargs):
        return rollup_builder.run_rollup_maintenance(h.dag, h.config, scope, **kwargs)

    scheduled = []

    def ask(engine):
        engine._session_id, engine._session_platform, engine._conversation_id = days.SCOPE, "cli", days.SCOPE
        engine._schedule_rollup_maintenance = lambda scope, *, seed: scheduled.append((scope, seed))
        answer = days.recent.lcm_recent({"period": "yesterday"}, engine=engine)
        return set(re.findall(r"fact-\d\d", answer)), json.loads(answer)

    maintain(closed)
    assert ask(opened(h.path))[0] == facts and not scheduled
    with h.store.connection as conn:
        conn.execute("UPDATE lcm_rollups SET status='stale', built_at=NULL WHERE scope=? AND period_kind='day'", (closed,))
    assert len(ask(opened(h.path))[0]) < 60 and not scheduled
    engine = h.update()
    _, first = ask(engine)
    assert first["fallback_reason"] == "time_zone"
    assert (closed, (("day", str(yesterday)),)) in scheduled
    scheduled.clear()
    maintain(days.SCOPE)
    partial, answer = ask(engine)
    assert len(partial) == 48 and answer["truncated"]
    assert (closed, (("day", str(yesterday)),)) in scheduled
    before = len(calls)
    for scope, seed in scheduled[:]:
        maintain(scope, seed=seed)
    scheduled.clear()
    restored, answer = ask(engine)
    assert restored == facts and "following-day-fact" not in json.dumps(answer)
    assert len(calls) == before + 1
    assert not any(scope == closed for scope, _ in scheduled)


@pytest.mark.parametrize("status", ["failed", "stale"])  # A text the model refused for now stays "stale", with the time of the try.
def test_a_question_asks_again_for_a_day_of_a_finished_chat_whose_text_failed(older, status):  # noqa: F811
    h = older(3)
    h.update()
    h.settle()
    conn = h.store.connection
    with conn:
        conn.execute("UPDATE lcm_rollups SET status=?, failed_at=built_at WHERE period_kind='day' AND period_start='2026-06-10' "
                     "AND built_at IS NOT NULL", (status,))
    window = SimpleNamespace(calendar=RollupCalendar(BKK), start=datetime(2026, 6, 9, 17, tzinfo=timezone.utc),
                             end=datetime(2026, 6, 11, 17, tzinfo=timezone.utc))
    assert ("day", "2026-06-10") in recent._moved_day_seeds(conn, days.SCOPE, window, 16, include_queued=True)
    assert not recent._moved_day_seeds(conn, days.SCOPE, window, 16)


def test_parked_history_alone_does_not_schedule_a_follow_up(older):  # noqa: F811
    h = older(120)
    h.update()
    h.config.rollup_builds_per_pass = 100
    following = []
    assert h.run(on_catchup_remaining=lambda: following.append(True)) > 0
    assert not following


def test_empty_old_day_text_goes_away_and_a_day_with_messages_gets_new_text(older):  # noqa: F811
    h = older(0)
    shifts, stays = date(2026, 6, 8), date(2026, 6, 10)
    h.leaf(days._ts(shifts, 20), "Moves to the next day.")
    h.leaf(days._ts(stays, 2), "Stays on this day.")
    h.settle()
    before = [h.store.get_rollup("day", str(day), days.SCOPE)["summary"] for day in (shifts, stays)]
    assert all(before)
    h.update()
    h.settle()
    assert h.store.get_rollup("day", str(shifts), days.SCOPE) is None
    new = h.store.get_rollup("day", str(stays), days.SCOPE)
    assert new["status"] == "ready" and new["summary"] != before[1]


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
