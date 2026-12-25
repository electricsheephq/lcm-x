"""#3666: new stores build rollups from first-level summaries; every store's calls get time for a slow model.

The model is a stand-in at ``escalation._invoke_summary_llm``, the clock is moved by hand.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from hermes_lcm import command, db_bootstrap, escalation, rollup_builder, rollup_store, tools
from hermes_lcm.command import _rollups_rebuild_text, handle_lcm_command
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryDAG, SummaryNode
from hermes_lcm.engine import LCMEngine
from hermes_lcm.escalation import SummaryCircuitBreaker, SummarySpendGuard
from hermes_lcm.rollup_builder import build_day, build_month, build_week, run_rollup_maintenance
from hermes_lcm.rollup_store import RollupStore
from hermes_lcm.store import MessageStore

SCOPE = "generated-scope"
MONDAY = date(2026, 11, 2)
TUESDAY = date(2026, 11, 3)
NOTE = "rollup_first_level_store"
WORKER = "lcm-rollup-maintenance"


class _World:
    """One store on a hand-moved clock; ``plan`` holds the seconds each model call needs."""

    def __init__(self, path, monkeypatch):
        world = self
        self.path, self.now = path, datetime(2026, 11, 20, 12, tzinfo=timezone.utc)
        self.calls, self.plan, self.between = [], [1], None
        self.prompts = []
        offset, monotonic = [0.0], time.monotonic

        class Clock(datetime):
            @classmethod
            def now(cls, tz=None):
                return world.now.astimezone(tz)

        def advance(seconds):
            offset[0] += seconds
            world.now += timedelta(seconds=seconds)

        def model(prompt, max_tokens, model="", timeout=None, reasoning_effort=""):
            took = world.plan.pop(0) if len(world.plan) > 1 else world.plan[0]
            world.calls.append(timeout)
            world.prompts.append(prompt)
            advance(min(took, timeout))
            if world.between:
                world.between()
            if took > timeout:
                raise TimeoutError("Request timed out.")
            return "Account 2026-11-02."

        self.advance = advance
        monkeypatch.setattr(time, "monotonic", lambda: monotonic() + offset[0])
        monkeypatch.setattr(rollup_builder, "datetime", Clock)
        monkeypatch.setattr(rollup_store, "datetime", Clock)
        monkeypatch.setattr(escalation, "_invoke_summary_llm", model)
        self.messages, self.dag = MessageStore(path), SummaryDAG(path)
        self.config = LCMConfig(database_path=str(path), summary_prompt_version=1)
        self.config.l3_truncate_tokens = 1  # Short weeks and months are asked for here, not stored as they are.
        self.tables = set(self.names())

    def names(self):
        return [row[0] for row in self.dag.connection.execute("SELECT name FROM sqlite_master WHERE type='table'")]

    def note(self):
        return self.dag.connection.execute("SELECT value FROM metadata WHERE key=?", (NOTE,)).fetchone()

    def old_release(self, build=False):
        """What an older release does when it opens the store with rollups on."""
        db_bootstrap.ensure_temporal_rollup_tables(self.dag.connection)
        db_bootstrap.mark_migration_step_complete(self.dag.connection, "temporal_rollups_v1")
        self.dag.connection.commit()
        if build:
            store = RollupStore(self.path)
            config = LCMConfig(database_path=str(self.path), rollup_from_first_level=False, summary_prompt_version=1)
            assert build_day(store, self.dag, config, SCOPE, MONDAY)["status"] == "ready"
            store.close()

    def node(self, day, text="Dated fact. " * 40, hour=12):
        stamp = datetime(day.year, day.month, day.day, hour, tzinfo=timezone.utc).timestamp()
        with self.dag.connection as conn:
            row = conn.execute("INSERT INTO messages(session_id, role, content, timestamp) VALUES (?, 'user', ?, ?)",
                               (SCOPE, text, stamp)).lastrowid
        return self.dag.add_node(SummaryNode(
            session_id=SCOPE, summary=text, source_ids=[row], source_type="messages", depth=0, token_count=120,
            source_token_count=240, created_at=stamp, earliest_at=stamp, latest_at=stamp))

    def run(self):
        return run_rollup_maintenance(self.dag, self.config, SCOPE, circuit_breaker=SummaryCircuitBreaker(),
                                      spend_guard=SummarySpendGuard())

    def rebuild(self, *tokens):
        engine = SimpleNamespace(
            _config=self.config, _dag=self.dag, _hermes_home="", current_session_id=SCOPE,
            _summary_circuit_breaker=None, _rollup_spend_guard=None,
            try_acquire_rollup_operator_lease=lambda scope: scope, release_rollup_operator_lease=lambda key: None)
        return _rollups_rebuild_text(list(tokens), engine)

    def row(self, kind, day):
        cursor = self.dag.connection.execute(
            "SELECT * FROM lcm_rollups WHERE period_kind=? AND period_start=?", (kind, day.isoformat()))
        row = cursor.fetchone()
        return dict(zip([column[0] for column in cursor.description], row)) if row else None

    def first_level(self, day):
        """The form of a day; a row that was built after a compaction carries one more prefix."""
        return self.row("day", day)["source_fingerprint"].removeprefix("catchup:").startswith("first:")

    def ready_day(self, day=MONDAY):
        """A first-level day that is ready, so its week is the next work."""
        self.config.rollup_from_first_level = True
        self.config.rollup_builds_per_pass = 1
        self.node(day)
        store = RollupStore(self.path)
        answer = ("Day account. " * 60, 1)
        assert build_day(store, self.dag, self.config, SCOPE, day, summarizer=lambda *a, **k: answer)
        store.close()


@pytest.fixture
def world(tmp_path, monkeypatch):
    made = _World(tmp_path / "lcm.db", monkeypatch)
    yield made
    made.dag.close()
    made.messages.close()


# -- which stores ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("way", ["pass", "rebuild"])
@pytest.mark.parametrize(("kind", "setting", "first"), [
    ("new", None, True), ("new", False, False), ("new", True, True),
    ("history, rollups never on", None, True), ("history, rollups never on", False, False),
    ("empty tables", None, False), ("empty tables", False, False), ("empty tables", True, True),
    ("old rollups", None, False), ("old rollups", False, False), ("old rollups", True, True),
])
def test_which_stores_build_from_first_level_summaries(world, way, kind, setting, first):
    if kind.startswith("history"):
        world.node(MONDAY)
    elif kind == "empty tables":
        world.old_release()
    elif kind == "old rollups":
        world.node(MONDAY)
        world.old_release(build=True)
    world.config.rollup_from_first_level = setting
    RollupStore(world.path).close()  # a bind opens the store before any summary exists
    world.node(TUESDAY)
    if way == "pass":
        world.run()
    else:
        assert "status: complete" in world.rebuild("day", TUESDAY.isoformat())
    assert world.row("day", TUESDAY)["status"] == "ready" and world.first_level(TUESDAY) is first
    assert ("Interpret 'today'" in world.prompts[-1]) is first  # the dated request goes with it
    assert (world.note() is not None) is (kind in ("new", "history, rollups never on"))
    assert world.config.rollup_from_first_level is setting  # the engine's settings are not changed


def test_an_old_store_gets_no_write_when_it_is_opened(world):
    world.old_release()
    before = list(world.dag.connection.iterdump())
    version = world.dag.connection.execute("PRAGMA data_version").fetchone()
    RollupStore(world.path).close()
    assert world.dag.connection.execute("PRAGMA data_version").fetchone() == version
    assert list(world.dag.connection.iterdump()) == before


def test_a_crash_between_the_note_and_the_tables_leaves_a_new_store(world, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(rollup_store, "ensure_temporal_rollup_tables", lambda conn: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            RollupStore(world.path)
    assert "lcm_rollups" not in world.names()
    store = RollupStore(world.path)
    assert store.resolve_first_level(world.config).rollup_from_first_level is True
    store.close()


def test_the_note_is_there_before_the_tables(world, monkeypatch):
    seen, ensure = [], rollup_store.ensure_temporal_rollup_tables
    monkeypatch.setattr(rollup_store, "ensure_temporal_rollup_tables",
                        lambda conn: seen.append((world.note(), "lcm_rollups" in world.names())) or ensure(conn))
    RollupStore(world.path).close()
    assert seen[0] == (("1",), False)


def test_back_to_an_old_release_and_forward_again(world):
    """The old release keeps the note, so the store is first-level again; a week over an old-form day waits."""
    RollupStore(world.path).close()
    world.node(MONDAY)
    world.old_release(build=True)
    assert not world.first_level(MONDAY)
    world.node(TUESDAY)
    for _ in range(3):
        world.run()
        world.advance(3601)
    assert world.first_level(TUESDAY)
    week = world.row("week", MONDAY)
    assert week["status"] == "stale" and "old-form day 2026-11-02" in week["error"]
    assert world.row("day", MONDAY)["status"] == "ready"  # still readable
    assert "status: complete" in world.rebuild("day", MONDAY.isoformat())
    assert "status: complete" in world.rebuild("week", MONDAY.isoformat())


def test_an_old_release_that_made_the_tables_first_keeps_the_old_form(world):
    """This release opened the store with rollups off, an older one turned them on, this one came back."""
    assert world.note() is None and "lcm_rollups" not in world.names()
    world.old_release()
    RollupStore(world.path).close()
    world.node(MONDAY)
    world.run()
    assert not world.first_level(MONDAY)


@pytest.mark.parametrize(("kind", "setting", "expected"), [
    ("new", None, "the day's own summaries (new way); decided by this store"),
    ("old", None, "all summaries that touch the day (older way); decided by this store"),
    ("new", False, "all summaries that touch the day (older way); decided by LCM_ROLLUP_FROM_FIRST_LEVEL"),
    ("old", True, "the day's own summaries (new way); decided by LCM_ROLLUP_FROM_FIRST_LEVEL"),
])
def test_the_status_says_which_way_a_store_builds_and_what_decided_it(tmp_path, kind, setting, expected):
    path = tmp_path / "lcm.db"
    dag = SummaryDAG(path)
    if kind == "old":
        db_bootstrap.ensure_temporal_rollup_tables(dag.connection)
        dag.connection.commit()
    dag.close()
    engine = LCMEngine(config=LCMConfig(database_path=str(path), embeddings_enabled=False,
                                        rollup_from_first_level=setting), hermes_home=str(tmp_path))
    try:
        engine.on_session_start(SCOPE, platform="telegram", context_length=200_000, conversation_id="conv")
        assert engine.drain_rollup_maintenance(timeout=20)
        assert json.loads(tools.lcm_inspect({}, engine=engine))["temporal_rollups"]["days_built_from"] == expected
        assert f"days_built_from: {expected}" in handle_lcm_command("rollups", engine).splitlines()
        engine._config.temporal_rollups_enabled = False
        assert "days_built_from" not in handle_lcm_command("rollups", engine)
    finally:
        engine.shutdown()


def test_rebuild_all_on_a_new_store_ends_the_wait_of_a_queued_month(world):
    """Two builds a command: the month is only queued, and the next pass may build it at once."""
    monday, month = date(2026, 10, 12), date(2026, 10, 1)
    world.node(monday)
    world.plan = [1, 1, 10**6]  # day, week, then the month hangs
    for kind in ("day", "week", "month"):
        world.rebuild(kind, monday.isoformat())
    world.advance(3601)
    world.run()  # the second hang doubles the wait
    world.advance(3601)
    assert "next attempt" in world.row("month", month)["error"]
    world.plan, made = [1], len(world.calls)
    world.run()
    assert len(world.calls) == made  # the wait is longer than the hour that every attempt waits
    assert "- month 2026-10-01: stale (bounded; not attempted)" in world.rebuild("all", monday.isoformat())
    world.run()
    assert world.row("month", month)["status"] == "ready"


# -- 300 seconds a call for days, 600 for weeks and months ---------------------------------------------------------------------

def _environment(monkeypatch, tmp_path, *, env=None, yaml=None):
    home = tmp_path / "limit-home"
    home.mkdir()
    (home / "config.yaml").write_text(
        f"auxiliary:\n  compression:\n    timeout: {yaml}\n" if yaml else "model:\n  default: stand-in\n")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("LCM_SUMMARY_TIMEOUT_MS", raising=False)
    if env:
        monkeypatch.setenv("LCM_SUMMARY_TIMEOUT_MS", env)
    loaded = LCMConfig.from_env()
    return {"summary_timeout_ms": loaded.summary_timeout_ms, "config_sources": loaded.config_sources}


@pytest.mark.parametrize("first", [None, False, True], ids=["old store", "merged", "first-level"])
@pytest.mark.parametrize(("source", "day", "longer"), [
    ("nothing set", 300, 600), ("env 120000", 120, 120), ("env 90000", 90, 90),
    # older Hermes versions often saved their default of 120 into the profile, so that one value there is not a choice
    ("yaml 120", 300, 600), ("yaml 90", 90, 90), ("yaml 121", 121, 121), ("yaml 900", 900, 900),
    ("yaml 120 env 120000", 120, 120),
    ("by hand, default", 300, 600), ("by hand, 45000", 45, 45),
])
def test_limit_of_each_call(world, monkeypatch, tmp_path, source, day, longer, first):
    words = source.split()
    if words[0] != "by":
        given = {} if words[0] == "nothing" else dict(zip(words[::2], words[1::2]))
        for name, loaded in _environment(monkeypatch, tmp_path, **given).items():
            setattr(world.config, name, loaded)
    elif words[-1] == "45000":
        world.config.summary_timeout_ms = 45_000
    if first is None:
        world.old_release()
    world.config.rollup_from_first_level = first
    world.now = datetime(2026, 12, 10, 12, tzinfo=timezone.utc)
    store = RollupStore(world.path)
    config = store.resolve_first_level(world.config)
    seen = []
    for number in range(28):  # every whole week and edge day of November
        world.node(date(2026, 11, 2) + timedelta(days=number))

    def model(text, **kwargs):
        seen.append(kwargs["timeout"])
        return f"Account {len(seen)}.", 1

    for number in range(28):
        assert build_day(store, world.dag, config, SCOPE, MONDAY + timedelta(days=number), summarizer=model)
    assert set(seen) == {day}
    seen.clear()
    for number in range(4):
        assert build_week(store, world.dag, config, SCOPE, MONDAY + timedelta(weeks=number), summarizer=model)
    assert build_month(store, world.dag, config, SCOPE, date(2026, 11, 1), summarizer=model)
    assert seen == [longer] * 5
    store.close()


def test_the_longer_limit_stays_out_of_the_retry_and_parking_keys():
    """A parked or waiting week of an old store must not be tried again because of this release."""
    config = LCMConfig(rollup_from_first_level=True, summary_prompt_version=1)
    assert rollup_builder._call_seconds("week", config) == 600
    # Both values were taken from the release before the longer limit.
    assert rollup_builder._rollup_park_key("f", config, target_tokens=5, max_tokens=6) == (
        "parked:d48ef4eca186c4a537aa49a9ee01f03f188ec3faf4fdd96713eeeceaea09c7b2")
    assert rollup_builder._rollup_retry_policy(config) == (
        "bb145959955d88483672c07eb75ecee59a5267155a8a500e330d5ce05f699197")


def _closed_days(world, monkeypatch, count, **summary):
    """Closed days with one summary each, in a week that hasn't ended. A model call also uses up the time of the pass."""
    monkeypatch.setattr(rollup_builder, "monotonic", lambda: time.monotonic())
    RollupStore(world.path).close()  # a bind opens the store before any summary exists
    world.now = datetime(2026, 11, 7, 12, tzinfo=timezone.utc)
    days = [MONDAY + timedelta(days=n) for n in range(count)]
    for day in days:
        world.node(day, **summary)
    return lambda: [world.row("day", day)["status"] for day in days]


def _chain(world, after_compaction=True, guard=None, hermes_home="", breaker=None):
    """One pass and the follow-up passes it asks for; returns how many passes ran."""
    breaker, guard, asked, passes = breaker or SummaryCircuitBreaker(), guard or SummarySpendGuard(), [True], 0
    while asked:
        asked.clear()
        run_rollup_maintenance(world.dag, world.config, SCOPE, circuit_breaker=breaker, spend_guard=guard,
                               after_compaction=after_compaction, continuation=passes > 0,
                               on_catchup_remaining=lambda: asked.append(True), hermes_home=hermes_home)
        passes += 1
        assert passes < 20, "the chain does not end"
    return passes


@pytest.mark.parametrize("seconds", [1, 20])
def test_a_slow_build_does_not_end_the_work_after_a_compaction(world, monkeypatch, seconds):
    """A pass looks for work for 5 seconds. A slower build used to end the chain although closed days were waiting."""
    world.plan, status = [seconds], _closed_days(world, monkeypatch, 5)
    passes = _chain(world)
    assert status() == ["ready"] * 5
    assert len(world.calls) == 5 and passes <= 6


def test_a_slow_build_outside_a_compaction_asks_for_no_other_pass(world, monkeypatch):
    world.plan, status = [20], _closed_days(world, monkeypatch, 3)
    assert _chain(world, after_compaction=False) == 1
    assert status().count("ready") == len(world.calls) == 1


@pytest.mark.parametrize("gate", ["a number of builds per turn", "one compression call at a time", "the reserve of the spend guard"])
def test_a_slow_build_after_a_compaction_asks_for_no_other_pass_past_a_gate(world, monkeypatch, tmp_path, gate):
    world.plan, status, options = [20], _closed_days(world, monkeypatch, 3), {}
    if gate == "a number of builds per turn":
        world.config.rollup_builds_per_turn = 1
        rollup_builder._set_turn_allowance((str(world.path.resolve()), SCOPE), 3)
    elif gate == "one compression call at a time":  # The setting changes while the first call runs.
        home = tmp_path / "home"
        home.mkdir()
        options["hermes_home"] = str(home)
        world.between = lambda: (home / "config.yaml").write_text("auxiliary:\n  compression:\n    max_concurrency: 1\n")
    else:
        options["guard"] = SummarySpendGuard(max_calls=4)
    assert _chain(world, **options) == 1
    assert status().count("ready") == len(world.calls) == 1


def test_passes_that_only_look_for_work_end_after_a_compaction(world, monkeypatch):
    """On a machine so slow that looking uses up a pass's time, one more pass is asked for, not one after the other."""
    status = _closed_days(world, monkeypatch, 1)

    def slow_look(*args):  # The time runs out while the pass reads the queue, not before.
        world.advance(6)
        yield from ()

    monkeypatch.setattr(rollup_builder, "_first_candidates", slow_look)
    assert _chain(world) == 2
    assert not world.calls and "ready" not in status()


@pytest.mark.parametrize("old", [True, False], ids=["old store", "new store"])
@pytest.mark.parametrize("fallbacks", [0, 1, 2])
def test_the_work_after_a_compaction_ends_when_every_model_only_hangs(world, monkeypatch, old, fallbacks):
    """With several models a paused one is allowed again while the last one still hangs, so the pause can't end this."""
    if old:
        world.old_release()
    world.config.summary_fallback_models = ["second", "third"][:fallbacks]
    world.plan, status = [10_000], _closed_days(world, monkeypatch, 5)
    assert _chain(world) == 1 and len(world.calls) <= 2 * (1 + fallbacks) + 1
    assert old or "ready" not in status()  # The older way stores a very short day as it is.


@pytest.mark.parametrize("old", [True, False], ids=["old store", "new store"])
def test_the_work_after_a_compaction_ends_when_a_model_hangs_and_then_says_nothing(world, monkeypatch, old):
    """Such a build takes up to 10 minutes for a day and 20 for a week and brings nothing: one after a compaction."""
    if old:
        world.old_release()
    model, status = escalation._invoke_summary_llm, _closed_days(world, monkeypatch, 5, text="Dated fact. " * 10_000)
    world.plan = [10_000]
    monkeypatch.setattr(escalation, "_invoke_summary_llm",
                        lambda prompt, *args, **kwargs: "" if prompt.startswith("Compress") else model(prompt, *args, **kwargs))
    breaker = SummaryCircuitBreaker()
    for compactions in (1, 2, 3):
        assert _chain(world, breaker=breaker) == 1 and len(world.calls) == compactions
        world.advance(1800)
    assert "ready" not in status()
    world.plan = [20]  # The model is back. A day that was tried in the last hour can wait for one more compaction.
    for _ in range(2):
        _chain(world, breaker=breaker)
        world.advance(3600)
    assert status() == ["ready"] * 5


@pytest.mark.parametrize("old", [True, False], ids=["old store", "new store"])
def test_the_work_goes_on_when_one_of_two_models_hangs(world, monkeypatch, old):
    if old:
        world.old_release()
    world.config.summary_fallback_models = ["second"]
    model, status = escalation._invoke_summary_llm, _closed_days(world, monkeypatch, 5)

    def first_hangs(*args, **kwargs):
        world.plan = [20 if kwargs.get("model") == "second" else 10_000]
        return model(*args, **kwargs)

    monkeypatch.setattr(escalation, "_invoke_summary_llm", first_hangs)
    _chain(world)
    assert status() == ["ready"] * 5


def test_the_longest_calls_of_a_build_fit_into_the_claim():
    for first in (False, True):  # a week or month makes two, a first-level day three
        for kind in ("day", "week", "month"):
            assert rollup_builder.longest_build_seconds(kind, LCMConfig(rollup_from_first_level=first)) <= rollup_store._BUILD_LEASE_SECONDS


_WEEK_FAILS = {  # what sets the limit, the seconds of a day's first and second call and of a week's, days needed to see it
    "nothing set": (None, 130, 70, 200, 14), "120 seconds by hand": (120, 130, 70, 200, 14),
    "errors": (None, "error", 70, "error", 14), "empty answers": (None, "empty", 70, "empty", 28),
}


@pytest.mark.parametrize("old", [True, False], ids=["old store", "new store"])
@pytest.mark.parametrize("compactions", [1, 3])
@pytest.mark.parametrize("case", _WEEK_FAILS)
def test_a_week_that_fails_takes_no_day_with_it(world, monkeypatch, case, compactions, old):
    """A slow model: the first call for a day fails, the second works, and both calls for a week fail.

    The week's two failures pause the model and stay counted after the pause. Then each later day got its first call
    only and no text. Weeks are tried after every compaction now, so that would hit every later day.
    With nothing set the longer limits let the week work too.
    """
    by_hand, first, second, week, count = _WEEK_FAILS[case]
    monkeypatch.setattr(rollup_builder, "monotonic", lambda: time.monotonic())
    if old:
        world.old_release()
    if by_hand:
        world.config.summary_timeout_ms = by_hand * 1000
        world.config.config_sources = {**world.config.config_sources, "summary_timeout_ms": "env"}
    model, limit, kinds = escalation._invoke_summary_llm, rollup_builder._call_seconds, []

    def slow(prompt, *args, **kwargs):
        needs = week if kinds[-1] != "day" else second if prompt.startswith("Compress") else first
        if needs == "error":
            raise RuntimeError("502 bad gateway")
        if needs == "empty":
            return ""
        world.plan = [needs]
        return model(prompt, *args, **kwargs)

    monkeypatch.setattr(escalation, "_invoke_summary_llm", slow)
    monkeypatch.setattr(rollup_builder, "_call_seconds", lambda kind, *args: (kinds.append(kind), limit(kind, *args))[1])
    breaker, guard = SummaryCircuitBreaker(), SummarySpendGuard()
    world.now = datetime(2026, 11, 2, 1, tzinfo=timezone.utc)
    days = [MONDAY + timedelta(days=n) for n in range(count)]
    for day in days:
        for hour in (9, 12, 15):  # Together too long to be stored as they are when no call brings a text.
            world.node(day, text="A dated fact about the work of that day. " * 1000, hour=hour)
        for _ in range(compactions):
            world.advance(24 * 3600 / compactions)
            _chain(world, guard=guard, breaker=breaker)
    assert [world.row("day", day)["status"] for day in days] == ["ready"] * count
    assert {world.row("week", day)["status"] == "ready" for day in days[::7]} == {case == "nothing set"}


@pytest.mark.parametrize("old", [True, False], ids=["old store", "new store"])
@pytest.mark.parametrize("case", ["one day too long", "server away for a night"])
def test_a_day_that_fails_takes_no_later_day_with_it(world, monkeypatch, case, old):
    """The first call for a day always fails and the second works. On one day, or in one night, both fail."""
    if old:
        world.old_release()
    RollupStore(world.path).close()  # a bind opens the store before any summary exists
    days = [MONDAY + timedelta(days=n) for n in range(6)]
    model, night = escalation._invoke_summary_llm, datetime(2026, 11, 4, tzinfo=timezone.utc)

    def second_call_works(prompt, *args, **kwargs):
        both_fail = "too long" in prompt if case == "one day too long" else abs(world.now - night) < timedelta(hours=6)
        if both_fail or not prompt.startswith("Compress"):
            raise RuntimeError("502 bad gateway")
        return model(prompt, *args, **kwargs)

    monkeypatch.setattr(escalation, "_invoke_summary_llm", second_call_works)
    breaker, guard = SummaryCircuitBreaker(), SummarySpendGuard()
    world.now = datetime(2026, 11, 2, 1, tzinfo=timezone.utc)
    for day in days:
        fact = "A dated fact of a day that is too long. " if day == days[1] else "A dated fact about the work of the day. "
        for hour in (9, 12, 15):
            world.node(day, text=fact * 1000, hour=hour)
        for _ in range(2):
            world.advance(12 * 3600)
            _chain(world, guard=guard, breaker=breaker)
    left = [day for day in days if (world.row("day", day) or {}).get("status") != "ready"]
    assert left == ([days[1]] if case == "one day too long" else [])


def test_a_model_that_was_let_in_gets_both_requests_of_a_build(world):
    """The pause itself stays: no other build is let in while it lasts, and a model that can't be served gets one request."""
    breaker, key = SummaryCircuitBreaker(), rollup_builder._ROLLUP_ROUTE_KEY_PREFIX + "m"
    for _ in range(breaker.failure_threshold):
        breaker.record_failure(key)
    assert not rollup_builder._BuildRoutes(breaker).allows(key)
    world.advance(breaker.cooldown_seconds + 1)
    build = rollup_builder._BuildRoutes(breaker)
    assert build.allows(key)
    build.record_failure(key)
    assert build.allows(key) and not rollup_builder._BuildRoutes(breaker).allows(key)
    build.record_config_error(key)
    assert not build.allows(key)
    world.advance(breaker.cooldown_seconds + 1)  # That answer is old now and counts for no later build.
    build = rollup_builder._BuildRoutes(breaker)
    assert build.allows(key)
    build.record_failure(key)
    assert build.allows(key)


def test_a_text_over_the_cap_is_shortened_without_the_model_that_was_paused_meanwhile(world, monkeypatch):
    """Two models, the first one hangs and was paused before. In the second round it would hang once more."""
    world.config.summary_model, world.config.summary_fallback_models = "first", ["second"]
    world.config.rollup_daily_target_tokens, world.config.rollup_daily_max_tokens = 50, 100
    asked, answers = [], ["Account 2026-11-02. " * 30, "Account 2026-11-02."]

    def models(prompt, max_tokens, model="", timeout=None, reasoning_effort=""):
        asked.append(model)
        if model == "first":
            world.advance(timeout)
            raise TimeoutError("Request timed out.")
        return answers.pop(0)

    monkeypatch.setattr(escalation, "_invoke_summary_llm", models)
    breaker = SummaryCircuitBreaker()
    for _ in range(breaker.failure_threshold):
        breaker.record_failure(rollup_builder._ROLLUP_ROUTE_KEY_PREFIX + "first")
    world.advance(breaker.cooldown_seconds + 1)
    world.node(MONDAY, "Dated fact. " * 400)
    store = RollupStore(world.path)
    assert build_day(store, world.dag, world.config, SCOPE, MONDAY, circuit_breaker=breaker)["status"] == "ready"
    store.close()
    assert asked == ["first", "second", "second"] and not answers


@pytest.mark.parametrize("old", [True, False], ids=["old store", "new store"])
def test_a_slow_model_brings_a_day_and_its_week_at_default_settings(world, old):
    """It needs 200 seconds for a day and 400 for a week; 120 seconds were too few for both."""
    if old:
        world.old_release()
    else:
        RollupStore(world.path).close()  # a bind opens the store before any summary exists
    world.config.rollup_builds_per_pass = 1
    for number in range(7):
        world.node(MONDAY + timedelta(days=number))
    world.plan = [200] * 7 + [400]
    for _ in range(8):
        world.run()
    assert world.calls == [300] * 7 + [600]
    assert world.row("day", MONDAY)["status"] == world.row("week", MONDAY)["status"] == "ready"


def test_a_week_of_300_seconds_is_stored(world):
    world.ready_day()
    world.plan = [300]
    assert world.run() == 1
    assert world.calls == [600] and world.row("week", MONDAY)["status"] == "ready"


def test_a_hang_ends_is_marked_and_is_tried_again_after_the_cooldown(world):
    world.ready_day()
    world.plan = [10**6]
    world.run()
    row = world.row("week", MONDAY)
    assert world.calls == [600, 600] and row["status"] == "stale" and "not stored" in row["error"]
    world.plan = [5]
    world.run()
    assert len(world.calls) == 2  # not at once
    world.advance(3600)
    world.run()
    assert len(world.calls) == 3 and world.row("week", MONDAY)["status"] == "ready"


def test_a_claim_outlasts_a_hang_and_a_slow_second_call(world):
    """Another process looks for expired claims while the second call runs: 600 s and 350 s are inside the claim."""
    world.ready_day()
    world.plan, reclaimed = [10**6, 350], []

    def other_process():
        other = RollupStore(world.path)
        reclaimed.append(other.reclaim_stale_building())
        other.close()

    world.between = other_process
    world.run()
    assert world.calls == [600, 600] and reclaimed == [0, 0]
    row = world.row("week", MONDAY)
    assert row["status"] == "ready" and row["summary"] == "Account 2026-11-02."


def test_the_rebuild_command_uses_the_same_limits_and_help_names_them(world):
    world.ready_day()
    assert "status: complete" in world.rebuild("week", MONDAY.isoformat())
    assert world.calls == [600]
    engine = SimpleNamespace(_config=world.config)
    line = next(li for li in handle_lcm_command("help", engine).splitlines() if "/lcm rollups rebuild" in li)
    assert "a period can take minutes, sometimes much longer" in line
    first = LCMConfig(rollup_from_first_level=True)
    assert rollup_builder.longest_build_seconds("day", first) == 15 * 60
    assert rollup_builder.longest_build_seconds("week", first) == 20 * 60
    first.summary_fallback_models = ["second"]
    assert rollup_builder.longest_build_seconds("month", first) == 40 * 60
    assert rollup_builder.longest_build_seconds("day", LCMConfig(rollup_from_first_level=False)) == 10 * 60
    assert rollup_builder.longest_build_seconds("week", LCMConfig()) == 20 * 60


@pytest.mark.parametrize("opened", [True, False], ids=["opened", "no tables yet"])
@pytest.mark.parametrize(("store", "kind", "minutes"), [
    ("new", "day", 15), ("new", "week", 20), ("new", "month", 20), ("new", "all", 20),
    ("old", "day", 10), ("old", "week", 20), ("old", "all", 20),
])
def test_the_one_slot_warning_names_the_time_for_this_store(world, monkeypatch, tmp_path, store, kind, minutes, opened):
    if store == "old":
        world.old_release()
    if opened:
        RollupStore(world.path).close()
    before = list(world.dag.connection.iterdump())
    (tmp_path / "config.yaml").write_text("auxiliary:\n  compression:\n    max_concurrency: 1\n")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    text = world.rebuild(kind, MONDAY.isoformat())
    assert "status: not started" in text
    assert f"time_per_period: about {minutes} minutes if every call runs into its limit, sometimes much longer" in text
    assert world.calls == [] and list(world.dag.connection.iterdump()) == before


@pytest.mark.parametrize("state", ["closed", "unreadable"])
def test_the_one_slot_warning_comes_without_a_time_when_the_store_cannot_be_read(world, monkeypatch, tmp_path, state):
    (tmp_path / "config.yaml").write_text("auxiliary:\n  compression:\n    max_concurrency: 1\n")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    if state == "closed":
        world.dag.close()
    else:
        def refuse(connection, config):
            raise sqlite3.OperationalError("disk I/O error")
        monkeypatch.setattr(command, "resolve_first_level", refuse)
    text = world.rebuild("week", MONDAY.isoformat())
    assert "status: not started" in text and "warning: auxiliary.compression.max_concurrency is 1" in text
    assert "time_per_period" not in text and "note: to rebuild anyway" in text


# -- what a long build shares with the live chat ---------------------------------------------------------------------

@pytest.mark.parametrize("slots", [1, 2, None])
def test_a_long_week_build_holds_up_no_compaction(tmp_path, monkeypatch, slots):
    """While the week's call runs: the database takes writes, a compaction finishes, and shutdown returns.
    After two timeouts only the rollup's own route is closed and only its own guard is charged."""
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text(
        f"auxiliary:\n  compression:\n    max_concurrency: {slots}\n" if slots else "model:\n  default: stand-in\n")
    monkeypatch.setenv("HERMES_HOME", str(home))
    host = threading.BoundedSemaphore(slots or 100)
    building, release, calls = threading.Event(), threading.Event(), []

    def model(prompt, max_tokens, model="", timeout=None, reasoning_effort=""):
        name = threading.current_thread().name
        with host:
            calls.append((name, timeout))
            if name != WORKER:
                return "Account of the chat."
            building.set()
            assert release.wait(60)
            raise TimeoutError("Request timed out.")

    engine = LCMEngine(config=LCMConfig(
        database_path=str(tmp_path / "lcm.db"), embeddings_enabled=False, large_output_externalization_enabled=False,
        large_output_active_replay_stubbing_enabled=False, fresh_tail_count=2, leaf_chunk_tokens=400,
        context_threshold=0.001), hermes_home=str(home))
    engine.on_session_start(SCOPE, platform="telegram", context_length=200_000, conversation_id="conv")
    assert engine.drain_rollup_maintenance(timeout=20)
    monday = datetime.now(timezone.utc).date()
    monday -= timedelta(days=monday.weekday() + 14)
    stamp = datetime.combine(monday, datetime.min.time(), timezone.utc).timestamp() + 43_200
    with engine._dag.connection as conn:
        row = conn.execute("INSERT INTO messages(session_id, role, content, timestamp) VALUES (?, 'user', 'x', ?)",
                           (SCOPE, stamp)).lastrowid
    engine._dag.add_node(SummaryNode(
        session_id=SCOPE, summary="old fact " * 60, source_ids=[row], source_type="messages", depth=0, token_count=120,
        source_token_count=240, created_at=stamp, earliest_at=stamp, latest_at=stamp))
    store = RollupStore(engine._dag.db_path)
    config = store.resolve_first_level(engine._config)
    assert config.rollup_from_first_level is True  # the engine's own new store
    assert build_day(store, engine._dag, config, SCOPE, monday, summarizer=lambda *a, **k: ("Day account. " * 300, 1))
    store.seed_missing([("week", monday.isoformat(), SCOPE)])
    store.close()
    monkeypatch.setattr(escalation, "_invoke_summary_llm", model)

    view = [{"role": "system", "content": "system prompt"}]
    for turn in range(12):
        view += [{"role": "user", "content": f"[T{turn}] question" + " alpha beta" * 60, "timestamp": 10.0 * (turn + 1)},
                 {"role": "assistant", "content": f"reply to T{turn}" + " alpha beta" * 60}]
    engine.ingest(view)
    live, own = engine._summary_spend_guard, engine._rollup_spend_guard
    spent = own.remaining()
    compacted = []
    try:
        engine._schedule_rollup_maintenance(SCOPE)
        assert building.wait(20 if slots != 1 else 2) is (slots != 1)  # one slot: the build steps aside (#3811)
        with sqlite3.connect(engine._dag.db_path, timeout=0) as other:
            other.execute("INSERT INTO metadata(key, value) VALUES ('probe', '1')")
        other.close()
        turn = threading.Thread(daemon=True, target=lambda: compacted.append(
            engine.compress(view, current_tokens=engine.threshold_tokens + 1)))
        turn.start()
        turn.join(20)
        waited = turn.is_alive()
    finally:
        release.set()
    turn.join(20)
    assert not waited and len(compacted[0]) < len(view)
    engine.drain_rollup_maintenance(timeout=20)
    builds = [timeout for name, timeout in calls if name == WORKER]
    breaker, route = engine._summary_circuit_breaker, engine._config.summary_model
    assert breaker.allows(route) and breaker.allows("prep:" + route)
    if slots == 1:
        assert builds == []
    else:
        assert builds[:2] == [600, 600] and not breaker.allows("<rollup>:" + route)
        assert own.remaining() == spent - len(builds)
        assert live.max_calls - live.remaining() == len(calls) - len(builds)
    engine.shutdown()
