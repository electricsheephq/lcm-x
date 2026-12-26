"""#3811: rollups step aside while Hermes allows one compression call at a time
(``auxiliary.compression.max_concurrency: 1``).

A rollup build and a compaction then share Hermes' one slot, and a compaction waits for a running build.
The model stands in at ``escalation._invoke_summary_llm``, so the real escalation chain and guards run.
"""

from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timedelta, timezone

import pytest

import hermes_lcm.escalation as escalation
import hermes_lcm.rollup_builder as rollup_builder
from hermes_lcm import tools
from hermes_lcm.command import handle_lcm_command
from hermes_lcm.config import LCMConfig, hermes_auxiliary_compression_max_concurrency
from hermes_lcm.dag import SummaryNode
from hermes_lcm.engine import LCMEngine
from hermes_lcm.escalation import SummaryCircuitBreaker, SummarySpendGuard
from hermes_lcm.rollup_periods import LOCAL_DAY_ZONE_KEY
from hermes_lcm.rollup_store import RollupStore

SCOPE = "S"
SETTING = "auxiliary.compression.max_concurrency"
WORKER = "lcm-rollup-maintenance"
ORDER = "by name and in this order: missing days, then `week`, then `month`, each once it is over and with `apply`"
TODAY = datetime.now(timezone.utc).date()
MONDAY = TODAY - timedelta(days=TODAY.weekday() + 14)
TUESDAY = MONDAY + timedelta(days=1)
PAD = " alpha beta gamma delta" * 30


def _slots(home, value) -> None:
    """Write the profile's setting; None removes the line."""
    line = "" if value is None else f"    max_concurrency: {value}\n"
    (home / "config.yaml").write_text(f"auxiliary:\n  compression:\n    timeout: 120\n{line}")


class _Model:
    """Answers every summary call; ``hook`` runs first and may raise or return a text of its own."""

    def __init__(self):
        self.calls, self.hook = [], None

    def __call__(self, prompt, max_tokens, model="", timeout=None, reasoning_effort=""):
        self.calls.append(threading.current_thread().name)
        return (self.hook and self.hook(len(self.calls))) or "Account of the period."


@pytest.fixture
def model(monkeypatch):
    fake = _Model()
    monkeypatch.setattr(escalation, "_invoke_summary_llm", fake)
    return fake


@pytest.fixture
def home(tmp_path, monkeypatch):
    # The process has another profile, which allows two calls: only the engine's own profile counts.
    other = tmp_path / "other-profile"
    other.mkdir()
    _slots(other, 2)
    monkeypatch.setenv("HERMES_HOME", str(other))
    own = tmp_path / "profile"
    own.mkdir()
    _slots(own, 1)
    return own


@pytest.fixture
def make(tmp_path, home, model):
    engines = []

    def build(**settings) -> LCMEngine:
        engine = LCMEngine(config=LCMConfig(**{
            "database_path": str(tmp_path / "lcm.db"), "embeddings_enabled": False, "temporal_rollups_enabled": True,
            "large_output_externalization_enabled": False, "large_output_active_replay_stubbing_enabled": False,
            "fresh_tail_count": 2, "leaf_chunk_tokens": 400, "context_threshold": 0.001, **settings,
        }), hermes_home=str(home))
        engine.on_session_start(SCOPE, platform="telegram", context_length=200_000, conversation_id="conv")
        assert engine.drain_rollup_maintenance(timeout=20)
        engines.append(engine)
        return engine

    yield build
    for engine in engines:
        engine.shutdown()


def _leaf(engine, day, text) -> None:
    stamp = datetime.combine(day, datetime.min.time(), timezone.utc).timestamp() + 43_200
    with engine._dag.connection as conn:
        row = conn.execute(
            "INSERT INTO messages(session_id, role, content, timestamp) VALUES (?, 'user', ?, ?)", (SCOPE, text, stamp),
        ).lastrowid
    engine._dag.add_node(SummaryNode(
        session_id=SCOPE, summary=text, source_ids=[row], source_type="messages", depth=0, token_count=200,
        source_token_count=400, created_at=stamp, earliest_at=stamp, latest_at=stamp))


def _rows(engine) -> dict:
    return {(row[0], row[1]): tuple(row[2:]) for row in engine._dag.connection.execute(
        "SELECT period_kind, period_start, status, generation, built_at, failed_at, error, source_fingerprint, "
        "lease_expires_at, lease_nonce, summary FROM lcm_rollups")}


def _found_again(before, after) -> bool:
    """The row is as the claim found it; only the generation has moved on."""
    return before[0] == after[0] and before[2:] == after[2:]


def _pass(engine, home, **kwargs) -> int:
    return rollup_builder.run_rollup_maintenance(
        engine._dag, engine._config, SCOPE, circuit_breaker=SummaryCircuitBreaker(),
        spend_guard=SummarySpendGuard(), hermes_home=str(home), **kwargs)


def _told(caplog) -> int:
    return sum(SETTING in record.getMessage() and record.levelno == logging.INFO for record in caplog.records)


MODES = pytest.mark.parametrize("first_level", [False, True], ids=["merged", "first-level"])


# -- no call and no claim; the rows are kept up to date ---------------------------------------------------------

@MODES
def test_no_call_no_claim_no_follow_up_and_one_line(make, home, model, monkeypatch, caplog, first_level):
    engine = make(rollup_from_first_level=first_level)
    claim, claims = RollupStore.upsert_building, []
    monkeypatch.setattr(RollupStore, "upsert_building",
                        lambda store, *args, **kwargs: claims.append(args) or claim(store, *args, **kwargs))
    _leaf(engine, MONDAY, "monday fact" + PAD)
    follow_ups = []
    with caplog.at_level(logging.INFO, logger="hermes_lcm"):
        assert _pass(engine, home, after_compaction=True, on_catchup_remaining=lambda: follow_ups.append(1)) == 0
    assert model.calls == [] and claims == [] and follow_ups == [] and _told(caplog) == 1
    row = _rows(engine)["day", MONDAY.isoformat()]
    assert row[0] == "stale" and row[2] is None

    _slots(home, 2)
    assert _pass(engine, home, after_compaction=True, on_catchup_remaining=lambda: follow_ups.append(1)) >= 1
    assert model.calls and _rows(engine)["day", MONDAY.isoformat()][0] == "ready"


@MODES
def test_housekeeping_goes_on(make, home, model, first_level):
    _slots(home, 2)
    engine = make(rollup_from_first_level=first_level)
    _leaf(engine, MONDAY, "monday fact" + PAD)
    assert _pass(engine, home) >= 1
    assert _rows(engine)["day", MONDAY.isoformat()][0] == "ready"
    with engine._dag.connection as conn:  # a build that crashed long ago
        conn.execute("INSERT INTO lcm_rollups(period_kind, period_start, scope, status, lease_expires_at, lease_nonce) "
                     "VALUES ('day', '2020-01-01', ?, 'building', '2020-01-01T00:00:00+00:00', 'gone')", (SCOPE,))
    _slots(home, 1)
    calls = len(model.calls)
    _leaf(engine, MONDAY, "late monday fact" + PAD)
    _leaf(engine, TUESDAY, "tuesday fact" + PAD)
    with engine._dag.connection as conn:  # as after an outbox that lost Tuesday: the reader asks for it
        conn.execute("DELETE FROM lcm_rollup_invalidations WHERE covered_start >= ?",
                     (datetime.combine(TUESDAY, datetime.min.time(), timezone.utc).timestamp(),))
    assert _pass(engine, home, seed=[("day", TUESDAY.isoformat())]) == 0
    rows = _rows(engine)
    assert rows["day", MONDAY.isoformat()][0] == "stale"  # the outdated rollup is not served as ready
    assert rows["day", "2020-01-01"][0] == "stale"  # the expired claim is free again
    assert rows["day", TUESDAY.isoformat()][0] == "stale"  # the requested day waits
    assert len(model.calls) == calls


@pytest.mark.parametrize(("slots", "asked"), [(1, 0), (2, 1)])
def test_a_pass_that_runs_out_of_time_asks_for_no_follow_up(make, home, model, monkeypatch, slots, asked):
    engine = make()
    _leaf(engine, MONDAY, "monday fact" + PAD)
    _slots(home, slots)
    ticks = iter(range(0, 10_000, 100))
    monkeypatch.setattr(rollup_builder, "monotonic", lambda: next(ticks))
    follow_ups = []
    assert _pass(engine, home, after_compaction=True, on_catchup_remaining=lambda: follow_ups.append(1)) == 0
    assert len(follow_ups) == asked


def test_no_turn_allowance_is_used(make, home, model):
    engine = make(rollup_builds_per_turn=3)
    _leaf(engine, MONDAY, "monday fact" + PAD)
    key = engine._rollup_maintenance_key(SCOPE)
    rollup_builder._set_turn_allowance(key, 3)
    assert _pass(engine, home) == 0
    assert rollup_builder._remaining_turn_allowance(key) == 3 and model.calls == []


# -- the setting changes while a build is under way -------------------------------------------------------------

def _set_attempt(engine, **columns) -> None:
    with engine._dag.connection as conn:
        conn.execute(f"UPDATE lcm_rollups SET {', '.join(f'{name}=?' for name in columns)} WHERE period_kind='day'",
                     tuple(columns.values()))


@pytest.mark.parametrize(("first_level", "found"), [
    (False, "new"), (False, "failed"), (False, "early retry"), (True, "new"), (True, "failed"),
])  # only the older builder has the early retry
def test_change_to_one_between_two_calls_gives_the_claim_back(make, home, model, caplog, first_level, found):
    _slots(home, 2)
    engine = make(rollup_from_first_level=first_level)
    _leaf(engine, MONDAY, "monday fact" + PAD)
    rollup_builder.mark_stale_for_published_summary(engine._dag, SCOPE, None)
    if found == "failed":
        _set_attempt(engine, status="failed", built_at="2020-01-01T00:00:00+00:00", source_fingerprint="old",
                     failed_at="2020-01-01T00:00:00+00:00", error="RuntimeError: old")
    elif found == "early retry":
        _set_attempt(engine, built_at=datetime.now(timezone.utc).isoformat(), source_fingerprint="catchup:old")
    key = ("day", MONDAY.isoformat())
    before = _rows(engine)[key]

    def level_1_fails_and_the_owner_edits(call):
        _slots(home, 1)
        raise TimeoutError("Request timed out.")

    model.hook, follow_ups = level_1_fails_and_the_owner_edits, []
    run = dict(after_compaction=True, on_catchup_remaining=lambda: follow_ups.append(1))
    with caplog.at_level(logging.INFO, logger="hermes_lcm"):
        assert _pass(engine, home, **run) == 1
    assert len(model.calls) == 1  # level 2 was not asked
    assert _found_again(before, _rows(engine)[key]) and follow_ups == [] and _told(caplog) == 1

    model.hook = None
    assert _pass(engine, home, **run) == 0 and len(model.calls) == 1
    _slots(home, None)
    assert _pass(engine, home, **run) >= 1  # the next pass: no cooldown, no parking
    assert _rows(engine)[key][0] == "ready"


@MODES
def test_change_to_one_during_the_last_call_of_a_failing_build_gives_the_claim_back(make, home, model, first_level):
    """Level 2 is running when the setting changes and then brings nothing usable: no later call is there to refuse."""
    _slots(home, 2)
    engine = make(rollup_from_first_level=first_level, rollup_daily_target_tokens=20, rollup_daily_max_tokens=30)
    _leaf(engine, MONDAY, "monday fact" + PAD)
    rollup_builder.mark_stale_for_published_summary(engine._dag, SCOPE, None)
    key = ("day", MONDAY.isoformat())
    before = _rows(engine)[key]

    def both_levels_fail_and_the_owner_edits_during_the_second(call):
        if call == 2:
            _slots(home, 1)
        raise TimeoutError("Request timed out.")

    model.hook = both_levels_fail_and_the_owner_edits_during_the_second
    assert _pass(engine, home) == 1 and len(model.calls) == 2
    assert _found_again(before, _rows(engine)[key])
    model.hook = None
    _slots(home, 2)
    assert _pass(engine, home) >= 1  # the next pass: no cooldown
    assert _rows(engine)[key][0] == "ready"


@pytest.mark.parametrize(("first_level", "kind"), [(False, "week"), (True, "week"), (False, "month")])
def test_a_week_or_month_gives_its_claim_back_too(make, home, model, first_level, kind):
    _slots(home, 2)
    engine = make(rollup_from_first_level=first_level, l3_truncate_tokens=1)
    day = (TODAY.replace(day=1) - timedelta(days=1)).replace(day=15)
    start = day - timedelta(days=day.weekday()) if kind == "week" else day.replace(day=1)
    _leaf(engine, day, "a fact" + PAD)
    assert "status: complete" in handle_lcm_command(f"rollups rebuild day {day}", engine)
    with engine._dag.connection as conn:  # the week or month is the only work left
        conn.execute("DELETE FROM lcm_rollups WHERE period_kind != 'day'")
        conn.execute("INSERT INTO lcm_rollups(period_kind, period_start, scope, status) VALUES (?, ?, ?, 'stale')",
                     (kind, start.isoformat(), SCOPE))
    before, calls = _rows(engine)[kind, start.isoformat()], len(model.calls)

    def level_1_fails_and_the_owner_edits(call):
        _slots(home, 1)
        raise TimeoutError("Request timed out.")

    model.hook = level_1_fails_and_the_owner_edits
    assert _pass(engine, home) == 1 and len(model.calls) == calls + 1
    assert _found_again(before, _rows(engine)[kind, start.isoformat()])
    model.hook = None
    _slots(home, 2)
    assert _pass(engine, home) >= 1
    assert _rows(engine)[kind, start.isoformat()][0] == "ready"


def test_a_claim_that_another_process_took_over_is_left_alone(make, home):
    engine = make()
    key = ("day", MONDAY.isoformat())
    first, second = (RollupStore(engine._dag.db_path) for _ in range(2))
    try:
        lost = first.upsert_building(*key, SCOPE, attempt_cutoff=datetime.now(timezone.utc).isoformat())
        with engine._dag.connection as conn:
            conn.execute("UPDATE lcm_rollups SET lease_expires_at='2020-01-01T00:00:00+00:00'")
        assert second.reclaim_stale_building() == 1
        assert second.upsert_building(*key, SCOPE)
        taken = _rows(engine)[key]
        assert first.release_claim(lost) is False
        assert _rows(engine)[key] == taken and taken[0] == "building"
    finally:
        first.close()
        second.close()


def test_change_to_one_between_two_requests_of_one_build(make, home, model):
    """A summary over the hard limit is summarised again; that second request steps aside too."""
    _slots(home, 2)
    engine = make(rollup_daily_target_tokens=20, rollup_daily_max_tokens=30)
    _leaf(engine, MONDAY, "monday fact" + PAD * 3)

    def too_long(call):
        _slots(home, 1)
        return "still too long" + PAD

    model.hook = too_long
    assert _pass(engine, home) == 1 and len(model.calls) == 1
    row = _rows(engine)["day", MONDAY.isoformat()]
    assert row[0] == "stale" and row[2] is None and row[4] is None and row[8] is None


def test_change_to_one_after_the_claim_uses_no_turn_allowance(make, home, model, monkeypatch):
    _slots(home, 2)
    engine = make(rollup_builds_per_turn=3)
    _leaf(engine, MONDAY, "monday fact" + PAD)
    key = engine._rollup_maintenance_key(SCOPE)
    rollup_builder._set_turn_allowance(key, 3)
    claim = RollupStore.upsert_building

    def claim_then_edit(store, *args, **kwargs):
        token = claim(store, *args, **kwargs)
        _slots(home, 1)
        return token

    monkeypatch.setattr(RollupStore, "upsert_building", claim_then_edit)
    assert _pass(engine, home) == 0
    assert rollup_builder._remaining_turn_allowance(key) == 3 and model.calls == []
    row = _rows(engine)["day", MONDAY.isoformat()]
    assert row[0] == "stale" and row[2] is None


def test_an_accepted_call_is_stored_although_the_setting_changed_meanwhile(make, home, model):
    _slots(home, 2)
    engine = make()
    _leaf(engine, MONDAY, "monday fact" + PAD)
    model.hook = lambda call: _slots(home, 1)
    assert _pass(engine, home) == 1
    assert _rows(engine)["day", MONDAY.isoformat()][0] == "ready"


# -- which values count ------------------------------------------------------------------------------------------

@pytest.mark.parametrize(("written", "read", "builds"), [
    ("1", 1, False), ('"1"', 1, False), ("1.5", 1, False),
    ("2", 2, True), (None, None, True), ("0", 0, True), ("-1", -1, True), ("true", None, True),
    ("one", None, True), ("[1]", None, True),
])
def test_values_count_as_the_reader_says(make, home, model, written, read, builds):
    _slots(home, written)
    assert hermes_auxiliary_compression_max_concurrency(str(home)) == read
    engine = make()
    _leaf(engine, MONDAY, "monday fact" + PAD)
    _pass(engine, home)
    assert bool(model.calls) is builds
    assert ("automatic_builds" in json.loads(tools.lcm_inspect({}, engine=engine))["temporal_rollups"]) is not builds


@pytest.mark.parametrize("damage", ["broken", "missing"])
def test_an_unreadable_config_does_not_stop_rollups(make, home, model, damage):
    if damage == "broken":
        (home / "config.yaml").write_text("auxiliary: {compression: {max_concurrency: 1\n")
    else:
        (home / "config.yaml").rename(home / "config.old")
    assert hermes_auxiliary_compression_max_concurrency(str(home)) is None
    engine = make()
    _leaf(engine, MONDAY, "monday fact" + PAD)
    _pass(engine, home)
    assert model.calls


# -- status and command ------------------------------------------------------------------------------------------

def test_status_names_the_setting_on_both_surfaces_only_when_it_applies(make, home):
    engine = make()

    def both():
        return json.loads(tools.lcm_inspect({}, engine=engine))["temporal_rollups"], handle_lcm_command("rollups", engine)

    status, text = both()
    assert status.pop("automatic_builds") == f"off: {SETTING} is 1"
    for part in (f"automatic_builds: off: {SETTING} is 1", "one compression call at a time", "2 or more",
                 "remove the line", "no restart is needed", "`/lcm rollups rebuild` still works",
                 ORDER):
        assert part in text
    _slots(home, 2)
    plain_status, plain_text = both()
    assert plain_status == status  # nothing but the one field
    added = [line for line in text.splitlines() if line not in plain_text.splitlines()]
    assert len(added) == 4 and plain_text.splitlines() == [li for li in text.splitlines() if li not in added]

    _slots(home, 1)
    engine._config.temporal_rollups_enabled = False
    status, text = both()
    assert "automatic_builds" not in status and "automatic_builds" not in text


def test_status_promises_no_rebuild_after_a_change_of_zone(make, home):
    engine = make()
    engine._config.local_days, engine._config.summary_time_zone = True, "Asia/Tokyo"
    text = handle_lcm_command("rollups", engine)
    assert "the configured zone is Asia/Tokyo" in text and "next maintenance pass rebuilds them" not in text
    _slots(home, 2)
    text = handle_lcm_command("rollups", engine)
    assert "the configured zone is Asia/Tokyo; the next maintenance pass rebuilds them" in text


def test_status_promises_no_build_in_a_zone_this_machine_does_not_know(make, home):
    engine = make()
    with engine._dag.connection as conn:
        conn.execute("INSERT OR REPLACE INTO metadata(key, value) VALUES (?, 'Mars/Base')", (LOCAL_DAY_ZONE_KEY,))
    text = handle_lcm_command("rollups", engine)
    assert "does not know Mars/Base" in text and "No rollup is built here" in text and "automatic_builds: off" in text
    assert "builds rollups again" not in text and "still works" not in text


@pytest.mark.parametrize("apply", ["apply", "--apply"])
def test_rebuild_command_warns_first_and_builds_with_apply(make, home, model, apply):
    engine = make()
    _leaf(engine, MONDAY, "monday fact" + PAD)
    before = _rows(engine)
    text = handle_lcm_command(f"rollups rebuild day {MONDAY}", engine)
    command = f"rollups rebuild day {MONDAY.isoformat()} apply"
    assert "status: not started" in text and SETTING in text and "may have to wait" in text
    assert f"`/lcm {command}`" in text
    assert model.calls == [] and _rows(engine) == before
    assert "requires <day|week|month|all>" in handle_lcm_command("rollups rebuild apply", engine)  # still checked first
    today = datetime.now(timezone.utc).date()  # not TODAY: a run can pass midnight after this file was loaded
    assert f"rebuild week {today.isoformat()} apply`" in handle_lcm_command("rollups rebuild week", engine)

    text = handle_lcm_command(command.replace("apply", apply), engine)
    assert "status: complete" in text and f"- day {MONDAY.isoformat()}: ready" in text and model.calls


@MODES
def test_rebuild_command_says_what_no_later_pass_finishes(make, home, model, first_level):
    engine = make(rollup_from_first_level=first_level, l3_truncate_tokens=1)
    day = (TODAY.replace(day=1) - timedelta(days=1)).replace(day=15)
    _leaf(engine, day, "a fact" + PAD)
    note = (f"note: no background pass renews rollups here; next, {ORDER}; "
            "if a build failed and no day is missing, run the same command again")

    def rebuild(kind):
        return handle_lcm_command(f"rollups rebuild {kind} {day} apply", engine)

    deferred = rebuild("week")
    assert "deferred" in deferred and note in deferred
    assert note in rebuild("day")  # the day is ready, its week and month are not
    assert note in rebuild("week")
    text = rebuild("month")
    assert "status: complete" in text and "note:" not in text  # nothing is left outdated
    text = rebuild("day")  # takes the ready week and month out of use
    assert "status: complete" in text and note in text
    bounded = rebuild("all")
    assert "bounded; not attempted" in bounded and note in bounded
    if first_level:  # the older builder keeps such a short source as it is
        model.hook = lambda call: "too long " * 4000  # the model fails, no day is missing
        text = rebuild("week")
        assert "deferred" in text and note in text
        model.hook = None
    _slots(home, 2)
    assert "note:" not in rebuild("day") and "note:" not in rebuild("all")


def test_a_failed_period_is_named_too(make, home, model, monkeypatch):
    engine = make()
    day = (TODAY.replace(day=1) - timedelta(days=1)).replace(day=15)
    _leaf(engine, day, "a fact" + PAD)
    for kind in ("day", "week", "month"):
        text = handle_lcm_command(f"rollups rebuild {kind} {day} apply", engine)
    assert "note:" not in text

    def broken(*args, **kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(rollup_builder, "_summarize_capped", broken)
    text = handle_lcm_command(f"rollups rebuild month {day} apply", engine)
    assert sorted(row[0] for row in _rows(engine).values()) == ["failed", "ready", "ready"]
    assert "month" in text and "failed" in text and "if a build failed and no day is missing" in text


@pytest.mark.parametrize(("kind", "orders"), [("day", False), ("week", True), ("month", True), ("all", True)])
def test_the_warning_before_the_start_names_the_order(make, home, model, kind, orders):
    text = handle_lcm_command(f"rollups rebuild {kind} {MONDAY}", make())
    assert "status: not started" in text and (ORDER in text) is orders and model.calls == []


@pytest.mark.parametrize("apply", ["", " apply", " --apply"])
def test_rebuild_command_builds_at_once_on_other_profiles(make, home, model, apply):
    """The printed command still works after the owner has followed the advice to set 2."""
    _slots(home, 2)
    engine = make()
    _leaf(engine, MONDAY, "monday fact" + PAD)
    text = handle_lcm_command(f"rollups rebuild day {MONDAY}{apply}", engine)
    assert "status: complete" in text and f"- day {MONDAY.isoformat()}: ready" in text
    assert "warning" not in text and "apply" not in text and model.calls
    assert "[date] [apply]" in handle_lcm_command("help", engine)


# -- what is there stays readable ---------------------------------------------------------------------------------

def test_a_ready_rollup_is_served_and_a_day_without_one_comes_from_its_summaries(make, home, model):
    engine = make()
    _leaf(engine, MONDAY, "monday fact" + PAD)
    _leaf(engine, TUESDAY, "tuesday fact" + PAD)
    assert "status: complete" in handle_lcm_command(f"rollups rebuild day {MONDAY} apply", engine)
    monday = tools.lcm_recent({"period": f"date:{MONDAY}"}, engine=engine)
    tuesday = tools.lcm_recent({"period": f"date:{TUESDAY}"}, engine=engine)
    assert engine.drain_rollup_maintenance(timeout=20)
    assert json.loads(monday)["mode"] == "rollup" and "Account of the period." in monday
    assert json.loads(tuesday)["mode"] != "rollup" and "tuesday fact" in tuesday
    assert set(model.calls) == {threading.current_thread().name}  # the reader's request built nothing


# -- the fault itself ------------------------------------------------------------------------------------------------

def test_a_compaction_does_not_wait_for_a_rollup(make, home, model):
    """Hermes gives every compression call of a profile one of ``max_concurrency`` slots and waits without a limit."""
    slot, building, release = threading.BoundedSemaphore(1), threading.Event(), threading.Event()

    def hold_the_slot(call):
        with slot:
            if threading.current_thread().name == WORKER:
                building.set()
                assert release.wait(90)

    model.hook = hold_the_slot
    engine = make()
    _leaf(engine, MONDAY, "monday fact" + PAD)
    view = [{"role": "system", "content": "system prompt"}]
    for turn in range(12):
        view += [{"role": "user", "content": f"[T{turn}] question{PAD}", "timestamp": 10.0 * (turn + 1)},
                 {"role": "assistant", "content": f"reply to T{turn}{PAD}"}]
    engine.ingest(view)
    result = []
    try:
        engine._schedule_rollup_maintenance(SCOPE)
        building.wait(3)  # without the rule the build now holds the slot
        turn = threading.Thread(
            target=lambda: result.append(engine.compress(view, current_tokens=engine.threshold_tokens + 1)), daemon=True)
        turn.start()
        turn.join(60)
        waited = turn.is_alive()
    finally:
        release.set()
    turn.join(20)
    assert not waited, "the compaction waited for the rollup build"
    assert len(result[0]) < len(view)
    assert engine.drain_rollup_maintenance(timeout=20)
    assert WORKER not in model.calls
