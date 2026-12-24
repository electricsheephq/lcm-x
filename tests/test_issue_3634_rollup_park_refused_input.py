"""#3634: park only a rollup whose whole input was refused by the full model chain."""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta, timezone
from itertools import count
from types import SimpleNamespace

import pytest

from hermes_lcm import escalation, rollup_builder, rollup_store
from hermes_lcm.command import _rollups_rebuild_text
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryDAG, SummaryNode
from hermes_lcm.escalation import SummaryCircuitBreaker, SummarySpendGuard
from hermes_lcm.rollup_builder import build_day, build_week, run_rollup_maintenance
from hermes_lcm.rollup_store import RollupStore
from hermes_lcm.tokens import count_messages_tokens, count_tokens

# These tests cover the older builder, which stores that already had rollups keep.
pytestmark = pytest.mark.usefixtures("older_rollup_store")

DAY = date(2026, 11, 10)
MONDAY = DAY - timedelta(days=1)
SCOPE = "parked-rollup"
SOURCE = "Detailed source material and historical decisions. " * 24
ACCEPTED = "Short summary."
SIZE_REFUSAL = RuntimeError("maximum context length exceeded")
PARK_REASON = (
    "incomplete: input does not fit the summary model's context window; parked until its sources change"
)
ROLLUP_KEY = "<rollup>:"
HOUR = timedelta(hours=1)
LEVEL3_REASON = "incomplete: summary at level 3; not stored"


@pytest.fixture
def clock(monkeypatch):
    class Clock(datetime):
        current = datetime(2026, 11, 13, 12, tzinfo=timezone.utc)

        @classmethod
        def now(cls, tz=None):
            return cls.current.astimezone(tz)

    monkeypatch.setattr(rollup_builder, "datetime", Clock)
    monkeypatch.setattr(rollup_store, "datetime", Clock)
    return Clock


@pytest.fixture
def parts(tmp_path, clock):
    db_path = tmp_path / "rollups.db"
    dag = SummaryDAG(db_path)
    store = RollupStore(db_path)
    config = LCMConfig(
        database_path=str(db_path), temporal_rollups_enabled=True,
        rollup_daily_target_tokens=12, rollup_daily_max_tokens=20,
        rollup_aggregate_max_tokens=30, rollup_builds_per_pass=1,
        summary_prompt_version=1,
    )
    try:
        yield store, dag, config
    finally:
        store.close()
        dag.close()


@pytest.fixture
def add_node(parts):
    _, dag, _ = parts
    message_ids = count(1)

    def add(day=DAY, summary=SOURCE, *, parents=()):
        stamp = datetime(day.year, day.month, day.day, 12, tzinfo=timezone.utc).timestamp()
        return dag.add_node(SummaryNode(
            session_id=SCOPE, depth=int(bool(parents)), summary=summary,
            token_count=count_tokens(summary), source_token_count=200,
            source_ids=list(parents) if parents else [next(message_ids)],
            source_type="nodes" if parents else "messages",
            created_at=stamp, earliest_at=stamp, latest_at=stamp,
        ))

    return add


class Provider:
    def __init__(self):
        self.answer = lambda prompt, max_tokens, model: SIZE_REFUSAL
        self.calls = []

    def __call__(self, prompt, max_tokens, model="", **kwargs):
        self.calls.append((prompt, max_tokens, model))
        answer = self.answer(prompt, max_tokens, model)
        if isinstance(answer, BaseException):
            escalation._summary_call.error = answer
            return None
        return answer


@pytest.fixture
def provider(monkeypatch):
    stub = Provider()
    monkeypatch.setattr(escalation, "_call_llm_for_summary", stub)
    return stub


@pytest.fixture
def maintenance(parts):
    _, dag, config = parts
    breaker = SummaryCircuitBreaker()
    guard = SummarySpendGuard()

    def run(**kwargs):
        return run_rollup_maintenance(
            dag, config, SCOPE, circuit_breaker=breaker, spend_guard=guard, **kwargs,
        )

    return run, breaker, guard


def _row(store, day=DAY, kind="day"):
    return store.get_rollup(kind, day.isoformat(), SCOPE)


def _raw_row(store, day=DAY):
    return store.connection.execute(
        "SELECT * FROM lcm_rollups WHERE scope = ? AND period_kind = 'day' AND period_start = ?",
        (SCOPE, day.isoformat()),
    ).fetchone()


def _assert_parked(row):
    assert row["status"] == "stale"
    assert row["error"] == PARK_REASON
    assert row["source_fingerprint"].startswith("parked:")


@pytest.mark.parametrize("change", ["leaf", "merged-parent", "rewrite"])
def test_01_source_change_retries_parked_day(parts, add_node, clock, maintenance, provider, change):
    store, _, _ = parts
    run, _, _ = maintenance
    first = add_node(summary="First " + SOURCE)
    second = add_node(summary="Second " + SOURCE)
    assert run() == 1
    assert len(provider.calls) == 2
    _assert_parked(_row(store))

    if change == "leaf":
        source_ids = [first, second, add_node(summary="New leaf " + SOURCE)]
        changed_text = "New leaf"
    elif change == "merged-parent":
        assert not store.has_pending_invalidations(SCOPE)
        source_ids = [add_node(summary="Merged parent " + SOURCE, parents=(first, second))]
        assert not store.has_pending_invalidations(SCOPE)
        changed_text = "Merged parent"
    else:
        changed_text = "Rewritten first"
        with store.connection:
            store.connection.execute(
                "UPDATE summary_nodes SET summary = ? WHERE node_id = ?", (changed_text + " " + SOURCE, first),
            )
        source_ids = [first, second]

    provider.answer = lambda *_: ACCEPTED
    clock.current += HOUR
    assert run() == 1
    assert len(provider.calls) == 3
    assert changed_text in provider.calls[-1][0]
    row = _row(store)
    assert row["status"] == "ready"
    assert row["source_node_ids"] == source_ids
    assert row["summary"] == ACCEPTED


def test_03_parked_day_skips_hourly_and_catchup_calls(parts, add_node, clock, maintenance, provider, caplog):
    store, _, config = parts
    run, _, guard = maintenance
    config.summary_model = " main "
    config.summary_fallback_models = ("backup", " main", " backup ")
    add_node()

    assert run() == 1
    assert [(limit, model) for _, limit, model in provider.calls] == [
        (24, "main"), (24, "backup"), (12, "main"), (12, "backup"),
    ]
    assert guard.remaining() == guard.max_calls - 4
    parked = _row(store)
    _assert_parked(parked)
    assert _raw_row(store)["source_fingerprint"] == "catchup:" + parked["source_fingerprint"]
    assert _raw_row(store)["failed_at"] is None
    [warning] = [r for r in caplog.records if r.name == rollup_builder.__name__ and r.levelno == logging.WARNING]
    assert str(DAY) in warning.getMessage() and "day" in warning.getMessage()
    assert PARK_REASON in warning.getMessage()
    assert SOURCE not in warning.getMessage()

    caplog.clear()
    clock.current += timedelta(minutes=5)
    assert run(after_compaction=True) == 0
    assert _row(store)["generation"] == parked["generation"] + 1
    assert _raw_row(store)["source_fingerprint"] == parked["source_fingerprint"]
    assert run(after_compaction=True) == 0
    assert _row(store)["generation"] == parked["generation"] + 1

    clock.current += HOUR
    assert run() == 0
    assert _row(store)["generation"] == parked["generation"] + 2
    assert _raw_row(store)["source_fingerprint"] == "catchup:" + parked["source_fingerprint"]
    _assert_parked(_row(store))
    assert len(provider.calls) == 4
    assert not [record for record in caplog.records if record.levelno >= logging.WARNING]


def test_04_refusal_does_not_stop_later_day(parts, add_node, clock, maintenance, provider):
    store, _, config = parts
    run, breaker, _ = maintenance
    config.rollup_builds_per_pass = 2
    add_node(summary="Too big " + SOURCE)
    add_node(MONDAY, summary="Fits " + SOURCE)
    provider.answer = lambda prompt, *_: SIZE_REFUSAL if "Too big" in prompt else ACCEPTED

    assert run() == 2
    assert len(provider.calls) == 3
    assert breaker.allows(ROLLUP_KEY)
    assert breaker._failures == {}
    _assert_parked(_row(store))
    assert _row(store, MONDAY)["status"] == "ready"

    # An unchanged parked row can be considered first without using the only build slot.
    config.rollup_builds_per_pass = 1
    add_node(MONDAY, summary="Fits after a new source " + SOURCE)
    clock.current += HOUR
    assert run() == 1
    assert len(provider.calls) == 4
    assert "Fits after a new source" in provider.calls[-1][0]
    _assert_parked(_row(store))


def test_05_repark_does_not_restore_old_summary(parts, add_node, clock, maintenance, provider):
    store, dag, config = parts
    run, _, _ = maintenance
    add_node()
    old_summary = "Old published text."
    provider.answer = lambda *_: old_summary
    assert build_day(store, dag, config, SCOPE, DAY)["summary"] == old_summary
    add_node(summary="New source " + SOURCE)

    provider.answer = lambda *_: SIZE_REFUSAL
    clock.current += HOUR
    assert run() == 1
    assert _row(store)["summary"] == old_summary

    provider.answer = lambda *_: ACCEPTED
    clock.current += HOUR
    assert run() == 0
    assert len(provider.calls) == 3
    parked = _row(store)
    _assert_parked(parked)
    assert parked["summary"] == old_summary


@pytest.mark.parametrize(
    "ending, answer, calls, failures, rejections, opened",
    [
        ("timeout", TimeoutError("timed out"), 2, 2, 0, True),
        ("503", RuntimeError("HTTP 503 unavailable"), 2, 2, 0, True),
        ("config", RuntimeError("HTTP 404 model not found"), 1, 0, 0, True),
        ("content-filter", RuntimeError("Error code: 400 - contentFilter"), 2, 0, 0, False),
        ("empty", "", 2, 0, 2, False),
        ("not-shorter", SOURCE * 3, 2, 0, 2, False),
        ("spend-during-build", "", 0, 0, 0, False),
        ("open-during-build", "", 0, 2, 0, True),
        ("continuation-reserve", "", 1, 0, 1, False),
        ("second-pass-cut", SIZE_REFUSAL, 3, 2, 0, True),
        ("empty-after-strip", "Covers: time unknown (#1 to #2).", 1, 0, 0, False),
        ("pass-spend-stop", "", 0, 0, 0, False),
        ("pass-route-stop", "", 0, 2, 0, True),
        ("source-mutation", ACCEPTED, 1, 0, 0, False),
        ("expired-lease", ACCEPTED, 0, 0, 0, False),
    ],
)
def test_02_other_endings_keep_retry(
    parts, add_node, clock, maintenance, provider, monkeypatch,
    ending, answer, calls, failures, rejections, opened,
):
    store, dag, config = parts
    run, breaker, guard = maintenance
    monkeypatch.setattr(escalation, "time", SimpleNamespace(monotonic=lambda: clock.current.timestamp()))
    add_node()
    store.drain_invalidations()
    before = dict(_raw_row(store))
    expected_reason = LEVEL3_REASON
    expected_status = "stale"
    cutoff = (clock.current - HOUR).isoformat()
    provider.answer = lambda *_: answer

    if ending in {"open-during-build", "pass-route-stop"}:
        for _ in range(breaker.failure_threshold):
            breaker.record_failure(ROLLUP_KEY)
    if ending in {"spend-during-build", "pass-spend-stop"}:
        guard.max_calls = 1
        assert guard.try_record_call()

    if ending in {"spend-during-build", "open-during-build"}:
        # Enter the builder as if the guard or circuit changed after maintenance's preflight.
        assert build_day(
            store, dag, config, SCOPE, DAY, attempt_cutoff=cutoff,
            circuit_breaker=breaker, spend_guard=guard,
        ) is None
    elif ending.startswith("pass-"):
        assert run() == 0
        assert dict(_raw_row(store)) == before
    elif ending == "continuation-reserve":
        guard.max_calls = 3
        assert run(continuation=True) == 1
        expected_reason = "incomplete: continuation spend reserve reached; not stored"
    elif ending == "expired-lease":
        token = store.upsert_building("day", DAY.isoformat(), SCOPE, attempt_cutoff=cutoff)
        clock.current += timedelta(seconds=rollup_store._BUILD_LEASE_SECONDS - 1)
        assert run() == 0
        assert _raw_row(store)["status"] == "building"
        clock.current += timedelta(seconds=2)
        assert run() == 0
        assert _raw_row(store)["generation"] == token.generation + 1
        assert not store.mark_ready(token, ACCEPTED, count_tokens(ACCEPTED), [], "obsolete")
        expected_reason = None
    else:
        if ending == "second-pass-cut":
            provider.answer = lambda *_: "Still over cap. " * 12 if len(provider.calls) == 1 else answer
        elif ending == "empty-after-strip":
            config.summary_coverage_line = True
            expected_reason = "ValueError: empty rollup summary"
            expected_status = "failed"
        elif ending == "source-mutation":
            def answer_during_mutation(*_):
                add_node(summary="Published during the claim " + SOURCE)
                return ACCEPTED

            provider.answer = answer_during_mutation
            expected_reason = "source mutation pending"
        assert run() == 1

    assert len(provider.calls) == calls
    assert breaker._failures.get(ROLLUP_KEY, 0) == failures
    assert breaker._rejections.get(ROLLUP_KEY, 0) == rejections
    assert breaker.allows(ROLLUP_KEY) is not opened
    provider.answer = lambda *_: ACCEPTED

    if ending.startswith("pass-"):
        clock.current += timedelta(seconds=max(guard.backoff_seconds, breaker.cooldown_seconds) + 1)
    else:
        row = dict(_raw_row(store))
        assert row["status"] == expected_status
        assert row["error"] == expected_reason
        assert (row["failed_at"] is not None) == (expected_status == "failed")
        assert row["source_fingerprint"] == "catchup:"
        if ending == "source-mutation":
            # The next maintenance pass drains this invalidation before checking cooldown.
            store.drain_invalidations()
            row = dict(_raw_row(store))
        clock.current = datetime.fromisoformat(row["built_at"]) + HOUR - timedelta(seconds=1)
        assert run() == 0
        assert dict(_raw_row(store)) == row
        assert len(provider.calls) == calls
        if expected_status == "stale":
            assert run(after_compaction=True) == 1
            assert len(provider.calls) == calls + 1
            assert _row(store)["status"] == "ready"
            return
        assert run(after_compaction=True) == 0
        assert dict(_raw_row(store)) == row
        clock.current += timedelta(seconds=1)

    assert run() == 1
    assert len(provider.calls) == calls + 1
    assert _row(store)["status"] == "ready"


@pytest.mark.parametrize("fallback", ["timeout", "open-route", "spend-stop"])
def test_06_mixed_chain_does_not_park(parts, add_node, maintenance, provider, fallback):
    store, _, config = parts
    run, breaker, guard = maintenance
    config.summary_model = "main"
    config.summary_fallback_models = ("backup",)
    if fallback == "open-route":
        for _ in range(breaker.failure_threshold):
            breaker.record_failure(ROLLUP_KEY + "backup")
    elif fallback == "spend-stop":
        guard.max_calls = 1
    provider.answer = lambda _prompt, _max, model: SIZE_REFUSAL if model == "main" else TimeoutError("timed out")
    add_node()

    assert run() == 1
    assert _row(store)["status"] == "stale"
    assert _row(store)["error"] == LEVEL3_REASON
    assert _raw_row(store)["source_fingerprint"] == "catchup:"
    assert breaker.allows(ROLLUP_KEY + "main")
    assert ROLLUP_KEY + "main" not in breaker._failures
    expected_models = {
        "timeout": ["main", "backup", "main", "backup"],
        "open-route": ["main", "main"],
        "spend-stop": ["main"],
    }
    assert [model for _, _, model in provider.calls] == expected_models[fallback]


def test_07_operator_rebuild_attempts_parked_row(parts, add_node, maintenance, provider):
    store, dag, config = parts
    run, breaker, guard = maintenance
    add_node()
    assert run() == 1
    _assert_parked(_row(store))
    released = []
    engine = SimpleNamespace(
        _config=config, _dag=dag, current_session_id=SCOPE,
        _summary_circuit_breaker=breaker, _rollup_spend_guard=guard,
        try_acquire_rollup_operator_lease=lambda scope: (str(dag.db_path), scope),
        release_rollup_operator_lease=released.append,
    )

    output = _rollups_rebuild_text(["day", DAY.isoformat()], engine)

    assert len(provider.calls) == 4
    assert "deferred" in output.lower() and PARK_REASON in output
    assert "superseded" not in output.lower()
    assert released == [(str(dag.db_path), SCOPE)]
    _assert_parked(_row(store))


def test_08_week_waits_for_parked_day(parts, add_node, clock, maintenance, provider):
    store, dag, config = parts
    run, breaker, guard = maintenance
    add_node()
    assert run() == 1
    _assert_parked(_row(store))

    def week():
        return build_week(store, dag, config, SCOPE, MONDAY, circuit_breaker=breaker, spend_guard=guard)

    assert week() is None
    assert len(provider.calls) == 2
    row = _row(store, MONDAY, "week")
    assert row["status"] == "stale"
    assert "1 daily rollup(s) not ready" in row["error"]

    provider.answer = lambda *_: ACCEPTED
    add_node(summary="New leaf " + SOURCE)
    clock.current += HOUR
    assert run() == 1
    assert week()["status"] == "ready"
    assert len(provider.calls) == 4


def test_09_week_parks_and_retries_after_daily_publish(parts, add_node, clock, maintenance, provider):
    store, dag, config = parts
    run, breaker, guard = maintenance
    add_node()
    provider.answer = lambda *_: ACCEPTED
    assert run() == 1

    def automatic_week():
        return build_week(
            store, dag, config, SCOPE, MONDAY, circuit_breaker=breaker, spend_guard=guard,
            attempt_cutoff=(clock.current - HOUR).isoformat(),
        )

    provider.answer = lambda *_: SIZE_REFUSAL
    assert automatic_week() is None
    _assert_parked(_row(store, MONDAY, "week"))
    assert len(provider.calls) == 3
    clock.current += HOUR
    assert automatic_week() is None
    assert len(provider.calls) == 3
    _assert_parked(_row(store, MONDAY, "week"))

    provider.answer = lambda *_: ACCEPTED
    added = add_node(summary="Republished day " + SOURCE)
    assert run() == 1
    clock.current += HOUR
    rollup = automatic_week()
    assert rollup["status"] == "ready"
    assert added in rollup["source_node_ids"]
    assert "Republished day" in provider.calls[-1][0]
    assert len(provider.calls) == 5


@pytest.mark.parametrize("setting, value", [("summary_model", "new-main"), ("summary_fallback_models", ("backup",))])
def test_10_model_chain_change_releases_park(parts, add_node, clock, maintenance, provider, setting, value):
    store, _, config = parts
    run, _, _ = maintenance
    add_node()
    assert run() == 1
    _assert_parked(_row(store))
    setattr(config, setting, value)
    provider.answer = lambda *_: ACCEPTED
    clock.current += HOUR
    assert run() == 1
    assert len(provider.calls) == 3
    assert _row(store)["status"] == "ready"


def test_11_live_circuit_unchanged(parts, add_node, maintenance, provider):
    store, _, config = parts
    run, breaker, _ = maintenance
    config.summary_fallback_models = ("backup",)
    breaker.record_failure("")
    breaker.record_hang("backup")
    failures = dict(breaker._failures)
    opened = dict(breaker._open_until)
    state = {key: dict(value) for key, value in breaker._route_state.items()}
    add_node()

    assert run() == 1
    _assert_parked(_row(store))
    assert len(provider.calls) == 4
    assert breaker._failures == failures
    assert breaker._open_until == opened
    assert breaker._route_state == state
    assert breaker.allows("")
    assert not breaker.allows("backup")


def test_quota_like_context_refusal_keeps_hourly_retry(parts, add_node, clock, maintenance, provider):
    store, _, _ = parts
    run, breaker, _ = maintenance
    breaker.record_failure("")
    failures = dict(breaker._failures)
    provider.answer = lambda *_: RuntimeError(
        "Error code: 402 - monthly token limit reached for your plan; check billing"
    )
    add_node()

    for call_count in (2, 4):
        assert run() == 1
        assert len(provider.calls) == call_count
        row = _row(store)
        assert row["status"] == "stale"
        assert row["error"] == LEVEL3_REASON
        assert row["source_fingerprint"] is None
        assert breaker._failures == failures
        assert breaker._rejections == {}
        assert breaker.allows("")
        assert breaker.allows(ROLLUP_KEY)
        clock.current += HOUR


@pytest.mark.parametrize("setting, value", [
    ("rollup_daily_max_tokens", 40),
    ("custom_instructions", "Keep key decisions."),
])
def test_summary_settings_change_releases_park(parts, add_node, clock, maintenance, provider, setting, value):
    store, _, config = parts
    run, _, _ = maintenance
    add_node()
    assert run() == 1
    _assert_parked(_row(store))

    setattr(config, setting, value)
    provider.answer = lambda *_: ACCEPTED
    clock.current += HOUR
    assert run() == 1
    assert len(provider.calls) == 3
    assert _row(store)["status"] == "ready"


@pytest.mark.parametrize(
    "answer, kind, failures, rejections",
    [
        (SIZE_REFUSAL, "FAILURE", 2, 0),
        (RuntimeError("HTTP 503 unavailable"), "FAILURE", 2, 0),
        ("", "REJECTION", 0, 2),
    ],
)
def test_12_outcome_seam_is_optional(provider, answer, kind, failures, rejections):
    provider.answer = lambda *_: answer
    results = []
    outcomes = []
    for opts in ({}, {"attempt_outcomes": outcomes}):
        breaker = SummaryCircuitBreaker()
        guard = SummarySpendGuard()
        provider.calls.clear()
        results.append(escalation.summarize_with_escalation(
            SOURCE, count_tokens(SOURCE), 12, model="main", circuit_breaker=breaker, spend_guard=guard, **opts,
        ))
        assert results[-1][1] == 3
        assert [(size, model) for _, size, model in provider.calls] == [(24, "main"), (12, "main")]
        assert breaker._failures.get("main", 0) == failures
        assert breaker._rejections.get("main", 0) == rejections
        assert breaker.allows("main") == (failures == 0)
        assert guard.remaining() == guard.max_calls - 2
    assert results[0] == results[1]
    assert outcomes == [(1, "main", kind), (2, "main", kind)]


def test_level_two_acceptance_after_size_refusal(parts, add_node, maintenance, provider):
    store, _, _ = parts
    run, breaker, _ = maintenance
    add_node()
    provider.answer = lambda _prompt, limit, _model: SIZE_REFUSAL if limit > 12 else ACCEPTED
    assert run() == 1
    assert [limit for _, limit, _ in provider.calls] == [24, 12]
    assert _row(store)["summary"] == ACCEPTED
    assert _row(store)["status"] == "ready"
    assert breaker._failures == {}


def _open_main_rollup_circuit(config, breaker):
    config.summary_model = "main"
    config.summary_fallback_models = ("backup",)
    main_key = ROLLUP_KEY + "main"
    for _ in range(breaker.failure_threshold):
        breaker.record_failure(main_key)
    assert not breaker.allows(main_key)
    return main_key


def test_skipped_level_one_route_defers_until_both_levels_refuse(parts, add_node, clock, maintenance, provider):
    store, _, config = parts
    run, breaker, _ = maintenance
    main_key = _open_main_rollup_circuit(config, breaker)
    add_node()

    def refuse_after_closing_main(_prompt, _max_tokens, model):
        assert model == "backup"
        breaker.record_success(main_key)
        provider.answer = lambda *_: SIZE_REFUSAL
        return SIZE_REFUSAL

    provider.answer = refuse_after_closing_main
    assert run() == 1
    assert [(limit, model) for _, limit, model in provider.calls] == [
        (24, "backup"), (12, "main"), (12, "backup"),
    ]
    row = _row(store)
    assert row["status"] == "stale"
    assert row["error"] == LEVEL3_REASON
    assert row["source_fingerprint"] is None

    clock.current += HOUR
    assert run() == 1
    assert [(limit, model) for _, limit, model in provider.calls[3:]] == [
        (24, "main"), (24, "backup"), (12, "main"), (12, "backup"),
    ]
    _assert_parked(_row(store))


def test_skipped_level_one_route_can_fit_after_cooldown(parts, add_node, clock, maintenance, provider):
    store, _, config = parts
    run, breaker, _ = maintenance
    main_key = _open_main_rollup_circuit(config, breaker)
    config.l2_budget_ratio = 1.5
    add_node()
    windows = {"main": 0, "backup": 0}
    request_sizes = []

    def fit_window(prompt, max_tokens, model):
        policy, _, source = prompt.partition(escalation._SUMMARY_CONTENT_SEPARATOR)
        # Use the same nonce for each request so framing adds a stable token cost.
        messages = escalation._frame_summary_request(policy, source, "ab" * escalation._SUMMARY_NONCE_BYTES)
        total = count_messages_tokens(messages) + max_tokens
        if not request_sizes:
            assert model == "backup"
            # The skipped main request has the same prompt and limit as backup's L1.
            windows["main"] = total
            breaker.record_success(main_key)
        request_sizes.append(total)
        return SIZE_REFUSAL if total > windows[model] else ACCEPTED

    provider.answer = fit_window
    assert run() == 1
    assert [(limit, model) for _, limit, model in provider.calls] == [
        (24, "backup"), (36, "main"), (36, "backup"),
    ]
    assert request_sizes[0] == windows["main"] < request_sizes[1]
    row = _row(store)
    assert row["status"] == "stale"
    assert row["error"] == LEVEL3_REASON
    assert row["source_fingerprint"] is None

    clock.current += HOUR
    assert run() == 1
    assert [(limit, model) for _, limit, model in provider.calls[3:]] == [(24, "main")]
    assert request_sizes[3] == windows["main"]
    row = _row(store)
    assert row["status"] == "ready"
    assert row["summary"] == ACCEPTED


@pytest.mark.parametrize("level_one_models, expected", [
    pytest.param(("main", "backup"), rollup_builder.RollupContextLengthRefused, id="both-levels"),
    pytest.param((), rollup_builder.RollupLevel3NotStored, id="level-two-only"),
    pytest.param(("backup",), rollup_builder.RollupLevel3NotStored, id="main-missing-at-level-one"),
])
def test_parking_gate_requires_all_routes_at_both_levels(parts, level_one_models, expected):
    _, _, config = parts
    config.summary_model = "main"
    config.summary_fallback_models = ("backup",)

    def refuse(_text, *, attempt_outcomes, route_key_prefix, **_kwargs):
        for level, models in ((1, level_one_models), (2, ("main", "backup"))):
            attempt_outcomes.extend((level, route_key_prefix + model, "CONTEXT_LENGTH") for model in models)
        return ACCEPTED, 3

    with pytest.raises(expected) as raised:
        rollup_builder._summarize_capped(
            SOURCE, target_tokens=12, max_tokens=20, config=config, summarizer=refuse,
            circuit_breaker=None, spend_guard=None,
        )
    assert type(raised.value) is expected
