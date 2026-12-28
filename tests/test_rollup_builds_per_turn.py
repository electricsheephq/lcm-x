import importlib
import sys
from contextlib import contextmanager
from datetime import timedelta
from threading import Event
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from hermes_lcm import rollup_builder, store
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryNode
from hermes_lcm.engine import LCMEngine
from hermes_lcm.rollup_store import RollupStore
from tests.harness import engine_context, pin_char_counter
from tests.test_issue_622_slow_load import _Ctx, _Manager, _install_host, _load_plugin

# These tests cover the older builder, which stores that already had rollups keep.
pytestmark = pytest.mark.usefixtures("older_rollup_store")


_SESSION = "rollup-turns"
_WINDOW = 32_768
_PLUGIN_ALIAS = "hermes_lcm_rollup_turn_test"


@pytest.fixture(autouse=True)
def clear_turn_allowances():
    def clear():
        for builder in (rollup_builder, sys.modules.get(f"{_PLUGIN_ALIAS}.rollup_builder")):
            lock = getattr(builder, "_TURN_ALLOWANCE_LOCK", None)
            if lock is not None:
                with lock:
                    builder._TURN_ALLOWANCES.clear()

    clear()
    yield
    clear()


def _add_leaf(engine, monkeypatch, when, content, *, store_module):
    timestamp = when.timestamp()
    with monkeypatch.context() as patch:
        patch.setattr(store_module, "time", SimpleNamespace(time=lambda: timestamp, perf_counter=perf_counter))
        source_id = engine._store.append(_SESSION, {"role": "user", "content": content})
    engine._dag.add_node(SummaryNode(
        session_id=_SESSION, depth=0, summary=content, token_count=4,
        source_token_count=8, source_ids=[source_id], source_type="messages",
        created_at=timestamp, earliest_at=timestamp, latest_at=timestamp,
    ))


def _days(engine):
    return dict(engine._dag.connection.execute(
        "SELECT period_start, status FROM lcm_rollups WHERE scope=? AND period_kind='day'",
        (_SESSION,),
    ))


@contextmanager
def _rollups(engine, store_cls=RollupStore):
    rollups = store_cls(engine._dag.db_path)
    try:
        yield rollups
    finally:
        rollups.close()


def _stale_retry(rollups, now, day):
    with rollups.connection:
        rollups.connection.execute(
            "UPDATE lcm_rollups SET built_at=?, source_fingerprint='catchup:' "
            "WHERE scope=? AND period_kind='day' AND period_start=?",
            ((now - timedelta(minutes=5)).isoformat(), _SESSION, day),
        )


@pytest.fixture
def turn_path(tmp_path, monkeypatch, rollup_clock):
    _install_host(monkeypatch, tmp_path)
    monkeypatch.setenv("LCM_EMBEDDINGS_ENABLED", "0")
    plugin = _load_plugin(_PLUGIN_ALIAS)
    ctx = _Ctx(_Manager())
    plugin.register(ctx)
    engine = ctx.offered

    def module(name):
        return importlib.import_module(f"{plugin.__name__}.{name}")

    builder = module("rollup_builder")
    monkeypatch.setattr(builder, "datetime", rollup_builder.datetime)
    monkeypatch.setattr(module("rollup_store"), "datetime", rollup_builder.datetime)
    monkeypatch.setattr(module("recent"), "datetime", rollup_builder.datetime)
    monkeypatch.setattr(builder, "monotonic", lambda: 0.0)
    monkeypatch.setattr(module("tokens"), "_get_encoder", lambda: None)
    calls = []

    def summarize(text, **_kwargs):
        calls.append(text)
        return "day rollup", 1

    monkeypatch.setattr(builder, "summarize_with_escalation", summarize)
    # Assigning the attribute also lets the identical turn drive the pre-feature base.
    engine._config.rollup_builds_per_turn = 1
    engine.on_session_start(_SESSION, platform="telegram", conversation_id=_SESSION, context_length=_WINDOW)
    assert engine.drain_rollup_maintenance(10)
    hook = ctx.hooks["post_llm_call"][0]
    history = []

    def end_turn(**kwargs):
        history.extend([
            {"role": "user", "content": f"Turn {len(history) // 2 + 1}"},
            {"role": "assistant", "content": "Answer"},
        ])
        hook(
            session_id=_SESSION, conversation_id=_SESSION, platform="telegram",
            context_compressor=engine, conversation_history=history, **kwargs,
        )

    try:
        yield engine, module, end_turn, calls
    finally:
        assert engine.drain_rollup_maintenance(10)
        engine.shutdown()


def test_turn_end_builds_one_day_per_turn(turn_path, monkeypatch, rollup_clock):
    engine, module, end_turn, calls = turn_path
    for offset in (4, 3, 2):  # Monday through Wednesday of the clock's still-open week and month.
        _add_leaf(
            engine, monkeypatch, rollup_clock[0] - timedelta(days=offset),
            f"Leaf {offset}", store_module=module("store"),
        )
    for turn in range(1, 4):
        end_turn()
        assert engine.drain_rollup_maintenance(10)
        assert len(calls) == turn
        assert list(_days(engine).values()).count("ready") == turn
    assert len(_days(engine)) == 3


def test_turn_end_retries_a_restaled_day_inside_cooldown_once(turn_path, monkeypatch, rollup_clock):
    engine, module, end_turn, calls = turn_path
    now = rollup_clock[0]
    when = now - timedelta(days=2)
    day = when.date().isoformat()
    _add_leaf(engine, monkeypatch, when, "Restaled leaf", store_module=module("store"))
    with _rollups(engine, module("rollup_store").RollupStore) as rollups:
        rollups.drain_invalidations()
        _stale_retry(rollups, now, day)

    end_turn()
    assert engine.drain_rollup_maintenance(10)
    assert _days(engine)[day] == "ready"
    assert len(calls) == 1
    end_turn()
    assert engine.drain_rollup_maintenance(10)
    assert len(calls) == 1


@pytest.fixture
def session(tmp_path, monkeypatch, rollup_clock):
    pin_char_counter(monkeypatch)
    monkeypatch.setattr(rollup_builder, "monotonic", lambda: 0.0)
    with engine_context(
        tmp_path, window=_WINDOW, session_id=_SESSION, conversation_id=_SESSION,
        embeddings_enabled=False,
    ) as engine:
        assert engine.drain_rollup_maintenance(10)
        engine._config.rollup_builds_per_turn = 1
        yield engine
        assert engine.drain_rollup_maintenance(10)


def _observe_passes(engine_module, monkeypatch):
    run = engine_module.run_rollup_maintenance
    passes = []

    def observe(dag, config, scope, **kwargs):
        result = run(dag, config, scope, **kwargs)
        passes.append((config.rollup_builds_per_turn, kwargs["after_compaction"], result))
        return result

    monkeypatch.setattr(engine_module, "run_rollup_maintenance", observe)
    return passes


@pytest.mark.parametrize("value", [0, -3])
def test_nonpositive_turn_request_has_no_queries_locks_or_queue(session, monkeypatch, value):
    from hermes_lcm import maintenance_scheduler

    session._config.rollup_builds_per_turn = value
    dag_connection = session._dag.connection
    store_connection = session._store.connection
    queries = []
    dag_connection.set_trace_callback(queries.append)
    store_connection.set_trace_callback(queries.append)
    lock = MagicMock(wraps=session._storage_lock)
    allowance_lock = MagicMock(wraps=rollup_builder._TURN_ALLOWANCE_LOCK)
    queue = Mock()
    scheduler = maintenance_scheduler._ROLLUP_MAINTENANCE_SCHEDULER
    try:
        with monkeypatch.context() as patch:
            patch.setattr(session, "_storage_lock", lock)
            patch.setattr(rollup_builder, "_TURN_ALLOWANCE_LOCK", allowance_lock)
            patch.setattr(scheduler, "schedule", queue)
            session._schedule_rollups_after_turn()
            assert queries == []
            assert lock.mock_calls == allowance_lock.mock_calls == queue.mock_calls == []
            assert rollup_builder._TURN_ALLOWANCES == {}

            session._config.rollup_builds_per_turn = 1
            session._schedule_rollups_after_turn()
            allowance_lock.__enter__.assert_called_once()
            queue.assert_called_once()
    finally:
        dag_connection.set_trace_callback(None)
        store_connection.set_trace_callback(None)


@pytest.mark.parametrize("value", [0, -3])
def test_nonpositive_pass_preserves_base_candidate_queries(tmp_path, monkeypatch, rollup_clock, value):
    from hermes_lcm.dag import SummaryDAG

    monkeypatch.setattr(rollup_builder, "monotonic", lambda: 0.0)
    registry = MagicMock()
    monkeypatch.setattr(rollup_builder, "_TURN_ALLOWANCES", registry, raising=False)
    dag = SummaryDAG(tmp_path / "rollup.db")
    queries = []
    connection = dag.connection
    connection.set_trace_callback(queries.append)
    config = LCMConfig()
    config.rollup_builds_per_turn = value
    try:
        assert rollup_builder.run_rollup_maintenance(dag, config, _SESSION) == 0
    finally:
        connection.set_trace_callback(None)
        dag.close()
    assert not registry.mock_calls
    # These are the four reads made on the base's DAG connection in a plain pass.
    pending = ("'rollup-turns'", "'2026-07-17'", "'2026-07-17T11:00:00+00:00'", "64")
    failed = (pending[0], "'2026-07-17T11:59:30+00:00'", *pending[1:])
    assert [query.strip() for query in queries] == [
        query.replace("?", "{}").format(*params).strip()
        for query, params in (
            (rollup_builder._PENDING_ROLLUPS_SQL, pending),
            (rollup_builder._PENDING_AGGREGATES_SQL, pending),
            (rollup_builder._FAILED_ROLLUPS_SQL, failed),
            (rollup_builder._FAILED_AGGREGATES_SQL, failed),
        )
    ]


def test_pass_with_legacy_config_builds_without_accessing_the_allowance_registry(
    session, monkeypatch, rollup_clock,
):
    when = rollup_clock[0] - timedelta(days=2)
    _add_leaf(session, monkeypatch, when, "Legacy config leaf", store_module=store)
    settings = vars(session._config).copy()
    settings.pop("rollup_builds_per_turn")
    config = SimpleNamespace(**settings)
    registry = MagicMock()
    lock = MagicMock()
    model = Mock(return_value=("rollup", 1))
    monkeypatch.setattr(rollup_builder, "_TURN_ALLOWANCES", registry, raising=False)
    monkeypatch.setattr(rollup_builder, "_TURN_ALLOWANCE_LOCK", lock, raising=False)
    monkeypatch.setattr(rollup_builder, "summarize_with_escalation", model)

    assert rollup_builder.run_rollup_maintenance(session._dag, config, _SESSION) == 1
    assert _days(session)[when.date().isoformat()] == "ready"
    model.assert_called_once()
    assert registry.mock_calls == lock.mock_calls == []


@pytest.mark.parametrize(
    "interrupted,bypassed,allowance",
    [(True, False, 1), (False, True, 1), (False, False, 0), (False, False, -3)],
    ids=["interrupted", "bypassed", "default-off", "negative"],
)
def test_ineligible_turns_request_nothing(turn_path, monkeypatch, interrupted, bypassed, allowance):
    engine, module, end_turn, calls = turn_path
    engine._config.rollup_builds_per_turn = allowance
    monkeypatch.setattr(engine, "_session_stateless", bypassed)
    queue = Mock()
    monkeypatch.setattr(engine, "_schedule_rollup_maintenance", queue)
    end_turn(interrupted=interrupted)
    queue.assert_not_called()
    assert not module("rollup_builder")._TURN_ALLOWANCES
    assert not calls


@pytest.mark.parametrize("gate", ["disabled", "unbound", "memory"])
def test_turn_request_requires_an_enabled_file_backed_binding(tmp_path, monkeypatch, gate):
    config = LCMConfig(
        database_path=":memory:" if gate == "memory" else str(tmp_path / "rollup.db"),
        temporal_rollups_enabled=gate != "disabled",
        embeddings_enabled=False,
    )
    config.rollup_builds_per_turn = 1
    engine = LCMEngine(config=config, hermes_home=str(tmp_path))
    try:
        if gate != "unbound":
            engine.on_session_start(_SESSION, conversation_id=_SESSION, context_length=_WINDOW)
        queue = Mock()
        setter = Mock()
        monkeypatch.setattr(engine, "_schedule_rollup_maintenance", queue)
        monkeypatch.setattr(rollup_builder, "_set_turn_allowance", setter)
        engine._schedule_rollups_after_turn()
        setter.assert_not_called()
        queue.assert_not_called()
    finally:
        engine.shutdown()


def test_two_turn_ends_replace_allowance_when_threshold_is_zero(turn_path):
    engine, module, end_turn, _ = turn_path
    builder = module("rollup_builder")
    key = engine._rollup_maintenance_key(_SESSION)
    engine._config.rollup_builds_per_turn = 2
    engine.threshold_tokens = 0
    engine.last_prompt_tokens = _WINDOW
    scheduler = module("maintenance_scheduler")._ROLLUP_MAINTENANCE_SCHEDULER
    with scheduler._condition:
        end_turn()
        end_turn()
        assert builder._remaining_turn_allowance(key) == 2
        assert [queued_key for queued_key, _ in scheduler._jobs] == [key]
    assert engine.drain_rollup_maintenance(10)


@pytest.mark.parametrize(
    "threshold,window,prompt_tokens,expected_allowance",
    [
        pytest.param(10_000, 20_000, 9_999, 1, id="below-threshold"),
        pytest.param(10_000, 20_000, 10_000, 0, id="at-threshold"),
        pytest.param(10_000, 20_000, 10_001, 0, id="above-threshold"),
        pytest.param(0, 20_000, 9_999, 1, id="compaction-disabled"),
        pytest.param(10_000, 0, 9_999, 1, id="zero-window-below-threshold"),
        pytest.param(10_000, 0, 10_000, 0, id="zero-window-at-threshold"),
        pytest.param(10_000, None, 9_999, 1, id="unknown-window-below-threshold"),
        pytest.param(10_000, None, 10_000, 0, id="unknown-window-at-threshold"),
        pytest.param(2_000, 20_000, 0, 1, id="missing-provider-usage"),
        pytest.param(100_000, 1_000_000, 99_999, 1, id="large-window-below-threshold"),
        pytest.param(100_000, 1_000_000, 100_000, 0, id="large-window-at-threshold"),
        pytest.param(750_000, 1_000_000, 675_000, 1, id="post-compaction-at-90-percent"),
    ],
)
def test_turn_request_yields_at_compaction_threshold(
    session, monkeypatch, threshold, window, prompt_tokens, expected_allowance,
):
    session.threshold_tokens = threshold
    session.context_length = window
    session.last_prompt_tokens = prompt_tokens
    key = session._rollup_maintenance_key(_SESSION)
    rollup_builder._set_turn_allowance(key, 2)
    schedule = Mock()
    monkeypatch.setattr(session, "_schedule_rollup_maintenance", schedule)

    session._schedule_rollups_after_turn()

    assert rollup_builder._remaining_turn_allowance(key) == expected_allowance
    if expected_allowance:
        schedule.assert_called_once_with(_SESSION)
    else:
        schedule.assert_not_called()


def test_turn_end_uses_last_reported_prompt_size(turn_path, monkeypatch):
    engine, module, end_turn, _ = turn_path
    builder = module("rollup_builder")
    key = engine._rollup_maintenance_key(_SESSION)
    engine.threshold_tokens = 10_000
    threshold_usage = {"prompt_tokens": 10_000}
    schedule = Mock()
    monkeypatch.setattr(engine, "_schedule_rollup_maintenance", schedule)

    engine.update_from_response(threshold_usage)
    engine.update_from_response({})
    end_turn()

    assert builder._remaining_turn_allowance(key) == 1
    schedule.assert_called_once_with(_SESSION)
    schedule.reset_mock()

    engine.update_from_response({})
    engine.update_from_response(threshold_usage)
    end_turn()

    assert key not in builder._TURN_ALLOWANCES
    schedule.assert_not_called()


def test_no_candidate_turn_pass_skips_frontier_and_model(turn_path, monkeypatch):
    engine, module, end_turn, calls = turn_path
    frontier = Mock()
    monkeypatch.setattr(module("rollup_builder"), "_scope_frontier", frontier)
    passes = _observe_passes(module("engine"), monkeypatch)
    end_turn()
    assert engine.drain_rollup_maintenance(10)
    assert passes == [(1, False, 0)]
    frontier.assert_not_called()
    assert calls == []


def test_exhausted_allowance_blocks_compaction_bind_and_recent_builds(turn_path, monkeypatch, rollup_clock):
    engine, module, end_turn, calls = turn_path
    builder = module("rollup_builder")
    key = engine._rollup_maintenance_key(_SESSION)
    passes = _observe_passes(module("engine"), monkeypatch)
    now = rollup_clock[0]
    _add_leaf(engine, monkeypatch, now - timedelta(days=4), "First leaf", store_module=module("store"))
    end_turn()
    assert engine.drain_rollup_maintenance(10)
    assert passes == [(1, False, 1)]
    assert builder._remaining_turn_allowance(key) == 0

    def candidate_states():
        return {
            start: (built_at, generation, error)
            for start, built_at, generation, error in engine._dag.connection.execute(
                "SELECT period_start, built_at, generation, error FROM lcm_rollups "
                "WHERE scope=? AND period_kind='day' AND status='stale'",
                (_SESSION,),
            )
        }

    existing = now - timedelta(days=2)
    _add_leaf(engine, monkeypatch, existing, "Existing stale leaf", store_module=module("store"))
    with _rollups(engine, module("rollup_store").RollupStore) as rollups:
        rollups.drain_invalidations()
    expected_states = candidate_states()
    assert existing.date().isoformat() in expected_states

    when = now - timedelta(days=3)
    day = when.date().isoformat()
    _add_leaf(engine, monkeypatch, when, "Pending leaf", store_module=module("store"))
    expected_states[day] = (None, 0, None)  # The outbox and recent seeding both insert a fresh row.
    engine._schedule_rollup_maintenance(_SESSION, after_compaction=True)
    assert engine.drain_rollup_maintenance(10)
    assert _days(engine)[day] == "stale"  # The pass drained the outbox.
    assert candidate_states() == expected_states

    engine.on_session_start(_SESSION, platform="telegram", conversation_id=_SESSION, context_length=_WINDOW)
    assert engine.drain_rollup_maintenance(10)
    assert _days(engine)[day] == "stale"
    assert candidate_states() == expected_states

    with _rollups(engine, module("rollup_store").RollupStore) as rollups, rollups.connection:
        rollups.connection.execute(
            "DELETE FROM lcm_rollups WHERE scope=? AND period_kind='day' AND period_start=?",
            (_SESSION, day),
        )
    assert day not in _days(engine)
    engine.handle_tool_call("lcm_recent", {"period": f"date:{day}"})
    assert engine.drain_rollup_maintenance(10)
    assert _days(engine)[day] == "stale"  # The recent request durably seeded the row.
    assert candidate_states() == expected_states
    assert passes == [(1, False, 1), (1, True, 0), (1, False, 0), (1, False, 0)]
    assert len(calls) == 1


def test_operator_rebuild_ignores_turn_allowance(session, monkeypatch, rollup_clock):
    from hermes_lcm.command import handle_lcm_command

    when = rollup_clock[0] - timedelta(days=2)
    day = when.date().isoformat()
    _add_leaf(session, monkeypatch, when, "Operator leaf", store_module=store)
    model = Mock(return_value=("rebuilt", 1))
    monkeypatch.setattr(rollup_builder, "summarize_with_escalation", model)
    key = session._rollup_maintenance_key(_SESSION)
    assert rollup_builder._remaining_turn_allowance(key) == 0
    handle_lcm_command(f"rollups rebuild day {day}", session)
    assert _days(session)[day] == "ready"
    model.assert_called_once()
    assert rollup_builder._remaining_turn_allowance(key) == 0


def test_registry_evicts_oldest_and_next_turn_restores_it(turn_path, monkeypatch, rollup_clock):
    engine, module, end_turn, calls = turn_path
    builder = module("rollup_builder")
    key = engine._rollup_maintenance_key(_SESSION)
    when = rollup_clock[0] - timedelta(days=2)
    day = when.date().isoformat()
    _add_leaf(engine, monkeypatch, when, "Waiting leaf", store_module=module("store"))
    scheduler = module("maintenance_scheduler")._ROLLUP_MAINTENANCE_SCHEDULER
    with scheduler._condition:
        end_turn()
        assert builder._remaining_turn_allowance(key) == 1
        for index in range(256):
            builder._set_turn_allowance((key[0], f"other-{index}"), 1)
            assert len(builder._TURN_ALLOWANCES) <= 256
        assert len(builder._TURN_ALLOWANCES) == 256
        assert builder._remaining_turn_allowance(key) == 0
        assert builder._remaining_turn_allowance((key[0], "other-0")) == 1
    assert engine.drain_rollup_maintenance(10)
    assert _days(engine)[day] == "stale"
    assert calls == []
    end_turn()
    assert engine.drain_rollup_maintenance(10)
    assert _days(engine)[day] == "ready"
    assert len(calls) == 1


def test_threshold_withdrawal_defers_admitted_build_before_its_first_call(session, monkeypatch, rollup_clock, caplog):
    session.threshold_tokens = 10_000
    when = rollup_clock[0] - timedelta(days=2)
    day = when.date().isoformat()
    _add_leaf(session, monkeypatch, when, "Admitted leaf", store_module=store)
    key = session._rollup_maintenance_key(_SESSION)
    rollup_builder._set_turn_allowance(key, 1)
    schedule = Mock()
    monkeypatch.setattr(session, "_schedule_rollup_maintenance", schedule)
    build_day = rollup_builder.build_day

    def withdraw(*args, **kwargs):
        session.last_prompt_tokens = 10_000
        session._schedule_rollups_after_turn()
        return build_day(*args, **kwargs)

    model = Mock()
    monkeypatch.setattr(rollup_builder, "build_day", withdraw)
    monkeypatch.setattr(rollup_builder, "summarize_with_escalation", model)
    usage = []
    with caplog.at_level("INFO", logger=rollup_builder.__name__):
        assert rollup_builder.run_rollup_maintenance(session._dag, session._config, _SESSION, usage=usage) == 0
    schedule.assert_not_called()
    model.assert_not_called()
    assert key not in rollup_builder._TURN_ALLOWANCES
    with _rollups(session) as rollups:
        row = rollups.get_rollup("day", day, _SESSION)
    assert row["status"] == "stale"
    assert "turn allowance withdrawn" in row["error"]
    assert not usage
    assert not any(record.message.startswith("LCM rollup build:") for record in caplog.records)


def test_threshold_withdrawal_during_model_call_keeps_that_build_and_stops_the_pass(
    turn_path, monkeypatch, rollup_clock,
):
    engine, module, end_turn, calls = turn_path
    engine.threshold_tokens = 10_000
    builder = module("rollup_builder")
    key = engine._rollup_maintenance_key(_SESSION)
    engine._config.rollup_builds_per_turn = 2
    passes = _observe_passes(module("engine"), monkeypatch)
    for offset in (3, 2):
        _add_leaf(
            engine, monkeypatch, rollup_clock[0] - timedelta(days=offset),
            f"Leaf {offset}", store_module=module("store"),
        )
    started, finish = Event(), Event()
    summarize = builder.summarize_with_escalation

    def hold_first_call(*args, **kwargs):
        if not calls:
            started.set()
            assert finish.wait(10)
        return summarize(*args, **kwargs)

    monkeypatch.setattr(builder, "summarize_with_escalation", hold_first_call)
    end_turn()
    try:
        assert started.wait(10)
        assert builder._remaining_turn_allowance(key) == 1
        engine.last_prompt_tokens = 10_000
        end_turn()
        assert key not in builder._TURN_ALLOWANCES
    finally:
        finish.set()
    assert engine.drain_rollup_maintenance(10)
    assert passes == [(2, False, 1)]
    assert sorted(_days(engine).values()) == ["ready", "stale"]
    engine.last_prompt_tokens = 9_999
    end_turn()
    assert engine.drain_rollup_maintenance(10)
    assert passes == [(2, False, 1), (2, False, 1)]
    assert sorted(_days(engine).values()) == ["ready", "ready"]


@pytest.mark.parametrize("kind", ["restore", "repark", "no-source", "failed"])
def test_allowance_charges_only_if_the_builder_calls_the_summarizer(session, monkeypatch, rollup_clock, kind):
    now = rollup_clock[0]
    when = now - timedelta(days=2)
    day = when.date().isoformat()
    key = session._rollup_maintenance_key(_SESSION)
    model = Mock(return_value=("daily rollup fixture", 1))
    monkeypatch.setattr(rollup_builder, "summarize_with_escalation", model)

    def run():
        return rollup_builder.run_rollup_maintenance(session._dag, session._config, _SESSION)

    if kind == "no-source":
        with _rollups(session) as rollups:
            rollups.seed_missing([("day", day, _SESSION)])
    else:
        _add_leaf(session, monkeypatch, when, "Daily leaf", store_module=store)
    if kind in {"restore", "repark"}:
        if kind == "repark":
            model.side_effect = rollup_builder.RollupContextLengthRefused(8)
        rollup_builder._set_turn_allowance(key, 1)
        assert run() == 1
        assert rollup_builder._remaining_turn_allowance(key) == 0
        model.assert_called_once()
        model.reset_mock()
        rollup_clock[0] += timedelta(minutes=61)
        if kind == "restore":
            with _rollups(session) as rollups, rollups.connection:
                rollups.connection.execute(
                    "UPDATE lcm_rollups SET status='stale' WHERE scope=? AND period_kind='day' AND period_start=?",
                    (_SESSION, day),
                )
    elif kind == "failed":
        model.side_effect = RuntimeError("model fixture fails")

    rollup_builder._set_turn_allowance(key, 1)
    assert run() == (1 if kind == "failed" else 0)
    assert rollup_builder._remaining_turn_allowance(key) == (0 if kind == "failed" else 1)
    with _rollups(session) as rollups:
        row = rollups.get_rollup("day", day, _SESSION)
    if kind == "restore":
        assert row["status"] == "ready"
        assert row["summary"] == "daily rollup fixture"
    elif kind == "repark":
        assert row["status"] == "stale"
        assert row["source_fingerprint"].removeprefix("catchup:").startswith("parked:")
    elif kind == "no-source":
        assert row is None
    else:
        assert row["status"] == "failed"
        model.assert_called_once()
    if kind != "failed":
        model.assert_not_called()


def test_charge_uses_latest_turn_and_releases_lock_before_builder_and_model(
    session, monkeypatch, rollup_clock,
):
    _add_leaf(
        session, monkeypatch, rollup_clock[0] - timedelta(days=2),
        "Daily leaf with enough source text to require two rounds of summarization. " * 4,
        store_module=store,
    )
    key = session._rollup_maintenance_key(_SESSION)
    config = session._config
    config.rollup_daily_max_tokens = 3
    schedule = Mock()
    monkeypatch.setattr(session, "_schedule_rollup_maintenance", schedule)
    build_day = rollup_builder.build_day
    seen = []

    def grant(count):
        config.rollup_builds_per_turn = count
        session._schedule_rollups_after_turn()

    def assert_lock_free():
        assert rollup_builder._TURN_ALLOWANCE_LOCK.acquire(blocking=False)
        rollup_builder._TURN_ALLOWANCE_LOCK.release()

    def build(*args, **kwargs):
        assert_lock_free()
        grant(2)  # Replace the allowance after the pass admits the build.
        return build_day(*args, **kwargs)

    first_summary = "A shorter first summary."

    def summarize(text, **_kwargs):
        assert_lock_free()
        seen.append(rollup_builder._remaining_turn_allowance(key))
        if len(seen) == 1:
            summary_tokens = rollup_builder.count_tokens(first_summary)
            assert config.rollup_daily_max_tokens < summary_tokens < rollup_builder.count_tokens(text)
            grant(3)  # This is the next allowance, after the first summary charge.
            return first_summary, 1
        assert text == first_summary
        return "x", 1

    grant(1)
    monkeypatch.setattr(rollup_builder, "build_day", build)
    monkeypatch.setattr(rollup_builder, "summarize_with_escalation", summarize)
    assert rollup_builder.run_rollup_maintenance(session._dag, config, _SESSION) == 1
    assert seen == [1, 3]
    assert rollup_builder._remaining_turn_allowance(key) == 3


def test_newer_ordinary_day_gets_allowance_before_early_retry(turn_path, monkeypatch, rollup_clock):
    engine, module, end_turn, calls = turn_path
    now = rollup_clock[0]
    older, newer = (now - timedelta(days=offset) for offset in (3, 2))
    for when in (older, newer):
        _add_leaf(engine, monkeypatch, when, str(when.date()), store_module=module("store"))
    with _rollups(engine, module("rollup_store").RollupStore) as rollups:
        rollups.drain_invalidations()
        _stale_retry(rollups, now, older.date().isoformat())
    end_turn()
    assert engine.drain_rollup_maintenance(10)
    assert len(calls) == 1
    assert _days(engine) == {older.date().isoformat(): "stale", newer.date().isoformat(): "ready"}


def test_expired_pass_requests_no_followup_and_later_turn_builds(turn_path, monkeypatch, rollup_clock):
    engine, module, end_turn, calls = turn_path
    builder = module("rollup_builder")
    key = engine._rollup_maintenance_key(_SESSION)
    _add_leaf(
        engine, monkeypatch, rollup_clock[0] - timedelta(days=2),
        "Pending leaf", store_module=module("store"),
    )
    builder._set_turn_allowance(key, 1)
    elapsed = 0.0
    seed = builder._seed_closed_periods

    def expire(*args, **kwargs):
        nonlocal elapsed
        seed(*args, **kwargs)
        elapsed += engine._config.rollup_maintenance_budget_ms / 1000

    followup = Mock()
    with monkeypatch.context() as patch:
        patch.setattr(builder, "monotonic", lambda: elapsed)
        patch.setattr(builder, "_seed_closed_periods", expire)
        assert builder.run_rollup_maintenance(
            engine._dag, engine._config, _SESSION, after_compaction=True, on_catchup_remaining=followup,
        ) == 0
    followup.assert_not_called()
    assert not calls
    assert builder._remaining_turn_allowance(key) == 1
    end_turn()
    assert engine.drain_rollup_maintenance(10)
    assert len(calls) == 1


def test_coalesced_turn_request_keeps_first_queued_jobs_config(turn_path, monkeypatch, rollup_clock):
    engine, module, end_turn, calls = turn_path
    passes = _observe_passes(module("engine"), monkeypatch)
    for offset in (4, 3, 2):
        _add_leaf(
            engine, monkeypatch, rollup_clock[0] - timedelta(days=offset),
            f"Leaf {offset}", store_module=module("store"),
        )
    scheduler = module("maintenance_scheduler")._ROLLUP_MAINTENANCE_SCHEDULER
    with scheduler._condition:
        engine._config.rollup_builds_per_turn = 0
        engine._schedule_rollup_maintenance(_SESSION, after_compaction=True)
        engine._config.rollup_builds_per_turn = 1
        end_turn()
        # A follow-up, if requested, will also capture the original settings.
        engine._config.rollup_builds_per_turn = 0
    assert engine.drain_rollup_maintenance(10)
    key = engine._rollup_maintenance_key(_SESSION)
    assert passes == [(0, True, 2), (0, True, 1)]
    assert len(calls) == 3
    assert module("rollup_builder")._remaining_turn_allowance(key) == 1
