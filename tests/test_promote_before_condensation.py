"""Prepared leaf publication and foreground condensation with a synthetic route."""

import sqlite3
from copy import deepcopy
from itertools import zip_longest

import pytest

from hermes_lcm import compaction, host_uid_emit, leaf_prep
from hermes_lcm import engine as engine_module
from hermes_lcm.tokens import count_messages_tokens
from tests.test_787_slice1_background_leaf_prep import (
    SUMMARY,
    _emission_crossing,
    _engine,
    _frontier,
    _merged,
    _turn_end,
    _view,
)
from tests.test_787_slice1_background_leaf_prep import _isolated as _isolated
from tests.test_787_slice1_background_leaf_prep import provider as provider
from tests.test_host_uid_shadow import _state_db
from tests.test_issue_605_foreground_budget import _depth_0_nodes
from tests.test_issue_605_foreground_budget import clock as clock


@pytest.fixture
def sweep(tmp_path, monkeypatch, provider, clock, caplog):
    caplog.set_level("INFO")
    monkeypatch.setattr(clock, "_real", lambda: 1000.0)
    engines = []

    def create(*, leaves=3, **config):
        engine = _engine(tmp_path / str(len(engines)), condensation_fanin=2, survival_fit=False,
                         embeddings_enabled=False, summary_prefix_target_tokens=100,
                         background_leaf_prep_max_calls=leaves, **config)
        engines.append(engine)
        _depth_0_nodes(engine, 6)
        assert engine._summary_frontier_tokens() > engine._config.summary_prefix_target_tokens
        return engine

    yield create
    for engine in engines:
        engine.shutdown()


def _prepare(engine, view, count):
    _turn_end(engine, view, tokens_now=55_000)
    chain = leaf_prep.ready_chain(engine._store.db_path, "conv", _frontier(engine))
    assert len(chain) == count
    return chain


def _trace(monkeypatch, provider, clock, *, seconds):
    events = []
    walls = iter(seconds) if isinstance(seconds, tuple) else None
    mark_promoted = leaf_prep.promoted

    def promoted(db_path, conversation, leaf):
        mark_promoted(db_path, conversation, leaf)
        events.append("promote")

    def summarize(prompt):
        events.append("leaf" if "user turn" in prompt else "condense")
        clock.offset += next(walls) if walls is not None else seconds
        return SUMMARY

    monkeypatch.setattr(leaf_prep, "promoted", promoted)
    provider.result = summarize
    return events


def _seed_estimate(engine, seconds):
    for _ in range(8):
        engine._foreground_estimates.record_call(engine._primary_summary_route(), seconds)


def test_two_slow_condensations_leave_no_call_budget_but_three_leaves_publish(
    sweep, monkeypatch, provider, clock, caplog, _isolated,
):
    engine = sweep()
    view = _view(110)
    chain = _prepare(engine, view, 3)
    events = _trace(monkeypatch, provider, clock, seconds=(25, 40))
    _seed_estimate(engine, 25)
    samples_before = engine._foreground_estimates.calls.copy()

    result = engine.compress(view, current_tokens=55_000)

    assert _isolated.counters["promoted"] == 3
    assert _frontier(engine) == chain[-1].covered_end
    assert "LCM promoted 3 prepared leaves" in caplog.text
    assert events == ["promote", "promote", "promote", "condense", "condense"]
    assert clock.offset == 65
    route = engine._primary_summary_route()
    assert engine._foreground_estimates.calls == {**samples_before, route: [25] * 7 + [40]}
    assert result != view


def test_priority_promotes_before_condensation_without_a_system_row(sweep, monkeypatch, provider, clock, _isolated):
    engine = sweep()
    view = _view(110)[1:]
    chain = _prepare(engine, view, 3)
    events = _trace(monkeypatch, provider, clock, seconds=(25, 40))
    _seed_estimate(engine, 25)

    engine.compress(view, current_tokens=55_000)

    assert _isolated.counters["promoted"] == 3
    assert _frontier(engine) == chain[-1].covered_end
    assert events == ["promote", "promote", "promote", "condense", "condense"]


def test_no_ready_chain_keeps_base_calls_and_result(sweep, monkeypatch, provider, clock):
    view = _view(110)
    outputs = []
    for enabled in (True, False):
        clock.offset = 0
        engine = sweep(background_leaf_prep_enabled=enabled)
        engine.ingest(view)
        events = _trace(monkeypatch, provider, clock, seconds=(25, 40, 25))
        _seed_estimate(engine, 25)
        outputs.append(engine.compress(view, current_tokens=55_000))
        assert events == ["condense", "condense", "leaf"]
        assert engine._last_threshold_full_sweep["leaf_passes"] == 1
    assert outputs[0] == outputs[1] and len(outputs[0]) < len(view)


def test_step_deadline_prevents_the_next_promotion(sweep, monkeypatch, provider, clock, _isolated):
    engine = sweep()
    view = _view(110)
    chain = _prepare(engine, view, 3)
    events = _trace(monkeypatch, provider, clock, seconds=0)
    mark_promoted = leaf_prep.promoted

    def advance_after_publication(*args):
        mark_promoted(*args)
        # The second promotion starts beyond the 60 s call target. The third would exceed even the step deadline.
        clock.offset = 75 if events.count("promote") == 1 else 121

    monkeypatch.setattr(leaf_prep, "promoted", advance_after_publication)
    engine.compress(view, current_tokens=55_000)

    assert _isolated.counters["promoted"] == 2
    assert _frontier(engine) == chain[1].covered_end
    assert events == ["promote", "promote"]
    assert leaf_prep.ready_chain(engine._store.db_path, "conv", _frontier(engine)) == chain[2:]
    assert engine._last_threshold_full_sweep["stop_reason"] == "time_budget_exhausted"


@pytest.mark.parametrize("route_closes", [False, True], ids=["route-open", "route-closes"])
def test_refused_chain_preserves_foreground_fallback(sweep, monkeypatch, provider, clock, caplog, _isolated, route_closes):
    engine = sweep()
    view = _emission_crossing(engine)
    _split_assistant_emissions(monkeypatch)
    chain = _prepare(engine, view, 3)
    events = _trace(monkeypatch, provider, clock, seconds=1)
    if route_closes:
        engine._config.survival_fit = True
        monkeypatch.setattr(engine, "_summary_route_available", lambda: not events)

    merged = _merged(engine, view)
    result = engine.compress(merged, current_tokens=count_messages_tokens(view))

    assert events[0] == "condense"
    if route_closes:
        assert events == ["condense"]
        assert engine._last_threshold_full_sweep["stop_reason"] == "summary_route_unavailable"
        assert _frontier(engine) == 0 and result == merged
    else:
        assert "leaf" in events
        assert result != merged
    assert _isolated.counters["rejected_host_unit_split"] == len(chain)
    assert _isolated.counters["promoted"] == 0
    assert "LCM prepared leaf promotion rejected: reason=host_unit_split leaves=3" in caplog.messages


@pytest.mark.parametrize(("ratio", "stop_reason"), [(0.0, "prepared_leaves_promoted"), (0.74, "depth_target_reached")])
def test_promotion_stop_points(sweep, monkeypatch, provider, clock, ratio, stop_reason, _isolated):
    engine = sweep(leaves=8, depth_target_ratio=ratio, proactive_recall_enabled=False)
    view = _view(110)
    chain = _prepare(engine, view, 8)
    events = _trace(monkeypatch, provider, clock, seconds=0)

    engine.compress(view, current_tokens=engine.threshold_tokens + 1)

    promoted = _isolated.counters["promoted"]
    assert 0 < promoted < len(chain)
    assert events[:promoted] == ["promote"] * promoted
    assert events[promoted:] and set(events[promoted:]) == {"condense"}
    status = engine._last_threshold_full_sweep
    assert status["stop_reason"] == stop_reason
    assert status["leaf_passes"] == promoted


def test_promotion_then_pre_leaf_condensation_then_foreground_leaf(sweep, monkeypatch, provider, clock):
    engine = sweep(leaves=1)
    view = _view(110)
    _prepare(engine, view, 1)
    events = _trace(monkeypatch, provider, clock, seconds=5)

    engine.compress(view, current_tokens=55_000)

    first_leaf = events.index("leaf")
    assert events[:first_leaf] == ["promote"] + ["condense"] * (first_leaf - 1)
    assert first_leaf > 1
    status = engine._last_threshold_full_sweep
    assert status["pre_leaf_condensation_passes"] == first_leaf - 1
    assert status["leaf_passes"] >= 2


@pytest.mark.parametrize(("estimate", "condensations"), [(50, 1), (60, 1), (115, 0)])
def test_prioritized_leaves_keep_rc1_condensation_admission(
    sweep, monkeypatch, provider, clock, estimate, condensations, caplog,
):
    engine = sweep()
    view = _view(110)
    _prepare(engine, view, 3)
    events = _trace(monkeypatch, provider, clock, seconds=(25, 40, 25))
    _seed_estimate(engine, estimate)

    engine.compress(view, current_tokens=55_000)

    status = engine._last_threshold_full_sweep
    assert status["pre_leaf_condensation_passes"] == condensations
    # At 115 s the condensation reservation leaves under 15 s, so the first
    # admissible model call is the foreground leaf once the reservation lifts.
    first_foreground_leaf = estimate == 115
    assert events == ["promote"] * 3 + ["condense"] * condensations + ["leaf"] * first_foreground_leaf
    assert status["leaf_passes"] == 3 + first_foreground_leaf
    assert any(f"leaves={status['leaf_passes']} progress=leaf" in line for line in caplog.messages)


@pytest.mark.parametrize("ratio", [0.3, 0.5])
def test_promotions_do_not_open_pre_leaf_depth_catchup(sweep, monkeypatch, provider, clock, ratio):
    engine = sweep(leaves=2, depth_target_ratio=ratio, proactive_recall_enabled=False)
    view = _view(110)
    _prepare(engine, view, 2)
    events = _trace(monkeypatch, provider, clock, seconds=45)
    _seed_estimate(engine, 25)
    summarize = provider.result
    condensation_walls = []

    def timed(prompt):
        start = clock.offset
        result = summarize(prompt)
        if events[-1] == "condense":
            condensation_walls.append((start, clock.offset))
        return result

    provider.result = timed
    engine.compress(view, current_tokens=engine.threshold_tokens + 1)

    assert condensation_walls == [(0, 45)]
    assert engine._last_threshold_full_sweep["pre_leaf_condensation_passes"] == 1
    assert events[:3] == ["promote", "promote", "condense"]


def test_decision_extraction_keeps_rc1_order(sweep, monkeypatch, provider, clock):
    engine = sweep(leaves=1, extraction_enabled=True)
    view = _view(110)
    _prepare(engine, view, 1)
    events = _trace(monkeypatch, provider, clock, seconds=5)
    monkeypatch.setattr(engine_module, "extract_before_compaction", lambda **kwargs: events.append("extract"))
    monkeypatch.setattr(compaction, "_THRESHOLD_FULL_SWEEP_MAX_PASSES", 4)
    _seed_estimate(engine, 25)

    engine.compress(view, current_tokens=55_000)

    assert events == ["condense"] * 3 + ["extract", "promote", "extract", "leaf"]


def test_prioritized_leaves_still_schedule_assertions(sweep, monkeypatch, provider, clock):
    engine = sweep(assertion_extraction_enabled=True)
    view = _view(110)
    chain = _prepare(engine, view, 3)
    events = _trace(monkeypatch, provider, clock, seconds=(25, 40))
    _seed_estimate(engine, 25)
    scheduled = []

    def schedule(messages):
        events.append("schedule")
        scheduled.append(engine._get_store_ids_for_messages(messages))

    monkeypatch.setattr(engine, "_schedule_pre_compaction_assertions", schedule)
    engine.compress(view, current_tokens=55_000)

    assert events == ["schedule", "promote"] * 3 + ["condense", "condense"]
    assert scheduled == [list(leaf.covered_store_ids) for leaf in chain]


def test_prepared_leaf_outside_prioritized_promotion_still_extracts(sweep, monkeypatch, provider, clock):
    engine = sweep(leaves=1, extraction_enabled=True)
    view = _view(110)
    _prepare(engine, view, 1)
    engine._config.threshold_full_sweep_enabled = False
    events = _trace(monkeypatch, provider, clock, seconds=5)
    monkeypatch.setattr(engine_module, "extract_before_compaction", lambda **kwargs: events.append("extract"))

    engine.compress(view, current_tokens=55_000)

    assert events[:2] == ["extract", "promote"]


def test_pre_leaf_warning_still_includes_condensation_after_promotions(
    sweep, monkeypatch, provider, clock, caplog,
):
    engine = sweep()
    view = _view(110)
    _prepare(engine, view, 3)
    events = _trace(monkeypatch, provider, clock, seconds=121)

    engine.compress(view, current_tokens=55_000)

    assert events == ["promote"] * 3 + ["condense"]
    warning = next(line for line in caplog.messages if line.startswith("LCM pre-leaf phase ran past the hard bound"))
    assert "total=121.0s (budget 120s)" in warning
    assert "condensation=121.0s" in warning


def _split_assistant_emissions(monkeypatch):
    monkeypatch.setattr(leaf_prep, "host_unit_boundary", lambda previous, following: bool(
        previous and following and previous.get("role") == following.get("role") == "assistant"
    ))


def test_first_refused_chain_keeps_rc1_admission_and_zero_leaf_streak(
    sweep, monkeypatch, provider, clock, _isolated,
):
    engine = sweep()
    view = _emission_crossing(engine)
    _split_assistant_emissions(monkeypatch)
    _prepare(engine, view, 3)
    events = _trace(monkeypatch, provider, clock, seconds=(25, 60))
    _seed_estimate(engine, 25)
    merged = _merged(engine, view)
    finished = engine._finish_foreground_budget
    selected = []

    def finish(budget, *args, **kwargs):
        selected.append(budget.selected)
        return finished(budget, *args, **kwargs)

    monkeypatch.setattr(engine, "_finish_foreground_budget", finish)
    result = engine.compress(merged, current_tokens=count_messages_tokens(view))

    assert events == ["condense", "condense"]
    assert selected == [False]
    assert engine._zero_leaf_streak_status() is None
    assert engine._last_threshold_full_sweep["stop_reason"] == "time_budget_exhausted"
    assert engine._last_threshold_full_sweep["leaf_passes"] == 0
    assert _frontier(engine) == 0 and result == merged


def _publish_one_before_sweep(engine, view, current_tokens):
    engine._config.threshold_full_sweep_enabled = False
    _seed_estimate(engine, 115)
    result = engine.compress(view, current_tokens=current_tokens)
    engine._config.threshold_full_sweep_enabled = True
    assert _frontier(engine) > 0
    return result


def test_priority_uses_lifecycle_frontier_when_the_hint_has_a_stale_leaf(
    sweep, monkeypatch, provider, clock, _isolated,
):
    engine = sweep(leaves=1)
    view = _view(110)
    stale, = _prepare(engine, view, 1)
    active = _publish_one_before_sweep(engine, view, 55_000)
    frontier = _frontier(engine)
    engine._config.background_leaf_prep_max_calls = 2
    chain = _prepare(engine, active, 2)
    assert chain[0].start_frontier == frontier
    engine._config.summary_prefix_target_tokens = engine._summary_frontier_tokens() + 1
    engine._last_compacted_store_id = stale.start_frontier
    _isolated._cache[(str(engine._store.db_path), "conv")].append(stale)
    events = _trace(monkeypatch, provider, clock, seconds=5)

    engine.compress(active, current_tokens=55_000)

    assert events[:2] == ["promote", "promote"]
    assert _frontier(engine) >= chain[-1].covered_end


def _lock_condensation(engine, monkeypatch, events):
    def lock(*args, **kwargs):
        events.append("lock")
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(engine, "_condense_summary_nodes", lock)


@pytest.mark.parametrize("host_uid_capable", [False, True], ids=["stub-host", "uid-host"])
def test_pre_leaf_condensation_lock_returns_published_leaves_with_their_prefix(
    sweep, monkeypatch, provider, clock, lock_uid_mode, host_uid_capable,
):
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", host_uid_capable)
    # Separate test homes should emit the same summary UID for this comparison.
    monkeypatch.setattr(engine_module.LCMEngine, "_host_uid_lineage_key",
                        lambda self, *args, **kwargs: ("lock-test-lineage", None))
    view = _view(35)
    for i, row in enumerate(view[1:], start=1):
        row["message_uid"] = f"raw-{i}"
    control = sweep(leaves=1, max_assembly_tokens=60_000)
    _bind_lock_host(control)
    _prepare(control, deepcopy(view), 1)
    active = _publish_one_before_sweep(control, deepcopy(view), 55_000)
    control_events = []
    _lock_condensation(control, monkeypatch, control_events)
    expected = control.compress(active, current_tokens=55_000)
    assert control_events == ["lock"]

    engine = sweep(leaves=1, max_assembly_tokens=60_000)
    _bind_lock_host(engine)
    assert engine._uid_recognition_enabled() == (lock_uid_mode == "on")
    leaf, = _prepare(engine, view, 1)
    expected_input = deepcopy(view)
    events = _trace(monkeypatch, provider, clock, seconds=5)
    _lock_condensation(engine, monkeypatch, events)
    result = engine.compress(view, current_tokens=55_000)

    published = next(node for node in engine._summary_frontier_nodes()
                     if tuple(node.source_ids) == leaf.covered_store_ids)
    assert any(f"Summary (d0, node {published.node_id})" in row.get("content", "") for row in result)
    raw_store_ids = {row["content"]: row["store_id"] for row in engine._store.get_session_messages("S")}
    raw_input = {row["content"]: row for row in expected_input[1:]}
    expected_raw = [row for body, row in raw_input.items() if raw_store_ids[body] not in published.source_ids]
    returned_raw = [raw_input[row["content"]] for row in result if row.get("content") in raw_input]
    _assert_same_lock_rows(returned_raw, expected_raw)
    _assert_same_lock_rows([engine._public_compression_row(row) for row in result],
                           [control._public_compression_row(row) for row in expected])
    assert _frontier(engine) == _frontier(control) == leaf.covered_end
    assert events == ["promote", "lock"]
    status = engine._last_threshold_full_sweep
    assert status["leaf_passes"] == 1 and status["stop_reason"] == "sqlite_publication_locked"


@pytest.fixture(params=["on", "off"], ids=["uid-on", "uid-off"])
def lock_uid_mode(request, monkeypatch):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", request.param)
    return request.param


def _bind_lock_host(engine):
    _state_db(engine._state_db_path().parent, [("S", None, None)])


def _assert_same_lock_rows(result, expected):
    def identity(row):
        return (row.get("message_uid") or row.get("tool_call_id"), row["role"]) if row else None

    differences = [(i, identity(actual), identity(wanted))
                   for i, (actual, wanted) in enumerate(zip_longest(result, expected)) if actual != wanted]
    if differences:
        pytest.fail(f"result == expected: lengths {len(result)} and {len(expected)}; "
                    f"differing positions (index, result ID/role, expected ID/role): {differences}", pytrace=False)


def _trace_uid_trim(engine, monkeypatch, events):
    trim = engine._drop_uid_covered_live_rows

    def record_trim(rows):
        trimmed = trim(rows)
        if len(trimmed) < len(rows):
            events.append("uid-trim")
        return trimmed

    monkeypatch.setattr(engine, "_drop_uid_covered_live_rows", record_trim)


@pytest.mark.parametrize("ready", [False, True], ids=["no-chain", "refused-chain"])
def test_pre_leaf_lock_after_refused_chain_keeps_rc1_input_after_replay_probe(
    sweep, monkeypatch, _isolated, lock_uid_mode, ready,
):
    engine = sweep(leaves=1)
    _bind_lock_host(engine)
    view = _view(8) + _emission_crossing(engine)[1:]
    # Leave the rest of the published leaf unstamped so pass 0 still adopts committed replay.
    view[1]["message_uid"] = "covered-user"
    _prepare(engine, view, 1)
    _publish_one_before_sweep(engine, view, 55_000)
    frontier = _frontier(engine)
    if ready:
        _split_assistant_emissions(monkeypatch)
        engine._config.background_leaf_prep_max_calls = 3
        _prepare(engine, view, 3)
    merged = _merged(engine, view)
    expected = deepcopy(merged)
    events = []
    _trace_uid_trim(engine, monkeypatch, events)
    admit = engine._admit_leaf_and_adopt_replay
    fail_open = engine._fail_open_after_publication_failure
    fallback_trim = []

    def record_adoption(state, *args):
        action = admit(state, *args)
        if state.resumed_prefix:
            events.append("replay")
        return action

    def record_fallback(*args, **kwargs):
        scope = compaction._UID_DROP_INPUT.get()
        fallback_trim.append(bool(scope and scope.uid_trimmed))
        return fail_open(*args, **kwargs)

    monkeypatch.setattr(engine, "_admit_leaf_and_adopt_replay", record_adoption)
    monkeypatch.setattr(engine, "_fail_open_after_publication_failure", record_fallback)
    _lock_condensation(engine, monkeypatch, events)
    result = engine.compress(merged, current_tokens=count_messages_tokens(view))

    # Run the no-chain control against rc1 as well: the lock returns this same untrimmed input.
    _assert_same_lock_rows(result, expected)
    assert fallback_trim == [False]
    assert compaction._UID_DROP_INPUT.get() is None
    status = engine._last_threshold_full_sweep
    assert status["leaf_passes"] == 0 and status["stop_reason"] == "sqlite_publication_locked"
    assert _frontier(engine) == frontier
    assert engine._zero_leaf_streak_status() is None
    before_lock = []
    if ready:
        if lock_uid_mode == "on":
            before_lock.append("uid-trim")
        before_lock.append("replay")
    assert events == [*before_lock, "lock"]
    assert _isolated.counters["rejected_host_unit_split"] == (3 if ready else 0)
