"""A depth miss can still leave a safe stub-first exit for a zero-leaf pass."""

from functools import partial

import pytest

from hermes_lcm.tokens import count_messages_tokens
from tests.test_depth_target_ratio import stable_payload_names as stable_payload_names
from tests.test_issue_608_sweep_budget_stop import _pin_lcm_char_counter as _pin_lcm_char_counter
from tests.test_issue_628_summary_circuit import _open_circuit
from tests.test_port_depth_uid_adoption import make_engine as make_engine
from tests.test_issue_671_stub_first_exit import STUB, exit_engine, tool_view


@pytest.fixture
def replay_shape(make_engine, stable_payload_names):
    view = tool_view()
    observed = count_messages_tokens(view)
    probe = exit_engine(make_engine)
    working = probe._ingest_messages(view)
    regular = probe._assemble_committed_compaction_context(working, working, None, persist=False)
    spliced = probe._assemble_committed_compaction_context(
        working, working, None, persist=False,
        choose_stub_replay=partial(probe._choose_stub_replay, view, None, 0, probe.threshold_tokens),
    )
    # The ordinary assembly adds the LCM system note. The splice keeps the host's system row.
    assert regular[0] != view[0] == spliced[0]
    assert regular[1:] == spliced[1:]
    assert count_messages_tokens(spliced) < count_messages_tokens(regular) < probe.threshold_tokens < observed
    return view, spliced, count_messages_tokens(regular)


def _run_at_targets(make_engine, monkeypatch, replay_shape, target, depth=None):
    view, _, _ = replay_shape
    # Force even the smallest eligible source to need the unavailable summary route.
    engine = exit_engine(make_engine, temporal_rollups_enabled=False, l3_truncate_tokens=2)
    # Set the ordinary target through the leaf-budget side of the built-in formula.
    assert target <= int(0.95 * engine.threshold_tokens)
    engine._config.leaf_chunk_tokens = engine.threshold_tokens - target
    if depth is not None:
        engine._config.depth_target_ratio = (depth + 0.5) / engine.context_length
    _open_circuit(engine)
    assert not engine._summary_route_available()
    engine.ingest(view)
    stored_before = engine._store.get_session_messages(engine._session_id)
    assert len(stored_before) == len(view)

    attempts = []
    stub_first = engine._stub_first_exit

    def record_attempt(*args, **kwargs):
        exited = stub_first(*args, **kwargs)
        state = kwargs.get("fallback_state")
        attempts.append((kwargs.get("depth_target_tokens"), exited, bool(state and state.stub_first_fallback)))
        return exited

    monkeypatch.setattr(engine, "_stub_first_exit", record_attempt)
    result = engine.compress(view, current_tokens=count_messages_tokens(view))

    assert not engine._dag.get_session_nodes(engine._session_id)
    assert engine._store.get_session_messages(engine._session_id) == stored_before
    [attempt] = attempts
    assert attempt[0] == depth
    return engine, result, attempt[1:]


def test_depth_miss_stages_ordinary_splice_for_zero_leaf_pass(make_engine, monkeypatch, replay_shape):
    view, spliced, regular_tokens = replay_shape
    target = count_messages_tokens(spliced)
    depth = target - 1
    assert depth < target < regular_tokens

    engine, result, attempt = _run_at_targets(make_engine, monkeypatch, replay_shape, target, depth)

    assert count_messages_tokens(result) <= target
    assert attempt == (None, True)
    assert result == spliced and result[-2:] == view[-2:]
    for index, row in enumerate(view):
        if row["role"] == "tool":
            assert result[index]["tool_call_id"] == row["tool_call_id"]
            assert result[index]["content"].startswith(STUB)
            assert result[index - 1]["tool_calls"] == view[index - 1]["tool_calls"]
    status = engine.get_status()
    assert status["last_stub_first_exit"]["target_tokens"] == target
    assert status["threshold_full_sweep"]["stop_reason"] == "stub_first_exit"
    assert status["threshold_full_sweep"]["depth_target_met"] is False


def test_depth_unset_exits_at_ordinary_target(make_engine, monkeypatch, replay_shape):
    _, spliced, _ = replay_shape
    target = count_messages_tokens(spliced)

    engine, result, attempt = _run_at_targets(make_engine, monkeypatch, replay_shape, target)

    assert attempt == (spliced, False)
    assert result == spliced
    assert engine.get_status()["last_stub_first_exit"]["target_tokens"] == target


def test_trial_that_meets_depth_exits_immediately(make_engine, monkeypatch, replay_shape):
    _, spliced, regular_tokens = replay_shape
    depth = count_messages_tokens(spliced)
    target = regular_tokens - 1
    assert depth < target

    engine, result, attempt = _run_at_targets(make_engine, monkeypatch, replay_shape, target, depth)

    assert attempt[0] == result == spliced
    status = engine.get_status()
    assert status["last_stub_first_exit"]["target_tokens"] == depth
    assert status["threshold_full_sweep"]["depth_target_met"] is True


def test_neither_rendering_fits_ordinary_target(make_engine, monkeypatch, replay_shape):
    _, spliced, _ = replay_shape
    target = count_messages_tokens(spliced) - 1

    engine, _, attempt = _run_at_targets(make_engine, monkeypatch, replay_shape, target, target - 1)

    assert attempt == (None, False)
    assert engine.get_status()["last_stub_first_exit"] is None
