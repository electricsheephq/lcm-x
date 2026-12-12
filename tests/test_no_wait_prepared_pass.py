"""Threshold sweeps stop foreground work at ordinary low water after promotion."""

from unittest.mock import Mock

import pytest

from hermes_lcm import leaf_prep, tokens
from tests.test_787_slice1_background_leaf_prep import (
    CHUNK, _crossing_view, _engine, _frontier, _leaf_sources, _turn_end,
)
from tests.test_787_slice1_background_leaf_prep import _isolated as _isolated
from tests.test_787_slice1_background_leaf_prep import provider as provider
from tests.test_prepared_merges_pass_side import _seed, _sweep_state
from tests.test_promote_before_condensation import _prepare, _trace
from tests.test_promote_before_condensation import clock as clock
from tests.test_promote_before_condensation import sweep as sweep


@pytest.mark.parametrize("fixed_load", [0, 500])
def test_prepared_chain_stops_before_pending_condensation(sweep, monkeypatch, provider, clock, fixed_load):
    engine = sweep(leaves=7, depth_target_ratio=0.3, proactive_recall_enabled=False)
    view = _crossing_view(engine)
    call = {"id": "tail-call", "type": "function", "function": {"name": "read", "arguments": "{}"}}
    view[-1:-1] = [
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "content": "fixture result", "tool_call_id": call["id"]},
    ]
    chain = _prepare(engine, view, 7)
    raw_ids = engine._get_store_ids_for_messages(view[1:])
    events = _trace(monkeypatch, provider, clock, seconds=0)

    estimates = []
    condense = engine._condense_after_leaves

    def observe_estimate(state, *args):
        estimates.append(state.estimated_active_tokens + state.depth_load_addend)
        return condense(state, *args)

    monkeypatch.setattr(engine, "_condense_after_leaves", observe_estimate)
    monkeypatch.setattr(engine, "_survival_host_overhead", lambda *_: fixed_load)
    result = engine.compress(view, current_tokens=None if fixed_load else tokens.count_messages_tokens(view))

    assert events == ["promote"] * len(chain)
    status = engine._last_threshold_full_sweep
    assert status["stop_reason"] == "prepared_leaves_promoted"
    assert status["depth_target_met"] is False
    assert status["promoted_leaves"] == len(chain)
    covered = {row_id for leaf in chain for row_id in leaf.covered_store_ids}
    assert covered.issubset(raw_ids)
    raw = [(row["role"], row["content"]) for row in result]
    expected = [(row["role"], row["content"]) for row, row_id in zip(view[1:], raw_ids, strict=True)
                if row_id not in covered]
    assert raw[0][0] == "system" and raw[0][1].startswith(view[0]["content"])
    assert raw[-len(expected):] == expected
    assert result[-3]["tool_calls"] == [call]
    assert result[-2]["tool_call_id"] == call["id"]
    assert engine._sanitize_active_context_messages(result) == result
    assert status["fixed_load_tokens"] == fixed_load
    counted = tokens.count_messages_tokens(result) + fixed_load
    assert estimates[0] < counted
    threshold = engine.threshold_tokens
    next_turn = {"role": "user", "content": "What did we decide next?"}
    # Each four-character pad adds one token under the fixture's counter.
    spare = threshold - counted - tokens.count_message_tokens(next_turn)
    assert spare > 1
    next_turn["content"] += " pad" * (spare - 1)
    next_counted = tokens.count_messages_tokens([*result, next_turn]) + fixed_load
    assert next_counted == threshold - 1
    assert not engine.should_compress(prompt_tokens=next_counted)

    # The next turn uses its observed prompt count even if the sweep's
    # estimate plus the same new tokens would still be below the trigger.
    next_turn["content"] += " pad"
    next_counted = tokens.count_messages_tokens([*result, next_turn]) + fixed_load
    assert estimates[0] + tokens.count_message_tokens(next_turn) < next_counted == threshold
    assert engine.should_compress(prompt_tokens=next_counted)


@pytest.mark.parametrize(("ratio", "ready", "stop_reason"), [
    (0.3, 1, "prepared_leaves_promoted"),
    (0.5, 0, "depth_target_reached"),
    (0.0, 7, "prepared_leaves_promoted"),
])
def test_foreground_leaves_reach_the_applicable_target(tmp_path, provider, ratio, ready, stop_reason):
    engine = _engine(tmp_path, depth_target_ratio=ratio, proactive_recall_enabled=False,
                     background_leaf_prep_max_calls=max(1, ready), survival_fit=False, embeddings_enabled=False)
    try:
        view = _crossing_view(engine)
        if ready:
            _turn_end(engine, view)
        else:
            engine.ingest(view)
        before = tokens.count_messages_tokens(view)
        rows = dict(zip(engine._get_store_ids_for_messages(view[1:]), view[1:], strict=True))

        engine.compress(view, current_tokens=before)

        status = engine._last_threshold_full_sweep
        assert status["stop_reason"] == stop_reason
        if ready and ratio:
            assert status["promoted_leaves"] == ready
            low_water = leaf_prep.levels(engine.threshold_tokens, engine.context_length, CHUNK)[1]
            estimates = [before]
            for ids in _leaf_sources(engine):
                freed = tokens.count_messages_tokens([rows[row_id] for row_id in ids]) - tokens.count_tokens(provider.result)
                estimates.append(estimates[-1] - freed)
            assert estimates[-1] <= low_water < min(estimates[1:-1])
            assert provider.on("MainThread") == len(estimates) - 2
        elif ratio:
            assert "promoted_leaves" not in status and status["depth_target_met"] is True
            assert provider.on("MainThread") == status["leaf_passes"]
        else:
            assert 0 < status["promoted_leaves"] <= ready
            assert "depth_target_met" not in status and provider.on("MainThread") == 0
    finally:
        engine.shutdown()


def test_depth_above_ordinary_low_water_stops_at_depth(tmp_path, provider):
    engine = _engine(tmp_path, window=128_000, leaf_chunk_tokens=24_000, depth_target_ratio=0.6,
                     proactive_recall_enabled=False, survival_fit=False, embeddings_enabled=False)
    try:
        view = _crossing_view(engine)
        _turn_end(engine, view)
        original_calls = provider.on("MainThread")

        result = engine.compress(view, current_tokens=tokens.count_messages_tokens(view))

        status = engine._last_threshold_full_sweep
        assert provider.on("MainThread") == original_calls
        assert status["leaf_passes"] == status["promoted_leaves"] == 1
        assert status["stop_reason"] == "depth_target_reached"
        assert status["depth_target_met"] is True
        assert 48_000 < tokens.count_messages_tokens(result) <= 76_800
        assert result[-4:] == view[-4:]
    finally:
        engine.shutdown()



def test_prepared_merges_publish_at_the_cutoff(sweep, monkeypatch, provider, clock):
    engine = sweep(leaves=7, depth_target_ratio=0.3, proactive_recall_enabled=False)
    view = _crossing_view(engine)
    chain = _prepare(engine, view, 7)
    engine._config.background_merge_prep_enabled = True
    nodes = engine._summary_frontier_nodes()
    _seed(engine, nodes[:2])
    _seed(engine, nodes[2:4])
    events = _trace(monkeypatch, provider, clock, seconds=0)

    engine.compress(view, current_tokens=tokens.count_messages_tokens(view))

    assert events == ["promote"] * len(chain)
    assert leaf_prep.status()["published_merges"] == 2
    status = engine._last_threshold_full_sweep
    assert status["pre_leaf_condensation_passes"] == 2
    assert status["stop_reason"] == "prepared_leaves_promoted"


def test_prepared_merges_cross_low_water_before_foreground(sweep, monkeypatch, provider, clock):
    engine = sweep(leaves=3, depth_target_ratio=0.3, proactive_recall_enabled=False)
    view = _crossing_view(engine)
    chain = _prepare(engine, view, 3)
    engine._config.background_merge_prep_enabled = True
    nodes = engine._summary_frontier_nodes()
    _seed(engine, nodes[:2])
    _seed(engine, nodes[2:4])
    events = _trace(monkeypatch, provider, clock, seconds=0)
    condense = engine._condense_before_leaves
    estimates = []

    def observe(state, *args, **kwargs):
        assert state.started_oversized
        assert state.promoted_leaves == len(chain)
        before = state.estimated_active_tokens
        outcome = condense(state, *args, **kwargs)
        estimates.append((before, state.estimated_active_tokens))
        return outcome

    monkeypatch.setattr(engine, "_condense_before_leaves", observe)
    engine.compress(view, current_tokens=tokens.count_messages_tokens(view))

    assert events == ["promote"] * len(chain)
    assert leaf_prep.status()["published_merges"] == 2
    (before, after), = estimates
    assert 18_000 < after <= 39_000 < before
    status = engine._last_threshold_full_sweep
    assert status["summary_prefix_tokens_after"] > status["summary_prefix_target_tokens"]
    assert status["stop_reason"] == "prepared_leaves_promoted"


def test_deadline_below_low_water_keeps_partial_status(sweep, monkeypatch, provider, clock):
    engine = sweep(leaves=8, depth_target_ratio=0.3, proactive_recall_enabled=False)
    view = _crossing_view(engine)
    chain = _prepare(engine, view, 8)
    events = _trace(monkeypatch, provider, clock, seconds=0)
    publish = leaf_prep.promoted
    advance = engine._advance_after_leaf
    estimates = []

    def record_estimate(state, *args):
        outcome = advance(state, *args)
        estimates.append(state.estimated_active_tokens)
        return outcome

    def expire_deadline(*args):
        publish(*args)
        if len(events) == 7:
            clock.offset = 211

    monkeypatch.setattr(leaf_prep, "promoted", expire_deadline)
    monkeypatch.setattr(engine, "_advance_after_leaf", record_estimate)
    engine.compress(view, current_tokens=tokens.count_messages_tokens(view))

    assert events == ["promote"] * 7
    assert 18_000 < estimates[6] <= 39_000
    assert _frontier(engine) == chain[6].covered_end
    assert leaf_prep.ready_chain(engine._store.db_path, "conv", _frontier(engine)) == chain[7:]
    status = engine._last_threshold_full_sweep
    assert status["stop_reason"] == "time_budget_exhausted"
    assert status["status"] == "partial" and status["budget_exhausted"] is True


def test_low_water_leaf_exit_restores_no_call_only(sweep, monkeypatch, provider, clock):
    engine = sweep(leaves=8, depth_target_ratio=0.3, proactive_recall_enabled=False)
    view = _crossing_view(engine)
    chain = _prepare(engine, view, 8)
    events = _trace(monkeypatch, provider, clock, seconds=0)
    select = engine._select_leaf_candidate
    refused = []

    def observe(state, leaf, *args):
        outcome = select(state, leaf, *args)
        if state.no_call_only:
            assert leaf.prepared is None and engine._at_prepared_low_water(state)
            refused.append(state.promoted_leaves)
        return outcome

    monkeypatch.setattr(engine, "_summary_route_stop_applies", lambda *_: len(events) == 7)
    monkeypatch.setattr(engine, "_select_leaf_candidate", observe)
    engine.compress(view, current_tokens=tokens.count_messages_tokens(view))

    assert refused == [7]
    assert events == ["promote"] * 7
    assert _frontier(engine) == chain[6].covered_end
    assert engine._last_threshold_full_sweep["stop_reason"] == "prepared_leaves_promoted"


def test_post_drain_condensation_stops_after_reaching_low_water(sweep, monkeypatch, provider, clock):
    engine = sweep(depth_target_ratio=0.3, proactive_recall_enabled=False)
    state = _sweep_state(engine)
    state.budget.soft, state.budget.hard = 150.0, 200.0
    state.depth_target_tokens, state.prep_ordinary_low_water = 18_000, 39_000
    state.promoted_leaves = state.leaf_passes = 1
    state.sweep_raw_drained = True
    state.estimated_active_tokens = 39_001
    events = _trace(monkeypatch, provider, clock, seconds=0)

    assert engine._condense_after_leaves(state, None, Mock()) == ("next", None)

    assert events == ["condense"]
    assert state.condensation_passes == 1
    assert state.estimated_active_tokens <= 39_000
    assert state.sweep_stop_reason == "prepared_leaves_promoted"
