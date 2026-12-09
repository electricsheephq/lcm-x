"""Threshold sweeps stop foreground work at ordinary low water after promotion."""

import pytest

from hermes_lcm import leaf_prep, tokens
from tests.test_787_slice1_background_leaf_prep import CHUNK, _crossing_view, _engine, _leaf_sources, _turn_end
from tests.test_787_slice1_background_leaf_prep import _isolated as _isolated
from tests.test_787_slice1_background_leaf_prep import provider as provider
from tests.test_promote_before_condensation import _prepare, _trace
from tests.test_promote_before_condensation import clock as clock
from tests.test_promote_before_condensation import sweep as sweep


def test_prepared_chain_stops_before_pending_condensation(sweep, monkeypatch, provider, clock):
    engine = sweep(leaves=7, depth_target_ratio=0.3, proactive_recall_enabled=False)
    view = _crossing_view(engine)
    chain = _prepare(engine, view, 7)
    raw_ids = engine._get_store_ids_for_messages(view[1:])
    events = _trace(monkeypatch, provider, clock, seconds=0)

    result = engine.compress(view, current_tokens=tokens.count_messages_tokens(view))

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
    assert engine._sanitize_active_context_messages(result) == result

    next_prompt = result + [{"role": "user", "content": "What did we decide next?"}]
    assert not engine.should_compress(prompt_tokens=tokens.count_messages_tokens(next_prompt))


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
