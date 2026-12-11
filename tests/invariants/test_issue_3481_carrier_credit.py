"""#3481 (I3, I11): a carrier-first compaction estimate tracks the returned list."""

import pytest

from hermes_lcm.tokens import count_messages_tokens
from tests.test_issue_3481_carrier_credit import RENDERING_TOLERANCE, _summary_crossing
from tests.test_issue_3481_carrier_credit import _isolated as _isolated
from tests.test_issue_3481_carrier_credit import make_engine as make_engine
from tests.test_issue_3481_carrier_credit import provider as provider


@pytest.mark.parametrize("prepared", [True, False], ids=["promoted", "foreground"])
@pytest.mark.parametrize("depth", [0, 37_000], ids=["no-depth", "depth"])
def test_carrier_first_sweep_estimate_matches_output(make_engine, monkeypatch, record_property, prepared, depth):
    engine = make_engine(depth=depth)
    host = _summary_crossing(engine, prepared=prepared)
    assert all(row["role"] != "system" for row in host)

    settle = engine._settle_leaf_stop
    estimates = []

    def observe(state, warn_rejected):
        # The final sweep telemetry recounts the output, so read the estimate used to stop.
        estimates.append(state.estimated_active_tokens)
        assert state.depth_target_tokens == depth
        assert state.leaf_passes > 0
        assert state.promoted_leaves == (state.leaf_passes if prepared else 0)
        return settle(state, warn_rejected)

    monkeypatch.setattr(engine, "_settle_leaf_stop", observe)
    output = engine.compress(host, current_tokens=count_messages_tokens(host))

    estimate, = estimates
    recount = count_messages_tokens(output)
    record_property("estimate", estimate)
    record_property("recount", recount)
    assert abs(estimate - recount) <= RENDERING_TOLERANCE, (estimate, recount)


def test_system_first_estimate_matches_output(make_engine, monkeypatch, record_property):
    """No-change cell: behind a system row no leaf holds a carrier, so this holds before and after #3481."""
    engine = make_engine()
    host = _summary_crossing(engine, prepared=True, system=True)
    assert host[0]["role"] == "system"

    settle = engine._settle_leaf_stop
    estimates = []

    def observe(state, warn_rejected):
        estimates.append(state.estimated_active_tokens)
        return settle(state, warn_rejected)

    monkeypatch.setattr(engine, "_settle_leaf_stop", observe)
    output = engine.compress(host, current_tokens=count_messages_tokens(host))

    estimate, = estimates
    recount = count_messages_tokens(output)
    record_property("estimate", estimate)
    record_property("recount", recount)
    assert abs(estimate - recount) <= RENDERING_TOLERANCE, (estimate, recount)
