"""#3481 (I3, I11): a carrier-first compaction estimate tracks the returned list."""

import pytest

from hermes_lcm.config import LCMConfig
from hermes_lcm.tokens import count_messages_tokens
from tests.test_issue_3481_carrier_credit import RENDERING_TOLERANCE, _summary_crossing
from tests.test_issue_3481_carrier_credit import _isolated as _isolated
from tests.test_issue_3481_carrier_credit import advances as advances
from tests.test_issue_3481_carrier_credit import make_engine as make_engine
from tests.test_issue_3481_carrier_credit import provider as provider
from tests.old_joined_row import old_joined_rows  # noqa: F401  (a fixture, asked for by name)


@pytest.mark.usefixtures("old_joined_rows")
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


@pytest.mark.usefixtures("old_joined_rows")
def test_carrier_first_depth_estimate_with_preparation_off(make_engine, monkeypatch, record_property):
    depth = 37_000
    engine = make_engine(depth=depth, background_leaf_prep_enabled=False)
    assert engine._config.background_leaf_prep_enabled is False
    host = _summary_crossing(engine, prepared=False)
    assert all(row["role"] != "system" for row in host)

    settle = engine._settle_leaf_stop
    estimates = []

    def observe(state, warn_rejected):
        estimates.append(state.estimated_active_tokens)
        assert state.depth_target_tokens == depth
        assert state.leaf_passes > 0
        assert state.promoted_leaves == 0
        return settle(state, warn_rejected)

    monkeypatch.setattr(engine, "_settle_leaf_stop", observe)
    output = engine.compress(host, current_tokens=count_messages_tokens(host))

    estimate, = estimates
    recount = count_messages_tokens(output)
    record_property("estimate", estimate)
    record_property("recount", recount)
    assert abs(estimate - recount) <= RENDERING_TOLERANCE, (estimate, recount)


@pytest.mark.usefixtures("old_joined_rows")
def test_carrier_first_sweep_decisions_at_defaults(make_engine, advances):
    defaults = LCMConfig()
    engine = make_engine(depth=int(60_000 * defaults.depth_target_ratio))
    config = engine._config
    assert config.background_leaf_prep_enabled == defaults.background_leaf_prep_enabled is True
    assert config.depth_target_ratio == defaults.depth_target_ratio == 0.60
    assert config.dynamic_leaf_chunk_enabled == defaults.dynamic_leaf_chunk_enabled is False
    assert config.threshold_full_sweep_enabled == defaults.threshold_full_sweep_enabled is True

    host = _summary_crossing(engine, prepared=False)
    assert all(row["role"] != "system" for row in host)
    stored = engine._store.get_session_messages("S", limit=1_000)
    leaves = advances(engine)
    output = engine.compress(host, current_tokens=count_messages_tokens(host))

    first = leaves[0]
    assert first.rows[0] == host[0] and first.remainder is not None
    sweep = engine._last_threshold_full_sweep
    decisions = {
        "leaf_passes": sweep["leaf_passes"],
        "promoted_leaves": sweep.get("promoted_leaves", 0),
        "stop_reason": sweep["stop_reason"],
        "returned_rows": len(output),
        "returned_tokens": count_messages_tokens(output),
        "summary_nodes": engine._dag.get_session_node_count("S"),
        "stored_rows_unchanged": engine._store.get_session_messages("S", limit=1_000) == stored,
    }
    # No prepared work was used. Keep the unassisted sweep measured on main at 347b7f5fe.
    assert decisions == {
        "leaf_passes": 12,
        "promoted_leaves": 0,
        "stop_reason": "pass_budget_exhausted",
        "returned_rows": 26,
        "returned_tokens": 30_322,
        "summary_nodes": 13,
        "stored_rows_unchanged": True,
    }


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
