"""#3439: with a depth target the pass leaves due merges to the worker, so the worker prepares all of them, deeper ones too."""

import pytest

from hermes_lcm import leaf_prep
from hermes_lcm.dag import SummaryNode
from hermes_lcm.escalation import SummarySpendGuard
from tests.test_787_slice1_background_leaf_prep import _view
from tests.test_prepared_merges_pass_side import _seed
from tests.test_prepared_merges_worker import (
    _add_nodes, _ids, _prepare_two_leaves, make_engine as make_engine, model as model, prep as prep, worker as worker,
)


@pytest.mark.parametrize(("ratio", "planned"), [(0.0, [(1, 2)]), (0.3, [(1, 2), (4, 5), (6, 7)])])
def test_a_group_that_waits_for_a_leaf_does_not_hold_up_the_rest(make_engine, worker, prep, model, ratio, planned):
    engine = make_engine(background_merge_prep_enabled=False, summary_prefix_target_tokens=1)
    _add_nodes(engine, 3)
    _add_nodes(engine, 4, depth=1, size=700)
    history = _view(25)
    _prepare_two_leaves(engine, worker, prep, history)
    engine._config.depth_target_ratio = ratio
    plan = worker(engine, history, start=False).merge_plan
    assert [_ids(group) for group in plan] == planned  # node 3 waits for the first prepared leaf


def test_stored_summaries_are_merged_in_full_groups_only(make_engine, worker, prep, model):
    engine = make_engine(background_merge_prep_enabled=False, summary_prefix_target_tokens=1, condensation_fanin=3)
    _add_nodes(engine, 2)
    history = _view(25)
    _prepare_two_leaves(engine, worker, prep, history)
    engine._config.depth_target_ratio = 0.3
    assert worker(engine, history, start=False).merge_plan == ()


@pytest.mark.parametrize(("ratio", "kept"), [(0.0, 4), (0.3, 8)])
def test_the_worker_keeps_more_merges_with_a_depth_target(make_engine, worker, prep, model, ratio, kept):
    engine = make_engine(summary_prefix_target_tokens=1, depth_target_ratio=ratio, background_leaf_prep_max_calls=64)
    _add_nodes(engine, 20)
    worker(engine)
    assert prep.status()["cached_merges"] == prep.status()["prepared_merges"] == kept
    assert prep.status()["dropped_merges"] == 0


@pytest.mark.parametrize(("ratio", "limit", "merges"), [
    (0.0, 8, 4), (0.3, 8, 7), (0.3, 12, 8), (0.0, 16, 8), (0.3, 16, 8), (0.3, 32, 16), (0.3, 2, 1), (0.3, 1, 0),
])
def test_calls_that_merges_may_take(make_engine, ratio, limit, merges):
    engine = make_engine(depth_target_ratio=ratio, background_leaf_prep_max_calls=limit)
    guard = SummarySpendGuard(max_calls=limit)
    made = 0
    while leaf_prep._merge_call_available(guard, engine._config) and guard.try_record_call():
        made += 1
    assert made == merges


@pytest.mark.parametrize(("ratio", "published"), [(0.0, 0), (0.3, 1)])
def test_a_prepared_merge_behind_the_next_group_is_used(make_engine, model, ratio, published):
    engine = make_engine(depth_target_ratio=ratio)
    _add_nodes(engine, 2)
    _add_nodes(engine, 2, depth=1)
    nodes = engine._summary_frontier_nodes()
    _seed(engine, nodes[2:])
    passes, reason = engine._run_threshold_sweep_condensation(
        target_tokens=1, pass_budget=0, deadline=float("inf"), cached_only=True)
    assert (passes, reason, model) == (published, "no_prepared_merge", [])
    assert [node.depth for node in engine._summary_frontier_nodes()] == ([0, 0, 2] if published else [0, 0, 1, 1])


@pytest.mark.parametrize("change", ["text", "route", "gone"])
def test_a_prepared_merge_that_no_longer_fits_is_dropped(make_engine, model, prep, change):
    engine = make_engine(depth_target_ratio=0.3)
    _add_nodes(engine, 2)
    _add_nodes(engine, 2, depth=1)
    nodes = engine._summary_frontier_nodes()
    _seed(engine, nodes[2:], **{"text": {"source_digest": "other"}, "route": {"route_fingerprint": "other"}, "gone": {}}[change])
    if change == "gone":
        engine._dag.add_node(SummaryNode(session_id=engine._session_id, depth=2, summary="merged elsewhere", token_count=1500,
                                         source_ids=list(_ids(nodes[2:])), source_type="nodes", created_at=9.0))
    assert engine._run_threshold_sweep_condensation(
        target_tokens=1, pass_budget=0, deadline=float("inf"), cached_only=True) == (0, "no_prepared_merge")
    assert prep.status()["cached_merges"] == 0 and prep.status()["dropped_merges"] == 1 and model == []
