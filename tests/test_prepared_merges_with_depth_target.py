"""#3439: with a depth target the pass leaves due merges to the worker, so the worker prepares all of them, deeper ones too."""

import pytest

from hermes_lcm import escalation, leaf_prep
from hermes_lcm.dag import SummaryNode
from hermes_lcm.escalation import SummarySpendGuard, SweepBudgetExhausted
from hermes_lcm.summary_prefix import COVER_NOTE_PREFIX
from tests.test_787_slice1_background_leaf_prep import SUMMARY, _crossing_view, _turn_end, _view
from tests.test_787_slice1_background_leaf_prep import _isolated as _isolated
from tests.test_787_slice1_background_leaf_prep import provider as provider
from tests.test_prepared_merges_pass_side import _seed
from tests.test_prepared_merges_worker import (
    _add_nodes, _ids, _prepare_two_leaves, make_engine as make_engine, model as model, prep as prep, worker as worker,
)
from tests.test_promote_before_condensation import clock as clock
from tests.test_promote_before_condensation import sweep as sweep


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


@pytest.mark.parametrize(("ratio", "groups"), [(0.0, 4), (0.3, 8)])
def test_a_merge_that_comes_back_too_long_is_not_asked_again(make_engine, worker, prep, monkeypatch, ratio, groups):
    engine = make_engine(summary_prefix_target_tokens=1, depth_target_ratio=ratio, background_leaf_prep_max_calls=64)
    _add_nodes(engine, 20)
    asked = []
    monkeypatch.setattr(escalation, "summarize_with_escalation", lambda *, text, **_: asked.append(text) or (text, 3))
    for _turn in range(3):
        worker(engine)
    assert len(asked) == len(set(asked)) == groups


@pytest.mark.parametrize(("first", "limit", "merges"), [
    (False, 1, 0), (False, 8, 4), (False, 16, 8), (True, 1, 1), (True, 8, 8),
])
def test_calls_that_merges_may_take(first, limit, merges):
    guard = SummarySpendGuard(max_calls=limit)
    made = 0
    while guard.remaining() > leaf_prep._calls_kept_for_leaves(guard, first) and guard.try_record_call():
        made += 1
    assert made == merges


@pytest.mark.parametrize(("ratio", "chunks", "first"), [(0.3, 8, True), (0.3, 3, False), (0.0, 8, False)])
def test_merges_go_before_further_leaves_once_these_are_enough(sweep, provider, clock, ratio, chunks, first):
    """At most eight calls in ten minutes: without this the leaves take all of them, at every turn."""
    engine = sweep(leaves=chunks, background_merge_prep_enabled=True, depth_target_ratio=ratio)
    view, asked = _crossing_view(engine), []
    provider.result = lambda prompt: asked.append("leaf" if prompt.count("alpha beta") > 60 else "merge") or SUMMARY
    _turn_end(engine, view, tokens_now=55_000)
    assert asked == ["leaf"] * chunks
    clock.offset += 700
    asked.clear()
    _turn_end(engine, view, tokens_now=55_000)
    assert asked[0] == ("merge" if first else "leaf") and len(asked) == chunks


def test_leaves_made_in_this_job_free_the_remaining_calls_for_merges(sweep, provider):
    engine = sweep(leaves=16, background_merge_prep_enabled=True, depth_target_ratio=0.6)
    _turn_end(engine, _crossing_view(engine), tokens_now=45_000)
    status = leaf_prep.status()
    # More than half the calls went to leaves. No second turn should be needed to prepare a due merge.
    assert 8 < status["prepared"] < 16
    assert status["prepared_merges"] > 0
    assert len(provider.calls) <= 16


def test_leaves_of_another_route_are_not_enough(sweep, provider, clock):
    engine = sweep(leaves=8, background_merge_prep_enabled=True, depth_target_ratio=0.3)
    view, asked = _crossing_view(engine), []
    _turn_end(engine, view, tokens_now=55_000)
    clock.offset += 700
    provider.result = lambda prompt: asked.append("leaf" if prompt.count("alpha beta") > 60 else "merge") or SUMMARY
    engine._config.custom_instructions = "Write in French."
    _turn_end(engine, view, tokens_now=55_000)
    assert asked == ["leaf"] * 8


@pytest.mark.parametrize(("ratio", "order"), [(0.3, ["merges", "leaves"]), (0.0, ["leaves", "merges"])])
def test_merges_have_one_turn_per_job(sweep, monkeypatch, ratio, order):
    """A merge that fails before the leaves is not asked again behind them."""
    engine = sweep(leaves=64, background_merge_prep_enabled=True, depth_target_ratio=ratio)
    view, steps, prep = _crossing_view(engine), [], leaf_prep._LEAF_PREP
    leaves = prep._prepare_on
    monkeypatch.setattr(prep, "_prepare_on", lambda *args: steps.append("leaves") or leaves(*args))
    monkeypatch.setattr(prep, "_prepare_merges", lambda *args: steps.append("merges"))
    _turn_end(engine, view, tokens_now=55_000)
    assert steps == ["leaves", "merges"]
    steps.clear()
    _turn_end(engine, view, tokens_now=55_000)
    assert steps == order


def _take_prepared(engine, **options):
    return engine._run_threshold_sweep_condensation(
        target_tokens=1, pass_budget=0, deadline=float("inf"), cached_only=True, **options)


@pytest.mark.parametrize(("options", "published"), [({}, 0), ({"any_depth": True}, 1)])
def test_a_prepared_merge_of_deeper_summaries_is_used(make_engine, model, options, published):
    engine = make_engine(depth_target_ratio=0.3)
    _add_nodes(engine, 2)
    _add_nodes(engine, 2, depth=1)
    nodes = engine._summary_frontier_nodes()
    _seed(engine, [node for node in nodes if node.depth == 1])
    assert _take_prepared(engine, **options) == (published, "no_prepared_merge") and model == []
    assert sorted(node.depth for node in engine._summary_frontier_nodes()) == ([0, 0, 2] if published else [0, 0, 1, 1])


def test_a_later_prepared_merge_never_overtakes_an_older_group(make_engine, model, prep):
    """The prompt shows summaries by the time they were stored: 3-4 merged before 1-2 would stand in front of it for good."""
    engine = make_engine(depth_target_ratio=0.3)
    _add_nodes(engine, 6)
    nodes = engine._summary_frontier_nodes()
    _seed(engine, nodes[2:4])
    assert _take_prepared(engine, any_depth=True) == (0, "no_prepared_merge")
    assert prep.status()["cached_merges"] == 1  # kept for the time after the older group
    with pytest.raises(SweepBudgetExhausted):  # the same check where a merge is stored
        engine._condense_summary_nodes(nodes[2:4], admit_uncached=lambda: "no_prepared_merge")
    _seed(engine, nodes[:2])
    assert _take_prepared(engine, any_depth=True) == (2, "no_prepared_merge") and model == []
    merged = [node.source_ids for node in engine._summary_frontier_nodes() if node.depth == 1]
    assert merged == [list(_ids(nodes[:2])), list(_ids(nodes[2:4]))]


def test_a_cover_note_is_no_older_summary():
    note, *nodes = [SummaryNode(node_id=index, summary=text, token_count=1) for index, text in enumerate(
        (COVER_NOTE_PREFIX + " rows 1-2", "a", "b", "c"), 1)]
    merge = leaf_prep.PreparedMerge(_ids(nodes[:2]), 0, "digest", "route", "text", 1, "model")
    assert leaf_prep.oldest_of_their_depth(merge, [note, *nodes])
    assert not leaf_prep.oldest_of_their_depth(merge, [nodes[2], *nodes[:2]])


@pytest.mark.parametrize("change", ["text", "route", "gone"])
def test_a_prepared_merge_that_no_longer_fits_is_dropped(make_engine, model, prep, change):
    engine = make_engine(depth_target_ratio=0.3)
    _add_nodes(engine, 2)
    _add_nodes(engine, 2, depth=1)
    deeper = [node for node in engine._summary_frontier_nodes() if node.depth == 1]
    _seed(engine, deeper, **{"text": {"source_digest": "other"}, "route": {"route_fingerprint": "other"}, "gone": {}}[change])
    if change == "gone":
        engine._dag.add_node(SummaryNode(session_id=engine._session_id, depth=2, summary="merged elsewhere", token_count=1500,
                                         source_ids=list(_ids(deeper)), source_type="nodes", created_at=9.0))
    assert _take_prepared(engine, any_depth=True) == (0, "no_prepared_merge")
    assert prep.status()["cached_merges"] == 0 and prep.status()["dropped_merges"] == 1 and model == []
