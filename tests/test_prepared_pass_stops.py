"""#3439: with leaves and merges prepared between turns and a depth target, a pass doesn't wait for the model."""

import random

import pytest

from hermes_lcm import compaction, leaf_prep, tokens
from hermes_lcm.dag import CondensationPublicationRejected, SummaryNode
from tests.test_787_slice1_background_leaf_prep import SUMMARY, _crossing_view, _frontier, _turn_end, _view
from tests.test_787_slice1_background_leaf_prep import _isolated as _isolated
from tests.test_787_slice1_background_leaf_prep import provider as provider
from tests.test_prepared_merges_pass_side import _seed
from tests.test_promote_before_condensation import _prepare, _trace
from tests.test_promote_before_condensation import clock as clock
from tests.test_promote_before_condensation import sweep as sweep

ON = dict(background_merge_prep_enabled=True, depth_target_ratio=0.3, proactive_recall_enabled=False)


def _set_target(engine, times):
    """The summary block's target, so that the six old summaries are this many times as large."""
    engine._config.summary_prefix_target_tokens = max(1, int(engine._summary_frontier_tokens() / times))


def _rows(engine):
    return engine._store.connection.execute(
        "SELECT store_id, session_id, conversation_id, role, content, tool_calls, tool_call_id FROM messages ORDER BY store_id"
    ).fetchall()


def _compress(engine, view, **options):
    return engine.compress(view, current_tokens=tokens.count_messages_tokens(view), **options)


@pytest.fixture
def ready(sweep, monkeypatch, provider, clock):
    def make(leaves=7, times=1.5, prepared=None, **settings):
        engine = sweep(leaves=leaves, **{**ON, **settings})
        _set_target(engine, times)
        view = _crossing_view(engine)
        monkeypatch.setattr(leaf_prep, "_plan_merges", lambda *_: ())  # merges are seeded by the tests that need them
        chain = _prepare(engine, view, leaves if prepared is None else prepared)
        return engine, view, chain, _trace(monkeypatch, provider, clock, seconds=0)
    return make


def test_a_pass_with_prepared_leaves_ends_without_a_call(ready, caplog):
    engine, view, chain, events = ready(leaves=8)
    call = {"id": "tail-call", "type": "function", "function": {"name": "read", "arguments": "{}"}}
    view[-1:-1] = [{"role": "assistant", "content": "", "tool_calls": [call]},
                   {"role": "tool", "content": "fixture result", "tool_call_id": call["id"]}]
    engine.ingest(view)
    before = _rows(engine)
    ids = {row[4]: row[0] for row in before if row[4]}

    result = _compress(engine, view)

    assert events == ["promote"] * len(chain)
    assert _rows(engine) == before
    covered = {row_id for leaf in chain for row_id in leaf.covered_store_ids}
    kept = [(row["role"], row["content"]) for row in view[1:] if ids.get(row["content"]) not in covered]
    assert [(row["role"], row["content"]) for row in result][-len(kept):] == kept
    assert result[-3]["tool_calls"] == [call] and result[-2]["tool_call_id"] == call["id"]
    status = engine._last_threshold_full_sweep
    line = leaf_prep.levels(engine.threshold_tokens, engine.context_length, engine._working_leaf_chunk_tokens(0))[1]
    assert status["stop_reason"] == "prepared_leaves_promoted" and status["status"] == "completed"
    assert status["depth_target_met"] is False and status["prepared_stop_line_tokens"] == line
    assert status["depth_target_tokens"] < tokens.count_messages_tokens(result) <= line
    assert not engine.should_compress(prompt_tokens=tokens.count_messages_tokens(result))
    assert f"low_water={int(line)} at_low_water=True" in caplog.text
    assert "LCM compaction ended on prepared summaries" in caplog.text and "depth target missed" not in caplog.text


@pytest.mark.parametrize("off", [
    {"background_merge_prep_enabled": False}, {"depth_target_ratio": 0.0}, {"background_leaf_prep_enabled": False}, {},
    {"later_merge": True},
], ids=["no-merge-prep", "no-depth-target", "no-leaf-prep", "nothing-prepared", "only-merges-out-of-turn-prepared"])
def test_the_rule_changes_nothing_elsewhere(sweep, monkeypatch, provider, clock, off):
    """The same chat with the rule and without it: calls, list, stored rows and summaries, status."""
    seen, later_merge = [], off.get("later_merge", False)
    off = {key: value for key, value in off.items() if key != "later_merge"}
    for rule in (True, False):
        clock.offset = 0
        engine = sweep(leaves=7, **{**ON, **off})
        _set_target(engine, 1.5)
        view = _crossing_view(engine)
        if off:
            engine.last_prompt_tokens = 55_000
            engine.ingest(view)
            engine._prepare_leaves_after_turn(view)
            assert leaf_prep._LEAF_PREP.wait_idle(30)
        else:
            engine.ingest(view)
        if later_merge:
            for index in range(2):
                engine._dag.add_node(SummaryNode(
                    session_id="S", depth=1, summary=f"deeper {index}", token_count=1000, source_token_count=2000,
                    source_ids=[], source_type="messages", created_at=float(index)))
            nodes = engine._summary_frontier_nodes()
            _seed(engine, [node for node in nodes if node.depth == 0][4:6])
            _seed(engine, [node for node in nodes if node.depth == 1])
        with monkeypatch.context() as patch:
            if not rule:
                patch.setattr(engine, "_runs_on_prepared_work", lambda *_: False)
            events = _trace(patch, provider, clock, seconds=1)
            result = _compress(engine, view)
        nodes = [(node.node_id, node.depth, node.summary, node.source_ids) for node in engine._summary_frontier_nodes()]
        status = {key: value for key, value in engine._last_threshold_full_sweep.items() if key != "duration_ms"}
        seen.append({"calls": list(events), "list": result, "rows": [tuple(row) for row in _rows(engine)], "summaries": nodes,
                     "status": status})
    assert seen[0] == seen[1]
    assert {"leaf", "condense"} & set(seen[0]["calls"]) or off == {"depth_target_ratio": 0.0}


@pytest.mark.parametrize(("times", "merged"), [(1.5, False), (3.5, True), (6, True)])
def test_a_due_merge_waits_only_while_the_block_is_small(ready, times, merged):
    engine, view, chain, events = ready(times=times)
    _compress(engine, view)
    assert events[:len(chain)] == ["promote"] * len(chain)
    assert ("condense" in events) is merged and "leaf" not in events
    frontier, target = engine._summary_frontier_tokens(), engine._summary_sweep_target_tokens()
    assert frontier > target if not merged else frontier <= compaction._DUE_MERGE_WAITS_BELOW * target
    if not merged:
        assert engine._last_threshold_full_sweep["stop_reason"] == "prepared_leaves_promoted"


def test_one_prepared_leaf_and_one_fitting_call_stop_even_above_the_low_water(ready):
    engine, view, chain, events = ready(leaves=1, times=0.9)
    before = _rows(engine)
    result = _compress(engine, view)
    # Reaching low water would cost another call. No survival cut is needed to return this list.
    assert events == ["promote", "leaf"]
    status = engine._last_threshold_full_sweep
    assert status["stop_reason"] == "soft_target_reached" and status["leaf_passes"] == 2
    assert _rows(engine) == before and result[-2:] == view[-2:]
    assert all(f"node {node.node_id})]" in str(result) for node in engine._summary_frontier_nodes())


def test_prepared_merges_are_used_and_bring_the_pass_under_the_line(ready, caplog):
    """Three leaves alone leave the prompt above the line; the two merges behind them close the gap."""
    engine, view, chain, events = ready(leaves=3)
    nodes = engine._summary_frontier_nodes()
    _seed(engine, nodes[:2])
    _seed(engine, nodes[2:4])
    _compress(engine, view)
    assert events[:3] == ["promote"] * 3 and "condense" not in events
    assert leaf_prep.status()["published_merges"] == 2
    assert "LCM compaction work: merges_made=0 merges_ready=2 " in caplog.text


@pytest.mark.parametrize(("failure", "reason"), [
    (RuntimeError("disk full"), "condensation_error"),
    *((CondensationPublicationRejected(name), name) for name in ("source_missing", "source_wrong_depth", "source_already_claimed")),
], ids=lambda value: value if isinstance(value, str) else "")
def test_a_prepared_merge_that_cannot_be_stored_makes_the_pass_partial(ready, monkeypatch, failure, reason):
    engine, view, chain, events = ready(leaves=8)
    _seed(engine, engine._summary_frontier_nodes()[:2])
    add = engine._dag.add_node

    def fail(node, *args, **options):
        if node.depth:
            raise failure
        return add(node, *args, **options)

    monkeypatch.setattr(engine._dag, "add_node", fail)
    _compress(engine, view)
    assert events == ["promote"] * len(chain)
    status = engine._last_threshold_full_sweep
    assert (status["stop_reason"], status["status"]) == (reason, "partial")
    assert "prepared_stop_line_tokens" not in status and leaf_prep.status()["published_merges"] == 0


def test_prepared_merges_that_reach_the_depth_target_say_so(ready, monkeypatch):
    """The leaves alone end just above the target. The merge that is stored after them brings the estimate under it."""
    estimates, target = [], None
    for merges in (0, 0, 1):
        engine, view, chain, events = ready(leaves=8, times=1.9)
        reached = engine._depth_target_reached
        monkeypatch.setattr(engine, "_depth_target_reached", lambda state, estimate=None, reached=reached: (
            estimates.append(state.estimated_active_tokens + state.depth_load_addend) or reached(state, estimate)))
        if target is not None:
            engine._config.depth_target_ratio = target / engine.context_length
        if merges:
            _seed(engine, engine._summary_frontier_nodes()[:2])
        _compress(engine, view)
        status = engine._last_threshold_full_sweep
        assert events == ["promote"] * len(chain)
        assert (status["stop_reason"], status["depth_target_met"]) == (
            ("depth_target_reached", True) if merges else ("prepared_leaves_promoted", False))
        target = target or estimates[-1] - 10
    assert leaf_prep.status()["published_merges"] == 1


def test_a_time_stop_keeps_its_own_reason(ready, monkeypatch, clock):
    engine, view, chain, events = ready(leaves=8)
    publish = leaf_prep.promoted

    def slow(*args):
        publish(*args)
        if len(events) == 7:
            clock.offset = 211

    monkeypatch.setattr(leaf_prep, "promoted", slow)
    _compress(engine, view)
    assert events == ["promote"] * 7
    status = engine._last_threshold_full_sweep
    assert (status["stop_reason"], status["status"]) == ("time_budget_exhausted", "partial")
    assert leaf_prep.ready_chain(engine._store.db_path, "conv", _frontier(engine)) == chain[7:]


@pytest.mark.parametrize(("change", "expected"), [
    ({}, True), ({"forced": True}, False), ({"forced": True, "typed_on_prepared": True}, True), ({"explicit_focus_topic": True}, False), ({"promoted_leaves": 0}, False),
    ({"prep_enabled": False}, False), ({"depth_target_tokens": 0}, False),
])
def test_which_passes_the_rule_is_for(ready, change, expected):
    engine, *_ = ready()
    state = compaction._CompressionState(**{"promoted_leaves": 1, "prep_enabled": True, "depth_target_tokens": 1, **change})
    assert engine._runs_on_prepared_work(state) is expected


@pytest.mark.parametrize(("chain", "force"), [(True, False), (True, True), (False, False)])
def test_where_merges_of_any_depth_are_taken(ready, monkeypatch, chain, force):
    engine, view, prepared, events = ready()
    if not chain:
        leaf_prep.reject(engine._store.db_path, "conv", prepared, "host_unit_split")
    run, enough, steps, savings = engine._run_threshold_sweep_condensation, engine._prepared_work_is_enough, [], []
    monkeypatch.setattr(engine, "_run_threshold_sweep_condensation", lambda **options: (
        options.get("cached_only") and steps.append(options.get("any_depth", False))) or run(**options))
    monkeypatch.setattr(engine, "_prepared_work_is_enough", lambda state, saved=0: (
        savings.append(saved) or enough(state, saved=saved)))
    nodes = engine._summary_frontier_nodes()
    _seed(engine, nodes[:2])
    _compress(engine, view, force=force)
    assert steps and set(steps) == {chain}
    assert len(steps) == (2 if chain else 1)
    assert max(savings) > 0  # what the prepared merge saved counts before the estimate has it


def test_a_compaction_with_a_topic_goes_on(ready):
    engine, view, chain, events = ready()
    _compress(engine, view, focus_topic="the plan")
    assert "prepared_stop_line_tokens" not in engine._last_threshold_full_sweep
    assert {"leaf", "condense"} & set(events)


@pytest.mark.parametrize(("target", "recall", "saved", "enough"), [
    (10_000, 0, 0, True), (10_000, 1_001, 0, False), (10_000, 1_001, 1, True), (10_000, 0, -5_000, True),
    (90_000, 40_000, 0, True),
])
def test_what_is_low_enough(ready, target, recall, saved, enough):
    """The line is the low water, or the depth target when that is higher; what recall may add counts."""
    engine, view, chain, events = ready()
    engine._config.proactive_recall_enabled, engine._config.proactive_recall_budget_tokens = bool(recall), recall
    line = leaf_prep.levels(engine.threshold_tokens, engine.context_length, engine._working_leaf_chunk_tokens(0))[1]
    state = compaction._CompressionState(
        promoted_leaves=1, prep_enabled=True, depth_target_tokens=target, estimated_active_tokens=int(line) - 1_000)
    assert engine._prepared_work_is_enough(state, saved=saved) is enough
    assert state.prep_stop_line == (max(line, target) if enough else 0)


@pytest.mark.parametrize("seed", range(6))
def test_summaries_stay_in_time_order_when_the_background_fails(sweep, provider, clock, seed):
    """Any background call can fail, any number of times. After every compaction each depth reads from old to new."""
    chance = random.Random(seed)
    engine = sweep(leaves=64, **ON)
    engine._config.summary_prefix_target_tokens = 2_500
    engine._summary_circuit_breaker.failure_threshold = 1_000  # single failures, not a closed route
    down = [False]

    def answer(prompt):
        if down[0] and chance.random() < 0.25:
            raise RuntimeError("HTTP 503 upstream")
        return ("piece " * 300 if prompt.count("alpha beta") > 60 else "merge " * 400) + SUMMARY

    def first_leaf(node):
        return node.node_id if node.source_type == "messages" else min(
            first_leaf(engine._dag.get_node(source)) for source in node.source_ids)

    provider.result, view = answer, _crossing_view(engine)
    for turn in range(8):
        down[0] = True
        _turn_end(engine, view, tokens_now=tokens.count_messages_tokens(view))
        down[0] = False
        view = list(_compress(engine, view))
        for depth in {node.depth for node in engine._summary_frontier_nodes()}:
            order = [first_leaf(node) for node in engine._summary_frontier_nodes() if node.depth == depth]
            assert order == sorted(order), (turn, depth)
        clock.offset += 700
        more = 0
        while tokens.count_messages_tokens(view) <= engine.threshold_tokens:
            more += 1
            view += [{**row, "content": f"turn {turn}, message {more}: {row['content']}"} for row in _view(1)[1:]]
    assert leaf_prep.status()["published_merges"] >= 5
