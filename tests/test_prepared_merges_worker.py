"""Worker-side prepared merges with synthetic DAGs and offline model calls."""

import hashlib
import re
import sqlite3
import threading
import time
from dataclasses import FrozenInstanceError, replace

import pytest

from hermes_lcm import compaction, escalation, leaf_prep, tokens
from hermes_lcm import engine as lcm_engine
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryNode
from tests.test_787_slice1_background_leaf_prep import _view


FOCUS = "synthetic focus"
MODEL = "fixture-model"
LEAF_SUMMARY = "Earlier turns.\nExpand for details about: turns"
MERGE_SUMMARY = "merge " * 665 + "........."  # 3999 characters, 1000 tokens


@pytest.fixture
def prep(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    state = leaf_prep._LeafPrep()
    monkeypatch.setattr(leaf_prep, "_LEAF_PREP", state)
    for module in (tokens, lcm_engine, leaf_prep, compaction, escalation):
        monkeypatch.setattr(module, "count_tokens", tokens._fallback_token_estimate)
    return state


@pytest.fixture
def make_engine(tmp_path, prep):
    engines = []

    def make(**settings):
        config = LCMConfig(**{
            "database_path": str(tmp_path / f"store-{len(engines)}.db"),
            "background_leaf_prep_enabled": True,
            "background_merge_prep_enabled": True,
            "condensation_fanin": 2,
            "context_threshold": 0.75,
            "embeddings_enabled": False,
            "fresh_tail_count": 2,
            "l3_truncate_tokens": 2,
            "large_output_externalization_enabled": False,
            "leaf_chunk_tokens": 2000,
            "summary_model": MODEL,
            "summary_prefix_target_tokens": 2500,
            "survival_fit": False,
            "temporal_rollups_enabled": False,
            "threshold_full_sweep_enabled": True,
            **settings,
        })
        engine = lcm_engine.LCMEngine(config=config)
        engines.append(engine)
        engine.on_session_start("S", platform="telegram", context_length=60_000, conversation_id="conv")
        return engine

    yield make

    assert prep.wait_idle(10)
    for engine in engines:
        engine.shutdown()


def _add_nodes(engine, count=4, *, depth=0, size=1500):
    for index in range(count):
        engine._dag.add_node(SummaryNode(
            session_id=engine._session_id, depth=depth, summary=f"Frontier source {index} " + "word " * 1200,
            token_count=size, source_token_count=2 * size, created_at=index + 1,
            earliest_at=index + 10, latest_at=index + 11,
        ))


def _ids(nodes):
    return tuple(node.node_id for node in nodes)


@pytest.fixture
def worker(prep, monkeypatch):
    enqueue = prep.enqueue
    jobs = []
    monkeypatch.setattr(prep, "enqueue", lambda job: jobs.append(job) or True)

    def run(engine, history=(), *, start=True, current_tokens=55_000):
        engine.last_prompt_tokens = current_tokens
        assert leaf_prep.enqueue_after_turn(engine, history)
        job = jobs.pop()
        if start:
            assert enqueue(job)
            assert prep.wait_idle(10)
        return job

    return run


@pytest.fixture
def model(monkeypatch):
    calls = []

    def invoke(prompt, max_tokens, model="", timeout=None, reasoning_effort=""):
        kind = "merge" if "Frontier source" in prompt else "leaf"
        calls.append((kind, prompt, max_tokens, model, timeout, reasoning_effort, threading.current_thread().name))
        return MERGE_SUMMARY if kind == "merge" else LEAF_SUMMARY

    monkeypatch.setattr(escalation, "_invoke_summary_llm", invoke)
    return calls


def _sweep(engine, target=2500):
    return engine._run_threshold_sweep_condensation(
        target_tokens=target, pass_budget=5, deadline=float("inf"), focus_topic=FOCUS,
    )


def _frontier(engine):
    return engine._lifecycle.get_by_conversation("conv").current_frontier_store_id


@pytest.mark.parametrize(("shape", "expected"), [
    ("routine", [1, 2, 3]),
    ("pressure", [4, 5, 6]),
    ("partial", [1, 2]),
    ("none", []),
])
def test_extracted_selection(make_engine, monkeypatch, shape, expected):
    engine = make_engine(condensation_fanin=3, survival_fit=True)
    depths = {"routine": [0, 0, 0, 1, 1, 1], "pressure": [0, 0, 0, 1, 1, 1],
              "partial": [0, 0, 1], "none": [0, 1]}[shape]
    nodes = [
        SummaryNode(node_id=index, depth=depth, summary="word " * 1200, token_count=1200 + depth)
        for index, depth in enumerate(depths, 1)
    ]
    monkeypatch.setattr(engine, "_summary_frontier_nodes", lambda: nodes)
    monkeypatch.setattr(engine, "_survival_ceiling", lambda: 100 if shape == "pressure" else None)
    assert [node.node_id for node in engine._select_threshold_sweep_condensation_group()] == expected
    assert [node.node_id for node in engine._select_sweep_condensation_group(nodes)] == expected


@pytest.mark.parametrize(("configured", "ratio", "window", "threshold", "chunk", "expected"), [
    (123, 0.1, 60_000, 45_000, 20_000, 123),
    (0, 0.1, 60_000, 45_000, 20_000, 6000),
    (0, 0, 60_000, 45_000, 20_000, 11_250),
    (0, 0.1, 0, 0, 20_000, 20_000),
    (0, 0.1, 1, 1, 20_000, 1),
])
def test_extracted_target(make_engine, configured, ratio, window, threshold, chunk, expected):
    engine = make_engine(
        summary_prefix_target_tokens=configured, summary_prefix_target_ratio=ratio, leaf_chunk_tokens=chunk,
    )
    engine.context_length, engine.threshold_tokens = window, threshold
    assert engine._summary_sweep_target_tokens() == expected


def test_extracted_summary_arguments(make_engine, monkeypatch, worker):
    engine = make_engine(
        summary_model="primary", summary_fallback_models=["fallback"], summary_reasoning_effort="low",
        l2_budget_ratio=0.25, l3_truncate_tokens=42, custom_instructions="Keep facts.",
        summary_prompt_version=2, summary_timeout_ms=12_000,
    )
    nodes = [
        SummaryNode(session_id=engine._session_id, depth=1, summary=summary, token_count=1500)
        for summary in ["one", "two"]
    ]
    for node in nodes:
        node.node_id = engine._dag.add_node(node)
    calls = []

    def summarize(**kwargs):
        calls.append(dict(kwargs, provenance=dict(kwargs["provenance"])))
        return "Condensed", 1

    monkeypatch.setattr(lcm_engine, "summarize_with_escalation", summarize)
    monkeypatch.setattr(escalation, "summarize_with_escalation", summarize)
    monkeypatch.setattr(engine, "_derive_auto_focus_topic", lambda _: "topic")
    expected = dict(
        text="one\n\n---\n\ntwo", source_tokens=3000, token_budget=1200, depth=2,
        model="primary", fallback_models=["fallback"], reasoning_effort="low",
        l2_budget_ratio=0.25, l3_truncate_tokens=42, focus_topic="topic",
        custom_instructions="Keep facts.", prompt_version=2, verbatim_small_source=True,
    )
    assert lcm_engine._condensation_summary_args(nodes, engine._config, "topic") == expected
    worker(engine)
    background, = calls
    assert {key: background[key] for key in expected} == expected
    assert background.keys() - expected.keys() == {"circuit_breaker", "spend_guard", "provenance", "timeout",
                                                    "route_key_prefix"}
    assert background["circuit_breaker"] is engine._summary_circuit_breaker
    assert background["route_key_prefix"] == leaf_prep.ROUTE_KEY_PREFIX
    assert background["timeout"] == 12
    assert isinstance(background["spend_guard"], leaf_prep._PrepCall)
    engine._config.background_merge_prep_enabled = False
    assert engine._condense_summary_nodes(nodes, focus_topic="topic", deadline=float("inf")) is not None
    assert calls[1:] == [dict(
        **expected, circuit_breaker=engine._summary_circuit_breaker, spend_guard=engine._summary_spend_guard,
        timeout=12, provenance={}, deadline=float("inf"),
    )]


def test_two_planned_groups_match_pass_and_publish(make_engine, worker, model, prep, monkeypatch):
    candidate, baseline = make_engine(), make_engine(background_merge_prep_enabled=False)
    for engine in (candidate, baseline):
        _add_nodes(engine)
        monkeypatch.setattr(engine, "_derive_auto_focus_topic", lambda _: FOCUS)
    selected = []
    select = baseline._select_threshold_sweep_condensation_group

    def select_baseline():
        group = select()
        selected.append(_ids(group))
        return group

    monkeypatch.setattr(baseline, "_select_threshold_sweep_condensation_group", select_baseline)
    monkeypatch.setattr(lcm_engine.time, "time", lambda: 10_000.0)
    job = worker(candidate)
    assert len(job.merge_plan) == prep.status()["cached_merges"] == prep.status()["prepared_merges"] == 2
    assert _ids(job.merge_plan[0]) == _ids(candidate._select_threshold_sweep_condensation_group())
    with pytest.raises(FrozenInstanceError):
        job.merge_plan[0][0].summary = "mutated"
    assert vars(job.merge_plan[0][0]).keys() == {"node_id", "depth", "summary", "token_count"}
    assert [(call[0], call[-1]) for call in model] == [("merge", "lcm-leaf-prep")] * 2
    assert lcm_engine.count_tokens(MERGE_SUMMARY) == 1000
    assert _sweep(baseline) == (2, "summary_prefix_target_reached")
    assert list(map(_ids, job.merge_plan)) == selected
    assert _sweep(candidate) == (2, "summary_prefix_target_reached")
    assert len(model) == 4  # two worker calls plus the two baseline foreground calls
    assert [call[1:-1] for call in model[:2]] == [call[1:-1] for call in model[2:]]
    assert prep.status()["cached_merges"] == 0
    assert prep.status()["published_merges"] == 2
    actual, expected = candidate._summary_frontier_nodes(), baseline._summary_frontier_nodes()
    assert actual == expected
    assert [candidate._dag.get_node_provenance(node.node_id) for node in actual] == [
        baseline._dag.get_node_provenance(node.node_id) for node in expected
    ]


def test_a1_foreground_node_receipt(make_engine, model, monkeypatch):
    engine = make_engine(background_merge_prep_enabled=False)
    _add_nodes(engine)
    monkeypatch.setattr(lcm_engine.time, "time", lambda: 10_000.0)
    assert _sweep(engine) == (2, "summary_prefix_target_reached")
    nodes = engine._summary_frontier_nodes()
    receipt = [(vars(node), engine._dag.get_node_provenance(node.node_id)) for node in nodes]
    assert hashlib.sha256(repr(receipt).encode()).hexdigest() == (
        "6afd36164cfbf939fea3245c82dbdb8969fb6404be409dd1d7c5bc889b06986f"
    )


def _prepare_two_leaves(engine, worker, prep, history):
    engine.ingest(history)
    job = worker(engine, history, current_tokens=38_500)
    assert len(prep.peek_leaf_chain(job)) == 2
    engine._config.background_merge_prep_enabled = True
    return job


def test_plan_with_prepared_leaves_matches_compress(make_engine, worker, model, prep, monkeypatch):
    engine = make_engine(background_merge_prep_enabled=False)
    _add_nodes(engine)
    history = _view(110)
    _prepare_two_leaves(engine, worker, prep, history)
    model.clear()
    job = worker(engine, history, current_tokens=38_500)
    assert len(job.merge_plan) == prep.status()["cached_merges"] == 2
    assert [call[0] for call in model] == ["merge", "merge"]
    selected = []
    select = engine._select_threshold_sweep_condensation_group

    def select_after_promotion():
        assert prep.status()["promoted"] == 2
        group = select()
        selected.append(_ids(group))
        return group

    monkeypatch.setattr(engine, "_select_threshold_sweep_condensation_group", select_after_promotion)
    model.clear()
    engine.compress(history, current_tokens=55_000)
    assert selected == list(map(_ids, job.merge_plan))
    assert not [call for call in model if call[0] == "merge"]
    assert prep.status()["published_merges"] == 2


def test_cached_leaves_lift_projection_without_refreshing_cache(make_engine, worker, model, prep):
    engine = make_engine(summary_prefix_target_tokens=6001)
    _add_nodes(engine)
    assert worker(engine, start=False).merge_plan == ()
    history = _view(25)
    engine._config.background_merge_prep_enabled = False
    leaf_job = _prepare_two_leaves(engine, worker, prep, history)
    other = make_engine(background_merge_prep_enabled=False)
    _prepare_two_leaves(other, worker, prep, history)
    before = tuple(prep._cache.items()), prep.counters.copy()
    assert _frontier(engine) == leaf_job.frontier
    job = worker(engine, history, start=False)
    assert len(job.merge_plan) == 1
    assert (tuple(prep._cache.items()), prep.counters.copy()) == before


@pytest.mark.parametrize(("nodes", "planned"), [(4, 2), (10, 4)])
def test_plan_stops_at_simulated_merge_or_cache_bound(make_engine, worker, nodes, planned):
    engine = make_engine(summary_prefix_target_tokens=1)
    _add_nodes(engine, nodes)
    assert len(worker(engine, start=False).merge_plan) == planned


def test_plan_stops_at_simulated_leaf(make_engine, worker, prep, model):
    engine = make_engine(background_merge_prep_enabled=False, summary_prefix_target_tokens=1)
    _add_nodes(engine, 3)
    history = _view(25)
    _prepare_two_leaves(engine, worker, prep, history)
    assert len(worker(engine, history, start=False).merge_plan) == 1


@pytest.mark.parametrize("reason", ["merge-off", "leaf-off", "at-target", "under-target"])
def test_empty_plan(make_engine, worker, model, monkeypatch, reason):
    engine = make_engine(
        background_leaf_prep_enabled=reason != "leaf-off",
        background_merge_prep_enabled=reason != "merge-off",
        summary_prefix_target_tokens={"at-target": 6000, "under-target": 6001}.get(reason, 2500),
    )
    _add_nodes(engine)
    if reason.endswith("-off"):
        def unexpected_frontier():
            pytest.fail("disabled merge planning read the frontier")

        monkeypatch.setattr(engine, "_summary_frontier_nodes", unexpected_frontier)
    assert worker(engine).merge_plan == ()
    assert model == []


def test_planning_preserves_enqueue_conditions(make_engine, worker, model, monkeypatch, prep):
    engine = make_engine()
    monkeypatch.setattr(engine, "_summary_frontier_nodes", lambda: pytest.fail("read below enqueue threshold"))
    engine.last_prompt_tokens = 1
    assert not leaf_prep.enqueue_after_turn(engine, [])
    assert prep.status()["jobs_enqueued"] == 0
    assert not model


def _change_binding(job, column, value):
    # Both callers supply one of the fixed lifecycle column names below.
    with sqlite3.connect(job.db_path) as conn:
        conn.execute(f"UPDATE lcm_lifecycle_state SET {column} = ? WHERE conversation_id = ?",
                     (value, job.conversation_id))


@pytest.mark.parametrize("gate", [
    "turn", "pass", "quota", "single-aux", "route", "foreground-guard", "background-guard",
    "call-slot", "generation", "binding", "frontier",
])
def test_merge_gates_after_leaf_step(make_engine, prep, worker, model, monkeypatch, gate):
    engine = make_engine()
    _add_nodes(engine)
    prepare_on = prep._prepare_on

    def close_gate(job, conn):
        prepare_on(job, conn)
        if gate == "turn":
            prep.mark_turn("other-session", "turn", active=True)
        elif gate == "pass":
            prep._compressing += 1
        elif gate == "quota":
            prep._quota_until[job.hermes_home, job.db_path] = float("inf")
        elif gate == "single-aux":
            monkeypatch.setattr(leaf_prep, "hermes_auxiliary_compression_max_concurrency", lambda _: 1)
        elif gate == "route":
            def unavailable(model, fallbacks, breaker, *, prune):
                assert not prune
                assert breaker is job.breaker
                return False

            monkeypatch.setattr(escalation, "summary_route_available", unavailable)
        elif gate == "foreground-guard":
            monkeypatch.setattr(job.foreground_guard, "remaining", lambda: leaf_prep._MIN_FOREGROUND_SLOTS - 1)
        elif gate == "background-guard":
            guard = prep._guard(job)
            assert leaf_prep._merge_call_available(guard)
            monkeypatch.setattr(guard, "allows", lambda: False)
        elif gate == "call-slot":
            assert prep._call_slot.acquire(blocking=False)
        elif gate == "generation":
            prep.discard(job.db_path)
        elif gate == "binding":
            _change_binding(job, "current_session_id", "new-session")
        elif gate == "frontier":
            _change_binding(job, "current_frontier_store_id", job.frontier + 1)

    monkeypatch.setattr(prep, "_prepare_on", close_gate)
    assert len(worker(engine).merge_plan) == 2
    assert not model
    assert prep.status()["prepared_merges"] == prep.status()["failed"] == 0


@pytest.mark.parametrize("gate", ["quota", "single-aux", "generation"])
def test_prepare_early_returns_end_the_whole_job(make_engine, worker, prep, model, monkeypatch, gate):
    engine = make_engine()
    _add_nodes(engine)
    job = worker(engine, start=False)
    assert len(job.merge_plan) == 2
    if gate == "quota":
        prep._quota_until[job.hermes_home, job.db_path] = float("inf")
    elif gate == "single-aux":
        monkeypatch.setattr(leaf_prep, "hermes_auxiliary_compression_max_concurrency", lambda _: 1)
    else:
        prep.discard(job.db_path)
    monkeypatch.setattr(prep, "_prepare_on", lambda *_: pytest.fail("leaf step ran past early return"))
    monkeypatch.setattr(prep, "_prepare_merges", lambda *_: pytest.fail("merge step ran past early return"))
    prep._prepare(job)
    assert not model


@pytest.mark.parametrize("limit", [3, 8])
def test_leaves_first_and_shared_limit(make_engine, worker, prep, model, caplog, limit):
    caplog.set_level("INFO", logger=leaf_prep.__name__)
    view = _view(25)
    plans, chains = [], []
    for enabled in (False, True):
        engine = make_engine(background_merge_prep_enabled=enabled, background_leaf_prep_max_calls=limit)
        _add_nodes(engine)
        engine.ingest(view)
        model.clear()
        caplog.clear()
        job = worker(engine, view, current_tokens=38_500)
        plans.append(job.merge_plan)
        chains.append(prep.peek_leaf_chain(job))
        merge_count = 2 if limit == 8 else 0
        kinds = ["leaf", "leaf"] + (["merge"] * merge_count if enabled else [])
        assert [call[0] for call in model] == kinds
        info = [rec.message for rec in caplog.records if rec.levelname == "INFO"]
        log_kinds = [line.split()[2] for line in info if "preparation call:" in line]
        assert log_kinds == kinds
        for index, line in enumerate((line for line in info if "merge preparation call:" in line), 1):
            assert re.fullmatch(
                rf"LCM background merge preparation call: conversation=conv group={index} sources=2 "
                r"source_tokens=3000 summary_tokens=1000 seconds=\d+\.\d+ outcome=accepted",
                line,
            )
    assert not plans[0] and len(plans[1]) == 2
    assert chains[0] == chains[1] and len(chains[1]) == 2
    assert prep.status()["prepared_merges"] == merge_count


@pytest.mark.parametrize(("turns", "leaves", "merges"), [(0, 0, 5), (40, 3, 4)])
def test_merge_uses_available_calls_with_leaf_reserve(make_engine, worker, prep, model, turns, leaves, merges):
    engine = make_engine(summary_prefix_target_tokens=1)
    _add_nodes(engine, 10)
    history = _view(turns) if turns else []
    if history:
        engine.ingest(history)
    job = worker(engine, history, start=False, current_tokens=39_500)
    assert len(job.merge_plan) == 4
    if not turns:
        # Include a fifth group with durable sources beyond the planner's four-group cap.
        fifth = tuple(leaf_prep._MergeSource(node.node_id, node.depth, node.summary, node.token_count)
                      for node in engine._summary_frontier_nodes()[-2:])
        assert not set(_ids(fifth)).intersection(node.node_id for group in job.merge_plan for node in group)
        job = replace(job, merge_plan=(*job.merge_plan, fifth))
    prep._prepare(job)
    assert [call[0] for call in model] == ["leaf"] * leaves + ["merge"] * merges
    assert prep._guard(job).remaining() == 8 - leaves - merges


@pytest.mark.parametrize("limit", [1, 2])
def test_merge_reserve_stops_escalated_attempts(make_engine, worker, prep, monkeypatch, limit):
    engine = make_engine(background_leaf_prep_max_calls=limit, summary_fallback_models=["fixture-fallback"])
    _add_nodes(engine)
    attempts = []

    def no_summary(prompt, max_tokens, *, model, **kwargs):
        attempts.append(model)
        return ""

    monkeypatch.setattr(escalation, "_invoke_summary_llm", no_summary)
    job = worker(engine)
    assert attempts == [MODEL] * (limit - 1)
    assert prep._guard(job).remaining() == 1
    assert prep.status()["failed"] == prep.status()["cached_merges"] == 0


@pytest.mark.parametrize(
    ("limit", "already_used", "merges"),
    [
        pytest.param(8, 5, 1, id="three-calls-left"),
        pytest.param(8, 7, 0, id="one-call-left"),
        pytest.param(1, 0, 0, id="limit-one"),
        pytest.param(2, 0, 1, id="limit-two"),
    ],
)
def test_planned_merge_respects_leaf_reserve(make_engine, worker, prep, model, limit, already_used, merges):
    engine = make_engine(background_leaf_prep_max_calls=limit)
    _add_nodes(engine, count=2)
    job = worker(engine, start=False)
    assert len(job.merge_plan) == 1
    guard = prep._guard(job)
    for _ in range(already_used):
        assert guard.try_record_call()

    prep._prepare(job)

    assert [call[0] for call in model] == ["merge"] * merges
    assert prep.status()["prepared_merges"] == merges
    assert guard.remaining() == limit - already_used - merges


def test_admitted_merge_cannot_retry_with_only_one_call_left(make_engine, worker, prep, monkeypatch):
    engine = make_engine(background_leaf_prep_max_calls=8, summary_fallback_models=["fixture-fallback"])
    _add_nodes(engine)
    attempts = []

    def no_summary(prompt, max_tokens, *, model, **kwargs):
        attempts.append(model)
        return ""

    monkeypatch.setattr(escalation, "_invoke_summary_llm", no_summary)
    job = worker(engine, start=False)
    guard = prep._guard(job)
    for _ in range(6):
        assert guard.try_record_call()

    prep._prepare(job)

    assert attempts == [MODEL]
    assert guard.remaining() == 1
    assert prep.status()["failed"] == prep.status()["cached_merges"] == 0


def test_admitted_merge_leaves_leaf_step_first_and_full_window_holds_job(make_engine, worker, prep, model):
    engine = make_engine(background_leaf_prep_max_calls=8)
    _add_nodes(engine)
    history = _view(25)
    engine.ingest(history)
    job = worker(engine, history, start=False, current_tokens=38_500)
    assert len(job.merge_plan) == 2
    guard = prep._guard(job)
    for _ in range(4):
        assert guard.try_record_call()

    prep._prepare(job)

    assert [call[0] for call in model] == ["leaf", "leaf", "merge"]
    assert prep.status()["held_by_spend_guard"] == 0
    assert guard.remaining() == 1
    assert guard.try_record_call()  # fill the reserved slot before another job
    assert guard.remaining() == 0
    prep._prepare(job)

    assert [call[0] for call in model] == ["leaf", "leaf", "merge"]
    assert prep.status()["held_by_spend_guard"] == 1


def test_level_three_is_remembered_and_later_groups_continue(make_engine, worker, prep, monkeypatch):
    engine = make_engine()
    _add_nodes(engine)
    calls = []

    def summarize(*, text, **kwargs):
        calls.append(text)
        if "Frontier source 0" in text:
            return text, 3
        if len(calls) == 2:
            raise lcm_engine.LeafPrepUnavailable("synthetic pause on the second group")
        return MERGE_SUMMARY, 1

    monkeypatch.setattr(escalation, "summarize_with_escalation", summarize)
    first = worker(engine)
    assert len(first.merge_plan) == len(calls) == 2
    assert "Frontier source 0" in calls[0] and "Frontier source 2" in calls[1]
    assert prep.status()["cached_merges"] == 0
    second = worker(engine)
    assert second.merge_plan == first.merge_plan
    assert calls[2:] == [calls[1]]
    assert list(prep._merges[first.key]) == [_ids(first.merge_plan[1])]

    head, *rest = engine._summary_frontier_nodes()
    changed = replace(head, summary=head.summary + " changed source", token_count=head.token_count + 4)
    monkeypatch.setattr(engine, "_summary_frontier_nodes", lambda: [changed, *rest])
    third = worker(engine)
    assert _ids(third.merge_plan[0]) == _ids(first.merge_plan[0])
    assert len(calls) == 4 and "changed source" in calls[-1]
    assert prep.status()["cached_merges"] == 1


def test_cached_groups_are_skipped(make_engine, worker, prep, model):
    engine = make_engine()
    _add_nodes(engine)
    first = worker(engine)
    assert len(model) == 2 and prep.status()["cached_merges"] == 2
    second = worker(engine)
    assert first.merge_plan == second.merge_plan
    assert len(model) == 2 and prep.status()["prepared_merges"] == 2


def test_cached_group_is_kept_when_later_siblings_fill_cache(make_engine, worker, prep, model):
    engine = make_engine(summary_prefix_target_tokens=1)
    _add_nodes(engine, 8)
    job = worker(engine, start=False)
    assert len(job.merge_plan) == 4
    prep._prepare(replace(job, merge_plan=job.merge_plan[:1]))
    first_ids = _ids(job.merge_plan[0])
    cached = prep._merges[job.key][first_ids]
    for stale_ids in [(101, 102), (103, 104), (105, 106)]:
        assert prep.cache_merge(job.db_path, job.conversation_id, job.generation,
                                replace(cached, source_ids=stale_ids))
    assert next(iter(prep._merges[job.key])) == first_ids
    prep._prepare(job)
    assert len(model) == 4
    assert list(prep._merges[job.key]) == list(map(_ids, job.merge_plan))


@pytest.mark.parametrize("movement", ["frontier", "generation"])
def test_moved_during_call_is_not_cached(make_engine, worker, prep, model, monkeypatch, movement):
    engine = make_engine()
    _add_nodes(engine)
    path = str(engine._store.db_path)
    invoke = escalation._invoke_summary_llm

    def move(*args, **kwargs):
        if movement == "generation":
            prep.discard(path)
        else:
            with sqlite3.connect(path) as conn:
                conn.execute("UPDATE lcm_lifecycle_state SET current_frontier_store_id = 42 WHERE conversation_id = 'conv'")
        return invoke(*args, **kwargs)

    monkeypatch.setattr(escalation, "_invoke_summary_llm", move)
    assert len(worker(engine).merge_plan) == 2
    assert len(model) == 1
    assert prep.status()["cached_merges"] == prep.status()["prepared_merges"] == 0


@pytest.mark.parametrize("turn_started", [True, False])
def test_merge_step_ends_on_turn_race_or_unexpected_error(make_engine, worker, prep, model, monkeypatch, turn_started):
    engine = make_engine()
    _add_nodes(engine)
    summarize = escalation.summarize_with_escalation
    starts = []

    def enter_summary(**kwargs):
        starts.append(kwargs["text"])
        if not turn_started:
            raise RuntimeError("synthetic merge summary error")
        prep.mark_turn("other-session", "turn", active=True)
        return summarize(**kwargs)

    monkeypatch.setattr(escalation, "summarize_with_escalation", enter_summary)
    job = worker(engine)
    assert len(job.merge_plan) == 2 and len(starts) == 1
    assert not model
    assert prep.status()["failed"] == int(not turn_started)
    assert prep.status()["cached_merges"] == 0


def test_merge_quota_stop_is_shared_with_next_leaf_job(make_engine, worker, prep, caplog, monkeypatch):
    engine = make_engine(summary_fallback_models=["fixture-fallback"])
    _add_nodes(engine)
    caplog.set_level("INFO", logger=leaf_prep.__name__)
    calls = []

    def quota(prompt, *args, **kwargs):
        calls.append(prompt)
        error = RuntimeError("synthetic quota stop")
        error.status_code = 429
        raise error

    monkeypatch.setattr(escalation, "_invoke_summary_llm", quota)
    job = worker(engine)
    assert prep._quota_until[job.hermes_home, job.db_path] > time.monotonic()
    assert prep.status()["failed"] == prep.status()["cached_merges"] == 0
    view = _view(25)
    engine.ingest(view)
    worker(engine, view)
    assert len(calls) == 1
    assert sum("merge preparation call:" in line and "outcome=quota_stop" in line for line in caplog.messages) == 1
    assert not any("leaf preparation call:" in line for line in caplog.messages)


def test_off_scripted_call_log(make_engine, worker, model, caplog):
    engine = make_engine(background_merge_prep_enabled=False)
    _add_nodes(engine)
    caplog.set_level("INFO", logger=leaf_prep.__name__)
    for turns, prompt_tokens in [(1, 2000), (12, 38_500), (25, 38_500)]:
        history = _view(turns)
        engine.ingest(history)
        if turns == 1:
            engine.last_prompt_tokens = prompt_tokens
            assert not leaf_prep.enqueue_after_turn(engine, history)
        else:
            worker(engine, history, current_tokens=prompt_tokens)
    lines = [re.sub(r"seconds=\d+\.\d+", "seconds=<elapsed>", line)
             for line in caplog.messages if "preparation call:" in line]
    assert [call[0] for call in model] == ["leaf", "leaf"]
    assert len(lines) == len(model)
    signature = hashlib.sha256(repr((model, lines)).encode()).hexdigest()
    assert signature == "376a61909e1856c89d2fc87027b967477c16a6ebf9d76e100369eb84da486162"


def test_unchanged_enqueue_uses_no_selections_with_2000_nodes(make_engine, worker, monkeypatch):
    engine = make_engine(survival_fit=LCMConfig.survival_fit)
    _add_nodes(engine, 2000)
    select = engine._select_sweep_condensation_group
    read = engine._summary_frontier_nodes
    selections = reads = 0

    def count_selection(nodes):
        nonlocal selections
        selections += 1
        return select(nodes)

    def count_read():
        nonlocal reads
        reads += 1
        return read()

    monkeypatch.setattr(engine, "_select_sweep_condensation_group", count_selection)
    monkeypatch.setattr(engine, "_summary_frontier_nodes", count_read)
    first = worker(engine, start=False)
    assert reads == 1 and selections > 0 and first.merge_plan
    selections = 0
    assert worker(engine, start=False).merge_plan is first.merge_plan
    assert reads == 2 and selections == 0


def test_plan_rechecks_changed_inputs_and_generation(make_engine, worker, prep, model, monkeypatch):
    engine = make_engine()
    _add_nodes(engine)
    select = engine._select_sweep_condensation_group
    selections = []

    def count_selection(nodes):
        selections.append(_ids(nodes))
        return select(nodes)

    monkeypatch.setattr(engine, "_select_sweep_condensation_group", count_selection)
    first = worker(engine, start=False)
    prep.discard(first.db_path)
    selections.clear()
    assert worker(engine, start=False).merge_plan == first.merge_plan
    assert selections  # same inputs, new generation

    history = _view(25)
    engine._config.background_merge_prep_enabled = False
    _prepare_two_leaves(engine, worker, prep, history)
    selections.clear()
    worker(engine, history, start=False)
    assert selections and selections[0][-2:] == (0, 0)

    _add_nodes(engine, 2)
    selections.clear()
    worker(engine, history, start=False)
    assert selections

    engine._config.summary_prefix_target_tokens -= 1
    selections.clear()
    worker(engine, history, start=False)
    assert selections
