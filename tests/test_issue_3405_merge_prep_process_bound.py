"""Issue #3405: one LRU bound for all background merge-preparation state."""

from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import pytest

from hermes_lcm import escalation, leaf_prep
from hermes_lcm import engine as lcm_engine
from tests.test_787_slice1_background_leaf_prep import _view
from tests.test_prepared_merges_worker import MERGE_SUMMARY, MODEL, _add_nodes
from tests.test_prepared_merges_worker import make_engine as make_engine
from tests.test_prepared_merges_worker import model as model
from tests.test_prepared_merges_worker import prep as prep
from tests.test_prepared_merges_worker import worker as worker

CAP = 64


def _state_keys(prep):
    return tuple(
        set(memory)
        for memory in (prep._merges, prep._merge_plans, prep._level_three_merges)
    )


@pytest.fixture
def seeded(make_engine, worker, prep, monkeypatch):
    engine = make_engine()
    _add_nodes(engine)
    original = worker(engine, start=False)
    current = prep._current

    def summarize(*, text, provenance, **kwargs):
        provenance["model"] = MODEL
        return (text, 3) if "Frontier source 0" in text else (MERGE_SUMMARY, 1)

    monkeypatch.setattr(escalation, "summarize_with_escalation", summarize)
    # Synthetic keys reuse the same frontier. Real preparation still checks DB lifecycle state.
    monkeypatch.setattr(prep, "_current", lambda job, conn: conn is None or current(job, conn))

    def seed(index, *, db_path=original.db_path):
        job = original if index == 0 else replace(
            original, db_path=db_path, conversation_id=f"conv-{index}",
        )
        job = replace(job, merge_plan=leaf_prep._plan_merges(engine, job), tries=Counter())
        prep._prepare_merges(job, conn=None)
        return job

    return engine, original, seed


def _match(prep, engine, job):
    frontier = engine._summary_frontier_nodes()
    merge_ids = {node.node_id for node in job.merge_plan[1]}
    selected = [node for node in frontier if node.node_id in merge_ids]
    return selected, prep.matching_merge(*job.key, selected, frontier, job.config)


def test_process_bound_drops_all_state_and_counts_merges(prep, seeded):
    engine, _, seed = seeded
    oldest = seed(0)
    _, merge = _match(prep, engine, oldest)
    assert prep.cache_merge(*oldest.key, oldest.generation, replace(merge, source_ids=(101, 102)))
    jobs = [oldest, *(seed(index) for index in range(1, CAP + 3))]

    newest = {job.key for job in jobs[-CAP:]}
    assert _state_keys(prep) == (newest, newest, newest)
    assert prep.status()["cached_merges"] == CAP
    assert prep.counters["dropped_merges"] == 4


@pytest.mark.parametrize("use", ["plan", "match", "store", "publish"])
def test_recent_use_keeps_oldest_conversation(prep, seeded, use):
    engine, _, seed = seeded
    jobs = [seed(index) for index in range(CAP)]
    first, second = jobs[:2]
    if use == "plan":
        assert leaf_prep._plan_merges(engine, first) is first.merge_plan
    elif use == "match":
        assert _match(prep, engine, first)[1] is not None
    else:
        merge = next(iter(prep._merges[first.key].values()))
        if use == "store":
            assert prep.cache_merge(*first.key, first.generation, merge)
        else:
            prep.merge_published(*first.key, merge)

    newest = seed(CAP)
    merges, plans, markers = _state_keys(prep)
    assert second.key not in merges | plans | markers
    assert first.key in plans & markers
    assert (first.key in merges) == (use != "publish")
    assert newest.key in merges & plans & markers
    assert prep.counters["dropped_merges"] == 1


def test_under_and_at_cap_keeps_all_state(prep, seeded):
    _, _, seed = seeded
    keys = {seed(index).key for index in range(CAP - 1)}
    for index in (CAP - 1, CAP):
        assert len(keys) == index
        assert _state_keys(prep) == (keys, keys, keys)
        assert prep.status()["cached_merges"] == index
        assert prep.counters["dropped_merges"] == prep.counters["published_merges"] == 0
        if index < CAP:
            keys.add(seed(index).key)


def test_evicted_conversation_replans_and_publishes(prep, seeded, worker, monkeypatch):
    engine, _, seed = seeded
    old = seed(0)
    for index in range(1, CAP + 1):
        seed(index)
    assert old.key not in set.union(*_state_keys(prep))

    job = worker(engine, start=False)
    assert job.merge_plan == old.merge_plan
    assert job.merge_plan is not old.merge_plan
    prep._prepare(job)
    selected, merge = _match(prep, engine, job)
    assert merge is not None

    def unexpected_summary(**kwargs):
        pytest.fail("the foreground should publish the prepared merge")

    monkeypatch.setattr(lcm_engine, "summarize_with_escalation", unexpected_summary)
    assert engine._condense_summary_nodes(selected) == (3000, 1000, 1)
    assert not prep.has_cached_merge(*job.key)
    assert prep.counters["published_merges"] == 1
    assert [node.summary for node in engine._summary_frontier_nodes() if node.depth == 1] == [
        MERGE_SUMMARY,
    ]


def test_discard_frees_capacity_for_other_stores(prep, seeded, tmp_path):
    _, _, seed = seeded
    oldest_survivor = seed(0)
    discarded_store = str(tmp_path / "other.db")
    for index in range(1, CAP):
        seed(index, db_path=discarded_store)

    prep.discard(discarded_store)
    keys = {oldest_survivor.key}
    assert _state_keys(prep) == (keys, keys, keys)
    assert prep.counters["dropped_merges"] == CAP - 1
    keys.update(seed(index).key for index in range(1, CAP))
    assert _state_keys(prep) == (keys, keys, keys)
    assert prep.counters["dropped_merges"] == CAP - 1


def _plan_for_conversation(engine, original, index):
    job = replace(original, conversation_id=f"queued-{index}")
    return replace(job, merge_plan=leaf_prep._plan_merges(engine, job))


@pytest.fixture
def backlog(prep, make_engine, worker, monkeypatch):
    engine = make_engine()
    _add_nodes(engine)
    original = worker(engine, start=False)
    # Keep the actual enqueue path, without a worker draining the queue.
    monkeypatch.setattr(prep, "_worker", SimpleNamespace(is_alive=lambda: True))
    yield original, lambda index: _plan_for_conversation(engine, original, index)
    prep.discard(original.db_path)


def test_queued_plans_are_evicted_without_dropping_jobs(prep, backlog, monkeypatch):
    monkeypatch.setattr(leaf_prep, "_PER_PROCESS", 2 * CAP)  # apart from the queue's own bound (#1145)
    original, plan = backlog
    jobs = [original]
    assert leaf_prep._LeafPrep.enqueue(prep, original)
    for index in range(CAP + 2):
        job = plan(index)
        assert job.merge_plan
        assert leaf_prep._LeafPrep.enqueue(prep, job)
        jobs.append(job)

    assert list(prep._jobs) == [job.key for job in jobs]
    for job in jobs[:-CAP]:
        assert prep._jobs[job.key].merge_plan == ()
    assert {job.key for job in prep._jobs.values() if job.merge_plan} == {
        job.key for job in jobs[-CAP:]
    }


def test_enqueue_clears_a_plan_evicted_before_queueing(prep, backlog):
    original, plan = backlog
    assert original.merge_plan
    for index in range(CAP):
        plan(index)
    assert original.key not in prep._merge_recency

    assert leaf_prep._LeafPrep.enqueue(prep, original)
    assert prep._jobs[original.key].merge_plan == ()


def test_enqueue_clears_an_evicted_plan_after_cache_readmission(prep, backlog):
    job, plan = backlog
    assert job.merge_plan
    assert prep._merge_plans[job.key][1] is job.merge_plan
    sources = job.merge_plan[0]
    merge = leaf_prep.PreparedMerge(
        source_ids=tuple(source.node_id for source in sources),
        source_depth=sources[0].depth,
        source_digest=leaf_prep.merge_source_digest(sources),
        route_fingerprint=job.fingerprint,
        summary=MERGE_SUMMARY,
        level=1,
        model=MODEL,
    )
    for index in range(CAP):
        plan(index)
    assert job.key not in prep._merge_recency
    assert job.merge_plan

    # An earlier job can finish its merge after this job's plan was evicted.
    assert prep.cache_merge(*job.key, job.generation, merge)
    assert job.key in prep._merge_recency
    assert job.key not in prep._merge_plans
    recency = prep._merge_recency.copy()
    plans = prep._merge_plans.copy()
    expected_job = replace(job, merge_plan=())
    assert not prep._jobs

    assert leaf_prep._LeafPrep.enqueue(prep, job)
    assert not prep._jobs[job.key].merge_plan
    assert prep._jobs == {job.key: expected_job}
    assert prep._merge_recency == recency
    assert prep._merge_plans == plans
    assert prep._merges == {job.key: {merge.source_ids: merge}}
    assert not prep._level_three_merges


def test_enqueue_keeps_the_stored_plan_after_planning_again(prep, backlog):
    _, plan = backlog
    job = plan(0)
    stored = prep._merge_plans[job.key][1]
    assert stored
    assert job.merge_plan is stored
    assert leaf_prep._LeafPrep.enqueue(prep, job)
    assert prep._jobs[job.key].merge_plan is stored

    refreshed = plan(0)
    assert refreshed.merge_plan is stored
    assert leaf_prep._LeafPrep.enqueue(prep, refreshed)
    assert prep._jobs[job.key] is refreshed
    assert refreshed.merge_plan is prep._merge_plans[job.key][1]


def test_queued_jobs_keep_their_plans_at_and_below_cap(prep, backlog):
    original, plan = backlog
    jobs = (original, *(plan(index) for index in range(CAP - 1)))
    plans = {}
    for job in jobs:
        assert job.merge_plan
        plans[job.key] = job.merge_plan
        assert leaf_prep._LeafPrep.enqueue(prep, job)

        assert list(prep._jobs) == list(plans)
        for key, original_plan in plans.items():
            assert prep._jobs[key].merge_plan is original_plan


def test_worker_prepares_leaves_when_queued_merge_plan_is_evicted(
    prep, make_engine, worker, model, monkeypatch,
):
    monkeypatch.setattr(leaf_prep, "_MERGE_CONVERSATIONS_PER_PROCESS", 1)
    engine = make_engine(background_leaf_prep_max_calls=12)
    _add_nodes(engine)
    history = _view(110)
    engine.ingest(history)
    job = worker(engine, history, start=False, current_tokens=38_500)
    assert job.merge_plan

    # The worker cannot take the queued job until the eviction completes.
    with prep._condition:
        assert leaf_prep._LeafPrep.enqueue(prep, job)
        other = _plan_for_conversation(engine, job, 0)
        assert other.merge_plan
        assert job.key not in prep._merge_recency

    assert prep.wait_idle(10)
    assert len(prep.peek_leaf_chain(job)) == 2
    assert [call[0] for call in model] == ["leaf", "leaf"]
    assert prep.counters["prepared_merges"] == prep.counters["failed"] == 0
