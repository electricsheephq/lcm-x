"""Issue #3405: one LRU bound for all background merge-preparation state."""

from dataclasses import replace

import pytest

from hermes_lcm import escalation, leaf_prep
from hermes_lcm import engine as lcm_engine
from tests.test_prepared_merges_worker import MERGE_SUMMARY, MODEL, _add_nodes
from tests.test_prepared_merges_worker import make_engine as make_engine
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
        job = replace(job, merge_plan=leaf_prep._plan_merges(engine, job))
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
