"""Depth targeting through the real worker and fenced leaf publication."""

import logging
from collections import Counter
from types import SimpleNamespace

import pytest

from hermes_lcm import escalation, leaf_prep, tokens
from hermes_lcm.config import LCMConfig
from tests.test_787_slice1_background_leaf_prep import (
    CHUNK,
    WINDOW,
    _crossing_view,
    _engine,
    _leaf_sources,
    _turn_end,
)
from tests.test_787_slice1_background_leaf_prep import _isolated as _isolated
from tests.test_787_slice1_background_leaf_prep import provider as provider

TRIGGER, LOW_WATER, TAIL_CAP, DEPTH = 45_000, 39_000, 8_000, 32_000


@pytest.fixture
def run(tmp_path, provider):
    engines = []

    def start(*, fresh_tail_max_tokens=TAIL_CAP, **settings):
        engine = _engine(
            tmp_path / str(len(engines)),
            fresh_tail_max_tokens=fresh_tail_max_tokens,
            foreground_soft_seconds=150,
            foreground_hard_seconds=200,
            **settings,
        )
        engines.append(engine)
        return engine, _crossing_view(engine)

    yield start
    for engine in engines:
        engine.shutdown()


def _chain(engine):
    return leaf_prep.ready_chain(engine._store.db_path, "conv", 0)


@pytest.mark.parametrize("ratio", [0.0, 0.65, 0.70, 0.75])
def test_legacy_levels_and_job_parity(run, ratio):
    legacy = run()
    configured = run(depth_target_ratio=ratio)
    for engine, view in (legacy, configured):
        _turn_end(engine, view)
    assert _chain(legacy[0]) == _chain(configured[0]) and _chain(legacy[0])
    expected = (36_000, LOW_WATER)
    assert leaf_prep.levels(TRIGGER, WINDOW, CHUNK) == expected
    assert (
        leaf_prep.levels(TRIGGER, WINDOW, CHUNK, depth_target_ratio=ratio) == expected
    )


def test_deeper_job_resumes_after_cadence_and_stops_at_sixteen(
    run, provider, monkeypatch
):
    legacy, view = run()
    _turn_end(legacy, view)
    depth = 9_000
    engine, view = run(
        depth_target_ratio=depth / WINDOW,
        background_leaf_prep_max_calls=4,
        background_leaf_prep_window_s=60,
        summary_spend_backoff_seconds=60,
    )
    clock = SimpleNamespace(now=10.0)
    fake_time = SimpleNamespace(monotonic=lambda: clock.now)
    monkeypatch.setattr(escalation, "time", fake_time)
    calls_before = provider.on("lcm-leaf-prep")
    for advance, expected in ((0, 4), (59, 4), (2, 8), (61, 12), (61, 16), (61, 16)):
        clock.now += advance
        _turn_end(engine, view)
        calls = provider.on("lcm-leaf-prep") - calls_before
        assert len(_chain(engine)) == calls == expected
    assert len(_chain(legacy)) < len(_chain(engine))
    assert leaf_prep.levels(
        TRIGGER, WINDOW, CHUNK, depth_target_ratio=depth / WINDOW
    ) == (36_000, depth)


def test_pass_promotes_to_shared_low_water(run, provider, monkeypatch, caplog):
    legacy, view = run()
    _turn_end(legacy, view)
    observed = tokens.count_messages_tokens(view)
    baseline = tokens.count_messages_tokens(
        legacy.compress(view, current_tokens=observed)
    )
    engine, view = run(depth_target_ratio=DEPTH / WINDOW)
    _turn_end(engine, view)
    chain = _chain(engine)
    validated = []
    revalidate = engine._prepared_leaf_revalidation

    def track(leaf):
        check = revalidate(leaf)

        def checked(conn):
            check(conn)
            validated.append(leaf.covered_store_ids)

        return checked

    monkeypatch.setattr(engine, "_prepared_leaf_revalidation", track)
    with caplog.at_level(logging.INFO):
        result = engine.compress(view, current_tokens=observed)
    control = legacy._last_threshold_full_sweep
    depth = engine._last_threshold_full_sweep
    promoted = depth["promoted_leaves"]
    assert promoted > control["promoted_leaves"]
    assert validated == [leaf.covered_store_ids for leaf in chain[:promoted]]
    assert provider.on("MainThread") == 0
    assert depth["whole_prompt_tokens_after"] <= DEPTH <= baseline
    assert tokens.count_messages_tokens(result) <= baseline
    assert f"low_water={DEPTH} at_low_water=True" in caplog.text


@pytest.mark.parametrize(
    "cap, effective_cap", [(40_000, 40_000), (0, 30_000)], ids=["explicit", "auto"]
)
def test_tail_cap_above_depth_does_not_cut_promotion_short(
    run, provider, monkeypatch, caplog, cap, effective_cap
):
    depth = 20_000
    monkeypatch.setenv("LCM_FRESH_TAIL_MAX_TOKENS", str(cap))
    engine, view = run(
        depth_target_ratio=depth / WINDOW,
        fresh_tail_max_tokens=LCMConfig.from_env().fresh_tail_max_tokens,
    )
    assert engine._effective_fresh_tail_max_tokens() == effective_cap
    _turn_end(engine, view)
    chain = _chain(engine)
    with caplog.at_level(logging.INFO):
        engine.compress(view, current_tokens=tokens.count_messages_tokens(view))
    sweep = engine._last_threshold_full_sweep

    # The pass promotes the whole chain and stops at ordinary low water before the depth target.
    assert sweep["promoted_leaves"] == len(chain)
    assert 9 < len(chain) <= 16
    assert sorted(_leaf_sources(engine)) == [
        list(leaf.covered_store_ids) for leaf in chain
    ]
    assert sweep["stop_reason"] == "prepared_leaves_promoted"
    assert depth < sweep["whole_prompt_tokens_after"] <= LOW_WATER
    assert provider.on("MainThread") == 0
    assert f"low_water={depth} " in caplog.text


def test_publication_rejects_stale_deeper_suffix_without_losing_rows(run, _isolated):
    control, view = run(depth_target_ratio=DEPTH / WINDOW)
    _turn_end(control, view)
    legacy, view = run()
    _turn_end(legacy, view)
    index = len(_chain(legacy)) - 1
    changed = _chain(control)[index].covered_store_ids[1]
    control.compress(view, current_tokens=tokens.count_messages_tokens(view))
    assert _isolated.counters["rejected_coverage_digest_mismatch"] == 0

    engine, view = run(depth_target_ratio=DEPTH / WINDOW)
    _turn_end(engine, view)
    chain = _chain(engine)
    conn = engine._store.connection
    view[changed - 1]["content"] = view[changed - 1]["content"].replace(
        "alpha", "omega", 1
    )
    conn.execute(
        "UPDATE messages SET content = ? WHERE store_id = ?",
        (view[changed - 1]["content"], changed),
    )
    conn.commit()
    query = "SELECT store_id, session_id, role, content FROM messages ORDER BY store_id"
    before = list(conn.execute(query))
    assert _leaf_sources(engine) == []
    result = engine.compress(view, current_tokens=tokens.count_messages_tokens(view))

    assert list(conn.execute(query)) == before
    assert (
        _isolated.counters["rejected_coverage_digest_mismatch"]
        == len(chain) - index
        > 1
    )
    sweep = engine._last_threshold_full_sweep
    assert sweep["promoted_leaves"] == index
    # After rejecting the stale suffix, the pass stops at ordinary low water with the suffix raw.
    assert sweep["stop_reason"] == "prepared_leaves_promoted"
    assert sorted(_leaf_sources(engine)) == [
        list(leaf.covered_store_ids) for leaf in chain[:index]
    ]
    covered = {
        store_id for leaf in chain[:index] for store_id in leaf.covered_store_ids
    }
    assert changed not in covered
    raw = Counter(
        (role, content)
        for store_id, _, role, content in before
        if store_id not in covered
    )
    system = result[0]
    assert system["role"] == "system"
    assert system["content"].startswith(
        view[0]["content"]
        + "\n\n[Note: This conversation uses Lossless Context Management"
    )
    returned = Counter((message["role"], message["content"]) for message in result[1:])
    returned[("system", view[0]["content"])] += 1
    assert raw <= returned
