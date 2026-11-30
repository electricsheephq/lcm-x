"""Prepared leaf publication and foreground condensation with a synthetic route."""

import pytest

from hermes_lcm import leaf_prep
from hermes_lcm.tokens import count_messages_tokens
from tests.test_787_slice1_background_leaf_prep import (
    SUMMARY,
    _emission_crossing,
    _engine,
    _frontier,
    _merged,
    _turn_end,
    _view,
)
from tests.test_787_slice1_background_leaf_prep import _isolated as _isolated
from tests.test_787_slice1_background_leaf_prep import provider as provider
from tests.test_issue_605_foreground_budget import _depth_0_nodes
from tests.test_issue_605_foreground_budget import clock as clock


@pytest.fixture
def sweep(tmp_path, monkeypatch, provider, clock, caplog):
    caplog.set_level("INFO")
    monkeypatch.setattr(clock, "_real", lambda: 1000.0)
    engines = []

    def create(*, leaves=3, **config):
        engine = _engine(tmp_path / str(len(engines)), condensation_fanin=2, survival_fit=False,
                         embeddings_enabled=False, summary_prefix_target_tokens=100,
                         background_leaf_prep_max_calls=leaves, **config)
        engines.append(engine)
        _depth_0_nodes(engine, 6)
        assert engine._summary_frontier_tokens() > engine._config.summary_prefix_target_tokens
        return engine

    yield create
    for engine in engines:
        engine.shutdown()


def _prepare(engine, view, count):
    _turn_end(engine, view, tokens_now=55_000)
    chain = leaf_prep.ready_chain(engine._store.db_path, "conv", _frontier(engine))
    assert len(chain) == count
    return chain


def _trace(monkeypatch, provider, clock, *, seconds):
    events = []
    walls = iter(seconds) if isinstance(seconds, tuple) else None
    mark_promoted = leaf_prep.promoted

    def promoted(db_path, conversation, leaf):
        mark_promoted(db_path, conversation, leaf)
        events.append("promote")

    def summarize(prompt):
        events.append("leaf" if "user turn" in prompt else "condense")
        clock.offset += next(walls) if walls is not None else seconds
        return SUMMARY

    monkeypatch.setattr(leaf_prep, "promoted", promoted)
    provider.result = summarize
    return events


def test_two_slow_condensations_leave_no_call_budget_but_three_leaves_publish(
    sweep, monkeypatch, provider, clock, caplog, _isolated,
):
    engine = sweep()
    view = _view(110)
    chain = _prepare(engine, view, 3)
    engine._config.extraction_enabled = engine._config.assertion_extraction_enabled = True
    for hook in ("_run_pre_compaction_extraction", "_schedule_pre_compaction_assertions"):
        monkeypatch.setattr(engine, hook, lambda *_a, **_kw: pytest.fail("promotion started extraction"))
    events = _trace(monkeypatch, provider, clock, seconds=(25, 40))
    for _ in range(8):
        engine._foreground_estimates.record_call(engine._primary_summary_route(), 25)
    samples_before = engine._foreground_estimates.calls.copy()

    result = engine.compress(view, current_tokens=55_000)

    assert _isolated.counters["promoted"] == 3
    assert _frontier(engine) == chain[-1].covered_end
    assert "LCM promoted 3 prepared leaves" in caplog.text
    assert events == ["promote", "promote", "promote", "condense", "condense"]
    assert clock.offset == 65
    route = engine._primary_summary_route()
    assert engine._foreground_estimates.calls == {**samples_before, route: [25] * 7 + [40]}
    assert result != view


def test_no_ready_chain_keeps_base_calls_and_result(sweep, monkeypatch, provider, clock):
    view = _view(110)
    outputs = []
    for enabled in (True, False):
        clock.offset = 0
        engine = sweep(background_leaf_prep_enabled=enabled)
        engine.ingest(view)
        events = _trace(monkeypatch, provider, clock, seconds=(25, 40))
        for _ in range(8):
            engine._foreground_estimates.record_call(engine._primary_summary_route(), 25)
        outputs.append(engine.compress(view, current_tokens=55_000))
        assert events == ["condense", "condense"]
        assert engine._last_threshold_full_sweep["leaf_passes"] == 0
    assert outputs[0] == outputs[1] == view


def test_step_deadline_prevents_the_next_promotion(sweep, monkeypatch, provider, clock, _isolated):
    engine = sweep()
    view = _view(110)
    chain = _prepare(engine, view, 3)
    events = _trace(monkeypatch, provider, clock, seconds=0)
    mark_promoted = leaf_prep.promoted

    def advance_after_publication(*args):
        mark_promoted(*args)
        # The second promotion starts beyond the 60 s call target. The third would exceed even the step deadline.
        clock.offset = 75 if events.count("promote") == 1 else 121

    monkeypatch.setattr(leaf_prep, "promoted", advance_after_publication)
    engine.compress(view, current_tokens=55_000)

    assert _isolated.counters["promoted"] == 2
    assert _frontier(engine) == chain[1].covered_end
    assert events == ["promote", "promote"]
    assert leaf_prep.ready_chain(engine._store.db_path, "conv", _frontier(engine)) == chain[2:]
    assert engine._last_threshold_full_sweep["stop_reason"] == "time_budget_exhausted"


@pytest.mark.parametrize("route_closes", [False, True], ids=["route-open", "route-closes"])
def test_refused_chain_preserves_foreground_fallback(sweep, monkeypatch, provider, clock, caplog, _isolated, route_closes):
    engine = sweep()
    view = _emission_crossing(engine)
    monkeypatch.setattr(leaf_prep, "host_unit_boundary", lambda previous, following: bool(
        previous and following and previous.get("role") == following.get("role") == "assistant"
    ))
    chain = _prepare(engine, view, 3)
    events = _trace(monkeypatch, provider, clock, seconds=1)
    if route_closes:
        engine._config.survival_fit = True
        monkeypatch.setattr(engine, "_summary_route_available", lambda: not events)

    merged = _merged(engine, view)
    result = engine.compress(merged, current_tokens=count_messages_tokens(view))

    assert events[0] == "condense"
    if route_closes:
        assert events == ["condense"]
        assert engine._last_threshold_full_sweep["stop_reason"] == "summary_route_unavailable"
        assert _frontier(engine) == 0 and result == merged
    else:
        assert "leaf" in events
        assert result != merged
    assert _isolated.counters["rejected_host_unit_split"] == len(chain)
    assert _isolated.counters["promoted"] == 0
    assert "LCM prepared leaf promotion rejected: reason=host_unit_split leaves=3" in caplog.messages


@pytest.mark.parametrize(("ratio", "stop_reason"), [(0.0, "prepared_leaves_promoted"), (0.74, "depth_target_reached")])
def test_promotion_stop_points(sweep, monkeypatch, provider, clock, ratio, stop_reason, _isolated):
    engine = sweep(leaves=8, depth_target_ratio=ratio, proactive_recall_enabled=False)
    view = _view(110)
    chain = _prepare(engine, view, 8)
    events = _trace(monkeypatch, provider, clock, seconds=0)

    engine.compress(view, current_tokens=engine.threshold_tokens + 1)

    promoted = _isolated.counters["promoted"]
    assert 0 < promoted < len(chain)
    assert events[:promoted] == ["promote"] * promoted
    assert events[promoted:] and set(events[promoted:]) == {"condense"}
    status = engine._last_threshold_full_sweep
    assert status["stop_reason"] == stop_reason
    assert status["leaf_passes"] == promoted


def test_promotion_then_pre_leaf_condensation_then_foreground_leaf(sweep, monkeypatch, provider, clock):
    engine = sweep(leaves=1)
    view = _view(110)
    _prepare(engine, view, 1)
    events = _trace(monkeypatch, provider, clock, seconds=5)

    engine.compress(view, current_tokens=55_000)

    first_leaf = events.index("leaf")
    assert events[:first_leaf] == ["promote"] + ["condense"] * (first_leaf - 1)
    assert first_leaf > 1
    status = engine._last_threshold_full_sweep
    assert status["pre_leaf_condensation_passes"] == first_leaf - 1
    assert status["leaf_passes"] >= 2
