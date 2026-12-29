"""#3439: missing background work cannot buy extra time on the user's turn."""
import pytest

from hermes_lcm.config import LCMConfig
from hermes_lcm.tokens import count_messages_tokens
from tests.test_787_slice1_background_leaf_prep import (
    _crossing_view, _engine, _isolated as _isolated, provider as provider,
)
from tests.test_depth_catchup import _case, _compress, install_provider as install_provider
from tests.test_depth_target_ratio import (
    SUMMARY, _leaves, _stored_row_hashes, _sweep, _view,
    _pin_lcm_char_counter as _pin_lcm_char_counter, clock as clock, make_engine as make_engine,
)
from tests.test_issue_671_stub_first_exit import exit_engine, summaries as summaries, tool_view
from tests.test_promote_before_condensation import _prepare, _trace

PREP = dict(background_leaf_prep_enabled=True, background_merge_prep_enabled=True)


def _check(engine, before, view, result):
    assert result and result[-2:] == view[-2:]
    assert _stored_row_hashes(engine) == before
    covered = [source for node in _leaves(engine) for source in node.source_ids]
    assert len(covered) == len(set(covered))
    calls = [call["id"] for row in result for call in row.get("tool_calls", [])]
    assert calls == [row["tool_call_id"] for row in result if row["role"] == "tool"]
    for source, row in zip(before, view, strict=True):
        if row["role"] != "system" and source not in covered:
            assert any(shown["role"] == row["role"] and (
                shown.get("tool_call_id") == row["tool_call_id"] if row["role"] == "tool"
                else row["content"] in shown["content"]) for shown in result)
    if covered:
        assert any("Earlier turns." in row["content"] for row in result)


@pytest.mark.parametrize("system", [True, False])
@pytest.mark.parametrize("seconds", [37, 25])
def test_empty_preparation_keeps_ordinary_admission(make_engine, monkeypatch, install_provider, system, seconds):
    view = _view(8, with_tools=True)[0 if system else 1:]
    calls = []
    for settings in ({}, PREP):
        engine, _ = _case(make_engine, monkeypatch, "depth" if settings else None, view=view, **settings)
        before = _stored_row_hashes(engine)
        provider = install_provider(engine, *((seconds, SUMMARY),) * 8)
        result = _compress(engine, view)
        _check(engine, before, view, result)
        assert _leaves(engine)
        calls.append((provider.calls, _sweep(engine)["stop_reason"]))
    assert calls[1] == calls[0]


@pytest.mark.parametrize("system", [True, False])
def test_ordinary_free_exit_never_pays_for_depth(make_engine, summaries, system):
    view = tool_view()[0 if system else 1:]
    engine = exit_engine(make_engine, temporal_rollups_enabled=False, depth_target_ratio=120 / 200_000, **PREP)
    engine.ingest(view)
    before = _stored_row_hashes(engine)
    result = engine.compress(view, current_tokens=count_messages_tokens(view))
    assert not summaries
    _check(engine, before, view, result)
    assert _sweep(engine)["stop_reason"] == "stub_first_exit"
    assert not _sweep(engine)["depth_target_met"]


@pytest.mark.parametrize("shipped", [24_000, 40_000])
def test_larger_preparation_pieces_keep_the_free_exit(make_engine, monkeypatch, summaries, shipped):
    # At 150k a prompt between 110k and 126k after stubbing fits with 24k pieces, but not with 40k.
    monkeypatch.setattr(LCMConfig, "leaf_chunk_tokens", shipped)  # it stays so when 40k becomes the default
    view = tool_view(pairs=13, prefix=_view(73)[1:])
    for settings in (dict(leaf_chunk_tokens=24_000), dict(PREP, depth_target_ratio=.60, leaf_chunk_tokens=40_000)):
        engine = make_engine(temporal_rollups_enabled=False, fresh_tail_pressure_yield_enabled=False, **settings)
        engine.threshold_tokens = 150_000
        engine.ingest(view)
        before = _stored_row_hashes(engine)
        assert count_messages_tokens(view) >= engine.threshold_tokens
        result = _compress(engine, view)
        assert not summaries
        assert 110_000 < count_messages_tokens(result) <= 126_000
        _check(engine, before, view, result)


@pytest.mark.parametrize("system", [True, False])
def test_one_ready_piece_still_leaves_one_ordinary_call(tmp_path, monkeypatch, clock, provider, system):
    engine = _engine(tmp_path, **PREP, depth_target_ratio=.3, background_leaf_prep_max_calls=1,
                     proactive_recall_enabled=False)
    try:
        view = _crossing_view(engine)[0 if system else 1:]
        _prepare(engine, view, 1)
        before = _stored_row_hashes(engine)
        events = _trace(monkeypatch, provider, clock, seconds=37)
        result = _compress(engine, view)
        _check(engine, before, view, result)
        assert events == ["promote", "leaf"]
        assert _sweep(engine)["stop_reason"] == "soft_target_reached"
    finally:
        engine.shutdown()
