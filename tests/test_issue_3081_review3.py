"""Regressions for the third review of larger hidden leaves (#3081)."""

from copy import deepcopy
import time

import pytest

from hermes_lcm import escalation, tokens
from tests.invariants.test_issue_3548_summary_text_order import _chat, engine_module, store_complete
from tests.test_issue_3081_larger_hidden_block import (
    N,
    SUMMARY,
    _compress,
    _prompt_sizes,
    _rows,
    _seed,
    _sources,
    clock as clock,
    make_engine as make_engine,
)


def test_reordered_retry_after_rebind(tmp_path, monkeypatch):
    monkeypatch.setattr(store_complete, "_SCAN_LIMIT", 8)
    engine, head, waiting, _ = _chat(tmp_path, words=60)
    asked = []

    def switch(**kwargs):
        asked.append((engine._session_id, kwargs["text"]))
        if len(asked) == 1:
            engine.on_session_start("T", conversation_id="other", context_length=200_000)
            engine.ingest(deepcopy(waiting[:2]))
            raise TimeoutError("timed out")
        return "Summary.", 1

    monkeypatch.setattr(engine_module, "summarize_with_escalation", switch)
    try:
        engine.compress([head, *deepcopy(waiting)], current_tokens=10_000)
        assert _sources(engine) == []
        assert [row["content"] for row in engine._store.get_session_messages("T")] == [
            row["content"] for row in waiting[:2]
        ]
        assert [session for session, _ in asked] == ["S"]
    finally:
        engine.shutdown()


def test_overshoot_selection_exhaustion(make_engine, clock, monkeypatch):
    make, _ = make_engine
    seen = []
    for chat, pace in (("control", None), ("changed", 1)):
        engine = make(pace=pace, summary_model=chat, threshold_full_sweep_enabled=True, foreground_hard_seconds=30)
        engine.on_session_start(chat, conversation_id=chat, context_length=200_000)
        rows = _rows(150)
        rows[69].update(role="tool", tool_call_id="gone", content=_rows(1, size=18_000)[0]["content"])
        host, ids = _seed(engine, rows, 115)
        scan = engine._identity_anchor_summary_input

        def slow(*args, **kwargs):
            clock.seconds += 6
            return scan(*args, **kwargs)

        monkeypatch.setattr(engine, "_identity_anchor_summary_input", slow)
        for _ in range(2):
            _compress(engine, host)
            leaves = _sources(engine)
            seen.append((chat, len(leaves), engine._sweep_budget_hold_active()))
            assert [sid for leaf in leaves for sid in leaf] == ids[:sum(map(len, leaves))]
            engine.note_turn_complete()
            clock.seconds += 700
    assert seen == [
        ("control", 1, False), ("control", 2, False),
        ("changed", 1, False), ("changed", 2, False),
    ]


def test_two_chats(make_engine, clock, monkeypatch):
    make, prompts = make_engine
    first = make(summary_model="shared")
    second = make(summary_model="shared", foreground_hard_seconds=22)
    second.on_session_start("second", conversation_id="second", context_length=200_000)
    first_view, _ = _seed(first, _rows(150), 105)
    second_view, second_ids = _seed(second, _rows(150), 105)

    def answer(*args, timeout, **kwargs):
        if _prompt_sizes(prompts) == [80]:
            clock.seconds += timeout
            raise TimeoutError("timed out")
        return SUMMARY

    prompts.side_effect = answer
    summarize = first._summarize_leaf_chunk_with_rescue
    pause = None

    def resume_after_other(*args, **kwargs):
        nonlocal pause
        _compress(second, second_view)
        assert _sources(second) == []
        pause = escalation.larger_input_paused_until["shared"]
        return summarize(*args, **kwargs)

    monkeypatch.setattr(first, "_summarize_leaf_chunk_with_rescue", resume_after_other)
    _compress(first, first_view)
    assert len(_sources(first)) == 1
    assert escalation.larger_input_paused_until.get("shared") == pause
    second.note_turn_complete()
    _compress(second, second_view)
    assert _sources(second) == [second_ids[:24]]
    assert _prompt_sizes(prompts) == [80, 24, 24]

    # A pause can also be replaced after a larger request is already in flight.
    clock.seconds += escalation._LARGER_INPUT_PAUSE_SECONDS
    second.note_turn_complete()
    prompts.reset_mock()

    def replace_pause(*args, **kwargs):
        nonlocal pause
        clock.seconds += 1
        escalation.pause_larger_input("shared")
        pause = escalation.larger_input_paused_until["shared"]
        return SUMMARY

    prompts.side_effect = replace_pause
    _compress(second, second_view)
    assert _prompt_sizes(prompts) == [80]
    assert escalation.larger_input_paused_until.get("shared") == pause


def test_route_changes_during_serialization(make_engine, clock, monkeypatch):
    make, prompts = make_engine
    engine = make(pace=None, summary_model="primary", summary_fallback_models=["fallback"])
    host, ids = _seed(engine, _rows(150), 115)
    breaker = engine._summary_circuit_breaker
    breaker.record_hang("primary", now=time.monotonic() - breaker.cooldown_seconds + 1)
    engine._foreground_estimates.leaf_seconds_per_token["fallback"] = [1 / N]
    original = engine._serialize_messages_with_clip

    def serialize(*args, **kwargs):
        clock.seconds += 2
        return original(*args, **kwargs)

    monkeypatch.setattr(engine, "_serialize_messages_with_clip", serialize)
    refused = set()

    def refuse_large(*args, model, **kwargs):
        if _prompt_sizes(prompts)[-1] > 24:
            refused.add(model)
            raise RuntimeError("context length exceeded")
        return SUMMARY

    prompts.side_effect = refuse_large
    _compress(engine, host)
    assert refused <= escalation.larger_input_paused_until.keys()
    assert _prompt_sizes(prompts) == [24]
    assert [call.kwargs["model"] for call in prompts.call_args_list] == ["primary"]
    assert _sources(engine) == [ids[:24]]

    # With primary still on cooldown throughout serialization, fallback gets the
    # size it paced and the pause for refusing it.
    engine.note_turn_complete()
    breaker.record_hang("primary")
    prompts.reset_mock()
    _compress(engine, host)
    assert _prompt_sizes(prompts) == [80, 24]
    assert refused == {"fallback"}
    assert refused <= escalation.larger_input_paused_until.keys()


def test_externalized_pace(make_engine, clock, monkeypatch, tmp_path):
    make, prompts = make_engine
    engine = make(
        pace=None, large_output_externalization_enabled=True,
        large_output_externalization_path=str(tmp_path / "payloads"),
    )
    rows = _rows(2)
    rows[0].update(role="assistant", tool_calls=[
        {"id": "call", "type": "function", "function": {"name": "read", "arguments": "{}"}},
    ])
    rows[1].update(role="tool", tool_call_id="call", content=_rows(1, size=30_000)[0]["content"])

    def answer(*args, **kwargs):
        clock.seconds += 10
        return SUMMARY

    prompts.side_effect = answer
    with monkeypatch.context() as foreground:
        foreground.setattr(engine, "_foreground_budget", engine._new_foreground_budget(), raising=False)
        engine._summarize_leaf_chunk_with_rescue(rows)
    sent = tokens.count_tokens(prompts.call_args.args[0])
    rate = engine._foreground_estimates.leaf_seconds_per_token[engine._primary_summary_route()][-1]
    assert sent < 2_000
    assert 10 / rate == pytest.approx(sent, rel=0.02)


def test_marker_for_a_removed_group(make_engine):
    make, prompts = make_engine
    observed = []
    for chat, pace in (("control", None), ("changed", 1)):
        engine = make(pace=pace)
        engine.on_session_start(chat, conversation_id=chat, context_length=200_000)
        rows = _rows(150)
        rows[0]["content"] = _rows(1, size=30_000)[0]["content"]
        rows[1].update(role="assistant", tool_calls=[
            {"id": "call", "type": "function", "function": {"name": "read", "arguments": "{}"}},
        ])
        rows[2].update(role="tool", tool_call_id="call", content=_rows(1, size=60_000)[0]["content"])
        host, ids = _seed(engine, rows, 115)
        prompts.reset_mock()
        _compress(engine, host)
        assert _sources(engine) == [ids[:1]]
        prompt = prompts.call_args.args[0]
        assert rows[0]["content"] not in prompt
        assert not engine._store_complete_larger
        observed.append(prompt)
    assert observed[0] == observed[1]
