"""#3081, the readers' fourth round: an overshoot of the larger walk is that model's larger try for the day.

Both readers found a pass that walks twice and makes no request: Codex with a slow count of each row (no leaf in two
passes), Claude with a model that stopped answering (the hold was skipped on every pass). After an overshoot the next
pass walks once, at the usual size, as main does.
"""

from hermes_lcm import escalation, store_complete
from tests.test_issue_3081_larger_hidden_block import (
    _compress,
    _rows,
    _seed,
    _sources,
    clock as clock,
    make_engine as make_engine,
)


def _overshooting_chat(make, chat, **config):
    engine = make(pace=1.0, summary_model=chat, **config)
    engine.on_session_start(chat, conversation_id=chat, context_length=200_000)
    rows = _rows(150)
    rows[69].update(role="tool", tool_call_id="gone", content=_rows(1, size=18_000)[0]["content"])
    host, ids = _seed(engine, rows, 115)
    return engine, host, ids


def _walks(engine, monkeypatch):
    seen = []
    walk = engine._identity_anchor_summary_input

    def counted(*args, **kwargs):
        seen.append(kwargs.get("hidden_budget"))
        return walk(*args, **kwargs)

    monkeypatch.setattr(engine, "_identity_anchor_summary_input", counted)
    return seen


def test_after_an_overshoot_the_next_pass_walks_once(make_engine, monkeypatch):
    make, _ = make_engine
    engine, host, ids = _overshooting_chat(make, "model-a")
    seen = _walks(engine, monkeypatch)
    _compress(engine, host)
    assert seen[:2] == [seen[0], None] and seen[0] is not None  # the larger walk, then the usual one
    assert "model-a" in escalation.larger_input_paused_until
    first = list(_sources(engine))
    engine.note_turn_complete()
    seen.clear()
    _compress(engine, host)
    assert seen and all(limit is None for limit in seen)
    stored = [sid for leaf in _sources(engine) for sid in leaf]
    assert stored == ids[:len(stored)] and len(_sources(engine)) > len(first)


def test_a_slow_count_still_makes_progress_after_an_overshoot(make_engine, clock, monkeypatch):
    make, prompts = make_engine
    engine, host, ids = _overshooting_chat(make, "model-b", threshold_full_sweep_enabled=True, foreground_hard_seconds=30)
    count = store_complete.count_message_tokens

    def slow_count(row):
        clock.seconds += 0.13
        return count(row)

    monkeypatch.setattr(store_complete, "count_message_tokens", slow_count)
    _compress(engine, host)
    assert "model-b" in escalation.larger_input_paused_until
    engine.note_turn_complete()
    clock.seconds += 700
    _compress(engine, host)
    assert len(_sources(engine)) >= 1
    stored = [sid for leaf in _sources(engine) for sid in leaf]
    assert stored == ids[:len(stored)]
