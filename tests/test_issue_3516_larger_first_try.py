"""#3516 with #3081: previews in the turn stay under the budget of a larger first try, which is sized to time and window."""
import pytest

from tests.date_settings import PLAIN_SUMMARIES

from hermes_lcm import engine as engine_module, escalation, summary_input_clip, survival_fit, tokens
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from tests.test_issue_1409_background_previews import _group
from tests.test_issue_3081_larger_hidden_block import N, SUMMARY, _rows, _seed, _sources
from tests.test_issue_3516_previews_in_the_turn import _payload, _previews
from tests.test_issue_904_hidden_only_no_growth import _compress

B = 80_000


@pytest.fixture(autouse=True)
def offline_counts(monkeypatch):
    monkeypatch.setattr(survival_fit, "_host_estimate", lambda messages: None)
    monkeypatch.setattr(tokens, "count_tokens", lambda text: len(text) // 4 if text else 0)
    monkeypatch.setattr(summary_input_clip, "count_tokens", tokens.count_tokens)
    escalation.larger_input_paused_until.clear()
    yield
    escalation.larger_input_paused_until.clear()


def _run(path, monkeypatch, *, hidden=84, refuse_text_above=None, slow=None, pace=1.0):
    monkeypatch.setenv("HERMES_HOME", str(path))
    calls, budgets, rendered = [], [], []
    real_serialize = engine_module._serialize_leaf_input

    def serialize(*args, **kwargs):
        out = real_serialize(*args, **kwargs)
        rendered.append(tokens.count_tokens(out[0]))  # the source text that the summary model is given
        return out
    real_rescue = engine_module.summarize_leaf_chunk_with_rescue

    def rescue(*args, **kwargs):
        budgets.append(kwargs.get("hidden_summary_budget"))
        return real_rescue(*args, **kwargs)

    def reply(prompt, max_tokens, *args, **kwargs):
        size = tokens.count_tokens(prompt)
        calls.append((size, len(_previews(prompt)), rendered[-1]))
        if refuse_text_above is not None and rendered[-1] > refuse_text_above:
            raise RuntimeError("context_length_exceeded")
        if slow is not None and budgets[-1] and size * slow > budgets[-1] / 0.8:  # four fifths of the time left
            raise TimeoutError("timed out")
        return SUMMARY

    monkeypatch.setattr(engine_module, "summarize_leaf_chunk_with_rescue", rescue)
    monkeypatch.setattr(engine_module, "_serialize_leaf_input", serialize)
    monkeypatch.setattr(escalation, "_invoke_summary_llm", reply)
    engine = LCMEngine(config=LCMConfig(
        database_path=str(path / "lcm.db"), context_threshold=0.001, fresh_tail_count=8, fresh_tail_max_tokens=0,
        leaf_chunk_tokens=N, dynamic_leaf_chunk_enabled=False, dynamic_leaf_chunk_max=N,
        threshold_full_sweep_enabled=False, incremental_max_depth=0, l3_truncate_tokens=50, survival_fit=False,
        fresh_tail_pressure_yield_enabled=False, embeddings_enabled=False, temporal_rollups_enabled=False,
        empty_lifecycle_gc_enabled=False, **PLAIN_SUMMARIES,
    ), hermes_home=str(path))
    try:
        engine.on_session_start("session", conversation_id="chat", context_length=200_000)
        engine.context_length = 200_000
        route = engine._primary_summary_route()
        engine._foreground_estimates.record_call(route, pace)
        getattr(engine._foreground_estimates, "leaf_seconds_per_token", {})[route] = [pace / N]
        users, history = _rows(125), []
        for i, row in enumerate(users):
            history.append(row)
            if i % 2 == 0 and i < hidden:
                history.extend(_group(i, _payload(engine, i, session="session")["placeholder"]))
        for n, row in enumerate(history):
            row["timestamp"] = float(n + 1)
            row.setdefault("message_uid", f"m-{n}")
        host, _ids = _seed(engine, history, hidden=next(i for i, r in enumerate(history) if r is users[hidden]))
        _compress(engine, host)
        leaves = _sources(engine)
        return {"budget": budgets[0], "calls": calls, "rows": len(leaves[0]) if leaves else 0,
                "paused": bool(escalation.larger_input_paused_until)}
    finally:
        engine.shutdown()


def test_a_model_that_takes_the_budget_keeps_the_larger_try(tmp_path, monkeypatch):
    result = _run(tmp_path, monkeypatch, refuse_text_above=B)
    assert result["budget"] == B
    (_size, previews, text), = result["calls"]
    assert text <= B and previews >= 1  # some previews still fit under the budget
    assert result["rows"] == 190 and not result["paused"]


def test_a_try_sized_to_the_time_left_keeps_its_margin(tmp_path, monkeypatch):
    """With #3081's pace of 60 the try is sized by time; a model 15% slower than that pace still fits four fifths."""
    result = _run(tmp_path, monkeypatch, pace=60.0, slow=1.15)
    assert N < result["budget"] < B
    (_size, _previews_seen, text), = result["calls"]
    assert text <= result["budget"] and not result["paused"]


def test_a_smaller_larger_try_shows_every_preview(tmp_path, monkeypatch):
    result = _run(tmp_path, monkeypatch, hidden=60, refuse_text_above=B)
    (_size, previews, text), = result["calls"]
    assert result["budget"] == B and text <= B
    assert previews == 30  # one saved result for every second hidden row
    assert not result["paused"]
