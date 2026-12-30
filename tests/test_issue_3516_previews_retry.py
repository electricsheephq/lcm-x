"""#3516: a preview never costs a summary that main writes.

After a refused or failed try, the next try carries no previews, and a larger first try counts its whole text before
it is sent. Main sends no previews in the turn, so these are main's outcomes (from the last reading's paired probes).
"""
import pytest

from hermes_lcm import engine as eng, escalation, summary_input_clip, survival_fit, tokens
from hermes_lcm.config import LCMConfig
from tests.test_issue_1409_background_previews import _group
from tests.test_issue_3081_larger_hidden_block import SUMMARY, _rows, _seed, _sources, make_engine  # noqa: F401
from tests.test_issue_3516_previews_in_the_turn import _payload
from tests.test_issue_904_hidden_only_no_growth import _compress


def _wide(prompt):
    """A model that counts every non-ASCII character as one token."""
    return (len(prompt) + 3 * sum(ord(c) > 127 for c in prompt) + 3) // 4


@pytest.mark.parametrize("size,results,tail", [(_wide, 25, 310), (None, 28, 260)], ids=["wide-model", "plugin-counter"])
def test_a_group_that_cannot_be_split_is_retried_without_its_preview(tmp_path, monkeypatch, size, results, tail):
    monkeypatch.setattr(survival_fit, "_host_estimate", lambda messages: None)
    calls = []

    def reply(prompt, max_tokens, *args, **kwargs):
        used = (size or tokens.count_tokens)(prompt)
        calls.append((used, max_tokens, prompt.count("[preview:")))
        if used + max_tokens > 32_768:
            raise RuntimeError("maximum context length exceeded")
        return SUMMARY

    monkeypatch.setattr(escalation, "_invoke_summary_llm", reply)
    cfg = LCMConfig(database_path=str(tmp_path / "store.db"), leaf_chunk_tokens=24_000)
    engine = eng.LCMEngine(config=cfg, hermes_home=str(tmp_path))
    try:
        engine.on_session_start("S", context_length=32_768, conversation_id="conv")
        engine.context_length = 32_768
        calls_row = {"role": "assistant", "content": "", "tool_calls": []}
        group = [calls_row]
        for i in range(results + 1):
            # Keep the wide model over its limit even without the automatic focus brief.
            text = (f"{i:04d}" + "測試" * 293 + "word " * (480 if size else 470) if i < results
                    else _payload(engine, i, content="測試" * 7000)["placeholder"])
            _, assistant, result = _group(i, text)
            calls_row["tool_calls"].extend(assistant["tool_calls"])
            group.append(result)
        view = group + [{"role": "user" if i % 2 == 0 else "assistant", "content": f"Fresh {i} " + "abc " * tail}
                        for i in range(24)]
        engine.ingest(view)
        before = engine._store.get_session_messages("S")
        _compress(engine, view)
        leaves = _sources(engine)
        assert before == engine._store.get_session_messages("S")
        assert calls and calls[0][2] == 1, calls  # the first try shows the saved result's preview
        assert [len(leaf) for leaf in leaves] == [len(group)], calls  # as on main: the whole group is summarised
        assert calls[-1][2] == 0, calls  # by a try without previews
    finally:
        engine.shutdown()


def test_a_larger_try_counts_its_whole_text_before_it_is_sent(make_engine, monkeypatch):  # noqa: F811
    make, prompts = make_engine
    # The offline counter, which steps its estimate at 20% and 50% of non-ASCII text.
    monkeypatch.setattr(tokens, "_encoder_ready", True)
    monkeypatch.setattr(tokens, "_encoder", None)
    for module in (tokens, summary_input_clip):
        monkeypatch.setattr(module, "count_tokens", eng.count_tokens)
    instance = make(pace=60.0, large_output_externalization_enabled=True)
    escalation.larger_input_paused_until.clear()
    rows = _rows(125)
    hidden = []
    for i, row in enumerate(rows[:32]):
        row["content"] = f"{i:04d}" + "中文文本" * 194 + "abcd " * 640
        hidden.append(row)
        if i % 6 == 0:
            note = _payload(instance, i, session="session", content=f"結果{i}" + "測試" * 7000)["placeholder"]
            hidden.extend(_group(i, note))
    history = hidden + rows[32:]
    for n, row in enumerate(history):
        row["timestamp"] = float(n + 1)
        row.setdefault("message_uid", f"mid-{n}")
    host, ids = _seed(instance, history, hidden=len(hidden))
    before = instance._store.get_session_messages("session")
    real, seen = eng._serialize_leaf_input, []

    def spy(batch, **kw):
        text, clipped = real(batch, **kw)
        seen.append((kw.get("budget_tokens"), tokens.count_tokens(text), len(batch)))
        return text, clipped

    monkeypatch.setattr(eng, "_serialize_leaf_input", spy)

    def reply(prompt, *args, **kw):
        budget, length, _ = seen[-1]
        if budget and length > budget / 0.8:
            raise TimeoutError("timed out")
        return SUMMARY

    prompts.side_effect = reply
    try:
        _compress(instance, host)
        first, = _sources(instance)
        assert before == instance._store.get_session_messages("session")
        assert seen[0][0] > 24_000 and seen[0][1] <= seen[0][0], seen  # the larger try stays under its budget
        assert first == ids[:len(hidden)] and not escalation.larger_input_paused_until, seen  # as on main
    finally:
        escalation.larger_input_paused_until.clear()
