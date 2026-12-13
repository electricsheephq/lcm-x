"""#3516: turns recover bounded previews of already externalized tool results."""

import re

import pytest

from hermes_lcm import engine as engine_module
from hermes_lcm import escalation, tokens
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.externalize import build_transcript_gc_placeholder, maybe_externalize_tool_output
from hermes_lcm.summary_input_clip import externalized_preview
from hermes_lcm.tokens import count_messages_tokens, count_tokens
from tests.test_issue_1409_background_previews import _damage, _group, _large, _serialize
from tests.test_issue_671_stub_first_exit import run, stop_line


@pytest.fixture
def make_engine(tmp_path, monkeypatch):
    monkeypatch.setattr("hermes_lcm.survival_fit._host_estimate", lambda messages: None)
    engines = []

    def build(**settings):
        instance = LCMEngine(config=LCMConfig(
            database_path=str(tmp_path / "store.db"), fresh_tail_count=2,
            fresh_tail_pressure_yield_enabled=False, threshold_full_sweep_enabled=False,
            temporal_rollups_enabled=False, extraction_enabled=False, **settings,
        ), hermes_home=str(tmp_path))
        instance.on_session_start("S", context_length=60_000, conversation_id="conv")
        engines.append(instance)
        return instance

    yield build
    for engine in engines:
        engine.shutdown()


def _payload(engine, index, *, content=None, session="S", call=None):
    return maybe_externalize_tool_output(
        _large(index) if content is None else content, tool_call_id=call or f"c{index}",
        session_id=session, config=engine._config, hermes_home=engine._hermes_home,
        tool_name="read", force=True,
    )


def _saved_groups(engine, count):
    return [row for i in range(count) for row in _group(i, _payload(engine, i)["placeholder"])]


def _previews(text):
    return [(int(call), preview) for call, preview in re.findall(
        r"^\[TOOL RESULT c(\d+)\]: [^\n]*\n(\[preview: [^\n]*\])$", text, re.MULTILINE,
    )]


@pytest.mark.parametrize("count", [1, 5, 13])
def test_stored_rows_match_background(make_engine, count):
    engine = make_engine()
    user = "Read the fixture carefully and describe the relevant findings. " * 5
    # Five results: past twice the no-call limit, below which the turn shows fewer previews on purpose.
    host = [row for i in range(count) for row in _group(i, _large(i), user=user * (3 if count == 5 else 1))]
    engine.ingest(host)
    rows = engine._store.get_session_messages("S")
    tool_rows = [row for row in rows if row["role"] == "tool"]
    assert len(tool_rows) == count
    assert all(row["content"].startswith("[Externalized tool output:") for row in tool_rows)
    turn = _serialize(engine, rows)
    background = _serialize(engine, rows, saved=True)
    assert len(_previews(background[0])) == count
    assert turn == background


def test_stub_first_exit_then_compaction(make_engine, monkeypatch, caplog):
    engine = make_engine(large_output_active_replay_stubbing_enabled=True)
    engine.threshold_tokens = 30_000
    inputs = []

    def summarize(**kwargs):
        inputs.append(kwargs["text"])
        return "Earlier tool reads.\nExpand for details about: fixtures", 1

    monkeypatch.setattr(engine_module, "summarize_with_escalation", summarize)
    view = [{"role": "system", "content": "system prompt"}]
    large = {index: _large(index) * 2 for index in range(0, 25, 5)}
    for index in range(25):
        view.extend(_group(index, large.get(index, "short result")))
    view += [{"role": "user", "content": "latest ask"}, {"role": "assistant", "content": "latest answer"}]
    assert count_messages_tokens(view) > engine.threshold_tokens
    replay = run(engine, view, caplog)
    assert stop_line(caplog).group(1) == "stub_first_exit"
    assert not inputs and not engine._dag.get_session_nodes("S")
    assert [row["tool_call_id"] for row in replay if row["role"] == "tool"
            and row["content"].startswith("[Externalized tool output:")] == [f"c{i}" for i in range(0, 25, 5)]

    grown = list(replay)
    for index in range(35):
        grown += [{"role": "user", "content": f"Follow-up {index}:" + " alpha beta gamma delta" * 250},
                  {"role": "assistant", "content": f"Reply {index}"}]
    assert count_messages_tokens(grown) > engine.threshold_tokens
    run(engine, grown, caplog)
    assert inputs and engine._dag.get_session_nodes("S")
    large_rows = [(text, int(call)) for text in inputs for call in re.findall(
        r"^\[TOOL RESULT c(\d+)\]: \[Externalized tool output:", text, re.MULTILINE,
    )]
    complete = sum(dict(_previews(text)).get(call) == externalized_preview(large[call]).strip()
                   for text, call in large_rows)
    print(f"turn compaction: {complete}/{len(large_rows)} large rows have both preview ends")
    assert len(large_rows) > 1
    assert complete == len(large_rows)


def _record_reads(monkeypatch):
    calls = []
    read = engine_module.load_externalized_payload

    def record(ref, **kwargs):
        calls.append(ref)
        return read(ref, **kwargs)

    monkeypatch.setattr(engine_module, "load_externalized_payload", record)
    return calls


def test_many_results_read_only_newest_whole_previews(make_engine, monkeypatch):
    engine = make_engine()
    rows = _saved_groups(engine, 340)
    calls = _record_reads(monkeypatch)
    serialized, clipped = engine._serialize_messages_with_clip(rows)
    shown = _previews(serialized)
    assert shown and len(shown) < 340
    assert [call for call, _ in shown] == list(range(340 - len(shown), 340))
    assert all(preview == externalized_preview(_large(call)).strip() for call, preview in shown)
    assert sum(count_tokens("\n" + preview) for _, preview in shown) <= engine._config.leaf_chunk_tokens // 8
    assert len(shown) <= len(calls) <= len(shown) + 1
    assert not clipped


def _literal(placeholder):
    return "[USER]: Read the fixture\n\n[ASSISTANT]: \n[Tool calls:\n  read({})\n]\n\n[TOOL RESULT c0]: " + placeholder


@pytest.mark.parametrize("case", ["absent", "unreadable", "no_content", "session", "call", "gc"])
def test_unavailable_or_gc_stays_literal(make_engine, monkeypatch, caplog, case):
    engine = make_engine()
    payload = _payload(engine, 0, session="foreign" if case == "session" else "S",
                       call="other-call" if case == "call" else None)
    if case in {"absent", "unreadable", "no_content"}:
        _damage(payload["path"], case)
    placeholder = payload["placeholder"]
    if case == "gc":
        placeholder = build_transcript_gc_placeholder({**payload["payload"], "ref": payload["path"].name})
    rows = _group(0, placeholder)
    monkeypatch.setattr(escalation, "_invoke_summary_llm", _unexpected_model)
    reads = _record_reads(monkeypatch)
    with caplog.at_level("DEBUG", logger=engine_module.__name__):
        _, _, summary, level, _ = engine._summarize_leaf_chunk_with_rescue(rows)
    assert (summary, level) == (_literal(placeholder), 3)
    failures = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Saved tool previews unavailable")]
    assert failures == ([] if case == "gc" else ["Saved tool previews unavailable for 1 rows"])
    assert len(reads) == (0 if case == "gc" else 1)


def test_unavailable_rows_share_one_debug_line(make_engine, monkeypatch, caplog):
    engine = make_engine()
    rows = []
    for index in range(2):
        payload = _payload(engine, index)
        _damage(payload["path"], "absent")
        rows.extend(_group(index, payload["placeholder"]))
    monkeypatch.setattr(escalation, "_invoke_summary_llm", _unexpected_model)
    with caplog.at_level("DEBUG", logger=engine_module.__name__):
        engine._summarize_leaf_chunk_with_rescue(rows)
    assert [r.getMessage() for r in caplog.records if r.getMessage().startswith("Saved tool previews unavailable")] == [
        "Saved tool previews unavailable for 2 rows",
    ]


def test_rescue_uses_the_smaller_eighth(make_engine, monkeypatch):
    engine = make_engine()
    rows = _saved_groups(engine, 160)
    prompts = []

    def summarize(**kwargs):
        prompts.append(kwargs["text"])
        if len(prompts) == 1:
            raise TimeoutError("request timed out")
        return "Earlier tool reads.", 1

    monkeypatch.setattr(engine, "_next_leaf_rescue_chunk", lambda *args, **kwargs: [])
    monkeypatch.setattr(engine_module, "summarize_with_escalation", summarize)
    assert engine._summarize_leaf_chunk_with_rescue(rows)[3:] == (1, 2)
    first, retry = [[(i, count_tokens("\n" + preview)) for i, preview in _previews(prompt)] for prompt in prompts]
    assert 0 < sum(size for _, size in retry) <= engine_module._LEAF_RESCUE_FLOOR_TOKENS // 8
    assert len(retry) < len(first) and retry == first[-len(retry):]


def _unexpected_model(*args, **kwargs):
    pytest.fail("a whole small source should never call the summary provider")


def _small_source(engine, count):
    rows = _saved_groups(engine, count)
    return rows[:3] + [row for row in rows[3:] if row["role"] != "user"]


@pytest.mark.parametrize("count", [1, 3])
def test_small_source_keeps_verbatim_without_call(make_engine, monkeypatch, count):
    engine = make_engine()
    rows = _small_source(engine, count)
    monkeypatch.setattr(escalation, "_invoke_summary_llm", _unexpected_model)
    serialized, clipped = engine._serialize_messages_with_clip(rows)
    shown = [i for i, _ in _previews(serialized)]
    assert shown == [count - 1]
    assert not clipped and count_tokens(serialized) <= engine._config.l3_truncate_tokens
    assert engine._summarize_leaf_chunk_with_rescue(rows)[2:] == (serialized, 3, 1)
    assert engine._last_leaf_level_3_verbatim


def test_small_source_caps_turn_previews_only(make_engine, monkeypatch):
    engine = make_engine()
    rows = _small_source(engine, 2)
    monkeypatch.setattr(escalation, "_invoke_summary_llm", _unexpected_model)

    _, _, summary, level, _ = engine._summarize_leaf_chunk_with_rescue(rows)
    background, clipped = _serialize(engine, rows, saved=True)

    assert level == 3 and engine._last_leaf_level_3_verbatim
    assert [i for i, _ in _previews(summary)] == [1]
    assert [i for i, _ in _previews(background)] == [0, 1]
    assert count_tokens(summary) <= engine._config.l3_truncate_tokens < count_tokens(background)
    assert not clipped


@pytest.mark.parametrize("count", [8, 10, 13])
def test_source_up_to_twice_the_limit_keeps_its_rule(make_engine, monkeypatch, count):
    """#722: in this range a reply that is not shorter means that the source is stored whole. With every preview in the
    input, a long reply was refused at both levels and the turn ended without a summary."""
    engine = make_engine()
    rows, calls = _small_source(engine, count), []

    def long_reply(prompt, *args, **kwargs):
        calls.append(prompt)
        return "word " * int(0.4 * count_tokens(prompt))

    monkeypatch.setattr(escalation, "_invoke_summary_llm", long_reply)
    serialized, clipped = engine._serialize_messages_with_clip(rows)
    limit = engine._config.l3_truncate_tokens
    assert limit < count_tokens(serialized) <= 2 * limit and not clipped
    _, _, summary, level, attempts = engine._summarize_leaf_chunk_with_rescue(rows)
    assert summary and len(calls) == attempts == 1


def test_stopped_route_still_compacts_small_source(make_engine, monkeypatch):
    engine = make_engine()
    rows = _small_source(engine, 3)
    view = [{"role": "system", "content": "system prompt"}, *rows,
            {"role": "user", "content": "fresh user turn"}, {"role": "assistant", "content": "fresh reply"}]
    monkeypatch.setattr(engine, "_summary_route_available", lambda: False)
    monkeypatch.setattr(engine, "_fit_can_rescue", lambda force_overflow: True)
    monkeypatch.setattr(escalation, "_invoke_summary_llm", _unexpected_model)
    engine.ingest(view)
    engine.compress(view, current_tokens=engine.threshold_tokens + 1)
    leaves = engine._dag.get_session_nodes("S")
    assert leaves
    assert [i for i, _ in _previews(leaves[0].summary)] == [2]


def test_mixed_script_preview_preserves_the_no_call_limit(make_engine, monkeypatch):
    engine = make_engine()
    monkeypatch.setattr(tokens, "_get_encoder", lambda: None)
    monkeypatch.setattr(escalation, "_invoke_summary_llm", _unexpected_model)
    saved = "漢" * 200
    rows = _group(0, _payload(engine, 0, content=saved)["placeholder"], user="漢" * 200 + "a" * 800)
    source, clipped = engine._serialize_messages_with_clip(rows)
    limit = engine._config.l3_truncate_tokens
    preview = externalized_preview(saved)
    assert count_tokens(source) + count_tokens(preview) + 8 <= limit < count_tokens(source + preview)
    assert not clipped and not _previews(source)
    assert engine._summarize_leaf_chunk_with_rescue(rows)[2:] == (source, 3, 1)


def test_no_standalone_placeholder_keeps_text_without_reading(make_engine, monkeypatch):
    engine = make_engine()
    placeholder = _payload(engine, 0)["placeholder"]
    content = f"A literal embedded marker: {placeholder}"
    reads = _record_reads(monkeypatch)
    assert engine._serialize_messages_with_clip(_group(0, "short result")) == (_literal("short result"), False)
    assert engine._serialize_messages_with_clip(_group(0, content)) == (_literal(content), False)
    assert reads == []


def test_turn_stops_reading_at_first_oversized_preview(make_engine, monkeypatch):
    engine = make_engine()
    short = "old, short result"
    contents = [short, _large(1), _large(2)]
    rows = [row for i, content in enumerate(contents)
            for row in _group(i, _payload(engine, i, content=content)["placeholder"], user=" alpha" * 240)]
    budget = 8 * sum(count_tokens(externalized_preview(content)) for content in [short, contents[2]])
    assert count_tokens(externalized_preview(contents[1])) > count_tokens(externalized_preview(short))
    calls = _record_reads(monkeypatch)
    turned, _ = engine._serialize_messages_with_clip(rows, budget_tokens=budget)
    assert len(calls) == 2
    assert [i for i, _ in _previews(turned)] == [2]
    background, _ = _serialize(engine, rows, saved=True, budget=budget)
    assert [i for i, _ in _previews(background)] == [0, 2]


def test_saved_result_goes_through_redaction_before_sanitize(make_engine, monkeypatch):
    engine = make_engine()
    content = "client_secret=syntheticclientsecret1234567890 " + _large(0)
    rows = _group(0, _payload(engine, 0, content=content)["placeholder"])
    events = []
    redact = engine_module.redact_sensitive_value
    sanitize = engine_module.sanitize_pre_compaction_content

    def record_redaction(value, config, *, parse_json_strings=False):
        if value == content:
            events.append(("redact", parse_json_strings))
        return redact(value, config, parse_json_strings=parse_json_strings)

    def record_sanitize(value):
        if value == content:
            events.append(("sanitize", False))
        return sanitize(value)

    monkeypatch.setattr(engine_module, "redact_sensitive_value", record_redaction)
    monkeypatch.setattr(engine_module, "sanitize_pre_compaction_content", record_sanitize)
    serialized, _ = engine._serialize_messages_with_clip(rows)
    assert _previews(serialized)
    assert events == [("redact", False), ("sanitize", False)]
