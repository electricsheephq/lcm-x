"""When tools and instructions fill the window, count what is left for the conversation (#2879, #1123)."""

import pytest

from hermes_lcm.tokens import count_messages_tokens
from tests.date_settings import PLAIN_SUMMARIES
from tests.harness import assistant, call, prose, tool, user
from tests.test_hidden_rows_get_a_summary import _compress, _out_of_view, _sources, _talk, make_engine  # noqa: F401


@pytest.mark.parametrize("fixed", [60_000, 75_000])
def test_long_replies_leave_room_for_several_more_turns(make_engine, fixed):  # noqa: F811
    engine = make_engine(128_000)
    passes = []
    for turn, (rows, compacted) in enumerate(_talk(engine, turns=40, fixed=fixed, turn_tokens=3_000), 1):
        if compacted:
            passes.append(turn)
            assert f"[user turn {turn}]" in str(rows) and f"[reply {turn}]" in str(rows)
            assert count_messages_tokens(rows) + fixed < engine.threshold_tokens
            assert not _out_of_view(engine, rows)
    assert 0 < len(passes) <= 11
    sources = _sources(engine)
    assert sources and len(sources) == len(set(sources))


def test_a_large_last_exchange_can_exceed_its_share_of_the_room(make_engine):  # noqa: F811
    engine = make_engine(64_000)
    passes = 0
    for turn, (rows, compacted) in enumerate(_talk(engine, turns=8, fixed=28_800, turn_tokens=8_000), 1):
        if compacted:
            passes += 1
            assert f"[user turn {turn}]" in rows[-2]["content"]
            assert rows[-1]["content"].startswith(f"[reply {turn}]")
            # A scaffold can repeat the question even after a cut between it and its answer.
            sources = set(_sources(engine))
            newest = [r for r in engine._store.get_session_messages("S")
                      if r["content"].startswith((f"[user turn {turn}]", f"[reply {turn}]"))]
            assert len(newest) == 2 and all(r["store_id"] not in sources for r in newest)
    assert passes > 0
    assert _sources(engine)


def test_fixed_text_over_half_the_window_does_not_buy_a_free_exit(make_engine):  # noqa: F811
    engine = make_engine(1_048_576)
    fixed = 629_145
    for rows, compacted in _talk(engine, turns=54, fixed=fixed, turn_tokens=3_000):
        if compacted:
            assert count_messages_tokens(rows) + fixed < engine.threshold_tokens
            assert _sources(engine)
            return
    pytest.fail("the chat never reached the trigger")


@pytest.mark.parametrize("rounds", [1, 12])
@pytest.mark.parametrize("system", [False, True])
def test_preflight_keeps_the_finished_tool_exchange_and_new_question(make_engine, system, rounds):  # noqa: F811
    engine = make_engine(64_000)
    rows = [dict(role="system", content="Check files.")] if system else []
    for i in range(5):
        rows.extend([user(f"Check file {i}"), assistant(prose(14_000, i))])
    last = [user("Check the last file")]
    for i in range(rounds):
        last.extend([assistant("Checking", calls=[call(str(i))]), tool(str(i), prose(8_000 // rounds, i))])
    last.extend([assistant(prose(24_000, 7)), user("Change point three of that.")])
    rows.extend(last)
    engine.ingest(rows)
    out = _compress(engine, rows, 26_000)
    assert _sources(engine)
    assert len(out) >= len(last)
    assert out[-len(last)]["content"].endswith(last[0]["content"])  # Hermes can join a summary to the first user row.
    assert out[1 - len(last):] == last[1:]


@pytest.mark.parametrize("tail", [
    [tool("a", "result")],
    [assistant("Checking", calls=[call("a")])],
    [user("Check"), assistant("Checking", calls=[call("a")]), assistant("Still checking")],
    [user("Check"), tool("a", "result"), assistant("Still checking")],
    [assistant("Checking", calls=[call("a")]), tool("a", "result"), assistant("Still checking")],
    [assistant("Still checking")],
    [user("Check"), assistant(prose(110_000)), user("What next?")],
], ids=["tool", "call", "earlier-call", "earlier-result", "no-question", "assistant-only", "over-cap"])
def test_room_rule_leaves_running_or_oversized_exchanges_alone(make_engine, tail):  # noqa: F811
    from hermes_lcm.compaction import _CompressionState

    engine = make_engine(64_000)
    engine._survival_pass_observed = True
    state = _CompressionState(host_messages=tail, working_messages=tail, budget=engine._new_foreground_budget(),
                              observed_prompt_tokens=count_messages_tokens(tail) + 26_000)
    # Even remembering a count here could confirm a later spurious observation.
    previous = engine._last_room_load = object()
    engine._allow_for_fixed_text(state)
    assert engine._last_room_load is previous
    assert not state.room_tokens and not state.prompt_overhead and not state.depth_target_tokens


def test_room_rule_includes_the_follow_up_in_the_cap(make_engine):  # noqa: F811
    from hermes_lcm.compaction import _CompressionState

    engine = make_engine(64_000)
    engine._survival_pass_observed = True
    rows = [user("Q"), assistant("A"), user("Why")]
    rows[1]["content"] += " pad" * (24_000 - count_messages_tokens(rows))
    for size in (24_000, 24_001):
        assert count_messages_tokens(rows) == size
        state = _CompressionState(host_messages=rows, working_messages=rows, budget=engine._new_foreground_budget(),
                                  observed_prompt_tokens=size + 26_000)
        engine._allow_for_fixed_text(state)
        assert bool(state.room_tokens) == (size == 24_000)
        rows[-1]["content"] += " now"


def test_unconfirmed_high_count_keeps_the_free_exit(make_engine):  # noqa: F811
    engine = make_engine(200_000)
    rows = [m for i in range(16) for m in (user(f"Question {i}"), assistant(f"Answer {i}" + " pad" * 290))]
    rows[-1]["content"] += " pad" * (5_000 - count_messages_tokens(rows))
    assert count_messages_tokens(rows) == 5_000
    engine.ingest(rows)
    # The first observation must leave all 32 rows in the free exit's reply.
    assert _compress(engine, rows, 145_000) == rows
    assert not _sources(engine)
    assert engine._last_threshold_full_sweep["stop_reason"] == "stub_first_exit"


def test_short_chat_needs_a_second_high_count(make_engine):  # noqa: F811
    engine = make_engine(128_000)
    rows = [m for i in range(6) for m in (user(f"Question {i}"), assistant(prose(7_800, i)))]
    rows.append(user("Go on"))
    engine.ingest(rows)
    fixed = 97_000 - count_messages_tokens(rows)
    rows = _compress(engine, rows, fixed)
    assert not _sources(engine)
    rows.append(assistant("Next answer"))
    engine.ingest(rows)
    engine.note_turn_complete()
    engine.test_clock[0] += 60
    rows.append(user("Another question"))
    engine.ingest(rows)
    _compress(engine, rows, fixed)
    assert _sources(engine)


def _tool_chat(engine, fixed, answer, result, steps, picture, system):
    """Hermes checks the new question, then each tool step. A count below the trigger restores all three tries."""
    def body(tag, size):
        seed = sum(map(ord, tag)) % 997
        return tag + " " + " ".join(f"{seed}x{i}" for i in range(size // 2))

    rows = [dict(role="system", content="You are a helpful assistant.")] if system else []
    said = []

    def add(message):
        uid = len(said) + 1
        row = dict(message, message_uid=f"u{uid}", timestamp=60.0 + uid)
        said.append(row)
        rows.append(row)
        return row

    for turn in range(1, 13):
        text = f"[user turn {turn}] change point three"
        image = {"url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg" + "A" * 3000}
        question = add(user([{"type": "text", "text": text}, {"type": "image_url", "image_url": image}]
                            if picture else text))
        attempts = 0
        for step in range(steps + 1):
            engine.ingest(rows)
            engine.test_clock[0] += 20
            size = count_messages_tokens(rows) + fixed
            if attempts < 3 and engine.should_compress(size) and not engine._automatic_compression_blocked():
                attempts += 1
                before = rows
                rows = _compress(engine, rows, fixed)
                yield turn, step, said, question, before, rows
                size = count_messages_tokens(rows) + fixed
            if size > engine.context_length:
                return
            if size < engine.threshold_tokens:
                attempts = 0
            if step < steps:
                key = f"{turn}.{step}"
                add(assistant(f"step {step}", calls=[call(f"c{key}")]))
                add(tool(f"c{key}", body(f"[res {key}]", result)))
        add(assistant(body(f"[reply {turn}]", answer)))
        engine.ingest(rows)


# The stand-in in make_engine answers in proportion to the whole prompt, instructions and labels included.
# These stops were measured without labels, so that case keeps the prompt before dates. The default prompt
# gets a reply of a fixed length: a real model wrote less than 2 % more for the same rows with labels.
# Labels changed neither stops nor misses at 80 to 320 facts. At 160 both lose one picture more than main did.
# Main's first refusal, in messages received, and picture misses up to that point.
# Each pair gives the no-system and system cases. Plain questions always survived.
@pytest.mark.parametrize("window,fixed,answer,result,steps,plain_stop,picture_stop,misses", [
    (64_000, 26_000, 7_000, 2_000, 14, (47, 47), (47, 47), (1, 0)),
    (64_000, 26_000, 3_000, 1_500, 14, (83, 83), (57, 55), (1, 0)),
    (64_000, 26_000, 1_500, 1_200, 14, (117, 117), (117, 117), (2, 2)),
    (128_000, 75_000, 3_000, 2_000, 14, (115, 89), (89, 89), (0, 0)),
    (128_000, 60_000, 5_000, 2_500, 20, (111, 111), (111, 111), (8, 7)),
])
@pytest.mark.parametrize("picture", [False, True])
@pytest.mark.parametrize("system", [False, True])
@pytest.mark.parametrize("dated", [False, True], ids=["before-dates", "default"])
def test_tool_chat_preserves_progress_and_stores_each_message_once(
    make_engine, monkeypatch, window, fixed, answer, result, steps, plain_stop, picture_stop, misses,  # noqa: F811
    picture, system, dated,
):
    from hermes_lcm import escalation
    from hermes_lcm.engine import _LCM_SUMMARY_PART_HEADER_RE
    from tests.test_issue_3448_long_turn import pairs

    engine = make_engine(window)
    if dated:
        assert (engine._config.summary_prompt_version, engine._config.summary_input_stamps) == (4, True)
        reply = "Earlier turns, shortened." + " kept fact" * 120 + "\nExpand for details about: turns"
        monkeypatch.setattr(escalation, "_invoke_summary_llm", lambda *a, **k: reply)
    else:
        for name, value in PLAIN_SUMMARIES.items():
            setattr(engine._config, name, value)
    stop = (picture_stop if picture else plain_stop)[system]
    missing = 0
    for turn, step, said, question, before, rows in _tool_chat(engine, fixed, answer, result, steps, picture, system):
        assert rows, (turn, step)
        headers = [m.group() for row in rows for m in _LCM_SUMMARY_PART_HEADER_RE.finditer(str(row["content"]))]
        assert len(headers) == len(set(headers)), (turn, step)
        if len(said) <= stop:
            # A summary or objective heading can share a row with a plain question.
            content = question["content"]
            missing += not any(row["role"] == "user" and (row["content"] == content or
                               (not picture and content in str(row["content"]))) for row in rows)
        calls, results = pairs(rows)
        assert calls == results and all(n == 1 for n in calls.values())
        if step:
            assert rows[-1]["tool_call_id"] == before[-1]["tool_call_id"]
    assert len(said) >= stop
    assert missing <= (misses[system] if picture else 0)
    stored = [r for r in engine._store.get_session_messages("S") if r["role"] != "system"]
    assert len(stored) == len(said)
    for actual, expected in zip(stored, said):
        assert actual["role"] == expected["role"]
        if expected["role"] == "tool":
            assert actual["tool_call_id"] == expected["tool_call_id"]
        elif expected.get("tool_calls"):
            assert actual["tool_calls"] == expected["tool_calls"]
        else:
            content = expected["content"]
            text = content[0]["text"] if isinstance(content, list) else content
            assert text in actual["content"]


def test_negative_prefix_target_uses_the_same_room_as_zero(make_engine):  # noqa: F811
    from hermes_lcm.compaction import _CompressionState

    engine = make_engine(64_000)
    state = _CompressionState(room_tokens=20_000)
    for target in (0, -1, 7_000):
        engine._config.summary_prefix_target_tokens = target
        assert engine._sweep_prefix_limit(state) == (target if target > 0 else 5_000)


def test_room_rule_respects_a_custom_pressure_wait(make_engine):  # noqa: F811
    from hermes_lcm.compaction import _CompressionState

    engine = make_engine(64_000)
    engine._config.fresh_tail_pressure_yield_min_observations += 1
    engine._survival_pass_observed = True
    rows = [user("Question"), assistant("Answer")]
    state = _CompressionState(host_messages=rows, working_messages=rows, budget=engine._new_foreground_budget(),
                              observed_prompt_tokens=count_messages_tokens(rows) + 26_000)
    engine._allow_for_fixed_text(state)
    assert not state.room_tokens


def test_longer_privacy_placeholder_keeps_the_previous_answer_verbatim(make_engine):  # noqa: F811
    engine = make_engine(64_000)
    engine._config.sensitive_patterns_enabled = True
    engine._config.sensitive_patterns = ["password_assignment"]
    rows = [r for i in range(5) for r in (user(f"Ask {i}"), assistant(prose(14_000, i)))]
    answer = prose(24_000, 7)
    rows.extend([user("What changed?"), assistant(answer), user("Check these examples" + " pwd=sample" * 4)])
    engine.ingest(rows)
    out = _compress(engine, rows, 26_000)
    assert _sources(engine)
    assert any(row["role"] == "assistant" and row["content"] == answer for row in out)


def test_room_cap_counts_the_longer_privacy_placeholder(make_engine):  # noqa: F811
    from hermes_lcm.compaction import _CompressionState

    engine = make_engine(64_000)
    engine._config.sensitive_patterns_enabled = True
    engine._config.sensitive_patterns = ["password_assignment"]
    engine._survival_pass_observed = True
    rows = [user("Check pwd=sample"), assistant("Answer")]
    rows[0]["content"] += " pad" * (24_000 - count_messages_tokens(rows))
    working = engine._ingest_messages(rows)
    assert count_messages_tokens(rows) == 24_000 < count_messages_tokens(working)
    state = _CompressionState(host_messages=rows, working_messages=working, budget=engine._new_foreground_budget(),
                              observed_prompt_tokens=50_000)
    engine._allow_for_fixed_text(state)
    assert not state.room_tokens
