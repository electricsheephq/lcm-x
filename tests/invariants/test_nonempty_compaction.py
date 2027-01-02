"""Without a system row, shortening the chat must not strip an uncovered assistant/tool prefix."""

import json
import sqlite3
import time
from copy import deepcopy
from itertools import count

import pytest

from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine, _SWEEP_BUDGET_HOLD_SECONDS
from hermes_lcm.escalation import SweepBudgetExhausted, summarize_with_escalation
from hermes_lcm.lifecycle_state import LifecyclePublicationConflictError
from hermes_lcm.tokens import count_messages_tokens
from hermes_lcm.tools import lcm_grep
from tests.test_issue_628_summary_circuit import _provider
from tests.test_issue_671_stub_first_exit import payload_of, tool_pair

QUESTION = "[Your active task list was preserved across context compression]\n- [ ] Check the build\n\nWhat failed?"


@pytest.fixture
def engine(tmp_path, monkeypatch):
    instance = LCMEngine(config=LCMConfig(database_path=str(tmp_path / "lcm.db")), hermes_home=str(tmp_path))
    instance.on_session_start("S", conversation_id="chat", context_length=128_000)
    numbers = count(1)

    def summarize(**kwargs):
        return f"Earlier build checks {next(numbers)}.\nExpand for details about: checks", 1

    monkeypatch.setattr("hermes_lcm.engine.summarize_with_escalation", summarize)
    yield instance
    instance.shutdown()


def tools(pairs, size, offset=0):
    rows = []
    payload = payload_of(size)
    for i in range(offset, offset + pairs):
        call, result = tool_pair(f"call-{i}", f"result {i} " + payload)
        call["content"] = f"check {i} " + payload_of(80)
        rows.extend([call, result])
    return rows


def long_turn(heading):
    rows = [{"role": "user", "content": QUESTION}] if heading else []
    return [*rows, *tools(50, 1900), {"role": "assistant", "content": "The build failed."}]


def compact(engine, rows):
    before = deepcopy(rows)
    result = engine.compress(rows, current_tokens=count_messages_tokens(rows))
    assert rows == before
    assert result
    return result


def check_chat(engine, result, original):
    stored = engine._store.get_session_messages("S")
    assert [engine._store.to_openai_msg(row) for row in stored] == [
        {k: v for k, v in row.items() if k != "message_uid"} for row in original
    ]
    nodes = engine._summary_frontier_nodes()
    assert nodes and all(node.summary in result[0]["content"] for node in nodes)
    # Every call and result is either covered together or still present, in order, through the last answer.
    covered = set(engine._dag.leaf_source_ids_after("S", 0))
    for index, call in enumerate(original):
        for offset, tool in enumerate(call.get("tool_calls", ()), 1):
            assert original[index + offset]["tool_call_id"] == tool["id"]
            assert (stored[index]["store_id"] in covered) == (stored[index + offset]["store_id"] in covered)
    # The first question has its own strict xfail below. A future repair may also return it verbatim.
    tail = [row for row, saved in zip(original, stored)
            if saved["store_id"] not in covered and row["content"] != QUESTION]
    assert [row for row in result[1:] if row["content"] != QUESTION] == tail
    assert result[-3:] == original[-3:]


@pytest.mark.parametrize("heading", [True, False], ids=["task-heading", "tools-only"])
def test_long_turn_continues_to_summary(engine, heading):
    original = long_turn(heading)
    view = compact(engine, original)
    check_chat(engine, view, original)
    frontier = engine._last_compacted_store_id
    assert frontier > 0
    for i in range(2):
        turn = [{"role": "user", "content": f"Follow up {i}?"}, *tools(7, 180, 60 + 7 * i),
                {"role": "assistant", "content": f"Answer {i}."}]
        original.extend(turn)
        view.extend(turn)
        engine.ingest(view)
        engine.note_turn_complete()
        assert engine._store.get_session_count("S") == len(original)
    result = compact(engine, view)
    assert engine._last_compacted_store_id > frontier
    assert any("Follow up 1?" in row["content"] for row in result)
    check_chat(engine, result, original)


class MissingQuestion(AssertionError):
    """Only the uncovered question behind the task heading may satisfy this xfail."""


def test_first_question_after_task_heading_survives(engine):
    result = compact(engine, long_turn(True))
    first = engine._store.get_session_messages("S")[0]
    assert first["content"] == QUESTION
    hits = json.loads(lcm_grep({"query": "failed", "role": "user"}, engine=engine))["results"]
    assert any("What failed?" in hit["snippet"].replace(">>>", "").replace("<<<", "") for hit in hits)
    covered = engine._dag.leaf_source_ids_after("S", 0)
    assert covered
    if first["store_id"] not in covered and not any("What failed?" in row["content"] for row in result):
        raise MissingQuestion("Row 1 is searchable but neither returned nor covered by a summary")


def test_ordinary_chat_keeps_its_bytes(engine):
    rows = [{"role": "user", "content": "What failed?"}, {"role": "assistant", "content": "Nothing."}]
    before = json.dumps(rows).encode()
    assert json.dumps(compact(engine, rows)).encode() == before


def one_group():
    pairs = tools(50, 1980)
    call = pairs[0]
    call["tool_calls"] = [row["tool_calls"][0] for row in pairs[::2]]
    return [{"role": "user", "content": QUESTION}, call, *pairs[1::2],
            {"role": "assistant", "content": "The build failed."}]


@pytest.mark.parametrize("uid", ["off", "on"])
@pytest.mark.parametrize("shape", [
    "level3", "deadline", "no-answer", "unavailable", "new-question", "one-group", "tools-question",
    "locked", "conflict",
])
def test_uncovered_front(engine, monkeypatch, uid, shape):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", uid)
    monkeypatch.setattr("hermes_lcm.host_uid_emit._host_uid_capability", True)
    original = one_group() if shape == "one-group" else long_turn(shape != "tools-question")
    if shape.endswith("question"):
        original.append({"role": "user", "content": "What about the next build?"})
    for i, row in enumerate(original):
        row["message_uid"] = f"host-{i}"
    assert count_messages_tokens(original) >= engine.threshold_tokens
    assert engine._config.survival_fit

    def timeout(**kw):
        raise SweepBudgetExhausted()

    def refuse_publication(*args, **kwargs):
        if shape == "locked":
            raise sqlite3.OperationalError("database is locked")
        raise LifecyclePublicationConflictError("publication conflict")

    with monkeypatch.context() as patch:
        if shape == "level3":
            patch.setattr("hermes_lcm.engine.summarize_with_escalation", lambda **kw: ("x", 3))
        if shape == "deadline":
            patch.setattr("hermes_lcm.engine.summarize_with_escalation", timeout)
        if shape == "no-answer":
            patch.setattr("hermes_lcm.engine.summarize_with_escalation", summarize_with_escalation)
            provider = _provider(patch, None)
        if shape == "unavailable":
            patch.setattr(engine, "_summary_route_available", lambda: False)
        if shape in {"locked", "conflict"}:
            patch.setattr(engine, "_publish_leaf_node", refuse_publication)
        view = compact(engine, original)
        if shape == "no-answer":
            assert provider.calls
    if shape.endswith("question"):
        assert view[-1] == original[-1]
        assert engine._last_compacted_store_id > 0
    else:
        assert view == original
        if shape in {"locked", "conflict"}:
            assert engine.last_compression_status == "error"
        else:
            assert engine._no_progress_hold_active() or engine._sweep_budget_hold_active()
        now = time.monotonic()
        monkeypatch.setattr(time, "monotonic", lambda: now + _SWEEP_BUDGET_HOLD_SECONDS + 1)
    if engine._last_compacted_store_id:
        check_chat(engine, view, original)
    frontier = engine._last_compacted_store_id
    view = list(view)
    size = 1000 if frontier else 180
    for i in range(2):
        turn = [{"role": "user", "content": f"Follow up {i}?"}, *tools(9, size, 60 + 9 * i),
                {"role": "assistant", "content": f"Answer {i}."}]
        if original[-1]["role"] == "user":
            turn.insert(0, {"role": "assistant", "content": "The next build passed."})
        for index, row in enumerate(turn, len(original)):
            row["message_uid"] = f"host-{index}"
        original.extend(turn)
        view.extend(turn)
        engine.ingest(view)
        engine.note_turn_complete()
        assert engine._store.get_session_count("S") == len(original)
    result = compact(engine, view)
    assert engine._last_compacted_store_id > frontier, engine._last_compression_noop_reason
    check_chat(engine, result, original)


@pytest.fixture
def ignore_question(engine, monkeypatch):
    from hermes_lcm import message_patterns
    from tests.engine_helpers import _FakeTimeoutRegexEngine

    monkeypatch.setattr(message_patterns, "_regex_engine", _FakeTimeoutRegexEngine)
    patterns = engine._config.ignore_message_patterns = ["^Ignore this"]
    engine._compiled_ignore_message_patterns = message_patterns.compile_message_patterns(patterns)


@pytest.mark.parametrize("uid", ["off", "on"])
@pytest.mark.parametrize("following", [False, True], ids=["alone", "followed"])
def test_ignored_group_only_leaves_if_an_exchange_remains(engine, monkeypatch, ignore_question, uid, following):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", uid)
    monkeypatch.setattr("hermes_lcm.host_uid_emit._host_uid_capability", True)
    rows = one_group()
    rows[0]["content"] = "Ignore this question"
    if following:
        rows.extend([{"role": "user", "content": "What about the next build?"},
                     {"role": "assistant", "content": "It passed."}])
    for i, row in enumerate(rows):
        row["message_uid"] = f"host-{i}"
    assert count_messages_tokens(rows) >= engine.threshold_tokens
    assert compact(engine, rows) == (rows[-2:] if following else rows[1:])


@pytest.mark.parametrize("uid", ["off", "on"])
@pytest.mark.parametrize("recovery", [False, True], ids=["assembly", "recovery"])
def test_only_a_cap_that_cuts_the_tail_strips_its_leading_answer(engine, monkeypatch, uid, recovery):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", uid)
    monkeypatch.setattr("hermes_lcm.host_uid_emit._host_uid_capability", True)
    rows = [{"role": "user", "content": "Old question " * 200},
            {"role": "assistant", "content": "Old answer"},
            {"role": "user", "content": "Next question?"}]
    for i, row in enumerate(rows):
        row["message_uid"] = f"host-{i}"
    cap = count_messages_tokens(rows[1:]) + 10
    assert engine._assemble_context(None, rows, cap, stub_over_cap_tool_results=recovery) == rows[2:]
    assert engine._assemble_context(None, rows[1:], cap, stub_over_cap_tool_results=recovery) == rows[1:]


@pytest.mark.parametrize("heading", [True, False], ids=["task-heading", "tools-only"])
def test_ignored_exchange_does_not_cost_an_earlier_tool_group(engine, monkeypatch, ignore_question, heading):
    rows = long_turn(heading)
    split = 3 if heading else 2
    exchange = [{"role": "user", "content": "Ignore this question"},
                {"role": "assistant", "content": "Reply to the ignored question"}]
    rows.insert(split, {"role": "user", "content": "Keep going"})
    monkeypatch.setattr("hermes_lcm.engine.summarize_with_escalation", lambda **kw: ("x", 3))
    result = compact(engine, [*rows[:split], *exchange, *rows[split:]])
    assert result == rows


def test_standalone_task_heading_stays_scaffold_while_joined_question_is_preserved(engine):
    from hermes_lcm.reconcile import (
        _PRESERVED_TODO_CONTEXT_PREFIX,
        _TODO_CLOSING_LINE,
        _is_whole_preserved_todo_text,
    )

    standalone_items = (
        f"{_PRESERVED_TODO_CONTEXT_PREFIX}\n"
        "- [>] Finish rollout (in_progress)\n"
        "- [ ] Verify metrics (pending)"
    )
    standalone_closed = f"{standalone_items}\n{_TODO_CLOSING_LINE}"
    standalone_multiline = (
        f"{_PRESERVED_TODO_CONTEXT_PREFIX}\n"
        "- [ ] 1. first line\n\nsecond line (pending)"
    )
    standalone_plain = f"{_PRESERVED_TODO_CONTEXT_PREFIX}\n1. Check logs\n2. Restart worker"
    joined_question = f"{standalone_items}\n\nWhy did the canary spike after deploy?"
    joined_closed_question = f"{standalone_closed}\n\nWhy did the canary spike after deploy?"
    joined_plain_question = f"{standalone_plain}\n\nShould we roll back now?"

    assert _is_whole_preserved_todo_text(standalone_items) is True
    assert _is_whole_preserved_todo_text(standalone_closed) is True
    assert _is_whole_preserved_todo_text(standalone_multiline) is True
    assert _is_whole_preserved_todo_text(standalone_plain) is True
    assert _is_whole_preserved_todo_text(joined_question) is False
    assert _is_whole_preserved_todo_text(joined_closed_question) is False
    assert _is_whole_preserved_todo_text(joined_plain_question) is False
    assert engine._is_preserved_todo_context_message({"role": "user", "content": standalone_items}) is True
    assert engine._is_preserved_todo_context_message({"role": "user", "content": standalone_closed}) is True
    assert engine._is_preserved_todo_context_message({"role": "user", "content": joined_question}) is False
    assert engine._is_preserved_todo_context_message({"role": "user", "content": joined_closed_question}) is False


def test_todo_closing_status_ahead_matches_suffix_scan():
    from hermes_lcm.reconcile import (
        _PRESERVED_TODO_CONTEXT_PREFIX,
        _PRUNED_SKILL_RELOAD_NOTICE_HEADER,
        _TODO_CLOSING_LINE,
        _TODO_ITEM_END_RE,
        _TODO_ITEM_LINE_RE,
        _todo_closing_status_ahead,
    )

    def reference_has_closing(lines: list[str], start_index: int) -> bool:
        for follow in lines[start_index:]:
            if _TODO_ITEM_LINE_RE.match(follow):
                return False
            if _TODO_ITEM_END_RE.search(follow):
                return True
        return False

    cases = [
        f"{_PRESERVED_TODO_CONTEXT_PREFIX}\n- [ ] 1. single (pending)",
        f"{_PRESERVED_TODO_CONTEXT_PREFIX}\n- [ ] 1. first\n\nsecond (pending)\n- [>] 2. next (in_progress)",
        f"{_PRESERVED_TODO_CONTEXT_PREFIX}\n- [ ] 1. unclosed\n\nWhy did the job fail?",
        f"{_PRESERVED_TODO_CONTEXT_PREFIX}\n- [ ] 1. unclosed\n- [ ] 2. closed (pending)\n\nWhy did the job fail?",
        (
            f"{_PRESERVED_TODO_CONTEXT_PREFIX}\n"
            "- [ ] 1. multi\n"
            f"{_TODO_CLOSING_LINE}\n"
            "still inside\n\n"
            "done (completed)\n"
            f"{_TODO_CLOSING_LINE}\n\n"
            "User question after closing line"
        ),
        (
            f"{_PRESERVED_TODO_CONTEXT_PREFIX}\n"
            "- [ ] 1. multi\n\n"
            "continued (pending)\n\n"
            f"{_PRUNED_SKILL_RELOAD_NOTICE_HEADER}\n"
            "reload first\n\n"
            "User question after notice"
        ),
        f"{_PRESERVED_TODO_CONTEXT_PREFIX}\n- [ ] 1. unclosed\n\n- [ ] 2. next item\n\nstill item 2 (pending)",
        f"{_PRESERVED_TODO_CONTEXT_PREFIX}\n- [ ] 1. trailing unclosed",
    ]
    for text in cases:
        lines = text.split("\n")
        for base_idx in range(2, len(lines) + 1):
            ahead = _todo_closing_status_ahead(lines, base_idx)
            expected = [reference_has_closing(lines, idx) for idx in range(base_idx, len(lines) + 1)]
            assert ahead == expected


def test_todo_annotation_span_preserves_boundaries_at_linear_scale():
    import time
    from hermes_lcm.reconcile import (
        _PRESERVED_TODO_CONTEXT_PREFIX,
        _PRUNED_SKILL_RELOAD_NOTICE_HEADER,
        _TODO_CLOSING_LINE,
        _is_whole_preserved_todo_text,
        _todo_annotation_span,
    )

    unclosed_then_question = f"{_PRESERVED_TODO_CONTEXT_PREFIX}\n- [ ] 1. unclosed\n\nWhy did the job fail?"
    assert _todo_annotation_span(unclosed_then_question, 0) == len(f"{_PRESERVED_TODO_CONTEXT_PREFIX}\n- [ ] 1. unclosed")
    assert _is_whole_preserved_todo_text(unclosed_then_question) is False

    unclosed_then_closed_then_question = (
        f"{_PRESERVED_TODO_CONTEXT_PREFIX}\n- [ ] 1. unclosed\n- [ ] 2. closed (pending)\n\nWhy did the job fail?"
    )
    assert _todo_annotation_span(unclosed_then_closed_then_question, 0) == len(
        f"{_PRESERVED_TODO_CONTEXT_PREFIX}\n- [ ] 1. unclosed\n- [ ] 2. closed (pending)"
    )
    assert _is_whole_preserved_todo_text(unclosed_then_closed_then_question) is False

    multi_with_notice_head = (
        f"{_PRESERVED_TODO_CONTEXT_PREFIX}\n- [ ] 1. multi\n\ncontinued (pending)\n\n"
        f"{_PRUNED_SKILL_RELOAD_NOTICE_HEADER}\nreload first"
    )
    multi_with_notice_and_q = f"{multi_with_notice_head}\n\nUser question after notice"
    assert _todo_annotation_span(multi_with_notice_and_q, 0) == len(multi_with_notice_head)
    assert _is_whole_preserved_todo_text(multi_with_notice_and_q) is False
    assert _is_whole_preserved_todo_text(multi_with_notice_head) is True

    closed_multi_head = (
        f"{_PRESERVED_TODO_CONTEXT_PREFIX}\n- [ ] 1. multi\n{_TODO_CLOSING_LINE}\nstill inside\n\n"
        f"done (completed)\n{_TODO_CLOSING_LINE}"
    )
    closed_multi_and_q = f"{closed_multi_head}\n\nUser question after closing line"
    assert _todo_annotation_span(closed_multi_and_q, 0) == len(closed_multi_head)
    assert _is_whole_preserved_todo_text(closed_multi_and_q) is False

    long_multiline = (
        f"{_PRESERVED_TODO_CONTEXT_PREFIX}\n- [ ] 1. explain\n"
        + ("line\n" * 8000)
        + "done (pending)"
    )
    t0 = time.perf_counter()
    assert _todo_annotation_span(long_multiline, 0) == len(long_multiline)
    assert _is_whole_preserved_todo_text(long_multiline) is True
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5, f"expected linear-time scan, took {elapsed:.3f}s"

    long_with_question = long_multiline + "\n\nActual user question"
    assert _todo_annotation_span(long_with_question, 0) == len(long_multiline)
    assert _is_whole_preserved_todo_text(long_with_question) is False
