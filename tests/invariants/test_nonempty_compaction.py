"""A gateway chat without a system row must not pass the stub-first size check as an empty list."""

import json
from copy import deepcopy
from itertools import count

import pytest

from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.tokens import count_messages_tokens
from hermes_lcm.tools import lcm_grep
from tests.test_issue_671_stub_first_exit import _trial, payload_of, tool_pair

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
    assert [engine._store.to_openai_msg(row) for row in stored] == original
    nodes = engine._summary_frontier_nodes()
    assert nodes and all(node.summary in result[0]["content"] for node in nodes)
    # Every call and result is either covered together or still present, in order, through the last answer.
    covered = set(engine._dag.leaf_source_ids_after("S", 0))
    for call, reply in zip(stored, stored[1:]):
        if call["tool_calls"]:
            assert (call["store_id"] in covered) == (reply["store_id"] in covered)
    # The first question has its own strict xfail below. A future repair may also return it verbatim.
    tail = [row for row, saved in zip(original, stored)
            if saved["store_id"] not in covered and row["content"] != QUESTION]
    assert [row for row in result[1:] if row["content"] != QUESTION] == tail
    assert result[-3:] == original[-3:]


@pytest.mark.parametrize("heading", [True, False], ids=["task-heading", "tools-only"])
def test_empty_trial_continues_to_summary(engine, heading):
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


def test_empty_trial_never_starts_final_assembly(engine, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("an empty trial reached the writing assembly")

    monkeypatch.setattr(engine, "_finalize_stub_first_exit", unexpected)
    rows = tools(1, 180)
    assert _trial(engine, rows, count_messages_tokens(rows)) is None


def test_empty_final_assembly_undoes_the_exit(engine, monkeypatch, caplog):
    # The writing assembly can differ from the trial (#726). Only the second result is empty.
    assemble = engine._assemble_committed_compaction_context

    def empty_final(*args, **kwargs):
        result = assemble(*args, **kwargs)
        if not kwargs.get("persist", True):
            return result
        engine._pending_emission_candidates.append("from rejected assembly")
        return []

    engine._pending_emission_candidates = ["before"]
    monkeypatch.setattr(engine, "_assemble_committed_compaction_context", empty_final)
    rows = [{"role": "user", "content": "What failed?"}, *tools(1, 180)]
    assert _trial(engine, rows, count_messages_tokens(rows)) is None
    assert engine._pending_emission_candidates == ["before"]
    assert "the final assembly missed the target" in caplog.text
    assert engine._last_stub_first_exit is None


class MissingQuestion(AssertionError):
    """Only the uncovered question behind the task heading may satisfy this xfail."""


@pytest.mark.xfail(
    strict=True, raises=MissingQuestion,
    reason="#4007: the task heading makes the whole first user row look regenerated, even with a question after it",
)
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
