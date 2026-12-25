"""A new message that looks like a stored one is stored. The rule for a tool result without a name (#2886) takes a message for
a stored one in another form; every test here is about a message that only looks like that."""
import json
from copy import deepcopy

import pytest

from tests.test_host_uid_shadow import _state_db
from tests.test_issue_1674_known_ids import (
    Chat, default_mode, keys, lived, loaded, opened, question_taken_back, started, stored, summaries)

pytestmark = pytest.mark.issue(2886)
__all__ = ["default_mode", "summaries"]  # fixtures of the imported module: ids on as shipped
UNKNOWN = "Error: tool 'web_lookup' does not exist. Available tools: read_file, terminal"


def unknown_tool(chat, name, call_id=None, question=None, tool="web_lookup"):
    """A turn in which the model calls a tool that does not exist: Hermes builds the result with ``name`` only."""
    call_id = call_id or f"{name}-call"
    return [chat.row(f"{name}-question", "user", question),
            chat.row(f"{name}-ask", "assistant", "", tool_calls=[
                {"id": call_id, "type": "function", "function": {"name": tool, "arguments": json.dumps({"q": "x"})}}]),
            chat.row(f"{name}-result", "tool", UNKNOWN, tool_call_id=call_id, name=tool),
            chat.row(f"{name}-answer", "assistant")]


def reloaded(rows):
    """The chat as Hermes loads it: its save fills ``tool_name`` from ``name``."""
    rows = loaded(rows)
    for row in rows:
        if row["role"] == "tool":
            row["tool_name"] = row.pop("name", None) or row.get("tool_name")
    return rows


NEW = {
    "the same tool, arguments and error": lambda chat: unknown_tool(chat, "two"),
    "the same question too": lambda chat: unknown_tool(chat, "two", question="look it up"),
    "the same call id": lambda chat: unknown_tool(chat, "two", "one-call"),
    "another tool under the same call id": lambda chat: unknown_tool(chat, "two", "one-call", tool="web_find"),
    "only the question again": lambda chat: [chat.row("two-question", "user", "look it up")],
}


@pytest.mark.parametrize("new", NEW.values(), ids=NEW)
@pytest.mark.parametrize("start", ["warm", "cold"])
def test_a_new_message_is_stored(tmp_path, start, new):
    chat, path = Chat(), tmp_path / "chat"
    lived(path, chat)
    old = [*question_taken_back(chat), *unknown_tool(chat, "one", question="look it up")]
    if start == "warm":
        with opened(path) as engine:
            engine.ingest(old)
            before, more = len(stored(engine)), new(chat)
            engine.ingest([*old, *deepcopy(more)])
            added = [row[:3] for row in stored(engine)[before:]]
    else:
        started(path, old)
        more = new(chat)
        added = [row[:3] for row in started(path, [*reloaded(old), *deepcopy(more)])]
    assert added[-len(more):] == keys(more)


def test_a_call_id_that_comes_again_after_a_compaction(tmp_path, summaries):
    """Hermes keeps call ids apart only within the list it holds. When a compaction has taken the first call out of it, the same
    call can come under the same id with the same error, as a new message. (With a tool name in the stored row it is lost.)"""
    chat, path = Chat(), tmp_path / "chat"
    path.mkdir()
    _state_db(path, [("S", None, None)])
    rows = [*chat.turn("first"), *unknown_tool(chat, "one")]
    with opened(path, fresh_tail_count=4, leaf_chunk_tokens=200) as engine:
        engine.ingest(deepcopy(rows))
        for number in range(3):
            rows = [*rows, *chat.turn(f"later-{number}")]
            out = engine.compress(deepcopy(rows), current_tokens=40_000, force=True)
            assert engine._last_compression_status == "compacted", engine._last_compression_noop_reason
            rows = [row if row.get("message_uid") else chat.row(f"later-head-{number}-{at}", row["role"], row["content"])
                    for at, row in enumerate(out)]
            engine.on_session_start("S", boundary_reason="compression", old_session_id="S", platform="telegram",
                                    context_length=48_000, conversation_id="conv")
            engine.ingest(deepcopy(rows))
    assert not any(call["id"] == "one-call" for row in rows for call in row.get("tool_calls") or ())
    more = unknown_tool(chat, "two", "one-call")
    assert [row[:3] for row in started(path, [*reloaded(rows), *deepcopy(more)])] == keys(more)
