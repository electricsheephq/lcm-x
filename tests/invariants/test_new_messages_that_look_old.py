"""A new message that looks like a stored one is stored. The rule for a tool result without a name (#2886) takes a message for
a stored one in another form; every test here is about a message that only looks like that."""
import json
from copy import deepcopy

import pytest

from tests.test_issue_1674_known_ids import (
    Chat, default_mode, keys, lived, loaded, opened, question_taken_back, started, stored)

pytestmark = pytest.mark.issue(2886)
__all__ = ["default_mode"]  # a fixture of the imported module: ids on as shipped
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


def forget_names(path):
    """The store as an older version wrote it."""
    with opened(path) as engine:
        engine._store._conn.execute("UPDATE messages SET tool_name = NULL WHERE tool_name = 'web_lookup'")
        engine._store._conn.commit()


NEW = {
    "the same tool, arguments and error": lambda chat: unknown_tool(chat, "two"),
    "the same question too": lambda chat: unknown_tool(chat, "two", question="look it up"),
    "the same call id": lambda chat: unknown_tool(chat, "two", "one-call"),
    "another tool under the same call id": lambda chat: unknown_tool(chat, "two", "one-call", tool="web_find"),
    "only the question again": lambda chat: [chat.row("two-question", "user", "look it up")],
}


@pytest.mark.parametrize("new", NEW.values(), ids=NEW)
@pytest.mark.parametrize("start", ["warm", "cold", "cold, stored without names"])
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
        if start != "cold":
            forget_names(path)
        more = new(chat)
        added = [row[:3] for row in started(path, [*reloaded(old), *deepcopy(more)])]
    assert added[-len(more):] == keys(more)
