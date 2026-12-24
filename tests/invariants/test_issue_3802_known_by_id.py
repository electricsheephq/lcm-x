"""#3802, the same messages in another order or form. Hermes keeps a message's id when it shows the message in another place or
with another text: a message sent into a running turn, a picture question, a stopped tool call, a reply that never came. When
such a chat comes back after a compaction that Hermes dropped, the next compaction must go on (I1, I2)."""

import uuid
from copy import deepcopy

import pytest

from tests.invariants.test_issue_3802_cut_after_undo import STALL, _forget, _goes_on, chat

__all__ = ["chat"]  # the fixture
STOPPED = '{"output": "[Command interrupted]", "exit_code": 130, "error": null}'
UNKNOWN = ("[Orphan recovery: interrupted side-effecting tool may have executed; its effect is UNKNOWN. "
           "Inspect state before retrying.]")
SHUTDOWN = ("Gateway shutting down: this turn was interrupted and will not be run again. "
            "Send your message again once Hermes is back.")


def add(chat, role, content, **more):
    row = {"role": role, "content": content, "timestamp": chat.now(), "message_uid": uuid.uuid4().hex, **more}
    chat.rows.append(row)
    chat.sent.append(row)
    chat.engine.ingest(deepcopy(chat.rows))
    return row


def shown_as(chat, row, content):
    chat.rows[next(at for at, other in enumerate(chat.rows) if other is row)] = {**row, "content": content}


def sent_into_a_turn(chat):
    """Stored behind the reply, shown in front of it."""
    chat.say("user")
    chat.say("assistant")
    chat.say("assistant", "[m900] The build is done.")
    chat.rows[-2], chat.rows[-1] = chat.rows[-1], chat.rows[-2]
    return lambda: None


def stopped_tool(chat):
    chat.say("user")
    call = {"id": "c1", "type": "function", "function": {"name": "terminal", "arguments": '{"command": "make"}'}}
    add(chat, "assistant", "", tool_calls=[call])
    result = add(chat, "tool", STOPPED, tool_call_id="c1", tool_name="terminal")
    return lambda: shown_as(chat, result, UNKNOWN)


def reply_that_never_came(chat):
    chat.say("user")
    reply = add(chat, "assistant", "")
    return lambda: shown_as(chat, reply, SHUTDOWN)


def picture(chat):
    """Stored with the picture first, and as text when Hermes loads the chat."""
    text = "[m901] " + "What is on this picture? " * 20
    row = add(chat, "user", [{"type": "text", "text": text}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}])
    shown_as(chat, row, text)
    chat.engine.shutdown()
    chat.open()
    chat.say("assistant")
    return lambda: None


FORMS = [sent_into_a_turn, stopped_tool, reply_that_never_came, picture]


@pytest.mark.parametrize("later", [1, 3])
@pytest.mark.parametrize("form", FORMS, ids=lambda form: form.__name__)
def test_the_next_compaction_goes_on(chat, form, later):
    chat = chat(2)
    load = form(chat)
    for _ in range(later):
        chat.turn()
    chat.dropped_compaction("stop")
    load()
    chat.engine.shutdown()
    chat.open()
    _goes_on(chat)


@pytest.mark.parametrize("form", FORMS, ids=lambda form: form.__name__)
def test_a_row_that_no_summary_holds_stops_it(chat, form):
    chat = chat(2)
    load = form(chat)
    chat.turn()
    chat.dropped_compaction("stop")
    load()
    chat.engine.shutdown()
    chat.open()
    _forget(chat, chat.stored[1]["store_id"])
    before, after, reason = chat.go_on()
    assert (after, reason) == (before, STALL)
    assert not chat.missing()


@pytest.mark.parametrize("words", [UNKNOWN + "\n\nand one more thing", "[Orphan recovery: read [this] first]", "Done."])
def test_words_that_are_not_a_notice_stay_in_the_list(chat, words):
    """What a summary does not hold is never dropped on the id's word alone."""
    chat = chat(2)
    stopped_tool(chat)
    result = chat.rows[-1]
    chat.turn()
    chat.dropped_compaction("stop")
    shown_as(chat, result, words)
    chat.engine.shutdown()
    chat.open()
    chat.go_on()
    assert not chat.missing()
    assert any(row["content"] == words for row in chat.rows) or any(row["content"] == words for row in chat.stored)
