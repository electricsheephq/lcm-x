"""#3802, the same messages in another order or form. Hermes keeps a message's id when it shows the message in another place or
with another text: a message sent into a running turn, a picture question, a stopped tool call, a reply that never came. When
such a chat comes back after a compaction that Hermes dropped, the next compaction must go on (I1, I2)."""

import uuid
from copy import deepcopy

import pytest

from tests.invariants.test_issue_3802_cut_after_undo import _forget, _goes_on, chat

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


def called(chat, output):
    chat.say("user")
    name = f"call-{len(chat.rows)}"
    call = {"id": name, "type": "function", "function": {"name": "terminal", "arguments": '{"command": "make"}'}}
    add(chat, "assistant", "", tool_calls=[call])
    return add(chat, "tool", output, tool_call_id=name, tool_name="terminal")


def sent_into_a_turn(chat):
    """Stored behind the reply, shown in front of it."""
    called(chat, f"built {len(chat.rows)}")
    chat.say("assistant")
    chat.say("user", "[m900] The build is done.")
    chat.rows[-2], chat.rows[-1] = chat.rows[-1], chat.rows[-2]
    return lambda: None


def stopped_tool(chat):
    result = called(chat, STOPPED)
    chat.say("assistant")
    return lambda: shown_as(chat, result, UNKNOWN)


def picture(chat):
    """Stored with the picture, and as text once Hermes loads the chat."""
    text = "[m901] " + "What is on this picture? " * 20
    row = {"role": "user", "timestamp": chat.now(), "message_uid": uuid.uuid4().hex, "content": [
        {"type": "text", "text": text}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}
    chat.rows.append(row)
    chat.engine.ingest(deepcopy(chat.rows))
    row["content"] = text
    chat.sent.append(row)
    chat.engine.shutdown()
    chat.open()
    chat.say("assistant")
    return lambda: None


def reply_that_never_came(chat):
    """Stored empty when the gateway stops, and shown as Hermes' notice from the next start on."""
    chat.say("user")
    reply = add(chat, "assistant", "")
    chat.engine.shutdown()
    shown_as(chat, reply, SHUTDOWN)
    chat.open()
    return lambda: None


def deliveries_and_a_question(chat):
    """Stored one by one, and shown as one message once Hermes loads the chat."""
    for text in ("[m902] Scheduled job: the news.", "[m903] Scheduled job: the weather.", "[m904] What do you make of it?"):
        chat.say("user", text)
    first, *more = chat.rows[-3:]
    chat.say("assistant")
    return lambda: chat.rows.__setitem__(slice(at := chat.rows.index(first), at + 3), [{
        **first, "content": "\n\n".join(row["content"] for row in (first, *more)),
        "_absorbed_message_uids": [row["message_uid"] for row in more]}])


def reply_the_summary_holds(chat):
    """The list shows a reply and the message sent after it, joined, behind a summary that holds both."""
    chat.turn()
    chat.say("assistant", "[m905] The build is done.")
    reply, sent = chat.rows[-2:]
    compacted(chat)
    assert reply not in chat.rows and sent not in chat.rows
    chat.rows.insert(1, {**reply, "content": f"{reply['content']}\n{sent['content']}", "_absorbed_message_uids": [sent["message_uid"]]})
    chat.engine.shutdown()
    chat.open()
    chat.say("assistant")
    return lambda: None


FORMS = {"order": [sent_into_a_turn], "stopped tool": [stopped_tool], "order and stopped tool": [sent_into_a_turn, stopped_tool],
         "order and picture": [picture, sent_into_a_turn], "order and no reply": [reply_that_never_came, sent_into_a_turn],
         "joined questions": [deliveries_and_a_question], "order and joined questions": [sent_into_a_turn, deliveries_and_a_question],
         "reply under the summary": [reply_the_summary_holds]}


def compacted(chat):
    while True:
        chat.say("user")
        if chat.engine.should_compress(chat.size):
            break
        chat.say("assistant")
    _goes_on(chat)
    chat.paid.clear()


def came_back(chat, form, later=1, before=False):
    """The chat after a compaction whose summaries are stored and that Hermes dropped, loaded by a new gateway."""
    if before:
        compacted(chat)
    loads = [message(chat) for message in FORMS[form]]
    for _ in range(later):
        chat.turn()
    chat.dropped_compaction("stop")
    for load in loads:
        load()
    chat.engine.shutdown()
    chat.open()


@pytest.mark.parametrize("mode", ["shadow", "on"])
@pytest.mark.parametrize("later, before", [(1, False), (3, False), (1, True)], ids=["1", "3", "compacted before"])
@pytest.mark.parametrize("form", FORMS)
def test_the_next_compaction_goes_on(chat, form, later, before, mode, monkeypatch):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    chat = chat(2)
    came_back(chat, form, later, before)
    _goes_on(chat)


@pytest.mark.parametrize("before", [False, True], ids=["first", "compacted before"])
@pytest.mark.parametrize("form", FORMS)
def test_a_row_that_no_summary_holds_is_kept(chat, form, before):
    chat = chat(2)
    came_back(chat, form, before=before)
    shown = "\n".join(str(row["content"]) for row in chat.rows[1:-3])
    kept = next(row for row in chat.stored if str(row["content"]).startswith("[m") and row["content"] in shown)
    _forget(chat, kept["store_id"])
    chat.go_on()
    assert kept["content"].strip() in "\n".join(str(row["content"]) for row in chat.rows)


@pytest.mark.parametrize("stored, words", [
    (STOPPED, UNKNOWN + "\n\nand one more thing"), (STOPPED, "[Orphan recovery: read [this] first]"), (STOPPED, "Done."),
    (STOPPED, "[Orphan recovery: the export lost 14 rows]"), ("", SHUTDOWN + " Copied 14 files."),
    ("", "Gateway shutting down: this turn was interrupted after 14 files")])
def test_words_that_are_not_a_notice_stay_in_the_list(chat, stored, words):
    """What a summary does not hold is never dropped on the id's word alone."""
    chat = chat(2)
    if stored:
        shown = called(chat, stored)
        chat.say("assistant")
    else:
        chat.say("user")
        shown = add(chat, "assistant", stored)
    chat.turn()
    chat.dropped_compaction("stop")
    shown_as(chat, shown, words)
    chat.engine.shutdown()
    chat.open()
    chat.go_on()
    assert not chat.missing()
    assert any(row["content"] == words for row in chat.rows) or any(row["content"] == words for row in chat.stored)
