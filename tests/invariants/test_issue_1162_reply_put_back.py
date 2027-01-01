"""#1162: after a compaction Hermes puts the reply it has just delivered back behind LCM-X's block, though a summary covers it.
A large message behind it leaves it alone in the next leaf. The pass must go on, and nothing may get lost (I1, I2)."""

import logging
import uuid
from collections import Counter
from copy import deepcopy

import pytest

from hermes_lcm import externalize
from hermes_lcm.engine import LCMEngine
from tests.invariants.test_issue_3802_cut_after_undo import SID, STALL, _forget, _numbers, chat, row_of  # noqa: F401

TOOK = "of a reply out of the list that the summaries in front of it cover"
PICTURE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo" + "A" * 400}}


def _reply(c, kind):
    """What Hermes delivers last before the compaction; every row of it goes back into the list."""
    first = len(c.rows)
    if kind.startswith("tools"):
        c.say("assistant", "[m9001] I look first.")
        c.rows[-1]["tool_calls"] = [{"id": "call-1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]
        c.say("tool", "[m9002] the file")
        c.rows[-1]["tool_call_id"] = "call-1"
    c.say("assistant", "Done." if kind.endswith("short") else None)
    return c.rows[first:]


def _pictures(c, count=20):
    """One message with pictures, more than a leaf takes."""
    row = {"role": "user", "timestamp": c.now(), "content": [{"type": "text", "text": "[m9003] What is on them?"}, *[PICTURE] * count]}
    if c.ids:
        row["message_uid"] = uuid.uuid4().hex
    c.rows.append(row)
    c.engine.ingest(deepcopy(c.rows))
    return row


def _compacted(c, kind="text"):
    """A long chat, a reply, and twenty pictures that bring the compaction. Hermes puts the reply back in front of them."""
    if kind.endswith("short"):  # the same word was the answer before
        c.say("user")
        c.say("assistant", "Done.")
    while c.size + 31_000 < c.engine.threshold_tokens:
        c.turn()
    c.say("user")
    reply = _reply(c, kind)
    pictures = _pictures(c)
    assert c.engine.should_compress(c.size)
    after = c.compress()
    assert len(after) == 2 and after[1]["content"] == pictures["content"], "the block and the pictures are left"
    c.engine.on_session_end(SID, deepcopy(c.rows))
    c.open(boundary_reason="compression", old_session_id=SID)
    c.rows = [{**after[0], "timestamp": c.now()}, *reply, pictures]
    return reply


def _next(c, caplog, soon=False):
    """The chat goes on to its next compaction. ``soon``: more pictures bring it, and all but the reply is still new."""
    if c.rows[-1]["role"] == "user":
        c.say("assistant")
    if soon:
        _pictures(c, 60)
    else:
        c.say("user")
    for _ in range(40):
        if c.engine.should_compress(c.size):
            break
        c.say("assistant")
        c.say("user")
    assert c.engine.should_compress(c.size)
    before, frontier = c.size, c.engine._last_compacted_store_id
    caplog.clear()
    c.rows = [row if "timestamp" in row else {**row, "timestamp": c.now()} for row in c.compress()]
    return before, frontier


@pytest.fixture
def log(caplog):
    caplog.set_level(logging.INFO, logger="hermes_lcm")
    return caplog


@pytest.mark.parametrize("ids", [True, False], ids=["ids", "no-ids"])
@pytest.mark.parametrize("soon", [False, True], ids=["", "more pictures"])
@pytest.mark.parametrize("kind", ["text", "short", "tools", "tools-short"])
def test_the_next_compaction_goes_on(chat, log, kind, soon, ids):  # noqa: F811
    """A plain reply goes along with the pictures behind it. A reply with a tool call stands alone, and the pass stopped there."""
    c = chat(ids=ids)
    reply = _compacted(c, kind)
    if kind.endswith("short"):  # and it is the answer again later
        c.say("assistant", "Done.")
        c.say("user")
    before, frontier = _next(c, log, soon)
    assert STALL not in log.text
    assert c.engine._last_compacted_store_id > frontier and c.size < before * 0.8
    assert (TOOK in log.text) == kind.startswith("tools")
    assert c.missing() == []
    read = Counter(n for call in c.paid for n in call)
    assert all(read[n] == 1 for row in reply for n in _numbers(row["content"])), "no summary reads the reply again"


@pytest.mark.parametrize("what", ["new reply", "with the question", "older block", "said twice"])
def test_what_no_shown_summary_covers_stays(chat, log, what):  # noqa: F811
    c = chat()
    reply = _compacted(c, "tools")
    if what == "new reply":  # LCM-X never got it before
        c.rows[3] = {**reply[2], "content": "[m9009] another answer", "message_uid": "other"}
        c.sent.append(c.rows[3])
    if what == "with the question":
        c.rows.insert(1, next(row for row in c.sent[::-1] if row["role"] == "user"))
    if what == "older block":  # the block in the list does not show the newest summary, which covers the reply
        parts = c.rows[0]["content"].split("\n\n---\n\n")
        assert len(parts) > 2
        c.rows[0] = {**c.rows[0], "content": "\n\n---\n\n".join(parts[:-1])}
    if what == "said twice":  # the second one has no summary
        c.rows.insert(4, {**reply[2], "timestamp": c.now(), "message_uid": "second"})
        c.sent.append(c.rows[4])
    _next(c, log)
    print("STAYS", what, TOOK in log.text, STALL in log.text, [str(r["content"])[:9] for r in c.rows][:6], c.missing(), c.engine._last_compression_noop_reason)
    assert TOOK not in log.text
    if what != "older block":
        assert c.missing() == []


@pytest.mark.parametrize("what", ["nothing", "an older block", "a row without a summary", "the same words in a new row", "a joined part",
                                  "words behind a marker"])
def test_each_message_needs_a_row_that_the_block_covers(chat, log, what, monkeypatch):  # noqa: F811
    """The pass stands before the reply that it took out in the first test, and one thing has changed: the reply stays."""
    c, seen = chat(), []
    reply = _compacted(c, "tools")
    real = LCMEngine._takes_out_a_covered_reply

    def look(engine, state, leaf):
        if not seen:
            block, *rest = state.anchor_source_messages
            if what == "an older block":
                parts = block["content"].split("\n\n---\n\n")
                assert len(parts) > 2
                state.anchor_source_messages = [{**block, "content": "\n\n---\n\n".join(parts[:-1])}, *rest]
            if what == "a row without a summary":
                _forget(c, row_of(c, reply[1]))
            if what == "the same words in a new row":
                engine._store.append_batch(SID, [{"role": "assistant", "content": reply[2]["content"], "timestamp": c.now()}])
            if what == "a joined part":  # Hermes joined two rows to one message, and no summary holds the second
                part, = engine._store.append_batch(SID, [{"role": "assistant", "content": "[m9010] a second part", "timestamp": c.now()}])
                held = {id(leaf.selected_raw_chunk[0]): {row_of(c, reply[0]), part}}
                monkeypatch.setattr(engine, "_host_uid_joined_parts", lambda _rows: held)
            if what == "words behind a marker":  # the marker stands for the reply's payload, the words are new
                row = leaf.selected_raw_chunk[-1]
                marker = externalize.maybe_externalize_payload(
                    row["content"], role="assistant", session_id=SID, config=engine._config, hermes_home=engine._hermes_home, force=True)
                row["content"] = marker["placeholder"] + "\n\n[m9011] new words"
        seen.append(real(engine, state, leaf))
        return seen[-1]

    monkeypatch.setattr(LCMEngine, "_takes_out_a_covered_reply", look)
    _next(c, log)
    assert seen[0] == (what == "nothing")


def test_a_message_that_the_host_joined_to_the_block_is_summarised(chat, log):  # noqa: F811
    """One whole pass over a plain message behind the block, in the same row (#3248)."""
    c = chat()
    _compacted(c)
    del c.rows[1]
    mine = "[m9005] Please also look at the second file."
    c.rows[0] = {**c.rows[0], "content": c.rows[0]["content"] + "\n\n" + mine}
    _next(c, log)
    assert any(9005 in call for call in c.paid) or any(mine in str(row["content"]) for row in c.rows)
    assert any(mine in row["content"] for row in c.stored)
