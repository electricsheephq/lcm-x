"""#3802, the same messages in another order or form. Hermes keeps a message's id when it shows the message in another place or
with another text: a message sent into a running turn, a picture question, a stopped tool call, a reply that never came. When
such a chat comes back after a compaction that Hermes dropped, the next compaction must go on (I1, I2)."""

import json
import os
import re
import uuid
from copy import deepcopy

import pytest

from hermes_lcm import escalation
from hermes_lcm.engine import LCMEngine
from hermes_lcm.tool_pairs import repair_tool_pairs
from tests.invariants.test_issue_3802_cut_after_undo import _forget, _goes_on, chat, row_of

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
    row["notice"] = content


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


def picture_from_a_tool(chat):
    called(chat, [{"type": "text", "text": "[m907] The page."}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}])
    chat.sent.pop()  # ``missing`` compares texts only
    chat.say("assistant")
    return lambda: None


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
    # A second 40k leaf must cover the reply before the host puts it back.
    compacted(chat, minimum=119_000 if chat.engine._config.depth_target_ratio else 0)
    assert reply not in chat.rows and sent not in chat.rows
    chat.rows.insert(1, {**reply, "content": f"{reply['content']}\n{sent['content']}", "_absorbed_message_uids": [sent["message_uid"]]})
    chat.engine.shutdown()
    chat.open()
    chat.say("assistant")
    return lambda: None


def stopped_call_stored_again(chat, **other):
    """A stopped tool call that a restart stores a second time: no summary takes the copy in. Its notice comes without an id."""
    result = called(chat, UNKNOWN)
    call = next(row for row in reversed(chat.stored) if row["role"] == "assistant")
    db = chat.engine._store._conn
    names = ", ".join(row[1] for row in db.execute("PRAGMA table_info(messages)") if row[1] != "store_id")
    copy = db.execute(f"INSERT INTO messages ({names}) SELECT {names} FROM messages WHERE store_id = ?", (call["store_id"],)).lastrowid
    for column, value in other.items():
        db.execute(f"UPDATE messages SET {column} = ? WHERE store_id = ?", (value, copy))
    db.commit()
    chat.say("assistant")

    def load():
        for node in chat.leaves:
            assert copy not in node.source_ids or other
        _forget(chat, copy)
        chat.rows[next(at for at, row in enumerate(chat.rows) if row is result)] = {
            name: value for name, value in result.items() if name != "message_uid"}
    return load


FORMS = {"order": [sent_into_a_turn], "stopped tool": [stopped_tool], "order and stopped tool": [sent_into_a_turn, stopped_tool],
         "order and picture": [picture, sent_into_a_turn], "order and no reply": [reply_that_never_came, sent_into_a_turn],
         "order and picture from a tool": [picture_from_a_tool, sent_into_a_turn],
         "joined questions": [deliveries_and_a_question], "order and joined questions": [sent_into_a_turn, deliveries_and_a_question],
         "reply under the summary": [reply_the_summary_holds],
         "stopped call stored again": [stopped_call_stored_again],
         "order and stopped call stored again": [stopped_call_stored_again, sent_into_a_turn],
         "two stopped calls stored again": [stopped_call_stored_again, stopped_call_stored_again]}


def compacted(chat, minimum=0):
    while True:
        chat.say("user")
        if chat.size >= minimum and chat.engine.should_compress(chat.size):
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


# One leaf suffices at the new target. After an earlier compaction there are two stored leaves,
# so these cases also exercise the shipped cut. Keep the two-leaf interruption fixtures below.
@pytest.mark.usefixtures("shipped_defaults")
@pytest.mark.parametrize("form", FORMS)
def test_uncovered_reply_after_an_earlier_compaction(chat, form):
    test_a_row_that_no_summary_holds_is_kept(chat, form, before=True)


@pytest.mark.usefixtures("shipped_defaults")
@pytest.mark.parametrize("form,mode", [
    ("order and no reply", "shadow"), ("order and stopped tool", "shadow"), ("stopped tool", "shadow"),
    ("reply under the summary", "shadow"), ("reply under the summary", "on"),
])
def test_rewritten_reply_after_an_earlier_compaction(chat, form, mode, monkeypatch):
    test_the_next_compaction_goes_on(chat, form, 1, True, mode, monkeypatch)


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


@pytest.mark.parametrize("turns", [10, 25], ids=["right behind the summaries", "the last turn"])
def test_a_copy_among_the_newest_messages_does_not_stop_it(chat, turns):
    chat = chat(turns)
    load = stopped_call_stored_again(chat)
    chat.dropped_compaction("stop")
    _call, copy = (row["store_id"] for row in chat.stored if row.get("tool_calls"))
    assert copy > max(store_id for node in chat.leaves for store_id in node.source_ids)
    load()
    chat.engine.shutdown()
    chat.open()
    _goes_on(chat)


def test_a_listed_message_that_says_something_else_now_stays(chat):
    """The id names the row of the tool result, but the words are new. No restart, so the new words are not stored either."""
    chat = chat(2)
    stopped_tool(chat)
    chat.turn()
    chat.dropped_compaction("stop")
    at = next(at for at, row in enumerate(chat.rows) if row["role"] == "tool")
    result, chat.rows[at] = chat.rows[at], {**chat.rows[at], "content": "[m907] The build is done."}
    chat.sent[chat.sent.index(result)] = chat.rows[at]
    before, after, _reason = chat.go_on()
    assert after == before
    assert chat.rows[at]["content"] == "[m907] The build is done."
    assert not chat.missing()


@pytest.mark.parametrize("other", [
    {"content": "[m906] Something else."}, {"tool_call_id": "call-906"},
    {"tool_calls": '[{"id": "call-906", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}]'}], ids=lambda other: [*other][0])
def test_a_second_row_that_differs_stops_it(chat, other):
    """Only a copy, word for word, may stay without a summary. Any other row that the list does not show keeps the list as it is."""
    chat = chat(2)
    load = stopped_call_stored_again(chat, **other)
    chat.turn()
    chat.dropped_compaction("stop")
    load()
    chat.engine.shutdown()
    chat.open()
    before, after, _reason = chat.go_on()
    assert after == before
    assert not chat.missing()


def test_only_a_notice_is_found_by_its_call_number(chat):
    """Two calls with the same number and the same output. The second result has no id, and no summary holds its row."""
    chat = chat(2)
    sent_into_a_turn(chat)
    for _ in range(2):
        chat.say("user")
        add(chat, "assistant", "", tool_calls=[{"id": "call_0", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}])
        result = add(chat, "tool", "ok", tool_call_id="call_0", tool_name="terminal")
        row = chat.stored[-1]["store_id"]
        chat.say("assistant")
    chat.turn()
    chat.dropped_compaction("stop")
    _forget(chat, row)
    at = next(at for at, other in enumerate(chat.rows) if other is result)
    chat.rows[at] = {name: value for name, value in result.items() if name != "message_uid"}
    chat.engine.shutdown()
    chat.open()
    before, after, _reason = chat.go_on()
    assert after == before
    assert not chat.missing()


def test_the_same_plain_words_said_again_stop_it(chat):
    """A restart stores only a tool call and its result again. The same plain words can be a message of their own."""
    chat = chat(3)
    chat.rows[2]["content"] = chat.rows[0]["content"]
    first, again = (chat.stored[at]["store_id"] for at in (0, 2))
    db = chat.engine._store._conn
    db.execute("UPDATE messages SET content = (SELECT content FROM messages WHERE store_id = ?) WHERE store_id = ?", (first, again))
    db.commit()
    chat.dropped_compaction("stop")
    _forget(chat, again)
    assert any(first in node.source_ids for node in chat.leaves)
    del chat.rows[2:4], chat.sent[2:4]
    before, after, _reason = chat.go_on()
    assert after == before
    assert not chat.missing()


def _late_tool_row(chat, what, answered=True):
    """A stopped call whose rows the summaries cover, and what the list shows of it later."""
    result = called(chat, STOPPED)
    call = chat.rows[-2]
    if what == "one of two results":
        other = {**call["tool_calls"][0], "id": "call-second"}
        call["tool_calls"].append(other)
        db = chat.engine._store._conn
        db.execute("UPDATE messages SET tool_calls = ? WHERE store_id = ?", (
            json.dumps(call["tool_calls"]), next(row["store_id"] for row in chat.stored if row.get("tool_calls"))))
        db.commit()
        result = add(chat, "tool", STOPPED, tool_call_id="call-second", tool_name="terminal")
    late = {"a result that came later": result, "a call that came later": call}.get(what)
    if late:
        chat.rows.remove(late)
        chat.sent.remove(late)
        db = chat.engine._store._conn
        db.execute("DELETE FROM messages WHERE store_id = ?", (chat.stored[-1 if late is result else -2]["store_id"],))
        db.commit()
    if answered:
        chat.say("assistant")

    def shown():
        if late is result:
            chat.rows.insert(chat.rows.index(call) + 1, {**result, "content": LATE})
        elif late:
            chat.rows.insert(chat.rows.index(result), {**call, "content": LATE})
        else:
            shown_as(chat, call if what == "call" else result, LATE)
    return shown


LATE = "[m908] The export is done: 14 rows."


def _out_of_view(chat):
    """Every stored row is under a leaf or in the list, in a form that the repair of tool pairs keeps. A question can stand in
    the row of the summaries."""
    kept = repair_tool_pairs(chat.rows, stub=lambda call: {"role": "tool", "tool_call_id": call, "content": "none"}).rows
    listed = {(row["role"], str(row["content"]), row.get("tool_call_id")) for row in kept}
    asked = "\n".join(str(row["content"]) for row in kept if row["role"] == "user")
    under = {store_id for node in chat.leaves for store_id in node.source_ids}
    gone = {row["timestamp"] for row in chat.taken_back}
    return [row["store_id"] for row in chat.stored if row["store_id"] not in under and row["observed_at"] not in gone
            and (row["role"], str(row["content"]), row.get("tool_call_id") or None) not in listed
            and not (row["role"] == "user" and str(row["content"]).strip() in asked)]


def _nothing_lost(chat):
    assert _out_of_view(chat) == []


def _store_late_tool_row(chat, what, restart):
    shown, chat.taken_back = _late_tool_row(chat, what), []
    chat.turn()
    chat.dropped_compaction("stop")
    frontier = chat.engine._last_compacted_store_id
    shown()
    if restart:
        chat.engine.shutdown()
        chat.open()
    chat.say("assistant")
    chat.say("user")
    assert [row["store_id"] > frontier for row in chat.stored if row["content"] == LATE] == [True]


LATE_FORMS = [
    ("result", True), ("call", True), ("one of two results", True), ("a result that came later", True),
    ("a result that came later", False), ("a call that came later", True), ("a call that came later", False)]


@pytest.mark.parametrize("mode, route", [("shadow", "works"), ("shadow", "refused"), ("on", "refused")])
@pytest.mark.parametrize("what, restart", LATE_FORMS)
@pytest.mark.usefixtures("local_token_estimate")
def test_a_tool_row_that_was_stored_late_keeps_its_partner(chat, what, restart, mode, route, monkeypatch):
    """#1162: the call or its result says something else after the compaction, and that is stored behind the rows the summaries
    cover. Every row is in the list, in a form that the repair of tool pairs keeps, or under a leaf."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    chat = chat(2)
    _store_late_tool_row(chat, what, restart)
    if route == "refused":
        monkeypatch.setattr(chat.engine, "_summary_route_available", lambda: False)
    chat.go_on()
    if route == "works":  # a summary reads the late row at once, a later one records it
        assert LATE in [row["content"] for row in chat.rows] or any(908 in call for call in chat.paid)
        while not chat.engine.should_compress(chat.size):
            chat.say("assistant")
            chat.say("user")
        chat.go_on()
    _nothing_lost(chat)


class LatePairOutOfView(AssertionError):
    """Only the temporary gap before the next successful summary is known."""


def _late_pair(chat, restart, what):
    stored = chat.stored
    late, = [row for row in stored if row["content"] == LATE]
    if late["role"] == "tool":
        partners = [row for row in stored
                    if any(call["id"] == late["tool_call_id"] for call in row["tool_calls"] or [])]
    else:
        call, = late["tool_calls"]
        partners = [row for row in stored if row["tool_call_id"] == call["id"]]
    # A restart re-stores the unchanged half with the new one, except for the call with two results.
    copies = int(restart and what != "one of two results")
    assert len(partners) == 1 + copies
    assert len(stored) == len(chat.sent) + 1 + copies  # the late row is outside the original transcript
    for key in ("observed_at", "role", "content", "tool_calls", "tool_call_id"):
        assert partners[0][key] == partners[-1][key]
    return late["store_id"], partners[-1]["store_id"]


def _check_returned_chat(chat, stored, sent):
    # The only additions since the late pair was stored are the turns we sent, once each.
    rows = chat.stored
    for key in ("store_id", "observed_at", "role", "content", "tool_calls", "tool_call_id"):
        assert [r[key] for r in rows[:len(stored)]] == [r[key] for r in stored]
    assert [(r["observed_at"], r["role"], r["content"]) for r in rows[len(stored):]] == [
        (r["timestamp"], r["role"], r["content"]) for r in chat.sent[sent:]]
    assert [(r["role"], r["content"].strip()) for r in chat.rows[-2:]] == [
        (r["role"], r["content"].strip()) for r in chat.sent[-2:]]
    # Check before repair can insert a stub or discard a lone result.
    repaired = repair_tool_pairs(chat.rows, stub=lambda call: {})
    assert not repaired.inserted and not repaired.dropped


@pytest.mark.parametrize("what, restart", LATE_FORMS)
@pytest.mark.xfail(bool(os.environ.get("LCM_REAL_HERMES_SRC")), strict=True, raises=LatePairOutOfView,
                   reason="#3802: Hermes' emergency cut hides a late tool row and sometimes its partner")
def test_a_late_tool_pair_stays_in_view_until_the_next_summary(chat, what, restart, monkeypatch):
    from hermes_lcm.survival_fit import _host_estimate

    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "on")
    chat = chat(2)
    _store_late_tool_row(chat, what, restart)
    late, partner = _late_pair(chat, restart, what)
    stored, sent = chat.stored, len(chat.sent)
    if os.environ.get("LCM_REAL_HERMES_SRC"):
        assert _host_estimate(chat.rows) is not None
    with monkeypatch.context() as outage:
        outage.setattr(chat.engine, "_summary_route_available", lambda: False)
        before, after, reason = chat.go_on()
    _check_returned_chat(chat, stored, sent)
    missing = set(_out_of_view(chat))
    if not missing:
        assert sum(row["content"] == LATE for row in chat.rows) == 1
        return  # The stand-in keeps the pair. On Hermes this would be a strict XPASS.
    assert late in missing and missing <= {late, partner}, missing
    assert chat.engine._last_survival_fit["dropped_rows"] > 0 and after < before, reason

    chat.engine.note_turn_complete()
    chat.engine._sweep_budget_hold_until = 0  # The route is back and the short sweep hold has expired.
    for _ in range(6):
        if chat.engine.should_compress(chat.size):
            break
        chat.say("assistant")  # go_on left a question. Two consecutive replies would be joined.
        chat.say("user")
    leaves = len(chat.leaves)
    before, after, reason = chat.go_on()
    assert after < before and len(chat.leaves) > leaves, reason
    _check_returned_chat(chat, stored, sent)
    _nothing_lost(chat)
    # A copy under an older leaf cannot stand in for the partner that disappeared.
    shown = {int(n) for row in chat.rows for n in re.findall(r"\(d\d+, node (\d+)\)", str(row["content"]))}
    assert {node.node_id for node in chat.leaves} <= shown
    assert {late, partner} <= {i for node in chat.leaves for i in node.source_ids}
    raise LatePairOutOfView(missing)


@pytest.mark.parametrize("mode, route", [("shadow", "works"), ("shadow", "refused"), ("on", "refused")])
@pytest.mark.parametrize("late_question", [False, True], ids=["", "a late question in front"])
@pytest.mark.parametrize("what, restart", [
    ("result", True), ("call", True), ("one of two results", True), ("a result that came later", True),
    ("a result that came later", False)])
def test_the_summarised_part_never_ends_inside_a_tool_group(chat, what, restart, late_question, mode, route, monkeypatch):
    """#3802: /undo takes the turns behind a stopped tool call. Its new result stands right behind what the summaries cover. Then
    the call stays with it, and the summaries in front of it are used."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    chat = chat(2)
    shown = _late_tool_row(chat, what, answered=False)
    at = len(chat.rows)
    chat.turn()
    chat.dropped_compaction("stop")
    frontier = chat.engine._last_compacted_store_id
    chat.taken_back, chat.rows = chat.rows[at:], chat.rows[:at]
    if late_question:
        chat.stored_late(0)
    shown()
    if restart:
        chat.engine.shutdown()
        chat.open()
    chat.say("assistant")
    for _ in range(12):
        chat.turn()
    chat.say("user")
    assert [row["store_id"] > frontier for row in chat.stored if row["content"] == LATE] == [True]
    if route == "refused":
        monkeypatch.setattr(chat.engine, "_summary_route_available", lambda: False)
    chat.go_on()
    _nothing_lost(chat)
    if route == "refused" and not (mode == "on" and late_question):  # with ids on, a late message hides the summaries as before
        assert "node 1" in chat.rows[0]["content"]
        assert [str(row["content"]) for row in chat.rows].count(LATE) == 1


def _torn(state, leaf):
    """Calls that this leaf takes out of the list without a result that stands behind them there."""
    held = {(str(row.get("tool_call_id") or ""), str(row.get("content"))) for row in leaf.summary_input_chunk if row.get("role") == "tool"}
    calls = {call["id"] for row in leaf.summary_input_chunk for call in row.get("tool_calls") or ()}
    listed = state.working_messages
    return [row["tool_call_id"] for at, row in enumerate(listed) if row.get("role") == "tool" and row.get("tool_call_id") in calls
            and any(row["tool_call_id"] in {call["id"] for call in before.get("tool_calls") or ()} for before in listed[:at])
            and (row["tool_call_id"], str(row["content"])) not in held]


@pytest.mark.parametrize("what, next_row", [("result", False), ("a result that came later", False), ("a result that came later", True)])
def test_everything_but_the_group_of_a_late_result_goes(chat, what, next_row):
    """#1162: the summaries cover messages in front of the late result and behind it. Only its call and its results stay."""
    chat = chat(2)
    shown = _late_tool_row(chat, what)
    chat.turn()
    chat.dropped_compaction("stop")
    if next_row:  # nothing else was stored since, and the call has no second row
        frontier, db = chat.engine._last_compacted_store_id, chat.engine._store._conn
        chat.rows = [row for row in chat.rows if row_of(chat, row) <= frontier]
        db.execute("DELETE FROM messages WHERE store_id > ?", (frontier,))
        db.commit()
    shown()
    if not next_row:
        chat.engine.shutdown()
        chat.open()
    chat.say("assistant")
    covered = {store_id for node in chat.leaves for store_id in node.source_ids}
    held = {row["observed_at"] for row in chat.stored if row["store_id"] in covered}
    drops = chat.engine._committed_replay_drops(chat.rows, 0)[0]
    call = next(at for at, row in enumerate(chat.rows) if row.get("tool_calls"))
    stays = [at for at, row in enumerate(chat.rows) if at not in drops and row["timestamp"] in held]
    assert drops and max(drops) > call + 1
    assert set(stays) <= {call, call + 1}


@pytest.mark.parametrize("leaves", [1, 2, None], ids=["one leaf", "two leaves", "all"])
@pytest.mark.parametrize("mode", ["shadow", "off"])
@pytest.mark.parametrize("what", ["result", "one of two results", "a result that came later"])
def test_a_call_is_never_summarised_without_its_late_result(chat, what, mode, leaves, monkeypatch):
    """#1162: the call's own row is summarised, and its result lies behind all others. A leaf that ends before the result does not
    take the call either: the result would stand in the list alone, and the repair of tool pairs takes it out."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    chat = chat(2)
    shown, chat.taken_back = _late_tool_row(chat, what), []
    chat.turn()
    chat.dropped_compaction("stop")
    shown()
    chat.engine.shutdown()
    chat.open()
    chat.say("assistant")
    chat.say("user")
    torn, real, summary, left = [], LCMEngine._build_leaf_publication, chat.summary, [leaves]

    def publish(engine, state, leaf, *args):
        torn.append(_torn(state, leaf))
        return real(engine, state, leaf, *args)

    def answers(*args, **kwargs):  # after so many summaries the model is down
        if left[0] == 0:
            raise ConnectionError("no answer from the model")
        left[0] = left[0] and left[0] - 1
        return summary(*args, **kwargs)

    monkeypatch.setattr(LCMEngine, "_build_leaf_publication", publish)
    monkeypatch.setattr(escalation, "_call_llm_for_summary", answers)
    chat.go_on()
    assert torn and not any(torn)  # a publication was reached, and none takes the call alone
    assert any(908 in call for call in chat.paid) or LATE in [str(row["content"]) for row in chat.rows]
