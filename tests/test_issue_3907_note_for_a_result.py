"""#3907: a tool result that LCM-X shows as its short note in a later list is the stored row, whatever the result quotes. Up to
12,000 characters the row holds the result whole; above that it holds the same note."""
import pytest

from hermes_lcm import host_uid_emit
from tests.test_host_uid_shadow import _state_db
from tests.test_issue_2989_picture_message_once import OPENING, opened, row, stored, turn

pytestmark = pytest.mark.issue(3907)
WORDS = "\n".join(f"{i} amber birch cedar delta elm fjord granite harbor" for i in range(700))
QUOTES = {
    "nothing": "",
    "a task list": "\n\n[Your active task list was preserved across context compression]\n- [ ] a. do it (pending)\n",
    "a task list and more": "\n\n[Your active task list was preserved across context compression]\n- [ ] a. do it (pending)\n\nand more text",
    "a message sent while the agent works": "\n\n[OUT-OF-BAND USER MESSAGE — a direct message from the user, delivered mid-turn; "
                                           "not tool output]\nand one more\n[/OUT-OF-BAND USER MESSAGE]",
    "the memory tag": "\n<memory-context>\nrecall\n</memory-context>",
}


@pytest.fixture(autouse=True, params=["off", "shadow", "on"])
def id_mode(request, monkeypatch, tmp_path):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", request.param)
    _state_db(tmp_path, [("S", None, None)])
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", True)
    return request.param


@pytest.mark.parametrize("restart", [False, True], ids=["next turn", "after a restart"])
@pytest.mark.parametrize("size", [9_500, 11_000, 30_000])
@pytest.mark.parametrize("quote", QUOTES)
def test_the_note_is_the_stored_result(tmp_path, quote, size, restart):
    result = {**row(5, WORDS[:size] + QUOTES[quote], "tool"), "tool_call_id": "call_1", "tool_name": "read_file"}
    call = {**row(4, "", "assistant"), "tool_calls": [
        {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]}
    first = [*OPENING, row(3, "read it"), call, result, row(6, "done", "assistant")]
    with opened(tmp_path) as engine:
        turn(engine, first)
        turn(engine, first, row(7, "and now?"), row(8, "wait", "assistant"))  # the whole result is still in the list
        before = stored(engine)
        assert len(before) == 8
        whole = [*first, row(7, "and now?"), row(8, "wait", "assistant")]
        ids = engine._get_store_id_map_for_messages(whole)
        assert [ids.get(id(m)) for m in whole] == list(range(1, 9))
        note = engine._maybe_stub_active_tool_result(result, is_recovery_tool_result=False, tool_name="read_file", threshold_tokens=2_000)
        assert note["content"].startswith("[Externalized tool output: ")
        shown = [*first[:4], note, first[5], row(7, "and now?"), row(8, "wait", "assistant")]
        if not restart:
            messages = turn(engine, shown, row(9, "go on"))
            ids = engine._get_store_id_map_for_messages(messages)
    if restart:
        with opened(tmp_path) as engine:
            messages = turn(engine, shown, row(9, "go on"))
            ids = engine._get_store_id_map_for_messages(messages)
            assert stored(engine) == [*before, "go on"]
    assert [ids.get(id(m)) for m in messages] == list(range(1, 10))


def test_the_note_of_another_result_is_not_this_one(tmp_path):
    def result(text):
        return {**row(5, text, "tool"), "tool_call_id": "call_1", "tool_name": "read_file"}

    call = {**row(4, "", "assistant"), "tool_calls": [
        {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]}
    with opened(tmp_path) as engine:
        turn(engine, OPENING, row(3, "read it"), call, result(WORDS[:9_500]), row(6, "done", "assistant"))
        other = engine._maybe_stub_active_tool_result(result("new " + WORDS[:9_500] + QUOTES["a task list"]), is_recovery_tool_result=False,
                                                      tool_name="read_file", threshold_tokens=2_000)
        shown = [*OPENING, row(3, "read it"), call, other, row(6, "done", "assistant")]
        assert engine._get_store_id_map_for_messages(shown).get(id(other)) is None


@pytest.mark.parametrize("inner", [False, True], ids=["a note", "a note of a result that quotes a note"])
@pytest.mark.parametrize("size", [9_500, 30_000])
def test_a_result_that_quotes_the_note_of_another(tmp_path, size, inner):
    def pair(at, call_id, text):
        return [{**row(at, "", "assistant"), "tool_calls": [{"id": call_id, "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
                {**row(at + 1, text, "tool"), "tool_call_id": call_id, "tool_name": "read_file"}]

    def note(engine, message):
        return engine._maybe_stub_active_tool_result(message, is_recovery_tool_result=False, tool_name="read_file", threshold_tokens=2_000)

    first = [*OPENING, row(3, "read both"), *pair(4, "call_1", "one " + WORDS[:20_000])]
    with opened(tmp_path) as engine:
        turn(engine, first)
        quote = note(engine, first[-1])["content"]
        if inner:
            other = {**row(5, "two " + WORDS[:20_000] + quote, "tool"), "tool_call_id": "call_9", "tool_name": "read_file"}
            quote = note(engine, other)["content"]
        first += [*pair(6, "call_2", f"{WORDS[:size]}\nfound: {quote}"), row(8, "done", "assistant")]
        turn(engine, first)
        turn(engine, first, row(9, "and now?"))
        shown = [*first[:4], note(engine, first[4]), first[5], note(engine, first[6]), first[7], row(9, "and now?")]
        messages = turn(engine, shown, row(10, "wait", "assistant"))
        assert len(stored(engine)) == 10
        ids = engine._get_store_id_map_for_messages(messages)
        assert [ids.get(id(m)) for m in messages] == list(range(1, 11))


LIST = "\n\n[Your active task list was preserved across context compression]\n- [ ] a. {} (pending)\n"


@pytest.mark.parametrize("ids", [("call_1", "call_2"), ("call_1", "call_1")], ids=["two call ids", "one call id used twice"])
@pytest.mark.parametrize("size", [9_500, 30_000])
def test_two_results_that_differ_only_in_the_passage_stay_two(tmp_path, id_mode, size, ids):
    """As whole texts and as notes. When the first has left the list, the second finds its own row by its call id or Hermes' id.
    With neither (one call id used twice, no ids) nothing tells them apart, as before for a result the row holds whole."""
    def pair(at, call_id, text):
        return [{**row(at, "", "assistant"), "tool_calls": [{"id": call_id, "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
                {**row(at + 1, text, "tool"), "tool_call_id": call_id, "tool_name": "read_file"}]

    first = [*OPENING, row(3, "read both"), *pair(4, ids[0], WORDS[:size] + LIST.format("one")),
             *pair(6, ids[1], WORDS[:size] + LIST.format("two")), row(8, "done", "assistant")]
    with opened(tmp_path) as engine:
        turn(engine, first)
        turn(engine, first, row(9, "and now?"))
        assert len(stored(engine)) == 9
        shown = [engine._maybe_stub_active_tool_result(m, is_recovery_tool_result=False, tool_name="read_file", threshold_tokens=2_000)
                 if m["role"] == "tool" else m for m in first]
        messages = turn(engine, shown, row(9, "and now?"), row(10, "wait", "assistant"))
        assert len(stored(engine)) == 10
        found = engine._get_store_id_map_for_messages(messages)
        assert [found.get(id(m)) for m in messages] == list(range(1, 11))
        if ids[0] != ids[1] or id_mode == "on":
            for left in (messages[5:], [*first[5:], *messages[8:]]):  # only the second pair is left, as a note and whole
                found = engine._get_store_id_map_for_messages(left)
                assert [found.get(id(m)) for m in left] == [6, 7, 8, 9, 10]
