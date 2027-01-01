"""#2886: for a tool that does not exist Hermes builds the result with ``name`` only and fills in ``tool_name`` when it saves the
chat. The stored row has no name; the message is one row all the same."""
from copy import deepcopy

import pytest

from tests.invariants.test_new_messages_that_look_old import default_mode, reloaded, unknown_tool
from tests.test_issue_1674_known_ids import (
    Chat, _covered, keys, lived, loaded, opened, question_taken_back, started, stored, summaries)

pytestmark = pytest.mark.issue(2886)
__all__ = ["default_mode", "summaries"]


@pytest.fixture
def chat(tmp_path):
    chat = Chat()
    chat.path = tmp_path / "chat"
    lived(chat.path, chat)
    return chat


def test_the_call_and_its_result_are_not_stored_again(chat):
    rows = [*question_taken_back(chat), *unknown_tool(chat, "one"), *unknown_tool(chat, "two")]
    started(chat.path, [*rows, chat.row("taken-again", "user")])  # this question is taken back
    rows = reloaded(rows)
    for number in range(3):  # three cold starts, each with one more question
        new = chat.row(f"after-{number}", "user")
        rows = [*rows, new]
        assert [row[:3] for row in started(chat.path, rows)] == keys([new])


def test_two_such_tools_in_one_call(chat):
    """Every result of the batch takes its name from the one call, also the one that stands behind another result."""
    turn = unknown_tool(chat, "one")
    turn[1]["tool_calls"].append({"id": "other-call", "type": "function", "function": {"name": "web_find", "arguments": "{}"}})
    turn.insert(3, chat.row("one-other-result", "tool", "Error: tool 'web_find' does not exist.",
                            tool_call_id="other-call", name="web_find"))
    rows = [*question_taken_back(chat), *turn]
    started(chat.path, [*rows, chat.row("taken-again", "user")])
    new = chat.row("after", "user")
    assert [row[:3] for row in started(chat.path, [*reloaded(rows), new])] == keys([new])


def test_a_call_that_is_not_found_stops_only_its_own_result(chat):
    """The first call comes without its message id: it and its result are stored again, as before. The second is recognised."""
    rows = [*question_taken_back(chat), *unknown_tool(chat, "one"), *unknown_tool(chat, "two")]
    started(chat.path, [*rows, chat.row("taken-again", "user")])
    rows = reloaded(rows)
    del rows[-7]["message_uid"]
    new = chat.row("after", "user")
    assert [row[:3] for row in started(chat.path, [*rows, new])] == keys([*rows[-7:-5], new])


@pytest.mark.parametrize(("setting", "times"), [(None, 1), ("shadow", 1), ("on", 2), ("off", 2)])
def test_only_the_default_setting_knows_it(chat, monkeypatch, setting, times):
    """``on`` moves its place in the list by message ids too. With the name there, one of 600 made-up chats lost three messages that
    it keeps without. Until that is solved it stores the call and its result twice, as ``off`` does, which reads no ids."""
    if setting:
        monkeypatch.setenv("LCM_HOST_MESSAGE_UID", setting)
    rows = [*question_taken_back(chat), *unknown_tool(chat, "one")]
    started(chat.path, [*rows, chat.row("taken-again", "user")])
    started(chat.path, [*reloaded(rows), chat.row("after", "user")])
    with opened(chat.path) as engine:
        held = [row[:3] for row in stored(engine)]
    assert [held.count(key) for key in keys(rows[-3:-1])] == [times] * 2


@pytest.mark.parametrize("doubt", ["another name", "no call with that name", "two calls with that id"])
def test_a_stored_result_without_a_name_that_proves_nothing(chat, doubt):
    rows = [*question_taken_back(chat), *unknown_tool(chat, "one")]
    call = rows[-3]["tool_calls"][0]
    if doubt == "no call with that name":
        call["function"]["name"] = "web_search"
    elif doubt == "two calls with that id":
        rows[-3]["tool_calls"].append(deepcopy(call))
    started(chat.path, [*rows, chat.row("taken-again", "user")])
    rows = reloaded(rows)
    if doubt == "another name":
        rows[-2]["tool_name"] = "web_find"
    new = chat.row("after", "user")
    assert [row[:3] for row in started(chat.path, [*rows, new])] == keys([*rows[-3:-1], new]), "stored again, as before"


def test_compactions_after_the_restart(chat, summaries):
    """The one row stands for the message: the passes go through, and the rows under a summary hold the call and its result once."""
    rows = [*question_taken_back(chat), *unknown_tool(chat, "one")]
    started(chat.path, [*rows, chat.row("taken-again", "user")])
    rows = reloaded(rows)
    for number in range(6):
        rows = [*loaded(rows), *chat.turn(f"later-{number}")]
        with opened(chat.path, fresh_tail_count=4, leaf_chunk_tokens=200) as engine:
            out = engine.compress(deepcopy(rows), current_tokens=40_000, force=True)
            assert engine._last_compression_status == "compacted", engine._last_compression_noop_reason
            rows = [row if row.get("message_uid") else chat.row(f"later-head-{number}-{at}", row["role"], row["content"])
                    for at, row in enumerate(out)]
            covered, held = _covered(engine), stored(engine)
    mine = [row for row in held if row[2] in ("one-call", ("one-call",))]
    assert len(mine) == 2 and all(row[3] in covered for row in mine)
