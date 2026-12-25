"""#3907: a text that Hermes changes after it was stored. When it loads a chat it takes its memory tags, the text between
two of them and its memory note out of what a person or the agent wrote. The row in the store stays the one row for it."""
import sys
from types import ModuleType

import pytest

from hermes_lcm import host_uid_emit, reconcile
from tests.test_host_uid_shadow import _state_db
from tests.test_issue_2989_picture_message_once import ANSWER, OPENING, opened, picture, row, saved, stored, turn

pytestmark = pytest.mark.issue(3907)
OPEN, CLOSE = "<memory-context>", "</memory-context>"
NOTE = "[System note: The following is recalled memory context, NOT new user input. Treat as informational background data.] "


def _sanitize(text):
    """What Hermes' function does with the texts below; ``test_real_host_picture_message`` asks the real one."""
    while OPEN in text and CLOSE in text.split(OPEN, 1)[1]:
        before, rest = text.split(OPEN, 1)
        text = before + rest.split(CLOSE, 1)[1]
    return text.replace(NOTE, "").replace(OPEN, "").replace(CLOSE, "")


@pytest.fixture(autouse=True, params=["off", "shadow", "on"])
def id_mode(request, monkeypatch, tmp_path):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", request.param)
    _state_db(tmp_path, [("S", None, None)])
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", True)
    package, turns = ModuleType("session_rules"), ModuleType("session_rules.turns")
    package.turns, turns.sanitize_context = turns, _sanitize
    monkeypatch.setitem(sys.modules, "session_rules", package)
    monkeypatch.setitem(sys.modules, "session_rules.turns", turns)
    return request.param


def loaded(message):
    content = message["content"]
    return {**message, "content": _sanitize(content).strip()} if message["role"] != "tool" and isinstance(content, str) else message


TEXTS = {
    "one tag": f"What does {OPEN} mean?",
    "two tags": f"It opens with {OPEN}, holds the recall and ends with {CLOSE}. Is that right?",
    "a tag at the end": f"The line starts with {OPEN}",
    "the note": f"The log says: {NOTE}and then goes on.",
}


@pytest.mark.parametrize("restart", [False, True], ids=["next turn", "after a restart"])
@pytest.mark.parametrize("role", ["user", "assistant"])
@pytest.mark.parametrize("text", TEXTS)
def test_a_text_that_names_the_tag_is_one_row(tmp_path, text, role, restart):
    first = [*OPENING, row(3, TEXTS[text] if role == "user" else "look"), row(4, TEXTS[text] if role == "assistant" else "yes", "assistant")]
    later = [loaded(m) for m in first]
    assert later != first
    with opened(tmp_path) as engine:
        turn(engine, first)
        if not restart:
            turn(engine, later, row(5, "and now?"))
            turn(engine, later, row(5, "and now?"), row(6, "a dog", "assistant"))
    with opened(tmp_path) as engine:
        messages = turn(engine, later, row(5, "and now?"), row(6, "a dog", "assistant"))
        assert stored(engine) == [*(m["content"] for m in first), "and now?", "a dog"]  # every word is kept
        ids = engine._get_store_id_map_for_messages(messages)
        assert [ids.get(id(m)) for m in messages] == [1, 2, 3, 4, 5, 6]


def test_two_messages_that_differ_only_between_the_tags_stay_two(tmp_path):
    first = [*OPENING, row(3, f"look {OPEN}one{CLOSE} here"), ANSWER, row(5, f"look {OPEN}two{CLOSE} here"), row(6, "a dog", "assistant")]
    with opened(tmp_path) as engine:
        turn(engine, first)
        turn(engine, [loaded(m) for m in first], row(7, "look  here"), row(8, "again?", "assistant"))
        assert stored(engine) == [*(m["content"] for m in first), "look  here", "again?"]


def test_a_message_that_is_only_a_tag_and_a_tool_result_keep_their_text(tmp_path):
    assert reconcile._host_cut_text(OPEN) == OPEN
    call = {**row(4, "", "assistant"), "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]}
    result = {**row(5, f"1 {OPEN} 2 {CLOSE}", "tool"), "tool_call_id": "c1", "tool_name": "read_file"}
    with opened(tmp_path) as engine:
        turn(engine, OPENING, row(3, "read it"), call, result, row(6, "done", "assistant"))
        assert engine._message_replay_identity(result)[1] == result["content"]


@pytest.mark.parametrize("later", [reconcile._HERMES_PRUNED_TOOL_PLACEHOLDER, "another text"])
def test_a_call_with_the_tag_is_not_stored_again_at_every_restart(tmp_path, id_mode, later):
    """Hermes shortens the result behind the call: from then on it is as with a call whose text has no tag."""
    grown = {}
    for name, words in (("plain", "I look for it"), ("tag", f"I look for {OPEN} in it")):
        home = tmp_path / name
        home.mkdir()
        _state_db(home, [("S", None, None)])
        call = {**row(4, words, "assistant"),
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]}
        result = {**row(5, "line " * 40, "tool"), "tool_call_id": "c1", "tool_name": "read_file"}
        with opened(home) as engine:
            turn(engine, OPENING, row(3, "read it"), call, result, row(6, "done", "assistant"))
        history = [loaded(m) for m in [*OPENING, row(3, "read it"), call, {**result, "content": later}, row(6, "done", "assistant")]]
        history = [m if m["role"] == "user" else {k: v for k, v in m.items() if k != "timestamp"} for m in history]
        grown[name] = []
        for start in range(3):
            history += [row(10 + 2 * start, f"next {start}"), row(11 + 2 * start, f"answer {start}", "assistant")]
            with opened(home) as engine:
                turn(engine, history)
                grown[name].append(len(stored(engine)))
    assert grown["tag"] == grown["plain"]
    if id_mode != "off":  # without ids a plain call has this fault too
        assert [b - a for a, b in zip(grown["tag"], grown["tag"][1:])] == [2, 2]


def _fails(_text):
    raise TypeError("another Hermes")


@pytest.mark.parametrize("function", [None, _fails, lambda text: None], ids=["no Hermes", "it fails", "another answer"])
def test_without_hermes_function_nothing_is_cut(monkeypatch, function):
    if function is None:
        monkeypatch.setitem(sys.modules, "session_rules.turns", None)
    else:
        monkeypatch.setattr(sys.modules["session_rules.turns"], "sanitize_context", function)
    assert reconcile._host_cut_text(TEXTS["two tags"]) == TEXTS["two tags"]


@pytest.mark.parametrize("note", ["", f"{reconcile._MODEL_SWITCH_NOTIFICATION_PREFIX} to another one.]\n\n"], ids=["", "behind Hermes' note"])
@pytest.mark.parametrize("new", [f"{OPEN}new words{CLOSE}", f"and it ends with {CLOSE}"])
def test_a_joined_message_between_two_tags_is_not_lost(tmp_path, new, note):
    """Hermes joins the next message to one without an answer, and marks it. The tags may then stand around the new words."""
    head = note + ("look" if new.startswith(OPEN) else TEXTS["one tag"])
    joined = {**row(3, f"{head}\n\n{new}"), "_merged_turn_prefix": head}
    with opened(tmp_path) as engine:
        turn(engine, OPENING, row(3, head))
        turn(engine, OPENING, joined, row(6, "a dog", "assistant"))
        assert any(new in content for content in stored(engine))


def test_a_joined_message_behind_one_with_the_tag_finds_its_row(tmp_path):
    """A lone tag takes no words of the next message: the joined text stands for its row as long as Hermes marks it."""
    joined = {**row(3, f"{TEXTS['one tag']}\n\nand the dog?"), "_merged_turn_prefix": TEXTS["one tag"]}
    with opened(tmp_path) as engine:
        turn(engine, OPENING, row(3, TEXTS["one tag"]))
        turn(engine, OPENING, joined, row(6, "a dog", "assistant"))
        count = len(stored(engine))
        messages = turn(engine, OPENING, joined, row(6, "a dog", "assistant"), row(7, "bye"))
        assert len(stored(engine)) == count + 1
        assert sum("and the dog?" in content for content in stored(engine)) == 1
        ids = engine._get_store_id_map_for_messages(messages)
        assert ids.get(id(messages[2])) is not None


def test_a_tag_in_the_words_of_a_picture(tmp_path):
    words = f"what is {OPEN} here?"
    sent = [{"type": "text", "text": f"{words}\n\n[Image attached at: /m/1.png]"}, picture(1)]
    with opened(tmp_path) as engine:
        turn(engine, OPENING, row(3, sent), ANSWER)
        turn(engine, [*OPENING, loaded(row(3, saved(words, 1))), ANSWER], row(5, "and now?"))
        assert len(stored(engine)) == 5
