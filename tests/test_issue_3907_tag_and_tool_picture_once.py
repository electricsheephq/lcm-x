"""#3907: two more texts that Hermes changes after they were stored. When it loads a chat it takes its memory tags, the text
between two of them and its memory note out of what a person or the agent wrote; and a picture that a tool returned comes
back as text. The row in the store stays the one row for it."""
import json
import sys
from copy import deepcopy
from types import ModuleType

import pytest

from hermes_lcm import engine as lcm_engine, host_uid_emit, reconcile
from hermes_lcm.config import LCMConfig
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
    assert reconcile._host_loaded_text(OPEN) == OPEN
    call = {**row(4, "", "assistant"), "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]}
    result = {**row(5, f"1 {OPEN} 2 {CLOSE}", "tool"), "tool_call_id": "c1", "tool_name": "read_file"}
    with opened(tmp_path) as engine:
        turn(engine, OPENING, row(3, "read it"), call, result, row(6, "done", "assistant"))
        assert engine._message_replay_identity(result)[1] == result["content"]


def _fails(_text):
    raise TypeError("another Hermes")


@pytest.mark.parametrize("function", [None, _fails, lambda text: None], ids=["no Hermes", "it fails", "another answer"])
def test_without_hermes_function_nothing_is_cut(monkeypatch, function):
    if function is None:
        monkeypatch.setitem(sys.modules, "session_rules.turns", None)
    else:
        monkeypatch.setattr(sys.modules["session_rules.turns"], "sanitize_context", function)
    assert reconcile._host_loaded_text(TEXTS["two tags"]) == TEXTS["two tags"]


@pytest.mark.parametrize("new", [f"{OPEN}new words{CLOSE}", f"and it ends with {CLOSE}"])
def test_a_joined_message_between_two_tags_is_not_lost(tmp_path, new):
    """Hermes joins the next message to one without an answer, and marks it. The tags may then stand around the new words."""
    head = "look" if new.startswith(OPEN) else TEXTS["one tag"]
    joined = {**row(3, f"{head}\n\n{new}"), "_merged_turn_prefix": head}
    with opened(tmp_path) as engine:
        turn(engine, OPENING, row(3, head))
        turn(engine, OPENING, joined, row(6, "a dog", "assistant"))
        assert any(new in content for content in stored(engine))


def shot(at, call_id, content):
    return {**row(at, content, "tool"), "tool_call_id": call_id, "tool_name": "look_at_screen"}


def shot_call(at, *ids):
    return {**row(at, "", "assistant"), "tool_calls": [
        {"id": i, "type": "function", "function": {"name": "look_at_screen", "arguments": "{}"}} for i in ids]}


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


def test_a_picture_is_read_once_for_its_saved_text(tmp_path, monkeypatch):
    """100 pictures from a tool in the list: the next writes read no picture file again."""
    first = [*OPENING]
    for n in range(100):
        first += [shot_call(10 + 3 * n, f"c{n}"), shot(11 + 3 * n, f"c{n}", [{"type": "text", "text": "Screenshot"}, picture(n)])]
    later = [{**m, "content": "Screenshot\n[screenshot]"} if m["role"] == "tool" else m for m in first]
    with opened(tmp_path) as engine:
        turn(engine, first, row(900, "done", "assistant"))
        turn(engine, later, row(900, "done", "assistant"), row(901, "and now?"))
        messages = turn(engine, later, row(900, "done", "assistant"), row(901, "and now?"), row(902, "fine", "assistant"))
        reads, load = [], reconcile.load_externalized_payload
        monkeypatch.setattr(reconcile, "load_externalized_payload", lambda *a, **k: reads.append(a) or load(*a, **k))
        for message in messages:
            engine._message_replay_identity(message)
        assert not reads
        assert sum(len(identity[1]) for identity, _forms in engine._saved_tool_media_rows[3].values()) < 100_000


@pytest.mark.parametrize("restart", [False, True], ids=["next turn", "after a restart"])
@pytest.mark.parametrize("size", [40, 30_000])
def test_a_picture_from_a_tool_is_one_row(tmp_path, size, restart):
    """Two pictures with the same words: the id of the call tells them apart."""
    parts = [[{"type": "text", "text": "Screenshot"}, picture(n, size)] for n in (1, 2)]
    first = [*OPENING, row(3, "look at the screen"), shot_call(4, "c1", "c2"), shot(5, "c1", parts[0]), shot(6, "c2", parts[1]), row(7, "two cats", "assistant")]
    later = [{**m, "content": "Screenshot\n[screenshot]"} if m["role"] == "tool" else m for m in first]
    with opened(tmp_path) as engine:
        turn(engine, first)
        before = stored(engine)
        if not restart:
            turn(engine, later, row(8, "and now?"))
            turn(engine, later, row(8, "and now?"), row(9, "a dog", "assistant"))
    with opened(tmp_path) as engine:
        messages = turn(engine, later, row(8, "and now?"), row(9, "a dog", "assistant"))
        assert stored(engine) == [*before, "and now?", "a dog"]
        ids = engine._get_store_id_map_for_messages(messages)
        assert [ids.get(id(m)) for m in messages] == list(range(1, 10))


TEXT = {"type": "text", "text": "a result"}
SOUND = {"type": "input_audio", "input_audio": {"data": "AAAA" * 10, "format": "wav"}}


@pytest.mark.parametrize("parts, saved_as", [
    ([TEXT], "a result"),
    ([TEXT, {"type": "text", "text": "and a note"}], "a result\nand a note"),
    ([TEXT, SOUND], "a result\n[audio omitted: not kept in saved history]"),
    ([TEXT, picture(1), SOUND], "a result\n[screenshot]\n[audio omitted: not kept in saved history]"),
], ids=["one text", "two texts", "sound", "picture and sound"])
def test_a_tool_result_in_parts_is_one_row(tmp_path, parts, saved_as):
    first = [*OPENING, row(3, "look"), shot_call(4, "c1"), shot(5, "c1", parts), row(6, "done", "assistant")]
    with opened(tmp_path) as engine:
        turn(engine, first)
        before = stored(engine)
        messages = turn(engine, [*first[:4], shot(5, "c1", saved_as), first[5]], row(7, "and now?"))
        assert stored(engine) == [*before, "and now?"]
        ids = engine._get_store_id_map_for_messages(messages)
        assert [ids.get(id(m)) for m in messages] == list(range(1, 8))


def test_a_result_with_more_or_other_words_is_not_the_stored_one(tmp_path):
    first = [*OPENING, row(3, "look"), shot_call(4, "c1"), shot(5, "c1", [TEXT, picture(1)]), row(6, "done", "assistant")]
    with opened(tmp_path) as engine:
        turn(engine, first)
        for words in ("a result\n[screenshot]\nand something new", "a result", "[screenshot]"):
            other = shot(5, "c1", words)
            assert engine._get_store_id_map_for_messages([*first[:4], other, first[5]]).get(id(other)) is None


def test_a_tag_in_the_words_of_a_picture(tmp_path):
    words = f"what is {OPEN} here?"
    sent = [{"type": "text", "text": f"{words}\n\n[Image attached at: /m/1.png]"}, picture(1)]
    with opened(tmp_path) as engine:
        turn(engine, OPENING, row(3, sent), ANSWER)
        turn(engine, [*OPENING, loaded(row(3, saved(words, 1))), ANSWER], row(5, "and now?"))
        assert len(stored(engine)) == 5


@pytest.mark.parametrize("later", ["the picture", "its saved text"])
def test_one_call_id_for_two_pictures_with_the_same_words(tmp_path, later):
    """A local model may count its calls from 0 again. The first picture has left the list; the second is new."""
    parts = [[{"type": "text", "text": "Screenshot"}, picture(n)] for n in (1, 2)]
    first = [*OPENING, row(3, "look at the screen"), shot_call(4, "call_0"), shot(5, "call_0", parts[0]), row(6, "a cat", "assistant")]
    second = [row(7, "look again"), shot_call(8, "call_0"), shot(9, "call_0", parts[1]), row(10, "a dog", "assistant")]
    with opened(tmp_path) as engine:
        turn(engine, first)
    with opened(tmp_path) as engine:
        messages = turn(engine, first[-1:], *second)
        assert len(stored(engine)) == 10
        if later == "the picture":
            ids = engine._get_store_id_map_for_messages(messages)
            assert ids.get(id(messages[3])) == 9
        else:  # two pictures have this text: without Hermes' id nothing says which one it is, and nothing is lost
            messages = turn(engine, first[-1:], second[0], second[1], shot(9, "call_0", "Screenshot\n[screenshot]"), second[3])
            assert engine._get_store_id_map_for_messages(messages).get(id(messages[3])) != 5


@pytest.mark.parametrize("result", [
    json.dumps({"output": "x.py: return '[screenshot]'\n" + "words " * 800, "exit_code": 0}),
    "a line of its own:\n[screenshot]\n" + "words " * 800, "a line of its own:\n[screenshot]\n" + "words " * 9_000,
], ids=["JSON", "text", "text stored as a note"])
def test_a_result_that_names_the_mark_does_not_look_for_itself(tmp_path, monkeypatch, result):
    first = [*OPENING, row(3, "search"), shot_call(4, "call_1"), shot(5, "call_1", result), row(6, "found", "assistant")]
    with opened(tmp_path) as engine:
        turn(engine, first)
        looks, find = [], engine._store.find_session_tool_rows
        monkeypatch.setattr(engine._store, "find_session_tool_rows", lambda *a, **k: looks.append(a) or find(*a, **k))
        messages = turn(engine, first, row(7, "and now?"))
        assert len(looks) <= 5
        assert len(stored(engine)) == 7
        assert engine._get_store_id_map_for_messages(messages).get(id(messages[4])) == 5


def test_another_picture_first_seen_as_saved_text_is_stored(tmp_path, id_mode):
    """As above, but LCM-X was away while the second picture was new. Hermes' ids or times tell them apart."""
    first = [*OPENING, row(3, "look at the screen"), shot_call(4, "call_0"),
             shot(5, "call_0", [{"type": "text", "text": "Screenshot"}, picture(1)]), row(6, "a cat", "assistant")]
    second = [row(7, "look again"), shot_call(8, "call_0"), shot(9, "call_0", "Screenshot\n[screenshot]"), row(10, "a dog", "assistant")]
    with opened(tmp_path) as engine:
        turn(engine, first)
    with opened(tmp_path) as engine:
        turn(engine, first[-1:], *second)
        assert len(stored(engine)) == 10
    with opened(tmp_path) as engine:  # and that row is found again
        messages = turn(engine, first[-1:], *second, row(11, "bye"))
        assert len(stored(engine)) == 11
        ids = engine._get_store_id_map_for_messages(messages)
        assert [ids.get(id(message)) for message in messages] == [6, 7, 8, 9, 10, 11]


def test_a_picture_without_the_name_of_its_tool_is_not_stored_again(tmp_path):
    """WebUI sends tool results without the tool's name, and here without ids and times."""
    first = [*OPENING, row(3, "look"), shot_call(4, "call_1"), shot(5, "call_1", [{"type": "text", "text": "Screenshot"}, picture(1, 40)]), row(6, "a cat", "assistant")]
    bare = [{k: v for k, v in m.items() if k not in ("timestamp", "message_uid", "tool_name", "name")} for m in first]
    with opened(tmp_path) as engine:
        turn(engine, [{k: v for k, v in m.items() if k not in ("timestamp", "message_uid")} for m in first])
    with opened(tmp_path) as engine:
        turn(engine, bare, {"role": "user", "content": "and now?"})
        assert len(stored(engine)) == 7


def test_a_fingerprint_hides_no_missing_bytes(tmp_path):
    """A secret taken out without its digest, or a file that is away: the identity shows it, as for any other result."""
    with opened(tmp_path) as engine:
        for hole in ("[LCM sensitive redaction: name=password_assignment; len=8]", "[Externalized LCM ingest payload: ref=gone.json]"):
            result = shot(5, "call_1", [{"type": "text", "text": "Screenshot"}, {"type": "image_url", "image_url": {"url": hole}}])
            assert hole in engine._message_replay_identity(result)[1]


@pytest.mark.parametrize("restart", [False, True], ids=["same engine", "after a restart"])
def test_the_newest_tool_picture_keeps_its_row_through_a_compaction(tmp_path, monkeypatch, restart):
    """Hermes never clears the newest two tool results, so LCM-X reads those literally. Their picture still becomes text."""
    def talk(at):
        return [row(at, f"question {at} " + "pad " * 60), row(at + 1, f"answer {at} " + "pad " * 60, "assistant")]

    def start():
        config = LCMConfig(database_path=str(tmp_path / "lcm.db"), embeddings_enabled=False, fresh_tail_count=8, leaf_chunk_tokens=1)
        engine = lcm_engine.LCMEngine(config=config, hermes_home=str(tmp_path))
        engine.on_session_start("S", platform="telegram", context_length=200_000, conversation_id="conv")
        return engine

    monkeypatch.setattr(lcm_engine, "summarize_with_escalation", lambda **_: ("Earlier turns.\nExpand for details about: turns", 1))
    messages = [*OPENING, *(m for n in range(10) for m in talk(10 + 2 * n)), row(40, "look"), shot_call(41, "c1"),
                shot(42, "c1", [{"type": "text", "text": "Screenshot"}, picture(1)]), row(43, "a cat", "assistant"), *talk(44)]
    engine = start()
    try:
        turn(engine, messages)
        shown = [{**m, "content": "Screenshot\n[screenshot]"} if m.get("role") == "tool" else dict(m)
                 for m in engine.compress(deepcopy(messages), force=True)]
        assert any(m.get("role") == "tool" for m in shown) and len(shown) < len(messages)
        if restart:
            engine.shutdown()
            engine = start()
        count = len(stored(engine))
        for n in range(4):
            shown += talk(100 + 2 * n)
            turn(engine, shown)
        assert len(stored(engine)) == count + 8
        listed = deepcopy(shown)
        ids = engine._get_store_id_map_for_messages(listed)
        assert [m["role"] for m in listed[1:] if id(m) not in ids] == []
    finally:
        engine.shutdown()
