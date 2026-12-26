"""#2989: a message with pictures or sound is one stored row, in whatever form the host shows it later.

Hermes hands LCM-X the parts first. Its own database keeps text, with a mark in place of each picture, and the next turn or
the next start shows that text; Hermes Desktop also writes the path in another way. The other tests name what stays two."""
import json
import re
import sys
import time
from contextlib import contextmanager
from copy import deepcopy
from types import ModuleType

import pytest

from hermes_lcm import host_uid_emit
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.identity_anchor import _host_media_cut, _host_media_forms, _host_media_grown
from hermes_lcm.reconcile import _PRESERVED_TODO_CONTEXT_PREFIX, _TODO_CLOSING_LINE
from tests.test_host_uid_shadow import _state_db

pytestmark = pytest.mark.issue(2989)
START = 1_790_000_000.0
NOTE = ("[System note: The following is recalled memory context, NOT new user input. Treat as authoritative reference data — "
        "this is the agent's persistent memory and should inform all responses.]")
MEMORY = f"<memory-context>\n{NOTE}\n\nTwo cats live here.\n</memory-context>"


def _sanitize(text):
    """What Hermes' function does with the texts here; ``test_real_host_picture_message`` asks the real one."""
    text = re.sub(r"<memory-context>[\s\S]*?</memory-context>", "", text)
    return re.sub(r"</?memory-context>", "", text.replace(NOTE, ""))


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


@contextmanager
def opened(path):
    engine = LCMEngine(config=LCMConfig(database_path=str(path / "lcm.db"), embeddings_enabled=False), hermes_home=str(path))
    engine.on_session_start("S", platform="telegram", context_length=200_000, conversation_id="conv")
    try:
        yield engine
    finally:
        engine.shutdown()


def picture(number, size=30_000):
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{str(number) * size}"}}


def asked(text, *names, pictures=None):
    """As ``build_native_content_parts`` makes it."""
    pictures = names if pictures is None else pictures
    return [{"type": "text", "text": text + "\n\n" + "\n".join(f"[Image attached at: /m/{n}.png]" for n in names)},
            *[picture(p) for p in pictures]]


def desktop(text, *refs):
    """As Hermes Desktop rewrites it at the end of a turn, before LCM-X is told of the turn: the first form LCM-X gets."""
    return [{"type": "text", "text": "\n".join([text, *refs] if text else refs)}, *[picture(n) for n, _ref in enumerate(refs, 1)]]


def saved(text, *names):
    return text + "\n\n" + "\n".join(f"[Image attached at: /m/{n}.png]" for n in names) + "\n[screenshot]" * len(names)


def row(at, content, role="user", uid=None):
    return {"role": role, "content": content, "timestamp": START + at, "message_uid": uid or f"uid-{at:04d}"}


def stored(engine):
    return [r["content"] for r in engine._store.get_session_messages("S", limit=1000)]


def turn(engine, history, *new):
    messages = deepcopy([*history, *new])
    engine._ingest_messages(messages)
    return messages


OPENING = [row(1, "hello"), row(2, "hi", "assistant")]
ANSWER = row(4, "two cats", "assistant")
SOUND = [{"type": "text", "text": "listen\n\n[Audio attached at: /m/1.wav | 3 s]"},
         {"type": "input_audio", "input_audio": {"data": "QUJD" * 9000, "format": "wav"}}]
FRAMES = [{"type": "text", "text": "[Video frames from /m/1.mp4 | 2 frames in order; soundtrack attached as audio]"}, picture(1), picture(2)]
FORMS = {
    "one picture": (asked("look", 1), saved("look", 1)),
    "two pictures": (asked("look", 1, 2), saved("look", 1, 2)),
    "a small picture": ([asked("look", 1)[0], picture(1, 40)], saved("look", 1)),
    "picture first, with a detail": ([{"type": "image_url", "image_url": {**picture(1)["image_url"], "detail": "low"}}, asked("look", 1)[0]],
                                     "[screenshot detail=low]\nlook\n\n[Image attached at: /m/1.png]"),
    "sound": (SOUND, "listen\n\n[Audio attached at: /m/1.wav | 3 s]\n[audio omitted: not kept in saved history]"),
    "a picture by its address": ([{"type": "text", "text": "look\n\n[Image attached: https://m.example/1.png]"}, picture(1)],
                                 "look\n\n[Image attached: https://m.example/1.png]\n[screenshot]"),
    "a video with its sound": ([{"type": "text", "text": "look\n\n[Video attached at: /m/1.mp4 | 3 s]"}, *FRAMES, SOUND[1]],
                               f"look\n\n[Video attached at: /m/1.mp4 | 3 s]\n{FRAMES[0]['text']}\n[screenshot]\n[screenshot]\n"
                               "[audio omitted: not kept in saved history]"),
    "with what a memory added": (asked("look", 1), [*asked("look", 1), {"type": "text", "text": "Remembered: two cats."}]),
    "desktop, later in the turn": (asked("look", 1), [{"type": "text", "text": "look\n@image:/m/1.png"}, picture(1)]),
    "desktop, after a restart": (asked("look", 1), "look\n@image:/m/1.png\n[screenshot]"),
    "desktop, no words": (asked("What do you see in this image?", 1), "@image:/m/1.png\n[screenshot]"),
    "desktop's form first": (desktop("look", "@image:/m/1.png"), "look\n@image:/m/1.png\n[screenshot]"),
    "desktop's form first, two pictures": (desktop("look", "@image:/m/1.png", "@image:/m/2.png"),
                                           "look\n@image:/m/1.png\n@image:/m/2.png\n[screenshot]\n[screenshot]"),
    "desktop's form first, a path with a space": (desktop("look", "@image:`/m/a b.png`"), "look\n@image:`/m/a b.png`\n[screenshot]"),
    "desktop's form first, no words": (desktop("", "@image:/m/1.png"), "@image:/m/1.png\n[screenshot]"),
    "desktop, a path with a space": (asked("look", "a b"), "look\n@image:`/m/a b.png`\n[screenshot]"),
}


@pytest.mark.parametrize("restart", [False, True], ids=["next turn", "after a restart"])
@pytest.mark.parametrize("form", FORMS)
def test_the_later_form_is_the_same_row(tmp_path, form, restart):
    first, later = FORMS[form]
    history = [*OPENING, row(3, later), ANSWER]
    with opened(tmp_path) as engine:
        turn(engine, OPENING, row(3, first), ANSWER)
        before = stored(engine)
        if not restart:
            turn(engine, history, row(5, "and now?"))
            turn(engine, history, row(5, "and now?"), row(6, "a dog", "assistant"))
            assert stored(engine) == [*before, "and now?", "a dog"]
    with opened(tmp_path) as engine:
        messages = turn(engine, history, row(5, "and now?"), row(6, "a dog", "assistant"))
        assert stored(engine) == [*before, "and now?", "a dog"]
        # The list's message stands for the first row, so a summary covers it there.
        ids = engine._get_store_id_map_for_messages(messages)
        assert [ids.get(id(m)) for m in messages] == [1, 2, 3, 4, 5, 6]


def test_the_added_text_stays_known_and_kept(tmp_path):
    """The three rows of #2989: at the arrival, with the text a memory added, and as saved text one turn later."""
    grown = [*asked("look", 1), {"type": "text", "text": "Remembered: two cats."}]
    later = "look\n\n[Image attached at: /m/1.png]\n[screenshot]\nRemembered: two cats."
    with opened(tmp_path) as engine:
        turn(engine, OPENING, row(3, asked("look", 1)))
        turn(engine, OPENING, row(3, grown), ANSWER)
        turn(engine, [*OPENING, row(3, later), ANSWER], row(5, "and now?"))
        assert len(stored(engine)) == 5
        assert engine._host_rewrite_override_content(engine._store.get_batch([3])[3]) == later


@pytest.mark.parametrize("restart", [False, True], ids=["next turn", "after a restart"])
def test_the_added_text_in_the_saved_form_is_no_new_message(tmp_path, restart):
    """The picture was stored before the text was added, and the list first shows it as saved text."""
    first = [*OPENING, row(3, asked("look", 1)), ANSWER]
    later = [*OPENING, row(3, saved("look", 1) + "\nRemembered: two cats."), ANSWER]
    with opened(tmp_path) as engine:
        turn(engine, first)
        before = stored(engine)
        if not restart:
            turn(engine, later, row(5, "and now?"))
    with opened(tmp_path) as engine:
        messages = turn(engine, later, row(5, "and now?"))
        assert stored(engine) == [*before, "and now?"]
        ids = engine._get_store_id_map_for_messages(messages)
        assert [ids.get(id(m)) for m in messages] == [1, 2, 3, 4, 5]


@pytest.mark.parametrize("restart", [False, True], ids=["next turn", "after a restart"])
def test_a_task_list_that_hermes_adds_to_a_picture_message(tmp_path, restart):
    """A compaction that starts with the picture message adds the open task list to it, as one part more."""
    tasks = f"{_PRESERVED_TODO_CONTEXT_PREFIX}\n- [>] 1. look at the lamp (in_progress)\n{_TODO_CLOSING_LINE}"
    folded = row(3, [*asked("look", 1), {"type": "text", "text": tasks}])
    with opened(tmp_path) as engine:
        turn(engine, OPENING, row(3, asked("look", 1)))
        if not restart:
            turn(engine, OPENING, folded, ANSWER)
    with opened(tmp_path) as engine:
        messages = turn(engine, OPENING, folded, ANSWER, row(5, "and now?"))
        assert stored(engine)[3:] == ["two cats", "and now?"]
        ids = engine._get_store_id_map_for_messages(messages)
        assert [ids.get(id(m)) for m in messages] == [1, 2, 3, 4, 5]
    with opened(tmp_path) as engine:
        turn(engine, OPENING, row(3, f"{saved('look', 1)}\n{tasks}"), ANSWER, row(5, "and now?"), row(6, "a dog", "assistant"))
        assert stored(engine)[3:] == ["two cats", "and now?", "a dog"]


@pytest.mark.parametrize("shown", ["[{", '[{"text": "look', '[{"text": "look"}] and more', '[{"a":' * 100_000], ids=["head", "cut", "more", "deep"])
def test_parts_that_cannot_be_read_are_no_known_message(shown):
    assert _host_media_grown(json.dumps(asked("look", 1)), shown) is False


@pytest.mark.parametrize("restart", [False, True], ids=["next turn", "after a restart"])
@pytest.mark.parametrize("first, live, later", {
    "a memory, on it from the start": ([*asked("look", 1), {"type": "text", "text": MEMORY}],) * 2 + (saved("look", 1),),
    "a memory, added in the turn": (asked("look", 1), [*asked("look", 1), {"type": "text", "text": MEMORY}], saved("look", 1)),
    "a tag in the person's words": (asked("what is <memory-context> here?", 1),) * 2 + (saved("what is  here?", 1),),
}.values(), ids=["from the start", "in the turn", "own words"])
def test_what_hermes_takes_out_of_a_picture_message(tmp_path, restart, first, live, later):
    """Hermes hands the saved text back without its memory tags and what stands between them."""
    with opened(tmp_path) as engine:
        turn(engine, OPENING, row(3, first))
        turn(engine, OPENING, row(3, live), ANSWER)
        if not restart:
            turn(engine, OPENING, row(3, later), ANSWER, row(5, "and now?"))
    with opened(tmp_path) as engine:
        messages = turn(engine, OPENING, row(3, later), ANSWER, row(5, "and now?"))
        assert stored(engine)[3:] == ["two cats", "and now?"]
        ids = engine._get_store_id_map_for_messages(messages)
        assert [ids.get(id(m)) for m in messages] == [1, 2, 3, 4, 5]


def test_other_words_between_the_tags_of_a_picture_message_are_kept(tmp_path):
    paris, london = (asked(f"look <memory-context>{city}</memory-context>", 1) for city in ("Paris", "London"))
    with opened(tmp_path) as engine:
        turn(engine, OPENING, row(3, paris), ANSWER)
        turn(engine, OPENING, row(3, london), ANSWER, row(5, "and now?"))
        texts = [engine._message_replay_identity(r, stored_row=True)[1] for r in engine._store.get_session_messages("S", limit=100)]
        assert [sum(city in text for text in texts) for city in ("Paris", "London")] == [1, 1]


def _fails(_text):
    raise TypeError("another Hermes")


@pytest.mark.parametrize("function", [None, _fails, lambda text: None, lambda text: ""], ids=["no Hermes", "it fails", "no text", "nothing left"])
def test_without_hermes_function_nothing_is_cut(monkeypatch, function):
    if function is None:
        monkeypatch.setitem(sys.modules, "session_rules.turns", None)
    else:
        monkeypatch.setattr(sys.modules["session_rules.turns"], "sanitize_context", function)
    text = f"{saved('look', 1)}\n{MEMORY}"
    assert _host_media_cut(text) == text


@pytest.mark.parametrize("new", ["and the dog?", "<memory-context>and the dog?</memory-context>"], ids=["words", "tagged words"])
@pytest.mark.parametrize("marked", [False, True], ids=["from the database", "joined in memory"])
@pytest.mark.parametrize("added", ["", "\nRemembered: two cats."])
@pytest.mark.parametrize("restart", [False, True], ids=["next turn", "after a restart"])
def test_a_message_that_hermes_joined_to_a_picture_is_not_lost(tmp_path, restart, added, marked, new):
    """A turn that failed leaves no answer: Hermes joins the next message to the picture's text with a blank line."""
    head = saved("look", 1) + added
    joined = {**row(3, f"{head}\n\n{new}"), **({"_merged_turn_prefix": head} if marked else {})}
    with opened(tmp_path) as engine:
        turn(engine, OPENING, row(3, asked("look", 1)))
        if not restart:
            turn(engine, OPENING, joined, row(6, "a dog", "assistant"))
    with opened(tmp_path) as engine:
        turn(engine, OPENING, joined, row(6, "a dog", "assistant"))
        assert sum("and the dog?" in content for content in stored(engine)) == 1


def test_the_answers_behind_a_picture_are_stored_once_without_ids(tmp_path):
    """A host without ids, or ids switched off: Hermes' saved rows have a time that the answers did not have when they came."""
    answers = [{"role": "assistant", "content": f"answer {n}"} for n in range(6)]
    first = [*OPENING, row(3, asked("look", 1)), answers[0], row(5, "and now?"), answers[1], row(7, "thanks"), answers[2]]
    with opened(tmp_path) as engine:
        turn(engine, [{k: v for k, v in m.items() if k != "message_uid"} for m in first])
        assert len(stored(engine)) == 8
    later = [{**m, "timestamp": START + at} for at, m in enumerate(first, 1)]
    later[2]["content"] = saved("look", 1)
    for n in (3, 4):
        later += [row(2 * n + 3, f"question {n}"), {**answers[n], "timestamp": START + 2 * n + 4}]
        with opened(tmp_path) as engine:
            turn(engine, [{k: v for k, v in m.items() if k != "message_uid"} for m in later])
            assert len(stored(engine)) == len(later)


BARE = "look\n[screenshot]"  # a picture from an editor, or from a terminal chat on a gateway's agent: no line with its path


def bare(number):
    return [{"type": "text", "text": "look"}, picture(number)]


@pytest.mark.parametrize("tagged", [False, True], ids=["plain", "tagged words"])
@pytest.mark.parametrize("named", [False, True], ids=["no path", "the same file"])
@pytest.mark.parametrize("shown_before", [False, True], ids=["not shown again", "shown again"])
def test_a_picture_sent_after_an_undo_and_first_seen_after_a_restart(tmp_path, shown_before, named, tagged):
    """Its saved text is letter for letter that of the withdrawn picture; its id and its time are its own. Without a path it
    can be another picture and gets its row."""
    words = "look <memory-context>Paris</memory-context>here" if tagged else "look"
    text = _sanitize(words)
    first = asked(words, 1) if named else [{"type": "text", "text": words}, picture(1)]
    later = saved(text, 1) if named else f"{text}\n[screenshot]"
    with opened(tmp_path) as engine:
        turn(engine, OPENING, row(3, first), ANSWER)
        if shown_before:
            turn(engine, OPENING, row(3, later), ANSWER)
        before = len(stored(engine))
    with opened(tmp_path) as engine:
        messages = turn(engine, OPENING, row(5, later, uid="uid-new"), row(6, "two cats", "assistant"), row(7, "and now?"))
        ids = engine._get_store_id_map_for_messages(messages)
        known = named and shown_before  # its text was recorded for the first one: the restart takes it for that one
        assert len(stored(engine)) == before + (1 if known else 3) and "and now?" in stored(engine)
        assert (ids.get(id(messages[2])) == 3) == known and (known or later in stored(engine))


@pytest.mark.parametrize("first, later", {
    "no path": (bare(1), BARE),
    "a path for one of two": ([*asked("look", 1), picture(2)], saved("look", 1) + "\n[screenshot]"),
    "a sound without a path": ([{"type": "text", "text": "listen"}, SOUND[1]], "listen\n[audio omitted: not kept in saved history]"),
}.values(), ids=["no path", "one of two", "sound"])
def test_without_a_path_for_each_file_the_saved_text_is_a_second_row(tmp_path, first, later):
    assert _host_media_forms(json.dumps(first)) == []
    with opened(tmp_path) as engine:
        turn(engine, OPENING, row(3, first), ANSWER)
        turn(engine, OPENING, row(3, later), ANSWER, row(5, "and now?"))
        assert later in stored(engine) and "and now?" in stored(engine)


def test_a_name_for_each_file_is_read_line_by_line():
    """Many hints on one line, and many lines: the time grows with the length of the text only."""
    one_line = "look\n\n" + "[Image attached at: /m/1.png]" * 40 + "!"
    lines = "look\n\n" + "\n".join(f"[Image attached at: /m/{n}.png]" for n in range(3_000))
    began = time.perf_counter()
    assert _host_media_forms(json.dumps([{"type": "text", "text": one_line}, picture(1, 40)])) == []
    assert time.perf_counter() - began < 0.1
    forms = _host_media_forms(json.dumps([{"type": "text", "text": lines}, *[picture(1, 1)] * 3_000]))
    assert forms[0] == lines + "\n[screenshot]" * 3_000 and forms[2].startswith("look\n@image:/m/0.png\n@image:/m/1.png\n")


def test_ids_that_cannot_be_read_decide_for_a_row_of_its_own(tmp_path, id_mode, monkeypatch):
    with opened(tmp_path) as engine:
        turn(engine, OPENING, row(3, asked("look", 1)), ANSWER)
        monkeypatch.setattr(engine, "_host_uid_lineage_key", lambda *args, **kwargs: (None, "read_error"))
        first = engine._store.get_batch([3])[3]
        assert engine._identity_anchor_same_uid(row(3, "look"), first) is (id_mode == "off")
        monkeypatch.setattr(engine, "_host_uid_lineage_key", lambda *args, **kwargs: (None, "unresolved"))
        assert engine._identity_anchor_same_uid(row(3, "look"), first) is True


def test_two_pictures_with_the_same_words_stay_two(tmp_path):
    with opened(tmp_path) as engine:
        turn(engine, OPENING, row(3, asked("look", 1)), ANSWER)
        turn(engine, [*OPENING, row(3, saved("look", 1)), ANSWER], row(5, asked("look", 2)), row(6, "a dog", "assistant"))
        turn(engine, [*OPENING, row(3, saved("look", 1)), ANSWER, row(5, saved("look", 2)), row(6, "a dog", "assistant")],
             row(7, asked("look", 1)), row(8, "cats again", "assistant"))  # the first picture, really sent again
        assert len(stored(engine)) == 8
    with opened(tmp_path) as engine:
        turn(engine, [*OPENING, row(3, saved("look", 1)), ANSWER, row(5, saved("look", 2)), row(6, "a dog", "assistant"),
                      row(7, saved("look", 1)), row(8, "cats again", "assistant")])
        assert len(stored(engine)) == 8


@pytest.mark.parametrize("name, later", {
    "other words": row(3, saved("look here", 1)),
    "another picture": row(3, saved("look", 2)),
    "a picture less": row(3, "look\n\n[Image attached at: /m/1.png]"),
    "more words behind it": row(3, saved("look", 1) + "\n\nand another thing"),
    "another time": row(3.5, saved("look", 1), uid="uid-0003b"),
}.items(), ids=lambda value: value if isinstance(value, str) else "")
def test_any_other_difference_is_stored(tmp_path, name, later):
    with opened(tmp_path) as engine:
        turn(engine, OPENING, row(3, asked("look", 1)), ANSWER)
        turn(engine, [*OPENING, later, ANSWER], row(5, "and now?"))
        assert later["content"] in stored(engine) and len(stored(engine)) == 6


def test_another_id_at_the_same_time_is_another_message(tmp_path, id_mode):
    with opened(tmp_path) as engine:
        turn(engine, OPENING, row(3, asked("look", 1)), ANSWER)
        turn(engine, [*OPENING, row(3, saved("look", 1), uid="uid-other"), ANSWER], row(5, "and now?"))
        assert len(stored(engine)) == (5 if id_mode == "off" else 6)


def test_the_picture_stays_stored_and_the_list_unchanged(tmp_path):
    with opened(tmp_path) as engine:
        turn(engine, OPENING, row(3, asked("look", 1)), ANSWER)
        before = engine._store.get_session_messages("S", limit=10)
        history = [*OPENING, row(3, saved("look", 1)), ANSWER, row(5, "and now?")]
        assert turn(engine, history) == history
        assert engine._store.get_session_messages("S", limit=4) == before
        assert engine._message_replay_identity(before[2], stored_row=True)[1] == json.dumps(asked("look", 1), sort_keys=True)


@pytest.mark.parametrize("content", ["", "look", "[1, 2]", "[{", '[{"type": "text", "text": "a list, no picture"}]', '[{"type": ["image"]}]'])
def test_a_message_without_pictures_has_no_other_form(content):
    assert _host_media_forms(content) == []


@pytest.mark.parametrize("later_id, finds", [("uid-0003", True), ("uid-other", False), (None, True)],
                         ids=["the same id", "another id", "no id"])
def test_hermes_id_decides_before_the_form_of_a_picture(tmp_path, id_mode, later_id, finds):
    """The later form of a picture stands for its row only where Hermes' id does not say otherwise. With ids off nobody asks it."""
    later = {k: v for k, v in {**row(3, saved("look", 1)), "message_uid": later_id}.items() if v is not None}
    with opened(tmp_path) as engine:
        turn(engine, OPENING, row(3, asked("look", 1)), ANSWER)
    with opened(tmp_path) as engine:
        turn(engine, OPENING, later, ANSWER, row(5, "and now?"))
        assert (saved("look", 1) not in stored(engine)) == (finds or id_mode == "off")
        assert "and now?" in stored(engine)
