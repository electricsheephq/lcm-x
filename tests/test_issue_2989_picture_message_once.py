"""#2989: a message with pictures or sound is one stored row, in whatever form the host shows it later.

Hermes hands LCM-X the parts first. Its own database keeps text, with a mark in place of each picture, and the next turn or
the next start shows that text; Hermes Desktop also writes the path in another way. The other tests name what stays two."""
import json
import re
import sqlite3
import sys
import time
from contextlib import contextmanager, suppress
from copy import deepcopy
from types import ModuleType

import pytest
from agent.context_engine import ContextEngine

from hermes_lcm import escalation, host_uid_emit, message_content, reconcile
from hermes_lcm.compaction import CompactionMixin
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.identity_anchor import IdentityAnchorMixin, _host_media_cut, _host_media_forms, _host_media_grown, _host_media_uncut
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
def opened(path, session="S", **settings):
    engine = LCMEngine(config=LCMConfig(database_path=str(path / "lcm.db"), embeddings_enabled=False, **settings), hermes_home=str(path))
    engine.on_session_start(session, platform="telegram", context_length=200_000, conversation_id="conv")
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


@pytest.mark.parametrize("words", ["look", f"explain {_PRESERVED_TODO_CONTEXT_PREFIX}"], ids=["look", "the heading quoted"])
@pytest.mark.parametrize("restart", [False, True], ids=["next turn", "after a restart"])
def test_a_task_list_that_hermes_adds_to_a_picture_message(tmp_path, restart, words):
    """A compaction that starts with the picture message adds the open task list to it, as one part more."""
    tasks = f"{_PRESERVED_TODO_CONTEXT_PREFIX}\n- [>] 1. look at the lamp (in_progress)\n{_TODO_CLOSING_LINE}"
    folded = row(3, [*asked(words, 1), {"type": "text", "text": tasks}])
    with opened(tmp_path) as engine:
        turn(engine, OPENING, row(3, asked(words, 1)))
        if not restart:
            turn(engine, OPENING, folded, ANSWER)
    with opened(tmp_path) as engine:
        messages = turn(engine, OPENING, folded, ANSWER, row(5, "and now?"))
        assert stored(engine)[3:] == ["two cats", "and now?"]
        ids = engine._get_store_id_map_for_messages(messages)
        assert [ids.get(id(m)) for m in messages] == [1, 2, 3, 4, 5]
    if words != "look":
        return  # as text, the quoted heading and the real one look the same: a second row, as before
    with opened(tmp_path) as engine:
        turn(engine, OPENING, row(3, f"{saved(words, 1)}\n{tasks}"), ANSWER, row(5, "and now?"), row(6, "a dog", "assistant"))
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


SMALL = dict(fresh_tail_count=2, leaf_chunk_tokens=200, context_threshold=0.5)
TALK = [row(n, f"line {n} " + "word " * 200, "assistant" if n % 2 == 0 else "user") for n in range(7, 15)]


@pytest.fixture
def summaries(monkeypatch):
    monkeypatch.setattr(escalation, "_invoke_summary_llm", lambda *args, **kwargs: "Earlier turns.\nExpand for details about: turns")


def files_with(folder, secret):
    """The files below ``folder`` that hold ``secret``. A connection that closes late moves the rows of ``lcm.db-wal`` into
    ``lcm.db`` and removes the file: then all are read again, as the rows may have gone into a file that was read before."""
    def files():
        return sorted(path for path in folder.rglob("*") if path.is_file())

    for _ in range(100):
        before = files()
        with suppress(FileNotFoundError):
            held = [str(path) for path in before if secret.encode() in path.read_bytes()]
            if files() == before:
                return held
        time.sleep(0.05)
    raise AssertionError("the files kept changing")


def test_a_password_is_found_while_the_last_connection_closes(tmp_path, monkeypatch):
    """SQLite moves it from the file not read yet into the one just read."""
    database, secret = tmp_path / "lcm.db", "hunter2S3cretValue"
    connection = sqlite3.connect(database, isolation_level=None)
    connection.execute("PRAGMA journal_mode = WAL")
    connection.execute("CREATE TABLE messages (content TEXT)")
    connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    connection.execute("INSERT INTO messages VALUES (?)", (secret,))
    assert files_with(tmp_path, secret) == [f"{database}-wal"]
    read = type(database).read_bytes

    def closing(path):
        content = read(path)
        if path == database:
            connection.close()
        return content

    monkeypatch.setattr(type(database), "read_bytes", closing)
    assert files_with(tmp_path, secret) == [str(database)]


def test_a_password_in_the_text_that_hermes_added_behind_a_picture(tmp_path, summaries):
    """The password is stored nowhere. The redacted text is no identity, so a restart stores the message once more, as before."""
    secret = "hunter2S3cretValue"
    grown = row(3, [*asked("look", 1), {"type": "text", "text": f"Remembered: password = {secret}"}])
    now = [row(5, "and now?"), row(6, "a dog", "assistant")]

    def rows(engine):
        return [sum(text in content for content in stored(engine)) for text in ("/m/1.png", "and now?", "line 14")]

    with opened(tmp_path, sensitive_patterns_enabled=True, **SMALL) as engine:
        turn(engine, OPENING, row(3, asked("look", 1)))
        turn(engine, OPENING, grown, ANSWER)
        turn(engine, OPENING, grown, ANSWER, *now)
        assert rows(engine) == [1, 1, 0]
    with opened(tmp_path, sensitive_patterns_enabled=True, **SMALL) as engine:
        messages = turn(engine, OPENING, grown, ANSWER, *now, *TALK)
        assert rows(engine) == [2, 1, 1]
        engine.note_turn_complete()
        history = engine.compress(messages, current_tokens=engine.threshold_tokens + 1)
        assert engine._dag.get_session_nodes("S", limit=10)
        turn(engine, history, row(15, "thanks"))
        assert rows(engine) == [2, 1, 1] and stored(engine)[-1] == "thanks"
    assert files_with(tmp_path, secret) == []


@pytest.mark.parametrize("restart", [False, True], ids=["next turn", "after a restart"])
@pytest.mark.parametrize("later", ["parts", "saved text"])
def test_a_key_in_the_text_that_hermes_added_behind_a_picture(tmp_path, later, restart):
    """LCM-X keeps a digest in place of the key, and the store id map cannot find the message by that. So the picture's row is
    not taken for it: the message is stored beside it, as before."""
    added = "Remembered: api_key = sk-proj-abcdefghijklmnopqrstuvwx1234567890"
    with opened(tmp_path, sensitive_patterns_enabled=True, **SMALL) as engine:
        turn(engine, OPENING, row(3, asked("look", 1)), ANSWER)
        content = [*asked("look", 1), {"type": "text", "text": added}] if later == "parts" else f"{saved('look', 1)}\n{added}"
        shown = [*OPENING, row(3, content), ANSWER]
        if not restart:
            turn(engine, shown, *TALK[:2])
    with opened(tmp_path, sensitive_patterns_enabled=True, **SMALL) as engine:
        turn(engine, shown, *TALK)
        own = [r["store_id"] for r in engine._store.get_session_messages("S", limit=100) if "/m/1.png" in r["content"]]
        assert len(own) == 2 and "LCM sensitive" in stored(engine)[own[1] - 1] and "sk-proj" not in str(stored(engine))


QUOTED = "[Externalized payload: kind=raw_payload; ref=fixture.json]"


@pytest.mark.parametrize("restart", [False, True], ids=["next turn", "after a restart"])
@pytest.mark.parametrize("later", ["parts", "saved text"])
@pytest.mark.parametrize("picture_first", [False, True], ids=["words first", "picture first"])
@pytest.mark.parametrize("size", [40, 30_000], ids=["small", "big"])
@pytest.mark.parametrize("quoted", ["another picture's file", "no file"])
def test_a_picture_message_that_quotes_a_file_mark_keeps_its_one_row(tmp_path, summaries, quoted, size, picture_first, later, restart):
    """The quoted mark names another message's file. The message is not that file: it is one row, and a compaction finds it."""
    with opened(tmp_path, **SMALL) as engine:
        turn(engine, OPENING, row(3, asked("look", 1)), ANSWER)
        mark = stored(engine)[2] if quoted != "no file" else QUOTED
        parts = [asked(f"what is {mark} there?", 2)[0], picture(2, size)]
        text = parts[0]["text"] + "\n[screenshot]"
        if picture_first:
            parts, text = parts[::-1], "[screenshot]\n" + parts[0]["text"]
        before = [*OPENING, row(3, saved("look", 1)), ANSWER]
        turn(engine, before, row(5, parts), row(6, "a dog", "assistant"))
        shown = [*before, row(5, parts if later == "parts" else text), row(6, "a dog", "assistant")]
        if not restart:
            turn(engine, shown, *TALK[:2])
    with opened(tmp_path, **SMALL) as engine:
        messages = turn(engine, shown, *TALK)
        own = [r["store_id"] for r in engine._store.get_session_messages("S", limit=100) if "/m/2.png" in r["content"]]
        assert own == [5] and engine._get_store_id_map_for_messages(messages).get(id(messages[4])) == 5
        engine.note_turn_complete()
        output = engine.compress(messages, current_tokens=engine.threshold_tokens + 1)
        covered = {store_id for node in engine._dag.get_session_nodes("S", limit=50) for store_id in node.source_ids}
        assert "/m/2.png" in json.dumps(output) or 5 in covered


@pytest.mark.parametrize("pictures", [False, True], ids=["words", "pictures"])
@pytest.mark.parametrize("session", ["S", "S2"], ids=["same session", "new segment"])
def test_messages_that_quote_one_file_mark_stay_different_messages(tmp_path, session, pictures):
    """Read as the file, all of them and the file's own message would be one text. After a restart the matching then took one
    for the other and passed over what stood between them: a new segment had no row for it, and a compaction dropped it."""
    _state_db(tmp_path, [("S", None, "compression"), ("S2", "S", None)])
    with opened(tmp_path) as engine:
        turn(engine, OPENING, row(3, asked("look", 1)), ANSWER)
        mark = stored(engine)[2]
        first, shown = [*OPENING, row(3, asked("look", 1)), ANSWER], [*OPENING, row(3, saved("look", 1)), ANSWER]
        for at in range(5, 17, 2):
            words, reply = f"what is {mark} there, {at}?", row(at + 1, f"The log says {mark}, {at}.", "assistant")
            with_picture = pictures and at in (7, 13)
            first += [row(at, asked(words, at) if with_picture else words), reply]
            shown += [row(at, saved(words, at) if with_picture else words), reply]
        turn(engine, first)
        assert len(stored(engine)) == 16
    with opened(tmp_path, session) as engine:
        messages = turn(engine, shown, row(17, "and now?"))
        ids = engine._get_store_id_map_for_messages(messages)
        assert [ids.get(id(message)) for message in messages] == list(range(1, 18))


def _calls(at, *outputs):
    """One tool call and its result for each output."""
    return [m for n, output in enumerate(outputs) for m in (
        {**row(at + 2 * n, "", "assistant"), "tool_calls": [{"id": f"c{at}{n}", "type": "function", "function": {"name": "read", "arguments": "{}"}}]},
        {**row(at + 2 * n + 1, output, "tool"), "tool_call_id": f"c{at}{n}", "tool_name": "read"})]


@contextmanager
def _older(monkeypatch):
    """The version before: a text that quotes a mark is the file, a picture's saved text is a second row, no key in the proof."""
    with monkeypatch.context() as older:
        older.setattr(reconcile, "_mark_stands_alone", lambda text: True)
        older.setattr(IdentityAnchorMixin, "_identity_anchor_media_row", lambda *args: None)
        payload = CompactionMixin._compress_commit_proof_payload
        older.setattr(CompactionMixin, "_compress_commit_proof_payload",
                      lambda self, *args, **more: {k: v for k, v in payload(self, *args, **more).items() if k != "quoted_marks"})
        yield


@pytest.mark.parametrize("alone", [False, True], ids=["joined to the summary", "behind the summary"])
def test_a_store_from_before_whose_list_starts_with_joined_messages_is_found_again(tmp_path, monkeypatch, summaries, alone):
    """Hermes joins the summary and two messages of the person; one of them quotes a mark. The last turn is taken back, so the
    proof covers more than the list. The older version found the list in the middle of the store; the first start after an
    update does too, and stores no reply again."""
    settings = {**SMALL, "fresh_tail_count": 12}
    with _older(monkeypatch), opened(tmp_path, **settings) as engine:
        turn(engine, OPENING, row(3, asked("look", 1)), ANSWER)
        quote = f"what is {stored(engine)[2]} there?"
        tail = [row(15, "one more"), row(16, quote), *_calls(17, "line a", "line b", "line c"), row(23, "a dog", "assistant")]
        last = [row(25, "and now?"), row(26, "a bird", "assistant")]
        messages = turn(engine, OPENING, row(3, asked("look", 1)), ANSWER, *TALK, *tail, *last)
        engine.note_turn_complete()
        history = engine.compress(messages, current_tokens=engine.threshold_tokens + 1)
        assert engine._dag.get_session_nodes("S", limit=10) and "quoted_marks" not in engine._durable_commit_proof_payload()
        before = stored(engine)
    at = next(n for n, m in enumerate(history) if quote in str(m["content"]))
    head = {**history[at], "content": f"{history[0]['content']}\n\none more\n\n{quote}"}
    if alone:
        head = {**head, "content": f"one more\n\n{quote}"}
    view = [{k: v for k, v in m.items() if k not in ("timestamp", "message_uid")} if m["role"] != "user" else m
            for m in [*[history[0]][:alone], head, *history[at + 1:-2]]]
    with opened(tmp_path, **settings) as engine:
        turn(engine, view, row(27, "thanks"))
        assert stored(engine)[:len(before)] == before and stored(engine).count("thanks") == 1
        assert not any(text in stored(engine)[len(before):] for text in ("line a", "line b", "line c", "a dog"))


@pytest.mark.parametrize("then", ["goes on", "quotes it again", "sent again", "another reply"])
def test_a_store_from_before_with_a_quoted_mark_goes_on_without_second_rows(tmp_path, monkeypatch, summaries, then):
    """An older version took a text that quotes a mark for the file, in the proof of its last compaction too. The first start
    after an update still accepts that proof. Hermes hands the replies of a saved chat over without a time. A message
    that was taken back and sent again, or a reply that quotes the same mark in other words, is new."""
    settings = {**SMALL, "fresh_tail_count": 4}
    with _older(monkeypatch):
        with opened(tmp_path, **settings) as engine:
            turn(engine, OPENING, row(3, asked("look", 1)), ANSWER)
            mark = stored(engine)[2]
            quote = f"what is {mark} there?"
            quoting = [row(15, quote), row(16, "a dog", "assistant"), row(17, "yes"), row(18, "good", "assistant")]
            messages = turn(engine, OPENING, row(3, asked("look", 1)), ANSWER, *TALK, *quoting)
            engine.note_turn_complete()
            history = engine.compress(messages, current_tokens=engine.threshold_tokens + 1)
            assert engine._dag.get_session_nodes("S", limit=10) and any(quote in str(m["content"]) for m in history)
            assert "quoted_marks" not in engine._durable_commit_proof_payload()
            if then != "sent again":
                history = turn(engine, history, row(27, "and now?" if then == "goes on" else quote), row(28, f"a bird, see {mark}", "assistant"))
            before = stored(engine)
    bare = [{k: v for k, v in m.items() if k != "timestamp"} if m["role"] == "assistant" else m for m in history]
    if then == "sent again":
        bare = [row(29, "yes") if m["content"] == "yes" else m for m in bare]
    if then == "another reply":
        bare[-1] = {**bare[-1], "content": f"{mark} is a bird"}
    with opened(tmp_path, **settings) as engine:
        turn(engine, bare, row(39, "thanks"))
        now = stored(engine)
        assert now[:len(before)] == before and now[-1] == "thanks"
        assert now.count("yes") == (2 if then == "sent again" else 1)
        assert then in ("sent again", "another reply") or len(now) == len(before) + 1
        assert then != "another reply" or f"{mark} is a bird" in now


def test_a_proof_says_when_its_output_quotes_a_mark(tmp_path, summaries):
    with opened(tmp_path, **SMALL) as engine:
        for quote in (False, True):
            at = 40 if quote else 15
            messages = turn(engine, OPENING, *TALK, row(at, f"what is {QUOTED} there?" if quote else "what is there?"), row(at + 1, "a dog", "assistant"))
            engine.note_turn_complete()
            engine.compress(messages, current_tokens=engine.threshold_tokens + 1)
            assert engine._durable_commit_proof_payload()["quoted_marks"] is quote


@pytest.mark.parametrize("shape, alone", [
    (lambda mark: [mark], True),
    (lambda mark: [{"type": "text", "text": mark}], True),
    (lambda mark: [{"type": "text", "text": mark, "cache_control": {"type": "ephemeral"}}], True),
    (lambda mark: [{"type": "text", "content": mark}], True),
    (lambda mark: [{"type": "output_text", "text": {"value": mark}}], True),
    (lambda mark: [{"type": "text", "content": {"content": mark}}], True),
    (lambda mark: [{"type": "output_text", "text": {"value": mark, "note": "new"}}], False),
    (lambda mark: [{"type": "output_text", "text": mark, "extra": "new"}], False),
    (lambda mark: [{"type": "text", "text": mark}, {"type": "text", "text": "new"}], False),
    (lambda mark: [{"type": "text", "text": f"see {mark}"}], False),
    (lambda mark: [{"type": "input_audio", "text": mark}], False),
])
def test_a_note_in_parts_is_its_file_only_where_nothing_else_stands(tmp_path, shape, alone):
    """LCM-X's own note for a large tool result keeps the shape of the part the host sent (``_active_tool_stub_content``)."""
    with opened(tmp_path) as engine:
        turn(engine, OPENING, row(3, asked("look", 1)), ANSWER)
        mark = stored(engine)[2]
        whole = engine._message_replay_identity({"role": "tool", "tool_call_id": "c", "content": mark})
        shown = engine._message_replay_identity({"role": "tool", "tool_call_id": "c", "content": shape(mark)})
        assert mark not in whole[1] and (shown == whole) is alone


def test_a_quoting_message_without_its_last_blank_keeps_its_one_row(tmp_path):
    """Hermes trims a text's edges when it saves it. LCM-X keeps the stored text for that form, no second file."""
    with opened(tmp_path) as engine:
        turn(engine, OPENING, row(3, asked("look", 1)), ANSWER)
        text = f"what is {stored(engine)[2]} there?"
        view = [*OPENING, row(3, saved("look", 1)), ANSWER]
        turn(engine, view, row(5, text + "\n"), row(6, "a dog", "assistant"))
        view += [row(5, text), row(6, "a dog", "assistant")]
        turn(engine, view, row(7, "thanks"), row(8, "sure", "assistant"))
        own = engine._store.get_session_messages("S", limit=9)[4]
        engine._load_host_rewrite_overrides([own])
        assert engine._message_replay_identity(view[4]) in engine._stored_row_forms(own)
        assert len(stored(engine)) == 8


@pytest.mark.parametrize("shown", ["parts", "saved text", "another picture"])
def test_a_stopped_turn_behind_a_picture_is_stored(tmp_path, monkeypatch, shown):
    """Hermes reports a stopped turn once, and an /undo right after it takes the turn out of the list for good. By then an
    earlier picture stands there as its saved text. A list that shows another picture there is not the one LCM-X knows."""
    monkeypatch.setattr(ContextEngine, "on_turn_complete", lambda *a, **k: None, raising=False)
    form = {"parts": asked("look", 1), "saved text": saved("look", 1), "another picture": saved("look", 2)}[shown]
    with opened(tmp_path) as engine:
        turn(engine, OPENING, row(3, asked("look", 1)), ANSWER)
        stopped = [row(5, "read the note"), row(6, "reading", "assistant"), row(7, "Operation interrupted", "assistant")]
        engine.on_turn_complete([*OPENING, row(3, form), ANSWER, *stopped], interrupted=True)
        assert stored(engine)[4:] == ([] if shown == "another picture" else [m["content"] for m in stopped])


@pytest.mark.parametrize("restart", [False, True], ids=["next turn", "after a restart"])
@pytest.mark.parametrize("marked", [False, True], ids=["joined", "joined, with Hermes' sign"])
def test_words_joined_to_a_picture_whose_caption_holds_an_open_item_are_stored(tmp_path, marked, restart):
    """The caption quotes the heading of a task list and an item without a status. Behind such an item everything counted as
    the list: the path, the picture and the words Hermes joined to them after a turn that failed."""
    words = f"explain {_PRESERVED_TODO_CONTEXT_PREFIX}\n- [ ] Check the booking"
    joined = {**row(3, saved(words, 1) + "\n\nCancel the booking"), **({"_merged_turn_prefix": saved(words, 1)} if marked else {})}
    with opened(tmp_path) as engine:
        turn(engine, OPENING, row(3, asked(words, 1)))
        if not restart:
            turn(engine, OPENING, joined, ANSWER)
            assert sum("Cancel the booking" in text for text in stored(engine)) == 1
    with opened(tmp_path) as engine:
        turn(engine, OPENING, joined, ANSWER, row(5, "and now?"))
        assert sum("Cancel the booking" in text for text in stored(engine)) == 1
    with opened(tmp_path / "plain") as engine:  # without joined words it keeps its one row
        turn(engine, OPENING, row(3, asked(words, 1)), ANSWER)
        turn(engine, OPENING, row(3, saved(words, 1)), ANSWER, row(5, "and now?"))
        assert len(stored(engine)) == 5


NOTICE = "[Skills pruned during compression — reload before acting on these tasks]\nThe task list above crossed the boundary."


@pytest.mark.parametrize("words", ["look", f"explain {_PRESERVED_TODO_CONTEXT_PREFIX}\n- [ ] Check the booking"], ids=["look", "an open item"])
@pytest.mark.parametrize("gap", ["\n", "\n\n"], ids=["as a part", "behind the text"])
@pytest.mark.parametrize("lines, one_row", {
    "one item": (["- [>] 1. look at the lamp (in_progress)"], True),
    "an item that quotes the closing line": ([f"- [>] 1. look at\n  {_TODO_CLOSING_LINE}\nin the log (in_progress)"], True),
    "an item with a blank line": (["- [>] 1. look at the lamp\n\nand the door (in_progress)"], True),
    "with the notice about skills": (["- [>] 1. look at the lamp (in_progress)", "", NOTICE], True),
    "words behind the end": (["- [>] 1. look at the lamp (in_progress)", _TODO_CLOSING_LINE, "", "Cancel the booking"], False),
    "two lists": (["- [ ] 1. a (pending)", _TODO_CLOSING_LINE, "", _PRESERVED_TODO_CONTEXT_PREFIX, "- [ ] 1. b (pending)"], False),
}.values(), ids=["item", "closing line quoted", "blank line", "notice", "words behind", "two lists"])
def test_the_lists_that_hermes_writes_behind_a_picture_message_and_no_others(tmp_path, words, gap, lines, one_row):
    """``TodoStore.format_for_injection`` and ``close_todo_snapshot``: the notice stands in front of the closing line."""
    listed = saved(words, 1) + gap + "\n".join([_PRESERVED_TODO_CONTEXT_PREFIX, *lines, *([] if lines[-1] == "Cancel the booking" else [_TODO_CLOSING_LINE])])
    if words != "look":
        assert _host_media_uncut(saved(words, 1), listed, False) is one_row
        return
    with opened(tmp_path) as engine:
        turn(engine, OPENING, row(3, asked(words, 1)), ANSWER)
        turn(engine, OPENING, row(3, listed), ANSWER, row(5, "and now?"))
        assert (len(stored(engine)) == 5) is one_row and (one_row or any("Cancel" in text or "b (pending)" in text for text in stored(engine)))


def test_two_long_pastes_that_name_different_models_stay_two(tmp_path):
    """Each paste begins like Hermes' note about a changed model, and that is the only difference."""
    def paste(model):
        return f"[Note: model was just switched from A to {model}]\n" + "log line\n" * 13_000
    with opened(tmp_path) as engine:
        turn(engine, OPENING, row(3, paste("B")), row(4, "ok", "assistant"))
        assert stored(engine)[2].startswith("[Externalized payload: ")
    with opened(tmp_path) as engine:
        turn(engine, OPENING, row(5, paste("C")), row(6, "ok", "assistant"), row(7, "thanks"))
        held = {engine._message_replay_identity(r, stored_row=True)[1][:60] for r in engine._store.get_session_messages("S", limit=50) if r["role"] == "user"}
        assert sum(text.startswith("[Externalized payload: ") for text in stored(engine)) == 2, held


@pytest.mark.parametrize("long", [False, True], ids=["short", "kept as a file"])
def test_words_joined_to_a_question_behind_an_older_proof_are_stored(tmp_path, monkeypatch, summaries, long):
    """The last message of the older version's compaction quotes a mark; the turn failed and Hermes joined the next words.
    A question without new words is the stored one, a long one too: its row is only the mark of its file."""
    settings = {**SMALL, "fresh_tail_count": 3, "context_threshold": 0.005}
    with _older(monkeypatch), opened(tmp_path, **settings) as engine:
        turn(engine, OPENING, row(3, asked("look", 1)), ANSWER)
        quote = f"what is {stored(engine)[2]} there?" + " and here?" * (12_000 if long else 0)
        messages = turn(engine, OPENING, row(3, asked("look", 1)), ANSWER, *TALK, row(15, quote))
        engine.note_turn_complete()
        history = engine.compress(messages, current_tokens=engine.threshold_tokens + 1)
        assert engine._durable_commit_proof_payload() and "quoted_marks" not in engine._durable_commit_proof_payload()
        before = stored(engine)
        history[-1] = {**history[-1], "content": quote}  # as Hermes has it in its own database
    for _start in range(2):
        with opened(tmp_path, **settings) as engine:
            turn(engine, history)
            assert stored(engine) == before
    with opened(tmp_path, **settings) as engine:
        turn(engine, [*history[:-1], {**history[-1], "content": history[-1]["content"] + "\n\nCancel the booking"}])
        now = stored(engine)
        assert now[:len(before)] == before and len(now) == len(before) + 1
        joined = engine._message_replay_identity(engine._store.get_session_messages("S", limit=1000)[-1], stored_row=True)[1]
        assert joined.endswith("Cancel the booking")
    with opened(tmp_path, **settings) as engine:  # the words are not stored again at the next start
        turn(engine, [*history[:-1], {**history[-1], "content": history[-1]["content"] + "\n\nCancel the booking"}], row(16, "done", "assistant"))
        assert len(stored(engine)) == len(before) + 2


def test_a_stopped_turn_behind_a_picture_with_what_a_memory_added_is_stored(tmp_path, monkeypatch):
    """Hermes gives the picture's text back without the memory's block."""
    monkeypatch.setattr(ContextEngine, "on_turn_complete", lambda *a, **k: None, raising=False)
    parts = asked("look", 1)
    with_memory = [parts[0], {"type": "text", "text": MEMORY}, parts[1]]
    shown = _host_media_cut(_host_media_forms(json.dumps(with_memory))[0])
    assert "memory-context" not in shown
    with opened(tmp_path) as engine:
        turn(engine, OPENING, row(3, with_memory), ANSWER)
        stopped = [row(5, "read the note"), row(6, "reading", "assistant"), row(7, "Operation interrupted", "assistant")]
        engine.on_turn_complete([*OPENING, row(3, shown), ANSWER, *stopped], interrupted=True)
        assert stored(engine)[4:] == [m["content"] for m in stopped]


@pytest.fixture
def send_times(monkeypatch):
    """A Hermes that shows the send time in front of a person's text (``gateway.message_timestamps``, off by default)."""
    stamps, clock = ModuleType("gateway.message_timestamps"), ModuleType("hermes_time")
    stamps.format_message_timestamp, clock.get_timezone = lambda at, tz=None: f"[time {at:.0f}]", lambda: None
    monkeypatch.setitem(sys.modules, stamps.__name__, stamps)
    monkeypatch.setitem(sys.modules, clock.__name__, clock)
    monkeypatch.setattr(message_content, "_host_time", None)  # looked up once per process


def timed(message):
    """The person's message with its time in front, in a text and in the first part of one with a picture."""
    shown, content = f"[time {message['timestamp']:.0f}] ", message["content"]
    if isinstance(content, str):
        return {**message, "content": shown + content}
    return {**message, "content": [{**content[0], "text": shown + content[0]["text"]}, *content[1:]]}


@pytest.mark.parametrize("before", [False, True], ids=["stored without", "stored with"])
@pytest.mark.parametrize("later", [False, True], ids=["shown without", "shown with"])
def test_a_picture_keeps_its_one_row_with_and_without_its_send_time(tmp_path, send_times, before, later):
    sent, shown = row(3, asked("look", 1)), row(3, saved("look", 1))
    with opened(tmp_path) as engine:
        turn(engine, OPENING, timed(sent) if before else sent, ANSWER)
        turn(engine, OPENING, timed(shown) if later else shown, ANSWER, row(5, "and now?"), row(6, "a dog", "assistant"))
    with opened(tmp_path) as engine:
        messages = turn(engine, OPENING, timed(shown) if later else shown, ANSWER, row(5, "and now?"), row(6, "a dog", "assistant"), row(7, "bye"))
        ids = engine._get_store_id_map_for_messages(messages)
        assert len(stored(engine)) == 7 and [ids.get(id(m)) for m in messages] == [1, 2, 3, 4, 5, 6, 7]
        other = timed(row(8, saved("look", 2)))
        turn(engine, messages, row(8, "yes", "assistant"), other)
        assert sum("/m/2.png" in text for text in stored(engine)) == 1


@pytest.mark.parametrize("picture_form, times", [("parts", "on"), *[(form, times) for form in ("saved text", "another picture")
                                                                    for times in ("on", "turned on", "turned off")]])
def test_a_stopped_turn_behind_a_picture_and_a_row_stored_in_another_form(tmp_path, monkeypatch, send_times, times, picture_form):
    """The first message is stored with a line break at its end that Hermes takes off (#3774), the second as parts. In front of
    both the send time is there before the stop, after it, or both times. Hermes never puts it into parts afterwards."""
    monkeypatch.setattr(ContextEngine, "on_turn_complete", lambda *a, **k: None, raising=False)
    first, second = row(1, "hello\n"), row(3, asked("look", 1))
    form = {"parts": asked("look", 1), "saved text": saved("look", 1), "another picture": saved("look", 2)}[picture_form]
    was = timed if times != "turned on" else dict
    now = timed if times != "turned off" else dict
    stopped = [row(5, "read the note"), row(6, "reading", "assistant"), row(7, "Operation interrupted", "assistant")]
    with opened(tmp_path) as engine:
        turn(engine, [was(first), OPENING[1], was(second), ANSWER])
        shown = [now(row(1, "hello")), OPENING[1], now(row(3, form)), ANSWER, now(stopped[0]), *stopped[1:]]
        engine.on_turn_complete(deepcopy(shown), interrupted=True)
        added = stored(engine)[4:]
        assert [text.split("] ")[-1] for text in added] == ([] if picture_form == "another picture" else [m["content"] for m in stopped])
        if picture_form != "another picture":
            engine.ingest(deepcopy([*shown, now(row(8, "next"))]))
            assert len(stored(engine)) == 8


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


def test_two_pictures_whose_caption_quotes_the_heading_of_a_task_list_stay_two(tmp_path):
    """Hermes adds its task list behind a text, and LCM-X leaves it out of the comparison. In a message in parts that would
    leave out the picture and its path too."""
    words = f"explain {_PRESERVED_TODO_CONTEXT_PREFIX}"
    with opened(tmp_path) as engine:
        turn(engine, OPENING, row(3, asked(words, 1)), ANSWER)
    with opened(tmp_path) as engine:
        turn(engine, OPENING, row(5, asked(words, 2)), row(6, "two cats", "assistant"), row(7, "and now?"))
        assert len(stored(engine)) == 7
        assert sum("/m/2.png" in text for text in stored(engine)) == 1


@pytest.mark.parametrize("quote", [False, True], ids=["a note alone", "a quote beside it"])
def test_words_that_hermes_joined_to_a_note_get_a_row_after_a_restart(tmp_path, summaries, quote):
    """A big paste ends a compaction as LCM-X's note, the turn fails, and Hermes joins the next words to it. A proof of this
    version is never read as an older one wrote it: there the note and the words would be the file."""
    settings = {**SMALL, "context_threshold": 0.005, "large_output_externalization_enabled": True}
    said = f"what is {QUOTED} there?" if quote else "what is there?"
    with opened(tmp_path, **settings) as engine:
        messages = turn(engine, OPENING, *TALK, row(15, said), row(16, "a dog", "assistant"), row(17, "paste: " + "word " * 22_000))
        engine.note_turn_complete()
        history = engine.compress(messages, current_tokens=engine.threshold_tokens + 1)
        note = history[-1]
        assert engine._durable_commit_proof_payload() and reconcile._mark_stands_alone(note["content"])
        before = stored(engine)
    with opened(tmp_path, **settings) as engine:
        turn(engine, [*history[:-1], {**note, "content": note["content"] + "\n\nCancel the booking"}])
        assert sum("Cancel the booking" in text for text in stored(engine)) == 1 and len(stored(engine)) == len(before) + 1


@pytest.mark.parametrize("again", ["parts", "saved text"])
def test_the_same_picture_again_keeps_both_rows_in_the_list_and_behind_a_compaction(tmp_path, summaries, again):
    """The first one is shown as saved text by now, the second one still in parts, or both as text."""
    settings = {**SMALL, "fresh_tail_count": 6}
    with opened(tmp_path, **settings) as engine:
        first = turn(engine, OPENING, *TALK, row(15, asked("look", 1)), row(16, "two cats", "assistant"))
        messages = turn(engine, first[:-2], row(15, saved("look", 1)), row(16, "two cats", "assistant"),
                        row(17, asked("look", 1)), row(18, "cats again", "assistant"))
        if again == "saved text":
            messages = turn(engine, messages[:-2], row(17, saved("look", 1)), row(18, "cats again", "assistant"))
        assert len(stored(engine)) == 14
        engine.note_turn_complete()
        history = engine.compress(messages, current_tokens=engine.threshold_tokens + 1)
        payload = engine._durable_commit_proof_payload()
        carried = {n for _, start, end in payload["carry_ranges"] for n in range(start + 1, end + 1)}
    bare_replies = [{k: v for k, v in m.items() if k != "timestamp"} if m["role"] == "assistant" else m for m in history]
    with opened(tmp_path, **settings) as engine:
        turn(engine, bare_replies, row(19, "thanks"))
        assert len(stored(engine)) == 15
    assert 13 in carried  # the first one can be left out of it; the restart above finds its row by its time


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
