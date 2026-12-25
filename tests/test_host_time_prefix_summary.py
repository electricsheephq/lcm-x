"""#3774: Hermes can show the send time before user rows (``gateway.message_timestamps``). It does so in the turn a row is
sent in and in every chat it loads, LCM's own summary block included, and takes the time off when the turn ends. LCM's
block must stay generated context, or the next summary reads LCM's own text as the person's words. A person's message is
one row, with the time and without it."""
from contextlib import contextmanager, ExitStack
from datetime import datetime, timezone
from itertools import count, product
import json
import re
from shutil import copytree
import sqlite3
import sys
import threading
import time
from types import ModuleType

import pytest

from hermes_lcm import engine as engine_module, host_uid_emit, message_content, reconcile, sender_capture, survival_fit
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.store import MessageStore
from hermes_lcm.tokens import count_messages_tokens

from tests import test_issue_534_recovery_descriptors as recovery
from tests import test_issue_1162_retained_escape as stuck
from tests.invariants.test_p0_sidecar_ingest import STEER_OPEN
from tests import test_issue_1674_known_ids as known_ids
from tests.test_issue_1162_retained_escape import lines as lines
from tests.test_issue_1674_known_ids import Chat, _state_db, deepcopy, lived, opened, started, stored
from tests.test_issue_581_582_store_complete_survival import summaries as summaries

pytestmark = pytest.mark.issue(3774)


@pytest.fixture(autouse=True, params=["shadow", "on", "off"])
def id_mode(monkeypatch, request):
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", True)
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", request.param)


def time_shown(at, tz=timezone.utc):
    return f"[{datetime.fromtimestamp(at, tz):%a %Y-%m-%d %H:%M:%S %Z}]"


@pytest.fixture(autouse=True)
def hermes(monkeypatch):
    """The two functions of the host that say what it puts before a user row: ``format_message_timestamp`` and its zone."""
    stamps, clock = ModuleType("gateway.message_timestamps"), ModuleType("hermes_time")
    stamps.format_message_timestamp, clock.get_timezone = time_shown, lambda: timezone.utc
    monkeypatch.setitem(sys.modules, stamps.__name__, stamps)
    monkeypatch.setitem(sys.modules, clock.__name__, clock)
    monkeypatch.setattr(message_content, "_host_time", None, raising=False)  # looked up once per process


def loaded(rows):
    """The rows of a chat that Hermes loads. It takes the whitespace at the edges of a text off, then the time goes in front."""
    return [{**row, "content": row["content"].strip()} if row["role"] in ("user", "assistant") and isinstance(row["content"], str)
            else row for row in known_ids.loaded(rows)]


def stamped(rows):
    """What Hermes sends: every user row starts with ``[Tue 2026-12-22 02:23:39 GMT] ``, one that has a time keeps it."""
    out = []
    for row in rows:
        row = dict(row)
        if row["role"] == "user":
            row.setdefault("timestamp", AT)  # Hermes keeps a time on every row it stores, LCM's block too
            shown = re.match(r"\[[A-Z][a-z]{2} \d{4}-\d\d-\d\d \d\d:\d\d:\d\d \w+\] ", row["content"])
            row["content"] = row["content"] if shown else f"{time_shown(row['timestamp'])} {row['content']}"
        out.append(row)
    return out


AT, SHOWN = 1_790_000_000.25, "[Mon 2026-09-21 14:13:20 UTC] "
OK = {"role": "assistant", "content": "ok"}


def asked(text, uid=None, at=AT):
    return {"role": "user", "content": text, "timestamp": at, "message_uid": uid}


def texts(rows):
    return [row[1] for row in rows if row[0] == "user"]


def read_by(engine, rows):
    """The host's list as LCM reads it."""
    return engine._with_send_times_as_stored(rows)[0]


def block_in(rows):
    return next(row for row in rows if row["role"] == "user" and "Summary (d" in row["content"])


@contextmanager
def an_older_version(monkeypatch):
    """LCM before it knew the host's time: a row is the text the host sent, time included."""
    with monkeypatch.context() as old:
        old.setattr(reconcile.ReconcileMixin, "_with_send_times_as_stored",
                    lambda self, messages, host_pairs=(), bound=None: (messages, host_pairs), raising=False)
        yield


def lived_alone(path, chat, result=None):
    """One request, then a long run of calls: the compaction keeps the request itself in its block (the objective)."""
    path.mkdir()
    with opened(path) as engine:
        rows = [chat.row("ask", "user", "fix the lamp in the hall")]
        for number in range(12):
            rows += [chat.call(f"c{number}", f"call-{number}"), chat.result(f"r{number}", f"call-{number}")]
            rows[-1]["content"] = result or rows[-1]["content"]
        engine.ingest(deepcopy(rows))
        out = engine.compress(deepcopy(rows), current_tokens=40_000, force=True)
        assert engine._last_compression_status == "compacted", engine._last_compression_noop_reason
        chat.rows = [r if r.get("message_uid") else chat.row(f"head-{at}", r["role"], r["content"]) for at, r in enumerate(out)]
        engine.ingest(deepcopy(chat.rows))
    return chat.rows


@pytest.mark.parametrize("note", [True, False], ids=["with its note", "without a note"])
@pytest.mark.parametrize("objective", [False, True])
def test_own_summary_block_behind_a_host_time_is_not_stored_as_a_user_message(tmp_path, summaries, monkeypatch, objective, note):
    """The nodes of the summaries are proof enough. The note of the last compaction can be missing or be of another one."""
    if not note:
        monkeypatch.setattr(LCMEngine, "_active_emission_proof", lambda self: None)
    chat, path = Chat(), tmp_path / "chat"
    lived_alone(path, chat) if objective else lived(path, chat)
    rows = loaded(chat.rows if objective else chat.rows[:-2])
    assert block_in(rows)["content"].startswith("[Current user objective preserved") == objective
    added = started(path, stamped([*rows, chat.row("after", "user")]))
    assert [r for r in added if "Summary (d" in str(r[1])] == []
    assert len(texts(added)) == 1, added


@pytest.mark.parametrize("objective", [False, True])
def test_the_next_compaction_does_not_summarise_its_own_block(tmp_path, summaries, objective):
    """The effect: a summary written from LCM's own text, which then stands in the chat as something the person said."""
    chat, path = Chat(), tmp_path / "chat"
    lived_alone(path, chat) if objective else lived(path, chat)
    rows = loaded(chat.rows if objective else chat.rows[:-2])
    sent = stamped([*rows, *(m for n in range(8) for m in chat.turn(f"later-{n}"))])
    with opened(path) as engine:
        engine.ingest(deepcopy(sent))
        out = engine.compress(deepcopy(sent), current_tokens=40_000, force=True)
        assert engine._last_compression_status == "compacted", engine._last_compression_noop_reason
        kept = {row["store_id"]: str(row["content"]) for row in engine._store.get_session_messages("S", limit=100_000)}
        leaves = [n for n in engine._dag.get_session_nodes("S") if n.source_type == "messages"]
    assert [kept[i][:90] for n in leaves for i in n.source_ids if "Summary (d" in kept.get(i, "")] == []
    assert sum(str(r.get("content")).count("[Expand for details:") for r in out if r["role"] == "user") <= 2


def test_the_objective_alone_is_not_stored_behind_a_time_either(tmp_path, summaries, monkeypatch):
    """The summary did not fit, so LCM handed over the request alone."""
    monkeypatch.setattr(engine_module, "summarize_with_escalation",
                        lambda *a, **k: ("one two three " * 2_000 + "\nExpand for details about: turns", 1))
    chat, path = Chat(), tmp_path / "chat"
    rows = loaded(lived_alone(path, chat, result="amber lilac " * 3_000))
    assert rows[0]["content"] == "[Current user objective preserved from compacted history]\nfix the lamp in the hall"
    sent = stamped([*rows, chat.row("after", "user")])
    assert texts(started(path, sent)) == [sent[-1]["content"]]
    sent += stamped([OK, chat.row("edited", "user", rows[0]["content"] + "way, not in the kitchen")])
    assert texts(started(path, sent)) == [sent[-1]["content"]]  # it only begins like it


@pytest.mark.parametrize("show", [stamped, list], ids=["times", "no times"])
def test_the_overflow_note_is_not_stored_behind_a_time_either(tmp_path, monkeypatch, show):
    engine = recovery._engine(tmp_path)
    before, out = recovery._recover(engine, monkeypatch)
    recovery._commit(engine, before)
    host = [*({**row, "timestamp": AT + at} for at, row in enumerate(deepcopy(out))), {"role": "assistant", "content": "done"}]
    engine.ingest(deepcopy(host))
    engine.shutdown()
    engine = recovery._engine(tmp_path)
    engine.ingest(show([*host, asked("next request", at=AT + 900)]))
    assert out[-1]["content"].startswith("[LCM overflow recovery] ")
    assert not any(out[-1]["content"] in text for text in recovery._contents(engine))
    engine.shutdown()


@pytest.mark.parametrize("early", [True, False], ids=["stored in the turn", "stored at its end"])
@pytest.mark.parametrize("words", ["please look at lamp {}", "please look at lamp {}\n", "\n  please look at lamp {} \n\n"],
                         ids=["words", "a line", "blanks around it"])
def test_the_prompt_is_stored_once_when_the_host_takes_its_time_off_after_the_turn(tmp_path, summaries, words, early):
    """Hermes sends the live prompt with its time and, when the turn ends, puts the clean text back on the same row. The
    next turn loads the chat, and then the whitespace at the edges is gone too."""
    chat, path = Chat(), tmp_path / "chat"
    lived(path, chat)
    rows = loaded(chat.rows[:-2])
    for number in range(3):
        prompt = chat.row(f"live-{number}", "user", words.format(number))
        with opened(path) as engine:
            before = len(stored(engine))
            live = stamped([*rows, prompt])
            if early:
                engine.ingest(deepcopy(live))
            live[-1]["content"] = prompt["content"]
            answer = chat.row(f"live-{number}-answer", "assistant", f"lamp {number} is fine")
            engine.ingest(deepcopy([*live, answer]))
            added = stored(engine)[before:]
        assert len(texts(added)) == 1 and f"lamp {number}" in texts(added)[0], added
        assert [row[1] for row in added].count(answer["content"]) == 1, added
        rows = loaded([*rows, prompt, answer])


WAYS_IN = {
    "ingest": lambda engine, rows: engine.ingest(rows),
    "preflight": lambda engine, rows: engine.should_compress_preflight(rows),
    "compress": lambda engine, rows: engine.compress(rows, current_tokens=20),
    "tool call": lambda engine, rows: engine.handle_tool_call("lcm_status", {}, messages=rows),
    "session end": lambda engine, rows: engine.on_session_end("S", rows),
}


@pytest.mark.parametrize("before, after", [(stamped, list), (list, stamped)], ids=["times turned off", "times turned on"])
@pytest.mark.parametrize("way", list(WAYS_IN))
def test_a_stored_row_is_known_on_every_way_in(tmp_path, way, before, after):
    chat = Chat()
    rows = [*chat.turn("a"), *chat.turn("b")]
    started(tmp_path, before(rows))
    new = chat.turn("c")
    with opened(tmp_path) as engine:
        old = stored(engine)
        WAYS_IN[way](engine, deepcopy(after([*rows, *new])))
        added = stored(engine)[len(old):]
    assert [text for _role, text, *_ in added] == [row["content"] for row in after(new)]


@pytest.mark.parametrize("first", ["hi", "hi\n"], ids=["words", "a line break"])
@pytest.mark.parametrize("before, after", [(stamped, stamped), (stamped, list), (list, stamped)],
                         ids=["times on", "times turned off", "times turned on"])
def test_a_stopped_turn_is_not_lost(tmp_path, before, after, first):
    """LCM takes it when it stops, also a message the person sent into it. After ``/undo`` no later turn brings it."""
    chat = Chat()
    rows = [asked(first, "A"), OK]
    started(tmp_path, before(rows))
    rows = after([*loaded(rows), chat.row("stopped", "user")])
    with opened(tmp_path) as engine:
        engine.ingest(deepcopy(rows))
        rows += [chat.row("sent into it", "user"), {"role": "assistant", "content": "I was at"}]
        engine.on_turn_complete(deepcopy(rows), interrupted=True)
        at_the_stop = stored(engine)
        assert "sent into it" in at_the_stop[-2][1] and at_the_stop[-1][1] == "I was at"
        engine.ingest(deepcopy([*rows, *after([chat.row("next", "user")])]))
        assert [text for _role, text, *_ in stored(engine)].count("I was at") == 1
        assert sum("sent into it" in text for _role, text, *_ in stored(engine)) == 1


@pytest.mark.parametrize("before, after", [(stamped, stamped), (stamped, list), (list, stamped)],
                         ids=["times on", "times turned off", "times turned on"])
@pytest.mark.parametrize("words, stored_as", [
    ("amber lilac ochre " * 17_000 + "ok?", "[Externalized payload: kind=raw_payload"),
    (f"look: data:image/png;base64,{'QUJDREVG' * 9_000} ok?", "[Externalized payload: kind=media_payload"),
    (f"look: {'QUJDREVG' * 9_000} ok?", "ok?"),
], ids=["a long text", "a picture in it", "a file in it"])
def test_a_long_text_is_one_row_with_its_time_and_without(tmp_path, summaries, monkeypatch, before, after, words, stored_as):
    """A very long text, or the long part of one, is stored as a pointer to a file. The file holds it as it was sent."""
    chat, path = Chat(), tmp_path / "chat"
    path.mkdir()
    rows = loaded([row for name, text in (("short", None), ("long", words), ("last", None))
                   for row in chat.turn(name, texts=(text, None, None))])
    first = texts(started(path, before(rows)))
    assert [stored_as in text for text in first] == [False, True, False] and len(first[1]) < 600
    for number in range(2):
        rows = [*rows, chat.row(f"after-{number}", "user")]
        assert [row[0] for row in started(path, after(rows))] == ["user"]
    with opened(path) as engine:  # the host can have the pointer in its list too, once LCM put it there
        pointer = {**next(row for row in rows if row["content"] == words), "content": first[1]}
        monkeypatch.setattr(reconcile, "load_externalized_payload", lambda *a, **k: pytest.fail("the row is known without its file"))
        assert read_by(engine, [*stamped([pointer]), chat.row("new", "user")])[0]["content"] == first[1]


@pytest.mark.parametrize("before, after", [(stamped, stamped), (stamped, list), (list, stamped), (list, list)],
                         ids=["times on", "times turned off", "times turned on", "no times"])
@pytest.mark.parametrize("words", [
    "the lamp?\n", "\n  the lamp?", "\n" + "amber lilac ochre " * 17_000 + "\n", f"\n look: {'QUJDREVG' * 9_000} ok? \n",
    "what is [Externalized payload: kind=raw_payload; role=user; chars=5; ref=a.json]?\n",
], ids=["a line", "blanks in front", "a long text", "a file in it", "about a pointer"])
def test_whitespace_at_the_edges_of_a_text_makes_no_second_row(tmp_path, before, after, words):
    """LCM stores a text as it was sent. Hermes loads it without the whitespace at its edges, then puts the time in front."""
    chat = Chat()
    rows = [*chat.turn("edges", texts=(words, None, None)), *chat.turn("last")]
    started(tmp_path, before(rows))
    for number in range(2):
        rows = [*loaded(rows), chat.row(f"after-{number}", "user")]
        assert [row[0] for row in started(tmp_path, after(rows))] == ["user"]


@pytest.mark.parametrize("before", [stamped, list], ids=["times on", "times turned on"])
@pytest.mark.parametrize("said", [["hi", "\n hi\n"], ["hi\n", " hi"], ["hi\n"], [" hi", "hi\n", " hi"]],
                         ids=["words first", "blanks in both", "one row", "in turn"])
def test_texts_of_one_second_that_differ_by_blanks_have_a_row_each(tmp_path, before, said):
    """The host loads them all as the same words. Those words once more are a new row, and it is stored at once."""
    rows = [row for at, text in enumerate(said) for row in (asked(text, f"A{at}"), {**OK, "content": f"answer {at}"})]
    started(tmp_path, before(rows))
    assert [row[:2] for row in started(tmp_path, stamped([*loaded(rows), asked("hi", "C")]))] == [("user", SHOWN + "hi")]


@pytest.mark.parametrize("cold", [True, False], ids=["loaded before each turn", "one process"])
@pytest.mark.parametrize("said", [["yes"] * 3, ["hi\n", "hi", "hi\n"], [" hi", "hi\n", " hi"]], ids=["the same", "blanks", "blanks in turn"])
def test_messages_of_one_second_with_the_same_words_are_stored_once_each_and_in_order(tmp_path, said, cold):
    """Whichever of the turns store their message as they start, with its time, and which ones at their end, without it."""
    for early in product((True, False), repeat=len(said)):
        path, chat, rows = tmp_path / "".join("ny"[at] for at in early), [], []
        with ExitStack() as stack:
            engine = None
            for number, text in enumerate(said):
                if engine is None or cold:
                    stack.pop_all().close()
                    engine, rows = stack.enter_context(opened(path)), stamped(loaded(deepcopy(chat)))
                prompt, answer = asked(text, f"U{number}"), {**OK, "content": f"answer {number}"}
                live, before = stamped([*rows, prompt]), len(stored(engine))
                if early[number]:
                    engine.ingest(deepcopy(live))
                    assert [row[:2] for row in stored(engine)[before:]] == [("user", SHOWN + text)], (early, number)
                live[-1]["content"] = text
                rows = [*live, answer]
                engine.ingest(deepcopy(rows))
                assert [row[1].removeprefix(SHOWN) for row in stored(engine)[before:]] == [text, answer["content"]], (early, number)
                chat += [prompt, answer]


@pytest.mark.parametrize("shown, read", [
    ([SHOWN + "hi"] * 4, [" hi", SHOWN + "hi", "hi", SHOWN + "hi"]), ([SHOWN + "hi"] * 3, [" hi", SHOWN + "hi", "hi"]),
    ([SHOWN + "hi", "hi"], [SHOWN + "hi", "hi"]), ([SHOWN + " hi"], [" hi"]), ([SHOWN + "hi\n"], ["hi"]),
    ([SHOWN + "hi"], [SHOWN + "hi"]), ([SHOWN + "hi"] * 2, [" hi", SHOWN + "hi"]),
], ids=["one more", "all", "the last two", "the first one by its blanks", "none by its text",
        "the one between by its time", "the first two, in order"])
def test_rows_of_one_second_with_the_same_words_go_in_order(tmp_path, shown, read):
    """When the list has fewer of them than the store, the text says which ones they are, and if it does not, they are the last."""
    started(tmp_path, [row for at, text in enumerate([" hi", SHOWN + "hi", "hi"]) for row in (asked(text, f"A{at}"), OK)])
    with opened(tmp_path) as engine:
        assert [row["content"] for row in read_by(engine, [asked(text) for text in shown])] == read


@pytest.mark.parametrize("gone", [2, 0, 1], ids=["the last one", "the first one", "the one between"])
@pytest.mark.parametrize("times", [False, pytest.param(True, marks=pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="#3774, a limit: only the host's id tells the new message from the one that is gone"))],
    ids=["without times", "with times"])
def test_a_message_sent_in_the_second_of_one_that_is_gone_is_stored(tmp_path, times, gone):
    """Three messages of one second with the same words, the one between with a blank in front. One of them leaves the list,
    and another is sent in that very second. Behind the time the list is the one of a chat that still has the old one, which
    must not be stored again, so the new one is taken for it. Without times that is so for three equal texts only."""
    show, chat = stamped if times else deepcopy, []
    for number, text in enumerate(["hi", " hi", "hi"]):
        with opened(tmp_path) as engine:
            rows = show(loaded(deepcopy(chat)))
            chat += [asked(text, f"U{number}"), {**OK, "content": f"answer {number}"}]
            engine.ingest([*rows, *deepcopy(chat[-2:])])
    del chat[2 * gone:2 * gone + 2]
    with opened(tmp_path) as engine:
        before = len(stored(engine))
        engine.ingest(show([*loaded(deepcopy(chat)), asked("hi", "NEW")]))
        assert [row[1] for row in stored(engine)[before:] if row[0] == "user"] == [SHOWN * times + "hi"]


def test_a_row_with_a_time_is_read_with_the_blanks_it_is_stored_with(tmp_path):
    """One without, here and in the store, is left to the match of the rows, as in a chat that never had a time. Blanks are
    no text to know."""
    kept = ["\n hi \n", f"{SHOWN}yes\n", " no\n", f"{SHOWN}\n", f"{SHOWN}\tso\n"]
    started(tmp_path, [row for at, text in enumerate(kept) for row in (asked(text, f"A{at}"), OK)])
    with opened(tmp_path) as engine:
        assert read_by(engine, rows := [asked("hi"), OK, asked("\t"), OK, asked(SHOWN)]) is rows
        rows = read_by(engine, shown := [asked("hi"), asked(f"{SHOWN}yes"), asked(f"{SHOWN}no"), asked("so")])
        assert [row["content"] for row in rows] == ["hi", *kept[1:3], kept[4]]
        assert engine._way_back(shown, rows)(rows) == shown


def test_no_file_is_read_for_a_text_that_is_longer_than_what_it_holds(tmp_path, monkeypatch):
    long = "amber lilac ochre " * 17_000
    started(tmp_path, [asked(long, "A"), OK])
    monkeypatch.setattr(reconcile, "load_externalized_payload", lambda *a, **k: pytest.fail("the text cannot be in it"))
    with opened(tmp_path) as engine:
        assert read_by(engine, rows := [asked(f"{SHOWN}{long} and the lamp", "B"), OK]) is rows


@pytest.mark.parametrize("show", [stamped, list], ids=["times still on", "times turned off"])
def test_rows_an_older_version_stored_behind_a_time_are_not_stored_again(tmp_path, summaries, monkeypatch, request, show):
    """After the upgrade the same rows come back with the time or, once the person turned the setting off, without it.
    The older version stored the questions both ways. Without the host's ids that can bring some answers back once."""
    chat, path = Chat(), tmp_path / "chat"
    lived(path, chat)
    rows = [*loaded(chat.rows[:-2]), chat.row("asked", "user")]
    with an_older_version(monkeypatch), opened(path) as engine:
        engine.ingest(deepcopy(stamped(rows)))
        old = stored(engine)
    behind_a_time = [text for text in texts(old) if text.startswith("[Mon ")]
    assert any("Summary (d" in text for text in behind_a_time) and any("] asked" in text for text in behind_a_time)
    rows += [*loaded([chat.row("asked-answer", "assistant")]), chat.row("after", "user")]
    for _load in range(2):
        with opened(path) as engine:
            engine.ingest(deepcopy(show(rows)))
            now = stored(engine)
    added = now[len(old):]
    assert now[:len(old)] == old  # what is stored stays as it is: this repairs nothing
    assert [text.endswith(rows[-1]["content"]) for text in texts(added)] == [True], added
    assert len(added) == 2 or request.node.callspec.params["id_mode"] == "off", added


@pytest.mark.parametrize("words", ["", "\n", "\n\nand the lamp?", f"\n\nread this: {'QUJDREVG' * 512}"],
                         ids=["the block alone", "a line behind it", "a question behind it", "a file in the question behind it"])
def test_our_block_that_an_older_version_stored_behind_a_time(tmp_path, summaries, monkeypatch, words):
    """With the times on it is known by that row. Once they are off, the block alone is LCM's own again: with a time it
    would be a text of the person. With a question behind it, it is the person's row, and that is read as it is stored."""
    chat, path = Chat(), tmp_path / "chat"
    lived(path, chat)
    block = {**block_in(loaded(chat.rows)), "timestamp": AT + 5000, "message_uid": "glued" if words else "block"}
    shown = {**block, "content": block["content"] + words}
    with an_older_version(monkeypatch), opened(path) as engine:
        engine.ingest(stamped([shown, OK]))
        assert any(text.startswith(stamped([block])[0]["content"]) for text in texts(stored(engine)))
    for show in (stamped, list):
        assert texts(started(path, show(loaded([shown, OK])))) == []
    with opened(path) as engine:
        read = [read_by(engine, show(loaded([shown, OK])))[0]["content"] for show in (stamped, list)]
    timed = stamped([shown])[0]["content"]
    assert read == [timed, timed if words.strip() else block["content"]]


class BrokenClock(dict):
    def get(self, key, default=None):
        if key == "timestamp":
            raise RuntimeError("the host cannot read its clock")
        return super().get(key, default)


@pytest.mark.parametrize("sent_at", ["missing", None, "soon", 0.0, AT + 1, True, float("nan"), "raises"])
def test_a_time_that_the_row_does_not_prove_changes_nothing(tmp_path, summaries, monkeypatch, sent_at):
    """No ``timestamp`` that can be read, or one of another second: every row is read as before, with the time as part of
    its text. Nothing is dropped; LCM's own block is then still stored as a user row, as it was."""
    chat = Chat()
    lived(tmp_path / "chat", chat)
    rows = [*loaded(chat.rows[:-2]), chat.row("asked", "user")]
    sent = [{k: v for k, v in row.items() if k != "timestamp"} for row in stamped(rows)]
    if sent_at != "missing":
        sent = [(BrokenClock if sent_at == "raises" else dict)(row, timestamp=sent_at) if row["role"] == "user" else row
                for row in sent]

    def loads(path):
        copytree(tmp_path / "chat", path)
        for _load in range(2):
            with opened(path) as engine:
                engine.ingest(deepcopy(sent))
                yield stored(engine)

    now = list(loads(tmp_path / "now"))
    assert {block_in(sent)["content"], sent[-1]["content"]} <= set(texts(now[0]))
    with an_older_version(monkeypatch):
        assert list(loads(tmp_path / "older")) == now


def test_a_row_that_cannot_be_read_is_only_one_row(tmp_path):
    started(tmp_path, [asked("hi", "A"), OK])
    with opened(tmp_path) as engine:
        shown = [BrokenClock(asked("odd")), asked("far", at=1e300), asked(SHOWN + "hi", "A")]
        rows = read_by(engine, shown)
        assert [row["content"] for row in rows] == ["odd", "far", "hi"]
        assert [row["content"] for row in engine._way_back(shown, rows)(rows)] == ["odd", "far", SHOWN + "hi"]


@pytest.mark.parametrize("way", ["ingest", "preflight"])
@pytest.mark.parametrize("quote", [
    "why this?\n\n{}", "{}\n\nwhy this?", "{}", "[Current user objective preserved from compacted history]\nmy own words\n\n---\n\n{}",
], ids=["words before", "words behind", "alone", "behind an objective of their own"])
def test_a_person_who_quotes_a_summary_is_stored_with_the_times_as_without(tmp_path, summaries, request, quote, way):
    """Who sent it is kept too. LCM notes that for the very row the host sends."""
    chat, path = Chat(), tmp_path / "chat"
    lived(path, chat)
    rows = loaded(chat.rows[:-2])
    text = quote.format(block_in(rows)["content"])
    for show, name in ((list, "off"), (stamped, "on")):
        copytree(path, tmp_path / name)
        sent = show([*rows, chat.row("quote", "user", text)])
        with opened(tmp_path / name) as engine:
            assert sender_capture.create_pending(engine, dict(
                conversation_history=sent, platform="telegram", turn_id=request.node.name, sender_id="100", session_id="S"))
            WAYS_IN[way](engine, sent)
            kept = engine._store._conn.execute("SELECT sender_id FROM messages WHERE content LIKE '%' || ?", (text,)).fetchall()
        assert ("telegram:100",) in map(tuple, kept)


@pytest.mark.parametrize("text", [
    "[LCM overflow recovery] hello", "[Current user objective preserved from compacted history]\nfix the lamp",
    "[Recent Summary (d0, node 99)]\nnobody wrote this\n[Expand for details: nothing]",
    "[Current user objective preserved from compacted history]\nfix it" + "\n\n---\n\n[Recent Summary (d0, node 99)]\nx\n[Expand for details: x]" * 40,
    "{} ", "{} why this?",
], ids=["a note", "an objective", "a summary", "an objective before many", "the block and a space", "words right behind the block"])
def test_a_text_that_only_looks_like_lcms_own_is_stored_as_it_is_shown(tmp_path, summaries, monkeypatch, text):
    chat, path = Chat(), tmp_path / "chat"
    lived(path, chat)
    rows = loaded(chat.rows[:-2])
    sent = stamped([*rows, chat.row("typed", "user", text.replace("{}", block_in(rows)["content"]))])
    with opened(path) as engine:
        get_node, looked_up = engine._dag.get_node, []
        monkeypatch.setattr(engine._dag, "get_node", lambda node_id: looked_up.append(node_id) or get_node(node_id))
        assert read_by(engine, sent)[-1] is sent[-1] and looked_up.count(99) <= 1
    assert texts(started(path, sent)) == [sent[-1]["content"]]


def test_the_sender_of_a_repaired_text_is_known_as_before(tmp_path, request):
    """LCM reads this row as a copy too, but not because of a time."""
    rows = [asked("hi\ud800")]
    with opened(tmp_path) as engine:
        assert sender_capture.create_pending(engine, dict(
            conversation_history=rows, platform="telegram", turn_id=request.node.name, sender_id="100", session_id="S"))
        engine.ingest(deepcopy(rows))
        assert engine._store._conn.execute("SELECT sender_id FROM messages").fetchone()[0] == "telegram:100"


def test_a_time_a_person_put_before_a_quoted_block_stays(tmp_path, summaries):
    chat, path = Chat(), tmp_path / "chat"
    lived(path, chat)
    rows = loaded(chat.rows[:-2])
    quote = chat.row("quote", "user", f"{time_shown(AT - 3600)} {block_in(rows)['content']}")
    assert quote["content"] in texts(started(path, stamped([*rows, quote])))


@pytest.mark.parametrize("show", [stamped, list], ids=["times on", "no times"])
@pytest.mark.parametrize("pasted", [(True, True), (True, False), (False, True)], ids=["twice", "then without", "then with"])
def test_a_pasted_time_is_never_taken_for_the_hosts(tmp_path, summaries, show, pasted):
    """A line from a log, taken back and sent again with another time: the time is all that is new, and it is the person's.
    It is a whole hour from the row's own clock, as the host's time in another zone would be."""
    chat, path = Chat(), tmp_path / "chat"
    path.mkdir()
    rows = loaded([row for number in range(3) for row in chat.turn(f"t{number}")])
    for at, with_time in enumerate(pasted):
        row = chat.row(f"pasted-{at}", "user", "disk full")
        if with_time:
            row["content"] = f"{time_shown(row['timestamp'] - 3600)} disk full"
        for _load in range(2):
            with opened(path) as engine:
                engine.ingest(deepcopy(show([*rows, row])))
                said = [text for text in texts(stored(engine)) if "disk full" in text]
        assert len(said) == at + 1 and said[at].endswith(row["content"]), said


@pytest.mark.parametrize("show", [stamped, list], ids=["times on", "no times"])
@pytest.mark.parametrize("pasted", [False, True], ids=["the same words", "behind a pasted time"])
def test_a_question_sent_again_after_a_compaction_is_a_new_row(tmp_path, summaries, show, pasted):
    """The question the compaction handed over last was taken back and sent again. What LCM noted is about the old one."""
    chat, path = Chat(), tmp_path / "chat"
    path.mkdir()
    _state_db(path, [("S", None, None)])
    rows = loaded([row for number in range(9) for row in chat.turn(f"t{number}")] + [chat.row("asked", "user", "disk full")])
    with opened(path) as engine:
        engine.ingest(deepcopy(show(rows)))
        rows = engine.compress(deepcopy(show(rows)), current_tokens=40_000, force=True)
        assert engine._last_compression_status == "compacted", engine._last_compression_noop_reason
    again = chat.row("again", "user", "disk full")
    if pasted:
        again["content"] = f"{time_shown(again['timestamp'] - 3600)} disk full"
    assert rows[-1]["content"].endswith("disk full")
    for new in (True, False):
        added = texts(started(path, [*rows[:-1], *show([again])]))
        assert [text.endswith(again["content"]) for text in added] == [True] * new, added


@pytest.mark.parametrize("first, then", [("", SHOWN), (SHOWN, "")], ids=["then behind a time", "then without one"])
def test_two_rows_of_one_second_that_differ_by_the_time_stay_two(tmp_path, first, then):
    """The person sent the very words the host would show. Both are in the list, so neither is a form of the other."""
    _state_db(tmp_path, [("S", None, None)])
    rows = [asked(first + "hi", "A"), OK]
    started(tmp_path, rows)
    rows += [asked(then + "hi", "B"), OK]
    with opened(tmp_path) as engine:
        assert read_by(engine, rows) is rows
        # The order says which one is stored, not the text. The other way round, this is the list of a chat in which the same
        # words were sent twice in one second: the stored row, which the host shows the other way by now, then the new one.
        # By the text the new one would be the stored one, and the answers would be stored again at every load
        # (test_messages_of_one_second_with_the_same_words_are_stored_once_each_and_in_order).
        assert [row["content"] for row in read_by(engine, rows[::-1])] == ["ok", first + "hi", "ok", first + "hi"]
    assert texts(started(tmp_path, rows)) == [then + "hi"]
    assert started(tmp_path, rows) == []


def test_only_the_row_of_a_person_has_a_send_time(tmp_path):
    started(tmp_path, [asked("hi", "A"), {**OK, "timestamp": AT}])
    rows = [{**asked(SHOWN + "hi"), "role": role} for role in ("assistant", "tool", "system")]
    with opened(tmp_path) as engine:
        assert read_by(engine, rows) is rows and read_by(engine, rows := [asked(SHOWN + "ok")]) is rows


@pytest.mark.parametrize("case", ["other words", "a clock it was linked with", "in the chat this one came from", "once more"])
def test_a_row_that_is_not_the_stored_one_is_stored_as_it_is_shown(tmp_path, case):
    """The time is the only thing that may differ. LCM takes other rows for one another, but not to drop a time."""
    _state_db(tmp_path, [("S", None, "compression"), ("C", "S", None)])
    started(tmp_path, [asked("hi", "A"), OK])
    row, session = asked(SHOWN + "hi", "B"), "S"
    rows, new = [row, OK], [row["content"]]
    if case == "other words":
        row["content"] = new[0] = SHOWN + "[Note: model was just switched from X to Y]\nhi"
    elif case == "a clock it was linked with":
        with opened(tmp_path) as engine:
            engine._store.add_message_relations([[(stored(engine)[0][-1], "alt_stamp", None, None, AT + 0.25)]])
        row["timestamp"] = AT + 0.25
    elif case == "in the chat this one came from":
        session = "C"
    else:
        rows += [{**row, "message_uid": "C"}, OK]
    assert texts(started(tmp_path, rows, session=session)) == new


@pytest.mark.parametrize("way", [way for way in WAYS_IN if way != "session end"])
def test_a_list_does_not_go_into_the_chat_that_was_bound_meanwhile(tmp_path, summaries, way):
    """The list is of the chat that was bound when it was read. An end is safe from this: the host's lifecycle lock is held."""
    chat = Chat()
    rows = loaded([row for number in range(9) for row in chat.turn(f"t{number}")])
    started(tmp_path, rows)
    with opened(tmp_path) as engine:
        find = engine._store.find_user_texts_at

        def rebound(*args, **kwargs):
            found = find(*args, **kwargs)
            engine.on_session_start("T", platform="telegram", context_length=48_000, conversation_id="other")
            return found

        engine._store.find_user_texts_at = rebound
        sent = stamped(rows)
        out = WAYS_IN[way](engine, sent)
        assert way != "compress" or out is sent
        assert way != "tool call" or "another session" in json.loads(out)["error"]  # not the answer for the other chat
        assert engine.current_session_id == "T" and stored(engine) == [] == engine._dag.get_session_nodes("T")


@pytest.mark.parametrize("way, used_by", [("ingest", "_ingest_messages"), ("tool call", "_ingest_messages"), ("compress", "_compress_owned")])
def test_no_step_of_the_reading_puts_the_list_into_another_chat(tmp_path, monkeypatch, way, used_by):
    """The other chat is bound at each call in turn, until the list is used. Only the look at the bound chat comes before."""
    reading, noting = (getattr(reconcile.ReconcileMixin, name).__code__ for name in ("_with_send_times_as_stored", "_list_binding"))
    using = getattr(LCMEngine, used_by).__code__
    rows = [asked("hi", "A"), OK, asked(SHOWN + "bye", "B"), OK]
    started(tmp_path, rows)
    with opened(tmp_path) as engine:
        def bind(session, conversation):
            engine.on_session_start(session, platform="telegram", context_length=48_000, conversation_id=conversation)

        def switch(frame, event, _arg):
            nonlocal left
            if event == "call" and frame.f_code is using:
                sys.setprofile(None)
            elif event == "call" and first and frame.f_code is first[0]:
                first.pop(0)
            elif len(first) < 2 and event in ("call", "c_call"):
                left -= 1
                if left < 0:
                    sys.setprofile(None)
                    bind("T", "other")

        for step in count():
            bind("S", "conv")
            monkeypatch.setattr(message_content, "_host_time", None, raising=False)
            first, left, sent = [reading, noting], step, [asked(SHOWN + "hi", "A"), OK, asked("bye", "B"), OK]
            sys.setprofile(switch)
            try:
                WAYS_IN[way](engine, sent)
            finally:
                sys.setprofile(None)
            if engine.current_session_id == "S":
                break
            assert stored(engine) == [], step
        assert step > 50 and texts(stored(engine)) == ["hi", SHOWN + "bye"]


def test_a_row_that_another_thread_takes_back_was_never_there(tmp_path):
    """Both threads write through one connection, so a row can be seen before it is certain."""
    with opened(tmp_path) as engine:
        looked, find = threading.Event(), engine._store.find_user_texts_at

        def seen(*args, **kwargs):
            looked.set()
            return find(*args, **kwargs)

        engine._store.find_user_texts_at = seen
        other = threading.Thread(target=engine.ingest, args=([asked(SHOWN + "hi", "B"), OK],))
        with pytest.raises(ValueError), engine._store.ingest_atomic():
            engine._store.append("S", asked("hi", "A"), conversation_id="conv")
            other.start()
            looked.wait(1)
            raise ValueError("the writer gives up")
        other.join(10)
        assert not other.is_alive() and texts(stored(engine)) == [SHOWN + "hi"]


@pytest.mark.parametrize("said", [None, "yes"], ids=["other words each time", "the same word each time"])
def test_the_host_gets_its_own_rows_back(tmp_path, summaries, said):
    """LCM reads a row as it stored it, without the time. What it hands back is the host's row, with the time. Here no
    row has an id and all have one clock, so only the text says which is which."""
    chat = Chat()
    rows = [{**{k: v for k, v in row.items() if k != "message_uid"}, **({"timestamp": AT} if row["role"] == "user" else {})}
            for row in loaded([row for number in range(9) for row in chat.turn(f"t{number}", texts=(said, None, None))])]
    started(tmp_path, rows)
    sent = stamped(rows)
    with opened(tmp_path) as engine:
        out = engine.compress(deepcopy(sent), current_tokens=40_000, force=True)
        assert engine._last_compression_status == "compacted", engine._last_compression_noop_reason
    kept = [row for row in out if row["role"] == "user" and "Summary (d" not in row["content"]]
    assert kept and all(row in sent for row in kept) and len(out) < len(sent)


STEER = f"{STEER_OPEN}\nhi\n\nstop now\n[/OUT-OF-BAND USER MESSAGE]"


@pytest.mark.parametrize("api", ["{}", "{}\n\n<context>", "[a line in front] {}\n\n<context>", STEER.replace("{", "{{") + "\n\n{}\n\n<context>"],
                         ids=["the text alone", "context behind it", "a line in front", "a steer in front"])
def test_what_the_host_adds_to_the_text_stays_with_it(tmp_path, api):
    """``api_content``: the text with context for the model behind it. LCM finds the context by the text in front."""
    started(tmp_path, [asked(SHOWN + "hi", "A"), OK])
    shown = [{**asked("hi", "A"), "api_content": api.format("hi")}, OK]
    with opened(tmp_path) as engine:
        rows = read_by(engine, shown)
        assert rows[0]["api_content"] == api.format(SHOWN + "hi")
        assert engine._way_back(shown, rows)(deepcopy(rows)) == shown


@pytest.mark.parametrize("first", ["the end", "the start"])
@pytest.mark.parametrize("before, after", [(stamped, stamped), (stamped, list), (list, list)],
                         ids=["times on", "times turned off", "no times"])
def test_a_compaction_is_taken_over_without_waiting_for_a_writer(tmp_path, summaries, before, after, first):
    """The host ends the chat with the list it gave to compress(). LCM knows it by its note, and needs no store for that."""
    chat = Chat()
    rows = loaded([row for number in range(9) for row in chat.turn(f"t{number}")])
    started(tmp_path, before(rows[:4]))
    rows = after(rows)
    with opened(tmp_path) as engine:
        engine.compress(deepcopy(rows), current_tokens=40_000, force=True)
        assert engine._last_compression_status == "compacted" and engine._compress_commit_proof
        if first == "the start":
            engine.on_session_start("S", boundary_reason="compression", old_session_id="S", platform="telegram",
                                    context_length=48_000, conversation_id="conv")
        end = threading.Thread(target=engine.on_session_end, args=("S", rows))
        with engine._store.ingest_atomic():
            end.start()
            end.join(5)
            assert not end.is_alive()


@pytest.mark.parametrize("contexts", [("<context>", "<context>"), ("<context>", "<another>")], ids=["the same", "each its own"])
def test_the_host_gets_what_it_added_for_the_model_back(tmp_path, summaries, contexts):
    """The last two questions are the same, of one second and without an id. Only what was added can tell them apart."""
    chat = Chat()
    rows = loaded([row for number in range(9) for row in chat.turn(f"t{number}")])
    for row in rows[-8::4]:
        row.update(content="hi", timestamp=AT, message_uid=None)
    started(tmp_path, rows[:-8] + stamped(rows[-8:]))
    for row, context in zip(rows[-8::4], contexts):
        row["api_content"] = f"{SHOWN}hi\n\n{context}"
    with opened(tmp_path) as engine:
        out = engine.compress(deepcopy(rows), current_tokens=40_000, force=True)
    assert [(row["content"], row.get("api_content")) for row in out if row["role"] == "user"][-1] == ("hi", rows[-4]["api_content"])


def test_the_lookup_is_a_part_of_the_time_that_a_compaction_has(tmp_path, summaries, monkeypatch):
    chat = Chat()
    rows = loaded([row for number in range(9) for row in chat.turn(f"t{number}")])
    with opened(tmp_path, foreground_hard_seconds=25) as engine:
        find, late = engine._store.find_user_texts_at, [0]
        now = time.monotonic
        monkeypatch.setattr(time, "monotonic", lambda: now() + late[0])
        engine._store.find_user_texts_at = lambda *args, **kwargs: late.__setitem__(0, 26) or find(*args, **kwargs)
        engine.compress(rows, current_tokens=40_000, force=True)
    assert late == [26] and summaries == []


def test_equal_rows_that_are_shown_in_two_ways_get_each_its_own_text():
    """Of equal rows the last ones are left after a compaction. A clock and a text may be anything the host can hold, also
    something that cannot be compared."""
    def refuse(self, other):
        raise RuntimeError("not to be compared")

    clock, text = (type(kind.__name__, (kind,), {"__eq__": refuse, "__ne__": refuse, "__hash__": kind.__hash__})
                   for kind in (float, str))
    messages = [asked(SHOWN + "yes"), asked("yes"), asked(SHOWN + "no", at=clock(AT)), asked("maybe", at="soon"),
                asked(text("odd")), OK]
    rows = [asked("yes"), asked("yes"), asked("no", at=clock(AT)), *messages[3:]]

    as_shown = reconcile.ReconcileMixin._way_back(messages, rows)

    def back(*result):
        return [str.__str__(row["content"]) for row in as_shown(result)]

    assert back(*rows) == [SHOWN + "yes", "yes", SHOWN + "no", "maybe", "odd", "ok"]
    assert back(asked("yes"), asked("no"), asked("no", at=AT + 1), asked(text("odd"))) == ["yes", SHOWN + "no", "no", "odd"]


def test_a_row_goes_back_with_what_the_host_added_to_that_row():
    """Of two equal rows either one can be left. The context behind the text says which one it is, and so how it was shown."""
    messages = [{**asked("hi"), "api_content": "hi\n\n<one>"}, {**asked(SHOWN + "hi"), "api_content": f"{SHOWN}hi\n\n<another>"}]
    rows = [reconcile._with_text(messages[0], "hi", SHOWN + "hi"), messages[1]]
    as_shown = reconcile.ReconcileMixin._way_back(messages, rows)
    assert [as_shown([row]) for row in rows] == [[row] for row in messages] and as_shown(rows) == messages


def test_a_list_is_sized_as_the_host_shows_it(tmp_path, summaries):
    """The times are a third of this one. Read without them it is under the threshold, and with them it does not fit."""
    rows = [row for n in range(250) for row in (asked(f"hi{n}", str(n), AT + n), {**OK, "content": f"ok{n}"})]
    sent = stamped(rows)
    engine = LCMEngine(config=LCMConfig(database_path=str(tmp_path / "lcm.db"), embeddings_enabled=False,
                                        temporal_rollups_enabled=False), hermes_home=str(tmp_path))
    engine.on_session_start("S", platform="telegram", context_length=4096, conversation_id="conv")
    try:
        engine.ingest(deepcopy(rows))
        assert count_messages_tokens(rows) < engine.threshold_tokens < 4096 < count_messages_tokens(sent)
        assert engine.should_compress_preflight(deepcopy(sent))
        assert count_messages_tokens(engine.compress(deepcopy(sent))) < engine.threshold_tokens
    finally:
        engine.shutdown()


@pytest.mark.parametrize("host", [lambda rows: 100 * len(rows), lambda rows: None], ids=["the host's estimate", "our own count"])
def test_the_times_are_sized_as_the_rows_are(tmp_path, monkeypatch, host):
    """A host can find a row as large with the time as without it. What we count is not mixed into that."""
    monkeypatch.setattr(survival_fit, "_host_estimate", host)
    shown, rows = [asked(SHOWN + "hi"), OK, asked("hi")], [asked("hi"), OK, asked("hi")]  # only one of two equal ones has it
    with opened(tmp_path) as engine:
        size, odd = engine._survival_measure(shown), engine._survival_measure([asked("hi", at=10**400)])
        engine._foreground_budget = engine._new_foreground_budget()
        engine._foreground_budget.as_shown = engine._way_back(shown, rows)
        assert engine._survival_measure(rows) == size and engine._survival_host_overhead(rows, 600) == 600 - size
        assert engine._survival_measure([asked("hi", at=10**400)]) == odd  # not the same row, and no clock at all
        engine._foreground_budget = None


@pytest.mark.parametrize("load, window, last", [(0, 4096, "again"), (2048, 4096, "again"), (0, 2048, "this matters. " * 240)],
                         ids=["the host counts too little", "the host adds half a window", "a long question"])
def test_the_times_have_their_room_in_the_list_that_goes_back(tmp_path, summaries, monkeypatch, load, window, last):
    """Besides what the host adds to every list, and they are not taken for a part of that. Only the times of the rows that
    go back count: the last question is in the list as a whole when it fits."""
    def estimate(rows):
        return sum(len(str(row["content"])) // 4 + 8 for row in rows)

    monkeypatch.setattr(survival_fit, "_host_estimate", estimate)
    rows = [row for n in range(150) for row in (asked(f"x{n:>9}", str(n), AT + n), {**OK, "content": f"ok{n}"})]
    engine = LCMEngine(config=LCMConfig(database_path=str(tmp_path / "lcm.db"), embeddings_enabled=False,
                                        temporal_rollups_enabled=False), hermes_home=str(tmp_path))
    engine.on_session_start("S", platform="telegram", context_length=window, conversation_id="conv")
    try:
        engine.ingest(deepcopy(rows))
        sent = stamped([*rows, asked(last, "Z", AT + 150)])
        fits = int(window * 0.85)
        assert fits < estimate(sent)
        out = engine.compress(sent, current_tokens=estimate(sent) + load if load else estimate(rows))
        assert estimate(out) + load <= fits and engine._survival_overhead_observation[1] == load
        assert out[-1]["content"] == sent[-1]["content"]
    finally:
        engine.shutdown()


def test_the_report_of_a_pass_counts_the_times(tmp_path, summaries):
    """How large the next request will be, for ``lcm_status`` and the doctor: that is the list with the times."""
    rows = [row for n in range(150) for row in (asked(f"x{n:>9}", str(n), AT + n), {**OK, "content": f"ok{n}"})]
    sent = stamped(rows)
    with opened(tmp_path, threshold_full_sweep_enabled=True, depth_target_ratio=0.01) as engine:
        engine.ingest(deepcopy(rows))
        engine.threshold_tokens = 1_000
        out = engine.compress(sent, current_tokens=count_messages_tokens(sent))
        report = engine.get_status()["threshold_full_sweep"]
        assert out[-2]["content"] == sent[-2]["content"]
        assert report["whole_prompt_tokens_after"] == engine._survival_measure(out) + report["fixed_load_tokens"]


@pytest.mark.parametrize("id_mode", ["shadow", "on"], indirect=True)  # the id proves which row is out of its place
def test_a_pass_that_is_too_large_only_with_the_times_counts_as_stuck(tmp_path, summaries, lines, monkeypatch):
    """``zero_leaf_streak`` in ``lcm_status`` and the doctor: passes over the limit that wanted a summary and stored none. A
    host that gives no size of its own gets the size of the list with the times."""
    monkeypatch.setattr(LCMEngine, "_retained_escape_enabled", False)
    engine, view = stuck._reorder(tmp_path, False)
    try:
        view, _trace = stuck._passes(engine, view, 1, lines)  # the row that is out of its place stops the passes after this one
        sent = [stamped([row])[0] if row.get("timestamp") else row for row in view]
        engine.threshold_tokens = count_messages_tokens(sent) - 1
        assert count_messages_tokens(view) < engine.threshold_tokens
        for passes in (1, 2):
            engine.compress(deepcopy(sent))
            engine._clear_persisted_no_progress_hold()
            engine._no_progress_hold = None
            assert stuck._streak(engine) == passes
    finally:
        engine.shutdown()


@pytest.mark.parametrize("block", [False, True], ids=["a question", "LCM's own block"])
def test_a_pass_that_changes_nothing_returns_the_list_of_the_host(tmp_path, summaries, block):
    """Hermes starts a new part of the chat when the list it gets back is another one."""
    chat, path = Chat(), tmp_path / "chat"
    rows = lived_alone(path, chat) if block else [asked("hi", "A"), OK]
    if not block:
        path.mkdir()
        started(path, rows)
    sent = stamped(loaded(rows))
    was = deepcopy(sent)
    with opened(path) as engine:
        assert engine.compress(sent, current_tokens=20) is sent
        assert engine._last_compression_status == "noop"
    assert sent == was and sent[0]["content"].startswith("[Mon ")


def test_a_chat_that_lcm_leaves_alone_gets_its_rows_back_as_they_are(tmp_path, summaries):
    """A helper of the host in this process reads the chat too, and LCM manages nothing for it."""
    chat = Chat()
    rows = loaded(chat.turn("t"))
    started(tmp_path, rows)
    with opened(tmp_path) as engine:
        engine.ingest(deepcopy(rows))
        engine._mark_thread_context_stateless("helper")
        try:
            assert engine.compress(sent := stamped(rows), current_tokens=20) == sent
        finally:
            engine._clear_thread_context_stateless()


@pytest.mark.parametrize("broken", ["the store", "the host"])
def test_rows_that_cannot_be_looked_up_stay_as_they_are_shown(tmp_path, monkeypatch, broken):
    def fails(*_args, **_named):
        raise sqlite3.OperationalError("locked")

    chat = Chat()
    rows = chat.turn("t")
    started(tmp_path, rows)
    with opened(tmp_path) as engine:
        assert read_by(engine, sent := stamped(rows))[0]["content"] == rows[0]["content"]
        if broken == "the store":
            monkeypatch.setattr(engine._store, "find_user_texts_at", fails)
        else:
            monkeypatch.setattr(message_content, "_host_time", (fails, fails))
        assert read_by(engine, sent) is sent


@pytest.mark.parametrize("pasted", ["{}", "look: [Externalized LCM ingest payload: from the logs; ref={ref}]"], ids=["as it is", "made up"])
def test_a_pointer_that_a_person_pasted_is_only_a_text(tmp_path, monkeypatch, pasted):
    """LCM's pointers to its files are in the chat, so a person can send one. What the file holds is not what they said."""
    chat, said, opened_files = Chat(), "check the logs " * 99, []
    with opened(tmp_path, session="T", large_output_externalization_enabled=True, large_output_externalization_threshold_chars=1_000) as engine:
        engine.ingest([chat.row("q", "user"), chat.call("c", "call-1"), {**chat.result("r", "call-1"), "content": SHOWN + said}])
        [pointer] = [text for role, text, *_ in stored(engine) if role == "tool"]
    assert pointer.startswith("[Externalized tool output: ")
    started(tmp_path, [asked(pasted.format(pointer, ref=pointer.split("ref=")[1].rstrip("]")), "A"), OK])
    monkeypatch.setattr(reconcile, "load_externalized_payload", lambda ref, **_: opened_files.append(ref))
    with opened(tmp_path) as engine:
        assert read_by(engine, rows := [asked(said, "B"), OK]) is rows
    assert opened_files == []


@pytest.mark.parametrize("blank", ["", " "], ids=["no blank", "a blank before it"])
@pytest.mark.parametrize("chars", [0, 5])
def test_a_pointer_to_no_file_is_only_a_text(tmp_path, chars, blank):
    """The words around it are not the whole text either."""
    pointer = f"[Externalized LCM ingest payload: kind=ingest_payload; field=content; chars={chars}; bytes={chars}; ref=none.json]"
    started(tmp_path, [asked(f"{SHOWN}hi{blank}{pointer}", "A"), OK, asked(f"yes{blank}{pointer}", "B"), OK])
    with opened(tmp_path) as engine:
        assert read_by(engine, rows := [asked("hi" + "-" * chars, "C"), OK, asked("hi", "D"), OK, asked(f"{SHOWN}yes", "E"), OK]) is rows


def test_the_file_of_a_long_text_is_read_once(tmp_path, monkeypatch):
    """Three of one second and of one length, so each could be any of them."""
    long = [asked(f"look: data:image/png;base64,{name * 9_000} ok?", name) for name in ("QUJD", "RUZH", "SUpL")]
    started(tmp_path, [message for row in stamped(long) for message in (row, OK)])
    load, read = reconcile.load_externalized_payload, []
    monkeypatch.setattr(reconcile, "load_externalized_payload", lambda ref, **kwargs: read.append(ref) or load(ref, **kwargs))
    with opened(tmp_path) as engine:
        assert [row["content"][:len(SHOWN)] for row in read_by(engine, long[::-1])] == [SHOWN] * 3
    assert len(read) == len(set(read)) == 3


@pytest.mark.parametrize("show", [stamped, list], ids=["times on", "no times"])
def test_a_pasted_pointer_does_not_take_the_row_of_the_long_text(tmp_path, show):
    """Both are of one second. The row of the long text is its own, whatever stands before it in the list."""
    long = asked("amber lilac ochre " * 17_000, "A")
    [pointer] = texts(started(tmp_path, show([long, OK])))
    rows = show([asked(pointer, "B"), OK, long, OK])
    with opened(tmp_path) as engine:
        assert read_by(engine, rows) is rows


def test_the_companion_of_a_steer_is_stored_once(tmp_path, summaries):
    """What a gateway adds beside a row is noted with the row as compress() read it, and the end brings it once more."""
    block = f"{STEER_OPEN}\nstop now\n[/OUT-OF-BAND USER MESSAGE]"
    chat = Chat()
    rows = [row for number in range(9) for row in chat.turn(f"t{number}")]
    rows[-4].update(display_kind="steer", api_content=block)
    before = [{key: value for key, value in row.items() if key != "api_content"} for row in loaded(rows)]
    started(tmp_path, before[:-4] + stamped(before[-4:]))
    with opened(tmp_path) as engine:
        engine.compress(deepcopy(rows), current_tokens=40_000, force=True)
        assert engine._last_compression_status == "compacted" and engine._compress_commit_proof["input_read"]
        engine.on_session_end("S", deepcopy(rows))
        assert [row["content"] for row in engine._store.get_session_messages("lcm-sidecar:S")] == [block]


def test_a_pointer_to_a_tools_file_that_was_made_to_look_like_ours_is_only_a_text(tmp_path):
    chat, said = Chat(), "check the logs " * 99
    rows = [chat.row("q", "user"), chat.call("c", "call-1"), {**chat.result("r", "call-1"), "content": SHOWN + said}]
    with opened(tmp_path, large_output_externalization_enabled=True, large_output_externalization_threshold_chars=1_000) as engine:
        engine.ingest(deepcopy(rows))
        [pointer] = [text for role, text, *_ in stored(engine) if role == "tool"]
        edited = re.sub(r"tool output: .*?; chars", "payload: kind=raw_payload; role=user; chars", pointer)
        engine.ingest([*deepcopy(rows), OK, asked(edited, "A"), OK])
        assert edited != pointer and edited in texts(stored(engine))
        assert read_by(engine, rows := [asked(said, "B"), OK]) is rows


def image(size):
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "QUJD" * size}}


@pytest.mark.parametrize("picture, kept_as", [
    ([{"type": "text", "text": "look"}, image(9)], '[{"'), ([{"type": "text", "text": "look"}, image(90_000)], "[Externalized payload: "),
    (["look", image(9)], '["look", {'), ([None, image(9)], "[null, {"), (image(9), '{"'), ([], "[]"),
], ids=["as JSON", "in a file", "a bare text first", "nothing first", "the part alone", "no part"])
def test_a_picture_has_its_stored_row(tmp_path, picture, kept_as):
    """A clock can be a whole second. A text of the same one is known, but not by the row of the picture."""
    rows = [asked(picture, "A"), OK, asked("what is it?", "B"), OK, asked("[{the lamp?}]", "C"), OK]
    kept, *_others = texts(started(tmp_path, rows))
    assert kept.startswith(kept_as)
    with opened(tmp_path) as engine:
        read = read_by(engine, [*rows[:2], asked(SHOWN + kept, "D"), OK, *stamped(rows[2:])])
        assert texts([(row["role"], row["content"]) for row in read]) == [picture, SHOWN + kept, "what is it?", "[{the lamp?}]"]


def test_a_pointer_to_a_question_of_another_chat_is_only_a_text(tmp_path):
    said = "amber lilac ochre " * 17_000
    [pointer] = texts(started(tmp_path, [asked(SHOWN + said, "A"), OK], session="T"))
    assert pointer.startswith("[Externalized payload: kind=raw_payload; role=user;")
    started(tmp_path, [asked(pointer, "B"), OK])
    with opened(tmp_path) as engine:
        assert read_by(engine, rows := [asked(said, "C"), OK]) is rows


@pytest.mark.parametrize("anchor, goes_by", [("1", "(conversation_id=? AND observed_at=?)"), ("0", "(session_id=?)")])
def test_the_lookup_never_reads_the_whole_store(tmp_path, monkeypatch, anchor, goes_by):
    """The index for the clock is made for the identity anchor, on its first use. The lookup only uses what is there."""
    monkeypatch.setenv("LCM_IDENTITY_ANCHOR", anchor)
    seen = []
    with opened(tmp_path) as engine:
        engine.ingest([asked("hi", "A"), OK])
        engine._store._conn.execute("ANALYZE")
        engine._store._conn.set_trace_callback(seen.append)
        assert read_by(engine, [asked(SHOWN + "hi", "A")])[0]["content"] == "hi"
        engine._store._conn.set_trace_callback(None)
        [query] = seen
        plan = [row[3] for row in engine._store._conn.execute(f"EXPLAIN QUERY PLAN {query}")]
        made = engine._store._conn.execute("SELECT COUNT(*) FROM sqlite_master WHERE name = 'message_relations'").fetchone()[0]
    assert goes_by in plan[0] and made == int(anchor), plan


@pytest.mark.parametrize("asked_in_all, queries", [(1, 1), (60, 1), (501, 2)])
def test_a_list_is_read_with_one_query_for_500_rows(tmp_path, asked_in_all, queries):
    chat, seen = Chat(), []
    rows = [chat.row(f"row-{number}", "user", f"question {number}") for number in range(asked_in_all)]
    with opened(tmp_path) as engine:
        engine.ingest(deepcopy(rows))
        engine._store._conn.set_trace_callback(seen.append)
        read = read_by(engine, stamped(rows))
        engine._store._conn.set_trace_callback(None)
    assert [row["content"] for row in read] == [row["content"] for row in rows]
    assert len(seen) == queries, seen


def test_a_row_that_is_stored_as_it_is_shown_is_not_looked_into(tmp_path, monkeypatch):
    """That is every turn of most chats. A host without send times is asked for its functions once and is left alone."""
    rows = [asked("hi", "A"), OK, asked("bye", "B", AT + 1)]
    started(tmp_path, rows)
    monkeypatch.setattr(message_content, "_host_time", (None, None))  # to call one of them is an error
    with opened(tmp_path) as engine:
        failed = []
        monkeypatch.setattr(reconcile.logger, "debug", lambda *line: failed.append(line))
        assert read_by(engine, rows) is rows and failed == []
        monkeypatch.setattr(message_content, "_host_time", None)
        monkeypatch.setitem(sys.modules, "gateway.message_timestamps", None)  # an ImportError
        monkeypatch.setattr(engine._store, "find_user_texts_at", None)
        assert read_by(engine, sent := stamped(rows)) is sent and failed == [] and message_content._host_time == ()
        monkeypatch.setitem(sys.modules, "hermes_time", None)
        assert read_by(engine, sent) is sent


@pytest.mark.parametrize("made_before", [True, False], ids=["index there", "no index yet"])
def test_the_first_lookup_of_a_process_goes_by_the_clock_when_the_index_is_there(tmp_path, made_before):
    """An index made by an earlier process is used at once, not only after this process has made sure of the schema."""
    first = MessageStore(tmp_path / "lcm.db")
    if made_before:
        first._ensure_identity_anchor_schema()
    first.close()
    store, statements = MessageStore(tmp_path / "lcm.db"), []
    store._conn.set_trace_callback(statements.append)
    assert store.find_user_texts_at("conversation", "session", [1.0]) == {}
    looked = [sql for sql in statements if "INDEXED BY" in sql]
    store.close()
    assert len(looked) == 1
    assert ("idx_msg_conversation_observed" if made_before else "idx_msg_session") in looked[0]
