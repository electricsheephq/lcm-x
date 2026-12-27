"""#1286: a compaction that is held back shortens the list and joins the first kept message to our summary. The engine that
comes next does not know that list, and the look before the write passed the joined row over: our summary was stored as
something the person said.

It is known now when everything behind the summary is a message that is stored already. A message whose text the store
does not hold under its own id must never stay out: those tests come first."""
import json
import re
import sys
import time
from copy import deepcopy
from types import SimpleNamespace

import pytest

from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.reconcile import _PRESERVED_OBJECTIVE_CONTEXT_PREFIX as TASK
from hermes_lcm.tokens import count_messages_tokens
from tests.test_host_time_prefix_summary import hermes as hermes, stamped  # noqa: F401 (fixture)
from tests.test_host_uid_shadow import _state_db
from tests.test_issue_1674_known_ids import (  # noqa: F401 (fixtures)
    Chat, default_mode, keys, lived, loaded, opened, started, stored, summaries)
from tests.test_issue_581_582_store_complete_survival import _covered

pytestmark = pytest.mark.issue(1286)


@pytest.fixture(autouse=True, params=["shadow", "on"])
def mode(request, default_mode, monkeypatch):  # noqa: F811
    """Without the setting, and with ids that decide."""
    if request.param == "on":
        monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "on")
    return request.param


def joined(block, *messages, **more):
    """``messages`` behind our summary in one row, as ``_emit_summary_carrier`` and Hermes write it."""
    return {**deepcopy(block), "content": "\n\n".join([block["content"], *(row["content"] for row in messages)]),
            "_absorbed_message_uids": [row["message_uid"] for row in messages], **more}


@pytest.fixture
def cut(tmp_path, summaries):  # noqa: F811
    """A stored chat whose list was cut: our summary, the question of a later turn, and what follows it."""
    chat = Chat()
    lived(tmp_path / "home", chat)
    chat.rows = chat.rows[:-2]  # without the turn that broke off at a call
    at = next(i for i, row in enumerate(chat.rows) if row["message_uid"] == "t6-question")
    chat.path, chat.block, chat.question, chat.rest = tmp_path / "home", chat.rows[0], chat.rows[at], chat.rows[at + 1:]
    assert chat.block["content"].startswith("[Recent Summary (d0, node 1)]")
    return chat


def start(chat, head, **config):
    """An engine that knows nothing of the cut gets the list and a new turn; the texts that it stored before that turn."""
    turn = chat.turn("new")
    got = [row[:3] for row in started(chat.path, [head, *loaded(chat.rest), *turn], **config)]
    assert got[-len(turn):] == keys(turn)
    return got[:-len(turn)]


# ---- what must be stored

@pytest.mark.parametrize("change", [
    lambda text: text + " and a word more", lambda text: text + " ", lambda text: text + "\n", lambda text: " " + text,
    lambda text: text[:-1], lambda text: text.replace("amber", "Amber", 1), lambda text: text + "\n\nand a line more",
    lambda text: "a line before\n\n" + text, lambda text: text + "\n\n" + text, lambda text: text + "\n\n",
    lambda text: text + "\n\n---\n\n"], ids=range(11))
def test_a_changed_message_is_stored(cut, change):
    changed = {**cut.question, "content": change(cut.question["content"])}
    head = joined(cut.block, changed)
    assert start(cut, head) == keys([head])


@pytest.mark.parametrize("order", ["known-new", "new-known"])
def test_a_new_message_beside_a_known_one_is_stored(cut, order):
    new = cut.row("just-now", "user", "ok")
    head = joined(cut.block, *((cut.question, new) if order == "known-new" else (new, cut.question)))
    assert start(cut, head) == keys([head])


@pytest.mark.parametrize("behind_the_first", [False, True])
def test_the_same_words_said_again_are_stored(cut, behind_the_first):
    """The text is in the store, but under the id of the first time."""
    again = cut.row("said-again", "user", cut.question["content"])
    head = joined(cut.block, *([cut.question] if behind_the_first else []), again)
    assert start(cut, head) == keys([head])


@pytest.mark.parametrize("ids", [None, [], ["unknown"], [""], [7], "t6-question", ["t6-answer"], ["t6-result"], ["t5-question"],
                                 ["t6-question", "unknown"], ["t6-question", "t6-question"], ["t6-question", "t5-question"]], ids=str)
def test_without_the_message_s_own_id_it_is_stored(cut, ids):
    head = {**joined(cut.block, cut.question), "_absorbed_message_uids": ids}
    assert start(cut, head) == keys([head])


@pytest.mark.parametrize("which", ["answer", "result"])
def test_words_that_are_not_the_person_s_prove_nothing(cut, which):
    """Our row is the person's: the same words of the agent or of a tool are another message."""
    head = joined(cut.block, next(row for row in cut.rest if row["message_uid"] == f"t6-{which}"))
    assert start(cut, head) == keys([head])


def test_a_message_of_another_chat_in_the_store_proves_nothing(cut):
    _state_db(cut.path, [("other", None, None)])
    foreign = cut.row("foreign", "user", "words from another chat")
    started(cut.path, [foreign], session="other")
    head = joined(cut.block, foreign)
    assert start(cut, head) == keys([head])


@pytest.mark.parametrize("conversation", ["conv", "moved-here"])
def test_a_message_of_the_conversation_before_is_stored(cut, conversation):
    """Hermes can move a session to another conversation. The compactions there never read what was stored before, so a message
    that only the old one holds would be in no summary. In its own conversation it is known."""
    head = joined(cut.block, cut.question)
    engine = LCMEngine(config=LCMConfig(database_path=str(cut.path / "lcm.db"), embeddings_enabled=False,
                                        temporal_rollups_enabled=False), hermes_home=str(cut.path))
    try:
        engine.on_session_start("S", platform="telegram", context_length=48_000, conversation_id=conversation)
        assert engine._conversation_id == conversation
        before = len(stored(engine))
        engine.ingest([deepcopy(head), *cut.turn("new")])
        kept = [row[1] for row in stored(engine)[before:]]
    finally:
        engine.shutdown()
    assert (head["content"] in kept) == (conversation == "moved-here")


@pytest.mark.parametrize("quote", ["whole", "with-words", "words-first"])
def test_a_quoted_summary_is_stored(cut, quote):
    """The person quotes our summary; the quote itself is new."""
    text = {"whole": "{}", "with-words": "{}\n\nIs this right?", "words-first": "Is this right?\n\n{}"}[quote]
    head = joined(cut.block, cut.row("quote", "user", text.format(cut.block["content"])))
    assert start(cut, head) == keys([head])


@pytest.mark.parametrize("change", ["role", "summary", "other-id"])
def test_only_our_own_untouched_summary_counts(cut, change):
    head = joined(cut.block, cut.question)
    if change == "role":
        head["role"] = "assistant"
    elif change == "summary":
        head["content"] = head["content"].replace("node 1)", "node 7)", 1)
    else:
        head["message_uid"] = "not-given-out-by-us"
    assert start(cut, head)[:1] == keys([head])


def test_a_fault_stores_it(cut, monkeypatch):
    from hermes_lcm.store import MessageStore
    real = MessageStore.get_batch

    def broken(self, ids):
        if len(ids) == 1:
            raise RuntimeError("a fault")
        return real(self, ids)

    head = joined(cut.block, cut.question)
    with opened(cut.path) as engine:
        before = len(stored(engine))
        with monkeypatch.context() as patch:
            patch.setattr(MessageStore, "get_batch", broken)
            engine.ingest([deepcopy(head), *loaded(cut.rest)])
        assert head["content"] in [row[1] for row in stored(engine)[before:]]


# ---- what is known

@pytest.mark.parametrize("time", ["none", "its-own", "later"])
def test_our_summary_with_a_stored_message_is_not_stored(cut, time):
    head = joined(cut.block, cut.question)
    head.pop("timestamp", None)
    if time != "none":
        head["timestamp"] = cut.question["timestamp"] if time == "its-own" else 1_795_000_000.0
    assert start(cut, head) == []


@pytest.mark.parametrize("front", ["summary", "task-and-summary"])
def test_a_send_time_in_front_of_our_summary(cut, hermes, front):  # noqa: F811
    """With Hermes' setting ``gateway.message_timestamps`` every row of the person starts with its time, ours too (#3774)."""
    head = joined(cut.block, cut.question) if front == "summary" else with_task(covered_question(cut), cut.block, cut.question)
    head["timestamp"] = cut.question["timestamp"]
    turn = cut.turn("new")
    shown = stamped([head, *loaded(cut.rest), *turn])
    assert shown[0]["content"].endswith(head["content"]) and shown[0]["content"] != head["content"]
    assert [row[0] for row in started(cut.path, shown)] == [row["role"] for row in turn]


def test_two_stored_messages_behind_it(cut):
    """Hermes joins the next message to our row when no answer stands between them."""
    with opened(cut.path) as engine:
        two = [cut.row("first", "user", "one more thing"), cut.row("second", "user", "and another")]
        engine.ingest([*deepcopy(cut.rows), two[0]])
        engine.ingest([*deepcopy(cut.rows), *two])
    cut.rest = []
    assert start(cut, joined(cut.block, *two)) == []


@pytest.mark.parametrize("text", ["ok", "  ok  ", "a\n\nb\n\n---\n\nc", "[Recent Summary (d0, node 1)]\nNot ours."])
def test_odd_texts_that_are_stored_under_their_id(cut, text):
    with opened(cut.path) as engine:
        odd = cut.row("odd", "user", text)
        engine.ingest([*deepcopy(cut.rows), odd])
        assert stored(engine)[-1][1] == text
    cut.rest = []
    assert start(cut, joined(cut.block, odd)) == []


@pytest.mark.parametrize("end", [" ", "\n", " \n\n\t"], ids=repr)
@pytest.mark.parametrize("next_one", [False, True], ids=["last", "one-more-behind-it"])
def test_blanks_that_hermes_cuts_off_the_end(cut, end, next_one):
    """The store holds the message as it was sent; Hermes loads the chat without the blanks at the end of each message."""
    with opened(cut.path) as engine:
        sent = [cut.row("sent", "user", f"  one more thing{end}"), cut.row("next", "user", "and another")][:1 + next_one]
        for number in range(len(sent)):
            engine.ingest([*deepcopy(cut.rows), *sent[:number + 1]])
        assert stored(engine)[-len(sent)][1] == sent[0]["content"]
    cut.rest = []
    shown = [{**row, "content": row["content"].rstrip()} for row in sent]
    assert start(cut, joined(cut.block, *shown)) == []


@pytest.mark.parametrize("shown", ["one more thing", " one more thing", "  one  more thing", "  one more thing\n\n", "  one more\nthing"])
def test_blanks_elsewhere_are_a_difference(cut, shown):
    """At the beginning, inside, or at the end of the list's text where the store has none."""
    with opened(cut.path) as engine:
        engine.ingest([*deepcopy(cut.rows), cut.row("sent", "user", "  one more thing ")])
    cut.rest = []
    head = joined(cut.block, cut.row("sent", "user", shown))
    assert start(cut, head) == keys([head])


def edited(cut, *texts, uid="edited"):
    """The host keeps the id of a message that was edited, and the store holds each text under it."""
    for text in texts:
        with opened(cut.path) as engine:
            engine.ingest([*deepcopy(cut.rows), cut.row(uid, "user", text)])
    with opened(cut.path) as engine:
        assert {text for _, text, *_ in stored(engine)} >= set(texts)
    cut.rest = []
    return cut.row(uid, "user", texts[-1])


@pytest.mark.parametrize("shown", [0, 1])
@pytest.mark.parametrize("texts", [("ok", "ok\n\nand a word more"), ("ok\n\nand a word more", "ok"), ("ok", "fine")])
def test_an_edited_message_is_stored(cut, texts, shown):
    """Two texts under one id: nothing says which of them the list means, so the row is stored as before."""
    head = joined(cut.block, {**edited(cut, *texts), "content": texts[shown]})
    assert start(cut, head) == keys([head])


@pytest.mark.parametrize("first", [("Yes\n\nPlease", "Yes"), ("Yes", "Yes\n\nPlease", "Yes")], ids=["edited", "and-back"])
@pytest.mark.parametrize("second", [("wait",), ("wait", "Please\n\nwait")], ids=["not-seen", "stored"])
def test_an_outdated_text_never_stands_for_a_new_one(cut, first, second):
    """An old text of one message and an old text of the next one can together say what the list says."""
    one, two = edited(cut, *first), edited(cut, *second, uid="second")
    head = joined(cut.block, one, {**two, "content": "Please\n\nwait"})
    assert start(cut, head) == keys([head])


def test_a_long_message_that_is_stored_in_a_file_is_stored_as_before(cut):
    """Its row holds only a reference, so nothing proves the words here."""
    with opened(cut.path) as engine:
        long = cut.row("long", "user", "many words of a pasted log " * 6000)
        engine.ingest([*deepcopy(cut.rows), long])
        assert stored(engine)[-1][1].startswith("[Externalized payload")
    cut.rest = []
    assert [row[1][:21] for row in start(cut, joined(cut.block, long))] == ["[Externalized payload"]


def test_a_long_message_that_the_list_shows_as_a_reference_is_known(cut):
    """LCM-X puts the reference into the list, too, so the joined row holds just what the store holds."""
    with opened(cut.path) as engine:
        long = cut.row("long", "user", "many words of a pasted log " * 6000)
        engine.ingest([*deepcopy(cut.rows), long])
        long["content"] = stored(engine)[-1][1]
    cut.rest = []
    assert start(cut, joined(cut.block, long)) == []


def test_long_summaries_stay_in_view(cut):
    """Above 100,000 characters our row was moved to a file as a message of the person, and the agent saw a reference
    where its summaries stood. It is known before that."""
    text = cut.block["content"]
    much = "The person and the agent looked at the garden again. " * 2_500
    with opened(cut.path) as engine:
        (summary,), = engine._dag.connection.execute("SELECT summary FROM summary_nodes WHERE node_id = 1").fetchall()
        assert text.count(summary) == 1
        with engine._dag.connection as db:
            db.execute("UPDATE summary_nodes SET summary = ? WHERE node_id = 1", (much,))
    head = joined({**cut.block, "content": text.replace(summary, much)}, cut.question)
    with opened(cut.path) as engine:
        before = len(stored(engine))
        view = engine._ingest_messages([deepcopy(head), *loaded(cut.rest)])
        assert view[0]["content"] == head["content"]
        assert stored(engine)[before:] == []


@pytest.mark.parametrize("text", ["   ", "\n"])
def test_a_message_of_spaces_never_vanishes(cut, text):
    """Known only if the store holds just these characters under its id."""
    with opened(cut.path) as engine:
        blank = cut.row("blank", "user", text)
        engine.ingest([*deepcopy(cut.rows), blank])
        held = text in [row[1] for row in stored(engine)]
    cut.rest = []
    head = joined(cut.block, blank)
    assert start(cut, head) == ([] if held else keys([head]))


def test_without_ids_it_is_stored(cut, monkeypatch):
    """``off`` reads no id."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "off")
    head = joined(cut.block, cut.question)
    assert head["content"] in [row[1] for row in start(cut, head)]


# ---- the preserved task in front of our summary

def with_task(task, block, *messages):
    """What LCM-X writes when the part it keeps holds no message of the person: a request, then the summary."""
    head = joined(block, *messages)
    return {**head, "content": f"{TASK}\n{task}\n\n---\n\n{head['content']}"}


def covered_question(chat):
    with opened(chat.path) as engine:
        return next(content for role, content, _, sid in stored(engine)
                    if role == "user" and sid <= engine._store_complete_frontier())


@pytest.mark.parametrize("behind", ["alone", "message"])
def test_a_task_that_a_summary_covers_in_front_of_our_summary(cut, behind):
    """LCM-X joins no message to such a block, Hermes does: a cut can leave it right before a message of the person."""
    head = with_task(covered_question(cut), cut.block, *([cut.question] if behind == "message" else []))
    assert start(cut, head) == []


@pytest.mark.parametrize("task", [
    lambda text: text[:-1], lambda text: text.replace("amber", "Amber", 1), lambda text: text + " ", lambda text: "\n" + text,
    lambda text: text[:40] + "...", lambda text: text + "\n\n---\n\nand a word more", lambda text: "", lambda text: f"{TASK}\n{text}"],
    ids=range(8))
def test_a_task_that_is_not_stored_like_this_is_stored(cut, task):
    head = with_task(task(covered_question(cut)), cut.block)
    assert start(cut, head) == keys([head])


@pytest.mark.parametrize("line", ["\n\nok?\n\n", "\n---ok\n", "\n\n---\n\n\n", "\n---\n"])
def test_words_between_the_task_and_our_summary_are_stored(cut, line):
    head = with_task(covered_question(cut), cut.block)
    head["content"] = head["content"].replace("\n\n---\n\n", line, 1)
    assert start(cut, head) == keys([head])


def test_a_task_that_no_summary_covers_yet_is_stored(cut, mode):
    """With ids that decide, our own id was enough for such a block before."""
    head = with_task(cut.question["content"], cut.block)
    assert start(cut, head) == ([] if mode == "on" else keys([head]))


def test_a_task_that_was_said_twice_is_stored(cut, mode):
    task = covered_question(cut)
    with opened(cut.path) as engine, engine._store.connection as db:
        other = next(sid for role, content, _, sid in stored(engine) if role == "user" and content != task)
        assert other <= engine._store_complete_frontier()
        db.execute("UPDATE messages SET content = ? WHERE store_id = ?", (task, other))
    head = with_task(task, cut.block)
    assert start(cut, head) == ([] if mode == "on" else keys([head]))


@pytest.mark.parametrize("paste", ["heading", "whole-block", "behind-ours"])
def test_a_person_who_pastes_our_heading_is_stored(cut, paste):
    task = covered_question(cut)
    said = cut.row("paste", "user", f"{TASK}\n{task}" if paste == "heading" else with_task(task, cut.block)["content"])
    head = joined(cut.block, said) if paste == "behind-ours" else said
    assert start(cut, head) == keys([head])


# ---- the chat goes on

@pytest.mark.parametrize("front", [False, True], ids=["summary", "task-and-summary"])
@pytest.mark.parametrize("starts", ["each-turn", "once"])
def test_later_compactions_pass_it_and_cover_the_message_once(cut, starts, front):
    chat, config = cut, dict(fresh_tail_count=4, leaf_chunk_tokens=200)
    head = with_task(covered_question(chat), chat.block, chat.question) if front else joined(chat.block, chat.question)
    rows, said = [head, *loaded(chat.rest)], [chat.question, *chat.rest]
    engine_of, held = None, None
    for number in range(6):
        turn = chat.turn(f"later-{number}")
        rows, said = [*rows, *turn], [*said, *turn]
        if engine_of is None:
            engine_of = opened(chat.path, **config)
            engine = engine_of.__enter__()
        out = engine.compress(deepcopy(rows), current_tokens=40_000, force=True)
        assert engine._last_compression_status == "compacted", (number, engine._last_compression_noop_reason)
        rows = [row if row.get("message_uid") else chat.row(f"head-{number}-{at}", row["role"], row["content"])
                for at, row in enumerate(out)]
        engine.on_session_start("S", boundary_reason="compression", old_session_id="S", platform="telegram",
                                context_length=48_000, conversation_id="conv")
        covered, held = _covered(engine), stored(engine)
        if starts == "each-turn":
            engine_of.__exit__(None, None, None)
            engine_of, rows = None, loaded(rows)
    if engine_of is not None:
        engine_of.__exit__(None, None, None)
    assert not [row for row in held if "Summary (d" in row[1][:40]]
    shown = "\n".join(row["content"] for row in rows)
    for text in {row["content"] for row in said if row["content"]}:
        twins = [sid for _, content, _, sid in held if content == text]
        assert len(twins) == 1 and (twins[0] in covered) + (text in shown) == 1, (text[:20], twins)
    assert len(covered) == len(set(covered)), json.dumps(covered)


# ---- both ways a chat gets there, with LCM-X's own lists and the default settings

class Hermes:
    """Hermes' part: it stores the list a compaction returns, reads it again for every message, and makes a new engine after a restart."""

    def __init__(self, folder, monkeypatch, length):
        self.folder, self.now, self.said, self.chat, self.cuts, self.away = folder, 1_790_000_000.0, [], [], 0, None
        self.text, self.ahead = "The plumber came and the boiler was looked at again. " * length, 0.0
        real = time.monotonic
        monkeypatch.setattr(time, "monotonic", lambda: real() + self.ahead)
        monkeypatch.setitem(sys.modules, "agent.auxiliary_client", SimpleNamespace(call_llm=self.model))
        self.sessions = ["S"]
        _state_db(folder, [("S", None, None)])
        self.restart()

    def model(self, messages, **_):
        if self.away:
            self.ahead += 60 if self.away == "slow" else 0
            raise TimeoutError("Request timed out.")
        nonce = re.search(r'<lcm-summary nonce="([^"]+)"', messages[0]["content"])[1]
        text = f'<lcm-summary nonce="{nonce}">\n{"The plumber was here. " * 40}\nExpand for details about: the plumber.\n</lcm-summary>'
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=text))])

    def restart(self):
        self.engine = LCMEngine(config=LCMConfig(database_path=str(self.folder / "lcm.db")), hermes_home=str(self.folder))
        self.engine.on_session_start(self.sessions[-1], platform="telegram", model="made-up", context_length=200_000,
                                     conversation_id="conv", hermes_home=str(self.folder))

    def say(self, view, role, **more):
        self.now += 60
        row = {"role": role, "content": f"{len(self.said):05d} {self.text}".strip(), "message_uid": f"uid-{len(self.said):05d}",
               "timestamp": self.now, **more}
        self.said.append((role, row["content"]))
        self.chat.append(dict(row))
        view.append(row)

    def store(self, view):
        times = {row["message_uid"]: row["timestamp"] for row in self.chat}
        for number, row in enumerate(view):
            row.setdefault("message_uid", f"{self.now:.0f}-{number}")
            row.setdefault("timestamp", times.get(row["message_uid"], self.now + number * 1e-6))
        self.chat = [{key: value for key, value in row.items() if key[0] != "_" or key == "_absorbed_message_uids"} for row in view]

    def compact(self, view, child=False):
        """``child``: with Hermes' setting ``compression.in_place: false`` the chat goes on in a new session."""
        tokens = 25_000 + count_messages_tokens(view)
        if not self.engine.should_compress(tokens) or (after := self.engine.compress(view, current_tokens=tokens)) == view:
            return view
        self.cuts += bool(self.away)
        old = self.sessions[-1]
        self.engine.on_session_end(old, view)
        self.store(after)
        if child:
            self.sessions.append(f"S{len(self.sessions) + 1}")
            _state_db(self.folder, [(old, self.sessions[-3] if len(self.sessions) > 2 else None, "compression"), (self.sessions[-1], old, None)])
        self.engine.on_session_start(self.sessions[-1], boundary_reason="compression", old_session_id=old, platform="telegram",
                                     conversation_id="conv")
        return after

    def turn(self, tools=None):
        """``tools``: the agent goes on calling a tool until this says so."""
        view = [{key: value for key, value in row.items() if key != "timestamp" or row["role"] == "user"} | {"_db_persisted": True}
                for row in self.chat]
        self.say(view, "user")
        view = self.compact(view)
        while tools and not tools():
            call = f"call-{len(self.said)}"
            self.say(view, "assistant", tool_calls=[{"id": call, "type": "function", "function": {"name": "look", "arguments": "{}"}}])
            self.say(view, "tool", tool_call_id=call, tool_name="look")
            view = self.compact(view)
        self.say(view, "assistant")
        self.engine.ingest(view)
        self.engine.on_turn_complete([dict(row) for row in view])

    def until(self, reached):
        for _ in range(150):
            if reached():
                return
            self.turn()
        raise AssertionError("the play did not get there")

    def joined(self):
        """The messages behind our summary, and None without a summary."""
        ours = [row for row in self.chat if (row["role"], row["content"]) not in self.said]
        return ours[0].get("_absorbed_message_uids", []) if ours else None


@pytest.mark.parametrize("away", ["gone", "slow"])
@pytest.mark.parametrize("length, first", [(116, True), (112, False)], ids=["joined-by-the-first-summary", "joined-by-a-cut"])
def test_a_restart_after_an_emergency_cut(tmp_path, monkeypatch, default_mode, length, first, away):  # noqa: F811
    """The summary model stays away, so the list is only cut. A restart follows each cut."""
    host = Hermes(tmp_path, monkeypatch, length)
    host.until(lambda: host.joined() is not None)
    assert bool(host.joined()) == first
    host.away, seen = away, set()
    for cut in range(1, 4):
        host.until(lambda: host.cuts >= cut)
        seen.update(host.joined())
        host.restart()
        host.turn()
        texts = [(role, content) for role, content, *_ in stored(host.engine)]
        assert [text[:40] for _, text in set(texts) - set(host.said)] == []
        assert sorted(texts) == sorted(host.said)  # every message once
    assert len(seen) >= 2  # each cut joined another message


def in_a_child(host):
    """The chat goes on in a new session at the next compaction."""
    while len(host.sessions) < 2:
        view = loaded(host.chat)
        host.say(view, "user")
        view = host.compact(view, child=True)
        if len(host.sessions) < 2:
            host.say(view, "assistant")
            host.engine.ingest(view)
    return view


def test_the_joined_message_of_a_parent_session_is_stored_in_the_child(tmp_path, monkeypatch, default_mode):  # noqa: F811
    """The child's compactions cover the child's rows only: a message that stays in the parent alone would never be covered."""
    host = Hermes(tmp_path, monkeypatch, 116)
    host.until(host.joined)
    host.away = "gone"
    in_a_child(host)
    (uid,), head = host.joined(), host.chat[0]
    host.restart()  # before the child holds a row
    host.turn()
    text = next(content for _, content in host.said if head["content"].endswith(content))
    assert uid not in {row["message_uid"] for row in host.chat[1:]}
    assert [content for _, content, *_ in stored(host.engine) if text in content] == [head["content"]]


@pytest.mark.parametrize("taken_over", [True, False])
def test_a_message_of_the_parent_counts_when_the_child_took_it_over(cut, monkeypatch, taken_over):
    """The ranges are those that the child's compactions cover."""
    _state_db(cut.path, [("S", None, "compression"), ("child", "S", None)])
    with opened(cut.path) as engine:
        sid = next(sid for _, content, _, sid in stored(engine) if content == cut.question["content"])
    with opened(cut.path, "child") as engine:
        monkeypatch.setattr(engine, "_load_compression_carry_ranges", lambda: [("S", sid - taken_over, sid + 1)])
        bound = engine._store.host_uid_bindings_for(engine._host_uid_lineage_key()[0], ["t6-question"])
        monkeypatch.setattr(engine, "_verified_lcm_summary_prefix", lambda text: (len(cut.block["content"]), [1]))
        assert engine._host_uid_own_block(joined(cut.block, cut.question), bound) == taken_over


def test_a_restart_in_a_long_run_of_tools(tmp_path, monkeypatch, default_mode):  # noqa: F811
    """The part that LCM-X keeps holds no message of the person, so it puts the request in front of its summary."""
    host = Hermes(tmp_path, monkeypatch, 60)

    def cut():
        if any(row["content"].startswith(TASK) and "Summary (d" in row["content"] for row in host.chat):
            host.away = "gone"
        assert len(host.said) < 1_000
        return host.cuts

    host.turn(tools=cut)
    assert host.chat[0]["content"].startswith(TASK)
    host.restart()
    host.turn()
    texts = [(role, content) for role, content, *_ in stored(host.engine)]
    assert [text[:40] for _, text in set(texts) - set(host.said)] == []
    assert sorted(texts) == sorted(host.said)
