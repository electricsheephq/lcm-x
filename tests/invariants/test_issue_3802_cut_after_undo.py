"""#3802: /undo or /retry takes rows out of the chat, LCM-X keeps them. If Hermes then drops a compaction whose summaries are
stored (Stop, a crash, a save that fails), the list still holds what the summaries cover. The next compaction must go on (I1, I2)."""

import json
import re
import shutil
import sqlite3
import uuid
from collections import Counter
from copy import deepcopy

import pytest

from hermes_lcm import escalation, externalize, host_uid_emit, maintenance_scheduler, reconcile
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.tokens import count_messages_tokens
from tests.conftest import _MAINTENANCE_SCHEDULERS, _wait_scheduler_idle

SID, STALL = "S", "selected leaf chunk lacks raw store lineage"


def _numbers(text):
    return {int(n) for n in re.findall(r"\[m(\d+)\]", text)}


class Cut(BaseException):
    """What Hermes raises into the summary call when the user presses Stop."""


class Chat:
    """The list Hermes holds (``rows``), everything it kept (``sent``), and LCM-X across interrupted compactions."""

    def __init__(self, home, monkeypatch, ids=True):
        self.home, self.ids, self.rows, self.sent, self.paid, self.cut, self.clock = home, ids, [], [], [], None, 1_790_000_000.0
        self.space = " "
        home.mkdir()
        with sqlite3.connect(home / "state.db") as db:
            db.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, parent_session_id TEXT, end_reason TEXT, source TEXT, model_config TEXT)")
            db.execute("INSERT INTO sessions VALUES (?, NULL, NULL, 'cli', NULL)", (SID,))
        db.close()
        monkeypatch.setattr(host_uid_emit, "_host_uid_capability", ids, raising=False)
        monkeypatch.setattr(escalation, "_call_llm_for_summary", self.summary)
        self.open()

    def now(self):
        self.clock += 7.0  # Hermes stamps every message when it saves it
        return self.clock

    def open(self, **boundary):
        if not boundary:
            config = LCMConfig()
            config.database_path = str(self.home / "lcm.db")
            self.engine = LCMEngine(config=config, hermes_home=str(self.home))
        self.engine.on_session_start(SID, platform="cli", context_length=128_000, conversation_id="conv", **boundary)

    def summary(self, prompt, *_args, **_kwargs):
        if self.cut is not None:
            self.cut -= 1
            if self.cut < 0:
                raise Cut
        self.paid.append(_numbers(prompt))
        return f"Part {len(self.paid)}. " + "word " * 900 + "\nExpand for details about: the work"

    def say(self, role, text=None):
        n = len(self.sent) + 1 if text is None else 0
        row = {"role": role, "timestamp": self.now(), "content": text or f"[m{n}] " + f"line {n} of the file names a port.{self.space}" * (150 if role == "user" else 400)}
        if self.ids:
            row["message_uid"] = uuid.uuid4().hex
        self.rows.append(row)
        self.sent.append(row)
        self.engine.ingest(deepcopy(self.rows))

    def turn(self):
        self.say("user")
        self.say("assistant")

    def take_back(self, how):
        """The last turn leaves the list; /retry asks the same again."""
        question = self.rows[-2]["content"]
        for row in self.rows[-2:]:
            row["gone"] = True
        self.sent = [row for row in self.sent if not row.get("gone")] + [{"gone": True}] * 2
        del self.rows[-2:]
        if how == "retry":
            self.say("user", question)
            self.say("assistant")

    def compress(self):
        return self.engine.compress(deepcopy(self.rows), current_tokens=self.size)

    size = property(lambda self: count_messages_tokens(self.rows))
    leaves = property(lambda self: [n for n in self.engine._dag.get_session_nodes(SID) if n.source_type == "messages"])
    stored = property(lambda self: self.engine._store.get_session_messages(SID, limit=100_000))

    def stored_late(self, at):
        """A message at an early place of the list that LCM-X stores only now, behind everything else (#1162)."""
        self.say("user")
        late = self.rows.pop()
        self.rows.insert(at, late)

    def dropped_compaction(self, end, summaries=2):
        """The first compaction stores ``summaries`` or more, and the list stays as it was."""
        while True:
            self.say("user")
            if self.engine.should_compress(self.size):
                break
            self.say("assistant")
        self.cut = summaries if end != "refused" else None
        try:
            self.compress()
        except Cut:
            pass
        self.cut = None
        assert len(self.leaves) >= summaries
        if end == "killed":  # the files as they are, a new process on them
            for name in _MAINTENANCE_SCHEDULERS:  # a rollup pass outlives shutdown() and would write into both folders
                assert _wait_scheduler_idle(getattr(maintenance_scheduler, name), 30.0), name
            shutil.copytree(self.home, self.home.with_name("copy"))
            self.engine.shutdown()
            self.home.rename(self.home.with_name("old"))
            self.home.with_name("copy").rename(self.home)
            self.open()

    def go_on(self):
        """One more turn; the size before and after the next compaction."""
        self.say("assistant")
        self.say("user")
        before, after = self.size, self.compress()
        reason = str(self.engine._last_compression_noop_reason)
        if after != self.rows:
            self.engine.on_session_end(SID, deepcopy(self.rows))
            self.open(boundary_reason="compression", old_session_id=SID)
            self.rows = [row if "timestamp" in row else {**row, "timestamp": self.now()} for row in after]
        return before, self.size, reason

    def missing(self):
        """Messages that are neither in the list nor under a summary the list shows. Equal words count one by one: each
        message has its own time, in the list and in the store."""
        text = "\n".join(str(row["content"]) for row in self.rows)
        nodes = {int(n) for n in re.findall(r"\(d\d+, node (\d+)\)", text)}
        under = {sid for node in nodes for sid in self.engine._dag.source_message_ids(node, limit=2**62)}
        seen = {(row["observed_at"], row["content"]) for row in self.stored if row["store_id"] in under}
        listed = {(row["timestamp"], str(row["content"])) for row in self.rows}
        # A gateway notice can stand in for a stopped result or empty reply, with the original id.
        notices = {(r.get("message_uid"), r["content"]) for r in self.rows if isinstance(r["content"], str)}
        return [row["content"][:12] for row in self.sent if "content" in row and (row["timestamp"], row["content"]) not in seen | listed
                and not (row.get("notice") and (row["message_uid"], row["notice"]) in notices)
                and not (_numbers(row["content"]) and row["content"] in text)]  # a numbered text is there only once


@pytest.fixture
def chat(tmp_path, monkeypatch):
    chats = []

    def start(turns=4, **options):
        chats.append(Chat(tmp_path / "home", monkeypatch, **options))
        for _ in range(turns):
            chats[0].turn()
        return chats[0]

    yield start
    chats[0].engine.shutdown()


@pytest.mark.parametrize("ids", [True, False], ids=["ids", "no-ids"])
@pytest.mark.parametrize("end", ["stop", "killed", "refused"])
@pytest.mark.parametrize("how", ["undo", "retry", "neither"])
def test_the_next_compaction_goes_on(chat, how, end, ids):
    chat = chat(ids=ids)
    if how != "neither":
        chat.take_back(how)
    chat.dropped_compaction(end)
    _goes_on(chat)


@pytest.mark.parametrize("turns", range(1, 20))
def test_an_undo_at_any_place(chat, turns):
    """Before, across and behind the end of the last stored summary."""
    chat = chat(turns)
    chat.take_back("undo")
    chat.dropped_compaction("stop")
    _goes_on(chat)


@pytest.mark.parametrize("ids", [True, False], ids=["ids", "no-ids"])
@pytest.mark.parametrize("end", ["stop", "killed", "refused"])
@pytest.mark.parametrize("how", ["undo", "retry"])
def test_the_same_words_said_before(chat, how, end, ids):
    """"ok" was said early and stays. "ok" is said again and taken back: that one is gone, not the early one."""
    chat = chat(2, ids=ids)
    chat.say("user", "ok")
    chat.say("assistant")
    while not chat.engine.should_compress(chat.size + 9_000):
        chat.turn()
    chat.say("user", "ok")
    chat.say("assistant")
    chat.take_back(how)
    chat.dropped_compaction(end)
    _goes_on(chat)


@pytest.mark.parametrize("ids", [True, False], ids=["ids", "no-ids"])
@pytest.mark.parametrize("restart", [False, True], ids=["", "restart"])
@pytest.mark.parametrize("how", ["undo", "retry"])
def test_a_refusal_that_hermes_reports(chat, how, restart, ids):
    """Hermes tells LCM-X that it kept its longer list. The replies have more than one line."""
    chat = chat(0, ids=ids)
    chat.space = "\n"
    for _ in range(4):
        chat.turn()
    chat.take_back(how)
    chat.dropped_compaction("refused")
    chat.engine.record_rejected_compaction()
    if restart:
        chat.engine.shutdown()
        chat.open()
    chat.engine.note_turn_complete()  # until then LCM-X holds the next compaction back
    _goes_on(chat)


@pytest.mark.parametrize("ids", [True, False], ids=["ids", "no-ids"])
@pytest.mark.parametrize("end, summaries", [("stop", 1), ("stop", 2), ("killed", 2)])
@pytest.mark.parametrize("at", [0, 5])
def test_a_message_that_was_stored_late(chat, at, end, summaries, ids):
    """#1162: it stands early in the list, and its row lies behind those that the summaries cover."""
    chat = chat(ids=ids)
    while not chat.engine.should_compress(chat.size + 9_000):
        chat.turn()
    chat.stored_late(at)
    chat.dropped_compaction(end, summaries)
    late, frontier = chat.rows[at]["content"], chat.engine._last_compacted_store_id
    assert [row["store_id"] > frontier for row in chat.stored if row["content"] == late] == [True]
    before, after, reason = chat.go_on()
    assert after < before * 0.7, reason
    # A summary reads the late message, a later one covers its row (#1162), so it alone may be out of the list or read twice.
    number = _numbers(late)
    assert {n for text in chat.missing() for n in _numbers(text)} <= number
    assert any(number <= call for call in chat.paid)
    listed = {n for row in chat.rows for n in _numbers(str(row["content"]))}
    assert {n for n, times in Counter(n for call in chat.paid for n in call).items() if times > 1} <= listed | number


def _goes_on(chat):
    before, after, reason = chat.go_on()
    assert after < before * 0.7, reason
    assert not chat.missing()
    listed = {n for row in chat.rows for n in _numbers(str(row["content"]))}  # the newest question goes along with every call
    assert not [n for n, times in Counter(n for call in chat.paid for n in call).items() if times > 1 and n not in listed], "summarized twice"


def row_of(chat, message):
    return next(row["store_id"] for row in chat.stored if row["observed_at"] == message["timestamp"])


def _forget(chat, store_id):
    """No summary holds this row any more."""
    db = chat.engine._store._conn
    for node in chat.leaves:
        if store_id in node.source_ids:
            left = json.dumps([i for i in node.source_ids if i != store_id])
            db.execute("UPDATE summary_nodes SET source_ids = ? WHERE node_id = ?", (left, node.node_id))
    db.commit()


def test_a_missing_row_that_no_summary_holds_stops_it(chat):
    chat = chat()
    undone = chat.stored[-1]["store_id"]
    chat.take_back("undo")
    chat.dropped_compaction("stop")
    _forget(chat, undone)
    before, after, reason = chat.go_on()
    assert (after, reason) == (before, STALL)
    assert not chat.missing()


@pytest.mark.parametrize("places", [(9, 5), (5, 9), (9, 5, 1)])
def test_several_messages_that_were_stored_late(chat, places):
    """#1162: each one hides those behind it, so one look without a late message is not enough."""
    chat = chat()
    while not chat.engine.should_compress(chat.size + 20_000):
        chat.turn()
    for at in places:
        chat.stored_late(at)
    late = {n for row in chat.rows if row["content"] in {sent["content"] for sent in chat.sent[-len(places):]} for n in _numbers(row["content"])}
    chat.dropped_compaction("stop")
    before, after, reason = chat.go_on()
    assert after < before * 0.7, reason
    assert {n for text in chat.missing() for n in _numbers(text)} <= late


def _covered_late(chat, at=5, words=None):
    """A message that was stored late and that the summaries cover: the list has the same messages in another order."""
    for _ in range(4):
        chat.turn()
    chat.say("user", words)
    late = chat.rows.pop()
    chat.rows.insert(at, late)
    chat.dropped_compaction("stop")
    row = next(row for row in chat.stored if row["observed_at"] == late["timestamp"])
    assert any(row["store_id"] in node.source_ids for node in chat.leaves)
    return late, row


@pytest.mark.parametrize("mode, ids", [("shadow", True), ("shadow", False), ("off", True), ("on", True)])
@pytest.mark.parametrize("at", [0, 5])
def test_a_late_message_that_the_summaries_cover(chat, at, mode, ids, monkeypatch):
    """#1162: the next compaction goes on, and nothing is summarised twice."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    chat = chat(2, ids=ids)
    _covered_late(chat, at)
    _goes_on(chat)


@pytest.mark.parametrize("what", ["nothing", "the first listed one", "listed", "taken back", "said twice", "a tool result behind it"])
def test_another_order_needs_a_covered_row_for_each_message(chat, what):
    """#1162: "nothing" is wrong in the first case, and all of the run is taken out. In the others all of it stays.
    Without ids, because the comparison by Hermes' ids would come first."""
    chat = chat(2, ids=False)
    _covered_late(chat, words="ok" if what == "said twice" else None)
    covered = {store_id for node in chat.leaves for store_id in node.source_ids}
    end = next(at for at, row in enumerate(chat.rows) if row_of(chat, row) > max(covered))
    db = chat.engine._store._conn
    if what in {"the first listed one", "listed", "taken back"}:  # no summary holds it
        _forget(chat, row_of(chat, chat.rows[0 if what == "the first listed one" else 8]))
    if what == "taken back":
        del chat.rows[8]
    if what == "said twice":  # "ok" stands in the list twice, and there is one row for it
        db.execute("DELETE FROM messages WHERE store_id = ?", (gone := row_of(chat, chat.rows[7]),))
        _forget(chat, gone)
        chat.rows[7] = {**chat.rows[7], "content": "ok"}
        del chat.rows[10]  # /undo took out a covered one, so there are as many rows as messages
    if what == "a tool result behind it":
        db.execute("UPDATE messages SET role = 'tool', tool_call_id = 'call-1' WHERE store_id = ?", (row_of(chat, chat.rows[end]),))
        chat.rows[end] = {**chat.rows[end], "role": "tool", "tool_call_id": "call-1"}
    db.commit()
    drops = chat.engine._committed_replay_drops(chat.rows, 0)[0]
    assert drops == (list(range(end)) if what == "nothing" else [])


@pytest.mark.parametrize("covered", [True, False], ids=["covered", "not covered"])
def test_with_host_ids_on_a_late_message_is_handled_as_before(chat, covered, monkeypatch):
    """#1162: the next leaf could hold the late message alone, and F would jump over rows that no summary holds."""
    chat = chat(2, ids=False)
    if covered:
        _covered_late(chat)
    else:
        while not chat.engine.should_compress(chat.size + 9_000):
            chat.turn()
        chat.stored_late(5)
        chat.dropped_compaction("stop")
    assert chat.engine._committed_replay_drops(chat.rows, 0)[0]
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "on")
    assert chat.engine._committed_replay_drops(chat.rows, 0)[0] == []


@pytest.mark.parametrize("ids", [True, False], ids=["ids", "no-ids"])
@pytest.mark.parametrize("mode", ["shadow", "off"])
@pytest.mark.parametrize("behind", range(-1, 2))
def test_the_boundary_never_passes_a_row_without_a_summary(chat, behind, mode, ids, monkeypatch):
    """#1162: the late message stands at the end of the summarised part. A pass takes that part out and can store nothing, so the
    late message is joined to the summaries at the top, and Hermes gives the chat a new session. The new session has to know the
    rows of all other messages in the list. Else the next leaf covers the late row alone, and F jumps over them.
    A summary reads the late message itself, but only a session that goes on records its row later."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    chat = chat(ids=ids)
    chat.dropped_compaction("stop", 1)
    covered = {store_id for node in chat.leaves for store_id in node.source_ids}
    end = next(at for at, row in enumerate(chat.rows) if row_of(chat, row) not in covered)
    chat.say("assistant")
    chat.say("user")
    chat.stored_late(end + behind)
    late, engine, db = chat.rows[end + behind]["content"], chat.engine, chat.engine._store._conn
    works, refused = engine._summary_route_available, [True]
    monkeypatch.setattr(engine, "_summary_route_available", lambda: not refused and works())
    for turn in range(9):
        if chat.rows[-1]["role"] == "user":
            chat.say("assistant")
        chat.say("user")
        after = chat.compress()
        if turn == 0:
            assert "node 1" in after[0]["content"] and (behind or late in after[0]["content"])
            refused.clear()
        if after != chat.rows:
            engine.on_session_end(engine._session_id, deepcopy(chat.rows))
            with sqlite3.connect(chat.home / "state.db") as hermes:
                hermes.execute("UPDATE sessions SET end_reason = 'compression' WHERE id = ?", (engine._session_id,))
                hermes.execute("INSERT INTO sessions VALUES (?, ?, NULL, 'cli', NULL)", (f"S{turn}", engine._session_id))
            hermes.close()
            engine.on_session_start(f"S{turn}", platform="cli", context_length=128_000, conversation_id="conv",
                                    boundary_reason="compression", old_session_id=engine._session_id)
            chat.rows = [row if "timestamp" in row else {**row, "timestamp": chat.now()} for row in after]
        covered = {store_id for (ids_,) in db.execute("SELECT source_ids FROM summary_nodes WHERE source_type = 'messages'")
                   for store_id in json.loads(ids_)}
        assert {content for store_id, content in db.execute("SELECT store_id, content FROM messages")
                if store_id <= engine._last_compacted_store_id and store_id not in covered} <= {late}
        while turn and not engine.should_compress(chat.size + 9_000):
            chat.turn()
    assert len(covered) > 40 and any(_numbers(late) <= call for call in chat.paid)
    assert STALL not in str(engine._last_compression_noop_reason)


@pytest.mark.parametrize("mode", ["shadow", "on"])
def test_the_end_of_a_pass_looks_again_for_messages_behind_a_late_one(chat, mode, monkeypatch):
    """#1162: only then, and not with host ids on."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    chat, again = chat(), []
    while not chat.engine.should_compress(chat.size + 9_000):
        chat.turn()
    chat.say("user")
    real = LCMEngine._get_store_id_map_for_messages

    def look(engine, messages, *args, **options):
        if "exclude_store_ids" in options and "uid_first" not in options:
            again.append(len(messages))
        return real(engine, messages, *args, **options)

    monkeypatch.setattr(LCMEngine, "_get_store_id_map_for_messages", look)
    chat.engine._record_compress_commit_proof(chat.rows, chat.rows)
    assert not again
    chat.rows.insert(0, chat.rows.pop())  # the last one stored stands in front
    chat.engine._record_compress_commit_proof(chat.rows, chat.rows)
    assert bool(again) == (mode == "shadow")


def test_an_ordinary_chat_is_looked_at_once(chat, monkeypatch):
    """#1162: a plugin changed the newest question, so no row holds it. That does not make all others late."""
    chat = chat(6)
    chat.engine.compress(deepcopy(chat.rows), current_tokens=chat.engine.threshold_tokens + 1, force=True)
    assert chat.engine._last_compacted_store_id
    chat.rows = [row for row in chat.rows if row_of(chat, row) > chat.engine._last_compacted_store_id]
    while len(chat.rows) < 12:
        chat.turn()
    chat.rows[-2] = {**chat.rows[-2], "content": chat.rows[-2]["content"] + " and a note"}
    asked, real = [], LCMEngine._committed_run_drops
    monkeypatch.setattr(LCMEngine, "_committed_run_drops", lambda engine, *args, **options: asked.append(1) or real(engine, *args, **options))
    assert chat.engine._committed_replay_drops(chat.rows, 0)[0] == [] and len(asked) == 1


@pytest.mark.parametrize("mode", ["shadow", "off"])
def test_one_of_two_equal_messages_stays(chat, mode, monkeypatch):
    """#1162: the last message that the summaries cover says "ok". The next stored one does too, but stands early in the list.
    One goes, one stays."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    chat = chat()
    chat.dropped_compaction("stop")
    at = next(at for at, row in enumerate(chat.rows) if row_of(chat, row) == chat.engine._last_compacted_store_id)
    db = chat.engine._store._conn
    for row in chat.rows[at:at + 2]:
        db.execute("UPDATE messages SET content = 'ok', role = 'user' WHERE store_id = ?", (row_of(chat, row),))
        row.update(content="ok", role="user")
    db.commit()
    chat.rows.insert(1, chat.rows.pop(at + 1))
    drops = chat.engine._committed_replay_drops(chat.rows, 0)[0]
    assert len(drops) > 5
    assert [row["content"] for at, row in enumerate(chat.rows) if at not in drops].count("ok") == 1


@pytest.mark.parametrize("covered", [False, True], ids=["", "the summaries cover the late message"])
@pytest.mark.parametrize("quoted", [False, True], ids=["mark-is-the-file", "mark-is-a-quote"])
def test_words_behind_a_payload_marker_stay(chat, covered, quoted, monkeypatch):
    """#3191: Hermes joined new words to the marker of a summarised message. Until #2989 LCM-X took that for the message's own
    row, now the text is itself. The words stay in both readings."""
    if not quoted:
        monkeypatch.setattr(reconcile, "_mark_stands_alone", lambda content: True)
    chat = chat(ids=not covered)
    if covered:
        _covered_late(chat)
    else:
        while not chat.engine.should_compress(chat.size + 9_000):
            chat.turn()
        chat.stored_late(5)
        chat.dropped_compaction("stop")
    assert 0 in chat.engine._committed_replay_drops(chat.rows, 0)[0]
    marker = externalize.maybe_externalize_payload(chat.rows[0]["content"], role="user", session_id=SID, config=chat.engine._config,
                                                   hermes_home=chat.engine._hermes_home, force=True)["placeholder"]
    chat.rows[0] = {**chat.rows[0], "content": marker + "\n\n[m9001] new words"}
    assert chat.engine._replay_row_admits(chat.rows[0], chat.stored[0]) is not quoted
    assert chat.engine._committed_replay_drops(chat.rows, 0)[0] == []
    chat.go_on()
    assert any(9001 in call for call in chat.paid) or "[m9001] new words" in "\n".join(str(row["content"]) for row in chat.rows)


def test_a_run_in_the_same_order_is_not_looked_at_again(chat, monkeypatch):
    asked = []
    monkeypatch.setattr(LCMEngine, "_match_replay_in_any_order", lambda self, *_: asked.append(1) or [])
    chat = chat()
    chat.take_back("undo")
    chat.dropped_compaction("stop")
    _goes_on(chat)
    assert not asked


def test_a_listed_row_that_no_summary_holds_stays_in_the_list(chat):
    chat = chat()
    chat.take_back("undo")
    chat.dropped_compaction("stop")
    reply = chat.rows[5]
    _forget(chat, next(r["store_id"] for r in chat.stored if r["content"] == reply["content"]))
    chat.go_on()
    assert not chat.missing()
