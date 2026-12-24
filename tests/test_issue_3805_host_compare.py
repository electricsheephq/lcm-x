"""#3805: a message that Hermes stored and never handed over is stored by comparing the two databases.

Stand-in: ``Hermes`` writes the rows as Hermes 1.0.8 and 1.1.0 do (its message ids, ``active`` = 0 after /undo and /retry,
``content_refused`` for a question the provider refused, an ended session after /new) and hands over a list only where the
real one does: at the end of a turn that completed, or when a turn was stopped. The last test plays random chats and
counts every message."""
from __future__ import annotations

import json
import logging
import random
import shutil
import sqlite3
import time
from copy import deepcopy

import pytest
from agent.context_engine import ContextEngine

from hermes_lcm import escalation, host_compare, host_uid_emit
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.maintenance_scheduler import _HOST_ROW_RECOVERY_SCHEDULER as SCHEDULER
from hermes_lcm.tokens import count_messages_tokens

pytestmark = pytest.mark.issue(3805)
SCHEMA = """
CREATE TABLE sessions(id TEXT PRIMARY KEY, source TEXT, parent_session_id TEXT, ended_at REAL, end_reason TEXT,
    model_config TEXT, session_key TEXT);
CREATE TABLE messages(id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, role TEXT NOT NULL, content TEXT,
    tool_call_id TEXT, tool_calls TEXT, tool_name TEXT, timestamp REAL NOT NULL, active INTEGER NOT NULL DEFAULT 1,
    compacted INTEGER NOT NULL DEFAULT 0, _compressed_summary INTEGER, display_kind TEXT, message_uid TEXT{absorbed});
CREATE TABLE session_turn_leases(conversation_id TEXT PRIMARY KEY, expires_at REAL);
"""


@pytest.fixture(autouse=True)
def default_mode(monkeypatch):
    monkeypatch.delenv("LCM_HOST_MESSAGE_UID", raising=False)
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", True)
    # The stub of Hermes for tests is older than this callback; without it LCM-X stores nothing when a turn is stopped.
    monkeypatch.setattr(ContextEngine, "on_turn_complete", lambda *_args, **_kwargs: None, raising=False)
    monkeypatch.setattr(host_compare, "_SAID", set())
    monkeypatch.setattr(host_compare, "_STORED", set())
    monkeypatch.setattr(host_compare, "_LEFT", {})


def compared():
    """Wait until the comparison that a turn or a start asked for is done."""
    SCHEDULER.drain(set(SCHEDULER._queued_keys) | set(SCHEDULER._deferred_jobs) | set(SCHEDULER._active_keys), 60)


class Hermes:
    """One home: Hermes' database, and an LCM-X engine for the chat that is open."""

    def __init__(self, home, absorbed=True, journal="WAL", **config):
        self.home, self.config, self.number, self.engine, self.sid, self.handed, self.more = home, config, 0, None, None, [], ""
        self.db = sqlite3.connect(home / "state.db")
        self.db.execute(f"PRAGMA journal_mode={journal}")
        self.db.executescript(SCHEMA.format(absorbed=", absorbed_message_uids TEXT" if absorbed else ""))

    def open(self, sid, platform="telegram", source=None):
        """A session of this chat gets its engine, as at the first message after a start, /new or /resume."""
        if not self.db.execute("SELECT 1 FROM sessions WHERE id=?", (sid,)).fetchone():
            self.db.execute("INSERT INTO sessions(id, source, session_key) VALUES (?,?,'chat')", (sid, source or platform))
            self.db.commit()
        if self.engine is None:
            self.engine = LCMEngine(config=LCMConfig(
                database_path=str(self.home / "lcm.db"), embeddings_enabled=False, temporal_rollups_enabled=False, **self.config),
                hermes_home=str(self.home))
        self.engine.on_session_start(sid, platform=platform, context_length=200_000, conversation_id="chat")
        self.sid, self.handed = sid, []
        return self

    def close(self):
        """The process ends without a session end: a crash, or an update."""
        self.engine.shutdown()
        self.engine = None

    def write(self, *rows, active=1, kind=None, sid=None):
        for row in rows:
            self.db.execute(
                "INSERT INTO messages(session_id, role, content, tool_call_id, tool_calls, tool_name, timestamp, message_uid, active, "
                "display_kind) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (sid or self.sid, row["role"], row["content"], row.get("tool_call_id"), json.dumps(row["tool_calls"]) if row.get("tool_calls") else None,
                 row.get("tool_name"), row["timestamp"], row["message_uid"], active, kind))
        self.db.commit()
        return rows

    def row(self, role, text=None, **more):
        self.number += 1
        return {"role": role, "content": f"[m{self.number}] text{self.more}" if text is None else text, "timestamp": 1_800_000_000.0 + self.number,
                "message_uid": f"{self.number:032x}", **more}

    def turn(self, calls=1):
        """The rows of one turn: the question, each call with its result, the answer."""
        rows = [self.row("user")]
        for _ in range(calls):
            ask = self.row("assistant")
            ask["tool_calls"] = [{"id": f"call-{self.number}", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]
            rows += [ask, self.row("tool", tool_call_id=f"call-{self.number}", tool_name="read_file")]
        return [*rows, self.row("assistant")]

    def loaded(self):
        """The list Hermes makes of its rows: neighbours of one role are joined and name the ids they were made of."""
        self.db.row_factory = sqlite3.Row
        out = []
        for saved in self.db.execute("SELECT * FROM messages WHERE session_id=? AND active=1 ORDER BY id", (self.sid,)).fetchall():
            row = {key: saved[key] for key in ("role", "content", "timestamp", "message_uid")}
            row |= {key: saved[key] for key in ("tool_call_id", "tool_name") if saved[key]}
            row |= {"tool_calls": json.loads(saved["tool_calls"])} if saved["tool_calls"] else {}
            if out and out[-1]["role"] == row["role"] in ("user", "assistant"):
                into = out[-1]
                into["content"] = ("\n\n" if row["role"] == "user" else "\n").join(filter(None, (into["content"], row["content"])))
                into["_absorbed_message_uids"] = [*into.get("_absorbed_message_uids", ()), row["message_uid"]]
                if calls := [*into.get("tool_calls", ()), *row.get("tool_calls", ())]:
                    into["tool_calls"] = calls
                continue
            out.append(row)
        self.db.row_factory = None
        return out

    def talk(self, calls=1):
        """A turn that completes: its list reaches LCM-X, first with the question and then with the answer."""
        rows, before = self.turn(calls), self.loaded()
        self.write(rows[0])
        self.engine.ingest(deepcopy([*before, rows[0]] if not before or before[-1]["role"] != "user" else self.loaded()))
        self.write(*rows[1:])
        messages = deepcopy([*before, *rows] if not before or before[-1]["role"] != "user" else self.loaded())
        self.engine.ingest(messages)
        self.engine.on_turn_complete(deepcopy(messages), turn_id=str(self.number))
        self.handed = messages
        return rows

    def stopped(self, saved, calls=1):
        """A turn cut after ``saved`` rows: /stop, or /new in the middle of it. No list brings it."""
        rows = self.turn(calls)[:saved]
        self.write(*rows)
        self.engine.on_turn_complete(self.loaded(), turn_id=str(self.number), interrupted=True)
        return rows

    def refused(self):
        """The provider refuses the question: Hermes takes it back at once and calls nothing of LCM-X's."""
        return self.write(self.row("user"), active=0, kind="content_refused")

    def undo(self):
        """/undo: the last question and all after it are taken back."""
        last = self.db.execute("SELECT MAX(id) FROM messages WHERE session_id=? AND active=1 AND role='user'", (self.sid,)).fetchone()[0]
        gone = [row[0] for row in self.db.execute("SELECT message_uid FROM messages WHERE session_id=? AND active=1 AND id>=?", (self.sid, last or 0))]
        self.db.execute("UPDATE messages SET active=0 WHERE session_id=? AND id>=?", (self.sid, last or 0))
        self.db.commit()
        return gone

    def new(self, sid):
        """/new: the old session ends with the list of the last turn that completed, the next one starts on the same engine."""
        self.db.execute("UPDATE sessions SET ended_at=?, end_reason='new' WHERE id=?", (time.time(), self.sid))
        self.db.commit()
        self.engine.on_session_end(self.sid, deepcopy(self.handed))
        self.open(sid)
        compared()

    def stored(self, sid):
        return [row[0] for row in self.engine._store.connection.execute("SELECT content FROM messages WHERE session_id=? ORDER BY store_id", (sid,))]

    def state(self):
        found = self.engine._store.connection.execute("SELECT value FROM metadata WHERE key LIKE 'host_compared:%'").fetchone()
        return json.loads(found[0]) if found else None


@pytest.fixture
def hermes(tmp_path):
    made = Hermes(tmp_path).open("one")
    compared()
    yield made
    if made.engine is not None:
        made.engine.shutdown()


def texts(rows):
    return [row["content"] for row in rows]


@pytest.mark.parametrize("saved", [1, 2, 3], ids=["no-reply", "during-a-tool", "after-a-tool"])
@pytest.mark.parametrize("before", [0, 2], ids=["first-question", "later-question"])
@pytest.mark.parametrize("then", ["new", "undo", "crash"])
def test_a_question_that_was_cut_is_stored(hermes, before, saved, then):
    rows = [row for _ in range(before) for row in hermes.talk()]
    if then == "crash":
        cut = hermes.write(*hermes.turn()[:saved])
        hermes.close()
        hermes.open("one")
    else:
        cut = hermes.stopped(saved)
        if then == "undo":
            hermes.undo()
            hermes.talk()
    hermes.new("two")
    kept = [text for text in hermes.stored("one") if text in texts([*rows, *cut])]
    assert kept == texts([*rows, *cut])


@pytest.mark.parametrize("before", [0, 1], ids=["first", "later"])
@pytest.mark.parametrize("goes_on", [True, False], ids=["goes-on", "new"])
def test_a_refused_question_is_stored_and_no_summary_reads_it(hermes, before, goes_on):
    rows = [row for _ in range(before) for row in hermes.talk()]
    refused = hermes.refused()
    rows += [*refused, *(hermes.talk() if goes_on else ())]
    compared()
    if not goes_on:
        hermes.new("two")
        hermes.open("one")
    assert sorted(hermes.stored("one")) == sorted(texts(rows))
    ids = {content: store_id for store_id, content in hermes.engine._store.connection.execute("SELECT store_id, content FROM messages")}
    assert hermes.engine._host_taken_back(list(ids.values())) == {ids[refused[0]["content"]]}


def test_a_message_from_outside_into_a_quiet_chat_is_stored_at_new(hermes):
    rows = [*hermes.talk(), *hermes.write(hermes.row("assistant", "[sent] the parcel is at the door"))]
    hermes.new("two")
    assert hermes.stored("one") == texts(rows)


def test_the_joined_row_of_a_message_from_outside_is_not_stored_again(hermes):
    rows = [*hermes.talk(), *hermes.write(hermes.row("assistant", "[sent] the parcel is at the door")), *hermes.talk(), *hermes.talk()]
    hermes.close()
    hermes.open("one")
    rows += hermes.talk()
    hermes.new("two")
    assert hermes.stored("one") == texts(rows)


SHUTDOWN = "Gateway shutting down: this turn was interrupted and will not be run again. Send your message again once Hermes is back."
FAILED = "Your request was not processed. Send it again if you still want me to carry it out."
LOST = "Hermes restarted before it finished your last message, so that request was stopped and will not be run again."
UNKNOWN = "[Orphan recovery: interrupted side-effecting tool may have executed; its effect is UNKNOWN. Verify before retrying.]"


@pytest.mark.parametrize("told", [FAILED, ""], ids=["failed", "empty"])
def test_a_message_from_outside_behind_a_notice_of_hermes_is_stored_once(hermes, told):
    """After a stop in a turn Hermes changes the words of the reply that says so, and joins what was sent then to it."""
    rows = [*hermes.talk(), hermes.row("user"), hermes.row("assistant", told)]
    hermes.write(*rows[4:])
    hermes.engine.ingest(hermes.loaded())
    hermes.db.execute("UPDATE messages SET content=? WHERE message_uid=?", (SHUTDOWN, rows[-1]["message_uid"]))
    rows += hermes.write(hermes.row("assistant", "[sent] the parcel is at the door"))
    hermes.close()
    hermes.open("one")
    rows += [*hermes.talk(), *hermes.talk()]
    hermes.new("two")
    assert hermes.stored("one") == texts(rows)


def test_the_notice_behind_an_empty_reply_keeps_its_place(hermes):
    """A shutdown in a turn leaves an empty reply and Hermes' notice behind it. In the list the two are one message."""
    rows = [*hermes.talk(), *hermes.turn()[:3], hermes.row("assistant", "")]
    hermes.write(*rows[4:])
    hermes.engine.on_turn_complete(rows, turn_id="cut", interrupted=True)
    compared()
    rows += hermes.write(hermes.row("assistant", SHUTDOWN))
    hermes.close()
    hermes.open("one")
    rows += [*hermes.talk(), *hermes.talk()]
    hermes.new("two")
    assert hermes.stored("one") == texts(rows)


@pytest.mark.parametrize("goes_on", ["restart", "same-process"])
@pytest.mark.parametrize("sent", [False, True], ids=["", "sent"])
def test_a_call_with_a_notice_for_a_result_is_not_stored_again(hermes, monkeypatch, goes_on, sent):
    """A message that arrives between two results of a call parts them: from then on Hermes shows its own notice, without
    an id, for the second one, each time it loads the chat."""
    rows = [*hermes.talk(), *hermes.turn()[:3]]
    call, result = rows[5], rows[6]
    call["tool_calls"].append({**call["tool_calls"][0], "id": "call-late"})
    late, between, answer = hermes.row("tool", tool_call_id="call-late", tool_name="read_file"), hermes.row("user"), hermes.row("assistant")
    hermes.write(*rows[4:], between, late, answer)
    hermes.engine.ingest([*rows, late, answer])
    hermes.engine.on_turn_complete([*rows, late, answer], turn_id="1")
    rows += [late, answer, between, *(hermes.write(hermes.row("assistant", "[sent] the parcel is at the door")) if sent else ())]
    compared()
    load = hermes.loaded

    def loaded():
        out = [row for row in load() if row["message_uid"] != late["message_uid"]]
        out.insert(out.index(next(row for row in out if row["message_uid"] == result["message_uid"])) + 1,
                   {"role": "tool", "content": UNKNOWN, "tool_call_id": "call-late", "tool_name": "read_file"})
        return out

    monkeypatch.setattr(hermes, "loaded", loaded)
    if goes_on == "restart":
        hermes.close()
        hermes.open("one")
    rows += [*hermes.talk(), *hermes.talk()]
    hermes.new("two")
    assert sorted(hermes.stored("one")) == sorted(texts(rows))


@pytest.mark.parametrize("saved", [2, 3], ids=["no-result", "one-result"])
def test_a_call_whose_result_never_came_is_not_stored_again(tmp_path, monkeypatch, saved):
    """The process dies in a tool, and the comparison stores what there is while another chat is open. From then on Hermes
    shows its own notice for the result that is missing, without an id."""
    monkeypatch.setattr(escalation, "_call_llm_for_summary", lambda *_args, **_kwargs: "part " * 50)
    hermes = Hermes(tmp_path, leaf_chunk_tokens=9000, dynamic_leaf_chunk_max=9000, threshold_full_sweep_enabled=False, fresh_tail_count=4).open("one")
    hermes.more = " word" * 1000
    rows = [*hermes.talk(), *hermes.turn()[:saved]]
    call = rows[5]
    call["tool_calls"].append({**call["tool_calls"][0], "id": "call-lost"})
    hermes.write(*rows[4:], hermes.row("assistant", LOST))
    rows += [{"content": LOST}]
    hermes.close()
    load = hermes.loaded

    def loaded():
        out = load()
        at = max(i for i, row in enumerate(out) if row["message_uid"] in (call["message_uid"], rows[4 + saved - 1]["message_uid"])) + 1
        answered = {row.get("tool_call_id") for row in out}
        out[at:at] = [{"role": "tool", "content": UNKNOWN, "tool_call_id": lost["id"], "tool_name": "read_file"} for lost in call["tool_calls"] if lost["id"] not in answered]
        return out

    monkeypatch.setattr(hermes, "loaded", loaded)
    hermes.open("two")
    compared()
    hermes.open("one")
    for _ in range(3):
        rows += [*hermes.talk(), *hermes.talk()]
    assert hermes.stored("one") == texts(rows)
    before = hermes.loaded()
    after = hermes.engine.compress(deepcopy(before), current_tokens=count_messages_tokens(before), force=True)
    read = {store_id for _node, _tokens, store_id in hermes.engine._dag.get_leaf_sources_through("one", 10**9)}
    left = [text for store_id, text in enumerate(hermes.stored("one"), 1) if store_id not in read]
    assert len(after) < len(before) and read and all(any((text or "") in str(message["content"]) for message in after) for text in left)
    hermes.close()


@pytest.mark.parametrize("then", ["talk", "crash"])
def test_a_question_that_hermes_joined_with_our_summary_is_not_stored_again(tmp_path, monkeypatch, then):
    """After a compaction our summary is a row of Hermes, and as a user message it is joined with the question behind it."""
    monkeypatch.setattr(escalation, "_call_llm_for_summary", lambda *_args, **_kwargs: "part " * 50)
    hermes = Hermes(tmp_path, fresh_tail_count=4).open("one")
    hermes.more = " word" * 1000
    rows = [row for _ in range(8) for row in hermes.talk()]
    before = hermes.loaded()
    after = hermes.engine.compress(deepcopy(before), current_tokens=count_messages_tokens(before), force=True)
    assert after[0]["role"] == after[1]["role"] == "user" and "Recent Summary" in after[0]["content"], [(r["role"], r["content"][:40]) for r in after]
    hermes.db.execute("UPDATE messages SET active=0, compacted=1")
    hermes.write(*({**row, "message_uid": row.get("message_uid") or hermes.row("user")["message_uid"], "timestamp": row.get("timestamp") or 1.0} for row in after))
    if then == "crash":  # Hermes shows other words for the reply of the last turn afterwards, so the place in the list proves nothing
        rows += [*hermes.talk(), *hermes.write(hermes.row("user"), hermes.row("assistant", FAILED))]
        hermes.engine.ingest(hermes.loaded())
        hermes.db.execute("UPDATE messages SET content=? WHERE message_uid=?", (SHUTDOWN, rows[-1]["message_uid"]))
        hermes.close()
        hermes.open("one")
    rows += [*hermes.talk(), *hermes.talk()]
    hermes.new("two")
    assert hermes.stored("one") == texts(rows)
    hermes.close()


@pytest.mark.parametrize("sent", ["assistant", "user"], ids=["send", "cron"])
@pytest.mark.parametrize("then", ["talk", "new", "crash"])
@pytest.mark.parametrize("seen", [True, False], ids=["", "question-not-seen"])
def test_a_message_from_outside_into_a_turn_that_is_stopped_keeps_its_place(hermes, sent, then, seen):
    rows, before = [*hermes.talk(), *hermes.turn()[:3]], hermes.loaded()
    question, call, result = rows[4:]
    hermes.write(question)
    if seen:
        hermes.engine.ingest([*before, question])
    outside = hermes.row(sent, "[sent] the parcel is at the door")
    hermes.write(outside, call, result)
    hermes.engine.on_turn_complete([*before, question, call, result], turn_id="cut", interrupted=True)
    compared()
    rows = [*rows[:5], outside, call, result]
    if then == "crash":
        hermes.close()
        hermes.open("one")
    if then != "new":
        rows += [*hermes.talk(), *hermes.talk()]
    hermes.new("two")
    assert hermes.stored("one") == texts(rows)


def test_a_running_turn_of_another_process_is_left_alone(hermes):
    hermes.db.execute("INSERT INTO sessions(id, source, session_key) VALUES ('other','cli','other')")
    hermes.db.execute("INSERT INTO session_turn_leases VALUES ('other', ?)", (time.time() + 60,))
    rows = hermes.write(*hermes.turn()[:2], sid="other")
    hermes.talk()
    compared()
    assert hermes.stored("other") == []
    hermes.db.execute("DELETE FROM session_turn_leases")
    hermes.db.commit()
    hermes.talk()
    compared()
    assert hermes.stored("other") == texts(rows)


def test_nothing_from_before_the_first_start_comes_in(tmp_path):
    hermes = Hermes(tmp_path)
    hermes.db.execute("INSERT INTO sessions(id, source, session_key, ended_at) VALUES ('old','telegram','chat',1)")
    hermes.write(*hermes.turn(), sid="old")
    hermes.open("one")
    compared()
    hermes.talk()
    hermes.new("two")
    assert hermes.stored("old") == [] and len(hermes.stored("one")) == 4
    hermes.close()


@pytest.mark.parametrize("then", ["stop", "two-stops"])
@pytest.mark.parametrize("before", ["cut", "installed", "same-words", "joined"])
def test_the_first_turn_after_the_first_start_stands_behind_the_turn_before(tmp_path, before, then):
    """The version before did not store a turn that was cut; it waited for the next list. LCM-X can also be new to the chat."""
    hermes = Hermes(tmp_path).open("one")
    rows = [*hermes.talk()] if before != "installed" else [*hermes.write(*hermes.turn())]
    compared()
    if before == "joined":  # stored as one row, and only its first message by name
        rows += hermes.write(hermes.row("user"), hermes.row("user"))
        hermes.engine.ingest(hermes.loaded())
    rows += hermes.write(*([hermes.row("user", "ok")] if before == "same-words" else hermes.turn()[:3 if before != "joined" else 1]))
    if before == "same-words":
        rows += hermes.write(hermes.row("assistant"), hermes.row("user", "ok"), hermes.row("assistant"))
    hermes.engine._store.connection.execute("DELETE FROM metadata WHERE key LIKE 'host_compared:%'")
    if before == "joined":
        hermes.engine._store.connection.execute("DELETE FROM host_uid_bindings WHERE kind='part'")
    hermes.engine._store.connection.commit()
    hermes.close()
    hermes.open("one")
    compared()
    for _ in range(1 + (then == "two-stops")):
        rows += hermes.stopped(2)
        compared()
    rows += [*hermes.talk(), *hermes.talk()]
    hermes.new("two")
    stored = hermes.stored("one")
    if before == "joined":  # the version before stored them as one
        assert len([text for text in stored if rows[4]["content"] in text]) == len([text for text in stored if rows[5]["content"] in text]) == 1
    else:
        assert stored == texts(rows)
    hermes.close()


def nameless(rows):
    return [{key: value for key, value in row.items() if key != "message_uid"} for row in deepcopy(rows)]


@pytest.mark.parametrize("split", [False, True], ids=["in-place", "split"])
def test_a_list_without_ids_is_recognized_when_hermes_names_its_rows_later(hermes, split):
    """A row can get its id only when a compaction writes it, long after its list came; into a split chat Hermes writes it a
    second time, with another id and, for a tool result, another time. Its own summary among the rows is no message."""
    rows = [*hermes.turn(), *hermes.turn()]
    hermes.engine.ingest(nameless(rows))
    hermes.engine.on_turn_complete(nameless(rows), turn_id="1")
    compared()
    hermes.write(hermes.row("user", "[CONTEXT COMPACTION \u2014 REFERENCE ONLY] Earlier turns were compacted"), *rows, active=int(split))
    if split:
        hermes.db.execute("UPDATE sessions SET ended_at=1, end_reason='compression' WHERE id='one'")
        hermes.db.execute("INSERT INTO sessions(id, source, session_key, parent_session_id) VALUES ('two','telegram','chat','one')")
        hermes.write(*({**row, "message_uid": hermes.row("user")["message_uid"], "timestamp": row["timestamp"] + (row["role"] == "tool")}
                       for row in rows[2:]), sid="two")
    hermes.close()
    hermes.open("two" if split else "one")
    hermes.new("three")
    assert hermes.stored("one") == texts(rows) and hermes.stored("two") == []


def test_a_branch_that_nobody_used_keeps_its_copies(hermes):
    """/branch writes the chat a second time, for a chat of its own; a list would store it there too."""
    rows = [*hermes.talk(), *hermes.talk()]
    hermes.db.execute("UPDATE sessions SET ended_at=1, end_reason='branched' WHERE id='one'")
    hermes.db.execute("INSERT INTO sessions(id, source, session_key, parent_session_id, model_config) VALUES ('two','telegram','chat','one',?)",
                      (json.dumps({"_branched_from": "one"}),))
    hermes.write(*({**row, "message_uid": hermes.row("user")["message_uid"]} for row in rows), sid="two")
    hermes.new("three")
    assert hermes.stored("one") == hermes.stored("two") == texts(rows)


def test_old_rows_that_get_an_id_after_the_first_start_do_not_come_in(tmp_path):
    """A large store that comes from a Hermes without message ids gets them over several starts. A compaction before that
    names the copies it writes, and nothing else says that they are old rows."""
    hermes = Hermes(tmp_path)
    hermes.db.execute("INSERT INTO sessions(id, source, session_key) VALUES ('one','telegram','chat')")
    old = [*hermes.turn(), *hermes.turn()]
    hermes.write(*({**row, "message_uid": None} for row in old), sid="one")
    hermes.open("one")
    hermes.engine.ingest(nameless(old))
    compared()
    hermes.engine._store.connection.execute("DELETE FROM metadata WHERE key LIKE 'host_compared:%'")  # an older LCM-X stored them
    hermes.engine._store.connection.commit()
    hermes.close()
    hermes.open("one")
    compared()
    hermes.db.execute("UPDATE messages SET active=0, compacted=1 WHERE session_id='one'")
    kept = [{**row, "timestamp": row["timestamp"] + (row["role"] == "tool")} for row in old[2:]]
    hermes.write(*kept)
    rows = [*old, *hermes.talk()]
    hermes.new("two")
    assert hermes.stored("one") == texts(rows)


def test_the_same_words_from_before_the_first_start_do_not_hide_a_lost_question(hermes):
    rows = [hermes.row("user", "ok"), hermes.row("assistant")]
    hermes.write(*rows)
    hermes.engine.ingest(nameless(rows))
    hermes.engine.on_turn_complete(nameless(rows), turn_id="1")
    compared()
    hermes.engine._store.connection.execute("DELETE FROM metadata WHERE key LIKE 'host_compared:%'")  # an older LCM-X stored them
    hermes.engine._store.connection.commit()
    hermes.close()
    hermes.open("one")
    hermes.write(hermes.row("user", "ok"))
    hermes.engine.on_turn_complete(hermes.loaded(), turn_id="2", interrupted=True)
    hermes.new("two")
    assert hermes.stored("one") == [*texts(rows), "ok"]


def test_an_earlier_database_that_is_put_back_is_compared_from_its_newest_row(tmp_path):
    hermes = Hermes(tmp_path, journal="DELETE").open("one")
    compared()
    hermes.talk()
    hermes.db.close()
    shutil.copy(tmp_path / "state.db", tmp_path / "backup.db")
    hermes.db = sqlite3.connect(tmp_path / "state.db")
    hermes.db.execute("INSERT INTO sessions(id, source, session_key) VALUES ('other','telegram','other')")
    hermes.write(*(hermes.row("user") for _ in range(host_compare._FEW + 50)), sid="other")
    hermes.talk()
    compared()
    assert hermes.state()["through"] > host_compare._FEW
    hermes.close()
    hermes.db.close()
    shutil.copy(tmp_path / "backup.db", tmp_path / "state.db")
    hermes.db = sqlite3.connect(tmp_path / "state.db")
    hermes.open("one")
    compared()
    assert hermes.state()["through"] == 4
    cut = hermes.stopped(1)
    hermes.new("two")
    assert hermes.stored("one")[-1:] == texts(cut)
    hermes.close()


@pytest.mark.parametrize("setting", ["ignore_session_patterns", "stateless_session_patterns"])
def test_a_chat_that_is_kept_out_stays_out_under_every_name(tmp_path, setting):
    """Hermes can name the place of a chat differently from what the engine is told ("local" and "gui" for its app)."""
    hermes = Hermes(tmp_path, **{setting: ["gui*"]}).open("private", platform="gui", source="local")
    compared()
    hermes.stopped(1)
    hermes.close()
    hermes.open("one")
    hermes.talk()
    compared()
    assert hermes.stored("private") == [] and len(hermes.stored("one")) == 4
    hermes.close()


def test_an_ordinary_turn_opens_no_second_engine_and_writes_nothing(hermes, monkeypatch):
    opened, start, before = [], LCMEngine.__init__, hermes.state()
    monkeypatch.setattr(LCMEngine, "__init__", lambda self, *args, **more: (opened.append(1), start(self, *args, **more))[1])
    for _ in range(10):
        hermes.talk()
        compared()
    assert not opened and hermes.state() == before
    hermes.stopped(1)
    compared()
    assert opened == [1] and hermes.state()["through"] == 41


def test_a_question_that_another_process_noted_meanwhile_is_not_forgotten(hermes, tmp_path):
    """Two Hermes processes on one LCM-X database: while the first one stores what it found, the second one gets further
    and notes the open turn of its chat. Then it is killed."""
    hermes.db.execute("INSERT INTO sessions(id, source, session_key, ended_at) VALUES ('other','cli','other',1)")
    rows, lost = hermes.talk(), hermes.write(*hermes.turn(), sid="other")
    engine = hermes.engine
    args = (engine._config, engine._hermes_home, str(engine._db_path.resolve()), str(tmp_path / "state.db"), 200_000, set())

    def the_first_ones_engine(**more):
        rows.extend(hermes.write(hermes.row("user")))
        host_compare._compare_all(LCMEngine, *args)
        assert hermes.state() == {"begin": 0, "through": 9, "stored": 0, "open": {"one": 9}}
        return LCMEngine(**more)

    host_compare._compare_all(the_first_ones_engine, *args)
    hermes.close()
    hermes.open("one")
    hermes.new("two")
    assert hermes.stored("one") == texts(rows) and hermes.stored("other") == texts(lost)


def test_a_failure_is_one_warning_without_a_messages_text(hermes, monkeypatch, caplog):
    def broken(*_args):
        raise ValueError("[secret] text")

    caplog.set_level(logging.DEBUG)
    with monkeypatch.context() as patch:
        patch.setattr(host_compare, "_missing", broken)
        for _ in range(3):
            hermes.stopped(1)
            compared()
    said = [record for record in caplog.records if "comparison with Hermes" in record.getMessage()]
    assert [record.levelname for record in said] == ["WARNING", "DEBUG", "DEBUG"] and "secret" not in caplog.text
    hermes.new("two")
    assert len(hermes.stored("one")) == 3


@pytest.mark.parametrize("off", ["uid", "recovery", "no-database", "old-hermes"])
def test_where_it_does_nothing(tmp_path, monkeypatch, off):
    if off == "uid":
        monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "off")
    hermes = Hermes(tmp_path, **{"host_row_recovery_enabled": True} if off == "recovery" else {})
    if off == "old-hermes":
        hermes.db.execute("DROP TABLE session_turn_leases")
        hermes.db.commit()
    if off == "no-database":
        monkeypatch.setattr(LCMEngine, "_state_db_path", lambda *_args: tmp_path / "none" / "state.db")
    hermes.open("one")
    compared()
    rows = hermes.talk()
    monkeypatch.setattr(host_compare, "_store_rows", lambda *_args: pytest.fail("a row was taken from Hermes"))
    hermes.stopped(1)
    hermes.new("two")
    assert hermes.stored("one") == texts(rows)
    assert hermes.engine._host_taken_back([1, 2, 3]) == set()
    hermes.close()


@pytest.mark.parametrize("absorbed", [True, False], ids=["names-joined-rows", "older-hermes"])
def test_which_rows_were_taken_back(tmp_path, absorbed):
    """Hermes 1.1.0 keeps the own row of a message that it joined with another one: /retry switches it off, but its words
    are still in the chat, inside the joined row."""
    hermes = Hermes(tmp_path, absorbed).open("one")
    compared()
    # number, active, compacted, kind, the rows joined into it, taken back?
    cases = [(1, 1, 0, None, (), False), (2, 0, 0, None, (), True), (3, 0, 1, None, (), False), (4, 0, 1, "content_refused", (), True),
             (5, 0, 0, None, (), not absorbed), (6, 1, 0, None, (5,), False), (7, 0, 0, None, (), True), (8, 0, 0, None, (7,), True),
             (9, 0, 0, None, (), not absorbed), (10, 0, 1, None, (9, 99), False)]
    rows = [hermes.row("assistant") for _ in cases]
    for row, (_number, active, compacted, kind, joined, _back) in zip(rows, cases):
        hermes.write(row, active=active, kind=kind)
        hermes.db.execute("UPDATE messages SET compacted=? WHERE message_uid=?", (compacted, row["message_uid"]))
        if absorbed and joined:
            hermes.db.execute("UPDATE messages SET absorbed_message_uids=? WHERE message_uid=?",
                              (json.dumps([f"{number:032x}" for number in joined]), row["message_uid"]))
    hermes.db.commit()
    store = hermes.engine._store
    ids = store.append_batch("one", rows, source="telegram", conversation_id="chat")
    store.add_host_uid_bindings(hermes.engine._host_uid_lineage_key()[0], [(store_id, row["message_uid"], "canonical", "stored_new") for store_id, row in zip(ids, rows)])
    back = hermes.engine._host_taken_back(ids)
    assert {number: store_id in back for store_id, (number, *_rest) in zip(ids, cases)} == {number: gone for number, *_rest, gone in cases}
    hermes.close()


@pytest.mark.parametrize("then", ["stop", "crash"])
@pytest.mark.parametrize("gone", ["undo", "refused"])
def test_a_compaction_goes_on_after_one_that_was_cut(hermes, monkeypatch, gone, then):
    """#3802: what Hermes took back or refused stays stored between the messages of the chat, and no summary holds it."""
    class Cut(BaseException):
        pass

    prompts, calls = [], [2]

    def summary(prompt, *_args, **_kwargs):
        if not calls[0]:
            raise Cut
        calls[0] -= 1
        prompts.append(prompt)
        return "part " * 900

    monkeypatch.setattr(escalation, "_call_llm_for_summary", summary)
    hermes.more = " word" * 3000
    hermes.talk()
    away = [row["content"].split()[0] for row in (hermes.talk() if gone == "undo" else hermes.refused()) if row["role"] != "tool"]
    if gone == "undo":
        hermes.undo()
    while not hermes.engine.should_compress(size := count_messages_tokens(hermes.loaded())):
        hermes.talk()
        compared()
    with pytest.raises(Cut):
        hermes.engine.compress(hermes.loaded(), current_tokens=size)
    if then == "crash":
        hermes.close()
        hermes.open("one")
        compared()
    calls[0] = 99
    after = hermes.engine.compress(hermes.loaded(), current_tokens=size)
    assert count_messages_tokens(after) < size * 0.7, hermes.engine._last_compression_noop_reason
    assert not [text for text in away if any(text in prompt for prompt in prompts)]
    assert all(text in "".join(hermes.stored("one")) for text in away)


@pytest.mark.parametrize("mode", ["shadow", "on"])
@pytest.mark.parametrize("budget", [8500, 9500, 10500, 11500, 12500, 13500])
@pytest.mark.parametrize("joined", ["sent", "sent-twice", "sent-stored-late", "questions"])
def test_a_joined_message_goes_into_a_summary_with_all_its_rows_or_not_at_all(tmp_path, monkeypatch, joined, budget, mode):
    """Hermes shows sent messages and the call after them, or questions without an answer, as one message; its rows are stored
    one by one. What a compaction takes out of the list is in a summary, also when the summary ends beside such a message."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    monkeypatch.setattr(escalation, "_call_llm_for_summary", lambda *_args, **_kwargs: "part " * 50)
    hermes = Hermes(tmp_path, leaf_chunk_tokens=budget, dynamic_leaf_chunk_max=budget, threshold_full_sweep_enabled=False, fresh_tail_count=4).open("one")
    hermes.more = " word" * 1000
    hermes.talk()
    if joined == "questions":
        parts = [*hermes.stopped(1), *hermes.stopped(1), *hermes.talk()[:1]]
    else:
        (question, call, result, _answer), before = hermes.turn(), hermes.loaded()
        parts = [*(hermes.row("assistant", "[sent] the parcel is at the door" + hermes.more) for _ in range(1 + (joined == "sent-twice"))), {**call, "content": ""}]
        if joined == "sent-stored-late":  # the list of the turn came first, without the message that was sent into it
            hermes.engine.ingest([*before, question, parts[-1], result])
        hermes.write(question, *parts, result)
        hermes.engine.on_turn_complete([*before, question, parts[-1], result], turn_id="cut", interrupted=True)
    compared()
    for _ in range(4):
        hermes.talk()
        compared()
    store, names, before = hermes.engine._store, {row["message_uid"] for row in parts}, hermes.loaded()
    assert len(hermes.stored("one")) == hermes.db.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
    after = hermes.engine.compress(deepcopy(before), current_tokens=count_messages_tokens(before), force=True)
    held = store.host_uid_bindings_for(hermes.engine._host_uid_lineage_key()[0], names)
    rows = {store_id for ids in held.values() for store_id, _kind in ids}
    read = {store_id for _node, _tokens, store_id in hermes.engine._dag.get_leaf_sources_through("one", 10**9)}
    shown = any(names & {message.get("message_uid"), *message.get("_absorbed_message_uids", ())} for message in after)
    assert len(after) < len(before) and len(rows) == len(parts)
    assert (rows <= read, shown) in ((True, False), (False, True)) and (rows <= read or not rows & read)
    left = [row for store_id, row in store.get_batch(list(range(1, len(hermes.stored("one")) + 1))).items() if store_id not in read]
    assert all(any((row["content"] or "") in str(message["content"]) for message in after) for row in left)
    hermes.close()


@pytest.mark.parametrize("seed", range(40))
def test_random_chats_keep_every_message_once(tmp_path, seed):
    """Any order of what a person does. After /new every row that Hermes wrote is stored, and none twice."""
    dice, hermes = random.Random(seed), Hermes(tmp_path).open("s0")
    compared()
    played, back = [], set()
    for step in range(dice.randint(6, 14)):
        what = dice.choice(["talk", "talk", "talk", "stop", "undo", "refused", "sent", "new", "crash", "restart"])
        played.append(what)
        if what == "talk":
            hermes.talk(dice.randint(0, 2))
        elif what == "stop":
            hermes.stopped(dice.randint(1, 3))
        elif what == "undo":
            back.update(hermes.undo())
        elif what == "refused":
            back.add(hermes.refused()[0]["message_uid"])
        elif what == "sent":
            hermes.write(hermes.row("assistant"))
        elif what == "new":
            hermes.new(f"s{step + 1}")
        else:
            if what == "crash":
                hermes.write(*hermes.turn()[:dice.randint(1, 3)])
            hermes.close()
            hermes.open(hermes.sid)
        if dice.random() < 0.7:
            compared()
    hermes.new("end")
    written = [(sid, content) for sid, content in hermes.db.execute("SELECT session_id, content FROM messages")]
    kept = "\n".join(content for (content,) in hermes.engine._store.connection.execute("SELECT content FROM messages"))
    wrong = {content: kept.count(content.split()[0]) for _sid, content in written if kept.count(content.split()[0]) != 1}
    assert not wrong, (played, wrong)
    names = dict(hermes.engine._store.connection.execute("SELECT store_id, uid FROM host_uid_bindings WHERE kind='canonical'"))
    for sid in {sid for sid, _content in written}:
        hermes.open(sid)
        ids = [row[0] for row in hermes.engine._store.connection.execute("SELECT store_id FROM messages WHERE session_id=?", (sid,))]
        assert {names[store_id] for store_id in hermes.engine._host_taken_back(ids)} == back & {names.get(store_id) for store_id in ids}, played
    hermes.close()
