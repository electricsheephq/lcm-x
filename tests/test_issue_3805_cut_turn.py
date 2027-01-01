"""#3805. A stopped turn can be the last list this engine will ever see (I1, I2, I8)."""

import json
import sqlite3
import threading
import time
from contextlib import closing

import pytest
from agent.context_engine import ContextEngine

from hermes_lcm import host_uid_emit
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.tools import lcm_grep

pytestmark = pytest.mark.issue(3805)


@pytest.mark.parametrize("cut", ["new", "stop", "kill"])
@pytest.mark.parametrize("rounds", [0, 1])
def test_search_from_the_new_chat_finds_the_cut_turn_once(chat, cut, rounds):
    turn = chat.turn("marigold", rounds)
    chat.write(turn)
    if cut != "kill":
        chat.stop(turn)
    chat.open("two")
    chat.finish("marigold")
    hits = chat.search("marigold")
    assert sorted(hit["session_id"] for hit in hits) == ["one", "two"]
    if rounds:
        assert [hit["session_id"] for hit in chat.search("turquoise")] == ["one"]
    chat.open("one")
    assert [row["content"] for row in chat.stored()][:len(turn)] == [row["content"] for row in turn]
    assert [row["observed_at"] for row in chat.stored()][:len(turn)] == [row["timestamp"] for row in turn]
    chat.engine.ingest([*turn, chat.row("assistant", "interrupted"), *chat.turn("again", 0)])
    assert sum(row["content"] == "marigold" for row in chat.stored()) == 1


# The host rows and tool shape follow the #3819 fixture, with a new agent on each bind.
class Chat:
    def __init__(self, home):
        self.home, self.engine, self.number = home, None, 0
        self.db = sqlite3.connect(home / "state.db")
        self.db.executescript("""
            CREATE TABLE sessions(id TEXT PRIMARY KEY, source TEXT, parent_session_id TEXT, ended_at REAL,
                end_reason TEXT, model_config TEXT, session_key TEXT);
            CREATE TABLE messages(id INTEGER PRIMARY KEY, session_id TEXT, role TEXT, content TEXT, tool_call_id TEXT,
                tool_calls TEXT, tool_name TEXT, timestamp REAL, active INTEGER DEFAULT 1, compacted INTEGER DEFAULT 0,
                _compressed_summary INTEGER, display_kind TEXT, message_uid TEXT);
            CREATE INDEX by_session ON messages(session_id);
        """)
        self.open("one")

    def open(self, sid, key="chat"):
        if self.engine:
            self.engine.shutdown()
        self.db.execute("INSERT OR IGNORE INTO sessions(id,source,session_key) VALUES (?,'telegram',?)", (sid, key))
        self.db.commit()
        self.sid = sid
        config = LCMConfig(database_path=str(self.home / "lcm.db"), embeddings_enabled=False,
                           temporal_rollups_enabled=False)
        self.engine = LCMEngine(config=config, hermes_home=str(self.home))
        self.engine.on_session_start(sid, platform="telegram", context_length=128_000, conversation_id=key)

    def row(self, role, content, **fields):
        self.number += 1
        return dict(role=role, content=content, message_uid=f"{self.number:032x}",
                    timestamp=1_800_000_000.0 + self.number, **fields)

    def turn(self, text, rounds):
        rows = [self.row("user", text)]
        for i in range(rounds):
            call = dict(id=f"call-{self.number}", type="function", function=dict(name="read_file", arguments="{}"))
            rows.append(self.row("assistant", f"checking {i}", tool_calls=[call]))
            rows.append(self.row("tool", f"turquoise {i}", tool_call_id=call["id"], tool_name="read_file"))
        return rows

    def write(self, rows):
        for row in rows:
            self.db.execute(
                "INSERT INTO messages(session_id,role,content,tool_call_id,tool_calls,tool_name,timestamp,message_uid) "
                "VALUES (?,?,?,?,?,?,?,?)", (self.sid, row["role"], row["content"], row.get("tool_call_id"),
                json.dumps(row["tool_calls"]) if row.get("tool_calls") else None, row.get("tool_name"),
                row["timestamp"], row["message_uid"]))
        self.db.commit()

    def finish(self, text, before=()):
        rows = [*self.turn(text, 0), self.row("assistant", "answer")]
        self.write(rows)
        self.engine.ingest([*before, *rows])
        return rows

    def stop(self, rows):
        self.engine.on_turn_complete(rows, interrupted=True, turn_id=str(self.number))

    def undo(self, rows):
        self.db.executemany("UPDATE messages SET active=0 WHERE session_id=? AND message_uid=?",
                            [(self.sid, row["message_uid"]) for row in rows])
        self.db.commit()

    def stored(self):
        return self.engine._store.get_session_messages(self.sid)

    def search(self, word):
        scope = dict(query=word, session_scope="all", conversation_id="chat")
        return json.loads(lcm_grep(scope, engine=self.engine))["results"]


@pytest.fixture
def chat(tmp_path, monkeypatch):
    monkeypatch.delenv("LCM_HOST_MESSAGE_UID", raising=False)
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", True)
    monkeypatch.setattr(ContextEngine, "on_turn_complete", lambda *a, **k: None, raising=False)
    made = Chat(tmp_path)
    yield made
    made.engine.shutdown()
    made.db.close()


def test_only_the_missing_rounds_after_compaction_are_added(chat):
    before = chat.finish("first")
    turn = chat.turn("cutneedle", 4)
    chat.write(turn)
    chat.engine.ingest(before + turn[:3])  # the prefix saved by compaction
    chat.stop(turn[3:])  # the old list is no longer a prefix of this one
    chat.open("two")
    assert [r["content"] for r in chat.engine._store.get_session_messages("one")] == [
        r["content"] for r in before + turn]


def test_a_different_topic_cannot_adopt_the_cut_turn(chat):
    turn = chat.turn("marigold", 1)
    chat.write(turn)
    chat.stop(turn)
    chat.open("two", "other")
    assert not chat.search("marigold")
    chat.open("three")
    assert len(chat.search("marigold")) == 1


def test_a_continuing_turn_can_still_join_the_two_questions(chat):
    turn = chat.turn("marigold", 0)
    chat.write(turn)
    chat.stop(turn)
    chat.open("one")
    assert not chat.stored()
    chat.engine.ingest([{**turn[0], "content": "marigold\n\nagain"}, chat.row("assistant", "answer")])
    assert [r["content"] for r in chat.stored()] == ["marigold\n\nagain", "answer"]


def test_a_reused_uid_does_not_hide_different_words(chat):
    before = chat.finish("first")
    turn = chat.turn("marigold", 0)
    turn[0]["message_uid"] = before[0]["message_uid"]
    chat.write(turn)
    chat.stop(before + turn)
    chat.open("two")
    assert len(chat.search("marigold")) == len(chat.search("first")) == 1


@pytest.mark.parametrize("cut", ["stop", "kill"])
@pytest.mark.parametrize("again", [False, True])
def test_undo_leaves_only_the_live_question_in_search_and_summaries(chat, monkeypatch, cut, again):
    from hermes_lcm import escalation
    from hermes_lcm.tokens import count_messages_tokens

    prompts = []

    def summary(prompt, *args, **kwargs):
        prompts.append(prompt)
        return "summary " * 80

    monkeypatch.setattr(escalation, "_call_llm_for_summary", summary)
    before = chat.finish("first")
    turn = chat.turn("marigold", 1)
    chat.write(turn)
    if cut == "stop":
        chat.stop(turn)  # No matching prefix for the interrupted callback to ingest.
    assert len(chat.stored()) == len(before)
    chat.undo(turn)
    chat.open("two")
    assert not chat.search("marigold") and not chat.search("turquoise")
    chat.open("one")
    assert [r["content"] for r in chat.stored()] == ["first", "answer"]
    live = chat.finish("marigold" if again else "different", before)
    view = before + live
    for i in range(22):
        view += [chat.row("user", f"question {i}" + " word" * 2500),
                 chat.row("assistant", f"answer {i}" + " work" * 2500)]
    chat.engine.ingest(view)
    size = count_messages_tokens(view)
    after = chat.engine.compress(view, current_tokens=size)
    assert prompts and after and count_messages_tokens(after) < size
    assert any("marigold" in p for p in prompts) == again
    assert all("turquoise" not in p for p in prompts)
    assert any("Summary (" in str(m.get("content")) for m in after)
    assert [m["content"] for m in after[-2:]] == [m["content"] for m in view[-2:]]
    leaves = [node for node in chat.engine._dag.get_session_nodes("one") if node.source_type == "messages"]
    covered = {sid for node in leaves for sid in node.source_ids}
    assert [r["content"] for r in chat.stored()] == [r["content"] for r in view]
    assert all(r["store_id"] in covered for r in chat.stored()[:4])
    assert len(chat.search("marigold")) == int(again)


@pytest.mark.parametrize("rounds", [48, 205])
def test_a_long_turn_keeps_the_question_and_complete_rounds_in_order(chat, rounds):
    turn = chat.turn("marigold", rounds)
    chat.write(turn)
    chat.stop(turn)
    chat.open("two")
    rows = chat.engine._store.get_session_messages("one")
    assert [r["content"] for r in rows] == [r["content"] for r in turn[:399]]


@pytest.mark.parametrize("extra_results, kept", [(1, 400), (2, 397)])
def test_parallel_calls_at_the_read_limit_are_kept_together(chat, extra_results, kept):
    turn = chat.turn("marigold", 199)
    calls = turn[-2]["tool_calls"]
    for i in range(extra_results):
        calls.append({**calls[0], "id": f"extra-{i}"})
        turn.append(chat.row("tool", f"extra result {i}", tool_call_id=calls[-1]["id"], tool_name="read_file"))
    chat.write(turn)
    chat.open("two")
    rows = chat.engine._store.get_session_messages("one")
    assert [r["content"] for r in rows] == [r["content"] for r in turn[:kept]]


def test_slow_protection_never_leaves_a_payload_without_its_row(chat, monkeypatch):
    from hermes_lcm import unended_catchup

    turn = chat.turn("marigold", 1)
    turn[-1]["content"] = "turquoise tool result " * 3000
    chat.write(turn)
    protect = unended_catchup.protect_messages_for_ingest

    def slow(*args, **kwargs):
        result = protect(*args, **kwargs)
        time.sleep(0.21)
        return result

    monkeypatch.setattr(unended_catchup, "protect_messages_for_ingest", slow)
    chat.open("two")
    rows = chat.engine._store.get_session_messages("one")
    (payload,) = chat.home.rglob("*.json")
    assert len(rows) == 3 and payload.name in rows[-1]["content"]


def test_rebinding_the_same_session_skips_the_host_read(chat, monkeypatch):
    chat.write(chat.turn("marigold", 0))
    monkeypatch.setattr(chat.engine, "_state_db_path", lambda: pytest.fail("unnecessary host read"))
    chat.engine._recover_cut_turn("chat")
    assert not chat.stored()


def test_a_busy_host_never_blocks_the_new_chat(chat, monkeypatch):
    chat.write(chat.turn("marigold", 1))
    monkeypatch.setattr(chat.engine, "_session_id", "two")
    chat.db.execute("BEGIN EXCLUSIVE")
    try:
        start = time.monotonic()
        chat.engine._recover_cut_turn("chat")
        assert time.monotonic() - start < 0.05
        assert not chat.stored()
    finally:
        chat.db.rollback()


def test_slow_tokenizer_load_leaves_the_store_writable(chat, monkeypatch):
    from hermes_lcm import tokens

    chat.write(chat.turn("cold tokenizer question", 0))
    writes = []

    def slow_load():
        time.sleep(1)
        with closing(sqlite3.connect(chat.home / "lcm.db", timeout=0)) as writer:
            writer.execute("BEGIN IMMEDIATE")
            writes.append(True)

    monkeypatch.setattr(tokens, "_encoder_ready", False)
    monkeypatch.setattr(tokens, "_encoder_thread", None)
    monkeypatch.setattr(tokens, "_encoder", None)
    monkeypatch.setattr(tokens, "_load_encoder", slow_load)
    chat.open("two")
    assert writes == [True]
    assert len(chat.search("cold")) == 1


@pytest.mark.parametrize("release_ms", [300, None], ids=["300ms", "next-start"])
def test_a_busy_store_still_gets_the_question(chat, monkeypatch, release_ms):
    from hermes_lcm.tokens import _get_encoder

    _get_encoder()
    chat.write(chat.turn("marigold", 0))
    append = LCMEngine._append_cut_suffix

    def contend(engine, *args):
        with closing(sqlite3.connect(chat.home / "lcm.db", check_same_thread=False)) as writer:
            writer.execute("BEGIN IMMEDIATE")
            if release_ms is None:
                return append(engine, *args)
            release = threading.Timer(release_ms / 1000, writer.rollback)
            release.start()
            try:
                append(engine, *args)
            finally:
                release.join()

    with monkeypatch.context() as patch:
        patch.setattr(LCMEngine, "_append_cut_suffix", contend)
        chat.open("two")
    if release_ms is None:
        assert not chat.search("marigold")
        chat.write(chat.turn("daffodil", 0))
        chat.open("other", "different")
        assert not chat.search("marigold")
        chat.open("three")
        assert [hit["session_id"] for hit in chat.search("daffodil")] == ["two"]
    assert [hit["session_id"] for hit in chat.search("marigold")] == ["one"]


def test_three_unanswered_questions_are_recovered_in_order(chat):
    before = chat.finish("first")
    turns = [row for question in ("marigold", "second thought", "third thought") for row in chat.turn(question, 1)]
    chat.write(turns)
    chat.open("two")
    saved = chat.engine._store.get_session_messages("one")
    assert [r["content"] for r in saved] == [r["content"] for r in before + turns]


def test_a_busy_or_missing_host_is_optional(chat, monkeypatch):
    monkeypatch.setattr(LCMEngine, "_state_db_path", lambda *a, **k: chat.home / "missing")
    chat.open("two")
    chat.finish("marigold")
    assert len(chat.search("marigold")) == 1


def test_resume_brings_its_own_crash_notice_once(chat, monkeypatch):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "off")
    turn = chat.turn("marigold", 4)
    notice = chat.row("assistant", "An earlier request in this chat was interrupted before Hermes finished it.")
    chat.write(turn + [notice])
    chat.db.execute("UPDATE messages SET display_kind='failed_turn' WHERE message_uid=?", (notice["message_uid"],))
    chat.db.commit()
    chat.open("two")
    assert len(chat.search("marigold")) == 1
    chat.open("one")
    # Hermes rebuilds this display message without its original identity on resume.
    assert [r["content"] for r in chat.stored()] == [r["content"] for r in turn]
    chat.finish("again", turn + [dict(role="assistant", content=notice["content"])])
    assert [r["content"] for r in chat.stored()].count(notice["content"]) == 1


@pytest.mark.parametrize("notice", [None, "Operation interrupted: waiting for model response",
                                    "Hermes restarted before it finished your last message."])
def test_two_unanswered_questions_are_found_once_in_order(chat, notice):
    before = chat.finish("first")
    turns = []
    for question in ("marigold", "second thought"):
        turn = chat.turn(question, int(bool(notice)))
        if notice:
            turn.append(chat.row("assistant", notice))
        chat.write(turn)
        turns.extend(turn)
        if notice and notice.startswith("Hermes"):
            chat.db.execute("UPDATE messages SET display_kind='failed_turn' WHERE content=?", (notice,))
            chat.db.commit()
            chat.open("one")
        else:
            chat.stop(turn)
    assert len(chat.stored()) == len(before)
    chat.open("two")
    for word in ("marigold", "second"):
        assert [hit["session_id"] for hit in chat.search(word)] == ["one"]
    saved = chat.engine._store.get_session_messages("one")
    assert [r["content"] for r in saved if r["content"] != notice] == [
        r["content"] for r in before + turns if r["content"] != notice]
