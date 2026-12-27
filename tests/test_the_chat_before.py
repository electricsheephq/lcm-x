"""Which chat came before this one: ``lcm_recall`` prefers its messages, and ``lcm_recent`` shows its days.

LCM-X notes it when a chat ends. That note can be missing: Hermes was killed, or the store was busy for the 0.05 seconds that the
end of a chat waits. The next new chat then took an older one for the chat before (2 of 534 end-to-end runs on GitHub).
"""
import json
import sqlite3
import time

import pytest

from hermes_lcm import recent, tools
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine

CONVERSATION = "agent:main:telegram:dm:42"


def _open(path, session, engine=None):
    """Hermes makes an agent for the chat; without ``engine`` in a new process."""
    engine = engine or LCMEngine(config=LCMConfig(database_path=str(path / "lcm.db"), embeddings_enabled=False), hermes_home=str(path))
    engine.on_session_start(session, platform="telegram", conversation_id=CONVERSATION, context_length=200000, hermes_home=str(path))
    engine.ingest(_talk(session))
    return engine


def _talk(session):
    now = time.time()
    return [{"role": "user", "content": f"a word in {session}", "timestamp": now}, {"role": "assistant", "content": f"an answer in {session}"}]


def _row(engine):
    return engine._lifecycle.get_by_conversation(CONVERSATION)


@pytest.mark.parametrize("end", ["noted", "killed", "the store was busy"])
@pytest.mark.parametrize("process", ["the same", "a new one"])
def test_the_chat_before_is_the_one_that_was_open_last(tmp_path, monkeypatch, end, process):
    engine = _open(tmp_path, "garden")
    engine.on_session_end("garden", _talk("garden"))
    _open(tmp_path, "party", engine)
    engine.on_session_end("party", _talk("party"))
    _open(tmp_path, "garden", engine)  # /resume
    if end == "the store was busy":
        _lost(engine, "garden", monkeypatch)
    elif end == "noted":
        engine.on_session_end("garden", _talk("garden"))
    if process == "a new one":
        engine = None if end == "killed" else engine.shutdown()
    engine = _open(tmp_path, "later", engine)
    assert recent._recent_conversation_scope_session_ids(engine) == ["later", "garden"]


def _lost(engine, session, monkeypatch):
    """The chat ends, and the store is busy."""
    def busy(*_args, **_more):
        raise sqlite3.OperationalError("database is locked")
    with monkeypatch.context() as patch:
        patch.setattr(type(engine._lifecycle), "finalize_session", busy)
        try:
            engine.on_session_end(session, _talk(session))
        except sqlite3.OperationalError:  # Hermes logs it and goes on
            pass


def _evening(tmp_path, monkeypatch):
    """garden, party, back to garden, whose end is lost; then a new chat in a new process."""
    engine = _open(tmp_path, "garden")
    engine.on_session_end("garden", _talk("garden"))
    _open(tmp_path, "party", engine)
    engine.on_session_end("party", _talk("party"))
    _open(tmp_path, "garden", engine)
    _lost(engine, "garden", monkeypatch)
    return _open(tmp_path, "later")


def test_search_and_day_go_by_it(tmp_path, monkeypatch):
    engine = _evening(tmp_path, monkeypatch)
    hits = {hit["session_id"]: hit["score"] for hit in json.loads(tools.lcm_recall({"query": "a word in"}, engine=engine))["hits"]}
    assert hits["garden"] > 1.4 * hits["party"]
    section, = json.loads(tools.lcm_recent({"period": "today"}, engine=engine))["sections"]
    assert {call["session_id"] for call in section["uncovered"]["load_rest"]} == {"later", "garden"}


def test_the_row_of_the_conversation_stays_as_it_was(tmp_path, monkeypatch):
    """Other places read there up to which message a chat was read, and whose summaries go on."""
    engine = _evening(tmp_path, monkeypatch)
    row = _row(engine)
    assert (row.current_session_id, row.last_finalized_session_id) == ("later", "party")


def test_the_next_noted_end_counts_again(tmp_path, monkeypatch):
    engine = _evening(tmp_path, monkeypatch)
    engine.on_session_end("later", _talk("later"))
    _open(tmp_path, "newest", engine)
    assert recent._recent_conversation_scope_session_ids(engine) == ["newest", "later"]
    engine.on_session_end("newest", _talk("newest"))
    _open(tmp_path, "later", engine)  # Its note was about another evening.
    assert recent._recent_conversation_scope_session_ids(engine) == ["later", "newest"]


def test_a_chat_without_a_message_is_not_the_one_before(tmp_path):
    engine = _open(tmp_path, "garden")
    engine.on_session_end("garden", _talk("garden"))
    engine.on_session_start("empty", platform="telegram", conversation_id=CONVERSATION, context_length=200000, hermes_home=str(tmp_path))
    engine = _open(tmp_path, "later")
    assert recent._recent_conversation_scope_session_ids(engine) == ["later", "garden"]


def test_nothing_is_noted_when_every_end_was_or_when_a_chat_comes_back(tmp_path):
    engine = _open(tmp_path, "garden")
    engine.on_session_end("garden", _talk("garden"))
    _open(tmp_path, "party", engine)
    _open(tmp_path, "garden", engine)
    assert not engine._store.connection.execute("SELECT 1 FROM metadata WHERE key LIKE 'chat_before:%'").fetchone()


def test_a_chat_that_goes_on_in_another_room_brings_no_chat_of_the_first(tmp_path):
    engine = _open(tmp_path, "private")
    engine = _open(tmp_path, "moved")  # private ended without a note
    assert recent._recent_conversation_scope_session_ids(engine) == ["moved", "private"]
    engine.on_session_start("moved", platform="telegram", conversation_id="agent:main:telegram:group:7", context_length=200000, hermes_home=str(tmp_path))
    assert recent._recent_conversation_scope_session_ids(engine) == ["moved"]


def test_a_busy_store_holds_the_beginning_of_a_chat_up_for_a_moment_only(tmp_path, monkeypatch):
    """Then the answer is the one of before; the chat begins all the same."""
    engine = _open(tmp_path, "garden")
    engine.on_session_end("garden", _talk("garden"))
    _open(tmp_path, "party", engine)
    writer = sqlite3.connect(tmp_path / "lcm.db", isolation_level=None)
    note = type(engine._lifecycle)._note_chat_without_an_end
    took = []

    def busy(store, *args):
        writer.execute("BEGIN IMMEDIATE")
        began = time.monotonic()
        note(store, *args)
        took.append(time.monotonic() - began)
        writer.execute("ROLLBACK")

    monkeypatch.setattr(type(engine._lifecycle), "_note_chat_without_an_end", busy)
    engine = _open(tmp_path, "later")
    writer.close()
    assert took and took[0] < 5 and engine.current_session_id == "later"
    assert recent._recent_conversation_scope_session_ids(engine) == ["later", "garden"]


@pytest.mark.parametrize("other", [
    dict(platform="telegram", conversation_id="agent:main:telegram:dm:43"),  # another person
    dict(platform="telegram", conversation_id="agent:main:telegram:group:7"),
    dict(platform="desktop", conversation_id="agent:main:local:dm:window"),
    dict(platform="cli"), dict(platform="cron"), dict(platform="subagent"),
])
def test_a_chat_that_is_open_elsewhere_is_not_the_one_before(tmp_path, other):
    """Another person's, one at the computer, a scheduled job's and a helper's: each has a row of its own."""
    engine = _open(tmp_path, "garden")
    engine.on_session_end("garden", _talk("garden"))
    second = LCMEngine(config=LCMConfig(database_path=str(tmp_path / "lcm.db"), embeddings_enabled=False), hermes_home=str(tmp_path))
    second.on_session_start("elsewhere", context_length=200000, hermes_home=str(tmp_path), **other)
    second.ingest(_talk("elsewhere"))
    engine = _open(tmp_path, "later")
    assert recent._recent_conversation_scope_session_ids(engine) == ["later", "garden"]


def test_a_chat_left_open_long_ago_gives_way_to_the_next_closed_one(tmp_path):
    _open(tmp_path, "old")  # Hermes is killed
    for chat, before in (("first", "old"), ("second", "first"), ("third", "second")):
        engine = _open(tmp_path, chat)
        assert recent._recent_conversation_scope_session_ids(engine) == [chat, before]
        engine.on_session_end(chat, _talk(chat))
