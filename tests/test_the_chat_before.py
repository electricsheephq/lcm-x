"""Which chat came before this one: ``lcm_recall`` prefers its messages, and ``lcm_recent`` shows its days.

LCM-X notes it when a chat ends. That note can be missing: Hermes was killed, or the store was busy for the 0.05 seconds that the
end of a chat waits. The next new chat then took an older one for the chat before (2 of 534 end-to-end runs on GitHub).
"""
import sqlite3
import time

import pytest

from hermes_lcm import recent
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
        def busy(*_args, **_more):
            raise sqlite3.OperationalError("database is locked")
        monkeypatch.setattr(type(engine._lifecycle), "finalize_session", busy)
    if end != "killed":
        try:
            engine.on_session_end("garden", _talk("garden"))
        except sqlite3.OperationalError:  # Hermes logs it and goes on
            pass
    monkeypatch.undo()
    if process == "a new one":
        engine = None if end == "killed" else engine.shutdown()
    engine = _open(tmp_path, "later", engine)
    assert recent._recent_conversation_scope_session_ids(engine) == ["later", "garden"]


def test_the_open_chat_hands_on_how_far_it_was_read(tmp_path):
    """It goes on from there when it is opened again, as after an end that was noted."""
    engine = _open(tmp_path, "garden")
    engine._lifecycle.advance_frontier(CONVERSATION, "garden", 2)
    engine = _open(tmp_path, "later")
    row = _row(engine)
    assert (row.last_finalized_session_id, row.last_finalized_frontier_store_id, row.current_session_id) == ("garden", 2, "later")
    assert row.last_finalized_at and row.last_rollover_at


def test_a_chat_that_is_bound_again_is_not_its_own_chat_before(tmp_path):
    engine = _open(tmp_path, "garden")
    engine.on_session_end("garden", _talk("garden"))
    _open(tmp_path, "party", engine)
    before = _row(engine)
    engine = _open(tmp_path, "party")
    assert _row(engine).last_finalized_session_id == before.last_finalized_session_id == "garden"


def test_a_chat_that_comes_back_keeps_its_own_note(tmp_path):
    engine = _open(tmp_path, "garden")
    engine._lifecycle.advance_frontier(CONVERSATION, "garden", 2)
    engine.on_session_end("garden", _talk("garden"))
    note = _row(engine).last_finalized_session_id, _row(engine).last_finalized_frontier_store_id
    _open(tmp_path, "party", engine)
    engine = _open(tmp_path, "garden")
    assert (_row(engine).last_finalized_session_id, _row(engine).last_finalized_frontier_store_id) == note
    assert note[0] == "garden"
