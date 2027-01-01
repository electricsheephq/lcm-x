"""#1675: Hermes detaches the engine of a fork (background review, /btw). It then stores nothing and stays detached,
whatever Hermes calls on it with the id of the chat the fork came from."""

import logging
import sqlite3
import sys
from types import ModuleType

import pytest

from hermes_lcm import leaf_prep, maintenance_scheduler
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.engine_registry import resolve_active_lcm_engine, use_lcm_engine
from hermes_lcm.session_patterns import compile_session_patterns
from hermes_lcm.store import MessageStore

CHAT, FORK = "chat", "fork-own-id"


def rows(tag, count):
    return [{"role": role, "content": f"{tag} {role} {n} " + "amber birch cedar " * 20}
            for n in range(count) for role in ("user", "assistant")]


def store(path):
    """Every table of the store, its rows as text."""
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
        names = [name for name, in db.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")]
        return {name: [repr(row) for row in db.execute(f'SELECT * FROM "{name}"')] for name in names}


def position(engine):
    return (engine.bound_session_id, engine.current_session_id, engine.current_conversation_id, engine._ingest_cursor,
            engine._last_compacted_store_id, engine.compression_count, engine._detached)


@pytest.fixture
def native(monkeypatch):
    """Hermes' own compressor: one summary and the last two rows."""
    made = []

    class ContextCompressor:
        compression_count = 0

        def __init__(self, **kwargs):
            self.sizes, self.preparation_held = [kwargs["config_context_length"]], []
            made.append(self)

        def update_model(self, **kwargs):
            self.sizes.append(kwargs["context_length"])

        def on_session_start(self, session_id, **kwargs):
            self.session_id = session_id

        def on_session_end(self, session_id, messages):
            pass

        def on_session_reset(self):
            pass

        def compress(self, messages, **kwargs):
            self.preparation_held.append(leaf_prep._LEAF_PREP._compressing)
            self.compression_count += 1
            return [{"role": "user", "content": "summary by Hermes"}, *messages[-2:]]

    module = ModuleType("agent.context_compressor")
    module.ContextCompressor = ContextCompressor
    monkeypatch.setitem(sys.modules, "agent.context_compressor", module)
    return made


@pytest.fixture
def chat(tmp_path, native):
    """The engine of a chat in the middle of a turn, with work prepared for it."""
    engine = LCMEngine(config=LCMConfig(database_path=str(tmp_path / "lcm.db"), embeddings_enabled=False,
                                        background_leaf_prep_enabled=True, fresh_tail_count=2, leaf_chunk_tokens=64),
                       hermes_home=str(tmp_path / "home"))
    engine.update_model("test/model", 20_000)
    engine.on_session_start(CHAT, platform="telegram", conversation_id="conversation")
    engine.ingest(rows("chat", 4))
    worker, key = leaf_prep._LEAF_PREP, (str(engine._store.db_path), "conversation")
    worker.engine_opened(engine, key[0])
    worker.mark_turn(CHAT, "turn", active=True)
    worker._cache[key] = ["prepared"]
    yield engine
    worker._cache.pop(key, None)
    worker.mark_turn(CHAT)
    engine.shutdown()


@pytest.fixture
def fork(chat):
    """As Hermes builds it: an engine of its own, started under a new id, and then detached."""
    engine = chat.clone_for_agent()
    engine.on_session_start(FORK, platform="telegram")
    leaf_prep._LEAF_PREP.engine_opened(engine, str(engine._store.db_path))
    engine.bind_session_state(session_db=None, session_id="")
    yield engine
    engine.shutdown()


CALLS = {
    "start": lambda e: e.on_session_start(CHAT, platform="telegram", conversation_id="conversation"),
    "start-after-compaction": lambda e: e.on_session_start(
        CHAT, boundary_reason="compression", old_session_id=CHAT, platform="telegram", conversation_id=None),
    "start-inside-the-turn-hook": lambda e: use_lcm_engine(
        e, lambda engine: engine._on_session_start_unlocked(CHAT, platform="telegram"), timeout=None),
    "end": lambda e: e.on_session_end(CHAT, rows("chat", 4) + rows("review", 2)),
    "end-of-its-own-id": lambda e: e.on_session_end(FORK, rows("review", 2)),
    "reset": lambda e: e.on_session_reset(),
    "bind": lambda e: e.bind_session_state(object(), CHAT),
    "carry-over": lambda e: e.carry_over_new_session_context(CHAT, "next"),
    "update_model": lambda e: e.update_model("other/model", 30_000),
    "turn-complete": lambda e: e.on_turn_complete(rows("review", 3), usage={}, turn_id="turn"),
    "turn-noted": lambda e: e.note_turn_complete(),
    "turn-interrupted": lambda e: e.on_turn_complete(rows("review", 3), usage={}, turn_id="turn", interrupted=True),
    "usage": lambda e: e.update_from_response({"prompt_tokens": 900, "completion_tokens": 9, "cache_read_tokens": 5}),
    "ingest": lambda e: e.ingest(rows("review", 3)),
    "preflight": lambda e: e.should_compress_preflight(rows("review", 3)),
    "should_compress": lambda e: e.should_compress(19_000),
    "compress": lambda e: e.compress(rows("review", 9), current_tokens=19_000, force=True),
    "refused-compaction": lambda e: e.record_rejected_compaction(),
    "tool": lambda e: e.handle_tool_call("lcm_grep", {"query": "amber", "session_scope": "all"}, messages=rows("review", 2)),
    "detach-again": lambda e: e.bind_session_state(session_db=None, session_id=""),
    "shutdown": lambda e: e.shutdown(),
}


@pytest.mark.parametrize("call", CALLS)
def test_no_call_binds_it_again_or_touches_the_chat(chat, fork, monkeypatch, caplog, call):
    started = []
    monkeypatch.setattr(LCMEngine, "_schedule_embedding_maintenance", lambda self: started.append("embedding"))
    monkeypatch.setattr(LCMEngine, "_schedule_rollup_maintenance", lambda self, scope: started.append("rollup"))
    monkeypatch.setattr(LCMEngine, "_enqueue_unended_catchup", lambda self, *args: started.append("catch-up"))
    monkeypatch.setattr(LCMEngine, "_enqueue_host_row_recovery", lambda self, *args: started.append("recovery"))
    monkeypatch.setattr(MessageStore, "_index_after_turn", lambda self: started.append("index"))
    for scheduler in (maintenance_scheduler._EMBEDDING_MAINTENANCE_SCHEDULER, maintenance_scheduler._ROLLUP_MAINTENANCE_SCHEDULER):
        stop = scheduler.retire_owner
        monkeypatch.setattr(scheduler, "retire_owner", lambda owner, *args, _stop=stop, **kwargs: (
            started.append("stopped") if owner in (chat._embedding_maintenance_owner, chat._rollup_maintenance_owner) else None,
            _stop(owner, *args, **kwargs))[1])
    worker, path = leaf_prep._LEAF_PREP, chat._store.db_path

    def work():
        return dict(worker._turns), {key: list(value) for key, value in worker._cache.items()}, dict(worker._generations)

    before, handle = (store(path), position(chat), work()), getattr(fork, "_host_session_db", None)
    with caplog.at_level(logging.DEBUG):
        CALLS[call](fork)
    for _ in range(2):  # right after the call, and after the review went on
        assert (store(path), position(chat), work()) == before
        assert started == []
        assert fork._detached and fork._session_stateless and fork.bound_session_id == FORK
        assert getattr(fork, "_host_session_db", None) is handle and fork._pending_host_session_id != CHAT
        assert resolve_active_lcm_engine(session_id=CHAT) is chat
        if call == "shutdown":
            break
        fork.ingest(rows("review", 5))
        fork.update_from_response({"prompt_tokens": 950, "completion_tokens": 9})
    assert not [record for record in caplog.records if record.levelno >= logging.WARNING or record.exc_info]


def after_new(engine):
    engine.on_session_end(CHAT, rows("chat", 4))
    engine.on_session_reset()
    engine.on_session_start("next", platform="telegram", conversation_id="conversation")
    return engine


def first_store_failed(engine):
    """The very first list of the chat met a busy database: nothing is stored, and the next turn tries again."""
    engine.on_session_start("new-chat", platform="telegram")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(engine._store, "ingest_atomic", lambda **kwargs: (_ for _ in ()).throw(sqlite3.OperationalError("database is locked")))
        engine.ingest(rows("new", 1))
    return engine


def first_turn_stopped(engine):
    """The user stops the very first answer: Hermes has announced the turn, and nothing was stored yet."""
    engine.on_session_start("new-chat", platform="telegram")
    engine.note_turn_started()
    return engine


def restarted(engine):
    engine.on_session_start(CHAT, platform="telegram", conversation_id="conversation")
    return engine


def not_stored(engine):
    engine._compiled_stateless_session_patterns = compile_session_patterns(["quiet"])
    engine.on_session_start("quiet", platform="telegram")
    engine.ingest(rows("quiet", 1))
    return engine


@pytest.mark.parametrize("living", [
    lambda chat: chat, after_new, lambda chat: first_turn_stopped(chat.clone_for_agent()),
    lambda chat: first_store_failed(chat.clone_for_agent()),
    lambda chat: restarted(chat.clone_for_agent()), lambda chat: not_stored(chat.clone_for_agent()),
], ids=["stored", "after-new", "first-turn-stopped", "first-store-failed", "restarted-nothing-taken-in-yet", "a-chat-that-is-not-stored"])
def test_the_engine_of_a_living_chat_refuses_and_goes_on(chat, living):
    """No Hermes sends it there. If one ever does, the chat must not stop being stored without a word."""
    engine = living(chat)
    attributes, before = engine.__dict__.copy(), store(chat._store.db_path)
    with pytest.raises(NotImplementedError, match="cannot detach"):
        engine.bind_session_state(session_db=None, session_id="")
    assert engine.__dict__ == attributes and store(chat._store.db_path) == before
    session, bypassed = engine.bound_session_id, engine._session_stateless
    engine.ingest([*(rows("chat", 4) if session == CHAT else []), *rows("later", 1)])
    stored = [row["content"] for row in chat._store.get_session_messages(session)]
    assert bypassed or stored[-2:] == [row["content"] for row in rows("later", 1)]
    if engine is not chat:
        engine.shutdown()


def test_hermes_compressor_shortens_it_and_the_chats_preparation_goes_on(fork, native):
    view = rows("review", 30)
    assert fork.should_compress(fork.threshold_tokens) and not fork.should_compress(fork.threshold_tokens - 1)
    for count in (1, 2):
        view = fork.compress(view, current_tokens=fork.threshold_tokens + 1)
        assert [row["content"] for row in view][0] == "summary by Hermes" and len(view) == 3
        assert fork._last_compression_status == "host_fallback" and fork.compression_count == count
        view += rows("more", 5)
    assert len(native) == 1 and native[0].session_id == FORK
    assert native[0].preparation_held == [0, 0]  # the chat's own compactions hold it back, the fork's do not


def test_a_smaller_window_named_by_the_server_reaches_the_detached_engine(fork):
    class Review:  # the running fork, as Hermes marks it
        session_id, _parent_session_id, _memory_write_origin = CHAT, CHAT, "background_review"

        def overflow(self):
            fork.update_model("test/model", 10_000)

    before = fork.threshold_tokens
    Review().overflow()
    assert fork.context_length == 10_000 and fork.threshold_tokens < before


def test_the_detach_is_one_line_in_the_log_and_never_an_error(chat, caplog):
    engine = chat.clone_for_agent()
    engine.on_session_start(FORK, platform="telegram")
    caplog.clear()
    with caplog.at_level(logging.DEBUG):
        assert use_lcm_engine(engine, lambda e: e.bind_session_state(session_db=None, session_id="")).used
        engine.bind_session_state(session_db=None, session_id="")
    assert [(record.levelname, record.exc_info) for record in caplog.records] == [("INFO", None)]
    engine.shutdown()
    engine.bind_session_state(session_db=None, session_id="")
    unstarted = chat.clone_for_agent()
    unstarted.bind_session_state(session_db=None, session_id="")
    assert unstarted._detached and not unstarted.clone_for_agent()._detached and not chat._detached


@pytest.mark.parametrize("name,args", [
    ("lcm_grep", {"query": "amber"}), ("lcm_grep", {"query": "amber", "session_scope": "all"}),
    ("lcm_recall", {"query": "amber birch"}), ("lcm_describe", {}), ("lcm_load_session", {"session_id": CHAT}),
])
def test_its_tools_read_the_store_as_before(chat, name, args):
    answers = []
    for detach in (False, True):
        engine = chat.clone_for_agent()
        engine.on_session_start(FORK, platform="telegram")
        if detach:
            engine.bind_session_state(session_db=None, session_id="")
        answers.append(engine.handle_tool_call(name, args))
        engine.shutdown()
    assert answers[0] == answers[1] and "Unknown LCM tool" not in answers[0]
