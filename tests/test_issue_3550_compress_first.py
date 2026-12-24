"""#3550: ``/compress``, or Hermes' clean-up before a turn, is the first thing LCM-X sees of a chat.

Hermes builds a helper agent with only the memory tool for both. LCM-X took that tool list for the background memory
review, stepped aside and stored nothing. ``tests/test_real_host_compress_first.py`` plays the same with a real Hermes.
"""

import sqlite3
import threading

import pytest

from hermes_lcm import engine as engine_module
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine

KEY = "agent:main:telegram:dm:777"


class HostAgent:
    """What an agent carries when it calls the engine, as Hermes 1.0.3 to 1.1.0 leave it."""

    def __init__(self, engine, session_id, *, platform=None, key=None, toolsets=("memory",)):
        self.context_compressor, self.session_id, self.platform = engine, session_id, platform
        self.enabled_toolsets, self.log_prefix, self._parent_session_id = list(toolsets), "", None
        self._memory_write_origin, self._memory_write_context = "assistant_tool", "foreground"
        self._subagent_id = self._parent_subagent_id = None
        self._delegate_depth = 0
        engine.on_session_start(session_id, platform=platform or "cli", conversation_id=key, context_length=200_000)

    def compress(self, rows):
        return self.context_compressor.compress(rows, current_tokens=100_000, force=True)

    def turn(self, rows):
        self.context_compressor.ingest(rows)

    def close(self, rows):
        self.context_compressor.on_session_end(self.session_id, rows)


def helper(engine, session_id, how):
    if how == "manual":
        agent = HostAgent(engine, session_id, platform="telegram", key=KEY)
    else:  # the clean-up names neither the platform nor the chat's key
        agent = HostAgent(engine, session_id)
    agent.platform = "gateway_hygiene"  # stamped once the agent is built
    return agent


def chat(count, tag="old", start=1_700_000_000):
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": f"{tag}-{i} " + "amber birch cedar delta " * 50,
             "timestamp": start + i} for i in range(count)]


def host_rows(home, *rows):
    home.mkdir(exist_ok=True)
    with sqlite3.connect(home / "state.db") as db:
        db.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, source TEXT NOT NULL, parent_session_id TEXT, "
                   "started_at REAL, ended_at REAL, model_config TEXT, created_source TEXT, "
                   "session_key TEXT)")
        db.executemany("INSERT INTO sessions VALUES (?, ?, ?, 1, NULL, '{}', ?, ?)", rows)


@pytest.fixture
def engines(tmp_path, monkeypatch):
    monkeypatch.setattr(engine_module, "summarize_with_escalation", lambda *args, **kwargs: (
        "The two went through the records.\nExpand for details about: the records", 1))
    made = []

    def make(**config):
        made.append(LCMEngine(config=LCMConfig(database_path=str(tmp_path / "home" / "lcm.db"), **config),
                              hermes_home=str(tmp_path / "home")))
        return made[-1]

    host_rows(tmp_path / "home", ("chat", "telegram", None, "telegram", KEY), ("branch", "telegram", "chat", "telegram", KEY),
              ("app", "local", None, "desktop", None), ("new-app", "gui", None, None, None),
              ("old-app", "local", None, None, None), ("tool", "tool", None, "tool", None),
              ("card", "local", None, "kanban", None))
    yield make
    for engine in made:
        engine.shutdown()


def stored(engine, session_id):
    return [row["content"].split()[0] for row in engine._store.get_session_messages(session_id)]


def tags(rows):
    return [row["content"].split()[0] for row in rows]


@pytest.mark.parametrize("how", ["manual", "clean-up"])
def test_a_chat_older_than_the_installation_is_stored_then_compacted(engines, how):
    rows = chat(160)
    engine = engines()
    agent = helper(engine, "chat", how)
    result = agent.compress(rows)
    assert stored(engine, "chat") == tags(rows)
    assert engine._dag.get_session_node_count("chat") > 0
    assert len(result) < len(rows) and engine._last_compression_status == "compacted"
    assert {row["source"] for row in engine._store.get_session_messages("chat")} == {"telegram"}
    agent.close(result)

    new = [*result, *chat(2, "new", 1_700_001_000)]
    live = HostAgent(engines(), "chat", platform="telegram", key=KEY, toolsets=("terminal", "file"))
    live.turn(new)
    assert stored(engine, "chat") == [*tags(rows), "new-0", "new-1"]  # each once, in order


def in_place(engine, how):
    """What Hermes tells the helper's engine after it has committed the shorter list."""
    engine.on_session_start("chat", boundary_reason="compression", old_session_id="chat", platform="gateway_hygiene",
                            conversation_id=KEY if how == "manual" else None)


@pytest.mark.parametrize("how", ["manual", "clean-up"])
def test_a_turn_during_the_first_compaction_is_stored_once(engines, monkeypatch, how):
    """Hermes holds a turn for 10 seconds. A slower helper goes on beside it and commits its shorter list later."""
    rows, new, more = chat(160), chat(2, "new", 1_700_001_000), chat(2, "more", 1_700_002_000)
    calls, beside = [], []

    def slow(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            turn = threading.Thread(target=lambda: HostAgent(
                engines(), "chat", platform="telegram", key=KEY, toolsets=("terminal",)).turn([*rows, *new]))
            turn.start()
            turn.join(30)
            beside.append((turn.is_alive(), sorted(stored(engine, "chat"))))
        return "The two went through the records.\nExpand for details about: the records", 1

    monkeypatch.setattr(engine_module, "summarize_with_escalation", slow)
    engine = engines()
    agent = helper(engine, "chat", how)
    result = agent.compress(rows)
    assert beside == [(False, sorted([*tags(rows), *tags(new)]))]  # stored while the helper worked, not by the turn below
    in_place(engine, how)
    agent.close(result)
    HostAgent(engines(), "chat", platform="telegram", key=KEY, toolsets=("terminal",)).turn([*result, *new, *more])
    assert sorted(stored(engine, "chat")) == sorted([*tags(rows), *tags(new), *tags(more)])


def test_a_later_clean_up_finds_the_chat_again(engines):
    rows = chat(160)
    first = engines()
    agent = helper(first, "chat", "clean-up")
    view = agent.compress(rows)
    in_place(first, "clean-up")
    agent.close(view)
    view = [*view, *chat(160, "new", 1_700_001_000)]
    live = HostAgent(engines(), "chat", platform="telegram", key=KEY, toolsets=("terminal", "file"))
    live.turn(view)
    live.close(view)
    second = engines()
    result = helper(second, "chat", "clean-up").compress(view)
    assert second._conversation_id == KEY and second._session_platform == "telegram"
    assert stored(second, "chat") == [*tags(rows), *(f"new-{i}" for i in range(160))]
    assert len(result) < len(view)
    used = [i for node in second._dag.get_session_nodes("chat") if node.source_type == "messages" for i in node.source_ids]
    assert len(used) == len(set(used))  # no message is summarised twice


def test_a_compress_without_a_loaded_agent_works_after_the_clean_up(engines):
    """That route (#3506) names only the session, so the helper may not leave a second position open."""
    first = engines()
    agent = helper(first, "chat", "clean-up")
    view = agent.compress(chat(160))
    in_place(first, "clean-up")
    agent.close(view)
    view = [*view, *chat(160, "new", 1_700_001_000)]
    live = HostAgent(engines(), "chat", platform="telegram", key=KEY, toolsets=("terminal", "file"))
    live.turn(view)
    live.close(view)
    cold = engines()
    cold.bind_session_state(session_id="chat")
    result = cold.compress(view, current_tokens=100_000, force=True)
    assert cold._conversation_id == KEY and len(result) < len(view), cold._last_compression_noop_reason
    assert len(stored(cold, "chat")) == 320


def test_a_helper_of_a_stored_chat_follows_an_exclusion_added_later(engines):
    HostAgent(engines(), "chat", platform="telegram", key=KEY, toolsets=("terminal",)).turn(chat(160))
    engine = engines(ignore_session_patterns=["telegram"])
    helper(engine, "chat", "clean-up").compress([*chat(160), *chat(20, "new", 1_700_001_000)])
    assert len(stored(engine, "chat")) == 160


def test_excluding_the_terminal_does_not_exclude_the_clean_up_of_another_chat(engines):
    engine = engines(ignore_session_patterns=["cli"])
    helper(engine, "chat", "clean-up").compress(chat(160))
    assert len(stored(engine, "chat")) == 160


@pytest.mark.parametrize("session_id", ["tool", "card"])
def test_what_runs_as_a_terminal_chat_is_excluded_as_one(engines, session_id):
    engine = engines(ignore_session_patterns=["cli"])
    helper(engine, session_id, "clean-up").compress(chat(160))
    assert stored(engine, session_id) == []


def fail_once(engine, monkeypatch, home, failure):
    """Hermes' database is away, or lacks the row, or the bind fails; the returned call ends it."""
    if failure == "no file":
        (home / "state.db").rename(home / "away.db")
        return lambda: (home / "away.db").rename(home / "state.db")
    if failure == "no row":
        def rename(old, new):
            with sqlite3.connect(home / "state.db") as db:
                db.execute("UPDATE sessions SET id = ? WHERE id = ?", (new, old))
        rename("chat", "other")
        return lambda: rename("other", "chat")

    def bind(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")
    monkeypatch.setattr(engine._lifecycle, "bind_session", bind)
    return lambda: monkeypatch.delattr(engine._lifecycle, "bind_session")


@pytest.mark.parametrize("failure", ["no file", "no row", "bind"])
@pytest.mark.parametrize("first", ["compress", "turn"])
@pytest.mark.parametrize("excluded", [True, False])
def test_a_chat_that_could_not_be_read_is_left_alone_until_the_next_call(
        engines, tmp_path, monkeypatch, failure, first, excluded):
    rows = chat(160)
    engine = engines(ignore_session_patterns=["telegram"] if excluded else [])
    agent = helper(engine, "chat", "clean-up")
    end = fail_once(engine, monkeypatch, tmp_path / "home", failure)
    getattr(agent, first)(rows)
    assert stored(engine, "chat") == [] and engine._dag.get_session_node_count("chat") == 0
    end()
    agent.compress(rows)
    assert stored(engine, "chat") == ([] if excluded else tags(rows))
    assert {row["conversation_id"] for row in engine._store.get_session_messages("chat")} == (set() if excluded else {KEY})
    assert engine._session_platform == "telegram" and engine._conversation_id == KEY


def test_a_helper_that_never_learns_its_chat_stores_nothing_when_it_ends(engines, tmp_path, monkeypatch):
    engine = engines()
    agent = helper(engine, "chat", "clean-up")
    fail_once(engine, monkeypatch, tmp_path / "home", "no file")
    agent.close(agent.compress(chat(160)))
    assert stored(engine, "chat") == []


def test_an_older_hermes_without_the_created_source_column(engines, tmp_path):
    with sqlite3.connect(tmp_path / "home" / "state.db") as db:
        db.execute("ALTER TABLE sessions DROP COLUMN created_source")
    engine = engines()
    helper(engine, "chat", "clean-up").compress(chat(160))
    assert len(stored(engine, "chat")) == 160 and engine._conversation_id == KEY
    out = engines(ignore_session_patterns=["desktop"])
    helper(out, "app", "clean-up").compress(chat(160))
    assert stored(out, "app") == []


def test_only_the_clean_ups_helper_takes_the_platform_from_hermes(engines):
    """A chat from another surface that goes on in the terminal is a terminal chat, also with few tools."""
    engine = engines(ignore_session_patterns=["telegram"])
    HostAgent(engine, "chat", toolsets=("skills",)).turn(chat(4))
    assert engine._session_platform == "cli" and len(stored(engine, "chat")) == 4


def test_a_branch_is_stored_then_compacted(engines):
    parent = engines()
    HostAgent(parent, "chat", platform="telegram", key=KEY, toolsets=("terminal", "file")).turn(chat(160))
    rows = [*chat(160), *chat(20, "branch", 1_700_001_000)]
    engine = engines()
    result = helper(engine, "branch", "manual").compress(rows)
    assert stored(engine, "branch") == tags(rows) and stored(engine, "chat") == tags(rows[:160])
    assert engine._dag.get_session_node_count("branch") > 0 and len(result) < len(rows)


@pytest.mark.parametrize("pattern", ["ignore_session_patterns", "stateless_session_patterns"])
@pytest.mark.parametrize("how", ["manual", "clean-up"])
def test_a_chat_that_the_person_excluded_stays_out(engines, how, pattern):
    engine = engines(**{pattern: ["telegram"]})
    helper(engine, "chat", how).compress(chat(160))
    assert stored(engine, "chat") == [] and engine._dag.get_session_node_count("chat") == 0


@pytest.mark.parametrize("session_id", ["app", "new-app", "old-app"])
def test_an_excluded_desktop_chat_stays_out_of_the_clean_up(engines, session_id):
    """Hermes keeps the person's own chats as "local" and their surface in ``created_source``, which old rows lack."""
    engine = engines(ignore_session_patterns=["desktop"])
    helper(engine, session_id, "clean-up").compress(chat(160))
    assert stored(engine, session_id) == []
    other = engines(ignore_session_patterns=["telegram"])
    helper(other, session_id, "clean-up").compress(chat(160))
    assert len(stored(other, session_id)) == 160


@pytest.mark.parametrize("toolsets", [("skills",), ("memory",), ("terminal", "memory")])
@pytest.mark.parametrize("act", ["compress", "turn"])
def test_the_background_review_and_the_curator_are_still_skipped(engines, toolsets, act):
    """Hermes marks both once they are built; which tools they have doesn't matter."""
    engine = engines()
    agent = HostAgent(engine, "helper", platform="curator", toolsets=toolsets)
    agent._memory_write_origin = "background_review"
    getattr(agent, act)(chat(160))
    assert stored(engine, "helper") == [] and engine._dag.get_session_node_count("helper") == 0
