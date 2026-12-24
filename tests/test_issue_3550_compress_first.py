"""#3550: ``/compress``, or Hermes' clean-up before a turn, is the first thing LCM-X sees of a chat.

Hermes builds a helper agent with only the memory tool for both. LCM-X took that tool list for the background memory
review, stepped aside and stored nothing. ``tests/test_real_host_compress_first.py`` plays the same with a real Hermes.
"""

import sqlite3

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
                   "started_at REAL, ended_at REAL, model_config TEXT)")
        db.executemany("INSERT INTO sessions VALUES (?, ?, ?, 1, NULL, '{}')", rows)


@pytest.fixture
def engines(tmp_path, monkeypatch):
    monkeypatch.setattr(engine_module, "summarize_with_escalation", lambda *args, **kwargs: (
        "The two went through the records.\nExpand for details about: the records", 1))
    made = []

    def make(**config):
        made.append(LCMEngine(config=LCMConfig(database_path=str(tmp_path / "home" / "lcm.db"), **config),
                              hermes_home=str(tmp_path / "home")))
        return made[-1]

    host_rows(tmp_path / "home", ("chat", "telegram", None), ("branch", "telegram", "chat"))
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


@pytest.mark.parametrize("toolsets", [("skills",), ("memory",), ("terminal", "memory")])
@pytest.mark.parametrize("act", ["compress", "turn"])
def test_the_background_review_and_the_curator_are_still_skipped(engines, toolsets, act):
    """Hermes marks both once they are built; which tools they have doesn't matter."""
    engine = engines()
    agent = HostAgent(engine, "helper", platform="curator", toolsets=toolsets)
    agent._memory_write_origin = "background_review"
    getattr(agent, act)(chat(160))
    assert stored(engine, "helper") == [] and engine._dag.get_session_node_count("helper") == 0
