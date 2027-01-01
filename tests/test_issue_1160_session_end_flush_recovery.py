"""#1160: real Hermes lifecycle recovery after the bounded end flush skips.

Uses the real-host interpreter discovery/PluginManager fixture pattern from
test_real_plugin_manager_identity; no host or engine lifecycle methods are faked.
The CLI and agent share a local writer. The gateway case drives the real /new handler. The pending tail models
an interrupted turn: Hermes has persisted it, but post_llm_call has not ingested it.
"""

import json
from pathlib import Path
import sqlite3
import subprocess
import textwrap

import pytest

from tests.test_real_plugin_manager_identity import _hermes_python


HERMES = _hermes_python()
REPO_ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(HERMES is None, reason="no real Hermes runtime available")

_PROBE = textwrap.dedent(r'''
    import io, json, logging, os, socket, sqlite3
    from pathlib import Path
    from unittest.mock import patch

    def blocked(*args, **kwargs):
        raise OSError("network blocked by #1160 probe")
    socket.socket.connect = blocked
    socket.create_connection = blocked
    socket.getaddrinfo = blocked
    log = io.StringIO()
    logging.getLogger().addHandler(logging.StreamHandler(log))
    logging.getLogger().setLevel(logging.INFO)
    from hermes_cli import plugins as P
    P.discover_plugins(force=True)
    from cli import HermesCLI
    from run_agent import AIAgent
    from hermes_state import SessionDB
    home = Path(os.environ["HERMES_HOME"])
    mode = os.environ["PROBE_MODE"]
    history = [
        {"role": "user", "content": "stored question", "timestamp": 1760000001.0},
        {"role": "assistant", "content": "stored answer", "timestamp": 1760000002.0},
        {"role": "user", "content": "pending question", "timestamp": 1760000003.0},
        {"role": "assistant", "content": "pending answer", "timestamp": 1760000004.0},
    ]
    cli = HermesCLI(model="test/model", api_key="synthetic-test-key", provider="openrouter",
                    base_url="https://openrouter.ai/api/v1", toolsets=[])
    # A gateway-backed CLI queues writes to a separate process. Give both sides the real local store instead.
    db = cli._session_db = SessionDB(db_path=home / "state.db")
    if not hasattr(db, "get_resume_conversations"):
        from agent.agent_init_session import stand_in_interface
        from hermes_cli.gateway_session_store import SurfaceLabelReader
        reader = SurfaceLabelReader(stand_in_interface(db))
        db.get_resume_conversations = reader.get_resume_conversations
        db.assert_resume_safe = reader.assert_resume_safe
    if mode == "resume-process":
        cli.session_id = (home / "original-id").read_text()
    sid = cli.session_id
    def make_agent(session):
        with patch("agent.process_bootstrap.OpenAI"):
            return AIAgent(
                api_key="synthetic-test-key", base_url="https://openrouter.ai/api/v1",
                model="test/model", quiet_mode=True, session_db=db, session_id=session,
                skip_context_files=True, skip_memory=True, skip_background_review=True,
                enabled_toolsets=[], platform="cli",
            )

    agent = make_agent(sid)
    cli.agent = agent
    agent._ensure_db_session()
    engine = agent.context_compressor
    assert engine.name == "lcm-x"

    def stored(session_id):
        return [(r["store_id"], r["role"], r["content"])
                for r in engine._store.get_session_messages(session_id)]

    def post_turn(messages):
        # Same real PluginManager hook fixture as the compaction/identity tests.
        P.invoke_hook("post_llm_call", session_id=agent.session_id,
                      context_compressor=engine, conversation_history=messages,
                      platform="cli", model="test/model")

    def later_turn():
        previous = list(cli.conversation_history)
        cli.conversation_history += [
            {"role": "user", "content": "later question"},
            {"role": "assistant", "content": "later answer"},
        ]
        agent._flush_messages_to_session_db(cli.conversation_history,
                                           conversation_history=previous)
        post_turn(cli.conversation_history)

    def gateway_new():
        import asyncio, threading
        from types import SimpleNamespace as NS
        from unittest.mock import AsyncMock, MagicMock
        from gateway.config import Platform
        from gateway.run import GatewayRunner

        # Play the route and an idle gateway around the real cached agent, teardown and plugin hooks.
        key = "agent:main:local:dm:777"
        source = NS(platform=Platform.LOCAL, user_id="777", chat_id="777", profile=None)
        event = NS(source=source, accept_interrupt=MagicMock(), get_command_args=lambda: "")
        runner = object.__new__(GatewayRunner)
        runner._agent_cache, runner._agent_cache_lock = {key: (agent, None)}, threading.Lock()
        runner._session_key_for_source = lambda source: key
        runner._hm_stop_owner_turn = AsyncMock()
        runner._invalidate_session_run_generation = runner._release_running_agent_state = MagicMock()
        runner._clear_conversation_scope = MagicMock()
        runner._reset_notice_session_info = runner._telegram_topic_new_header = lambda source: ""
        runner._is_telegram_topic_lane = lambda source: False
        runner._deliver_session_end_messages = AsyncMock()
        runner.hooks = NS(emit=AsyncMock())
        runner.session_store = MagicMock()
        runner.session_store._entries = {key: NS(session_id=sid)}
        runner.session_store._profile_home_for_key.return_value = home
        runner._sessions = {}
        runner.session_store.reset_session.return_value = NS(session_id="fresh-session")
        agent._session_messages = history
        asyncio.run(runner._handle_reset_command(event))
        runner.session_store.reset_session.assert_called_once_with(key)
        assert key not in runner._agent_cache
        return runner.session_store.reset_session.return_value.session_id

    if mode == "resume-process":
        assert cli._load_resumed_history_late()
        loaded = [(m["role"], m["content"]) for m in cli.conversation_history]
        before = stored(sid)
        later_turn()
        post_turn(cli.conversation_history)
        result = {"loaded": loaded, "before": before, "after": stored(sid)}
    else:
        (home / "original-id").write_text(sid)
        cli.conversation_history = history
        assert agent._flush_messages_to_session_db(history)
        assert len(db.get_messages_as_conversation(sid)) == 4
        post_turn(history[:2])
        prefix = stored(sid)
        assert [(r, c) for _, r, c in prefix] == [(m["role"], m["content"]) for m in history[:2]]
        if mode == "resume":
            db.create_session(session_id="other-session", source="cli", model="test/model")
            db.append_message("other-session", "user", "other question")
            db.append_message("other-session", "assistant", "other answer")
        # The gateway runs the end hook (and the log handler that releases this lock) on a worker.
        locker = sqlite3.connect(str(engine._store.db_path), isolation_level=None, check_same_thread=mode != "gateway")
        locker.execute("BEGIN IMMEDIATE")
        skipped = []
        class ReleaseAfterSkip(logging.Handler):
            def emit(self, record):
                if "raw-message ingest skipped" in record.getMessage():
                    skipped.append(stored(sid))
                    locker.rollback()
        release = ReleaseAfterSkip()
        logging.getLogger().addHandler(release)
        try:
            # Release only once the real short timeout has failed the atomic append.
            # This lets the subsequent /new reset use its normal connection
            # timeout, without accidentally testing the reset-contention path.
            if mode == "gateway":
                fresh = gateway_new()
            elif mode == "new":
                cli.new_session(silent=True)
            elif mode == "resume":
                agent.commit_memory_session(history)
                cli._handle_resume_command("/resume other-session")
            else:
                agent.shutdown_memory_provider(history)
            assert skipped == [prefix]
            assert "operation=message_store.append_protected_batch" not in log.getvalue()
        finally:
            logging.getLogger().removeHandler(release)
            locker.rollback()
            locker.close()
        result = {"prefix": prefix, "after_skip": skipped[0],
                  "host": [(m["role"], m["content"]) for m in db.get_messages_as_conversation(sid)],
                  "warning": [line for line in log.getvalue().splitlines()
                              if "raw-message ingest skipped" in line]}
        if mode == "gateway":
            # A sibling engine's first bind retries the old batch. Inspect both sessions before shutdown.
            old = engine
            agent = make_agent(fresh)
            agent._ensure_db_session()
            engine = agent.context_compressor
            assert engine.name == "lcm-x" and engine is not old and fresh != sid
            cli.conversation_history = []
            later_turn()
            result["after_other_work"], result["fresh"] = stored(sid), stored(fresh)
            old.shutdown()
        if mode in ("new", "resume"):
            assert cli.session_id != sid
            later_turn()
            result["after_other_work"] = stored(sid)
            cli._handle_resume_command("/resume " + sid)
            assert cli.session_id == sid
            result["after_bind_back"] = stored(sid)
            later_turn()
            post_turn(cli.conversation_history)
            result["after_resume_back"] = stored(sid)
    if mode != "exit-only":
        engine.shutdown()
    print("ISSUE1160=" + json.dumps(result))
''')


@pytest.fixture(scope="module")
def real_host(tmp_path_factory):
    """Load this worktree through real Hermes with a fresh, isolated profile."""
    tmp_path = tmp_path_factory.mktemp("issue1160-real-host")
    home = tmp_path / "hermes-home"
    (home / "plugins").mkdir(parents=True)
    (home / "plugins" / "hermes-lcm-x").symlink_to(REPO_ROOT)
    (home / "config.yaml").write_text(
        "plugins:\n  enabled: [hermes-lcm-x]\ncontext:\n  engine: lcm-x\n"
        "model:\n  default: test/model\n  provider: openrouter\n"
        "lcm:\n  embeddings_enabled: false\n  temporal_rollups_enabled: false\n"
    )
    python, src = HERMES
    results = {}

    def run(mode):
        if mode in results:
            return results[mode]
        completed = subprocess.run(
            [python, "-c", _PROBE], cwd=tmp_path,
            env={
                "HOME": str(tmp_path / "home"), "PATH": "/usr/bin:/bin",
                "HERMES_HOME": str(home), "PYTHONPATH": src,
                "PYTHONDONTWRITEBYTECODE": "1", "HERMES_DISABLE_LAZY_INSTALLS": "1",
                "OPENROUTER_API_KEY": "synthetic-test-key", "PROBE_MODE": mode,
            }, capture_output=True, text=True, timeout=60, check=False,
        )
        (tmp_path / f"{mode}.stdout.txt").write_text(completed.stdout)
        (tmp_path / f"{mode}.stderr.txt").write_text(completed.stderr)
        assert completed.returncode == 0, completed.stderr[-6000:] + completed.stdout[-2000:]
        result = json.loads(next(line.removeprefix("ISSUE1160=")
                                 for line in completed.stdout.splitlines() if line.startswith("ISSUE1160=")))
        if mode in ("exit", "exit-only"):
            # Inspect after the child exited, using a new read-only connection.
            sid = (home / "original-id").read_text()
            with sqlite3.connect(f"file:{home / 'lcm.db'}?mode=ro", uri=True) as conn:
                result["after_process_exit"] = conn.execute(
                    "SELECT store_id, role, content FROM messages WHERE session_id=? ORDER BY store_id", (sid,),
                ).fetchall()
        (tmp_path / f"{mode}.result.json").write_text(json.dumps(result, indent=2))
        results[mode] = result
        return result

    return run


def _pairs(rows):
    return [(role, content) for _, role, content in rows]


EXPECTED = [("user", "stored question"), ("assistant", "stored answer"),
            ("user", "pending question"), ("assistant", "pending answer")]
LATER = [("user", "later question"), ("assistant", "later answer")]


@pytest.mark.parametrize("switch", ["new", "resume"])
def test_same_process_other_session_work_recovers_skipped_tail(real_host, switch):
    """Required recovery oracle: another session's work must not strand the tail."""
    result = real_host(switch)
    assert [tuple(row) for row in result["host"]] == EXPECTED
    assert _pairs(result["after_other_work"]) == EXPECTED, result


@pytest.mark.parametrize("switch", ["new", "resume"])
def test_same_process_resume_back_recovers_exactly_once_in_order(real_host, switch):
    result = real_host(switch)
    assert _pairs(result["after_bind_back"]) == EXPECTED  # the pending tail was already retried
    assert _pairs(result["after_resume_back"]) == EXPECTED + LATER
    assert result["after_resume_back"][:2] == result["prefix"]


def test_fresh_process_resume_recovers_exactly_once_in_order(real_host):
    original = real_host("exit")
    result = real_host("resume-process")
    assert [tuple(row) for row in result["loaded"]] == EXPECTED
    assert _pairs(result["before"]) == EXPECTED
    assert result["before"][:2] == original["prefix"]
    assert _pairs(result["after"]) == EXPECTED + LATER
    assert result["after"][:2] == original["prefix"]


def test_process_exit_without_resume_retains_tail_in_lcm_store(real_host):
    """I1 oracle: Hermes retaining a copy is not LCM-X storing the occurrence."""
    result = real_host("exit")
    assert [tuple(row) for row in result["host"]] == EXPECTED  # no global transcript deletion
    assert _pairs(result["after_process_exit"]) == EXPECTED, result


def test_atexit_without_explicit_engine_shutdown_retains_tail(real_host):
    result = real_host("exit-only")
    assert _pairs(result["after_process_exit"]) == EXPECTED


def test_gateway_new_recovers_the_interrupted_turn_once(real_host):
    result = real_host("gateway")
    assert [tuple(row) for row in result["host"]] == EXPECTED
    assert result["after_skip"] == result["prefix"] == result["after_other_work"][:2]
    assert _pairs(result["after_other_work"]) == EXPECTED
    assert _pairs(result["fresh"]) == LATER
