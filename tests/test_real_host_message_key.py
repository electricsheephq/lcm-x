"""Record message keys across two turns in Hermes with a stand-in provider."""

import importlib.util
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from tests.test_real_host_bypass_cooldown_wire import _hermes_python

_REPO = Path(__file__).resolve().parents[1]
_RECORDER = textwrap.dedent(
    """
    import hashlib
    import json
    import os
    import time
    from pathlib import Path

    def record(session_id, user_message, conversation_history, **kwargs):
        now = time.time_ns() // 1_000_000
        current = next(row for row in reversed(conversation_history)
                       if row["role"] == "user" and row["content"] == user_message)
        previous_reply = next((row for row in reversed(conversation_history)
                               if row["role"] == "assistant"), None)
        with (Path(os.environ["HERMES_HOME"]) / "recorded.jsonl").open("a") as out:
            for direction, row in (("b", current), ("a", previous_reply)):
                if row is not None:
                    text = row["role"] + "\\n" + row["content"]
                    digest = hashlib.sha256(text.encode()).hexdigest()[:12]
                    key = f"hermes:{session_id}:{digest}:{now}:{direction}"
                    out.write(json.dumps([key, row["role"], row["content"]]) + "\\n")

    def register(ctx):
        ctx.register_hook("pre_llm_call", record)
    """
)
_PROBE = textwrap.dedent(
    """
    import json
    import os
    import socket
    import sqlite3
    from contextlib import closing
    from pathlib import Path
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch

    def blocked(*args, **kwargs):
        raise OSError("network blocked by probe")

    socket.socket.connect = socket.create_connection = socket.getaddrinfo = blocked
    from hermes_cli.plugins import discover_plugins, get_plugin_context_engine
    from hermes_state import SessionDB
    from run_agent import AIAgent
    import agent.context_compressor as host_cc
    import agent.title_generator as host_tg

    def reply(content):
        msg = SimpleNamespace(content=content, tool_calls=None)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=msg, finish_reason="stop")],
            model="test/model",
            usage=SimpleNamespace(prompt_tokens=800, completion_tokens=20, total_tokens=820),
        )

    host_tg.call_llm = host_cc.call_llm = lambda **kwargs: reply("Test title")
    home = Path(os.environ["HERMES_HOME"])
    discover_plugins(force=True)
    with patch("agent.process_bootstrap.OpenAI"):
        agent = AIAgent(
            api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1", model="test/model",
            quiet_mode=True, session_db=SessionDB(db_path=home / "state.db"), session_id="S0",
            skip_context_files=True, skip_memory=True, platform="acp", enabled_toolsets=["todo"],
        )
    agent.client, agent.tool_delay, agent.save_trajectories = MagicMock(), 0, False
    agent._compression_feasibility_checked = True
    engine = agent.context_compressor
    assert engine.name == "lcm-x"
    engine.update_model("test/model", 64000, base_url="https://openrouter.ai/api/v1",
                        api_key="test-key", provider="openrouter")
    history = []
    for turn in (1, 2):
        agent.client.chat.completions.create.side_effect = [reply(f"reply {turn}")]
        result = agent.run_conversation(user_message=f"question {turn}", conversation_history=history, task_id="S0")
        assert result["final_response"] == f"reply {turn}", result
        history = result["messages"]

    recorded = [json.loads(line) for line in (home / "recorded.jsonl").read_text().splitlines()]
    assert [(key[-1], role, content) for key, role, content in recorded] == [
        ("b", "user", "question 1"), ("b", "user", "question 2"), ("a", "assistant", "reply 1"),
    ], recorded
    with closing(sqlite3.connect((home / "lcm.db").as_uri() + "?mode=ro", uri=True)) as db:
        for key, role, content in recorded:
            resolve = getattr(get_plugin_context_engine(), "resolve_message_key", None)
            source = resolve(key) if resolve else None
            assert source and source.startswith("lcm:"), (key, source)
            row = db.execute("SELECT session_id, role, content FROM messages WHERE store_id = ?",
                             (int(source[4:]),)).fetchone()
            assert row == ("S0", role, content), (source, row)
    """
)


def test_real_host_records_and_resolves_message_keys(tmp_path):
    host = _hermes_python()
    if host is None:
        pytest.skip("no real Hermes runtime available (set LCM_REAL_HERMES_PYTHON)")
    python, source = host
    # Only pytest's own interpreter shares its import path: another one must find its own Hermes.
    if not source and python == sys.executable and (spec := importlib.util.find_spec("hermes_cli")) and spec.origin:
        source = str(Path(spec.origin).resolve().parents[1])
    home = tmp_path / "hermes-home"
    recorder = home / "plugins" / "message-key-recorder"
    recorder.mkdir(parents=True)
    (home / "plugins" / "hermes-lcm-x").symlink_to(_REPO)
    (home / "config.yaml").write_text(
        "context:\n  engine: lcm-x\n"
        "plugins:\n  enabled: [hermes-lcm-x, message-key-recorder]\n  disabled: []\n",
        encoding="utf-8",
    )
    (recorder / "plugin.yaml").write_text(
        "name: message-key-recorder\nversion: 0.1.0\nprovides_hooks: [pre_llm_call]\n", encoding="utf-8"
    )
    (recorder / "__init__.py").write_text(_RECORDER, encoding="utf-8")
    completed = subprocess.run(
        [python, "-B", "-c", _PROBE], cwd=source or None, capture_output=True, text=True, timeout=300, check=False,
        env={
            "HOME": str(tmp_path / "home"), "HERMES_HOME": str(home), "PATH": "/usr/bin:/bin",
            "TMPDIR": str(tmp_path), "OPENROUTER_API_KEY": "test-key", "HERMES_DISABLE_LAZY_INSTALLS": "1",
        },
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
