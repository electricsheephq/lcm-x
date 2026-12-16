"""#1340: /lcm through a real Hermes gateway's plugin-command path on a refused store.

The registered-diagnostics unit test fakes the session binding by patching
``_session_context_value``. This probe drives the pinned host instead: the real
PluginManager loads LCM-X, the host's agent-init call starts the session on the
agent's engine clone, and the gateway's own dispatcher binds HERMES_SESSION_* and
runs ``/lcm``. Only the store's owner stamp differs between the two arms.
"""

import json
import os
from pathlib import Path
import subprocess
import textwrap

import pytest

from hermes_lcm.store_owner import STAMP_KEY

_REPO = Path(__file__).resolve().parents[1]
_PROBE = textwrap.dedent(
    """
    import asyncio, io, json, logging, os, sqlite3, sys
    from contextlib import closing
    from datetime import datetime
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    stamp_key, stamp = sys.argv[1], sys.argv[2]
    with closing(sqlite3.connect(os.environ["LCM_DATABASE_PATH"])) as conn, conn:
        conn.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT)")
        conn.execute("INSERT INTO metadata VALUES(?, ?)", (stamp_key, stamp))
    log = io.StringIO()
    logging.getLogger().addHandler(logging.StreamHandler(log))
    logging.getLogger().setLevel(logging.DEBUG)

    from hermes_cli import plugins as P
    from agent.agent_init import _inject_context_engine_tools, _select_context_engine
    from gateway.config import GatewayConfig, Platform, PlatformConfig
    from gateway.platforms.event import MessageEvent
    from gateway.run import GatewayRunner
    from gateway.session import SessionEntry, SessionSource

    P.discover_plugins(force=True)
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="***")})
    runner._draining = False
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="c1", user_id="u1", chat_type="dm")
    key, session_id, now = runner._session_key_for_source(source), "20261217_probe", datetime.now()
    runner.session_store = MagicMock()
    runner.session_store.lookup_by_session_key.side_effect = lambda k: SessionEntry(
        session_key=k, session_id=session_id, created_at=now, updated_at=now) if k == key else None
    # The agent an inbound turn builds: its own engine clone, started by the host's init call.
    agent = SimpleNamespace(
        context_compressor=_select_context_engine({"context": {"engine": "lcm-x"}}), tools=None,
        enabled_toolsets=None, session_id=session_id, platform="telegram", model="probe",
        _gateway_session_key=key)
    _inject_context_engine_tools(agent)
    package = type(agent.context_compressor).__module__.rsplit(".", 1)[0]
    registry = sys.modules[package + ".engine_registry"]
    result = {"engine": type(agent.context_compressor).__module__, "session_key": key,
              "resolved": registry.resolve_active_lcm_engine(session_id=session_id) is agent.context_compressor}
    for command in ("status", "doctor"):
        event = MessageEvent(text="/lcm " + command, source=source, message_id="m-" + command)
        handled, text, _ = asyncio.run(runner._hm_dispatch_quick_and_plugin_commands(event, source, "lcm"))
        result[command] = {"handled": handled, "text": text}
    result["log"] = [line for line in log.getvalue().splitlines()
                     if "on_session_start" in line or "refused database" in line or "Plugin command" in line]
    agent.context_compressor.shutdown()
    print("PROBE " + json.dumps(result))
    """
)
_REFUSED = "refused database"
_UNPROVEN = "could not prove ownership of this session's LCM engine"


def _probe(tmp_path, stamp):
    python, source = os.environ.get("LCM_REAL_HERMES_PYTHON"), os.environ.get("LCM_REAL_HERMES_SRC")
    if not (python and source):
        pytest.skip("no pinned real Hermes runtime available")
    home = tmp_path / ".hermes"
    (home / "plugins").mkdir(parents=True)
    (home / "plugins" / "hermes-lcm-x").symlink_to(_REPO)
    (home / "config.yaml").write_text("plugins:\n  enabled: [hermes-lcm-x]\ncontext:\n  engine: lcm-x\n")
    env = {"HOME": str(tmp_path), "PATH": "/usr/bin:/bin", "HERMES_HOME": str(home), "TMPDIR": str(tmp_path),
           "HERMES_DISABLE_LAZY_INSTALLS": "1", "PYTHONDONTWRITEBYTECODE": "1",
           "LCM_ENABLE_SLASH_COMMAND": "1", "LCM_EMBEDDINGS_ENABLED": "0",
           "LCM_DATABASE_PATH": str(tmp_path / "explicit.db")}
    completed = subprocess.run(
        [python, "-c", _PROBE, STAMP_KEY, stamp], cwd=source, capture_output=True, text=True,
        timeout=180, check=False, env=env,
    )
    assert completed.returncode == 0, completed.stdout[-4000:] + completed.stderr[-4000:]
    line = [row for row in completed.stdout.splitlines() if row.startswith("PROBE ")][-1]
    observed = json.loads(line[len("PROBE "):])
    print(f"host={os.environ.get('LCM_REAL_HERMES_SHA', '?')} stamp={stamp} " + json.dumps(observed, indent=1))
    return observed


def test_gateway_lcm_command_on_own_store_reports_normal_status(tmp_path):
    observed = _probe(tmp_path, "default")
    assert observed["resolved"]
    for command in ("status", "doctor"):
        assert observed[command]["handled"] is True
        assert _REFUSED not in observed[command]["text"] and _UNPROVEN not in observed[command]["text"]


def test_gateway_lcm_command_on_refused_store_records_answer(tmp_path):
    observed = _probe(tmp_path, "work")
    assert not observed["resolved"]  # the refused clone never registers for the chat's session
    assert _REFUSED in observed["status"]["text"] and observed["status"]["handled"] is True
    # Recorded, not pinned: write-path doctor answers through command_auth, not the store guard.
    assert observed["doctor"]["handled"] is True and observed["doctor"]["text"]
