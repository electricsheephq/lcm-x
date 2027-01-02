"""#1525: the in-process server rewinds the agent that will see the next /compress."""

import subprocess
import textwrap

import pytest

from tests.test_real_host_bypass_cooldown_wire import HERMES, REPO_ROOT

pytestmark = pytest.mark.skipif(HERMES is None, reason="no real Hermes runtime available")

PROBE = textwrap.dedent(r"""
    import importlib.util, os, socket, sqlite3, sys, time
    from copy import deepcopy
    from pathlib import Path
    from types import SimpleNamespace

    def offline(*args, **kwargs):
        raise OSError("offline probe")

    socket.socket.connect = socket.create_connection = socket.getaddrinfo = offline
    from session_rules.turns import mint_uid
    from tui_gateway import session_lifecycle, session_workdir
    from hermes_cli.partial_compress import split_history_for_partial_compress, rejoin_compressed_head_and_tail

    root, home = Path(sys.argv[1]), Path(os.environ["HERMES_HOME"])
    spec = importlib.util.spec_from_file_location("undo_probe", root / "__init__.py",
                                                  submodule_search_locations=[str(root)])
    sys.modules[spec.name] = importlib.util.module_from_spec(spec)
    from undo_probe.config import LCMConfig
    from undo_probe.engine import LCMEngine

    # As in server.py, supply the split modules' globals. A keyless session uses the warm rewind.
    session_lifecycle.time = time
    session_workdir._require_transcript_owner = session_lifecycle._require_transcript_owner
    with sqlite3.connect(home / "state.db") as db:
        db.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, parent_session_id TEXT, end_reason TEXT)")
        db.execute("INSERT INTO sessions VALUES ('chat', NULL, NULL)")
    db.close()

    def start():
        config = LCMConfig(database_path=str(home / "lcm.db"), embeddings_enabled=False, fresh_tail_count=30)
        engine = LCMEngine(config=config, hermes_home=str(home))
        engine.on_session_start("chat", platform="cli", context_length=128000, conversation_id="conv")
        return engine

    def turn(n):
        call = {"id": f"c{n}", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
        rows = [dict(role="user", content=f"ask {n}"), dict(role="assistant", content="", tool_calls=[call]),
                dict(role="tool", content=f"result {n}", tool_call_id=call["id"], tool_name="lookup"),
                dict(role="assistant", content=f"answer {n}")]
        return [dict(row, message_uid=mint_uid(), timestamp=1790000000. + n*4 + i) for i, row in enumerate(rows)]

    def stored():
        return [(r["role"], r["content"], r.get("tool_call_id")) for r in engine._store.get_session_messages("chat")]

    engine = start()
    agent = SimpleNamespace(context_compressor=engine)
    history = [r for i in range(3) for r in turn(i)]
    session = dict(history=history, agent=agent)
    engine.ingest(deepcopy(history))
    assert len(stored()) == 12
    view, _, removed = session_workdir._rewind_active_session_history(session, 2)
    assert view is agent._session_messages and view == history[:8] and removed == 4
    assert agent.context_compressor.compress(deepcopy(view), current_tokens=100, force=True) == view
    expected = stored()
    for i in (3, 4):
        for row in turn(i):
            view.append(row)
            engine.ingest(deepcopy(view))
            expected.append((row["role"], row["content"], row.get("tool_call_id")))
            assert stored() == expected, (i, row["role"], stored())

    # /compress here 2 passes only the head. All eight IDs in the withheld tail are already bound.
    head, tail = split_history_for_partial_compress(view, 2)
    assert len(tail) == 8
    out = engine.compress(deepcopy(head), current_tokens=100, force=True)
    assert out == head and len(engine._last_active_replay_source_identities) == len(head)
    assert engine._ingest_cursor == len(view)
    view = rejoin_compressed_head_and_tail(out, tail)
    engine.ingest(deepcopy(view))
    assert stored() == expected
    engine.shutdown()
    engine = start()
    engine.ingest(deepcopy(view))
    assert stored() == expected
    engine.shutdown()
""")


def test_in_process_undo_then_unchanged_compress(tmp_path):
    python, src = HERMES
    env = {"HOME": str(tmp_path), "HERMES_HOME": str(tmp_path), "PATH": "/usr/bin:/bin", "TMPDIR": str(tmp_path),
           "HERMES_DISABLE_LAZY_INSTALLS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    run = subprocess.run([python, "-c", PROBE, str(REPO_ROOT)], cwd=src or None, env=env,
                         capture_output=True, text=True, timeout=29, check=False)
    assert run.returncode == 0, run.stderr[-4000:]
