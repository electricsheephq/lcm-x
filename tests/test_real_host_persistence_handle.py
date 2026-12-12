"""Read synthetic sessions through the handles a real Hermes gives LCM-X."""

import subprocess
import textwrap
from pathlib import Path

import pytest

from tests.test_real_host_bypass_cooldown_wire import _hermes_python

_REPO = Path(__file__).resolve().parents[1]
_PROBE = textwrap.dedent(
    """
    import importlib.util
    import inspect
    import os
    import sys
    import warnings
    from pathlib import Path
    from types import SimpleNamespace

    import hermes_state
    from agent import conversation_compression as host

    root = Path(os.environ["PROBE_REPO"])
    spec = importlib.util.spec_from_file_location(
        "hermes_lcm", root / "__init__.py", submodule_search_locations=[str(root)]
    )
    sys.modules["hermes_lcm"] = importlib.util.module_from_spec(spec)
    from hermes_lcm.config import LCMConfig
    from hermes_lcm.engine import LCMEngine

    home = Path(os.environ["HERMES_HOME"])
    engine = LCMEngine(config=LCMConfig(database_path=str(home / "lcm.db")), hermes_home=str(home))
    sid = "synthetic-session"
    rows = [
        {"role": "user", "content": " question ", "message_uid": "m1", "timestamp": 1700000000},
        {"role": "assistant", "content": "", "message_uid": "m2", "timestamp": 1700000001,
         "tool_calls": [{"id": "call1", "type": "function", "function": {"name": "probe", "arguments": "{}"}}]},
        {"role": "tool", "content": "tool result", "tool_call_id": "call1", "tool_name": "probe",
         "message_uid": "m3", "timestamp": 1700000002},
        {"role": "assistant", "content": "answer", "message_uid": "m4", "timestamp": 1700000003},
    ]
    try:
        if not hasattr(host, "context_engine_persistence"):
            db = hermes_state.SessionDB(home / "state.db")
            try:
                db.create_session(sid, source="cli")
                accepted = inspect.signature(db.append_message).parameters  # older hosts take no message_uid
                for row in rows:
                    db.append_message(sid, **{k: v for k, v in row.items() if k in accepted})
                engine.bind_session_state(db, sid)
                assert engine._host_session_db is db
                assert [row["role"] for row in db.get_messages_as_conversation(sid)] == [row["role"] for row in rows]
                assert engine._host_session_db.get_compression_tip(sid) == sid
            finally:
                db.close()
        else:
            from persistence.conversation.messages import NewMessage
            from persistence.conversation.sessions import NewSession
            from persistence_assembly import open_persistence, profile_scope

            with open_persistence(profile_scope(), eager=True) as store:
                store.sessions.create(NewSession(session_id=sid, source="cli"))
                for row in rows:
                    store.messages.append(sid, NewMessage.from_live(row))
                owner = SimpleNamespace(context_compressor=engine)
                try:
                    hermes_state._warned = False
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always", DeprecationWarning)
                        db = host.context_engine_session_db(owner, store)
                    kwargs = host.context_engine_persistence(engine.bind_session_state, store)
                    engine.bind_session_state(session_db=db, session_id=sid, **kwargs)
                    expected = db.get_messages_as_conversation(sid)
                    assert [row["role"] for row in expected] == [row["role"] for row in rows]
                    assert engine._host_session_db.get_messages_as_conversation(sid) == expected
                    assert engine._host_session_db.get_compression_tip(sid) == store.lineage.tip(sid) == sid
                    assert kwargs == {"persistence": store}
                    assert not [w for w in caught if "gets session_db" in str(w.message)]
                finally:
                    host.close_context_engine_session_db(owner)
    finally:
        engine.shutdown()
    """
)


def test_real_hermes_persistence_handle(tmp_path):
    host = _hermes_python()
    if host is None:
        pytest.skip("no real Hermes runtime available")
    python, source = host
    home = tmp_path / "hermes-home"
    home.mkdir()
    completed = subprocess.run(
        [python, "-B", "-c", _PROBE], cwd=source or None, capture_output=True, text=True, timeout=60, check=False,
        env={"HOME": str(tmp_path), "PATH": "/usr/bin:/bin", "HERMES_HOME": str(home),
             "PROBE_REPO": str(_REPO), "TMPDIR": str(tmp_path), "HERMES_DISABLE_LAZY_INSTALLS": "1"},
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
