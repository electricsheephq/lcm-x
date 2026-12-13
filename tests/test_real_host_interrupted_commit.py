"""A compaction lost after its summary is committed, with the session store and the dispatch of a real Hermes.

The dispatch is cancelled, or the whole process is killed; either way Hermes keeps its own list. When one covered row
has changed by the next call, exact replay finds nothing, so the retry leaves the covered rows out by their message id
(#3006, #3048).
"""

import signal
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
    import re
    import signal
    import sys
    from contextlib import ExitStack
    from copy import deepcopy
    from pathlib import Path
    from threading import Event
    from types import SimpleNamespace
    from unittest.mock import patch

    import hermes_state
    from agent import auxiliary_client, conversation_compression as host

    root = Path(os.environ["PROBE_REPO"])
    spec = importlib.util.spec_from_file_location(
        "hermes_lcm", root / "__init__.py", submodule_search_locations=[str(root)]
    )
    sys.modules["hermes_lcm"] = importlib.util.module_from_spec(spec)
    from hermes_lcm import engine as engine_module
    from hermes_lcm.config import LCMConfig
    from hermes_lcm.engine import LCMEngine
    from hermes_lcm.tokens import count_messages_tokens

    home, sid, calls = Path(os.environ["HERMES_HOME"]), "synthetic-session", []
    stop_by, resumed_process = os.environ["PROBE_STOP"], os.environ["PROBE_PROCESS"] == "2"

    def message(role, content, **extra):
        rows.append({"role": role, "content": content, "message_uid": f"m{len(rows)}",
                     "timestamp": 1_700_000_000 + 10 * len(rows), **extra})

    rows, turn = [], 0
    while len(rows) < 40 or count_messages_tokens(rows[:-30]) < 24_000:  # one default leaf chunk above the tail
        text = f"turn {turn} " + " ".join(f"w{turn}x{j}" for j in range(120))
        if turn == 3:
            message("assistant", "", tool_calls=[
                {"id": "call1", "type": "function", "function": {"name": "probe", "arguments": "{}"}}])
            message("tool", "the first form of this result", tool_call_id="call1", tool_name="probe")
        message("assistant" if turn % 2 else "user", text)
        turn += 1

    def summarize(**kwargs):
        calls.append(1)
        return "Earlier turns.\\nExpand for details about: turns", 1

    def open_engine(db, **kwargs):
        engine = LCMEngine(config=LCMConfig(
            database_path=str(home / "lcm.db"), embeddings_enabled=False, temporal_rollups_enabled=False,
        ), hermes_home=str(home))
        engine.bind_session_state(session_db=db, session_id=sid, **kwargs)
        engine.on_session_start(sid, platform="cli", conversation_id="synthetic-conversation", context_length=200_000)
        return engine

    def dispatch(engine, messages, generation, stopped=False):
        fence, stop = host.CompressionCommitFence(), Event()

        def compress(*args, **kwargs):
            result = engine.compress(*args, **kwargs)
            if stopped:  # after the plugin's commit, before the host saves the list
                if stop_by == "kill":
                    os.kill(os.getpid(), signal.SIGKILL)
                assert fence.try_cancel_before_commit()
                stop.set()
            return result

        try:
            return host._run_summary_dispatch(
                SimpleNamespace(context_compressor=engine, session_id=sid), messages, compress,
                {"current_tokens": count_messages_tokens(messages), "force": True},
                commit_fence=fence, attempt_generation=generation, hard_cancel_event=stop)
        except auxiliary_client.AuxiliaryExplicitCancellation:
            assert stopped

    def uids(messages):
        return {uid for row in messages for uid in (row.get("message_uid"), *(row.get("_absorbed_message_uids") or ()))}

    def stored(engine):
        return [(row["role"], row["content"]) for row in engine._store.get_session_messages(sid, limit=10_000)]

    def check(db, reopen):
        held = db.get_messages_as_conversation(sid)
        assert [row["role"] for row in held] == [row["role"] for row in rows]
        if not all(row.get("message_uid") for row in held):
            print("this Hermes gives no message ids")
            raise SystemExit(77)
        engine = reopen()
        try:
            if not resumed_process:
                engine.ingest(deepcopy(held))
                assert dispatch(engine, deepcopy(held), 1, stopped=True) is None
            covered, written = engine._store_complete_frontier(), len(calls)
            assert engine._dag.get_session_nodes(sid) and 0 < covered < len(held), (covered, len(held))
            if stop_by == "cancel-and-reopen":
                engine.shutdown()
                engine = reopen()
                held = db.get_messages_as_conversation(sid)
            before = stored(engine)
            assert before == [(row["role"], row["content"]) for row in held]  # every message once
            retry, stays, again_stored = deepcopy(held), set(), []
            if os.environ["PROBE_CHANGE"] == "1":
                at = next(i for i, row in enumerate(retry) if row["role"] == "tool")
                retry[at]["content"] = "the host changed this result"
                stays = uids(held[at - 1:at + 1])  # the changed result and its call
                # The changed result is a new row, and its call is stored with it again, as without a resume (#2941).
                again_stored = [("assistant", ""), ("tool", retry[at]["content"])]
            resumed = dispatch(engine, deepcopy(retry), 2)
            assert len(calls) == written, "the retry wrote a summary again"
            assert engine._last_compression_status == "compacted", engine._last_compression_noop_reason
            text = " ".join(str(row.get("content")) for row in resumed)
            heads = re.findall(r"\\[Recent Summary \\(d\\d+, node (\\d+)\\)", text)
            assert heads and len(heads) == len(set(heads)), heads  # each summary once
            # The first message after the summary can stand in the summary's row: then its text counts, not its id.
            seen = uids(resumed) | {row["message_uid"] for row in held if row["content"] and row["content"] in text}
            gone = uids(held) - seen
            assert gone == uids(held[:covered]) - stays, (len(gone), covered, len(stays))
            left = {row["store_id"] for row, host in zip(engine._store.get_session_messages(sid, limit=10_000), held)
                    if host["message_uid"] in gone}
            shown = {store_id for node in heads for store_id in engine._dag.source_message_ids(int(node), limit=2**63 - 1)}
            assert left and left <= shown, left - shown  # the shown summaries cover every message that left
            assert uids(resumed).isdisjoint(uids(held[:covered]) - stays)
            assert uids(held[covered:]) | stays <= seen
            assert all(text.count(row["content"]) == 1 for row in held[covered:] if row["content"])
            emitted = [row["message_uid"] for row in resumed if row.get("message_uid")]
            assert len(emitted) == len(set(emitted)), "a message is twice in the list"
            after = stored(engine)
            assert after == [*before, *again_stored]
            again = dispatch(engine, deepcopy(resumed), 3)
            assert len(calls) == written and uids(again) == uids(resumed) and stored(engine) == after
            print(f"rows={len(held)} covered={covered} returned={len(resumed)} summaries={written} stored={len(before)}+{len(after) - len(before)}")
        finally:
            engine.shutdown()

    with ExitStack() as stack:
        stack.enter_context(patch.object(engine_module, "summarize_with_escalation", summarize))
        if not hasattr(host, "context_engine_persistence"):
            db = hermes_state.SessionDB(home / "state.db")
            stack.callback(db.close)
            accepted = inspect.signature(db.append_message).parameters  # older hosts take no message_uid
            if not resumed_process:
                db.create_session(sid, source="cli")
                for row in rows:
                    db.append_message(sid, **{k: v for k, v in row.items() if k in accepted})
            check(db, lambda: open_engine(db))
        else:
            from persistence.conversation.messages import NewMessage
            from persistence.conversation.sessions import NewSession
            from persistence_assembly import open_persistence, profile_scope

            store = stack.enter_context(open_persistence(profile_scope(), eager=True))
            if not resumed_process:
                store.sessions.create(NewSession(session_id=sid, source="cli"))
                for row in rows:
                    store.messages.append(sid, NewMessage.from_live(row))
            owner = SimpleNamespace(context_compressor=LCMEngine(
                config=LCMConfig(database_path=str(home / "owner.db")), hermes_home=str(home)))
            stack.callback(owner.context_compressor.shutdown)
            stack.callback(host.close_context_engine_session_db, owner)
            db = host.context_engine_session_db(owner, store)
            handles = host.context_engine_persistence(owner.context_compressor.bind_session_state, store)
            check(db, lambda: open_engine(db, **handles))
    """
)


@pytest.mark.parametrize("stop,changed", [("cancel", True), ("cancel-and-reopen", True), ("kill", True), ("kill", False)],
                         ids=["same-engine", "cold-engine", "killed", "killed-nothing-changed"])
def test_stopped_commit_is_adopted_by_message_id(tmp_path, stop, changed):
    host = _hermes_python()
    if host is None:
        pytest.skip("no real Hermes runtime available")
    python, source = host
    home = tmp_path / "hermes-home"
    home.mkdir()

    def run(process):
        return subprocess.run(
            [python, "-B", "-c", _PROBE], cwd=source or None, capture_output=True, text=True, timeout=120, check=False,
            env={"HOME": str(tmp_path), "PATH": "/usr/bin:/bin", "HERMES_HOME": str(home), "PROBE_STOP": stop,
                 "PROBE_CHANGE": str(int(changed)), "PROBE_PROCESS": str(process), "PROBE_REPO": str(_REPO),
                 "TMPDIR": str(tmp_path), "HERMES_DISABLE_LAZY_INSTALLS": "1"},
        )

    completed = run(1)
    if completed.returncode == 77:
        pytest.skip(completed.stdout.strip().splitlines()[-1])
    if stop == "kill":
        assert completed.returncode == -signal.SIGKILL, completed.stdout + completed.stderr
        completed = run(2)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    print(completed.stdout)
