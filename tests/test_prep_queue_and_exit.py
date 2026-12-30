"""#1145 item 4, #1409: the preparation queue is bounded, and leaving the process never waits for its worker."""

from __future__ import annotations

import contextvars
import os
import sqlite3
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

import hermes_lcm.leaf_prep as leaf_prep


def test_the_queue_keeps_the_newest_64_chats_and_counts_the_dropped(monkeypatch):
    prep = leaf_prep._LeafPrep()
    started, release, ran = threading.Event(), threading.Event(), []

    def prepare(job):
        ran.append(job.conversation_id)
        started.set()
        assert release.wait(30)

    monkeypatch.setattr(prep, "_prepare", prepare)

    def enqueue(chat):
        job = SimpleNamespace(
            db_path="db", conversation_id=chat, key=("db", chat), generation=0, merge_plan=(),
            context=contextvars.copy_context(), early=False, interrupted=False, again_at=0.0, owner=None,
        )
        assert prep.enqueue(job)

    try:
        enqueue("running")
        assert started.wait(30)
        limit = leaf_prep._PER_PROCESS
        for number in range(limit):
            enqueue(f"chat{number}")
        assert (prep.status()["queued_jobs"], prep.status()["jobs_dropped"]) == (limit, 0)
        enqueue("chat0")  # a newer turn of a waiting chat: replaced, moved to the end, nothing dropped
        assert (prep.status()["jobs_superseded"], prep.status()["jobs_dropped"]) == (1, 0)
        enqueue("late1")
        enqueue("late2")
        assert (prep.status()["queued_jobs"], prep.status()["jobs_dropped"]) == (limit, 2)
    finally:
        release.set()
    assert prep.wait_idle(30)
    # chat1 and chat2 had waited longest; everything else ran, in order
    assert ran == ["running", *(f"chat{number}" for number in range(3, limit)), "chat0", "late1", "late2"]


CHILD = r'''
import pathlib, sys, threading, time, types
import tests.conftest  # registers the checkout as hermes_lcm, as pytest does in the parent
agent, client = types.ModuleType("agent"), types.ModuleType("agent.auxiliary_client")
agent.__path__ = []
in_call = threading.Event()

def call_llm(*args, **kwargs):  # the host's model call, far longer than the parent waits
    assert threading.current_thread().name == "lcm-leaf-prep"
    in_call.set()
    threading.Event().wait(600)

client.call_llm = call_llm
agent.auxiliary_client = client
sys.modules.update({"agent": agent, "agent.auxiliary_client": client})
from hermes_lcm import leaf_prep
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine

root, leaving = pathlib.Path(sys.argv[1]), sys.argv[2]
engines = []
for chat in ("one", "two"):
    engine = LCMEngine(config=LCMConfig(
        database_path=str(root / "lcm.db"), background_leaf_prep_enabled=True, embeddings_enabled=False,
        fresh_tail_count=2, leaf_chunk_tokens=2000,
    ), hermes_home=str(root))
    engine.on_session_start(chat, platform="telegram", context_length=60_000, conversation_id=chat)
    rows = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"{chat} {i} " + "alpha beta gamma " * 200}
            for i in range(60)]
    engine.ingest(rows)
    engine.last_prompt_tokens = engine.threshold_tokens
    engine._prepare_leaves_after_turn(rows)
    engines.append(engine)
    if chat == "one" and not in_call.wait(60):
        sys.exit("the worker never reached the model")
assert leaf_prep._LEAF_PREP.status()["queued_jobs"] == 1
if leaving == "after_shutdown":
    for engine in engines:
        engine.shutdown()
print(time.time(), flush=True)
'''


@pytest.mark.parametrize("leaving", ["without_shutdown", "after_shutdown"])
def test_leaving_does_not_wait_for_a_summary_call_or_a_queued_job(tmp_path, leaving):
    env = {**os.environ, "HERMES_HOME": str(tmp_path)}
    child = subprocess.run(
        [sys.executable, "-c", CHILD, str(tmp_path), leaving], env=env, capture_output=True, text=True, timeout=120,
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    )
    ended = time.time()
    assert child.returncode == 0, child.stderr[-3000:]
    assert ended - float(child.stdout) < 10  # the shared exit limit of embedding maintenance; the call lasts 600 s
    with sqlite3.connect(tmp_path / "lcm.db") as conn:
        assert conn.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert conn.execute("SELECT COUNT(*), COUNT(DISTINCT content) FROM messages").fetchone() == (120, 120)
        assert conn.execute("SELECT COUNT(*) FROM summary_nodes").fetchone() == (0,)
        assert conn.execute("SELECT MAX(current_frontier_store_id) FROM lcm_lifecycle_state").fetchone()[0] in (0, None)
