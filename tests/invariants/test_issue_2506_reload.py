# ruff: noqa: F811  # pytest injects the imported fixture by name.
"""Old chats and a fresh plugin import share a host and a store (#2506, #4016)."""

from contextlib import closing
import hashlib
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading

import pytest

from tests.invariants.test_issue_2230_plugin_unload import unload_lab  # noqa: F401
from tests.invariants.test_session_end_pending_tail import _history


def test_readers_can_find_an_old_chats_messages_after_reload(unload_lab):
    prototype, ctx = unload_lab.register()
    chat = prototype.clone_for_agent()
    try:
        chat.on_session_start("lookup", platform="cli")
        history = _history()
        history[-1]["content"] = "after reload"
        chat.ingest(history[:2])
        ctx.unload_callbacks[0]()
        _, fresh = unload_lab.register(pkg=unload_lab.fresh_pkg("reader"), manager=ctx._manager)
        chat.ingest(history)
        # No second writer to keep the WAL alive on behalf of the plugin.
        path = unload_lab.home / "lcm.db"
        assert path.with_name("lcm.db-shm").exists()
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as conn:
            rows = conn.execute("SELECT store_id, timestamp FROM messages ORDER BY store_id").fetchall()
        assert len(rows) == 4
        row_id, stamp = rows[-1]
        digest = hashlib.sha256(b"assistant\nafter reload").hexdigest()[:12]
        assert chat.resolve_message_key(f"hermes:lookup:{digest}:{int(stamp * 1000)}:b") == f"lcm:{row_id}"
        fresh.unload_callbacks[0]()
        if sys.platform == "linux":
            assert not any(fd.resolve() == path.resolve() for fd in Path("/proc/self/fd").iterdir())
    finally:
        chat.shutdown()


def test_native_compaction_stays_out_of_surviving_chat(unload_lab):
    prototype, ctx = unload_lab.register()
    chat = prototype.clone_for_agent()
    try:
        chat.on_session_start("old", platform="cli")
        ctx.unload_callbacks[0]()
        _, fresh = unload_lab.register(pkg=unload_lab.fresh_pkg("native"), manager=ctx._manager)
        hooks = fresh.hooks
        request = {"context_management": [{"type": "compaction"}]}
        assert hooks["llm_request"](session_id="other", request=request) is None
        assert hooks["llm_request"](session_id="old", request=request)["request"] == {}
    finally:
        chat.shutdown()


@pytest.mark.parametrize("during_write", [False, True])
def test_old_compaction_finishes_without_unlocking_new_store(unload_lab, monkeypatch, during_write):
    from tests.test_issue_3534_held_locks import _free, _read_directly, WRITE_LOCK

    monkeypatch.setenv("LCM_SHUTDOWN_COMPACTION_WAIT_S", "0.05")
    old, ctx = unload_lab.register()
    old.on_session_start("old", platform="cli", conversation_id="old")
    old.ingest(_history())
    path = old._store.db_path
    entered, finish = threading.Event(), threading.Event()

    def wait_in_pass(rows, *args, **kwargs):
        entered.set()
        assert finish.wait(20)
        assert old._store._conn.execute("select 1").fetchone()[0] == 1
        return rows

    monkeypatch.setattr(old, "_compress_owned", wait_in_pass)
    results = []
    worker = threading.Thread(target=lambda: results.append(old.compress(_history(), force=True)))
    worker.start()
    try:
        assert entered.wait(5)
        ctx.unload_callbacks[0]()
        new, _ = unload_lab.register(pkg=unload_lab.fresh_pkg("locks"), manager=ctx._manager)
        new.on_session_start("new", platform="cli", conversation_id="new")
        new.ingest(_history())
        assert len(new._store._file_locks) == 2 and new._store.db_path == path
        assert _free(path) == 0
        if during_write:
            new._store._conn.execute("BEGIN IMMEDIATE")
    finally:
        finish.set()
        worker.join(10)
    assert results == [_history()]
    assert old.__dict__["_store"]._conn is None
    if during_write:
        try:
            assert _free(path, (("-shm", WRITE_LOCK, 1),)) == 0
        finally:
            new._store._conn.rollback()
    _read_directly(path)
    assert _free(path) == 0


def test_busy_session_end_survives_normal_exit(tmp_path):
    child = """
import sys, os, pytest, tests.conftest
from pathlib import Path
from tests.test_issue_622_slow_load import _install_host, _Manager, _load_plugin, _Ctx
from tests.invariants.test_session_end_pending_tail import _skip, _history
class Ctx(_Ctx):
    def on_unload(self, callback):
        self.unload = callback
_install_host(pytest.MonkeyPatch(), Path(os.environ["HERMES_HOME"]))
def load():
    name = "test_normal_exit_reload_2506"
    for module in list(sys.modules):
        if module == name or module.startswith(name + "."):
            sys.modules.pop(module)
    ctx = (_Ctx if sys.argv[1] == "legacy" else Ctx)(_Manager())
    _load_plugin(name).register(ctx)
    return ctx
ctx = load()
engine = ctx.offered.clone_for_agent()
_skip(engine, _history())
assert engine._pending_session_tails
if sys.argv[1] in ("disable", "reload"):
    ctx.unload()
if sys.argv[1] in ("legacy", "reload"):
    new = load()
    if sys.argv[1] == "reload":
        new.unload()
    load()
"""
    for mode in ("control", "disable", "reload", "legacy"):
        home = tmp_path / mode
        home.mkdir()
        db = home / "lcm.db"
        env = dict(os.environ, HERMES_HOME=str(home), LCM_DATABASE_PATH=str(db),
                   LCM_TEMPORAL_ROLLUPS_ENABLED="false", LCM_EMBEDDINGS_ENABLED="false")
        out = subprocess.run([sys.executable, "-c", child, mode], env=env, capture_output=True,
                             text=True, timeout=45, cwd=Path(__file__).resolve().parents[2])
        assert out.returncode == 0, out.stderr[-500:]
        with closing(sqlite3.connect(db)) as conn:
            rows = conn.execute("SELECT role, content, observed_at FROM messages ORDER BY store_id").fetchall()
        assert rows == [(m["role"], m["content"], m["timestamp"]) for m in _history()], mode


def test_the_last_unload_does_not_wait_for_a_job_that_waits_for_a_background_call(tmp_path):
    """A surviving chat's job has no owner. Parked for minutes, it used up the unload's time and called the model afterwards."""
    from types import SimpleNamespace
    import time

    from hermes_lcm import leaf_prep

    prep, path = leaf_prep._LeafPrep(), str(tmp_path / "lcm.db")
    parked = SimpleNamespace(owner=None, again_at=time.monotonic() + 600)
    due = SimpleNamespace(owner=None, again_at=0.0)
    owned = SimpleNamespace(owner=object(), again_at=time.monotonic() + 600)
    prep._jobs.update({(path, "parked"): parked, ("other.db", "parked"): parked})
    assert prep.wait_idle_for_paths({path}, 0.0)
    assert list(prep._jobs) == [("other.db", "parked")]
    for job in (due, owned):  # one that may start now, and one that its owner's unload takes out
        prep._jobs[(path, "stays")] = job
        assert not prep.wait_idle_for_paths({path}, 0.0)
        assert (path, "stays") in prep._jobs
