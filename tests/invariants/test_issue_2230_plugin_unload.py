"""#2230: plugin unload releases SQLite handles and workers beneath stable logical engines."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import gc
import importlib.util
import json
import logging
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from types import ModuleType, SimpleNamespace
import weakref

import pytest

from hermes_lcm import db_bootstrap, tools
from hermes_lcm.engine import LCMEngine
from hermes_lcm.engine_registry import EngineUnloadGroup
from hermes_lcm.retrieval_core import _acquire_vector_store
from hermes_lcm.vector_store import VectorStore

REPO_ROOT = Path(__file__).resolve().parents[2]


def _read_rows(db: Path) -> list[tuple]:
    if not db.exists():
        return []
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as conn:
        return conn.execute(
            "SELECT session_id, conversation_id, role, content FROM messages ORDER BY store_id"
        ).fetchall()


def _load_fresh_package(name: str):
    spec = importlib.util.spec_from_file_location(
        name,
        REPO_ROOT / "__init__.py",
        submodule_search_locations=[str(REPO_ROOT)],
    )
    mod = importlib.util.module_from_spec(spec)
    mod.__path__ = [str(REPO_ROOT)]
    mod.__package__ = name
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def unload_lab(tmp_path, monkeypatch):
    import hermes_lcm

    spec = importlib.util.spec_from_file_location(
        "hermes_lcm", REPO_ROOT / "__init__.py",
    )
    spec.loader.exec_module(hermes_lcm)
    home = tmp_path / "profiles" / "primary"
    host = ModuleType("hermes_cli")
    cfg = ModuleType("hermes_cli.config")
    cfg.get_hermes_home = lambda: home
    cfg.load_config = lambda: {}
    host.config = cfg
    monkeypatch.setitem(sys.modules, "hermes_cli", host)
    monkeypatch.setitem(sys.modules, "hermes_cli.config", cfg)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "launching"))
    monkeypatch.setenv("LCM_ENABLE_SLASH_COMMAND", "1")
    monkeypatch.setenv("LCM_EMBEDDINGS_ENABLED", "0")
    connects: list[str] = []
    orig_connect = sqlite3.connect

    def connect_spy(path, *args, **kwargs):
        connects.append(str(path))
        return orig_connect(path, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", connect_spy)
    engines: list[LCMEngine] = []
    ctxs: list[SimpleNamespace] = []
    loaded_prefixes: list[str] = []

    def register(
        *,
        pkg=None,
        manager=None,
        profile_scoped: bool = True,
        supports_unload: bool = True,
        reject_unload: bool = False,
        on_publish=None,
    ):
        target_pkg = pkg or hermes_lcm
        if manager is None:
            manager = SimpleNamespace(
                _context_engine=None,
                home_path=home if profile_scoped else None,
            )
        else:
            manager._context_engine = None
            manager.home_path = home if profile_scoped else None
        ctx = SimpleNamespace(
            _manager=manager,
            _load_abandoned=False,
            context_engine_tool_handlers_receive_messages=True,
            hooks={},
            tools={},
            commands={},
            unload_callbacks=[],
        )
        registered: list[LCMEngine] = []

        def take_slot(engine):
            registered.append(engine)
            engines.append(engine)
            manager._context_engine = engine
            if callable(on_publish):
                on_publish(engine)

        ctx.register_context_engine = take_slot
        ctx.register_skill = lambda *a, **k: None
        ctx.register_system_prompt_section = lambda *a: None
        ctx.register_hook = lambda n, h: ctx.hooks.update({n: h})
        ctx.register_middleware = ctx.register_hook
        ctx.register_tool = lambda **k: ctx.tools.update({k["name"]: k["handler"]})
        ctx.register_command = lambda n, h, **k: ctx.commands.update({n: h})
        if supports_unload:
            if reject_unload:
                def refuse(_cb):
                    raise RuntimeError("unload unsupported")
                ctx.on_unload = refuse
            else:
                ctx.on_unload = ctx.unload_callbacks.append
        target_pkg.register(ctx)
        ctxs.append(ctx)
        return registered[-1], ctx

    def fresh_pkg(suffix: str):
        name = f"_lcm2230_unit_{suffix}_{id(tmp_path)}"
        loaded_prefixes.append(name)
        return _load_fresh_package(name)

    yield SimpleNamespace(
        home=home,
        tmp_path=tmp_path,
        connects=connects,
        register=register,
        fresh_pkg=fresh_pkg,
    )
    for ctx in reversed(ctxs):
        for cb in ctx.unload_callbacks:
            cb()
    for engine in engines:
        engine.shutdown()
        engine.drain_rollup_maintenance(timeout=2.0)
    db_bootstrap.join_background_db_workers_for_paths([home / "lcm.db"], 2.0)
    for prefix in loaded_prefixes:
        for key in list(sys.modules):
            if key == prefix or key.startswith(prefix + "."):
                sys.modules.pop(key, None)


def test_unload_unused_engine_preserves_lazy_storage(unload_lab):
    _, ctx = unload_lab.register()
    assert len(ctx.unload_callbacks) == 1
    ctx.unload_callbacks[0]()
    ctx.unload_callbacks[0]()  # idempotent
    assert not unload_lab.home.exists()
    assert unload_lab.connects == []


def test_message_key_read_is_leased_and_never_recreates_unloaded_store(unload_lab, monkeypatch):
    import hashlib

    from hermes_lcm import message_key

    engine, ctx = unload_lab.register()
    engine.on_session_start("lookup", platform="cli")
    engine.ingest([{"role": "user", "content": "find me"}])
    path = unload_lab.home / "lcm.db"
    digest = hashlib.sha256(b"user\nfind me").hexdigest()[:12]
    opened = []
    original = message_key.open_readonly_connection

    def observe(*args, **kwargs):
        assert engine._active_storage_leases == 1
        conn = original(*args, **kwargs)
        opened.append(conn)
        return conn

    monkeypatch.setattr(message_key, "open_readonly_connection", observe)
    # Another writer keeps the WAL readable even after this registration unloads.
    with closing(sqlite3.connect(path)) as writer:
        row_id, stamp = writer.execute("SELECT store_id, timestamp FROM messages").fetchone()
        key = f"hermes:lookup:{digest}:{int(stamp * 1000)}:b"
        ctx.unload_callbacks[0]()
        assert engine.resolve_message_key(key) == f"lcm:{row_id}"
        assert engine._active_storage_leases == 0
        assert engine.__dict__["_store"]._conn is None
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            opened[0].execute("SELECT 1")
    path.unlink()
    assert engine.resolve_message_key(key) is None
    assert not path.exists()


def test_rejected_unload_callback_keeps_legacy_registration(unload_lab, caplog):
    with caplog.at_level(logging.WARNING):
        engine, ctx = unload_lab.register(reject_unload=True)
    assert engine._unload_group is None
    assert ctx.hooks and ctx.tools and ctx.commands
    assert "keeping legacy registration" in caplog.text
    clone = engine.clone_for_agent()
    try:
        clone.on_session_start("legacy", platform="cli")
        clone.ingest([{"role": "user", "content": "still works"}])
        assert _read_rows(unload_lab.home / "lcm.db") == [("legacy", "legacy", "user", "still works")]
    finally:
        clone.shutdown()
        clone.drain_rollup_maintenance(timeout=2.0)
        db_bootstrap.join_background_db_workers_for_paths([unload_lab.home / "lcm.db"], 2.0)


def test_deadline_worker_and_vector_store_ignore_mock_unload_group(unload_lab):
    fake_engine = SimpleNamespace(_unload_group=SimpleNamespace(closing=object()))
    assert EngineUnloadGroup.for_engine(fake_engine) is None
    with tools._deadline_worker_context(engine=fake_engine):
        result = tools._run_within_deadline(
            lambda: "ok", remaining_s=2.0, name="mock-group-check",
        )
    assert result == "ok"

    engine, _ = unload_lab.register(supports_unload=False)
    engine.on_session_start("mock-vs", platform="cli")
    engine._unload_group = SimpleNamespace(closing=object())
    store, lease, transient = _acquire_vector_store(engine, vector_store_cls=VectorStore, scan_rows=None)
    try:
        assert not transient
        with lease:
            assert store.connection.execute("SELECT 1").fetchone()[0] == 1
    finally:
        store.close()


def test_plugin_unload_releases_owned_handles_and_preserves_other_registration(unload_lab):
    eager_clones = []
    prototype, ctx = unload_lab.register(on_publish=lambda e: eager_clones.append(e.clone_for_agent()))
    other, other_ctx = unload_lab.register()
    owned = [prototype, *eager_clones, prototype.clone_for_agent()]
    connections = []
    for engine in owned:
        engine.on_session_start("shared", platform="cli")
        connections.append(engine._store.connection)
    owned[-1].ingest([{"role": "user", "content": "keep this message"}])
    other.on_session_start("other", platform="cli")

    pooled_conns = []
    for engine in (owned[-1], other):
        vs, lease, _ = _acquire_vector_store(engine, vector_store_cls=VectorStore, scan_rows=None)
        with lease:
            pooled_conns.append(vs.connection)
    assert pooled_conns[0] is not pooled_conns[1]
    connections.append(pooled_conns[0])

    ctx.unload_callbacks[0]()

    for conn in connections:
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            conn.execute("SELECT 1")
    assert other._store.connection.execute("SELECT 1").fetchone()[0] == 1
    assert pooled_conns[1].execute("SELECT 1").fetchone()[0] == 1
    assert other._store.get_session_messages("shared")[0]["content"] == "keep this message"
    late_clone = prototype.clone_for_agent()
    assert late_clone._unloaded_from_plugin is True
    assert late_clone._ephemeral_connections is True
    assert not late_clone._has_open_physical_connections()
    with pytest.raises(RuntimeError, match="unload"):
        owned[1].on_session_start("late", hermes_home=str(unload_lab.home / "late"))
    assert not (unload_lab.home / "late" / "lcm.db").exists()

    # Unload the second registration too and verify file deletion succeeds on all OSes (including Windows).
    other_ctx.unload_callbacks[0]()
    db = unload_lab.home / "lcm.db"
    db.unlink()
    assert not db.exists()


def test_unload_refuses_clone_finishing_after_unload(unload_lab, monkeypatch):
    """A clone finishing across unload succeeds in ephemeral unloaded mode with zero leaked handles."""
    prototype, ctx = unload_lab.register()
    constructing, release = threading.Event(), threading.Event()
    orig_create = prototype._clone_for_agent

    def paused_clone():
        constructing.set()
        assert release.wait(5)
        return orig_create()

    monkeypatch.setattr(prototype, "_clone_for_agent", paused_clone)
    with ThreadPoolExecutor(max_workers=2) as pool:
        clone_fut = pool.submit(prototype.clone_for_agent)
        try:
            assert constructing.wait(5)
            unload_fut = pool.submit(ctx.unload_callbacks[0])
            unload_fut.result(timeout=2)
        finally:
            release.set()
        clone = clone_fut.result(timeout=5)
    assert clone._unloaded_from_plugin is True
    assert clone._ephemeral_connections is True
    assert unload_lab.connects == []
    clone.on_session_start("clone-after-unload", platform="cli")
    clone.ingest([{"role": "user", "content": "SURVIVED_DRAIN"}])
    assert not clone._has_open_physical_connections()
    (unload_lab.home / "lcm.db").unlink()
    clone.ingest([{"role": "user", "content": "NO_RECREATE"}])
    assert not (unload_lab.home / "lcm.db").exists()


@pytest.mark.parametrize("stage", ["resolve", "embed"])
def test_semantic_provider_worker_refuses_to_start_during_unload(unload_lab, monkeypatch, stage):
    """Foreground semantic reads run cleanly during drain (while allow_after_unload=False bg workers refuse)."""
    engine, ctx = unload_lab.register()
    engine.on_session_start("sem-drain", platform="cli")
    engine.ingest([{"role": "user", "content": "drain semantic needle"}])
    monkeypatch.setattr(engine._config, "embeddings_enabled", True)
    calls = []

    def embed(query):
        calls.append("embed")
        return [1.0, 0.0]

    def resolve(*args, **kwargs):
        calls.append("resolve")
        return SimpleNamespace(provider_id="local", model_id="m", embed_query=embed)

    orig_start = EngineUnloadGroup.start_worker

    def begin_closing(owner, worker, **kwargs):
        target = "lcm-provider-resolution" if stage == "resolve" else "lcm-query-embed"
        if worker.name == target:
            owner.closing.set()
        return orig_start(owner, worker, **kwargs)

    monkeypatch.setattr(EngineUnloadGroup, "start_worker", begin_closing)
    monkeypatch.setattr(tools, "_lcm_grep_resolve_provider", resolve)
    monkeypatch.setattr(tools, "_resolve_semantic_conversation_scope", lambda *a, **k: None)
    response = tools._lcm_grep_semantic(
        {"query": "question"}, engine=engine, deadline=time.monotonic() + 5, allow_fallback=False,
    )
    assert calls == ["resolve", "embed"]
    assert "LCM is unloading" not in str(response.get("degraded_reason") or "")
    # Background workers with allow_after_unload=False still refuse while closing.
    bg_worker = threading.Thread(target=lambda: None, daemon=True)
    assert engine._unload_group.start_worker(bg_worker, allow_after_unload=False) is False
    ctx.unload_callbacks[0]()
    assert not engine._has_open_physical_connections()
    (unload_lab.home / "lcm.db").unlink()


def test_unload_drains_timed_out_sqlite_worker(unload_lab):
    prototype, ctx = unload_lab.register()
    prototype.on_session_start("worker-sess", platform="cli")
    opened, release, closed = threading.Event(), threading.Event(), threading.Event()

    def slow_read():
        conn = sqlite3.connect(unload_lab.home / "lcm.db")
        try:
            opened.set()
            assert release.wait(5)
            conn.execute("SELECT 1").fetchone()
        finally:
            conn.close()
            closed.set()

    with pytest.raises(TimeoutError), tools._deadline_worker_context(engine=prototype):
        tools._run_within_deadline(slow_read, remaining_s=0.05, name="test-unload-read")

    with ThreadPoolExecutor(max_workers=1) as pool:
        assert opened.wait(5)
        unload_fut = pool.submit(ctx.unload_callbacks[0])
        assert prototype._unload_group.closing.wait(5)
        assert not unload_fut.done()
        release.set()
        unload_fut.result(timeout=5)
    assert closed.is_set()
    assert prototype.__dict__["_store"]._conn is None


def test_timed_out_unload_releases_storage_when_active_tool_exits(unload_lab, monkeypatch):
    monkeypatch.setenv("LCM_SHUTDOWN_COMPACTION_WAIT_S", "0.05")
    engine, ctx = unload_lab.register()
    engine.on_session_start("busy-tool", platform="cli")
    engine.ingest([{"role": "user", "content": "searchable term"}])
    entered, release = threading.Event(), threading.Event()
    orig_status = tools.lcm_status

    def held_tool(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return orig_status(*args, **kwargs)

    monkeypatch.setattr(tools, "lcm_status", held_tool)
    with ThreadPoolExecutor(max_workers=1) as pool:
        tool_fut = pool.submit(engine.handle_tool_call, "lcm_status", {})
        try:
            assert entered.wait(5)
            ctx.unload_callbacks[0]()
            assert engine._ephemeral_connections is True
            assert engine.__dict__["_store"]._conn is not None  # never yanked mid-call
        finally:
            release.set()
        result = json.loads(tool_fut.result(timeout=5))
    assert "error" not in result
    assert engine.__dict__["_store"]._conn is None
    (unload_lab.home / "lcm.db").unlink()


def test_tool_and_session_end_run_concurrently_before_and_after_unload(unload_lab, monkeypatch):
    engine, ctx = unload_lab.register()
    engine.on_session_start("parallel", platform="cli")
    base = [{"role": "user", "content": "needle alpha"}, {"role": "assistant", "content": "reply alpha"}]
    engine.ingest(base)

    # Before unload: tool and on_session_end are not serialized.
    entered, release = threading.Event(), threading.Event()
    orig_status = tools.lcm_status

    def held_tool(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return orig_status(*args, **kwargs)

    monkeypatch.setattr(tools, "lcm_status", held_tool)
    with ThreadPoolExecutor(max_workers=2) as pool:
        tool_fut = pool.submit(engine.handle_tool_call, "lcm_status", {})
        try:
            assert entered.wait(5)
            end_fut = pool.submit(engine.on_session_end, "parallel", base)
            end_fut.result(timeout=2)
            assert not tool_fut.done()
        finally:
            release.set()
        assert "error" not in json.loads(tool_fut.result(timeout=5))

    # After unload: concurrent lcm_grep and on_session_end share a ref-counted lease without crashes or leaks.
    ctx.unload_callbacks[0]()
    assert engine.__dict__["_store"]._conn is None
    barrier = threading.Barrier(2)
    orig_grep = tools.lcm_grep

    def synced_tool(*args, **kwargs):
        barrier.wait(5)
        return orig_grep(*args, **kwargs)

    monkeypatch.setattr(tools, "lcm_grep", synced_tool)
    tail = base + [{"role": "user", "content": "tail q"}, {"role": "assistant", "content": "tail a"}]

    def run_end():
        barrier.wait(5)
        engine.on_session_end("parallel", tail)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_grep = pool.submit(engine.handle_tool_call, "lcm_grep", {"query": "needle", "mode": "full_text"})
        f_end = pool.submit(run_end)
        grep_out = json.loads(f_grep.result(timeout=10))
        f_end.result(timeout=10)
    assert "error" not in grep_out
    assert engine.__dict__["_store"]._conn is None
    assert len(_read_rows(unload_lab.home / "lcm.db")) == 4
    (unload_lab.home / "lcm.db").unlink()


@pytest.mark.parametrize("mode", ["same_module", "fresh_import"])
def test_cross_session_retained_dispatch_race_blocked(unload_lab, mode):
    """Council Astra #1: rebinding a clone between selection and execution must never cross-write."""
    proto1, ctx1 = unload_lab.register()
    clone = proto1.clone_for_agent()
    clone.on_session_start("alpha", platform="cli", conversation_id="alpha")
    clone.ingest([{"role": "user", "content": "a0"}])
    ctx1.unload_callbacks[0]()

    pkg2 = None if mode == "same_module" else unload_lab.fresh_pkg("race2")
    _, ctx2 = unload_lab.register(pkg=pkg2, manager=ctx1._manager)
    er = sys.modules[(pkg2.__name__ if pkg2 else "hermes_lcm") + ".engine_registry"]
    orig_resolve = er.resolve_active_lcm_engine
    selected, resume = threading.Event(), threading.Event()

    def pausing_resolve(*args, **kwargs):
        found = orig_resolve(*args, **kwargs)
        if kwargs.get("session_id") == "alpha" and found is clone:
            selected.set()
            assert resume.wait(5)
        return found

    er.resolve_active_lcm_engine = pausing_resolve
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(
                ctx2.hooks["post_llm_call"],
                session_id="alpha",
                conversation_id="alpha",
                platform="cli",
                conversation_history=[
                    {"role": "user", "content": "a0"},
                    {"role": "user", "content": "alpha leaked q"},
                    {"role": "assistant", "content": "alpha leaked a"},
                ],
            )
            assert selected.wait(5)
            clone.on_session_start("beta", platform="cli", conversation_id="beta")
            resume.set()
            fut.result(timeout=5)
    finally:
        er.resolve_active_lcm_engine = orig_resolve

    rows = _read_rows(unload_lab.home / "lcm.db")
    assert [r for r in rows if r[0] == "beta"] == []
    assert [r for r in rows if r[0] == "alpha"] == [("alpha", "alpha", "user", "a0")]


@pytest.mark.parametrize("unload_point", ["before_second_compress", "between_compress_and_reject"])
def test_rejected_compaction_rollback_preserves_store_identity_across_unload(unload_lab, unload_point):
    """Council Astra #2: keeping MessageStore identity intact preserves rollback across unload."""
    proto, ctx = unload_lab.register()
    clone = proto.clone_for_agent()
    clone.on_session_start("rb-sess", platform="cli")
    orig_store = clone._store
    msgs = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"turn {i} " + ("x" * 120)}
        for i in range(40)
    ]
    clone.ingest(msgs)

    if unload_point == "before_second_compress":
        ctx.unload_callbacks[0]()
        assert clone.__dict__["_store"] is orig_store
        assert clone.__dict__["_store"]._conn is None

    # Record a speculative compaction snapshot & advance cursor as a rewriting pass does.
    with clone._storage_lease():
        clone._compress_calls += 1
        snap = clone._snapshot_compression_input()
        snap["output_proof"] = clone._compress_commit_proof
        clone._compress_refusal = snap
        old_cursor = clone._ingest_cursor
        clone._ingest_cursor = 5

    if unload_point == "between_compress_and_reject":
        ctx.unload_callbacks[0]()
        assert clone.__dict__["_store"] is orig_store
        assert clone.__dict__["_store"]._conn is None

    clone.record_rejected_compaction()
    assert clone._ingest_cursor == old_cursor
    assert clone._compress_refusal is None
    assert clone.__dict__["_store"] is orig_store
    assert clone.__dict__["_store"]._conn is None

    clone.ingest(msgs + [{"role": "user", "content": "one more reply"}])
    assert clone.__dict__["_store"]._conn is None
    rows = _read_rows(unload_lab.home / "lcm.db")
    assert len(rows) == 41


@pytest.mark.parametrize("order", ["bind_then_unload", "unload_then_bind"])
def test_cold_compress_across_unload(unload_lab, order):
    """Council Astra #4 / Opus B2: cold /compress works across unload in both orders."""
    proto, ctx = unload_lab.register()
    seeder = proto.clone_for_agent()
    seeder.on_session_start("cold-sess", platform="cli")
    seeder.ingest([
        {"role": "user", "content": "cold msg 1"},
        {"role": "assistant", "content": "cold msg 2"},
    ])
    seeder.shutdown()

    clone = proto.clone_for_agent()
    if order == "bind_then_unload":
        clone.bind_session_state(session_id="cold-sess")
        ctx.unload_callbacks[0]()
    else:
        ctx.unload_callbacks[0]()
        clone.bind_session_state(session_id="cold-sess")

    assert clone._pending_host_session_id == "cold-sess"
    clone.compress([
        {"role": "user", "content": "cold msg 1"},
        {"role": "assistant", "content": "cold msg 2"},
        {"role": "user", "content": "cold msg 3"},
    ])
    assert clone._session_id == "cold-sess"
    assert clone.__dict__["_store"]._conn is None
    assert len(_read_rows(unload_lab.home / "lcm.db")) == 3


def test_shared_unload_deadline_honored_under_sqlite_contention(unload_lab, monkeypatch):
    """Council Astra #5: closing 4 contended clones must share one bounded deadline."""
    monkeypatch.setenv("LCM_SHUTDOWN_COMPACTION_WAIT_S", "0.05")
    proto, ctx = unload_lab.register()
    clones = [proto.clone_for_agent() for _ in range(4)]
    for i, clone in enumerate(clones):
        clone.on_session_start(f"c{i}", platform="cli")
        clone.ingest([{"role": "user", "content": f"row {i}"}])
        clone.drain_rollup_maintenance(timeout=5)

    blocker = sqlite3.connect(unload_lab.home / "lcm.db", isolation_level=None)
    blocker.execute("BEGIN IMMEDIATE")
    try:
        started = time.monotonic()
        ctx.unload_callbacks[0]()
        elapsed = time.monotonic() - started
    finally:
        blocker.execute("ROLLBACK")
        blocker.close()

    assert elapsed < 0.5, f"unload exceeded shared deadline: {elapsed:.3f}s"
    for clone in clones:
        assert clone.__dict__["_store"]._conn is None
        assert clone.__dict__["_dag"]._conn is None
        assert clone.__dict__["_lifecycle"]._conn is None
    (unload_lab.home / "lcm.db").unlink()


def test_fresh_import_reload_leaks_zero_threads_and_zero_clones(unload_lab, monkeypatch):
    """Council Astra #6 / Neon #13: repeated fresh-import reloads leak 0 workers and 0 clones."""
    monkeypatch.setenv("LCM_TEMPORAL_ROLLUPS_ENABLED", "1")
    before = {t.ident for t in threading.enumerate() if "lcm-" in t.name}
    wrefs = []

    for i in range(4):
        pkg_name = f"_lcm2230_leak_{i}_{id(unload_lab)}"
        pkg = _load_fresh_package(pkg_name)

        def run_generation(mod, idx):
            manager = SimpleNamespace(_context_engine=None, home_path=unload_lab.home)
            ctx = SimpleNamespace(
                _manager=manager,
                _load_abandoned=False,
                context_engine_tool_handlers_receive_messages=True,
                hooks={},
                tools={},
                commands={},
                unload_callbacks=[],
            )
            registered = []
            ctx.register_context_engine = lambda e: (registered.append(e), setattr(manager, "_context_engine", e))
            ctx.register_skill = lambda *a, **k: None
            ctx.register_system_prompt_section = lambda *a: None
            ctx.register_hook = lambda n, h: ctx.hooks.update({n: h})
            ctx.register_tool = lambda **k: ctx.tools.update({k["name"]: k["handler"]})
            ctx.register_command = lambda n, h, **k: ctx.commands.update({n: h})
            ctx.on_unload = ctx.unload_callbacks.append
            mod.register(ctx)
            clone = registered[-1].clone_for_agent()
            clone.on_session_start(f"gen-{idx}", platform="cli")
            clone.ingest([{"role": "user", "content": f"gen turn {idx}"}])
            clone._schedule_rollup_maintenance(clone._conversation_id)
            clone.drain_rollup_maintenance(timeout=5)
            ref = weakref.ref(clone)
            ctx.unload_callbacks[0]()
            return ref

        wrefs.append(run_generation(pkg, i))
        del pkg
        for key in list(sys.modules):
            if key == pkg_name or key.startswith(pkg_name + "."):
                sys.modules.pop(key, None)
        gc.collect()

    leaked_threads = [t.name for t in threading.enumerate() if "lcm-" in t.name and t.ident not in before]
    assert leaked_threads == []
    assert [i for i, ref in enumerate(wrefs) if ref() is not None] == []
    (unload_lab.home / "lcm.db").unlink()


def test_optional_stores_public_methods_and_permanent_shutdown(unload_lab, monkeypatch):
    """Council Neon #5/#12/#14: optional stores & public methods work after unload; shutdown stays closed."""
    monkeypatch.setenv("LCM_ASSERTIONS_ENABLED", "1")
    monkeypatch.setenv("LCM_ENTITIES_ENABLED", "1")
    monkeypatch.setenv("LCM_QUERY_VIEWS_ENABLED", "1")
    proto, ctx = unload_lab.register()
    clone = proto.clone_for_agent()
    clone.on_session_start("opt-s", platform="cli")
    clone.ingest([{"role": "user", "content": "optional store check"}])
    assert clone._assertions is not None
    assert clone._entities is not None
    assert clone._query_views is not None

    ctx.unload_callbacks[0]()
    assert clone.__dict__["_assertions"]._conn is None
    assert clone.__dict__["_entities"]._conn is None
    assert clone.__dict__["_query_views"]._conn is None

    status = clone.get_status()
    identity = clone.get_runtime_identity()
    rotate_preview = clone.rotate_active_session(apply=False)
    query_state = json.loads(clone.handle_tool_call("lcm_query_state", {"subject": "optional"}))
    clone.rollover_session("opt-s", "opt-s-2", [], carry_over_context=False)

    assert status["runtime_identity"]["session_id"] == "opt-s"
    assert identity["session_id"] == "opt-s"
    assert isinstance(rotate_preview, dict)
    assert isinstance(query_state, dict)
    assert clone._session_id == "opt-s-2"
    assert clone.__dict__["_store"]._conn is None
    assert clone.__dict__["_assertions"]._conn is None
    assert clone.__dict__["_entities"]._conn is None
    assert clone.__dict__["_query_views"]._conn is None

    # Explicit shutdown is permanent and never resurrects.
    clone.shutdown()
    assert clone._stable_use_closed is True
    with pytest.raises(RuntimeError, match="closed"):
        clone.on_session_start("zombie", platform="cli")
    (unload_lab.home / "lcm.db").unlink()


def test_deleted_preexisting_vs_brand_new_and_reload_after_wipe(unload_lab):
    """Pre-existing DB deleted before open is never recreated; brand-new & wiped+reloaded profiles work."""
    # 1. Pre-existing DB on disk -> lazy unload -> operator deletes DB -> stale clone must NOT recreate.
    unload_lab.home.mkdir(parents=True, exist_ok=True)
    db = unload_lab.home / "lcm.db"
    sqlite3.connect(db).close()
    proto1, ctx1 = unload_lab.register()
    stale = proto1.clone_for_agent()
    ctx1.unload_callbacks[0]()
    db.unlink()
    stale.on_session_start("stale", platform="cli")
    assert not db.exists()
    with pytest.raises(sqlite3.OperationalError):
        stale._ensure_storage()
    assert not db.exists()

    # 2. Reload after wipe -> new registration's clone creates a fresh DB cleanly.
    proto2, ctx2 = unload_lab.register(manager=ctx1._manager)
    fresh = proto2.clone_for_agent()
    fresh.on_session_start("fresh-after-wipe", platform="cli")
    fresh.ingest([{"role": "user", "content": "fresh start"}])
    assert _read_rows(db) == [("fresh-after-wipe", "fresh-after-wipe", "user", "fresh start")]
    ctx2.unload_callbacks[0]()
    db.unlink()

    # 3. Brand-new profile (no DB existed at unload) -> unloaded clone creates DB on first session and releases.
    proto3, ctx3 = unload_lab.register(manager=ctx1._manager)
    clone3 = proto3.clone_for_agent()
    ctx3.unload_callbacks[0]()
    assert not db.exists()
    clone3.on_session_start("first-ever", platform="cli")
    clone3.ingest([{"role": "user", "content": "brand new"}])
    assert clone3.__dict__["_store"]._conn is None
    assert _read_rows(db) == [("first-ever", "first-ever", "user", "brand new")]
    db.unlink()


def test_profile_scoped_hook_ignores_foreign_home_and_mismatched_manager(unload_lab, tmp_path):
    proto, ctx = unload_lab.register(profile_scoped=True)
    local, foreign = proto.clone_for_agent(), proto.clone_for_agent()
    foreign_home = tmp_path / "other-profile"
    sid = "same-session"
    local.on_session_start(sid, platform="cli", conversation_id="same-lane")
    foreign.on_session_start(sid, platform="cli", conversation_id="same-lane", hermes_home=str(foreign_home))
    local_history = [
        {"role": "user", "content": "local q"},
        {"role": "assistant", "content": "local a"},
    ]
    foreign.ingest([{"role": "user", "content": "foreign q"}])
    ctx.hooks["post_llm_call"](
        session_id=sid, conversation_id="same-lane", platform="cli", conversation_history=local_history,
    )
    assert _read_rows(unload_lab.home / "lcm.db") == [
        (sid, "same-lane", "user", "local q"),
        (sid, "same-lane", "assistant", "local a"),
    ]
    assert _read_rows(foreign_home / "lcm.db") == [(sid, "same-lane", "user", "foreign q")]

    # Mismatched manager.home_path must not write into primary home.
    ctx._manager.home_path = tmp_path / "third-profile"
    ctx.hooks["post_llm_call"](
        session_id="unmatched", platform="cli",
        conversation_history=[{"role": "user", "content": "foreign turn"}],
    )
    assert [r for r in _read_rows(unload_lab.home / "lcm.db") if r[0] == "unmatched"] == []


def test_existing_sqlite_target_handles_windows_unc_paths(monkeypatch):
    """Windows UNC paths rewrite ``file://host/share`` to atomic empty-authority ``file:////host/share?mode=rw``."""
    monkeypatch.setattr(Path, "is_file", lambda _self: True)
    monkeypatch.setattr(Path, "resolve", lambda self: self)
    monkeypatch.setattr(Path, "as_uri", lambda _self: "file://fileserver/share/lcm.db")
    target, use_uri = db_bootstrap.existing_sqlite_target(r"\\fileserver\share\lcm.db")
    assert use_uri is True
    assert target == "file:////fileserver/share/lcm.db?mode=rw"


def test_update_from_response_persists_telemetry_and_closes_reopen_race(unload_lab):
    """Unloaded clones persist compaction telemetry via update_from_response and never leak on unleased reopen."""
    engine, ctx = unload_lab.register()
    engine.on_session_start("ufr", platform="cli")
    engine.ingest([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}])
    engine.update_from_response({"prompt_tokens": 111})
    ctx.unload_callbacks[0]()
    assert engine.__dict__["_store"]._conn is None

    engine.update_from_response({"prompt_tokens": 222})
    assert engine.__dict__["_store"]._conn is None
    with engine._storage_lease():
        tel = engine._store.read_compaction_telemetry("ufr")
    assert tel and tel.get("last_observed_prompt_tokens") == 222
    assert not engine._has_open_physical_connections()

    # Unleased reopen racing last lease exit must still close handles cleanly.
    store = engine.__dict__["_store"]
    orig_reopen = store._reopen_connection
    entered, proceed = threading.Event(), threading.Event()
    lease_entered, lease_release = threading.Event(), threading.Event()

    def slow_reopen(**kwargs):
        entered.set()
        assert proceed.wait(5)
        return orig_reopen(**kwargs)

    # Deterministic barrier check: unleased reopen racing last lease exit closes handles cleanly.
    store._reopen_connection = slow_reopen
    try:
        def hold_lease():
            with engine._storage_lease():
                lease_entered.set()
                assert lease_release.wait(5)

        def unleased_touch():
            assert lease_entered.wait(5)
            _ = engine._store

        with ThreadPoolExecutor(max_workers=2) as pool:
            f_hold = pool.submit(hold_lease)
            f_touch = pool.submit(unleased_touch)
            assert entered.wait(5)
            lease_release.set()
            time.sleep(0.05)
            proceed.set()
            f_touch.result(timeout=5)
            f_hold.result(timeout=5)
    finally:
        store._reopen_connection = orig_reopen
    assert not engine._has_open_physical_connections()
    (unload_lab.home / "lcm.db").unlink()


def test_concurrent_ingest_and_shutdown_do_not_deadlock(unload_lab, monkeypatch):
    """Shutdown waits for active storage leases before taking _storage_lock, avoiding ABBA deadlock with ingest."""
    engine, ctx = unload_lab.register()
    engine.on_session_start("dl", platform="cli")
    engine.ingest([{"role": "user", "content": "init"}])
    ctx.unload_callbacks[0]()
    entered, proceed = threading.Event(), threading.Event()
    orig_prep = engine._prepare_ingest_ledger

    def paused_prep(*args, **kwargs):
        entered.set()
        assert proceed.wait(5)
        return orig_prep(*args, **kwargs)

    monkeypatch.setattr(engine, "_prepare_ingest_ledger", paused_prep)
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_ing = pool.submit(
            engine.ingest,
            [{"role": "user", "content": "init"}, {"role": "assistant", "content": "r1"}],
        )
        assert entered.wait(5)
        f_shut = pool.submit(engine.shutdown)
        time.sleep(0.05)
        proceed.set()
        f_ing.result(timeout=5)
        f_shut.result(timeout=5)
    assert engine._stable_use_closed and not engine._has_open_physical_connections()
    (unload_lab.home / "lcm.db").unlink()


def test_failed_reopen_closes_conn_and_enforces_schema_version(unload_lab):
    """Failed _reopen_connection closes & clears _conn so refused schema versions cannot leak or bypass guards."""
    engine, ctx = unload_lab.register()
    engine.on_session_start("sv", platform="cli")
    engine.ingest([{"role": "user", "content": "ok"}])
    ctx.unload_callbacks[0]()
    db = unload_lab.home / "lcm.db"
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("INSERT OR REPLACE INTO metadata (key, value) VALUES ('schema_version', '99999')")
        conn.commit()
    for _ in range(4):
        with engine._storage_lease():
            with pytest.raises(db_bootstrap.SchemaVersionTooNewError):
                _ = engine._store
        assert engine.__dict__["_store"]._conn is None
        assert engine.__dict__["_dag"]._conn is None
        assert engine.__dict__["_lifecycle"]._conn is None
    db.unlink()


def test_multiple_detached_pending_tails_sharing_store_flush_after_unload(unload_lab, tmp_path, monkeypatch):
    """All detached pending tails sharing one unloaded store reopen and flush cleanly."""
    from hermes_lcm import engine as engine_mod

    monkeypatch.setattr(engine_mod, "_SESSION_END_BUSY_TIMEOUT_MS", 50)
    monkeypatch.setenv("LCM_TEMPORAL_ROLLUPS_ENABLED", "0")
    engine, ctx = unload_lab.register()
    engine.on_session_start("t1", platform="cli")
    engine.ingest([{"role": "user", "content": "m1"}])
    db_a = unload_lab.home / "lcm.db"
    home_b = tmp_path / "profiles" / "second"
    blocker = sqlite3.connect(db_a, isolation_level=None)
    try:
        blocker.execute("BEGIN IMMEDIATE")
        engine.on_session_end("t1", [{"role": "user", "content": "m1"}, {"role": "assistant", "content": "tail1"}])
        engine.on_session_end(
            "t1",
            [{"role": "user", "content": "m1"}, {"role": "assistant", "content": "tail1"}, {"role": "user", "content": "tail2"}],
        )
        assert len(engine._pending_session_tails) >= 2
        old_store = engine._pending_session_tails[0]["store"]
        assert all(t["store"] is old_store for t in engine._pending_session_tails)
        engine._rebind_storage_for_home(str(home_b))
        monkeypatch.setenv("LCM_SHUTDOWN_COMPACTION_WAIT_S", "0.05")
        ctx.unload_callbacks[0]()
        assert old_store._conn is None and getattr(old_store, "_released_by_unload", False) is True
    finally:
        try:
            blocker.execute("ROLLBACK")
        except sqlite3.Error:
            pass
        blocker.close()
    engine.shutdown()
    contents = {row[3] for row in _read_rows(db_a)}
    assert {"m1", "tail1", "tail2"}.issubset(contents)
    db_a.unlink()
    (home_b / "lcm.db").unlink()


def test_reopen_enforces_store_guard_and_fixed_relative_identity(unload_lab, tmp_path, monkeypatch):
    """Reopen re-checks StoreGuard ownership and stays bound to original open-time identity across chdir."""
    from hermes_lcm.store_owner import StoreOwnerRefused

    shared_db = tmp_path / "shared-guarded.db"
    monkeypatch.setenv("LCM_DATABASE_PATH", str(shared_db))
    monkeypatch.setenv("LCM_ALLOW_SHARED_DATABASE", "false")
    e1, c1 = unload_lab.register()
    e1.on_session_start("s1", platform="cli")
    e1.ingest([{"role": "user", "content": "before"}])
    c1.unload_callbacks[0]()
    with closing(sqlite3.connect(shared_db)) as conn:
        conn.execute("INSERT OR REPLACE INTO metadata (key, value) VALUES ('profile:owner', 'foreign-profile')")
        conn.commit()
    with e1._storage_lease():
        with pytest.raises(StoreOwnerRefused):
            _ = e1._store
    assert not e1._has_open_physical_connections()
    shared_db.unlink()

    dir_a = tmp_path / "cwd_a"
    dir_b = tmp_path / "cwd_b"
    dir_a.mkdir()
    dir_b.mkdir()
    monkeypatch.chdir(dir_a)
    monkeypatch.setenv("LCM_DATABASE_PATH", "rel.db")
    monkeypatch.setenv("LCM_ALLOW_SHARED_DATABASE", "true")
    e2, c2 = unload_lab.register()
    e2.on_session_start("rel", platform="cli")
    e2.ingest([{"role": "user", "content": "in_a_1"}])
    c2.unload_callbacks[0]()
    monkeypatch.chdir(dir_b)
    sqlite3.connect(dir_b / "rel.db").close()
    e2.ingest([{"role": "user", "content": "in_a_1"}, {"role": "assistant", "content": "in_a_2"}])
    assert not e2._has_open_physical_connections()
    assert [r[3] for r in _read_rows(dir_a / "rel.db")] == ["in_a_1", "in_a_2"]
    with closing(sqlite3.connect(dir_b / "rel.db")) as conn:
        assert conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall() == []
    (dir_a / "rel.db").unlink()
    (dir_b / "rel.db").unlink()


def test_group_closing_blocks_rebind_and_clamps_overflow_deadline(unload_lab, tmp_path, monkeypatch):
    """group.closing blocks foreign-profile rebind immediately, and huge timeout values clamp without OverflowError."""
    from hermes_lcm.engine_registry import _unload_deadline_seconds

    monkeypatch.setenv("LCM_SHUTDOWN_COMPACTION_WAIT_S", "1e200")
    assert _unload_deadline_seconds() == 86400.0
    monkeypatch.delenv("LCM_SHUTDOWN_COMPACTION_WAIT_S", raising=False)

    engine, _ = unload_lab.register()
    engine._unload_group.closing.set()
    with pytest.raises(RuntimeError, match="unloaded"):
        engine._rebind_storage_for_home(str(tmp_path / "other-profile"))


def test_scheduler_exits_after_busy_stop_if_idle_and_unload_drains_late_workers(unload_lab):
    """stop_if_idle arms worker exit even while busy, and unload waits for active leases before draining bg workers."""
    from hermes_lcm import maintenance_scheduler as ms

    sched = ms._ROLLUP_MAINTENANCE_SCHEDULER
    started, release = threading.Event(), threading.Event()
    sched.schedule((str(unload_lab.home / "sched.db"), "s"), lambda: (started.set(), release.wait(5)), owner=object())
    assert started.wait(5)
    assert sched.stop_if_idle(timeout=0.05) is False
    release.set()
    deadline = time.monotonic() + 3.0
    while sched._worker is not None and sched._worker.is_alive() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert sched._worker is None or not sched._worker.is_alive()

    engine, ctx = unload_lab.register()
    engine.on_session_start("phase", platform="cli")
    engine.ingest([{"role": "user", "content": "hi"}])
    in_lease, allow_spawn, worker_done = threading.Event(), threading.Event(), threading.Event()

    def active_op():
        with engine._storage_lease():
            in_lease.set()
            assert allow_spawn.wait(5)
            engine._assertion_extraction_idle.clear()

            def bg_worker():
                with closing(sqlite3.connect(unload_lab.home / "lcm.db")) as conn:
                    time.sleep(0.08)
                    conn.execute("SELECT 1").fetchone()
                engine._assertion_extraction_idle.set()
                worker_done.set()

            threading.Thread(target=bg_worker, daemon=True).start()

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_op = pool.submit(active_op)
        assert in_lease.wait(5)
        f_unload = pool.submit(ctx.unload_callbacks[0])
        time.sleep(0.03)
        allow_spawn.set()
        f_op.result(timeout=5)
        f_unload.result(timeout=5)
    assert worker_done.is_set()
    (unload_lab.home / "lcm.db").unlink()


def test_post_unload_recall_hybrid_grep_and_sender_provenance_across_reload(unload_lab):
    """Retained clones keep lcm_recall, hybrid grep, and Telegram sender provenance across unload and fresh import."""
    proto1, ctx1 = unload_lab.register()
    clone = proto1.clone_for_agent()
    clone.on_session_start("tg1", platform="telegram")
    msg1 = {"role": "user", "content": "xylophone nebula telemetry"}
    ctx1.hooks["pre_llm_call"](
        session_id="tg1", conversation_id="tg1", turn_id="turn-1",
        conversation_history=[msg1], sender_id="abc", platform="telegram",
    )
    ctx1.unload_callbacks[0]()
    clone.ingest([msg1])

    recall = json.loads(clone.handle_tool_call("lcm_recall", {"query": "xylophone"}))
    assert recall["total_results"] >= 1
    hybrid = json.loads(clone.handle_tool_call("lcm_grep", {"query": "xylophone", "mode": "hybrid"}))
    assert "error" not in hybrid and hybrid.get("results")
    assert not clone._has_open_physical_connections()

    pkg2 = unload_lab.fresh_pkg("r2_sender")
    _, ctx2 = unload_lab.register(pkg=pkg2, manager=ctx1._manager)
    msg2 = {"role": "user", "content": "follow-up after fresh import"}
    ctx2.hooks["pre_llm_call"](
        session_id="tg1", conversation_id="tg1", turn_id="turn-2",
        conversation_history=[msg1, msg2], sender_id="xyz", platform="telegram",
    )
    clone.ingest([msg1, msg2])
    ctx2.unload_callbacks[0]()
    db = unload_lab.home / "lcm.db"
    with closing(sqlite3.connect(db)) as conn:
        cols = [r[1] for r in conn.execute("PRAGMA table_info(messages)").fetchall()]
        sender_col = next(c for c in cols if "sender" in c)
        senders = [r[0] for r in conn.execute(f"SELECT {sender_col} FROM messages ORDER BY store_id").fetchall()]
    assert senders == ["telegram:abc", "telegram:xyz"]
    db.unlink()


def test_atomic_first_open_owner_scoped_leaf_prep_and_deleted_db_status_rotate(unload_lab, monkeypatch):
    """Atomic first-open never recreates deleted DB; leaf_prep unload is owner-scoped; backup_dir/status/rotate behave cleanly."""
    import contextvars
    from hermes_lcm import leaf_prep

    # 1. backup_dir & rotate_backup_path on unused unloaded engine do not open/create DB.
    e_lazy, c_lazy = unload_lab.register()
    c_lazy.unload_callbacks[0]()
    _ = e_lazy.backup_dir()
    _ = e_lazy.rotate_backup_path()
    db = unload_lab.home / "lcm.db"
    assert not db.exists() and not e_lazy._has_open_physical_connections()

    # 2. Atomic lazy first-open when file disappears between check and sqlite3.connect.
    unload_lab.home.mkdir(parents=True, exist_ok=True)
    sqlite3.connect(db).close()
    e_atom, c_atom = unload_lab.register()
    c_atom.unload_callbacks[0]()
    orig_bind = e_atom._bind_storage

    def deleting_bind(path, home=""):
        db.unlink()
        return orig_bind(path, home)

    monkeypatch.setattr(e_atom, "_bind_storage", deleting_bind)
    with e_atom._storage_lease():
        with pytest.raises(sqlite3.OperationalError):
            _ = e_atom._store
    assert not db.exists()

    # 3. Owner-scoped leaf_prep discard leaves sibling registration's queued job intact.
    ea, ca = unload_lab.register()
    eb, cb = unload_lab.register()
    lp = leaf_prep._LEAF_PREP
    with lp._condition:
        gen = lp._generations.get(str(db), 0)
        lp._jobs[(str(db), "ca")] = leaf_prep._Job(
            str(db), str(unload_lab.home), "sa", "ca", 0, gen, ea._config, "fp",
            100, 100, 1000, 50, None, None, None, contextvars.copy_context(), owner=ea._unload_group,
        )
        lp._jobs[(str(db), "cb")] = leaf_prep._Job(
            str(db), str(unload_lab.home), "sb", "cb", 0, gen, eb._config, "fp",
            100, 100, 1000, 50, None, None, None, contextvars.copy_context(), owner=eb._unload_group,
        )
    ca.unload_callbacks[0]()
    with lp._condition:
        assert (str(db), "ca") not in lp._jobs
        assert (str(db), "cb") in lp._jobs
        assert lp._generations.get(str(db), 0) == gen
        lp._jobs.pop((str(db), "cb"), None)
    cb.unload_callbacks[0]()

    # 4. get_status() and rotate_active_session() handle deleted DB cleanly after unload.
    e_del, c_del = unload_lab.register()
    e_del.on_session_start("gone", platform="cli")
    e_del.ingest([{"role": "user", "content": "gone"}])
    c_del.unload_callbacks[0]()
    db.unlink()
    st = e_del.get_status()
    assert st.get("database_missing") is True
    rot = e_del.rotate_active_session(apply=False)
    assert rot.get("ok") is False and rot.get("reason") == "database_missing"
    assert not db.exists()


def test_round3_shutdown_lock_order_with_session_methods_and_deadline_worker(unload_lab, monkeypatch):
    """Shutdown never deadlocks against concurrent session lifecycle methods or deadline workers."""
    # 1. _run_stably + shutdown + concurrent on_session_start/end/reset.
    monkeypatch.setenv("LCM_SHUTDOWN_COMPACTION_WAIT_S", "3.0")
    e1, c1 = unload_lab.register()
    e1.on_session_start("s1", platform="cli")
    e1.ingest([{"role": "user", "content": "hello lock order"}])
    entered = threading.Event()
    release = threading.Event()

    def hold_stably():
        e1._run_stably(lambda _eng: (entered.set(), release.wait(2.0)))

    def safe_call(fn):
        try:
            fn()
        except RuntimeError:
            pass

    t_hold = threading.Thread(target=hold_stably)
    t_hold.start()
    assert entered.wait(2.0)
    t_shut = threading.Thread(target=e1.shutdown)
    t_shut.start()
    time.sleep(0.04)
    t_start = threading.Thread(target=lambda: safe_call(lambda: e1.on_session_start("s2", platform="cli")))
    t_end = threading.Thread(target=lambda: safe_call(lambda: e1.on_session_end("s1", [{"role": "user", "content": "bye"}])))
    t_reset = threading.Thread(target=lambda: safe_call(e1.on_session_reset))
    t_start.start()
    t_end.start()
    t_reset.start()
    time.sleep(0.04)
    release.set()
    t0 = time.monotonic()
    for th in (t_hold, t_shut, t_start, t_end, t_reset):
        th.join(2.5)
        assert not th.is_alive()
    assert time.monotonic() - t0 < 1.5
    assert e1._stable_use_closed
    c1.unload_callbacks[0]()
    (unload_lab.home / "lcm.db").unlink()

    # 2. Deadline worker holding transferred lease ref re-entering _storage_lease during shutdown.
    e2, c2 = unload_lab.register()
    e2.on_session_start("s2", platform="cli")
    e2.ingest([{"role": "user", "content": "deadline worker test"}])
    in_worker = threading.Event()
    proceed = threading.Event()
    worker_out: list[str] = []

    def outer():
        with e2._storage_lease():
            with tools._deadline_worker_context(engine=e2):
                def inner():
                    in_worker.set()
                    proceed.wait(2.0)
                    with e2._storage_lease():
                        return "nested-ok"
                worker_out.append(tools._run_within_deadline(inner, remaining_s=3.0, name="r3-nested"))

    t_outer = threading.Thread(target=outer)
    t_outer.start()
    assert in_worker.wait(2.0)
    t_shut2 = threading.Thread(target=e2.shutdown)
    t_shut2.start()
    time.sleep(0.04)
    proceed.set()
    t0 = time.monotonic()
    t_outer.join(2.5)
    t_shut2.join(2.5)
    assert not t_outer.is_alive() and not t_shut2.is_alive()
    assert worker_out == ["nested-ok"]
    assert time.monotonic() - t0 < 1.5
    assert e2._stable_use_closed
    c2.unload_callbacks[0]()
    (unload_lab.home / "lcm.db").unlink()


def test_round3_failed_tail_reopen_preserves_unload_flag_and_pre_rebind_workers_joined(
    unload_lab, tmp_path, monkeypatch,
):
    """Failed _reopen_connection preserves _released_by_unload and unload joins pre-rebind DB workers."""
    from hermes_lcm import store as store_mod

    h_a = tmp_path / "r3_tail_a"
    h_b = tmp_path / "r3_tail_b"
    h_a.mkdir()
    h_b.mkdir()
    from hermes_lcm.config import LCMConfig

    group = EngineUnloadGroup()
    engine = LCMEngine(
        config=LCMConfig(embeddings_enabled=False, temporal_rollups_enabled=False),
        hermes_home=str(h_a),
    )
    group.register_engine(engine)
    engine.on_session_start("s3", platform="cli")
    engine.ingest([{"role": "user", "content": "m1"}])
    blocker = sqlite3.connect(str(h_a / "lcm.db"), timeout=0.05)
    blocker.execute("BEGIN IMMEDIATE")
    try:
        engine.on_session_end("s3", [{"role": "user", "content": "m1"}, {"role": "assistant", "content": "tail1"}])
        assert engine._pending_session_tails
        old_store = engine._pending_session_tails[0]["store"]
        engine.on_session_start("s3b", platform="cli", hermes_home=str(h_b))
        group.unload()
        assert old_store._conn is None and getattr(old_store, "_released_by_unload", False)
        orig_open = store_mod.open_connection
        monkeypatch.setattr(
            store_mod,
            "open_connection",
            lambda *_a, **_kw: (_ for _ in ()).throw(sqlite3.OperationalError("transient busy")),
        )
        with pytest.raises(sqlite3.OperationalError):
            old_store._reopen_connection()
        assert getattr(old_store, "_released_by_unload", False) is True
        monkeypatch.setattr(store_mod, "open_connection", orig_open)
    finally:
        blocker.rollback()
        blocker.close()
    db_bootstrap.join_background_db_workers_for_paths([h_a / "lcm.db"], 2.0)
    engine._retry_pending_session_tails(exiting=False)
    assert not engine._pending_session_tails
    assert old_store._conn is None
    assert [r[3] for r in _read_rows(h_a / "lcm.db")] == ["m1", "tail1"]
    (h_a / "lcm.db").unlink()
    (h_b / "lcm.db").unlink()


def test_round3_no_abba_deadlock_between_write_lock_and_storage_lock(unload_lab, tmp_path):
    """Store close/reopen remain lock-free so _write_lock and _storage_lock never ABBA-deadlock."""
    from hermes_lcm.config import LCMConfig

    # Before unload: _write_lock -> _storage_lock vs _storage_lock -> _close_connection.
    h1 = tmp_path / "abba1"
    h1.mkdir()
    e1 = LCMEngine(
        config=LCMConfig(embeddings_enabled=False, temporal_rollups_enabled=False),
        hermes_home=str(h1),
    )
    e1.on_session_start("s1", platform="cli")
    e1.ingest([{"role": "user", "content": "init"}])
    b1 = threading.Barrier(2, timeout=2.0)

    def t1_write():
        with e1._store._write_lock:
            b1.wait()
            with e1._storage_lock:
                pass

    def t1_close():
        with e1._storage_lock:
            b1.wait()
            e1._store._close_connection(checkpoint_wait=0.05)

    th1a, th1b = threading.Thread(target=t1_write), threading.Thread(target=t1_close)
    th1a.start()
    th1b.start()
    th1a.join(5.0)
    th1b.join(5.0)
    assert not th1a.is_alive() and not th1b.is_alive()
    e1.shutdown()
    db_bootstrap.join_background_db_workers_for_paths([h1 / "lcm.db"], 2.0)
    (h1 / "lcm.db").unlink()

    # After unload: _write_lock -> _storage_lock vs _storage_lock -> _reopen_if_leased_locked.
    h2 = tmp_path / "abba2"
    h2.mkdir()
    db2 = h2 / "shared.db"
    g2 = EngineUnloadGroup()
    e2 = LCMEngine(
        config=LCMConfig(
            database_path=str(db2),
            allow_shared_database=True,
            embeddings_enabled=False,
            temporal_rollups_enabled=False,
        ),
        hermes_home=str(h2),
    )
    g2.register_engine(e2)
    e2.on_session_start("s2", platform="cli")
    e2.ingest([{"role": "user", "content": "init2"}])
    g2.unload()
    b2 = threading.Barrier(2, timeout=2.0)

    def t2_rebind():
        with e2._store._write_lock:
            b2.wait()
            with e2._storage_lock:
                pass

    def t2_reopen():
        with e2._storage_lease():
            with e2._storage_lock:
                b2.wait()
                e2._reopen_if_leased_locked()

    th2a, th2b = threading.Thread(target=t2_rebind), threading.Thread(target=t2_reopen)
    th2a.start()
    th2b.start()
    th2a.join(5.0)
    th2b.join(5.0)
    assert not th2a.is_alive() and not th2b.is_alive()
    db2.unlink()


def test_round3_retrieval_fixed_db_identity_across_chdir_and_manager_isolation(
    unload_lab, tmp_path, monkeypatch,
):
    """Retrieval stays bound to fixed db_identity across chdir(), and manager registries stay isolated."""
    from hermes_lcm import engine_registry
    from hermes_lcm.config import LCMConfig

    d_a = tmp_path / "chdir_a"
    d_b = tmp_path / "chdir_b"
    d_a.mkdir()
    d_b.mkdir()
    monkeypatch.chdir(d_a)
    g_a = EngineUnloadGroup()
    e_a = LCMEngine(config=LCMConfig(database_path="rel.db"), hermes_home=str(d_a))
    g_a.register_engine(e_a)
    e_a.on_session_start("s6", platform="cli")
    e_a.ingest([{"role": "user", "content": "ALPHA_MARKER SECRET_TOKEN_R3"}])

    monkeypatch.chdir(d_b)
    e_b = LCMEngine(config=LCMConfig(database_path="rel.db"), hermes_home=str(d_b))
    e_b.on_session_start("s6", platform="cli")
    e_b.ingest([{"role": "user", "content": "FOREIGN_MARKER SECRET_TOKEN_R3"}])
    e_b.shutdown()
    g_a.unload()

    ft = tools._lcm_grep_full_text_with_deadline(
        {"query": "SECRET_TOKEN_R3", "scope": "all", "mode": "full_text"},
        engine=e_a,
        deadline=time.monotonic() + 3.0,
    )
    hyb = tools.lcm_grep({"query": "SECRET_TOKEN_R3", "scope": "all", "mode": "hybrid"}, engine=e_a)
    rec = tools.lcm_recall({"query": "SECRET_TOKEN_R3", "scope": "all"}, engine=e_a)
    for out in (json.dumps(ft), hyb, rec):
        assert "ALPHA_MARKER" in out and "FOREIGN_MARKER" not in out
    db_bootstrap.join_background_db_workers_for_paths([d_a / "rel.db", d_b / "rel.db"], 2.0)
    (d_a / "rel.db").unlink()
    (d_b / "rel.db").unlink()

    # Sibling manager registries stay isolated across DIFFERENT profiles while
    # sharing live bindings on the SAME profile (preventing duplicate writes).
    reg_a = engine_registry._ManagerEngineRegistry()
    reg_b = engine_registry._ManagerEngineRegistry()
    h_m = tmp_path / "mgr_iso_a"
    h_other = tmp_path / "mgr_iso_b"
    h_m.mkdir()
    h_other.mkdir()
    g_m = EngineUnloadGroup()
    e_m = LCMEngine(config=LCMConfig(database_path=str(h_m / "a.db")), hermes_home=str(h_m))
    g_m.register_engine(e_m)
    engine_registry.bind_engine_manager_registry(e_m, reg_a)
    e_m.on_session_start("shared_sess", platform="cli")
    assert engine_registry.resolve_active_lcm_engine(session_id="shared_sess", registry=reg_a, hermes_home=str(h_m)) is e_m
    assert engine_registry.resolve_active_lcm_engine(session_id="shared_sess", registry=reg_b, hermes_home=str(h_m)) is e_m
    assert engine_registry.resolve_active_lcm_engine(session_id="shared_sess", registry=reg_b, hermes_home=str(h_other)) is None
    assert engine_registry.has_resident_lcm_engine(registry=reg_a, hermes_home=str(h_m))
    assert not engine_registry.has_resident_lcm_engine(registry=reg_b, hermes_home=str(h_m))
    for token, home, expected in (
        (e_m._module_load_token, h_m, True),
        (object(), h_m, False),
        (e_m._module_load_token, h_other, False),
    ):
        assert engine_registry.has_resident_lcm_engine(
            registry=reg_b, same_module_token=token, same_module_home=str(home),
        ) is expected
    assert not engine_registry.has_resident_lcm_engine(registry=reg_b, hermes_home=str(h_other))
    assert engine_registry.has_resident_lcm_engine() is True
    # #753 empty-lifecycle GC must protect live bound sessions across sibling managers sharing a DB.
    assert "shared_sess" in engine_registry.live_bound_session_ids(registry=reg_a)
    assert "shared_sess" in engine_registry.live_bound_session_ids(registry=reg_b)
    g_m.unload()
    e_m.shutdown()
    (h_m / "a.db").unlink()


def test_round3_optional_store_cleanup_vector_mid_close_and_tail_release(
    unload_lab, tmp_path, monkeypatch,
):
    """Optional stores close failed setup handles, vector retirement waits mid-close, and tails release cleanly."""
    from hermes_lcm import assertion_store, entity_store, retrieval_core
    from hermes_lcm.config import LCMConfig
    from hermes_lcm.store import MessageStore

    # 1. VectorStore keeps its exact close() surface without adding _close_connection.
    assert not hasattr(VectorStore, "_close_connection")

    # 2. AssertionStore & EntityStore close opened handle when setup raises inside open_connection.
    db_ae = tmp_path / "ae.db"
    MessageStore(db_ae).close()
    ast_store = assertion_store.AssertionStore(db_ae)
    ast_store.close()
    monkeypatch.setattr(
        assertion_store,
        "configure_connection",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    with pytest.raises(RuntimeError):
        ast_store._reopen_connection()
    assert ast_store._conn is None

    ent_store = entity_store.EntityStore(db_ae, profile_key="r3")
    ent_store.close()
    monkeypatch.setattr(
        entity_store,
        "configure_connection",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    with pytest.raises(RuntimeError):
        ent_store._reopen_connection()
    assert ent_store._conn is None
    db_bootstrap.join_background_db_workers_for_paths([db_ae], 2.0)
    db_ae.unlink()

    # 3. retire_vector_stores_for_owner waits until a concurrent mid-close finishes.
    h_v = tmp_path / "vec_wait"
    h_v.mkdir()
    e_v = LCMEngine(config=LCMConfig(), hermes_home=str(h_v))
    g_v = EngineUnloadGroup()
    g_v.register_engine(e_v)
    e_v.on_session_start("sv", platform="cli")
    e_v.ingest([{"role": "user", "content": "vec"}])
    _vs, lease, transient = _acquire_vector_store(e_v, vector_store_cls=VectorStore, scan_rows=None)
    assert not transient and lease is not None
    with lease:
        pass
    in_close = threading.Event()
    allow_close = threading.Event()
    orig_vs_close = VectorStore.close

    def slow_close(self_vs):
        in_close.set()
        allow_close.wait(2.0)
        return orig_vs_close(self_vs)

    monkeypatch.setattr(VectorStore, "close", slow_close)
    t_ret1 = threading.Thread(target=lambda: retrieval_core.retire_vector_stores_for_owner(g_v, timeout=3.0))
    t_ret1.start()
    assert in_close.wait(2.0)
    ret2_done = threading.Event()
    t_ret2 = threading.Thread(
        target=lambda: (retrieval_core.retire_vector_stores_for_owner(g_v, timeout=3.0), ret2_done.set()),
    )
    t_ret2.start()
    time.sleep(0.08)
    assert not ret2_done.is_set()
    allow_close.set()
    t_ret1.join(2.5)
    t_ret2.join(2.5)
    assert ret2_done.is_set()
    monkeypatch.setattr(VectorStore, "close", orig_vs_close)
    g_v.unload()
    (h_v / "lcm.db").unlink()

    # 4. Failed profile rebind leaving _storage_ready=False still releases detached tail on unload.
    h_t1 = tmp_path / "tail_fail_rebind"
    h_t1.mkdir()
    g_t1 = EngineUnloadGroup()
    e_t1 = LCMEngine(
        config=LCMConfig(embeddings_enabled=False, temporal_rollups_enabled=False),
        hermes_home=str(h_t1),
    )
    g_t1.register_engine(e_t1)
    e_t1.on_session_start("st1", platform="cli")
    e_t1.ingest([{"role": "user", "content": "u1"}])
    blk1 = sqlite3.connect(str(h_t1 / "lcm.db"), timeout=0.05)
    blk1.execute("BEGIN IMMEDIATE")
    try:
        e_t1.on_session_end("st1", [{"role": "user", "content": "u1"}, {"role": "assistant", "content": "a1"}])
        assert e_t1._pending_session_tails
        monkeypatch.setattr(
            e_t1,
            "_bind_storage",
            lambda *_a, **_kw: (_ for _ in ()).throw(sqlite3.OperationalError("bad target")),
        )
        with pytest.raises(sqlite3.OperationalError):
            e_t1.on_session_start("st1b", platform="cli", hermes_home=str(tmp_path / "bad_rebind"))
        assert not e_t1._storage_ready
        g_t1.unload()
        assert all(t["store"]._conn is None for t in e_t1._pending_session_tails)
    finally:
        blk1.rollback()
        blk1.close()
    with e_t1._storage_lease():
        e_t1._retry_pending_session_tails(exiting=False)
    assert not e_t1._pending_session_tails
    (h_t1 / "lcm.db").unlink()

    # 5. Shutdown under write contention still closes remaining open detached tail stores.
    h_t2 = tmp_path / "tail_shutdown_lock"
    h_t2.mkdir()
    e_t2 = LCMEngine(
        config=LCMConfig(embeddings_enabled=False, temporal_rollups_enabled=False),
        hermes_home=str(h_t2),
    )
    e_t2.on_session_start("st2", platform="cli")
    e_t2.ingest([{"role": "user", "content": "u2"}])
    blk2 = sqlite3.connect(str(h_t2 / "lcm.db"), timeout=0.05)
    blk2.execute("BEGIN IMMEDIATE")
    try:
        e_t2.on_session_end("st2", [{"role": "user", "content": "u2"}, {"role": "assistant", "content": "a2"}])
        e_t2.shutdown()
    finally:
        blk2.rollback()
        blk2.close()
    db_bootstrap.join_background_db_workers_for_paths([h_t2 / "lcm.db"], 2.0)
    (h_t2 / "lcm.db").unlink()


def test_round3_late_worker_fences_and_exit_hook_unregistration(unload_lab, tmp_path, monkeypatch):
    """Closing owners reject late leaf_prep/scheduler jobs, suppress post-unload DB workers, and unregister exit hooks."""
    import contextvars
    from hermes_lcm import engine_registry, leaf_prep, maintenance_scheduler
    from hermes_lcm.config import LCMConfig

    # 1. leaf_prep and maintenance_scheduler reject work for closing owners/gates.
    g_closed = EngineUnloadGroup()
    g_closed.unload()
    enq_called: list[int] = []
    job = leaf_prep._Job(
        str(tmp_path / "lp.db"), str(tmp_path), "s11", "c11", 1, 0, LCMConfig(), "fp",
        100, 1000, 10000, 1000, None, None, None, contextvars.copy_context(), owner=g_closed,
    )
    assert not leaf_prep._LEAF_PREP.enqueue(job)
    assert not maintenance_scheduler._ROLLUP_MAINTENANCE_SCHEDULER.schedule(
        "owner-closed", lambda: enq_called.append(1), gate=g_closed.closing,
    )
    assert not enq_called

    # 2. Post-unload first storage open suppresses background DB workers.
    h_sup = tmp_path / "post_unload_sup"
    h_sup.mkdir()
    e_sup = LCMEngine(config=LCMConfig(), hermes_home=str(h_sup))
    g_sup = EngineUnloadGroup()
    g_sup.register_engine(e_sup)
    g_sup.unload()
    seen_suppressed: list[bool] = []
    orig_bind = e_sup._bind_storage

    def spy_bind(db_path, home=""):
        seen_suppressed.append(db_bootstrap._SUPPRESS_BACKGROUND_DB_WORKERS.get())
        return orig_bind(db_path, home)

    monkeypatch.setattr(e_sup, "_bind_storage", spy_bind)
    with e_sup._storage_lease():
        e_sup._ensure_storage()
    assert seen_suppressed == [True]
    (h_sup / "lcm.db").unlink()

    # 3. Late pending-tail flush after unload unregisters atexit hook when idle.
    h_hook = tmp_path / "late_hook"
    h_hook.mkdir()
    g_hook = EngineUnloadGroup()
    e_hook = LCMEngine(config=LCMConfig(), hermes_home=str(h_hook))
    g_hook.register_engine(e_hook)
    e_hook.on_session_start("s13", platform="cli")
    e_hook.ingest([{"role": "user", "content": "u13"}])
    blk = sqlite3.connect(str(h_hook / "lcm.db"), timeout=0.05)
    blk.execute("BEGIN IMMEDIATE")
    try:
        e_hook.on_session_end("s13", [{"role": "user", "content": "u13"}, {"role": "assistant", "content": "a13"}])
        assert maintenance_scheduler._EXIT_TAIL_FLUSH_REGISTERED
        g_hook.unload()
    finally:
        blk.rollback()
        blk.close()
    with e_hook._storage_lease():
        e_hook._retry_pending_session_tails(exiting=False)
    assert not e_hook._pending_session_tails
    assert engine_registry.no_live_unload_groups()
    assert not maintenance_scheduler._EXIT_TAIL_FLUSH_REGISTERED
    (h_hook / "lcm.db").unlink()


def test_round4_exit_hook_lock_order_legacy_host_and_late_worker_cleanup(unload_lab, tmp_path, monkeypatch):
    """Exit hooks stay registered without unload, never ABBA-deadlock with schedule(), and drop after late worker exit."""
    from hermes_lcm import engine_registry, maintenance_scheduler
    from hermes_lcm.config import LCMConfig

    # 1. Host without ctx.on_unload never unregisters #1397 exit hooks on pending-tail drain.
    monkeypatch.setattr(engine_registry, "_COMPLETED_UNLOAD_GROUPS", 0)
    h_no = tmp_path / "r4_no_unload"
    h_no.mkdir()
    e_no = LCMEngine(config=LCMConfig(embeddings_enabled=False, temporal_rollups_enabled=False), hermes_home=str(h_no))
    e_no.on_session_start("sno", platform="cli")
    e_no.ingest([{"role": "user", "content": "u0"}])
    with maintenance_scheduler._EMBEDDING_MAINTENANCE_SCHEDULER._condition:
        with maintenance_scheduler._EXIT_HOOK_LOCK:
            maintenance_scheduler._EMBEDDING_EXIT_QUIESCE_REGISTERED = True
    blk = sqlite3.connect(str(h_no / "lcm.db"), timeout=0.05)
    blk.execute("BEGIN IMMEDIATE")
    try:
        e_no.on_session_end("sno", [{"role": "user", "content": "u0"}, {"role": "assistant", "content": "a0"}])
    finally:
        blk.rollback()
        blk.close()
    e_no._retry_pending_session_tails(exiting=False)
    assert maintenance_scheduler._EMBEDDING_EXIT_QUIESCE_REGISTERED is True
    assert maintenance_scheduler._EXIT_TAIL_FLUSH_REGISTERED is True
    e_no.shutdown()
    db_bootstrap.join_background_db_workers_for_paths([h_no / "lcm.db"], 2.0)
    (h_no / "lcm.db").unlink()

    # 2. schedule() and _unregister_exit_hooks_if_idle() share _condition -> _EXIT_HOOK_LOCK order.
    g_ab = EngineUnloadGroup()
    g_ab.unload()
    sched = maintenance_scheduler._EMBEDDING_MAINTENANCE_SCHEDULER
    t_sched = threading.Thread(target=lambda: [sched.schedule(("db", f"k{i}"), lambda: None) for i in range(30)])
    t_unreg = threading.Thread(target=lambda: [maintenance_scheduler._unregister_exit_hooks_if_idle() for _ in range(30)])
    t_sched.start()
    t_unreg.start()
    t_sched.join(3.0)
    t_unreg.join(3.0)
    assert not t_sched.is_alive() and not t_unreg.is_alive()
    sched.stop_if_idle(timeout=2.0)

    # 3. Timed-out embedding worker unregisters exit hook when it finishes and exits.
    in_emb, rel_emb = threading.Event(), threading.Event()
    g_late = EngineUnloadGroup()
    sched.schedule(("db_late", "s_late"), lambda: (in_emb.set(), rel_emb.wait(2.0)), owner="own_late")
    assert in_emb.wait(2.0)
    assert maintenance_scheduler._EMBEDDING_EXIT_QUIESCE_REGISTERED is True
    monkeypatch.setenv("LCM_SHUTDOWN_COMPACTION_WAIT_S", "0.03")
    g_late.unload()
    rel_emb.set()
    deadline = time.monotonic() + 2.0
    while maintenance_scheduler._EMBEDDING_EXIT_QUIESCE_REGISTERED and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not maintenance_scheduler._EMBEDDING_EXIT_QUIESCE_REGISTERED


def test_round4_turn_complete_command_and_compress_lock_order(unload_lab, tmp_path, monkeypatch):
    """on_turn_complete, /lcm doctor repair stuck-window apply, and compress never invert lifecycle->lease order."""
    import hermes_lcm
    from hermes_lcm import command, engine_registry
    from hermes_lcm.config import LCMConfig

    monkeypatch.setenv("LCM_SHUTDOWN_COMPACTION_WAIT_S", "1.5")

    # 1. on_turn_complete(interrupted=True) vs shutdown().
    h1 = tmp_path / "r4_tc"
    h1.mkdir()
    e1 = LCMEngine(config=LCMConfig(embeddings_enabled=False, temporal_rollups_enabled=False), hermes_home=str(h1))
    e1.on_session_start("s1", platform="cli")
    e1.ingest([{"role": "user", "content": "hi"}])
    in_canon, rel_canon = threading.Event(), threading.Event()
    orig_canon = e1._canonical_host_view
    monkeypatch.setattr(e1, "_canonical_host_view", lambda msgs: (in_canon.set(), rel_canon.wait(2.0), orig_canon(msgs))[2])
    t_tc = threading.Thread(
        target=lambda: e1.on_turn_complete([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "cut"}], interrupted=True),
    )
    t_tc.start()
    assert in_canon.wait(2.0)
    t_sh = threading.Thread(target=e1.shutdown)
    t_sh.start()
    time.sleep(0.04)
    rel_canon.set()
    t0 = time.monotonic()
    t_tc.join(2.0)
    t_sh.join(2.0)
    assert not t_tc.is_alive() and not t_sh.is_alive()
    assert time.monotonic() - t0 < 0.8 and e1._stable_use_closed
    db_bootstrap.join_background_db_workers_for_paths([h1 / "lcm.db"], 2.0)
    (h1 / "lcm.db").unlink()

    # 2. /lcm doctor repair stuck-window apply vs shutdown().
    h2 = tmp_path / "r4_cmd"
    h2.mkdir()
    e2 = LCMEngine(config=LCMConfig(embeddings_enabled=False, temporal_rollups_enabled=False), hermes_home=str(h2))
    e2.on_session_start("s2", platform="cli")
    e2.ingest([{"role": "user", "content": "hi2"}])
    handler = hermes_lcm._make_command_handler(
        command.handle_lcm_command, e2, engine_registry.resolve_active_lcm_engine,
    )
    in_st, rel_st = threading.Event(), threading.Event()
    t_h = threading.Thread(target=lambda: e2._run_stably(lambda _eng: (in_st.set(), rel_st.wait(2.0))))
    t_h.start()
    assert in_st.wait(2.0)
    t_sh2 = threading.Thread(target=e2.shutdown)
    t_sh2.start()
    time.sleep(0.04)
    t_cmd = threading.Thread(target=lambda: handler("doctor repair stuck-window apply"))
    t_cmd.start()
    time.sleep(0.04)
    rel_st.set()
    t0 = time.monotonic()
    for th in (t_h, t_sh2, t_cmd):
        th.join(2.0)
        assert not th.is_alive()
    assert time.monotonic() - t0 < 0.8 and e2._stable_use_closed
    db_bootstrap.join_background_db_workers_for_paths([h2 / "lcm.db"], 2.0)
    (h2 / "lcm.db").unlink()

    # 3. CompactionMixin.compress never calls _bind_cold_compress_session inside _storage_lease.
    h3 = tmp_path / "r4_cold"
    h3.mkdir()
    e3 = LCMEngine(config=LCMConfig(embeddings_enabled=False, temporal_rollups_enabled=False), hermes_home=str(h3))
    e3._pending_host_session_id = "cold3"
    depths: list[int] = []
    orig_cold = e3._bind_cold_compress_session
    monkeypatch.setattr(e3, "_bind_cold_compress_session", lambda: (depths.append(getattr(e3._thread_context, "storage_lease_depth", 0)), orig_cold())[1])
    e3.compress([{"role": "user", "content": "x"}])
    assert all(d == 0 for d in depths)
    e3.shutdown()
    if (h3 / "lcm.db").exists():
        db_bootstrap.join_background_db_workers_for_paths([h3 / "lcm.db"], 2.0)
        (h3 / "lcm.db").unlink()


def test_round4_gc_clone_paths_rearm_fence_vector_timeout_and_late_prepare(unload_lab, tmp_path, monkeypatch):
    """GC'd clone DB paths survive on group, _rearm is fenced during unload, timeout=0 retires vectors, and late recall skips prepare."""
    from hermes_lcm import embedding_maintenance, retrieval_core
    from hermes_lcm.config import LCMConfig

    # 1. _rearm_embedding_maintenance fenced during closing.
    h1 = tmp_path / "r4_rearm"
    h1.mkdir()
    g1 = EngineUnloadGroup()
    e1 = LCMEngine(config=LCMConfig(embeddings_enabled=False, temporal_rollups_enabled=False), hermes_home=str(h1))
    g1.register_engine(e1)
    orig_owner = e1._embedding_maintenance_owner
    g1.closing.set()
    e1._embedding_maintenance_retired = True
    e1._rearm_embedding_maintenance()
    assert e1._embedding_maintenance_owner is orig_owner and e1._embedding_maintenance_retired is True
    g1.unload()

    # 2. GC'd clone keeps its opened DB path on EngineUnloadGroup so unload still joins its workers.
    h2 = tmp_path / "r4_gc"
    h2.mkdir()
    g2 = EngineUnloadGroup()
    e2 = LCMEngine(config=LCMConfig(embeddings_enabled=False, temporal_rollups_enabled=False), hermes_home=str(h2))
    g2.register_engine(e2)
    e2.on_session_start("s2", platform="cli")
    e2.ingest([{"role": "user", "content": "gc clone"}])
    db2_id = str(e2._store.db_identity)
    e2.shutdown()
    del e2
    gc.collect()
    assert db2_id in g2._opened_db_paths
    joined: list[str] = []
    orig_join = db_bootstrap.join_background_db_workers_for_paths
    monkeypatch.setattr(db_bootstrap, "join_background_db_workers_for_paths", lambda paths, t: (joined.extend(paths), orig_join(paths, t))[1])
    g2.unload()
    assert db2_id in joined
    (h2 / "lcm.db").unlink()

    # 3. Vector retirement with timeout=0 still pops and closes idle entries.
    h3 = tmp_path / "r4_vec0"
    h3.mkdir()
    g3 = EngineUnloadGroup()
    e3 = LCMEngine(config=LCMConfig(embeddings_enabled=False, temporal_rollups_enabled=False), hermes_home=str(h3))
    g3.register_engine(e3)
    e3.on_session_start("s3", platform="cli")
    e3.ingest([{"role": "user", "content": "vec0"}])
    _vs, lease, transient = _acquire_vector_store(e3, vector_store_cls=VectorStore, scan_rows=None)
    assert not transient and lease is not None
    with lease:
        pass
    assert retrieval_core.retire_vector_stores_for_owner(g3, timeout=0.0) is True
    assert not any(k[0] == id(g3) for k in retrieval_core._owned_vector_store_pool)
    g3.unload()
    (h3 / "lcm.db").unlink()

    # 4. write_generation epoch invalidates caches across reopen & late retrieval never starts local model prepare.
    h4 = tmp_path / "r4_epoch"
    h4.mkdir()
    g4 = EngineUnloadGroup()
    e4 = LCMEngine(config=LCMConfig(embeddings_enabled=True, embedding_provider="fastembed", temporal_rollups_enabled=False), hermes_home=str(h4))
    g4.register_engine(e4)
    e4.on_session_start("s4", platform="cli")
    e4.ingest([{"role": "user", "content": "epoch test"}])
    gen_before = e4._store.write_generation()
    assert isinstance(gen_before[1], int)
    g4.unload()
    with e4._storage_lease():
        gen_after = e4._store.write_generation()
    assert gen_after != gen_before
    prep_calls: list[tuple] = []
    with pytest.MonkeyPatch.context() as local_mp:
        local_mp.setattr(tools, "probe_provider_availability", lambda _c: {"available": True})
        local_mp.setattr(embedding_maintenance, "local_model_state", lambda _c: None)
        local_mp.setattr(embedding_maintenance, "start_local_model_prepare", lambda *a, **k: prep_calls.append(a))
        _ = tools.lcm_recall({"query": "epoch", "scope": "all"}, engine=e4)
        _ = tools.lcm_grep({"query": "epoch", "scope": "all", "mode": "hybrid"}, engine=e4)
    assert not prep_calls
    (h4 / "lcm.db").unlink()


def test_round4_cross_gen_revalidation_chdir_recall_and_command_scope(unload_lab, tmp_path, monkeypatch):
    """Superseded clones fail manager-authoritative revalidation, chdir recall stays bound, and commands honor scope."""
    import hermes_lcm
    from hermes_lcm import command, doctor_dedupe, engine_registry
    from hermes_lcm.command_auth import Decision
    from hermes_lcm.config import LCMConfig

    # 1. Cross-generation superseded clone is rejected by _binding_still_selects.
    h1 = tmp_path / "r4_xgen"
    h1.mkdir()
    reg_m = engine_registry._ManagerEngineRegistry()
    e_gen2 = LCMEngine(config=LCMConfig(database_path=str(h1 / "m.db"), embeddings_enabled=False, temporal_rollups_enabled=False), hermes_home=str(h1))
    e_gen1 = LCMEngine(config=LCMConfig(database_path=str(h1 / "m.db"), embeddings_enabled=False, temporal_rollups_enabled=False), hermes_home=str(h1))
    engine_registry.bind_engine_manager_registry(e_gen2, reg_m)
    engine_registry.bind_engine_manager_registry(e_gen1, reg_m)
    e_gen2.on_session_start("dup_s", platform="cli")
    with reg_m.lock:
        reg_m.by_session["dup_s"] = e_gen1
        reg_m.by_home_session[(engine_registry._normalize_home_path(h1), "dup_s")] = e_gen1
    assert not engine_registry._binding_still_selects(e_gen2, session_id="dup_s", conversation_id="", registry=reg_m)
    e_gen2.shutdown()
    e_gen1.shutdown()
    db_bootstrap.join_background_db_workers_for_paths([h1 / "m.db"], 2.0)
    (h1 / "m.db").unlink()

    # 2. Failed profile scope refuses slash commands & CHECK_RESIDENT preserves #852 process-wide refusal
    # for live engines while ignoring unloaded engines.
    h2 = tmp_path / "r4_scope"
    h2.mkdir()
    reg_a = engine_registry._ManagerEngineRegistry()
    reg_b = engine_registry._ManagerEngineRegistry()
    g_a = EngineUnloadGroup()
    e_a = LCMEngine(config=LCMConfig(database_path=str(h2 / "a.db"), embeddings_enabled=False, temporal_rollups_enabled=False), hermes_home=str(h2))
    e_b = LCMEngine(config=LCMConfig(database_path=str(h2 / "b.db"), embeddings_enabled=False, temporal_rollups_enabled=False), hermes_home=str(h2))
    g_a.register_engine(e_a)
    engine_registry.bind_engine_manager_registry(e_a, reg_a)
    engine_registry.bind_engine_manager_registry(e_b, reg_b)
    e_a.on_session_start("sa", platform="cli")
    bad_cmd = hermes_lcm._make_command_handler(
        command.handle_lcm_command, e_b, engine_registry.resolve_active_lcm_engine,
        registry=reg_b, scope_home=lambda: (False, ""),
    )
    assert bad_cmd("backup") == Decision.PROFILE_MISMATCH.value
    out_b_live = command.handle_lcm_command(
        "backup", e_b,
        session_engine_resolved=False, session_context_present=True,
        session_profile=str(h2), engine_profile=str(h2),
        context_session_id="sb_new",
    )
    assert out_b_live == Decision.OWNERSHIP_UNPROVEN.value
    g_a.unload()
    out_b_after_unload = command.handle_lcm_command(
        "backup", e_b,
        session_engine_resolved=False, session_context_present=True,
        session_profile=str(h2), engine_profile=str(h2),
        context_session_id="sb_new",
    )
    assert out_b_after_unload != Decision.OWNERSHIP_UNPROVEN.value
    e_a.shutdown()
    e_b.shutdown()
    db_bootstrap.join_background_db_workers_for_paths([h2 / "a.db", h2 / "b.db"], 2.0)
    (h2 / "a.db").unlink()
    if (h2 / "b.db").exists():
        (h2 / "b.db").unlink()

    # 3. Private recall / adjacent / dedupe connections stay bound to fixed db_identity after chdir().
    da = tmp_path / "r4_chdir_a"
    db_dir = tmp_path / "r4_chdir_b"
    da.mkdir()
    db_dir.mkdir()
    monkeypatch.chdir(da)
    ga = EngineUnloadGroup()
    ea = LCMEngine(config=LCMConfig(database_path="rel.db", embeddings_enabled=False, temporal_rollups_enabled=False), hermes_home=str(da))
    ga.register_engine(ea)
    ea.on_session_start("sc", platform="cli")
    ea.ingest([
        {"role": "user", "content": "ALPHA_R4_UNIQUE question"},
        {"role": "assistant", "content": "ALPHA_R4_ADJACENT reply"},
    ])
    monkeypatch.chdir(db_dir)
    eb = LCMEngine(config=LCMConfig(database_path="rel.db", embeddings_enabled=False, temporal_rollups_enabled=False), hermes_home=str(db_dir))
    eb.on_session_start("sc", platform="cli")
    eb.ingest([
        {"role": "user", "content": "FOREIGN_PRIVATE_TEXT_1"},
        {"role": "assistant", "content": "FOREIGN_PRIVATE_REPLY_2"},
    ])
    eb.shutdown()
    ga.unload()
    rec = tools.lcm_recall({"query": "ALPHA_R4_UNIQUE", "scope": "all"}, engine=ea)
    assert "ALPHA_R4_UNIQUE" in rec and "FOREIGN_PRIVATE" not in rec
    with ea._storage_lease():
        assert (da / "rel.db").resolve().as_uri() in doctor_dedupe._read_only_uri(ea)
    db_bootstrap.join_background_db_workers_for_paths([da / "rel.db", db_dir / "rel.db"], 2.0)
    (da / "rel.db").unlink()
    (db_dir / "rel.db").unlink()


def test_round5_cross_manager_cold_start_no_deadlock_and_unmanaged_command_auth(unload_lab, tmp_path, monkeypatch):
    """Cross-manager cold-start GC never deadlocks register_engine_binding, and unmanaged commands keep zero-arg auth."""
    from hermes_lcm import command, engine_registry
    from hermes_lcm.command_auth import Decision
    from hermes_lcm.config import LCMConfig

    # 1. Cross-manager cold-start GC vs register_engine_binding lock DAG (Astra B1 / Neon #2).
    h1 = tmp_path / "r5_lock1"
    h2 = tmp_path / "r5_lock2"
    h1.mkdir()
    h2.mkdir()
    reg1 = engine_registry._ManagerEngineRegistry()
    reg2 = engine_registry._ManagerEngineRegistry()
    assert engine_registry._ENGINE_REGISTRY_STATE in sys.modules
    assert not [
        name for name in vars(sqlite3)
        if name.startswith("_lcm_x_manager") or name.startswith("_lcm_x_all_manager")
    ]
    e1 = LCMEngine(
        config=LCMConfig(
            database_path=str(h1 / "a.db"),
            embeddings_enabled=False,
            temporal_rollups_enabled=False,
            empty_lifecycle_gc_threshold=0,
        ),
        hermes_home=str(h1),
    )
    e2 = LCMEngine(
        config=LCMConfig(
            database_path=str(h2 / "b.db"),
            embeddings_enabled=False,
            temporal_rollups_enabled=False,
        ),
        hermes_home=str(h2),
    )
    engine_registry.bind_engine_manager_registry(e1, reg1)
    engine_registry.bind_engine_manager_registry(e2, reg2)
    e1._lifecycle.bind_session("seed-empty", conversation_id="seed-empty")
    barrier = threading.Barrier(2, timeout=3.0)
    errors: list[BaseException] = []

    def run_cold_a():
        try:
            barrier.wait()
            engine_registry.use_cold_lcm_engine(
                e1,
                lambda eng: eng._bind_lifecycle_state("cold-a", conversation_id="cold-a"),
                registry=reg1,
                hermes_home=str(h1),
            )
        except BaseException as exc:
            errors.append(exc)

    def run_bind_b():
        try:
            barrier.wait()
            for i in range(15):
                engine_registry.register_engine_binding(e2, f"sb-{i}", f"cb-{i}")
        except BaseException as exc:
            errors.append(exc)

    ta, tb = threading.Thread(target=run_cold_a), threading.Thread(target=run_bind_b)
    ta.start()
    tb.start()
    ta.join(5.0)
    tb.join(5.0)
    assert not ta.is_alive() and not tb.is_alive()
    assert not errors
    e1.shutdown()
    e2.shutdown()
    db_bootstrap.join_background_db_workers_for_paths([h1 / "a.db", h2 / "b.db"], 2.0)
    (h1 / "a.db").unlink()
    if (h2 / "b.db").exists():
        (h2 / "b.db").unlink()

    # 2. Unmanaged engine calls zero-arg has_resident_lcm_engine() and preserves #852 refusal (Neon #1).
    h_u1 = tmp_path / "r5_unmgr_launch"
    h_u2 = tmp_path / "r5_unmgr_session"
    h_u1.mkdir()
    h_u2.mkdir()
    proto = LCMEngine(config=LCMConfig(embeddings_enabled=False, temporal_rollups_enabled=False), hermes_home=str(h_u1))
    sess = LCMEngine(config=LCMConfig(embeddings_enabled=False, temporal_rollups_enabled=False), hermes_home=str(h_u2))
    sess.on_session_start("resident-other-profile", platform="cli")
    res_852 = command.handle_lcm_command(
        "backup", proto,
        session_engine_resolved=False, session_context_present=True,
        session_profile=str(h_u1), engine_profile=str(h_u1),
        context_session_id="fresh-sess",
    )
    assert res_852 == Decision.OWNERSHIP_UNPROVEN.value
    with pytest.MonkeyPatch.context() as local_mp:
        local_mp.setattr(command, "has_resident_lcm_engine", lambda: True)
        res_zero = command.handle_lcm_command(
            "backup", proto,
            session_engine_resolved=False, session_context_present=True,
            session_profile=str(h_u1), engine_profile=str(h_u1),
            context_session_id="fresh-sess",
        )
        assert res_zero == Decision.OWNERSHIP_UNPROVEN.value
    proto.shutdown()
    sess.shutdown()
    db_bootstrap.join_background_db_workers_for_paths([h_u1 / "lcm.db", h_u2 / "lcm.db"], 2.0)
    if (h_u1 / "lcm.db").exists():
        (h_u1 / "lcm.db").unlink()
    (h_u2 / "lcm.db").unlink()


def test_round5_non_profile_scoped_reload_lazy_chdir_repair_and_failed_first_open(unload_lab, tmp_path, monkeypatch):
    """Covers Astra B2 (home_path=None reload), B3 (schema-stamp/backup chdir), B4 (lazy chdir), B7 (failed first-open), Neon #3 (stuck-window)."""
    from concurrent.futures import ThreadPoolExecutor
    from hermes_lcm import command, stuck_window
    from hermes_lcm.config import LCMConfig

    # 1. Non-profile-scoped (manager.home_path=None) reload across HERMES_HOME switch (Astra B2).
    home_a = tmp_path / "r5_home_a"
    home_b = tmp_path / "r5_home_b"
    home_a.mkdir()
    home_b.mkdir()
    cur_home = [home_a]
    monkeypatch.setattr(sys.modules["hermes_cli.config"], "get_hermes_home", lambda: cur_home[0])
    proto_a, ctx_a = unload_lab.register(profile_scoped=False)
    clone_a = proto_a.clone_for_agent()
    clone_a.on_session_start("same-sess", platform="cli")
    clone_a.ingest([{"role": "user", "content": "ALPHA_ONLY"}])
    ctx_a.unload_callbacks[0]()
    cur_home[0] = home_b
    pkg_b = unload_lab.fresh_pkg("r5_b2")
    _, ctx_b = unload_lab.register(pkg=pkg_b, manager=ctx_a._manager, profile_scoped=False)
    ctx_b.hooks["post_llm_call"](
        session_id="same-sess",
        conversation_id="same-sess",
        conversation_history=[
            {"role": "user", "content": "B_SESSION_SECRET"},
            {"role": "assistant", "content": "B_SESSION_REPLY"},
        ],
    )
    ctx_b.unload_callbacks[0]()
    assert [r[3] for r in _read_rows(home_a / "lcm.db")] == ["ALPHA_ONLY"]
    assert [r[3] for r in _read_rows(home_b / "lcm.db")] == ["B_SESSION_SECRET", "B_SESSION_REPLY"]
    (home_a / "lcm.db").unlink()
    (home_b / "lcm.db").unlink()

    # 2. Unloaded lazy clone resolves relative DB before chdir (Astra B4).
    da = tmp_path / "r5_lazy_a"
    db_dir = tmp_path / "r5_lazy_b"
    da.mkdir()
    db_dir.mkdir()
    monkeypatch.chdir(da)
    sqlite3.connect(da / "rel.db").close()
    sqlite3.connect(db_dir / "rel.db").close()
    gl = EngineUnloadGroup()
    el = LCMEngine(config=LCMConfig(database_path="rel.db", embeddings_enabled=False, temporal_rollups_enabled=False), hermes_home=str(da))
    gl.register_engine(el)
    gl.unload()
    monkeypatch.chdir(db_dir)
    el.on_session_start("late-a", platform="cli")
    el.ingest([{"role": "user", "content": "LATE_A_ROW"}])
    assert Path(el._store.db_identity).resolve() == (da / "rel.db").resolve()
    assert [r[3] for r in _read_rows(da / "rel.db")] == ["LATE_A_ROW"]
    with closing(sqlite3.connect((db_dir / "rel.db").as_uri() + "?mode=ro", uri=True)) as cb_empty:
        assert cb_empty.execute("SELECT name FROM sqlite_master").fetchall() == []
    (da / "rel.db").unlink()
    (db_dir / "rel.db").unlink()

    # 3. Schema-stamp repair & backup stay pinned to fixed db_identity across chdir (Astra B3).
    sa = tmp_path / "r5_stamp_a"
    sb = tmp_path / "r5_stamp_b"
    sa.mkdir()
    sb.mkdir()
    monkeypatch.chdir(sa)
    gs = EngineUnloadGroup()
    es = LCMEngine(config=LCMConfig(database_path="rel.db", embeddings_enabled=False, temporal_rollups_enabled=False), hermes_home=str(sa))
    gs.register_engine(es)
    es.on_session_start("stamp-s", platform="cli")
    es.ingest([{"role": "user", "content": "STAMP_ALPHA"}])
    gs.unload()
    monkeypatch.chdir(sb)
    with closing(sqlite3.connect(sb / "rel.db")) as cb:
        cb.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT)")
        cb.execute("INSERT INTO metadata VALUES ('schema_version', '99')")
        cb.commit()
    out_stamp = command.handle_lcm_command("doctor repair schema-stamp", es)
    assert "99" not in out_stamp
    with closing(sqlite3.connect(sb / "rel.db")) as cb:
        assert cb.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()[0] == "99"
    (sa / "rel.db").unlink()
    (sb / "rel.db").unlink()

    # 4. /lcm doctor repair stuck-window reopens released store after unload (Neon #3).
    h_sw = tmp_path / "r5_sw"
    h_sw.mkdir()
    g_sw = EngineUnloadGroup()
    e_sw = LCMEngine(config=LCMConfig(embeddings_enabled=False, temporal_rollups_enabled=False), hermes_home=str(h_sw))
    g_sw.register_engine(e_sw)
    e_sw.on_session_start("sw-s", platform="cli")
    e_sw.ingest([{"role": "user", "content": "m1"}, {"role": "assistant", "content": "m2"}])
    ckey, _ = stuck_window._keys("sw-s")
    e_sw._store.connection.execute(
        "INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)",
        (ckey, json.dumps({"session": "sw-s", "conversation": e_sw._conversation_id, "originals": [1, 2], "first": 1, "last": 2, "boundary": 2, "frontier": 2})),
    )
    e_sw._store.connection.commit()
    e_sw._stuck_window_reset_enabled = True
    g_sw.unload()
    sw_text = command.handle_lcm_command("doctor repair stuck-window", e_sw)
    assert "2 matched copies" in sw_text
    (h_sw / "lcm.db").unlink()

    # 5. Failed lazy first-open closes connection even when Future retains exception traceback (Astra B7).
    h_f = tmp_path / "r5_fail_open"
    h_f.mkdir()
    db_f = h_f / "lcm.db"
    with closing(sqlite3.connect(db_f)) as cf:
        cf.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT)")
        cf.execute("INSERT INTO metadata VALUES ('schema_version', '999')")
        cf.commit()
    ef = LCMEngine(config=LCMConfig(embeddings_enabled=False, temporal_rollups_enabled=False), hermes_home=str(h_f))
    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(ef.on_session_start, "sf", platform="cli")
        with pytest.raises(db_bootstrap.SchemaVersionTooNewError):
            fut.result()
        # Keep `fut` (and its exception traceback) alive while unlinking on Windows!
        db_f.unlink()


def test_round5_rotated_embedding_owner_and_assertion_worker_atomic_unload(unload_lab, tmp_path, monkeypatch):
    """Rotated retired embedding owners drain on unload (Astra B5 / Neon #4) and assertion workers admit atomically (Astra B6)."""
    from hermes_lcm import maintenance_scheduler
    from hermes_lcm.config import LCMConfig

    # 1. Rotated embedding owner retired with wait=False still drains during unload.
    h_e = tmp_path / "r5_rot_emb"
    h_e.mkdir()
    ge = EngineUnloadGroup()
    ee = LCMEngine(config=LCMConfig(embeddings_enabled=False, temporal_rollups_enabled=False), hermes_home=str(h_e))
    ge.register_engine(ee)
    ee.on_session_start("se1", platform="cli")
    ee.ingest([{"role": "user", "content": "emb1"}])
    owner1 = ee._embedding_maintenance_owner
    in_job, rel_job, done_job = threading.Event(), threading.Event(), threading.Event()

    def held_emb():
        with closing(sqlite3.connect(h_e / "lcm.db")) as c:
            in_job.set()
            rel_job.wait(3.0)
            c.execute("SELECT 1").fetchone()
        done_job.set()

    maintenance_scheduler._EMBEDDING_MAINTENANCE_SCHEDULER.schedule((str(h_e / "lcm.db"), "embeddings"), held_emb, owner=owner1)
    assert in_job.wait(2.0)
    ee._retire_embedding_maintenance(wait=False)
    ee._rearm_embedding_maintenance()
    assert ee._embedding_maintenance_owner is not owner1
    threading.Timer(0.15, rel_job.set).start()
    monkeypatch.setenv("LCM_SHUTDOWN_COMPACTION_WAIT_S", "2.0")
    ge.unload()
    assert done_job.is_set()
    (h_e / "lcm.db").unlink()

    # 2. Assertion extraction worker is rejected atomically once group.closing is set (Astra B6).
    h_a = tmp_path / "r5_assert"
    h_a.mkdir()
    ga = EngineUnloadGroup()
    ea = LCMEngine(
        config=LCMConfig(
            embeddings_enabled=False,
            temporal_rollups_enabled=False,
            assertions_enabled=True,
            assertion_extraction_enabled=True,
        ),
        hermes_home=str(h_a),
    )
    ga.register_engine(ea)
    ea.on_session_start("sa1", platform="cli")
    ea.ingest([{"role": "user", "content": "assertion content"}])
    orig_snap = ea._assertions.snapshot_source

    def closing_snap(store_id):
        ga.closing.set()
        return orig_snap(store_id)

    monkeypatch.setattr(ea._assertions, "snapshot_source", closing_snap)
    started = ea._schedule_pre_compaction_assertions([{"role": "user", "content": "assertion content"}])
    assert started is False
    assert ea._assertion_extraction_idle.is_set()
    ga.unload()
    (h_a / "lcm.db").unlink()


def test_round6_profile_switch_within_registration_and_managed_852_refusal(unload_lab, tmp_path, monkeypatch):
    """Covers Claude B1/Astra #1 (live B clone under home_path=None & cold-start conflict) and Claude B2/Astra #3 (#852 managed CHECK_RESIDENT)."""
    from hermes_lcm import command, engine_registry
    from hermes_lcm.command_auth import Decision
    from hermes_lcm.config import LCMConfig

    # 1. manager.home_path=None: register under A, bind live clone with hermes_home=B, fire hooks without compressor.
    home_a = tmp_path / "r6_home_a"
    home_b = tmp_path / "r6_home_b"
    home_a.mkdir()
    home_b.mkdir()
    cur_home = [home_a]
    monkeypatch.setattr(sys.modules["hermes_cli.config"], "get_hermes_home", lambda: cur_home[0])
    proto_a, ctx_a = unload_lab.register(profile_scoped=False)
    cur_home[0] = home_b
    clone_b = proto_a.clone_for_agent()
    clone_b.on_session_start("sess-b", platform="cli", hermes_home=str(home_b))
    ctx_a.hooks["post_llm_call"](
        session_id="sess-b",
        conversation_id="sess-b",
        platform="cli",
        conversation_history=[
            {"role": "user", "content": "B_SECRET"},
            {"role": "assistant", "content": "B_REPLY"},
        ],
    )
    assert proto_a._session_id == ""
    assert not (home_a / "lcm.db").exists()
    assert [r[3] for r in _read_rows(home_b / "lcm.db")] == ["B_SECRET", "B_REPLY"]
    ctx_a.unload_callbacks[0]()
    (home_b / "lcm.db").unlink()

    # 1b. Even with profile_scoped=True (home_path=A), a live B clone on the same manager blocks cold-binding prototype A.
    home_p1 = tmp_path / "r6_scoped_a"
    home_p2 = tmp_path / "r6_scoped_b"
    home_p1.mkdir()
    home_p2.mkdir()
    cur_home[0] = home_p1
    proto_s, ctx_s = unload_lab.register(profile_scoped=True)
    ctx_s._manager.home_path = home_p1
    clone_s = proto_s.clone_for_agent()
    clone_s.on_session_start("sess-sb", platform="cli", hermes_home=str(home_p2))
    ctx_s.hooks["post_llm_call"](
        session_id="sess-sb",
        conversation_id="sess-sb",
        platform="cli",
        conversation_history=[{"role": "user", "content": "MUST_NOT_WRITE_TO_A"}],
    )
    assert proto_s._session_id == ""
    assert _read_rows(home_p1 / "lcm.db") == []
    ctx_s.unload_callbacks[0]()
    if (home_p1 / "lcm.db").exists():
        (home_p1 / "lcm.db").unlink()
    (home_p2 / "lcm.db").unlink()

    # 2. Managed #852 CHECK_RESIDENT refusal across same-manager other profile & sibling managers (Claude B2 / Astra #3).
    h_m1 = tmp_path / "r6_852_a"
    h_m2 = tmp_path / "r6_852_b"
    h_m1.mkdir()
    h_m2.mkdir()
    reg1 = engine_registry._ManagerEngineRegistry()
    reg2 = engine_registry._ManagerEngineRegistry()
    assert engine_registry._ENGINE_REGISTRY_STATE in sys.modules
    assert not [
        name for name in vars(sqlite3)
        if name.startswith("_lcm_x_manager") or name.startswith("_lcm_x_all_manager")
    ]
    g1 = EngineUnloadGroup()
    g2 = EngineUnloadGroup()
    p1 = LCMEngine(config=LCMConfig(embeddings_enabled=False, temporal_rollups_enabled=False), hermes_home=str(h_m1))
    c_other_profile = p1.clone_for_agent()
    p_sib = LCMEngine(config=LCMConfig(embeddings_enabled=False, temporal_rollups_enabled=False), hermes_home=str(h_m1))
    g1.register_engine(p1)
    g1.register_engine(c_other_profile)
    g2.register_engine(p_sib)
    engine_registry.bind_engine_manager_registry(p1, reg1)
    engine_registry.bind_engine_manager_registry(c_other_profile, reg1)
    engine_registry.bind_engine_manager_registry(p_sib, reg2)
    c_other_profile.on_session_start("live-b", platform="cli", hermes_home=str(h_m2))

    # Row 1: other profile, same manager -> refuses & never creates A's DB.
    assert command.handle_lcm_command(
        "backup", p1,
        session_engine_resolved=False, session_context_present=True,
        session_profile=str(h_m1), engine_profile=str(h_m1),
        context_session_id="fresh-a",
    ) == Decision.OWNERSHIP_UNPROVEN.value
    assert not (h_m1 / "lcm.db").exists()

    # Row 2 & 3: sibling manager (same or other profile) -> also refuses while c_other_profile is live.
    assert command.handle_lcm_command(
        "backup", p_sib,
        session_engine_resolved=False, session_context_present=True,
        session_profile=str(h_m1), engine_profile=str(h_m1),
        context_session_id="fresh-sib",
    ) == Decision.OWNERSHIP_UNPROVEN.value
    assert not (h_m1 / "lcm.db").exists()

    # After unloading the only live resident, fallback is permitted again.
    g1.unload()
    assert command.handle_lcm_command(
        "backup", p_sib,
        session_engine_resolved=False, session_context_present=True,
        session_profile=str(h_m1), engine_profile=str(h_m1),
        context_session_id="fresh-sib",
    ) != Decision.OWNERSHIP_UNPROVEN.value
    g2.unload()
    for p in (h_m1 / "lcm.db", h_m2 / "lcm.db"):
        if p.exists():
            p.unlink()


def test_round6_gc_assertion_entity_handles_lazy_chdir_same_home_backup_dest_and_cold_default_lock(
    unload_lab, tmp_path, monkeypatch,
):
    """Covers Astra #2 (GC'd assertion/entity clone handle leak), #4 (lazy chdir same-home rebind), #5 (backup dest chdir), #6 (cold default lock)."""
    from hermes_lcm import engine_registry, maintenance
    from hermes_lcm.config import LCMConfig

    # 1. Dropped assertion-enabled clone (no EntityStore cycle) releases Windows handle via __del__ without gc.collect() (Astra #2).
    h_as = tmp_path / "r6_assert_gc"
    h_as.mkdir()
    g_as = EngineUnloadGroup()
    proto_as = LCMEngine(
        config=LCMConfig(
            assertions_enabled=True,
            entities_enabled=False,
            embeddings_enabled=False,
            temporal_rollups_enabled=False,
            background_leaf_prep_enabled=False,
        ),
        hermes_home=str(h_as),
    )
    g_as.register_engine(proto_as)
    def _create_and_drop_clone():
        clone_as = proto_as.clone_for_agent()
        clone_as.on_session_start("as-gc", platform="cli")
        clone_as.ingest([{"role": "user", "content": "gc test"}])
        return weakref.ref(clone_as), weakref.ref(clone_as._assertions)

    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        w_clone, w_assert = _create_and_drop_clone()
        assert w_clone() is None and w_assert() is None
        g_as.unload()
        db_bootstrap.join_background_db_workers_for_paths([h_as / "lcm.db"], 2.0)
        (h_as / "lcm.db").unlink()
    finally:
        if gc_was_enabled:
            gc.enable()

    # 2. Lazy unloaded clone with relative database_path accepts same hermes_home after chdir, rejects foreign home (Astra #4).
    la = tmp_path / "r6_lazy_a"
    lb = tmp_path / "r6_lazy_b"
    la.mkdir()
    lb.mkdir()
    monkeypatch.chdir(la)
    sqlite3.connect(la / "rel.db").close()
    sqlite3.connect(lb / "rel.db").close()
    g_l = EngineUnloadGroup()
    e_l = LCMEngine(
        config=LCMConfig(database_path="rel.db", embeddings_enabled=False, temporal_rollups_enabled=False),
        hermes_home=str(la),
    )
    g_l.register_engine(e_l)
    g_l.unload()
    monkeypatch.chdir(lb)
    e_l.on_session_start("same-home-after-chdir", platform="cli", hermes_home=str(la))
    e_l.ingest([{"role": "user", "content": "SAME_HOME_OK"}])
    assert [r[3] for r in _read_rows(la / "rel.db")] == ["SAME_HOME_OK"]
    with pytest.raises(RuntimeError, match="cannot rebind to another profile"):
        e_l.on_session_start("other-home", platform="cli", hermes_home=str(lb))
    (la / "rel.db").unlink()
    (lb / "rel.db").unlink()

    # 3. Backup destination stays pinned to source DB dir when hermes_home="" and relative db_path across chdir (Astra #5).
    ba = tmp_path / "r6_bak_a"
    bb = tmp_path / "r6_bak_b"
    ba.mkdir()
    bb.mkdir()
    monkeypatch.chdir(ba)
    g_b = EngineUnloadGroup()
    e_b = LCMEngine(
        config=LCMConfig(database_path="rel.db", embeddings_enabled=False, temporal_rollups_enabled=False),
        hermes_home="",
    )
    g_b.register_engine(e_b)
    e_b.on_session_start("bak-s", platform="cli")
    e_b.ingest([{"role": "user", "content": "A_ONLY"}])
    g_b.unload()
    monkeypatch.chdir(bb)
    b_bak_dir = bb / "backups" / "lcm"
    b_bak_dir.mkdir(parents=True)
    b_bak_file = b_bak_dir / "rel-rotate-latest.sqlite3"
    b_bak_file.write_bytes(b"B_ONLY_SENTINEL")
    with e_b._storage_lease():
        res = maintenance.rotate_backup_database(e_b)
    assert res["ok"] is True
    assert Path(res["backup_path"]).resolve().parent == (ba / "backups" / "lcm").resolve()
    assert b_bak_file.read_bytes() == b"B_ONLY_SENTINEL"
    (ba / "rel.db").unlink()

    # 4. Default use_cold_lcm_engine(managed_engine, op) without registry= preserves lock DAG (Astra #6).
    hc = tmp_path / "r6_cold_default"
    hc.mkdir()
    reg_c = engine_registry._ManagerEngineRegistry()
    ec1 = LCMEngine(config=LCMConfig(database_path=str(hc / "c1.db"), embeddings_enabled=False, temporal_rollups_enabled=False), hermes_home=str(hc))
    ec2 = LCMEngine(config=LCMConfig(database_path=str(hc / "c2.db"), embeddings_enabled=False, temporal_rollups_enabled=False), hermes_home=str(hc))
    engine_registry.bind_engine_manager_registry(ec1, reg_c)
    engine_registry.bind_engine_manager_registry(ec2, reg_c)
    bar = threading.Barrier(2, timeout=3.0)
    errs: list[BaseException] = []

    def t_cold():
        try:
            bar.wait()
            engine_registry.use_cold_lcm_engine(
                ec1,
                lambda eng: engine_registry.register_engine_binding(eng, "c1-s", "c1-c"),
            )
        except BaseException as exc:
            errs.append(exc)

    def t_bind():
        try:
            bar.wait()
            for i in range(25):
                engine_registry.register_engine_binding(ec2, f"c2-s-{i}", f"c2-c-{i}")
        except BaseException as exc:
            errs.append(exc)

    ta, tb = threading.Thread(target=t_cold), threading.Thread(target=t_bind)
    ta.start()
    tb.start()
    ta.join(5.0)
    tb.join(5.0)
    assert not ta.is_alive() and not tb.is_alive()
    assert not errs
    ec1.shutdown()
    ec2.shutdown()
    for p in (hc / "c1.db", hc / "c2.db"):
        if p.exists():
            p.unlink()


def test_round7_shadowed_residency_managerless_reload_and_ast_extracted_hook(unload_lab, tmp_path, monkeypatch):
    """Covers Neon R7 #1 (shadowed by_home_session residency), #2 (managerless cross-home reload), and Claude R7 #1 (AST-extracted hook)."""
    import ast
    from contextlib import nullcontext
    import hermes_lcm
    from hermes_lcm import command, engine_registry, leaf_prep, plugin_identity
    from hermes_lcm.command_auth import Decision
    from hermes_lcm.config import LCMConfig
    from hermes_lcm.engine_registry import (
        ActiveEngineUseStatus,
        use_active_lcm_engine,
        use_cold_lcm_engine,
        use_lcm_engine,
    )

    # 1. Live engine shadowed in by_session by an unloaded engine is still detected via by_home_session (Neon R7 #1).
    h_sh_a = tmp_path / "r7_shad_a"
    h_sh_b = tmp_path / "r7_shad_b"
    h_sh_a.mkdir()
    h_sh_b.mkdir()
    reg_s = engine_registry._ManagerEngineRegistry()
    g_sa = EngineUnloadGroup()
    eb = LCMEngine(config=LCMConfig(embeddings_enabled=False, temporal_rollups_enabled=False), hermes_home=str(h_sh_b))
    ea = LCMEngine(config=LCMConfig(embeddings_enabled=False, temporal_rollups_enabled=False), hermes_home=str(h_sh_a))
    ep = LCMEngine(config=LCMConfig(embeddings_enabled=False, temporal_rollups_enabled=False), hermes_home=str(h_sh_a))
    g_sa.register_engine(ea)
    for eng in (eb, ea, ep):
        engine_registry.bind_engine_manager_registry(eng, reg_s)
    eb.on_session_start("shared-sid", platform="cli")
    ea.on_session_start("shared-sid", platform="cli")
    g_sa.unload()
    assert engine_registry.has_resident_lcm_engine() is True
    assert engine_registry.has_resident_lcm_engine(registry=reg_s) is True
    assert command.handle_lcm_command(
        "backup", ep,
        session_engine_resolved=False, session_context_present=True,
        session_profile=str(h_sh_a), engine_profile=str(h_sh_a),
        context_session_id="fresh-s",
    ) == Decision.OWNERSHIP_UNPROVEN.value
    cold_res = use_cold_lcm_engine(ep, lambda _e: "ran", registry=reg_s)
    assert cold_res.status is ActiveEngineUseStatus.RESIDENT_ENGINE_CONFLICT
    eb.shutdown()
    ea.shutdown()
    ep.shutdown()
    for p in (h_sh_a / "lcm.db", h_sh_b / "lcm.db"):
        if p.exists():
            p.unlink()

    # 2. Managerless host (ctx._manager=None) cross-home reload isolates unloaded profile-A clone (Neon R7 #2).
    mla = tmp_path / "r7_mla"
    mlb = tmp_path / "r7_mlb"
    mla.mkdir()
    mlb.mkdir()
    cur_home = [mla]
    monkeypatch.setattr(sys.modules["hermes_cli.config"], "get_hermes_home", lambda: cur_home[0])

    def register_managerless():
        registered = []
        hooks = {}
        commands = {}
        unloads = []
        ctx = SimpleNamespace(
            register_context_engine=registered.append,
            register_skill=lambda *a, **k: None,
            register_system_prompt_section=lambda *a: None,
            register_hook=lambda n, h: hooks.update({n: h}),
            register_tool=lambda **k: None,
            register_command=lambda n, h, **k: commands.update({n: h}),
            on_unload=unloads.append,
        )
        hermes_lcm.register(ctx)
        return registered[-1], hooks, commands, unloads

    p_mla, hooks_a, _cmds_a, unloads_a = register_managerless()
    c_mla = p_mla.clone_for_agent()
    c_mla.on_session_start("ml-sid", platform="cli")
    c_mla.ingest([{"role": "user", "content": "ML_A_ONLY"}])
    unloads_a[0]()
    cur_home[0] = mlb
    p_mlb, hooks_b, cmds_b, unloads_b = register_managerless()
    # Verify /lcm command handler skips unloaded profile-A clone BEFORE B's hook rebinds ml-sid.
    monkeypatch.setenv("HERMES_SESSION_ID", "ml-sid")
    status_before_hook = cmds_b["lcm"]("status")
    assert str(mla) not in status_before_hook
    hooks_b["post_llm_call"](
        session_id="ml-sid",
        conversation_id="ml-sid",
        platform="cli",
        conversation_history=[
            {"role": "user", "content": "ML_B_Q"},
            {"role": "assistant", "content": "ML_B_A"},
        ],
    )
    status_out = cmds_b["lcm"]("status")
    assert str(mla) not in status_out
    unloads_b[0]()
    assert [r[3] for r in _read_rows(mla / "lcm.db")] == ["ML_A_ONLY"]
    assert [r[3] for r in _read_rows(mlb / "lcm.db")] == ["ML_B_Q", "ML_B_A"]
    (mla / "lcm.db").unlink()
    (mlb / "lcm.db").unlink()

    # 3. AST-extracted _on_post_llm_call (test_issue_1250_* minimal namespace) ingests cleanly without NameError (Claude R7 #1).
    h_ast = tmp_path / "r7_ast"
    h_ast.mkdir()
    e_ast = LCMEngine(config=LCMConfig(embeddings_enabled=False, temporal_rollups_enabled=False), hermes_home=str(h_ast))
    source = REPO_ROOT / "__init__.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    functions = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name in {"_engine_bound_session_id", "_on_post_llm_call"}
    ]
    ns = dict(
        engine=e_ast, config=e_ast._config, leaf_prep=leaf_prep, active=True, _identity=plugin_identity,
        nullcontext=nullcontext, logger=logging.getLogger(__name__),
        ActiveEngineUseStatus=ActiveEngineUseStatus,
        use_active_lcm_engine=use_active_lcm_engine,
        use_cold_lcm_engine=use_cold_lcm_engine,
        use_lcm_engine=use_lcm_engine,
    )
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), ns)
    ns["_on_post_llm_call"](
        session_id="S-AST",
        platform="gui",
        conversation_history=[{"role": "user", "content": "AST_OK"}],
    )
    assert [r[3] for r in _read_rows(h_ast / "lcm.db")] == ["AST_OK"]
    e_ast.shutdown()
    db_bootstrap.join_background_db_workers_for_paths([h_ast / "lcm.db"], 2.0)
    (h_ast / "lcm.db").unlink()


def test_round8_inflight_unloading_hook_superseded_revalidation_and_852_clear(unload_lab, tmp_path, monkeypatch):
    """Covers Astra R8 #1 (in-flight unloading hook vs live gen-2 B), #2 (superseded binding revalidation), and #3/Claude R8 #1 (#852 legacy two-map clear)."""
    from hermes_lcm import engine_registry
    from hermes_lcm.config import LCMConfig
    from hermes_lcm.engine_registry import ActiveEngineUseStatus

    # 1. Paused Gen-1 A post_llm_call and retained /lcm handler never resolve live Gen-2 B after A unloads (Astra R8 #1).
    home_a = tmp_path / "r8_a"
    home_b = tmp_path / "r8_b"
    home_a.mkdir()
    home_b.mkdir()
    cur_home = [home_a]
    monkeypatch.setattr(sys.modules["hermes_cli.config"], "get_hermes_home", lambda: cur_home[0])
    proto_a, ctx_a = unload_lab.register(profile_scoped=False)
    paused, resume = threading.Event(), threading.Event()
    orig_use_active = engine_registry.use_active_lcm_engine
    target_hook = ctx_a.hooks["post_llm_call"]
    orig_resolve = engine_registry.resolve_active_lcm_engine

    def pausing_resolve(*args, **kwargs):
        if kwargs.get("session_id") == "same-r8" and not paused.is_set():
            paused.set()
            assert resume.wait(5.0)
        return orig_resolve(*args, **kwargs)

    with pytest.MonkeyPatch.context() as local_mp:
        local_mp.setattr(engine_registry, "resolve_active_lcm_engine", pausing_resolve)
        t_old = threading.Thread(
            target=lambda: target_hook(
                session_id="same-r8",
                conversation_id="same-r8",
                platform="cli",
                conversation_history=[{"role": "user", "content": "A_TURN"}],
            ),
        )
        t_old.start()
        assert paused.wait(3.0)
        ctx_a.unload_callbacks[0]()
        cur_home[0] = home_b
        pkg_b = unload_lab.fresh_pkg("r8_b")
        proto_b, ctx_b = unload_lab.register(pkg=pkg_b, manager=ctx_a._manager, profile_scoped=False)
        clone_b = proto_b.clone_for_agent()
        clone_b.on_session_start("same-r8", platform="cli")
        resume.set()
        t_old.join(5.0)
        assert not t_old.is_alive()
    # Retained Gen-1 /lcm status handler must also stay scoped to A, never resolving B.
    monkeypatch.setenv("HERMES_SESSION_ID", "same-r8")
    old_status = ctx_a.commands["lcm"]("status")
    assert str(home_b) not in old_status
    assert proto_a._session_id == ""
    assert _read_rows(home_a / "lcm.db") == []
    assert _read_rows(home_b / "lcm.db") == []
    ctx_b.unload_callbacks[0]()
    for p in (home_a / "lcm.db", home_b / "lcm.db"):
        if p.exists():
            p.unlink()

    # 2. Superseded live binding returns BINDING_CHANGED during _run_stably revalidation (Astra R8 #2).
    hs_a = tmp_path / "r8_sup_a"
    hs_b = tmp_path / "r8_sup_b"
    hs_a.mkdir()
    hs_b.mkdir()
    reg_sup = engine_registry._ManagerEngineRegistry()
    ea = LCMEngine(config=LCMConfig(embeddings_enabled=False, temporal_rollups_enabled=False), hermes_home=str(hs_a))
    eb = LCMEngine(config=LCMConfig(embeddings_enabled=False, temporal_rollups_enabled=False), hermes_home=str(hs_b))
    engine_registry.bind_engine_manager_registry(ea, reg_sup)
    engine_registry.bind_engine_manager_registry(eb, reg_sup)
    ea.on_session_start("sup-s", platform="cli")
    results: list = []
    ea_selected = threading.Event()

    def _signaling_resolve(*args, **kwargs):
        res = orig_resolve(*args, **kwargs)
        if res is ea:
            ea_selected.set()
        return res

    with pytest.MonkeyPatch.context() as local_mp:
        local_mp.setattr(engine_registry, "resolve_active_lcm_engine", _signaling_resolve)
        with ea._stable_use_lock:
            t_use = threading.Thread(
                target=lambda: results.append(
                    orig_use_active(
                        lambda eng: eng.ingest([{"role": "user", "content": "B_TEXT"}]),
                        session_id="sup-s",
                        registry=reg_sup,
                    )
                )
            )
            t_use.start()
            assert ea_selected.wait(3.0)
            eb.on_session_start("sup-s", platform="cli")
    t_use.join(5.0)
    assert not t_use.is_alive()
    assert len(results) == 1 and results[0].status is ActiveEngineUseStatus.BINDING_CHANGED
    assert _read_rows(hs_a / "lcm.db") == []
    ea.shutdown()
    eb.shutdown()
    for p in (hs_a / "lcm.db", hs_b / "lcm.db"):
        if p.exists():
            p.unlink()

    # 3. Clearing only the two legacy module maps makes has_resident_lcm_engine() return False (#852 test compat).
    h_852 = tmp_path / "r8_852_clear"
    h_852.mkdir()
    with pytest.MonkeyPatch.context() as local_mp:
        local_mp.setattr(engine_registry, "_ACTIVE_ENGINES_BY_SESSION_ID", weakref.WeakValueDictionary())
        local_mp.setattr(engine_registry, "_ACTIVE_ENGINES_BY_CONVERSATION_ID", weakref.WeakValueDictionary())
        e_852 = LCMEngine(config=LCMConfig(embeddings_enabled=False, temporal_rollups_enabled=False), hermes_home=str(h_852))
        e_852.on_session_start("s-852", conversation_id="k-852", platform="cli")
        assert engine_registry.has_resident_lcm_engine() is True
        engine_registry._ACTIVE_ENGINES_BY_SESSION_ID.clear()
        engine_registry._ACTIVE_ENGINES_BY_CONVERSATION_ID.clear()
        assert engine_registry.has_resident_lcm_engine() is False
        e_852.shutdown()
    if (h_852 / "lcm.db").exists():
        (h_852 / "lcm.db").unlink()


def test_round9_shadowed_residency_inflight_cold_command_and_unmanaged_precedence(unload_lab, tmp_path, monkeypatch):
    """Covers Round 9 findings: shadowed residency after sibling shutdown/GC, in-flight cold-bind & profile-switch races, in-flight /lcm commands, and unmanaged fallback precedence."""
    import hermes_lcm
    from hermes_lcm import command, engine_registry
    from hermes_lcm.command_auth import Decision
    from hermes_lcm.config import LCMConfig
    from hermes_lcm.engine_registry import (
        ActiveEngineUseStatus,
        use_active_lcm_engine,
        use_cold_lcm_engine,
    )

    # 1. Production shadowed residency after sibling shutdown & GC (managed + managerless).
    ha, hb = tmp_path / "r9_shad_a", tmp_path / "r9_shad_b"
    ha.mkdir()
    hb.mkdir()
    reg_s = engine_registry._ManagerEngineRegistry()
    ea = LCMEngine(config=LCMConfig(embeddings_enabled=False, temporal_rollups_enabled=False), hermes_home=str(ha))
    eb = LCMEngine(config=LCMConfig(embeddings_enabled=False, temporal_rollups_enabled=False), hermes_home=str(hb))
    ep = LCMEngine(config=LCMConfig(embeddings_enabled=False, temporal_rollups_enabled=False), hermes_home=str(ha))
    for eng in (ea, eb, ep):
        engine_registry.bind_engine_manager_registry(eng, reg_s)
    ea.on_session_start("r9-shad", platform="cli")
    eb.on_session_start("r9-shad", platform="cli")
    eb.shutdown()
    assert len(reg_s.by_session) == 0 and len(reg_s.by_conversation) == 0
    assert engine_registry.has_resident_lcm_engine() is True
    assert engine_registry.has_resident_lcm_engine(registry=reg_s) is True
    assert use_cold_lcm_engine(ep, lambda _e: "ran", registry=reg_s).status is ActiveEngineUseStatus.RESIDENT_ENGINE_CONFLICT
    assert command.handle_lcm_command(
        "backup", ep,
        session_engine_resolved=False, session_context_present=True,
        session_profile=str(ha), engine_profile=str(ha),
        context_session_id="fresh-r9",
    ) == Decision.OWNERSHIP_UNPROVEN.value
    ea.shutdown()
    ep.shutdown()

    # Managerless GC variant: sibling B is dropped and collected, leaving live A only in home maps.
    ea_ml = LCMEngine(config=LCMConfig(embeddings_enabled=False, temporal_rollups_enabled=False), hermes_home=str(ha))
    ep_ml = LCMEngine(config=LCMConfig(embeddings_enabled=False, temporal_rollups_enabled=False), hermes_home=str(ha))
    ea_ml.on_session_start("r9-shad-ml", platform="cli")

    def _bind_and_drop_sibling() -> weakref.ref:
        eb_ml = LCMEngine(config=LCMConfig(embeddings_enabled=False, temporal_rollups_enabled=False), hermes_home=str(hb))
        eb_ml.on_session_start("r9-shad-ml", platform="cli")
        return weakref.ref(eb_ml)

    eb_ref = _bind_and_drop_sibling()
    gc.collect()
    assert eb_ref() is None
    assert engine_registry.has_resident_lcm_engine() is True
    assert use_cold_lcm_engine(ep_ml, lambda _e: "ran").status is ActiveEngineUseStatus.RESIDENT_ENGINE_CONFLICT
    ea_ml.shutdown()
    ep_ml.shutdown()
    for p in (ha / "lcm.db", hb / "lcm.db"):
        if p.exists():
            p.unlink()

    # 2a. In-flight post_llm_call across unload persists rows ephemerally and leaves zero open handles.
    h_u1 = tmp_path / "r9_unload_race"
    h_u1.mkdir()
    monkeypatch.setattr(sys.modules["hermes_cli.config"], "get_hermes_home", lambda: h_u1)
    proto_u, ctx_u = unload_lab.register(profile_scoped=False)
    paused_u, resume_u = threading.Event(), threading.Event()
    orig_resolve = engine_registry.resolve_active_lcm_engine

    def _pause_unload_resolve(*args, **kwargs):
        if kwargs.get("session_id") == "r9-u-race" and not paused_u.is_set():
            paused_u.set()
            assert resume_u.wait(5.0)
        return orig_resolve(*args, **kwargs)

    with pytest.MonkeyPatch.context() as local_mp:
        local_mp.setattr(engine_registry, "resolve_active_lcm_engine", _pause_unload_resolve)
        t_u = threading.Thread(
            target=lambda: ctx_u.hooks["post_llm_call"](
                session_id="r9-u-race",
                conversation_id="r9-u-race",
                platform="cli",
                conversation_history=[
                    {"role": "user", "content": "INFLIGHT_TURN_Q"},
                    {"role": "assistant", "content": "INFLIGHT_TURN_A"},
                ],
            ),
        )
        t_u.start()
        assert paused_u.wait(3.0)
        ctx_u.unload_callbacks[0]()
        resume_u.set()
        t_u.join(5.0)
        assert not t_u.is_alive()
    assert proto_u._session_id == "r9-u-race"
    assert [r[3] for r in _read_rows(h_u1 / "lcm.db")] == ["INFLIGHT_TURN_Q", "INFLIGHT_TURN_A"]
    assert not proto_u._has_open_physical_connections()
    (h_u1 / "lcm.db").unlink()
    proto_u.ingest([{"role": "user", "content": "AFTER_DELETE"}])
    assert not (h_u1 / "lcm.db").exists()

    # 2b. In-flight post_llm_call profile-switch race must not cold-bind across profiles (Neon R9 #2).
    h_pa, h_pb = tmp_path / "r9_prof_a", tmp_path / "r9_prof_b"
    h_pa.mkdir()
    h_pb.mkdir()
    monkeypatch.setattr(sys.modules["hermes_cli.config"], "get_hermes_home", lambda: h_pa)
    proto_p, ctx_p = unload_lab.register(profile_scoped=True)
    ctx_p._manager.home_path = h_pa
    paused_p, resume_p = threading.Event(), threading.Event()

    def _pause_prof_resolve(*args, **kwargs):
        if kwargs.get("session_id") == "r9-p-race" and not paused_p.is_set():
            paused_p.set()
            assert resume_p.wait(5.0)
        return orig_resolve(*args, **kwargs)

    with pytest.MonkeyPatch.context() as local_mp:
        local_mp.setattr(engine_registry, "resolve_active_lcm_engine", _pause_prof_resolve)
        t_p = threading.Thread(
            target=lambda: ctx_p.hooks["post_llm_call"](
                session_id="r9-p-race",
                conversation_id="r9-p-race",
                platform="cli",
                conversation_history=[{"role": "user", "content": "CROSS_PROFILE_B_TURN"}],
            ),
        )
        t_p.start()
        assert paused_p.wait(3.0)
        ctx_p._manager.home_path = h_pb
        resume_p.set()
        t_p.join(5.0)
        assert not t_p.is_alive()
    assert proto_p._session_id == ""
    assert _read_rows(h_pa / "lcm.db") == []
    assert (
        use_cold_lcm_engine(
            proto_p,
            lambda _e: "ran",
            registry=proto_p._manager_registry,
            scope_fn=proto_p._hook_profile_scope,
        ).status
        is ActiveEngineUseStatus.BINDING_CHANGED
    )
    ctx_p.unload_callbacks[0]()
    if (h_pa / "lcm.db").exists():
        (h_pa / "lcm.db").unlink()

    # 3. In-flight /lcm status and /lcm backup paused during session-context lookup stay scoped to A (Astra R9 #3).
    hc_a, hc_b = tmp_path / "r9_cmd_a", tmp_path / "r9_cmd_b"
    hc_a.mkdir()
    hc_b.mkdir()
    cur_cmd_home = [hc_a]
    monkeypatch.setattr(sys.modules["hermes_cli.config"], "get_hermes_home", lambda: cur_cmd_home[0])
    for cmd_arg in ("status", "backup"):
        cur_cmd_home[0] = hc_a
        _proto_ca, ctx_ca = unload_lab.register(profile_scoped=False)
        paused_c, resume_c = threading.Event(), threading.Event()
        cmd_out: list[str] = []
        orig_ctx_val = hermes_lcm._session_context_value

        def _pausing_ctx_val(name, _orig=orig_ctx_val, _p=paused_c, _r=resume_c):
            if name == "HERMES_SESSION_ID" and not _p.is_set():
                _p.set()
                assert _r.wait(5.0)
            return _orig(name)

        monkeypatch.setenv("HERMES_SESSION_ID", f"r9-cmd-{cmd_arg}")
        with pytest.MonkeyPatch.context() as local_mp:
            local_mp.setattr(hermes_lcm, "_session_context_value", _pausing_ctx_val)
            t_cmd = threading.Thread(target=lambda: cmd_out.append(ctx_ca.commands["lcm"](cmd_arg)))
            t_cmd.start()
            assert paused_c.wait(3.0)
            ctx_ca.unload_callbacks[0]()
            cur_cmd_home[0] = hc_b
            pkg_cb = unload_lab.fresh_pkg(f"r9_cmd_b_{cmd_arg}")
            proto_cb, ctx_cb = unload_lab.register(pkg=pkg_cb, manager=ctx_ca._manager, profile_scoped=False)
            clone_cb = proto_cb.clone_for_agent()
            clone_cb.on_session_start(f"r9-cmd-{cmd_arg}", platform="cli")
            clone_cb.ingest([{"role": "user", "content": "B_ONLY_ROW"}])
            resume_c.set()
            t_cmd.join(5.0)
            assert not t_cmd.is_alive()
        assert len(cmd_out) == 1
        assert str(hc_b) not in cmd_out[0]
        if cmd_arg == "backup":
            b_backups = hc_b / "backups"
            assert not b_backups.exists() or not any(b_backups.rglob("*"))
        ctx_cb.unload_callbacks[0]()
        for p in (hc_a / "lcm.db", hc_b / "lcm.db"):
            if p.exists():
                p.unlink()
        if (hc_a / "backups").exists():
            shutil.rmtree(hc_a / "backups")

    # 4. Managed engine supersedes unmanaged module-local fallback during _binding_still_selects (Astra R9 #4).
    hu = tmp_path / "r9_unm_prec"
    hu.mkdir()
    reg_u = engine_registry._ManagerEngineRegistry()
    unm_a = LCMEngine(
        config=LCMConfig(database_path=str(hu / "unm_a.db"), embeddings_enabled=False, temporal_rollups_enabled=False),
        hermes_home=str(hu),
    )
    mgr_b = LCMEngine(
        config=LCMConfig(database_path=str(hu / "mgr_b.db"), embeddings_enabled=False, temporal_rollups_enabled=False),
        hermes_home=str(hu),
    )
    engine_registry.bind_engine_manager_registry(mgr_b, reg_u)
    unm_a.on_session_start("r9-unm-s", platform="cli")
    unm_selected = threading.Event()
    unm_results: list = []

    def _sig_unm_resolve(*args, **kwargs):
        res = orig_resolve(*args, **kwargs)
        if res is unm_a:
            unm_selected.set()
        return res

    with pytest.MonkeyPatch.context() as local_mp:
        local_mp.setattr(engine_registry, "resolve_active_lcm_engine", _sig_unm_resolve)
        with unm_a._stable_use_lock:
            t_unm = threading.Thread(
                target=lambda: unm_results.append(
                    use_active_lcm_engine(
                        lambda eng: eng.ingest([{"role": "user", "content": "UNMANAGED_STALE_TURN"}]),
                        session_id="r9-unm-s",
                        registry=reg_u,
                        hermes_home=str(hu),
                    )
                )
            )
            t_unm.start()
            assert unm_selected.wait(3.0)
            mgr_b.on_session_start("r9-unm-s", platform="cli")
    t_unm.join(5.0)
    assert not t_unm.is_alive()
    assert len(unm_results) == 1 and unm_results[0].status is ActiveEngineUseStatus.BINDING_CHANGED
    assert _read_rows(hu / "unm_a.db") == []
    unm_a.shutdown()
    mgr_b.shutdown()
    for p in (hu / "unm_a.db", hu / "mgr_b.db"):
        if p.exists():
            p.unlink()


def test_round10_profile_scoped_command_rebind_cold_race_delegate_child_and_failed_register(unload_lab, tmp_path, monkeypatch):
    """Covers Round 10 findings: profile-scoped/post-unload resolved /lcm, mid-command clone rebind, cold-start residency-lock race, post-unload delegated child rows, failed first open past unload deadline, and failed register() group cleanup."""
    import hermes_lcm
    from hermes_lcm import engine_registry, maintenance_scheduler
    from hermes_lcm.engine_registry import ActiveEngineUseStatus, use_cold_lcm_engine

    # 1. Profile-scoped active clone /lcm status & backup + post-unload surviving clone /lcm status (no NameError).
    hp = tmp_path / "r10_prof"
    hp.mkdir()
    monkeypatch.setattr(sys.modules["hermes_cli.config"], "get_hermes_home", lambda: hp)
    proto_p, ctx_p = unload_lab.register(profile_scoped=True)
    ctx_p._manager.home_path = hp
    clone_p = proto_p.clone_for_agent()
    clone_p.on_session_start("r10-prof-s", platform="cli")
    clone_p.ingest([{"role": "user", "content": "R10_PROF_ROW"}])
    monkeypatch.setenv("HERMES_SESSION_ID", "r10-prof-s")
    status_p = ctx_p.commands["lcm"]("status")
    assert str(hp) in status_p
    backup_p = ctx_p.commands["lcm"]("backup")
    assert "backup" in backup_p.lower()
    ctx_p.unload_callbacks[0]()
    # Post-unload resolved surviving clone on non-profile-scoped host also succeeds without NameError.
    h_un = tmp_path / "r10_unscoped_post"
    h_un.mkdir()
    monkeypatch.setattr(sys.modules["hermes_cli.config"], "get_hermes_home", lambda: h_un)
    proto_un, ctx_un = unload_lab.register(profile_scoped=False)
    clone_un = proto_un.clone_for_agent()
    clone_un.on_session_start("r10-un-s", platform="cli")
    clone_un.ingest([{"role": "user", "content": "R10_UN_ROW"}])
    ctx_un.unload_callbacks[0]()
    monkeypatch.setenv("HERMES_SESSION_ID", "r10-un-s")
    status_un = ctx_un.commands["lcm"]("status")
    assert str(h_un) in status_un
    for p in (hp / "lcm.db", h_un / "lcm.db"):
        if p.exists():
            p.unlink()
    if (hp / "backups").exists():
        shutil.rmtree(hp / "backups")

    # 2. Clone rebound A -> B + unload + reload between command resolution and execution cannot act on B (Astra R10 #2).
    ha2, hb2 = tmp_path / "r10_reb_a", tmp_path / "r10_reb_b"
    ha2.mkdir()
    hb2.mkdir()
    cur_h2 = [ha2]
    monkeypatch.setattr(sys.modules["hermes_cli.config"], "get_hermes_home", lambda: cur_h2[0])
    for cmd_arg in ("status", "backup"):
        resolved_ev, resume_ev = threading.Event(), threading.Event()
        cmd_res: list[str] = []
        orig_res = engine_registry.resolve_active_lcm_engine
        target_clone: list = []

        def _pause_after_resolve(*args, _orig=orig_res, _r=resolved_ev, _g=resume_ev, _t=target_clone, **kwargs):
            found = _orig(*args, **kwargs)
            if _t and found is _t[0] and not _r.is_set():
                _r.set()
                assert _g.wait(5.0)
            return found

        with pytest.MonkeyPatch.context() as local_mp:
            local_mp.setattr(engine_registry, "resolve_active_lcm_engine", _pause_after_resolve)
            cur_h2[0] = ha2
            proto_a2, ctx_a2 = unload_lab.register(profile_scoped=False)
            clone_a2 = proto_a2.clone_for_agent()
            target_clone.append(clone_a2)
            sid2 = f"r10-reb-{cmd_arg}"
            clone_a2.on_session_start(sid2, platform="cli")
            clone_a2.ingest([{"role": "user", "content": "A2_ROW"}])
            monkeypatch.setenv("HERMES_SESSION_ID", sid2)
            t_c2 = threading.Thread(target=lambda: cmd_res.append(ctx_a2.commands["lcm"](cmd_arg)))
            t_c2.start()
            assert resolved_ev.wait(3.0)
            # Rebind selected clone to B, unload A, register fresh B.
            clone_a2.on_session_start(sid2, platform="cli", hermes_home=str(hb2))
            clone_a2.ingest([{"role": "user", "content": "B2_ROW"}])
            ctx_a2.unload_callbacks[0]()
            cur_h2[0] = hb2
            pkg_b2 = unload_lab.fresh_pkg(f"r10_reb_b_{cmd_arg}")
            proto_b2, ctx_b2 = unload_lab.register(pkg=pkg_b2, manager=ctx_a2._manager, profile_scoped=False)
            clone_b2 = proto_b2.clone_for_agent()
            clone_b2.on_session_start(sid2, platform="cli")
            resume_ev.set()
            t_c2.join(5.0)
            assert not t_c2.is_alive()
        assert len(cmd_res) == 1
        assert str(hb2) not in cmd_res[0]
        if cmd_arg == "backup":
            b2_bak = hb2 / "backups"
            assert not b2_bak.exists() or not any(b2_bak.rglob("*"))
        ctx_b2.unload_callbacks[0]()
        for p in (ha2 / "lcm.db", hb2 / "lcm.db"):
            if p.exists():
                p.unlink()
        if (ha2 / "backups").exists():
            shutil.rmtree(ha2 / "backups")

    # 3. Cold-start race: unloading or switching profile while has_resident_lcm_engine blocks on reg.lock (Astra R10 #3).
    for mode in ("unload", "profile_switch"):
        hc3, hc3_b = tmp_path / f"r10_cold_{mode}_a", tmp_path / f"r10_cold_{mode}_b"
        hc3.mkdir()
        hc3_b.mkdir()
        monkeypatch.setattr(sys.modules["hermes_cli.config"], "get_hermes_home", lambda: hc3)
        proto_c3, ctx_c3 = unload_lab.register(profile_scoped=(mode == "profile_switch"))
        if mode == "profile_switch":
            ctx_c3._manager.home_path = hc3
        entered_res = threading.Event()
        cold_out: list = []
        orig_has_res = engine_registry.has_resident_lcm_engine

        def _signaling_has_res(*args, _orig=orig_has_res, _ev=entered_res, **kwargs):
            _ev.set()
            return _orig(*args, **kwargs)

        reg_c3 = proto_c3._manager_registry
        with pytest.MonkeyPatch.context() as local_mp:
            local_mp.setattr(engine_registry, "has_resident_lcm_engine", _signaling_has_res)
            with reg_c3.lock:
                t_c3 = threading.Thread(
                    target=lambda: cold_out.append(
                        use_cold_lcm_engine(
                            proto_c3,
                            lambda eng: (
                                eng._on_session_start_unlocked(f"r10-cold-{mode}"),
                                eng.ingest([{"role": "user", "content": "OLD_HOOK_DATA"}]),
                            ),
                            registry=reg_c3,
                            hermes_home=str(hc3) if mode == "profile_switch" else "",
                            scope_fn=proto_c3._hook_profile_scope,
                        )
                    )
                )
                t_c3.start()
                assert entered_res.wait(3.0)
                if mode == "unload":
                    proto_c3._unload_group.closing.set()
                    proto_c3._begin_plugin_unload()
                else:
                    ctx_c3._manager.home_path = hc3_b
            t_c3.join(5.0)
            assert not t_c3.is_alive()
        assert len(cold_out) == 1
        if mode == "unload":
            assert cold_out[0].status is ActiveEngineUseStatus.USED
            assert proto_c3._session_id == "r10-cold-unload"
            assert [r[3] for r in _read_rows(hc3 / "lcm.db")] == ["OLD_HOOK_DATA"]
            assert not proto_c3._has_open_physical_connections()
            ctx_c3.unload_callbacks[0]()
            (hc3 / "lcm.db").unlink()
        else:
            assert cold_out[0].status is ActiveEngineUseStatus.BINDING_CHANGED
            assert proto_c3._session_id == ""
            assert not (hc3 / "lcm.db").exists()
            ctx_c3.unload_callbacks[0]()

    # 4. Bypassed #1931 delegated subagent child surviving plugin unload still stores child rows via _store_delegate_child (Neon R10 #2, Astra R10 #4).
    hd = tmp_path / "r10_delegate"
    hd.mkdir()
    monkeypatch.setattr(sys.modules["hermes_cli.config"], "get_hermes_home", lambda: hd)
    proto_d, ctx_d = unload_lab.register(profile_scoped=True)
    ctx_d._manager.home_path = hd
    parent_d = proto_d.clone_for_agent()
    parent_d.on_session_start("r10-parent", platform="cli")
    parent_d.ingest([{"role": "user", "content": "PARENT_ROW"}])

    class _DelegateAgent:
        def __init__(self, sid: str, parent_sid: str):
            self.session_id = sid
            self._parent_session_id = parent_sid
            self._subagent_id = "sa-r10"
            self._delegate_depth = 1
            self.log_prefix = "[subagent-0]"
            self.enabled_toolsets = ["terminal", "file"]

        def start(self, eng):
            eng.on_session_start(self.session_id, platform="subagent", context_length=200_000)

        def turn(self, ctx_obj, eng, history):
            ctx_obj.hooks["post_llm_call"](
                session_id=self.session_id,
                platform="subagent",
                context_compressor=eng,
                conversation_history=list(history),
            )

    child_d = proto_d.clone_for_agent()
    child_agent = _DelegateAgent("r10-child", "r10-parent")
    child_agent.start(child_d)
    assert child_d._session_id == ""  # genuinely bypassed #1931 child (not managed)
    ctx_d.unload_callbacks[0]()
    # Explicit context_compressor=child_d after unload must store child rows via _store_delegate_child.
    child_agent.turn(
        ctx_d,
        child_d,
        [
            {"role": "user", "content": "CHILD_USER_AFTER_UNLOAD"},
            {"role": "assistant", "content": "CHILD_ASST_AFTER_UNLOAD"},
        ],
    )
    child_rows = [r for r in _read_rows(hd / "lcm.db") if r[0] == "r10-child"]
    assert [r[3] for r in child_rows] == ["CHILD_USER_AFTER_UNLOAD", "CHILD_ASST_AFTER_UNLOAD"]
    (hd / "lcm.db").unlink()

    # 5. Pre-existing DB whose first open holds _storage_lock past unload deadline and fails schema validation is never recreated after deletion (Astra R10 #5).
    hs5 = tmp_path / "r10_schema_race"
    hs5.mkdir()
    db5 = hs5 / "lcm.db"
    with closing(sqlite3.connect(db5)) as c5, c5:
        c5.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT)")
        c5.execute("INSERT INTO metadata VALUES ('schema_version', '999')")
    monkeypatch.setattr(sys.modules["hermes_cli.config"], "get_hermes_home", lambda: hs5)
    monkeypatch.setenv("LCM_SHUTDOWN_COMPACTION_WAIT_S", "0.05")
    proto_5, ctx_5 = unload_lab.register(profile_scoped=True)
    clone_5 = proto_5.clone_for_agent()
    open_started, allow_finish = threading.Event(), threading.Event()
    orig_bind = clone_5._bind_storage

    def _slow_bind(*args, **kwargs):
        open_started.set()
        assert allow_finish.wait(5.0)
        return orig_bind(*args, **kwargs)

    clone_5._bind_storage = _slow_bind
    open_errs: list[BaseException] = []

    def _run_first_open():
        try:
            clone_5.on_session_start("r10-s5", platform="cli")
        except BaseException as exc:
            open_errs.append(exc)

    t5 = threading.Thread(target=_run_first_open)
    t5.start()
    assert open_started.wait(3.0)
    # Unload runs and times out acquiring _storage_lock while _slow_bind holds it.
    ctx_5.unload_callbacks[0]()
    allow_finish.set()
    t5.join(5.0)
    assert not t5.is_alive()
    assert len(open_errs) == 1 and isinstance(open_errs[0], db_bootstrap.SchemaVersionTooNewError)
    db5.unlink()
    assert not db5.exists()
    clone_5.on_session_start("r10-s5-late", platform="cli")
    assert not db5.exists()
    assert clone_5._session_id == ""
    with pytest.raises(engine_registry._UnloadedDatabaseMissingError):
        clone_5._ensure_storage()
    assert not db5.exists()

    # 6. Failed register() detaches its EngineUnloadGroup so _LIVE_UNLOAD_GROUPS does not leak (Astra R10 #6).
    hf = tmp_path / "r10_failed_reg"
    hf.mkdir()
    monkeypatch.setattr(sys.modules["hermes_cli.config"], "get_hermes_home", lambda: hf)
    with engine_registry._LIVE_UNLOAD_GROUPS_LOCK:
        before_groups = set(engine_registry._LIVE_UNLOAD_GROUPS)
    bad_ctx = SimpleNamespace(
        _manager=SimpleNamespace(_context_engine=None, home_path=hf),
        _load_abandoned=False,
        register_context_engine=lambda _eng: (_ for _ in ()).throw(RuntimeError("host slot failed")),
        register_skill=lambda *a, **k: None,
        register_system_prompt_section=lambda *a: None,
        register_hook=lambda *a, **k: None,
        register_tool=lambda **k: None,
        register_command=lambda *a, **k: None,
        on_unload=lambda _cb: None,
    )
    with pytest.raises(RuntimeError, match="host slot failed"):
        hermes_lcm.register(bad_ctx)
    with engine_registry._LIVE_UNLOAD_GROUPS_LOCK:
        assert set(engine_registry._LIVE_UNLOAD_GROUPS) == before_groups
    # A subsequent successful registration + unload sees zero leaked groups and cleans up exit hooks.
    maintenance_scheduler._ensure_pending_tail_exit_hook()
    _proto_ok, ctx_ok = unload_lab.register(profile_scoped=True)
    ctx_ok.unload_callbacks[0]()
    with engine_registry._LIVE_UNLOAD_GROUPS_LOCK:
        assert set(engine_registry._LIVE_UNLOAD_GROUPS) == before_groups
    if not before_groups:
        with maintenance_scheduler._EXIT_HOOK_LOCK:
            assert not maintenance_scheduler._EXIT_TAIL_FLUSH_REGISTERED
            assert not maintenance_scheduler._EMBEDDING_EXIT_QUIESCE_REGISTERED


def test_round11_stuck_window_inflight_first_open_relative_path_failed_reg_deadline_and_cross_gen_refusal(
    unload_lab, tmp_path, monkeypatch,
):
    """Covers Round 11 findings: stuck-window apply cross-profile rebind, in-flight first open after unload+delete, timed-out unload relative path pinning, failed register() with published clone, bounded retire_local_model_prepare under _STATE_LOCK contention, and cross-generation StoreOwnerRefused in /lcm."""
    import hermes_lcm
    from hermes_lcm import embedding_maintenance, engine_registry
    from hermes_lcm.config import LCMConfig

    # 1. doctor repair stuck-window apply cannot mutate B when clone rebinds A -> B after resolution (Astra R11 #1).
    ha1, hb1 = tmp_path / "r11_sw_a", tmp_path / "r11_sw_b"
    ha1.mkdir()
    hb1.mkdir()
    monkeypatch.setattr(sys.modules["hermes_cli.config"], "get_hermes_home", lambda: ha1)
    resolved_ev, resume_ev = threading.Event(), threading.Event()
    orig_res = engine_registry.resolve_active_lcm_engine
    sw_target: list = []

    def _pause_sw_resolve(*args, **kwargs):
        found = orig_res(*args, **kwargs)
        if sw_target and found is sw_target[0] and not resolved_ev.is_set():
            resolved_ev.set()
            assert resume_ev.wait(5.0)
        return found

    sw_out: list[str] = []
    with pytest.MonkeyPatch.context() as local_mp:
        local_mp.setattr(engine_registry, "resolve_active_lcm_engine", _pause_sw_resolve)
        proto_sw, ctx_sw = unload_lab.register(profile_scoped=False)
        clone_sw = proto_sw.clone_for_agent()
        sw_target.append(clone_sw)
        clone_sw.on_session_start("r11-sw-s", platform="cli")
        clone_sw.ingest([{"role": "user", "content": "SW_A"}])
        cand_rec = json.dumps({
            "session": "r11-sw-s",
            "conversation": "r11-sw-s",
            "frontier": clone_sw._store_complete_frontier(),
            "digests": ["d1"],
            "originals": [1],
            "first": 1,
            "last": 1,
            "boundary": 1,
            "carrier_nodes": [],
            "streak": 2,
            "time": 1.0,
        })
        clone_sw._store.connection.execute(
            "INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)",
            ("stuck_window_candidate:r11-sw-s", cand_rec),
        )
        clone_sw._store.connection.commit()
        clone_sw._store._stuck_window_keys["stuck_window_candidate:r11-sw-s"] = True
        clone_sw._compress_refusal = {"refused": True, "reason": "test_stuck"}
        monkeypatch.setenv("HERMES_SESSION_ID", "r11-sw-s")
        t_sw = threading.Thread(
            target=lambda: sw_out.append(ctx_sw.commands["lcm"]("doctor repair stuck-window apply"))
        )
        t_sw.start()
        assert resolved_ev.wait(3.0)
        clone_sw.on_session_start("r11-sw-s", platform="cli", hermes_home=str(hb1))
        clone_sw.ingest([{"role": "user", "content": "SW_B"}])
        cand_b = json.dumps({
            "session": "r11-sw-s",
            "conversation": "r11-sw-s",
            "frontier": clone_sw._store_complete_frontier(),
            "digests": ["d1"],
            "originals": [1],
            "first": 1,
            "last": 1,
            "boundary": 1,
            "carrier_nodes": [],
            "streak": 2,
            "time": 1.0,
        })
        clone_sw._store.connection.execute(
            "INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)",
            ("stuck_window_candidate:r11-sw-s", cand_b),
        )
        clone_sw._store.connection.commit()
        clone_sw._store._stuck_window_keys["stuck_window_candidate:r11-sw-s"] = True
        clone_sw._compress_refusal = {"refused": True, "reason": "test_stuck"}
        ctx_sw.unload_callbacks[0]()
        resume_ev.set()
        t_sw.join(5.0)
        assert not t_sw.is_alive()
    assert len(sw_out) == 1
    with closing(sqlite3.connect(hb1 / "lcm.db")) as cb1:
        armed = cb1.execute(
            "SELECT value FROM metadata WHERE key LIKE '%stuck%'"
        ).fetchall()
    assert all("armed" not in str(v) for (v,) in armed)
    for p in (ha1 / "lcm.db", hb1 / "lcm.db"):
        if p.exists():
            p.unlink()

    # 2. In-flight first open paused inside _bind_storage before unload+delete must not recreate deleted DB (Astra R11 #2).
    h2 = tmp_path / "r11_inflight_open"
    h2.mkdir()
    db2 = h2 / "lcm.db"
    seed2 = LCMEngine(config=LCMConfig(embeddings_enabled=False, temporal_rollups_enabled=False), hermes_home=str(h2))
    seed2.on_session_start("seed-r11-2", platform="cli")
    seed2.ingest([{"role": "user", "content": "SEED2"}])
    seed2.shutdown()
    assert db2.is_file()
    monkeypatch.setattr(sys.modules["hermes_cli.config"], "get_hermes_home", lambda: h2)
    monkeypatch.setenv("LCM_SHUTDOWN_COMPACTION_WAIT_S", "0.05")
    proto_2, ctx_2 = unload_lab.register(profile_scoped=True)
    clone_2 = proto_2.clone_for_agent()
    entered_bind, resume_bind = threading.Event(), threading.Event()
    orig_bind2 = clone_2._bind_storage

    def _pausing_bind2(*args, **kwargs):
        entered_bind.set()
        assert resume_bind.wait(5.0)
        return orig_bind2(*args, **kwargs)

    clone_2._bind_storage = _pausing_bind2
    t2 = threading.Thread(target=lambda: clone_2.on_session_start("r11-2-s", platform="cli"))
    t2.start()
    assert entered_bind.wait(3.0)
    ctx_2.unload_callbacks[0]()
    db2.unlink()
    assert not db2.exists()
    resume_bind.set()
    t2.join(5.0)
    assert not t2.is_alive()
    assert not db2.exists()
    assert clone_2._session_id == ""

    # 3. Timed-out unload pins relative _db_path so chdir + retry never writes to foreign dir's rel.db (Astra R11 #3).
    dir_a, dir_b = tmp_path / "r11_rel_a", tmp_path / "r11_rel_b"
    dir_a.mkdir()
    dir_b.mkdir()
    with closing(sqlite3.connect(dir_a / "rel.db")) as ca3, ca3:
        ca3.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT)")
        ca3.execute("INSERT INTO metadata VALUES ('schema_version', '999')")
    seed_b3 = LCMEngine(
        config=LCMConfig(database_path=str(dir_b / "rel.db"), embeddings_enabled=False, temporal_rollups_enabled=False),
        hermes_home=str(dir_b),
    )
    seed_b3.on_session_start("seed-b3", platform="cli")
    seed_b3.ingest([{"role": "user", "content": "B3_ONLY"}])
    seed_b3.shutdown()
    monkeypatch.chdir(dir_a)
    monkeypatch.setenv("LCM_DATABASE_PATH", "rel.db")
    monkeypatch.setenv("LCM_ALLOW_SHARED_DATABASE", "true")
    monkeypatch.setenv("LCM_SHUTDOWN_COMPACTION_WAIT_S", "0.05")
    monkeypatch.setattr(sys.modules["hermes_cli.config"], "get_hermes_home", lambda: dir_a)
    proto_3, ctx_3 = unload_lab.register(profile_scoped=True)
    clone_3 = proto_3.clone_for_agent()
    entered_b3, resume_b3 = threading.Event(), threading.Event()
    orig_bind3 = clone_3._bind_storage

    def _pausing_bind3(*args, **kwargs):
        entered_b3.set()
        assert resume_b3.wait(5.0)
        return orig_bind3(*args, **kwargs)

    clone_3._bind_storage = _pausing_bind3
    errs3: list[BaseException] = []

    def _first_open3():
        try:
            clone_3.on_session_start("r11-3-s", platform="cli")
        except BaseException as exc:
            errs3.append(exc)

    t3 = threading.Thread(target=_first_open3)
    t3.start()
    assert entered_b3.wait(3.0)
    ctx_3.unload_callbacks[0]()
    resume_b3.set()
    t3.join(5.0)
    assert len(errs3) == 1 and isinstance(errs3[0], db_bootstrap.SchemaVersionTooNewError)
    monkeypatch.chdir(dir_b)
    clone_3._bind_storage = orig_bind3
    with pytest.raises(db_bootstrap.SchemaVersionTooNewError):
        clone_3.on_session_start("r11-3-retry", platform="cli")
    assert [r[3] for r in _read_rows(dir_b / "rel.db")] == ["B3_ONLY"]
    monkeypatch.delenv("LCM_DATABASE_PATH", raising=False)
    monkeypatch.delenv("LCM_ALLOW_SHARED_DATABASE", raising=False)
    for p in (dir_a / "rel.db", dir_b / "rel.db"):
        if p.exists():
            p.unlink()

    # 4. Failed register() after publishing/opening clone and accepting on_unload still closes handles (Astra R11 #4).
    h4 = tmp_path / "r11_fail_after_pub"
    h4.mkdir()
    monkeypatch.setattr(sys.modules["hermes_cli.config"], "get_hermes_home", lambda: h4)
    accepted_unloads: list = []
    published_clones: list = []

    def _pub_and_open(eng):
        cl = eng.clone_for_agent()
        cl.on_session_start("r11-pub-s", platform="cli")
        cl.ingest([{"role": "user", "content": "PUB_ROW"}])
        published_clones.append(cl)

    bad_cmd_ctx = SimpleNamespace(
        _manager=SimpleNamespace(_context_engine=None, home_path=h4),
        _load_abandoned=False,
        register_context_engine=_pub_and_open,
        register_skill=lambda *a, **k: None,
        register_system_prompt_section=lambda *a: None,
        register_hook=lambda *a, **k: None,
        register_tool=lambda **k: None,
        register_command=lambda *a, **k: (_ for _ in ()).throw(RuntimeError("cmd reg failed")),
        on_unload=accepted_unloads.append,
    )
    with pytest.raises(RuntimeError, match="cmd reg failed"):
        hermes_lcm.register(bad_cmd_ctx)
    assert len(accepted_unloads) == 1
    accepted_unloads[0]()
    (h4 / "lcm.db").unlink()

    # 5. Unload deadline stays bounded under embedding_maintenance._STATE_LOCK contention (Astra R11 #5).
    h5 = tmp_path / "r11_emb_lock"
    h5.mkdir()
    monkeypatch.setattr(sys.modules["hermes_cli.config"], "get_hermes_home", lambda: h5)
    monkeypatch.setenv("LCM_SHUTDOWN_COMPACTION_WAIT_S", "0.05")
    _proto_5, ctx_5 = unload_lab.register(profile_scoped=True)
    lock_held, release_lock = threading.Event(), threading.Event()

    def _hold_state_lock():
        with embedding_maintenance._STATE_LOCK:
            lock_held.set()
            release_lock.wait(2.0)

    t_hold = threading.Thread(target=_hold_state_lock)
    t_hold.start()
    assert lock_held.wait(3.0)
    try:
        t0 = time.monotonic()
        ctx_5.unload_callbacks[0]()
        elapsed = time.monotonic() - t0
    finally:
        release_lock.set()
        t_hold.join(3.0)
    assert elapsed < 0.45, f"unload exceeded bounded deadline under _STATE_LOCK contention: {elapsed:.3f}s"

    # 6. Cross-generation StoreOwnerRefused from a retained Gen-1 clone is caught cleanly by Gen-2 /lcm backup (Astra R11 #6).
    h6_a, h6_b = tmp_path / "r11_xgen_a", tmp_path / "r11_xgen_b"
    h6_a.mkdir()
    h6_b.mkdir()
    custom_db = tmp_path / "r11_xgen_custom.db"
    monkeypatch.setenv("LCM_DATABASE_PATH", str(custom_db))
    monkeypatch.setattr(sys.modules["hermes_cli.config"], "get_hermes_home", lambda: h6_a)
    proto_6a, ctx_6a = unload_lab.register(profile_scoped=False)
    clone_6a = proto_6a.clone_for_agent()
    clone_6a.on_session_start("r11-xgen-s", platform="cli")
    clone_6a.ingest([{"role": "user", "content": "XGEN_ROW"}])
    ctx_6a.unload_callbacks[0]()
    # Stamp the custom DB with a foreign profile while unloaded.
    with closing(sqlite3.connect(custom_db)) as cx, cx:
        cx.execute("INSERT OR REPLACE INTO metadata (key, value) VALUES ('profile:owner', 'foreign-other-profile')")
    pkg_6b = unload_lab.fresh_pkg("r11_xgen_b")
    _proto_6b, ctx_6b = unload_lab.register(pkg=pkg_6b, manager=ctx_6a._manager, profile_scoped=False)
    monkeypatch.setenv("HERMES_SESSION_ID", "r11-xgen-s")
    out_6b = ctx_6b.commands["lcm"]("backup")
    assert "foreign-other-profile" in out_6b or "refused" in out_6b.lower()
    ctx_6b.unload_callbacks[0]()
    monkeypatch.delenv("LCM_DATABASE_PATH", raising=False)
    if custom_db.exists():
        custom_db.unlink()


def test_round12_open_policy_fts_fence_relative_tail_owner_unverified_failed_reg_and_emb_lock(
    unload_lab, tmp_path, monkeypatch,
):
    """Covers Round 12 findings: post-ConnectionPolicy unload+delete, post-check FTS worker suppression, relative-path sibling pending-tail flush, cross-gen StoreOwnerUnverified & stuck-window StoreOwnerRefused, failed register() with in-flight clone or missing on_unload, and _embedding_maintenance_lock not held across _STATE_LOCK."""
    import hermes_lcm
    from hermes_lcm import embedding_maintenance, sqlite_session, store as store_mod, store_owner
    from hermes_lcm.config import LCMConfig

    # 1. Pausing inside sqlite_session.open_connection after ConnectionPolicy build cannot recreate deleted DB (Astra R12 #1).
    h1 = tmp_path / "r12_policy_open"
    h1.mkdir()
    db1 = h1 / "lcm.db"
    seed1 = LCMEngine(config=LCMConfig(embeddings_enabled=False, temporal_rollups_enabled=False), hermes_home=str(h1))
    seed1.on_session_start("seed-r12-1", platform="cli")
    seed1.ingest([{"role": "user", "content": "SEED1"}])
    seed1.shutdown()
    assert db1.is_file()
    monkeypatch.setattr(sys.modules["hermes_cli.config"], "get_hermes_home", lambda: h1)
    monkeypatch.setenv("LCM_SHUTDOWN_COMPACTION_WAIT_S", "0.05")
    proto_1, ctx_1 = unload_lab.register(profile_scoped=True)
    clone_1 = proto_1.clone_for_agent()
    entered_oc, resume_oc = threading.Event(), threading.Event()
    orig_oc = sqlite_session.open_connection

    def _pausing_oc(policy):
        if str(db1.resolve()) in str(policy.database) and not entered_oc.is_set():
            entered_oc.set()
            assert resume_oc.wait(5.0)
        return orig_oc(policy)

    with pytest.MonkeyPatch.context() as local_mp:
        local_mp.setattr(sqlite_session, "open_connection", _pausing_oc)
        local_mp.setattr(store_mod, "open_connection", _pausing_oc)
        t1 = threading.Thread(target=lambda: clone_1.on_session_start("r12-1-s", platform="cli"))
        t1.start()
        assert entered_oc.wait(3.0)
        ctx_1.unload_callbacks[0]()
        db1.unlink()
        assert not db1.exists()
        resume_oc.set()
        t1.join(5.0)
        assert not t1.is_alive()
    assert not db1.exists()
    assert clone_1._session_id == ""

    # 2. FTS background integrity scan rechecks suppression inside _integrity_scan_lock after unload (Astra R12 #2).
    h2 = tmp_path / "r12_fts_fence"
    h2.mkdir()
    db2 = h2 / "lcm.db"
    monkeypatch.setattr(sys.modules["hermes_cli.config"], "get_hermes_home", lambda: h2)
    monkeypatch.setenv("LCM_SHUTDOWN_COMPACTION_WAIT_S", "0.05")
    monkeypatch.setenv("LCM_TEMPORAL_ROLLUPS_ENABLED", "0")
    proto_2, ctx_2 = unload_lab.register(profile_scoped=True)
    clone_2 = proto_2.clone_for_agent()
    clone_2.on_session_start("r12-2-s", platform="cli")
    clone_2.ingest([{"role": "user", "content": "FTS_ROW"}])
    db_bootstrap.join_background_integrity_scans(5.0)
    # Mark integrity scan due and invoke _dispatch_background_integrity_scan paused after initial check.
    entered_claim, resume_claim = threading.Event(), threading.Event()
    orig_writer = db_bootstrap.writer_connection

    def _pausing_writer(database, *args, **kwargs):
        if str(db2.resolve()) == str(database) and not entered_claim.is_set():
            entered_claim.set()
            assert resume_claim.wait(5.0)
        return orig_writer(database, *args, **kwargs)

    started_threads: list = []
    orig_thread_start = threading.Thread.start
    spec = store_mod.build_message_fts_spec()

    def _spy_start(self_t):
        if self_t.name == f"lcm-fts-integrity-{spec.table_name}":
            started_threads.append(self_t.name)
        return orig_thread_start(self_t)

    with clone_2._storage_lease():
        conn2 = clone_2._store.connection
        conn2.execute("DELETE FROM metadata WHERE key LIKE ?", (f"fts_integrity_%{spec.table_name}%",))
        conn2.commit()
    with pytest.MonkeyPatch.context() as local_mp:
        local_mp.setattr(db_bootstrap, "writer_connection", _pausing_writer)
        local_mp.setattr(threading.Thread, "start", _spy_start)

        def _run_dispatch():
            with clone_2._storage_lease():
                with db_bootstrap.suppress_background_db_workers(clone_2._is_unloaded_or_closing):
                    db_bootstrap._dispatch_background_integrity_scan(clone_2._store.connection, spec)

        t2 = threading.Thread(target=_run_dispatch)
        t2.start()
        assert entered_claim.wait(3.0)
        ctx_2.unload_callbacks[0]()
        resume_claim.set()
        t2.join(5.0)
        assert not t2.is_alive()
    assert started_threads == []
    monkeypatch.delenv("LCM_TEMPORAL_ROLLUPS_ENABLED", raising=False)
    db2.unlink()

    # 3. Relative-path pending tail is flushed by a fresh lazy sibling engine (Astra R12 #3).
    h3 = tmp_path / "r12_rel_tail"
    h3.mkdir()
    monkeypatch.chdir(h3)
    monkeypatch.setenv("LCM_DATABASE_PATH", "rel.db")
    monkeypatch.setenv("LCM_ALLOW_SHARED_DATABASE", "true")
    monkeypatch.setattr(sys.modules["hermes_cli.config"], "get_hermes_home", lambda: h3)
    proto_3, ctx_3 = unload_lab.register(profile_scoped=True)
    e3a = proto_3.clone_for_agent()
    e3a.on_session_start("r12-t1", platform="cli")
    e3a.ingest([{"role": "user", "content": "REL_U1"}])
    blocker3 = sqlite3.connect(str(h3 / "rel.db"), timeout=0.05)
    blocker3.execute("BEGIN IMMEDIATE")
    try:
        e3a.on_session_end("r12-t1", [{"role": "user", "content": "REL_U1"}, {"role": "assistant", "content": "REL_A1"}])
        assert e3a._pending_session_tails
    finally:
        blocker3.rollback()
        blocker3.close()
    e3b = proto_3.clone_for_agent()
    assert not e3b._db_path.is_absolute()
    e3b.on_session_start("r12-t2", platform="cli")
    assert not e3a._pending_session_tails
    assert [r[3] for r in _read_rows(h3 / "rel.db")] == ["REL_U1", "REL_A1"]
    ctx_3.unload_callbacks[0]()
    monkeypatch.delenv("LCM_DATABASE_PATH", raising=False)
    monkeypatch.delenv("LCM_ALLOW_SHARED_DATABASE", raising=False)
    (h3 / "rel.db").unlink()

    # 4. Cross-generation StoreOwnerUnverified (/lcm backup) and StoreOwnerRefused (stuck-window apply) are caught (Astra R12 #4).
    h4 = tmp_path / "r12_xgen_owner"
    h4.mkdir()
    custom4 = tmp_path / "r12_xgen_custom.db"
    monkeypatch.setenv("LCM_DATABASE_PATH", str(custom4))
    monkeypatch.setattr(sys.modules["hermes_cli.config"], "get_hermes_home", lambda: h4)
    proto_4a, ctx_4a = unload_lab.register(profile_scoped=False)
    clone_4a = proto_4a.clone_for_agent()
    clone_4a.on_session_start("r12-x4-s", platform="cli")
    clone_4a.ingest([{"role": "user", "content": "X4_ROW"}])
    ctx_4a.unload_callbacks[0]()
    pkg_4b = unload_lab.fresh_pkg("r12_xgen_b")
    _proto_4b, ctx_4b = unload_lab.register(pkg=pkg_4b, manager=ctx_4a._manager, profile_scoped=False)
    monkeypatch.setenv("HERMES_SESSION_ID", "r12-x4-s")
    # 4a: StoreOwnerUnverified (subclass of StoreOwnerRefused from Gen-1) during /lcm backup.
    orig_ensure_4a = clone_4a._ensure_storage
    monkeypatch.setattr(
        clone_4a,
        "_ensure_storage",
        lambda: (_ for _ in ()).throw(store_owner.StoreOwnerUnverified("unverified custom store")),
    )
    out_4_unv = ctx_4b.commands["lcm"]("backup")
    assert "unverified custom store" in out_4_unv
    # 4b: StoreOwnerRefused during doctor repair stuck-window apply.
    monkeypatch.setattr(
        clone_4a,
        "_ensure_storage",
        lambda: (_ for _ in ()).throw(store_owner.StoreOwnerRefused("refused stuck-window store")),
    )
    out_4_sw = ctx_4b.commands["lcm"]("doctor repair stuck-window apply")
    assert "refused stuck-window store" in out_4_sw
    monkeypatch.setattr(clone_4a, "_ensure_storage", orig_ensure_4a)
    ctx_4b.unload_callbacks[0]()
    monkeypatch.delenv("LCM_DATABASE_PATH", raising=False)
    if custom4.exists():
        custom4.unlink()

    # 5a. Failed register() after publishing clone with in-flight background first open closes handles on resume (Astra R12 #5).
    h5a = tmp_path / "r12_fail_inflight_clone"
    h5a.mkdir()
    monkeypatch.setattr(sys.modules["hermes_cli.config"], "get_hermes_home", lambda: h5a)
    monkeypatch.setenv("LCM_SHUTDOWN_COMPACTION_WAIT_S", "0.05")
    bind_entered_5, bind_resume_5 = threading.Event(), threading.Event()
    bg_threads_5: list[threading.Thread] = []

    def _pub_inflight_and_raise(eng):
        cl = eng.clone_for_agent()
        orig_b = cl._bind_storage

        def _slow_b(*args, **kwargs):
            bind_entered_5.set()
            assert bind_resume_5.wait(5.0)
            return orig_b(*args, **kwargs)

        cl._bind_storage = _slow_b
        t = threading.Thread(target=lambda: cl.on_session_start("r12-bg-s", platform="cli"))
        bg_threads_5.append(t)
        t.start()
        assert bind_entered_5.wait(3.0)
        raise RuntimeError("register_context_engine failed after clone start")

    ctx_5a = SimpleNamespace(
        _manager=SimpleNamespace(_context_engine=None, home_path=h5a),
        _load_abandoned=False,
        register_context_engine=_pub_inflight_and_raise,
        register_skill=lambda *a, **k: None,
        register_system_prompt_section=lambda *a: None,
        register_hook=lambda *a, **k: None,
        register_tool=lambda **k: None,
        register_command=lambda *a, **k: None,
        on_unload=lambda _cb: None,
    )
    with pytest.raises(RuntimeError, match="register_context_engine failed"):
        hermes_lcm.register(ctx_5a)
    bind_resume_5.set()
    for t in bg_threads_5:
        t.join(5.0)
        assert not t.is_alive()
    if (h5a / "lcm.db").exists():
        (h5a / "lcm.db").unlink()

    # 5b. Failed register_command after missing on_unload still closes published clone handles (Astra R12 #5).
    h5b = tmp_path / "r12_fail_no_on_unload"
    h5b.mkdir()
    monkeypatch.setattr(sys.modules["hermes_cli.config"], "get_hermes_home", lambda: h5b)
    kept_clones_5b: list = []

    def _pub_open_no_unload(eng):
        cl = eng.clone_for_agent()
        kept_clones_5b.append(cl)
        cl.on_session_start("r12-nou-s", platform="cli")
        cl.ingest([{"role": "user", "content": "NOU_ROW"}])

    ctx_5b = SimpleNamespace(
        _manager=SimpleNamespace(_context_engine=None, home_path=h5b),
        _load_abandoned=False,
        register_context_engine=_pub_open_no_unload,
        register_skill=lambda *a, **k: None,
        register_system_prompt_section=lambda *a: None,
        register_hook=lambda *a, **k: None,
        register_tool=lambda **k: None,
        register_command=lambda *a, **k: (_ for _ in ()).throw(RuntimeError("cmd reg failed no unload")),
    )
    with pytest.raises(RuntimeError, match="cmd reg failed no unload"):
        hermes_lcm.register(ctx_5b)
    assert len(kept_clones_5b) == 1
    assert not kept_clones_5b[0]._has_open_physical_connections()
    (h5b / "lcm.db").unlink()

    # 6. Concurrent _schedule_embedding_maintenance blocked on _STATE_LOCK does not stall unload past deadline (Astra R12 #6).
    h6 = tmp_path / "r12_emb_sched_lock"
    h6.mkdir()
    monkeypatch.setattr(sys.modules["hermes_cli.config"], "get_hermes_home", lambda: h6)
    monkeypatch.setenv("LCM_EMBEDDINGS_ENABLED", "1")
    monkeypatch.setenv("LCM_EMBEDDING_PROVIDER", "fastembed")
    monkeypatch.setenv("LCM_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    monkeypatch.setenv("LCM_SHUTDOWN_COMPACTION_WAIT_S", "0.05")
    proto_6, ctx_6 = unload_lab.register(profile_scoped=True)
    clone_6 = proto_6.clone_for_agent()
    clone_6.on_session_start("r12-emb-s", platform="cli")
    state_held, state_rel = threading.Event(), threading.Event()
    prep_entered = threading.Event()
    lock_observed: list[bool] = []

    def _blocking_start_prep(*_args, **_kwargs):
        lock_observed.append(clone_6._embedding_maintenance_lock.locked())
        prep_entered.set()
        with embedding_maintenance._STATE_LOCK:
            return False

    def _hold_state():
        with embedding_maintenance._STATE_LOCK:
            state_held.set()
            state_rel.wait(2.0)

    t_state = threading.Thread(target=_hold_state)
    t_state.start()
    assert state_held.wait(3.0)
    t_sched = None
    try:
        with pytest.MonkeyPatch.context() as local_mp:
            local_mp.setattr(embedding_maintenance, "start_local_model_prepare", _blocking_start_prep)
            t_sched = threading.Thread(target=clone_6._schedule_embedding_maintenance)
            t_sched.start()
            assert prep_entered.wait(3.0)
            t0 = time.monotonic()
            ctx_6.unload_callbacks[0]()
            elapsed = time.monotonic() - t0
    finally:
        state_rel.set()
        t_state.join(3.0)
        if t_sched is not None:
            t_sched.join(5.0)
    assert lock_observed and lock_observed[0] is False
    assert elapsed < 0.45, f"unload blocked behind _embedding_maintenance_lock -> _STATE_LOCK: {elapsed:.3f}s"
    monkeypatch.setenv("LCM_EMBEDDINGS_ENABLED", "0")
    monkeypatch.delenv("LCM_EMBEDDING_PROVIDER", raising=False)
    monkeypatch.delenv("LCM_EMBEDDING_MODEL", raising=False)
    if (h6 / "lcm.db").exists():
        (h6 / "lcm.db").unlink()


def test_round13_maintain_worker_lock_release_keeps_unload_bounded(unload_lab, tmp_path, monkeypatch):
    """Scheduled maintain() worker releases _embedding_maintenance_lock before start_local_model_prepare."""
    from hermes_lcm import embedding_maintenance, engine as engine_mod, maintenance_scheduler

    h = tmp_path / "r13_maintain_lock"
    h.mkdir()
    monkeypatch.setattr(sys.modules["hermes_cli.config"], "get_hermes_home", lambda: h)
    monkeypatch.setenv("LCM_EMBEDDINGS_ENABLED", "1")
    monkeypatch.setenv("LCM_EMBEDDING_PROVIDER", "fastembed")
    monkeypatch.setenv("LCM_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    monkeypatch.setenv("LCM_SHUTDOWN_COMPACTION_WAIT_S", "0.05")
    proto, ctx = unload_lab.register(profile_scoped=True)
    clone = proto.clone_for_agent()
    main_thread = threading.current_thread()
    state_held, state_rel = threading.Event(), threading.Event()
    maintain_entered = threading.Event()
    maintain_lock_held: list[bool] = []

    def _spy_prep(*_args, **_kwargs):
        if threading.current_thread() is main_thread:
            return False
        maintain_lock_held.append(clone._embedding_maintenance_lock.locked())
        maintain_entered.set()
        with embedding_maintenance._STATE_LOCK:
            return False

    def _hold_state():
        with embedding_maintenance._STATE_LOCK:
            state_held.set()
            state_rel.wait(2.0)

    t_state = threading.Thread(target=_hold_state)
    t_state.start()
    assert state_held.wait(3.0)
    try:
        with pytest.MonkeyPatch.context() as local_mp:
            local_mp.setattr(embedding_maintenance, "start_local_model_prepare", _spy_prep)
            local_mp.setattr(engine_mod, "run_incremental_embedding_pass", lambda *a, **k: None)
            clone.on_session_start("r13-m-s", platform="cli")
            assert maintain_entered.wait(3.0)
            t0 = time.monotonic()
            ctx.unload_callbacks[0]()
            elapsed = time.monotonic() - t0
    finally:
        state_rel.set()
        t_state.join(3.0)
        maintenance_scheduler._EMBEDDING_MAINTENANCE_SCHEDULER.stop_if_idle(timeout=1.0)
    assert maintain_lock_held == [False]
    assert elapsed < 0.45, f"unload blocked behind maintain() -> _STATE_LOCK: {elapsed:.3f}s"
    monkeypatch.setenv("LCM_EMBEDDINGS_ENABLED", "0")
    monkeypatch.delenv("LCM_EMBEDDING_PROVIDER", raising=False)
    monkeypatch.delenv("LCM_EMBEDDING_MODEL", raising=False)
    if (h / "lcm.db").exists():
        (h / "lcm.db").unlink()


def test_round13_failed_register_slot_assigned_before_raise_unloads_engine(unload_lab, tmp_path, monkeypatch):
    """If register_context_engine assigns manager._context_engine and then raises, register() still unloads the prototype."""
    import hermes_lcm
    from hermes_lcm import engine_registry

    h = tmp_path / "r13_slot_raise"
    h.mkdir()
    monkeypatch.setattr(sys.modules["hermes_cli.config"], "get_hermes_home", lambda: h)
    mgr = SimpleNamespace(_context_engine=None, home_path=h)

    def _assign_and_raise(eng):
        mgr._context_engine = eng
        raise RuntimeError("boom after slot assignment")

    bad_ctx = SimpleNamespace(
        _manager=mgr,
        _load_abandoned=False,
        register_context_engine=_assign_and_raise,
        register_skill=lambda *a, **k: None,
        register_system_prompt_section=lambda *a: None,
        register_hook=lambda *a, **k: None,
        register_tool=lambda **k: None,
        register_command=lambda *a, **k: None,
        on_unload=lambda _cb: None,
    )
    with engine_registry._LIVE_UNLOAD_GROUPS_LOCK:
        before = set(engine_registry._LIVE_UNLOAD_GROUPS)
    with pytest.raises(RuntimeError, match="boom after slot assignment"):
        hermes_lcm.register(bad_ctx)
    assert mgr._context_engine is not None
    assert mgr._context_engine._unloaded_from_plugin is True
    clone = mgr._context_engine.clone_for_agent()
    assert clone._unloaded_from_plugin is True
    assert clone._ephemeral_connections is True
    clone.on_session_start("r13-slot-s", platform="cli")
    clone.ingest([{"role": "user", "content": "EPHEMERAL_ROW"}])
    assert not clone._has_open_physical_connections()
    assert not mgr._context_engine._has_open_physical_connections()
    with engine_registry._LIVE_UNLOAD_GROUPS_LOCK:
        assert set(engine_registry._LIVE_UNLOAD_GROUPS) == before
    (h / "lcm.db").unlink()


def test_steady_state_hooks_never_resolve_home_paths_per_engine(unload_lab, monkeypatch):
    """Registry lookups compare already-resolved homes: disk resolves stay flat however many clones are live."""
    from hermes_lcm import engine_registry

    proto, ctx = unload_lab.register()
    history = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]
    clones = [proto.clone_for_agent() for _ in range(6)]
    for i, clone in enumerate(clones):
        clone.on_session_start(f"perf-s{i}", platform="cli", conversation_id=f"perf-c{i}")
    clones[0].ingest(history)
    scope = proto._hook_profile_scope

    def lookup(session_id, conversation_id=""):
        return engine_registry.resolve_active_lcm_engine(
            session_id, conversation_id,
            registry=proto._manager_registry, hermes_home=scope()[1],
            unloaded_hermes_home=scope.unloaded_home(), scope_fn=scope,
        )

    turn = dict(session_id="perf-s0", conversation_id="perf-c0", conversation_history=history, platform="cli")
    calls = {
        "hit": lambda: lookup("perf-s0", "perf-c0"),
        "miss": lambda: lookup("perf-absent"),
        "pre_llm_call": lambda: ctx.hooks["pre_llm_call"](user_message="next", **turn),
        "post_llm_call": lambda: ctx.hooks["post_llm_call"](**turn),
    }
    for call in calls.values():
        call()
    resolved: list[str] = []
    original = Path.resolve

    def resolve_spy(self, *args, **kwargs):
        # Engines that earlier tests left uncollected have homes of their own; count only this lab's.
        if str(self).startswith(str(unload_lab.tmp_path)):
            resolved.append(str(self))
        return original(self, *args, **kwargs)

    counts = {}
    with monkeypatch.context() as patch:
        patch.setattr(Path, "resolve", resolve_spy)
        for name, call in calls.items():
            resolved.clear()
            result = call()
            counts[name] = len(resolved)
            if name == "hit":
                assert result is clones[0]
            elif name == "miss":
                assert result is None
    assert counts["hit"] == counts["miss"] == 0, counts
    # What remains is ingest's own store and state.db path work, not the registry's.
    assert counts["pre_llm_call"] <= 2 and counts["post_llm_call"] <= 3, counts
    # The skipped resolves must not skip the live profile check.
    ctx._manager.home_path = unload_lab.tmp_path / "profiles" / "other"
    assert lookup("perf-s0", "perf-c0") is None
    ctx._manager.home_path = unload_lab.home
    assert lookup("perf-s0", "perf-c0") is clones[0]


@pytest.mark.parametrize(
    ("case", "checkpointed"),
    [
        ("same_db", ["store"]),
        ("relative_path", ["dag", "store"]),
        ("open_transaction", ["dag", "lifecycle_state", "store"]),
    ],
)
def test_release_checkpoints_shared_wal_once(unload_lab, monkeypatch, case, checkpointed):
    """The store closes last, so its one held checkpoint moves every helper's frames; otherwise each keeps its own."""
    from hermes_lcm import dag, lifecycle_state, store

    # A rollup worker checkpoints this WAL too. While it does, SQLite skips the checkpoints counted here as busy;
    # draining it instead would let its checkpoint hide a missing one.
    monkeypatch.setenv("LCM_TEMPORAL_ROLLUPS_ENABLED", "0")
    engine, ctx = unload_lab.register()
    clone = engine.clone_for_agent()
    clone.on_session_start("wal-s", platform="cli", conversation_id="wal-c")
    path = unload_lab.home / "lcm.db"
    calls: list[str] = []
    owned: dict[sqlite3.Connection, str] = {}  # background workers checkpoint connections of their own
    for module in (dag, lifecycle_state, store):
        def spy(conn, *args, _real=module.held_checkpoint, **kwargs):
            if conn in owned:
                calls.append(owned[conn])
            return _real(conn, *args, **kwargs)

        monkeypatch.setattr(module, "held_checkpoint", spy)
    # An outside connection keeps the WAL alive: SQLite's own checkpoint on last close cannot hide a missing one.
    with closing(sqlite3.connect(path)) as peer:
        clone.ingest([{"role": "user", "content": "WAL_ROW"}])
        clone._dag.add_node(dag.SummaryNode(session_id="wal-s", summary="WAL_NODE", source_ids=[1]))
        clone._lifecycle.record_debt("wal-c", kind="raw_backlog", size_estimate=7)
        assert peer.execute("SELECT count(*) FROM messages").fetchone() == (1,)
        if case == "relative_path":
            monkeypatch.chdir(unload_lab.home)
            clone._dag.db_path = Path("lcm.db")
        elif case == "open_transaction":
            clone._store._conn.execute("BEGIN")
        owned.update({
            clone._dag._conn: "dag", clone._lifecycle._conn: "lifecycle_state", clone._store._conn: "store",
        })
        ctx.unload_callbacks[0]()
        assert calls == checkpointed
        assert not clone._has_open_physical_connections()
        # Copy only the main file, from a child process: opening it here would drop SQLite's POSIX locks (#3534).
        copy = unload_lab.tmp_path / "main-file-only.db"
        subprocess.run(
            [sys.executable, "-c", "import shutil, sys; shutil.copyfile(*sys.argv[1:])", str(path), str(copy)],
            check=True,
        )
    with closing(sqlite3.connect(copy)) as conn:
        assert conn.execute("SELECT content FROM messages").fetchall() == [("WAL_ROW",)]
        assert conn.execute("SELECT summary FROM summary_nodes").fetchall() == [("WAL_NODE",)]
        assert conn.execute(
            "SELECT debt_size_estimate FROM lcm_lifecycle_state WHERE conversation_id = 'wal-c'"
        ).fetchall() == [(7,)]
        assert conn.execute("PRAGMA integrity_check").fetchone() == ("ok",)
    path.unlink()  # Windows refuses this while any handle is open.
