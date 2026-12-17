"""#2230: plugin unload releases SQLite handles and workers beneath stable logical engines."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import gc
import importlib.util
import json
import logging
from pathlib import Path
import sqlite3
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
    with pytest.raises(RuntimeError, match="unload"):
        prototype.clone_for_agent()
    with pytest.raises(RuntimeError, match="unload"):
        owned[1].on_session_start("late", hermes_home=str(unload_lab.home / "late"))
    assert not (unload_lab.home / "late" / "lcm.db").exists()

    # Unload the second registration too and verify file deletion succeeds on all OSes (including Windows).
    other_ctx.unload_callbacks[0]()
    db = unload_lab.home / "lcm.db"
    db.unlink()
    assert not db.exists()


def test_unload_refuses_clone_finishing_after_unload(unload_lab, monkeypatch):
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
        with pytest.raises(RuntimeError, match="unload"):
            clone_fut.result(timeout=5)
    assert unload_lab.connects == []


@pytest.mark.parametrize("stage", ["resolve", "embed"])
def test_semantic_provider_worker_refuses_to_start_during_unload(unload_lab, monkeypatch, stage):
    engine, _ = unload_lab.register()
    monkeypatch.setattr(engine._config, "embeddings_enabled", True)
    calls = []

    def embed(query):
        calls.append("embed")
        return [1.0]

    def resolve(*args, **kwargs):
        calls.append("resolve")
        return SimpleNamespace(provider_id="local", embed_query=embed)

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
    assert calls == ([] if stage == "resolve" else ["resolve"])
    assert response["degraded_to_fts"]
    assert "LCM is unloading" in response["degraded_reason"]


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
