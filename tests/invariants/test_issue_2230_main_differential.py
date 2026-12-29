"""Main-against-branch differential acceptance suite for #2230 plugin unload.

Always runs the branch-side invariants. Without a base, the comparison
is reported as skipped only after those checks finish.
When a comparison base tree is available (via ``LCMX_2230_BASE_TREE``,
``LCMX_2230_BASE_REF``, or ``main`` right before the unload came in with #2506),
runs every scenario identically against that ``main`` and asserts
that the branch stores every distinct row ``main`` stores, stores no row more
times than ``main`` does, and closes all SQLite handles cleanly on unload.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager, nullcontext
from copy import deepcopy
import gc
import importlib
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from types import ModuleType, SimpleNamespace
import weakref

import pytest

from tests.differential.paired import ROOT, _load
from tests.differential.trees import PrerequisiteUnavailable, materialize, resolve

# A newer main has the unload itself: the comparison would be with itself.
MAIN_BEFORE_UNLOAD = "990d3cb322ce9e54bd28d3f6d5f666dfba7d9e31"
_ROW_SQL = "SELECT session_id, conversation_id, role, content FROM messages ORDER BY store_id"


def _git_sha(ref: str) -> str | None:
    res = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "--verify", f"{ref}^{{commit}}"],
        capture_output=True, text=True,
    )
    return res.stdout.strip() if res.returncode == 0 else None


@pytest.fixture(scope="module")
def diff_trees(tmp_path_factory):
    """Return ``(branch_root, main_tree_or_None)`` and clean up loaded modules."""
    require_base = os.environ.get("LCMX_2230_REQUIRE_BASE") == "1"
    main_tree: Path | None = None
    env_tree = os.environ.get("LCMX_2230_BASE_TREE")
    env_ref = os.environ.get("LCMX_2230_BASE_REF")

    if env_tree:
        candidate = Path(env_tree)
        if not candidate.is_dir():
            pytest.fail(f"LCMX_2230_BASE_TREE={env_tree!r} is not a directory")
        main_tree = candidate
    elif env_ref is not None:
        if env_ref in ("", "none"):
            if require_base:
                pytest.fail("LCMX_2230_REQUIRE_BASE=1 but LCMX_2230_BASE_REF disables base comparison")
        else:
            try:
                sha = resolve(env_ref)
                main_tree = materialize(sha, tmp_path_factory.mktemp("diff2230-base"))
            except PrerequisiteUnavailable as exc:
                pytest.fail(f"LCMX_2230_BASE_REF={env_ref!r} unavailable: {exc}")
    else:
        if sha := _git_sha(MAIN_BEFORE_UNLOAD):
            main_tree = materialize(sha, tmp_path_factory.mktemp("diff2230-base"))
        elif require_base:
            pytest.fail(f"LCMX_2230_REQUIRE_BASE=1 but {MAIN_BEFORE_UNLOAD} is not in this clone")

    loaded_prefixes: list[str] = []
    yield ROOT, main_tree, loaded_prefixes
    for prefix in loaded_prefixes:
        for key in list(sys.modules):
            if key == prefix or key.startswith(prefix + "."):
                del sys.modules[key]


class _Env:
    """Isolated runtime harness wrapping either ``main`` or ``branch`` under one API."""

    def __init__(self, tree: Path, *, is_branch: bool, monkeypatch, loaded_prefixes: list[str], tag: str):
        self.tree = tree
        self.is_branch = is_branch
        self.monkeypatch = monkeypatch
        self.loaded_prefixes = loaded_prefixes
        self.tag = tag
        self._load_counter = 0
        self.packages = []
        self.tmpdir = tempfile.TemporaryDirectory(prefix=f"lcm2230-{tag}-")
        self.root = Path(self.tmpdir.name)
        self.home = self.root / "home"
        self.foreign_home = self.root / "foreign"
        self.state_db = self.home / "state.db"
        self.lcm_db = self.home / "lcm.db"
        self.engines: list = []
        self.clones: weakref.WeakSet = weakref.WeakSet()
        self.ctxs: list = []
        self._install_host(self.home)
        self.pkg = self.fresh_pkg()

    def _install_host(self, home: Path) -> None:
        host = ModuleType("hermes_cli")
        cfg = ModuleType("hermes_cli.config")
        cfg.get_hermes_home = lambda: home
        cfg.load_config = lambda: {}
        host.config = cfg
        self.monkeypatch.setitem(sys.modules, "hermes_cli", host)
        self.monkeypatch.setitem(sys.modules, "hermes_cli.config", cfg)
        self.monkeypatch.setenv("HERMES_HOME", str(self.root / "launching"))
        self.monkeypatch.setenv("LCM_ENABLE_SLASH_COMMAND", "1")
        self.monkeypatch.setenv("LCM_EMBEDDINGS_ENABLED", "0")

    def fresh_pkg(self):
        self._load_counter += 1
        name = f"_diff2230_{self.tag}_{self._load_counter}"
        self.loaded_prefixes.append(name)
        pkg = _load(self.tree, name)
        self.packages.append(pkg)
        return pkg

    def reimport(self):
        # _load evicts both the package and every dotted child, as Hermes does.
        old = self.pkg
        pkg = _load(self.tree, old.__name__)
        self.packages.append(pkg)
        assert pkg is not old and pkg.__name__ == old.__name__
        return pkg

    @contextmanager
    def draining(self, proto, ctx):
        if not self.is_branch:
            yield
            return
        self.monkeypatch.setenv("LCM_SHUTDOWN_COMPACTION_WAIT_S", "10")
        release = threading.Event()
        group = proto._unload_group
        assert group.start_worker(threading.Thread(target=release.wait, args=(15,), daemon=True))
        with ThreadPoolExecutor(max_workers=1) as pool:
            unload = pool.submit(self.unload, ctx)
            try:
                assert group.closing.wait(5) and not group.unloaded.is_set()
                yield
                assert not group.unloaded.is_set()
            finally:
                release.set()
                unload.result(timeout=5)
        assert group.unloaded.is_set()

    def register(self, *, pkg=None, manager=None, profile_scoped: bool = True, supports_unload: bool = True):
        pkg = pkg or self.pkg
        if manager is None:
            manager = SimpleNamespace(_context_engine=None, home_path=self.home if profile_scoped else None)
        else:
            manager._context_engine = None
            manager.home_path = self.home if profile_scoped else None
        ctx = SimpleNamespace(
            _manager=manager,
            _load_abandoned=False,
            context_engine_tool_handlers_receive_messages=True,
            hooks={}, tools={}, commands={},
        )
        registered: list = []

        def _track_engine(eng, *, is_clone: bool = False):
            if is_clone:
                self.clones.add(eng)
            elif not any(existing is eng for existing in self.engines):
                self.engines.append(eng)
            cls_clone = getattr(type(eng), "clone_for_agent", None)
            if callable(cls_clone) and "clone_for_agent" not in eng.__dict__:
                eng_ref = weakref.ref(eng)

                def _tracked_clone(*args, _cls_clone=cls_clone, _eng_ref=eng_ref, **kwargs):
                    target = _eng_ref()
                    if target is None:
                        raise RuntimeError("engine already collected")
                    clone = _cls_clone(target, *args, **kwargs)
                    _track_engine(clone, is_clone=True)
                    return clone

                _tracked_clone._diff2230_wrapped = True
                eng.clone_for_agent = _tracked_clone

        def take_slot(engine):
            registered.append(engine)
            _track_engine(engine)
            manager._context_engine = engine

        ctx.register_context_engine = take_slot
        ctx.register_skill = lambda *a, **k: None
        ctx.register_system_prompt_section = lambda *a: None
        ctx.register_hook = lambda n, h: ctx.hooks.update({n: h})
        ctx.register_tool = lambda **k: ctx.tools.update({k["name"]: k["handler"]})
        ctx.register_command = lambda n, h, **k: ctx.commands.update({n: h})
        if supports_unload:
            ctx.unload_callbacks = []
            ctx.on_unload = ctx.unload_callbacks.append
        pkg.register(ctx)
        self.ctxs.append(ctx)
        return registered[-1], ctx

    def unload(self, ctx) -> None:
        if not self.is_branch:
            return
        for cb in getattr(ctx, "unload_callbacks", ()):
            cb()
        ctx._manager._context_engine = None

    def set_draining(self, prototype, ctx) -> None:
        if not self.is_branch:
            return
        prototype._unload_group.closing.set()
        ctx._manager._context_engine = None

    def init_state_db(self, sessions=(), messages=()) -> None:
        self.home.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.state_db)) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, source TEXT, "
                "parent_session_id TEXT, started_at REAL, ended_at REAL, end_reason TEXT)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS messages (session_id TEXT, role TEXT, content TEXT, "
                "timestamp REAL, message_uid TEXT, tool_call_id TEXT, tool_calls TEXT)"
            )
            if sessions:
                db.executemany("INSERT OR REPLACE INTO sessions VALUES (?, ?, ?, ?, ?, ?)", sessions)
            if messages:
                db.executemany(
                    "INSERT INTO messages (session_id, role, content, timestamp, message_uid) VALUES (?, ?, ?, ?, ?)",
                    messages,
                )

    def bind(self, engine, session_id: str) -> None:
        engine.bind_session_state(SimpleNamespace(db_path=self.state_db), session_id)

    def rows(self, db_path: Path | None = None) -> list[tuple]:
        path = db_path or self.lcm_db
        if not path.exists():
            return []
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            return db.execute(_ROW_SQL).fetchall()

    def session_rows(self, session_id: str, db_path: Path | None = None) -> list[tuple]:
        return [r for r in self.rows(db_path) if r[0] == session_id]

    def open_fds_for(self, db_path: Path | None = None) -> list[str]:
        fd_dir = Path("/proc/self/fd")
        if not fd_dir.is_dir():
            return []
        target = os.path.realpath(db_path or self.lcm_db)
        hits: list[str] = []
        for entry in fd_dir.iterdir():
            try:
                resolved = os.path.realpath(os.readlink(entry))
            except OSError:
                continue
            if resolved == target or resolved.startswith(target + "-"):
                hits.append(resolved)
        return hits

    def close(self) -> None:
        import gc

        for ctx in reversed(self.ctxs):
            for cb in getattr(ctx, "unload_callbacks", ()):
                try:
                    cb()
                except Exception:
                    pass
        seen_ids: set[int] = set()
        for engine in [*list(self.clones), *reversed(self.engines)]:
            if id(engine) in seen_ids:
                continue
            seen_ids.add(id(engine))
            try:
                engine.shutdown()
            except Exception:
                pass
            drain = getattr(engine, "drain_rollup_maintenance", None)
            if callable(drain):
                try:
                    drain(timeout=2.0)
                except Exception:
                    pass
        for pkg in self.packages:
            db_mod = getattr(pkg, "db_bootstrap", None)
            join_fn = getattr(db_mod, "join_background_db_workers_for_paths", None)
            if callable(join_fn):
                try:
                    join_fn([self.lcm_db], 2.0)
                except Exception:
                    pass
            else:
                for fallback_name in (
                    "join_background_integrity_scans",
                    "join_background_stem_backfills",
                ):
                    fallback_fn = getattr(db_mod, fallback_name, None)
                    if callable(fallback_fn):
                        try:
                            fallback_fn(timeout=2.0)
                        except Exception:
                            pass
        if not self.is_branch:
            import atexit

            for pkg in self.packages:
                retrieval_mod = getattr(pkg, "retrieval_core", None)
                reset_pool = getattr(retrieval_mod, "_reset_vector_store_pool", None)
                if callable(reset_pool):
                    try:
                        reset_pool()
                    except Exception:
                        pass
                sched_mod = getattr(pkg, "maintenance_scheduler", None)
                if sched_mod is not None:
                    for sched_name in ("_ROLLUP_MAINTENANCE_SCHEDULER", "_EMBEDDING_MAINTENANCE_SCHEDULER"):
                        sched = getattr(sched_mod, sched_name, None)
                        quiesce_fn = getattr(sched, "quiesce", None)
                        if callable(quiesce_fn):
                            try:
                                quiesce_fn(2.0)
                            except Exception:
                                pass
                    for hook_name in ("_quiesce_embedding_maintenance", "_flush_pending_tails_at_exit"):
                        hook = getattr(sched_mod, hook_name, None)
                        if callable(hook):
                            try:
                                atexit.unregister(hook)
                            except Exception:
                                pass
        gc.collect()
        self.tmpdir.cleanup()


def _assert_main_parity(label: str, main_result, branch_result, *, exact: bool = False) -> None:
    if isinstance(main_result, dict) or isinstance(branch_result, dict):
        assert isinstance(main_result, dict) and isinstance(branch_result, dict), (
            f"[{label}] checkpoint shape mismatch: main={type(main_result)} branch={type(branch_result)}"
        )
        assert list(main_result) == list(branch_result), (
            f"[{label}] checkpoint keys differ: main={list(main_result)} branch={list(branch_result)}"
        )
        for stage in main_result:
            _assert_main_parity(f"{label}:{stage}", main_result[stage], branch_result[stage], exact=exact)
        return
    if exact:
        assert branch_result == main_result, (
            f"[{label}] exact ordered parity mismatch:\n  main  ={main_result}\n  branch={branch_result}"
        )
        return
    mc, bc = Counter(main_result), Counter(branch_result)
    missing = set(mc) - set(bc)
    assert not missing, f"[{label}] branch missing rows stored by main: {missing}"
    extra_dups = {k: (bc[k], mc[k]) for k in mc if bc[k] > mc[k]}
    assert not extra_dups, f"[{label}] branch duplicated rows beyond main: {extra_dups}"
    unseen_dups = {k: v for k, v in bc.items() if k not in mc and v > 1}
    assert not unseen_dups, f"[{label}] branch duplicated rows absent from main: {unseen_dups}"
    if branch_result and isinstance(branch_result[0], tuple) and len(branch_result[0]) == 4:
        m_content = Counter((r[2], r[3]) for r in main_result)
        b_content = Counter((r[2], r[3]) for r in branch_result)
        cross_session_dups = {
            k: (b_content[k], m_content[k])
            for k in b_content
            if b_content[k] > max(1, m_content[k])
        }
        assert not cross_session_dups, (
            f"[{label}] branch duplicated content across sessions beyond main: {cross_session_dups}"
        )


@pytest.mark.parametrize("baseline", [[], [("A", "A", "assistant", "prior")]])
def test_parity_allows_new_content_once_but_not_across_sessions(baseline):
    first = ("B", "B", "user", "new")
    duplicate = ("C", "C", "user", "new")
    _assert_main_parity("new", baseline, [*baseline, first])
    with pytest.raises(AssertionError, match="duplicated content across sessions"):
        _assert_main_parity("duplicate", baseline, [*baseline, first, duplicate])


def _open_engine_connections(env: _Env) -> list[str]:
    opened: list[str] = []
    seen_ids: set[int] = set()
    for engine in [*env.engines, *list(env.clones)]:
        if id(engine) in seen_ids:
            continue
        seen_ids.add(id(engine))
        for attr in ("_store", "_dag", "_lifecycle", "_assertions", "_entities", "_query_views"):
            helper = engine.__dict__.get(attr)
            if helper is not None and getattr(helper, "_conn", None) is not None:
                opened.append(f"{type(engine).__name__}.{attr}")
    return opened


def _fds_left_after(env: _Env, seconds: float = 3) -> list[str]:
    # A rollup worker can outlive a short unload budget and close its private DAG in finally.
    deadline = time.monotonic() + seconds
    while (handles := env.open_fds_for()) and time.monotonic() < deadline:
        time.sleep(0.01)
    return handles


def _assert_handles_closed_and_no_recreate(env: _Env, late_call) -> None:
    if not env.is_branch:
        return
    assert _fds_left_after(env) == []
    assert _open_engine_connections(env) == []
    if env.lcm_db.exists():
        env.lcm_db.unlink()
    late_call()
    assert not env.lcm_db.exists()


def _run_differential(diff_trees, monkeypatch, label: str, fn, *, exact: bool = False):
    branch_root, main_tree, prefixes = diff_trees
    with monkeypatch.context() as branch_patch:
        b_env = _Env(branch_root, is_branch=True, monkeypatch=branch_patch, loaded_prefixes=prefixes, tag="branch")
        try:
            b_rows = fn(b_env)
        finally:
            b_env.close()
    if main_tree is None:
        pytest.skip("Branch assertions ran; no main comparison tree (set LCMX_2230_BASE_REF or LCMX_2230_BASE_TREE)")
    with monkeypatch.context() as main_patch:
        m_env = _Env(main_tree, is_branch=False, monkeypatch=main_patch, loaded_prefixes=prefixes, tag="main")
        try:
            m_rows = fn(m_env)
        finally:
            m_env.close()
    _assert_main_parity(label, m_rows, b_rows, exact=exact)
    return m_rows, b_rows


def _msg(role: str, content: str, ts: float | None = None, **extra) -> dict:
    row = {"role": role, "content": content, **extra}
    if ts is not None:
        row["timestamp"] = ts
    return row


# ---------------------------------------------------------------------------
# Round 8 Blocking Items 1-7 & Not-blocking #2, #3
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("reload_mode", ["gap", "same-module", "fresh-import"])
def test_item1_transient_readonly_pending_tail_not_dropped(diff_trees, monkeypatch, reload_mode):
    def scenario(env: _Env):
        proto, ctx = env.register()
        e = proto.clone_for_agent()
        e.on_session_start("s1", platform="cli")
        q0 = _msg("user", "item1 q0", 1.0)
        a0 = _msg("assistant", "item1 a0", 2.0)
        e.ingest([deepcopy(q0)])

        engine_mod = importlib.import_module(env.pkg.__name__ + ".engine")
        scheduler_mod = importlib.import_module(env.pkg.__name__ + ".maintenance_scheduler")
        if hasattr(scheduler_mod, "_SESSION_END_SHUTDOWN_TIMEOUT_MS"):
            env.monkeypatch.setattr(scheduler_mod, "_SESSION_END_SHUTDOWN_TIMEOUT_MS", 50)

        with closing(sqlite3.connect(env.lcm_db, isolation_level=None)) as writer:
            writer.execute("BEGIN IMMEDIATE")
            try:
                e.on_session_end("s1", [deepcopy(q0), deepcopy(a0)])
            finally:
                writer.rollback()

        if env.is_branch:
            ro_active = threading.Event()
            ro_active.set()
            seen_ro = threading.Event()
            orig_append = e._append_ingest_batch

            def fail_ro(batch):
                if ro_active.is_set():
                    seen_ro.set()
                    raise sqlite3.OperationalError("attempt to write a readonly database")
                return orig_append(batch)

            env.monkeypatch.setattr(e, "_append_ingest_batch", fail_ro)
            env.monkeypatch.setenv("LCM_SHUTDOWN_COMPACTION_WAIT_S", "0.05")
            try:
                env.unload(ctx)
                assert seen_ro.wait(5)
                assert e._pending_session_tails
            finally:
                ro_active.clear()
            assert _open_engine_connections(env) == []
            assert e._connections_released
            assert _fds_left_after(env) == []
        elif reload_mode == "fresh-import":
            # In baseline main, simulate process shutdown flushing pending tails before fresh import.
            e.on_session_end("s1", [deepcopy(q0), deepcopy(a0)])

        cur_ctx = ctx
        if reload_mode == "same-module" and env.is_branch:
            _, cur_ctx = env.register(manager=ctx._manager)
        elif reload_mode == "fresh-import":
            _, cur_ctx = env.register(pkg=env.fresh_pkg(), manager=ctx._manager)

        q1 = _msg("user", "item1 q1", 3.0)
        a1 = _msg("assistant", "item1 a1", 4.0)
        if not env.is_branch and e._pending_session_tails:
            e.on_session_end("s1", [deepcopy(q0), deepcopy(a0)])
        cur_ctx.hooks["post_llm_call"](
            session_id="s1", platform="cli", conversation_history=[q0, a0, q1, a1], context_compressor=e,
        )
        e.on_session_end("s1", [q0, a0, q1, a1])
        out = env.rows()
        _ = engine_mod
        env.unload(cur_ctx)
        _assert_handles_closed_and_no_recreate(env, lambda: e.on_session_end("s1", [q0, a0, q1, a1]))
        if env.is_branch:
            assert len(out) == 4
        return out

    _run_differential(diff_trees, monkeypatch, f"item1-{reload_mode}", scenario)


@pytest.mark.parametrize("window", ["gap", "draining"])
@pytest.mark.parametrize("past_gate", [False, True])
def test_item2_undo_to_oldest_turn_without_state_db_row(diff_trees, monkeypatch, window, past_gate):
    def scenario(env: _Env):
        proto, ctx = env.register()
        e = proto.clone_for_agent()
        e.on_session_start("undo-s", platform="cli")
        prefix = []
        pair_count = 15 if past_gate else 2
        for i in range(pair_count):
            prefix.append(_msg("user", f"old-q-{i}", float(2 * i + 1)))
            prefix.append(_msg("assistant", f"old-a-{i}", float(2 * i + 2)))
        e.ingest(deepcopy(prefix))
        env.init_state_db([("undo-s", "cli", None, 1.0, None, None)])

        if window == "gap":
            env.unload(ctx)
        else:
            env.set_draining(proto, ctx)

        u1 = [_msg("user", "rewound q1", 100.0)]
        e.should_compress_preflight(deepcopy(u1))
        after_pre1 = env.rows()
        assert len(after_pre1) == len(prefix) + 1

        t1 = u1 + [_msg("assistant", "rewound a1", 101.0)]
        e.on_turn_complete(deepcopy(t1), interrupted=True)
        after_int1 = env.rows()
        assert len(after_int1) == len(prefix) + 2

        u2 = t1 + [_msg("user", "rewound q2", 102.0)]
        e.should_compress_preflight(deepcopy(u2))
        after_pre2 = env.rows()
        assert len(after_pre2) == len(prefix) + 3

        t2 = u2 + [_msg("assistant", "rewound a2", 103.0)]
        e.on_session_end("undo-s", deepcopy(t2))
        final_rows = env.rows()
        assert len(final_rows) == len(prefix) + 4
        if window == "draining":
            env.unload(ctx)
        _assert_handles_closed_and_no_recreate(env, lambda: e.should_compress_preflight(deepcopy(t2)))
        return {
            "after_pre1": after_pre1,
            "after_int1": after_int1,
            "after_pre2": after_pre2,
            "final": final_rows,
        }

    _run_differential(diff_trees, monkeypatch, f"item2-{window}-gate{past_gate}", scenario)


@pytest.mark.parametrize("reload_after_switch", [False, True])
def test_item3_switch_away_and_back_leaves_no_stale_nomination(diff_trees, monkeypatch, reload_after_switch):
    def scenario(env: _Env):
        proto, ctx = env.register()
        e = proto.clone_for_agent()
        e.on_session_start("A", platform="cli")
        history = [_msg("user", f"seed-q-{i}", float(2 * i + 1)) if j == 0
                   else _msg("assistant", f"seed-a-{i}", float(2 * i + 2))
                   for i in range(15) for j in (0, 1)]
        e.ingest(deepcopy(history))
        env.init_state_db([("A", "cli", None, 1.0, None, None), ("Z", "cli", None, 2.0, None, None)])

        e.on_session_reset()
        env.bind(e, "Z")  # Refused on main because A is non-empty and unfinalized.
        # /resume A skips bind_session_state on Hermes.

        env.unload(ctx)
        cur_ctx = ctx
        if reload_after_switch and env.is_branch:
            _, cur_ctx = env.register(manager=ctx._manager)

        u1 = history + [_msg("user", "after switch back q1", 100.0)]
        e.should_compress_preflight(deepcopy(u1))
        t1 = u1 + [_msg("assistant", "interrupted a1", 101.0)]
        e.on_turn_complete(deepcopy(t1), interrupted=True)
        r1 = env.rows()
        assert len(r1) == len(history) + 1

        u2 = t1 + [_msg("user", "after switch back q2", 102.0)]
        e.should_compress_preflight(deepcopy(u2))
        t2 = u2 + [_msg("assistant", "interrupted a2", 103.0)]
        e.on_turn_complete(deepcopy(t2), interrupted=True)
        r2 = env.rows()
        assert len(r2) == len(history) + 3

        e.on_session_end("A", deepcopy(t2))
        r3 = env.rows()
        if reload_after_switch:
            env.unload(cur_ctx)
        _assert_handles_closed_and_no_recreate(env, lambda: e.on_session_end("A", deepcopy(t2)))
        return {"r1": r1, "r2": r2, "r3": r3}

    _run_differential(diff_trees, monkeypatch, f"item3-reload{reload_after_switch}", scenario)


@pytest.mark.parametrize("case", ["child", "preexisting", "no-reset"])
def test_item4_gap_cli_reset_variants_match_main(diff_trees, monkeypatch, case):
    def scenario(env: _Env):
        proto, ctx = env.register()
        e = proto.clone_for_agent()
        e.on_session_start("empty", platform="cli")
        parent = "parent" if case == "child" else None
        sessions = [("empty", "cli", None, 1.0, None, None)]
        if case == "preexisting":
            sessions.append(("fresh", "cli", parent, 0.5, None, None))
        env.init_state_db(sessions)
        env.unload(ctx)
        if case != "no-reset":
            e.on_session_reset()
        env.bind(e, "fresh")
        if case != "preexisting":
            env.init_state_db(sessions + [("fresh", "cli", parent, time.time(), None, None)])

        v1 = [_msg("user", "gap q1", 10.0), _msg("assistant", "gap a1", 11.0)]
        e.should_compress_preflight(deepcopy(v1[:1]))
        e.on_turn_complete(deepcopy(v1), interrupted=True)
        r_gap = env.rows()

        cur_ctx = ctx
        if env.is_branch:
            _, cur_ctx = env.register(manager=ctx._manager)
        v2 = v1 + [_msg("user", "hook q2", 12.0), _msg("assistant", "hook a2", 13.0)]
        cur_ctx.hooks["post_llm_call"](session_id="fresh", platform="cli", conversation_history=deepcopy(v2), context_compressor=e)
        e.on_session_end("fresh", deepcopy(v2))
        r_end = env.rows()
        env.unload(cur_ctx)
        _assert_handles_closed_and_no_recreate(env, lambda: e.on_session_end("fresh", deepcopy(v2)))
        return {"gap": r_gap, "end": r_end}

    _run_differential(diff_trees, monkeypatch, f"item4-{case}", scenario)


@pytest.mark.parametrize("op", ["preflight", "compress", "interrupted", "session-end"])
@pytest.mark.parametrize("reloaded", [False, True])
def test_item5a_mixed_lane_matches_main(diff_trees, monkeypatch, op, reloaded):
    def scenario(env: _Env):
        proto, ctx = env.register()
        e = proto.clone_for_agent()
        e.on_session_start("S", platform="cli")
        h = [_msg("user", "q0", 1.0), _msg("assistant", "a0", 2.0)]
        e.ingest(deepcopy(h))
        env.unload(ctx)
        with closing(sqlite3.connect(env.lcm_db)) as db, db:
            db.execute(
                "INSERT INTO messages (session_id, conversation_id, role, content, token_estimate, timestamp) "
                "SELECT session_id, 'foreign', role, 'foreign row', token_estimate, timestamp "
                "FROM messages ORDER BY store_id LIMIT 1"
            )
        cur_ctx = ctx
        if reloaded and env.is_branch:
            _, cur_ctx = env.register(manager=ctx._manager)
        cur = h + [_msg("user", "q1", 3.0)]
        if op == "preflight":
            e.should_compress_preflight(deepcopy(cur))
        elif op == "compress":
            e.compress(deepcopy(cur), force=True)
        elif op == "interrupted":
            cur.append(_msg("assistant", "a1", 4.0))
            e.on_turn_complete(deepcopy(cur), interrupted=True)
        else:
            cur.append(_msg("assistant", "a1", 4.0))
            e.on_session_end("S", deepcopy(cur))
        out = env.rows()
        if reloaded:
            env.unload(cur_ctx)
        _assert_handles_closed_and_no_recreate(env, lambda: e.should_compress_preflight(deepcopy(cur)))
        return out

    _run_differential(diff_trees, monkeypatch, f"item5a-{op}-reload{reloaded}", scenario)


@pytest.mark.parametrize("history", ["debt", "frontier", "maintenance"])
def test_item5b_empty_reset_lifecycle_history_matches_main(diff_trees, monkeypatch, history):
    sql = {
        "debt": "debt_kind='review-repro', debt_size_estimate=1",
        "frontier": "last_finalized_frontier_store_id=7",
        "maintenance": "last_maintenance_attempt_at=7.0",
    }[history]

    def scenario(env: _Env):
        proto, ctx = env.register()
        e = proto.clone_for_agent()
        e.on_session_start("A", platform="cli")
        with closing(sqlite3.connect(env.lcm_db)) as db, db:
            db.execute(f"UPDATE lcm_lifecycle_state SET {sql} WHERE conversation_id='A'")
        env.unload(ctx)
        e.on_session_reset()
        env.bind(e, "B")
        env.init_state_db([("B", "cli", None, time.time(), None, None)])
        q = [_msg("user", "first turn", 2.0)]
        e.should_compress_preflight(deepcopy(q))
        out = env.rows()
        _assert_handles_closed_and_no_recreate(env, lambda: e.should_compress_preflight(deepcopy(q)))
        if env.is_branch:
            expected_sid = "B" if history == "debt" else "A"
            assert out == [(expected_sid, expected_sid, "user", "first turn")]
        return out

    _run_differential(diff_trees, monkeypatch, f"item5b-{history}", scenario)


@pytest.mark.parametrize("source", ["cli", "desktop"])
@pytest.mark.parametrize("used_a", [False, True])
@pytest.mark.parametrize("reload_mode", ["fresh-import", "same-name", "old-hook-gap"])
def test_item6_tui_desktop_branch_during_unload_stores_after_fresh_import(diff_trees, monkeypatch, source, used_a, reload_mode):
    def scenario(env: _Env):
        proto1, ctx1 = env.register()
        seed = [_msg("user", "seed q0", 1.0), _msg("assistant", "seed a0", 2.0)]
        e_a = proto1.clone_for_agent()
        e_a.on_session_start("A", platform=source)
        if used_a:
            e_a.ingest(deepcopy(seed))
        env.unload(ctx1)
        env.init_state_db([
            ("A", source, None, 1.0, None, None),
            ("B", source, "A", 3.0, None, None),
        ])
        ctx2 = ctx1
        if reload_mode != "old-hook-gap":
            pkg = env.reimport() if reload_mode == "same-name" else env.fresh_pkg()
            _, ctx2 = env.register(pkg=pkg, manager=ctx1._manager)
        if used_a:
            e_a.should_compress_preflight(deepcopy(seed))
        view = deepcopy(seed)
        stages: dict[str, list[tuple]] = {}
        for idx in (1, 2, 3):
            u = _msg("user", f"branch q{idx}", float(2 * idx + 1))
            a = _msg("assistant", f"branch a{idx}", float(2 * idx + 2))
            view.extend([u, a])
            with closing(sqlite3.connect(env.state_db)) as db, db:
                db.execute(
                    "INSERT INTO messages (session_id, role, content, timestamp, message_uid) VALUES ('B', 'assistant', ?, ?, NULL)",
                    (a["content"], a["timestamp"]),
                )
            ctx2.hooks["post_llm_call"](session_id="B", platform=source, conversation_history=deepcopy(view))
            b_now = env.session_rows("B")
            assert len(b_now) == (0 if reload_mode == "old-hook-gap" else 2 + 2 * idx)
            stages[f"turn{idx}"] = b_now
        all_rows = env.rows()
        env.unload(ctx2)
        _assert_handles_closed_and_no_recreate(
            env,
            lambda: ctx2.hooks["post_llm_call"](session_id="B", platform=source, conversation_history=deepcopy(view)),
        )
        return {**stages, "final": all_rows}

    _run_differential(diff_trees, monkeypatch, f"item6-{source}-used{used_a}-{reload_mode}", scenario, exact=True)


@pytest.mark.parametrize("timing", ["gap", "draining", "same-module-before", "same-module-after",
                                    "fresh-import-before", "fresh-import-after"])
@pytest.mark.parametrize("pass_compressor", [True, False])
def test_item7_cli_branch_around_reload_no_extra_duplication(diff_trees, monkeypatch, timing, pass_compressor):
    def scenario(env: _Env):
        proto1, ctx1 = env.register()
        e = proto1.clone_for_agent()
        e.on_session_start("A", platform="cli")
        seed = [
            _msg("user", "A q0", 1.0), _msg("assistant", "A a0", 2.0),
            _msg("user", "A q1", 3.0), _msg("assistant", "A a1", 4.0),
        ]
        e.ingest(deepcopy(seed))
        env.init_state_db([
            ("A", "cli", None, 1.0, 4.5, "branched"),
            ("R", "cli", "A", 4.5, None, None),
        ])
        cur_ctx = ctx1
        if timing == "draining":
            env.set_draining(proto1, ctx1)
        elif timing in ("gap", "same-module-after", "fresh-import-after"):
            env.unload(ctx1)
            if timing == "same-module-after" and env.is_branch:
                _, cur_ctx = env.register(manager=ctx1._manager)
            elif timing == "fresh-import-after":
                _, cur_ctx = env.register(pkg=env.fresh_pkg(), manager=ctx1._manager)
        elif timing in ("same-module-before", "fresh-import-before"):
            e.on_session_reset()
            env.bind(e, "R")
            env.unload(ctx1)
            if timing == "same-module-before" and env.is_branch:
                _, cur_ctx = env.register(manager=ctx1._manager)
            elif timing == "fresh-import-before":
                _, cur_ctx = env.register(pkg=env.fresh_pkg(), manager=ctx1._manager)
        if not timing.endswith("-before"):
            e.on_session_reset()
            env.bind(e, "R")

        u2 = deepcopy(seed) + [_msg("user", "R q2", 5.0)]
        e.should_compress_preflight(deepcopy(u2))
        s1 = env.rows()
        t2 = u2 + [_msg("assistant", "R a2", 6.0)]
        with closing(sqlite3.connect(env.state_db)) as db, db:
            db.execute(
                "INSERT INTO messages (session_id, role, content, timestamp, message_uid) VALUES ('R', 'assistant', ?, ?, NULL)",
                (t2[-1]["content"], t2[-1]["timestamp"]),
            )
        extra = {"context_compressor": e} if pass_compressor else {}
        cur_ctx.hooks["post_llm_call"](session_id="R", platform="cli", conversation_history=deepcopy(t2), **extra)
        s2 = env.rows()
        e.on_session_end("R", deepcopy(t2))
        s3 = env.rows()
        env.unload(cur_ctx)
        _assert_handles_closed_and_no_recreate(env, lambda: e.on_session_end("R", deepcopy(t2)))
        return {"s1": s1, "s2": s2, "s3": s3}

    _run_differential(diff_trees, monkeypatch, f"item7-{timing}-comp{pass_compressor}", scenario)


def test_not_blocking_2_new_x_resume_a_reload_mid_turn(diff_trees, monkeypatch):
    def scenario(env: _Env):
        proto, ctx = env.register()
        e = proto.clone_for_agent()
        e.on_session_start("A", platform="cli")
        h = [_msg("user", "q0", 1.0), _msg("assistant", "a0", 2.0)]
        e.ingest(deepcopy(h))
        e.on_session_reset()
        env.bind(e, "X")
        # /resume A skips bind_session_state on Hermes.
        u1 = h + [_msg("user", "q1", 3.0)]
        e.should_compress_preflight(deepcopy(u1))
        env.unload(ctx)
        cur_ctx = ctx
        if env.is_branch:
            _, cur_ctx = env.register(manager=ctx._manager)
        t1 = u1 + [_msg("assistant", "a1", 4.0)]
        cur_ctx.hooks["post_llm_call"](
            session_id="A", platform="cli", conversation_history=deepcopy(t1), context_compressor=e,
        )
        mid = env.rows()
        e.on_session_end("A", deepcopy(t1))
        end = env.rows()
        env.unload(cur_ctx)
        _assert_handles_closed_and_no_recreate(env, lambda: e.on_session_end("A", deepcopy(t1)))
        return {"mid": mid, "end": end}

    _run_differential(diff_trees, monkeypatch, "nb2-new-x-resume-a-midturn", scenario)


def test_not_blocking_3_turn_completed_inside_unload_drain(diff_trees, monkeypatch):
    def scenario(env: _Env):
        proto, ctx = env.register()
        e = proto.clone_for_agent()
        e.on_session_start("A", platform="cli")
        h = [_msg("user", "q0", 1.0), _msg("assistant", "a0", 2.0)]
        e.ingest(deepcopy(h))
        env.set_draining(proto, ctx)
        t1 = h + [_msg("user", "q1", 3.0), _msg("assistant", "a1", 4.0)]
        ctx.hooks["post_llm_call"](
            session_id="A", platform="cli", conversation_history=deepcopy(t1), context_compressor=e,
        )
        mid = env.rows()
        assert len(mid) == 4
        e.on_session_end("A", deepcopy(t1))
        end = env.rows()
        env.unload(ctx)
        _assert_handles_closed_and_no_recreate(env, lambda: e.on_session_end("A", deepcopy(t1)))
        return {"mid": mid, "end": end}

    _run_differential(diff_trees, monkeypatch, "nb3-turn-in-drain", scenario)


# ---------------------------------------------------------------------------
# Core Lifecycle Sequences from test_issue_2152_lazy_storage & test_issue_2230_reload_gaps
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("timing", ["gap", "draining", "ready", "second-gap"])
def test_diff_empty_and_nonempty_cli_new_sequences(diff_trees, monkeypatch, timing):
    def scenario(env: _Env):
        proto, old = env.register()
        e = proto.clone_for_agent()
        e.on_session_start("orig", platform="cli")
        seed = [_msg("user", "orig q", 1.0), _msg("assistant", "orig a", 2.0)]
        e.ingest(deepcopy(seed))
        env.init_state_db([("orig", "cli", None, 1.0, 2.5, "new_session"), ("fresh", "cli", None, 3.0, None, None)])
        if timing == "second-gap":
            env.unload(old)
            proto, old = env.register(manager=old._manager)
            e.should_compress_preflight(deepcopy(seed))
        if timing == "draining":
            env.set_draining(proto, old)
        else:
            env.unload(old)
        cur_ctx = old
        if timing == "ready" and env.is_branch:
            _, cur_ctx = env.register(manager=old._manager)

        e.on_session_end("orig", deepcopy(seed))
        e.on_session_reset()
        env.bind(e, "fresh")
        first = [_msg("user", "fresh q1", 10.0), _msg("assistant", "fresh a1", 11.0)]
        e.should_compress_preflight(deepcopy(first[:1]))
        e.on_turn_complete(deepcopy(first), interrupted=True)
        s1 = env.rows()
        if timing in ("gap", "draining", "second-gap") and env.is_branch:
            env.unload(cur_ctx)
            _, cur_ctx = env.register(manager=old._manager)
        second = first + [_msg("user", "fresh q2", 12.0), _msg("assistant", "fresh a2", 13.0)]
        cur_ctx.hooks["post_llm_call"](
            session_id="fresh", platform="cli", conversation_history=deepcopy(second), context_compressor=e,
        )
        e.on_session_end("fresh", deepcopy(second))
        s2 = env.rows()
        env.unload(cur_ctx)
        _assert_handles_closed_and_no_recreate(env, lambda: e.on_session_end("fresh", deepcopy(second)))
        return {"s1": s1, "s2": s2}

    _run_differential(diff_trees, monkeypatch, f"cli-new-{timing}", scenario)


@pytest.mark.parametrize("shape", ["retry", "orphan-prune", "unchanged"])
@pytest.mark.parametrize("op", ["preflight", "compress"])
def test_diff_repaired_view_across_unload(diff_trees, monkeypatch, shape, op):
    def scenario(env: _Env):
        proto, old = env.register()
        e = proto.clone_for_agent()
        e.on_session_start("rep", platform="cli")
        warm = [_msg("user", "warm q", 1.0), _msg("assistant", "warm a", 2.0)]
        stopped = [
            _msg("user", "stopped req", 3.0),
            _msg("assistant", "", 4.0, tool_calls=[{
                "id": "call-1", "type": "function",
                "function": {"name": "read_file", "arguments": '{"path":"a.txt"}'},
            }]),
        ]
        if shape in ("retry", "unchanged"):
            stopped += [_msg("tool", "ok", 5.0, tool_call_id="call-1"), _msg("assistant", "Interrupted.", 6.0)]
        hist = warm + stopped
        e.ingest(deepcopy(warm))
        e.on_turn_complete(deepcopy(hist), interrupted=True)
        env.unload(old)

        nxt = _msg("user", "stopped req" if shape == "retry" else "next req", 7.0)
        ans = _msg("assistant", "next ans", 8.0)
        if shape == "orphan-prune":
            merged = deepcopy(stopped[0])
            merged["content"] += "\n\n" + nxt["content"]
            merged["_merged_turn_prefix"] = stopped[0]["content"] + "\n\n"
            cur = warm + [merged]
        elif shape == "retry":
            cur = warm + [nxt]
        else:
            cur = hist + [nxt]
        if op == "preflight":
            e.should_compress_preflight(deepcopy(cur))
        else:
            e.compress(deepcopy(cur), force=True)
        s1 = env.rows()
        cur += [ans]
        e.on_turn_complete(deepcopy(cur), interrupted=True)
        s2 = env.rows()
        e.on_session_end("rep", deepcopy(cur))
        s3 = env.rows()
        _assert_handles_closed_and_no_recreate(env, lambda: e.on_session_end("rep", deepcopy(cur)))
        return {"s1": s1, "s2": s2, "s3": s3}

    _run_differential(diff_trees, monkeypatch, f"repaired-{shape}-{op}", scenario)


def test_diff_two_clones_and_rollover_finalized_lanes(diff_trees, monkeypatch):
    def scenario(env: _Env):
        proto, old = env.register()
        c0, c1, finisher = proto.clone_for_agent(), proto.clone_for_agent(), proto.clone_for_agent()
        c0.on_session_start("lane-0", platform="cli", conversation_id="conv-0")
        c1.on_session_start("lane-1", platform="cli", conversation_id="conv-1")
        finisher.on_session_start("lane-1-cur", platform="cli", conversation_id="conv-1")
        v0 = [_msg("user", "c0 q0", 1.0), _msg("assistant", "c0 a0", 2.0)]
        v1 = [_msg("user", "c1 q0", 3.0), _msg("assistant", "c1 a0", 4.0)]
        c0.ingest(deepcopy(v0))
        c1.ingest(deepcopy(v1))
        c1.on_session_end("lane-1", deepcopy(v1))
        finisher.ingest([_msg("user", "cur q0", 5.0)])
        env.unload(old)

        cur_ctx = old
        if env.is_branch:
            _, cur_ctx = env.register(manager=old._manager)
        v0_next = v0 + [_msg("user", "c0 q1", 6.0), _msg("assistant", "c0 a1", 7.0)]
        v1_stale = v1 + [_msg("assistant", "stale reply", 8.0)]
        cur_ctx.hooks["post_llm_call"](
            session_id="lane-0", conversation_id="conv-0", platform="cli", conversation_history=deepcopy(v0_next),
        )
        cur_ctx.hooks["post_llm_call"](
            session_id="lane-1", conversation_id="conv-1", platform="cli", conversation_history=deepcopy(v1_stale),
        )
        assert cur_ctx._manager._context_engine._lifecycle.get_by_conversation("conv-1").current_session_id == "lane-1-cur"
        out = env.rows()
        env.unload(cur_ctx)
        _assert_handles_closed_and_no_recreate(env, lambda: c0.on_session_end("lane-0", deepcopy(v0_next)))
        return out

    _run_differential(diff_trees, monkeypatch, "two-clones-rollover", scenario)


def test_diff_retained_compression_and_tool_call_across_reload(diff_trees, monkeypatch):
    def scenario(env: _Env):
        tokens_mod = importlib.import_module(env.pkg.__name__ + ".tokens")
        esc_mod = importlib.import_module(env.pkg.__name__ + ".escalation")
        env.monkeypatch.setenv("LCM_FRESH_TAIL_COUNT", "2")
        env.monkeypatch.setenv("LCM_LEAF_CHUNK_TOKENS", "16")
        env.monkeypatch.setattr(tokens_mod, "_get_encoder", lambda: None)
        env.monkeypatch.setattr(esc_mod, "_call_llm_for_summary", lambda *a, **k: "Earlier turns retained.")

        proto, old = env.register()
        e = proto.clone_for_agent()
        e.on_session_start("comp-s", platform="cli", context_length=200_000)
        hist = [
            _msg(role, f"handoff {label} {word} " * 40, float(idx + 1))
            for idx, (label, (role, word)) in enumerate(
                (lbl, pair) for lbl in ("one", "two") for pair in (("user", "question"), ("assistant", "answer"))
            )
        ]
        e.ingest(deepcopy(hist[:2]))
        env.unload(old)
        cur_ctx = old
        if env.is_branch:
            _, cur_ctx = env.register(manager=old._manager)
        e.should_compress_preflight(deepcopy(hist))
        s1 = env.rows()
        out_msgs = e.compress(deepcopy(hist), current_tokens=e.threshold_tokens + 1, force=True)
        assert len(out_msgs) < len(hist)
        tool_resp = e.handle_tool_call(
            "lcm_grep", {"query": "handoff", "mode": "full_text", "session_scope": "current"}, messages=out_msgs,
        )
        assert '"results"' in tool_resp
        s2 = env.rows()
        env.unload(cur_ctx)
        _assert_handles_closed_and_no_recreate(env, lambda: e.should_compress_preflight(deepcopy(hist)))
        return {"s1": s1, "s2": s2}

    _run_differential(diff_trees, monkeypatch, "retained-compress-and-tools", scenario)


def test_diff_foreign_home_profile_isolation(diff_trees, monkeypatch):
    def scenario(env: _Env):
        proto, old = env.register()
        local, foreign = proto.clone_for_agent(), proto.clone_for_agent()
        local.on_session_start("local-sid", platform="cli", conversation_id="local-lane")
        foreign.on_session_start(
            "foreign-sid", platform="cli", conversation_id="foreign-lane", hermes_home=str(env.foreign_home),
        )
        lv = [_msg("user", "local q0", 1.0), _msg("assistant", "local a0", 2.0)]
        fv = [_msg("user", "foreign q0", 3.0), _msg("assistant", "foreign a0", 4.0)]
        local.ingest(deepcopy(lv))
        foreign.ingest(deepcopy(fv))
        env.unload(old)
        cur_ctx = old
        if env.is_branch:
            _, cur_ctx = env.register(manager=old._manager)
        lv2 = lv + [_msg("user", "local q1", 5.0), _msg("assistant", "local a1", 6.0)]
        fv2 = fv + [_msg("user", "foreign q1", 7.0), _msg("assistant", "foreign a1", 8.0)]
        cur_ctx.hooks["post_llm_call"](
            session_id="local-sid", conversation_id="local-lane", platform="cli", conversation_history=deepcopy(lv2),
        )
        foreign.on_session_end("foreign-sid", deepcopy(fv2))
        local_rows = env.rows(env.lcm_db)
        foreign_rows = env.rows(env.foreign_home / "lcm.db")
        assert [(r[2], r[3]) for r in foreign_rows] == [(m["role"], m["content"]) for m in fv2]
        env.unload(cur_ctx)
        _assert_handles_closed_and_no_recreate(env, lambda: foreign.on_session_end("foreign-sid", deepcopy(fv2)))
        return {"local": local_rows, "foreign": foreign_rows}

    _run_differential(diff_trees, monkeypatch, "foreign-home-isolation", scenario)


# ---------------------------------------------------------------------------
# Round 10 Blocking Items 1-5 (review #pullrequestreview-6372122640)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("flush_via", ["exit", "shutdown", "sibling-end", "same-end"])
def test_r10_item1_busy_unloaded_session_end_flushes_at_exit_or_later(diff_trees, monkeypatch, flush_via):
    def scenario(env: _Env):
        proto, ctx = env.register()
        e = proto.clone_for_agent()
        e.on_session_start("s1", platform="cli")
        q0, a0 = _msg("user", "busy q0", 1.0), _msg("assistant", "busy a0", 2.0)
        q1, a1 = _msg("user", "busy q1", 3.0), _msg("assistant", "busy a1", 4.0)
        e.ingest([deepcopy(q0), deepcopy(a0)])

        engine_mod = importlib.import_module(env.pkg.__name__ + ".engine")
        scheduler_mod = importlib.import_module(env.pkg.__name__ + ".maintenance_scheduler")
        env.monkeypatch.setattr(engine_mod, "_SESSION_END_BUSY_TIMEOUT_MS", 50)
        env.monkeypatch.setattr(scheduler_mod, "_SESSION_END_SHUTDOWN_TIMEOUT_MS", 2000)

        env.unload(ctx)
        if env.is_branch:
            assert _fds_left_after(env) == []
            assert _open_engine_connections(env) == []

        with closing(sqlite3.connect(env.lcm_db, isolation_level=None)) as writer:
            writer.execute("BEGIN IMMEDIATE")
            try:
                e.on_session_end("s1", [deepcopy(q0), deepcopy(a0), deepcopy(q1), deepcopy(a1)])
            finally:
                writer.rollback()

        if env.is_branch:
            # Zero open handles at rest even while the dormant tail awaits flush.
            assert _fds_left_after(env) == []
            assert _open_engine_connections(env) == []

        during_busy = env.rows()
        assert len(during_busy) == 2

        if flush_via == "exit":
            scheduler_mod._flush_pending_tails_at_exit()
        elif flush_via == "shutdown":
            e.shutdown()
        elif flush_via == "sibling-end":
            _, ctx2 = env.register(manager=ctx._manager) if env.is_branch else (proto, ctx)
            sib = ctx2._manager._context_engine.clone_for_agent()
            sib.on_session_start("s2", platform="cli")
            sib.on_session_end("s2", [])
            if env.is_branch:
                env.unload(ctx2)
        else:
            e.on_session_end("s1", [deepcopy(q0), deepcopy(a0), deepcopy(q1), deepcopy(a1)])

        after_flush = env.rows()
        assert len(after_flush) == 4
        _assert_handles_closed_and_no_recreate(
            env,
            lambda: scheduler_mod._flush_pending_tails_at_exit(),
        )
        return {"during_busy": during_busy, "after_flush": after_flush}

    _run_differential(diff_trees, monkeypatch, f"r10-item1-{flush_via}", scenario)


@pytest.mark.parametrize("mode", ["rebuilt", "resumed"])
@pytest.mark.parametrize("reload_mode", ["same-module", "fresh-import"])
@pytest.mark.parametrize("sibling_retained", [False, True])
def test_r10_item2_rebuilt_or_resumed_session_during_unload_gap(
    diff_trees, monkeypatch, mode, reload_mode, sibling_retained,
):
    def scenario(env: _Env):
        # Disable temporal rollups so no catchup closure pins the dropped clone
        # in memory; this ensures the reloaded hook genuinely exercises cold bind.
        env.monkeypatch.setenv("LCM_TEMPORAL_ROLLUPS_ENABLED", "0")
        proto1, ctx1 = env.register()
        turns = [
            [_msg("user", f"u{i}", float(2 * i + 1)), _msg("assistant", f"a{i}", float(2 * i + 2))]
            for i in range(4)
        ]
        seed_turns = 3 if mode == "rebuilt" else 1
        seed_history = [m for t in turns[:seed_turns] for m in t]

        # Seed inside a helper frame so CPython's materialized f_locals from
        # stack inspection does not pin the dropped clone across gc.collect().
        def _seed_dropped_clone():
            clone = proto1.clone_for_agent()
            clone.on_session_start("s1", platform="cli")
            clone.ingest(deepcopy(seed_history))
            if not env.is_branch:
                clone.shutdown()
            return weakref.ref(clone)

        e1_ref = _seed_dropped_clone()
        before_unload = env.rows()

        sibling = None
        if sibling_retained:
            sibling = proto1.clone_for_agent()
            sibling.on_session_start("other-session", platform="cli")
            sibling.ingest([_msg("user", "sib q", 90.0), _msg("assistant", "sib a", 91.0)])

        env.unload(ctx1)
        gc.collect()
        if env.is_branch:
            assert e1_ref() is None
            if sibling_retained:
                assert sibling is not None

        cur_ctx = ctx1
        if reload_mode == "same-module" and env.is_branch:
            _, cur_ctx = env.register(manager=ctx1._manager)
        elif reload_mode == "fresh-import":
            _, cur_ctx = env.register(pkg=env.fresh_pkg(), manager=ctx1._manager)

        full_history = [m for t in turns for m in t]
        cur_ctx.hooks["post_llm_call"](
            session_id="s1", platform="cli", conversation_history=deepcopy(full_history),
        )
        after_reload = env.session_rows("s1")
        expected_rows = len(seed_history) if (reload_mode == "same-module" and sibling_retained) else 8
        assert len(after_reload) == expected_rows
        env.unload(cur_ctx)
        _assert_handles_closed_and_no_recreate(
            env,
            lambda: cur_ctx.hooks["post_llm_call"](
                session_id="s1", platform="cli", conversation_history=deepcopy(full_history),
            ),
        )
        return {"before_unload": before_unload, "after_reload": after_reload}

    _run_differential(
        diff_trees, monkeypatch, f"r10-item2-{mode}-{reload_mode}-sib{sibling_retained}", scenario,
    )


@pytest.mark.parametrize("window", ["gap", "draining"])
def test_r10_item3_ordinary_session_start_during_and_after_unload(diff_trees, monkeypatch, window):
    def scenario(env: _Env):
        proto, ctx = env.register()
        e = proto.clone_for_agent()
        e.on_session_start("sess-a", platform="cli")
        seed = [
            _msg("user" if i % 2 == 0 else "assistant", f"seed-{i}", float(i + 1))
            for i in range(29)
        ]
        e.ingest(deepcopy(seed))
        before = env.rows()
        assert len(before) == 29

        if window == "gap":
            env.unload(ctx)
        else:
            env.set_draining(proto, ctx)

        # Ordinary on_session_start (not boundary_reason="compression").
        e.on_session_start("sess-b", platform="cli")
        e.ingest([_msg("user", "row-30", 100.0)])
        after = env.rows()
        assert len(after) == 30
        if window == "draining":
            env.unload(ctx)
        _assert_handles_closed_and_no_recreate(env, lambda: e.on_session_start("sess-c", platform="cli"))
        return {"before": before, "after": after}

    _run_differential(diff_trees, monkeypatch, f"r10-item3-{window}", scenario)


def test_r10_item4a_interrupted_turn_racing_unload_persists_reply(diff_trees, monkeypatch):
    def scenario(env: _Env):
        proto, ctx = env.register()
        e = proto.clone_for_agent()
        e.on_session_start("race-s", platform="cli")
        u1 = [_msg("user", "race q1", 1.0)]
        e.should_compress_preflight(deepcopy(u1))
        before = env.rows()
        assert len(before) == 1

        if env.is_branch:
            engine_mod = importlib.import_module(env.pkg.__name__ + ".engine")
            orig_use = engine_mod.use_lcm_engine
            raced = {"triggered": False}

            def racing_use(target, op, *args, **kwargs):
                if target is e and not raced["triggered"]:
                    raced["triggered"] = True
                    proto._unload_group.closing.set()
                return orig_use(target, op, *args, **kwargs)

            env.monkeypatch.setattr(engine_mod, "use_lcm_engine", racing_use)

        t1 = u1 + [_msg("assistant", "stopped reply", 2.0)]
        e.on_turn_complete(deepcopy(t1), interrupted=True)
        after_stop = env.rows()
        assert len(after_stop) == 2
        env.unload(ctx)
        _assert_handles_closed_and_no_recreate(env, lambda: e.on_turn_complete(deepcopy(t1), interrupted=True))
        return {"before": before, "after_stop": after_stop}

    _run_differential(diff_trees, monkeypatch, "r10-item4a-interrupted-race", scenario)


@pytest.mark.parametrize("failure_mode", ["never-saved", "one-failed-save"])
def test_r10_item4b_compressorless_failed_or_missing_state_db_save(diff_trees, monkeypatch, failure_mode):
    def scenario(env: _Env):
        proto1, ctx1 = env.register()
        env.unload(ctx1)
        cur_ctx = ctx1
        if env.is_branch:
            _, cur_ctx = env.register(manager=ctx1._manager)
        if failure_mode == "one-failed-save":
            env.init_state_db([("comp-less", "cli", None, 1.0, None, None)])

        view: list[dict] = []
        checkpoints: dict[str, list[tuple]] = {}
        for idx in range(4):
            u = _msg("user", f"q{idx}", float(2 * idx + 1))
            a = _msg("assistant", f"a{idx}", float(2 * idx + 2))
            view.extend([u, a])
            # In "never-saved", state.db never receives any reply rows.
            # In "one-failed-save", turn 2's assistant row fails to persist to state.db.
            if failure_mode == "one-failed-save" and idx != 2:
                with closing(sqlite3.connect(env.state_db)) as db, db:
                    db.execute(
                        "INSERT INTO messages (session_id, role, content, timestamp, message_uid) "
                        "VALUES ('comp-less', 'assistant', ?, ?, NULL)",
                        (a["content"], a["timestamp"]),
                    )
            cur_ctx.hooks["post_llm_call"](
                session_id="comp-less", platform="cli", conversation_history=deepcopy(view),
            )
            now = env.session_rows("comp-less")
            assert len(now) == 2 * (idx + 1)
            checkpoints[f"turn{idx}"] = now

        env.unload(cur_ctx)
        _assert_handles_closed_and_no_recreate(
            env,
            lambda: cur_ctx.hooks["post_llm_call"](
                session_id="comp-less", platform="cli", conversation_history=deepcopy(view),
            ),
        )
        return checkpoints

    _run_differential(diff_trees, monkeypatch, f"r10-item4b-{failure_mode}", scenario)


def test_r10_item5_host_recovery_and_unended_catchup_guards_and_drain(diff_trees, monkeypatch):
    def scenario(env: _Env):
        env.monkeypatch.setenv("LCM_HOST_ROW_RECOVERY_ENABLED", "1")
        proto, ctx = env.register()
        e = proto.clone_for_agent()
        e.on_session_start("rec-s", platform="cli")
        e.ingest([_msg("user", "seed q", 1.0), _msg("assistant", "seed a", 2.0)])

        sched_mod = importlib.import_module(env.pkg.__name__ + ".maintenance_scheduler")
        scheduler = sched_mod._HOST_ROW_RECOVERY_SCHEDULER
        opened, release = threading.Event(), threading.Event()
        queued_done = threading.Event()

        def active_job():
            opened.set()
            assert release.wait(5)

        def queued_job():
            with closing(sqlite3.connect(env.lcm_db)) as db, db:
                db.execute(
                    "INSERT INTO messages (session_id, conversation_id, role, content, token_estimate, timestamp) "
                    "VALUES ('rec-q', 'rec-q', 'user', 'queued u', 2, 10.0), "
                    "('rec-q', 'rec-q', 'assistant', 'queued a', 2, 11.0)"
                )
            queued_done.set()

        if env.is_branch:
            owner = proto._unload_group
            assert owner.schedule_host_recovery(scheduler, ("db", "active"), active_job)
            assert opened.wait(5)
            assert owner.schedule_host_recovery(scheduler, ("db", "queued"), queued_job)
            with ThreadPoolExecutor(max_workers=1) as ex:
                try:
                    unloading = ex.submit(env.unload, ctx)
                    assert owner.closing.wait(5)
                finally:
                    release.set()
                unloading.result(timeout=5)
        else:
            assert scheduler.schedule(("db", "active"), active_job)
            assert opened.wait(5)
            assert scheduler.schedule(("db", "queued"), queued_job)
            release.set()

        assert queued_done.wait(5)
        rows = env.rows()
        assert len(rows) == 4
        if env.is_branch:
            # Build a real compressed session with a strict compaction commit proof
            # and a stranded host suffix, then verify foreign-stamp refusal by
            # stored rows (not only internal call spies).
            tokens_mod = importlib.import_module(env.pkg.__name__ + ".tokens")
            esc_mod = importlib.import_module(env.pkg.__name__ + ".escalation")
            env.monkeypatch.setenv("LCM_FRESH_TAIL_COUNT", "2")
            env.monkeypatch.setenv("LCM_LEAF_CHUNK_TOKENS", "16")
            env.monkeypatch.setattr(tokens_mod, "_get_encoder", lambda: None)
            env.monkeypatch.setattr(esc_mod, "_call_llm_for_summary", lambda *a, **k: "Compressed summary.")
            proto2, ctx2 = env.register(manager=ctx._manager)
            comp = proto2.clone_for_agent()
            comp.on_session_start("rec-proof", platform="cli", context_length=200_000)
            hist = [
                _msg(role, f"proof {label} {word} " * 40, float(idx + 1))
                for idx, (label, (role, word)) in enumerate(
                    (lbl, pair) for lbl in ("one", "two") for pair in (("user", "question"), ("assistant", "answer"))
                )
            ]
            out_msgs = comp.compress(deepcopy(hist), current_tokens=comp.threshold_tokens + 1, force=True)
            assert len(out_msgs) < len(hist)
            env.init_state_db([
                ("rec-proof", "cli", None, 1.0, None, None),
                ("bound-other", "cli", None, 1.0, 2.0, "compression"),
                ("other-tip", "cli", "bound-other", 2.0, None, None),
            ])
            env.unload(ctx2)

            stranded = [_msg("user", "stranded q", 50.0), _msg("assistant", "stranded a", 51.0)]

            class _HostReader:
                def get_messages_as_conversation(self, sid, *, include_ancestors=True, include_inactive=False,
                                                 repair_alternation=True, include_row_ids=False, include_compacted=False):
                    return deepcopy(out_msgs + stranded)

                def get_compression_tip(self, sid):
                    return "other-tip"

            hrr_mod = importlib.import_module(env.pkg.__name__ + ".host_row_recovery")
            uc_mod = importlib.import_module(env.pkg.__name__ + ".unended_catchup")
            store_mod = importlib.import_module(env.pkg.__name__ + ".store")
            lc_mod = importlib.import_module(env.pkg.__name__ + ".lifecycle_state")
            hold_calls = []
            orig_hold = store_mod.MessageStore.hold_locks

            def track_hold(self_store):
                hold_calls.append(self_store.db_path)
                return orig_hold(self_store)

            env.monkeypatch.setattr(store_mod.MessageStore, "hold_locks", track_hold)
            lc_stuck_keys = []
            orig_lc_init = lc_mod.LifecycleStateStore.__init__

            def track_lc_init(self_lc, *a, **kw):
                lc_stuck_keys.append(kw.get("stuck_window_keys"))
                return orig_lc_init(self_lc, *a, **kw)

            env.monkeypatch.setattr(lc_mod.LifecycleStateStore, "__init__", track_lc_init)

            # Stamp lcm.db with another profile's owner key and verify _recover_candidate
            # stores zero stranded rows when opened for a foreign home.
            before_foreign = env.session_rows("rec-proof")
            with closing(sqlite3.connect(env.lcm_db)) as db, db:
                db.execute(
                    "INSERT OR REPLACE INTO metadata (key, value) VALUES ('profile:owner', 'other-profile')",
                )
            rec_cfg = deepcopy(comp._config)
            rec_cfg.database_path = str(env.lcm_db)
            hrr_mod._recover_candidate(
                type(comp), rec_cfg, str(env.foreign_home), env.lcm_db, env.state_db,
                "rec-proof", "bound-other", "rec-proof", "cli", 128000, _HostReader(), "",
            )
            assert env.session_rows("rec-proof") == before_foreign
            assert hold_calls == []

            # Opening the store for its own home passes StoreGuard, calls hold_locks(),
            # wires stuck_window_keys into LifecycleStateStore, and stores both stranded rows.
            hrr_mod._recover_candidate(
                type(comp), rec_cfg, str(env.home), env.lcm_db, env.state_db,
                "rec-proof", "bound-other", "rec-proof", "cli", 128000, _HostReader(), "",
            )
            after_own = env.session_rows("rec-proof")
            assert len(after_own) == len(before_foreign) + 2
            assert [(r[2], r[3]) for r in after_own[-2:]] == [("user", "stranded q"), ("assistant", "stranded a")]
            assert len(hold_calls) == 1
            assert lc_stuck_keys and lc_stuck_keys[-1] is not None

            uc_mod._store_candidate(
                type(comp), comp._config, str(env.home), env.lcm_db,
                {"id": "rec-s", "session_key": "rec-s", "source": "cli"},
                [_msg("user", "u", 1.0), _msg("assistant", "a", 2.0)], 128000,
            )
            assert len(hold_calls) == 2

            _assert_handles_closed_and_no_recreate(env, lambda: e.on_session_end("rec-s", []))
        return {"rows": rows}

    _run_differential(diff_trees, monkeypatch, "r10-item5-recovery-guards-drain", scenario)


# ---------------------------------------------------------------------------
# Round 11 Blocking Items 1-3 (review #pullrequestreview-6387086900)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("window", ["gap", "draining"])
@pytest.mark.parametrize("stamped", [True, False], ids=["stamped", "unstamped"])
def test_r11_item1_first_session_start_without_lcm_db_during_and_after_unload(
    diff_trees, monkeypatch, window, stamped,
):
    def scenario(env: _Env):
        proto, ctx = env.register()
        e = proto.clone_for_agent()
        assert not env.lcm_db.exists()

        if window == "gap":
            env.unload(ctx)
        else:
            env.set_draining(proto, ctx)
        assert not env.lcm_db.exists()

        e.on_session_start("first-s", platform="cli")
        turns = [
            _msg("user" if i % 2 == 0 else "assistant", f"first-{i}", float(i + 1) if stamped else None)
            for i in range(30)
        ]
        e.ingest(deepcopy(turns[:28]))
        mid = env.rows()
        assert len(mid) == 28
        e.on_session_end("first-s", deepcopy(turns))
        after_end = env.rows()
        assert len(after_end) == 30
        if window == "draining":
            env.unload(ctx)
        e.shutdown()
        after_shutdown = env.rows()
        assert len(after_shutdown) == 30

        def late_after_shutdown():
            with pytest.raises(RuntimeError, match="closed"):
                e.on_session_start("after-delete", platform="cli")

        _assert_handles_closed_and_no_recreate(env, late_after_shutdown)
        return {"mid": mid, "after_end": after_end, "after_shutdown": after_shutdown}

    _run_differential(diff_trees, monkeypatch, f"r11-item1-{window}-stamped{stamped}", scenario)


def test_r11_item2_queued_host_recovery_survives_unload_budget_timeout(diff_trees, monkeypatch):
    def scenario(env: _Env):
        env.monkeypatch.setenv("LCM_HOST_ROW_RECOVERY_ENABLED", "1")
        env.monkeypatch.setenv("LCM_SHUTDOWN_COMPACTION_WAIT_S", "0.05")
        proto, ctx = env.register()
        e = proto.clone_for_agent()
        e.on_session_start("rec-timeout", platform="cli")
        e.ingest([_msg("user", "seed q", 1.0), _msg("assistant", "seed a", 2.0)])

        sched_mod = importlib.import_module(env.pkg.__name__ + ".maintenance_scheduler")
        scheduler = sched_mod._HOST_ROW_RECOVERY_SCHEDULER
        opened, release = threading.Event(), threading.Event()
        queued_done = threading.Event()

        def slow_active_job():
            opened.set()
            assert release.wait(5)

        def queued_recovery_job():
            with closing(sqlite3.connect(env.lcm_db)) as db, db:
                db.execute(
                    "INSERT INTO messages (session_id, conversation_id, role, content, token_estimate, timestamp) "
                    "VALUES ('rec-over', 'rec-over', 'user', 'over-budget u', 2, 10.0), "
                    "('rec-over', 'rec-over', 'assistant', 'over-budget a', 2, 11.0)"
                )
            queued_done.set()

        if env.is_branch:
            owner = proto._unload_group
            assert owner.schedule_host_recovery(scheduler, ("db", "slow-active"), slow_active_job)
            assert opened.wait(5)
            assert owner.schedule_host_recovery(scheduler, ("db", "queued-over-budget"), queued_recovery_job)
            try:
                # Unload runs out of its 0.05s budget while slow_active_job is still blocked.
                env.unload(ctx)
                assert owner.closing.is_set()
            finally:
                release.set()
        else:
            assert scheduler.schedule(("db", "slow-active"), slow_active_job)
            assert opened.wait(5)
            assert scheduler.schedule(("db", "queued-over-budget"), queued_recovery_job)
            release.set()

        assert queued_done.wait(5)
        rows = env.rows()
        assert len(rows) == 4
        if env.is_branch:
            # Wait briefly for scheduler worker cleanup after queued_done.set().
            assert scheduler.drain_owner(proto._unload_group, timeout=5.0)
            _assert_handles_closed_and_no_recreate(env, lambda: e.on_session_end("rec-timeout", []))
        return {"rows": rows}

    _run_differential(diff_trees, monkeypatch, "r11-item2-queued-recovery-past-budget", scenario)


@pytest.mark.parametrize(
    "blocker",
    ["cold-compress", "cold-compress-after-reload", "shutdown-before-unload", "shutdown-after-unload"],
)
def test_r11_item3_cold_compress_and_shutdown_sibling_do_not_block_cold_bind(
    diff_trees, monkeypatch, blocker,
):
    def scenario(env: _Env):
        env.monkeypatch.setenv("LCM_TEMPORAL_ROLLUPS_ENABLED", "0")
        proto, ctx = env.register()

        if blocker.startswith("cold-compress"):
            # Seed a stored session, drop the seeding clone, then open a live cold
            # /compress clone (which main never registers in _ACTIVE_LCM_ENGINES).
            def _seed_for_cold_compress():
                seeder = proto.clone_for_agent()
                seeder.on_session_start("seed-s", platform="cli")
                seeder.ingest([_msg("user", "seed q", 1.0), _msg("assistant", "seed a", 2.0)])
                seeder.shutdown()
                return weakref.ref(seeder)

            seeder_ref = _seed_for_cold_compress()
            gc.collect()
            assert seeder_ref() is None

            cold_clone = proto.clone_for_agent()
            env.bind(cold_clone, "seed-s")
            err = cold_clone._bind_cold_compress_session()
            assert err == ""
            cur_ctx = ctx
            if blocker == "cold-compress-after-reload":
                env.unload(ctx)
                if env.is_branch:
                    _, cur_ctx = env.register(manager=ctx._manager)
        else:
            sib = proto.clone_for_agent()
            sib.on_session_start("sib-s", platform="cli")
            sib.ingest([_msg("user", "sib q", 1.0), _msg("assistant", "sib a", 2.0)])
            if blocker == "shutdown-before-unload":
                sib.shutdown()
                env.unload(ctx)
            else:
                env.unload(ctx)
                sib.shutdown()
            cur_ctx = ctx
            if env.is_branch:
                _, cur_ctx = env.register(manager=ctx._manager)

        # Now a brand-new session arrives through the compressor-less post_llm_call hook.
        view: list[dict] = []
        checkpoints: dict[str, list[tuple]] = {}
        turn_count = 2 if blocker.startswith("cold-compress") else 4
        for idx in range(turn_count):
            view.extend([
                _msg("user", f"new-q-{idx}", float(10 + 2 * idx)),
                _msg("assistant", f"new-a-{idx}", float(11 + 2 * idx)),
            ])
            cur_ctx.hooks["post_llm_call"](
                session_id="fresh-branch", platform="cli", conversation_history=deepcopy(view),
            )
            now = env.session_rows("fresh-branch")
            assert len(now) == 2 * (idx + 1)
            checkpoints[f"turn{idx}"] = now

        if blocker.startswith("cold-compress"):
            cold_clone.shutdown()
            del cold_clone
            gc.collect()
        env.unload(cur_ctx)
        _assert_handles_closed_and_no_recreate(
            env,
            lambda: cur_ctx.hooks["post_llm_call"](
                session_id="fresh-branch", platform="cli", conversation_history=deepcopy(view),
            ),
        )
        return checkpoints

    _run_differential(diff_trees, monkeypatch, f"r11-item3-{blocker}", scenario)


# ---------------------------------------------------------------------------
# Strict exact-parity differential tests for Council-identified failure modes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("unload_at", ["before_second_compress", "between_compress_and_reject"])
def test_diff_council_rejected_compaction_rollback(diff_trees, monkeypatch, unload_at):
    """Exact parity with main: rejected rewriting compaction restores prior proof and never stores summary head."""
    def scenario(env: _Env):
        env.monkeypatch.setenv("LCM_FRESH_TAIL_COUNT", "6")
        env.monkeypatch.setenv("LCM_FRESH_TAIL_MAX_TOKENS", "500")
        env.monkeypatch.setenv("LCM_LEAF_CHUNK_TOKENS", "400")
        engine_mod = importlib.import_module(env.pkg.__name__ + ".engine")
        calls = {"n": 0}

        def stub_summarize(*args, **kwargs):
            calls["n"] += 1
            return (
                f"Compressed summary #{calls['n']} of earlier turns.\n"
                "Expand for details about: stub",
                1,
            )

        env.monkeypatch.setattr(engine_mod, "summarize_with_escalation", stub_summarize)
        proto, ctx = env.register()
        e = proto.clone_for_agent()
        e.on_session_start("rb-diff", platform="cli")
        e.update_model("test-model", 10_000, provider="test")

        msgs = [
            _msg("user" if i % 2 == 0 else "assistant", f"turn {i}: " + ("word " * 40), float(i + 1))
            for i in range(24)
        ]
        # Pass 1: accepted compaction boundary.
        out1 = e.compress(deepcopy(msgs), force=True)
        assert out1 is not msgs and len(out1) < len(msgs)
        after_pass1 = env.rows()

        # Append 16 more turns to build a second rewriting pass.
        more = [
            _msg("user" if i % 2 == 0 else "assistant", f"more {i}: " + ("text " * 40), float(100 + i))
            for i in range(16)
        ]
        retained_input = deepcopy(out1) + more

        if unload_at == "before_second_compress":
            env.unload(ctx)
            if env.is_branch:
                assert _open_engine_connections(env) == []

        out2 = e.compress(deepcopy(retained_input), force=True)
        assert out2 is not retained_input
        before_reject = env.rows()

        if unload_at == "between_compress_and_reject":
            env.unload(ctx)
            if env.is_branch:
                assert _open_engine_connections(env) == []

        e.record_rejected_compaction()
        after_reject = env.rows()

        # Host kept retained_input and appended 1 reply; ingest must store only the 1 reply, NOT out2's summary head.
        e.ingest(deepcopy(retained_input) + [_msg("user", "post-refusal reply", 200.0)])
        after_reply = env.rows()
        assert len(after_reply) == len(before_reject) + 1
        assert after_reply[-1][3] == "post-refusal reply"
        assert not any("Compressed summary of earlier turns." in r[3] for r in after_reply)

        if env.is_branch:
            assert _open_engine_connections(env) == []
            _assert_handles_closed_and_no_recreate(env, lambda: e.ingest(deepcopy(retained_input)))
        return {
            "pass1": after_pass1,
            "before_reject": before_reject,
            "after_reject": after_reject,
            "after_reply": after_reply,
        }

    _run_differential(diff_trees, monkeypatch, f"council-rollback-{unload_at}", scenario, exact=True)


def test_diff_council_concurrent_grep_and_session_end(diff_trees, monkeypatch):
    """Exact parity with main when lcm_grep and on_session_end execute concurrently after unload."""
    def scenario(env: _Env):
        proto, ctx = env.register()
        e = proto.clone_for_agent()
        e.on_session_start("conc-diff", platform="cli")
        base = [_msg("user", "needle query", 1.0), _msg("assistant", "needle answer", 2.0)]
        e.ingest(deepcopy(base))
        env.unload(ctx)

        tail = deepcopy(base) + [_msg("user", "closing q", 3.0), _msg("assistant", "closing a", 4.0)]
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_grep = pool.submit(e.handle_tool_call, "lcm_grep", {"query": "needle", "mode": "full_text"})
            f_end = pool.submit(e.on_session_end, "conc-diff", tail)
            grep_raw = f_grep.result(timeout=10)
            f_end.result(timeout=10)
        assert "needle" in grep_raw
        rows = env.rows()
        assert len(rows) == 4
        _assert_handles_closed_and_no_recreate(env, lambda: e.on_session_end("conc-diff", tail))
        return {"rows": rows}

    _run_differential(diff_trees, monkeypatch, "council-concurrent-grep-end", scenario, exact=True)


@pytest.mark.parametrize("order", ["bind_then_unload", "unload_then_bind"])
def test_diff_council_cold_compress_across_unload(diff_trees, monkeypatch, order):
    """Exact parity with main for cold /compress across unload in both bind/unload orders."""
    def scenario(env: _Env):
        proto, ctx = env.register()
        seeder = proto.clone_for_agent()
        seeder.on_session_start("cold-diff", platform="cli")
        base = [_msg("user", "cold q1", 1.0), _msg("assistant", "cold a1", 2.0)]
        seeder.ingest(deepcopy(base))
        seeder.shutdown()

        clone = proto.clone_for_agent()
        if order == "bind_then_unload":
            env.bind(clone, "cold-diff")
            env.unload(ctx)
        else:
            env.unload(ctx)
            env.bind(clone, "cold-diff")

        view = deepcopy(base) + [_msg("user", "cold q2", 3.0)]
        clone.compress(view)
        rows = env.rows()
        assert len(rows) == 3
        _assert_handles_closed_and_no_recreate(env, lambda: clone.ingest(view))
        return {"rows": rows}

    _run_differential(diff_trees, monkeypatch, f"council-cold-compress-{order}", scenario, exact=True)


def test_diff_council_cross_session_dispatch_race(diff_trees, monkeypatch):
    """Exact parity with main: rebinding a clone between hook selection and execution never leaks rows."""
    def scenario(env: _Env):
        proto, ctx = env.register()
        e = proto.clone_for_agent()
        e.on_session_start("alpha", platform="cli", conversation_id="alpha")
        e.ingest([_msg("user", "alpha seed", 1.0)])
        env.unload(ctx)

        if env.is_branch:
            _, cur_ctx = env.register(manager=ctx._manager)
        else:
            cur_ctx = ctx

        er = importlib.import_module(env.pkg.__name__ + ".engine_registry")
        orig_resolve = er.resolve_active_lcm_engine
        selected, resume = threading.Event(), threading.Event()

        def pausing_resolve(*args, **kwargs):
            found = orig_resolve(*args, **kwargs)
            if kwargs.get("session_id") == "alpha" and found is e:
                selected.set()
                assert resume.wait(5)
            return found

        er.resolve_active_lcm_engine = pausing_resolve
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                fut = pool.submit(
                    cur_ctx.hooks["post_llm_call"],
                    session_id="alpha",
                    conversation_id="alpha",
                    platform="cli",
                    conversation_history=[
                        _msg("user", "alpha seed", 1.0),
                        _msg("user", "alpha late", 2.0),
                        _msg("assistant", "alpha reply", 3.0),
                    ],
                )
                assert selected.wait(5)
                e.on_session_start("beta", platform="cli", conversation_id="beta")
                resume.set()
                fut.result(timeout=5)
        finally:
            er.resolve_active_lcm_engine = orig_resolve

        rows = env.rows()
        assert [r for r in rows if r[0] == "beta"] == []
        env.unload(cur_ctx)
        _assert_handles_closed_and_no_recreate(env, lambda: e.ingest([_msg("user", "after", 4.0)]))
        return {"rows": rows}

    _run_differential(diff_trees, monkeypatch, "council-cross-session-race", scenario, exact=True)


def test_second_session_after_drain_and_same_name_reload(diff_trees, monkeypatch):
    def scenario(env: _Env):
        proto, ctx = env.register()
        clone = proto.clone_for_agent()
        with env.draining(proto, ctx):
            clone.on_session_start("first", platform="cli")
            clone.ingest([_msg("user", "first session", 1.0)])
        new_proto, new_ctx = env.register(pkg=env.reimport(), manager=ctx._manager)
        assert type(new_proto).__module__ == type(proto).__module__
        assert type(new_proto) is not type(proto)
        history, stages = [], {}
        for i in range(3):
            history.extend([_msg("user", f"q{i}", 2.0 + i * 2), _msg("assistant", f"a{i}", 3.0 + i * 2)])
            new_ctx.hooks["post_llm_call"](session_id="second", platform="cli", conversation_history=deepcopy(history))
            stages[i] = env.session_rows("second")
            assert len(stages[i]) == len(history)
        env.unload(new_ctx)
        _assert_handles_closed_and_no_recreate(env, lambda: clone.on_session_start("first", platform="cli"))
        return stages

    _run_differential(diff_trees, monkeypatch, "second-session-same-name", scenario, exact=True)


# --- Round 12 blocking sequences from maintainer review ----------------------


@pytest.mark.parametrize("window", ["during-drain", "after-unload"])
@pytest.mark.parametrize("reload_mode", ["same-module", "fresh-import"])
def test_r12_item1_inflight_compressorless_post_llm_call_across_unload(diff_trees, monkeypatch, window, reload_mode):
    """In-flight post_llm_call on an unbound compressor-less session keeps its rows across drain and unload."""
    def scenario(env: _Env):
        env.monkeypatch.setenv("LCM_SHUTDOWN_COMPACTION_WAIT_S", "2.0")
        proto, ctx = env.register()
        er = importlib.import_module(env.pkg.__name__ + ".engine_registry")
        orig_resolve = er.resolve_active_lcm_engine
        entered, release = threading.Event(), threading.Event()

        def pausing_resolve(*args, **kwargs):
            if kwargs.get("session_id") == "r12-cold" and not entered.is_set():
                entered.set()
                assert release.wait(5)
            return orig_resolve(*args, **kwargs)

        turn1 = [_msg("user", "only q", 1.0), _msg("assistant", "only a", 2.0)]
        er.resolve_active_lcm_engine = pausing_resolve
        try:
            if window == "during-drain" and env.is_branch:
                hold_drain = threading.Event()
                blocker = threading.Thread(target=hold_drain.wait, args=(10.0,), daemon=True)
                assert proto._unload_group.start_worker(blocker)
                with ThreadPoolExecutor(max_workers=2) as pool:
                    fut_hook = pool.submit(
                        ctx.hooks["post_llm_call"],
                        session_id="r12-cold",
                        conversation_id="r12-cold",
                        platform="cli",
                        conversation_history=deepcopy(turn1),
                    )
                    assert entered.wait(5)
                    fut_unload = pool.submit(env.unload, ctx)
                    try:
                        assert proto._unload_group.closing.wait(5)
                        assert not proto._unload_group.unloaded.is_set()
                        release.set()
                        fut_hook.result(timeout=5)
                        assert not proto._unload_group.unloaded.is_set()
                    finally:
                        hold_drain.set()
                    fut_unload.result(timeout=5)
            else:
                with ThreadPoolExecutor(max_workers=1) as pool:
                    fut = pool.submit(
                        ctx.hooks["post_llm_call"],
                        session_id="r12-cold",
                        conversation_id="r12-cold",
                        platform="cli",
                        conversation_history=deepcopy(turn1),
                    )
                    assert entered.wait(5)
                    env.unload(ctx)
                    release.set()
                    fut.result(timeout=5)
        finally:
            er.resolve_active_lcm_engine = orig_resolve

        after_turn1 = env.rows()
        assert len(after_turn1) == 2
        if env.is_branch:
            assert _open_engine_connections(env) == []

        # Second turn after reload on a fresh registration must not duplicate turn 1.
        if reload_mode == "fresh-import":
            _, ctx2 = env.register(pkg=env.fresh_pkg(), manager=ctx._manager)
        else:
            _, ctx2 = env.register(manager=ctx._manager)
        turn2 = deepcopy(turn1) + [_msg("user", "next q", 3.0), _msg("assistant", "next a", 4.0)]
        ctx2.hooks["post_llm_call"](
            session_id="r12-cold",
            conversation_id="r12-cold",
            platform="cli",
            conversation_history=deepcopy(turn2),
        )
        after_turn2 = env.rows()
        assert len(after_turn2) == 4
        env.unload(ctx2)
        _assert_handles_closed_and_no_recreate(
            env,
            lambda: ctx.hooks["post_llm_call"](
                session_id="r12-cold",
                conversation_id="r12-cold",
                platform="cli",
                conversation_history=deepcopy(turn2) + [_msg("user", "late", 5.0)],
            ),
        )
        return {"turn1": after_turn1, "turn2": after_turn2}

    _run_differential(diff_trees, monkeypatch, f"r12-item1-{window}-{reload_mode}", scenario, exact=True)


@pytest.mark.parametrize("window", ["during-drain", "after-reload"])
def test_r12_item2_surviving_clone_queues_host_recovery_and_unended_catchup_after_reload(diff_trees, monkeypatch, window):
    """During unload drain or after plugin reload, a surviving clone still enqueues host-row recovery and unended catch-up."""
    def scenario(env: _Env):
        env.monkeypatch.setenv("LCM_HOST_ROW_RECOVERY_ENABLED", "1")
        env.monkeypatch.setenv("LCM_FRESH_TAIL_COUNT", "2")
        env.monkeypatch.setenv("LCM_LEAF_CHUNK_TOKENS", "16")
        env.monkeypatch.setenv("LCM_SHUTDOWN_COMPACTION_WAIT_S", "2.0")
        tokens_mod = importlib.import_module(env.pkg.__name__ + ".tokens")
        esc_mod = importlib.import_module(env.pkg.__name__ + ".escalation")
        hrr_mod = importlib.import_module(env.pkg.__name__ + ".host_row_recovery")
        uc_mod = importlib.import_module(env.pkg.__name__ + ".unended_catchup")
        sched_mod = importlib.import_module(env.pkg.__name__ + ".maintenance_scheduler")
        env.monkeypatch.setattr(tokens_mod, "_get_encoder", lambda: None)
        env.monkeypatch.setattr(esc_mod, "_call_llm_for_summary", lambda *a, **k: "Compressed summary.")
        now = 1_900_000_000.0
        env.monkeypatch.setattr(uc_mod, "_now", lambda: now + 3600.0)

        proto, ctx = env.register()
        # 1. Seed a compressed session with a strict commit proof so host-row recovery has a real candidate.
        seeder = proto.clone_for_agent()
        seeder.on_session_start("hrr-src", platform="cli", conversation_id="hrr-conv", context_length=200_000)
        hist = [
            _msg(role, f"proof {label} {word} " * 40, float(idx + 1))
            for idx, (label, (role, word)) in enumerate(
                (lbl, pair) for lbl in ("one", "two") for pair in (("user", "question"), ("assistant", "answer"))
            )
        ]
        out_msgs = seeder.compress(deepcopy(hist), current_tokens=seeder.threshold_tokens + 1, force=True)
        assert len(out_msgs) < len(hist)
        seeder.shutdown()

        # Build the cached agent's surviving clone before plugin unload/reload.
        survivor = proto.clone_for_agent()
        survivor.on_session_start("surv-init", platform="cli", conversation_id="hrr-conv")
        survivor.ingest([_msg("user", "init q", 10.0), _msg("assistant", "init a", 11.0)])
        assert sched_mod._HOST_ROW_RECOVERY_SCHEDULER.drain(
            set(sched_mod._HOST_ROW_RECOVERY_SCHEDULER._queued_keys)
            | set(sched_mod._HOST_ROW_RECOVERY_SCHEDULER._active_keys),
            timeout=5.0,
        )

        # Populate host state.db with BOTH a stranded host-row recovery suffix AND an unended failed turn.
        env.home.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(env.state_db)) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, source TEXT, "
                "parent_session_id TEXT, started_at REAL, ended_at REAL, end_reason TEXT, model_config TEXT)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS messages (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "session_id TEXT, role TEXT, content TEXT, display_kind TEXT, active INTEGER DEFAULT 1, "
                "timestamp REAL, message_uid TEXT, tool_call_id TEXT, tool_calls TEXT)"
            )
            db.executemany(
                "INSERT OR REPLACE INTO sessions VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    ("hrr-src", "cli", "surv-after", 1.0, None, None, "{}"),
                    ("other-tip", "cli", "surv-after", now + 3501.0, None, None, "{}"),
                    ("unended-src", "cli", None, now + 100.0, None, None, "{}"),
                    ("surv-after", "cli", None, now + 3500.0, None, None, "{}"),
                ],
            )
            db.executemany(
                "INSERT INTO messages (session_id, role, content, display_kind, active, timestamp) "
                "VALUES (?, ?, ?, ?, 1, ?)",
                [
                    ("unended-src", "user", "failed turn q", "turn", now + 200.0),
                    ("unended-src", "assistant", "failed turn a", "failed_turn", now + 201.0),
                ],
            )
        # Seed unended_catchup marker earlier than now + 200 so unended-src qualifies immediately.
        marker_home = str(env.home.resolve())
        marker_key = "unended_catchup_since:" + importlib.import_module("hashlib").sha256(marker_home.encode()).hexdigest()[:16]
        with closing(sqlite3.connect(env.lcm_db)) as db, db:
            db.execute("INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)", (marker_key, str(now)))
        with uc_mod._LOCK:
            uc_mod._SEEN.clear()
            uc_mod._MARKERS.clear()
        with hrr_mod._LOCK:
            hrr_mod._SEEN.clear()

        stranded_hrr = [_msg("user", "stranded hrr q", 50.0), _msg("assistant", "stranded hrr a", 51.0)]
        unended_msgs = [
            {"role": "user", "content": "failed turn q", "timestamp": now + 200.0, "display_kind": "turn"},
            {"role": "assistant", "content": "failed turn a", "timestamp": now + 201.0, "display_kind": "failed_turn"},
        ]

        class _HostHandle:
            db_path = env.state_db

            def get_messages_as_conversation(self, session_id, *, include_ancestors=True, include_inactive=False,
                                             repair_alternation=True, include_row_ids=False, include_compacted=False):
                if session_id == "hrr-src":
                    return deepcopy(out_msgs + stranded_hrr)
                if session_id == "unended-src":
                    return deepcopy(unended_msgs)
                return []

            def get_compression_tip(self, session_id):
                return "other-tip"

        if window == "during-drain" and env.is_branch:
            holder = proto.clone_for_agent()
            lease_held, release_lease = threading.Event(), threading.Event()

            def hold_lease():
                with holder._storage_lease():
                    lease_held.set()
                    assert release_lease.wait(5)

            with ThreadPoolExecutor(max_workers=2) as pool:
                t_lease = pool.submit(hold_lease)
                assert lease_held.wait(5)
                t_unload = pool.submit(env.unload, ctx)
                try:
                    assert proto._unload_group.closing.wait(5)
                    assert not proto._unload_group.unloaded.is_set()
                    survivor.bind_session_state(_HostHandle(), "surv-after")
                    survivor.on_session_start("surv-after", platform="cli", conversation_id="hrr-conv")
                finally:
                    release_lease.set()
                t_lease.result(timeout=5)
                t_unload.result(timeout=5)
            _, ctx2 = env.register(manager=ctx._manager)
        else:
            env.unload(ctx)
            _, ctx2 = env.register(manager=ctx._manager)
            survivor.bind_session_state(_HostHandle(), "surv-after")
            survivor.on_session_start("surv-after", platform="cli", conversation_id="hrr-conv")

        # Wait for the background recovery & unended-catchup jobs to finish.
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            sched = sched_mod._HOST_ROW_RECOVERY_SCHEDULER
            with sched._condition:
                busy = bool(sched._jobs or sched._active_keys or sched._deferred_jobs)
            if not busy and any(r[3] == "stranded hrr a" for r in env.rows()) and any(r[3] == "failed turn a" for r in env.rows()):
                break
            time.sleep(0.02)

        rows = env.rows()
        contents = [r[3] for r in rows]
        assert "stranded hrr q" in contents and "stranded hrr a" in contents
        assert "failed turn q" in contents and "failed turn a" in contents

        env.unload(ctx2)
        if env.is_branch:
            sched_mod._HOST_ROW_RECOVERY_SCHEDULER.stop_if_idle(timeout=2.0)
        _assert_handles_closed_and_no_recreate(env, lambda: survivor.on_session_end("surv-after", []))
        return {"rows": rows}

    _run_differential(diff_trees, monkeypatch, f"r12-item2-surviving-recovery-{window}", scenario, exact=True)


def test_r12_item3_reads_during_drain_return_full_results_and_release_vector_handles(diff_trees, monkeypatch):
    """During unload drain, lcm_recall and semantic/hybrid/full_text lcm_grep match main and release vector handles."""
    import json as _json

    def scenario(env: _Env):
        env.monkeypatch.setenv("LCM_EMBEDDINGS_ENABLED", "1")
        env.monkeypatch.setenv("LCM_EMBEDDING_PROVIDER", "ollama")
        env.monkeypatch.setenv("LCM_EMBEDDING_MODEL", "stub-embed")
        env.monkeypatch.setenv("LCM_SHUTDOWN_COMPACTION_WAIT_S", "2.0")
        tools_mod = importlib.import_module(env.pkg.__name__ + ".tools")
        cmd_mod = importlib.import_module(env.pkg.__name__ + ".command")
        vs_mod = importlib.import_module(env.pkg.__name__ + ".vector_store")

        class _StubProvider:
            provider_id = "ollama"
            model_id = "stub-embed"
            dim = 4

            def embed_query(self, _text):
                return [1.0, 0.0, 0.0, 0.0]

            def embed_documents(self, texts):
                return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

        env.monkeypatch.setattr(cmd_mod, "resolve_provider", lambda _cfg: _StubProvider())
        env.monkeypatch.setattr(tools_mod, "_lcm_grep_resolve_provider", lambda _cfg, **_k: _StubProvider())

        proto, ctx = env.register()
        holder = proto.clone_for_agent()
        reader = proto.clone_for_agent()
        holder.on_session_start("drain-read", platform="cli")
        msgs = [
            _msg("user", f"quartz lighthouse signal {i}", float(i + 1))
            for i in range(6)
        ]
        holder.ingest(msgs)
        # Index all 6 messages in VectorStore so semantic & hybrid searches return 6 real vector hits.
        vs = vs_mod.VectorStore(env.lcm_db, config=holder._config)
        try:
            vs.ensure_chunk_schema()
            vs.register_profile("stub-embed", "ollama", 4, task="chunk")
            chunk_identity = vs._identity_from_profile(vs._current_chunk_profile())
            for row_id in range(1, 7):
                vs.record_chunk_embedding(
                    f"{row_id}:0",
                    "stub-embed",
                    [1.0, 0.0, 0.0, 0.0],
                    store_id=row_id,
                    chunk_index=0,
                    char_start=0,
                    char_end=26,
                    token_estimate=5,
                    identity=chunk_identity,
                )
        finally:
            vs.close()
        reader.on_session_start("drain-read", platform="cli")

        def run_reads():
            recall_out = _json.loads(reader.handle_tool_call("lcm_recall", {"query": "quartz lighthouse", "limit": 10}))
            sem_out = _json.loads(reader.handle_tool_call("lcm_grep", {"query": "quartz lighthouse", "mode": "semantic", "limit": 10}))
            hyb_out = _json.loads(reader.handle_tool_call("lcm_grep", {"query": "quartz lighthouse", "mode": "hybrid", "limit": 10}))
            fts_out = _json.loads(reader.handle_tool_call("lcm_grep", {"query": "quartz lighthouse", "mode": "full_text", "limit": 10}))
            return {
                "recall_hits": len(recall_out.get("results") or recall_out.get("hits") or []),
                "sem_error": sem_out.get("error"),
                "sem_hits": len(sem_out.get("results") or sem_out.get("matches") or []),
                "hyb_error": hyb_out.get("error"),
                "hyb_hits": len(hyb_out.get("results") or hyb_out.get("matches") or []),
                "fts_hits": len(fts_out.get("results") or fts_out.get("matches") or []),
            }

        if env.is_branch:
            lease_held, release_lease = threading.Event(), threading.Event()

            def hold_lease():
                with holder._storage_lease():
                    lease_held.set()
                    assert release_lease.wait(5)

            with ThreadPoolExecutor(max_workers=2) as pool:
                t_lease = pool.submit(hold_lease)
                assert lease_held.wait(5)
                t_unload = pool.submit(env.unload, ctx)
                try:
                    assert proto._unload_group.closing.wait(5)
                    assert not proto._unload_group.unloaded.is_set()
                    res = run_reads()
                finally:
                    release_lease.set()
                t_lease.result(timeout=5)
                t_unload.result(timeout=5)
        else:
            res = run_reads()

        assert res["sem_error"] is None and res["hyb_error"] is None
        assert res["recall_hits"] > 0 and res["sem_hits"] > 0 and res["hyb_hits"] > 0 and res["fts_hits"] > 0
        if env.is_branch:
            rc_mod = importlib.import_module(env.pkg.__name__ + ".retrieval_core")
            with rc_mod._pool_lock:
                assert not rc_mod._owned_vector_store_pool
            assert _open_engine_connections(env) == []
            _assert_handles_closed_and_no_recreate(env, lambda: reader.handle_tool_call("lcm_grep", {"query": "quartz", "mode": "full_text"}))
        else:
            rc_mod = importlib.import_module(env.pkg.__name__ + ".retrieval_core")
            with rc_mod._pool_lock:
                for entry in list(rc_mod._vector_store_pool.values()):
                    entry["store"].close()
                rc_mod._vector_store_pool.clear()
        return res

    _run_differential(diff_trees, monkeypatch, "r12-item3-reads-during-drain", scenario, exact=True)


@pytest.mark.parametrize("rebuilt", [False, True])
def test_r12_item4_two_managers_same_profile_and_session_store_unstamped_rows_once(diff_trees, monkeypatch, rebuilt):
    """Two managers on the same profile and session share bindings and never duplicate unstamped rows."""
    def scenario(env: _Env):
        proto_a, ctx_a = env.register(profile_scoped=True)
        proto_b, ctx_b = env.register(profile_scoped=True)
        assert ctx_a._manager is not ctx_b._manager

        e_a = proto_a.clone_for_agent()
        e_a.on_session_start("shared-two-mgr", platform="cli", conversation_id="shared-two-mgr")
        six = [
            _msg("user" if i % 2 == 0 else "assistant", f"unstamped turn {i}", float(i + 1))
            for i in range(6)
        ]
        e_a.ingest(deepcopy(six))
        assert len(env.rows()) == 6

        if rebuilt:
            # Rebuilt 8-message history with fresh dicts (no message_uid stamps).
            eight = [
                {"role": "user" if i % 2 == 0 else "assistant", "content": f"unstamped turn {i}"}
                for i in range(8)
            ]
        else:
            eight = deepcopy(six) + [
                _msg("user", "unstamped turn 6", 7.0),
                _msg("assistant", "unstamped turn 7", 8.0),
            ]

        ctx_b.hooks["post_llm_call"](
            session_id="shared-two-mgr",
            conversation_id="shared-two-mgr",
            platform="cli",
            conversation_history=eight,
        )
        after_b = env.rows()
        e_a.on_session_end("shared-two-mgr", deepcopy(eight))
        after_end = env.rows()
        assert len(after_end) == 8

        env.unload(ctx_a)
        env.unload(ctx_b)
        if env.is_branch:
            assert _open_engine_connections(env) == []
            _assert_handles_closed_and_no_recreate(env, lambda: e_a.on_session_end("shared-two-mgr", []))
        return {"after_b": after_b, "after_end": after_end}

    _run_differential(diff_trees, monkeypatch, f"r12-item4-two-managers-rebuilt-{rebuilt}", scenario, exact=True)


def test_r12_item5_new_agent_built_during_drain_keeps_lcm_engine(diff_trees, monkeypatch):
    """Cloning from the prototype during unload drain succeeds (never drops LCM-X) and closes handles."""
    def scenario(env: _Env):
        env.monkeypatch.setenv("LCM_SHUTDOWN_COMPACTION_WAIT_S", "2.0")
        proto, ctx = env.register()
        holder = proto.clone_for_agent()
        holder.on_session_start("drain-holder", platform="cli")
        holder.ingest([_msg("user", "holder q", 1.0), _msg("assistant", "holder a", 2.0)])

        new_msgs = [_msg("user", "new agent q", 3.0), _msg("assistant", "new agent a", 4.0)]
        if env.is_branch:
            lease_held, release_lease = threading.Event(), threading.Event()

            def hold_lease():
                with holder._storage_lease():
                    lease_held.set()
                    assert release_lease.wait(5)

            with ThreadPoolExecutor(max_workers=2) as pool:
                t_lease = pool.submit(hold_lease)
                assert lease_held.wait(5)
                t_unload = pool.submit(env.unload, ctx)
                try:
                    assert proto._unload_group.closing.wait(5)
                    assert not proto._unload_group.unloaded.is_set()
                    # Hermes still holds proto in _context_engine during drain and builds a new agent.
                    late_clone = proto.clone_for_agent()
                    late_clone.on_session_start("drain-new-agent", platform="cli")
                    late_clone.ingest(deepcopy(new_msgs))
                finally:
                    release_lease.set()
                t_lease.result(timeout=5)
                t_unload.result(timeout=5)
        else:
            late_clone = proto.clone_for_agent()
            late_clone.on_session_start("drain-new-agent", platform="cli")
            late_clone.ingest(deepcopy(new_msgs))

        late_clone.on_session_end("drain-new-agent", deepcopy(new_msgs))
        rows = env.rows()
        assert len(rows) == 4
        assert [r[3] for r in env.session_rows("drain-new-agent")] == ["new agent q", "new agent a"]
        if env.is_branch:
            assert late_clone._unloaded_from_plugin is True
            assert late_clone._ephemeral_connections is True
            assert _open_engine_connections(env) == []
            _assert_handles_closed_and_no_recreate(env, lambda: late_clone.ingest(deepcopy(new_msgs)))
        return {"rows": rows}

    _run_differential(diff_trees, monkeypatch, "r12-item5-clone-during-drain", scenario, exact=True)


# --- Round 13 blocking sequences from Round 12 maintainer review -------------


def _enable_local_embeddings(env: _Env):
    env.monkeypatch.setenv("LCM_EMBEDDINGS_ENABLED", "1")
    env.monkeypatch.setenv("LCM_EMBEDDING_PROVIDER", "fastembed")
    env.monkeypatch.setenv("LCM_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    cmd_mod = importlib.import_module(env.pkg.__name__ + ".command")
    tools_mod = importlib.import_module(env.pkg.__name__ + ".tools")
    emb_maint = importlib.import_module(env.pkg.__name__ + ".embedding_maintenance")
    emb_prov = importlib.import_module(env.pkg.__name__ + ".embedding_provider")

    class _StubFastembedProvider:
        provider_id = "fastembed"
        model_id = "BAAI/bge-small-en-v1.5"
        dim = 4

        def _ensure_local(self):
            return None

        def embed_query(self, _text):
            return [1.0, 0.0, 0.0, 0.0]

        def embed_documents(self, texts):
            return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

        def embed_texts(self, texts):
            return self.embed_documents(texts)

        def warmup(self):
            return [1.0, 0.0, 0.0, 0.0]

    env.monkeypatch.setattr(cmd_mod, "resolve_provider", lambda _cfg, **_k: _StubFastembedProvider())
    env.monkeypatch.setattr(tools_mod, "_lcm_grep_resolve_provider", lambda _cfg, **_k: _StubFastembedProvider())
    env.monkeypatch.setattr(emb_prov, "probe_provider_availability", lambda _cfg: {"available": True})
    env.monkeypatch.setattr(tools_mod, "probe_provider_availability", lambda _cfg: {"available": True})
    env.monkeypatch.setattr(emb_maint, "local_model_state", lambda _cfg: ("present", ""))
    env.monkeypatch.setattr(emb_maint, "start_local_model_prepare", lambda *a, **k: False)


def _vector_count(path):
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        return db.execute("SELECT count(*) FROM lcm_chunk_vectors").fetchone()[0]


@pytest.mark.parametrize("queued", [False, True], ids=["disabled", "queued-behind-active"])
def test_surviving_clone_defers_embedding_until_reenabled(diff_trees, monkeypatch, queued):
    import json

    tree, _, prefixes = diff_trees
    env = _Env(tree, is_branch=True, monkeypatch=monkeypatch, loaded_prefixes=prefixes, tag="disabled")
    try:
        _enable_local_embeddings(env)
        proto, ctx = env.register()
        clone = proto.clone_for_agent()
        clone.on_session_start("disabled", platform="cli")
        assert clone.drain_embedding_maintenance(timeout=5)
        env.unload(ctx)
        msgs = [
            _msg("user" if i % 2 == 0 else "assistant", f"obsidian beacon telemetry item {i}", float(i + 1))
            for i in range(12)
        ]
        clone.ingest(deepcopy(msgs))
        assert len(env.rows()) == 12
        if queued:
            _, enabled = env.register(manager=ctx._manager)
            _unload_with_queued_embedding(env, enabled, clone)
        else:
            clone.on_session_start("disabled", platform="cli")
        assert clone.drain_embedding_maintenance(timeout=5)
        assert _vector_count(env.lcm_db) == 0
        recall = json.loads(clone.handle_tool_call("lcm_recall", {"query": "obsidian beacon telemetry", "limit": 20}))
        assert len(recall.get("results") or recall.get("hits") or []) == 12
        assert _open_engine_connections(env) == []

        _, reloaded = env.register(manager=ctx._manager)
        clone.on_session_start("disabled", platform="cli")
        assert clone.drain_embedding_maintenance(timeout=5)
        assert _vector_count(env.lcm_db) == len(env.rows()) == 12
        env.unload(reloaded)
        _assert_handles_closed_and_no_recreate(env, lambda: clone.on_session_start("disabled", platform="cli"))
    finally:
        env.close()


def _unload_with_queued_embedding(env, enabled, clone):
    engine = importlib.import_module(env.pkg.__name__ + ".engine")
    scheduler = engine.maintenance_scheduler._EMBEDDING_MAINTENANCE_SCHEDULER
    run_pass = engine.run_incremental_embedding_pass
    entered, release = threading.Event(), threading.Event()
    other = engine.LCMEngine(hermes_home=str(env.foreign_home))
    env.engines.append(other)
    key = clone._rollup_maintenance_key("embeddings")

    def hold_first(path, *args, **kwargs):
        if path == env.foreign_home / "lcm.db":
            entered.set()
            assert release.wait(15)
        return run_pass(path, *args, **kwargs)

    env.monkeypatch.setattr(engine, "run_incremental_embedding_pass", hold_first)
    env.monkeypatch.setenv("LCM_SHUTDOWN_COMPACTION_WAIT_S", "0.1")
    try:
        other.on_session_start("busy", platform="cli")
        assert entered.wait(5)
        clone.on_session_start("disabled", platform="cli")
        with scheduler._condition:
            assert key in scheduler._queued_keys
        env.unload(enabled)
        with scheduler._condition:
            assert key not in scheduler._queued_keys
    finally:
        release.set()
        assert other.drain_embedding_maintenance(timeout=5)
        other.shutdown()
    assert scheduler.drain({key}, timeout=5)


@pytest.mark.parametrize(
    "mode",
    [
        "surviving-same-module",
        "surviving-fresh-import",
        "drain-built-same-module",
        "drain-built-fresh-import",
    ],
)
def test_r13_item1_surviving_and_drain_built_clones_schedule_background_work(diff_trees, monkeypatch, mode):
    """After reload, surviving and drain-built clones schedule embeddings, rollups, leaf prep, and assertions."""
    import json as _json

    def scenario(env: _Env):
        _enable_local_embeddings(env)
        env.monkeypatch.setenv("LCM_TEMPORAL_ROLLUPS_ENABLED", "1")
        env.monkeypatch.setenv("LCM_ASSERTIONS_ENABLED", "1")
        env.monkeypatch.setenv("LCM_ASSERTION_EXTRACTION_ENABLED", "1")
        env.monkeypatch.setenv("LCM_BACKGROUND_LEAF_PREP_ENABLED", "1")
        env.monkeypatch.setenv("LCM_SHUTDOWN_COMPACTION_WAIT_S", "2.0")

        sched_mod = importlib.import_module(env.pkg.__name__ + ".maintenance_scheduler")
        lp_mod = importlib.import_module(env.pkg.__name__ + ".leaf_prep")
        eng_mod = importlib.import_module(env.pkg.__name__ + ".engine")
        env.monkeypatch.setattr(
            eng_mod,
            "ModelAssertionExtractor",
            lambda _writer, **_k: type(
                "_FakeExt",
                (),
                {
                    "call_count": 1,
                    "total_input_tokens": 1,
                    "total_output_tokens": 1,
                    "__call__": lambda self, _snap: SimpleNamespace(assertions=(), relations=()),
                },
            )(),
        )

        proto1, ctx1 = env.register()
        if mode.startswith("surviving-"):
            clone = proto1.clone_for_agent()
            clone.on_session_start("bg-s0", platform="cli")
            env.unload(ctx1)
        else:
            holder = proto1.clone_for_agent()
            holder.on_session_start("bg-holder", platform="cli")
            if env.is_branch:
                lease_held, release_lease = threading.Event(), threading.Event()

                def hold_lease():
                    with holder._storage_lease():
                        lease_held.set()
                        assert release_lease.wait(5)

                with ThreadPoolExecutor(max_workers=2) as pool:
                    t_lease = pool.submit(hold_lease)
                    assert lease_held.wait(5)
                    t_unload = pool.submit(env.unload, ctx1)
                    try:
                        assert proto1._unload_group.closing.wait(5)
                        assert not proto1._unload_group.unloaded.is_set()
                        clone = proto1.clone_for_agent()
                    finally:
                        release_lease.set()
                    t_lease.result(timeout=5)
                    t_unload.result(timeout=5)
            else:
                clone = proto1.clone_for_agent()
                env.unload(ctx1)

        # Reload (same-module or fresh-import) so the plugin is active again.
        if mode.endswith("-fresh-import"):
            pkg2 = env.fresh_pkg()
            _, ctx2 = env.register(pkg=pkg2, manager=ctx1._manager)
        else:
            _, ctx2 = env.register(manager=ctx1._manager)

        # 1. Ingest 6 messages and start session again -> verify 6 chunk vectors and 6 lcm_recall hits.
        msgs = [
            _msg("user" if i % 2 == 0 else "assistant", f"obsidian beacon telemetry item {i}", float(i + 1))
            for i in range(6)
        ]
        clone.on_session_start("bg-s1", platform="cli")
        clone.ingest(deepcopy(msgs))
        clone.on_session_start("bg-s1", platform="cli")

        deadline = time.monotonic() + 5.0
        chunk_count = 0
        while time.monotonic() < deadline:
            with sched_mod._EMBEDDING_MAINTENANCE_SCHEDULER._condition:
                busy = bool(
                    sched_mod._EMBEDDING_MAINTENANCE_SCHEDULER._jobs
                    or sched_mod._EMBEDDING_MAINTENANCE_SCHEDULER._active_keys
                    or sched_mod._EMBEDDING_MAINTENANCE_SCHEDULER._deferred_jobs
                )
            if env.lcm_db.exists():
                with closing(sqlite3.connect(env.lcm_db.as_uri() + "?mode=ro", uri=True)) as conn:
                    has_tbl = conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='lcm_chunk_vectors'"
                    ).fetchone()
                    if has_tbl:
                        chunk_count = conn.execute("SELECT COUNT(*) FROM lcm_chunk_vectors").fetchone()[0]
            if not busy and chunk_count >= 6:
                break
            time.sleep(0.02)

        assert chunk_count == 6
        recall_out = _json.loads(
            clone.handle_tool_call("lcm_recall", {"query": "obsidian beacon telemetry", "limit": 10})
        )
        recall_hits = len(recall_out.get("results") or recall_out.get("hits") or [])
        assert recall_hits == 6

        # 2. Count rollup and embedding passes scheduled across 3 session starts.
        rollup_scheduled = 0
        emb_scheduled = 0
        orig_rollup_sched = sched_mod._ROLLUP_MAINTENANCE_SCHEDULER.schedule
        orig_emb_sched = sched_mod._EMBEDDING_MAINTENANCE_SCHEDULER.schedule

        def count_rollup(*a, **k):
            nonlocal rollup_scheduled
            ok = orig_rollup_sched(*a, **k)
            if ok:
                rollup_scheduled += 1
            return ok

        def count_emb(*a, **k):
            nonlocal emb_scheduled
            ok = orig_emb_sched(*a, **k)
            if ok and float(k.get("delay", 0.0) or 0.0) == 0.0:
                emb_scheduled += 1
            return ok

        env.monkeypatch.setattr(sched_mod._ROLLUP_MAINTENANCE_SCHEDULER, "schedule", count_rollup)
        env.monkeypatch.setattr(sched_mod._EMBEDDING_MAINTENANCE_SCHEDULER, "schedule", count_emb)
        for idx in range(3):
            clone.on_session_start(f"bg-loop-{idx}", platform="cli")
            clone.drain_rollup_maintenance(timeout=2.0)
            sched_mod._EMBEDDING_MAINTENANCE_SCHEDULER.drain(
                set(sched_mod._EMBEDDING_MAINTENANCE_SCHEDULER._queued_keys)
                | set(sched_mod._EMBEDDING_MAINTENANCE_SCHEDULER._active_keys),
                timeout=2.0,
            )
        assert rollup_scheduled == 3
        assert emb_scheduled == 3

        # 3. Leaf preparation enqueues after turn.
        leaf_enqueued = 0
        orig_lp_enqueue = lp_mod._LEAF_PREP.enqueue

        def spy_lp_enqueue(job):
            nonlocal leaf_enqueued
            leaf_enqueued += 1
            return True

        env.monkeypatch.setattr(lp_mod._LEAF_PREP, "enqueue", spy_lp_enqueue)
        clone.on_session_start("bg-s1", platform="cli", context_length=200_000)
        clone.last_prompt_tokens = clone.threshold_tokens
        with clone._storage_lease() if hasattr(clone, "_storage_lease") else nullcontext():
            clone._prepare_leaves_after_turn(deepcopy(msgs))
        env.monkeypatch.setattr(lp_mod._LEAF_PREP, "enqueue", orig_lp_enqueue)
        assert leaf_enqueued == 1

        # 4. Pre-compaction assertion extraction schedules and finishes cleanly.
        with clone._storage_lease() if hasattr(clone, "_storage_lease") else nullcontext():
            assert_started = clone._schedule_pre_compaction_assertions(deepcopy(msgs[:2]))
        assert assert_started is True
        assert clone._assertion_extraction_idle.wait(5.0)

        env.unload(ctx2)
        if env.is_branch:
            assert _open_engine_connections(env) == []
            _assert_handles_closed_and_no_recreate(env, lambda: clone.on_session_start("bg-after-delete", platform="cli"))
        return {
            "chunk_count": chunk_count,
            "recall_hits": recall_hits,
            "rollup_scheduled": rollup_scheduled,
            "emb_scheduled": emb_scheduled,
            "leaf_enqueued": leaf_enqueued,
            "assert_started": assert_started,
        }

    _run_differential(diff_trees, monkeypatch, f"r13-item1-bg-work-{mode}", scenario, exact=True)


@pytest.mark.parametrize("mode", ["reloaded", "draining"])
@pytest.mark.parametrize("shared_load", [False, True])
def test_r13_item2_two_managers_same_profile_different_sessions_after_reload(diff_trees, monkeypatch, mode, shared_load):
    """A resident in this load blocks cold binding, but a resident in another load does not."""
    def scenario(env: _Env):
        env.monkeypatch.setenv("LCM_SHUTDOWN_COMPACTION_WAIT_S", "2.0")
        pkg_a = env.fresh_pkg()
        proto_a, ctx_a = env.register(pkg=pkg_a, profile_scoped=True)
        clone_a = proto_a.clone_for_agent()
        clone_a.on_session_start("mgr-a-sess", platform="cli")
        clone_a.ingest([_msg("user", "a q1", 1.0), _msg("assistant", "a a1", 2.0)])

        pkg_b1 = pkg_a if shared_load else env.fresh_pkg()
        proto_b1, ctx_b1 = env.register(pkg=pkg_b1, profile_scoped=True)
        b_msgs = [_msg("user", "b q1", 3.0), _msg("assistant", "b a1", 4.0)]

        cur_ctx_b = ctx_b1
        if mode == "reloaded":
            env.unload(ctx_b1)
            pkg_b2 = pkg_a if shared_load else env.fresh_pkg()
            _, cur_ctx_b = env.register(pkg=pkg_b2, manager=ctx_b1._manager)
        with env.draining(proto_b1, ctx_b1) if mode == "draining" else nullcontext():
            cur_ctx_b.hooks["post_llm_call"](
                session_id="mgr-b-sess",
                conversation_id="mgr-b-sess",
                platform="cli",
                conversation_history=deepcopy(b_msgs),
            )

        b_rows = env.session_rows("mgr-b-sess")
        assert len(b_rows) == (0 if shared_load else 2)
        clone_a.shutdown()
        env.unload(ctx_a)
        env.unload(cur_ctx_b)
        if env.is_branch:
            _assert_handles_closed_and_no_recreate(
                env,
                lambda: cur_ctx_b.hooks["post_llm_call"](
                    session_id="mgr-b-sess",
                    conversation_id="mgr-b-sess",
                    platform="cli",
                    conversation_history=deepcopy(b_msgs) + [_msg("user", "late", 5.0)],
                ),
            )
        return {"b_rows": b_rows}

    _run_differential(diff_trees, monkeypatch, f"r13-item2-two-mgr-diff-sess-{mode}-{shared_load}", scenario, exact=True)


@pytest.mark.parametrize("reload_mode", ["fresh-import", "same-module"])
def test_r13_item3_two_managers_different_profiles_reusing_session_id_unset_home(diff_trees, monkeypatch, reload_mode):
    """Manager B reloading with manager.home_path=None on profile B never writes into live profile A's DB."""
    def scenario(env: _Env):
        home_a = env.root / "prof-a"
        home_b = env.root / "prof-b"
        home_a.mkdir(parents=True, exist_ok=True)
        home_b.mkdir(parents=True, exist_ok=True)
        cur_home = [home_a]
        env.monkeypatch.setattr(sys.modules["hermes_cli.config"], "get_hermes_home", lambda: cur_home[0])

        pkg_a = env.fresh_pkg()
        proto_a, ctx_a = env.register(pkg=pkg_a, profile_scoped=False)
        clone_a = proto_a.clone_for_agent()
        clone_a.on_session_start("shared-sid", platform="cli")
        clone_a.ingest([_msg("user", "prof-a q1", 1.0), _msg("assistant", "prof-a a1", 2.0)])

        cur_home[0] = home_b
        pkg_b1 = env.fresh_pkg() if reload_mode == "fresh-import" else pkg_a
        _, ctx_b1 = env.register(pkg=pkg_b1, profile_scoped=False)
        env.unload(ctx_b1)
        pkg_b2 = env.fresh_pkg() if reload_mode == "fresh-import" else pkg_a
        _, ctx_b2 = env.register(pkg=pkg_b2, manager=ctx_b1._manager, profile_scoped=False)
        assert ctx_b2._manager.home_path is None

        ctx_b2.hooks["post_llm_call"](
            session_id="shared-sid",
            conversation_id="shared-sid",
            platform="cli",
            conversation_history=[_msg("user", "prof-b q1", 3.0), _msg("assistant", "prof-b a1", 4.0)],
        )
        rows_a = env.rows(home_a / "lcm.db")
        rows_b = env.rows(home_b / "lcm.db")
        expected_a, expected_b = [
            [("shared-sid", "shared-sid", "user", f"{profile} q1"),
             ("shared-sid", "shared-sid", "assistant", f"{profile} a1")]
            for profile in ("prof-a", "prof-b")
        ]
        if not env.is_branch and reload_mode == "same-module":
            # Main's module-local map sends B's rows to A. Pin the divergence,
            # never require the candidate to reproduce that profile leak.
            assert (rows_a, rows_b) == (expected_a + expected_b, [])
        else:
            assert (rows_a, rows_b) == (expected_a, expected_b)

        env.unload(ctx_a)
        env.unload(ctx_b2)
        if env.is_branch:
            assert _open_engine_connections(env) == []
            (home_a / "lcm.db").unlink()
            (home_b / "lcm.db").unlink()
        return rows_a + rows_b

    _run_differential(diff_trees, monkeypatch, f"r13-item3-two-profiles-unset-home-{reload_mode}", scenario, exact=True)


@pytest.mark.parametrize("mode", [
    "same-module-reload", "inflight-disable-no-reload", "fresh-import-reload", "inflight-same-name",
    "inflight-then-same-name", "draining", "sibling-gap", "sibling-draining", "sibling-reload",
    "hook-gap", "hook-draining", "hook-reload",
])
def test_r13_item4_cli_branch_three_turns_no_cross_session_duplication(diff_trees, monkeypatch, mode):
    """CLI /branch from A to R matches main across 3 turns without cross-session duplicate rows."""
    def scenario(env: _Env):
        proto1, ctx1 = env.register()
        e = proto1.clone_for_agent()
        e.on_session_start("A", platform="cli")
        seed = [
            _msg("user", "A q0", 1.0),
            _msg("assistant", "A a0", 2.0),
            _msg("user", "A q1", 3.0),
            _msg("assistant", "A a1", 4.0),
        ]
        e.ingest(deepcopy(seed))
        env.init_state_db(
            [("A", "cli", None, 1.0, None, None), ("R", "cli", "A", 4.5, None, None)],
            [("R", m["role"], m["content"], m["timestamp"], None) for m in seed],
        )

        e.on_session_reset()
        env.bind(e, "R")

        cur_ctx = ctx1
        draining_proto, draining_ctx = proto1, ctx1
        if mode.startswith(("sibling-", "hook-")):
            other, cur_ctx = env.register()
            if mode.startswith("hook-"):
                draining_proto, draining_ctx = other, cur_ctx
            if not mode.endswith("draining"):
                env.unload(draining_ctx)
            if mode.endswith("reload"):
                _, reloaded = env.register(manager=draining_ctx._manager)
                if mode == "hook-reload":
                    cur_ctx = reloaded
        elif mode == "same-module-reload":
            env.unload(ctx1)
            if env.is_branch:
                _, cur_ctx = env.register(manager=ctx1._manager)
        elif mode == "fresh-import-reload":
            env.unload(ctx1)
            _, cur_ctx = env.register(pkg=env.fresh_pkg(), manager=ctx1._manager)

        def turns(cur_ctx):
            history = deepcopy(seed)
            checkpoints = {}
            for turn_idx in range(3):
                u = history + [_msg("user", f"R q{turn_idx + 2}", float(10 + 2 * turn_idx))]
                if turn_idx == 0 or mode != "inflight-then-same-name":
                    e.should_compress_preflight(deepcopy(u))
                t = u + [_msg("assistant", f"R a{turn_idx + 2}", float(11 + 2 * turn_idx))]
                with closing(sqlite3.connect(env.state_db)) as db, db:
                    db.execute(
                        "INSERT INTO messages (session_id, role, content, timestamp, message_uid) VALUES ('R', 'assistant', ?, ?, NULL)",
                        (t[-1]["content"], t[-1]["timestamp"]),
                    )
                if mode.startswith("inflight-") and turn_idx == 0:
                    er = importlib.import_module(env.pkg.__name__ + ".engine_registry")
                    orig_resolve = er.resolve_active_lcm_engine
                    entered, release = threading.Event(), threading.Event()

                    def pausing_resolve(*args, **kwargs):
                        if kwargs.get("session_id") == "R" and not entered.is_set():
                            entered.set()
                            assert release.wait(5)
                        return orig_resolve(*args, **kwargs)

                    er.resolve_active_lcm_engine = pausing_resolve
                    try:
                        with ThreadPoolExecutor(max_workers=1) as pool:
                            fut = pool.submit(
                                cur_ctx.hooks["post_llm_call"],
                                session_id="R",
                                platform="cli",
                                conversation_history=deepcopy(t),
                            )
                            assert entered.wait(5)
                            env.unload(ctx1)
                            if mode == "inflight-same-name":
                                _, cur_ctx = env.register(pkg=env.reimport(), manager=ctx1._manager)
                            release.set()
                            fut.result(timeout=5)
                            if mode == "inflight-then-same-name":
                                _, cur_ctx = env.register(pkg=env.reimport(), manager=ctx1._manager)
                    finally:
                        er.resolve_active_lcm_engine = orig_resolve
                else:
                    cur_ctx.hooks["post_llm_call"](
                        session_id="R",
                        platform="cli",
                        conversation_history=deepcopy(t),
                    )
                history = t
                checkpoints[f"turn{turn_idx + 1}"] = env.rows()

            e.on_session_end("R", deepcopy(history))
            checkpoints["end"] = env.rows()
            return checkpoints, history

        with env.draining(draining_proto, draining_ctx) if mode.endswith("draining") else nullcontext():
            checkpoints, history = turns(cur_ctx)
        for ctx in env.ctxs:
            env.unload(ctx)
        if mode.startswith(("sibling-", "hook-")) or mode == "draining":
            assert len(checkpoints["end"]) == 9
        if mode == "inflight-then-same-name":
            assert len(checkpoints["turn1"]) == 5
            assert len(checkpoints["turn2"]) == 13
        _assert_handles_closed_and_no_recreate(env, lambda: e.on_session_end("R", deepcopy(history)))
        return checkpoints

    _run_differential(diff_trees, monkeypatch, f"r13-item4-cli-branch-{mode}", scenario, exact=True)
