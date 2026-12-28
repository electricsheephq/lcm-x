"""A plugin reload keeps one exit hook, one scheduler generation and one local-model cache (#2230)."""
import atexit
import importlib
import importlib.util
import sys
import threading
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _probe_package(name: str) -> None:
    package = types.ModuleType(name)
    package.__path__ = [str(REPO)]
    package.__package__ = name
    sys.modules[name] = package


def _drop(name: str) -> None:
    for module in list(sys.modules):
        if module == name or module.startswith(name + "."):
            sys.modules.pop(name, None)


def test_reload_keeps_one_exit_hook_and_one_scheduler_generation(monkeypatch):
    pkg = "lcm_reload_probe_scheduler"
    registered = []
    real_register = atexit.register

    def record(fn, *args, **kwargs):
        registered.append(fn)
        return real_register(fn, *args, **kwargs)

    monkeypatch.setattr(atexit, "register", record)
    _probe_package(pkg)
    try:
        first = importlib.import_module(f"{pkg}.maintenance_scheduler")
        first_workers = [
            first._ROLLUP_MAINTENANCE_SCHEDULER,
            first._HOST_ROW_RECOVERY_SCHEDULER,
            first._EMBEDDING_MAINTENANCE_SCHEDULER,
        ]
        hooked = len(registered)
        second = importlib.reload(first)
        assert len(registered) == hooked
        assert all(scheduler._closed for scheduler in first_workers)
        assert not any(scheduler._closed for scheduler in (
            second._ROLLUP_MAINTENANCE_SCHEDULER,
            second._HOST_ROW_RECOVERY_SCHEDULER,
            second._EMBEDDING_MAINTENANCE_SCHEDULER,
        ))
        slot = getattr(sys, "hermes_lcm_x_maintenance_slots")[pkg]
        assert slot["schedulers"] == [
            second._ROLLUP_MAINTENANCE_SCHEDULER,
            second._HOST_ROW_RECOVERY_SCHEDULER,
            second._EMBEDDING_MAINTENANCE_SCHEDULER,
        ]
        assert slot["tails"] is second._flush_pending_tails_at_exit
    finally:
        _drop(pkg)
        getattr(sys, "hermes_lcm_x_maintenance_slots", {}).pop(pkg, None)
        for fn in registered:
            atexit.unregister(fn)


def test_unload_releases_an_idle_engine_and_defers_a_busy_one():
    pkg = "lcm_reload_probe_init"
    spec = importlib.util.spec_from_file_location(
        pkg, str(REPO / "__init__.py"), submodule_search_locations=[str(REPO)])
    plugin = importlib.util.module_from_spec(spec)
    sys.modules[pkg] = plugin
    try:
        spec.loader.exec_module(plugin)

        class FakeEngine:
            def __init__(self, inflight: int):
                self._compaction_gate = threading.Lock()
                self._compaction_inflight = inflight
                self._sqlite_close_after_pass = False
                self.closed = 0

            def shutdown(self):
                self.closed += 1

        idle = FakeEngine(inflight=0)
        assert plugin.release_idle_sqlite(idle, 0.01) is True
        assert idle.closed == 1

        busy = FakeEngine(inflight=1)
        assert plugin.release_idle_sqlite(busy, 0.01) is True
        assert busy.closed == 0
        assert busy._sqlite_close_after_pass is True
    finally:
        _drop(pkg)


def test_registered_unload_callback_releases_an_idle_engine(tmp_path, monkeypatch):
    from tests.test_issue_622_slow_load import _Ctx, _Manager, _install_host, _load_plugin

    home = tmp_path / "hermes-home"
    home.mkdir()
    _install_host(monkeypatch, home)
    monkeypatch.setenv("LCM_DATABASE_PATH", str(tmp_path / "unload.db"))
    monkeypatch.setenv("LCM_EMBEDDINGS_ENABLED", "false")
    monkeypatch.setenv("LCM_TEMPORAL_ROLLUPS_ENABLED", "false")
    pkg = "lcm_reload_probe_register"
    module = _load_plugin(pkg)

    class Ctx(_Ctx):
        def __init__(self, manager):
            super().__init__(manager)
            self.unload_callbacks = []

        def on_unload(self, callback):
            self.unload_callbacks.append(callback)

    ctx = Ctx(_Manager())
    try:
        module.register(ctx)
        engine = ctx.offered
        assert engine is not None
        assert len(ctx.unload_callbacks) == 1
        assert not engine._stable_use_closed
        ctx.unload_callbacks[0]()
        assert engine._stable_use_closed
    finally:
        if getattr(ctx, "offered", None) is not None and not ctx.offered._stable_use_closed:
            ctx.offered.shutdown()
        _drop(pkg)
        for attr in ("hermes_lcm_x_maintenance_slots", "hermes_lcm_x_leaf_preps",
                     "hermes_lcm_x_fastembed_caches"):
            getattr(sys, attr, {}).pop(pkg, None)


def test_local_model_cache_survives_a_reload_and_is_per_profile(tmp_path):
    pkg = "lcm_reload_probe_models"
    _probe_package(pkg)
    try:
        providers = importlib.import_module(f"{pkg}.embedding_provider")
        cache = providers._FASTEMBED_MODELS
        reloaded = importlib.reload(providers)
        assert reloaded._FASTEMBED_MODELS is cache

        one = reloaded.FastembedProvider("fixture-local", cache_dir=tmp_path, profile=str(tmp_path / "one"))
        two = reloaded.FastembedProvider("fixture-local", cache_dir=tmp_path, profile=str(tmp_path / "two"))
        assert one._model_cache_key() != two._model_cache_key()
        assert one._cache_key() == two._cache_key()
    finally:
        _drop(pkg)
        getattr(sys, "hermes_lcm_x_fastembed_caches", {}).pop(pkg, None)
