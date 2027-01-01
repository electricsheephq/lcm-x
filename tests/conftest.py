"""Test configuration for hermes-lcm plugin tests.

Patches the plugin modules so they can be imported both as a package
(relative imports during plugin loading) and directly during testing.
"""
import hashlib
import fnmatch
import os
import sys
import threading
import time
import importlib.util
from datetime import datetime, timezone
from pathlib import Path

from tests.phase0_hygiene import product_env_keys

_IMPORT_FAILURES = {}
pytest_plugins = ["tests.diag_1753_capture", "tests.date_settings"]
# Measured with/without the CI host stub: only engine needs agent.context_engine.
# Allow that missing host dependency, never arbitrary errors in engine itself.
_OPTIONAL_HOST_IMPORTS = {"hermes_lcm.engine": {"agent", "agent.context_engine"}}

# A new store takes the time zone of the machine (#3280). The suite runs in UTC wherever it runs, as in CI; this also
# reaches child processes and the plugin copies that some tests load under another name.
if hasattr(time, "tzset"):
    os.environ["TZ"] = "UTC"
    time.tzset()

# Make the repo root importable (for agent.context_engine etc.)
repo_root = str(Path(__file__).resolve().parent.parent.parent.parent)
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

# Hermes has a tools package. This checkout's tools.py would hide it.
if _host_src := os.environ.get("LCM_REAL_HERMES_SRC"):
    _host_tools = Path(_host_src) / "tools" / "__init__.py"
    if _host_tools.is_file() and "tools" not in sys.modules:
        _host_spec = importlib.util.spec_from_file_location(
            "tools", _host_tools, submodule_search_locations=[str(_host_tools.parent)])
        sys.modules["tools"] = importlib.util.module_from_spec(_host_spec)
        _host_spec.loader.exec_module(sys.modules["tools"])

# Register the plugin directory as a proper package
plugin_dir = Path(__file__).resolve().parent.parent
pkg_name = "hermes_lcm"

if pkg_name not in sys.modules:
    spec = importlib.util.spec_from_file_location(
        pkg_name,
        str(plugin_dir / "__init__.py"),
        submodule_search_locations=[str(plugin_dir)],
    )
    mod = importlib.util.module_from_spec(spec)
    mod.__path__ = [str(plugin_dir)]
    mod.__package__ = pkg_name
    sys.modules[pkg_name] = mod
    # Don't exec the module (it tries to register with ctx)
    # Just make submodules importable

    # Register each submodule
    for py_file in plugin_dir.glob("*.py"):
        if py_file.name == "__init__.py":
            continue
        sub_name = f"{pkg_name}.{py_file.stem}"
        if sub_name not in sys.modules:
            # A plain module spec: its parent is the package, matching __package__ below (a
            # submodule_search_locations spec made each module a package and warned on every relative import).
            sub_spec = importlib.util.spec_from_file_location(sub_name, str(py_file))
            sub_mod = importlib.util.module_from_spec(sub_spec)
            sub_mod.__package__ = pkg_name
            sys.modules[sub_name] = sub_mod
            setattr(mod, py_file.stem, sub_mod)
            try:
                sub_spec.loader.exec_module(sub_mod)
            except Exception as exc:
                _IMPORT_FAILURES[sub_name] = exc
                sys.modules.pop(sub_name, None)
                delattr(mod, py_file.stem)


def load_cli():
    script = Path(__file__).resolve().parents[1] / "scripts" / "lcm_longmemeval.py"
    spec = importlib.util.spec_from_file_location("lcm_longmemeval_test_cli", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


import pytest  # noqa: E402

from tests.leftover_guard import nothing_left_behind  # noqa: E402


# These tests isolate a particular pass, budget, or cut measured before background preparation.
# Keep that input stable without changing explicit arguments. Other files (including new tests and
# shipped-default invariants) get the real constructor. Ask for shipped_defaults inside a historical file.
_FOREGROUND_CASES = {
    "test_outage_catchup", "test_issue_3802_cut_after_undo", "test_issue_3802_known_by_id", "test_prepared_piece_ends",
    "test_issue_1162_rootcause", "test_issue_1162_reply_put_back", "test_issue_1250_port_interactions",
    "test_issue_1511_cold_later_stamp", "test_issue_1805_retired_proof_restore",
    "test_issue_3061_repeated_remainder", "test_issue_3211_stuck_window_reset",
    "test_issue_3450_merge_and_leaf_take_turns", "test_issue_3574_words_behind_a_marker",
    "test_issue_3761_result_stored_twice", "test_stub_exit_head_restore",
    "test_787_slice1_background_leaf_prep", "test_depth_catchup",
    "test_depth_target_ratio", "test_hidden_rows_get_a_summary",
    "test_issue_1116_stub_first_exit_commit_proof", "test_issue_1286_joined_summary",
    "test_issue_1409_background_previews", "test_issue_2055_emission_pipeline",
    "test_issue_2055_emission_restart", "test_issue_2110_no_proof_quoted_scaffold",
    "test_issue_2854_summaries_fit_the_room", "test_issue_2877_cumulative_notice",
    "test_issue_3081_cover_note_lifecycle", "test_issue_3405_merge_prep_process_bound",
    "test_issue_3516_previews_in_the_turn", "test_issue_671_stub_first_exit",
    "test_issue_904_hidden_only_no_growth", "test_lcm_engine_compaction",
    "test_port_2851_guards_depth_target", "test_port_depth_uid_fallback",
    "test_prep_preserved_context", "test_prep_to_depth_target",
    "test_prepared_merges_pass_side", "test_prepared_merges_with_depth_target",
    "test_prepared_merges_worker", "test_prepared_pieces_joined_rows",
    "test_prepared_refusal_detail", "test_promote_before_condensation",
    "test_refused_compaction_rollback", "test_summary_coverage_line",
    "test_summary_input_stamps", "test_summary_prompt_v4",
    "test_typed_compress_on_prepared_leaves",
}


@pytest.fixture
def shipped_defaults():
    """Use the product defaults even in a file with historical pass fixtures."""


@pytest.fixture(autouse=True)
def _foreground_cases(request, monkeypatch):
    if request.node.path.stem not in _FOREGROUND_CASES or "shipped_defaults" in request.fixturenames:
        return
    from hermes_lcm.config import LCMConfig
    from tests.harness.engine import FOREGROUND_DEFAULTS

    init = LCMConfig.__init__
    names = init.__code__.co_varnames[1:init.__code__.co_argcount]

    def foreground(self, *args, **kwargs):
        for name, value in FOREGROUND_DEFAULTS.items():
            if name not in names[:len(args)]:
                kwargs.setdefault(name, value)
        init(self, *args, **kwargs)

    monkeypatch.setattr(LCMConfig, "__init__", foreground)


# pytest sets up the fixtures of this file in the order of their names, so these two come first and end last.
@pytest.fixture(autouse=True, scope="module")
def _a_file_leaves_nothing_replaced(request):
    with nothing_left_behind(request.node.path.name):
        yield


@pytest.fixture(autouse=True)
def _a_test_leaves_nothing_replaced(request):
    with nothing_left_behind(request.node.path.name):
        yield


def _real_host_environment_changes(before, after):
    """Report host-control leaks without exposing environment values."""
    return [
        f"{key} {'added' if key not in before else 'removed' if key not in after else 'changed'}"
        for key in sorted(before.keys() | after.keys())
        if key.startswith("LCM_REAL_") and before.get(key) != after.get(key)
    ]


@pytest.fixture(autouse=True)
def _check_real_host_environment(request):
    before = dict(os.environ)
    yield
    changes = _real_host_environment_changes(before, dict(os.environ))
    if changes:
        pytest.fail(f"{request.node.nodeid} leaked host environment: {', '.join(changes)}")


@pytest.fixture
def fixed_sqlite(monkeypatch):
    """Run as on an SQLite without the WAL-reset bug (#1085), whatever this Python links.

    For tests that replace ``sqlite3.connect``, look at the connection's class or compare its statements.
    test_issue_1085_held_checkpoints.py covers the other case.
    """
    from hermes_lcm import db_bootstrap

    monkeypatch.setattr(db_bootstrap, "sqlite_wal_reset_affected", lambda: False)


@pytest.fixture
def no_look_past_late_messages(monkeypatch):
    """#1162: a pass takes the summarised part out of the list, though a message in it was stored late. Without that look the
    chat needs the ways behind it, and the tests that ask for this fixture are about those."""
    from functools import partialmethod

    from hermes_lcm.engine import LCMEngine

    monkeypatch.setattr(LCMEngine, "_committed_replay_drops", partialmethod(LCMEngine._committed_replay_drops, tries=0))


@pytest.fixture
def rollup_clock(monkeypatch):
    from hermes_lcm import rollup_builder, rollup_store

    # Friday: three- and four-day-old leaves are in the still-open ISO week.
    clock = [datetime(2026, 7, 17, 12, tzinfo=timezone.utc)]

    class FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return clock[0].astimezone(tz)

    monkeypatch.setattr(rollup_builder, "datetime", FrozenDateTime)
    monkeypatch.setattr(rollup_store, "datetime", FrozenDateTime)
    return clock


@pytest.fixture
def no_native_compaction_setting(monkeypatch):
    """These doctor checks describe a host without the optional OpenAI setting, even after a plugin registration."""
    from hermes_lcm import native_compaction

    monkeypatch.setattr(native_compaction, "_host_setting", lambda: "")


@pytest.fixture
def local_token_estimate(monkeypatch):
    """The input was sized with LCM-X's counter. Keep the host's rough count from moving the cut."""
    from hermes_lcm import engine, survival_fit

    monkeypatch.setattr(survival_fit, "_host_estimate", lambda messages: None)
    monkeypatch.setattr(engine, "_host_estimate", survival_fit._host_estimate)


@pytest.fixture(autouse=True)
def _new_stores_count_in_utc(monkeypatch):
    """#3280: a test that sets LCM_SUMMARY_TIME_ZONE or a Hermes stand-in means the older switch, not a new store's own
    zone. test_issue_3280_own_day.py puts the real ``host_zone`` back."""
    from hermes_lcm import rollup_periods

    monkeypatch.setattr(rollup_periods, "host_zone", lambda config: ("UTC", "this machine"))


@pytest.fixture
def older_rollup_store(monkeypatch):
    """Treat every store as one that had rollup tables before new stores began to build from first-level summaries."""
    from hermes_lcm.rollup_store import RollupStore

    monkeypatch.setattr(RollupStore, "resolve_first_level", lambda store, config: config)


@pytest.fixture(params=[False, pytest.param(True, marks=pytest.mark.latency, id="latency")], ids=["correctness", "latency"])
def latency_check(request):
    """Keep correctness in PR CI; enable elapsed bounds only in the nightly cell."""
    return request.param


def pytest_report_header(config):
    return [
        f"LCM import failure: {name}: {type(exc).__name__}: {exc}"
        for name, exc in sorted(_IMPORT_FAILURES.items())
    ]


def pytest_sessionstart(session):
    if os.environ.get("LCM_D1_AUDIT", "scoped") not in {"scoped", "all"}:
        raise pytest.UsageError("LCM_D1_AUDIT must be scoped or all")
    unexpected = [
        name for name, exc in _IMPORT_FAILURES.items()
        if not (
            isinstance(exc, ModuleNotFoundError)
            and exc.name in _OPTIONAL_HOST_IMPORTS.get(name, ())
        )
    ]
    if unexpected:
        raise pytest.UsageError("Unexpected plugin import failures:\n" + "\n".join(pytest_report_header(None)))


@pytest.fixture(autouse=True)
def _isolate_product_environment(monkeypatch, request, tmp_path_factory):
    for key in product_env_keys(plugin_dir).union(k for k in os.environ if k.endswith("_BASE_URL")):
        monkeypatch.delenv(key, raising=False)
    # A unique, not-yet-created home per test; requesting tmp_path here would create ~7,600 directories.
    test_id = hashlib.sha1(request.node.nodeid.encode()).hexdigest()[:16]
    base = tmp_path_factory.getbasetemp()
    monkeypatch.setenv("HERMES_HOME", str(base / "hermes-home" / test_id))
    # HOME as well: a fallback to ~ (Path.home(), expanduser) must never reach the runner's real home. Not created,
    # like HERMES_HOME; a test that needs a real home directory sets its own.
    monkeypatch.setenv("HOME", str(base / "home" / test_id))


@pytest.fixture(autouse=True)
def _host_aux_client_resolves_through_sys_modules(monkeypatch):
    """Tests fake the host with monkeypatch.setitem(sys.modules, "agent.auxiliary_client", ...). The product reads it
    with ``from agent import auxiliary_client``, which prefers an ``auxiliary_client`` attribute that an earlier test's
    real import left on the ``agent`` package, so that fake was ignored depending on test order (test_issue_605's
    test_c_a_full_window_deadline_... under worksteal). Dropping the attribute makes the lookup fall back to sys.modules."""
    package = sys.modules.get("agent")
    if package is not None:
        monkeypatch.delattr(package, "auxiliary_client", raising=False)


@pytest.fixture(autouse=True)
def _no_pause_of_larger_summaries():
    """#3081: a larger summary request that fails pauses them for the whole process, so for later tests too."""
    escalation = sys.modules.get("hermes_lcm.escalation")
    if escalation is not None:
        escalation.larger_input_paused_until.clear()


@pytest.fixture(autouse=True)
def _no_pace_of_earlier_tests():
    """The process keeps what a chat has learned about the pace of its summary model, so for later tests too."""
    escalation = sys.modules.get("hermes_lcm.escalation")
    if escalation is not None:
        escalation._kept_estimates.clear()


@pytest.fixture(autouse=True)
def _no_preparation_worker_outlives_its_test():
    """A test's own ``_LeafPrep`` starts a worker that would sleep until the process ends: hundreds of threads per run."""
    def end():
        if threading.current_thread().name == "lcm-leaf-prep":
            raise SystemExit
        return []

    ours = getattr(sys.modules.get("hermes_lcm.leaf_prep"), "_LEAF_PREP", None)
    yield
    report = threading.excepthook  # pytest's own also reports a thread that was asked to end
    for thread in threading.enumerate():
        prep = getattr(getattr(thread, "_target", None), "__self__", None) if thread.name == "lcm-leaf-prep" else None
        if prep is not None and ours is not None and prep is not ours:
            with pytest.MonkeyPatch.context() as patch:  # taken back: a plugin copy under another name serves several tests
                patch.setattr(threading, "excepthook", lambda args: args.exc_type is SystemExit or report(args))
                patch.setattr(prep, "_jobs_due", end)
                with prep._condition:
                    prep._condition.notify_all()
                thread.join(5)


_MAINTENANCE_SCHEDULERS = ("_ROLLUP_MAINTENANCE_SCHEDULER", "_EMBEDDING_MAINTENANCE_SCHEDULER")


def _wait_scheduler_idle(scheduler, timeout: float) -> bool:
    import time

    deadline = time.monotonic() + timeout
    with scheduler._condition:
        # The same background work the scheduler's own drain() waits for: deferred jobs are promoted
        # once the active one finishes. Exclusive keys belong to the test's own synchronous rebuilds.
        def busy():
            return (scheduler._queued_keys or scheduler._deferred_jobs or scheduler._active_keys
                    or scheduler._follow_up_key)

        while busy() and time.monotonic() < deadline:
            scheduler._condition.wait(max(0.0, deadline - time.monotonic()))
        return not busy()


@pytest.fixture(autouse=True)
def _isolate_embedding_process_state(request):
    """Keep process caches and model preparation inside the test that owns them."""
    if "tmp_path" in request.fixturenames:
        # Set tmp_path up first so it is torn down last: tmp_path_retention_policy=failed deletes a
        # passing test's directory at its teardown, which must follow the model-preparation and
        # background-maintenance drains below, not precede them.
        request.getfixturevalue("tmp_path")
    with pytest.MonkeyPatch.context() as patch:
        provider = sys.modules.get("hermes_lcm.embedding_provider")
        maintenance = sys.modules.get("hermes_lcm.embedding_maintenance")
        engine = sys.modules.get("hermes_lcm.engine")
        retrieval = sys.modules.get("hermes_lcm.retrieval_core")
        # These caches are keyed by database path. tmp_path_retention_policy=failed deletes a
        # passing test's tmp_path, so a later test can be handed the same path again.
        if engine is not None:
            patch.setattr(engine, "_EMBEDDING_SCHEMA_READY", set())
        if retrieval is not None:
            retrieval._reset_vector_store_pool()
        if provider is not None:
            patch.setattr(provider, "_FASTEMBED_MODELS", {})
            patch.setattr(provider, "_FASTEMBED_BUILD_LOCKS", {})
        if maintenance is not None:
            # Keep the original objects so imports and other retained references
            # see the reset even when a test temporarily patches a module attribute.
            registration_state = (
                maintenance._CLOUD_REGISTRATION_HOLDS,
                maintenance._CLOUD_REGISTRATION_SUMMARY_FAILED,
                maintenance._CLOUD_ACTIVE_SETUPS,
                maintenance._CLOUD_SETUP_CHANGE_WARNED,
                maintenance._LAST_PASS,
                maintenance._FAILURES,
                maintenance._FAILURE_WARNED,
                maintenance._CLOUD_NO_PROGRESS_UNTIL,
                maintenance._CLOUD_UNCERTAIN_RETRY_AT,
                maintenance._CLOUD_REJECTED_UNTIL,
            )
            with maintenance._STATE_LOCK:
                for state in registration_state:
                    state.clear()
            patch.setattr(maintenance, "_PREPARE", {})
            patch.setattr(maintenance, "_PREPARE_RETRY", {}, raising=False)
            patch.setattr(maintenance, "_PREPARE_READY", {})
            patch.setattr(maintenance, "_PREPARE_THREAD", None)
            if request.node.path.name != "test_issue_1586_local_precursor.py":
                patch.setattr(maintenance, "start_local_model_prepare", lambda *_a, **_k: False)
        yield
        try:
            thread = getattr(maintenance, "_PREPARE_THREAD", None)
            if thread is not None:
                thread.join(5)
                assert not thread.is_alive(), "model preparation outlived its test"
        finally:
            if maintenance is not None:
                with maintenance._STATE_LOCK:
                    for state in registration_state:
                        state.clear()


@pytest.fixture(autouse=True)
def _isolate_configured_store_names(monkeypatch):
    """A test's configured filenames belong to that test's synthetic profiles."""
    bootstrap = sys.modules.get("hermes_lcm.db_bootstrap")
    if bootstrap is not None:
        monkeypatch.setattr(bootstrap, "_configured_store_names", set())


@pytest.fixture(autouse=True)
def _drain_background_maintenance(monkeypatch, _isolate_embedding_process_state, _isolate_configured_store_names):
    """#1013 part B: temporal rollups are on by default, and their worker is process-wide.

    A job a test schedules must finish inside that test, while its fakes are still installed;
    otherwise it runs during a later test and calls that test's monkeypatched provider.
    """
    yield
    try:
        schedulers = sys.modules.get("hermes_lcm.maintenance_scheduler")
        for name in _MAINTENANCE_SCHEDULERS:
            scheduler = getattr(schedulers, name, None)
            if scheduler is not None and not _wait_scheduler_idle(scheduler, timeout=30.0):
                # Fail closed: a job still running here would call a later test's fakes.
                pytest.fail(f"{name} still had background work 30 s after the test ended")
    finally:
        _drain_fts_workers()


def _drain_fts_workers():
    """#2711: FTS workers reopen their pinned database path. Drain them before tmp_path
    teardown deletes it, because pytest can give the same truncated path to the next cell.
    Join only live workers: some tests patch Thread.join to police their own code."""
    bootstrap = sys.modules.get("hermes_lcm.db_bootstrap")
    if bootstrap is None:
        return
    registries = ((bootstrap._integrity_scan_lock, bootstrap._integrity_scan_threads),
                  (bootstrap._stem_lock, bootstrap._stem_threads))
    for lock, registry in registries:
        with lock:
            live = [thread for thread in registry.values() if thread.is_alive()]
        for thread in live:
            if hasattr(thread, "lcm_stop"):  # a due index check may wait for a quiet time (#4119)
                thread.lcm_stop.set()
            thread.join(30.0)
    for lock, registry in registries:
        with lock:
            if any(thread.is_alive() for thread in registry.values()):
                pytest.fail("FTS background work outlived its test after a 30 s drain")


D1_MODULES = ("test_2293_*.py", "invariants/test_2293_*.py", "test_issue_2042_*.py",
              "invariants/test_issue_1628_rewind_rescan.py")


@pytest.fixture(autouse=True)
def _message_store_callbacks(monkeypatch, request):
    """D1 scopes admission coverage; all restores the full-suite audit."""
    try:
        # Resolve the directory, not the file, so a symlinked test file keeps its own name.
        module = Path(os.path.realpath(request.node.path.parent), request.node.path.name).relative_to(
            plugin_dir / "tests").as_posix()
    except ValueError:
        module = ""  # External tests never belong to a D1 module.
    if os.environ.get("LCM_D1_AUDIT", "scoped") != "all" and not any(
            fnmatch.fnmatchcase(module, pattern) for pattern in D1_MODULES):
        yield
        return
    from tests.message_store_callback_audit import CALLS, install
    start = len(CALLS)
    restore = install(monkeypatch)
    try:
        yield
    finally:
        restore()
    assert not [call for call in CALLS[start:] if call[1]], CALLS[start:]


@pytest.fixture(autouse=True)
def _prelock_recording_oracle(monkeypatch, request):
    if request.node.path.name not in {"test_2293_prelock.py", "test_2293_prelock_probes.py"}:
        yield
        return
    if request.node.name == "test_p3_same_connection_write_by_another_thread_is_caught":
        yield
        return  # threaded by design; production detection is the oracle here
    from contextlib import contextmanager
    from hermes_lcm.store import MessageStore
    from tests.prelock_instrument import install_oracle_hooks, recording_prelock
    install_oracle_hooks(monkeypatch)
    original = MessageStore.ingest_atomic
    failures = []

    @contextmanager
    def recorded(store, **kwargs):
        with original(store, **kwargs) as timing:
            import threading
            if threading.active_count() > 1:
                # xdist workers have a receiver thread, and the full suite can
                # have maintenance threads. Run their product assertions without
                # callbacks; the two clean serial pinned runs supply the oracle.
                if ("prelock_oracle", "threaded-no-callback") not in request.node.user_properties:
                    request.node.user_properties.append(("prelock_oracle", "threaded-no-callback"))
                yield timing
                return
            try:
                with recording_prelock(store):
                    yield timing
            except AssertionError as exc:
                failures.append(exc)  # ingest may swallow this; teardown must still gate
                raise
    monkeypatch.setattr(MessageStore, "ingest_atomic", recorded)
    yield
    assert not failures, failures
