"""Cloud registration and catch-up through the background worker, offline."""

import json
import logging
import sqlite3
from contextlib import closing
from dataclasses import replace
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import hermes_lcm
from hermes_lcm import command, diagnostics, embedding_maintenance as maintenance, embedding_provider, maintenance_scheduler, tools
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryNode
from hermes_lcm.engine import LCMEngine
from hermes_lcm.vector_store import VectorStore
from tests.behaviour.voyage_stub import FailureRule, FakeClock, VoyageStub
from tests.test_issue_622_slow_load import _Ctx, _install_host, _Manager

MODEL_A = "voyage-4-lite"
MODEL_B = "voyage-context-3"


@pytest.fixture(autouse=True)
def maintenance_stop_event(monkeypatch):
    stop = Event()
    monkeypatch.setattr(maintenance, "_STOP_EMBEDDING_MAINTENANCE", stop)
    # Quiesce sets the scheduler's imported reference to the worker's stop event.
    monkeypatch.setattr(maintenance_scheduler, "_STOP_EMBEDDING_MAINTENANCE", stop)


@pytest.fixture
def fresh_store(tmp_path, monkeypatch, request):
    monkeypatch.setenv("LCM_DATABASE_PATH", str(tmp_path / "embedding.db"))
    monkeypatch.setenv("LCM_EMBEDDINGS_ENABLED", "true")
    monkeypatch.setenv("LCM_EMBEDDING_PROVIDER", "voyage")
    monkeypatch.setenv("LCM_EMBEDDING_MODEL", MODEL_A)
    monkeypatch.setenv("LCM_EMBEDDING_MAX_BATCH_ITEMS", "2")
    monkeypatch.setenv("LCM_TEMPORAL_ROLLUPS_ENABLED", "false")
    if getattr(request, "param", None) == "direct":
        config = LCMConfig(database_path=str(tmp_path / "embedding.db"), embeddings_enabled=True,
                           embedding_provider="voyage", embedding_model=MODEL_A,
                           embedding_max_batch_items=2, temporal_rollups_enabled=False)
    else:
        config = LCMConfig.from_env()
    scheduler = maintenance_scheduler._RollupMaintenanceScheduler(kind="incremental embedding")
    monkeypatch.setattr(maintenance_scheduler, "_EMBEDDING_MAINTENANCE_SCHEDULER", scheduler)
    monkeypatch.setattr(maintenance_scheduler, "_EMBEDDING_EXIT_QUIESCE_REGISTERED", True)
    engine = LCMEngine(config=config, hermes_home=str(tmp_path / "home"))
    engine._ensure_storage()
    yield engine
    engine.shutdown()
    assert scheduler.quiesce(5)


def _seed(engine, start=0, stop=5):
    for i in range(start, stop):
        engine._store.append("seed", {"role": "user", "content": f"synthetic message {i}"})
        engine._dag.add_node(SummaryNode(session_id="seed", depth=0, summary=f"synthetic leaf {i}",
                                        created_at=float(i + 1), latest_at=float(i + 1)))


def _active(path):
    with closing(command._embedding_read_connection(path)) as conn:
        profiles = command._embedding_current_profile(conn), command._chunk_current_profile(conn)
        return tuple(dict(profile) if profile is not None else None for profile in profiles)


def _counts(path, profiles):
    with closing(sqlite3.connect(path)) as conn:
        return tuple(conn.execute(f"SELECT COUNT(*) FROM {table} WHERE identity_hash=?",
                                  (profile["identity_hash"],)).fetchone()[0]
                     for table, profile in zip(("lcm_embedding_vectors", "lcm_chunk_vectors"), profiles))


def _bind(engine):
    engine.on_session_start("bound-once", platform="cli", context_length=200_000)
    assert engine.drain_embedding_maintenance(10)


def _trigger(engine):
    engine._schedule_embedding_maintenance()
    assert engine.drain_embedding_maintenance(10)


def _warnings(caplog):
    return [record.getMessage() for record in caplog.records
            if record.name == maintenance.__name__ and record.levelno == logging.WARNING]


def _health_and_guidance(engine):
    health = tools._embedding_provider_health_check(engine)
    detail = health["detail"]
    return detail.get("cloud_setup") or detail["reason"], str(diagnostics.doctor_guidance_for_checks([health]))


@pytest.mark.parametrize("fresh_store", ["loaded", "direct"], indirect=True)
def test_fresh_bind_drains_both_corpora(fresh_store, caplog):
    engine = fresh_store
    _seed(engine)
    stub = VoyageStub()
    with stub.installed():
        health, guidance = _health_and_guidance(engine)
        status = "\n".join(command._embedding_maintenance_status_lines(engine))
        _bind(engine)
    path = engine._config.database_path
    profiles = _active(path)
    assert all(profiles)
    assert _counts(path, profiles) == (5, 5)
    assert sum(request.model == MODEL_A for request in stub.log) == 4
    assert sum(request.model == "voyage-context-4" for request in stub.log) == 4
    assert all("catching up" in output for output in (health, guidance, status))
    assert "The background pass handles registration." in guidance
    assert "The listed commands are only needed when automatic catch-up is off." in guidance
    assert len(_warnings(caplog)) == 1


def test_bad_key_is_held_with_no_timer_and_breaker_first(fresh_store, monkeypatch):
    engine = fresh_store
    path, config = engine._config.database_path, engine._config
    clock = FakeClock()
    monkeypatch.setattr(maintenance, "time", SimpleNamespace(monotonic=clock.now, time=clock.now))
    bad_key = VoyageStub(clock=clock.now, failures=[FailureRule(401, predicate=lambda _: True, once=False)])
    with bad_key.installed():
        outcome = maintenance.run_incremental_embedding_pass(path, config, breaker=SimpleNamespace(is_open=lambda: True))
        assert not bad_key.log
        _bind(engine)
        last, _ = maintenance.incremental_embedding_state(path)
        assert last[1].startswith("auto_register_unavailable:")
        assert engine.drain_embedding_maintenance(1)
        for _ in range(120):
            clock.advance(60)
            _trigger(engine)
        health, guidance = _health_and_guidance(engine)
        status = "\n".join(command._embedding_maintenance_status_lines(engine))
    assert outcome == "circuit_open"
    assert [request.time for request in bad_key.log] == [0, 600, 1800, 4200]
    for output in (health, guidance, status):
        assert "registration failed" in output and "Voyage embedding request failed (401)" in output
    with VoyageStub(clock=clock.now).installed() as recovered:
        clock.advance(600)
        _trigger(engine)
    assert len(recovered.log) == 2
    assert all(_active(path))


def test_model_change_and_switch_back_reuse_vectors(fresh_store, monkeypatch, caplog):
    engine = fresh_store
    path = engine._config.database_path
    _seed(engine)
    with VoyageStub().installed() as stub:
        assert "status: ready" in command._embedding_warmup_text(engine)
        _bind(engine)
        original = _active(path)
        assert _counts(path, original) == (5, 5)
        engine._config.embedding_model = MODEL_B
        caplog.clear()
        start = len(stub.log)
        _trigger(engine)
        current = _active(path)
        assert tuple(p["model_name"] for p in current) == (MODEL_B, MODEL_B)
        assert _counts(path, current) == _counts(path, original) == (5, 5)
        assert len(stub.log) - start == 7  # one shared probe, three batches per corpus
        assert len(_warnings(caplog)) == 1

        _seed(engine, 5, 6)
        # A new process has no record of observing the old pair active.
        monkeypatch.setattr(maintenance, "_CLOUD_ACTIVE_SETUPS", {})
        engine._config.embedding_model = MODEL_A
        start = len(stub.log)
        _trigger(engine)
        assert tuple(p["identity_hash"] for p in _active(path)) == tuple(p["identity_hash"] for p in original)
        assert _counts(path, original) == (6, 6)
        assert _counts(path, current) == (5, 5)
        assert len(stub.log) - start == 4  # two probes, one new document per corpus


def test_superseded_engine_stands_down(fresh_store, tmp_path, caplog):
    first = fresh_store
    path = first._config.database_path
    second = LCMEngine(config=replace(first._config, embedding_model=MODEL_B), hermes_home=str(tmp_path / "second"))
    try:
        with VoyageStub().installed() as stub:
            _bind(first)
            _bind(second)
            winning = _active(path)
            assert all(winning)
            assert tuple(p["model_name"] for p in winning) == (MODEL_B, MODEL_B)
            caplog.clear()
            requests = len(stub.log)
            _trigger(first)
            _trigger(first)
            _trigger(second)
            assert len(stub.log) == requests
            assert _active(path) == winning
            assert len(_warnings(caplog)) == 1
            health, guidance = _health_and_guidance(first)
            status = "\n".join(command._embedding_maintenance_status_lines(first))
            assert all("this process's setup differs from the store's active setup" in output
                       for output in (health, guidance, status))
            assert "Restart this process or fix its settings" in guidance
            assert "Check the embedding settings of processes that share this store." in guidance
            assert "The background pass handles registration." not in guidance
            assert "The listed commands are only needed when automatic catch-up is off." not in guidance
    finally:
        second.shutdown()


def test_partial_registration_is_retried(fresh_store, monkeypatch):
    engine = fresh_store
    path = engine._config.database_path
    clock = FakeClock()
    monkeypatch.setattr(maintenance, "time", SimpleNamespace(monotonic=clock.now, time=clock.now))
    register = VectorStore.register_profile
    failures = []

    def fail_once(store, *args, **kwargs):
        if kwargs.get("task") == "chunk" and not failures:
            failures.append(True)
            raise sqlite3.OperationalError("database is locked")
        return register(store, *args, **kwargs)

    with VoyageStub(clock=clock.now).installed() as stub:
        _seed(engine)
        _bind(engine)
        original = _active(path)
        assert _counts(path, original) == (5, 5)
        monkeypatch.setattr(VectorStore, "register_profile", fail_once)
        engine._config.embedding_model = MODEL_B
        stub.log.clear()
        _trigger(engine)
        summary, chunk = _active(path)
        assert summary["model_name"] == MODEL_B and chunk == original[1]
        assert len(stub.log) == 1
        assert _counts(path, (summary, chunk)) == (0, 5)
        _trigger(engine)
    assert _counts(path, _active(path)) == (5, 5)
    assert _counts(path, original) == (5, 5)
    assert failures == [True]


def test_mismatched_registration_is_held_and_reported(fresh_store, monkeypatch, caplog):
    engine = fresh_store
    path = engine._config.database_path
    clock = FakeClock()
    monkeypatch.setattr(maintenance, "time", SimpleNamespace(monotonic=clock.now, time=clock.now))
    monkeypatch.setattr(maintenance, "_CLOUD_REGISTRATION_HOLDS", {})
    maintenance.clear_incremental_embedding_failures(path)
    register = VectorStore.register_profile

    def write_different_revision(store, *args, **kwargs):
        kwargs["revision"] += ":drift"
        return register(store, *args, **kwargs)

    monkeypatch.setattr(VectorStore, "register_profile", write_different_revision)
    _seed(engine)
    with VoyageStub(clock=clock.now).installed() as stub:
        _bind(engine)
        first_outcome = maintenance.incremental_embedding_state(path)[0][1]
        for _ in range(120):
            clock.advance(60)
            _trigger(engine)
        status = "\n".join(command._embedding_maintenance_status_lines(engine))
        report = json.loads(tools.lcm_doctor({}, engine=engine))

    assert [request.time for request in stub.log] == [0, 0, 600, 600, 1800, 1800, 4200, 4200]
    assert all(request.text_hashes == ("c6cf1309cd70",) for request in stub.log)  # warmup only
    assert _counts(path, _active(path)) == (0, 0)
    warning, = _warnings(caplog)
    health = next(check for check in report["checks"] if check["check"] == "embedding_provider_health")
    assert health["status"] == "warn"
    setup_status = health["detail"]["cloud_setup"]
    assert first_outcome.startswith("auto_register_mismatch: ")
    assert maintenance.incremental_embedding_state(path)[0][1] == "auto_register_mismatch_cooldown"
    assert "registration failed" in status and setup_status.startswith("registration failed: ")
    guidance = next(item["operator_action"] for item in report["guidance"]
                    if item["check"] == "embedding_cloud_setup")
    revision = command.embedding_privacy_revision(engine._config)
    for output in (first_outcome, warning, status, setup_status, guidance):
        for task in ("summary", "chunk"):
            assert f"{task} revision expected {revision!r}, stored {revision + ':drift'!r}" in output


def test_persistent_registration_write_failure_backs_off(fresh_store, monkeypatch):
    config = fresh_store._config
    path = config.database_path
    clock = FakeClock()
    monkeypatch.setattr(maintenance, "time", SimpleNamespace(monotonic=clock.now, time=clock.now))
    register = VectorStore.register_profile

    def always_locked(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(VectorStore, "register_profile", always_locked)
    with VoyageStub(clock=clock.now).installed() as stub:
        for minute in range(121):
            if minute:
                clock.advance(60)
            maintenance.run_incremental_embedding_pass(path, config)
        request_times = [request.time for request in stub.log]
        attempts = [0, 60, 660, 1860, 4260]
        assert request_times == [time for attempt in attempts for time in (attempt, attempt)]

        clock.advance(660)
        monkeypatch.setattr(VectorStore, "register_profile", register)
        maintenance.run_incremental_embedding_pass(path, config)
        assert all(_active(path))

        config.embedding_model = MODEL_B
        monkeypatch.setattr(VectorStore, "register_profile", always_locked)
        stub.log.clear()
        assert maintenance.run_incremental_embedding_pass(path, config) == "auto_register_write_failed"
        assert maintenance.run_incremental_embedding_pass(path, config) == "auto_register_write_failed"
        assert maintenance.run_incremental_embedding_pass(path, config) == "auto_register_cooldown"
        assert len(stub.log) == 2


def test_summary_only_store_keeps_summary_and_drains_chunks_on_bind(fresh_store):
    engine = fresh_store
    config = engine._config
    path = config.database_path
    _seed(engine)
    with closing(VectorStore(path, config=config)) as store:
        identity = store.register_profile(MODEL_A, "voyage", 1024, revision=command.embedding_privacy_revision(config))
    with VoyageStub().installed() as stub:
        report = command.handle_lcm_command("embed backfill --apply --limit 50", engine)
        assert "status: complete" in report
        summary, chunk = _active(path)
        assert summary["identity_hash"] == identity and chunk is None
        stub.log.clear()
        _bind(engine)
    profiles = _active(path)
    assert profiles[0] == summary
    assert _counts(path, profiles) == (5, 5)
    assert sum(request.model == MODEL_A for request in stub.log) == 1  # only the warmup probe


def test_bad_key_holds_failed_summary_continuation(fresh_store, monkeypatch, caplog):
    engine = fresh_store
    config = engine._config
    path = config.database_path
    clock = FakeClock()
    monkeypatch.setattr(maintenance, "time", SimpleNamespace(monotonic=clock.now, time=clock.now))
    maintenance.clear_incremental_embedding_failures(path)
    with closing(VectorStore(path, config=config)) as store:
        store.register_profile(MODEL_A, "voyage", 1024, revision=command.embedding_privacy_revision(config))
    _seed(engine)
    with VoyageStub(clock=clock.now, failures=[
        FailureRule(401, predicate=lambda _: True, once=False),
    ]).installed() as stub:
        _bind(engine)
        for _ in range(120):
            clock.advance(60)
            _trigger(engine)
    assert len(stub.log) == 8
    assert [(request.time, request.chunks) for request in stub.log] == [
        (time, chunks) for time in (0, 600, 1800, 4200) for chunks in (1, 2)
    ]
    assert all(request.model == MODEL_A and request.status == 401 for request in stub.log)
    assert maintenance.incremental_embedding_state(path)[0][1] == "auto_register_cooldown"
    warning, = _warnings(caplog)
    assert "pass skipped" in warning and "summaries=error" in warning
    assert warning.count("Voyage embedding request failed (401)") == 1


@pytest.mark.parametrize("failure", ["probe", "write"])
def test_summary_maintenance_survives_chunk_registration_failure(fresh_store, monkeypatch, caplog, failure):
    engine = fresh_store
    config = engine._config
    path = config.database_path
    clock = FakeClock()
    monkeypatch.setattr(maintenance, "time", SimpleNamespace(monotonic=clock.now, time=clock.now))
    # Pytest can reuse the same tmp_path after removing a passing case's directory.
    maintenance.clear_incremental_embedding_failures(path)
    with closing(VectorStore(path, config=config)) as store:
        store.register_profile(MODEL_A, "voyage", 1024, revision=command.embedding_privacy_revision(config))
    summary, _ = _active(path)
    if failure == "write":
        register = VectorStore.register_profile

        def fail_chunk(store, *args, **kwargs):
            if kwargs.get("task") == "chunk":
                raise sqlite3.OperationalError("database is locked")
            return register(store, *args, **kwargs)

        monkeypatch.setattr(VectorStore, "register_profile", fail_chunk)
        stub = VoyageStub(clock=clock.now)
        attempts = [0, 60, 660, 1860, 4260]
        reason = "database is locked"
        outcome = "auto_register_write_failed"
    else:
        stub = VoyageStub(clock=clock.now, failures=[
            FailureRule(401, predicate=lambda request: request.payload["model"] == "voyage-context-4", once=False),
        ])
        attempts = [0, 600, 1800, 4200]
        reason = "Voyage embedding request failed (401)"
        outcome = "auto_register_unavailable"

    with stub.installed():
        _seed(engine, 0, 1)
        _bind(engine)
        assert _counts(path, (summary,))[0] == 1
        last, _ = maintenance.incremental_embedding_state(path)
        assert last[1] == f"{outcome} summaries=complete:1: {reason}"
        for minute in range(1, 121):
            clock.advance(60)
            if minute <= 2:
                _seed(engine, minute, minute + 1)
            _trigger(engine)
            if minute == 2:
                assert _counts(path, (summary,))[0] == 3
                last, _ = maintenance.incremental_embedding_state(path)
                assert last[1] == "auto_register_cooldown summaries=complete:1"
        status = command._embedding_maintenance_status_lines(engine)
    assert _active(path) == (summary, None)
    assert [request.time for request in stub.log if request.model == "voyage-context-4"] == attempts
    assert [request.time for request in stub.log if request.model == MODEL_A] == sorted([*attempts, 0, 60, 120])
    assert len(stub.log) == 2 * len(attempts) + 3  # both probes per attempt, and three summary writes
    assert any(line.startswith(f"embedding_cloud_setup: registration failed: {reason}") for line in status)
    warnings = _warnings(caplog)
    assert len(warnings) == 1 and reason in warnings[0]


def test_registration_hold_only_allows_matching_summary(fresh_store, monkeypatch):
    engine = fresh_store
    config = engine._config
    path = config.database_path
    _seed(engine, 0, 1)
    with closing(VectorStore(path, config=config)) as store:
        store.register_profile(MODEL_A, "voyage", 1024, revision=command.embedding_privacy_revision(config))
    summary, _ = _active(path)
    clock = FakeClock()
    monkeypatch.setattr(maintenance, "time", SimpleNamespace(monotonic=clock.now, time=clock.now))
    with VoyageStub(clock=clock.now, failures=[
        FailureRule(401, predicate=lambda request: request.payload["model"] == "voyage-context-4", once=False),
    ]).installed() as stub:
        config.embedding_storage_dtype = "int8"
        assert maintenance.run_incremental_embedding_pass(path, config) == "auto_register_unavailable"
        assert _counts(path, (summary,))[0] == 0
        probe_count = len(stub.log)
        assert probe_count == 2
        assert maintenance.run_incremental_embedding_pass(path, config) == "auto_register_cooldown"
        assert len(stub.log) == probe_count
        config.embedding_storage_dtype = "float32"
        maintenance.run_incremental_embedding_pass(path, config)
        assert _counts(path, (summary,))[0] == 1
        assert [request.model for request in stub.log[probe_count:]] == [MODEL_A]


@pytest.mark.parametrize("setup", ["failed", "superseded"])
def test_doctor_warns_about_cloud_setup_with_current_summary(fresh_store, setup):
    engine = fresh_store
    config = engine._config
    path = config.database_path
    revision = command.embedding_privacy_revision(config)
    if setup == "failed":
        with closing(VectorStore(path, config=config)) as store:
            store.register_profile(MODEL_A, "voyage", 1024, revision=revision)
        stub = VoyageStub(failures=[
            FailureRule(401, predicate=lambda request: request.payload["model"] == "voyage-context-4", once=False),
        ])
        reason = "registration failed: Voyage embedding request failed (401)"
    else:
        stub = VoyageStub()
        reason = "this process's setup differs from the store's active setup"
    with stub.installed():
        maintenance.run_incremental_embedding_pass(path, config)
        if setup == "superseded":
            with closing(VectorStore(path, config=config)) as store:
                store.register_profile(MODEL_B, "voyage", 1024, revision=revision, task="chunk")
            assert maintenance.run_incremental_embedding_pass(path, config) == "auto_register_superseded"
        report = json.loads(tools.lcm_doctor({}, engine=engine))
    health = next(check for check in report["checks"] if check["check"] == "embedding_provider_health")
    assert not health["detail"].get("stale_tasks")
    assert health["status"] == "warn"
    assert health["detail"]["reason"].startswith(reason)
    item = next(item for item in report["guidance"] if item["check"] == "embedding_cloud_setup")
    action = item["operator_action"]
    assert item["status"] == "warn" and reason in action
    if setup == "failed":
        assert "after the retry hold" in action
        assert "check" in action.lower()
    else:
        assert "Restart this process or fix its settings" in action


@pytest.mark.parametrize("registration_fails", [True, False], ids=["failed", "healthy"])
def test_doctor_names_manual_commands_for_stale_summary(fresh_store, registration_fails):
    engine = fresh_store
    config = engine._config
    path = config.database_path
    old_revision = command.embedding_privacy_revision(replace(config, embedding_privacy_enabled=True))
    assert old_revision != command.embedding_privacy_revision(config)
    with closing(VectorStore(path, config=config)) as store:
        store.register_profile(MODEL_A, "voyage", 1024, revision=old_revision)
    _seed(engine, 0, 1)
    failures = [
        FailureRule(401, predicate=lambda request: request.payload["model"] == "voyage-context-4", once=False),
    ] if registration_fails else []
    with VoyageStub(failures=failures).installed():
        if registration_fails:
            assert maintenance.run_incremental_embedding_pass(path, config) == "auto_register_unavailable"
        report = json.loads(tools.lcm_doctor({}, engine=engine))
    health = next(check for check in report["checks"] if check["check"] == "embedding_provider_health")
    assert health["detail"]["stale_tasks"] == ["summary"]
    assert health["detail"]["remedy"] == "/lcm embed warmup, then /lcm embed backfill --apply"
    setup = next(item["operator_action"] for item in report["guidance"] if item["check"] == "embedding_cloud_setup")
    old_sentence = "The listed commands are only needed when automatic catch-up is off."
    if registration_fails:
        assert setup.startswith("registration failed: ")
        assert old_sentence not in setup
        assert setup.endswith(
            "The listed commands also work while registration keeps failing, including "
            "`/lcm embed backfill --apply` for stale summaries."
        )
    else:
        assert setup.startswith("catching up")
        assert setup.endswith(old_sentence)


def test_summary_continuation_refuses_dtype_swap_inside_backfill(fresh_store, monkeypatch):
    config = fresh_store._config
    path = config.database_path
    revision = command.embedding_privacy_revision(config)
    with closing(VectorStore(path, config=config)) as store:
        store.register_profile(MODEL_A, "voyage", 1024, revision=revision)
    _seed(fresh_store, 0, 3)
    backfill = command._embedding_backfill_summary_run

    def swap_then_backfill(*args, **kwargs):
        with closing(VectorStore(path, config=config)) as store:
            store.register_profile(MODEL_A, "voyage", 1024, revision=revision, dtype="int8")
        return backfill(*args, **kwargs)

    monkeypatch.setattr(command, "_embedding_backfill_summary_run", swap_then_backfill)
    with VoyageStub(failures=[
        FailureRule(401, predicate=lambda request: request.payload["model"] == "voyage-context-4", once=False),
    ]).installed() as stub:
        outcome = maintenance.run_incremental_embedding_pass(path, config, cloud_state={})
    summary, chunk = _active(path)
    assert summary["dtype"] == "int8" and chunk is None
    assert [(request.model, request.chunks) for request in stub.log] == [(MODEL_A, 1), ("voyage-context-4", 1)]
    assert _counts(path, (summary,)) == (0,)
    assert outcome == "auto_register_unavailable summaries=refused"


def test_recall_reports_only_catchup_after_registration(fresh_store):
    engine = fresh_store
    config = engine._config
    path = config.database_path
    args = {"query": "synthetic", "include": "summaries"}
    _seed(engine)
    with closing(VectorStore(path, config=config)) as store:
        store.register_profile(MODEL_A, "voyage", 1024, revision="synthetic-stale-revision")
    with VoyageStub().installed():
        before = json.loads(tools.lcm_recall(args, engine=engine))
        assert "embedding_identity_stale" in before["degraded_reason"]
        # One bounded pass leaves real pending work for recall to report.
        maintenance.run_incremental_embedding_pass(path, config)
        assert _counts(path, _active(path)) == (2, 2)
        after = json.loads(tools.lcm_recall(args, engine=engine))
    assert after["degraded_reason"] == "summary semantic index catching up (3 rows not yet embedded)"


@pytest.mark.parametrize(("old_setting", "old_text", "new_text"), [
    ({"revision": "synthetic-stale-revision"}, "revision=synthetic-stale-revision", "revision=privacy:off"),
    ({"dtype": "int8"}, "dtype=int8", "dtype=float32"),
])
def test_registration_warning_identifies_changed_field(fresh_store, caplog, old_setting, old_text, new_text):
    config = fresh_store._config
    identity = {"revision": command.embedding_privacy_revision(config), **old_setting}
    with closing(VectorStore(config.database_path, config=config)) as store:
        store.register_profile(MODEL_A, "voyage", 1024, **identity)
        store.register_profile(command.default_chunk_model("voyage", MODEL_A), "voyage", 1024, task="chunk", **identity)
    with VoyageStub().installed():
        _bind(fresh_store)
    warnings = _warnings(caplog)
    assert len(warnings) == 1 and old_text in warnings[0] and new_text in warnings[0]


def test_stand_down_warns_for_each_database(fresh_store, tmp_path, caplog):
    for index in range(2):
        config = replace(fresh_store._config, database_path=str(tmp_path / f"separate-{index}.db"))
        first = LCMEngine(config=config, hermes_home=str(tmp_path / f"first-{index}"))
        second = LCMEngine(config=replace(config, embedding_model=MODEL_B), hermes_home=str(tmp_path / f"second-{index}"))
        try:
            with VoyageStub().installed() as stub:
                _bind(first)
                _bind(second)
                caplog.clear()
                stub.log.clear()
                _trigger(first)
                _trigger(first)
                assert not stub.log
                assert len(_warnings(caplog)) == 1
        finally:
            second.shutdown()
            first.shutdown()


def test_reused_database_identity_does_not_stand_down(fresh_store, tmp_path, monkeypatch):
    first = fresh_store
    identity = (*maintenance._cloud_registration_database(first._config.database_path)[:3], None)
    monkeypatch.setattr(maintenance, "_cloud_registration_database", lambda _: identity)
    config = replace(first._config, database_path=str(tmp_path / "replacement.db"))
    second = LCMEngine(config=config, hermes_home=str(tmp_path / "replacement"))
    try:
        with VoyageStub().installed():
            _bind(first)
            _bind(second)
        assert all(_active(config.database_path))
    finally:
        second.shutdown()


def test_catchup_off_preserves_no_profile(fresh_store):
    engine = fresh_store
    engine._config.embedding_auto_catchup_enabled = False
    with VoyageStub().installed() as stub:
        _bind(engine)
        reason, _ = _health_and_guidance(engine)
    assert "/lcm embed warmup" in reason
    assert not stub.log
    assert _active(engine._config.database_path) == (None, None)
    assert maintenance.incremental_embedding_state(engine._config.database_path)[0][1] == "no_profile"


def _fail_setup_read(*args):
    raise RuntimeError("synthetic cloud setup read failure")


def test_doctor_preserves_legacy_output_when_setup_profile_read_fails(fresh_store, monkeypatch, caplog):
    engine = fresh_store
    caplog.set_level(logging.DEBUG, logger=tools.__name__)
    with VoyageStub().installed() as stub:
        with monkeypatch.context() as legacy:
            legacy.setattr(engine._config, "embedding_auto_catchup_enabled", False)
            expected = tools._embedding_provider_health_check(engine)
        assert "cloud_setup" in tools._embedding_provider_health_check(engine)["detail"]
        monkeypatch.setattr(command, "_embedding_current_profile", _fail_setup_read)
        assert tools._embedding_provider_health_check(engine) == expected
    assert not stub.log
    assert "Cloud embedding doctor setup check failed" in caplog.text


def test_doctor_guidance_preserves_legacy_item_when_setup_formatting_fails(fresh_store, caplog):
    caplog.set_level(logging.DEBUG, logger=diagnostics.__name__)
    with VoyageStub().installed():
        check = tools._embedding_provider_health_check(fresh_store)
    expected = diagnostics.doctor_guidance_for_check(check)
    assert expected is not None
    check["detail"]["cloud_setup"] = 1  # An invalid status must not hide the legacy item.
    assert diagnostics.doctor_guidance_for_checks([check]) == [expected]
    assert "Cloud embedding doctor guidance failed" in caplog.text


def test_status_preserves_legacy_lines_when_setup_profile_receipt_read_fails(fresh_store, monkeypatch, caplog):
    engine = fresh_store
    caplog.set_level(logging.DEBUG, logger="hermes_lcm.command_status")
    with VoyageStub().installed() as stub:
        assert "status: ready" in command._embedding_warmup_text(engine)
        stub.log.clear()
        with monkeypatch.context() as legacy:
            legacy.setattr(engine._config, "embedding_auto_catchup_enabled", False)
            expected = command._embedding_maintenance_status_lines(engine)
        assert command._embedding_maintenance_status_lines(engine) == [
            *expected, "embedding_cloud_setup: catching up",
        ]
        original_read = command._embedding_read_connection

        def connection(path):
            conn = original_read(path)

            def execute(sql, *args):
                if "SELECT json_type(value, '$.remaining')" in sql:
                    raise sqlite3.OperationalError("synthetic cloud setup receipt read failure")
                return conn.execute(sql, *args)

            failing = Mock(wraps=conn)
            failing.execute.side_effect = execute
            return failing

        monkeypatch.setattr(command, "_embedding_read_connection", connection)
        assert command._embedding_maintenance_status_lines(engine) == expected
    assert not stub.log
    assert "Cloud embedding status check failed" in caplog.text


def test_scheduler_preserves_legacy_job_when_setup_and_profile_checks_fail(fresh_store, monkeypatch, caplog):
    engine = fresh_store
    jobs = []
    scheduler = maintenance_scheduler._EMBEDDING_MAINTENANCE_SCHEDULER
    monkeypatch.setattr(scheduler, "schedule", lambda key, job, **options: jobs.append(options))
    monkeypatch.setattr(embedding_provider, "probe_provider_availability", _fail_setup_read)
    monkeypatch.setattr(command, "_embedding_current_profile", _fail_setup_read)
    caplog.set_level(logging.DEBUG, logger=maintenance.__name__)
    engine._schedule_embedding_maintenance()
    assert len(jobs) == 1
    assert jobs[0]["handoff"] is False
    assert "Cloud embedding catch-up configuration check failed" in caplog.text
    assert "Cloud embedding catch-up profile check failed" in caplog.text
    assert "could not schedule background incremental embedding" not in caplog.text


@pytest.mark.parametrize("error_type", [sqlite3.OperationalError, RuntimeError])
def test_setup_read_failure(fresh_store, monkeypatch, caplog, error_type):
    engine = fresh_store
    config = engine._config
    path = config.database_path
    clock = FakeClock()
    monkeypatch.setattr(maintenance, "time", SimpleNamespace(monotonic=clock.now, time=clock.now))
    reason = "synthetic cloud setup read failure"
    monkeypatch.setattr(maintenance, "_read_cloud_profiles", Mock(side_effect=error_type(reason)))
    with VoyageStub().installed() as stub:
        _bind(engine)
        last, failures = maintenance.incremental_embedding_state(path)
        assert last[1] == f"auto_register_unavailable: {reason}"
        assert failures == 1
        status = command._embedding_maintenance_status_lines(engine)
        assert f"embedding_cloud_setup: registration failed: {reason}" in status
        assert not any("catching up" in line for line in status)
        assert maintenance.run_incremental_embedding_pass(path, config) == "auto_register_cooldown"
        clock.advance(599)
        assert maintenance.run_incremental_embedding_pass(path, config) == "auto_register_cooldown"
        clock.advance(1)
        assert maintenance.run_incremental_embedding_pass(path, config) == "auto_register_unavailable"
        clock.advance(1199)
        assert maintenance.run_incremental_embedding_pass(path, config) == "auto_register_cooldown"
        assert maintenance.incremental_embedding_state(path)[1] == 2
    assert not stub.log
    assert _active(path) == (None, None)
    warnings = _warnings(caplog)
    assert len(warnings) == 1 and reason in warnings[0]


@pytest.mark.parametrize("dimension", [0, 128], ids=["warmed", "dimension-only"])
def test_warmed_profiles_need_no_registration(fresh_store, monkeypatch, caplog, dimension):
    engine = fresh_store
    path = engine._config.database_path
    with VoyageStub().installed() as stub:
        assert "status: ready" in command._embedding_warmup_text(engine)
        before = _active(path)
        engine._config.embedding_store_dim = dimension
        health = tools._embedding_provider_health_check(engine)
        assert health["status"] == "pass"
        assert health["detail"]["cloud_setup"] == "catching up"
        assert diagnostics.doctor_guidance_for_checks([health]) == []
        stub.log.clear()
        caplog.clear()

        def unexpected_write(*args, **kwargs):
            pytest.fail("a matching pair must never be re-registered")

        monkeypatch.setattr(VectorStore, "register_profile", unexpected_write)
        _bind(engine)
        assert _active(path) == before
        assert diagnostics.doctor_guidance_for_checks([tools._embedding_provider_health_check(engine)]) == []
    assert not stub.log
    assert not [record for record in caplog.records if record.name == maintenance.__name__]


@pytest.mark.parametrize("shape", ["prefixes", "int8"])
def test_automatic_registration_matches_on_next_pass(fresh_store, monkeypatch, shape):
    engine = fresh_store
    config = engine._config
    if shape == "prefixes":
        config.embedding_query_prefix = "query: "
        config.embedding_document_prefix = "passage: "
    else:
        config.embedding_storage_dtype = "int8"
    register = command._embedding_register_profiles
    registration = Mock(wraps=register)
    monkeypatch.setattr(command, "_embedding_register_profiles", registration)
    _seed(engine, 0, 1)

    with VoyageStub().installed() as stub:
        _bind(engine)
        profiles = _active(config.database_path)
        assert maintenance._cloud_profiles_match(profiles, command._configured_cloud_embedding_profiles(config))
        assert _counts(config.database_path, profiles) == (1, 1)
        assert len(stub.log) == 4  # two probes and one document for each corpus
        _trigger(engine)
        assert len(stub.log) == 4
    registration.assert_called_once()
    assert _active(config.database_path) == profiles


def test_blocked_registration_does_not_hold_a_turn(tmp_path, monkeypatch):
    _install_host(monkeypatch, tmp_path / "home")
    hermes_lcm.__spec__.loader.exec_module(hermes_lcm)
    monkeypatch.setenv("LCM_DATABASE_PATH", str(tmp_path / "hook.db"))
    monkeypatch.setenv("LCM_EMBEDDINGS_ENABLED", "true")
    monkeypatch.setenv("LCM_EMBEDDING_PROVIDER", "voyage")
    monkeypatch.setenv("LCM_EMBEDDING_MODEL", MODEL_A)
    monkeypatch.setenv("LCM_TEMPORAL_ROLLUPS_ENABLED", "false")
    scheduler = maintenance_scheduler._RollupMaintenanceScheduler(kind="incremental embedding")
    monkeypatch.setattr(maintenance_scheduler, "_EMBEDDING_MAINTENANCE_SCHEDULER", scheduler)
    entered, release, done = Event(), Event(), Event()

    def block(_request):
        entered.set()
        released = release.wait(5)
        done.set()
        assert released
        return False

    ctx = _Ctx(_Manager())
    with VoyageStub(failures=[FailureRule(500, predicate=block)]).installed():
        hermes_lcm.register(ctx)
        engine = ctx.offered
        try:
            engine.on_session_start("bound-once", platform="cli", context_length=200_000)
            assert entered.wait(1), "the worker did not call the registration transport"
            history = [{"role": "user", "content": "synthetic turn"},
                       {"role": "assistant", "content": "synthetic reply"}]
            ctx.hooks["post_llm_call"][0](session_id="bound-once", platform="cli", conversation_history=history,
                                        context_compressor=engine)
            assert not done.is_set(), "the hook waited for the registration callback"
            assert engine._store.get_session_messages("bound-once")
            assert _active(engine._config.database_path) == (None, None)
        finally:
            release.set()
            assert engine.drain_embedding_maintenance(10)
            engine.shutdown()
            assert scheduler.quiesce(5)
