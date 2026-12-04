"""Cloud registration and catch-up through the background worker, offline."""

import json
import logging
import sqlite3
from contextlib import closing
from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import pytest

import hermes_lcm
from hermes_lcm import command, diagnostics, embedding_maintenance as maintenance, maintenance_scheduler, tools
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
    monkeypatch.setattr(maintenance, "_STOP_EMBEDDING_MAINTENANCE", Event())


@pytest.fixture
def fresh_store(tmp_path, monkeypatch):
    monkeypatch.setenv("LCM_DATABASE_PATH", str(tmp_path / "embedding.db"))
    monkeypatch.setenv("LCM_EMBEDDINGS_ENABLED", "true")
    monkeypatch.setenv("LCM_EMBEDDING_PROVIDER", "voyage")
    monkeypatch.setenv("LCM_EMBEDDING_MODEL", MODEL_A)
    monkeypatch.setenv("LCM_EMBEDDING_MAX_BATCH_ITEMS", "2")
    monkeypatch.setenv("LCM_TEMPORAL_ROLLUPS_ENABLED", "false")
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


@pytest.mark.parametrize("dimension", [0, 128], ids=["warmed", "dimension-only"])
def test_warmed_profiles_need_no_registration(fresh_store, monkeypatch, caplog, dimension):
    engine = fresh_store
    path = engine._config.database_path
    with VoyageStub().installed() as stub:
        assert "status: ready" in command._embedding_warmup_text(engine)
        before = _active(path)
        engine._config.embedding_store_dim = dimension
        stub.log.clear()
        caplog.clear()

        def unexpected_write(*args, **kwargs):
            pytest.fail("a matching pair must never be re-registered")

        monkeypatch.setattr(VectorStore, "register_profile", unexpected_write)
        _bind(engine)
        assert _active(path) == before
    assert not stub.log
    assert not [record for record in caplog.records if record.name == maintenance.__name__]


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
    entered, release = Event(), Event()

    def block(_request):
        entered.set()
        assert release.wait(5)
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
            assert not release.is_set()
            assert engine._store.get_session_messages("bound-once")
            assert _active(engine._config.database_path) == (None, None)
        finally:
            release.set()
            assert engine.drain_embedding_maintenance(10)
            engine.shutdown()
            assert scheduler.quiesce(5)
