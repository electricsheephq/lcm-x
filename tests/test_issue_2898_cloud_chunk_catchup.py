"""Offline coverage of automatic cloud catch-up on the embedding worker."""

import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from types import SimpleNamespace

import pytest

import hermes_lcm
from hermes_lcm import command, embedding_maintenance, embedding_provider, maintenance_scheduler, tools
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryNode
from hermes_lcm.engine import LCMEngine
from hermes_lcm.vector_store import VectorStore
from tests.behaviour.voyage_stub import FailureRule, FakeClock, VoyageStub
from tests.test_chunk_backfill import _seed_messages
from tests.test_issue_622_slow_load import _Ctx, _install_host, _Manager
from tests.test_issue_1652_catchup_disclosure import recall, record


@pytest.fixture
def cloud_store(tmp_path, monkeypatch, request):
    config = LCMConfig(database_path=str(tmp_path / f"{request.node.name}.db"), embeddings_enabled=True,
                       embedding_provider="voyage", embedding_model="voyage-4-lite",
                       temporal_rollups_enabled=False)
    engine = LCMEngine(config=config, hermes_home=str(tmp_path / "home"))
    scheduler = maintenance_scheduler._RollupMaintenanceScheduler(kind="incremental embedding")
    monkeypatch.setattr(maintenance_scheduler, "_EMBEDDING_MAINTENANCE_SCHEDULER", scheduler)
    _register_profiles(config)
    yield engine, scheduler
    engine.shutdown()
    scheduler.quiesce(5)
    embedding_maintenance._STOP_EMBEDDING_MAINTENANCE.clear()


def _register_profiles(config):
    with closing(VectorStore(config.database_path, config=config)) as store:
        for task in ("summary", "chunk"):
            model = (embedding_provider.default_chunk_model(config.embedding_provider, config.embedding_model)
                     if task == "chunk" else config.embedding_model)
            store.register_profile(model, config.embedding_provider, 1024,
                                   revision="privacy:off" if config.embedding_provider == "voyage" else "",
                                   task=task)


def _append(engine, count):
    for i in range(count):
        engine._store.append("seed", {"role": "user", "content": f"cloud catch-up canary {i}"})


def _chunk_ids(engine):
    with closing(sqlite3.connect(engine._store.db_path)) as conn:
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='lcm_chunk_meta'").fetchone():
            return set()
        return {row[0] for row in conn.execute("SELECT chunk_id FROM lcm_chunk_meta")}


def _bind_and_drain(engine):
    engine.on_session_start("bound-once", context_length=200000)
    assert engine.drain_embedding_maintenance(10)


@pytest.mark.parametrize("enabled", [True, False])
def test_one_bind_drains_all_chunks(cloud_store, enabled):
    engine, _ = cloud_store
    engine._config.embedding_auto_catchup_enabled = enabled
    _append(engine, 83)
    with closing(sqlite3.connect(engine._store.db_path)) as conn:
        expected = {chunk.chunk_id for row in conn.execute("SELECT store_id, role, content FROM messages")
                    for chunk in command.chunk_message(*row, policy="conversational")}
    clock = FakeClock()
    with VoyageStub(clock=clock.now).installed(sleeper=clock.advance):
        _bind_and_drain(engine)
    assert _chunk_ids(engine) == (expected if enabled else set())


def _scheduler_clock(monkeypatch, scheduler, clock):
    """Run real delayed worker jobs, advancing time at admission."""
    scheduler_now = 0.0

    def monotonic():
        if threading.current_thread() is scheduler._worker:
            return scheduler_now
        return time.monotonic()

    monkeypatch.setattr(maintenance_scheduler, "time", SimpleNamespace(monotonic=monotonic))
    schedule = scheduler.schedule
    delays = []

    def admit(*args, **kwargs):
        nonlocal scheduler_now
        delay = kwargs.get("delay", 0)
        with scheduler._condition:
            accepted = schedule(*args, **kwargs)
            if accepted and delay:
                delays.append(delay)
                scheduler_now = max(scheduler_now, scheduler._not_before[args[0]])
                if delay >= 1:
                    clock.advance(delay)
                scheduler._condition.notify_all()
        return accepted

    monkeypatch.setattr(scheduler, "schedule", admit)
    return delays


@pytest.mark.parametrize("capacity", [32, 31])
def test_token_bucket_refills_or_stops(cloud_store, monkeypatch, capacity):
    engine, scheduler = cloud_store
    _append(engine, 96)
    clock = FakeClock()
    delays = _scheduler_clock(monkeypatch, scheduler, clock)
    stub = VoyageStub(clock=clock.now, count_tokens=lambda _: 1, tokens_per_minute=capacity)
    assert command._embedding_backfill_batch_size() == 32
    with stub.installed(sleeper=clock.advance):
        breaker = tools._resolve_recall_provider(engine).breaker
        _bind_and_drain(engine)
        assert not breaker.is_open() and breaker._failures == 0
    assert len(stub.log) <= 6  # Three full requests and up to one rejection before each refill.
    assert all(request.chunks == 32 for request in stub.log)
    if capacity == 32:
        assert len(_chunk_ids(engine)) == 96
        assert [request.time for request in stub.log if request.status == 200] == pytest.approx([0, 60, 120])
    else:
        assert [request.status for request in stub.log] == [429, 429]
        assert [request.time for request in stub.log] == [0, 60]
        assert not _chunk_ids(engine)
        assert [delay for delay in delays if delay >= 1] == [60]


def test_rate_limit_delays_once_then_next_trigger_resumes(cloud_store, monkeypatch, caplog):
    engine, scheduler = cloud_store
    _append(engine, 1)
    clock = FakeClock()
    delays = _scheduler_clock(monkeypatch, scheduler, clock)
    stub = VoyageStub(clock=clock.now, failures=tuple(
        FailureRule(429, sequence=i, retry_after=75) for i in (1, 2)
    ))
    with stub.installed(sleeper=clock.advance):
        breaker = tools._resolve_recall_provider(engine).breaker
        _bind_and_drain(engine)
        assert [delay for delay in delays if delay >= 1] == [75]
        assert [request.time for request in stub.log] == [0, 75]
        assert not _chunk_ids(engine)
        assert not breaker.is_open() and breaker._failures == 0
        assert embedding_maintenance.incremental_embedding_state(engine._store.db_path)[1] == 2
        warning = next(rec.message for rec in caplog.records
                       if rec.name == embedding_maintenance.__name__ and rec.levelname == "WARNING")
        assert "catch-up backs off before retrying" in warning and "next summary" not in warning
        engine._schedule_embedding_maintenance()
        assert engine.drain_embedding_maintenance(10)
    assert len(_chunk_ids(engine)) == 1
    assert [request.status for request in stub.log] == [429, 429, 200]


def test_two_passes_without_progress_stop(cloud_store, monkeypatch):
    engine, _ = cloud_store
    calls = []

    def stalled(*args, **kwargs):
        calls.append(kwargs["retry_uncertain"])
        return dict(status="partial", selected=0, embedded=0, privacy_withheld=0,
                    failed=[], skipped=[], stop_reason=None, remaining=1)

    monkeypatch.setattr(command, "_chunk_backfill_run", stalled)
    stub = VoyageStub()
    with stub.installed():
        _bind_and_drain(engine)
    assert calls == [False, False]
    assert not stub.log


def test_chunkless_gap_scan_advances(cloud_store):
    engine, _ = cloud_store
    # Establish two published bounds, then leave a long gap with one real message.
    last = command._CHUNK_HISTORY_SCAN_MESSAGES + 6
    _seed_messages(engine, [
        (1, "seed", "", "user", "old bound", 1.0),
        (last, "seed", "", "user", "new bound", float(last)),
    ], register=False)
    clock = FakeClock()
    stub = VoyageStub(clock=clock.now)
    with stub.installed(sleeper=clock.advance):
        assert _catchup_pass(engine, 2, incremental=False)["embedded"] == 2
        _seed_messages(engine, [
            (i, "seed", "", "user", "deep uncovered fact" if i == 2 else "\t\n", float(i))
            for i in range(2, last)
        ], register=False)
        # Model a legacy store with published bounds but no certificate for the interval.
        with closing(sqlite3.connect(engine._store.db_path)) as conn, conn:
            conn.execute("DELETE FROM metadata WHERE key GLOB 'chunk_policy_revision*'")
        _bind_and_drain(engine)
    assert _chunk_ids(engine) == {"1:0", "2:0", f"{last}:0"}
    assert [request.chunks for request in stub.log] == [2, 1]


def test_whole_run_error_stops_then_next_trigger_retries(cloud_store):
    engine, _ = cloud_store
    _append(engine, 1)
    engine._dag.add_node(SummaryNode(session_id="seed", depth=0, summary="synthetic prior leaf",
                                    created_at=1.0, latest_at=1.0))
    stub = VoyageStub(failures=[FailureRule(401, sequence=1)])
    with stub.installed():
        _bind_and_drain(engine)
        last, failures = embedding_maintenance.incremental_embedding_state(engine._store.db_path)
        assert failures == 1 and "authentication failed" in last[1]
        assert [request.status for request in stub.log] == [401]
        engine._schedule_embedding_maintenance()
        assert engine.drain_embedding_maintenance(10)
    assert len(_chunk_ids(engine)) == 1
    assert embedding_maintenance.incremental_embedding_state(engine._store.db_path)[1] == 0


def test_summary_lease_loss_stops_before_chunks(cloud_store, monkeypatch):
    engine, _ = cloud_store
    _append(engine, 1)
    calls = []

    def lose_lease(*args, **kwargs):
        calls.append(kwargs["retry_uncertain"])
        return dict(status="partial", selected=0, embedded=0, privacy_withheld=0,
                    failed=[], skipped=[], stop_reason="lease_lost", remaining=1)

    stub = VoyageStub()
    with stub.installed():
        with monkeypatch.context() as patch:
            patch.setattr(command, "_embedding_backfill_summary_run", lose_lease)
            _bind_and_drain(engine)
            assert calls == [False]
            assert not stub.log and not _chunk_ids(engine)
        engine._schedule_embedding_maintenance()
        assert engine.drain_embedding_maintenance(10)
    assert [request.status for request in stub.log] == [200]
    assert len(_chunk_ids(engine)) == 1


@pytest.mark.parametrize("succeeds", [True, False])
def test_uncertain_chunks_retry_once(cloud_store, monkeypatch, succeeds):
    engine, _ = cloud_store
    _append(engine, 1)
    clock = FakeClock()
    monkeypatch.setattr(embedding_maintenance, "time", SimpleNamespace(monotonic=clock.now, time=time.time))
    stub = VoyageStub(clock=clock.now, failures=[FailureRule(500, predicate=lambda _: True, once=succeeds)])
    with stub.installed(sleeper=clock.advance):
        _bind_and_drain(engine)
        expected = [500, 200 if succeeds else 500]
        assert [request.status for request in stub.log] == expected
        assert len(_chunk_ids(engine)) == int(succeeds)
        assert record(engine, "chunk")["operator_retry"] == int(not succeeds)
        clock.advance(3599)
        engine._schedule_embedding_maintenance()
        assert engine.drain_embedding_maintenance(10)
        assert [request.status for request in stub.log] == expected
        clock.advance(2)
        engine._schedule_embedding_maintenance()
        assert engine.drain_embedding_maintenance(10)
        assert [request.status for request in stub.log] == expected + ([] if succeeds else [500])
        assert record(engine, "chunk")["operator_retry"] == int(not succeeds)


def test_no_uncertain_rows_means_no_extra_pass(cloud_store, monkeypatch):
    engine, _ = cloud_store
    _append(engine, 1)
    calls = []
    run = command._chunk_backfill_run

    def observe(*args, **kwargs):
        calls.append(kwargs["retry_uncertain"])
        return run(*args, **kwargs)

    monkeypatch.setattr(command, "_chunk_backfill_run", observe)
    with VoyageStub().installed():
        _bind_and_drain(engine)
    assert calls == [False]


def _catchup_pass(engine, limit, *, incremental, policy=""):
    return command._chunk_backfill_run(
        engine._config, engine._store.db_path, apply=True, limit=limit, policy=policy,
        incremental=incremental, retry_uncertain=False, confirm_raw_text=not incremental,
    )


@pytest.mark.parametrize("enabled", [True, False])
def test_boolean_backlog_and_recall_disclosure(cloud_store, enabled):
    engine, _ = cloud_store
    engine._config.embedding_auto_catchup_enabled = enabled
    engine._config.embedding_max_batch_items = 1
    stub = VoyageStub(failures=[FailureRule(401, predicate=lambda request: request.sequence >= 3, once=False)])
    with stub.installed():
        _append(engine, 1)
        assert _catchup_pass(engine, 1, incremental=False)["embedded"] == 1
        _append(engine, 3)
        engine._store.append("seed", {"role": "user", "content": "cobalt catches up. " * 540})
        assert record(engine, "chunk")["remaining"] is (0 if enabled else True)
        if not enabled:
            _bind_and_drain(engine)
            assert record(engine, "chunk")["remaining"] is True
            assert "chunk semantic index catching up" in recall(engine, "chunk")["degraded_reason"]
            return
        _bind_and_drain(engine)
        assert record(engine, "chunk")["remaining"] is True
        assert len(_chunk_ids(engine)) == 2
        assert stub.log[-1].status == 401
    with VoyageStub().installed():
        payload = recall(engine, "chunk")
        assert payload["degraded"] is True
        assert "chunk semantic index catching up" in payload["degraded_reason"]
        assert "rows not yet embedded" not in payload["degraded_reason"]
        engine._schedule_embedding_maintenance()
        assert engine.drain_embedding_maintenance(10)
        assert record(engine, "chunk")["remaining"] is False
        assert "catching up" not in recall(engine, "chunk").get("degraded_reason", "")


@pytest.mark.parametrize("enabled,leaf_prep", [(True, True), (True, False), (False, False)])
def test_post_turn_returns_while_provider_is_blocked(tmp_path, monkeypatch, enabled, leaf_prep):
    _install_host(monkeypatch, tmp_path / "home")
    hermes_lcm.__spec__.loader.exec_module(hermes_lcm)
    monkeypatch.setenv("LCM_DATABASE_PATH", str(tmp_path / "hook.db"))
    monkeypatch.setenv("LCM_EMBEDDINGS_ENABLED", "true")
    monkeypatch.setenv("LCM_EMBEDDING_PROVIDER", "voyage")
    monkeypatch.setenv("LCM_EMBEDDING_MODEL", "voyage-4-lite")
    monkeypatch.setenv("LCM_EMBEDDING_AUTO_CATCHUP_ENABLED", str(enabled).lower())
    monkeypatch.setenv("LCM_BACKGROUND_LEAF_PREP_ENABLED", str(leaf_prep).lower())
    scheduler = maintenance_scheduler._RollupMaintenanceScheduler(kind="incremental embedding")
    monkeypatch.setattr(maintenance_scheduler, "_EMBEDDING_MAINTENANCE_SCHEDULER", scheduler)
    entered, release = threading.Event(), threading.Event()
    passes = []
    run = command._chunk_backfill_run

    def observe(*args, **kwargs):
        passes.append(kwargs["retry_uncertain"])
        return run(*args, **kwargs)

    monkeypatch.setattr(command, "_chunk_backfill_run", observe)

    def block(_request):
        entered.set()
        assert release.wait(10)
        return False

    stub = VoyageStub(failures=[FailureRule(500, predicate=block)])
    ctx = _Ctx(_Manager())
    with stub.installed():
        hermes_lcm.register(ctx)
        engine = ctx.offered
        try:
            _register_profiles(engine._config)
            _bind_and_drain(engine)
            hook = ctx.hooks["post_llm_call"][0]
            history = [{"role": "user", "content": "new cloud turn"},
                       {"role": "assistant", "content": "new cloud reply"}]
            def post_turn():
                return hook(session_id="bound-once", platform="cli", conversation_history=history,
                            context_compressor=engine)

            with ThreadPoolExecutor(1) as executor:
                try:
                    executor.submit(post_turn).result(timeout=5)
                    if enabled:
                        assert entered.wait(5), "the hook did not admit provider work"
                        assert not _chunk_ids(engine)
                    else:
                        assert not entered.is_set()
                finally:
                    release.set()
            assert engine.drain_embedding_maintenance(10)
            assert len(_chunk_ids(engine)) == (2 if enabled else 0)
            prior_requests, prior_passes = len(stub.log), len(passes)
            post_turn()
            assert engine.drain_embedding_maintenance(10)
            assert len(stub.log) == prior_requests
            assert len(passes) - prior_passes <= 1
            with closing(sqlite3.connect(engine._store.db_path)) as conn:
                assert conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 2
        finally:
            release.set()
            assert engine.drain_embedding_maintenance(10)
            engine.shutdown()
            scheduler.quiesce(5)
            embedding_maintenance._STOP_EMBEDDING_MAINTENANCE.clear()


def test_manual_cloud_chunks_still_require_raw_text_confirmation(cloud_store):
    engine, _ = cloud_store
    _append(engine, 1)
    stub = VoyageStub()
    with stub.installed():
        result = command.handle_lcm_command("embed backfill --corpus chunks --apply", engine)
    assert "status: refused" in result
    assert "the chunk corpus derives provider input from RAW, VERBATIM message text" in result
    assert "Re-run with `--confirm-raw-text` to acknowledge sending it" in result
    assert not stub.log and not _chunk_ids(engine)


def test_missing_chunk_profile_leaves_cloud_store_unregistered(cloud_store):
    engine, _ = cloud_store
    with closing(sqlite3.connect(engine._store.db_path)) as conn, conn:
        conn.execute("DELETE FROM lcm_embedding_profile WHERE task='chunk'")
    _append(engine, 1)
    stub = VoyageStub()
    with stub.installed():
        _bind_and_drain(engine)
    last, _ = embedding_maintenance.incremental_embedding_state(engine._store.db_path)
    assert last[1] == "no_profile"
    assert not stub.log
    with closing(sqlite3.connect(engine._store.db_path)) as conn:
        assert conn.execute("SELECT task FROM lcm_embedding_profile").fetchall() == [("summary",)]


def test_remote_ollama_gate_mark_and_single_summary_pass(cloud_store, monkeypatch):
    engine, scheduler = cloud_store
    config = engine._config
    config.embedding_provider = "ollama"
    config.ollama_base_url = "http://192.0.2.1:11434"
    assert not embedding_provider._automatic_chunks_allowed(config)
    _register_profiles(config)
    with closing(sqlite3.connect(engine._store.db_path)) as conn:
        identity = conn.execute("SELECT identity_hash FROM lcm_embedding_profile WHERE task='chunk' "
                                "AND provider='ollama'").fetchone()[0]
    command._record_embedding_catchup(engine._store.db_path, "chunk", identity, 0)
    _append(engine, 1)
    assert record(engine, "chunk")["remaining"] is True
    passes = []

    def summary_only(*args, **kwargs):
        passes.append(kwargs["limit"])
        return dict(status="complete", selected=0, embedded=0, privacy_withheld=0,
                    failed=[], skipped=[], stop_reason=None, remaining=1)

    def unexpected_chunks(*args, **kwargs):
        passes.append("chunks")
        pytest.fail("remote Ollama was given automatic chunks")

    monkeypatch.setattr(command, "_embedding_backfill_summary_run", summary_only)
    monkeypatch.setattr(command, "_chunk_backfill_run", unexpected_chunks)
    _bind_and_drain(engine)
    assert passes == [32]
    assert not _chunk_ids(engine)
    assert not scheduler._queued_keys
