"""Offline coverage of automatic cloud catch-up on the embedding worker."""

import json
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from types import SimpleNamespace

import pytest

import hermes_lcm
from hermes_lcm import command, embedding_maintenance, embedding_provider, maintenance_scheduler
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryNode
from hermes_lcm.engine import LCMEngine, run_incremental_embedding_pass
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
                                   revision="privacy:off" if config.embedding_provider in {"voyage", "openai-compatible"} else "",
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


def _observe_chunk_passes(monkeypatch):
    passes = []
    run = command._chunk_backfill_run

    def observe(*args, **kwargs):
        passes.append(kwargs["retry_uncertain"])
        assert len(passes) <= 12, "unbounded automatic chunk chain"
        return run(*args, **kwargs)

    monkeypatch.setattr(command, "_chunk_backfill_run", observe)
    return passes


def _chunk_inflight(engine):
    with closing(sqlite3.connect(engine._store.db_path)) as conn:
        return dict(conn.execute(
            "SELECT embedded_id, state FROM lcm_embedding_backfill_inflight WHERE embedded_id LIKE '%:%'"
        ))


@pytest.mark.parametrize("failure", [500, TimeoutError, 400, 503], ids=["500", "timeout", "400", "503"])
def test_summary_progress_while_chunk_requests_fail(cloud_store, monkeypatch, record_property, failure):
    engine, _ = cloud_store
    config = engine._config
    config.embedding_provider = "openai-compatible"
    config.embedding_base_url = "https://provider.test/v1"
    config.embedding_max_batch_items = 2
    clock = FakeClock()
    monkeypatch.setattr(embedding_maintenance, "time", SimpleNamespace(monotonic=clock.now, time=time.time))
    monkeypatch.setenv("LCM_EMBEDDING_API_KEY", "synthetic-embedding-key")
    _register_profiles(config)
    _append(engine, 20)
    for i in range(8):
        engine._dag.add_node(SummaryNode(session_id="seed", depth=0, summary=f"synthetic leaf {i}",
                                        created_at=float(i), latest_at=float(i)))
    requests = []
    outcomes = []
    states = []
    chunks_recovered = False

    def observe_pass(*args, **kwargs):
        requests.append([])
        assert len(requests) <= 20, "unbounded mixed-outcome chain"
        outcome = run_incremental_embedding_pass(*args, **kwargs)
        outcomes.append(outcome)
        states.append(embedding_maintenance.incremental_embedding_state(config.database_path))
        return outcome

    def transport(*, payload, **_kwargs):
        documents = payload["input"]
        is_summary = documents[0].startswith("synthetic leaf")
        requests[-1].append("summary" if is_summary else "chunk")
        if is_summary or chunks_recovered:
            return embedding_provider.HttpResponse(200, {}, json.dumps({
                "data": [{"index": i, "embedding": [1.0] * 1024} for i in range(len(documents))],
            }).encode())
        assert all(text.startswith("cloud catch-up canary") for text in documents)
        if failure is TimeoutError:
            raise TimeoutError("synthetic chunk transport timeout")
        return embedding_provider.HttpResponse(failure, {}, b"{}")

    monkeypatch.setattr("hermes_lcm.engine.run_incremental_embedding_pass", observe_pass)
    monkeypatch.setattr(embedding_provider, "_default_http_transport", transport)
    _bind_and_drain(engine)

    with closing(sqlite3.connect(config.database_path)) as conn:
        summary_vectors = conn.execute("SELECT COUNT(*) FROM lcm_embedding_vectors").fetchone()[0]
    uncertain = sum(state == "uncertain" for state in _chunk_inflight(engine).values())
    record_property("mixed_outcome", {"requests_by_pass": requests, "uncertain": uncertain})
    # A definitive 400 is retried in halves, so only a rejected chunk fails (#3751);
    # the two-chunk request costs three requests. Other failures are never resent.
    chunk_requests = ["chunk"] * (3 if failure == 400 else 1)
    assert all(corpora.count("chunk") <= len(chunk_requests) for corpora in requests)
    assert requests == [["summary", *chunk_requests], ["summary"], ["summary"], ["summary"]]
    assert (summary_vectors, uncertain) == (8, 0 if failure == 400 else 2)
    assert outcomes[-1] == "summaries=complete:2 chunks=cloud_no_progress_cooldown"
    assert not _chunk_ids(engine)

    clock.advance(599)
    engine._dag.add_node(SummaryNode(session_id="seed", depth=0, summary="synthetic leaf during hold",
                                    created_at=9.0, latest_at=9.0))
    engine._schedule_embedding_maintenance()
    assert engine.drain_embedding_maintenance(10)
    assert requests[-1] == ["summary"]
    assert outcomes[-1] == "summaries=complete:1 chunks=cloud_no_progress_cooldown"
    clock.advance(1)
    engine._schedule_embedding_maintenance()
    assert engine.drain_embedding_maintenance(10)
    assert requests[-1] == chunk_requests
    assert sum(corpora.count("chunk") for corpora in requests) == 2 * len(chunk_requests)

    if failure == 500:
        assert [count for _, count in states] == [1, 2, 3, 4, 5, 6]
        for last, _ in states[1:-1]:
            assert "chunks=cloud_no_progress_cooldown" in last[1]
            assert "chunks: " in last[1]
        chunks_recovered = True
        clock.advance(600)
        engine._schedule_embedding_maintenance()
        assert engine.drain_embedding_maintenance(10)
        assert len(_chunk_ids(engine)) == 20
        assert states[-1][1] == 0


def test_chunks_finish_while_failed_summaries_are_held(cloud_store, monkeypatch):
    engine, _ = cloud_store
    config = engine._config
    config.embedding_max_batch_items = 2
    _append(engine, 8)
    for i in range(8):
        engine._dag.add_node(SummaryNode(session_id="seed", depth=0, summary=f"synthetic leaf {i}",
                                        created_at=float(i), latest_at=float(i)))
    clock = FakeClock()
    monkeypatch.setattr(embedding_maintenance, "time", SimpleNamespace(monotonic=clock.now, time=time.time))
    stub = VoyageStub(clock=clock.now, failures=[
        FailureRule(500, predicate=lambda request: request.payload["model"] == config.embedding_model, once=False),
    ])
    with stub.installed(sleeper=clock.advance):
        _bind_and_drain(engine)
    assert [request.status for request in stub.log if request.model == config.embedding_model] == [500]
    assert [request.status for request in stub.log if request.model != config.embedding_model] == [200] * 4
    assert len(_chunk_ids(engine)) == 8
    last, _ = embedding_maintenance.incremental_embedding_state(config.database_path)
    assert last[1].startswith("summaries=cloud_no_progress_cooldown chunks=complete:2")


@pytest.mark.parametrize("failure", [500, TimeoutError, 401], ids=["500", "timeout", "401"])
def test_failing_provider_stops_before_walking_backlog(cloud_store, monkeypatch, failure):
    engine, _ = cloud_store
    config = engine._config
    config.embedding_provider = "openai-compatible"
    config.embedding_base_url = "https://provider.test/v1"
    config.embedding_max_batch_items = 2
    monkeypatch.setenv("LCM_EMBEDDING_API_KEY", "synthetic-embedding-key")
    _register_profiles(config)
    _append(engine, 10)
    clock = FakeClock()
    monkeypatch.setattr(embedding_maintenance, "time", SimpleNamespace(monotonic=clock.now, time=time.time))
    passes = _observe_chunk_passes(monkeypatch)
    calls = []

    def transport(*, payload, **_kwargs):
        calls.append(tuple(payload["input"]))
        if failure is TimeoutError:
            raise TimeoutError("synthetic transport timeout")
        return embedding_provider.HttpResponse(failure, {}, b"{}")

    monkeypatch.setattr(embedding_provider, "_default_http_transport", transport)
    _bind_and_drain(engine)
    assert (passes, len(calls)) == ([False], 1)
    assert calls[0] == ("cloud catch-up canary 9", "cloud catch-up canary 8")
    assert _chunk_inflight(engine) == ({} if failure == 401 else {"9:0": "uncertain", "10:0": "uncertain"})
    assert not _chunk_ids(engine)
    if failure == 401:
        last, failures = embedding_maintenance.incremental_embedding_state(config.database_path)
        assert failures == 1 and "chunks=error" in last[1] and "authentication failed" in last[1]
    clock.advance(599)
    engine._schedule_embedding_maintenance()
    assert engine.drain_embedding_maintenance(10)
    assert (passes, len(calls)) == ([False], 1)


def test_held_chunk_in_gap_band_does_not_keep_chain_running(cloud_store, monkeypatch, record_property):
    engine, _ = cloud_store
    _seed_messages(engine, [
        (1, "seed", "", "user", "old bound", 1.0),
        (3, "seed", "", "user", "new bound", 3.0),
    ], register=False)
    stub = VoyageStub()
    with stub.installed():
        assert _catchup_pass(engine, 2, incremental=False)["embedded"] == 2
        _seed_messages(engine, [(2, "seed", "", "user", "held gap chunk", 2.0)], register=False)
        with closing(command._embedding_read_connection(engine._store.db_path)) as conn:
            identity = command._chunk_current_profile(conn)["identity_hash"]
        with closing(sqlite3.connect(engine._store.db_path)) as conn, conn:
            conn.execute("DELETE FROM metadata WHERE key GLOB 'chunk_policy_revision*'")
        embedding_maintenance.cloud_bad_requests(engine._store.db_path, identity, ["2:0"])
        passes = _observe_chunk_passes(monkeypatch)
        _bind_and_drain(engine)
        record_property("automatic_passes", len(passes))
        assert (len(passes), len(stub.log) - 1) in {(1, 0), (2, 0)}
    assert record(engine, "chunk")["remaining"] is True
    assert _chunk_ids(engine) == {"1:0", "3:0"}


def test_turn_with_only_held_chunk_runs_one_pass(cloud_store, monkeypatch, tmp_path):
    engine, _ = cloud_store
    _install_host(monkeypatch, tmp_path / "home")
    hermes_lcm.__spec__.loader.exec_module(hermes_lcm)
    monkeypatch.setenv("LCM_DATABASE_PATH", engine._config.database_path)
    monkeypatch.setenv("LCM_EMBEDDINGS_ENABLED", "true")
    monkeypatch.setenv("LCM_EMBEDDING_PROVIDER", "voyage")
    monkeypatch.setenv("LCM_EMBEDDING_MODEL", "voyage-4-lite")
    ctx = _Ctx(_Manager())
    stub = VoyageStub()
    with stub.installed():
        hermes_lcm.register(ctx)
        try:
            _bind_and_drain(engine)
            with closing(command._embedding_read_connection(engine._store.db_path)) as conn:
                identity = command._chunk_current_profile(conn)["identity_hash"]
            embedding_maintenance.cloud_bad_requests(engine._store.db_path, identity, ["1:0"])
            passes = _observe_chunk_passes(monkeypatch)
            ctx.hooks["post_llm_call"][0](
                session_id="bound-once", platform="cli", context_compressor=engine,
                conversation_history=[{"role": "user", "content": "synthetic held-only turn"}],
            )
            assert engine.drain_embedding_maintenance(10)
            assert (passes, len(stub.log)) == ([False], 0)
            assert record(engine, "chunk")["remaining"] is True
        finally:
            ctx.offered.shutdown()


@pytest.mark.parametrize("capacity", [32, 31])
def test_token_bucket_refills_or_stops(cloud_store, monkeypatch, capacity):
    engine, scheduler = cloud_store
    _append(engine, 96)
    clock = FakeClock()
    delays = _scheduler_clock(monkeypatch, scheduler, clock)
    stub = VoyageStub(clock=clock.now, count_tokens=lambda _: 1, tokens_per_minute=capacity)
    assert command._embedding_backfill_batch_size() == 32
    with stub.installed(sleeper=clock.advance):
        _bind_and_drain(engine)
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


@pytest.mark.parametrize(("retry_after", "hold"), [("120", 120), (None, 60), ("7200", 3600)])
def test_rate_limit_delays_once_then_next_trigger_resumes(cloud_store, monkeypatch, caplog, retry_after, hold):
    engine, scheduler = cloud_store
    config = engine._config
    config.embedding_provider = "openai-compatible"
    config.embedding_base_url = "https://provider.test/v1"
    monkeypatch.setenv("LCM_EMBEDDING_API_KEY", "synthetic-embedding-key")
    _register_profiles(config)
    _append(engine, 1)
    clock = FakeClock()
    monkeypatch.setattr(embedding_maintenance, "time", SimpleNamespace(monotonic=clock.now, time=time.time))
    delays = _scheduler_clock(monkeypatch, scheduler, clock)
    calls = []

    def transport(**_kwargs):
        if len(calls) < 2:
            calls.append((clock.now(), 429))
            headers = {} if retry_after is None else {"Retry-After": retry_after}
            return embedding_provider.HttpResponse(429, headers, b"{}")
        calls.append((clock.now(), 200))
        return embedding_provider.HttpResponse(200, {}, json.dumps({
            "data": [{"index": 0, "embedding": [1.0] * 1024}],
        }).encode())

    monkeypatch.setattr(embedding_provider, "_default_http_transport", transport)
    _bind_and_drain(engine)
    assert [delay for delay in delays if delay >= 1] == [hold]
    assert calls == [(0, 429), (hold, 429)]
    assert not _chunk_ids(engine)
    assert embedding_maintenance.incremental_embedding_state(engine._store.db_path)[1] == 2
    warning = next(rec.message for rec in caplog.records
                   if rec.name == embedding_maintenance.__name__ and rec.levelname == "WARNING")
    assert "catch-up backs off before retrying" in warning and "next summary" not in warning
    clock.advance(hold - 1)
    engine._schedule_embedding_maintenance()
    assert engine.drain_embedding_maintenance(10)
    assert calls == [(0, 429), (hold, 429)]
    assert embedding_maintenance.incremental_embedding_state(config.database_path)[0][1] == "cloud_no_progress_cooldown"
    clock.advance(1)
    engine._schedule_embedding_maintenance()
    assert engine.drain_embedding_maintenance(10)
    assert len(_chunk_ids(engine)) == 1
    assert calls == [(0, 429), (hold, 429), (2 * hold, 200)]


@pytest.mark.parametrize(("corpus", "retry_after", "delay"), [
    ("chunks", "75", 75),
    ("summary", "75", 75),
    ("summary", None, 60),
    ("summary", "0", 60),
    ("summary", "-5", 60),
    ("summary", "invalid", 60),
    ("summary", "7200", 3600),
])
def test_openai_rate_limit_keeps_rows_retryable_and_preserves_queued_delay(
    cloud_store, monkeypatch, corpus, retry_after, delay,
):
    engine, scheduler = cloud_store
    config = engine._config
    config.embedding_provider = "openai-compatible"
    config.embedding_base_url = "https://provider.test/v1"
    monkeypatch.setenv("LCM_EMBEDDING_API_KEY", "synthetic-embedding-key")
    _register_profiles(config)
    if corpus == "summary":
        engine._dag.add_node(SummaryNode(session_id="seed", depth=0, summary="synthetic prior leaf",
                                        created_at=1.0, latest_at=1.0))
    else:
        _append(engine, 1)

    clock = FakeClock()
    def scheduler_now():
        return clock.now() if threading.current_thread() is scheduler._worker else time.monotonic()

    monkeypatch.setattr(maintenance_scheduler, "time", SimpleNamespace(monotonic=scheduler_now))
    calls = []

    def transport(*, payload, **_kwargs):
        calls.append((clock.now(), tuple(payload["input"])))
        if len(calls) == 1:
            headers = {} if retry_after is None else {"Retry-After": retry_after}
            return embedding_provider.HttpResponse(429, headers, b"{}")
        return embedding_provider.HttpResponse(200, {}, json.dumps({
            "data": [{"index": 0, "embedding": [1.0] * 1024}],
        }).encode())

    monkeypatch.setattr(embedding_provider, "_default_http_transport", transport)
    delayed = threading.Event()
    schedule = scheduler.schedule

    def observe_schedule(*args, **kwargs):
        accepted = schedule(*args, **kwargs)
        if accepted and kwargs.get("delay", 0) >= 1:
            delayed.set()
        return accepted

    monkeypatch.setattr(scheduler, "schedule", observe_schedule)
    engine.on_session_start("bound-once", context_length=200000)
    assert delayed.wait(5)
    key = engine._rollup_maintenance_key("embeddings")
    try:
        with scheduler._condition:
            assert scheduler._not_before[key] == delay
            with closing(sqlite3.connect(engine._store.db_path)) as conn:
                assert conn.execute("SELECT state FROM lcm_embedding_backfill_inflight").fetchall() == []
            for advance in (delay / 2, delay / 2 - 1):
                clock.advance(advance)
                engine._schedule_embedding_maintenance()
                assert scheduler._not_before[key] == delay
                assert len(calls) == 1
    finally:
        with scheduler._condition:
            clock.advance(delay - clock.now())
            scheduler._condition.notify_all()
    assert engine.drain_embedding_maintenance(10)
    assert calls == [(0, calls[0][1]), (delay, calls[0][1])]
    assert not record(engine, "chunk" if corpus == "chunks" else "summary")["remaining"]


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
        with closing(command._embedding_read_connection(engine._store.db_path)) as conn:
            identity = command._chunk_current_profile(conn)["identity_hash"]
            expected = {chunk.chunk_id for row in conn.execute("SELECT store_id, role, content FROM messages")
                        for chunk in command.chunk_message(*row, policy="conversational")}
            vectors = {row[0] for row in conn.execute(
                "SELECT chunk_id FROM lcm_chunk_vectors WHERE identity_hash=?", (identity,),
            )}
        assert expected == vectors == {"1:0", "2:0", f"{last}:0"}
        assert [request.chunks for request in stub.log] == [2, 1]
        assert record(engine, "chunk")["remaining"] is False
        response = recall(engine, "chunk")
        assert response["provenance"]["coverage"]["chunk"] == "full"
        assert "catching up" not in response.get("degraded_reason", "")


def test_incremental_cloud_drain_certifies_gap_coverage(cloud_store, monkeypatch):
    engine, _ = cloud_store
    _seed_messages(engine, [
        (1, "seed", "", "user", "cobalt lower bound", 1.0),
        (3, "seed", "", "user", "cobalt upper bound", 3.0),
    ], register=False)
    metadata_walks = []
    monkeypatch.setattr(command, "_validate_cloud_chunk_metadata", lambda *a: metadata_walks.append(a))
    with VoyageStub().installed():
        assert _catchup_pass(engine, 2, incremental=False)["embedded"] == 2
        _seed_messages(engine, [(2, "seed", "", "user", "cobalt gap", 2.0)], register=False)
        with closing(command._embedding_read_connection(engine._store.db_path)) as conn:
            identity = command._chunk_current_profile(conn)["identity_hash"]
        with closing(sqlite3.connect(engine._store.db_path)) as conn, conn:
            conn.execute("DELETE FROM metadata WHERE key=?", (f"chunk_policy_revision_through:{identity}",))
        _bind_and_drain(engine)
        assert not metadata_walks
        assert _chunk_ids(engine) == {"1:0", "2:0", "3:0"}
        with closing(command._embedding_read_connection(engine._store.db_path)) as conn:
            assert command._chunk_coverage(conn, identity, 1) == (1, 3, "conversational")
        assert record(engine, "chunk")["remaining"] is False
        response = recall(engine, "chunk")
        assert response["provenance"]["coverage"]["chunk"] == "full"
        assert "catching up" not in response.get("degraded_reason", "")


def test_whole_run_error_stops_then_next_trigger_retries(cloud_store, monkeypatch, caplog):
    engine, _ = cloud_store
    _append(engine, 1)
    engine._dag.add_node(SummaryNode(session_id="seed", depth=0, summary="synthetic prior leaf",
                                    created_at=1.0, latest_at=1.0))
    clock = FakeClock()
    monkeypatch.setattr(embedding_maintenance, "time", SimpleNamespace(monotonic=clock.now, time=time.time))
    passes = _observe_chunk_passes(monkeypatch)
    stub = VoyageStub(failures=[FailureRule(401, sequence=1)])
    with stub.installed():
        _bind_and_drain(engine)
        last, failures = embedding_maintenance.incremental_embedding_state(engine._store.db_path)
        assert failures == 1 and "authentication failed" in last[1]
        assert "it retries after the next turn end or session bind" in caplog.text
        assert [request.status for request in stub.log] == [401]
        assert passes == []  # Summary failure stops before the chunk corpus.
        clock.advance(600)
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
        assert [request.status for request in stub.log] == [500]
        clock.advance(600)
        engine._schedule_embedding_maintenance()
        assert engine.drain_embedding_maintenance(10)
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


@pytest.mark.parametrize("recovers", [True, False], ids=["recovers", "still-limited"])
def test_rate_limit_during_uncertain_retry(cloud_store, monkeypatch, recovers):
    engine, scheduler = cloud_store
    _append(engine, 1)
    clock = FakeClock()
    wall_clock = FakeClock()
    wall_start = time.time()
    monkeypatch.setattr(time, "time", lambda: wall_start + wall_clock.now())
    monkeypatch.setattr(embedding_maintenance, "time", SimpleNamespace(monotonic=clock.now, time=time.time))
    delays = _scheduler_clock(monkeypatch, scheduler, clock)
    passes = _observe_chunk_passes(monkeypatch)

    def rate_limited(request):
        if request.sequence == 2 or (request.sequence == 3 and not recovers):
            wall_clock.advance(1)  # The row's updated_at moves past the first retry cutoff.
            return True
        return False

    stub = VoyageStub(clock=clock.now, failures=[
        FailureRule(500, sequence=1),
        FailureRule(429, predicate=rate_limited, retry_after=120, once=False),
    ])
    with stub.installed(sleeper=clock.advance):
        assert _catchup_pass(engine, 1, incremental=False)["uncertain"] == 1
        _bind_and_drain(engine)
    assert [delay for delay in delays if delay >= 1] == [120]
    assert [request.status for request in stub.log] == [500, 429, 200 if recovers else 429]
    assert passes.count(True) == 2
    assert _chunk_ids(engine) == ({"1:0"} if recovers else set())
    assert _chunk_inflight(engine) == ({} if recovers else {"1:0": "uncertain"})
    identity = embedding_maintenance.database_identity(engine._store.db_path)
    if recovers:
        assert identity not in embedding_maintenance._CLOUD_UNCERTAIN_RETRY_AT
    else:
        assert embedding_maintenance._CLOUD_UNCERTAIN_RETRY_AT.get(identity) == clock.now() + 3600


def test_sustained_rate_limit_backs_off_uncertain_retries(cloud_store, monkeypatch):
    engine, scheduler = cloud_store
    _append(engine, 1)
    clock = FakeClock()
    wall_start = time.time()
    wall_clock = FakeClock()
    monkeypatch.setattr(time, "time", lambda: wall_start + wall_clock.now())
    monkeypatch.setattr(embedding_maintenance, "time", SimpleNamespace(monotonic=clock.now, time=time.time))
    _scheduler_clock(monkeypatch, scheduler, clock)

    def rate_limited(_request):
        wall_clock.advance(1)
        return True

    stub = VoyageStub(clock=clock.now, failures=[
        FailureRule(500, sequence=1),
        FailureRule(429, predicate=rate_limited, retry_after=120, once=False),
    ])
    with stub.installed(sleeper=clock.advance):
        _bind_and_drain(engine)
        assert [request.status for request in stub.log] == [500]
        assert _chunk_inflight(engine) == {"1:0": "uncertain"}
        start = clock.now() + 3601
        for offset in range(0, 7200, 300):
            clock.advance(start + offset - clock.now())
            engine._schedule_embedding_maintenance()
            assert engine.drain_embedding_maintenance(10)
    assert _chunk_inflight(engine) == {"1:0": "uncertain"}
    assert 2 <= stub.counters.rate_limited <= 4


def test_healthy_provider_recovers_five_uncertain_batches_in_one_chain(cloud_store, monkeypatch):
    engine, _ = cloud_store
    engine._config.embedding_max_batch_items = 2
    _append(engine, 10)
    with VoyageStub(failures=[FailureRule(500, predicate=lambda _: True, once=False)]).installed():
        for batches in range(1, 6):
            assert _catchup_pass(engine, 2, incremental=False)["uncertain"] == batches * 2
    passes = _observe_chunk_passes(monkeypatch)
    stub = VoyageStub()
    with stub.installed():
        _bind_and_drain(engine)
    assert passes == [False] + [True] * 5
    assert [(request.status, request.chunks) for request in stub.log] == [(200, 2)] * 5
    assert len(_chunk_ids(engine)) == 10
    assert not _chunk_inflight(engine)
    assert record(engine, "chunk")["operator_retry"] == 0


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


@pytest.mark.parametrize("corpus", ["summary", "chunks"])
def test_bad_request_is_cooled_down_across_triggers(cloud_store, monkeypatch, corpus):
    engine, _ = cloud_store

    def append_row(i):
        if corpus == "summary":
            engine._dag.add_node(SummaryNode(session_id="seed", depth=0, summary=f"synthetic leaf {i}",
                                            created_at=float(i), latest_at=float(i)))
        else:
            _append(engine, 1)

    def embedded_ids():
        if corpus == "chunks":
            return _chunk_ids(engine)
        with closing(sqlite3.connect(engine._store.db_path)) as conn:
            return {str(row[0]) for row in conn.execute("SELECT embedded_id FROM lcm_embedding_meta")}

    append_row(1)
    clock = FakeClock()
    monkeypatch.setattr(embedding_maintenance, "time", SimpleNamespace(monotonic=clock.now, time=time.time))
    stub = VoyageStub(clock=clock.now, failures=[FailureRule(400, sequence=1)])
    with stub.installed(sleeper=clock.advance):
        _bind_and_drain(engine)
        clock.advance(3599)
        append_row(2)
        engine._schedule_embedding_maintenance()
        assert engine.drain_embedding_maintenance(10)
        assert [request.status for request in stub.log] == [400, 200]
        assert embedded_ids() == ({"2:0"} if corpus == "chunks" else {"2"})
        clock.advance(1)
        engine._schedule_embedding_maintenance()
        assert engine.drain_embedding_maintenance(10)
    assert [request.status for request in stub.log] == [400, 200, 200]
    assert embedded_ids() == ({"1:0", "2:0"} if corpus == "chunks" else {"1", "2"})


def test_partly_embedded_message_retries_uncertain_chunk_when_stalled(cloud_store, monkeypatch):
    engine, _ = cloud_store
    engine._config.embedding_max_batch_items = 1
    content = "cobalt catches up. " * 540
    store_id = engine._store.append("seed", {"role": "user", "content": content})
    chunks = command.chunk_message(store_id, "user", content, policy="conversational")
    calls = []
    run = command._chunk_backfill_run

    def observe(*args, **kwargs):
        report = run(*args, **kwargs)
        calls.append((kwargs["retry_uncertain"], report["embedded"], bool(report["remaining"]), report["uncertain"]))
        return report

    monkeypatch.setattr(command, "_chunk_backfill_run", observe)
    stub = VoyageStub(failures=[FailureRule(500, sequence=2)])
    with stub.installed():
        _bind_and_drain(engine)
    assert set(_chunk_ids(engine)) == {chunk.chunk_id for chunk in chunks}, calls
    assert len(stub.log) == len(chunks) + 1
    assert calls[-2:] == [(False, 0, True, 1), (True, 1, False, 0)]
    assert record(engine, "chunk")["operator_retry"] == 0


def _catchup_pass(engine, limit, *, incremental, policy=""):
    return command._chunk_backfill_run(
        engine._config, engine._store.db_path, apply=True, limit=limit, policy=policy,
        incremental=incremental, retry_uncertain=False, confirm_raw_text=not incremental,
    )


@pytest.mark.parametrize("enabled", [True, False])
def test_boolean_backlog_and_recall_disclosure(cloud_store, monkeypatch, enabled):
    engine, _ = cloud_store
    engine._config.embedding_auto_catchup_enabled = enabled
    engine._config.embedding_max_batch_items = 1
    clock = FakeClock()
    monkeypatch.setattr(embedding_maintenance, "time", SimpleNamespace(monotonic=clock.now, time=time.time))
    document_attempts = 0

    def reject(request):
        nonlocal document_attempts
        if request.payload["input_type"] != "document":
            return False
        document_attempts += 1
        return document_attempts >= 3

    stub = VoyageStub(failures=[FailureRule(401, predicate=reject, once=False)])
    with stub.installed():
        _append(engine, 1)
        assert _catchup_pass(engine, 1, incremental=False)["embedded"] == 1
        _append(engine, 3)
        engine._store.append("seed", {"role": "user", "content": "cobalt catches up. " * 540})
        assert record(engine, "chunk")["remaining"] is True
        assert "chunk semantic index catching up" in recall(engine, "chunk")["degraded_reason"]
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
        clock.advance(600)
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
            try:
                drained = engine.drain_embedding_maintenance(10)
            finally:
                try:
                    engine.shutdown()
                    scheduler.quiesce(5)
                finally:
                    embedding_maintenance._STOP_EMBEDDING_MAINTENANCE.clear()
        assert drained


def test_manual_cloud_chunks_still_require_raw_text_confirmation(cloud_store):
    engine, _ = cloud_store
    _append(engine, 1)
    stub = VoyageStub()
    with stub.installed():
        result = command.handle_lcm_command("embed backfill --corpus chunks --apply", engine)
        direct = command._chunk_backfill_run(
            engine._config, engine._store.db_path, apply=True, limit=1, retry_uncertain=False,
            policy="", incremental=True,
        )
    assert "status: refused" in result
    assert "the chunk corpus derives provider input from RAW, VERBATIM message text" in result
    assert "Re-run with `--confirm-raw-text` to acknowledge sending it" in result
    assert "--confirm-raw-text" in direct
    assert not stub.log and not _chunk_ids(engine)


# With the automatic catch-up on, a missing chunk profile is now registered and
# embedded (issue 3270; see tests/test_issue_3270_auto_register.py). This test
# keeps the off case: summary maintenance alone, as before.
@pytest.mark.parametrize("enabled", [False], ids=["off"])
def test_missing_chunk_profile_preserves_summary_maintenance(cloud_store, monkeypatch, enabled):
    engine, _ = cloud_store
    config = engine._config
    assert config.embedding_auto_catchup_enabled is True
    if not enabled:
        config.embedding_auto_catchup_enabled = False
    config.embedding_max_batch_items = 1
    with closing(sqlite3.connect(engine._store.db_path)) as conn, conn:
        conn.execute("DELETE FROM lcm_embedding_profile WHERE task='chunk'")
    _append(engine, 1)
    for i in (1, 2):
        engine._dag.add_node(SummaryNode(session_id="seed", depth=0, summary=f"synthetic leaf {i}",
                                        created_at=float(i), latest_at=float(i)))
    calls = []

    def observe(module, name):
        original = getattr(module, name)

        def observed(*args, **kwargs):
            calls.append(name)
            return original(*args, **kwargs)

        monkeypatch.setattr(module, name, observed)

    observe(command, "_validate_cloud_chunk_metadata")
    observe(embedding_provider, "probe_provider_availability")
    observe(command, "_embedding_backfill_summary_run")
    observe(command, "_chunk_backfill_run")
    stub = VoyageStub()
    with stub.installed():
        _bind_and_drain(engine)
    last, failures = embedding_maintenance.incremental_embedding_state(engine._store.db_path)
    assert last[1] == "summaries=complete:1"
    assert failures == 0
    assert calls == ["_validate_cloud_chunk_metadata", "probe_provider_availability", "_embedding_backfill_summary_run"]
    assert [request.chunks for request in stub.log] == [1]
    with closing(sqlite3.connect(engine._store.db_path)) as conn:
        assert conn.execute("SELECT task FROM lcm_embedding_profile").fetchall() == [("summary",)]
        assert conn.execute("SELECT COUNT(*) FROM lcm_embedding_vectors").fetchone()[0] == 1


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
