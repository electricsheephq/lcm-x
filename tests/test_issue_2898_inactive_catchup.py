"""Offline checks for the base call and read contracts of inactive catch-up."""

import sqlite3
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import create_autospec

import pytest

import hermes_lcm
from hermes_lcm import command, embedding_maintenance, embedding_provider, engine, maintenance_scheduler
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryNode
from hermes_lcm.vector_store import VectorStore
from tests.test_issue_622_slow_load import _Ctx, _install_host, _Manager
from tests.test_issue_1014_incremental_embedding import FakeProvider


@pytest.fixture
def scheduled_engine(tmp_path, monkeypatch):
    config = LCMConfig(database_path=str(tmp_path / "inactive.db"), embeddings_enabled=True,
                       embedding_provider="fastembed", embedding_model="BAAI/bge-small-en-v1.5",
                       temporal_rollups_enabled=False)
    instance = engine.LCMEngine(config=config, hermes_home=str(tmp_path / "home"))
    with closing(VectorStore(config.database_path, config=config)) as store:
        for task in ("summary", "chunk"):
            store.register_profile(config.embedding_model, config.embedding_provider, 2, task=task)
    instance._dag.add_node(SummaryNode(session_id="seed", depth=0, summary="Synthetic leaf", created_at=1, latest_at=1))
    instance._store.append("seed", {"role": "user", "content": "Synthetic message"})
    jobs = []
    scheduler = maintenance_scheduler._RollupMaintenanceScheduler(kind="incremental embedding")
    monkeypatch.setattr(maintenance_scheduler, "_EMBEDDING_MAINTENANCE_SCHEDULER", scheduler)
    monkeypatch.setattr(scheduler, "schedule", lambda key, job, **options: jobs.append((job, options)))
    # conftest.py already replaces start_local_model_prepare. A second replacement here would be undone last and
    # leave conftest.py's stand-in behind for every later test.
    monkeypatch.setattr(embedding_provider, "probe_provider_availability",
                        lambda config: {"available": True, "detail": "synthetic"})
    monkeypatch.setattr(command, "resolve_provider", lambda config, **kw:
                        FakeProvider(config.embedding_provider, config.embedding_model))
    yield instance, jobs
    instance.shutdown()


@pytest.mark.parametrize("provider,enabled,catchup", [
    ("fastembed", True, True), ("voyage", False, True), ("voyage", True, False),
], ids=["fastembed", "embeddings-off", "catchup-off"])
def test_schedule_skips_connection_when_config_disables_catchup(scheduled_engine, monkeypatch, provider, enabled, catchup):
    instance, jobs = scheduled_engine
    config = instance._config
    config.embedding_provider = provider
    config.embeddings_enabled = enabled
    if hasattr(config, "embedding_auto_catchup_enabled"):
        config.embedding_auto_catchup_enabled = catchup
    reads = []

    def connection(_):
        reads.append(True)
        raise RuntimeError("synthetic connection failure")

    monkeypatch.setattr(type(instance._store), "connection", property(connection))
    instance._schedule_embedding_maintenance()
    assert (len(jobs), reads) == (int(enabled), [])
    if jobs:
        assert jobs[0][1]["handoff"] is (provider == "fastembed")


@pytest.mark.parametrize("failure,expected_reads", [
    ("connection", ["connection"]),
    ("summary", ["connection", "summary"]),
    ("chunk", ["connection", "summary", "chunk"]),
], ids=["connection", "summary", "chunk"])
def test_schedule_treats_cloud_profile_read_failure_as_inactive(
    scheduled_engine, monkeypatch, caplog, failure, expected_reads,
):
    instance, jobs = scheduled_engine
    instance._config.embedding_provider = "voyage"
    monkeypatch.setattr(embedding_provider, "probe_provider_availability",
                        lambda config: {"available": False, "detail": "synthetic missing key"})
    reads = []

    def execute(sql):
        task = "summary" if "'summary'" in sql else "chunk"
        reads.append(task)
        if failure == task:
            raise sqlite3.OperationalError("synthetic profile read failure")
        return SimpleNamespace(fetchone=lambda: (None, None, "voyage"))

    def connection(_):
        reads.append("connection")
        if failure == "connection":
            raise RuntimeError("synthetic connection failure")
        return SimpleNamespace(execute=execute)

    monkeypatch.setattr(type(instance._store), "connection", property(connection))
    instance._schedule_embedding_maintenance()
    assert (len(jobs), reads) == (1, expected_reads)
    assert jobs[0][1]["handoff"] is False
    assert "could not schedule background incremental embedding" not in caplog.text


def test_turn_end_fastembed_never_reads_connection(tmp_path, monkeypatch):
    _install_host(monkeypatch, tmp_path / "home")
    hermes_lcm.__spec__.loader.exec_module(hermes_lcm)
    monkeypatch.setenv("LCM_DATABASE_PATH", str(tmp_path / "turn.db"))
    monkeypatch.setenv("LCM_EMBEDDINGS_ENABLED", "true")
    monkeypatch.setenv("LCM_EMBEDDING_PROVIDER", "fastembed")
    ctx = _Ctx(_Manager())
    hermes_lcm.register(ctx)
    instance = ctx.offered
    try:
        calls, reads = [], []

        def ingest(history):
            calls.append(history)
            instance._last_ingest_attribution = {"rows_written": 1}
            return 1

        def connection(_):
            reads.append(True)
            raise RuntimeError("synthetic connection failure")

        monkeypatch.setattr(instance, "ingest", ingest)
        monkeypatch.setattr(type(instance._store), "connection", property(connection))
        history = [{"role": "user", "content": "Synthetic turn"}]
        ctx.hooks["post_llm_call"][0](context_compressor=instance, conversation_history=history)
        assert calls == [history]
        assert reads == []
    finally:
        instance.shutdown()


# The stand-ins use the parameter lists at a8b83db6. Autospec validates before
# forwarding the original arguments to the real implementation.
def _embedding_pending_rows(conn, identity_hash, limit): ...


def _embedding_backfill_summary_run(config, db_path, *, apply, limit, retry_uncertain,
                                    include_next_hint=True, expected_dtype=None, stop_event=None,
                                    maintenance_slice=0.0): ...


def _chunk_pending_rows(conn, identity_hash, policy, limit, *, incremental=False, whole_messages=False,
                        record_progress=False, include_boundaries=True, include_partials=True, chunk_cache=None,
                        partial_window=None, partial_turn=0, gap_scan_state=None): ...


def _chunk_backfill_run(config, db_path, *, apply, limit, retry_uncertain, policy, confirm_raw_text=False,
                        include_next_hint=True, expected_dtype=None, incremental=False, stop_event=None,
                        maintenance_slice=0.0): ...


def _embedding_authorized_uncertain_rows(conn, identity_hash, limit, retry_before=None): ...


def _chunk_authorized_uncertain_rows(conn, identity_hash, policy, limit, retry_before=None, chunk_cache=None): ...


def _record(db_path, outcome, failure): ...


def _run_pass(db_path, config, breaker, slice_state=None): ...


def _scan_frontier(db_path, command): ...


def run_incremental_embedding_pass(db_path, config, *, breaker=None, slice_state=None): ...


def _automatic_chunks_allowed(config): ...


def _stand_in(monkeypatch, module, signature):
    name = signature.__name__
    stand_in = create_autospec(signature, side_effect=getattr(module, name))
    monkeypatch.setattr(module, name, stand_in)
    return stand_in


@pytest.mark.parametrize("module,signature", [
    (embedding_maintenance, _record),
    (embedding_maintenance, _run_pass),
    (embedding_maintenance, _scan_frontier),
    (engine, run_incremental_embedding_pass),
    (embedding_maintenance, _automatic_chunks_allowed),
    (command, _embedding_backfill_summary_run),
    (command, _chunk_backfill_run),
    (command, _embedding_pending_rows),
    (command, _chunk_pending_rows),
    (command, _embedding_authorized_uncertain_rows),
    (command, _chunk_authorized_uncertain_rows),
], ids=lambda item: item.__name__.rsplit(".", 1)[-1])
def test_fastembed_pass_uses_base_call_shapes(scheduled_engine, monkeypatch, module, signature):
    instance, jobs = scheduled_engine
    stand_in = _stand_in(monkeypatch, module, signature)
    instance._schedule_embedding_maintenance()
    assert len(jobs) == 1
    for _ in range(4):
        job, _options = jobs.pop(0)
        job()
        _, failures = embedding_maintenance.incremental_embedding_state(instance._config.database_path)
        assert failures == 0, embedding_maintenance.incremental_embedding_state(instance._config.database_path)
    assert stand_in.called


def test_store_chunk_policy_uses_base_call_shape(scheduled_engine, monkeypatch):
    instance, _ = scheduled_engine
    stand_in = _stand_in(monkeypatch, embedding_provider, _automatic_chunks_allowed)
    instance._store.append("seed", {"role": "user", "content": "Synthetic append"})
    stand_in.assert_called_once()


@pytest.mark.parametrize("retry_uncertain", [False, True], ids=["pending", "retry-uncertain"])
@pytest.mark.parametrize("corpus", ["summary", "chunks"])
def test_manual_backfill_uses_base_call_shapes(scheduled_engine, monkeypatch, corpus, retry_uncertain):
    instance, _ = scheduled_engine
    backfill = _embedding_backfill_summary_run if corpus == "summary" else _chunk_backfill_run
    if retry_uncertain:
        reader = _embedding_authorized_uncertain_rows if corpus == "summary" else _chunk_authorized_uncertain_rows
    else:
        reader = _embedding_pending_rows if corpus == "summary" else _chunk_pending_rows
    backfill_call = _stand_in(monkeypatch, command, backfill)
    reader_call = _stand_in(monkeypatch, command, reader)
    flags = " --retry-uncertain" if retry_uncertain else ""
    result = command.handle_lcm_command(f"embed backfill --corpus {corpus} --apply{flags}", instance)
    assert "status: complete" in result, result
    backfill_call.assert_called_once()
    assert reader_call.called
    assert all("retry_before" not in call.kwargs for call in reader_call.call_args_list)
