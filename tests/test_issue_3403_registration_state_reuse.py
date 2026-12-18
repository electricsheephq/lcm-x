"""Cloud registration state when a new store lands at a reused database key."""

from contextlib import closing, contextmanager
from types import SimpleNamespace

import pytest

from hermes_lcm import command, embedding_maintenance as maintenance
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from tests.behaviour.voyage_stub import FailureRule, FakeClock, VoyageStub
from tests.test_issue_3270_auto_register import MODEL_A, _health_and_guidance, _seed


_COMPLETE = "summaries=complete:1 chunks=complete:1"


@contextmanager
def _store_at(path):
    config = LCMConfig(
        database_path=str(path),
        embeddings_enabled=True,
        embedding_provider="voyage",
        embedding_model=MODEL_A,
        temporal_rollups_enabled=False,
    )
    engine = LCMEngine(config=config, hermes_home=str(path.parent / "home"))
    try:
        engine._ensure_storage()
        _seed(engine, stop=1)
        yield engine
    finally:
        engine.shutdown()


def _remove_database(path):
    path.unlink()
    for suffix in ("-wal", "-shm"):
        path.with_name(path.name + suffix).unlink(missing_ok=True)


@pytest.fixture
def reused_db_path(tmp_path, monkeypatch):
    monkeypatch.setattr(maintenance, "_cloud_registration_database", lambda db: (maintenance.database_identity(db),))
    return tmp_path / "embedding.db"


def test_recreated_store_status_ignores_old_registration_receipt(reused_db_path):
    path = reused_db_path
    with VoyageStub().installed():
        with _store_at(path) as original:
            config = original._config
            assert maintenance.run_incremental_embedding_pass(path, config) == _COMPLETE
            expected = command._configured_cloud_embedding_profiles(config)
            key = maintenance._cloud_setup_key(maintenance._cloud_registration_database(path), expected)
            receipt = maintenance._CLOUD_ACTIVE_SETUPS[key]

        _remove_database(path)
        with _store_at(path) as fresh:
            with closing(command._embedding_read_connection(path)) as conn:
                # The case under test exists only while the fresh store has no profile table.
                assert conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='lcm_embedding_profile'"
                ).fetchone() is None
            health, guidance = _health_and_guidance(fresh)
            status = "\n".join(command._embedding_maintenance_status_lines(fresh))
            assert all("catching up" in output for output in (health, guidance, status))
            with closing(command._embedding_read_connection(path)) as conn:
                assert maintenance._cloud_setup_was_active(conn, receipt) is False


def test_recreated_store_registers_on_its_first_pass(reused_db_path):
    path = reused_db_path
    with VoyageStub().installed():
        with _store_at(path) as original:
            assert maintenance.run_incremental_embedding_pass(path, original._config) == _COMPLETE

    _remove_database(path)
    with VoyageStub().installed() as stub, _store_at(path) as fresh:
        # Without the table check this pass raised "no such table" on the remembered setup,
        # made no provider request, and re-armed a hold on every later pass.
        assert maintenance.run_incremental_embedding_pass(path, fresh._config) == _COMPLETE
        assert stub.log, "the fresh store made no provider request"
        assert maintenance._cloud_registration_database(path) not in maintenance._CLOUD_REGISTRATION_HOLDS


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="#3403: a registration hold is inherited by a database recreated at the same registration key",
)
def test_recreated_store_can_register_during_old_hold(reused_db_path, monkeypatch):
    path = reused_db_path
    clock = FakeClock()
    monkeypatch.setattr(maintenance, "time", SimpleNamespace(monotonic=clock.now, time=clock.now))

    with VoyageStub(clock=clock.now, failures=[
        FailureRule(401, predicate=lambda request: request.payload["model"] == MODEL_A, once=False),
    ]).installed() as failing:
        with _store_at(path) as original:
            outcome = maintenance.run_incremental_embedding_pass(path, original._config)
            if outcome != "auto_register_unavailable" or not any(request.status == 401 for request in failing.log):
                pytest.fail(f"Expected a failed registration probe, got {outcome!r}")

    _remove_database(path)
    with VoyageStub(clock=clock.now).installed(), _store_at(path) as fresh:
        outcome = maintenance.run_incremental_embedding_pass(path, fresh._config)
        if outcome not in ("auto_register_cooldown", _COMPLETE):
            pytest.fail(f"Unexpected fresh-store maintenance outcome: {outcome!r}")
        assert outcome == _COMPLETE
