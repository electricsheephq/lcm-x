"""Run by tests/test_leftover_guard.py in a process of its own: some of these tests leave something behind on purpose."""

import pytest

from hermes_lcm import command, embedding_maintenance, embedding_provider, engine_registry
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine

ORIGINAL = embedding_provider.probe_provider_availability
KEPT = []


@pytest.fixture(scope="module", autouse=True)
def replaced_for_the_file():
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(command, "resolve_provider", None)
        yield


@pytest.fixture(scope="module", autouse=True)
def left_by_the_file():
    engine_registry.use_cold_lcm_engine = None


def test_leaves_a_function(replaced_for_the_file):
    embedding_provider.probe_provider_availability = lambda config: {}
    command.resolve_provider = lambda config: None


def test_after_it_the_function_is_back():
    assert embedding_provider.probe_provider_availability is ORIGINAL
    assert command.resolve_provider is None  # a fixture of the whole file keeps its replacement


def test_leaves_none():
    embedding_provider.probe_provider_availability = None


def test_after_none_the_function_is_back():
    assert embedding_provider.probe_provider_availability is ORIGINAL


def test_leaves_a_method(monkeypatch):
    LCMEngine.shutdown = lambda self: None


def test_undone_last(monkeypatch):  # conftest.py replaces this one as well (#2898)
    monkeypatch.setattr(embedding_maintenance, "start_local_model_prepare", lambda *a, **kw: False)


def test_undoes_its_replacement(monkeypatch):
    monkeypatch.setattr(embedding_provider, "probe_provider_availability", lambda config: {})


def test_leaves_an_engine(tmp_path):
    engine = LCMEngine(config=LCMConfig(database_path=str(tmp_path / "lcm.db"), embeddings_enabled=False,
                                        temporal_rollups_enabled=False), hermes_home=str(tmp_path / "home"))
    KEPT.append(engine)
    engine.on_session_start("left", platform="cli", context_length=200_000)
    assert engine_registry.has_resident_lcm_engine()


def test_after_it_no_engine_is_registered():
    assert not engine_registry.has_resident_lcm_engine()
    KEPT.pop().shutdown()
