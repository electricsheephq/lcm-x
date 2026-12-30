"""Default compaction gate and operator status diagnostics."""

import json
import logging
from pathlib import Path

import pytest

from hermes_lcm import command
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from tests.test_command_status import status_engine


WINDOW = 1_000_000
TRIGGER = 500_000


@pytest.fixture
def make_engine(tmp_path):
    engines = []

    def create(**options):
        root = tmp_path / str(len(engines))
        root.mkdir()
        config = LCMConfig(
            database_path=str(root / "lcm.db"), context_threshold=0.5,
            temporal_rollups_enabled=False, embeddings_enabled=False, **options,
        )
        eng = LCMEngine(config=config, hermes_home=str(root))
        engines.append(eng)
        return eng

    yield create
    for eng in engines:
        eng.shutdown()


def bind(eng, session="session", **kwargs):
    eng.on_session_start(session, platform="cli", context_length=WINDOW, **kwargs)


def warnings(caplog):
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING and "defer ceiling" in r.getMessage()]


def deferral_levels(caplog):
    return [r.levelno for r in caplog.records if r.getMessage().startswith("LCM automatic compaction deferred:")]


def test_g_off_is_quiet_and_preserves_status_bytes(make_engine, caplog, tmp_path, monkeypatch):
    eng = make_engine(absolute_threshold_tokens=TRIGGER)
    with caplog.at_level(logging.DEBUG):
        bind(eng)
        eng.update_model("wide", WINDOW)
        eng.update_from_response({})
        assert eng.should_compress(TRIGGER) is True
    assert warnings(caplog) == []
    assert deferral_levels(caplog) == []

    default_engine = status_engine(tmp_path, "bound", monkeypatch)
    expected = json.loads((Path(__file__).parent / "fixtures" / "command_status.json").read_text())
    assert command.handle_lcm_command("status", default_engine).replace(str(tmp_path), "<tmp>") == expected["bound"]
    assert not any("defer_ceiling" in line for line in command.handle_lcm_command("status", eng).splitlines())
