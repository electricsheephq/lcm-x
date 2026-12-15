"""Read contract for the engine's public compression-status property.

No supported Hermes (>=1.0.3) assigns ``last_compression_status``: its compressor attempt snapshot restores instance
fields only (``agent/conversation_compression.py`` ``_COMPRESSOR_ATTEMPT_STATE_FIELDS``), so the property is read-only
again (#3586). These tests pin what the host reads.
"""

from __future__ import annotations

import pytest

from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine


@pytest.fixture
def engine(tmp_path):
    return LCMEngine(config=LCMConfig(database_path=str(tmp_path / "status.db")))


def test_last_compression_status_starts_idle(engine):
    assert engine.last_compression_status == "idle"


@pytest.mark.parametrize("status", ["compressed", "sanitized", "noop", ""])
def test_last_compression_status_reports_the_engine_status(engine, status):
    engine._last_compression_status = status

    assert engine.last_compression_status == status
