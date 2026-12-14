"""Long-context Codex variants keep the host window without asking host metadata (#2231, #3596)."""

import sys
from types import ModuleType

import pytest

from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine


class _PoisonedMetadata(ModuleType):
    """Records and refuses any name LCM-X would import from agent.model_metadata."""

    def __init__(self):
        super().__init__("agent.model_metadata")
        self.lookups = []

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        self.lookups.append(name)
        raise AssertionError(f"LCM-X read agent.model_metadata.{name}")


@pytest.mark.parametrize("model", ["gpt-5.6-sol-900k", "openai/gpt-5.6-sol-900k"])
def test_codex_900k_variant_window_passes_through_without_host_metadata(monkeypatch, tmp_path, model):
    metadata = _PoisonedMetadata()
    monkeypatch.setitem(sys.modules, "agent.model_metadata", metadata)
    engine = LCMEngine(config=LCMConfig(database_path=str(tmp_path / "codex-900k.db")))
    try:
        engine.update_model(model=model, provider="openai-codex", context_length=900_000)

        assert engine.context_length == 900_000
        assert engine.threshold_tokens == int(900_000 * engine.context_threshold)
        assert metadata.lookups == []
    finally:
        engine.shutdown()
