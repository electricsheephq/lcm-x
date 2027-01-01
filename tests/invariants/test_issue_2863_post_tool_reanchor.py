"""I1: report post-tool compaction progress only when Hermes can re-anchor the turn."""

import sys
from types import ModuleType

import pytest

from hermes_lcm import compaction
from tests.harness import engine_context, pin_char_counter


HOMES = ("agent.compaction.turn.preflight_flow", "agent.turn_preflight")  # from Hermes v1.1.2 on, and before


@pytest.mark.parametrize("home", HOMES)
@pytest.mark.parametrize("capability", ["capable", "incapable", "unreadable"])
def test_long_turn_recovery_requires_post_tool_reanchor(tmp_path, monkeypatch, capability, home):
    def reanchors(*, current_turn_user_idx):
        pass

    def old_preflight():
        pass

    preflight = ModuleType(home)
    preflight.compress_after_tool_results = reanchors if capability == "capable" else old_preflight
    if capability == "unreadable":
        preflight.compress_after_tool_results.__signature__ = "unreadable"
    for name in HOMES:
        monkeypatch.setitem(sys.modules, name, preflight if name == home else None)
    pin_char_counter(monkeypatch)

    @compaction._reports_progress
    def shorten(self, messages, *args, **kwargs):
        return [{**messages[0], "content": "short"}]

    monkeypatch.setattr(compaction.CompactionMixin, "compress", shorten)
    compaction._host_has_post_tool_reanchor.cache_clear()
    try:
        with engine_context(tmp_path, window=32768, embeddings_enabled=False) as engine:
            capable = capability == "capable"
            assert hasattr(engine, "_last_compression_made_progress") is capable
            # Subsequent hooks use the capability cached on initialization.
            monkeypatch.setitem(sys.modules, home, None)
            messages = [{"role": "user", "content": "A long current objective. " * 100}]
            assert engine.compress(messages, current_tokens=1000) == [{"role": "user", "content": "short"}]
            assert getattr(engine, "_last_compression_made_progress", False) is capable
            engine._verify_compaction_cleared_threshold = True
            engine.awaiting_real_usage_after_compression = True
            engine.update_from_response({})
            assert engine._verify_compaction_cleared_threshold is (not capable)
            assert engine.awaiting_real_usage_after_compression is (not capable)
    finally:
        compaction._host_has_post_tool_reanchor.cache_clear()


def test_without_a_home_there_is_no_post_tool_reanchor(monkeypatch):
    for name in HOMES:
        monkeypatch.setitem(sys.modules, name, None)
    compaction._host_has_post_tool_reanchor.cache_clear()
    try:
        assert compaction._host_has_post_tool_reanchor() is False
    finally:
        compaction._host_has_post_tool_reanchor.cache_clear()
