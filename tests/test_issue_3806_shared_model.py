"""One slow call admitted in the gap between turns can still hold a serial model (#3806)."""

import threading

import pytest

from tests.test_787_slice1_background_leaf_prep import SUMMARY, _isolated as _isolated, _view, provider as provider
from hermes_lcm.config import LCMConfig
from hermes_lcm.leaf_prep import compress_in_flight
from hermes_lcm.engine import LCMEngine


class ModelBusy(AssertionError):
    """The foreground call has no slot at a shared endpoint."""


@pytest.mark.parametrize("enabled", [False, pytest.param(True, marks=pytest.mark.xfail(
    strict=True, raises=ModelBusy, reason="#3806: an admitted request keeps the only model slot",
))], ids=["off", "prepared"])
def test_a_turn_can_start_while_an_idle_chat_prepares(tmp_path, _isolated, provider, enabled):
    config = LCMConfig(
        database_path=str(tmp_path / "test.db"), background_leaf_prep_enabled=enabled,
        background_merge_prep_enabled=enabled, leaf_chunk_tokens=40_000,
        background_leaf_prep_max_calls=12, depth_target_ratio=0.60,
    )
    engine = LCMEngine(config=config)
    engine.on_session_start("idle", platform="telegram", context_length=240_000, conversation_id="idle")
    slot, admitted, finish = threading.Lock(), threading.Event(), threading.Event()

    def slow_summary(prompt):
        with slot:
            admitted.set()
            assert finish.wait(20)
            return SUMMARY

    provider.result = slow_summary
    try:
        history = _view(185)[1:]
        engine.ingest(history)
        engine.last_prompt_tokens = 180_001
        engine._prepare_leaves_after_turn(history)
        if enabled:
            assert admitted.wait(20)
        _isolated.mark_turn("other", "next", active=True)
        if not slot.acquire(blocking=False):
            raise ModelBusy("the next request would queue behind the summary")
        slot.release()
    finally:
        finish.set()
        _isolated.mark_turn("other", "next")
        assert _isolated.wait_idle(30)
        engine.shutdown()


def test_switching_an_opted_in_chat_to_local_stops_new_busy_calls(tmp_path, _isolated, provider, monkeypatch):
    from tests.test_preparation_defaults import CLOUD, LOCAL
    from tests.test_787_slice1_background_leaf_prep import _turn_end

    monkeypatch.setenv("LCM_BACKGROUND_LEAF_PREP_ENABLED", "true")
    monkeypatch.setattr("hermes_lcm.config._load_hermes_config_yaml", lambda *a: {"model": CLOUD})
    config = LCMConfig.from_env()
    config.database_path = str(tmp_path / "test.db")
    engine = LCMEngine(config=config)
    engine.on_session_start("idle", platform="telegram", context_length=240_000, conversation_id="idle")
    try:
        _isolated.mark_turn("other", "busy", active=True)
        with compress_in_flight(config):
            _turn_end(engine, _view(185), tokens_now=180_001)
            engine.update_model("chat", 240_000, **LOCAL)
        assert _isolated.wait_idle(10) and not provider.calls
        _turn_end(engine, _view(185), tokens_now=180_001)
        assert config.background_leaf_prep_enabled and not provider.calls
        _isolated.mark_turn("other")
        assert _isolated.wait_idle(10) and provider.calls
    finally:
        _isolated.mark_turn("other")
        engine.shutdown()
