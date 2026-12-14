"""#3596: the Codex OAuth route budgets against the window the host passes."""

from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine


def _engine(tmp_path):
    return LCMEngine(config=LCMConfig(
        context_threshold=0.75,
        database_path=str(tmp_path / "codex-host-window.db"),
    ))


def test_codex_route_keeps_host_window_above_old_fallback_table(tmp_path):
    engine = _engine(tmp_path)
    try:
        engine.update_model(model="gpt-5.6-sol", provider="openai-codex", context_length=500_000)

        assert engine.context_length == 500_000
        assert engine.context_threshold == 0.75
        assert engine.threshold_tokens == int(500_000 * 0.75)
        status = engine.get_status()
        assert status["context_length"] == 500_000
        assert status["threshold_tokens"] == int(500_000 * 0.75)
    finally:
        engine.shutdown()


def test_lower_update_model_window_replaces_higher_on_same_codex_route(tmp_path):
    # When a provider overflow error states a lower limit, Hermes passes it in a second update_model().
    engine = _engine(tmp_path)
    try:
        engine.update_model(model="gpt-5.6-sol", provider="openai-codex", context_length=500_000)
        assert engine.threshold_tokens == int(500_000 * 0.75)

        engine.update_model(model="gpt-5.6-sol", provider="openai-codex", context_length=272_000)

        assert engine.context_length == 272_000
        assert engine.threshold_tokens == int(272_000 * 0.75)
        status = engine.get_status()
        assert status["context_length"] == 272_000
        assert status["threshold_tokens"] == int(272_000 * 0.75)
    finally:
        engine.shutdown()
