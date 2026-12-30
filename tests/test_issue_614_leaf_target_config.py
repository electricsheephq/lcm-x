"""#614: the leaf summary target is configuration (ratio / min / max).

The target is min(max, max(min, int(source_tokens * ratio))) and the L1 call receives twice the target as
max_tokens. The v0.27.0 phase-0 defaults hold the target at 2,000 tokens for every source size."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.date_settings import PLAIN_SUMMARIES

import hermes_lcm.engine as lcm_engine
import hermes_lcm.escalation as escalation
import hermes_lcm.survival_fit as survival_fit
import hermes_lcm.tokens as tokens
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.summary_stamps import without_span

PAD = " alpha beta gamma delta"
ACCEPTED = "Earlier turns.\nExpand for details about: turns"

# The fixture source sizes stay the same; phase 0 holds every target at 2,000 tokens.
DEFAULT_LEAF_BUDGETS = [[8633, 2000], [7, 2000], [28758, 2000], [7, 2000], [92008, 2000], [7, 2000]]
# #605 F2: the three 7-token leaves are written verbatim with no call (at the base each made a level 1 call of
# 4000 and a level 2 call of 2000 max tokens, both rejected as not shorter, then took that same level 3).
DEFAULT_MAX_TOKENS = [4000, 4000, 4000]
BASE_LEAF_NODES = [(7, 7), (7, 7), (7, 7), (8633, 12), (28758, 12), (92008, 12)]


@pytest.fixture(autouse=True)
def _pin_lcm_char_counter(monkeypatch):
    """Same counter for every run (#615): LCM's character estimate, no host estimator."""
    monkeypatch.setattr(survival_fit, "_host_estimate", lambda messages: None)
    monkeypatch.setattr(tokens, "count_tokens", lambda text: 0 if not text else (
        tokens._fallback_token_estimate(text) if isinstance(text, str) else len(text) // 4 + 1))


@pytest.fixture(autouse=True)
def _isolated_hermes_home(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes-home"))
    for key in ("LCM_LEAF_TARGET_RATIO", "LCM_LEAF_TARGET_MIN_TOKENS", "LCM_LEAF_TARGET_MAX_TOKENS"):
        monkeypatch.delenv(key, raising=False)


def _target(source_tokens: int, **config) -> int:
    return LCMEngine._leaf_target_tokens(SimpleNamespace(_config=LCMConfig(**config)), source_tokens)


# -- T1: the defaults give a fixed 2,000-token target -----------------------------------------------------------------

@pytest.mark.parametrize("source_tokens, expected", [(8_000, 2_000), (20_000, 2_000), (100_000, 2_000)])
def test_t1_default_target_is_fixed_at_2000_tokens(source_tokens, expected):
    assert _target(source_tokens) == expected
    assert expected == min(2000, max(2000, int(source_tokens * 0.20)))


@pytest.mark.parametrize("source_tokens", [8_000, 20_000, 100_000])
def test_t1_explicit_env_cap_restores_the_ratio_target(monkeypatch, source_tokens):
    monkeypatch.setenv("LCM_LEAF_TARGET_MAX_TOKENS", "12000")
    engine = SimpleNamespace(_config=LCMConfig.from_env())
    assert LCMEngine._leaf_target_tokens(engine, source_tokens) == min(12000, max(2000, int(source_tokens * 0.20)))


# -- T2: the knobs move the target -----------------------------------------------------------------------------

def test_t2_knobs_change_the_target():
    fixed = {"leaf_target_ratio": 0.12, "leaf_target_min_tokens": 2400, "leaf_target_max_tokens": 2400}
    assert _target(20_000, **fixed) == 2400
    assert _target(20_000, leaf_target_ratio=0.5, leaf_target_min_tokens=200, leaf_target_max_tokens=50_000) == 10_000


# -- T3: env parsing and validation ----------------------------------------------------------------------------

def test_t3_env_defaults_and_parsing(monkeypatch):
    c = LCMConfig.from_env()
    assert (c.leaf_target_ratio, c.leaf_target_min_tokens, c.leaf_target_max_tokens) == (0.20, 2000, 2_000)
    assert c.config_sources["leaf_target_ratio"] == "default"
    monkeypatch.setenv("LCM_LEAF_TARGET_RATIO", "0.12")
    monkeypatch.setenv("LCM_LEAF_TARGET_MIN_TOKENS", "2400")
    monkeypatch.setenv("LCM_LEAF_TARGET_MAX_TOKENS", "30000")
    c = LCMConfig.from_env()
    assert (c.leaf_target_ratio, c.leaf_target_min_tokens, c.leaf_target_max_tokens) == (0.12, 2400, 30_000)
    assert c.config_sources["leaf_target_max_tokens"] == "env:LCM_LEAF_TARGET_MAX_TOKENS"
    assert c.config_source_warnings == []


@pytest.mark.parametrize("env, field, default", [
    ({"LCM_LEAF_TARGET_RATIO": "0"}, "leaf_target_ratio", 0.20),
    ({"LCM_LEAF_TARGET_RATIO": "1.5"}, "leaf_target_ratio", 0.20),
    ({"LCM_LEAF_TARGET_RATIO": "nan"}, "leaf_target_ratio", 0.20),
    ({"LCM_LEAF_TARGET_RATIO": "abc"}, "leaf_target_ratio", 0.20),
    ({"LCM_LEAF_TARGET_MIN_TOKENS": "0"}, "leaf_target_min_tokens", 2000),
    ({"LCM_LEAF_TARGET_MIN_TOKENS": "3000", "LCM_LEAF_TARGET_MAX_TOKENS": "2500"}, "leaf_target_max_tokens", 2_000),
    ({"LCM_LEAF_TARGET_MIN_TOKENS": "20000"}, "leaf_target_min_tokens", 2000),
])
def test_t3_invalid_values_fall_back_to_the_default_with_a_warning(monkeypatch, env, field, default):
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    c = LCMConfig.from_env()
    assert getattr(c, field) == default
    assert c.config_sources[field] == "default"
    assert any(field.upper() in warning for warning in c.config_source_warnings)
    assert c.leaf_target_min_tokens <= c.leaf_target_max_tokens


def test_t3_min_above_max_resets_min_above_the_default_cap(monkeypatch):
    monkeypatch.setenv("LCM_LEAF_TARGET_MIN_TOKENS", "3000")
    monkeypatch.setenv("LCM_LEAF_TARGET_MAX_TOKENS", "2500")
    c = LCMConfig.from_env()
    assert (c.leaf_target_min_tokens, c.leaf_target_max_tokens) == (2000, 2000)


def test_control_defaults_and_ratio_with_max_do_not_warn(monkeypatch):
    assert LCMConfig.from_env().config_source_warnings == []
    monkeypatch.setenv("LCM_LEAF_TARGET_RATIO", "0.3")
    monkeypatch.setenv("LCM_LEAF_TARGET_MAX_TOKENS", "12000")
    assert LCMConfig.from_env().config_source_warnings == []


def test_ratio_only_warns_about_the_pinned_maximum(monkeypatch):
    monkeypatch.setenv("LCM_LEAF_TARGET_RATIO", "0.3")
    config = LCMConfig.from_env()
    assert config.leaf_target_ratio == 0.3
    assert config.config_sources["leaf_target_ratio"] == "env:LCM_LEAF_TARGET_RATIO"
    assert LCMEngine._leaf_target_tokens(SimpleNamespace(_config=config), 20_000) == 2000
    assert any("LCM_LEAF_TARGET_RATIO" in warning and "LCM_LEAF_TARGET_MAX_TOKENS" in warning
               for warning in config.config_source_warnings)


def test_min_only_warning_names_the_maximum_to_set(monkeypatch):
    monkeypatch.setenv("LCM_LEAF_TARGET_MIN_TOKENS", "3000")
    config = LCMConfig.from_env()
    assert config.leaf_target_min_tokens == 2000
    assert any("LCM_LEAF_TARGET_MIN_TOKENS" in warning and "LCM_LEAF_TARGET_MAX_TOKENS" in warning
               for warning in config.config_source_warnings)


# -- T4: max_tokens follows the target -------------------------------------------------------------------------

def test_t4_l1_max_tokens_is_twice_the_configured_target(tmp_path, monkeypatch):
    calls: list[int] = []

    def chain(prompt, max_tokens, **kwargs):
        calls.append(int(max_tokens))
        return ACCEPTED

    monkeypatch.setattr(escalation, "_invoke_summary_llm_chain", chain)
    engine = LCMEngine(config=LCMConfig(
        leaf_target_min_tokens=2400, leaf_target_max_tokens=2400, database_path=str(tmp_path / "lcm.db")))
    try:
        chunk = [{"role": "user", "content": "[T0] user turn" + PAD * 5_000}]
        _, source_tokens, summary, level, _ = engine._summarize_leaf_chunk_with_rescue(chunk)
        assert source_tokens > 20_000 and (summary, level) == (ACCEPTED, 1)
        assert calls == [4800]
    finally:
        engine.shutdown()


# -- T5: a default compaction uses the fixed target --------------------------------------------------------

def _compaction_fixture(tmp_path: Path, monkeypatch, dated) -> dict:
    budgets: list[list[int]] = []
    max_tokens_seen: list[int] = []
    real = escalation.summarize_with_escalation

    def spy(*args, **kwargs):
        budgets.append([int(kwargs["source_tokens"]), int(kwargs["token_budget"])])
        return real(*args, **kwargs)

    def provider(prompt, max_tokens, model="", timeout=None, reasoning_effort=""):
        max_tokens_seen.append(int(max_tokens))
        return ACCEPTED

    monkeypatch.setattr(lcm_engine, "summarize_with_escalation", spy)
    monkeypatch.setattr(escalation, "_call_llm_for_summary", provider)

    view = [{"role": "system", "content": "system prompt"}]
    for i, reps in enumerate((1_500, 5_000, 16_000)):
        view.append({"role": "user", "content": f"[T{i}] user turn" + PAD * reps, "timestamp": 10.0 * (i + 1)})
        view.append({"role": "assistant", "content": f"reply to T{i}", "timestamp": 10.0 * (i + 1) + 1})
    view.append({"role": "user", "content": "[tail] latest", "timestamp": 100.0})
    view.append({"role": "assistant", "content": "tail reply", "timestamp": 101.0})

    engine = LCMEngine(config=LCMConfig(
        fresh_tail_count=2, leaf_chunk_tokens=400, context_threshold=0.001,
        threshold_full_sweep_enabled=True, max_assembly_tokens=1_000_000,
        database_path=str(tmp_path / "lcm.db"),
        # #1013 part B: fixture covers the feature-off mechanism
        large_output_externalization_enabled=False,
        large_output_active_replay_stubbing_enabled=False,
        temporal_rollups_enabled=False, **({} if dated else PLAIN_SUMMARIES),
    ))
    engine.on_session_start("S", platform="telegram", context_length=2_000_000, conversation_id="conv")
    try:
        assert (engine._config.summary_prompt_version, engine._config.summary_input_stamps) == (
            (4, True) if dated else (1, False)
        )
        engine.ingest(view)
        engine.compress(view, current_tokens=engine.threshold_tokens + 1)
        leaves = sorted(
            # The line with the message numbers stands on top of the target and has its own tests.
            (int(n.source_token_count), int(tokens.count_tokens(without_span(n.summary))))
            for n in engine._dag.get_session_nodes("S") if int(n.depth) == 0)
    finally:
        engine.shutdown()
    return {"budgets": budgets, "l1_max_tokens": max_tokens_seen, "leaf_nodes": leaves}


@pytest.mark.parametrize("dated", [False, True], ids=["plain", "dated"])
def test_t5_default_compaction_uses_fixed_targets(tmp_path, monkeypatch, dated):
    got = _compaction_fixture(tmp_path, monkeypatch, dated)
    assert got["budgets"] == DEFAULT_LEAF_BUDGETS
    assert got["l1_max_tokens"] == DEFAULT_MAX_TOKENS
    # The three short replies are stored whole, including their labels at the new default.
    expected = [(7, 13)] * 3 + BASE_LEAF_NODES[3:] if dated else BASE_LEAF_NODES
    assert got["leaf_nodes"] == expected


def test_t5_default_env_config_equals_the_constructor_defaults():
    c = LCMConfig.from_env()
    d = LCMConfig()
    assert (c.leaf_target_ratio, c.leaf_target_min_tokens, c.leaf_target_max_tokens) == (
        d.leaf_target_ratio, d.leaf_target_min_tokens, d.leaf_target_max_tokens)


def test_t6_config_without_the_614_fields_uses_class_defaults():
    """A config object without leaf_target_* attributes uses the current class defaults without raising."""
    current = LCMConfig()
    old = SimpleNamespace(**{
        name: getattr(current, name) for name in vars(current) if not name.startswith("leaf_target_")})
    assert not hasattr(old, "leaf_target_ratio")
    engine = SimpleNamespace(_config=old)
    assert [LCMEngine._leaf_target_tokens(engine, n) for n in (8_000, 20_000, 100_000)] == [
        2_000, 2_000, 2_000]
