"""A setting that was taken out is still read, does nothing, and says so once at start."""

import importlib
import json
import logging
from datetime import timedelta
from unittest.mock import Mock

import pytest

from hermes_lcm import config, rollup_builder, tools
from hermes_lcm.config import LCMConfig, warn_removed_settings
from tests.harness import engine_context
from tests.test_issue_622_slow_load import _Ctx, _Manager, _install_host, _load_plugin

# One value for each removed setting that did something while the setting was alive.
ONCE = {
    "summary_citation_dates": "true",
    "summary_coverage_line": "true",
    "summary_coverage_line_legacy": "true",
    "preanswer_evidence_enabled": "true",
    "preanswer_evidence_mode": "requirements_v1",
    "selective_compiler_enabled": "true",
    "selective_compiler_model": "fixture-selector",
    "recall_guidance": "look",
    "proactive_recall_enabled": "true",
    "proactive_recall_min_score": "0.025",
    "proactive_recall_budget_tokens": "250",
    "proactive_recall_provider": "fixture",
    "adaptive_retrieval_enabled": "true",
    "query_views_enabled": "true",
    "recall_hide_copies": "all",
    "recall_later_statements": "3",
    "recall_min_sessions": "3",
    "recall_session_hints": "true",
    "recall_exact_rerun_enabled": "true",
    "recall_delivery_unit": "session",
    "recall_delivery_order": "time",
    "rerank_window_limit": "3",
    "rerank_margin": "0.5",
    "embedding_binary_prescreen": "true",
    "recall_adjacent_reply": "true",
    "recall_extra_entries": "3",
    "recall_snippet_window_hits": "3",
    "rollup_builds_per_turn": "3",
    "rollup_lookback_days": "1",
    "dynamic_leaf_chunk_enabled": "true",
    "deferred_maintenance_enabled": "true",
    "deferred_maintenance_max_passes": "2",
    "critical_budget_pressure_ratio": "0.9",
    "stub_first_exit_target_ratio": "0.5",
    "turn_start_defer_ceiling": "0.8",
    "recall_grep_stemmed": "true",
    "native_recovery": "true",
    "cache_friendly_condensation_enabled": "true",
    "cache_friendly_min_debt_groups": "3",
    "large_output_transcript_gc_enabled": "true",
    "extraction_enabled": "true",
    "extraction_model": "test-model",
    "extraction_output_path": "test-notes",
    "entities_enabled": "true",
    "assertions_enabled": "true",
    "assertion_extraction_enabled": "true",
    "assertion_extraction_model": "test-model",
    "assertion_extraction_max_sources_per_pass": "7",
    "assertion_extraction_timeout_seconds": "7.5",
}


EARLIER = {"native_recovery": "v0.25.0", "cache_friendly_condensation_enabled": "v0.30.0",
           "cache_friendly_min_debt_groups": "v0.30.0", "large_output_transcript_gc_enabled": "v0.30.0"}


def line(name):
    return f"LCM_{name.upper()} was removed in {EARLIER.get(name, 'v0.36.0')} and has no effect"


def said(caplog):
    return sorted(record.getMessage() for record in caplog.records if "has no effect" in record.getMessage())


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for key in [key for key in config.os.environ if key.startswith("LCM_")]:
        monkeypatch.delenv(key)
    monkeypatch.setattr(config, "_load_hermes_config_yaml", lambda *a, **k: {})
    monkeypatch.setattr(config, "_REMOVED_SETTINGS_WARNED", set())


def test_every_removed_setting_is_tried_here():
    removed = {spec.name for spec in config.ENV_FIELD_SPECS if spec.removed}
    assert set(ONCE) == removed


def test_an_install_without_them_hears_nothing(caplog):
    warn_removed_settings(LCMConfig())
    warn_removed_settings(LCMConfig.from_env())
    assert said(caplog) == []


@pytest.mark.parametrize("name", sorted(ONCE))
def test_a_removed_setting_is_read_and_named(monkeypatch, caplog, name):
    monkeypatch.setenv(f"LCM_{name.upper()}", ONCE[name])
    warn_removed_settings(LCMConfig.from_env())
    assert said(caplog) == [line(name)]


@pytest.mark.parametrize("name", sorted(ONCE))
def test_a_removed_setting_at_its_shipped_value_is_quiet(monkeypatch, caplog, name):
    default = getattr(LCMConfig(), name)
    monkeypatch.setenv(f"LCM_{name.upper()}", str(default))
    warn_removed_settings(LCMConfig.from_env())
    assert said(caplog) == []


@pytest.mark.parametrize("name", sorted(ONCE))
def test_invalid_removed_env_value_gets_only_the_removal_warning(monkeypatch, caplog, name):
    key = f"LCM_{name.upper()}"
    monkeypatch.setenv(key, "abc")
    loaded = LCMConfig.from_env()
    assert not any(key in warning for warning in loaded.config_source_warnings)
    warn_removed_settings(loaded)
    warn_removed_settings(loaded)
    assert [record.getMessage() for record in caplog.records] == [line(name)]


@pytest.mark.parametrize("name", sorted(set(ONCE) & config._SUPPORTED_LCM_CONFIG_YAML_KEYS))
def test_a_removed_setting_in_config_yaml_is_read_and_named(monkeypatch, caplog, name):
    value = {bool: True, int: 3, str: "look"}[type(getattr(LCMConfig(), name))]
    monkeypatch.setattr(config, "_load_hermes_config_yaml", lambda *a, **k: {"lcm": {name: value}})
    loaded = LCMConfig.from_env()
    warn_removed_settings(loaded)
    assert said(caplog) == [line(name)]
    assert loaded.config_sources[name] == f"config_yaml:lcm.{name}"
    assert not loaded.ignored_config_yaml_lcm_keys and not loaded.config_source_warnings

    monkeypatch.setenv(f"LCM_{name.upper()}", {bool: "false", int: "2", str: "v2"}[type(value)])  # the environment wins
    loaded = LCMConfig.from_env()
    assert loaded.config_sources[name] == f"env:LCM_{name.upper()}"
    assert getattr(loaded, name) == {bool: False, int: 2, str: "v2"}[type(value)]


def test_the_engine_says_it_once_and_every_answer_stays_the_same(monkeypatch, tmp_path, caplog):
    def answers(folder, loaded):
        overrides = {name: getattr(loaded, name) for name in ONCE}
        with engine_context(tmp_path / folder, conversation_id="chat", embeddings_enabled=False, **overrides) as engine:
            monkeypatch.setattr(tools.time, "time", lambda: 1_800_000_000.0)
            for session, text in (("a", "Which glaze fits the kiln?"), ("a", "The blue glaze fits the kiln."),
                                  ("b", "The kiln glaze is now green."), ("b", "The kiln glaze is now green.")):
                role = "assistant" if text.startswith("The blue") else "user"
                engine._store.append(session, {"role": role, "content": text}, conversation_id=session)
            raw = [engine.handle_tool_call("lcm_recall", {"query": "kiln glaze", "detail": detail, "limit": 2})
                   for detail in ("snippets", "answer_ready")]
            raw.extend(engine.handle_tool_call("lcm_grep", {"query": query, "session_scope": "all"})
                       for query in ("glaze", "glazes", "glaze OR kiln", '"blue glaze"', "missing"))
            status = json.loads(engine.handle_tool_call("lcm_status", {}))
            assert status["config"].keys().isdisjoint({
                "dynamic_leaf_chunk_enabled", "deferred_maintenance_enabled", "deferred_maintenance_max_passes",
                "critical_budget_pressure_ratio", "stub_first_exit_target_ratio", "turn_start_defer_ceiling",
                "cache_friendly_condensation_enabled", "cache_friendly_min_debt_groups",
            })
            assert all(json.loads(answer)["hits"] for answer in raw[:2])
            return raw, engine.get_tool_schemas()

    for name, value in ONCE.items():
        monkeypatch.setenv(f"LCM_{name.upper()}", value)
    loaded = LCMConfig.from_env()
    with caplog.at_level(logging.WARNING, logger=config.logger.name):
        plain = answers("plain", LCMConfig())
        assert said(caplog) == []
        assert answers("set", loaded) == plain
        assert answers("again", loaded) == plain
    assert said(caplog) == sorted(map(line, ONCE))


@pytest.mark.parametrize(("setting", "default", "changed"), [
    ("rollup_builds_per_turn", 0, 3),
    ("rollup_lookback_days", 90, 1),
])
def test_removed_rollup_setting_keeps_turn_and_maintenance_behavior(
    tmp_path, monkeypatch, caplog, rollup_clock, setting, default, changed,
):
    plugin = _load_plugin("hermes_lcm_removed_rollup_test")
    builder = importlib.import_module(f"{plugin.__name__}.rollup_builder")
    dag = importlib.import_module(f"{plugin.__name__}.dag")
    monkeypatch.setattr(builder, "datetime", rollup_builder.datetime)
    monkeypatch.setattr(builder, "monotonic", lambda: 0.0)
    monkeypatch.setattr(builder, "summarize_with_escalation", Mock(return_value=("Day summary.", 1)))
    monkeypatch.setenv("LCM_EMBEDDINGS_ENABLED", "0")
    monkeypatch.setenv("LCM_ROLLUP_FROM_FIRST_LEVEL", "0")
    scope = "rollup-removal"
    expected = []
    stamp = (rollup_clock[0] - timedelta(days=2)).timestamp()
    day = (rollup_clock[0].date() - timedelta(days=2)).isoformat()

    for index, value in enumerate((default, changed, changed)):
        home = tmp_path / str(index)
        home.mkdir()
        _install_host(monkeypatch, home)
        monkeypatch.setenv(f"LCM_{setting.upper()}", str(value))
        ctx = _Ctx(_Manager())
        plugin.register(ctx)
        engine = ctx.offered
        try:
            assert getattr(engine._config, setting) == value
            engine.on_session_start(scope, platform="telegram", conversation_id=scope, context_length=32_768)
            assert engine.drain_rollup_maintenance(10)
            with monkeypatch.context() as patch:
                schedule = Mock()
                patch.setattr(engine, "_schedule_rollup_maintenance", schedule)
                ctx.hooks["post_llm_call"][0](
                    session_id=scope, conversation_id=scope, platform="telegram", context_compressor=engine,
                    conversation_history=[
                        {"role": "user", "content": "Which clay fits the kiln?"},
                        {"role": "assistant", "content": "Use stoneware."},
                    ],
                )
                schedule.assert_not_called()

            engine._dag.add_node(dag.SummaryNode(
                session_id=scope, depth=0, summary="Use stoneware in the kiln.", token_count=12,
                source_token_count=20, source_ids=[1], source_type="messages",
                created_at=stamp, earliest_at=stamp, latest_at=stamp,
            ))
            usage = []
            assert builder.run_rollup_maintenance(
                engine._dag, engine._config, scope, seed=(("day", day),), after_compaction=True, usage=usage,
            ) == 1
            assert [(build["period"], build["built"]) for build in usage] == [(day, "yes")]
            if value == default:
                expected = usage
                assert said(caplog) == []
            else:
                assert usage == expected
                assert said(caplog) == [line(setting)]
        finally:
            engine.shutdown()


@pytest.mark.parametrize("value, said_so", [("v2", True), (" LOOK ", True), ("V1", False), ("", False)])
def test_the_values_of_the_old_guidance(monkeypatch, caplog, value, said_so):
    monkeypatch.setenv("LCM_RECALL_GUIDANCE", value)
    warn_removed_settings(LCMConfig.from_env())
    assert said(caplog) == [line("recall_guidance")] * said_so
