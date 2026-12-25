"""A setting that was taken out is still read, does nothing, and says so once at start."""

import json
import logging

import pytest

from hermes_lcm import config, tools
from hermes_lcm.config import LCMConfig, warn_removed_settings
from tests.harness import engine_context

# One value for each removed setting that did something while the setting was alive.
ONCE = {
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
    # next
}


def line(name):
    return f"LCM_{name.upper()} was removed in v0.36.0 and has no effect"


def said(caplog):
    return sorted(record.getMessage() for record in caplog.records if "has no effect" in record.getMessage())


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for key in [key for key in config.os.environ if key.startswith("LCM_")]:
        monkeypatch.delenv(key)
    monkeypatch.setattr(config, "_load_hermes_config_yaml", lambda *a, **k: {})
    monkeypatch.setattr(config, "_REMOVED_SETTINGS_WARNED", set())


def test_every_removed_recall_setting_is_tried_here():
    removed = {spec.name for spec in config.ENV_FIELD_SPECS if spec.removed}
    assert set(ONCE) <= removed
    assert {name for name in removed if name.startswith(("recall_", "rerank_"))} <= set(ONCE)


def test_an_install_without_them_hears_nothing(caplog):
    warn_removed_settings(LCMConfig())
    warn_removed_settings(LCMConfig.from_env())
    assert said(caplog) == []


@pytest.mark.parametrize("name", sorted(ONCE))
def test_a_removed_setting_is_read_and_named(monkeypatch, caplog, name):
    monkeypatch.setenv(f"LCM_{name.upper()}", ONCE[name])
    warn_removed_settings(LCMConfig.from_env())
    assert said(caplog) == [line(name)]


@pytest.mark.parametrize("name", sorted(set(ONCE) & config._SUPPORTED_LCM_CONFIG_YAML_KEYS))
def test_a_removed_setting_in_config_yaml_is_read_and_named(monkeypatch, caplog, name):
    value = {bool: True, int: 3}[type(getattr(LCMConfig(), name))]
    monkeypatch.setattr(config, "_load_hermes_config_yaml", lambda *a, **k: {"lcm": {name: value}})
    loaded = LCMConfig.from_env()
    warn_removed_settings(loaded)
    assert said(caplog) == [line(name)]
    assert loaded.config_sources[name] == f"config_yaml:lcm.{name}"
    assert not loaded.ignored_config_yaml_lcm_keys and not loaded.config_source_warnings

    monkeypatch.setenv(f"LCM_{name.upper()}", {bool: "false", int: "2"}[type(value)])  # the environment wins
    loaded = LCMConfig.from_env()
    assert loaded.config_sources[name] == f"env:LCM_{name.upper()}"
    assert getattr(loaded, name) == {bool: False, int: 2}[type(value)]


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
            assert all(json.loads(answer)["hits"] for answer in raw)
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
