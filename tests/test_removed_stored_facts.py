"""Settings of the features taken out in v0.36.0 stay readable, are named once in the log and change nothing (#1246)."""

import logging
import re
from pathlib import Path

import pytest

import hermes_lcm.engine as engine_module
from hermes_lcm import config as config_module
from hermes_lcm.config import ENV_FIELD_SPECS, LCMConfig
from tests.harness import engine_context, pin_char_counter

SPECS = {spec.name: spec for spec in ENV_FIELD_SPECS}
FIELDS = (
    "extraction_enabled", "extraction_model", "extraction_output_path", "entities_enabled", "assertions_enabled",
    "assertion_extraction_enabled", "assertion_extraction_model", "assertion_extraction_max_sources_per_pass",
    "assertion_extraction_timeout_seconds",
)
SAMPLES = {bool: ("true", True), str: ("some/value", "some/value"), int: ("7", 7), float: ("7.5", 7.5)}


@pytest.fixture(autouse=True)
def fresh_process(monkeypatch):
    monkeypatch.setattr(config_module, "_REMOVED_SETTINGS_WARNED", set())


def _build(tmp_path, name, config):
    config.database_path = str(tmp_path / f"{name}.db")
    engine_module.LCMEngine(config=config, hermes_home=str(tmp_path)).shutdown()


@pytest.mark.parametrize("field", FIELDS)
def test_a_removed_setting_is_read_and_named_once(monkeypatch, tmp_path, caplog, field):
    spec = SPECS[field]
    raw, value = SAMPLES[spec.py_type]
    monkeypatch.setenv(spec.env_key, raw)
    for turn in range(2):
        config = LCMConfig.from_env()
        assert getattr(config, field) == value
        assert config.config_source_warnings == []
        _build(tmp_path, f"{field}-{turn}", config)
    lines = [record for record in caplog.records if spec.env_key in record.getMessage()]
    assert [record.getMessage() for record in lines] == [
        f"{spec.env_key} was removed in v0.36.0 and has no effect"]
    assert lines[0].levelno == logging.WARNING


def test_default_settings_name_nothing(tmp_path, caplog):
    _build(tmp_path, "default", LCMConfig())
    assert not [record for record in caplog.records if "has no effect" in record.getMessage()]


def test_no_product_code_reads_a_removed_setting():
    root = Path(engine_module.__file__).parent
    names = re.compile(r"(?<![A-Za-z_])(?:" + "|".join(FIELDS) + r")(?![A-Za-z_])")
    readers = {str(path.relative_to(root)) for folder in (root, root / "access_context", root / "access_policy", root / "teams")
               for path in folder.glob("*.py") if path.name != "config.py" and names.search(path.read_text(encoding="utf-8"))}
    assert readers == set()


def _compaction(monkeypatch, tmp_path, name, **settings):
    calls = []

    def summarize(**kwargs):
        calls.append(kwargs["text"])
        return f"Summary {len(calls)}. Expand for details about: the older messages", 1

    monkeypatch.setattr(engine_module, "summarize_with_escalation", summarize)
    messages = [{"role": "system", "content": "Stable system."}]
    messages += [{"role": "user" if i % 2 == 0 else "assistant", "content": f"Message {i}: " + "chunk " * 200,
                  "timestamp": 100.0 + i} for i in range(24)]
    with engine_context(tmp_path / name, window=200_000, session_id="removed-settings", fresh_tail_count=2,
                        leaf_chunk_tokens=400, context_threshold=0.001, embeddings_enabled=False,
                        temporal_rollups_enabled=False, **settings) as engine:
        engine.ingest(messages)
        output = engine.compress(messages, current_tokens=20_000)
        tables = {row[0] for row in engine._store.connection.execute("SELECT name FROM sqlite_master")}
        nodes = [(n.depth, n.summary, n.source_ids) for n in engine._dag.get_session_nodes(engine._session_id)]
        rows = [(r["role"], r["content"]) for r in engine._store.get_range(engine._session_id)]
        tools = [schema["name"] for schema in engine.get_tool_schemas()]
        assert nodes
        return [(row["role"], row["content"]) for row in output], nodes, rows, calls, tables, tools


@pytest.mark.usefixtures("fixed_summary_time")
def test_all_removed_settings_on_compact_like_the_defaults(monkeypatch, tmp_path):
    pin_char_counter(monkeypatch)
    switched = {field: SAMPLES[SPECS[field].py_type][1] for field in FIELDS}
    switched["extraction_output_path"] = str(tmp_path / "notes")
    assert _compaction(monkeypatch, tmp_path, "on", **switched) == _compaction(monkeypatch, tmp_path, "off")
    assert not (tmp_path / "notes").exists()
