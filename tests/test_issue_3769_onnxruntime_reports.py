"""LCM-X switches off ONNX Runtime's usage reports before the library can load (#3769)."""

import logging
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from hermes_lcm import embedding_provider as providers

SWITCH = "ORT_DISABLE_TELEMETRY"
# The module's own lines, run in a fresh process: the runtime reads the switch once, at its first load.
PROLOGUE = Path(providers.__file__).read_text(encoding="utf-8").split("_VOYAGE_URL =")[0].split("# ONNX Runtime (>=")[1]


@pytest.fixture
def runtime(monkeypatch):
    calls = []
    fastembed = ModuleType("fastembed")
    fastembed.TextEmbedding = object
    monkeypatch.setitem(sys.modules, "fastembed", fastembed)
    monkeypatch.setitem(sys.modules, "onnxruntime",
                        SimpleNamespace(disable_telemetry_events=lambda: calls.append("off")))
    return calls


@pytest.mark.parametrize("before, loaded, expected", [
    (None, False, "1 False"), (None, True, "1 True"), ("0", False, "0 False"), ("0", True, "0 False"),
])
def test_switch_is_set_at_import_and_a_user_value_is_kept(before, loaded, expected):
    env = {k: v for k, v in os.environ.items() if k != SWITCH}
    if before is not None:
        env[SWITCH] = before
    code = "import os, sys\n" + ("sys.modules['onnxruntime'] = sys\n" if loaded else "") + "#" + PROLOGUE
    code += "\nprint(os.environ['ORT_DISABLE_TELEMETRY'], _ORT_LOADED_FIRST)"
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60)
    assert done.stdout.strip() == expected, done.stderr


@pytest.mark.parametrize("value, expected", [("1", ["off"]), ("0", []), ("false", [])])
def test_the_library_call_follows_the_switch(monkeypatch, runtime, value, expected):
    monkeypatch.setenv(SWITCH, value)
    assert providers._load_fastembed() is object
    assert runtime == expected


def test_a_runtime_without_the_call_still_loads(monkeypatch, runtime):
    monkeypatch.setenv(SWITCH, "1")
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace())
    assert providers._load_fastembed() is object


@pytest.mark.parametrize("first", [True, False])
def test_a_runtime_loaded_before_lcm_is_reported(monkeypatch, runtime, caplog, first):
    monkeypatch.setenv(SWITCH, "1")
    monkeypatch.setattr(providers, "_ORT_LOADED_FIRST", first)
    with caplog.at_level(logging.WARNING, logger=providers.logger.name):
        providers._load_fastembed()
    assert ("loaded before LCM-X" in caplog.text) is first
