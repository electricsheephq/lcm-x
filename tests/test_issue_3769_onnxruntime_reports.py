"""LCM-X switches off ONNX Runtime's usage reports before the library can load (#3769)."""

import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from hermes_lcm import embedding_provider as providers

SWITCH = "ORT_DISABLE_TELEMETRY"
# The module's own lines, run in a fresh process: the runtime reads the switch once, at its first load.
SOURCE = Path(providers.__file__).read_text(encoding="utf-8")
PROLOGUE = SOURCE[SOURCE.index("_ORT_SWITCH = "):SOURCE.index("_VOYAGE_URL = ")]


@pytest.fixture
def runtime(monkeypatch):
    calls = []
    fastembed = ModuleType("fastembed")
    fastembed.TextEmbedding = object
    monkeypatch.setitem(sys.modules, "fastembed", fastembed)
    monkeypatch.setitem(sys.modules, "onnxruntime",
                        SimpleNamespace(disable_telemetry_events=lambda: calls.append("off")))
    return calls


@pytest.mark.parametrize("before, loaded, value, warned", [
    (None, False, "1", False), (None, True, "1", True),
    ("", False, "1", False), ("disabled", False, "1", False), ("", True, "1", True),
    ("1", True, "1", False), (" Yes ", True, "1", False), ("true", True, "1", False), ("on", True, "1", False),
    ("y", True, "1", False), ("false", False, "false", False), ("no", False, "no", False), ("n", False, "n", False),
    ("0", False, "0", False), ("0", True, "0", False), (" Off ", True, " Off ", False),
])
def test_switch_at_import(before, loaded, value, warned):
    env = {k: v for k, v in os.environ.items() if k != SWITCH}
    if before is not None:
        env[SWITCH] = before
    code = "import logging, os, sys\nlogger = logging.getLogger('t')\n"
    code += "sys.modules['onnxruntime'] = sys\n" if loaded else ""
    code += PROLOGUE + "\nprint(repr(os.environ['ORT_DISABLE_TELEMETRY']))"
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60)
    assert done.stdout.strip() == repr(value), done.stderr
    assert ("loaded before LCM-X" in done.stderr) is warned


@pytest.mark.parametrize("value, seen", [("", "1"), ("disabled", "1"), ("0", "0")])
def test_a_value_reloaded_after_import_is_corrected_before_the_library_loads(monkeypatch, runtime, value, seen):
    observed = []

    class FastEmbed(ModuleType):
        def __getattr__(self, name):
            observed.append(os.environ[SWITCH])
            return object

    monkeypatch.setitem(sys.modules, "fastembed", FastEmbed("fastembed"))
    monkeypatch.setenv(SWITCH, value)
    providers._load_fastembed()
    assert set(observed) == {seen}


@pytest.mark.parametrize("value, expected", [("1", ["off"]), ("", ["off"]), ("0", []), ("FALSE", [])])
def test_the_library_call_follows_the_switch(monkeypatch, runtime, value, expected):
    monkeypatch.setenv(SWITCH, value)
    assert providers._load_fastembed() is object
    assert runtime == expected


def test_a_runtime_without_the_call_still_loads(monkeypatch, runtime):
    monkeypatch.setenv(SWITCH, "1")
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace())
    assert providers._load_fastembed() is object
