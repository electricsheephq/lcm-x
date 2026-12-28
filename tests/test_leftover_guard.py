"""leftover_guard.py: a test that leaves a replaced function fails by name, and the next test gets the original back."""

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_each_leftover_is_named_and_reaches_no_later_test(tmp_path):
    env = {name: value for name, value in os.environ.items() if not name.startswith("PYTEST_")}
    run = subprocess.run([sys.executable, "-B", "-m", "pytest", "tests/fixtures/leftover_guard_cases.py", "-q", "-rA",
                          "-p", "no:cacheprovider", f"--basetemp={tmp_path / 'cases'}"],
                         cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    left = re.findall(r"ERROR at teardown of (\w+) _+\n(?:.*\n)*?leftover_guard_cases\.py left replaced: (.+?)\. A test", run.stdout)
    assert dict(left) == {
        "test_leaves_a_function": "hermes_lcm.command.resolve_provider, "
                                  "hermes_lcm.embedding_provider.probe_provider_availability",
        "test_leaves_none": "hermes_lcm.embedding_provider.probe_provider_availability",
        "test_leaves_a_method": "hermes_lcm.engine.LCMEngine.shutdown",
        "test_after_it_no_engine_is_registered": "hermes_lcm.engine_registry.use_cold_lcm_engine",  # by the file
        "test_undone_last": "hermes_lcm.embedding_maintenance.start_local_model_prepare",
    }, run.stdout
    assert "9 passed, 5 errors" in run.stdout and "FAILED" not in run.stdout, run.stdout
