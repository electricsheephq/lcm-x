"""#3560: what Hermes saves outside the chat, LCM-X takes into the store: every kind of result, saved by the host's own
function. A host that changes the form of its note turns this red."""
import json
import os
import subprocess
import textwrap
from pathlib import Path

import pytest

from tests.test_real_host_bypass_cooldown_wire import _hermes_python

_REPO = Path(__file__).resolve().parents[1]
_PROBE = textwrap.dedent('''
    import importlib.util
    import json
    import os
    import sys
    from pathlib import Path

    try:
        from tools import results as host
    except ImportError:
        from tools import tool_result_storage as host  # Hermes v0.23.5 and older

    root, home = Path(os.environ["PROBE_REPO"]), os.environ["HERMES_HOME"]
    spec = importlib.util.spec_from_file_location(
        "hermes_lcm", root / "__init__.py", submodule_search_locations=[str(root)])
    sys.modules["hermes_lcm"] = importlib.util.module_from_spec(spec)
    from hermes_lcm.ingest_persisted import _persisted_output_saved_path, recover_hermes_persisted_output

    text = "\\n".join(f"line {i}: value {i * 37 % 1009} checked" for i in range(4_000))
    results = {
        "plain text": text,
        "command": json.dumps({"output": text + "\\n", "exit_code": 0, "error": None}),
        "failed command": json.dumps({"output": text + "\\nFAILED", "exit_code": 1, "error": "1 failed", "files": ["a"]}),
        "command with one long line": json.dumps({"output": "x7 " * 40_000, "exit_code": 0}),
        "code": json.dumps({"status": "success", "output": text, "exit_code": 0, "tool_calls_made": 0,
                            "duration_seconds": 1.2, "kernel": {"mode": "session", "reused": False}}),
        "file": json.dumps({"content": text, "total_lines": 4_000, "truncated": False}),
        "MCP": json.dumps({"result": text, "structuredContent": {"rows": [1, 2]}}),
    }
    answer, gaps = {}, []
    for number, (kind, result) in enumerate(results.items()):
        note = host.maybe_persist_tool_result(result, "terminal", f"call_{number}", threshold=1_000)
        gaps += [kind] if " chars elided ...]" in note else []
        path = _persisted_output_saved_path(note)
        saved = Path(path).read_text(encoding="utf-8") if path else None
        answer[kind] = "not saved" if saved is None else (
            "whole" if recover_hermes_persisted_output(note, hermes_home=home) == saved else "refused: " + note[:80])
    print("ANSWER " + json.dumps([answer, gaps, hasattr(host, "_head_tail_preview")]))
''')


def test_every_kind_of_saved_result_is_recovered(tmp_path):
    if not os.environ.get("LCM_REAL_HERMES_PYTHON"):  # an explicit opt-in, as real-host.yml sets it
        pytest.skip("set LCM_REAL_HERMES_PYTHON to a real Hermes runtime")
    host = _hermes_python()
    if host is None:
        pytest.skip("no real Hermes runtime available")
    python, source = host
    home = tmp_path / "hermes-home"
    home.mkdir()
    run = subprocess.run(
        [python, "-B", "-c", _PROBE], cwd=source or None, capture_output=True, text=True, timeout=60, check=False,
        env={"HOME": str(tmp_path), "PATH": "/usr/bin:/bin", "HERMES_HOME": str(home), "PROBE_REPO": str(_REPO),
             "TMPDIR": str(tmp_path), "HERMES_DISABLE_LAZY_INSTALLS": "1"},
    )
    line = next((line for line in run.stdout.splitlines() if line.startswith("ANSWER ")), None)
    assert line, run.stdout[-2_000:] + run.stderr[-2_000:]
    answer, gaps, shows_the_end = json.loads(line[len("ANSWER "):])
    assert len(answer) == 7 and set(answer.values()) == {"whole"}, answer
    # Hermes v0.23.4 and newer: the note of a command or of the code tool shows the start and the end.
    assert gaps == (["command", "failed command", "code"] if shows_the_end else [])
