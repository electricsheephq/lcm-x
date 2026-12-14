"""Every copy of the unit-CI ContextEngine stand-in is the same file (#3586).

The workflows write the stand-in from heredocs and the live-rows kit ships it as a
module. A copy that drifts tests LCM-X against a host contract the others lack.
"""

import re
import textwrap
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
HOST_COPY = "bench/instruments/gate_kit/live_rows/host/context_engine.py"
# Each of these writes the stand-in; a renamed heredoc must not pass silently.
WORKFLOWS = ("ci.yml", "differential.yml", "invariants-nightly.yml", "reliability-nightly.yml")
# The pattern tests/test_host_stub_parity.py uses.
HEREDOC = re.compile(
    r"^([ \t]*)cat > agent/context_engine\.py <<'STUB'\n(.*?)^\1STUB\s*$", re.MULTILINE | re.DOTALL,
)


def stub_copy_problems(root):
    reference = (root / HOST_COPY).read_text(encoding="utf-8")
    problems, found = [], set()
    for workflow in sorted((root / ".github/workflows").glob("*.yml")):
        text = workflow.read_text(encoding="utf-8")
        for match in HEREDOC.finditer(text):
            found.add(workflow.name)
            if textwrap.dedent(match[2]) != reference:
                line = text.count("\n", 0, match.start()) + 1
                problems.append(f"{workflow.name}:{line} heredoc differs from {HOST_COPY}")
    problems += [f"no context_engine heredoc in {name}" for name in WORKFLOWS if name not in found]
    return problems


def test_every_stand_in_copy_is_identical():
    problems = stub_copy_problems(REPO_ROOT)
    assert not problems, "ContextEngine stand-in copies differ:\n" + "\n".join(problems)


def test_check_catches_a_drifted_copy_and_a_missing_heredoc(tmp_path):
    reference = 'class ContextEngine:\n\n    pass\n'
    (tmp_path / HOST_COPY).parent.mkdir(parents=True)
    (tmp_path / HOST_COPY).write_text(reference)
    workflows = tmp_path / ".github/workflows"
    workflows.mkdir(parents=True)

    def heredoc(body):
        return "      cat > agent/context_engine.py <<'STUB'\n" + textwrap.indent(body, "      ") + "      STUB\n"

    for name in WORKFLOWS:
        (workflows / name).write_text("run: |\n" + heredoc(reference))
    assert stub_copy_problems(tmp_path) == []
    (workflows / "ci.yml").write_text("run: |\n" + heredoc(reference.replace("pass", "x = 1")))
    (workflows / "differential.yml").write_text("run: |\n      cat > agent/engine.py <<'STUB'\n      STUB\n")
    assert stub_copy_problems(tmp_path) == [
        "ci.yml:2 heredoc differs from " + HOST_COPY, "no context_engine heredoc in differential.yml",
    ]
