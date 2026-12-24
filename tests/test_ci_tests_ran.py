"""CI evidence distinguishes executing a test from collecting or skipping it."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import textwrap
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import pytest

from scripts.ci import collect_test_shards
from scripts.ci.check_tests_ran import changed_tests, check, check_shards

ROOT = Path(__file__).resolve().parents[1]
# The host suite finds its host through PYTHONPATH; keep it for the nested runs.
PYTHONPATH = os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")]))


@pytest.fixture
def evidence(tmp_path):
    allowlist = tmp_path / "allowlist.txt"
    allowlist.write_text("")

    def report(name="report.xml", cases=(("tests/test_a.py", "passed"),), empty=()):
        root = ET.Element("testsuites")
        suite = ET.SubElement(root, "testsuite")
        for path in empty:
            ET.SubElement(root, "testsuite", file=path, tests="0")
        for path, outcome in cases:
            node = ET.SubElement(suite, "testcase", file=path, name="test_example")
            if outcome != "passed":
                ET.SubElement(node, outcome)
        target = tmp_path / name
        ET.ElementTree(root).write(target)
        return target

    return tmp_path, allowlist, report


@pytest.mark.parametrize("outcome", ["passed", "failure", "error"])
def test_executed(evidence, outcome):
    root, allowlist, report = evidence
    errors, summary = check(root, [report(cases=(("tests/test_a.py", outcome),))],
                            ["tests/test_a.py"], allowlist)
    assert errors == []
    assert "tests/test_a.py | 1 | executed" in summary


def test_collected_zero(evidence):
    root, allowlist, report = evidence
    errors, _ = check(root, [report(empty=("tests/test_empty.py",))],
                      ["tests/test_empty.py"], allowlist)
    assert errors == ["tests/test_empty.py: collected with zero tests"]


def test_all_skipped(evidence):
    root, allowlist, report = evidence
    errors, summary = check(root, [report(cases=(("tests/test_a.py", "skipped"),))],
                            ["tests/test_a.py"], allowlist)
    assert "tests/test_a.py: all skipped" in errors
    assert any("zero executed tests" in error for error in errors)
    assert "tests/test_a.py | 0 | all skipped" in summary


def test_one_matrix_leg_executed_is_enough(evidence):
    root, allowlist, report = evidence
    skipped = report("skipped.xml", (("tests/test_a.py", "skipped"),
                                      ("tests/test_other.py", "passed")))
    errors, _ = check(root, [skipped, report()], ["tests/test_a.py"], allowlist)
    assert errors == []


def test_not_collected(evidence):
    root, allowlist, report = evidence
    errors, _ = check(root, [report()], ["bench/tests/test_b.py"], allowlist)
    assert errors == ["bench/tests/test_b.py: not collected by any CI job"]


def test_allowlisted_with_reason(evidence, capsys):
    root, allowlist, report = evidence
    allowlist.write_text("# resources\n\nbench/test_b.py  # requires a downloaded model\n")
    errors, summary = check(root, [report()], ["bench/test_b.py"], allowlist)
    assert errors == []
    assert "allowlisted: requires a downloaded model" in capsys.readouterr().out
    assert "Allowlisted: bench/test_b.py" in summary


@pytest.mark.parametrize("entry", ["bench/test_b.py", "bench/test_b.py #", "bench/test_b.py #  "])
def test_allowlist_empty_reason_errors(evidence, entry):
    root, allowlist, report = evidence
    allowlist.write_text(entry)
    errors, _ = check(root, [report()], [], allowlist)
    assert any("reason required" in error for error in errors)


@pytest.mark.parametrize("shape", ["missing", "malformed", "wrong-root", "no-file"])
def test_missing_or_malformed_junit_fails_closed(evidence, shape):
    root, allowlist, report = evidence
    target = root / "bad.xml"
    if shape == "malformed":
        target.write_text("<testsuite>")
    elif shape == "wrong-root":
        target.write_text("<unrelated />")
    elif shape == "no-file":
        target.write_text('<testsuite><testcase name="x" /></testsuite>')
    errors, _ = check(root, [report(), target], [], allowlist)
    assert any("missing or malformed JUnit" in error for error in errors)


def test_hypothesis_vendor_testcase_does_not_match_repo_file(evidence):
    root, allowlist, report = evidence
    errors, _ = check(root, [report(cases=(("../site-packages/hypothesis/stateful.py", "passed"),))],
                      ["tests/test_a.py"], allowlist)
    assert errors == ["tests/test_a.py: not collected by any CI job"]


@pytest.mark.parametrize("flags", [[], ["-n", "2"], ["-n", "2", "--import-mode=importlib"]],
                         ids=["serial", "xdist", "importlib"])
def test_generated_state_machine_credits_collecting_module(evidence, flags):
    root, allowlist, _ = evidence
    module = root / "generated/test_stateful.py"
    module.parent.mkdir()
    module.write_text(
        "from hypothesis import settings\n"
        "from hypothesis.stateful import RuleBasedStateMachine, rule\n"
        "class Machine(RuleBasedStateMachine):\n"
        "    @rule()\n"
        "    def step(self): assert True\n"
        "TestMachine = Machine.TestCase\n"
        "TestMachine.settings = settings(max_examples=2, stateful_step_count=2, database=None)\n"
    )
    (root / "pytest.ini").write_text("[pytest]\ntmp_path_retention_policy = failed\n")
    report = root / "generated.xml"
    result = subprocess.run(
        [sys.executable, "-m", "pytest", str(module), "-q", *flags,
         "-p", "no:cacheprovider", "-o", "junit_family=xunit1", f"--junitxml={report}",
         f"--basetemp={root / 'pytest-tmp'}"],
        cwd=root, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    case = next(ET.parse(report).iter("testcase"))
    assert case.get("classname") == "generated.test_stateful.TestMachine"
    assert "hypothesis/stateful.py" in case.get("file")
    errors, summary = check(root, [report], ["generated/test_stateful.py"], allowlist)
    assert errors == []
    assert "generated/test_stateful.py | 1 | executed" in summary


@pytest.mark.parametrize("file", [None, "../../../../../opt/hostedtoolcache/Python/3.12.15/"
                                "x64/lib/python3.12/site-packages/hypothesis/stateful.py"])
@pytest.mark.parametrize("skipped", [False, True])
def test_real_ci_state_machine_shape(evidence, file, skipped):
    root, allowlist, report = evidence
    path = "tests/invariants/test_exactly_once_machine.py"
    module = root / path
    module.parent.mkdir(parents=True)
    module.write_text("# collected repository module\n")
    target = report()
    tree = ET.parse(target)
    case = tree.find(".//testcase")
    case.attrib = {"classname": "tests.invariants.test_exactly_once_machine.TestExactlyOnce",
                   "name": "runTest", "line": "483", "time": "13.065"}
    if file is not None:
        case.set("file", file)
    if skipped:
        ET.SubElement(case, "skipped")
    tree.write(target)
    errors, summary = check(root, [target], [path], allowlist)
    if skipped:
        assert f"{path}: all skipped" in errors
    else:
        assert errors == []
        assert f"{path} | 1 | executed" in summary


def test_external_classname_does_not_credit_unrelated_repo_module(evidence):
    root, allowlist, report = evidence
    module = root / "tests/test_a.py"
    module.parent.mkdir()
    module.write_text("# unrelated\n")
    target = report(cases=(("../site-packages/hypothesis/stateful.py", "passed"),))
    tree = ET.parse(target)
    tree.find(".//testcase").set("classname", "unrelated.test_a.TestMachine")
    tree.write(target)
    errors, _ = check(root, [target], ["tests/test_a.py"], allowlist)
    assert errors == ["tests/test_a.py: not collected by any CI job"]


@pytest.mark.parametrize("xml", [
    '<testsuites><testcase file="tests/test_a.py"/></testsuites>',
    '<testsuites><wrapper><testcase file="tests/test_a.py"/></wrapper></testsuites>',
    '<testsuite><wrapper><testcase file="tests/test_a.py"/></wrapper></testsuite>',
    '<testsuite><testcase file="tests/test_a.py"><testcase file="tests/test_a.py"/></testcase></testsuite>',
])
def test_testcase_outside_direct_testsuite_fails_closed(evidence, xml):
    root, _, report = evidence
    (root / ".github").mkdir()
    (root / ".github/tests-ran-allowlist.txt").write_text("")
    target = root / "bad-structure.xml"
    target.write_text(xml)
    script = Path(__file__).resolve().parents[1] / "scripts/ci/check_tests_ran.py"
    result = subprocess.run(
        [sys.executable, str(script), "--junit", str(report()), str(target)],
        cwd=root, capture_output=True, text=True,
        env={**os.environ, "GITHUB_EVENT_NAME": "push", "GITHUB_EVENT_PATH": "",
             "GITHUB_STEP_SUMMARY": ""},
    )
    assert result.returncode == 1
    assert "missing or malformed JUnit: testcase must be directly under a testsuite" in result.stdout


def test_empty_report_fails_on_push_too(evidence):
    root, allowlist, report = evidence
    errors, _ = check(root, [report(cases=())], [], allowlist)
    assert any("zero executed tests" in error for error in errors)
    errors, _ = check(root, [], [], allowlist)
    assert errors == ["missing JUnit reports"]


def test_allowlist_cannot_hide_missing_reports(evidence):
    root, allowlist, _ = evidence
    allowlist.write_text("tests/test_a.py # needs a host\n")
    errors, _ = check(root, [root / "missing.xml"], ["tests/test_a.py"], allowlist)
    assert any("missing or malformed" in error for error in errors)


def test_resolve_absolute_and_relative_paths(evidence):
    root, allowlist, report = evidence
    errors, summary = check(root, [report(cases=((str(root / "tests/test_a.py"), "passed"),
                                               ("./tests/test_a.py", "passed")))],
                            ["tests/test_a.py"], allowlist)
    assert errors == []
    assert "tests/test_a.py | 2 | executed" in summary


@pytest.fixture
def changed_repo(tmp_path):
    def git(*args):
        return subprocess.check_output(["git", "-c", "user.name=Fixture",
                                        "-c", "user.email=fixture@example.invalid", *args],
                                       cwd=tmp_path, text=True).strip()
    git("init", "-q")
    for name in ("test_deleted.py", "test_old.py", "test_modified.py"):
        (tmp_path / name).write_text("# initial\n")
    git("add", ".")
    git("commit", "-qm", "base")
    base = git("rev-parse", "HEAD")
    (tmp_path / "test_deleted.py").unlink()
    git("mv", "test_old.py", "renamed_test.py")
    (tmp_path / "test_modified.py").write_text("# changed\n")
    (tmp_path / "test_added.py").write_text("# added\n")
    (tmp_path / "helper.py").write_text("# helper\n")
    git("add", ".")
    git("commit", "-qm", "head")
    return tmp_path, base, git("rev-parse", "HEAD")


@pytest.mark.parametrize("event", ["pull_request", "merge_group"])
def test_deleted_and_renamed_files(changed_repo, event):
    root, base, head = changed_repo
    payload = {"pull_request": {"base": {"sha": base}, "head": {"sha": head}},
               "merge_group": {"base_sha": base, "head_sha": head}}
    assert set(changed_tests(event, payload, root)) == {
        "renamed_test.py", "test_added.py", "test_modified.py"}


@pytest.mark.parametrize("event", ["push", "workflow_dispatch"])
def test_push_has_no_changed_file_check(tmp_path, event):
    assert changed_tests(event, {}, tmp_path) == []


@pytest.mark.parametrize("path,selected", [
    ("bench/instruments/compaction_probe/tests_material_v4.py", True),
    ("bench/instruments/compaction_probe/tests_compaction_probe_b.py", True),
    ("bench/instruments/compaction_probe/testprobe.py", True),
    ("bench/instruments/compaction_probe/helper.py", False),
    ("bench/instruments/compaction_probe/nested/tests_material_v4.py", False),
    ("bench/other/tests_material_v4.py", False),
    ("tests/test_regular.py", True),
    ("tests/regular_test.py", True),
])
def test_changed_test_selection_and_missing_evidence(evidence, monkeypatch, path, selected):
    root, allowlist, report = evidence
    monkeypatch.setattr(subprocess, "check_output", lambda *args, **kwargs: (path + "\0").encode())
    changed = changed_tests("merge_group", {"merge_group": {"base_sha": "base", "head_sha": "head"}}, root)
    assert changed == ([path] if selected else [])
    errors, _ = check(root, [report()], changed, allowlist)
    assert errors == ([f"{path}: not collected by any CI job"] if selected else [])


def test_compaction_probe_selection_matches_workflow_glob(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    workflow = (root / ".github/workflows/ci.yml").read_text()
    directory, pattern = re.findall(
        r'if \[\[ "\$root" == (bench/instruments/compaction_probe) \]\]; '
        r'then targets=\("\$root"/([^;)]+)\); fi', workflow,
    )[0]
    paths = sorted(p.relative_to(root).as_posix() for p in (root / directory).iterdir() if p.is_file())
    monkeypatch.setattr(subprocess, "check_output", lambda *args, **kwargs: "\0".join(paths).encode())
    selected = changed_tests("merge_group", {"merge_group": {"base_sha": "base", "head_sha": "head"}}, root)
    expected = {p.relative_to(root).as_posix() for p in (root / directory).glob(pattern) if p.is_file()}
    assert expected
    assert set(selected) == expected


def test_cli_writes_summary_and_fails_closed(evidence):
    root, allowlist, report = evidence
    (root / ".github").mkdir()
    allowlist.rename(root / ".github/tests-ran-allowlist.txt")
    changed = root / "changed.txt"
    changed.write_text("bench/test_missing.py\n")
    summary = root / "summary.md"
    event = root / "event.json"
    event.write_text(json.dumps({}))
    script = Path(__file__).resolve().parents[1] / "scripts/ci/check_tests_ran.py"
    result = subprocess.run([sys.executable, str(script), "--junit", str(report()),
                             "--changed-files", str(changed)], cwd=root, capture_output=True,
                            text=True, env={**os.environ, "GITHUB_EVENT_NAME": "push",
                                            "GITHUB_EVENT_PATH": str(event),
                                            "GITHUB_STEP_SUMMARY": str(summary)})
    assert result.returncode == 1
    assert "bench/test_missing.py: not collected by any CI job" in summary.read_text()


def test_workflow_requires_every_report_without_changing_test_selection():
    workflow = (Path(__file__).resolve().parents[1] / ".github/workflows/ci.yml").read_text()
    assert 'tests/ --collect-only -q -m "not latency" --ignore=tests/test_embedding_privacy.py' in workflow
    assert '-q -m "not latency" -n 4 -o junit_family=xunit1' in workflow
    assert 'tests/test_embedding_privacy.py -q -m "not latency" -o junit_family=xunit1' in workflow
    assert "needs: [test, test-312, test-313, test-314, bench-test-root]" in workflow
    assert "reports/test-{3.11,3.12,3.13,3.14}/privacy.xml" in workflow
    assert "--sharded reports/test-{3.11,3.12,3.13,3.14}\n" in workflow
    assert 'cp "$PYTEST_SHARD_DIR/shard-${{ matrix.shard }}.txt" "$(dirname "$PYTEST_SHARD_FINGERPRINT")/tests.txt"' in workflow
    assert "if-no-files-found: error" in workflow


def test_workflow_uses_one_shard_count_everywhere():
    """A shard without a job, or a job without evidence, would leave tests unrun and still look green."""
    workflow = (Path(__file__).resolve().parents[1] / ".github/workflows/ci.yml").read_text()
    count = int(re.search(r"^ +PYTEST_SHARD_COUNT: (\d+)$", workflow, re.MULTILINE)[1])
    numbers = [str(number) for number in range(1, count + 1)]
    assert re.findall(r"^ +shard: \[(.*)\]$", workflow, re.MULTILINE) == [", ".join(numbers)] * 4
    assert workflow.count(f"matrix.shard }}}}/{count})") == 4
    assert f"reports/test-{{3.11,3.12,3.13,3.14}}/shard-{{{','.join(numbers)}}}/main.xml" in workflow


@pytest.mark.parametrize("count", [None, 12])
def test_collector_puts_every_test_into_exactly_one_shard(tmp_path, monkeypatch, count):
    monkeypatch.setenv("PYTEST_SHARD_DIR", str(tmp_path / "shards"))
    monkeypatch.setenv("PYTEST_SHARD_FINGERPRINT", str(tmp_path / "collection.txt"))
    if count:
        monkeypatch.setenv("PYTEST_SHARD_COUNT", str(count))
    else:
        monkeypatch.delenv("PYTEST_SHARD_COUNT", raising=False)
    nodeids = [f"tests/test_{number:03}.py::test" for number in range(101)]
    collect_test_shards.pytest_collection_finish(SimpleNamespace(items=[SimpleNamespace(nodeid=nodeid) for nodeid in nodeids]))
    shards = sorted((tmp_path / "shards").iterdir())
    assert len(shards) == (count or 4)
    assert sorted(line for shard in shards for line in shard.read_text().splitlines()) == nodeids
    assert (tmp_path / "collection.txt").read_text().startswith("101 ")


OUTCOMES = """\
import pytest

@pytest.mark.parametrize("value", ["a/b.py::c", "[x]", "two words", "caf\u00e9", "line\\nbreak", "<&>"])
def test_text(value): pass

class TestGroup:
    class TestInner:
        def test_method(self): pass

@pytest.mark.skip(reason="no")
def test_skipped(): pass

def test_skips_itself(): pytest.skip("no")

@pytest.mark.xfail
def test_expected_failure(): assert False

@pytest.mark.xfail
def test_unexpected_pass(): pass

@pytest.fixture
def broken_end():
    yield
    raise RuntimeError

def test_two_reports(broken_end): assert False
"""


@pytest.fixture
def sharded_run(tmp_path):
    """Collect with the real collector and run the given shards the way ci.yml does."""
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    (tmp_path / "tests/part").mkdir(parents=True)
    (tmp_path / "tests/part/test_outcomes.py").write_text(OUTCOMES, encoding="utf-8")
    reports = tmp_path / "reports/test-3.12"

    def run(count, jobs):
        for number in jobs:
            shard = reports / f"shard-{number}"
            env = {**os.environ, "PYTHONPATH": PYTHONPATH, "PYTEST_SHARD_COUNT": str(count),
                   "PYTEST_SHARD_DIR": str(tmp_path / "lists"), "PYTEST_SHARD_FINGERPRINT": str(shard / "collection.txt")}
            command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
            subprocess.run([*command, "tests", "--collect-only", "-p", "scripts.ci.collect_test_shards"],
                           cwd=tmp_path, env=env, check=True, capture_output=True)
            (shard / "tests.txt").write_bytes((tmp_path / f"lists/shard-{number}.txt").read_bytes())
            subprocess.run([*command, f"@{shard / 'tests.txt'}", "-n", "2", "-o", "junit_family=xunit1",
                            f"--junitxml={shard / 'main.xml'}"], cwd=tmp_path, env=env, capture_output=True)
        return reports

    return run


def test_every_reported_outcome_counts_and_a_missing_test_does_not(sharded_run, capsys):
    reports = sharded_run(2, [1, 2])
    assert check_shards(reports) == []
    assert "2 shards reported all 12 collected tests" in capsys.readouterr().out

    for shard in sorted(reports.iterdir()):
        report, listed = shard / "main.xml", (shard / "tests.txt").read_text().splitlines()
        complete = report.read_bytes()
        for nodeid in listed:
            tree = ET.ElementTree(ET.fromstring(complete))
            suite = tree.find(".//testsuite")
            for case in suite.findall("testcase"):
                if nodeid.endswith("::" + case.get("name")):
                    suite.remove(case)
            tree.write(report)
            assert check_shards(reports) == [f"{shard}: 1 of {len(listed)} collected tests did not run: {nodeid}"]
        report.write_bytes(complete)


def test_a_shard_without_a_job_fails(sharded_run):
    """Raising PYTEST_SHARD_COUNT alone leaves the last list without a job; every job that ran is green."""
    errors = check_shards(sharded_run(3, [1, 2]))
    assert len(errors) == 1
    assert "do not cover the collection exactly once: 8 " in errors[0] and "instead of 12 " in errors[0]


def test_cli_fails_on_a_shard_with_a_missing_test(sharded_run, tmp_path):
    reports = sharded_run(2, [1, 2])
    (tmp_path / ".github").mkdir()
    (tmp_path / ".github/tests-ran-allowlist.txt").write_text("")
    script = [sys.executable, str(ROOT / "scripts/ci/check_tests_ran.py"), "--junit",
              *map(str, reports.glob("*/main.xml")), "--sharded", str(reports)]
    env = {**os.environ, "GITHUB_EVENT_NAME": "push", "GITHUB_EVENT_PATH": "",
           "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md")}
    complete = subprocess.run(script, cwd=tmp_path, env=env, capture_output=True, text=True)
    assert complete.returncode == 0, complete.stdout + complete.stderr

    tree = ET.parse(reports / "shard-1/main.xml")
    suite = tree.find(".//testsuite")
    suite.remove(suite.find("testcase[@name='test_skipped']"))
    tree.write(reports / "shard-1/main.xml")
    result = subprocess.run(script, cwd=tmp_path, env=env, capture_output=True, text=True)
    assert result.returncode == 1
    assert "1 of 6 collected tests did not run" in (tmp_path / "summary.md").read_text()


@pytest.mark.parametrize("damage", ["no shards", "no list", "no report", "other collection", "listed twice"])
def test_incomplete_shard_evidence_fails(sharded_run, tmp_path, damage):
    if damage == "no shards":
        assert "different test lists: []" in check_shards(tmp_path / "missing")[0]
        return
    reports = sharded_run(2, [1, 2])
    shard = reports / "shard-1"
    if damage == "no list":
        (shard / "tests.txt").unlink()
    elif damage == "no report":
        (shard / "main.xml").unlink()
    elif damage == "other collection":
        (shard / "collection.txt").write_text("11 other\n")
    else:
        listed = (shard / "tests.txt").read_text().splitlines()
        (shard / "tests.txt").write_text("\n".join([listed[0], *listed[:-1]]) + "\n")
    message = {"no list": "missing or malformed shard evidence", "no report": "missing or malformed shard evidence",
               "other collection": "collected different test lists", "listed twice": "exactly once: 12 "}[damage]
    errors = check_shards(reports)
    assert len(errors) == 1 and message in errors[0]


def nightly_step(name, cwd, **env):
    """Run one step of invariants-nightly.yml with the workflow's own script and shell."""
    workflow = (ROOT / ".github/workflows/invariants-nightly.yml").read_text()
    step = workflow.split(f"      - name: {name}\n")[1]
    script = re.search(r"^        run: \|\n((?:          .*\n|\n)+)", step, re.MULTILINE)[1]
    temp = cwd / "runner-temp" if cwd != ROOT else Path(env.pop("temp"))
    temp.mkdir(exist_ok=True)
    result = subprocess.run(
        ["bash", "-e", "-c", textwrap.dedent(script)], cwd=cwd, capture_output=True, text=True,
        env={**os.environ, "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
             "PYTHONPATH": PYTHONPATH, "PYTEST_ADDOPTS": "-p no:cacheprovider " + env.pop("addopts", ""),
             "RUNNER_TEMP": str(temp), "GITHUB_OUTPUT": str(temp / "output"),
             "GITHUB_STEP_SUMMARY": str(temp / "summary"), **env},
    )
    log = temp / "invariants-pytest.log"
    return result, log.read_text() if log.exists() else "", temp


def planned_shards(cwd, **env):
    result, _, temp = nightly_step("Collect shards", cwd, **env)
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads((temp / "output").read_text().removeprefix("shards="))


def test_nightly_runs_every_reclassify_scenario_in_exactly_one_shard(tmp_path):
    path = "tests/invariants/test_2293_reclassify_class.py"
    shards = [shard for shard in planned_shards(ROOT, temp=str(tmp_path)) if shard.startswith(path)]
    collected = [line for line in (tmp_path / "collect.txt").read_text().splitlines() if line.startswith(path)]
    assert len(shards) > 1 and len(collected) > 80
    ran = []
    for shard in shards:
        result, log, _ = nightly_step("Run nightly invariants", ROOT, temp=str(tmp_path), SHARD=shard,
                                      addopts="--collect-only")
        assert result.returncode == 0, result.stdout + result.stderr
        nodeids = [line for line in log.splitlines() if line.startswith(path)]
        assert nodeids
        ran += nodeids
    assert sorted(ran) == sorted(collected)


@pytest.fixture
def nightly_tree(tmp_path):
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    folder = tmp_path / "tests/invariants"
    folder.mkdir(parents=True)

    def write(name, tests):
        (folder / name).write_text(
            f"import pytest\n@pytest.mark.parametrize('n', range({tests}))\ndef test_n(n): pass\n")

    write("test_80.py", 80)
    return tmp_path, folder, write


def test_nightly_splits_a_file_once_it_has_grown(nightly_tree):
    root, folder, write = nightly_tree
    (folder / "test_machine.py").write_text("class TestOne:\n    def test(self): pass\nclass TestTwo(TestOne): pass\n")
    write("test_81.py", 81)
    write("test_999.py", 999)
    names = {path: f"tests/invariants/{path}" for path in ("test_80.py", "test_81.py", "test_999.py", "test_machine.py")}
    assert planned_shards(root) == [
        names["test_80.py"], *(f"{names['test_81.py']} {part}/2" for part in (1, 2)),
        *(f"{names['test_999.py']} {part}/4" for part in (1, 2, 3, 4)),
        *(f"{names['test_machine.py']}::{name}" for name in ("TestOne", "TestTwo"))]
    for shard, passed in ((names["test_80.py"], 80), (f"{names['test_81.py']} 1/2", 41),
                          (f"{names['test_81.py']} 2/2", 40), (f"{names['test_machine.py']}::TestTwo", 1)):
        result, log, _ = nightly_step("Run nightly invariants", root, SHARD=shard)
        assert result.returncode == 0 and re.search(rf"^{passed} passed", log, re.MULTILINE), log + result.stderr


def test_nightly_shard_that_fails_or_collects_nothing_is_red(nightly_tree):
    root, folder, write = nightly_tree
    (folder / "test_empty.py").write_text("")
    (folder / "test_red.py").write_text("def test(): assert False\n")
    write("test_two.py", 2)
    for shard in ("test_empty.py", "test_empty.py 1/2", "test_gone.py", "test_two.py 1/3", "test_two.py 3/2", "test_red.py"):
        result, log, _ = nightly_step("Run nightly invariants", root, SHARD=f"tests/invariants/{shard}")
        assert result.returncode != 0, (shard, log)


def test_nightly_plan_fails_without_tests_and_above_the_matrix_limit(nightly_tree):
    root, folder, _ = nightly_tree
    (folder / "test_80.py").write_text("\n".join(f"class Test{n}:\n    def test(self): pass" for n in range(257)))
    result, _, _ = nightly_step("Collect shards", root)
    assert result.returncode != 0 and "257 shards" in result.stderr
    (folder / "test_80.py").write_text("")
    result, _, _ = nightly_step("Collect shards", root)
    assert result.returncode != 0
