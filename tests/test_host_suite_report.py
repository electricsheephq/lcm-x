"""The host-suite report counts each host's shards, marks incomplete hosts and lists cross-host differences."""
import importlib.util
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

# Load the script from its file: host-suite.yml puts a Hermes tree, which ships its own scripts/ci/, on PYTHONPATH.
_SPEC = importlib.util.spec_from_file_location(
    "lcmx_host_suite_report", Path(__file__).resolve().parents[1] / "scripts" / "ci" / "host_suite_report.py"
)
_REPORT = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _REPORT
_SPEC.loader.exec_module(_REPORT)
main = _REPORT.main


def shard(root, host, number, cases, listed=None, fingerprint="4 abc"):
    """Write one shard artifact: its id list, its collection fingerprint and its JUnit file.

    number=None writes a one-process run's artifact, which has only the JUnit file."""
    part = f"shard-{number}" if number else "all"
    folder = root / f"host-suite-{host}-{part}"
    folder.mkdir(parents=True)
    stem = f"suite-{host}-{part}"
    if number:
        (folder / f"{stem}.ids").write_text("".join(f"tests/test_x.py::{name}\n" for name in listed or cases))
        (folder / f"{stem}.collection").write_text(fingerprint + "\n")
    suites = ET.Element("testsuites")
    suite = ET.SubElement(suites, "testsuite", name="pytest")
    for name, outcomes in cases.items():
        case = ET.SubElement(suite, "testcase", classname="tests.test_x", name=name)
        for outcome in outcomes.split("+"):
            if outcome != "passed":
                ET.SubElement(case, outcome, message="x")
    ET.ElementTree(suites).write(folder / f"{stem}.xml")


def run(tmp_path, hosts, monkeypatch, shards="2"):
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    out = tmp_path / "report.md"
    code = main(["--results", str(tmp_path / "results"), "--hosts", hosts, "--shards", shards, "--out", str(out)])
    assert summary.read_text().endswith(out.read_text())
    return code, out.read_text()


def test_two_hosts_with_a_difference(tmp_path, monkeypatch):
    results = tmp_path / "results"
    shard(results, "v1.0.2", 1, {"test_a": "passed", "test_b[x|y]": "passed"})
    shard(results, "v1.0.2", 2, {"test_c": "skipped", "test_d": "passed"})
    shard(results, "v1.0.3", 1, {"test_a": "passed", "test_b[x|y]": "failure"})
    shard(results, "v1.0.3", 2, {"test_c": "skipped", "test_d": "passed"})
    code, text = run(tmp_path, "v1.0.2,v1.0.3", monkeypatch)
    assert code == 1
    assert "v1.0.2 | 3 | 0 | 0 | 1 | 4 / 4 | clean" in text
    assert "v1.0.3 | 2 | 1 | 0 | 1 | 4 / 4 | failures" in text
    assert "1 tests." in text and "`tests.test_x::test_b[x\\|y]` | passed | failed" in text
    assert "Partial" not in text


def test_missing_shard_marks_the_host_incomplete(tmp_path, monkeypatch):
    results = tmp_path / "results"
    shard(results, "v1.0.2", 1, {"test_a": "passed", "test_b": "passed"})
    shard(results, "v1.0.3", 1, {"test_a": "passed", "test_b": "passed"})
    shard(results, "v1.0.3", 2, {"test_c": "passed", "test_d": "passed"})
    code, text = run(tmp_path, "v1.0.2,v1.0.3", monkeypatch)
    assert code == 1
    assert "v1.0.2 | 2 | 0 | 0 | 0 | 2 / 4 | INCOMPLETE: shard 2: no JUnit file" in text
    assert "v1.0.3 | 4 | 0 | 0 | 0 | 4 / 4 | clean" in text
    assert "Partial: v1.0.2 did not record every test." in text


def test_error_entries_and_a_short_shard(tmp_path, monkeypatch):
    results = tmp_path / "results"
    # test_b failed in its call and errored in teardown: one id, counted once, as failed.
    shard(results, "v1.0.3", 1, {"test_a": "error", "test_b": "failure+error"})
    shard(results, "v1.0.3", 2, {"test_c": "passed"}, listed=["test_c", "test_d"])
    code, text = run(tmp_path, "v1.0.3", monkeypatch)
    assert code == 1
    assert "v1.0.3 | 1 | 1 | 1 | 0 | 3 / 4 | INCOMPLETE: shard 2: 1 of 2 ids recorded" in text
    assert "### Tests that fail" not in text


def test_clean_and_mismatched_collections(tmp_path, monkeypatch):
    results = tmp_path / "results"
    shard(results, "main", 1, {"test_a": "passed", "test_b": "passed"})
    shard(results, "main", 2, {"test_c": "passed", "test_d": "skipped"})
    assert run(tmp_path, "main", monkeypatch)[0] == 0
    shard(results, "other", 1, {"test_a": "passed", "test_b": "passed"})
    shard(results, "other", 2, {"test_c": "passed", "test_d": "passed"}, fingerprint="5 def")
    code, text = run(tmp_path, "other", monkeypatch)
    assert code == 1 and "other | 4 | 0 | 0 | 0 | 4 / unknown | INCOMPLETE: shards collected different test lists" in text


def test_one_process_run_is_complete_without_shards(tmp_path, monkeypatch):
    results = tmp_path / "results"
    shard(results, "v1.0.3", None, {"test_a": "passed", "test_b": "failure"})
    code, text = run(tmp_path, "v1.0.3,v1.0.2", monkeypatch, shards="0")
    assert code == 1
    assert "v1.0.3 | 1 | 1 | 0 | 0 | 2 / unknown | failures" in text
    assert "v1.0.2 | 0 | 0 | 0 | 0 | 0 / unknown | INCOMPLETE: one-process run: no JUnit file" in text


def test_no_results_at_all(tmp_path, monkeypatch):
    code, text = run(tmp_path, "v1.0.2,v1.0.3", monkeypatch)
    assert code == 1 and text.count("INCOMPLETE: shard 1: no JUnit file; shard 2: no JUnit file") == 2
