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


def shard(root, host, number, cases, listed=None, fingerprint="4 abc", status="0", module_skip=False):
    """Write one part's artifact as the workflow does: exit status, id list, fingerprint and JUnit file.

    number=None writes the one-process run (`all`). An outcome "failure,error" writes two testcase
    elements for one test, as pytest does for a failed call followed by a teardown error."""
    part = f"shard-{number}" if number else "all"
    folder = root / f"host-suite-{host}-{part}"
    folder.mkdir(parents=True)
    stem = f"suite-{host}-{part}"
    (folder / f"{stem}.exit").write_text(status + "\n")
    (folder / f"{stem}.ids").write_text("".join(f"tests/test_x.py::{name}\n" for name in listed or cases))
    (folder / f"{stem}.collection").write_text(fingerprint + "\n")
    suites = ET.Element("testsuites")
    suite = ET.SubElement(suites, "testsuite", name="pytest")
    if module_skip:  # a module skipped at collection: no classname and no test id
        ET.SubElement(ET.SubElement(suite, "testcase", classname="", name="tests.test_y"), "skipped")
    for name, outcomes in cases.items():
        for element in outcomes.split(","):
            case = ET.SubElement(suite, "testcase", classname="tests.test_x", name=name)
            for outcome in element.split("+"):
                if outcome != "passed":
                    ET.SubElement(case, outcome, message="x")
    ET.ElementTree(suites).write(folder / f"{stem}.xml")
    return folder / stem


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
    pass_list, other_list = text.split("### Tests that fail or error on one host and ")[1:]
    assert pass_list.startswith("pass on another") and "1 tests." in pass_list
    assert "`tests.test_x::test_b[x\\|y]` | passed | failed" in pass_list
    assert other_list.startswith("are skipped or not recorded on another") and "0 tests." in other_list
    assert "Partial" not in text


def test_second_list_fail_against_skipped_or_not_recorded(tmp_path, monkeypatch):
    results = tmp_path / "results"
    shard(results, "a", None, {"test_a": "failure", "test_b": "error", "test_c": "passed"}, fingerprint="3 x")
    shard(results, "b", None, {"test_a": "skipped", "test_c": "passed"}, listed=["test_a", "test_c"], fingerprint="2 y")
    code, text = run(tmp_path, "a,b", monkeypatch, shards="0")
    pass_list, other_list = text.split("### Tests that fail or error on one host and ")[1:]
    assert code == 1 and "0 tests." in pass_list and "2 tests." in other_list
    assert "`tests.test_x::test_a` | failed | skipped" in other_list
    assert "`tests.test_x::test_b` | error | not recorded" in other_list


def test_missing_shard_marks_the_host_incomplete(tmp_path, monkeypatch):
    results = tmp_path / "results"
    shard(results, "v1.0.2", 1, {"test_a": "passed", "test_b": "passed"})
    shard(results, "v1.0.3", 1, {"test_a": "passed", "test_b": "passed"})
    shard(results, "v1.0.3", 2, {"test_c": "passed", "test_d": "passed"})
    code, text = run(tmp_path, "v1.0.2,v1.0.3", monkeypatch)
    assert code == 1
    assert ("v1.0.2 | 2 | 0 | 0 | 0 | 2 / 4 | INCOMPLETE: shard 2: no exit status, JUnit file, id list, "
            "fingerprint; id lists hold 2 of 4 collected ids; 2 of 4 ids recorded") in text
    assert "v1.0.3 | 4 | 0 | 0 | 0 | 4 / 4 | clean" in text
    assert "Partial: v1.0.2 did not record every test." in text


def test_error_entries_and_a_short_shard(tmp_path, monkeypatch):
    results = tmp_path / "results"
    # test_b failed in its call and errored in teardown: one id, counted once, as failed.
    shard(results, "v1.0.3", 1, {"test_a": "error", "test_b": "failure+error"})
    shard(results, "v1.0.3", 2, {"test_c": "passed"}, listed=["test_c", "test_d"])
    code, text = run(tmp_path, "v1.0.3", monkeypatch)
    assert code == 1
    assert "v1.0.3 | 1 | 1 | 1 | 0 | 3 / 4 | INCOMPLETE: 3 of 4 ids recorded" in text
    assert "### Tests that fail" not in text


def test_same_test_in_two_testcase_elements_counts_once_as_failed(tmp_path, monkeypatch):
    results = tmp_path / "results"
    shard(results, "h", 1, {"test_a": "failure,error", "test_b": "passed"})
    shard(results, "h", 2, {"test_c": "passed", "test_d": "passed"})
    assert "h | 3 | 1 | 0 | 0 | 4 / 4 | failures" in run(tmp_path, "h", monkeypatch)[1]


def test_unreadable_junit(tmp_path, monkeypatch):
    results = tmp_path / "results"
    shard(results, "h", 1, {"test_a": "passed", "test_b": "passed"}).with_suffix(".xml").write_text("<testsuites>")
    shard(results, "h", 2, {"test_c": "passed", "test_d": "passed"})
    code, text = run(tmp_path, "h", monkeypatch)
    assert code == 1 and "INCOMPLETE: shard 1: unreadable JUnit" in text and "2 of 4 ids recorded" in text


def test_missing_fingerprint(tmp_path, monkeypatch):
    results = tmp_path / "results"
    shard(results, "h", 1, {"test_a": "passed", "test_b": "passed"}).with_suffix(".collection").unlink()
    shard(results, "h", 2, {"test_c": "passed", "test_d": "passed"})
    code, text = run(tmp_path, "h", monkeypatch)
    assert code == 1 and "h | 4 | 0 | 0 | 0 | 4 / 4 | INCOMPLETE: shard 1: no fingerprint" in text


def test_unreadable_fingerprint_marks_only_that_host_incomplete(tmp_path, monkeypatch):
    # An interrupted collector can leave the fingerprint empty or cut short; the report must still be written.
    results = tmp_path / "results"
    shard(results, "empty", None, {"test_a": "passed", "test_b": "passed"}, fingerprint="")
    shard(results, "garbled", None, {"test_a": "passed", "test_b": "passed"}, fingerprint="2x abc")
    shard(results, "fine", None, {"test_a": "passed", "test_b": "passed"}, fingerprint="2 abc")
    code, text = run(tmp_path, "empty,garbled,fine", monkeypatch, shards="0")
    assert code == 1
    assert "empty | 2 | 0 | 0 | 0 | 2 / unknown | INCOMPLETE: unreadable fingerprint" in text
    assert "garbled | 2 | 0 | 0 | 0 | 2 / unknown | INCOMPLETE: unreadable fingerprint" in text
    assert "fine | 2 | 0 | 0 | 0 | 2 / 2 | clean" in text


def test_attempt_marker_alone_marks_the_part_incomplete(tmp_path, monkeypatch):
    # A re-run that dies before its tests uploads only the attempt marker; that replaces the earlier
    # attempt's artifact, and the part must then read as missing, not as the old results.
    results = tmp_path / "results"
    folder = results / "host-suite-h-shard-1"
    folder.mkdir(parents=True)
    (folder / "suite-h-shard-1.attempt").write_text("2\n")
    shard(results, "h", 2, {"test_c": "passed", "test_d": "passed"})
    code, text = run(tmp_path, "h", monkeypatch)
    assert code == 1 and "INCOMPLETE: shard 1: no exit status, JUnit file, id list, fingerprint" in text


def test_id_lists_short_of_the_declared_total(tmp_path, monkeypatch):
    results = tmp_path / "results"
    shard(results, "h", 1, {"test_a": "passed", "test_b": "passed"}, fingerprint="5 abc")
    shard(results, "h", 2, {"test_c": "passed", "test_d": "passed"}, fingerprint="5 abc")
    code, text = run(tmp_path, "h", monkeypatch)
    assert code == 1 and "INCOMPLETE: id lists hold 4 of 5 collected ids; 4 of 5 ids recorded" in text


def test_clean_and_mismatched_collections(tmp_path, monkeypatch):
    results = tmp_path / "results"
    shard(results, "main", 1, {"test_a": "passed", "test_b": "passed"})
    shard(results, "main", 2, {"test_c": "passed", "test_d": "skipped"})
    assert run(tmp_path, "main", monkeypatch)[0] == 0
    shard(results, "other", 1, {"test_a": "passed", "test_b": "passed"})
    shard(results, "other", 2, {"test_c": "passed", "test_d": "passed"}, fingerprint="5 def")
    code, text = run(tmp_path, "other", monkeypatch)
    assert code == 1 and "other | 4 | 0 | 0 | 0 | 4 / unknown | INCOMPLETE: parts collected different test lists" in text


def test_one_process_run(tmp_path, monkeypatch):
    results = tmp_path / "results"
    # A finished run is complete; a module skipped at collection does not count against the total.
    shard(results, "done", None, {"test_a": "passed", "test_b": "failure"}, fingerprint="2 abc", module_skip=True)
    # pytest stopped by a KeyboardInterrupt: readable partial JUnit file, exit status 2.
    shard(results, "cut", None, {"test_a": "passed"}, listed=["test_a", "test_b"], fingerprint="2 abc", status="2")
    # Exit status 2 alone is enough, even when every id was recorded.
    shard(results, "late", None, {"test_a": "passed", "test_b": "passed"}, fingerprint="2 abc", status="2")
    code, text = run(tmp_path, "done,cut,late,gone", monkeypatch, shards="0")
    assert code == 1
    assert "done | 1 | 1 | 0 | 0 | 2 / 2 | failures" in text
    assert "cut | 1 | 0 | 0 | 0 | 1 / 2 | INCOMPLETE: one-process run: pytest exit status 2; 1 of 2 ids recorded" in text
    assert "late | 2 | 0 | 0 | 0 | 2 / 2 | INCOMPLETE: one-process run: pytest exit status 2" in text
    assert "gone | 0 | 0 | 0 | 0 | 0 / unknown | INCOMPLETE: one-process run: no exit status, JUnit file" in text


def test_no_results_at_all(tmp_path, monkeypatch):
    code, text = run(tmp_path, "v1.0.2,v1.0.3", monkeypatch)
    assert code == 1 and text.count("INCOMPLETE: shard 1: no exit status, JUnit file, id list, fingerprint; shard 2:") == 2


def test_no_hosts_given(tmp_path):
    assert main(["--results", str(tmp_path), "--hosts", " , ", "--out", str(tmp_path / "report.md")]) == 2
