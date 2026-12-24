"""Keep hosted reliability cells usable by the standalone re-scorer."""

import json
import os
from pathlib import Path
import re
import shlex
import subprocess
from textwrap import dedent

import pytest

from bench.instruments.reliability import ci
from bench.instruments.reliability.ci import load_tables


WORKFLOW = Path(__file__).resolve().parents[1] / ".github/workflows/reliability-nightly.yml"


def test_every_matrix_run_keeps_nonpassing_cell_databases():
    workflow = WORKFLOW.read_text(encoding="utf-8")
    commands = [line for line in workflow.splitlines() if "run_matrix.py" in line]
    assert len(commands) == 3
    for command in commands:
        args = shlex.split(command)
        assert "--keep-dbs" in args
        assert args[args.index("--keep-dbs") + 1] == "fail"
        assert "--keep-homes" not in args


def test_upload_keeps_whole_cells_without_caches_or_tool_files():
    workflow = WORKFLOW.read_text(encoding="utf-8")
    upload = workflow.split("      - name: Upload results\n", 1)[1]
    paths_block = upload.split("          path: |\n", 1)[1].split("          if-no-files-found:", 1)[0]
    paths = {line.strip() for line in paths_block.splitlines() if line.strip()}
    assert "reliability-out/*/cells/**" in paths
    assert "reliability-out/default-window-*/**" in paths
    assert "!reliability-out/**/pycache/**" in paths
    assert "!reliability-out/*/cells/*/*/*/files/**" in paths
    # A file allowlist silently drops future scorer inputs. Payload-only Hermes
    # home wrappers must remain: release_scratch keeps externalized rows there.
    assert not [path for path in paths if re.search(r"/cells/.*\.[a-z]+$", path)]
    assert not any("hermes-home" in path for path in paths)


def test_default_window_has_no_report_only_switch():
    workflow = WORKFLOW.read_text(encoding="utf-8")
    assert "DEFAULT_WINDOW_REPORT_ONLY" not in workflow


def test_default_window_command_failure_is_not_ignored():
    workflow = WORKFLOW.read_text(encoding="utf-8")
    step = re.search(r"(?m)^      - name: Default-window[^\n]*\n((?:^[^\S\n]{8}.*\n)+)", workflow)
    assert step and "continue-on-error" not in step.group()


def job(workflow, name):
    match = re.search(rf"(?ms)^  {name}:\n(.*?)(?=^  \w+:|\Z)", workflow)
    assert match, f"{name} job missing"
    return match.group(1)


def test_dispatch_accepts_a_named_baseline_and_stages_tables():
    workflow = WORKFLOW.read_text(encoding="utf-8")
    dispatch = re.search(r"(?ms)^  workflow_dispatch:\n(.*?)(?=^  \w+:)", workflow).group(1)
    assert re.search(r"(?ms)^      baseline_run:\n.*?^        type: string\n.*?^        required: false$", dispatch)
    compare = job(workflow, "compare")
    condition = "github.event_name == 'schedule' || github.event_name == 'workflow_dispatch'"
    assert condition in re.search(r"(?m)^    if: .+$", compare).group()
    staging = re.search(r"(?m)^      - name: Stage tables.*\n        if: .+$", job(workflow, "matrix")).group()
    assert condition in staging
    assert "run: python -m bench.instruments.reliability.ci alarm --read" in compare
    assert re.search(r"(?ms)name: Upload dispatch tables.*?if: .*?workflow_dispatch.*?name: reliability-tables\n", compare)


def test_workflow_concurrency_is_separate_by_event_and_only_prs_cancel():
    workflow = WORKFLOW.read_text(encoding="utf-8")
    concurrency = re.search(r"(?ms)^concurrency:\n(.*?)(?=^\w+:)", workflow).group(1)
    assert "  group: reliability-${{ github.ref }}-${{ github.event_name }}\n" in concurrency
    assert "  cancel-in-progress: ${{ github.event_name == 'pull_request' }}\n" in concurrency


def test_alarm_is_schedule_only_and_uses_the_compare_python():
    workflow = WORKFLOW.read_text(encoding="utf-8")
    alarm = job(workflow, "alarm")
    assert re.search(r"(?m)^    if: (.+)$", alarm).group(1) == (
        "${{ !cancelled() && github.event_name == 'schedule' && "
        "(needs.compare.outputs.alarm != '' || needs.latency.result != 'success') }}"
    )
    python = re.search(r"(?m)^      - uses: actions/setup-python.*\n        with:\n          python-version: .+$",
                       job(workflow, "compare")).group()
    assert python in alarm


def test_latency_job_hands_its_failed_tests_to_the_alarm(tmp_path, capsys):
    workflow = WORKFLOW.read_text(encoding="utf-8")
    latency, alarm = job(workflow, "latency"), job(workflow, "alarm")
    assert "needs: [compare, latency]" in alarm
    assert '-m latency --junitxml="$RUNNER_TEMP/latency.xml"' in latency
    assert "        id: failed\n        if: failure()\n" in latency
    assert 'failed=$(python -m bench.instruments.reliability.ci failed-tests "$RUNNER_TEMP/latency.xml")\n' in latency
    assert 'echo "failed=$failed" >> "$GITHUB_OUTPUT"' in latency
    assert "      failed: ${{ steps.failed.outputs.failed }}\n" in latency
    comparison, names = alarm.split("      - name: ")[1:]
    assert "        if: needs.compare.outputs.alarm != ''\n" in comparison
    assert re.search(r"(?m)^        if: (.+)\n        timeout-minutes: 3 .*\n        continue-on-error: true", names).group(1) == (
        "${{ !cancelled() && needs.latency.result != 'success' }}"
    )
    assert "FAILED_TESTS: ${{ needs.latency.outputs.failed || '[]' }}\n" in names
    assert 'ci alarm --post-latency "$FAILED_TESTS" --scratch "$RUNNER_TEMP"' in names
    report = tmp_path / "latency.xml"
    report.write_text("""<testsuites><testsuite>
        <testcase classname="tests.test_a" name="test_ok"/>
        <testcase classname="tests.test_a" name="test_skip"><skipped/></testcase>
        <testcase classname="tests.test_a" name="test_slow[x]"><failure>text</failure></testcase>
        <testcase classname="tests.test_a" name="test_slow[y]"><failure>text</failure></testcase>
        <testcase classname="tests.test_a.TestB" name="test_setup"><error>text</error></testcase>
        <testcase classname="" name="tests.test_broken"><error>text</error></testcase>
        </testsuite></testsuites>""")
    assert ci.main(["failed-tests", str(report)]) == 0
    assert capsys.readouterr().out == (
        '["tests.test_a.TestB.test_setup", "tests.test_a.test_slow", "tests.test_broken"]\n')


@pytest.fixture
def alarm_issue(monkeypatch):
    """A stand-in for gh with one repository: the open alarm issue and its comments."""
    for name, value in {"GITHUB_SERVER_URL": "https://github.test", "GITHUB_REPOSITORY": "example/repo",
                        "GITHUB_RUN_ID": "42"}.items():
        monkeypatch.setenv(name, value)
    issue = {"body": None, "comments": []}

    def gh(*args):
        if args[:2] == ("label", "list"):
            return json.dumps([{"name": ci.ALARM_LABEL}])
        if args[:2] == ("issue", "create"):
            issue["body"] = Path(args[args.index("--body-file") + 1]).read_text()
            return "https://github.test/issue"
        if "POST" in args:
            issue["comments"].append(Path(args[args.index("-F") + 1].removeprefix("body=@")).read_text())
            return json.dumps({"id": len(issue["comments"]), "html_url": "https://github.test/comment"})
        if "repos/example/repo/issues" in args:
            return json.dumps({"number": 7, "title": ci.ALARM_TITLE, "body": issue["body"]}) if issue["body"] else ""
        if any(arg.startswith("repos/example/repo/issues/7/comments") for arg in args):
            return "\n".join(map(json.dumps, issue["comments"]))
        return json.dumps(issue["comments"][int(args[1].rsplit("/", 1)[1]) - 1])

    monkeypatch.setattr(ci, "gh", gh)
    return issue


@pytest.mark.parametrize("opened_meanwhile", [False, True])
def test_failed_latency_tests_leave_the_tracked_cells_as_they_are(alarm_issue, tmp_path, monkeypatch, opened_meanwhile):
    cells = [["upstream-main/r1", ["long-80/in-place"]]]
    alarm_issue["body"] = f"{ci.ALARM_MARKER}{json.dumps(cells)}\n```\n"
    if opened_meanwhile:
        reads = iter([lambda: None])  # the first read finds no open issue, the later ones do
        monkeypatch.setattr(ci, "open_alarm", lambda find=ci.open_alarm: next(reads, find)())
    assert ci.main(["alarm", "--post-latency", '["tests.test_a.test_slow"]', "--scratch", str(tmp_path)]) == 0
    assert alarm_issue["comments"] == [
        "[Reliability nightly run](https://github.test/example/repo/actions/runs/42)\n\n"
        "### Failed latency tests\n\n- `tests.test_a.test_slow`\n"]
    assert ci.alarm_state() == {"upstream-main/r1/long-80/in-place"}


@pytest.mark.parametrize("failed, text", [
    ('["tests.test_a.test_slow"]', "- `tests.test_a.test_slow`"), ("[]", "ended without naming a failed test")])
def test_failed_latency_tests_open_an_issue_that_later_nights_can_read(alarm_issue, tmp_path, failed, text):
    assert ci.main(["alarm", "--post-latency", failed, "--scratch", str(tmp_path)]) == 0
    assert text in alarm_issue["body"] and not alarm_issue["comments"]
    assert ci.alarm_state() == set()
    result = tmp_path / "alarm.json"
    result.write_text(json.dumps({"new": [["h/r1/c", "PASS", "FAIL", "NEW"]], "missing": False, "known": [["h/r1", ["c"]]]}))
    assert ci.main(["alarm", "--post", str(result), "--scratch", str(tmp_path)]) == 0
    assert ci.alarm_state() == {"h/r1/c"} and len(alarm_issue["comments"]) == 1


def test_scheduled_tables_publish_only_after_judgment_or_bootstrap():
    workflow = WORKFLOW.read_text(encoding="utf-8")
    publish = job(workflow, "publish")
    assert "needs: [compare, alarm]" in publish
    condition = re.search(r"(?ms)^    if: >-\n(.*?)^    runs-on:", publish).group(1)
    assert " ".join(condition.split()) == (
        "${{ !cancelled() && github.event_name == 'schedule' && "
        "(needs.compare.outputs.bootstrap == 'success' || needs.compare.outputs.status == '0' || "
        "(needs.compare.outputs.status == '1' && needs.alarm.result == 'success')) }}"
    )
    compare = job(workflow, "compare")
    assert re.search(r"(?ms)name: Validate bootstrap tables.*?^        id: bootstrap\n", compare)
    assert "bootstrap: ${{ steps.bootstrap.outcome }}" in compare
    assert "name: reliability-tables-pending" in compare and "name: reliability-tables-pending" in publish
    assert "name: reliability-tables\n" in publish


@pytest.mark.parametrize("hosts", [("upstream-v1.0.3",), ("upstream-v1.0.3", "upstream-main")])
def test_tables_are_assembled_from_one_shard_or_several(tmp_path, hosts):
    """actions/download-artifact v5 and newer puts a single match straight into the folder, without its name."""
    workflow = WORKFLOW.read_text(encoding="utf-8")
    script = dedent(re.search(r"(?ms)name: Assemble nightly tables\n        shell: bash\n        run: \|\n(.*?)\n\n", workflow).group(1))
    for host in hosts:
        folder = tmp_path / "shards" / (f"reliability-table-shard-{host}" if len(hosts) > 1 else "") / "r1"
        folder.mkdir(parents=True)
        row = {"host": host, "host_sha": "a" * 40, "cell": "reply-held-crash/in-place", "verdict": "PASS"}
        (folder / "results.jsonl").write_text(json.dumps(row) + "\n")
    subprocess.run(["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", script],
                   env={**os.environ, "RUNNER_TEMP": str(tmp_path)}, check=True)
    assert {path.name for path in (tmp_path / "current").iterdir()} == {f"reliability-{host}" for host in hosts}
    rows, _ = load_tables(tmp_path / "current")
    assert {key.split("/")[0] for key in rows} == set(hosts)
