"""ACP startup and retry receipts with synthetic host exits."""
from types import SimpleNamespace

import pytest

from bench.instruments.reliability import cells, process_cell as PC, report


DETAIL = "Details: No module named 'acp.task.queue'"
IMPORT_ERROR = "The ACP server can't start: its protocol packages are missing from this install.\n"
IMPORT_ERROR += DETAIL + "\nDetails: later line\n"


@pytest.mark.parametrize(("stop_after_tool", "failures", "starts", "turns", "verdict"), [
    (False, (IMPORT_ERROR,), 2, [1], "done"),
    (False, (IMPORT_ERROR, IMPORT_ERROR), 2, [], "error"),
    (False, ("different startup error\n",), 1, [], "error"),
    (False, (), 1, [1], "error"),
    (True, (IMPORT_ERROR,), 2, [0, 1], "clean_exit"),
    (True, (IMPORT_ERROR, IMPORT_ERROR), 2, [], "error"),
], ids=["retry-succeeds", "retry-fails", "other-start-error", "after-initialize", "stop-retry", "stop-retry-fails"])
def test_host_start(tmp_path, monkeypatch, stop_after_tool, failures, starts, turns, verdict):
    cell = cells.select("baseline/in-place/acp")[0]
    cell["stop_after_tool"] = stop_after_tool
    cell["final_compaction_check"] = False
    monkeypatch.setattr(PC.FP, "FakeProvider", lambda *a, **k: None)
    monkeypatch.setattr(PC.FP, "ProxySink", lambda *a: None)
    run = PC.ProcessCell(cell, tmp_path, {"src": str(tmp_path)}, "acp-process", 5)
    run.argv, run.env = lambda: [], lambda: {}
    launched, closed, prompted = [], [], []
    stderr = tmp_path / "host-A.stderr"
    if failures and failures[0] != IMPORT_ERROR:
        stderr.write_text(IMPORT_ERROR)  # previous output must not authorize a retry

    def spawn(_argv, _env, _cwd, path):
        i = len(launched)
        launched.append(i)
        path.touch()

        def initialize(_timeout):
            if i < len(failures):
                with path.open("a") as stream:
                    stream.write(failures[i])
                raise PC.AD.ProcessGone("initialize EOF")

        def close():
            closed.append(i)
            return 1 if i < len(failures) else 0

        return SimpleNamespace(initialize=initialize, close=close, killed=False, sent_term=False,
                               new_session=lambda *_: "test")

    def turn(n, _kind="normal"):
        prompted.append(n)
        if not failures:
            with stderr.open("a") as stream:
                stream.write(IMPORT_ERROR)
            raise PC.AD.ProcessGone("turn EOF")

    monkeypatch.setattr(PC.AD, "AcpProcess", spawn)
    monkeypatch.setattr(PC.P1, "extend_turns", lambda *_: [1])
    monkeypatch.setattr(PC.stop_turn, "snapshot", lambda *_: None)
    monkeypatch.setattr(run, "turn", turn)
    result = run.run_phase(1)
    assert (result["exit"], len(launched), prompted) == (verdict, starts, turns)
    assert closed == launched
    assert run.phase_record(1, result)["host_start_retries"] == ([DETAIL] if starts == 2 else [])


def test_matrix_reports_only_nonzero_start_retries(tmp_path):
    row = {"cell": "baseline/in-place/acp", "host": "fixture", "host_sha": "fixture",
           "plugin_ref": "fixture", "plugin_sha": "fixture", "verdict": "PASS"}
    report.write(tmp_path, [row], 0)
    assert "Retried host starts" not in (tmp_path / "MATRIX.md").read_text()
    report.write(tmp_path, [{**row, "host_start_retries": 2}], 0)
    assert "Retried host starts: 2." in (tmp_path / "MATRIX.md").read_text()
