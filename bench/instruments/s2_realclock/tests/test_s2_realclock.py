"""A tiny real-clock subprocess smoke with an intentionally unreached G3."""

import json
import subprocess
import sys
import time


MODULE = "bench.instruments.s2_realclock"


def test_two_arm_realclock_smoke(tmp_path):
    deadline = time.monotonic() + 55

    def run(module, *args):
        return subprocess.run([sys.executable, "-B", "-m", f"{MODULE}.{module}", *map(str, args)],
                              check=True, text=True, capture_output=True, timeout=max(1, deadline - time.monotonic()))

    off, on = tmp_path / "off", tmp_path / "on"
    for arm, folder in (("all-off", off), ("s2-on", on)):
        run("run", "--arm", arm, "--rounds", 1, "--heavy", 1, "--light", 1, "--scale", 4, "--out", folder)
        for name in ("results.jsonl", "runs.jsonl", "meta.json", "DONE"):
            assert (folder / name).is_file()
        meta = json.loads((folder / "meta.json").read_text())
        assert isinstance(meta["dirty"], bool)
        rows = [json.loads(line) for line in (folder / "results.jsonl").read_text().splitlines()]
        assert [row["kind"] for row in rows] == ["heavy", "light"]
        assert all(row["summary_coverage"] == "full" for row in rows)
        assert rows[1]["fts_coverage"] == "ok" and rows[1]["target_found"]
        workers = [json.loads(line) for line in (folder / "runs.jsonl").read_text().splitlines()]
        assert len(workers) == 2
        assert all(row["outcome"] == "ok" and row["hit_count"] > 0 for row in workers)
        assert all(row["start_monotonic_s"] <= row["end_monotonic_s"] < row["deadline_monotonic_s"]
                   for row in workers)
    report = run("read", off, on).stdout
    assert [line[:2] for line in report.splitlines() if line.startswith("G")] == [f"G{i}" for i in range(1, 6)]
    assert "G3 VOID" in report
    assert "G4 PASS" in report
    assert "rehearsal, not a reading" in report.splitlines()
    assert "Outcome:" not in report
