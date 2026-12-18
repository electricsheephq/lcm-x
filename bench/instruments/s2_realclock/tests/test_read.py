"""Exercise the reader's gates with controlled, matched call sequences."""

import pytest

from bench.instruments.s2_realclock.read import read_pair
from bench.instruments.s2_realclock.run import write_json, write_jsonl

OPT_IN = (
    "Outcome: S2 stays opt-in for v0.33.0, per the ruling. "
    "The readings say whether lingering workers are the cause."
)


def make_arm(arm, rounds=4, heavy=4, light=4):
    s2_on = arm == "s2-on"
    meta = {
        "arm": arm, "rounds": rounds, "heavy": heavy, "light": light, "scale": 4096,
        "git_commit": "fixture-sha", "dirty": s2_on, "load_1m": 1.0,
        "embedding_stub": "history-stub", "recall_query_timeout_s": 8.0,
        "settings": {
            "LCM_RECALL_EXACT_RERUN_ENABLED": "true" if s2_on else "false",
            "LCM_ROLLUP_PAGED_READ_ENABLED": "false",
        },
    }
    rows = [
        {
            "round": round_no, "kind": kind, "position": position, "query": kind,
            "fts_hits": 0 if is_heavy else 2, "fts_coverage": "none" if is_heavy else "ok",
            "first_fts_capped_expiry": is_heavy, "busy_pool": False,
            "degraded_reasons": ["full-text rerun expired"] if is_heavy and s2_on else [],
            "target_found_in_rerun": False, "elapsed_ms": 1.0,
            "free_fts_slots": 4, "live_fts_threads": [],
        }
        for round_no in range(1, rounds + 1)
        for kind, count, is_heavy in (("heavy", heavy, True), ("light", light, False))
        for position in range(1, count + 1)
    ]
    return meta, rows


def read_report(tmp_path, capsys, off, on):
    folders = []
    for meta, rows in (off, on):
        folder = tmp_path / meta["arm"]
        folder.mkdir()
        write_json(folder / "meta.json", meta)
        write_jsonl(folder / "results.jsonl", rows)
        write_jsonl(folder / "runs.jsonl", [])
        (folder / "DONE").touch()
        folders.append(folder)
    read_pair(*folders)
    return capsys.readouterr().out.splitlines()


def gates(report):
    return [line.split(" — ")[0] for line in report if line.startswith("G")]


def test_g1_fails_on_fewer_light_hits(tmp_path, capsys):
    off, on = make_arm("all-off"), make_arm("s2-on")
    on[1][4]["fts_hits"] = 1
    report = read_report(tmp_path, capsys, off, on)
    assert gates(report) == ["G1 FAIL", "G2 PASS", "G3 PASS", "G4 PASS", "G5 PASS"]
    assert OPT_IN in report


@pytest.mark.parametrize("busy_signal", [
    {"busy_pool": True, "degraded_reasons": ["full-text arm unavailable"]},
    {"degraded_reasons": ["full-text rerun skipped: workers busy"]},
], ids=["capacity-error", "busy-reason"])
def test_g2_heavy_busy_pool_outranks_g3_void(tmp_path, capsys, busy_signal):
    off, on = make_arm("all-off"), make_arm("s2-on")
    on[1][0].update(first_fts_capped_expiry=False, **busy_signal)
    report = read_report(tmp_path, capsys, off, on)
    assert gates(report) == ["G1 PASS", "G2 FAIL", "G3 VOID", "G4 PASS", "G5 PASS"]
    assert any(line.startswith("G2 FAIL") and "r1/heavy1" in line for line in report)
    assert OPT_IN in report


def test_g5_void_outranks_g1_fail(tmp_path, capsys):
    off, on = make_arm("all-off"), make_arm("s2-on")
    off[0]["load_1m"] = 2.01
    on[1][4]["fts_hits"] = 1
    report = read_report(tmp_path, capsys, off, on)
    assert gates(report) == ["G1 FAIL", "G2 PASS", "G3 PASS", "G4 PASS", "G5 VOID"]
    assert "Outcome: VOID; rerun." in report


@pytest.mark.parametrize("shape", [(3, 4, 4), (4, 3, 4), (4, 4, 3), (0, 4, 4), (4, 0, 0)])
def test_short_counts_are_rehearsals(tmp_path, capsys, shape):
    report = read_report(tmp_path, capsys, make_arm("all-off", *shape), make_arm("s2-on", *shape))
    assert len(gates(report)) == 5
    assert report[5] == "rehearsal, not a reading"
    assert not any(line.startswith("Outcome:") for line in report)


def test_clean_pass(tmp_path, capsys):
    off, on = make_arm("all-off"), make_arm("s2-on")
    # A new "none" from an expired rerun does not indicate a busy pool.
    off[1][0]["fts_coverage"] = "ok"
    report = read_report(tmp_path, capsys, off, on)
    assert gates(report) == [f"G{i} PASS" for i in range(1, 6)]
    assert "Outcome: S2 goes on by default, per the ruling." in report
    assert "all-off commit fixture-sha, dirty=False" in report
    assert "s2-on commit fixture-sha, dirty=True" in report


def test_rejects_rerun_expiry_in_all_off(tmp_path, capsys):
    off, on = make_arm("all-off"), make_arm("s2-on")
    off[1][0]["degraded_reasons"] = ["full-text rerun expired"]
    with pytest.raises(ValueError, match="all-off reported full-text rerun expired"):
        read_report(tmp_path, capsys, off, on)
