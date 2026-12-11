import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from bench.instruments.quick_card import cell_3255 as cell


@pytest.mark.parametrize("leaves,prepared,promoted,short,fault,trigger", [
    (3, 4, 1, False, False, "fires"),
    (2, 4, 0, False, False, "does not fire"),
    (0, 0, 1, False, False, "not applicable (S-default prepared no leaves)"),
    (3, 4, 1, True, False, "too few passes"),
    (3, 4, 1, False, "exit", "run failed"),
    (3, 4, 1, False, "verdict", "fires"),
    (3, 4, 1, False, "unpaired", "fires"),
])
def test_synthetic_cell(tmp_path, monkeypatch, leaves, prepared, promoted, short, fault, trigger):
    tree, out = tmp_path / "tree", tmp_path / "out"
    calls = []
    reach_end = {"out_of_reach": 1, "by_role": {"tool": 1}, "twins": 0, "ids": [23], "basis": "summary headers"}

    def run(command, *, check):
        dest = Path(command[-1])
        arm, shape, config = dest.name.split("-", 2)
        calls.append(dest.name)
        module = "run" if arm == "noid" else "history_3255"
        assert command[:4] == [cell.sys.executable, "-B", "-m", f"bench.instruments.quick_card.{module}"]
        assert command[4:8] == ["--tree", str(tree), "--config", config]
        if arm == "noid":
            suffix = "-parts" if shape == "P" else ""
            assert command[8:-2] == [*cell.NOID, "--smoke", "--shape", "screenshot-restart" + suffix]
        else:
            assert command[8:-2] == ["--variant", shape, "--id-mode", "shadow", "--cycles", "2"]
        if fault == "exit" and dest.name == "noid-S-default":
            return SimpleNamespace(returncode=1)
        split = shape == "S"
        count = prepared if config == "default" else 4
        lines = [cell.reach.REJECTION + "reason=host_unit_split leaves=1",
                 cell.reach.DETAIL + "tried=1:tool_group consumed=none slice=11..20/20",
                 cell.reach.REJECTION + "reason=host_unit_split leaves=1",
                 cell.reach.DETAIL + "tried=1:unequal consumed=none diff_side=slice slice=21..30/30",
                 cell.reach.REJECTION + "reason=unequal leaves=2",
                 cell.reach.DETAIL + "slice=31..40/40"] if split else []
        data = {
            "passes": [{"summary_calls": count, "cycle": cycle, "refusal_lines": lines}
                       for count, cycle in zip((1, 0, 2), (1, 1, 2), strict=True)],
            "real_compactions": [0] * (3 if short and config == "prep" else 4),
            "preparation": {"prepared": count, "promoted": promoted if count else 0,
                            "rejected": {"a": 2, "b": 2} if count else {}, "wasted": int(bool(count))},
            "prepared_refusals": {"chains_by_reason": {"host_unit_split": 2 * int(split)},
                                  "leaves_by_reason": {"host_unit_split": leaves if split else int(config == "default" and leaves == 3)},
                                  "chains": cell.reach.pair_chains(lines)["chains"],
                                  "signature_chains": int(split), "signature_leaves": int(split),
                                  "unpaired_details": int(fault == "unpaired" and dest.name == "noid-S-prep")},
            "reach_summary": {"end": 1, "max": 2}, "store": {"cold_bind_copies": 2},
        }
        if arm == "noid":
            data["scenario"] = {"store_windows": [{"reach": {}}, {"reach": reach_end}, {
                "screenshot_rows": [{"pair_rows": [[21, "assistant"], [22, "tool"]]}],
            }]}
        else:
            data["reach_summary"]["max_basis"] = "no summary rows"
            data["store_windows"] = [{}, reach_end]
        dest.mkdir()
        (dest / ("card.json" if arm == "noid" else "history.json")).write_text(json.dumps(data))
        return SimpleNamespace(returncode=int(fault == "verdict" and dest.name == "noid-S-default"))

    monkeypatch.setattr(cell.subprocess, "run", run)
    monkeypatch.setattr(cell.subprocess, "check_output", lambda *_args, **_kwargs: "test-sha\n")
    cell.main(["--tree", str(tree), "--out", str(out)])
    report = json.loads((out / "cell.json").read_text())
    assert report["commit"] == "test-sha" and report["cell_version"] == "3255-v1"
    assert len(set(calls)) == 12
    md = (out / "cell.md").read_text()
    assert f"- noid trigger: {trigger}\n" in md
    assert "host-id mode shadow (the product default)" in md and "host-id mode on" not in md
    assert md.endswith("P controls the rewrite cleanly only in cycle 1\n")
    assert "signature_waste_share (information only)" in md
    assert ("the two waste shares disagree about 0.5 on S-default: the reading goes to the maintainer" in md) == (leaves == 3 and not short)
    for arm in ("noid", "id"):
        reading = f"- {arm}: the control does not isolate at default: P discards 1 host_unit_split leaves"
        assert (reading in md) == (leaves == 3 and not short)
    assert all(md.index(line) < md.index("- noid trigger:") for line in md.splitlines()
               if "control does not isolate" in line or "the two waste shares disagree" in line)
    assert md.count("PC1's place: 11..20/20\n") == 1
    assert md.count("Screenshot pair store IDs: [[21, 22]]") == int(fault != "unpaired")
    assert md.count("end 1, max 2 (no summary rows)") == 6
    if fault == "verdict":
        assert md.splitlines()[2] == "- exit 1 from noid-S-default (the run's own verdict)"
    if fault in ("exit", "unpaired"):
        first = "run failed: S-default" if fault == "exit" else "instrument error: S-prep"
        assert md.splitlines()[2].startswith("- " + first)
    else:
        assert "instrument error" not in md and "run failed" not in md
    for arm, result in report["arms"].items():
        assert f"Excess over P (information only): {result['excess_over_p']}" in md.splitlines()
        row = result["runs"]["S-default"]
        failed = fault == "exit" and arm == "noid"
        error = fault == "unpaired" and arm == "noid"
        slices = ["11..20/20", "21..30/30"] if arm == "noid" else ["11..20/20"]
        assert result["runs"]["S-prep"]["pc1_slices"] == ("instrument error" if error else slices)
        assert result["failed_runs"] == (["S-default"] if failed else [])
        assert row["exit_code"] == int(arm == "noid" and fault in ("exit", "verdict"))
        if not failed:
            assert row["reach_end"] == reach_end and row["foreground_calls_per_pass"] == [1, 0, 2]
        control = result["positive_control"]
        assert (control if error else control["verdict"]) == ("instrument error" if error else "met" if promoted else "not met")
        if error:
            instrument = result["runs"]["S-prep"]
            assert instrument["unpaired_details"] == 1 and instrument["exit_code"] == 0
            assert all(value == "instrument error" for key, value in instrument.items()
                       if key not in ("exit_code", "unpaired_details"))
        if short or failed:
            status = "run failed" if failed else "too few passes"
            assert all(row[key] == status for key in cell.SHARES)
            assert result["trigger"] == result["gain_information_only"] == status
            assert list(result["runs"])[0] == ("S-default" if failed else "S-prep")
            assert row["exit_code"] == 1 if failed else row["prepared"] == 4 and row["foreground_calls"] == 3
        else:
            assert result["gain_information_only"]["ratio"] == "no gain to compare"
            assert row["waste_share"] == (leaves / prepared if prepared else None)
            assert row["signature_waste_share"] == (1 / prepared if prepared else None)
            assert row["decided_waste_share"] == (leaves / (promoted + 5) if prepared else None)
        assert result["excess_over_p"].get("default") == ((leaves - int(leaves == 3)) / prepared
                                                         if prepared and not short and not failed else None)
        assert row.get("signature_chains_by_cycle") == (("too few passes" if short else {"1": 2, "2": 1}) if arm == "id" else None)


def test_refusals(tmp_path, capsys):
    for out, reason in [(tmp_path / "tree/out", "OUT must be new and outside TREE")]:
        with pytest.raises(SystemExit, match="2"):
            cell.main(["--tree", str(tmp_path / "tree"), "--out", str(out)])
        assert reason in capsys.readouterr().err and not out.exists()
