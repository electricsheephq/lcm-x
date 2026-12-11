import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from bench.instruments.quick_card import cell_3255 as cell


@pytest.mark.parametrize("leaves,prepared,promoted,short,failed,trigger", [
    (3, 4, 1, False, False, "fires"),
    (2, 4, 0, False, False, "does not fire"),
    (0, 0, 1, False, False, "not applicable (this tree's defaults do not prepare)"),
    (3, 4, 1, True, False, "too few passes"),
    (3, 4, 1, False, True, "too few passes"),
])
def test_synthetic_cell(tmp_path, monkeypatch, leaves, prepared, promoted, short, failed, trigger):
    tree, out = tmp_path / "tree", tmp_path / "out"
    calls = []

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
            assert command[8:-2] == ["--variant", shape, "--id-mode", "fixture-mode", "--cycles", "9"]
        if failed and dest.name == "noid-S-prep":
            return SimpleNamespace(returncode=7)
        split = shape == "S"
        data = {
            "passes": [{"summary_calls": 1}, {"summary_calls": 2}],
            "real_compactions": [0] * (3 if short and config == "prep" else 4),
            "preparation": {"prepared": prepared if config == "default" else 4, "promoted": promoted},
            "prepared_refusals": {"chains_by_reason": {"host_unit_split": int(split)},
                                  "leaves_by_reason": {"host_unit_split": leaves if split else 0},
                                  "signature_chains": int(split), "signature_leaves": int(split)},
            "reach_summary": {"end": 1, "max": 2}, "store": {"cold_bind_copies": 2},
        }
        dest.mkdir()
        (dest / ("card.json" if arm == "noid" else "history.json")).write_text(json.dumps(data))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(cell, "ID", {"id_mode": "fixture-mode", "cycles": 9})
    monkeypatch.setattr(cell.subprocess, "run", run)
    monkeypatch.setattr(cell.subprocess, "check_output", lambda *_args, **_kwargs: "test-sha\n")
    cell.main(["--tree", str(tree), "--out", str(out)])
    report = json.loads((out / "cell.json").read_text())
    assert report["commit"] == "test-sha" and report["cell_version"] == "3255-v1"
    assert len(set(calls)) == 12
    assert (out / "cell.md").read_text().splitlines()[3] == f"- noid trigger: {trigger}"
    for arm, result in report["arms"].items():
        if failed and arm == "id":
            assert result["pass_minimum"] and result["trigger"] == "fires"
            continue
        row = result["runs"]["S-default"]
        if short or failed:
            assert set(row.values()) == {0, "too few passes"}
            assert result["positive_control"] == result["gain_information_only"] == "too few passes"
            if failed:
                assert result["runs"]["S-prep"] == {"exit_code": 7}
        else:
            assert result["positive_control"]["verdict"] == ("met" if promoted else "not met")
            assert result["gain_information_only"]["ratio"] == "no gain to compare"
            assert row["waste_share"] == (leaves / prepared if prepared else None)


def test_refusals(tmp_path, capsys):
    for out, reason in [(tmp_path / "tree/out", "OUT must be new and outside TREE"),
                        (tmp_path / "out", "id arm not frozen yet")]:
        with pytest.raises(SystemExit, match="2"):
            cell.main(["--tree", str(tmp_path / "tree"), "--out", str(out)])
        assert reason in capsys.readouterr().err and not out.exists()
