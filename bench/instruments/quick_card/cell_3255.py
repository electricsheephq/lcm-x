"""Run and score the two #3255-shaped quick-card arms."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

CELL_VERSION = "3255-v1"
NOID = ["--restart-clearing", "kit", "--turns", "80"]
ID = {"id_mode": None, "cycles": None}
SHAPES = {"S": "screenshot-restart", "P": "screenshot-restart-parts"}
CONFIGS = ("prep", "default", "default-no-prep")
SPLIT = "host_unit_split"
TOO_FEW = "too few passes"


def run_one(arm, shape, config, tree, out):
    if arm == "noid":
        module, filename = "run", "card.json"
        options = [*NOID, "--smoke", "--shape", SHAPES[shape]]
    else:
        module, filename = "history_3255", "history.json"
        options = ["--variant", shape, "--id-mode", str(ID["id_mode"]), "--cycles", str(ID["cycles"])]
    result = subprocess.run([
        sys.executable, "-B", "-m", f"bench.instruments.quick_card.{module}",
        "--tree", str(tree), "--config", config, *options, "--out", str(out),
    ], check=False)
    if result.returncode:
        return {"exit_code": result.returncode}

    data = json.loads((out / filename).read_text())
    prep, refusals = data["preparation"], data["prepared_refusals"]
    store = data.get("store", {}) if arm == "noid" else {}
    return {
        "exit_code": 0,
        "foreground_calls": sum(step["summary_calls"] for step in data["passes"]),
        "real_passes": len(data["real_compactions"]),
        **{key: prep[key] for key in ("prepared", "promoted")},
        **{key: refusals[key] for key in ("chains_by_reason", "leaves_by_reason", "signature_chains", "signature_leaves")},
        "reach_summary": data["reach_summary"],
        "waste_share": refusals["leaves_by_reason"].get(SPLIT, 0) / prep["prepared"] if prep["prepared"] else None,
        **{key: store[key] for key in ("cold_bind_copies",) if key in store},
    }


def score(arm, runs):
    field = "chains_by_reason" if arm == "noid" else "signature_chains"
    report = {"pass_minimum": all(row.get("real_passes", 0) >= 4 for row in runs.values()), "runs": runs}
    if not report["pass_minimum"]:
        report["runs"] = {name: {key: value if key == "exit_code" else TOO_FEW for key, value in row.items()}
                          for name, row in runs.items()}
        return report | dict(positive_control=TOO_FEW, trigger=TOO_FEW, gain_information_only=TOO_FEW)

    s, p = runs["S-prep"], runs["P-prep"]
    s_chains, p_chains = (row[field] for row in (s, p))
    if arm == "noid":
        s_chains, p_chains = s_chains.get(SPLIT, 0), p_chains.get(SPLIT, 0)
    met = s_chains >= 1 and p_chains == 0 and p["prepared"] > 0 and p["promoted"] > 0
    share = runs["S-default"]["waste_share"]
    trigger = "not applicable (this tree's defaults do not prepare)"
    if share is not None:
        trigger = "fires" if share > 0.5 else "does not fire"
    gain = {shape: runs[f"{shape}-default-no-prep"]["foreground_calls"] - runs[f"{shape}-default"]["foreground_calls"]
            for shape in SHAPES}
    gain["ratio"] = gain["S"] / gain["P"] if gain["P"] > 0 else "no gain to compare"
    return report | {
        "positive_control": {"verdict": "met" if met else "not met", "chain_kind": SPLIT if arm == "noid" else field,
                             "S_chains": s_chains, "P_chains": p_chains, "P_prepared": p["prepared"],
                             "P_promoted": p["promoted"]},
        "trigger": trigger,
        "gain_information_only": gain,
    }


def markdown(report):
    lines = ["# #3255-shaped cell", ""]
    for arm, result in report["arms"].items():
        control = result["positive_control"]
        details = ", ".join(f"{key}={value}" for key, value in control.items()) if isinstance(control, dict) else control
        lines.extend([f"- {arm} positive control: {details}", f"- {arm} trigger: {result['trigger']}"])
    for arm, result in report["arms"].items():
        runs = result["runs"]
        fields = dict.fromkeys(key for row in runs.values() for key in row)
        lines.extend(["", f"## {arm}", "", f"Gain (information only): {result['gain_information_only']}", ""])
        lines.append("| Run | " + " | ".join(fields) + " |")
        lines.append("| --- |" + " --- |" * len(fields))
        for name, row in runs.items():
            lines.append(f"| {name} | " + " | ".join(str(row.get(key, "—")) for key in fields) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arms", choices=("noid", "id", "noid,id", "id,noid"), default="noid,id")
    args = parser.parse_args(argv)
    arms = args.arms.split(",")
    tree, out = args.tree.resolve(), args.out.resolve()
    if out.is_relative_to(tree) or out.exists() or args.out.is_symlink():
        parser.error("OUT must be new and outside TREE")
    if "id" in arms and None in ID.values():
        parser.error("id arm not frozen yet")
    commit = subprocess.check_output(["git", "-C", str(tree), "rev-parse", "HEAD"], text=True).strip()
    out.mkdir(parents=True)
    report = {"cell_version": CELL_VERSION, "commit": commit, "arms": {}}
    for arm in arms:
        runs = {f"{shape}-{config}": run_one(arm, shape, config, tree, out / f"{arm}-{shape}-{config}")
                for shape in SHAPES for config in CONFIGS}
        report["arms"][arm] = score(arm, runs)
    (out / "cell.json").write_text(json.dumps(report, indent=2) + "\n")
    (out / "cell.md").write_text(markdown(report))


if __name__ == "__main__":
    main()
