"""Run and score the two #3255-shaped quick-card arms."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from bench.instruments.quick_card import reach

CELL_VERSION = "3255-v1"
NOID = ["--restart-clearing", "kit", "--turns", "80"]
ID = {"id_mode": "shadow", "cycles": 2}
SHAPES = {"S": "screenshot-restart", "P": "screenshot-restart-parts"}
CONFIGS = ("prep", "default", "default-no-prep")
SPLIT = "host_unit_split"
TOO_FEW = "too few passes"
SHARES = ("waste_share", "signature_waste_share", "decided_waste_share")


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
    receipt = out / filename
    if not receipt.is_file():
        return {"exit_code": result.returncode}

    data = json.loads(receipt.read_text())
    prep, refusals = data["preparation"], data["prepared_refusals"]
    store = data.get("store", {}) if arm == "noid" else {}
    summary = data.get("reach_summary")
    void = "void_windows" in (summary or {})
    pair_rows = []
    if arm == "noid":
        windows = data["scenario"]["store_windows"]
        reach_end = None if void else next((window["reach"] for window in reversed(windows) if "reach" in window), None)
        pair_rows = [[store_id for store_id, _ in row["pair_rows"]]
                     for window in windows for row in window.get("screenshot_rows", []) if "pair_rows" in row]
    else:
        reach_end = None if void else data["store_windows"][-1]
    decided = prep["promoted"] + sum(prep["rejected"].values()) + prep["wasted"]
    split = refusals["leaves_by_reason"].get(SPLIT, 0)
    calls = [step["summary_calls"] for step in data["passes"]]
    by_cycle = {}
    if arm == "id":
        for entry in data["passes"]:
            cycle = entry["cycle"]
            by_cycle[cycle] = by_cycle.get(cycle, 0) + reach.pair_chains(entry["refusal_lines"])["signature_chains"]
    return {
        "exit_code": result.returncode,
        "foreground_calls": sum(calls), "foreground_calls_per_pass": calls,
        "real_passes": len(data["real_compactions"]),
        **{key: prep[key] for key in ("prepared", "promoted")},
        **{key: refusals[key] for key in ("chains_by_reason", "leaves_by_reason", "signature_chains",
                                         "signature_leaves", "unpaired_details")},
        "reach_summary": summary,
        "reach_end": {key: reach_end[key] for key in ("out_of_reach", "by_role", "twins", "ids", "basis")}
        if reach_end is not None else ("void" if void else None),
        "pc1_slices": [detail["slice"] for chain in refusals["chains"] if chain["reason"] == SPLIT
                       and (arm == "noid" or any(
                           detail["consumed"] == "none" and any(entry.partition(":")[2] == "tool_group"
                                                               for entry in (detail["tried"] or "").split(","))
                           for detail in chain["details"]
                       ))
                       for detail in chain["details"] if detail["slice"] is not None],
        **({"pair_rows": pair_rows} if pair_rows else {}),
        "waste_share": split / prep["prepared"] if prep["prepared"] else None,
        "signature_waste_share": refusals["signature_leaves"] / prep["prepared"] if prep["prepared"] else None,
        "decided_waste_share": split / decided if decided else None,
        **({"signature_chains_by_cycle": by_cycle} if arm == "id" else {}),
        **{key: store[key] for key in ("cold_bind_copies",) if key in store},
    }


def positive_control(arm, runs):
    field = "chains_by_reason" if arm == "noid" else "signature_chains"
    s, p = runs["S-prep"], runs["P-prep"]
    s_chains, p_chains = (row[field] for row in (s, p))
    if arm == "noid":
        s_chains, p_chains = s_chains.get(SPLIT, 0), p_chains.get(SPLIT, 0)
    met = s_chains >= 1 and p_chains == 0 and p["prepared"] > 0 and p["promoted"] > 0
    return {"verdict": "met" if met else "not met", "chain_kind": SPLIT if arm == "noid" else field,
            "S_chains": s_chains, "P_chains": p_chains, "P_prepared": p["prepared"], "P_promoted": p["promoted"]}


def score(arm, runs):
    failed = [name for name, row in runs.items() if "real_passes" not in row]
    errors = [name for name, row in runs.items() if row.get("unpaired_details", 0) > 0]
    reach_void = [name for name, row in runs.items() if "void_windows" in (row.get("reach_summary") or {})]
    minimum = all(row["real_passes"] >= 4 for name, row in runs.items() if name not in failed)

    def withheld(*names, require_minimum=True):
        if any(name in failed for name in names):
            return "run failed"
        if any(name in errors for name in names):
            return "instrument error"
        return TOO_FEW if require_minimum and not minimum else None

    control = withheld("S-prep", "P-prep", require_minimum=False) or positive_control(arm, runs)
    figures = (*SHARES, "signature_chains_by_cycle") if arm == "id" else SHARES
    runs = dict(sorted(runs.items(), key=lambda item: item[0] not in failed))
    for name, row in runs.items():
        if name in errors:
            keep = ("exit_code", "unpaired_details", "reach_summary", "reach_end") if name in reach_void else ("exit_code", "unpaired_details")
            runs[name] = {key: value if key in keep else "instrument error"
                          for key, value in row.items()}
        elif status := withheld(name):
            runs[name] = row | dict.fromkeys(figures, status)
    share = runs["S-default"]["waste_share"]
    trigger = "not applicable (S-default prepared no leaves)"
    if share is not None:
        trigger = ("fires" if share > 0.5 else "does not fire") if isinstance(share, (int, float)) else share
    gain = withheld(*(f"{shape}-{config}" for shape in SHAPES for config in CONFIGS[1:]))
    if gain is None:
        gain = compute_gain(runs)
    excess = {}
    for config in CONFIGS:
        s, p = (runs[f"{shape}-{config}"]["waste_share"] for shape in SHAPES)
        if isinstance(s, (int, float)) and isinstance(p, (int, float)):
            excess[config] = s - p
    return {"pass_minimum": minimum and not failed, "runs": runs, "failed_runs": failed,
            "instrument_errors": errors, "reach_void": reach_void, "positive_control": control, "trigger": trigger,
            "gain_information_only": gain, "excess_over_p": excess}


def compute_gain(runs):
    gain = {shape: runs[f"{shape}-default-no-prep"]["foreground_calls"] - runs[f"{shape}-default"]["foreground_calls"]
            for shape in SHAPES}
    gain["ratio"] = gain["S"] / gain["P"] if gain["P"] > 0 else "no gain to compare"
    return gain


def markdown(report):
    lines = ["# #3255-shaped cell", ""]
    for arm, result in report["arms"].items():
        for name, row in result["runs"].items():
            if row["exit_code"] and name not in result["failed_runs"]:
                lines.append(f"- exit {row['exit_code']} from {arm}-{name} (the run's own verdict)")
    for key, label in (("instrument_errors", "instrument error"), ("failed_runs", "run failed")):
        for arm, result in report["arms"].items():
            if result[key]:
                lines.append(f"- {label}: {', '.join(result[key])} ({arm})")
    for arm, result in report["arms"].items():
        if names := result.get("reach_void"):
            lines.append(f"- reach void: {', '.join(names)} ({arm}); composite summary rows, so no reach figure is reported")
    for arm, result in report["arms"].items():
        runs = result["runs"]
        share, decided = (runs["S-default"][key] for key in ("waste_share", "decided_waste_share"))
        if result["trigger"] in ("fires", "does not fire") and isinstance(decided, (int, float)):
            if (share > 0.5) != (decided > 0.5):
                lines.append("- the two waste shares disagree about 0.5 on S-default: the reading goes to the maintainer")
        for config in CONFIGS:
            row = runs[f"P-{config}"]
            if isinstance(row["waste_share"], (int, float)) and row["waste_share"] > 0:
                lines.append(f"- {arm}: the control does not isolate at {config}: P discards {row['leaves_by_reason'][SPLIT]} host_unit_split leaves")
    for arm, result in report["arms"].items():
        mode = ID["id_mode"]
        mode_label = "the product default" if mode == "shadow" else "a non-default host-id mode"
        suffix = f" — host-id mode {mode} ({mode_label})" if arm == "id" else ""
        lines.append(f"- {arm} trigger: {result['trigger']}{suffix}")
    for arm, result in report["arms"].items():
        control = result["positive_control"]
        details = ", ".join(f"{key}={value}" for key, value in control.items()) if isinstance(control, dict) else control
        lines.append(f"- {arm} positive control: {details}")
    for arm, result in report["arms"].items():
        runs = result["runs"]
        fields = dict.fromkeys(key for row in runs.values() for key in row)
        lines.extend(["", f"## {arm}", "", f"Gain (information only): {result['gain_information_only']}", "",
                      f"Excess over P (information only): {result['excess_over_p']}", ""])
        s_prep = runs["S-prep"]
        slices = s_prep.get("pc1_slices", "run failed")
        lines.append(f"PC1's place: {', '.join(slices) or 'none' if isinstance(slices, list) else slices}")
        if arm == "noid" and "pair_rows" in s_prep:
            lines.append(f"Screenshot pair store IDs: {s_prep['pair_rows']}")
        lines.append("")
        lines.append("| Run | " + " | ".join(f"{key} (information only)" if key in SHARES[1:] else key
                                              for key in fields) + " |")
        lines.append("| --- |" + " --- |" * len(fields))
        for name, row in runs.items():
            missing = "instrument error" if name in result["instrument_errors"] else "—"
            if isinstance(summary := row.get("reach_summary"), dict) and "void_windows" in summary:
                row = row | {"reach_summary": f"void ({summary['composite_rows']} composite rows in {summary['void_windows']} windows)"}
            elif arm == "id" and isinstance(summary, dict) and "max_basis" in summary:
                row = row | {"reach_summary": f"end {summary['end']}, max {summary['max']} ({summary['max_basis']})"}
            lines.append(f"| {name} | " + " | ".join(str(row.get(key, missing)) for key in fields) + " |")
        if arm == "id":
            lines.extend(["", "P controls the rewrite cleanly only in cycle 1"])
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
