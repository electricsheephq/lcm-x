"""Read G1–G5 and the diagnostics from an all-off / s2-on run pair."""

import argparse
import json
from pathlib import Path
from statistics import median


def load_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def load_arm(folder, arm):
    if not (folder / "DONE").is_file():
        raise ValueError(f"missing DONE in {folder}")
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    if meta["arm"] != arm:
        raise ValueError(f"expected {arm}, got {meta['arm']} in {folder}")
    if meta["settings"] != {
        "LCM_RECALL_EXACT_RERUN_ENABLED": "true" if arm == "s2-on" else "false",
        "LCM_ROLLUP_PAGED_READ_ENABLED": "false",
    } or meta["recall_query_timeout_s"] != 8.0:
        raise ValueError(f"unexpected settings in {folder}")
    results = load_jsonl(folder / "results.jsonl")
    sequence = [(r, kind, i) for r in range(1, meta["rounds"] + 1)
                for kind in ("heavy", "light") for i in range(1, meta[kind] + 1)]
    if not sequence or sequence != [(row["round"], row["kind"], row["position"]) for row in results]:
        raise ValueError(f"incomplete or out-of-order call sequence in {folder}")
    return meta, results, load_jsonl(folder / "runs.jsonl")


def gate(name, passed, numbers, *, control=False):
    verdict = "PASS" if passed else "VOID" if control else "FAIL"
    print(f"{name} {verdict} — {numbers}")
    return verdict


def light_findings(off, on):
    lower_hits, new_none, new_busy = [], [], []
    for before, after in zip(off, on, strict=True):
        where = f"r{before['round']}/m{before['position']}"
        old, new = before["fts_hits"], after["fts_hits"]
        if new < old:
            lower_hits.append(f"{where} {old}→{new}")
        if after["fts_coverage"] == "none" and before["fts_coverage"] != "none":
            new_none.append(where)
        if after["busy_pool"] and not before["busy_pool"]:
            new_busy.append(where)
    return lower_hits, new_none, new_busy


def format_ms(values):
    return ", ".join(f"{value:.3f}" for value in values)


def read_pair(off_dir, on_dir):
    arms = (load_arm(off_dir, "all-off"), load_arm(on_dir, "s2-on"))
    off_meta, off, _ = arms[0]
    on_meta, on, _ = arms[1]
    for key in ("git_commit", "scale", "rounds", "heavy", "light", "embedding_stub"):
        if off_meta[key] != on_meta[key]:
            raise ValueError(f"arm metadata differs on {key}")
    if [row["query"] for row in off] != [row["query"] for row in on]:
        raise ValueError("queries differ between arms")
    off_light, on_light = ([row for row in rows if row["kind"] == "light"] for rows in (off, on))
    off_heavy, on_heavy = ([row for row in rows if row["kind"] == "heavy"] for rows in (off, on))

    fewer, none, busy = light_findings(off_light, on_light)
    g1 = gate("G1", not fewer, f"s2-on had fewer full-text hits in {len(fewer)}/{len(off_light)} light calls"
              f"{': ' + ', '.join(fewer) if fewer else ''}")
    g2 = gate("G2", not (none or busy), f"new full-text coverage none {len(none)}/{len(off_light)}"
              f" [{', '.join(none)}]; new busy-pool reason {len(busy)}/{len(off_light)} [{', '.join(busy)}]")
    capped = [sum(row["first_fts_capped_expiry"] for row in rows) for rows in (off_heavy, on_heavy)]
    expired = sum("full-text rerun expired" in row["degraded_reasons"] for row in on_heavy)
    n = len(off_heavy)
    g3 = gate("G3", capped == [n, n] and expired * 2 >= n,
              f"first full-text attempt hit its cap all-off {capped[0]}/{n}, s2-on {capped[1]}/{n}; "
              f"s2-on full-text rerun expired {expired}/{n} (need at least half)", control=True)
    light_ok = sum(row["fts_coverage"] == "ok" and row["fts_hits"] >= 1 for row in off_light)
    g4 = gate("G4", light_ok == len(off_light),
              f"all-off light calls with full-text coverage ok and at least one hit {light_ok}/{len(off_light)}",
              control=True)
    loads = [(meta["arm"], meta["load_1m"]) for meta in (off_meta, on_meta)]
    g5 = gate("G5", all(load <= 2.0 for _, load in loads),
              "1-minute load at start (need at most 2.0): "
              + ", ".join(f"{arm} {load:.3f}{' (VOID)' if load > 2.0 else ''}" for arm, load in loads), control=True)

    if "VOID" in (g3, g4, g5):
        print("Outcome: VOID; rerun.")
    elif "FAIL" in (g1, g2):
        print("Outcome: S2 stays opt-in for v0.33.0.")
    else:
        print("Outcome: S2 goes on by default.")

    print("Readings")
    for meta, results, runs in arms:
        arm = meta["arm"]
        overrun = [run["past_deadline_ms"] for run in runs if run["abandoned"]]
        if overrun:
            print(f"{arm} abandoned workers past deadline (ms): "
                  f"median {median(overrun):.3f}, maximum {max(overrun):.3f}, n={len(overrun)}")
        else:
            print(f"{arm} abandoned workers past deadline (ms): median n/a, maximum n/a, n=0")
        starts = [f"r{row['round']}/m{row['position']} {row['free_fts_slots']} free, "
                  f"{len(row['live_fts_threads'])} live" for row in results if row["kind"] == "light"]
        print(f"{arm} free slots and live full-text workers at light call starts: {'; '.join(starts)}")
        print(f"{arm} elapsed ms per call: {format_ms(row['elapsed_ms'] for row in results)}")
    print(f"s2-on heavy calls that found their target through the rerun: "
          f"{sum(row['target_found_in_rerun'] for row in on_heavy)}/{n}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("all_off", type=Path)
    parser.add_argument("s2_on", type=Path)
    args = parser.parse_args()
    try:
        read_pair(args.all_off, args.s2_on)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
