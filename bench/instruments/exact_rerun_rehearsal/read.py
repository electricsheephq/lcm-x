"""Read the fixed rule using only the public index and call records."""

import json
import math
import random
from collections import Counter
from hashlib import sha256
from statistics import mean, median

RULE_HASH = "b6d30e375f4e500dc764587d412ac599d9cf5ed142148f4858701c29a7533f83"
ARMS = ("off", "on")
ROUNDS = (1, 2, 3)
MODES = ("serial", "four")
SEMANTIC_BUSY = "semantic workers busy"
BUSY = {SEMANTIC_BUSY, "full-text arm skipped: workers busy", "full-text rerun skipped: workers busy"}
QUOTAS = {"identifier": 50, "quoted": 25}
BANDS = ("1", "2–5", "6–50", ">50")
SEED = 20261217


def rule_hash(path):
    value = sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if value != RULE_HASH:
        raise ValueError("rule hash mismatch")
    return value


def paired_interval(differences):
    randomizer = random.Random(SEED)
    draws = sorted(mean(randomizer.choices(differences, k=len(differences))) for _ in range(10_000))
    return draws[249], draws[9749]


def rows_from(directory):
    index = json.loads((directory / "index.json").read_text())
    meta = json.loads((directory / "meta.json").read_text())
    records = {mode: [json.loads(line) for line in (directory / f"{mode}.jsonl").read_text().splitlines()]
               for mode in MODES}
    return index, records, meta


def render(index, records, recall_limit, digest=RULE_HASH, *, test_run=False, unresolved_tools=0):
    prefix = "TEST " if test_run else ""
    heading = [f"{prefix}Exact-search rerun rehearsal", f"Rule SHA-256 {digest}",
               f"Unnamed, unmatched tool results: {unresolved_tools}", ""]
    lines = [*heading, "| Reading | Off | On | Bar | Result |", "|---|---:|---:|---|---|"]
    ids = {row["index"] for row in index}
    expected = {(i, arm, n) for i in ids for arm in ARMS for n in ROUNDS}
    paired = {mode: {(r["index"], r["arm"], r["round"]): r for r in records[mode]} for mode in MODES}
    if not ids or any(set(paired[mode]) != expected or len(records[mode]) != len(expected) for mode in MODES):
        return "\n".join([*heading, f"{prefix}NOT READABLE (missing, duplicate or unexpected calls)", ""])

    serial = paired["serial"]
    counts = {i: sum(serial[i, "off", n]["cut"] for n in ROUNDS) for i in ids}
    for group in ("R", "D"):
        members = [row["index"] for row in index if row["set"] == group]
        reached = sum(counts[i] > 0 for i in members)
        asked = sum(row["occurrences"] for row in index if row["set"] == group)
        reach = f"{reached}/{len(members)} ({reached / len(members):.1%})" if members else "0/0 (n/a)"
        note = "works, hardly matters" if group == "R" and members and reached / len(members) < 0.01 else "—"
        lines.append(f"| Reach {group} | {reach} ({asked} occurrences) | — | — | {note} |")

    cut = sorted(i for i, count in counts.items() if count >= 2)
    other = sorted(ids - set(cut))
    drawn = Counter((row["kind"], row["band"]) for row in index if row["set"] == "D")
    eligible = [row["index"] for row in index if row["index"] in cut and row["target_count"]]
    no_target = ", ".join(str(i) for i in sorted(set(cut) - set(eligible))) or "none"
    shortages = "; ".join(f"{kind} {band}: {drawn[kind, band]}/{quota}"
                          for kind, quota in QUOTAS.items() for band in BANDS if drawn[kind, band] < quota)
    lines.append(f"| D short bands | {shortages or 'none'} | — | — | — |")
    lines.append(f"| Cut without targets (indices) | {len(cut) - len(eligible)} ({no_target}) | — | — | — |")
    enough = len(eligible) >= 30
    lines.append(f"| Enough data | {len(eligible)} | — | ≥30 | {'PASS' if enough else 'MISS'} |")
    failures = []

    def bar(name, off, on, threshold, passed):
        if passed is False:
            failures.append(name)
        verdict = "PASS" if passed else "MISS" if passed is False else "n/a"
        lines.append(f"| {name} | {off} | {on} | {threshold} | {verdict} |")

    def hits(i, arm, n):
        return bool(serial[i, arm, n]["target_ranks"])

    if eligible:
        rate = {arm: mean(hits(i, arm, n) for i in eligible for n in ROUNDS) for arm in ARMS}
        differences = [mean(hits(i, "on", n) - hits(i, "off", n) for n in ROUNDS) for i in eligible]
        lower, upper = paired_interval(differences)
        # Compare integer counts for the inclusive 30-point threshold.
        net = sum(hits(i, "on", n) - hits(i, "off", n) for i in eligible for n in ROUNDS)
        bar("Help", f'{rate["off"]:.1%}', f'{rate["on"]:.1%}; 95% CI [{lower:+.1%}, {upper:+.1%}]',
            "≥30 points and CI above 0", net * 10 >= 9 * len(eligible) and lower > 0)
    else:
        bar("Help", "—", "—", "≥30 points and CI above 0", None)

    harm = sum(sum(hits(i, "off", n) and not hits(i, "on", n) for n in ROUNDS) >= 2 for i in ids)
    bar("Harm", "—", str(harm), "0 queries", harm == 0)

    def seconds(cohort, arm):
        return [serial[i, arm, n]["seconds"] for i in cohort for n in ROUNDS]

    def p95(values):
        return sorted(values)[math.ceil(len(values) * 0.95) - 1]

    if cut:
        off, on = (p95(seconds(cut, arm)) for arm in ARMS)
        bar("Time, cut queries (p95)", f"{off:.4f} s", f"{on:.4f} s", f"<{recall_limit:g} s on", on < recall_limit)
    else:
        bar("Time, cut queries (p95)", "—", "—", f"<{recall_limit:g} s on", None)
    if other:
        off, on = (median(seconds(other, arm)) for arm in ARMS)
        bar("Time, other queries (median)", f"{off:.6f} s", f"{on:.6f} s",
            "<max(5%, 50 ms) difference", abs(on - off) < max(0.05 * off, 0.05))
    else:
        bar("Time, other queries (median)", "—", "—", "<max(5%, 50 ms) difference", None)

    trouble = Counter(r["arm"] for r in records["four"] if r["timeout"] or BUSY.intersection(r["reasons"]))
    bar("Four at once", str(trouble["off"]), str(trouble["on"]), "on ≤ off", trouble["on"] <= trouble["off"])

    if not enough or not other:
        missing = [reason for ok, reason in ((enough, "enough data"),
                                             (other, "other-query cohort")) if not ok]
        verdict = f"NOT READABLE ({', '.join(missing)}; setting stays opt-in)"
    elif failures:
        verdict = f"STAYS OPT-IN ({', '.join(failures)})"
    else:
        verdict = "READY"
    return "\n".join([*lines, "", prefix + verdict, ""])
