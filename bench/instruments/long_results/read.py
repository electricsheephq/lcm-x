"""Public-only reading of the fixed rule."""

from collections import Counter
from hashlib import sha256
from math import comb, sqrt

from bench.instruments.exact_rerun_rehearsal.read import keyed_hash, load_public, number
from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError

RULE_HASH = "d9a808c9cddd168698e417f6a79077157d93cae7e6323abbfeb4ae5512574c96"
EXCERPTS = ("A", "E", "L", "450+450", "800+3200", "12000 head")
JUDGMENTS = ("says it", "says it wrongly", "does not say it")
MARKS = (*JUDGMENTS, "absent", "pending")
FACT_MARKS = ("fact", "no fact", "unknown")
HELD = {"says it"}
FINDINGS = {
    "rule": keyed_hash, "seconds": number,
    "cases": [{"id": int, "answer": FACT_MARKS, "repeated?": bool, "S?": MARKS, "B?": MARKS,
               "S_code_match?": bool, "B_code_match?": bool, "S_pending?": bool,
               "excerpt?": {arm: bool for arm in EXCERPTS},
               "token_estimates?": {arm: int for arm in ("A", "E", "L")}}],
}


def rule_hash(path):
    digest = sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if digest != RULE_HASH:
        raise RehearsalError("rule hash mismatch")
    return digest


def wilson(held, total):
    proportion = held / total
    z = 1.959963984540054
    baseline = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / baseline
    half = z * sqrt((proportion * (1 - proportion) + z * z / (4 * total)) / total) / baseline
    return max(0, center - half), min(1, center + half)


def share(held, total):
    if not total:
        return "0/0 (n/a)"
    lower, upper = wilson(held, total)
    return f"{held}/{total} ({held / total:.1%}, {lower:.1%}–{upper:.1%})"


def paired_p(wins, losses):
    n = wins + losses
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n)


def survives(row):
    return row["S"] in HELD or row["B"] in HELD


def pending(row):
    return "pending" in (row["S"], row["B"]) or row.get("S_pending", False)


def render(data, ids):
    cases = data["cases"]
    if ([row["id"] for row in cases] != ids[:len(cases)]
            or data["rule"] != RULE_HASH
            or any("repeated" in row and row["answer"] != "unknown" for row in cases)
            or any((row["answer"] == "fact") != (
                {"S", "B", "S_code_match", "B_code_match", "excerpt", "token_estimates"} <= row.keys())
                   for row in cases)):
        raise RehearsalError("findings do not match the draw or rule")
    facts = [row for row in cases if row["answer"] == "fact"]
    n, answered = len(facts), len(cases)
    counts = Counter(row["answer"] for row in cases)
    covered = [row for row in facts if row["S"] != "absent"]
    uncovered = [row for row in facts if row["S"] == "absent"]
    retained = sum(map(survives, covered))
    lines = [f"Rule SHA-256 {RULE_HASH}", f"Marking time {data['seconds']:.1f} s", "",
             "| Reading | Count / total (share, 95% Wilson) |",
             "|---|---|"]
    shares = {"Marked": (answered, len(ids)), "Decisive fact": (n, answered),
              "No fact": (counts["no fact"], answered), "Cannot say": (counts["unknown"], answered),
              "Cannot say (passage repeated)": (sum(row.get("repeated", False) for row in cases), answered),
              "No summary yet": (len(uncovered), n),
              "S (summary exists)": (sum(row["S"] in HELD for row in covered), len(covered)),
              "B": (sum(row["B"] in HELD for row in covered), len(covered)), "S or B": (retained, len(covered)),
              "B (no summary yet)": (sum(map(survives, uncovered)), len(uncovered))}
    for arm, rows in (("S", covered), ("B", facts)):
        for matched, label in ((True, "code find confirmed"), (False, "person found")):
            shares[f"{arm} ({label})"] = (
                sum(row[arm] in HELD and row[f"{arm}_code_match"] is matched for row in rows), len(rows),
            )
    shares.update({arm: (sum(row["excerpt"][arm] for row in facts), n) for arm in EXCERPTS})
    lines.extend(f"| {label} | {share(*values)} |" for label, values in shares.items())
    readable = len(covered) >= 40 and not any(map(pending, facts))
    lower, upper = wilson(retained, len(covered)) if covered else (0, 1)
    survival = "SURVIVES" if lower >= .65 else "OFTEN LOST" if upper <= .75 else "OPEN"
    lines += ["", "| Comparison | Wins | Losses | Gain | Exact p | Gains outside S/B | Open gains | Estimated tokens added (mean) |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    verdicts, proposals = [], []
    for arm in ("E", "L"):
        gains = [row for row in facts if row["excerpt"][arm] and not row["excerpt"]["A"]]
        losses = sum(row["excerpt"]["A"] and not row["excerpt"][arm] for row in facts)
        wins = len(gains)
        p = paired_p(wins, losses)
        delta = (wins - losses) / n if n else 0
        cost = sum(row["token_estimates"][arm] - row["token_estimates"]["A"] for row in facts) / n if n else 0
        unsupported = [row for row in gains if not survives(row)]
        open_gains = sum(map(pending, unsupported))
        lines.append(f"| {arm} vs A | {wins} | {losses} | {delta:+.1%} | {p:.4g} | "
                     f"{len(unsupported) - open_gains} | {open_gains} | {cost:+.1f} |")
        better = 10 * (wins - losses) >= n and p < .025
        verdicts.append(f"{arm} vs A — " + (("BETTER" if better else "NOT SHOWN") if readable else "NOT READABLE"))
        if readable and survival == "OFTEN LOST" and better:
            proposals.append(f"Propose {arm} for summary input ({cost:+.1f} estimated mean excerpt tokens vs A).")
    return "\n".join([*lines, "", f"S or B — {survival if readable else 'NOT READABLE'}",
                      *verdicts, *proposals, ""])


def read_report(directory, ids):
    return render(load_public(directory / "findings.json", FINDINGS), ids)
