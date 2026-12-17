"""Public-only reading of the fixed rule."""

from collections import Counter
from hashlib import sha256
from math import comb, sqrt

from bench.instruments.exact_rerun_rehearsal.read import keyed_hash, load_public, number
from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError

RULE_HASH = "c7a14a6763b7f6e077562e6fd98f5989fb167b5e10856f97403d162bb63f94d3"
EXCERPTS = ("A", "E", "L", "450+450", "800+3200", "12000 head")
MARKS = ("literal", "says it", "says it wrongly", "does not say it", "absent", "prior", "pending")
FACT_MARKS = ("fact", "no fact", "unknown")
HELD = {"literal", "says it"}
FINDINGS = {
    "rule": keyed_hash, "seconds": number,
    "cases": [{"id": int, "answer": FACT_MARKS, "S?": MARKS, "B?": MARKS,
               "excerpt?": {arm: bool for arm in EXCERPTS},
               "tokens?": {arm: int for arm in ("A", "E", "L")}}],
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


def render(data, ids):
    cases = data["cases"]
    if ([row["id"] for row in cases] != ids[:len(cases)]
            or data["rule"] != RULE_HASH
            or any((row["answer"] == "fact") != ({"S", "B", "excerpt", "tokens"} <= row.keys())
                   for row in cases)):
        raise RehearsalError("findings do not match the draw or rule")
    facts = [row for row in cases if row["answer"] == "fact"]
    n, answered = len(facts), len(cases)
    counts = Counter(row["answer"] for row in cases)
    covered = [row for row in facts if row["S"] != "absent"]
    uncovered = [row for row in facts if row["S"] == "absent"]
    retained = sum(map(survives, facts))
    lines = [f"Rule SHA-256 {RULE_HASH}", f"Marking time {data['seconds']:.1f} s", "",
             "| Reading | Count / total (share, 95% Wilson) |",
             "|---|---|"]
    shares = {"Marked": (answered, len(ids)), "Decisive fact": (n, answered),
              "No fact": (counts["no fact"], answered), "Cannot say": (counts["unknown"], answered),
              "No summary yet": (len(uncovered), n),
              "S (summary exists)": (sum(row["S"] in HELD for row in covered), len(covered)),
              "B": (sum(row["B"] in HELD for row in facts), n), "S or B": (retained, n),
              "S or B (summary exists)": (sum(map(survives, covered)), len(covered)),
              "B (no summary yet)": (sum(map(survives, uncovered)), len(uncovered))}
    shares.update({arm: (sum(row["excerpt"][arm] for row in facts), n) for arm in EXCERPTS})
    lines.extend(f"| {label} | {share(*values)} |" for label, values in shares.items())
    readable = n >= 40 and all("pending" not in (row["S"], row["B"]) for row in facts)
    lower, upper = wilson(retained, n) if n else (0, 1)
    survival = "SURVIVES" if lower >= .65 else "OFTEN LOST" if upper <= .75 else "OPEN"
    lines += ["", "| Comparison | Wins | Losses | Gain | Exact p | Gains outside S/B | Mean added tokens |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    verdicts, proposals = [], []
    for arm in ("E", "L"):
        gains = [row for row in facts if row["excerpt"][arm] and not row["excerpt"]["A"]]
        losses = sum(row["excerpt"]["A"] and not row["excerpt"][arm] for row in facts)
        wins = len(gains)
        p = paired_p(wins, losses)
        delta = (wins - losses) / n if n else 0
        cost = sum(row["tokens"][arm] - row["tokens"]["A"] for row in facts) / n if n else 0
        lines.append(f"| {arm} vs A | {wins} | {losses} | {delta:+.1%} | {p:.4g} | "
                     f"{sum(not survives(row) for row in gains)} | {cost:+.1f} |")
        better = 10 * (wins - losses) >= n and p < .025
        verdicts.append(f"{arm} vs A — " + (("BETTER" if better else "NOT SHOWN") if readable else "NOT READABLE"))
        if readable and survival == "OFTEN LOST" and better:
            proposals.append(f"Propose {arm} for summary input ({cost:+.1f} mean excerpt tokens vs A).")
    return "\n".join([*lines, "", f"S or B — {survival if readable else 'NOT READABLE'}",
                      *verdicts, *proposals, ""])


def read_report(directory, ids):
    return render(load_public(directory / "findings.json", FINDINGS), ids)
