"""Read the pre-registered bars from content-free replay records."""

import math
from hashlib import sha256
from pathlib import Path

from bench.instruments.exact_rerun_rehearsal.read import keyed_hash, load_public as rehearsal_load_public, number, validate
from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError

from .rules import JUDGED, PROMPT, RULES

RULE_HASH = "be87a2a473924b0fcb55d5f5a54447ab02ad9e9909df82108fad77fd6c91b550"
ARMS = (*RULES, *PROMPT)
STATES = ("done", "unknown", "empty", "boundary")
MARKS = ("useful", "noise")
SAMPLE = 200
PRIVATE_VIEW = "private-view.txt"
EXCLUSIONS = ("boundary", "empty", "marked", "case successor", "case copy", "head copy", "imported turn",
              "stored outside")
CASE_EXCLUSIONS = ("LCM tool", "helper or side", "hidden copy", "unmatched tool", "stored outside")
SOURCE = {"sha256": keyed_hash, "marks_sha256": keyed_hash, "excluded": dict.fromkeys(EXCLUSIONS, int),
          "mark_counts": [int], "stored_outside": int}
INDEX = [{"turn": int, "answer": lambda value: value is None or type(value) is int,
          "boundary": lambda value: value is None or type(value) is int,
          "at": lambda value: value is None or number(value),
          "case_exclusion": lambda value: value is None or value in CASE_EXCLUSIONS}]
TOPIC = {"kind": ("word", "quoted", "identifier", "pair"), "count": int,
         "newest": number, "date_kind": ("event time", "saved")}
READING = {"state": STATES, "ms": number, "hit": bool, "topics": [TOPIC]}
ROWS = [{"turn": int, "arms": dict.fromkeys(ARMS, READING)}]
SHEET_HEADER = "turn\trule\tmark"


def load_public(path, schema, *, lines=False):
    if path.name == PRIVATE_VIEW or path.resolve().name == PRIVATE_VIEW:
        raise RehearsalError("private view is not a public output")
    return rehearsal_load_public(path, schema, lines=lines)


def rule_hash():
    digest = sha256(Path(__file__).with_name("RULE.md").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if digest != RULE_HASH:
        raise RehearsalError("rule hash mismatch")
    return digest


def public_rows(out):
    index = load_public(out / "turns.json", INDEX)
    rows = load_public(out / "readings.jsonl", ROWS, lines=True)
    ids = [row["turn"] for row in index]
    if len(set(ids)) != len(ids) or ids != [row["turn"] for row in rows]:
        raise RehearsalError("missing, duplicate or unexpected turns")
    return index, {row["turn"]: row["arms"] for row in rows}


def unjudgeable(item, rows):
    if item["boundary"] is None:
        return "boundary"
    return "empty" if rows[item["turn"]]["strict"]["state"] == "empty" else None


def speaking_turns(index, rows):
    speaking = {}
    for row in index:
        turn = row["turn"]
        if row["answer"] is None and not unjudgeable(row, rows):
            rules = tuple(name for name in JUDGED if rows[turn][name]["state"] == "done" and rows[turn][name]["topics"])
            if rules:
                speaking[turn] = rules
    return speaking


def load_marks(path, spoken):
    marks = {}
    expected = {(turn, rule) for turn, rules in spoken.items() for rule in rules}
    with path.open(encoding="utf-8") as file:
        if file.readline().rstrip("\r\n") != SHEET_HEADER:
            raise RehearsalError("invalid sheet header")
        for line in file:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) != 3 or not parts[0].isascii() or not parts[0].isdecimal() or len(parts[0]) > 19:
                raise RehearsalError("invalid sheet row")
            turn, rule, mark = int(parts[0]), parts[1], parts[2]
            validate(mark, (*MARKS, ""), "sheet")
            key = turn, rule
            if key in marks or key not in expected:
                raise RehearsalError("duplicate or unexpected sheet turn and rule")
            marks[key] = mark
    if marks.keys() != expected or not all(marks.values()):
        return None
    return marks


def score(name, cases, ordinary, speaking, rows, marks, timed):
    speaks = [turn for turn, rules in speaking.items() if name in rules]
    hit = sum(rows[turn][name]["hit"] for turn in cases)
    useful = sum(marks[turn, name] == "useful" for turn in speaks) if marks is not None else 0
    elapsed = sorted(max(100, rows[turn][name]["ms"]) if rows[turn][name]["state"] == "unknown"
                     else rows[turn][name]["ms"] for turn in timed)
    fast = sum(ms < 100 for ms in elapsed)
    p95 = elapsed[math.ceil(0.95 * len(elapsed)) - 1] if elapsed else 0
    uncertain = sum(rows[turn][name]["state"] == "unknown" for turn in ordinary)
    silence = (f"{len(speaks)} spoke + {uncertain} time limit / {len(ordinary)}" if uncertain
               else f"{len(speaks)}/{len(ordinary)}")
    return [
        ("1", f"{hit}/{len(cases)}", hit * 5 >= len(cases) * 4 if len(cases) >= 15 else None),
        ("2", silence, (len(speaks) + uncertain) * 10 <= len(ordinary) if len(ordinary) == SAMPLE else None),
        ("3", f"{useful}/{len(speaks)}" if marks is not None else "marks missing",
         useful * 2 >= len(speaks) if marks is not None and len(speaks) >= 5 else None),
        ("4", f"{fast}/{len(elapsed)}; p95 {p95:.3f} ms",
         fast * 20 >= len(elapsed) * 19 if elapsed else None),
    ]


def verdict(bars):
    if any(passed is None for _, _, passed in bars):
        return "NOT READABLE"
    missed = ", ".join(bar for bar, _, passed in bars if passed is False)
    return f"MISSED ({missed})" if missed else "PASS"


def render(index, rows, marks=None, *, excluded=None, mark_counts=(), stored_outside=None):
    excluded = dict.fromkeys(EXCLUSIONS, 0) | (excluded or {})
    omitted_cases = dict.fromkeys(CASE_EXCLUSIONS, 0)
    cases, ordinary, timed = [], [], []
    for item in index:
        if reason := unjudgeable(item, rows):
            excluded[reason] += 1
            continue
        turn = item["turn"]
        timed.append(turn)
        if item["answer"] is None:
            ordinary.append(turn)
        elif reason := item.get("case_exclusion"):
            omitted_cases[reason] += 1
        else:
            cases.append(turn)
    speaking = speaking_turns(index, rows)
    strict, wide = (score(name, cases, ordinary, speaking, rows, marks, timed) for name in JUDGED)
    over_limit = {
        name: sum(rows[turn][name]["state"] == "unknown" for turn in timed) * 50 > len(timed)
        for name in JUDGED
    }
    statuses = {True: "PASS", False: "MISSED", None: "NOT READABLE"}
    lines = ["| Bar | Strict | Result | Wide | Result |", "|---|---:|---|---:|---|"]
    for (bar, left, lp), (_, right, rp) in zip(strict, wide):
        lines.append(f"| {bar} | {left} | {statuses[lp]} | {right} | {statuses[rp]} |")
    results = {name: "NOT READABLE" if over_limit[name] else verdict(bars)
               for name, bars in zip(JUDGED, (strict, wide))}
    lines += ["", "| Rule | Verdict |", "|---|---|"]
    lines.extend(f"| {name} | {result}{' (time limit exceeds 2%)' if over_limit[name] else ''} |"
                 for name, result in results.items())
    lines += ["", "Left out of the draw or all bars: " + ", ".join(f"{key}: {value}" for key, value in excluded.items()),
              "Cases left out of bar 1: " + ", ".join(f"{key}: {value}" for key, value in omitted_cases.items())]
    if stored_outside is not None:
        lines.append(f"Rows of the store that hold only a stub: {stored_outside}")
    if mark_counts:
        lines.append("Marked prefixes by list position: " +
                     ", ".join(f"{i}: {count}" for i, count in enumerate(mark_counts, 1)))
    lines += ["", "| Reading | Cases hit | Ordinary spoke | Done | Empty | Time limit | Boundary unknown |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        counts = {state: sum(rows[turn][arm]["state"] == state for turn in timed) for state in STATES}
        hits = sum(rows[turn][arm]["hit"] for turn in cases)
        spoke = sum(bool(rows[turn][arm]["topics"]) for turn in ordinary)
        lines.append(f"| {arm} | {hits}/{len(cases)} | {spoke}/{len(ordinary)} | {counts['done']} | "
                     f"{counts['empty']} | {counts['unknown']} | {counts['boundary']} |")
    winner = next((name for name, result in results.items() if result == "PASS"), None)
    overall = f"PASS ({winner})" if winner else "NOT READABLE"
    if winner is None and "NOT READABLE" not in results.values():
        missed = ", ".join(f"{name} {result.removeprefix('MISSED ')}" for name, result in results.items())
        overall = f"MISSED ({missed})"
    return "\n".join([*lines, "", overall, ""])
