"""Read the five rollup-turn arms against the bars and their amendments."""

import argparse
import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from bench.instruments.rollup_turn_cell.run import ARMS, BASE, DEFAULTS, OFF, TABLES

CONTROLS = (*BASE, *OFF)
# Chosen after a dry run on a development machine and before any bench reading.
COMPACTION_ALLOWANCE_FLOOR_MS = 25.0
HOOK_MARGIN_NOTE_LIMIT_MS = 1
COMPACTION_MARGIN_NOTE_LIMIT_MS = 5


@dataclass
class Arm:
    meta: dict = field(default_factory=dict)
    rows: dict = field(default_factory=dict)
    limited: dict = field(default_factory=dict)
    idle: dict = field(default_factory=dict)
    error: str = ""

    def children(self, kind="regular"):
        return [row for row in self.meta.get("children", []) if row["kind"] == kind]


def read_rows(folder):
    return {table: [json.loads(line) for line in (folder / f"{table}.jsonl").read_text().splitlines()]
            for table in TABLES}


def load_arm(folder, name):
    arm = Arm()
    try:
        arm.meta = json.loads((folder / "meta.json").read_text())
        if arm.meta["arm"] != name or arm.meta["rollup_builds_per_turn"] != int(name == "on"):
            raise ValueError(f"{name} has unexpected arm or setting")
        arm.rows = read_rows(folder)
        if name == "on" and (folder / "timeout").is_dir():
            arm.limited = read_rows(folder / "timeout")
        if name == "on" and (folder / "idle").is_dir():
            arm.idle = read_rows(folder / "idle")
            cycle = arm.meta["cycles"] + 2
            expected_idle = [(cycle, turn) for turn in range(1, DEFAULTS["turns"] + 1)]
            if ([row["cycle"] for row in arm.children("idle")] != [cycle]
                    or [(row["cycle"], row["turn"]) for row in arm.idle["turns"]] != expected_idle
                    or arm.idle["compactions"]
                    or any(row["cycle"] != cycle for row in arm.idle["passes"])):
                raise ValueError("incomplete or unexpected idle cycle")
        if not (folder / "DONE").is_file():
            raise ValueError("missing DONE")
        numbers = range(1, arm.meta["cycles"] + 1)
        if [row["cycle"] for row in arm.children()] != list(numbers):
            raise ValueError("incomplete or out-of-order child sequence")
        for table, index, length in (("turns", "turn", arm.meta["turns"]),
                                     ("compactions", "index", arm.meta["turns"] // 10)):
            expected = [(cycle, i) for cycle in numbers for i in range(1, length + 1)]
            if [(row["cycle"], row[index]) for row in arm.rows[table]] != expected:
                raise ValueError(f"incomplete or out-of-order {table}")
    except Exception as exc:
        arm.error = str(exc) or type(exc).__name__
    return arm


def percentile(rows, key, fraction):
    values = sorted(row[key] for row in rows)
    return values[math.ceil(len(values) * fraction) - 1] if values else None


def overlaps_call(hold, call):
    return (hold["thread"] == call["thread"]
            and max(hold["start"], call["start"]) < min(hold["end"], call["end"]))


def longest(rows, lock):
    return max((row["hold_ms"] for row in rows if row["lock"] == lock), default=0.0)


def lock_check(arm, name):
    violations = 0
    write_max = 0.0
    for pane in (arm.rows, arm.limited, arm.idle):
        calls = {}
        for build in pane.get("builds", []):
            calls.setdefault(build["cycle"], []).extend(build["calls"])
        holds = pane.get("holds", [])
        violations += sum(any(overlaps_call(hold, call) for call in calls.get(hold["cycle"], []))
                          for hold in holds)
        write_max = max(write_max, longest(holds, "write"))
    recorded = {row["lock"] for row in arm.rows["holds"]}
    missing = sorted({"write", "dag"} - recorded)
    return violations, write_max, bool(violations or (name == "on" and write_max >= 250)), missing


def coverage(arm, name):
    started = [row for row in arm.rows.get("builds", []) if row["record"] is not None or row["calls"]]
    if name != "on":
        from_turn = sum(row["origin"] == "turn" for row in started)
        return from_turn == 0, f"{from_turn} started by turn end"
    builds = Counter(row["cycle"] for row in started)
    turns = Counter(row["cycle"] for row in arm.rows["turns"])
    turn_overlap = Counter(row["cycle"] for row in arm.rows["turns"] if row["build_in_flight"])
    compaction_overlap = Counter(row["cycle"] for row in arm.rows["compactions"] if row["build_in_flight"])
    cycles = [child["cycle"] for child in arm.children()]
    valid = bool(cycles) and all(
        builds[c] >= 20 and turns[c] and turn_overlap[c] * 2 >= turns[c] and compaction_overlap[c] >= 1
        for c in cycles
    )
    detail = ", ".join(f"{c}: {builds[c]} builds, {turn_overlap[c]}/{turns[c]} turns, "
                       f"{compaction_overlap[c]} compactions overlapping" for c in cycles)
    return valid, f"overlap by cycle [{detail}]"


def clean(arm):
    children = arm.meta.get("children", [])
    valid = (not arm.error and len(arm.children()) == DEFAULTS["cycles"]
             and all(row["load_1m"] <= 2.0
                     and not row["traceback"] and row["returncode"] == 0 for row in children))
    loads = ", ".join(f"{row['load_1m']:.2f}" for row in children)
    return valid, (f"{len(arm.children())} regular cycles, start loads [{loads}], "
                   f"{sum(row['traceback'] for row in children)} tracebacks"
                   + (f", {arm.error}" if arm.error else ""))


def noise(values, names, floor=0.0):
    first, second = (values[name] for name in names)
    return max(abs(first - second), floor)


def compaction_allowance(compaction):
    return max(noise(compaction, BASE), noise(compaction, OFF), COMPACTION_ALLOWANCE_FLOOR_MS)


def margin_detail(margin, limit_ms):
    note = f" (within {limit_ms} ms of its bar)" if abs(margin) < limit_ms else ""
    return f"margin {margin:+.3f} ms{note}"


def latency_gates(hook, compaction, work):
    if all(hook[name] is not None for name in CONTROLS):
        base = max(hook[name] for name in BASE)
        off = max(hook[name] for name in OFF)
        spread = max(noise(hook, BASE, 1.0), noise(hook, OFF, 1.0))
        detail = (
            f"off {off:.3f} <= base {base:.3f} + noise {spread:.3f} ms, "
            f"{margin_detail(base + spread - off, HOOK_MARGIN_NOTE_LIMIT_MS)}"
        )
        yield "G1", off <= base + spread, detail, CONTROLS
    else:
        yield "G1", None, "missing hook times, margin n/a", CONTROLS

    if all(hook[name] is not None for name in (*OFF, "on")):
        delta = hook["on"] - max(hook[name] for name in OFF)
        spread = noise(hook, OFF)
        yield "G2", delta <= spread + 10, f"on minus off {delta:.3f} <= noise {spread:.3f} + 10 ms", (*OFF, "on")
    else:
        yield "G2", None, "missing hook times", (*OFF, "on")

    if all(compaction[name] is not None for name in ARMS):
        off = max(compaction[name] for name in OFF)
        on = compaction["on"]
        delta = on - off
        allowance = compaction_allowance(compaction)
        detail = (
            f"on p95 {on:.3f} ms, larger off p95 {off:.3f} ms, on minus off {delta:+.3f} ms, "
            f"allowance {allowance:.3f} ms, {margin_detail(allowance - delta, COMPACTION_MARGIN_NOTE_LIMIT_MS)}"
        )
        if delta < -allowance:
            comparison = " | ".join(f"{name}: {work[name]}" for name in ("on", *OFF))
            detail += (
                "; on is faster than the larger off by more than the allowance (reported, not failed); "
                f"compare compaction work: {comparison}"
            )
        yield "G3", delta <= allowance, detail, (*OFF, "on")
    else:
        yield "G3", None, "missing compaction times, margin n/a", (*OFF, "on")


def off_compaction_gate(compaction):
    if any(compaction[name] is None for name in CONTROLS):
        return None, "missing control compaction times, margin n/a"
    base = max(compaction[name] for name in BASE)
    off = max(compaction[name] for name in OFF)
    delta = off - base
    allowance = compaction_allowance(compaction)
    return delta <= allowance, (
        f"larger off p95 {off:.3f} ms, larger base p95 {base:.3f} ms, off minus base {delta:+.3f} ms, "
        f"allowance {allowance:.3f} ms, {margin_detail(allowance - delta, COMPACTION_MARGIN_NOTE_LIMIT_MS)}"
    )


def fmt(value):
    return "n/a" if value is None else f"{value:.3f}"


def compaction_work(rows):
    totals = {}
    for key in ("model_calls", "nodes_published"):
        counts = [row.get(key) for row in rows]
        totals[key] = sum(counts) if all(isinstance(count, int) for count in counts) else "n/a"
    return (f"{len(rows)} compactions, {totals['model_calls']} model calls, "
            f"{totals['nodes_published']} nodes published")


def diagnostics(name, arm, expected_commit):
    rows = arm.rows.get("turns", [])
    holds = arm.rows.get("holds", [])
    records = [row["record"] for row in arm.rows.get("builds", []) if row["record"] is not None]
    requests = sum(row["requests"] for row in records)
    tokens_in = sum(row["input_tokens_est"] for row in records)
    tokens_out = sum(row["output_tokens_est"] for row in records)
    hook = "/".join(fmt(percentile(rows, "hook_ms", p)) for p in (0.50, 0.95, 0.99))
    compress = fmt(percentile(arm.rows.get("compactions", []), "compress_ms", 0.95))
    turn_overlap = sum(row["build_in_flight"] for row in rows)
    compaction_overlap = sum(row["build_in_flight"] for row in arm.rows["compactions"])
    return (f"{name} commit {arm.meta.get('git_commit') or 'unknown'} "
            f"(expected {expected_commit}), hook p50/p95/p99 {hook} ms, compaction p95 {compress} ms, "
            f"longest write/DAG hold {longest(holds, 'write'):.3f}/{longest(holds, 'dag'):.3f} ms, "
            f"build records {len(records)}, requests {requests}, estimated tokens in/out {tokens_in}/{tokens_out}, "
            f"build in flight at start of {turn_overlap} turns and {compaction_overlap} compactions")


def reading_order(arms):
    starts = sorted((child["started_ns"], child["cycle"], name)
                    for name, arm in arms.items() for child in arm.children())
    return [cycle for _, cycle, _ in starts] == [n for n in range(1, 5) for _ in ARMS]


def timeout_probe(arm, emit):
    calls = [call for build in arm.limited.get("builds", []) for call in build["calls"]]
    cut = sum(call["timed_out"] and 0 <= call["timeout_s"] < arm.meta["sleep"] for call in calls)
    holds = arm.limited.get("holds", [])
    emit(f"on timeout cycle — capped calls {cut}/{len(calls)}, "
         f"longest write/DAG hold {longest(holds, 'write'):.3f}/{longest(holds, 'dag'):.3f} ms")
    return len(arm.children("timeout")) == 1 and cut > 0


def lookback_gates(arm):
    shortfalls = []
    for child in arm.children():
        cycle = child["cycle"]
        expected = child.get("expected_day_rows")
        total = child.get("final_day_rows")
        covered = child.get("final_fixture_day_rows")
        if any(type(count) is not int for count in (expected, total, covered)) or expected <= 0:
            shortfalls.append(f"cycle {cycle}: missing or invalid day-row counts")
        elif min(total, covered) < expected:
            shortfalls.append(f"cycle {cycle}: {covered}/{expected} fixture days have rows ({total} day rows total)")
    regular = [row for row in arm.rows.get("passes", []) if row["discovery_finished"] is False]
    missing = sorted(set(range(1, arm.meta["cycles"] + 1)) - {row["cycle"] for row in regular})
    if shortfalls:
        yield "G7", None, "; ".join(shortfalls)
    elif not regular or missing:
        yield "G7", None, f"no pre-discovery passes in regular cycles {missing}"
    else:
        p95 = percentile(regular, "own_ms", 0.95)
        yield "G7", p95 < 100, f"{len(regular)} pre-discovery passes, own time p95 {p95:.3f} ms (bar < 100 ms)"

    idle = [row for row in arm.idle.get("passes", []) if row["discovery_finished"] is True]
    reads = sum(row["frontier_reads"] for row in idle)
    builds = sum(row["builds_started"] for row in idle)
    p95 = percentile(idle, "wall_ms", 0.95)
    passed = None if len(idle) < 20 or builds else p95 < 20 and reads == 0
    yield "G8", passed, (
        f"idle cycle: {len(idle)} post-discovery passes (need 20), wall time p95 {fmt(p95)} ms (bar < 20 ms), "
        f"{reads} frontier reads, {builds} builds started"
    )


def tree_errors(arms, base_commit, candidate_commit):
    resolved = {True: set(), False: set()}
    harness_hashes = set()
    for name, arm in arms.items():
        base = name in BASE
        expected = base_commit if base else candidate_commit
        commit = arm.meta.get("git_commit")
        if arm.meta.get("git_checkout") is not True:
            yield f"{name} tree is not a git checkout"
        elif not commit or not commit.startswith(expected):
            yield f"{name} tree commit does not match the arm pin"
        else:
            resolved[base].add(commit)
        if arm.meta.get("git_checkout") is True and arm.meta.get("git_clean") is not True:
            yield f"{name} tree has local changes or its clean status is unknown"
        for child in arm.meta["children"]:
            harness_hash = child.get("harness_sha256")
            if isinstance(harness_hash, str) and re.fullmatch(r"[a-f0-9]{64}", harness_hash):
                harness_hashes.add(harness_hash)
            else:
                yield f"{name} {child['kind']} cycle {child['cycle']} harness hash is missing or invalid"
    if base_commit == candidate_commit or resolved[True] & resolved[False]:
        yield "base and candidate commits must differ"
    if any(len(commits) > 1 for commits in resolved.values()):
        yield "arms for the same pin recorded different commits"
    if len(harness_hashes) > 1:
        yield "harness hashes differ between children"


def fixture_errors(arms):
    expected = dict(pending_events=0, stale_days=30, other_rows=0)
    for name, arm in arms.items():
        if arm.meta["nodes"] != DEFAULTS["nodes"]:
            continue
        for child in arm.meta["children"]:
            if child.get("fixture") != expected:
                yield f"{name} {child['kind']} cycle {child['cycle']} fixture counts {child.get('fixture')} (expected {expected})"
            expected_days = child.get("expected_day_rows")
            if type(expected_days) is not int or expected_days != 60:
                yield f"{name} {child['kind']} cycle {child['cycle']} expected_day_rows {expected_days!r} (expected 60)"


def report_gates(arms, base_commit, candidate_commit, emit):
    def gate(name, status, detail):
        emit(f"{name} {status} — {detail}")
        return status

    work = {name: compaction_work(arm.rows["compactions"]) for name, arm in arms.items()}
    for name, arm in arms.items():
        emit(diagnostics(name, arm, base_commit if name in BASE else candidate_commit))
        emit(f"{name} compaction work — {work[name]}")
    timeout_ok = timeout_probe(arms["on"], emit)
    exercised = {name: coverage(arm, name) for name, arm in arms.items()}
    clean_run = {name: clean(arm) for name, arm in arms.items()}
    valid_arm = {name: exercised[name][0] and clean_run[name][0] for name in arms}

    hook = {name: percentile(arm.rows.get("turns", []), "hook_ms", 0.95) for name, arm in arms.items()}
    compaction = {name: percentile(arm.rows.get("compactions", []), "compress_ms", 0.95)
                  for name, arm in arms.items()}

    valid_fail = False
    gates = []
    for name, passed, detail, involved in latency_gates(hook, compaction, work):
        gates.append(gate(name, "VOID" if passed is None else "PASS" if passed else "FAIL", detail))
        valid_fail |= passed is False and all(valid_arm[arm] for arm in involved)

    checks = {name: lock_check(arm, name) for name, arm in arms.items()}
    missing = [f"{name} missing {' and '.join(locks)} holds"
               for name, (_, _, _, locks) in checks.items() if locks]
    failed = [name for name, (_, _, fail, _) in checks.items() if fail]
    detail = "; ".join(f"{name} {count} overlaps, max write {maximum:.3f} ms"
                       for name, (count, maximum, _, _) in checks.items())
    if missing:
        gates.append(gate("G4", "VOID", "; ".join([*missing, detail])))
    else:
        gates.append(gate("G4", "FAIL" if failed else "PASS", detail))
        valid_fail |= any(valid_arm[name] for name in failed)

    for name, checks in (("G5", exercised), ("G6", clean_run)):
        gates.append(gate(name, "PASS" if all(ok for ok, _ in checks.values()) else "VOID",
                          "; ".join(f"{arm} {detail}" for arm, (_, detail) in checks.items())))
    on = arms["on"]
    if on.meta.get("lookback") is False:
        for name in ("G7", "G8"):
            gate(name, "not measured", "candidate has no look-back code")
    elif on.meta.get("lookback") is True:
        for name, passed, detail in lookback_gates(on):
            gates.append(gate(name, "VOID" if passed is None else "PASS" if passed else "FAIL", detail))
            valid_fail |= passed is False and valid_arm["on"]
    else:
        for name in ("G7", "G8"):
            gates.append(gate(name, "VOID", "candidate look-back capability is unknown"))

    passed, detail = off_compaction_gate(compaction)
    gates.append(gate("G9", "VOID" if passed is None else "PASS" if passed else "FAIL", detail))
    valid_fail |= passed is False and all(valid_arm[arm] for arm in CONTROLS)

    rehearsal = any(any(arm.meta[key] != value for key, value in DEFAULTS.items())
                    for arm in arms.values())
    four_per_arm = all(len(arm.children()) == DEFAULTS["cycles"] for arm in arms.values())
    out_of_order = four_per_arm and not reading_order(arms)
    reasons = [*tree_errors(arms, base_commit, candidate_commit), *fixture_errors(arms)]
    if rehearsal:
        reasons.append("rehearsal, not a reading")
    if out_of_order:
        reasons.append("regular cycles were not interleaved by round")
    if not timeout_ok and not valid_fail:
        reasons.append("on timeout cycle did not exercise a capped call")
    if reasons:
        outcome = "VOID — " + "; ".join(reasons)
        code = 3
    elif valid_fail:
        outcome, code = "FAIL", 1
    elif all(status == "PASS" for status in gates):
        outcome, code = "PASS", 0
    else:
        outcome, code = "VOID", 3
    emit(f"Outcome: {outcome}")
    return code


def report(arms, base_commit, candidate_commit):
    print(f"Base commit {base_commit}, candidate commit {candidate_commit}")
    lines = []
    try:
        errors = [f"{name}: {arm.error}" for name, arm in arms.items() if arm.error]
        if errors:
            print("Outcome: VOID — could not parse arm: " + "; ".join(errors))
            return 3
        code = report_gates(arms, base_commit, candidate_commit, lines.append)
    except Exception as exc:
        print(f"Outcome: VOID — could not parse arm metadata or rows: {exc}")
        return 3
    print("\n".join(lines))
    return code


def commit_prefix(value):
    if not re.fullmatch(r"[a-fA-F0-9]{9,64}", value):
        raise argparse.ArgumentTypeError("expected a commit hash or a prefix of at least 9 hexadecimal characters")
    return value.lower()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-commit", required=True, type=commit_prefix)
    parser.add_argument("--candidate-commit", required=True, type=commit_prefix)
    for name in ARMS:
        parser.add_argument(name, type=Path)
    args = vars(parser.parse_args(argv))
    return report({name: load_arm(args[name], name) for name in ARMS}, args["base_commit"], args["candidate_commit"])


if __name__ == "__main__":
    raise SystemExit(main())
