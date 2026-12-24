#!/usr/bin/env python3
"""Score paired outputs using the #1340 section 10 verdict order."""

import argparse
import json
from pathlib import Path

from grid import CELLS

REFUSED = {"D3", "D7"}
DECLARATIONS = ("expect", "expect_stamp", "expect_stamp_outcome", "compacts", "warm")
OPTIONAL_DECLARATIONS = ("expect_probes", "expect_retryable")


def load(path):
    with path.open(encoding="utf-8") as source:
        cells = [json.loads(line) for line in source]
    if tuple(cell["cell"] for cell in cells) != CELLS:
        raise ValueError(f"{path} must contain {CELLS[0]}–{CELLS[-1]} in order")
    return {cell["cell"]: cell["operations"] for cell in cells}


def refusal_checks(operation):
    if operation["opened"] or not operation["refusal"] or operation["host_entries"] or operation["lock_calls"]:
        yield "refusal must precede registration and held locks"
    expected_probes = operation.get("expect_probes", int(operation["expect"] == "D7" and not operation["warm"]))
    if operation["probe_connects"] != expected_probes or operation["bound_locks"]:
        yield "unexpected ownership probe or locks on the refused binding"
    if operation.get("expect_retryable") and not operation["retryable"]:
        yield "refusal must be retryable"
    keep_tail = operation.get("expect_pending", False)
    if operation["prior_open"] != keep_tail or operation["pending_tails"] != int(keep_tail):
        yield "old store should stay open only for its pending tail"
    if keep_tail:
        if (not operation["drained"] or operation["protected_tail_rows"] != 1 or operation["rows_stored"] != 1
                or operation["digest_without_tail"] != operation["digest_before"]):
            yield "the old owner's tail did not drain once or the refused caller changed content"
    elif operation["digest_before"] != operation["digest_after"]:
        yield "refused caller changed store content"
    if operation["stamp_before"] != operation["stamp_after"]:
        yield "refused caller changed the stamp"


def roundtrip_checks(roundtrip):
    before, replayed, after = (roundtrip[key] for key in ("before", "replayed", "after"))
    if replayed != before:
        yield "main changed logical history when replaying the candidate's existing session"
    identities = after["identities"]
    if (after["stamp"] != before["stamp"] or after["rows"] != before["rows"] + 16
            or identities[:before["rows"]] != before["identities"] or len(set(identities)) != len(identities)):
        yield "main did not preserve the stamp and append exactly the new messages"


def score(base, candidate):
    failures, inconclusive = [], []
    for cell in CELLS:
        base_ops, candidate_ops = base[cell], candidate[cell]
        if not base_ops or [op["name"] for op in base_ops] != [op["name"] for op in candidate_ops]:
            failures.append(f"{cell}: operation lists differ or are empty")
            continue
        for control, observed in zip(base_ops, candidate_ops):
            prefix = f"{cell}/{observed['name']}"
            if (any(control[field] != observed[field] for field in DECLARATIONS)
                    or any(control.get(field) != observed.get(field) for field in OPTIONAL_DECLARATIONS)):
                failures.append(f"{prefix}: declarations differ")
                continue
            expected = observed["expect"]
            if observed["row"] != expected:
                failures.append(f"{prefix}: decision {observed['row']} differs from {expected}")
            if (observed["stamp_after"] != observed["expect_stamp"]
                    or observed["stamp_outcome"] != observed["expect_stamp_outcome"]):
                failures.append(f"{prefix}: stamp value or outcome differs from the declared result")
            if expected in REFUSED:
                failures.extend(f"{prefix}: {reason}" for reason in refusal_checks(observed))
                if observed.get("expect_retryable") and not control["opened"]:
                    failures.append(f"{prefix}: main must open without the stamp probe fault")
                continue
            if expected == "D1" and observed["probe_connects"] != 0:
                failures.append(f"{prefix}: a path owner must open without an ownership probe")
            if (not control["opened"] or not observed["opened"] or observed["refusal"]
                    or any(observed[key] < control[key] for key in ("rows_stored", "leaves_published"))):
                failures.append(f"{prefix}: accepted operation made less progress than main")
            if observed.get("expect_new_rows", observed["rows_stored"]) != observed["rows_stored"]:
                failures.append(f"{prefix}: candidate replay added a copy or dropped a new message")
            if not observed.get("continued_history", True):
                failures.append(f"{prefix}: candidate changed existing messages or added a duplicate")
            if cell == "G11" and any(observed[key] != control[key] for key in ("rows_stored", "leaves_published")):
                failures.append(f"{prefix}: naming-off progress differs from main")
            if "roundtrip" in observed:
                replay = observed["roundtrip"]
                failures.extend(f"{prefix}: {reason}" for reason in roundtrip_checks(replay))
                if replay["after"]["leaves"] <= replay["before"]["leaves"]:
                    inconclusive.append(f"{prefix}: main published no leaf during the round-trip extension")
            if observed["compacts"] and control["leaves_published"] <= 0:
                inconclusive.append(f"{prefix}: main published no leaf")
    return failures, inconclusive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    try:
        failures, inconclusive = score(load(args.base), load(args.candidate))
    except (ValueError, KeyError) as exc:
        failures, inconclusive = [str(exc)], []
    for reason in failures + inconclusive:
        print(reason)
    if failures:
        print("FAIL")
        return 1
    if inconclusive:
        print("INCONCLUSIVE")
        return 3
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
