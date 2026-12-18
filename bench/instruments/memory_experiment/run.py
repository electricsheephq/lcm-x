"""Stage 1 of the memory experiment: build one store as of each moment of a case file, then check them.

    run.py asof --store STORE --payloads FOLDER --cases CASES --out OUT --rule RULE.md
    run.py verify --out OUT [--words WORDS]
"""

import argparse
import json
import logging
import os
import sys
import time
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from pathlib import Path

from bench.instruments.exact_rerun_rehearsal import read
from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError, SocketGuard, source_store

from .asof import LEFT, REASONS

KINDS = ("old fact", "changed fact", "rule", "action", "no answer")
CASE = {"turn": int, "question?": str, "expected": str, "holds": lambda v: v is None or type(v) is int,
        "stale?": str, "kind": KINDS}
COUNTS = ("messages", "summaries", "summaries_moved", "links", "relations", "payloads", "bytes")
LEFT_OUT = {kind: dict.fromkeys(reasons, int) for kind, reasons in LEFT.items()}  # every row left out, by reason
SHA256 = {"store": str, "moment": str, "saved_results": str}
RECORD = {
    "cases": [{"case": int, "turn": int, "moment?": int, "reason?": REASONS}],
    "moments": [{"moment": int, "cases": [int], "seconds": read.number, "left_out": LEFT_OUT, "sha256": SHA256,
                 **dict.fromkeys(COUNTS, int)}],
}
RECORD_NAME = "record.json"
RULE_HASH = "d181d18ebc54ccaaa2f91ef1a8d8e5c8bb2bcbe6ae36d7d707b27a5ed5ae624e"


def rule_hash(path):
    value = sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if value != RULE_HASH:
        raise RehearsalError("rule hash mismatch")
    return value


def folder(out, turn):
    return out / f"moment-{turn}"


def read_cases(path):
    cases = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                try:
                    case = json.loads(line)
                except ValueError:
                    raise RehearsalError("cases: a line is not JSON") from None
                read.validate(case, CASE, "cases")
                cases.append(case)
    if not cases:
        raise RehearsalError("cases: the file holds no case")
    return cases


def answer(conn, case, turn, decided):
    """The case's own checks: its answer must be a kept message, and not one that names a missing saved result."""
    holds = case["holds"]
    if case["kind"] == "no answer" and holds is None:
        return {}
    row = conn.execute("SELECT 1 FROM messages WHERE store_id = ?", (holds,)).fetchone() \
        if type(holds) is int else None
    if row is None or holds >= turn:
        return {"reason": "the answer's message is not before the turn"}
    if holds in decided["dropped"]:  # the same rule as every message
        return {"reason": "the answer's place and time disagree"}
    if holds in decided["namers"]:
        return {"reason": "saved result missing"}
    return {}


def asof(store, payloads, cases_path, out):
    from .asof import Index, LeftOut, build, prepare, refuse_output
    from .check import fingerprint

    cases = read_cases(cases_path)
    refuse_output(out)
    out.mkdir(mode=0o700)
    entries = [{"case": i, "turn": case["turn"]} for i, case in enumerate(cases)]
    moments = []
    with source_store(store) as (conn, _):
        index = Index(conn, payloads)
        for turn in dict.fromkeys(case["turn"] for case in cases):
            members = [i for i, case in enumerate(cases) if case["turn"] == turn]
            try:
                started = time.monotonic()
                decided = prepare(index, turn)
                for i in members:
                    entries[i].update(answer(conn, cases[i], turn, decided))
                members = [i for i in members if "reason" not in entries[i]]
                if not members:
                    continue
                counts = build(store, payloads, turn, folder(out, turn), index=index, decided=decided)
                moments.append({"moment": turn, "cases": members, "seconds": round(time.monotonic() - started, 3),
                                "left_out": counts["left_out"], "sha256": fingerprint(folder(out, turn)),
                                **{key: counts[key] for key in COUNTS}})
                for i in members:
                    entries[i]["moment"] = turn
            except LeftOut as left:
                for i in members:
                    entries[i]["reason"] = left.reason
    record = {"cases": entries, "moments": moments}
    read.validate(record, RECORD, RECORD_NAME)
    (out / RECORD_NAME).write_text(json.dumps(record, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    return record


def verify(out, words_path=None):
    from .check import verify as check

    record = read.load_public(out / RECORD_NAME, RECORD)
    words = [w for w in words_path.read_text(encoding="utf-8").split() if w] if words_path else []
    lines, failed = [], False
    for moment in record["moments"]:
        problems = check(folder(out, moment["moment"]), words, expected=moment["sha256"])
        failed |= bool(problems)
        lines.append(f"moment {moment['moment']}: " + ("; ".join(sorted(set(problems))) or "ok"))
    left = sum("reason" in entry for entry in record["cases"])
    lines.append(f"{len(record['moments'])} moments checked, {left} cases left out")
    return "\n".join(lines) + "\n", failed


def main(argv=None):
    from bench.instruments.exact_rerun_rehearsal.run import isolated_home

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("asof")
    for name in ("store", "payloads", "cases", "out", "rule"):
        build.add_argument(f"--{name}", required=True, type=Path)
    check = commands.add_parser("verify")
    check.add_argument("--out", required=True, type=Path)
    check.add_argument("--words", type=Path, help="private file of marker words that must not appear")
    args = parser.parse_args(argv)
    guard = None
    try:
        isolated_home()
        guard = SocketGuard().install()
        os.umask(0o077)
        logging.disable(logging.CRITICAL)
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            from bench.instruments.history_card.run import load_cells

            load_cells()
            if args.command == "asof":
                rule_hash(args.rule)
                record = asof(args.store, args.payloads, args.cases, args.out)
                report, failed = f"{len(record['moments'])} moments built\n", False
            else:
                report, failed = verify(args.out, args.words)
            guard.check()
        print(report, end="")
        return int(failed)
    except RehearsalError as error:
        print(f"memory experiment failed: {error}", file=sys.stderr)
    except Exception as error:  # Fail without printing store-derived exception text.
        blocked = guard is not None and guard.attempted.is_set()
        print("memory experiment failed: " + ("socket attempt blocked" if blocked else
              f"during {args.command} ({type(error).__name__})"), file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
