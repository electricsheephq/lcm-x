"""The memory experiment: build one store as of each moment of a case file and check them (stage 1); on them,
build each arm's prompt, let a reader answer, mark the replies and read the result (stage 2); of a test in several runs,
check them before the judge, judge them, and give the verdict.

    run.py survey --store STORE [--cases CASES]
    run.py asof --store STORE --payloads FOLDER --cases CASES --out OUT --rule RULE.md [--carry-vectors]
    run.py measure --store STORE --payloads FOLDER --cases CASES --out OUT --rule RULE.md [--carry-vectors] [--limit N]
    run.py verify --out OUT [--words WORDS]
    run.py chain --built OUT --cases CASES --out RUN --reader ROUTE [--reader-script FILE] --judge ROUTE
                 [--window TOKENS] [--answers TOKENS] [--reserve TOKENS] [--cap TOKENS] [--step-seconds SECONDS]
                 [--claude PATH] [--spacing SECONDS] [--claude-home FOLDER] [--claude-temp FOLDER]
                 [--reader-model MODEL --reader-effort EFFORT] [--judge-model MODEL --judge-effort EFFORT]
                 [--arms ARM,ARM,...] [--seed N] [--only new] [--readers-only (then no --judge)]
                 [--like RUN [--another-reader]]
    run.py check --run RUN [--run RUN ...] [--apart RUN] [--replaced RUN] --cases CASES --left-out LIST --page FILE
                 --judge-text FILE --sheet-seed N --out CHECK
    run.py judge --out FOLDER (--items FILE | --run RUN [--run RUN ...] --cases CASES --check CHECK) --judge ROUTE
                 [--judge-text FILE] [--judge-model MODEL --judge-effort EFFORT]
                 [--claude PATH] [--spacing SECONDS] [--claude-home FOLDER] [--claude-temp FOLDER]
    run.py join --out CASES --file SET=PATH [--file SET=PATH ...] [--promises IDS]
    run.py left-out --built OUT --cases CASES --out LIST [--window TOKENS] [--answers TOKENS] [--reserve TOKENS]
    run.py second-sheet --run RUN [--run RUN ...] --judged FOLDER --cases CASES --left-out LIST --check CHECK --out SHEET
    run.py verdict --run RUN [--run RUN ...] --judged FOLDER [--second FOLDER] --cases CASES --left-out LIST --check CHECK
                 --sheet SHEET --filled FILE --page FILE --out OUT [--accept-code-change REASON] [--marked-by WHO]
                 [--questions-by WHO]
    run.py effort-trial --out OUT --model MODEL [--model MODEL ...] [--effort EFFORT ...]
    run.py read --out RUN [--person FILLED_SHEET]
"""
import os
import signal
import sys

if __name__ == "__main__":  # an interrupt before the run's own handler: the fixed line and 130, never a trace
    def early_interrupt(*_):
        if sys.argv[1:2] == ["stage0-embed"]:
            os.environ.pop("VOYAGE_API_KEY", None)
        sys.exit(print("memory experiment interrupted; run the same command to continue the run",
                       file=sys.__stderr__) or 130)

    signal.signal(signal.SIGINT, early_interrupt)
    if sys.argv[1:2] == ["stage0-embed"]:
        signal.signal(signal.SIGTERM, early_interrupt)
import argparse
import json
import logging
import time
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from pathlib import Path
from threading import Event, Thread

from bench.instruments.exact_rerun_rehearsal import read
from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError, SocketGuard, refuse_live, source_store

from .asof import LEFT, REASONS, VECTOR_PARENTS, in_memory, sqlite_int, temp_in_memory

KINDS = ("old fact", "changed fact", "rule", "action", "no answer", "promise")
CASE = {"turn": int, "question?": str, "expected": str, "holds": lambda v: v is None or type(v) is int,
        "stale?": str, "kind": KINDS, "set?": ("old", "new"), "extra?": {"text": str, "written_at": read.number},  # extra: arm X's text
        # What ``join`` adds, and the fields a line in stage 0's form came with.
        "source_sha256?": read.keyed_hash, "id?": str, "cohort?": ("fact", "superseded", "no_answer"), "opening?": str,
        "derived?": dict, "sources?": [int], "old?": [int], "new?": [int], "answer?": str, "answer_alt?": [str],
        "stale_answer?": str}
COUNTS = ("messages", "summaries", "summaries_moved", "links", "relations", "payloads", "absent_references", "bytes")
LEFT_OUT = {kind: dict.fromkeys(reasons, int) for kind, reasons in LEFT.items()}  # every row left out, by reason
SHA256 = {"store": str, "moment": str, "saved_results": str, "record": str}  # "record": the entry's own counts
RECORD = {
    "cases_sha256": read.keyed_hash,  # binds the case file to the build; stage 2 refuses another
    "cases": [{"case": int, "turn": int, "moment?": int, "reason?": REASONS}],
    "moments": [{"moment": int, "cases": [int], "seconds": read.number, "left_out": LEFT_OUT, "sha256": SHA256,
                 "vector_counts?": dict.fromkeys(VECTOR_PARENTS, int),
                 **dict.fromkeys(COUNTS, int)}],
}
RECORD_NAME = "record.json"
PLACEMENT = {method: {"files": int, "bytes": int} for method in ("cloned", "copied")}
MEASURE_FIELDS = {"build_seconds": read.number, "verify_seconds": read.number, "store_bytes": int,
                  "saved_results": PLACEMENT, "vector_counts?": dict.fromkeys(VECTOR_PARENTS, int)}
MEASURE = {"moments": [{"turn": int, "reason?": REASONS, "build_seconds": read.number,
                        **{key.rstrip("?") + "?": value for key, value in MEASURE_FIELDS.items()
                           if key != "build_seconds"}}],
           "totals": {"built": int, "left_out": int, **MEASURE_FIELDS}, "index_seconds": read.number,
           "peak_work_bytes": int, "repaired_summaries": ("unknown",)}
# The count in advance: from ids, roles, times and import records only, no text.
SURVEY = {"messages": int, "imported": int, "turns": int, "lost_to_clock": int, "step_seconds": read.number}
RULE_HASH = "ea2d214610271089c9772b3702a49e0e114369a54193ba69d428b3f9852be61f"


def _no_model(args, kind):
    if getattr(args, f"{kind}_model", None) is not None or getattr(args, f"{kind}_effort", None) is not None:
        raise RehearsalError(f"the scripted {kind} runs no model")


def _scripted_reader(path, args=None):
    from .reader import ScriptedReader

    _no_model(args, "reader")
    if path is None:
        raise RehearsalError("the scripted reader needs its script")
    return ScriptedReader(json.loads(path.read_text(encoding="utf-8")))


def _scripted_judge(args=None):
    from .marks import ScriptedJudge

    if getattr(args, "judge_text", None) is not None:
        raise RehearsalError("the scripted judge takes no text")
    _no_model(args, "judge")
    return ScriptedJudge()


def _account(args):
    import shutil

    from .claude_route import Account
    from .reader import LEFT

    path = args.claude or shutil.which("claude")
    if not hasattr(args, "account"):  # one parsed invocation; shared by its reader and judge only
        args.account = Account.check(path, home=args.claude_home, temp=args.claude_temp,
                                     left=Path(os.environ["HOME"]) / LEFT)  # the isolated home: no run folder yet
    return args.account


def _pressure(args):
    """--memory-pressure-gate is refused where the system gives no reading of its memory pressure."""
    from .claude_route import memory_pressure

    if args.memory_pressure_gate and memory_pressure() is None:
        raise RehearsalError("--memory-pressure-gate needs the system's memory pressure, and this system gives none")
    return args.memory_pressure_gate


def _model(args, kind):
    """The model and effort named for the ``kind`` of route, checked before the login."""
    from .claude_route import model_choice

    named = {"model": getattr(args, f"{kind}_model", None), "effort": getattr(args, f"{kind}_effort", None)}
    model_choice(kind, **named)
    return named


def _claude_reader(path, args):
    from .claude_route import ClaudeReader

    return ClaudeReader(**_model(args, "reader"), pressure_gate=_pressure(args), account=_account(args), spacing=args.spacing)  # refused first


def _judge_text(args):
    text = args.judge_text.read_text(encoding="utf-8").strip()
    if not text:
        raise RehearsalError("the judge's text is empty")
    return text


def _claude_judge(args):
    from .claude_route import ClaudeJudge

    text = {} if getattr(args, "judge_text", None) is None else {"text": _judge_text(args)}
    return ClaudeJudge(**text, **_model(args, "judge"), pressure_gate=_pressure(args), account=_account(args), spacing=args.spacing)


# The routes a run may name (reader.NAMES, marks.NAMES); a run names both, and there is no default.
READERS = {"scripted": _scripted_reader, "claude-p": _claude_reader}
JUDGES = {"scripted": _scripted_judge, "claude-p": _claude_judge}


def rule_hash(path):
    value = sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if value != RULE_HASH:
        raise RehearsalError("rule hash mismatch")
    return value


def folder(out, turn):
    return out / f"moment-{turn}"


def read_cases(path):
    return case_snapshot(path)[0]


def case_snapshot(path):
    """Parse and identify exactly one read of the case file."""
    data = Path(path).read_bytes()
    cases = []
    for line in data.decode("utf-8").split("\n"):
        if line.strip():
            try:
                case = json.loads(line)
            except ValueError:
                raise RehearsalError("cases: a line is not JSON") from None
            read.validate(case, CASE, "cases")
            cases.append(case)
    if not cases:
        raise RehearsalError("cases: the file holds no case")
    return cases, sha256(data).hexdigest()


def answer_ids(case):
    """The messages that hold the case's answer: of a changed fact the new ones alone."""
    return case.get("new") or case.get("sources") or ([] if case["holds"] is None else [case["holds"]])


def answer(conn, case, turn, decided):
    """The case's own checks: its answer must be a kept message, and not one that names a missing saved result."""
    if case["kind"] == "no answer" and case["holds"] is None:
        return {}
    return next(filter(None, (kept(conn, holds, turn, decided) for holds in answer_ids(case) or [None])), {})


def kept(conn, holds, turn, decided):
    row = conn.execute("SELECT 1 FROM messages WHERE store_id = ?", (holds,)).fetchone() \
        if sqlite_int(holds) else None
    if row is None or holds >= turn:
        return {"reason": "the answer's message is not before the turn"}
    if holds in decided["dropped"]:  # the same rule as every message
        return {"reason": "the answer's place and time disagree"}
    if holds in decided["namers"]:
        return {"reason": "saved result missing"}
    return {}


def asof(store, payloads, cases_path, out, *, carry_vectors=False):
    from .asof import Index, LeftOut, build, new_output, prepare, refuse_output
    from .check import fingerprint

    cases, cases_sha = case_snapshot(cases_path)
    out = Path(out).resolve()
    refuse_output(out)
    payloads = Path(payloads).resolve()
    refuse_live(payloads / "-")
    entries = [{"case": i, "turn": case["turn"]} for i, case in enumerate(cases)]
    moments = []
    with new_output(out), source_store(store) as (conn, _):
        index = Index(in_memory(conn), payloads)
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
                counts = build(store, payloads, turn, folder(out, turn), index=index, decided=decided,
                               carry_vectors=carry_vectors)
                entry = {"moment": turn, "cases": members, "seconds": round(time.monotonic() - started, 3),
                         "left_out": counts["left_out"], **{key: counts[key] for key in COUNTS}}
                if carry_vectors:
                    entry["vector_counts"] = counts["vector_counts"]
                moments.append({**entry, "sha256": {**fingerprint(folder(out, turn)), "record": entry_hash(entry)}})
                for i in members:
                    entries[i]["moment"] = turn
            except LeftOut as left:
                for i in members:
                    entries[i]["reason"] = left.reason
        record = {"cases_sha256": cases_sha, "cases": entries,
                  "moments": moments}
        read.validate(record, RECORD, RECORD_NAME)
        (out / RECORD_NAME).write_text(json.dumps(record, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    return record


def tree_bytes(folder):
    """Logical file bytes, including any SQLite sidecars present at the sample."""
    size = 0
    for parent, _, names in os.walk(folder):
        for name in names:
            try:
                size += (Path(parent) / name).stat().st_size
            except FileNotFoundError:  # a journal or moment just disappeared
                pass
    return size


def measure(store, payloads, cases_path, out, *, carry_vectors=False, limit=None):
    from .asof import each_moment, new_output, placement_counts, refuse_output, refuse_source_output

    if limit is not None and (type(limit) is not int or limit < 0):
        raise RehearsalError("the moment limit must be a nonnegative integer")
    turns = list(dict.fromkeys(case["turn"] for case in read_cases(cases_path)))[:limit]
    out = Path(out)
    out = out.parent.resolve() / out.name
    refuse_output(out, resolve_leaf=False)
    refuse_source_output(out, store, payloads)
    work = out / "work"
    moments, stopped, sampled_peak, completed_peak = [], Event(), 0, 0
    totals = {"built": 0, "left_out": 0, "build_seconds": 0.0, "verify_seconds": 0.0,
              "store_bytes": 0, "saved_results": placement_counts()}
    if carry_vectors:
        totals["vector_counts"] = dict.fromkeys(VECTOR_PARENTS, 0)

    def sample():
        nonlocal sampled_peak
        while not stopped.wait(0.05):
            sampled_peak = max(sampled_peak, tree_bytes(work))

    def visit(folder, counts):
        nonlocal completed_peak
        entry = {key: counts[key] for key in ("turn", "build_seconds")}
        totals["build_seconds"] += entry["build_seconds"]
        if folder is None:
            entry["reason"] = counts["reason"]
            totals["left_out"] += 1
        else:
            completed_peak = max(completed_peak, tree_bytes(work))
            entry.update(verify_seconds=counts["verify_seconds"], store_bytes=counts["bytes"],
                         saved_results=counts["saved_results"])
            totals["built"] += 1
            for key in ("verify_seconds", "store_bytes"):
                totals[key] += entry[key]
            for method, row in entry["saved_results"].items():
                for key, value in row.items():
                    totals["saved_results"][method][key] += value
            if carry_vectors:
                entry["vector_counts"] = counts["vector_counts"]
                for table, count in entry["vector_counts"].items():
                    totals["vector_counts"][table] += count
        moments.append(entry)

    with new_output(out):
        sampler = Thread(target=sample, daemon=True)
        sampler.start()
        try:
            index_seconds = each_moment(store, payloads, turns, work, visit, carry_vectors=carry_vectors)
        finally:
            stopped.set()
            sampler.join()
        work.rmdir()
        record = {"moments": moments, "totals": totals, "index_seconds": index_seconds,
                  "peak_work_bytes": max(sampled_peak, completed_peak), "repaired_summaries": "unknown"}
        read.validate(record, MEASURE, "measure.json")
        (out / "measure.json").write_text(json.dumps(record, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    return record


def survey(store, cases_path=None):
    """How many of the person's turns (or of the cases' turns) have a row placed after them, not imported, dated
    more than the step earlier: the moments this store would lose to the clock rule."""
    from .asof import LATE, STEP, imports, stamp

    wanted = {case["turn"] for case in read_cases(cases_path)} if cases_path else None
    with source_store(store) as (conn, _):
        in_memory(conn)
        tables = {name for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        imported = imports(conn, tables, "lcm_imported_messages", "target_store_id")
        rows = conn.execute("SELECT store_id, role, ingested_at FROM messages ORDER BY store_id").fetchall()
    after = [LATE] * (len(rows) + 1)
    for k in range(len(rows) - 1, -1, -1):
        after[k] = min(after[k + 1], imported.get(rows[k][0], stamp(rows[k][2])))
    turns = lost = 0
    for k, (store_id, role, written) in enumerate(rows):
        if role == "user" and (wanted is None or store_id in wanted):
            turns += 1
            t_time = imported.get(store_id, stamp(written))
            lost += t_time != LATE and after[k + 1] < t_time - STEP
    kept = {store_id for store_id, _, _ in rows}  # an import record can outlive its row (a session reset)
    record = {"messages": len(rows), "imported": len(kept & imported.keys()), "turns": turns, "lost_to_clock": lost,
              "step_seconds": STEP}
    read.validate(record, SURVEY, "survey")
    return record


def entry_hash(entry):
    """Binds a moment's public counts, so that an edit of the record is seen."""
    return sha256(json.dumps({k: v for k, v in entry.items() if k != "sha256"}, sort_keys=True).encode()).hexdigest()


def check_links(out, record):
    """The case/moment bijection and folder membership, shared by verify and chain."""
    cases = {entry["case"]: entry for entry in record["cases"]}
    moments = {entry["moment"]: entry for entry in record["moments"]}
    mismatch = len(cases) != len(record["cases"]) or len(moments) != len(record["moments"])
    for entry in cases.values():
        if "reason" in entry:
            mismatch |= "moment" in entry
        else:
            moment = moments.get(entry.get("moment"))
            mismatch |= moment is None or entry["turn"] != entry.get("moment") or \
                moment["cases"].count(entry["case"]) != 1
    for moment in moments.values():
        members = moment["cases"]
        mismatch |= not members or len(members) != len(set(members))
        for member in members:
            entry = cases.get(member)
            mismatch |= entry is None or "reason" in entry or entry.get("moment") != moment["moment"]
    named = {folder(out, turn).name for turn in moments}
    if mismatch or {path.name for path in out.glob("moment-*")} != named:  # no folder the record does not name
        raise RehearsalError("the record's cases do not match its moments")


def verify(out, words_path=None):
    from .check import verify as check

    record = read.load_public(out / RECORD_NAME, RECORD)
    try:
        check_links(out, record)
    except RehearsalError as error:
        return str(error) + "\n", True
    words = [w for w in words_path.read_text(encoding="utf-8").split() if w] if words_path else []
    lines, failed = [], False
    for moment in record["moments"]:
        hashes = dict(moment["sha256"])
        if hashes.pop("record") != entry_hash(moment):
            problems = ["the record's counts do not match their hash"]
        else:
            counts = {key: moment[key] for key in COUNTS if key != "summaries_moved"}
            if "vector_counts" in moment:
                counts["vector_counts"] = moment["vector_counts"]
            problems = check(folder(out, moment["moment"]), words, expected=hashes,
                             counts=counts, turn=moment["moment"])
        failed |= bool(problems)
        lines.append(f"moment {moment['moment']}: " + ("; ".join(sorted(set(problems))) or "ok"))
    left = sum("reason" in entry for entry in record["cases"])
    lines.append(f"{len(record['moments'])} moments checked, {left} cases left out")
    return "\n".join(lines) + "\n", failed


class Parser(argparse.ArgumentParser):
    """A usage error is one fixed line and exit code 2: the value given (a path, perhaps) is never repeated."""

    def error(self, message):
        self.exit(2, "memory experiment: the command's arguments are not valid; see --help\n")


def labelled(text):
    label, _, path = text.partition("=")
    if label not in ("old", "new") or not path:
        raise ValueError
    return label, Path(path)


def main(argv=None, *, command=False):
    embedding = list(sys.argv[1:] if argv is None else argv)[:1] == ["stage0-embed"]
    try:
        return _main(argv, command)
    except KeyboardInterrupt:  # before the run's handler is installed (arguments, set-up): the fixed line, never a trace
        return _interrupted()
    finally:
        if embedding:
            os.environ.pop("VOYAGE_API_KEY", None)


def _main(argv, command):
    parser = Parser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("asof")
    for name in ("store", "payloads", "cases", "out", "rule"):
        build.add_argument(f"--{name}", required=True, type=Path)
    build.add_argument("--carry-vectors", action="store_true", help="copy stored vectors for the kept rows")
    timing = commands.add_parser("measure")
    for name in ("store", "payloads", "cases", "out", "rule"):
        timing.add_argument(f"--{name}", required=True, type=Path)
    timing.add_argument("--carry-vectors", action="store_true", help="copy stored vectors for the kept rows")
    timing.add_argument("--limit", type=int, help="measure the first N distinct turns")
    from . import stage0, stage0_embed, stage0_local

    stage0.arguments(commands)
    stage0_embed.arguments(commands)
    stage0_local.arguments(commands)
    stage0_reading = commands.add_parser("stage0-read")
    which = stage0_reading.add_mutually_exclusive_group(required=True)
    which.add_argument("--record", type=Path)
    which.add_argument("--partial", type=Path, help="partial.json of a stage0 that was cut short")
    stage0_reading.add_argument("--voyage-record", type=Path)
    stage0_reading.add_argument("--split-seed", required=True, type=int)
    stage0_reading.add_argument("--out", required=True, type=Path)
    count = commands.add_parser("survey")
    count.add_argument("--store", required=True, type=Path)
    count.add_argument("--cases", type=Path)
    check = commands.add_parser("verify")
    check.add_argument("--out", required=True, type=Path)
    check.add_argument("--words", type=Path, help="private file of marker words that must not appear")
    ask = commands.add_parser("chain")
    for name in ("built", "cases", "out"):
        ask.add_argument(f"--{name}", required=True, type=Path)
    ask.add_argument("--reader", required=True, choices=sorted(READERS), help="the reader route; no default")
    ask.add_argument("--reader-script", type=Path, help="private file of the scripted reader's rules")
    ask.add_argument("--judge", choices=sorted(JUDGES), help="the judge route; no default; none with --readers-only")
    ask.add_argument("--arms", help="the set-ups to ask, with commas between (default: 0,A,N,G,X,A2; S and V only when named)")
    ask.add_argument("--model-cache", type=Path, help="set-up V: the folder of the local model that stage0-local used")
    ask.add_argument("--local-record", type=Path, help="set-up V: stage0-local.json of the store stage 1 was built from")
    ask.add_argument("--seed", type=int, help="the seed of the order of the set-ups within a case")
    ask.add_argument("--only", choices=("all", "new"), default="all", help="which cases to ask")
    ask.add_argument("--reader-model", help="the model of claude-p's reader, with --reader-effort (README)")
    ask.add_argument("--reader-effort", help="the effort of claude-p's reader, with --reader-model")
    ask.add_argument("--readers-only", action="store_true", help="stop when the readers are done; `judge` marks later")
    ask.add_argument("--like", type=Path, help="the folder of the test's first block: stop before any reader when this "
                     "run would differ from it in what the blocks share")
    ask.add_argument("--another-reader", action="store_true", help="with --like: this is the reading shown apart")
    ask.add_argument("--window", type=int, default=200_000)
    ask.add_argument("--answers", type=int, default=32_000, help="tokens set aside for tool answers")
    ask.add_argument("--reserve", type=int, default=20_000, help="tokens every arm sets aside for an arm's own text")
    ask.add_argument("--cap", type=int, default=8_000, help="tokens of one tool answer")
    ask.add_argument("--step-seconds", type=float, default=None,
                     help="the time a route may take for one step (600), or for one session of claude-p (1200)")
    judging = commands.add_parser("judge")
    judging.add_argument("--out", required=True, type=Path, help="a folder of this judging alone")
    judging.add_argument("--items", type=Path, help="private file of items, one JSON object a line")
    judging.add_argument("--run", action="append", type=Path, help="a run made with --readers-only; may be given again")
    judging.add_argument("--cases", type=Path, help="the runs' case file")
    judging.add_argument("--check", type=Path, help="the record of `check` over these runs; it must have passed")
    judging.add_argument("--judge", required=True, choices=sorted(JUDGES), help="the judge route; no default")
    judging.add_argument("--judge-text", type=Path, help="file with the judge's whole instruction (claude-p)")
    trial = commands.add_parser("effort-trial")
    trial.add_argument("--out", required=True, type=Path, help="a new private folder for the sessions' streams")
    trial.add_argument("--model", required=True, action="append", help="may be given again")
    trial.add_argument("--effort", action="append", help="may be given again (default: low, medium, high)")
    for command_ in (ask, judging, trial):
        if command_ is not trial:
            command_.add_argument("--judge-model", help="the model of claude-p's judge, with --judge-effort (README)")
            command_.add_argument("--judge-effort", help="the effort of claude-p's judge, with --judge-model")
        command_.add_argument("--claude", help="the command line claude-p runs (default: the one on PATH)")
        command_.add_argument("--spacing", type=float, default=2.0, help="seconds between two sessions of claude-p")
        command_.add_argument("--claude-home", help="the home folder claude-p's command line runs with (default: the "
                              "account's home from the password database; never a surrounding HOME)")
        command_.add_argument("--claude-temp", help="where claude-p makes its working folders (default: the account's own "
                              "temp folder on macOS; required elsewhere)")
        command_.add_argument("--memory-pressure-gate", action="store_true",
                              help="before each session, wait while the system's memory pressure is not normal (macOS)")
    ask.add_argument("--max-export-bytes", type=int, help="stop before any session when a moment's export is larger")
    join = commands.add_parser("join")
    join.add_argument("--out", required=True, type=Path, help="the joined case file (private)")
    join.add_argument("--file", required=True, action="append", type=labelled, help="old=PATH or new=PATH")
    join.add_argument("--promises", type=Path, help="private file of the ids whose kind is promise, one a line")
    leaving = commands.add_parser("left-out")
    for name in ("built", "cases", "out"):
        leaving.add_argument(f"--{name}", required=True, type=Path)
    for name, value in (("window", 200_000), ("answers", 32_000), ("reserve", 20_000)):
        leaving.add_argument(f"--{name}", type=int, default=value, help="as for the chain")
    checking = commands.add_parser("check")
    second = commands.add_parser("second-sheet")
    deciding = commands.add_parser("verdict")
    for command_ in (checking, second, deciding):
        command_.add_argument("--run", required=True, action="append", type=Path, help="a run made with --readers-only")
        for name in ("cases", "left-out", "out"):
            command_.add_argument(f"--{name}", required=True, type=Path)
    checking.add_argument("--apart", action="append", default=[], type=Path, help="a run of the reader shown apart")
    checking.add_argument("--replaced", action="append", default=[], type=Path, help="a block that was run again; may be given again")
    checking.add_argument("--judge-text", required=True, type=Path, help="file with the judge's whole instruction: no other judges")
    checking.add_argument("--sheet-seed", required=True, type=int, help="the seed of the second marker's sheet")
    for command_ in (checking, deciding):
        command_.add_argument("--page", required=True, type=Path, help="the page of rules")
    for command_ in (second, deciding):
        command_.add_argument("--judged", required=True, type=Path, help="the folder of the judging")
        command_.add_argument("--check", required=True, type=Path, help="the record of `check`")
    deciding.add_argument("--sheet", required=True, type=Path, help="the folder `second-sheet` made")
    deciding.add_argument("--filled", required=True, type=Path, help="its sheet with the second marker's marks")
    deciding.add_argument("--second", type=Path, help="the folder of the second judge's judging")
    deciding.add_argument("--accept-code-change", metavar="REASON", help="a verdict although a step after the readers ran on "
                          "other code; the reason stands in the first line")
    deciding.add_argument("--marked-by", help="who filled the sheet, for the page")
    deciding.add_argument("--questions-by", help="who wrote the questions, for the page")
    reading = commands.add_parser("read")
    reading.add_argument("--out", required=True, type=Path)
    reading.add_argument("--person", type=Path, help="the person's filled sheet (private)")
    args = parser.parse_args(argv)
    if args.command == "stage0-read":
        from . import stage0_read

        try:
            stage0_read.run(args)
        except (RehearsalError, OSError, ValueError):
            parser.exit(2, "memory experiment: stage0-read refused record or output\n")
        return 0
    if args.command == "chain" and (args.readers_only != (args.judge is None) or args.judge is None and (
            args.judge_model or args.judge_effort) or args.another_reader and args.like is None) or args.command == "judge" and (
            (args.items is None) == (args.run is None) or (args.run is None) != (args.cases is None)
            or (args.run is None) != (args.check is None)):
        parser.error("")
    args.sandbox = command  # a caller in the same process keeps its process
    if args.command not in ("chain", "judge", "effort-trial"):
        if args.command in ("stage0", "stage0-embed", "stage0-local"):
            # Both as KeyboardInterrupt: a finished record must be recognised, whichever signal comes.
            previous = {sig: signal.signal(sig, stage0.interrupt) for sig in (signal.SIGTERM, signal.SIGINT)}
            try:
                return _run(args)
            finally:
                for sig, handler in previous.items():
                    signal.signal(sig, handler)
        return _run(args)
    from .reader import INTERRUPTS

    with INTERRUPTS.installed(keep=command):  # the run's one handler; as the command, never put back
        return _run(args)


def _again(line, command):
    """The words of a stop, for a command that cannot go on in its output folder."""
    return line.replace("run the same command to continue the run", "run it again with a new --out") if command == "effort-trial" else line


def _interrupted(command=None):
    print("memory experiment interrupted; " + {
        "stage0-local": "remove its private working copy, or name new folders, before running it again",
        **dict.fromkeys(("effort-trial", "join", "left-out", "check", "second-sheet", "verdict"), "run it again with a new --out"),
        "stage0": "name new output and work folders before running it again; what it has counted is in partial.json, if that is there",
    }.get(command, "run the same command to continue the run"), file=sys.stderr)
    return 130


def _run(args):
    from bench.instruments.exact_rerun_rehearsal.run import isolated_home

    from .reader import INTERRUPTS, ExportTooLarge, MemoryPressure, ProviderStop, RouteStop, Stuck, VectorStop

    guard, undo = None, None
    try:
        local = args.command == "stage0-local" or args.command == "stage0" and args.arms and args.vectors == "local"
        if local and args.sandbox:  # these load the local model
            from . import os_network

            os_network.enter()  # does not return where it starts the command again
        isolated_home()
        if args.command == "stage0-embed" and args.provider == "voyage" and not args.list:
            from .embed_guard import VoyageGuard

            guard = VoyageGuard().install()
        else:
            guard = SocketGuard().install()
        if args.command == "stage0-embed" and (args.provider != "voyage" or args.list):
            os.environ.pop("VOYAGE_API_KEY", None)
        os.umask(0o077)
        undo = temp_in_memory()  # before the product is loaded and before any store is opened
        logging.disable(logging.CRITICAL)
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            from bench.instruments.history_card.run import load_cells

            load_cells()
            if args.command == "survey":
                report, failed = json.dumps(survey(args.store, args.cases), sort_keys=True) + "\n", False
            elif args.command == "chain":
                from . import chain

                from .reader import SESSION_SECONDS, STEP_SECONDS, check_seconds, check_spacing, check_tokens

                seconds = args.step_seconds if args.step_seconds is not None else \
                    SESSION_SECONDS if args.reader == "claude-p" else STEP_SECONDS
                check_seconds(seconds), check_spacing(args.spacing), check_tokens(args.window, args.reserve)  # first
                arms = args.arms.split(",") if args.arms is not None else None
                chain.chosen(arms)  # refused before a login check
                record = chain.chain(args.built, args.cases, args.out, READERS[args.reader](args.reader_script, args),
                                     JUDGES[args.judge](args) if args.judge else None, window=args.window,
                                     answers=args.answers, reserve=args.reserve, cap=args.cap, step_seconds=seconds,
                                     max_export_bytes=args.max_export_bytes, arms=arms, only=args.only,
                                     seed=chain.SEED if args.seed is None else args.seed, readers_only=args.readers_only,
                                     like=args.like, another_reader=args.another_reader, model_cache=args.model_cache,
                                     local_record=args.local_record)
                report, failed = f"{len(record['cases'])} cases run\n", False
            elif args.command == "judge":
                from . import judging
                from .reader import check_spacing

                check_spacing(args.spacing)
                items, source = (judging.file_items(args.items), None) if args.run is None else \
                    judging.run_items(args.run, args.cases, args.check)
                record = judging.judge_folder(args.out, items, JUDGES[args.judge](args), source)
                report, failed = f"{record['items']} replies judged, {record['failed']} judgings failed\n", record["failed"] > 0
            elif args.command == "effort-trial":
                from .reader import check_spacing
                from .trial import EFFORTS, trial

                check_spacing(args.spacing)
                report, failed = trial(_account(args), args.model, args.effort or EFFORTS, args.out, spacing=args.spacing,
                                       pressure_gate=_pressure(args)), False
            elif args.command == "check":
                from . import before_judging

                record = before_judging.check(args.run, args.apart, args.cases, args.left_out, args.out, page=args.page,
                                              judge_text=_judge_text(args), sheet_seed=args.sheet_seed, replaced=args.replaced)
                report, failed = before_judging.lines_of(record), not record["passed"]
            elif args.command == "second-sheet":
                from . import verdict

                rows = verdict.second_sheet(args.run, args.judged, args.cases, args.left_out, args.check, args.out)
                report, failed = f"{rows} replies on the sheet\n", False
            elif args.command == "verdict":
                from . import verdict

                report, failed = verdict.verdict(args.run, args.judged, args.cases, args.left_out, args.check, args.sheet,
                                                 args.filled, args.out, page=args.page, second=args.second,
                                                 accept=args.accept_code_change, marked_by=args.marked_by,
                                                 questions_by=args.questions_by), False
            elif args.command == "join":
                from . import cases

                report, failed = json.dumps(cases.join(args.file, args.out, args.promises), indent=1) + "\n", False
            elif args.command == "left-out":
                from . import cases

                report, failed = json.dumps(cases.left_out(args.built, args.cases, args.out, window=args.window, answers=
                                                           args.answers, reserve=args.reserve), indent=1) + "\n", False
            elif args.command == "read":
                from . import chain

                report, failed = chain.reading(args.out, args.person), False
            elif args.command == "asof":
                rule_hash(args.rule)
                record = asof(args.store, args.payloads, args.cases, args.out, carry_vectors=args.carry_vectors)
                report, failed = f"{len(record['moments'])} moments built\n", False
            elif args.command == "measure":
                rule_hash(args.rule)
                record = measure(args.store, args.payloads, args.cases, args.out,
                                 carry_vectors=args.carry_vectors, limit=args.limit)
                report, failed = f"{record['totals']['built']} moments measured, {record['totals']['left_out']} left out\n", False
            elif args.command == "stage0-local":
                from . import stage0_local

                failed = stage0_local.run(args, guard)
                report = "local vector record written\n"
            elif args.command == "stage0-embed":
                from . import stage0_embed

                record = stage0_embed.run(args, guard)
                sent, cached, aside, failures = stage0_embed.totals(record)
                report, failed = f"{sent} sent, {cached} already cached, {aside} set aside, {failures} failed\n", failures > 0
            elif args.command in ("stage0", "stage0-sample"):
                from . import stage0

                if args.command == "stage0":
                    rule_hash(args.rule)
                    stage0.run(args, guard)
                else:
                    stage0.sample_command(args)
                report, failed = "count-only record written\n", False
            else:
                report, failed = verify(args.out, args.words)
            guard.check()
        print(report, end="")
        return int(failed)
    except (MemoryPressure, ExportTooLarge, RouteStop, VectorStop) as error:  # the large-store guards; the route's own
        # stop; set-up V's
        if INTERRUPTS.pending():
            return _interrupted(args.command)
        print(_again(error.line, args.command), file=sys.stderr)
        return error.code
    except ProviderStop as error:
        line = str(error)  # made first: an interrupt counted on the stop's way out ends the run as the interrupt
        if INTERRUPTS.pending():
            return _interrupted(args.command)
        print(_again(line, args.command), file=sys.stderr)
        return 75
    except KeyboardInterrupt:  # after the child's group was proven gone
        published = getattr(args, "_stage0_publishing", None)
        if published is not None and published.is_file() and not guard.attempted.is_set():
            print("count-only record written")
            return 0
        return _interrupted(args.command)
    except Stuck:
        print(_again("memory experiment stuck: a child's process group was not proven gone; verify that it has stopped, "
                     "then run the same command to continue the run", args.command), file=sys.stderr)
        return 3
    except RehearsalError as error:
        if INTERRUPTS.pending():  # an interrupt counted in set-up ends the run as the interrupt
            return _interrupted(args.command)
        print(f"memory experiment failed: {error}", file=sys.stderr)
    except Exception as error:  # Fail without printing store-derived exception text.
        if INTERRUPTS.pending():
            return _interrupted(args.command)
        blocked = guard is not None and guard.attempted.is_set()
        print("memory experiment failed: " + ("socket attempt blocked" if blocked else
              f"during {args.command} ({type(error).__name__})"), file=sys.stderr)
    finally:
        if undo is not None:
            undo()  # this command's alone, not of a process that called it
    return 2


if __name__ == "__main__":
    sys.exit(main(command=True))
