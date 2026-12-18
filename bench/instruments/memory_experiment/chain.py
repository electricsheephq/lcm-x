"""Stage 2's chain on the moments stage 1 built: prompt, reader, marks, sheet, public record (D4 to D8).

Everything that holds text (prompts, replies, tool answers, the judge's input, the person's sheet, the keys, the
exports, the run's progress) is private: mode 600 under ``<out>/private``. The public record holds ids, marks,
counts, tokens and times, checked against an allowlist. A run that stops (a crash, a kill) is continued by
running the same command again: every settled case and arm is kept, the rest is run."""

import json
import os
import random
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path

from bench.instruments.exact_rerun_rehearsal import read
from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError

from . import clock, marks, prompt, reader
from .asof import REASONS, refuse_output
from .run import KINDS, RECORD, RECORD_NAME, folder, read_cases

PUBLIC, PRIVATE, STATE, PROGRESS = "run.json", "private", "state.json", "progress.jsonl"
SEED = 20261218  # the order of the arms within a case
COUNT = ("requests", "request_bytes", *reader.USAGE, "tool_calls", "refused", "tool_bytes", "prompt_tokens")
TIMES = ("seconds", "tool_seconds")
NO_MARK = "the judge gave no valid mark"
RUN = {
    "reader": reader.NAMES, "judge": marks.NAMES, "counter": ("exact", "estimate"), "window": int, "answers": int,
    "step_seconds": read.number, "seed": int, "cases_sha256": read.keyed_hash, "complete": bool,
    "drawn_for_person": int,
    "cases": [{"case": int, "kind": KINDS, "moment?": int, "reason?": REASONS + prompt.CASE_REASONS,
               "summaries_left?": int, "tail_left?": int,
               "arms": {f"{arm}?": {"mark?": marks.MARKS + marks.ACTION_MARKS + (marks.FAILED, marks.LIMIT),
                                    "by?": ("code", "judge"),
                                    "reason?": prompt.ARM_REASONS + (prompt.BROKEN, NO_MARK),
                                    "outcome?": reader.OUTCOMES, **{f"{k}?": int for k in COUNT},
                                    **{f"{k}?": read.number for k in TIMES}} for arm in prompt.ARMS}}],
}


def counter():
    """The product's token counter, settled once for the run: exact only if its encoder is already loaded."""
    from hermes_lcm import tokens

    tokens._get_encoder()
    if tokens._encoder_thread is not None:
        tokens._encoder_thread.join(timeout=30)
    return "exact" if tokens._encoder_ready and tokens._encoder is not None else "estimate"


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def appender(path):
    """A private file that grows: created at mode 600, written only at its end."""
    return os.fdopen(os.open(path, os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600), "a", encoding="utf-8")


def replace(path, text):
    """A private file written whole, then put in place."""
    new = Path(str(path) + ".new")
    with os.fdopen(os.open(new, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o600), "w", encoding="utf-8") as stream:
        stream.write(text)
    os.replace(new, path)


def checked_moments(built, cases_sha):
    """Stage 1's record, bound to this case file, each moment's folder checked against its hashes."""
    from .check import fingerprint

    record = read.load_public(built / RECORD_NAME, RECORD)
    if record["cases_sha256"] != cases_sha:
        raise RehearsalError("the cases are not those stage 1 built")
    hashes = {}
    for moment in record["moments"]:
        expected = {k: v for k, v in moment["sha256"].items() if k != "record"}
        if fingerprint(folder(built, moment["moment"])) != expected:
            raise RehearsalError("a moment does not match its record")
        hashes[moment["moment"]] = expected
    return record, hashes


def open_run(out, state):
    """A new run folder, or the folder of the same run to continue."""
    private = out / PRIVATE
    if out.exists():
        try:
            held = json.loads((private / STATE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            held = None
        if held != state:
            raise RehearsalError("the folder holds another run")
        return
    refuse_output(out)
    out.mkdir(mode=0o700)
    private.mkdir(mode=0o700)
    replace(private / STATE, json.dumps(state, sort_keys=True))


def progress(out):
    """What earlier runs of this folder settled: case rows, arm entries (with reply and blind id), judge marks."""
    rows, arms, judged = {}, {}, {}
    path = out / PRIVATE / PROGRESS
    for text in path.read_text(encoding="utf-8").splitlines() if path.exists() else ():
        try:
            line = json.loads(text)
        except ValueError:
            continue  # a line cut by a kill
        if line["type"] == "case":
            rows[line["case"]] = line["row"]
        elif line["type"] == "arm":
            arms[line["case"], line["arm"]] = line
        else:
            judged[line["case"], line["arm"]] = line["mark"]
    return rows, arms, judged


def chain(built, cases_path, out, route, judge, *, window=prompt.WINDOW, answers=prompt.ANSWERS,
          step_seconds=reader.STEP_SECONDS):
    """Run every case of every built moment on every arm, mark the replies and write the records."""
    from hermes_lcm.mcp_reader import StoreReader

    from .check import fingerprint

    if getattr(route, "name", None) not in reader.NAMES or not isinstance(route, reader.Route) or \
            getattr(judge, "name", None) not in marks.NAMES or not isinstance(judge, marks.Judge):
        raise RehearsalError("a run names its reader route and its judge route")
    built, out = Path(built), Path(out)
    cases, cases_sha = read_cases(cases_path), digest(cases_path)
    stage1, hashes = checked_moments(built, cases_sha)
    state = {"built": digest(built / RECORD_NAME), "cases_sha256": cases_sha, "reader": route.name,
             "judge": judge.name, "window": window, "answers": answers, "step_seconds": step_seconds}
    open_run(out, state)
    private = out / PRIVATE
    kind = counter()
    rows, done, judged = progress(out)
    tool_lists = {}
    with appender(private / PROGRESS) as log, appender(private / "prompts.jsonl") as prompts, \
            appender(private / "exchanges.jsonl") as exchanges:
        for turn in dict.fromkeys(case["turn"] for case in cases):
            members = [i for i, entry in enumerate(stage1["cases"]) if entry["turn"] == turn]
            for i in members:
                if i not in rows and "reason" in stage1["cases"][i]:
                    rows[i] = {"reason": stage1["cases"][i]["reason"]}
                    marks.write_lines(log, [{"type": "case", "case": i, "row": rows[i]}])
            members = [i for i in members if "reason" not in rows.get(i, {}) and
                       (i not in rows or any((i, arm) not in done for arm in prompt.ARMS))]
            if not members:
                continue
            with ExitStack() as stack:
                moment = prompt.Moment.from_folder(folder(built, turn))
                with clock.at(moment.t_time):  # the moment's connections are opened at T
                    stack.enter_context(moment)
                store = StoreReader(moment.db, moment.home, config=moment.config(), environ={})
                path = private / f"export-{turn}.jsonl"
                records = prompt.load_export(path if path.exists() else prompt.export(moment, path))
                gates = {arm: reader.Gate(arm, moment, store, records) for arm in prompt.ARMS}
                tools = {arm: gate.definitions for arm, gate in gates.items()}
                tool_lists.update(tools)
                for i in members:
                    case = cases[i]
                    try:
                        with clock.at(moment.t_time):
                            found = prompt.evidence(moment, case, tools, window=window, answers=answers)
                        row = {"moment": turn, "summaries_left": found.left["summaries"], "tail_left": found.left["tail"]}
                    except prompt.Refused as refused:
                        row, found = {"moment": turn, "reason": refused.reason}, None
                    except Exception:  # noqa: BLE001 - one case that cannot be built does not stop the run
                        row, found = {"moment": turn, "reason": prompt.BROKEN}, None
                    if i not in rows:
                        rows[i] = row
                        marks.write_lines(log, [{"type": "case", "case": i, "row": row}])
                    if found is None:
                        continue
                    order = list(prompt.ARMS)
                    random.Random(f"{SEED}/{i}").shuffle(order)
                    for arm in order:
                        if (i, arm) in done:
                            continue
                        gate = reader.Gate(arm, moment, store, records)
                        line = {"type": "arm", "case": i, "arm": arm, "reply": None, "id": marks.blind_id("j")}
                        try:
                            with clock.at(moment.t_time):
                                shown = prompt.render(moment, found, arm, case, tools[arm])
                        except prompt.Refused as refused:
                            line["entry"] = {"reason": refused.reason}
                        except Exception:  # noqa: BLE001
                            line["entry"] = {"reason": prompt.BROKEN}
                        else:
                            outcome, reply, exchange, counts = reader.ask(route, shown, gate, step_seconds=step_seconds)
                            counts["prompt_tokens"] = shown.tokens()
                            marks.write_lines(prompts, [{"case": i, "arm": arm, "system": shown.system,
                                                         "user": shown.user, "tools": [t["name"] for t in shown.tools]}])
                            marks.write_lines(exchanges, [{"case": i, "arm": arm, "outcome": outcome, "reply": reply,
                                                           "exchange": exchange, "log": gate.log}])
                            line["entry"], line["reply"] = {"outcome": outcome, **counts}, reply
                            code = marks.by_code(case, outcome, reply)
                            if code is not None:
                                line["entry"].update(mark=code, by="code")
                        done[i, arm] = line
                        marks.write_lines(log, [line])
        replace(private / "tools.json", json.dumps(tool_lists, sort_keys=True))
        ids = {key: line["id"] for key, line in done.items()}
        pending = {key: line["reply"] or "" for key, line in done.items()
                   if "mark" not in line["entry"] and "reason" not in line["entry"] and key not in judged}
        items = marks.judge_items(pending, cases, ids)
        with appender(private / "judge-input.jsonl") as stream:
            marks.write_lines(stream, items)
        replace(private / "judge-key.json", json.dumps({line["id"]: list(key) for key, line in done.items()}))
        back = {line["id"]: key for key, line in done.items()}
        for item in items:
            try:
                given = judge.mark(dict(item))
            except Exception:  # noqa: BLE001 - a judge failure leaves this reply unmarked, counted
                given = None
            key = back[item["id"]]
            judged[key] = given if given in item["marks"] else None
            marks.write_lines(log, [{"type": "judged", "case": key[0], "arm": key[1], "mark": judged[key]}])
    table = []
    for i, case in enumerate(cases):
        row = {"case": i, "kind": case["kind"], **rows.get(i, {}), "arms": {}}
        for arm in prompt.ARMS:
            if (i, arm) in done:
                entry = dict(done[i, arm]["entry"])
                if (i, arm) in judged:
                    entry.update({"mark": judged[i, arm], "by": "judge"} if judged[i, arm] else {"reason": NO_MARK})
                row["arms"][arm] = entry
        table.append(row)
    complete = len(rows) == len(cases) and all(
        "reason" in rows[i] or all((i, arm) in done for arm in prompt.ARMS) for i in rows)
    drawn = 0
    if complete:
        replies = {key: line["reply"] or "" for key, line in done.items()
                   if "reason" not in line["entry"] and line["entry"].get("mark") != marks.FAILED}
        marked = {(i, arm): {"mark": entry.get("mark"), "by": entry.get("by")}
                  for i, row in enumerate(table) for arm, entry in row["arms"].items()}
        if (private / "person-sheet.jsonl").exists():
            drawn = len((private / "person-sheet.jsonl").read_text(encoding="utf-8").splitlines())
        else:
            sheet, key = marks.sheet(replies, cases, marked)
            replace(private / "person-key.json", json.dumps(key))
            replace(private / "person-sheet.jsonl", "".join(json.dumps(r, sort_keys=True) + "\n" for r in sheet))
            drawn = len(sheet)
    for turn, expected in hashes.items():  # the chain writes nothing into what stage 1 built
        if fingerprint(folder(built, turn)) != expected or any(
                (folder(built, turn) / prompt.STORE).with_name(prompt.STORE + s).exists()
                for s in ("-wal", "-shm", "-journal")):
            raise RehearsalError("a moment changed during the run")
    record = {"reader": route.name, "judge": judge.name, "counter": kind, "window": window, "answers": answers,
              "step_seconds": step_seconds, "seed": SEED, "cases_sha256": cases_sha, "complete": complete,
              "drawn_for_person": drawn, "cases": table}
    read.validate(record, RUN, PUBLIC)
    (out / PUBLIC).write_text(json.dumps(record, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    return record


def person(out, filled):
    """The person's filled sheet against the machine's marks: (rows compared, rows that differ) by who marked."""
    key = json.loads((Path(out) / PRIVATE / "person-key.json").read_text(encoding="utf-8"))
    found = {}
    with open(filled, encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                entry = key.get(row.get("id"))
                if entry is None or row.get("person") not in row.get("marks", ()) or entry["mark"] is None \
                        or entry["mark"] in (marks.FAILED, marks.LIMIT):
                    continue
                compared, differ = found.get(entry["by"], (0, 0))
                found[entry["by"]] = (compared + 1, differ + (row["person"] != entry["mark"]))
    return found


def reading(out, filled=None):
    from .reading import render

    record = read.load_public(Path(out) / PUBLIC, RUN)
    return render(record, person(out, filled) if filled else None)
