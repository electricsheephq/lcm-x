"""Stage 2's chain on the moments stage 1 built: prompt, reader, marks, sheet, public record (D4 to D8).

Everything that holds text (prompts, replies, tool answers, the judge's input, the person's sheet and its key, the
exports) is private: mode 600 under ``<out>/private``. The public record holds ids, marks, counts, tokens and
times, checked against an allowlist."""

import json
import random
from contextlib import ExitStack
from pathlib import Path

from bench.instruments.exact_rerun_rehearsal import read
from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError, private_file

from . import clock, marks, prompt, reader
from .asof import REASONS, refuse_output
from .run import KINDS, RECORD, RECORD_NAME, folder, read_cases

PUBLIC = "run.json"
PRIVATE = "private"
SEED = 20261218
COUNT = ("requests", "request_bytes", *reader.USAGE, "tool_calls", "refused", "tool_bytes", "prompt_tokens")
TIMES = ("seconds", "tool_seconds")
RUN = {
    "reader": str, "judge": str, "counter": ("exact", "estimate"), "window": int, "reserve": int, "seed": int,
    "drawn_for_person": int,
    "cases": [{"case": int, "kind": KINDS, "moment?": int, "reason?": REASONS + prompt.CASE_REASONS,
               "summaries_left": int, "tail_left": int,
               "arms": {f"{arm}?": {"mark?": marks.MARKS + marks.ACTION_MARKS, "by?": ("code", "judge"),
                                    "reason?": prompt.ARM_REASONS + ("the judge gave no valid mark",),
                                    "outcome?": reader.OUTCOMES, **{f"{k}?": int for k in COUNT},
                                    **{f"{k}?": read.number for k in TIMES}} for arm in prompt.ARMS}}],
}
NO_MARK = "the judge gave no valid mark"


def counter():
    """The product's token counter, settled once for the run: exact only if its encoder is already loaded."""
    from hermes_lcm import tokens

    tokens._get_encoder()
    if tokens._encoder_thread is not None:
        tokens._encoder_thread.join(timeout=30)
    return "exact" if tokens._encoder_ready and tokens._encoder is not None else "estimate"


def checked_moments(built):
    """Stage 1's record, each moment's folder checked against its hashes before it is read."""
    from .check import fingerprint

    record = read.load_public(built / RECORD_NAME, RECORD)
    hashes = {}
    for moment in record["moments"]:
        expected = {k: v for k, v in moment["sha256"].items() if k != "record"}
        if fingerprint(folder(built, moment["moment"])) != expected:
            raise RehearsalError("a moment does not match its record")
        hashes[moment["moment"]] = expected
    return record, hashes


def chain(built, cases_path, out, route, judge, *, window=prompt.WINDOW, reserve=prompt.RESERVE, seed=SEED):
    """Run every case of every built moment on every arm, mark the replies and write the records."""
    from .check import fingerprint
    from hermes_lcm.mcp_reader import StoreReader

    if not isinstance(route, reader.Route) or not route.name or not isinstance(judge, marks.Judge) or not judge.name:
        raise RehearsalError("a run names its reader route and its judge route")
    built, out = Path(built), Path(out)
    cases = read_cases(cases_path)
    stage1, hashes = checked_moments(built)
    if [entry["turn"] for entry in stage1["cases"]] != [case["turn"] for case in cases]:
        raise RehearsalError("the cases are not those stage 1 built")
    refuse_output(out)
    out.mkdir(mode=0o700)
    (out / PRIVATE).mkdir(mode=0o700)
    kind = counter()
    rows = [{"case": i, "kind": case["kind"], "summaries_left": 0, "tail_left": 0, "arms": {}}
            for i, case in enumerate(cases)]
    replies, pending, marked = {}, {}, {}
    rng = random.Random(seed)
    with private_file(out / PRIVATE / "prompts.jsonl") as prompts, \
            private_file(out / PRIVATE / "exchanges.jsonl") as exchanges:
        for turn in dict.fromkeys(case["turn"] for case in cases):
            members = [i for i, entry in enumerate(stage1["cases"]) if entry["turn"] == turn]
            for i in members:
                if "reason" in stage1["cases"][i]:
                    rows[i]["reason"] = stage1["cases"][i]["reason"]
            members = [i for i in members if "reason" not in rows[i]]
            if not members:
                continue
            with ExitStack() as stack:
                moment = prompt.Moment.from_folder(folder(built, turn))
                stack.enter_context(clock.at(moment.t_time))  # every connection of the moment opens at T
                stack.enter_context(moment)
                store = StoreReader(moment.db, moment.home, config=moment.config(), environ={})
                lines = prompt.export(moment, out / PRIVATE / f"export-{turn}.txt").read_text(
                    encoding="utf-8").splitlines()
                for i in members:
                    case, row = cases[i], rows[i]
                    row["moment"] = turn
                    try:
                        found = prompt.evidence(moment, case.get("question"), window=window, reserve=reserve)
                    except prompt.Refused as refused:
                        row["reason"] = refused.reason
                        continue
                    row.update(summaries_left=found.left["summaries"], tail_left=found.left["tail"])
                    order = list(prompt.ARMS)
                    rng.shuffle(order)
                    for arm in order:
                        gate = reader.Gate(arm, moment, store, lines)
                        try:
                            shown = prompt.render(moment, found, arm, case, gate.definitions)
                        except prompt.Refused as refused:
                            row["arms"][arm] = {"reason": refused.reason}
                            continue
                        outcome, reply, exchange, counts = reader.ask(route, shown, gate)
                        counts["prompt_tokens"] = prompt.count(shown.system) + prompt.count(shown.user)
                        marks.write_lines(prompts, [{"case": i, "arm": arm, "system": shown.system,
                                                     "user": shown.user, "tools": shown.tools}])
                        marks.write_lines(exchanges, [{"case": i, "arm": arm, "outcome": outcome, "reply": reply,
                                                       "exchange": exchange, "log": gate.log}])
                        row["arms"][arm] = {"outcome": outcome, **counts}
                        replies[i, arm] = reply or ""
                        code = marks.by_code(case, outcome, reply)
                        if code is None:
                            pending[i, arm] = reply or ""
                        else:
                            row["arms"][arm].update(mark=code, by="code")
                            marked[i, arm] = {"mark": code, "by": "code"}
    items, key = marks.judge_items(pending, cases, seed)
    with private_file(out / PRIVATE / "judge-input.jsonl") as stream:
        marks.write_lines(stream, items)
    with private_file(out / PRIVATE / "judge-key.json") as stream:
        json.dump(key, stream)
    for item in items:
        case, arm = key[item["id"]]
        try:
            given = judge.mark(dict(item))
        except Exception:  # noqa: BLE001 - a judge failure leaves this reply unmarked, counted
            given = None
        if given in item["marks"]:
            rows[case]["arms"][arm].update(mark=given, by="judge")
            marked[case, arm] = {"mark": given, "by": "judge"}
        else:
            rows[case]["arms"][arm]["reason"] = NO_MARK
            marked[case, arm] = {"mark": None, "by": "judge"}
    drawn, sheet_key = marks.sheet(replies, cases, marked, seed)
    with private_file(out / PRIVATE / "person-sheet.jsonl") as stream:
        marks.write_lines(stream, drawn)
    with private_file(out / PRIVATE / "person-key.json") as stream:
        json.dump(sheet_key, stream)
    for turn, expected in hashes.items():  # the chain writes nothing into what stage 1 built
        if fingerprint(folder(built, turn)) != expected or any(
                (folder(built, turn) / prompt.STORE).with_name(prompt.STORE + s).exists()
                for s in ("-wal", "-shm", "-journal")):
            raise RehearsalError("a moment changed during the run")
    record = {"reader": route.name, "judge": judge.name, "counter": kind, "window": window, "reserve": reserve,
              "seed": seed, "drawn_for_person": len(drawn), "cases": rows}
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
                if entry is None or row.get("person") not in row.get("marks", ()) or entry["mark"] is None:
                    continue
                compared, differ = found.get(entry["by"], (0, 0))
                found[entry["by"]] = (compared + 1, differ + (row["person"] != entry["mark"]))
    return found


def reading(out, filled=None):
    from .reading import render

    record = read.load_public(Path(out) / PUBLIC, RUN)
    return render(record, person(out, filled) if filled else None)
