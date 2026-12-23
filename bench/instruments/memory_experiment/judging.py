"""Judging as a step of its own: given items, one named judge with its text, one new folder. The items are a file (the
made-up replies that test a judge) or the replies of one or more runs that stopped after their readers; the same
runs can go to a second judge in a second folder. The judge learns no run, no set-up and no case. The public record
names a judged reply by its random id alone: which case and set-up it belongs to stays in the run's own folder. The
replies that code marked did not go to the judge; they stand there with run, case, set-up and mark, so the
record is not for a second marker's eyes before the blind sheet is filled."""

import fcntl
import json
import os
import re
import secrets
from hashlib import sha256
from pathlib import Path

from bench.instruments.exact_rerun_rehearsal import read
from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError

from . import chain, marks, prompt, reader
from .run import case_snapshot

PUBLIC, INPUT = "judge.json", "judge-input.jsonl"
# Private, in the folder of each run judged: every judging of it that began, by its check, its judge and its folder. A check
# made after one is a second look, and so is a judging under another check or by the same judge in another folder.
BEGAN = "judging-began.json"
FINAL = "final-marks.jsonl"  # private: each marked reply's id with its run, case, set-up and mark, once all marks are there


def reply_id(value):
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value) is not None


ITEM = {"id": reply_id, "question": str, "expected": str, "stale?": str, "reply": str}
BOUND = {"items_sha256": "set of items", "judge": "judge route", "judge_fingerprint": "judge route's text or model",
         "checkout_commit": "checkout commit", "checkout_source": "checkout source"}
RECORD = {
    "judge": marks.NAMES, "judge_text_sha256?": read.keyed_hash, "items_sha256": read.keyed_hash, "items": int,
    "runs?": [read.keyed_hash],  # the readers' records of the runs judged, by hash
    # The rest of those runs: for the judge + marked by code + failed + left out = set-ups x cases.
    "by_code?": [{"run": read.keyed_hash, "case": int, "set_up": tuple(prompt.SETUPS),
                  "mark": marks.MARKS + marks.ACTION_MARKS + (marks.LIMIT, marks.ROOM, marks.TRIED)}],
    "counts?": dict.fromkeys(("set_ups_times_cases", "for_the_judge", "marked_by_code", "failed", "left_out"), int),
    "check_sha256?": read.keyed_hash,  # the check that let these runs be judged
    "checkout_source": read.keyed_hash,
    "failed": int,  # judgings without a valid mark
    "marks": [{"id": reply_id, "mark?": marks.SCORED + marks.ACTION_MARKS + (marks.JUDGING_FAILED,), "by?": ("judge",),
               "reason?": (chain.NO_MARK,), "outcome?": ("judge error",),
               **{f"{key}?": int for key in chain.SESSION if key.startswith("judge_")},
               **{f"{key}?": read.number for key in chain.JUDGE_TIMES}}],
    "sessions_started?": {"judge": int}, "sessions_counted?": {"judge": int},
    **{key: value for key, value in chain.RUN.items() if key in (
        "judgings_repeated?", "left_by_command_line?", "provider_stops?", "last_provider_stop?", "route_stops?",
        "last_route_stop?", "subscription_login?", "abandoned?", "judge_model?", "judge_effort?", "program?")},
}


def file_items(path):
    """The items of a file, one JSON object a line, each checked; no other key is taken (a key of right marks, say). The
    marks offered are those a run's reply would get: they follow from whether there is an expected answer."""
    items = []
    for text in Path(path).read_text(encoding="utf-8").split("\n"):
        if text.strip():
            try:
                item = json.loads(text)
            except ValueError:
                raise RehearsalError("items: a line is not JSON") from None
            read.validate(item, ITEM, "items")
            items.append({**{key: item[key] for key in ("id", "question", "expected", "reply")},
                          "stale": item.get("stale", ""), "marks": list(
                              marks.scored("old fact" if item["expected"].strip() else "no answer"))})
    return items


# What the runs of one judging share: the cases, the store, the code, the program and the rooms; and its blocks, or the
# readings shown apart, the reader.
OF_READER = ("reader", "reader_model", "reader_effort", "reader_setting")
SHARED = ("cases_sha256", "built", "checkout_commit", "checkout_source", "program", "counter", "window", "answers",
          "reserve", "cap", "step_seconds")


def belong_together(blocks, apart=()):
    """Refuse runs that are no blocks of one test: they differ in what they share, two have the same seed, or one does
    not hold S and A on the same cases. A faulty block is run again whole, never one set-up or some sessions of it.
    ``apart``: the readings of another reader, which a check named so; they share the rest."""
    every = [*blocks, *apart]
    for group, keys in ((every, SHARED), (blocks, OF_READER), (apart, OF_READER)):
        for key in keys:
            if any(record.get(key) != group[0].get(key) for record in group):
                raise RehearsalError(f"the runs differ in {key}; they are no blocks of one test")
    if len({record["seed"] for record in every}) != len(every):
        raise RehearsalError("two runs have the same seed")
    for record in every:
        held = [{row["case"] for row in record["cases"] if "outcome" in row["arms"].get(arm, {})} for arm in ("S", "A")]
        if held[0] != held[1]:
            raise RehearsalError("a run does not hold S and A on the same cases; run the whole block again")


def whole_run(run, cases_sha):
    """(public record, {case: {set-up: its private line}}, the record's hash) of a run that stopped after its readers.
    One that is invalid, unfinished, of another case file or already judged by its own chain is refused."""
    run = Path(run)
    private = run / chain.PRIVATE
    if (private / "invalid.json").exists():
        raise RehearsalError("a run folder is marked invalid and cannot be judged")
    if not (run / chain.READERS_PUBLIC).exists():
        raise RehearsalError("a run folder holds no record of a run that stopped after its readers")
    record = read.load_public(run / chain.READERS_PUBLIC, chain.READERS_RUN)
    if not record["complete"] or record["cases_sha256"] != cases_sha:
        raise RehearsalError("a run is not complete or is not a run of this case file")
    held = {}
    for row in record["cases"]:
        result = chain.load(private / chain.CASES / f"case-{row['case']}.json")
        lines = result["arms"] if isinstance(result, dict) else None
        if lines is None or {arm: line["entry"].get("outcome") for arm, line in lines.items()} != {
                arm: entry.get("outcome") for arm, entry in row["arms"].items()}:
            raise RehearsalError("a run's private replies do not match its record")
        held[row["case"]] = lines
    return record, held, sha256((run / chain.READERS_PUBLIC).read_bytes()).hexdigest()


def private_sha(run):
    """One hash over what the check reads of a run beside its record: prompts and replies, state, control questions, streams."""
    private = Path(run) / chain.PRIVATE
    paths = [*(private / chain.CASES).glob("case-*.json"), private / chain.STATE, private / chain.CONTROL,
             *(private / "route").glob("stream-*.jsonl")]
    return sha256(json.dumps({str(path.relative_to(private)): sha256(path.read_bytes()).hexdigest()
                              for path in paths if path.exists()}, sort_keys=True).encode()).hexdigest()


# What became of each case of each set-up of a run: it goes to the judge, code marked it, its session failed, or no
# prompt was made for it by rule.
FATES = ("for_the_judge", "marked_by_code", "failed", "left_out")


def fates(record, held):
    """Each (case, set-up, its private line or None, one of ``FATES``) of a run: every case of every set-up once."""
    for i, lines in held.items():
        for arm in record["arms"]:
            line = lines.get(arm)
            if line is None or "outcome" not in line["entry"]:
                yield i, arm, line, "left_out"
            elif (mark := line["entry"].get("mark")) is not None:
                yield i, arm, line, "failed" if mark == marks.FAILED else "marked_by_code"
            elif line["entry"]["outcome"] == "reply":
                yield i, arm, line, "for_the_judge"
            else:
                raise RehearsalError("a session that gave no reply has no mark")


def run_items(runs, cases_path, check_path=None):
    """The replies of runs that stopped after their readers, but those that code has marked; and what the public record
    says of the rest, so that every case of every set-up is accounted for: the marks code gave, with run, case and
    set-up, and the counts; under "own", for ``judge_folder`` alone: where each reply with a mark belongs, and with a check
    the runs' folders and what it fixed. ``check_path``: the record of the check between readers and judge
    (``before_judging``); the command and the verdict ask for it."""
    from .before_judging import digest, passed_check

    cases, cases_sha = case_snapshot(cases_path)
    items, by_code, place, counts = [], [], [], {"set_ups_times_cases": 0, **dict.fromkeys(FATES, 0)}
    loaded = [whole_run(run, cases_sha) for run in runs]
    hashes = [sha for *_, sha in loaded]
    check = passed_check(check_path, runs, cases_sha) if check_path else {"apart": []}
    belong_together([record for record, _, sha in loaded if sha not in check["apart"]],
                    [record for record, _, sha in loaded if sha in check["apart"]])
    for record, held, sha in loaded:
        pending, ids = {}, {}
        for i, arm, line, fate in fates(record, held):
            counts[fate] += 1
            if fate in ("for_the_judge", "marked_by_code"):
                place.append({"id": line["id"], "run": sha, "case": i, "set_up": arm, "mark": line["entry"].get("mark")})
            if fate == "marked_by_code":
                by_code.append({"run": sha, "case": i, "set_up": arm, "mark": line["entry"]["mark"]})
            elif fate == "for_the_judge":
                pending[i, arm], ids[i, arm] = line["reply"], line["id"]
        counts["set_ups_times_cases"] += len(record["arms"]) * len(record["cases"])
        items += marks.judge_items(pending, cases, ids, marks.scored)
    if counts["set_ups_times_cases"] != sum(counts[fate] for fate in FATES):
        raise RehearsalError("the runs' replies do not add up to their set-ups and cases")
    marks.BLIND.shuffle(items)  # no run's replies stand together
    own = {"place": place, **({"folders": list(runs), "wanted": {
        "judge_text_sha256": check["judge_text_sha256"], "program": loaded[0][0].get("program")}} if check_path else {})}
    return items, {"runs": hashes, "by_code": by_code, "counts": counts, "own": own,
                   **({"check_sha256": digest(check_path)} if check_path else {})}


def begun(run):
    """The judgings of a run that began, in order. A folder is named by the hash of its own key, which goes where it goes."""
    path = Path(run) / chain.PRIVATE / BEGAN
    found = chain.load(path) if path.exists() else []
    try:
        read.validate(found, [{"check_sha256": read.keyed_hash, "folder": read.keyed_hash, "judge": {
            key: rule for key, rule in RECORD.items() if key in ("judge", "judge_model?", "judge_effort?")}}], BEGAN)
    except RehearsalError:
        raise RehearsalError("a run's list of its judgings cannot be read; put the file back as it was") from None
    return found


def judged_again(runs, check_sha):
    """Whether one of the runs was judged under another check than this one, or by one judge into two folders. Every run's
    list is read first, so that one that cannot be read is never passed over."""
    for entries in [begun(run) for run in runs]:
        folders = {(json.dumps(entry["judge"], sort_keys=True), entry["folder"]) for entry in entries}
        if any(entry["check_sha256"] != check_sha for entry in entries) or len({judge for judge, _ in folders}) != len(folders):
            return True
    return False


def add_begun(run, line):
    """One more judging in the run's list, unless it stands there; two that begin at once wait for each other."""
    path = Path(run) / chain.PRIVATE / BEGAN
    with open(path.with_suffix(".lock"), "a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if line not in (entries := begun(run)):
            new = path.with_name(f"{path.stem}-{secrets.token_hex(4)}.json")
            chain.write(new, [*entries, line])
            os.replace(new, path)


@reader.INTERRUPTS.counted()
def judge_folder(out, items, judge, source=None, *, judges=None):
    """Every item to the judge once, into ``out``; the same call continues a stopped judging, pays only what is left
    and tries a failed judging once more. ``source``: what ``run_items`` says of the runs. Returns the public record. When
    every reply of runs has its mark, ``FINAL`` is written beside the private marks: what a later count joins them by.
    Runs that a check let through are judged by one of ``judges`` (those of the rules) alone, with the text the check fixed
    and the readers' program; anything else is refused here, before the first item is paid."""
    from .before_judging import JUDGES, judging_fits

    source = dict(source or {})
    own = source.pop("own", {})
    if not chain.judging_route(judge):
        raise RehearsalError("a judging names its judge route")
    text = getattr(judge, "text", None)
    given = {"judge": judge.name, **chain.runs_on(judge), **({"judge_text_sha256": sha256(text.encode()).hexdigest()} if text else {})}
    if "wanted" in own:
        judging_fits(given, own["wanted"], JUDGES if judges is None else judges)
    ids = [item["id"] for item in items]
    if not items or len(set(ids)) != len(ids):
        raise RehearsalError("items: there is none, or two have the same id")
    out = Path(out).resolve()
    ordered = sorted(items, key=lambda item: item["id"])
    state = {"items_sha256": sha256(json.dumps(ordered, sort_keys=True).encode()).hexdigest(), "judge": judge.name,
             "judge_fingerprint": judge.fingerprint(), "checkout_commit": chain.checkout_commit(),
             "checkout_source": chain.checkout_source(), "program_path": chain.program_path(judge)}
    with chain.owned(out, judge):
        key = chain.open_run(out, state, BOUND)
        private = out / chain.PRIVATE
        if not (private / INPUT).exists():
            with chain.whole(private / INPUT) as stream:
                marks.write_lines(stream, items)
        judged = chain.load(private / chain.JUDGED, {})
        repeated = {item_id for item_id, entry in judged.items() if "cause" in entry}
        for run in own.get("folders", ()):  # before the first item is paid; going on in this folder adds nothing
            line = {"check_sha256": source["check_sha256"], "folder": sha256(key.encode()).hexdigest(),
                    "judge": {name: given[name] for name in ("judge", "judge_model", "judge_effort") if name in given}}
            add_begun(run, line)
        chain.judge_all(judge, [item for item in items if item["id"] not in judged or item["id"] in repeated],
                        judged, repeated, private, {})
        record = {**given, "items_sha256": state["items_sha256"], "items": len(items), "checkout_source": state["checkout_source"],
                  **source, "failed": sum("cause" in judged[i] or not judged[i]["mark"] for i in ids),
                  "marks": [{"id": i, **chain.judged_usage(judged[i]), **chain.judged_mark(judged[i], marks.JUDGING_FAILED)} for i in sorted(ids)],
                  "judgings_repeated": 0, **chain.audit_of(private)}
        if getattr(judge, "session_judge", False):
            record.update(subscription_login=chain.subscribed([judge]),
                          sessions_started={"judge": chain.load(private / chain.SESSIONS, {}).get("judge", 0)},
                          sessions_counted={"judge": chain.judge_sessions(judged)})
        if (private / "abandoned.json").exists():
            record["abandoned"] = chain.abandoned_record(private)
        chain.publish(out, PUBLIC, record, RECORD)
        if "place" in own and not record["failed"]:
            with chain.whole(private / FINAL) as stream:
                marks.write_lines(stream, [{**row, "mark": row["mark"] or judged[row["id"]]["mark"]}
                                           for row in sorted(own["place"], key=lambda row: row["id"])])
    return record
