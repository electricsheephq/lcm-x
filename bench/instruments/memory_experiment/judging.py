"""Judging as a step of its own: given items, one named judge with its text, one new folder. The items are a file (the
made-up replies that test a judge) or the replies of one or more runs that stopped after their readers; the same
runs can go to a second judge in a second folder. The judge learns no run, no set-up and no case. The public record
names a judged reply by its random id alone: which case and set-up it belongs to stays in the run's own folder. The
replies that code marked did not go to the judge; they stand there with run, case, set-up and mark, so the
record is not for a second marker's eyes before the blind sheet is filled."""

import json
import re
from hashlib import sha256
from pathlib import Path

from bench.instruments.exact_rerun_rehearsal import read
from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError

from . import chain, marks, prompt, reader
from .run import case_snapshot

PUBLIC, INPUT = "judge.json", "judge-input.jsonl"


def reply_id(value):
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value) is not None


ITEM = {"id": reply_id, "question": str, "expected": str, "stale?": str, "reply": str}
BOUND = {"items_sha256": "set of items", "judge": "judge route", "judge_fingerprint": "judge route's text or model",
         "checkout_commit": "checkout commit", "checkout_source": "checkout source"}
RECORD = {
    "judge": marks.NAMES, "judge_text_sha256?": read.keyed_hash, "items_sha256": read.keyed_hash, "items": int,
    "runs?": [read.keyed_hash],  # the readers' records of the runs judged, by hash
    # The rest of those runs: marked by the judge + by code + failed + left out = set-ups x cases.
    "by_code?": [{"run": read.keyed_hash, "case": int, "set_up": tuple(prompt.SETUPS),
                  "mark": marks.MARKS + marks.ACTION_MARKS + (marks.LIMIT, marks.ROOM, marks.TRIED)}],
    "counts?": dict.fromkeys(("set_ups_times_cases", "for_the_judge", "marked_by_code", "failed", "left_out"), int),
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


# What the runs of one judging share: the cases, the store, the code, the reader and the program, and the rooms.
SHARED = ("cases_sha256", "built", "checkout_commit", "checkout_source", "reader", "reader_model", "reader_effort",
          "reader_setting", "program", "counter", "window", "answers", "reserve", "cap", "step_seconds")


def belong_together(records):
    """Refuse runs that are no blocks of one test: they differ in what they share, two have the same seed, or one does
    not hold S and A on the same cases. A faulty block is run again whole, never one set-up or some sessions of it."""
    for key in SHARED:
        if any(record.get(key) != records[0].get(key) for record in records):
            raise RehearsalError(f"the runs differ in {key}; they are no blocks of one test")
    if len({record["seed"] for record in records}) != len(records):
        raise RehearsalError("two runs have the same seed")
    for record in records:
        held = [{row["case"] for row in record["cases"] if "outcome" in row["arms"].get(arm, {})} for arm in ("S", "A")]
        if held[0] != held[1]:
            raise RehearsalError("a run does not hold S and A on the same cases; run the whole block again")


def run_items(runs, cases_path):
    """The replies of runs that stopped after their readers, but those that code has marked; and what the public record
    says of the rest, so that every case of every set-up is accounted for: the marks code gave, with run, case and
    set-up, and the counts. A run that is invalid, unfinished, not of this case file or already judged by its own
    chain is refused."""
    cases, cases_sha = case_snapshot(cases_path)
    items, hashes, records, by_code = [], [], [], []
    counts = dict.fromkeys(("set_ups_times_cases", "for_the_judge", "marked_by_code", "failed", "left_out"), 0)
    for run in map(Path, runs):
        private = run / chain.PRIVATE
        if (private / "invalid.json").exists():
            raise RehearsalError("a run folder is marked invalid and cannot be judged")
        if not (run / chain.READERS_PUBLIC).exists():
            raise RehearsalError("a run folder holds no record of a run that stopped after its readers")
        record = read.load_public(run / chain.READERS_PUBLIC, chain.READERS_RUN)
        if not record["complete"] or record["cases_sha256"] != cases_sha:
            raise RehearsalError("a run is not complete or is not a run of this case file")
        records.append(record)
        hashes.append(sha256((run / chain.READERS_PUBLIC).read_bytes()).hexdigest())
        counts["set_ups_times_cases"] += len(record["arms"]) * len(record["cases"])
        pending, ids = {}, {}
        for row in record["cases"]:
            result = chain.load(private / chain.CASES / f"case-{row['case']}.json")
            lines = result["arms"] if isinstance(result, dict) else None
            if lines is None or {arm: line["entry"].get("outcome") for arm, line in lines.items()} != {
                    arm: entry.get("outcome") for arm, entry in row["arms"].items()}:
                raise RehearsalError("a run's private replies do not match its record")
            counts["left_out"] += len(record["arms"]) - len(lines)  # the whole case was refused
            for arm, line in lines.items():
                mark = line["entry"].get("mark")
                if "outcome" not in line["entry"]:  # the set-up was refused for this case
                    counts["left_out"] += 1
                elif mark == marks.FAILED:
                    counts["failed"] += 1
                elif mark is not None:
                    counts["marked_by_code"] += 1
                    by_code.append({"run": hashes[-1], "case": row["case"], "set_up": arm, "mark": mark})
                elif line["entry"]["outcome"] == "reply":
                    pending[row["case"], arm], ids[row["case"], arm] = line["reply"], line["id"]
        counts["for_the_judge"] += len(pending)
        items += marks.judge_items(pending, cases, ids, marks.scored)
    belong_together(records)
    whole, *parts = counts.values()
    if whole != sum(parts):
        raise RehearsalError("the runs' replies do not add up to their set-ups and cases")
    marks.BLIND.shuffle(items)  # no run's replies stand together
    return items, {"runs": hashes, "by_code": by_code, "counts": counts}


@reader.INTERRUPTS.counted()
def judge_folder(out, items, judge, source=None):
    """Every item to the judge once, into ``out``; the same call continues a stopped judging, pays only what is left
    and tries a failed judging once more. ``source``: what ``run_items`` says of the runs. Returns the public record."""
    if not chain.judging_route(judge):
        raise RehearsalError("a judging names its judge route")
    ids = [item["id"] for item in items]
    if not items or len(set(ids)) != len(ids):
        raise RehearsalError("items: there is none, or two have the same id")
    out = Path(out).resolve()
    ordered = sorted(items, key=lambda item: item["id"])
    state = {"items_sha256": sha256(json.dumps(ordered, sort_keys=True).encode()).hexdigest(), "judge": judge.name,
             "judge_fingerprint": judge.fingerprint(), "checkout_commit": chain.checkout_commit(),
             "checkout_source": chain.checkout_source(), "program_path": chain.program_path(judge)}
    with chain.owned(out, judge):
        chain.open_run(out, state, BOUND)
        private = out / chain.PRIVATE
        if not (private / INPUT).exists():
            with chain.whole(private / INPUT) as stream:
                marks.write_lines(stream, items)
        judged = chain.load(private / chain.JUDGED, {})
        repeated = {item_id for item_id, entry in judged.items() if "cause" in entry}
        chain.judge_all(judge, [item for item in items if item["id"] not in judged or item["id"] in repeated],
                        judged, repeated, private, {})
        text = getattr(judge, "text", None)
        record = {"judge": judge.name, "items_sha256": state["items_sha256"], "items": len(items),
                  **chain.runs_on(judge),
                  **(source or {}), "failed": sum("cause" in judged[i] or not judged[i]["mark"] for i in ids),
                  **({"judge_text_sha256": sha256(text.encode()).hexdigest()} if text else {}),
                  "marks": [{"id": i, **chain.judged_usage(judged[i]), **chain.judged_mark(judged[i], marks.JUDGING_FAILED)} for i in sorted(ids)],
                  "judgings_repeated": 0, **chain.audit_of(private)}
        if getattr(judge, "session_judge", False):
            record.update(subscription_login=chain.subscribed([judge]),
                          sessions_started={"judge": chain.load(private / chain.SESSIONS, {}).get("judge", 0)},
                          sessions_counted={"judge": chain.judge_sessions(judged)})
        if (private / "abandoned.json").exists():
            record["abandoned"] = chain.abandoned_record(private)
        chain.publish(out, PUBLIC, record, RECORD)
    return record
