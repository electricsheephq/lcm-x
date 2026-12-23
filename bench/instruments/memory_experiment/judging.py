"""Judging as a step of its own: given items, one named judge with its text, one new folder. The items are a file (the
made-up replies that test a judge) or the replies of one or more runs that stopped after their readers; the same
runs can go to a second judge in a second folder. The judge learns no run, no set-up and no case, and the public
record names a reply by its random id alone: which case and set-up it belongs to stays in the run's own folder."""

import json
import re
from hashlib import sha256
from pathlib import Path

from bench.instruments.exact_rerun_rehearsal import read
from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError

from . import chain, marks, reader
from .run import case_snapshot

PUBLIC, INPUT = "judge.json", "judge-input.jsonl"
SETS = {"marks": marks.MARKS, "action marks": marks.ACTION_MARKS}


def reply_id(value):
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value) is not None


ITEM = {"id": reply_id, "question": str, "expected": str, "stale?": str, "reply": str, "marks?": tuple(SETS)}
BOUND = {"items_sha256": "set of items", "judge": "judge route", "judge_fingerprint": "judge route's text or model",
         "checkout_commit": "checkout commit", "checkout_source": "checkout source"}
RECORD = {
    "judge": marks.NAMES, "judge_text_sha256?": read.keyed_hash, "items_sha256": read.keyed_hash, "items": int,
    "runs?": [read.keyed_hash],  # the readers' records of the runs judged, by hash
    "marks": [{"id": reply_id, "mark?": marks.MARKS + marks.ACTION_MARKS + (marks.FAILED,), "by?": ("judge",),
               "reason?": (chain.NO_MARK,), "outcome?": ("judge error",),
               **{f"{key}?": int for key in chain.SESSION if key.startswith("judge_")},
               **{f"{key}?": read.number for key in chain.JUDGE_TIMES}}],
    "sessions_started?": {"judge": int}, "sessions_counted?": {"judge": int},
    **{key: value for key, value in chain.RUN.items() if key in (
        "judgings_repeated?", "left_by_command_line?", "provider_stops?", "last_provider_stop?", "route_stops?",
        "last_route_stop?", "subscription_login?", "abandoned?", "judge_model?", "judge_effort?", "program?")},
}


def file_items(path):
    """The items of a file, one JSON object a line, each checked; no other key is taken (a key of right marks, say)."""
    items = []
    for text in Path(path).read_text(encoding="utf-8").split("\n"):
        if text.strip():
            try:
                item = json.loads(text)
            except ValueError:
                raise RehearsalError("items: a line is not JSON") from None
            read.validate(item, ITEM, "items")
            items.append({**{key: item[key] for key in ("id", "question", "expected", "reply")},
                          "stale": item.get("stale", ""), "marks": list(SETS[item.get("marks", "marks")])})
    return items


def run_items(runs, cases_path):
    """The replies of runs that stopped after their readers, but those that code has marked; and each run's record's
    hash. A run that is invalid, unfinished, not of this case file or already judged by its own chain is refused."""
    cases, cases_sha = case_snapshot(cases_path)
    items, hashes = [], []
    for run in map(Path, runs):
        private = run / chain.PRIVATE
        if (private / "invalid.json").exists():
            raise RehearsalError("a run folder is marked invalid and cannot be judged")
        if not (run / chain.READERS_PUBLIC).exists():
            raise RehearsalError("a run folder holds no record of a run that stopped after its readers")
        record = read.load_public(run / chain.READERS_PUBLIC, chain.READERS_RUN)
        if not record["complete"] or record["cases_sha256"] != cases_sha:
            raise RehearsalError("a run is not complete or is not a run of this case file")
        pending, ids = {}, {}
        for row in record["cases"]:
            result = chain.load(private / chain.CASES / f"case-{row['case']}.json")
            lines = result["arms"] if isinstance(result, dict) else None
            if lines is None or {arm: line["entry"].get("outcome") for arm, line in lines.items()} != {
                    arm: entry.get("outcome") for arm, entry in row["arms"].items()}:
                raise RehearsalError("a run's private replies do not match its record")
            for arm, line in lines.items():
                if line["entry"].get("outcome") == "reply" and "mark" not in line["entry"]:
                    pending[row["case"], arm], ids[row["case"], arm] = line["reply"], line["id"]
        items += marks.judge_items(pending, cases, ids)
        hashes.append(sha256((run / chain.READERS_PUBLIC).read_bytes()).hexdigest())
    marks.BLIND.shuffle(items)  # no run's replies stand together
    return items, hashes


@reader.INTERRUPTS.counted()
def judge_folder(out, items, judge, runs=None):
    """Every item to the judge once, into ``out``; the same call continues a stopped judging, pays only what is left
    and tries a failed judging once more. Returns the public record."""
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
                  **({"runs": runs} if runs else {}),
                  **({"judge_text_sha256": sha256(text.encode()).hexdigest()} if text else {}),
                  "marks": [{"id": i, **chain.judged_usage(judged[i]), **chain.judged_mark(judged[i])} for i in sorted(ids)],
                  "judgings_repeated": 0, **chain.audit_of(private)}
        if getattr(judge, "session_judge", False):
            record.update(subscription_login=chain.subscribed([judge]),
                          sessions_started={"judge": chain.load(private / chain.SESSIONS, {}).get("judge", 0)},
                          sessions_counted={"judge": chain.judge_sessions(judged)})
        if (private / "abandoned.json").exists():
            record["abandoned"] = chain.abandoned_record(private)
        chain.publish(out, PUBLIC, record, RECORD)
    return record
