"""The check between the readers and the judge: made from the readers' records and prompts, before any mark exists. Its
record is what lets ``judge`` start on runs. A condition that fails names no reply; the cause is repaired and the whole
block runs again, with a new seed, which is no second look."""

import json
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

from bench.instruments.exact_rerun_rehearsal import read
from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError, private_file

from . import asof, cases, chain, claude_route, judging, prompt, reader

COMPARED = ("A", "S")
READINGS = {"new": 3, "old": 1}  # how often A and S answer a case, by its set; every other set-up answers it once
MOST_FAILED, MOST_APART, MOST_LATE = Fraction(5, 100), Fraction(3, 100), Fraction(5, 100)
JUDGES = tuple({"judge": "claude-p", "judge_model": model, "judge_effort": effort}  # of the rules: the judge, the second
               for model, effort in claude_route.CHOICES["judge"])
SEARCHING = ("A", "V")  # the set-ups with the product's own searches, which can end at their time limit
READER, APART = ({"reader": "claude-p", "reader_model": model, "reader_effort": effort}
                 for model, effort in claude_route.CHOICES["reader"])  # of the blocks; of the readings shown apart
PINNED = (*judging.SHARED, "moment_hashes", "reader_setting")
CONDITIONS = ("the same pins in every run", "every run has its own seed", "the list of left-out cases fits the runs",
              "every run used its named model and effort", "every session's own stream names that model",
              "every case has its readings", "a case and set-up has the same prompt in every run",
              "every prompt gives the date of T", "few sessions failed in A and S, and alike",
              "few sessions of A and V hold a search that ended at its time limit",
              "one run of all cases and two of A and S on the new ones, nothing else",
              "every session of V had its vectors, and its recalls searched by meaning")
SESSIONS = {f"{arm}?": {"ran": int, "failed": int, "with_a_search_out_of_time": int, "shortfalls": chain.SHORT,
                          "searched_by_meaning?": int, "without_vectors?": int}  # the last two: of V alone
            for arm in prompt.SETUPS}
RECORD = {"passed": bool, "conditions": [{"condition": CONDITIONS, "passed": bool}],
          "differing_pins": [PINNED], "sessions": SESSIONS, "sessions_apart": SESSIONS,
          "controls_naming_another_date": int, "runs": [read.keyed_hash], "apart": [read.keyed_hash],
          "private": [read.keyed_hash],  # of each of these runs, in this order, the private files that were read here
          "cases_sha256": read.keyed_hash, "left_out_sha256": read.keyed_hash, "page_sha256": read.keyed_hash,
          "judge_text_sha256": read.keyed_hash, "sheet_seed": int,  # fixed here, before any mark: the judge's text, the draw
          "replaced": [read.keyed_hash], "second_look": bool,  # blocks run again; a judging of any of these runs began before
          "other_code": bool,  # this check ran on other code than the readers: no verdict without a reason
          "checkout_commit": lambda v: v is None or isinstance(v, str), "checkout_source": read.keyed_hash}


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def streams_name(run, record, held, model):
    """Every session's own stream, read again apart from the run: the one its private line names, no other session's, has
    a first message unless the session failed (it may have ended before it), and no message of another model is in any."""
    first = Counter()
    for path in (Path(run) / chain.PRIVATE / "route").glob("stream-*.jsonl"):
        for line in path.read_bytes().split(b"\n"):
            event = claude_route.read_event(line) if line.strip() else None
            if event is None:
                continue
            if event.get("type") == "system" and event.get("subtype") == "init":
                if event.get("model") != model:
                    return False
                first[path.name] += 1
            if claude_route.other_model(event, model):
                return False
    controls = chain.load(Path(run) / chain.PRIVATE / chain.CONTROL, {})
    if record.get("control", []) != [controls[arm]["entry"] for arm in record["arms"] if arm in controls]:
        return False
    named = [line.get("stream") for line in [*(line for lines in held.values() for line in lines.values()), *controls.values()]
             if "outcome" in line["entry"] and not failed(line["entry"])]
    return 0 < len(named) == len(set(named)) and all(first[name] for name in named)


def failed(entry):
    """The session gave no answer that counts; a prompt that could not be built is one of these."""
    return entry["outcome"] not in ("reply", "call limit", "room used up", "tried call")


def sessions_of(loaded):
    """({set-up: its counts}, {(case, set-up): its sessions}) of some runs."""
    found, readings = {}, Counter()
    for record, *_ in loaded:
        for row in record["cases"]:
            for arm, entry in row["arms"].items():
                if "outcome" in entry:
                    readings[row["case"], arm] += 1
                    count = found.setdefault(arm, {"ran": 0, "failed": 0, "with_a_search_out_of_time": 0, "shortfalls": {}})
                    count["ran"] += 1
                    count["failed"] += failed(entry)
                    count["with_a_search_out_of_time"] += entry.get("tool_timeouts", 0) > 0
                    if prompt.SETUPS[arm].vectors:  # silence is no proof, also of a failed session; a prompt not built had none
                        for key, true in (("searched_by_meaning", entry.get("searches_by_meaning", 0) > 0), (
                                "without_vectors", entry.get("without_vectors") != 0 and entry.get("reason") != prompt.BROKEN)):
                            count[key] = count.get(key, 0) + true
                    for reason, n in entry.get("shortfalls", {}).items():
                        count["shortfalls"][reason] = count["shortfalls"].get(reason, 0) + n
    return found, readings


def rules_blocks(blocks, apart=()):
    """The runs are the three blocks of the rules, whatever their order: one of all cases, two of A and S on the new ones.
    A fourth (a faulty block beside its repeat, say) is none of the test. ``apart``: at most one, of A and S on the new."""
    pair, first = {*COMPARED}, {*COMPARED, "V", "G"}
    every = [record for record in blocks if record["cases_run"] == "all" and pair <= set(record["arms"]) <= first]
    new = [record for record in blocks if record["cases_run"] == "new" and set(record["arms"]) == pair]
    return (len(blocks), len(every), len(new)) == (3, 1, 2) and len(apart) <= 1 and all(
        record["cases_run"] == "new" and set(record["arms"]) == pair for record in apart)


def like(first, now, *, another_reader=False):
    """Refuse a block before its readers are paid when what the runs of a test share is not what the ``first`` block's
    record says (a command line that updated itself, another checkout), or when it has the first one's seed. ``now``: the
    same fields of the run about to start. ``another_reader``: it is the reading shown apart."""
    held = read.load_public(Path(first) / chain.READERS_PUBLIC, chain.READERS_RUN)
    differing = [key for key in (*judging.SHARED, *(() if another_reader else judging.OF_READER))
                 if now.get(key) != held.get(key)]
    if differing:
        raise RehearsalError(f"this run would differ from the test's first in {', '.join(differing)}; no reader was asked")
    if now["seed"] == held["seed"]:
        raise RehearsalError("this run would have the seed of the test's first; no reader was asked")


def few(sessions):
    """(few and alike failed in A and S, few searches out of time in A and V)."""
    def part(arm, key):
        return Fraction(sessions[arm][key], sessions[arm]["ran"])
    if not all(arm in sessions for arm in COMPARED):
        return False, False
    shares = [part(arm, "failed") for arm in COMPARED]
    return max(shares) <= MOST_FAILED and abs(shares[0] - shares[1]) <= MOST_APART, all(
        part(arm, "with_a_search_out_of_time") <= MOST_LATE for arm in SEARCHING if arm in sessions)


def by_meaning(sessions):
    """V, where it ran, had its vectors in every session, and some of them searched. A session whose reader asked recall
    nothing is no fault of V; how many did stands in the record."""
    return "V" not in sessions or sessions["V"]["without_vectors"] == 0 < sessions["V"]["searched_by_meaning"]


def judging_fits(given, wanted, judges):
    """Refuse a judging that is not of this test: ``given`` says what judges, by the fields of its record; ``wanted`` is what
    the check fixed (its text) and what the readers ran on (the program)."""
    if not any(all(given.get(key) == value for key, value in judge.items()) for judge in judges):
        raise RehearsalError("the judging is not one of the judge the rules name")
    if given.get("judge_text_sha256") != wanted["judge_text_sha256"]:
        raise RehearsalError("the judge's text is not the one the check fixed (--judge-text)")
    if given.get("program") != wanted["program"]:
        raise RehearsalError("the judge's program is not the readers' own")


def old_block(run):
    """(hash, seed) of a block that was run again: of its record, or of its state where it never had one."""
    path = next((path for path in (Path(run) / chain.READERS_PUBLIC, Path(run) / chain.PRIVATE / chain.STATE) if path.exists()), None)
    if path is None or type(seed := (chain.load(path) or {}).get("seed")) is not int:
        raise RehearsalError("a replaced block is no run")
    return digest(path), seed


def check(runs, apart, cases_path, list_path, out, *, page, judge_text, sheet_seed, replaced=(), expected=(READER, APART)):
    """Every condition over the blocks (``runs``) and the readings shown apart; the record, written to ``out``. It also
    fixes, before any mark, what the later steps must use: the page, the judge's text, the seed of the blind sheet.
    ``replaced``: the blocks that were run again; their seeds are used up."""
    asof.refuse_output(out)
    if type(sheet_seed) is not int or not judge_text:
        raise RehearsalError("a check names the judge's text and the seed of the blind sheet")
    before = [old_block(run) for run in replaced]
    whole, cases_sha = chain.case_snapshot(cases_path)
    listed = read.load_public(Path(list_path), cases.LIST)
    folders = [*runs, *apart]
    loaded = [judging.whole_run(run, cases_sha) for run in folders]
    if not runs or len({sha for *_, sha in loaded} | {sha for sha, _ in before}) != len(loaded) + len(before):
        raise RehearsalError("a check names its runs, each once")
    blocks = loaded[:len(runs)]
    pins = [{**{key: record.get(key) for key in judging.SHARED},
             "moment_hashes": chain.load(Path(run) / chain.PRIVATE / chain.STATE, {}).get("moment_hashes")}
            for run, (record, *_) in zip(folders, loaded)]
    for pin, (record, *_) in zip(pins, blocks):  # of the blocks alone: the reader shown apart is another one
        pin["reader_setting"] = record.get("reader_setting")
    differing = [key for key in PINNED if any(pin[key] != pins[0][key] for pin in pins if key in pin)]
    fits = len(listed["cases"]) == len(whole) and all(listed[key] == pins[0][key] for key in cases.PINS)
    by_number = {entry["case"]: entry for entry in listed["cases"]} if fits else {}
    named, streamed, same_prompt, dated, control = True, True, {}, True, 0
    for n, (record, held, _) in enumerate(loaded):
        wanted = expected[n >= len(runs)]
        named &= all(record.get(key) == wanted.get(key) for key in ("reader", "reader_model", "reader_effort"))
        if record["reader"] == "claude-p":
            streamed &= streams_name(folders[n], record, held, wanted["reader_model"])
        control += sum(entry.get("date") != "the date of T" for entry in record.get("control", []))
        for row in record["cases"]:
            entry = by_number.get(row["case"], {})
            fits &= bool(entry) and (row.get("reason") == prompt.BROKEN or all(
                row.get(key) == entry.get(key) for key in ("reason", "tail_left", "summaries_left")))
            for arm, line in held[row["case"]].items():
                if "prompt" in line:
                    same_prompt.setdefault((row["case"], arm), set()).add(json.dumps(line["prompt"], sort_keys=True))
                    day = prompt.TODAY.format(date=prompt.day_of(entry["t_time"])) if "t_time" in entry else None
                    dated &= day is not None and line["prompt"]["system"].count(day) == 1 and \
                        line["prompt"]["system"].count("Today's date is") == 1
    sessions, readings = sessions_of(blocks)
    # A case and set-up that a rule refused has no session in any run; every other one has exactly its number.
    refused = {(i, arm) for record, held, _ in loaded for i, arm, _, fate in judging.fates(record, held) if fate == "left_out"}
    complete = all("set" in case for case in whole) and all(readings[i, arm] == (
        0 if (i, arm) in refused else READINGS[case.get("set", "old")] if arm in COMPARED else 1)
        for i, case in enumerate(whole) for arm in {*COMPARED, *sessions})
    alike, in_time = few(sessions)
    held_ = (not differing, len({record["seed"] for record, *_ in loaded}) == len(loaded) and not {
        record["seed"] for record, *_ in loaded} & {seed for _, seed in before}, fits, named, streamed,
             complete, all(len(found) == 1 for found in same_prompt.values()), dated, alike, in_time,
             rules_blocks([record for record, *_ in blocks], [record for record, *_ in loaded[len(runs):]]),
             by_meaning(sessions))
    record = {"passed": all(held_), "conditions": [{"condition": name, "passed": passed}
                                                   for name, passed in zip(CONDITIONS, held_, strict=True)],
              "differing_pins": differing, "sessions": sessions, "sessions_apart": sessions_of(loaded[len(runs):])[0],
              "controls_naming_another_date": control,
              "runs": [sha for *_, sha in blocks], "apart": [sha for *_, sha in loaded[len(runs):]],
              "private": [judging.private_sha(run) for run in folders],
              "cases_sha256": cases_sha, "left_out_sha256": digest(list_path),
              "page_sha256": digest(page), "judge_text_sha256": sha256(judge_text.encode()).hexdigest(),
              "sheet_seed": sheet_seed, "replaced": [sha for sha, _ in before], "second_look": any(
                  (Path(run) / chain.PRIVATE / judging.BEGAN).exists() for run in [*folders, *replaced]),
              "other_code": chain.checkout_source() != pins[0]["checkout_source"],
              "checkout_commit": chain.checkout_commit(), "checkout_source": chain.checkout_source()}
    read.validate(record, RECORD, "check record")
    with private_file(out) as stream:
        json.dump(record, stream, indent=1, sort_keys=True)
    return record


def passed_check(path, runs, cases_sha):
    """The check's record, when it passed for exactly these runs, as they still are, and this case file."""
    record = read.load_public(Path(path), RECORD)
    if not record["passed"] or not all(entry["passed"] for entry in record["conditions"]) or \
            [entry["condition"] for entry in record["conditions"]] != list(CONDITIONS):
        raise RehearsalError("the check before the judging did not pass")
    hashes, checked = [digest(Path(run) / chain.READERS_PUBLIC) for run in runs], record["runs"] + record["apart"]
    if sorted(hashes) != sorted(checked) or record["cases_sha256"] != cases_sha:
        raise RehearsalError("the check before the judging was made for other runs or another case file")
    if dict(zip(hashes, map(judging.private_sha, runs))) != dict(zip(checked, record["private"])):
        raise RehearsalError("a run's private files are not as the check read them")
    return record


def lines_of(record):
    """The record as text: conditions and counts."""
    lines = [f"{'passed' if entry['passed'] else 'FAILED'}: {entry['condition']}" for entry in record["conditions"]]
    for name, sessions in (("", record["sessions"]), (", shown apart", record["sessions_apart"])):
        for arm, n in sorted(sessions.items()):
            lines.append(f"{arm}{name}: {n['failed']} of {n['ran']} sessions failed; {n['with_a_search_out_of_time']} hold a "
                         f"search out of time; other shortfalls: "
                         + ("; ".join(f"{reason} {n['shortfalls'][reason]}" for reason in reader.SHORTFALLS
                                      if reason in n["shortfalls"]) or "none")
                         + (f"; {n['searched_by_meaning']} searched by meaning, {n['without_vectors']} had no vectors or did not show them"
                            if "without_vectors" in n else ""))
    if record["second_look"]:
        lines.append("SECOND LOOK: a judging of one of these blocks, or of one they replace, had begun")
    if record["other_code"]:
        lines.append("THE CODE CHANGED since the readers ran: no verdict without --accept-code-change and its reason")
    if record["differing_pins"]:
        lines.append(f"pins that differ: {', '.join(record['differing_pins'])}")
    lines.append(f"control questions answered with another date than T's, or none: {record['controls_naming_another_date']}")
    return "\n".join(lines) + "\n"
