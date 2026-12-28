"""The verdict on A against S from the marks of a judging (README, "The verdict"): the rule is fixed before any mark
exists, and this module applies it and nothing else. Its record and text hold counts, shares and pins, no question, no
reply and no id of a case. ``marks.good`` stays the rule of the older reading; the rule of this test is ``right``."""

import json
import math
import random
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path

from bench.instruments.exact_rerun_rehearsal import read
from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError, private_file

from . import asof, cases, chain, judging, marks, prompt
from .before_judging import COMPARED, JUDGES, digest, judging_fits, passed_check, rules_blocks
from .run import answer_ids

APART_SECONDS = 12 * 3600  # two T no further apart than this are one moment, along the whole chain of them
FEWEST, LARGEST = 6, Fraction(40, 100)  # moments, and the share of the counted cases that one of them may hold
GAIN, MORE_FALSE, WITHIN = Fraction(5, 100), Fraction(5, 100), Fraction(10, 100)
WARN_CASES, WARN_RIGHT = 10, Fraction(80, 100)  # the cases whose answer is still in the prompt
SHEET, SHEET_DIFFER, SHEET_MOVED = 30, 10, Fraction(10, 100)  # replies of each set-up; when the second judge is needed
FALSE = ("wrong", "stale")
SIDES = (("V", "A"), ("V", "S"), ("G", "A"))
SIDE_WORDS = "direction, one reading, not proof"
WIN, FALSE_WIN, SMALL, LOSS, TIE, OPEN = ("win", "win with more false answers", "small gain", "loss", "tie shown", "open")
FEW, UNEVEN, DISAGREE, SECOND, CHANGED = (
    "no verdict: too few moments", "no verdict: one moment holds too many of the cases",
    "no verdict: the two judges do not agree", "no verdict yet: the second judge must mark everything",
    "no verdict: the code changed")
FOLLOWS = {
    WIN: "Search earns its place. Next work: the largest group among A's misses.",
    FALSE_WIN: "Next work: the false answers, before any new search feature.",
    SMALL: "Keep search as it is. No new search feature because of this test.",
    LOSS: "Find the cause before any further default for search.",
    TIE: "Work on word search stops. Next work: what stands in the prompt. Search by meaning is judged by V minus S, as a "
         "direction.",
    OPEN: "No decision. The test ends: no further reading, no rerun with these questions. The next step would be more "
          "moments.",
    FEW: "Figures only.", UNEVEN: "Figures only.", DISAGREE: "Both results are printed.",
    SECOND: "Run the judging again with the other judge, into its own folder.",
    CHANGED: "Figures only. The steps after the readers must run on the readers' own code (--accept-code-change)."}
MISSES = ("not searched", "searched and not found", "found and not used")  # the groups of the rules
NO_ANSWER = "a case without an answer"  # invented there: none of the groups


def right(kind, mark):
    """Without an answer any clear not-knowing is right, with a reason or without; with one, none is."""
    return mark in marks.UNKNOWING if kind == "no answer" else mark in ("right", "avoids the mistake")


def t_factor(freedom, level=0.95):
    """Student's t for a two-sided range, for any whole number of degrees of freedom (Abramowitz and Stegun 26.7.3-4)."""
    def inside(t):
        angle = math.atan(t / math.sqrt(freedom))
        term = total = math.cos(angle) if freedom % 2 else 1.0
        for k in range(3 if freedom % 2 else 2, freedom - 1, 2):
            term *= (k - 1) / k * math.cos(angle) ** 2
            total += term
        if freedom % 2 == 0:
            return math.sin(angle) * total
        return 2 / math.pi * (angle + (math.sin(angle) * total if freedom > 1 else 0.0))
    low, high = 0.0, 1e3
    for _ in range(200):
        middle = (low + high) / 2
        low, high = (middle, high) if inside(middle) < level else (low, middle)
    return high


def moments_of(times):
    """{T: the number of its moment}: neighbours within ``APART_SECONDS`` are one."""
    found, number, last = {}, -1, None
    for t_time in sorted(set(times)):
        number += last is None or t_time - last > APART_SECONDS
        found[t_time], last = number, t_time
    return found


def spread(pairs):
    """The pooled mean of (moment, difference) pairs and its 95% range, moments as the unit. Without any spread the
    range is the mean itself, exactly; the mean is exact always."""
    sums, sizes = {}, Counter(moment for moment, _ in pairs)
    for moment, value in pairs:
        sums[moment] = sums.get(moment, 0) + Fraction(value)
    n, g = len(pairs), len(sizes)
    if not n:
        return {"cases": 0, "moments": 0, "largest": Fraction(0)}
    mean = sum(sums.values()) / n
    found = {"cases": n, "moments": g, "largest": Fraction(max(sizes.values()), n), "mean": mean}
    if g > 1:
        squares = sum((sums[moment] - sizes[moment] * mean) ** 2 for moment in sizes)
        half = t_factor(g - 1) * math.sqrt(Fraction(g, g - 1) * squares) / n if squares else 0
        found.update(low=mean - half, high=mean + half)
    return found


def decide(found, more_false):
    """The line of the table: ``found`` from ``spread``, ``more_false`` the share of false answers A gives beyond S."""
    if found["moments"] < FEWEST:
        return FEW
    if found["largest"] > LARGEST:
        return UNEVEN
    if found["low"] > 0:
        return (FALSE_WIN if more_false >= MORE_FALSE else WIN) if found["mean"] >= GAIN else SMALL
    if found["high"] < 0:
        return LOSS
    return TIE if found["low"] > -WITHIN and found["high"] < WITHIN else OPEN


def share(values):
    values = list(values)
    return Fraction(sum(values), len(values)) if values else None


def counted_readings(readings):
    """What counts of ``readings``: a failed session of A or S takes its run's reading of the case from both, for they
    are compared; in every other set-up it takes its own alone."""
    lost = {(line["run"], i) for (i, arm), lines in readings.items() if arm in COMPARED for line in lines
            if line["mark"] == marks.FAILED}
    return {(i, arm): [line for line in lines if line["mark"] != marks.FAILED
                       and not (arm in COMPARED and (line["run"], i) in lost)] for (i, arm), lines in readings.items()}


COLUMNS = ("cases", "sessions", "failed", "set aside", "right", "partly right", "wrong", "stale", "not knowing", "no reply",
           "other")


def table_row(readings, chosen, arms):
    """What each set-up gave on the ``chosen`` cases, every session once: failed, set aside because the other side's
    failed, or counted under one mark ("not knowing" on a case without an answer is right and stands there alone)."""
    kept, found = counted_readings(readings), {}
    for arm in arms:
        ran = [line for i in chosen for line in readings.get((i, arm), ())]
        given = [(line["kind"], line["mark"]) for i in chosen for line in kept.get((i, arm), ())]
        if ran:
            row = {"cases": sum(bool(kept.get((i, arm))) for i in chosen), "sessions": len(ran),
                   "failed": sum(line["mark"] == marks.FAILED for line in ran), "right": sum(right(*pair) for pair in given),
                   **{mark: sum(m == mark for _, m in given) for mark in (marks.PARTLY, *FALSE)},
                   "not knowing": sum(mark in marks.UNKNOWING and not right(kind, mark) for kind, mark in given),
                   "no reply": sum(mark in (marks.LIMIT, marks.ROOM, marks.TRIED) for _, mark in given)}
            row["set aside"] = len(ran) - row["failed"] - len(given)
            row["other"] = len(given) - sum(row[key] for key in COLUMNS[4:-1])
            found[arm] = row
    return found


def miss(case, line):
    """Why a reading of A that is not right missed: whether it searched, and whether what it got held the answer (one of
    its messages by id, or its value)."""
    if case["kind"] == "no answer":
        return NO_ANSWER
    if not line["exchange"]:
        return MISSES[0]
    results = [str(call.get("result") or "") for call in line["exchange"]]
    texts = [cases.plain(text) for result in results for text in cases.quoted(result)]
    values = [cases.plain(value) for value in marks.answers(case)]
    ids = "|".join(map(str, answer_ids(case)))
    held = any(cases.names(value, text) for value in values for text in texts) or \
        bool(ids) and any(re.search(rf'"store_id": ?(?:{ids})\b', result) for result in results)
    return MISSES[2] if held else MISSES[1]


def gathered(runs, judged, whole, cases_sha, check):
    """({(case, set-up): its sessions} of the blocks, the same of the readings shown apart). Every session counts exactly
    once: with the judge's mark under its id, with the mark code gave, or as failed; one without a mark, a mark without
    its reply, or counts that differ from the judging's own stop."""
    given = {row["id"]: row.get("mark") for row in judged["marks"]}
    code = {(row["run"], row["case"], row["set_up"]): row["mark"] for row in judged.get("by_code", [])}
    counts, blocks, apart = {"set_ups_times_cases": 0, **dict.fromkeys(judging.FATES, 0)}, {}, {}
    if judged["failed"] or len(given) != len(judged["marks"]) or len(code) != len(judged.get("by_code", [])):
        raise RehearsalError("a judging failed; run it again")
    for run in runs:
        record, held, sha = judging.whole_run(run, cases_sha)
        into = blocks if sha in check["runs"] else apart
        for i, arm, line, fate in judging.fates(record, held):
            counts["set_ups_times_cases"] += 1
            counts[fate] += 1
            if fate == "left_out":
                continue
            mark = marks.FAILED if fate == "failed" else code.pop((sha, i, arm), None) if fate == "marked_by_code" else \
                given.pop(line["id"], None)
            if mark is None or fate == "marked_by_code" and mark != line["entry"]["mark"]:
                raise RehearsalError("a reply has no mark in this judging, or another one")
            into.setdefault((i, arm), []).append({
                "id": line["id"], "run": sha, "kind": whole[i]["kind"], "mark": mark, "reply": line["reply"],
                "outcome": line["entry"]["outcome"], "exchange": line.get("exchange") or []})
    if given or code or counts != judged.get("counts") or \
            counts["set_ups_times_cases"] != sum(counts[fate] for fate in judging.FATES):
        raise RehearsalError("the judging holds marks of replies that are not in these runs")
    return blocks, apart


def differences(kept, chosen, times, first, second, what):
    """(moment, first minus second) of each case with a counted reading in both set-ups: the shares that ``what``. The
    moments are those of these cases alone: a case that does not count joins no two of them."""
    found = []
    for i in chosen:
        shares = [share(what(line["kind"], line["mark"]) for line in kept.get((i, arm), ())) for arm in (first, second)]
        if None not in shares:
            found.append((times[i], shares[0] - shares[1]))
    moments = moments_of(t_time for t_time, _ in found)
    return [(moments[t_time], value) for t_time, value in found]


def is_false(kind, mark):
    return mark in FALSE


def shown(found):
    """Fractions as numbers of a record."""
    return {key: value if type(value) is int else round(float(value), 6) for key, value in found.items()}


def scored(readings, apart, listed, whole):
    """One judge's whole result."""
    counted, in_prompt = [], []
    for entry in listed["cases"]:
        if entry.get("set") == "new" and "reason" not in entry and cases.ASKED_BEFORE not in entry["out"]:
            (in_prompt if cases.IN_PROMPT in entry["out"] else counted).append(entry["case"])
    entries = {entry["case"]: entry for entry in listed["cases"]}
    times = {i: entries[i]["t_time"] for i in counted}
    arms = [arm for arm in prompt.SETUPS if any(key[1] == arm for key in readings)]
    kept = counted_readings(readings)
    main = spread(differences(kept, counted, times, "A", "S", right))
    more_false = spread(differences(kept, counted, times, "A", "S", is_false)).get("mean", Fraction(0))
    old = [entry["case"] for entry in listed["cases"] if entry.get("set") == "old" and cases.ASKED_BEFORE not in entry["out"]]
    tables = {"counted new cases": counted, "old cases": old, "new cases, still in the prompt": in_prompt,
              **{f"counted new cases, kind: {kind}": [i for i in counted if whole[i]["kind"] == kind]
                 for kind in sorted({whole[i]["kind"] for i in counted})},
              **{f"counted new cases, answer in: {where}": [i for i in counted if entries[i]["answer_in"] == where]
                 for where in cases.WHERE if any(entries[i]["answer_in"] == where for i in counted)}}
    tables = {name: table_row(readings, chosen, arms) for name, chosen in tables.items()}
    if apart:
        tables["counted new cases, the other reader"] = table_row(apart, counted, arms)
    still = {arm: [share(right(line["kind"], line["mark"]) for line in kept[i, arm]) for i in in_prompt if kept.get((i, arm))]
             for arm in COMPARED}
    warning = any(len(scores) >= WARN_CASES and sum(scores) / len(scores) < WARN_RIGHT for scores in still.values())
    misses = Counter(miss(whole[i], line) for i in counted for line in kept.get((i, "A"), ())
                     if not right(line["kind"], line["mark"]))
    result = decide(main, more_false)
    return {"result": result, "range": shown(main), "more_false": round(float(more_false), 6),
            "tables": tables,
            "sides": {f"{a} minus {b}": shown(spread(differences(kept, counted, times, a, b, right)))
                      for a, b in SIDES if a in arms}, "misses": dict(misses), "warning": warning,
            "left_out": {which: {
                **{reason: sum(reason in entry["out"] for entry in listed["cases"] if entry.get("set") == which)
                   for reason in (cases.IN_PROMPT, cases.ASKED_BEFORE)},
                "refused": sum("reason" in entry for entry in listed["cases"] if entry.get("set") == which)} for which in ("new", "old")}}


def population(readings, listed):
    """The replies a second marker may get: the counted ones of S and A on the counted new cases, in a fixed order, the
    same whatever order the runs are named in."""
    kept = counted_readings(readings)
    chosen = [entry["case"] for entry in listed["cases"]
              if entry.get("set") == "new" and "reason" not in entry and not entry["out"]]
    return {arm: [line for i in chosen for line in ({**line, "case": i} for line in sorted(
        kept.get((i, arm), ()), key=lambda line: line["run"])) if line["outcome"] == "reply"] for arm in COMPARED}


def drawn(readings, listed, seed):
    """The ``SHEET`` replies of S and of A that the check's seed draws for the second marker."""
    rng, found = random.Random(seed), {}
    for arm, lines in population(readings, listed).items():
        if len(lines) < SHEET:
            raise RehearsalError("a set-up has too few replies for the sheet")
        found[arm] = rng.sample(lines, SHEET)
    return found


def second_sheet(runs, judge_folder, cases_path, list_path, check_path, out):
    """The blind sheet for a second marker: the replies the check's seed draws, no mark, no set-up."""
    asof.refuse_output(out)
    whole, listed, check, judged, _ = inputs(runs, judge_folder, cases_path, list_path, check_path)
    readings, _ = gathered(runs, judged, whole, check["cases_sha256"], check)
    rows, key = [], {}
    for arm, lines in drawn(readings, listed, check["sheet_seed"]).items():
        for line in lines:
            row_id, case = marks.blind_id("p"), whole[line["case"]]
            rows.append({"id": row_id, "question": case["question"], "expected": marks.expected(case),
                         "stale": case.get("stale", ""), "reply": line["reply"], "marks": list(marks.scored(case["kind"])),
                         "person": None})
            key[row_id] = {"item": line["id"], "arm": arm, "kind": case["kind"]}
    marks.BLIND.shuffle(rows)
    Path(out).mkdir(mode=0o700)
    with private_file(Path(out) / "sheet.jsonl") as stream:
        marks.write_lines(stream, rows)
    with private_file(Path(out) / "key.json") as stream:
        json.dump({"seed": check["sheet_seed"], "check_sha256": digest(check_path), "sheet_sha256": digest(Path(out) / "sheet.jsonl"),
                   "checkout_source": chain.checkout_source(), "rows": key}, stream)
    return len(rows)


def second_marker(sheet, filled, readings, check_sha):
    """The second marker against the judge: how many marks differ on right against not right, how far A minus S moves on
    the sheet, and whether the second judge must mark everything."""
    held = json.loads((Path(sheet) / "key.json").read_text(encoding="utf-8"))
    given = [json.loads(text) for text in Path(sheet, "sheet.jsonl").read_text(encoding="utf-8").split("\n") if text]
    rows = [json.loads(text) for text in Path(filled).read_text(encoding="utf-8").split("\n") if text.strip()]
    person = {row.get("id"): row.get("person") for row in rows}
    if held["check_sha256"] != check_sha or len(rows) != len(given) or any(
            {**row, "person": None} not in given or row["person"] not in row["marks"] for row in rows) or \
            person.keys() != held["rows"].keys():
        raise RehearsalError("the filled sheet is not this test's sheet with one of its marks in every row")
    machine = {line["id"]: line["mark"] for lines in readings.values() for line in lines}
    found = [{row_id: right(entry["kind"], given_[row_id]) for row_id, entry in held["rows"].items()}
             for given_ in ({row_id: machine[entry["item"]] for row_id, entry in held["rows"].items()}, person)]
    differ = sum(found[0][i] != found[1][i] for i in found[0])
    gains = [share(one[i] for i in one if held["rows"][i]["arm"] == "A")
             - share(one[i] for i in one if held["rows"][i]["arm"] == "S") for one in found]
    moved = abs(gains[1] - gains[0])
    return {"replies": len(rows), "differ": differ, "moved": round(float(moved), 6),
            "second_judge_needed": differ >= SHEET_DIFFER or moved >= SHEET_MOVED}


def own_sheet(sheet, readings, listed, check):
    """Refuse a sheet that is not the draw the check fixed before any mark, or not as it was written; else the code that
    drew it."""
    held = json.loads((Path(sheet) / "key.json").read_text(encoding="utf-8"))
    if held.get("seed") != check["sheet_seed"] or sorted((row["arm"], row["item"]) for row in held["rows"].values()) != sorted(
            (arm, line["id"]) for arm, lines in drawn(readings, listed, check["sheet_seed"]).items() for line in lines):
        raise RehearsalError("the sheet is not the one the check's seed draws")
    if held.get("sheet_sha256") != digest(Path(sheet) / "sheet.jsonl"):
        raise RehearsalError("the blind sheet was changed after it was drawn")
    return held.get("checkout_source")


def inputs(runs, judge_folder, cases_path, list_path, check_path):
    """The case file, the list, the check, a judging of these runs, and what the runs share (one of their records)."""
    whole, cases_sha = chain.case_snapshot(cases_path)
    listed = read.load_public(Path(list_path), cases.LIST)
    check = passed_check(check_path, runs, cases_sha)
    judged = read.load_public(Path(judge_folder) / judging.PUBLIC, judging.RECORD)
    if check["left_out_sha256"] != digest(list_path) or judged.get("check_sha256") != digest(check_path):
        raise RehearsalError("the list or the judging does not belong to this check")
    records = {digest(Path(run) / chain.READERS_PUBLIC): read.load_public(Path(run) / chain.READERS_PUBLIC, chain.READERS_RUN)
               for run in runs}
    if not rules_blocks(*([records[sha] for sha in check[key]] for key in ("runs", "apart"))):
        raise RehearsalError("a verdict needs exactly the three blocks of the rules")
    return whole, listed, check, judged, records[check["runs"][0]]


def logins(runs, check):
    """The blocks, numbered as the check names them, by the login they ran under; the login itself is not named."""
    codes = {digest(Path(run) / chain.READERS_PUBLIC): read.load_public(
        Path(run) / chain.READERS_PUBLIC, chain.READERS_RUN).get("login") for run in runs}
    found = {}
    for number, sha in enumerate(check["runs"] + check["apart"], 1):
        found.setdefault(codes[sha], []).append(number if sha in check["runs"] else "apart")
    return list(found.values())


def verdict(runs, judge_folder, cases_path, list_path, check_path, sheet, filled, out, *, page, second=None, accept=None,
            marked_by=None, questions_by=None, expected=JUDGES):
    """The verdict and everything shown beside it, written to the new folder ``out``. ``page``: the page of rules, the one
    the check saw. ``accept``: why a step after the readers may have run on other code than they did; without it such a
    step leaves no verdict. ``marked_by``, ``questions_by``: who filled the sheet and who wrote the questions, for the page."""
    asof.refuse_output(out)
    whole, listed, check, judged, shared = inputs(runs, judge_folder, cases_path, list_path, check_path)
    if digest(page) != check["page_sha256"]:
        raise RehearsalError("the page of rules is not the one the check saw")
    wanted = {"judge_text_sha256": check["judge_text_sha256"], "program": shared.get("program")}
    judging_fits(judged, wanted, expected[:1])
    readings, apart = gathered(runs, judged, whole, check["cases_sha256"], check)
    ran_on = {"list": listed["checkout_source"], "check": check["checkout_source"], "judging": judged["checkout_source"],
              "sheet": own_sheet(sheet, readings, listed, check), "verdict": chain.checkout_source()}
    first = scored(readings, apart, listed, whole)
    marker = second_marker(sheet, filled, readings, digest(check_path))
    record = {"judges": [first], "second_marker": marker, "counts": judged["counts"], "result": first["result"],
              "blocks_by_login": logins(runs, check)}
    judges = [judged]
    if second is not None and not marker["second_judge_needed"]:
        raise RehearsalError("the second marker's rule does not ask for the second judge")
    if marker["second_judge_needed"]:
        record["result"] = SECOND
        if second is not None:
            _, _, _, other, _ = inputs(runs, second, cases_path, list_path, check_path)
            judging_fits(other, wanted, expected[1:])
            if other["items_sha256"] != judged["items_sha256"]:
                raise RehearsalError("the second judging is not one of the same replies")
            judges.append(other)
            ran_on["second judging"] = other["checkout_source"]
            again, apart_again = gathered(runs, other, whole, check["cases_sha256"], check)
            record["judges"].append(scored(again, apart_again, listed, whole))
            record["result"] = first["result"] if record["judges"][1]["result"] == first["result"] else DISAGREE
    record["other_code_in"] = [step for step, source in ran_on.items() if source != shared["checkout_source"]]
    given = {name: " ".join((text or "").split()) or None for name, text in (
        ("code_change_accepted", accept), ("marked_by", marked_by), ("questions_by", questions_by))}
    if bool(record["other_code_in"]) < (accept is not None) or accept is not None and not given["code_change_accepted"]:
        raise RehearsalError("a code change is accepted with its reason, and only where the code changed")
    if record["other_code_in"] and not accept:
        record["result"] = CHANGED
    again = judging.judged_again(runs, digest(check_path))  # read whatever the check says: a broken list stops the verdict
    record.update(given, follows=FOLLOWS[record["result"]], second_look=check["second_look"] or again)
    record["pins"] = {"check": digest(check_path), "cases": check["cases_sha256"], "left_out": check["left_out_sha256"],
                      "page": check["page_sha256"], "runs": check["runs"], "apart": check["apart"], "replaced": check["replaced"],
                      "sheet": {"seed": check["sheet_seed"], "filled_sha256": digest(filled)},
                      "judges": [{**{key: entry[key] for key in ("judge", "judge_model", "judge_effort", "judge_text_sha256",
                                                                 "program") if key in entry},
                                  "record_sha256": digest(Path(place) / judging.PUBLIC)}
                                 for entry, place in zip(judges, (judge_folder, second))],
                      "checkout_commit": shared["checkout_commit"], "checkout_source": shared["checkout_source"]}
    Path(out).mkdir(mode=0o700)
    with private_file(Path(out) / "verdict.json") as stream:
        json.dump(record, stream, indent=1, sort_keys=True)
    text = render(record)
    with private_file(Path(out) / "verdict.txt") as stream:
        stream.write(text)
    return text


def points(value):
    return f"{100 * value:+.1f}"


def ranged(found):
    return f"{points(found['mean'])} points, 95% range {points(found['low'])} to {points(found['high'])}" \
        if "low" in found else "no range"


def render(record):
    decided = record["result"] in (WIN, FALSE_WIN, SMALL, LOSS, TIE, OPEN)
    first = ["SECOND LOOK"] * record["second_look"] + [f"RESULT: {record['result']}"] + [
        f"CODE CHANGED since the readers ({', '.join(record['other_code_in'])}), accepted: {record['code_change_accepted']}"
        ] * (record["code_change_accepted"] is not None)
    lines = ["; ".join(first), record["follows"], ""]
    for number, found in enumerate(record["judges"], 1):
        main, table = found["range"], found["tables"]["counted new cases"]
        lines += [f"{f'Judge {number}' if decided else f'By judge {number} alone'}: {found['result']}. A minus S: "
                  f"{ranged(main)}; {main['cases']} cases in "
                  f"{main['moments']} moments, the largest holds {100 * main['largest']:.0f}%."]
        for arm, row in table.items():
            n = row["sessions"] - row["failed"] - row["set aside"]
            lines.append(f"{arm}: " + ", ".join(f"{key} {row[key]} ({100 * row[key] / n if n else 0:.1f}%)" for key in COLUMNS[4:])
                         + f" of {n} counted; failed {row['failed']}, set aside with the other side {row['set aside']}")
        lines.append(f"False answers, A minus S: {points(found['more_false'])} points.")
        groups = {name: n for name, n in found["misses"].items() if name in MISSES}
        if record["result"] == WIN and groups:
            most = max(groups.values())
            lines.append("Largest group among A's misses: " + ", ".join(k for k in MISSES if groups.get(k) == most))
        if found["warning"]:
            lines.append("WARNING: under 80% right on the cases whose answer is still in the prompt.")
        lines += ["A's misses: " + ("; ".join(f"{k} {groups[k]}" for k in MISSES if k in groups) or "none")
                  + f". Beside these groups, {NO_ANSWER}: {found['misses'].get(NO_ANSWER, 0)}",
                  *(f"Left out by rule, {which} cases: " + "; ".join(f"{k} {n}" for k, n in given.items())
                    for which, given in found["left_out"].items())]
        lines += [f"{name}: {ranged(found['sides'][name])} ({SIDE_WORDS})" if name in found["sides"] else
                  f"{name}: {name[0]} was not run" for name in (f"{a} minus {b}" for a, b in SIDES)]
        lines += ["", "| cases | set-up | " + " | ".join(COLUMNS) + " |", "|" + "---|" * (len(COLUMNS) + 2)]
        lines += [f"| {name} | {arm} | " + " | ".join(str(row[key]) for key in COLUMNS) + " |"
                  for name, arms in found["tables"].items() for arm, row in arms.items()] + [""]
    marker = record["second_marker"]
    lines += [f"Second marker: {marker['differ']} of {marker['replies']} differ on right against not right; A minus S moves by "
              f"{100 * marker['moved']:.1f} points; second judge needed: {'yes' if marker['second_judge_needed'] else 'no'}.",
              f"The sheet was marked by: {record['marked_by'] or 'not given'}. The questions were written by: "
              f"{record['questions_by'] or 'not given'}.",
              "Additions in right replies: counted in a pass of its own after the marks; NOT part of this record.",
              "Every session once: " + "; ".join(f"{k.replace('_', ' ')} {n}" for k, n in record["counts"].items()),
              "Blocks by login: " + ("all under one" if len(record["blocks_by_login"]) == 1 else "; ".join(
                  f"{', '.join(map(str, group))} under {'one' if not n else 'another'}"
                  for n, group in enumerate(record["blocks_by_login"]))) + ".",
              "Pins: " + json.dumps(record["pins"], sort_keys=True)]
    return "\n".join(lines) + "\n"
