"""Reading: for each arm against A, what flipped and what it cost, from the public record only. Ranges resample
whole moments with a fixed seed and are named ranges for planning. Nothing here says which arm to keep or how
large a full run must be; ``WORDS`` lists what the output may never hold."""

import random
from collections import Counter
from statistics import median

from .marks import FAILED, LIMIT, ROOM, TRIED, good

NO_REPLY = {FAILED, LIMIT, ROOM, TRIED}  # marks of a run that gave no reply


def ran(entry):
    """The arm ran for the case (it has a mark, or an outcome the judge could not mark); a refused arm did not."""
    return "mark" in entry or "outcome" in entry
from .prompt import ARMS

SEED, DRAWS = 20261219, 10_000
# Words of a verdict or of a size for a full run; the printed reading holds none of them (tested).
WORDS = ("verdict", "better", "worse", "winner", "wins", "beats", "superior", "inferior", "significant",
         "recommend", "adopt", "ship", "keep arm", "drop arm", "sample size", "power", "full run", "cases needed",
         "moments needed", "enough", "conclusive", "proves")
COSTS = ("requests", "input_tokens", "cached_tokens", "output_tokens", "tool_calls", "refused", "seconds")


def moment_range(pairs, seed=SEED, draws=DRAWS):
    """2.5 and 97.5 percentiles of (arm right minus A right) over cases, resampling whole moments.
    ``pairs`` maps a moment to its cases' (A good, arm good) pairs."""
    groups = [group for group in pairs.values() if group]
    if not groups:
        return None
    rng, values = random.Random(seed), []
    for _ in range(draws):
        chosen = [rng.choice(groups) for _ in groups]
        n = sum(len(group) for group in chosen)
        values.append(sum(int(b) - int(a) for group in chosen for a, b in group) / n)
    values.sort()
    return values[int(0.025 * draws)], values[min(draws - 1, int(0.975 * draws))]


def compare(record, arm):
    """Flips of ``arm`` against A by kind, the cases left out of the pair and why, and the moment range. A run
    that failed is no answer: the case leaves the pair on both sides, counted by the failure. A run that reached
    the call limit is an answer of its arm and stays in the pair."""
    flips, left, pairs = {}, Counter(), {}
    for case in record["cases"]:
        if "reason" in case:
            left[case["reason"]] += 1
            continue
        a, b = case["arms"].get("A", {}), case["arms"].get(arm, {})
        failed = [side for side in (a, b) if side.get("mark") == FAILED]
        if failed:
            left[f"the run failed ({failed[0]['outcome']})"] += 1
            continue
        if "mark" not in a or "mark" not in b:
            left[b.get("reason") or a.get("reason") or "not marked"] += 1
            continue
        pair = (good(case["kind"], a["mark"]), good(case["kind"], b["mark"]))
        row = flips.setdefault(case["kind"], Counter())
        row["paired"] += 1
        row["to arm"] += pair == (False, True)
        row["to A"] += pair == (True, False)
        row["limit A"] += a["mark"] == LIMIT
        row["limit arm"] += b["mark"] == LIMIT
        row["room A"] += a["mark"] == ROOM
        row["room arm"] += b["mark"] == ROOM
        pairs.setdefault(case["moment"], []).append(pair)
    return flips, left, moment_range(pairs)


def render(record, person=None):
    """The reading as text tables. ``person``: the person's sheet against the machine's marks, by who marked."""
    lines = [f"Reader route: {record['reader']}; judge route: {record['judge']}; token counter: {record['counter']}; "
             f"window {record['window']}, set aside for tool answers {record['answers']}, reserve for an arm's own "
             f"text {record.get('reserve', '-')}, cap on one tool answer {record.get('cap', '-')}.", ""]
    arms = record.get("arms") or list(ARMS)  # a record made before a run could choose has no list
    if arms != list(ARMS) or record.get("cases_run", "all") != "all":
        lines += [f"Set-ups asked: {', '.join(arms)}; cases asked: {record['cases_run']}.", ""]
    named = [f"{kind}: {record[f'{kind}_model']}, asked for {record[f'{kind}_effort']} effort"
             for kind in ("reader", "judge") if f"{kind}_effort" in record]
    if named:
        lines += ["; ".join(named).capitalize() + ".", ""]
    lines += ["| arm | kind | paired | right only under the arm | right only under A | no reply within the limit "
              "of calls (arm, A) | no reply within the room for tool answers (arm, A) |", "|---|---|---|---|---|---|---|"]
    lefts, ranges = {}, {}
    for arm in arms:
        if arm == "A":
            continue
        flips, left, span = compare(record, arm)
        lefts[arm], ranges[arm] = left, span
        for kind, row in sorted(flips.items()):
            lines.append(f"| {arm} | {kind} | {row['paired']} | {row['to arm']} | {row['to A']} | "
                         f"{row['limit arm']}, {row['limit A']} | {row['room arm']}, {row['room A']} |")
    lines += ["", "Range for planning, moments resampled (arm right minus A right, share of paired cases):", ""]
    lines += ["| arm | low | high |", "|---|---|---|"]
    for arm, span in ranges.items():
        lines.append(f"| {arm} | " + (" | ".join(f"{v:+.2f}" for v in span) if span else "none | none") + " |")
    lines += ["", "Cases out of each pair, by reason:", "", "| arm | reason | cases |", "|---|---|---|"]
    for arm, left in lefts.items():
        lines += [f"| {arm} | {reason} | {n} |" for reason, n in sorted(left.items())]
    # Only where both runs gave a reply with a valid mark: a failed run, one that ended at the limit of calls or of
    # room, or a reply the judge gave no valid mark is counted apart.
    both = [case for case in record["cases"] if all(ran(case["arms"].get(a, {})) for a in ("A", "A2"))]
    paired = [case for case in both if all("mark" in case["arms"][a] for a in ("A", "A2"))
              and not {case["arms"]["A"]["mark"], case["arms"]["A2"]["mark"]} & NO_REPLY]
    differ = sum(case["arms"]["A"]["mark"] != case["arms"]["A2"]["mark"] for case in paired)
    apart = len(both) - len(paired)
    if "S" in arms:  # it has no tool: a tried call is counted, one without a reply after it is an answer, not right
        asked = [case["arms"]["S"] for case in record["cases"] if "S" in case["arms"]]
        lines += ["", f"Set-up S: in {sum(bool(e.get('refused')) for e in asked)} cases a tool call was tried; "
                      f"{sum(e.get('mark') == TRIED for e in asked)} of them ended without a reply."]
    lines.append("")
    if paired:
        lines.append(f"The two runs of A: {differ} of {len(paired)} cases where both replied carry different marks; "
                     f"{apart} cases left out because a run failed, ended at a limit or has no valid mark.")
    else:
        lines.append(f"The two runs of A: no case where both replied; {apart} cases left out because a run failed, "
                     "ended at a limit or has no valid mark.")
    if person is None:
        lines.append("Judge and person: the person's sheet has not been read.")
    else:
        for by, (compared, disagree) in sorted(person.items()):
            lines.append(f"Person against {by}: {disagree} of {compared} marked rows differ.")
    lines += ["", "| arm | cases run | " + " | ".join(COSTS) + " | median seconds |",
              "|---|---|" + "---|" * (len(COSTS) + 1)]
    for arm in arms:
        runs = [case["arms"][arm] for case in record["cases"] if "requests" in case["arms"].get(arm, {})]
        sums = [round(sum(run[key] for run in runs), 3) for key in COSTS]
        middle = median(run["seconds"] for run in runs) if runs else 0
        lines.append(f"| {arm} | {len(runs)} | " + " | ".join(str(v) for v in sums) + f" | {middle} |")
    if record.get("control"):  # R9.1: which date each arm gave when asked only for today's date; not paired
        lines += ["", "Control case (today's date only, once for each arm that ran):", "",
                  "| arm | outcome | date given |", "|---|---|---|"]
        lines += [f"| {entry['arm']} | {entry['outcome']} | {entry.get('date', '-')} |" for entry in record["control"]]
    if record.get("left_by_command_line"):  # their list is private; the README says to remove them
        lines += ["", f"Left by the command line: {record['left_by_command_line']} sessions (listed privately)."]
    if "sessions_started" in record:  # R8: the provider's counts beside the harness's; R10.2, R10.3
        started, counted = record["sessions_started"], record["sessions_counted"]
        lines += ["", "Sessions (started, counted): " + "; ".join(f"{kind} {started[kind]}, {counted[kind]}"
                                                                   for kind in started) +
                  f"; subscription login: {'yes' if record.get('subscription_login') else 'no'}.", "",
                  "| arm | prompt tokens (harness) | first request (provider) | ratio | sessions with usage unknown "
                  "| replies quoting the working folder | replies naming a tool | sessions with a call outside the list "
                  "| judge input, cached, output tokens |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for arm in arms:
            runs = [case["arms"][arm] for case in record["cases"] if "sessions" in case["arms"].get(arm, {})]
            judged = [case["arms"][arm] for case in record["cases"] if arm in case["arms"]]  # any reader
            ours, theirs = (sum(run.get(key, 0) for run in runs) for key in ("prompt_tokens", "provider_prompt_tokens"))
            judge = ", ".join(str(sum(run.get(f"judge_{key}", 0) for run in judged))
                              for key in ("input_tokens", "cached_tokens", "output_tokens"))
            lines.append(f"| {arm} | {ours} | {theirs} | {theirs / ours:.2f} | " if ours else f"| {arm} | 0 | {theirs} | - | ")
            lines[-1] += (f"{sum(run.get('usage_unknown', 0) for run in runs)} | "
                          f"{sum(run.get('folder_quoted', 0) for run in runs)} | "
                          f"{sum(run.get('tool_named', 0) for run in runs)} | "
                          f"{sum(run.get('outside_list', 0) for run in runs)} | {judge} |")
    return "\n".join(lines) + "\n"
