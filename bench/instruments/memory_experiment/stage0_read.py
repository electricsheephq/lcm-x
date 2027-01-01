"""Read the public Stage 0 records, without opening a store."""

import json
import math
import random
from collections import Counter
from functools import lru_cache

from bench.instruments.exact_rerun_rehearsal import read
from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError

from . import stage0, stage0_arms

FOUND, MISS, PROMPT, UNKNOWN = "found", "not found", "in prompt", "not decided"
STATES = (FOUND, MISS, PROMPT, UNKNOWN)
REASONS = tuple(dict.fromkeys((*stage0_arms.REASONS, "missing", "bounded", "timeout", "absent")))
CUTS = (1, 3, 8, 20)
TARGETS = stage0_arms.TARGETS
TRIGGERS = stage0.ACTION["trigger"]
LOCAL = "Default install, local model. A strong result supports going on. A weak one says nothing certain about the hosted model and cannot stop its test."
SAME = "same question, two models; a list, not a ranking"
BUILT = "The product leaves out everything from the current conversation, so it can only show other conversations."
REMINDER = "plumbing only; it shows that a rule could be cited, not that the citing changes what the agent does."
COPIES = "A find by a stored copy of the wanted row counts as found here; the block as built may miss it."
GROUPS = "too narrow: turns of one group are alike"
UNGROUPED = "Turns of one group share one store, cut before the first of them. What was stored in between is hidden, so a grouped turn usually finds less and is silent more often. The counts say what happened here."
RULES = ("Choose the smallest floor 0.00 to 1.00 by 0.01 with 95% silent on HALF A; undecided counts as speaking.",
         "HALF B silence bars: 90% of turns or calls. Recall bars: 25 and 80 of 100 cases, rounded up.",
         "No-answer silence bar: 80 of 100 cases, rounded up. Vector recall p95 at most 2.0 seconds on this machine, searches cut by the time limit included; excludes hosted network time.",
         "Superseded is descriptive. Bars require five measured cases or five groups. Intervals use known found counts of measured, including undecided. Percentiles use nearest rank.")


def null_number(v):
    return v is None or read.number(v)


COUNT = {"found": int, "measured": int, "not measured": int, "in prompt": int, "not decided": int,
         "reasons": {reason + "?": int for reason in REASONS}, "interval": [null_number]}
PAIR = {"all": COUNT, "unflagged": COUNT}
BAR = {"k": int, "n": int, "verdict": ("reached", "not reached", UNKNOWN)}
STATS = {"n": int, "p50": null_number, "p95": null_number}
STATE = {"state": (*STATES, "not measured"), "reason?": REASONS}
CASE = {"case": int, "cohort": stage0.COHORTS, "flagged": bool, "trigger?": TRIGGERS,
        **{key + "?": STATE for key in ("silent", "speaks", "injected", *TARGETS)}, "tokens?": int}
CASE_COUNTS = {cohort + "?": {key + "?": PAIR for key in ("silent", "speaks", "injected", *TARGETS)} for cohort in stage0.COHORTS}
RANK = {"state": (*STATES, "not measured"), "reason?": REASONS,
        "message?": null_number, "summary?": null_number}
REACTIVE_CASE = {"case": int, "flagged": bool, "answer in prompt?": bool, **{arm: {key + "?": RANK for key in TARGETS} for arm in ("text", "vector")}}
CASE_TABLE = {"cases": [CASE], "counts": CASE_COUNTS}
GROUP = {"group": int, "silence": COUNT}
SENSITIVITY = {"floor": read.number, "silence": COUNT, "fact": PAIR}
FLOOR = {"floor": null_number, "choice?": COUNT}
INCOMPLETE = "HALF A is not complete: no floor is chosen"  # in a run that was cut short
REPLAY = {**FLOOR, "no floor?": (INCOMPLETE,), "silence?": COUNT, "bar?": BAR, "groups?": [GROUP], "group interval?": COUNT,
          "lowest middle highest?": [int], "interval note?": (GROUPS,), "speaking tokens?": STATS,
          "all tokens?": STATS, "seconds?": STATS, "replayed tokens?": {"closed": int, "open lower bound": int},
          "case table?": CASE_TABLE, "recall bars?": [BAR], "no answer bar?": BAR, "sensitivity?": [SENSITIVITY]}
PUBLIC = {"source": ("local", "voyage"), "partial?": stage0.PARTIAL["rebuilds"], "meaning?": (LOCAL,), "rules": [RULES], "split": {"seed": int, "A": [int], "B": [int]},
          "reactive": {**{arm: {kind: [PAIR] for kind in ("message", "summary", "either")} for arm in ("text", "vector")},
                       "cutoffs": [int], "paired": [{key: PAIR for key in ("both", "text only", "vector only", "neither")}],
                       "facts": [REACTIVE_CASE], "superseded": [REACTIVE_CASE], "seconds": STATS, "timeouts": int, "not timed": int, "time bar": ("reached", "not reached", UNKNOWN), "recall bars": [BAR]},
          "changed": REPLAY, "built?": {"note": (BUILT,), "injected": COUNT, "tokens": STATS, "reasons": {key + "?": int for key in stage0_arms.BLOCK["why"]},
                                      "case reasons": {key + "?": int for key in stage0_arms.BLOCK["why"]}, "case table": CASE_TABLE},
          "reminder": {**REPLAY, "note": (REMINDER,), "patterns?": stage0_arms.PUBLIC["rule_patterns?"],
                       "unavailable call lists": COUNT, "triggers?": {trigger + "?": CASE_COUNTS for trigger in TRIGGERS}},
          "ungrouped": {"note": (UNGROUPED,), **{key: COUNT for key in ("both", "grouped only", "alone only", "neither")}},
          "voyage?": {"note": (SAME,), "questions": [{"case": int, "target": TARGETS, "local": null_number, "hosted": null_number}]}}


@lru_cache(maxsize=2048)
def interval(k, n):
    def lower(k):
        if not k:
            return 0.0
        coefficients = [math.log(math.comb(n, i)) for i in range(k, n + 1)]
        lo, hi = 0.0, 1.0
        for _ in range(52):
            p = (lo + hi) / 2
            tail = math.fsum(math.exp(c + i * math.log(p) + (n - i) * math.log1p(-p))
                             for i, c in enumerate(coefficients, k))
            if tail < 0.025:
                lo = p
            else:
                hi = p
        return (lo + hi) / 2

    return [lower(k), 1 - lower(n - k)] if n else [None, None]


def count(states):
    values = Counter(states)
    if values.keys() - {*STATES, *REASONS}:
        raise RehearsalError("state unknown")  # it would be in no count
    reasons = {key: values[key] for key in REASONS if values[key]}
    k = values[FOUND]
    n = k + values[MISS] + values[UNKNOWN]
    return {"found": k, "measured": n, "not measured": sum(reasons.values()), "in prompt": values[PROMPT],
            "not decided": values[UNKNOWN], "reasons": reasons, "interval": interval(k, n)}


def pair(entries):
    return {"all": count(state for _, state in entries), "unflagged": count(state for case, state in entries if not case.get("touches_case"))}


def bar(tally, numerator, denominator, *, groups=None):
    n, found, unknown = (tally[key] for key in ("measured", "found", "not decided"))
    k = (n * numerator + denominator - 1) // denominator
    enough = (n if groups is None else groups) >= 5 and n > 0
    verdict = UNKNOWN if not enough or found < k <= found + unknown else "reached" if found >= k else "not reached"
    return dict(k=k, n=n, verdict=verdict)


def stats(values):
    values = sorted(values)
    return {"n": len(values), **{f"p{p}": values[math.ceil(p * len(values) / 100) - 1] if values else None for p in (50, 95)}}


def reason(*parts):
    for part in parts:
        if part is None:
            return "missing"
        if part.get("reason"):
            return part["reason"]
        if part.get("timeout") or part.get("why") == "timeout":
            return "timeout"
        if "bounded" in part.get("coverage", {}).values():
            return "bounded"
    return None


def timed(part):
    """Did this search run to its end or to its time limit? A cut search is not measured, but it was slow."""
    return bool(part) and ("timeout" in part and (part.get("reason") in (None, "scan_cut") or part["timeout"]))


def state(frame, row, measurement, target=None):
    refusal = reason(frame, row, measurement)
    if refusal:
        return refusal
    if row.get("absent", {}).get(target, 0):
        return "absent"
    if target and (target == "sources" and frame.get("out_of_prompt") is False or frame.get(target + "_in_tail", 0)
                   or target in frame.get("said_in_prompt", [])
                   or target in measurement.get("in_prompt", []) or target in row.get("changed", {}).get("in_prompt", [])):
        return PROMPT
    return None


def result(value):
    return {"state": value} if value in STATES else {"state": "not measured", "reason": value}


def measured(value):
    return value in (FOUND, MISS, UNKNOWN)


def rank(frame, row, arm, target, kind):
    part = row.get("reactive", {}).get(arm)
    refusal = state(frame, row, part, target)
    if refusal:
        return refusal, None
    ranks = part.get(kind + "_ranks", {})
    return (FOUND if ranks[target] is not None else MISS, ranks[target]) if target in ranks else ("missing", None)


def hit_at(frame, row, arm, kind, cutoff):
    kinds = ("message", "summary") if kind == "either" else (kind,)
    hits = [rank(frame, row, arm, "sources", k) for k in kinds]
    return next((s for s, _ in hits if not measured(s)), None) or (FOUND if any(r is not None and r <= cutoff for _, r in hits) else MISS)


def by_prompt(f, r):
    """The asked recall is read against the prompt that holds the written question, what is pushed against the prompt
    that holds the turn's own text. Without a written question the two are one."""
    if r.get("reactive", {}).get("query") != "question":
        return (f, r), (f, r)
    asked = {k: v for k, v in r.items() if k not in ("reason", "changed")}  # both are about the turn's prompt
    turn = r.get("prompt") or {"reason": r.get("reason", "missing")}  # never the question's prompt in its place
    return (f, asked), ({**{k: v for k, v in f.items() if k + "?" not in stage0.FITTED}, **turn}, r)


def reactive(cases):
    facts = [(f, r) for f, r in cases if f["cohort"] == "fact"]
    table = {"cutoffs": list(CUTS), "paired": [], "facts": [], "superseded": []}
    for arm in ("text", "vector"):
        table[arm] = {kind: [pair([(f, hit_at(f, r, arm, kind, cutoff)) for f, r in facts]) for cutoff in CUTS]
                      for kind in ("message", "summary", "either")}
    for cutoff in CUTS:
        entries = [(f, hit_at(f, r, "text", "either", cutoff), hit_at(f, r, "vector", "either", cutoff)) for f, r in facts]
        table["paired"].append({key: pair([(f, next((s for s in (a, b) if not measured(s)), None)
                                               or (FOUND if (a, b) == shape else MISS)) for f, a, b in entries])
                                for key, shape in zip(("both", "text only", "vector only", "neither"),
                                                      ((FOUND, FOUND), (FOUND, MISS), (MISS, FOUND), (MISS, MISS)))})
    for f, r in cases:
        if f["cohort"] not in ("fact", "superseded"):
            continue
        entry = {"case": f["case"], "flagged": f.get("touches_case", False)}
        if f["cohort"] == "superseded" and "answer_in_prompt" in f:  # its words can stand in a summary, without the row
            entry["answer in prompt"] = f["answer_in_prompt"]
        for arm in ("text", "vector"):
            entry[arm] = {}
            for target in (("sources",) if f["cohort"] == "fact" else ("old", "new")):
                a, m = rank(f, r, arm, target, "message")
                b, s = rank(f, r, arm, target, "summary")
                entry[arm][target] = dict(result(a if not measured(a) else b if not measured(b) else FOUND if m or s else MISS), message=m, summary=s)
        table["facts" if f["cohort"] == "fact" else "superseded"].append(entry)
    asked = [r.get("reactive", {}).get("vector") for f, r in cases if f["cohort"] in ("fact", "superseded", "no_answer")]
    ran = [part for part in asked if timed(part)]  # also where the prompt was refused afterwards
    times = [part["seconds"] for part in ran]
    table["timeouts"], table["not timed"] = sum(part["timeout"] for part in ran), len(asked) - len(ran)
    table["seconds"] = stats(times)
    table["time bar"] = UNKNOWN if len(times) < 5 else "reached" if table["seconds"]["p95"] <= 2 else "not reached"
    table["recall bars"] = [bar(table["vector"]["either"][2]["all"], k, 100) for k in (25, 80)]
    return table


def eligible_items(part, floor, reminder):
    eligible = [c for c in part["candidates"] if c["similarity"] >= floor and (not reminder or c.get("rule_like"))]
    pool = part["pool"]
    capped = sum(c["tokens"] for c in eligible[:3]) >= 500  # the list is full or ends at a known item: nothing beyond the pool gets in
    unsure = len(eligible) < 3 and not capped and pool["chunks"] == pool["limit"] and pool.get("lowest", floor) >= floor
    return eligible, unsure


def replay(frame, row, part, floor, *, reminder=False):
    refusal = reason(frame, row, part)
    if refusal or not {"candidates", "pool"} <= part.keys():
        return refusal or "missing", [], 0
    eligible, unsure = eligible_items(part, floor, reminder)
    items, tokens = [], 0
    for candidate in eligible[:3]:
        if tokens + candidate["tokens"] > 500:
            break
        items.append(candidate)
        tokens += candidate["tokens"]
    return (MISS if items else UNKNOWN if unsure else FOUND), items, tokens


def target_state(frame, row, part, items, floor, target, *, reminder=False):
    refusal = state(frame, row, part, target)
    if refusal:
        return refusal
    silence, _, _ = replay(frame, row, part, floor, reminder=reminder)
    if any(target in c.get("targets", []) for c in items):
        return FOUND
    if not measured(silence):
        return silence
    return UNKNOWN if eligible_items(part, floor, reminder)[1] else MISS


def choose(units, reminder):
    for step in range(101):
        floor = step / 100
        states = [replay(f, r, p, floor, reminder=reminder)[0] for f, r, p in units]
        n = sum(measured(s) for s in states)
        if n and states.count(FOUND) * 100 >= 95 * n:
            return {"floor": floor, "choice": count(states)}
    return {"floor": None, "choice": count(states)}


def aggregate(states, *, speaking=False):
    positive, negative = (MISS, FOUND) if speaking else (FOUND, MISS)
    for value in (PROMPT, positive):
        if value in states:
            return value
    return next((s for s in states if not measured(s)), UNKNOWN if UNKNOWN in states else negative if states else "missing")


def case_table(cases, arm, floor=None):
    details, counts = [], {}
    for f, r in cases:
        cohort = f["cohort"]
        targets = {"fact": ("sources",), "superseded": ("old", "new"), "no_answer": (),
                   "action": ("rule",), "correct_action": ("rule",)}[cohort]
        if arm == "reminder" and cohort not in ("action", "correct_action"):
            continue
        if arm == "changed" and cohort in ("action", "correct_action"):
            continue
        if arm == "reminder":
            parts = [dict(call.get("result", {}), **({"reason": call["reason"]} if "reason" in call else {})) or None
                     for call in r.get("reminders", [])] or [None]
            targets = ("rule",) if cohort == "action" else ()
        else:
            parts = [r.get("block" if arm == "built" else arm)]
        scores, tokens = {}, []
        for p in parts:
            if arm == "built":
                refusal = reason(f, r, p)
                silence = refusal or (MISS if p["injected"] else FOUND)
                items, t = [], p["tokens"] if not refusal else 0
            else:
                silence, items, t = replay(f, r, p, floor, reminder=arm == "reminder")
            scores.setdefault("silent", []).append(silence)
            if measured(silence):
                tokens.append(t)
            for target in targets:
                if arm == "built":
                    value = state(f, r, p, target) or (("missing" if target not in p["hit_ranks"] else
                                                       FOUND if p["hit_ranks"][target] is not None else MISS))
                else:
                    value = target_state(f, r, p, items, floor, target, reminder=arm == "reminder")
                scores.setdefault(target, []).append(value)
        entry = dict(case=f["case"], cohort=cohort, flagged=f.get("touches_case", False))
        if "trigger" in r:
            entry["trigger"] = r["trigger"]
        for key, values in scores.items():
            value = aggregate(values, speaking=key == "silent")
            if key == "silent" and (arm == "built" or cohort == "correct_action"):
                key = "injected" if arm == "built" else "speaks"
                value = {FOUND: MISS, MISS: FOUND}.get(value, value)
            entry[key] = result(value)
            counts.setdefault(cohort, {}).setdefault(key, []).append((f, value))
        if tokens:
            entry["tokens"] = sum(tokens)
        details.append(entry)
    return {"cases": details, "counts": {c: {key: pair(entries) for key, entries in metrics.items()} for c, metrics in counts.items()}}


def calls(row):
    return [call.get("result") if "reason" not in call else {"reason": call["reason"]} for call in row.get("reminders", [])]


def reading(record, seed, hosted=None):
    arms = record["arms"]
    rows = arms["rows"]
    moments = {m["turn"]: m for m in record["moments"]}
    def frame(f):
        return {**f, **({"reason": moments[f["moment"]]["reason"]} if "reason" in moments.get(f["moment"], {}) else {})}
    indexed = {r["case"]: r for r in rows if "case" in r}
    pairs = [by_prompt(frame(f), indexed.get(f["case"], {})) for f in record["cases"]]
    asked, cases = [a for a, _ in pairs], [p for _, p in pairs]
    groups = {turn: g for g, turns in enumerate(record.get("sample", {}).get("groups", [])) for turn in turns}
    ordinary_rows = {r["turn"]: r for r in rows if "case" not in r and not r.get("ungrouped")}
    ordinary = [(frame(f), {"group": groups.get(f["turn"]), **ordinary_rows.get(f["turn"], {})}) for f in record["ordinary"]]
    if any(r["group"] is None for _, r in ordinary):
        raise RehearsalError("ordinary group missing")
    cut = record.get("rebuilds")
    # A record cut short is split as the whole one will be: over the plan's groups, not those that came first.
    numbers = sorted(set(groups.values()) if cut else {r["group"] for _, r in ordinary})
    a = sorted(random.Random(seed).sample(numbers, len(numbers) // 2))
    b = sorted(set(numbers) - set(a))

    def there(half):
        """Every group of it is rebuilt."""
        return cut is None or all(record["sample"]["groups"][g][0] in moments for g in half)

    out = {"source": arms["vectors"], "rules": list(RULES), "split": {"seed": seed, "A": a, "B": b}, "reactive": reactive(asked),
           **({"partial": cut} if cut else {})}
    if arms["vectors"] == "local":
        out["meaning"] = LOCAL
    for arm in ("changed", "reminder"):
        reminder = arm == "reminder"
        units = [(f, r, p) for f, r in ordinary for p in (calls(r) if reminder else [r.get(arm)])]
        table = out[arm] = {"note": REMINDER} if reminder else {}
        table.update(choose([u for u in units if u[1]["group"] in a], reminder) if there(a) else
                     {"floor": None, "choice": count([]), "no floor": INCOMPLETE})
        if reminder:
            table["unavailable call lists"] = count(reason(f, r) or "missing" for f, r in ordinary if "reminders" not in r)
            if "rule_patterns" in arms:
                table["patterns"] = arms["rule_patterns"]
        if table["floor"] is None:
            continue
        floor = table["floor"]
        tests = [(f, r, p) for f, r, p in units if r["group"] in b]
        outcomes = [(f, r, p, *replay(f, r, p, floor, reminder=reminder)) for f, r, p in tests]
        table["interval note"] = GROUPS
        table["silence"] = count(s for _, _, _, s, _, _ in outcomes)
        grouped = [dict(group=g, silence=count(s for _, r, _, s, _, _ in outcomes if r["group"] == g)) for g in b]
        table["groups"] = grouped
        ratios = [(g["silence"]["found"] / g["silence"]["measured"], g["group"]) for g in grouped if g["silence"]["measured"]]
        group_states = [FOUND if g["silence"]["found"] * 10 >= 9 * g["silence"]["measured"]
                        else UNKNOWN if (g["silence"]["found"] + g["silence"]["not decided"]) * 10 >= 9 * g["silence"]["measured"]
                        else MISS for g in grouped if g["silence"]["measured"]]
        table["group interval"] = count(group_states + ["missing"] * (len(grouped) - len(ratios)))
        table["lowest middle highest"] = [sorted(ratios)[i][1] for i in (0, len(ratios)//2, -1)] if ratios else []
        table["bar"] = bar(table["silence"], 90, 100, groups=len(ratios))
        table["speaking tokens"] = stats([t for _, _, _, s, _, t in outcomes if s == MISS])
        table["all tokens"] = stats([t for _, _, _, s, _, t in outcomes if measured(s)])
        table["seconds"] = stats([p["seconds"] for f, r, p, *_ in outcomes if not reason(f, r, {}) and timed(p)])
        table["replayed tokens"] = {name: sum(t * f["turns_until_compacted"] for f, _, _, s, _, t in outcomes if measured(s) and f["open"] == opened)
                                    for name, opened in (("closed", False), ("open lower bound", True))}
        table["case table"] = case_table(cases, arm, floor)
        if reminder:
            table["triggers"] = {trigger: case_table([(f, r) for f, r in cases if r.get("trigger") == trigger], arm, floor)["counts"] for trigger in TRIGGERS}
        else:
            counts = table["case table"]["counts"]
            fact = counts.get("fact", {}).get("sources", pair([]))["all"]
            table["recall bars"] = [bar(fact, k, 100) for k in (25, 80)]
            table["no answer bar"] = bar(counts.get("no_answer", {}).get("silent", pair([]))["all"], 80, 100)
            table["sensitivity"] = [dict(floor=g, silence=count(replay(f, r, p, g)[0] for f, r, p in tests),
                                         fact=case_table(cases, arm, g)["counts"].get("fact", {}).get("sources", pair([])))
                                    for g in (round(floor + d, 2) for d in (-.05, -.02, .02, .05)) if 0 <= g <= 1]
    if any("block" in row for row in rows):
        def silence_reasons(entries):
            return dict(Counter(p["why"] for f, r in entries if not reason(f, r, p := r.get("block")) and not p["injected"]))
        built = [(f, r, r.get("block")) for f, r in ordinary]
        out["built"] = {"note": BUILT, "injected": count(reason(f, r, p) or (FOUND if p["injected"] else MISS) for f, r, p in built),
                        "tokens": stats([p["tokens"] for f, r, p in built if not reason(f, r, p)]),
                        "reasons": silence_reasons(ordinary), "case reasons": silence_reasons(cases),
                        "case table": case_table(cases, "built")}
    floor = out["changed"]["floor"]
    paired = []
    by_turn = {f["turn"]: (f, r) for f, r in ordinary}
    if floor is not None:
        for r in rows:
            if r.get("ungrouped") and r["turn"] in by_turn:
                f, old = by_turn[r["turn"]]
                paired.append((replay(f, old, old.get("changed"), floor)[0], replay({}, r, r.get("changed"), floor)[0]))
    out["ungrouped"] = {"note": UNGROUPED, **{key: count(next((s for s in sorted((a, b), key=measured) if s != FOUND and s != MISS), None)
                                                       or (FOUND if (a, b) == shape else MISS) for a, b in paired)
                                             for key, shape in zip(("both", "grouped only", "alone only", "neither"),
                                                                   ((FOUND, FOUND), (FOUND, MISS), (MISS, FOUND), (MISS, MISS)))}}
    # No bar is decided before all its cases, or all its groups, are there.
    halves = [out["changed"], out["reminder"]]
    if cut and cut["done"] < cut["cases"]:
        out["reactive"]["time bar"] = UNKNOWN
        for part in (out["reactive"], *halves):
            for value in (*part.get("recall bars", ()), *([part["no answer bar"]] if "no answer bar" in part else ())):
                value["verdict"] = UNKNOWN
    for part in halves:
        if "bar" in part and not there(b):
            part["bar"]["verdict"] = UNKNOWN
    if hosted is not None:
        if not arms.get("cases_sha256") or arms["cases_sha256"] != hosted["arms"].get("cases_sha256"):
            raise RehearsalError("the two records are not from one case file")  # a case number alone names no question
        other = {r["case"]: r for r in hosted["arms"]["rows"] if "case" in r}
        frames = {f["case"]: f for f in hosted["cases"]}
        questions = []
        for f, r in asked:
            h, hf = other.get(f["case"], {}), frames.get(f["case"], {})
            if f["turn"] != hf.get("turn") or any(row.get("reactive", {}).get("query") != "question" for row in (r, h)):
                continue
            h = by_prompt(hf, h)[0][1]
            for target in {"fact": ("sources",), "superseded": ("old", "new")}.get(f["cohort"], ()):
                ranks = [[rank(base, row, "vector", target, kind) for kind in ("message", "summary")] for base, row in ((f, r), (hf, h))]
                if all(measured(s) for hits in ranks for s, _ in hits):
                    local, remote = [min((v for _, v in hits if v is not None), default=None) for hits in ranks]
                    questions.append(dict(case=f["case"], target=target, local=local, hosted=remote))
        out["voyage"] = {"note": SAME, "questions": questions}
    return out


def shown(tally):
    """One count as people read it; an interval only where something was measured."""
    text = f'{tally["found"]} of {tally["measured"]}'
    if tally["measured"]:
        text += " (95% interval {:.2f} to {:.2f})".format(*tally["interval"])
    for key in ("not decided", "in prompt", "not measured"):
        if tally[key]:
            text += f"; {key} {tally[key]}"
    return text + (" (" + ", ".join(f"{k} {n}" for k, n in tally["reasons"].items()) + ")" if tally["reasons"] else "")


def both(pair):
    return shown(pair["all"]) + ("" if pair["all"] == pair["unflagged"] else f' | without flagged cases: {shown(pair["unflagged"])}')


def barred(value, tally):
    return f'at least {value["k"]} of {value["n"]}: {value["verdict"]}. Read: {shown(tally)}'


def spread(value, digits=0):
    if not value["n"]:
        return "none measured"
    return "p50 {:.{d}f}, p95 {:.{d}f} (n {})".format(value["p50"], value["p95"], value["n"], d=digits)


def case_lines(table, cases):
    rows = [f"  {cohort}, {key}: {both(value)}" for cohort, metrics in table["counts"].items() for key, value in metrics.items()]
    for case in cases:
        states = [f'{key} {({FOUND: "yes", MISS: "no"} if key in ("silent", "speaks", "injected") else {}).get(v["state"], v["state"])}'
                  + (f' ({v["reason"]})' if "reason" in v else "") for key, v in case.items() if isinstance(v, dict)]
        rows.append(f'  case {case["case"]} {case["cohort"]}{" " + case["trigger"] if "trigger" in case else ""}'
                    f'{" [flagged]" if case["flagged"] else ""}: {", ".join(states)}' + (f', {case["tokens"]} tokens' if case.get("tokens") else ""))
    return rows


def replay_lines(table):
    if "no floor" in table:
        return [table["no floor"]]
    if table["floor"] is None:
        return [f'No floor from 0.00 to 1.00 is silent on 95% of HALF A: {shown(table["choice"])}. Nothing is read.']
    rows = [f'Floor {table["floor"]:.2f}, chosen on HALF A: silent {shown(table["choice"])}',
            f'Bar, HALF B silent: {barred(table["bar"], table["silence"])}, {GROUPS}',
            f'HALF B groups that are silent on at least 90%: {shown(table["group interval"])}',
            "HALF B by group (silent/measured): " + ", ".join(f'{g["group"]}: {g["silence"]["found"]}/{g["silence"]["measured"]}' for g in table["groups"]),
            f'Lowest, middle, highest group: {table["lowest middle highest"]}',
            f'Tokens when it speaks: {spread(table["speaking tokens"])}; over all: {spread(table["all tokens"])}; seconds: {spread(table["seconds"], 2)}',
            "Tokens times turns until compacted: {}; turns still open, a lower bound: {}".format(*table["replayed tokens"].values())]
    if "recall bars" in table:
        cases, none = table["case table"]["counts"], count([])
        fact, silent = (cases.get(cohort, {}).get(key, {}).get("all", none) for cohort, key in (("fact", "sources"), ("no_answer", "silent")))
        rows += [f'Bar, fact cases: {barred(b, fact)}' for b in table["recall bars"]] + [f'Bar, silent on no_answer cases: {barred(table["no answer bar"], silent)}']
        rows.append(COPIES)
        rows += [f'If the floor were {s["floor"]:.2f}: HALF B silent {shown(s["silence"])}; fact {shown(s["fact"]["all"])}' for s in table["sensitivity"]]
    return rows + case_lines(table["case table"], table["case table"]["cases"])


def text(data):
    rows = [f'Vectors: {data["source"]}', *([data["meaning"]] if "meaning" in data else []), "", "RULES, FIXED BEFORE ANY DATA", *data["rules"],
            f'Split seed {data["split"]["seed"]}. HALF A groups {data["split"]["A"]}. HALF B groups {data["split"]["B"]}']
    part = data["reactive"]
    rows += ["", "THE PRODUCT'S RECALL, fact cases, found within the first 1 | 3 | 8 | 20 hits"]
    for arm, name in (("text", "text only"), ("vector", "with vectors")):
        rows += [f"{name}, {kind}: " + " | ".join(f'{p["all"]["found"]} of {p["all"]["measured"]}' for p in part[arm][kind]) for kind in ("message", "summary", "either")]
        rows.append(f'{name}, either, first 8: {both(part[arm]["either"][2])}')
    rows += [f"Within {cut}: " + ", ".join(f'{key} {p["all"]["found"]}' for key, p in pairs.items()) for cut, pairs in zip(CUTS, part["paired"])]
    rows += [f'Bar, with vectors, first 8: {barred(b, part["vector"]["either"][2]["all"])}' for b in part["recall bars"]]
    rows.append(f'Bar, seconds at most 2.0 at p95: {part["time bar"]}. {spread(part["seconds"], 3)}; {part["timeouts"]} timed out; {part["not timed"]} not timed')
    for case in part["facts"] + part["superseded"]:
        rows.append(f'  case {case["case"]}{" [flagged]" if case["flagged"] else ""}: ' + "; ".join(
            f'{arm} {target} ' + (f'message {v["message"]}, summary {v["summary"]}' if measured(v["state"]) else v.get("reason", v["state"]))
            for arm in ("text", "vector") for target, v in case[arm].items())
            + ("; the prompt already held the new value's words" if case.get("answer in prompt") else ""))
    rows += ["", "THE PROPOSED BLOCK", *replay_lines(data["changed"])]
    if "built" in data:
        part = data["built"]
        table = part["case table"]
        rows += ["", "THE BLOCK AS BUILT", part["note"], f'Ordinary turns, injected: {shown(part["injected"])}; tokens: {spread(part["tokens"])}',
                 f'Why silent, ordinary turns: {part["reasons"]}; cases: {part["case reasons"]}. Below, only cases where it spoke.',
                 *case_lines(table, [c for c in table["cases"] if c["injected"]["state"] == FOUND])]
    part = data["reminder"]
    rows += ["", "THE REMINDER AT AN ACTION", part["note"], f'Ordinary turns whose calls could not be listed: {shown(part["unavailable call lists"])}',
             *([f'Rows that match a rule pattern: {part["patterns"]}'] if "patterns" in part else []), *replay_lines(part)]
    rows += [f"  {trigger}, {cohort}, {key}: {both(value)}" for trigger, cohorts in part.get("triggers", {}).items()
             for cohort, metrics in cohorts.items() for key, value in metrics.items()]
    rows += ["", "THE SAME TURNS, GROUPED AND ALONE: is the proposed block silent?", UNGROUPED,
             *(f"{key}: {shown(value)}" for key, value in data["ungrouped"].items() if key != "note")]
    if "voyage" in data:
        rows += ["", SAME, *(f'  case {q["case"]} {q["target"]}: local {q["local"]}, hosted {q["hosted"]}' for q in data["voyage"]["questions"])]
    if "partial" in data:  # above the first line and under the empty one before each table
        note = "PARTIAL: {done} of {of} rebuilds".format(**data["partial"])
        rows = [note, *(line for row in rows for line in ((row, note) if row == "" else (row,)))]
    return "\n".join(rows) + "\n"


def run(args):
    record = read.load_public(args.partial or args.record, {**(stage0.PARTIAL if args.partial else stage0.PUBLIC), "arms": stage0_arms.PUBLIC})
    hosted = read.load_public(args.voyage_record, {**stage0.PUBLIC, "arms": stage0_arms.PUBLIC}) if args.voyage_record else None
    if hosted and (record["arms"]["vectors"], hosted["arms"]["vectors"]) != ("local", "voyage"):
        raise RehearsalError("expected local and voyage records")
    if any(r and r["arms"].get("query_cache") == "stub" for r in (record, hosted)):
        raise RehearsalError("stub query vectors: there is nothing to read")
    data = reading(record, args.split_seed, hosted)
    read.validate(data, PUBLIC, "stage0-reading.json")
    report = text(data)
    args.out.mkdir(mode=0o700)
    (args.out / "stage0-reading.json").write_text(json.dumps(data, indent=1) + "\n")
    (args.out / "stage0-reading.txt").write_text(report)
