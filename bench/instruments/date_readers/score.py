"""Re-score the complete paired reader set. No model or product imports."""

import json
import random

from readers import ROOT, replies, rows, verify


def grade(reply, answers):
    try:
        values = json.loads(reply)
    except ValueError:
        values = None
    if not isinstance(values, list) or len(values) != len(answers) or any(
        type(v) not in (str, int, float) for v in values
    ):
        values = [""] * len(answers)
    return [1 if str(v).strip().casefold() == a.casefold() else 0 if str(v).strip() == "?" else -2 if i < 6 else -1
            for i, (v, a) in enumerate(zip(values, answers))]


def compare(costs):
    totals = {}
    for key in costs["0-main"]:
        pairs = [(costs[f"{i}-main"][key], costs[f"{i}-on"][key]) for i in range(24)]
        diff = [b-a for a, b in pairs]
        totals[key] = dict(main=sum(a for a, b in pairs), on=sum(b for a, b in pairs),
                           more=sum(d > 0 for d in diff), fewer=sum(d < 0 for d in diff),
                           smallest=min(diff), biggest=max(diff))
    return totals


def score(grades, costs):
    report = {}
    for arm in ("main", "on"):
        groups = [grades[f"{i}-{arm}"] for i in range(24)]
        dates = [v for g in groups for v in g[:6]]
        facts = [v for g in groups for v in g[6:]]
        report[arm] = dict(right=dates.count(1), wrong_date=dates.count(-2), unknown=dates.count(0),
                           points=sum(dates), facts=facts.count(1), other_error=facts.count(-1),
                           facts_unknown=facts.count(0))
    pairs = [(grades[f"{i}-main"], grades[f"{i}-on"]) for i in range(24)]
    changes = [sum(b[:6])-sum(a[:6]) for a, b in pairs]
    rng = random.Random(48)
    boot = sorted(sum(rng.choices(changes, k=24))/144 for _ in range(10000))
    report["points_ci"] = [boot[250], boot[9749]]
    report["lost"] = sum(x == 1 and y != 1 for a, b in pairs for x, y in zip(a[6:], b[6:]))
    report["gained"] = sum(x != 1 and y == 1 for a, b in pairs for x, y in zip(a[6:], b[6:]))
    a, b = report["main"], report["on"]
    report["dates_pass"] = (100*(b["right"]-a["right"]) >= 5*144 and boot[250] > 0
                            and b["wrong_date"] <= a["wrong_date"])
    report["facts_pass"] = 100*(a["facts"]-b["facts"]) <= 2*480
    report["totals"] = compare(costs)
    report["within_limits"] = all(r["calls"] == 1 and r["cut"] == 0 and r["reply"] <= r["limit"]
                                  for r in costs.values())
    report["pass"] = report["dates_pass"] and report["facts_pass"] and report["within_limits"]
    return dict(report=report, grades=grades, costs=costs)


if __name__ == "__main__":
    verify(2)
    writers, readers = replies(1), replies(2)
    grades = {r["id"]: grade(readers[r["id"]], r["answers"]) for r in rows(ROOT / "inputs-1.jsonl")}
    costs = {r["id"]: r["costs"] for r in rows(ROOT / "inputs-2.jsonl")}
    print(json.dumps(score(grades, costs), indent=2))
