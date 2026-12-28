"""Differential and absolute checks return evidence, not tuned thresholds."""
import re

from .ACCEPTED_DELTAS import ACCEPTED_DELTAS
from .trees import DEFAULT_BASELINE

ESTIMATE_TOLERANCE = 200

PROJECTED = re.compile(r"\[LCM survival fit: this user message \((\d+) tokens\) is stored verbatim as store id "
                       r"(\d+); lcm_expand / lcm_grep reach the full text\. \(projection (\d+)/(\d+)\)\]")


def projection_user_errors(case, cand):
    """Match user rows in order; a mark must reconstruct this input row exactly."""
    output = cand.get("out", [])
    cursor, errors, matched = 0, [], set()
    for index, entry in enumerate(case.get("rows", [])):
        source = entry["message"]
        if source.get("role") != "user":
            continue
        evidence = cand.get("user_sources", {}).get(str(index), {})

        def matches(row):
            if row == source:
                return True
            content = row.get("content")
            if row.get("role") != "user" or not isinstance(content, str):
                return False
            for match in PROJECTED.finditer(content):
                n_tokens, store_id, head, tail = map(int, match.groups())
                if store_id != evidence.get("store_id") or n_tokens != evidence.get("tokens"):
                    continue
                text, marker = evidence["text"], match[0]
                if len(text) > 2 * head:
                    projected = f"{text[:head]}\n...\n{marker}\n...\n{text[-tail:]}"
                elif len(text) > head:
                    projected = f"{text[:head]}\n...\n{marker}"
                else:
                    projected = text
                # The historical short-row form is a mark only.
                forms = [projected] + ([marker] if text and len(text) <= 2 * head else [])
                if any(row == {**source, "content": form} for form in forms):
                    return True
            return False

        found = next((i for i in range(cursor, len(output)) if matches(output[i])), None)
        if found is None:
            errors.append(index)
        else:
            matched.add(found)
            cursor = found + 1
    extra = [i for i, row in enumerate(output) if row.get("role") == "user" and i not in matched]
    return dict(missing=errors, extra=extra) if errors or extra else {}


def compare(case, ga, cand, baseline=DEFAULT_BASELINE):
    failures = []

    def check(oracle, condition, detail):
        if not condition:
            failures.append(dict(oracle=oracle, detail=detail, delta=None))

    if "error" in ga or "error" in cand:
        return [dict(oracle="DRIVER", detail={"ga": ga.get("error"), "candidate": cand.get("error")}, delta=None)]
    if case["layer"] == "projection":
        check("R1", not (ga["out_tokens"] <= case["limit"] < cand["out_tokens"]),
              dict(ga=ga["out_tokens"], candidate=cand["out_tokens"], limit=case["limit"]))
        marks = (cand["user_marks"] if baseline == "v0.26.2"
                 else sorted(set(cand["user_marks"]) - set(ga["user_marks"])))
        check("P_USER", not marks, marks)
        invalid_users = projection_user_errors(case, cand)
        check("P_USER_ROWS", not invalid_users, invalid_users)
        check("P_INPUT", not cand["input_mutated"] and not ga["input_mutated"], "input mutated")
    else:
        check("CALLS", len(ga["calls"]) == len(cand["calls"]) == len(case["steps"]), "model call count differs")
        for i, (a, b) in enumerate(zip(ga["calls"], cand["calls"])):
            check("R1", not (a["tokens"] <= case["window"] < b["tokens"]),
                  dict(call=i, ga=a["tokens"], candidate=b["tokens"], window=case["window"]))
            for sentinel in ("⟦objective⟧", "⟦newest⟧"):
                check("R2", sentinel not in a["sentinels"] or sentinel in b["sentinels"], dict(call=i, sentinel=sentinel))
            check("A2", not b["pair_errors"], dict(call=i, errors=b["pair_errors"]))
            if case.get("pass_records"):
                for decision in b["passes"]:
                    estimate, sent = decision["estimate"], decision["sent"]
                    # One-sided: older summaries can merge after the estimate, making it higher than sent.
                    check("A3", estimate >= sent - ESTIMATE_TOLERANCE,
                          dict(call=i, estimate=estimate, sent=sent, ga=a["passes"]))
                    if decision["stop"] == "prepared_leaves_promoted":
                        check("A4", sent <= decision["low_water"] + ESTIMATE_TOLERANCE, dict(call=i, **decision))
        if case.get("pass_records"):
            ga_passes, cand_passes = ([p for call in side["calls"] for p in call["passes"]] for side in (ga, cand))
            ga_stops, cand_stops = (
                sum(p["stop"] == "prepared_leaves_promoted" for p in passes) for passes in (ga_passes, cand_passes))
            check("CASE", min(len(ga_passes), len(cand_passes)) >= 2
                  and (not case.get("promotes") or min(ga_stops, cand_stops) >= 1),
                  dict(ga=len(ga_passes), candidate=len(cand_passes), ga_stops=ga_stops, candidate_stops=cand_stops))
            ga_low, cand_low = (max((p["low_water"] for p in passes), default=0) for passes in (ga_passes, cand_passes))
            check("A4", cand_low <= ga_low, dict(metric="low_water", ga=ga_low, candidate=cand_low))
            ga_used, cand_used = (sum(p["promoted"] for p in passes) for passes in (ga_passes, cand_passes))
            check("A5", cand_used >= ga_used, dict(metric="promoted_leaves", ga=ga_used, candidate=cand_used))
            a, b = (sum(call.get("worker_calls", 0) for call in side["calls"]) for side in (ga, cand))
            check("R3", b <= a * 1.10 + 2, dict(metric="worker_calls", ga=a, candidate=b))
        for metric in ("compress_runs", "summarizer_calls"):
            a = sum(call[metric] for call in ga["calls"])
            b = sum(call[metric] for call in cand["calls"])
            check("R3", b <= a * 1.10 + 2, dict(metric=metric, ga=a, candidate=b))
        check("C1", cand["uncovered_rows"] <= ga["uncovered_rows"] + 2,
              dict(ga=ga["uncovered_rows"], candidate=cand["uncovered_rows"]))
        lost = sorted(set(cand["produced"]) - set(cand["stored"]))
        check("A1", not lost, lost)
    for failure in failures:
        for delta in ACCEPTED_DELTAS:
            if (baseline in delta.baselines and case["layer"] in delta.layer
                    and failure["oracle"] == delta.oracle and delta.predicate(case, ga, cand, failure)):
                failure["delta"] = delta.id
                break
    return failures
