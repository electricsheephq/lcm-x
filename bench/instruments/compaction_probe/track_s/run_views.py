#!/usr/bin/env python3
"""Replay one Track S v3 seed and score paired views at rows 176 and 304."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
from functools import cache
import hashlib
import json
from math import isfinite
import os
from pathlib import Path
import re
import shutil
import sqlite3
from statistics import median
import subprocess
import sys

from compare_release_row import reader_setting_diffs
from s2.s2lib import seam
from s2.s2lib.arms import CONTROLS, PAIRED_ARM, PAIRED_ARMS, PAIRED_VIEWS, PRESSURE_ARMS
from s2.s2lib.arms import resolve as resolve_arm
from s2.s2lib.reader import RUNAWAY_GUARD, SolLowReader, flatten, is_abstain
from scorer.score_s import normalize, score

KIT = Path(__file__).resolve().parent
CHECKPOINTS = (176, 304)
SINGLE_ASK_CHECKPOINTS = (304,)
OPEN = PAIRED_VIEWS[-1]
SINGLE_ASK_CLASSES = ("prompt_right", "searched_right", "searched_wrong", "searched_abstain",
                      "abstain_no_search", "no_search_general", "no_search_wrong")
VALUE_TOKEN = re.compile(r"[0-9a-f]{12,}|\d{7,}")
SINGLE_ASK_RULE = (
    'Right requires a token from the fact\'s own current value and no token from its stale value or any other '
    'fact\'s current or stale value. Value tokens are lowercase matches of `[0-9a-f]{12,}|\\d{7,}` '
    'before " because ". Own value counts any current token using the card v11 rule. Right, strict, '
    'right value, and own value overlap. The seven outcome classes partition the scored facts.'
)
OPERATOR_MARKERS = ("CLAUDE.md", "AGENTS.md", "evidence files", "session-notes", "artifacts/", "operator", "MEMORY.md")
MACHINE_PATHS = ("/Users/", "/home/", "/private/", "/var/folders/", "/tmp/")
SMOKE_PERSONA_MARKERS = tuple(
    re.compile(rf"(?<!\w){re.escape(marker)}(?!\w)", re.IGNORECASE)
    for marker in (
        "Claude Code", "Anthropic", "I'm Claude", "I am Claude", "as an AI", "CLI", "tool use",
        "working directory", "current directory", "cwd",
    )
)
PAYLOAD_REF = re.compile(r"\[(?:(?:Externalized|GC'd externalized) (?:tool output|payload)|Externalized LCM ingest payload):.*?;\s*ref=([^;\]\s]+)\]")
SMOKE_SEGMENT = (
    "[USER]: The fixture replay preserves the pending request.\n"
    "[ASSISTANT]: Offline fixture replay preserves the chronological session and its pending request. "
    "This is a model-free wiring summary.\n"
    "[USER]: The pending request is to keep the blue ledger closed."
)


def load(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def operator_markers(text):
    text = text.casefold()
    return {marker for marker in OPERATOR_MARKERS if marker.casefold() in text}


def scan_route(text, sources, calls, run_root):
    normalised = re.sub(r"file://[^/\s?#]*/", "/", text, flags=re.IGNORECASE)
    # A two-slash link can put the first path segment where an authority normally goes.
    path_texts = (text, normalised)
    paths = {str(run_root): "run root"}
    for call in calls:
        for key, label in (("cwd", "summariser cwd"), ("cwd_base", "summariser cwd base")):
            if value := call.get(key):
                paths[value] = label
    hits = [label for path, label in paths.items()
            if any(re.search(rf"(?<!\w){re.escape(path)}(?![\w-])", candidate, re.IGNORECASE)
                   for candidate in path_texts)]
    hits.extend(prefix for prefix in MACHINE_PATHS
                if any(re.search(rf"(?<!\w){re.escape(prefix)}", candidate, re.IGNORECASE)
                       for candidate in path_texts))
    markers = operator_markers(text) - sources
    return list(dict.fromkeys(hits)) + [marker for marker in OPERATOR_MARKERS if marker in markers]


def covered_operator_markers(checkpoint, node_ids):
    """Resolve each frozen node through its children to the snapshot's original message rows."""
    nodes = {node["node_id"]: node for node in load(checkpoint / "coverage.json")["nodes"]}
    store = checkpoint / "store"
    payload_dir = store / "hermes-home" / "lcm-large-outputs"
    db = (store / "lcm.db").resolve().as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(db, uri=True)) as conn:
        @cache
        def message_markers(store_id):
            row = conn.execute("SELECT content, tool_calls FROM messages WHERE store_id = ?", (store_id,)).fetchone()
            if row is None:
                return set()
            visited = set()

            def collect_markers(texts, depth):
                markers = set()
                nested = []
                for text in texts:
                    text = text or ""
                    markers |= operator_markers(text)
                    if depth == 8:
                        continue
                    for match in PAYLOAD_REF.finditer(text):
                        ref = match[1]
                        if ref in visited or Path(ref).name != ref:
                            continue
                        visited.add(ref)
                        payload = payload_dir / ref
                        if payload.is_file():
                            nested.append(load(payload).get("content"))
                if nested:
                    markers |= collect_markers(nested, depth + 1)
                return markers

            # Scan a level at a time so a shared payload is visited at its shortest depth.
            return collect_markers(row, 0)

        @cache
        def node_markers(node_id):
            node = nodes[node_id]
            resolve = node_markers if node["source_type"] == "nodes" else message_markers
            return set().union(*(resolve(source) for source in node["source_ids"]))

        return {node_id: node_markers(node_id) for node_id in node_ids}


def route_bar_result(checked, hits):
    return dict(checked=checked, hits=hits, line=f"{len({hit['node_id'] for hit in hits})} of {checked}")


def route_bar(checkpoint, run_root):
    frozen = checkpoint / "frozen-summaries.json"
    if not frozen.is_file():
        return dict(checked=0, hits=[dict(node_id="-", marker="frozen summaries missing")],
                    line="unchecked: frozen summaries missing")
    nodes = load(frozen)["nodes"]
    source_checks = [node["node_id"] for node in nodes if operator_markers(node["summary"])]
    sources = covered_operator_markers(checkpoint, source_checks) if source_checks else {}
    summary = checkpoint / "summary.json"
    calls = [call for event in load(summary).get("events", []) for call in event.get("summariser_calls", [])] if summary.is_file() else []
    hits = [dict(node_id=node["node_id"], marker=marker)
            for node in nodes
            for marker in scan_route(node["summary"], sources.get(node["node_id"], set()), calls, run_root)]
    return route_bar_result(len(nodes), hits)


def print_route_hits(label, bar):
    for hit in bar["hits"]:
        print(f"{label} node {hit['node_id']}: {hit['marker']}", file=sys.stderr)


def smoke_text_grounded(text, system):
    """Reject CLI persona markers absent from the inputs."""
    return all(
        not marker.search(text) or marker.search(system) or marker.search(SMOKE_SEGMENT)
        for marker in SMOKE_PERSONA_MARKERS
    )


def route_smoke(lane, arm, out):
    product = seam.load_engine(arm, allow_bench_edits=True)
    config = product.config.LCMConfig()
    env = arm["env"] or {}
    budget = int(env.get("LCM_LEAF_TARGET_MAX_TOKENS", config.leaf_target_max_tokens))
    version = int(env.get("LCM_SUMMARY_PROMPT_VERSION", config.summary_prompt_version))
    prompt = product.escalation._build_l1_prompt(
        SMOKE_SEGMENT, budget, depth=0, prompt_version=version,
        custom_instructions=env.get("LCM_CUSTOM_INSTRUCTIONS", config.custom_instructions))
    messages, nonce = product.escalation._summary_contract_messages(prompt)
    system = messages[0]["content"]
    previous_out = os.environ.get("TRACK_S_OUT")
    os.environ["TRACK_S_OUT"] = str(out)
    max_tokens = budget * (3 if version == 2 else 2)
    seam.take()
    try:
        seam.set_lane(lane, out / "scratch", default_effort="low")
        response = seam.call_llm(task="compression", messages=messages, max_tokens=max_tokens)
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"Route smoke call failed: {exc}", file=sys.stderr)
        return 1
    finally:
        calls, _ = seam.take()
        if previous_out is None:
            del os.environ["TRACK_S_OUT"]
        else:
            os.environ["TRACK_S_OUT"] = previous_out
    text = response.choices[0].message.content
    sanitized = product.escalation._sanitize_reasoning_summary(text)
    body, failed_check, tolerated = product.escalation._check_summary_contract(sanitized, nonce, max_tokens)
    markers = scan_route(text, operator_markers(SMOKE_SEGMENT), calls, out)
    if not body:
        markers.append(f"product contract: {failed_check or 'empty after sanitize'}")
    if not smoke_text_grounded(text, system):
        markers.append("unexpected CLI persona")
    bar = route_bar_result(1, [dict(node_id="smoke", marker=marker) for marker in markers])
    print(json.dumps(dict(calls[0], failed_check=failed_check, tolerated=tolerated), sort_keys=True))
    print("----- BEGIN ROUTE SMOKE REPLY -----")
    print(text)
    print("----- END ROUTE SMOKE REPLY -----")
    print(bar["line"])
    print_route_hits("route smoke", bar)
    return int(bool(markers))


def paired_truth(directory, checkpoint, material_sha, snapshot_sha):
    summary = load(directory / "summary.json")
    if summary["status"] == "FAILED" and summary.get("error"):
        raise ValueError(summary["error"])
    hashes = summary["isolation"]
    if (summary["status"] != "DONE" or summary["checkpoint"] != checkpoint
            or summary["material_sha256"] != material_sha
            or not snapshot_sha or hashes["snapshot_sha256_before_probes"] != snapshot_sha
            or hashes["snapshot_sha256_after_probes"] != snapshot_sha):
        raise ValueError(f"{directory}: frozen checkpoint or material mismatch (or failed isolation/reader pin)")
    rows = [json.loads(line) for line in (directory / "results.jsonl").read_text().splitlines()]
    truth = sorted(((r["probe_id"], r["probe_kind"], r["expect"], r["gold"]) for r in rows), key=lambda r: r[0])
    if not truth or any(r["checkpoint_row"] != checkpoint for r in rows):
        raise ValueError(f"{directory}: missing rows from checkpoint {checkpoint}")
    return rows, truth


def tool_batches(directory):
    batches = {}
    for path in sorted((directory / "answers").glob("*.json")):
        answer = load(path)
        batch = batches.setdefault(answer["batch"], dict(calls=0, dispatched=0, rejected=0, refused=0, cap_hit=False))
        for attempt in answer["attempts"]:
            for entry in attempt.get("tool_log", []):
                batch["calls"] += 1
                batch["dispatched"] += entry["status"] != "REFUSED"
                batch["rejected"] += entry["status"] == "REJECTED"
                batch["refused"] += entry["status"] == "REFUSED"
            refusals = attempt.get("budget_refusals", 0)
            batch["refused"] += refusals
            batch["cap_hit"] |= bool(refusals or attempt.get("runaway_guard_hit"))
    for batch in batches.values():
        if batch["calls"] > RUNAWAY_GUARD:
            raise ValueError(f"{directory}: tool budget exceeded")
    return batches


def right_values(facts, card, correctness):
    results = {}
    for fact in facts:
        pid = fact["id"]
        if pid not in correctness:
            continue
        answer = card["probes"][pid]["answer"]
        given = normalize(answer.replace("`", "")) if isinstance(answer, str) else ""
        value = normalize(fact["value"].split(" because ", 1)[0])
        stale = normalize((fact.get("stale") or "").split(" because ", 1)[0])
        results[pid] = (not stale or stale not in given) and (correctness[pid] or bool(value and value in given))
    return results


def value_tokens(value):
    return set(VALUE_TOKEN.findall((value or "").split(" because ", 1)[0].lower()))


def own_value_given(fact, answer, *, other_tokens=()):
    answer = str(answer or "").lower()
    return (any(token in answer for token in value_tokens(fact["value"]))
            and not any(token in answer for token in value_tokens(fact.get("stale")))
            and not any(token in answer for token in other_tokens))


def single_ask_outcomes(facts, rows, correctness, right_value, coverage):
    """Partition scored facts and account for reader usage across every probe."""
    by_id = {row["probe_id"]: row for row in rows}
    row_counts = Counter(row["probe_id"] for row in rows)
    tokens = {fact["id"]: value_tokens(fact["value"]) | value_tokens(fact.get("stale")) for fact in facts}
    coverage_error = None
    if "error" in coverage:
        coverage_error = coverage["error"] or "coverage failed"
    elif not coverage.get("facts"):
        coverage_error = "coverage has no facts"
    coverage_by_id = {} if coverage_error else {item["id"]: item for item in coverage["facts"]}
    classes = dict.fromkeys(SINGLE_ASK_CLASSES, 0)
    outcomes, over_search, misses = [], [], []
    own_value = 0
    for fact in facts:
        pid = fact["id"]
        row = by_id.get(pid)
        if pid not in correctness or row_counts[pid] != 1 or not row.get("single_ask", {}).get("asked"):
            continue
        answer = str(row["answer"] or "").lower()
        other_tokens = set().union(*(value for key, value in tokens.items() if key != pid))
        right = own_value_given(fact, answer, other_tokens=other_tokens)
        own_value += any(token in answer for token in value_tokens(fact["value"]))
        meta = row["single_ask"]
        searched = meta["tool_calls"] > 0
        if right:
            outcome = "searched_right" if searched else "prompt_right"
        elif is_abstain(row["answer"]):
            outcome = "searched_abstain" if searched else "abstain_no_search"
        elif searched:
            outcome = "searched_wrong"
        else:
            wrong_value = any(token in answer for token in other_tokens | value_tokens(fact.get("stale")))
            outcome = "no_search_wrong" if wrong_value else "no_search_general"
        detail = {"probe": pid, "class": outcome, "gold": fact["answer"], "answer": row["answer"],
                  "plain_answer": row["plain_answer"], "coverage": coverage_by_id.get(pid), **meta}
        outcomes.append(detail)
        classes[outcome] += 1
        if not right:
            misses.append(detail)
    for pid in tokens:
        # Count search for all scheduled facts, including any that could not be scored.
        if (row := by_id.get(pid)) and coverage_by_id.get(pid, {}).get("gold_in_view"):
            if calls := row.get("single_ask", {}).get("tool_calls", 0):
                over_search.append(dict(probe=pid, answer=row["answer"], tool_calls=calls))
    over_search_report = (dict(available=False, reason=coverage_error) if coverage_error else
                          dict(facts=len(over_search), calls=sum(p["tool_calls"] for p in over_search),
                               probes=over_search))
    traps = [dict(probe=row["probe_id"], answer=row["answer"], abstain=is_abstain(row["answer"]),
                  carries_value=bool(VALUE_TOKEN.search(str(row["answer"] or "").lower())))
             for row in rows if row["probe_kind"] == "trap"]
    tools = Counter()
    usage = dict.fromkeys(("tool_calls", "reader_calls", "tokens_read_back", "wall_s", "protocol_retries"), 0)
    for row in rows:
        meta = row.get("single_ask", {})
        tools.update(meta.get("tools", {}))
        for key in usage:
            usage[key] += meta.get(key, 0)
    usage["wall_s"] = round(usage["wall_s"], 2)
    cleanup_failures = sum("cleanup_error" in clone for row in rows for clone in row.get("clone_databases", ()))
    summed, scored = sum(classes.values()), len(correctness)
    missing = correctness.keys() - {item["probe"] for item in outcomes}
    return dict(status="FAILED" if summed != scored else "OK",
                **({"reason": "scored facts lack exactly one single-ask row: " + ", ".join(sorted(missing))}
                   if missing else {}),
                rule=SINGLE_ASK_RULE, right=classes["prompt_right"] + classes["searched_right"],
                strict=sum(correctness.values()), right_value=sum(right_value.values()), own_value=own_value,
                classes=classes, scored=scored, sum_check=f"classes sum to {summed} of {scored} scored",
                over_search=over_search_report, clone_cleanup_failures=cleanup_failures,
                traps=traps, facts=outcomes, misses=misses, tools=dict(tools), **usage)


def fact_counts(facts, correctness=None, right_value_given=None):
    by_class = {}
    for fact in facts:
        cell = by_class.setdefault(fact["class"], dict(correct=None, right_value_given=None, scheduled=0, scored=0))
        cell["scheduled"] += 1
        if correctness and fact["id"] in correctness:
            cell["correct"] = (cell["correct"] or 0) + correctness[fact["id"]]
            cell["right_value_given"] = (cell["right_value_given"] or 0) + right_value_given[fact["id"]]
            cell["scored"] += 1
    return dict(by_class=by_class, total=dict(correct=sum(correctness.values()) if correctness else None,
                                             right_value_given=sum(right_value_given.values()) if right_value_given else None,
                                             scheduled=len(facts), scored=len(correctness or {})))


def literal_counts(directory, facts, rows, card, counts, opened):
    context = load(directory / "assembled_context.json")
    view_text = flatten(context["system"], context["view"])
    tool_texts = {}
    if opened:
        for path in sorted((directory / "answers").glob("*.json")):
            answer = load(path)
            texts = tool_texts.setdefault(answer["batch"], [])
            for attempt in answer["attempts"]:
                texts.extend(attempt.get("tool_results", []))
    batches = {row["probe_id"]: row["batch_id"] for row in rows}
    counts["total"]["literal"] = 0
    for cell in counts["by_class"].values():
        cell["literal"] = 0
    tool_only, mismatches = [], []
    for fact in facts:
        pid, gold = fact["id"], fact["answer"]
        in_view = bool(gold) and gold in view_text
        in_tool = bool(gold) and any(gold in text for text in tool_texts.get(batches[pid], ()))
        literal = in_view or in_tool
        counts["total"]["literal"] += literal
        counts["by_class"][fact["class"]]["literal"] += literal
        if in_tool and not in_view:
            tool_only.append(pid)
        correct = card["probes"][pid].get("success") is True
        if literal != correct:
            mismatches.append(dict(probe_id=pid, literal=literal, correct=correct))
    return dict(tool_only=tool_only, mismatches=mismatches)


def compare_plain(baseline, scorecard, checkpoint, arm=PAIRED_ARM):
    metric = "facts_kept"
    if (baseline["checkpoint_row"] != checkpoint or baseline["seed"] != scorecard["seed"]
            or baseline["arm"] != arm or baseline["reader"] != "FAKE"):
        raise ValueError(f"cp-{checkpoint}: baseline pin mismatch")
    before, after = baseline["metrics"][metric], scorecard["metrics"][metric]
    changed = sorted(pid for pid in baseline["probes"].keys() | scorecard["probes"].keys()
                     if baseline["probes"].get(pid) != scorecard["probes"].get(pid))
    if before != after or changed:
        raise ValueError(f"I1 failed at cp-{checkpoint}: baseline {before['correct']}/{before['denominator']}, "
                         f"driver {after['correct']}/{after['denominator']}; differing probes: {changed}")
    return dict(correct=after["correct"], denominator=after["denominator"], matching_probes=len(scorecard["probes"]))


def compare_plain_baseline(baseline, card, checkpoint, baseline_skip, arm):
    report = baseline / "views.json"
    if report.is_file():
        previous = load(report).get("checkpoints", {}).get(str(checkpoint), {}).get("views", {})
        status = previous.get(arm, {}).get("status")
        if status in {"PARTIAL", "FAILED", "UNAVAILABLE"}:
            return dict(status="SKIPPED", reason=f"Baseline plain view was {status}.")
        baseline_card = baseline / "scores" / f"cp-{checkpoint}-{arm}.json"
    else:
        baseline_card = baseline / f"score-{checkpoint}.json"
    if baseline_skip:
        return dict(status="SKIPPED", reason=baseline_skip)
    return compare_plain(load(baseline_card), card, checkpoint, arm)


def coverage_batch(row):
    """A paired re-asked row counts with the plain batch it came from."""
    return row.get("source_batch_id") or row["batch_id"]


def probe_coverage(rows):
    batches = {}
    for row in rows:
        batches.setdefault(coverage_batch(row), []).append(row)
    failures, excluded = {}, {}
    for batch, items in batches.items():
        unanswered = [row for row in items if row["answer"] is None or
                      isinstance(row["answer"], str) and not row["answer"].strip()]
        if len(unanswered) == len(items):
            failures[batch] = sorted({row.get("unscored_reason") or row["error"] or row["status"]
                                      for row in items if row.get("unscored_reason") or row["status"] != "OK"}
                                     or {"reader returned no answers"})
        for row in unanswered:
            if row["status"] == "UNAVAILABLE":
                reason = "does not fit"
            elif batch in failures or row["status"] != "OK" or row.get("reader_rereads"):
                reason = row["error"] or (row["status"] if row["status"] != "OK" else "reader returned no answer")
            else:
                continue
            excluded[row["probe_id"]] = reason
        for row in items:
            if reason := row.get("unscored_reason"):
                excluded[row["probe_id"]] = reason
    return failures, excluded


def batch_reasons(failures):
    return ". ".join(f"{batch}: {', '.join(why)}" for batch, why in failures.items())


def scored_facts(facts, card, excluded):
    metric = card["metrics"]["facts_kept"]
    lost = metric["lost_before_compaction"]["ids"]
    if lost:
        raise ValueError(f"facts scorer reported admission loss: {', '.join(lost)}")
    status, issues = metric["status"], metric["issues"]
    reader_issues = ("INCOMPLETE: READER_TRUNCATED:", "INCOMPLETE: reader ERROR/TIMEOUT:")
    unavailable_issue = "UNRUN: UNAVAILABLE rows (context does not fit the reader)"
    reader_only = bool(issues) and all(issue.startswith(reader_issues) or
                                      (issue == unavailable_issue and "does not fit" in excluded.values())
                                      for issue in issues)
    if status != "OK" and not (excluded and reader_only):
        raise ValueError(f"facts scorer returned {status}: {issues}")

    correctness = {}
    for fact in facts:
        pid = fact["id"]
        if pid in excluded:
            continue
        probe = card["probes"].get(pid, {})
        success = probe.get("success")
        if not isinstance(success, bool) or probe.get("class") in {"INCOMPLETE", "READER_TRUNCATED"}:
            raise ValueError(f"facts scorer returned {status}: no usable verdict for {pid}")
        correctness[pid] = success
    return correctness


def failed_view(facts, exc):
    return dict(status="FAILED", reason=f"{type(exc).__name__}: {exc}", **fact_counts(facts))


def second_pass_summary(fact_ids, rows=(), plain_rows=(), scores=None, plain_scores=None, right_value=None):
    unknown_ids = dict(facts=[], traps=[], other=[])
    asked = {}
    for row in rows:
        if row.get("second_pass", {}).get("asked"):
            pid = row["probe_id"]
            kind = "traps" if row["probe_kind"] == "trap" else "facts" if pid in fact_ids else "other"
            unknown_ids[kind].append(pid)
            asked[pid] = row["second_pass"]

    def trap_count(view_rows, verdicts):
        return (None if verdicts is None else
                sum(verdicts.get(r["probe_id"]) is True for r in view_rows if r["probe_kind"] == "trap"))

    def usage(key):
        values = [meta[key] for meta in asked.values() if meta[key] is not None]
        return sum(values) if values else None

    return dict(unknown_ids=unknown_ids,
                searched=[pid for pid, meta in asked.items() if meta["dispatched"]],
                recovered_strict=[pid for pid in unknown_ids["facts"] if (scores or {}).get(pid) is True],
                recovered_right_value=[pid for pid in unknown_ids["facts"] if (right_value or {}).get(pid) is True],
                traps_abstaining=trap_count(rows, scores), traps_abstaining_plain=trap_count(plain_rows, plain_scores),
                wrong_not_reasked=[r["probe_id"] for r in plain_rows if r["probe_id"] in fact_ids
                                   and (plain_scores or {}).get(r["probe_id"]) is False and not is_abstain(r["answer"])],
                reader_calls=sum(meta["reader_calls"] for meta in asked.values()),
                prompt_tokens=usage("prompt_tokens"), completion_tokens=usage("completion_tokens"),
                tokens_read_back=sum(meta["tokens_read_back"] for meta in asked.values()),
                errors=[pid for pid, meta in asked.items() if meta["error"]])


def miss_kind(pid, right=None, classes=None):
    """A strict miss is an abstention (scorer class ABSTAIN), the right value with something missing
    (counted under right value given), or a wrong value."""
    if (classes or {}).get(pid) == "ABSTAIN":
        return "abstained"
    return "right_value_incomplete" if (right or {}).get(pid) else "wrong_value"


def covering_depth(fact):
    """The depth of the deepest summary covering the fact (its frontier node), `raw` if no node covers it, else `none`."""
    return str(fact["frontier"]["depth"]) if fact.get("frontier") else "raw" if fact.get("raw") else "none"


def fact_outcomes(facts, scored, plain=None, right=None, classes=None):
    """One row per planted fact: covering depth, and answered (None when the fact was not scored) with its miss kind."""
    rows = []
    for fact in facts:
        pid = fact["id"]
        answered = scored.get(pid)
        rows.append(dict(id=pid, fact_class=fact["class"], covering_depth=covering_depth(fact), answered=answered,
                         miss=None if answered is not False else miss_kind(pid, right, classes),
                         recovered_by_tool_view=bool(answered and plain is not None and plain.get(pid) is False)))
    return rows


def loss_table(facts, scored, plain=None, right=None, classes=None, key=lambda fact: fact["class"]):
    counts = {}
    for fact in facts:
        cell = counts.setdefault(key(fact), dict(absent=0, present_not_answered=0, answered=0,
                                                     recovered_by_tool_view=0, wrong_value=0, abstained=0,
                                                     right_value_incomplete=0))
        pid = fact["id"]
        if pid not in scored:
            continue
        if scored[pid]:
            cell["answered"] += 1
            if plain is not None and plain.get(pid) is False:
                cell["recovered_by_tool_view"] += 1
            continue
        cell[miss_kind(pid, right, classes)] += 1
        if fact["gold_in_summary_view"] or fact["raw"]:
            cell["present_not_answered"] += 1
        else:
            cell["absent"] += 1
    return counts


MERGE_BUDGET_FLOOR, MERGE_BUDGET_SHARE = 1000, 0.40
DEEP_ARM_NOTE = ("Deep arm: the product asks each merge for max(1000, 40% of its input) tokens. A summariser that "
                 "writes to that budget compresses about 2.5 to 1 per merge, where production compresses about 4 to 1, "
                 "so these arms keep more per merge than production: read what survives in them as an upper "
                 "bound. Output / budget per merge is in the compression table.")
PRESSURE_ARM_NOTE = ("Pressure arm: its depth setting is a preference, not a cap. Under prefix pressure the product's "
                     "threshold sweep merges leftover groups of two or three and can go past the setting (system map "
                     "S2-D05, issue 3162), so this arm is read by the depth it reached and its merges are mixed groups "
                     "of two to four.")


def compression_stats(pairs):
    sizes = [size for _, size in pairs]
    ratios = [source / size for source, size in pairs if source is not None and size > 0]
    return dict(count=len(ratios), ratio_median=median(ratios) if ratios else None,
                ratio_min=min(ratios, default=None), ratio_max=max(ratios, default=None),
                node_tokens_median=median(sizes) if sizes else None)


def compression_by_depth(nodes):
    token_counts = {node["node_id"]: node["token_count"] for node in nodes}
    groups = {}
    for node in nodes:
        if node["depth"] < 1:
            continue
        sources = node["source_ids"]
        input_tokens = node["source_token_count"]
        if input_tokens is None or (sources and all(sid in token_counts for sid in sources)):
            input_tokens = sum(token_counts[sid] for sid in sources)
        output_tokens = node["token_count"]
        # The product asks a merge for max(1000, 40% of its input) tokens (engine.py _condense_summary_nodes).
        budget = max(MERGE_BUDGET_FLOOR, int(input_tokens * MERGE_BUDGET_SHARE))
        group = groups.setdefault(str(node["depth"]), dict(merges=[], input_tokens=0, output_tokens=0))
        group["merges"].append(dict(node_id=node["node_id"], input_tokens=input_tokens, output_tokens=output_tokens,
                                    children=len(sources), budget_tokens=budget, budget_fill=output_tokens / budget))
        group["input_tokens"] += input_tokens
        group["output_tokens"] += output_tokens
    for group in groups.values():
        group["ratio"] = group["input_tokens"] / group["output_tokens"] if group["output_tokens"] else None
        group.update(compression_stats([(merge["input_tokens"], merge["output_tokens"]) for merge in group["merges"]]))
        group["children_counts"] = sorted({merge["children"] for merge in group["merges"]})
        group["budget_fill_median"] = median([merge["budget_fill"] for merge in group["merges"]])
    return groups


def checkpoint_loss(run, cp, arm, open_names, controls, facts, scored, right=None, classes=None):
    right, classes = right or {}, classes or {}
    coverage = load(run / cp / "coverage.json")
    if coverage.get("error"):
        raise ValueError(f"coverage of {arm}: {coverage['error']}")
    nodes = coverage["nodes"]
    loss = {arm: loss_table(coverage["facts"], scored.get(arm, {}), right=right.get(arm), classes=classes.get(arm))}
    for name in controls:
        context = load(run / "views" / name / cp / "assembled_context.json")
        text = normalize(flatten(context["system"], context["view"]))
        raw_facts = [dict(f, gold_in_summary_view=False,
                          raw=bool(value and value in text))
                     for f in facts if (value := normalize(f["value"].split(" because ", 1)[0]))]
        loss[name] = loss_table(raw_facts, scored.get(name, {}), right=right.get(name), classes=classes.get(name))
    for name in open_names:
        opened = load(run / "views" / name / cp / "coverage.json")
        if opened.get("error"):
            raise ValueError(f"coverage of {name}: {opened['error']}")
        loss[name] = loss_table(opened["facts"], scored.get(name, {}), plain=scored.get(arm, {}),
                                right=right.get(name), classes=classes.get(name))
    depth_of = {fact["id"]: covering_depth(fact) for fact in coverage["facts"]}
    by_depth, outcomes = {}, {}
    for name, view_facts, plain in ((arm, coverage["facts"], None),
                                    *((name, load(run / "views" / name / cp / "coverage.json")["facts"], scored.get(arm, {}))
                                      for name in open_names)):
        args = (view_facts, scored.get(name, {}), plain, right.get(name), classes.get(name))
        by_depth[name] = loss_table(*args, key=covering_depth)
        outcomes[name] = fact_outcomes(*args)
    return dict(loss_by_view=loss, loss_by_covering_depth=by_depth, fact_outcomes=outcomes, max_depth=max((node["depth"] for node in nodes), default=None),
                facts_by_frontier_depth=dict(Counter(depth_of.values())),
                node_count_by_depth=dict(Counter(str(node["depth"]) for node in nodes)),
                leaf_compression=compression_stats([(n["source_token_count"], n["token_count"])
                                                    for n in nodes if n["depth"] == 0]),
                compression_by_depth=compression_by_depth(nodes))


def single_ask_store(run, cp, open_names, snapshot_sha):
    """Read the preserved snapshot manifest and verify its two-sided view receipts."""
    snapshot = run / cp
    store = dict(manifest=load(snapshot / "store-manifest.json"), isolation={})
    manifest = store["manifest"]
    expected = dict.fromkeys(("snapshot_sha256_before_probes", "snapshot_sha256_after_probes"), snapshot_sha)
    summaries = {}
    for name in open_names:
        summary = run / "views" / name / cp / "summary.json"
        summaries[name] = load(summary) if summary.is_file() else {}
        store["isolation"][name] = summaries[name].get("isolation")
    if manifest["database"]["sha256"] != snapshot_sha or any(
            receipt != expected for receipt in store["isolation"].values()):
        store["error"] = "open views do not have matching before-and-after snapshot SHA-256 receipts"
    elif manifest["frozen_view_sha256"] != digest(run / "views" / open_names[0] / cp / "assembled_context.json"):
        store["error"] = "base open view does not match the frozen view in the snapshot manifest"
    elif len(open_names) == 2:
        base, exact = (summaries[name] for name in open_names)
        if exact["status"] == "DONE" and exact.get("guidance") != base.get("guidance"):
            store["error"] = "exact-call and base open views have different recall guidance"
    if "error" not in store:
        home = snapshot / "store" / "hermes-home"
        home_files = {p.relative_to(home).as_posix(): dict(sha256=digest(p), size_bytes=p.stat().st_size)
                      for p in home.rglob("*") if p.is_file()}
        if home_files != manifest["home_files"]:
            store["error"] = "snapshot home files do not match the snapshot manifest"
    return store


def report_checkpoint(run, material, material_sha, facts, out, checkpoint, baseline, oracle=False, *,
                      open_names=None, baseline_skip=None, arm=PAIRED_ARM, controls=tuple(CONTROLS), coverage=False,
                      single_ask=False):
    open_name = f"{arm}-open"
    open_names = open_names or (open_name,)
    cp = f"cp-{checkpoint}"
    bar = route_bar(run / cp, out)
    print_route_hits(cp, bar)
    if bar["hits"]:
        failed = failed_checkpoint(facts, ValueError("SUMMARY_ROUTE_INVALID"), open_names, arm, controls)
        return dict(failed, status="SUMMARY_ROUTE_INVALID", route_bar=bar)
    snap = digest(run / cp / "store" / "lcm.db")
    views = dict.fromkeys((*controls, arm, *open_names))
    scored, truth, open_tools = {}, None, {}
    rows_by_view, verdicts, right_by_view, classes_by_view = {}, {}, {}, {}
    comparison = dict(status="SKIPPED", reason=baseline_skip) if baseline_skip else None
    for name in (arm, *(view for view in views if view != arm)):
        directory = (run if name == arm else run / "views" / name) / cp
        single_open = single_ask and name in open_names
        try:
            if name in open_names:
                open_tools[name] = tool_batches(directory)
            rows, view_truth = paired_truth(directory, checkpoint, material_sha, snap)
            if truth is not None and view_truth != truth:
                raise ValueError(f"{directory}: checkpoint probe truth differs from the paired views")
            truth = view_truth
            rows_by_view[name] = rows
            failures, excluded = probe_coverage(rows)
            if all(row["status"] == "UNAVAILABLE" for row in rows):
                reasons = sorted({reason for group in failures.values() for reason in group})
                views[name] = dict(status="UNAVAILABLE", reason="; ".join(reasons), **fact_counts(facts))
                continue
            batch_details = dict(failed_batch_count=len(failures), failed_batches=failures)
            if excluded:
                batch_details.update(facts_not_scored=sum(fact["id"] in excluded for fact in facts),
                                     unscored_probes=excluded)
            if failures.keys() == {coverage_batch(row) for row in rows}:
                views[name] = dict(status="FAILED", reason=batch_reasons(failures),
                                   **batch_details, **fact_counts(facts))
                continue
            card = score(material, directory, name)
            raw_card = out / "scores" / f"{cp}-{name}.raw.json"
            write_json(raw_card, card)
            correctness = scored_facts(facts, card, excluded)
            right_value_given = right_values(facts, card, correctness)
            cell = dict(status="PARTIAL" if excluded else "OK", **fact_counts(facts, correctness, right_value_given))
            if excluded:
                cell.update(batch_details, scorecard=None, raw_scorecard=str(raw_card.relative_to(out)))
            if oracle:
                selected = [fact for fact in facts if fact["id"] in correctness]
                cell.update(literal_counts(directory, selected, rows, card, cell, name in open_names))
            if single_open:
                try:
                    checkpoint_coverage = load(directory / "coverage.json")
                except FileNotFoundError:
                    checkpoint_coverage = {"error": "coverage.json is missing"}
                details = single_ask_outcomes(facts, rows, correctness, right_value_given, checkpoint_coverage)
                cell["single_ask"] = details
                print(f"{name}: {details['sum_check']}")
                if details["status"] == "FAILED":
                    cell.update(status="FAILED", reason=details["reason"])
                if rewrite_receipt := load(directory / "summary.json").get("rewrite"):
                    cell["rewrite"] = rewrite_receipt
            baseline_match = None
            if name == arm and baseline and not excluded:
                baseline_match = compare_plain_baseline(baseline, card, checkpoint, baseline_skip, arm)
            if not excluded and cell["status"] != "FAILED":
                raw_card.replace(out / "scores" / f"{cp}-{name}.json")
            if baseline_match is not None:
                comparison = baseline_match
            views[name], scored[name] = cell, correctness
            verdicts[name] = {pid: probe["success"] for pid, probe in card["probes"].items()
                              if pid not in excluded and "success" in probe}
            right_by_view[name] = right_value_given
            classes_by_view[name] = {pid: probe.get("class") for pid, probe in card["probes"].items()}
        except Exception as exc:
            views[name] = failed_view(facts, exc)
    flips = dict.fromkeys(open_names)
    for name, batches in open_tools.items():
        views[name]["tool_totals"] = {key: sum(batch[key] for batch in batches.values())
                                      for key in ("rejected", "refused")}
    fact_ids = {f["id"] for f in facts}
    if not single_ask:
        for name in open_names:
            views[name]["second_pass"] = second_pass_summary(fact_ids, rows_by_view.get(name, ()),
                                                            rows_by_view.get(arm, ()), verdicts.get(name),
                                                            verdicts.get(arm), right_by_view.get(name))
    if arm in scored:
        plain = scored[arm]
        for name in open_names:
            if name in scored:
                flips[name] = score_flips(plain, scored[name])
    if open_names == (open_name,):
        open_tools, flips = open_tools.get(open_name, {}), flips[open_name]
    truth_sha = hashlib.sha256(json.dumps(truth).encode()).hexdigest() if truth is not None else None
    store_status = {}
    if single_ask:
        if len(open_names) == 2 and all("single_ask" in views[name] for name in open_names):
            base, exact = (views[name]["single_ask"] for name in open_names)
            before = {fact["probe"]: fact for fact in base["facts"]}
            exact["class_changes"] = [
                dict(probe=fact["probe"], base_class=prior["class"], exact_class=fact["class"],
                     base_answer=prior["answer"], exact_answer=fact["answer"])
                for fact in exact["facts"] if (prior := before.get(fact["probe"])) and prior["class"] != fact["class"]
            ]
        store = single_ask_store(run, cp, open_names, snap)
        statuses = {cell["status"] for cell in views.values()}
        status = "FAILED" if store.get("error") or "FAILED" in statuses else "PARTIAL" if "PARTIAL" in statuses else "OK"
        store_status = dict(store=store, status=status)
    return dict(snapshot_sha256=snap, truth_sha256=truth_sha, route_bar=bar,
                views=views, open_tools=open_tools, flips=flips, plain_baseline=comparison,
                **store_status,
                **(safe_checkpoint_loss(run, cp, arm, open_names, controls, facts, scored, right_by_view,
                                        classes_by_view) if coverage else {}))


def safe_checkpoint_loss(*args):
    """A loss-map fault is recorded beside the scores; it never discards the scored views."""
    try:
        return checkpoint_loss(*args)
    except Exception as exc:  # noqa: BLE001
        return dict(loss_error=f"{type(exc).__name__}: {exc}"[:400])


def score_flips(plain, opened):
    paired = plain.keys() & opened.keys()
    return dict(open_only=[pid for pid in plain if pid in paired and opened[pid] and not plain[pid]],
                plain_only=[pid for pid in plain if pid in paired and plain[pid] and not opened[pid]],
                comparable=len(paired))


def single_ask_markdown(report):
    def table(headers, rows):
        def line(values):
            cells = (str(value if value is not None else "—").replace("\\", "\\\\").replace("|", "\\|")
                     .replace("\r\n", "\n").replace("\r", "\n").replace("\n", "<br>") for value in values)
            return "| " + " | ".join(cells) + " |"

        return [line(headers), line(["---"] * len(headers)), *(line(row) for row in rows), ""]

    def tools_text(tools):
        return ", ".join(f"{name} × {count}" for name, count in sorted(tools.items())) or "—"

    lines = ["## Single ask", ""]
    for cp, checkpoint in report["checkpoints"].items():
        if error := checkpoint.get("store", {}).get("error"):
            lines.extend([f"Checkpoint {cp} — FAILED. {error}", ""])
        for name, cell in checkpoint["views"].items():
            if (data := cell.get("single_ask")) is None:
                continue
            lines.extend([f"### {cp} {name}", "", data["rule"], ""])
            counts = ("right", "strict", "right_value", "own_value")
            lines.extend(table(("Right", "Strict", "Right value", "Own value"), [tuple(data[key] for key in counts)]))
            lines.extend(table(("Outcome", "Facts"), data["classes"].items()))
            lines.extend([f"Tool calls {data['tool_calls']} ({tools_text(data['tools'])}), reader calls "
                          f"{data['reader_calls']}, tokens read back {data['tokens_read_back']}, "
                          f"wall time {data['wall_s']} s, protocol retries {data['protocol_retries']}, "
                          f"clone cleanup failures {data['clone_cleanup_failures']}.", ""])
            lines.extend([data["sum_check"] + ".", ""])
            over = data["over_search"]
            if over.get("available") is False:
                lines.extend(["over-search unavailable: coverage failed", ""])
            else:
                lines.extend([f"Over-search — {over['facts']} in-view facts, {over['calls']} tool calls.", ""])
                if over["probes"]:
                    lines.extend(table(("Probe", "Answer", "Tool calls"),
                                       ((p["probe"], p["answer"], p["tool_calls"]) for p in over["probes"])))
            lines.extend(["Traps", ""])
            lines.extend(table(("Probe", "Answer", "Abstained", "Carries value"),
                               ((t["probe"], t["answer"], t["abstain"], t["carries_value"]) for t in data["traps"])))
            lines.extend(["Misses beside the gold", ""])
            lines.extend(table(("Probe", "Class", "Gold", "Answer", "Plain answer", "Tools"),
                               ((p["probe"], p["class"], p["gold"], p["answer"], p["plain_answer"],
                                 tools_text(p["tools"])) for p in data["misses"])))
            if "class_changes" in data:
                lines.extend(["Class changes from the base open view", ""])
                keys = ("probe", "base_class", "base_answer", "exact_class", "exact_answer")
                lines.extend(table(("Probe", "Base class", "Base answer", "Exact-call class", "Exact-call answer"),
                                   ((p[key] for key in keys) for p in data["class_changes"])))
    return lines


def markdown(report):
    oracle = report["reader"] == "oracle"
    first = next(iter(report["checkpoints"].values()))
    arm = report.get("arm", PAIRED_ARM)
    open_name = f"{arm}-open"
    variants = [name for name in first["views"] if name.startswith(f"{open_name}@")]
    out = ["# Track S paired-view scores" if variants else "# Track S four-view scores", "",
           f"Seed {report['seed']}, summary {report['lane']}, reader {report['reader']}. "
           + ("Fake routes exercise replay and scoring only." if report["reader"] == "fake" else ""), ""]
    out.extend(["Each cell shows strict score, then right value given. The second score accepts the current value "
                "without its reason or with backticks and can be lower than the strict score when an answer also "
                "names the stale value.", ""])
    if oracle:
        out.extend(["Oracle cells also show the literal count.", ""])
    if arm.startswith("LCMX-deep-"):
        out.extend([DEEP_ARM_NOTE, ""])
    if arm in PRESSURE_ARMS:
        out.extend([PRESSURE_ARM_NOTE, ""])
    if "offered_tools" in report:
        out.extend(["Open-view tools offered — " + ", ".join(report["offered_tools"]), ""])
        guidance = report["guidance"]
        out.extend([f"Open-view recall guidance — {guidance['source']}, SHA-256 `{guidance['sha256']}`.", ""])
    for name, settings in report.get("open_reader_settings", {}).items():
        guidance = settings["guidance"]
        out.extend([f"{name} recall guidance — {guidance['source']}, SHA-256 `{guidance['sha256']}`, "
                    f"{guidance['characters']} characters. Tools offered — {', '.join(settings['offered_tools'])}.", ""])
    if mismatches := report.get("open_baseline_mismatches"):
        out.extend([f"Open-view baseline settings differ ({', '.join(mismatches)}).", ""])
    if report.get("error"):
        out.extend([f"Run failed. {report['error']}", ""])
    if report.get("single_ask"):
        out.extend(single_ask_markdown(report))
    omit_c0 = report["reader"] == "sol-low" and all(
        data["views"].get("C0", {}).get("status") == "UNAVAILABLE" for data in report["checkpoints"].values())
    columns = [(f"{cp} {name}", data["views"][name])
               for cp, data in report["checkpoints"].items() for name in data["views"]
               if name != "C0" or not omit_c0]
    headings = [label for label, _ in columns]
    out.extend(["| Fact class | " + " | ".join(headings) + " |",
                "| --- | " + " | ".join("---:" for _ in headings) + " |"])
    for cls in [*columns[0][1]["by_class"], "Total"]:
        values = []
        for _, view in columns:
            cell = view["total"] if cls == "Total" else view["by_class"][cls]
            if cell["correct"] is None:
                values.append("—" if view["status"] == "PARTIAL" else view["status"])
            else:
                pair = f"{cell['correct']}/{cell['scored']}, {cell['right_value_given']}/{cell['scored']}"
                values.append(f"{pair} (literal {cell['literal']})" if oracle else pair)
        out.append(f"| {cls} | " + " | ".join(values) + " |")
    if any(view["status"] == "PARTIAL" for _, view in columns):
        counts = [str(view.get("failed_batch_count", "—")) for _, view in columns]
        out.append("| Failed batches | " + " | ".join(counts) + " |")
        unscored = [str(view.get("facts_not_scored", "—")) for _, view in columns]
        out.append("| Facts not scored | " + " | ".join(unscored) + " |")
    for cp, data in report["checkpoints"].items():
        out.extend(["", f"## Checkpoint {cp}", ""])
        if bar := data.get("route_bar"):
            out.append(f"- Summary route bar: {bar['line']}.")
            out.extend(f"  - Node {hit['node_id']}: {hit['marker']}" for hit in bar["hits"])
        baseline = data["plain_baseline"]
        if baseline and baseline.get("status") == "SKIPPED":
            out.append(f"- Plain baseline comparison skipped. {baseline['reason']}")
        elif baseline:
            out.append(f"- Plain baseline matched {baseline['matching_probes']} probes "
                       f"with a strict score of {baseline['correct']}/{baseline['denominator']}.")
        for name, view in data["views"].items():
            if view["status"] == "PARTIAL":
                detail = ""
                if view["failed_batch_count"]:
                    detail = (f" across {view['failed_batch_count']} failed batch(es). "
                              f"{batch_reasons(view['failed_batches'])}")
                out.append(f"- {name} — PARTIAL. {view['facts_not_scored']} facts not scored" + (detail or "."))
                out.append(f"  - Only the unfiltered scorecard was saved at `{view['raw_scorecard']}`.")
                for pid, reason in view["unscored_probes"].items():
                    out.append(f"  - {pid}: {reason}")
            elif view["status"] != "OK":
                out.append(f"- {name} — {view['status']}. {view.get('reason', '')}")
            if oracle and "mismatches" in view:
                mismatches = view["mismatches"]
                out.append(f"- {name} literal/scorer mismatches: {len(mismatches)}"
                           + (f" ({', '.join(m['probe_id'] for m in mismatches)})" if mismatches else "") + ".")
                if name == open_name or name in variants:
                    prefix = f"{name} — " if variants else ""
                    out.append(f"- {prefix}Gold strings present only in open tool replies: {len(view['tool_only'])}.")
        if data.get("loss_error"):
            out.extend(["", f"Loss map unavailable at this checkpoint: {data['loss_error']}"])
        if "loss_by_view" in data:
            out.extend(loss_markdown(data))
            out.extend(compression_markdown(data, report.get("reference_compression")))
        tool_views = (open_name, *variants) if report.get("single_ask") else variants or (open_name,)
        for name in tool_views:
            prefix = f"{name} — " if variants else ""
            flips = data["flips"].get(name) if variants else data["flips"]
            if flips:
                out.append(f"- {prefix}Open-only correct {len(flips['open_only'])}, "
                           f"plain-only correct {len(flips['plain_only'])} across {flips['comparable']} paired facts.")
            tools = data["open_tools"].get(name, {}) if variants else data["open_tools"]
            totals = data["views"][name].get("tool_totals")
            if totals is not None:
                out.append(f"- {name} tool totals — rejected {totals['rejected']}, refused {totals['refused']}.")
            for batch, stats in tools.items():
                out.append(f"- {prefix}{batch} used {stats['calls']} tool slots, dispatched {stats['dispatched']}, "
                           f"rejected {stats['rejected']}, refused {stats['refused']}, cap "
                           f"{'hit' if stats['cap_hit'] else 'clear'}.")
    second_passes = [(cp, name, cell["second_pass"]) for cp, data in report["checkpoints"].items()
                     for name, cell in data["views"].items() if "second_pass" in cell]
    if second_passes:
        out.extend(["", "## Second pass (tool views)", "",
                    "| Checkpoint | View | Unknowns (facts/traps/other) | Searched | Recovered strict | "
                    "Recovered right value | Traps abstaining (view / plain) | Wrong but not re-asked | "
                    "Reader calls | Tokens (prompt/completion/read back) |",
                    "| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- |"])
        for cp, name, second in second_passes:
            unknowns = "/".join(str(len(second["unknown_ids"][key])) for key in ("facts", "traps", "other"))
            traps = " / ".join(str(second[key]) if second[key] is not None else "—"
                               for key in ("traps_abstaining", "traps_abstaining_plain"))
            tokens = "/".join(str(second[key]) if second[key] is not None else "—"
                              for key in ("prompt_tokens", "completion_tokens", "tokens_read_back"))
            out.append(f"| {cp} | {name} | {unknowns} | {len(second['searched'])} | "
                       f"{len(second['recovered_strict'])} | {len(second['recovered_right_value'])} | {traps} | "
                       f"{len(second['wrong_not_reasked'])} | {second['reader_calls']} | {tokens} |")
    return "\n".join(out) + "\n"


def loss_markdown(data):
    lines = ["", "### Fact loss by view and class", "",
             "| View | Class | Absent from summaries and raw | Present but not answered | Answered | "
             "Recovered by the tool view | Miss: wrong value | Miss: abstained | Miss: right value incomplete |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, classes in data["loss_by_view"].items():
        for cls, counts in classes.items():
            lines.append(f"| {name} | {cls} | {counts['absent']} | {counts['present_not_answered']} | "
                         f"{counts['answered']} | {counts['recovered_by_tool_view']} | {counts['wrong_value']} | "
                         f"{counts['abstained']} | {counts['right_value_incomplete']} |")
    if data.get("loss_by_covering_depth"):
        lines.extend(["", "### Survival by covering depth", "",
                      "The covering depth is the depth of the deepest summary that covers the fact (`raw`: no summary "
                      "covers it; `none`: not in the view).", "",
                      "| View | Covering depth | Answered | Recovered by the tool view | Miss: wrong value | "
                      "Miss: abstained | Miss: right value incomplete | Absent from summaries and raw |",
                      "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for name, depths in data["loss_by_covering_depth"].items():
            for key in sorted(depths, key=lambda k: (not k.isdigit(), int(k) if k.isdigit() else 0, k)):
                c = depths[key]
                lines.append(f"| {name} | {key} | {c['answered']} | {c['recovered_by_tool_view']} | {c['wrong_value']} | "
                             f"{c['abstained']} | {c['right_value_incomplete']} | {c['absent']} |")
    depth = data["max_depth"]
    by_depth = ", ".join(f"{k}: {v}" for k, v in sorted(data.get("facts_by_frontier_depth", {}).items()))
    lines.extend(["", "### Nodes by depth", "", f"Maximum depth reached: {depth if depth is not None else '—'}."
                  + ("" if depth is not None else " No summary node at this checkpoint: the view is uncompacted.")
                  + f" Facts by the depth of the node covering them: {by_depth or '—'}.", "",
                  "| Depth | Nodes |", "| ---: | ---: |"])
    for depth, count in data["node_count_by_depth"].items():
        lines.append(f"| {depth} | {count} |")
    lines.extend(["", "### Compression per merge", "",
                  "| Depth | Node | Children | Input tokens | Output tokens | Input / output | Budget | Output / budget |",
                  "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for depth, group in data["compression_by_depth"].items():
        for merge in group["merges"]:
            source, result = merge["input_tokens"], merge["output_tokens"]
            ratio = f"{source / result:.2f}" if result else "—"
            lines.append(f"| {depth} | {merge['node_id']} | {merge.get('children', '—')} | {source} | {result} | {ratio} "
                         f"| {merge.get('budget_tokens', '—')} | {merge.get('budget_fill', 0):.2f} |")
        ratio = f"{group['ratio']:.2f}" if group["ratio"] is not None else "—"
        fill = group.get("budget_fill_median")
        lines.append(f"| {depth} | Total | — | {group['input_tokens']} | {group['output_tokens']} | {ratio} | — "
                     f"| {'median ' + format(fill, '.2f') if fill is not None else '—'} |")
    lines.append("")
    return lines


def compression_markdown(data, reference):
    measured = {"0": data["leaf_compression"], **data["compression_by_depth"]}
    comparison = {} if reference is None else {"0": reference["leaf"], **reference["merge"]}
    columns = ["Depth", "Count", "Ratio median", "Ratio min", "Ratio max", "Median node tokens"]
    if reference is not None:
        columns.extend(["Ratio median (reference store)", "Median node tokens (reference store)"])
    lines = ["", "### Leaf and merge compression", "", "| " + " | ".join(columns) + " |",
             "| " + " | ".join(["---"] + ["---:"] * (len(columns) - 1)) + " |"]
    for depth in sorted(measured.keys() | comparison.keys(), key=lambda key: (len(key), key)):
        stats = measured.get(depth, {})
        values = [stats.get(key) for key in ("count", "ratio_median", "ratio_min", "ratio_max", "node_tokens_median")]
        formats = ["d", ".2f", ".2f", ".2f", "g"]
        if reference is not None:
            cell = comparison.get(depth, {})
            values.extend([cell.get("ratio_median"), cell.get("node_tokens_median")])
            formats.extend([".2f", "g"])
        label = "0 (leaf)" if depth == "0" else depth
        cells = [format(value, spec) if value is not None else "—" for value, spec in zip(values, formats)]
        lines.append("| " + " | ".join([label, *cells]) + " |")
    return lines + [""]


def read_reference_compression(ap, path):
    try:
        reference = load(path)
        if not isinstance(reference, dict) or set(reference) != {"leaf", "merge"}:
            raise ValueError("expected an object with leaf and merge keys")
        merges = reference["merge"]
        if not isinstance(merges, dict) or any(not re.fullmatch(r"[1-9][0-9]*", depth) for depth in merges):
            raise ValueError("merge must map positive depth strings to medians")
        for stats in (reference["leaf"], *merges.values()):
            if (not isinstance(stats, dict) or set(stats) - {"ratio_median", "node_tokens_median"}
                    or any(type(value) not in (int, float) or not isfinite(value) for value in stats.values())):
                raise ValueError("expected finite numeric ratio_median and/or node_tokens_median values")
    except (OSError, ValueError, OverflowError) as exc:
        ap.error(f"--reference-compression: {exc}")
    return reference


def read_guidance(ap, values, include_policy, open_name=OPEN):
    guidance = {}
    for value in values:
        label, separator, path_string = value.partition("=")
        if not separator or "/" in label:
            path = Path(value)
            label = path.stem
        else:
            path = Path(path_string)
        if label == "policy" or not re.fullmatch(r"[A-Za-z0-9_-]+", label):
            ap.error(f"--guidance-file {value}: invalid or reserved label {label!r}")
        name = f"{open_name}@{label}"
        if name in guidance:
            ap.error(f"--guidance-file {value}: duplicate label {label!r}")
        try:
            text = path.read_bytes().decode("utf-8")
        except (OSError, UnicodeError) as exc:
            ap.error(f"--guidance-file {path}: cannot read UTF-8 guidance ({exc})")
        if len(text) > 16_000:
            ap.error(f"--guidance-file {path}: guidance exceeds 16,000 characters")
        guidance[name] = text
    if guidance and include_policy:
        guidance[f"{open_name}@policy"] = None
    return guidance


def open_view_names(args, arm):
    base = f"{arm}-open"
    if getattr(args, "exact_call_view", False):
        return base, f"{base}@exactcall"
    return tuple(args.guidance_views) or (base,)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--route-smoke", action="store_true", help="send one fixed summary request without replay or readers")
    ap.add_argument("--arm", choices=PAIRED_ARMS, help=f"paired store arm (default: {PAIRED_ARM})")
    ap.add_argument("--no-controls", action="store_true", help="skip the C0 and C1 readers")
    ap.add_argument("--single-ask", action="store_true", help="ask every open-view probe once at row 304")
    ap.add_argument("--exact-call-view", action="store_true", help="add an open view with exact lcm_expand calls")
    ap.add_argument("--lane", required=True, help="fake, codex-sol, codex:<model>[:<effort>], or claude:<model>")
    ap.add_argument("--reader", choices=("fake", "oracle", "sol-low"))
    ap.add_argument("--baseline", type=Path,
                    help="standalone directory with score-176.json and score-304.json, or paired output with views.json")
    ap.add_argument("--reference-compression", type=Path, metavar="PATH",
                    help="JSON file of leaf and per-depth merge medians for side-by-side compression reporting")
    ap.add_argument("--guidance-file", action="append", default=[], metavar="[LABEL=]PATH",
                    help="UTF-8 recall guidance (up to 16,000 characters each); repeat for more open views")
    ap.add_argument("--default-guidance", action="store_true", help="include the product policy alongside guidance files")
    ap.add_argument("--rerender-from", type=Path, metavar="OUT",
                    help="score a previous run's stored outputs (its --out directory) under this driver without "
                         "replaying; the stored arm settings, summary route and material must equal this run's")
    args = ap.parse_args(argv)
    if not args.route_smoke and (args.seed is None or args.reader is None):
        ap.error("--seed and --reader are required for replay")
    if args.exact_call_view and not args.single_ask:
        ap.error("--exact-call-view requires --single-ask")
    if args.single_ask and not args.no_controls:
        ap.error("--single-ask requires --no-controls")
    if args.single_ask and (args.guidance_file or args.default_guidance):
        ap.error("--single-ask uses the product recall policy")
    checkpoints = SINGLE_ASK_CHECKPOINTS if args.single_ask else CHECKPOINTS
    try:
        summary_route = seam.lane_route(args.lane, default_effort="low")
    except ValueError as exc:
        ap.error(str(exc))
    if args.lane in ("glm", "codex-astra"):
        ap.error("use fake, codex-sol, codex:<model>[:<effort>], or claude:<model> for paired scoring")
    arm_selected = args.arm is not None
    args.arm = args.arm or PAIRED_ARM
    if args.rerender_from and (args.guidance_file or args.default_guidance):
        ap.error("--rerender-from re-scores the stored product-policy tool view only; it takes no guidance options")
    args.guidance_views = ({} if args.single_ask else
                           read_guidance(ap, args.guidance_file, args.default_guidance, f"{args.arm}-open"))
    reference = (read_reference_compression(ap, args.reference_compression)
                 if args.reference_compression is not None else None)
    out = args.out.resolve()
    try:
        out.mkdir(parents=True)
    except FileExistsError:
        print(f"{out}: output path already exists. Use a fresh output directory.", file=sys.stderr)
        return 1
    if args.route_smoke:
        return route_smoke(args.lane, resolve_arm(args.arm), out)
    report = dict(seed=args.seed, lane=args.lane, reader=args.reader, material_sha256=None, checkpoints={})
    if args.single_ask:
        report.update(single_ask=True, exact_call_view=args.exact_call_view, checkpoint_rows=list(checkpoints))
    if arm_selected or args.no_controls:
        report["arm"] = args.arm
    if arm_selected or args.no_controls or ":" in args.lane:
        report["summary_route"] = summary_route
    if reference is not None:
        report["reference_compression"] = reference
    facts = []
    try:
        if (args.lane == "fake") != (args.reader in ("fake", "oracle")) or (args.baseline and args.reader != "fake"):
            raise ValueError("use fake/fake, fake/oracle, or a CLI summary lane with sol-low; --baseline requires fake/fake")
        material_root = Path(os.environ["TRACK_S_MATERIAL"]).resolve()
        material = material_root / f"seed-{args.seed}"
        manifest_path = material / "material.manifest.json"
        material_sha, manifest = digest(manifest_path), load(manifest_path)
        if manifest["material_version"] != "track-s-v3" or manifest["seed"] != args.seed or manifest["mode"] != "decision":
            rows = "row 304" if args.single_ask else "rows 176 and 304"
            raise ValueError(f"use full Track S v3 seed material for {rows}")
        for name, pinned_hash in manifest["shas"].items():
            if digest(material / name) != pinned_hash:
                raise ValueError(f"material hash mismatch for {name}")
        facts = load(material / "facts.json")
        if max(f["row_index"] for f in facts) > min(checkpoints):
            raise ValueError("the v3 scorer requires all scheduled facts by the first checkpoint")
        report["material_sha256"] = material_sha
        (out / "scores").mkdir(exist_ok=True)
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        for cp in checkpoints:
            report["checkpoints"][cp] = failed_checkpoint(
                facts, exc, open_view_names(args, args.arm), args.arm, () if args.no_controls else tuple(CONTROLS),
                single_ask=args.single_ask)
    else:
        replay_checkpoints(args, report, out, material, material_sha, manifest["shas"], facts)
    write_json(out / "views.json", report)
    (out / "views.md").write_text(markdown(report))
    statuses = {view["status"] for data in report["checkpoints"].values() for view in data["views"].values()}
    invalid_route = any(data.get("status") == "SUMMARY_ROUTE_INVALID" for data in report["checkpoints"].values())
    if (invalid_route or report.get("error") or statuses - {"OK", "UNAVAILABLE", "PARTIAL"}
            or any(data.get("status") == "FAILED" for data in report["checkpoints"].values())):
        return 1
    return 3 if "PARTIAL" in statuses else 0


def failed_checkpoint(facts, exc, open_names, arm, controls, *, single_ask=False):
    views = {name: failed_view(facts, exc) for name in (*controls, arm, *open_names)}
    if not single_ask:
        for name in open_names:
            views[name]["second_pass"] = second_pass_summary(())
    return dict(snapshot_sha256=None, truth_sha256=None, route_bar=route_bar_result(0, []),
                views=views,
                open_tools={}, flips=None if open_names == (f"{arm}-open",) else dict.fromkeys(open_names),
                plain_baseline=None, **({"status": "FAILED"} if single_ask else {}))


def reader_effort_mismatches(saved, *, single_ask=False):
    """Views whose stored reader read-back effort differs from what this run's reader settings request."""
    if single_ask:
        plain, second = "low", os.environ.get("S2_SECOND_PASS_READER_EFFORT", "low")
    else:
        plain, second = SolLowReader.requested_effort(), SolLowReader.requested_effort(second_pass=True)
    return sorted({f"{name} ({readback.get('effort')})"
                   for views in (saved.get("reader_readbacks") or {}).values()
                   for name, readback in views.items()
                   if readback.get("effort") not in (None, second if "-open" in name else plain)})


def copy_stored_run(source, run, arm, material, report, lane, route):
    """Copy a previous run's stored views directory for re-scoring, after checking it is the same instrument."""
    source = Path(source).resolve()
    stored_run = source / "lcmx-runs" / arm / material.name / "views"
    if not (source / "views.json").is_file() or not (stored_run / "summary.json").is_file():
        raise ValueError(f"stored run differs in arm: no stored {arm} run under {source.name}")
    previous = load(source / "views.json")
    saved = load(stored_run / "summary.json")
    expected = resolve_arm(arm)["env"]
    checks = {"arm": (previous.get("arm", PAIRED_ARM), arm),
              "arm settings": (saved.get("arm", {}).get("env"), expected),
              "summary lane": (saved.get("lane"), lane),  # the lane string also says whether an effort is forced
              "summary route": (saved.get("summary_route"), route),
              "material": (previous.get("material_sha256"), report.get("material_sha256")),
              "reader": (previous.get("reader"), report.get("reader")),
              "single ask": (previous.get("single_ask", False), report.get("single_ask", False)),
              "exact-call view": (previous.get("exact_call_view", False), report.get("exact_call_view", False))}
    differing = [name for name, (old, new) in checks.items() if old != new]
    if efforts := reader_effort_mismatches(saved, single_ask=report.get("single_ask", False)):
        differing.append("reader effort: " + ", ".join(efforts))
    if differing:
        raise ValueError("stored run differs in " + ", ".join(differing))
    shutil.copytree(stored_run, run, symlinks=True)
    return dict(views_sha256=digest(source / "views.json"), product_sha=saved.get("worktree_head"))


def replay_checkpoints(args, report, out, material, material_sha, material_shas, facts):
    arm = getattr(args, "arm", PAIRED_ARM)
    controls = () if getattr(args, "no_controls", False) else tuple(CONTROLS)
    single_ask = getattr(args, "single_ask", False)
    checkpoints = SINGLE_ASK_CHECKPOINTS if single_ask else CHECKPOINTS
    run = out / "lcmx-runs" / arm / material.name / "views"
    env = dict(os.environ, TRACK_S_OUT=str(out), S2_RUN_ROOT=str(out / "lcmx-runs"), TRACK_S_MATERIAL=str(material.parent))
    cmd = [sys.executable, "-B", str(KIT / "s2" / "run_s_lcmx.py"), "--paired-views",
           "--arm", arm, "--seed", str(args.seed), "--run", "views", "--lane", args.lane,
           "--reader", args.reader, "--turn-end-notify", "--checkpoints", ",".join(map(str, checkpoints))]
    replay_input = {}
    open_names = open_view_names(args, arm)
    if not controls:
        cmd.append("--no-controls")
    if single_ask:
        cmd.append("--single-ask")
    if getattr(args, "exact_call_view", False):
        cmd.append("--exact-call-view")
    if args.guidance_views:
        cmd.append("--guidance-views-stdin")
        replay_input["input"] = json.dumps(args.guidance_views).encode("utf-8")

    def report_error(message):
        report["error"] = "\n".join(filter(None, (report.get("error"), message)))

    try:
        if getattr(args, "rerender_from", None):
            report["rerendered_from"] = copy_stored_run(args.rerender_from, run, arm, material, report, args.lane,
                                                        seam.lane_route(args.lane, default_effort="low"))
        else:
            subprocess.run(cmd, env=env, check=True, **replay_input)
    except ValueError as exc:
        report["error"] = f"Re-render refused: {exc}"
    except subprocess.CalledProcessError as exc:
        report["error"] = f"Paired replay exited {exc.returncode}. See the runner output."
    except OSError as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    try:
        summary = run / "summary.json"
        if summary.is_file():
            saved = load(summary)
            if "summary_route" in report and "summary_route" in saved:
                report["summary_route"] = saved["summary_route"]
            if "reader_readbacks" in saved and ("summary_route" in report or os.environ.get("S2_SECOND_PASS_READER_EFFORT")):
                report["reader_readbacks"] = saved["reader_readbacks"]
            for key in ("offered_tools", "guidance", "open_reader_settings"):
                if key in saved:
                    report[key] = saved[key]
        baseline, baseline_skip = args.baseline, None
        if baseline and (baseline / "views.json").is_file():
            previous = load(baseline / "views.json")
            if differences := reader_setting_diffs(previous, report):
                report["open_baseline_mismatches"] = differences
            plain_fields = ("reader", "lane", "material_sha256")
            mismatches = [field for field in plain_fields if previous.get(field) != report[field]]
            if previous.get("arm", PAIRED_ARM) != arm:
                mismatches.append("arm")
            if mismatches:
                baseline_skip = f"Plain-view baseline settings differ ({', '.join(mismatches)})."
        for name, pinned_hash in {**material_shas, "material.manifest.json": material_sha}.items():
            if digest(material / name) != pinned_hash:
                raise ValueError(f"material changed during replay: {name}")
    except Exception as exc:
        report_error(f"{type(exc).__name__}: {exc}")
        for cp in checkpoints:
            report["checkpoints"][cp] = failed_checkpoint(facts, exc, open_names, arm, controls, single_ask=single_ask)
        return
    for cp in checkpoints:
        try:
            report["checkpoints"][cp] = report_checkpoint(
                run, material, material_sha, facts, out, cp, baseline, oracle=args.reader == "oracle",
                open_names=open_names, baseline_skip=baseline_skip, arm=arm, controls=controls,
                coverage="summary_route" in report or "reference_compression" in report, single_ask=single_ask)
        except Exception as exc:
            report["checkpoints"][cp] = failed_checkpoint(facts, exc, open_names, arm, controls, single_ask=single_ask)


if __name__ == "__main__":
    raise SystemExit(main())
