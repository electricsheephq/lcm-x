#!/usr/bin/env python3
"""Replay one Track S v3 seed and score four views at rows 176 and 304."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from compare_release_row import reader_setting_diffs
from s2.s2lib.arms import PAIRED_ARM, PAIRED_VIEWS
from s2.s2lib.reader import RUNAWAY_GUARD, flatten
from scorer.score_s import normalize, score

KIT = Path(__file__).resolve().parent
CHECKPOINTS = (176, 304)
OPEN = PAIRED_VIEWS[-1]


def load(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def paired_truth(directory, checkpoint, material_sha, snapshot_sha):
    summary = load(directory / "summary.json")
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
        results[pid] = correctness[pid] or bool(value and value in given and (not stale or stale not in given))
    return results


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


def compare_plain(baseline, scorecard, checkpoint):
    metric = "facts_kept"
    if (baseline["checkpoint_row"] != checkpoint or baseline["seed"] != scorecard["seed"]
            or baseline["arm"] != PAIRED_ARM or baseline["reader"] != "FAKE"):
        raise ValueError(f"cp-{checkpoint}: baseline pin mismatch")
    before, after = baseline["metrics"][metric], scorecard["metrics"][metric]
    changed = sorted(pid for pid in baseline["probes"].keys() | scorecard["probes"].keys()
                     if baseline["probes"].get(pid) != scorecard["probes"].get(pid))
    if before != after or changed:
        raise ValueError(f"I1 failed at cp-{checkpoint}: baseline {before['correct']}/{before['denominator']}, "
                         f"driver {after['correct']}/{after['denominator']}; differing probes: {changed}")
    return dict(correct=after["correct"], denominator=after["denominator"], matching_probes=len(scorecard["probes"]))


def probe_coverage(rows):
    batches = {}
    for row in rows:
        batches.setdefault(row["batch_id"], []).append(row)
    failures, excluded = {}, {}
    for batch, items in batches.items():
        unanswered = [row for row in items if row["answer"] is None or
                      isinstance(row["answer"], str) and not row["answer"].strip()]
        if len(unanswered) == len(items):
            failures[batch] = sorted({row["error"] or row["status"] for row in items if row["status"] != "OK"}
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


def report_checkpoint(run, material, material_sha, facts, out, checkpoint, baseline, oracle=False):
    cp = f"cp-{checkpoint}"
    snap = digest(run / cp / "store" / "lcm.db")
    views = dict.fromkeys(PAIRED_VIEWS)
    scored, truth, open_tools, comparison = {}, None, {}, None
    for name in (PAIRED_ARM, *(view for view in PAIRED_VIEWS if view != PAIRED_ARM)):
        directory = (run if name == PAIRED_ARM else run / "views" / name) / cp
        try:
            if name == OPEN:
                open_tools = tool_batches(directory)
            rows, view_truth = paired_truth(directory, checkpoint, material_sha, snap)
            if truth is not None and view_truth != truth:
                raise ValueError(f"{directory}: checkpoint probe truth differs from the paired views")
            truth = view_truth
            failures, excluded = probe_coverage(rows)
            if all(row["status"] == "UNAVAILABLE" for row in rows):
                reasons = sorted({reason for group in failures.values() for reason in group})
                views[name] = dict(status="UNAVAILABLE", reason="; ".join(reasons), **fact_counts(facts))
                continue
            batch_details = dict(failed_batch_count=len(failures), failed_batches=failures)
            if excluded:
                batch_details.update(facts_not_scored=sum(fact["id"] in excluded for fact in facts),
                                     unscored_probes=excluded)
            if failures.keys() == {row["batch_id"] for row in rows}:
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
                cell.update(literal_counts(directory, selected, rows, card, cell, name == OPEN))
            baseline_match = None
            if name == PAIRED_ARM and baseline and not excluded:
                baseline_report = baseline / "views.json"
                paired_baseline = baseline_report.is_file()
                baseline_card = (baseline / "scores" / f"{cp}-{name}.json" if paired_baseline
                                 else baseline / f"score-{checkpoint}.json")
                baseline_view = {}
                if paired_baseline and not baseline_card.is_file():
                    baseline_views = load(baseline_report).get("checkpoints", {}).get(str(checkpoint), {}).get("views", {})
                    baseline_view = baseline_views.get(name, {})
                if baseline_view.get("status") == "PARTIAL":
                    baseline_match = dict(status="SKIPPED", reason="Baseline plain view was PARTIAL.")
                else:
                    baseline_match = compare_plain(load(baseline_card), card, checkpoint)
            if not excluded:
                raw_card.replace(out / "scores" / f"{cp}-{name}.json")
            if baseline_match is not None:
                comparison = baseline_match
            views[name], scored[name] = cell, correctness
        except Exception as exc:
            views[name] = failed_view(facts, exc)
    flips = None
    if scored.keys() >= {PAIRED_ARM, OPEN}:
        plain, opened = scored[PAIRED_ARM], scored[OPEN]
        paired = [pid for pid in plain if pid in opened]
        flips = dict(open_only=[pid for pid in paired if opened[pid] and not plain[pid]],
                     plain_only=[pid for pid in paired if plain[pid] and not opened[pid]],
                     comparable=len(paired))
    truth_sha = hashlib.sha256(json.dumps(truth).encode()).hexdigest() if truth is not None else None
    return dict(snapshot_sha256=snap, truth_sha256=truth_sha,
                views=views, open_tools=open_tools, flips=flips, plain_baseline=comparison)


def markdown(report):
    oracle = report["reader"] == "oracle"
    out = ["# Track S four-view scores", "",
           f"Seed {report['seed']}, summary {report['lane']}, reader {report['reader']}. "
           + ("Fake routes exercise replay and scoring only." if report["reader"] == "fake" else ""), ""]
    out.extend(["Each cell shows strict score, then right value given. The second score also accepts the "
                "current value without its reason or with backticks, provided the stale value is absent.", ""])
    if oracle:
        out.extend(["Oracle cells also show the literal count.", ""])
    if "offered_tools" in report:
        out.extend(["Open-view tools offered — " + ", ".join(report["offered_tools"]), ""])
        guidance = report["guidance"]
        out.extend([f"Open-view recall guidance — {guidance['source']}, SHA-256 `{guidance['sha256']}`.", ""])
    if report.get("error"):
        out.extend([f"Run failed. {report['error']}", ""])
    omit_c0 = report["reader"] == "sol-low" and all(
        data["views"]["C0"]["status"] == "UNAVAILABLE" for data in report["checkpoints"].values())
    columns = [(f"{cp} {name}", data["views"][name])
               for cp, data in report["checkpoints"].items() for name in PAIRED_VIEWS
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
        baseline = data["plain_baseline"]
        if baseline and baseline.get("status") == "SKIPPED":
            out.append(f"- Plain baseline comparison skipped. {baseline['reason']}")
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
                if name == OPEN:
                    out.append(f"- Gold strings present only in open tool replies: {len(view['tool_only'])}.")
        if flips := data["flips"]:
            out.append(f"- Open-only correct {len(flips['open_only'])}, plain-only correct {len(flips['plain_only'])} "
                       f"across {flips['comparable']} paired facts.")
        for batch, stats in data["open_tools"].items():
            out.append(f"- {batch} used {stats['calls']} tool slots, dispatched {stats['dispatched']}, "
                       f"rejected {stats['rejected']}, refused {stats['refused']}, cap "
                       f"{'hit' if stats['cap_hit'] else 'clear'}.")
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lane", choices=("fake", "codex-sol"), required=True)
    ap.add_argument("--reader", choices=("fake", "oracle", "sol-low"), required=True)
    ap.add_argument("--baseline", type=Path,
                    help="standalone directory with score-176.json and score-304.json, or paired output with views.json")
    ap.add_argument("--guidance-file", type=Path, help="UTF-8 recall guidance for the open view (up to 16,000 characters)")
    args = ap.parse_args(argv)
    args.guidance_text = None
    if args.guidance_file is not None:
        try:
            args.guidance_text = args.guidance_file.read_bytes().decode("utf-8")
        except (OSError, UnicodeError) as exc:
            ap.error(f"--guidance-file {args.guidance_file}: cannot read UTF-8 guidance ({exc})")
        if len(args.guidance_text) > 16_000:
            ap.error(f"--guidance-file {args.guidance_file}: guidance exceeds 16,000 characters")
    out = args.out.resolve()
    try:
        out.mkdir(parents=True)
    except FileExistsError:
        print(f"{out}: output path already exists. Use a fresh output directory.", file=sys.stderr)
        return 1
    report = dict(seed=args.seed, lane=args.lane, reader=args.reader, material_sha256=None, checkpoints={})
    facts = []
    try:
        if (args.lane == "fake") != (args.reader in ("fake", "oracle")) or (args.baseline and args.reader != "fake"):
            raise ValueError("use fake/fake, fake/oracle, or codex-sol/sol-low; --baseline requires fake/fake")
        material_root = Path(os.environ["TRACK_S_MATERIAL"]).resolve()
        material = material_root / f"seed-{args.seed}"
        manifest_path = material / "material.manifest.json"
        material_sha, manifest = digest(manifest_path), load(manifest_path)
        if manifest["material_version"] != "track-s-v3" or manifest["seed"] != args.seed or manifest["mode"] != "decision":
            raise ValueError("use full Track S v3 seed material for rows 176 and 304")
        for name, pinned_hash in manifest["shas"].items():
            if digest(material / name) != pinned_hash:
                raise ValueError(f"material hash mismatch for {name}")
        facts = load(material / "facts.json")
        if max(f["row_index"] for f in facts) > min(CHECKPOINTS):
            raise ValueError("the v3 scorer requires all scheduled facts by the first checkpoint")
        report["material_sha256"] = material_sha
        (out / "scores").mkdir(exist_ok=True)
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        for cp in CHECKPOINTS:
            report["checkpoints"][cp] = failed_checkpoint(facts, exc)
    else:
        replay_checkpoints(args, report, out, material, material_sha, manifest["shas"], facts)
    write_json(out / "views.json", report)
    (out / "views.md").write_text(markdown(report))
    statuses = {view["status"] for data in report["checkpoints"].values() for view in data["views"].values()}
    if report.get("error") or statuses - {"OK", "UNAVAILABLE", "PARTIAL"}:
        return 1
    return 3 if "PARTIAL" in statuses else 0


def failed_checkpoint(facts, exc):
    return dict(snapshot_sha256=None, truth_sha256=None, views={name: failed_view(facts, exc) for name in PAIRED_VIEWS},
                open_tools={}, flips=None, plain_baseline=None)


def replay_checkpoints(args, report, out, material, material_sha, material_shas, facts):
    run = out / "lcmx-runs" / PAIRED_ARM / material.name / "views"
    env = dict(os.environ, TRACK_S_OUT=str(out), S2_RUN_ROOT=str(out / "lcmx-runs"), TRACK_S_MATERIAL=str(material.parent))
    cmd = [sys.executable, "-B", str(KIT / "s2" / "run_s_lcmx.py"), "--paired-views",
           "--arm", PAIRED_ARM, "--seed", str(args.seed), "--run", "views", "--lane", args.lane,
           "--reader", args.reader, "--turn-end-notify", "--checkpoints", ",".join(map(str, CHECKPOINTS))]
    replay_input = {}
    if args.guidance_text is not None:
        cmd.append("--guidance-stdin")
        replay_input["input"] = args.guidance_text.encode("utf-8")

    def report_error(message):
        report["error"] = "\n".join(filter(None, (report.get("error"), message)))

    try:
        subprocess.run(cmd, env=env, check=True, **replay_input)
    except subprocess.CalledProcessError as exc:
        report["error"] = f"Paired replay exited {exc.returncode}. See the runner output."
    except OSError as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    try:
        summary = run / "summary.json"
        if summary.is_file():
            saved = load(summary)
            report.update(offered_tools=saved["offered_tools"], guidance=saved["guidance"])
        baseline = args.baseline
        if baseline and (baseline / "views.json").is_file():
            differences = reader_setting_diffs(load(baseline / "views.json"), report)
            if differences:
                report_error("Incomparable reader settings: " + ", ".join(differences))
                baseline = None
        for name, pinned_hash in {**material_shas, "material.manifest.json": material_sha}.items():
            if digest(material / name) != pinned_hash:
                raise ValueError(f"material changed during replay: {name}")
    except Exception as exc:
        report_error(f"{type(exc).__name__}: {exc}")
        for cp in CHECKPOINTS:
            report["checkpoints"][cp] = failed_checkpoint(facts, exc)
        return
    for cp in CHECKPOINTS:
        try:
            report["checkpoints"][cp] = report_checkpoint(
                run, material, material_sha, facts, out, cp, baseline, oracle=args.reader == "oracle")
        except Exception as exc:
            report["checkpoints"][cp] = failed_checkpoint(facts, exc)


if __name__ == "__main__":
    raise SystemExit(main())
