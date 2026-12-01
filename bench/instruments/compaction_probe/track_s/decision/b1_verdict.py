"""Compute B1 verdicts from offline Track S receipts.

Paths in cells.json are relative to that file. Use an array of cells or an object
with "cells" and "presets". Presets map design labels to deep rows with
target_active, last_unmet_cause, wait_p90, default_wait_p90 and event0_matched
(whether the preset matched D0 before the first pass). A null score_file
declares a cell that did not run or a mechanics-only replay.
"""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import random
import re

SEEDS = (1, 2, 3)
ARMS = ("plain", "open")
INCOMPLETE = {"READER_TRUNCATED", "INCOMPLETE", "MISSING"}
ARM_NAMES = {"plain": "LCMX-env-file", "open": "LCMX-env-file-open"}
DESIGN_RATIOS = {"D0": 0.0, "D33": 0.33}
RULE_KEYS = {"checkpoint", "reader_arms", "resamples", "rng_seed", "qualify_rule",
             "incomplete_items", "incomplete_max_share", "judge_classes"}


def load(path):
    return json.loads(path.read_bytes())


def seed_number(value):
    """Seeds are recorded as "seed-N" by the driver and its reports; accept that form or a bare integer."""
    if type(value) is int:
        return value
    match = re.fullmatch(r"seed-([0-9]+)", value) if isinstance(value, str) else None
    return int(match.group(1)) if match else None


def replay_run_id(directory):
    """The driver's run_id for the replay whose checkpoint directory this is (results.jsonl rows carry it)."""
    file = directory / "results.jsonl"
    ids = {json.loads(line).get("run_id") for line in file.read_text().splitlines() if line.strip()} if file.is_file() else set()
    return ids.pop() if len(ids) == 1 else None


def check_feasibility_runs(replay_runs, report):
    """The feasibility row for a scored replay must be that replay's own run, not another run of the same seed."""
    names = {name: label for label, name in ARM_NAMES.items()}
    for row in report["runs"]:
        if row["context_length"] != 272000 or row["ratio"] not in (0, 0.33):
            continue
        replay = (names.get(row["arm"]), "D33" if row["ratio"] else "D0", seed_number(row["seed"]))
        if replay in replay_runs and str(row["run"]) != str(replay_runs[replay]):
            raise ValueError(f"feasibility run {row['run']!r} for {replay} is not the scored run {replay_runs[replay]!r}")


def check_replay(key, summary):
    """Bind a share directory's summary to the cell it is listed for (arm, seed and depth-target ratio)."""
    reader, arm, design, seed = key
    recorded_arm = (summary.get("arm") or {}).get("name") if isinstance(summary.get("arm"), dict) else summary.get("arm")
    if recorded_arm != ARM_NAMES[arm] or seed_number(summary.get("seed")) != seed:
        raise ValueError(f"summary.json for {key} records arm {recorded_arm!r}, seed {summary.get('seed')!r}")
    if design in DESIGN_RATIOS:
        env = summary.get("effective_lcm_env") or (summary.get("arm") or {}).get("env") or {}
        try:
            ratio = float(env.get("LCM_DEPTH_TARGET_RATIO", 0))
        except (TypeError, ValueError):
            ratio = None
        if ratio != DESIGN_RATIOS[design]:
            raise ValueError(f"summary.json for {key} records depth-target ratio {ratio!r}, not {DESIGN_RATIOS[design]}")


def parse_rules(raw):
    rules = json.loads(raw)
    if not isinstance(rules, dict):
        raise ValueError("rules must be a JSON object")
    if set(rules) != RULE_KEYS:
        missing = sorted(RULE_KEYS - rules.keys())
        unknown = sorted(rules.keys() - RULE_KEYS)
        raise ValueError(f"rules keys: missing {missing}, unknown {unknown}")
    if (type(rules["checkpoint"]) is not int or rules["checkpoint"] < 0
            or type(rules["resamples"]) is not int or rules["resamples"] < 1
            or type(rules["rng_seed"]) is not int
            or rules["reader_arms"] not in (*ARMS, "each", "pooled")
            or rules["qualify_rule"] not in ("met_any", "met_all")
            or rules["incomplete_items"] not in ("inconclusive", "miss", "drop_paired")
            or type(rules["incomplete_max_share"]) not in (int, float)
            or not 0 <= rules["incomplete_max_share"] <= 1
            or not isinstance(rules["judge_classes"], list) or not rules["judge_classes"]
            or not all(isinstance(name, str) for name in rules["judge_classes"])):
        raise ValueError("invalid rules value")
    return rules


def statistic(strata, resamples, rng_seed, arms_per_item=1):
    """Return paired differences and their integer numerators for exact comparisons."""
    n = sum(map(len, strata.values())) * arms_per_item
    if not n:
        return dict(n=0, point=None, lower_bound=None, loss=None, upper_loss_bound=None,
                    point_count=None, bound_count=None)
    samples = [items for _, items in sorted(strata.items()) if items]
    rng = random.Random(rng_seed)
    totals = sorted(sum(sum(rng.choices(items, k=len(items))) for items in samples)
                    for _ in range(resamples))
    point = sum(map(sum, samples))
    bound = totals[(resamples - 1) // 20]
    return dict(n=n, point=point / n, lower_bound=bound / n, loss=-point / n,
                upper_loss_bound=-bound / n, point_count=point, bound_count=bound)


def within(count, n):
    return 20 * count >= -n


def cell_key(row):
    return row["reader"], row["reader_arm"], row["design"], row["seed"]


def read_cells(path, checkpoint):
    document = load(path)
    entries = document if isinstance(document, list) else document["cells"]
    presets = {} if isinstance(document, list) else document.get("presets", {})
    cells, depths, identities, sources, replay_runs = {}, {}, {}, {}, {}
    for row in entries:
        key = cell_key(row)
        reader, arm, design, seed = key
        if arm not in ARMS or type(seed) is not int or seed not in SEEDS:
            raise ValueError(f"invalid cell: {key}")
        depths.setdefault(design, None)
        share, window, share_dir = None, None, None
        if row["share_dir"] is not None:
            share_dir = path.parent / row["share_dir"]
            file = share_dir / "summary.json"
            if file.is_file():
                # Both readers read one replay, so a summary may serve one arm, design and seed only.
                replay = (arm, design, seed)
                if sources.setdefault(file.resolve(), replay) != replay:
                    raise ValueError(f"{key} reuses the summary of {sources[file.resolve()]}")
                summary = load(file)
                check_replay(key, summary)
                depth = max((node["depth"] for event in summary.get("events", [])
                             for node in event.get("nodes", []) if node.get("depth") is not None), default=None)
                if depth is not None:
                    depths[design] = max(depth, depths[design] or 0)
                tokens, prompt = summary.get("summary_tokens"), summary.get("prompt_tokens")
                cp = summary.get("checkpoint", summary.get("checkpoint_id"))
                window = summary.get("context_length")
                if window == 272000 and design in DESIGN_RATIOS:
                    replay_runs[arm, design, seed] = summary.get("run")
                if cp == checkpoint and type(tokens) is int and type(prompt) is int and 0 <= tokens <= prompt and prompt:
                    share = Fraction(tokens, prompt)
            else:
                raise ValueError(f"missing summary.json for {key}: {row['share_dir']}/summary.json")
        if design == "D12" or (window == 1000000 and row["score_file"] is None):
            continue
        if key in cells:
            raise ValueError(f"duplicate cell: {key}")
        score = None
        if row["score_file"] is not None:
            file = path.parent / row["score_file"]
            if file.is_file():
                if sources.setdefault(file.resolve(), key) != key:
                    raise ValueError(f"{key} reuses the score receipt of {sources[file.resolve()]}")
                if window != 272000:
                    raise ValueError(f"scored cell {key} has no 272k window record")
                receipt = load(file)
                recorded_row = receipt.get("checkpoint_row", receipt.get("checkpoint_id"))
                if receipt["schema"] != "score-s-v1" or recorded_row != checkpoint:
                    raise ValueError(f"wrong score schema or checkpoint for {key}")
                recorded_arm = receipt.get("arm")
                if recorded_arm != ARM_NAMES[arm]:
                    raise ValueError(f"score receipt arm {recorded_arm!r} does not match {key}")
                if seed_number(receipt.get("seed")) != seed:
                    raise ValueError(f"score receipt seed {receipt.get('seed')!r} does not match {key}")
                issues = receipt["metrics"]["facts_kept"]["issues"]
                if not isinstance(issues, list) or not all(isinstance(issue, str) for issue in issues):
                    raise ValueError(f"invalid facts_kept issues for {key}")
                if any(issue.startswith(("UNRUN:", "UNTESTED:")) for issue in issues):
                    cells[key] = (None, share)
                    continue
                # A scored receipt must score the replay its share directory names: each replay has its own run_id.
                # (An UNRUN or UNTESTED receipt above stays a not-run cell.)
                if receipt.get("run_id") is None or receipt.get("run_id") != replay_run_id(share_dir):
                    raise ValueError(f"score receipt for {key} is not bound to the replay in {row['share_dir']}")
                identity = receipt.get("reader")
                if not isinstance(identity, str) or not identity.strip():
                    raise ValueError(f"score receipt records no reader for {key}")
                if identities.setdefault(reader, identity) != identity:
                    raise ValueError(f"reader {reader} has receipts from different recorded readers")
                # Deep material reserves indices 0–4 for facts and 5–9 for traps.
                pattern = re.compile(rf"S{seed}-F\d{{2}}-[0-4]")
                score = {fact: probe for fact, probe in receipt["probes"].items() if pattern.fullmatch(fact)}
            else:
                raise ValueError(f"missing score_file for {key}: {row['score_file']}")
        cells[key] = (score, share)
    if len(set(identities.values())) != len(identities):
        raise ValueError("two reader labels share one recorded reader")
    return cells, presets, depths, dict(reader_identities=identities, replay_runs=replay_runs)


def read_judged(path):
    judged = {}
    if path:
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = (*cell_key(row), row["fact_id"])
            if key in judged or type(row["success"]) is not bool:
                raise ValueError(f"invalid or duplicate judged item: {key}")
            judged[key] = row["success"]
    return judged


def feasibility_gate(report, arms, rule):
    if report["schema"] != "b1-feasibility-v1":
        raise ValueError("expected b1-feasibility-v1")
    runs = {}
    for row in report["runs"]:
        if row["context_length"] != 272000 or row["ratio"] not in (0, 0.33):
            continue
        design = "D33" if row["ratio"] else "D0"
        arm = {name: label for label, name in ARM_NAMES.items()}.get(row["arm"])
        seed = seed_number(row["seed"])
        if arm is None or seed is None:
            continue  # Another arm's run, or a smoke seed: not B1 evidence.
        key = (arm, seed, design)
        if key in runs:
            raise ValueError(f"duplicate feasibility run: {key}")
        runs[key] = row

    def cause(run, name):
        return run.get("last_unmet_cause") == name or any(e.get("cause") == name for e in run["events"])

    qualified, matched, mismatch, floor_missing = [], set(), False, False
    for seed in SEEDS:
        qualifies = True
        for arm in arms:
            default = runs.get((arm, seed, "D0"))
            target = runs.get((arm, seed, "D33"))
            floor_missing |= any(cause(run, "floor_not_recorded") for run in (default, target) if run)
            # A seed qualifies with its target active and no named stop cause, under either rule (B1 card).
            qualifies &= bool(target and target["target_active"] and target[rule]
                              and target.get("last_unmet_cause") is None
                              and not any(event.get("cause") for event in target["events"])
                              and (rule == "met_any" or target["qualifies"]))
            if default and target:
                before, after = default["event0"], target["event0"]
                fields = ("row_index", "tokens", "digest")
                differences = [before[k] != after[k] for k in fields if before.get(k) is not None
                               and after.get(k) is not None]
                mismatch |= any(differences)
                if len(differences) == len(fields) and not any(differences):
                    matched.add((arm, seed))
        if qualifies:
            qualified.append(seed)
    return qualified, matched, mismatch, floor_missing


def item_value(probe, key, judged, judge_classes):
    if probe is None:
        return None, False
    cls = probe["class"]
    if cls in judge_classes and key not in judged:
        return None, True
    if cls in INCOMPLETE:
        return None, False
    value = judged[key] if cls in judge_classes else probe.get("success")
    return value if type(value) is bool else None, False


def paired_cell(cells, judged, rules, reader, arms, design, matched):
    strata, missing, counts = {}, [], dict(items=0, incomplete=0, dropped=0, unjudged=0)
    for seed in SEEDS:
        keys = [(reader, arm, variant, seed) for arm in arms for variant in ("D0", design)]
        scores = [cells.get(key, (None, None))[0] for key in keys]
        if not all(scores) or (matched is not None and any((arm, seed) not in matched for arm in arms)):
            missing.append(seed)
            continue
        strata[seed] = []
        for fact in sorted(set().union(*scores)):
            values = [item_value(score.get(fact), (*key, fact), judged, rules["judge_classes"])
                      for key, score in zip(keys, scores)]
            counts["items"] += 1
            successes = [value for value, _ in values]
            incomplete = any(value is None and not unjudged for value, unjudged in values)
            counts["incomplete"] += incomplete
            if any(unjudged for _, unjudged in values):
                counts["unjudged"] += 1
                continue
            if incomplete:
                if rules["incomplete_items"] == "drop_paired":
                    counts["dropped"] += 1
                if rules["incomplete_items"] != "miss":
                    continue
            strata[seed].append(sum(map(bool, successes[1::2])) - sum(map(bool, successes[::2])))

    limit = Fraction(str(rules["incomplete_max_share"]))
    # The cap counts dropped items, or under "miss" the incomplete items scored as misses.
    capped = counts["incomplete"] if rules["incomplete_items"] == "miss" else counts["dropped"]
    complete = (not missing and all(strata.values()) and not counts["unjudged"]
                and not (rules["incomplete_items"] == "inconclusive" and counts["incomplete"])
                and capped <= limit * counts["items"])
    return {"reader": reader, "reader_arm": arms[0] if len(arms) == 1 else "pooled",
            "complete": complete, "missing_seeds": missing, **counts,
            "n_per_seed": {seed: len(strata.get(seed, [])) for seed in SEEDS},
            **statistic(strata, rules["resamples"], rules["rng_seed"], len(arms))}


def point_miss(cell):
    return cell["complete"] and not within(cell["point_count"], cell["n"])


def bounds_pass(cells, readers):
    return bool(cells) and len(readers) == 2 and all(
        cell["complete"] and within(cell["bound_count"], cell["n"]) for cell in cells)


def step5(cells, readers, qualified, mismatch, floor_missing):
    if len(qualified) != len(SEEDS) or floor_missing:
        return "INCONCLUSIVE", "untested at 272k"
    if mismatch:
        return "INCONCLUSIVE", "unmatched pair"
    if any(map(point_miss, cells)):
        return "FAIL", "point loss exceeds 0.05"
    if len(readers) != 2 or any(not cell["complete"] for cell in cells):
        return "INCONCLUSIVE", "missing or incomplete evidence"
    if bounds_pass(cells, readers):
        return "PASS", "all bounds within 0.05"
    return "INCONCLUSIVE", "bound outside 0.05"


def preset_eligibility(cells, readers, deep):
    active, cause = deep.get("target_active"), deep.get("last_unmet_cause")
    wait, default = deep.get("wait_p90"), deep.get("default_wait_p90")
    measured = wait is not None and default is not None
    matched = deep.get("event0_matched") is True
    # A summariser route failure is a failed measurement, not a named stop cause: "not decided" (B1 card).
    unnamed = (None, "untested", "n/a", "floor_not_recorded", "summariser_route_failed")
    if ((matched and any(map(point_miss, cells))) or cause not in unnamed
            or (measured and wait > default)):
        return "not eligible"
    if (matched and active is True and "last_unmet_cause" in deep and cause is None and measured
            and bounds_pass(cells, readers)):
        return "eligible"
    return "not decided"


def evaluate(cells, presets, feasibility, judged, rules):
    mode = rules["reader_arms"]
    arms = (mode,) if mode in ARMS else ARMS
    comparisons = [(arm,) for arm in arms] if mode == "each" else [arms]
    readers = sorted({reader for reader, arm, design, _ in cells if arm in arms and design in ("D0", "D33")})
    if len(readers) > 2:
        raise ValueError("B1 supports two readers")
    qualified, matched, mismatch, floor_missing = feasibility_gate(feasibility, arms, rules["qualify_rule"])

    def compare(design, groups, matching=None):
        return [paired_cell(cells, judged, rules, reader, group, design, matching)
                for reader in readers for group in groups]

    scored = compare("D33", comparisons, matched)
    verdict, reason = step5(scored, readers, qualified, mismatch, floor_missing)
    low_share = any(share is not None and 2 * share < 1
                    for (_, arm, design, _), (_, share) in cells.items() if arm in arms and design == "D33")
    bands = []
    for cell in scored if mode != "each" else compare("D33", [arms], matched):
        shares = [cells.get((cell["reader"], arm, "D33", seed), (None, None))[1]
                  for arm in arms for seed in SEEDS]
        minimum = min(shares) if None not in shares else None
        band = "INCONCLUSIVE"
        if not low_share and minimum is not None and cell["complete"]:
            band = "PASS" if within(-abs(cell["point_count"]), cell["n"]) else "FAIL"
        bands.append({"reader": cell["reader"], "verdict": band,
                      "point": cell["point"], "lower_bound": cell["lower_bound"],
                      "min_summary_share": float(minimum) if minimum is not None else None})
    subset = {(arm, seed) for arm, seed in matched if seed in qualified}
    descriptions = compare("D33", comparisons, subset) if reason == "untested at 272k" and qualified else []
    return dict(cells=scored, step5={"verdict": verdict, "reason": reason}, qualifying_seeds=qualified,
                qualifying_seed_cells=descriptions, band=bands,
                presets={design: preset_eligibility(compare(design, comparisons), readers, deep)
                         for design, deep in sorted(presets.items())})


def markdown(result):
    def table(columns, rows):
        def row(values):
            fields = [str(v).replace("|", r"\|").replace("\n", " ") if v is not None else "—" for v in values]
            return "| " + " | ".join(fields) + " |\n"

        return row(columns) + row(["---"] * len(columns)) + "".join(row(values) for values in rows) + "\n"

    def cell_table(cells):
        return table(("Reader", "Arm", "Point", "Lower bound", "n (seed 1 / 2 / 3)"),
                     ((c["reader"], c["reader_arm"], c["point"], c["lower_bound"],
                       " / ".join(map(str, c["n_per_seed"].values()))) for c in cells))

    step = result["step5"]
    lines = ["# B1 verdict\n\n", f'Step 5 is **{step["verdict"]}** ({step["reason"]}).\n\n',
             cell_table(result["cells"])]
    if result["qualifying_seed_cells"]:
        lines += ["## Qualifying seeds (descriptive)\n\n", cell_table(result["qualifying_seed_cells"])]
    lines += ["## Issue #2833 band\n\n", table(("Reader", "Verdict", "Point", "Minimum summary share"),
              ((r["reader"], r["verdict"], r["point"], r["min_summary_share"]) for r in result["band"])),
              "## Presets\n\n", table(("Preset", "Eligibility"), result["presets"].items()),
              "## Feasibility\n\n",
              table(("Arm", "Ratio", "Window", "Seed", "Run", "Qualifies", "Last cause", "Floor min / max / last"),
                    ((r["arm"], r["ratio"], r["context_length"], r["seed"], r["run"], r["qualifies"],
                      r["last_unmet_cause"], " / ".join(str(r["floor"][k]) for k in ("min", "max", "last")))
                     for r in result["feasibility"]["runs"])),
              "## DAG depth\n\n", table(("Design", "Maximum depth"), result["max_dag_depth"].items()),
              "## Readers (as recorded in the score receipts)\n\n",
              table(("Reader", "Recorded reader"), sorted(result["reader_identities"].items()))]
    return "".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cells", "feasibility", "rules"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--judged", type=Path)
    args = parser.parse_args(argv)
    try:
        raw = args.rules.read_bytes()
        rules = parse_rules(raw)
        cells, presets, depths, provenance = read_cells(args.cells, rules["checkpoint"])
        feasibility = load(args.feasibility)
        check_feasibility_runs(provenance["replay_runs"], feasibility)
        result = evaluate(cells, presets, feasibility, read_judged(args.judged), rules)
        result.update(schema="b1-verdict-v1", checkpoint=rules["checkpoint"],
                      rules_sha256=hashlib.sha256(raw).hexdigest(), feasibility=feasibility,
                      max_dag_depth=depths, reader_identities=provenance["reader_identities"])
        rendered = markdown(result)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))
    Path("b1-verdict.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    Path("b1-verdict.md").write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    main()
