"""Compute B1 verdicts offline from Track S driver run directories."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import random
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scorer"))
from b1_feasibility import read_run  # noqa: E402
from score_s import score  # noqa: E402

SEEDS = (1, 2, 3)
ARMS = ("plain", "open")
INCOMPLETE = {"READER_TRUNCATED", "INCOMPLETE", "MISSING"}
ARM_LABELS = {"LCMX-env-file": "plain", "LCMX-env-file-open": "open"}
SEED_LABELS = {f"seed-{seed}": seed for seed in SEEDS}
# B1 card, Arms: the common env-file lines every D0, D33 and D12 run carries; only the depth-target ratio differs.
COMMON_ENV = {"LCM_CONTEXT_THRESHOLD": "0.5", "LCM_SUMMARY_REASONING_EFFORT": "low", "LCM_SUMMARY_SPEND_MAX_CALLS": "0",
              "LCM_TEMPORAL_ROLLUPS_ENABLED": "false", "LCM_INCREMENTAL_MAX_DEPTH": "3", "LCM_CONDENSATION_FANIN": "4"}
# The card leaves fresh tail and leaf chunk at product defaults, so a design run never sets them.
DEFAULTED_ENV_PREFIXES = ("LCM_FRESH_TAIL_", "LCM_LEAF_CHUNK_")
# Storage paths the driver sets inside each run directory (s2lib/arms.py HARNESS_KEYS); they are not arm settings.
HARNESS_KEYS = ("LCM_DATABASE_PATH", "LCM_HERMES_BASE_DIR")
CP_RUN_KEYS = ("arm", "seed", "run", "context_length", "effective_lcm_env", "worktree_head")
# Causes that are not a named stop cause (preset rule, B1 card).
UNNAMED_CAUSES = (None, "untested", "n/a", "floor_not_recorded", "summariser_route_failed")
DESIGN_BY_RATIO = {0.0: "D0", 0.33: "D33", 0.12: "D12"}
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
            or not all(name in ("HALLUCINATE", "ABSTAIN") for name in rules["judge_classes"])):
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


def material_digest(material):
    manifest = material / "material.manifest.json"
    raw = manifest.read_bytes()
    for filename, digest in json.loads(raw).get("shas", {}).items():
        if hashlib.sha256((material / filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"material digest mismatch: {material / filename}")
    return hashlib.sha256(raw).hexdigest()


def read_runs(run_dirs, material_root, presets, checkpoint):
    preset_digests = {}
    for label, preset in presets.items():
        digest = preset["env_file_sha256"]
        if label in DESIGN_BY_RATIO.values() or not digest or digest in preset_digests:
            raise ValueError(f"invalid or ambiguous preset digest for {label!r}")
        preset_digests[digest] = label

    cells, depths, sources, digests = {}, {}, {}, {}
    runs, design_envs, heads = [], {}, {}
    for name in run_dirs:
        directory = Path(name)
        summary = load(directory / "summary.json")
        arm = summary["arm"]
        arm_name, seed_label, window = arm["name"], summary["seed"], summary["context_length"]
        if arm_name not in ARM_LABELS or seed_label not in SEED_LABELS:
            raise ValueError(f"{name}: invalid B1 arm {arm_name!r} or seed {seed_label!r}")
        if str(summary.get("run")) != "1":
            raise ValueError(f"{name}: B1 uses run r1 only (no extension run), got run {summary.get('run')!r}")
        seed = SEED_LABELS[seed_label]
        heads[name] = summary.get("worktree_head")
        if not isinstance(heads[name], str) or not heads[name]:
            raise ValueError(f"{name}: run summary records no product head (worktree_head)")
        design = preset_digests.get((arm.get("env_file") or {}).get("sha256"))
        if design is None:
            key = "LCM_DEPTH_TARGET_RATIO"
            value = (summary.get("effective_lcm_env") or {}).get(key, (arm.get("env") or {}).get(key, 0))
            try:
                design = DESIGN_BY_RATIO[float(value)]
            except (TypeError, ValueError, KeyError) as exc:
                raise ValueError(f"{name}: unsupported depth-target ratio {value!r}") from exc
            # A design is its whole env file, not its ratio alone: an unlisted preset with a design's ratio refuses.
            env = {k: v for k, v in ((arm.get("env") or {}) | (summary.get("effective_lcm_env") or {})).items()
                   if k not in HARNESS_KEYS}
            wrong = sorted(k for k, v in COMMON_ENV.items() if str(env.get(k)) != v)
            wrong += sorted(k for k in env if k.startswith(DEFAULTED_ENV_PREFIXES))
            if wrong:
                raise ValueError(f"{name}: env differs from the card's lines for {design} ({', '.join(wrong)}); "
                                 "a preset run needs its env-file sha in --presets")
            # The env file's own set (harness keys already removed by the driver) must match across designs.
            design_envs[name] = tuple(sorted((k, str(v)) for k, v in (arm.get("env") or {}).items()
                                             if k != key and k not in HARNESS_KEYS))
        run = read_run(directory) | {"design": design, "reader": None}
        runs.append(run)

        cpdir = directory / f"cp-{checkpoint}"
        # A checkpoint without its summary (the driver writes it last) did not finish: a missing cell.
        cp = load(cpdir / "summary.json") if (cpdir / "summary.json").is_file() else None
        # The checkpoint must belong to its run before any of its events are read (D12 dmax included).
        if cp is not None and any(cp.get(key) != summary.get(key) for key in CP_RUN_KEYS):
            raise ValueError(f"{cpdir}: checkpoint metadata differs from its run")
        # B1's deepest depth per design: the whole run, not only the scored checkpoint's event prefix.
        depth = None if window == 1000000 else max((node["depth"] for record in (summary, cp or {}) for event in record.get("events", [])
                     for node in event.get("nodes", []) if node.get("depth") is not None), default=None)
        depths.setdefault(design, None)  # The 1M row is mechanics only: it never supplies the 272k dmax.
        if depth is not None:
            depths[design] = max(depth, depths[design] or 0)
        if design == "D12" or window == 1000000:
            continue
        if window != 272000:
            raise ValueError(f"{name}: scored runs require a 272k window")
        if cp is None:
            continue  # No reader identity to key this cell. Pairing sees the missing score.

        material = material_root / seed_label
        if seed not in digests:
            digests[seed] = material_digest(material)
        for record, path in ((summary, directory), (cp, cpdir)):
            if record.get("material_sha256") != digests[seed]:
                raise ValueError(f"material digest mismatch: {path}/summary.json")
        # The scorer picks result rows by arm and kind (an absent kind counts as a probe); each one must come from this
        # checkpoint of run r1.
        lines = (cpdir / "results.jsonl").read_text().splitlines() if (cpdir / "results.jsonl").exists() else []
        for row in map(json.loads, filter(str.strip, lines)):
            if row.get("arm") != arm_name or row.get("kind", "probe") != "probe":
                continue
            if row.get("checkpoint_row") != checkpoint:
                raise ValueError(f"{cpdir}: result rows from checkpoint {row.get('checkpoint_row')!r}, not {checkpoint}")
            if str(row.get("run")) != "1":
                raise ValueError(f"{cpdir}: result rows from run {row.get('run')!r}, not run r1")
        receipt = score(material, cpdir, arm_name)
        if receipt.get("checkpoint_row", receipt.get("checkpoint_id")) != checkpoint:
            raise ValueError(f"{cpdir}: wrong score checkpoint")
        facts = receipt["metrics"]["facts_kept"]
        unrun = any(issue.startswith(("UNRUN:", "UNTESTED:")) for issue in facts["issues"])
        identity = receipt.get("reader")
        if identity is None:
            identity = (receipt.get("reader_readback") or {}).get("model")
        pin_failed = identity == "UNREAD" or any((record.get("reader_readback") or {}).get("pin_ok") is False
                                                 for record in (cp, receipt))
        if unrun or pin_failed or not isinstance(identity, str) or not identity.strip():
            # No measurement (or no reader to key it by): a missing cell, so pairing sees it and the ordered rule
            # can still use another reader's complete point loss. A failed pin's placeholder never counts as a reader.
            continue
        if str(receipt.get("run")) != "1":
            raise ValueError(f"{cpdir}: scored answers come from run {receipt.get('run')!r}, not run r1")
        run["reader"] = identity
        cell = (identity, ARM_LABELS[arm_name], design, seed)
        if cell in sources:
            raise ValueError(f"duplicate cell {cell}: {sources[cell]} and {name}")
        sources[cell] = name
        tokens, prompt = cp.get("summary_tokens"), cp.get("prompt_tokens")
        share = Fraction(tokens, prompt) if type(tokens) is int and type(prompt) is int and 0 <= tokens <= prompt and prompt else None
        probes = None
        if not unrun:
            # Deep material reserves indices 0–4 for facts and 5–9 for traps.
            pattern = re.compile(rf"S{seed}-F\d{{2}}-[0-4]")
            probes = {fact: probe for fact, probe in receipt["probes"].items() if pattern.fullmatch(fact)}
            for fact in facts["lost_before_compaction"]["ids"]:
                if pattern.fullmatch(fact):
                    probes[fact] = {"class": "MISS", "success": False, "answer": (probes.get(fact) or {}).get("answer")}
        cells[cell] = probes, share
    if len(set(design_envs.values())) > 1:
        raise ValueError("D0, D33 and D12 runs differ in env-file lines other than the depth-target ratio: "
                         + ", ".join(sorted(design_envs)))
    if len(set(heads.values())) > 1:
        raise ValueError("run directories come from different product heads: "
                         + ", ".join(f"{name}={head}" for name, head in sorted(heads.items())))
    return cells, depths, {"schema": "b1-feasibility-v1", "runs": runs}


def answer_sha256(probe):
    return hashlib.sha256(json.dumps(probe.get("answer"), ensure_ascii=False).encode()).hexdigest()


def bind_judged(judged_rows, cells):
    """Each judged row names the answer it judged; a row whose answer is not the scored one refuses."""
    judged = {}
    for key, (success, digest) in judged_rows.items():
        probe = ((cells.get(key[:4]) or (None, None))[0] or {}).get(key[4])
        if probe is None:
            raise ValueError(f"judged row {key} names no scored answer in these run directories")
        if unanswered(probe.get("answer")):
            raise ValueError(f"judged row {key} judges an item with no recorded answer")
        if answer_sha256(probe) != digest:
            raise ValueError(f"judged row {key} judged a different answer than the scored one")
        judged[key] = success
    return judged


def check_presets(presets, feasibility, arms=ARMS):
    """A preset's target state and stop cause come from its own runs on the compared reader arms; a hand-written value
    that differs refuses."""
    derived = {}
    for label, deep in presets.items():
        rows = [row for row in feasibility["runs"] if row["design"] == label and row["context_length"] == 272000
                and ARM_LABELS.get(row["arm"]) in arms]
        active = bool(rows) and all(row["target_active"] for row in rows)
        causes = {row["last_unmet_cause"] for row in rows}
        causes |= {event.get("cause") for row in rows for event in row.get("events", [])}
        causes -= {None}
        named = sorted(str(c) for c in causes if c not in UNNAMED_CAUSES)
        cause = named[0] if named else (sorted(map(str, causes))[0] if causes else None)
        for field, value in (("target_active", active), ("last_unmet_cause", cause)):
            if field in deep and deep[field] != value:
                raise ValueError(f"preset {label}: {field} is {deep[field]!r}, but its runs show {value!r}")
        derived[label] = deep | {"target_active": active, "last_unmet_cause": cause}
    return derived


def read_judged(path, checkpoint):
    judged = {}
    if path:
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("checkpoint") != checkpoint:
                raise ValueError(f"judged row for checkpoint {row.get('checkpoint')!r}, rules use {checkpoint}")
            key = (row["reader"], row["reader_arm"], row["design"], row["seed"], row["fact_id"])
            digest = row.get("answer_sha256")
            if key in judged or type(row["success"]) is not bool or not isinstance(digest, str):
                raise ValueError(f"invalid or duplicate judged item (each needs success and answer_sha256): {key}")
            judged[key] = row["success"], digest
    return judged


def feasibility_gate(report, arms, rule):
    if report["schema"] != "b1-feasibility-v1":
        raise ValueError("expected b1-feasibility-v1")
    runs = {}
    for row in report["runs"]:
        design = row["design"] if "design" in row else DESIGN_BY_RATIO.get(row["ratio"])
        if row["context_length"] != 272000 or design not in ("D0", "D33"):
            continue
        arm, seed = ARM_LABELS.get(row["arm"]), seed_number(row["seed"])
        if arm is None or seed is None:
            continue  # Another arm's run, or a smoke seed: not B1 evidence.
        key = (arm, seed, design)
        group = runs.setdefault(key, [])
        if group and "reader" not in row:
            raise ValueError(f"duplicate feasibility run: {key}")
        group.append(row)

    def cause(run, name):
        return run.get("last_unmet_cause") == name or any(e.get("cause") == name for e in run["events"])

    def measured(run):
        # A seed qualifies with its target active and no named stop cause, under either rule (B1 card).
        return (run["target_active"] and run[rule] and run.get("last_unmet_cause") is None
                and not any(event.get("cause") for event in run["events"])
                and (rule == "met_any" or run["qualifies"]))

    qualified, matched, mismatch, floor_missing = [], set(), False, False
    for seed in SEEDS:
        qualifies = True
        for arm in arms:
            defaults = runs.get((arm, seed, "D0"), [])
            targets = runs.get((arm, seed, "D33"), [])
            floor_missing |= any(cause(run, "floor_not_recorded") for run in defaults + targets)
            qualifies &= bool(targets) and all(map(measured, targets))
            # An unscored directory can report a stop, but cannot supply another reader's pair.
            by_reader = {run.get("reader"): run for run in defaults
                         if run.get("reader") is not None or "reader" not in run}
            for target in targets:
                reader = target.get("reader")
                if reader not in by_reader or (reader is None and "reader" in target):
                    continue
                before, after = by_reader[reader]["event0"], target["event0"]
                fields = ("row_index", "tokens", "digest")
                differences = [before[k] != after[k] for k in fields if before.get(k) is not None
                               and after.get(k) is not None]
                mismatch |= any(differences)
                if len(differences) == len(fields) and not any(differences):
                    matched.add((reader, arm, seed))
        if qualifies:
            qualified.append(seed)
    return qualified, matched, mismatch, floor_missing


def unanswered(answer):
    """The driver's unanswered rule: no answer, or only whitespace."""
    return answer is None or isinstance(answer, str) and not answer.strip()


def item_value(probe, key, judged, judge_classes):
    if probe is None:
        return None, False
    cls = probe["class"]
    if cls in judge_classes and "answer" in probe and unanswered(probe["answer"]):
        return False, False  # Nothing for the judge to read: a missing answer is a miss (score_s rule).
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
        if not all(scores) or (matched is not None and any(
                (reader, arm, seed) not in matched and (None, arm, seed) not in matched for arm in arms)):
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
    if ((matched and any(map(point_miss, cells))) or cause not in UNNAMED_CAUSES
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
    subset = {(reader, arm, seed) for reader, arm, seed in matched if seed in qualified}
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
              table(("Reader", "Recorded reader"), sorted(result["reader_identities"].items())),
              "## Run directories\n\n", table(("Directory",), ((name,) for name in result["run_dirs"]))]
    return "".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rules", required=True, type=Path)
    parser.add_argument("--material", required=True, type=Path)
    parser.add_argument("--judged", type=Path, help="JSONL rows: reader, reader_arm, design, seed, fact_id, checkpoint, "
                        "success, answer_sha256 (sha256 of the JSON encoding of the scored answer, ensure_ascii=False)")
    parser.add_argument("--presets", type=Path)
    parser.add_argument("run_dirs", nargs="+", metavar="RUN_DIR")
    args = parser.parse_args(argv)
    try:
        raw = args.rules.read_bytes()
        rules = parse_rules(raw)
        presets = load(args.presets) if args.presets else {}
        cells, depths, feasibility = read_runs(args.run_dirs, args.material, presets, rules["checkpoint"])
        identities = {reader: reader for reader, _, _, _ in cells}
        mode = rules["reader_arms"]
        presets = check_presets(presets, feasibility, (mode,) if mode in ARMS else ARMS)
        judged = bind_judged(read_judged(args.judged, rules["checkpoint"]), cells)
        result = evaluate(cells, presets, feasibility, judged, rules)
        result.update(schema="b1-verdict-v1", checkpoint=rules["checkpoint"],
                      rules_sha256=hashlib.sha256(raw).hexdigest(), feasibility=feasibility,
                      max_dag_depth=depths, reader_identities=identities, run_dirs=args.run_dirs)
        rendered = markdown(result)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))
    Path("b1-verdict.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    Path("b1-verdict.md").write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    main()
