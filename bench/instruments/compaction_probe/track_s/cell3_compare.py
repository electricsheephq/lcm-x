#!/usr/bin/env python3
"""Compare two finished Track S single-ask arms using only their receipts."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys


ARM = "LCMX-deep-d2"
OPEN = ARM + "-open"
VIEWS = ("views.json",)
VERSION = "summary_prompt_version"
TOKEN = re.compile(r"[0-9a-f]{12,}|\d{7,}")
ABSTAIN = re.compile(
    r"\b(?:i (?:don['’]t|do not) know|i have no idea|i(?:['’]m| am) not sure|"
    r"(?:cannot|can['’]t) (?:tell|determine|answer)|(?:answer is )?unknown)\b"
)
RIGHT = "right"
KEYED_RIGHT = "right_and_keyed"
TOTAL_RIGHT = "total_right"
NAMES_FACT = "answer_names_fact"
STALE = "wrong_stale"
OTHER = "wrong_other"
NO_ID = "wrong_no_id"
CLASSES = (RIGHT, STALE, OTHER, NO_ID, "abstained")
COUNT_COLUMNS = (KEYED_RIGHT, TOTAL_RIGHT, "wrong", STALE, OTHER, NO_ID, "abstained", NAMES_FACT)
STATES = ("KEYED", "ORDERED", "UNORDERED", "ABSENT")
EXIT = {"PASS": 0, "INCONCLUSIVE": 3, "FAIL": 4}
BAR_DETAIL = {
    "integrity": "One or more integrity gates failed.",
    "depth": "Fewer than two paired seeds reached depth 2 or deeper in both arms.",
    "positional": "More than half of the net gain in total right came from ORDERED or UNORDERED facts in V3.",
    "keyed_decreased": "V3 gave fewer right answers for facts keyed in the frontier.",
    "total_right_decreased": "V3 gave more than three fewer right answers in total.",
    "wrong_increased": "V3 gave more than five additional wrong answers.",
    "pass": "V3 met the 5% right-and-keyed gain, lost at most two right-and-keyed answers per seed "
            "and three total right, and added at most three stale wrong answers.",
    "no_bar_met": "The results met neither the PASS bar nor any FAIL clause.",
}


def load_object(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return value


def load_material(root, seed):
    folder = root / f"seed-{seed}"
    manifest_path = folder / "material.manifest.json"
    manifest = load_object(manifest_path)
    if (manifest.get("seed"), manifest.get("material_version"), manifest.get("mode")) != (
        seed, "track-s-v3", "decision"
    ):
        raise ValueError(f"{manifest_path}: expected Track S v3 decision material for seed {seed}")
    path = folder / "facts.json"
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest.get("shas", {}).get("facts.json"):
        raise ValueError(f"{path}: facts hash differs from the material manifest")
    facts = json.loads(raw)
    if not facts or len({fact["id"] for fact in facts}) != len(facts):
        raise ValueError(f"{path}: expected nonempty, unique fact IDs")
    return facts, hashlib.sha256(manifest_path.read_bytes()).hexdigest()


def value_tokens(value):
    return set(TOKEN.findall((value or "").split(" because ", 1)[0].lower()))


def stale_tokens(fact):
    values = [fact.get("stale"), (fact.get("correction_source") or {}).get("value")]
    values.extend(entry["value"] for entry in fact.get("stale_history", ()))
    values.extend(entry["value"] for entry in fact.get("versions", ())[:-1])
    return set().union(*(value_tokens(value) for value in values))


def name_pattern(fact):
    names = "|".join(re.escape(fact[key].lower()) for key in ("fixture", "id"))
    return rf"(?<![\w-])(?:{names})(?![\w-])"


def keyed(text, fact, own):
    key_pattern = name_pattern(fact)
    return any(own.intersection(TOKEN.findall(segment)) and re.search(key_pattern, segment)
               for segment in re.split(r"[\n;]", text.lower()))


def classify(answer, own, stale, other):
    text = (answer or "").lower()
    tokens = set(TOKEN.findall(text))
    if tokens & stale:
        return STALE
    if tokens & other:
        return OTHER
    if tokens & own:
        return RIGHT
    return "abstained" if not tokens and ABSTAIN.search(text) else NO_ID


def frontier_states(coverage, frozen, facts, own):
    """Use the visible frontier, even when the frozen DAG contains deeper nodes."""
    try:
        if "error" in coverage or "error" in frozen:
            return None, {}
        depths = {node["node_id"]: node["depth"] for node in coverage["nodes"]}
        visible = {node_id: depths[node_id] for node_id in coverage["frontier_node_ids"]}
        texts = {node["node_id"]: node["summary"].lower() for node in frozen["nodes"]}
        if any(node_id not in texts or type(depth) is not int or depth < 0 for node_id, depth in visible.items()):
            return None, {}
        refs = {fact["id"]: fact["frontier"] for fact in coverage["facts"]}
        by_kind = defaultdict(list)
        for fact in facts:
            by_kind[fact["class"]].append(fact["id"])
        states = {}
        for fact in facts:
            fid = fact["id"]
            ref = refs[fid]
            if ref is None:
                states[fid] = "ABSENT"
                continue
            node_id = ref["node_id"]
            depth = visible[node_id]
            if depth != ref["depth"]:
                return None, {}
            states[fid] = frontier_state(texts[node_id], fact, own, by_kind[fact["class"]])
    except (AttributeError, KeyError, TypeError):
        return None, {}
    return max(visible.values(), default=-1), states


def frontier_state(text, fact, own, kind_ids):
    fid = fact["id"]
    positions = {}
    for match in TOKEN.finditer(text):
        positions.setdefault(match.group(), match.start())
    if not own[fid].intersection(positions):
        return "ABSENT"
    if keyed(text, fact, own[fid]):
        return "KEYED"
    order = sorted((min(positions[token] for token in own[other_id] if token in positions), other_id)
                   for other_id in kind_ids if own[other_id].intersection(positions))
    index = int(fid.rsplit("-", 1)[1])
    return "ORDERED" if index < len(order) and order[index][1] == fid else "UNORDERED"


def load_rows(path):
    try:
        with path.open(encoding="utf-8") as stream:
            return [json.loads(line) for line in stream if line.strip()]
    except FileNotFoundError:
        return []


def load_answers(rows, fact_ids):
    by_id = defaultdict(list)
    for row in rows:
        if row.get("probe_kind") == "canary":
            by_id[row.get("probe_id")].append(row)
    answers = {}
    for fid, entries in by_id.items():
        if fid not in fact_ids or len(entries) != 1:
            continue
        row = entries[0]
        if row.get("checkpoint_row") == 304 and row.get("status") == "OK" and "answer" in row:
            if row["answer"] is None or isinstance(row["answer"], str):
                answers[fid] = row["answer"]
    return answers, fact_ids == answers.keys() == by_id.keys()


def view_path(replay, name):
    return (replay if name == ARM else replay / "views" / name) / "cp-304"


def reader_pin(reader, readbacks):
    models = {"sol-low": "gpt-6.1-sol", "oracle": "ORACLE", "fake": "FAKE"}
    if reader not in models or any(entry.get("model") != models[reader] for entry in readbacks.values()):
        return False
    if reader == "sol-low":
        return all(entry.get("pin_ok", True) is True and entry.get("effort") == ("low" if name == ARM else "medium")
                   for name, entry in readbacks.items())
    return all(entry.get("pin_ok") is True for entry in readbacks.values())


def store_ok(checkpoint, summaries, manifest, material_sha):
    snapshot = checkpoint.get("snapshot_sha256")
    store = checkpoint.get("store") or {}
    expected = dict.fromkeys(("snapshot_sha256_before_probes", "snapshot_sha256_after_probes"), snapshot)
    return (
        isinstance(snapshot, str) and re.fullmatch(r"[a-f0-9]{64}", snapshot) is not None
        and "error" not in store and store.get("manifest") == manifest
        and (manifest.get("database") or {}).get("sha256") == snapshot
        and bool(manifest.get("frozen_view_sha256")) and isinstance(manifest.get("home_files"), dict)
        and store.get("isolation") == {name: expected for name in summaries if name != ARM}
        and all(summary.get("isolation") == expected and summary.get("checkpoint") == 304
                and summary.get("material_sha256") == material_sha for summary in summaries.values())
    )


def summary_health(replay, route):
    events = replay.get("events")
    if not (route and route.get("kind") and route.get("model") and "effort" in route
            and "error" not in route and route == replay.get("summary_route") and isinstance(events, list)):
        return False, None
    calls = []
    for event in events:
        batch = event.get("summariser_calls")
        if not isinstance(batch, list):
            return False, None
        calls.extend(batch)
    failures = sum(bool(call.get("error") or call.get("exception")) for call in calls)
    return failures == 0, failures


def read_arm(root, seed, label, facts, material_sha):
    # A direct --out directory is convenient for a single-seed dry run.
    replay_path = Path("lcmx-runs") / ARM / f"seed-{seed}" / "views"
    plain = view_path(replay_path, ARM)
    replay_receipt = replay_path / "summary.json"
    report = load_object(root / "views.json")
    replay = load_object(root / replay_receipt)
    if report and (report.get("seed"), report.get("arm"), report.get("single_ask"),
                   report.get("checkpoint_rows")) != (seed, ARM, True, [304]):
        raise ValueError(f"{root / 'views.json'}: expected a row-304 single-ask {ARM} run for seed {seed}")
    checkpoint = (report.get("checkpoints") or {}).get("304") or {}
    views = checkpoint.get("views") or {}
    if views.keys() - {ARM, OPEN, OPEN + "@exactcall"}:
        raise ValueError(f"{root / 'views.json'}: expected only single-ask views (--no-controls)")
    view_names = {ARM: {}, OPEN: {}, **views}
    summaries = {name: load_object(root / view_path(replay_path, name) / "summary.json") for name in view_names}
    view_receipts = [view_path(replay_path, name) / "summary.json" for name in summaries]
    readbacks = {name: {key: value for key, value in (summary.get("reader_readback") or {}).items()
                        if key in ("model", "effort", "pin_ok")} for name, summary in summaries.items()}
    statuses = {name: (cell or {}).get("status") for name, cell in view_names.items()}
    route = report.get("summary_route")
    healthy, failures = summary_health(replay, route)
    route_bar = checkpoint.get("route_bar") or {}
    route_checked = route_bar.get("checked")
    route_hits = route_bar.get("hits")
    config_path = replay_path / "config.json"
    version = load_object(root / config_path).get(VERSION)
    version_ok = type(version) is int and version == int(label[1])
    manifest_path = plain / "store-manifest.json"
    manifest = load_object(root / manifest_path)
    replay_head, manifest_head = replay.get("worktree_head"), manifest.get("product_head")
    product_head = replay_head or manifest_head
    head_ok = (isinstance(product_head, str) and bool(product_head.strip())
               and (not (replay_head and manifest_head) or replay_head == manifest_head))
    own = {fact["id"]: value_tokens(fact["value"]) for fact in facts}
    stale = {fact["id"]: stale_tokens(fact) - own[fact["id"]] for fact in facts}
    coverage_path, frozen_path = plain / "coverage.json", plain / "frozen-summaries.json"
    frozen = load_object(root / frozen_path)
    minimum_checked = 1 if frozen.get("nodes") else 0
    healthy = (healthy and checkpoint.get("status") != "SUMMARY_ROUTE_INVALID" and route_hits == []
               and type(route_checked) is int and route_checked >= minimum_checked)
    depth, states = frontier_states(load_object(root / coverage_path), frozen, facts, own)
    results_path = plain / "results.jsonl"
    answers, complete = load_answers(load_rows(root / results_path), own.keys())
    open_results = [view_path(replay_path, name) / "results.jsonl" for name in summaries if name != ARM]
    open_rows = [load_rows(root / path) for path in open_results]
    clone_faults = sum(bool(row.get("clone_cleanup_error")) for rows in open_rows for row in rows)
    isolation = (report.get("material_sha256") == material_sha and all(open_rows) and not clone_faults
                 and store_ok(checkpoint, summaries, manifest, material_sha))
    gates = []

    def gate(name, ok, evidence, observed):
        gates.append(dict(name=name, ok=bool(ok), evidence=[str(path) for path in evidence], observed=observed))

    gate("view_statuses", set(statuses.values()) == {"OK"} and "error" not in report, VIEWS, statuses)
    gate("summariser", healthy, (*VIEWS, replay_receipt, frozen_path),
         dict(route=route, failed_calls=failures, route_checked=route_checked, route_hits=route_hits))
    gate("reader_pin", reader_pin(report.get("reader"), readbacks), (*VIEWS, *view_receipts), readbacks)
    gate("isolation", isolation, (*VIEWS, manifest_path, *view_receipts, *open_results),
         dict(snapshot_sha256=checkpoint.get("snapshot_sha256"), clone_cleanup_faults=clone_faults,
              open_results_present=all(open_rows)))
    gate("prompt_version", version_ok, (config_path,), {VERSION: version})
    gate("product_head", head_ok, (replay_receipt, manifest_path),
         dict(worktree_head=replay_head, product_head=manifest_head))
    gate("plain_results", complete, (results_path,), dict(scored=len(answers), expected=len(facts)))
    gate("frontier_evidence", depth is not None, (coverage_path, frozen_path), dict(deepest_depth=depth))
    gate("depth", depth is not None and depth >= 2, (coverage_path,), dict(deepest_depth=depth))
    outcomes = []
    for fact in facts:
        fid = fact["id"]
        if fid not in answers:
            continue
        other = set().union(*(own[key] | stale[key] for key in own if key != fid)) - own[fid] - stale[fid]
        answer = answers[fid]
        outcomes.append(dict(id=fid, kind=fact["class"], gold=fact["value"], plain_answer=answer,
                             outcome=classify(answer, own[fid], stale[fid], other), state=states.get(fid),
                             answer_names_fact=bool(re.search(name_pattern(fact), (answer or "").lower()))))
    opened = view_names[OPEN] or {}
    return dict(gates=gates, outcomes=outcomes, reader=report.get("reader"), route=route, product_head=product_head,
                views={OPEN: dict(status=opened.get("status"), **(opened.get("total") or {}))})


def count_answers(rows):
    count = Counter()
    for row in rows:
        count[row["outcome"]] += 1
        count[KEYED_RIGHT] += row["outcome"] == RIGHT and row["state"] == "KEYED"
        count[NAMES_FACT] += row["answer_names_fact"]
    count[TOTAL_RIGHT] = count[RIGHT]
    count["wrong"] = sum(count[key] for key in (STALE, OTHER, NO_ID))
    return {key: count[key] for key in COUNT_COLUMNS}


def arm_report(rows):
    kinds, states = defaultdict(list), defaultdict(Counter)
    for row in rows:
        kinds[row["kind"]].append(row)
        states[row["state"]][row["outcome"]] += 1
    return dict(counts=count_answers(rows), by_kind={kind: count_answers(group) for kind, group in sorted(kinds.items())},
                misses=[row for row in rows if row["outcome"] != RIGHT],
                cross_tab={state: {key: states[state][key] for key in CLASSES} for state in STATES})


def verdict(pairs, arms):
    path = ["integrity"]

    def result(status, bar, **details):
        return dict(status=status, bar=bar, precedence=path, **details)

    failed = [dict(seed=seed, arm=arm, gate=gate["name"])
              for seed, pair in arms.items() for arm, run in pair.items() for gate in run["gates"]
              if not gate["ok"] and gate["name"] != "depth"]
    if failed:
        return result("INCONCLUSIVE", "integrity", failed_gates=failed)
    path.append("depth")
    eligible = [row for row in pairs if row["eligible"]]
    seeds = [row["seed"] for row in eligible]
    if len(seeds) < 2:
        return result("INCONCLUSIVE", "depth", eligible_seeds=seeds)
    path.append("positional")
    delta = {key: sum(row["delta"][key] for row in eligible) for key in COUNT_COLUMNS}
    by_state = {state: sum(row["right_delta_by_state"][state] for row in eligible) for state in STATES}
    positional = by_state["ORDERED"] + by_state["UNORDERED"]
    minimum_gain = (sum(row["facts_scored"] for row in eligible) + 19) // 20
    metrics = dict(eligible_seeds=seeds, delta=delta, right_delta_by_state=by_state,
                   positional_right_delta=positional, minimum_right_and_keyed_gain=minimum_gain)
    keyed_right, total, wrong = delta[KEYED_RIGHT], delta[TOTAL_RIGHT], delta["wrong"]
    if total > 0 and 2 * positional > total:
        return result("INCONCLUSIVE", "positional", **metrics)
    path.append("bars")
    for hit, bar in ((keyed_right < 0, "keyed_decreased"), (total < -3, "total_right_decreased"),
                     (wrong > 5, "wrong_increased")):
        if hit:
            return result("FAIL", bar, **metrics)
    if (keyed_right >= minimum_gain and all(row["delta"][KEYED_RIGHT] >= -2 for row in eligible)
            and total >= -3 and delta[STALE] <= 3):
        return result("PASS", "pass", **metrics)
    return result("INCONCLUSIVE", "no_bar_met", **metrics)


def seed_report(seed, comparison):
    eligible = all(any(gate["name"] == "depth" and gate["ok"] for gate in run["gates"])
                   for run in comparison.values())
    counts = {arm: count_answers(run["outcomes"]) for arm, run in comparison.items()}
    first = {row["id"]: row["outcome"] for row in comparison["v1"]["outcomes"]}
    right_delta = dict.fromkeys(STATES, 0)
    for row in comparison["v3"]["outcomes"]:
        if row["id"] in first and row["state"] in right_delta:
            right_delta[row["state"]] += (row["outcome"] == RIGHT) - (first[row["id"]] == RIGHT)
    paired_count = len(first.keys() & {row["id"] for row in comparison["v3"]["outcomes"]})
    return dict(seed=seed, eligible=eligible, counts=counts,
                delta={key: counts["v3"][key] - counts["v1"][key] for key in COUNT_COLUMNS},
                facts_scored=paired_count, right_delta_by_state=right_delta,
                gates={arm: run["gates"] for arm, run in comparison.items()},
                views={arm: run["views"] for arm, run in comparison.items()})


def compare(roots, material, seeds):
    arms = {}
    for seed in seeds:
        seed_dir = f"seed-{seed}"
        facts, material_sha = load_material(material, seed)
        arms[seed] = {label: read_arm(root if len(seeds) == 1 and not (root / seed_dir).is_dir() else root / seed_dir,
                                     seed, label, facts, material_sha) for label, root in roots.items()}
    runs = [run for pair in arms.values() for run in pair.values()]
    # Each receipt must also agree with the other completed runs in the comparison.
    for field, gate_name in (("product_head", "product_head"), ("reader", "reader_pin"), ("route", "summariser")):
        observed = {json.dumps(run[field], sort_keys=True) for run in runs if run[field]}
        if len(observed) > 1:
            for run in runs:
                gate = next(gate for gate in run["gates"] if gate["name"] == gate_name)
                gate.update(ok=False, reason=f"{field} differs across runs")
    pairs = [seed_report(seed, pair) for seed, pair in arms.items()]
    return dict(arms={label: arm_report([dict(seed=seed, **row) for seed, pair in arms.items()
                                        for row in pair[label]["outcomes"]]) for label in roots},
                per_seed=pairs, verdict=verdict(pairs, arms))


def table(headers, rows):
    def line(cells):
        return "| " + " | ".join(str(cell).replace("|", r"\|").replace("\n", "<br>") for cell in cells) + " |"

    return [line(headers), line(["---"] * len(headers)), *(line(row) for row in rows)]


def verdict_line(result):
    return f"Verdict: {result['status']} — {result['bar']} ({' → '.join(result['precedence'])})"


def markdown(report):
    arms, pairs = report["arms"], report["per_seed"]
    lines = ["# Cell 3 — summary prompt version 1 against 3", "", "## Plain-view content counts", ""]
    lines += table(("Arm", *COUNT_COLUMNS), [(arm.upper(), *data["counts"].values()) for arm, data in arms.items()])
    lines += ["", "## Counts by kind", ""]
    lines += table(("Arm", "Kind", *COUNT_COLUMNS), [(arm.upper(), kind, *counts.values())
                    for arm, data in arms.items() for kind, counts in data["by_kind"].items()])
    lines += ["", "## Misses", ""]
    lines += table(("Arm", "Seed", "Fact", "Outcome", "Gold", "Plain answer"),
                   [(arm.upper(), row["seed"], row["id"], row["outcome"], row["gold"], row["plain_answer"] or "")
                    for arm, data in arms.items() for row in data["misses"]])
    lines += ["", "## Frontier state × plain answer", ""]
    lines += table(("Arm", "State", *CLASSES), [(arm.upper(), state, *(counts[key] for key in CLASSES))
                    for arm, data in arms.items() for state, counts in data["cross_tab"].items()])
    lines += ["", "## Per-seed comparison", ""]
    lines += table(("Seed", "Depth eligible", "Arm", *COUNT_COLUMNS),
                   [(row["seed"], row["eligible"], arm.upper(), *counts.values()) for row in pairs
                    for arm, counts in (*row["counts"].items(), ("V3 − V1", row["delta"]))])
    lines += ["", "### Open view (runner scores, informational)", ""]
    lines += table(("Seed", "Arm", "Status", "Scored", "Correct", "Right value"),
                   [(row["seed"], arm.upper(), *(views[OPEN].get(key) for key in
                     ("status", "scored", "correct", "right_value_given")))
                    for row in pairs for arm, views in row["views"].items()])
    lines += ["", "## Gates", "", "Evidence paths are relative to the arm and seed's runner output.", ""]
    lines += table(("Seed", "Arm", "Gate", "Result", "Observed", "Evidence"),
                   [(row["seed"], arm.upper(), gate["name"], "PASS" if gate["ok"] else "FAIL",
                     json.dumps(gate["observed"]) + (f" ({gate['reason']})" if "reason" in gate else ""),
                     ", ".join(gate["evidence"])) for row in pairs for arm, gates in row["gates"].items()
                    for gate in gates])
    result = report["verdict"]
    if "right_delta_by_state" in result:
        lines += ["", f"Minimum right-and-keyed gain for PASS: {result['minimum_right_and_keyed_gain']}.",
                  f"Net total-right gain from ORDERED or UNORDERED facts: {result['positional_right_delta']}."]
    return "\n".join([*lines, "", verdict_line(result), "", BAR_DETAIL[result["bar"]], ""])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("v1", "v3", "material", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, choices=(1, 2, 3), default=(1, 2, 3))
    args = parser.parse_args(argv)
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must be unique")
    roots = {"v1": args.v1, "v3": args.v3}
    try:
        for root in (*roots.values(), args.material):
            if not root.is_dir():
                raise ValueError(f"{root}: input directory does not exist")
        report = compare(roots, args.material, args.seeds)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "cell3.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (args.out / "cell3.md").write_text(markdown(report), encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        print(f"cell3_compare: {exc}", file=sys.stderr)
        return 2
    for arm, data in report["arms"].items():
        print(arm.upper(), " ".join(f"{key}={value}" for key, value in data["counts"].items()))
    print(verdict_line(report["verdict"]))
    return EXIT[report["verdict"]["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
