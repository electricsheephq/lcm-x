"""Synthetic B1 receipts and counterexamples for the ordered verdict."""
from fractions import Fraction
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import random
import re
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import b1_verdict as b1  # noqa: E402

READERS = ("reader-1", "reader-2")
RULES = dict(checkpoint=1023, reader_arms="plain", resamples=200, rng_seed=7, qualify_rule="met_all",
             incomplete_items="drop_paired", incomplete_max_share=0.05, judge_classes=["HALLUCINATE"])


def fact_id(seed, index):
    return f"S{seed}-F{index // 5:02d}-{index % 5}"


def receipts(arms=("plain",), n=20):
    cells, runs = {}, []
    for arm, seed, design in product(arms, (1, 2, 3), ("D0", "D33")):
        run = dict(arm="LCMX-env-file" if arm == "plain" else "LCMX-env-file-open",
                   seed=seed, run=1, context_length=272000, ratio=0.33 if design == "D33" else 0,
                   event0=dict(row_index=8, tokens=136001, digest="a" * 64),
                   last_unmet_cause=None, floor=dict(min=100, max=120, last=110), events=[{"cause": None}])
        runs.append(dict(run, target_active=design == "D33", met_any=design == "D33",
                         met_all=design == "D33", qualifies=design == "D33"))
        for reader in READERS:
            probes = {fact_id(seed, i): dict(success=True, **{"class": "CORRECT"}) for i in range(n)}
            cells[reader, arm, design, seed] = probes, Fraction(1, 2)
    return cells, dict(schema="b1-feasibility-v1", runs=runs)


def evaluate(cells, floor, judged=None, presets=None, **overrides):
    return b1.evaluate(cells, presets or {}, floor, judged or {}, RULES | overrides)


def probe(cells, design, seed, index, success, cls="CORRECT", reader=READERS[0], arm="plain"):
    cells[reader, arm, design, seed][0][fact_id(seed, index)] = {"class": cls, "success": success}


def reference(strata, draws, seed, *, stratified):
    rng = random.Random(seed)
    pools = list(strata.values()) if stratified else [sum(strata.values(), [])]
    means = []
    for _ in range(draws):
        sample = []
        for pool in pools:
            sample.extend(pool[int(rng.random() * len(pool))] for _ in pool)
        means.append(sum(sample) / len(sample))
    return sorted(means)[math.ceil(draws * .05) - 1]


def test_zero_and_two_item_bootstraps():
    assert b1.statistic({1: [0], 2: [0, 0]}, 50, 7)["lower_bound"] == 0
    # Four equally likely draws produce sums of -2, 0, 0, +2.
    two = b1.statistic({1: [-1, 1]}, 200, 7)
    assert two["point"] == 0 and two["lower_bound"] == -1 and two["upper_loss_bound"] == 1
    assert b1.statistic({1: [-1], 2: [1]}, 200, 7)["lower_bound"] == 0


def test_independent_bootstrap_and_unstratified_control():
    strata = {1: [-1], 2: [0, 0], 3: [1, 1, 1, 1, 1, 1, 1]}
    expected = reference(strata, 1000, 13, stratified=True)
    assert expected == b1.statistic(strata, 1000, 13)["lower_bound"] == 0.6
    assert reference(strata, 1000, 13, stratified=False) != expected


def test_bootstrap_quantile_against_reference_with_varied_items():
    # Varied items inside a stratum make neighbouring order statistics differ, so an off-by-one index shows.
    strata = {1: [-1, 0, 1]}
    expected = reference(strata, 20, 0, stratified=True)
    assert b1.statistic(strata, 20, 0)["lower_bound"] == expected == -2 / 3
    rng = random.Random(0)
    totals = sorted(sum(rng.choices(strata[1], k=3)) for _ in range(20))
    assert totals[1] / 3 != expected  # The next order statistic is a different bound.


def test_rng_reproducibility_and_sensitivity():
    def encoded(seed):
        return json.dumps(b1.statistic({1: [-1, 1]}, 1, seed)).encode()
    assert encoded(1) == encoded(1)
    assert json.loads(encoded(1))["lower_bound"] == 0
    assert json.loads(encoded(2))["lower_bound"] == 1


def test_unqualified_seeds_and_floor_receipt_override():
    cells, floor = receipts()
    target = floor["runs"][-1]
    target.update(qualifies=False, met_all=False)
    result = evaluate(cells, floor)
    assert result["step5"] == {"verdict": "INCONCLUSIVE", "reason": "untested at 272k"}
    assert result["qualifying_seeds"] == [1, 2]
    assert result["qualifying_seed_cells"][0]["n_per_seed"] == {1: 20, 2: 20, 3: 0}
    # The alternate rule qualifies this otherwise identical cell.
    assert evaluate(cells, floor, qualify_rule="met_any")["step5"]["verdict"] == "PASS"
    # A named stop cause disqualifies the seed under either rule (B1 card: target active, no named stop cause).
    target["events"] = [{"cause": None}, {"cause": "time_budget_stop"}]
    assert evaluate(cells, floor, qualify_rule="met_any")["step5"]["reason"] == "untested at 272k"
    target["events"] = [{"cause": None}]
    target["last_unmet_cause"] = "summariser_route_failed"
    assert evaluate(cells, floor, qualify_rule="met_any")["step5"]["reason"] == "untested at 272k"
    target["last_unmet_cause"] = None
    target.update(qualifies=True, met_all=True, events=[{"cause": "floor_not_recorded"}, {"cause": None}])
    assert evaluate(cells, floor)["step5"]["reason"] == "untested at 272k"
    target["events"][0]["cause"] = None
    assert evaluate(cells, floor)["step5"]["verdict"] == "PASS"


def test_feasibility_rows_use_the_drivers_seed_labels_and_b1_arms():
    cells, floor = receipts()
    for i in range(4):
        probe(cells, "D33", 1, i, False)
    assert evaluate(cells, floor)["step5"]["verdict"] == "FAIL"
    for run in floor["runs"]:
        run["seed"] = f"seed-{run['seed']}"  # The driver and b1_feasibility.py record "seed-N".
    labelled = evaluate(cells, floor)
    assert labelled["step5"]["verdict"] == "FAIL" and labelled["qualifying_seeds"] == [1, 2, 3]
    floor["runs"][0]["arm"] = "LCMX-fleet-rc3"  # Another arm's D0 run cannot supply the plain pair.
    assert evaluate(cells, floor)["step5"]["reason"] == "missing or incomplete evidence"
    floor["runs"][0]["arm"] = "LCMX-env-file"
    floor["runs"][0]["seed"] = "smoke-1"
    assert evaluate(cells, floor)["step5"]["reason"] == "missing or incomplete evidence"


@pytest.mark.parametrize("field,value", [("row_index", 9), ("tokens", 136002), ("digest", "b" * 64)])
def test_event0_pairing(field, value):
    cells, floor = receipts()
    for i in range(4):
        probe(cells, "D33", 1, i, False)
    target = floor["runs"][1]
    original = target["event0"][field]
    target["event0"][field] = value
    assert evaluate(cells, floor)["step5"]["reason"] == "unmatched pair"
    target["event0"][field] = None
    assert evaluate(cells, floor)["step5"]["reason"] == "missing or incomplete evidence"
    target["event0"][field] = original
    assert evaluate(cells, floor)["step5"]["verdict"] == "FAIL"


def test_point_failure_precedes_missing_reader_and_judge():
    cells, floor = receipts()
    del cells[READERS[1], "plain", "D33", 2]
    probe(cells, "D33", 1, 0, False, "HALLUCINATE", reader=READERS[1])
    assert evaluate(cells, floor)["step5"]["reason"] == "missing or incomplete evidence"
    for i in range(4):
        probe(cells, "D33", 1, i, False)
    assert evaluate(cells, floor)["step5"]["verdict"] == "FAIL"
    # An unjudged item in the measured reader invalidates that point.
    probe(cells, "D33", 2, 0, False, "HALLUCINATE")
    assert evaluate(cells, floor, incomplete_items="miss")["step5"]["verdict"] == "INCONCLUSIVE"


def test_bound_miss_and_inclusive_pass():
    cells, floor = receipts()
    for i in range(3):
        probe(cells, "D33", 1, i, False)
    result = evaluate(cells, floor)
    assert result["cells"][0]["point"] == -.05
    assert result["step5"]["reason"] == "bound outside 0.05"
    for i in (1, 2):
        probe(cells, "D33", 1, i, True)
    result = evaluate(cells, floor)
    assert result["cells"][0]["lower_bound"] == -.05
    assert result["step5"]["verdict"] == "PASS"


@pytest.mark.parametrize("cls", ["READER_TRUNCATED", "INCOMPLETE", "MISSING"])
def test_incomplete_policies_and_paired_drop_cap(cls):
    cells, floor = receipts()
    for i in range(3):
        probe(cells, "D33", 1, i, False, cls)
    result = evaluate(cells, floor)
    cell = result["cells"][0]
    assert (cell["incomplete"], cell["dropped"], cell["n"], cell["point"]) == (3, 3, 57, 0)
    assert result["step5"]["verdict"] == "PASS"
    assert evaluate(cells, floor, incomplete_items="inconclusive")["step5"]["verdict"] == "INCONCLUSIVE"
    miss = evaluate(cells, floor, incomplete_items="miss")["cells"][0]
    assert (miss["n"], miss["point"], miss["dropped"]) == (60, -.05, 0)
    probe(cells, "D0", 1, 3, False, cls)
    assert evaluate(cells, floor)["step5"]["verdict"] == "INCONCLUSIVE"
    miss = evaluate(cells, floor, incomplete_items="miss")["cells"][0]
    assert miss["point_count"] == -2
    # Under "miss" the cap counts the incomplete items: 4 of 60 is above 0.05.
    assert not miss["complete"]
    assert evaluate(cells, floor, incomplete_items="miss", incomplete_max_share=0.1)["cells"][0]["complete"]


def test_miss_mode_never_completes_a_reader_whose_items_all_failed():
    cells, floor = receipts()
    for design, seed, i in product(("D0", "D33"), (1, 2, 3), range(20)):
        probe(cells, design, seed, i, False, "INCOMPLETE", reader=READERS[1])
    result = evaluate(cells, floor, incomplete_items="miss")
    assert (result["cells"][1]["point"], result["cells"][1]["complete"]) == (0, False)
    assert result["step5"] == {"verdict": "INCONCLUSIVE", "reason": "missing or incomplete evidence"}


def test_reader_arm_modes():
    cells, floor = receipts(("plain", "open"))
    for i in range(4):
        probe(cells, "D33", 1, i, False, arm="open")
    assert evaluate(cells, floor)["step5"]["verdict"] == "PASS"
    assert evaluate(cells, floor, reader_arms="open")["step5"]["verdict"] == "FAIL"
    each = evaluate(cells, floor, reader_arms="each")
    assert each["step5"]["verdict"] == "FAIL" and len(each["cells"]) == 4
    pooled = evaluate(cells, floor, reader_arms="pooled")["cells"][0]
    assert (pooled["n"], pooled["point_count"], pooled["n_per_seed"]) == (120, -4, {1: 20, 2: 20, 3: 20})


def test_share_only_changes_band_and_band_is_point_based():
    cells, floor = receipts()
    for i in range(3):
        probe(cells, "D33", 1, i, False)
    at_band = evaluate(cells, floor)
    assert at_band["band"][0]["verdict"] == "PASS"
    assert at_band["step5"]["reason"] == "bound outside 0.05"
    probe(cells, "D33", 1, 3, False)
    above_band = evaluate(cells, floor)
    assert above_band["band"][0]["verdict"] == "FAIL"
    key = (READERS[1], "plain", "D33", 1)
    cells[key] = cells[key][0], Fraction(49, 100)
    low_share = evaluate(cells, floor)
    assert all(r["verdict"] == "INCONCLUSIVE" for r in low_share["band"])
    assert low_share["step5"] == above_band["step5"]


def test_preset_eligibility():
    cells, floor = receipts()
    for reader, arm, design, seed in list(cells):
        if design == "D33":
            cells[reader, arm, "preset-1", seed] = cells[reader, arm, design, seed]
    deep = dict(target_active=True, last_unmet_cause=None, wait_p90=3, default_wait_p90=3, event0_matched=True)

    def eligibility(**overrides):
        return evaluate(cells, floor, presets={"preset-1": deep | overrides})["presets"]["preset-1"]
    assert eligibility() == "eligible"
    assert eligibility(event0_matched=False) == eligibility(event0_matched=None) == "not decided"
    assert eligibility(target_active=False) == "not decided"
    assert eligibility(wait_p90=4) == "not eligible"
    assert eligibility(last_unmet_cause="time_budget_stop") == "not eligible"
    # A summariser route failure is a failed measurement, not a named stop cause (B1 card: then INCONCLUSIVE).
    assert eligibility(last_unmet_cause="summariser_route_failed") == "not decided"
    for i in range(4):
        probe(cells, "preset-1", 1, i, False)
    assert eligibility() == "not eligible"
    assert eligibility(event0_matched=False) == "not decided"


@pytest.mark.parametrize("mutate", [lambda r: r.pop("rng_seed"), lambda r: r.update(extra=True)])
def test_rules_require_exact_keys(mutate):
    assert b1.parse_rules(json.dumps(RULES)) == RULES
    rules = RULES.copy()
    mutate(rules)
    with pytest.raises(ValueError, match="rules keys"):
        b1.parse_rules(json.dumps(rules))


@pytest.fixture
def cli_receipts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def write(name, value):
        Path(name).write_text(json.dumps(value) + "\n")
        return name
    cells, floor = receipts()
    manifest = []
    for i, ((reader, arm, design, seed), (probes, _)) in enumerate(cells.items()):
        probes[f"S{seed}-F01-9"] = {"class": "HALLUCINATE", "answer": "private fixture text"}
        run_id = f"LCMX-env-file/seed-{seed}/r1/{design}"
        score = write(f"score-{i}.json", dict(schema="score-s-v1", checkpoint_row=1023, probes=probes,
                                             arm="LCMX-env-file", reader=reader, seed=f"seed-{seed}", run_id=run_id,
                                             metrics={"facts_kept": {"issues": []}}))
        share = Path(f"share-{i}")
        share.mkdir()
        write(share / "results.jsonl", dict(schema="s2-result-v1", run_id=run_id))
        ratio = "0.33" if design == "D33" else "0"
        write(share / "summary.json", dict(checkpoint=1023, context_length=272000, summary_tokens=50, prompt_tokens=100,
                                         arm=dict(name="LCMX-env-file", env={}), seed=f"seed-{seed}", run=1,
                                         effective_lcm_env={"LCM_DEPTH_TARGET_RATIO": ratio},
                                         events=[dict(nodes=[dict(depth=i % 4)])]))
        manifest.append(dict(reader=reader, reader_arm=arm, design=design, seed=seed, score_file=score, share_dir=str(share)))
    args = ["--cells", write("cells.json", manifest), "--rules", write("rules.json", RULES),
            "--feasibility", write("floor.json", floor)]
    return manifest, args, write, floor


@pytest.mark.parametrize(("edits", "error"), [
    pytest.param([(1, "receipt", {"arm": "LCMX-env-file-open"})], "receipt arm", id="wrong-arm"),
    pytest.param([(1, "receipt", {"arm": "unrelated-plain"})], "receipt arm", id="unrelated-arm"),
    pytest.param([(1, "receipt", {"reader": READERS[0]})], "reader.*receipts", id="mixed-reader"),
    pytest.param([(1, "receipt", {"reader": None})], "records no reader", id="null-reader"),
    pytest.param([(i, "receipt", {"reader": READERS[0]}) for i in range(1, 12, 2)],
                 "share one recorded reader", id="shared-reader"),
    pytest.param([(1, "row", {"share_dir": None})], "272k window", id="no-window"),
    pytest.param([(1, "summary", {"context_length": 1000000})], "272k window", id="scored-1m"),
    pytest.param([(1, "row", {"score_file": "missing-score.json"})],
                 r"missing-score\.json", id="missing-score"),
    pytest.param([(1, "row", {"share_dir": "missing-share"})],
                 r"missing-share/summary\.json", id="missing-summary"),
    pytest.param([(1, "receipt", {"seed": "seed-2"})], "receipt seed", id="receipt-seed"),
    pytest.param([(1, "summary", {"seed": "seed-2"})], "records arm", id="summary-seed"),
    pytest.param([(1, "summary", {"arm": dict(name="LCMX-env-file-open")})], "records arm", id="summary-arm"),
    pytest.param([(3, "summary", {"effective_lcm_env": {"LCM_DEPTH_TARGET_RATIO": "0"}})],
                 "depth-target ratio", id="d33-ratio"),
    pytest.param([(0, "summary", {"effective_lcm_env": {}, "arm": dict(name="LCMX-env-file", env={})})],
                 None, id="d0-default-ratio"),
])
def test_rejects_wrong_cell_evidence(cli_receipts, edits, error, capsys):
    manifest, args, write, _ = cli_receipts
    b1.main(args)
    assert b1.load(Path("b1-verdict.json"))["step5"]["verdict"] == "PASS"
    for index, kind, patch in edits:
        row = manifest[index]
        if kind == "row":
            row.update(patch)
        else:
            path = Path(row["score_file"]) if kind == "receipt" else Path(row["share_dir"]) / "summary.json"
            write(path, b1.load(path) | patch)
    write("cells.json", manifest)
    if error is None:  # An unset ratio is the product default, 0: valid for D0.
        b1.main(args)
        return
    with pytest.raises(SystemExit) as exc:
        b1.main(args)
    assert exc.value.code == 2
    assert re.search(error, capsys.readouterr().err)
    if edits[0][1] == "summary" and "context_length" in edits[0][2]:
        manifest[1]["score_file"] = None
        write("cells.json", manifest)
        b1.main(args)  # Unscored 1M rows remain valid mechanics-only inputs.


def test_rejects_swapped_score_receipts_and_another_runs_feasibility(cli_receipts, capsys):
    # Distinct receipt files assigned to the opposite designs: only the replay's run_id tells them apart.
    manifest, args, write, floor = cli_receipts
    rows = {b1.cell_key(row): row for row in manifest}
    for (reader, arm, design, seed), row in list(rows.items()):
        if design == "D0":
            twin = rows[reader, arm, "D33", seed]
            row["score_file"], twin["score_file"] = twin["score_file"], row["score_file"]
    write("cells.json", manifest)
    with pytest.raises(SystemExit) as exc:
        b1.main(args)
    assert exc.value.code == 2
    assert "not bound to the replay" in capsys.readouterr().err
    for (reader, arm, design, seed), row in rows.items():
        if design == "D0":
            twin = rows[reader, arm, "D33", seed]
            row["score_file"], twin["score_file"] = twin["score_file"], row["score_file"]
    write("cells.json", manifest)
    b1.main(args)
    result = b1.load(Path("b1-verdict.json"))
    assert result["reader_identities"] == {reader: reader for reader in READERS}
    assert b"Recorded reader" in Path("b1-verdict.md").read_bytes()
    floor["runs"][1]["run"] = 2  # Seed 1's D33 feasibility row from a second run, not the scored run 1.
    write("floor.json", floor)
    with pytest.raises(SystemExit):
        b1.main(args)
    assert "is not the scored run" in capsys.readouterr().err


def test_rules_require_a_judge_class():
    with pytest.raises(ValueError, match="invalid rules value"):
        b1.parse_rules(json.dumps(RULES | {"judge_classes": []}))


@pytest.mark.parametrize("field", ["score_file", "share_dir"])
def test_rejects_d0_evidence_reused_as_d33(cli_receipts, field, capsys):
    # The open review thread: D33 rows pointing at their D0 receipts would make every difference zero.
    manifest, args, write, _ = cli_receipts
    rows = {cell_row: row for row in manifest for cell_row in [b1.cell_key(row)]}
    for (reader, arm, design, seed), row in rows.items():
        if design == "D33":
            row[field] = rows[reader, arm, "D0", seed][field]
    write("cells.json", manifest)
    with pytest.raises(SystemExit) as exc:
        b1.main(args)
    assert exc.value.code == 2
    assert re.search("reuses|depth-target ratio", capsys.readouterr().err)


def test_both_readers_may_share_one_replay(cli_receipts):
    manifest, args, write, _ = cli_receipts
    first = {}
    for row in manifest:
        replay = (row["reader_arm"], row["design"], row["seed"])
        row["share_dir"] = first.setdefault(replay, row["share_dir"])
    write("cells.json", manifest)
    b1.main(args)
    assert b1.load(Path("b1-verdict.json"))["step5"]["verdict"] == "PASS"


@pytest.mark.parametrize(("issue", "reason"), [
    pytest.param("UNRUN: run status FAILED", "missing or incomplete evidence", id="unrun"),
    pytest.param("UNTESTED: no checkpoint", "missing or incomplete evidence", id="untested"),
    pytest.param("INCOMPLETE: READER_TRUNCATED", "all bounds within 0.05", id="truncated-item"),
    pytest.param(None, "missing or incomplete evidence", id="null-score"),
])
def test_run_and_item_status(cli_receipts, issue, reason):
    manifest, args, write, _ = cli_receipts
    row = manifest[3]  # Reader 2's D33 seed 1.
    path = Path(row["score_file"])
    receipt = b1.load(path)
    if issue is None:
        row["score_file"] = None
        write("cells.json", manifest)
    else:
        receipt["metrics"]["facts_kept"]["issues"] = [issue]
        if issue.startswith("INCOMPLETE"):
            # A boolean success must not mask the item's truncation class.
            receipt["probes"][fact_id(row["seed"], 0)] = {"class": "READER_TRUNCATED", "success": True}
        write(path, receipt)
    b1.main(args)
    result = b1.load(Path("b1-verdict.json"))
    assert result["step5"]["reason"] == reason
    cell = result["cells"][1]
    assert cell["dropped"] == (1 if issue == "INCOMPLETE: READER_TRUNCATED" else 0)
    assert cell["missing_seeds"] == ([] if issue == "INCOMPLETE: READER_TRUNCATED" else [1])


def test_cli_receipts_reports_and_repeatability(cli_receipts):
    manifest, args, write, floor = cli_receipts
    key = manifest[1]
    score = b1.load(Path(key["score_file"]))
    fact = fact_id(key["seed"], 0)
    score["probes"][fact] = {"class": "HALLUCINATE", "success": False}
    write(key["score_file"], score)
    b1.main(args)
    output, card = Path("b1-verdict.json"), Path("b1-verdict.md")
    unjudged = json.loads(output.read_bytes())
    assert unjudged["step5"]["verdict"] == "INCONCLUSIVE" and unjudged["cells"][1]["unjudged"] == 1
    judge_key = {k: key[k] for k in ("reader", "reader_arm", "design", "seed")}
    with Path("judged.jsonl").open("w") as handle:
        for fact, success in ((fact, True), (fact_id(key["seed"], 1), False)):
            handle.write(json.dumps(dict(judge_key, fact_id=fact, success=success)) + "\n")
    judged_args = args + ["--judged", "judged.jsonl"]
    b1.main(judged_args)
    first = output.read_bytes(), card.read_bytes()
    b1.main(judged_args)
    assert first == (output.read_bytes(), card.read_bytes())
    result = json.loads(first[0])
    assert result["step5"]["verdict"] == "PASS"
    assert result["cells"][1]["n"] == 60 and result["cells"][1]["point"] == 0
    assert result["rules_sha256"] == hashlib.sha256(Path("rules.json").read_bytes()).hexdigest()
    assert result["feasibility"] == floor and result["max_dag_depth"] == {"D0": 1, "D33": 3}
    assert b"private fixture text" not in b"".join(first)
    assert all(title in first[1] for title in (b"Step 5", b"Lower bound", b"2833", b"Presets", b"Feasibility", b"DAG depth"))


    for fields, error in (({"share_dir": None}, "272k window"),
                          ({"share_dir": "missing"}, "missing summary.json"),
                          ({"score_file": "missing"}, "missing score_file")):
        write("cells.json", [manifest[0] | fields, *manifest[1:]])
        with pytest.raises(ValueError, match=error):
            b1.read_cells(Path("cells.json"), 1023)
    write("cells.json", manifest)
    score["metrics"]["facts_kept"]["issues"] = ["UNRUN: run status FAILED"]
    write(key["score_file"], score)
    loaded, _, _, _ = b1.read_cells(Path("cells.json"), 1023)
    assert loaded[b1.cell_key(key)][0] is None
