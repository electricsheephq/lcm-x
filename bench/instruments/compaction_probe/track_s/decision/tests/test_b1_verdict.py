"""Synthetic B1 driver runs and counterexamples for the ordered verdict."""
from fractions import Fraction
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import random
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


@pytest.mark.parametrize("classes", [[], [""], ["CORRECT"]])
def test_rules_require_judgeable_classes(classes):
    with pytest.raises(ValueError, match="invalid rules value"):
        b1.parse_rules(json.dumps(RULES | {"judge_classes": classes}))


def write(path, value):
    path.write_text(json.dumps(value) + "\n")


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def patch_json(path, **updates):
    write(path, b1.load(path) | updates)


@pytest.fixture
def cli_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for seed in b1.SEEDS:
        material = Path("material") / f"seed-{seed}"
        material.mkdir(parents=True)
        facts = [dict(id=fact_id(seed, i), value=f"synthetic-value-{i:02}", placement="early", **{"class": "fact"})
                 for i in range(20)]
        traps = [{"id": f"S{seed}-F01-9"}]
        write(material / "facts.json", facts)
        write(material / "traps.json", traps)
        write(material / "continuation.json", {"id": "state", "row_index": 0})
        write(material / "deep_metadata.json", {"checkpoint_answers": {"1023": facts}})
        write_rows(material / "probe_batches.jsonl", [dict(id="batch", probes=[{"id": f["id"]} for f in facts + traps])])
        write(material / "material.manifest.json", {"continuity": [], "shas": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(material.iterdir())
        }})

    def create(reader, arm, design, seed, *, ratio=None, window=272000, digest=None, checkpoint=True):
        arm_name = "LCMX-env-file" if arm == "plain" else "LCMX-env-file-open"
        seed_label = f"seed-{seed}"
        directory = Path(reader, design, arm_name, seed_label, "1")
        directory.mkdir(parents=True)
        material = Path("material", seed_label)
        ratio = {"D0": "0", "D33": "0.33", "D12": "0.12"}.get(design) if ratio is None else ratio
        env = b1.COMMON_ENV | {"LCM_DEPTH_TARGET_RATIO": ratio}
        arm_record = dict(name=arm_name, kind=arm, env=env)
        if digest:
            arm_record["env_file"] = {"sha256": digest}
        material_sha = hashlib.sha256((material / "material.manifest.json").read_bytes()).hexdigest()
        active = float(ratio) != 0
        event = dict(event=0, row_index=8, tokens_at_trigger=136001, sweep_this_event=active,
                     depth_target_active=active, depth_target_met=active,
                     nodes=[{"depth": 3 if active else 1}], status="compacted")
        # As the driver records it: the env file's set plus the storage paths it sets inside the run directory.
        effective = env | {"LCM_DATABASE_PATH": str(directory / "lcm.db"), "LCM_HERMES_BASE_DIR": str(directory)}
        summary = dict(arm=arm_record, seed=seed_label, run="1", context_length=window, worktree_head="e" * 40,
                       effective_lcm_env=effective, material_sha256=material_sha, status="DONE", events=[event])
        write(directory / "summary.json", summary)
        write(directory / "config.json", {"depth_target_ratio": float(ratio)})
        write_rows(directory / "min-fill.jsonl", [dict(event=0, row_index=8, messages_sha256="a" * 64,
                                                       min_achievable_fill_tokens=100)])
        if checkpoint:
            cp = directory / "cp-1023"
            cp.mkdir()
            readback = {"model": reader, "pin_ok": True}
            write(cp / "summary.json", summary | dict(checkpoint=1023, stop_row_index=1023, summary_tokens=50,
                                                     prompt_tokens=100, reader_readback=readback))
            facts = b1.load(material / "facts.json")
            rows = [dict(probe_id=f["id"], probe_kind="fact", answer=f["value"]) for f in facts]
            rows.append(dict(probe_id=f"S{seed}-F01-9", probe_kind="trap", answer="private fixture text"))
            write_rows(cp / "results.jsonl", [
                dict(row, schema="s2-result-v1", kind="probe", arm=arm_name, arm_kind=arm, seed=seed_label, run="1",
                     run_id=f"{arm_name}/{seed_label}/r1/1000", reader="fake", reader_readback=readback,
                     checkpoint_row=1023, batch_id="batch", status="OK")
                for row in rows
            ])
        return directory

    runs = {key: create(*key) for key in product(READERS, ("plain", "open"), ("D0", "D33"), b1.SEEDS)}
    rules = RULES | {"reader_arms": "each"}
    write(Path("rules.json"), rules)
    return runs, create


def run_cli(directories, *options):
    b1.main(["--rules", "rules.json", "--material", "material", *options, *map(str, directories)])
    return b1.load(Path("b1-verdict.json"))


def result_rows(directory):
    return [json.loads(line) for line in (directory / "cp-1023/results.jsonl").read_text().splitlines()]


def scored_answer(directory, fact):
    answer, = (row["answer"] for row in result_rows(directory) if row["probe_id"] == fact)
    return b1.answer_sha256({"answer": answer})


def change_answers(directory, count, answer):
    rows = result_rows(directory)
    for row in rows[:count]:
        row["answer"] = answer
    write_rows(directory / "cp-1023/results.jsonl", rows)


def test_driver_directories_score_equal_then_fail(cli_runs):
    runs, _ = cli_runs
    result = run_cli(runs.values())
    assert result["step5"]["verdict"] == "PASS"
    assert len(result["cells"]) == 4 and all(c["n"] == 60 and c["point"] == 0 for c in result["cells"])
    change_answers(runs[READERS[0], "open", "D33", 1], 4, "I do not know")
    result = run_cli(runs.values())
    assert result["step5"] == {"verdict": "FAIL", "reason": "point loss exceeds 0.05"}
    assert [c["point_count"] for c in result["cells"]] == [0, -4, 0, 0]


def test_shared_run_id_uses_each_directory_answers(cli_runs):
    runs, _ = cli_runs
    left, right = (runs[r, "plain", "D33", 1] for r in READERS)
    assert left != right and result_rows(left)[0]["run_id"] == result_rows(right)[0]["run_id"]
    change_answers(right, 4, "I do not know")
    result = run_cli(runs.values())
    assert result["step5"]["verdict"] == "FAIL"
    points = {(r["reader"], r["reader_arm"]): r["point_count"] for r in result["cells"]}
    assert points[READERS[0], "plain"] == 0 and points[READERS[1], "plain"] == -4


def test_stopped_readers_run_cannot_borrow_feasibility(cli_runs):
    runs, _ = cli_runs
    stopped = runs[READERS[1], "plain", "D33", 3] / "summary.json"
    event, = b1.load(stopped)["events"]
    patch_json(stopped, events=[event, event | dict(event=1, row_index=1024, sweep_this_event=False,
                                                  depth_target_met=False, stop_reason="time_budget_exhausted")])
    result = run_cli(runs.values())
    assert result["step5"] == {"verdict": "INCONCLUSIVE", "reason": "untested at 272k"}
    assert result["qualifying_seeds"] == [1, 2]
    targets = [row for row in result["feasibility"]["runs"]
               if row["arm"] == "LCMX-env-file" and row["design"] == "D33" and row["seed"] == "seed-3"]
    assert {row["reader"]: row["last_unmet_cause"] for row in targets} == {
        READERS[0]: None, READERS[1]: "time_budget_stop",
    }


def test_effective_ratio_classifies_d33_path_as_d0(cli_runs):
    runs, create = cli_runs
    key = (READERS[0], "plain", "D33", 1)
    runs.pop(key)
    disguised = create(READERS[0], "plain", "label-D33", 1, ratio="0", digest="b" * 64)
    for path in (disguised / "summary.json", disguised / "cp-1023/summary.json"):
        arm = b1.load(path)["arm"]
        patch_json(path, arm=arm | {"env": arm["env"] | {"LCM_DEPTH_TARGET_RATIO": "0.33"}})
    runs[READERS[0], "plain", "D0", 1] = disguised
    result = run_cli(runs.values())
    assert result["step5"]["verdict"] == "INCONCLUSIVE"
    assert result["cells"][0]["missing_seeds"] == [1]
    row = result["feasibility"]["runs"][0]
    assert row["design"] == "D0" and row["ratio"] == 0


def test_event0_pairs_each_readers_own_directories(cli_runs):
    runs, _ = cli_runs
    for design in ("D0", "D33"):
        directory = runs[READERS[1], "plain", design, 1]
        patch_json(directory / "min-fill.jsonl", messages_sha256="b" * 64)
    assert run_cli(runs.values())["step5"]["verdict"] == "PASS"
    patch_json(directory / "min-fill.jsonl", messages_sha256="a" * 64)
    assert run_cli(runs.values())["step5"]["reason"] == "unmatched pair"


@pytest.mark.parametrize("checkpoint", [900, None], ids=["other-checkpoint", "no-checkpoint"])
def test_judged_rows_must_name_the_scored_checkpoint(cli_runs, capsys, checkpoint):
    runs, _ = cli_runs
    change_answers(runs[READERS[0], "plain", "D33", 1], 4, "wrong answer")
    row = dict(reader=READERS[0], reader_arm="plain", design="D33", seed=1, fact_id=fact_id(1, 0), success=True)
    write_rows(Path("judged.jsonl"), [row if checkpoint is None else row | dict(checkpoint=checkpoint)])
    with pytest.raises(SystemExit) as exc:
        run_cli(runs.values(), "--judged", "judged.jsonl")
    assert exc.value.code == 2 and "checkpoint" in capsys.readouterr().err


def test_an_extension_run_cannot_fill_a_missing_r1_cell(cli_runs, capsys):
    runs, _ = cli_runs
    directory = runs[READERS[0], "plain", "D33", 1]
    for path in (directory / "summary.json", directory / "cp-1023/summary.json"):
        patch_json(path, run="2")
    with pytest.raises(SystemExit) as exc:
        run_cli(runs.values())
    assert exc.value.code == 2 and "run r1 only" in capsys.readouterr().err


@pytest.mark.parametrize("failure", ["pin-mismatch", "no-readback"])
def test_a_failed_reader_cell_leaves_another_readers_fail_standing(cli_runs, failure):
    runs, _ = cli_runs
    change_answers(runs[READERS[0], "plain", "D33", 1], 4, "I do not know")
    cp = runs[READERS[1], "plain", "D33", 2] / "cp-1023"
    readback = dict(model="UNREAD", effort="UNREAD", pin_ok=False) if failure == "pin-mismatch" else None
    patch_json(cp / "summary.json", reader_readback=readback, status="FAILED")
    rows = result_rows(cp.parent)
    for item in rows:
        item.update(reader_readback=readback or {}, status="ERROR", answer=None)
    write_rows(cp / "results.jsonl", rows)
    result = run_cli(runs.values())
    assert result["step5"] == {"verdict": "FAIL", "reason": "point loss exceeds 0.05"}
    assert sorted(result["reader_identities"]) == sorted(READERS)


def test_deepest_depth_reads_the_whole_run(cli_runs):
    runs, _ = cli_runs
    directory = runs[READERS[0], "plain", "D33", 1]
    summary = b1.load(directory / "summary.json")
    event, = summary["events"]
    later = event | dict(event=1, row_index=1100, nodes=[{"depth": 5}])
    patch_json(directory / "summary.json", events=[event, later])
    assert run_cli(runs.values())["max_dag_depth"]["D33"] == 5


def test_an_unlisted_preset_with_a_design_ratio_refuses(cli_runs, capsys):
    runs, _ = cli_runs
    key = (READERS[0], "plain", "D33", 2)
    for path in (runs[key] / "summary.json", runs[key] / "cp-1023/summary.json"):
        summary = b1.load(path)
        env = summary["effective_lcm_env"] | {"LCM_CONDENSATION_FANIN": "8"}
        patch_json(path, effective_lcm_env=env, arm=summary["arm"] | {"env": env})
    with pytest.raises(SystemExit) as exc:
        run_cli(runs.values())
    assert exc.value.code == 2 and "LCM_CONDENSATION_FANIN" in capsys.readouterr().err


def test_design_runs_must_share_every_line_but_the_ratio(cli_runs, capsys):
    runs, _ = cli_runs
    directory = runs[READERS[0], "open", "D0", 3]
    for path in (directory / "summary.json", directory / "cp-1023/summary.json"):
        summary = b1.load(path)
        extra = {"LCM_SUMMARY_PROMPT_VERSION": "2"}
        patch_json(path, arm=summary["arm"] | {"env": summary["arm"]["env"] | extra},
                   effective_lcm_env=summary["effective_lcm_env"] | extra)
    with pytest.raises(SystemExit) as exc:
        run_cli(runs.values())
    assert exc.value.code == 2 and "other than the depth-target ratio" in capsys.readouterr().err


def test_a_stale_judged_row_refuses(cli_runs, capsys):
    runs, _ = cli_runs
    directory = runs[READERS[0], "plain", "D33", 1]
    fact = fact_id(1, 0)
    digest = scored_answer(directory, fact)
    change_answers(directory, 1, "a different answer")
    write_rows(Path("judged.jsonl"), [dict(reader=READERS[0], reader_arm="plain", design="D33", seed=1, fact_id=fact,
                                           checkpoint=1023, success=True, answer_sha256=digest)])
    with pytest.raises(SystemExit) as exc:
        run_cli(runs.values(), "--judged", "judged.jsonl")
    assert exc.value.code == 2 and "different answer" in capsys.readouterr().err


@pytest.mark.parametrize("field,value,message", [
    ("target_active", True, "its runs show False"),
    ("last_unmet_cause", None, "its runs show 'time_budget_stop'"),
], ids=["inactive", "stop-cause"])
def test_a_preset_row_must_agree_with_its_runs(cli_runs, capsys, field, value, message):
    runs, create = cli_runs
    digest = "c" * 64
    presets = [create(reader, arm, "preset-x", seed, ratio="0.2", digest=digest)
               for reader in READERS for arm in ("plain", "open") for seed in b1.SEEDS]
    stopped = presets[0] / "summary.json"
    event, = b1.load(stopped)["events"]
    late = dict(event=1, row_index=1024, sweep_this_event=False, depth_target_met=False,
                stop_reason="time_budget_exhausted")
    events = [event | dict(depth_target_active=False, sweep_this_event=False, depth_target_met=False)] \
        if field == "target_active" else [event, event | late]
    patch_json(stopped, events=events)
    write(Path("presets.json"), {"preset-x": {"env_file_sha256": digest, field: value}})
    with pytest.raises(SystemExit) as exc:
        run_cli([*runs.values(), *presets], "--presets", "presets.json")
    assert exc.value.code == 2 and message in capsys.readouterr().err


@pytest.mark.parametrize("case,message", [
    ("arm", "invalid B1 arm"), ("seed", "invalid B1 arm"), ("ratio", "unsupported depth-target ratio"),
    ("window", "272k window"), ("metadata", "differs from its run"), ("head", "different product heads"),
    ("no-head", "no product head"), ("cp-head", "differs from its run"),
])
def test_derivation_refusals(cli_runs, capsys, case, message):
    runs, _ = cli_runs
    directory = runs[READERS[0], "plain", "D0", 1]
    summary = b1.load(directory / "summary.json")
    updates = {
        "arm": dict(arm=summary["arm"] | {"name": "LCMX-fleet"}),
        "seed": dict(seed="seed-9"),
        "ratio": dict(effective_lcm_env=summary["effective_lcm_env"] | {"LCM_DEPTH_TARGET_RATIO": "0.5"}),
        "window": dict(context_length=128000),
        "head": dict(worktree_head="f" * 40),
        "no-head": dict(worktree_head=None),
    }
    if case == "cp-head":
        patch_json(directory / "cp-1023/summary.json", worktree_head="f" * 40)
    elif case in ("head", "no-head", "window"):
        for path in (directory / "summary.json", directory / "cp-1023/summary.json"):
            patch_json(path, **updates[case])
    elif case == "metadata":
        patch_json(directory / "cp-1023/summary.json", context_length=128000)
    else:
        patch_json(directory / "summary.json", **updates[case])
    with pytest.raises(SystemExit) as exc:
        run_cli(runs.values())
    assert exc.value.code == 2 and message in capsys.readouterr().err


def test_the_1m_row_never_supplies_the_272k_depth(cli_runs):
    runs, create = cli_runs
    million = create(READERS[0], "plain", "D33-1m", 1, ratio="0.33", window=1000000, checkpoint=False)
    summary = b1.load(million / "summary.json")
    event, = summary["events"]
    patch_json(million / "summary.json", events=[event | dict(nodes=[{"depth": 9}])])
    assert run_cli([*runs.values(), million])["max_dag_depth"]["D33"] == 3


@pytest.mark.parametrize("field,value", [("target_active", False), ("last_unmet_cause", "time_budget_stop")],
                         ids=["says-inactive", "says-stopped"])
def test_a_preset_row_cannot_contradict_clean_runs_either(cli_runs, capsys, field, value):
    runs, create = cli_runs
    digest = "c" * 64
    presets = [create(reader, arm, "preset-x", seed, ratio="0.2", digest=digest)
               for reader in READERS for arm in ("plain", "open") for seed in b1.SEEDS]
    write(Path("presets.json"), {"preset-x": {"env_file_sha256": digest, field: value}})
    with pytest.raises(SystemExit) as exc:
        run_cli([*runs.values(), *presets], "--presets", "presets.json")
    assert exc.value.code == 2 and "its runs show" in capsys.readouterr().err


def test_a_shared_off_card_setting_refuses(cli_runs, capsys):
    runs, _ = cli_runs
    for directory in runs.values():
        for path in (directory / "summary.json", directory / "cp-1023/summary.json"):
            summary = b1.load(path)
            patch_json(path, effective_lcm_env=summary["effective_lcm_env"] | {"LCM_LEAF_CHUNK_TOKENS": "20000"})
    with pytest.raises(SystemExit) as exc:
        run_cli(runs.values())
    assert exc.value.code == 2 and "LCM_LEAF_CHUNK_TOKENS" in capsys.readouterr().err


def test_scored_answers_must_come_from_run_r1(cli_runs, capsys):
    runs, _ = cli_runs
    directory = runs[READERS[0], "plain", "D33", 1]
    rows = result_rows(directory)
    for row in rows:
        row["run"] = "2"
    write_rows(directory / "cp-1023/results.jsonl", rows)
    with pytest.raises(SystemExit) as exc:
        run_cli(runs.values())
    assert exc.value.code == 2 and "not run r1" in capsys.readouterr().err


def test_a_failed_pin_in_the_result_rows_is_a_missing_cell(cli_runs):
    runs, _ = cli_runs
    directory = runs[READERS[1], "plain", "D33", 2]
    patch_json(directory / "cp-1023/summary.json", reader_readback=None)
    rows = result_rows(directory)
    for row in rows:
        row["reader_readback"] = dict(model=READERS[1], pin_ok=False)
    write_rows(directory / "cp-1023/results.jsonl", rows)
    result = run_cli(runs.values())
    assert result["step5"]["verdict"] == "INCONCLUSIVE"
    assert 2 in next(c for c in result["cells"] if c["reader"] == READERS[1] and c["reader_arm"] == "plain")[
        "missing_seeds"]


def test_a_judged_row_for_an_answer_not_scored_refuses(cli_runs, capsys):
    runs, _ = cli_runs
    write_rows(Path("judged.jsonl"), [dict(reader="someone-else", reader_arm="plain", design="D33", seed=1,
                                           fact_id=fact_id(1, 0), checkpoint=1023, success=True,
                                           answer_sha256="0" * 64)])
    with pytest.raises(SystemExit) as exc:
        run_cli(runs.values(), "--judged", "judged.jsonl")
    assert exc.value.code == 2 and "names no scored answer" in capsys.readouterr().err


def test_a_d12_checkpoint_from_another_head_refuses(cli_runs, capsys):
    runs, create = cli_runs
    d12 = create("mechanics-only", "plain", "D12", 1)
    event, = b1.load(d12 / "cp-1023/summary.json")["events"]
    patch_json(d12 / "cp-1023/summary.json", worktree_head="f" * 40, events=[event | dict(nodes=[{"depth": 9}])])
    with pytest.raises(SystemExit) as exc:
        run_cli([*runs.values(), d12])
    assert exc.value.code == 2 and "differs from its run" in capsys.readouterr().err


def test_an_empty_checkpoint_after_a_failed_pin_is_a_missing_cell(cli_runs):
    runs, _ = cli_runs
    change_answers(runs[READERS[0], "plain", "D33", 1], 4, "I do not know")
    cp = runs[READERS[1], "plain", "D33", 2] / "cp-1023"
    patch_json(cp / "summary.json", reader_readback=dict(model="UNREAD", effort="UNREAD", pin_ok=False), status="FAILED")
    (cp / "results.jsonl").write_text("")
    result = run_cli(runs.values())
    assert result["step5"] == {"verdict": "FAIL", "reason": "point loss exceeds 0.05"}


def test_a_named_preset_stop_counts_even_before_a_later_route_failure(cli_runs):
    runs, create = cli_runs
    digest = "a" * 64
    write(Path("presets.json"), {"preset-1": dict(env_file_sha256=digest, wait_p90=3, default_wait_p90=3,
                                                 event0_matched=True)})
    presets = [create(reader, arm, "preset-1", seed, ratio="0.2", digest=digest)
               for reader, arm, seed in product(READERS, ("plain", "open"), b1.SEEDS)]
    event, = b1.load(presets[0] / "summary.json")["events"]
    stop = dict(sweep_this_event=False, depth_target_met=False)
    patch_json(presets[0] / "summary.json", events=[
        event, event | stop | dict(event=1, row_index=1024, stop_reason="time_budget_exhausted"),
        event | stop | dict(event=2, row_index=1100, stop_reason="summary_route_unavailable"),
    ])
    result = run_cli([*runs.values(), *presets], "--presets", "presets.json")
    assert result["presets"] == {"preset-1": "not eligible"}


def test_a_judged_row_for_an_item_with_no_answer_refuses(cli_runs, capsys):
    runs, _ = cli_runs
    directory = runs[READERS[0], "plain", "D33", 1]
    fact = fact_id(1, 0)
    write_rows(directory / "cp-1023/results.jsonl", [row for row in result_rows(directory) if row["probe_id"] != fact])
    write_rows(Path("judged.jsonl"), [dict(reader=READERS[0], reader_arm="plain", design="D33", seed=1, fact_id=fact,
                                           checkpoint=1023, success=True, answer_sha256=b1.answer_sha256({}))])
    with pytest.raises(SystemExit) as exc:
        run_cli(runs.values(), "--judged", "judged.jsonl")
    assert exc.value.code == 2 and "no recorded answer" in capsys.readouterr().err


def test_result_rows_from_another_checkpoint_refuse(cli_runs, capsys):
    runs, _ = cli_runs
    directory = runs[READERS[0], "plain", "D33", 1]
    write_rows(directory / "cp-1023/results.jsonl", [row | dict(checkpoint_row=900) for row in result_rows(directory)])
    with pytest.raises(SystemExit) as exc:
        run_cli(runs.values())
    assert exc.value.code == 2 and "result rows from checkpoint 900" in capsys.readouterr().err


def test_preset_fields_come_only_from_the_compared_reader_arms(cli_runs):
    runs, create = cli_runs
    write(Path("rules.json"), RULES | {"reader_arms": "plain"})
    digest = "a" * 64
    write(Path("presets.json"), {"preset-1": dict(env_file_sha256=digest, wait_p90=3, default_wait_p90=3,
                                                 event0_matched=True)})
    presets = {(reader, arm, seed): create(reader, arm, "preset-1", seed, ratio="0.2", digest=digest)
               for reader, arm, seed in product(READERS, ("plain", "open"), b1.SEEDS)}
    unused = presets[READERS[0], "open", 1] / "summary.json"
    event, = b1.load(unused)["events"]
    patch_json(unused, events=[event, event | dict(event=1, row_index=1024, sweep_this_event=False,
                                                   depth_target_met=False, stop_reason="time_budget_exhausted")])
    result = run_cli([*runs.values(), *presets.values()], "--presets", "presets.json")
    assert result["presets"] == {"preset-1": "eligible"}


@pytest.mark.parametrize("change", ["no-kind", "mixed-run"])
def test_every_scored_row_comes_from_this_checkpoint_of_run_r1(cli_runs, capsys, change):
    runs, _ = cli_runs
    directory = runs[READERS[0], "plain", "D33", 1]
    rows = result_rows(directory)
    if change == "no-kind":
        rows[1].pop("kind")
        rows[1]["checkpoint_row"] = 900
    else:
        rows[1]["run"] = "2"
    write_rows(directory / "cp-1023/results.jsonl", rows)
    with pytest.raises(SystemExit) as exc:
        run_cli(runs.values())
    assert exc.value.code == 2 and ("checkpoint 900" if change == "no-kind" else "not run r1") in capsys.readouterr().err


def test_a_judged_row_for_a_blank_answer_refuses(cli_runs, capsys):
    runs, _ = cli_runs
    directory = runs[READERS[0], "plain", "D33", 1]
    fact = fact_id(1, 0)
    change_answers(directory, 1, "  ")
    write_rows(Path("judged.jsonl"), [dict(reader=READERS[0], reader_arm="plain", design="D33", seed=1, fact_id=fact,
                                           checkpoint=1023, success=True, answer_sha256=scored_answer(directory, fact))])
    with pytest.raises(SystemExit) as exc:
        run_cli(runs.values(), "--judged", "judged.jsonl")
    assert exc.value.code == 2 and "no recorded answer" in capsys.readouterr().err


def test_an_omitted_answer_in_a_judge_class_is_a_miss_not_unjudged(cli_runs):
    runs, _ = cli_runs
    change_answers(runs[READERS[0], "plain", "D33", 1], 1, None)
    cell = next(c for c in run_cli(runs.values())["cells"] if c["reader"] == READERS[0] and c["reader_arm"] == "plain")
    assert (cell["unjudged"], cell["point_count"], cell["complete"]) == (0, -1, True)


def test_a_checkpoint_without_its_summary_is_a_missing_cell(cli_runs):
    runs, _ = cli_runs
    (runs[READERS[0], "plain", "D33", 1] / "cp-1023/summary.json").unlink()
    result = run_cli(runs.values())
    assert result["step5"] == {"verdict": "INCONCLUSIVE", "reason": "missing or incomplete evidence"}


def test_duplicate_derived_cell_names_both_directories(cli_runs, capsys):
    runs, create = cli_runs
    first = runs[READERS[0], "plain", "D0", 1]
    second = create(READERS[0], "plain", "different-name", 1, ratio="0")
    with pytest.raises(SystemExit) as exc:
        run_cli([first, second])
    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert "duplicate cell" in error and str(first) in error and str(second) in error


@pytest.mark.parametrize("policy", ["inconclusive", "miss", "drop_paired"])
@pytest.mark.parametrize("cls", ["HALLUCINATE", "MISSING", "READER_TRUNCATED"])
def test_admission_loss_precedes_judging_and_incomplete_policy(cli_runs, monkeypatch, policy, cls):
    runs, _ = cli_runs
    reader, arm, design, seed = READERS[0], "plain", "D33", 1
    directory = runs[reader, arm, design, seed]
    cp = directory / "cp-1023"
    fact = fact_id(seed, 0)
    patch_json(cp / "summary.json", admission={"facts_not_admitted": [fact]})
    options = []
    if cls == "HALLUCINATE":
        change_answers(directory, 1, "wrong answer")
        write_rows(Path("judged.jsonl"), [dict(reader=reader, reader_arm=arm, design=design, seed=seed,
                                               fact_id=fact, checkpoint=1023, success=True,
                                               answer_sha256=scored_answer(directory, fact))])
        options = ["--judged", "judged.jsonl"]
    elif cls == "MISSING":
        write_rows(cp / "results.jsonl", result_rows(directory)[1:])

    score = b1.score

    def score_with_loss_class(material, source, arm_name):
        receipt = score(material, source, arm_name)
        if source == cp:
            assert receipt["metrics"]["facts_kept"]["lost_before_compaction"]["ids"] == [fact]
            if cls == "READER_TRUNCATED":
                # score_s masks truncation for known losses. Exercise the verdict's precedence
                # even if a scorer reports both labels for the same fact.
                receipt["probes"][fact] = {"class": cls}
            assert receipt["probes"][fact]["class"] == cls
        return receipt

    monkeypatch.setattr(b1, "score", score_with_loss_class)
    patch_json(Path("rules.json"), incomplete_items=policy)
    cell = run_cli(runs.values(), *options)["cells"][0]
    assert (cell["complete"], cell["n"], cell["point_count"]) == (True, 60, -1)
    assert (cell["incomplete"], cell["dropped"], cell["unjudged"]) == (0, 0, 0)


@pytest.mark.parametrize(("status", "reason", "dropped"), [
    ("failed", "missing or incomplete evidence", 0),
    ("no-checkpoint", "missing or incomplete evidence", 0),
    ("truncated-item", "all bounds within 0.05", 1),
])
def test_driver_run_and_item_status(cli_runs, status, reason, dropped):
    runs, create = cli_runs
    key = READERS[1], "plain", "D33", 1
    directory = runs[key]
    if status == "no-checkpoint":
        runs[key] = create(READERS[1], "plain", "stopped-before-checkpoint", 1, ratio="0.33", checkpoint=False)
    elif status == "failed":
        patch_json(directory / "cp-1023/summary.json", status="FAILED")
    else:
        rows = result_rows(directory)
        rows[0].update(answer=None, status="ERROR", error="READER_TRUNCATED")
        write_rows(directory / "cp-1023/results.jsonl", rows)
    result = run_cli(runs.values())
    assert result["step5"]["reason"] == reason
    assert result["cells"][2]["dropped"] == dropped
    assert result["cells"][2]["missing_seeds"] == ([] if dropped else [1])


def test_cli_reports_reader_identities_paths_and_repeatability(cli_runs):
    runs, _ = cli_runs
    directory = runs[READERS[1], "plain", "D0", 1]
    change_answers(directory, 1, "wrong answer")
    # Exercise the scorer's result-row reader readback when the checkpoint lacks it.
    patch_json(directory / "cp-1023/summary.json", reader_readback=None)
    paths = ["./" + str(path) for path in runs.values()]
    unjudged = run_cli(paths)
    assert unjudged["step5"]["verdict"] == "INCONCLUSIVE" and unjudged["cells"][2]["unjudged"] == 1
    judge = dict(reader=READERS[1], reader_arm="plain", design="D0", seed=1, checkpoint=1023)
    write_rows(Path("judged.jsonl"), [dict(judge, fact_id=fact_id(1, i), success=ok,
                                          answer_sha256=scored_answer(directory, fact_id(1, i)))
                                     for i, ok in ((0, True), (1, False))])

    output, card = Path("b1-verdict.json"), Path("b1-verdict.md")
    result = run_cli(paths, "--judged", "judged.jsonl")
    first = output.read_bytes(), card.read_bytes()
    run_cli(paths, "--judged", "judged.jsonl")
    assert first == (output.read_bytes(), card.read_bytes())
    assert result["step5"]["verdict"] == "PASS"
    assert result["cells"][2]["n"] == 60 and result["cells"][2]["point"] == 0
    assert result["rules_sha256"] == hashlib.sha256(Path("rules.json").read_bytes()).hexdigest()
    assert result["max_dag_depth"] == {"D0": 1, "D33": 3}
    assert result["reader_identities"] == {reader: reader for reader in READERS}
    assert result["run_dirs"] == paths
    assert b"private fixture text" not in b"".join(first)
    assert all(value.encode() in first[1] for value in (*paths, *READERS, "Step 5", "Lower bound",
                                                        "2833", "Presets", "Feasibility", "DAG depth"))


def test_presets_match_digest_and_mechanics_are_unscored(cli_runs, monkeypatch):
    runs, create = cli_runs
    digest = "a" * 64
    write(Path("presets.json"), {"preset-1": dict(env_file_sha256=digest, target_active=True, last_unmet_cause=None,
                                                 wait_p90=3, default_wait_p90=3, event0_matched=True)})
    presets = [create(reader, arm, "preset-1", seed, ratio="0.2", digest=digest)
               for reader, arm, seed in product(READERS, ("plain", "open"), b1.SEEDS)]
    d12 = create("mechanics-only", "plain", "D12", 1)
    million = create("mechanics-only", "open", "D33", 1, window=1000000)
    score = b1.score

    def score_272k(material, path, arm):
        assert path.parent not in (d12, million)
        return score(material, path, arm)

    monkeypatch.setattr(b1, "score", score_272k)
    result = run_cli([*runs.values(), *presets, d12, million], "--presets", "presets.json")
    assert result["step5"]["verdict"] == "PASS"
    assert result["presets"] == {"preset-1": "eligible"}
    assert result["max_dag_depth"]["D12"] == 3
    assert result["reader_identities"] == {reader: reader for reader in READERS}


@pytest.mark.parametrize("source", ["material", "run", "checkpoint"])
def test_material_and_summary_digests_are_checked(cli_runs, capsys, source):
    runs, _ = cli_runs
    directory = runs[READERS[0], "plain", "D33", 1]
    if source == "material":
        path = Path("material/seed-1/facts.json")
        path.write_text(path.read_text() + "\n")
    else:
        path = directory if source == "run" else directory / "cp-1023"
        patch_json(path / "summary.json", material_sha256="wrong")
    with pytest.raises(SystemExit) as exc:
        run_cli([directory])
    assert exc.value.code == 2
    assert "material digest mismatch" in capsys.readouterr().err
