import json
import subprocess
import sys
from pathlib import Path

import pytest

DECISION = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DECISION))
from b1_feasibility import EVENT_FIELDS, read_run  # noqa: E402


def run_dir(tmp_path, *events, ratio=0.33, missing=()):
    tmp_path.mkdir(exist_ok=True)
    summary, receipts = [], []
    for index, fields in enumerate(events):
        event = dict(event=index, row_index=2 + index, tokens_at_trigger=151_000, sweep_this_event=True,
                     depth_target_active=True, depth_target_met=False, stop_reason="raw_prefix_drained",
                     whole_prompt_tokens_after=100_000)
        event.update(fields)
        summary.append({key: event[key] for key in EVENT_FIELDS})
        if index not in missing:
            receipt = dict(depth_target_tokens=89_760, min_achievable_fill_tokens=31_000,
                           target_at_or_above_min_fill=True, summariser_calls=dict(total=0, errored=0))
            receipts.append({**receipt, **event, **({"messages_sha256": "a" * 64} if index == 0 else {})})
    arm = dict(name="LCMX-env-file", env={"LCM_DEPTH_TARGET_RATIO": str(ratio)})
    (tmp_path / "summary.json").write_text(json.dumps(
        dict(arm=arm, seed="seed-1", run="1", context_length=272_000, events=summary)))
    (tmp_path / "min-fill.jsonl").write_text("".join(json.dumps(receipt) + "\n" for receipt in receipts))
    return tmp_path


@pytest.mark.parametrize(("fields", "cause"), [
    (dict(stop_reason="summary_route_unavailable", target_at_or_above_min_fill=False,
          min_achievable_fill_tokens=92_000), "target_below_min_fill"),
    (dict(stop_reason="summary_route_unavailable"), "summariser_route_failed"),
    (dict(stop_reason="soft_target_reached", summariser_calls=dict(total=2, errored=2)), "time_budget_stop"),
    (dict(stop_reason="time_budget_exhausted", summariser_calls=dict(total=1, errored=1)), "time_budget_stop"),
    (dict(stop_reason="soft_target_reached", summariser_calls=dict(total=2, errored=1)), "time_budget_stop"),
    (dict(stop_reason="leaf_summary_error", summariser_calls=dict(total=2, errored=1)), "summariser_route_failed"),
    (dict(stop_reason="summary_result_rejected"), "summariser_route_failed"),
    (dict(stop_reason="condensation_error"), "summariser_route_failed"),
    (dict(summariser_calls=dict(total=1, errored=1)), "summariser_route_failed"),
    (dict(stop_reason="prepared_leaves_promoted"), "ended_on_prepared_summaries"),
    (dict(stop_reason="foreground deadline crossed"), "engine_stopped_short"),
    ({}, "engine_stopped_short"),
])
def test_missed_causes(tmp_path, fields, cause):
    report = read_run(run_dir(tmp_path, fields))
    assert report["last_unmet_cause"] == report["events"][0]["cause"] == cause
    assert report["target_active"] and not (report["met_any"] or report["met_all"] or report["qualifies"])
    if cause == "target_below_min_fill":
        path = tmp_path / "min-fill.jsonl"
        receipt = json.loads(path.read_text())
        receipt["target_at_or_above_min_fill"] = True
        path.write_text(json.dumps(receipt) + "\n")
        assert read_run(tmp_path)["last_unmet_cause"] == "summariser_route_failed"


def test_cli_aggregates_and_requires_every_active_event(tmp_path):
    met = dict(depth_target_met=True)
    inactive = dict(depth_target_active=False, depth_target_met=None, depth_target_tokens=None)
    good = run_dir(tmp_path / "good", met, inactive, dict(met, min_achievable_fill_tokens=29_000))
    missed = run_dir(tmp_path / "missed", met, inactive, dict(stop_reason="soft_target_reached"))
    subprocess.run([sys.executable, str(DECISION / "b1_feasibility.py"), str(good), str(missed)], cwd=tmp_path, check=True)
    report = json.loads((tmp_path / "b1-feasibility.json").read_text())
    assert report["schema"] == "b1-feasibility-v1"
    first, second = report["runs"]
    assert (first["arm"], first["seed"], first["run"], first["ratio"], first["context_length"]) == (
        "LCMX-env-file", "seed-1", "1", 0.33, 272_000,
    )
    assert first["floor"] == {"min": 29_000, "max": 31_000, "last": 29_000}
    assert first["floor_kind"] == "lower_bound_summary_prefix_excluded"
    assert first["event0"] == {"row_index": 2, "tokens": 151_000, "digest": "a" * 64}
    assert first["target_tokens"] == 89_760
    assert first["met_any"] and first["met_all"] and first["qualifies"]
    assert first["last_unmet_cause"] is None
    assert second["met_any"] and not (second["met_all"] or second["qualifies"])
    assert second["last_unmet_cause"] == "time_budget_stop"


@pytest.mark.parametrize(("ratio", "reason"), [(0, "n/a"), (0.33, "untested")])
def test_target_absent(tmp_path, ratio, reason):
    record = read_run(run_dir(tmp_path, dict(depth_target_active=False, depth_target_met=None), ratio=ratio))
    assert record["last_unmet_cause"] == reason
    assert not (record["target_active"] or record["met_any"] or record["met_all"] or record["qualifies"])
    assert record["target_tokens"] is None


def test_missing_sweep_receipt_disqualifies(tmp_path):
    directory = run_dir(tmp_path, dict(depth_target_met=True), dict(sweep_this_event=False, depth_target_active=None),
                        missing=(0, 1))
    record = read_run(directory)
    assert record["last_unmet_cause"] == "floor_not_recorded"
    assert record["events"][1]["cause"] is None
    assert record["floor"] == dict(min=None, max=None, last=None)
    assert record["met_all"] and not record["qualifies"]


def test_last_active_miss_survives_later_missing_inactive_receipt(tmp_path):
    directory = run_dir(tmp_path, dict(stop_reason="time_budget_exhausted"),
                        dict(depth_target_active=False, depth_target_met=None), missing=(1,))
    record = read_run(directory)
    assert [event["cause"] for event in record["events"]] == ["time_budget_stop", "floor_not_recorded"]
    assert record["last_unmet_cause"] == "time_budget_stop"
    assert record["qualifies"] is False


@pytest.mark.parametrize("reason", [
    "pressure_yield_armed", "tail_tool_result_may_stub", "tail_row_carries_summary",
])
def test_withheld_floor_does_not_prove_target_unreachable(tmp_path, reason):
    report = read_run(run_dir(tmp_path, dict(target_at_or_above_min_fill=None, proof_withheld=[reason],
                                           depth_target_tokens=10_000)))
    assert report["last_unmet_cause"] == "engine_stopped_short"
