"""Report Track S depth-target feasibility from one or more run directories."""
import argparse
import json
from pathlib import Path

EVENT_FIELDS = ("event", "row_index", "tokens_at_trigger", "sweep_this_event", "depth_target_active",
                "depth_target_met", "stop_reason", "whole_prompt_tokens_after")


def missed_cause(event):
    """Name the cause of a missed target. The floor is a lower bound (floor.FLOOR_KIND), so `engine_stopped_short`
    means the miss was not proved unreachable, not that the engine could have gone lower."""
    if event.get("target_at_or_above_min_fill") is False:
        return "target_below_min_fill"
    reason = (event.get("stop_reason") or "").lower()
    if reason in {"summary_route_unavailable", "leaf_summary_error", "summary_result_rejected", "condensation_error"}:
        return "summariser_route_failed"
    if reason == "prepared_leaves_promoted":
        return "ended_on_prepared_summaries"
    if reason in {"time_budget_exhausted", "soft_target_reached"}:
        return "time_budget_stop"
    calls = event.get("summariser_calls") or {}
    if calls.get("total") and calls["total"] == calls.get("errored"):
        return "summariser_route_failed"
    return "engine_stopped_short"


def read_run(directory):
    summary = json.loads((directory / "summary.json").read_text())
    arm = summary["arm"]
    config_path = directory / "config.json"
    config = json.loads(config_path.read_text()) if config_path.exists() else {}
    env = summary.get("effective_lcm_env", arm.get("env") or {})
    ratio = float(config.get("depth_target_ratio", env.get("LCM_DEPTH_TARGET_RATIO", 0)))
    sidecar = directory / "min-fill.jsonl"
    receipts = map(json.loads, sidecar.read_text().splitlines()) if sidecar.exists() else ()
    by_event = {(record["event"], record["row_index"]): record for record in receipts}

    events = []
    for original in summary.get("events", []):
        receipt = by_event.get((original["event"], original["row_index"]))
        event = {**(receipt or {}), **{key: original.get(key) for key in EVENT_FIELDS}}
        cause = None
        if event["sweep_this_event"] and receipt is None:
            cause = "floor_not_recorded"
        elif ratio and event["depth_target_active"] and not event["depth_target_met"]:
            cause = missed_cause(event)
        events.append({**event, "cause": cause})

    activated = [event for event in events if ratio and event["depth_target_active"]]
    met_any = any(event["depth_target_met"] for event in activated)
    met_all = bool(activated) and all(event["depth_target_met"] for event in activated)
    causes = [event["cause"] for event in events if event["cause"]]
    last_cause = next((event["cause"] for event in reversed(activated)
                       if not event["depth_target_met"] and event["cause"]), causes[-1] if causes else None)
    floors = [event["min_achievable_fill_tokens"] for event in events if "min_achievable_fill_tokens" in event]
    targets = [event["depth_target_tokens"] for event in activated if event.get("depth_target_tokens") is not None]
    first = next((event for event in events if event["event"] == 0), {})
    return {
        "arm": arm["name"], "seed": summary["seed"], "run": summary["run"],
        "ratio": ratio, "context_length": summary["context_length"],
        "target_active": bool(activated), "met_any": met_any, "met_all": met_all,
        "last_unmet_cause": ("n/a" if not ratio else "untested" if not activated else last_cause),
        "floor": {"min": min(floors, default=None), "max": max(floors, default=None),
                  "last": floors[-1] if floors else None},
        "floor_kind": "lower_bound_summary_prefix_excluded",
        "target_tokens": targets[-1] if targets else None,
        "event0": {"row_index": first.get("row_index"), "tokens": first.get("tokens_at_trigger"),
                   "digest": first.get("messages_sha256")},
        "events": events,
        "qualifies": met_all and not causes,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", type=Path, nargs="+")
    args = parser.parse_args(argv)
    report = {"schema": "b1-feasibility-v1", "runs": [read_run(directory) for directory in args.run_dirs]}
    Path("b1-feasibility.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
