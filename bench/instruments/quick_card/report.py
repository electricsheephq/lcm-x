"""Calculate and render the lane 1 cells from the raw observations."""

from collections import Counter
from os.path import relpath


def promotion_shares(prep):
    promoted = prep.get("promoted", 0)
    decided = promoted + prep.get("wasted", 0) + sum(prep.get("rejected", {}).values())
    return {
        label: {"promoted": promoted, "total": total, "share": promoted / total if total else None}
        for label, total in (("decided", decided), ("prepared", prep.get("prepared", 0)))
    }


def compare_store(before, after):
    """Count removals and changed values by stored ID, including timestamp and payload changes."""
    old, new = dict(before), dict(after)
    removed = old.keys() - new.keys()
    shared = old.keys() & new.keys()
    changed = {key for key in shared if old[key] != new[key]}
    return {
        "lost": sum(isinstance(key, int) for key in removed),
        "changed": sum(isinstance(key, int) for key in changed),
        "payloads_lost": sum(isinstance(key, str) for key in removed),
        "payloads_changed": sum(isinstance(key, str) for key in changed),
        "rows_added": sum(isinstance(key, int) for key in new.keys() - old.keys()),
    }


def scored_growth(before_keys, after_keys, new_host_rows):
    """Count newly stored occurrences of a logical row, even when its timestamp differs."""
    added = after_keys.keys() - before_keys.keys()
    existing = set(before_keys.values())
    copies = Counter(after_keys[row_id] for row_id in added)
    return {
        "new_host_rows": new_host_rows,
        "rows_added_minus_new_host_rows": len(added) - new_host_rows,
        "duplicated": sum(count - (key not in existing) for key, count in copies.items()),
    }


def exit_code(card):
    fields = ("lost", "changed", "payloads_lost", "payloads_changed")
    store = card["store"]
    snapshots = [store, *card["scenario"]["restart_events"]]
    return int(
        any(snapshot[key] for snapshot in snapshots for key in fields)
        or bool(store["duplicated"] or store["rows_added_minus_new_host_rows"])
    )


def table(card, out):
    mode = card["mode"]
    first = f"# {mode} quick card"
    if mode == "SMOKE":
        overrides = ", ".join(f"{key}={value}" for key, value in card["smoke_overrides"].items())
        first += f" · waits, calls per pass and target in one pass are smoke figures · {overrides}"
    prep, store = card["preparation"], card["store"]
    passes = card["passes"]
    calls = ", ".join(str(p["summary_calls"]) for p in passes) or "—"
    waits = ", ".join(f'{p["blocked_seconds"]:.3f}' for p in passes) or "—"

    def verdict(value):
        return "—" if value is None else "yes" if value else "no"

    reached = ", ".join(verdict(p["target_reached"]) for p in passes) or "—"
    diagnostics = card["prepared_refusals"]
    starts = card["scenario"]["start_of_scored_turns"]

    def counts(values):
        return ", ".join(f"{name} {n}" for name, n in values.items() if n) or "none"

    reasons = counts(diagnostics["chains_by_reason"])
    tried = counts(diagnostics["tried_verdicts"])
    diff_sides = counts(diagnostics["diff_sides"])
    hidden = ", ".join(str(entry["hidden_in_slice"]) for entry in diagnostics["details"]) or "—"
    target_pass = card["passes_to_reach_target"]
    path_keys = {"database_path", "large_output_externalization_path"}
    overrides = ", ".join(
        f"{key}={relpath(value, out) if key in path_keys else value}"
        for key, value in card["product_overrides"].items()
    )
    shares = []
    for label, figures in card["promotion_shares"].items():
        share = "—" if figures["share"] is None else f'{figures["share"]:.1%}'
        shares.append(f'promoted of {label} {figures["promoted"]}/{figures["total"]} ({share})')
    events = card["scenario"]["restart_events"]
    restart_counts = "; ".join(
        f'{event["phase"]} restart {number} lost {event["lost"]}, changed {event["changed"]}, '
        f'cold-bind copies {event["rows_added"]}'
        for number, event in enumerate(events, 1)
    ) or "none"
    lost = store["lost"] + sum(event["lost"] for event in events)
    changed = store["changed"] + sum(event["changed"] for event in events)
    duplicates = store["duplicated"] + store["cold_bind_copies"]
    payloads_lost = store["payloads_lost"] + sum(event["payloads_lost"] for event in events)
    payloads_changed = store["payloads_changed"] + sum(event["payloads_changed"] for event in events)
    defaults = f"shipped defaults, except {overrides}" if card["config"] == "default" else f"PREP · {overrides}"
    return "\n".join((
        first,
        "",
        "| Cell | Result |",
        "| --- | --- |",
        f'| Session start | {card["scenario"]["shape"]}, target stored {starts["target_store_rows"]}, '
        f'host list {starts["host_list_rows"]}, hidden {starts["hidden_rows"]}, copies {starts["cold_bind_copies"]} |',
        f'| Kept in store | lost {lost}, changed {changed}, duplicated {duplicates} '
        f'(cold-bind copies {store["cold_bind_copies"]}, scored duplicates {store["duplicated"]}); '
        f'payloads lost {payloads_lost}, changed {payloads_changed}; '
        f'scored rows added {store["rows_added"]}, new host rows {store["new_host_rows"]}, '
        f'difference {store["rows_added_minus_new_host_rows"]:+d}; restarts: {restart_counts} |',
        "| Kept in view | not built yet |",
        "| Prompt valid | not built yet |",
        "| Used correctly | empty on a quick run |",
        f"| At shipped defaults | {defaults} |",
        "| Any harness | empty in version 1 |",
        f'| Unnoticed | blocked seconds [{waits}]; summary calls [{calls}]; target per pass [{reached}]; '
        f'target in one pass {verdict(card["target_in_one_pass"])}; '
        f'passes to reach target {target_pass if target_pass is not None else "—"}; '
        f'prep guard full {prep.get("prep_guard_full", 0)}, spend refusals {card["summary_spend_refusals"]}; '
        f'prepared {prep.get("prepared", 0)}, promoted {prep.get("promoted", 0)}, wasted {prep.get("wasted", 0)}; '
        f'{"; ".join(shares)}; rejected leaves {counts(prep.get("rejected", {}))}; rejected chains {reasons}; '
        f'tried {tried}; diff side {diff_sides}; hidden in slice [{hidden}] |',
        "",
    ))
