"""Calculate and render the lane 1 cells from the raw observations."""

from collections import Counter
from pathlib import Path

from bench.instruments.quick_card import reach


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


STORE_DAMAGE = ("lost", "changed", "payloads_lost", "payloads_changed")


def store_damage_totals(windows):
    """Count row and payload losses and changes across every checkpoint window."""
    return {key: sum(window[key] for window in windows) for key in STORE_DAMAGE}


class StoreWindows:
    """Compare every checkpoint against the immediately preceding store snapshot."""

    def __init__(self, previous=(), windows=None, *, measure=None):
        self.previous = previous
        self.windows = [] if windows is None else windows
        self.measure = measure

    def record(self, name, current, *, view=None, **details):
        window = {"window": name, **compare_store(self.previous, current), **details}
        if self.measure is not None and view is not None:
            window["reach"] = self.measure(view)
        self.windows.append(window)
        self.previous = current
        return window


def summarize_reach(windows):
    return reach.summarize([window["reach"] for window in windows if "reach" in window])


def output_paths(config, out):
    """Make configured filesystem paths relative to the card's output directory."""
    return config | {
        name: Path(config[name]).relative_to(out).as_posix()
        for name in ("database_path", "large_output_externalization_path")
    }


def tree_path(path, commit):
    tree = Path(path)
    return f"{tree.name}@{commit}" if tree.is_absolute() else path


def scored_growth(before_keys, after_keys, new_host_rows, restart_rows=(), known_copies=()):
    """Count newly stored occurrences of a logical row, even when its timestamp differs.

    Rows a restart added during scoring are cold-bind copies, counted elsewhere: the scored total then
    leaves them out too, and the raw total gets its own key. New rows in `known_copies` are duplicates outright."""
    grown = after_keys.keys() - before_keys.keys()
    added = grown - set(restart_rows)
    outright = added & set(known_copies)
    existing = set(before_keys.values())
    copies = Counter(after_keys[row_id] for row_id in added - outright)
    totals = {"rows_added": len(added), "rows_added_including_restart_copies": len(grown)} if grown - added else {}
    return totals | {
        "new_host_rows": new_host_rows,
        "rows_added_minus_new_host_rows": len(added) - new_host_rows,
        "duplicated": len(outright) + sum(count - (key not in existing) for key, count in copies.items()),
    }


def restart_accounting(windows):
    """Every restart window, including restarts after a scored turn (phase `scored`, listed only when present)."""
    events = [window for window in windows if "phase" in window]
    counts = Counter(event["phase"] for event in events)
    by_phase = {phase: counts[phase] for phase in ("build", "score")}
    if counts["scored"]:
        by_phase["scored"] = counts["scored"]
    return {
        "restart_events": events, "cold_restarts": len(events), "restarts_by_phase": by_phase,
        "cold_bind_copies": sum(event["rows_added"] for event in events),
    }


def copy_limit_exceeded(card):
    limit = card["max_copies"]
    return limit is not None and card["store"]["cold_bind_copies"] > limit


def exit_code(card):
    store = card["store"]
    return int(
        any(window[key] for window in card["scenario"]["store_windows"] for key in STORE_DAMAGE)
        or bool(store["duplicated"] or store["rows_added_minus_new_host_rows"])
        or copy_limit_exceeded(card)
    )


def table(card):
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
    overrides = card["product_overrides"]
    if card["config"] == "default-no-prep":
        overrides = overrides | {"LCM_BACKGROUND_LEAF_PREP_ENABLED": "0"}
    overrides = ", ".join(f"{key}={value}" for key, value in overrides.items())
    shares = []
    for label, figures in card["promotion_shares"].items():
        share = "—" if figures["share"] is None else f'{figures["share"]:.1%}'
        shares.append(f'promoted of {label} {figures["promoted"]}/{figures["total"]} ({share})')
    windows = card["scenario"]["store_windows"]
    window_counts = "; ".join(
        f'{window["window"]} lost {window["lost"]}, changed {window["changed"]}'
        + (f', payloads lost {window["payloads_lost"]}, changed {window["payloads_changed"]}'
           if window["payloads_lost"] or window["payloads_changed"] else "")
        + (f', cold-bind copies {window["rows_added"]}' if "phase" in window else "")
        for window in windows
    )
    totals = store_damage_totals(windows)
    duplicates = store["duplicated"] + store["cold_bind_copies"]
    restarts = card["scenario"]["restarts_by_phase"]
    copy_limit = card["max_copies"]
    limit_status = "no copy limit" if copy_limit is None else (
        f"copy limit {copy_limit} exceeded (FAIL)" if copy_limit_exceeded(card) else f"copy limit {copy_limit} met"
    )
    defaults = f"PREP · {overrides}" if card["config"] == "prep" else f"shipped defaults, except {overrides}"
    clearing_line = f'Restart clearing · {card["restart_clearing"]}'
    limits = card.get("restart_clearing_limits")
    if limits is not None:
        clearing_line += f' (min_chars={limits["min_chars"]}, keep_recent_tools={limits["keep_recent_tools"]})'
    rendered = "\n".join((
        first,
        "",
        clearing_line,
        "",
        "| Cell | Result |",
        "| --- | --- |",
        f'| Session start | {card["scenario"]["shape"]}, target stored {starts["target_store_rows"]}, '
        f'host list {starts["host_list_rows"]}, hidden {starts["hidden_rows"]}, copies {starts["cold_bind_copies"]} |',
        f'| Kept in store | lost {totals["lost"]}, changed {totals["changed"]}, duplicated {duplicates} '
        f'(cold-bind copies {store["cold_bind_copies"]}, scored duplicates {store["duplicated"]}); '
        f'payloads lost {totals["payloads_lost"]}, changed {totals["payloads_changed"]}; '
        f'scored rows added {store["rows_added"]}, new host rows {store["new_host_rows"]}, '
        f'difference {store["rows_added_minus_new_host_rows"]:+d}; {limit_status}; '
        f'restarts {sum(restarts.values())} (build {restarts["build"]}, score start {restarts["score"]}'
        + (f', after scored turns {restarts["scored"]}' if "scored" in restarts else "") + '); '
        f'windows: {window_counts} |',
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
    if (summary := card.get("reach_summary")) and "void_windows" in summary:
        rendered += (f'\nKept in reach · VOID: {summary["composite_rows"]} composite summary rows in '
                     f'{summary["void_windows"]} windows; no figure is reported\n')
    elif summary:
        seeded = " (seeded windows not measured)" if card["scenario"]["shape"] == "kit" else ""
        rendered += (
            f'\nKept in reach · out of reach at end {summary["end"]} ({summary["end_basis"]}), '
            f'max {summary["max"]} ({summary["max_basis"]}){seeded}\n')
    shadow = card.get("p2_shadow")
    if shadow is not None:
        rendered += p2_table(shadow)
    if overlay := card.get("p2_overlay"):
        rendered += p2_table(overlay, title="P2 overlay")
        heads = ", ".join(f"{rule} {count}" for rule, count in overlay["head_rules"].items())
        rendered += f'\nHeads across {overlay["views"]} views: {heads}. Runs found: {overlay["runs_found"]}.\n'
    return rendered


def p2_table(shadow, title="P2 shadow"):
    units = "Rows or errors" if title == "P2 shadow" else "Count"
    lines = ["", f"## {title}", "", f"| Bucket | {units} |", "| --- | ---: |"]
    lines.extend(f"| `{bucket}` | {count} |" for bucket, count in shadow["totals"].items())
    neutral = "unavailable" if shadow["neutral"] is None else "yes" if shadow["neutral"] else "no"
    lines.extend(("", f"Neutral against the no-P2 run: {neutral}."))
    if error := shadow.get("baseline_error"):
        lines.append(f'Baseline error ({error["type"]}): {error["message"]}')
    if difference := shadow.get("first_difference"):
        lines.append(f'First difference: {difference["phase"]} turn {difference["turn"]}.')
    copied = ", ".join(
        f'{turn["phase"]} turn {turn["turn"]} ({turn["p2_known_engine_stored"]})'
        for turn in shadow["turns"] if turn["p2_known_engine_stored"]
    )
    if copied:
        lines.extend(("", f"P2 known, engine stored: {copied}."))
    return "\n".join([*lines, ""])
