"""Content-free receipts for the pre-pass Track S prompt floor."""
from contextlib import closing
import hashlib
import json
import sqlite3
import sys

G1_FIELDS = ("sweep_this_event", "depth_target_active", "depth_target_met", "stop_reason",
             "whole_prompt_tokens_after")


def min_fill(sysmsg, view, config, fixed_load, m):
    from hermes_lcm.fresh_tail import resolve_fresh_tail_boundary

    # Older product pins defined the same pattern on the engine.
    prefix = sys.modules.get("hermes_lcm.summary_prefix") or m.engine.LCMEngine
    header = prefix._LCM_SUMMARY_PART_HEADER_RE
    raw_start = 0
    for index, message in enumerate(view):
        content = message.get("content")
        if isinstance(content, str) and header.search(content):
            raw_start = index + 1
    tail = resolve_fresh_tail_boundary(
        view[raw_start:], fresh_tail_count=config.fresh_tail_count,
        fresh_tail_max_tokens=config.fresh_tail_max_tokens,
    )
    system = m.tokens.count_message_tokens(sysmsg)
    reserve = config.proactive_recall_budget_tokens if config.proactive_recall_enabled else 0
    return {
        "system_tokens": system,
        "fixed_load_tokens": fixed_load,
        "protected_tail_tokens": tail.tokens,
        "protected_tail_messages": tail.count,
        "recall_reserve_tokens": reserve,
        "min_achievable_fill_tokens": system + fixed_load + tail.tokens + reserve,
    }


def messages_sha256(db, session_id):
    """Hash the ordered row values whose equality is required across arms."""
    digest = hashlib.sha256()
    with closing(sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)) as conn:
        for row in conn.execute(
            "SELECT role, content, tool_call_id, tool_calls, tool_name "
            "FROM messages WHERE session_id = ? ORDER BY store_id", (session_id,),
        ):
            digest.update((json.dumps(row, separators=(",", ":")) + "\n").encode())
    return digest.hexdigest()


def before_event(run, view):
    if sys.modules.get("hermes_lcm") is None:
        return None
    parts = min_fill(run.sysmsg, view, run.engine._config, run.args.fixed_load_tokens, run.m)
    if not run.events:
        parts["messages_sha256"] = messages_sha256(run.db, run.sid)
    return parts


def append_event(run, event, parts):
    if parts is None:
        return
    sweep = getattr(run.engine, "_last_threshold_full_sweep", None)
    if not event["sweep_this_event"] or not isinstance(sweep, dict):
        sweep = {}
    target = sweep.get("depth_target_tokens")
    calls = event["summariser_calls"]
    record = {
        **{key: event[key] for key in ("event", "row_index", "tokens_at_trigger", *G1_FIELDS)},
        "depth_target_tokens": target,
        "engine_fixed_load_tokens": sweep.get("fixed_load_tokens"),
        **parts,
        "target_at_or_above_min_fill": None if target is None else target >= parts["min_achievable_fill_tokens"],
        "summariser_calls": {"total": len(calls), "errored": sum(bool(c.get("error") or c.get("exception")) for c in calls)},
    }
    with (run.dir / "min-fill.jsonl").open("a") as sidecar:
        sidecar.write(json.dumps(record) + "\n")
