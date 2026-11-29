"""Content-free receipts for the pre-pass Track S prompt floor.

The recorded floor is a LOWER BOUND on the minimum achievable fill: system + fixed load + protected fresh tail +
recall reserve, with the summary prefix left out (SPEC-b1-floor, as the review tools' engine-run floor defines it).
A target below it is proved unreachable. A target at or above it is not proved reachable: a summary frontier that the
engine cannot condense (no two frontier nodes at one depth) still renders. The post-pass frontier facts recorded
beside each receipt are descriptive only.
"""
from collections import Counter
from contextlib import closing
import hashlib
import json
import sqlite3
import sys

FLOOR_KIND = "lower_bound_summary_prefix_excluded"
G1_FIELDS = ("sweep_this_event", "depth_target_active", "depth_target_met", "stop_reason",
             "whole_prompt_tokens_after")


def min_fill(sysmsg, view, config, fixed_load, m, boundary=None):
    from hermes_lcm.fresh_tail import resolve_fresh_tail_boundary

    # Older product pins defined the same pattern on the engine.
    prefix = sys.modules.get("hermes_lcm.summary_prefix") or m.engine.LCMEngine
    header = prefix._LCM_SUMMARY_PART_HEADER_RE
    raw_start = 0
    for index, message in enumerate(view):
        content = message.get("content")
        first = content[0] if isinstance(content, list) and content else content
        if isinstance(first, dict) and first.get("type") == "text":
            content = first.get("text")
        leading = content.lstrip() if isinstance(content, str) else ""
        found = header.match(leading) if message.get("role") in ("user", "assistant") else None
        if found and "[Expand for details:" in leading[found.end():]:
            raw_start = index + 1
    raw = view[raw_start:]
    tail = boundary(raw) if boundary else resolve_fresh_tail_boundary(
        raw, fresh_tail_count=config.fresh_tail_count, fresh_tail_max_tokens=config.fresh_tail_max_tokens,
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
        "floor_kind": FLOOR_KIND,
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
    parts = min_fill(run.sysmsg, view, run.engine._config, run.args.fixed_load_tokens, run.m,
                     boundary=getattr(run.engine, "_fresh_tail_boundary", None))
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
        "post_pass": post_pass(run.engine, sweep),
    }
    with (run.dir / "min-fill.jsonl").open("a") as sidecar:
        sidecar.write(json.dumps(record) + "\n")


def post_pass(engine, sweep):
    """Descriptive facts after the pass: the summary prefix left and whether any frontier depth can still condense."""
    nodes = getattr(engine, "_summary_frontier_nodes", None)
    depths = Counter(node.depth for node in nodes()) if callable(nodes) else None
    return {
        "summary_prefix_tokens_after": sweep.get("summary_prefix_tokens_after"),
        "frontier_nodes_by_depth": None if depths is None else {str(d): n for d, n in sorted(depths.items())},
        "frontier_condensable": None if depths is None else any(n >= 2 for n in depths.values()),
    }
