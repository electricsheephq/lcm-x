"""Content-free receipts for the pre-pass Track S prompt floor.

The recorded floor is a LOWER BOUND on the minimum achievable fill: system + fixed load + protected fresh tail +
recall reserve, with the summary prefix left out (SPEC-b1-floor, as the review tools' engine-run floor defines it).
A target below the floor is proved unreachable when the proof is available. If compression can shrink the measured
tail, the receipt keeps the measurement and withholds the comparison. A target at or above the floor may still be
unreachable because a retained summary frontier still renders. The post-pass frontier facts are descriptive only.
"""
from collections import Counter
from contextlib import closing
import hashlib
import json
import re
import sqlite3
import sys

FLOOR_KIND = "lower_bound_summary_prefix_excluded"
G1_FIELDS = ("sweep_this_event", "depth_target_active", "depth_target_met", "stop_reason",
             "whole_prompt_tokens_after")
# The placeholder head may hold a quoted preview or read hint (which can contain "]"), plain or JSON-escaped (\"...\"),
# but never crosses an unquoted "]", so ordinary text that only imitates a placeholder is not rewritten. The ref is
# externalize.py's minted filename shape (_GENERATED_PAYLOAD_REF_RE: a stub, the 12-hex content digest, the time-ns
# suffix) restricted to the characters the product's own ref reader accepts (extract_externalized_refs: no ";", "]",
# "/" or "\"), except that a tool-call stub may keep single interior spaces (externalize.py keeps them in the stub).
_REF_CHAR = r"[^;\]\s/\\]"
_REF_CHARS = rf"(?:{_REF_CHAR}+(?: {_REF_CHAR}+)*)"
_EXTERNALIZED_REF = re.compile(
    r"(\[(?:Externalized|GC'd externalized) (?:tool output|payload|LCM ingest payload):"
    r"(?:\\\"(?:[^\"\\\n]|\\[^\"])*\\\"|\"(?:[^\"\\\n]|\\.)*\"|\\[^\"\]]|[^\]\n\"\\])*?;\s*ref=)"
    rf"(\d{{8}}_\d{{6}}_({_REF_CHARS}_[0-9a-f]{{12}})_[0-9a-f]+\.json)\]"
)


def _without_ref_times(match):
    head, ref, stable = match.groups()
    stable += ".json"
    # Current placeholders repeat the ref in a read hint, whose quotes may be escaped once or twice (list content and
    # tool-call arguments are stored as JSON text). The exact minted name is rewritten wherever it appears in the head.
    return f"{head.replace(ref, stable)}{stable}]"


def _content_text(row):
    """A tool row's content as the engine counts it: the string, or the serialized parts (never raises)."""
    content = row.get("content")
    if isinstance(content, str):
        return content
    try:
        return json.dumps(content, ensure_ascii=False, sort_keys=True, default=str)
    except (TypeError, ValueError, RecursionError):
        return None  # Not measurable here: the caller withholds the proof.


def _tail_carries_summary(row, header):
    content = row.get("content")
    if isinstance(content, list):
        content = "\n".join(part["text"] for part in content if isinstance(part, dict)
                            and part.get("type") == "text" and isinstance(part.get("text"), str))
    return isinstance(content, str) and header.search(content.lstrip(), 1) is not None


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
    protected = raw[len(raw) - tail.count:]
    proof_withheld = []
    if any(row.get("role") in ("user", "assistant") and _tail_carries_summary(row, header) for row in protected):
        proof_withheld.append("tail_row_carries_summary")
    # The engine stubs a textual tool result at first sight when its CONTENT tokens exceed the threshold and both
    # replay stubbing and externalization are on (engine.py, the active-replay stub check).
    if (getattr(config, "large_output_active_replay_stubbing_enabled", False)
            and getattr(config, "large_output_externalization_enabled", False)):
        threshold = max(1, getattr(config, "large_output_active_replay_stub_threshold_tokens", 10_000) or 0)
        def may_stub(row):
            text = _content_text(row)
            return text is None or m.tokens.count_tokens(text) > threshold

        if any(row.get("role") == "tool" and may_stub(row) for row in protected):
            proof_withheld.append("tail_tool_result_may_stub")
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
        "proof_withheld": proof_withheld,
    }


def messages_sha256(db, session_id):
    """Hash the ordered row values whose equality is required across arms."""
    return _message_digests(db, session_id)["messages_sha256"]


def _message_digests(db, session_id):
    """Hash normalized and raw rows from the same ordered store read."""
    digest, raw_digest = hashlib.sha256(), hashlib.sha256()
    with closing(sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)) as conn:
        for role, content, *tool_fields in conn.execute(
            "SELECT role, content, tool_call_id, tool_calls, tool_name "
            "FROM messages WHERE session_id = ? ORDER BY store_id", (session_id,),
        ):
            raw = (json.dumps((role, content, *tool_fields), separators=(",", ":")) + "\n").encode()
            raw_digest.update(raw)
            # `content` and `tool_calls` are normalized: ingest protection also externalizes payloads inside tool-call
            # arguments. `tool_call_id` and `tool_name` identify the call and are hashed as stored.
            tool_call_id, tool_calls, tool_name = tool_fields
            fields = [_EXTERNALIZED_REF.sub(_without_ref_times, value) if isinstance(value, str) else value
                      for value in (content, tool_calls)]
            if fields != [content, tool_calls]:
                raw = (json.dumps((role, fields[0], tool_call_id, fields[1], tool_name), separators=(",", ":"))
                       + "\n").encode()
            digest.update(raw)
    return {"messages_sha256": digest.hexdigest(), "messages_sha256_raw": raw_digest.hexdigest()}


def before_event(run, view):
    if sys.modules.get("hermes_lcm") is None:
        return None
    parts = min_fill(run.sysmsg, view, run.engine._config, run.args.fixed_load_tokens, run.m,
                     boundary=getattr(run.engine, "_fresh_tail_boundary", None))
    if not run.events:
        parts.update(_message_digests(run.db, run.sid))
    return parts


def append_event(run, event, parts, *, pressure_yield=False):
    if parts is None:
        return
    sweep = getattr(run.engine, "_last_threshold_full_sweep", None)
    if not event["sweep_this_event"] or not isinstance(sweep, dict):
        sweep = {}
    target = sweep.get("depth_target_tokens")
    calls = event["summariser_calls"]
    reasons = parts["proof_withheld"] + (["pressure_yield_armed"] if pressure_yield else [])
    record = {
        **{key: event[key] for key in ("event", "row_index", "tokens_at_trigger", *G1_FIELDS)},
        "depth_target_tokens": target,
        "engine_fixed_load_tokens": sweep.get("fixed_load_tokens"),
        **parts,
        "proof_withheld": sorted(reasons),
        "target_at_or_above_min_fill": (
            None if target is None or reasons else target >= parts["min_achievable_fill_tokens"]
        ),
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
