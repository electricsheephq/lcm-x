"""Measure quick-card reach and pair prepared-leaf refusal logs."""

import json
import re
import sqlite3
from collections import Counter
from contextlib import closing
from types import SimpleNamespace

from bench.instruments.gate_kit.live_rows.rt import ro_uri
from bench.instruments.gate_kit.live_rows.run import key

DETAIL = "LCM prepared leaf refusal detail: "
REJECTION = "LCM prepared leaf promotion rejected: "
SUMMARY_TITLE = re.compile(r"\[(?:Recent|Session Arc|Durable|Depth-\d+) Summary\b")


def pair_chains(lines):
    chains, signatures = [], []
    unpaired_details = 0
    for line in lines:
        if not line.startswith((DETAIL, REJECTION)):
            continue
        fields = dict(field.split("=", 1) for field in line.partition(": ")[2].split() if "=" in field)
        if line.startswith(DETAIL):
            if not chains or (details := chains[-1]["details"]):
                unpaired_details += 1
                continue
            details.append({name: fields.get(name) for name in ("tried", "consumed", "slice", "diff_side")})
            if (chains[-1]["reason"] == "host_unit_split" and fields.get("consumed") == "none"
                    and any(entry.partition(":")[2] == "tool_group"
                            for entry in fields.get("tried", "").split(","))):
                signatures.append(chains[-1]["leaves"])
            continue
        reason, leaves = fields.get("reason", "unknown"), fields.get("leaves", "")
        count = int(leaves) if leaves.isascii() and leaves.isdecimal() else 0
        chains.append({"reason": reason, "leaves": count, "details": []})
    return {"chains": chains, "signature_chains": len(signatures), "signature_leaves": sum(signatures),
            "unpaired_details": unpaired_details}


def _reach_key(role, content, call_id, tool_calls):
    base = key(role, content, call_id)
    if role != "assistant":
        return base
    if isinstance(tool_calls, str) and tool_calls:
        tool_calls = json.loads(tool_calls)
    calls = tuple((call.get("id"), (call.get("function") or {}).get("name")) for call in tool_calls or ())
    return base, calls


def measure(db_path, conversation_id, host_rows, verify, *, load_coverage=None):
    """Count stored rows out of reach. ``verify`` is the product's ``verify_summary_prefix``: only a row it accepts
    to the last character is a summary row. Any other row that carries a summary title withholds the figure."""
    active, raw, in_reach, outside = set(), Counter(), Counter(), []
    composite_rows = 0
    with closing(sqlite3.connect(ro_uri(db_path), uri=True)) as conn:
        def get_node(node_id):  # by column name: the physical order differs between stores
            cursor = conn.execute("SELECT * FROM summary_nodes WHERE node_id = ?", (node_id,))
            if (values := cursor.fetchone()) is None:
                return None
            node = dict(zip((column[0] for column in cursor.description), values))
            return SimpleNamespace(**node | {"expand_hint": node["expand_hint"] or ""})

        for row in host_rows:
            content = row.get("content")
            getter = get_node
            if isinstance(content, str) and load_coverage is not None and "\nCovers: " in content:
                def getter(node_id):
                    return load_coverage(conn, get_node(node_id))
            end, node_ids = verify(content, getter, lambda _session_id: True) if isinstance(content, str) else (None, [])
            if node_ids and end == len(content):
                active.update(node_ids)
                continue
            items = content if isinstance(content, list) else [content]
            texts = (item.get("text") if isinstance(item, dict) else item for item in items)
            if any(isinstance(text, str) and SUMMARY_TITLE.search(text) for text in texts):
                composite_rows += 1
                continue
            raw[_reach_key(row.get("role"), content, row.get("tool_call_id"), row.get("tool_calls"))] += 1
        if composite_rows:
            return {"composite_rows": composite_rows}

        basis = "summary headers" if active else "no summary rows"
        covered, visited = set(), set()
        while active:
            node_id = active.pop()
            visited.add(node_id)
            node = conn.execute("SELECT source_type, source_ids FROM summary_nodes WHERE node_id = ?", (node_id,)).fetchone()
            if node and node[0] == "nodes":
                active.update(set(json.loads(node[1])) - visited)
            elif node and node[0] == "messages":
                covered.update(json.loads(node[1]))
        rows = conn.execute(
            "SELECT store_id, role, content, tool_call_id, tool_calls FROM messages "
            "WHERE conversation_id = ? ORDER BY store_id", (conversation_id,),
        )
        for sid, role, content, call_id, tool_calls in rows:
            row_key = _reach_key(role, content, call_id, tool_calls)
            if sid in covered:
                in_reach[row_key] += 1
            elif raw[row_key]:
                raw[row_key] -= 1
                in_reach[row_key] += 1
            else:
                outside.append((sid, role, row_key))
    twins = sum(in_reach[k] > 0 for _, _, k in outside)
    return {"out_of_reach": len(outside), "by_role": dict(Counter(role for _, role, _ in outside)),
            "ids": [sid for sid, _, _ in outside[:10]], "twins": twins, "basis": basis}


def summarize(measured):
    if not measured:
        return {}
    if void := [window["composite_rows"] for window in measured if "composite_rows" in window]:
        return {"void_windows": len(void), "composite_rows": sum(void)}
    end, peak = measured[-1], max(measured, key=lambda window: window["out_of_reach"])
    return {"end": end["out_of_reach"], "end_basis": end["basis"],
            "max": peak["out_of_reach"], "max_basis": peak["basis"]}
