#!/usr/bin/env python3
"""Score the B5 index top offline using a replay's post-pass views and lineage.

Use transcript.jsonl beside summary.json in a snapshot, or the driver's
TRACK_S_MATERIAL seed directory. The recorded stop row limits the fed prefix.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
from contextlib import closing
from itertools import islice
from pathlib import Path

CLAUSE = "In B5 the top of the index is present after 100% of passes."
BLOCK = re.compile(
    r"^\[(?:Recent|Session Arc|Durable|Depth-\d+) Summary \(d(\d+), node (\d+)\)\]\n"
    r".*?\n\[Expand for details:[^\n]*\]$",
    re.MULTILINE | re.DOTALL,
)


def json_lines(path):
    with path.open(encoding="utf-8") as stream:
        yield from (json.loads(line) for line in stream if line.strip())


def target_store_ids(run_dir, summary, count):
    transcript = run_dir / "transcript.jsonl"
    if not transcript.is_file() and (material := os.environ.get("TRACK_S_MATERIAL")):
        transcript = Path(material) / summary["seed"] / transcript.name
    try:
        fed = list(islice(json_lines(transcript), summary["stop_row_index"] + 1))
        roles = [row["role"] for row in fed if row["role"] != "system"]
        uri = (run_dir / "lcm.db").resolve().as_uri()
        with closing(sqlite3.connect(uri + "?mode=ro", uri=True)) as conn:
            stored = conn.execute("SELECT store_id, role, session_id FROM messages ORDER BY store_id").fetchall()
    except (OSError, sqlite3.Error):
        return None
    if len(fed) != summary["stop_row_index"] + 1 or roles != [role for _, role, _ in stored]:
        return None

    # G13 keeps summary.session_id equal to run.sids[0] across all boundaries.
    first_session = summary["session_id"]
    first_session_ids = (store_id for store_id, _, sid in stored if sid == first_session)
    return set(islice(first_session_ids, count))


def covered_rows(node_id, ledger, event, target):
    covered, seen, pending = set(), set(), [node_id]
    while pending:
        node_id = pending.pop()
        node = ledger.get(node_id)
        if node_id in seen or node is None or node["event"] > event:
            continue
        seen.add(node_id)
        if node["source_type"] == "messages":
            covered.update(target.intersection(node["source_ids"]))
        elif node["source_type"] == "nodes":
            pending.extend(node["source_ids"])
    return covered


def block_headers(view):
    yield from BLOCK.findall(view)
    # Run.event JSON-encodes list content when a summary shares a multipart message.
    for line in view.splitlines():
        if not line.startswith("[{"):
            continue
        try:
            parts = json.loads(line)
        except json.JSONDecodeError:
            continue
        for part in parts:
            if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                yield from BLOCK.findall(part["text"])


def score_event(view, ledger, event, target, count, window):
    union, covering = set(), None
    for depth, node_id in block_headers(view):
        node_id = int(node_id)
        node = ledger.get(node_id)
        if node is None or node["depth"] != int(depth):
            continue
        covered = covered_rows(node_id, ledger, event, target)
        union.update(covered)
        if covering is None and len(covered) == count:
            covering = node
    tokens = covering["token_count"] if covering else None
    return dict(present=covering is not None, union_covered=len(union) == count,
                node_id=covering["node_id"] if covering else None,
                depth=covering["depth"] if covering else None, token_count=tokens,
                token_fraction_of_window=tokens / window if tokens is not None else None)


def score(run_dir, rules):
    pass_set, count = rules["pass_set"], rules["target_rows"]
    if pass_set not in ("all-events", "compactions") or rules["coverage"] != "single-block":
        raise ValueError("expected all-events or compactions and single-block coverage")
    if type(count) is not int or count <= 0:
        raise ValueError("target_rows must be a positive integer")
    summary = json.loads((run_dir / "summary.json").read_text())
    rows = [
        dict(event=e["event"], in_pass_set=pass_set == "all-events" or e.get("is_compaction") is True, present=None)
        for e in summary["events"]
    ]
    selected = [row for row in rows if row["in_pass_set"]]
    result = dict(clause=CLAUSE, rules=rules, k=None, n=len(selected), events=rows, verdict="INCONCLUSIVE")
    ledger_file = run_dir / "lineage.jsonl"
    if not selected:
        return dict(result, k=0, reason="zero passes")
    if not ledger_file.is_file():
        return dict(result, reason="lineage ledger missing")
    target = target_store_ids(run_dir, summary, count)
    if target is None:
        return dict(result, reason="row map unmatched")
    if len(target) < count:
        return dict(result, reason="first session shorter than target_rows")

    ledger = {node["node_id"]: node for node in json_lines(ledger_file)}
    window = summary["context_length"]
    result.update(target_store_ids=sorted(target), context_length=window)
    for row in rows:
        event = row["event"]
        path = run_dir / "continuity" / f"event-{event}.json"
        if path.is_file():
            view = json.loads(path.read_text())["text"]
            row.update(score_event(view, ledger, event, target, count, window))
        else:
            row["reason"] = "post-pass view missing"
    observations = [row["present"] for row in selected]
    result["k"] = observations.count(True)
    if False in observations:
        result["verdict"] = "FAIL"
    elif None in observations:
        result["reason"] = "post-pass view missing"
    else:
        result["verdict"] = "PASS"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--rules", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = score(args.run_dir, json.loads(args.rules.read_text()))
    except (KeyError, ValueError) as exc:
        parser.error(str(exc))
    (args.run_dir / "index-top.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
