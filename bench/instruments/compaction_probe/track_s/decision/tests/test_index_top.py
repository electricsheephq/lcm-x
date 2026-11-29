"""Hand-built lineage, post-pass views and message stores for the B5 clause."""

import json
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest

DECISION = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DECISION))
from score_index_top import score  # noqa: E402

RULES = dict(pass_set="compactions", target_rows=20, coverage="single-block")


def node(node_id, source_ids, depth=0, event=0, sid="first"):
    return dict(event=event, session_id=sid, node_id=node_id, depth=depth, source_ids=list(source_ids),
                source_type="nodes" if depth else "messages", token_count=100 + node_id)


def block(depth, node_id):
    label = ("Recent", "Session Arc", "Durable")[depth]
    return f"[{label} Summary (d{depth}, node {node_id})]\nSynthetic summary\n[Expand for details: fixture]"


def write_json(path, record):
    path.write_text(json.dumps(record))


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.fixture
def make_run(tmp_path):
    def make(name, nodes, views, *, compactions=None, mismatch=None, boundaries=False,
             retained=None, material=None):
        run = tmp_path / name
        (run / "continuity").mkdir(parents=True)
        n_rows = 48 if boundaries else 24
        roles = ["user", "assistant"] * (n_rows // 2)
        stored_roles = roles.copy()
        if mismatch == "role":
            stored_roles.reverse()
        elif mismatch == "count":
            stored_roles.pop()
        with closing(sqlite3.connect(run / "lcm.db")) as conn, conn:
            conn.execute("CREATE TABLE messages (store_id INTEGER PRIMARY KEY, role, session_id)")
            conn.executemany("INSERT INTO messages VALUES (?, ?, ?)",
                             [(i, role, "first" if i <= 24 else "second")
                              for i, role in enumerate(stored_roles, 1)])
            conn.execute("CREATE TABLE summary_nodes (node_id INTEGER PRIMARY KEY, source_ids)")
            conn.executemany("INSERT INTO summary_nodes VALUES (?, ?)",
                             [(n["node_id"], json.dumps(n["source_ids"])) for n in retained or []])
        events = [dict(event=i, is_compaction=i in compactions if compactions is not None else True)
                  for i in range(len(views))]
        summary = dict(session_id="first", seed="seed-1", context_length=1000, stop_row_index=n_rows, events=events)
        if boundaries:
            summary["session_boundaries"] = [dict(row_index=25, old_sid="first", new_sid="second")]
        write_json(run / "summary.json", summary)
        transcript_dir = run if material is None else material / summary["seed"]
        transcript_dir.mkdir(parents=True, exist_ok=True)
        # Include the system slot and an unfed suffix to exercise the exact row map.
        write_jsonl(transcript_dir / "transcript.jsonl",
                    [dict(role=role) for role in ["system", *roles, "user"]])
        if nodes is not None:
            write_jsonl(run / "lineage.jsonl", nodes)
        for i, text in enumerate(views):
            write_json(run / "continuity" / f"event-{i}.json", dict(event=i, text="System slot\n" + text))
        return run

    return make


LEAVES = [node(4, range(1, 13)), node(5, range(13, 25))]
TOP = node(6, [4, 5], depth=1)


@pytest.mark.parametrize("multipart", [False, True])
def test_cli_depth_one_top_and_view_without_session_one(make_run, multipart):
    text = block(1, 6)
    if multipart:
        text = json.dumps([dict(type="text", text=text), dict(type="text", text="Synthetic raw message")])
    run = make_run("positive", [*LEAVES, TOP], [text])
    rules = run / "rules.json"
    write_json(rules, RULES)
    original_db = (run / "lcm.db").read_bytes()
    command = [sys.executable, str(DECISION / "score_index_top.py"), str(run)]
    assert subprocess.run(command, capture_output=True).returncode == 2
    subprocess.run([*command, "--rules", str(rules)], check=True)
    assert (run / "lcm.db").read_bytes() == original_db
    result = json.loads((run / "index-top.json").read_text())
    assert (result["verdict"], result["k"], result["n"]) == ("PASS", 1, 1)
    assert result["clause"] == "In B5 the top of the index is present after 100% of passes."
    assert result["target_store_ids"] == list(range(1, 21))
    assert result["events"][0] == dict(event=0, in_pass_set=True, present=True, union_covered=True,
                                      node_id=6, depth=1, token_count=106, token_fraction_of_window=0.106)
    control = make_run("no-session-one-view", [*LEAVES, TOP], ["Synthetic raw message"])
    assert score(control, RULES)["verdict"] == "FAIL"


def test_union_of_two_blocks_cannot_pass(make_run):
    nodes = [node(4, range(1, 20)), node(5, [20])]
    run = make_run("split", nodes, [block(0, 4) + "\n\n---\n\n" + block(0, 5)])
    result = score(run, RULES)
    assert result["verdict"] == "FAIL"
    assert result["events"][0]["present"] is False
    assert result["events"][0]["union_covered"] is True


def test_pruned_children_resolve_from_ledger(make_run):
    retained = node(7, [6], depth=2, event=1, sid="second")
    views = [block(1, 6), block(2, 7)]
    run = make_run("pruned", [*LEAVES, TOP, retained], views, retained=[retained])
    assert score(run, RULES)["verdict"] == "PASS"
    with closing(sqlite3.connect(run / "lcm.db")) as conn:
        final = [node(i, json.loads(ids), depth=2, event=1, sid="second")
                 for i, ids in conn.execute("SELECT node_id, source_ids FROM summary_nodes")]
    control = make_run("store-only", final, views, compactions={1})
    assert score(control, RULES)["events"][1]["present"] is False


def test_event_cutoff_and_pass_selection(make_run):
    late = dict(TOP, event=1)
    run = make_run("event-cutoff", [*LEAVES, late], [block(1, 6)] * 2, compactions={1})
    result = score(run, RULES)
    assert (result["verdict"], result["k"], result["n"]) == ("PASS", 1, 1)
    assert [row["present"] for row in result["events"]] == [False, True]
    result = score(run, dict(RULES, pass_set="all-events"))
    assert (result["verdict"], result["k"], result["n"]) == ("FAIL", 1, 2)


@pytest.mark.parametrize("mismatch", ["count", "role"])
def test_unmatched_row_map_is_inconclusive(make_run, mismatch):
    run = make_run(mismatch, [*LEAVES, TOP], [block(1, 6)], mismatch=mismatch)
    result = score(run, RULES)
    assert (result["verdict"], result["reason"]) == ("INCONCLUSIVE", "row map unmatched")


def test_zero_passes_and_missing_ledger_are_inconclusive(make_run):
    run = make_run("no-passes", [*LEAVES, TOP], [block(1, 6)], compactions=set())
    result = score(run, RULES)
    assert (result["verdict"], result["reason"], result["k"], result["n"]) == (
        "INCONCLUSIVE", "zero passes", 0, 0)
    control = make_run("no-ledger", None, [block(1, 6)])
    result = score(control, RULES)
    assert (result["verdict"], result["reason"]) == ("INCONCLUSIVE", "lineage ledger missing")


def test_first_session_target_survives_session_boundaries(make_run, tmp_path, monkeypatch):
    later_rows = node(8, range(25, 49), sid="second")
    retained = dict(TOP, session_id="second")
    material = tmp_path / "material"
    monkeypatch.setenv("TRACK_S_MATERIAL", str(material))
    run = make_run("multi-session", [*LEAVES, retained, later_rows], [block(1, 6), block(0, 8)],
                   boundaries=True, material=material)
    result = score(run, RULES)
    assert result["target_store_ids"] == list(range(1, 21))
    assert [row["present"] for row in result["events"]] == [True, False]
    assert result["verdict"] == "FAIL"


def test_short_first_session_is_inconclusive(make_run):
    run = make_run("short", [*LEAVES, TOP], [block(1, 6)])
    assert score(run, dict(RULES, target_rows=24))["verdict"] == "PASS"
    result = score(run, dict(RULES, target_rows=25))
    assert (result["verdict"], result.get("reason")) == ("INCONCLUSIVE", "first session shorter than target_rows")
