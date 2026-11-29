"""Check that the S2 driver keeps content-free lineage alongside its receipts."""

import ast
import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest
from test_fixed_load import FakeEngine, replay as replay


def test_driver_records_new_nodes_before_stripping_sources(replay, monkeypatch, tmp_path):
    runner, run = replay
    compress = FakeEngine.compress

    def compress_with_sources(engine, *args, **kwargs):
        view = compress(engine, *args, **kwargs)
        node_id = len(engine.calls)
        with closing(sqlite3.connect(engine.db)) as conn, conn:
            conn.execute("UPDATE summary_nodes SET source_ids = ? WHERE node_id = ?",
                         (json.dumps([100 + node_id]), node_id))
        return view

    monkeypatch.setattr(FakeEngine, "compress", compress_with_sources)
    files, engine = run("full-stream")
    events = json.loads(files["summary.json"])["events"]
    ledger = runner.jlines(engine.db.with_name("lineage.jsonl"))
    assert len(ledger) == len(engine.calls) == sum(len(event["nodes"]) for event in events) > 1
    expected = []
    for event in events:
        for node in event["nodes"]:
            assert "source_ids" not in node
            expected.append(dict(event=event["event"], session_id=engine.sid, node_id=node["node_id"],
                                 depth=0, source_type="messages", source_ids=[100 + node["node_id"]],
                                 token_count=node["token_count"]))
    assert ledger == expected

    monkeypatch.setattr(runner.lineage, "append_nodes", lambda *args: None)
    control_dir = tmp_path / "control"
    control_dir.mkdir()
    monkeypatch.chdir(control_dir)
    control_files, control = run("full-stream")
    assert not control.db.with_name("lineage.jsonl").exists()
    assert control_files == files


def test_pinned_product_headers_match_driver_and_scorer(tmp_path):
    worktree, pin = os.environ.get("S2_PRODUCT_WORKTREE"), os.environ.get("S2_PRODUCT_SHA")
    if not worktree or not pin:
        pytest.skip("set S2_PRODUCT_WORKTREE and S2_PRODUCT_SHA for the pinned product header check")
    head = subprocess.check_output(["git", "-C", worktree, "show", "-s", "--format=%H", "HEAD"], text=True)
    assert head.strip() == pin
    track = Path(__file__).resolve().parents[2]
    driver = ast.parse((track / "s2" / "run_s_lcmx.py").read_text())
    header = next(ast.literal_eval(item.value.args[0]) for item in driver.body
                  if isinstance(item, ast.Assign) and ast.unparse(item.targets[0]) == "SUMMARY_RE")
    home = tmp_path / "home"
    home.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LCM_", "HERMES_"))}
    env.update(HOME=str(home), HERMES_HOME=str(home))
    code = """
import re, runpy, sys
from types import SimpleNamespace

product = runpy.run_path(sys.argv[1])
driver_header = re.compile(sys.argv[2])
scorer_block = runpy.run_path(sys.argv[3])["BLOCK"]
for depth in range(4):
    node = SimpleNamespace(depth=depth, node_id=41, summary="Synthetic summary", expand_hint="fixture")
    block = product["_summary_part_text"](node)
    product_match = product["_LCM_SUMMARY_PART_HEADER_RE"].match(block)
    driver_match = driver_header.match(block)
    assert product_match and driver_match, "product and driver fixture header disagreement"
    assert product_match.group().rstrip("\\n") == driver_match.group(), "fixture header disagreement"
    assert scorer_block.findall(block) == [(str(depth), "41")]
    assert scorer_block.findall("Quoted inline: " + block) == []
"""
    subprocess.run([sys.executable, "-c", code, str(Path(worktree) / "summary_prefix.py"),
                    header, str(track / "decision" / "score_index_top.py")], cwd=home, env=env, check=True)
