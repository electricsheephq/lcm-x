import os
import re
import sqlite3
from contextlib import closing

from bench.instruments.quick_card import reach, run


def test_reach(tmp_path):
    db = tmp_path / "store.db"
    with closing(sqlite3.connect(db)) as conn:
        conn.executescript("""
            CREATE TABLE messages (store_id, conversation_id, session_id, role, content, tool_call_id);
            CREATE TABLE summary_nodes (node_id, session_id, source_type, source_ids);
            INSERT INTO messages VALUES (120,'target','s','user','raw',NULL), (300,'target','s','assistant','same',NULL),
                (350,'target','s','assistant','same',NULL), (401,'target','s','user','second part',NULL),
                (500,'other','t','user','unrelated',NULL);
            INSERT INTO summary_nodes VALUES (1,'s','messages','[300]'), (2,'s','messages','[120]'),
                (3,'s','nodes','[1]'), (4,'s','messages','[401]');
        """)
    header_re = re.compile(r"\[(?:Recent|Session Arc) Summary \(d(\d+), node (\d+)\)\]\n")
    summary = {"role": "assistant", "content": "[Session Arc Summary (d1, node 3)]\nfirst\n\n---\n\n"
               "[Recent Summary (d0, node 4)]\nsecond"}
    raw = {"role": "user", "content": "raw"}
    assert reach.measure(db, "target", [summary, raw], header_re) == {
        "out_of_reach": 1, "by_role": {"assistant": 1}, "ids": [350], "twins": 1, "basis": "summary headers",
    }
    assert reach.measure(db, "target", [summary], header_re)["ids"] == [120, 350]
    assert reach.measure(db, "target", [summary | {"content": "[Recent Summary (d0, node 2)]\nonly"}],
                         header_re)["ids"] == [300, 350, 401]
    fallback = reach.measure(db, "target", [], header_re)
    assert (fallback["ids"], fallback["basis"]) == ([350], "all leaves")


def test_pair_chains():
    reject = reach.REJECTION + "reason=host_unit_split leaves=2"
    detail = reach.DETAIL + "tried=30:tool_group consumed=none slice=11..30/5 diff_side=slice_only"
    unequal = detail.replace("30:tool_group", "24:unequal")
    result = reach.pair_chains([unequal, detail, reject, detail.replace("consumed=none", "consumed=3"), reject,
                                unequal, reject, detail.replace("30:tool_group", "121:none:row_unrepresented"), reject])
    assert result["chains"][0] == {"reason": "host_unit_split", "leaves": 2, "details": [
        {"tried": tried, "consumed": "none", "slice": "11..30/5", "diff_side": "slice_only"}
        for tried in ("24:unequal", "30:tool_group")
    ]}
    assert [len(chain["details"]) for chain in result["chains"]] == [2, 1, 1, 1]
    assert (result["signature_chains"], result["signature_leaves"]) == (1, 2)


def test_default_no_prep_environment(monkeypatch, tmp_path):
    name = "LCM_BACKGROUND_LEAF_PREP_ENABLED"
    monkeypatch.setenv(name, "1")
    monkeypatch.setattr(run.rt, "deny_network", lambda: None)
    run.isolate(tmp_path, run.ARMS["default-no-prep"])
    assert os.environ[name] == "0"
