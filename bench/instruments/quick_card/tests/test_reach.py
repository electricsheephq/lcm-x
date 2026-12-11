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
    for title in ("Recent", "Session Arc", "Durable", "Depth-3"):
        unnumbered = summary | {"content": f"[{title} Summary]\nfirst"}
        fallback = reach.measure(db, "target", [unnumbered], header_re)
        assert (fallback["ids"], fallback["basis"]) == ([350], "all leaves")
        assert reach.measure(db, "target", [unnumbered, summary], header_re)["basis"] == "summary headers"
    empty = reach.measure(db, "target", [], header_re)
    assert (empty["ids"], empty["basis"]) == ([120, 300, 350, 401], "no summary rows")
    raw_only = reach.measure(db, "target", [raw], header_re)
    assert (raw_only["ids"], raw_only["basis"]) == ([300, 350, 401], "no summary rows")


def test_pair_chains():
    reject = "LCM prepared leaf promotion rejected: reason=host_unit_split leaves=3"
    detail = (
        "LCM prepared leaf refusal detail: site=match slice=1..6/6 frontier=0 candidate_rows=19 fresh_tail_start=19 "
        "k_high=3 k_low=3 k_high_mapped_id=23 k_high_has_uid=1 tried=3:tool_group consumed=none lineage_n=na "
        "first_diff=none diff_side=none diff_role=na diff_host_index=none diff_mapped=0 diff_has_uid=0 "
        "unmapped_in_prefix=0 mapped_above_slice_in_prefix=1 hidden_in_slice=2 blocked=0 excluded=0 empty_reason=none hole=none"
    )
    unequal = detail.replace("3:tool_group", "24:unequal")
    for lines, expected in (
        ([reject, detail], (1, 1, 3, 0)),
        ([reject, unequal], (1, 0, 0, 0)),
        ([reject, detail.replace("consumed=none", "consumed=3")], (1, 0, 0, 0)),
        ([reject, detail.replace("3:tool_group", "121:none:row_unrepresented")], (1, 0, 0, 0)),
        ([reject], (1, 0, 0, 0)),
        ([detail], (0, 0, 0, 1)),
        ([reject, unequal, detail, reject], (2, 0, 0, 1)),
    ):
        result = reach.pair_chains(lines)
        assert (len(result["chains"]), result["signature_chains"], result["signature_leaves"],
                result["unpaired_details"]) == expected


def test_default_no_prep_environment(monkeypatch, tmp_path):
    name = "LCM_BACKGROUND_LEAF_PREP_ENABLED"
    monkeypatch.setenv(name, "1")
    monkeypatch.setenv("HERMES_QUICK_CARD_TEST", "restore")
    monkeypatch.setattr(run.rt, "deny_network", lambda: None)
    arm = run.ARMS["default-no-prep"]
    with monkeypatch.context() as restore:
        for key in list(os.environ):
            if key != "HERMES_HOME" and key.startswith(("LCM_", "HERMES_")):
                restore.setenv(key, os.environ[key])
        for key in arm:
            restore.delenv(key, raising=False)
        run.isolate(tmp_path, arm)
        assert os.environ[name] == "0" and "HERMES_QUICK_CARD_TEST" not in os.environ
    assert os.environ[name] == "1" and os.environ["HERMES_QUICK_CARD_TEST"] == "restore"
