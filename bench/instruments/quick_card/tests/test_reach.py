import json
import os
import re
import sqlite3
from contextlib import closing

from bench.instruments.quick_card import reach, run


def test_reach(tmp_path):
    db = tmp_path / "store.db"
    with closing(sqlite3.connect(db)) as conn:
        conn.executescript("""
            CREATE TABLE messages (store_id, conversation_id, session_id, role, content, tool_call_id, tool_calls);
            CREATE TABLE summary_nodes (node_id, session_id, source_type, source_ids);
            INSERT INTO messages VALUES (120,'target','s','user','raw',NULL,NULL), (300,'target','s','assistant','same',NULL,NULL),
                (350,'target','s','assistant','same',NULL,NULL), (401,'target','s','user','second part',NULL,NULL),
                (500,'other','t','user','unrelated',NULL,NULL);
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


def test_reach_pairs_occurrences_by_tool_identity(tmp_path):
    db = tmp_path / "store.db"
    call = {"id": "call-live", "function": {"name": "search"}}
    distinct_id = call | {"id": "call-lost"}
    distinct_name = call | {"function": {"name": "browse"}}
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("CREATE TABLE messages (store_id, conversation_id, role, content, tool_call_id, tool_calls)")
        conn.executemany("INSERT INTO messages VALUES (?, 'target', 'assistant', '', NULL, ?)",
                         enumerate((json.dumps([item]) for item in (call, call, call, distinct_id, distinct_name)), 1))
        conn.execute("""
            INSERT INTO messages VALUES (6, 'target', 'assistant', 'same', NULL, NULL),
                (7, 'target', 'assistant', 'same', NULL, NULL), (8, 'target', 'tool', '[ref]', 'call-live', NULL)
        """)
        conn.commit()
    host = [
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "assistant", "content": "same"},
        {"role": "tool", "content": "original result", "tool_call_id": "call-live"},
    ]
    header_re = re.compile(r"\[Recent Summary \(d(\d+), node (\d+)\)\]\n")
    assert reach.measure(db, "target", host, header_re) == {
        "out_of_reach": 5, "by_role": {"assistant": 5}, "ids": [2, 3, 4, 5, 7], "twins": 3, "basis": "no summary rows",
    }
    assert reach.measure(db, "target", host[:1], header_re)["twins"] == 2


def test_summary_covered_row_leaves_raw_occurrence_for_uncovered_twin(tmp_path):
    db = tmp_path / "store.db"
    calls = [{"id": "call-live", "function": {"name": "search"}}]
    with closing(sqlite3.connect(db)) as conn:
        conn.executescript("""
            CREATE TABLE messages (store_id, conversation_id, session_id, role, content, tool_call_id, tool_calls);
            CREATE TABLE summary_nodes (node_id, session_id, source_type, source_ids);
            INSERT INTO summary_nodes VALUES (1, 's', 'messages', '[300]');
        """)
        conn.executemany("INSERT INTO messages VALUES (?, 'target', 's', 'assistant', 'same', NULL, ?)",
                         [(300, json.dumps(calls)), (350, json.dumps(calls))])
        conn.commit()
    header_re = re.compile(r"\[Recent Summary \(d(\d+), node (\d+)\)\]\n")
    summary = {"role": "assistant", "content": "[Recent Summary (d0, node 1)]\nfirst"}
    raw = {"role": "assistant", "content": "same", "tool_calls": calls}
    assert reach.measure(db, "target", [summary, raw], header_re) == {
        "out_of_reach": 0, "by_role": {}, "ids": [], "twins": 0, "basis": "summary headers",
    }
    assert reach.measure(db, "target", [summary], header_re) == {
        "out_of_reach": 1, "by_role": {"assistant": 1}, "ids": [350], "twins": 1, "basis": "summary headers",
    }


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
