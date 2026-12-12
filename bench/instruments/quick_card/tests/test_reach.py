import json
import os
import sqlite3
import sys
from contextlib import closing
from importlib import import_module, util
from pathlib import Path
from types import SimpleNamespace

import pytest

from bench.instruments.quick_card import reach, run


SEPARATOR = "\n\n---\n\n"
RAW_PARTS = ["message", {"type": "image", "text": None}]


def _summary_prefix():
    if "hermes_lcm" not in sys.modules:
        root = Path(__file__).resolve().parents[4]
        spec = util.spec_from_file_location("hermes_lcm", root / "__init__.py", submodule_search_locations=[str(root)])
        sys.modules["hermes_lcm"] = util.module_from_spec(spec)
    return import_module("hermes_lcm.summary_prefix")


@pytest.fixture
def verify():
    return _summary_prefix().verify_summary_prefix


def render(node_id=1, summary="covered", depth=0, expand_hint="details"):
    return _summary_prefix()._summary_part_text(
        SimpleNamespace(node_id=node_id, summary=summary, depth=depth, expand_hint=expand_hint))


@pytest.fixture
def reach_store(tmp_path):
    db = tmp_path / "store.db"
    with closing(sqlite3.connect(db)) as conn:
        conn.executescript("""
            CREATE TABLE messages (store_id, conversation_id, session_id, role, content, tool_call_id, tool_calls);
            CREATE TABLE summary_nodes (summary, node_id INTEGER, session_id, source_type, source_ids, expand_hint, depth);
            INSERT INTO messages VALUES (1,'target','s','user','covered',NULL,NULL),
                (2,'target','s','tool','raw','raw-parts',NULL);
            INSERT INTO summary_nodes VALUES ('covered',1,'s','messages','[1]','details',0),
                ('second',2,'s','messages','[2]',NULL,0), ('first\n\n---\n\nlast',3,'s','messages','[1]','details',0);
        """)
    return db


@pytest.mark.parametrize("content", [
    lambda render: "objective" + SEPARATOR + render(),
    lambda render: render() + SEPARATOR + "message",
    lambda render: [{"type": "text", "text": render()}, *RAW_PARTS],
    lambda render: {"type": "text", "text": render()},
    lambda render: [*RAW_PARTS, {"type": "text", "text": "quote: " + render()}],
    lambda render: [*RAW_PARTS, render()],
    lambda render: "quote: " + render(),
    lambda render: {"text": "[Durable Summary]\ncovered"},
    lambda render: "objective" + SEPARATOR + "[Durable Summary]\ncovered",
    lambda render: render() + "\n\nuser text",
    lambda render: render() + SEPARATOR + render(2, "second", expand_hint="") + "\n\nuser text",
    lambda render: render() + "\nassistant text",
    lambda render: render(summary="different"),
    lambda render: render(99),
], ids=["objective-first", "string-carrier", "list-carrier", "dict-carrier", "later-part", "list-string",
        "quoted-header", "unnumbered-title", "unnumbered-later-part", "blank-line-carrier", "two-part-carrier",
        "assistant-merge", "wrong-text", "missing-node"])
def test_composite_summary_voids_measure(reach_store, content, verify):
    assert reach.measure(reach_store, "target", [{"role": "user", "content": content(render)}], verify) == {"composite_rows": 1}


def test_pure_summary_with_embedded_separator(reach_store, verify):
    content = render(3, "first" + SEPARATOR + "last")
    assert reach.measure(reach_store, "target", [{"role": "assistant", "content": content}], verify) == {
        "out_of_reach": 1, "by_role": {"tool": 1}, "ids": [2], "twins": 0, "basis": "summary headers",
    }


def test_composite_count_and_ordinary_rows(reach_store, verify):
    pure = render() + SEPARATOR + render(2, "second", expand_hint="")
    assert reach.measure(reach_store, "target", [{"role": "assistant", "content": pure}], verify) == {
        "out_of_reach": 0, "by_role": {}, "ids": [], "twins": 0, "basis": "summary headers",
    }
    raw = {"role": "tool", "content": RAW_PARTS, "tool_call_id": "raw-parts"}
    assert reach.measure(reach_store, "target", [raw], verify) == {
        "out_of_reach": 1, "by_role": {"user": 1}, "ids": [1], "twins": 0, "basis": "no summary rows",
    }
    composite = {"role": "user", "content": render() + SEPARATOR + "message"}
    assert reach.measure(reach_store, "target", [composite, raw, composite], verify) == {"composite_rows": 2}


def test_summarize_voids_run_with_good_windows_on_both_sides():
    measured = [{"out_of_reach": 2, "basis": "no summary rows"}, {"composite_rows": 3},
                {"out_of_reach": 1, "basis": "summary headers"}, {"composite_rows": 2},
                {"out_of_reach": 0, "basis": "summary headers"}]
    assert reach.summarize(measured) == {"void_windows": 2, "composite_rows": 5}
    assert reach.summarize([]) == {}


def test_reach(tmp_path, verify):
    db = tmp_path / "store.db"
    with closing(sqlite3.connect(db)) as conn:
        conn.executescript("""
            CREATE TABLE messages (store_id, conversation_id, session_id, role, content, tool_call_id, tool_calls);
            CREATE TABLE summary_nodes (node_id INTEGER, session_id, source_type, source_ids, depth, summary, expand_hint);
            INSERT INTO messages VALUES (120,'target','s','user','raw',NULL,NULL), (300,'target','s','assistant','same',NULL,NULL),
                (350,'target','s','assistant','same',NULL,NULL), (401,'target','s','user','second part',NULL,NULL),
                (500,'other','t','user','unrelated',NULL,NULL);
            INSERT INTO summary_nodes VALUES (1,'s','messages','[300]',0,'leaf','details'),
                (2,'s','messages','[120]',0,'only','details'), (3,'s','nodes','[1]',1,'first','details'),
                (4,'s','messages','[401]',0,'second','details');
        """)
    summary = {"role": "assistant", "content": render(3, "first", depth=1) + SEPARATOR + render(4, "second")}
    raw = {"role": "user", "content": "raw"}
    assert reach.measure(db, "target", [summary, raw], verify) == {
        "out_of_reach": 1, "by_role": {"assistant": 1}, "ids": [350], "twins": 1, "basis": "summary headers",
    }
    assert reach.measure(db, "target", [summary], verify)["ids"] == [120, 350]
    assert reach.measure(db, "target", [summary | {"content": render(2, "only")}], verify)["ids"] == [300, 350, 401]
    for title in ("Recent", "Session Arc", "Durable", "Depth-3"):
        unnumbered = summary | {"content": f"[{title} Summary]\nfirst"}
        assert reach.measure(db, "target", [unnumbered], verify) == {"composite_rows": 1}
        assert reach.measure(db, "target", [unnumbered, summary], verify) == {"composite_rows": 1}
    empty = reach.measure(db, "target", [], verify)
    assert (empty["ids"], empty["basis"]) == ([120, 300, 350, 401], "no summary rows")
    raw_only = reach.measure(db, "target", [raw], verify)
    assert (raw_only["ids"], raw_only["basis"]) == ([300, 350, 401], "no summary rows")


def test_reach_pairs_occurrences_by_tool_identity(tmp_path, verify):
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
    assert reach.measure(db, "target", host, verify) == {
        "out_of_reach": 5, "by_role": {"assistant": 5}, "ids": [2, 3, 4, 5, 7], "twins": 3, "basis": "no summary rows",
    }
    assert reach.measure(db, "target", host[:1], verify)["twins"] == 2


def test_summary_covered_row_leaves_raw_occurrence_for_uncovered_twin(tmp_path, verify):
    db = tmp_path / "store.db"
    calls = [{"id": "call-live", "function": {"name": "search"}}]
    with closing(sqlite3.connect(db)) as conn:
        conn.executescript("""
            CREATE TABLE messages (store_id, conversation_id, session_id, role, content, tool_call_id, tool_calls);
            CREATE TABLE summary_nodes (node_id INTEGER, session_id, source_type, source_ids, depth, summary, expand_hint);
            INSERT INTO summary_nodes VALUES (1, 's', 'messages', '[300]', 0, 'first', 'details');
        """)
        conn.executemany("INSERT INTO messages VALUES (?, 'target', 's', 'assistant', 'same', NULL, ?)",
                         [(300, json.dumps(calls)), (350, json.dumps(calls))])
        conn.commit()
    summary = {"role": "assistant", "content": render(summary="first")}
    raw = {"role": "assistant", "content": "same", "tool_calls": calls}
    assert reach.measure(db, "target", [summary, raw], verify) == {
        "out_of_reach": 0, "by_role": {}, "ids": [], "twins": 0, "basis": "summary headers",
    }
    assert reach.measure(db, "target", [summary], verify) == {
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
