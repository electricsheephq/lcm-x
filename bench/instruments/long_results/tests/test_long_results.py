import io
import json
import os
import sqlite3
import stat
import subprocess
import sys
from collections import Counter
from contextlib import closing
from hashlib import sha256
from unittest.mock import patch

import pytest

from bench.instruments.exact_rerun_rehearsal.safety import COPY, RehearsalError, source_store
from bench.instruments.long_results import fixture, read, records, run


@pytest.fixture
def store(tmp_path):
    return fixture.build(tmp_path / "source", tmp_path)


@pytest.fixture
def drawn(store, tmp_path):
    db, directory = store
    out = tmp_path / "out"
    out.mkdir()
    run.draw(db, directory, out, records)
    return out, directory, run.load_draw(out, records)


def terminal(*answers):
    output = io.StringIO()
    return run.Terminal(io.StringIO("\n".join(answers) + "\n"), output), output


def snapshot(path):
    return {f.name: (f.stat().st_mtime_ns, sha256(f.read_bytes()).digest()) for f in path.iterdir() if f.is_file()}


def load(path):
    return json.loads(path.read_text())


def test_inventory_and_draw(store, tmp_path):
    db, directory = store
    before, side = snapshot(db.parent), snapshot(directory)
    out = tmp_path / "out"
    out.mkdir()
    run.inventory(db, directory, out, records)
    run.draw(db, directory, out, records)
    assert snapshot(db.parent) == before
    assert snapshot(directory) == side
    inv = load(out / "inventory.json")
    assert len(inv["rows"]) == 87
    assert inv["opened"] == 1
    assert sum(row["structured"] for row in inv["rows"]) == 2
    assert {"in full", "old tool stub", "GC stub", "tool stub", "host note", "plain stub"} <= {
        row["form"] for row in inv["rows"]
    }
    assert Counter(row["file"] for row in inv["rows"]) == {"inline": 5, "present": 81, "missing": 1}
    dra = load(out / "draw.json")
    assert len(set(dra["selected"])) == 60
    assert Counter(row["reason"] for row in dra["rows"]) == {
        "selected": 60, "sample cap": 12, "LCM tool": 4, "helper": 3, "structured": 2,
        "no file": 2, "hidden copy": 1, "missing": 1, "small": 1, "no summary": 1,
    }
    assert all(row["chars"] > 12_000 for row in dra["rows"] if row["reason"] == "selected")
    assert "session" not in dra["rows"][0]


@pytest.mark.parametrize("name", ["mcp_lcm-x_lcm_retrieve", "mcp__lcm-x__lcm_retrieve"])
def test_draw_excludes_a_saved_mcp_answer(store, tmp_path, name):
    db, directory = store
    with closing(sqlite3.connect(db)) as conn, conn:
        row = conn.execute("SELECT store_id FROM messages WHERE role='tool' AND tool_call_id='synthetic-10'").fetchone()[0]
        conn.execute("UPDATE messages SET tool_name=? WHERE store_id=?", (name, row))
    out = tmp_path / "out"
    out.mkdir()
    run.draw(db, directory, out, records)
    item = next(item for item in load(out / "draw.json")["rows"] if item["id"] == row)
    assert item["reason"] == "LCM tool"


def test_a_stored_call_whose_name_is_no_text_does_not_stop_the_draw(store, tmp_path):
    db, directory = store
    with closing(sqlite3.connect(db)) as conn, conn:
        row, calls = conn.execute("SELECT store_id, tool_calls FROM messages WHERE tool_calls LIKE '%\"synthetic-10\"%'").fetchone()
        calls = json.loads(calls)
        next(call for call in calls if call["id"] == "synthetic-10")["function"]["name"] = 7
        conn.execute("UPDATE messages SET tool_calls=? WHERE store_id=?", (json.dumps(calls), row))
    out = tmp_path / "out"
    out.mkdir()
    run.draw(db, directory, out, records)
    assert load(out / "draw.json")["rows"]


def test_seed_and_caps():
    src = [{"id": i, "session": "same" if i < 80 else f"s{i}", "reason": "selected"} for i in range(160)]
    second = [dict(row) for row in src]
    picks = records.sample(src)
    assert picks == records.sample(second)
    assert len(picks) == 60
    assert sum(key < 80 for key in picks) == 6
    assert sum(row["reason"] == "session cap" for row in src) == 74
    assert sum(row["reason"] == "sample cap" for row in src) == 26


@pytest.mark.parametrize(("text", "structured"), [
    ('[{"type":"text"},{"type":"image"}]', True),
    ('[{"type":"text"},{"value":"text"}]', False),
    ('{"type":"text"}', False),
    ('[1, 2]', False),
    ('[aborted', False),
])
def test_structure(text, structured):
    assert records.may_be_structured(text) is structured


def test_stub_paths_and_owner(store, tmp_path):
    db, directory = store
    with source_store(db) as (conn, _):
        conn.row_factory = sqlite3.Row
        row = dict(conn.execute("SELECT * FROM messages WHERE tool_call_id='synthetic-0' AND role='tool'").fetchone())
    ref = records.extract_externalized_ref(row["content"])
    assert records.inspect_result(row, directory)[4] == "present"
    with patch.object(records, "load_externalized_payload", return_value=None):
        assert records.inspect_result(row, directory)[4] == "present"
    assert records.inspect_result(dict(row, session_id="wrong"), directory)[4] == "mismatched"
    assert records.inspect_result(dict(row, content=row["content"].replace("chars=", "chars=1")), directory)[4] == "mismatched"
    secret = tmp_path / "outside.json"
    secret.write_text(fixture.CANARY)
    (directory / "link.json").symlink_to(secret)
    with patch.object(records, "load_externalized_payload", side_effect=AssertionError("unsafe lookup")):
        for bad in ("../outside.json", "..", "sub/../outside.json", "link.json", "spurious..json"):
            assert records.load_saved(directory, bad) == ("mismatched", None)
    assert records.inspect_result(dict(row, content=row["content"].replace(ref, "../outside.json")), directory)[4] == "mismatched"
    payload_path = directory / ref
    payload = load(payload_path)
    payload["content"] = payload["content"].replace(fixture.CANARY, "x" * len(fixture.CANARY))
    payload_path.write_text(json.dumps(payload))
    assert records.inspect_result(row, directory)[4] == "mismatched"


def test_other_saved_stub_forms(tmp_path):
    from hermes_lcm.config import LCMConfig
    from hermes_lcm.externalize import externalize_ingest_payload, maybe_externalize_payload

    config = LCMConfig(large_output_externalization_path=str(tmp_path))
    ingest = externalize_ingest_payload("some text", role="tool", session_id="s", config=config)
    raw = maybe_externalize_payload("some other text", role="tool", session_id="s", kind="raw_payload",
                                    config=config, force=True)
    for saved, form in ((ingest, "ingest stub"), (raw, "payload stub")):
        row = {"content": saved["placeholder"], "session_id": "s", "tool_call_id": None}
        assert records.inspect_result(row, tmp_path)[:5] == (
            form, len(saved["payload"]["content"]), len(saved["payload"]["content"]), saved["path"].name, "present",
        )


def test_reused_call_ids_and_exact_success():
    def row(identifier, role, *, name=None, conversation="main", args=None):
        calls = [{"id": "reused", "function": {"name": name, "arguments": args}}] if name else []
        return {"store_id": identifier, "session_id": "s", "conversation_id": conversation,
                "role": role, "tool_call_id": "reused", "tool_calls": json.dumps(calls), "content": "original"}
    first = row(1, "assistant", name="lcm_expand", args='{"externalized_ref":"abc.json"}')
    other = row(2, "assistant", name="lcm_expand", args='{"externalized_ref":"xabc.json"}', conversation="other")
    newer = row(4, "assistant", name="lcm_expand", args='{"externalized_ref":"abcdef.json"}')
    match = list(records.matching_rows([first, other, row(3, "tool"), newer, row(5, "tool")]))
    response = {"source_type": "externalized_payload", "externalized_ref": "abc.json", "content": "ok"}
    assert [call[0] for _, call in match] == [1, 4]
    assert records.expansion_ref(match[0][1][1], json.dumps(response)) == "abc.json"
    assert records.expansion_ref(match[1][1][1], json.dumps(response)) is None
    assert records.expansion_ref(match[0][1][1], json.dumps(dict(response, error="failed"))) is None


def test_draw_rejects_unmatched_call(store, tmp_path):
    db, directory = store
    with closing(sqlite3.connect(db)) as conn:
        with conn:
            conn.execute("UPDATE messages SET tool_calls=NULL WHERE tool_calls LIKE '%synthetic-0%'")
    out = tmp_path / "unmatched"
    out.mkdir()
    run.draw(db, directory, out, records)
    assert Counter(row["reason"] for row in load(out / "draw.json")["rows"])["unmatched call"] == 1


@pytest.mark.parametrize(("arm", "head", "tail"), [
    ("A", 600, 300), ("E", 200, 700), ("L", 400, 1600),
    ("450+450", 450, 450), ("800+3200", 800, 3200), ("12000 head", 12000, None),
])
def test_excerpt_exact_edges(arm, head, tail):
    passage = "Value 802."
    base = " " * 14000
    for end, seen in ((head, True), (head + 1, False)):
        text = base[:end - len(passage)] + passage + base[end:]
        assert run.grades(text, run.normalized(passage))[0][arm] is seen
    if tail:
        for begin, seen in ((len(base) - tail, True), (len(base) - tail - 1, False)):
            text = base[:begin] + passage + base[begin + len(passage):]
            assert run.grades(text, run.normalized(passage))[0][arm] is seen


def test_mark_search_normalization_and_refusal():
    text = "first\nsecond\nThe\t Value   is 42.\nthird\nfourth\nlast"
    ui, shown = terminal(":find Value", "x" * 201, "", "Value is 43.", "", "the value is 42.", "", "y")
    assert run.mark(text + "\n" + "x" * 220, ui) == {"answer": "fact", "passage": "the value is 42."}
    assert "1 matching places" in shown.getvalue()
    assert "first\nsecond" in shown.getvalue() and "fourth\nlast" in shown.getvalue()
    assert shown.getvalue().count("Passage must be present") == 2
    places = []
    run.search(["left value " + "x" * 400 + " right value"], "value", places.append)
    assert len(places) == 3 and "left value" in places[1] and "right value" in places[2]
    for action, expected in ((":all\n:no-fact", "no fact"), (":unknown", "unknown")):
        ui, shown = terminal(action)
        assert run.mark(text, ui) == {"answer": expected}
        if action.startswith(":all"):
            assert text in shown.getvalue()


def test_pause_resume_forecast_and_hour(drawn, monkeypatch):
    out, directory, entries = drawn
    monkeypatch.setattr(run, "HOUR", 5)
    with source_store(out / COPY) as (conn, _):
        conn.row_factory = sqlite3.Row
        cases = records.Cases(conn, [e["id"] for e in entries], directory)
        ui, shown = terminal(":stop")
        run.view(cases, entries, out, ui, clock=iter((0, 1)).__next__)
        assert "0/60 marked" in shown.getvalue()
        ui, shown = terminal(":unknown", ":no-fact", ":unknown")
        run.view(cases, entries, out, ui, clock=iter((0, 2, 2, 4)).__next__)
        assert "forecast" in shown.getvalue()
        assert "2/60 marked; used 5.0 s; hour reached" in shown.getvalue()
        with run.answer_log(out) as (_, log):
            assert [r["answer"] for r in log if "answer" in r] == ["unknown", "no fact"]
        assert stat.S_IMODE((out / run.ANSWERS).stat().st_mode) == 0o600
        assert stat.S_IMODE((out / COPY).stat().st_mode) == 0o600


def test_prior_and_manual_marks(drawn):
    out, directory, entries = drawn
    with source_store(out / COPY) as (conn, _):
        conn.row_factory = sqlite3.Row
        cases = records.Cases(conn, [e["id"] for e in entries], directory)
        for entry in entries:
            row, call_id, function, _, _ = cases.case(entry)
            i = json.loads(function["arguments"])["example"]
            if i == 1:
                _, words = cases.evidence(row, call_id)
                assert words == fixture.passage(i)
                assert cases.prior_facts([(row["session_id"], row["store_id"],
                                           run.whole_words(run.normalized(fixture.passage(i))))],
                                         run.normalized, run.call_arguments) == {row["store_id"]}
            assert i != 5
        with run.answer_log(out) as (file, _):
            for entry in entries:
                _, _, function, _, _ = cases.case(entry)
                i = json.loads(function["arguments"])["example"]
                answer = {"answer": "unknown"} if i == 1 else {"answer": "fact", "passage": fixture.passage(i)}
                run.append(file, {"id": entry["id"], **answer})
        assert "judgments pending" in run.check(cases, entries, out)
        provisional = [row for row in load(out / "findings.json")["cases"] if row["answer"] == "fact"]
        assert any(row["S"] == "pending" for row in provisional)
        assert all(row["S"] != "absent" for row in provisional)
        assert any(row["B"] == "pending" and row["B_code_match"] for row in provisional)
        assert any(row["S"] == "pending" and row["S_code_match"] for row in provisional)
        ui, shown = terminal("says it", "says it wrongly", "says it", "says it wrongly", ":stop")
        run.check(cases, entries, out, ui)
        assert "Marked passage" in shown.getvalue()
        next_ui, _ = terminal(*(["does not say it"] * 120))
        assert run.check(cases, entries, out, next_ui).endswith("0 judgments pending")
        findings = load(out / "findings.json")["cases"]
        assert {"says it", "says it wrongly", "does not say it"} <= {row.get("S") for row in findings}
        assert fixture.CANARY not in (out / "findings.json").read_text()


def series(held, *, n=50, e=0, long=0, a=0, absent=0):
    return {"rule": read.RULE_HASH, "seconds": 0.0, "cases": [
        {"id": i, "answer": "fact", "S": "absent" if i < absent else "says it" if i < held else "does not say it",
         "B": "says it" if i < min(absent, held) else "absent",
         "S_code_match": absent <= i < held, "B_code_match": False,
         "token_estimates": {"A": 10, "E": 10, "L": 20},
         "excerpt": dict.fromkeys(read.EXCERPTS, False) | {"A": i < a, "E": i < e, "L": i < long}}
        for i in range(n)
    ]}


@pytest.mark.parametrize(("held", "n", "expected"), [
    (40, 50, "SURVIVES"), (31, 50, "OFTEN LOST"), (35, 50, "OPEN"), (39, 39, "NOT READABLE"),
])
def test_reading_branches(held, n, expected):
    result = read.render(series(held, n=n), list(range(n)))
    assert f"S or B — {expected}" in result
    assert "No summary yet | 0/" in result
    assert result.count("NOT READABLE") == (3 if n < 40 else 0)


def test_paired_decision_needs_both_gates_and_only_proposes_if_lost():
    assert read.paired_p(10, 0) == 0.001953125
    assert read.paired_p(30, 20) == pytest.approx(.2026387511)
    assert read.paired_p(0, 0) == 1
    result = read.render(series(31, e=5, long=46), list(range(50)))
    assert "E vs A — NOT SHOWN" in result
    assert "L vs A — BETTER" in result
    assert "| L vs A | 46 | 0 | +92.0% |" in result and "| 15 | 0 | +10.0 |" in result
    assert "Propose L" in result
    remains = read.render(series(40, e=50, long=0, a=3), list(range(50)))
    assert "E vs A — BETTER" in remains and "Propose" not in remains
    # Statistical significance with a gain below 10 points must also miss.
    many = read.render(series(63, n=100, e=8, long=10), list(range(100)))
    assert "E vs A — NOT SHOWN" in many and "L vs A — BETTER" in many


def test_rule_and_public_output_checks(tmp_path):
    assert read.rule_hash(run.RULE) == read.RULE_HASH
    bad = tmp_path / "changed.md"
    bad.write_bytes(run.RULE.read_bytes() + b"x")
    with pytest.raises(RehearsalError, match="hash mismatch"):
        read.rule_hash(bad)
    report = series(40)
    report["cases"][0]["S"] = fixture.CANARY
    (tmp_path / "findings.json").write_text(json.dumps(report))
    with pytest.raises(RehearsalError, match="outside the allowlist") as error:
        read.read_report(tmp_path, list(range(50)))
    assert fixture.CANARY not in str(error.value)


def test_console_privacy_and_no_socket(store, tmp_path):
    db, directory = store
    home = tmp_path / "home"
    home.mkdir()
    out = tmp_path / "public"
    env = dict(os.environ, HOME=str(home), HERMES_HOME=str(home), PYTHONDONTWRITEBYTECODE="1")
    cli = [sys.executable, "-m", "bench.instruments.long_results.run"]
    for command in ("draw", "check", "read"):
        args = [command, "--out", str(out)]
        if command in {"draw", "check"}:
            args += ["--payloads", str(directory)]
        if command == "draw":
            args += ["--store", str(db)]
        done = subprocess.run(cli + args, env=env, capture_output=True, text=True, check=True)
        assert fixture.CANARY not in done.stdout + done.stderr
    for name in ("draw.json", "findings.json"):
        assert fixture.CANARY not in (out / name).read_text()
    raw = f"""
import socket, sys
from bench.instruments.long_results import run
from bench.instruments.history_card import run as setup
def bad():
    print({fixture.CANARY!r})
    socket.socket()
setup.load_cells = bad
sys.argv = ['', 'read', '--out', {str(out)!r}]
sys.exit(run.main())
"""
    result = subprocess.run([sys.executable, "-c", raw], env=env, capture_output=True, text=True)
    assert result.returncode == 1
    assert "socket attempt blocked" in result.stderr
    assert fixture.CANARY not in result.stdout + result.stderr and "Traceback" not in result.stderr


def test_uncovered_inventory_and_draw(store, tmp_path):
    db, directory = store
    out = tmp_path / "coverage"
    out.mkdir()
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("DELETE FROM summary_nodes")
        conn.execute("""INSERT INTO summary_nodes(session_id, depth, summary, source_ids, created_at)
            SELECT session_id, 0, 'call only', json_array(store_id), 0
            FROM messages WHERE role='assistant' AND tool_calls IS NOT NULL""")
        conn.execute("""INSERT INTO summary_nodes(session_id, depth, summary, source_ids, created_at)
            SELECT 'carried-forward-session', 0, 'result only', json_array(store_id), 0
            FROM messages WHERE role='tool' AND tool_call_id='synthetic-0' ORDER BY store_id LIMIT 1""")
        kept = conn.execute("SELECT source_ids FROM summary_nodes WHERE summary='result only'").fetchone()[0]
    run.inventory(db, directory, out, records)
    run.draw(db, directory, out, records)
    assert load(out / "draw.json")["selected"] == json.loads(kept)
    inv = load(out / "inventory.json")
    assert inv["long_uncovered"] == sum((r["chars"] or 0) > 12_000 for r in inv["rows"]) - 1
    assert any(r["reason"] == "no summary" for r in load(out / "draw.json")["rows"])
    data = series(1, n=1)
    data["cases"][0]["id"] = json.loads(kept)[0]
    assert "S or B — NOT READABLE" in read.render(data, json.loads(kept))


def test_uncovered_cannot_turn_survival_into_loss():
    data = series(53, n=60, absent=19, long=30)
    for row in data["cases"][:19]:
        row["B"] = "absent"
    result = read.render(data, list(range(60)))
    assert "S or B — SURVIVES" in result
    assert "No summary yet | 19/60" in result
    assert "Propose" not in result
    result = read.render(series(30, n=50, absent=20, long=30), list(range(50)))
    assert result.count("NOT READABLE") == 3


def evidence_store():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript("""
        CREATE TABLE messages (store_id INTEGER PRIMARY KEY, session_id, conversation_id,
                               source, role, content, tool_call_id, tool_calls, tool_name, sender_id, sender_source);
        CREATE TABLE summary_nodes (node_id INTEGER PRIMARY KEY, session_id, depth, source_type,
                                    source_ids, summary);
    """)
    return conn


def evidence_row(conn, role, text="", *, call=None, calls=(), conversation="c"):
    tools = json.dumps([{"id": cid, "function": {"name": "terminal"}} for cid in calls])
    return conn.execute("""INSERT INTO messages
        (session_id, conversation_id, role, content, tool_call_id, tool_calls)
        VALUES ('s', ?, ?, ?, ?, ?)""", (conversation, role, text, call, tools)).lastrowid


def test_b_follows_all_results_of_the_answer(tmp_path):
    from hermes_lcm.store import ensure_message_copy_table

    with closing(evidence_store()) as conn:
        def put(role, *args, **kwargs):
            return evidence_row(conn, role, *args, **kwargs)

        call = put("assistant", calls=["same", "sibling"])
        first = put("tool", call="same")
        put("assistant", "Before the final result")
        put("tool", call="sibling")
        put("user", "A different conversation", conversation="other")
        put("assistant", "Both results confirmed")
        copy = put("tool", call="same")
        ensure_message_copy_table(conn)
        conn.execute("INSERT INTO lcm_message_copy VALUES (?, 'hash', 'key', ?, 1)", (copy, first))
        other_call = put("assistant", calls=["same"])
        other = put("tool", call="same")
        put("assistant", "Second answer confirmed")
        put("user", "Next request")
        put("assistant", "Must not count")
        cases = records.Cases(conn, [first, other], tmp_path)
        assert cases.evidence(cases.results[first][0], call)[1] == "Both results confirmed"
        assert cases.evidence(cases.results[other][0], other_call)[1] == "Second answer confirmed"


def test_s_checks_each_result_leaf_independently(tmp_path):
    with closing(evidence_store()) as conn:
        call = evidence_row(conn, "assistant", calls=["id"])
        result = evidence_row(conn, "tool", call="id")
        for session, depth, src, source, summary in (
            ("s", 0, "messages", call, "call only"),
            ("s", 0, "messages", result, "first leaf"),
            ("carried-forward-session", 0, "messages", result, "second leaf has decisive value"),
            ("s", 1, "summaries", result, "condensed"),
        ):
            conn.execute("INSERT INTO summary_nodes(session_id,depth,source_type,source_ids,summary) VALUES (?,?,?,?,?)",
                         (session, depth, src, json.dumps([source]), summary))
        cases = records.Cases(conn, [result], tmp_path)
        leaves, _ = cases.evidence(cases.results[result][0], call)
    assert leaves == ("first leaf", "second leaf has decisive value")
    assert [run.judge_evidence(leaf, run.whole_words("decisive value"))[0] for leaf in leaves] == [False, True]
    assert not any(run.judge_evidence(leaf, run.whole_words("first leaf second leaf"))[0] for leaf in leaves)


def test_passage_minimum_repeats_and_whole_words():
    full = "7  repeated phrase\n" + "repeated phrase\n" * 3 + "42 status repeated\n142 status repeated\n"
    ui, shown = terminal("7", "", "repeated phrase", "", "42 status", "", "y")
    assert run.mark(full, ui) == {"answer": "fact", "passage": "42 status"}
    assert shown.getvalue().count("Try a longer passage") == 2
    pattern = run.whole_words("42 status")
    assert not run.judge_evidence("142 status", pattern)[0]
    assert not run.judge_evidence("42 statushint", pattern)[0]
    assert run.judge_evidence("42 status!", pattern)[0]
    assert run.valid_passage("answer yes " * 3, "answer yes")
    assert not run.valid_passage("142 status", "42 status")
    assert not run.valid_passage("ßßßß", "ßßßß")


def test_multiline_echo_and_correction(drawn):
    out, directory, entries = drawn
    entries = entries[:2]
    with source_store(out / COPY) as (conn, _):
        conn.row_factory = sqlite3.Row
        cases = records.Cases(conn, [e["id"] for e in entries], directory)
        example = json.loads(cases.case(entries[1])[2]["arguments"])["example"]
        first, second = fixture.passage(example).split(" is ")
        ui, _ = terminal(":unknown", "is " + second, "", "y")
        run.view(cases, entries, out, ui)
        judge, _ = terminal("says it", "says it")
        run.check(cases, entries, out, judge)
        assert load(out / "findings.json")["cases"][-1]["S"] == "says it"
        ui, shown = terminal(":correct", first, "is " + second, "", "n",
                             first, "is " + second, "", "y")
        run.view(cases, entries, out, ui)
        assert shown.getvalue().count("Confirm passage") == 2
        assert first + "\nis " + second in shown.getvalue()
        with run.answer_log(out) as (_, log):
            answers, _ = run.progress(log, entries)
        assert [row["answer"] for row in answers] == ["unknown", "fact"]
        assert answers[-1]["passage"] == first + "\nis " + second
        assert load(out / "findings.json")["cases"] == []
        run.check(cases, entries, out)
        corrected = load(out / "findings.json")["cases"][-1]
        assert corrected["answer"] == "fact" and corrected["S"] == "pending"


def test_ci_evidence_list_includes_bench_matrix_root():
    from pathlib import Path

    workflow = Path(__file__).resolve().parents[4] / ".github/workflows/ci.yml"
    evidence = next(line for line in workflow.read_text().splitlines() if "reports/bench-{" in line)
    assert "instruments-long_results-tests" in evidence


def test_all_stub_forms_in_parts(store):
    db, directory = store
    with source_store(db) as (conn, _):
        conn.row_factory = sqlite3.Row
        row = dict(conn.execute("SELECT * FROM messages WHERE tool_call_id='synthetic-0' AND role='tool'").fetchone())
    for text, form in (
        (row["content"], "old tool stub"),
        ("[Externalized tool output: tool=terminal; ref=old.json]", "tool stub"),
        ("[GC'd externalized tool output: tool_call_id=t; ref=old.json]", "GC stub"),
        ("[Externalized payload: kind=raw_payload; ref=old.json]", "payload stub"),
        ("[GC'd externalized payload: kind=raw_payload; ref=old.json]", "GC payload stub"),
        ("[Externalized LCM ingest payload: kind=ingest_payload; ref=old.json]", "ingest stub"),
        ("[Old tool output cleared to save context space]", "host note"),
        (records._MISSING_TOOL_RESULT_STUB, "plain stub"),
    ):
        assert records.form_of(text) == form
        parts = json.dumps([{"type": "text", "text": "heading"}, {"type": "text", "text": text}])
        assert records.inspect_result(dict(row, content=parts), directory)[0] == form
        assert records.inspect_result(dict(row, content=parts), directory)[5] is True
    assert records.inspect_result(dict(row, content=json.dumps([{"type": "text", "text": row["content"]}])),
                                  directory)[4] == "present"
    nested = json.dumps([{"type": "text", "content": {"value": row["content"]}}])
    assert records.inspect_result(dict(row, content=nested), directory)[0] == "old tool stub"


def test_ingest_stub_requires_closer_and_uses_session_owner(tmp_path):
    from hermes_lcm.config import LCMConfig
    from hermes_lcm.externalize import externalize_ingest_payload

    config = LCMConfig(large_output_externalization_path=str(tmp_path))
    saved = externalize_ingest_payload("saved output", role="tool", session_id="s", config=config)
    row = {"content": saved["placeholder"], "session_id": "s", "tool_call_id": "belongs-to-tool-row"}
    assert records.form_of(row["content"][:-1]) == "in full"
    assert records.inspect_result(row, tmp_path)[4] == "present"
    assert records.inspect_result(dict(row, session_id="other"), tmp_path)[4] == "mismatched"
    mixed = dict(row, content="Heading " + row["content"] + " Tail")
    form, _, _, _, status, _, payload = records.inspect_result(mixed, tmp_path)
    assert (form, status, payload) == ("ingest stub", "present", None)
    note = "[Truncated: tool response was 15,400 chars. Full output could not be saved to sandbox.]"
    assert records.inspect_result(dict(row, content=note), tmp_path)[:3] == ("host note", 15400, None)


def test_search_counts_places_across_lines_but_caps_output():
    places = []
    run.search(["status", " ready " * 2] * 25, "status ready", places.append)
    assert "25 matching places" in places[0]
    assert len(places) == 21
    places.clear()
    run.search(["status " * 5000], "status", places.append)
    assert "5000 matching places" in places[0]
    assert len(places) == 21
    assert len("\n".join(places)) < 8000


def test_blank_prompt_unicode_and_copied_escape():
    full = "Café is ready\x1b and queued\u200b today"
    ui, shown = terminal("", ":all", r"Cafe\u0301 is ready\x1b and queued\u200b".replace(r"\u0301", "\u0301"), "", "y")
    marked = run.mark(full, ui)
    assert marked["answer"] == "fact"
    assert r"ready\x1b and queued\u200b" in shown.getvalue()
    assert "\x1b" not in shown.getvalue() and "\u200b" not in shown.getvalue()


@pytest.mark.parametrize("command", ["view", "check"])
def test_non_terminal_commands_explain_requirement(drawn, tmp_path, command):
    out, directory, _ = drawn
    home = tmp_path / "isolated-home"
    home.mkdir()
    env = dict(os.environ, HOME=str(home), HERMES_HOME=str(home), PYTHONDONTWRITEBYTECODE="1")
    args = [command, "--out", str(out), "--payloads", str(directory)]
    if command == "check":
        args += ["--judge"]
    result = subprocess.run([sys.executable, "-m", "bench.instruments.long_results.run", *args],
                            env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, start_new_session=True)
    assert result.returncode == 1
    assert "requires a terminal" in result.stderr
    assert result.stdout == "" and fixture.CANARY not in result.stderr


def test_token_length_estimate_skips_tokenizer():
    from hermes_lcm import tokens

    with patch.object(tokens, "count_tokens", side_effect=AssertionError("tokenizer reached")):
        _, estimates = run.grades("x" * 14_000, "decisive value")
    assert estimates["A"] == estimates["E"] < estimates["L"]
    assert "Estimated tokens" in read.render(series(40), list(range(50)))


def test_pending_judgment_blocks_reading():
    data = series(40, long=20)
    data["cases"][0]["S"] = "pending"
    result = read.render(data, list(range(50)))
    assert result.count("NOT READABLE") == 3
    assert "Propose" not in result
    data["cases"][0].update(S="says it", S_pending=True)
    assert read.render(data, list(range(50))).count("NOT READABLE") == 3


def test_a_sanitizes_injected_context():
    from hermes_lcm.extraction import sanitize_pre_compaction_content
    from hermes_lcm.summary_input_clip import externalized_preview

    content = "data:image/png;base64," + "A" * 14000 + "\nprivate preview marker"
    original = externalized_preview(content)
    cleaned = externalized_preview(sanitize_pre_compaction_content(content))
    assert "private preview marker" in original and "private preview marker" not in cleaned
    assert not run.grades(content, "private preview marker")[0]["A"]


def test_private_terminal_routes_piped_output_and_escapes(monkeypatch):
    from contextlib import ExitStack

    source, destination = io.StringIO(":stop\n"), io.StringIO()
    opened = []

    def opener(path, mode="r"):
        opened.append((path, mode))
        return source if mode == "r" else destination

    monkeypatch.setattr(run, "open", opener, raising=False)
    pipe = io.StringIO()
    with ExitStack() as stack:
        ui = run.private_terminal(stack, pipe, pipe)
        assert ui.ask("private\x1b[31m marker\u200b") == ":stop"
        assert destination.getvalue() == r"private\x1b[31m marker\u200b" + "\n"
    assert opened == [("/dev/tty", "r"), ("/dev/tty", "w")]
    assert pipe.getvalue() == ""


def test_private_answer_log_refuses_broad_mode_on_reopen(tmp_path):
    with run.answer_log(tmp_path) as (file, _):
        run.append(file, {"passage": fixture.CANARY})
    (tmp_path / run.ANSWERS).chmod(0o644)
    with pytest.raises(RehearsalError, match="mode-600") as error, run.answer_log(tmp_path):
        pytest.fail("opened private answers with broad permissions")
    assert fixture.CANARY not in str(error.value)


@pytest.mark.parametrize("passage", ["absent from the generated result", "7", "stdout: command still running"])
def test_check_revalidates_saved_passage(tmp_path, passage):
    entry = {"id": 1}

    class Case:
        def case(self, entry):
            return {}, 1, None, None, fixture.body(0)

        def evidence(self, row, call_id):
            return (), ""

        def prior_facts(self, candidates, normalize_text, call_arguments):
            return set()

    with run.answer_log(tmp_path) as (file, _):
        run.append(file, {"id": 1, "answer": "fact", "passage": passage})
    with pytest.raises(RehearsalError, match="private passage no longer matches"):
        run.check(Case(), [entry], tmp_path)
    assert not (tmp_path / "findings.json").exists()


def test_amended_rule_and_operator_instructions():
    rule = run.RULE.read_text()
    assert all(f"## Amendment {n}" in rule for n in (1, 2, 3))
    assert read.rule_hash(run.RULE) == read.RULE_HASH
    doc = run.RULE.with_name("README.md").read_text()
    for phrase in (":correct", "empty line", "Claude Code forks", "estimate", "short judgment for each code match"):
        assert phrase in " ".join(doc.split())


@pytest.mark.parametrize(("arguments", "user_text", "reason"), [
    (json.dumps({"patterns": [{"text": "ＯＯＭ\u00a0killer\ninvoked"}]}), "Look at syslog", "call arguments"),
    ({"patterns": ["OOM killer\r\ninvoked"]}, "Look at syslog", "call arguments"),
    (json.dumps("OOM killer invoked"), "Look at syslog", "call arguments"),
    ("grep OOM killer invoked", "Look at syslog", "call arguments"),
    ('{"query":"preOOM killer invoked_more"}', "Find OOM\u3000killer invoked in syslog", "request"),
])
def test_view_requires_news(tmp_path, arguments, user_text, reason):
    class Case:
        def case(self, entry):
            return {"session_id": "s"}, 1, {"name": "grep", "arguments": arguments}, user_text, "4411: OOM killer invoked"

        def prior_facts(self, candidates, normalize_text, call_arguments):
            return set()

    entry = {"id": 1, "chars": 24, "bytes": 24}
    ui, shown = terminal("OOM killer", "invoked", "", "4411: OOM killer invoked", "", "y")
    run.view(Case(), [entry], tmp_path, ui)
    with run.answer_log(tmp_path) as (_, log):
        answers, _ = run.progress(log, [entry])
    assert [row["passage"] for row in answers] == ["4411: OOM killer invoked"]
    output = shown.getvalue()
    assert user_text.translate({0x3000: " "}) in output
    assert f"already appears in the {reason}" in output
    assert "OOM killer\ninvoked" in output


def test_check_refuses_an_old_mark_that_is_not_news(tmp_path):
    class Case:
        def case(self, entry):
            return {}, 1, {"arguments": '{"query":"OOM killer invoked"}'}, None, "4411: OOM killer invoked"

        def evidence(self, row, call_id):
            return ["OOM killer invoked"], ""

        def prior_facts(self, candidates, normalize_text, call_arguments):
            return set()

    with run.answer_log(tmp_path) as (file, _):
        run.append(file, {"id": 1, "answer": "fact", "passage": "OOM killer invoked"})
    with pytest.raises(RehearsalError, match="call arguments"):
        run.check(Case(), [{"id": 1}], tmp_path)
    assert not (tmp_path / "findings.json").exists()


@pytest.mark.parametrize("earlier", ["request", "arguments", "between call and result", "structured message"])
def test_refuse_passage_from_earlier_in_session(tmp_path, earlier):
    from hermes_lcm.config import LCMConfig
    from hermes_lcm.externalize import maybe_externalize_tool_output

    passage = "OOM killer invoked"
    full = "4411: OOM killer invoked for pid 812"
    directory = tmp_path / "payloads"
    config = LCMConfig(large_output_externalization_path=str(directory))
    with closing(evidence_store()) as conn:
        evidence_row(conn, "user", f"Check for '{passage}' lines" if earlier == "request" else "Check for OOM")
        count_call = evidence_row(conn, "assistant", calls=["count"])
        if earlier == "arguments":
            tools = [{"id": "count", "function": {"name": "terminal", "arguments": json.dumps(
                {"command": "grep -c 'ＯＯＭ\u00a0killer\ninvoked' syslog"},
            )}}]
            conn.execute("UPDATE messages SET tool_calls=? WHERE store_id=?", (json.dumps(tools), count_call))
        evidence_row(conn, "tool", "1", call="count")
        if earlier == "structured message":
            evidence_row(conn, "assistant", json.dumps([{"type": "text", "text": "OOM killer\ninvoked"}]))
        evidence_row(conn, "user", "OK, show me the context")
        evidence_row(conn, "assistant", calls=["context"])
        if earlier == "between call and result":
            evidence_row(conn, "assistant", passage, conversation="other")
        saved = maybe_externalize_tool_output(full, config=config, tool_call_id="context",
            session_id="s", tool_name="terminal", force=True)
        result = evidence_row(conn, "tool", saved["placeholder"], call="context")
        evidence_row(conn, "assistant", full)
        conn.execute("INSERT INTO summary_nodes(depth, source_type, source_ids, summary) VALUES (0, ?, ?, ?)",
                     ("messages", json.dumps([result]), f"User asked to check for '{passage}' lines."))
        cases = records.Cases(conn, [result], directory)
        entries = [{"id": result, "chars": len(full), "bytes": len(full)}]
        with run.answer_log(tmp_path) as (file, _):
            run.append(file, {"id": result, "answer": "fact", "passage": passage})
        with pytest.raises(RehearsalError, match="earlier in this session"):
            run.check(cases, entries, tmp_path)
        assert not (tmp_path / "findings.json").exists()
        ui, shown = terminal(":correct", passage, "", full, "", "y", ":stop")
        run.view(cases, entries, tmp_path, ui)
        assert f"Draft passage\n{passage}" in shown.getvalue()
        assert "earlier in this session" in shown.getvalue()
        with run.answer_log(tmp_path) as (_, log):
            answers, _ = run.progress(log, entries)
        assert answers[0]["passage"] == full
        assert run.check(cases, entries, tmp_path).endswith("2 judgments pending")


def test_literal_negation_needs_a_human_judgment(tmp_path):
    passage = "OOM killer invoked for pid 812"
    s = "z" * 400 + f".\nNo {passage} found.\n" + "z" * 400
    b = "The kernel logged the kill of process 812."

    class Case:
        def case(self, entry):
            return {"session_id": "s"}, 1, None, None, "4411: " + passage

        def evidence(self, row, call_id):
            return (s,), b

        def prior_facts(self, candidates, normalize_text, call_arguments):
            return set()

    entries = [{"id": 2}]
    with run.answer_log(tmp_path) as (file, _):
        run.append(file, {"id": 2, "answer": "fact", "passage": passage})
    assert run.check(Case(), entries, tmp_path).endswith("2 judgments pending")
    ui, shown = terminal("says it wrongly", "says it")
    assert run.check(Case(), entries, tmp_path, ui).endswith("0 judgments pending")
    assert f"No ⟦{passage}⟧ found." in shown.getvalue()
    assert "z" * 300 not in shown.getvalue()
    assert b in shown.getvalue()
    assert run.check(Case(), entries, tmp_path).endswith("0 judgments pending")
    finding = load(tmp_path / "findings.json")["cases"][0]
    assert finding["S"] == "says it wrongly" and finding["S_code_match"] is True
    assert finding["B"] == "says it" and finding["B_code_match"] is False
    with run.answer_log(tmp_path) as (_, log):
        assert [(row["arm"], row["code_match"]) for row in log[1:]] == [("S", True), ("B", False)]
    report = read.read_report(tmp_path, [2])
    assert "| S (code find confirmed) | 0/1" in report
    assert "| B (person found) | 1/1" in report


def test_repeat_refusal_reports_exact_count_and_unknown_cases(tmp_path):
    class Case:
        def case(self, entry):
            return {}, 1, None, None, "Status: connection refused\n" * 7

        def prior_facts(self, candidates, normalize_text, call_arguments):
            return set()

    entries = [{"id": i, "chars": 189, "bytes": 189} for i in range(1, 4)]
    ui, shown = terminal("connection refused", "", ":unknown", ":unknown",
                         "connection refused", "", "Status: connection refused\nStatus:", "", "bad value", "",
                         ":unknown")
    run.view(Case(), entries, tmp_path, ui)
    assert "7 matches" in shown.getvalue()
    assert "longer passage or :unknown" in shown.getvalue()
    run.check(Case(), entries, tmp_path)
    report = read.read_report(tmp_path, [1, 2, 3])
    assert "| Cannot say (passage repeated) | 1/3" in report


@pytest.mark.parametrize(("text", "passage"), [
    ("Total price\u00a0129 EUR", "Total price 129 EUR"),
    ("Total price\u3000129 EUR", "Total price 129 EUR"),
    ("Status: 503 Service\r\nUnavailable now", "503 Service\nUnavailable now"),
    ("Ｗｉｄｅ form ＩＤ １２３４５", "Wide form ID 12345"),
    ("重大なエラーが発生しました：ディスク容量不足", "エラーが発生しました"),
    ("构建失败原因是内存不足导致进程被终止", "内存不足导致进程被终止"),
])
def test_shared_passage_comparison(text, passage):
    assert run.valid_passage(text, passage)
    matched, evidence = run.judge_evidence(text, run.whole_words(run.normalized(passage)))
    left = evidence.index("⟦")
    right = evidence.index("⟧")
    assert matched and run.normalized(evidence[left + 1:right]) == run.normalized(passage)
    assert run.grades(text, run.normalized(passage))[0]["12000 head"]


def test_search_matches_parts_of_words():
    places = []
    run.search(["killer invoked", "Killer\u00a0invoked", "Ｋｉｌｌｅｒ invoked"], "invok", places.append)
    assert places[0] == "3 matching places"
    assert [place.split(":")[0] for place in places[1:]] == ["Line 1", "Line 2", "Line 3"]


def test_append_without_a_draft():
    ui, shown = terminal(":append", ":no-fact")
    assert run.mark("Status: 503 Service", ui) == {"answer": "no fact"}
    prompt, message, *_ = shown.getvalue().splitlines()[1:]
    assert ":append" in prompt
    assert "no draft" in message.lower()
    assert "Next line" not in shown.getvalue()


def test_continuation_prompt_and_draft_edit():
    ui, shown = terminal("Status: 503 Service", "", "n", ":append", "Unavailable now", "", "y")
    assert run.mark("Status: 503 Service\nUnavailable now", ui) == {
        "answer": "fact", "passage": "Status: 503 Service\nUnavailable now",
    }
    assert "end with an empty line" in shown.getvalue()
    assert "Draft passage\nStatus: 503 Service" in shown.getvalue()
    assert "Next line (empty line ends the passage)" in shown.getvalue()


def test_correction_does_not_inflate_resumed_forecast(tmp_path):
    class Case:
        def case(self, entry):
            return {}, 1, None, None, "Result"

    entries = [{"id": i, "chars": 6, "bytes": 6} for i in (1, 2)]
    ui, _ = terminal(":unknown", ":stop")
    run.view(Case(), entries, tmp_path, ui, clock=iter((0, 3, 3, 3)).__next__)
    ui, shown = terminal(":correct", ":no-fact", ":unknown", ":stop")
    run.view(Case(), entries, tmp_path, ui, clock=iter((0, 0, 0, 9, 9, 12)).__next__)
    assert "forecast 6.0 s for 2 cases" in shown.getvalue()
    assert "2/2 marked; used 15.0 s" in shown.getvalue()


def test_b_ignores_hidden_assistant_copy_after_result(tmp_path):
    from hermes_lcm.store import ensure_message_copy_table

    with closing(evidence_store()) as conn:
        original = evidence_row(conn, "assistant", "Copied words")
        call = evidence_row(conn, "assistant", calls=["id"])
        result = evidence_row(conn, "tool", call="id")
        copy = evidence_row(conn, "assistant", "Copied words")
        evidence_row(conn, "assistant", "New answer")
        ensure_message_copy_table(conn)
        conn.execute("INSERT INTO lcm_message_copy VALUES (?, 'hash', 'key', ?, 1)", (copy, original))
        cases = records.Cases(conn, [result], tmp_path)
        assert cases.evidence(cases.results[result][0], call)[1] == "New answer"


def test_result_leaves_ignore_deeper_nodes_with_message_sources(tmp_path):
    with closing(evidence_store()) as conn:
        call = evidence_row(conn, "assistant", calls=["id"])
        result = evidence_row(conn, "tool", call="id")
        for depth, summary in ((0, "Covering leaf"), (1, "Must not count")):
            conn.execute("INSERT INTO summary_nodes(depth, source_type, source_ids, summary) VALUES (?, ?, ?, ?)",
                         (depth, "messages", json.dumps([result]), summary))
        cases = records.Cases(conn, [result], tmp_path)
        assert cases.evidence(cases.results[result][0], call)[0] == ("Covering leaf",)


def test_covering_summaries_get_separate_marks(tmp_path):
    passage = "status ready"
    entries = [{"id": 2}]

    class Case:
        def case(self, entry):
            return {"session_id": "s"}, 1, None, None, passage

        def evidence(self, row, call_id):
            return ("No status ready seen.", "The system was prepared.", "Nothing else recorded."), ""

        def prior_facts(self, candidates, normalize_text, call_arguments):
            return set()

    with run.answer_log(tmp_path) as (file, _):
        run.append(file, {"id": 2, "answer": "fact", "passage": passage})
        # A previous version saved a single S mark for all three texts.
        run.append(file, {"id": 2, "arm": "S", "mark": "says it wrongly", "code_match": True})
    ui, shown = terminal("says it wrongly", "says it", ":stop")
    assert run.check(Case(), entries, tmp_path, ui).endswith("1 judgments pending")
    assert "No ⟦status ready⟧ seen." in shown.getvalue()
    assert "The system was prepared." in shown.getvalue()
    assert "| S (person found) | 1/1" in read.read_report(tmp_path, [2])
    ui, shown = terminal("does not say it")
    assert run.check(Case(), entries, tmp_path, ui).endswith("0 judgments pending")
    assert "Nothing else recorded." in shown.getvalue() and "system was prepared" not in shown.getvalue()
    assert load(tmp_path / "findings.json")["cases"][0]["S"] == "says it"
    with run.answer_log(tmp_path) as (file, log):
        assert [row["mark"] for row in log[2:]] == ["says it wrongly", "says it", "does not say it"]
        run.append(file, {"id": 2, "answer": "fact", "passage": passage, "correction": True})
    assert run.check(Case(), entries, tmp_path).endswith("3 judgments pending")


def test_inventory_counts_whitespace_wrapped_expand_ref(store, tmp_path):
    db, directory = store
    with closing(sqlite3.connect(db)) as conn, conn:
        row, raw = conn.execute("SELECT store_id, tool_calls FROM messages WHERE tool_calls LIKE '%expand-1%'").fetchone()
        calls = json.loads(raw)
        function = calls[0]["function"]
        args = json.loads(function["arguments"])
        args["externalized_ref"] = " \t" + args["externalized_ref"] + "\n "
        function["arguments"] = json.dumps(args)
        conn.execute("UPDATE messages SET tool_calls=? WHERE store_id=?", (json.dumps(calls), row))
    run.inventory(db, directory, tmp_path, records)
    assert load(tmp_path / "inventory.json")["opened"] == 1


def test_draw_excludes_fork_imported_before_parent(tmp_path):
    from hermes_lcm import claude_code_store as cc
    from hermes_lcm.config import LCMConfig
    from hermes_lcm.dag import SummaryDAG, SummaryNode

    def entry(session, uid, when, role, content):
        return {"sessionId": session, "uuid": uid, "timestamp": when, "type": role,
                "message": {"role": role, "content": content}}

    def transcript(session, entries):
        path = tmp_path / f"{session}.jsonl"
        path.write_text("".join(json.dumps(item) + "\n" for item in entries))
        return cc.Lineage(session, None, path)

    directory = tmp_path / "payloads"
    cfg = LCMConfig(large_output_externalization_path=str(directory))
    cc_home = tmp_path / "capture"
    db = cc.admit(cc_home, hermes_home=tmp_path / "isolated-home")
    old, new = "2026-11-01T00:00:00Z", "2026-11-01T02:00:00Z"
    original = entry("parent", "request", old, "user", "Copied request")
    fork = transcript("fork", [
        {**original, "sessionId": "fork"},
        entry("fork", "tool-use", new, "assistant", [{"type": "tool_use", "id": "tool_1",
              "name": "Read", "input": {"path": "sample.txt"}}]),
        entry("fork", "tool-answer", new, "user", [{"type": "tool_result", "tool_use_id": "tool_1",
              "content": "Generated output\n" * 900}]),
    ])
    with closing(cc.open_store(db, cc_home, cfg)) as captured:
        captured.update_metadata_json(cc.FORK_PREFIX + "fork", lambda _: {"started_at": 1793494800})
        assert cc.drain(captured, fork) == "drained"
        assert cc.drain(captured, transcript("parent", [original])) == "drained"
        conn = captured.connection
        if records.table_exists(conn, "session_lineage"):
            assert not conn.execute("SELECT 1 FROM session_lineage WHERE child_session_id='fork'").fetchone()
        result, = conn.execute("SELECT store_id FROM messages WHERE session_id='fork' AND role='tool'").fetchone()
    with closing(SummaryDAG(db)) as dag:
        dag.add_node(SummaryNode(session_id="fork", depth=0, summary="Covering leaf",
                                source_ids=[result], source_type="messages"))
    out = tmp_path / "draw"
    out.mkdir()
    run.draw(db, directory, out, records)
    assert [(row["id"], row["reason"]) for row in load(out / "draw.json")["rows"]] == [(result, "helper")]


def test_quarantine_text_is_used_for_prior_facts_and_b(tmp_path):
    from hermes_lcm.config import LCMConfig
    from hermes_lcm.ingest_protection import protect_message_for_ingest

    passage = "status ready"
    text = "Repeating answer.\n" * 4000 + passage
    cfg = LCMConfig(large_output_externalization_path=str(tmp_path))
    stub = protect_message_for_ingest({"role": "assistant", "content": text}, cfg,
                                     hermes_home=str(tmp_path), session_id="s")["content"]
    assert stub.startswith("[Externalized LCM ingest payload: assistant output quarantined;")
    with closing(evidence_store()) as conn:
        before = evidence_row(conn, "assistant", text)
        call = evidence_row(conn, "assistant", calls=["id"])
        result = evidence_row(conn, "tool", passage, call="id")
        after = evidence_row(conn, "assistant", text)
        cases = records.Cases(conn, [result], tmp_path)
        candidate = [("s", result, run.whole_words(passage))]
        for content in (text, stub):
            conn.execute("UPDATE messages SET content=? WHERE store_id IN (?, ?)", (content, before, after))
            assert cases.prior_facts(candidate, run.normalized, run.call_arguments) == {result}
            assert cases.evidence(cases.results[result][0], call)[1] == text
        payload_path = tmp_path / stub.rpartition("; ref=")[2].removesuffix("]")
        payload = load(payload_path)
        for field, wrong in (("role", "user"), ("session_id", "other"), ("kind", "ingest_payload")):
            payload_path.write_text(json.dumps({**payload, field: wrong}))
            assert cases.prior_facts(candidate, run.normalized, run.call_arguments) == set()
            assert cases.evidence(cases.results[result][0], call)[1] == stub


def test_inventory_refuses_to_replace_source_store(store):
    db, directory = store
    source = db.with_name("inventory.json")
    db.rename(source)
    before = snapshot(source.parent)
    with pytest.raises(RehearsalError, match="inventory.*source"):
        run.inventory(source, directory, source.parent, records)
    assert snapshot(source.parent) == before


def test_draw_can_retry_after_backup_failure(store, tmp_path, monkeypatch):
    db, directory = store
    out = tmp_path / "out"
    out.mkdir()

    def interrupted(source, dest, digest):
        dest.write_text("incomplete")
        dest.with_name(dest.name + "-journal").touch()
        raise sqlite3.OperationalError("injected failure while copying")

    with monkeypatch.context() as scoped:
        scoped.setattr(run, "backup", interrupted)
        with pytest.raises(sqlite3.OperationalError, match="while copying"):
            run.draw(db, directory, out, records)
    assert list(out.iterdir()) == []
    run.draw(db, directory, out, records)
    assert len(run.load_draw(out, records)) == 60
    assert stat.S_IMODE((out / COPY).stat().st_mode) == 0o600

    occupied = tmp_path / "occupied"
    occupied.mkdir()
    (occupied / COPY).write_bytes(b"existing private copy")
    before = snapshot(occupied)
    with pytest.raises((RehearsalError, FileExistsError)):
        run.draw(db, directory, occupied, records)
    assert snapshot(occupied) == before


@pytest.mark.parametrize(("arm", "head", "tail"), [
    ("A", 600, 300), ("E", 200, 700), ("L", 400, 1600),
    ("450+450", 450, 450), ("800+3200", 800, 3200), ("12000 head", 12000, 0),
])
def test_excerpt_cuts_respect_source_word_boundaries(arm, head, tail):
    passage = "status ready"
    text = " " * (head - len(passage)) + passage + "ing"
    text = text.ljust(12500) + passage
    text = text.ljust(19000)
    assert not run.grades(text, passage)[0][arm]
    assert run.grades(text.replace("readying", "ready   "), passage)[0][arm]
    if tail:
        prefix = text[:19000 - tail - 1]
        assert not run.grades(prefix + "x" + passage.ljust(tail), passage)[0][arm]
        assert run.grades(prefix + " " + passage.ljust(tail), passage)[0][arm]
        stitched = (" " * (head - len("status")) + "status").ljust(12500) + "status … ready"
        stitched = stitched.ljust(19000 - tail) + "ready".ljust(tail)
        assert not run.grades(stitched, "status … ready")[0][arm]


@pytest.mark.parametrize("first", ["view", "check"])
def test_cut_off_answer_tail_survives(drawn, capsys, first):
    out, directory, entries = drawn
    entries = entries[:2]
    path = out / run.ANSWERS
    marks = [{"id": entry["id"], "answer": "unknown"} for entry in entries]
    with run.answer_log(out) as (file, _):
        for mark in marks:
            run.append(file, mark)
    complete = path.read_bytes()
    fragment = b'{"id":3,"passage":"\xe4\xb8'
    with path.open("ab") as file:
        file.write(fragment)
    with source_store(out / COPY) as (conn, _):
        conn.row_factory = sqlite3.Row
        cases = records.Cases(conn, [e["id"] for e in entries], directory)
        ui, shown = terminal(":stop")
        if first == "view":
            run.view(cases, entries, out, ui)
            warning = shown.getvalue()
        else:
            assert run.check(cases, entries, out).startswith("2 checked")
            warning = capsys.readouterr().err
        assert "incomplete final" in warning
        assert path.read_bytes() == complete
        saved = [p for p in out.iterdir() if p.name.startswith(run.ANSWERS) and p != path]
        assert len(saved) == 1 and saved[0].read_bytes() == fragment
        assert stat.S_IMODE(saved[0].stat().st_mode) == 0o600
        ui, shown = terminal(":stop")
        run.view(cases, entries, out, ui)
        assert "2/2 marked" in shown.getvalue()
        assert "incomplete final" not in shown.getvalue()
        assert run.check(cases, entries, out).startswith("2 checked")
        assert not capsys.readouterr().err
    with run.answer_log(out) as (_, log):
        assert log == marks


def test_complete_answer_without_line_end_can_be_appended(tmp_path):
    path = tmp_path / run.ANSWERS
    first, second = {"id": 1, "answer": "unknown"}, {"id": 2, "answer": "no fact"}
    path.write_text(json.dumps(first), encoding="utf-8")
    path.chmod(0o600)
    with run.answer_log(tmp_path) as (file, log):
        assert log == [first]
        run.append(file, second)
    with run.answer_log(tmp_path) as (_, log):
        assert log == [first, second]
    assert list(tmp_path.iterdir()) == [path]


def test_broken_interior_answer_is_refused(tmp_path):
    path = tmp_path / run.ANSWERS
    original = b'{"id":1}\n{"broken":\n{"id":2}\n'
    path.write_bytes(original)
    path.chmod(0o600)
    with pytest.raises(RehearsalError, match="malformed private answer"), run.answer_log(tmp_path):
        pytest.fail("accepted malformed interior record")
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_flat_call_has_same_draw_eligibility(store):
    db, directory = store
    with closing(sqlite3.connect(db)) as conn:
        conn.row_factory = sqlite3.Row
        target = conn.execute("SELECT store_id FROM messages WHERE tool_call_id='synthetic-0' AND role='tool'").fetchone()[0]
        nested, *_ = records.scan(conn, directory, draw=True)
        call = conn.execute("SELECT store_id,tool_calls FROM messages WHERE tool_calls LIKE '%synthetic-0%'").fetchone()
        value = json.loads(call["tool_calls"])[0]
        conn.execute("UPDATE messages SET tool_calls=? WHERE store_id=?",
                     (json.dumps([{"id": value["id"], **value["function"]}]), call["store_id"]))
        flat, *_ = records.scan(conn, directory, draw=True)
        assert next(row for row in nested if row["id"] == target)["reason"] == "selected"
        assert flat == nested
        # The fixture contains a copied result after several new user turns.
        # Make it visible to exercise the scan's orphan matching boundary too.
        conn.execute("DELETE FROM lcm_message_copy")
        orphan = conn.execute("SELECT MAX(store_id) FROM messages WHERE tool_call_id='synthetic-0' AND role='tool'").fetchone()[0]
        rows, *_ = records.scan(conn, directory, draw=True)
        assert next(row for row in rows if row["id"] == orphan)["reason"] == "unmatched call"


def test_orphan_after_user_does_not_move_b_or_match(tmp_path):
    with closing(evidence_store()) as conn:
        call = evidence_row(conn, "assistant", calls=["job"])
        result = evidence_row(conn, "tool", call="job")
        evidence_row(conn, "assistant", "Words about first result")
        evidence_row(conn, "user", "New request")
        orphan = evidence_row(conn, "tool", call="job")
        evidence_row(conn, "assistant", "Words about new request")
        cases = records.Cases(conn, [result, orphan], tmp_path)
        assert cases.evidence(cases.results[result][0], call)[1] == "Words about first result"
        assert cases.results[orphan][1] == (None, None, None)
        # The same ID can belong to a real new call in a later turn.
        newer = evidence_row(conn, "assistant", calls=["job"])
        new_result = evidence_row(conn, "tool", call="job")
        cases = records.Cases(conn, [new_result], tmp_path)
        assert cases.results[new_result][1][0] == newer


def test_b_uses_visible_text_of_parts(tmp_path):
    with closing(evidence_store()) as conn:
        call = evidence_row(conn, "assistant", calls=["job"])
        result = evidence_row(conn, "tool", call="job")
        reply = "Status\nready\nFinal note"
        later = evidence_row(conn, "assistant", reply)
        cases = records.Cases(conn, [result], tmp_path)
        plain = cases.evidence(cases.results[result][0], call)[1]
        parts = [{"type": "text", "text": "Status\nready"},
                 {"type": "image", "url": "not visible text"},
                 {"type": "output_text", "text": "Final note"}]
        conn.execute("UPDATE messages SET content=? WHERE store_id=?", (json.dumps(parts), later))
        assert cases.evidence(cases.results[result][0], call)[1] == plain == reply
        assert run.judge_evidence(plain, run.whole_words("status ready"))[0]
        conn.execute("UPDATE messages SET content=? WHERE store_id=?", (json.dumps(parts[1:2]), later))
        assert cases.evidence(cases.results[result][0], call)[1] == ""


def test_only_judged_gains_count_outside_sb():
    data = series(0, e=6, long=6)
    for row, changes in zip(data["cases"], ({"S": "pending"}, {"B": "pending"},
            {"S": "says it", "S_pending": True}, {"B": "says it", "S": "pending"},
            {"S": "says it wrongly"}, {"B": "does not say it"})):
        row.update(changes)
    table = read.render(data, list(range(50)))
    assert "Open gains" in table
    assert "| E vs A | 6 | 0 | +12.0% | 0.03125 | 2 | 2 | +0.0 |" in table
    assert "| L vs A | 6 | 0 | +12.0% | 0.03125 | 2 | 2 | +10.0 |" in table
    assert table.count("NOT READABLE") == 3


def test_draw_can_retry_after_report_publication_failure(store, tmp_path, monkeypatch):
    db, directory = store
    out = tmp_path / "out"
    out.mkdir()
    real_link = os.link

    def obstruct_after_copy(source, destination):
        real_link(source, destination)
        if destination == out / COPY:
            (out / "draw.json").mkdir()

    with monkeypatch.context() as scoped:
        scoped.setattr(run.os, "link", obstruct_after_copy)
        with pytest.raises(OSError):
            run.draw(db, directory, out, records)
    assert not (out / COPY).exists()
    (out / "draw.json").rename(tmp_path / "obstruction")
    run.draw(db, directory, out, records)
    assert len(run.load_draw(out, records)) == 60
