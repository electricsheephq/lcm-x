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
        "selected": 60, "sample cap": 13, "LCM tool": 4, "helper": 3, "structured": 2,
        "no file": 2, "hidden copy": 1, "missing": 1, "small": 1,
    }
    assert all(row["chars"] > 12_000 for row in dra["rows"] if row["reason"] == "selected")
    assert "session" not in dra["rows"][0]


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
    base = "x" * 14000
    for end, seen in ((head, True), (head + 1, False)):
        text = base[:end - len(passage)] + passage + base[end:]
        assert run.grades(text, run.normalized(passage))[0][arm] is seen
    if tail:
        for begin, seen in ((len(base) - tail, True), (len(base) - tail - 1, False)):
            text = base[:begin] + passage + base[begin + len(passage):]
            assert run.grades(text, run.normalized(passage))[0][arm] is seen


def test_mark_search_normalization_and_refusal():
    text = "first\nsecond\nThe\t Value   is 42.\nthird\nfourth\nlast"
    ui, shown = terminal(":find Value", "x" * 201, "Value is 43.", "the value is 42.")
    assert run.mark(text + "\n" + "x" * 220, ui) == {"answer": "fact", "passage": "the value is 42."}
    assert "1 matching lines" in shown.getvalue()
    assert "1  first" in shown.getvalue() and "5  fourth" in shown.getvalue()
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


def test_prior_and_missing_summary_and_manual_marks(drawn):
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
                assert cases.prior_facts([(row["session_id"], row["store_id"], call_id,
                                           run.normalized(fixture.passage(i)))], run.normalized) == {row["store_id"]}
            if i == 5:
                assert cases.evidence(row, call_id)[0] is None
        with run.answer_log(out) as (file, _):
            for entry in entries:
                _, _, function, _, _ = cases.case(entry)
                i = json.loads(function["arguments"])["example"]
                run.append(file, {"id": entry["id"], "answer": "fact", "passage": fixture.passage(i)})
        assert "judgments pending" in run.check(cases, entries, out)
        provisional = load(out / "findings.json")["cases"]
        assert any(row["S"] == "pending" for row in provisional)
        assert any(row["S"] == "absent" for row in provisional)
        assert [row["B"] for row in provisional].count("prior") == 1
        assert [row["B"] for row in provisional].count("pending") == 1
        ui, shown = terminal("says it", "says it wrongly", "does not say it", ":stop")
        run.check(cases, entries, out, ui)
        assert "Marked passage" in shown.getvalue()
        next_ui, _ = terminal(*(["does not say it"] * 60))
        assert run.check(cases, entries, out, next_ui).endswith("0 judgments pending")
        findings = load(out / "findings.json")["cases"]
        assert {"says it", "says it wrongly", "does not say it"} <= {row["S"] for row in findings}
        assert fixture.CANARY not in (out / "findings.json").read_text()


def series(held, *, n=50, e=0, long=0, a=0, absent=0):
    return {"rule": read.RULE_HASH, "seconds": 0.0, "cases": [
        {"id": i, "answer": "fact", "S": "absent" if i < absent else "literal" if i < held else "does not say it",
         "B": "literal" if i < min(absent, held) else "absent",
         "tokens": {"A": 10, "E": 10, "L": 20},
         "excerpt": dict.fromkeys(read.EXCERPTS, False) | {"A": i < a, "E": i < e, "L": i < long}}
        for i in range(n)
    ]}


@pytest.mark.parametrize(("held", "n", "expected"), [
    (40, 50, "SURVIVES"), (31, 50, "OFTEN LOST"), (35, 50, "OPEN"), (39, 39, "NOT READABLE"),
])
def test_reading_branches(held, n, expected):
    result = read.render(series(held, n=n, absent=5), list(range(n)))
    assert f"S or B — {expected}" in result
    assert "No summary yet | 5/" in result
    assert result.count("NOT READABLE") == (3 if n < 40 else 0)


def test_paired_decision_needs_both_gates_and_only_proposes_if_lost():
    assert read.paired_p(10, 0) == 0.001953125
    assert read.paired_p(30, 20) == pytest.approx(.2026387511)
    assert read.paired_p(0, 0) == 1
    result = read.render(series(31, e=5, long=46, a=0, absent=5), list(range(50)))
    assert "E vs A — NOT SHOWN" in result
    assert "L vs A — BETTER" in result
    assert "| L vs A | 46 | 0 | +92.0% |" in result and "| 15 | +10.0 |" in result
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
