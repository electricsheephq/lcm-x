"""Offline proof of stage 1 (D2 and D3 of RULE.md) on generated stores."""

import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from contextlib import ExitStack, closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from bench.instruments.exact_rerun_rehearsal import read
from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError
from bench.instruments.memory_experiment import asof, check, fixture, run

REPO = Path(__file__).resolve().parents[4]
WORDS = list(fixture.MARKERS.values())


def generate(directory, stop):
    home = directory / "home"
    home.mkdir(parents=True)
    db = directory / "store.sqlite3"
    info = fixture.conversation(db, home, stop=stop)
    return db, home / asof.PAYLOADS, info


def snapshot(db):
    return [(str(path.relative_to(db.parent)), hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "")
            for path in sorted(db.parent.rglob("*"))]


def rows(db, sql, args=()):
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as conn:
        return conn.execute(sql, args).fetchall()


@pytest.fixture(scope="module")
def proof(tmp_path_factory):
    base = tmp_path_factory.mktemp("proof")
    a_db, a_payloads, a = generate(base / "stopped", stop=True)
    with closing(sqlite3.connect(a_db)) as conn:  # the replay stopped at T, closed as a snapshot would be
        assert conn.execute("PRAGMA journal_mode=DELETE").fetchone() == ("delete",)
    b_db, b_payloads, b = generate(base / "full", stop=False)
    assert (a["turn"], a["t_time"], a["nodes"]) == (b["turn"], b["t_time"], b["nodes"])
    before = snapshot(b_db)
    counts = asof.build(b_db, b_payloads, b["turn"], base / "rebuilt")
    view = base / "full-view.sqlite3"  # the full store in rollback mode, for the product reader's marker check
    with closing(sqlite3.connect(b_db.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as source, \
            closing(sqlite3.connect(view)) as copy:
        source.backup(copy)
        assert copy.execute("PRAGMA journal_mode=DELETE").fetchone() == ("delete",)
    c = base / "rebuilt"
    return SimpleNamespace(a=a_db, a_payloads=a_payloads, b=b_db, b_payloads=b_payloads, c=c / asof.STORE,
                           c_home=c / asof.HOME, c_payloads=c / asof.HOME / asof.PAYLOADS, folder=c, turn=b["turn"],
                           t_time=b["t_time"], nodes=b["nodes"], before=before, counts=counts, view=view)


def test_summaries_and_messages_match_the_stopped_replay(proof):
    node_sql = ("SELECT node_id, session_id, depth, summary, source_ids, source_type, created_at FROM summary_nodes "
                "ORDER BY node_id")
    stopped = {row[0]: row for row in rows(proof.a, node_sql)}
    rebuilt = {row[0]: row for row in rows(proof.c, node_sql)}
    assert stopped.keys() == rebuilt.keys()
    for node_id, row in stopped.items():
        if node_id == proof.nodes["fragment"]:
            # The named limit: a summary repaired after T has equal sources; its wording is today's.
            assert row[:3] + row[4:] == rebuilt[node_id][:3] + rebuilt[node_id][4:]
            assert row[3] != rebuilt[node_id][3] == fixture.REPAIRED
        else:
            assert row == rebuilt[node_id]
    assert rows(proof.a, "SELECT * FROM messages ORDER BY store_id") == rows(proof.c, "SELECT * FROM messages ORDER BY store_id")
    for sql in ("SELECT * FROM session_lineage ORDER BY child_session_id",
                "SELECT key, value FROM metadata WHERE key LIKE 'rotation%' ORDER BY key"):
        assert rows(proof.a, sql) == rows(proof.c, sql)


def test_summaries_that_moved_after_t_belong_to_the_case_session(proof):
    moved = [proof.nodes[name] for name in ("l0a", "l1a", "l2")]
    marks = ",".join("?" * len(moved))
    sql = f"SELECT DISTINCT session_id FROM summary_nodes WHERE node_id IN ({marks})"
    assert rows(proof.b, sql, moved) == [(fixture.MARKERS["late_session"],)]
    assert rows(proof.c, sql, moved) == rows(proof.a, sql, moved) == [("s2",)]
    assert proof.counts["summaries_moved"] == 7 and proof.counts["summaries_left_out"] == 5


def test_batch_stored_at_once_keeps_only_rows_before_the_turn(proof):
    batch = rows(proof.b, "SELECT store_id FROM messages WHERE ingested_at = ?", (proof.t_time,))
    assert [row[0] for row in batch] == [proof.turn - 1, proof.turn, proof.turn + 1]
    assert rows(proof.c, "SELECT max(store_id) FROM messages") == [(proof.turn - 1,)]


def call_all(db, home, t_time):
    from hermes_lcm.config import LCMConfig
    from hermes_lcm.mcp_reader import StoreReader

    reader = StoreReader(db, home, config=LCMConfig(database_path=str(db), embeddings_enabled=False), environ={})
    answers = []
    with patch("time.time", lambda: t_time):  # every "now" a tool or a ranking reads is T
        for name, arguments in CALLS:
            text, error = reader.call(name, dict(arguments))
            answer = json.loads(text)
            assert not error and answer.pop("reader")["read_only"] and answer.pop("store_uuid")
            answers.append(answer)
    return answers


def differences(left, right, path=""):
    if isinstance(left, dict) and isinstance(right, dict):
        return [d for key in sorted(left.keys() | right.keys())
                for d in differences(left.get(key), right.get(key), f"{path}.{key}")]
    if isinstance(left, list) and isinstance(right, list) and len(left) == len(right):
        return [d for i, (a, b) in enumerate(zip(left, right)) for d in differences(a, b, f"{path}[{i}]")]
    return [] if left == right else [path]


SCAN = {".externalized_scan.candidate_files", ".externalized_scan.discovery_files"}
CALLS = (  # A fixed set of calls through the product's read-only reader; the last one is on the repaired summary.
    ("lcm_grep", {"query": "ferry"}),
    ("lcm_grep", {"query": "pier", "session_id": "s2"}),
    ("lcm_grep", {"query": "bluefinch", "content_scope": "externalized"}),
    ("lcm_describe", {"node_id": 8}),
    ("lcm_describe", {"session_id": "s2"}),
    ("lcm_expand", {"node_id": 3}),
    ("lcm_recall", {"query": "ferry Lindholm"}),
    ("lcm_describe", {"node_id": 4}),
)
# Known differences: the stopped store's folder also holds a file no message before T names (D2 copies only named
# files), and the repaired summary carries today's wording, size and producer (the named limit).
KNOWN = (set(), SCAN | {".externalized_scan.rejected_session_mismatch"}, SCAN | {".externalized_scan.scanned_files"},
         set(), {".depths.d0.nodes[2].token_count", ".depths.d0.total_tokens"}, set(), set(),
         {".escalation_level", ".model", ".token_count"})


def test_tool_answers_match_the_stopped_replay(proof):
    stopped = call_all(proof.a, proof.a_payloads.parent, proof.t_time)
    rebuilt = call_all(proof.c, proof.c_home, proof.t_time)
    assert stopped[0]["total_results"] > 0 and stopped[6]["hits"]
    for (name, _), known, left, right in zip(CALLS, KNOWN, stopped, rebuilt):
        assert set(differences(left, right)) == known, name


def test_no_marker_word_in_rebuilt_store_and_each_in_full_store(proof):
    assert check.marker_hits(proof.c, proof.c_payloads, WORDS) == []
    for word in WORDS:
        assert check.marker_hits(proof.view, proof.b_payloads, [word]), word
    assert check.verify(proof.folder, WORDS) == []


def test_original_and_its_folder_unchanged(proof):
    assert snapshot(proof.b) == proof.before


def other_rule(name):
    """The rule of D2 taken out, one at a time."""
    kept = asof.candidates
    return {
        "MESSAGES": "WHERE ? > 0 ORDER BY s.store_id",
        "node_kept:created": lambda own, latest, newest, turn, t_time: newest < turn,
        "node_kept:sources": lambda own, latest, newest, turn, t_time: latest < t_time,
        "node_kept:children": lambda own, latest, newest, turn, t_time: own < t_time and newest < turn,
        "candidates": lambda index, turn: {path.name: [] for path in index.payloads.glob("*.json")} | kept(index, turn),
        "file_kept": lambda written, t_time: written is not None,
        "owner": lambda today, conversations, last, case: today,
        "link_kept": lambda child, parent, sessions: True,
        "LINEAGE": "(? IS NOT NULL)",
    }[name]


@pytest.mark.parametrize("rules, marker, problem", [
    (["MESSAGES"], "late_message", "a message from the turn or later"),
    (["MESSAGES"], "batch_after_turn", "a message from the turn or later"),
    (["node_kept:created"], "late_summary", "a summary created at T or later"),
    (["node_kept:sources"], "late_source", "a summary whose source is not kept"),
    (["node_kept:children"], "late_child", "a summary whose source is not kept"),
    (["candidates"], "unnamed_file", "a saved result no kept message names"),
    (["candidates", "file_kept"], "late_file", "a saved result written at T or later"),
    (["owner"], "late_session", "a summary in a session with no message before T"),
    (["link_kept"], "late_session", "a rotation link to a session with no message before T"),
    (["LINEAGE"], "late_link", "a link made at T or later"),
])
def test_each_rule_taken_out_lets_its_marker_in(proof, tmp_path, monkeypatch, rules, marker, problem):
    for rule in rules:
        monkeypatch.setattr(asof, rule.split(":")[0], other_rule(rule))
    asof.build(proof.b, proof.b_payloads, proof.turn, tmp_path / "c")
    store, payloads = tmp_path / "c" / asof.STORE, tmp_path / "c" / asof.HOME / asof.PAYLOADS
    assert check.marker_hits(store, payloads, [fixture.MARKERS[marker]])
    assert check.marker_hits(proof.c, proof.c_payloads, [fixture.MARKERS[marker]]) == []
    assert problem in check.verify(tmp_path / "c")  # verify alone, without words, sees the rule taken out


GC_WORD = "zqgcfilex"


def gc_store(directory, collected):
    """Two sessions each with a small tool result; after T the product's transcript collection writes one of them
    out to a saved result (a file written after T that a message from before T names)."""
    from hermes_lcm.externalize import build_transcript_gc_placeholder, maybe_externalize_payload

    home = directory / "home"
    home.mkdir(parents=True)
    db = directory / "store.sqlite3"
    tools = {}
    with fixture.Clock() as clock, ExitStack() as stack:
        w = fixture.Writer(db, home, clock, stack)
        for session in ("case", "other"):
            w.say(session, session, "user", "Fetch the tide table.")
            text = f"Tide table for {session}" + (f" {GC_WORD}." if session == collected else ".")
            tools[session] = w.tool(session, session, f"call-{session}", text)
        turn = w.say("case", "case", "user", "When is high tide?")
        clock.tick()
        saved = maybe_externalize_payload(f"Tide table for {collected} {GC_WORD}.", kind="tool_result",
                                          tool_call_id=f"call-{collected}", session_id=collected, config=w.cfg,
                                          hermes_home=w.home, force=True)
        placeholder = build_transcript_gc_placeholder({**saved["payload"], "ref": saved["path"].name})
        assert w.store.gc_externalized_tool_result(tools[collected], placeholder)
    return db, home / asof.PAYLOADS, turn


def test_saved_result_written_after_t_is_missing(tmp_path, monkeypatch):
    db, payloads, turn = gc_store(tmp_path / "case", "case")
    with pytest.raises(asof.LeftOut, match="saved result missing"):
        asof.build(db, payloads, turn, tmp_path / "c1")
    db, payloads, turn = gc_store(tmp_path / "other", "other")
    counts = asof.build(db, payloads, turn, tmp_path / "c2")
    assert (counts["payloads"], counts["payloads_missing_elsewhere"]) == (0, 1)
    assert check.verify(tmp_path / "c2", [GC_WORD]) == []
    monkeypatch.setattr(asof, "file_kept", other_rule("file_kept"))
    asof.build(db, payloads, turn, tmp_path / "c3")
    problems = check.verify(tmp_path / "c3", [GC_WORD])
    assert "a saved result written at T or later" in problems and "marker 0 in saved results" in problems


def write_cases(path, cases):
    path.write_text("".join(json.dumps({"expected": "nine", "holds": None, "kind": "no answer", **case}) + "\n"
                            for case in cases), encoding="utf-8")
    return path


def altered_copy(proof, tmp_path, sql, args=()):
    db = tmp_path / "copy.sqlite3"
    shutil.copyfile(proof.b, db)
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.execute(sql, args)
        conn.commit()
    return db


def test_every_reason(proof, tmp_path):
    turn = proof.turn
    cases = [{"turn": 99_999}, {"turn": turn - 1}, {"turn": turn, "kind": "old fact", "holds": turn + 1},
             {"turn": turn, "kind": "old fact", "holds": 16}, {"turn": turn}]
    record = run.asof(proof.b, proof.b_payloads, write_cases(tmp_path / "cases.jsonl", cases), tmp_path / "out")
    assert [entry.get("reason") for entry in record["cases"]] == [
        "turn not found", "the turn is not a person's message", "the answer's message is not before the turn",
        None, None]
    assert [moment["cases"] for moment in record["moments"]] == [[3, 4]]
    for name, sql, args, reason in (
            ("time", "UPDATE messages SET ingested_at = NULL WHERE store_id = ?", (turn,), "the turn has no store time"),
            ("tie", "UPDATE summary_nodes SET created_at = ? WHERE node_id = ?", (proof.t_time, proof.nodes["l0c"]),
             "a summary or saved result shares the turn's time"),
            ("table", "CREATE TABLE mystery AS SELECT 1 AS x", (), "unknown table with rows")):
        (tmp_path / name).mkdir()
        db = altered_copy(proof, tmp_path / name, sql, args)
        record = run.asof(db, proof.b_payloads, write_cases(tmp_path / name / "cases.jsonl", [{"turn": turn}]),
                          tmp_path / name / "out")
        assert [entry.get("reason") for entry in record["cases"]] == [reason] and not record["moments"]
    db, payloads, turn = gc_store(tmp_path / "gc", "case")
    record = run.asof(db, payloads, write_cases(tmp_path / "gc" / "cases.jsonl", [{"turn": turn}]), tmp_path / "gc" / "out")
    assert [entry.get("reason") for entry in record["cases"]] == ["saved result missing"]
    assert set(asof.REASONS) == {"turn not found", "the turn is not a person's message", "the turn has no store time",
                                 "the answer's message is not before the turn", "unknown table with rows",
                                 "a summary or saved result shares the turn's time", "saved result missing"}


def test_store_with_a_wal_beside_it_is_refused(proof, tmp_path):
    db = tmp_path / "copy.sqlite3"
    shutil.copyfile(proof.b, db)
    (tmp_path / "copy.sqlite3-wal").write_bytes(b"")
    with pytest.raises(RehearsalError, match="sidecars"):
        asof.build(db, proof.b_payloads, proof.turn, tmp_path / "c")
    assert not (tmp_path / "c").exists()


def test_rule_hash(tmp_path):
    rule = Path(run.__file__).with_name("RULE.md")
    copy = tmp_path / "RULE.md"
    copy.write_bytes(rule.read_bytes().replace(b"\n", b"\r\n"))
    assert run.rule_hash(rule) == run.rule_hash(copy) == run.RULE_HASH
    copy.write_bytes(rule.read_bytes() + b"\n")
    with pytest.raises(RehearsalError):
        run.rule_hash(copy)


def test_public_output_holds_no_content_and_no_network_is_used(proof, tmp_path):
    secret = ("zqquestionx", "zqexpectedx", "zqstalex")
    cases = write_cases(tmp_path / "cases.jsonl", [{"turn": proof.turn, "question": secret[0], "expected": secret[1],
                                                    "stale": secret[2]}])
    words = tmp_path / "words.txt"
    words.write_text("\n".join([*WORDS, *secret]), encoding="utf-8")
    home = tmp_path / "home"
    home.mkdir()
    env = {key: value for key, value in os.environ.items() if not key.startswith(("LCM_", "HERMES_", "HOME"))}
    env.update(HOME=str(home), HERMES_HOME=str(home))
    script = ("import socket, sys\nfrom bench.instruments.memory_experiment import run\ncode = run.main(sys.argv[1:])\n"
              "try:\n    socket.socket()\n    print('socket open')\nexcept Exception as error:\n"
              "    print(type(error).__name__)\nsys.exit(code)\n")
    out = tmp_path / "out"
    rule = Path(run.__file__).with_name("RULE.md")
    module = ["-m", "bench.instruments.memory_experiment.run"]  # the README's form
    for command, arguments in ((["-c", script], ["asof", "--store", proof.b, "--payloads", proof.b_payloads,
                                                 "--cases", cases, "--out", out, "--rule", rule]),
                               (module, ["verify", "--out", out, "--words", words])):
        done = subprocess.run([sys.executable, "-B", *command, *map(str, arguments)], cwd=REPO, env=env,
                              capture_output=True, text=True, timeout=120)
        assert done.returncode == 0, done.stderr
        assert command == module or done.stdout.splitlines()[-1] == "NetworkBlocked"
        assert not any(word in done.stdout + done.stderr for word in [*WORDS, *secret])
    assert "moment " + str(proof.turn) + ": ok" in done.stdout
    text = (out / run.RECORD_NAME).read_text(encoding="utf-8")
    assert not any(word in text for word in [*WORDS, *secret, "ferry", "Lindholm"])
    record = read.load_public(out / run.RECORD_NAME, run.RECORD)
    assert record["moments"][0]["messages"] == proof.turn - 1
    broken = json.loads(text)
    broken["cases"][0]["question"] = secret[0]
    (out / run.RECORD_NAME).write_text(json.dumps(broken), encoding="utf-8")
    with pytest.raises(RehearsalError, match="unexpected or missing keys"):
        read.load_public(out / run.RECORD_NAME, run.RECORD)


def test_store_shaped_like_a_real_one(proof, tmp_path):
    """The product's own creators add the lazily made and the dropped tables, with rows before and after T."""
    from hermes_lcm import db_bootstrap
    from hermes_lcm.message_copy import mark_copies
    from hermes_lcm.store import MessageStore, ensure_message_copy_table

    db, home = tmp_path / "real.sqlite3", tmp_path / "home"
    shutil.copyfile(proof.b, db)
    home.mkdir()
    with fixture.Clock(proof.t_time - 2) as clock, closing(MessageStore(
            db, ingest_protection_config=fixture.config(db), hermes_home=str(home))) as store:
        store.ensure_ingest_ledger()
        with store.atomic(immediate=True):
            ensure_message_copy_table(store.connection)
        mark_copies(store)
        for offset in (0, 10):  # one row of each before T, one after
            clock.tick(offset)
            store.add_message_relations([[(2 + offset, "reply_to", 1 + offset, 0, None)]])
            store.add_host_uid_bindings("lineage", [(3 + offset, f"uid-{offset}", "canonical", "test")])
        for ensure in (db_bootstrap.ensure_temporal_rollup_tables, db_bootstrap.ensure_embedding_tables,
                       db_bootstrap.ensure_chunk_tables, db_bootstrap.ensure_assertion_tables,
                       db_bootstrap.ensure_entity_tables):
            ensure(store.connection)
        store.connection.commit()
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("PRAGMA journal_mode=DELETE").fetchone() == ("delete",)
    source_tables = {name for (name,) in rows(db, "SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert {"message_relations", "host_uid_bindings", "lcm_message_copy", "ledger_meta", "lcm_rollups"} <= source_tables
    counts = asof.build(db, proof.b_payloads, proof.turn, tmp_path / "c")
    built = tmp_path / "c" / asof.STORE
    assert counts["relations"] == 2 + proof.turn - 1  # one relation, one binding, a copy marker per kept message
    tables = {name for (name,) in rows(built, "SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert not tables & (set(asof.DROP) - {"lcm_lifecycle_state"}) and not rows(built, "SELECT * FROM lcm_lifecycle_state")
    assert set(rows(db, "SELECT step_name FROM lcm_migration_state")) <= set(
        rows(built, "SELECT step_name FROM lcm_migration_state"))
    assert check.verify(tmp_path / "c", WORDS) == []
    assert call_all(built, tmp_path / "c" / asof.HOME, proof.t_time)[0]["total_results"] > 0
