"""Small offline checks for the exact-rerun instrument."""

import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from threading import BoundedSemaphore

import pytest

from bench.instruments.exact_rerun_rehearsal import read, run
from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError, backup, source_digest, source_store
from bench.instruments.history_card.run import load_cells


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    load_cells()
    from bench.instruments.exact_rerun_rehearsal.fixture import build
    from hermes_lcm.store import MessageStore

    directory = tmp_path_factory.mktemp("rehearsal")
    home = directory / "isolated"
    home.mkdir()
    source = directory / "fixture.sqlite3"
    build(source, str(home), rows=2, repeats=1)
    with closing(MessageStore(source, hermes_home=str(home))) as store:
        store.append("synthetic", {"role": "tool", "content": "Unmatched test tool output", "tool_call_id": "unmatched"})
    return home, source


@pytest.mark.parametrize("cut, enabled, busy, expected", [
    (True, False, False, ["capped"]),
    (True, True, False, ["capped", "ok"]),
    (False, True, False, ["ok"]),
    (True, True, True, ["capped", "ok"]),
])
def test_host_trigger_and_delivered_target(tiny, tmp_path, monkeypatch, cut, enabled, busy, expected):
    from bench.instruments.exact_rerun_rehearsal import recall
    from hermes_lcm import tools, vector_store
    from hermes_lcm.dag import SummaryDAG
    from hermes_lcm.store import MessageStore

    home, source = tiny
    target_query = "tag0aaa_42"
    db = tmp_path / "trigger.sqlite3"
    with source_store(source) as (_, file):
        checksum = source_digest(file)
    backup(source, db, checksum)
    with closing(MessageStore(db, hermes_home=str(home))) as store, closing(SummaryDAG(db)) as dag:
        target = store._conn.execute("SELECT store_id FROM messages WHERE content LIKE ?", ("%tag0aaa_42.%",)).fetchone()[0]
        config, stubs = recall.active_stubs(store._conn)
        engine = recall.host_engine(store, dag, replace(config, recall_exact_rerun_enabled=enabled), home)
        clock = 100.0
        attempts = 0
        real_fts = tools._lcm_recall_fts_arm

        def force_first_cut(*args, deadline, **kwargs):
            nonlocal clock, attempts
            attempts += 1
            if cut and attempts == 1:
                clock = deadline
                return [], {"timeout": True, "error": "synthetic-expiry"}
            return real_fts(*args, deadline=deadline, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(tools.time, "monotonic", lambda: clock)
            patch.setattr(vector_store, "_monotonic", lambda: clock)
            patch.setattr(tools, "_lcm_recall_fts_arm", force_first_cut)
            if busy:
                slots = BoundedSemaphore(1)
                slots.acquire()
                patch.setattr(tools, "_lcm_semantic_worker_slots", slots)
            with recall.observe(stubs):
                row = recall.call(engine, {"index": 1, "query": target_query, "targets": {target}},
                                  "on" if enabled else "off", 1)
        assert row["cut"] == cut
        assert row["fts_runs"] == expected
        assert bool(row["target_ranks"]) == (not cut or enabled)
        assert (read.SEMANTIC_BUSY in row["reasons"]) == busy
        if not busy:
            assert row["coverage"]["summary"] == "full"


def records():
    index = []
    for kind, count in read.QUOTAS.items():
        for band in read.BANDS:
            for _ in range(count):
                index.append({"index": len(index), "kind": kind, "band": band, "set": "D", "occurrences": 1, "target_count": 1})
    index.append({"index": len(index), "kind": "identifier", "band": "1", "set": "R", "occurrences": 1, "target_count": 1})
    modes = {}
    for mode in read.MODES:
        modes[mode] = [
            {"index": i, "arm": arm, "round": n, "cut": i < 30 and arm == "off",
             "target_ranks": [1] if arm == "on" and i < 30 else [],
             "seconds": 1.0, "timeout": False, "reasons": [],
             "fts_runs": ["ok"], "coverage": {"fts": "ok"}, "hits": 1}
            for i in range(len(index)) for arm in read.ARMS for n in read.ROUNDS
        ]
    return index, modes


@pytest.mark.parametrize("miss, text", [
    (None, "READY"),
    ("enough", "NOT READABLE (enough data"),
    ("help", "STAYS OPT-IN (Help)"),
    ("ci", "| Help | 33.3% | 66.7%; 95% CI [+0.0%"),
    ("harm", "STAYS OPT-IN (Harm)"),
    ("slow-cut", "STAYS OPT-IN (Time, cut queries (p95))"),
    ("slow-other", "STAYS OPT-IN (Time, other queries (median))"),
    ("busy", "STAYS OPT-IN (Four at once)"),
    ("timeout", "STAYS OPT-IN (Four at once)"),
])
def test_fixed_bars(miss, text):
    index, modes = records()
    for row in modes["serial"]:
        i, on = row["index"], row["arm"] == "on"
        if miss == "enough" and i == 29:
            row["cut"] = False
        if miss == "help" and on:
            row["target_ranks"] = [1] if i < 7 else []
        if miss == "ci" and i < 30:
            row["target_ranks"] = [1] if on == (i < 20) else []
        if miss == "harm" and not on and i == 30:
            row["target_ranks"] = [1]
        if miss == "slow-cut" and on and i < 30:
            row["seconds"] = 8.0
        if miss == "slow-other" and on and i >= 30:
            row["seconds"] = 1.051
    four_on = next(row for row in modes["four"] if row["arm"] == "on")
    if miss == "busy":
        four_on["reasons"] = ["full-text rerun skipped: workers busy"]
    if miss == "timeout":
        four_on["timeout"] = True
    report = read.render(index, modes, 8)
    assert text in report
    if miss == "ci":
        assert "STAYS OPT-IN (Help, Harm)" in report
    assert "works, hardly matters" in report


def test_cohort_uses_two_off_rounds_and_only_targets():
    index, modes = records()
    index[29]["target_count"] = 0
    for row in modes["serial"]:
        i, arm, n = row["index"], row["arm"], row["round"]
        if i == 29:
            row["target_ranks"] = []
        if i == 28 and n == 3:
            row["cut"] = False
        if i == 30:
            row["cut"] = arm == "on" or n == 1
        if i == 31:
            row["cut"] = arm == "on"
    report = read.render(index, modes, 8)
    assert "| Enough data | 29 |" in report
    assert "| Cut without targets (indices) | 1 (29) |" in report
    assert "| Help | 0.0% | 100.0%; 95% CI [+100.0%, +100.0%]" in report


def test_single_harm_round_and_equal_nonzero_concurrency():
    index, modes = records()
    modes["serial"][30 * 6]["target_ranks"] = [1]
    modes["four"][0]["reasons"] = [read.SEMANTIC_BUSY]
    modes["four"][3]["timeout"] = True
    assert "| Harm | — | 0 |" in read.render(index, modes, 8)
    assert "| Four at once | 1 | 1 | on ≤ off | PASS |" in read.render(index, modes, 8)


def test_reach_note_only_below_one_percent_and_short_bands_allowed():
    index, modes = records()
    index[0].update(set="R", occurrences=4)
    report = read.render(index, modes, 8)
    assert "| Reach R | 1/2 (50.0%) (5 occurrences)" in report
    assert "works, hardly matters" not in report
    assert "| D short bands | identifier 1: 49/50 |" in report
    assert report.endswith("READY\n")


def test_no_other_queries_is_unreadable():
    index, modes = records()
    for row in modes["serial"]:
        row["cut"] = True
    assert "NOT READABLE (other-query cohort" in read.render(index, modes, 8)


def test_fifty_ms_noise_floor():
    index, modes = records()
    for row in modes["serial"]:
        if row["index"] >= 30:
            row["seconds"] = 0.02 if row["arm"] == "on" else 0.001
    assert read.render(index, modes, 8).endswith("READY\n")


def test_five_percent_is_larger_than_fifty_ms():
    index, modes = records()
    for row in modes["serial"]:
        if row["index"] >= 30:
            row["seconds"] = 2.075 if row["arm"] == "on" else 2.0
    assert read.render(index, modes, 8).endswith("READY\n")


def test_socket_guard_stays_failed_after_swallowed_exception():
    test = """
import socket
from bench.instruments.exact_rerun_rehearsal.safety import NetworkBlocked, SocketGuard
guard = SocketGuard().install()
try:
    socket.socket()
except NetworkBlocked:
    pass
else:
    raise AssertionError
try:
    guard.check()
except NetworkBlocked:
    pass
else:
    raise AssertionError
"""
    subprocess.run([sys.executable, "-B", "-c", test], check=True, timeout=3)


@pytest.mark.parametrize("filename, field, value", [
    ("index.json", "unknown", 1),
    ("index.json", "private_query_42", 1),
    ("index.json", "hash", "private_query_42"),
    ("meta.json", "unresolved_tools", "1"),
    ("serial.jsonl", "coverage", {"fts": "auroral aaa headland"}),
    ("serial.jsonl", "reasons", ["full-text arm unavailable: private_query_42"]),
    ("serial.jsonl", "reasons", ["new reason"]),
    ("serial.jsonl", "busy_attempt", {"error": str(RuntimeError("synthetic exception details"))}),
    ("serial.jsonl", "hits", True),
])
def test_reader_rejects_unlisted_public_data(tmp_path, monkeypatch, capsys, filename, field, value):
    index = [{"index": 1, "set": "R", "hash": "a" * 64, "kind": "identifier",
              "band": "0", "target_count": 0, "occurrences": 1}]
    meta = {"recall_limit": 8.0, "test_run": False, "unresolved_tools": 1}
    modes = {mode: [
        {"index": 1, "arm": arm, "round": n, "seconds": 0.25, "cut": False,
         "fts_runs": ["ok"], "coverage": {"fts": "ok"}, "timeout": False,
         "reasons": [], "target_ranks": [], "hits": 0}
        for arm in read.ARMS for n in read.ROUNDS
    ] for mode in read.MODES}
    table = read.render(index, modes, **meta)
    row = {"index.json": index[0], "meta.json": meta, "serial.jsonl": modes["serial"][0]}[filename]
    row[field] = value
    (tmp_path / "index.json").write_text(run.encode(index))
    (tmp_path / "meta.json").write_text(run.encode(meta))
    for mode, rows in modes.items():
        (tmp_path / f"{mode}.jsonl").write_text("".join(map(run.encode, rows)))
    (tmp_path / "table.txt").write_text(table)
    (tmp_path / "DONE").touch()
    rule = Path(read.__file__).with_name("RULE.md")
    monkeypatch.setattr(sys, "argv", ["rehearsal", "read", "--out", str(tmp_path), "--rule", str(rule)])
    assert run.main() == 1
    captured = capsys.readouterr()
    location = {
        "unknown": "keys", "private_query_42": "keys", "coverage": "coverage.fts",
        "busy_attempt": "busy_attempt",
    }.get(field, field)
    assert filename in captured.err and location in captured.err
    assert captured.out == ""
    for text in ("private_query_42", "auroral aaa headland", "new reason", "synthetic exception details"):
        assert text not in captured.err


@pytest.mark.parametrize("query", ["0.25", "8.0", '"index"'])
def test_past_query_can_match_fixed_public_output(tiny, tmp_path, monkeypatch, query):
    from bench.instruments.exact_rerun_rehearsal import draw, recall
    from hermes_lcm.store import MessageStore

    home, source = tiny
    db = tmp_path / "past.sqlite3"
    with source_store(source) as (_, file):
        digest = source_digest(file)
    backup(source, db, digest)
    with closing(MessageStore(db, hermes_home=str(home))) as store:
        store.append("synthetic", {"role": "assistant", "tool_calls": [{
            "id": "past", "type": "function",
            "function": {"name": "lcm_recall", "arguments": json.dumps({"query": query})},
        }]})
    draw_queries = draw.draw_queries

    def select(conn, excluded):
        index, private, key = draw_queries(conn, excluded)
        i = next(i for i, row in enumerate(private) if query == row["query"])
        return [index[i]], [private[i]], key

    def exercise(_engines, queries, _guard):
        _, modes = records()
        return [(mode, [dict(row, index=queries[0]["index"], seconds=0.25) for row in rows[:6]])
                for mode, rows in modes.items()]

    monkeypatch.setattr(draw, "draw_queries", select)
    monkeypatch.setattr(recall, "exercise", exercise)
    out = tmp_path / "past"
    run.draw(db, out)
    guard = type("Guard", (), {"check": lambda _: None})()
    run.rehearse(db, out, home, guard, read.RULE_HASH)
    assert (out / "DONE").is_file()


def test_rule_hash_accepts_crlf(tmp_path):
    source = Path(read.__file__).with_name("RULE.md")
    rule = tmp_path / source.name
    rule.write_bytes(source.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    assert read.rule_hash(rule) == read.RULE_HASH
    with rule.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="rule hash mismatch"):
        read.rule_hash(rule)


def test_live_profile_refused(tmp_path):
    profile = tmp_path / "custom"
    profile.mkdir()
    (profile / "config.yaml").touch()
    db = profile / "fixture.sqlite3"
    db.touch()
    with pytest.raises(RehearsalError, match="live profile"), source_store(db):
        pytest.fail("live profile was opened")


def test_active_writer_refused(tmp_path):
    db = tmp_path / "rollback.sqlite3"
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("CREATE TABLE example(x)")
    script = """
import sqlite3, sys
conn = sqlite3.connect(sys.argv[1])
conn.execute("BEGIN IMMEDIATE")
print("locked", flush=True)
sys.stdin.read()
conn.close()
"""
    with subprocess.Popen([sys.executable, "-B", "-c", script, str(db)], text=True,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as writer:
        try:
            assert writer.stdout.readline() == "locked\n"
            with pytest.raises(RehearsalError, match="active SQLite writer"), source_store(db):
                pytest.fail("source with an active writer was opened")
        finally:
            writer.stdin.close()
            assert writer.wait(timeout=3) == 0


@pytest.mark.parametrize("invalid", [False, True])
def test_draw_and_run_leaves_original_bytes_unchanged(tiny, tmp_path, monkeypatch, invalid):
    from bench.instruments.exact_rerun_rehearsal import draw, recall

    class Offline:
        def check(self):
            pass

    home, source = tiny
    before = sha256(source.read_bytes()).hexdigest()
    with source_store(source) as (conn, _):
        index, private, key = draw.draw_queries(conn)
    assert len(index) == len(private)
    assert all(row["target_count"] >= 1 for row in index)
    assert all(row["kind"] in {"identifier", "quoted"} for row in index)
    monkeypatch.setattr(draw, "draw_queries", lambda _conn, _excluded: (index[:1], private[:1], key))
    out = tmp_path / "run"
    run.draw(source, out)
    assert os.stat(out / run.PRIVATE).st_mode & 0o777 == 0o600
    if invalid:
        exercise = recall.exercise
        private_text = str(RuntimeError("synthetic exception details"))

        def inject_exception(*args):
            for mode, rows in exercise(*args):
                rows[0]["reasons"] = [private_text]
                yield mode, rows

        monkeypatch.setattr(recall, "exercise", inject_exception)
        with pytest.raises(RehearsalError, match=r"serial\.jsonl field .*reasons") as error:
            run.rehearse(source, out, home, Offline(), read.RULE_HASH)
        assert private_text not in str(error.value)
        assert all(not (out / name).exists() for name in ("meta.json", "serial.jsonl", "four.jsonl", "table.txt", "DONE"))
        assert before == sha256(source.read_bytes()).hexdigest()
        return
    run.rehearse(source, out, home, Offline(), read.RULE_HASH)
    assert before == sha256(source.read_bytes()).hexdigest()
    assert (out / "DONE").is_file()
    for mode in read.MODES:
        rows = [json.loads(line) for line in (out / f"{mode}.jsonl").read_text().splitlines()]
        assert len(rows) == 6
        assert [row["arm"] for row in rows] == ["off", "on", "on", "off", "off", "on"]
        assert all(row["target_ranks"] for row in rows)
    table = (out / "table.txt").read_text()
    assert "NOT READABLE" in table
    assert "Unnamed, unmatched tool results: 1" in table


@pytest.mark.parametrize("name_key", ["tool_name", "name", None])
def test_target_excludes_past_recall_echo(tmp_path, name_key):
    load_cells()
    from bench.instruments.exact_rerun_rehearsal.draw import draw_queries, literal_targets
    from hermes_lcm.store import MessageStore

    with closing(MessageStore(tmp_path / "echo.sqlite3", hermes_home=str(tmp_path))) as store:
        query = "missing_42"
        result = {"role": "tool", "content": json.dumps({"query": query, "hits": []}), "tool_call_id": "echo"}
        if name_key:
            result[name_key] = "lcm_recall"
        store.append_batch("synthetic", [
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": "echo", "type": "function",
                "function": {"name": "lcm_recall", "arguments": json.dumps({"query": query})},
            }]},
            result,
        ], source="chat")
        assert literal_targets(store._conn, [query]) == {query: []}
        store.append("synthetic", {"role": "assistant", "content": "", "tool_calls": [{
            "id": "echo-two", "type": "function",
            "function": {"name": "lcm_recall", "arguments": json.dumps({"query": "MISSING__42"})},
        }]})
        index, _, _ = draw_queries(store._conn)
        assert [(row["occurrences"], row["target_count"]) for row in index if row["set"] == "R"] == [(2, 0)]


def test_unresolved_tool_is_excluded_but_resolved_external_tool_is_a_target(tmp_path):
    load_cells()
    from bench.instruments.exact_rerun_rehearsal.draw import literal_targets
    from hermes_lcm.store import MessageStore

    query = "external_42"
    result = {"role": "tool", "tool_call_id": "reused", "content": query}
    with closing(MessageStore(tmp_path / "external.sqlite3", hermes_home=str(tmp_path))) as store:
        store.append("synthetic", {"role": "assistant", "content": "", "tool_calls": [
            {"id": "reused", "type": "function", "function": {"name": "external_search", "arguments": "{}"}},
        ]})
        target = store.append("synthetic", result)
        store.append("another-session", result)
        assert literal_targets(store._conn, [query]) == {query: [target]}


@pytest.mark.parametrize("calls, unresolved", [("not json", True), ("null", True), ('["text"]', True), ("[]", False)])
def test_reused_call_id_after_damaged_assistant_row(tmp_path, calls, unresolved):
    load_cells()
    from bench.instruments.exact_rerun_rehearsal.draw import literal_targets, unnamed_tool_exclusions
    from hermes_lcm.store import MessageStore

    query = "legacy_42"
    tool_calls = [{"id": "reused", "function": {"name": "external_search", "arguments": "{}"}}]
    result = {"role": "tool", "tool_call_id": "reused", "content": query}
    with closing(MessageStore(tmp_path / "reused.sqlite3", hermes_home=str(tmp_path))) as store:
        store.append("synthetic", {"role": "assistant", "tool_calls": tool_calls})
        before = store.append("synthetic", result)
        intervening = store.append("synthetic", {"role": "assistant", "content": "intervening row"})
        after = store.append("synthetic", result)
        store.append("synthetic", {"role": "assistant", "tool_calls": tool_calls})
        resolved_again = store.append("synthetic", result)
        store._conn.execute("UPDATE messages SET tool_calls=? WHERE store_id=?", (calls, intervening))
        assert unnamed_tool_exclusions(store._conn) == ({after} if unresolved else set(), int(unresolved))
        targets = [before, resolved_again] if unresolved else [before, after, resolved_again]
        assert literal_targets(store._conn, [query]) == {query: targets}


def test_target_matches_all_quoted_phrases_case_insensitively(tmp_path):
    load_cells()
    from bench.instruments.exact_rerun_rehearsal.draw import literal_targets
    from hermes_lcm.store import MessageStore

    query = 'deploy "Alpha Beta" "Gamma Delta"'
    with closing(MessageStore(tmp_path / "phrases.sqlite3", hermes_home=str(tmp_path))) as store:
        target = store.append("synthetic", {"role": "user", "content": "gamma delta, then ALPHA BETA"})
        store.append("synthetic", {"role": "user", "content": "alpha beta alone"})
        assert literal_targets(store._conn, [query]) == {query: [target]}


def test_search_equivalence_and_keyed_index(tiny):
    from hmac import digest

    from bench.instruments.exact_rerun_rehearsal.draw import draw_queries, search_key

    _, source = tiny
    with source_store(source) as (conn, _):
        public, private, key = draw_queries(conn)
        again, _, other_key = draw_queries(conn)
    assert again[0]["hash"] != public[0]["hash"]
    assert other_key != key
    assert public[0]["hash"] == digest(bytes.fromhex(key), private[0]["query"].encode(), "sha256").hex()
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.execute("CREATE VIRTUAL TABLE words USING fts5(text, tokenize='porter unicode61')")
        conn.execute("CREATE VIRTUAL TABLE terms USING fts5vocab(words, instance)")
        assert search_key(conn, "INVENTORY__2041_x9", "identifier") == search_key(
            conn, "inventory_2041_x9", "identifier"
        )
        assert search_key(conn, '"Running dogs" travel', "quoted") == search_key(
            conn, 'travel "running dog"', "quoted"
        )


def test_nonready_index_stops_before_open(tiny, tmp_path):
    home, source = tiny
    db = tmp_path / "nonready.sqlite3"
    with source_store(source) as (conn, _), closing(sqlite3.connect(db)) as copied:
        conn.backup(copied)
        copied.execute("UPDATE metadata SET value='backfilling' WHERE key='fts_stem_state'")
        copied.commit()
    out = tmp_path / "nonready-run"
    run.draw(db, out)
    with pytest.raises(RehearsalError, match="NOT READABLE.*sqlite3.*fts_stem_state"):
        run.rehearse(db, out, home, None, read.RULE_HASH)
    assert not (out / "DONE").exists()


def test_index_rechecked_after_open(tiny, tmp_path, monkeypatch):
    from bench.instruments.exact_rerun_rehearsal import recall

    home, source = tiny
    db = tmp_path / "missing-trigger.sqlite3"
    state_sql = "SELECT value FROM metadata WHERE key='fts_stem_state'"
    with source_store(source) as (conn, _), closing(sqlite3.connect(db)) as copied:
        conn.backup(copied)
        copied.execute("DROP TRIGGER msg_fts_stem_insert")
        assert copied.execute(state_sql).fetchone() == ("ready",)
    out = tmp_path / "run"
    run.draw(db, out)

    def reached_setup(conn):
        assert conn.execute(state_sql).fetchone() == ("backfilling",)
        pytest.fail("recall setup reached with a backfilling index")

    monkeypatch.setattr(recall, "active_stubs", reached_setup)
    with pytest.raises(RehearsalError, match="NOT READABLE.*sqlite3.*fts_stem_state"):
        run.rehearse(db, out, home, None, read.RULE_HASH)
    assert not (out / "DONE").exists()


def test_lowered_limit_run_and_read_label_ready_as_test(tiny, tmp_path, monkeypatch, capsys):
    from bench.instruments.exact_rerun_rehearsal import draw, recall

    home, source = tiny
    index, modes = records()
    index = index[:31]
    for i, row in enumerate(index):
        row["hash"] = sha256(str(i).encode()).hexdigest()
    for mode, rows in modes.items():
        modes[mode] = [dict(row, seconds=0.1) for row in rows if row["index"] < len(index)]
    first = modes["serial"][0]
    first["busy_attempt"] = dict(first, reasons=[read.SEMANTIC_BUSY])
    monkeypatch.setattr(draw, "draw_queries", lambda _conn, _excluded: (index, [], ""))
    monkeypatch.setattr(recall, "exercise", lambda *_args: modes.items())
    guard = type("Guard", (), {"check": lambda _: None})()
    out = tmp_path / "run"
    run.draw(source, out)
    run.rehearse(source, out, home, guard, read.RULE_HASH, test_limit=0.35)
    monkeypatch.setattr(read, "rule_hash", lambda _path: read.RULE_HASH)
    monkeypatch.setattr(sys, "argv", ["rehearsal", "read", "--out", str(out), "--rule", "unused"])
    assert run.main() == 0
    table = (out / "table.txt").read_text()
    assert capsys.readouterr().out == table
    assert table.startswith("TEST Exact-search rerun rehearsal\n")
    assert table.endswith("\nTEST READY\n")

    for changed in (table.replace("READY", "MISS").encode(), table.encode().replace(b"\n", b"\r\n")):
        (out / "table.txt").write_bytes(changed)
        assert run.main() == 1
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "table.txt" in captured.err

    # Older lowered-limit runs carried only the limit and printed plain READY.
    (out / "meta.json").write_text(json.dumps({"recall_limit": 0.35}))
    (out / "table.txt").write_text(table.replace("TEST ", ""))
    assert run.main() != 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "meta.json field root has unexpected or missing keys" in captured.err


def test_exercise_drains_blocks_discards_warmup_and_retries_busy(monkeypatch):
    load_cells()
    from bench.instruments.exact_rerun_rehearsal import recall

    events = []
    busy = iter([True, False])

    def invoke(engine, query, arm, round_no):
        events.append((arm, round_no))
        reasons = [read.SEMANTIC_BUSY] if arm == "off" and round_no == 1 and next(busy, False) else []
        return {"reasons": reasons}

    monkeypatch.setattr(recall, "call", invoke)
    monkeypatch.setattr(recall, "wait_idle", lambda: events.append("drain"))
    guard = type("Guard", (), {"check": lambda _: None})()
    runs = dict(recall.exercise(dict.fromkeys(read.ARMS), [1], guard))
    assert events[:7] == ["drain", ("off", 0), "drain", ("off", 1), "drain", ("off", 1), "drain"]
    assert events.count("drain") == 14
    assert all(len(runs[mode]) == 6 for mode in read.MODES)
    assert runs["serial"][0]["busy_attempt"]["reasons"] == [read.SEMANTIC_BUSY]


@pytest.mark.parametrize("damaged", ["", "not json", "null", "{}", "7", '["text"]'])
def test_draw_skips_damaged_tool_calls(tmp_path, damaged):
    load_cells()
    from bench.instruments.exact_rerun_rehearsal.draw import draw_queries
    from hermes_lcm.store import MessageStore

    with closing(MessageStore(tmp_path / "damaged.sqlite3", hermes_home=str(tmp_path))) as store:
        ids = store.append_batch("synthetic", [
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": f"call-{n}", "type": "function",
                "function": {"name": "lcm_recall", "arguments": json.dumps({"query": f"order_{n}"})},
            }]} for n in (1, 2)
        ], source="chat")
        store._conn.execute("UPDATE messages SET tool_calls=? WHERE store_id=?", (damaged, ids[0]))
        store._conn.commit()
        index, _, _ = draw_queries(store._conn)
        assert sum(row["occurrences"] for row in index if row["set"] == "R") == 1


def test_draw_canonicalizes_a_surrogate_in_a_past_query(tmp_path):
    load_cells()
    from bench.instruments.exact_rerun_rehearsal.draw import draw_queries
    from hermes_lcm.store import MessageStore

    with closing(MessageStore(tmp_path / "surrogate.sqlite3", hermes_home=str(tmp_path))) as store:
        old_query = '"surrogate \ud800 needle"'
        query = '"surrogate \ufffd needle"'
        target = store.append("synthetic", {"role": "user", "content": query})
        assistant = store.append("synthetic", {"role": "assistant", "content": "older tool call"})
        calls = [{"function": {"name": "lcm_recall", "arguments": json.dumps({"query": old_query})}}]
        store._conn.execute("UPDATE messages SET tool_calls=? WHERE store_id=?", (json.dumps(calls), assistant))
        index, private, _ = draw_queries(store._conn)
        assert index[0]["set"] == "R"
        assert private[0] == {"index": 1, "query": query, "targets": [target]}


def test_targets_belong_to_the_spelling_that_is_run(tmp_path):
    load_cells()
    from bench.instruments.exact_rerun_rehearsal.draw import draw_queries
    from hermes_lcm.store import MessageStore

    with closing(MessageStore(tmp_path / "spelling.sqlite3", hermes_home=str(tmp_path))) as store:
        store.append("synthetic", {"role": "user", "content": "one running dog here"})
        store.append_batch("synthetic", [{"role": "assistant", "content": "", "tool_calls": [{
            "id": f"call-{n}", "type": "function",
            "function": {"name": "lcm_recall", "arguments": json.dumps({"query": query})},
        }]} for n, query in enumerate(('"running dogs"', '"running dog"'))], source="chat")
        index, private, _ = draw_queries(store._conn)
        rows = [(row["occurrences"], row["target_count"]) for row in index if row["set"] == "R"]
        assert rows == [(2, 0)] and private[0]["query"] == '"running dogs"'


def test_an_identifier_and_its_words_in_quotes_are_two_queries(tmp_path):
    load_cells()
    from bench.instruments.exact_rerun_rehearsal.draw import draw_queries
    from hermes_lcm.store import MessageStore

    with closing(MessageStore(tmp_path / "kinds.sqlite3", hermes_home=str(tmp_path))) as store:
        store.append_batch("synthetic", [{"role": "assistant", "content": "", "tool_calls": [{
            "id": f"call-{n}", "type": "function",
            "function": {"name": "lcm_recall", "arguments": json.dumps({"query": query})},
        }]} for n, query in enumerate(("inventory_2041_x9", '"inventory 2041 x9"'))], source="chat")
        index, _, _ = draw_queries(store._conn)
        assert sorted(row["kind"] for row in index if row["set"] == "R") == ["identifier", "quoted"]
