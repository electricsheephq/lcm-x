"""Small offline checks for the exact-rerun instrument."""

import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from dataclasses import replace
from hashlib import sha256

import pytest

from bench.instruments.exact_rerun_rehearsal import read, run
from bench.instruments.exact_rerun_rehearsal.safety import (
    RehearsalError, backup, leak_check, source_digest, source_store,
)
from bench.instruments.history_card.run import load_cells


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    load_cells()
    from bench.instruments.exact_rerun_rehearsal.fixture import build

    directory = tmp_path_factory.mktemp("rehearsal")
    home = directory / "isolated"
    home.mkdir()
    source = directory / "fixture.sqlite3"
    build(source, str(home), rows=2, repeats=1)
    return home, source


@pytest.mark.parametrize("cut, enabled, expected", [
    (True, False, ["capped"]),
    (True, True, ["capped", "ok"]),
    (False, True, ["ok"]),
])
def test_host_trigger_and_delivered_target(tiny, tmp_path, monkeypatch, cut, enabled, expected):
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
            with recall.observe(stubs):
                row = recall.call(engine, {"index": 1, "query": target_query, "targets": {target}},
                                  "on" if enabled else "off", 1)
        assert row["cut"] == cut
        assert row["fts_runs"] == expected
        assert bool(row["target_ranks"]) == (not cut or enabled)
        assert row["coverage"]["summary"] == "full"


def records():
    index = []
    for kind, count in read.QUOTAS.items():
        for band in read.BANDS:
            for _ in range(count):
                index.append({"index": len(index), "kind": kind, "band": band, "set": "D"})
    index.append({"index": len(index), "kind": "identifier", "band": "1", "set": "R"})
    modes = {}
    for mode in read.MODES:
        modes[mode] = [
            {"index": i, "arm": arm, "round": n, "cut": i < 30 and arm == "off",
             "target_ranks": [1] if arm == "on" and i < 30 else [],
             "seconds": 1.0, "timeout": False, "reasons": []}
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
            row["seconds"] = 1.05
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


def test_leak_check_refuses_query_and_middle_of_message():
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.execute("CREATE TABLE messages(content TEXT)")
        conn.execute("INSERT INTO messages VALUES (?)", ("prefix a planted distinctive string suffix",))
        leak_check(conn, ["a_query_42"], ['{"kind":"identifier"}'])
        with pytest.raises(RehearsalError, match="query leak"):
            leak_check(conn, ["a_query_42"], ['{"value":"a_query_42"}'])
        with pytest.raises(RehearsalError, match="stored-message leak"):
            leak_check(conn, [], ["new planted distinctive string end"])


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


def test_draw_and_run_leaves_original_bytes_unchanged(tiny, tmp_path, monkeypatch):
    from bench.instruments.exact_rerun_rehearsal import draw

    class Offline:
        def check(self):
            pass

    home, source = tiny
    before = sha256(source.read_bytes()).hexdigest()
    with source_store(source) as (conn, _):
        index, private = draw.draw_queries(conn)
    assert len(index) == len(private) == 333
    assert all(row["target_count"] >= 1 for row in index)
    assert all(row["kind"] in {"identifier", "quoted"} for row in index)
    monkeypatch.setattr(draw, "draw_queries", lambda _conn: (index[-1:], private[-1:]))
    out = tmp_path / "run"
    run.draw(source, out)
    assert os.stat(out / run.PRIVATE).st_mode & 0o777 == 0o600
    run.rehearse(source, out, home, Offline(), read.RULE_HASH)
    assert before == sha256(source.read_bytes()).hexdigest()
    assert (out / "DONE").is_file()
    for mode in read.MODES:
        rows = [json.loads(line) for line in (out / f"{mode}.jsonl").read_text().splitlines()]
        assert len(rows) == 6
        assert [row["arm"] for row in rows] == ["off", "on", "on", "off", "off", "on"]
        assert all(row["target_ranks"] for row in rows)
    assert "NOT READABLE" in (out / "table.txt").read_text()
