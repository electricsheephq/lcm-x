"""Offline proof of stage 1 (D2 and D3 of RULE.md) on generated stores."""

import hashlib
import json
import os
import shutil
import sqlite3
import stat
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
from tests.legacy_facts import add_assertion_tables, add_entity_tables

REPO = Path(__file__).resolve().parents[4]
WORDS = list(fixture.MARKERS.values())
SHAPES = {"handover": fixture.conversation, "continued": fixture.continued}
PROOFS = [("handover", "early"), ("handover", "batch"), ("continued", "turn")]


def snapshot(folder):
    return [(str(path.relative_to(folder)), hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "")
            for path in sorted(folder.rglob("*"))]


def rows(db, sql, args=()):
    with closing(sqlite3.connect(Path(db).resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as conn:
        return conn.execute(sql, args).fetchall()


def table_rows(db, table):
    """A table's rows; a table the product has not made yet holds none."""
    if not rows(db, "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)):
        return []
    return rows(db, f"SELECT * FROM {table} ORDER BY 1, 2")


def rollback_copy(source, target):
    """A copy in rollback-journal mode, for the product's read-only reader."""
    with closing(sqlite3.connect(Path(source).resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as conn, \
            closing(sqlite3.connect(target)) as copy:
        conn.backup(copy)
        assert copy.execute("PRAGMA journal_mode=DELETE").fetchone() == ("delete",)
    return target


@pytest.fixture(scope="module")
def stores(tmp_path_factory):
    """Each shape run to the end once; each of its turns stopped (the replay) and rebuilt, on first use."""
    base, cache = tmp_path_factory.mktemp("proof"), {}

    def get(shape, stop):
        if shape not in cache:
            folder = base / shape / "full"
            (folder / "home").mkdir(parents=True)
            info = SHAPES[shape](folder / "store.sqlite3", folder / "home")
            cache[shape] = SimpleNamespace(b=folder / "store.sqlite3", b_payloads=folder / "home" / asof.PAYLOADS,
                                           folder=folder, info=info, before=snapshot(folder),
                                           view=rollback_copy(folder / "store.sqlite3", base / f"{shape}-view.sqlite3"))
        if (shape, stop) not in cache:
            full, folder = cache[shape], base / shape / stop
            (folder / "home").mkdir(parents=True)
            stopped = SHAPES[shape](folder / "stopped.sqlite3", folder / "home", stop=stop)
            turn = full.info["turns"][stop]
            assert stopped["turn"] == turn and stopped["nodes"].items() <= full.info["nodes"].items()
            rollback_copy(folder / "stopped.sqlite3", folder / "a.sqlite3")
            counts = asof.build(full.b, full.b_payloads, turn, folder / "rebuilt")
            c = folder / "rebuilt"
            cache[shape, stop] = SimpleNamespace(
                **vars(full), shape=shape, stop=stop, a=folder / "a.sqlite3", a_payloads=folder / "home" / asof.PAYLOADS,
                a_home=folder / "home", c=c / asof.STORE, c_home=c / asof.HOME, c_payloads=c / asof.HOME / asof.PAYLOADS,
                rebuilt=c, turn=turn, t_time=full.info["times"][stop], nodes=full.info["nodes"], counts=counts)
        return cache[shape, stop]

    return get


@pytest.fixture(params=PROOFS, ids=["-".join(p) for p in PROOFS])
def proof(request, stores):
    return stores(*request.param)


@pytest.fixture
def main(stores):
    return stores("handover", "batch")


def test_every_field_of_every_summary_and_the_links_match_the_stopped_replay(proof):
    repaired = proof.nodes["fragment"] if proof.stop == "batch" else None
    stopped = {row[0]: row for row in rows(proof.a, "SELECT * FROM summary_nodes ORDER BY node_id")}
    rebuilt = {row[0]: row for row in rows(proof.c, "SELECT * FROM summary_nodes ORDER BY node_id")}
    names = [row[1] for row in rows(proof.a, "PRAGMA table_info(summary_nodes)")]
    assert stopped.keys() == rebuilt.keys() and stopped
    for node_id, row in stopped.items():
        changed = {names[i] for i, (a, c) in enumerate(zip(row, rebuilt[node_id])) if a != c}
        # The named limit: a summary repaired after T keeps its sources; its wording and size are today's.
        assert changed == ({"summary", "token_count"} if node_id == repaired else set()), node_id
    provenance = "SELECT * FROM summary_node_provenance ORDER BY node_id"
    assert [r for r in rows(proof.a, provenance) if r[0] != repaired] == \
        [r for r in rows(proof.c, provenance) if r[0] != repaired]
    if repaired is not None:
        stopped_prov = {r[0]: r for r in rows(proof.a, provenance)}
        rebuilt_prov = {r[0]: r for r in rows(proof.c, provenance)}
        full_prov = {r[0]: r for r in rows(proof.view, provenance)}
        names = [r[1] for r in rows(proof.a, "PRAGMA table_info(summary_node_provenance)")]
        at = names.index("created_at")
        assert rebuilt_prov[repaired][at] == stopped_prov[repaired][at]
        assert rebuilt_prov[repaired] == full_prov[repaired]
    for sql in ("SELECT * FROM messages ORDER BY store_id",
                "SELECT key, value FROM metadata WHERE key LIKE 'rotation%' ORDER BY key"):
        assert rows(proof.a, sql) == rows(proof.c, sql)
    for table in ("message_relations", "session_lineage", "host_uid_bindings", "lcm_message_copy"):
        assert table_rows(proof.a, table) == table_rows(proof.c, table)
    assert check.verify(proof.rebuilt, WORDS) == []


def test_saved_results_byte_for_byte(proof):
    stopped = {p.name: p.read_bytes() for p in proof.a_payloads.glob("*.json")}
    rebuilt = {p.name: p.read_bytes() for p in proof.c_payloads.glob("*.json")}
    assert rebuilt.items() <= stopped.items()
    for path in proof.c_payloads.glob("*.json"):  # copied with its file times
        assert path.stat().st_mtime_ns == (proof.b_payloads / path.name).stat().st_mtime_ns
    # The replay's folder also holds a file no message before T names; D2 copies only named files.
    assert all(fixture.MARKERS["unnamed_file"].encode() in stopped[name] for name in stopped.keys() - rebuilt.keys())


def test_owner_follows_handovers_back(stores):
    """A summary stays with its session unless a handover moved it."""
    early, batch, continued = stores("handover", "early"), stores("handover", "batch"), stores("continued", "turn")
    moved = [early.nodes[name] for name in ("l0a", "l0b", "l1a")]
    sql = f"SELECT DISTINCT session_id FROM summary_nodes WHERE node_id IN ({','.join('?' * len(moved))})"
    assert rows(batch.b, sql, moved) == [(fixture.MARKERS["late_session"],)]  # handed over twice since
    assert rows(early.c, sql, moved) == [("s1",)] and rows(batch.c, sql, moved) == [("s2",)]
    assert rows(early.c, "SELECT count(*) FROM messages WHERE conversation_id IS NULL OR conversation_id = ''") != [(0,)]
    sql = "SELECT node_id, session_id FROM summary_nodes ORDER BY node_id"
    assert rows(continued.c, sql) == rows(continued.a, sql) == [(continued.nodes["p0"], "p"), (continued.nodes["q0"], "q")]
    assert batch.counts["summaries_moved"] == 7


def test_every_row_left_out_is_counted(proof):
    """No loss without a count: what is kept and what is left out, by reason, add up to the source."""
    left = proof.counts["left_out"]
    total = {"messages": "SELECT count(*) FROM messages",
             "summaries": "SELECT (SELECT count(*) FROM summary_nodes) + (SELECT count(*) FROM summary_node_provenance "
                          "WHERE node_id NOT IN (SELECT node_id FROM summary_nodes))",
             "links": "SELECT count(*) FROM metadata WHERE key LIKE 'rotation_predecessor_session:%'"}
    for kind, sql in total.items():
        extra = len(table_rows(proof.view, "session_lineage")) if kind == "links" else 0
        assert proof.counts[kind] + sum(left[kind].values()) == rows(proof.view, sql)[0][0] + extra, kind
    relations = sum(len(table_rows(proof.view, table)) for table in asof.RELATIONS)
    assert proof.counts["relations"] + left["relations"][asof.RELATED] == relations
    assert proof.counts["payloads"] + sum(left["saved_results"].values()) == len(list(proof.b_payloads.glob("*.json")))
    if proof.stop == "batch":  # the backdated summaries: over a later source, or after a later lower-numbered one
        assert left["summaries"][asof.DISAGREE] == 3 and left["summaries"][asof.SOURCE] == 0


def test_batch_stored_at_once_keeps_only_rows_before_the_turn(main):
    batch = rows(main.b, "SELECT store_id FROM messages WHERE ingested_at = ?", (main.t_time,))
    assert [row[0] for row in batch] == [main.turn - 1, main.turn, main.turn + 1]
    assert rows(main.c, "SELECT max(store_id) FROM messages") == [(main.turn - 1,)]


CALLS = {
    "handover": (("lcm_grep", {"query": "ferry"}), ("lcm_grep", {"query": "pier", "session_id": "s2"}),
                 ("lcm_grep", {"query": "bluefinch", "content_scope": "externalized"}), ("lcm_describe", {"node_id": 3}),
                 ("lcm_describe", {"session_id": "s1"}), ("lcm_describe", {"session_id": "s2"}),
                 ("lcm_expand", {"node_id": 3}), ("lcm_recall", {"query": "ferry Lindholm"}),
                 ("lcm_load_session", {"session_id": "s1"}), ("lcm_load_session", {"session_id": "s2"}),
                 ("lcm_describe", {"node_id": 4})),
    "continued": (("lcm_grep", {"query": "beans"}), ("lcm_describe", {"session_id": "p"}),
                  ("lcm_describe", {"session_id": "q"}), ("lcm_load_session", {"session_id": "q"}),
                  ("lcm_load_session", {"session_id": "p"}), ("lcm_recall", {"query": "beans row"}),
                  ("lcm_expand", {"node_id": 1})),
}
SCAN = {".externalized_scan.candidate_files", ".externalized_scan.discovery_files"}
UNNAMED = {1: SCAN | {".externalized_scan.rejected_session_mismatch"}, 2: SCAN | {".externalized_scan.scanned_files"}}
# Known differences: the replay's folder also holds a file no message before T names (D2 copies only named files);
# the repaired summary carries today's wording, size and producer (the named limit); a replay that never saved a
# result has no folder, the rebuilt store an empty one.
KNOWN = {
    ("handover", "early"): UNNAMED,
    ("handover", "batch"): {**UNNAMED, 5: {".depths.d0.nodes[2].token_count", ".depths.d0.total_tokens"},
                            10: {".escalation_level", ".model", ".token_count"}},
    ("continued", "turn"): {0: {".externalized_scan"}},
}


def call_all(db, home, t_time, calls):
    from hermes_lcm.config import LCMConfig
    from hermes_lcm.mcp_reader import StoreReader

    reader = StoreReader(db, home, config=LCMConfig(database_path=str(db), embeddings_enabled=False), environ={})
    answers = []
    with patch("time.time", lambda: t_time):  # the Python clock at T; README lists the clocks this does not set
        for name, arguments in calls:
            text, error = reader.call(name, dict(arguments))
            answer = json.loads(text)
            assert answer.pop("reader")["read_only"] and answer.pop("store_uuid")
            answers.append((error, answer))
    return answers


def differences(left, right, path=""):
    if isinstance(left, dict) and isinstance(right, dict):
        return [d for key in sorted(left.keys() | right.keys())
                for d in differences(left.get(key), right.get(key), f"{path}.{key}")]
    if isinstance(left, list) and isinstance(right, list) and len(left) == len(right):
        return [d for i, (a, b) in enumerate(zip(left, right)) for d in differences(a, b, f"{path}[{i}]")]
    return [] if left == right else [path]


def test_tool_answers_match_the_stopped_replay(proof):
    calls = CALLS[proof.shape]
    stopped = call_all(proof.a, proof.a_home, proof.t_time, calls)
    rebuilt = call_all(proof.c, proof.c_home, proof.t_time, calls)
    assert stopped[0][1]["total_results"] > 0
    for i, ((name, _), left, right) in enumerate(zip(calls, stopped, rebuilt)):
        assert left[0] == right[0], name
        assert set(differences(left[1], right[1])) == KNOWN[proof.shape, proof.stop].get(i, set()), (i, name)


def test_no_marker_word_in_rebuilt_store_and_each_in_full_store(proof):
    assert check.marker_hits(proof.c, proof.c_payloads, WORDS) == []
    present = {int(hit.split()[1]) for hit in check.marker_hits(proof.view, proof.b_payloads, WORDS)}
    expected = {"late_message", "late_summary"} if proof.shape == "continued" else set(fixture.MARKERS)
    assert present == {WORDS.index(fixture.MARKERS[name]) for name in expected}


def test_original_and_its_folder_unchanged(proof):
    assert snapshot(proof.folder) == proof.before


def other_rule(name):
    """The rule of D2 taken out, one at a time."""
    kept = asof.candidates
    return {
        "MESSAGES:place": "WHERE ? > 0 AND s.store_id NOT IN temp.dropped ORDER BY s.store_id",
        "MESSAGES:time": "WHERE s.store_id < ? ORDER BY s.store_id",
        "MESSAGES:both": "WHERE ? > 0 ORDER BY s.store_id",
        "node_kept:order": lambda top, first, latest, newest, leaf, turn, t: latest < t and newest < turn and leaf <= t,
        "node_kept:created": lambda top, first, latest, newest, leaf, turn, t: newest < turn and leaf <= t,
        # The order rule also reads a summary's sources, so both go out together here.
        "node_kept:sources": lambda top, first, latest, newest, leaf, turn, t: latest < t,
        "candidates": lambda index, turn, cut: {p.name: [] for p in index.payloads.glob("*.json")} | kept(index, turn, cut),
        "file_kept": lambda written, cut: written is not None,
        "attached_when_stored": lambda written, namings: True,
        "owner": lambda today, links, present, fallback: today,
        "link_kept": lambda child, parent, sessions: True,
        "LINEAGE": "(? IS NOT NULL)",
    }[name]


@pytest.mark.parametrize("rules, marker, problem", [
    (["MESSAGES:place"], "batch_after_turn", "a message from T or later"),
    (["MESSAGES:both"], "late_message", "a message from T or later"),
    (["node_kept:order"], "clock_back", None),  # only the build sees the order of summaries
    (["node_kept:created"], "late_summary", "a summary created at T or later"),
    (["node_kept:created"], "late_child", "a summary created at T or later"),
    (["node_kept:sources"], "late_source", "a summary whose source is not kept"),
    (["candidates"], "unnamed_file", "a saved result no kept message names"),
    (["candidates", "file_kept"], "late_file", "a saved result written at T or later"),
    (["owner"], "late_session", "a summary in a session with no message before T"),
    (["link_kept"], "late_session", "a rotation link to a session with no message before T"),
    (["LINEAGE"], "late_link", "a link made at T or later"),
])
def test_each_rule_taken_out_lets_its_marker_in(main, tmp_path, monkeypatch, rules, marker, problem):
    for rule in rules:
        monkeypatch.setattr(asof, rule.split(":")[0], other_rule(rule))
    asof.build(main.b, main.b_payloads, main.turn, tmp_path / "c")
    store, payloads = tmp_path / "c" / asof.STORE, tmp_path / "c" / asof.HOME / asof.PAYLOADS
    assert check.marker_hits(store, payloads, [fixture.MARKERS[marker]])
    assert check.marker_hits(main.c, main.c_payloads, [fixture.MARKERS[marker]]) == []
    assert problem is None or problem in check.verify(tmp_path / "c")  # verify alone, without words


def small_store(directory):
    home = directory / "home"
    home.mkdir(parents=True)
    return directory / "store.sqlite3", home


def test_clock_set_back_after_t(tmp_path):
    """A row after the turn dated more than STEP before T: text written after T can carry a time before T, so the
    moment is left out with its own reason, and its cases with it (the single rollback)."""
    db, home = small_store(tmp_path / "s")
    with fixture.Clock() as clock, ExitStack() as stack:
        w = fixture.Writer(db, home, clock, stack)
        early = w.say("a", "a", "user", "ordinary text")
        turn = w.say("a", "a", "user", "cut")
        clock.tick(-10)
        late = w.say("a", "a", "assistant", "zqaftercutmessage")
        leaf = w.summarize("a", [early], "zqaftercutsummary")
        w.summarize("a", [leaf, late], "zqaftercutparent", depth=1, kind="nodes")
    with pytest.raises(asof.LeftOut, match=asof.CLOCK):
        asof.build(db, home / asof.PAYLOADS, turn, tmp_path / "c")
    assert not (tmp_path / "c").exists()
    record = run.asof(db, home / asof.PAYLOADS, write_cases(tmp_path / "cases.jsonl", [{"turn": turn}]), tmp_path / "out")
    assert [entry.get("reason") for entry in record["cases"]] == [asof.CLOCK] and not record["moments"]


@pytest.mark.parametrize("back", [6, 2])  # outside and inside STEP
def test_two_rollbacks(tmp_path, back):
    """A summary over a row after the turn, dated before T, is known to be later: no summary with a higher number
    counts as before T, even one over early rows and dated before T."""
    db, home = small_store(tmp_path / "s")
    with fixture.Clock() as clock, ExitStack() as stack:
        w = fixture.Writer(db, home, clock, stack)
        early = w.say("a", "a", "user", "early fact")
        clock.tick(20)
        turn = w.say("a", "a", "user", "cut")
        clock.tick(-back - 1)
        late = w.say("b", "b", "assistant", "late fact")
        clock.tick(-2)
        w.summarize("b", [late], "zqknownlate")
        w.summarize("a", [early], "zqafterwitness")
        clock.tick(20)
        w.say("b", "b", "assistant", "clock recovered")
    if back > asof.STEP:
        with pytest.raises(asof.LeftOut, match=asof.CLOCK):
            asof.build(db, home / asof.PAYLOADS, turn, tmp_path / "c")
        return
    counts = asof.build(db, home / asof.PAYLOADS, turn, tmp_path / "c")
    assert counts["summaries"] == 0 and counts["left_out"]["summaries"][asof.DISAGREE] == 2
    assert check.verify(tmp_path / "c", ["zqknownlate", "zqafterwitness"]) == []


IMPORT = ("CREATE TABLE lcm_imported_messages (import_id TEXT NOT NULL, source_message_id INTEGER NOT NULL, "
          "source_message_key TEXT, source_conversation_id INTEGER NOT NULL, source_session TEXT NOT NULL, "
          "target_store_id INTEGER NOT NULL, imported_at REAL NOT NULL, PRIMARY KEY (import_id, source_message_id))")
IMPORT_NODES = ("CREATE TABLE lcm_imported_summaries (import_id TEXT NOT NULL, source_summary_id TEXT NOT NULL, "
                "source_conversation_id INTEGER NOT NULL, source_session TEXT NOT NULL, target_node_id INTEGER NOT NULL, "
                "imported_at REAL NOT NULL, PRIMARY KEY (import_id, source_summary_id))")


def appended(main, directory, count, age, *, imported):
    """The shape the import script writes: old messages added after every row, each with its old date as its store
    time, and, for an import, its record with the time of the import."""
    db = altered_copy(main.b, directory, IMPORT)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute(IMPORT_NODES)
        now = conn.execute("SELECT max(ingested_at) FROM messages").fetchone()[0] + 100
        ids = []
        for i in range(count):
            ids.append(conn.execute(
                "INSERT INTO messages (session_id, source, conversation_id, role, content, timestamp, ingested_at) "
                "VALUES ('old', 'openclaw-lcm:old', 'old', 'user', ?, ?, ?)",
                (f"imported line {i}", main.t_time - age, main.t_time - age)).lastrowid)
            if imported:
                conn.execute("INSERT INTO lcm_imported_messages VALUES ('run', ?, ?, 1, 'old', ?, ?)",
                             (i, str(i), ids[-1], now))
        if imported:  # and an imported summary of them, with its old date
            node = conn.execute(
                "INSERT INTO summary_nodes (session_id, depth, summary, token_count, source_token_count, source_ids, "
                "source_type, created_at, earliest_at, latest_at, expand_hint) VALUES ('old', 0, 'imported summary', "
                "2, 2, ?, 'messages', ?, ?, ?, '')", (json.dumps(ids), main.t_time - age, main.t_time - age,
                                                      main.t_time - age)).lastrowid
            conn.execute("INSERT INTO lcm_imported_summaries VALUES ('run', 'n1', 1, 'old', ?, ?)", (node, now))
        turn = conn.execute("INSERT INTO messages (session_id, conversation_id, role, content, timestamp, ingested_at) "
                            "VALUES ('old', 'old', 'user', 'after the import', ?, ?)", (now + 1, now + 1)).lastrowid
    return db, turn


@pytest.mark.parametrize("count, age", [(1, 3600), (3, 365 * 86400)])
def test_imported_rows_are_judged_by_the_time_of_their_import(main, tmp_path, count, age):
    db, after = appended(main, tmp_path / "imported", count, age, imported=True)
    left = asof.build(db, main.b_payloads, main.turn, tmp_path / "c")["left_out"]["summaries"]
    assert left == {**main.counts["left_out"]["summaries"],
                    asof.AFTER: main.counts["left_out"]["summaries"][asof.AFTER] + 1}  # the imported summary
    built = tmp_path / "c" / asof.STORE
    for sql in ("SELECT * FROM summary_nodes ORDER BY node_id", "SELECT * FROM messages ORDER BY store_id",
                "SELECT * FROM session_lineage ORDER BY 1, 2", "SELECT * FROM metadata WHERE key LIKE 'rotation%'"):
        assert rows(built, sql) == rows(main.c, sql), sql
    assert snapshot(tmp_path / "c" / asof.HOME) == snapshot(main.c_home)
    counts = asof.build(db, main.b_payloads, after, tmp_path / "after")  # a moment after the import keeps them
    assert rows(tmp_path / "after" / asof.STORE, "SELECT count(*) FROM messages WHERE session_id = 'old'") == [(count,)]
    assert rows(tmp_path / "after" / asof.STORE, "SELECT count(*) FROM summary_nodes WHERE session_id = 'old'") == [(1,)]
    assert counts["left_out"]["messages"][asof.DISAGREE] == 0 and check.verify(tmp_path / "after") == []
    db, _ = appended(main, tmp_path / "plain", count, age, imported=False)
    with pytest.raises(asof.LeftOut, match=asof.CLOCK):  # the same rows, not imported: a clock set back
        asof.build(db, main.b_payloads, main.turn, tmp_path / "plain-c")


def test_imported_saved_result_uses_import_clock(tmp_path):
    db, home = small_store(tmp_path / "s")
    payloads = home / asof.PAYLOADS
    marker = "zqimportedresultx"
    with fixture.Clock() as clock, ExitStack() as stack:
        w = fixture.Writer(db, home, clock, stack)
        w.say("case", "case", "user", "Earlier fact")
        before = w.say("case", "case", "user", "Before import")
        result = w.tool("old", "old", "imported-call", (marker + " ") * 60)
        imported_at = clock.now
        node = w.summarize("old", [result], "Imported summary", level=1)
        node_at = clock.now
        after = w.say("case", "case", "user", "After import")
        after_time = clock.now
        with w.store.connection as conn:
            conn.execute(IMPORT)
            conn.execute(IMPORT_NODES)
            for store_id in (result - 1, result):
                conn.execute("UPDATE messages SET ingested_at = ?, timestamp = ? WHERE store_id = ?",
                             (imported_at - 3600, imported_at - 3600, store_id))
                conn.execute("INSERT INTO lcm_imported_messages VALUES ('run', ?, NULL, 1, 'old', ?, ?)",
                             (store_id, store_id, imported_at))
            conn.execute("UPDATE summary_nodes SET created_at = ? WHERE node_id = ?", (node_at - 3600, node))
            conn.execute("INSERT INTO lcm_imported_summaries VALUES ('run', 'n1', 1, 'old', ?, ?)",
                         (node, node_at))
    (saved,) = payloads.glob("*.json")
    assert json.loads(saved.read_bytes())["created_at"] == imported_at
    cases = write_cases(tmp_path / "cases.jsonl", [{"turn": before}, {"turn": after, "kind": "old fact", "holds": result}])
    out = tmp_path / "out"
    record = run.asof(db, payloads, cases, out)
    early, late = record["moments"]
    assert early["payloads"] == 0 and early["left_out"]["saved_results"][asof.UNNAMED] == 1
    assert early["messages"] == 1 and early["left_out"]["messages"][asof.AFTER] == 4
    assert late["payloads"] == 1 and late["summaries"] == 1
    assert check.marker_hits(run.folder(out, before) / asof.STORE, run.folder(out, before) / asof.HOME / asof.PAYLOADS,
                             [marker]) == []
    assert (run.folder(out, after) / asof.HOME / asof.PAYLOADS / saved.name).read_bytes() == saved.read_bytes()
    assert run.verify(out) == (f"moment {before}: ok\nmoment {after}: ok\n2 moments checked, 0 cases left out\n", False)

    # Import time overrides even a source clock ahead of the import, for messages, summary creation and publication.
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("UPDATE messages SET ingested_at = ? WHERE store_id = ?", (after_time + 10, result - 1))
        conn.execute("UPDATE summary_nodes SET created_at = ? WHERE node_id = ?", (after_time + 10, node))
        conn.execute("UPDATE summary_node_provenance SET created_at = ? WHERE node_id = ?", (after_time + 10, node))
    out = tmp_path / "ahead"
    run.asof(db, payloads, cases, out)
    assert run.verify(out)[1] is False
    moment = run.folder(out, after) / asof.MOMENT
    evidence = json.loads(moment.read_text())
    assert evidence["imported_messages"] == [[result - 1, imported_at], [result, imported_at]]
    assert evidence["imported_summaries"] == [[node, node_at]]
    assert json.loads((run.folder(out, before) / asof.MOMENT).read_text())["imported_messages"] == []
    moment.write_text(json.dumps({**evidence, "imported_messages": []}))
    assert "the artifact does not match its record" in run.verify(out)[0]


def lower_slot(directory):
    """A row put in later, into a lower slot than the turn (an id rewrite; the product never does this)."""
    db, home = small_store(directory)
    with fixture.Clock() as clock, ExitStack() as stack:
        w = fixture.Writer(db, home, clock, stack)
        early = w.say("a", "a", "user", "before")
        clock.tick()
        with w.store.connection:
            w.store.connection.execute("UPDATE sqlite_sequence SET seq = 4 WHERE name = 'messages'")
        turn = w.say("a", "a", "user", "cut")
        t_time = clock.now
        late = w.say("a", "a", "assistant", "zqlowslotx")
        with w.store.connection:
            w.store.connection.execute("UPDATE messages SET store_id = 2 WHERE store_id = ?", (late,))
        # Dated before T: one over the later row, then one over the early row (known later by its source's time).
        w.summarize("a", [2], "zqlowslotsum", created_at=t_time - 0.5)
        w.summarize("a", [early], "zqlowslotafter", created_at=t_time - 0.4)
    return db, home, early, turn


def test_later_row_in_a_lower_slot(tmp_path, monkeypatch):
    db, home, early, turn = lower_slot(tmp_path / "s")
    cases = write_cases(tmp_path / "cases.jsonl", [{"turn": turn, "kind": "old fact", "holds": 2},
                                                   {"turn": turn, "kind": "old fact", "holds": early}])
    record = run.asof(db, home / asof.PAYLOADS, cases, tmp_path / "out")
    assert [entry.get("reason") for entry in record["cases"]] == ["the answer's place and time disagree", None]
    left = record["moments"][0]["left_out"]
    assert left["messages"][asof.DISAGREE] == 1 and left["summaries"][asof.DISAGREE] == 2
    folder = run.folder(tmp_path / "out", turn)
    assert check.verify(folder, ["zqlowslotx", "zqlowslotsum", "zqlowslotafter"]) == []
    monkeypatch.setattr(asof, "MESSAGES", other_rule("MESSAGES:time"))
    asof.build(db, home / asof.PAYLOADS, turn, tmp_path / "c")
    problems = check.verify(tmp_path / "c", ["zqlowslotx"])
    assert "a message from T or later" in problems and "marker 0 in a table" in problems


GC_WORD = "zqgcfilex"


def gc_store(directory, collected, *, set_back=None):
    """Two sessions each with a small tool result; after T the product's transcript collection writes one of them
    out to a saved result (a file attached by a later update to a row from before T). With ``set_back`` the clock
    is first set back by that many seconds, so the file's own time is before T."""
    from hermes_lcm.externalize import build_transcript_gc_placeholder, maybe_externalize_payload

    db, home = small_store(directory)
    tools = {}
    with fixture.Clock() as clock, ExitStack() as stack:
        w = fixture.Writer(db, home, clock, stack)
        for session in ("case", "other"):
            w.say(session, session, "user", "Fetch the tide table.")
            text = f"Tide table for {session}" + (f" {GC_WORD}." if session == collected else ".")
            tools[session] = w.tool(session, session, f"call-{session}", text)
        turn = w.say("case", "case", "user", "When is high tide?")
        clock.tick(-set_back if set_back else 1)
        saved = maybe_externalize_payload(f"Tide table for {collected} {GC_WORD}.", kind="tool_result",
                                          tool_call_id=f"call-{collected}", session_id=collected, config=w.cfg,
                                          hermes_home=w.home, force=True)
        placeholder = build_transcript_gc_placeholder({**saved["payload"], "ref": saved["path"].name})
        assert w.store.gc_externalized_tool_result(tools[collected], placeholder)
    return db, home / asof.PAYLOADS, turn, tools


def test_saved_result_written_after_t_is_missing(tmp_path, monkeypatch):
    db, payloads, turn, _ = gc_store(tmp_path / "case", "case")
    with pytest.raises(asof.LeftOut, match="saved result missing"):
        asof.build(db, payloads, turn, tmp_path / "c1")
    db, payloads, turn, _ = gc_store(tmp_path / "other", "other")
    counts = asof.build(db, payloads, turn, tmp_path / "c2")
    assert (counts["payloads"], counts["left_out"]["saved_results"][asof.MISSING]) == (0, 1)
    assert check.verify(tmp_path / "c2", [GC_WORD]) == []
    monkeypatch.setattr(asof, "file_kept", other_rule("file_kept"))
    assert asof.build(db, payloads, turn, tmp_path / "c3")["payloads"] == 0  # a collected file is never attached
    monkeypatch.setattr(asof, "attached_when_stored", other_rule("attached_when_stored"))
    asof.build(db, payloads, turn, tmp_path / "c4")
    problems = check.verify(tmp_path / "c4", [GC_WORD])
    assert "a saved result written at T or later" in problems and "marker 0 in the saved results" in problems


@pytest.mark.parametrize("set_back", [20, 0.5])  # before the row it rewrites; between that row and the turn
def test_file_attached_to_an_early_row_by_a_later_update(tmp_path, monkeypatch, set_back):
    db, payloads, turn, _ = gc_store(tmp_path / "case", "case", set_back=set_back)
    with pytest.raises(asof.LeftOut, match="saved result missing"):
        asof.build(db, payloads, turn, tmp_path / "c1")
    db, payloads, turn, _ = gc_store(tmp_path / "other", "other", set_back=set_back)
    counts = asof.build(db, payloads, turn, tmp_path / "c2")
    assert counts["left_out"]["saved_results"] == {asof.DISAGREE: 1, asof.MISSING: 0, asof.UNNAMED: 0}
    assert check.verify(tmp_path / "c2", [GC_WORD]) == []
    monkeypatch.setattr(asof, "attached_when_stored", other_rule("attached_when_stored"))
    asof.build(db, payloads, turn, tmp_path / "c3")
    problems = check.verify(tmp_path / "c3", [GC_WORD])
    assert "a saved result attached after its row was stored" in problems
    assert "marker 0 in the saved results" in problems


def test_answer_needing_a_missing_saved_result_elsewhere_is_left_out(tmp_path):
    db, payloads, turn, tools = gc_store(tmp_path / "s", "other")
    cases = write_cases(tmp_path / "cases.jsonl", [{"turn": turn, "kind": "old fact", "holds": tools["other"]},
                                                   {"turn": turn, "kind": "old fact", "holds": tools["case"]}])
    record = run.asof(db, payloads, cases, tmp_path / "out")
    assert [entry.get("reason") for entry in record["cases"]] == ["saved result missing", None]


def test_first_turn_after_a_handover(tmp_path):
    """The case's own session owns what was handed over to it, even before it holds a message."""
    db, home = small_store(tmp_path / "s")
    with fixture.Clock() as clock, ExitStack() as stack:
        w = fixture.Writer(db, home, clock, stack)
        early = w.say("a", "a", "user", "before")
        node = w.summarize("a", [early], "early recalled")
        w.rotate("a", "b")
        turn = w.say("b", "a", "user", "cut")
    counts = asof.build(db, home / asof.PAYLOADS, turn, tmp_path / "c")
    built = tmp_path / "c" / asof.STORE
    assert rows(built, "SELECT node_id, session_id FROM summary_nodes") == [(node, "b")] and counts["links"] == 1
    assert check.verify(tmp_path / "c") == []


@pytest.mark.parametrize("conversation", ["c", "elsewhere"])
def test_summary_carried_without_a_handover_link(tmp_path, conversation):
    """A summary moved to a session that had no message before T, with no rotation link to follow back: the case's
    session takes it when its sources are all in the case's conversation and include the case's session; otherwise
    the session of its newest source does."""
    db, home = small_store(tmp_path / "s")
    with fixture.Clock() as clock, ExitStack() as stack:
        w = fixture.Writer(db, home, clock, stack)
        mine = w.say("b", "c", "user", "mine")
        theirs = w.say("a", conversation, "user", "theirs")
        node = w.summarize("a", [mine, theirs] if conversation == "c" else [theirs], "both")
        turn = w.say("b", "c", "user", "cut")
        clock.tick()
        w.dag.reassign_session_nodes("a", "z")
        w.say("z", "c", "user", "later")
    asof.build(db, home / asof.PAYLOADS, turn, tmp_path / "out")
    owner = "b" if conversation == "c" else "a"
    assert rows(tmp_path / "out" / asof.STORE, "SELECT node_id, session_id FROM summary_nodes") == [(node, owner)]
    assert check.verify(tmp_path / "out") == []


@pytest.mark.parametrize("recorded", [True, False])
def test_summary_counts_from_its_publication(tmp_path, recorded):
    """Prepared before T and published after it, on a clock that only moves forward: where the store records the
    publication (its provenance row) the summary is after T; where it does not, the creation time stands."""
    from hermes_lcm.dag import SummaryNode

    db, home = small_store(tmp_path / "s")
    with fixture.Clock() as clock, ExitStack() as stack:
        w = fixture.Writer(db, home, clock, stack)
        early = w.say("a", "a", "user", "prior fact")
        clock.tick()
        node = SummaryNode(session_id="a", summary="zqdelayedx", token_count=1, source_ids=[early],
                           source_type="messages", created_at=clock.now)
        clock.tick()
        turn = w.say("b", "b", "user", "cut")
        clock.tick()
        w.dag.add_node(node, escalation_level=1 if recorded else None, model="scripted")
        w.say("b", "b", "assistant", "after cut")
    counts = asof.build(db, home / asof.PAYLOADS, turn, tmp_path / "c")
    assert counts["summaries"] == (0 if recorded else 1)  # the second: the named limit
    if recorded:
        assert counts["left_out"]["summaries"][asof.AFTER] == 1
        assert check.verify(tmp_path / "c", ["zqdelayedx"]) == []


def test_summary_deleted_after_t_is_counted(tmp_path):
    """A session reset after T deletes a summary from before T; its provenance row remains and is counted."""
    db, home = small_store(tmp_path / "s")
    with fixture.Clock() as clock, ExitStack() as stack:
        w = fixture.Writer(db, home, clock, stack)
        early = w.say("a", "a", "user", "early fact")
        w.summarize("a", [early], "early summary", level=1)
        turn = w.say("b", "b", "user", "cut")
        clock.tick()
        w.dag.delete_session_nodes("a")
        w.say("b", "b", "assistant", "after cut")
    counts = asof.build(db, home / asof.PAYLOADS, turn, tmp_path / "c")
    assert counts["summaries"] == 0 and counts["left_out"]["summaries"][asof.DELETED] == 1


def test_deleted_sources_leave_their_summaries_out(tmp_path):
    """A child summary or a source session deleted after T: what was built on it cannot be shown."""
    db, home = small_store(tmp_path / "s")
    with fixture.Clock() as clock, ExitStack() as stack:
        w = fixture.Writer(db, home, clock, stack)
        a = [w.say("a", "a", "user", f"line {i}") for i in range(3)]
        b = [w.say("b", "b", "user", f"other {i}") for i in range(2)]
        leaf = w.summarize("a", a, "leaf")
        top = w.summarize("a", [leaf], "top", depth=1, kind="nodes")
        other = w.summarize("b", b, "other")
        turn = w.say("a", "a", "user", "cut")
        clock.tick()
        w.dag.delete_below_depth("a", 1)
        w.store.delete_session_messages("b")
    counts = asof.build(db, home / asof.PAYLOADS, turn, tmp_path / "c")
    assert {top, other}.isdisjoint(n for (n,) in rows(tmp_path / "c" / asof.STORE, "SELECT node_id FROM summary_nodes"))
    assert counts["summaries"] == 0 and check.verify(tmp_path / "c") == []


def write_cases(path, cases):
    path.write_text("".join(json.dumps({"expected": "nine", "holds": None, "kind": "no answer", **case}) + "\n"
                            for case in cases), encoding="utf-8")
    return path


def test_each_moment_checks_and_removes_before_next(main, tmp_path, monkeypatch):
    work = tmp_path / "work"
    turns = [main.info["turns"]["early"], 999999, main.turn]
    seen, indexes, checked = [], [], []
    index, verify = asof.Index, check.verify

    def indexed(*args):
        indexes.append(1)
        return index(*args)

    def verified(folder, *args, **kwargs):
        checked.append(folder)
        return verify(folder, *args, **kwargs)

    def visit(folder, counts):
        seen.append(counts["turn"])
        if folder is None:
            assert counts["reason"] == "turn not found" and not list(work.iterdir())
        else:
            assert list(work.iterdir()) == [folder] and checked[-1] == folder
            assert counts["messages"] == counts["turn"] - 1

    monkeypatch.setattr(asof, "Index", indexed)
    monkeypatch.setattr(check, "verify", verified)
    asof.each_moment(main.b, main.b_payloads, turns, work, visit)
    assert seen == turns and indexes == [1] and len(checked) == 2
    assert not list(work.iterdir())


def deleted_stores_still_open():
    """Every descriptor of this process on a deleted SQLite file: such a file still takes its space on the disk."""
    found = []
    for fd in range(3, 1024):
        try:
            state = os.fstat(fd)
            if stat.S_ISREG(state.st_mode) and state.st_nlink == 0 and os.pread(fd, 15, 0) == b"SQLite format 3":
                found.append(fd)
        except OSError:
            pass
    return found


def test_each_moment_gives_the_disk_space_back(main, tmp_path):
    from hermes_lcm import readonly_store

    before, seen = deleted_stores_still_open(), []

    def visit(folder, _):
        store = folder / asof.STORE
        with closing(readonly_store.open_readonly_connection(store)):
            seen.append(store.stat().st_ino in {inode for _, inode in readonly_store._HEADER_FDS})
        readonly_store._HEADER_RETAINED_FDS.append(os.open(store, os.O_RDONLY))  # the product's other list
        assert set(deleted_stores_still_open()) <= set(before)  # the moment before this one is gone

    asof.each_moment(main.b, main.b_payloads, [main.info["turns"]["early"], main.turn], tmp_path / "work", visit)
    assert seen == [True, True] and set(deleted_stores_still_open()) <= set(before)


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_each_moment_removes_on_caller_failure(main, tmp_path, error):
    work = tmp_path / "work"

    def visit(folder, counts):
        assert folder.is_dir() and counts["turn"] == main.turn
        raise error

    with pytest.raises(error):
        asof.each_moment(main.b, main.b_payloads, [main.turn], work, visit)
    assert not (work / f"moment-{main.turn}").exists()


@pytest.mark.parametrize("collision", ["dangling link", "directory", "file", "link"])
def test_each_moment_refuses_a_preexisting_next_folder(main, tmp_path, monkeypatch, collision):
    work = tmp_path / "work"
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep").write_text("outside")
    before = snapshot(outside)
    target = outside / "missing" if collision == "dangling link" else outside
    next_folder = work / f"moment-{main.turn}"
    cleanup, intact = [], []
    rmtree = shutil.rmtree

    def remove(path, *args, **kwargs):
        cleanup.append(Path(path))
        if Path(path) == work:  # inspect the collision before whole-work failure cleanup
            if collision in ("dangling link", "link"):
                intact.append(next_folder.is_symlink() and next_folder.readlink() == target)
            elif collision == "directory":
                intact.append((next_folder / "keep").read_text() == "inside")
            else:
                intact.append(next_folder.read_text() == "inside")
        return rmtree(path, *args, **kwargs)

    def visit(folder, counts):
        if counts["turn"] == main.info["turns"]["early"]:
            if collision in ("dangling link", "link"):
                next_folder.symlink_to(target, target_is_directory=True)
            elif collision == "directory":
                next_folder.mkdir()
                (next_folder / "keep").write_text("inside")
            else:
                next_folder.write_text("inside")

    monkeypatch.setattr(shutil, "rmtree", remove)
    with pytest.raises(asof.AsofError, match="the moment path already exists"):
        asof.each_moment(main.b, main.b_payloads, [main.info["turns"]["early"], main.turn], work, visit)
    assert intact == [True] and next_folder not in cleanup
    assert not work.exists() and snapshot(outside) == before


def test_each_moment_refuses_a_link_planted_during_prepare(main, tmp_path, monkeypatch):
    work = tmp_path / "work"
    folder = work / f"moment-{main.turn}"
    target = tmp_path / "missing"
    before = snapshot(tmp_path)
    prepare = asof.prepare

    def plant(index, turn):
        assert not os.path.lexists(folder)
        folder.symlink_to(target, target_is_directory=True)
        return prepare(index, turn)

    monkeypatch.setattr(asof, "prepare", plant)
    with pytest.raises(asof.AsofError, match="^the moment path already exists$"):
        asof.each_moment(main.b, main.b_payloads, [main.turn], work, lambda *_: None)
    assert not work.exists() and not target.exists() and snapshot(tmp_path) == before


@pytest.mark.parametrize("dangling", [True, False])
def test_build_refuses_a_link_at_the_output_path(main, tmp_path, dangling):
    target = tmp_path / "target"
    if not dangling:
        target.mkdir()
        (target / "keep").write_text("outside")
    out = tmp_path / "out"
    out.symlink_to(target, target_is_directory=True)
    before = snapshot(tmp_path)

    with pytest.raises(asof.AsofError, match="^the moment path already exists$"):
        asof.build(main.b, main.b_payloads, main.turn, out)
    assert out.is_symlink() and out.readlink() == target and snapshot(tmp_path) == before


def test_each_moment_removes_previous_folder_during_run(main, tmp_path):
    work = tmp_path / "work"
    visited = []

    def visit(folder, counts):
        assert folder.is_dir()
        assert all(not os.path.lexists(previous) for previous in visited)
        visited.append(folder)

    asof.each_moment(main.b, main.b_payloads, [main.info["turns"]["early"], main.turn], work, visit)
    assert len(visited) == 2 and list(work.iterdir()) == []


@pytest.mark.parametrize("location", ["payloads", "store", "contains", "contains payloads", "alias", "case"])
def test_each_moment_refuses_source_overlap(main, tmp_path, location):
    source = tmp_path / "source"
    source.mkdir()
    store = source / main.b.name
    shutil.copyfile(main.b, store)
    payloads = tmp_path / "payload-parent" / "payloads"
    shutil.copytree(main.b_payloads, payloads)
    alias = tmp_path / "alias"
    alias.symlink_to(payloads, target_is_directory=True)
    upper = payloads.with_name("PAYLOADS")
    if location == "case" and not upper.exists():
        pytest.skip("case-sensitive filesystem")
    work = {"payloads": payloads / "work", "store": source / "work", "contains": tmp_path,
            "contains payloads": payloads.parent, "alias": alias / "work", "case": upper / "work"}[location]
    before = snapshot(tmp_path)
    with pytest.raises(asof.AsofError, match="the output folder overlaps the source copy"):
        asof.each_moment(store, payloads, [main.turn], work,
                         lambda *_: pytest.fail("visited an overlapping moment"))
    assert snapshot(tmp_path) == before


def test_measure_cli_refuses_output_inside_payloads(main, tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    store = source / main.b.name
    shutil.copyfile(main.b, store)
    payloads = tmp_path / "payloads"
    shutil.copytree(main.b_payloads, payloads)
    cases = write_cases(tmp_path / "cases.jsonl", [{"turn": main.turn}])
    out = payloads / "measurement"
    before = snapshot(payloads)
    done = subprocess.run([sys.executable, "-B", "-m", "bench.instruments.memory_experiment.run", "measure",
                           "--store", str(store), "--payloads", str(payloads), "--cases", str(cases),
                           "--out", str(out), "--rule", str(Path(run.__file__).with_name("RULE.md"))],
                          cwd=REPO, env=os.environ.copy(), capture_output=True, text=True, timeout=120)
    assert (done.returncode, done.stdout, done.stderr) == (
        2, "", "memory experiment failed: the output folder overlaps the source copy\n")
    assert not out.exists() and snapshot(payloads) == before


def test_moment_payload_placement_and_fingerprint(main, tmp_path, monkeypatch):
    original = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in main.b_payloads.iterdir()}
    expected = check.fingerprint(main.rebuilt)
    copied = tmp_path / "copied"
    shutil.copytree(main.rebuilt, copied)
    assert check.fingerprint(copied) == expected
    for fallback in (False, True):
        with monkeypatch.context() as patcher:
            if fallback:
                patcher.setattr(asof, "clone_file", lambda *_: False)
            work = tmp_path / f"work-{fallback}"

            def visit(folder, counts):
                placement = counts["saved_results"]
                files = list((folder / asof.HOME / asof.PAYLOADS).iterdir())
                assert sum(row["files"] for row in placement.values()) == len(files) > 0
                assert sum(row["bytes"] for row in placement.values()) == sum(p.stat().st_size for p in files)
                if fallback:
                    assert placement["cloned"] == {"files": 0, "bytes": 0}
                for path in files:
                    src = main.b_payloads / path.name
                    assert not os.path.samestat(src.stat(), path.stat())
                    # Keep the identical store/moment bytes while comparing the two payload placements.
                    dest = copied / asof.HOME / asof.PAYLOADS / path.name
                    os.replace(path, dest)
                assert check.fingerprint(copied) == expected and check.verify(copied, expected=expected) == []
                for path in files:
                    dest = copied / asof.HOME / asof.PAYLOADS / path.name
                    assert dest.read_bytes() == original[dest.name][0]
                    os.replace(dest, path)
                    path.write_bytes(b"caller changed its own file")

            asof.each_moment(main.b, main.b_payloads, [main.turn], work, visit)
            assert not list(work.iterdir())
            assert {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in main.b_payloads.iterdir()} == original


def test_measure_is_public_distinct_limited_and_reports_unknown_repairs(main, tmp_path):
    turns = [main.info["turns"]["early"], 999999, main.turn]
    cases = write_cases(tmp_path / "cases.jsonl", [{"turn": t, "question": "private word"}
                                                  for t in [turns[0], turns[0], *turns[1:]]])
    out = tmp_path / "out"
    record = run.measure(main.b, main.b_payloads, cases, out, limit=2, carry_vectors=True)
    assert list(out.iterdir()) == [out / "measure.json"]
    assert json.loads((out / "measure.json").read_text()) == record
    assert set(record) == {"moments", "totals", "peak_work_bytes", "index_seconds", "repaired_summaries"}
    assert record["repaired_summaries"] == "unknown"
    first, left = record["moments"]
    assert [first["turn"], left["turn"]] == turns[:2]
    assert set(first) == {"turn", "build_seconds", "verify_seconds", "store_bytes", "saved_results", "vector_counts"}
    assert set(left) == {"turn", "build_seconds", "reason"} and left["reason"] == "turn not found"
    assert set(first["saved_results"]) == {"cloned", "copied"}
    assert all(set(row) == {"files", "bytes"} for row in first["saved_results"].values())
    assert set(first["vector_counts"]) == set(asof.VECTOR_PARENTS)
    assert set(record["totals"]) == {"built", "left_out", "build_seconds", "verify_seconds", "store_bytes",
                                     "saved_results", "vector_counts"}
    assert record["totals"]["built"] == record["totals"]["left_out"] == 1
    assert record["totals"]["store_bytes"] == first["store_bytes"]
    assert record["peak_work_bytes"] >= first["store_bytes"] + sum(v["bytes"] for v in first["saved_results"].values())
    assert "private word" not in (out / "measure.json").read_text()
    plain = run.measure(main.b, main.b_payloads, cases, tmp_path / "plain", limit=1)
    assert set(plain["moments"][0]) == set(first) - {"vector_counts"}
    assert set(plain["totals"]) == set(record["totals"]) - {"vector_counts"}


def altered_copy(source, directory, sql, args=()):
    directory.mkdir(parents=True, exist_ok=True)
    db = directory / "copy.sqlite3"
    shutil.copyfile(source, db)
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.execute(sql, args)
        conn.commit()
    return db


def test_every_reason(main, tmp_path):
    turn = main.turn
    cases = [{"turn": 99_999}, {"turn": turn - 1}, {"turn": turn, "kind": "old fact", "holds": turn + 1},
             {"turn": turn, "kind": "old fact", "holds": 16}, {"turn": turn}]
    record = run.asof(main.b, main.b_payloads, write_cases(tmp_path / "cases.jsonl", cases), tmp_path / "out")
    assert [entry.get("reason") for entry in record["cases"]] == [
        "turn not found", "the turn is not a person's message", "the answer's message is not before the turn",
        None, None]
    assert [moment["cases"] for moment in record["moments"]] == [[3, 4]]
    for name, sql, args, reason in (
            ("time", "UPDATE messages SET ingested_at = NULL WHERE store_id = ?", (turn,), "the turn has no store time"),
            ("tie", "UPDATE summary_nodes SET created_at = ? WHERE node_id = ?", (main.t_time, main.nodes["l0c"]),
             "a summary or saved result shares the turn's time")):
        db = altered_copy(main.b, tmp_path / name, sql, args)
        record = run.asof(db, main.b_payloads, write_cases(tmp_path / name / "cases.jsonl", [{"turn": turn}]),
                          tmp_path / name / "out")
        assert [entry.get("reason") for entry in record["cases"]] == [reason] and not record["moments"]
    db, payloads, turn, _ = gc_store(tmp_path / "gc", "case")
    record = run.asof(db, payloads, write_cases(tmp_path / "gc" / "cases.jsonl", [{"turn": turn}]), tmp_path / "gc" / "out")
    assert [entry.get("reason") for entry in record["cases"]] == ["saved result missing"]
    assert len(asof.REASONS) == 8  # the others: the lower-slot, missing-result and clock tests


def test_an_unknown_table_with_rows_stops_the_run(main, tmp_path):
    """Follow-up 1: the rule says the run stops; it is a run error, not every moment left out with exit 0."""
    db = altered_copy(main.b, tmp_path / "table", "CREATE TABLE mystery AS SELECT 1 AS x")
    cases = write_cases(tmp_path / "table" / "cases.jsonl", [{"turn": main.turn}])
    with pytest.raises(asof.AsofError, match="does not know holds rows"):
        run.asof(db, main.b_payloads, cases, tmp_path / "table" / "out")
    assert not (tmp_path / "table" / "out").exists()
    home = tmp_path / "home"
    home.mkdir()
    env = {**os.environ, "HOME": str(home), "HERMES_HOME": str(home)}
    done = subprocess.run([sys.executable, "-B", "-m", "bench.instruments.memory_experiment.run", "asof", "--store",
                           str(db), "--payloads", str(main.b_payloads), "--cases", str(cases), "--out",
                           str(tmp_path / "cli"), "--rule", str(Path(run.__file__).with_name("RULE.md"))],
                          cwd=REPO, env=env, capture_output=True, text=True, timeout=120)
    assert done.returncode != 0 and not (tmp_path / "cli").exists()


def test_a_tie_with_T_only_counts_for_a_file_of_the_cases_own_conversation(tmp_path):
    """Follow-up 2: a saved result that only another conversation names, written exactly at T, is not copied and
    counted; it does not take the moment down. One of the case's own conversation still does."""
    for collected, built in (("other", True), ("case", False)):
        db, payloads, turn, _ = gc_store(tmp_path / collected, collected)
        with closing(sqlite3.connect(db.as_uri() + "?mode=ro&immutable=1", uri=True)) as conn:
            t_time = asof.turn_time(asof.Index(conn, payloads), turn, asof.turn_row(conn, turn)[2])
        for path in payloads.glob("*.json"):
            data = json.loads(path.read_text())
            path.write_text(json.dumps({**data, "created_at": t_time}))
        if built:
            counts = asof.build(db, payloads, turn, tmp_path / collected / "out")
            assert (counts["payloads"], counts["left_out"]["saved_results"][asof.MISSING]) == (0, 1)
        else:
            with pytest.raises(asof.LeftOut, match="shares the turn's time"):
                asof.build(db, payloads, turn, tmp_path / collected / "out")


def test_a_turn_or_answer_beyond_64_bits_leaves_its_case_out(main, tmp_path):
    """Follow-up 4: a case whose turn or answer SQLite cannot hold is left out by itself; the batch goes on."""
    huge = 1 << 70
    cases = [{"turn": huge}, {"turn": main.turn, "kind": "old fact", "holds": huge}, {"turn": main.turn}]
    record = run.asof(main.b, main.b_payloads, write_cases(tmp_path / "cases.jsonl", cases), tmp_path / "out")
    assert [entry.get("reason") for entry in record["cases"]] == [
        "turn not found", "the answer's message is not before the turn", None]


def test_verify_compares_the_folders_and_each_turn_with_the_record(main, tmp_path):
    """Follow-ups 5 and 6: a moment folder the record does not name fails verify, and so does a folder whose own
    turn is not its entry's."""
    out = tmp_path / "out"
    run.asof(main.b, main.b_payloads, write_cases(tmp_path / "cases.jsonl", [{"turn": main.turn}]), out)
    assert run.verify(out)[1] is False
    shutil.copytree(run.folder(out, main.turn), run.folder(out, main.turn + 1000))
    assert run.verify(out) == ("the record's cases do not match its moments\n", True)
    shutil.move(run.folder(out, main.turn + 1000), tmp_path / "away")
    moment = run.folder(out, main.turn) / asof.MOMENT
    data = json.loads(moment.read_text())
    assert check.verify(run.folder(out, main.turn), turn=main.turn) == []
    moment.chmod(0o600)
    moment.write_text(json.dumps({**data, "turn": main.turn - 1}))
    assert check.verify(run.folder(out, main.turn), turn=main.turn) == ["the moment's turn is not its entry's"]


def test_newer_schema_refused(main, tmp_path):
    db = altered_copy(main.b, tmp_path, "UPDATE metadata SET value = '999' WHERE key = 'schema_version'")
    with pytest.raises(asof.AsofError, match="newer"):
        asof.build(db, main.b_payloads, main.turn, tmp_path / "c")


def test_relative_output_and_failed_build_retry(main, tmp_path, monkeypatch):
    cases = write_cases(tmp_path / "cases.jsonl", [{"turn": main.turn}])
    caller, scratch = tmp_path / "caller", tmp_path / "scratch"
    caller.mkdir()
    scratch.mkdir()
    out = scratch / "out"
    rule = Path(run.__file__).with_name("RULE.md")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join((str(REPO), os.environ.get("PYTHONPATH", "")))}
    home = tmp_path / "home"
    home.mkdir()
    env.update(HOME=str(home), HERMES_HOME=str(home))
    done = subprocess.run([sys.executable, "-B", "-m", "bench.instruments.memory_experiment.run", "asof",
                           "--store", str(main.b), "--payloads", str(main.b_payloads), "--cases", str(cases),
                           "--out", "../scratch/out", "--rule", str(rule)], cwd=caller, env=env,
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert run.verify(out)[1] is False
    before = snapshot(out)
    with pytest.raises(FileExistsError):
        run.asof(main.b, main.b_payloads, cases, out)
    assert snapshot(out) == before

    retry, direct = scratch / "retry", scratch / "direct"
    with monkeypatch.context() as patcher:
        def fail(*args):
            raise asof.AsofError("injected build failure")

        patcher.setattr(asof, "open_check", fail)
        with pytest.raises(asof.AsofError, match="injected build failure"):
            run.asof(main.b, main.b_payloads, cases, retry)
        with pytest.raises(asof.AsofError, match="injected build failure"):
            asof.build(main.b, main.b_payloads, main.turn, direct)
        assert not retry.exists() and not direct.exists()
    run.asof(main.b, main.b_payloads, cases, retry)
    asof.build(main.b, main.b_payloads, main.turn, direct)
    assert run.verify(retry)[1] is False and check.verify(direct) == []
    before = snapshot(direct)
    with pytest.raises(FileExistsError):
        asof.build(main.b, main.b_payloads, main.turn, direct)
    assert snapshot(direct) == before


def test_store_with_a_wal_beside_it_is_refused(main, tmp_path):
    db = tmp_path / "copy.sqlite3"
    shutil.copyfile(main.b, db)
    (tmp_path / "copy.sqlite3-wal").write_bytes(b"")
    with pytest.raises(RehearsalError, match="sidecars"):
        asof.build(db, main.b_payloads, main.turn, tmp_path / "c")
    assert not (tmp_path / "c").exists()


def test_output_refused_in_a_live_profile_or_the_repository(main, tmp_path):
    profile = tmp_path / "profile"
    profile.mkdir()
    (profile / "config.yaml").write_text("", encoding="utf-8")
    for out in (profile / "out", REPO / "bench" / "never-made"):
        with pytest.raises(RehearsalError):
            asof.build(main.b, main.b_payloads, main.turn, out)
        assert not out.exists()


def test_verify_checks_a_stored_artifact_itself(main, tmp_path):
    """verify runs the word indexes' content check and compares kept rows' times with T; it never prints a name
    or text taken from the store, and it leaves the artifact unchanged."""
    def artifact(name, sql, args=()):
        shutil.copytree(main.rebuilt, tmp_path / name)
        with closing(sqlite3.connect(tmp_path / name / asof.STORE)) as conn, conn:
            conn.execute(sql, args)
        return tmp_path / name

    node, text = rows(main.c, "SELECT node_id, summary FROM summary_nodes ORDER BY node_id LIMIT 1")[0]
    ghost = artifact("ghost", "INSERT INTO nodes_fts(nodes_fts, rowid, summary) VALUES('delete', ?, ?)", (node, text))
    with closing(sqlite3.connect(ghost / asof.STORE)) as conn, conn:
        conn.execute("INSERT INTO nodes_fts(rowid, summary) VALUES (?, 'zqftsghost')", (node,))
    before = snapshot(ghost)
    assert check.verify(ghost) == ["a word index does not match its rows"]
    assert snapshot(ghost) == before
    with closing(sqlite3.connect(ghost / asof.STORE)) as conn, pytest.raises(asof.AsofError):
        check.check_indexes(conn)
    late = artifact("late", "UPDATE messages SET ingested_at = ? WHERE store_id = 1", (main.t_time + 100,))
    assert check.verify(late) == ["a message from T or later"]
    named = artifact("named", "CREATE TABLE zqconsoleword AS SELECT 'zqconsoleword' AS zqconsoleword")
    problems = check.verify(named, ["zqconsoleword"])
    assert problems == ["marker 0 in a table", "marker 0 in the store's bytes"]


def test_verify_refuses_an_artifact_that_does_not_match_its_record(main, tmp_path):
    out = tmp_path / "out"
    run.asof(main.b, main.b_payloads, write_cases(tmp_path / "cases.jsonl", [{"turn": main.turn}]), out)
    folder = run.folder(out, main.turn)
    call_all(folder / asof.STORE, folder / asof.HOME, main.t_time, CALLS["handover"])  # reading leaves it unchanged
    assert run.verify(out)[1] is False
    with closing(sqlite3.connect(folder / asof.STORE)) as conn, conn:  # a later message added
        conn.execute("INSERT INTO messages (session_id, role, content, timestamp, ingested_at) "
                     "VALUES ('s2', 'user', 'zqaddedlater', ?, ?)", (main.t_time + 50, main.t_time + 50))
    moment = json.loads((folder / asof.MOMENT).read_text())
    (folder / asof.MOMENT).write_text(json.dumps({**moment, "turn": main.turn + 100, "t_time": main.t_time + 100}))
    assert check.verify(folder) == []  # without the record, the changed moment hides the added row
    report, failed = run.verify(out)
    assert failed and "the artifact does not match its record" in report
    for name, change, problem in (  # an edited record: a kept count, a count left out
            ("kept", lambda entry: entry.update(messages=999), "the record's counts do not match their hash"),
            ("left", lambda entry: entry["left_out"]["messages"].update({asof.DISAGREE: 999}),
             "the record's counts do not match their hash"),
            ("both", lambda entry: (entry.update(messages=999), entry["sha256"].update(record=run.entry_hash(entry))),
             "a count in the record does not match the store")):
        out = tmp_path / name
        run.asof(main.b, main.b_payloads, write_cases(tmp_path / f"{name}.jsonl", [{"turn": main.turn}]), out)
        record = json.loads((out / run.RECORD_NAME).read_text())
        change(record["moments"][0])
        (out / run.RECORD_NAME).write_text(json.dumps(record))
        report, failed = run.verify(out)
        assert failed and problem in report, name


@pytest.mark.parametrize("change", ["missing", "wrong", "duplicate"])
def test_verify_requires_each_accepted_case_to_name_one_checked_moment(main, tmp_path, change):
    out = tmp_path / "out"
    record = run.asof(main.b, main.b_payloads, write_cases(tmp_path / "cases.jsonl", [{"turn": main.turn}]), out)
    if change == "missing":
        record["moments"] = []
    elif change == "wrong":
        record["cases"][0]["moment"] += 1
    else:
        record["moments"].append(dict(record["moments"][0]))
    (out / run.RECORD_NAME).write_text(json.dumps(record))
    report, failed = run.verify(out)
    assert failed and "the record's cases do not match its moments" in report


@pytest.mark.parametrize("change", ["unnamed", "missing_member", "extra_member", "duplicate_member", "wrong_turn"])
def test_verify_requires_every_checked_moment_to_be_named_by_its_cases(main, tmp_path, change):
    out = tmp_path / "out"
    record = run.asof(main.b, main.b_payloads, write_cases(tmp_path / "cases.jsonl", [{"turn": main.turn}]), out)
    moment = record["moments"][0]
    if change == "unnamed":
        record["cases"][0] = {"case": 0, "turn": main.turn, "reason": "turn not found"}
    elif change == "wrong_turn":
        record["cases"][0]["turn"] += 1
    else:
        moment["cases"] = {"missing_member": [], "extra_member": [0, 1], "duplicate_member": [0, 0]}[change]
    moment["sha256"]["record"] = run.entry_hash(moment)
    (out / run.RECORD_NAME).write_text(json.dumps(record))
    report, failed = run.verify(out)
    assert failed and "the record's cases do not match its moments" in report


def test_verify_accepts_empty_record_only_when_every_case_is_left_out(tmp_path):
    path = tmp_path / run.RECORD_NAME
    record = {"cases_sha256": "0" * 64, "cases": [{"case": 0, "turn": 10, "reason": "turn not found"},
                                                {"case": 1, "turn": 20, "reason": "saved result missing"}],
              "moments": []}
    path.write_text(json.dumps(record))
    assert run.verify(tmp_path) == ("0 moments checked, 2 cases left out\n", False)
    del record["cases"][1]["reason"]
    path.write_text(json.dumps(record))
    assert run.verify(tmp_path)[1] is True


def test_survey_counts_the_moments_the_clock_rule_takes(main, tmp_path):
    """From ids, roles, times and import records only: the moments a store would lose, before any build."""
    turns = [store_id for (store_id,) in rows(main.b, "SELECT store_id FROM messages WHERE role = 'user'")]
    cases = write_cases(tmp_path / "cases.jsonl", [{"turn": turn} for turn in turns])
    assert run.survey(main.b) == {"messages": rows(main.b, "SELECT count(*) FROM messages")[0][0], "imported": 0,
                                  "turns": len(turns), "lost_to_clock": 0, "step_seconds": asof.STEP}
    for imported in (True, False):
        db, after = appended(main, tmp_path / str(imported), 3, 365 * 86400, imported=imported)
        record = run.asof(db, main.b_payloads, cases, tmp_path / f"out-{imported}")
        lost = sum(entry.get("reason") == asof.CLOCK for entry in record["cases"])
        assert run.survey(db, cases)["lost_to_clock"] == lost == (0 if imported else len(turns))
        assert run.survey(db)["imported"] == (3 if imported else 0)
        if imported:  # an import record whose row is gone is not a message
            with sqlite3.connect(db) as conn:
                conn.execute("DELETE FROM messages WHERE store_id = (SELECT max(target_store_id) FROM lcm_imported_messages)")
            assert run.survey(db)["imported"] == 2


def test_rule_hash(tmp_path):
    rule = Path(run.__file__).with_name("RULE.md")
    copy = tmp_path / "RULE.md"
    copy.write_bytes(rule.read_bytes().replace(b"\n", b"\r\n"))
    assert run.rule_hash(rule) == run.rule_hash(copy) == run.RULE_HASH
    copy.write_bytes(rule.read_bytes() + b"\n")
    with pytest.raises(RehearsalError):
        run.rule_hash(copy)


def test_public_output_holds_no_content_and_no_network_is_used(main, tmp_path):
    secret = ("zqquestionx", "zqexpectedx", "zqstalex")
    cases = write_cases(tmp_path / "cases.jsonl", [{"turn": main.turn, "question": secret[0], "expected": secret[1],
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
    for command, arguments in ((["-c", script], ["asof", "--store", main.b, "--payloads", main.b_payloads,
                                                 "--cases", cases, "--out", out, "--rule", rule]),
                               (module, ["verify", "--out", out, "--words", words]),
                               (module, ["survey", "--store", main.b, "--cases", cases])):
        done = subprocess.run([sys.executable, "-B", *command, *map(str, arguments)], cwd=REPO, env=env,
                              capture_output=True, text=True, timeout=120)
        assert done.returncode == 0, done.stderr
        assert command == module or done.stdout.splitlines()[-1] == "NetworkBlocked"
        assert not any(word in done.stdout + done.stderr for word in [*WORDS, *secret])
        if arguments[0] == "verify":
            assert "moment " + str(main.turn) + ": ok" in done.stdout
    assert read.validate(json.loads(done.stdout), run.SURVEY, "survey") is None
    text = (out / run.RECORD_NAME).read_text(encoding="utf-8")
    assert not any(word in text for word in [*WORDS, *secret, "ferry", "Lindholm"])
    record = read.load_public(out / run.RECORD_NAME, run.RECORD)
    assert record["moments"][0]["messages"] == main.turn - 1
    broken = json.loads(text)
    broken["cases"][0]["question"] = secret[0]
    (out / run.RECORD_NAME).write_text(json.dumps(broken), encoding="utf-8")
    with pytest.raises(RehearsalError, match="unexpected or missing keys"):
        read.load_public(out / run.RECORD_NAME, run.RECORD)


def test_store_shaped_like_a_real_one(main, tmp_path):
    """The product's own creators add the lazily made and the dropped tables, with rows before and after T."""
    from hermes_lcm import db_bootstrap
    from hermes_lcm.message_copy import mark_copies
    from hermes_lcm.store import MessageStore, ensure_message_copy_table

    db, home = tmp_path / "real.sqlite3", tmp_path / "home"
    shutil.copyfile(main.b, db)
    home.mkdir()
    with fixture.Clock(main.t_time - 2) as clock, closing(MessageStore(
            db, ingest_protection_config=fixture.config(db), hermes_home=str(home))) as store:
        store.ensure_ingest_ledger()
        store.add_message_relations([[(6, "reply_to", 4, 0, None)], [(3, "reply_to", main.turn + 1, 0, None)]])
        store.add_host_uid_bindings("lineage", [(3, "uid-0", "canonical", "test")])
        clock.tick(10)  # after T: a relation, a binding, and every copy marker
        store.add_message_relations([[(7, "reply_to", 6, 0, None)]])
        store.add_host_uid_bindings("lineage", [(6, "uid-1", "canonical", "test")])
        with store.atomic(immediate=True):
            ensure_message_copy_table(store.connection)
        mark_copies(store)
        for ensure in (db_bootstrap.ensure_temporal_rollup_tables, db_bootstrap.ensure_embedding_tables,
                       db_bootstrap.ensure_chunk_tables, add_assertion_tables,
                       add_entity_tables):
            ensure(store.connection)
        store.connection.commit()
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("PRAGMA journal_mode=DELETE").fetchone() == ("delete",)
    source_tables = {name for (name,) in rows(db, "SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert {"message_relations", "host_uid_bindings", "lcm_message_copy", "ledger_meta", "lcm_rollups"} <= source_tables
    assert rows(db, "SELECT count(*) FROM lcm_message_copy") != [(0,)]
    counts = asof.build(db, main.b_payloads, main.turn, tmp_path / "c")
    built = tmp_path / "c" / asof.STORE
    # The fixture's two relations, this test's one and its binding, all before T; none made after T or to a later row.
    assert counts["relations"] == 4 and table_rows(built, "lcm_message_copy") == []
    assert rows(built, "SELECT store_id, related_store_id FROM message_relations ORDER BY 1") == [(2, 1), (5, 4), (6, 4)]
    assert rows(built, "SELECT store_id FROM host_uid_bindings") == [(3,)]
    tables = {name for (name,) in rows(built, "SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert not tables & (set(asof.DROP) - {"lcm_lifecycle_state"}) and not rows(built, "SELECT * FROM lcm_lifecycle_state")
    # The copy leaves out the index of character groups, which holds words of later messages, and its step with it.
    assert "messages_fts_tri" not in tables
    assert set(rows(db, "SELECT step_name FROM lcm_migration_state")) - {("fts_tri_v1",)} <= set(
        rows(built, "SELECT step_name FROM lcm_migration_state"))
    assert check.verify(tmp_path / "c", WORDS) == []
    assert call_all(built, tmp_path / "c" / asof.HOME, main.t_time, CALLS["handover"][:1])[0][1]["total_results"] > 0


VECTOR_TABLES = ("lcm_embedding_profile", "lcm_embedding_meta", "lcm_embedding_vectors", "lcm_embedding_binary",
                 "lcm_chunk_meta", "lcm_chunk_vectors", "lcm_chunk_binary")


def test_carry_vectors_recall(tmp_path, monkeypatch):
    """A query with no lexical match reaches both copied corpora through the product reader."""
    from bench.instruments.exact_rerun_rehearsal.recall import Stub
    from hermes_lcm import embedding_provider, tokens, tools
    from hermes_lcm.config import LCMConfig
    from hermes_lcm.mcp_reader import StoreReader
    from hermes_lcm.vector_store import EmbeddingIdentity, VectorStore

    monkeypatch.setattr(tokens, "_get_encoder", lambda: None)
    home, db = tmp_path / "source-home", tmp_path / "source.sqlite3"
    home.mkdir()
    info = fixture.continued(db, home)
    turn, node = info["turns"]["turn"], info["nodes"]["p0"]
    late_node = rows(db, "SELECT max(node_id) FROM summary_nodes")[0][0]
    message, late_message = 7, turn + 1
    stub = Stub("mock", "mock-model", 2, (1.0, 0.0))
    cfg = LCMConfig(database_path=str(db), embeddings_enabled=True, embeddings_enabled_explicit=True,
                    embedding_provider=stub.provider_id, embedding_model=stub.model_id,
                    embedding_storage_dtype="int8", embedding_privacy_enabled=False)
    monkeypatch.setattr(embedding_provider, "resolve_provider", lambda _: stub)
    monkeypatch.setattr(tools, "resolve_provider", lambda _: stub)
    with fixture.Clock(info["times"]["turn"] + 100), closing(VectorStore(db, config=cfg)) as vectors:
        # Also retain an inactive profile and its kept rows. Int8 writes both the vector and its sign bits.
        vectors.register_profile("older-model", stub.provider_id, stub.dim)
        older = vectors.capture_identity("older-model", provider=stub.provider_id)
        for ident in (node, late_node):
            vectors.record_embedding(str(ident), "summary", "older-model", stub.embed_query("summary"), identity=older)
        for task in ("summary", "chunk"):
            identity = EmbeddingIdentity.canonical(stub.provider_id, stub.model_id, "", stub.dim,
                                                   "int8", "little", task)
            vectors.register_profile(stub.model_id, stub.provider_id, stub.dim, dtype="int8", task=task)
            if task == "summary":
                for ident in (node, late_node):
                    vectors.record_embedding(str(ident), task, stub.model_id, stub.embed_query("summary"),
                                             identity=identity)
            else:
                for ident in (message, late_message):
                    content = rows(db, "SELECT content FROM messages WHERE store_id = ?", (ident,))[0][0]
                    vectors.record_chunk_embedding(f"{ident}:0", stub.model_id, stub.embed_query(content),
                                                   store_id=ident, chunk_index=0, char_start=0, char_end=len(content),
                                                   token_estimate=len(content.split()), identity=identity)
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("PRAGMA journal_mode=DELETE").fetchone() == ("delete",)
    cases = write_cases(tmp_path / "cases.jsonl", [{"turn": turn}])
    query = "xylophonically"
    assert not rows(db, "SELECT rowid FROM messages_fts WHERE messages_fts MATCH ?", (query,))
    assert not rows(db, "SELECT rowid FROM nodes_fts WHERE nodes_fts MATCH ?", (query,))

    def recall(store, reader_home):
        reader = StoreReader(store, reader_home, config=cfg, environ={})
        reader._prewarm_provider()
        try:
            answer, error = reader.call("lcm_recall", {"query": query, "include": "all"})
            assert not error, answer
            return json.loads(answer)
        finally:
            reader._evict_pooled_vector_store()

    def assert_hits(answer):
        assert answer["reader"]["degraded"] == []
        assert all(answer["provenance"]["coverage"][arm] in {"full", "full_approx"}
                   for arm in ("summary", "chunk")), answer
        assert any(hit["node_id"] == node for hit in answer["hits"] if "summary" in hit["arms"]), answer
        assert any(hit["store_id"] == message for hit in answer["hits"] if "chunk" in hit["arms"]), answer
        assert not any("fts" in hit["arms"] for hit in answer["hits"]), answer
        assert "unavailable" not in answer.get("degraded_reason", ""), answer

    assert_hits(recall(db, home))
    before = db.read_bytes()
    out = tmp_path / "out"
    done = subprocess.run([sys.executable, "-B", "-m", "bench.instruments.memory_experiment.run", "asof",
                           "--store", str(db), "--payloads", str(home / asof.PAYLOADS), "--cases", str(cases),
                           "--out", str(out), "--rule", str(Path(run.__file__).with_name("RULE.md")),
                           "--carry-vectors"], cwd=REPO, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    folder = run.folder(out, turn)
    built = folder / asof.STORE
    record = read.load_public(out / run.RECORD_NAME, run.RECORD)["moments"][0]
    expected = dict.fromkeys(VECTOR_TABLES, 1)
    expected["lcm_embedding_profile"] = 3
    expected["lcm_embedding_meta"] = expected["lcm_embedding_vectors"] = 2
    assert record["vector_counts"] == expected
    assert json.loads((folder / asof.MOMENT).read_text())["vector_counts"] == expected
    for table in VECTOR_TABLES:
        kept = table_rows(db, table)
        if table.startswith("lcm_chunk"):
            kept = [row for row in kept if row[0] == f"{message}:0"]
        elif table != "lcm_embedding_profile":
            kept = [row for row in kept if row[0] == str(node)]
        assert table_rows(built, table) == kept
    assert run.verify(out)[1] is False and check.verify(folder) == []
    assert_hits(recall(built, folder / asof.HOME))
    assert run.verify(out)[1] is False  # the reader changes none of the fingerprinted bytes
    off = tmp_path / "off"
    entry = run.asof(db, home / asof.PAYLOADS, cases, off)["moments"][0]
    assert "vector_counts" not in entry
    off_folder = run.folder(off, turn)
    assert all(not table_rows(off_folder / asof.STORE, table) for table in VECTOR_TABLES)
    answer = recall(off_folder / asof.STORE, off_folder / asof.HOME)
    assert not answer["hits"] and all(answer["provenance"]["coverage"][arm] in {"disabled", "none"}
                                      for arm in ("summary", "chunk"))
    assert run.verify(off)[1] is False and db.read_bytes() == before

    record_path = out / run.RECORD_NAME
    original = record_path.read_bytes()
    edited = json.loads(original)
    entry = edited["moments"][0]
    entry["vector_counts"]["lcm_chunk_meta"] += 1
    entry["sha256"]["record"] = run.entry_hash(entry)
    record_path.write_text(json.dumps(edited))
    report, failed = run.verify(out)
    assert failed and "the record's vector counts do not match the store" in report
    record_path.write_bytes(original)
    with closing(sqlite3.connect(built)) as conn, conn:
        conn.execute("UPDATE lcm_embedding_vectors SET vec = ?", (b"changed",))
    report, failed = run.verify(out)
    assert failed and "the artifact does not match its record" in report


@pytest.mark.parametrize("provider,missing_receipt", [
    ("fastembed", False), ("voyage", False), ("fastembed", True), ("voyage", True),
])
def test_carried_vector_catchup(tmp_path, monkeypatch, provider, missing_receipt):
    from bench.instruments.exact_rerun_rehearsal.recall import Stub, observe
    from hermes_lcm import embedding_provider, tokens, tools
    from hermes_lcm.command import _record_embedding_catchup
    from hermes_lcm.config import LCMConfig
    from hermes_lcm.mcp_reader import ReaderEngine, StoreReader
    from hermes_lcm.readonly_store import ReadOnlyMessageStore, ReadOnlySummaryDAG, open_readonly_connection
    from hermes_lcm.vector_store import EmbeddingIdentity, VectorStore

    monkeypatch.setattr(tokens, "_get_encoder", lambda: None)
    db, home = small_store(tmp_path / "s")
    with fixture.Clock() as clock, ExitStack() as stack:
        w = fixture.Writer(db, home, clock, stack)
        message = w.say("a", "a", "user", "ordinary fact")
        node = w.summarize("a", [message], "remembered fact")
        turn = w.say("a", "a", "user", "cut")

    model = "BAAI/bge-small-en-v1.5" if provider == "fastembed" else "voyage-3.5"
    chunk_model = embedding_provider.default_chunk_model(provider, model)
    revision = "" if provider == "fastembed" else "privacy:off"
    stubs = {name: Stub(provider, name, 2, (1.0, 0.0)) for name in (model, chunk_model)}
    cfg = LCMConfig(embeddings_enabled=True, embeddings_enabled_explicit=True, embedding_provider=provider,
                    embedding_model=model, embedding_storage_dtype="int8", embedding_privacy_enabled=False)
    monkeypatch.setattr(embedding_provider, "resolve_provider", lambda config: stubs[config.embedding_model])
    identities = {}
    with closing(VectorStore(db, config=cfg)) as vectors:
        for task, name in (("summary", model), ("chunk", chunk_model)):
            identity = EmbeddingIdentity.canonical(provider, name, revision, 2, "int8", "little", task)
            identities[task] = vectors.register_profile(name, provider, 2, revision=revision, dtype="int8", task=task)
            vec = stubs[name].embed_query("fact")
            if task == "summary":
                vectors.record_embedding(str(node), task, name, vec, identity=identity)
            else:
                for store_id, content in rows(db, "SELECT store_id, content FROM messages"):
                    vectors.record_chunk_embedding(f"{store_id}:0", name, vec, store_id=store_id, chunk_index=0,
                                                   char_start=0, char_end=len(content), token_estimate=len(content.split()),
                                                   identity=identity)
    if not missing_receipt:
        for task, identity in identities.items():
            _record_embedding_catchup(db, task, identity, 0)
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("PRAGMA journal_mode=DELETE").fetchone() == ("delete",)

    query = "xylophonically"
    assert not rows(db, "SELECT rowid FROM messages_fts WHERE messages_fts MATCH ?", (query,))
    assert not rows(db, "SELECT rowid FROM nodes_fts WHERE nodes_fts MATCH ?", (query,))

    def recall(path, reader_home):
        # The host tool supports cloud identities; the MCP reader deliberately
        # refuses cloud providers. Use its read-only engine/store classes directly.
        config = LCMConfig(**{**vars(cfg), "database_path": str(path)})
        with ExitStack() as stack, observe(stubs):
            store_conn = stack.enter_context(closing(open_readonly_connection(path)))
            dag_conn = stack.enter_context(closing(open_readonly_connection(path)))
            engine = ReaderEngine(config=config,
                                  store=ReadOnlyMessageStore(path, store_conn, config=config,
                                                             hermes_home=str(reader_home), stem_usable=True),
                                  dag=ReadOnlySummaryDAG(path, dag_conn), hermes_home=str(reader_home),
                                  lifecycle=None, provider_caches={})
            try:
                return json.loads(tools.lcm_recall({"query": query, "include": "all"}, engine=engine))
            finally:
                StoreReader(path, reader_home, config=config, environ={})._evict_pooled_vector_store()

    def assert_hits(answer):
        assert all(answer["provenance"]["coverage"][arm] in {"full", "full_approx"}
                   for arm in ("summary", "chunk")), answer
        assert any(hit["node_id"] == node for hit in answer["hits"] if "summary" in hit["arms"]), answer
        assert any(hit["store_id"] == message for hit in answer["hits"] if "chunk" in hit["arms"]), answer
        assert not any("fts" in hit["arms"] for hit in answer["hits"]), answer
        assert "catching up" not in answer.get("degraded_reason", ""), answer

    receipt_sql = "SELECT key, value FROM metadata WHERE key LIKE 'embedding_catchup:%' ORDER BY key"
    receipts = rows(db, receipt_sql)
    assert len(receipts) == (0 if missing_receipt else 2)
    source = recall(db, home)
    out = tmp_path / "out"
    before = db.read_bytes()
    if provider == "fastembed" and missing_receipt:
        assert not source["hits"] and all(source["provenance"]["coverage"][arm] == "none"
                                          for arm in ("summary", "chunk"))
        assert "catch-up receipt missing" in source["degraded_reason"]
        with pytest.raises(asof.AsofError, match="carried vectors unavailable"):
            asof.build(db, home / asof.PAYLOADS, turn, out, carry_vectors=True)
    else:
        assert_hits(source)
        asof.build(db, home / asof.PAYLOADS, turn, out, carry_vectors=True)
        built = out / asof.STORE
        assert_hits(recall(built, out / asof.HOME))
        assert rows(built, receipt_sql) == receipts
        assert check.verify(out) == []
        if provider == "fastembed":
            with closing(sqlite3.connect(built)) as conn, conn:
                conn.execute("DELETE FROM metadata WHERE key LIKE 'embedding_catchup:%'")
            assert "carried vectors unavailable" in check.verify(out)
    off = tmp_path / "off"
    asof.build(db, home / asof.PAYLOADS, turn, off)
    assert rows(off / asof.STORE, receipt_sql) == [] and check.verify(off) == []
    assert db.read_bytes() == before


@pytest.mark.parametrize("table,columns,values,reason", [
    ("lcm_embedding_meta", "embedded_id, embedded_kind, identity_hash", ("999999", "summary", "test"),
     "a summary vector has no kept node"),
    ("lcm_embedding_vectors", "embedded_id, identity_hash, vec", ("999999", "test", b"x"),
     "a summary vector has no kept node"),
    ("lcm_embedding_binary", "embedded_id, identity_hash, bits", ("999999", "test", b"x"),
     "a summary vector has no kept node"),
    ("lcm_chunk_meta", "chunk_id, identity_hash, store_id", ("999999:0", "test", 999999),
     "a chunk vector has no kept message"),
    ("lcm_chunk_vectors", "chunk_id, identity_hash, vec", ("999999:0", "test", b"x"),
     "a chunk vector has no kept message"),
    ("lcm_chunk_binary", "chunk_id, identity_hash, bits", ("999999:0", "test", b"x"),
     "a chunk vector has no kept message"),
])
def test_verify_rejects_vectors_without_kept_rows(main, tmp_path, table, columns, values, reason):
    from hermes_lcm.db_bootstrap import ensure_chunk_tables, ensure_embedding_tables

    folder = tmp_path / "moment"
    shutil.copytree(main.rebuilt, folder)
    with closing(sqlite3.connect(folder / asof.STORE)) as conn, conn:
        ensure_embedding_tables(conn)
        ensure_chunk_tables(conn)
        conn.execute(f"INSERT INTO {table} ({columns}) VALUES (?, ?, ?)", values)
    assert reason in check.verify(folder)
    with pytest.raises(asof.AsofError, match=reason):
        asof.open_check(folder / asof.STORE, folder / asof.HOME)
    with closing(sqlite3.connect(folder / asof.STORE)) as conn, pytest.raises(asof.AsofError, match=reason):
        asof.check_indexes(conn)


@pytest.fixture
def chunk_identity_source(tmp_path):
    db, home = small_store(tmp_path / "s")
    with fixture.Clock() as clock, ExitStack() as stack:
        w = fixture.Writer(db, home, clock, stack)
        message = w.say("a", "a", "user", "ordinary fact")
        turn = w.say("a", "a", "user", "cut")
    chunk = f"{message}:0"
    with closing(sqlite3.connect(db)) as conn, conn:
        assert conn.execute("PRAGMA journal_mode=DELETE").fetchone() == ("delete",)
        asof.create_vector_tables(conn)
        conn.execute("INSERT INTO lcm_chunk_meta (chunk_id, identity_hash, store_id) VALUES (?, ?, ?)",
                     (chunk, "a", message))
        conn.execute("INSERT INTO lcm_chunk_vectors VALUES (?, ?, ?)", (chunk, "a", b"a"))
        conn.execute("INSERT INTO lcm_chunk_binary VALUES (?, ?, ?)", (chunk, "a", b"a"))
    return db, home, turn, chunk


def test_carry_chunk_vectors_requires_matching_identity(chunk_identity_source, tmp_path):
    db, home, turn, chunk = chunk_identity_source
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("INSERT INTO lcm_chunk_vectors VALUES (?, ?, ?)", (chunk, "b", b"b"))
        conn.execute("INSERT INTO lcm_chunk_binary VALUES (?, ?, ?)", (chunk, "b", b"b"))
    out = tmp_path / "out"
    asof.build(db, home / asof.PAYLOADS, turn, out, carry_vectors=True)
    for table in ("lcm_chunk_meta", "lcm_chunk_vectors", "lcm_chunk_binary"):
        assert rows(out / asof.STORE, f"SELECT chunk_id, identity_hash FROM {table} ORDER BY 1, 2") == [(chunk, "a")]
    assert check.verify(out) == []


def test_verify_rejects_chunk_vector_without_matching_identity(chunk_identity_source, tmp_path):
    db, home, turn, chunk = chunk_identity_source
    out = tmp_path / "out"
    asof.build(db, home / asof.PAYLOADS, turn, out, carry_vectors=True)
    assert check.verify(out) == []
    with closing(sqlite3.connect(out / asof.STORE)) as conn, conn:
        conn.execute("INSERT INTO lcm_chunk_vectors VALUES (?, ?, ?)", (chunk, "b", b"b"))
    assert "a chunk vector has no kept message" in check.verify(out)



@pytest.mark.parametrize("witness", ["provenance", "import", "both"])
@pytest.mark.parametrize("back", [True, False])
def test_deleted_summary_is_an_ordering_witness(tmp_path, witness, back):
    db, home = small_store(tmp_path / "s")
    with fixture.Clock(89) as clock, ExitStack() as stack:
        w = fixture.Writer(db, home, clock, stack)
        early = w.say("a", "a", "user", "early")
        if back:
            clock.tick(9)
            turn = w.say("a", "a", "user", "cut")  # T = 100
            clock.tick(1)  # witness at 102
        else:
            clock.tick(7)  # pre-T control: witness at 98, survivor at 99, turn at 100; no clock step
        late = w.summarize("witness", [early], "late witness", level=1 if witness != "import" else None)
        with w.store.connection as conn:
            conn.execute("UPDATE summary_nodes SET node_id = 10 WHERE node_id = ?", (late,))
            if witness != "import":
                conn.execute("UPDATE summary_node_provenance SET node_id = 10 WHERE node_id = ?", (late,))
            if witness != "provenance":
                conn.execute(IMPORT_NODES)
                conn.execute("INSERT INTO lcm_imported_summaries VALUES ('run', 'n10', 1, 'witness', 10, ?)",
                             (clock.now,))
                conn.execute("UPDATE summary_nodes SET created_at = 80 WHERE node_id = 10")
        clock.tick(-5 if back else 0)  # survivor at 98 after the step, otherwise at 99
        survivor = w.summarize("a", [early], "zqdeletedwitness", level=1)
        if not back:
            turn = w.say("a", "a", "user", "cut")
        w.dag.delete_session_nodes("witness")
    assert survivor == 11
    counts = asof.build(db, home / asof.PAYLOADS, turn, tmp_path / "out")
    assert rows(tmp_path / "out" / asof.STORE, "SELECT node_id FROM summary_nodes") == ([] if back else [(11,)])
    assert counts["summaries"] + sum(counts["left_out"]["summaries"].values()) == 2
    assert counts["left_out"]["summaries"][asof.AFTER if back else asof.DELETED] == 1
    assert rows(tmp_path / "out" / asof.STORE, "SELECT store_id FROM messages") == [(early,)]
    assert check.verify(tmp_path / "out", ["zqdeletedwitness"] if back else []) == []
    if witness == "both":  # both remnants count once, at the later time in either direction
        for provenance, imported in ((98, 102), (102, 98)):
            with closing(sqlite3.connect(db)) as conn, conn:
                conn.execute("UPDATE summary_node_provenance SET created_at = ? WHERE node_id = 10", (provenance,))
                conn.execute("UPDATE lcm_imported_summaries SET imported_at = ? WHERE target_node_id = 10", (imported,))
            counts = asof.build(db, home / asof.PAYLOADS, turn, tmp_path / f"both-{provenance}")
            assert counts["summaries"] == 0 and counts["left_out"]["summaries"][asof.AFTER] == 1
            assert sum(counts["left_out"]["summaries"].values()) == 2


def test_absent_references_are_not_inventory(tmp_path):
    db, payloads, turn, tools = gc_store(tmp_path / "s", "other")
    # The kept other conversation names a file never supplied in the snapshot.
    absent = "never-supplied.json"
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.execute("UPDATE messages SET content = ? WHERE store_id = ?",
                     (f"[Externalized tool output: missing; ref={absent}]", tools["other"]))
    cases = write_cases(tmp_path / "cases.jsonl", [{"turn": turn}])
    record = run.asof(db, payloads, cases, tmp_path / "out")
    count = record["moments"][0]
    assert count["payloads"] + sum(count["left_out"]["saved_results"].values()) == len(list(payloads.glob("*.json")))
    assert count["absent_references"] == 1
    assert run.verify(tmp_path / "out")[1] is False
    cases = write_cases(tmp_path / "answer.jsonl", [{"turn": turn, "kind": "old fact", "holds": tools["other"]}])
    assert run.asof(db, payloads, cases, tmp_path / "answer-out")["cases"][0]["reason"] == "saved result missing"


def test_payload_alias_refused_before_indexing(main, tmp_path, monkeypatch):
    live = tmp_path / "profiles" / "generated" / asof.PAYLOADS
    live.mkdir(parents=True)
    alias = tmp_path / "alias"
    alias.symlink_to(live, target_is_directory=True)
    cases = write_cases(tmp_path / "cases.jsonl", [{"turn": main.turn}])
    for name in ("direct", "entry", "index"):
        with pytest.raises(RehearsalError, match="possible live profile"):
            if name == "direct":
                asof.build(main.b, alias, main.turn, tmp_path / name)
            elif name == "entry":
                with monkeypatch.context() as patcher:
                    patcher.setattr(asof, "Index", lambda *a: pytest.fail("indexed before guard"))
                    run.asof(main.b, alias, cases, tmp_path / name)
            else:
                with closing(sqlite3.connect(main.b)) as conn:
                    asof.Index(conn, alias)
        assert not (tmp_path / name).exists()


@pytest.mark.parametrize("markers", [["äbc", "STRASSE"], ['A"B']])
def test_unicode_and_quoted_markers(main, tmp_path, markers):
    db = altered_copy(main.c, tmp_path, 'CREATE TABLE marker_text AS SELECT ? AS text', ('ÄBC Straße A"B',))
    payloads = tmp_path / "payloads"
    payloads.mkdir()
    (payloads / "text.json").write_text('ÄBC Straße A"B', encoding="utf-8")
    hits = check.marker_hits(db, payloads, markers)
    for i in range(len(markers)):
        assert f"marker {i} in a table" in hits
        assert f"marker {i} in the saved results" in hits
    assert check.contains(payloads / "text.json", ['äbc', 'STRASSE', 'A"B'], size=1) == {0, 1, 2}


def test_fixture_rotates_across_midpoint(tmp_path, monkeypatch):
    # Small fixture batches exercise both aligned and unaligned midpoints; no size run.
    for count in (20, 22):
        calls = []
        original = fixture.Writer.rotate
        with monkeypatch.context() as patcher:
            patcher.setattr(fixture.Writer, "rotate", lambda self, a, b: (calls.append((a, b)), original(self, a, b)))
            db, home = small_store(tmp_path / str(count))
            fixture.size_store(db, home, count, moments=2, batch=5)
        assert calls == [("big-a", "big-a2")]


def test_fixture_returns_only_user_turns(tmp_path):
    db, home = small_store(tmp_path / "s")
    with pytest.raises(ValueError, match="not enough person turns"):
        fixture.size_store(db, home, 20, moments=20, batch=1)
    db, home = small_store(tmp_path / "enough")
    turns = fixture.size_store(db, home, 20, moments=10, batch=1)
    assert turns and len(turns) == len(set(turns))
    assert all(rows(db, "SELECT role FROM messages WHERE store_id = ?", (turn,)) == [("user",)] for turn in turns)


def test_readme_commands_are_executable(main, tmp_path):
    import shlex
    readme = Path(run.__file__).with_name("README.md").read_text()
    commands = readme.split("```bash\n", 1)[1].split("```", 1)[0].replace("\\\n", "")
    env = {**os.environ, "SCRATCH": str(tmp_path), "STORE": str(main.b), "PAYLOADS": str(main.b_payloads),
           "CASES": str(write_cases(tmp_path / "cases.jsonl", [{"turn": main.turn}])),
           "HOME": str(tmp_path / "home"), "HERMES_HOME": str(tmp_path / "home")}
    env.pop("PRIVATE_WORDS_FILE", None)
    (tmp_path / "home").mkdir()
    ran = []
    for line in commands.splitlines():
        if "-m bench.instruments.memory_experiment.run" in line:
            line = line.replace("python -B", shlex.quote(sys.executable) + " -B")
            done = subprocess.run(["/bin/bash", "-c", line], cwd=REPO, env=env, capture_output=True, text=True, timeout=120)
            assert done.returncode == 0, done.stderr
            ran.append(line.split("-m bench.instruments.memory_experiment.run", 1)[1].split()[0])
    assert sorted(ran) == ["asof", "measure", "survey", "verify"]  # each example ran once; a misspelled one is not skipped


def test_repaired_publication_comparison_detects_change(main, monkeypatch):
    original = rows
    repaired = main.nodes["fragment"]
    columns = [r[1] for r in rows(main.c, "PRAGMA table_info(summary_node_provenance)")]
    def changed(db, sql, args=()):
        result = original(db, sql, args)
        if db == main.c and sql == "SELECT * FROM summary_node_provenance ORDER BY node_id":
            result = [tuple(value - 0.25 if i == columns.index("created_at") and row[0] == repaired else value
                            for i, value in enumerate(row)) for row in result]
        return result
    monkeypatch.setattr(sys.modules[__name__], "rows", changed)
    with pytest.raises(AssertionError):
        test_every_field_of_every_summary_and_the_links_match_the_stopped_replay(main)


def test_undated_links_and_relations_are_excluded(main, tmp_path):
    db = altered_copy(main.b, tmp_path, "UPDATE session_lineage SET created_at = NULL")
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE message_relations SET created_at = NULL")
        conn.execute("CREATE TABLE host_uid_bindings (store_id INTEGER, created_at REAL)")
        conn.execute("INSERT INTO host_uid_bindings VALUES (3, NULL)")
    counts = asof.build(db, main.b_payloads, main.turn, tmp_path / "out")
    built = tmp_path / "out" / asof.STORE
    assert rows(built, "SELECT count(*) FROM session_lineage WHERE created_at IS NULL") == [(0,)]
    assert rows(built, "SELECT count(*) FROM message_relations WHERE created_at IS NULL") == [(0,)]
    assert rows(built, "SELECT count(*) FROM host_uid_bindings") == [(0,)]
    rotations = len(rows(db, "SELECT key FROM metadata WHERE key LIKE 'rotation_predecessor_session:%'"))
    assert counts["links"] + sum(counts["left_out"]["links"].values()) == len(table_rows(db, "session_lineage")) + rotations
    assert counts["relations"] + sum(counts["left_out"]["relations"].values()) == sum(len(table_rows(db, t)) for t in asof.RELATIONS)
    with sqlite3.connect(built) as conn:
        conn.execute("INSERT INTO session_lineage(child_session_id, parent_session_id, source, created_at) "
                     "VALUES ('s2', 's1', 'test', NULL)")
        conn.execute("INSERT INTO host_uid_bindings VALUES (3, NULL)")
        conn.execute("INSERT INTO message_relations(store_id, kind, related_store_id, ordinal, created_at) "
                     "VALUES (3, 'reply_to', 1, 0, NULL)")
    problems = check.verify(tmp_path / "out")
    assert {"a link made at T or later", "a relation made at T or later", "a binding made at T or later"} <= set(problems)


@pytest.mark.parametrize("batch", [False, True])
def test_unknown_rows_stop_before_an_invalid_turn(main, tmp_path, batch):
    db = altered_copy(main.b, tmp_path / "unknown", "CREATE TABLE mystery AS SELECT 1 AS x")
    with pytest.raises(asof.AsofError, match="does not know holds rows"):
        if batch:
            cases = write_cases(tmp_path / "cases.jsonl", [{"turn": 999999}])
            run.asof(db, main.b_payloads, cases, tmp_path / "out")
        else:
            asof.build(db, main.b_payloads, 999999, tmp_path / "out")
    assert not (tmp_path / "out").exists()


PROBE = '''import json, os

FIXTURES = ("hermetic_session", "hermetic_module", "hermetic")


def pytest_collection_modifyitems(session, config, items):
    found = {}
    for item in items:
        def ours(name):
            defs = item._fixtureinfo.name2fixturedefs.get(name) or ()
            closest = os.path.realpath(defs[-1].func.__code__.co_filename) if defs else None
            return name in item.fixturenames and closest == os.environ["HERMETIC_CONFTEST"]

        entry = found.setdefault(os.path.realpath(str(item.path)), {"tests": 0, "covered": 0})
        entry["tests"] += 1
        entry["covered"] += all(ours(name) for name in FIXTURES)
    with open(os.environ["HERMETIC_PROBE_OUT"], "w") as stream:
        json.dump(found, stream)
'''


def refusing_now():
    from bench.instruments.memory_experiment import claude_route

    refused = []
    for name in ("password_home", "system_temp"):
        try:
            getattr(claude_route, name)()
        except AssertionError:
            refused.append(name)
    return refused


REFUSED_AT_IMPORT = refusing_now()  # at this module's import: before any fixture of any scope


def test_the_real_folders_refuse_from_the_conftests_import():
    """Row 59: a module's own top level sees the real home and temp folder refuse (the conftest refuses at its
    import, in every worker), not only code that runs inside a fixture."""
    assert REFUSED_AT_IMPORT == ["password_home", "system_temp"]


@pytest.fixture(scope="module")
def seen_at_module_scope():
    """What code at module scope sees (as ``built``, ``stores`` or ``ran`` do), before any test's own fixture."""
    return SimpleNamespace(home=os.environ.get("HOME"), hermes_home=os.environ.get("HERMES_HOME"), refused=refusing_now(),
                           git={name: os.environ.get(name) for name in ("GIT_CONFIG_NOSYSTEM", "GIT_CONFIG_GLOBAL")})


def test_every_test_of_the_folder_runs_off_the_real_home(tmp_path, tmp_path_factory, seen_at_module_scope):
    """Owner ruling: no test of this folder, and no fixture of any scope, runs with the shell's own home. Code at
    module scope saw the session's private folder, refusing real-folder functions and Git kept off any system or
    global config; this test's HOME is its own; and every test file of the folder (nested folders and both naming
    forms included) is collected, and each of its tests takes the folder's three fixtures (the conftest's, not
    stand-ins of the same names). The live test opts out of the per-test HOME only, by its file and name."""
    from bench.instruments.memory_experiment.tests import conftest

    base = os.environ["MEMORY_EXPERIMENT_TEST_HOME"]  # the session's folder, set at the conftest's import
    seen = seen_at_module_scope
    assert seen.home == base and not Path(seen.home).is_relative_to(tmp_path), seen.home
    assert seen.hermes_home == seen.home and seen.refused == ["password_home", "system_temp"]
    assert seen.git == {"GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull}
    assert Path(os.environ["HOME"]).is_relative_to(tmp_path) and os.environ["HERMES_HOME"] == os.environ["HOME"]
    (tmp_path / "hermetic_probe.py").write_text(PROBE, encoding="utf-8")
    folder = Path(__file__).resolve().parent
    files = sorted({os.path.realpath(path) for pattern in ("test_*.py", "*_test.py") for path in folder.rglob(pattern)})
    out, temp = tmp_path / "probe.json", tmp_path / "temp"
    temp.mkdir()
    env = {"PATH": "/usr/bin:/bin", "HOME": os.environ["HOME"], "HERMES_HOME": os.environ["HOME"], "TMPDIR": str(temp),
           "PYTHONPATH": os.pathsep.join([str(tmp_path), os.environ.get("PYTHONPATH", "")]),
           "PYTHONDONTWRITEBYTECODE": "1", "HERMETIC_PROBE_OUT": str(out),
           "HERMETIC_CONFTEST": os.path.realpath(folder / "conftest.py")}
    done = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "hermetic_probe", "-p",
                           "no:cacheprovider", "-p", "no:xdist", *files],
                          cwd=folder.parents[3], env=env, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.returncode
    assert not list(temp.glob("me-home*"))  # its session's folder, made at the conftest's import, removed at its end
    found = json.loads(out.read_text())
    assert sorted(found) == files  # every test file found is collected and checked: a new one included
    for name, entry in found.items():  # the opt-out is by file and name inside the fixture: every test takes it
        assert entry["tests"] and entry["covered"] == entry["tests"], (name, entry)
    assert conftest.OPTED_OUT == ((folder / "test_route.py", "test_live_one_case_through_the_whole_chain"),)


def test_live_one_case_through_the_whole_chain(tmp_path):
    """The live test's name in another file: not exempt (the opt-out is its file and its name together); this test
    runs with its own temporary HOME and the refusals, as every other test does."""
    from bench.instruments.memory_experiment import claude_route

    assert os.environ.get("HOME") == os.environ.get("HERMES_HOME") == str(tmp_path / "hermetic-home")
    for name in ("password_home", "system_temp"):
        with pytest.raises(AssertionError, match="a test reached for a real folder"):
            getattr(claude_route, name)()


def test_the_live_tests_exemption_is_this_folders_own_file_only():
    from bench.instruments.memory_experiment.tests import conftest

    here, name = Path(__file__).resolve().parent, "test_live_one_case_through_the_whole_chain"
    assert conftest.opted_out(SimpleNamespace(path=here / "test_route.py", originalname=name))
    assert not conftest.opted_out(SimpleNamespace(path=here / "nested" / "test_route.py", originalname=name))
