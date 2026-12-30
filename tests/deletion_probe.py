"""Opt-in Linux measurements on generated stores. Run with -s and this file explicitly."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import threading
from time import perf_counter
from types import SimpleNamespace

import pytest

from hermes_lcm import command, db_bootstrap, prep_file, store as sm
from hermes_lcm.dag import SummaryDAG, SummaryNode
from hermes_lcm.externalize import maybe_externalize_tool_output
from hermes_lcm.vector_store import VectorStore

INDEXES = ("messages_fts", "messages_fts_stem", "nodes_fts")
NEEDLE = "quokkaumbrawren"


def checkpoint(c):
    assert c.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0


def bench_case(path, method):
    store = sm.MessageStore(path)
    peer = sm.MessageStore(path)
    peer.connection.execute("PRAGMA busy_timeout=60000")
    c = store.connection
    c.execute("PRAGMA main.secure_delete=ON")
    ready = threading.Event()
    entered = threading.Event()
    elapsed = []

    def store_turn():
        ready.wait(30)
        t = perf_counter()
        entered.set()
        peer.append("peer", {"role": "user", "content": "another turn"}, token_estimate=2)
        elapsed.append(perf_counter() - t)

    writer = threading.Thread(target=store_turn)
    writer.start()
    start = perf_counter()
    c.execute("BEGIN IMMEDIATE")
    ready.set()
    assert entered.wait(1)
    if method == "secure":
        for name in INDEXES:
            c.execute(f"INSERT INTO {name}({name},rank) VALUES('secure-delete',1)")
    c.execute("DELETE FROM messages WHERE session_id='gone'")
    if method in ("optimize", "rebuild"):
        for name in INDEXES:
            c.execute(f"INSERT INTO {name}({name}) VALUES(?)", (method,))
    c.commit()
    longest = perf_counter() - start
    if method == "merge":
        for name in INDEXES:
            pages = -32
            while True:
                previous = c.total_changes
                tick = perf_counter()
                c.execute(f"INSERT INTO {name}({name},rank) VALUES('merge',?)", (pages,))
                c.commit()
                longest = max(longest, perf_counter() - tick)
                if c.total_changes - previous < 2:
                    break
                pages = 32
    if method == "historical":
        for name in INDEXES:
            c.execute(f"INSERT INTO {name}({name}) VALUES('rebuild')")
        c.commit()
        c.execute("VACUUM")
        longest = perf_counter() - start
    took = perf_counter() - start
    writer.join()
    assert elapsed
    checkpoint(c)
    versions = [c.execute(f"SELECT v FROM {name}_config WHERE k='version'").fetchone()[0] for name in INDEXES]
    assert not c.execute("SELECT rowid FROM messages_fts WHERE messages_fts MATCH ?", (NEEDLE,)).fetchall()
    print(method, "ms/turn/peak", *(round(t * 1000, 2) for t in (took, elapsed[0], longest)),
          "formats", versions, "remaining", path.read_bytes().count(NEEDLE.encode()), flush=True)
    peer.close()
    store.close()


@pytest.mark.parametrize("size", [1000, 100000, 660000])
def test_methods(tmp_path, size):
    print("SIZE", size, sqlite3.sqlite_version)
    store = sm.MessageStore(tmp_path / "base.db")
    SummaryDAG(store.db_path).close()
    c = store.connection
    c.execute("PRAGMA wal_autocheckpoint=0")
    for start in range(0, size, 10000):
        c.executemany("INSERT INTO messages(session_id,role,content,timestamp) VALUES(?,'user',?,1)",
                      (("gone" if i < 60 else "kept",
                        (NEEDLE if i < 60 else "other") + f" chat about an apple orchard and the price of fruit {i}")
                       for i in range(start, min(start + 10000, size))))
        c.commit()
    checkpoint(c)
    for method in ("main", "optimize", "rebuild", "merge", "secure", "historical"):
        if method == "secure" and sqlite3.sqlite_version_info < (3, 42):
            continue
        path = tmp_path / "copy.db"
        with closing(sqlite3.connect(path)) as dest:
            c.backup(dest)
        bench_case(path, method)
    store.close()


def scan(root, words):
    found = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and "backups" not in path.relative_to(root).parts:
            data = path.read_bytes()
            found[str(path.relative_to(root))] = {k: data.count(v.encode()) for k, v in words.items() if v.encode() in data}
    return found


def shadows(c, words):
    return {name: {k: data.count(v.encode()) for k, v in words.items() if v.encode() in data}
            for name in (*INDEXES, "messages_fts_tri") if sm._records_has_table(c, name + "_data")
            for data in [b"".join(row[0] for row in c.execute(f"SELECT block FROM {name}_data") if row[0])]}


@pytest.mark.parametrize("route", ["store", "doctor"])
def test_inventory(tmp_path, route, monkeypatch):
    from hermes_lcm.engine import LCMEngine
    from hermes_lcm.leaf_prep import PreparedLeaf
    from hermes_lcm.session_patterns import compile_session_patterns
    from hermes_lcm.summary_prefix import legacy_coverage_key
    from tests import test_records_sidecar as records, test_chunk_vector_store as chunks

    words = dict(text=NEEDLE, args="bismuthxray", result="cobalthorn", sender="dormouseopal",
                 file="elkmarzipan", summary="fawnquartz", mixed="gazellefern", day="hibiscusharp",
                 week="irisotter", month="jasperquill", prep="krakensun", record="lynxbrass", ledger="marmotbell",
                 note="narwhalchord", tri="雪鷺虹", wal="ploverzinc", stem="ravenpuff", meta="sableoath")
    path = tmp_path / "lcm.db"
    s = sm.MessageStore(path)
    c = s.connection
    dag = SummaryDAG(path)
    config = SimpleNamespace(large_output_externalization_enabled=True, doctor_clean_apply_enabled=True,
                             embeddings_enabled=True, large_output_externalization_path=str(tmp_path / "outputs"))
    engine = SimpleNamespace(_store=s, _dag=dag, _session_id="kept", _config=config,
                             _compiled_ignore_session_patterns=compile_session_patterns(["gone"]),
                             _compiled_stateless_session_patterns=[], backup_dir=lambda: tmp_path / "backups")
    engine._archive_chunks_for_messages = LCMEngine._archive_chunks_for_messages.__get__(engine)
    engine._purge_embeddings_for_nodes = LCMEngine._purge_embeddings_for_nodes.__get__(engine)
    hit = maybe_externalize_tool_output("x " * 1200 + words["file"] + " y" * 1200, session_id="gone",
                                       tool_call_id="tc2", config=config, hermes_home=str(tmp_path), force=True)
    assert hit and words["file"] not in hit["placeholder"]
    kept = s.append_batch("kept", [dict(role="user", content=f"other orchard {i}") for i in range(400)])
    messages = [dict(role="user", content=words["text"] + " " + words["stem"] + "ing " + words["tri"]),
                dict(role="assistant", content="", tool_calls=[dict(id="tc", type="function",
                     function=dict(name="dummy", arguments=json.dumps(dict(name=words["args"]))))]),
                dict(role="tool", tool_call_id="tc", content=words["result"]),
                dict(role="tool", tool_call_id="tc2", content=hit["placeholder"])]
    ids = s.append_batch("gone", messages + [dict(role="user", content="noise " * 70) for _ in range(55)])
    s._catch_up_for_search()
    db_bootstrap.join_background_stem_backfills(10)
    c.execute("UPDATE messages SET sender_id=?, sender_source='chat' WHERE store_id=?", (words["sender"], ids[0]))
    c.commit()
    node = dag.add_node(SummaryNode(session_id="gone", summary=words["summary"], source_ids=ids))
    other = dag.add_node(SummaryNode(session_id="kept", summary="other chat", source_ids=kept))
    dag.add_node(SummaryNode(session_id="kept", depth=1, summary=words["mixed"], source_type="nodes",
                             source_ids=[node, other]))
    db_bootstrap.ensure_temporal_rollup_tables(c)
    db_bootstrap.ensure_temporal_rollup_invalidation_triggers(c)
    for kind in ("day", "week", "month"):
        rid = c.execute("INSERT INTO lcm_rollups(period_kind,period_start,scope,summary,status) "
                        "VALUES(?,'2026-01-01','gone',?,'ready')", (kind, words[kind])).lastrowid
        c.execute("INSERT INTO lcm_rollup_sources VALUES(?,?)", (rid, node))
    c.commit()
    s.write_metadata_json([legacy_coverage_key(node)], json.dumps(dict(line=words["note"])))
    s.write_metadata_json(["probe:gone"], json.dumps(dict(text=words["meta"])))
    s.ensure_ingest_ledger()
    c.execute("INSERT INTO occurrence_bindings(lineage,ordinal,store_id,identity_digest,stamp,disposition,view_seq) "
              "VALUES('gone',1,?,?,?,'stored',0)", (ids[0], b"d" * 16, words["ledger"]))
    c.commit()
    leaf = PreparedLeaf("gone", "gone", 0, tuple(ids), "a", "b", words["prep"], 0, "test", 20, 1)
    assert prep_file.save(path, "gone", [leaf], [])
    monkeypatch.setattr(sm, "_RECORDS_TABLES", {})
    records.register()
    writer = sm.open_records_writer(s)
    row = c.execute(f"SELECT {','.join(records.COLUMNS.values())} FROM messages WHERE store_id=?", (ids[0],)).fetchone()
    assert writer.insert(records.TABLE, dict(zip(records.COLUMNS, row), payload=words["record"])) is None
    writer.connection.execute("UPDATE test_records SET payload='new'")
    assert words["record"].encode() in Path(str(writer.path) + "-journal").read_bytes()
    writer.connection.rollback()
    writer.close()
    vs = VectorStore(path)
    vs.register_profile("test", "mock", 2)
    vs.record_embedding(node, "summary", "test", [1., 0.], identity=vs.capture_identity("test"))
    vs.register_profile(chunks.MODEL, chunks.PROVIDER, chunks.DIM, task="chunk")
    chunks._write(vs, f"{ids[0]}:0", ids[0], 0, [1., 0., 0., 0.])
    vs.close()
    checkpoint(c)
    s.append("gone", dict(role="user", content=words["wal"]))
    print(route, sqlite3.sqlite_version, "secure", c.execute("PRAGMA secure_delete").fetchone()[0])
    print("before integrity", c.execute("PRAGMA integrity_check").fetchall())
    before = scan(tmp_path, words)
    print("before", before, shadows(c, words))
    assert set().union(*(set(d) for d in before.values())) == set(words)
    if route == "doctor":
        response = command._doctor_clean_apply_text(engine)
        assert "messages_deleted: 60" in response, response
        assert any(words["text"].encode() in p.read_bytes() for p in (tmp_path / "backups").glob("*.sqlite3"))
    else:
        assert s.delete_session_messages("gone") == 60
    print("open", scan(tmp_path, words), "index", shadows(c, words))
    print("vector rows", [tuple(r) for r in c.execute("SELECT archived FROM lcm_chunk_meta")],
          c.execute("SELECT COUNT(*) FROM lcm_embedding_vectors").fetchone()[0])
    assert not c.execute("SELECT rowid FROM messages_fts WHERE messages_fts MATCH ?", (NEEDLE,)).fetchall()
    assert c.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
    assert not any(shadows(c, words)[name] for name in INDEXES[:2])
    if route == "doctor":
        assert "still contains" in response
        assert set(shadows(c, words)["nodes_fts"]) == {"mixed"}
    dag.close()
    s.close()
    after = scan(tmp_path, words)
    print("closed", after)
    allowed = {"mixed", "meta"}
    if route == "store":
        allowed.update(("summary", "note", "day", "week", "month", "file"))
    assert set().union(*(set(d) for d in after.values())) == allowed


@pytest.mark.parametrize("route", ["store", "doctor"])
def test_random_stores(tmp_path, route):
    from tests.test_deleted_words import exercise

    failures = []
    for seed in range(200):
        residue = exercise(tmp_path / str(seed), route, seed)
        if residue:
            failures.append((seed, residue))
    print("RESIDUE", route, len(failures), failures[:1])
    assert not failures


def test_ordinary_append(tmp_path):
    from statistics import median

    s = sm.MessageStore(tmp_path / "ordinary.db")
    rates = []
    for batch in range(11):
        start = perf_counter()
        for i in range(500):
            s.append("active", dict(role="user", content=f"chat {batch} about the apple orchard {i}"), token_estimate=8)
        rates.append(round((perf_counter() - start) * 2000, 2))
    print("APPEND us per row", rates, "median", median(rates))
    s.close()


@pytest.mark.parametrize("size", [1000, 100000, 660000])
def test_candidate_turn(tmp_path, size):
    path = tmp_path / "turn.db"
    s = sm.MessageStore(path)
    c = s.connection
    for start in range(0, size, 10000):
        c.executemany("INSERT INTO messages(session_id,role,content,timestamp) VALUES(?,'user',?,1)",
                      (("gone" if i < 60 else "kept",
                        (NEEDLE if i < 60 else "other") + f" chat about an apple orchard and the price of fruit {i}")
                       for i in range(start, min(start + 10000, size))))
        c.commit()
    checkpoint(c)
    peer = sm.MessageStore(path)
    ready = threading.Event()
    entered = threading.Event()
    elapsed = []

    def store_turn():
        assert ready.wait(30)
        t = perf_counter()
        entered.set()
        peer.append("peer", {"role": "user", "content": "another turn"}, token_estimate=2)
        elapsed.append(perf_counter() - t)

    def signal(sql):
        if sql.startswith("DELETE FROM messages WHERE") and not ready.is_set():
            ready.set()
            assert entered.wait(1)

    c.set_trace_callback(signal)
    writer = threading.Thread(target=store_turn)
    writer.start()
    start = perf_counter()
    assert s.delete_session_messages("gone") == 60
    took = perf_counter() - start
    writer.join()
    assert elapsed
    print("CANDIDATE", size, "ms/turn", round(took * 1000, 2), round(elapsed[0] * 1000, 2))
    print("pending", c.execute("SELECT value FROM metadata WHERE key='deleted_words_pending'").fetchall())
    after = scan(tmp_path, {"deleted": NEEDLE})
    print("bytes", after)
    assert not any(after.values())
    assert c.execute("SELECT count(*) FROM messages WHERE session_id='kept'").fetchone()[0] == size - 60
    peer.close()
    s.close()


@pytest.mark.parametrize("defect", ["skip_merge", "skip_checkpoint", "skip_blank", "skip_guard"])
def test_negative_controls(tmp_path, monkeypatch, defect):
    from tests.test_deleted_words import exercise, test_failed_delete_leaves_the_searchable_chat_and_pragma_unchanged
    from contextlib import nullcontext

    if defect == "skip_guard":
        monkeypatch.setattr(sm, "_sqlite_savepoint", lambda *a, **k: nullcontext())
        with pytest.raises(AssertionError):
            test_failed_delete_leaves_the_searchable_chat_and_pragma_unchanged(tmp_path, True)
        return
    if defect == "skip_merge":
        monkeypatch.setattr(sm, "_finish_deleted_words", lambda path: None)
    if defect == "skip_checkpoint":
        monkeypatch.setattr(sm, "held_checkpoint", lambda *a, **k: False)
    if defect == "skip_blank":
        def direct(c, predicate, args=()):
            return c.execute(f"DELETE FROM messages WHERE {predicate}", args)
        monkeypatch.setattr(sm, "delete_message_rows", direct)
    leaks = exercise(tmp_path, "store", 26)
    print(defect, leaks)
    assert leaks


def _main_checkpoint(conn, wait=0.2, mode="PASSIVE"):
    # Body from 2c38dfd0, the sole changed helper on an ordinary append after open.
    if not db_bootstrap.sqlite_wal_reset_affected():
        conn.execute(f"PRAGMA wal_checkpoint({mode})")
        return
    path = getattr(conn, "_lcm_path", "")
    if conn.in_transaction or not path:
        return
    target, use_uri = db_bootstrap.existing_sqlite_target(path)
    options = {"timeout": wait, "isolation_level": None}
    if use_uri:
        options["uri"] = True
    with closing(sqlite3.connect(target, **options)) as holder, closing(sqlite3.connect(target, **options)) as checkpointer:
        holder.execute("PRAGMA wal_autocheckpoint=0")
        holder.execute("BEGIN IMMEDIATE")
        try:
            checkpointer.execute("PRAGMA wal_checkpoint(PASSIVE)")
        finally:
            holder.execute("ROLLBACK")


def test_paired_append(tmp_path, monkeypatch):
    from statistics import median

    current = db_bootstrap.held_checkpoint
    stores = [sm.MessageStore(tmp_path / name) for name in ("main.db", "new.db")]
    times = [[], []]
    try:
        for i in range(24):
            for side in (i % 2, 1 - i % 2):
                helper = current if side else _main_checkpoint
                monkeypatch.setattr(db_bootstrap, "held_checkpoint", helper)
                monkeypatch.setattr(sm, "held_checkpoint", helper)
                start = perf_counter()
                for n in range(500):
                    stores[side].append("active", dict(role="user", content=f"chat {i} about the apple orchard {n}"),
                                        token_estimate=8)
                times[side].append(round(2000 * (perf_counter() - start), 2))
        print("paired us/row", times, "medians", list(map(median, times)),
              "total ratio", sum(times[1]) / sum(times[0]), "paired median ratio",
              median(new / old for old, new in zip(*times)))
    finally:
        for store in stores:
            store.close()


def test_file_stores(tmp_path):
    from tests.test_deleted_files import exercise_files

    for seed in range(200):
        exercise_files(tmp_path / str(seed), seed)


@pytest.mark.parametrize("defect", ["open_loose", "skip_move", "ignore_prepared", "lose_shared", "keep_vectors"])
def test_file_controls(tmp_path, monkeypatch, defect):
    from hermes_lcm import maintenance
    from tests import test_deleted_files as checks

    e = checks.make_engine(tmp_path)
    try:
        if defect == "open_loose":
            monkeypatch.setattr(maintenance, "stored_original", lambda *args: True)
            with pytest.raises(AssertionError):
                checks.test_expand_refuses_a_loose_file_even_with_its_original_session(e)
        if defect == "skip_move":
            monkeypatch.setattr(command.shutil, "move", lambda *args: None)
            with pytest.raises(AssertionError):
                checks.test_no_candidates_still_moves_old_files_and_rebuilds_indexes(e)
        if defect == "ignore_prepared":
            refs = command.file_references
            monkeypatch.setattr(command, "file_references", lambda s: ((i, r) for i, r in refs(s) if i is not None))
            with pytest.raises(AssertionError):
                checks.exercise_files(tmp_path / "prepared", 1)
        if defect == "lose_shared":
            def skip(c, scope):
                c.execute("CREATE TEMP TABLE clean_shared(id INTEGER PRIMARY KEY)")
                return 0
            monkeypatch.setattr(command, "_shared_summaries", skip)
            with pytest.raises(AssertionError):
                checks.test_deleted_vectors_are_gone_and_mixed_summaries_stay(e, False)
        if defect == "keep_vectors":
            monkeypatch.setattr(VectorStore, "purge_embedding_batch_on_connection", lambda *args: 0)
            with pytest.raises(AssertionError):
                checks.test_deleted_vectors_are_gone_and_mixed_summaries_stay(e, False)
    finally:
        e._dag.close()
        e._store.close()
