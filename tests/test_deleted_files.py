"""Doctor must leave a restorable copy and preserve references outside the selected chats."""
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

from hermes_lcm import command
from hermes_lcm.dag import SummaryDAG, SummaryNode
from hermes_lcm.expand_tools import lcm_expand
from hermes_lcm.externalize import externalize_ingest_payload, maybe_externalize_tool_output
from hermes_lcm.session_patterns import compile_session_patterns
from hermes_lcm.store import MessageStore
from hermes_lcm.vector_store import VectorStore
from tests import test_chunk_vector_store as chunks


def make_engine(root):
    path = root / "lcm.db"
    config = SimpleNamespace(large_output_externalization_enabled=True, doctor_clean_apply_enabled=True,
                             embeddings_enabled=False, large_output_externalization_path="")
    return SimpleNamespace(_store=MessageStore(path), _dag=SummaryDAG(path), _session_id="kept", _config=config,
                           current_session_id="kept", _hermes_home=str(root),
                           _compiled_ignore_session_patterns=compile_session_patterns(["gone"]),
                           _compiled_stateless_session_patterns=[], backup_dir=lambda: root / "backups")


@pytest.fixture
def engine(tmp_path):
    e = make_engine(tmp_path)
    yield e
    e._dag.close()
    e._store.close()


def payload(e, word, session="gone", ingest=False):
    save = externalize_ingest_payload if ingest else maybe_externalize_tool_output
    item = save("a " * 1200 + word + " b" * 1200, session_id=session, config=e._config,
                hermes_home=e._hermes_home, **({} if ingest else dict(tool_call_id=word[:2], force=True)))
    return item["path"], item["placeholder"]


def expand(e, path, session="gone"):
    return json.loads(lcm_expand(dict(externalized_ref=path.name, session_id=session), engine=e))


def backup(answer):
    assert "status: ok" in answer, answer
    return Path(next(line[13:] for line in answer.splitlines() if line.startswith("backup_path: ")))


@pytest.mark.parametrize("first", ["a", "b"])
def test_clean_leaves_the_other_stores_files_in_the_shared_folder(tmp_path, first):
    a, b = [make_engine(tmp_path / name) for name in "ab"]
    try:
        for e in (a, b):
            e._config.large_output_externalization_path = str(tmp_path / "outputs")
        cleaner, peer = (a, b) if first == "a" else (b, a)
        mine, _ = payload(cleaner, "mine")
        cleaner._store.append("gone", dict(role="user", content="delete me"))
        theirs, stub = payload(peer, "theirs", "other")
        peer._store.append("other", dict(role="user", content=stub))
        view, _ = payload(cleaner, "view", "kept")
        cleaner._store.append("kept", dict(role="user", content="hello"))
        preview = command._doctor_clean_text(cleaner)
        answer = command._doctor_clean_apply_text(cleaner)
        assert not mine.exists() and theirs.exists() and view.exists()
        for report in (preview, answer):
            assert f"1 file(s), {theirs.stat().st_size} bytes in {theirs.parent}" in report
            assert "another database" in report
    finally:
        for e in (a, b):
            e._dag.close()
            e._store.close()


@pytest.mark.parametrize("rotations", [1, 2])
def test_rotated_chat_can_open_every_file_left_only_in_its_view(tmp_path, rotations):
    from tests.harness import engine_context

    with engine_context(tmp_path, window=60000, session_id="cron_S", conversation_id="thread",
                        doctor_clean_apply_enabled=True, embeddings_enabled=False) as e:
        view = [payload(e, f"fruit{i}", "cron_S") for i in range(32)]
        e._store.append("cron_S", dict(role="user", content="old question"))
        for successor in ("S2", "S3")[:rotations]:
            e.on_session_start(successor, platform="cli", conversation_id="thread", context_length=60000,
                               boundary_reason="compression", old_session_id=e.current_session_id)
        e._store.append(successor, dict(role="user", content="continue"))
        e._compiled_ignore_session_patterns = compile_session_patterns(["cron_S"])

        def opened():
            return sum(f"fruit{i}" in json.loads(e.handle_tool_call(
                "lcm_expand", {"externalized_ref": path.name})).get("content", "") for i, (path, _) in enumerate(view))

        assert opened() == 32
        answer = command._doctor_clean_apply_text(e)
        backup(answer)
        assert e._store.get_session_count("cron_S") == 0
        assert opened() == 32
        assert "Kept 32 shared files" in answer


def test_reference_queries_do_not_grow_with_the_number_of_files(tmp_path, monkeypatch):
    connect = command.sqlite3.connect

    def queries(count):
        e = make_engine(tmp_path / str(count))
        try:
            e._store.append("gone", dict(role="user", content="old question"))
            e._store.append("kept", dict(role="user", content="still here"))
            for i in range(count):
                payload(e, f"fruit{i}")
            statements = []

            def traced(*args, **kwargs):
                conn = connect(*args, **kwargs)
                conn.set_trace_callback(statements.append)
                return conn

            e._store.connection.set_trace_callback(statements.append)
            with monkeypatch.context() as patch:
                patch.setattr(command.sqlite3, "connect", traced)
                answer = command._doctor_clean_apply_text(e)
            assert f"Moved {count} files" in answer, answer
            return sum(sql.lstrip().startswith("SELECT") for sql in statements)
        finally:
            e._dag.close()
            e._store.close()

    assert queries(1) == queries(100)


def test_reference_appended_after_the_scan_keeps_the_file(engine, monkeypatch):
    path, stub = payload(engine, "latefruit")
    engine._store.append("gone", dict(role="user", content="old question"))
    scan = command._still_named

    def append_after_read(conn, *args):
        scan(conn, *args)
        if conn is not engine._store.connection:
            engine._store.append("kept", dict(role="user", content=stub))

    monkeypatch.setattr(command, "_still_named", append_after_read)
    answer = command._doctor_clean_apply_text(engine)
    assert "Kept 1 shared files" in answer and path.exists()


@pytest.mark.parametrize("call_id", ["ordinary", 'a"b', "c\\d"])
def test_branch_keeps_file_named_after_a_session_in_tool_arguments(engine, call_id):
    parent = "20261229_101500_ab12cd"
    engine._compiled_ignore_session_patterns = compile_session_patterns([parent])
    item = maybe_externalize_tool_output("fruit " * 900, session_id=parent, tool_call_id=call_id,
                                         config=engine._config, hermes_home=engine._hermes_home, force=True)
    engine._store.append(parent, dict(role="tool", tool_call_id=call_id, content=item["placeholder"]))
    arguments = json.dumps(dict(session_id=parent, externalized_ref=item["path"].name))
    call = dict(id="x", type="function", function=dict(name="lcm_expand", arguments=arguments))
    engine._store.record_session_lineage("branch", parent, source="branch")
    engine._store.append("branch", dict(role="assistant", content="", tool_calls=[call]))
    backup(command._doctor_clean_apply_text(engine))
    assert item["path"].exists() and engine._store.get_session_count(parent) == 0


@pytest.mark.parametrize("replay", [False, True])
def test_summary_of_another_chat_keeps_the_deleted_sessions_file(engine, replay):
    path, stub = payload(engine, "peachfinch")
    data = json.loads(path.read_text())
    engine._store.append("gone", dict(role="tool", tool_call_id=data["tool_call_id"],
                                      content=data["content"] if replay else stub))
    kept = engine._store.append("kept", dict(role="user", content="fruit"))
    engine._dag.add_node(SummaryNode(session_id="kept", summary=stub, source_ids=[kept]))
    answer = command._doctor_clean_apply_text(engine)
    assert "1 shared files" in answer
    assert "peachfinch" in expand(engine, path)["content"]


def test_retained_chat_keeps_its_vector_search_answers(tmp_path, monkeypatch):
    from hermes_lcm import embedding_provider, tools
    from tests.harness import engine_context
    from tests.test_issue_1192_mcp_reader import HashProvider, MODEL, PROVIDER, _seed_vectors

    provider = HashProvider()
    for module in (embedding_provider, tools):
        monkeypatch.setattr(module, "resolve_provider", lambda *_a, **_kw: provider)
    with engine_context(tmp_path, window=64000, session_id="kept", ignore_session_patterns=["gone"],
                        embedding_provider=PROVIDER, embedding_model=MODEL, embeddings_enabled=True,
                        doctor_clean_apply_enabled=True) as e:
        nodes, messages = {}, {}
        for session, word in (("kept", "orchard"), ("gone", "opalstingray")):
            row = e._store.append(session, dict(role="user", content=word))
            messages[row] = word
            nodes[e._dag.add_node(SummaryNode(session_id=session, summary=word, source_ids=[row]))] = word
        _seed_vectors(e._store.db_path, e._config, nodes, messages)

        def hits():
            answers = []
            for mode in ("semantic", "hybrid"):
                args = dict(query="orchard", mode=mode, session_scope="current")
                answer = json.loads(e.handle_tool_call("lcm_grep", args))
                assert answer["results"] and not answer["degraded_to_fts"], answer
                answers.append(answer["results"])
            # Recall searches every chat. Compare the kept answers, including their scores and order.
            answer = json.loads(e.handle_tool_call("lcm_recall", dict(query="orchard")))
            kept = [hit for hit in answer["hits"] if hit["session_id"] == "kept"]
            assert kept and answer["provenance"]["coverage"]["summary"] == "full", answer
            return answers, kept, len(answer["hits"]) - len(kept)

        grep, recall, removed = hits()
        assert removed
        backup(command._doctor_clean_apply_text(e))
        assert hits() == (grep, recall, 0)


def test_no_candidates_reports_old_files_and_rebuilds_indexes(engine):
    path, _ = payload(engine, "opalstingray")
    c = engine._store.connection
    row = engine._store.append("old", dict(role="user", content="myrtlefalcon"))
    node = engine._dag.add_node(SummaryNode(session_id="old", summary="old", source_ids=[row]))
    vs = VectorStore(engine._store.db_path)
    vs.register_profile("test", "mock", 2)
    vs.record_embedding(node, "summary", "test", [1., 0.], identity=vs.capture_identity("test"))
    vs.register_profile(chunks.MODEL, chunks.PROVIDER, chunks.DIM, task="chunk")
    chunks._write(vs, f"{row}:0", row, 0, [1., 0., 0., 0.])
    vs.archive_chunks_for_messages([row])
    vs.close()
    c.execute("DELETE FROM summary_nodes")
    c.execute("DELETE FROM messages WHERE session_id='old'")
    c.commit()
    answer = command._doctor_clean_apply_text(engine)
    assert path.exists() and "another database" in answer
    for family in ("embedding", "chunk"):
        for suffix in ("vectors", "meta", "binary"):
            assert not c.execute(f"SELECT * FROM lcm_{family}_{suffix}").fetchall()
    assert not any(b"myrtlefalcon" in p.read_bytes() for p in path.parent.parent.glob("lcm.db*") if p.is_file())


@pytest.mark.parametrize("enabled", [False, True])
def test_deleted_vectors_are_gone_and_mixed_summaries_stay(engine, enabled):
    e = engine
    e._config.embeddings_enabled = enabled
    gone, kept = [e._store.append(s, dict(role="user", content=s)) for s in ("gone", "kept")]
    child, other = [e._dag.add_node(SummaryNode(session_id=s, source_ids=[i], summary=s))
                    for s, i in [("gone", gone), ("kept", kept)]]
    mixed = [e._dag.add_node(SummaryNode(session_id=s, depth=1, source_type="nodes",
                                        source_ids=[child, other], summary="shared")) for s in ("gone", "kept")]
    vs = VectorStore(e._store.db_path)
    vs.register_profile("test", "mock", 2)
    vs.register_profile(chunks.MODEL, chunks.PROVIDER, chunks.DIM, task="chunk")
    for row, node in [(gone, child), (kept, other)]:
        vs.record_embedding(node, "summary", "test", [1., 0.], identity=vs.capture_identity("test"))
        chunks._write(vs, f"{row}:0", row, 0, [1., 0., 0., 0.])
    vs.close()
    answer = command._doctor_clean_apply_text(e)
    c = e._store.connection
    assert c.execute("SELECT store_id FROM lcm_chunk_meta").fetchall() == [(kept,)], answer
    assert c.execute("SELECT embedded_id FROM lcm_embedding_vectors").fetchall() == [(str(other),)]
    assert all(e._dag.get_node(n) for n in mixed)
    assert "2 shared summaries" in answer


def test_low_space_leaves_the_chat_and_file(engine, monkeypatch):
    path, text = payload(engine, "opalstingray")
    engine._store.append("gone", dict(role="user", content=text))
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
    assert "space" in command._doctor_clean_apply_text(engine)
    assert engine._store.get_session_count("gone") == 1 and path.exists()


@pytest.mark.parametrize("state", ["retry", "missing", "rotated"])
def test_move_failure_retries_unless_backup_folder_removed(engine, monkeypatch, state):
    path, text = payload(engine, "opalstingray")
    engine._store.append("gone", dict(role="user", content=text))
    original = path.read_bytes()
    with monkeypatch.context() as patch:
        def refuse(*args):
            raise OSError("read only")

        patch.setattr(shutil, "move", refuse)
        answer = command._doctor_clean_apply_text(engine)
    folder = Path(str(backup(answer)) + ".files")
    assert "1 could not be moved" in answer and path.read_bytes() == original
    assert "gone" not in json.dumps(engine._store.read_metadata_json("clean_files_pending"))
    if state == "rotated":
        from hermes_lcm.externalize import reassign_externalized_payloads
        assert reassign_externalized_payloads("gone", "kept", config=engine._config, hermes_home=engine._hermes_home)
        backup(command._doctor_clean_apply_text(engine))
        assert "content" in expand(engine, path, "kept")
        return
    if state == "missing":
        folder.rmdir()
        engine._store.append("gone", dict(role="user", content="another chat"))
        answer = command._doctor_clean_apply_text(engine)
        assert "status: ok" in answer and "missing" in answer and str(folder) in answer
        assert engine._store.get_session_count("gone") == 0 and path.exists()
        assert not engine._store.connection.execute("SELECT 1 FROM metadata WHERE key='clean_files_pending'").fetchone()
        return
    assert str(folder) in command._doctor_clean_apply_text(engine)
    assert (folder / path.name).read_bytes() == original and not path.exists()


def exercise_files(root, seed):
    from hermes_lcm import prep_file
    from hermes_lcm.leaf_prep import PreparedLeaf, PreparedMerge
    from tests.harness import engine_context
    from tests.test_deleted_words import survivors

    home = root / "home"
    custom = str(home / "own") if seed % 2 else ""
    words = [f"opalstingray{seed}", f"heronvelvet{seed}", f"amethystbadger{seed}", f"stoatpeach{seed}"]
    with engine_context(root, window=64000, session_id="kept", ignore_session_patterns=["gone"],
                        large_output_externalization_path=custom, embeddings_enabled=False,
                        doctor_clean_apply_enabled=True) as e:
        c = e._store.connection
        gone, text = payload(e, words[0], ingest=bool(seed % 3))
        old, _ = payload(e, "olderfile", "earlier")
        shared, stub = payload(e, "commonresult", "kept")
        prepared, mark = payload(e, "preparedresult", ingest=True)
        other, hint = payload(e, "hintresult", ingest=True)
        raw, _ = payload(e, "rawresult", "kept")
        data = json.loads(raw.read_text())
        sentinel = home / "history.txt"
        sentinel.write_text("untouched")
        unknown = raw.parent / "settings.json"
        unknown.write_text("unrelated")
        kept = e._store.append_batch("kept", [
            dict(role="user", content="orchard " + ("枝木森 " * (seed % 4))),
            dict(role="assistant", content="", tool_calls=[dict(id="r", type="function",
                 function=dict(name="read", arguments=json.dumps({"path": stub})))]),
            dict(role="tool", tool_call_id=data["tool_call_id"], content=data["content"]),
        ])
        node = e._dag.add_node(SummaryNode(session_id="kept", summary="orchard summary", source_ids=kept,
                                           expand_hint=hint))
        leaves = [PreparedLeaf("kept", "kept", 0, tuple(kept), "a", "b", mark, 0, "test", 20, 1)]
        merges = [PreparedMerge((node,), 0, "s", "r", mark, 1, "m")]
        assert prep_file.save(e._store.db_path, "kept", leaves if seed % 2 else [], [] if seed % 2 else merges)
        ids = e._store.append_batch("gone", [dict(role="user", content=words[2] + " " + text),
                                              dict(role="assistant", content=words[1] + stub)])
        gone_node = e._dag.add_node(SummaryNode(session_id="gone", summary=words[3], source_ids=ids))
        vs = VectorStore(e._store.db_path)
        vs.register_profile("test", "mock", 2)
        vs.register_profile(chunks.MODEL, chunks.PROVIDER, chunks.DIM, task="chunk")
        for row, n in [(ids[0], gone_node), (kept[0], node)]:
            vs.record_embedding(n, "summary", "test", [1., 0.], identity=vs.capture_identity("test"))
            chunks._write(vs, f"{row}:0", row, 0, [1., 0., 0., 0.])
        vs.close()
        saved = {p: p.read_bytes() for p in (shared, prepared, other, raw, old, unknown, sentinel,
                                              prep_file._file(e._store.db_path, "kept"))}
        originals = {gone: gone.read_bytes()}
        tables = ["messages", "summary_nodes", "lcm_chunk_meta", "lcm_chunk_vectors", "lcm_chunk_binary",
                  "lcm_embedding_meta", "lcm_embedding_vectors", "lcm_embedding_binary"]

        def rows(conn):
            return {t: conn.execute(f"SELECT * FROM {t} ORDER BY 1").fetchall() for t in tables}

        def answers():
            results = {}
            for name, field, args in (
                ("lcm_grep", "results", {"query": "orchard"}),
                ("lcm_grep", "results", {"query": "commonresult", "content_scope": "externalized"}),
                ("lcm_recall", "hits", {"query": "orchard"}),
                ("lcm_expand_query", "evidence", {"query": "orchard", "prompt": "What grew?", "output": "evidence"}),
                ("lcm_recent", "sections", {"period": "today"}),
                ("lcm_load_session", "messages", {"session_id": "kept"}),
            ):
                answer = json.loads(e.handle_tool_call(name, args))
                assert answer.get(field), answer
                results[name, args.get("query")] = answer[field]
            for p in (shared, prepared, other, raw):
                assert expand(e, p, json.loads(saved[p])["session_id"])["content"] == json.loads(saved[p])["content"]
            return results

        before, kept_rows, found = rows(c), survivors(c), answers()
        e._config.embeddings_enabled = bool(seed % 2)
        answer = command._doctor_clean_apply_text(e)
        e._config.embeddings_enabled = False
        copy = backup(answer)
        assert "2 shared files" in answer and "1 file(s)" in answer, answer
        assert survivors(c) == kept_rows and answers() == found
        assert all(p.read_bytes() == content for p, content in saved.items())
        assert not gone.exists() and "not found" in expand(e, gone)["error"]
        for t, values in rows(c).items():
            if t.startswith("lcm_"):
                assert values == [row for row in before[t] if str(row[0]).split(":")[0] == str(kept[0])], t
        for p in root.rglob("*"):
            if p.is_file() and copy.parent not in p.parents:
                assert not any(w.encode() in p.read_bytes() for w in words), p
        assert c.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        restore = root / "restored"
        restore.mkdir()
        shutil.copyfile(copy, restore / "lcm.db")
        for p, content in originals.items():
            src = Path(str(copy) + ".files") / p.name
            assert src.read_bytes() == content
            shutil.copyfile(src, p)
        restored = MessageStore(restore / "lcm.db")
        try:
            assert rows(restored.connection) == before
            reader = SimpleNamespace(_store=restored, _config=e._config, current_session_id="kept",
                                     _hermes_home=str(home))
            assert words[0] in expand(reader, gone)["content"]
        finally:
            restored.close()


@pytest.mark.parametrize("seed", [0, 1])
def test_restore_includes_the_saved_files_while_other_chats_keep_their_answers(tmp_path, seed):
    exercise_files(tmp_path, seed)


@pytest.mark.parametrize("point", ["backup", "delete", "rebuild", "intent", "committed", "first_move",
                                   "second_move", "clear", "vacuum", "checkpoint"])
def test_kill_and_rerun_complete_the_original_backup(tmp_path, point):
    import signal
    import subprocess
    import sys

    if not hasattr(signal, "SIGKILL"):
        pytest.skip("requires SIGKILL")
    e = make_engine(tmp_path)
    live, content = payload(e, "cherryfern", "kept")
    e._store.append("kept", dict(role="user", content=content))
    original = {}
    for word in ("opalstingray", "sablepuma"):
        path, text = payload(e, word)
        e._store.append("gone", dict(role="user", content="myrtlefalcon " + text))
        original[path.name] = path.read_bytes()
    e._dag.close()
    e._store.close()
    worker = """
import os, signal, sys, types, pathlib, shutil
root, path, point = sys.argv[1:]
sys.path.insert(0, root)
package = types.ModuleType("hermes_lcm")
package.__path__ = [root]
sys.modules["hermes_lcm"] = package
from hermes_lcm import command, store
from tests.test_deleted_files import make_engine
e = make_engine(pathlib.Path(path))
def stop(*args, **kwargs):
    os.kill(os.getpid(), signal.SIGKILL)
def trace(sql):
    if sql.startswith({"delete":"DELETE FROM messages WHERE", "rebuild":"INSERT INTO messages_fts(messages_fts)",
                       "intent":"INSERT INTO metadata VALUES('clean_files_pending'",
                       "clear":"DELETE FROM metadata WHERE key='clean_files_pending'",
                       "vacuum":"VACUUM"}.get(point,"never")):
        stop()
e._store.connection.set_trace_callback(trace)
if point == "backup":
    command._delete_clean_candidates_atomically = stop
if point == "committed":
    command._finish_clean = stop
if point == "checkpoint":
    store.held_checkpoint = stop
move, count = shutil.move, 0
def interrupted(*args):
    global count
    move(*args)
    count += 1
    if point == ("first_move" if count == 1 else "second_move"):
        stop()
shutil.move = interrupted
print(command._doctor_clean_apply_text(e))
"""
    p = subprocess.run([sys.executable, "-B", "-c", worker, str(Path(__file__).parents[1]), str(tmp_path), point],
                       timeout=30)
    assert p.returncode == -signal.SIGKILL
    e = make_engine(tmp_path)
    try:
        first, = e.backup_dir().glob("*.sqlite3")
        committed = point not in ("backup", "delete", "rebuild", "intent")
        assert e._store.get_session_count("gone") == (0 if committed else 2)
        assert e._store.get_session_count("kept") == 1
        rerun = backup(command._doctor_clean_apply_text(e))
        folder = Path(str(first if committed else rerun) + ".files")
        assert {f.name: f.read_bytes() for f in folder.iterdir()} == original
        assert e._store.get_session_count("gone") == 0
        assert "cherryfern" in expand(e, live, "kept")["content"]
        assert e._store.connection.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert not any(b"myrtlefalcon" in p.read_bytes() for p in tmp_path.glob("lcm.db*") if p.is_file())
    finally:
        e._dag.close()
        e._store.close()


@pytest.mark.parametrize("kind", ["result", "data_uri", "wrapped"])
def test_expand_opens_references_in_tool_results_and_the_current_objective(tmp_path, monkeypatch, kind):
    import base64
    import random
    import re
    from hermes_lcm import engine
    from tests.harness import engine_context, host_call

    rng = random.Random(5)

    def words(n):
        return " ".join(rng.choices("river stone apple window ledger copper signal harbor".split(), k=n))

    def encoded(n):
        return base64.b64encode(rng.randbytes(n)).decode()

    monkeypatch.setattr(engine, "summarize_with_escalation", lambda **k: ("Older summary of the work.", 1))
    result = kind == "result"
    with engine_context(tmp_path, window=60000 if result else 40000, session_id="S", conversation_id="c",
                        fresh_tail_count=4, background_leaf_prep_enabled=False, background_merge_prep_enabled=False,
                        depth_target_ratio=0.0, **({} if result else dict(max_assembly_tokens=9000))) as e:
        view = [dict(role="system", content="You are an agent.")]
        if not result:
            raw = encoded(4000)
            blob = "data:image/png;base64," + raw[:900] if kind == "data_uri" else "\n" + "\n".join(
                raw[i:i+76] for i in range(0, len(raw), 76)) + "\n"
            view += [dict(role="user", content="hello"), dict(role="assistant", content="hi"),
                     dict(role="user", content="please inspect this screenshot " + blob + " and tell me what is wrong")]
        seen = {}
        for turn in range(40 if result else 60):
            body = words(900) + " " + encoded(3300) + " end" if result else words(700)
            call = dict(id=f"t{turn}", type="function", function=dict(name="read_file", arguments="{}"))
            pair = [dict(role="assistant", content="running", tool_calls=[call]),
                    dict(role="tool", tool_call_id=call["id"], content=body)]
            if result:
                pair = [dict(role="user", content=f"q{turn} " + words(40)), *pair,
                        dict(role="assistant", content=f"a{turn} " + words(40))]
            view = host_call(e, view + pair).view
            for m in view:
                text = str(m.get("content"))
                if (result and m["role"] == "tool") or (not result and "Current user objective" in text):
                    for ref in re.findall(r"\bref=([^;\]\s]+)", text):
                        if ref not in seen:
                            reply = e.handle_tool_call("lcm_expand", {"externalized_ref": ref})
                            seen[ref] = "content" in json.loads(reply)
        assert len(seen) == (31 if result else 1)
        assert sum(seen.values()) == len(seen)


def test_clean_removes_private_names_and_keeps_shared_rollback_marks(engine):
    from hermes_lcm import db_bootstrap
    from tests.test_deleted_words import remaining

    s = engine._store
    s.ensure_ingest_ledger()
    c = s.connection
    db_bootstrap.ensure_temporal_rollup_tables(c)
    sid, conv = "contact:identifier_77", "old-conversation-23"
    engine._compiled_ignore_session_patterns = compile_session_patterns([sid, "gone"])
    row = s.append(sid, dict(role="user", content="fruit"))
    engine._dag.add_node(SummaryNode(session_id=sid, summary="fruit", source_ids=[row]))
    s.append("gone", dict(role="user", content="old"))
    s.append("kept", dict(role="user", content="new"))
    c.executemany("INSERT INTO lcm_lifecycle_state(conversation_id,current_session_id,last_finalized_session_id) "
                  "VALUES(?,?,?)", [(conv, sid, sid), ("active", "kept", "gone")])
    c.executemany("INSERT INTO lineage_marks(lineage,max_store_id) VALUES(?,9)",
                  [("provisional:" + sid,), ("0123456789abcdef:gone",)])
    c.execute("INSERT INTO ledger_meta VALUES('session_lineage:kept','0123456789abcdef:gone')")
    c.executemany("INSERT INTO ledger_meta VALUES(?, '9')",
                  [("emission_recovered:" + tag + ":" + sid,) for tag in ("provisional", "0123456789abcdef")])
    other = "emission_recovered:0123456789abcdef:prefix:gone"
    c.execute("INSERT INTO ledger_meta VALUES(?, '9')", (other,))
    keep = [("compaction_telemetry:active", "{}"), ("retained_user_anchor:prefix:gone", "{}"),
            ("rotation_predecessor_session:kept", '"gone"'), ("rotation_predecessor_session:gone", '"older"')]
    c.executemany("INSERT INTO metadata VALUES(?,?)", keep + [
        ("compaction_telemetry:" + conv, conv), ("compaction_commit_proof:" + sid, sid)])
    c.commit()
    backup(command._doctor_clean_apply_text(engine))
    assert set(keep) <= set(c.execute("SELECT key,value FROM metadata"))
    assert c.execute("SELECT value FROM ledger_meta WHERE key=?", (other,)).fetchone() == ("9",)
    assert c.execute("SELECT lineage FROM lineage_marks").fetchall() == [("0123456789abcdef:gone",)]
    assert not {p: hits for p, hits in remaining(Path(s.db_path).parent, [sid, conv]).items()
                if p.startswith("lcm.db")}


def test_branch_message_and_dated_summary_each_keep_a_file(engine):
    from hermes_lcm import db_bootstrap

    c = engine._store.connection
    db_bootstrap.ensure_temporal_rollup_tables(c)
    first, stub = payload(engine, "first")
    second, hint = payload(engine, "second")
    engine._store.append("gone", dict(role="user", content="fruit"))
    engine._store.append("branch", dict(role="user", content=stub))
    c.execute("INSERT INTO lcm_rollups(period_kind,period_start,scope,summary,status) "
              "VALUES('day','2026-01-01','branch',?,'ready')", (hint,))
    c.commit()
    backup(command._doctor_clean_apply_text(engine))
    assert first.exists() and second.exists()
