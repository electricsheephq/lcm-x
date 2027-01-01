"""A search miss isn't enough. Check the bytes while the store is still open."""
import random
import sqlite3
from types import SimpleNamespace

import pytest

from hermes_lcm import command
from hermes_lcm.dag import SummaryDAG, SummaryNode
from hermes_lcm.store import MessageStore


def remaining(root, markers):
    files = {path.name: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    return {name: counts for name, data in files.items()
            if (counts := {word: data.count(word.encode()) for word in markers if word.encode() in data})}


def survivors(conn):
    return {
        "messages": conn.execute("SELECT * FROM messages WHERE session_id!='gone' ORDER BY store_id").fetchall(),
        "nodes": conn.execute("SELECT * FROM summary_nodes WHERE session_id!='gone' ORDER BY node_id").fetchall(),
        **{name: conn.execute(f"SELECT rowid FROM {name} WHERE {name} MATCH 'orchard' ORDER BY rowid").fetchall()
           for name in ("messages_fts", "messages_fts_stem", "nodes_fts")},
    }


def exercise(root, route, seed):
    rng = random.Random(seed)
    db = root / "lcm.db"
    s = MessageStore(db)
    dag = SummaryDAG(db)
    c = s.connection
    markers = ["zephyrwombat", "ivoryfinch", "mapleweasel", "dolphinfern"]
    try:
        for i in range(rng.randint(2, 5)):
            kept = s.append_batch(f"kept{i}", [{"role": "user", "content": f"orchard {rng.random()}"}
                                               for _ in range(rng.randint(1, 25))])
            dag.add_node(SummaryNode(session_id=f"kept{i}", summary="orchard", source_ids=kept))
        ids = s.append_batch("gone", [{"role": "user", "content": markers[0] + " x" * rng.randint(1, 500)}
                                      for _ in range(rng.randint(1, 60))])
        c.execute("UPDATE messages SET sender_id=?, tool_calls=? WHERE store_id=?",
                  (markers[1], '["' + markers[2] + '"]', ids[0]))
        c.commit()
        if route == "doctor":
            dag.add_node(SummaryNode(session_id="gone", summary=markers[3], source_ids=ids))
        else:
            markers.pop()  # Messages-only deletion expressly keeps the DAG, including its coverage notes.
        before = survivors(c)
        assert all(before.values())
        assert c.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0
        assert all(word.encode() in db.read_bytes() for word in markers)
        c.execute("PRAGMA main.secure_delete=OFF")  # Don't depend on the build default or the trigram setup.
        if route == "doctor":
            engine = SimpleNamespace(_store=s, _session_id="kept0")
            assert command._delete_clean_candidates_atomically(engine, {"gone"})["messages_deleted"] == len(ids)
        else:
            assert s.delete_session_messages("gone") == len(ids)
        assert c.execute("PRAGMA main.secure_delete").fetchone()[0] == 0
        assert not c.execute("SELECT rowid FROM messages_fts WHERE messages_fts MATCH ?", markers[:1]).fetchall()
        assert survivors(c) == before
        for name in ("messages_fts", "messages_fts_stem", "nodes_fts"):
            assert c.execute(f"SELECT v FROM {name}_config WHERE k='version'").fetchone()[0] == 4
        assert c.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        return remaining(root, [*markers, "gone"])
    finally:
        dag.close()
        s.close()


@pytest.mark.parametrize("route", ["store", "doctor"])
def test_deleted_words_leave_the_database_and_journal(tmp_path, route):
    assert exercise(tmp_path, route, 102) == {}


def test_reader_defers_cleanup_until_reopen(tmp_path):
    db = tmp_path / "lcm.db"
    s = MessageStore(db)
    s.append("gone", {"role": "user", "content": "meadowpuffin"})
    reader = sqlite3.connect(db)
    try:
        reader.execute("BEGIN")
        assert reader.execute("SELECT content FROM messages").fetchone() == ("meadowpuffin",)
        assert s.delete_session_messages("gone") == 1
        assert reader.execute("SELECT content FROM messages").fetchone() == ("meadowpuffin",)
        assert s.connection.execute("SELECT 1 FROM metadata WHERE key='deleted_words_pending'").fetchone()
    finally:
        reader.close()
        s.close()
    reopened = MessageStore(db)
    try:
        assert not reopened.connection.execute("SELECT 1 FROM metadata WHERE key='deleted_words_pending'").fetchone()
        assert not remaining(tmp_path, ["meadowpuffin"])
    finally:
        reopened.close()


@pytest.mark.parametrize("nested", [False, True])
def test_failed_delete_leaves_the_searchable_chat_and_pragma_unchanged(tmp_path, nested):
    from contextlib import nullcontext

    s = MessageStore(tmp_path / "lcm.db")
    c = s.connection
    try:
        s.append("gone", {"role": "user", "content": "meadowpuffin"})
        c.execute("PRAGMA main.secure_delete=FAST")
        c.execute("CREATE TRIGGER refuse AFTER DELETE ON messages BEGIN SELECT RAISE(ABORT,'no'); END")
        with s.atomic() if nested else nullcontext(), pytest.raises(sqlite3.IntegrityError, match="no"):
            s.delete_session_messages("gone")
        assert c.execute("PRAGMA main.secure_delete").fetchone() == (2,)
        assert c.execute("SELECT content FROM messages_fts WHERE messages_fts MATCH 'meadowpuffin'").fetchall() == [
            ("meadowpuffin",)]
        assert not c.execute("SELECT 1 FROM metadata WHERE key='deleted_words_pending'").fetchone()
    finally:
        s.close()


@pytest.mark.parametrize("point", ["before_commit", "committed", "merging"])
def test_restart_after_kill_keeps_the_transaction_boundary(tmp_path, point):
    import signal
    import subprocess
    import sys
    from pathlib import Path

    worker = """
import os, signal, sys, types
root, db, point = sys.argv[1:]
package = types.ModuleType("hermes_lcm")
package.__path__ = [root]
sys.modules["hermes_lcm"] = package
from hermes_lcm import store
s = store.MessageStore(db)
def stop(*args, **kwargs):
    os.kill(os.getpid(), signal.SIGKILL)
if point == "before_commit":
    s.connection.create_function("stop_here", 0, stop)
    s.connection.execute("CREATE TEMP TRIGGER stop AFTER DELETE ON messages BEGIN SELECT stop_here(); END")
elif point == "committed":
    store.session_purges_committed = stop
else:
    store.held_checkpoint = stop
s.delete_session_messages("gone")
"""
    db = tmp_path / "lcm.db"
    s = MessageStore(db)
    s.append("kept", dict(role="user", content="stillhere"))
    s.append("gone", dict(role="user", content="meadowpuffin"))
    s.close()
    if not hasattr(signal, "SIGKILL"):
        pytest.skip("requires SIGKILL")
    p = subprocess.run([sys.executable, "-B", "-c", worker, str(Path(__file__).parents[1]), str(db), point], timeout=30)
    assert p.returncode == -signal.SIGKILL
    s = MessageStore(db)
    try:
        assert s.connection.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert s.connection.execute("SELECT content FROM messages WHERE session_id='kept'").fetchall() == [("stillhere",)]
        if point == "before_commit":
            assert s.get_session_count("gone") == 1
        else:
            assert s.get_session_count("gone") == 0
            assert not remaining(tmp_path, ["meadowpuffin"])
    finally:
        s.close()
