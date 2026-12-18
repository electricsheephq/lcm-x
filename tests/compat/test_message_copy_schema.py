"""#3259: the additive ``lcm_message_copy`` side table, forward and rollback (I5).

The table is created only by ``/lcm doctor dedupe mark``. A store written by the previous GA gains it without any
change to existing rows or the schema version, and the previous GA still opens, reads and ingests a store that has it.
"""

import hashlib
import sqlite3

from hermes_lcm.message_copy import mark_copies
from hermes_lcm.store import message_copy_table_exists
from tests.compat.helpers import PREVIOUS_GA, READERS, open_engine, run_old

VIEW = [{"role": "user", "content": "Synthetic copy request.", "timestamp": 1.0},
        {"role": "assistant", "content": "Synthetic copy response.", "timestamp": 2.0}]
OLD_TURN = r'''
engine = LCMEngine(config=LCMConfig(**options), hermes_home=home)
try:
    engine.on_session_start("S", platform="cli", context_length=200_000, conversation_id="conv")
    view = [{"role": "user", "content": "Synthetic copy request.", "timestamp": 1.0},
            {"role": "assistant", "content": "Synthetic copy response.", "timestamp": 2.0}]
    if mode == "rollback":
        stored = [row["content"] for row in engine._store.get_session_messages("S")]
        assert stored[:2] == [m["content"] for m in view], stored
        view = [{"role": "user", "content": c, "timestamp": float(i + 1)} if i % 2 == 0 else
                {"role": "assistant", "content": c, "timestamp": float(i + 1)} for i, c in enumerate(stored)]
        view.append({"role": "user", "content": "Synthetic rollback turn.", "timestamp": float(len(view) + 1)})
    engine.ingest(view)
    rows = engine._store.get_session_messages("S")
    print(json.dumps({"rows": [[r["store_id"], r["role"], r["content"]] for r in rows]}))
finally:
    engine.shutdown()
'''


def _snapshot(conn, tables):
    result = {}
    for table in tables:
        rows = sorted(repr(tuple(row)) for row in conn.execute(f'SELECT * FROM "{table}"'))
        result[table] = (len(rows), hashlib.sha256(repr(rows).encode()).hexdigest())
    return result


def test_previous_ga_store_gains_copy_table_without_row_changes(tmp_path, old_tree, host_root):
    report = run_old(old_tree(PREVIOUS_GA, READERS), tmp_path, host_root, OLD_TURN, mode="seed")
    engine = open_engine(tmp_path)
    try:
        store, conn = engine._store, engine._store.connection
        assert [[r["store_id"], r["role"], r["content"]] for r in store.get_session_messages("S")] == report["rows"]
        # A plain open of the current release does not create the table.
        assert not message_copy_table_exists(conn)
        source, conversation = conn.execute(
            "SELECT source, conversation_id FROM messages WHERE session_id='S' ORDER BY store_id LIMIT 1").fetchone()
        # Same session, source and conversation: a byte-equal copy of the first row.
        store.append_batch("S", [dict(VIEW[0])], source=source, conversation_id=conversation)
        tables = {r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")}
        before = _snapshot(conn, tables)
        version = conn.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()
        result = mark_copies(store)
        assert result["complete"]
        assert message_copy_table_exists(conn)
        assert _snapshot(conn, tables) == before
        assert conn.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone() == version
        first, copy = (r["store_id"] for r in store.get_session_messages("S") if r["content"] == VIEW[0]["content"])
        assert conn.execute("SELECT copy_of FROM lcm_message_copy WHERE store_id=?", (copy,)).fetchone() == (first,)
        assert conn.execute("SELECT copy_of FROM lcm_message_copy WHERE store_id=?", (first,)).fetchone() == (None,)
    finally:
        engine.shutdown()


def test_previous_ga_reads_and_ingests_with_copy_table(tmp_path, old_tree, host_root):
    engine = open_engine(tmp_path)
    try:
        engine.ingest(VIEW)
        mark_copies(engine._store)
        marked = engine._store.connection.execute("SELECT COUNT(*) FROM lcm_message_copy").fetchone()[0]
        assert marked == 2
    finally:
        engine.shutdown()
    report = run_old(old_tree(PREVIOUS_GA, READERS), tmp_path, host_root, OLD_TURN, mode="rollback")
    assert [row[2] for row in report["rows"]][-1] == "Synthetic rollback turn."
    with sqlite3.connect(tmp_path / "lcm.db") as conn:
        assert conn.execute("SELECT COUNT(*) FROM lcm_message_copy").fetchone()[0] == 2
