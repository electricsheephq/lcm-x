"""#3324 review (Sol, merge delta): the head-copy proofs must read a layout that predates the observation column.

Main's read-only views (#3337) open stores whose messages table lacks observed_at, ingested_at or
observed_at_source. The head-copy candidate reader and the carrier stamp match named observed_at directly, so a
summary-shaped user row made date-bounded search and the message window raise. Every path must answer, and the
original user turn always comes back.
"""
import logging
from datetime import datetime, timedelta, timezone

import pytest

from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryDAG, SummaryNode
from hermes_lcm.readonly_store import ReadOnlyMessageStore
from hermes_lcm.store import MessageStore

DAY1 = datetime(2026, 1, 12, 12, tzinfo=timezone.utc)
DAY2, DAY5 = DAY1 + timedelta(days=1), DAY1 + timedelta(days=4)


def _stores(home):
    store = MessageStore(":memory:", hermes_home=str(home))
    dag = SummaryDAG(":memory:")
    for (stmt,) in dag.connection.execute(
            "SELECT sql FROM sqlite_master WHERE tbl_name='summary_nodes' AND sql IS NOT NULL ORDER BY type DESC"):
        if stmt.startswith("CREATE TABLE"):
            store.connection.execute(stmt)
    dag.connection.close()
    dag._conn = store.connection
    return store, dag


def _insert(store, content):
    return store.connection.execute(
        "INSERT INTO messages(session_id,source,conversation_id,role,content,timestamp,ingested_at,observed_at,"
        "observed_at_source) VALUES ('S','unknown','','user',?,?,?,?,'host_message_timestamp')",
        (content, DAY5.timestamp(), DAY5.timestamp(), DAY2.timestamp()),
    ).lastrowid


@pytest.mark.parametrize("missing", [(), ("observed_at",), ("ingested_at", "observed_at_source"),
                                     ("ingested_at", "observed_at", "observed_at_source")])
@pytest.mark.parametrize("marked", [True, False])
def test_head_copy_proofs_read_a_layout_without_observed_at(tmp_path, missing, marked):
    logging.disable(logging.CRITICAL)
    store, dag = _stores(tmp_path)
    try:
        conn = store.connection
        first = _insert(store, "kiln original user turn")
        node_id = dag.add_node(SummaryNode(session_id="S", depth=0, summary="kiln current summary", source_ids=[first],
                                           expand_hint="node link", created_at=DAY5.timestamp()))
        _insert(store, f"[Recent Summary (d0, node {node_id})]\nkiln current summary\n[Expand for details: node link]")
        store._ensure_identity_anchor_schema()
        if marked:
            conn.execute("INSERT INTO message_relations(store_id,kind) VALUES (2,'generated_unproven')")
        conn.execute("DROP INDEX IF EXISTS idx_msg_conversation_observed")
        for column in missing:
            conn.execute(f"ALTER TABLE messages DROP COLUMN {column}")
        conn.commit()
        conn.execute("PRAGMA query_only=ON")
        reader = ReadOnlyMessageStore(":memory:", conn, config=LCMConfig(), hermes_home=str(tmp_path),
                                      stem_usable=False)
        bound = {"time_from": (DAY5 if "observed_at" in missing else DAY2).timestamp()}
        fts = reader.search("kiln", "S", **bound, _memory={})
        reader._fts_usable = False
        like = reader.search("kiln", "S", **bound, _memory={})
        window = reader.load_session_window("S", anchor_store_id=1)
        for rows in (fts, like, window):
            assert first in [row["store_id"] for row in rows]
        reader._conn = None
    finally:
        logging.disable(logging.NOTSET)
        dag._conn = None
        store.close()
