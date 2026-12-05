"""An event-span store remains writable by the pinned rollback reader."""

from contextlib import closing
import sqlite3

from hermes_lcm.dag import SummaryDAG, SummaryNode
from tests.compat.helpers import PREVIOUS_GA, run_old


OLD_SEED = r'''
from hermes_lcm.dag import SummaryDAG, SummaryNode
from hermes_lcm.store import MessageStore

messages = MessageStore(db)
dag = SummaryDAG(db)
try:
    source = messages.append("S", {"role": "user", "content": "Synthetic source", "timestamp": 1768219200.0})
    node = dag.add_node(SummaryNode(session_id="S", summary="Synthetic legacy summary", source_ids=[source]))
    print(json.dumps({"node": node, "source": source}))
finally:
    dag.close()
    messages.close()
'''

OLD_READ_WRITE_REPLAY = r'''
from hermes_lcm.dag import SummaryNode

options["fresh_tail_count"] = 2
engine = LCMEngine(config=LCMConfig(**options), hermes_home=home)
try:
    engine.on_session_start("S", conversation_id="S", context_length=200000)
    rows = engine._store.get_session_messages("S")
    source = rows[0]["store_id"]
    assert engine._dag.get_node(int(data)).summary == "Synthetic current summary"
    node = engine._dag.add_node(SummaryNode(session_id="S", summary="Synthetic rollback summary", source_ids=[source]))
    assert engine._dag.get_node(node).source_ids == [source]
    view = [{"role": "user", "content": "Synthetic source", "timestamp": 1768219200.0},
            {"role": "assistant", "content": "Synthetic response", "timestamp": 1768219201.0}]
    engine.ingest(view)
    replayed = engine._store.get_session_messages("S")
    engine.ingest(view)
    assert engine._store.get_session_messages("S") == replayed
    assert any(row["content"] == "Synthetic response" for row in replayed)
    print(json.dumps({"node": node, "messages": [row["store_id"] for row in replayed]}))
finally:
    engine.shutdown()
'''


def spans(conn):
    return {node: (earliest, latest, state) for node, earliest, latest, state in conn.execute(
        "SELECT node_id, event_earliest_at, event_latest_at, event_span_state FROM summary_nodes"
    )}


def test_previous_ga_upgrades_with_legacy_nodes_pending(tmp_path, old_tree, host_root):
    old = run_old(old_tree(PREVIOUS_GA), tmp_path, host_root, OLD_SEED)
    path = tmp_path / "lcm.db"
    with closing(SummaryDAG(path)) as dag:
        assert dag.get_node(old["node"]).source_ids == [old["source"]]
        assert spans(dag.connection) == {old["node"]: (None, None, None)}
        assert [row[2] for row in dag.connection.execute("PRAGMA index_info(idx_nodes_session_event_latest)")] == [
            "session_id", "event_latest_at",
        ]


def test_previous_ga_can_read_write_and_replay_candidate_store(tmp_path, old_tree, host_root):
    old = run_old(old_tree(PREVIOUS_GA), tmp_path, host_root, OLD_SEED)
    path = tmp_path / "lcm.db"
    with closing(SummaryDAG(path)) as dag:
        current = dag.add_node(SummaryNode(session_id="S", summary="Synthetic current summary", source_ids=[old["source"]]))
        assert spans(dag.connection)[current] == (1768219200.0, 1768219200.0, "exact")

    rollback = run_old(old_tree(PREVIOUS_GA), tmp_path, host_root, OLD_READ_WRITE_REPLAY, data=str(current))
    with closing(SummaryDAG(path)) as dag:
        assert dag.get_node(current).summary == "Synthetic current summary"
        assert dag.get_node(rollback["node"]).summary == "Synthetic rollback summary"
        assert spans(dag.connection) == {
            old["node"]: (None, None, None), current: (1768219200.0, 1768219200.0, "exact"),
            rollback["node"]: (None, None, None),
        }
    with closing(sqlite3.connect(path)) as conn:
        assert [row[0] for row in conn.execute("SELECT store_id FROM messages WHERE session_id = 'S' ORDER BY store_id")] == rollback["messages"]
        assert conn.execute("PRAGMA integrity_check").fetchone() == ("ok",)
