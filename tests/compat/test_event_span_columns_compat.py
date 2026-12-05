"""Check event-span stores against pinned rollback readers."""

from contextlib import closing
import sqlite3

import pytest

from hermes_lcm.dag import SummaryDAG, SummaryNode
from hermes_lcm.store import MessageStore
from tests.compat.helpers import PREVIOUS_GA, READERS, run_old


ROLLBACK_READER_PINS = {
    PREVIOUS_GA: READERS[PREVIOUS_GA],
    "v0.29.0": "c13dea3783bdbd1aab52d83dff5d009bfade0bd2",
    "v0.30.0": "6260c31fbce11e4cd542878f1f6a37410d678ae8",
}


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


OLD_SEARCH = r'''
from contextlib import closing
from hermes_lcm.dag import SummaryDAG

with closing(SummaryDAG(db)) as dag:
    hits = dag.search("zebra", session_id="S", limit=3, sort=data)
    print(json.dumps([[hit.node_id, hit.search_rank] for hit in hits]))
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


@pytest.mark.parametrize("reader", [PREVIOUS_GA, "v0.29.0"])
def test_legacy_reader_can_read_write_and_replay_candidate_store(tmp_path, old_tree, host_root, reader):
    old = run_old(old_tree(PREVIOUS_GA), tmp_path, host_root, OLD_SEED)
    path = tmp_path / "lcm.db"
    with closing(SummaryDAG(path)) as dag:
        current = dag.add_node(SummaryNode(session_id="S", summary="Synthetic current summary", source_ids=[old["source"]]))
        assert spans(dag.connection)[current] == (1768219200.0, 1768219200.0, "exact")

    rollback = run_old(old_tree(reader, ROLLBACK_READER_PINS), tmp_path, host_root, OLD_READ_WRITE_REPLAY, data=str(current))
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


@pytest.mark.parametrize("sort", ["relevance", "hybrid"])
@pytest.mark.parametrize(
    ("reader", "expected_order"),
    [(PREVIOUS_GA, [5, 4, 3]), ("v0.29.0", [5, 4, 3]), ("v0.30.0", [3, 2, 1])],
)
def test_rollback_search_order_with_event_spans(tmp_path, old_tree, host_root, reader, expected_order, sort):
    path = tmp_path / "lcm.db"
    summaries = [
        "zebra zebra zebra zebra zebra alpha",
        "zebra zebra zebra beta gamma delta",
        "zebra zebra epsilon zeta eta theta iota",
        "zebra kappa lambda mu nu xi omicron pi rho sigma",
        "zebra " + "filler " * 40,
    ]
    with closing(MessageStore(path)) as messages, closing(SummaryDAG(path)) as dag:
        for index, summary in enumerate(summaries):
            # Put the most relevant matches at the latest event times.
            source = messages.append(
                "S", {"role": "user", "content": f"Synthetic source {index}", "timestamp": 1700000000.0 - index * 86400},
            )
            dag.add_node(SummaryNode(
                session_id="S", summary=summary, source_ids=[source], earliest_at=1.0, latest_at=1.0,
            ))

        current_hits = dag.search("zebra", session_id="S", limit=3, sort=sort)
        assert [hit.node_id for hit in current_hits] == [3, 2, 1]
        event_times = {node: earliest for node, (earliest, _, _) in spans(dag.connection).items()}

    old_hits = run_old(old_tree(reader, ROLLBACK_READER_PINS), tmp_path, host_root, OLD_SEARCH, data=sort)
    assert [node for node, _ in old_hits] == expected_order
    if reader in (PREVIOUS_GA, "v0.29.0"):
        # FTS applies a small directness adjustment to the decoded rank.
        assert [rank for _, rank in old_hits] == pytest.approx(
            [event_times[node] for node in expected_order], abs=1e-5, rel=0,
        )
    else:
        assert old_hits == [[hit.node_id, hit.search_rank] for hit in current_hits]
