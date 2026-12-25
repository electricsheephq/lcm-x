"""A database whose vectors carry the sign bits of a search option that v0.36.0 took out: up, checked, and back again."""

import json
from pathlib import Path
import sqlite3

from hermes_lcm import tools
from tests.compat.helpers import PREVIOUS_GA, run_old
from tests.harness.engine import engine_context

SCENARIO = r'''
from hermes_lcm.dag import SummaryDAG, SummaryNode
from hermes_lcm.vector_store import VectorStore
config = LCMConfig(**dict(options, embedding_binary_prescreen=data == "on"))
store, dag = VectorStore(db, config=config), SummaryDAG(db)
identity = store.register_profile("model", "local", 2)
node = dag.add_node(SummaryNode(session_id="s", summary=mode, source_token_count=10, created_at=1.0,
                                earliest_at=1.0, latest_at=1.0))
store.record_embedding(str(node), "summary", "model", [1.0, 0.0] if mode == "first" else [0.0, 1.0],
                       identity=store.capture_identity("model"))
found = store.knn([1.0, 0.0], k=1, model="model")
print(json.dumps(dict(identity=identity, coverage=found.coverage, best=found[0][0], first=str(node))))
store.close(); dag.close()
'''


def test_vectors_with_sign_bits_go_up_and_back_without_being_made_again(tmp_path, old_tree, host_root):
    new, old = Path(__file__).resolve().parents[2], old_tree(PREVIOUS_GA)
    built = run_old(old, tmp_path, host_root, SCENARIO, "first", "on")
    assert built["coverage"] == "full_approx"

    updated = run_old(new, tmp_path, host_root, SCENARIO, "second", "on")
    without = run_old(new, tmp_path, host_root, SCENARIO, "third", "")
    with engine_context(tmp_path, embeddings_enabled=False) as engine:
        doctor = json.loads(tools.lcm_doctor({}, engine=engine))
    assert [check for check in doctor["checks"] if check["status"] == "fail"] == []

    back = run_old(old, tmp_path, host_root, SCENARIO, "fourth", "on")
    for step in (updated, without, back):
        assert (step["identity"], step["coverage"], step["best"]) == (built["identity"], "full_approx", built["first"])
    with sqlite3.connect(tmp_path / "lcm.db") as conn:
        counts = [conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                  for table in ("lcm_embedding_profile", "lcm_embedding_vectors", "lcm_embedding_binary")]
    assert counts == [1, 4, 4]
