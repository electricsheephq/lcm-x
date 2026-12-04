"""I2/I14: a UID binding cannot give a proven summary-head copy leaf coverage."""

from copy import deepcopy

import pytest

from hermes_lcm import host_uid_emit
from hermes_lcm.head_copy import is_known_head_copy
from tests.invariants.test_hotfix_stored_summary_head import _append_bound_carrier, _head_with_remainder
from tests.invariants.test_issue_2815_uid_restart import _open
from tests.test_host_uid_shadow import _state_db
from tests.test_issue_581_582_store_complete_survival import _rows, _stage, _turn, summaries  # noqa: F401


@pytest.mark.parametrize("mode", ["unset", "on"])
def test_uid_bound_head_copy_stays_out_of_leaf(tmp_path, monkeypatch, mode, summaries):  # noqa: F811
    if mode == "on":
        monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    else:
        monkeypatch.delenv("LCM_HOST_MESSAGE_UID", raising=False)
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", False)
    _state_db(tmp_path, [("S", None, None)])
    engine = _open(tmp_path, leaf_chunk_tokens=600, embeddings_enabled=False)
    try:
        covered = _turn("covered", 100)
        retained = _turn("one distinct carrier remainder", 200)
        later = _turn("later", 300) + _turn("fresh", 400)
        engine.ingest(deepcopy(covered + retained[:1]))
        prior_ids = [row["store_id"] for row in _rows(engine)]
        _stage(engine, 0, prior_ids[:2])
        engine._last_compacted_store_id = prior_ids[1]
        node, = engine._dag.get_session_nodes("S")
        source_id = prior_ids[2]
        head = _head_with_remainder(retained[0]["content"], node)
        copy_id = _append_bound_carrier(engine, head, source_id=source_id)
        store = engine._store
        assert is_known_head_copy(store.connection, store.get(copy_id))

        uid = "host-head-copy"
        lineage, error = engine._host_uid_lineage_key()
        assert lineage and error is None
        store.add_host_uid_bindings(lineage, [(copy_id, uid, "canonical", "test")])
        live = [deepcopy(retained[0]), {**head, "message_uid": uid, "timestamp": 200},
                *deepcopy(retained[1:] + later)]
        binding = engine._host_uid_resolve(live)
        assert {index: row["store_id"] for index, row in binding.items()} == ({1: copy_id} if mode == "on" else {})
        if mode == "unset":
            # The legacy reader identifies the same occurrence with its stored address.
            live[1].update(store_id=copy_id, session_id="S")
        engine.compress(live, current_tokens=150_000, force=True)

        leaves = [leaf for leaf in engine._dag.get_session_nodes("S") if leaf.node_id != node.node_id]
        remainder_count = sum(text.count("[one distinct carrier remainder]") for text in summaries)
        leaf_sources = [store_id for leaf in leaves for store_id in leaf.source_ids]
        assert (remainder_count, leaf_sources.count(source_id), leaf_sources.count(copy_id)) == (1, 1, 0), (
            engine.last_compression_status, engine.last_compression_noop_reason,
        )
        assert store.get(copy_id)["content"] == head["content"]
    finally:
        engine.shutdown()
