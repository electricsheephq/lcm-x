"""I2/I14: compress preserves a head carrier's user turn until it is covered."""

from copy import deepcopy

import pytest

from hermes_lcm import host_uid_emit
from hermes_lcm.head_copy import is_known_head_copy
from hermes_lcm.summary_prefix import complete_summary_coverage, verify_summary_prefix
from hermes_lcm.tokens import count_messages_tokens
from tests.invariants.test_hotfix_stored_summary_head import _append_bound_carrier, _head_with_remainder
from tests.invariants.test_issue_2815_uid_restart import _open
from tests.test_host_uid_shadow import _state_db
from tests.test_issue_581_582_store_complete_survival import _rows, _stage, _turn, summaries  # noqa: F401


TAG = "one distinct carrier remainder"


@pytest.mark.parametrize("mode", ["unset", "shadow", "off", "on"])
@pytest.mark.parametrize(
    "address, dispatch",
    [
        pytest.param(True, "overflow", id="address-overflow"),
        pytest.param(False, "forced", id="uid-only-forced"),
        pytest.param(False, "unforced", id="uid-only-unforced"),
        pytest.param(False, "protected", id="uid-only-protected"),
        pytest.param(True, "forced", id="address-forced"),
        pytest.param(True, "unforced", id="address-unforced"),
        pytest.param(True, "protected", id="address-protected"),
    ],
)
def test_carrier_only_view_keeps_head_and_user(
    tmp_path, monkeypatch, mode, address, dispatch, summaries,  # noqa: F811
):
    if mode == "unset":
        monkeypatch.delenv("LCM_HOST_MESSAGE_UID", raising=False)
    else:
        monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", False)
    _state_db(tmp_path, [("S", None, None)])
    engine = _open(tmp_path, leaf_chunk_tokens=600, embeddings_enabled=False)
    try:
        covered = _turn("covered", 100)
        retained = _turn(TAG, 200)
        remainder = retained[0]["content"]
        later = _turn("later", 300) + _turn("fresh", 400)
        engine.ingest(deepcopy(covered + retained[:1]))
        covered_user, covered_reply, source_id = [row["store_id"] for row in _rows(engine)]
        _stage(engine, 0, [covered_user, covered_reply])
        engine._last_compacted_store_id = covered_reply
        node, = engine._dag.get_session_nodes("S")
        head = _head_with_remainder(remainder, node)
        copy_id = _append_bound_carrier(engine, head, source_id=source_id)
        store = engine._store
        assert is_known_head_copy(store.connection, store.get(copy_id))
        lineage, error = engine._host_uid_lineage_key()
        assert lineage and error is None
        uid = "host-head-copy"
        store.add_host_uid_bindings(lineage, [(copy_id, uid, "canonical", "test")])
        carrier = {**head, "message_uid": uid, "timestamp": 200}
        if address:
            carrier.update(store_id=copy_id, session_id="S")
        live = [carrier, *deepcopy(retained[1:] + later)]

        with monkeypatch.context() as first_pass:
            observed = 150_000
            if dispatch == "protected":
                first_pass.setattr(engine._config, "fresh_tail_count", len(live) + 1)
            if dispatch == "overflow":
                observed = count_messages_tokens(live)
                first_pass.setattr(engine._config, "max_assembly_tokens", observed)
                assert engine._should_force_overflow_recovery(observed_tokens=observed, messages=live)
            result = engine.compress(live, current_tokens=observed, force=dispatch in {"forced", "protected"})
        if dispatch == "protected":
            assert [leaf.node_id for leaf in engine._dag.get_session_nodes("S")] == [node.node_id]
        node_ids = set()
        returned_user = False
        for row in result:
            content = row["content"]
            end, prefix_ids = verify_summary_prefix(content, engine._dag.get_node, lambda owner: owner == "S")
            node_ids.update(prefix_ids)
            returned_user |= row["role"] == "user" and (
                content == remainder
                or (end is not None and content[end:] in ("\n\n" + remainder, "\n\n---\n\n" + remainder))
            )
        covers_user = False
        if node_ids:
            _, covered_ids = complete_summary_coverage(store.connection, sorted(node_ids), [source_id])
            covers_user = source_id in covered_ids
        assert node.node_id in node_ids or covers_user, engine.last_compression_status
        assert returned_user or covers_user
        assert result[0]["role"] == "user" or verify_summary_prefix(
            result[0]["content"], engine._dag.get_node, lambda owner: owner == "S"
        )[1]

        leaves = [leaf for leaf in engine._dag.get_session_nodes("S") if leaf.node_id != node.node_id]
        if not any(source_id in leaf.source_ids for leaf in leaves):
            engine.compress(deepcopy(result) + [{"role": "user", "content": "next turn"}],
                            current_tokens=150_000)
            leaves = [leaf for leaf in engine._dag.get_session_nodes("S") if leaf.node_id != node.node_id]
        leaf_sources = [store_id for leaf in leaves for store_id in leaf.source_ids]
        assert all(head["content"].split("\n\n", 1)[0] not in text for text in summaries)
        assert (sum(text.count(f"[{TAG}]") for text in summaries),
                leaf_sources.count(source_id), leaf_sources.count(copy_id)) == (1, 1, 0)
        assert store.get(copy_id)["content"] == head["content"]
    finally:
        engine.shutdown()
