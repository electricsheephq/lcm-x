"""#3340 review r2, R2-1: a leading addressed carrier keeps U whenever keeping it costs nothing.

The carrier plan keeps the carrier whole, so the summary head is inside it, and the base plan
renders that head as a separate summary part. The carrier selection must count that part as kept.
"""
from copy import deepcopy

import pytest

from hermes_lcm import engine as lcm_engine
from hermes_lcm import tokens
from hermes_lcm.dag import SummaryNode
from hermes_lcm.head_copy import known_head_copy_parts
from hermes_lcm.summary_prefix import _summary_part_text
from tests.invariants.test_hotfix_stored_summary_head import _append, _append_bound_carrier, _head_with_remainder
from tests.invariants.test_issue_2815_uid_restart import _open
from tests.test_host_uid_shadow import _state_db
from tests.test_issue_581_582_store_complete_survival import _turn


def _counts(rows, head, original):
    users = [row.get("content") or "" for row in rows if row.get("role") == "user" and isinstance(row.get("content"), str)]
    body = "\n".join(row["content"] for row in rows if isinstance(row.get("content"), str))
    return (sum(text.count(head) for text in users), sum(text.count(original) for text in users),
            body.count("Earlier reply."), body.count("Fresh question?"), body.count("Fresh reply."))


@pytest.mark.parametrize("ident", ["address", "address_stamped"])
@pytest.mark.parametrize("cap", [700, 760, 860, 960, 1200])
def test_leading_addressed_carrier_keeps_u_when_it_fits(tmp_path, monkeypatch, ident, cap):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "on")
    # The caps below are character-estimator caps (CI has no tiktoken); pin it (#3340 r3 nit).
    monkeypatch.setattr(tokens, "_encoder", None)
    monkeypatch.setattr(tokens, "_encoder_ready", True)
    monkeypatch.setattr(lcm_engine, "summarize_with_escalation",
                        lambda **kwargs: ("Earlier turns.\nExpand for details about: turns", 1))
    _state_db(tmp_path, [("S", None, "compression"), ("child", "S", None)])
    engine = _open(tmp_path, leaf_chunk_tokens=600, fresh_tail_count=2, embeddings_enabled=False)
    try:
        covered = [_append(engine, row) for row in _turn("covered before rotation", 100)]
        original = _turn("predecessor-only user turn", 200)[0]
        original["content"] = "go on please " + "detail " * 300
        source_id = _append(engine, original)
        engine._dag.add_node(
            SummaryNode(session_id="S", summary="fact " * 150, token_count=1, source_token_count=1,
                        source_ids=list(covered)),
            before_commit=lambda conn, node_id: engine._lifecycle.stage_compaction_publication(
                conn, "conv", "S", node_id, 0, list(covered)),
        )
        engine._last_compacted_store_id = covered[-1]
        node, = engine._dag.get_session_nodes("S")
        engine.on_session_start("child", boundary_reason="compression", old_session_id="S",
                                conversation_id="conv", platform="telegram", context_length=200_000)
        node = engine._dag.get_node(node.node_id)
        head = _summary_part_text(node)
        carrier = _head_with_remainder(original["content"], node)
        carrier_id = _append_bound_carrier(engine, carrier, source_id=source_id)
        assert known_head_copy_parts(engine._store.connection, engine._store.get(carrier_id))[1] == source_id
        carrier.update(store_id=carrier_id, session_id="child")
        if ident == "address_stamped":
            carrier["timestamp"] = original["timestamp"]
        view = [carrier, {"role": "assistant", "content": "Earlier reply."},
                {"role": "user", "content": "Fresh question?"}, {"role": "assistant", "content": "Fresh reply."}]
        rows = engine._assemble_context(None, deepcopy(view), assembly_cap_override=cap, persist=False)
        counts = _counts(rows, head, original["content"])
        # Never worse than the base (head, earlier reply and the fresh exchange always kept);
        # U is restored wherever the cap holds it beside them.
        assert counts == ((1, 0, 1, 1, 1) if cap < 760 else (1, 1, 1, 1, 1))
    finally:
        engine.shutdown()
