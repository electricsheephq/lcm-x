"""#3548: carrier remainder must not map to a late copy behind following messages."""

import pytest

from hermes_lcm import LCMConfig, LCMEngine


def _engine(tmp_path, monkeypatch, uid_mode, **overrides):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", uid_mode)
    cfg = LCMConfig(
        db_path=str(tmp_path / "lcm.db"),
        fresh_tail_count=2,
        leaf_chunk_tokens=overrides.pop("leaf_chunk_tokens", 120),
        leaf_target_tokens=60,
        **overrides,
    )
    engine = LCMEngine(cfg)
    engine._session_id = "sess-3548"
    engine._conversation_id = "conv-3548"
    return engine


def _seed_covered_prefix(engine, carrier_text):
    """Store an initial turn, compact it into a summary node, and return (summary_text, carrier_text)."""
    s1 = engine._store.append_message("sess-3548", "user", "early prompt " * 10, conversation_id="conv-3548")
    s2 = engine._store.append_message("sess-3548", "assistant", "early reply " * 10, conversation_id="conv-3548")
    s3 = engine._store.append_message("sess-3548", "user", carrier_text, conversation_id="conv-3548")
    node = engine._dag.create_leaf_node(
        session_id="sess-3548",
        source_ids=[s1, s2, s3],
        summary="Early summary",
        expand_hint="early",
        tokens=10,
        conversation_id="conv-3548",
    )
    engine._last_compacted_store_id = s3
    engine._lifecycle.upsert_frontier("conv-3548", "sess-3548", s3)
    summary_text = (
        f"[Recent Summary (d0, node {node.node_id})]\n"
        f"{node.summary}\n"
        f"[Expand for details: {node.expand_hint}]"
    )
    return summary_text


def _append_turn(engine, idx, uid_mode, *, prefix="turn", repeat=1):
    u_uid = f"u-{idx}" if uid_mode == "on" else None
    a_uid = f"a-{idx}" if uid_mode == "on" else None
    u_content = f"{prefix} user {idx} " * repeat
    a_content = f"{prefix} assistant {idx} " * repeat
    engine._store.append_message(
        "sess-3548", "user", u_content, conversation_id="conv-3548", message_uid=u_uid,
    )
    engine._store.append_message(
        "sess-3548", "assistant", a_content, conversation_id="conv-3548", message_uid=a_uid,
    )
    u_msg = {"role": "user", "content": u_content}
    a_msg = {"role": "assistant", "content": a_content}
    if u_uid:
        u_msg["message_uid"] = u_uid
        a_msg["message_uid"] = a_uid
    return u_msg, a_msg


@pytest.mark.parametrize("uid_mode", ["shadow", "on", "off"])
@pytest.mark.parametrize("form", ["out_of_reach", "out_of_reach_hidden", "within_reach_over_budget"])
def test_carrier_remainder_does_not_map_behind_following_messages(tmp_path, monkeypatch, uid_mode, form):
    """All 3 forms x 3 UID modes from #3548: carrier must not bind to late copy, and compaction must progress."""
    carrier_text = "repeated user text after summary"
    engine = _engine(tmp_path, monkeypatch, uid_mode, leaf_chunk_tokens=120)
    summary_text = _seed_covered_prefix(engine, carrier_text)

    if form == "out_of_reach_hidden":
        # Hidden stored messages between frontier and the visible chat.
        for i in range(5):
            engine._store.append_message("sess-3548", "user", f"hidden u {i}", conversation_id="conv-3548")
            engine._store.append_message("sess-3548", "assistant", f"hidden a {i}", conversation_id="conv-3548")

    visible_following = []
    if form in ("out_of_reach", "out_of_reach_hidden"):
        # > _SCAN_LIMIT (2000) stored rows between the first following message and the late copy.
        for i in range(1050):
            u_msg, a_msg = _append_turn(engine, i, uid_mode, repeat=1)
            if i < 6 or i >= 1046:
                visible_following.extend([u_msg, a_msg])
    else:
        # Within reach (< 2000), but more text before the late copy than one leaf_chunk_tokens (120) holds.
        for i in range(10):
            u_msg, a_msg = _append_turn(engine, i, uid_mode, repeat=12)
            visible_following.extend([u_msg, a_msg])

    # Late duplicate copy of carrier_text stored AFTER the following messages.
    late_id = engine._store.append_message(
        "sess-3548", "user", carrier_text, conversation_id="conv-3548",
    )

    carrier_msg = {"role": "user", "content": f"{summary_text}\n\n{carrier_text}"}
    messages = [carrier_msg, *visible_following]

    mapping = engine._get_store_id_map_for_messages(messages)
    assert mapping.get(id(carrier_msg)) != late_id
    assert id(visible_following[0]) in mapping

    # Run a real compaction pass (mocking only the summarizer call) and verify it makes progress.
    monkeypatch.setattr(engine, "_summarize_text", lambda *args, **kwargs: "Compacted summary")
    result = engine.compress(messages, current_tokens=5000, max_tokens=1000)
    assert len(result) < len(messages)


def test_carrier_remainder_maps_normally_when_before_following_messages(tmp_path, monkeypatch):
    """When the carrier's remainder matches a stored row before all following messages, it still maps."""
    carrier_text = "legitimately uncompacted user text"
    engine = _engine(tmp_path, monkeypatch, "off")
    summary_text = _seed_covered_prefix(engine, "already covered text")

    uncompacted_id = engine._store.append_message(
        "sess-3548", "user", carrier_text, conversation_id="conv-3548",
    )
    u_msg, a_msg = _append_turn(engine, 1, "off")
    carrier_msg = {"role": "user", "content": f"{summary_text}\n\n{carrier_text}"}
    messages = [carrier_msg, u_msg, a_msg]

    mapping = engine._get_store_id_map_for_messages(messages)
    assert mapping.get(id(carrier_msg)) == uncompacted_id
    assert id(u_msg) in mapping
    assert id(a_msg) in mapping
