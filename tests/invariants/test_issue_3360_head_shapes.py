"""I1/I2/I11/I14: old summary heads and their durable source ownership."""

import json
import logging
import re
from collections import Counter
from copy import deepcopy

import pytest

from hermes_lcm import engine as lcm_engine, host_uid_emit
from hermes_lcm.config import LCMConfig, host_message_uid_mode
from hermes_lcm.dag import SummaryNode
from hermes_lcm.emission_projection import _emission_identity
from hermes_lcm.summary_prefix import _summary_part_text
from hermes_lcm.tokens import count_message_tokens
from tests.test_host_uid_shadow import _state_db
from tests.test_issue_581_582_store_complete_survival import _covered, _rows, _turn


_SEPARATOR = "\n\n---\n\n"
_SKIP = "LCM skipped a DAG-verified summary head"
_REFUSAL = "selected leaf chunk lacks raw store lineage"
_ASSISTANT = {"assistant", "N3-past-frontier", "N4-store-uid"}
_REFUSED = {
    "N1-authored", "N2-unmatched-objective", "N3-past-frontier", "N4-store-uid",
    "owner-after-source", "owner-unbound", "owner-conversation-in-chain", "owner-outside-chain",
}
_UID_TRIM_PROGRESS = {
    "assistant", "objective", "uid-off", "host-without-uid", "duplicate", "N1-authored", "N4-store-uid",
    "owner-predecessor", "owner-after-source", "owner-outside-chain", "null-owner",
}
_UID_TRIM_BLOCKED = {
    "N3-past-frontier": "publication_invariant_conflict",
    "owner-unbound": "lifecycle_binding_changed",
    "owner-conversation-in-chain": "lifecycle_binding_changed",
}
_OWNERS = {
    "owner-predecessor": ("S", "P1"),
    "owner-after-source": ("P1", "S"),
    "owner-unbound": ("S", "P1"),
    "owner-conversation-in-chain": ("S", "S"),
    "owner-outside-chain": ("S", "outside"),
    "null-owner": ("S", None),
}
_SHAPES = (
    "assistant", "objective", "uid-off", "host-without-uid", "list-content", "duplicate", "folded",
    "N1-authored", "N2-unmatched-objective", "N3-past-frontier", "N4-store-uid", *_OWNERS,
)


def _stamped_turn(tag, stamp, *, tool=False, keep_user=True):
    rows = _turn(tag, stamp, tool=tool)
    if not keep_user:
        rows[0]["role"] = "assistant"
    for i, row in enumerate(rows):
        row["timestamp"] = stamp + i / len(rows)
    return rows


def _open_engine(path, conversation):
    config = LCMConfig(
        database_path=str(path / "lcm.db"), context_threshold=0.001,
        embeddings_enabled=False, leaf_chunk_tokens=400, fresh_tail_count=2,
        threshold_full_sweep_enabled=True, summary_prefix_target_tokens=240,
        condensation_fanin=4, dynamic_leaf_chunk_enabled=False,
        large_output_active_replay_stubbing_enabled=False, temporal_rollups_enabled=False,
    )
    engine = lcm_engine.LCMEngine(config=config, hermes_home=str(path))
    engine.on_session_start("S", platform="telegram", context_length=200_000, conversation_id=conversation)
    return engine


def _seed_head(writer, conversation, seed, tail):
    writer.ingest(deepcopy(seed + tail))
    store_ids = [row["store_id"] for row in _rows(writer)]
    assert len(store_ids) == len(seed + tail)
    nodes = []
    frontier = 0
    for offset in range(0, len(seed), 2):
        pair = store_ids[offset:offset + 2]
        node = SummaryNode(
            session_id="S", source_ids=pair, summary=f"Earlier turn {offset}." + " alpha beta gamma delta" * 40,
            token_count=160,
        )

        def publish(conn, node_id, expected=frontier, covered=pair):
            writer._lifecycle.stage_compaction_publication(conn, conversation, "S", node_id, expected, covered)

        node_id = writer._dag.add_node(node, before_commit=publish)
        nodes.append(writer._dag.get_node(node_id))
        frontier = pair[-1]
    writer._last_compacted_store_id = frontier
    short = {"role": "user", "content": _summary_part_text(nodes[-1])}
    first = nodes[0]
    nested_id = writer._dag.add_node(SummaryNode(
        session_id="S", depth=1, source_type="nodes", source_ids=[first.node_id],
        summary=first.summary, token_count=first.token_count,
    ))
    nodes[0] = writer._dag.get_node(nested_id)
    head = {"role": "user", "content": _SEPARATOR.join(map(_summary_part_text, nodes))}
    assert count_message_tokens(short) < 400 < count_message_tokens(head)

    # Persist a proof for a shorter head so the complete head has no emission descriptor.
    short_view = [short, *tail]
    writer._ingest_cursor = len(short_view)
    writer._pending_emission_candidates = [{
        "kind": "summary", "span": short["content"], "row": short, "full_identity": _emission_identity(short),
    }]
    writer._record_compress_commit_proof(seed + tail, short_view)
    writer._persist_compress_commit_proof(writer._compress_commit_proof)
    assert writer._durable_commit_proof_payload()["emissions"]
    return short_view, head, store_ids, frontier


def _with_engine_uid(writer, head):
    writer._mint_engine_uids([(head, "summary", None, "summary")])
    writer._host_uid_record_engine([head])
    if host_uid_emit.identity_emit_enabled():
        bindings = {}
        writer._host_uid_engine_uids({head["message_uid"]}, bound_uids=bindings)
        assert bindings == {head["message_uid"]: [(0, "engine")]}
    else:
        assert "message_uid" not in head


def _verified_parts(writer, text, frontier):
    end, node_ids = writer._verified_lcm_summary_prefix(text)
    assert end == len(text) and node_ids
    assert writer._dag.coverage_end(node_ids) == frontier
    return node_ids


def _host_view(writer, shape, seed, head, replay, store_ids, frontier):
    leading = []
    if shape in _ASSISTANT:
        leading_system = {"role": "system", "content": "Maintain the conversation."}
        *leading, head = writer._assemble_context(
            leading_system, [], assembly_cap_override=20_000, include_lcm_note=False,
            retained_user_message=seed[0], persist=False, _anchor_source=[],
        )
        assert [row["role"] for row in (*leading, head)] == ["system", "user", "assistant"]
        assert leading[1]["content"] == seed[0]["content"]
        _verified_parts(writer, head["content"], frontier)
        # Trial assembly marks generated content for the model. The replay is the host's persisted row.
        head = {"role": head["role"], "content": head["content"]}

    if shape == "N3-past-frontier":
        extra_node = writer._dag.add_node(SummaryNode(
            session_id="S", source_ids=[frontier + 1], summary="Additional summary part.", token_count=12,
        ))
        head["content"] += _SEPARATOR + _summary_part_text(writer._dag.get_node(extra_node))
        _verified_parts(writer, head["content"], frontier + 1)
    if shape in {"objective", "N2-unmatched-objective"}:
        source = writer._store.get_batch([store_ids[0]])[store_ids[0]]
        assert source["role"] == "user" and store_ids[0] <= frontier
        if shape == "N2-unmatched-objective":
            source = {"role": "user", "content": "An objective absent from the durable store."}
            assert source["content"] not in {row["content"] for row in _rows(writer)}
        head["content"] = writer._build_preserved_objective_summary_part(source) + _SEPARATOR + head["content"]
    if shape == "list-content":
        head["content"] = [{"type": "text", "text": head["content"]}]

    if shape in {"N1-authored", "N4-store-uid"}:
        if shape == "N1-authored":
            authored = {"role": "user", "content": head["content"], "timestamp": 240}
            source_id = writer._store.append("S", authored, conversation_id=writer._conversation_id)
            for key, value in writer._real_user_scaffold_metadata_rows(authored, source_id):
                writer._store.write_metadata_json([key], value)
            source = writer._store.get_batch([source_id])[source_id]
            assert (source["role"], source["content"]) == ("user", head["content"])
            assert writer._has_real_user_scaffold_provenance(source_id)
            head = {"role": "assistant", "content": authored["content"]}
        else:
            source_id = store_ids[0]
        uid = head["message_uid"] = "host-head-uid"
        lineage = writer._host_uid_lineage_key()[0]
        writer._store.add_host_uid_bindings(lineage, [(source_id, uid, "canonical", None)])
        assert writer._store.host_uid_bindings_for(lineage, {uid}) == {uid: [(source_id, "canonical")]}
    elif shape == "folded":
        source = replay[1]
        head = writer._prepend_generated_context_to_message(source, head["content"])
        assert writer._write_folded_tail_lineage(head, frontier + 1)
        assert writer._is_registered_folded_tail_message(head)
        replay = replay[1:]
    else:
        _with_engine_uid(writer, head)

    copies = [deepcopy(head)] if shape == "duplicate" else []
    return [*leading, head, *copies, *replay[1:]], len(leading), head


def _set_owner(writer, shape, store_id, conversation):
    source, owner = _OWNERS[shape]
    conn = writer._store.connection
    writer._record_rotation_predecessor("S", "P1")
    assert writer._rotation_predecessor_session_ids("S") == ["P1"]
    conn.execute(
        "UPDATE messages SET session_id = ?, conversation_id = ? WHERE store_id = ?",
        (source, owner, store_id),
    )
    if shape == "owner-unbound":
        # A normal end of S would let compress re-bind its own finalized frontier.
        conn.execute(
            "UPDATE lcm_lifecycle_state SET current_session_id = NULL, last_finalized_session_id = 'other'"
            " WHERE conversation_id = ?",
            (conversation,),
        )
    elif shape == "owner-conversation-in-chain":
        conn.execute(
            "UPDATE lcm_lifecycle_state SET current_session_id = 'other' WHERE conversation_id = ?",
            (conversation,),
        )
    conn.commit()
    assert conn.execute(
        "SELECT session_id, conversation_id FROM messages WHERE store_id = ?", (store_id,),
    ).fetchone() == (source, owner)


def _frontier(writer, conversation):
    return writer._lifecycle.get_by_conversation(conversation).current_frontier_store_id


def _assert_skip_refused(writer, view, head, occurrences, conversation, monkeypatch, caplog):
    """Test this gate even when UID replay trims the head before selection."""
    snapshot = _durable_snapshot(writer, conversation)
    caplog.clear()
    with monkeypatch.context() as context:
        context.setattr(writer, "_compress_occurrences", {
            id(row): occurrence for row, occurrence in zip(view, occurrences)
        }, raising=False)
        assert not writer._skip_unprojected_summary_head(head)
    assert _SKIP not in caplog.text
    assert _durable_snapshot(writer, conversation) == snapshot


def _stored_rows(writer):
    return writer._store.connection.execute("SELECT * FROM messages ORDER BY store_id").fetchall()


def _durable_snapshot(writer, conversation):
    return _stored_rows(writer), _frontier(writer, conversation), Counter(_covered(writer))


def _run_passes(writer, view, shape, mode, conversation, caplog):
    before, initial_frontier, initial_coverage = _durable_snapshot(writer, conversation)
    assert all(n == 1 for n in initial_coverage.values())
    passes = []
    for _ in range(1 if shape in _REFUSED else 3):
        caplog.clear()
        writer.compress(deepcopy(view), current_tokens=2_000, force=True)
        frontier = _frontier(writer, conversation)
        log = caplog.text
        stops = [line for line in caplog.messages if line.startswith("LCM compaction stop:")]
        after = _stored_rows(writer)
        passes.append({
            "frontier": frontier, "leaves": sum(int(n) for n in re.findall(r" leaves=(\d+)", "\n".join(stops))),
            "refusal": _REFUSAL in log, "skip": _SKIP in log, "stops": stops,
            "original_rows_unchanged": after[:len(before)] == before,
            "rows_added": len(after) - len(before),
        })
        if frontier > initial_frontier:
            break
    print("\nCELL3360 " + json.dumps({"cell": shape, "mode": mode, "before": initial_frontier, "passes": passes}))
    assert all(item["original_rows_unchanged"] for item in passes)
    if shape == "assistant" and mode != "on":
        # #3425 (known, pre-existing on b9c8af3a): the retried pass stores the
        # synthetic system prompt and the summary head as message rows. Pinned
        # exactly; when #3425 is fixed this becomes `added == []`.
        added = [(row["role"], row["content"]) for row in _rows(writer) if row["store_id"] > before[-1][0]]
        assert added == [(view[i]["role"], view[i]["content"]) for i in (0, 2)]
    else:
        assert all(item["rows_added"] == 0 for item in passes)
    skipped = any(item["skip"] for item in passes)
    refused = any(item["refusal"] for item in passes)
    if mode == "on" and shape in _UID_TRIM_BLOCKED:
        assert not skipped
        assert not refused
        assert f"failure={_UID_TRIM_BLOCKED[shape]}" in "\n".join(stops)
        assert frontier == initial_frontier
        assert Counter(_covered(writer)) == initial_coverage
    elif (shape, mode) in {("uid-off", "off"), ("host-without-uid", "unset"), ("host-without-uid", "shadow")}:
        assert not skipped
        assert not refused
        # #3202: the retry stores its own leaf and the call returns; the next call goes on.
        assert [item["leaves"] for item in passes] == [1]
        assert frontier == 10
        assert Counter(_covered(writer)) == Counter(row[0] for row in after if row[0] <= frontier)
    elif shape in _REFUSED and not (mode == "on" and shape in _UID_TRIM_PROGRESS):
        assert not skipped
        assert refused
        assert frontier == initial_frontier
        assert Counter(_covered(writer)) == initial_coverage
    else:
        if shape == "assistant" and mode != "on":
            # A system anchor stays live even when the base stores it on retry.
            eligible = [row["store_id"] for row in _rows(writer) if row["role"] != "system"]
        else:
            eligible = [row[0] for row in after]
        assert Counter(_covered(writer)) == Counter(store_id for store_id in eligible if store_id <= frontier)
        assert frontier > initial_frontier
        if (mode == "on" and shape in _UID_TRIM_PROGRESS) or shape == "folded":
            assert not skipped
            assert not refused
        elif shape != "assistant":
            assert skipped


@pytest.mark.parametrize(
    "shape,mode",
    [
        pytest.param(shape, mode, id=f"{shape}-{mode}")
        for shape in _SHAPES
        for mode in (("unset", "shadow", "on", "off") if shape == "uid-off" else ("unset", "shadow", "on"))
    ] + [pytest.param("later-authored", "off", id="later-authored-off")],
)
def test_summary_head_shape(tmp_path, monkeypatch, caplog, shape, mode):
    """Exercise summary-head proof and recovery with and without a usable UID."""
    if mode == "unset":
        monkeypatch.delenv("LCM_HOST_MESSAGE_UID", raising=False)
    else:
        monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    assert host_message_uid_mode() == ("shadow" if mode == "unset" else mode)
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", shape != "host-without-uid")
    monkeypatch.setattr(
        lcm_engine, "summarize_with_escalation",
        lambda **kw: ("Condensed history.\nExpand for details about: prior turns", 1),
    )
    _state_db(tmp_path, [("S", None, None)])
    caplog.set_level(logging.INFO, logger="hermes_lcm")
    conversation = "P1" if shape == "owner-conversation-in-chain" else "conv"
    writer, reader = _open_engine(tmp_path, conversation), None
    try:
        # A registered retained user behind a system prompt is the sole real user of the session.
        keep_users = shape not in _ASSISTANT
        seed = [row for i in range(4) for row in _stamped_turn(f"covered-{i}", 100 + i, keep_user=keep_users or i == 0)]
        tail = [row for i in range(7) for row in _stamped_turn(f"backlog-{i}", 200 + i, tool=i == 2, keep_user=keep_users)]
        short_view, head, store_ids, frontier = _seed_head(writer, conversation, seed, tail)
        if shape == "later-authored":
            head["timestamp"] = 215
        writer.shutdown()
        writer = _open_engine(tmp_path, conversation)
        writer.ingest(deepcopy(short_view))
        assert [row["store_id"] for row in _rows(writer)] == store_ids

        extra = {"role": "user" if keep_users else "assistant", "content": "Out-of-order occurrence.", "timestamp": 220}
        writer.ingest([short_view[0], *tail[:2], extra, *tail[2:]])
        assert "re-keyed after an out-of-order store" in caplog.text
        assert [row["content"] for row in _rows(writer)[len(store_ids):]] == [extra["content"]]
        reader = _open_engine(tmp_path, conversation)
        end_turn = _stamped_turn("session-end", 230, keep_user=keep_users)
        replay = [head, *tail, extra, *end_turn]
        before_end = _rows(reader)
        assert _frontier(reader, conversation) == frontier
        _verified_parts(reader, head["content"], frontier)
        reader.on_session_end("S", deepcopy(replay))
        assert reader._last_ingest_reconciliation["reason"] == "replayed durable tail past a stale commit proof"
        assert [row["content"] for row in _rows(reader)[len(before_end):]] == [row["content"] for row in end_turn]
        assert reader._lifecycle.get_by_conversation(conversation).current_session_id is None

        # Re-bind after the other engine ended the session, before constructing the candidate shape.
        writer._rebind_after_unadopted_compaction_commit()
        assert _frontier(writer, conversation) == frontier
        node_ids = _verified_parts(writer, head["content"], frontier)
        view, position, head = _host_view(writer, shape, seed, head, replay, store_ids, frontier)
        occurrences, v4 = writer._replay_occurrences(view)
        assert v4 and occurrences[position][0].generated_span is None
        if shape in _OWNERS:
            _set_owner(writer, shape, store_ids[0], conversation)
            # Keep the owner verdict observable even if lifecycle guards prevent compaction.
            expected = None if shape in _REFUSED else frontier
            actual = writer._dag.coverage_end(node_ids, conversation_id=conversation, session_id="S")
            print(f"\nOWNER3360 {shape} {mode} coverage_end={actual}")
        if shape in _REFUSED:
            _assert_skip_refused(writer, view, head, occurrences, conversation, monkeypatch, caplog)
        if shape == "later-authored":
            authored = {"role": "user", "content": head["content"], "timestamp": 270}
            caplog.clear()
            returned = writer.compress([authored, *deepcopy(view[1:])], current_tokens=2_000, force=True)
            assert _SKIP not in caplog.text
            assert _REFUSAL in caplog.text
            assert authored in returned
            assert _frontier(writer, conversation) == frontier
        else:
            _run_passes(writer, view, shape, mode, conversation, caplog)
        if shape in _OWNERS:
            assert actual == expected
    finally:
        if reader is not None:
            reader.shutdown()
        writer.shutdown()


def test_stored_authored_summary_bytes_are_covered_once(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "off")
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", True)
    monkeypatch.setattr(
        lcm_engine, "summarize_with_escalation",
        lambda **kw: ("Condensed history.\nExpand for details about: prior turns", 1),
    )
    _state_db(tmp_path, [("S", None, None)])
    caplog.set_level(logging.INFO, logger="hermes_lcm")
    writer = _open_engine(tmp_path, "conv")
    try:
        seed = [row for i in range(4) for row in _stamped_turn(f"covered-{i}", 100 + i)]
        short, head, _, frontier = _seed_head(writer, "conv", seed, [])
        authored = {"role": "user", "content": head["content"], "timestamp": 240}
        opener = _stamped_turn("first-live-turn", 235)
        tail = [row for i in range(7) for row in _stamped_turn(f"backlog-{i}", 250 + i)]
        writer.ingest(deepcopy([*short, *opener]))
        source_id = writer._store.append("S", authored, conversation_id="conv")
        for key, value in writer._real_user_scaffold_metadata_rows(authored, source_id):
            writer._store.write_metadata_json([key], value)
        # Model a session that already stored the authored occurrence.
        writer._ingest_cursor = len(short) + len(opener) + 1
        writer.ingest(deepcopy([*short, *opener, authored, *tail]))
        source, = [row for row in _rows(writer) if row["content"] == authored["content"]]
        assert source["role"] == "user" and source["store_id"] == source_id > frontier
        assert writer._has_real_user_scaffold_provenance(source["store_id"])

        view = [authored, *tail]
        occurrences, _ = writer._replay_occurrences(view)
        _assert_skip_refused(writer, view, authored, occurrences, "conv", monkeypatch, caplog)
        writer.compress(deepcopy([*opener, *view]), current_tokens=2_000, force=True)
        assert _SKIP not in caplog.text
        assert Counter(_covered(writer))[source_id] == 1
    finally:
        writer.shutdown()
