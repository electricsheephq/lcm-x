"""I2/I14: compress preserves a head carrier's user turn until it is covered."""

import json
from copy import deepcopy

import pytest

from hermes_lcm import host_uid_emit
from hermes_lcm.head_copy import is_known_head_copy
from hermes_lcm.message_content import normalize_content_value, text_content_for_pattern_matching
from hermes_lcm.summary_prefix import complete_summary_coverage, verify_summary_prefix
from hermes_lcm.tokens import count_messages_tokens
from tests.invariants.test_hotfix_stored_summary_head import (
    RELATION,
    _append,
    _append_bound_carrier,
    _head_with_remainder,
)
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
        assert result[0]["role"] == "user" and verify_summary_prefix(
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
        assert [(row["store_id"], row["content"]) for row in _rows(engine)
                if f"[{TAG}]" in row["content"]] == [(source_id, remainder), (copy_id, head["content"])]
    finally:
        engine.shutdown()


@pytest.mark.parametrize("mode", ["unset", "shadow", "off", "on"])
@pytest.mark.parametrize("address", [False, True], ids=["uid-only", "address"])
@pytest.mark.parametrize("force", [False, True], ids=["unforced", "forced"])
@pytest.mark.parametrize("shape", ["pure-head", "string-protected", "list-protected", "list-open", "head-in-view"])
def test_sibling_views_keep_head_and_user(tmp_path, monkeypatch, mode, address, force, shape, summaries):  # noqa: F811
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
        original, reply = retained
        remainder = original["content"]
        list_original = {**original, "content": [{"type": "text", "text": remainder}]}
        if shape == "list-open":
            original = list_original  # This arm starts with the structured form already durable.
        engine.ingest(deepcopy(covered + [original]))
        covered_user, covered_reply, source_id = [row["store_id"] for row in _rows(engine)]
        covered_ids = [covered_user, covered_reply]
        if shape == "pure-head":
            covered_ids.append(source_id)
        _stage(engine, 0, covered_ids)
        engine._last_compacted_store_id = covered_ids[-1]
        node, = engine._dag.get_session_nodes("S")
        pure = _head_with_remainder("", node)["content"][:-2]
        head = {"role": "user", "content": pure}
        if shape == "pure-head":
            carrier = {**head, "timestamp": original["timestamp"]}
            copy_id = _append(engine, carrier, RELATION)
        else:
            carrier = _head_with_remainder(normalize_content_value(original["content"]), node)
            copy_id = _append_bound_carrier(engine, carrier, source_id=source_id)
        store = engine._store
        copy = store.get(copy_id)
        assert is_known_head_copy(store.connection, copy)
        lineage, error = engine._host_uid_lineage_key()
        assert lineage and error is None
        store.add_host_uid_bindings(lineage, [(copy_id, "host-head-copy", "canonical", "test")])
        carrier.update(message_uid="host-head-copy", timestamp=copy["observed_at"])
        if address:
            carrier.update(store_id=copy_id, session_id="S")
        preceding = []
        if shape == "head-in-view":
            preceding = [head]
        elif shape in {"list-open", "list-protected"}:
            preceding = [list_original]
        elif shape == "string-protected":
            preceding = [original]
        live = deepcopy([*preceding, carrier, reply, *_turn("later", 300), *_turn("fresh", 400)])

        with monkeypatch.context() as first_pass:
            if shape in {"string-protected", "list-protected", "head-in-view"}:
                first_pass.setattr(engine._config, "fresh_tail_count", len(live) + 1)
            result = engine.compress(live, current_tokens=150_000, force=force)
        first_status = engine.last_compression_status
        first_nodes = engine._dag.get_session_nodes("S")
        head_count = raw_count = 0
        node_ids = set()
        for row in result:
            content = text_content_for_pattern_matching(row["content"]) or ""
            end, prefix_ids = verify_summary_prefix(content, engine._dag.get_node, lambda owner: owner == "S")
            head_count += bool(prefix_ids)
            node_ids.update(prefix_ids)
            raw_count += row["role"] == "user" and content[end or 0:].lstrip("\n") in (
                remainder, normalize_content_value(original["content"]),
            )
        _, covered_in_view = complete_summary_coverage(store.connection, sorted(node_ids), [source_id])
        if not any(source_id in leaf.source_ids for leaf in first_nodes):
            engine.compress(deepcopy(result) + [{"role": "user", "content": "next turn", "timestamp": 500}],
                            current_tokens=150_000)
        source_claims = [store_id for leaf in engine._dag.get_session_nodes("S") for store_id in leaf.source_ids]
        stored_originals = [row["store_id"] for row in _rows(engine)
                            if row["content"] == normalize_content_value(original["content"])]
        assert (
            head_count, node.node_id in node_ids or source_id in covered_in_view,
            raw_count <= 1 and (bool(raw_count) or source_id in covered_in_view),
            sum(text.count(f"[{TAG}]") for text in summaries),
            source_claims.count(source_id), source_claims.count(copy_id), stored_originals,
        ) == (1, True, True, int(shape != "pure-head"), 1, 0, [source_id]), (
            first_status, node_ids, [leaf.source_ids for leaf in first_nodes]
        )
        if shape == "list-protected":
            assert node_ids == {leaf.node_id for leaf in first_nodes}
            assert any(row["content"] == list_original["content"] for row in result)
        assert store.get(copy_id)["content"] == copy["content"]
    finally:
        engine.shutdown()


@pytest.mark.parametrize("ambiguity", ["view-twice", "store-twin"])
def test_ambiguous_stamp_keeps_carrier(tmp_path, monkeypatch, ambiguity):
    monkeypatch.delenv("LCM_HOST_MESSAGE_UID", raising=False)
    _state_db(tmp_path, [("S", None, None)])
    engine = _open(tmp_path, embeddings_enabled=False)
    try:
        covered = _append(engine, _turn("covered", 100)[0])
        original = _turn(TAG, 200)[0]
        source_id = _append(engine, original)
        _stage(engine, 0, [covered])
        node, = engine._dag.get_session_nodes("S")
        carrier = {**_head_with_remainder(original["content"], node), "timestamp": original["timestamp"]}
        copy_id = _append_bound_carrier(engine, carrier, source_id=source_id)
        store = engine._store
        assert is_known_head_copy(store.connection, store.get(copy_id))
        view = [carrier]
        if ambiguity == "view-twice":
            view.append(dict(carrier))
        else:
            _append_bound_carrier(engine, carrier, source_id=source_id)
        result = engine.compress(view, current_tokens=1)
        assert [row["content"] for row in result] == [row["content"] for row in view]
    finally:
        engine.shutdown()


@pytest.mark.parametrize(
    "shape, force, mode",
    [pytest.param("absent", True, "on", id="absent-forced-on")]
    + [
        pytest.param(shape, force, mode, id=f"{shape}-{'forced' if force else 'unforced'}-{mode}")
        for shape in ("string-before", "string-after", "list-before", "list-after")
        for force in (False, True)
        for mode in ("unset", "on")
    ],
)
def test_child_rebuild_claims_source_once(tmp_path, monkeypatch, summaries, shape, force, mode):  # noqa: F811
    if mode == "unset":
        monkeypatch.delenv("LCM_HOST_MESSAGE_UID", raising=False)
    else:
        monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", False)
    _state_db(tmp_path, [("S", None, "compression"), ("child", "S", None)])
    engine = _open(tmp_path, leaf_chunk_tokens=600, embeddings_enabled=False)
    try:
        covered = _turn("covered", 100)
        original, reply = _turn(TAG, 200)
        engine.ingest(deepcopy([*covered, original]))
        first, frontier, source_id = [row["store_id"] for row in _rows(engine)]
        _stage(engine, 0, [first, frontier])
        engine._last_compacted_store_id = frontier
        node, = engine._dag.get_session_nodes("S")
        head = _head_with_remainder(original["content"], node)
        copy_id = _append_bound_carrier(engine, head, source_id=source_id)
        store = engine._store
        assert is_known_head_copy(store.connection, store.get(copy_id))
        engine.on_session_start("child", boundary_reason="compression", old_session_id="S",
                                conversation_id="conv", platform="telegram", context_length=200_000)
        # Model a legacy handoff that left the referenced head node owned by the parent.
        engine._dag.reassign_session_nodes("child", "S")
        assert is_known_head_copy(store.connection, store.get(copy_id))
        proof = {"version": 2, "conversation_id": "conv", "hermes_home": engine._hermes_home,
                 "carry_ranges": [["S", frontier, copy_id]]}
        store.write_metadata_json(["compaction_commit_proof:child"], json.dumps(proof))
        assert engine._load_compression_carry_ranges(with_anchor=False) == [("S", frontier, copy_id)]
        assert store.get_session_count("child") == 0
        carrier = {**head, "session_id": "S", "store_id": copy_id, "timestamp": original["timestamp"]}
        visible_original = original
        if shape.startswith("list-"):
            visible_original = {**original, "content": [{"type": "text", "text": original["content"]}]}
        view = [carrier]
        if shape.endswith("-before"):
            view.insert(0, visible_original)
        elif shape.endswith("-after"):
            view.append(visible_original)
        live = deepcopy([*view, reply, *_turn("later", 300), *_turn("fresh", 400)])
        result = engine.compress(live, current_tokens=150_000, force=force)
        status = engine.last_compression_status
        has_head = any(verify_summary_prefix(
            row["content"], engine._dag.get_node, lambda owner: owner in {"S", "child"}
        )[1] for row in result if row["role"] == "user")
        engine.compress(deepcopy(result) + [{"role": "user", "content": "next turn", "timestamp": 500}],
                        current_tokens=150_000)

        claims = [store_id for sid in ("S", "child") for leaf in engine._dag.get_session_nodes(sid)
                  for store_id in leaf.source_ids]
        stored = [row["store_id"] for sid in ("S", "child") for row in store.get_session_messages(sid)
                  if f"[{TAG}]" in row["content"]]
        assert (
            has_head,
            sum(text.count(f"[{TAG}]") for text in summaries),
            sum(claims.count(store_id) for store_id in stored if store_id != copy_id),
            claims.count(copy_id),
        ) == (True, 1, 1, 0), (status, stored, claims)
        if shape == "absent":
            assert stored == [source_id, copy_id]
    finally:
        engine.shutdown()
