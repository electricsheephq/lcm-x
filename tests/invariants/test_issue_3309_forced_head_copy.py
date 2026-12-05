"""I2/I14: compress preserves a head carrier's user turn until it is covered."""

import json
from collections import Counter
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
    _summary_node,
)
from tests.invariants.test_issue_2815_uid_restart import _open
from tests.test_host_uid_shadow import _state_db
from tests.test_issue_581_582_store_complete_survival import _rows, _stage, _turn, summaries  # noqa: F401


TAG = "one distinct carrier remainder"


def _returned_occurrences(engine, result, turns, *, carrier_source=None):
    """Count verified nodes and raw or summarized occurrences in the returned list."""
    nodes, users = Counter(), Counter()
    store = engine._store
    for row in result:
        if row["role"] != "user":
            continue
        content = text_content_for_pattern_matching(row["content"]) or ""
        end, node_ids = verify_summary_prefix(content, engine._dag.get_node, lambda owner: owner == "S")
        nodes.update(node_ids)
        if node_ids:
            _, covered = complete_summary_coverage(store.connection, node_ids, list(turns))
            users.update(covered)
        remainder = content[end or 0:].removeprefix("\n\n---\n\n").lstrip("\n")
        if end and carrier_source and row.get("message_uid") == "host-head-copy" and remainder:
            assert remainder == turns[carrier_source]["content"]
            users[carrier_source] += 1
            continue
        for store_id, occurrence in turns.items():
            if (remainder == occurrence["content"] and row.get("timestamp") == occurrence.get("timestamp")
                    and (not row.get("message_uid") or row["message_uid"] == occurrence.get("message_uid"))):
                users[store_id] += 1
    return nodes, users


@pytest.mark.parametrize("mode", ["unset", "on"])
@pytest.mark.parametrize("force", [False, True], ids=["unforced", "forced"])
@pytest.mark.parametrize("carrier_key", ["uid-only", "address", "stamp"])
@pytest.mark.parametrize("later_stamp", [True, False], ids=["stamped", "unstamped"])
def test_byte_equal_later_turn_is_a_distinct_occurrence(
    tmp_path, monkeypatch, mode, force, carrier_key, later_stamp, record_property,
):
    if mode == "unset":
        monkeypatch.delenv("LCM_HOST_MESSAGE_UID", raising=False)
    else:
        monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", False)
    _state_db(tmp_path, [("S", None, None)])
    engine = _open(tmp_path, fresh_tail_count=10, embeddings_enabled=False, temporal_rollups_enabled=False)
    try:
        first_id = _append(engine, _turn("covered", 100)[0])
        original = {"role": "user", "content": "continue", "timestamp": 200, "message_uid": "earlier-user"}
        source_id = _append(engine, original)
        _stage(engine, 0, [first_id])
        engine._last_compacted_store_id = first_id
        node, = engine._dag.get_session_nodes("S")
        carrier = _head_with_remainder(original["content"], node)
        copy_id = _append_bound_carrier(engine, carrier, source_id=source_id)
        later = {**original, "timestamp": 300, "message_uid": "later-user"}
        later_id = _append(engine, later)
        store = engine._store
        assert is_known_head_copy(store.connection, store.get(copy_id))
        assert store.get(source_id)["observed_at"] != store.get(later_id)["observed_at"]
        lineage, error = engine._host_uid_lineage_key()
        assert lineage and error is None
        store.add_host_uid_bindings(lineage, [
            (source_id, original["message_uid"], "canonical", "test"),
            (copy_id, "host-head-copy", "canonical", "test"),
            (later_id, later["message_uid"], "canonical", "test"),
        ])
        if carrier_key == "uid-only":
            carrier["message_uid"] = "host-head-copy"
        elif carrier_key == "address":
            carrier.update(store_id=copy_id, session_id="S", timestamp=original["timestamp"])
        else:
            carrier["timestamp"] = original["timestamp"]
        if not later_stamp:
            later.pop("timestamp")  # Keep the durable row and UID when the host omits the stamp.
            if mode == "unset":
                later.update(store_id=later_id, session_id="S")
        result = engine.compress([carrier, {"role": "assistant", "content": "first reply"}, later],
                                 current_tokens=150_000, force=force)
        nodes, users = _returned_occurrences(engine, result, {source_id: original, later_id: later},
                                             carrier_source=source_id)
        counts = (nodes[node.node_id], users[source_id], users[later_id])
        record_property("counts", str(counts))
        assert counts == (1, 1, 1), engine.last_compression_status
    finally:
        engine.shutdown()


@pytest.mark.parametrize("mode", ["unset", "on"])
@pytest.mark.parametrize("force", [False, True], ids=["unforced", "forced"])
@pytest.mark.parametrize("shape", [
    "visible-superset", "stored-subset-first", "stored-superset-first", "stored-partial-overlap",
    "covered-source", "covered-source-in-copy",
])
def test_overlapping_heads_keep_each_node_and_user_once(tmp_path, monkeypatch, mode, force, shape, record_property):
    if mode == "unset":
        monkeypatch.delenv("LCM_HOST_MESSAGE_UID", raising=False)
    else:
        monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", False)
    _state_db(tmp_path, [("S", None, None)])
    engine = _open(tmp_path, fresh_tail_count=10, embeddings_enabled=False, temporal_rollups_enabled=False)
    try:
        first = _turn("covered", 100)[0]
        first_id = _append(engine, first)
        node_a = _summary_node(engine, [first_id])
        later = _turn(TAG, 200)[0]
        later_id = _append(engine, later)
        node_b = _summary_node(engine, [later_id])
        turns = {first_id: first, later_id: later}
        expected_nodes = [node_a.node_id, node_b.node_id]
        old_nodes, new_nodes = (node_a,), (node_a, node_b)
        if shape == "stored-partial-overlap":
            newest = _turn("newest", 300)[0]
            newest_id = _append(engine, newest)
            node_c = _summary_node(engine, [newest_id])
            turns[newest_id] = newest
            expected_nodes.append(node_c.node_id)
            old_nodes, new_nodes = (node_a, node_b), (node_b, node_c)
        existing_head = _head_with_remainder("", *new_nodes)
        existing_head["content"] = existing_head["content"][:-2]
        if shape.startswith("covered-source"):
            # The new node covers the real turn behind an older carrier's head.
            copy = _head_with_remainder(later["content"], *old_nodes)
            copy_id = _append_bound_carrier(engine, copy, source_id=later_id)
            copy["timestamp"] = later["timestamp"]
        else:
            copy = _head_with_remainder("", *old_nodes)
            copy["content"] = copy["content"][:-2]
            copy_id = _append(engine, copy, RELATION)
        copy.update(store_id=copy_id, session_id="S")
        assert is_known_head_copy(engine._store.connection, engine._store.get(copy_id))
        if shape.startswith("stored-") or shape == "covered-source-in-copy":
            existing_id = _append(engine, existing_head, RELATION)
            existing_head.update(store_id=existing_id, session_id="S")
            assert is_known_head_copy(engine._store.connection, engine._store.get(existing_id))
        live = [existing_head, copy] if shape == "stored-superset-first" else [copy, existing_head]
        result = engine.compress(live, current_tokens=150_000, force=force)
        nodes, users = _returned_occurrences(engine, result, turns)
        counts = tuple(nodes[node_id] for node_id in expected_nodes) + tuple(users[store_id] for store_id in turns)
        record_property("counts", str(counts))
        assert counts == (1,) * (len(expected_nodes) + len(turns)), engine.last_compression_status
    finally:
        engine.shutdown()


@pytest.mark.parametrize("mode", ["unset", "on"])
@pytest.mark.parametrize("force", [False, True], ids=["cleanup-only", "forced-protected"])
@pytest.mark.parametrize("carrier_key", ["address", "uid-only", "stamp"])
@pytest.mark.parametrize("shape", ["superset", "condensed"])
def test_visible_head_keeps_recovered_user_without_duplicate_prefix(
    tmp_path, monkeypatch, shape, carrier_key, force, mode, record_property,
):
    if mode == "unset":
        monkeypatch.delenv("LCM_HOST_MESSAGE_UID", raising=False)
    else:
        monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", False)
    _state_db(tmp_path, [("S", None, None)])
    engine = _open(tmp_path, fresh_tail_count=10, embeddings_enabled=False, temporal_rollups_enabled=False)
    try:
        first_id = _append(engine, _turn("first covered turn", 100)[0])
        second_id = _append(engine, _turn("second covered turn", 200)[0])
        _stage(engine, 0, [first_id])
        _stage(engine, first_id, [second_id])
        engine._last_compacted_store_id = second_id
        node_a, node_b = sorted(engine._dag.get_session_nodes("S"), key=lambda node: node.node_id)
        expected_nodes = [node_a.node_id, node_b.node_id]
        visible_nodes = (node_a, node_b)
        if shape == "condensed":
            arc = _summary_node(engine, expected_nodes.copy(), depth=1)
            parent = _summary_node(engine, [arc.node_id], depth=2)
            expected_nodes.extend([arc.node_id, parent.node_id])
            visible_nodes = (parent,)
        head = _head_with_remainder("", *visible_nodes)
        head["content"] = head["content"][:-2]
        _append(engine, head)

        original, reply = _turn(TAG, 300)
        source_id = _append(engine, original)
        carrier = _head_with_remainder(original["content"], node_a)
        copy_id = _append_bound_carrier(engine, carrier, source_id=source_id)
        store = engine._store
        assert is_known_head_copy(store.connection, store.get(copy_id))
        if carrier_key == "address":
            carrier.update(store_id=copy_id, session_id="S")
        elif carrier_key == "uid-only":
            lineage, error = engine._host_uid_lineage_key()
            assert lineage and error is None
            carrier["message_uid"] = "host-head-copy"
            store.add_host_uid_bindings(lineage, [(copy_id, carrier["message_uid"], "canonical", "test")])
        else:
            carrier["timestamp"] = original["timestamp"]

        if not force:
            engine.threshold_tokens = 20_000
            engine._compaction_request.below_threshold_cleanup_only = True
        result = engine.compress([head, carrier, reply], current_tokens=150_000 if force else 1, force=force)

        nodes = Counter()
        user_count = head_count = 0
        for row in result:
            if row["role"] != "user":
                continue
            content = text_content_for_pattern_matching(row["content"]) or ""
            end, node_ids = verify_summary_prefix(content, engine._dag.get_node, lambda owner: owner == "S")
            while node_ids:
                node_id = node_ids.pop()
                nodes[node_id] += 1
                node = engine._dag.get_node(node_id)
                if node.source_type == "nodes":
                    node_ids.extend(node.source_ids)
            remainder = content[end or 0:].removeprefix("\n\n---\n\n").lstrip("\n")
            user_count += remainder == original["content"]
            head_count += content == head["content"]
        counts = tuple(nodes[node_id] for node_id in expected_nodes) + (user_count, head_count)
        record_property("counts", str(counts))
        assert {node.node_id for node in engine._dag.get_session_nodes("S")} == set(expected_nodes)
        assert (nodes, user_count, head_count) == (Counter(expected_nodes), 1, 1), (
            counts, engine.last_compression_status,
        )
    finally:
        engine.shutdown()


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
