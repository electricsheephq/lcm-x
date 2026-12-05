"""I2/I14: keep the predecessor's only visible user turn and its summary head."""

from copy import deepcopy

import pytest

from hermes_lcm.head_copy import known_head_copy_parts
from hermes_lcm.summary_prefix import _summary_part_text
from hermes_lcm.tokens import count_messages_tokens
from tests.invariants.test_hotfix_stored_summary_head import (
    _append,
    _append_bound_carrier,
    _head_with_remainder,
)
from tests.invariants.test_issue_2815_uid_restart import _open
from tests.test_host_uid_shadow import _state_db
from tests.test_issue_581_582_store_complete_survival import _stage, _turn


@pytest.fixture(params=["unset", "shadow", "on"])
def uid_mode(request, monkeypatch):
    if request.param == "unset":
        monkeypatch.delenv("LCM_HOST_MESSAGE_UID", raising=False)
    else:
        monkeypatch.setenv("LCM_HOST_MESSAGE_UID", request.param)


@pytest.fixture(params=["address", "uid", "stamp"])
def rotation(tmp_path, uid_mode, request):
    parent, child = "S", "child"
    _state_db(tmp_path, [(parent, None, "compression"), (child, parent, None)])
    engine = _open(tmp_path, leaf_chunk_tokens=600, fresh_tail_count=2, embeddings_enabled=False)
    try:
        covered = [_append(engine, row) for row in _turn("covered before rotation", 100)]
        original = _turn("predecessor-only user turn", 200)[0]
        original["content"] += " alpha beta gamma delta" * 150
        source_id = _append(engine, original)
        _stage(engine, 0, covered)
        engine._last_compacted_store_id = covered[-1]
        node, = engine._dag.get_session_nodes(parent)
        engine.on_session_start(
            child, boundary_reason="compression", old_session_id=parent,
            conversation_id="conv", platform="telegram", context_length=200_000,
        )
        assert engine._rotation_predecessor_session_ids(child) == [parent]
        node = engine._dag.get_node(node.node_id)
        assert node.session_id == child

        head_text = _summary_part_text(node)
        carrier = _head_with_remainder(original["content"], node)
        carrier_id = _append_bound_carrier(engine, carrier, source_id=source_id)
        store = engine._store
        source = store.get(source_id)
        stored_carrier = store.get(carrier_id)
        assert (source["session_id"], stored_carrier["session_id"]) == (parent, child)
        assert known_head_copy_parts(store.connection, stored_carrier) == (
            len(head_text), source_id, [node.node_id],
        )
        assert [row["store_id"] for session in (parent, child)
                for row in store.get_session_messages(session)
                if row["role"] == "user" and row["content"] == original["content"]] == [source_id]

        if request.param == "address":
            carrier.update(store_id=carrier_id, session_id=child)
        elif request.param == "uid":
            carrier["message_uid"] = "host-head-copy"
            lineage, error = engine._host_uid_lineage_key()
            assert lineage and error is None
            store.add_host_uid_bindings(lineage, [(carrier_id, carrier["message_uid"], "canonical", "test")])
        else:
            carrier["timestamp"] = original["timestamp"]
        original.update(store_id=source_id, session_id=parent)
        yield engine, {"role": "user", "content": head_text}, original, carrier
        assert store.get(source_id) == source
        assert store.get(carrier_id) == stored_carrier
    finally:
        engine.shutdown()


def _occurrences(rows, head, original):
    contents = [row["content"] for row in rows if row["role"] == "user"]
    return tuple(sum(content.count(text) for content in contents)
                 for text in (head["content"], original["content"]))


@pytest.mark.parametrize("original_visible", [False, True], ids=["absent", "visible"])
@pytest.mark.parametrize("head_visible", [False, True], ids=["uncovered", "covered"])
def test_sanitizer_and_candidate_status(rotation, original_visible, head_visible, record_property):
    engine, head, original, carrier = rotation
    fresh = _turn("fresh child turn", 300)
    backlog = [*([head] if head_visible else []), *([original] if original_visible else []), carrier]
    view = [*backlog, *fresh]
    assert engine._leaf_compaction_candidate_status_once(deepcopy(fresh))[2] == 0

    expected = [head, original] if head_visible or original_visible else [carrier]
    sanitized = engine._sanitize_active_context_messages(deepcopy(view))
    candidate = engine._leaf_compaction_candidate_status_once(deepcopy(view))
    actual = (_occurrences(sanitized, head, original), candidate[0], candidate[2])
    expected_tokens = count_messages_tokens(expected)
    target = (_occurrences(expected, head, original), expected_tokens >= 600, expected_tokens)
    record_property("actual", str(actual))
    record_property("expected", str(target))
    assert actual == target


@pytest.mark.parametrize("original_visible", [False, True], ids=["absent", "visible"])
@pytest.mark.parametrize("leading", [False, True], ids=["nonleading", "leading"])
def test_assembly_renders_head_and_user_once(rotation, original_visible, leading, record_property):
    engine, head, original, carrier = rotation
    fresh = _turn("fresh child turn", 300)
    # A non-leading carrier cannot rely on the leading-carrier unwrap in assembly.
    prefix = [] if leading else [{"role": "assistant", "content": "Earlier reply."}]
    view = [*prefix, carrier, *([original] if original_visible else []), *fresh]
    assembled = engine._assemble_context(None, deepcopy(view), persist=False)
    counts = _occurrences(assembled, head, original)
    record_property("head_and_user", str(counts))
    assert counts == (1, 1)
