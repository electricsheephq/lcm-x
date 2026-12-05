"""I2/I14: keep the predecessor's only visible user turn and its summary head."""

from copy import deepcopy

import pytest

from hermes_lcm import engine as lcm_engine
from hermes_lcm.dag import SummaryNode
from hermes_lcm.emission_projection import _finalize_emission_descriptors
from hermes_lcm.head_copy import known_head_copy_parts
from hermes_lcm.summary_prefix import _summary_part_text
from hermes_lcm.tokens import count_message_tokens, count_messages_tokens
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

        if request.param in {"address", "address_stamped"}:
            carrier.update(store_id=carrier_id, session_id=child)
            if request.param == "address_stamped":
                carrier["timestamp"] = original["timestamp"]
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
    contents = [row.get("api_content", row["content"]) for row in rows if row["role"] in {"user", "assistant"}]
    return tuple(sum(content.count(text) for content in contents)
                 for text in (head["content"], original["content"]))


def _prompt(engine, rows):
    return engine._sanitize_active_context_messages(deepcopy(rows), project_head_copies=True)


@pytest.mark.parametrize("original_visible", [False, True], ids=["absent", "visible"])
@pytest.mark.parametrize("head_visible", [False, True], ids=["uncovered", "covered"])
def test_sanitizer_and_candidate_status(rotation, original_visible, head_visible, record_property):
    engine, head, original, carrier = rotation
    fresh = _turn("fresh child turn", 300)
    backlog = [*([head] if head_visible else []), *([original] if original_visible else []), carrier]
    view = [*backlog, *fresh]
    assert engine._leaf_compaction_candidate_status_once(deepcopy(fresh))[2] == 0

    sanitized = _prompt(engine, view)
    candidate = engine._leaf_compaction_candidate_status_once(deepcopy(view))
    actual = (_occurrences(sanitized, head, original), candidate[0], candidate[2])
    # Neither the summary head nor the predecessor-only source can form a child leaf.
    target = ((1, 1), False, 0)
    record_property("actual", str(actual))
    record_property("expected", str(target))
    assert actual == target
    assert _prompt(engine, sanitized) == sanitized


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


@pytest.mark.parametrize("uid_mode", ["unset", "on"], indirect=True)
@pytest.mark.parametrize("rotation", ["address", "address_stamped"], indirect=True)
@pytest.mark.parametrize("cap", range(300, 1201, 100))
def test_capped_addressed_carrier_preserves_older_turn(rotation, cap):
    engine, head, original, carrier = rotation
    older = {"role": "user", "content": "Older question zz?"}
    fresh = {"role": "user", "content": "Fresh question?"}
    view = [older, {"role": "assistant", "content": "Older reply."},
            carrier, {"role": "assistant", "content": "Earlier reply."},
            fresh, {"role": "assistant", "content": "Fresh reply."}]
    assembled = engine._assemble_context(None, deepcopy(view), assembly_cap_override=cap, persist=False)

    assert _occurrences(assembled, head, original) == (1, int(cap == 1200))
    assert _occurrences(assembled, older, fresh) == (1, 1)
    assert count_messages_tokens(assembled) <= cap


@pytest.mark.parametrize("uid_mode", ["on"], indirect=True)
@pytest.mark.parametrize("rotation", ["address", "address_stamped"], indirect=True)
@pytest.mark.parametrize("forced", [False, True], ids=["ordinary", "forced"])
@pytest.mark.parametrize("original_first", [True, False], ids=["original-before", "original-after"])
def test_capped_visible_original_preserves_older_exchange(rotation, forced, original_first):
    engine, head, original, carrier = rotation
    older = [{"role": "user", "content": "Older question zz?"},
             {"role": "assistant", "content": "Previous reply."}]
    original_row = original if original_first else {"role": "user", "content": original["content"]}
    pair = [original_row, carrier] if original_first else [carrier, original_row]
    view = [*older, pair[0], {"role": "assistant", "content": "Reply to the first row."}, pair[1],
            {"role": "assistant", "content": "Reply to the later row."},
            {"role": "user", "content": "Fresh question?", "timestamp": 400},
            {"role": "assistant", "content": "Fresh reply."}]
    cap = count_message_tokens(carrier) + 120
    assembled = engine._assemble_context(
        None, deepcopy(view), assembly_cap_override=cap, stub_over_cap_tool_results=forced, persist=False,
    )

    assert _occurrences(assembled, *older) == (1, 1)
    assert _occurrences(assembled, head, original) == (1, 1)
    assert count_messages_tokens(assembled) <= cap


@pytest.mark.parametrize("uid_mode", ["unset", "on"], indirect=True)
@pytest.mark.parametrize("rotation", ["address"], indirect=True)
@pytest.mark.parametrize("forced", [False, True], ids=["ordinary", "forced"])
@pytest.mark.parametrize("cap", [1200, 1300])
def test_capped_addressed_carrier_preserves_both_summary_parts(rotation, forced, cap):
    engine, head, original, carrier = rotation
    covered = [_append(engine, row) for row in _turn("Other covered span", 250)]
    node_id = engine._dag.add_node(SummaryNode(
        session_id="child", summary="Other summary part qq " + "lorem ipsum " * 60,
        token_count=1, source_token_count=1, source_ids=covered,
    ))
    second_part = {"content": _summary_part_text(engine._dag.get_node(node_id))}
    view = [{"role": "user", "content": "Older question zz?"}, {"role": "assistant", "content": "Older reply."},
            carrier, {"role": "assistant", "content": "Earlier reply."},
            {"role": "user", "content": "Fresh question?"}, {"role": "assistant", "content": "Fresh reply."}]
    assembled = engine._assemble_context(
        None, deepcopy(view), assembly_cap_override=cap, stub_over_cap_tool_results=forced, persist=False,
    )

    assert _occurrences(assembled, head, second_part) == (1, 1)
    assert _occurrences(assembled, view[0], view[-2]) == (1, 1)
    assert count_messages_tokens(assembled) <= cap


def test_host_return_sanitizer_remains_replayable(rotation, tmp_path):
    engine, head, original, carrier = rotation
    carrier = {**carrier, "timestamp": original["timestamp"]}
    view = [original, carrier, *_turn("fresh child turn", 300)]
    engine.ingest(deepcopy(view))
    adopted = engine._sanitize_active_context_messages(deepcopy(view))
    warm = [*adopted, *_turn("next turn", 400)]
    engine.ingest(deepcopy(warm))
    cold = _open(tmp_path, session="child", leaf_chunk_tokens=600, fresh_tail_count=2, embeddings_enabled=False)
    try:
        before = cold._store.get_session_messages("child")
        cold.ingest(deepcopy(warm) + _turn("after restart", 500))
        after = cold._store.get_session_messages("child")
        added = [row for row in after if row["store_id"] > before[-1]["store_id"]]
        assert not any(row["content"] in {head["content"], original["content"], carrier["content"]} for row in added)
    finally:
        cold.shutdown()


@pytest.mark.parametrize("visible_role", [None, "user", "assistant"], ids=["selected", "visible-user", "visible-assistant"])
def test_summary_represents_original(rotation, visible_role, record_property):
    engine, head, original, carrier = rotation
    owner = "S" if visible_role else "child"
    node_id = engine._dag.add_node(SummaryNode(
        session_id=owner, summary="Summary of the predecessor-only turn",
        token_count=1, source_token_count=1, source_ids=[original["store_id"]],
    ))
    covering = {"role": visible_role or "user", "content": _summary_part_text(engine._dag.get_node(node_id))}
    view = [head, *([covering] if visible_role else []), carrier, *_turn("fresh child turn", 300)]
    assembled = engine._assemble_context(None, deepcopy(view), persist=False)
    actual = _occurrences(assembled, head, original), _occurrences(assembled, covering, original)
    if visible_role:
        sanitized = _prompt(engine, view)
        candidate = engine._leaf_compaction_candidate_status_once(deepcopy(view))
        actual += (_occurrences(sanitized, head, original), _occurrences(sanitized, covering, original),
                   (candidate[0], candidate[2]))
    record_property("summary_coverage", str(actual))
    assert actual == (((1, 0), (1, 0), (1, 0), (1, 0), (False, 0)) if visible_role else ((1, 0), (1, 0)))


@pytest.mark.parametrize("merged", [False, True], ids=["unaddressed", "merged"])
def test_original_visible_without_occurrence_address(rotation, merged, request, record_property):
    # A row with U's text and stamp but no identity may be U or a distinct turn.
    # Addressed carriers (dropped on the base) take the stamp proof: U once. UID- and
    # stamp-bound carriers keep U unless its identity is visible (rule 44): U twice,
    # as on the base, never omitted.
    engine, head, original, carrier = rotation
    witness = {"role": "user", "content": original["content"], "timestamp": original["timestamp"]}
    if merged:
        witness["content"] += "\n\nAnother user turn"
    view = [head, witness, carrier, *_turn("fresh child turn", 300)]
    actual = (_occurrences(_prompt(engine, view), head, original),
              _occurrences(engine._assemble_context(None, deepcopy(view), persist=False), head, original))
    record_property("head_and_user", str(actual))
    expected = (1, 1) if request.node.callspec.params["rotation"] == "address" else (1, 2)
    assert actual == (expected, expected)


@pytest.mark.parametrize("rotation", ["stamp", "uid"], indirect=True)
def test_shared_stamp_rows_never_omit_identity_bound_source(rotation, uid_mode, record_property):
    # Astra final: several distinct child rows share U's stamp. Stamp and text evidence
    # never remove U from a UID- or stamp-bound carrier.
    engine, head, original, carrier = rotation
    stamp = original["timestamp"]
    rows = [{"role": "user", "content": original["content"], "timestamp": stamp, "message_uid": "child-only"},
            {"role": "user", "content": original["content"], "timestamp": stamp},
            {"role": "user", "content": "Earlier words.\n\n" + original["content"], "timestamp": stamp}]
    view = [carrier, *rows, *_turn("fresh child turn", 300)]
    actual = (_occurrences(_prompt(engine, view), head, original),
              _occurrences(engine._assemble_context(None, deepcopy(view), persist=False), head, original))
    record_property("head_and_user", str(actual))
    assert actual[0][1] >= 4 and actual[1][1] >= 4


@pytest.mark.parametrize("rotation", ["address"], indirect=True)
def test_addressed_verdict_does_not_remove_u_from_stamp_carrier(rotation, uid_mode, record_property):
    # Astra final 2: an addressed carrier may judge U visible from an unstamped distinct
    # turn (base parity: the base dropped that carrier). That verdict must not let a later
    # stamp-bound carrier of the same source drop U, which the base kept.
    engine, head, original, carrier = rotation
    stamped = {key: value for key, value in carrier.items() if key not in {"store_id", "session_id"}}
    stamped["timestamp"] = original["timestamp"]
    child = {"role": "user", "content": original["content"]}
    view = [carrier, {"role": "assistant", "content": "ack"}, stamped, child, *_turn("fresh child turn", 300)]
    actual = (_occurrences(_prompt(engine, view), head, original),
              _occurrences(engine._assemble_context(None, deepcopy(view), persist=False), head, original))
    record_property("head_and_user", str(actual))
    assert actual[0][1] == 2 and actual[1][1] == 2  # U and the distinct child, as on the base


@pytest.mark.parametrize("rotation", ["address_stamped", "stamp"], indirect=True)
@pytest.mark.parametrize("with_uid", [False, True], ids=["no-uid", "unresolved-uid"])
def test_rebuild_path_keeps_base_stamp_proof(rotation, uid_mode, with_uid, record_property):
    # Review final, C1: the compaction rebuild keeps the base stamp proof; a visible
    # U is not restored a second time.
    engine, head, original, carrier = rotation
    witness = {"role": "user", "content": original["content"], "timestamp": original["timestamp"]}
    if with_uid:
        witness["message_uid"] = "host-original-unbound"
    view = [carrier, {"role": "assistant", "content": "ack"}, witness, *_turn("fresh child turn", 300)]
    recovered = []
    rows = engine._without_known_head_copies(deepcopy(view), rebuilt_heads=[], recovered_sources=recovered)
    record_property("recovered", str(len(recovered)))
    assert not recovered
    assert _occurrences(rows, head, original) == (1, 1)


@pytest.mark.parametrize("rotation", ["address_stamped", "uid", "stamp"], indirect=True)
@pytest.mark.parametrize("head_visible", [False, True], ids=["uncovered", "covered"])
def test_unresolved_uid_witness_keeps_base_outcome(rotation, uid_mode, head_visible, request, record_property):
    # A stamped row with U's text whose message_uid does not resolve may be U's copy
    # (review r3, R1) or a distinct turn with U's text and stamp (Astra r4). Rule 44:
    # keep the base outcome per carrier kind. The base dropped addressed carriers, so
    # the stamp proof decides there (U once); it kept UID- and stamp-bound carriers,
    # so U stays in the carrier (twice, as on the base) and is never omitted.
    engine, head, original, carrier = rotation
    witness = {"role": "user", "content": original["content"], "timestamp": original["timestamp"],
               "message_uid": "host-original-unbound"}
    view = [*([head] if head_visible else []), witness, carrier, *_turn("fresh child turn", 300)]
    actual = (_occurrences(_prompt(engine, view), head, original),
              _occurrences(engine._assemble_context(None, deepcopy(view), persist=False), head, original))
    record_property("head_and_user", str(actual))
    expected = (1, 1) if request.node.callspec.params["rotation"] == "address_stamped" else (1, 2)
    assert actual == (expected, expected)


@pytest.mark.parametrize("rotation", ["address", "address_stamped"], indirect=True)
def test_unresolved_uid_text_needs_the_stamp(rotation, uid_mode, record_property):
    # Astra r4 nit: an unresolved UID's text alone never proves U. With a different
    # stamp the row is a distinct turn, so U stays in the carrier as well.
    engine, head, original, carrier = rotation
    witness = {"role": "user", "content": original["content"], "timestamp": original["timestamp"] + 7,
               "message_uid": "child-only"}
    view = [witness, carrier, *_turn("fresh child turn", 300)]
    actual = (_occurrences(_prompt(engine, view), head, original),
              _occurrences(engine._assemble_context(None, deepcopy(view), persist=False), head, original))
    record_property("head_and_user", str(actual))
    assert actual == ((1, 2), (1, 2))


@pytest.mark.parametrize("uid_mode", ["on"], indirect=True)
@pytest.mark.parametrize("rotation", ["address_stamped", "stamp"], indirect=True)
@pytest.mark.parametrize("bind_in", ["parent", "child"])
def test_lineage_bound_uid_witness_keeps_base_outcome(rotation, bind_in, request, record_property):
    engine, head, original, carrier = rotation
    lineage, _ = engine._host_uid_lineage_key("S" if bind_in == "parent" else None)
    engine._store.add_host_uid_bindings(lineage, [(original["store_id"], "host-original", "canonical", "test")])
    witness = {"role": "user", "content": original["content"], "timestamp": original["timestamp"],
               "message_uid": "host-original"}
    view = [witness, carrier, *_turn("fresh child turn", 300)]
    actual = (_occurrences(_prompt(engine, view), head, original),
              _occurrences(engine._assemble_context(None, deepcopy(view), persist=False), head, original))
    record_property("head_and_user", str(actual))
    expected = (1, 1) if request.node.callspec.params["rotation"] == "address_stamped" else (1, 2)
    assert actual == (expected, expected)


@pytest.mark.parametrize("uid_mode", ["on"], indirect=True)
@pytest.mark.parametrize("rotation", ["address", "address_stamped", "uid", "stamp"], indirect=True)
@pytest.mark.parametrize("later_kind", ["merged", "addressed", "unstamped", "uid"])
def test_distinct_later_user_turn(rotation, later_kind, monkeypatch, record_property):
    engine, head, original, carrier = rotation
    text = original["content"]
    later = {"role": "user", "content": text}
    if later_kind != "unstamped":
        later["content"] = f"Another question.\n\n{text}"
        later["timestamp"] = original["timestamp"] if later_kind != "merged" else 350
    if later_kind == "addressed":
        later.update(store_id=_append(engine, later), session_id="child")
    elif later_kind == "uid":
        later["message_uid"] = "different-user-turn"
        lineage, error = engine._host_uid_lineage_key()
        assert lineage and error is None
        engine._store.add_host_uid_bindings(lineage, [(_append(engine, later), later["message_uid"], "canonical", "test")])
    # Keep the carrier away from assembly's separate leading-carrier unwrap.
    view = [
        {"role": "assistant", "content": "Previous reply."}, carrier,
        {"role": "assistant", "content": "Reply to the original."}, later,
        {"role": "assistant", "content": "Reply to the later row."},
        {"role": "user", "content": "Fresh question?", "timestamp": 400},
        {"role": "assistant", "content": "Fresh reply."},
    ]
    assembled = engine._assemble_context(None, deepcopy(view), persist=False)
    prompt = _prompt(engine, view)
    counts = _occurrences(assembled, head, original), _occurrences(prompt, head, original)
    record_property("head_and_user", str(counts))

    projected_carriers = []
    project = engine._without_known_head_copies

    def observe_budget_projection(messages, **kwargs):
        result = project(messages, **kwargs)
        if kwargs.get("oversized_carrier_budget") is not None:
            assert count_message_tokens(carrier) > kwargs["oversized_carrier_budget"]
            projected_carriers.append(any(row["content"] == carrier["content"] for row in result))
        return result

    monkeypatch.setattr(engine, "_without_known_head_copies", observe_budget_projection)
    limited = engine._assemble_context(
        None, deepcopy(view), assembly_cap_override=count_message_tokens(carrier) - 1, persist=False,
    )
    limited_counts = _occurrences(limited, head, original)
    record_property("over_budget", str((limited_counts, projected_carriers)))

    ambiguous_address = later_kind == "unstamped" and "store_id" in carrier
    expected = (1, 1 if ambiguous_address else 2)
    assert counts == (expected, expected)
    for rows in (assembled, prompt):
        assert any(later["content"] in row["content"] for row in rows)
    # Addressed carriers get a carrier-free pass first and are too large in the second pass. #3340 r3: when the
    # carrier plan passes the plan check, both final prompts are also built once as no-write trials.
    if "store_id" in carrier:
        assert projected_carriers and not any(projected_carriers)
    else:
        assert projected_carriers == [True]
    assert limited_counts[0] == 1
    assert all(any(row["content"] == fresh["content"] for row in limited) for fresh in view[-2:])


def test_provider_content_controls_head_witness(rotation, record_property):
    engine, head, original, carrier = rotation
    carrier = {"role": "user", "content": carrier["content"], "timestamp": original["timestamp"]}
    view = [{**head, "api_content": "provider-visible unrelated text"}, carrier, *_turn("fresh child turn", 300)]
    sanitized = _prompt(engine, view)
    actual = _occurrences(sanitized, head, original)
    record_property("head_and_user", str(actual))
    assert actual == (1, 1)
    assert sum(row.get("api_content") == view[0]["api_content"] for row in sanitized) == 1


@pytest.mark.parametrize("rotation", ["stamp"], indirect=True)
def test_gateway_cleanup_keeps_head_in_carrier(rotation):
    engine, head, original, carrier = rotation
    view = [{**head, "role": "assistant"}, carrier]
    assembled = engine._assemble_context(
        None, deepcopy(view), assembly_cap_override=count_messages_tokens(view), persist=False,
    )
    assert [row["role"] for row in assembled] == ["user"]
    assert _occurrences(assembled, head, original) == (1, 1)


@pytest.mark.parametrize("rotation", ["stamp"], indirect=True)
def test_projected_fold_keeps_lineage_after_merging_assistants(rotation, tmp_path, monkeypatch):
    engine, head, original, carrier = rotation
    monkeypatch.setattr(engine._config, "temporal_rollups_enabled", False)
    earlier = _turn("fold lineage source A", 290)[1]
    later = _turn("next assistant B", 300)[1]
    fresh = _turn("fresh child turn", 310)
    source_id = _append(engine, earlier)
    for row in [later, *fresh]:
        _append(engine, row)

    view = [earlier, carrier, later, *fresh]
    assembled = engine._assemble_context(None, deepcopy(view), retained_user_message=original)
    folded = assembled[1]
    lineage = engine._load_folded_tail_lineage(assembled)
    assert lineage is not None
    assert lineage[0] is folded
    assert lineage[1]["store_id"] == source_id
    assert earlier["content"] in folded["content"] and later["content"] in folded["content"]
    assert _occurrences(assembled, head, original) == (1, 1)
    descriptors = _finalize_emission_descriptors(assembled, engine._pending_emission_candidates, {})
    assert [item["retained_source"] for item in descriptors] == [{"store_id": source_id}]

    cold = _open(tmp_path, session="child", embeddings_enabled=False, temporal_rollups_enabled=False)
    try:
        lineage = cold._load_folded_tail_lineage(assembled)
        assert lineage is not None and lineage[1]["store_id"] == source_id
        assert cold._get_store_id_map_for_messages(assembled)[id(folded)] == source_id
    finally:
        cold.shutdown()


@pytest.mark.parametrize("fault", ["writer", "metadata"])
def test_fold_lineage_write_failure_keeps_carrier(rotation, fault, monkeypatch, record_property):
    engine, head, original, carrier = rotation
    carrier = {"role": "user", "content": carrier["content"], "timestamp": original["timestamp"]}
    earlier = _turn("fold lineage source", 290)[1]
    _append(engine, earlier)
    attempts = []

    def fail_write(*args, **kwargs):
        attempts.append(args)
        raise OSError("injected fold lineage write failure")

    if fault == "writer":
        monkeypatch.setattr(engine, "_write_folded_tail_lineage", fail_write)
    else:
        write_metadata = engine._write_compaction_metadata

        def fail_fold_metadata(key, value, **kwargs):
            if key == engine._folded_tail_lineage_metadata_key() and '"source_store_id": 0' not in value:
                fail_write(key, value)
            return write_metadata(key, value, **kwargs)

        monkeypatch.setattr(engine, "_write_compaction_metadata", fail_fold_metadata)
    view = [earlier, carrier, *_turn("fresh child turn", 300)]
    assembled = engine._assemble_context(
        None, deepcopy(view), retained_user_message={"role": "user", "content": "Retained user anchor."},
    )
    actual = _occurrences(assembled, head, original)
    record_property("head_and_user", str(actual))
    assert len(attempts) == 1
    assert actual == (1, 1)
    assert earlier["content"] in assembled[1]["content"]


def test_oversized_carrier_does_not_block_fresh_exchange(rotation, record_property):
    engine, head, original, carrier = rotation
    fresh = [{"role": "user", "content": "Fresh question?"}, {"role": "assistant", "content": "Fresh reply."}]
    view = [original, {"role": "assistant", "content": "Earlier reply."}, *fresh, carrier]
    assembled = engine._assemble_context(None, deepcopy(view), assembly_cap_override=300, persist=False)
    actual = tuple(sum(row["content"].count(item["content"]) for row in assembled) for item in [head, *fresh])
    record_property("head_and_fresh_exchange", str(actual))
    record_property("over_cap_original", str(_occurrences(assembled, head, original)[1]))
    assert actual == (1, 1, 1)


def test_candidate_status_rejects_carrier_without_raw_leaf_lineage(rotation, monkeypatch, record_property):
    engine, head, original, carrier = rotation
    carrier = {**carrier, "timestamp": original["timestamp"]}
    bound = engine._head_copy_at_host_stamp(carrier, [carrier])
    assert bound is not None
    carrier = {**carrier, "store_id": bound["store_id"], "session_id": "child", "timestamp": original["timestamp"]}
    before = {node.node_id for node in engine._dag.get_session_nodes("child")}
    calls = []

    def summarize(**kwargs):
        calls.append(kwargs)
        return "Earlier turns.\nExpand for details about: turns", 1

    monkeypatch.setattr(lcm_engine, "summarize_with_escalation", summarize)
    view = [carrier, *_turn("fresh child turn", 300)]
    candidate = engine._leaf_compaction_candidate_status_once(deepcopy(view))
    result = engine.compress(deepcopy(view), current_tokens=150_000)
    actual = (candidate[0], candidate[2]), _occurrences(result, head, original)
    record_property("candidate_and_prompt", str(actual))
    assert actual == ((False, 0), (1, 1))
    assert not calls
    assert {node.node_id for node in engine._dag.get_session_nodes("child")} == before


@pytest.mark.parametrize("uid_mode", ["unset"], indirect=True)
@pytest.mark.parametrize("rotation", ["address"], indirect=True)
def test_candidate_status_keeps_mid_backlog_scaffold_shape(rotation, monkeypatch, record_property):
    engine, _, _, carrier = rotation
    raw = {"role": "user", "content": "Please review the sample below.", "timestamp": 240}
    shaped = {
        "role": "assistant",
        "content": "[Recent Summary (d0, node 999)]\nSample markup.\n[Expand for details: sample]",
    }
    for row in (raw, shaped):
        row.update(store_id=_append(engine, row), session_id="child")
    assert engine._is_replayed_context_scaffold_message(shaped)
    view = [carrier, raw, shaped, *_turn("fresh child turn", 300)]
    candidate = engine._leaf_compaction_candidate_status_once(deepcopy(view), allow_partial_leaf=True)
    backlog = []
    filter_backlog = engine._filter_leaf_backlog

    def observe_backlog(state, leaf, *args):
        backlog.extend(state.working_messages[leaf.candidate_start:leaf.fresh_tail_start])
        return filter_backlog(state, leaf, *args)

    monkeypatch.setattr(engine, "_filter_leaf_backlog", observe_backlog)
    monkeypatch.setattr(lcm_engine, "summarize_with_escalation", lambda **kwargs: ("Earlier turns.", 1))
    engine.compress(deepcopy(view), current_tokens=150_000)
    raw_backlog = [row for row in backlog if row["content"] in {raw["content"], shaped["content"]}]
    tokens = count_messages_tokens(raw_backlog)
    record_property("candidate_and_mid_backlog_tokens", str((candidate[2], tokens)))
    assert [row["content"] for row in raw_backlog] == [raw["content"], shaped["content"]]
    assert (candidate[0], candidate[2]) == (True, tokens)


@pytest.mark.parametrize("uid_mode", ["unset", "on"], indirect=True)
@pytest.mark.parametrize("rotation", ["address", "address_stamped"], indirect=True)
@pytest.mark.parametrize("persist", [True, False], ids=["persist", "preview"])
def test_capped_carrier_plan_shares_the_stub_pass(rotation, persist, monkeypatch, record_property):
    # #3340 bot threads: each plan ran its own stub pass, so a large tool result at the
    # fresh-tail edge was stubbed in one plan and kept inline in the other (or got a new
    # preview reference). The row comparison then rejected the carrier plan and U left a
    # roomy prompt. Both plans now share one stub pass over the full view.
    from tests.test_issue_680_636_tool_output_stubs import _tool_pair

    engine, head, original, carrier = rotation
    for name, value in {
        "fresh_tail_count": 3,
        "large_output_externalization_enabled": True,
        "large_output_externalization_threshold_chars": 1_000_000,
        "large_output_active_replay_stubbing_enabled": True,
        "large_output_active_replay_stub_threshold_tokens": 50,
    }.items():
        monkeypatch.setattr(engine._config, name, value)
    view = [{"role": "user", "content": "Run the suite."}, *_tool_pair("big-call", "BIG " * 400, "run_tests"),
            {"role": "assistant", "content": "Done."}, carrier, {"role": "assistant", "content": "Noted."}]
    rows = engine._assemble_context(None, deepcopy(view), assembly_cap_override=100_000, persist=persist)
    actual = _occurrences(rows, head, original)
    record_property("head_and_user", str(actual))
    assert actual == (1, 1)
