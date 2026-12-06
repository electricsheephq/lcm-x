"""Provisional re-ownership followed by refused replay (#1250, #3006; I1, I2, I11, I14)."""

from collections import Counter
import json

import pytest

from tests.invariants.test_issue_1250_publication_paths import bind, digests, rows, turns
from tests.invariants.test_issue_1250_publication_paths import pair  # noqa: F401
from tests.invariants.test_issue_1250_publication_reown import GATEWAY, SESSION, _owners
from tests.invariants.test_issue_3006_post_refusal import _emission_state, _host_flush, _tool_reply


def _project_reply(engine, source_rows):
    """Apply the same text-only tool-group projection to a host or stored run."""
    return engine._sanitize_active_context_messages([
        {"role": row["role"], "content": row["content"]}
        for row in source_rows if row["role"] == "assistant"
    ])


def _prompt_digests(engine, prompt, source_rows, group_ids):
    """Count raw occurrences and project the sources of each visible node."""
    visible = Counter()
    node_ids = set()
    for message in prompt:
        content = message["content"]
        headers = list(engine._LCM_SUMMARY_PART_HEADER_RE.finditer(content))
        if not headers:
            visible.update(digests([message]))
            continue
        if remainder := engine._generated_context_carrier_remainder(message):
            visible.update(digests([dict(message, content=remainder)]))
        for header in headers:
            _, verified = engine._verified_lcm_summary_prefix(content[header.start():])
            if not verified:
                continue
            node_id = verified[0]
            node_ids.add(node_id)
            source_ids = engine._dag.source_message_ids(node_id, limit=len(source_rows) + 1)
            visible.update(digests(source_rows[sid] for sid in source_ids if sid not in group_ids))
            if group_ids <= set(source_ids):
                group = [source_rows[sid] for sid in source_ids if sid in group_ids]
                visible.update(digests(_project_reply(engine, group)))
    return visible, node_ids


@pytest.mark.issue(3006)
def test_refused_replay_of_reowned_tool_group(pair, monkeypatch):  # noqa: F811 (the imported pytest fixture)
    build, _ = pair
    writer = build(SESSION)
    flush = _host_flush()
    early = turns("B early", 3)
    user, reply = turns("B tool", 1)
    carry_user = turns("B carry", 1)[0]
    original = flush([*early, user, *_tool_reply(1), reply, carry_user])
    group = original[-4:-1]

    # Reuse the #3006 host projection shape: the host keeps joined narration,
    # while the original tool-call/result group remains in the store.
    sanitize = writer._sanitize_active_context_messages
    first = {k: v for k, v in group[0].items() if k != "tool_calls"}
    merged, = sanitize([first, group[-1]])

    def project_tool_group(messages, **kwargs):
        if kwargs.get("generated_rows") is not None and all(row in messages for row in group):
            start = messages.index(group[0])
            assert messages[start:start + len(group)] == group
            messages = [*messages[:start], merged, *messages[start + len(group):]]
        return sanitize(messages, **kwargs)

    # Cover the preceding user in B's initial leaf so the gateway's oldest
    # uncovered rows start at the tool call on both trees.
    writer._config.fresh_tail_count = 4
    with monkeypatch.context() as patch:
        patch.setattr(writer, "_sanitize_active_context_messages", project_tool_group)
        kept = writer.compress(original, force=True)
    assert writer.last_compression_status == "compacted"
    assert merged in kept
    writer.on_session_end(SESSION, original)
    bind(writer, SESSION, boundary_reason="compression", old_session_id=SESSION)
    assert _emission_state(writer) == ("adopted",)
    writer._config.fresh_tail_count = 1

    stored = rows(writer, (SESSION,))
    assert digests(stored) == digests(original)
    group_ids = {row["store_id"] for row in stored[-4:-1]}
    assert {_owners(writer)[sid] for sid in group_ids} == {SESSION}
    gateway = build(SESSION, GATEWAY)
    end, _ = writer._verified_lcm_summary_prefix(kept[0]["content"])
    assert end is not None
    gateway_host = [dict(kept[0], content=kept[0]["content"][:end]), *group, original[-1]]
    gateway.ingest(gateway_host)
    assert rows(writer, (SESSION,)) == stored
    existing = {node.node_id for node in writer._dag.get_session_nodes(SESSION)}
    assert gateway.compress(gateway_host, force=True) != gateway_host
    assert gateway.last_compression_status == "compacted"
    gateway_leaf, = [node for node in writer._dag.get_session_nodes(SESSION) if node.node_id not in existing]
    assert set(gateway_leaf.source_ids) == group_ids
    assert rows(writer, (SESSION,)) == [
        dict(row, conversation_id=GATEWAY) if row["store_id"] in group_ids else row
        for row in stored
    ]
    assert writer._lifecycle.get_by_conversation(SESSION).current_session_id is None

    suffix = flush(turns("B suffix", 3))
    refused_input = [*kept, *suffix]
    writer.ingest(refused_input)
    assert writer.compress(refused_input, force=True) != refused_input
    assert writer._conversation_id == SESSION
    handle = writer._emission_handle
    assert handle is not None and _emission_state(writer, handle) == ("proposed",)
    writer.record_rejected_compaction()
    assert _emission_state(writer, handle) == ("refused",)
    writer.note_turn_complete()

    next_turn = flush(turns("B next", 1))
    live = [*refused_input, *next_turn]
    matched_groups = []
    dropped = Counter()
    assembled_tails = []
    match = writer._match_refused_assistant_replay
    replay = writer._committed_replay_drops
    assemble = writer._assemble_context

    def observe_match(*args, **kwargs):
        result = match(*args, **kwargs)
        matched_groups.append(result[1])
        return result

    def observe_drops(working, start, **kwargs):
        result = replay(working, start, **kwargs)
        dropped.update(digests(working[index] for index in result[0]))
        return result

    def observe_assembly(system_msg, tail_messages, *args, **kwargs):
        assembled_tails.append(digests(tail_messages))
        return assemble(system_msg, tail_messages, *args, **kwargs)

    monkeypatch.setattr(writer, "_match_refused_assistant_replay", observe_match)
    monkeypatch.setattr(writer, "_committed_replay_drops", observe_drops)
    monkeypatch.setattr(writer, "_assemble_context", observe_assembly)

    writer.ingest(live)
    before_retry = rows(writer, (SESSION,))
    stored_digests = digests(before_retry)
    merged_digest = digests([merged])
    assert stored_digests == digests(original + suffix + next_turn)
    assert not (stored_digests & merged_digest)

    # Per-turn ingest persists the input. The following compress performs
    # refused replay and passes the surviving tail to context assembly.
    prompt = writer.compress(live, force=True)
    assert group_ids in matched_groups
    assert dropped & merged_digest == merged_digest
    assert assembled_tails and not (assembled_tails[-1] & merged_digest)
    assert rows(writer, (SESSION,)) == before_retry

    expected = digests([*early, user, merged, carry_user, *suffix, *next_turn])
    actual, visible_nodes = _prompt_digests(
        writer, prompt, {row["store_id"]: row for row in before_retry}, group_ids,
    )
    print(json.dumps({
        "gateway_leaf": gateway_leaf.node_id,
        "group_ids": sorted(group_ids),
        "visible_nodes": sorted(visible_nodes),
        "checked_rows": dict(Counter(role for role, _ in expected)),
        "merged_reply_count": sum((actual & merged_digest).values()),
    }, sort_keys=True))
    assert gateway_leaf.node_id in visible_nodes
    assert {key: actual[key] for key in expected} == expected
