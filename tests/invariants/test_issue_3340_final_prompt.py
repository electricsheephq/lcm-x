"""#3340 review r3: the capped carrier prompt replaces the base prompt only when its FINAL rows keep everything the
base prompt shows. Projection and the leading-row cleanup run after the plan, so a plan-level check is not enough.

Each cell assembles the view without the carrier (what the base assembly sees: it drops addressed carriers at
entry) and with it, and counts each target text in the model-visible rows (``api_content`` when set). No target
may appear fewer times with the carrier than without it.
"""
from copy import deepcopy

import pytest

from hermes_lcm import engine as lcm_engine
from hermes_lcm import tokens
from hermes_lcm.dag import SummaryNode
from hermes_lcm.head_copy import known_head_copy_parts


def _row(role, content, **kw):
    return dict(role=role, content=content, **kw)


@pytest.fixture
def rig(tmp_path, monkeypatch):
    monkeypatch.delenv("LCM_HOST_MESSAGE_UID", raising=False)
    monkeypatch.setattr(tokens, "_encoder", None)
    monkeypatch.setattr(tokens, "_encoder_ready", True)
    engine = lcm_engine.LCMEngine(
        lcm_engine.LCMConfig(database_path=str(tmp_path / "lcm.db"), embeddings_enabled=False,
                             temporal_rollups_enabled=False),
        hermes_home=str(tmp_path),
    )
    engine._session_id, engine._conversation_id = "S", "conv"

    def add(row):
        return engine._store.append("S", row, conversation_id="conv")

    def node(summary, source, depth=0):
        made = SummaryNode(session_id="S", summary=summary, source_ids=[source], depth=depth,
                           source_type="nodes" if depth else "messages")
        engine._dag.add_node(made)
        return made, lcm_engine._summary_part_text(made)

    def carrier(made, head):
        original = _row("user", "Original user turn. " + "detail " * 300, timestamp=200)
        original_id = add(original)
        copy = _row("user", head + "\n\n" + original["content"], timestamp=200)
        copy_id = add(copy)
        engine._store.add_message_relations([[(copy_id, "generated_unproven", None, None, None)]])
        copy.update(store_id=copy_id, session_id="S")
        assert known_head_copy_parts(engine._store.connection, engine._store.get(copy_id)) == (
            len(head), original_id, [made.node_id])
        return copy, original

    source = add(_row("user", "covered", timestamp=100))
    yield engine, node, carrier, source
    engine.shutdown()


def _never_worse(engine, view, copy, cap, targets):
    def counts(rows):
        assembled = engine._assemble_context(None, deepcopy(rows), assembly_cap_override=cap, persist=False)
        text = "\n".join(lcm_engine._model_text(row) for row in assembled)
        return [text.count(target) for target in targets]

    base, with_carrier = counts([row for row in view if row is not copy]), counts(view)
    assert all(kept >= before for before, kept in zip(base, with_carrier)), (base, with_carrier)
    return base, with_carrier


def test_cleanup_cannot_drop_the_head_the_plan_credited(rig):
    """Projection removes the carrier (H and U appear later); the gateway cleanup then drops the leading
    assistant H. The base prompt shows H twice."""
    engine, node, carrier, source = rig
    made, head = node("fact " * 100, source)
    copy, original = carrier(made, head)
    view = [copy, _row("assistant", head), original, _row("assistant", "Fresh reply.")]
    base, kept = _never_worse(engine, view, copy, tokens.count_messages_tokens(view), (head, original["content"]))
    assert base == [2, 1]


def test_leading_reply_the_base_summary_protects_survives(rig):
    engine, node, carrier, source = rig
    made, head = node("fact " * 100, source)
    copy, original = carrier(made, head)
    earlier = _row("assistant", "Earlier reply.")
    view = [earlier, copy, _row("user", "Fresh question?"), _row("assistant", "Fresh reply.")]
    base, kept = _never_worse(engine, view, copy, tokens.count_messages_tokens(view),
                              (head, earlier["content"], original["content"]))
    assert base == [1, 1, 0]


def test_a_quote_inside_a_condensed_carrier_head_is_not_the_base_head(rig):
    engine, node, carrier, source = rig
    made, head = node("fact " * 100, source)
    quoting, quoting_head = node("The transcript quoted this summary:\n" + head, source)
    parent, parent_head = node("Condensed separately.", quoting.node_id, 1)
    copy, original = carrier(quoting, quoting_head)
    view = [_row("user", "Older user."), _row("assistant", "Earlier reply."), copy, _row("user", "Fresh question?"),
            _row("assistant", "Fresh reply.")]
    cap = tokens.count_messages_tokens(view) + tokens.count_message_tokens(_row("user", parent_head))
    base, kept = _never_worse(engine, view, copy, cap, (head, parent_head, original["content"]))
    assert base == [1, 1, 0]


def test_display_text_does_not_keep_a_head_the_model_never_sees(rig):
    engine, node, carrier, source = rig
    made, head = node("fact " * 100, source)
    second, second_head = node("Second summary fact " * 12, source)
    copy, original = carrier(made, head)
    quoting = _row("user", "In the on-screen history:\n" + second_head, api_content="Fresh provider-visible request.")
    view = [_row("user", "Older user."), _row("assistant", "Earlier reply."), copy, _row("assistant", "Fresh reply."),
            quoting]
    base, kept = _never_worse(engine, view, copy, tokens.count_messages_tokens(view),
                              (head, second_head, original["content"]))
    assert base == [1, 1, 0]


def test_the_persisted_prompt_is_the_trial_that_won(rig):
    """The decision is made on no-write trials; the persisted assembly must emit what a no-write assembly of the
    same view emits, and that prompt keeps U here."""
    engine, node, carrier, source = rig
    made, head = node("fact " * 100, source)
    copy, original = carrier(made, head)
    view = [copy, _row("assistant", "Earlier reply."), _row("user", "Fresh question?"),
            _row("assistant", "Fresh reply.")]
    cap = tokens.count_messages_tokens(view) + 200
    trial = engine._assemble_context(None, deepcopy(view), assembly_cap_override=cap, persist=False)
    persisted = engine._assemble_context(None, deepcopy(view), assembly_cap_override=cap)
    assert [lcm_engine._model_text(row) for row in persisted] == [lcm_engine._model_text(row) for row in trial]
    assert "\n".join(lcm_engine._model_text(row) for row in persisted).count(original["content"]) == 1


def test_a_carrier_never_moves_a_tool_result_out_of_the_fresh_tail(rig, monkeypatch):
    """#3340 r4 review, I1: with the carrier in the view, a large tool result just outside the carrier view's fresh
    tail is inside the base view's. Where the cap holds it in full, it stays in full (and U is kept); where it
    does not, the carrier view's stub of it makes room for U."""
    engine, node, carrier, source = rig
    monkeypatch.setattr(engine._config, "fresh_tail_count", 2)
    monkeypatch.setattr(engine, "protect_last_n", 2)
    made, head = node("fact " * 100, source)
    copy, original = carrier(made, head)
    big = "toolout " * 9000
    call = {"id": "call1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}
    view = [_row("user", "Older question zz?"), _row("assistant", "", tool_calls=[call]),
            _row("tool", big, tool_call_id="call1"), copy, _row("assistant", "Earlier reply.")]
    for cap, full in ((100_000, True), (2_500, False)):
        rows = engine._assemble_context(None, deepcopy(view), assembly_cap_override=cap, persist=False)
        text = "\n".join(lcm_engine._model_text(row) for row in rows)
        tool = [row for row in rows if row.get("role") == "tool"]
        assert text.count(original["content"]) == 1, cap
        assert text.count("Older question zz?") == 1, cap
        assert len(tool) == 1 and (big in tool[0]["content"]) is full, cap
