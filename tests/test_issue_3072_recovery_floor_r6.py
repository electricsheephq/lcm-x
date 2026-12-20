"""Preserve regenerated same-turn objectives and fitting real-user anchors."""

import pytest

from hermes_lcm.dag import SummaryNode
from hermes_lcm.engine import _OVERFLOW_RECOVERY_OVERCAP_NOTE
from hermes_lcm.reconcile import _PRESERVED_OBJECTIVE_CONTEXT_PREFIX
from hermes_lcm.tokens import count_message_tokens, count_messages_tokens, count_tokens
from tests.test_issue_3072_recovery_floor import make_engine  # noqa: F401

_SEPARATOR = "\n\n---\n\n"


def _add_summary_part(engine, summary):
    node_id = engine._dag.add_node(SummaryNode(
        session_id=engine._session_id, depth=0, summary=summary, token_count=count_tokens(summary),
        source_token_count=1000, source_ids=[], source_type="messages", expand_hint="file reads",
    ))
    return engine._render_summary_part(engine._dag.get_node(node_id))


@pytest.mark.parametrize("caller", ["recovery-wrapper", "committed-assembly"])
@pytest.mark.parametrize("regeneration", ["changed", "dropped", "quoted-header"])
def test_same_turn_recovery_keeps_regenerated_request(
    make_engine, monkeypatch, regeneration, caller,  # noqa: F811
):
    engine = make_engine()
    request = "Keep investigating the earlier file reads."
    if regeneration == "quoted-header":
        request += _SEPARATOR + "[Recent Summary (d0, node 999)]\nQuoted text.\n[Expand for details: quote]"
    objective = f"{_PRESERVED_OBJECTIVE_CONTEXT_PREFIX}\n{request}"
    old_part = _add_summary_part(engine, "Earlier file reads. " * 120)
    carried = {"role": "user", "content": objective + _SEPARATOR + old_part,
               "display_metadata": {"model_only": True}}
    expected = objective
    if regeneration == "changed":
        expected += _SEPARATOR + _add_summary_part(engine, "Condensed file reads.")
    cap = 100
    assert count_message_tokens({"role": "user", "content": expected}) <= cap < count_message_tokens(carried)

    tail = [{"role": "assistant", "content": "Working on it."}]
    source = [carried, *tail]
    engine._pending_context_anchor_messages = source
    try:
        # Exercise the actual renderer before checking the two recovery callers.
        view = engine._assemble_context(None, tail, assembly_cap_override=cap, include_lcm_note=False)
    finally:
        engine._pending_context_anchor_messages = None
    assert view[0]["content"] == expected
    assert count_messages_tokens(view) <= cap
    monkeypatch.setattr(engine, "_assemble_context", lambda *args, **kwargs: view)

    if caller == "recovery-wrapper":
        recovered = engine._assemble_overflow_recovery_context(None, source, cap, preserve_latest_user=True)
    else:
        recovered = engine._assemble_committed_compaction_context(source, source, cap)
    result = engine._finalize_forced_overflow_result(source, recovered, cap)

    assert result is view
    assert engine._recovery_floor_shortfall is False
    assert engine.get_status()["overflow_recovery_failed"] is False
    if regeneration == "quoted-header":
        without_quote = {**view[0], "content": objective.split(_SEPARATOR, 1)[0]}
        assert not engine._assembled_keeps_newest_user([without_quote], carried, source)


@pytest.mark.parametrize("request_text", ["", "Continue the same work."], ids=["empty", "repeated"])
def test_same_turn_recovery_requires_nonempty_unambiguous_request(make_engine, request_text):  # noqa: F811
    engine = make_engine()
    old_part = _add_summary_part(engine, "Earlier file reads.")
    new_part = _add_summary_part(engine, "Condensed file reads.")
    objective = _PRESERVED_OBJECTIVE_CONTEXT_PREFIX + ("\n" + request_text if request_text else "")
    carried = {"role": "user", "content": objective + _SEPARATOR + old_part}
    regenerated = {"role": "user", "content": carried["content"] + _SEPARATOR + new_part}
    older = {"role": "user", "content": objective + _SEPARATOR + new_part}
    source = [older, carried] if request_text else [carried]
    assert not engine._assembled_keeps_newest_user([regenerated], carried, source)


@pytest.mark.parametrize("marker", ["model-only", "summary-header"])
@pytest.mark.parametrize("note_fits", [True, False], ids=["note-alone-fits", "note-alone-over-cap"])
def test_oversized_generated_summary_yields_to_retained_anchor(make_engine, marker, note_fits):  # noqa: F811
    engine = make_engine()
    system = {"role": "system", "content": "Follow the user's instructions."}
    anchor = {"role": "user", "content": "task" * (50 if note_fits else 3)}
    content = "Earlier file reads. " * 120
    if marker == "summary-header":
        content = _add_summary_part(engine, content)
    newest = {"role": "user", "content": content}
    if marker == "model-only":
        newest["display_metadata"] = {"model_only": True}
    head = [system, anchor]
    cap = count_messages_tokens(head)
    tokens = count_message_tokens(newest)
    note = {"role": "user", "content": _OVERFLOW_RECOVERY_OVERCAP_NOTE.format(tokens=tokens, cap=cap)}
    assert tokens > cap
    assert (count_message_tokens(note) <= cap) is note_fits
    assert count_messages_tokens([*head, note]) > cap

    result = engine._assemble_overflow_recovery_context(
        system, [newest], cap, anchor, preserve_latest_user=True,
    )

    assert result == head
    assert engine._recovery_floor_shortfall is True
