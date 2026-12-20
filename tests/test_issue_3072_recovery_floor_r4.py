"""The forced-recovery fallback keeps the retained real-user anchor when it fits."""

import json

import pytest

import hermes_lcm.engine as engine_module
from hermes_lcm.tokens import count_messages_tokens
from tests.test_issue_3072_recovery_floor import (
    _read_file,
    make_engine,  # noqa: F401
)

SYSTEM = {"role": "system", "content": "You are helpful."}
REAL = "REAL-USER-TASK: migrate the billing tables to the new schema"


@pytest.mark.parametrize("cap", [60, 500, 5_000])
@pytest.mark.parametrize("kind", ["objective", "note", "placeholder", "summary"])
def test_floor_keeps_retained_user_with_generated_tail(make_engine, monkeypatch, kind, cap):  # noqa: F811
    engine = make_engine()
    anchor = {"role": "user", "content": REAL}
    generated = {
        "role": "user",
        "content": {
            "objective": f"{engine_module._PRESERVED_OBJECTIVE_CONTEXT_PREFIX}\n{REAL}",
            "note": engine_module._OVERFLOW_RECOVERY_OVERCAP_NOTE.format(tokens=900, cap=500),
            "placeholder": engine_module._OVERFLOW_RECOVERY_PLACEHOLDER,
            "summary": "[Recent Summary (d0, node 1)]\nEarlier work.\n[Expand for details: work]",
        }[kind],
    }
    if kind == "summary":
        generated["display_metadata"] = {"model_only": True}
    earlier = [{"role": "assistant", "content": "Starting."}, *_read_file("c1", {}, "step one ok")]
    latest_tools = _read_file("c2", {}, "step two ok")
    working = [SYSTEM, anchor, *earlier, generated, *latest_tools]
    engine._prepared_retained_user_anchor = (engine._session_id, 1, engine._replay_identity_sha256(anchor))
    assert engine._leading_anchor_count(working) == 2
    assemble = engine._assemble_context

    def drop_generated_in_first_assembly(*args, **kwargs):
        if not kwargs.get("stub_over_cap_tool_results") and kwargs.get("include_lcm_note", True):
            return [dict(row) for row in [SYSTEM, anchor, *earlier, *latest_tools]]
        return assemble(*args, **kwargs)

    monkeypatch.setattr(engine, "_assemble_context", drop_generated_in_first_assembly)

    result = engine._assemble_committed_compaction_context(working, working, cap)

    assert any(REAL in row["content"] for row in result)
    if kind != "objective":
        assert result[:2] == [SYSTEM, anchor]
    assert count_messages_tokens(result) <= cap
    assert engine._recovery_floor_shortfall is True


@pytest.mark.parametrize("fit", ["anchor", "system", "result", "no-anchor"])
def test_floor_head_fit_order(make_engine, monkeypatch, fit):  # noqa: F811
    engine = make_engine()
    anchor = {"role": "user", "content": REAL} if fit != "no-anchor" else None
    newest = {"role": "user", "content": "Continue with the next step."}
    expected = {
        "anchor": [SYSTEM, anchor, newest],
        "system": [SYSTEM, newest],
        "result": [newest],
        "no-anchor": [SYSTEM, newest],
    }[fit]
    cap = count_messages_tokens(expected)
    # Force the final rebuild without changing the sanitizer or token counter.
    monkeypatch.setattr(engine, "_assemble_overflow_recovery_candidate", lambda *args: [SYSTEM])

    result = engine._assemble_overflow_recovery_context(
        SYSTEM, [newest], cap, anchor, preserve_latest_user=True,
    )

    assert json.dumps(result).encode() == json.dumps(expected).encode()
    assert engine._recovery_floor_shortfall is True


@pytest.mark.parametrize("identity", ["object", "store_id", "message_uid", "distinct"])
def test_floor_keeps_each_user_occurrence_once(make_engine, monkeypatch, identity):  # noqa: F811
    engine = make_engine()
    anchor = {"role": "user", "content": REAL}
    if identity in {"store_id", "message_uid"}:
        anchor[identity] = 123 if identity == "store_id" else "anchor-uid"
    newest = anchor if identity == "object" else dict(anchor)
    monkeypatch.setattr(engine, "_assemble_overflow_recovery_candidate", lambda *args: [SYSTEM])

    result = engine._assemble_overflow_recovery_context(
        SYSTEM, [newest], 500, anchor, preserve_latest_user=True,
    )

    expected = [SYSTEM, anchor, newest] if identity == "distinct" else [SYSTEM, newest]
    assert result == expected
    assert engine._recovery_floor_shortfall is True
