"""The forced-recovery fallback fits its head before adding a tool group."""

import json

import pytest

from hermes_lcm.tokens import count_message_tokens, count_messages_tokens
from tests.test_issue_3072_recovery_floor import (
    _read_file,
    make_engine,  # noqa: F401
)


@pytest.mark.parametrize(
    ("cap", "with_system", "anchor_tokens", "keep_anchor", "keep_tools"),
    [
        pytest.param(100, True, 0, False, False, id="system-before-tools"),
        pytest.param(100, True, 20, True, False, id="system-and-anchor-before-tools"),
        pytest.param(100, True, 40, False, False, id="system-before-tools-when-anchor-does-not-fit"),
        pytest.param(120, True, 0, False, True, id="all-fit"),
        pytest.param(100, False, 0, False, True, id="no-system"),
    ],
)
def test_floor_reserves_head_before_optional_tool_group(
    make_engine,  # noqa: F811
    monkeypatch,
    cap,
    with_system,
    anchor_tokens,
    keep_anchor,
    keep_tools,
):
    engine = make_engine()
    system = {"role": "system", "content": "rule" * 46} if with_system else None
    newest = {"role": "user", "content": "task" * 16}
    anchor = {"role": "user", "content": "plan" * (anchor_tokens - 4)} if anchor_tokens else None
    tools = _read_file("latest", {}, "data" * 37)
    assert count_message_tokens(newest) == 20
    assert count_messages_tokens(tools) == 50
    if system is not None:
        assert count_message_tokens(system) == 50
    if anchor is not None:
        assert count_message_tokens(anchor) == anchor_tokens

    # Drop the latest turn in the candidate to reach the final rebuild.
    fallback_head = [system] if system is not None else []
    monkeypatch.setattr(engine, "_assemble_overflow_recovery_candidate", lambda *args: fallback_head)

    result = engine._assemble_overflow_recovery_context(
        system, [newest, *tools], cap, anchor, preserve_latest_user=True,
    )

    expected = fallback_head + ([anchor] if keep_anchor else []) + [newest] + (tools if keep_tools else [])
    assert engine._recovery_floor_shortfall is True
    assert count_messages_tokens(result) <= cap
    assert json.dumps(result).encode() == json.dumps(expected).encode()
