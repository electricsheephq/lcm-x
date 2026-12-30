"""The unchanged public-handler truth table also specifies pure authorization."""

import pytest

from hermes_lcm.command_auth import CommandInvocation, Decision, authorize
from .test_command_authorization import CALLERS, COMMANDS, PROFILE_REFUSAL


@pytest.mark.parametrize("raw,is_read", COMMANDS)
@pytest.mark.parametrize("case", CALLERS, ids=lambda case: case.name)
def test_authorize_ownership_table(raw, is_read, case):
    invocation = CommandInvocation(
        command=tuple((raw or "").split()),
        bound_session_id=case.bound_session,
        bound_conversation_id=case.bound_conversation,
        resident_engine_present=case.resident,
        **case.kwargs,
    )
    if case.refusal == PROFILE_REFUSAL:
        expected = Decision.PROFILE_MISMATCH
    elif not is_read and not case.write_allowed:
        expected = Decision.OWNERSHIP_UNPROVEN
    elif case.disclose:
        expected = Decision.ALLOW_WITH_STORE
    else:
        expected = Decision.ALLOW
    assert authorize(invocation) is expected


@pytest.mark.parametrize("raw,is_read", COMMANDS)
def test_only_registered_cold_status_and_doctor_can_request_a_profile_read(raw, is_read):
    from dataclasses import replace

    invocation = CommandInvocation(
        command=tuple((raw or "").split()), session_engine_resolved=False, session_context_present=True,
        session_profile="session", engine_profile="launch", context_session_id="fresh-session",
    )
    assert authorize(invocation) is Decision.PROFILE_MISMATCH
    registered = replace(invocation, cold_profile_available=True)
    if is_read and (raw or "").strip().lower() in ("", "status", "doctor"):
        assert authorize(registered) is Decision.ALLOW_COLD_PROFILE_READ
    else:
        assert authorize(registered) is Decision.PROFILE_MISMATCH
    assert authorize(replace(registered, session_engine_resolved=True)) is Decision.PROFILE_MISMATCH
    assert authorize(replace(registered, session_context_present=False)) is Decision.PROFILE_MISMATCH
