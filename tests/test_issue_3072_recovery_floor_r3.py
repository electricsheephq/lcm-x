"""Forced recovery reports whether the newest user turn survived assembly."""

import sqlite3
import time
from unittest.mock import Mock

import pytest

from hermes_lcm.tokens import count_message_tokens, count_messages_tokens
from tests.test_issue_3072_recovery_floor import (
    _user_contents,
    make_engine,  # noqa: F401
)


def test_same_turn_recovery_reports_whether_generated_objective_survives(make_engine, monkeypatch):  # noqa: F811
    # Exercise both sides of the same assembly decision. Dropping the objective
    # already reported a shortfall before the fix.
    for keeps_objective in (False, True):
        engine = make_engine()
        request = {"role": "user", "content": "Keep investigating the earlier file reads."}
        engine._pending_context_anchor_messages = [request]
        [objective] = engine._assemble_context(None, [], include_lcm_note=False)
        assert objective["role"] == "user"
        assert objective["content"] == engine._build_preserved_objective_summary_part(request)
        assert objective["display_metadata"]["model_only"] is True

        source = [objective, {"role": "assistant", "content": "Working on it."}]
        # A fresh assembly can recreate the objective instead of returning the
        # same Python object, so it must also be recognized by its carried text.
        view = [dict(objective)] if keeps_objective else source[1:]
        assemble = Mock(return_value=view)
        monkeypatch.setattr(engine, "_assemble_context", assemble)
        cap = 100

        recovered = engine._assemble_committed_compaction_context(source, source, cap)
        result = engine._finalize_forced_overflow_result(source, recovered, cap)

        assert objective["content"] in _user_contents(result)
        assert count_messages_tokens(result) <= cap
        expected_shortfall = not keeps_objective
        assert engine.get_status()["overflow_recovery_failed"] is expected_shortfall
        assert engine._recovery_floor_shortfall is expected_shortfall
        if keeps_objective:
            assert result is view
            assemble.assert_called_once()
        else:
            assert assemble.call_count == 2


@pytest.mark.parametrize("finalizer", ["no-leaf", "publication-failure"])
def test_candidate_overcap_note_reports_shortfall(make_engine, monkeypatch, finalizer):  # noqa: F811
    engine = make_engine(fresh_tail_count=4)
    older = {"role": "user", "content": "Earlier request"}
    newest = {"role": "user", "content": "Newest request " * 120}
    orphan = {"role": "tool", "tool_call_id": "unpaired", "content": "Detached tool output"}
    source = [older, newest, orphan]
    cap = 100
    assert count_message_tokens(older) <= cap < count_message_tokens(newest)
    candidate = engine._assemble_overflow_recovery_candidate
    candidates = []

    def capture_candidate(*args, **kwargs):
        result = candidate(*args, **kwargs)
        candidates.append(result)
        return result

    monkeypatch.setattr(engine, "_assemble_overflow_recovery_candidate", capture_candidate)
    if finalizer == "no-leaf":
        monkeypatch.setattr(engine, "_overflow_recovery_assembly_cap", lambda **kwargs: cap)
        result = engine.compress(source, current_tokens=500_000)
        assert engine._last_compression_status == "overflow_recovery"
        assert engine._dag.get_session_nodes("issue-3072") == []
    else:
        engine.ingest(source)
        result = engine._fail_open_after_publication_failure(
            source, sqlite3.OperationalError("database is locked"), compress_started=time.perf_counter(),
            threshold_full_sweep_active=False, recovery_assembly_cap=cap, leaf_passes=0,
        )
        assert engine._last_compression_status == "error"

    [original_candidate] = candidates
    assert result is original_candidate
    assert any(
        f"Your latest message ({count_message_tokens(newest)} tokens) is stored "
        f"but exceeds the recovery budget of {cap} tokens" in content
        for content in _user_contents(result)
    )
    assert newest["content"] not in _user_contents(result)
    assert count_messages_tokens(result) <= cap
    assert engine.get_status()["overflow_recovery_failed"] is True
