"""A forced recovery preserves the latest user occurrence and reports a shortfall."""

import sqlite3
import time

import pytest

from hermes_lcm.tokens import count_message_tokens, count_messages_tokens
from tests.test_issue_3072_recovery_floor import (
    _middle_of_tool_turn,
    _read_file,
    _restored_messages,
    _user_contents,
    make_engine,  # noqa: F401
)


def _assert_latest(result, newest, cap):
    note = (
        f"Your latest message ({count_message_tokens(newest)} tokens) is stored "
        f"but exceeds the recovery budget of {cap} tokens"
    )
    contents = _user_contents(result)
    assert newest["content"] in contents or any(note in content for content in contents), result
    calls = [
        call["id"] for row in result for call in row.get("tool_calls", ())
    ]
    assert calls == [row["tool_call_id"] for row in result if row["role"] == "tool"]


@pytest.mark.parametrize("cap", [40, 100, 300, 1000])
def test_long_user_survives_summary_only_floor(make_engine, monkeypatch, cap):  # noqa: F811
    engine = make_engine()
    newest = {"role": "user", "content": "NEWEST-USER-TURN long " + "word " * 1200}
    messages = [*_restored_messages()[:-1], newest]
    monkeypatch.setattr(engine, "_overflow_recovery_assembly_cap", lambda **kwargs: cap)

    result = engine.compress(messages, current_tokens=500_000)

    _assert_latest(result, newest, cap)
    assert engine.get_status()["overflow_recovery_failed"] is True


@pytest.mark.parametrize("carrier", [False, True], ids=["plain", "merged-carrier"])
def test_tool_loop_floor_keeps_newest_user(make_engine, monkeypatch, carrier):  # noqa: F811
    engine = make_engine()
    messages = _restored_messages()
    newest = messages[-1]
    messages.extend(_read_file("first", {}, "small first result"))
    cap = 600
    monkeypatch.setattr(engine, "_overflow_recovery_assembly_cap", lambda **kwargs: cap)
    first = engine.compress(messages, current_tokens=500_000)
    assert first[2]["content"] == newest["content"]
    if carrier:
        assert first[0]["content"].startswith("[Recent Summary")
        newest = {"role": "user", "content": first[0]["content"] + "\n\n" + newest["content"]}
    host = [newest, *first[3:]]
    for index in range(5):
        host.extend(_read_file(f"loop-{index}", {"i": index}, f"RESULT-{index} " + "data " * 300))
    host.append({"role": "assistant", "content": "Working on it."})
    cap = 2000 if carrier else 1970

    result = engine.compress(host, current_tokens=10_000_000, bypass_cooldown=True)

    _assert_latest(result, newest, cap)
    assert engine.get_status()["overflow_recovery_failed"] is True


def test_tiny_mid_tool_floor_drops_older_assistant(make_engine, monkeypatch):  # noqa: F811
    engine = make_engine()
    messages, newest = _middle_of_tool_turn(_restored_messages())
    monkeypatch.setattr(engine, "_overflow_recovery_assembly_cap", lambda **kwargs: 10)

    result = engine.compress(messages, current_tokens=500_000)

    assert result == [newest]
    assert engine.get_status()["overflow_recovery_failed"] is True


def _over_budget_turn():
    return [
        {"role": "user", "content": "NEWEST-USER-TURN long " + "word " * 1200},
        {"role": "assistant", "content": "Working on it."},
    ]


def _assert_fitting_shortfall(engine, result, newest, cap):
    _assert_latest(result, newest, cap)
    assert count_messages_tokens(result) <= cap
    assert engine.get_status()["overflow_recovery_failed"] is True


def test_finish_flags_a_fitting_floor(make_engine, monkeypatch):  # noqa: F811
    engine = make_engine()
    messages = [*_restored_messages()[:-1], *_over_budget_turn()]
    monkeypatch.setattr(engine, "_overflow_recovery_assembly_cap", lambda **kwargs: 100)

    result = engine.compress(messages, current_tokens=500_000)

    assert engine._last_compression_status == "compacted"
    _assert_fitting_shortfall(engine, result, messages[-2], 100)


def test_fail_open_flags_a_fitting_floor(make_engine):  # noqa: F811
    engine = make_engine()
    messages = _over_budget_turn()
    engine.ingest(messages)

    result = engine._fail_open_after_publication_failure(
        messages, sqlite3.OperationalError("database is locked"), compress_started=time.perf_counter(),
        threshold_full_sweep_active=False, recovery_assembly_cap=100, leaf_passes=0,
    )

    assert engine._last_compression_status == "error"
    _assert_fitting_shortfall(engine, result, messages[0], 100)


def test_forced_no_leaf_result_flags_a_fitting_floor(make_engine, monkeypatch):  # noqa: F811
    engine = make_engine(fresh_tail_count=4)
    messages = _over_budget_turn()
    monkeypatch.setattr(engine, "_overflow_recovery_assembly_cap", lambda **kwargs: 100)

    result = engine.compress(messages, current_tokens=500_000)

    assert engine._last_compression_status == "overflow_recovery"
    assert engine._dag.get_session_nodes("issue-3072") == []
    _assert_fitting_shortfall(engine, result, messages[0], 100)


@pytest.mark.parametrize("uid", [False, True], ids=["no-host-uid", "host-uid"])
def test_older_identical_user_does_not_satisfy_floor(make_engine, monkeypatch, uid):  # noqa: F811
    engine = make_engine()
    older = {"role": "user", "content": "continue"}
    newest = dict(older)
    if uid:
        older["message_uid"], newest["message_uid"] = "older", "newest"
    source = [older, {"role": "assistant", "content": "Still working."}, newest]
    monkeypatch.setattr(engine, "_assemble_context", lambda *args, **kwargs: [older])

    result = engine._assemble_committed_compaction_context(source, source, 100)

    assert any(row is newest for row in result)
    assert engine._recovery_floor_shortfall is True


def test_nonforced_stub_first_final_keeps_its_assembly(make_engine, monkeypatch):  # noqa: F811
    engine = make_engine()
    rows = [{"role": "user", "content": "Newest request"}]
    stub_view = [{"role": "assistant", "content": "Existing stub-first view"}]
    monkeypatch.setattr(engine, "_assemble_context", lambda *args, **kwargs: stub_view)

    result = engine._finalize_stub_first_exit(rows, rows, 1000, 1000, 0, 500, messages=rows)

    assert result is stub_view
    assert engine._last_compression_status == "sanitized"
    assert engine._recovery_floor_shortfall is False


@pytest.mark.parametrize("cap", [20, 100], ids=["user-only", "whole-pair"])
def test_floor_keeps_tool_pair_only_when_it_fits(make_engine, monkeypatch, cap):  # noqa: F811
    engine = make_engine()
    newest = {"role": "user", "content": "Newest request"}
    pair = _read_file("latest", {}, "enough data " * 10)
    trailing = {"role": "assistant", "content": "Working on it."}
    monkeypatch.setattr(engine, "_assemble_context", lambda *args, **kwargs: [trailing])
    source = [newest, *pair, trailing]

    result = engine._assemble_committed_compaction_context(source, source, cap)

    expected = [newest, *pair] if cap == 100 else [newest]
    assert result == expected
    assert count_messages_tokens(result) <= cap
    assert engine._recovery_floor_shortfall is True


def test_floor_prefers_fitting_user_to_note_when_anchor_does_not_fit(make_engine):  # noqa: F811
    engine = make_engine()
    system = {"role": "system", "content": "system instructions " * 13}
    older = {"role": "user", "content": "Earlier request"}
    newest = {"role": "user", "content": "Newest request " * 18}
    orphan = {"role": "tool", "tool_call_id": "unpaired", "content": "Detached tool output"}
    source = [system, older, newest, orphan]
    cap = 100
    assert count_message_tokens(newest) <= cap < count_messages_tokens([system, newest])

    result = engine._assemble_committed_compaction_context(source, source, cap)

    assert result == [newest]
    assert engine._recovery_floor_shortfall is True
