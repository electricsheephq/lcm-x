"""Hidden-only backlog diagnostics on synthetic stores."""

import json
import logging
from pathlib import Path
import sqlite3

import pytest

from hermes_lcm import command
from hermes_lcm.aux_session import _DELEGATE_SOURCE
from hermes_lcm.dag import SummaryNode
from hermes_lcm.db_bootstrap import refresh_legacy_conversation_ids
from tests.test_command_status import status_engine
from tests.test_issue_581_582_store_complete_survival import _state_db
from tests.test_issue_904_hidden_only_no_growth import (
    _compress, _doctor_progress, _hidden_passes, _hidden_view, _history, _status,
)
from tests.test_issue_904_hidden_only_no_growth import engine as engine


_EXPLANATION = (
    "compaction works through these stored messages first; the chat gets shorter only after them. "
    "/new starts a fresh chat, and this one stays searchable"
)


def _append_rows(instance, rows):
    return [instance._store.append(session, row, conversation_id=conversation, source=source)
            for session, conversation, row, source in rows]


def _rows_left(instance):
    return _status(instance)["hidden_only_last_pass"]["hidden_rows_left"]


def test_count_falls_each_pass_and_excludes_foreign_and_system_rows(engine, caplog):
    instance, _ = engine
    session, chat = instance._session_id, instance._conversation_id
    history = _history()
    owned = []
    for i, row in enumerate(history):
        stored, = _append_rows(instance, [(session, chat, row, "")])
        owned.append(stored)
        if i % 2 == 0:
            _append_rows(instance, [
                (session, "other-chat", {"role": "user", "content": f"other chat {i}"}, ""),
                ("other-session", "other-chat", {"role": "assistant", "content": f"other session {i}"}, ""),
                ("uncarried-session", chat, {"role": "assistant", "content": f"uncarried session {i}"}, ""),
                (session, chat, {"role": "system", "content": f"system {i}"}, ""),
            ])
    conn = instance._store.connection
    for store_id, legacy_chat in zip(owned[31:34], ["", None, "\t" + chat + "\u2003"]):
        conn.execute("UPDATE messages SET conversation_id = ? WHERE store_id = ?", (legacy_chat, store_id))
    conn.commit()
    refresh_legacy_conversation_ids(conn)
    statements = []
    conn.set_trace_callback(statements.append)
    host = history[-8:]
    first_visible = owned[-8]
    previous = len(owned) - len(host)
    try:
        with caplog.at_level(logging.INFO):
            for _ in range(3):
                _hidden_passes(instance, host, 1)
                frontier = instance._store_complete_frontier()
                expected = sum(frontier < row_id < first_visible for row_id in owned)
                assert 0 < expected < previous
                assert _rows_left(instance) == expected
                assert [line for line in caplog.messages if line.startswith(
                    "LCM hidden-only compaction kept host list unchanged: leaves=1 hidden_rows="
                )][-1].endswith(f" hidden_rows_left={expected}")
                previous = expected
    finally:
        conn.set_trace_callback(None)
    assert sum("SELECT COUNT(*)" in sql and "hidden_ranges" in sql for sql in statements) == 3


def test_count_includes_only_the_proven_carry_range(engine, tmp_path):
    instance, _ = engine
    parent, child, chat = "parent", "child", "continuing-chat"
    _state_db(tmp_path, [(parent, None, "compression"), (child, parent, None)])
    instance.on_session_start(child, platform="telegram", conversation_id=chat, context_length=128_000)
    history = _history()
    carried = _append_rows(instance, [(parent, chat, row, "") for row in history[:32]])
    _append_rows(instance, [(parent, chat, {"role": "user", "content": "outside carry"}, "")])
    current = _append_rows(instance, [(child, chat, row, "") for row in history[32:]])
    instance._store.write_metadata_json(
        [instance._identity_anchor_carry_key()], json.dumps([[parent, 0, carried[-1]]]),
    )
    assert instance._load_compression_carry_ranges() == [(parent, 0, carried[-1])]
    _hidden_passes(instance, history[-8:], 1)
    frontier = instance._store_complete_frontier()
    assert 0 < frontier < carried[-1]
    assert _rows_left(instance) == sum(frontier < row_id < current[-8] for row_id in carried + current)


def test_count_includes_eligible_provisional_rows(engine):
    instance, _ = engine
    session, chat = instance._session_id, instance._conversation_id
    history = _history()
    owned = _append_rows(instance, [(session, chat, row, "") for row in history[:32]])
    provisional = _append_rows(instance, [(session, session, row, "") for row in history[32:46]])
    _append_rows(instance, [
        (session, session, row, _DELEGATE_SOURCE) for row in history[46:48]
    ])
    visible = _append_rows(instance, [(session, chat, row, "") for row in history[-8:]])
    summarised = provisional[3:5]
    instance._dag.add_node(SummaryNode(
        session_id=session, summary="s", token_count=1, source_token_count=1, source_ids=summarised, source_type="messages",
    ))
    _hidden_passes(instance, history[-8:], 1)
    frontier = instance._store_complete_frontier()
    assert frontier < provisional[0]
    expected = set(owned + provisional) - set(summarised)
    assert _rows_left(instance) == sum(frontier < row_id < visible[0] for row_id in expected)


def test_count_finds_the_first_visible_message_by_its_id_when_ids_decide(engine, tmp_path, monkeypatch):
    """The first visible text also stands far back in the chat. The compaction tells the two apart by id; so does the count."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "on")
    instance, _ = engine
    _state_db(tmp_path, [(instance._session_id, None, None)])
    history = [{**row, "message_uid": f"uid-{number:03d}"} for number, row in enumerate(_history())]
    history[-8]["content"] = history[12]["content"]
    instance._ingest_messages(history)
    _hidden_passes(instance, history[-8:], 1)
    frontier = instance._store_complete_frontier()
    first_visible = len(history) - 8 + 1
    assert 0 < frontier < 13
    assert _rows_left(instance) == first_visible - 1 - frontier

    whole = type(instance)._get_store_id_map_for_messages

    def mapping_by_id_fails(self, *args, **options):
        if options.get("uid_first", True) and getattr(self._thread_context.foreground_budget, "hidden_only", False):
            raise RuntimeError("no map")
        return whole(self, *args, **options)

    monkeypatch.setattr(type(instance), "_get_store_id_map_for_messages", mapping_by_id_fails)
    _hidden_passes(instance, history[-8:], 2)
    assert _rows_left(instance) is None  # the text alone would name a row far back


def test_slash_status_is_byte_identical_at_zero_and_shows_estimate_at_one(engine, tmp_path, monkeypatch):
    stable = status_engine(tmp_path, "bound", monkeypatch)
    stable.get_status()["hidden_only_streak"] = 0
    expected = json.loads((Path(__file__).parent / "fixtures" / "command_status.json").read_text())["bound"]
    assert command.handle_lcm_command("status", stable).replace(str(tmp_path), "<tmp>") == expected

    instance, _ = engine
    _hidden_passes(instance, _hidden_view(instance), 1)
    lines = command.handle_lcm_command("status", instance).splitlines()
    after = lines.index("last_compression_noop_reason: (none)") + 1
    assert lines[after:after + 2] == [
        "hidden_only_streak: 1",
        f"hidden_rows_left: at most {_rows_left(instance):,} ({_EXPLANATION})",
    ]
    stable.get_status().update(hidden_only_streak=5, hidden_only_last_pass={"hidden_rows_left": 1477})
    assert f"hidden_rows_left: at most 1,477 ({_EXPLANATION})" in command.handle_lcm_command("status", stable)


@pytest.mark.usefixtures("no_native_compaction_setting")
def test_slash_doctor_observes_at_three_and_tool_gives_advice(engine):
    instance, _ = engine
    host = _hidden_view(instance)
    _hidden_passes(instance, host, 2)
    before = command.handle_lcm_command("doctor", instance)
    assert "hidden_rows_left:" not in before
    assert "status: ok" in before
    _hidden_passes(instance, host, 1)
    after = command.handle_lcm_command("doctor", instance)
    assert "status: ok" in after
    assert f"- hidden_only_streak: 3; hidden_rows_left: at most {_rows_left(instance):,} ({_EXPLANATION})" in after
    check, guidance = _doctor_progress(instance)
    assert check["detail"]["hidden_only_last_pass"] == _status(instance)["hidden_only_last_pass"]
    item = next(item for item in guidance if item["check"] == "compaction_progress")
    assert f"at most {_rows_left(instance):,}" in item["rationale"]
    for phrase in ("/new", "lcm_recall", "lcm_grep", "session_scope=all"):
        assert phrase in item["operator_action"]


def test_failed_count_keeps_output_frontier_and_hold(engine, caplog, monkeypatch):
    instance, _ = engine
    # The first chat's answers set the pace, so only the second one could ask for a larger summary.
    monkeypatch.setattr(instance, "_larger_hidden_leaf_tokens", lambda budget: 0)

    def run_pass(session, chat, fail):
        instance.on_session_start(session, conversation_id=chat, context_length=128_000)
        host = _hidden_view(instance)
        first_id = instance._store.get_session_messages(session)[0]["store_id"]
        connection = instance._store.connection

        class LockedCount:
            def __getattr__(self, name):
                return getattr(connection, name)

            def execute(self, sql, args=()):
                if "SELECT COUNT(*)" in sql and "hidden_ranges" in sql:
                    raise sqlite3.OperationalError("database is locked")
                return connection.execute(sql, args)

        with monkeypatch.context() as patch:
            if fail:
                patch.setattr(instance._store, "_conn", LockedCount())
            with caplog.at_level(logging.DEBUG):
                assert _compress(instance, host) is host
        frontier = instance._store_complete_frontier()
        assert instance._no_progress_hold[1] == "hidden_only"
        assert instance._last_compression_status == "compacted"
        return host, frontier - first_id

    control = run_pass("control", "control-chat", False)
    failed = run_pass("locked", "locked-chat", True)
    assert failed == control
    assert _rows_left(instance) is None
    assert "LCM hidden rows left count failed" in caplog.text
    assert " hidden_rows_left=unknown" in caplog.text
    assert f"hidden_rows_left: unknown ({_EXPLANATION})" in command.handle_lcm_command("status", instance)


def test_no_mapped_visible_row_reports_unknown(engine, monkeypatch):
    instance, _ = engine
    host = _hidden_view(instance)
    # Keep the host text unrecognisable to the mapper for this pass.
    monkeypatch.setattr(instance, "_get_store_id_map_for_messages", lambda *args, **kwargs: {})
    _hidden_passes(instance, host, 1)
    assert _rows_left(instance) is None


def test_visible_compaction_clears_both_slash_status_lines(engine):
    instance, _ = engine
    _hidden_passes(instance, _hidden_view(instance), 1)
    before = command.handle_lcm_command("status", instance)
    frontier = instance._store_complete_frontier()
    rows = instance._store.get_range(instance._session_id, start_id=frontier + 1)
    remaining = [{"role": row["role"], "content": row["content"]} for row in rows]
    assert len(_compress(instance, remaining)) < len(remaining)
    after = command.handle_lcm_command("status", instance)
    for label in ("hidden_only_streak:", "hidden_rows_left:"):
        assert label in before
        assert label not in after
