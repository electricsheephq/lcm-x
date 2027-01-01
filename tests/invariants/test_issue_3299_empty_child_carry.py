"""#3299: UID replay in an empty compression child preserves parent carry."""

import json
import sqlite3
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy

import pytest

import hermes_lcm.engine as lcm_engine_module
from hermes_lcm import host_uid_emit
from hermes_lcm.engine import LCMEngine
from tests.test_compression_boundary import _config, _stub_summarizer, _turn

PARENT, CHILD, GRANDCHILD = "P519", "C519", "G519"


def _state_db(home, sessions):
    home.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(home / "state.db")
    try:
        with conn:
            conn.execute(
                "CREATE TABLE sessions (id TEXT PRIMARY KEY, parent_session_id TEXT, "
                "end_reason TEXT, source TEXT, model_config TEXT)"
            )
            conn.executemany("INSERT INTO sessions VALUES (?, ?, ?, NULL, NULL)", sessions)
    finally:
        conn.close()


def _start(tmp_path, session, tail):
    engine = LCMEngine(config=_config(tmp_path, fresh_tail_count=tail), hermes_home=str(tmp_path / "home"))
    engine.on_session_start(session, platform="acp", context_length=200_000)
    return engine


def _append(engine, host, messages):
    for message in messages:
        host.append({**message, "message_uid": f"u-{len(host):04d}-{engine._session_id}"})
        engine.ingest(host)


def _compress(engine, host):
    output = deepcopy(engine.compress(list(host), force=True))
    assert engine._last_compression_status == "compacted"
    return output


def _rotate(engine, host, session):
    output = _compress(engine, host)
    parent = engine._session_id
    engine.on_session_end(parent, list(host))
    engine.on_session_start(session, boundary_reason="compression", old_session_id=parent, platform="acp")
    assert engine._store.get_session_count(session) == 0
    return output


def _carry(engine, session):
    proof = engine._store.read_metadata_json(f"compaction_commit_proof:{session}")
    return {
        row["store_id"]: row
        for source, start, end in proof["carry_ranges"]
        for row in engine._store.get_range(source, start + 1, end)
    }


def _bytes(row):
    return row["role"], row["content"]


def _reachability(engine, session, expected, output=()):
    carry = _carry(engine, session)
    copies = engine._store.get_session_messages(session)
    copies_by_bytes = Counter(_bytes(row) for row in copies)
    shown = set()
    for message in output:
        content = message.get("content")
        if isinstance(content, str):
            for header in engine._LCM_SUMMARY_PART_HEADER_RE.finditer(content):
                for node_id in engine._verified_lcm_summary_prefix(content[header.start():])[1]:
                    shown.update(engine._dag.source_message_ids(node_id, limit=2**63 - 1))
    missing = []
    duplicated = []
    for store_id, row in expected.items():
        count = copies_by_bytes[_bytes(row)]
        if store_id not in carry and not count and store_id not in shown:
            missing.append(store_id)
        if count + (store_id in carry) > 1:
            duplicated.append(store_id)
    return missing, duplicated


@contextmanager
def _empty_child(tmp_path, monkeypatch, mode="on", restart=False, tool_group=False):
    if mode == "on":
        monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    else:
        monkeypatch.delenv("LCM_HOST_MESSAGE_UID", raising=False)
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", True)
    monkeypatch.setattr(lcm_engine_module, "summarize_with_escalation", _stub_summarizer())
    _state_db(tmp_path / "home", [
        (PARENT, None, "compression"), (CHILD, PARENT, "compression"), (GRANDCHILD, CHILD, None),
    ])
    engine = _start(tmp_path, PARENT, 16)
    try:
        host = []
        for i in range(16):
            user, reply = _turn(i)
            _append(engine, host, [user])
            if tool_group and i == 11:
                _append(engine, host, [
                    {"role": "assistant", "content": "Calling the fixture tool.", "tool_calls": [
                        {"id": "test-call", "type": "function", "function": {"name": "lookup", "arguments": "{}"}},
                    ]},
                    {"role": "tool", "content": "Original tool result", "tool_call_id": "test-call"},
                ])
            _append(engine, host, [reply])
        _append(engine, host, _turn(16)[:1])
        child = _rotate(engine, host, CHILD)
        engine._config.fresh_tail_count = 6
        if restart:
            engine.shutdown()
            engine = _start(tmp_path, CHILD, 6)
        yield engine, child
    finally:
        engine.shutdown()


def _edit(host, index, expected):
    edited = host[index]
    edited_id, = (store_id for store_id, row in expected.items() if _bytes(row) == _bytes(edited))
    del expected[edited_id]
    host[index] = {**edited, "content": edited["content"] + " (edited by host)"}


@pytest.mark.parametrize("mode", ["unset", "on"])
@pytest.mark.parametrize("restart", [True, False], ids=["restart", "live"])
def test_parent_carry(tmp_path, monkeypatch, mode, restart):
    with _empty_child(tmp_path, monkeypatch, mode, restart) as (engine, child):
        expected = _carry(engine, CHILD)
        assert list(expected) == list(range(18, 34))
        _edit(child, 5, expected)
        _append(engine, child, [{"role": "assistant", "content": "reply to T16"}])
        first = _reachability(engine, CHILD, expected)
        for i in range(17, 23):
            _append(engine, child, _turn(i))
        output = _compress(engine, child)
        final = _reachability(engine, CHILD, expected, output)
        assert first == final == ([], []), (
            f"missing/duplicated IDs after ingest: {first}; after compression: {final}"
        )


@pytest.mark.parametrize("edit", ["none", "first", "last", "tool-result"])
def test_child_carry_at_host_edit(tmp_path, monkeypatch, edit):
    with _empty_child(tmp_path, monkeypatch, restart=edit == "none", tool_group=edit == "tool-result") as (engine, child):
        expected = _carry(engine, CHILD)
        if edit == "none":
            cursor = len(child)
            engine.ingest(child)
            assert engine._store.get_session_count(CHILD) == 0
            assert engine._last_ingest_reconciliation["cursor"] == cursor
            assert engine._last_ingest_reconciliation["reason"] == "replayed UID-bound prefix"
        elif edit == "tool-result":
            result_index = next(i for i, row in enumerate(child) if row["role"] == "tool")
            cursor = result_index - 1
            assert child[cursor]["tool_calls"][0]["id"] == "test-call"
            assert {_bytes(row) for row in child[cursor:result_index + 1]} <= {
                _bytes(row) for row in expected.values()
            }
            _edit(child, result_index, expected)
        else:
            cursor = 1 if edit == "first" else len(child) - 1
            _edit(child, cursor, expected)
        prefix = {_bytes(message) for message in child[:cursor]}
        kept = {sid for sid, row in expected.items() if _bytes(row) in prefix}
        _append(engine, child, [{"role": "assistant", "content": "reply to T16"}])
        if edit != "none":
            assert engine._last_ingest_reconciliation["cursor"] == cursor
        assert set(_carry(engine, CHILD)) == kept
        assert _reachability(engine, CHILD, expected) == ([], [])
        if edit == "tool-result":
            stored = engine._store.get_session_messages(CHILD)
            call_index = next(i for i, row in enumerate(stored) if row.get("tool_calls"))
            call, result = stored[call_index:call_index + 2]
            assert engine._message_replay_identity(call, stored_row=True) == engine._message_replay_identity(child[cursor])
            assert result["tool_call_id"] == "test-call"
            assert result["content"] == child[result_index]["content"]
        for i in range(17, 23):
            _append(engine, child, _turn(i))
        assert _reachability(engine, CHILD, expected, _compress(engine, child)) == ([], [])


@pytest.mark.parametrize("edit_grandchild", [False, True], ids=["second-rotation", "two-ancestor-ranges"])
def test_carry_across_second_rotation(tmp_path, monkeypatch, edit_grandchild):
    with _empty_child(tmp_path, monkeypatch) as (engine, child):
        expected = {row["store_id"]: row for row in engine._store.get_session_messages(PARENT)}
        _edit(child, -3 if edit_grandchild else 5, expected)
        _append(engine, child, [{"role": "assistant", "content": "reply to T16"}, *_turn(17)])
        assert _reachability(engine, CHILD, expected, child) == ([], [])
        # Track the physical occurrence that represents each row in the child.
        by_content = {_bytes(row): row for row in expected.values()}
        by_content.update((_bytes(row), row) for row in engine._store.get_session_messages(CHILD))
        expected = {row["store_id"]: row for row in by_content.values()}
        if edit_grandchild:
            engine._config.fresh_tail_count = 9
        grandchild = _rotate(engine, child, GRANDCHILD)
        cursor = len(grandchild)
        if edit_grandchild:
            carried = _carry(engine, GRANDCHILD)
            assert len(engine._load_compression_carry_ranges(with_anchor=False)) == 2
            assert {row["session_id"] for row in carried.values()} == {PARENT, CHILD}
            _edit(grandchild, -1, expected)
            # The child copies after the first edit now bind too (#3304).
            # Only the newly edited last row needs copying on this rotation.
            cursor = len(grandchild) - 1
            prefix = {_bytes(message) for message in grandchild[:cursor]}
            kept = {sid for sid, row in carried.items() if _bytes(row) in prefix}
        _append(engine, grandchild, _turn(18)[:1])
        copies = engine._store.get_session_messages(GRANDCHILD)
        assert [_bytes(row) for row in copies] == [_bytes(message) for message in grandchild[cursor:]]
        assert _reachability(engine, GRANDCHILD, expected, grandchild) == ([], [])
        if edit_grandchild:
            assert engine._last_ingest_reconciliation["cursor"] == cursor
            remaining = _carry(engine, GRANDCHILD)
            assert remaining.keys() == kept
            assert {row["session_id"] for row in remaining.values()} == {PARENT, CHILD}


def _break_proof_match(engine, session):
    """The proof stops matching the host list (every effective digest replaced), so the bind takes R2."""
    key = f"compaction_commit_proof:{session}"
    payload = engine._store.read_metadata_json(key)
    for name in [name for name in payload if name.startswith("effective_sha256")]:
        payload[name] = ["0" * 64 for _ in payload[name]]
    with engine._store.atomic(immediate=True):
        engine._store.write_metadata_json([key], json.dumps(payload, sort_keys=True))


def test_uid_prefix_covering_the_whole_carry_keeps_it(tmp_path, monkeypatch):
    # Review of #3301 (Nit 1): every carried row resolves by uid but the proof does not match, so R2 runs and its
    # kept ranges equal the stored carry. Base R2 cleared the carry here and the child lost all 16 parent rows.
    with _empty_child(tmp_path, monkeypatch, restart=True) as (engine, child):
        expected = _carry(engine, CHILD)
        _break_proof_match(engine, CHILD)
        _append(engine, child, [{"role": "assistant", "content": "reply to T16"}])
        assert _reachability(engine, CHILD, expected) == ([], [])
        for i in range(17, 20):
            _append(engine, child, _turn(i))
        assert _reachability(engine, CHILD, expected, _compress(engine, child)) == ([], [])
