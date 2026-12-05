"""Interaction cells for the #1250 forward port."""

import json
import sqlite3
import sys

import pytest

from hermes_lcm.reconcile import _StoreCursorRun
from hermes_lcm.tokens import count_messages_tokens
from tests.invariants.test_issue_1250_publication_paths import (
    C, G, S, _backed_off_depth_target_writer, digests, rotate_and_bind, rows,
)
from tests.invariants.test_issue_1250_publication_paths import pair  # noqa: F401
from tests.invariants.test_issue_1250_publication_reown import open_engine  # noqa: F401

pytestmark = pytest.mark.issue(1250)


def test_empty_child_with_provisional_replay_skips_carry_reconciliation(pair, monkeypatch):  # noqa: F811
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "on")
    build, _ = pair
    engine = build(S)
    host, expected = rotate_and_bind(engine, store_child_turn=False)
    assert engine._store.get_session_count(C) == 0

    def unexpected_fallback(*args, **kwargs):
        pytest.fail("the empty-child fallback ran before the provisional replay proof")

    monkeypatch.setattr(engine, "_reconcile_empty_store_session", unexpected_fallback)
    engine.ingest(host)
    assert digests(rows(engine, (S, C))) == digests(expected)


def test_empty_child_keeps_receipted_foreign_uid_rows_inside_stale_ranges(pair, monkeypatch):  # noqa: F811
    build, _ = pair
    engine = build(C, G)
    stale = [(S, 0, 3)]
    captured = []
    monkeypatch.setattr(engine, "_load_compression_carry_ranges", lambda **kwargs: stale)
    monkeypatch.setattr(engine, "_rewrite_own_carry_ranges", lambda kept, *_: captured.append(kept))
    run = _StoreCursorRun(messages=[{"role": "user", "content": "Unmatched."}], session_count=0,
                          allow_session_end_replay_proof=False)
    uid_prefix = [
        {"session_id": S, "store_id": 1, "conversation_id": S},
        {"session_id": S, "store_id": 4, "conversation_id": S},
        {"session_id": C, "store_id": 5, "conversation_id": S},
    ]

    assert engine._reconcile_empty_store_session(run, uid_prefix=uid_prefix) == 0
    assert captured == [[(S, 0, 1)]]


def test_empty_child_cannot_rewrite_provisional_carry(pair, monkeypatch):  # noqa: F811
    build, _ = pair
    engine = build(C, G)
    key = f"compaction_commit_proof:{C}"
    proof = dict(version=3, hermes_home=str(engine._hermes_home), conversation_id=S,
                 carry_ranges=[[S, 0, 3]])
    with engine._store.atomic(immediate=True):
        engine._store.write_metadata_json([key], json.dumps(proof))
    monkeypatch.setattr(engine, "_rotation_predecessor_session_ids", lambda _session: (S,))
    monkeypatch.setattr(engine, "_provisional_rebind_proof", lambda _owners: proof)
    assert engine._load_compression_carry_ranges(with_anchor=False) == [(S, 0, 3)]
    run = _StoreCursorRun(messages=[{"role": "user", "content": "Unmatched."}], session_count=0,
                          allow_session_end_replay_proof=False)
    uid_prefix = [{"session_id": S, "store_id": 1, "conversation_id": S}]

    assert engine._reconcile_empty_store_session(run, uid_prefix=uid_prefix) == 0
    assert engine._store.read_metadata_json(key) == proof


def test_uid_leaf_lock_returns_finalized_stub_exit(open_engine, monkeypatch):  # noqa: F811
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "on")
    writer, host, finalized = _backed_off_depth_target_writer(open_engine)
    frontier = writer._summary_frontier_tokens
    locked = []
    failed_open_with_exit = []
    fail_open = writer._fail_open_after_publication_failure

    def lock_leaf(*args, **kwargs):
        locked.append(None)
        raise sqlite3.OperationalError("database is locked")

    def failing_frontier():
        if sys._getframe(1).f_code.co_name == "_use_stub_first_fallback":
            assert finalized and finalized[-1] is not None
            raise sqlite3.OperationalError("database is locked")
        return frontier()

    def record_fail_open(*args, **kwargs):
        failed_open_with_exit.append(writer._stub_first_exit_now)
        return fail_open(*args, **kwargs)

    # Reach the leaf publication lock instead of taking the earlier two-window back-off.
    monkeypatch.setattr(writer, "_other_window_publication_backoff", lambda _view: None)
    monkeypatch.setattr(writer, "_publish_leaf_node", lock_leaf)
    monkeypatch.setattr(writer, "_summary_frontier_tokens", failing_frontier)
    monkeypatch.setattr(writer, "_fail_open_after_publication_failure", record_fail_open)

    before = set(writer._load_compacted_active_replay_snapshot_digests())
    out = writer.compress(host, current_tokens=count_messages_tokens(host))
    assert locked and finalized and finalized[-1] is not None
    assert not failed_open_with_exit
    assert out == finalized[-1]
    assert writer._stub_first_exit_now is not None
    assert writer._last_threshold_full_sweep["stop_reason"] == "stub_first_exit"
    digest = writer._compacted_active_replay_snapshot_digest(out)
    assert digest and digest in set(writer._load_compacted_active_replay_snapshot_digests()) - before
