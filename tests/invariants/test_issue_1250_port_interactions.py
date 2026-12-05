"""Interaction cells for the #1250 forward port."""

import json
import sqlite3
import sys

import pytest

from hermes_lcm import host_uid_emit
from hermes_lcm.reconcile import _StoreCursorRun
from hermes_lcm.tokens import count_messages_tokens
from hermes_lcm.tools import lcm_expand, lcm_grep
from tests.invariants.test_issue_1250_publication_paths import (
    C, G, S, _backed_off_depth_target_writer, digests, rotate_and_bind, rows, turns,
)
from tests.invariants.test_issue_1250_publication_paths import pair  # noqa: F401
from tests.invariants.test_issue_1250_publication_reown import open_engine  # noqa: F401
from tests.invariants.test_issue_3299_empty_child_carry import (
    CHILD, _carry, _compress, _empty_child, _reachability, _state_db,
)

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


def test_empty_child_provisional_carry_reachability(pair, tmp_path, monkeypatch):  # noqa: F811
    with monkeypatch.context() as same_owner:
        # A complete UID prefix replays across a restart in the owning window.
        with _empty_child(tmp_path / "same-owner", same_owner, restart=True) as (child_engine, child_host):
            carried = _carry(child_engine, CHILD)
            child_engine.ingest(child_host)
            assert child_engine._last_ingest_reconciliation["reason"] == "replayed UID-bound prefix"
            assert _reachability(child_engine, CHILD, carried, child_host) == ([], [])

    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "on")
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", True)
    _state_db(tmp_path / "hermes", [(S, None, "compression"), (C, S, None)])
    build, _ = pair
    gateway = build(S)
    gateway._config.fresh_tail_count = 3
    host, _ = rotate_and_bind(gateway, store_child_turn=False)
    owner = build(C, S)
    key = f"compaction_commit_proof:{C}"
    proof = owner._store.read_metadata_json(key)
    assert proof["conversation_id"] == S
    assert proof["carry_ranges"] == [[S, 1, 4]]
    original_carry = _carry(owner, C)
    targets = {sid: original_carry[sid] for sid in (2, 3)}
    target_digests = digests(targets.values())

    def observe(stage, output):
        nodes = set()
        for message in output:
            content = message["content"]
            for header in owner._LCM_SUMMARY_PART_HEADER_RE.finditer(content):
                nodes.update(owner._verified_lcm_summary_prefix(content[header.start():])[1])
        expanded = [
            row for node_id in sorted(nodes)
            for row in json.loads(lcm_expand({"node_id": node_id}, engine=owner))["expanded"]
        ]
        carried = owner._load_compression_carry_ranges()
        eligible, _ = owner._store_complete_owned_rows(owner._store_complete_frontier(), None, carried)
        matches = json.loads(lcm_grep({
            "query": "early", "session_scope": "session", "session_id": S, "conversation_id": S,
        }, engine=owner))["results"]
        archive_ids = {row["store_id"] for row in matches}
        recovered = [
            json.loads(lcm_expand({"store_id": sid}, engine=owner))
            for sid in targets.keys() & archive_ids
        ]
        stored = digests(rows(owner, (S, C)))
        missing, duplicated = _reachability(owner, C, targets, output)
        observation = dict(
            stage=stage, context=[(row["role"], row["content"]) for row in output], nodes=sorted(nodes),
            carry=owner._store.read_metadata_json(key)["carry_ranges"], missing=missing, duplicated=duplicated,
            scan=sorted(row["store_id"] for row in eligible if row["store_id"] in targets),
            expanded=sorted(row["store_id"] for row in expanded if row["store_id"] in targets),
            archived=sorted(row["store_id"] for row in recovered if row["conversation_id"] == S),
            counts=[(*digest, stored[digest]) for digest in sorted(target_digests)],
        )
        print(json.dumps(observation, sort_keys=True))
        assert digests(recovered) == target_digests
        assert {row["conversation_id"] for row in recovered} == {S}
        assert {digest: stored[digest] for digest in target_digests} == target_digests
        return observation

    before = observe("before", owner._assemble_context(None, [], persist=False))
    incoming = [host[0], *turns("gateway", 1)]
    assert gateway._store.get_session_count(C) == 0
    assert gateway._rotation_predecessor_session_ids(C) == [S]
    assert gateway._provisional_rebind_proof([S])["carry_ranges"] == proof["carry_ranges"]
    assert gateway._load_compression_carry_ranges(with_anchor=False) == [(S, 1, 4)]
    assert gateway._host_uid_resolve(incoming, prefix_only=True) == {0: None}
    assert gateway._cursor_from_provisional_rebind(incoming, []) is None
    gateway.ingest(incoming)
    assert gateway._last_ingest_reconciliation["reason"] == "replayed UID-bound prefix"
    assert gateway._last_ingest_reconciliation["cursor"] == 1

    # Continue with the summary-only host prefix to measure durable recovery
    # without replaying the original raw tail from a warm window's copy.
    after = observe("after", owner._assemble_context(None, [], persist=False))
    after_proof = owner._store.read_metadata_json(key)
    owner_host = host[:1] + turns("owner-first", 1)
    owner.ingest(owner_host)
    first = observe("turn 1", owner._assemble_context(None, owner_host, persist=False))
    owner_host += turns("owner-second", 1)
    owner.ingest(owner_host)
    final = observe("turn 2 compressed", _compress(owner, owner_host))

    assert after_proof == proof
    assert before["scan"] == after["scan"] == first["scan"] == [2, 3]
    assert all(not result["missing"] and not result["duplicated"] for result in (before, after, first, final))
    assert final["expanded"] == [2, 3]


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
