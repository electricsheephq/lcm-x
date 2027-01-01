"""#4073: a version copy in a continuation session must not block the parent's stuck-window witness."""

import sqlite3

import pytest

from hermes_lcm import stuck_window
from tests.invariants.test_issue_3211_stuck_window_reset import (
    RESET,
    _arm,
    _metadata,
    _pass,
    _warnings,
    enable_escape as enable_escape,
    lines as lines,
    stalled as stalled,
    summaries as summaries,
)
from tests.invariants.test_issue_3299_empty_child_carry import (
    CHILD,
    PARENT,
    _append,
    _carry,
    _edit,
    _empty_child,
)


def _insert_copy_binding(engine, *, session_id: str, uid: str, lineage: str, kind: str = "version",
                         proof_kind: str = "version_new", content: str = "child copy") -> int:
    conn = engine._store.connection
    cur = conn.execute(
        "INSERT INTO messages (session_id, conversation_id, role, content, token_estimate, timestamp, observed_at) "
        "VALUES (?, 'conv', 'user', ?, 5, 1000.0, 1000.0)",
        (session_id, content),
    )
    copy_sid = int(cur.lastrowid)
    conn.execute(
        "INSERT INTO host_uid_bindings (store_id, uid, lineage_key, kind, binding_version, proof_kind, created_at) "
        "VALUES (?, ?, ?, ?, 1, ?, 1000.0)",
        (copy_sid, uid, lineage, kind, proof_kind),
    )
    conn.commit()
    return copy_sid


@pytest.mark.parametrize("mode", ["default", "on"])
def test_parent_stuck_window_recovers_with_version_copy_in_child_session(stalled, lines, monkeypatch, mode):
    if mode == "on":
        monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "on")
    engine, view = stalled
    frontier = engine._store_complete_frontier()
    _arm(engine)
    row = view[2]
    uid = row["message_uid"]
    lineage, error = engine._host_uid_lineage_key()
    assert error is None and lineage is not None
    # Continuation session S2 stored its own version copy of row's UID in the same lineage.
    _insert_copy_binding(engine, session_id="S2", uid=uid, lineage=lineage)

    # First pass applies the reset and advances the frontier; second pass adopts it.
    out, step = _pass(engine, view, lines)
    assert step["frontier"] > frontier
    assert len(_warnings(lines)) == 1
    assert _metadata(engine, RESET)["state"] == "applied_pending_adoption"
    assert row["content"] not in out[2]["content"]

    _pass(engine, out, lines)
    assert _metadata(engine, RESET)["state"] == "done"


def test_witness_scope_blocks_child_ancestor_same_session_orphan_engine_and_extra_binding(stalled, monkeypatch):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "on")
    engine, view = stalled
    uid = view[2]["message_uid"]
    lineage, error = engine._host_uid_lineage_key()
    assert error is None and lineage is not None
    conn = engine._store.connection
    canon_sid = int(conn.execute(
        "SELECT store_id FROM host_uid_bindings WHERE lineage_key = ? AND uid = ? AND kind = 'canonical'",
        (lineage, uid),
    ).fetchone()[0])

    # Copy in another session S2: allowed for S, blocked for S2 (carrying S), blocked for unrelated S3,
    # blocked for empty scope, and blocked for lineage-wide default (sessions=None).
    child_copy = _insert_copy_binding(engine, session_id="S2", uid=uid, lineage=lineage)
    assert engine._store.stuck_window_uid_witnesses(lineage, [uid], sessions=["S"]) == {uid: canon_sid}
    assert engine._store.stuck_window_uid_witnesses(lineage, [uid], sessions=["S2", "S"]) == {}
    assert engine._store.stuck_window_uid_witnesses(lineage, [uid], sessions=["S3"]) == {}
    assert engine._store.stuck_window_uid_witnesses(lineage, [uid], sessions=[]) == {}
    assert engine._store.stuck_window_uid_witnesses(lineage, [uid]) == {}
    # Duplicate UIDs in a list input still resolve to the canonical row.
    assert engine._store.stuck_window_uid_witnesses(lineage, [uid, uid], sessions=["S"]) == {uid: canon_sid}
    conn.execute("DELETE FROM host_uid_bindings WHERE store_id = ?", (child_copy,))
    conn.execute("DELETE FROM messages WHERE store_id = ?", (child_copy,))

    # Ancestor copy in S0 stays in scope and must decline for S.
    anc_sid = _insert_copy_binding(engine, session_id="S0", uid=uid, lineage=lineage)
    assert engine._store.stuck_window_uid_witnesses(lineage, [uid], sessions=["S", "S0"]) == {}
    conn.execute("DELETE FROM host_uid_bindings WHERE store_id = ?", (anc_sid,))
    conn.execute("DELETE FROM messages WHERE store_id = ?", (anc_sid,))

    # Same-session duplicate copy must still decline for S.
    same_sid = _insert_copy_binding(engine, session_id="S", uid=uid, lineage=lineage)
    assert engine._store.stuck_window_uid_witnesses(lineage, [uid], sessions=["S"]) == {}
    conn.execute("DELETE FROM host_uid_bindings WHERE store_id = ?", (same_sid,))
    conn.execute("DELETE FROM messages WHERE store_id = ?", (same_sid,))

    # Orphan version binding (missing message row) and engine binding (store_id=0) must fail closed.
    for missing_sid, kind, proof in ((999999, "version", "version_new"), (0, "engine", "engine_minted")):
        conn.execute(
            "INSERT INTO host_uid_bindings (store_id, uid, lineage_key, kind, binding_version, proof_kind, created_at) "
            "VALUES (?, ?, ?, ?, 1, ?, 1000.0)",
            (missing_sid, uid, lineage, kind, proof),
        )
        conn.commit()
        assert engine._store.stuck_window_uid_witnesses(lineage, [uid], sessions=["S"]) == {}
        conn.execute("DELETE FROM host_uid_bindings WHERE store_id = ? AND uid = ?", (missing_sid, uid))

    # Extra binding on the canonical store_id itself must still decline.
    conn.execute(
        "INSERT INTO host_uid_bindings (store_id, uid, lineage_key, kind, binding_version, proof_kind, created_at) "
        "VALUES (?, 'alias-uid', ?, 'alias_candidate', 1, 'alias', 1000.0)",
        (canon_sid, lineage),
    )
    conn.commit()
    assert engine._store.stuck_window_uid_witnesses(lineage, [uid], sessions=["S"]) == {}


def test_real_continuation_session_scopes_witness_and_fails_closed_when_root_missing(tmp_path, monkeypatch):
    with _empty_child(tmp_path, monkeypatch, mode="on", restart=True) as (engine, child):
        expected = _carry(engine, CHILD)
        uid = child[5]["message_uid"]
        _edit(child, 5, expected)
        _append(engine, child, [{"role": "assistant", "content": "reply to T16"}])

        lineage, error = engine._host_uid_lineage_key()
        assert error is None and lineage is not None and lineage.endswith(f":{PARENT}")
        rows = engine._store.connection.execute(
            "SELECT b.store_id, b.kind, b.proof_kind, m.session_id "
            "FROM host_uid_bindings b JOIN messages m ON m.store_id = b.store_id "
            "WHERE b.lineage_key = ? AND b.uid = ? ORDER BY b.store_id",
            (lineage, uid),
        ).fetchall()
        assert [(r[1], r[2], r[3]) for r in rows] == [
            ("canonical", "stored_new", PARENT),
            ("version", "version_new", CHILD),
        ]
        canon_sid = int(rows[0][0])

        # Continuation child carrying PARENT sees both bindings and cannot accept PARENT's row.
        child_sessions = stuck_window._sessions(engine, CHILD)
        assert PARENT in child_sessions and CHILD in child_sessions
        assert engine._store.stuck_window_uid_witnesses(lineage, [uid], sessions=child_sessions) == {}

        # If ancestor/carry resolution drops PARENT while lineage cache still names PARENT, fail closed
        # (in a 3-session chain S2->S1->S0 where carry holds only S1, _identity_anchor_chain failing alone drops S0).
        with monkeypatch.context() as patch:
            patch.setattr(engine, "_identity_anchor_chain", lambda _session=None, *, strict=False: [])
            patch.setattr(engine, "_load_compression_carry_ranges", lambda _session=None: [])
            assert stuck_window._lineage_covered(lineage, stuck_window._sessions(engine, CHILD)) is False
            assert stuck_window._prove(
                engine, child, child, engine._store_complete_frontier(), 0, 0, 1, None, [], "",
                carrier_has_note=False,
            ) == ({}, 0, "read_failed")
            reset = stuck_window.ResetPass(
                engine=engine, session=CHILD, conversation=engine._conversation_id, store=engine._store,
                view=child, host=child, record={"digests": [], "originals": []},
            )
            with pytest.raises(ValueError, match="lineage"):
                reset._copies_absent()

        # Even if carry still contains root PARENT, an unreadable ancestry chain must fail closed
        # (otherwise a missing middle ancestor S1 in S2->S1->S0 would be dropped from scope).
        with monkeypatch.context() as patch:
            engine.__dict__.pop("_identity_anchor_chain_cache", None)
            def unreadable_chain(_session=None, *, strict=False):
                if strict:
                    raise sqlite3.OperationalError("database is locked")
                return []

            patch.setattr(engine, "_identity_anchor_chain", unreadable_chain)
            assert PARENT in stuck_window._sessions(engine, CHILD)
            assert stuck_window._prove(
                engine, child, child, engine._store_complete_frontier(), 0, 0, 1, None, [], "",
                carrier_has_note=False,
            ) == ({}, 0, "read_failed")
            reset = stuck_window.ResetPass(
                engine=engine, session=CHILD, conversation=engine._conversation_id, store=engine._store,
                view=child, host=child, record={"digests": [], "originals": []},
            )
            with pytest.raises(ValueError, match="lineage"):
                reset._copies_absent()

        # Returning to PARENT keeps PARENT's canonical row as its witness.
        engine.on_session_start(PARENT, platform="acp", context_length=200_000)
        parent_sessions = stuck_window._sessions(engine, PARENT)
        assert CHILD not in parent_sessions
        assert engine._store.stuck_window_uid_witnesses(lineage, [uid], sessions=parent_sessions) == {uid: canon_sid}


def test_copies_absent_uses_session_scope(stalled, monkeypatch):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "on")
    engine, view = stalled
    lineage, error = engine._host_uid_lineage_key()
    assert error is None and lineage is not None
    sample = {**view[2], "message_uid": "fresh-same-digest-uid"}
    sample_digest = stuck_window._digest(engine, sample)
    # Canonical fresh row in S, version copy in S2 -> still counts as S's own witness.
    fresh_sid = _insert_copy_binding(
        engine, session_id="S", uid=sample["message_uid"], lineage=lineage,
        kind="canonical", proof_kind="stored_new", content=sample["content"],
    )
    child_copy_sid = _insert_copy_binding(
        engine, session_id="S2", uid=sample["message_uid"], lineage=lineage, content=sample["content"],
    )
    reset = stuck_window.ResetPass(
        engine=engine, session="S", conversation="conv", store=engine._store,
        view=[sample], host=[sample], record={"digests": [sample_digest], "originals": [3]},
    )
    assert reset._copies_absent() is True

    # Same-session duplicate copy in S -> must decline (False).
    dup_sid = _insert_copy_binding(
        engine, session_id="S", uid=sample["message_uid"], lineage=lineage, content=sample["content"],
    )
    assert reset._copies_absent() is False
    engine._store.connection.execute("DELETE FROM host_uid_bindings WHERE store_id = ?", (dup_sid,))
    engine._store.connection.execute("DELETE FROM messages WHERE store_id = ?", (dup_sid,))
    engine._store.connection.commit()

    # If the canonical row belongs to S2 (not S), S must not treat S2's row as its witness.
    engine._store.connection.execute("UPDATE messages SET session_id = 'S2' WHERE store_id = ?", (fresh_sid,))
    engine._store.connection.execute("DELETE FROM host_uid_bindings WHERE store_id = ?", (child_copy_sid,))
    engine._store.connection.commit()
    assert reset._copies_absent() is False


def test_stale_unversioned_refusal_digest_reruns_proof(stalled, monkeypatch):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "on")
    engine, view = stalled
    row = view[2]
    uid = row["message_uid"]
    lineage, error = engine._host_uid_lineage_key()
    assert error is None and lineage is not None
    _insert_copy_binding(engine, session_id="S2", uid=uid, lineage=lineage)

    reset = stuck_window.ResetPass.for_view(engine, view, view, ())
    full_map = engine._get_store_id_map_for_messages(view)
    leading = engine._leading_anchor_count(view)
    tail = engine._fresh_tail_start(view)
    frontier = engine._store_complete_frontier()
    carrier_nodes = []
    if leading < len(view) and isinstance(view[leading].get("content"), str):
        if engine._generated_context_carrier_remainder(view[leading]) is not None:
            _, carrier_nodes = engine._verified_lcm_summary_prefix(view[leading]["content"], loaded_nodes={})
    start = leading + bool(carrier_nodes)
    boundary = next((i for i in range(start, tail) if (sid := full_map.get(id(view[i]))) and sid > frontier), tail)
    boundary_id = full_map[id(view[boundary])] if boundary < tail else None
    old_stamp = engine._retained_escape_digest((
        leading, boundary_id, carrier_nodes,
        [[(r.get("message_uid"), repr(r.get("timestamp")), stuck_window._payload(r))
          for r in rows[leading:boundary + (boundary_id is not None)]] for rows in (view, view)],
    ))
    stale_candidate = {"refusal_digest": old_stamp, "stop_reason": "ambiguous_occurrence", "stop_position": 2}
    window, _, reason = reset._window(candidate=stale_candidate)
    assert reason is None and window.get("originals")
    assert window["refusal_digest"] != old_stamp


@pytest.mark.parametrize("state", ["damaged", "gone"])
def test_identity_anchor_chain_strict_raises_when_state_db_unreadable(tmp_path, monkeypatch, state):
    with _empty_child(tmp_path, monkeypatch, mode="on", restart=True) as (engine, _child):
        engine.__dict__.pop("_identity_anchor_chain_cache", None)
        state_db = tmp_path / "home" / "state.db"
        if state == "damaged":
            state_db.write_bytes(b"not a sqlite database")
        else:
            state_db.rename(tmp_path / "moved-state.db")
        assert engine._identity_anchor_chain(CHILD) == []
        with pytest.raises(sqlite3.Error):
            engine._identity_anchor_chain(CHILD, strict=True)
