"""#2938 (T1-750 add6): the window-binding record never stalls a session start, and a stale record never adopts.

Every bind writes a `window_binding:` record. Under a write lock held by another connection, that write must not wait
the store's busy timeout: the session start returns at once and the write is skipped. A skipped write leaves the
window's previous record in place, so a record older than the window's latest bind is not evidence that the window is
gone: only the idle rule may take such a window over.
"""

import json
import os
import sqlite3
import subprocess
import sys
import time

import pytest

from hermes_lcm.lifecycle_state import FRONTIER_ADOPTION_GRACE_S, _process_host, window_binding_key
from tests.invariants.test_issue_2938_frontier_adoption import (
    G, S, _age, _bind_gateway, _pass, _record, _seed, _state, turns,
    open_engine, summary_calls,  # noqa: F401,F811 (pytest fixtures)
)

pytestmark = pytest.mark.issue(2938)


def _locked(engine):
    locker = sqlite3.connect(str(engine._store.db_path), isolation_level=None)
    locker.execute("BEGIN IMMEDIATE")
    return locker


@pytest.mark.parametrize("shape", ["same-engine", "new-engine"])
def test_session_start_under_a_held_write_lock_returns_at_once(open_engine, shape):  # noqa: F811
    engine = open_engine()
    _seed(engine, rows=4)
    before = _record(engine, S)
    if shape == "new-engine":
        engine = open_engine()
    locker = _locked(engine)
    try:
        started = time.monotonic()
        engine.on_session_start(S, platform="gui", context_length=200_000)
        elapsed = time.monotonic() - started
    finally:
        locker.rollback()
        locker.close()
    assert elapsed < 1.0, f"session start waited {elapsed:.1f} s on the held lock"
    _drain(engine)  # add8: the skipped write lands once the lock is released
    assert _record(engine, S)["engine"] == engine._window_token
    assert _record(engine, S)["bound_at"] >= before["bound_at"]
    engine.on_session_start(S, platform="gui", context_length=200_000)
    assert _record(engine, S)["engine"] == engine._window_token  # unlocked, the next bind writes it at once


def _dead_pid():
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    return child.pid


def _stale_dead_record(engine):
    """The session-id window's record names a process that is gone, but it predates that window's latest bind:
    a later bind (by a live process) skipped its record write."""
    state = _state(engine, S)
    record = dict(_record(engine, S), pid=_dead_pid(), host=_process_host(),
                  engine="an-engine-that-is-gone", bound_at=state.current_bound_at - 5)
    conn = engine._store.connection
    conn.execute("UPDATE metadata SET value = ? WHERE key = ?",
                 (json.dumps(record, sort_keys=True), window_binding_key(S)))
    conn.commit()


def test_stale_dead_pid_record_with_a_newer_rebind_does_not_adopt(open_engine):  # noqa: F811
    writer = open_engine()
    own, _ = _seed(writer)
    _stale_dead_record(writer)
    gateway = open_engine()
    _bind_gateway(gateway)
    _pass(gateway, own + turns("gw", 10, 50000), [])
    assert gateway.last_compression_status == "error"
    assert gateway.get_status()["last_compression_failure_reason"] == "session_owned_by_other_window"
    assert _state(gateway, S).current_session_id == S
    assert gateway._store.read_metadata_json(f"adopted_frontier:{G}") is None


def test_gone_window_whose_last_record_write_was_skipped_is_taken_over_by_the_idle_rule(open_engine):  # noqa: F811
    writer = open_engine()
    own, _ = _seed(writer)
    _stale_dead_record(writer)
    writer.shutdown()
    gateway = open_engine()
    _bind_gateway(gateway)
    _age(gateway, S, FRONTIER_ADOPTION_GRACE_S + 1)
    view = _pass(gateway, own + turns("gw", 10, 50000), [])
    assert view and gateway.last_compression_status == "compacted"
    assert _state(gateway, S).current_session_id is None
    assert gateway._store.read_metadata_json(f"adopted_frontier:{G}")["reason"] == "idle"
    assert os.getpid() != _record(gateway, S)["pid"]


# --- T1-750 add8: the deferred binding-record write ------------------------------------------------------------

WRITER_THREAD = "lcm-window-binding-write"


def _drain(engine, timeout=10.0):
    drain = getattr(engine, "_drain_window_binding_write", None)
    if drain is not None:
        assert drain(timeout), "the deferred binding-record write did not finish"


def _writer_threads():
    import threading
    return [t for t in threading.enumerate() if t.name == WRITER_THREAD and t.is_alive()]


def _gateway_bound_by_a_dead_process(opener):
    """The session-id window W, and a gateway binding G whose binder P1 died without finalizing: its record names a
    dead pid and was written after the bind."""
    writer = opener()
    own, host = _seed(writer)
    p1 = opener()
    _bind_gateway(p1)
    p1.shutdown()
    state = _state(writer, G)
    assert state.current_session_id == S
    record = dict(_record(writer, G), pid=_dead_pid(), host=_process_host(), engine="p1-engine")  # P1's own bind time
    assert record["bound_at"] >= state.current_bound_at
    writer._store.connection.execute("UPDATE metadata SET value = ? WHERE key = ?",
                                     (json.dumps(record, sort_keys=True), window_binding_key(G)))
    writer._store.connection.commit()
    return writer, own, host


def _reason_for(engine, adopter, other_conversation):
    lifecycle = adopter._lifecycle
    with lifecycle._lock:
        return lifecycle._window_adoption_reason(lifecycle._conn, _state(engine, other_conversation), S,
                                                 adopter._window_token, time.time())


def test_noop_rebind_with_a_skipped_write_names_the_live_process_after_release(open_engine):  # noqa: F811
    """Bar 1: P2 resumes the gateway (a no-op bind) while the store is locked; after release its record lands."""
    writer, own, _ = _gateway_bound_by_a_dead_process(open_engine)
    assert _reason_for(writer, writer, G) is None  # add13: a dead binder's fresh record is not a takeover reason
    p2 = open_engine()
    before_bound_at = _state(writer, G).current_bound_at
    locker = _locked(writer)
    try:
        started = time.monotonic()
        _bind_gateway(p2)
        assert time.monotonic() - started < 1.0
        assert _state(writer, G).current_bound_at == before_bound_at  # the no-op bind
    finally:
        locker.rollback()
        locker.close()
    _drain(p2)
    record = _record(writer, G)
    assert record["pid"] == os.getpid() and record["engine"] == p2._window_token, record
    assert record["bound_at"] > before_bound_at  # the resuming process's own bind time
    assert _reason_for(writer, writer, G) != "gone"


def test_deferred_write_is_one_per_engine_and_bound_to_its_spawn_store(open_engine):  # noqa: F811
    writer, _, _ = _gateway_bound_by_a_dead_process(open_engine)
    p2 = open_engine()
    locker = _locked(writer)
    try:
        _bind_gateway(p2)
        pending = p2._window_binding_write
        assert pending is not None and pending.store is p2._lifecycle
        _bind_gateway(p2)
        _bind_gateway(p2)
        assert len([t for t in _writer_threads() if t is pending.thread]) == 1
        assert p2._window_binding_write is pending  # at most one pending write per engine
    finally:
        locker.rollback()
        locker.close()
    _drain(p2)
    assert _record(writer, G)["engine"] == p2._window_token
    assert p2._window_binding_write is None or not p2._window_binding_write.thread.is_alive()


@pytest.mark.parametrize("drop", ["profile-reset", "close"])
def test_deferred_write_is_dropped_on_profile_reset_or_close(open_engine, drop):  # noqa: F811
    writer, _, _ = _gateway_bound_by_a_dead_process(open_engine)
    stale = _record(writer, G)
    p2 = open_engine()
    locker = _locked(writer)
    try:
        _bind_gateway(p2)
        pending = p2._window_binding_write
        assert pending is not None and pending.thread.is_alive()
        if drop == "profile-reset":
            p2._reset_profile_runtime_state()
            assert p2._window_binding_write is None
        else:
            p2.shutdown()
        pending.thread.join(5)
        assert not pending.thread.is_alive()
    finally:
        locker.rollback()
        locker.close()
    time.sleep(0.3)
    assert _record(writer, G) == stale  # nothing written after the drop


def test_dead_pid_record_never_takes_over_a_live_window_and_nothing_is_reowned(open_engine, summary_calls):  # noqa: F811
    """add13 cell (i), the add12 control shape: a stale record naming a dead process no longer lets the gateway take
    over the live session-id window, so the gateway's later publication never re-owns or orphans that window's rows."""
    source = open_engine()
    own, host = _seed(source)
    record = dict(_record(source, S), pid=_dead_pid(), host=_process_host(), engine="p1-engine")
    source._store.connection.execute("UPDATE metadata SET value = ? WHERE key = ?",
                                     (json.dumps(record, sort_keys=True), window_binding_key(S)))
    source._store.connection.commit()
    gateway = open_engine()
    _bind_gateway(gateway)
    view = own + turns("gw", 10, 50000)
    gateway.ingest(list(view))
    view = list(gateway.compress(list(view)))
    assert gateway.last_compression_status == "error"
    assert gateway._store.read_metadata_json(f"adopted_frontier:{G}") is None
    for p in range(3):
        host = host + turns(f"src{p}", 2, 70000 + 100 * p)
        source.ingest(list(host))
        host = list(source.compress(list(host)))
        assert source.last_compression_status == "compacted"
        view = view + turns(f"gw{p}", 1, 85000 + 100 * p)
        gateway.ingest(list(view))
        view = list(gateway.compress(list(view)))
    rows = source._store.get_session_messages(S)
    assert all(r.get("conversation_id") == S for r in rows if "[src" in r["content"]), "a row of S moved"
    covered = {i for n in source._dag.get_session_nodes(S) if n.source_type == "messages" for i in n.source_ids}
    live = {c: int(_state(source, c).current_frontier_store_id or 0) for c in (S, G)
            if _state(source, c).current_session_id is not None}
    assert S in live, "the live session-id window was retired"
    lost = [r["store_id"] for r in rows if r["store_id"] not in covered
            and not (r.get("conversation_id") in live and r["store_id"] > live[r["conversation_id"]])]
    assert not lost, lost


# --- T1-750 add10 -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("stored", ['"123"', "[1]", "1e999", '"abc"', "null"], ids=["text", "array", "huge", "word", "null"])
def test_guard_replaces_a_record_with_a_corrupt_bound_at(open_engine, stored):  # noqa: F811
    engine = open_engine()
    _seed(engine, rows=4)
    key = window_binding_key(S)
    raw = _record(engine, S)
    raw_text = json.dumps(raw, sort_keys=True).replace(json.dumps(raw["bound_at"]), stored, 1)
    engine._store.connection.execute("UPDATE metadata SET value = ? WHERE key = ?", (raw_text, key))
    engine._store.connection.commit()
    engine.on_session_start(S, platform="gui", context_length=200_000)
    assert isinstance(_record(engine, S)["bound_at"], float) and _record(engine, S)["engine"] == engine._window_token


@pytest.mark.parametrize("field", ["bound_at", "pid"])
def test_a_non_finite_field_is_no_record(open_engine, field):  # noqa: F811
    """add10 (R7, N4): a record whose bound_at or pid is not finite gives no reason and no activity."""
    writer = open_engine()
    _seed(writer)
    key = window_binding_key(S)
    text = writer._store.connection.execute("SELECT value FROM metadata WHERE key = ?", (key,)).fetchone()[0]
    record = json.loads(text)
    text = text.replace(f'"{field}": {json.dumps(record[field])}', f'"{field}": 1e999', 1)
    writer._store.connection.execute("UPDATE metadata SET value = ? WHERE key = ?", (text, key))
    writer._store.connection.commit()
    gateway = open_engine()
    _bind_gateway(gateway)
    _age(gateway, S, FRONTIER_ADOPTION_GRACE_S + 1)  # rows and bind old; the corrupt record must not count as activity
    gateway.ingest(list(turns("gw", 4, 50000)))
    gateway.compress(list(turns("gw", 4, 50000)))
    assert gateway._store.read_metadata_json(f"adopted_frontier:{G}")["reason"] == "idle"


def test_only_a_busy_or_locked_error_is_deferred(open_engine, monkeypatch):  # noqa: F811
    engine = open_engine()
    _seed(engine, rows=4)

    def broken(*args, **kwargs):
        raise sqlite3.OperationalError("no such table: metadata")

    monkeypatch.setattr(engine._lifecycle, "record_window_binding", broken)
    engine.on_session_start(S, platform="gui", context_length=200_000)
    assert engine._window_binding_write is None


def test_no_deferred_write_after_shutdown_starts(open_engine):  # noqa: F811
    engine = open_engine()
    _seed(engine, rows=4)
    engine.shutdown()
    engine._defer_window_binding_write(S, S, time.time())
    assert engine._window_binding_write is None and not _writer_threads()


def test_profile_reset_clears_the_adoption_status(open_engine):  # noqa: F811
    engine = open_engine()
    engine._last_frontier_adoption = {"from": "another-profile-conversation", "frontier": 1, "reason": "idle"}
    engine._reset_profile_runtime_state()
    assert engine._last_frontier_adoption is None and "last_frontier_adoption" not in engine.get_status()


def test_f3_cross_process_left_rule_measured(open_engine, summary_calls, monkeypatch):  # noqa: F811
    """add13 cell (iii), a MEASUREMENT (#3238): engine A serves (S, S) from what stands for another process (this
    process's registry cannot see it); engine B binds (S, S), then moves to the gateway, so the record names B and the
    "left" rule applies. Records whether B retires live A and whether B's later publication re-owns A's rows, and
    whether A's next turns heal them. It asserts only that no row is lost or stored twice."""
    from collections import Counter
    from hermes_lcm import compaction
    a = open_engine()
    own, host = _seed(a)
    b = open_engine()
    b.on_session_start(S, platform="gui", context_length=200_000)  # B's record now names B
    monkeypatch.setattr(compaction, "engine_bound_in_process", lambda *args, **kwargs: False)  # A is invisible
    _bind_gateway(b)
    view = own + turns("gw", 10, 50000)
    b.ingest(list(view))
    view = list(b.compress(list(view)))
    adoption = b._store.read_metadata_json(f"adopted_frontier:{G}")
    retired = _state(a, S).current_session_id is None
    for p in range(3):
        host = host + turns(f"a{p}", 2, 70000 + 100 * p)
        a.ingest(list(host))
        host = list(a.compress(list(host)))
        view = view + turns(f"b{p}", 1, 85000 + 100 * p)
        b.ingest(list(view))
        view = list(b.compress(list(view)))
    rows = a._store.get_session_messages(S)
    moved = [r["store_id"] for r in rows if r["content"].startswith("[a") and r.get("conversation_id") == G]
    covered = {i for n in a._dag.get_session_nodes(S) if n.source_type == "messages" for i in n.source_ids}
    uncovered_a = [r["store_id"] for r in rows if r["content"].startswith("[a") and r["store_id"] not in covered]
    print(f"\nF3MEASURE adoption={adoption and adoption['reason']} retired_live_A={retired} "
          f"a_rows_moved_to_G={moved} a_rows_uncovered_after_3_turns={uncovered_a} "
          f"A_bound={_state(a, S).current_session_id is not None}")
    counts = Counter(r["content"] for r in rows)
    assert all(n == 1 for n in counts.values()), "a row is stored twice"


def test_idle_rule_takeover_of_a_live_idle_window_then_its_next_turns(open_engine, summary_calls):  # noqa: F811
    """add14 item 3(b), a MEASUREMENT: the gateway takes over the live but idle session-id window through the idle rule;
    the idle window then serves more turns. Records whether every row ends covered or in a live window's context, whether
    the idle window heals (bound again and covering its new rows), and whether any of its rows moves to the gateway."""
    from collections import Counter
    source = open_engine()
    own, host = _seed(source)
    gateway = open_engine()
    _bind_gateway(gateway)
    _age(gateway, S, FRONTIER_ADOPTION_GRACE_S + 1)
    view = own + turns("gw", 10, 50000)
    gateway.ingest(list(view))
    view = list(gateway.compress(list(view)))
    adoption = gateway._store.read_metadata_json(f"adopted_frontier:{G}")
    for p in range(4):
        host = host + turns(f"s{p}", 2, 70000 + 100 * p)
        source.ingest(list(host))
        host = list(source.compress(list(host)))
        view = view + turns(f"g{p}", 1, 85000 + 100 * p)
        gateway.ingest(list(view))
        view = list(gateway.compress(list(view)))
    rows = source._store.get_session_messages(S)
    covered = {i for n in source._dag.get_session_nodes(S) if n.source_type == "messages" for i in n.source_ids}
    live = {c: int(_state(source, c).current_frontier_store_id or 0) for c in (S, G)
            if _state(source, c).current_session_id is not None}
    lost = [r["store_id"] for r in rows if r["store_id"] not in covered
            and not (r.get("conversation_id") in live and r["store_id"] > live[r["conversation_id"]])]
    moved = [r["store_id"] for r in rows if r["content"].startswith("[s") and r.get("conversation_id") == G]
    print(f"\nIDLEMEASURE adoption={adoption and adoption['reason']} S_live={S in live} lost={lost} moved={moved} "
          f"source_status={source.last_compression_status} live={live}")
    assert all(n == 1 for n in Counter(r["content"] for r in rows).values()), "a row is stored twice"
