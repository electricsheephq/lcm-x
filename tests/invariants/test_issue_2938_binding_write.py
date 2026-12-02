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
    assert _reason_for(writer, writer, G) == "gone"  # the dead binder's record, before anyone resumes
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


@pytest.mark.parametrize("race", [True, False], ids=["race", "control"])
def test_retired_live_source_that_rebinds_and_publishes_during_the_adopters_pass_loses_and_copies_nothing(
        open_engine, summary_calls, race):  # noqa: F811
    """add8 item 3 (review F1): a stale dead-pid record lets the gateway retire the LIVE session-id window. While the
    gateway's own summary is in flight, that window rebinds (rebind_own_finalized) and publishes. Judged by the content
    digest of every stored row and every summary's source coverage, after both windows' next passes."""
    import threading
    from collections import Counter
    from hashlib import sha256
    from hermes_lcm import engine as engine_module

    source = open_engine()
    own, host = _seed(source)
    raw_turns = {"own": own}
    state = _state(source, S)
    record = dict(_record(source, S), pid=_dead_pid(), host=_process_host(), engine="p1-engine")
    assert record["bound_at"] >= state.current_bound_at  # the hole: a stale record that passes the freshness check
    source._store.connection.execute("UPDATE metadata SET value = ? WHERE key = ?",
                                     (json.dumps(record, sort_keys=True), window_binding_key(S)))
    source._store.connection.commit()
    gateway = open_engine()
    _bind_gateway(gateway)
    real = engine_module.summarize_with_escalation
    inner = {"ran": False, "status": None}

    def source_pass():
        nonlocal host
        raw_turns["src-late"] = turns("src-late", 4, 70000)
        host = host + raw_turns["src-late"]
        source.ingest(list(host))
        host = list(source.compress(list(host)))
        inner["status"] = source.last_compression_status

    def summarize(**kwargs):
        if threading.current_thread().name == "gateway-pass" and not inner["ran"]:
            inner["ran"] = True
            if not race:
                return real(**kwargs)  # the gateway's summary is in flight: the retired source wakes, rebinds, publishes
            worker = threading.Thread(target=source_pass, name="source-pass")
            worker.start()
            worker.join(60)
            assert not worker.is_alive()
        return real(**kwargs)

    rebinds = []
    real_rebind = source._lifecycle.rebind_own_finalized

    def spy(*args, **kwargs):
        state = real_rebind(*args, **kwargs)
        rebinds.append((threading.current_thread().name, state is not None))
        return state

    source._lifecycle.rebind_own_finalized = spy
    engine_module.summarize_with_escalation = summarize
    raw_turns["gw"] = turns("gw", 10, 50000)
    view = own + raw_turns["gw"]
    out = {}
    published = {}
    try:
        gateway.ingest(list(view))
        runner = threading.Thread(target=lambda: out.setdefault("view", list(gateway.compress(list(view)))),
                                  name="gateway-pass")
        runner.start()
        runner.join(120)
        assert not runner.is_alive()
    finally:
        engine_module.summarize_with_escalation = real
    published["gateway"] = gateway.last_compression_status
    assert inner["ran"], "the gateway never summarized: no takeover happened"
    adoption = gateway._store.read_metadata_json(f"adopted_frontier:{G}")
    assert adoption and adoption["reason"] == "gone"
    if race:  # the shape under test: the retired source rebound and published inside the gateway's pass
        assert ("source-pass", True) in rebinds, rebinds
        assert inner["status"] == "compacted", inner
    print(f"\nF1CELL race={race} source={inner['status']} gateway={gateway.last_compression_status} rebinds={rebinds}")

    # Both windows' next passes.
    if not race:
        source_pass()
    raw_turns["src-next"] = turns("src-next", 2, 80000)
    host = host + raw_turns["src-next"]
    source.ingest(list(host))
    source.compress(list(host))
    raw_turns["gw-next"] = turns("gw-next", 2, 85000)
    view = out["view"] + raw_turns["gw-next"]  # the host sends back what the pass returned
    gateway.ingest(list(view))
    gateway.compress(list(view))

    rows = source._store.get_session_messages(S)
    by_digest = {}
    for r in rows:
        by_digest.setdefault((r["role"], sha256(r["content"].encode()).hexdigest()), []).append(
            (r["store_id"], r.get("conversation_id"), r["content"][:40]))
    raw = [m for tag in raw_turns for m in raw_turns[tag]]  # every turn any host ever sent, before any compaction
    for m in raw:
        key = (m["role"], sha256(m["content"].encode()).hexdigest())
        assert len(by_digest.get(key, [])) == 1, f"{m['content'][:40]!r} stored {len(by_digest.get(key, []))} times"
    covered = Counter(i for n in source._dag.get_session_nodes(S) if n.source_type == "messages"
                      for i in n.source_ids)
    assert covered, "no summary covers any row"
    assert all(n == 1 for n in covered.values()), f"two summaries cover one row: {covered.most_common(3)}"
    assert set(covered) <= {r["store_id"] for r in rows}
    for conversation in (S, G):  # each window's frontier never passes a row of that window no summary covers
        state = _state(source, conversation)
        frontier = int(state.current_frontier_store_id or state.last_finalized_frontier_store_id or 0)
        gaps = [r["store_id"] for r in rows if r.get("conversation_id") == conversation
                and r["store_id"] <= frontier and r["store_id"] not in covered]
        assert not gaps, f"{conversation}: frontier {frontier} passes its uncovered rows {gaps[:5]}"
    # add11: session-wide, nothing is lost: every row of the session is covered by a summary or is still in at least one
    # live window's context (that window's own conversation, above its frontier, the window bound).
    live = {}
    for conversation in (S, G):
        state = _state(source, conversation)
        if state is not None and state.current_session_id is not None:
            live[conversation] = int(state.current_frontier_store_id or 0)
    assert live, "no live window"
    lost = [r["store_id"] for r in rows if r["store_id"] not in covered
            and not (r.get("conversation_id") in live and r["store_id"] > live[r["conversation_id"]])]
    if lost:
        print("\nLOSTDUMP race", race, "S", _state(source, S), "\nG", _state(source, G), "\nstatuses", inner,
              published, source.last_compression_status, gateway.last_compression_status, rebinds,
              source._store.read_metadata_json(f"adopted_frontier:{G}"), source._store.read_metadata_json(f"adopted_frontier:{S}"))
        for r in rows[34:]:
            print("LOSTDUMP row", r["store_id"], r.get("conversation_id"), r["content"][:24])
    assert not lost, f"rows neither covered nor in any live window's context: {lost[:8]} (live frontiers {live})"
    # Across windows: the other window's rows below a frontier stay in that window's live context; a later takeover
    # cuts at the first uncovered row of the session (asserted by the port cells), so it never passes them.
    if race:  # which side published inside the race: the retired source; the adopter's publication was refused
        assert inner["status"] == "compacted" and published["gateway"] == "error", (inner, published)
    else:
        assert published["gateway"] == "compacted", published


def test_same_tick_rebind_to_the_rotated_session_names_the_rotated_session(open_engine, monkeypatch):  # noqa: F811
    """T1-750 add9: on an equal bound_at (one clock tick) the later write wins; it never names the previous session."""
    import types
    from hermes_lcm import engine as engine_module
    engine = open_engine()
    tick = time.time()
    clock = types.SimpleNamespace(**{name: getattr(time, name) for name in dir(time) if not name.startswith("__")})
    clock.time = lambda: tick
    monkeypatch.setattr(engine_module, "time", clock)
    engine.on_session_start(S, platform="desktop", conversation_id=G, context_length=200_000)
    assert _record(engine, G)["session_id"] == S and _record(engine, G)["bound_at"] == tick
    rotated = S + "-rotated"
    engine.on_session_start(rotated, platform="desktop", conversation_id=G, context_length=200_000)
    assert _state(engine, G).current_session_id == rotated
    record = _record(engine, G)
    assert record["bound_at"] == tick and record["session_id"] == rotated, record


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
