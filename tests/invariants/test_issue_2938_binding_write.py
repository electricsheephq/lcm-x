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
    assert _record(engine, S) == before  # the write was skipped; the previous record stays
    engine.on_session_start(S, platform="gui", context_length=200_000)
    assert _record(engine, S)["engine"] == engine._window_token  # unlocked, the next bind writes it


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
