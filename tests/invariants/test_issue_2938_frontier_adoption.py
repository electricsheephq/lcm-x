"""#2938 (T1-651, T1-652): a window adopts the published frontier of an idle or gone window of its session (I1, I2, I5, I14).

The s1117 shape: a session compacts under its own id, then a gateway binds it. A live window is never adopted from;
a gone, ended, idle or pre-fix (unrecorded) one is, and only one window publishes per pass.
"""

from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
import os
import threading
import time

import pytest

from hermes_lcm import engine as engine_module
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.lifecycle_state import (
    FRONTIER_ADOPTION_GRACE_S, LifecyclePublicationConflictError, window_binding_key,
)

pytestmark = pytest.mark.issue(2938)
S = "s2938"
G = f"agent:main:local:dm:{S}"
SETTINGS = dict(fresh_tail_count=1, leaf_chunk_tokens=1, incremental_max_depth=0,
                temporal_rollups_enabled=False, embeddings_enabled=False)


def turns(tag, n, t0):
    return [{"role": "user" if i % 2 == 0 else "assistant",
             "content": f"[{tag} {i}] distinct text about topic {i}.", "timestamp": t0 + 10 * i} for i in range(n)]


@pytest.fixture
def summary_calls(monkeypatch):
    calls = []

    def summarize(**_):
        calls.append(threading.current_thread().name)
        return "Synthetic summary.", 1

    monkeypatch.setattr(engine_module, "summarize_with_escalation", summarize)
    return calls


@pytest.fixture
def open_engine(tmp_path, summary_calls):
    with ExitStack() as stack:
        def open_one(**overrides):
            engine = LCMEngine(config=LCMConfig(database_path=str(tmp_path / "lcm.db"), **(SETTINGS | overrides)))
            stack.callback(engine.shutdown)
            return engine

        yield open_one


def _digests(engine):
    rows = engine._store.get_session_messages(S)
    return Counter((r["role"], sha256(r["content"].encode()).hexdigest(), r.get("tool_call_id") or "") for r in rows)


def _leaves(engine):
    return engine._dag.get_session_node_count(S)


def _state(engine, conversation):
    return engine._lifecycle.get_by_conversation(conversation)


def _record(engine, conversation):
    return engine._store.read_metadata_json(window_binding_key(conversation))


def _age(engine, conversation, seconds):
    """Model a window that served no turn for `seconds`: its rows, its bind and its record get older."""
    conn = engine._store.connection
    conn.execute("UPDATE messages SET ingested_at = ingested_at - ? WHERE session_id = ? AND conversation_id = ?",
                 (seconds, S, conversation))
    conn.execute("UPDATE lcm_lifecycle_state SET current_bound_at = current_bound_at - ?, "
                 "last_finalized_at = last_finalized_at - ? WHERE conversation_id = ?",
                 (seconds, seconds, conversation))
    conn.execute("UPDATE metadata SET value = json_set(value, '$.bound_at', json_extract(value, '$.bound_at') - ?) "
                 "WHERE key = ?", (seconds, window_binding_key(conversation)))
    conn.commit()


def _seed(engine, rows=24, chunk=4):
    engine.on_session_start(S, platform="gui", context_length=200_000)
    own = turns("own", rows, 1000)
    host = []
    for k in range(0, rows, chunk):
        host = host + own[k:k + chunk]
        engine.ingest(host)
        host = list(engine.compress(host))
    return own, host


def _bind_gateway(engine):
    engine.on_session_start(S, platform="desktop", conversation_id=G, context_length=200_000)


def _pass(engine, view, new):
    before = _digests(engine)
    engine.ingest(list(view))
    output = list(engine.compress(list(view)))
    after = _digests(engine)
    expected_new = Counter((r["role"], sha256(r["content"].encode()).hexdigest(), "") for r in view)
    assert not before - after, "a row was lost"
    extra = (after - before) - Counter({k: 1 for k in expected_new if before[k] == 0})
    assert not extra, f"a row was stored twice: {extra}"
    return output + new


def test_bind_writes_record_naming_process_and_engine(open_engine):
    engine = open_engine()
    _seed(engine)
    record = _record(engine, S)
    assert record["session_id"] == S and record["pid"] == os.getpid() and record["v"] == 1
    assert record["engine"] == engine._window_token and time.time() - record["bound_at"] < 60
    _bind_gateway(engine)
    assert _record(engine, S)["engine"] == engine._window_token  # the old record still names this engine
    assert _record(engine, G)["session_id"] == S


def test_same_engine_rebind_adopts_and_publishes(open_engine, summary_calls):
    engine = open_engine()
    own, _ = _seed(engine)
    prior = _state(engine, S).current_frontier_store_id
    nodes = _leaves(engine)
    _bind_gateway(engine)
    view = own + turns("gw", 10, 50000)
    for p in range(3):
        count = len(summary_calls)
        view = _pass(engine, view, turns(f"gwnew{p}", 1, 90000 + 100 * p))
        assert engine.last_compression_status == "compacted"
        assert len(summary_calls) - count == 1
    assert _leaves(engine) == nodes + 3
    old = _state(engine, S)
    assert old.current_session_id is None and old.last_finalized_frontier_store_id == prior
    adoption = engine._store.read_metadata_json(f"adopted_frontier:{G}")
    assert adoption["from"] == S and adoption["frontier"] == prior and adoption["reason"] == "left"


def test_unrecorded_binding_gets_the_fenced_takeover(open_engine):
    """A binding written by pre-fix code (no record) is taken over: option B, T1-652 item 2."""
    writer = open_engine()
    own, _ = _seed(writer)
    writer.shutdown()
    gateway = open_engine()
    gateway._store.connection.execute("DELETE FROM metadata WHERE key = ?", (window_binding_key(S),))
    gateway._store.connection.commit()
    assert _state(gateway, S).current_session_id == S
    _bind_gateway(gateway)
    _pass(gateway, own + turns("gw", 10, 50000), [])
    assert gateway.last_compression_status == "error"  # an unrecorded window that served recently is live
    _age(gateway, S, FRONTIER_ADOPTION_GRACE_S + 1)
    _bind_gateway(gateway)
    gateway.on_session_start(S, platform="desktop", conversation_id=G, context_length=200_000)
    view = _pass(gateway, own + turns("gw", 10, 50000), [])
    assert gateway.last_compression_status == "compacted"
    assert gateway._store.read_metadata_json(f"adopted_frontier:{G}")["reason"] == "idle"
    assert view


def test_live_same_process_window_is_refused(open_engine, summary_calls):
    writer = open_engine()
    own, host = _seed(writer)
    gateway = open_engine()
    _bind_gateway(gateway)
    view = own + turns("gw", 10, 50000)
    calls = []
    for p in range(3):
        host = host + turns(f"w{p}", 2, 70000 + 100 * p)
        writer.ingest(host)
        count = len(summary_calls)
        gateway.ingest(view)
        gateway.compress(list(view))
        calls.append(len(summary_calls) - count)
        assert gateway.last_compression_status == "error"
        assert gateway.get_status()["last_compression_failure_reason"] == "session_owned_by_other_window"
    assert calls == [1, 0, 0]
    assert _state(gateway, S).current_session_id == S
    assert gateway._store.read_metadata_json(f"adopted_frontier:{G}") is None


@pytest.mark.parametrize("age, adopts", [(FRONTIER_ADOPTION_GRACE_S - 1, False), (FRONTIER_ADOPTION_GRACE_S + 1, True)],
                         ids=["within-grace", "beyond-grace"])
def test_idle_live_engine_is_adopted_only_beyond_grace(open_engine, age, adopts):
    writer = open_engine()
    own, _ = _seed(writer)
    gateway = open_engine()
    _bind_gateway(gateway)
    _age(gateway, S, age)
    gateway.ingest(own + turns("gw", 10, 50000))
    gateway.compress(own + turns("gw", 10, 50000))
    assert (gateway.last_compression_status == "compacted") is adopts
    assert (_state(gateway, S).current_session_id is None) is adopts


def test_adoption_then_failed_publication_keeps_adoption_and_next_pass_publishes(open_engine, monkeypatch):
    engine = open_engine()
    own, _ = _seed(engine)
    _bind_gateway(engine)
    prior = _state(engine, S).current_frontier_store_id
    real = engine._lifecycle.stage_compaction_publication

    def fail(conn, *args, **kwargs):
        real(conn, *args, **kwargs)
        raise LifecyclePublicationConflictError("Injected after staging")

    view = own + turns("gw", 10, 50000)
    engine.ingest(view)
    before = _digests(engine)
    nodes = _leaves(engine)
    with monkeypatch.context() as patch:
        patch.setattr(engine._lifecycle, "stage_compaction_publication", fail)
        engine.compress(list(view))
    assert engine.last_compression_status == "error"
    assert _digests(engine) == before and _leaves(engine) == nodes
    assert _state(engine, G).current_frontier_store_id == prior
    _pass(engine, view, [])
    assert engine.last_compression_status == "compacted" and _leaves(engine) == nodes + 1


def test_racing_publication_of_the_displaced_window_stages_nothing(open_engine, summary_calls):
    """f3: the gateway takes over (idle record) while the session-id window's summary is in flight."""
    writer = open_engine()
    own, host = _seed(writer)
    gateway = open_engine()
    _bind_gateway(gateway)
    held, release = threading.Event(), threading.Event()
    real = engine_module.summarize_with_escalation

    def blocking(**kwargs):
        if threading.current_thread().name == "writer" and not held.is_set():
            held.set()
            assert release.wait(30)
        return real(**kwargs)

    engine_module.summarize_with_escalation = blocking
    try:
        host = host + turns("late", 4, 70000)
        writer.ingest(host)
        thread = threading.Thread(target=lambda: writer.compress(list(host)), name="writer")
        thread.start()
        assert held.wait(30)
        _age(gateway, S, FRONTIER_ADOPTION_GRACE_S + 1)
        nodes = _leaves(gateway)
        view = own + turns("gw", 10, 50000)
        gateway.ingest(view)
        gateway.compress(list(view))
        assert gateway.last_compression_status == "compacted"
        release.set()
        thread.join(30)
    finally:
        engine_module.summarize_with_escalation = real
    assert writer.last_compression_status == "error"
    assert _leaves(gateway) == nodes + 1
    covered = Counter(s for n in gateway._dag.get_session_nodes(S) for s in n.source_ids)
    assert all(count == 1 for count in covered.values()), "two leaves cover one row"


def test_left_rule_never_adopts_while_another_engine_of_this_process_serves_that_window(open_engine):
    """Review F1: E2 binds (S, S), E1 binds it too (the record now names E1), E1 moves to the gateway; E2 serves."""
    second = open_engine()
    own, host = _seed(second)
    first = open_engine()
    first.on_session_start(S, platform="gui", context_length=200_000)
    assert _record(first, S)["engine"] == first._window_token
    _bind_gateway(first)
    first.ingest(own + turns("gw", 10, 50000))
    first.compress(own + turns("gw", 10, 50000))
    assert first.last_compression_status == "error"
    assert first.get_status()["last_compression_failure_reason"] == "session_owned_by_other_window"
    assert _state(first, S).current_session_id == S
    assert first._store.read_metadata_json(f"adopted_frontier:{G}") is None
