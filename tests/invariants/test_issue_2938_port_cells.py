"""#2938 / #1250 stall shape on the v0.31 line (T1-652 item 5, T1-750 item 2): the cells the #3138 port must pass.

The s1117 shape: a session compacts under its own id, then a gateway binds it. Before the port, the gateway's first leaf
claims rows the session-id window already summarized, publication refuses with `session_owned_by_other_window`, and
every later pass stalls (I2, I14). Each pass here also checks that no row is lost or stored twice (I1).
"""

from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
import sqlite3
import threading

import pytest

from hermes_lcm import engine as engine_module
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine

pytestmark = pytest.mark.issue(2938)
S = "s2938p"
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
        def open_one():
            engine = LCMEngine(config=LCMConfig(database_path=str(tmp_path / "lcm.db"), **SETTINGS))
            stack.callback(engine.shutdown)
            return engine
        yield open_one


def _digests(engine):
    rows = engine._store.get_session_messages(S)
    return Counter((r["role"], sha256(r["content"].encode()).hexdigest()) for r in rows)


def _leaves(engine):
    return engine._dag.get_session_node_count(S)


def _seed(engine, rows=24, chunk=4):
    engine.on_session_start(S, platform="gui", context_length=200_000)
    own = turns("own", rows, 1000)
    host = []
    for k in range(0, rows, chunk):
        host = host + own[k:k + chunk]
        engine.ingest(host)
        host = list(engine.compress(host))
    return own


def _pass(engine, view, calls):
    """One host turn: ingest the view, compress it; no row lost, none stored twice."""
    before = _digests(engine)
    n0 = len(calls)
    engine.ingest(list(view))
    list(engine.compress(list(view)))
    after = _digests(engine)
    assert not before - after, "a row was lost"
    new = Counter((r["role"], sha256(r["content"].encode()).hexdigest()) for r in view)
    extra = (after - before) - Counter({k: 1 for k in new if before[k] == 0})
    assert not extra, f"a row was stored twice: {extra}"
    return engine.last_compression_status, engine.get_status().get("last_compression_failure_reason"), len(calls) - n0


def test_a_s1117_same_engine_rebind_compacts_every_pass(open_engine, summary_calls):
    """(a) The reporter-shaped case heals: three gateway passes, each publishes one leaf with one summary call."""
    engine = open_engine()
    own = _seed(engine)
    nodes = _leaves(engine)
    engine.on_session_start(S, platform="desktop", conversation_id=G, context_length=200_000)
    view = own + turns("gw", 10, 50000)
    outcomes = []
    for p in range(3):
        outcomes.append(_pass(engine, view, summary_calls))
        view = view + turns(f"gwnew{p}", 1, 90000 + 100 * p)
    assert outcomes == [("compacted", "", 1)] * 3, outcomes
    assert _leaves(engine) == nodes + 3


def _uncovered_at_or_below_frontier(engine, conversation):
    """Rows of the session at or below this window's frontier that no summary node of the session covers (I14)."""
    frontier = int(engine._lifecycle.get_by_conversation(conversation).current_frontier_store_id or 0)
    covered = {sid for node in engine._dag.get_session_nodes(S) for sid in node.source_ids}
    return frontier, [r["store_id"] for r in engine._store.get_session_messages(S)
                      if r["store_id"] <= frontier and r["store_id"] not in covered]


def _states(engine):
    return {c: (s.current_session_id, s.current_frontier_store_id, s.last_finalized_session_id,
                s.last_finalized_frontier_store_id)
            for c in (S, G) if (s := engine._lifecycle.get_by_conversation(c)) is not None}


def test_f_fault_inside_the_takeover_transaction_rolls_back_and_the_next_pass_takes_over(
        open_engine, summary_calls, monkeypatch):
    """(f, in process) A write fault after both lifecycle updates, before commit: nothing of the takeover stays, the
    pass is the labelled refusal, and the next pass (the window is backed off) takes over with no loss or copy."""
    from hermes_lcm import lifecycle_state
    engine = open_engine()
    own = _seed(engine)
    nodes = _leaves(engine)
    engine.on_session_start(S, platform="desktop", conversation_id=G, context_length=200_000)
    before = _states(engine)
    real = lifecycle_state.adopted_frontier_key
    faults = []

    def fault(conversation_id):
        faults.append(conversation_id)
        raise sqlite3.OperationalError("disk I/O error (injected inside the takeover)")

    monkeypatch.setattr(lifecycle_state, "adopted_frontier_key", fault)
    view = own + turns("gw", 10, 50000)
    first = _pass(engine, view, summary_calls)
    assert faults == [G]
    assert first[:2] == ("error", "session_owned_by_other_window"), first
    assert _states(engine) == before  # rolled back: neither frontier moved, the other binding still current
    assert engine._store.read_metadata_json(f"adopted_frontier:{G}") is None
    assert _leaves(engine) == nodes
    monkeypatch.setattr(lifecycle_state, "adopted_frontier_key", real)
    outcomes = []
    for p in range(3):
        view = view + turns(f"gwnew{p}", 1, 90000 + 100 * p)
        outcomes.append(_pass(engine, view, summary_calls))
    assert [o[:2] for o in outcomes] == [("compacted", "")] * 3, outcomes
    assert _leaves(engine) == nodes + 3
    assert engine._store.read_metadata_json(f"adopted_frontier:{G}")["from"] == S
    assert _uncovered_at_or_below_frontier(engine, G)[1] == []


CRASH_CHILD = r"""
import importlib.util, os, sys
plugin, db = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location("hermes_lcm", plugin + "/__init__.py", submodule_search_locations=[plugin])
sys.modules["hermes_lcm"] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sys.modules["hermes_lcm"])
from hermes_lcm import engine as em, lifecycle_state
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
em.summarize_with_escalation = lambda **_: ("Synthetic summary.", 1)
S = %(S)r; G = %(G)r
def turns(tag, n, t0):
    return [{"role": "user" if i %% 2 == 0 else "assistant",
             "content": "[%%s %%d] distinct text about topic %%d." %% (tag, i, i), "timestamp": t0 + 10 * i} for i in range(n)]
e = LCMEngine(config=LCMConfig(database_path=db, **%(SETTINGS)r))
e.on_session_start(S, platform="gui", context_length=200_000)
own = turns("own", 24, 1000); host = []
for k in range(0, 24, 4):
    host = host + own[k:k + 4]; e.ingest(host); host = list(e.compress(host))
e.on_session_start(S, platform="desktop", conversation_id=G, context_length=200_000)
def die(conversation_id):
    sys.stdout.write("dying inside the takeover\n"); sys.stdout.flush()
    os._exit(9)  # the process ends inside BEGIN IMMEDIATE, after both lifecycle updates, before commit
lifecycle_state.adopted_frontier_key = die
view = own + turns("gw", 10, 50000)
e.ingest(view)
e.compress(view)
sys.stdout.write("not reached\n")
"""


def test_f_process_killed_inside_the_takeover_then_restart_takes_over(open_engine, summary_calls, tmp_path):
    """(f, restart) The process dies inside the takeover transaction. A restarted engine finds the store as before
    the takeover, binds the gateway, takes over and compacts every pass; nothing lost or stored twice."""
    import os
    import subprocess
    import sys
    from pathlib import Path
    import hermes_lcm
    plugin = str(Path(hermes_lcm.__file__).resolve().parent)
    db = str(tmp_path / "lcm.db")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LCM_", "HERMES_"))}
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
    env["HOME"] = env["HERMES_HOME"] = str(tmp_path / "childhome")
    result = subprocess.run([sys.executable, "-B", "-c", CRASH_CHILD % dict(S=S, G=G, SETTINGS=SETTINGS), plugin, db],
                            cwd=str(tmp_path), env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 9 and "dying inside the takeover" in result.stdout, result.stderr[-3000:]
    engine = open_engine()
    states = _states(engine)
    assert states[S][0] == S and states[G][0] == S, states  # both bindings as before the takeover
    assert engine._store.read_metadata_json(f"adopted_frontier:{G}") is None
    assert int(states[G][1] or 0) == 0
    own = turns("own", 24, 1000)
    rows = Counter((r["role"], sha256(r["content"].encode()).hexdigest()) for r in engine._store.get_session_messages(S))
    assert all(c == 1 for c in rows.values()), rows
    nodes = _leaves(engine)
    engine.on_session_start(S, platform="desktop", conversation_id=G, context_length=200_000)
    view = own + turns("gw", 10, 50000)
    # T1-750 add13: a dead process's record proves nothing; its window is taken over by the idle rule only.
    first = _pass(engine, view, summary_calls)
    assert first[0] == "error", first
    conn = engine._store.connection
    conn.execute("UPDATE messages SET ingested_at = ingested_at - 601 WHERE session_id = ? AND conversation_id = ?", (S, S))
    conn.execute("UPDATE lcm_lifecycle_state SET current_bound_at = current_bound_at - 601 WHERE conversation_id = ?", (S,))
    conn.execute("UPDATE metadata SET value = json_set(value, '$.bound_at', json_extract(value, '$.bound_at') - 601) "
                 "WHERE key = ?", (f"window_binding:{S}",))
    conn.commit()
    outcomes = []
    for p in range(3):
        outcomes.append(_pass(engine, view, summary_calls))
        view = view + turns(f"gwnew{p}", 1, 90000 + 100 * p)
    assert [o[:2] for o in outcomes] == [("compacted", "")] * 3, outcomes
    assert _leaves(engine) == nodes + 3
    assert _uncovered_at_or_below_frontier(engine, G)[1] == []


def test_takeover_with_uncovered_session_rows_then_3216_coverage(open_engine, summary_calls):
    """#3138 with #3216: the session-id window published a frontier, then stored rows no summary covers. The takeover
    stops at the covered prefix; #3216's coverage must then cover the rest before the gateway frontier passes it.
    The gateway frontier never passes an uncovered row of the session, and nothing is lost or stored twice. The view
    that omits the stored prefix is a grid cell (progress grid, g_3216_*), because the base stores the same copies."""
    engine = open_engine()
    engine.on_session_start(S, platform="gui", context_length=200_000)
    own = turns("own", 16, 1000)
    host = []
    for k in range(0, 8, 4):
        host = host + own[k:k + 4]
        engine.ingest(host)
        host = list(engine.compress(host))
    engine.ingest(host + own[8:])  # eight session-id rows stored, never summarized
    published = int(engine._lifecycle.get_by_conversation(S).current_frontier_store_id or 0)
    tail_ids = [r["store_id"] for r in engine._store.get_session_messages(S) if r["store_id"] > published]
    assert published > 0 and len(tail_ids) >= 8  # the eight, plus the fresh-tail row of the last pass
    engine.on_session_start(S, platform="desktop", conversation_id=G, context_length=200_000)
    gw = turns("gw", 10, 50000)
    view = own + gw
    outcomes = []
    for p in range(3):
        outcomes.append(_pass(engine, view, summary_calls))
        frontier, uncovered = _uncovered_at_or_below_frontier(engine, G)
        assert uncovered == [], (p, frontier, uncovered, outcomes)
        view = view + turns(f"gwnew{p}", 1, 90000 + 100 * p)
    assert outcomes[0][:2] == ("compacted", ""), outcomes
    assert all(o[0] == "compacted" for o in outcomes), outcomes
    adoption = engine._store.read_metadata_json(f"adopted_frontier:{G}")
    assert adoption["from"] == S and adoption["frontier"] <= published
