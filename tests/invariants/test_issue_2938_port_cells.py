"""#2938 / #1250 stall shape on the v0.31 line (T1-652 item 5, T1-750 item 2): the cells the #3138 port must pass.

The s1117 shape: a session compacts under its own id, then a gateway binds it. Before the port, the gateway's first leaf
claims rows the session-id window already summarized, publication refuses with `session_owned_by_other_window`, and
every later pass stalls (I2, I14). Each pass here also checks that no row is lost or stored twice (I1).
"""

from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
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
