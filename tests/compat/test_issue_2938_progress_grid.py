"""#2938 (T1-651, T1-652, T1-750): never less progress than the v0.31.1 base in any frontier-adoption cell (rule 23; I1, I2, I14).

Each scenario runs the same source on two trees in a subprocess: the base commit (BASE below: the v0.31.1-rc1 tag,
an ancestor of this branch, so CI's full checkout has it) and this tree. Each arm reports the summary nodes of the session (the
published leaves), the summary calls, the per-step status and content digests of the session's rows. The candidate
must publish at least the base's leaves in every scenario, and neither arm may lose a row; the candidate may store no
duplicate that the base does not. The arm and input keys keep the name "rc1" for the base arm.
"""

import json
import os
from pathlib import Path

import pytest

from tests.compat.helpers import run_old

pytestmark = pytest.mark.issue(2938)
# The v0.31.1 base: the v0.31.1-rc1 tag (T1-750 addendum 1 item 4); it moves to the v0.31.1 GA tag once that exists.
BASE = {"v0.31.1-base": "83574a82428ccda13c18b2d239cea7e4c7e29b32"}

PRELUDE = r'''
import hashlib, sqlite3, time
from collections import Counter
inputs = json.load(open(data))
calls = []


def counting(**kwargs):
    calls.append(None)
    return ("Synthetic summary preserving the task and tool result.", 1)


engine_mod.summarize_with_escalation = counting
S = "s2938"
G = "agent:main:local:dm:" + S
SETTINGS = dict(fresh_tail_count=1, leaf_chunk_tokens=1, incremental_max_depth=0)
engines = []
steps = []
checks = []  # per step: rows of the session at or below the step's window frontier that no summary covers (I14)
history = []


def open_engine():
    engine = LCMEngine(config=LCMConfig(**options, **SETTINGS))
    engines.append(engine)
    return engine


def turns(tag, n, t0):
    return [{"role": "user" if i % 2 == 0 else "assistant",
             "content": "[%s %d] distinct text about topic %d." % (tag, i, i), "timestamp": t0 + 10 * i}
            for i in range(n)]


def connect():
    return sqlite3.connect(db)


def digests():
    conn = connect()
    try:
        rows = conn.execute("SELECT role, content, COALESCE(tool_call_id, '') FROM messages WHERE session_id = ?",
                            (S,)).fetchall()
    finally:
        conn.close()
    return Counter((r[0], hashlib.sha256((r[1] or "").encode()).hexdigest(), r[2]) for r in rows)


def leaves():
    conn = connect()
    try:
        return conn.execute("SELECT COUNT(*) FROM summary_nodes WHERE session_id = ?", (S,)).fetchone()[0]
    finally:
        conn.close()


def age(conversation, seconds):
    """Model a window that served no turn for `seconds`: its rows, its bind and any binding record get older."""
    conn = connect()
    try:
        conn.execute("UPDATE messages SET ingested_at = ingested_at - ? WHERE session_id = ? AND conversation_id = ?",
                     (seconds, S, conversation))
        conn.execute("UPDATE lcm_lifecycle_state SET current_bound_at = current_bound_at - ?, "
                     "last_finalized_at = last_finalized_at - ? WHERE conversation_id = ?",
                     (seconds, seconds, conversation))
        conn.execute("UPDATE metadata SET value = json_set(value, '$.bound_at', json_extract(value, '$.bound_at') - ?) "
                     "WHERE key = ? AND json_valid(value)", (seconds, "window_binding:" + conversation))
        conn.commit()
    finally:
        conn.close()


def step(name, engine, view, *, compress=True):
    before, count, nodes = digests(), len(calls), leaves()
    engine.ingest(list(view))
    output = list(engine.compress(list(view))) if compress else list(view)
    after = digests()
    added = after - before
    added_expected = Counter()
    for row in view:
        key = (row["role"], hashlib.sha256(row["content"].encode()).hexdigest(), row.get("tool_call_id") or "")
        if before[key] == 0:
            added_expected[key] = 1
    steps.append(dict(step=name, binding=engine._conversation_id, status=engine.last_compression_status if compress
                      else "ingest", reason=(engine.get_status() or {}).get("last_compression_failure_reason") or "",
                      calls=len(calls) - count, leaves=leaves() - nodes, lost=sum((before - after).values()),
                      extra=sum((added - added_expected).values())))
    return output


def uncovered(conversation):
    conn = connect()
    try:
        row = conn.execute("SELECT current_frontier_store_id FROM lcm_lifecycle_state WHERE conversation_id = ?",
                           (conversation,)).fetchone()
        frontier = int(row[0] or 0) if row else 0
        covered = {int(v) for (v,) in conn.execute(
            "SELECT source.value FROM summary_nodes AS node, json_each(node.source_ids) AS source "
            "WHERE node.session_id = ? AND node.source_type = 'messages'", (S,))}
        ids = [r[0] for r in conn.execute("SELECT store_id FROM messages WHERE session_id = ? AND store_id <= ?",
                                          (S, frontier))]
    finally:
        conn.close()
    return [i for i in ids if i not in covered]


def seed_session_window(engine, rows=24, chunk=4):
    engine.on_session_start(S, platform="gui", context_length=200_000)
    own = turns("own", rows, 1000)
    host = []
    for k in range(0, rows, chunk):
        host = host + own[k:k + chunk]
        engine.ingest(host)
        host = list(engine.compress(host))
    return own, host


def bind_gateway(engine):
    engine.on_session_start(S, platform="desktop", conversation_id=G, context_length=200_000)


def bind_session_window(engine):
    engine.on_session_start(S, platform="gui", conversation_id=S, context_length=200_000)


CHILD = r"""
import importlib.util, json, os, sys, time
from pathlib import Path
plugin, db, d = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
spec = importlib.util.spec_from_file_location("hermes_lcm", str(plugin / "__init__.py"),
                                              submodule_search_locations=[str(plugin)])
sys.modules["hermes_lcm"] = importlib.util.module_from_spec(spec)
from hermes_lcm import engine as em
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
em.summarize_with_escalation = lambda **_: ("Synthetic summary preserving the task and tool result.", 1)
S = "s2938"
settings = dict(fresh_tail_count=1, leaf_chunk_tokens=1, incremental_max_depth=0,
                temporal_rollups_enabled=False, embeddings_enabled=False)


def turns(tag, n, t0):
    return [{"role": "user" if i % 2 == 0 else "assistant",
             "content": "[%s %d] distinct text about topic %d." % (tag, i, i), "timestamp": t0 + 10 * i}
            for i in range(n)]


e = LCMEngine(config=LCMConfig(database_path=db, **settings))
e.on_session_start(S, platform="gui", context_length=200_000)
own = turns("own", 24, 1000); host = []
for k in range(0, 24, 4):
    host = host + own[k:k + 4]; e.ingest(host); host = list(e.compress(host))
(d / "ready").write_text("1")
p = 0
while not (d / "exit").exists():
    if (d / ("go%d" % p)).exists():
        host = host + turns("child%d" % p, 2, 70000 + 100 * p)
        e.ingest(host)
        host = list(e.compress(host))
        # Atomic: the parent polls for this file and must never read it half written.
        (d / ("done%d.tmp" % p)).write_text(json.dumps(dict(status=e.last_compression_status)))
        os.replace(d / ("done%d.tmp" % p), d / ("done%d" % p))
        p += 1
    time.sleep(0.02)
e.shutdown()
"""


def child_window(plugin):
    """A live session-id window in another process; returns a function that runs one of its turns."""
    import subprocess, sys as _sys
    from pathlib import Path as _P
    d = _P(db).parent / "child"
    d.mkdir()
    script = d / "child.py"
    script.write_text(CHILD)
    env = {k: v for k, v in __import__("os").environ.items() if not k.startswith(("LCM_", "HERMES_"))}
    # The host stub is on this process's sys.path (CI adds it there, not to PYTHONPATH); the child needs it too.
    env["PYTHONPATH"] = __import__("os").pathsep.join(p for p in _sys.path if p)
    proc = subprocess.Popen([_sys.executable, "-B", str(script), plugin, db, str(d)], cwd=str(d), env=env,
                            stderr=subprocess.PIPE, text=True)
    state = {"p": 0}

    def wait(path):
        for _ in range(3000):
            if path.exists() or proc.poll() is not None:
                break
            time.sleep(0.01)
        assert path.exists(), proc.stderr.read()[-3000:]

    wait(d / "ready")

    def turn():
        before, nodes = digests(), leaves()
        (d / ("go%d" % state["p"])).write_text("1")
        wait(d / ("done%d" % state["p"]))
        result = json.loads((d / ("done%d" % state["p"])).read_text())
        after = digests()
        steps.append(dict(step="child %d" % state["p"], binding=S, status=result["status"], reason="",
                          calls=0, leaves=leaves() - nodes, lost=sum((before - after).values()), extra=0))
        state["p"] += 1

    def stop():
        (d / "exit").write_text("1")
        proc.wait(60)

    return turn, stop


def finish():
    for engine in engines:
        try:
            engine.shutdown()
        except Exception:
            pass
    total = digests()
    print(json.dumps(dict(steps=steps, checks=checks, leaves=leaves(), calls=len(calls),
                          rows=sum(total.values()), duplicates=sum(c - 1 for c in total.values() if c > 1))))
'''

SCENARIOS = {
    # (a) the s1117 shape: the engine that compacted under the session id rebinds itself to the gateway.
    "a_same_engine_rebind": r'''
w = open_engine()
own, _ = seed_session_window(w)
bind_gateway(w)
view = own + turns("gw", 10, 50000)
for p in range(3):
    view = step("gateway %d" % p, w, view) + turns("gwnew%d" % p, 1, 90000 + 100 * p)
''',
    # (a') the session-id window ended cleanly before the gateway bound.
    "a_ended_window": r'''
w = open_engine()
own, _ = seed_session_window(w)
w.on_session_end(S, [])
g = open_engine()
bind_gateway(g)
view = own + turns("gw", 10, 50000)
for p in range(3):
    view = step("gateway %d" % p, g, view) + turns("gwnew%d" % p, 1, 90000 + 100 * p)
''',
    # (a'') the same, with the ended window idle beyond the grace window (the field's days-old window).
    "a_ended_window_idle": r'''
w = open_engine()
own, _ = seed_session_window(w)
w.on_session_end(S, [])
age(S, 601)
g = open_engine()
bind_gateway(g)
view = own + turns("gw", 10, 50000)
for p in range(3):
    view = step("gateway %d" % p, g, view) + turns("gwnew%d" % p, 1, 90000 + 100 * p)
''',
    # (b) a live, active session-id window in the same process: the gateway is refused.
    "b_live_same_process": r'''
w = open_engine()
own, host = seed_session_window(w)
g = open_engine()
bind_gateway(g)
view = own + turns("gw", 10, 50000)
for p in range(3):
    host = step("window turn %d" % p, w, host + turns("wturn%d" % p, 2, 70000 + 100 * p), compress=False)
    view = step("gateway %d" % p, g, view) + turns("gwnew%d" % p, 1, 90000 + 100 * p)
''',
    # (c1) a live pre-upgrade session-id window (base code, no record) in another process, serving turns.
    "c1_cross_process_pre_upgrade": r'''
turn, stop = child_window(inputs["rc1_plugin"])
g = open_engine()
bind_gateway(g)
view = turns("own", 24, 1000) + turns("gw", 10, 50000)
try:
    for p in range(5):
        turn()
        view = step("gateway %d" % p, g, view) + turns("gwnew%d" % p, 1, 90000 + 100 * p)
finally:
    stop()
''',
    # (c2) the same with a candidate-code child (it writes a record).
    "c2_cross_process_candidate": r'''
turn, stop = child_window(inputs["head_plugin"])
g = open_engine()
bind_gateway(g)
view = turns("own", 24, 1000) + turns("gw", 10, 50000)
try:
    for p in range(5):
        turn()
        view = step("gateway %d" % p, g, view) + turns("gwnew%d" % p, 1, 90000 + 100 * p)
finally:
    stop()
''',
    # (d) a returning session-id window after the gateway published and then went idle beyond the grace window.
    "d_return_raw": r'''
w = open_engine()
own, compacted = seed_session_window(w)
bind_gateway(w)
view = own + turns("gw", 10, 50000)
for p in range(2):
    view = step("gateway %d" % p, w, view) + turns("gwnew%d" % p, 1, 90000 + 100 * p)
age(G, 601)
back = open_engine()
bind_session_window(back)
host = list(own)
for p in range(2):
    host = step("returning %d" % p, back, host + turns("back%d" % p, 2, 120000 + 100 * p))
''',
    "d_return_compacted": r'''
w = open_engine()
own, compacted = seed_session_window(w)
bind_gateway(w)
view = own + turns("gw", 10, 50000)
for p in range(2):
    view = step("gateway %d" % p, w, view) + turns("gwnew%d" % p, 1, 90000 + 100 * p)
age(G, 601)
back = open_engine()
bind_session_window(back)
host = list(compacted)
for p in range(2):
    host = step("returning %d" % p, back, host + turns("back%d" % p, 2, 120000 + 100 * p))
''',
    "d_return_restart_twice": r'''
w = open_engine()
own, compacted = seed_session_window(w)
bind_gateway(w)
view = own + turns("gw", 10, 50000)
for p in range(2):
    view = step("gateway %d" % p, w, view) + turns("gwnew%d" % p, 1, 90000 + 100 * p)
age(G, 601)
host = list(compacted)
for r in range(2):
    back = open_engine()
    bind_session_window(back)
    for p in range(2):
        host = step("returning r%d p%d" % (r, p), back, host + turns("back%d%d" % (r, p), 2, 120000 + 1000 * r + 100 * p))
    back.shutdown()
''',
    # (e) both windows serve turns within the grace window: no adoption either way, no flip.
    "e_both_active": r'''
w = open_engine()
own, host = seed_session_window(w)
g = open_engine()
bind_gateway(g)
view = own + turns("gw", 10, 50000)
for p in range(4):
    host = step("window %d" % p, w, host + turns("wturn%d" % p, 2, 70000 + 100 * p))
    view = step("gateway %d" % p, g, view) + turns("gwnew%d" % p, 1, 90000 + 100 * p)
''',
    # (g) with #3216: the session-id window published, then stored rows no summary covers; the gateway binds. The
    # takeover stops at the covered prefix and #3216 covers the rest before the gateway frontier passes it. In the
    # second cell the host view omits the stored prefix: both arms store the same copies of the overlap (the two-window
    # replay copies of the v0.30.5 known issue), so the grid holds the candidate to the base's count, never more.
    "g_3216_uncovered_tail_full_replay": r'''
w = open_engine()
w.on_session_start(S, platform="gui", context_length=200_000)
own = turns("own", 16, 1000); host = []
for k in range(0, 8, 4):
    host = host + own[k:k + 4]; w.ingest(host); host = list(w.compress(host))
w.ingest(host + own[8:])
bind_gateway(w)
view = own + turns("gw", 10, 50000)
for p in range(3):
    view = step("gateway %d" % p, w, view) + turns("gwnew%d" % p, 1, 90000 + 100 * p)
    checks.append(uncovered(G))
''',
    "g_3216_uncovered_tail_absent_prefix": r'''
w = open_engine()
w.on_session_start(S, platform="gui", context_length=200_000)
own = turns("own", 16, 1000); host = []
for k in range(0, 8, 4):
    host = host + own[k:k + 4]; w.ingest(host); host = list(w.compress(host))
w.ingest(host + own[8:])
bind_gateway(w)
view = own[11:] + turns("gw", 10, 50000)
for p in range(3):
    view = step("gateway %d" % p, w, view) + turns("gwnew%d" % p, 1, 90000 + 100 * p)
    checks.append(uncovered(G))
''',
    # (e2) the grace edge: a gateway that served 599 s ago keeps the session; at 601 s the window takes it back.
    "e_grace_edges": r'''
w = open_engine()
own, compacted = seed_session_window(w)
bind_gateway(w)
view = own + turns("gw", 10, 50000)
view = step("gateway", w, view)
back = open_engine()
bind_session_window(back)
age(G, 599)
host = step("returning at 599 s", back, list(compacted) + turns("back0", 2, 120000))
age(G, 2)
host = step("returning at 601 s", back, host + turns("back1", 2, 120100))
''',
}


def _run(tree, host_root, tmp_path, name, arm, inputs):
    directory = tmp_path / f"{name}-{arm}"
    directory.mkdir()
    spec = directory / "inputs.json"
    spec.write_text(json.dumps(inputs))
    return run_old(tree, directory, host_root, PRELUDE + SCENARIOS[name] + "\nfinish()\n", data=str(spec))


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_candidate_progress_at_least_base(old_tree, host_root, tmp_path, name):
    rc1 = old_tree("v0.31.1-base", BASE)
    head = Path(__file__).resolve().parents[2]
    inputs = dict(rc1_plugin=str(rc1), head_plugin=str(head))
    base = _run(rc1, host_root, tmp_path, name, "rc1", inputs)
    cand = _run(head, host_root, tmp_path, name, "candidate", inputs)
    print(name, "rc1", base)
    print(name, "candidate", cand)
    out = os.environ.get("GRID2938_OUT")
    if out:
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / f"{name}.json").write_text(json.dumps(dict(rc1=base, candidate=cand), indent=1))
    assert not any(s["lost"] for s in base["steps"] + cand["steps"]), (base, cand)
    assert cand["leaves"] >= base["leaves"], (base, cand)
    assert cand["duplicates"] <= base["duplicates"], (base, cand)
    # Copies a step stores beyond its new turns: never more than the base's (the two-live-windows copies in b, c and e
    # are v0.30.5's disclosed known issue), and none at all where only one window is active.
    assert sum(s["extra"] for s in cand["steps"]) <= sum(s["extra"] for s in base["steps"]), (base, cand)
    if name.startswith(("a_same", "a_ended_window_idle", "d_")):
        assert not any(s["extra"] for s in cand["steps"]), cand
        assert all(s["status"] == "compacted" for s in cand["steps"]), cand
    gateway = [s for s in cand["steps"] if s["binding"].startswith("agent:")]
    if name.startswith(("b_", "c", "e_both")):
        # A live window keeps the session: the gateway never adopts from it and publishes nothing.
        assert all(s["status"] == "error" and s["reason"] == "session_owned_by_other_window" for s in gateway), cand
        assert not any(s["leaves"] for s in gateway), cand
    # No candidate step leaves a frontier past a row no summary of the session covers (I14). The base arm is recorded,
    # not held to it: v0.31.1-rc1 lacks #3216, so its gateway frontier can pass skipped rows (#1250).
    assert not any(cand.get("checks", [])), cand
    if name.startswith("g_3216"):
        assert all(s["status"] == "compacted" for s in cand["steps"]), cand
    if name == "b_live_same_process":
        assert [s["calls"] for s in gateway] == [1, 0, 0], cand
    if name == "e_grace_edges":
        at_599, at_601 = cand["steps"][-2:]
        assert at_599["status"] == "error" and at_599["reason"] == "session_owned_by_other_window", cand
        assert at_601["status"] == "compacted" and at_601["leaves"] >= 1, cand
