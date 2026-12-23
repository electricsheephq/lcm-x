"""#2243: the opt-in event recorder records host calls without changing what the engine stores, returns or logs."""

import contextlib
import copy
import gc
import hashlib
import importlib
import itertools
import json
import logging
import math
import os
import shutil
import sqlite3
import stat
import statistics
import subprocess
import sys
import textwrap
import threading
import time
import traceback
import uuid
from collections import deque
from pathlib import Path

import pytest

from tests import recorder_replay as replay_module
from tests.recorder_replay import FakeCtx, HostModules, Replayer, compare_stores, load_plugin, replay, scrub, store_rows, \
    stand_in_error, unload_plugin, write_state_db
from tests.timing_helpers import earlier_heap_frozen

REPO = Path(__file__).resolve().parents[1]
SLOT = "_lcm_recorder_process"
needs312 = pytest.mark.skipif(sys.version_info < (3, 12), reason="sys.monitoring needs Python 3.12 or newer")
FROZEN = 1_800_000_000.0
SECRET = "sk-recorder-secret-0123456789"
SECRET_HOST = "https://secret-host.recorder.invalid"
# Columns stamped by SQLite's clock, which freezing Python's clock does not freeze (833d9a77).
SQL_CLOCK_COLUMNS = frozenset({
    "lcm_lifecycle_state.updated_at", "lcm_rollup_invalidations.created_at", "lcm_assertion_sources.processed_at",
    "lcm_assertions.created_at", "lcm_assertion_relations.created_at", "lcm_assertion_sources.invalidated_at",
    "lcm_migration_state.completed_at", "lcm_query_corpus_state.changed_at", "lcm_query_views.updated_at"})


def _recorder():
    holder = sys.modules.get(SLOT)
    return getattr(holder, "recorder", None)


class Lab:
    """One plugin load per call against a Hermes-like home: state.db rows, task-local context, a fake ctx."""

    def __init__(self, tmp_path, monkeypatch):
        self.tmp, self.mp = tmp_path, monkeypatch
        self.modules, self.engines = [], []
        for key in [k for k in os.environ if k.startswith("LCM_")]:
            monkeypatch.delenv(key)
        for key, value in {"LCM_EMBEDDINGS_ENABLED": "false", "LCM_ENABLE_SLASH_COMMAND": "1",
                           "LCM_FRESH_TAIL_COUNT": "2", "LCM_LEAF_CHUNK_TOKENS": "64",
                           "LCM_TEMPORAL_ROLLUPS_ENABLED": "false",
                           # The startup FTS deep scan runs on a daemon thread behind a 50 ms lock claim, so whether
                           # it re-stamps fts_integrity_checked_at:* differs between legs under load. It is clock-driven
                           # and outside any root (declared gaps in docs/recorder.md), so the lab never runs it.
                           "LCM_FTS_INTEGRITY_CHECK_INTERVAL_HOURS": "-1"}.items():
            monkeypatch.setenv(key, value)
        self.host = HostModules(tmp_path / "home").__enter__()

    def home(self, name="home"):
        home = self.tmp / name
        home.mkdir(parents=True, exist_ok=True)
        write_state_db(home / "state.db", [])
        return home

    def load(self, home, *, record=True, ctx=None, summary=None):
        self.host.home = Path(home)
        self.mp.setenv("LCM_RECORDER_ENABLED", "1" if record else "0")
        self.mp.setenv("LCM_RECORDER_DIR", str(Path(home) / "lcm-recorder"))
        module = load_plugin(REPO, prefix="hermes_lcm_rec")
        self.modules.append(module)
        prepare(module, summary)
        ctx = ctx or FakeCtx()
        module.register(ctx)
        self.engines.append(ctx.offered)
        return module, ctx

    def stop(self):
        rec = _recorder()
        if rec is not None:
            rec.writer.drain(10)
            importlib.import_module(self.modules[-1].__name__ + ".recorder").reset_for_tests()
        return rec

    def close(self):
        for engine in self.engines:
            try:
                engine.shutdown()
            except Exception:
                pass
        if self.modules:
            self.stop()
        for module in self.modules:
            unload_plugin(module)
        self.host.__exit__()


def prepare(module, summary=None):
    tokens = importlib.import_module(module.__name__ + ".tokens")
    tokens._get_encoder = lambda: None
    tokens._count_tokens_cached.cache_clear()
    escalation = importlib.import_module(module.__name__ + ".escalation")
    escalation._call_llm_for_summary = summary or (
        lambda prompt, max_tokens, **kw: f"Earlier turns retained ({hashlib.sha256(prompt.encode()).hexdigest()[:8]}). "
                                         "Expand for details about: ledgers")


@pytest.fixture
def lab(tmp_path, monkeypatch):
    lab = Lab(tmp_path, monkeypatch)
    yield lab
    lab.close()


class Agent:
    """A host agent frame: Hermes calls the engine and the hooks from inside its methods."""

    def __init__(self, session_id, parent="", **markers):
        self.session_id, self._parent_session_id = session_id, parent
        for name, value in markers.items():
            setattr(self, name, value)

    def call(self, fn, *args, **kwargs):
        return fn(*args, **kwargs)


def _clone(message):
    if isinstance(message, dict):
        return {k: _clone(v) if isinstance(v, (dict, list)) else v for k, v in message.items()}
    if isinstance(message, list):
        return [_clone(v) if isinstance(v, (dict, list)) else v for v in message]
    return message


PROSE = ("I will inspect the next ledger record and compare its details with the earlier evidence. "
         "The result should tell us which step to take next and which facts still need checking. ")


def turn(history, n):
    history.extend([
        {"role": "user", "content": f"question {n} about the ledger: " + PROSE * 3},
        {"role": "assistant", "content": f"checking {n}: " + PROSE, "tool_calls": [
            {"id": f"c{n}", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": f"c{n}", "content": f"ledger line {n}: balance {n * 7}. " + PROSE * 8},
        {"role": "assistant", "content": f"answer {n}: balance {n * 7}. " + PROSE * 2},
    ])


def state_row(home, sid, source="cli", parent=None, end_reason=None):
    write_state_db(Path(home) / "state.db", [(sid, source, parent, FROZEN, None, end_reason, None)])


def scenario(lab, module, ctx, home):
    """Every root the record-only test drives: two sessions, growth, adopted and refused compress, end, rebind,
    a clone, hooks, a tool, /lcm and on_turn_complete. Returns what each root returned."""
    proto, out = ctx.offered, []
    post, pre = ctx.hooks["post_llm_call"][0], ctx.hooks["pre_llm_call"][0]
    a = Agent("s1")
    out.append(a.call(proto.update_model, model="m1", context_length=200_000, base_url=SECRET_HOST, api_key=SECRET))
    out.append(a.call(proto.on_session_start, "s1", platform="cli", conversation_id="c1", context_length=200_000))
    state_row(home, "s1")  # Hermes creates the row on first use, after on_session_start
    history = []
    for n in range(1, 4):
        turn(history, n)
        out.append(a.call(pre, session_id="s1", turn_id=f"t{n}", user_message=history[-4]["content"],
                          conversation_history=list(history), platform="cli", sender_id=""))
        out.append(a.call(post, session_id="s1", platform="cli", conversation_history=list(history)))
    history[1]["tool_calls"][0]["function"]["arguments"] = '{"cmd": "ls"}'  # nested host edit after a root
    history[0]["content"] = "  " + history[0]["content"] + " "  # in-place edge-whitespace rewrite
    turn(history, 4)
    out.append(a.call(post, session_id="s1", platform="cli", conversation_history=list(history)))
    out.append(a.call(proto.on_turn_complete, [_clone(m) for m in history], usage={"prompt_tokens": 900}))
    proto.threshold_tokens = 5_000  # host-written between roots
    proto.compression_count = 3
    out.append(a.call(proto.should_compress, 6_000))
    lab.mp.setenv("LCM_SENDER_CAPTURE", "1")
    out.append(a.call(ctx.tools["lcm_grep"], {"query": "ledger"}))
    lab.host.context.update({"HERMES_SESSION_ID": "s1", "HERMES_SESSION_KEY": "c1"})
    out.append(a.call(ctx.commands["lcm"], "status"))
    lab.host.context.clear()
    out.append(a.call(ctx.sections["lcm-x"], {"session_id": "s1"}))
    compressed = a.call(proto.compress, list(history), current_tokens=1_000_000, force=True)
    out.append(compressed)
    out.append(a.call(proto.on_session_start, "s1b", platform="cli", conversation_id="c1",
                      boundary_reason="compression", old_session_id="s1"))
    state_row(home, "s1", end_reason="compression")
    state_row(home, "s1b", parent="s1")
    history = list(compressed)
    turn(history, 5)
    out.append(a.call(post, session_id="s1b", platform="cli", conversation_history=list(history)))
    out.append(a.call(proto.compress, list(history), current_tokens=1_000_000, force=True))
    out.append(a.call(proto.record_rejected_compaction))  # the host refused the result
    out.append(a.call(proto._automatic_compression_blocked))
    out.append(a.call(proto._compression_block_reason))
    child = a.call(proto.clone_for_agent)
    lab.engines.append(child)
    b = Agent("s2")
    out.append(b.call(child.bind_session_state, object(), "s2"))
    out.append(b.call(child.on_session_start, "s2", platform="cli", conversation_id="c2", context_length=200_000))
    state_row(home, "s2")
    other = []
    turn(other, 1)
    out.append(b.call(post, session_id="s2", platform="cli", conversation_history=list(other),
                      context_compressor=child))
    out.append(b.call(ctx.hooks["subagent_start"][0], child_session_id="hooked", parent_session_id="s2",
                      child_subagent_id="sa-9", child_role="leaf"))
    hooked = Agent("hooked")
    view = [{"role": "user", "content": "Inspect the ledger."}, {"role": "assistant", "content": "balance 42"}]
    out.append(hooked.call(post, session_id="hooked", platform="cli", conversation_history=view))
    out.append(b.call(ctx.hooks["subagent_stop"][0], child_session_id="hooked", parent_session_id="s2"))
    out.append(a.call(proto.on_session_end, "s1b", list(history)))
    rebound = a.call(proto.clone_for_agent)
    lab.engines.append(rebound)
    other_home = lab.home("other-profile")
    out.append(Agent("p2").call(rebound.on_session_start, "p2", platform="cli", hermes_home=str(other_home)))
    out.append(Agent("p2").call(rebound.get_status))  # bound to another db: not recorded
    out.append(b.call(child.shutdown))
    return out


def normalize(value):
    if isinstance(value, list):
        return [normalize(v) for v in value]
    if isinstance(value, dict):
        return {k: normalize(v) for k, v in value.items() if not str(k).endswith("_ms")}
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return type(value).__name__


def prepared_home(lab, name="prepared"):
    """A home whose lcm.db (and its ledger salt) exists before the recording starts."""
    home = lab.home(name)
    module, ctx = lab.load(home, record=False)
    ctx.offered.on_session_start("prep", platform="cli", context_length=200_000)
    history = []
    turn(history, 0)
    ctx.hooks["post_llm_call"][0](session_id="prep", platform="cli", conversation_history=history)
    ctx.offered.shutdown()
    return home


def copy_home(src, dst):
    shutil.copytree(src, dst)
    return dst


def run_scenario(lab, home, *, record):
    lab.mp.setattr(time, "time", lambda: FROZEN)
    module, ctx = lab.load(home, record=record)
    out = scenario(lab, module, ctx, home)
    status = normalize(ctx.offered.get_status())
    ctx.offered.shutdown()
    rec = lab.stop() if record else None
    lab.mp.undo_time = None
    return module, ctx, out, status, rec


@pytest.fixture
def recorded(lab):
    base = prepared_home(lab)
    home = copy_home(base, lab.tmp / "on")
    module, ctx, out, status, rec = run_scenario(lab, home, record=True)
    return {"base": base, "home": home, "module": module, "ctx": ctx, "out": out, "status": status, "rec": rec,
            "proc": rec.proc, "reader": importlib.import_module(module.__name__ + ".recorder_read")}


# -- flag off, versions, tool ids, installs --------------------------------------------------------------

_OFF_SCRIPT = textwrap.dedent("""
    import json, os, sys
    from pathlib import Path
    from tests.recorder_replay import FakeCtx, HostModules, load_plugin
    home = Path(sys.argv[1])
    tools = [sys.monitoring.get_tool(i) for i in (3, 4)] if hasattr(sys, "monitoring") else None
    with HostModules(home):
        module = load_plugin(Path.cwd())
        ctx = FakeCtx()
        before = set(vars(ctx))
        module.register(ctx)
        ctx.offered.shutdown()
    print(json.dumps({
        "modules": sorted(k for k in sys.modules if k.endswith(".recorder") or k.endswith(".recorder_read")
                          or k == "_lcm_recorder_process"),
        "ctx_attrs": sorted(set(vars(ctx)) - before - {"offered"}),
        "dir": (home / "lcm-recorder").exists(),
        "tools": [tools, [sys.monitoring.get_tool(i) for i in (3, 4)] if hasattr(sys, "monitoring") else None]}))
""")


def test_flag_off_installs_nothing_in_a_fresh_process(tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith("LCM_")}
    env.update(LCM_EMBEDDINGS_ENABLED="false", LCM_RECORDER_DIR=str(tmp_path / "home" / "lcm-recorder"))
    (tmp_path / "home").mkdir()
    done = subprocess.run([sys.executable, "-c", _OFF_SCRIPT, str(tmp_path / "home")], cwd=REPO, env=env,
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    result = json.loads(done.stdout.strip().splitlines()[-1])
    assert result["modules"] == []
    assert result["ctx_attrs"] == []
    assert result["dir"] is False
    assert result["tools"][0] == result["tools"][1]


def test_python_below_312_with_the_flag_on_installs_nothing(lab, caplog, monkeypatch):
    home = lab.home()
    module = load_plugin(REPO, prefix="hermes_lcm_rec")
    lab.modules.append(module)
    recorder = importlib.import_module(module.__name__ + ".recorder")
    monkeypatch.setattr(recorder, "_MIN_PYTHON", (99, 0))
    monkeypatch.setattr(recorder, "_MIN_PYTHON", (3, 12) if sys.version_info < (3, 12) else (99, 0))
    caplog.set_level(logging.WARNING)
    lab.host.home = home
    monkeypatch.setenv("LCM_RECORDER_ENABLED", "1")
    ctx = FakeCtx()
    module.register(ctx)
    lab.engines.append(ctx.offered)
    warnings = [r for r in caplog.records if "needs Python 3.12" in r.getMessage()]
    assert len(warnings) == 1
    assert _recorder() is None
    assert "register_hook" not in vars(ctx)
    assert not (home / "lcm-recorder").exists()


@needs312
def test_tool_id_three_taken_uses_four_and_both_taken_installs_nothing(lab, caplog):
    mon = sys.monitoring
    mon.use_tool_id(3, "someone-else")
    try:
        lab.load(lab.home("a"))
        assert _recorder().tool == 4 and mon.get_tool(4) == "lcm-recorder"
        lab.stop()
        mon.use_tool_id(4, "another")
        caplog.set_level(logging.WARNING)
        module, ctx = lab.load(lab.home("b"))
        assert _recorder() is None
        assert len([r for r in caplog.records if "tool ids 3 and 4" in r.getMessage()]) == 1
        assert "register_hook" not in vars(ctx)
    finally:
        for tool in (3, 4):
            if mon.get_tool(tool) in ("someone-else", "another"):
                mon.free_tool_id(tool)


@needs312
def test_second_install_shares_one_tool_id_and_process_directory(lab):
    home = lab.home()
    _module, ctx1 = lab.load(home)
    rec = _recorder()
    _module, ctx2 = lab.load(home)
    assert _recorder() is rec
    assert [sys.monitoring.get_tool(i) for i in (3, 4)].count("lcm-recorder") == 1
    for ctx in (ctx1, ctx2):
        ctx.offered.on_session_start("s", platform="cli")
    rec.writer.drain(5)
    assert len(list((home / "lcm-recorder" / "proc").iterdir())) == 1
    reader = importlib.import_module(lab.modules[-1].__name__ + ".recorder_read")
    reading = reader.read(rec.proc)
    engines = {e["engine"] for e in reading["roots"] if e["name"] == "on_session_start"}
    assert len(engines) == 2, ([(e.get("kind"), e.get("name"), e.get("engine")) for e in reading["events"]],
                               rec.counters, rec.first_cause)


# -- record-only -----------------------------------------------------------------------------------------

@needs312
def test_record_only_flag_on_and_off_store_and_return_the_same(lab):
    """Both runs use one home path in turn (rows carry it) and the same uuid4 sequence (engine.py:921)."""
    base, run = prepared_home(lab), lab.tmp / "run"
    results = {}
    for name, record in (("off", False), ("on", True)):
        ids = itertools.count(1)
        lab.mp.setattr(uuid, "uuid4", lambda: uuid.UUID(int=next(ids)))
        results[name] = run_scenario(lab, copy_home(base, run), record=record)
        gc.collect()
        run.rename(lab.tmp / name)
    (_m, _c, out_off, status_off, _), (_m, _c, out_on, status_on, rec) = results["off"], results["on"]
    assert normalize(out_on) == normalize(out_off)
    assert json.dumps(scrub(status_on)) == json.dumps(scrub(status_off))
    off = store_rows(lab.tmp / "off" / "lcm.db", excluded_columns=SQL_CLOCK_COLUMNS, excluded_prefixes=())
    on = store_rows(lab.tmp / "on" / "lcm.db", excluded_columns=SQL_CLOCK_COLUMNS, excluded_prefixes=())
    assert set(off) == set(on)
    assert {t for t in off if off[t] != on[t]} == set()
    assert rec.counters["recorder.failed"] == 0
    assert rec.first_cause is None, rec.first_cause
    assert rec.counters["recorder.foreign_path"] >= 1


@needs312
def test_frame_neutrality(lab):
    home = lab.home()
    depths = {}
    for record in (False, True):
        module, ctx = lab.load(home, record=record)
        engine = ctx.offered
        engine_module = importlib.import_module(module.__name__ + ".engine")
        seen = []
        original = engine_module.LCMEngine.get_status

        def probe(self):
            seen.append((len(traceback.extract_stack()), self._in_process_auxiliary_session_id_from_stack(),
                         self._in_process_parent_session_id({}, "child")))
            return original(self)
        engine_module.LCMEngine.get_status = probe
        try:
            aux = Agent("child", parent="s1", _subagent_id="sa-1", _delegate_depth=1)
            engine._auxiliary_session_ids.add("child")
            aux.call(engine.get_status)
        finally:
            engine_module.LCMEngine.get_status = original
        depths[record] = seen
        lab.stop()
    assert depths[True] == depths[False]


# -- round trip, replay smoke, negative controls --------------------------------------------------------

@needs312
def test_round_trip_rebuilds_every_view_and_compress_result(recorded):
    reading = recorded["reader"].read(recorded["proc"])
    assert reading["cause"] == "end" and reading["end_state"] == "ended without exit"
    roots = [e for e in reading["roots"] if e["kind"] in ("engine", "hook")]
    compress = [e for e in roots if e["name"] == "compress"]
    assert len(compress) == 2
    out = recorded["out"]
    canon = lambda v: json.dumps(v, sort_keys=True).encode()  # noqa: E731
    assert canon(compress[0]["result"].messages) == canon(out[next(i for i, v in enumerate(out)
                                                                    if isinstance(v, list) and v)])
    posts = [e for e in roots if e["name"] == "post_llm_call"]
    assert [len(e["args"]["kwargs"]["conversation_history"].messages) for e in posts][:4] == [4, 8, 12, 16]
    assert all(c["parent_seq"] == compress[0]["seq_enter"] for c in compress[0]["children"])
    assert any(c["kind"] == "summary" for c in compress[0]["children"]), (
        [(c["kind"], c["name"]) for c in compress[0]["children"]], compress[0].get("compression"),
        [(e["kind"], e["name"], e["thread"]) for e in reading["roots"] if e["kind"] == "bg"])


def _replay(recorded, tmp_path, name, mutate=None, checkpoint=None):
    """Replay at the recorded home path (rows carry it): the recording moves aside, each replay home moves after."""
    if "at" not in recorded:
        at, moved = recorded["home"], recorded["home"].with_name(recorded["home"].name + "-recorded")
        at.rename(moved)
        recorded.update(at=at, home=moved, proc=moved / recorded["proc"].relative_to(at))
    rep = replay(recorded["proc"], plugin_root=REPO, workdir=tmp_path / name, mutate=mutate, checkpoint=checkpoint,
                 prepare=lambda module: prepare(module, lambda *a, **k: "replay must serve recorded attempts"),
                 home=recorded["at"])
    reference = recorded["home"] / "lcm.db" if checkpoint is None else (
        recorded["proc"] / "checkpoint" / str(checkpoint) / "lcm.db")
    diffs = compare_stores(reference, rep.store, excluded_columns=SQL_CLOCK_COLUMNS,
                           excluded_sessions=rep.excluded_sessions)
    gc.collect()
    recorded["at"].rename(tmp_path / f"{name}-home")
    return rep, diffs


def _drop(predicate):
    def mutate(recording, reader):
        target = next(e for e in recording["events"] if predicate(e))
        recording["events"].remove(target)
        for event in recording["events"]:
            if target in event.get("children", ()):
                event["children"].remove(target)
    return mutate


def _drop_child(predicate):
    def mutate(recording, reader):
        for event in recording["events"]:
            child = next((c for c in event.get("children", ()) if predicate(c)), None)
            if child is not None:
                event["children"].remove(child)
                recording["events"].remove(child)
                return
        raise AssertionError("no such child")
    return mutate


def _break_link(recording, reader):
    for event in recording["roots"]:
        view = (event.get("args") or {}).get("kwargs", {}).get("conversation_history")
        if isinstance(view, reader.ViewValue) and any(op[0] == "e" for op in view.ops):
            i = next(i for i, op in enumerate(view.ops) if op[0] == "e" and view.messages[i]["role"] == "user")
            view.ops[i] = ("n", 10_000_000, None)
            return
    raise AssertionError("no in-place edit recorded")


@needs312
def test_replay_smoke_matches_and_negative_controls_fail(recorded, tmp_path, lab):
    lab.mp.setattr(time, "time", lambda: FROZEN)
    rep, diffs = _replay(recorded, tmp_path, "clean")
    (tmp_path / "replay-diffs.txt").write_text(repr((rep.misses, rep.served,
        [(d[0], d[1], d[2], str(d[3]), str(d[4])) for d in rep.diffs],
        {t: (len(a or []), len(b or []), [r for r in (a or []) if r not in (b or [])],
             [r for r in (b or []) if r not in (a or [])]) for t, (a, b) in diffs.items()})))
    assert rep.diffs == [] and diffs == {} and rep.misses == 0, (
        [(d[0], d[1], d[2], str(d[3])[:300], str(d[4])[:300]) for d in rep.diffs],
        {t: (len(a or []), len(b or []), [r for r in (a or []) if r not in (b or [])][:2],
             [r for r in (b or []) if r not in (a or [])][:2]) for t, (a, b) in diffs.items()}, rep.misses)
    assert rep.compared > 20 and rep.served >= 1
    controls = {
        "summary": _drop_child(lambda c: c.get("kind") == "summary"),
        "in_place_link": _break_link,
        "threshold": _drop(lambda e: e.get("kind") == "attrs" and "threshold_tokens" in e["values"]),
        "subagent_start": _drop(lambda e: e.get("name") == "subagent_start"),
        "rejected": _drop(lambda e: e.get("name") == "record_rejected_compaction"),
    }
    for name, mutate in controls.items():
        rep, diffs = _replay(recorded, tmp_path, name, mutate)
        assert rep.diffs or diffs or rep.misses, f"negative control {name} did not fail"


# -- views ------------------------------------------------------------------------------------------------

@needs312
def test_views_edits_aliasing_clones_and_watched_rows(recorded):
    reading = recorded["reader"].read(recorded["proc"])
    posts = [e for e in reading["roots"] if e["name"] == "post_llm_call"]
    fourth = posts[3]["args"]["kwargs"]["conversation_history"]
    ops = [op[0] for op in fourth.ops]
    assert ops[0] == "e" and ops[1] == "e" and ops[2:12].count("s") == 10
    assert fourth.messages[1]["tool_calls"][0]["function"]["arguments"] == '{"cmd": "ls"}'
    turn_complete = next(e for e in reading["roots"] if e["name"] == "on_turn_complete")
    assert {op[0] for op in turn_complete["args"]["messages"].ops} == {"c"}


@needs312
def test_aliasing_and_watched_row_keeps_its_token(lab):
    module, ctx = lab.load(lab.home())
    engine = ctx.offered
    engine.on_session_start("s", platform="cli")
    rec = _recorder()
    row = {"role": "user", "content": "watched"}
    engine.__dict__["_host_rewrite_watch"] = {1: (None, "watched", [row])}
    engine.on_turn_complete([row, row])
    for n in range(3):
        engine.on_turn_complete([{"role": "user", "content": f"other {n}"}])
    row["content"] = "watched, edited"
    engine.on_turn_complete([row])
    rec.writer.drain(5)
    reader = importlib.import_module(module.__name__ + ".recorder_read")
    views = [e["args"]["messages"] for e in reader.read(rec.proc)["roots"] if e["name"] == "on_turn_complete"]
    first, last = views[0].ops, views[-1].ops
    assert first[0][1] == first[1][1] and first[1][0] == "s"  # aliasing: one token twice
    assert last[0][0] == "e" and last[0][1] == first[0][1]


# -- identity, nesting, threads ---------------------------------------------------------------------------

@needs312
def test_identity_nesting_threads_and_engine_gone(lab):
    module, ctx = lab.load(lab.home())
    proto, rec = ctx.offered, _recorder()
    proto.on_session_start("s", platform="cli")
    proto.should_compress_info(10) if hasattr(proto, "should_compress_info") else None
    clones = [proto.clone_for_agent() for _ in range(2)]
    barrier = threading.Barrier(2)

    def work(engine, sid):
        barrier.wait()
        engine.on_session_start(sid, platform="cli")
        engine.get_status()
    threads = [threading.Thread(target=work, args=(c, f"t{i}"), name="hermes-hook-x") for i, c in enumerate(clones)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    del clones, threads
    gc.collect()
    rec.writer.drain(5)
    reader = importlib.import_module(module.__name__ + ".recorder_read")
    reading = reader.read(rec.proc)
    roots = reading["roots"]
    clone_tokens = [e["result"].value for e in roots if e["name"] == "clone_for_agent"]
    starts = [e for e in roots if e["name"] == "on_session_start" and e["engine"] in clone_tokens]
    assert {e["engine"] for e in starts} == set(clone_tokens)
    assert len({e["thread_token"] for e in starts}) == 2 and len({e["thread"] for e in starts}) == 1
    gone = {e["engine"] for e in reading["events"] if e["kind"] == "engine_gone"}
    assert set(clone_tokens) <= gone
    info = [e for e in roots if e["name"] == "should_compress_info"]
    assert all(c["name"] == "should_compress" for c in info[0]["children"]) if info else True
    seqs = sorted(s for e in reading["events"] for s in ((e["seq"],) if "seq" in e else (e["seq_enter"], e["seq_exit"])))
    assert seqs == list(range(1, len(seqs) + 1))


@needs312
def test_summary_attempt_without_an_open_root_is_a_bg_root(lab):
    module, ctx = lab.load(lab.home())
    escalation = importlib.import_module(module.__name__ + ".escalation")
    thread = threading.Thread(target=lambda: escalation._invoke_summary_attempt("prompt", 10, model="m"))
    thread.start()
    thread.join()
    rec = _recorder()
    rec.writer.drain(5)
    roots = importlib.import_module(module.__name__ + ".recorder_read").read(rec.proc)["roots"]
    bg = [e for e in roots if e["kind"] == "bg"]
    assert len(bg) == 1 and bg[0]["thread"] != threading.current_thread().name and bg[0]["parent_seq"] is None


@needs312
def test_two_tools_sharing_one_code_object_keep_their_names(recorded, lab):
    module, ctx = lab.load(lab.home("tools"))
    ctx.tools["lcm_grep"]({"query": "x"})
    ctx.tools["lcm_status"]({})
    rec = _recorder()
    assert ctx.tools["lcm_grep"].__code__ is ctx.tools["lcm_status"].__code__
    rec.writer.drain(5)
    roots = importlib.import_module(module.__name__ + ".recorder_read").read(rec.proc)["roots"]
    assert [e["name"] for e in roots if e["kind"] == "tool"] == ["lcm_grep", "lcm_status"]


# -- arguments, summaries, state captures ------------------------------------------------------------------

@needs312
def test_a_raising_compress_is_recorded_and_reaches_the_host_unchanged(lab):
    module, ctx = lab.load(lab.home())
    rec, engine = _recorder(), ctx.offered
    engine.on_session_start("s1", platform="cli", conversation_id="c1")
    engine._compaction_gate = None  # compress raises TypeError inside its own frame
    with pytest.raises(TypeError, match="context manager") as raised:
        engine.compress([{"role": "user", "content": "x"}])
    rec.writer.drain(5)
    reader = importlib.import_module(module.__name__ + ".recorder_read")
    root = next(e for e in reader.read(rec.proc)["roots"] if e["name"] == "compress")
    assert root["status"] == "raise" and root["exception"]["type"] == "TypeError"
    assert root["exception"]["sha256"] == hashlib.sha256(str(raised.value).encode()).hexdigest()
    assert rec.counters["recorder.failed"] == 0


@needs312
def test_session_carry_over_hermes_calls_is_a_root(lab):
    """Hermes calls carry_over_new_session_context on the engine at a session switch (bench pin run_agent.py:375)."""
    module, ctx = lab.load(lab.home())
    rec, engine = _recorder(), ctx.offered
    engine.on_session_start("s1", platform="cli", conversation_id="c1")
    moved = engine.carry_over_new_session_context("s1", "s2")
    rec.writer.drain(5)
    reader = importlib.import_module(module.__name__ + ".recorder_read")
    roots = [e for e in reader.read(rec.proc)["roots"] if e["name"] == "carry_over_new_session_context"]
    assert len(roots) == 1 and roots[0]["result"] == moved


@needs312
def test_arguments_are_parameters_only(recorded):
    reading = recorded["reader"].read(recorded["proc"])
    compress = next(e for e in reading["roots"] if e["name"] == "compress")
    assert set(compress["args"]) == {"self", "messages", "args", "kwargs"}
    bind = next(e for e in reading["roots"] if e["name"] == "bind_session_state")
    assert bind["args"]["session_db"] == recorded["reader"].Ref("set", True)
    assert not reading["status"]["marks"] or not any(m.get("unsupported") for m in reading["status"]["marks"].values())


@needs312
def test_the_host_store_handles_are_recorded_as_set_only(lab):
    module, ctx = lab.load(lab.home())
    rec, engine = _recorder(), ctx.offered
    engine.bind_session_state(session_id="s1", persistence=object())
    rec.writer.drain(5)
    reader = importlib.import_module(module.__name__ + ".recorder_read")
    reading = reader.read(rec.proc)
    bind = next(e for e in reading["roots"] if e["name"] == "bind_session_state")
    assert bind["args"]["persistence"] == reader.Ref("set", True)
    assert bind["args"]["session_db"] == reader.Ref("set", False)
    assert not reading["status"]["marks"] or not any(m.get("unsupported") for m in reading["status"]["marks"].values())


@needs312
def test_summary_attempt_fields_and_classifier_parity(lab):
    class Overloaded(Exception):
        status = 429

        def __init__(self):
            super().__init__("Error code: 400 - context length exceeded")
            self.status_code = 400
            self.body = {"error": "context_length_exceeded"}

    def summary(prompt, max_tokens, **kw):
        raise Overloaded()
    module, ctx = lab.load(lab.home(), summary=summary)
    escalation = importlib.import_module(module.__name__ + ".escalation")
    attempt = escalation._invoke_summary_attempt("prompt text", 77, model="m", timeout=5.0)
    assert attempt.error is not None
    rec = _recorder()
    rec.writer.drain(5)
    reader = importlib.import_module(module.__name__ + ".recorder_read")
    event = next(e for e in reader.read(rec.proc)["roots"] if e["kind"] == "bg")
    assert event["args"]["prompt_sha256"] == hashlib.sha256(b"prompt text").hexdigest()
    assert event["args"]["max_tokens"] == 77 and event["args"]["timeout"] == 5.0
    stand_in = stand_in_error(event["result"]["error"])
    classifiers = importlib.import_module(module.__name__ + ".summary_attempt")
    for name in ("is_summary_route_config_error", "is_summary_context_length_error", "is_summary_content_filter_error"):
        assert getattr(classifiers, name)(stand_in) == getattr(classifiers, name)(attempt.error), name
    without_status = copy.deepcopy(event["result"]["error"])
    without_status["attrs"].pop("status")
    assert classifiers.is_summary_context_length_error(stand_in_error(without_status)) != \
        classifiers.is_summary_context_length_error(attempt.error)


@needs312
def test_state_captures(recorded):
    reading = recorded["reader"].read(recorded["proc"])
    attrs = [e for e in reading["events"] if e["kind"] == "attrs"]
    assert [e["values"]["threshold_tokens"] for e in attrs if "threshold_tokens" in e["values"]].count(5_000) == 1
    assert [e["values"].get("compression_count") for e in attrs].count(3) == 1
    env = [e for e in reading["events"] if e["kind"] == "env"]
    assert len([e for e in env if e["values"].get("LCM_SENDER_CAPTURE") == "1"]) == 1
    sessions = [e["rows"] for e in reading["events"] if e["kind"] == "sessions"]
    first_s1 = next(i for i, rows in enumerate(sessions) if isinstance(rows.get("s1"), list))
    assert sessions[first_s1]["s1"][0] == "s1"
    command = next(e for e in reading["roots"] if e["kind"] == "command")
    assert command["context"]["HERMES_SESSION_ID"] == "s1" and command["context"]["HERMES_SESSION_KEY"] == "c1"


@needs312
def test_sessions_absence_and_read_error_are_their_own_outcomes(lab):
    home = lab.tmp / "bare"
    home.mkdir()
    module, ctx = lab.load(home)
    engine, rec = ctx.offered, _recorder()
    engine.on_session_start("s", platform="cli")
    write_state_db(home / "state.db", [("s", "cli", None, 1.0, None, None, None)])
    engine.get_status()
    rec.state_db.conn = None
    os.replace(home / "state.db", home / "state.db.moved")
    (home / "state.db").write_bytes(b"not a database")
    engine.get_status()
    rec.writer.drain(5)
    reading = importlib.import_module(module.__name__ + ".recorder_read").read(rec.proc)
    outcomes = [e["rows"] for e in reading["events"] if e["kind"] == "sessions"]
    assert reading["process_start"]["sessions"] == "no_database"
    assert {"s": "no_database"} in outcomes
    assert any("$full" in rows for rows in outcomes)
    assert any(rows.get("s") == "read_error" or rows.get("$full") == "read_error" for rows in outcomes)


# -- snapshot, payloads, writer, coverage -----------------------------------------------------------------

@needs312
def test_snapshot_pin_excludes_a_later_commit_and_payloads_match_the_manifest(lab):
    home = prepared_home(lab, "pin")
    payloads = home / "lcm-large-outputs"
    payloads.mkdir(exist_ok=True)
    (payloads / "ref-1.json").write_text('{"content": "big"}')
    stall = threading.Event()
    module = load_plugin(REPO, prefix="hermes_lcm_rec")
    lab.modules.append(module)
    recorder_module = importlib.import_module(module.__name__ + ".recorder")
    original = recorder_module._Writer.__init__

    def init(self, rec):
        original(self, rec)
        self.stall = stall
    lab.mp.setattr(recorder_module._Writer, "__init__", init)
    prepare(module)
    lab.host.home = home
    lab.mp.setenv("LCM_RECORDER_ENABLED", "1")
    lab.mp.setenv("LCM_RECORDER_DIR", str(home / "lcm-recorder"))
    ctx = FakeCtx()
    module.register(ctx)
    lab.engines.append(ctx.offered)
    with sqlite3.connect(home / "lcm.db") as conn:
        conn.execute("CREATE TABLE after_pin (x)")
    conn.close()
    stall.set()
    rec = _recorder()
    rec.writer.drain(10)
    snap = sqlite3.connect(rec.proc / "snapshot" / "lcm.db")
    assert snap.execute("SELECT name FROM sqlite_master WHERE name='after_pin'").fetchall() == []
    assert snap.execute("SELECT COUNT(*) FROM messages").fetchone()[0] > 0
    snap.close()
    manifest = json.loads((rec.proc / "snapshot" / "large-outputs.manifest.json").read_text())
    assert [m["name"] for m in manifest] == ["ref-1.json"]
    copied = rec.proc / "snapshot" / "large-outputs" / "ref-1.json"
    assert hashlib.sha256(copied.read_bytes()).hexdigest() == manifest[0]["sha256"]
    assert rec.proc.stat().st_mode & 0o777 == 0o700


@needs312
def test_writer_stall_admits_one_oversized_view_then_gaps(lab, monkeypatch):
    module, ctx = lab.load(lab.home())
    rec, engine = _recorder(), ctx.offered
    recorder_module = importlib.import_module(module.__name__ + ".recorder")
    rec.writer.drain(5)
    stall = threading.Event()
    rec.writer.stall = stall
    monkeypatch.setattr(recorder_module, "MAX_QUEUE_BYTES", 1 << 16)
    big = [{"role": "user", "content": "x" * 50, "n": i} for i in range(2_000)]
    engine.on_turn_complete(big)
    # Git provenance subprocesses are outside the recorder admission cost.
    monkeypatch.setattr(engine, "get_runtime_identity", lambda: {})
    started = time.monotonic()
    for _ in range(20):
        engine.get_status()
    assert time.monotonic() - started < 2
    rec.writer.stall = None
    stall.set()
    rec.writer.drain(10)
    reading = importlib.import_module(module.__name__ + ".recorder_read").read(rec.proc)
    assert reading["cause"] == "gap"
    assert len([e for e in reading["events"] if e["kind"] == "gap"]) == 0  # the gap itself ends the prefix
    events = recorder_module_events(rec)
    assert [e["kind"] for e in events].count("gap") == 1
    assert not any(e["name"] == "on_turn_complete" for e in reading["roots"])
    assert rec.counters["dropped_after_stop"] >= 1  # queued data only


def recorder_module_events(rec):
    return [json.loads(line) for seg in sorted((rec.proc / "events").glob("*.jsonl"))
            for line in seg.read_text().splitlines() if line]


@needs312
@pytest.mark.parametrize("cause", ["hole", "before_seq", "serialization", "unsupported", "mismatch"])
def test_coverage_ends_at_the_right_seq(lab, cause, monkeypatch):
    module, ctx = lab.load(lab.home())
    engine, rec = ctx.offered, _recorder()
    recorder_module = importlib.import_module(module.__name__ + ".recorder")
    engine.on_session_start("s", platform="cli")
    engine.get_status()
    rec.writer.drain(5)
    monkeypatch.setattr(rec, "_before_root", lambda *args: None)  # no state events between the two roots
    expected = rec.last_seq
    if cause == "hole":
        rec._next()
        engine.get_status()
    elif cause == "before_seq":
        rec.failed("test")
        engine.get_status()
    elif cause == "serialization":
        real = recorder_module.plain

        def failing(value, blob=None):
            if isinstance(value, dict) and value.get("name") == "get_status":
                raise TypeError("boom")
            return real(value, blob)
        monkeypatch.setattr(recorder_module, "plain", failing)
        engine.get_status()
        rec.writer.drain(5)
        monkeypatch.setattr(recorder_module, "plain", real)
    elif cause == "unsupported":
        engine.handle_tool_call("lcm_status", {"x": object()})
    else:
        stack = rec._stack()
        stack.append(recorder_module._Entry(None, None, {"seq_enter": rec._next(), "engine": 1, "kind": "engine",
                                                         "name": "orphan"}, engine, False, "orphan"))
        engine.get_status()
        stack.clear()
    engine.get_status()
    rec.writer.drain(5)
    reading = importlib.import_module(module.__name__ + ".recorder_read").read(rec.proc)
    assert reading["prefix_end"] == expected, (cause, reading["prefix_end"], expected, reading["cause"])


# -- exit -------------------------------------------------------------------------------------------------

_EXIT_SCRIPT = textwrap.dedent("""
    import atexit, os, sqlite3, sys
    from pathlib import Path
    from tests.recorder_replay import FakeCtx, HostModules, load_plugin
    home, mode = Path(sys.argv[1]), sys.argv[2]
    holder = []
    atexit.register(lambda: holder and holder[0].get_status())  # runs after every later-registered hook (LIFO)
    with HostModules(home):
        module = load_plugin(Path.cwd())
        ctx = FakeCtx()
        module.register(ctx)
        engine = ctx.offered
        holder.append(engine)
        engine.on_session_start("s", platform="cli", conversation_id="c")
        history = [{"role": "user", "content": "repeat", "timestamp": 1760000001.0},
                   {"role": "assistant", "content": "answer", "timestamp": 1760000002.0}]
        ctx.hooks["post_llm_call"][0](session_id="s", platform="cli", conversation_history=list(history))
        history += [{"role": "user", "content": "again", "timestamp": 1760000003.0},
                    {"role": "assistant", "content": "done", "timestamp": 1760000004.0}]
        if mode == "os_exit":
            engine.on_session_end("s", history)
            os._exit(0)
        locker = sqlite3.connect(str(home / "lcm.db"), isolation_level=None)
        locker.execute("BEGIN IMMEDIATE")
        engine.on_session_end("s", history)  # busy: the tail stays pending for the exit flush
        locker.rollback()
        locker.close()
        sys.exit(0)
""")


@needs312
@pytest.mark.parametrize("mode", ["os_exit", "atexit"])
def test_exit_paths(tmp_path, mode):
    home = tmp_path / "home"
    home.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith("LCM_")}
    env.update(LCM_EMBEDDINGS_ENABLED="false", LCM_RECORDER_ENABLED="1", LCM_RECORDER_DIR=str(home / "rec"))
    done = subprocess.run([sys.executable, "-c", _EXIT_SCRIPT, str(home), mode], cwd=REPO, env=env,
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    sys.path.insert(0, str(REPO))
    import recorder_read  # noqa: E402  (the reader imports nothing from the plugin)
    proc = next((home / "rec" / "proc").iterdir())
    reading = recorder_read.read(proc)
    names = [e.get("name") or e["kind"] for e in reading["events"] if e.get("parent_seq") is None]
    if mode == "os_exit":
        assert names[-1] == "on_session_end" and reading["end_state"] == "ended without exit"
        assert json.loads((proc / "STATUS.json").read_text())["ended"] == "ended without exit"
    else:
        assert "exit_begin" in names
        after = names[names.index("exit_begin") + 1:]
        assert after.index("_flush_pending_tails_at_exit") < after.index("get_status")
        rows = sqlite3.connect(home / "lcm.db").execute("SELECT content FROM messages ORDER BY store_id").fetchall()
        assert [r[0] for r in rows] == ["repeat", "answer", "again", "done"]


# -- failure isolation ------------------------------------------------------------------------------------

@needs312
@pytest.mark.parametrize("error", [RuntimeError, SystemExit])
@pytest.mark.parametrize("where", ["_enter", "_exit", "_register"])
def test_recorder_failures_never_reach_the_host(lab, monkeypatch, error, where):
    module, ctx = lab.load(lab.home())
    engine, rec = ctx.offered, _recorder()
    engine.on_session_start("s", platform="cli")
    expected = engine.get_status()

    def boom(*args, **kwargs):
        raise error("recorder bug")
    monkeypatch.setattr(rec, where, boom)
    if where == "_register":
        ctx2 = FakeCtx()
        captured = rec._capturer(ctx2.register_hook, "hook")
        captured("post_llm_call", print)
        assert ctx2.hooks["post_llm_call"] == [print]
    else:
        status = engine.get_status()
        assert normalize(status) == normalize(expected)
        engine._compaction_gate = None  # the application raises inside the monitored compress frame
        with pytest.raises(TypeError, match="context manager"):
            engine.compress([{"role": "user", "content": "x"}])
    assert rec.counters["recorder.failed"] >= 1 and rec.first_cause is not None


@needs312
def test_keyboard_interrupt_inside_a_callback_is_reraised(lab, monkeypatch):
    module, ctx = lab.load(lab.home())
    rec = _recorder()

    def interrupt(*args):
        raise KeyboardInterrupt
    with monkeypatch.context() as mp:  # undone before teardown's roots run
        mp.setattr(rec, "_enter", interrupt)
        with pytest.raises(KeyboardInterrupt):
            ctx.offered.get_status()
    assert rec.first_cause["cause"] == "interrupted"


@needs312
@pytest.mark.parametrize("fault", ["unwritable", "disk_full"])
def test_unwritable_directory_and_full_disk_change_nothing_the_host_sees(lab, monkeypatch, fault):
    module, ctx = lab.load(lab.home())
    engine, rec = ctx.offered, _recorder()
    rec.writer.drain(5)
    expected = normalize(engine.get_status())
    if fault == "unwritable":
        def refuse(*args, **kwargs):
            raise PermissionError("read-only")
        monkeypatch.setattr(rec.writer, "_append", refuse)
    else:
        def full(*args, **kwargs):
            raise OSError(28, "No space left on device")
        monkeypatch.setattr(rec.writer, "_append", full)
    for _ in range(3):
        assert normalize(engine.get_status()) == expected
    rec.writer.drain(5)
    assert rec.counters["recorder.failed"] >= 1 and rec.stopped == "writer_failed"


# -- profiles, processes, secrets -------------------------------------------------------------------------

@needs312
def test_overlapping_process_directories_are_flagged(lab, tmp_path):
    module, ctx = lab.load(lab.home())
    rec = _recorder()
    ctx.offered.get_status()
    rec.writer.drain(5)
    twin = rec.proc.parent / (rec.proc.name.split("-", 1)[0] + "9-x-" + rec.proc.name.rsplit("-", 1)[-1])
    shutil.copytree(rec.proc, twin)
    reader = importlib.import_module(module.__name__ + ".recorder_read")
    assert reader.overlaps(rec.root) == [tuple(sorted((rec.proc.name, twin.name)))]


@needs312
def test_secrets_never_reach_the_recording(recorded, lab):
    lab.mp.setenv("LCM_EMBEDDING_API_KEY", SECRET)
    module, ctx = lab.load(lab.home("secret"))
    ctx.offered.update_model("m", 100_000, base_url=SECRET_HOST, api_key=SECRET)
    ctx.offered.get_status()
    rec = _recorder()
    rec.writer.drain(5)
    for root in (recorded["home"] / "lcm-recorder", rec.root):
        for path in root.rglob("*"):
            if path.is_file() and not path.name.endswith(".db"):
                data = path.read_bytes()
                assert SECRET.encode() not in data and SECRET_HOST.encode() not in data, path


# -- sealed checkpoint ------------------------------------------------------------------------------------

@needs312
def test_sealed_checkpoint_prefix_replays_without_exit(lab, tmp_path, monkeypatch):
    base = prepared_home(lab)
    home = copy_home(base, lab.tmp / "live")
    lab.mp.setattr(time, "time", lambda: FROZEN)
    module, ctx = lab.load(home)
    recorder_module = importlib.import_module(module.__name__ + ".recorder")
    rec = _recorder()
    engine = ctx.offered
    post = ctx.hooks["post_llm_call"][0]
    engine.on_session_start("s1", platform="cli", context_length=200_000)
    state_row(home, "s1")
    history = []
    for n in range(1, 3):
        turn(history, n)
        post(session_id="s1", platform="cli", conversation_history=list(history))
    monkeypatch.setattr(recorder_module, "clock", lambda: rec.started + 24 * 3600 + 1)
    engine.get_status()
    rec.writer.drain(10)
    turn(history, 3)
    post(session_id="s1", platform="cli", conversation_history=list(history))  # after the watermark
    rec.writer.drain(10)
    reading = importlib.import_module(module.__name__ + ".recorder_read").read(rec.proc, checkpoint=24)
    assert reading["sealed"]["through"] == reading["prefix_end"]
    assert reading["end_state"] == "ended without exit"
    recorded = {"proc": rec.proc, "home": home}
    lab.stop()
    rep, diffs = _replay(recorded, tmp_path, "sealed", checkpoint=24)
    assert rep.diffs == [] and diffs == {}, (rep.diffs[:3], list(diffs)[:3])
    rep, diffs = _replay(recorded, tmp_path, "sealed-drop", checkpoint=24,
                         mutate=_drop(lambda e: e.get("name") == "post_llm_call"))
    assert rep.diffs or diffs


# -- budget -----------------------------------------------------------------------------------------------

def _timed(rec, samples, gcs=None, collector=lambda: 0.0):
    """Add each timed call to samples[-1], and the collector seconds inside the same calls to gcs[-1] (#2573)."""
    enter, exit_ = rec._enter, rec._exit
    gcs = [0.0] if gcs is None else gcs

    def timed_enter(*args):
        t, g = time.perf_counter(), collector()
        try:
            return enter(*args)
        finally:
            samples[-1] += time.perf_counter() - t
            gcs[-1] += collector() - g

    def timed_exit(*args):
        t, g = time.perf_counter(), collector()
        try:
            return exit_(*args)
        finally:
            samples[-1] += time.perf_counter() - t
            gcs[-1] += collector() - g
    rec._enter, rec._exit = timed_enter, timed_exit


@needs312
def test_turn_path_budget(lab, request):
    """Turn-thread recorder cost of one post_llm_call root and one on_turn_complete root on 2,000 rows."""
    strict = os.environ.get("RECORDER_BUDGET_STRICT") == "1"
    scale = 1 if strict else 4
    ctx = FakeCtx()
    ctx._manager._context_engine = object()  # inactive engine: the hook root records its view and returns
    module, ctx = lab.load(lab.home(), ctx=ctx)
    rec, post = _recorder(), ctx.hooks["post_llm_call"][0]
    engine = ctx.offered
    import random
    rnd = random.Random(7)
    view = []
    for n in range(500):
        turn(view, n)
        view[-2]["content"] = "o" * rnd.randint(20_000, 100_000)
    rec.writer.drain(30)
    stall = threading.Event()
    rec.writer.stall = stall  # the writer holds a backlog while the turn thread is measured
    numbers = {}
    gcs = {"first_view": [], "steady": [], "equal_strings": [], "edited": [], "turn_complete_clones": []}
    # Every timed sample runs with the earlier tests' heap frozen, so a full collection walks only new objects.
    frozen = contextlib.ExitStack()
    request.addfinalizer(frozen.close)
    collector = frozen.enter_context(earlier_heap_frozen())

    def first_view(session_id):
        samples = [0.0]
        gcs["first_view"].append(0.0)
        _timed(rec, samples, gcs["first_view"], collector)
        # The session's first view. A re-measure gets fresh message objects: the recorder caches rows by identity.
        fresh = [{k: (v.encode().decode() if isinstance(v, str) else copy.deepcopy(v)) for k, v in m.items()}
                 for m in view] if session_id != "s" else list(view)
        post(session_id=session_id, platform="cli", conversation_history=fresh)
        rec._enter, rec._exit = type(rec)._enter.__get__(rec), type(rec)._exit.__get__(rec)
        return samples[-1]
    first = [first_view("s")]
    while not strict and len(first) < 3 and first[-1] > 1.0:  # one sample: off strict, measure a fresh session again
        first.append(first_view(f"s-first-view-{len(first)}"))
    numbers["first_view_ms"] = first[0] * 1000
    state = {"view": view}

    def grow():
        state["view"] = state["view"] + [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}]
        return list(state["view"])
    steady = []
    for _ in range(60):
        steady.append(0.0)
        rec_samples = [0.0]
        gcs["steady"].append(0.0)
        _timed(rec, rec_samples, gcs["steady"], collector)
        post(session_id="s", platform="cli", conversation_history=grow())
        steady[-1] = rec_samples[-1]
        rec._enter, rec._exit = type(rec)._enter.__get__(rec), type(rec)._exit.__get__(rec)
    numbers["steady_median_ms"] = statistics.median(steady) * 1000
    numbers["steady_p99_ms"] = sorted(steady)[math.ceil(len(steady) * 0.99) - 1] * 1000
    equal = []
    for _ in range(30):
        fresh = [{k: (v.encode().decode() if isinstance(v, str) else copy.deepcopy(v)) for k, v in m.items()}
                 for m in state["view"]]
        samples = [0.0]
        gcs["equal_strings"].append(0.0)
        _timed(rec, samples, gcs["equal_strings"], collector)
        post(session_id="s", platform="cli", conversation_history=fresh)
        state["view"] = fresh
        equal.append(samples[-1])
        rec._enter, rec._exit = type(rec)._enter.__get__(rec), type(rec)._exit.__get__(rec)
    numbers["equal_strings_median_ms"] = statistics.median(equal) * 1000
    numbers["equal_strings_p99_ms"] = sorted(equal)[math.ceil(len(equal) * 0.99) - 1] * 1000
    edited = []
    for i in range(30):
        state["view"][1000 + i]["content"] = f"rewritten {i}"
        samples = [0.0]
        gcs["edited"].append(0.0)
        _timed(rec, samples, gcs["edited"], collector)
        post(session_id="s", platform="cli", conversation_history=list(state["view"]))
        edited.append(samples[-1])
        rec._enter, rec._exit = type(rec)._enter.__get__(rec), type(rec)._exit.__get__(rec)
    numbers["edited_median_ms"] = statistics.median(edited) * 1000
    clones = []
    for _ in range(10):
        samples = [0.0]
        gcs["turn_complete_clones"].append(0.0)
        _timed(rec, samples, gcs["turn_complete_clones"], collector)
        engine.on_turn_complete([_clone(m) for m in state["view"]])
        clones.append(samples[-1])
        rec._enter, rec._exit = type(rec)._enter.__get__(rec), type(rec)._exit.__get__(rec)
    numbers["turn_complete_clones_max_ms"] = max(clones) * 1000
    frozen.close()
    series = {"first_view": first, "steady": steady, "equal_strings": equal, "edited": edited,
              "turn_complete_clones": clones}
    numbers["gc_ms_max_in_sample"] = max(max(values) for values in gcs.values()) * 1000
    name, index = max(((n, i) for n, values in series.items() for i in range(len(values))),
                      key=lambda key: series[key[0]][key[1]])
    numbers["slowest_sample"] = {"series": name, "index": index, "ms": series[name][index] * 1000,
                                 "gc_ms": gcs[name][index] * 1000}
    stall.set()
    rec.writer.stall = None
    rec.writer.drain(120)
    started = time.monotonic()
    for _ in range(5):
        engine.on_turn_complete([_clone(m) for m in state["view"]])
    rec.writer.drain(300)
    numbers["writer_turn_complete_s_per_turn"] = (time.monotonic() - started) / 5
    print("RECORDER BUDGET", json.dumps(numbers, sort_keys=True))
    assert rec.stopped is None, "budget samples must all be recorded"
    # Medians keep their budgets (x4 off strict). Strict runs keep every budget.
    assert numbers["steady_median_ms"] <= 5 * scale
    assert numbers["equal_strings_median_ms"] <= 20 * scale
    assert numbers["edited_median_ms"] <= 5 * scale
    if strict:
        assert numbers["steady_p99_ms"] <= 25 and numbers["equal_strings_p99_ms"] <= 60
        assert numbers["first_view_ms"] <= 60 and numbers["turn_complete_clones_max_ms"] <= 60
        return
    # Off strict, a shared CI runner can preempt any one sample, or two in a row, for a second or more (510 ms,
    # 2 x 322 ms and 1,253 ms seen, against 5-20 ms locally). So a series fails only when more than two of its samples
    # are over a 1 s ceiling: a pause cannot fail it, and a slow path in every sample or every few samples still
    # does (#2573). The first view is one sample, so it is measured on up to two fresh sessions while over the ceiling.
    over = {name: sum(sample > 1.0 for sample in series) for name, series in
            (("first_view", first), ("steady", steady), ("equal_strings", equal), ("turn_complete_clones", clones))}
    assert all(count <= 2 for count in over.values()), over


# FIX-PACKET-L3-1-r1 regressions: each test names its review finding.
@needs312
@pytest.mark.parametrize("interloper", ["other_session", "bg"])
def test_fix_r1_01_sessions_cross_root(lab, interloper):
    module, ctx = lab.load(lab.home())
    rec = _recorder()
    ctx.offered.on_session_start("X", platform="cli")
    state_row(lab.host.home, "X")
    if interloper == "other_session":
        ctx.offered.on_session_start("Y", platform="cli")
    else:
        rec.session = ""
        rec._before_root(None, "bg", None, {}, None)
    ctx.offered.on_session_start("X", platform="cli")
    rec.writer.drain(5)
    events = recorder_module_events(rec)
    assert any(e["kind"] == "sessions" and isinstance(e["rows"].get("X"), list) for e in events)


@needs312
def test_fix_r1_02_idle_engine_attribute_write(lab):
    module, ctx = lab.load(lab.home())
    rec = _recorder()
    clone = ctx.offered.clone_for_agent()
    clone.threshold_tokens = 100
    ctx.offered.get_status()
    a_proto, z_clone = ctx.offered, clone
    def hook():
        if a_proto is not None:
            z_clone.threshold_tokens = 555
    ctx.register_hook("attr_write", hook)
    hook()
    clone.get_status()
    rec.writer.drain(5)
    assert any(e["kind"] == "attrs" and e["values"].get("threshold_tokens") == 555
               for e in recorder_module_events(rec))


@needs312
def test_fix_r1_02_nested_engine_is_busy(lab):
    module, ctx = lab.load(lab.home())
    rec = _recorder()
    clone = ctx.offered.clone_for_agent()
    token = rec._token(clone)
    def nested(self):
        assert rec.busy[token] > 0
    lab.mp.setattr(type(clone), "get_status", nested)
    rec._watch(nested.__code__, "engine", "get_status")
    a_proto, z_clone = ctx.offered, clone
    def hook():
        if a_proto is not None:
            z_clone.get_status()
    ctx.register_hook("nested_busy", hook)
    hook()


@needs312
def test_fix_r1_03_ended_sessions_release_views(lab):
    module, ctx = lab.load(lab.home())
    rec = _recorder()
    for n in range(12):
        sid = f"ended-{n}"
        ctx.offered.on_session_start(sid, platform="cli")
        ctx.offered.on_turn_complete([{"role": "user", "content": sid}])
        ctx.offered.on_session_end(sid, [])
        assert sid not in rec.views
    assert len(rec.rows) == 0


@needs312
def test_fix_r1_03_gone_engine_releases_views_and_attrs(lab):
    import weakref
    module, ctx = lab.load(lab.home())
    rec = _recorder()
    clone = ctx.offered.clone_for_agent()
    import types
    rec.session = "gone"
    rec.cur = types.SimpleNamespace(engine=clone, views=0)
    rec._copy([{"role": "user", "content": "gone"}], [])
    rec.cur = None
    rec.pre_llm, rec.pre_llm_session = tuple(rec.rows), "gone"
    token, ref = rec._token(clone), weakref.ref(clone)
    del clone
    gc.collect()
    ctx.offered.get_status()
    assert ref() is None
    assert "gone" not in rec.views and token not in rec.attr_base
    assert not rec.rows and not rec.pre_llm


@needs312
def test_fix_r1_03_views_are_bounded(lab):
    module, ctx = lab.load(lab.home())
    rec = _recorder()
    for n in range(300):
        rec.session = str(n)
        rec._copy([{"role": "user", "content": str(n)}], [])
    assert len(rec.views) <= 256


@needs312
def test_fix_r1_04_env_before_first_root(lab):
    module, ctx = lab.load(lab.home())
    lab.mp.setenv("LCM_CONTEXT_THRESHOLD", "0.73")
    ctx.offered.get_status()
    rec = _recorder()
    rec.writer.drain(5)
    assert any(e["kind"] == "env" and e["values"].get("LCM_CONTEXT_THRESHOLD") == "0.73"
               for e in recorder_module_events(rec))


@needs312
def test_fix_r1_05_finalizer_does_not_wait_for_lock(lab):
    module, ctx = lab.load(lab.home())
    rec = _recorder()
    done = threading.Event()
    def gone():
        rec._gone(999)
        done.set()
    with rec.lock:
        thread = threading.Thread(target=gone, daemon=True)
        thread.start()
        returned = done.wait(60)  # Completion while the lock is held, with room for runner load.
    thread.join(2)
    assert returned
    ctx.offered.get_status()
    rec.writer.drain(5)
    assert any(e["kind"] == "engine_gone" and e["engine"] == 999 for e in recorder_module_events(rec))


@needs312
def test_fix_r1_05_logging_outside_recorder_lock(lab):
    module, ctx = lab.load(lab.home())
    rec = _recorder()
    recorder_module = importlib.import_module(module.__name__ + ".recorder")
    observed = []
    class Handler(logging.Handler):
        def emit(self, record):
            observed.append(rec.lock._is_owned())
    handler = Handler()
    recorder_module.logger.addHandler(handler)
    try:
        with rec.lock:
            rec.lose("probe")
        rec.writer.drain(5)
        rec.writer.sync = True
        rec._admit(rec.max_bytes + 1)
        rec.writer.drain(5)
        assert observed and not any(observed)
    finally:
        recorder_module.logger.removeHandler(handler)


@needs312
@pytest.mark.parametrize("mode", ["stop", "failed_exit", "failed_copy", "unwind"])
def test_fix_r1_06_exit_releases_stack_and_engine(lab, mode):
    import weakref
    module, ctx = lab.load(lab.home())
    rec = _recorder()
    clone = ctx.offered.clone_for_agent()
    ref = weakref.ref(clone)
    real_exit, real_copy = rec._exit, rec._copy
    def boom(*args):
        raise RuntimeError("injected exit")
    def root(self):
        if mode in ("stop", "unwind"):
            rec.stopped = "probe"
        elif mode == "failed_exit":
            rec._exit = boom
        else:
            rec._copy = boom
        if mode == "unwind":
            raise ValueError("host")
    lab.mp.setattr(type(clone), "get_status", root)
    rec._watch(root.__code__, "engine", "get_status")
    if mode == "unwind":
        with pytest.raises(ValueError):
            clone.get_status()
    else:
        clone.get_status()
    rec._exit, rec._copy = real_exit, real_copy
    assert rec._stack() == []
    del clone
    gc.collect()
    assert ref() is None
    rec.stopped = None
    ctx.offered.should_compress(1)
    assert rec.writer.drain(30), "recorder did not flush after should_compress"
    events = [e for e in recorder_module_events(rec) if e.get("name") == "should_compress"]
    assert events, "flushed recorder contains no should_compress event"
    assert events[-1]["parent_seq"] is None


@needs312
def test_fix_r1_07_atexit_timeout_stops_admission(lab):
    module, ctx = lab.load(lab.home())
    rec = _recorder()
    rec.writer.drain(5)
    entered, release = threading.Event(), threading.Event()
    def seal():
        entered.set()
        release.wait(60)  # Only test cleanup releases the writer; 60 s is a hang backstop far above the 10 s waits.
        rec._emit({"kind": "checkpoint_sealed", "hours": 24, "through": rec.last_seq}, single=True)
    rec.writer.offer(("call", seal))
    try:
        assert entered.wait(10)
        rec._atexit()
        assert not rec.writer.sync
        done = threading.Event()
        thread = threading.Thread(target=lambda: (ctx.offered.get_status(), done.set()), daemon=True)
        thread.start()
        assert done.wait(10)  # Deadlock backstop; the writer remains stalled until finally.
        status = json.loads((rec.proc / "STATUS.json").read_text())
        assert status["end_state"] == "exit_timeout" and not rec.writer.sync
    finally:
        release.set()


@needs312
def test_fix_r1_08_sync_cap_is_single(lab):
    module, ctx = lab.load(lab.home())
    rec = _recorder()
    rec.writer.drain(5)
    rec.writer.sync = True
    rec.max_bytes = 0
    rec._admit(rec.max_bytes + 1)
    assert [e["kind"] for e in recorder_module_events(rec)].count("cap") == 0
    assert rec.stopped == "cap"  # a marker cannot exceed the hard cap


@needs312
def test_fix_r1_09_writer_system_exit_stops_and_reports(lab):
    module, ctx = lab.load(lab.home())
    rec = _recorder()
    def boom():
        raise SystemExit("writer probe")
    rec.writer.offer(("call", boom))
    rec.writer.join(2)
    assert rec.writer.dead is not None and rec.stopped is not None
    status = json.loads((rec.proc / "STATUS.json").read_text())
    assert status["end_state"] != "running" and status["first_cause"]["cause"] == "writer:SystemExit"


@needs312
def test_fix_r1_10_queue_charges_slots_and_strings(lab):
    module, ctx = lab.load(lab.home())
    rec = _recorder()
    rm = importlib.import_module(module.__name__ + ".recorder")
    big = [None] * 1_000_000
    assert rm._cost(big) >= 8_000_000
    assert rm._cost("x" * 100_000) >= 100_000
    rec.writer.drain(5)
    stall = threading.Event()
    rec.writer.stall = stall
    lab.mp.setattr(rm, "MAX_QUEUE_BYTES", 16_000_000)
    try:
        for _ in range(5):
            rec._emit({"kind": "large", "value": list(big)}, single=True)
        assert rec.stopped == "gap"
    finally:
        stall.set()


@needs312
def test_fix_r1_11_payload_rewrite_after_pin_and_mode(lab):
    home = prepared_home(lab, "pin-rewrite")
    payloads = home / "lcm-large-outputs"
    payloads.mkdir(exist_ok=True)
    source = payloads / "payload.json"
    source.write_text('{"content":"before"}')
    source.chmod(0o644)
    module = load_plugin(REPO, prefix="hermes_lcm_rec")
    lab.modules.append(module)
    rm = importlib.import_module(module.__name__ + ".recorder")
    original = rm.Recorder._monitor_on
    def monitor(self):
        replacement = source.with_suffix(".tmp")
        replacement.write_text('{"content":"after"}')
        replacement.replace(source)
        original(self)
    lab.mp.setattr(rm.Recorder, "_monitor_on", monitor)
    prepare(module)
    lab.host.home = home
    lab.mp.setenv("LCM_RECORDER_ENABLED", "1")
    lab.mp.setenv("LCM_RECORDER_DIR", str(home / "lcm-recorder"))
    ctx = FakeCtx()
    module.register(ctx)
    lab.engines.append(ctx.offered)
    rec = _recorder()
    rec.writer.drain(5)
    captured = rec.proc / "snapshot" / "large-outputs" / source.name
    manifest = json.loads((rec.proc / "snapshot" / "large-outputs.manifest.json").read_text())
    assert captured.read_text() == '{"content":"before"}'
    assert captured.stat().st_mode & 0o777 == 0o600
    assert manifest[0]["sha256"] == hashlib.sha256(captured.read_bytes()).hexdigest()


@needs312
@pytest.mark.parametrize("damage", ["missing", "torn", "mismatch"])
def test_fix_r1_12_blob_damage_cuts_prefix(lab, damage):
    module, ctx = lab.load(lab.home())
    rec = _recorder()
    rm = importlib.import_module(module.__name__ + ".recorder")
    before = rec.last_seq
    rec._emit({"kind": "probe_blob", "body": rm.Blob("unique damaged body")}, single=True)
    rec.writer.drain(5)
    event = next(e for e in recorder_module_events(rec) if e["kind"] == "probe_blob")
    sha = event["body"]["$b"]
    blob = rec.root / "blobs" / sha[:2] / sha
    if damage == "missing":
        blob.unlink()
    else:
        blob.write_bytes(b'"torn' if damage == "torn" else b'"other"')
    reading = importlib.import_module(module.__name__ + ".recorder_read").read(rec.proc, verify=damage != "torn")
    assert reading["prefix_end"] == before and reading["cause"] == "blob_" + damage


@needs312
def test_fix_r1_12_checkpoint_past_hole_rejected(lab):
    module, ctx = lab.load(lab.home())
    rec = _recorder()
    hole = rec._next()
    rec._emit({"kind": "checkpoint_sealed", "hours": 24, "through": hole}, single=True)
    rec.writer.drain(5)
    reader = importlib.import_module(module.__name__ + ".recorder_read")
    with pytest.raises(reader.RecordingError):
        reader.read(rec.proc, checkpoint=24)


@needs312
def test_fix_r1_12_blob_fsynced_before_reference(lab):
    module, ctx = lab.load(lab.home())
    rec = _recorder()
    rm = importlib.import_module(module.__name__ + ".recorder")
    rec.writer.drain(5)
    synced = []
    real = os.fsync
    lab.mp.setattr(os, "fsync", lambda fd: (synced.append(os.fstat(fd).st_size), real(fd))[-1])
    with rec.writer.io:
        rec.writer._blob(rm.Blob("durable unique blob"))
        assert len(synced) >= 1


@needs312
@pytest.mark.parametrize("backing_present", [True, False])
def test_fix_r1_13_persisted_output_input_replayed_without_file(lab, backing_present):
    lab.mp.setattr(time, "time", lambda: FROZEN)
    lab.mp.setattr(time, "time_ns", lambda: int(FROZEN * 1e9))
    gmtime = time.gmtime
    lab.mp.setattr(time, "gmtime", lambda *args: gmtime(*args) if args else gmtime(FROZEN))
    home = prepared_home(lab, "persisted-home")
    backing = home / "cache" / "spillover" / "result.txt"
    backing.parent.mkdir(parents=True)
    content = "persisted result " * 100
    if backing_present:
        backing.write_text(content)
    marker = (f"<persisted-output>\nOutput too large ({len(content)} characters).\nFull output saved to: {backing}"
              "\nPreview (first 9 chars):\npersisted\n...\n</persisted-output>")
    module, ctx = lab.load(home)
    ctx.offered.on_session_start("persisted", platform="cli")
    ctx.hooks["post_llm_call"][0](session_id="persisted", platform="cli", conversation_history=[
        {"role": "user", "content": "read result"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "persist", "type": "function",
         "function": {"name": "terminal", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "persist", "content": marker}])
    ctx.offered.shutdown()
    rec = lab.stop()
    events = recorder_module_events(rec)
    assert any(e["kind"] == "input" and e.get("path") == str(backing) for e in events)
    backing.unlink(missing_ok=True)
    recorded = {"home": home, "proc": rec.proc}
    rep, diffs = _replay(recorded, lab.tmp, "replay-persisted")
    assert not rep.diffs
    assert not rep.inputs and not diffs


@needs312
def test_fix_r1_14_replay_database_paths_are_isolated(lab):
    home = lab.home()
    lab.mp.setenv("LCM_DATABASE_PATH", str(home / "custom.db"))
    lab.mp.setenv("LCM_LARGE_OUTPUT_EXTERNALIZATION_PATH", str(home / "custom-payloads"))
    module, ctx = lab.load(home)
    ctx.offered.on_session_start("isolated", platform="cli")
    ctx.hooks["post_llm_call"][0](session_id="isolated", platform="cli", conversation_history=[
        {"role": "user", "content": "original stays intact"}])
    ctx.offered.shutdown()
    rec = lab.stop()
    original = home / "custom.db"
    before = original.read_bytes(), original.stat().st_mtime_ns
    rep = replay(rec.proc, plugin_root=REPO, workdir=lab.tmp / "replay-paths", prepare=prepare)
    assert (original.read_bytes(), original.stat().st_mtime_ns) == before
    assert Path(rep.engines[1]._db_path).resolve() == rep.store.resolve()
    assert rep.store.is_relative_to(lab.tmp / "replay-paths")


@needs312
def test_fix_r1_14_replay_rejects_escaping_paths_before_register(lab):
    module, ctx = lab.load(lab.home())
    rec = lab.stop()
    def mutate(recording, reader):
        recording["process_start"]["env"]["LCM_DATABASE_PATH"] = str(lab.tmp / "escape.db")
    with pytest.raises(ValueError, match="outside replay home"):
        replay(rec.proc, plugin_root=REPO, workdir=lab.tmp / "rejected", mutate=mutate, prepare=prepare)


@needs312
def test_fix_r1_15_replay_effective_yaml_configuration(lab):
    pytest.importorskip("yaml")  # replay writes config.yaml with PyYAML; the CI test matrix has none
    home = lab.home()
    (home / "config.yaml").write_text("lcm:\n  context_threshold: 0.73\nauxiliary:\n  compression:\n    max_concurrency: 7\n")
    module, ctx = lab.load(home)
    ctx.offered.get_status()
    rec = lab.stop()
    rep = replay(rec.proc, plugin_root=REPO, workdir=lab.tmp / "replay-config", prepare=prepare)
    assert rep.engines[1]._config.context_threshold == 0.73
    assert (rep.state.path.parent / "config.yaml").exists()
    assert not rep.diffs


@needs312
def test_fix_r1_fork_child_stops_without_inherited_lock(lab):
    module, ctx = lab.load(lab.home())
    rec = _recorder()
    with rec.lock:
        held = threading.Event()
        def fork_child():
            pid = os.fork()
            if pid == 0:
                try:
                    if rec.stopped != "fork":
                        os._exit(1)
                    ctx.offered.get_status()
                    rec._atexit()
                except BaseException:
                    os._exit(1)
                os._exit(0)
            _, status = os.waitpid(pid, 0)
            held.status = status
            held.set()
        thread = threading.Thread(target=fork_child, daemon=True)
        thread.start()
        assert held.wait(2)
    assert held.status == 0


@needs312
def test_fix_r1_c9_dead_writer_drain_is_immediate(lab):
    module, ctx = lab.load(lab.home())
    rec = _recorder()
    rec.writer.drain(5)
    rec.writer.dead = OSError("dead")
    start = time.monotonic()
    assert rec.writer.drain(5) is False
    assert time.monotonic() - start < 2.5  # half the timeout: a dead writer returns at once, a pause cannot fail it


@needs312
def test_fix_r1_c9_start_failure_stops_writer(lab):
    module = load_plugin(REPO, prefix="hermes_lcm_rec")
    lab.modules.append(module)
    rm = importlib.import_module(module.__name__ + ".recorder")
    writers = []
    original = rm._Writer.start
    def start(self):
        writers.append(self)
        original(self)
    def boom(self, *args):
        raise RuntimeError("start probe")
    lab.mp.setattr(rm._Writer, "start", start)
    lab.mp.setattr(rm.Recorder, "_resolve", boom)
    lab.mp.setenv("LCM_RECORDER_ENABLED", "1")
    ctx = FakeCtx()
    module.register(ctx)
    lab.engines.append(ctx.offered)
    assert writers
    writers[0].join(1)
    assert not writers[0].is_alive()


def test_fix_r1_c9_existing_directory_mode_unchanged(tmp_path):
    import recorder
    target = tmp_path / "user-dir"
    target.mkdir(mode=0o755)
    recorder._mkdir(target)
    assert target.stat().st_mode & 0o777 == 0o755
    created = recorder._mkdir(target / "created")
    assert created.stat().st_mode & 0o777 == 0o700


@needs312
def test_fix_r1_c6_epoch_reroll_recorded(lab):
    module, ctx = lab.load(lab.home())
    rec = _recorder()
    def reroll(self):
        self._compaction_telemetry_counter_epoch = "rerolled"
    lab.mp.setattr(type(ctx.offered), "get_status", reroll)
    rec._watch(reroll.__code__, "engine", "get_status")
    ctx.offered.get_status()
    rec.writer.drain(5)
    assert any(e["kind"] == "attrs" and e["values"].get("_compaction_telemetry_counter_epoch") == "rerolled"
               for e in recorder_module_events(rec))


def test_fix_r1_c10_docs_match_secret_segments_and_epoch():
    text = (REPO / "docs" / "recorder.md").read_text()
    assert "whole\n`_`-separated segment" in text
    assert "one regenerated inside" not in text


@needs312
def test_fix_r1_n1_payload_copies_are_private(lab):
    home = lab.home()
    payload = home / "lcm-large-outputs" / "public.json"
    payload.parent.mkdir()
    payload.write_text('{}')
    payload.chmod(0o644)
    module, ctx = lab.load(home)
    rec = _recorder()
    rec.writer.drain(5)
    assert (rec.proc / "snapshot" / "large-outputs" / payload.name).stat().st_mode & 0o777 == 0o600


@needs312
def test_fix_r1_15_config_file_changes_replayed(lab):
    pytest.importorskip("yaml")  # replay writes config.yaml with PyYAML; the CI test matrix has none
    home = lab.home()
    config = home / "config.yaml"
    config.write_text("auxiliary:\n  compression:\n    max_concurrency: 7\n")
    module, ctx = lab.load(home)
    config.write_text("auxiliary:\n  compression:\n    max_concurrency: 19\n")
    ctx.offered.get_status()
    rec = lab.stop()
    rep = replay(rec.proc, plugin_root=REPO, workdir=lab.tmp / "replay-config-changes", prepare=prepare)
    config_module = importlib.import_module(rep.module.__name__ + ".config")
    assert config_module.hermes_auxiliary_compression_max_concurrency(rep.state.path.parent) == 19


# FIX-PACKET-L3-1-r2: deterministic interleavings and bounded cost probes.
@needs312
def test_fix_r2_01_checkpoint_waits_for_detached_return(lab):
    module, ctx = lab.load(lab.home())
    rec = _recorder()
    rec.writer.drain(5)
    detached, release = threading.Event(), threading.Event()
    pop = rec._pop
    def pause(code, frame):
        entries = pop(code, frame)
        if entries and threading.current_thread().name == "unfinished-return":
            detached.set()
            assert release.wait(2)
        return entries
    lab.mp.setattr(rec, "_pop", pause)
    rec.started = -1e9
    rec.checkpoints = [24]
    thread = threading.Thread(target=ctx.offered.get_status, name="unfinished-return", daemon=True)
    thread.start()
    try:
        assert detached.wait(2)
        ctx.offered.get_status()
        rec.writer.drain(5)
        assert not [e for e in recorder_module_events(rec) if e["kind"] == "checkpoint_sealed"]
    finally:
        release.set()
        thread.join(2)
    assert not thread.is_alive()
    rec.writer.drain(5)
    rec.writer.drain(5)  # The seal queues its event behind an already queued sync.
    events = recorder_module_events(rec)
    checkpoint = next(e for e in events if e["kind"] == "checkpoint_sealed")
    assert all(not (e["seq_enter"] <= checkpoint["through"] < e["seq_exit"])
               for e in events if "seq_enter" in e)


@needs312
def test_fix_r2_02_gone_precedes_next_root(lab):
    module, ctx = lab.load(lab.home())
    rec = _recorder()
    clone = ctx.offered.clone_for_agent()
    token = rec.engines[clone]
    del clone
    gc.collect()
    assert token in rec.gone
    ctx.offered.get_status()
    rec.writer.drain(5)
    events = recorder_module_events(rec)
    gone = next(e["seq"] for e in events if e["kind"] == "engine_gone" and e["engine"] == token)
    root = next(e["seq_enter"] for e in events if e.get("name") == "get_status")
    assert gone < root


@needs312
def test_fix_r2_03_unwatched_unwind_keeps_cur(lab):
    module, ctx = lab.load(lab.home())
    rec = _recorder()
    def unwatched():
        raise ValueError("unwatched")
    def catch():
        try:
            unwatched()
        except ValueError:
            pass
    with rec.lock:
        marker = rec.cur = object()
        thread = threading.Thread(target=catch)
        thread.start()
        thread.join(1)
        try:
            assert not thread.is_alive()
            assert rec.cur is marker
        finally:
            rec.cur = None


@needs312
def test_fix_r2_04_inputs_follow_owning_root(lab):
    from tests.recorder_replay import Replayer, _StateServer, _Threads
    module, ctx = lab.load(lab.home())
    rec = _recorder()
    persisted = importlib.import_module(module.__name__ + ".ingest_persisted")
    markers = {}
    for name in ("A", "B", "unparented"):
        path = lab.host.home / "cache" / "spillover" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name[0])
        markers[name] = (f"<persisted-output>\nOutput too large (1 characters).\nFull output saved to: {path}"
                         f"\nPreview (first 1 chars):\n{name[0]}\n...\n</persisted-output>")
    def read(text):
        return persisted.recover_hermes_persisted_output_with_file_stat(text, hermes_home=str(lab.host.home))
    read(markers["unparented"])
    entered, b_done = threading.Event(), threading.Event()
    def A():
        entered.set()
        assert b_done.wait(2)
        return read(markers["A"])[0]
    def B():
        return read(markers["B"])[0]
    rec._register("tool", ("A", A), {})
    rec._register("tool", ("B", B), {})
    thread = threading.Thread(target=A)
    thread.start()
    assert entered.wait(2)
    try:
        B()
    finally:
        b_done.set()
        thread.join(2)
    rec.writer.drain(5)
    reader = importlib.import_module(module.__name__ + ".recorder_read")
    recording = reader.read(rec.proc)
    roots = [e for e in recording["roots"] if e["name"] in ("A", "B")]
    assert [e["name"] for e in roots] == ["A", "B"]
    assert not [e for e in recording["roots"] if e["kind"] == "input"]
    recording["events"] = [e for e in recording["events"] if e in roots or e.get("kind") == "input"]
    (lab.tmp / "replay-home").mkdir()
    state = _StateServer(lab.tmp / "replay-home" / "state.db")
    state.full(recording["process_start"]["sessions"])
    rep = Replayer(recording, module, ctx, reader, state)
    ctx.tools.update({name: (lambda n=name: rep.persisted_output(markers[n])[0]) for name in ("A", "B")})
    # The replay callbacks have no recorded parameters.
    workers = _Threads()
    try:
        rep.run(None, threads=workers)
    finally:
        workers.close()
    assert rep.diffs == []


@needs312
def test_fix_r2_05_view_cost_walks_only_copied_blobs(lab):
    module, ctx = lab.load(lab.home())
    rm = importlib.import_module(module.__name__ + ".recorder")
    view = rm.View([("s", i) if i % 2 else ("c", i, i - 1) for i in range(1200)])
    start = time.perf_counter()
    for _ in range(200):
        rm._cost({"view": view})
    print("VIEW COST ms/record", (time.perf_counter() - start) * 1000 / 200)
    sizes, original = [], sys.getsizeof
    lab.mp.setattr(sys, "getsizeof", lambda value: (sizes.append(type(value)), original(value))[-1])
    assert rm._cost(view) >= 1200 * 100
    assert len(sizes) < 10
    assert rm._cost(rm.View([("n", 1, rm.Blob([None] * 1_000_000))])) >= 8_000_000


@needs312
@pytest.mark.parametrize("count", [1000, 10000])
def test_fix_r2_06_sessions_scan_budget(lab, count):
    """A root reads its own session chains and the rows inserted since the last look, never the whole table."""
    module, ctx = lab.load(lab.home())
    rec = _recorder()
    path = rec.state_db.path
    with sqlite3.connect(path) as conn:
        conn.executemany("INSERT INTO sessions VALUES (?, ?, ?, ?, ?, ?, ?)",
                         [(f"s{i}", "cli", None, 1.0, None, None, "model") for i in range(count)])
        conn.execute("CREATE TABLE other (x)")
    ctx.offered.on_session_start("s0", platform="cli")
    rec.state_db.full()
    writes = {"own": ("UPDATE sessions SET model_config = ? WHERE id = 's0'", lambda i: (str(i),)),
              "other_row": ("UPDATE sessions SET model_config = ? WHERE id = 's1'", lambda i: (str(i),)),
              "insert": ("INSERT INTO sessions VALUES (?, 'cli', 's0', 1.0, NULL, NULL, NULL)", lambda i: (f"n{i}",)),
              "other_table": ("INSERT INTO other VALUES (?)", lambda i: (i,))}
    medians = {}
    for case, (sql, args) in writes.items():
        samples = []
        for i in range(25):
            with sqlite3.connect(path) as conn:
                conn.execute(sql, args(i))
            start = time.perf_counter()
            ctx.offered.get_tool_schemas()
            samples.append((time.perf_counter() - start) * 1000)
        medians[case] = statistics.median(samples)
    print("SESSIONS ROOT", count, json.dumps(medians, sort_keys=True))
    last = rec.state_db.last
    assert last["s0"][-1] == "24" and all(f"n{i}" in last for i in range(25))
    assert last["s1"][-1] == "model"  # no root read s1's chain, so its change waits for one that does
    scale = 1 if os.environ.get("RECORDER_BUDGET_STRICT") == "1" else 4  # as test_turn_path_budget
    assert max(medians.values()) <= 5 * scale


@needs312
def test_fix_r2_06_row_outside_the_chain_is_recorded_at_its_own_root(lab):
    module, ctx = lab.load(lab.home())
    rec = _recorder()
    write_state_db(rec.state_db.path, [("X", "cli", None, FROZEN, None, None, None)])
    ctx.offered.on_session_start("X", platform="cli")
    with sqlite3.connect(rec.state_db.path) as conn:
        conn.execute("UPDATE sessions SET end_reason = 'user_exit' WHERE id = 'X'")
    rec.session = ""
    rec._before_root(None, "bg", None, {}, None)
    def ended():
        return [e for e in recorder_module_events(rec)
                if e["kind"] == "sessions" and (e["rows"].get("X") or [None] * 6)[5] == "user_exit"]
    rec.writer.drain(5)
    assert not ended()
    ctx.offered.get_status()
    rec.writer.drain(5)
    assert len(ended()) == 1


@needs312
def test_fix_r2_06_parent_changed_with_its_new_child_is_recorded(lab):
    module, ctx = lab.load(lab.home())
    rec = _recorder()
    write_state_db(rec.state_db.path, [("P", "cli", None, FROZEN, None, None, None)])
    rec.state_db.full()
    with sqlite3.connect(rec.state_db.path) as conn:
        conn.execute("INSERT INTO sessions VALUES ('C', 'cli', 'P', 2.0, NULL, NULL, NULL)")
        conn.execute("UPDATE sessions SET end_reason = 'compression' WHERE id = 'P'")
    rec.session = ""
    rec._before_root(None, "bg", None, {"session_id": "C"}, None)
    rec.writer.drain(5)
    rows = [e["rows"] for e in recorder_module_events(rec) if e["kind"] == "sessions"]
    assert any(isinstance(r.get("C"), list) for r in rows)
    assert any((r.get("P") or [None] * 6)[5] == "compression" for r in rows)


@needs312
def test_fix_r2_06_deleted_row_falls_back_to_the_full_diff(lab):
    module, ctx = lab.load(lab.home())
    rec = _recorder()
    write_state_db(rec.state_db.path, [("X", "cli", None, FROZEN, None, None, None),
                                       ("Y", "cli", None, FROZEN, None, None, None)])
    rec.state_db.full()
    with sqlite3.connect(rec.state_db.path) as conn:
        conn.execute("DELETE FROM sessions WHERE id = 'X'")
    rec.session = ""
    rec._before_root(None, "bg", None, {}, None)
    rec.writer.drain(5)
    assert any(e["kind"] == "sessions" and e["rows"].get("X") == "no_row" for e in recorder_module_events(rec))
    assert "X" not in rec.state_db.last and isinstance(rec.state_db.last["Y"], tuple)


@needs312
@pytest.mark.parametrize("link_error", [None, "EXDEV", "EPERM"])
def test_fix_r2_07_payload_pin_defers_copy_and_hash(lab, link_error):
    import errno
    home = lab.home()
    source = home / "lcm-large-outputs" / "pin.json"
    source.parent.mkdir()
    source.write_text("before")
    source.chmod(0o644)
    module = load_plugin(REPO, prefix="hermes_lcm_rec")
    lab.modules.append(module)
    prepare(module)
    rm = importlib.import_module(module.__name__ + ".recorder")
    release = threading.Event()
    snapshot, monitor, sha = rm.Recorder._snapshot, rm.Recorder._monitor_on, rm._sha256_file
    hashed, copies = [], []
    payload_copy = rm.Recorder._payload_copy
    def copy_on_writer(*args, **kwargs):
        copies.append(threading.current_thread().name)
        return payload_copy(*args, **kwargs)
    lab.mp.setattr(rm.Recorder, "_payload_copy", staticmethod(copy_on_writer))
    if link_error:
        lab.mp.setattr(os, "link", lambda *a, **kw: (_ for _ in ()).throw(OSError(getattr(errno, link_error), link_error)))
    def deferred(self, *args):
        assert release.wait(2)
        snapshot(self, *args)
    def at_monitor(self):
        pin = self.proc / "snapshot" / "large-outputs" / source.name
        assert (pin.stat().st_ino == source.stat().st_ino) is (link_error is None)
        assert source.stat().st_mode & 0o777 == 0o644
        replacement = source.with_suffix(".tmp")
        replacement.write_text("after")
        replacement.replace(source)
        release.set()
        monitor(self)
    def hash_on_writer(path):
        if path.name == source.name:
            hashed.append(threading.current_thread().name)
        return sha(path)
    lab.mp.setattr(rm.Recorder, "_snapshot", deferred)
    lab.mp.setattr(rm.Recorder, "_monitor_on", at_monitor)
    lab.mp.setattr(rm, "_sha256_file", hash_on_writer)
    try:
        lab.host.home = home
        lab.mp.setenv("LCM_RECORDER_ENABLED", "1")
        lab.mp.setenv("LCM_RECORDER_DIR", str(home / "lcm-recorder"))
        ctx = FakeCtx()
        module.register(ctx)
        lab.engines.append(ctx.offered)
        rec = _recorder()
        assert rec is not None
        assert rec.writer.drain(5)
        captured = rec.proc / "snapshot" / "large-outputs" / source.name
        assert captured.read_text() == "before"
        assert captured.stat().st_mode & 0o777 == 0o600
        assert hashed == ["lcm-recorder-writer"]
        if link_error is None:
            assert copies == ["lcm-recorder-writer"]
    finally:
        release.set()


@needs312
def test_fix_r2_c7_stopped_registration_avoids_lock(lab):
    module, ctx = lab.load(lab.home())
    rec = _recorder()
    with rec.lock:
        rec._fork_child()
        thread = threading.Thread(target=lambda: ctx.register_command("child", lambda: None), daemon=True)
        thread.start()
        thread.join(0.2)
        done = not thread.is_alive()
    thread.join(1)
    assert done


@needs312
def test_fix_r2_c8_cap_never_waits_for_host_lock(lab):
    module, ctx = lab.load(lab.home())
    rec = _recorder()
    rec.writer.drain(5)
    rec._atexit()
    def tick():
        with rec.writer.io:
            rec._admit(rec.max_bytes + 1)
    with rec.lock:
        thread = threading.Thread(target=tick, daemon=True)
        thread.start()
        thread.join(0.2)
        done = not thread.is_alive()
    thread.join(1)
    assert done
    rec.writer.drain(5)
    assert rec.stopped == "cap"


@needs312
def test_fix_r2_c9_blob_directories_and_fsync_order(lab):
    module, ctx = lab.load(lab.home())
    rec = _recorder()
    rm = importlib.import_module(module.__name__ + ".recorder")
    rec.writer.drain(5)
    order = []
    fsync, replace = os.fsync, os.replace
    def synced(fd):
        info = os.fstat(fd)
        order.append("directory" if stat.S_ISDIR(info.st_mode) else "file")
        return fsync(fd)
    def renamed(src, dst):
        order.append("rename")
        return replace(src, dst)
    lab.mp.setattr(os, "fsync", synced)
    lab.mp.setattr(os, "replace", renamed)
    with rec.writer.io:
        rec.writer._blob(rm.Blob("directory durability unique"))
    assert order == ["file", "rename", "directory", "directory"]


@needs312
def test_fix_r2_c10_checkpoint_logging_outside_lock(lab):
    module, ctx = lab.load(lab.home())
    rec = _recorder()
    rm = importlib.import_module(module.__name__ + ".recorder")
    seen = []
    lab.mp.setattr(rm, "_pin", lambda path: (_ for _ in ()).throw(OSError("pin failed")))
    lab.mp.setattr(rm.logger, "warning", lambda *args: seen.append(rec.lock._is_owned()))
    with rec.lock:
        rec._checkpoint(24)
    rec._log_pending()
    assert seen == [False]


@needs312
def test_fix_r2_c10_writer_death_releases_queued_sync(lab):
    module, ctx = lab.load(lab.home())
    rec = _recorder()
    rec.writer.drain(5)
    entered, release = threading.Event(), threading.Event()
    def die():
        entered.set()
        assert release.wait(2)
        raise SystemExit("queued-sync")
    rec.writer.offer(("call", die))
    assert entered.wait(60)
    waiter = threading.Event()
    rec.writer.offer(("sync", waiter), force=True)
    release.set()
    assert waiter.wait(60)
    assert rec.writer.dead is not None


@needs312
def test_fix_r2_c10_replay_restores_from_env(lab):
    module, ctx = lab.load(lab.home())
    ctx.offered.get_tool_schemas()
    rec = lab.stop()
    originals = []
    from tests import recorder_replay as rp
    load = rp.load_plugin
    def loaded(*args, **kwargs):
        module = load(*args, **kwargs)
        cls = importlib.import_module(module.__name__ + ".config").LCMConfig
        originals.append((cls, cls.__dict__["from_env"]))
        return module
    lab.mp.setattr(rp, "load_plugin", loaded)
    replay(rec.proc, plugin_root=REPO, workdir=lab.tmp / "restore-config", prepare=prepare)
    cls, original = originals[0]
    assert cls.__dict__["from_env"] is original


@needs312
def test_fix_r2_c11_legacy_identity_replayed(lab):
    yaml = pytest.importorskip("yaml")  # as test_fix_r1_15_config_file_changes_replayed
    home = lab.home()
    values = {"context": {"engine": "lcm", "other": "r3-unread-setting"},
              "plugins": {"enabled": ["hermes-lcm", "hermes-lcm-x"], "other": {"setting": "r3-unread-setting"}}}
    (home / "config.yaml").write_text(yaml.safe_dump(values))
    lab.mp.setattr(sys.modules["hermes_cli.config"], "load_config", lambda: values)
    module, ctx = lab.load(home)
    ctx.offered.get_status()
    rec = lab.stop()
    def prepared(module):
        prepare(module)
        config = sys.modules["hermes_cli.config"]
        config.load_config = lambda: yaml.safe_load((config.get_hermes_home() / "config.yaml").read_text())
    rep = replay(rec.proc, plugin_root=REPO, workdir=lab.tmp / "legacy-replay", prepare=prepared)
    assert rep.engines[1].name == "lcm"
    assert rep.diffs == []
    assert not any(b"r3-unread-setting" in path.read_bytes() for path in rec.proc.rglob("*") if path.is_file())


@needs312
def test_fix_r2_cq1_blob_fsynced_before_referring_event(lab):
    module, ctx = lab.load(lab.home())
    rec = _recorder()
    rm = importlib.import_module(module.__name__ + ".recorder")
    rec.writer.drain(5)
    order, real = [], os.fsync
    def synced(fd):
        st = os.fstat(fd)
        if not stat.S_ISDIR(st.st_mode):
            order.append(st.st_ino)
        return real(fd)
    with rec.writer.io:
        lab.mp.setattr(os, "fsync", synced)
        rec.writer._append({"kind": "fsync_probe", "body": rm.Blob("fsync reference unique")})
        rec.writer._tick(force=True)
        event_inode = os.fstat(rec.writer.segment.fileno()).st_ino
    assert len(order) >= 2
    assert order[0] != event_inode and order[-1] == event_inode


@needs312
def test_fix_r2_cq1_blob_cut_crosses_checkpoint(lab):
    module, ctx = lab.load(lab.home())
    rec = _recorder()
    rm = importlib.import_module(module.__name__ + ".recorder")
    rec._emit({"kind": "damaged", "value": rm.Blob("checkpoint damaged unique")}, single=True)
    through = rec.last_seq
    rec._emit({"kind": "checkpoint_sealed", "hours": 24, "through": through}, single=True)
    rec.writer.drain(5)
    event = next(e for e in recorder_module_events(rec) if e["kind"] == "damaged")
    sha = event["value"]["$b"]
    (rec.root / "blobs" / sha[:2] / sha).unlink()
    reader = importlib.import_module(module.__name__ + ".recorder_read")
    with pytest.raises(reader.RecordingError, match="checkpoint crosses blob_missing"):
        reader.read(rec.proc, checkpoint=24)


@needs312
@pytest.mark.parametrize("first", [{"session_id": "Y"}, {}])
def test_fix_r3_01_new_child_after_an_unrelated_root_reads_its_parent(lab, first):
    """One commit inserts C under P and ends P. A root elsewhere records the insert first; C's root still walks to P."""
    module, ctx = lab.load(lab.home())
    rec = _recorder()
    write_state_db(rec.state_db.path, [("P", "cli", None, FROZEN, None, None, None),
                                       ("Y", "cli", None, FROZEN, None, None, None)])
    rec.state_db.full()
    with sqlite3.connect(rec.state_db.path) as conn:
        conn.execute("INSERT INTO sessions VALUES ('C', 'cli', 'P', 2.0, NULL, NULL, NULL)")
        conn.execute("UPDATE sessions SET end_reason = 'compression' WHERE id = 'P'")
    rec.session = ""
    rec._before_root(None, "bg", None, first, None)
    rec._before_root(None, "bg", None, {"session_id": "C"}, None)
    rec.writer.drain(5)
    rows = [e["rows"] for e in recorder_module_events(rec) if e["kind"] == "sessions"]
    assert any(isinstance(r.get("C"), list) for r in rows)
    assert any((r.get("P") or [None] * 6)[5] == "compression" for r in rows)


@needs312
def test_fix_r3_02_write_error_death_releases_queued_sync(lab):
    module, ctx = lab.load(lab.home())
    rec = _recorder()
    rec.writer.drain(5)
    entered, release = threading.Event(), threading.Event()
    def fail():
        entered.set()
        assert release.wait(2)
        raise OSError("disk gone")
    rec.writer.offer(("call", fail))
    assert entered.wait(60)
    waiter = threading.Event()
    rec.writer.offer(("sync", waiter), force=True)
    release.set()
    assert waiter.wait(60)
    assert rec.writer.dead is not None and rec.writer.drain(5) is False


@needs312
def test_fix_r3_03_read_error_mid_look_rereads_every_row(lab):
    module, ctx = lab.load(lab.home())
    rec = _recorder()
    db = rec.state_db
    write_state_db(db.path, [("P", "cli", None, FROZEN, None, None, None), ("C", "cli", "P", FROZEN, None, None, None)])
    db.full()
    with sqlite3.connect(db.path) as conn:
        conn.execute("UPDATE sessions SET model_config = 'm' WHERE id = 'C'")
        conn.execute("UPDATE sessions SET end_reason = 'compression' WHERE id = 'P'")
    real, reads = db.conn, []
    class Flaky:
        def execute(self, sql, *args):
            if sql.endswith("WHERE id = ?"):
                reads.append(args)
                if len(reads) == 2:
                    raise sqlite3.OperationalError("database is locked")
            return real.execute(sql, *args)
    db.conn = Flaky()
    first = db.changes(["C"])
    assert first == {"C": "read_error"}
    second = db.changes(["C"])
    assert {row[0]: row[5] for row in second["$full"]}["P"] == "compression"
    from tests.recorder_replay import _StateServer
    (lab.tmp / "replay-state").mkdir()
    server = _StateServer(lab.tmp / "replay-state" / "state.db")
    server.full([["P", "cli", None, FROZEN, None, None, None], ["C", "cli", "P", FROZEN, None, None, None]])
    server.apply(first)
    server.apply(second)
    with sqlite3.connect(server.path) as conn:
        assert dict(conn.execute("SELECT id, end_reason FROM sessions")) == {"P": "compression", "C": None}
    conn.close()


@needs312
def test_fix_r3_05_cap_after_a_finished_engine_is_read_as_cap(lab):
    module, ctx = lab.load(lab.home())
    rec = _recorder()
    rec.writer.drain(5)
    rec.writer.sync = True
    rec.gone.append(10_000)
    rec._admit(rec.max_bytes + 1)
    assert rec.writer.drain(5)
    reader = importlib.import_module(module.__name__ + ".recorder_read")
    assert reader.read(rec.proc)["cause"] == "cap"


@needs312
def test_fix_r3_06_forked_child_returns_without_the_inherited_lock(lab):
    module, ctx = lab.load(lab.home())
    rec = _recorder()
    rm = importlib.import_module(module.__name__ + ".recorder")
    held, release, done = threading.Event(), threading.Event(), threading.Event()
    def hold():
        with rec.lock:
            held.set()
            release.wait(600)  # Outlast the caller's backstop so releasing cannot hide a deadlock.
    def child():
        frame = sys._getframe()
        for leave in (rec._discard, lambda c, f: rec._exit(c, f, "return", None)):
            rec._stack().append(rm._Entry(frame, frame.f_code, {"kind": "engine", "seq_enter": 1}, None, True, "x"))
            leave(frame.f_code, frame)
        done.set()
    holder = threading.Thread(target=hold, daemon=True)
    holder.start()
    assert held.wait(60)
    rec._fork_child()
    try:
        threading.Thread(target=child, daemon=True).start()
        assert done.wait(60)
    finally:
        release.set()
        holder.join(600)


@needs312
@pytest.mark.parametrize("change", ["replace", "delete"])
def test_fix_r3_08_replaced_or_deleted_state_db_is_noticed(lab, change):
    module, ctx = lab.load(lab.home())
    db = _recorder().state_db
    write_state_db(db.path, [("P", "cli", None, FROZEN, None, None, None)])
    db.full()
    assert db.changes(["P"]) is None
    if change == "replace":
        fresh = db.path.with_name("state.db.next")
        write_state_db(fresh, [("P", "cli", None, FROZEN, None, "user_exit", None)])
        os.replace(fresh, db.path)
        assert {row[0]: row[5] for row in db.changes(["P"])["$full"]}["P"] == "user_exit"
    else:
        db.path.unlink()
        assert db.changes(["P"]) == {"P": "no_database"}


@needs312
def test_fix_r3_09_chain_walk_reaches_as_deep_as_the_lineage_read(lab):
    module, ctx = lab.load(lab.home())
    db = _recorder().state_db
    write_state_db(db.path, [(f"s{i}", "cli", f"s{i - 1}" if i else None, FROZEN, None, "compression", None)
                             for i in range(258)])
    db.full()
    with sqlite3.connect(db.path) as conn:
        conn.execute("UPDATE sessions SET model_config = 'm' WHERE id = 's0'")
    conn.close()
    assert db.changes(["s257"])["s0"][6] == "m"


# #2263: each required-item regression also runs against the unmodified #2257 replayer.
@needs312
@pytest.mark.parametrize("site", ["start", "_snapshot", "_checkpoint", "_capture_payloads"])
def test_2263_01_disk_floor(lab, site):
    home = prepared_home(lab)
    payload = home / "lcm-large-outputs" / "floor.json"
    payload.parent.mkdir(exist_ok=True)
    payload.write_bytes(b"x" * 8192)
    module = load_plugin(REPO, prefix="hermes_lcm_rec")
    lab.modules.append(module)
    prepare(module)
    rm = importlib.import_module(module.__name__ + ".recorder")
    size = (home / "lcm.db").stat().st_size
    need = 8192 if site == "_capture_payloads" else size + (8192 if site in ("start", "_snapshot") else 0)
    real_usage = shutil.disk_usage
    def usage(path):
        if any(f.name == site for f in traceback.extract_stack()):
            return real_usage(path)._replace(free=need + rm.DISK_FLOOR - 1)
        return real_usage(path)
    lab.mp.setattr(shutil, "disk_usage", usage)
    lab.host.home = home
    lab.mp.setenv("LCM_RECORDER_ENABLED", "1")
    lab.mp.setenv("LCM_RECORDER_DIR", str(home / "lcm-recorder"))
    ctx = FakeCtx()
    module.register(ctx)
    lab.engines.append(ctx.offered)
    rec = _recorder()
    assert rec is not None
    assert rec.writer.drain(10)
    assert isinstance(ctx.offered.get_status(), dict)
    if site in ("start", "_snapshot"):
        assert rec.stopped == "disk_floor"
        status = json.loads((rec.proc / "STATUS.json").read_text())
        assert status["first_cause"]["cause"] == "disk_floor"
        assert all(e["kind"] == "cap" for e in recorder_module_events(rec))
        assert not (rec.proc / "snapshot" / "lcm.db").exists()
    elif site == "_checkpoint":
        rec._checkpoint(24)
        rec.writer.drain(10)
        assert rec.counters["recorder.checkpoint_skipped"] == 1
        assert rec.last_checkpoint is None
    else:
        assert rec.counters["recorder.payload_copy_skipped"] == 1
        assert rec.payload_snapshot["cause"] == "disk_floor"
        assert not (rec.proc / "snapshot" / "large-outputs" / payload.name).exists()


@needs312
def test_2263_02_replay_blocks_direct_model_calls(lab):
    home = lab.home()
    module, ctx = lab.load(home)
    ctx.offered.on_session_start("model", platform="cli")
    ctx.hooks["post_llm_call"][0](session_id="model", platform="cli", conversation_history=[
        {"role": "user", "content": "ledger balance 42"}])
    expand = importlib.import_module(module.__name__ + ".expand_query_tools")
    lab.mp.setattr(expand, "_synthesize_expansion_answer", lambda **kw: "balance 42")
    result = json.loads(ctx.tools["lcm_expand_query"]({"prompt": "What balance?", "query": "ledger"}))
    assert result.get("answer") == "balance 42", result
    rec = lab.stop()
    fake = lab.tmp / "fake-host"
    package = fake / "agent"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    sentinel = lab.tmp / "model-was-called"
    (package / "auxiliary_client.py").write_text(
        f"from pathlib import Path\ndef call_llm(**kw):\n    Path({str(sentinel)!r}).write_text('called')\n"
        "    raise TimeoutError('fake model')\n")
    for name in ("agent", "agent.auxiliary_client"):
        lab.mp.delitem(sys.modules, name, raising=False)
    rep = replay(rec.proc, plugin_root=REPO, workdir=lab.tmp / "blocked", host_path=fake, prepare=prepare)
    assert not sentinel.exists()
    assert rep.blocked_calls == 1
    assert any(d[0] == "blocked_model" for d in rep.diffs)
    assert "agent.auxiliary_client" not in sys.modules


@needs312
@pytest.mark.parametrize("source", ["effective", "env", "config_file"])
def test_2263_03_extraction_paths_are_contained(lab, source):
    module, ctx = lab.load(lab.home())
    ctx.offered.get_status()
    rec = lab.stop()
    escape = lab.tmp / "outside-extractions"
    def mutate(recording, reader):
        start = recording["process_start"]
        if source == "effective":
            start["config"]["extraction_enabled"] = True
            start["config"]["extraction_output_path"] = str(escape)
        elif source == "env":
            recording["events"].insert(1, {"kind": "env", "values": {"LCM_EXTRACTION_OUTPUT_PATH": str(escape)}})
        else:
            recording["events"].insert(1, {"kind": "config_files", "files": {
                str(Path(start["hermes_home"]) / "config.yaml"): {
                    "values": {"lcm": {"extraction_enabled": True, "extraction_output_path": str(escape)}}}}})
    with pytest.raises(ValueError, match="outside replay home"):
        replay(rec.proc, plugin_root=REPO, workdir=lab.tmp / "contained", prepare=prepare, mutate=mutate)
    assert not escape.exists()


def test_2263_04_longest_home_mapping(tmp_path):
    from tests.recorder_replay import _replay_path
    old = tmp_path / "original"
    profile = old / "profiles" / "worker"
    home = tmp_path / "replay"
    start = {"db_path": str(old / "lcm.db"), "hermes_home": str(old),
             "replay_homes": {str(profile): str(home / "profile-0")}}
    assert _replay_path(profile / "out", start, home) == str(home / "profile-0" / "out")


@needs312
def test_2263_05_second_registration_replays(lab):
    home = prepared_home(lab)
    _, first = lab.load(home)
    _, second = lab.load(home)
    for ctx in (first, second):
        ctx.offered.on_session_start("second", platform="cli")
        ctx.offered.should_compress(100)
    rec = lab.stop()
    rep = replay(rec.proc, plugin_root=REPO, workdir=lab.tmp / "registrations", prepare=prepare)
    assert not rep.diffs
    assert len(rep.engines) == 2
    assert rep.engines[1] is not rep.engines[2]


@needs312
def test_2263_05_foreign_add_records_nothing(lab):
    _, first = lab.load(lab.home())
    rec = _recorder()
    other = type(first.offered)(hermes_home=str(lab.home("foreign")))
    lab.engines.append(other)
    assert other not in rec.engines
    other._db_path = str(lab.tmp / "foreign.db")
    rec.writer.drain(5)
    seq, count = rec.last_seq, len(rec.engines)
    ctx = FakeCtx()
    rec.add(ctx, other)
    assert rec.last_seq == seq
    assert len(rec.engines) == count
    assert "register_hook" not in vars(ctx)


@needs312
def test_2263_06_new_ledger_salt_replays(lab):
    home = lab.home()
    module, ctx = lab.load(home)
    ctx.offered.on_session_start("new-ledger", platform="cli")
    ctx.hooks["post_llm_call"][0](session_id="new-ledger", platform="cli", conversation_history=[
        {"role": "user", "content": "new ledger fact"}])
    ctx.offered.shutdown()
    rec = lab.stop()
    assert rec.snapshot["state"] == "no_database"
    rep = replay(rec.proc, plugin_root=REPO, workdir=lab.tmp / "ledger-replay", prepare=prepare)
    expected, actual = store_rows(home / "lcm.db"), store_rows(rep.store)
    for table in ("ledger_meta", "ledger_emissions", "occurrence_bindings", "stamp_observations"):
        assert expected[table] == actual[table], table
    assert not rep.diffs


@needs312
def test_2263_07_real_clock_replays_a_day_later(lab):
    home = prepared_home(lab)
    _, ctx = lab.load(home)
    ctx.offered.on_session_start("clock", platform="cli", conversation_id="clock-conversation")
    ctx.hooks["post_llm_call"][0](session_id="clock", platform="cli", conversation_history=[
        {"role": "user", "content": "clocked fact"}])
    ctx.offered.shutdown()
    rec = lab.stop()
    wall = time.time
    lab.mp.setattr(time, "time", lambda: wall() + 86400)
    seen = []
    def prepared(module):
        prepare(module)
        cls = importlib.import_module(module.__name__ + ".engine").LCMEngine
        original = cls.on_session_start
        def start(self, *args, **kwargs):
            seen.append(time.time())
            return original(self, *args, **kwargs)
        lab.mp.setattr(cls, "on_session_start", start)
    rep = replay(rec.proc, plugin_root=REPO, workdir=lab.tmp / "clock-replay", prepare=prepared)
    roots = [e for e in rep.rec["roots"] if e["name"] == "on_session_start"]
    assert abs(seen[0] - roots[0]["t_enter"][0]) < 2
    assert not compare_stores(home / "lcm.db", rep.store)
    assert not rep.diffs


def test_2263_08_real_embedding_table_excluded(tmp_path):
    a, b = tmp_path / "a.db", tmp_path / "b.db"
    for path, value in ((a, "original"), (b, "different")):
        with sqlite3.connect(path) as conn:
            conn.execute("CREATE TABLE lcm_embedding_vectors (vector TEXT)")
            conn.execute("INSERT INTO lcm_embedding_vectors VALUES (?)", (value,))
        conn.close()
    assert compare_stores(a, b) == {}


@needs312
def test_2263_08_fresh_table_inventory(lab):
    from tests.recorder_replay import EXCLUDED_TABLE_PREFIXES
    home = prepared_home(lab)
    bootstrap = importlib.import_module(lab.modules[-1].__name__ + ".db_bootstrap")
    with sqlite3.connect(home / "lcm.db") as conn:
        for ensure in (bootstrap.ensure_embedding_tables, bootstrap.ensure_chunk_tables,
                       bootstrap.ensure_assertion_tables, bootstrap.ensure_entity_tables):
            ensure(conn)
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    conn.close()
    compared = {"messages", "metadata", "summary_nodes", "summary_node_provenance", "node_message_links",
                "node_parent_links", "session_graphs", "lcm_migration_state", "lcm_lifecycle_state",
                "ledger_meta", "ledger_emissions", "occurrence_bindings", "stamp_observations", "lineage_marks", "ingest_views",
                "host_uid_bindings", "session_lineage", "message_relations", "lcm_query_corpus_state",
                "lcm_query_views", "lcm_query_view_sources", "lcm_query_view_versions"}
    assert {t for t in tables if not t.startswith(EXCLUDED_TABLE_PREFIXES)} <= compared
    assert all(t.startswith(EXCLUDED_TABLE_PREFIXES) for t in tables if t.startswith("lcm_embedding_"))


@needs312
def test_2263_09_summary_key_miss_is_difference(recorded, lab):
    def mutate(recording, reader):
        summary = next(e for e in recording["events"] if e["kind"] == "summary")
        summary["args"]["prompt_sha256"] = "mutated-prompt"
    rep = replay(recorded["proc"], plugin_root=REPO, workdir=lab.tmp / "key-miss", prepare=prepare, mutate=mutate)
    assert rep.key_misses == 1
    assert any(d[0] == "summary_key_miss" for d in rep.diffs)


def _record_and_replay_3752(recorded, scripts, *, change=None):
    """Summarize a text once per script (the same text, or one each with ``change``), then again from the recorded replies. A reply is ``(text, fault,
    seconds)``. The seconds are recorded as unknown, as without a budget, so level 2's limit differs in the replay."""
    module = recorded["module"]
    escalation = importlib.import_module(module.__name__ + ".escalation")
    attempt = importlib.import_module(module.__name__ + ".summary_attempt")
    replayer, live = Replayer({"events": []}, module, recorded["ctx"], recorded["reader"], None), escalation._invoke_summary_attempt
    replies = iter([reply for script in scripts for reply in script])

    def invoke(prompt, max_tokens, model="", timeout=None, reasoning_effort="", *, budget=None):
        reply, fault, seconds = next(replies)
        args = {"prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(), "model": model, "max_tokens": max_tokens}
        event = {"kind": "summary", "args": args, "result": {"text": reply, "fault": fault, "contract": "", "route": {},
                                                             "error": None, "timing": [0.0, None, False]}}
        replayer.pool[replayer._key(args)].append(event)
        roots[-1].append(event)
        return attempt.SummaryAttempt(text=reply, error=None, route={}, contract="", fault=fault,
                                      timing=attempt.SummaryTiming(0.0, seconds, False))

    def summarize(n):
        text = "Decisions and their details. " * 60 + ("" if change is None else f"Part {n}.")
        return escalation.summarize_with_escalation(text, escalation.count_tokens(text), 80, model="a",
                                                    fallback_models=["b"], timeout=60)[0]
    roots, got = [], []
    try:
        escalation._invoke_summary_attempt = invoke
        for n in range(len(scripts)):
            roots.append([])
            got.append(summarize(n))
        if change is not None:
            change(replayer, roots)
        escalation._invoke_summary_attempt = replayer.summary
        for n, root in enumerate(roots):
            replayer.root_attempts = deque(root)
            assert summarize(n) == got[n]
            assert not replayer.root_attempts
    finally:
        escalation._invoke_summary_attempt = live
    return replayer.key_misses, [[event["args"]["max_tokens"] for event in root] for root in roots]


LONG_3752 = ("Decisions and their details. " * 70, "", 1.0)  # not shorter than the source: not accepted


@needs312
@pytest.mark.parametrize("scripts,limits", [
    # two summaries of the same text: the second one's limit is the one that the first asks for in the replay
    ([[(None, "no_hint", 1.0), (None, "cut_at_limit", 59.0), (None, "no_hint", 1.0), ("first", "", 1.0)],
      [(None, "no_hint", 1.0), (None, "cut_at_limit", 1.0), (None, "no_hint", 1.0), ("second", "", 1.0)]],
     [[160, 160, 80, 80], [160, 160, 80, 160]]),
    # another model's text is not accepted: level 2 of the last model, which was cut, still follows
    ([[LONG_3752, (None, "cut_at_limit", 59.0), (None, "no_hint", 1.0), ("done", "", 1.0)]], [[160, 160, 80, 80]]),
    ([[(None, "no_hint", 1.0), (None, "cut_at_limit", 59.0), LONG_3752, ("done", "", 1.0)]], [[160, 160, 80, 80]]),
], ids=["same-text-twice", "level-1-not-shorter", "level-2-not-shorter"])
def test_3752_a_replay_accepts_another_limit_after_a_cut_reply(recorded, lab, scripts, limits):
    assert _record_and_replay_3752(recorded, scripts) == (0, limits)


@needs312
@pytest.mark.parametrize("root,call", [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 2)],
                         ids=["level-1", "level-1-cut", "other-model", "level-2-neither-limit", "next-summary", "level-2-not-cut"])
def test_3752_a_replay_reports_every_other_limit(recorded, lab, root, call):
    """Only level 2 of the last model, if it was cut, may differ, and only between its usual and its larger limit."""
    def change(replayer, roots):
        event = roots[root][call]
        replayer.pool[replayer._key(event["args"])].remove(event)
        event["args"]["max_tokens"] += 7
        replayer.pool[replayer._key(event["args"])].append(event)
    scripts = [[(None, "no_hint", 1.0), (None, "cut_at_limit", 1.0), (None, "no_hint", 1.0), ("first", "", 1.0)],
               [(None, "no_hint", 1.0), (None, "no_hint", 1.0), ("second", "", 1.0)]]
    assert _record_and_replay_3752(recorded, scripts, change=change)[0] == 1


@needs312
@pytest.mark.parametrize("requested, misses", [(80, 0), (160, 0), (167, 1)])
def test_3752_a_replay_checks_the_requested_limit_too(lab, requested, misses):
    module, ctx = lab.load(lab.home(), summary=lambda prompt, max_tokens, **kw: "text")
    escalation = importlib.import_module(module.__name__ + ".escalation")
    escalation._invoke_summary_attempt("prompt text", 160, model="m")
    rec = _recorder()
    rec.writer.drain(5)
    reader = importlib.import_module(module.__name__ + ".recorder_read")
    event = dict(next(e for e in reader.read(rec.proc)["roots"] if e["kind"] == "bg"), kind="summary")
    replayer = Replayer({"events": [event]}, module, ctx, reader, None)
    replayer.root_attempts.append(event)
    escalation._summary_call.level_2_limits = (80, 160)
    try:
        replayer.summary("prompt text", requested, model="m")
    finally:
        escalation._summary_call.level_2_limits = None
    assert (replayer.key_misses, replayer.served) == (misses, 1)


@needs312
def test_3752_the_fault_of_a_cut_reply_is_recorded_and_replayed(lab):
    def summary(prompt, max_tokens, **kw):
        escalation._summary_call.contract, escalation._summary_call.fault = "envelope", "cut_at_limit"
    module, ctx = lab.load(lab.home(), summary=summary)
    escalation = importlib.import_module(module.__name__ + ".escalation")
    assert escalation._invoke_summary_attempt("prompt text", 77, model="m").fault == "cut_at_limit"
    rec = _recorder()
    rec.writer.drain(5)
    reader = importlib.import_module(module.__name__ + ".recorder_read")
    event = next(e for e in reader.read(rec.proc)["roots"] if e["kind"] == "bg")
    assert event["result"]["fault"] == "cut_at_limit"
    replayer = Replayer({"events": [dict(event, kind="summary")]}, module, ctx, reader, None)
    assert replayer.summary("prompt text", 77, model="m").fault == "cut_at_limit"


@needs312
@pytest.mark.parametrize("cause", ["ctx_capture_unavailable", "uncapturable"])
def test_2263_10_registration_loss_cuts_prefix(lab, cause):
    module, ctx = lab.load(lab.home())
    rec = _recorder()
    ctx.offered.get_status()
    before = rec.last_seq
    if cause == "ctx_capture_unavailable":
        class ReadOnlyCtx:
            __slots__ = ()
            def register_hook(self, *args):
                pass
        rec.capture_ctx(ReadOnlyCtx())
    else:
        rec._register("tool", ("uncapturable", len), {})
    ctx.offered.get_status()
    assert rec.writer.drain(5)
    reader = importlib.import_module(module.__name__ + ".recorder_read")
    assert rec.lost == 1
    assert any(e.get("lost_observation") == cause for e in reader.load_events(rec.proc))
    reading = reader.read(rec.proc)
    assert reading["prefix_end"] <= before
    assert reading["cause"] == cause


@needs312
@pytest.mark.parametrize("attr", ["_foreground_rebind_session_id", "_foreground_rebind_parent_session_id"])
def test_2263_11_foreground_rebind_rows(lab, attr):
    home = lab.home()
    state_row(home, "active")
    state_row(home, "rebind")
    module, ctx = lab.load(home)
    ctx.offered.on_session_start("active", platform="cli")
    rec = _recorder()
    setattr(ctx.offered, attr, "rebind")
    with sqlite3.connect(home / "state.db") as conn:
        conn.execute("UPDATE sessions SET end_reason='outside-chain' WHERE id='rebind'")
    conn.close()
    ctx.offered.get_status()
    rec.writer.drain(5)
    reader = importlib.import_module(module.__name__ + ".recorder_read")
    rows = [e["rows"] for e in reader.read(rec.proc)["events"] if e["kind"] == "sessions"]
    assert any(r.get("rebind", [None] * 6)[5] == "outside-chain" for r in rows)


@needs312
def test_2263_12_command_context_uses_bound_profile(lab):
    import types
    module, ctx = lab.load(lab.home())
    config = importlib.import_module(module.__name__ + ".config")
    mapping = dict(os.environ, HERMES_SESSION_ID="bound-session", HERMES_SESSION_KEY="bound-key",
                   HERMES_SESSION_PROFILE="bound-profile")
    scope = types.ModuleType("agent.secret_scope")
    scope.serves_routed_profile = lambda: True
    scope.current_secret_scope = lambda: mapping
    scope.current_secret_scope_home = lambda: str(lab.host.home)
    import agent
    lab.mp.setattr(agent, "secret_scope", scope, raising=False)
    lab.mp.setitem(sys.modules, "agent.secret_scope", scope)
    lab.mp.setitem(sys.modules, "gateway.session_context", None)
    for name in ("HERMES_SESSION_ID", "HERMES_SESSION_KEY", "HERMES_SESSION_PROFILE"):
        lab.mp.setenv(name, "wrong-global")
    ctx.commands["lcm"]("status")
    rec = lab.stop()
    reader = importlib.import_module(module.__name__ + ".recorder_read")
    command = next(e for e in reader.read(rec.proc)["roots"] if e["kind"] == "command")
    for name in ("HERMES_SESSION_ID", "HERMES_SESSION_KEY", "HERMES_SESSION_PROFILE"):
        assert command["context"][name] == config.lcm_env_get(name) == module._session_context_value(name)


@needs312
def test_2263_13_command_profile_refusal_replays(lab):
    module, ctx = lab.load(lab.home())
    import types
    constants = types.ModuleType("hermes_constants")
    constants.profile_name_for_home = lambda home: "recorded-profile" if Path(home) == lab.host.home else ""
    lab.mp.setitem(sys.modules, "hermes_constants", constants)
    lab.host.context.update(HERMES_SESSION_ID="s", HERMES_SESSION_PROFILE="other-profile")
    result = ctx.commands["lcm"]("status")
    assert "profile" in str(result).lower(), result
    rec = lab.stop()
    rep = replay(rec.proc, plugin_root=REPO, workdir=lab.tmp / "profile-refusal", prepare=prepare)
    assert rep.compared == 1
    assert not rep.diffs


@needs312
def test_2263_14_replay_host_load_config_reads_restored_yaml(lab):
    yaml = pytest.importorskip("yaml")
    home = lab.home()
    values = {"lcm": {"context_threshold": 0.73}, "context": {"engine": "lcm"}}
    (home / "config.yaml").write_text(yaml.safe_dump(values))
    # Model the recording host even when this test runs against the old harness for red proof.
    lab.mp.setattr(sys.modules["hermes_cli.config"], "load_config", lambda: values)
    module, ctx = lab.load(home)
    identity = importlib.import_module(module.__name__ + ".plugin_identity")
    assert identity.load_hermes_config()["lcm"] == values["lcm"]
    ctx.offered.get_status()
    rec = lab.stop()
    seen = []
    def prepared(module):
        prepare(module)
        identity = importlib.import_module(module.__name__ + ".plugin_identity")
        seen.append(identity.load_hermes_config())
    rep = replay(rec.proc, plugin_root=REPO, workdir=lab.tmp / "host-config", prepare=prepared)
    assert seen == [values]
    assert rep.engines[1].name == "lcm"
    assert rep.compared == 1
    assert not rep.diffs


@needs312
@pytest.mark.parametrize("reader_state", ["missing", "raises"])
def test_2263_15_replay_reader_comes_from_harness(lab, reader_state):
    module, ctx = lab.load(lab.home())
    ctx.offered.get_tool_schemas()  # get_status includes paths that differ in the copied tree
    rec = lab.stop()
    plugin_root = lab.tmp / "plugin-copy"
    shutil.copytree(REPO, plugin_root, ignore=shutil.ignore_patterns(
        ".git", "__pycache__", ".pytest_cache", ".ruff_cache"))
    reader = plugin_root / "recorder_read.py"
    if reader_state == "missing":
        reader.unlink()
    else:
        reader.write_text("raise RuntimeError('replayed tree reader must not be imported')\n")
    rep = replay(rec.proc, plugin_root=plugin_root, workdir=lab.tmp / "harness-reader", prepare=prepare)
    assert Path(rep.reader.__file__).resolve() == REPO / "recorder_read.py"
    assert rep.compared == 1
    assert not rep.diffs


@needs312
@pytest.mark.parametrize("name", ["lcm_expand_query", "lcm_grep"])
def test_2263_16_dispatch_tool_return_exclusion(lab, name):
    _, ctx = lab.load(lab.home())
    ctx.offered.on_session_start("empty", platform="cli")
    result = json.loads(ctx.offered.handle_tool_call(name, {"prompt": "What balance?", "query": "absent"}))
    assert "error" not in result, result
    rec = lab.stop()
    roots = []
    def mutate(recording, reader):
        root = next(e for e in recording["events"] if e.get("name") == "handle_tool_call")
        assert root["kind"] == "engine" and root["status"] == "return"
        root["result"] = "mutated tool return"
        roots.append(root["seq_enter"])
    rep = replay(rec.proc, plugin_root=REPO, workdir=lab.tmp / "dispatch", prepare=prepare, mutate=mutate)
    assert rep.blocked_calls == 0
    differences = [d for d in rep.diffs if d[:3] == (roots[0], "handle_tool_call", "result")]
    assert bool(differences) == (name != "lcm_expand_query"), rep.diffs


@needs312
@pytest.mark.parametrize("change", ["add", "rebind"])
def test_2263_17_home_change_cuts_prefix(lab, change):
    home, other_home = lab.home(), lab.home("other")
    state_row(home, "shared-session", source="first-home")
    state_row(other_home, "shared-session", source="second-home")
    module, ctx = lab.load(home)
    rec = _recorder()
    if change == "add":
        engine = type(ctx.offered)(hermes_home=str(other_home))
        lab.engines.append(engine)
        engine._db_path = ctx.offered._db_path
        rec.add(FakeCtx(), engine)
    else:
        engine = ctx.offered
        engine._hermes_home = str(other_home)
    engine._session_id = "shared-session"
    state_row(home, "shared-session", source="wrong-home-after-start")
    for _ in range(2):
        engine.get_tool_schemas()
    assert rec.writer.drain(5)
    assert rec.stopped is None
    assert rec.counters["recorder.hermes_home_changed"] == 1
    assert rec.counters["recorder.coverage_lost"] == 1
    reader = importlib.import_module(module.__name__ + ".recorder_read")
    events = reader.load_events(rec.proc)
    loss = next(e for e in events if e.get("lost_observation") == "hermes_home_changed")
    roots = [e for e in events if e.get("name") == "get_tool_schemas" and e.get("engine") == rec.engines[engine]]
    assert len(roots) == 2  # diagnosis continues after the loss
    assert loss["seq"] <= roots[0]["seq_enter"]
    assert not any(e["kind"] == "sessions" and e["seq"] > loss["seq"] for e in events)
    reading = reader.read(rec.proc)
    assert reading["prefix_end"] <= roots[0]["seq_enter"]
    assert reading["cause"] == "hermes_home_changed"


@needs312
def test_2263_17_same_home_registration_keeps_coverage(lab):
    home = lab.home()
    _, first = lab.load(home)
    alias = lab.tmp / "same-home-link"
    alias.symlink_to(home, target_is_directory=True)
    _, second = lab.load(alias)
    rec = _recorder()
    for ctx in (first, second):
        ctx.offered.get_tool_schemas()
    rec = lab.stop()
    assert rec.counters["recorder.hermes_home_changed"] == 0
    assert rec.counters["recorder.coverage_lost"] == 0
    rep = replay(rec.proc, plugin_root=REPO, workdir=lab.tmp / "same-home", prepare=prepare)
    assert len(rep.engines) == 2
    assert not rep.diffs


@needs312
def test_2263_s5_replay_root_timeout_restores_environment(lab):
    from tests import recorder_replay as rr
    module, ctx = lab.load(lab.home())
    ctx.offered.get_status()
    rec = lab.stop()
    release = threading.Event()
    lab.mp.setattr(rr, "ROOT_TIMEOUT", 0.02)
    env = {k: v for k, v in os.environ.items() if k.startswith("LCM_")}
    wall = time.time
    missing = object()
    agent = importlib.import_module("agent")
    saved_module = sys.modules.get("agent.auxiliary_client", missing)
    saved_attribute = vars(agent).get("auxiliary_client", missing)
    def prepared(module):
        prepare(module)
        cls = importlib.import_module(module.__name__ + ".engine").LCMEngine
        lab.mp.setattr(cls, "get_status", lambda self: release.wait(10))
    try:
        with pytest.raises(TimeoutError, match="replay root timed out"):
            replay(rec.proc, plugin_root=REPO, workdir=lab.tmp / "timeout", prepare=prepared)
        assert {k: v for k, v in os.environ.items() if k.startswith("LCM_")} == env
        assert time.time is wall
    finally:
        release.set()
        if saved_module is missing:
            sys.modules.pop("agent.auxiliary_client", None)
        else:
            sys.modules["agent.auxiliary_client"] = saved_module
        if saved_attribute is missing:
            vars(agent).pop("auxiliary_client", None)
        else:
            agent.auxiliary_client = saved_attribute

    assert sys.modules.get("agent.auxiliary_client", missing) is saved_module
    assert vars(agent).get("auxiliary_client", missing) is saved_attribute


@needs312
def test_2263_s4_exception_unwind_budget(lab):
    def unwind(depth):
        if depth:
            return unwind(depth - 1)
        raise ValueError("unwind workload")
    def batch():
        start = time.perf_counter()
        for _ in range(10000):
            try:
                unwind(8)
            except ValueError:
                pass
        return time.perf_counter() - start
    off = statistics.median(batch() for _ in range(5))
    lab.load(lab.home())
    on = statistics.median(batch() for _ in range(5))
    overhead = (on - off) / 90000 * 1_000_000
    print("RECORDER UNWIND BUDGET", json.dumps({"off_s": off, "on_s": on, "overhead_us_per_frame": overhead}))
    scale = 1 if os.environ.get("RECORDER_BUDGET_STRICT") == "1" else 4
    assert on <= off * 20 + 0.5 * scale


# PR #2269, review round 1: these regressions run against fd0ed824 for red proof.
@needs312
@pytest.mark.parametrize("registrations", [1, 2])
def test_2269_r1_symlink_home_replays_without_extra_database(lab, registrations):
    home = lab.home()
    alias = lab.tmp / "home-link"
    alias.symlink_to(home, target_is_directory=True)
    for _ in range(registrations):
        _, ctx = lab.load(alias)
    ctx.offered.get_status()
    rec = lab.stop()
    rep = replay(rec.proc, plugin_root=REPO, workdir=lab.tmp / "symlink-replay", prepare=prepare)
    assert rep.diffs == []
    assert rep.rec["process_start"]["hermes_home"] == str(alias)
    assert list(rep.store.parent.rglob("lcm.db")) == [rep.store]
    assert all(Path(e._hermes_home) == rep.store.parent for e in rep.engines.values())


@needs312
def test_2269_r2_registration_env_becomes_the_env_baseline(lab):
    """A second registration under other LCM_* values, then a root under the first values: replay applies the
    registration's environment, so the recorder must emit an env event that restores the first values."""
    lab.mp.setenv("LCM_CONTEXT_THRESHOLD", "0.75")
    home = lab.home()
    _, first = lab.load(home)
    first.offered.get_status()
    rec = _recorder()
    lab.mp.setenv("LCM_CONTEXT_THRESHOLD", "0.42")
    lab.load(home)
    lab.mp.setenv("LCM_CONTEXT_THRESHOLD", "0.75")
    first.offered.get_status()
    assert rec.writer.drain(5)
    events = recorder_module_events(rec)
    last = max(i for i, e in enumerate(events) if e["kind"] == "register")
    assert events[last]["env"].get("LCM_CONTEXT_THRESHOLD") == "0.42"
    assert any(e["kind"] == "env" and e["values"].get("LCM_CONTEXT_THRESHOLD") == "0.75" for e in events[last + 1:])
    rec = lab.stop()
    rep = replay(rec.proc, plugin_root=REPO, workdir=lab.tmp / "registration-env", prepare=prepare)
    assert rep.diffs == []


@needs312
def test_2269_r1_registration_captures_changed_yaml(lab):
    yaml = pytest.importorskip("yaml")
    home = lab.home()
    engines = []
    for threshold in (0.75, 0.42):
        (home / "config.yaml").write_text(yaml.safe_dump({"lcm": {"context_threshold": threshold}}))
        _, ctx = lab.load(home)
        engines.append(ctx.offered)
    expected = [e._config.context_threshold for e in engines]
    assert expected == [0.75, 0.42]
    ctx.offered.get_tool_schemas()
    rec = lab.stop()
    rep = replay(rec.proc, plugin_root=REPO, workdir=lab.tmp / "registration-yaml", prepare=prepare)
    assert [e._config.context_threshold for e in rep.engines.values()] == expected
    assert rep.diffs == []


@needs312
def test_2269_r1_refused_snapshot_is_not_replayable(lab, caplog):
    module = load_plugin(REPO, prefix="hermes_lcm_rec")
    lab.modules.append(module)
    prepare(module)
    rm = importlib.import_module(module.__name__ + ".recorder")
    lab.mp.setattr(rm, "_disk_room", lambda *args: False)
    home = lab.home()
    lab.host.home = home
    lab.mp.setenv("LCM_RECORDER_ENABLED", "1")
    lab.mp.setenv("LCM_RECORDER_DIR", str(home / "lcm-recorder"))
    with caplog.at_level(logging.INFO):
        ctx = FakeCtx()
        module.register(ctx)
    lab.engines.append(ctx.offered)
    rec = _recorder()
    assert rec.writer.drain(5)
    assert rec.snapshot == {"state": "refused", "cause": "disk_floor"}
    assert not (rec.proc / "STATUS.json").exists()  # injected refusal covers diagnostics too
    reader = importlib.import_module(module.__name__ + ".recorder_read")
    with pytest.raises(reader.RecordingError, match="not replayable"):
        reader.read(rec.proc)
    assert "LCM recorder on:" not in caplog.text
    assert "refused" in caplog.text and "disk_floor" in caplog.text


class _ReadOnlyRecorderCtx(FakeCtx):
    def __setattr__(self, name, value):
        if name == "register_hook":
            raise AttributeError("read-only registrar")
        super().__setattr__(name, value)


@needs312
def test_2269_r1_late_capture_loss_preserves_prefix_and_checkpoint(lab):
    module, ctx = lab.load(prepared_home(lab))
    rec = _recorder()
    ctx.offered.get_tool_schemas()
    rec._checkpoint(24)
    assert rec.writer.drain(5)
    rec.capture_ctx(_ReadOnlyRecorderCtx())
    ctx.offered.get_status()
    rec = lab.stop()
    reader = importlib.import_module(module.__name__ + ".recorder_read")
    loss = next(e for e in reader.load_events(rec.proc) if e.get("lost_observation") == "ctx_capture_unavailable")
    reading = reader.read(rec.proc)
    assert reading["status"]["replayable"] is False
    assert reading["cause"] == "ctx_capture_unavailable"
    assert reading["prefix_end"] == loss["seq"] - 1
    assert [e["name"] for e in reading["roots"]] == ["get_tool_schemas"]
    assert all(max(reader._seqs(e)) < loss["seq"] for e in reading["events"])
    checkpoint = reader.read(rec.proc, checkpoint=24)
    assert checkpoint["sealed"]["through"] < loss["seq"]
    assert checkpoint["roots"]
    with sqlite3.connect(rec.proc / "checkpoint" / "24" / "lcm.db") as conn:
        assert conn.execute("PRAGMA quick_check").fetchone() == ("ok",)


@needs312
def test_2269_r1_missing_payloads_still_refused_after_late_loss(lab):
    module, ctx = lab.load(lab.home())
    ctx.offered.get_tool_schemas()
    rec = _recorder()
    assert rec.writer.drain(5)
    rec.snapshot["payloads"] = "payloads_missing"
    rec.capture_ctx(_ReadOnlyRecorderCtx())
    rec = lab.stop()
    reader = importlib.import_module(module.__name__ + ".recorder_read")
    with pytest.raises(reader.RecordingError, match="not replayable"):
        reader.read(rec.proc)


@needs312
def test_2269_r1_first_registration_capture_loss_is_refused(lab):
    module, ctx = lab.load(lab.home(), ctx=_ReadOnlyRecorderCtx())
    ctx.offered.get_tool_schemas()
    rec = lab.stop()
    reader = importlib.import_module(module.__name__ + ".recorder_read")
    with pytest.raises(reader.RecordingError, match="not replayable"):
        reader.read(rec.proc)


@needs312
def test_2269_r1_capture_loss_without_boundary_is_refused(lab):
    module, ctx = lab.load(lab.home())
    ctx.offered.get_tool_schemas()
    rec = _recorder()
    rec.ctx_capture = "unavailable"  # no corresponding loss event
    rec = lab.stop()
    reader = importlib.import_module(module.__name__ + ".recorder_read")
    with pytest.raises(reader.RecordingError, match="not replayable"):
        reader.read(rec.proc)


@needs312
def test_2269_r1_abandoned_root_keeps_model_isolation(lab):
    import types
    module, ctx = lab.load(lab.home())
    ctx.offered.get_tool_schemas()
    rec = lab.stop()
    calls, outcomes, stores = [], [], []
    agent = importlib.import_module("agent")
    real = types.ModuleType("agent.auxiliary_client")
    real.call_llm = lambda: calls.append("real model")
    lab.mp.setitem(sys.modules, "agent.auxiliary_client", real)
    lab.mp.setattr(agent, "auxiliary_client", real, raising=False)
    release, done = threading.Event(), threading.Event()
    lab.mp.setattr(replay_module, "ROOT_TIMEOUT", 0.02)
    def prepared(module):
        prepare(module)
        store = importlib.import_module(module.__name__ + ".store")
        stores.append((store, store.secrets))
        cls = importlib.import_module(module.__name__ + ".engine").LCMEngine
        def stalled(self):
            try:
                assert release.wait(10)
                from agent.auxiliary_client import call_llm
                call_llm()
            except replay_module.ReplayModelBlocked:
                outcomes.append("blocked")
            finally:
                done.set()
        lab.mp.setattr(cls, "get_tool_schemas", stalled)
    env, path, wall, ns = dict(os.environ), list(sys.path), time.time, time.time_ns
    try:
        with pytest.raises(TimeoutError, match="replay root timed out") as error:
            replay(rec.proc, plugin_root=REPO, workdir=lab.tmp / "abandoned", prepare=prepared)
        assert dict(os.environ) == env and sys.path == path
        assert time.time is wall and time.time_ns is ns
        assert all(store.secrets is source for store, source in stores)
        isolated = sys.modules.get("agent.auxiliary_client")
    finally:
        release.set()
        assert done.wait(2)
    assert calls == []
    assert outcomes == ["blocked"]
    assert "isolation kept" in str(error.value) and "1" in str(error.value)
    assert sys.modules["agent.auxiliary_client"] is agent.auxiliary_client is isolated
    assert dict(os.environ) == env and sys.path == path
    assert time.time is wall and time.time_ns is ns
    assert all(store.secrets is source for store, source in stores)


def test_2269_r1_abandoned_token_gets_new_worker(monkeypatch):
    pool = replay_module._Threads()
    release = threading.Event()
    monkeypatch.setattr(replay_module, "ROOT_TIMEOUT", 0.02)
    try:
        with pytest.raises(TimeoutError, match="replay root timed out"):
            pool.run(1, lambda: release.wait(10))
        assert pool.run(1, lambda: "next root") == ("return", "next root")
    finally:
        release.set()
        pool.close()


@needs312
@pytest.mark.parametrize("failure", ["missing", "raises"])
def test_2269_r1_host_import_failure_restores_environment_and_path(lab, failure):
    _, ctx = lab.load(lab.home())
    ctx.offered.get_tool_schemas()
    rec = lab.stop()
    host = lab.tmp / "bad-host"
    host.mkdir()
    if failure == "raises":
        package = host / "agent"
        package.mkdir()
        (package / "__init__.py").write_text("raise RuntimeError('host import failed')\n")
    lab.mp.delitem(sys.modules, "agent", raising=False)
    lab.mp.setattr(sys, "path", [p for p in sys.path if not (Path(p) / "agent").exists()])
    blocker = None
    if failure == "missing":
        class MissingAgent:
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "agent" or fullname.startswith("agent."):
                    raise ModuleNotFoundError(f"No module named {fullname!r}", name=fullname)

        blocker = MissingAgent()
        sys.meta_path.insert(0, blocker)
    lab.mp.setenv("LCM_RECORDER_ENABLED", "original")
    lab.mp.setenv("LCM_IMPORT_CLEANUP_SENTINEL", "original")
    env, path = dict(os.environ), list(sys.path)
    error = ModuleNotFoundError if failure == "missing" else RuntimeError
    try:
        with pytest.raises(error):
            replay(rec.proc, plugin_root=REPO, workdir=lab.tmp / "import-cleanup", host_path=host)
        assert dict(os.environ) == env
        assert sys.path == path
    finally:  # keep the red run from contaminating subsequent tests
        os.environ.clear()
        os.environ.update(env)
        sys.path[:] = path
        if blocker is not None:
            sys.meta_path.remove(blocker)


@needs312
def test_2269_r1_auxiliary_import_and_probe_are_not_calls(lab):
    _, ctx = lab.load(lab.home())
    ctx.offered.get_tool_schemas()
    rec = lab.stop()
    def prepared(module):
        prepare(module)
        cls = importlib.import_module(module.__name__ + ".engine").LCMEngine
        original = cls.get_tool_schemas
        def probe(self):
            from agent.auxiliary_client import call_llm
            import agent.auxiliary_client as auxiliary
            assert callable(call_llm)
            assert hasattr(auxiliary, "optional_probe")
            return original(self)
        lab.mp.setattr(cls, "get_tool_schemas", probe)
    rep = replay(rec.proc, plugin_root=REPO, workdir=lab.tmp / "probe", prepare=prepared)
    assert rep.blocked_calls == 0
    assert rep.diffs == []


@needs312
def test_2269_r1_bound_lifecycle_status_has_no_clock_difference(lab):
    _, ctx = lab.load(lab.home())
    ctx.offered.on_session_start("bound", platform="cli")
    assert ctx.offered.get_status()["lifecycle"]["current_bound_at"] is not None
    rec = lab.stop()
    rep = replay(rec.proc, plugin_root=REPO, workdir=lab.tmp / "lifecycle-clock", prepare=prepare)
    assert rep.compared == 2
    assert rep.diffs == []


def test_2269_r1_lifecycle_clock_scrub_keeps_other_updated_at():
    value = {"lifecycle": {"current_bound_at": 1, "updated_at": 2, "other": 3},
             "message": {"current_bound_at": 4, "updated_at": 5}, "updated_at": 6}
    expected = copy.deepcopy(value)
    expected["lifecycle"].update(current_bound_at="<clock>", updated_at="<clock>")
    assert scrub(value) == expected
    assert json.loads(scrub(json.dumps(value))) == expected


@needs312
def test_2269_r1_ledger_salt_read_precedes_recorder_lock(lab):
    module, ctx = lab.load(lab.home())
    rec = _recorder()
    store_class = importlib.import_module(module.__name__ + ".store").MessageStore
    original, held = store_class.ingest_ledger_salt, []
    def salt(self):
        if sys._getframe(1).f_code.co_name == "_exit":
            held.append(rec.lock._is_owned())
        return original(self)
    lab.mp.setattr(store_class, "ingest_ledger_salt", salt)
    ctx.offered.on_session_start("salt-lock", platform="cli")
    for n in range(2):
        ctx.hooks["post_llm_call"][0](session_id="salt-lock", platform="cli", conversation_history=[
            {"role": "user", "content": f"salt fact {n}"}])
    rec = lab.stop()
    assert held == [False]  # only the root that first initializes the ledger needs the salt
    assert rec.counters["recorder.failed"] == 0
    reader = importlib.import_module(module.__name__ + ".recorder_read")
    assert len([e for e in reader.read(rec.proc)["roots"] if e.get("ledger_salt")]) == 1


@pytest.mark.parametrize("column", ["messages.timestamp", "messages.ingested_at", "summary_nodes.created_at",
                                    "summary_nodes.earliest_at", "summary_nodes.latest_at"])
def test_2269_r1_off_on_comparison_detects_python_timestamp_change(tmp_path, column):
    db = tmp_path / "clock-columns.db"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE messages (id INTEGER, timestamp REAL, ingested_at REAL)")
        conn.execute("CREATE TABLE summary_nodes (id INTEGER, created_at REAL, earliest_at REAL, latest_at REAL)")
        conn.execute("INSERT INTO messages VALUES (1, 1, 1)")
        conn.execute("INSERT INTO summary_nodes VALUES (1, 1, 1, 1)")
    before = store_rows(db, excluded_columns=SQL_CLOCK_COLUMNS, excluded_prefixes=())
    table, field = column.split(".")
    with sqlite3.connect(db) as conn:
        conn.execute(f"UPDATE {table} SET {field} = 2")
    after = store_rows(db, excluded_columns=SQL_CLOCK_COLUMNS, excluded_prefixes=())
    assert before[table] != after[table]


# #2279: recorder-only failures and bounds; no host/model calls.
@needs312
def test_2279_a_first_write_failure_closes_pin(lab):
    home = prepared_home(lab)
    module = load_plugin(REPO, prefix="hermes_lcm_rec")
    lab.modules.append(module)
    prepare(module)
    rm = importlib.import_module(module.__name__ + ".recorder")
    pins, failed = [], threading.Event()
    original_pin, original_open = rm._pin, os.open
    def pin(path):
        conn = original_pin(path)
        pins.append(conn)
        with sqlite3.connect(path) as writer:
            writer.execute("CREATE TABLE after_recorder_pin (x)")
        writer.close()
        return conn
    def fail_first(path, *args, **kwargs):
        if "lcm-recorder" in str(path) and args[0] & os.O_CREAT and not failed.is_set():
            failed.set()
            raise OSError(28, "injected ENOSPC")
        return original_open(path, *args, **kwargs)
    lab.mp.setattr(rm, "_pin", pin)
    lab.mp.setattr(os, "open", fail_first)
    lab.host.home = home
    lab.mp.setenv("LCM_RECORDER_ENABLED", "1")
    lab.mp.setenv("LCM_RECORDER_DIR", str(home / "lcm-recorder"))
    ctx = FakeCtx()
    try:
        module.register(ctx)
        lab.engines.append(ctx.offered)
        rec = _recorder()
        assert failed.wait(2)
        rec.writer.drain(2)
        rec.writer.join(2)
        assert rec.writer.dead is not None
        for conn in pins:
            with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                conn.execute("SELECT 1")
        assert rec.writer.dead == "OSError"
        assert not rec.writer.items
        with sqlite3.connect(home / "lcm.db", timeout=0.1) as check:
            assert check.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0
        check.close()
    finally:
        for conn in pins:
            conn.close()


@needs312
def test_2279_b_snapshot_exceeds_cap(lab):
    home = prepared_home(lab)
    limit = (home / "lcm.db").stat().st_size - 1
    lab.mp.setenv("LCM_RECORDER_MAX_BYTES", str(limit))
    _, ctx = lab.load(home)
    rec = _recorder()
    rec.writer.drain(5)
    assert rec.stopped == "cap"
    assert rec.snapshot == {"state": "refused", "cause": "cap"}
    assert not (rec.proc / "snapshot" / "lcm.db").exists()
    assert all(e["kind"] == "cap" for e in recorder_module_events(rec))
    assert sum(p.stat().st_size for p in rec.root.rglob("*") if p.is_file()) <= limit
    assert isinstance(ctx.offered.get_status(), dict)


@needs312
@pytest.mark.parametrize("stop", ["cap", "gap", "exit_timeout"])
def test_2279_b_queued_events_dropped_after_stop(lab, stop):
    module, _ = lab.load(lab.home())
    rm = importlib.import_module(module.__name__ + ".recorder")
    rec = _recorder()
    assert rec.writer.drain(5)
    before = len(recorder_module_events(rec))
    entered, release = threading.Event(), threading.Event()
    rec.writer.offer(("call", lambda: (entered.set(), release.wait(5))))
    assert entered.wait(2)
    count = 4
    try:
        for n in range(count):
            rec._emit({"kind": "queued_probe", "n": n, "body": rm.Blob("x" * 5000)}, single=True)
        if stop == "cap":
            rec.max_bytes = rec.writer.total_bytes + (64 << 10)
            rec.writer.offer(("call", lambda: None))
            # The first queued event must fail admission before writing a blob or line.
        else:
            rec.stopped = rec.end_state = stop
    finally:
        release.set()
    assert rec.writer.drain(5)
    assert rec.stopped == stop
    events = recorder_module_events(rec)
    assert len(events) == before + (stop == "cap")
    assert rec.counters["dropped_after_stop"] == count
    assert not list((rec.root / "blobs").rglob("*.tmp"))


@needs312
def test_2279_c_session_end_uses_own_argument(lab):
    module, ctx = lab.load(lab.home())
    ctx.offered.on_session_start("current", platform="cli")
    ctx.offered.on_session_end("other", [])
    rec = _recorder()
    assert rec.writer.drain(5)
    events = recorder_module_events(rec)
    event = next(e for e in events if e.get("name") == "on_session_end")
    assert event["session"] == "other"
    rm = importlib.import_module(module.__name__ + ".recorder")
    # Exercise the real frame-locals type on this interpreter, independent of event identity.
    def own(session_id):
        frame = sys._getframe()
        return rec._session_of(frame.f_code, frame.f_locals, ctx.offered)
    assert own("other") == "other"
    from collections import UserDict
    assert rec._session_of(None, UserDict(session_id="other"), ctx.offered) == "other"
    assert rm.current() is rec


@needs312
def test_2279_d_replay_without_store_secrets(lab):
    _, ctx = lab.load(lab.home())
    ctx.offered.get_status()
    rec = lab.stop()
    stores = []
    def older(module):
        prepare(module)
        store = importlib.import_module(module.__name__ + ".store")
        lab.mp.delattr(store, "secrets")
        stores.append(store)
    rep = replay(rec.proc, plugin_root=REPO, workdir=lab.tmp / "older", prepare=older)
    assert rep.diffs == []
    assert not hasattr(stores[0], "secrets")


@needs312
@pytest.mark.parametrize("backup_kind", ["snapshot", "checkpoint"])
@pytest.mark.parametrize("root", ["on_session_end", "shutdown"])
def test_2279_e_session_end_does_not_wait_for_backup(lab, backup_kind, root):
    home = prepared_home(lab)
    module = load_plugin(REPO, prefix="hermes_lcm_rec")
    lab.modules.append(module)
    prepare(module)
    rm = importlib.import_module(module.__name__ + ".recorder")
    original = rm._backup
    entered, release = threading.Event(), threading.Event()
    def blocked(conn, path):
        if backup_kind in str(path):
            entered.set()
            assert release.wait(10)
        return original(conn, path)
    lab.mp.setattr(rm, "_backup", blocked)
    lab.host.home = home
    lab.mp.setenv("LCM_RECORDER_ENABLED", "1")
    lab.mp.setenv("LCM_RECORDER_DIR", str(home / "lcm-recorder"))
    ctx = FakeCtx()
    try:
        module.register(ctx)
        lab.engines.append(ctx.offered)
        rec = _recorder()
        if backup_kind == "checkpoint":
            assert rec.writer.drain(5)
            rec._checkpoint(24)
        assert entered.wait(2)
        start = time.monotonic()
        if root == "on_session_end":
            ctx.offered.on_session_end("other", [])
        else:
            ctx.offered.shutdown()
        assert time.monotonic() - start < 0.5
        assert not release.is_set()
    finally:
        release.set()


@needs312
@pytest.mark.parametrize("kind", ["event", "blob", "payload", "snapshot", "checkpoint", "status"])
@pytest.mark.parametrize("bound", ["cap", "floor"])
def test_2279_b_each_write_checks_planned_size(lab, kind, bound):
    module, _ = lab.load(prepared_home(lab))
    rm = importlib.import_module(module.__name__ + ".recorder")
    rec = _recorder()
    assert rec.writer.drain(5)
    source = lab.tmp / "payloads"
    source.mkdir()
    (source / "new.json").write_bytes(b"p" * 4096)
    before = {p: p.read_bytes() for p in rec.root.rglob("*") if p.is_file()}
    # One byte remains: checking only current usage would incorrectly admit each write.
    if bound == "cap":
        rec.max_bytes = rec.writer.total_bytes + (64 << 10) + 1
    else:
        usage = shutil.disk_usage(rec.root)
        lab.mp.setattr(shutil, "disk_usage", lambda path: usage._replace(free=rm.DISK_FLOOR + 1))
    def attempt():
        if kind == "event":
            rec.writer._append({"kind": "oversized", "seq": rec._next(), "text": "e" * 4096})
        elif kind == "blob":
            rec.writer._blob(rm.Blob("b" * 4096))
        elif kind == "payload":
            rec._capture_payloads(source)
        elif kind == "snapshot":
            rec._snapshot(rec._pin_db(), source)
        elif kind == "checkpoint":
            rec._checkpoint(24)
        else:
            rec.write_status()
    with rec.writer.io:
        rec.writer._process(("call", attempt))
    assert rec.writer.drain(5)
    after = {p: p.read_bytes() for p in rec.root.rglob("*") if p.is_file()}
    # Data files remain unchanged; reserved diagnostics may record the refusal.
    for path, data in after.items():
        if path.name == "STATUS.json" or path.suffix == ".jsonl":
            continue
        assert before.get(path) == data
    assert not rec.pins
    if kind == "status":
        assert rec.stopped is None
    elif kind == "payload" and bound == "floor":
        assert rec.payload_snapshot["cause"] == "disk_floor"
    elif kind == "checkpoint":
        assert rec.last_checkpoint is None and rec.stopped is None
        assert rec.counters["recorder.checkpoint_skipped"] == 1
    else:
        assert rec.stopped == ("cap" if bound == "cap" else "disk_floor")


@needs312
def test_2279_b_existing_bytes_include_all_files(lab):
    _, _ = lab.load(lab.home())
    rec = _recorder()
    assert rec.writer.drain(5)
    with rec.writer.io:
        before = rec._existing_bytes()
        for name in ("snapshot/lcm.db", "snapshot/large-outputs/p.json", "checkpoint/24/lcm.db", "STATUS.json"):
            path = rec.root / "proc" / "older-process" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x" * 100)
        assert rec._existing_bytes() == before + 400


@needs312
def test_2279_e_ordinary_event_drain_still_waits(lab):
    _, ctx = lab.load(lab.home())
    rec = _recorder()
    assert rec.writer.drain(5)
    entered, release, ended = threading.Event(), threading.Event(), threading.Event()
    rec.writer.offer(("call", lambda: (entered.set(), release.wait(5))))
    assert entered.wait(2)
    thread = threading.Thread(target=lambda: (ctx.offered.on_session_end("other", []), ended.set()), daemon=True)
    try:
        thread.start()
        assert not ended.wait(0.1)
    finally:
        release.set()
        thread.join(3)
    assert ended.is_set()
    assert any(e.get("name") == "on_session_end" for e in recorder_module_events(rec))


@needs312
@pytest.mark.parametrize("site", ["before_queue", "backup_open", "checkpoint_open"])
def test_2279_a_pin_cleanup_sibling_failures(lab, site):
    home = prepared_home(lab)
    module = load_plugin(REPO, prefix="hermes_lcm_rec")
    lab.modules.append(module)
    prepare(module)
    rm = importlib.import_module(module.__name__ + ".recorder")
    pins, writers = [], []
    original_pin, original_connect, original_init = rm._pin, sqlite3.connect, rm._Writer.__init__
    def pin(path):
        conn = original_pin(path)
        pins.append(conn)
        return conn
    def init(self, rec):
        original_init(self, rec)
        writers.append(self)
    def connect(path, *args, **kwargs):
        if ("/snapshot/lcm.db" if site == "backup_open" else "/checkpoint/24/lcm.db") in str(path):
            raise OSError(28, "injected backup open failure")
        return original_connect(path, *args, **kwargs)
    lab.mp.setattr(rm, "_pin", pin)
    lab.mp.setattr(rm._Writer, "__init__", init)
    if site == "before_queue":
        def fail(*args):
            raise OSError(28, "injected before queue")
        lab.mp.setattr(rm.Recorder, "_process_facts", fail)
    else:
        lab.mp.setattr(sqlite3, "connect", connect)
    lab.host.home = home
    lab.mp.setenv("LCM_RECORDER_ENABLED", "1")
    lab.mp.setenv("LCM_RECORDER_DIR", str(home / "lcm-recorder"))
    ctx = FakeCtx()
    module.register(ctx)
    lab.engines.append(ctx.offered)
    writer = writers[0]
    if site == "checkpoint_open":
        assert writer.drain(5)
        writer.rec._checkpoint(24)
    writer.join(5)
    try:
        assert not writer.is_alive()
        assert pins
        for conn in pins:
            with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                conn.execute("SELECT 1")
        assert not writer.items and not writer.rec.pins
        if writer.rec.state_db is not None:
            assert writer.rec.state_db.conn is None
    finally:
        for conn in pins:
            conn.close()


def _round2_recorder(lab):
    module, ctx = lab.load(prepared_home(lab))
    rec = _recorder()
    assert rec.writer.drain(5)
    return rec, importlib.import_module(module.__name__ + ".recorder"), ctx


@needs312
def test_2280_r1_status_reservation_is_largest_size(lab):
    rec, _, _ = _round2_recorder(lab)
    with rec.writer.io:
        before = rec.writer.total_bytes
        largest = 0
        for n in range(2500):
            rec.marks["probe"] = {"vary": "x" * (n % 100)}
            rec.write_status()
            largest = max(largest, (rec.proc / "STATUS.json").stat().st_size)
        assert rec.writer.total_bytes - before <= 2 * largest


@needs312
@pytest.mark.parametrize("bound", ["cap", "disk_floor"])
def test_2280_r1_event_refusal_has_marker_and_status(lab, bound):
    rec, rm, _ = _round2_recorder(lab)
    refused = {"kind": "too_large", "seq": rec._next(), "text": "x" * 8192}
    need = len((json.dumps(refused, separators=(",", ":")) + "\n").encode())
    with rec.writer.io:
        if bound == "cap":
            rec.max_bytes = rec.writer.total_bytes + (64 << 10) + 4096
        else:
            usage = shutil.disk_usage(rec.root)
            lab.mp.setattr(shutil, "disk_usage", lambda _: usage._replace(free=rm.DISK_FLOOR + 4096))
        rec.writer._process(("event", refused))
    assert rec.writer.drain(5)
    status = json.loads((rec.proc / "STATUS.json").read_text())
    assert status["end_state"] == bound
    markers = [e for e in recorder_module_events(rec) if e["kind"] == "cap"]
    assert len(markers) == 1
    assert markers[0]["reason"] == bound and markers[0]["need"] == need
    assert importlib.import_module(rm.__package__ + ".recorder_read").read(rec.proc)["cause"] == bound
    assert rec.writer.drain(5)
    assert len([e for e in recorder_module_events(rec) if e["kind"] == "cap"]) == 1


@needs312
def test_2280_r1_gap_is_diagnostic_not_dropped_data(lab):
    rec, rm, _ = _round2_recorder(lab)
    entered, release = threading.Event(), threading.Event()
    rec.writer.offer(("call", lambda: (entered.set(), release.wait(5))))
    assert entered.wait(2)
    try:
        lab.mp.setattr(rm, "MAX_QUEUE_EVENTS", 2)
        rec._emit({"kind": "queued"}, single=True)
        rec._emit({"kind": "overflow"}, single=True)
        assert rec.stopped == "gap"
    finally:
        release.set()
    assert rec.writer.drain(5)
    assert [e["kind"] for e in recorder_module_events(rec)].count("gap") == 1
    assert rec.counters["dropped_after_stop"] == 1


@needs312
@pytest.mark.parametrize("stage", ["precheck", "seal"])
@pytest.mark.parametrize("bound", ["cap", "disk_floor"])
def test_2280_r2_checkpoint_refusal_keeps_events(lab, caplog, stage, bound):
    rec, rm, _ = _round2_recorder(lab)
    size = rec.db_path.stat().st_size
    usage = shutil.disk_usage(rec.root)
    def constrain():
        if bound == "cap":
            rec.max_bytes = rec.writer.total_bytes + (64 << 10) + size // 2
        else:
            lab.mp.setattr(shutil, "disk_usage", lambda _: usage._replace(free=rm.DISK_FLOOR + size // 2))
    with rec.writer.io:
        if stage == "precheck":
            constrain()
            rec._checkpoint(24)
        else:
            queued = []
            offer = rec.writer.offer
            lab.mp.setattr(rec.writer, "offer", lambda item, **kw: queued.append(item) or True)
            rec._checkpoint(24)
            lab.mp.setattr(rec.writer, "offer", offer)
            constrain()
            rec.writer._process(queued[0])
    assert rec.writer.drain(5)
    assert rec.stopped is None
    assert rec.counters["recorder.checkpoint_skipped"] == 1
    assert not rec.pins and rec.last_checkpoint is None
    assert sum("checkpoint +24h skipped" in r.message and bound in r.message for r in caplog.records) == 1
    rec._emit({"kind": "after_checkpoint"}, single=True)
    assert rec.writer.drain(5)
    assert any(e["kind"] == "after_checkpoint" for e in recorder_module_events(rec))


@needs312
def test_2280_r3_dead_writer_snapshot_offer_closes_pin(lab):
    home = prepared_home(lab)
    module = load_plugin(REPO, prefix="hermes_lcm_rec")
    lab.modules.append(module)
    prepare(module)
    rm = importlib.import_module(module.__name__ + ".recorder")
    pin = rm._pin
    pins = []
    lab.mp.setattr(rm._Writer, "_run", lambda self: None)
    def after_death(path):
        _recorder().writer.join(5)
        _recorder().writer.dead = "OSError"
        conn = pin(path)
        pins.append(conn)
        with sqlite3.connect(path) as writer:
            writer.execute("CREATE TABLE after_pin (x)")
        writer.close()
        return conn
    lab.mp.setattr(rm, "_pin", after_death)
    lab.host.home = home
    lab.mp.setenv("LCM_RECORDER_ENABLED", "1")
    ctx = FakeCtx()
    try:
        module.register(ctx)
        lab.engines.append(ctx.offered)
        with sqlite3.connect(home / "lcm.db", timeout=0.1) as check:
            assert check.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0
        check.close()
        assert not _recorder().pins
    finally:
        for conn in pins:
            conn.close()


@needs312
def test_2280_r4_segment_close_failure_finishes_cleanup(lab, caplog):
    rec, _, _ = _round2_recorder(lab)
    hooks = []
    lab.mp.setattr(threading, "excepthook", hooks.append)
    class BadClose:
        def __init__(self, real):
            self.real = real
        def __getattr__(self, name):
            return getattr(self.real, name)
        def close(self):
            self.real.close()
            raise OSError(28, "buffered ENOSPC")
    with rec.writer.io:
        rec.writer.segment = BadClose(rec.writer.segment)
        with rec.writer.cv:
            rec.writer.closed = True
            rec.writer.cv.notify()
    rec.writer.join(5)
    assert not rec.writer.is_alive()
    assert hooks == []
    assert json.loads((rec.proc / "STATUS.json").read_text())["end_state"] == "writer_failed"
    assert "writer:OSError" in caplog.text and not rec.warnings


@needs312
def test_2280_r4_pin_pop_race_does_not_raise(lab):
    rec, _, _ = _round2_recorder(lab)
    class Vanishing(set):
        def __bool__(self):
            self.clear()
            return True
    rec.pins = Vanishing()
    rec._close_pins()


@needs312
def test_2280_r6_start_tolerates_vanishing_file(lab):
    home = prepared_home(lab)
    root = home / "lcm-recorder"
    root.mkdir()
    vanished = root / "STATUS.other.tmp"
    vanished.write_text("other process")
    walk = os.walk
    def disappearing(*args, **kwargs):
        for directory, dirs, files in walk(*args, **kwargs):
            if Path(directory) == root and vanished.name in files:
                vanished.unlink()
            yield directory, dirs, files
    lab.mp.setattr(os, "walk", disappearing)
    _, ctx = lab.load(home)
    rec = _recorder()
    assert rec is not None and rec.opened
    assert not vanished.exists()
    assert rec.writer.drain(5)
    assert isinstance(ctx.offered.get_status(), dict)


@needs312
def test_2280_r7_failed_snapshot_blocks_start_and_checkpoint(lab):
    home = prepared_home(lab)
    module = load_plugin(REPO, prefix="hermes_lcm_rec")
    lab.modules.append(module)
    prepare(module)
    rm = importlib.import_module(module.__name__ + ".recorder")
    backup = rm._backup
    def fail_snapshot(conn, dest):
        if "snapshot" in dest.parts:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"partial database")
            raise sqlite3.OperationalError("injected snapshot failure")
        return backup(conn, dest)
    lab.mp.setattr(rm, "_backup", fail_snapshot)
    lab.host.home = home
    lab.mp.setenv("LCM_RECORDER_ENABLED", "1")
    ctx = FakeCtx()
    module.register(ctx)
    lab.engines.append(ctx.offered)
    rec = _recorder()
    assert rec.writer.drain(5)
    status = json.loads((rec.proc / "STATUS.json").read_text())
    assert status["snapshot"] == {"state": "failed", "cause": "OperationalError"}
    assert status["replayable"] is False
    reader = importlib.import_module(module.__name__ + ".recorder_read")
    with pytest.raises(reader.RecordingError, match="not replayable"):
        reader.read(rec.proc)
    rec._checkpoint(24)
    assert rec.writer.drain(5)
    assert rec.writer.drain(5)  # seal queues its marker behind the first drain's sync item
    with pytest.raises(reader.RecordingError, match="not replayable"):
        reader.read(rec.proc, checkpoint=24)
    # A stale replayable flag must not allow a partial start database either.
    status["replayable"] = True
    (rec.proc / "STATUS.json").write_text(json.dumps(status))
    with pytest.raises(reader.RecordingError, match="not replayable"):
        reader.read(rec.proc)
    with pytest.raises(reader.RecordingError, match="not replayable"):
        reader.read(rec.proc, checkpoint=24)


@needs312
def test_2280_r8_checkpoint_warning_keeps_only_exception_text(lab):
    rec, _, _ = _round2_recorder(lab)
    def fail_pin():
        raise sqlite3.OperationalError("pin unavailable")
    lab.mp.setattr(rec, "_pin_db", fail_pin)
    with rec.writer.io:
        rec._checkpoint(24)
        warning = rec.warnings[-1]
        assert all(not isinstance(value, BaseException) for value in warning)
        assert "OperationalError" in str(warning) and "pin unavailable" in str(warning)


@needs312
@pytest.mark.parametrize("end_state,first_seq,expected", [
    ("cap", 4, "seq_hole"), ("cap", 2, "cap"), ("exit_begin", 2, "cap")])
def test_2280_r9_reader_relabels_only_stop_boundary(lab, end_state, first_seq, expected):
    rec, rm, _ = _round2_recorder(lab)
    rec = lab.stop()
    for path in (rec.proc / "events").glob("*.jsonl"):
        path.unlink()
    (rec.proc / "events" / "synthetic.jsonl").write_text(
        json.dumps({"kind": "process_start", "seq": 1}) + "\n" +
        json.dumps({"kind": "probe", "seq": 3}) + "\n")
    status = json.loads((rec.proc / "STATUS.json").read_text())
    status.update(end_state=end_state, first_cause={"cause": "cap", "seq": first_seq})
    (rec.proc / "STATUS.json").write_text(json.dumps(status))
    reader = importlib.import_module(rm.__package__ + ".recorder_read")
    assert reader.read(rec.proc)["cause"] == expected


@needs312
def test_2280_r9_cap_then_atexit_preserves_cause(lab):
    rec, rm, _ = _round2_recorder(lab)
    with rec.writer.io:
        rec.max_bytes = rec.writer.total_bytes + (64 << 10)
        rec._admit(1)
    assert rec.writer.drain(5)
    rec._atexit()
    assert rec.writer.drain(5)
    # Exercise the STATUS fallback when no diagnostic marker fits or survives.
    with rec.writer.io:
        rec.writer.segment.flush()
        for path in (rec.proc / "events").glob("*.jsonl"):
            lines = [line for line in path.read_text().splitlines() if json.loads(line)["kind"] != "cap"]
            path.write_text("\n".join(lines) + "\n")
        reader = importlib.import_module(rm.__package__ + ".recorder_read")
        assert reader.read(rec.proc)["cause"] == "cap"


@needs312
@pytest.mark.parametrize("bound", ["cap", "disk_floor"])
def test_2280_r1_refused_diagnostic_does_not_stop(lab, bound):
    rec, rm, _ = _round2_recorder(lab)
    with rec.writer.io:
        before = dict(rec.counters)
        if bound == "cap":
            need = rec.max_bytes + 1
        else:
            need = 1
            usage = shutil.disk_usage(rec.root)
            lab.mp.setattr(shutil, "disk_usage", lambda _: usage._replace(free=rm.DISK_FLOOR - (64 << 10)))
        assert not rec._admit(need, diagnostic=True)
        assert rec.stopped is None and rec.end_state == "running"
        assert dict(rec.counters) == before and rec.first_cause is None


@needs312
def test_2280_r5_backup_counter_updates_hold_condition(lab):
    rec, _, _ = _round2_recorder(lab)
    writer_class = type(rec.writer)
    observed = []
    class Checked(writer_class):
        def __setattr__(self, name, value):
            if name == "backups":
                observed.append(self.cv._is_owned())
            super().__setattr__(name, value)
    with rec.writer.io:
        rec.writer.__class__ = Checked
        try:
            rec.writer.sync = True
            assert rec.writer.offer(("backup", lambda: None))
            assert observed == [True, True]
        finally:
            rec.writer.__class__ = writer_class
            rec.writer.sync = False


@needs312
def test_2280_r1_status_replacements_are_serialized(lab):
    rec, _, _ = _round2_recorder(lab)
    replace, open_file = os.replace, os.open
    entered, release, second_started, second_open = (threading.Event() for _ in range(4))
    errors = []
    def replacing(source, dest):
        if Path(dest) == rec.proc / "STATUS.json" and threading.current_thread().name == "status-first":
            entered.set()
            assert release.wait(5)
        return replace(source, dest)
    def opening(path, *args, **kwargs):
        if "STATUS.json" in str(path) and threading.current_thread().name == "status-second":
            second_open.set()
        return open_file(path, *args, **kwargs)
    def writing():
        if threading.current_thread().name == "status-second":
            second_started.set()
        try:
            rec.write_status()
        except BaseException as exc:
            errors.append(exc)
    lab.mp.setattr(os, "replace", replacing)
    lab.mp.setattr(os, "open", opening)
    first = threading.Thread(target=writing, name="status-first")
    second = threading.Thread(target=writing, name="status-second")
    with rec.writer.io:
        try:
            first.start()
            assert entered.wait(2)
            second.start()
            assert second_started.wait(2)
            assert not second_open.wait(0.1)
        finally:
            release.set()
            first.join(5)
            if second.ident is not None:
                second.join(5)
        assert not first.is_alive() and not second.is_alive() and not errors


def _round3_constrain(lab, rec, rm, bound, headroom=0):
    if bound == "cap":
        rec.max_bytes = rec.writer.total_bytes + rm.DIAG_RESERVE + headroom
    else:
        usage = shutil.disk_usage(rec.root)
        lab.mp.setattr(shutil, "disk_usage", lambda _: usage._replace(free=rm.DISK_FLOOR + headroom))


@needs312
@pytest.mark.parametrize("bound", ["cap", "disk_floor"])
def test_2280_q1_queued_events_name_bound(lab, bound):
    """Real writer: a refused event followed by two queued events leaves three holes."""
    rec, rm, _ = _round2_recorder(lab)
    first_hole = rec.last_seq + 1
    entered, release = threading.Event(), threading.Event()
    assert rec.writer.offer(("call", lambda: (entered.set(), release.wait(5))))
    try:
        assert entered.wait(2)
        rec._emit({"kind": "refused", "text": "x" * 8192}, single=True)
        rec._emit({"kind": "queued_one"}, single=True)
        rec._emit({"kind": "queued_two"}, single=True)
        _round3_constrain(lab, rec, rm, bound, headroom=4096)
    finally:
        release.set()
    assert rec.writer.drain(5)
    raw = recorder_module_events(rec)
    assert not any(e["kind"] in ("refused", "queued_one", "queued_two") for e in raw)
    assert rec.counters["dropped_after_stop"] == 3
    marker = next(e for e in raw if e["kind"] == "cap")
    status = json.loads((rec.proc / "STATUS.json").read_text())
    assert first_hole < status["first_cause"]["seq"] < marker["seq"]
    recording = importlib.import_module(rm.__package__ + ".recorder_read").read(rec.proc)
    assert recording["prefix_end"] == first_hole - 1
    assert recording["cause"] == bound


@needs312
def test_2280_q1_refused_call_names_cap(lab):
    """A real monitored engine call allocates enter and exit before the writer refuses it."""
    rec, rm, ctx = _round2_recorder(lab)
    first_hole = rec.last_seq + 1
    entered, release = threading.Event(), threading.Event()
    assert rec.writer.offer(("call", lambda: (entered.set(), release.wait(5))))
    try:
        assert entered.wait(2)
        ctx.offered.get_status()
        with rec.writer.cv:
            call = next(item[1] for (item, _) in rec.writer.items
                        if item[0] == "event" and item[1].get("name") == "get_status")
            assert call["seq_enter"] == first_hole < call["seq_exit"]
        _round3_constrain(lab, rec, rm, "cap")
    finally:
        release.set()
    assert rec.writer.drain(5)
    raw = recorder_module_events(rec)
    assert not any(e.get("name") == "get_status" for e in raw)
    assert next(e for e in raw if e["kind"] == "cap")["seq"] > call["seq_exit"]
    recording = importlib.import_module(rm.__package__ + ".recorder_read").read(rec.proc)
    assert recording["prefix_end"] == first_hole - 1
    assert recording["cause"] == "cap"


@needs312
def test_2280_q1_open_parent_names_cap(lab):
    """A real monitored parent stays open while one child writes and its sibling is refused."""
    rec, rm, ctx = _round2_recorder(lab)
    first_hole = rec.last_seq + 1
    def parent():
        ctx.offered.get_status()
        assert rec.writer.drain(5)
        children = [e for e in recorder_module_events(rec) if e.get("name") == "get_status"]
        assert len(children) == 1
        assert children[0]["parent_seq"] == first_hole < children[0]["seq_enter"]
        entered, release = threading.Event(), threading.Event()
        assert rec.writer.offer(("call", lambda: (entered.set(), release.wait(5))))
        try:
            assert entered.wait(2)
            ctx.offered.get_status()
            _round3_constrain(lab, rec, rm, "cap")
        finally:
            release.set()
        assert rec.writer.drain(5)
        assert rec.stopped == "cap"
    rec._register("tool", ("parent", parent), {})
    parent()
    assert rec.writer.drain(5)
    raw = recorder_module_events(rec)
    assert not any(e.get("name") == "parent" for e in raw)
    assert len([e for e in raw if e.get("name") == "get_status"]) == 1
    recording = importlib.import_module(rm.__package__ + ".recorder_read").read(rec.proc)
    assert recording["prefix_end"] == first_hole - 1
    assert recording["cause"] == "cap"


def test_2280_q1_string_first_cause_keeps_seq_hole(tmp_path):
    """Synthetic segment isolates an unrelated hole with an uncapturable string seq in STATUS."""
    import recorder_read as reader
    proc = tmp_path / "proc" / "synthetic"
    (proc / "events").mkdir(parents=True)
    (proc / "events" / "one.jsonl").write_text(
        json.dumps({"kind": "process_start", "seq": 1}) + "\n" +
        json.dumps({"kind": "probe", "seq": 3}) + "\n")
    (proc / "STATUS.json").write_text(json.dumps({
        "snapshot": {"state": "ok"}, "replayable": True, "end_state": "cap",
        "first_cause": {"cause": "uncapturable", "seq": "tool:opaque"}}))
    recording = reader.read(proc)
    assert recording["prefix_end"] == 1
    assert recording["cause"] == "seq_hole"


@pytest.mark.parametrize("wording", [
    "A refused initial snapshot writes no events except the `cap` marker.",
    "For a stop at a bound, the seq is the last one assigned when the stop happened.",
    "A failed start snapshot is unreplayable, including from a sealed checkpoint.",
])
def test_2280_q4_docs_describe_stop_and_snapshot(wording):
    assert wording in (REPO / "docs" / "recorder.md").read_text()


@needs312
@pytest.mark.parametrize("keep_marker", [True, False])
def test_2283_writer_failure_precedes_later_cap(lab, keep_marker):
    rec, rm, _ = _round2_recorder(lab)
    append = rec.writer._append
    def fail_one(event, **kwargs):
        if event["kind"] == "writer_failure_probe":
            raise ValueError("injected event failure")
        return append(event, **kwargs)
    lab.mp.setattr(rec.writer, "_append", fail_one)
    first_hole = rec.last_seq + 1
    rec._emit({"kind": "writer_failure_probe"}, single=True)
    assert rec.writer.drain(5)
    assert rec.first_cause == {"cause": "writer:ValueError", "seq": first_hole}
    with rec.writer.io:
        rec.max_bytes = rec.writer.total_bytes + rm.DIAG_RESERVE
        rec._emit({"kind": "cap_probe"}, single=True)
    assert rec.writer.drain(5)
    assert rec.stopped == "cap"
    assert any(e["kind"] == "cap" for e in recorder_module_events(rec))
    rec = lab.stop()
    if not keep_marker:
        for path in (rec.proc / "events").glob("*.jsonl"):
            lines = [line for line in path.read_text().splitlines() if json.loads(line)["kind"] != "cap"]
            path.write_text("\n".join(lines) + "\n")
    reader = importlib.import_module(rm.__package__ + ".recorder_read")
    recording = reader.read(rec.proc)
    assert recording["prefix_end"] == first_hole - 1
    assert recording["cause"] == "writer:ValueError"


@pytest.mark.parametrize("hole", [True, False])
def test_2283_legacy_cap_reason_is_not_a_cause(tmp_path, hole):
    import recorder_read as reader
    proc = tmp_path / "proc" / "legacy"
    (proc / "events").mkdir(parents=True)
    events = [{"kind": "process_start", "seq": 1},
              {"kind": "cap", "seq": 3 if hole else 2, "reason": "bytes=1 free=2"}]
    (proc / "events" / "one.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    (proc / "STATUS.json").write_text(json.dumps({"snapshot": {"state": "ok"}}))
    recording = reader.read(proc)
    assert recording["prefix_end"] == 1
    assert recording["cause"] == "cap"


@needs312
@pytest.mark.parametrize("site", ["link_fallback", "snapshot"])
def test_2283_payload_copy_bounds_a_growing_source(lab, site):
    rec, rm, _ = _round2_recorder(lab)
    source_dir = lab.tmp / "growing-payloads"
    source_dir.mkdir()
    source = source_dir / "payload.json"
    reserved = (128 << 10) + 17
    source.write_bytes(b"x" * reserved)
    proc = lab.tmp / "copy-probe"
    target = proc / "snapshot" / "large-outputs" / source.name
    target.parent.mkdir(parents=True)
    if site == "snapshot":
        os.link(source, target)
    copy_source = target if site == "snapshot" else source
    original_open = open
    reads, grown = [], []
    class GrowingSource:
        def __init__(self, handle):
            self.handle = handle
        def __enter__(self):
            return self
        def __exit__(self, *args):
            self.handle.close()
        def read(self, size=-1):
            reads.append(size)
            data = self.handle.read(size)
            if not grown:
                with original_open(copy_source, "ab") as handle:
                    handle.write(b"y" * (64 << 10))
                grown.append(True)
            return data
    def grow_on_read(path, mode="r", *args, **kwargs):
        handle = original_open(path, mode, *args, **kwargs)
        return GrowingSource(handle) if Path(path) == copy_source and mode == "rb" and not grown else handle
    def refuse_link(*args):
        raise OSError("injected cross-device link failure")
    with rec.writer.io, lab.mp.context() as patch:
        patch.setattr(rec, "proc", proc)
        patch.setattr(rec, "write_status", lambda: None)
        patch.setattr("builtins.open", grow_on_read)
        patch.setattr(os, "link", refuse_link)
        before = rec.writer.total_bytes
        if site == "snapshot":
            rec._snapshot_body(None, source_dir)
            manifest_path = proc / "snapshot" / "large-outputs.manifest.json"
            manifest = json.loads(manifest_path.read_text())
            assert manifest[0]["size"] == reserved
            admitted_other = manifest_path.stat().st_size
        else:
            rec._capture_payloads(source_dir)
            admitted_other = 0
        assert grown and source.stat().st_size > reserved
        assert target.stat().st_size == reserved
        assert reads and all(0 < size <= 64 << 10 for size in reads)
        assert rec.writer.total_bytes - before == reserved + admitted_other


@needs312
def test_2283_checkpoint_reserves_seal_marker_headroom(lab):
    rec, rm, _ = _round2_recorder(lab)
    with rec.writer.io:
        size = rec.db_path.stat().st_size
        rec.max_bytes = rec.writer.total_bytes + rm.DIAG_RESERVE + size + 10
        rec._checkpoint(24)
    assert rec.writer.drain(5)
    assert rec.stopped is None
    assert rec.counters["recorder.checkpoint_skipped"] == 1
    assert rec.last_checkpoint is None and not rec.pins
    assert not (rec.proc / "checkpoint" / "24" / "lcm.db").exists()
    rec._emit({"kind": "after_checkpoint_headroom"}, single=True)
    assert rec.writer.drain(5)
    assert any(e["kind"] == "after_checkpoint_headroom" for e in recorder_module_events(rec))


def test_2283_docs_bound_diagnostic_floor_with_status():
    assert "up to 64 KiB plus one STATUS file below the disk floor" in (
        REPO / "docs" / "recorder.md").read_text()
