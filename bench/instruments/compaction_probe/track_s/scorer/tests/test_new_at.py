"""Offline coverage for the Track S session boundaries."""
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from types import SimpleNamespace

import fixtures as fx
import pytest
import test_fixed_load as fixed
from test_eval2_harness import TRACK, module
from test_fixed_load import replay  # noqa: F401


@pytest.mark.parametrize(("flag", "extra", "reason", "next_row"), [
    ("-1", [], "outside the replayed range", "1"),
    ("5", [], "outside the replayed range", "none in the replayed range"),
    ("2", [], "not a user row", "3"),
    ("4", [], "preceding tool call has no result", "6"),
    ("1,1", [], "strictly increasing", "3"),
    ("3,1", [], "strictly increasing", "3"),
    ("x", [], "expects comma-separated", None),
    ("1", ["--seed-db", "unused"], "cannot be combined", None),
    ("1", ["--prefix60k"], "cannot be combined", None),
])
def test_refusal_before_engine(replay, monkeypatch, capsys, flag, extra, reason, next_row):  # noqa: F811
    runner, run = replay
    mode = "probes"
    if reason.startswith("preceding"):
        mode = "full-stream"
        path = runner.MATERIAL / "seed-1/transcript.jsonl"
        rows = runner.jlines(path)
        rows[2]["tool_calls"] = [{"id": "a"}, {"id": "b"}]
        rows[3], rows[4] = rows[4], rows[3]
        rows[3].update(role="tool", tool_call_id="a")
        rows.insert(5, dict(id="tool-b", turn=4, role="tool", content="result", tool_call_id="b"))
        fx.wl(path, rows)

    class EngineReached(Exception):
        pass

    def reach_engine(_arm):
        raise EngineReached

    monkeypatch.setattr(runner.seam, "load_engine", reach_engine)
    with pytest.raises(SystemExit) as exc:
        run(mode, f"--new-at={flag}", *extra)
    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert reason in error
    if next_row is not None:
        assert f"--new-at row {flag.split(',')[-1]}" in error
        assert f"nearest valid boundary after {flag.split(',')[-1]}: {next_row}" in error
    with pytest.raises(EngineReached):
        run(mode, "--new-at", "6" if mode == "full-stream" else "1")


def test_refuses_effective_depth_before_engine(replay, monkeypatch, capsys):  # noqa: F811
    runner, run = replay
    cfg = SimpleNamespace(new_session_retain_depth=1)
    m = runner.seam.load_engine(None)
    monkeypatch.setattr(m.config.LCMConfig, "from_env", lambda: cfg)
    with pytest.raises(SystemExit) as exc:
        run("full-stream", "--new-at", "3")
    assert exc.value.code == 2
    assert "requires effective new_session_retain_depth=2" in capsys.readouterr().err
    assert not list((runner.RUNS / "fixture/seed-1/1").iterdir())
    cfg.new_session_retain_depth = 2
    monkeypatch.setattr(fixed.FakeEngine, "on_session_reset", lambda self: None, raising=False)
    monkeypatch.setattr(fixed.FakeEngine, "rollover_session", lambda *args, **kwargs: 0, raising=False)
    assert run("full-stream", "--new-at", "3")[1] is not None


def test_rollover_at_rows_and_pin_without_flag(replay, monkeypatch):  # noqa: F811
    runner, run = replay
    m = runner.seam.load_engine(None)
    monkeypatch.setattr(m.config.LCMConfig, "from_env", lambda: SimpleNamespace(new_session_retain_depth=2))
    calls, snapshots = [], []
    monkeypatch.setattr(runner, "probe", lambda _run, _view, _reader, _store, cp: snapshots.append(cp) or [])

    class Engine(fixed.FakeEngine):
        def on_session_reset(self):
            pass

        def rollover_session(self, old_sid, new_sid, *, previous_messages, **kwargs):
            assert self.sid == old_sid
            calls.append((old_sid, new_sid, [msg["content"] for msg in previous_messages], kwargs))
            self.on_session_reset()
            self.sid = new_sid
            return 0

    monkeypatch.setattr(fixed, "FakeEngine", Engine)
    files, _ = run("checkpoints")
    assert calls == [] and "session_boundaries" not in json.loads(files["summary.json"])
    digests = [(name, hashlib.sha256(data).hexdigest()) for name, data in files.items()]
    assert hashlib.sha256(json.dumps(digests).encode()).hexdigest() == fixed.MAIN_OUTPUTS["checkpoints"]

    snapshots.clear()
    files, engine = run("checkpoints", "--checkpoints", "2,4,5", "--new-at", "3,5")
    summary = json.loads(files["summary.json"])
    base = summary["session_id"]
    sids = [base, f"{base}-n2", f"{base}-n3"]
    kw = dict(platform="eval", model=runner.HOST_MODEL, provider="eval", context_length=runner.DEFAULT_CTX)
    assert calls == [(sids[i], sids[i + 1], [fixed.SUMMARY], kw) for i in range(2)]
    assert engine.gates == [("x" * 120,), ("x" * 120, "y" * 180),
                            ("z" * 110,), ("z" * 110, "v" * 80), ("w" * 90,)]
    assert [cp["sid"] for cp in snapshots] == sids
    assert [cp["sids"] for cp in snapshots] == [tuple(sids[:i]) for i in (1, 2, 3)]
    boundaries = summary["session_boundaries"]
    assert [b["row_index"] for b in boundaries] == [3, 5]
    assert [b["on_session_reset_calls"] for b in boundaries] == [1, 1]
    for cp, i in zip(snapshots, range(3)):
        record = json.loads((cp["dir"] / "summary.json").read_text())
        assert record["session_boundaries"] == boundaries[:i]
        assert record["store_summaries"] == (1 if i == 0 else 2)


def test_h_namespace_replays(replay):  # noqa: F811
    runner, _ = replay
    args = SimpleNamespace(seed="1", run="1", checkpoints="2,4", context_length=runner.DEFAULT_CTX,
                           threshold=.75, lane="fake", reader="fake", batches=0, slice=None,
                           prefix60k=False, turn_end_notify=False)
    sdir = runner.MATERIAL / "seed-1"
    run = runner.Run(runner.seam.load_engine(None), {"name": "H"}, "seed-1", args, sdir,
                     runner.jlines(sdir / "transcript.jsonl"), {}, sdir)
    run.engine = fixed.FakeEngine(run.db, run.sid)
    run.event = lambda view, *args, **kwargs: view
    checkpoints = []
    run.snapshot = lambda cp, view: checkpoints.append(cp["row_index"])
    assert len(run.replay()) == 5
    assert checkpoints == [2, 4]


def test_receipts_select_run_sessions(replay):  # noqa: F811
    runner, _ = replay
    sdir = runner.MATERIAL / "seed-1"
    engine = fixed.FakeEngine(sdir / "store.db", "first")
    with closing(sqlite3.connect(engine.db)) as db, db:
        for i, sid in enumerate(("first", "second", "unrelated"), 1):
            db.execute("INSERT INTO messages VALUES (?, 'user', '[fact]', ?)", (i, sid))
            db.execute("INSERT INTO summary_nodes VALUES (?, 0, 'messages', ?, 0, 0, '', ?)", (i, f"[{i}]", sid))
    rows = [dict(id="R1", role="user", content="[fact]")]
    for ids, attrs in (([1, 2], dict(sids=["first", "second"])), ([2], {})):
        run = SimpleNamespace(sid="second", db=engine.db, home=sdir, sdir=sdir, rows=rows,
                              man=dict(receipt_targets=[dict(id="fact", kind="ancestry", row_id="R1")]),
                              ntok=fixed.view_tokens, node_event={}, receipts_out=[], **attrs)
        result = runner.Run.receipts(run)
        assert result["rows_stored_by_role"] == dict(user=len(ids), assistant=0, tool=0)
        assert run.receipts_out[0]["store_ids"] == ids
        assert run.receipts_out[0]["chain"] == [dict(node_id=i, depth=0) for i in ids]


def test_probe_clone_binds_snapshot_session_and_first_conversation(monkeypatch, tmp_path):
    runner = module(TRACK / "s2/run_s_lcmx.py", monkeypatch, tmp_path)
    bound = []

    class Clone(fixed.FakeEngine):
        def __init__(self, **kwargs):
            self.update_model = lambda **kwargs: None
            self.get_status = dict

        def on_session_start(self, sid, *, conversation_id, **kwargs):
            bound.append((sid, conversation_id))

    fx.wj(tmp_path / "facts.json", [])
    fx.wj(tmp_path / "traps.json", [])
    monkeypatch.setattr(runner, "apply_env", lambda *args: None)
    monkeypatch.setattr(runner, "batches_for", lambda *args: [dict(id="B1", text="", probes=[])])
    monkeypatch.setattr(runner.R, "answer", lambda *args: ({}, {}))
    m = SimpleNamespace(engine=SimpleNamespace(LCMEngine=Clone), config=SimpleNamespace(
        LCMConfig=SimpleNamespace(from_env=lambda: None)), tokens=SimpleNamespace(count_tokens=len))
    snapshot = fixed.FakeEngine(tmp_path / "store.db", "base-n2")
    run = SimpleNamespace(m=m, sid="base-n3", sids=["base", "base-n2", "base-n3"], sdir=tmp_path,
                          arm=dict(name="fixture", open=False, env={}), sysmsg={}, system="", receipts_out=[],
                          args=SimpleNamespace(batches=0, context_length=12000), ntok=len, reader_calls=[])
    runner.probe(run, [], None, True, dict(db=snapshot.db, home=tmp_path, dir=tmp_path,
                                          sid=snapshot.sid, sids=("base", snapshot.sid)))
    assert bound == [("base-n2", "base")]


@pytest.mark.parametrize("arm", ["C0", "C1"])
def test_refuses_control_arm_before_engine(replay, monkeypatch, capsys, arm):  # noqa: F811
    runner, _ = replay
    monkeypatch.setattr(sys, "argv", ["run_s_lcmx.py", "--arm", arm, "--seed", "1", "--new-at", "1"])
    monkeypatch.setattr(runner.seam, "load_engine", lambda _arm: pytest.fail("engine loader reached"))
    with pytest.raises(SystemExit) as exc:
        runner.main()
    assert exc.value.code == 2
    assert f"--new-at is not supported for control arm {arm}" in capsys.readouterr().err


REAL_REPLAY = """
import json, sys
from contextlib import closing
from pathlib import Path

def offline(event, _args):
    if event in {"socket.getaddrinfo", "socket.connect"}:
        raise RuntimeError("network disabled for the synthetic replay")

sys.addaudithook(offline)
sys.path.insert(0, sys.argv.pop(1))
import run_s_lcmx as runner

load = runner.seam.load_engine
resets = []
def load_offline(arm):
    try:
        m = load(arm)
    except ModuleNotFoundError as exc:
        print(f"G13_IMPORT_MISSING: {exc}", flush=True)
        raise
    m.tokens._load_encoder = lambda: None
    original = m.engine.LCMEngine.on_session_reset
    def record_reset(self):
        resets.append(True)
        return original(self)
    m.engine.LCMEngine.on_session_reset = record_reset
    return m

def store(connect):
    with closing(connect()) as db:
        return (
            db.execute("SELECT node_id, depth, session_id FROM summary_nodes").fetchall(),
            dict(db.execute("SELECT session_id, COUNT(*) FROM messages GROUP BY session_id")),
        )

rollover, observations, live = runner.sessions.rollover, [], {}
def observe(engine, connect, sids, view, index, model, ctx):
    before, old_messages = store(connect)
    receipt = rollover(engine, connect, sids, view, index, model, ctx)
    after, new_messages = store(connect)
    print(json.dumps(receipt), flush=True)
    retained = [n for n, d, sid in before if d >= 2 and sid == receipt["old_sid"]
                and (n, d, receipt["new_sid"]) in after]
    assert retained, "STOP: the new session owns no retained nodes"
    assert not any(d < 2 and sid in sids for _, d, sid in after)
    assert all(old_messages[sid] == new_messages[sid] for sid in sids), (old_messages, new_messages)
    observations.append(retained)
    live[receipt["new_sid"]] = engine._conversation_id
    return receipt

new_engine, bindings = runner.new_engine, []
def record_binding(*args, **kwargs):
    engine = new_engine(*args, **kwargs)
    bindings.append((engine._session_id, engine._conversation_id))
    return engine

runner.seam.load_engine = load_offline
runner.sessions.rollover = observe
runner.new_engine = record_binding
runner.batches_for = lambda *args: [dict(id="B1", text="", probes=[])]
exit_code = runner.main()
first = bindings[0]
assert all(conversation == first[0] for conversation in live.values()), ("live rollover bindings", live)
assert bindings[1:] == ([first] * 3 if not live else [first, *live.items()]), (bindings, live)
print("G13_OBSERVATIONS=" + json.dumps([observations, len(resets)]))
raise SystemExit(exit_code)
"""


def test_pinned_product_rollover(tmp_path):
    pins = {key: os.environ.get(key) for key in ("S2_PRODUCT_WORKTREE", "S2_PRODUCT_SHA")}
    if not all(pins.values()):
        pytest.skip("set S2_PRODUCT_WORKTREE and S2_PRODUCT_SHA for the pinned rollover check")
    seed = tmp_path / "seed-1"
    seed.mkdir()
    rows = [dict(id=f"R{i}", turn=i // 2, role="user" if i % 2 == 0 else "assistant",
                 content=f"Synthetic row {i}. " + "A blue cube occupies each numbered slot. " * 35)
            for i in range(72)]
    fx.wl(seed / "transcript.jsonl", rows)
    fx.wj(seed / "facts.json", [])
    fx.wj(seed / "traps.json", [])
    fx.wj(seed / "material.manifest.json", dict(continuity=[], decision_checkpoint=dict(row_index=71, tokens=25_000)))
    arm_env = tmp_path / "arm.env"
    arm_env.write_text(
        "LCM_NEW_SESSION_RETAIN_DEPTH=2\nLCM_ABSOLUTE_THRESHOLD_TOKENS=1400\nLCM_FRESH_TAIL_COUNT=2\n"
        "LCM_LEAF_CHUNK_TOKENS=600\nLCM_CONDENSATION_FANIN=2\nLCM_INCREMENTAL_MAX_DEPTH=2\n"
        "LCM_THRESHOLD_FULL_SWEEP_ENABLED=true\nLCM_TEMPORAL_ROLLUPS_ENABLED=false\n"
        "LCM_EMBEDDINGS_ENABLED=false\nLCM_SUMMARY_SPEND_MAX_CALLS=0\n"
    )
    env = dict(pins, PATH=os.defpath, TMPDIR=str(tmp_path),
               PYTHONDONTWRITEBYTECODE="1", TRACK_S_OUT=str(tmp_path), TRACK_S_MATERIAL=str(tmp_path),
               S2_ARM_ENV_FILE=str(arm_env))

    def play(run, *extra):
        home = tmp_path / f"home-{run}"
        home.mkdir()
        proc = subprocess.run(
            [sys.executable, "-c", REAL_REPLAY, str(TRACK / "s2"), "--arm", "LCMX-env-file", "--seed", "1",
             "--run", run, "--lane", "fake", "--reader", "fake", "--context-length", "12000",
             "--checkpoints", "23,47,71", *extra], env=dict(env, HOME=str(home), HERMES_HOME=str(home)),
            capture_output=True, text=True, timeout=90,
        )
        missing = next((line for line in proc.stdout.splitlines() if line.startswith("G13_IMPORT_MISSING: ")), None)
        if missing:
            pytest.skip(missing)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        out = tmp_path / "lcmx-runs/LCMX-env-file/seed-1" / run
        record = json.loads((out / "summary.json").read_text())
        retained, resets = json.loads(proc.stdout.rsplit("G13_OBSERVATIONS=", 1)[1])
        return out, record, retained, resets

    control_dir, control, retained, resets = play("one")
    assert resets == 0 and retained == [] and "session_boundaries" not in control
    with closing(sqlite3.connect(control_dir / "lcm.db")) as db:
        assert db.execute("SELECT DISTINCT session_id FROM messages").fetchall() == [(control["session_id"],)]
    assert any(n["depth"] >= 2 for e in control["events"] if e["row_index"] < 24 for n in e["nodes"])
    out, record, retained, resets = play("three", "--new-at", "24,48")
    assert resets == 2
    boundaries = record["session_boundaries"]
    assert [b["on_session_reset_calls"] for b in boundaries] == [1, 1]
    for b, nodes in zip(boundaries, retained, strict=True):
        assert b["threshold_tokens_before"] == b["threshold_tokens_after"] == control["threshold_tokens"]
        first = next(e for e in record["events"] if e["row_index"] >= b["row_index"])
        text = json.loads((out / "continuity" / f"event-{first['event']}.json").read_text())["text"]
        assert any(f", node {node})]" in text for node in nodes), (b, nodes, first)
