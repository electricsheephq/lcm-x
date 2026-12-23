"""Generated-store tests of the offline command and its spawned product provider."""

import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from contextlib import ExitStack, closing
from pathlib import Path

import pytest

from bench.instruments.memory_experiment import asof, fixture, stage0_local as local
from bench.instruments.exact_rerun_rehearsal import read
from bench.instruments.exact_rerun_rehearsal.safety import source_store

MARKER = "zqprivatelocalvector"
MODULE = "bench.instruments.memory_experiment.run"


def rows(db, sql):
    with closing(sqlite3.connect(db)) as conn:
        return conn.execute(sql).fetchall()


@pytest.fixture
def model(tmp_path, monkeypatch):
    modules = tmp_path / "modules"
    modules.mkdir()
    shutil.copyfile(Path(__file__).with_name("fake_local_model.py"), modules / "fastembed.py")
    for name in ("fastembed", "onnxruntime"):
        info = modules / f"{name}-1.0.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(f"Name: {name}\nVersion: 1.0\n")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(modules), str(asof.REPO))))
    monkeypatch.syspath_prepend(str(modules))
    cache = tmp_path / (MARKER + "cache")
    cache.mkdir()
    (cache / "weights.onnx").write_bytes(b"fake weights")
    (cache / "tokenizer.json").write_text("{}")
    return cache


def store(tmp_path, n=70, summaries=True, hosted=True):
    from hermes_lcm.vector_store import EmbeddingIdentity, VectorStore
    from hermes_lcm.command import _record_embedding_catchup

    src = tmp_path / (MARKER + "source")
    src.mkdir()
    home = src / "payload-home"
    home.mkdir()
    (home / asof.PAYLOADS).mkdir()
    db = src / "lcm.db"
    with fixture.Clock() as clock, ExitStack() as stack:
        writer = fixture.Writer(db, home, clock, stack)
        ids = [writer.say("s", "c", "user", f"{MARKER} {i} " + "ordinary " * (530 if i == 0 else 4)) for i in range(n)]
        node = writer.summarize("s", [ids[0]], MARKER + " summary") if n and summaries else None
    if hosted and ids:
        with closing(VectorStore(db)) as vectors:
            identity = vectors.register_profile("hosted", "voyage", 2, task="chunk")
            vectors.record_chunk_embedding("hosted", "hosted", [1.0, 0.0], store_id=ids[0], chunk_index=0,
                                           char_start=0, char_end=1, token_estimate=1,
                                           identity=EmbeddingIdentity.canonical("voyage", "hosted", "", 2,
                                                                                "float32", "little", "chunk"))
            vectors.record_chunk_embedding("orphan", "hosted", [1.0, 0.0], store_id=999999, chunk_index=0,
                                           char_start=0, char_end=1, token_estimate=1,
                                           identity=EmbeddingIdentity.canonical("voyage", "hosted", "", 2,
                                                                                "float32", "little", "chunk"))
            if node:
                vectors.register_profile("hosted", "voyage", 2)
                vectors.record_embedding(str(node), "summary", "hosted", [1.0, 0.0],
                                         identity=vectors.capture_identity("hosted", provider="voyage"))
        _record_embedding_catchup(db, "chunk", identity, 0)
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("PRAGMA journal_mode=DELETE")
    return db, home / asof.PAYLOADS, ids


def call(tmp_path, db, model, name, *extra, processes=2, asynchronous=False, guard_only=False):
    work, out = tmp_path / (MARKER + "work" + name), tmp_path / (MARKER + "out" + name)
    args = [sys.executable, "-B", str(model.parent / "modules" / "fastembed.py"), "stage0-local", "--store", str(db), "--work", str(work),
            "--out", str(out), "--model-cache", str(model), "--processes", str(processes), "--allow-estimate", *map(str, extra)]
    # Fault injection uses only this stand-in and the Python audit guard. The
    # existing command tests still require the native network sandbox on macOS.
    env = {**os.environ, "STAGE0_FAKE_PYTHON_GUARD_ONLY": "1"} if guard_only else None
    p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    if asynchronous:
        return p, work, out
    stdout, stderr = p.communicate(timeout=90)
    assert MARKER not in stdout + stderr
    return p.returncode, work, out, stderr


def record(out):
    result = (out / "stage0-local.json").read_text()
    assert MARKER not in result
    value = json.loads(result)
    read.validate(value, local.PUBLIC, "stage0-local.json")
    return value


def vectors(db):
    return [rows(db, f"SELECT * FROM {table} ORDER BY 1,2") for table in ("lcm_chunk_vectors", "lcm_embedding_vectors")]


def test_copy_parallel_moment_and_operator_config(tmp_path, model, monkeypatch):
    db, payloads, ids = store(tmp_path)
    with closing(sqlite3.connect(db)) as conn, conn:  # a snapshot from before the stem index, during a live backfill
        conn.execute("DROP TABLE messages_fts_stem")
        conn.execute("INSERT INTO metadata(key, value) VALUES ('lcm_embedding_backfill_claim', ?)",
                     (json.dumps({"lease_id": "other", "claimed_at": time.time(), "expires_at": time.time() + 600}),))
    before = db.read_bytes(), db.stat().st_mtime_ns
    home = Path(os.environ["HOME"])
    (home / "config.yaml").write_text("lcm:\n  embedding_provider: voyage\n  embedding_storage_dtype: int8\n")
    monkeypatch.setenv("LCM_EMBEDDING_PROVIDER", "voyage")
    monkeypatch.setenv("LCM_EMBEDDING_MODEL", MARKER)
    monkeypatch.setenv("LCM_EMBEDDING_BACKFILL_BATCH_SIZE", "1")
    monkeypatch.setenv("LCM_EMBEDDING_BACKFILL_BUDGET_S", "0.00001")
    code, one, out, err = call(tmp_path, db, model, "one", "--first", 5, processes=1)
    assert code == 0, err
    r = record(out)
    assert r["model"] == "BAAI/bge-small-en-v1.5" and r["batch_size"] == 32
    assert r["counter"] in ("exact", "estimate") and r["over_limit"] is False
    assert r["system_denies_network"] is (sys.platform == "darwin")  # the stand-in model refuses to load without it, too
    assert r["chunks"]["cut"] == 1 and r["summaries"]["embedded"] == 1
    assert r["messages"] == {"local": len(ids), "source": 1, "both": 1, "local_only": len(ids) - 1, "source_only": 0}
    assert r["query_hit"] and all(t["equal"] for t in r["tables"].values())
    code, many, out, err = call(tmp_path, db, model, "many", "--first", 5)
    assert code == 0, err
    assert vectors(one / "lcm.db") == vectors(many / "lcm.db")
    # Compare the single-process seam with unmodified product backfill, too.
    from hermes_lcm import command, embedding_provider
    from hermes_lcm.config import LCMConfig, effective_embedding_model

    expected = tmp_path / "reference.db"
    with source_store(db) as (conn, _):
        local.copy_store(conn, expected)
    with monkeypatch.context() as patch:
        # As the command does: a guard that another test left in this process refuses the look-up for IPv6 at import.
        patch.setattr("socket.has_ipv6", False)
        from bench.instruments.memory_experiment.tests.fake_local_model import TextEmbedding

        patch.setattr(embedding_provider, "_load_fastembed", lambda: TextEmbedding)
        patch.setattr(command, "lcm_env_get", lambda key, default=None: default)
        patch.setenv("FASTEMBED_CACHE_PATH", str(model))
        patch.setenv("HF_HUB_OFFLINE", "1")
        cfg = LCMConfig(database_path=str(expected), embeddings_enabled=True, embedding_provider="fastembed",
                        embedding_model=effective_embedding_model("fastembed", ""))
        assert isinstance(command._embedding_register_profiles(cfg, expected, allow_download=False), dict)
        for fn, extra in ((command._chunk_backfill_run, {"policy": "conversational"}),
                          (command._embedding_backfill_summary_run, {})):
            result = fn(cfg, expected, apply=True, limit=1000, retry_uncertain=False, **extra)
            assert result["status"] == "complete"
    assert vectors(one / "lcm.db") == vectors(expected)
    assert (db.read_bytes(), db.stat().st_mtime_ns) == before
    assert rows(db, "SELECT DISTINCT provider FROM lcm_embedding_profile") == [("voyage",)]
    assert rows(many / "lcm.db", "SELECT DISTINCT provider FROM lcm_embedding_profile") == [("fastembed",)]
    assert many.stat().st_mode & 0o777 == 0o700 and (many / "lcm.db").stat().st_mode & 0o777 == 0o600
    cases = tmp_path / "cases.jsonl"
    cases.write_text(json.dumps(dict(id=MARKER, cohort="no_answer", turn=ids[10], opening="person", question=MARKER)) + "\n")
    stage0_out = tmp_path / "stage0"
    p = subprocess.run([sys.executable, "-B", "-m", MODULE, "stage0", "--store", str(many / "lcm.db"),
                        "--payloads", str(payloads), "--cases", str(cases), "--work", str(tmp_path / "moments"),
                        "--out", str(stage0_out), "--rule", str(Path(local.__file__).with_name("RULE.md")),
                        "--carry-vectors", "--allow-estimate"], capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr
    result = json.loads((stage0_out / "stage0.json").read_text())
    assert "reason" not in result["moments"][0]
    moment = tmp_path / "moment"
    asof.build(many / "lcm.db", payloads, ids[10], moment, carry_vectors=True)
    assert rows(moment / asof.STORE, "SELECT DISTINCT provider FROM lcm_embedding_profile") == [("fastembed",)]
    assert rows(moment / asof.STORE, "SELECT DISTINCT store_id FROM lcm_chunk_meta "
                "JOIN lcm_chunk_vectors USING(chunk_id, identity_hash) ORDER BY store_id") == [(i,) for i in ids[:10]]
    assert not rows(moment / asof.STORE, "SELECT vec FROM lcm_embedding_vectors")


@pytest.mark.parametrize("n,summaries", [(0, False), (8, False), (8, True)])
def test_small_and_empty(tmp_path, model, n, summaries):
    db, _, _ = store(tmp_path, n, summaries, False)
    code, work, out, err = call(tmp_path, db, model, "small", "--first", 5000, processes=1)
    assert code == 0, err
    r = record(out)
    assert r["chunks"]["found"] == r["chunks"]["embedded"] and r["summaries"]["embedded"] == int(summaries)
    assert r["query_hit"] == bool(n)


@pytest.mark.parametrize("mode", ["crash", "socket", "nan", "zero", "slow"])
def test_worker_failure_and_sigterm(tmp_path, model, mode):
    db, _, _ = store(tmp_path, hosted=False)
    (model / "mode").write_text(mode)
    p, work, out = call(tmp_path, db, model, mode, asynchronous=True)
    deadline = time.monotonic() + 30
    while not list(model.glob("pid-*")) and p.poll() is None and time.monotonic() < deadline:
        time.sleep(0.05)
    assert list(model.glob("pid-*"))
    if mode == "slow":
        p.send_signal(signal.SIGTERM)
    stdout, stderr = p.communicate(timeout=60)
    assert p.returncode != 0 and MARKER not in stdout + stderr
    for path in model.glob("pid-*"):
        with pytest.raises(ProcessLookupError):
            os.kill(int(path.name.split("-")[1]), 0)
    if mode == "slow":
        assert not (out / "stage0-local.json").exists()
        assert p.returncode == 130 and work.exists() and "remove its private working copy" in stderr


def no_workers(model):
    pids = list(model.glob("spawn-*"))
    assert pids
    for path in pids:
        with pytest.raises(ProcessLookupError):
            os.kill(int(path.name.split("-")[-1]), 0)


def wait_for_pid(p, model, prefix):
    deadline = time.monotonic() + 30
    while p.poll() is None and time.monotonic() < deadline:
        found = list(model.glob(prefix + "*"))
        if found:
            return int(found[0].name.split("-")[-1])
        time.sleep(0.05)
    pytest.fail("worker did not reach the injected fault")


def test_a_refused_priority_does_not_end_the_workers(tmp_path, model):
    db, _, _ = store(tmp_path, hosted=False)
    (model / "mode").write_text("nice-refused")
    code, _, out, err = call(tmp_path, db, model, "nice", guard_only=True)
    assert code == 0, err
    assert record(out)["worker_faults"] == [] and record(out)["stopped"] is None


def test_a_fault_while_the_model_loads_has_its_own_name_and_phase(tmp_path, model):
    db, _, _ = store(tmp_path, hosted=False)
    (model / "mode").write_text("load")
    code, _, out, err = call(tmp_path, db, model, "load", guard_only=True)
    assert code == 1 and MARKER not in err
    r = record(out)
    assert r["stopped"] == "backfill" and r["chunks"]["embedded"] == 0 and r["batches_retried"] == 1
    assert {(f["kind"], f["error"], f["during"]) for f in r["worker_faults"]} == {("error", "MemoryError", "starting")}
    no_workers(model)


@pytest.mark.parametrize("mode,kind,error", [("once", "error", "RuntimeError"), ("private", "error", "other"),
                                             ("parent", "parent", "OSError"), ("kill-once", "ended", None)])
def test_worker_retry_preserves_vectors_and_counts(tmp_path, model, mode, kind, error):
    db, _, _ = store(tmp_path, hosted=False)
    code, expected, out, err = call(tmp_path, db, model, "expected", processes=1, guard_only=True)
    assert code == 0, err
    original = record(out)
    assert original["worker_faults"] == [] and original["batches_retried"] == 0
    (model / "mode").write_text(mode)
    if mode == "kill-once":
        p, actual, out = call(tmp_path, db, model, mode, asynchronous=True, guard_only=True)
        try:
            os.kill(wait_for_pid(p, model, "kill-pid-"), signal.SIGKILL)
        finally:
            stdout, err = p.communicate(timeout=60)
        assert MARKER not in stdout + err
        code = p.returncode
    else:
        code, actual, out, err = call(tmp_path, db, model, mode, guard_only=True)
    assert code == 0, err
    r = record(out)
    assert r["stopped"] is None and r["batches_retried"] == 1
    row, = r["worker_faults"]
    assert row["kind"] == kind and row["error"] == error and row["batch"] == 1
    assert row["texts"] > 0 and row["longest"] > 0 and row["seconds"] >= 0
    if kind != "parent":
        assert row["during"] == "encoding" and row["peak_mb"] > 0
    if mode == "kill-once":
        assert row["exit"] == -signal.SIGKILL
    assert vectors(actual / "lcm.db") == vectors(expected / "lcm.db")
    assert r["chunks"] == original["chunks"] and r["summaries"] == original["summaries"]
    no_workers(model)


def test_second_worker_fault_stops(tmp_path, model):
    db, _, _ = store(tmp_path, hosted=False)
    (model / "mode").write_text("always")
    code, _, out, err = call(tmp_path, db, model, "always", guard_only=True)
    assert code == 1, err
    r = record(out)
    assert r["stopped"] == "backfill" and r["batches_retried"] == 1
    assert r["chunks"]["failed"]["worker"] > 0
    assert [(row["kind"], row["error"], row["batch"]) for row in r["worker_faults"]] == [
        ("error", "RuntimeError", 1), ("error", "RuntimeError", 1)]
    no_workers(model)


@pytest.mark.parametrize("mode", ["timeout", "socket", "nan", "zero"])
def test_worker_faults_without_retry(tmp_path, model, mode):
    db, _, _ = store(tmp_path, 1, hosted=False)
    (model / "mode").write_text(mode)
    code, _, out, err = call(tmp_path, db, model, mode, guard_only=True)
    assert code == 1, err
    r = record(out)
    assert r["stopped"] == "backfill" and r["batches_retried"] == 0
    if mode == "timeout":
        assert {row["kind"] for row in r["worker_faults"]} == {"timeout"}
        assert r["chunks"]["failed"]["worker"] > 0
    if mode == "socket":
        assert r["worker_faults"][0]["error"] == "NetworkBlocked"
    if mode in ("nan", "zero"):
        assert r["chunks"]["failed"]["invalid_vector"] > 0
    no_workers(model)


def test_fourth_fault_stops(tmp_path, model):
    db, _, _ = store(tmp_path, 800, summaries=False, hosted=False)
    (model / "mode").write_text("per-batch")
    code, _, out, err = call(tmp_path, db, model, "fourth", "--first", 1, guard_only=True)
    assert code == 1, err
    r = record(out)
    assert r["batches_retried"] == 3 and r["stopped"] == "backfill"
    assert r["chunks"]["failed"]["worker"] > 0
    assert [row["batch"] for row in r["worker_faults"]] == [2, 3, 4, 5]
    no_workers(model)


def test_retry_keeps_provider_deadline(tmp_path, model):
    db, _, _ = store(tmp_path, 1, hosted=False)
    (model / "mode").write_text("retry-timeout")
    code, _, out, err = call(tmp_path, db, model, "retry-timeout", guard_only=True)
    assert code == 1, err
    r = record(out)
    first, second = r["worker_faults"]
    assert r["batches_retried"] == 1 and r["stopped"] == "backfill"
    assert first["kind"] == "error" and second["kind"] == "timeout"
    assert first["batch"] == second["batch"] == 1
    assert 1.1 <= first["seconds"] < second["seconds"] < 3.8
    no_workers(model)


def test_sigterm_during_retry(tmp_path, model):
    db, _, _ = store(tmp_path, 1, hosted=False)
    (model / "mode").write_text("retry-slow")
    p, work, out = call(tmp_path, db, model, "retry-slow", asynchronous=True, guard_only=True)
    try:
        wait_for_pid(p, model, "retry-pid-")
    finally:
        p.send_signal(signal.SIGTERM)
        stdout, stderr = p.communicate(timeout=60)
    assert p.returncode == 130 and MARKER not in stdout + stderr
    assert not (out / "stage0-local.json").exists() and work.exists()
    assert len(list(model.glob("spawn-*"))) == 4
    no_workers(model)


def test_public_worker_fault_schema():
    row = dict(kind="error", error="RuntimeError", exit=1, during="encoding", peak_mb=10,
               texts=1, longest=2, batch=1, seconds=0.1)
    read.validate([row] * 20, local.PUBLIC["worker_faults"], "worker faults")
    with pytest.raises(Exception, match="outside the allowlist"):
        read.validate([row] * 21, local.PUBLIC["worker_faults"], "worker faults")
    with pytest.raises(Exception, match="outside the allowlist"):
        read.validate([dict(row, error="private text")], local.PUBLIC["worker_faults"], "worker faults")


def test_the_exact_counter_is_required_before_any_work(tmp_path, model):
    from bench.instruments.exact_rerun_rehearsal.safety import SocketGuard
    from bench.instruments.memory_experiment import chain
    from types import SimpleNamespace

    db, _, _ = store(tmp_path)
    args = SimpleNamespace(store=db, work=tmp_path / "w", out=tmp_path / "o", model_cache=model, processes=1,
                           time_limit_hours=1, first=5, allow_estimate=False)
    with chain.fixed_counter(None, offline=True) as kind:
        pass
    if kind == "exact":
        pytest.skip("this environment has the exact counter")
    with pytest.raises(Exception, match="exact token counter is not available"):
        local.run(args, SocketGuard())
    assert not args.work.exists() and not args.out.exists()


def test_checks_past_the_limit_are_recorded(tmp_path, model):
    db, _, _ = store(tmp_path)
    (model / "mutate").write_text("late")
    code, _, out, err = call(tmp_path, db, model, "late", "--time-limit-hours", 0.003)
    assert code == 0, err
    assert record(out)["over_limit"] is True and record(out)["stopped"] is None


def test_missing_model(tmp_path, model):
    db, _, _ = store(tmp_path, hosted=False)
    (model / "weights.onnx").rename(model / "missing")
    code, work, out, err = call(tmp_path, db, model, "missing")
    assert code != 0 and "warm it up" in err


@pytest.mark.parametrize("hours,first,reason", [(0.0015, 1, "projection"), (0.000001, 50, "time_limit")])
def test_limits(tmp_path, model, hours, first, reason):
    db, _, _ = store(tmp_path, 2 if reason == "projection" else 200, hosted=False)
    (model / "mode").write_text("delay")
    code, work, out, err = call(tmp_path, db, model, reason, "--first", first, "--time-limit-hours", hours, processes=1)
    assert code != 0, err
    assert record(out)["stopped"] == reason and (work / "lcm.db").exists()


@pytest.mark.parametrize("kind,reason", [("message", "checksum changed"), ("vector", "stored local vector invalid"),
                                         ("receipt", "carried vectors unavailable")])
def test_changed_copy_refused(tmp_path, model, kind, reason):
    db, _, _ = store(tmp_path, hosted=False)
    (model / "mutate").write_text(kind)
    code, work, out, err = call(tmp_path, db, model, kind, processes=1)
    assert code != 0 and reason in err and not (out / "stage0-local.json").exists()


def test_wall_limit_between_batches(tmp_path, model):
    db, _, _ = store(tmp_path, 1000, hosted=False)
    (model / "mode").write_text("delay")
    code, work, out, err = call(tmp_path, db, model, "between", "--time-limit-hours", 0.0008, processes=1)
    assert code != 0, err
    r = record(out)
    assert r["stopped"] == "time_limit" and 0 < r["chunks"]["embedded"] < r["chunks"]["found"]


def test_slices_keep_the_order_of_the_texts():
    from multiprocessing import Pipe
    from threading import Thread
    from types import SimpleNamespace

    pipes, seen = [], []
    never = [Pipe(duplex=False) for _ in range(3)]

    def work(incoming, outgoing):
        try:
            while True:
                texts = incoming.recv()
                seen.append(texts)
                outgoing.send([[float(len(t)), float(t.split()[0])] for t in texts])
        except (EOFError, OSError):
            pass

    for _ in range(3):
        incoming, send = Pipe(duplex=False)
        receive, outgoing = Pipe(duplex=False)
        pipes.append((send, receive))
        Thread(target=work, args=(incoming, outgoing), daemon=True).start()
    texts = [f"{i} " + "x" * (i * 37 % 101) for i in range(100)]
    children = [SimpleNamespace(sentinel=receive) for receive, _ in never]
    assert local.encode_parallel(children, pipes, texts, time.monotonic() + 20) == [
        [float(len(t)), float(i)] for i, t in enumerate(texts)]
    assert sorted(t for part in seen for t in part) == sorted(texts)
    assert all(len(part) <= local.SLICE for part in seen)
    # Each slice holds neighbours in length, so that a short text is not padded to a long one.
    assert all(max(map(len, part)) - min(map(len, part)) <= 25 for part in seen)
    assert len(pipes) == 3
    # A worker that has not answered at the deadline: no later batch may read from its pipe.
    unread, send = Pipe(duplex=False)
    receive, unused = Pipe(duplex=False)
    silent = [(send, receive)]
    with pytest.raises(Exception, match="timed out"):
        local.encode_parallel(children, silent, texts[:1], 0)
    with pytest.raises(Exception, match="earlier batch is unfinished"):
        local.encode_parallel(children, silent, texts[:1], time.monotonic() + 20)
