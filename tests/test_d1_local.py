"""D1 instrument proofs: deterministic fakes only, no FastEmbed/model downloads."""
import hashlib
import importlib.util
import json
import os
import signal
import subprocess
import sqlite3
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

import benchmarking.longmemeval as lme
from benchmarking.d1_cache import D1Cache, merge, seal

OPTIONS = {"dimension": 64, "normalization": "fake-unit", "mode": "document"}


class Fake(lme.StubEmbedder):
    def __init__(self):
        super().__init__()
        self.documents = []

    def embed_documents(self, texts):
        self.documents.extend(texts)
        return super().embed_documents(texts)


class BatchFake(lme.StubEmbedder):
    def __init__(self):
        super().__init__()
        self.calls = []

    def embed_documents(self, texts):
        self.calls.append(tuple(texts))
        shift = 1e-6 * (int(hashlib.sha256("\x1f".join(texts).encode()).hexdigest()[:8], 16) / 2**32)
        return [[v + shift for v in vector] for vector in super().embed_documents(texts)]


def drive(cache, batches):
    # Stricter than prewarm, whose seen set never repeats a key within an arm: these batches also
    # repeat keys an earlier call (owned by any worker) already embedded.
    for batch in batches:
        cache.embed_documents(batch)


class HashCache(D1Cache):
    def _lookup(self, keys):
        found = super()._lookup(keys)
        i, count = self.hash_partition
        found.update((k, [0.0] * self.dim) for k in keys if int(k[:16], 16) % count != i)
        return found


def test_build_partitions_cover_each_key_once(tmp_path, monkeypatch):
    texts = [f"unit {i}" for i in range(30)]
    embedded = []
    for part in range(3):
        monkeypatch.setenv("LCM_D1_BUILD_PARTITION", f"{part}/3")
        raw = Fake()
        builder = D1Cache(raw, tmp_path / f"part-{part}.sqlite", options=OPTIONS, readonly=False)
        monkeypatch.setenv("LCM_D1_BUILD_PARTITION", "not read again")
        owned = texts[part * 10:(part + 1) * 10]
        expected = [raw._embed(text) if text in owned else [0.0] * raw.dim for text in texts]
        for start in range(0, 30, 10):
            assert builder.embed_documents(texts[start:start + 10] + texts[start:start + 2]) == expected[start:start + 10] + expected[start:start + 2]
        # All keys recur in call 3, owned by part 0; none may be sent again.
        assert builder.embed_documents(texts) == expected
        assert raw.documents == owned
        with sqlite3.connect(builder.cache_path) as db:
            assert {row[0] for row in db.execute("SELECT key FROM entries")} == {builder.content_sha256(text) for text in owned}
        embedded.extend(raw.documents)
    assert sorted(embedded) == sorted(texts)


@pytest.mark.parametrize("count,legacy", [(2, False), (4, False), (2, True)])
def test_partitioned_merge_matches_serial_manifest(tmp_path, monkeypatch, count, legacy):
    monkeypatch.delenv("LCM_D1_BUILD_PARTITION", raising=False)
    texts = [f"unit {i}" for i in range(250)]
    arm1 = [texts[:100], texts[50:150] + texts[50:55], texts[140:200] + texts[:10], texts[200:] + texts[120:130]]
    arm2 = [[f"unit {i}" for i in range(220, 280)]]
    serial = tmp_path / "serial.sqlite"
    monkeypatch.setenv("LCM_D1_DISPATCH_LOG", str(tmp_path / "serial.jsonl"))
    raw = BatchFake()
    builder = D1Cache(raw, serial, options=OPTIONS, readonly=False)
    drive(builder, arm1)
    serial_arm1 = (tmp_path / "serial.jsonl").read_text().splitlines()
    monkeypatch.setenv("LCM_D1_DISPATCH_LOG", str(tmp_path / "serial-aa.jsonl"))
    drive(D1Cache(raw, serial, options=OPTIONS, readonly=False), arm2)
    expected = seal(serial)
    parts, calls, dispatches = [], [], []
    for part in range(count):
        monkeypatch.setenv("LCM_D1_DISPATCH_LOG", str(tmp_path / f"part-{part}.jsonl"))
        path = tmp_path / f"part-{part}.sqlite"
        provider = BatchFake()
        builder = (HashCache if legacy else D1Cache)(provider, path, options=OPTIONS, readonly=False)
        if legacy:
            builder.hash_partition = part, count
        else:
            builder.partition = part, count
        drive(builder, arm1)
        calls.extend(provider.calls)
        log = tmp_path / f"part-{part}.jsonl"
        dispatches.extend(log.read_text().splitlines() if log.exists() else [])
        parts.append(path)
    merged = tmp_path / "merged.sqlite"
    assert merge(parts, merged) == (len(texts), 0)
    assert all(path.exists() for path in parts)
    monkeypatch.setenv("LCM_D1_DISPATCH_LOG", str(tmp_path / "aa.jsonl"))
    provider = BatchFake()
    drive(D1Cache(provider, merged, options=OPTIONS, readonly=False), arm2)
    calls.extend(provider.calls)
    if legacy:
        assert seal(merged) != expected
        return
    assert seal(merged) == expected
    with closing(sqlite3.connect(serial)) as a, closing(sqlite3.connect(merged)) as b:
        query = "SELECT key, dim, payload, checksum FROM entries ORDER BY key"
        assert a.execute(query).fetchall() == b.execute(query).fetchall()
    assert sorted(calls) == sorted(raw.calls)
    assert sorted(dispatches) == sorted(serial_arm1)
    assert (tmp_path / "aa.jsonl").read_bytes() == (tmp_path / "serial-aa.jsonl").read_bytes()
    assert len({json.loads(line)["call"] for line in dispatches}) == len(dispatches)
    monkeypatch.setenv("LCM_D1_BUILD_PARTITION", "invalid but ignored by readers")
    monkeypatch.setenv("LCM_D1_DISPATCH_LOG", str(tmp_path / "reader-must-not-write.jsonl"))
    raw = Fake()
    D1Cache(raw, merged, options=OPTIONS).embed_documents(texts)
    assert not raw.documents
    assert not (tmp_path / "reader-must-not-write.jsonl").exists()


def test_compare_tool_seal_matches_d1_seal(tmp_path, monkeypatch):
    monkeypatch.delenv("LCM_D1_BUILD_PARTITION", raising=False)
    monkeypatch.delenv("LCM_D1_DISPATCH_LOG", raising=False)
    path = tmp_path / "cache.sqlite"
    D1Cache(Fake(), path, options=OPTIONS, readonly=False).embed_documents([f"unit {i}" for i in range(5)])
    compare = importlib.import_module("bench.tools.d1-shard-check.compare_d1_caches")
    assert compare.load_cache(path)[2] == seal(path)


@pytest.mark.parametrize("fault", ["identity", "duplicate"])
def test_merge_rejects_identity_mismatch_and_conflicting_duplicate(tmp_path, monkeypatch, fault):
    monkeypatch.delenv("LCM_D1_BUILD_PARTITION", raising=False)
    parts = [tmp_path / f"part-{i}.sqlite" for i in range(2)]
    for i, path in enumerate(parts):
        options = {**OPTIONS, "mode": "different"} if i and fault == "identity" else OPTIONS
        D1Cache(Fake(), path, options=options, readonly=False).embed_documents(["shared"])
    if fault == "duplicate":
        with sqlite3.connect(parts[1]) as db:
            db.execute("UPDATE entries SET checksum='different'")
    with pytest.raises(ValueError, match="model/options mismatch" if fault == "identity" else "conflicting duplicate"):
        merge(parts, tmp_path / "merged.sqlite")


def test_merge_counts_identical_duplicates_and_preserves_parts(tmp_path, monkeypatch):
    monkeypatch.delenv("LCM_D1_BUILD_PARTITION", raising=False)
    parts = [tmp_path / f"part-{i}.sqlite" for i in range(2)]
    for path in parts:
        D1Cache(Fake(), path, options=OPTIONS, readonly=False).embed_documents(["shared"])
    before = [path.read_bytes() for path in parts]
    assert merge(parts, tmp_path / "merged.sqlite") == (1, 1)
    assert [path.read_bytes() for path in parts] == before


@pytest.mark.parametrize("partition", ["", "0", "a/3", "0/0", "-1/3", "3/3", "0/2/3", "1.0/3"])
def test_malformed_build_partition_raises(tmp_path, monkeypatch, partition):
    monkeypatch.setenv("LCM_D1_BUILD_PARTITION", partition)
    with pytest.raises(ValueError, match="build partition"):
        D1Cache(Fake(), tmp_path / "part.sqlite", options=OPTIONS, readonly=False)


ARM1 = [[f"unit {i}" for i in range(100)], [f"unit {i}" for i in range(50, 150)] + [f"unit {i}" for i in range(50, 55)],
        [f"unit {i}" for i in range(140, 200)] + [f"unit {i}" for i in range(10)], [f"unit {i}" for i in range(200, 250)] + [f"unit {i}" for i in range(120, 130)]]


def test_plan_log_equals_serial_dispatch_log_and_verify_never_writes(tmp_path):
    compare = importlib.import_module("bench.tools.d1-shard-check.compare_d1_caches")
    serial, serial_log = tmp_path / "serial.sqlite", tmp_path / "serial.jsonl"
    raw = BatchFake()
    drive(D1Cache(raw, serial, options=OPTIONS, readonly=False, env={"LCM_D1_DISPATCH_LOG": str(serial_log)}), ARM1)
    plan_provider, plan_log = Fake(), tmp_path / "plan.jsonl"
    drive(D1Cache(plan_provider, tmp_path / "plan.sqlite", options=OPTIONS, readonly=False,
                  env={"LCM_D1_BUILD_PARTITION": "plan", "LCM_D1_DISPATCH_LOG": str(plan_log)}), ARM1)
    assert plan_log.read_bytes() == serial_log.read_bytes()
    assert not plan_provider.documents
    before = serial.read_bytes()
    sent = {row["call"]: row["sent"] for row in compare.jsonl(serial_log)}
    for provider, mismatched in ((BatchFake(), False), (SaltedFake(), True)):
        log, scratch = tmp_path / f"verify-{mismatched}.jsonl", tmp_path / f"verify-{mismatched}.sqlite"
        # Call 99 never happens: its absence from the log is the driver's to catch.
        drive(D1Cache(provider, scratch, options=OPTIONS, readonly=False, env={
            "LCM_D1_VERIFY_CALLS": "[0, 2, 3, 99]", "LCM_D1_VERIFY_AGAINST": str(serial), "LCM_D1_VERIFY_LOG": str(log)}), ARM1)
        assert compare.jsonl(log) == [{"call": call, "keys": sent[call], "mismatches": sent[call] if mismatched else 0} for call in (0, 2, 3)]
        assert provider.calls == [raw.calls[0], raw.calls[2], raw.calls[3]]
        assert compare.main(["verify", str(log)]) == int(mismatched)
        with closing(sqlite3.connect(scratch)) as db:
            assert db.execute("SELECT COUNT(*) FROM entries").fetchone() == (0,)
    with closing(sqlite3.connect(tmp_path / "plan.sqlite")) as db:
        assert db.execute("SELECT COUNT(*) FROM entries").fetchone() == (0,)
    assert serial.read_bytes() == before


@pytest.mark.parametrize("fault", [None, "extra", "skip"])
def test_dispatch_compare_detects_extra_or_skipped_part_call(tmp_path, fault):
    compare = importlib.import_module("bench.tools.d1-shard-check.compare_d1_caches")
    plan_log = tmp_path / "plan.jsonl"
    drive(D1Cache(Fake(), tmp_path / "plan.sqlite", options=OPTIONS, readonly=False,
                  env={"LCM_D1_BUILD_PARTITION": "plan", "LCM_D1_DISPATCH_LOG": str(plan_log)}), ARM1)
    logs, parts = [], []
    for part in range(2):
        batches = list(ARM1)
        if part == 1 and fault == "extra":
            batches += [["unplanned a"], ["unplanned b"]]  # Call 5 is owned by part 1.
        if part == 1 and fault == "skip":
            batches = batches[:3]  # Part 1 never makes its owned call 3.
        log, path = tmp_path / f"part-{part}.jsonl", tmp_path / f"part-{part}.sqlite"
        drive(D1Cache(BatchFake(), path, options=OPTIONS, readonly=False,
                      env={"LCM_D1_BUILD_PARTITION": f"{part}/2", "LCM_D1_DISPATCH_LOG": str(log)}), batches)
        logs.append(log)
        parts.append(path)
    out, equal = compare.dispatch(plan_log, *logs)
    assert equal is (fault is None)
    assert (out["only_parts"], out["only_serial"]) == {None: (0, 0), "extra": (1, 0), "skip": (0, 1)}[fault]
    units = sum(row["sent"] for row in compare.jsonl(plan_log))
    assert (merge(parts, tmp_path / "merged.sqlite")[0] == units) is (fault is None)


@pytest.mark.parametrize("env,message", [
    ({"LCM_D1_VERIFY_CALLS": "[0]", "LCM_D1_VERIFY_LOG": "log"}, "VERIFY_AGAINST"),
    ({"LCM_D1_VERIFY_CALLS": "[0]", "LCM_D1_VERIFY_AGAINST": "cache"}, "VERIFY_AGAINST"),
    ({"LCM_D1_VERIFY_CALLS": "[0]", "LCM_D1_VERIFY_AGAINST": "cache", "LCM_D1_VERIFY_LOG": "log", "LCM_D1_BUILD_PARTITION": "plan"}, "verify calls"),
    ({"LCM_D1_VERIFY_CALLS": '["0"]', "LCM_D1_VERIFY_AGAINST": "cache", "LCM_D1_VERIFY_LOG": "log"}, "verify calls"),
    ({"LCM_D1_VERIFY_CALLS": "[-1]", "LCM_D1_VERIFY_AGAINST": "cache", "LCM_D1_VERIFY_LOG": "log"}, "verify calls"),
    ({"LCM_D1_VERIFY_CALLS": "[true]", "LCM_D1_VERIFY_AGAINST": "cache", "LCM_D1_VERIFY_LOG": "log"}, "verify calls"),
])
def test_malformed_verify_mode_raises_and_readers_ignore_it(tmp_path, env, message):
    with pytest.raises(ValueError, match=message):
        D1Cache(Fake(), tmp_path / "scratch.sqlite", options=OPTIONS, readonly=False, env=env)
    path = tmp_path / "cache.sqlite"
    D1Cache(Fake(), path, options=OPTIONS, readonly=False, env={}).embed_documents(["alpha"])
    seal(path)
    assert D1Cache(Fake(), path, options=OPTIONS, env=env).verify_calls is None


def questions():
    return [lme.parse_question({
        "question_id": f"q{i}", "question_type": "single-session-user",
        "question": f"What is the code for project {i}?", "answer": f"code{i}",
        "question_date": "2023-01-01", "haystack_dates": ["2023-01-01"] * 3,
        "haystack_session_ids": [f"s{j}" for j in range(3)],
        "haystack_sessions": [[{"role": "user", "content": f"project {i} code{i}", "has_answer": True}],
                              [{"role": "user", "content": "Shared distractor about lunch"}],
                              [{"role": "assistant", "content": "Shared distractor about travel"}]],
        "answer_session_ids": ["s0"],
    }) for i in range(10)]


def test_ten_question_equivalence(tmp_path, monkeypatch):
    monkeypatch.delenv(lme.EMBED_CACHE_ENV, raising=False)
    raw = Fake()
    path = tmp_path / "cache.sqlite"
    builder = D1Cache(raw, path, options=OPTIONS, readonly=False)
    report = lme.prewarm_embedding_cache(questions(), builder)
    assert report["unique_request_units"] == len(set(raw.documents))
    assert len(raw.documents) == len(set(raw.documents))  # pre-embed each text once
    manifest_hash = seal(path)
    before = path.read_bytes()
    cached_raw = Fake()
    cached = D1Cache(cached_raw, path, options=OPTIONS)
    baseline_dir, cached_dir = tmp_path / "baseline", tmp_path / "cached"
    baseline_dir.mkdir()
    cached_dir.mkdir()
    proof = []
    for question in questions():
        baseline = lme.evaluate_question(question, Fake(), provider_name="stub", tmp_dir=baseline_dir, include_rankings=True, embeddings_enabled=True)
        actual = lme.evaluate_question(question, cached, provider_name="stub", tmp_dir=cached_dir, include_rankings=True, embeddings_enabled=True)
        assert actual["_candidate_rankings"] == baseline["_candidate_rankings"]
        for arm in lme.ARMS:
            for metric in ("recall@1", "recall@5", "recall@10", "ndcg@10", "turn"):
                assert actual[arm][metric] == baseline[arm][metric], (question.question_id, arm, metric)
        assert actual["embed_cache"]["hits"] > 0
        assert actual["embed_cache"]["misses"] == 0
        assert actual["embedding"]["wall_ms"] > 0
        assert actual["embedding"]["manifest_sha256"] == manifest_hash
        record = lme._question_checkpoint_record(question, actual)
        assert "embedding" not in record
        assert "embedding" not in record["arms"]
        proof.append({"question_id": question.question_id,
                      "baseline": {arm: {key: value for key, value in baseline[arm].items() if key != "latency_ms"} for arm in lme.ARMS},
                      "cached": {arm: {key: value for key, value in actual[arm].items() if key != "latency_ms"} for arm in lme.ARMS},
                      "rankings": actual["_candidate_rankings"]})
    assert not cached_raw.documents
    assert path.read_bytes() == before
    if os.environ.get("D1_EQUIVALENCE_REPORT"):
        Path(os.environ["D1_EQUIVALENCE_REPORT"]).write_text(json.dumps(proof, indent=2) + "\n")


def test_corrupt_entry_detected_recomputed_and_counted(tmp_path):
    path = tmp_path / "cache.sqlite"
    builder = D1Cache(Fake(), path, options=OPTIONS, readonly=False)
    expected = builder.embed_documents(["alpha", "beta"])
    seal(path)
    path.chmod(0o644)  # deliberate mutation of a test-owned fixture
    with sqlite3.connect(path) as db:
        db.execute("UPDATE entries SET payload=zeroblob(length(payload)) WHERE key=?", (builder.content_sha256("alpha"),))
    path.chmod(0o444)
    before = path.read_bytes()
    raw = Fake()
    cached = D1Cache(raw, path, options=OPTIONS)
    assert cached.embed_documents(["alpha", "beta", "a miss"])[:2] == expected
    assert raw.documents == ["alpha", "a miss"]
    assert (cached.hits, cached.misses, cached.corruptions) == (1, 2, 1)
    assert path.read_bytes() == before


@pytest.mark.parametrize("change", ["model", "dimension", "normalization", "mode", "product_sha", "role"])
def test_model_and_options_cannot_cross(tmp_path, change):
    path = tmp_path / "cache.sqlite"
    D1Cache(Fake(), path, options=OPTIONS, readonly=False).embed_documents(["alpha"])
    seal(path)
    raw, options = Fake(), dict(OPTIONS)
    if change == "model":
        raw.model_id = "different-model"
    else:
        options[change] = "different"
    with pytest.raises(ValueError, match="model/options mismatch"):
        D1Cache(raw, path, options=options)
    assert not raw.documents


def test_readers_share_sealed_cache(tmp_path):
    path = tmp_path / "cache.sqlite"
    expected = D1Cache(Fake(), path, options=OPTIONS, readonly=False).embed_documents(["alpha"])
    seal(path)
    def read(_):
        return D1Cache(Fake(), path, options=OPTIONS).embed_documents(["alpha"])
    with ThreadPoolExecutor(max_workers=3) as pool:
        assert list(pool.map(read, range(6))) == [expected] * 6


def driver():
    spec = importlib.util.spec_from_file_location("d1_driver", Path(__file__).resolve().parents[1] / "scripts/lcm_d1_local.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("fault", ["exit", "torn", "timeout", "older", "budget", "pretimeout",
                                  "timeout_lookup", "timeout_permission", "pretimeout_lookup", "pretimeout_permission"])
def test_parallel_driver_receipts_and_failure_isolation(tmp_path, monkeypatch, fault):
    cli = driver()
    if "_" in fault:
        fault, exception = fault.split("_")
        killpg = cli.os.killpg
        def raced_kill(pid, sig):
            killpg(pid, sig)  # Model a worker disappearing just before kill.
            if sig == signal.SIGKILL:
                raise {"lookup": ProcessLookupError, "permission": PermissionError}[exception]()
        monkeypatch.setattr(cli.os, "killpg", raced_kill)
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    monkeypatch.setattr(cli, "pin", lambda tree: ("b" if str(tree).endswith("candidate-tree") else "a") * 40)
    shards = tmp_path / "shards"
    qid = 0
    for k, size in enumerate([85] * 5 + [75]):
        directory = shards / f"shard-{k}"
        directory.mkdir(parents=True)
        (directory / "manifest.json").write_text(json.dumps({"questions": [{"question_id": f"q{i}"} for i in range(qid, qid + size)]}))
        qid += size
    (tmp_path / "manifest.json").write_text(json.dumps({"questions": [{"question_id": f"q{i}"} for i in range(500)]}))
    aa = tmp_path / "aa"
    aa.mkdir()
    (aa / "manifest.json").write_text(json.dumps({"questions": [{"question_id": f"q{i}"} for i in range(100)]}))
    lock = threading.Lock()
    joined = threading.Condition(lock)
    active, peak, roots, caps = 0, 0, [], []

    real_run_child = cli.run_child

    def fake_run(command, *, timeout, cwd, env, stdout, stderr, interrupt):
        nonlocal active, peak
        cache = Path(env[lme.EMBED_CACHE_ENV])
        if "prewarm-cache" in command:
            assert env["LCM_D1_CACHE_MODE"] == "build"
            options = {**OPTIONS, "product_sha": env["LCM_D1_PRODUCT_SHA"], "role": env["LCM_D1_ROLE"]}
            D1Cache(Fake(), cache, options=options, readonly=False).embed_documents(["shared"])
            Path(env["LCM_D1_THREAD_REPORT"]).write_text(json.dumps({
                "thread_cap_applied": fault != "older", "effective_intra_op_threads": 4 if fault == "budget" else (None if fault == "older" else 2),
                "reason": "unavailable" if fault == "older" else None,
            }))
            if fault == "pretimeout":
                return real_run_child([sys.executable, "-c", "import time; time.sleep(60)"], timeout=timeout, stdout=stdout, stderr=stderr)
            return {"exit_code": 0, "timed_out": False}
        assert env["LCM_D1_CACHE_MODE"] == "read"
        if fault == "timeout" and "shard-1" in env["TMPDIR"]:
            return real_run_child([sys.executable, "-c", "import subprocess,sys,time; subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); time.sleep(60)"], timeout=timeout, stdout=stdout, stderr=stderr)
        with joined:
            active += 1
            peak = max(peak, active)
            roots.append((env["HERMES_HOME"], env["TMPDIR"]))
            caps.append(int(env["LCM_D1_ORT_THREADS"]))
            joined.notify_all()
            # Hold each worker until three have overlapped once, so the peak never depends on CI timing.
            joined.wait_for(lambda: peak >= 3, timeout=10)
        out = Path(command[command.index("--output") + 1])
        out.mkdir(parents=True)
        row = {"question_id": "q0", "embed_cache": {"hits": 2, "misses": 1}}
        torn = '{"question_id":' if fault == "torn" and out.name == "shard-1" else ""
        (out / "per_question_checkpoint.jsonl").write_text(json.dumps(row) + "\n" + torn)
        (out / "embedding-metrics.jsonl").write_text(json.dumps({
            "question_id": "q0", "wall_ms": 4, "hits": 2, "misses": 1, "corruptions": 1,
        }) + "\n")
        with lock:
            active -= 1
        return {"exit_code": int(fault == "exit" and out.name == "shard-1"), "timed_out": False}

    monkeypatch.setattr(cli, "run_child", fake_run)
    out = tmp_path / "output"
    assert cli.main(["--product", "base=base-tree", "--product", "candidate=candidate-tree",
                     "--prepared-dir", str(tmp_path), "--shards-dir", str(shards),
                     "--aprime-dir", str(aa), "--output", str(out), "--scratch", str(tmp_path / "scratch"), "--worker-timeout", "0.05"]) == int(fault != "older")
    assert all(signal.getsignal(sig) == handler for sig, handler in previous.items())
    receipt = json.loads((out / "d1-receipt.json").read_text())
    if os.environ.get("D1_DRIVER_REPORT_DIR"):
        Path(os.environ["D1_DRIVER_REPORT_DIR"], f"driver-{fault}.json").write_text(json.dumps(receipt, indent=2) + "\n")
    assert receipt["fresh_output_guard_already_existed"] is True
    if fault in {"budget", "pretimeout"}:
        assert not receipt["arms"]
        assert not receipt["thread_budget_ok"] if fault == "budget" else all(row["timed_out"] and row["exit_code"] == 124 for row in receipt["preembed"])
        return
    if fault == "older":
        assert all(not role["thread_cap_applied"] and role["effective_intra_op_threads"] is None for role in receipt["role_threads"].values())
    assert len(receipt["arms"]) == 16
    assert {(arm["role"], arm["arm"]) for arm in receipt["arms"]} == {
        (role, name) for role in ("base", "candidate")
        for name in [*(f"shard-{i}" for i in range(6)), "aa-A", "aa-Aprime"]
    }
    assert sum(arm["exit_code"] for arm in receipt["arms"]) == (2 if fault == "exit" else 248 if fault == "timeout" else 0)
    assert sum(bool(arm["parse_error"]) for arm in receipt["arms"]) == (2 if fault == "torn" else 0)
    assert peak == 3
    assert peak * max(caps) <= receipt["thread_budget"] == 8
    assert len(set(roots)) == len(roots) == (14 if fault == "timeout" else 16)
    assert receipt["products"] == {"base": "a" * 40, "candidate": "b" * 40}
    assert len(set(receipt["cache_manifests"].values())) == 2
    for arm in receipt["arms"]:
        assert arm["product_sha"] == receipt["products"][arm["role"]]
        assert arm["cache_manifest_sha256"] == receipt["cache_manifests"][arm["role"]]
        assert arm["cache_manifest_sha256"] == hashlib.sha256((out / arm["role"] / "embeddings.manifest.json").read_bytes()).hexdigest()
        if arm["timed_out"]:
            assert arm["exit_code"] == 124 and not arm["parse_error"]
            continue
        if arm["parse_error"]:
            assert "JSONDecodeError" in arm["parse_error"]
            continue
        assert arm["cache_hit_rate"] == 2 / 3
        assert arm["cache_corruptions"] == 1
        assert arm["embedding_wall_ms"] == 4


def test_harness_cache_env_shim(tmp_path, monkeypatch):
    monkeypatch.setenv(lme.EMBED_CACHE_ENV, str(tmp_path / "cache.sqlite"))
    monkeypatch.setenv("LCM_D1_CACHE_MODE", "build")
    monkeypatch.setenv("LCM_D1_PRODUCT_SHA", "a" * 40)
    monkeypatch.setenv("LCM_D1_ROLE", "base")
    builder = lme.resolve_harness_provider("stub", "")
    assert isinstance(builder, D1Cache)
    expected = builder.embed_documents(["exact text"])
    seal(builder.cache_path)
    monkeypatch.setenv("LCM_D1_CACHE_MODE", "read")
    assert lme.resolve_harness_provider("stub", "").embed_documents(["exact text"]) == expected
    monkeypatch.setenv("LCM_D1_CACHE_MODE", "typo")
    with pytest.raises(ValueError, match="mode must be"):
        lme.resolve_harness_provider("stub", "")


def test_role_bound_caches_score_with_their_own_vectors(tmp_path, monkeypatch):
    class Candidate(Fake):
        def embed_documents(self, texts):
            return [[-x for x in vector] for vector in super().embed_documents(texts)]

    question = questions()[0]
    rankings, vectors, keys = {}, {}, {}
    for role, sha, factory in (("base", "a" * 40, Fake), ("candidate", "b" * 40, Candidate)):
        path = tmp_path / role / "cache.sqlite"
        path.parent.mkdir()
        monkeypatch.setenv(lme.EMBED_CACHE_ENV, str(path))
        monkeypatch.setenv("LCM_D1_CACHE_MODE", "build")
        monkeypatch.setenv("LCM_D1_PRODUCT_SHA", sha)
        monkeypatch.setenv("LCM_D1_ROLE", role)
        monkeypatch.setattr(lme, "StubEmbedder", factory)
        builder = lme.resolve_harness_provider("stub", "")
        assert builder.options["product_sha"] == sha
        assert builder.options["role"] == role
        lme.prewarm_embedding_cache([question], builder)
        vectors[role] = builder.embed_documents(["shared text"])
        keys[role] = builder.content_sha256("shared text")
        seal(path)
        baseline = lme.evaluate_question(question, factory(), provider_name="stub", tmp_dir=tmp_path / f"{role}-raw", include_rankings=True, embeddings_enabled=True)
        monkeypatch.setenv("LCM_D1_CACHE_MODE", "read")
        cached = lme.resolve_harness_provider("stub", "")
        actual = lme.evaluate_question(question, cached, provider_name="stub", tmp_dir=tmp_path / f"{role}-cached", include_rankings=True, embeddings_enabled=True)
        assert actual["_candidate_rankings"] == baseline["_candidate_rankings"]
        for arm in lme.ARMS:
            for metric in ("recall@1", "recall@5", "recall@10", "ndcg@10", "turn"):
                assert actual[arm][metric] == baseline[arm][metric]
        assert cached.embed_documents(["shared text"]) == vectors[role]
        assert cached.hits > 0 and cached.misses == 0
        assert not cached._provider.documents
        rankings[role] = actual["_candidate_rankings"]
    assert keys["base"] != keys["candidate"]
    assert vectors["base"] != vectors["candidate"]
    assert rankings["base"] != rankings["candidate"]


@pytest.mark.parametrize("dirty", [False, True])
def test_pin_resolves_head_and_refuses_dirty_tree(tmp_path, monkeypatch, dirty):
    cli = driver()
    calls = []

    def git(command, **kwargs):
        assert kwargs["timeout"] == 60
        calls.append(command)
        if command[-1] == "--porcelain":
            return b" M embedding_provider.py\n" if dirty else b""
        assert command[-2:] == ["rev-parse", "HEAD"]
        return "a" * 40 + "\n"

    monkeypatch.setattr(cli.subprocess, "check_output", git)
    if dirty:
        with pytest.raises(ValueError, match="clean product"):
            cli.pin(tmp_path)
        assert len(calls) == 1
    else:
        assert cli.pin(tmp_path) == "a" * 40
        assert calls[-1] == ["git", "-C", str(tmp_path), "rev-parse", "HEAD"]


def test_cached_aa_checkpoint_compatible_with_release_scorer(tmp_path, monkeypatch):
    monkeypatch.setenv(lme.EMBED_CACHE_ENV, str(tmp_path / "cache.sqlite"))
    monkeypatch.setenv("LCM_D1_PRODUCT_SHA", "a" * 40)
    monkeypatch.setenv("LCM_D1_ROLE", "base")
    monkeypatch.setenv("LCM_D1_CACHE_MODE", "build")
    builder = lme.resolve_harness_provider("stub", "")
    lme.prewarm_embedding_cache(questions()[:2], builder)
    manifest = seal(builder.cache_path)
    monkeypatch.setenv("LCM_D1_CACHE_MODE", "read")
    evaluate = lme.evaluate_question
    wall_ms = 10

    def timed(*args, **kwargs):
        scored = evaluate(*args, **kwargs)
        scored["embedding"]["wall_ms"] = wall_ms  # deterministic, different arm timings
        return scored

    monkeypatch.setattr(lme, "evaluate_question", timed)
    runs, timings = [], []
    for name in ("A", "Aprime"):
        checkpoint = tmp_path / name / "per_question_checkpoint.jsonl"
        lme.run_harness(questions()[:2], provider_name="stub", model="", tmp_dir=tmp_path / f"{name}-db",
                        checkpoint_path=checkpoint, reuse_db_template=False)
        runs.append({r["question_id"]: r for r in map(json.loads, checkpoint.read_text().splitlines()) if "question_id" in r})
        metrics = list(map(json.loads, checkpoint.with_name("embedding-metrics.jsonl").read_text().splitlines()))
        assert {r["question_id"] for r in metrics} == set(runs[-1])
        assert all(r["hits"] > 0 and r["misses"] == 0 and r["manifest_sha256"] == manifest for r in metrics)
        timings.append([r["wall_ms"] for r in metrics])
        wall_ms += 10

    # Minimal comparison from the v0.29.0-rc2 release kit's u-off/aa.py,
    # VOLATILE/strip and disc_rows: only latency_ms and ingest_ms are volatile.
    def strip(value):
        if isinstance(value, dict):
            return {k: strip(v) for k, v in value.items() if k not in {"latency_ms", "ingest_ms"}}
        return value

    a, b = runs
    discordant = sorted(q for q in set(a) | set(b) if strip(a.get(q)) != strip(b.get(q)))
    assert timings == [[10, 10], [20, 20]]
    assert discordant == []
    assert all("embedding" not in r and "embedding" not in r["arms"] for run in runs for r in run.values())


def test_fastembed_thread_cap_without_loading_model(tmp_path, monkeypatch):
    lme._ensure_hermes_lcm_package()
    from hermes_lcm import embedding_provider as ep, embedding_maintenance as em
    class FakeFastembed(Fake):
        def __init__(self, model, **kwargs):
            super().__init__()
            self.model_id = model
        def _cache_key(self):
            return self.model_id, "fake-cache", 4
        def warmup(self):
            self._cache_key()
            return self.embed_query("warmup")
    monkeypatch.setattr(ep, "FastembedProvider", FakeFastembed)
    monkeypatch.setattr(em, "note_local_model_present", lambda _: None)
    monkeypatch.delenv(lme.EMBED_CACHE_ENV, raising=False)
    monkeypatch.setenv("LCM_D1_ORT_THREADS", "2")
    report = tmp_path / "threads.json"
    monkeypatch.setenv("LCM_D1_THREAD_REPORT", str(report))
    provider = lme.resolve_harness_provider("fastembed", "fake-model")
    assert provider._cache_key()[2] == 2
    assert json.loads(report.read_text()) == {"thread_cap_applied": True, "effective_intra_op_threads": 2, "reason": None}


def test_missing_sealed_row_is_corruption(tmp_path):
    path = tmp_path / "cache.sqlite"
    builder = D1Cache(Fake(), path, options=OPTIONS, readonly=False)
    expected = builder.embed_documents(["alpha"])
    seal(path)
    path.chmod(0o644)
    with sqlite3.connect(path) as db:
        db.execute("DELETE FROM entries WHERE key=?", (builder.content_sha256("alpha"),))
    path.chmod(0o444)
    before = path.read_bytes()
    raw = Fake()
    cached = D1Cache(raw, path, options=OPTIONS)
    assert cached.embed_documents(["alpha", "ordinary miss"])[:1] == expected
    assert (cached.hits, cached.misses, cached.corruptions) == (0, 2, 1)
    assert raw.documents == ["alpha", "ordinary miss"]
    assert path.read_bytes() == before


@pytest.mark.parametrize("fault", ["mismatch", "duplicate", "aprime", "output"])
def test_driver_refuses_inputs_before_workers(tmp_path, monkeypatch, capsys, fault):
    cli = driver()
    monkeypatch.setattr(cli, "pin", lambda _: "a" * 40)
    def manifest(directory, ids):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "manifest.json").write_text(json.dumps({"questions": [{"question_id": q} for q in ids]}))
    ids = [f"q{i}" for i in range(500)]
    manifest(tmp_path / "prepared", ids)
    for k in range(6):
        selected = ids[k::6]
        if k == 0 and fault in {"mismatch", "duplicate"}:
            selected[0] = "other" if fault == "mismatch" else "q1"
        manifest(tmp_path / "shards" / f"shard-{k}", selected)
    manifest(tmp_path / "aa", ids[:99] + (["other"] if fault == "aprime" else [ids[99]]))
    out = tmp_path / "out"
    if fault == "output":
        out.mkdir()
        (out / "existing").write_text("preserve")
    monkeypatch.setattr(cli, "run_child", lambda *a, **k: pytest.fail("worker started"))
    with pytest.raises(SystemExit, match="2"):
        cli.main(["--product", "base=base", "--product", "candidate=candidate",
                  "--prepared-dir", str(tmp_path / "prepared"), "--shards-dir", str(tmp_path / "shards"),
                  "--aprime-dir", str(tmp_path / "aa"), "--output", str(out), "--scratch", str(tmp_path / "scratch")])
    error = capsys.readouterr().err
    assert {"mismatch": "partition", "duplicate": "duplicate question", "aprime": "subset", "output": "fresh directory"}[fault] in error
    if fault == "output":
        assert (out / "existing").read_text() == "preserve"


@pytest.mark.parametrize("effective", [None, 1])
def test_older_provider_proceeds_without_hook(tmp_path, monkeypatch, effective):
    lme._ensure_hermes_lcm_package()
    from hermes_lcm import embedding_provider as ep, embedding_maintenance as em
    class OlderProvider(Fake):
        def __init__(self, model, **kwargs):
            super().__init__()
        def warmup(self):
            if effective is not None:
                self._model = SimpleNamespace(model=SimpleNamespace(model=SimpleNamespace(get_session_options=lambda: SimpleNamespace(intra_op_num_threads=effective))))
            return self.embed_query("warmup")
    monkeypatch.setattr(ep, "FastembedProvider", OlderProvider)
    monkeypatch.setattr(em, "note_local_model_present", lambda _: None)
    monkeypatch.delenv(lme.EMBED_CACHE_ENV, raising=False)
    monkeypatch.setenv("LCM_D1_ORT_THREADS", "2")
    report = tmp_path / "threads.json"
    monkeypatch.setenv("LCM_D1_THREAD_REPORT", str(report))
    assert lme.resolve_harness_provider("fastembed", "fake-model").dim == 64
    receipt = json.loads(report.read_text())
    assert receipt["thread_cap_applied"] is False
    assert receipt["effective_intra_op_threads"] == effective
    assert bool(receipt["reason"]) == (effective is None)


def wait_until(predicate, seconds=8):
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        if predicate():
            return
        time.sleep(0.025)
    assert predicate(), "condition did not become true before deadline"


def pid_gone(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def test_timeout_kills_grandchild(tmp_path):
    cli = driver()
    grand_pid = tmp_path / "grand.pid"
    parent_pid = tmp_path / "parent.pid"
    grand_code = f"import os,time; from pathlib import Path; Path({str(grand_pid)!r}).write_text(str(os.getpid())); time.sleep(60)"
    code = (f"import os,subprocess,sys,time; from pathlib import Path; Path({str(parent_pid)!r}).write_text(str(os.getpid())); "
            f"subprocess.Popen([sys.executable, '-c', {grand_code!r}]); time.sleep(60)")
    try:
        result = cli.run_child([sys.executable, "-c", code], timeout=1)
        assert result == {"exit_code": 124, "timed_out": True}
        assert grand_pid.exists(), "grandchild must have started before timeout"
        wait_until(lambda: pid_gone(int(grand_pid.read_text())), seconds=3)
    finally:
        if parent_pid.exists():
            try:
                os.killpg(int(parent_pid.read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass


def driver_args(root):
    ids = [f"q{i}" for i in range(500)]
    def manifest(directory, selected):
        directory.mkdir(parents=True)
        (directory / "manifest.json").write_text(json.dumps({"questions": [{"question_id": q} for q in selected]}))
    manifest(root / "prepared", ids)
    manifest(root / "aa", ids[:100])
    for k in range(6):
        manifest(root / "shards" / f"shard-{k}", ids[k::6])
    return ["--product", "base=base", "--product", "candidate=candidate",
            "--prepared-dir", str(root / "prepared"), "--shards-dir", str(root / "shards"),
            "--aprime-dir", str(root / "aa"), "--output", str(root / "out"), "--scratch", str(root / "scratch")]


def fake_build_child(env, units, provider=None):
    """Run one build child in-process from its own environment, as the worker would."""
    builder = D1Cache(provider or Fake(), env[lme.EMBED_CACHE_ENV], options={**OPTIONS, "role": env["LCM_D1_ROLE"]}, readonly=False, env=env)
    for start in range(0, len(units), 10):
        builder.embed_documents(units[start:start + 10])


UNITS = [f"unit {i}" for i in range(30)]
PROOF_KEYS = {"workers", "build_threads", "env", "plan_calls", "plan_units", "dispatch_compare", "verify_calls", "verify_mismatches",
              "merged_entries", "aprime_units", "aprime_dispatches", "embedding_path_fingerprint", "runtime", "sealed", "failure"}


@pytest.mark.parametrize("workers,failed_arm,reported,requested", [(None, None, 2, None), (1, None, 2, None), (2, None, 2, None), (2, "preembed", 2, None), (2, "preembed-aa", 2, None), (2, "preembed-plan", 2, None), (3, None, 1, 1), (3, None, 2, 1), (3, None, 6, 1), (4, None, 1, 1)])
def test_build_worker_launch_plan_and_failure_isolation(tmp_path, monkeypatch, workers, failed_arm, reported, requested):
    failed_role = "candidate" if failed_arm else None
    cli = driver()
    argv = driver_args(tmp_path)
    if workers is not None:
        argv += ["--build-workers", str(workers)]
    if requested is not None:
        argv += ["--build-threads", str(requested)]
    monkeypatch.setenv("LCM_D1_BUILD_PARTITION", "1/2")  # A stray parent value must reach no serial or read child.
    monkeypatch.setenv("LCM_D1_DISPATCH_LOG", str(tmp_path / "parent-dispatch.jsonl"))
    for name in [*cli.PROOF_ENV, "LCM_D1_LOOKUP_LOG"]:  # Stray values must reach no child; the owners get their own.
        monkeypatch.setenv(name, "stray")
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    monkeypatch.setenv("LCM_LONGMEMEVAL_FASTEMBED_CACHE", str(tmp_path / "no-models"))
    monkeypatch.setattr(cli, "pin", lambda _: "a" * 40)
    parallel = workers is not None and workers > 1
    # Every part and both plan workers overlap once: the plan runs beside the parts.
    joined = threading.Barrier(2 * workers + 2) if parallel else None
    builds, reads = [], []
    common = ["--dataset-label", "m", "--provider", "fastembed", "--model", "BAAI/bge-small-en-v1.5"]

    def fake_run(command, *, env, stdout, **kwargs):
        role, name = env["LCM_D1_ROLE"], Path(env["TMPDIR"]).name
        cache = Path(env[lme.EMBED_CACHE_ENV])
        prefix = [sys.executable, str(Path(cli.__file__).resolve()), "--worker", str(Path(role).resolve()), "a" * 40, "a" * 40]
        proof_env = {key: env[key] for key in cli.PROOF_ENV if key in env}
        if env["LCM_D1_CACHE_MODE"] == "build":
            part = int(name.rsplit("-", 1)[1]) if name.startswith("preembed-part-") else None
            prepared = tmp_path / ("aa" if name == "preembed-aa" else "prepared")
            assert command == [*prefix, "prewarm-cache", "--prepared-dir", str(prepared), "--shards-manifest", str(prepared), *common]
            assert env["LCM_D1_ORT_THREADS"] == env["OMP_NUM_THREADS"] == (str(requested or 2) if name != "preembed-aa" else "2")
            assert env["PYTHONHASHSEED"] == "0"
            assert env.get("LCM_D1_LOOKUP_LOG") == (str(tmp_path / "out" / f"{role}-preembed-aa-lookups.jsonl") if name == "preembed-aa" else None)
            parts = tmp_path / "out" / role / "parts"
            assert cache == {"preembed-plan": parts / "plan.sqlite", "preembed-verify": parts / "verify.sqlite"}.get(
                name, parts / f"part-{part}.sqlite" if part is not None else tmp_path / "out" / role / "embeddings.sqlite")
            assert env.get("LCM_D1_BUILD_PARTITION") == (f"{part}/{workers}" if part is not None else "plan" if name == "preembed-plan" else None)
            if name == "preembed-verify":
                assert proof_env == {"LCM_D1_VERIFY_CALLS": "[0, 1, 2]", "LCM_D1_VERIFY_AGAINST": str(tmp_path / "out" / role / "embeddings.sqlite"),
                                     "LCM_D1_VERIFY_LOG": str(tmp_path / "out" / f"{role}-preembed-verify-verify.jsonl")}
            else:
                assert not proof_env
            if parallel and name in {"preembed-verify", "preembed-aa"}:
                assert cache.exists() if name == "preembed-aa" else Path(proof_env["LCM_D1_VERIFY_AGAINST"]).exists()
                assert {(role, f"preembed-part-{p}") for p in range(workers)} | {(role, "preembed-plan")} <= set(builds)
            assert env["LCM_D1_DISPATCH_LOG"] == str(tmp_path / "out" / f"{role}-{name}-dispatch.jsonl")
            assert Path(stdout.name).name == f"{role}-{name}.log"
            assert Path(env["LCM_D1_THREAD_REPORT"]).name == f"{role}-{name}-threads.json"
            assert Path(env["TMPDIR"]) == tmp_path / "scratch" / role / name
            assert Path(env["HERMES_HOME"]) == Path(env["TMPDIR"]) / "home"
            builds.append((role, name))
            if parallel and name not in {"preembed-verify", "preembed-aa"}:
                joined.wait(timeout=10)
            fake_build_child(env, UNITS)
            if not parallel and role == "base" and name == "preembed-aa":
                Path(env["LCM_D1_DISPATCH_LOG"]).write_text(json.dumps({"call": 0, "sent": 1, "keys_sha256": "a" * 64}) + "\n")
            Path(env["LCM_D1_THREAD_REPORT"]).write_text(json.dumps({"effective_intra_op_threads": reported}))
            return {"exit_code": 7 if role == failed_role and name in {failed_arm, f"{failed_arm}-part-0"} else 0, "timed_out": False}
        reads.append(role)
        assert env["LCM_D1_ORT_THREADS"] == env["OMP_NUM_THREADS"] == "2"
        assert not proof_env and "PYTHONHASHSEED" not in env and "LCM_D1_LOOKUP_LOG" not in env
        assert "LCM_D1_BUILD_PARTITION" not in env
        assert "LCM_D1_DISPATCH_LOG" not in env
        assert cache == tmp_path / "out" / role / "embeddings.sqlite"
        out = Path(command[command.index("--output") + 1])
        out.mkdir(parents=True)
        (out / "per_question_checkpoint.jsonl").write_text('{"question_id":"q0"}\n')
        (out / "embedding-metrics.jsonl").write_text(json.dumps({"wall_ms": 1, "hits": 1, "misses": 0, "corruptions": 0}) + "\n")
        return {"exit_code": 0, "timed_out": False}

    monkeypatch.setattr(cli, "run_child", fake_run)
    # An uncapped product's build report exceeds the shard budget, or the 2 * P concurrent builders exceed it: no arm runs.
    build_refused = parallel and 2 * workers * reported > 8
    refused = 3 * reported > 8 or build_refused
    assert cli.main(argv) == int(failed_role is not None or refused)
    receipt = json.loads((tmp_path / "out/d1-receipt.json").read_text())
    assert set(receipt["cache_manifests"]) == ({"base"} if failed_role else {"base", "candidate"})
    assert len(reads) == (0 if refused else 8 if failed_role else 16)
    assert receipt["thread_budget_ok"] is not refused
    assert receipt["build_thread_budget_ok"] is not build_refused
    assert receipt["shard_thread_budget_ok"] is not (3 * reported > 8)
    assert set(receipt["embedding_path"]) == {"base", "candidate"}
    if parallel:
        merged_roles = ["base"] if failed_arm in {"preembed", "preembed-plan"} else ["base", "candidate"]
        assert sorted(builds) == sorted([(role, f"preembed-part-{p}") for role in ("base", "candidate") for p in range(workers)]
                                        + [(role, "preembed-plan") for role in ("base", "candidate")]
                                        + [(role, name) for role in merged_roles for name in ("preembed-verify", "preembed-aa")])
        assert receipt["aprime_dispatches"] == {"base": 0, "candidate": None if failed_arm else 0}
        assert receipt["build_workers"] == workers
        assert receipt["build_threads_requested"] == (requested or 2)
        assert receipt["merged_entries"] == {role: 30 for role in merged_roles}
        assert receipt["duplicate_keys"] == {role: 0 for role in merged_roles}
        assert receipt["build_threads"] == {role: [{"effective_intra_op_threads": reported}] * workers for role in merged_roles}
        assert receipt["role_threads"] == {role: {"effective_intra_op_threads": reported} for role in receipt["cache_manifests"]}
        assert receipt["thread_budget_fully_known"] is (not failed_role)
        assert [(r["role"], r["part"], r["arm"]) for r in receipt["preembed"]] == (
            [(role, part, "preembed") for role in ("base", "candidate") for part in range(workers)]
            + [(role, None, "preembed-plan") for role in ("base", "candidate")]
            + [(role, None, arm) for role in merged_roles for arm in ("preembed-verify", "preembed-aa")])
        assert all({"role", "part", "arm", "exit_code", "timed_out", "elapsed_s"} == set(row) and row["elapsed_s"] >= 0 for row in receipt["preembed"])
        for role, proof in receipt["partition_proof"].items():
            assert set(proof) == PROOF_KEYS
            assert (proof["workers"], proof["build_threads"]) == (workers, requested or 2)
            assert proof["env"] == {"LCM_D1_ORT_THREADS": str(requested or 2), "OMP_NUM_THREADS": str(requested or 2), "PYTHONHASHSEED": "0"}
            assert proof["embedding_path_fingerprint"] == receipt["embedding_path"][role]["sha256"]
            assert set(proof["runtime"]) == {"fastembed", "onnxruntime", "tokenizers", "model_files_sha256"}
            assert proof["sealed"] is (role != failed_role)
            if role == failed_role:
                assert proof["failure"] == ("the A-prime pre-embed failed" if failed_arm == "preembed-aa" else "a part or plan worker failed")
                assert not (tmp_path / "out" / failed_role / "embeddings.manifest.json").exists()
                continue
            assert proof["failure"] is None
            assert (proof["plan_calls"], proof["plan_units"], proof["merged_entries"]) == (3, 30, 30)
            assert proof["dispatch_compare"] == {"exit": 0, "only_serial": 0, "only_parts": 0, "count_mismatch": 0, "hash_mismatch": 0,
                                                 "duplicate_plan_calls": 0, "duplicate_part_calls": 0}
            assert (proof["verify_calls"], proof["verify_mismatches"], proof["aprime_units"], proof["aprime_dispatches"]) == ([0, 1, 2], 0, 30, 0)
            # The plan worker wrote only its own scratch DB and sent nothing; the merge target came from the parts alone.
            with closing(sqlite3.connect(tmp_path / "out" / role / "parts" / "plan.sqlite")) as db:
                assert db.execute("SELECT COUNT(*) FROM entries").fetchone() == (0,)
    else:
        assert builds == [(role, arm) for role in ("base", "candidate") for arm in ("preembed", "preembed-aa")]
        assert receipt["aprime_dispatches"] == {"base": 1, "candidate": 0}
        assert receipt["preembed"] == [{"role": role, "arm": arm, "exit_code": 0, "timed_out": False}
                                       for role in ("base", "candidate") for arm in ("preembed", "preembed-aa")]
        assert receipt["role_threads"] == {role: {"effective_intra_op_threads": 2} for role in ("base", "candidate")}
        assert not {"build_workers", "merged_entries", "duplicate_keys", "build_threads", "partition_proof"} & receipt.keys()


class SaltedFake(BatchFake):
    """A process whose arithmetic differs from the builders' (for example a different ORT state)."""

    def embed_documents(self, texts):
        return [[v + 1e-3 for v in vector] for vector in super().embed_documents(texts)]


@pytest.mark.parametrize("fault,reason", [
    ("salted", "the verify re-embed differs from the merged cache"),
    ("aprime", "the A-prime pre-embed sent units the merged cache lacks"),
    ("extra_call", "the parts' dispatch logs differ from the plan log"),
    ("stray_row", "merged entries differ from the plan's unique units"),
    ("verify_exit", "the verify worker failed"),
    ("merge_identity", "ValueError: D1 cache part model/options mismatch"),
    ("verify_drop", "the verify log does not cover exactly the requested calls"),
    ("empty_plan", "the plan logged no calls"),
    ("aprime_no_lookups", "the A-prime pre-embed looked up no units"),
    ("aprime_zero_units", "the A-prime pre-embed looked up no units"),
    ("aprime_uncovered", "the A-prime pre-embed looked up units the plan does not cover"),
    ("aprime_repeat", "the A-prime pre-embed looked up units the plan does not cover"),
    ("aprime_short_hits", "the A-prime pre-embed looked up units the plan does not cover"),
    ("part_launch", "preembed-part-1 failed to launch: OSError: no such interpreter"),
    ("plan_launch", "preembed-plan failed to launch: OSError: no such interpreter"),
    ("verify_launch", "OSError: no such interpreter"),
])
def test_partition_proof_failure_refuses_seal_with_reason(tmp_path, monkeypatch, fault, reason):
    cli = driver()
    monkeypatch.setattr(cli, "pin", lambda _: "a" * 40)
    monkeypatch.setenv("LCM_LONGMEMEVAL_FASTEMBED_CACHE", str(tmp_path / "no-models"))
    reads = []

    def fake_run(command, *, env, **kwargs):
        role, name = env["LCM_D1_ROLE"], Path(env["TMPDIR"]).name
        if env["LCM_D1_CACHE_MODE"] == "read":
            reads.append(role)
            out = Path(command[command.index("--output") + 1])
            out.mkdir(parents=True)
            (out / "per_question_checkpoint.jsonl").write_text('{"question_id":"q0"}\n')
            (out / "embedding-metrics.jsonl").write_text('{"wall_ms":1,"hits":1,"misses":0,"corruptions":0}\n')
            return {"exit_code": 0, "timed_out": False}
        hit = role == "candidate"
        if hit and name == {"part_launch": "preembed-part-1", "plan_launch": "preembed-plan", "verify_launch": "preembed-verify"}.get(fault):
            raise OSError("no such interpreter")
        Path(env["LCM_D1_THREAD_REPORT"]).write_text(json.dumps({"effective_intra_op_threads": 2}))
        units = UNITS + ["unplanned a", "unplanned b"] if hit and fault == "extra_call" and name == "preembed-part-1" else UNITS
        if hit and (fault == "empty_plan" and name != "preembed-aa" or fault == "aprime_zero_units" and name == "preembed-aa"):
            units = []
            Path(env.get("LCM_D1_LOOKUP_LOG") or env["LCM_D1_DISPATCH_LOG"]).touch()
        if hit and fault == "aprime_uncovered" and name == "preembed-aa":
            units = UNITS + ["a unit the build never saw"]
        if hit and fault == "aprime_repeat" and name == "preembed-aa":
            units = UNITS + UNITS[:10]  # every lookup hits, but A-prime looks up more units than the plan built
        provider = SaltedFake() if hit and fault == "salted" and name == "preembed-verify" else BatchFake()
        if hit and fault == "merge_identity" and name == "preembed-part-1":
            env = dict(env, LCM_D1_ROLE="other")
        if hit and fault == "verify_drop" and name == "preembed-verify":
            env = dict(env, LCM_D1_VERIFY_CALLS=json.dumps(json.loads(env["LCM_D1_VERIFY_CALLS"])[:-1]))
        if not (hit and fault == "aprime_no_lookups" and name == "preembed-aa"):
            fake_build_child(env, units, provider)
        if hit and fault == "aprime_short_hits" and name == "preembed-aa":
            log = Path(env["LCM_D1_LOOKUP_LOG"])
            rows = [json.loads(line) for line in log.read_text().splitlines()]
            rows[0]["hits"] -= 1  # a miss that sent nothing: only the hits check can catch it
            log.write_text("".join(json.dumps(row) + "\n" for row in rows))
        if hit and fault == "stray_row" and name == "preembed-part-0":
            with closing(sqlite3.connect(env[lme.EMBED_CACHE_ENV])) as db, db:
                db.execute("INSERT INTO entries VALUES ('stray', 64, x'00', 'x')")
        if hit and fault == "aprime" and name == "preembed-aa":
            Path(env["LCM_D1_DISPATCH_LOG"]).write_text('{"call":0,"sent":1,"keys_sha256":"x"}\n')
        return {"exit_code": int(hit and fault == "verify_exit" and name == "preembed-verify"), "timed_out": False}

    monkeypatch.setattr(cli, "run_child", fake_run)
    assert cli.main([*driver_args(tmp_path), "--build-workers", "2"]) == 1
    receipt = json.loads((tmp_path / "out/d1-receipt.json").read_text())
    proofs = receipt["partition_proof"]
    assert proofs["base"]["sealed"] is True and proofs["base"]["failure"] is None
    assert proofs["candidate"]["sealed"] is False and proofs["candidate"]["failure"] == reason
    assert set(receipt["cache_manifests"]) == {"base"} and set(reads) == {"base"}
    assert not (tmp_path / "out/candidate/embeddings.manifest.json").exists()
    if fault == "salted":
        assert proofs["candidate"]["verify_mismatches"] == 30
    if fault == "extra_call":
        assert proofs["candidate"]["dispatch_compare"]["only_parts"] == 1
    if fault == "stray_row":
        assert (proofs["candidate"]["merged_entries"], proofs["candidate"]["plan_units"]) == (31, 30)
    if fault == "aprime":
        assert (proofs["candidate"]["aprime_units"], proofs["candidate"]["aprime_dispatches"]) == (30, 1)
    if fault == "aprime_uncovered":
        assert proofs["candidate"]["aprime_units"] == 31
    if fault == "aprime_repeat":
        assert proofs["candidate"]["aprime_units"] == 40
    if fault == "aprime_short_hits":
        assert proofs["candidate"]["aprime_units"] == 30
    if fault in {"part_launch", "plan_launch"}:
        assert any(row["role"] == "candidate" and row["exit_code"] == 1 for row in receipt["preembed"])


def test_embedding_path_fingerprint_binds_product_modules_runtime_model_and_threads(tmp_path):
    cli = driver()
    product = tmp_path / "product"
    product.mkdir()
    for name in [*cli.EMBEDDING_PATH_MODULES, "unrelated.py"]:
        (product / name).write_text(name)
    models = tmp_path / "models"
    snapshot = models / "models--qdrant--bge-small-en-v1.5-onnx-q" / "snapshots" / "rev"
    snapshot.mkdir(parents=True)
    (snapshot / "model_optimized.onnx").write_bytes(b"onnx")
    (models / "models--other-model").mkdir()
    (models / "models--other-model" / "weights").write_bytes(b"other")
    env = {"LCM_LONGMEMEVAL_FASTEMBED_CACHE": str(models)}
    model_files = cli.model_files_sha256(env)
    first = cli.embedding_path_fingerprint(product, [{"effective_intra_op_threads": 1}] * 4, model_files)
    assert first["modules"] == {name: hashlib.sha256(name.encode()).hexdigest() for name in cli.EMBEDDING_PATH_MODULES}
    assert set(first["runtime"]) == {"fastembed", "onnxruntime", "tokenizers", "model_files_sha256"}
    assert first["runtime"]["model_files_sha256"] == model_files is not None
    assert first["effective_ort_threads"] == [1]
    assert cli.embedding_path_fingerprint(product, [{"effective_intra_op_threads": 1}], model_files) == first
    (product / "unrelated.py").write_text("changed")
    (models / "models--other-model" / "weights").write_bytes(b"changed")
    assert cli.model_files_sha256(env) == model_files
    assert cli.embedding_path_fingerprint(product, [{"effective_intra_op_threads": 1}], model_files)["sha256"] == first["sha256"]
    assert cli.embedding_path_fingerprint(product, [{"effective_intra_op_threads": 2}], model_files)["sha256"] != first["sha256"]
    (snapshot / "model_optimized.onnx").write_bytes(b"different")
    assert cli.model_files_sha256(env) != model_files
    (product / "config.py").write_text("changed")
    assert cli.embedding_path_fingerprint(product, [{"effective_intra_op_threads": 1}], model_files)["sha256"] != first["sha256"]
    assert cli.model_files_sha256({"LCM_LONGMEMEVAL_FASTEMBED_CACHE": str(tmp_path / "none")}) is None


def test_verify_sample_takes_part_boundaries_then_seeded_calls():
    cli = driver()
    calls = list(range(571))
    sample = cli.verify_sample(calls, 4)
    assert len(sample) == 16 and sample == cli.verify_sample(list(reversed(calls)), 4)
    assert {0, 1, 2, 3, 567, 568, 569, 570} <= set(sample)
    assert cli.verify_sample([0, 1, 2], 4) == [0, 1, 2]


@pytest.mark.parametrize("reported", [1, 8, 9])
def test_serial_build_threads_override_and_budget(tmp_path, monkeypatch, reported):
    cli = driver()
    monkeypatch.setattr(cli, "pin", lambda _: "a" * 40)
    monkeypatch.setattr("benchmarking.d1_cache.seal", lambda _: "fake-manifest")
    builds = []

    def fake_run(command, *, env, **kwargs):
        if env["LCM_D1_CACHE_MODE"] == "build":
            arm = Path(env["TMPDIR"]).name
            builds.append((env["LCM_D1_ROLE"], arm))
            expected = 1 if arm == "preembed" else 2
            assert env["LCM_D1_ORT_THREADS"] == env["OMP_NUM_THREADS"] == str(expected)
            Path(env["LCM_D1_THREAD_REPORT"]).write_text(json.dumps({"effective_intra_op_threads": reported if arm == "preembed" else 2}))
        else:
            out = Path(command[command.index("--output") + 1])
            out.mkdir(parents=True)
            (out / "per_question_checkpoint.jsonl").write_text('{"question_id":"q0"}\n')
            (out / "embedding-metrics.jsonl").write_text('{"wall_ms":1,"hits":1,"misses":0,"corruptions":0}\n')
        return {"exit_code": 0, "timed_out": False}

    monkeypatch.setattr(cli, "run_child", fake_run)
    assert cli.main([*driver_args(tmp_path), "--build-workers", "1", "--build-threads", "1"]) == int(reported > 8)
    receipt = json.loads((tmp_path / "out/d1-receipt.json").read_text())
    assert builds == [(role, arm) for role in ("base", "candidate") for arm in ("preembed", "preembed-aa")]
    assert receipt["build_threads_requested"] == 1
    assert not {"build_workers", "build_threads", "merged_entries", "duplicate_keys"} & receipt.keys()
    assert receipt["build_thread_budget_ok"] is (reported <= 8)
    assert receipt["shard_thread_budget_ok"] is True
    assert len(receipt["arms"]) == (16 if reported <= 8 else 0)


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("failure", ["exit", "timeout", "missing", "interrupt"])
def test_failed_aprime_partial_log_is_unknown(tmp_path, monkeypatch, workers, failure):
    cli = driver()
    monkeypatch.setattr(cli, "pin", lambda _: "a" * 40)
    monkeypatch.setattr("benchmarking.d1_cache.seal", lambda _: "fake-manifest")

    def fake_run(command, *, env, interrupt, **kwargs):
        Path(env["LCM_D1_THREAD_REPORT"]).write_text(json.dumps({"effective_intra_op_threads": 2}))
        aa = Path(env["TMPDIR"]).name == "preembed-aa"
        if aa:
            Path(env["LCM_D1_DISPATCH_LOG"]).write_text('{"call":0}\n')
        else:  # The partition proof passes, so A-prime is reached.
            fake_build_child(env, UNITS)
        if aa and failure == "interrupt":
            interrupt[0] = signal.SIGINT
        return {"exit_code": 7 if failure == "missing" or aa and failure == "exit" else 124 if aa and failure == "timeout" else 0,
                "timed_out": aa and failure == "timeout"}

    monkeypatch.setattr(cli, "run_child", fake_run)
    assert cli.main([*driver_args(tmp_path), "--build-workers", str(workers)]) != 0
    receipt = json.loads((tmp_path / "out/d1-receipt.json").read_text())
    assert receipt["aprime_dispatches"] == {"base": None, "candidate": None}
    if failure != "missing":
        assert (tmp_path / "out/base-preembed-aa-dispatch.jsonl").read_text() == '{"call":0}\n'


@pytest.mark.parametrize("extra,message", [(["--build-workers", "3", "--thread-budget", "5"], "2 * build-workers * build-threads <= thread-budget"), (["--build-threads", "0"], "build-threads >= 1"), (["--build-threads", "9"], "build-threads <= thread-budget")])
def test_build_workers_above_thread_budget_is_parser_error(tmp_path, monkeypatch, capsys, extra, message):
    cli = driver()
    monkeypatch.setattr(cli, "pin", lambda _: pytest.fail("pin called before budget validation"))
    with pytest.raises(SystemExit, match="2"):
        cli.main([*driver_args(tmp_path), *extra])
    assert message in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("phase", ["build", "read"])
@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_driver_interrupt_cleans_groups_and_writes_partial_receipt(tmp_path, phase, signum, workers):
    argv = driver_args(tmp_path) + ["--build-workers", str(workers)]
    # A descendant ignores the forwarded signal, exercising bounded escalation
    # even when the worker leader exits immediately.
    grand = "import os,signal,time; signal.signal(signal.SIGINT,signal.SIG_IGN); signal.signal(signal.SIGTERM,signal.SIG_IGN); print(os.getpid(),flush=True); time.sleep(60)"
    sleeper = ("import json,os,subprocess,sys,time; from pathlib import Path; "
               f"p=subprocess.Popen([sys.executable,'-c',{grand!r}],stdout=subprocess.PIPE,text=True); "
               "g=int(p.stdout.readline()); Path(sys.argv[1]).write_text(json.dumps([os.getpid(),g])); time.sleep(60)")
    runner = f'''
import importlib.util,json,sys
from pathlib import Path
spec=importlib.util.spec_from_file_location("driver", {str(Path(__file__).resolve().parents[1] / 'scripts/lcm_d1_local.py')!r})
cli=importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)
cli.pin=lambda _: "a"*40
import benchmarking.d1_cache
from benchmarking.d1_cache import D1Cache
from benchmarking.longmemeval import StubEmbedder
benchmarking.d1_cache.seal=lambda _: "fake-manifest"
run=cli.run_child
def fake(command, **kw):
    env=kw["env"]
    if env["LCM_D1_CACHE_MODE"] == "build" and {phase!r} == "read":
        Path(env["LCM_D1_THREAD_REPORT"]).write_text(json.dumps({{"effective_intra_op_threads":2}}))
        D1Cache(StubEmbedder(), env["LCM_LONGMEMEVAL_EMBED_CACHE"], options={{}}, readonly=False, env=env).embed_documents(["unit"])
        return {{"exit_code":0,"timed_out":False}}
    ready=Path(env["TMPDIR"]).with_suffix(".ready")
    kw.pop("cwd")
    return run([sys.executable,"-c",{sleeper!r},str(ready)], **kw)
cli.run_child=fake
raise SystemExit(cli.main({argv!r}))
'''
    process = subprocess.Popen([sys.executable, "-c", runner], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    expected = (2 * workers + 2 if workers > 1 else 1) if phase == "build" else 3  # Parts plus one plan worker per role.
    try:
        wait_until(lambda: len(list((tmp_path / "scratch").glob("*/*.ready"))) == expected)
        ready = list((tmp_path / "scratch").glob("*/*.ready"))
        wait_until(lambda: all(p.stat().st_size for p in ready))
        groups = [json.loads(p.read_text()) for p in ready]
        process.send_signal(signum)
        assert process.wait(timeout=10) == 128 + signum
        receipt = json.loads((tmp_path / "out/d1-receipt.json").read_text())
        assert receipt["interrupted"] is True
        rows = receipt["preembed"] if phase == "build" else receipt["arms"]
        assert any(row["exit_code"] == 128 + signum for row in rows)
        if phase == "build":
            assert receipt["cache_manifests"] == {} and not list((tmp_path / "out").glob("*/embeddings.sqlite"))
        for leader, grandchild in groups:
            wait_until(lambda: pid_gone(leader) and pid_gone(grandchild))
            with pytest.raises(ProcessLookupError):
                os.killpg(leader, 0)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        for ready in (tmp_path / "scratch").glob("*/*.ready"):
            if ready.stat().st_size:
                try:
                    os.killpg(json.loads(ready.read_text())[0], signal.SIGKILL)
                except ProcessLookupError:
                    pass


def test_interrupt_after_leader_exit_cleans_grandchild_and_receipt(tmp_path, monkeypatch):
    cli = driver()
    argv = driver_args(tmp_path)
    monkeypatch.setattr(cli, "pin", lambda _: "a" * 40)
    grand_pid = tmp_path / "grand.pid"
    grand = ("import os,signal,time; from pathlib import Path; "
             "signal.signal(signal.SIGINT,signal.SIG_IGN); signal.signal(signal.SIGTERM,signal.SIG_IGN); "
             f"Path({str(grand_pid)!r}).write_text(str(os.getpid())); print('ready',flush=True); time.sleep(60)")
    worker = ("import subprocess,sys; "
              f"p=subprocess.Popen([sys.executable,'-c',{grand!r}],stdout=subprocess.PIPE,text=True); "
              "assert p.stdout.readline().strip() == 'ready'")
    original_wait = subprocess.Popen.wait
    original_run = cli.run_child
    interrupt = None
    leaders = []

    def wait_then_interrupt(child, *args, **kwargs):
        result = original_wait(child, *args, **kwargs)
        if not leaders:
            assert result == 0 and pid_gone(child.pid)
            assert grand_pid.exists() and not pid_gone(int(grand_pid.read_text()))
            leaders.append(child.pid)
            interrupt[0] = signal.SIGINT
        return result

    def fake_run(command, **kwargs):
        nonlocal interrupt
        interrupt = kwargs["interrupt"]
        Path(kwargs["env"]["LCM_D1_THREAD_REPORT"]).write_text(json.dumps({"effective_intra_op_threads": 2}))
        kwargs.pop("cwd")
        return original_run([sys.executable, "-c", worker], **kwargs)

    monkeypatch.setattr(subprocess.Popen, "wait", wait_then_interrupt)
    monkeypatch.setattr(cli, "run_child", fake_run)
    try:
        result = cli.main(argv)
        wait_until(lambda: pid_gone(int(grand_pid.read_text())), seconds=3)
        assert result == 130
        receipt = json.loads((tmp_path / "out/d1-receipt.json").read_text())
        assert receipt["interrupted"] is True
        assert receipt["preembed"] == [{"role": "base", "arm": "preembed", "exit_code": 130, "timed_out": False}]
    finally:
        for leader in leaders:
            cli.signal_group(leader, signal.SIGKILL)
        if grand_pid.exists():
            wait_until(lambda: pid_gone(int(grand_pid.read_text())))


@pytest.mark.parametrize("exists,insensitive", [(False, False), (True, False), (True, True)])
def test_distinct_normalized_sidecar_paths_are_accepted(tmp_path, monkeypatch, exists, insensitive):
    monkeypatch.setenv("LCM_D1_CACHE_MODE", "read")
    output = tmp_path / "caf\u00e9"
    output.mkdir()
    sidecar = output / "embedding-metrics.jsonl"
    dump = tmp_path / "cafe\u0301" / sidecar.name
    if exists:
        sidecar.write_text("preserve\n")
        # APFS cannot host distinct NFC/NFD entries: simulate their distinct
        # filesystem identities, including an authoritative False on samefile.
        path_exists = Path.exists
        monkeypatch.setattr(Path, "exists", lambda path: True if path == dump else path_exists(path))
        monkeypatch.setattr(lme.os.path, "samefile", lambda a, b: False)
    monkeypatch.setattr(lme, "_d1_normalization_insensitive", lambda parent: insensitive, raising=False)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    lme._validate_d1_sidecar_alias(output / "per_question_checkpoint.jsonl", dump)
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before


def test_nfc_paths_never_probe_normalization(tmp_path, monkeypatch):
    monkeypatch.setenv("LCM_D1_CACHE_MODE", "read")
    output = tmp_path / "output"
    output.mkdir()
    def no_probe(parent):
        raise AssertionError("probe must not run when both names are NFC")
    monkeypatch.setattr(lme, "_d1_normalization_insensitive", no_probe)
    lme._validate_d1_sidecar_alias(output / "per_question_checkpoint.jsonl", tmp_path / "other" / "dump.jsonl")
    with pytest.raises(ValueError, match="must not alias"):
        lme._validate_d1_sidecar_alias(output / "per_question_checkpoint.jsonl", output / "embedding-metrics.jsonl")


def test_unprobeable_normalization_refuses_equivalent_spelling(tmp_path, monkeypatch):
    monkeypatch.setenv("LCM_D1_CACHE_MODE", "read")
    output = tmp_path / "caf\u00e9"
    output.mkdir()
    def broken_probe(parent):
        raise PermissionError("grandparent not writable")
    monkeypatch.setattr(lme, "_d1_normalization_insensitive", broken_probe)
    with pytest.raises(ValueError, match="must not alias"):
        lme._validate_d1_sidecar_alias(output / "per_question_checkpoint.jsonl",
                                       tmp_path / "cafe\u0301" / "embedding-metrics.jsonl")


@pytest.mark.parametrize("alias", ["exact", "symlink", "dotdot", "case", "hardlink", "nfd"])
@pytest.mark.parametrize("exists", [False, True])
def test_cli_refuses_metrics_sidecar_alias_before_open(tmp_path, monkeypatch, alias, exists):
    spec = importlib.util.spec_from_file_location("lme_cli", Path(__file__).resolve().parents[1] / "scripts/lcm_longmemeval.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    output = tmp_path / ("caf\u00e9" if alias == "nfd" else "output")
    output.mkdir()
    sidecar = output / "embedding-metrics.jsonl"
    if exists:
        sidecar.write_text("preserve\n")
    dump = sidecar
    if alias == "symlink":
        dump = tmp_path / "alias.jsonl"
        dump.symlink_to(sidecar)
    elif alias == "dotdot":
        (output / "nested").mkdir()
        dump = output / "nested/../embedding-metrics.jsonl"
    elif alias == "case":
        if not output.with_name("OUTPUT").exists():
            pytest.skip("case-sensitive volume")
        dump = output / "EMBEDDING-METRICS.JSONL"
    elif alias == "hardlink":
        if not exists:
            pytest.skip("hardlink requires existing target")
        dump = tmp_path / "hardlink.jsonl"
        os.link(sidecar, dump)
    elif alias == "nfd":
        if not (tmp_path / "cafe\u0301").exists():
            pytest.skip("normalization-sensitive volume")
        dump = tmp_path / "cafe\u0301" / "embedding-metrics.jsonl"
    dataset = tmp_path / lme.DATASET_COORDS["s"]["file"]
    dataset.write_text("[]")
    monkeypatch.setattr(cli, "load_questions_with_sha256", lambda *a, **k: (questions()[:1], "a" * 64))
    monkeypatch.setenv("LCM_D1_CACHE_MODE", "read")
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    with pytest.raises(SystemExit, match="must not alias embedding-metrics.jsonl"):
        cli.main(["run", "--dataset", str(dataset), "--output", str(output),
                  "--allow-external-output", "--dump-candidates", str(dump)])
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("crash", ["midwrite", "before_checkpoint"])
def test_read_mode_resume_reconciles_metrics(tmp_path, monkeypatch, crash):
    monkeypatch.setenv("LCM_D1_PRODUCT_SHA", "a" * 40)
    monkeypatch.setenv("LCM_D1_ROLE", "base")
    monkeypatch.setenv(lme.EMBED_CACHE_ENV, str(tmp_path / "cache.sqlite"))
    monkeypatch.setenv("LCM_D1_CACHE_MODE", "build")
    builder = lme.resolve_harness_provider("stub", "")
    lme.prewarm_embedding_cache(questions()[:2], builder)
    seal(builder.cache_path)
    monkeypatch.setenv("LCM_D1_CACHE_MODE", "read")
    checkpoint = tmp_path / "run/per_question_checkpoint.jsonl"
    sidecar = checkpoint.with_name("embedding-metrics.jsonl")
    write = lme._write_checkpoint_record
    def crash_write(file, record):
        if record.get("question_id") == "q1":
            if crash == "midwrite" and Path(file.name) == sidecar:
                file.write('{"question_id": "q1", "wall_ms":')
                file.flush()
                raise RuntimeError("injected midwrite crash")
            if crash == "before_checkpoint" and Path(file.name) == checkpoint:
                raise RuntimeError("injected before_checkpoint crash")
        write(file, record)
    monkeypatch.setattr(lme, "_write_checkpoint_record", crash_write)
    args = dict(provider_name="stub", model="", tmp_dir=tmp_path / "db", checkpoint_path=checkpoint, reuse_db_template=False)
    with pytest.raises(RuntimeError, match="injected"):
        lme.run_harness(questions()[:2], **args)
    if crash == "midwrite":
        assert sidecar.read_text().endswith('"wall_ms":')
    else:
        assert len(sidecar.read_text().splitlines()) == 2
    monkeypatch.setattr(lme, "_write_checkpoint_record", write)
    lme.run_harness(questions()[:2], resume=True, **args)
    rows = list(map(json.loads, sidecar.read_text().splitlines()))
    checkpoint_ids = [r["question_id"] for r in map(json.loads, checkpoint.read_text().splitlines()) if "question_id" in r]
    assert [row["question_id"] for row in rows] == checkpoint_ids == ["q0", "q1"]
    # Completed resumes reconcile too, without constructing a provider.
    with sidecar.open("a") as file:
        file.write('{"question_id":')
    lme.run_harness(questions()[:2], resume=True, **args)
    assert list(map(json.loads, sidecar.read_text().splitlines())) == rows


def test_reconcile_keeps_original_bytes_and_file_mode(tmp_path):
    sidecar = tmp_path / "embedding-metrics.jsonl"
    sidecar.write_bytes(b'{"question_id":"q0","wall_ms":4}\n{"question_id": "q1", "wall_ms": 6}\n'
                        b'{"question_id":"qx","wall_ms":5}\n{"question_id":"q0","wall_ms":7}\n{"question_id":')
    sidecar.chmod(0o640)
    lme._reconcile_d1_metrics(sidecar, {"q0", "q1"})
    # The newest row per checkpointed question survives byte for byte; un-checkpointed and torn rows go.
    assert sidecar.read_bytes() == b'{"question_id":"q0","wall_ms":7}\n{"question_id": "q1", "wall_ms": 6}\n'
    assert sidecar.stat().st_mode & 0o777 == 0o640


def sealed_fixture(root, role="base"):
    path = root / "embeddings.sqlite"
    root.mkdir(parents=True)
    cache = D1Cache(BatchFake(), path, options={**OPTIONS, "role": role, "product_sha": "a" * 40}, readonly=False, env={})
    lme.prewarm_embedding_cache(questions(), cache, progress_every=10)
    seal(path)
    return path


def sealed_driver(monkeypatch, root, *, fault=None, barrier=None):
    """Exercise real prewarm, cache proofs and ranking with isolated stub workers."""
    cli, launches = driver(), []
    monkeypatch.setattr(cli, "pin", lambda _: "a" * 40)
    monkeypatch.setenv("LCM_LONGMEMEVAL_FASTEMBED_CACHE", str(root / "no-models"))

    def run(command, *, env, **kwargs):
        role, name = env["LCM_D1_ROLE"], Path(env["TMPDIR"]).name
        launches.append((role, name))
        if barrier and role == "candidate" and ("-part-" in name or name == "preembed-plan"):
            barrier.wait(timeout=10)
        cache = D1Cache(BatchFake(), env[lme.EMBED_CACHE_ENV],
                        options={**OPTIONS, "role": role, "product_sha": env["LCM_D1_PRODUCT_SHA"]},
                        readonly=env["LCM_D1_CACHE_MODE"] == "read", env=env)
        if "prewarm-cache" in command:
            corpus = questions()
            if role == "base" and name == "preembed-plan" and fault == "plan":
                # Prepared input changes between the full lookup and the plan child.
                extra = lme.parse_question({**corpus[0].__dict__, "question_id": "extra", "question": "An extra question?",
                                            "haystack_sessions": [[{"role": "user", "content": "An extra prepared document"}]]})
                corpus = [*corpus, extra]
            try:
                lme.prewarm_embedding_cache(corpus, cache, progress_every=10)
            except sqlite3.OperationalError:
                # A missing unit attempts a forbidden write on the copied read-only DB.
                return {"exit_code": 1, "timed_out": False}
            Path(env["LCM_D1_THREAD_REPORT"]).write_text(json.dumps({"effective_intra_op_threads": int(env["LCM_D1_ORT_THREADS"])}))
        else:
            out = Path(command[command.index("--output") + 1])
            out.mkdir(parents=True)
            scored = lme.evaluate_question(questions()[0], cache, provider_name="stub", tmp_dir=Path(env["TMPDIR"]) / "db",
                                           include_rankings=True, embeddings_enabled=True)
            (out / "candidates.jsonl").write_text(json.dumps({"provider": "stub"}) + "\n" + json.dumps({
                "question_id": "q0", "arms": scored["_candidate_rankings"]}, sort_keys=True) + "\n")
            (out / "per_question_checkpoint.jsonl").write_text('{"question_id":"q0"}\n')
            (out / "embedding-metrics.jsonl").write_text(json.dumps({
                "wall_ms": cache.wall_ms, "hits": cache.hits, "misses": cache.misses, "corruptions": cache.corruptions}) + "\n")
        return {"exit_code": 0, "timed_out": False}

    monkeypatch.setattr(cli, "run_child", run)
    return cli, launches


@pytest.mark.parametrize("workers", [1, 2])
def test_sealed_loaded_equals_built_and_writes_nothing(tmp_path, monkeypatch, workers):
    first, second = tmp_path / "first", tmp_path / "second"
    cli, _ = sealed_driver(monkeypatch, tmp_path)
    assert cli.main([*driver_args(first), "--build-workers", str(workers)]) == 0
    original = json.loads((first / "out/d1-receipt.json").read_text())
    source = first / "out/base"
    before = {p.name: p.read_bytes() for p in source.glob("embeddings.*")}
    cli, launches = sealed_driver(monkeypatch, tmp_path)
    assert cli.main([*driver_args(second), "--build-workers", str(workers), "--sealed-cache", f"base={source}",
                     "--sealed-receipt", f"base={first / 'out/d1-receipt.json'}"]) == 0
    receipt = json.loads((second / "out/d1-receipt.json").read_text())
    assert receipt["cache_manifests"] == original["cache_manifests"]
    compare = importlib.import_module("bench.tools.d1-shard-check.compare_d1_caches")
    for arm in first.glob("out/*/*/candidates.jsonl"):
        assert compare.candidates(arm, second / arm.relative_to(first))[1]
    assert len(list(second.glob("out/*/*/candidates.jsonl"))) == 16
    assert not list(second.glob("out/base-preembed-part-*-dispatch.jsonl"))
    assert ("base", "preembed") not in launches
    assert all(not name.startswith("preembed-part-") for role, name in launches if role == "base")
    proof = receipt["sealed_roles"]["base"]["load_proof"]
    assert proof["file_unchanged"] is True and proof["failure"] is None
    assert proof["lookup_units"] == proof["lookup_hits"] > 0
    assert proof["dispatches"] == proof["verify_mismatches"] == 0
    assert proof["plan_units"] == receipt["sealed_roles"]["base"]["entries"]
    assert proof["verify_calls"] and proof["fingerprint"]["equal"] is True
    for name, data in before.items():
        copied = second / "out/base" / name
        assert copied.read_bytes() == data == (source / name).read_bytes()
        assert copied.stat().st_mode & 0o222 == 0
    assert receipt["sealed_roles"]["base"]["sha256"] == hashlib.sha256(before["embeddings.sqlite"]).hexdigest()


@pytest.mark.parametrize("fault,reason", [
    ("role", "sealed role is not a --product role"), ("duplicate", "one sealed cache per role"),
    ("syntax", "sealed binding must be ROLE=PATH"),
    ("database_missing", "sealed cache files missing"), ("manifest_missing", "sealed cache files missing"),
    ("journal", "sealed cache has an uncommitted SQLite sidecar"),
    ("wal", "sealed cache has an uncommitted SQLite sidecar"), ("shm", "sealed cache has an uncommitted SQLite sidecar"),
    ("tables", "sealed cache lacks binding/entries tables"),
    ("no_binding", "sealed cache must hold exactly one binding row"),
    ("two_bindings", "sealed cache must hold exactly one binding row"),
    ("unreadable", "sealed cache is not a readable SQLite cache"), ("quick_check", "sealed cache failed quick_check"),
    ("manifest_identity", "sealed manifest identity differs from binding"),
    ("product_sha", "sealed identity product_sha differs from pin"), ("identity_role", "sealed identity role differs from role"),
    ("entries", "sealed manifest entry count differs from database"),
    ("receipt", "sealed receipt manifest hash differs"),
    ("receipt_role", "sealed receipt requires a sealed cache role"),
    ("receipt_duplicate", "one sealed receipt per role"),
])
def test_sealed_admission_refusals_write_nothing(tmp_path, monkeypatch, capsys, fault, reason):
    cli = driver()
    monkeypatch.setattr(cli, "pin", lambda _: "a" * 40)
    monkeypatch.setattr(cli, "run_child", lambda *a, **k: pytest.fail("worker started before admission"))
    cache = sealed_fixture(tmp_path / "source")
    manifest = cache.with_suffix(".manifest.json")
    argv = [*driver_args(tmp_path), *(sealed_receipt_args(cache) if not fault.startswith("receipt") else []), "--sealed-cache", f"base={cache.parent}"]
    cache.chmod(0o644)
    manifest.chmod(0o644)
    if fault in {"role", "syntax", "database_missing", "manifest_missing"}:
        if fault == "role":
            argv[-1] = f"other={cache.parent}"
        elif fault == "syntax":
            argv[-1] = "base"
        else:
            (cache if fault == "database_missing" else manifest).rename(tmp_path / "withheld")
    elif fault == "duplicate":
        argv += ["--sealed-cache", argv[-1]]
    elif fault in {"journal", "wal", "shm"}:
        Path(f"{cache}-{fault}").touch()
    elif fault == "unreadable":
        cache.write_bytes(b"not a database")
    elif fault == "quick_check":
        connect = sqlite3.connect

        class BadCheck:
            def __init__(self, *a, **kw):
                self.db = connect(*a, **kw)
            def execute(self, sql):
                return SimpleNamespace(fetchall=lambda: [("injected integrity failure",)]) if sql == "PRAGMA quick_check" else self.db.execute(sql)
            def close(self):
                self.db.close()

        monkeypatch.setattr(sqlite3, "connect", BadCheck)
    elif fault in {"tables", "no_binding", "two_bindings", "product_sha", "identity_role"}:
        with closing(sqlite3.connect(cache)) as db, db:
            if fault == "tables":
                db.execute("DROP TABLE binding")
            elif fault == "no_binding":
                db.execute("DELETE FROM binding")
            elif fault == "two_bindings":
                db.execute("INSERT INTO binding SELECT identity FROM binding")
            else:
                identity = json.loads(db.execute("SELECT identity FROM binding").fetchone()[0])
                identity[2]["product_sha" if fault == "product_sha" else "role"] = "wrong"
                db.execute("UPDATE binding SET identity=?", (json.dumps(identity),))
        if fault in {"product_sha", "identity_role"}:
            seal(cache)
    elif fault in {"manifest_identity", "entries"}:
        data = json.loads(manifest.read_text())
        data["identity" if fault == "manifest_identity" else "entries"] = "wrong" if fault == "manifest_identity" else []
        manifest.write_text(json.dumps(data))
    else:
        receipt = tmp_path / "source-receipt.json"
        receipt.write_text(json.dumps({"cache_manifests": {"base": "wrong"}}))
        argv += ["--sealed-receipt", f"{'candidate' if fault == 'receipt_role' else 'base'}={receipt}"]
        if fault == "receipt_duplicate":
            argv += ["--sealed-receipt", argv[-1]]
    before = {p: p.read_bytes() for p in (tmp_path / "source").iterdir() if p.is_file()}
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == 2 and reason in capsys.readouterr().err
    assert not (tmp_path / "out").exists() and not (tmp_path / "scratch").exists()
    assert before == {p: p.read_bytes() for p in before}


@pytest.mark.parametrize("fault,reason", [
    ("missing", "sealed full-corpus lookup dispatched units"),
    ("payload", "sealed verify re-embed mismatch"),
    ("plan", "sealed plan units differ from manifest entry count"),
    ("fingerprint", "sealed embedding path fingerprint differs"),
])
def test_sealed_proof_failures_stop_other_build_and_scoring(tmp_path, monkeypatch, fault, reason):
    cache = sealed_fixture(tmp_path / "source")
    if fault in {"missing", "payload"}:
        cache.chmod(0o644)
        cache.with_suffix(".manifest.json").chmod(0o644)
        with closing(sqlite3.connect(cache)) as db, db:
            key = db.execute("SELECT key FROM entries LIMIT 1").fetchone()[0]
            if fault == "missing":
                db.execute("DELETE FROM entries WHERE key=?", (key,))
            else:
                payload = bytes(64 * 8)
                db.execute("UPDATE entries SET payload=?, checksum=? WHERE key=?",
                           (payload, hashlib.sha256(key.encode() + payload).hexdigest(), key))
        seal(cache)
    cli, launches = sealed_driver(monkeypatch, tmp_path, fault=fault)
    if fault == "payload":
        monkeypatch.setattr(cli, "verify_sample", lambda calls, workers: sorted(set(calls)))
    argv = [*driver_args(tmp_path), "--build-workers", "2", "--sealed-cache", f"base={cache.parent}", *(sealed_receipt_args(cache) if fault != "fingerprint" else [])]
    if fault == "fingerprint":
        receipt = tmp_path / "source-receipt.json"
        receipt.write_text(json.dumps({"cache_manifests": {"base": cli.file_sha256(cache.with_suffix('.manifest.json'))},
                                       "embedding_path": {"base": {"sha256": "wrong"}}}))
        argv += ["--sealed-receipt", f"base={receipt}"]
    assert cli.main(argv) == 1
    receipt = json.loads((tmp_path / "out/d1-receipt.json").read_text())
    assert receipt["sealed_roles"]["base"]["load_proof"]["failure"] == reason
    assert receipt["arms"] == [] and all(role == "base" for role, _ in launches)
    assert not list((tmp_path / "out").glob("candidate-preembed-part-*"))


@pytest.mark.parametrize("loaded", [False, True])
def test_sealed_build_slots(tmp_path, monkeypatch, capsys, loaded):
    cli, launches = sealed_driver(monkeypatch, tmp_path, barrier=threading.Barrier(9) if loaded else None)
    argv = [*driver_args(tmp_path), "--build-workers", "8", "--jobs", "8"]
    if not loaded:
        with pytest.raises(SystemExit) as exc:
            cli.main(argv)
        assert exc.value.code == 2 and "build-workers * build-threads <= thread-budget" in capsys.readouterr().err
        assert not launches and not (tmp_path / "out").exists()
        return
    cache = sealed_fixture(tmp_path / "source")
    assert cli.main([*argv, "--sealed-cache", f"base={cache.parent}", *sealed_receipt_args(cache, threads=1)]) == 0
    assert {(role, name) for role, name in launches if name.startswith("preembed-part-")} == {
        ("candidate", f"preembed-part-{i}") for i in range(8)}
    assert launches.count(("candidate", "preembed-plan")) == 1
    receipt = json.loads((tmp_path / "out/d1-receipt.json").read_text())
    assert receipt["build_thread_budget_ok"] is True


@pytest.mark.parametrize("fault,reason", [
    ("copy", "sealed copy hash differs"), ("copy_manifest", "sealed copy hash differs"),
    ("lookup_empty", "sealed full-corpus lookup failed coverage"),
    ("lookup_hits", "sealed full-corpus lookup failed coverage"),
    ("lookup_exit", "sealed full-corpus lookup failed coverage"),
    ("changed", "sealed cache file changed"), ("changed_late", "sealed cache file changed"),
    ("plan_exit", "sealed plan worker failed"), ("verify_exit", "sealed verify worker failed"),
    ("verify_drop", "sealed verify coverage differs"),
    ("aa_exit", "sealed A-prime pre-embed failed"), ("aa_dispatch", "sealed A-prime pre-embed failed"),
    ("aa_empty", "sealed A-prime pre-embed failed"), ("aa_hits", "sealed A-prime pre-embed failed"),
])
def test_sealed_proof_guards_stop_run(tmp_path, monkeypatch, fault, reason):
    cache = sealed_fixture(tmp_path / "source")
    cli, launches = sealed_driver(monkeypatch, tmp_path)
    run = cli.run_child
    if fault.startswith("copy"):
        copy = cli.shutil.copyfile

        def altered_copy(source, target):
            result = copy(source, target)
            if Path(target).suffix == (".json" if fault == "copy_manifest" else ".sqlite"):
                with Path(target).open("ab") as handle:
                    handle.write(b"altered")
            return result

        monkeypatch.setattr(cli.shutil, "copyfile", altered_copy)

    def injected(command, *, env, **kw):
        name = Path(env["TMPDIR"]).name
        if name == "preembed-verify" and fault == "verify_drop":
            env = {**env, "LCM_D1_VERIFY_CALLS": json.dumps(json.loads(env["LCM_D1_VERIFY_CALLS"])[:-1])}
        result = run(command, env=env, **kw)
        if (name, fault) in {("preembed-lookup", "lookup_exit"), ("preembed-plan", "plan_exit"),
                            ("preembed-verify", "verify_exit"), ("preembed-aa", "aa_exit")}:
            result = {"exit_code": 7, "timed_out": False}
        if (name, fault) in {("preembed-lookup", "lookup_empty"), ("preembed-aa", "aa_empty")}:
            Path(env["LCM_D1_LOOKUP_LOG"]).write_text("")
        if (name, fault) in {("preembed-lookup", "lookup_hits"), ("preembed-aa", "aa_hits")}:
            log = Path(env["LCM_D1_LOOKUP_LOG"])
            rows = [json.loads(line) for line in log.read_text().splitlines()]
            rows[0]["hits"] -= 1
            log.write_text("".join(json.dumps(row) + "\n" for row in rows))
        if name == "preembed-aa" and fault == "aa_dispatch":
            Path(env["LCM_D1_DISPATCH_LOG"]).write_text('{"call":0,"sent":1}\n')
        if (name, fault) in {("preembed-lookup", "changed"), ("preembed-aa", "changed_late")}:
            target = Path(env[lme.EMBED_CACHE_ENV])
            target.chmod(0o644)
            with closing(sqlite3.connect(target)) as db:
                db.execute("PRAGMA user_version=42")
            target.chmod(0o444)
        return result

    monkeypatch.setattr(cli, "run_child", injected)
    assert cli.main([*driver_args(tmp_path), "--sealed-cache", f"base={cache.parent}", *sealed_receipt_args(cache), "--build-workers", "2"]) == 1
    receipt = json.loads((tmp_path / "out/d1-receipt.json").read_text())
    assert receipt["sealed_roles"]["base"]["load_proof"]["failure"] == reason
    assert receipt["arms"] == [] and all(role == "base" for role, _ in launches)


@pytest.mark.parametrize("fault", ["manifest_checksums", "database_checksums", "format", "order"])
def test_sealed_r2_manifest_database_refusal_writes_nothing(tmp_path, monkeypatch, capsys, fault):
    cache = sealed_fixture(tmp_path / "source")
    manifest = cache.with_suffix(".manifest.json")
    if fault == "database_checksums":
        cache.chmod(0o644)
        with closing(sqlite3.connect(cache)) as db, db:
            db.execute("UPDATE entries SET checksum=?", ("0" * 64,))
        cache.chmod(0o444)
    else:
        manifest.chmod(0o644)
        data = json.loads(manifest.read_bytes())
        if fault == "manifest_checksums":
            data["entries"] = [[key, "0" * 64] for key, _ in data["entries"]]
        elif fault == "order":
            data["entries"].reverse()
        manifest.write_text(json.dumps(data, separators=(",", ":")) if fault != "format" else json.dumps(data, indent=2))
        manifest.chmod(0o444)
    before = {p: p.read_bytes() for p in cache.parent.iterdir()}
    cli = driver()
    monkeypatch.setattr(cli, "pin", lambda _: "a" * 40)
    monkeypatch.setattr(cli, "run_child", lambda *a, **kw: pytest.fail("worker started before admission"))
    with pytest.raises(SystemExit) as exc:
        cli.main([*driver_args(tmp_path), "--sealed-cache", f"base={cache.parent}", *sealed_receipt_args(cache)])
    assert exc.value.code == 2 and "sealed manifest differs from database" in capsys.readouterr().err
    assert not (tmp_path / "out").exists() and not (tmp_path / "scratch").exists()
    assert before == {p: p.read_bytes() for p in before}
    assert set(cache.parent.iterdir()) == set(before)


@pytest.mark.parametrize("workers", [1, 2])
def test_sealed_r2_loaded_equals_built_cache_used(tmp_path, monkeypatch, workers):
    # Extend round one's equality proof while keeping every existing test unchanged.
    test_sealed_loaded_equals_built_and_writes_nothing(tmp_path, monkeypatch, workers)
    receipt = json.loads((tmp_path / "second/out/d1-receipt.json").read_text())
    loaded_arms = [arm for arm in receipt["arms"] if arm["role"] in receipt["sealed_roles"]]
    assert len(loaded_arms) == 8
    for arm in loaded_arms:
        assert arm["cache_misses"] == 0
        assert arm["cache_corruptions"] == 0
        assert arm["cache_hits"] > 0


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("role", ["base", "candidate"])
@pytest.mark.parametrize("fault", ["misses", "corruptions"])
def test_sealed_r2_scoring_cache_failure(tmp_path, monkeypatch, workers, role, fault):
    cache = sealed_fixture(tmp_path / "source", role)
    cli, _ = sealed_driver(monkeypatch, tmp_path)
    lookup = D1Cache._lookup

    def failing_lookup(self, keys):
        if self.readonly and self.options["role"] == role:
            if fault == "misses":
                return {}  # Read-mode fallback embeds live without a corruption.
            self.expected = {key: "0" * 64 for key in self.expected}
        return lookup(self, keys)

    monkeypatch.setattr(D1Cache, "_lookup", failing_lookup)
    assert cli.main([*driver_args(tmp_path), "--build-workers", str(workers), "--sealed-cache", f"{role}={cache.parent}", *sealed_receipt_args(cache, role)]) == 1
    receipt = json.loads((tmp_path / "out/d1-receipt.json").read_text())
    proof = receipt["sealed_roles"][role]["load_proof"]
    assert proof["failure"] == "sealed scoring cache miss or corruption"
    assert proof["file_unchanged"] is True
    loaded_arms = [arm for arm in receipt["arms"] if arm["role"] == role]
    assert len(loaded_arms) == 8
    assert all(arm["cache_hits"] == 0 and arm["cache_misses"] > 0 for arm in loaded_arms)
    assert all((arm["cache_corruptions"] > 0) == (fault == "corruptions") for arm in loaded_arms)
    assert all(arm["cache_misses"] == arm["cache_corruptions"] == 0 for arm in receipt["arms"] if arm["role"] != role)


@pytest.mark.parametrize("field", ["misses", "corruptions"])
@pytest.mark.parametrize("arm_name", ["shard-5", "aa-Aprime"])
def test_sealed_r2_one_scoring_arm_fails_role(tmp_path, monkeypatch, field, arm_name):
    cache = sealed_fixture(tmp_path / "source")
    cli, _ = sealed_driver(monkeypatch, tmp_path)
    run = cli.run_child

    def injected(command, *, env, **kw):
        result = run(command, env=env, **kw)
        if env["LCM_D1_ROLE"] == "base" and Path(env["TMPDIR"]).name == arm_name:
            out = Path(command[command.index("--output") + 1]) / "embedding-metrics.jsonl"
            row = json.loads(out.read_text())
            row[field] = 1
            out.write_text(json.dumps(row) + "\n")
        return result

    monkeypatch.setattr(cli, "run_child", injected)
    assert cli.main([*driver_args(tmp_path), "--sealed-cache", f"base={cache.parent}", *sealed_receipt_args(cache)]) == 1
    receipt = json.loads((tmp_path / "out/d1-receipt.json").read_text())
    assert receipt["sealed_roles"]["base"]["load_proof"]["failure"] == "sealed scoring cache miss or corruption"
    assert sum(arm[f"cache_{field}"] for arm in receipt["arms"] if arm["role"] == "base") == 1


@pytest.mark.parametrize("workers,threads", [(0, 9), (2, 3)])
@pytest.mark.parametrize("binding", ["base=duplicate", "bad-role=invalid", "malformed"])
def test_sealed_r2_unsealed_budget_error_precedes_role_error(tmp_path, capsys, workers, threads, binding):
    argv = driver_args(tmp_path)
    argv[3] = binding
    with pytest.raises(SystemExit) as exc:
        driver().main([*argv, "--build-workers", str(workers), "--build-threads", str(threads)])
    assert exc.value.code == 2
    assert "require build-workers >= 1 and 2 * build-workers * build-threads <= thread-budget for parallel builds" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_sealed_r2_unsealed_serial_does_not_import_compare(tmp_path, monkeypatch):
    cli, _ = sealed_driver(monkeypatch, tmp_path)
    import_module = cli.importlib.import_module

    def without_compare(name, *a, **kw):
        assert name != "bench.tools.d1-shard-check.compare_d1_caches"
        return import_module(name, *a, **kw)

    monkeypatch.setattr(cli.importlib, "import_module", without_compare)
    assert cli.main(driver_args(tmp_path)) == 0


@pytest.mark.parametrize("threads", [8, 9])
def test_sealed_r2_both_roles_build_threads_capped(tmp_path, monkeypatch, capsys, threads):
    sources = {role: sealed_fixture(tmp_path / role, role) for role in ("base", "candidate")}
    cli, launches = sealed_driver(monkeypatch, tmp_path)
    argv = [*driver_args(tmp_path), "--build-workers", "2", "--build-threads", str(threads)]
    for role, cache in sources.items():
        argv += ["--sealed-cache", f"{role}={cache.parent}", *sealed_receipt_args(cache, role, threads)]
    if threads > 8:
        with pytest.raises(SystemExit) as exc:
            cli.main(argv)
        assert exc.value.code == 2 and "build-threads <= thread-budget" in capsys.readouterr().err
        assert not launches and not (tmp_path / "out").exists() and not (tmp_path / "scratch").exists()
    else:
        assert cli.main(argv) == 0
        assert not any(name == "preembed" or name.startswith("preembed-part-") for _, name in launches)
        receipt = json.loads((tmp_path / "out/d1-receipt.json").read_text())
        assert len(receipt["arms"]) == 16
        assert all(arm["cache_hits"] > 0 and arm["cache_misses"] == arm["cache_corruptions"] == 0 for arm in receipt["arms"])


@pytest.mark.parametrize("workers", [1, 2])
def test_sealed_r3_both_roles_effective_build_budget(tmp_path, monkeypatch, workers):
    sources = {role: sealed_fixture(tmp_path / role, role) for role in ("base", "candidate")}
    cli, _ = sealed_driver(monkeypatch, tmp_path)
    run = cli.run_child

    def inflated(command, *, env, **kw):
        result = run(command, env=env, **kw)
        if Path(env["TMPDIR"]).name == "preembed-lookup":
            Path(env["LCM_D1_THREAD_REPORT"]).write_text(json.dumps({"effective_intra_op_threads": 99}))
        return result

    monkeypatch.setattr(cli, "run_child", inflated)
    argv = [*driver_args(tmp_path), "--build-workers", str(workers), "--build-threads", "8"]
    for role, cache in sources.items():
        argv += ["--sealed-cache", f"{role}={cache.parent}", *sealed_receipt_args(cache, role, 99)]
    code = cli.main(argv)
    receipt = json.loads((tmp_path / "out/d1-receipt.json").read_text())
    assert code == 1
    assert receipt["build_thread_budget_ok"] is False
    assert receipt["thread_budget_ok"] is False and receipt["arms"] == []


@pytest.mark.parametrize("role", ["base", "candidate"])
@pytest.mark.parametrize("arm_name", ["shard-0", "aa-Aprime"])
@pytest.mark.parametrize("metrics", ["empty", "zero"])
def test_sealed_r3_scored_arm_without_cache_hits(tmp_path, monkeypatch, role, arm_name, metrics):
    cache = sealed_fixture(tmp_path / "source", role)
    cli, _ = sealed_driver(monkeypatch, tmp_path)
    run = cli.run_child

    def blanked(command, *, env, **kw):
        result = run(command, env=env, **kw)
        if env["LCM_D1_ROLE"] == role and Path(env["TMPDIR"]).name == arm_name:
            out = Path(command[command.index("--output") + 1]) / "embedding-metrics.jsonl"
            out.write_text("" if metrics == "empty" else json.dumps({"wall_ms": 0, "hits": 0, "misses": 0, "corruptions": 0}) + "\n")
        return result

    monkeypatch.setattr(cli, "run_child", blanked)
    code = cli.main([*driver_args(tmp_path), "--sealed-cache", f"{role}={cache.parent}", *sealed_receipt_args(cache, role)])
    receipt = json.loads((tmp_path / "out/d1-receipt.json").read_text())
    assert code == 1
    assert receipt["sealed_roles"][role]["load_proof"]["failure"] == "sealed scoring cache had no hits"
    arm = next(arm for arm in receipt["arms"] if (arm["role"], arm["arm"]) == (role, arm_name))
    assert arm["questions"] > 0 and arm["parse_error"] is None and arm["exit_code"] == 0
    assert arm["cache_hits"] == arm["cache_misses"] == arm["cache_corruptions"] == 0


def test_sealed_r3_arm_before_scoring_keeps_worker_failure(tmp_path, monkeypatch):
    cache = sealed_fixture(tmp_path / "source")
    cli, _ = sealed_driver(monkeypatch, tmp_path)
    run = cli.run_child

    def failed_before_scoring(command, *, env, **kw):
        if env["LCM_D1_ROLE"] == "base" and Path(env["TMPDIR"]).name == "shard-0":
            return {"exit_code": 7, "timed_out": False}
        return run(command, env=env, **kw)

    monkeypatch.setattr(cli, "run_child", failed_before_scoring)
    assert cli.main([*driver_args(tmp_path), "--sealed-cache", f"base={cache.parent}", *sealed_receipt_args(cache)]) == 1
    receipt = json.loads((tmp_path / "out/d1-receipt.json").read_text())
    assert receipt["sealed_roles"]["base"]["load_proof"]["failure"] is None
    arm = next(arm for arm in receipt["arms"] if (arm["role"], arm["arm"]) == ("base", "shard-0"))
    assert arm["exit_code"] == 7 and arm["parse_error"] and "questions" not in arm


def test_sealed_r3_scalar_identity_refused_without_writes(tmp_path, monkeypatch, capsys):
    cache = sealed_fixture(tmp_path / "source")
    cache.chmod(0o644)
    cache.with_suffix(".manifest.json").chmod(0o644)
    with closing(sqlite3.connect(cache)) as db, db:
        db.execute("UPDATE binding SET identity=?", (json.dumps("not-a-list"),))
    seal(cache)
    cli = driver()
    monkeypatch.setattr(cli, "pin", lambda _: "a" * 40)
    monkeypatch.setattr(cli, "run_child", lambda *a, **kw: pytest.fail("worker started before admission"))
    argv = [*driver_args(tmp_path), "--sealed-cache", f"base={cache.parent}", *sealed_receipt_args(cache)]
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns, p.stat().st_mode) for p in tmp_path.rglob("*") if p.is_file()}
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == 2 and "sealed admission:" in capsys.readouterr().err
    assert not (tmp_path / "out").exists() and not (tmp_path / "scratch").exists()
    assert before == {p: (p.read_bytes(), p.stat().st_mtime_ns, p.stat().st_mode) for p in tmp_path.rglob("*") if p.is_file()}


def sealed_receipt_args(cache, role="base", threads=2):
    """Supply the matching source receipt required by sealed-role admission."""
    cli = driver()
    receipt = cache.parent.parent / f"{cache.parent.name}-{role}-receipt.json"
    receipt.write_text(json.dumps({
        "cache_manifests": {role: cli.file_sha256(cache.with_suffix(".manifest.json"))},
        "embedding_path": {role: cli.embedding_path_fingerprint(
            role, [{"effective_intra_op_threads": threads}], None)},
    }))
    return ["--sealed-receipt", f"{role}={receipt}"]


@pytest.mark.parametrize("role", ["base", "candidate"])
def test_sealed_r4_receipt_required_before_writes(tmp_path, monkeypatch, capsys, role):
    cache = sealed_fixture(tmp_path / "source", role)
    cli, launches = sealed_driver(monkeypatch, tmp_path)
    with pytest.raises(SystemExit) as exc:
        cli.main([*driver_args(tmp_path), "--sealed-cache", f"{role}={cache.parent}"])
    assert exc.value.code == 2
    assert f"sealed role {role} requires --sealed-receipt" in capsys.readouterr().err
    assert not launches
    assert not (tmp_path / "out").exists() and not (tmp_path / "scratch").exists()


@pytest.mark.parametrize("fingerprint", ["missing_role", None, "", 7])
@pytest.mark.parametrize("role", ["base", "candidate"])
def test_sealed_r4_invalid_fingerprint_admission(tmp_path, monkeypatch, capsys, role, fingerprint):
    cache = sealed_fixture(tmp_path / "source", role)
    cli, launches = sealed_driver(monkeypatch, tmp_path)
    receipt_args = sealed_receipt_args(cache, role)
    receipt = Path(receipt_args[1].split("=", 1)[1])
    data = json.loads(receipt.read_bytes())
    data["embedding_path"] = {} if fingerprint == "missing_role" else {role: {"sha256": fingerprint}}
    receipt.write_text(json.dumps(data))
    with pytest.raises(SystemExit) as exc:
        cli.main([*driver_args(tmp_path), "--sealed-cache", f"{role}={cache.parent}", *receipt_args])
    assert exc.value.code == 2
    assert f"sealed admission: sealed receipt fingerprint for {role} must be a non-empty string" in capsys.readouterr().err
    assert not launches
    assert not (tmp_path / "out").exists() and not (tmp_path / "scratch").exists()


@pytest.mark.parametrize("rewrite_at", ["read", "worker"])
def test_sealed_r4_proof_uses_admitted_receipt_bytes(tmp_path, monkeypatch, rewrite_at):
    cache = sealed_fixture(tmp_path / "source")
    cli, _ = sealed_driver(monkeypatch, tmp_path)
    receipt_args = sealed_receipt_args(cache)
    receipt = Path(receipt_args[1].split("=", 1)[1])
    admitted = receipt.read_bytes()
    data = json.loads(admitted)
    expected = data["embedding_path"]["base"]["sha256"]
    data["embedding_path"]["base"]["sha256"] = "replaced after admission"
    replacement = json.dumps(data).encode()
    reads = []
    read_bytes, run = Path.read_bytes, cli.run_child

    def tracked_read(path):
        raw = read_bytes(path)
        if path == receipt:
            reads.append(raw)
            if rewrite_at == "read":
                receipt.write_bytes(replacement)
        return raw

    def rewrite(command, *, env, **kw):
        if rewrite_at == "worker" and Path(env["TMPDIR"]).name == "preembed-lookup":
            receipt.write_bytes(replacement)
        return run(command, env=env, **kw)

    monkeypatch.setattr(Path, "read_bytes", tracked_read)
    monkeypatch.setattr(cli, "run_child", rewrite)
    assert cli.main([*driver_args(tmp_path), "--sealed-cache", f"base={cache.parent}", *receipt_args]) == 0
    result = json.loads((tmp_path / "out/d1-receipt.json").read_text())
    record = result["sealed_roles"]["base"]
    assert reads == [admitted]
    assert record["receipt_sha256"] == hashlib.sha256(admitted).hexdigest()
    assert record["expected_fingerprint"] == expected
    assert record["load_proof"]["fingerprint"] == {"actual": expected, "expected": expected, "equal": True}
    assert read_bytes(receipt) == replacement


def test_sealed_r4_proof_failure_names_exception(tmp_path, monkeypatch):
    cache = sealed_fixture(tmp_path / "source")
    cli, launches = sealed_driver(monkeypatch, tmp_path)

    def broken_sample(*args):
        raise RuntimeError("injected sealed proof failure")

    monkeypatch.setattr(cli, "verify_sample", broken_sample)
    assert cli.main([*driver_args(tmp_path), "--sealed-cache", f"base={cache.parent}",
                     *sealed_receipt_args(cache)]) == 1
    result = json.loads((tmp_path / "out/d1-receipt.json").read_text())
    assert result["sealed_roles"]["base"]["load_proof"]["failure"] == "RuntimeError: injected sealed proof failure"
    assert result["arms"] == [] and all(role == "base" for role, _ in launches)


@pytest.mark.parametrize("role", ["base", "candidate"])
@pytest.mark.parametrize("arm_name", ["shard-0", "aa-Aprime"])
def test_sealed_r4_abstention_only_arm_allows_zero_hits(tmp_path, monkeypatch, role, arm_name):
    cache = sealed_fixture(tmp_path / "source", role)
    cli, _ = sealed_driver(monkeypatch, tmp_path)
    run = cli.run_child

    def abstentions(command, *, env, **kw):
        result = run(command, env=env, **kw)
        if env["LCM_D1_ROLE"] == role and Path(env["TMPDIR"]).name == arm_name:
            out = Path(command[command.index("--output") + 1])
            (out / "per_question_checkpoint.jsonl").write_text(
                '{"provider":"stub"}\n{"question_id":"q0","abstention":true}\n'
                '{"question_id":"q1","abstention":true}\n')
            (out / "embedding-metrics.jsonl").write_text(
                '{"wall_ms":0,"hits":0,"misses":0,"corruptions":0}\n')
        return result

    monkeypatch.setattr(cli, "run_child", abstentions)
    assert cli.main([*driver_args(tmp_path), "--sealed-cache", f"{role}={cache.parent}",
                     *sealed_receipt_args(cache, role)]) == 0
    result = json.loads((tmp_path / "out/d1-receipt.json").read_text())
    assert result["sealed_roles"][role]["load_proof"]["failure"] is None
    arm = next(arm for arm in result["arms"] if (arm["role"], arm["arm"]) == (role, arm_name))
    assert arm["questions"] == 2 and arm["scored_questions"] == 0
    assert arm["cache_hits"] == arm["cache_misses"] == arm["cache_corruptions"] == 0


DONOR_BATCHES = [(f"donor {i}", f"partner {i}") for i in range(40)]


def donor_driver(tmp_path, monkeypatch):
    """Run the CLI against two pinned fake products, recording provider calls and arm reads."""
    cli, launches, vectors, batches, providers, threads = driver(), {}, {}, {}, {}, {}
    monkeypatch.setattr(cli, "pin", lambda tree: hashlib.sha1(str(tree).encode()).hexdigest())
    monkeypatch.setenv("LCM_LONGMEMEVAL_FASTEMBED_CACHE", str(tmp_path / "models"))

    def run(command, *, env, stdout, **kwargs):
        scratch = Path(env["TMPDIR"])
        run_dir, role, name = scratch.parents[2].name, env["LCM_D1_ROLE"], scratch.name
        selected = batches.get((run_dir, role), batches.get(run_dir, DONOR_BATCHES))
        provider = providers.get((run_dir, role, name), BatchFake)()
        options = {**OPTIONS, "role": role, "product_sha": env["LCM_D1_PRODUCT_SHA"]}
        readonly = env["LCM_D1_CACHE_MODE"] == "read"
        launches[run_dir, role, name] = (env, provider.calls)
        report = {"effective_intra_op_threads": threads.get((run_dir, name), int(env["LCM_D1_ORT_THREADS"]))}
        Path(env["LCM_D1_THREAD_REPORT"]).write_text(json.dumps(report))
        try:
            cache = D1Cache(provider, env[lme.EMBED_CACHE_ENV], options=options, readonly=readonly, env=env)
            if not readonly:
                drive(cache, selected[:1] if name == "preembed-aa" else selected)
            else:
                vectors[run_dir, role, name] = [cache.embed_documents(batch) for batch in selected]
                out = Path(command[command.index("--output") + 1])
                out.mkdir(parents=True)
                (out / "per_question_checkpoint.jsonl").write_text('{"question_id":"q0"}\n')
                (out / "embedding-metrics.jsonl").write_text(json.dumps({
                    "wall_ms": cache.wall_ms, "hits": cache.hits, "misses": cache.misses, "corruptions": cache.corruptions}))
        except ValueError as exc:
            stdout.write(str(exc))
            return {"exit_code": 1, "timed_out": False}
        return {"exit_code": 0, "timed_out": False}

    def args(name, *, source_base=False):
        argv = driver_args(tmp_path / name)
        for i, role in enumerate(("base", "candidate")):
            if source_base and role == "base":
                argv[1] = f"base={tmp_path / 'source/base'}"
                continue
            tree = tmp_path / name / role
            tree.mkdir()
            (tree / "config.py").write_text(f"# {name} {role}\n")
            argv[2 * i + 1] = f"{role}={tree}"
        return argv

    monkeypatch.setattr(cli, "run_child", run)
    return SimpleNamespace(cli=cli, args=args, launches=launches, vectors=vectors, batches=batches,
                           providers=providers, threads=threads, root=tmp_path)


def donor_receipt(fake, name):
    return json.loads((fake.root / name / "out" / "d1-receipt.json").read_text())


@pytest.fixture
def donor_run(tmp_path, monkeypatch):
    fake = donor_driver(tmp_path, monkeypatch)
    assert fake.cli.main([*fake.args("source"), "--build-workers", "2"]) == 0
    fake.source = tmp_path / "source" / "out"
    fake.binding = ["--donor", f"candidate={fake.source}:base"]
    return fake


def donor_part_calls(fake):
    return [batch for (run, role, name), (_, calls) in fake.launches.items()
            if run == "target" and role == "candidate" and name.startswith("preembed-part-") for batch in calls]


def test_donor_same_calls_reuse_bytes_and_receipt(donor_run):
    fake = donor_run
    assert fake.cli.main([*fake.args("target"), *fake.binding]) == 0
    assert not donor_part_calls(fake)
    receipt = donor_receipt(fake, "target")
    assert receipt["embedding_reuse"] == {"candidate": {
        "run_dir": str(fake.source), "role": "base", "product_sha": donor_receipt(fake, "source")["products"]["base"],
        "receipt_sha256": hashlib.sha256((fake.source / "d1-receipt.json").read_bytes()).hexdigest(),
        "calls_loaded": 40, "calls_computed": 0,
        "modules_equal": {"config.py": False, "embedding_provider.py": True}}}
    proof = receipt["partition_proof"]["candidate"]
    assert proof["sealed"] and len(proof["verify_calls"]) == 32
    assert len(fake.launches["target", "candidate", "preembed-verify"][1]) == 32
    assert receipt["aprime_dispatches"]["candidate"] == 0
    arms = [arm["arm"] for arm in receipt["arms"] if arm["role"] == "candidate"]
    assert len(arms) == 8
    for arm in arms:
        assert fake.vectors["target", "candidate", arm] == fake.vectors["source", "base", arm]
        assert not fake.launches["target", "candidate", arm][1]


def test_donor_one_changed_text_only_computes_its_call(donor_run):
    fake = donor_run
    changed = ("changed text", DONOR_BATCHES[3][1])
    fake.batches["target"] = [*DONOR_BATCHES[:3], changed, *DONOR_BATCHES[4:]]
    assert fake.cli.main([*fake.args("target"), *fake.binding]) == 0
    assert donor_part_calls(fake) == [changed]
    reuse = donor_receipt(fake, "target")["embedding_reuse"]["candidate"]
    assert (reuse["calls_loaded"], reuse["calls_computed"]) == (39, 1)


@pytest.mark.parametrize("reshape", ["rebatched", "reordered"])
def test_donor_requires_whole_ordered_call(donor_run, reshape):
    fake = donor_run
    if reshape == "rebatched":
        fake.batches["target"] = [a + b for a, b in zip(DONOR_BATCHES[::2], DONOR_BATCHES[1::2])]
    else:
        fake.batches["target"] = [batch[::-1] for batch in DONOR_BATCHES]
    assert fake.cli.main([*fake.args("target"), *fake.binding]) == 0
    assert donor_part_calls(fake) == fake.batches["target"]
    reuse = donor_receipt(fake, "target")["embedding_reuse"]["candidate"]
    assert (reuse["calls_loaded"], reuse["calls_computed"]) == (0, len(fake.batches["target"]))


def test_donor_digest_alone_does_not_match(donor_run):
    fake = donor_run
    plan = fake.source / "base-preembed-plan-dispatch.jsonl"
    rows = [json.loads(line) for line in plan.read_text().splitlines()]
    rows[0]["sent"] += 1
    plan.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert fake.cli.main([*fake.args("target"), *fake.binding]) == 0
    assert donor_part_calls(fake) == DONOR_BATCHES[:1]


def test_donor_reembed_rejects_changed_provider_bytes(donor_run):
    fake = donor_run
    fake.providers["target", "candidate", "preembed-verify"] = SaltedFake
    fake.providers["target", "candidate", "preembed-part-0"] = SaltedFake
    assert fake.cli.main([*fake.args("target"), *fake.binding]) == 1
    receipt = donor_receipt(fake, "target")
    proof = receipt["partition_proof"]["candidate"]
    assert proof["failure"] == "the verify re-embed differs from the merged cache"
    assert proof["verify_mismatches"] > 0 and not proof["sealed"]
    assert not any(arm["role"] == "candidate" for arm in receipt["arms"])


def test_donor_reembeds_loaded_calls_when_few_match(donor_run):
    fake = donor_run
    calls = range(200)
    picked = set(fake.cli.verify_sample(calls, 1, k=32))
    few = [call for call in calls if call not in picked][:3]
    batches = [(f"new {i}", f"other {i}") for i in calls]
    for call, batch in zip(few, DONOR_BATCHES):
        batches[call] = batch
    fake.batches["target", "candidate"] = batches
    # This version computes other bytes for every text: its own calls agree with each other, only the loaded ones do not.
    for name in ("preembed-part-0", "preembed-verify"):
        fake.providers["target", "candidate", name] = SaltedFake
    assert fake.cli.main([*fake.args("target"), *fake.binding]) == 1
    receipt = donor_receipt(fake, "target")
    assert receipt["embedding_reuse"]["candidate"]["calls_loaded"] == 3
    proof = receipt["partition_proof"]["candidate"]
    assert set(few) <= set(proof["verify_calls"]) and len(proof["verify_calls"]) == 3 + fake.cli.VERIFY_CALLS
    assert proof["failure"] == "the verify re-embed differs from the merged cache"
    assert not any(arm["role"] == "candidate" for arm in receipt["arms"])


@pytest.mark.parametrize("fault", ["payload", "updated_checksum", "missing"])
def test_donor_row_integrity(donor_run, monkeypatch, fault):
    fake = donor_run
    path = fake.source / "base" / "embeddings.sqlite"
    sealed_record = fake.cli.sealed_record

    def damage_after_admission(*args):
        record = sealed_record(*args)
        path.chmod(0o644)
        text = DONOR_BATCHES[0][0]
        key = hashlib.sha256((record["identity"] + "\0" + text).encode()).hexdigest()
        with closing(sqlite3.connect(path)) as db, db:
            if fault == "missing":
                db.execute("DELETE FROM entries WHERE key=?", (key,))
            else:
                payload, checksum = db.execute("SELECT payload, checksum FROM entries WHERE key=?", (key,)).fetchone()
                payload = bytes([payload[0] ^ 1]) + payload[1:]
                if fault == "updated_checksum":
                    checksum = hashlib.sha256(key.encode() + payload).hexdigest()
                db.execute("UPDATE entries SET payload=?, checksum=? WHERE key=?", (payload, checksum, key))
        return record

    monkeypatch.setattr(fake.cli, "sealed_record", damage_after_admission)
    assert fake.cli.main([*fake.args("target"), *fake.binding]) == 1
    wanted = "row missing" if fault == "missing" else "row damaged"
    assert f"D1 donor {wanted} for call 0" in (fake.root / "target/out/candidate-preembed-part-0.log").read_text()
    assert not donor_part_calls(fake)


@pytest.mark.parametrize("fault,reason", [
    ("manifest", "sealed manifest differs from database"),
    ("proof", "donor role has no passed partition or load proof"),
    ("proof_failure", "donor role has no passed partition or load proof"),
    ("interrupted", "donor role has no passed partition or load proof"),
    ("receipt_hash", "sealed receipt manifest hash differs"),
    ("pin", "sealed identity product_sha differs from pin"),
    ("missing_receipt", "d1-receipt.json"),
    ("missing_cache", "sealed cache files missing"),
    ("missing_manifest", "sealed cache files missing"),
    ("missing_plan", "donor plan log is missing"),
    ("packages", "donor runtime differs"),
    ("model", "donor runtime differs"),
])
def test_donor_admission_refuses_before_output(donor_run, monkeypatch, capsys, fault, reason):
    fake = donor_run
    source_receipt = fake.source / "d1-receipt.json"
    manifest = fake.source / "base" / "embeddings.manifest.json"
    missing = {"missing_receipt": source_receipt, "missing_manifest": manifest,
               "missing_cache": manifest.with_name("embeddings.sqlite"),
               "missing_plan": fake.source / "base-preembed-plan-dispatch.jsonl"}
    if fault == "manifest":
        data = json.loads(manifest.read_text())
        data["entries"][0][1] = "0" * 64
        manifest.chmod(0o644)
        manifest.write_text(json.dumps(data, separators=(",", ":")))
    elif fault in missing:
        # Point at an incomplete copy of the run without deleting any files.
        import shutil
        incomplete = fake.root / "incomplete"
        omitted = missing[fault].name
        shutil.copytree(fake.source, incomplete, ignore=lambda directory, names: {omitted} & set(names))
        fake.binding[-1] = f"candidate={incomplete}:base"
    elif fault == "model":
        model = fake.root / "models" / "bge-small-en-v1.5" / "model.onnx"
        model.parent.mkdir(parents=True)
        model.write_bytes(b"fake staged model")
    elif fault == "packages":
        from importlib import metadata
        version = metadata.version
        monkeypatch.setattr(metadata, "version", lambda name: "0.fake" if name == "fastembed" else version(name))
    else:
        data = donor_receipt(fake, "source")
        if fault == "proof":
            data["partition_proof"]["base"]["sealed"] = False
        elif fault == "proof_failure":
            data["partition_proof"]["base"]["failure"] = "the verify re-embed differs from the merged cache"
        elif fault == "interrupted":
            data["interrupted"] = True
        elif fault == "pin":
            data["products"]["base"] = "0" * 40
        else:
            data["cache_manifests"]["base"] = "0" * 64
        source_receipt.write_text(json.dumps(data))
    with pytest.raises(SystemExit) as exc:
        fake.cli.main([*fake.args("target"), *fake.binding])
    assert exc.value.code == 2 and reason in capsys.readouterr().err
    assert not (fake.root / "target/out").exists()
    assert not (fake.root / "target/scratch").exists()


@pytest.mark.parametrize("extra,reason", [
    (["--donor", "absent=path:base"], "donor role is not a --product role"),
    (["--donor", "candidate=path:base"], "one donor binding per role"),
    (["--sealed-cache", "candidate=path"], "cannot also use --sealed-cache"),
])
def test_donor_binding_refuses_before_output(donor_run, capsys, extra, reason):
    fake = donor_run
    with pytest.raises(SystemExit) as exc:
        fake.cli.main([*fake.args("target"), *fake.binding, *extra])
    assert exc.value.code == 2 and reason in capsys.readouterr().err
    assert not (fake.root / "target/out").exists()


@pytest.mark.parametrize("phase", ["preembed-part-0", "preembed-verify"])
def test_donor_effective_threads_fail_before_dispatch(donor_run, phase):
    fake = donor_run
    fake.threads["target", phase] = 3
    assert fake.cli.main([*fake.args("target"), *fake.binding]) == 1
    assert "D1 donor effective ORT threads differ" in (fake.root / f"target/out/candidate-{phase}.log").read_text()
    assert not fake.launches["target", "candidate", phase][1]
    assert not donor_receipt(fake, "target")["partition_proof"]["candidate"]["sealed"]


@pytest.mark.parametrize("filename,reason", [
    ("base-preembed-plan-dispatch.jsonl", "donor plan log changed"),
    ("base/embeddings.manifest.json", "donor manifest changed"),
    ("d1-receipt.json", "donor receipt changed during admission"),
])
def test_donor_admitted_inputs_cannot_change(donor_run, monkeypatch, capsys, filename, reason):
    fake = donor_run
    path = fake.source / filename

    def append_space():
        path.chmod(0o644)
        path.write_bytes(path.read_bytes().rstrip() + b" \n")

    if filename == "d1-receipt.json":
        sealed_record = fake.cli.sealed_record

        def change_during_admission(*args):
            append_space()
            return sealed_record(*args)

        monkeypatch.setattr(fake.cli, "sealed_record", change_during_admission)
        with pytest.raises(SystemExit) as exc:
            fake.cli.main([*fake.args("target"), *fake.binding])
        assert exc.value.code == 2 and reason in capsys.readouterr().err
        assert not (fake.root / "target/out").exists()
    else:
        run = fake.cli.run_child

        def change_before_build(command, *, env, **kwargs):
            if "LCM_D1_DONOR" in env:
                append_space()
            return run(command, env=env, **kwargs)

        monkeypatch.setattr(fake.cli, "run_child", change_before_build)
        assert fake.cli.main([*fake.args("target"), *fake.binding]) == 1
        assert reason in (fake.root / "target/out/candidate-preembed-part-0.log").read_text()


def test_donor_multiworker_plan_covers_loaded_and_sent_once(donor_run):
    fake = donor_run
    changed = ("new text", DONOR_BATCHES[4][1])
    # Move whole calls as well, so donor and target call indices no longer match.
    fake.batches["target", "candidate"] = [changed, *DONOR_BATCHES[:4], *DONOR_BATCHES[5:]]
    assert fake.cli.main([*fake.args("target", source_base=True), *fake.binding, "--build-workers", "3", "--build-threads", "2",
                          "--jobs", "2", "--thread-budget", "8",
                          "--sealed-cache", f"base={fake.source / 'base'}",
                          "--sealed-receipt", f"base={fake.source / 'd1-receipt.json'}"]) == 0
    out = fake.root / "target/out"
    calls = [json.loads(line) for path in out.glob("candidate-preembed-part-*-dispatch.jsonl")
             for line in path.read_text().splitlines()]
    assert len(calls) == 40 and {row["call"] for row in calls} == set(range(40))
    assert [(row["call"], row["sent"]) for row in calls if row["sent"]] == [(0, 2)]
    assert all(row["sent"] == 0 and row["loaded"] == 2 for row in calls if row["call"] != 0)
    assert donor_part_calls(fake) == [changed]
    proof = donor_receipt(fake, "target")["partition_proof"]["candidate"]
    assert proof["sealed"] and proof["workers"] == 3 and not any(proof["dispatch_compare"].values())


@pytest.mark.parametrize("fault,count", [
    ("loaded", "count_mismatch"), ("keys_sha256", "hash_mismatch"), ("call", "only_serial")])
def test_donor_proof_rejects_a_log_that_differs_from_the_plan(donor_run, monkeypatch, fault, count):
    fake = donor_run
    dispatch = D1Cache._log_dispatch

    def wrong_log(self, call, keys, *, loaded=False):
        dispatch(self, call, keys, loaded=loaded)
        if loaded and call == 0:
            path = Path(self.dispatch_log)
            row = json.loads(path.read_text())
            row[fault] = {"loaded": row["loaded"] - 1, "keys_sha256": "0" * 64, "call": 999}[fault]
            path.write_text(json.dumps(row) + "\n")

    monkeypatch.setattr(D1Cache, "_log_dispatch", wrong_log)
    assert fake.cli.main([*fake.args("target"), *fake.binding]) == 1
    proof = donor_receipt(fake, "target")["partition_proof"]["candidate"]
    assert proof["failure"] == "the parts' dispatch logs differ from the plan log"
    assert proof["dispatch_compare"][count] == 1


def test_donor_accepts_passed_sealed_load(donor_run):
    fake = donor_run
    loaded = fake.root / "loaded/out"
    assert fake.cli.main([*fake.args("loaded", source_base=True), "--sealed-cache", f"base={fake.source / 'base'}",
                          "--sealed-receipt", f"base={fake.source / 'd1-receipt.json'}"]) == 0
    assert "partition_proof" not in donor_receipt(fake, "loaded")
    assert fake.cli.main([*fake.args("target"), "--donor", f"candidate={loaded}:base"]) == 0
    assert donor_receipt(fake, "target")["embedding_reuse"]["candidate"]["calls_loaded"] == 40


def test_without_donor_keeps_legacy_build_and_log(donor_run):
    fake = donor_run
    assert fake.cli.main(fake.args("target")) == 0
    receipt = donor_receipt(fake, "target")
    assert "embedding_reuse" not in receipt and "partition_proof" not in receipt
    assert all("LCM_D1_DONOR" not in env for env, _ in fake.launches.values())
    for role in ("base", "candidate"):
        assert fake.launches["target", role, "preembed"][1] == DONOR_BATCHES
        log = fake.root / "target/out" / f"{role}-preembed-dispatch.jsonl"
        assert all(set(json.loads(line)) == {"call", "sent", "keys_sha256"} for line in log.read_text().splitlines())
