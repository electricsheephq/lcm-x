"""The dated replay passes host timestamps into the pinned engine's store."""

import hashlib
import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from datetime import datetime, timezone

import pytest

from bench.instruments.compaction_probe.locomo_material import convert
from test_eval2_harness import TRACK, module


RUNNER = TRACK / "s2/run_s_lcmx.py"
ARM = "LCMX-env-file"
REPLAY = """
import sys

sys.path.insert(0, sys.argv.pop(1))
control = sys.argv.pop(1) == "undated"
import run_s_lcmx as runner

load_engine = runner.seam.load_engine
def load_offline(arm):
    try:
        engine = load_engine(arm)
    except ModuleNotFoundError as exc:
        if not exc.name or exc.name.startswith(("hermes_lcm", "agent")):
            raise
        print(f"product import failed: {exc}", file=sys.stderr)
        raise SystemExit(77)
    engine.tokens._encoder_ready = True  # Use the local estimate without a tokenizer download.
    return engine

runner.seam.load_engine = load_offline
if control:
    to_msg = runner.to_msg
    def without_timestamp(row):
        message = to_msg(row)
        message.pop("timestamp", None)
        return message
    runner.to_msg = without_timestamp

raise SystemExit(runner.main())
"""


def test_to_msg_copies_only_timestamp_key(monkeypatch, tmp_path):
    runner = module(RUNNER, monkeypatch, tmp_path)
    message = dict(role="user", content="A dated note")
    assert runner.to_msg(dict(message, timestamp=1704153480, ts=99)) == dict(message, timestamp=1704153480)
    assert runner.to_msg(dict(message, timestamp=None)) == dict(message, timestamp=None)
    assert runner.to_msg(dict(message, ts=99)) == message


def test_real_engine_full_stream_observed_at(tmp_path):
    pins = ("S2_PRODUCT_WORKTREE", "S2_PRODUCT_SHA")
    if not all(os.environ.get(key) for key in pins):
        pytest.skip("set S2_PRODUCT_WORKTREE and S2_PRODUCT_SHA for the pinned-engine replay")

    conv = dict(speaker_a="A", speaker_b="B")
    for session, day in ((1, 1), (2, 5)):
        conv[f"session_{session}_date_time"] = f"11:58 pm on {day} January, 2024"
        conv[f"session_{session}"] = [
            dict(speaker="A" if k % 2 == 0 else "B", dia_id=f"D{session}:{k + 1}",
                 text=f"Record {session} row {k}. " + "The synthetic inventory log records a routine delivery. " * 24)
            for k in range(40)
        ]
    payload = json.dumps([dict(sample_id="fixture", conversation=conv, qa=[])]).encode()
    source, material = tmp_path / "fixture.json", tmp_path / "material"
    source.write_bytes(payload)
    convert(source, hashlib.sha256(payload).hexdigest(), material, 1)
    rows = [json.loads(line) for line in (material / "seed-fixture/transcript.jsonl").read_text().splitlines()]
    fed = [row for row in rows if row["role"] != "system"]

    settings = tmp_path / "b4.env"
    settings.write_text(
        "LCM_CONTEXT_THRESHOLD=0.75\n"
        "LCM_FRESH_TAIL_COUNT=24\n"
        "LCM_LEAF_CHUNK_TOKENS=8000\n"
        "LCM_THRESHOLD_FULL_SWEEP_ENABLED=true\n"
        "LCM_EMBEDDINGS_ENABLED=false\n"
        "LCM_TEMPORAL_ROLLUPS_ENABLED=true\n"
    )
    spans = {}
    for label in ("dated", "undated"):
        home = tmp_path / f"home-{label}"
        home.mkdir()
        output = tmp_path / label
        env = {
            **{key: os.environ[key] for key in pins},
            "PATH": os.defpath,
            "HOME": str(home),
            "HERMES_HOME": str(home),
            "TMPDIR": str(tmp_path),
            "PYTHONDONTWRITEBYTECODE": "1",
            "TRACK_S_MATERIAL": str(material),
            "TRACK_S_OUT": str(output),
            "S2_RUN_ROOT": str(output),
            "S2_ARM_ENV_FILE": str(settings),
        }
        result = subprocess.run(
            [sys.executable, "-c", REPLAY, str(RUNNER.parent), label, "--full-stream", "--lane", "fake",
             "--reader", "fake", "--context-length", "16384", "--arm", ARM, "--seed", "fixture"],
            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120,
        )
        if result.returncode == 77:
            pytest.skip(result.stderr.strip())
        assert result.returncode == 0, result.stdout + result.stderr
        run = output / ARM / "seed-fixture/1"
        summary = json.loads((run / "summary.json").read_text())
        assert any(event["is_compaction"] for event in summary["events"]), result.stdout + result.stderr
        with closing(sqlite3.connect(f"{(run / 'lcm.db').as_uri()}?mode=ro", uri=True)) as db:
            stored = db.execute(
                "SELECT role, content, observed_at, observed_at_source FROM messages ORDER BY store_id"
            ).fetchall()
            bounds = db.execute("SELECT MIN(earliest_at), MAX(latest_at) FROM summary_nodes").fetchone()
            days = {day for (day,) in db.execute("SELECT period_start FROM lcm_rollups WHERE period_kind = 'day'")}
            spans[label] = bounds, days
            ingest_bounds = db.execute("SELECT MIN(timestamp), MAX(timestamp) FROM messages").fetchone()
        assert len(stored) == len(fed), f"{label}: fed {len(fed)} rows, stored {len(stored)} rows after compaction"
        if label == "dated":
            assert stored == [(r["role"], r["content"], r["timestamp"], "host_message_timestamp") for r in fed]
            dates = {datetime.fromtimestamp(r[2], timezone.utc).date() for r in stored}
            assert len(dates) > 1
            host_days = {date.isoformat() for date in dates}
        else:
            assert stored == [(r["role"], r["content"], None, None) for r in fed]

            (low, high), _ = spans[label]
            assert ingest_bounds[0] <= low <= high <= ingest_bounds[1]

    (low, high), days = spans["dated"]
    assert low is not None and high is not None, "no dated summary bounds"
    on_host_time = fed[0]["timestamp"] <= low <= high <= fed[-1]["timestamp"] and host_days <= days
    if not on_host_time:
        pytest.xfail(f"product dates summary nodes by ingest time: {(low, high)}, rollup days {sorted(days)}; "
                     f"expected LoCoMo days {sorted(host_days)}")
    pytest.fail("summary nodes now follow host time; replace the expected-failure guard with an assertion")
