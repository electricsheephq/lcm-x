"""Run the offline, real-clock S2 recall cell against this checkout."""

import argparse
import json
import os
import platform
import sqlite3
import subprocess
import sys
from pathlib import Path

from bench.instruments.history_card.run import ARMS as HISTORY_ARMS
from bench.instruments.history_card.run import SWITCHES, load_cells, rt

ARMS = {arm: {**HISTORY_ARMS["all-off"], **HISTORY_ARMS[arm]} for arm in ("all-off", "s2-on")}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True) + "\n")


def run_arm(args, cell, engine, targets, stamp, meta):
    meta["store_bytes"] = cell.extend_store(engine, stamp, 0, args.scale)
    probe = cell.Probe()
    results = []
    with probe.installed():
        for round_no in range(1, args.rounds + 1):
            for kind, count, query in (("heavy", args.heavy, cell.HEAVY), ("light", args.light, cell.LIGHT)):
                for position in range(1, count + 1):
                    results.append(probe.recall(engine, round_no=round_no, kind=kind,
                                                position=position, target=targets[query]))
        write_jsonl(args.out / "results.jsonl", results)
        runs_path = args.out / "runs.jsonl"
        # Preserve a snapshot even if a worker fails to finish the drain.
        write_jsonl(runs_path, [row.copy() for row in probe.worker_runs])
        probe.drain()
    write_jsonl(runs_path, probe.worker_runs)
    write_json(args.out / "meta.json", meta)


def calibrate(args, cell, engine, targets, stamp, meta):
    path = args.out / "calibration.json"
    measurements = []
    result = {"meta": meta, "attempts": measurements, "selected_scale": None, "stop_reason": None}
    first, scale = 0, args.scale
    while True:
        try:
            store_bytes = cell.extend_store(engine, stamp, first, scale)
        except sqlite3.OperationalError as exc:
            if not cell.is_store_limit(exc):
                raise
            result["stop_reason"] = "SQLite reached its storage limit before the thresholds were met"
            break
        heavy_s = cell.uncapped(engine, cell.HEAVY, targets[cell.HEAVY])
        light_s = cell.uncapped(engine, cell.LIGHT, targets[cell.LIGHT])
        measurements.append(dict(scale=scale, store_bytes=store_bytes, heavy_s=heavy_s, light_s=light_s))
        print(f"scale={scale} bytes={store_bytes} heavy={heavy_s:.6f}s light={light_s:.6f}s", flush=True)
        if heavy_s > 4.0 and light_s < 0.5:
            result["selected_scale"] = scale
            break
        write_json(path, result)
        # Double until near the limit, then use one final scale projected from
        # the observed footprint. SQLite independently enforces the page cap.
        cap = args.max_store_mib * 1024**2
        next_scale = min(scale * 2, int(scale * cap * 0.97 / store_bytes))
        if next_scale <= scale:
            result["stop_reason"] = "configured store size reached before the thresholds were met"
            break
        first, scale = scale, next_scale
    write_json(path, result)
    print(f"calibration: selected_scale={result['selected_scale']}" if result["selected_scale"] is not None
          else f"calibration: {result['stop_reason']}", flush=True)


def child(args):
    load_at_start = os.getloadavg()[0]
    rt.deny_network()
    load_cells()
    from bench.instruments.s2_realclock import cell

    meta = {
        "arm": args.arm, "scale": args.scale,
        "rounds": args.rounds, "heavy": args.heavy, "light": args.light,
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=rt.REPO, text=True).strip(),
        "dirty": bool(subprocess.check_output(
            ["git", "--no-optional-locks", "status", "--porcelain"], cwd=rt.REPO, text=True,
        ).strip()),
        "python_version": platform.python_version(), "sqlite_version": sqlite3.sqlite_version,
        "load_1m": load_at_start, "max_store_mib": args.max_store_mib,
    }
    with cell.fixture(args.out / "lcm.db", args.max_store_mib * 1024**2) as (engine, targets, stamp):
        config = engine._config
        meta["settings"] = {f"LCM_{name.upper()}": str(getattr(config, name)).lower() for name in SWITCHES}
        meta["recall_query_timeout_s"] = config.recall_query_timeout_s
        meta["embedding_stub"] = config.embedding_provider
        if args.calibrate:
            calibrate(args, cell, engine, targets, stamp, meta)
        else:
            run_arm(args, cell, engine, targets, stamp, meta)
    if not args.calibrate:
        (args.out / "DONE").touch(exist_ok=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, default="all-off")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--heavy", type=int, default=4)
    parser.add_argument("--light", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scale", type=int, default=4096, help="dense message rows; starting count for calibration")
    parser.add_argument("--max-store-mib", type=int, default=1900, help="SQLite store size cap in MiB")
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    for key in ("rounds", "heavy", "light", "scale", "max_store_mib"):
        if getattr(args, key) < 1:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    args.out = args.out.resolve()
    if args.child:
        child(args)
        return

    # A completion marker always describes this invocation alone.
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        parser.error("--out must be an empty directory")
    home = args.out / "home"
    home.mkdir()
    # Start from an allowlist so live configuration and credentials do not
    # reach the product process, even as unrelated inherited environment.
    env = {key: os.environ[key] for key in ("PATH", "LANG", "LC_ALL", "PYTHONPATH") if key in os.environ}
    env.update(HOME=str(home), HERMES_HOME=str(home), TMPDIR=str(args.out), PYTHONDONTWRITEBYTECODE="1", **ARMS[args.arm])
    subprocess.run([sys.executable, "-m", "bench.instruments.s2_realclock.run", *sys.argv[1:], "--child"],
                   env=env, check=True)


if __name__ == "__main__":
    main()
