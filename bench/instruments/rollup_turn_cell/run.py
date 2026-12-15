"""Run an offline rollup-turn cell, with one fresh child per cycle."""

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

BASE = ("base-1", "base-2")
OFF = ("off-1", "off-2")
ARMS = (*BASE, *OFF, "on")
DEFAULTS = {"cycles": 4, "turns": 40, "spacing": 2.0, "sleep": 3.0, "nodes": 1386}
TABLES = ("turns", "compactions", "holds", "builds", "passes")
CELL = Path(__file__).with_name("cell.py").resolve()


def empty_output(out):
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f"--out must be an empty directory: {out}")


def tree_identity(tree):
    def git(*args):
        return subprocess.run(
            ["git", "--no-optional-locks", "-C", str(tree), *args],
            capture_output=True, text=True, check=False,
        )

    root = git("rev-parse", "--show-toplevel")
    checkout = root.returncode == 0 and Path(root.stdout.strip()).resolve() == tree
    identity = {"git_checkout": checkout, "git_commit": None, "git_clean": None}
    if checkout:
        commit = git("rev-parse", "--verify", "HEAD")
        status = git("status", "--porcelain")
        if commit.returncode == 0:
            identity["git_commit"] = commit.stdout.strip()
        if status.returncode == 0:
            identity["git_clean"] = not status.stdout
    return identity


def host_sha256(tree):
    root = tree / "bench/instruments/gate_kit/live_rows"
    digest = hashlib.sha256()
    paths = []
    for directory, subdirs, files in os.walk(root):
        if "__pycache__" in subdirs:
            subdirs.remove("__pycache__")
        paths.extend(Path(directory) / name for name in files if not name.endswith(".pyc"))
    for path in sorted(paths, key=lambda path: path.relative_to(root).as_posix()):
        if path.is_file():
            digest.update(path.relative_to(root).as_posix().encode() + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


class Arm:
    def __init__(self, arm, tree, out, parameters):
        self.out = out
        self.tree = tree
        self.parameters = parameters
        empty_output(out)
        self.meta = {
            "arm": arm, "tree": str(tree), "out": str(out), **parameters,
            **tree_identity(tree),
            "host_sha256": host_sha256(tree),
            "python_version": platform.python_version(),
            "rollup_builds_per_turn": int(arm == "on"), "children": [],
        }
        for table in TABLES:
            (out / f"{table}.jsonl").touch(exist_ok=False)
        self.write_meta()

    def write_meta(self):
        (self.out / "meta.json").write_text(json.dumps(self.meta, indent=2) + "\n", encoding="utf-8")

    def cycle(self, number, *, kind="regular"):
        out = self.out if kind == "regular" else self.out / kind
        out.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="cycle-", dir=out) as directory:
            scratch = Path(directory)
            home = scratch / "home"
            home.mkdir()
            env = {key: os.environ[key] for key in ("PATH", "LANG", "LC_ALL") if key in os.environ}
            env.update(
                HOME=str(home), HERMES_HOME=str(home), TMPDIR=str(scratch),
                PYTHONPATH=str(self.tree), PYTHONDONTWRITEBYTECODE="1",
                LCM_ROLLUP_BUILDS_PER_TURN=str(self.meta["rollup_builds_per_turn"]),
                LCM_ROLLUP_LOOKBACK_DAYS="90",
                LCM_EMBEDDINGS_ENABLED="0", LCM_FRESH_TAIL_COUNT="6", LCM_LEAF_CHUNK_TOKENS="1500",
            )
            command = [sys.executable, "-B", "-s", str(CELL), str(self.tree), str(scratch), str(number)]
            parameters = self.parameters if kind != "idle" else {**self.parameters, "turns": DEFAULTS["turns"]}
            for name in ("turns", "spacing", "sleep", "nodes"):
                command.extend((f"--{name}", str(parameters[name])))
            if kind == "timeout":
                command.append("--limited")
            elif kind == "idle":
                command.append("--idle")
            child = subprocess.run(command, cwd=self.tree, env=env, capture_output=True, text=True, check=False)
            launch = json.loads((scratch / "launch.json").read_text()) if (scratch / "launch.json").is_file() else {}
            self.meta["children"].append({
                "cycle": number, "kind": kind, **launch, "returncode": child.returncode,
                "traceback": any("Traceback (most recent call last):" in output
                                 for output in (child.stdout, child.stderr)),
            })
            if "lookback" in launch:
                self.meta["lookback"] = launch["lookback"]
            self.write_meta()
            if child.returncode:
                raise RuntimeError(f"{self.meta['arm']} {kind} cycle {number} exited {child.returncode}\n{child.stderr}")
            for table, rows in json.loads((scratch / "rows.json").read_text()).items():
                with (out / f"{table}.jsonl").open("a", encoding="utf-8") as stream:
                    for row in rows:
                        stream.write(json.dumps(row) + "\n")

    def finish(self):
        if self.meta["arm"] == "on":
            self.cycle(self.parameters["cycles"] + 1, kind="timeout")
            if self.meta["lookback"]:
                self.cycle(self.parameters["cycles"] + 2, kind="idle")
        (self.out / "DONE").touch(exist_ok=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--arm", choices=ARMS)
    mode.add_argument("--reading", action="store_true", help="interleave all five arms")
    parser.add_argument("--tree", type=Path, required=True, help="product tree (candidate tree in --reading mode)")
    parser.add_argument("--base-tree", type=Path, help="base product tree in --reading mode")
    parser.add_argument("--out", type=Path, required=True)
    for name, value in DEFAULTS.items():
        parser.add_argument(f"--{name}", type=type(value), default=value)
    args = parser.parse_args(argv)
    parameters = {name: getattr(args, name) for name in DEFAULTS}
    if any(not math.isfinite(value) or value <= 0 for value in parameters.values()):
        parser.error("cycle parameters must be finite and positive")
    if args.reading != (args.base_tree is not None):
        parser.error("--base-tree is required with --reading only")

    try:
        if args.reading:
            empty_output(args.out)
            arms = [
                Arm(name, (args.base_tree if name in BASE else args.tree).resolve(),
                    args.out.resolve() / name, parameters)
                for name in ARMS
            ]
        else:
            arms = [Arm(args.arm, args.tree.resolve(), args.out.resolve(), parameters)]
        for number in range(1, args.cycles + 1):
            # Each round contains each arm once and rotates the starting arm.
            offset = (number - 1) % len(arms)
            for arm in arms[offset:] + arms[:offset]:
                arm.cycle(number)
        for arm in arms:
            arm.finish()
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
