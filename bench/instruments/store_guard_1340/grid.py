#!/usr/bin/env python3
"""Run the #1340 synthetic ownership/progress grid on a supplied tree."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

SCRIPT = Path(__file__).resolve()
BASE = "9209bea90d419c87cc71ef5728e45cc576ca5749"
CELLS = tuple(f"G{number}" for number in range(1, 16))


def isolated_env(root):
    root.mkdir(parents=True, exist_ok=True)
    hermes_home = root / ".hermes"
    hermes_home.mkdir(exist_ok=True)
    return {
        "HOME": str(root), "HERMES_HOME": str(hermes_home), "TMPDIR": str(root),
        "PATH": os.defpath, "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": os.environ.get("PYTHONPATH", ""),
    }


def worker(tree, root, *args):
    env = isolated_env(root)
    result = subprocess.run(
        [sys.executable, "-B", str(SCRIPT), "--tree", str(tree), "--work", str(root), *map(str, args)],
        cwd=root, env=env, text=True, capture_output=True, timeout=180, check=True,
    )
    if result.stderr:
        print(result.stderr, file=sys.stderr, end="")
    return json.loads(result.stdout)


def archived_base(tree, root):
    """Export the pinned base from local Git when no base tree was supplied."""
    root.mkdir()
    with tempfile.TemporaryFile() as archive:
        subprocess.run(["git", "-C", str(tree), "archive", BASE], stdout=archive, check=True)
        archive.seek(0)
        with tarfile.open(fileobj=archive) as source:
            source.extractall(root, filter="data")
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--base-tree", type=Path, help="optional local export of the pinned baseline for G12")
    parser.add_argument("--scratch", type=Path, help="parent directory for isolated synthetic homes")
    parser.add_argument("--work", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--cell", choices=CELLS, help=argparse.SUPPRESS)
    parser.add_argument("--replay", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    tree = args.tree.resolve()
    if not (tree / "engine.py").is_file():
        parser.error("--tree must contain engine.py")
    if args.work:
        from cells import World

        world = World(tree, args.work, worker, args.base_tree)
        result = world.replay(args.replay) if args.replay else world.run(args.cell)
        print(json.dumps(result, sort_keys=True))
        return
    if not args.out:
        parser.error("--out is required")
    if args.scratch is not None:
        args.scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="lcmx-1340-", dir=args.scratch) as temporary:
        root = Path(temporary).resolve()
        base_tree = args.base_tree.resolve() if args.base_tree else archived_base(tree, root / "base")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8") as output:
            for cell in CELLS:
                result = worker(tree, root / cell, "--cell", cell, "--base-tree", base_tree)
                output.write(json.dumps({"cell": cell, **result}, sort_keys=True) + "\n")
                output.flush()


if __name__ == "__main__":
    main()
