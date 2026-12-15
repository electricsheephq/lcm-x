"""Time the canonical frontier and paged rollup builds on synthetic data.

Run this file by path with the tree under test on PYTHONPATH. The runner
can live in a different checkout, so the same driver can measure the base.
"""

import argparse
import importlib.util
import json
import math
import os
import platform
import subprocess
import sys
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True


def _load_tree():
    paths = os.environ.get("PYTHONPATH")
    for path in paths.split(os.pathsep) if paths else sys.path:
        tree = Path(path).resolve()
        if (tree / "rollup_periods.py").is_file() and (tree / "__init__.py").is_file():
            spec = importlib.util.spec_from_file_location(
                "hermes_lcm", tree / "__init__.py", submodule_search_locations=[str(tree)]
            )
            # Register the package without running plugin initialization.
            sys.modules["hermes_lcm"] = importlib.util.module_from_spec(spec)
            sys.path.insert(0, str(tree))
            return tree
    raise SystemExit("put the LCM-X tree under test on PYTHONPATH")


def _tree(node_type, size, target_depth):
    fanout = max(2, math.ceil(size ** (1 / target_depth)))
    nodes = {}
    for node_id in reversed(range(size)):
        first_child = node_id * fanout + 1
        children = tuple(range(first_child, min(first_child + fanout, size)))
        depth = 1 + max((nodes[child].depth for child in children), default=-1)
        nodes[node_id] = node_type(node_id, depth, children)
    return list(reversed(nodes.values()))


def _reducer_fixtures(node_type, size):
    yield "leaf-only", [node_type(node_id, 0) for node_id in range(size)], None
    for depth in (3, 4, 5):
        yield f"nested-depth-{depth}", _tree(node_type, size, depth), None
    nodes = _tree(node_type, size, 4)
    root = nodes[0]
    nodes[0] = node_type(root.node_id, root.depth + 1, (size,))
    yield "nested-closure", nodes, {size: root.source_node_ids}


def _reducer_rows(frontier, node_type, size, runs, trace_memory=True):
    for fixture, nodes, lineage in _reducer_fixtures(node_type, size):
        for run in range(1, runs + 1):
            # Time an untraced call; tracing slows the call several-fold.
            start = time.perf_counter()
            selected = frontier(nodes, source_lineage=lineage)
            elapsed_ms = (time.perf_counter() - start) * 1000
            peak_bytes = None
            if trace_memory:
                tracemalloc.start()
                try:
                    frontier(nodes, source_lineage=lineage)
                    _, peak_bytes = tracemalloc.get_traced_memory()
                finally:
                    tracemalloc.stop()
            yield dict(part="A", fixture=fixture, size=size, run=run, elapsed_ms=elapsed_ms,
                       peak_bytes=peak_bytes, selected_count=len(selected))


def _build_rows(rollup_cell, size, runs):
    for run in range(1, runs + 1):
        with TemporaryDirectory(prefix="frontier-timing-") as work:
            rows, _ = rollup_cell(Path(work) / "rollup.db", old_summaries=size - 2)
        for row in rows:
            for period, elapsed_ms in row["elapsed_ms"].items():
                status = row["answer"]["day_status" if period == "day" else period]
                yield dict(part="B", period=period, size=size, run=run, elapsed_ms=elapsed_ms,
                           read_ms=row["read_ms"][period], status=status)


def _git_value(tree, *args):
    try:
        result = subprocess.run(
            ["git", "--no-optional-locks", *args], cwd=tree, capture_output=True, text=True
        )
    except OSError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def _load_1m():
    try:
        return os.getloadavg()[0]
    except (AttributeError, OSError):
        return None


def _sizes(value):
    try:
        sizes = [int(size) for size in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("sizes must be comma-separated integers") from exc
    if min(sizes) < 1:
        raise argparse.ArgumentTypeError("sizes must be positive")
    return sizes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=_sizes, default="4096,16384,65536")
    parser.add_argument("--runs", type=int, default=4)
    parser.add_argument("--parts", choices=("A", "B", "AB"), default="AB")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trace-memory", action=argparse.BooleanOptionalAction, default=True,
                        help="also run each Part A call once under tracemalloc for its peak memory")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    if "B" in args.parts and min(args.sizes) < 2:
        parser.error("Part B requires at least two summaries")
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        parser.error("--out must be empty")

    tree = _load_tree()
    import hermes_lcm.rollup_periods as rollup_periods
    from hermes_lcm.rollup_periods import CoverageNode, canonical_frontier

    if "B" in args.parts:
        os.environ["LCM_ROLLUP_PAGED_READ_ENABLED"] = "true"
        from bench.instruments.history_card import cells

    tracked_status = _git_value(tree, "status", "--porcelain", "--untracked-files=no")
    meta = dict(
        git_commit=_git_value(tree, "rev-parse", "HEAD"),
        rollup_periods_file=str(Path(rollup_periods.__file__).resolve()),
        trace_memory=args.trace_memory,
        git_tracked_dirty=bool(tracked_status) if tracked_status is not None else None,
        python=platform.python_version(),
        platform=platform.platform(),
        sizes=args.sizes,
        runs=args.runs,
        parts=args.parts,
        started_utc=datetime.now(timezone.utc).isoformat(),
        load_1m_start=_load_1m(),
    )
    with (args.out / "results.jsonl").open("x", encoding="utf-8") as results:
        for size in args.sizes:
            if "A" in args.parts:
                for row in _reducer_rows(canonical_frontier, CoverageNode, size, args.runs, args.trace_memory):
                    results.write(json.dumps(row) + "\n")
            if "B" in args.parts:
                for row in _build_rows(cells.rollup_cell, size, args.runs):
                    results.write(json.dumps(row) + "\n")
    meta.update(ended_utc=datetime.now(timezone.utc).isoformat(), load_1m_end=_load_1m())
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    (args.out / "DONE").touch(exist_ok=False)


if __name__ == "__main__":
    main()
