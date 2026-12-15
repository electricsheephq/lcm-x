"""Run the offline history card against the current checkout."""

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from functools import partial
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

from bench.instruments.gate_kit.live_rows import rt

SWITCHES = ("recall_exact_rerun_enabled", "rollup_paged_read_enabled")
ARMS = {
    "default": {},
    "all-off": {f"LCM_{name.upper()}": "false" for name in SWITCHES},
    "s2-on": {"LCM_RECALL_EXACT_RERUN_ENABLED": "true", "LCM_ROLLUP_PAGED_READ_ENABLED": "false"},
    "s3-on": {"LCM_RECALL_EXACT_RERUN_ENABLED": "false", "LCM_ROLLUP_PAGED_READ_ENABLED": "true"},
}
SEED = 0  # Fixed fixtures with no random sampling.


def load_cells():
    if "hermes_lcm" not in sys.modules:
        rt.host.install()
        rt.driver.load_tree(rt.REPO)
    return import_module("bench.instruments.history_card.cells")


def run_card(out, arm, runs):
    settings = ARMS[arm]
    with TemporaryDirectory(prefix="history-card-") as work:
        home = Path(work) / "home"
        home.mkdir()
        os.environ.update(HOME=str(home), HERMES_HOME=str(home))
        for key in list(os.environ):
            if key != "HERMES_HOME" and key.startswith(("LCM_", "HERMES_")):
                del os.environ[key]
        os.environ.update(settings)
        cells = load_cells()
        config = cells.LCMConfig.from_env()
        results, stores = [], {"A": [], "B": []}
        cases = (
            ("A", "A", cells.recall_cell),
            ("B", "B-over-limit", cells.rollup_cell),
            ("B", "B-under-limit", partial(cells.rollup_cell, old_summaries=cells.UNDER_LIMIT_OLD_SUMMARIES)),
        )
        for iteration in range(1, runs + 1):
            for cell, fixture, measure in cases:
                rows, counts = measure(Path(work) / f"{fixture}-{iteration}" / "lcm.db")
                results.extend(dict(row, arm=arm, seed=SEED, run=iteration) for row in rows)
                stores[cell].append(dict(counts, run=iteration))
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=rt.REPO, text=True).strip()
        dirty = bool(subprocess.check_output(
            ["git", "--no-optional-locks", "status", "--porcelain"], cwd=rt.REPO, text=True,
        ).strip())

    card = {
        "arm": arm,
        "settings": settings,
        "effective_switches": {name: getattr(config, name) for name in SWITCHES},
        "embedding_stub": cells.StubProvider.provider_id,
        "git_commit": commit,
        "dirty": dirty,
        "counts": {cell: dict(Counter(row["status"] for row in results if row["cell"] == cell)) for cell in stores},
        "store_checks": stores,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.jsonl").write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in results))
    (out / "card.json").write_text(json.dumps(card, indent=2, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=1)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    rt.deny_network()
    run_card(args.out, args.arm, args.runs)


if __name__ == "__main__":
    main()
