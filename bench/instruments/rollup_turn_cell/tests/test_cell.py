import json
import os
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from bench.instruments.rollup_turn_cell.cell import sleep_for_call
from bench.instruments.rollup_turn_cell.read import load_arm
from bench.instruments.rollup_turn_cell.run import CELL, main

TREE = Path(__file__).resolve().parents[4]
# Drain after each hook so the worker runs one real pass per turn without clock sleeps.
NO_WAIT_CHILD = """
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(sys.argv[1]).parent))
sys.argv = sys.argv[1:]
import cell

def no_sleep(_seconds):
    pass

cell.sleep_for_call = partial(cell.sleep_for_call, sleep=no_sleep)
cell.time = SimpleNamespace(monotonic=cell.time.monotonic, monotonic_ns=cell.time.monotonic_ns, sleep=no_sleep)
drive = cell.drive

def drive_and_drain(engine, hook, probe, args):
    def turn(**kwargs):
        hook(**kwargs)
        if not engine.drain_rollup_maintenance(10):
            raise RuntimeError("test turn did not drain")
    return drive(engine, turn, probe, args)

cell.drive = drive_and_drain
cell.main()
"""


@pytest.fixture
def no_wait_child(monkeypatch):
    run = subprocess.run

    def launch(command, *args, **kwargs):
        if command[1:4] == ["-B", "-s", str(CELL)]:
            command = [*command[:3], "-c", NO_WAIT_CHILD, *command[3:]]
        return run(command, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", launch)


@pytest.mark.parametrize("timeout", [None, 3.0, 12.0])
def test_standin_sleeps_for_requested_time_if_allowed(timeout):
    sleep = Mock()
    sleep_for_call(3.0, timeout, sleep=sleep)
    sleep.assert_called_once_with(3.0)


def test_standin_times_out_at_its_granted_limit():
    sleep = Mock()
    with pytest.raises(TimeoutError, match="timed out"):
        sleep_for_call(3.0, 0.125, sleep=sleep)
    sleep.assert_called_once_with(0.125)


@pytest.mark.parametrize(("name", "lookback", "tree_variable"), [
    ("off-1", None, None),
    ("on", False, "ROLLUP_CELL_TREE_WITHOUT_LOOKBACK"),
    ("on", True, "ROLLUP_CELL_TREE_WITH_LOOKBACK"),
])
def test_cycle_uses_registered_turn_hook_and_real_compaction(tmp_path, no_wait_child, name, lookback, tree_variable):
    override = os.environ.get(tree_variable) if tree_variable else None
    tree = Path(override) if override else TREE
    if lookback is not None and not override:
        has_lookback = "def _discover_closed_periods(" in (tree / "rollup_builder.py").read_text()
        if has_lookback != lookback:
            pytest.skip(f"checkout has look-back={has_lookback}; set {tree_variable} for the other product tree")
    out = tmp_path / name
    main(["--arm", name, "--tree", str(tree), "--out", str(out), "--cycles", "1",
          "--turns", "10", "--spacing", ".008", "--sleep", ".012", "--nodes", "36"])
    arm = load_arm(out, name)
    assert not arm.error
    assert arm.meta["rollup_builds_per_turn"] == int(name == "on")
    assert len(arm.rows["turns"]) == 10
    assert len(arm.rows["compactions"]) == 1
    assert arm.rows["passes"]
    turn_builds = [row for row in arm.rows["builds"] if row["origin"] == "turn" and row["record"] is not None]
    assert bool(turn_builds) == (name == "on")
    if name == "on":
        assert arm.meta["lookback"] is lookback
        assert all(row["own_ms"] == pytest.approx(row["wall_ms"] - row["builder_ms"])
                   for row in arm.rows["passes"])
        assert sum(row["builds_started"] for row in arm.rows["passes"]) == len(
            [row for row in arm.rows["builds"] if row["record"] is not None or row["calls"]]
        )
        assert any(row["record"]["built"] == "yes" for row in turn_builds)
        assert any(call["timed_out"] for row in arm.limited["builds"] for call in row["calls"])
        assert any(hold["build"] in {row["build"] for row in turn_builds} for hold in arm.rows["holds"])
        assert all("Synthetic historical summary" not in json.dumps(row) for row in arm.rows["builds"])
        if lookback:
            assert any(row["discovery_finished"] is False for row in arm.rows["passes"])
            assert len(arm.idle["turns"]) == 40
            assert arm.idle["compactions"] == []
            after_discovery = [row for row in arm.idle["passes"] if row["discovery_finished"] is True]
            assert len(after_discovery) >= 20
            assert all(row["builds_started"] == row["frontier_reads"] == 0 for row in after_discovery)
        else:
            assert all(row["discovery_finished"] is None for row in arm.rows["passes"])
            assert not (out / "idle").exists()


def test_runner_refuses_nonempty_output(tmp_path):
    sentinel = tmp_path / "existing"
    sentinel.touch()
    with pytest.raises(SystemExit) as exc:
        main(["--arm", "off-1", "--tree", ".", "--out", str(tmp_path)])
    assert exc.value.code == 1
    assert list(tmp_path.iterdir()) == [sentinel]
