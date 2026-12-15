import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from bench.instruments.rollup_turn_cell.cell import sleep_for_call
from bench.instruments.rollup_turn_cell.read import load_arm
from bench.instruments.rollup_turn_cell.run import CELL, host_sha256, main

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

FIXTURE_CHILD = """
import sys
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

cell_path, tree, home, count, mode = sys.argv[1:]
sys.path.insert(0, cell_path)
from cell import HostContext, SESSION, WINDOW, load_plugin, prepare_idle, seed

plugin, _ = load_plugin(Path(tree), Path(home))
from hermes_lcm import rollup_builder, tokens
from hermes_lcm.dag import SummaryNode
from hermes_lcm.rollup_store import RollupStore

context = HostContext()
with patch.object(tokens, "_get_encoder", lambda: None):
    plugin.register(context)
    engine = context._manager._context_engine
    try:
        engine.on_session_start(SESSION, platform="telegram", conversation_id=SESSION, context_length=WINDOW)
        assert engine.drain_rollup_maintenance(10)
        days = seed(engine, SummaryNode, RollupStore, int(count))
        if mode == "idle":
            prepare_idle(engine, rollup_builder, RollupStore, days)
        with closing(RollupStore(engine._dag.db_path)) as store:
            if mode == "idle":
                assert all(store.get_rollup("day", day.isoformat(), SESSION)["status"] == "ready" for day in days)
            else:
                pending = store.connection.execute(
                    "SELECT count(*) FROM lcm_rollup_invalidations WHERE scope = ?", (SESSION,),
                ).fetchone()[0]
                assert pending == 0, f"{pending} pending source events"
                actual = {tuple(row) for row in store.connection.execute(
                    "SELECT period_kind, period_start, status FROM lcm_rollups WHERE scope = ?", (SESSION,),
                )}
                expected = {("day", day.isoformat(), "stale") for day in sorted(days, reverse=True)[:30]}
                assert len(expected) == min(int(count), 30)
                assert actual == expected
    finally:
        engine.shutdown()
"""


def run_fixture(tmp_path, count, mode):
    tree = Path(os.environ.get("ROLLUP_CELL_TREE_WITH_LOOKBACK", TREE))
    home = tmp_path / "home"
    home.mkdir()
    result = subprocess.run(
        [sys.executable, "-B", "-s", "-c", FIXTURE_CHILD, str(CELL.parent),
         str(tree), str(home), str(count), mode],
        cwd=tree,
        env={"HOME": str(home), "HERMES_HOME": str(home), "TMPDIR": str(tmp_path),
             "PYTHONPATH": str(tree), "LCM_EMBEDDINGS_ENABLED": "0"},
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr


def test_seed_large_fixture_has_only_expected_stale_days(tmp_path):
    run_fixture(tmp_path, 600, "seed")


def test_prepare_idle_makes_every_large_fixture_day_ready(tmp_path):
    run_fixture(tmp_path, 600, "idle")


@pytest.mark.parametrize("count", [36, 12])
def test_seed_small_fixture_has_only_expected_stale_days(tmp_path, count):
    run_fixture(tmp_path, count, "seed")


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
    assert arm.meta["host_sha256"] == host_sha256(tree)
    assert all(child["fixture"] == dict(pending_events=0, stale_days=30, other_rows=0)
               for child in arm.meta["children"])
    assert len(arm.rows["turns"]) == 10
    assert len(arm.rows["compactions"]) == 1
    for row in [*arm.rows["compactions"], *arm.limited.get("compactions", [])]:
        assert row["model_calls"] >= 1
        assert row["nodes_published"] >= 1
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


def test_host_hash_includes_relative_names_and_file_contents(tmp_path):
    roots = [tmp_path / tree / "bench/instruments/gate_kit/live_rows" for tree in ("base", "candidate")]
    for root, order in zip(roots, (("a.py", "b.py"), ("b.py", "a.py")), strict=True):
        root.mkdir(parents=True)
        for name in order:
            (root / name).write_bytes(name.encode())
    base = host_sha256(tmp_path / "base")
    second = roots[1]
    cache = second / "__pycache__"
    cache.mkdir()
    (cache / "a.cpython-312.pyc").write_bytes(b"cached bytecode")
    (cache / "ignored.py").write_bytes(b"ignored even with a source extension")
    (second / "b.pyc").write_bytes(b"legacy bytecode")
    assert base == host_sha256(tmp_path / "candidate")
    (second / "b.py").write_bytes(b"changed")
    assert base != host_sha256(tmp_path / "candidate")
    (second / "b.py").write_bytes(b"b.py")
    (second / "b.py").rename(second / "c.py")
    assert base != host_sha256(tmp_path / "candidate")
