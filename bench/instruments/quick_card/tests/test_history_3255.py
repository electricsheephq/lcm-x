import json
import subprocess
import sys
from unittest.mock import Mock

import pytest

from bench.instruments.quick_card import history_3255 as history


def test_restart_views():
    view = history.HEAD
    for cycle in (1, 2, 3):
        first, rewritten = history.cycle_views(view, cycle, "S")
        unchanged, replayed = history.cycle_views(view, cycle, "P")
        assert first == unchanged
        assert replayed[:len(view)] == rewritten[:len(view)] == view
        (changed,) = [i for i, (s, p) in enumerate(zip(rewritten, replayed, strict=True)) if s != p]
        assert replayed[changed] == first[changed]
        assert replayed[changed]["message_uid"] == f"r{cycle}"
        assert replayed[changed]["role"] == "tool"
        assert rewritten[changed] == dict(replayed[changed], content=f"r{cycle} rewritten by host" + " pear" * 10)
        omitted = first[changed + 2]
        assert omitted["role"] == "assistant" and "tool_calls" not in omitted
        assert replayed[:-2] == first[:changed + 2] + first[changed + 3:]
        assert len({row["message_uid"] for row in replayed}) == len(replayed)
        view = rewritten


def _args(tree, out, *, variant="S", config="prep", mode="on", cycles=1):
    return ["--tree", str(tree), "--out", str(out), "--variant", variant, "--config", config,
            "--id-mode", mode, "--cycles", str(cycles)]


@pytest.mark.parametrize(("inside", "config", "message"), [
    (True, "prep", "--out must be outside --tree"),
    (False, "unknown", "invalid choice"),
])
def test_argument_errors(tmp_path, capsys, inside, config, message):
    tree = tmp_path / "tree"
    out = (tree if inside else tmp_path) / "out"
    with pytest.raises(SystemExit, match="2"):
        history.main(_args(tree, out, config=config))
    assert message in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize(("variant", "mode", "cycles", "signature"), [
    ("S", "on", 1, True), ("P", "on", 1, False), ("S", "shadow", 2, True),
])
def test_history_smoke(tmp_path, variant, mode, cycles, signature):
    tree, out = history.rt.REPO, tmp_path / "out"
    completed = subprocess.run(
        [sys.executable, "-B", "-m", history.__name__, *_args(tree, out, variant=variant, mode=mode, cycles=cycles)],
        cwd=tree, capture_output=True, text=True, timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    card = json.loads((out / "history.json").read_text())
    refusals = card["prepared_refusals"]
    assert bool(refusals["signature_chains"]) == signature, refusals
    assert refusals["unpaired_details"] == 0, refusals
    assert card["real_compactions"]
    assert [window["turn"] for window in card["store_windows"]] == ([0, 1, 2, 3] if cycles == 1 else [0, 1, 2, 3, 0, 4, 5, 6])
    summary = card["reach_summary"]
    first_max = next(window for window in card["store_windows"] if window["out_of_reach"] == summary["max"])
    assert summary["max_basis"] == first_max["basis"]


def test_history_voids_reach_with_one_composite_window(tmp_path):
    tree, out = history.rt.REPO, tmp_path / "out"
    script = """
import sys
from unittest.mock import patch
from bench.instruments.quick_card import history_3255 as history

good = {"out_of_reach": 2, "basis": "summary headers"}
with patch.object(history.reach, "measure", side_effect=[good, {"composite_rows": 2}, good, good]):
    history.main(sys.argv[1:])
"""
    completed = subprocess.run(
        [sys.executable, "-B", "-c", script, *_args(tree, out)],
        cwd=tree, capture_output=True, text=True, timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    card = json.loads((out / "history.json").read_text())
    assert card["reach_summary"] == {"void_windows": 1, "composite_rows": 2}
    assert card["store_windows"][1] == {"cycle": 1, "turn": 1, "composite_rows": 2}
    assert card["real_compactions"]


def test_summary_call_without_store_or_sweep_counts_as_pass():
    calls = []
    engine = Mock(threshold_tokens=100)
    engine._dag._conn.execute.return_value.fetchone.return_value = (None,)
    engine.compress.side_effect = lambda *_args, **_kwargs: calls.append("MainThread")
    leaf_prep = Mock()
    leaf_prep.status.return_value = {"promoted": 0}
    leaf_prep.ready_chain.return_value = []
    _, ran_pass, stored, sample = history._turn(engine, [], leaf_prep, calls, Mock(refusal_lines=[]))
    assert ran_pass and not stored and sample["summary_calls"] == 1
