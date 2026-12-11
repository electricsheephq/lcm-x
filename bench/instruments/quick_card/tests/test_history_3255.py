import json
import subprocess
import sys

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


def _args(tree, out, *, variant="S", config="prep"):
    return ["--tree", str(tree), "--out", str(out), "--variant", variant, "--config", config,
            "--id-mode", "on", "--cycles", "1"]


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


@pytest.mark.parametrize(("variant", "signature"), [("S", True), ("P", False)])
def test_history_smoke(tmp_path, variant, signature):
    tree, out = history.rt.REPO, tmp_path / "out"
    completed = subprocess.run(
        [sys.executable, "-B", "-m", history.__name__, *_args(tree, out, variant=variant)],
        cwd=tree, capture_output=True, text=True, timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    card = json.loads((out / "history.json").read_text())
    refusals = card["prepared_refusals"]
    assert bool(refusals["signature_chains"]) == signature, refusals
    assert refusals["unpaired_details"] == 0, refusals
    assert card["real_compactions"]
    assert [window["turn"] for window in card["store_windows"]] == [0, 1, 2, 3]
