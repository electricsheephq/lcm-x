"""Track S deep-compaction checks using synthetic material and offline routes."""
from collections import Counter
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest
from test_track_s_views import seed_env as v3_seed_fixture, views

from s2.s2lib import arms

seed_env = v3_seed_fixture

ARMS = {
    "d0": (0, 4, 50000),
    "d1": (1, 4, 11000),
    "d2": (2, 4, 2500),
}
LEAF_CHUNK = 12_000
LEAF_TARGET = LEAF_CHUNK // 12


@pytest.mark.parametrize("suffix", ARMS)
def test_deep_arm(suffix):
    depth, fanin, prefix_target = ARMS[suffix]
    name = f"LCMX-deep-{suffix}"
    plain, opened = arms.resolve(name), arms.resolve(f"{name}-open")
    assert plain["env"] == {
        **arms.resolve(arms.PAIRED_ARM)["env"],
        "LCM_INCREMENTAL_MAX_DEPTH": str(depth),
        "LCM_CONDENSATION_FANIN": str(fanin),
        "LCM_SUMMARY_PREFIX_TARGET_TOKENS": str(prefix_target),
        "LCM_FOREGROUND_SOFT_SECONDS": "900",
        "LCM_LEAF_CHUNK_TOKENS": str(LEAF_CHUNK),
        "LCM_LEAF_TARGET_MIN_TOKENS": str(LEAF_TARGET),
        "LCM_LEAF_TARGET_MAX_TOKENS": str(LEAF_TARGET),
    }
    assert opened["base"] == name and opened["open"] and opened["env"] == plain["env"]
    assert all(text in plain["note"] for text in ("12:1", f"fan-in {fanin}", "test-design"))
    assert ("pressure arm" in plain["note"]) == (name in arms.PRESSURE_ARMS)


def test_d3_is_dropped_and_d2_is_the_pressure_arm():
    assert "LCMX-deep-d3" not in arms.PAIRED_ARMS and arms.PRESSURE_ARMS == ("LCMX-deep-d2",)


def test_obsolete_d1f4_arm_is_removed():
    assert "LCMX-deep-d1f4" not in arms.PAIRED_ARMS


def test_deep_extra_env(monkeypatch):
    monkeypatch.setenv("S2_DEEP_EXTRA_ENV", '{"LCM_SUMMARY_PROMPT_VERSION": "2"}')
    assert arms.resolve("LCMX-deep-d1-open")["env"]["LCM_SUMMARY_PROMPT_VERSION"] == "2"
    assert "LCM_SUMMARY_PROMPT_VERSION" not in arms.resolve(arms.PAIRED_ARM)["env"]


@pytest.mark.parametrize("value", ['{"PATH": "fixture"}', '["LCM_TEST"]', "{"])
def test_deep_extra_env_refuses_invalid_input(monkeypatch, value):
    monkeypatch.setenv("S2_DEEP_EXTRA_ENV", value)
    with pytest.raises(SystemExit, match="S2_DEEP_EXTRA_ENV"):
        arms.resolve("LCMX-deep-d1")


@pytest.mark.parametrize("with_controls", [True, False])
def test_paired_arm_command_and_report(tmp_path, monkeypatch, seed_env, with_controls):
    name = "LCMX-deep-d1"
    out = tmp_path / "out"
    guidance = tmp_path / "fixture.md"
    guidance.write_text("Use the fixture index.")
    seen = []

    def replay(cmd, **kwargs):
        seen.extend(cmd)
        assert json.loads(kwargs["input"]) == {f"{name}-open@trial": "Use the fixture index."}
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setenv("TRACK_S_MATERIAL", seed_env["TRACK_S_MATERIAL"])
    monkeypatch.setattr(views.subprocess, "run", replay)
    flags = [] if with_controls else ["--no-controls"]
    assert views.main(["--seed", "1", "--out", str(out), "--lane", "fake", "--reader", "fake",
                       "--arm", name, "--guidance-file", f"trial={guidance}", *flags]) == 1
    assert seen[seen.index("--arm") + 1] == name
    assert seen[seen.index("--checkpoints") + 1] == "176,304"
    assert ("--no-controls" in seen) == (not with_controls)
    report = views.load(out / "views.json")
    expected = (*(("C0", "C1") if with_controls else ()), name, f"{name}-open@trial")
    assert all(tuple(cp["views"]) == expected for cp in report["checkpoints"].values())
    assert f"176 {name}-open@trial" in (out / "views.md").read_text()


@pytest.mark.parametrize(("spec", "model", "effort", "used"), [
    ("codex:fixture-model", "fixture-model", "low", "medium"),
    ("codex:fixture-model:high", "fixture-model", "high", "high"),
    ("claude:fixture-model", "fixture-model", None, None),
])
def test_summary_route_runs_stubbed_subprocess(tmp_path, monkeypatch, spec, model, effort, used):
    """An effort written in the route wins over the request's; without one the request's effort is used."""
    from s2.s2lib import c1_budget, seam

    monkeypatch.setenv("TRACK_S_OUT", str(tmp_path))
    seen = []

    def stub(cmd, **kwargs):
        seen.append((cmd, kwargs["timeout"]))
        if effort:
            Path(cmd[cmd.index("--output-last-message") + 1]).write_text("fixture summary")
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return SimpleNamespace(returncode=0, stdout='{"result": "fixture summary"}', stderr="")

    monkeypatch.setattr(c1_budget, "run", stub)
    monkeypatch.setattr(subprocess, "run", stub)
    if effort is None:
        monkeypatch.syspath_prepend(str(seam.HARNESS))
        from lanes import claude

        saved_model, saved_timeout = claude.MODEL, claude.CALL_TIMEOUT_S
        monkeypatch.setattr(claude, "_oauth_token", lambda: "fixture")
        monkeypatch.setattr(claude, "MANAGED_CONFIG_PATHS", (
            tmp_path / "managed-claude", tmp_path / "managed-claude.plist",
        ))
        base = tmp_path / "call-base"
        base.mkdir()
        monkeypatch.setenv("TRACK_S_CLAUDE_CWD_BASE", str(base))

        # Model a base outside the host's .claude ancestry while keeping the fixture in pytest scratch.
        is_dir = Path.is_dir

        def fixture_is_dir(path):
            if path.name == ".claude" and path.parent in tmp_path.parents:
                return False
            return is_dir(path)

        monkeypatch.setattr(Path, "is_dir", fixture_is_dir)
    kind = spec.split(":")[0]
    assert seam.lane_route(spec) == dict(kind=kind, model=model, effort=effort)
    seam.set_lane(spec, tmp_path / "lane")
    assert seam.call_llm(messages=[{"role": "user", "content": "fixture"}], timeout=11,
                         reasoning_config={"effort": "medium"}).choices[0].message.content == "fixture summary"
    cmd, timeout = seen.pop()
    assert timeout == 11
    if effort:
        assert cmd[cmd.index("-m") + 1] == model and f"model_reasoning_effort={used}" in cmd
    else:
        assert cmd[cmd.index("--model") + 1] == model
        assert (claude.MODEL, claude.CALL_TIMEOUT_S) == (saved_model, saved_timeout)


@pytest.mark.parametrize("spec", ["unknown:model", "codex:model:max", "claude:model:low", "codex:"])
def test_summary_route_refuses_unknown_form(spec):
    from s2.s2lib import seam

    with pytest.raises(ValueError, match="summary lane"):
        seam.lane_route(spec)


@pytest.mark.parametrize("spec", ["codex:fixture-model:medium", "claude:fixture-model"])
def test_views_accepts_summary_route(tmp_path, monkeypatch, seed_env, spec):
    out = tmp_path / "out"
    monkeypatch.setenv("TRACK_S_MATERIAL", seed_env["TRACK_S_MATERIAL"])

    def replay(cmd, **_kwargs):
        assert cmd[cmd.index("--lane") + 1] == spec
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(views.subprocess, "run", replay)
    assert views.main(["--seed", "1", "--out", str(out), "--lane", spec, "--reader", "sol-low"]) == 1
    kind, model, *effort = spec.split(":")
    assert views.load(out / "views.json")["summary_route"] == dict(
        kind=kind, model=model, effort=effort[0] if effort else None)


@pytest.mark.parametrize("bad_reader", [None, "reader-scratch", "second-pass-reader-scratch"])
def test_second_pass_reader_pin_and_scratch(tmp_path, monkeypatch, seed_env, bad_reader):
    from test_eval2_harness import TRACK

    script = r"""
import json
import os
import re
import runpy
import sys
from pathlib import Path
import signal
from types import SimpleNamespace

runner, bad_reader, *args = sys.argv[1:]
sys.path.insert(0, str(Path(runner).parent))
from s2lib import c1_budget

def stub(cmd, *, cwd, stdin, **_kwargs):
    scratch = cwd.parent.parent.name
    effort = {"reader-scratch": "low", "second-pass-reader-scratch": "medium"}[scratch]
    assert f"model_reasoning_effort={effort}" in cmd
    prompt = stdin.read()
    answer = "I don't know."
    if scratch == "second-pass-reader-scratch":
        answers = {"answer": answer}
    else:
        answers = dict.fromkeys(re.findall(r"^(S1-[^:\s]+): ", prompt, re.M), answer)
    Path(cmd[cmd.index("--output-last-message") + 1]).write_text(json.dumps(answers))
    actual = "high" if scratch == bad_reader else effort
    return SimpleNamespace(returncode=0, stdout="", stderr=f"model: gpt-6.1-sol\nreasoning effort: {actual}\n")

c1_budget.run = stub
sys.argv = [runner, *args]
driver = runpy.run_path(runner)["main"]
namespace = driver.__globals__
batches_for = namespace["batches_for"]
def one_probe(*args):
    batch = batches_for(*args)[0]
    return [dict(batch, probes=batch["probes"][:1])]
namespace["batches_for"] = one_probe
raise SystemExit(driver())
"""
    out = tmp_path / "out"
    result = subprocess.run(
        [sys.executable, "-B", "-c", script, str(TRACK / "s2/run_s_lcmx.py"), bad_reader or "",
         "--paired-views", "--no-controls", "--arm", arms.PAIRED_ARM, "--seed", "1",
         "--checkpoints", "176,304", "--batches", "1", "--lane", "fake", "--reader", "sol-low"],
        env=dict(seed_env, TRACK_S_OUT=str(out), S2_READER_EFFORT="low", S2_SECOND_PASS_READER_EFFORT="medium"),
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == bool(bad_reader), result.stdout + result.stderr
    run = out / "lcmx-runs" / arms.PAIRED_ARM / "seed-1/1"
    summary = views.load(run / "summary.json")
    assert summary["summary_route"] == dict(kind="fake", model="FAKE", effort=None)
    readbacks = summary["reader_readbacks"]["304"]
    assert set(readbacks) == {arms.PAIRED_ARM, views.OPEN}
    for scratch, cp in (("reader-scratch", run / "cp-304"),
                        ("second-pass-reader-scratch", run / "views" / views.OPEN / "cp-304")):
        effort = "low" if scratch == "reader-scratch" else "medium"
        checkpoint = views.load(cp / "summary.json")
        if scratch != "reader-scratch" and bad_reader == "reader-scratch":
            # A failed plain read produces no eligible abstentions for the second reader.
            assert checkpoint["reader_readback"]["effort"] is None
            continue
        assert checkpoint["reader_readback"]["effort"] == ("high" if scratch == bad_reader else effort)
        assert checkpoint["reader_readback"].get("pin_ok", True) == (scratch != bad_reader)
        assert (run / scratch).is_dir()


def test_second_pass_effort_inherits_and_refuses_invalid_value(tmp_path, monkeypatch):
    from s2.s2lib.reader import SolLowReader

    monkeypatch.setenv("S2_READER_EFFORT", "medium")
    monkeypatch.delenv("S2_SECOND_PASS_READER_EFFORT", raising=False)
    assert SolLowReader(tmp_path, second_pass=True).EFFORT == "medium"
    monkeypatch.setenv("S2_SECOND_PASS_READER_EFFORT", "high")
    with pytest.raises(SystemExit, match="S2_SECOND_PASS_READER_EFFORT"):
        SolLowReader(tmp_path, second_pass=True)


def test_frozen_coverage_verifies_source_and_visible_ancestry(tmp_path, monkeypatch):
    from test_eval2_harness import TRACK, module

    runner = module(TRACK / "s2/run_s_lcmx.py", monkeypatch, tmp_path)
    db = tmp_path / "store.db"
    sources = [
        dict(id="R0", role="user", tool_call_id=None, content="Current name: Blue-Atlas."),
        dict(id="R1", role="user", tool_call_id=None, content="Current name: Red-Cedar."),
        dict(id="R2", role="user", tool_call_id=None, content="Current name: Green-Fjord."),
        dict(id="R3", role="user", tool_call_id=None, content="Current name: Gold-Beacon."),
    ]
    facts = [dict(id=f"F{i}", **{"class": "name"}, row_index=i, row_id=row["id"],
                  row_role=row["role"], value=row["content"].split(": ")[1].rstrip("."))
             for i, row in enumerate(sources)]
    with sqlite3.connect(db) as conn:
        conn.executescript("""
            CREATE TABLE messages (store_id, session_id, role, content, tool_call_id);
            CREATE TABLE summary_nodes (
                node_id, session_id, depth, source_type, source_ids, token_count, source_token_count, summary);
        """)
        conn.executemany("INSERT INTO messages VALUES (?, 'fixture', ?, ?, ?)",
                         [(i + 11, row["role"], row["content"], row["tool_call_id"]) for i, row in enumerate(sources)])
        conn.executemany("INSERT INTO summary_nodes VALUES (?, 'fixture', ?, ?, ?, ?, ?, ?)", [
            (1, 0, "messages", "[11, 12]", 100, 500, "BLUE ATLAS; RED CEDAR."),
            (2, 0, "messages", "[13]", 100, 500, "Green-Fjord."),
            (3, 1, "nodes", "[1, 2]", 110, 201, "GREEN FJORD."),
            (4, 0, "messages", "[]", 100, 500, "RED CEDAR."),
        ])
    contents = "[Session Arc Summary (d1, node 3)]\nGREEN FJORD.\n[Expand for details: fixture]"
    view = [dict(role="user", content=contents + "\n\n---\n\n"
                 "[Recent Summary (d0, node 4)]\nRED CEDAR.\n[Expand for details: fixture]"),
            sources[3]]
    snap = dict(row=3, view=view, db=db, home=tmp_path, sids=("fixture",))
    run = SimpleNamespace(system="", rows=sources)
    coverage, frozen = runner.frozen_coverage(run, snap, facts)
    items = {f["id"]: f for f in coverage["facts"]}
    assert coverage["nodes"][0]["parent"] == 3
    assert {node["node_id"] for node in frozen["nodes"]} == {1, 2, 3, 4}
    assert [items[f"F{i}"]["source_store_id"] for i in range(4)] == [11, 12, 13, 14]
    assert items["F0"]["leaf"] == {"node_id": 1, "depth": 0}
    assert items["F0"]["frontier"] == {"node_id": 3, "depth": 1}
    assert items["F0"]["gold_in_leaf"] and not items["F0"]["gold_in_frontier"]
    assert not items["F0"]["gold_in_summary_view"] and not items["F0"]["raw"]
    assert items["F1"]["gold_in_summary_view"] and not items["F1"]["gold_in_frontier"]
    assert items["F2"]["gold_in_frontier"]
    assert items["F3"]["raw"] and items["F3"]["gold_in_view"] and items["F3"]["leaf"] is None
    with pytest.raises(ValueError, match="transcript row"):
        runner.frozen_coverage(run, snap, [dict(facts[0], row_index=1)])


def test_loss_table_counts_only_scored_and_comparable_facts():
    facts = [dict(id=str(n), **{"class": "name"}, gold_in_summary_view=n == 2, raw=n == 3) for n in range(5)]
    counts = views.loss_table(facts, {"0": True, "1": False, "2": False, "3": False}, {"0": False, "4": False})
    # Without right values or scorer classes every miss counts as a wrong value.
    assert counts == {"name": dict(absent=1, present_not_answered=2, answered=1, recovered_by_tool_view=1,
                                   wrong_value=3, abstained=0, right_value_incomplete=0)}


def test_compression_statistics_use_individual_node_ratios():
    assert views.compression_stats([(60, 12), (160, 16), (150, 10), (100, 5)]) == dict(
        count=4, ratio_median=12.5, ratio_min=5, ratio_max=20, node_tokens_median=11)
    assert views.compression_by_depth([
        dict(node_id=1, depth=0, token_count=12, source_token_count=100, source_ids=[12]),
        dict(node_id=2, depth=0, token_count=16, source_token_count=110, source_ids=[13]),
        dict(node_id=3, depth=1, token_count=10, source_token_count=29, source_ids=[1, 2]),
        dict(node_id=4, depth=0, token_count=10, source_token_count=100, source_ids=[14]),
        dict(node_id=5, depth=0, token_count=5, source_token_count=110, source_ids=[15]),
        dict(node_id=6, depth=1, token_count=8, source_token_count=None, source_ids=[4, 5]),
    ]) == {"1": dict(merges=[dict(node_id=3, input_tokens=28, output_tokens=10, children=2,
                                  budget_tokens=1000, budget_fill=10 / 1000),
                            dict(node_id=6, input_tokens=15, output_tokens=8, children=2,
                                 budget_tokens=1000, budget_fill=8 / 1000)],
                    input_tokens=43, output_tokens=18, ratio=43 / 18,
                    count=2, ratio_median=(2.8 + 1.875) / 2, ratio_min=1.875,
                    ratio_max=2.8, node_tokens_median=9, children_counts=[2],
                    budget_fill_median=pytest.approx(9 / 1000))}


def test_merge_budget_fill_follows_the_product_budget():
    groups = views.compression_by_depth([
        dict(node_id=1, depth=0, token_count=1500, source_token_count=12000, source_ids=[1]),
        dict(node_id=2, depth=0, token_count=1500, source_token_count=12000, source_ids=[2]),
        dict(node_id=3, depth=0, token_count=1500, source_token_count=12000, source_ids=[3]),
        dict(node_id=4, depth=0, token_count=1500, source_token_count=12000, source_ids=[4]),
        dict(node_id=5, depth=1, token_count=2640, source_token_count=6000, source_ids=[1, 2, 3, 4]),
    ])
    merge = groups["1"]["merges"][0]
    assert (merge["children"], merge["budget_tokens"]) == (4, 2400)
    assert merge["budget_fill"] == pytest.approx(1.1) and groups["1"]["children_counts"] == [4]


@pytest.mark.parametrize("contents", [
    "{",
    '{"leaf": {"ratio_median": "large"}, "merge": {}}',
    '{"leaf": {}, "merge": {"1": {"node_tokens_median": true}}}',
    '{"leaf": {}, "merge": {"1": {"ratio_median": NaN}}}',
])
def test_reference_compression_refuses_invalid_file(tmp_path, capsys, contents):
    reference = tmp_path / "reference.json"
    reference.write_text(contents)
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as exc:
        views.main(["--seed", "1", "--out", str(out), "--lane", "fake", "--reader", "fake",
                    "--reference-compression", str(reference)])
    assert exc.value.code == 2
    assert "--reference-compression: " in capsys.readouterr().err
    assert not out.exists()


def allocated_bytes(root):
    total = 0
    for directory, _, filenames in os.walk(root):
        total += os.stat(directory).st_blocks * 512
        for name in filenames:
            try:
                total += os.lstat(os.path.join(directory, name)).st_blocks * 512
            except FileNotFoundError:
                continue  # SQLite may have just removed a temporary WAL.
    return total


def timed_replay(cmd, env, scratch, name):
    start, peak = time.monotonic(), 0
    log = scratch / "replay.log"
    with log.open("w") as stream, subprocess.Popen(
        cmd, env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True
    ) as proc:
        while True:
            try:
                proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                if time.monotonic() - start >= 280:
                    os.killpg(proc.pid, signal.SIGKILL)
                    raise
            peak = max(peak, allocated_bytes(scratch))
            if proc.returncode is not None:
                break
    print(f"{name}: replay {time.monotonic() - start:.2f} s, peak allocated scratch {peak / 2**20:.1f} MiB",
          flush=True)
    return subprocess.CompletedProcess(cmd, proc.returncode, log.read_text(), "")


@pytest.mark.parametrize("suffix", ARMS)
def test_deep_paired_oracle_replay(tmp_path, seed_env, suffix):
    from test_eval2_harness import TRACK

    arm = f"LCMX-deep-{suffix}"
    flags = [] if suffix == "d0" else ["--no-controls"]
    open_name = f"{arm}-open"
    if suffix == "d1":
        guidance = tmp_path / "fixture.md"
        guidance.write_text("Use the fixture index.")
        flags += ["--guidance-file", f"trial={guidance}"]
        open_name += "@trial"
    if suffix == "d2":
        reference = {"leaf": {"ratio_median": 9.25},
                     "merge": {"1": {"ratio_median": 3.75, "node_tokens_median": 3456}}}
        reference_path = tmp_path / "reference.json"
        reference_path.write_text(json.dumps(reference))
        flags += ["--reference-compression", str(reference_path)]
    out = tmp_path / "out"
    result = timed_replay(
        [sys.executable, "-B", str(TRACK / "run_views.py"), "--seed", "1", "--out", str(out), "--lane", "fake",
         "--reader", "oracle", "--arm", arm, *flags],
        dict(seed_env, S2_FAKE_SUMMARY_FILL="1", S2_DEEP_EXTRA_ENV='{"LCM_SUMMARY_PROMPT_VERSION": "1"}'),
        tmp_path, suffix,
    )
    assert result.returncode == 0, result.stdout[-5000:] + result.stderr[-5000:]
    run = out / "lcmx-runs" / arm / "seed-1/views"
    summary = views.load(run / "summary.json")
    assert summary["arm"]["env"]["LCM_SUMMARY_PROMPT_VERSION"] == "1"
    assert summary["effective_lcm_env"]["LCM_SUMMARY_PROMPT_VERSION"] == "1"
    config = views.load(run / "config.json")
    assert config["condensation_fanin"] == ARMS[suffix][1]
    assert config["leaf_chunk_tokens"] == LEAF_CHUNK
    target = config["leaf_target_max_tokens"]
    assert target == LEAF_TARGET and target >= 1_000
    assert config["leaf_target_min_tokens"] <= target
    report = views.load(out / "views.json")
    assert report["arm"] == arm and report["summary_route"] == dict(kind="fake", model="FAKE", effort=None)
    assert tuple(report["checkpoints"]) == ("176", "304")
    assert report["checkpoints"]["304"]["max_depth"] == ARMS[suffix][0]
    if suffix == "d1":
        nodes = views.load(run / "cp-304/coverage.json")["nodes"]
        assert any(node["depth"] == 1 and len(node["source_ids"]) == 4 for node in nodes)
    material = Path(seed_env["TRACK_S_MATERIAL"]) / "seed-1"
    facts = {f["id"]: f for f in views.load(material / "facts.json")}
    for row, checkpoint in report["checkpoints"].items():
        cp = run / f"cp-{row}"
        assert set(checkpoint["views"]) == ({arm, open_name, "C0", "C1"} if suffix == "d0" else {arm, open_name})
        assert all(cell["status"] == "OK" for cell in checkpoint["views"].values())
        frozen = views.load(cp / "frozen-summaries.json")
        text_by_id = {node["node_id"]: views.normalize(node["summary"]) for node in frozen["nodes"]}
        coverage = views.load(cp / "coverage.json")
        assert coverage == views.load(run / "views" / open_name / f"cp-{row}" / "coverage.json")
        nodes = coverage["nodes"]
        assert checkpoint["node_count_by_depth"] == dict(Counter(str(node["depth"]) for node in nodes))
        leaf_count = checkpoint["node_count_by_depth"].get("0", 0)
        assert checkpoint["leaf_compression"]["count"] == leaf_count
        if leaf_count:
            stats = checkpoint["leaf_compression"]
            assert 0 < stats["ratio_min"] <= stats["ratio_median"] <= stats["ratio_max"]
        for depth, stats in checkpoint["compression_by_depth"].items():
            assert stats["count"] == checkpoint["node_count_by_depth"][depth]
            assert stats["ratio_min"] <= stats["ratio_median"] <= stats["ratio_max"]
            assert stats["node_tokens_median"] > 0
        merges = [merge for group in checkpoint["compression_by_depth"].values() for merge in group["merges"]]
        assert {merge["node_id"] for merge in merges} == {n["node_id"] for n in nodes if n["depth"] >= 1}
        assert all(merge["input_tokens"] >= merge["output_tokens"] for merge in merges)
        records = coverage["facts"]
        assert Counter(f["id"] for f in records) == dict.fromkeys(facts, 1)
        assert all(isinstance(f["source_store_id"], int) for f in records)
        visible = [text_by_id[n] for n in coverage["frontier_node_ids"]]
        for rec in records:
            gold = views.normalize(facts[rec["id"]]["value"].split(" because ", 1)[0])
            assert rec["gold_in_summary_view"] == any(gold in text for text in visible)
        for name, classes in checkpoint["loss_by_view"].items():
            for cls, counts in classes.items():
                assert sum(counts[k] for k in ("absent", "present_not_answered", "answered")) == (
                    checkpoint["views"][name]["by_class"][cls]["scored"])
            assert sum(c["answered"] for c in classes.values()) == checkpoint["views"][name]["total"]["correct"]
        assert sum(c["absent"] for c in checkpoint["loss_by_view"][arm].values()) == sum(
            not rec["gold_in_summary_view"] and not rec["raw"] for rec in records)
        assert set(checkpoint["loss_by_covering_depth"]) == set(checkpoint["fact_outcomes"]) == {arm, open_name}
        for name, depths in checkpoint["loss_by_covering_depth"].items():
            outcomes = checkpoint["fact_outcomes"][name]
            assert Counter(row["id"] for row in outcomes) == dict.fromkeys(facts, 1)
            assert sum(c["answered"] for c in depths.values()) == sum(row["answered"] is True for row in outcomes)
            assert sum(c["answered"] for c in depths.values()) == checkpoint["views"][name]["total"]["correct"]
            assert Counter(row["covering_depth"] for row in outcomes) == Counter(
                views.covering_depth(rec) for rec in records)
            assert all((row["miss"] is None) == (row["answered"] is not False) for row in outcomes)
    markdown = (out / "views.md").read_text()
    assert "Recovered by the tool view" in markdown and "Compression per merge" in markdown and "Nodes by depth" in markdown
    assert markdown.count("### Leaf and merge compression") == 2
    assert markdown.count("### Survival by covering depth") == 2 and views.DEEP_ARM_NOTE in markdown
    assert (views.PRESSURE_ARM_NOTE in markdown) == (suffix == "d2")
    if suffix == "d2":
        assert report["reference_compression"] == reference
        assert markdown.count("Ratio median (reference store)") == 2
        assert "9.25" in markdown and "3.75 | 3456" in markdown
    else:
        assert "reference_compression" not in report and "reference store" not in markdown


def test_fake_summary_fill_preserves_fact_lines_and_legacy_bytes(monkeypatch):
    from s2.s2lib.fakes import SummaryLane

    system = 'Reply in <lcm-summary nonce="abc123">.'
    facts = ["[S1-F00-2; fixture item-1] Current path: src/atlas/settings.toml.",
             "[S1-F06-1-OLD; fixture item-2] Initial choice: obsolete."]
    inputs = ["Junk prefix without newline " + facts[0] + "\nIgnored filler.", facts[1] + "\n" + facts[0]]
    monkeypatch.delenv("S2_FAKE_SUMMARY_FILL", raising=False)
    assert SummaryLane().call(system, inputs, 500).text == (
        '<lcm-summary nonce="abc123">\nOffline fixture replay preserves the chronological session and its pending '
        "request. This is a model-free wiring summary.\nExpand for details about: the fixture replay.\n</lcm-summary>"
    )
    monkeypatch.setenv("S2_FAKE_SUMMARY_FILL", "1")
    filled = SummaryLane().call(system, inputs, 500)
    body = filled.text.partition("\n")[2].rsplit("\n", 1)[0]
    assert 1480 <= len(body) <= 1520
    assert all(body.count(line) == 1 for line in facts)
    assert body.endswith("Expand for details about: the fixture replay.")
    assert SummaryLane().call(system, inputs, 500).text == filled.text


def test_loss_table_splits_every_miss_three_ways():
    facts = [dict(id=pid, **{"class": "c"}, gold_in_summary_view=present, raw=False)
             for pid, present in (("A", True), ("B", True), ("C", False), ("D", True))]
    scored = dict(A=True, B=False, C=False, D=False)
    right = dict(A=True, B=True, C=False, D=False)
    classes = dict(A="CORRECT", B="HALLUCINATE", C="ABSTAIN", D="HALLUCINATE")
    [cell] = views.loss_table(facts, scored, right=right, classes=classes).values()
    assert (cell["right_value_incomplete"], cell["abstained"], cell["wrong_value"]) == (1, 1, 1)
    assert cell["wrong_value"] + cell["abstained"] + cell["right_value_incomplete"] == \
        cell["absent"] + cell["present_not_answered"] == 3
    assert views.miss_kind("Z") == "wrong_value"


def test_frozen_coverage_raw_presence_uses_normalized_gold(tmp_path, monkeypatch):
    """A fact counts as raw only when its normalised value is in a raw row of the view."""
    from test_eval2_harness import TRACK, module

    runner = module(TRACK / "s2/run_s_lcmx.py", monkeypatch, tmp_path)
    db = tmp_path / "store.db"
    sources = [dict(id="R0", role="user", tool_call_id=None, content="Current name: Blue-Atlas."),
               dict(id="R1", role="tool", tool_call_id="call-1", content="Current name: Red-Cedar.")]
    facts = [dict(id=f"F{i}", **{"class": "name"}, row_index=i, row_id=row["id"], row_role=row["role"],
                  value=row["content"].split(": ")[1].rstrip(".")) for i, row in enumerate(sources)]
    with sqlite3.connect(db) as conn:
        conn.executescript("""
            CREATE TABLE messages (store_id, session_id, role, content, tool_call_id);
            CREATE TABLE summary_nodes (
                node_id, session_id, depth, source_type, source_ids, token_count, source_token_count, summary);
        """)
        conn.executemany("INSERT INTO messages VALUES (?, 'fixture', ?, ?, ?)",
                         [(i + 11, row["role"], row["content"], row["tool_call_id"]) for i, row in enumerate(sources)])
    # The view keeps R0 reworded (same value, other case) and only a stub of the tool reply with the same call id.
    view = [dict(role="user", content="current name: BLUE ATLAS"),
            dict(role="tool", tool_call_id="call-1", content="[large output stubbed]")]
    snap = dict(row=1, view=view, db=db, home=tmp_path, sids=("fixture",))
    coverage, _frozen = runner.frozen_coverage(SimpleNamespace(system="", rows=sources), snap, facts)
    items = {f["id"]: f for f in coverage["facts"]}
    assert items["F0"]["raw"] and not items["F1"]["raw"]


def _loss_fixture(tmp_path, coverage):
    run = tmp_path / "run"
    (run / "cp-304").mkdir(parents=True)
    (run / "cp-304" / "coverage.json").write_text(json.dumps(coverage))
    return run


def test_checkpoint_loss_reports_facts_by_frontier_depth(tmp_path):
    nodes = [dict(node_id=1, depth=0, source_ids=[11], token_count=10, source_token_count=40),
             dict(node_id=2, depth=0, source_ids=[12], token_count=10, source_token_count=40),
             dict(node_id=3, depth=1, source_ids=[1, 2], token_count=5, source_token_count=20)]
    facts = [dict(id="A", **{"class": "c"}, frontier=dict(node_id=3, depth=1), gold_in_summary_view=True, raw=False),
             dict(id="B", **{"class": "c"}, frontier=dict(node_id=3, depth=1), gold_in_summary_view=False, raw=False),
             dict(id="C", **{"class": "c"}, frontier=None, gold_in_summary_view=False, raw=True),
             dict(id="D", **{"class": "c"}, frontier=None, gold_in_summary_view=False, raw=False),
             dict(id="E", **{"class": "c"}, frontier=dict(node_id=3, depth=1), gold_in_summary_view=True, raw=True)]
    run = _loss_fixture(tmp_path, dict(nodes=nodes, facts=facts, frontier_node_ids=[3]))
    data = views.checkpoint_loss(run, "cp-304", "ARM", (), (), [], {"ARM": dict(A=True, B=False, C=True, D=False, E=True)})
    # A covered fact counts under its node's depth even when its value is also in a raw row.
    assert data["facts_by_frontier_depth"] == {"1": 3, "raw": 1, "none": 1}
    assert data["max_depth"] == 1
    text = "\n".join(views.loss_markdown(data))
    assert "1: 3, none: 1, raw: 1" in text and "uncompacted" not in text
    empty = views.checkpoint_loss(_loss_fixture(tmp_path / "e", dict(nodes=[], facts=[], frontier_node_ids=[])),
                                  "cp-304", "ARM", (), (), [], {})
    assert empty["max_depth"] is None and "uncompacted" in "\n".join(views.loss_markdown(empty))


def test_loss_map_fault_is_recorded_not_fatal(tmp_path):
    run = _loss_fixture(tmp_path, dict(error="ValueError: fixture", nodes=[], facts=[]))
    with pytest.raises(ValueError, match="fixture"):
        views.checkpoint_loss(run, "cp-304", "ARM", (), (), [], {})
    data = views.safe_checkpoint_loss(run, "cp-304", "ARM", (), (), [], {})
    assert data == {"loss_error": "ValueError: coverage of ARM: ValueError: fixture"}
    assert views.safe_checkpoint_loss(tmp_path / "missing", "cp-304", "ARM", (), (), [], {})["loss_error"]


def test_fake_summary_fill_share(monkeypatch):
    from s2.s2lib import fakes

    monkeypatch.setenv("S2_FAKE_SUMMARY_FILL", "1")
    assert fakes.fill_fraction() == 0.75
    legacy = fakes.SummaryLane().call("", ["[S1-F00-2] Current path: a."], 400).text
    monkeypatch.setenv("S2_FAKE_SUMMARY_FILL", "0.5")
    assert fakes.fill_fraction() == 0.5
    half = fakes.SummaryLane().call("", ["[S1-F00-2] Current path: a."], 400).text
    assert len(half) < len(legacy) and "[S1-F00-2] Current path: a." in half
    for bad in ("1.5", "x", "-0.2"):
        monkeypatch.setenv("S2_FAKE_SUMMARY_FILL", bad)
        with pytest.raises(SystemExit):
            fakes.fill_fraction()


def test_fake_summary_ratio_writes_leaf_and_merge_sizes(monkeypatch):
    from s2.s2lib import fakes

    monkeypatch.delenv("S2_FAKE_SUMMARY_FILL", raising=False)
    monkeypatch.setenv("S2_FAKE_SUMMARY_RATIO", "12:4")
    lane = fakes.SummaryLane()
    raw = "[S1-F00-2] Current path: a.\n" + "x" * 48_000
    leaf = lane.call("", [raw], 4_000).text
    assert abs(len(leaf) - len(raw) / 12) < 400 and "[S1-F00-2] Current path: a." in leaf
    merge = lane.call("", [leaf * 4], 4_000).text
    assert abs(len(merge) - len(leaf)) < 400  # four leaves in, one leaf's size out: 4 to 1
    monkeypatch.setenv("S2_FAKE_SUMMARY_FILL", "1")
    with pytest.raises(SystemExit):
        lane.call("", [raw], 4_000)
    monkeypatch.delenv("S2_FAKE_SUMMARY_FILL")
    for bad in ("nan:4", "4:nan", "inf:4", "0.5:4"):
        monkeypatch.setenv("S2_FAKE_SUMMARY_RATIO", bad)
        with pytest.raises(SystemExit):
            fakes.ratio_target()
    monkeypatch.setenv("S2_FAKE_SUMMARY_RATIO", "12:4")
    assert fakes.ratio_target() == (12.0, 4.0)


def test_rerender_copies_a_matching_stored_run_and_refuses_a_different_one(tmp_path, monkeypatch):
    monkeypatch.delenv("S2_DEEP_EXTRA_ENV", raising=False)
    monkeypatch.setenv("S2_READER_EFFORT", "low")
    monkeypatch.setenv("S2_SECOND_PASS_READER_EFFORT", "medium")
    arm, material = "LCMX-deep-d2", tmp_path / "material" / "seed-1"
    source = tmp_path / "previous"
    stored = source / "lcmx-runs" / arm / "seed-1" / "views"
    (stored / "cp-304").mkdir(parents=True)
    (stored / "cp-304" / "coverage.json").write_text("{}")
    route = dict(kind="codex", model="gpt-6.1-sol", effort="low")
    readbacks = {"304": {arm: dict(model="gpt-6.1-sol", effort="low"),
                         f"{arm}-open": dict(model="gpt-6.1-sol", effort="medium")}}
    (stored / "summary.json").write_text(json.dumps(dict(arm=dict(env=arms.resolve(arm)["env"]), summary_route=route,
                                                         lane="codex-sol", reader_readbacks=readbacks,
                                                         worktree_head="a" * 40)))
    (source / "views.json").write_text(json.dumps(dict(arm=arm, material_sha256="m", reader="sol-low")))
    report = dict(material_sha256="m", reader="sol-low")  # the default report may omit summary_route
    run = tmp_path / "out" / "lcmx-runs" / arm / "seed-1" / "views"
    receipt = views.copy_stored_run(source, run, arm, material, report, "codex-sol", route)
    assert (run / "cp-304" / "coverage.json").is_file() and receipt["product_sha"] == "a" * 40

    def refused(match, target, **changes):
        args = {**dict(arm=arm, report=report, lane="codex-sol", route=route), **changes}
        with pytest.raises(ValueError, match=match):
            views.copy_stored_run(source, tmp_path / target, args["arm"], material, args["report"], args["lane"],
                                  args["route"])

    refused("material", "r-material", report=dict(report, material_sha256="other"))
    refused("reader", "r-reader", report=dict(report, reader="fake"))
    refused("summary lane", "r-lane", lane="codex:gpt-6.1-sol:low")  # same route dict, forced effort
    refused("summary route", "r-route", route=dict(route, effort="medium"))
    refused("stored run differs in arm", "r-arm", arm="LCMX-deep-d1")
    monkeypatch.setenv("S2_SECOND_PASS_READER_EFFORT", "low")
    refused("reader effort: LCMX-deep-d2-open", "r-reader2")
    monkeypatch.setenv("S2_SECOND_PASS_READER_EFFORT", "medium")
    monkeypatch.setenv("S2_READER_EFFORT", "medium")
    refused("reader effort: LCMX-deep-d2 ", "r-reader1")
    monkeypatch.setenv("S2_READER_EFFORT", "low")
    summary = json.loads((stored / "summary.json").read_text())
    summary["arm"]["env"]["LCM_SUMMARY_PREFIX_TARGET_TOKENS"] = "9999"
    (stored / "summary.json").write_text(json.dumps(summary))
    refused("arm settings", "r-settings")


def test_rerender_refuses_guidance_options(tmp_path, capsys):
    guidance = tmp_path / "g.md"
    guidance.write_text("Use the fixture index.")
    for extra in (["--guidance-file", f"trial={guidance}"], ["--default-guidance"]):
        with pytest.raises(SystemExit):
            views.main(["--seed", "1", "--out", str(tmp_path / "out"), "--lane", "codex-sol", "--reader", "sol-low",
                        "--arm", "LCMX-deep-d1", "--no-controls", "--rerender-from", str(tmp_path), *extra])
        assert "takes no guidance options" in capsys.readouterr().err
