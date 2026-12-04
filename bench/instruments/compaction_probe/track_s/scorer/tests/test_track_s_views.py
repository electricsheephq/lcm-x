"""Exercise the four-view driver and its tool budget on synthetic material."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import fixtures as fx
import pytest
from test_eval2_harness import TRACK, module

from compare_release_row import NORMALISED_FIELDS, compare_release_rows, main as compare_main
import run_views as views
from s2.s2lib import reader
from s2.s2lib.fakes import OracleReader


@pytest.fixture(scope="module")
def seed_env(tmp_path_factory):
    repo = TRACK.parents[3]
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    material = tmp_path_factory.mktemp("track-s-seed") / "seed-1"
    env = dict(os.environ, TRACK_S_MATERIAL=str(material.parent), S2_PRODUCT_WORKTREE=str(repo), S2_PRODUCT_SHA=head)
    subprocess.run([sys.executable, "-B", str(TRACK.parent / "gen_material.py"), "--seed", "1",
                    "--placements", "--classes12", "--out-dir", str(material)], env=env, check=True)
    return env


def test_fake_views_share_checkpoints_and_scorer_truth(tmp_path, seed_env):
    material = Path(seed_env["TRACK_S_MATERIAL"]) / "seed-1"
    out = tmp_path / "out"
    cmd = [sys.executable, "-B", str(TRACK / "run_views.py"), "--seed", "1", "--out", str(out),
           "--lane", "fake", "--reader", "fake"]
    result = subprocess.run(cmd, env=seed_env, capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr
    table = views.load(out / "views.json")
    facts = views.load(material / "facts.json")
    transcript = [json.loads(row) for row in (material / "transcript.jsonl").read_text().splitlines()]
    run = out / "lcmx-runs" / views.PAIRED_ARM / "seed-1" / "views"
    assert table["material_sha256"] == views.digest(material / "material.manifest.json")
    assert {p.parent.parent.name for p in run.rglob("store/lcm.db")} == {"cp-176", "cp-304"}
    assert len(list(run.rglob("store/lcm.db"))) == 2
    for cp in views.CHECKPOINTS:
        key = f"cp-{cp}"
        item = table["checkpoints"][str(cp)]
        assert item["snapshot_sha256"] == views.digest(run / key / "store" / "lcm.db")
        for name in views.PAIRED_VIEWS:
            cell = item["views"][name]
            assert cell["status"] == "OK"
            assert cell["total"] == {"correct": 0, "scheduled": 60, "scored": 60}
            assert cell["by_class"] == {
                f["class"]: {"correct": 0, "scheduled": 5, "scored": 5} for f in facts}
            card = views.load(out / "scores" / f"{key}-{name}.json")
            assert card["schema"] == "score-s-v1"
            assert card["metrics"]["facts_kept"]["denominator"] == 60
        prefix = [r["content"] for r in transcript[:cp + 1] if r["role"] != "system"]
        for name, expected in (("C0", prefix), ("C1", prefix[-24:])):
            context = views.load(run / "views" / name / key / "assembled_context.json")
            assert [r["content"] for r in context["view"]] == expected
        plain = views.load(run / key / "assembled_context.json")
        opened = views.load(run / "views" / views.OPEN / key / "assembled_context.json")
        assert opened == plain
        assert len(item["open_tools"]) == 8
        assert set(tuple(d.values()) for d in item["open_tools"].values()) == {(1, 1, 0, 0, False)}
        assert item["flips"] == {"open_only": [], "plain_only": [], "comparable": 60}
    assert (out / "views.md").read_text().count("0/60") == 8

    cp = run / "views" / "C0" / "cp-176"
    summary = views.load(cp / "summary.json")
    raw = cp / "results.jsonl"
    rows = [json.loads(line) for line in raw.read_text().splitlines()]
    for row in rows:
        row.update(status="UNAVAILABLE", error="UNAVAILABLE: C0 context exceeds window", answer=None)
    fx.wl(raw, rows)
    for arm, fact in zip((views.PAIRED_ARM, views.OPEN), facts):
        source = (run if arm == views.PAIRED_ARM else run / "views" / arm) / "cp-176" / "results.jsonl"
        changed_rows = [json.loads(line) for line in source.read_text().splitlines()]
        next(row for row in changed_rows if row["probe_id"] == fact["id"])["answer"] = fact["value"]
        fx.wl(source, changed_rows)
    report = views.report_checkpoint(run, material, table["material_sha256"], facts, out, 176, None)
    assert report["views"]["C0"]["status"] == "UNAVAILABLE"
    assert report["views"]["C0"]["total"]["correct"] is None
    assert report["flips"] == {"open_only": [facts[1]["id"]], "plain_only": [facts[0]["id"]], "comparable": 60}
    summary["isolation"]["snapshot_sha256_after_probes"] = "different"
    fx.wj(cp / "summary.json", summary)
    failed = views.report_checkpoint(run, material, table["material_sha256"], facts, out, 176, None)
    assert failed["views"]["C0"]["status"] == "FAILED"
    assert "frozen checkpoint" in failed["views"]["C0"]["reason"]
    assert failed["views"][views.PAIRED_ARM]["status"] == "OK"

    card = views.load(out / "scores" / f"cp-176-{views.PAIRED_ARM}.json")
    assert views.compare_plain(card, card, 176)["matching_probes"] == 69
    wrong = copy.deepcopy(card)
    wrong["metrics"]["facts_kept"]["correct"] += 1
    with pytest.raises(ValueError, match="I1 failed"):
        views.compare_plain(wrong, card, 176)


VIEW_REPLAY = """
import json
import runpy
import sys
from pathlib import Path

mode, runner, *args = sys.argv[1:]
sys.path.insert(0, str(Path(runner).parent))
from s2lib import fakes, reader

if mode == "window":
    reader.READER_WINDOW["fake"] = 0
elif mode == "partial":
    original = fakes.OracleReader.ask
    def ask(self, system, view, turns, replies):
        if reader.OPEN_BATCH_SEPARATOR in turns[0] and "\\nS1-F11-1: " in turns[0]:
            return json.dumps({"tool": "lcm_grep", "args": {"query": "fixture", "limit": 1}}), {"usage": {}}
        return original(self, system, view, turns, replies)
    fakes.OracleReader.ask = ask

sys.argv = [runner, *args]
runpy.run_path(runner, run_name="__main__")
"""


@pytest.mark.parametrize(("mode", "reader_name", "exit_code"),
                         [("partial", "oracle", 3), ("window", "fake", 0), ("failed-view", "fake", 1)])
def test_driver_reports_partial_unavailable_and_failed_views(
        mode, reader_name, exit_code, tmp_path, monkeypatch, seed_env):
    out = tmp_path / "out"
    run_root = out / "lcmx-runs" / views.PAIRED_ARM / "seed-1" / "views"
    for key in ("TRACK_S_MATERIAL", "S2_PRODUCT_WORKTREE", "S2_PRODUCT_SHA"):
        monkeypatch.setenv(key, seed_env[key])
    real_run = subprocess.run

    def replay(cmd, **kwargs):
        result = real_run([*cmd[:2], "-c", VIEW_REPLAY, mode, *cmd[2:]], timeout=90, **kwargs)
        if mode == "failed-view":
            summary_path = run_root / "views" / "C1" / "cp-304" / "summary.json"
            summary = views.load(summary_path)
            summary["status"] = "FAILED"
            fx.wj(summary_path, summary)
            raise subprocess.CalledProcessError(1, cmd)
        return result

    monkeypatch.setattr(views.subprocess, "run", replay)
    assert views.main(["--seed", "1", "--out", str(out), "--lane", "fake", "--reader", reader_name]) == exit_code
    report = views.load(out / "views.json")
    markdown = (out / "views.md").read_text()
    for cp in ("176", "304"):
        cells = report["checkpoints"][cp]["views"]
        if mode == "partial":
            opened = cells[views.OPEN]
            assert opened["status"] == "PARTIAL"
            assert opened["failed_batch_count"] == 1
            assert opened["failed_batches"] == {"S1-B0": ["ValueError: unparseable reader answer"]}
            scores = views.load(out / "scores" / f"cp-{cp}-{views.OPEN}.json")
            rows = [json.loads(line) for line in
                    (run_root / "views" / views.OPEN / f"cp-{cp}" / "results.jsonl").read_text().splitlines()]
            failed = [row for row in rows if row["batch_id"] == "S1-B0" and row["fact_class"]]
            assert failed and all(row["answer"] is None for row in failed)
            assert all(not scores["probes"][row["probe_id"]].get("success") for row in failed)
            assert opened["total"]["scheduled"] == 60
            assert opened["total"]["scored"] == 60 - len(failed)
            assert opened["total"]["correct"] == 43
            assert report["checkpoints"][cp]["open_tools"]["S1-B0"]["cap_hit"]
            assert "Failed batches" in markdown and "S1-B0: ValueError: unparseable reader answer" in markdown
        elif mode == "window":
            assert cells["C0"]["status"] == "UNAVAILABLE"
            assert "C0 context" in cells["C0"]["reason"]
            assert all(cells[name]["status"] == "OK" for name in views.PAIRED_VIEWS if name != "C0")
            assert "176 C0" not in views.markdown(dict(report, reader="sol-low"))
        else:
            assert all(cells[name]["status"] == "OK" for name in views.PAIRED_VIEWS if name != "C1" or cp == "176")
            if cp == "304":
                assert cells["C1"]["status"] == "FAILED"
                assert "frozen checkpoint" in cells["C1"]["reason"]
                assert "C1 — FAILED" in markdown


def test_open_reader_logs_refusals_rejections_and_cap(tmp_path):
    requests = iter([
        {"tool": "private_tool", "args": {}},
        {"tool": "lcm_recall", "args": []},
        *[{"tool": "lcm_grep", "args": {}}] * 19,
        {"answer": {"fact": "yes"}},
    ])
    scripted = SimpleNamespace(ask=lambda *_: (json.dumps(next(requests)), {"usage": {}}))
    dispatched = []

    def handle(tool, args):
        dispatched.append((tool, args))
        return '{"error": "fixture rejection"}' if len(dispatched) == 1 else '{"results": []}'

    got, meta = reader.answer(scripted, "", [], "fact: question", SimpleNamespace(handle_tool_call=handle))
    assert got == {"fact": "yes"}
    assert len(dispatched) == 18
    assert len(meta["reader_calls"]) == 22
    answer_dir = tmp_path / "answers"
    answer_dir.mkdir()
    fx.wj(answer_dir / "B.json", {"batch": "B", "attempts": [meta]})
    assert views.tool_batches(tmp_path)["B"] == dict(calls=20, dispatched=18, rejected=1, refused=3, cap_hit=True)


@pytest.fixture
def probe_fixture(monkeypatch, tmp_path):
    runner = module(TRACK / "s2" / "run_s_lcmx.py", monkeypatch, tmp_path)
    fx.wj(tmp_path / "facts.json", [])
    fx.wj(tmp_path / "traps.json", [])
    batches = [dict(id="B", text="", probes=[dict(id="P", kind="canary", expect="value", gold="yes", text="What?")])]
    monkeypatch.setattr(runner, "batches_for", lambda *_: batches)
    monkeypatch.setattr(runner, "clone_store", lambda *_: (None, None))
    monkeypatch.setattr(runner, "apply_env", lambda *_: None)
    monkeypatch.setattr(runner, "new_engine", lambda *_, **__: SimpleNamespace(get_status=dict, shutdown=lambda: None))
    engine_class = SimpleNamespace(get_tool_schemas=lambda _: [])
    run = SimpleNamespace(db=None, home=None, dir=tmp_path, sdir=tmp_path, sysmsg={}, system="", receipts_out=[],
                          arm=runner.A.resolve(views.OPEN), ntok=len, seed="seed-1", run_id="id", sid="s", sids=["s"],
                          args=SimpleNamespace(reader="fake", lane="fake", batches=0, context_length=100, run="test"),
                          m=SimpleNamespace(engine=SimpleNamespace(LCMEngine=engine_class),
                                            guidance=SimpleNamespace(get_recall_policy=lambda: ""),
                                            tokens=SimpleNamespace(count_tokens=len)),
                          engine=None, rows=[], reader_calls=[], timing_label="WIRING-ONLY")
    return runner, run


def test_open_reread_keeps_original_batch_budget(monkeypatch, tmp_path, probe_fixture):
    runner, run = probe_fixture
    budgets = []

    def answer(*_, tool_budget):
        budgets.append(tool_budget)
        if len(budgets) == 1:
            error = RuntimeError("interrupt after a tool call")
            error.answer_meta = dict(tool_calls=1, tool_log=[{"status": "OK"}])
            raise error
        return {"P": "yes"}, dict(tool_calls=19, tool_log=[{"status": "OK"}] * 19)

    monkeypatch.setattr(runner.R, "answer", answer)
    result = runner.probe(run, [], SimpleNamespace(readback={}), True)
    assert budgets == [20, 19]
    assert result[0]["answer"] == "yes"
    assert views.tool_batches(tmp_path)["B"] == dict(calls=20, dispatched=20, rejected=0, refused=0, cap_hit=False)


@pytest.mark.parametrize("arm", views.PAIRED_VIEWS)
def test_reader_error_receipt_keeps_plain_schema_and_open_meta(arm, tmp_path, probe_fixture):
    runner, run = probe_fixture
    run.arm = runner.A.resolve(arm)

    def ask(*_):
        raise RuntimeError("reader broke")

    scripted = SimpleNamespace(ask=ask, readback={})
    [row] = runner.probe(run, [], scripted, run.arm["kind"] != "control")
    assert row["answer"] is None
    assert row["status"] == "ERROR"
    for path in (tmp_path / "answers").glob("*.json"):
        receipt = views.load(path)
        [attempt] = receipt["attempts"]
        if arm == views.OPEN:
            assert attempt["tool_log"] == []
            assert attempt["budget_refusals"] == 0
            assert receipt["tool_calls"] == 0
        else:
            assert set(receipt) == {"batch", "prompt_chars", "clone", "error", "attempts", "reader_calls"}
            assert attempt == {"error": "RuntimeError: reader broke", "reader_calls": [
                {"prompt_tokens": len(scripted.request_prompt), "completion_tokens": 0, "estimated": True}]}
    assert len(list((tmp_path / "answers").glob("*.json"))) == 2


def test_c0_window_refuses_before_reader(monkeypatch, tmp_path):
    runner = module(TRACK / "s2" / "run_s_lcmx.py", monkeypatch, tmp_path)
    fx.wj(tmp_path / "facts.json", [])
    fx.wj(tmp_path / "traps.json", [])
    monkeypatch.setattr(runner, "batches_for", lambda *_: [
        dict(id="B", text="", probes=[dict(id="P", kind="canary", expect="value", gold="yes", text="What?")])])
    monkeypatch.setattr(runner.R, "answer", lambda *_: pytest.fail("oversized C0 reached the reader"))
    run = SimpleNamespace(arm=runner.A.resolve("C0"), db=None, home=None, dir=tmp_path, sdir=tmp_path,
                          ntok=lambda _: reader.READER_WINDOW["sol-low"], sysmsg={}, system="", receipts_out=[],
                          args=SimpleNamespace(reader="sol-low", lane="codex-sol", batches=0, run="test"),
                          reader_calls=[], run_id="id", seed="seed-1", timing_label="test")
    [row] = runner.probe(run, [], SimpleNamespace(readback={}), False)
    assert row["status"] == "UNAVAILABLE"
    assert row["answer"] is None
    assert "sol-low window" in row["error"]


def test_oracle_only_counts_exact_view_and_tool_text():
    oracle = OracleReader((("P1", "What was fixture local-1?", "exact-ONE"),
                           ("P2", "What was fixture search-2?", "exact-TWO"),
                           ("P3", "What was fixture search-3?", "exact-THREE")))
    view = [{"role": "user", "content": "Use exact-ONE and exact-three."}]
    prompt = "The question text mentions exact-THREE."
    plain, meta = reader.answer(oracle, "", view, prompt)
    assert plain == {"P1": "exact-ONE", "P2": "I don't know.", "P3": "I don't know."}
    assert "budget_refusals" not in meta
    assert "tool_results" not in meta
    calls = []

    def handle(tool, args):
        calls.append((tool, args["query"]))
        return '{"matches": ["exact-TWO"]}' if args["query"] == "search-2" else '{"matches": []}'

    got, meta = reader.answer(oracle, "", view, prompt, SimpleNamespace(handle_tool_call=handle),
                              capture_tool_results=True)
    assert calls == [("lcm_grep", "search-2"), ("lcm_grep", "search-3")]
    assert got == {**plain, "P2": "exact-TWO"}
    assert meta["tool_results"] == ['{"matches": ["exact-TWO"]}', '{"matches": []}']


def test_oracle_report_compares_literal_evidence_per_batch(tmp_path):
    (tmp_path / "answers").mkdir()
    fx.wj(tmp_path / "assembled_context.json", {"system": "", "view": []})
    fx.wj(tmp_path / "answers" / "B.json", {"batch": "B", "attempts": [{"tool_results": ["gold-text"]}]})
    facts = [{"id": pid, "answer": "gold-text", "class": "name"} for pid in ("P1", "P2")]
    rows = [{"probe_id": pid, "batch_id": batch} for pid, batch in (("P1", "B"), ("P2", "OTHER"))]
    card = {"probes": {"P1": {"success": False}, "P2": {"success": True}}}
    counts = views.fact_counts(facts)
    report = views.literal_counts(tmp_path, facts, rows, card, counts, opened=True)
    assert counts["total"]["literal"] == counts["by_class"]["name"]["literal"] == 1
    assert report == {"tool_only": ["P1"], "mismatches": [
        {"probe_id": "P1", "literal": True, "correct": False},
        {"probe_id": "P2", "literal": False, "correct": True},
    ]}


def test_release_row_comparison_normalizes_only_payload_timestamps(tmp_path, capsys):
    base, candidate = tmp_path / "base", tmp_path / "candidate"
    before_payload = "20261203_091259_call_e6b624266722_18edb37ddfc2e680.json"
    after_payload = "20261203_101300_call_e6b624266722_18edb37df3a4c268.json"
    for root, name in ((base, before_payload), (candidate, after_payload)):
        (root / "lcm-large-outputs").mkdir(parents=True)
        fx.wj(root / "lcm-large-outputs" / name, {"content": name})
        fx.wj(root / "answer.json", {"attempts": [{"raw_reply": name}]})
        fx.wl(root / "results.jsonl", [{"answer": name}])
        (root / "trace.log").write_text(name)
    assert compare_release_rows(base, candidate)["passed"]

    fx.wl(candidate / "results.jsonl", [{"answer": "planted change"}])
    receipt = tmp_path / "receipt.json"
    assert compare_main([str(base), str(candidate), "--out", str(receipt)]) == 1
    assert "results.jsonl value differs at (0, 'answer')" in capsys.readouterr().out
    values = views.load(receipt)
    assert values["json_key_diffs"] == {}
    assert values["json_value_diffs"] == {"results.jsonl": [[0, "answer"]]}
    assert values["normalised_fields"] == json.loads(json.dumps(NORMALISED_FIELDS))
    fx.wl(candidate / "results.jsonl", [{"answer": after_payload}])

    extra_payload = candidate / "lcm-large-outputs" / before_payload
    fx.wj(extra_payload, {"content": "extra file with same normalized path"})
    count_change = compare_release_rows(base, candidate)
    assert not count_change["passed"]
    assert not count_change["equal_payload_count"]
    assert count_change["removed_files"] == count_change["added_files"] == []
    extra_payload.rename(tmp_path / "extra-payload.json")

    fx.wj(candidate / "answer.json", {"attempts": [{"raw_reply": "x", "budget_refusals": 0}]})
    fx.wl(candidate / "results.jsonl", [{"answer": "x", "extra": True}])
    fx.wj(candidate / after_payload, {})
    (candidate / "trace.log").rename(candidate / "other.log")
    diff = compare_release_rows(base, candidate)
    assert diff["removed_files"] == ["trace.log"]
    assert diff["added_files"] == [after_payload, "other.log"]
    assert diff["json_key_diffs"] == {
        "answer.json": {"removed": [], "added": [("attempts", 0, "budget_refusals")]},
        "results.jsonl": {"removed": [], "added": [(0, "extra")]},
    }


@pytest.mark.parametrize(("mode", "exit_code"), [
    ("all", 1), ("partial_error", 3), ("partial_blank", 3), ("admission", 1), ("scorer_status", 1),
])
def test_batch_coverage_and_scorer_failures(mode, exit_code, tmp_path, monkeypatch):
    material_root = tmp_path / "material"
    material = fx.material(material_root)
    material.rename(material_root / "seed-1")
    material = material_root / "seed-1"
    facts_path = material / "facts.json"
    fx.wj(facts_path, [dict(fact, row_index=0) for fact in views.load(facts_path)])
    manifest_path = material / "material.manifest.json"
    fx.wj(manifest_path, dict(views.load(manifest_path), material_version="track-s-v3", seed=1, mode="decision",
                              shas={p.name: views.digest(p) for p in material.iterdir() if p != manifest_path}))
    monkeypatch.setenv("TRACK_S_MATERIAL", str(material_root))
    out = tmp_path / "out"
    run = out / "lcmx-runs" / views.PAIRED_ARM / "seed-1" / "views"
    good = fx.GOOD | fx.GOOD_CONT

    def replay(*_args, **_kwargs):
        for cp in views.CHECKPOINTS:
            snapshot = run / f"cp-{cp}" / "store" / "lcm.db"
            snapshot.parent.mkdir(parents=True)
            snapshot.write_text("synthetic snapshot")
            sha = views.digest(snapshot)
            for name in views.PAIRED_VIEWS:
                root = (run if name == views.PAIRED_ARM else run / "views" / name) / f"cp-{cp}"
                opened = name == views.OPEN
                fx.wj(root / "summary.json", dict(
                    status="DONE", checkpoint=cp, material_sha256=views.digest(manifest_path),
                    isolation=dict(snapshot_sha256_before_probes=sha, snapshot_sha256_after_probes=sha),
                    admission=dict(facts_not_admitted=["X-F5"] if opened and mode == "admission" else []),
                    arm=dict(unsupported=opened and mode == "scorer_status"),
                ))
                rows = []
                for pid, gold in good.items():
                    batch = fx.batch_of(pid)
                    failed = opened and (mode == "all" or batch == "X-B0")
                    error = "RuntimeError: planted usage limit" if failed and mode != "partial_blank" else None
                    wrong = (name == views.PAIRED_ARM and pid == "X-F3") or (opened and pid == "X-F4")
                    answer = (" " if mode == "partial_blank" else None) if failed else ("unknown" if wrong else gold)
                    rows.append(dict(schema="s2-result-v1", probe_id=pid, probe_kind="canary",
                                     checkpoint_row=cp, expect="value", gold=gold, batch_id=batch, arm=name,
                                     status="ERROR" if error else "OK", error=error, answer=answer))
                fx.wl(root / "results.jsonl", rows)

    monkeypatch.setattr(views.subprocess, "run", replay)
    actual_score = views.score

    def score(material, directory, arm):
        assert mode != "all" or arm != views.OPEN, "an unanswered view reached the scorer"
        return actual_score(material, directory, arm)

    monkeypatch.setattr(views, "score", score)
    assert views.main(["--seed", "1", "--out", str(out), "--lane", "fake", "--reader", "fake"]) == exit_code
    report = views.load(out / "views.json")
    markdown = (out / "views.md").read_text()
    for cp, checkpoint in report["checkpoints"].items():
        opened = checkpoint["views"][views.OPEN]
        assert all(cell["status"] == "OK" for name, cell in checkpoint["views"].items() if name != views.OPEN)
        if exit_code == 3:
            assert opened["status"] == "PARTIAL"
            assert opened["total"] == {"correct": 2, "scheduled": 6, "scored": 3}
            assert opened["facts_not_scored"] == 3
            why = "reader returned no answers" if mode == "partial_blank" else "RuntimeError: planted usage limit"
            assert opened["failed_batches"] == {"X-B0": [why]}
            assert "| 2/3 |" in markdown and "3 facts not scored across 1 failed batch" in markdown
            assert f"X-B0: {why}" in markdown
            assert checkpoint["flips"] == {"open_only": ["X-F3"], "plain_only": ["X-F4"], "comparable": 3}
            continue
        assert opened["status"] == "FAILED"
        assert opened["total"] == {"correct": None, "scheduled": 6, "scored": 0}
        assert not (out / "scores" / f"cp-{cp}-{views.OPEN}.json").exists()
        assert checkpoint["flips"] is None
        assert "| FAILED |" in markdown
        if mode == "all":
            assert opened["failed_batch_count"] == 3
            assert all(reasons == ["RuntimeError: planted usage limit"] for reasons in opened["failed_batches"].values())
            assert "X-BCONT: RuntimeError: planted usage limit" in markdown
        elif mode == "admission":
            assert "admission loss: X-F5" in opened["reason"]
            assert "admission loss: X-F5" in markdown
        else:
            assert "UNRUN: run status UNRUN" in opened["reason"]
            assert "UNRUN: run status UNRUN" in markdown


def test_release_row_replay_receipt_records_source_pins(tmp_path, monkeypatch):
    import compare_release_row as comparison

    base, candidate, material = (tmp_path / name for name in ("base", "candidate", "material"))
    base_sha, candidate_sha = "1" * 40, "2" * 40

    def git(cmd, *, text):
        if cmd[-1] == "HEAD":
            return {str(base): base_sha, str(candidate): candidate_sha}[cmd[2]] + "\n"
        assert cmd[1:5] == ["--no-optional-locks", "-C", str(candidate), "status"]
        return "?? bench/synthetic.py\n"

    def replay(cmd, *, env, **_kwargs):
        assert env["S2_PRODUCT_SHA"] == base_sha
        root = Path(env["S2_RUN_ROOT"]) / views.PAIRED_ARM / "seed-1" / "plain"
        fx.wl(root / "cp-176" / "results.jsonl", [{"answer": "synthetic reply"}])
        if "reader-error" in cmd:
            for cp in views.CHECKPOINTS:
                fx.wj(root / f"cp-{cp}" / "answers" / "S1-B0.reread.json",
                      {"error": "RuntimeError: planted plain reader error"})

    monkeypatch.setattr(comparison.subprocess, "check_output", git)
    monkeypatch.setattr(comparison.subprocess, "run", replay)
    receipt = tmp_path / "compare.json"
    assert comparison.main([str(base), str(candidate), "--out", str(receipt),
                            "--replay-material", str(material)]) == 0
    result = views.load(receipt)
    assert result["base_sha"] == base_sha
    assert result["candidate_base_sha"] == candidate_sha
    assert result["candidate_dirty"] is True
    assert {case: item["passed"] for case, item in result["cases"].items()} == {"success": True, "reader-error": True}


@pytest.mark.parametrize("filename", ["receipt", "receipt.json", "receipt.part.json"])
def test_b1_release_receipt_and_replays_have_distinct_paths(tmp_path, monkeypatch, filename):
    import compare_release_row as comparison

    receipt = tmp_path / filename

    def replay(_base, _candidate, _material, directory):
        directory.mkdir()
        return dict(passed=True, json_value_diffs={}, json_key_diffs={})

    monkeypatch.setattr(comparison, "replay_comparison", replay)
    assert comparison.main(["base", "candidate", "--out", str(receipt), "--replay-material", "material"]) == 0
    assert views.load(receipt)["passed"]
    assert (tmp_path / f"{filename}.replays").is_dir()


def test_b2_release_comparison_normalises_summariser_latency(tmp_path):
    base, candidate = tmp_path / "base", tmp_path / "candidate"
    for path, latency in ((base, 0.1), (candidate, 0.2)):
        fx.wj(path / "summary.json", {"events": [{"summariser_calls": [{"latency_s": latency, "output": "same"}]}]})
    receipt = compare_release_rows(base, candidate)
    assert receipt["passed"]
    assert "events.[].summariser_calls.[].latency_s" in receipt["normalised_fields"]["summary.json times and durations"]
    fx.wj(candidate / "summary.json", {"events": [{"summariser_calls": [{"latency_s": 0.2, "output": "changed"}]}]})
    assert compare_release_rows(base, candidate)["json_value_diffs"] == {
        "summary.json": [("events", 0, "summariser_calls", 0, "output")]}


@pytest.fixture
def checkpoint_fixture(tmp_path):
    material = fx.material(tmp_path)
    out, run = tmp_path / "out", tmp_path / "run"
    (out / "scores").mkdir(parents=True)
    snapshot = run / "cp-176" / "store" / "lcm.db"
    snapshot.parent.mkdir(parents=True)
    snapshot.write_text("synthetic snapshot")
    sha, material_sha = views.digest(snapshot), views.digest(material / "material.manifest.json")
    directories = {}
    for name in views.PAIRED_VIEWS:
        directory = (run if name == views.PAIRED_ARM else run / "views" / name) / "cp-176"
        directories[name] = directory
        fx.wj(directory / "summary.json", dict(
            status="DONE", checkpoint=176, material_sha256=material_sha, arm={"name": name},
            isolation=dict(snapshot_sha256_before_probes=sha, snapshot_sha256_after_probes=sha),
        ))
        fx.wl(directory / "results.jsonl", [
            dict(schema="s2-result-v1", probe_id=pid, probe_kind="canary", checkpoint_row=176,
                 expect="value", gold=gold, batch_id=fx.batch_of(pid), arm=name, status="OK", error=None, answer=gold)
            for pid, gold in (fx.GOOD | fx.GOOD_CONT).items()
        ])
    facts = views.load(material / "facts.json")

    def report(baseline=None):
        return views.report_checkpoint(run, material, material_sha, facts, out, 176, baseline)

    return directories, out, report


def saved_rows(directory):
    return [json.loads(line) for line in (directory / "results.jsonl").read_text().splitlines()]


def test_b3_truncated_batch_keeps_answered_probes(checkpoint_fixture):
    directories, out, report = checkpoint_fixture
    path = directories[views.OPEN] / "results.jsonl"
    rows = saved_rows(path.parent)
    error = "READER_TRUNCATED: completion cap 8192 reached"
    for row in rows:
        if row["probe_id"] in {"X-F1", "X-T0"}:
            row.update(status="ERROR", error=error, answer=" ", reader_rereads=1)
    fx.wl(path, rows)

    result = report()
    opened = result["views"][views.OPEN]
    assert opened["status"] == "PARTIAL"
    assert opened["total"] == {"correct": 5, "scheduled": 6, "scored": 5}
    assert opened["facts_not_scored"] == 1
    assert opened["unscored_probes"] == {"X-F1": error, "X-T0": error}
    assert opened["failed_batches"] == {}
    assert result["flips"]["comparable"] == 5
    assert views.load(out / "scores" / f"cp-176-{views.OPEN}.json")["probes"]["X-F0"]["success"]
    assert result["views"]["C0"]["total"]["scored"] == 6


@pytest.mark.parametrize("first_kept", [False, True])
def test_b4_zero_budget_reread_excludes_only_its_answers(
        monkeypatch, probe_fixture, checkpoint_fixture, first_kept):
    runner, run = probe_fixture
    run.args.paired_views = True
    directories, _, report = checkpoint_fixture
    run.dir = directories[views.OPEN]
    initial = saved_rows(run.dir)
    probes = [dict(id=r["probe_id"], kind="canary", expect="value", gold=r["gold"], text="What?")
              for r in initial if r["probe_id"] in {"X-F0", "X-F1"}]
    monkeypatch.setattr(runner, "batches_for", lambda *_: [dict(id="X-B0", text="", probes=probes)])
    budgets = []

    def answer(*_, tool_budget):
        budgets.append(tool_budget)
        if len(budgets) == 1:
            meta = dict(tool_calls=20, tool_log=[{"status": "OK"}] * 20,
                        reader_calls=[{"completion_tokens": 8192}])
            if first_kept:
                return {"X-F0": fx.GOOD["X-F0"]}, meta
            error = RuntimeError("interrupted after 20 tool calls")
            error.answer_meta = meta
            raise error
        return {p["id"]: p["gold"] for p in probes}, dict(tool_calls=0, budget_refusals=1, runaway_guard_hit=True)

    monkeypatch.setattr(runner.R, "answer", answer)
    results = runner.probe(run, [], SimpleNamespace(readback={}), True)
    assert budgets == [20, 0]
    assert all(row["answer"] == row["gold"] for row in results)
    by_id = {row["probe_id"]: row for row in results}
    for row in initial:
        if actual := by_id.get(row["probe_id"]):
            row["answer"] = actual["answer"]
            if "unscored_reason" in actual:
                row["unscored_reason"] = actual["unscored_reason"]
    fx.wl(run.dir / "results.jsonl", initial)

    result = report()
    opened = result["views"][views.OPEN]
    excluded = {"X-F1"} if first_kept else {"X-F0", "X-F1"}
    assert opened["status"] == "PARTIAL"
    assert opened["unscored_probes"] == dict.fromkeys(excluded, "tool budget spent")
    assert opened["total"]["correct"] == result["flips"]["comparable"] == 6 - len(excluded)
    assert result["open_tools"]["X-B0"] == dict(calls=20, dispatched=20, rejected=0, refused=1, cap_hit=True)


def test_b5_failed_open_view_keeps_tool_usage(checkpoint_fixture):
    directories, out, report = checkpoint_fixture
    directory = directories[views.OPEN]
    rows = saved_rows(directory)
    for row in rows:
        row.update(status="ERROR", error="planted reader error", answer=None)
    fx.wl(directory / "results.jsonl", rows)
    fx.wj(directory / "answers" / "X-B0.json", {"batch": "X-B0", "attempts": [
        {"tool_log": [{"status": "OK"}, {"status": "REFUSED"}], "budget_refusals": 1}]})

    result = report()
    assert result["views"][views.OPEN]["status"] == "FAILED"
    assert result["open_tools"] == {"X-B0": dict(calls=2, dispatched=1, rejected=0, refused=2, cap_hit=True)}
    assert not (out / "scores" / f"cp-176-{views.OPEN}.json").exists()
    markdown = views.markdown(dict(seed=1, lane="fake", reader="fake", checkpoints={176: result}))
    assert "X-B0 used 2 tool slots, dispatched 1, rejected 0, refused 2, cap hit." in markdown


def test_b6_rejected_scorecard_is_saved_and_excluded(checkpoint_fixture):
    directories, out, report = checkpoint_fixture
    summary = directories[views.OPEN] / "summary.json"
    fx.wj(summary, dict(views.load(summary), admission={"facts_not_admitted": ["X-F5"]}))
    baseline = out / "baseline"
    fx.wj(baseline / "score-176.json", dict(arm=views.PAIRED_ARM, reader="FAKE", checkpoint_row=176, seed=-1))

    result = report(baseline)
    assert result["views"][views.OPEN]["status"] == result["views"][views.PAIRED_ARM]["status"] == "FAILED"
    rejected = views.load(out / "scores" / f"cp-176-{views.OPEN}.raw.json")
    assert rejected["metrics"]["facts_kept"]["lost_before_compaction"]["ids"] == ["X-F5"]
    assert (out / "scores" / f"cp-176-{views.PAIRED_ARM}.raw.json").exists()
    assert not (out / "scores" / f"cp-176-{views.OPEN}.json").exists()
    assert result["views"][views.OPEN]["total"] == dict(correct=None, scheduled=6, scored=0)
    assert result["flips"] is None and result["plain_baseline"] is None


def test_b7_reused_output_preserves_existing_reports(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("TRACK_S_MATERIAL", raising=False)
    out = tmp_path / "out"
    args = ["--seed", "1", "--out", str(out), "--lane", "fake", "--reader", "fake"]
    assert views.main(args) == 1
    assert "TRACK_S_MATERIAL" in views.load(out / "views.json")["error"]
    paths = [out / "views.json", out / "views.md"]
    for path in paths:
        path.write_text(f"previous {path.name}")
    before = [(path.read_bytes(), path.stat().st_mtime_ns) for path in paths]
    assert views.main(args) == 1
    assert "output path already exists" in capsys.readouterr().err
    assert [(path.read_bytes(), path.stat().st_mtime_ns) for path in paths] == before
    assert sorted(p.name for p in out.iterdir()) == ["views.json", "views.md"]


def test_b8_c0_fit_includes_each_batch_prompt(monkeypatch, probe_fixture, checkpoint_fixture):
    runner, run = probe_fixture
    directories, out, report = checkpoint_fixture
    directory = directories["C0"]
    rows = saved_rows(directory)
    run.dir, run.arm, run.args.reader = directory, runner.A.resolve("C0"), "sol-low"
    run.sysmsg = {"role": "system", "content": "system text"}
    context = [{"role": "assistant", "content": "transcript text"}]
    run.ntok = lambda messages: sum(len(m["content"]) for m in messages)
    batches = [
        dict(id=row["batch_id"], text="x" * (100 if row["probe_id"] == "X-F1" else 1),
             probes=[dict(id=row["probe_id"], kind="canary", expect="value", gold=row["gold"], text="What?")])
        for row in rows if row["probe_id"] in {"X-F1", "X-F3"}
    ]
    monkeypatch.setattr(runner, "batches_for", lambda *_: batches)
    monkeypatch.setitem(runner.R.READER_WINDOW, "sol-low", runner.R.ANSWER_RESERVE + 50)
    sent = []

    def answer(_reader, _system, _view, prompt, *_args):
        sent.append(prompt)
        return {"X-F3": fx.GOOD["X-F3"]}, {}

    monkeypatch.setattr(runner.R, "answer", answer)
    refused, fits = runner.probe(run, context, SimpleNamespace(readback={}), False)
    assert sent == ["x\nX-F3: What?"]
    assert refused["status"] == "UNAVAILABLE" and refused["answer"] is None
    assert fits["status"] == "OK"
    for row in rows:
        if row["batch_id"] == refused["batch_id"]:
            row.update(status=refused["status"], error=refused["error"], answer=None)
    fx.wl(directory / "results.jsonl", rows)
    result = report()
    full = result["views"]["C0"]
    assert full["status"] == "PARTIAL"
    assert full["total"] == dict(correct=3, scheduled=6, scored=3)
    assert full["unscored_probes"] == dict.fromkeys(fx.BATCHES[0], "does not fit")
    assert "X-F1: does not fit" in views.markdown(
        dict(seed=1, lane="codex-sol", reader="sol-low", checkpoints={176: result}))
    assert (out / "scores" / "cp-176-C0.json").exists()


def test_b9_paired_checkout_overrides_untracked_setting(monkeypatch, tmp_path):
    from s2.s2lib import seam

    pin = "f" * 40
    monkeypatch.delitem(sys.modules, "hermes_lcm", raising=False)
    monkeypatch.setattr(seam, "WORKTREE", tmp_path)
    monkeypatch.setattr(seam, "PINNED", pin)
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "status.showUntrackedFiles")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "no")

    def git(cmd, **_kwargs):
        if cmd[-2:] == ["rev-parse", "HEAD"]:
            return SimpleNamespace(stdout=pin)
        assert cmd[-5:] == ["--untracked-files=normal", "--", ".", ":(exclude)bench/**", ":(exclude)tests/**"]
        return SimpleNamespace(stdout="?? new_product.py\n")

    monkeypatch.setattr(seam.subprocess, "run", git)
    with pytest.raises(SystemExit, match="product worktree has changes"):
        seam.load_engine({"worktree": tmp_path, "sha": pin}, allow_bench_edits=True)
