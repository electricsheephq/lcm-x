"""Exercise the four-view driver and its tool budget on synthetic material."""
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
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

EXPECTED_TOOLS = {
    "lcm_grep", "lcm_expand_query", "lcm_describe", "lcm_recall", "lcm_expand", "lcm_load_session",
    "lcm_recent", "lcm_compile_evidence", "lcm_evidence_pack", "lcm_compute",
}
# Two checkpoints, each with up to 69 fresh clones per guidance variant.
ONE_GUIDANCE_TIMEOUT_S = 120
THREE_GUIDANCE_TIMEOUT_S = 300


@pytest.fixture(scope="module")
def seed_env(tmp_path_factory):
    repo = TRACK.parents[3]
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    material = tmp_path_factory.mktemp("track-s-seed") / "seed-1"
    env = dict(os.environ, TRACK_S_MATERIAL=str(material.parent), S2_PRODUCT_WORKTREE=str(repo), S2_PRODUCT_SHA=head)
    subprocess.run([sys.executable, "-B", str(TRACK.parent / "gen_material.py"), "--seed", "1",
                    "--placements", "--classes12", "--out-dir", str(material)], env=env, check=True)
    return env


def test_product_guidance_names_only_offered_active_tools(tmp_path, monkeypatch, seed_env):
    runner = module(TRACK / "s2/run_s_lcmx.py", monkeypatch, tmp_path)
    monkeypatch.setattr(runner.seam, "WORKTREE", Path(seed_env["S2_PRODUCT_WORKTREE"]))
    monkeypatch.setattr(runner.seam, "PINNED", seed_env["S2_PRODUCT_SHA"])
    product = runner.seam.load_engine(allow_bench_edits=True)
    from hermes_lcm.tool_registry import TOOL_REGISTRY

    engine = runner.schema_engine(product)
    schemas = [schema for schema in engine.get_tool_schemas() if schema["name"] in reader.PUBLIC_TOOLS]
    offered = {schema["name"] for schema in schemas}
    active = {spec.name for spec in TOOL_REGISTRY if not spec.dormant_unless}
    descriptions = [product.guidance.get_recall_policy()]
    pending = list(schemas)
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            if "description" in value:
                descriptions.append(value["description"])
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)
    mentioned = set(re.findall(r"\blcm_[a-z0-9_]+\b", "\n".join(descriptions))) & active
    assert mentioned <= offered, f"Product guidance names tools the open reader cannot call: {sorted(mentioned - offered)}"


@pytest.mark.parametrize("default_guidance", [[], ["--default-guidance"]])
def test_fake_views_share_checkpoints_and_scorer_truth(tmp_path, seed_env, default_guidance):
    material = Path(seed_env["TRACK_S_MATERIAL"]) / "seed-1"
    out = tmp_path / "out"
    cmd = [sys.executable, "-B", str(TRACK / "run_views.py"), "--seed", "1", "--out", str(out),
           "--lane", "fake", "--reader", "fake", *default_guidance]
    result = subprocess.run(cmd, env=seed_env, capture_output=True, text=True, timeout=ONE_GUIDANCE_TIMEOUT_S)
    assert result.returncode == 0, result.stdout + result.stderr
    table = views.load(out / "views.json")
    assert tuple(table) == ("seed", "lane", "reader", "material_sha256", "checkpoints", "offered_tools", "guidance")
    facts = views.load(material / "facts.json")
    transcript = [json.loads(row) for row in (material / "transcript.jsonl").read_text().splitlines()]
    run = out / "lcmx-runs" / views.PAIRED_ARM / "seed-1" / "views"
    assert table["material_sha256"] == views.digest(material / "material.manifest.json")
    assert set(table["offered_tools"]) == set(reader.PUBLIC_TOOLS) == EXPECTED_TOOLS
    policy = (TRACK.parents[3] / "skills/hermes-lcm/references/recall-policy.md").read_text(encoding="utf-8").strip()
    assert table["guidance"] == dict(source="product recall policy", sha256=hashlib.sha256(policy.encode()).hexdigest(),
                                     characters=len(policy))
    assert {p.parent.parent.name for p in run.rglob("store/lcm.db")} == {"cp-176", "cp-304"}
    assert len(list(run.rglob("store/lcm.db"))) == 2
    for cp in views.CHECKPOINTS:
        key = f"cp-{cp}"
        item = table["checkpoints"][str(cp)]
        assert tuple(item) == (
            "snapshot_sha256", "truth_sha256", "route_bar", "views", "open_tools", "flips", "plain_baseline",
        )
        frozen_nodes = views.load(run / key / "frozen-summaries.json")["nodes"]
        assert item["route_bar"] == {"checked": len(frozen_nodes), "hits": [], "line": f"0 of {len(frozen_nodes)}"}
        assert tuple(item["views"]) == ("C0", "C1", "LCMX-fleet-rc3", "LCMX-fleet-rc3-open")
        assert item["snapshot_sha256"] == views.digest(run / key / "store" / "lcm.db")
        for name in views.PAIRED_VIEWS:
            cell = item["views"][name]
            assert cell["status"] == "OK"
            assert cell["total"] == {"correct": 0, "right_value_given": 0, "scheduled": 60, "scored": 60}
            assert cell["by_class"] == {
                f["class"]: {"correct": 0, "right_value_given": 0, "scheduled": 5, "scored": 5} for f in facts}
            card = views.load(out / "scores" / f"{key}-{name}.json")
            assert not (out / "scores" / f"{key}-{name}.raw.json").exists()
            assert card["schema"] == "score-s-v1"
            assert card["metrics"]["facts_kept"]["denominator"] == 60
        prefix = [r["content"] for r in transcript[:cp + 1] if r["role"] != "system"]
        for name, expected in (("C0", prefix), ("C1", prefix[-24:])):
            context = views.load(run / "views" / name / key / "assembled_context.json")
            assert [r["content"] for r in context["view"]] == expected
        plain = views.load(run / key / "assembled_context.json")
        opened = views.load(run / "views" / views.OPEN / key / "assembled_context.json")
        assert opened == plain
        assert len(item["open_tools"]) == 69
        assert set(tuple(d.values()) for d in item["open_tools"].values()) == {(1, 1, 0, 0, False)}
        second_pass = item["views"][views.OPEN]["second_pass"]
        assert [len(ids) for ids in second_pass["unknown_ids"].values()] == [60, 5, 4]
        assert len(second_pass["searched"]) == 69 and second_pass["reader_calls"] == 138
        assert item["flips"] == {"open_only": [], "plain_only": [], "comparable": 60}
    markdown = (out / "views.md").read_text()
    assert markdown.count("0/60, 0/60") == 8
    assert all(tool in markdown for tool in EXPECTED_TOOLS)
    assert table["guidance"]["sha256"] in markdown
    assert markdown.count("## Second pass (tool views)") == 1
    assert f"| 176 | {views.OPEN} | 60/5/4 | 69 | 0 | 0 | 5 / 5 | 0 | 138 |" in markdown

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

if mode == "standalone":
    from s2lib import seam
    load_engine = seam.load_engine
    def offline_engine(arm):
        engine = load_engine(arm, allow_bench_edits=True)
        engine.tokens._encoder_ready = True
        return engine
    seam.load_engine = offline_engine
elif mode == "window":
    reader.READER_WINDOW["fake"] = 0
    original = fakes.Reader.ask
    def ask(self, system, view, turns, replies):
        if reader.SINGLE_PROBE_SEPARATOR in turns[0]:
            frame = turns[0].split(reader.SINGLE_PROBE_SEPARATOR, 1)[0]
            assert "\\n\\nRecall guidance:\\nUse the fixture index. café\\r\\n\\n\\nReply with exactly one JSON object:" in frame
            from hermes_lcm.guidance import get_recall_policy
            assert get_recall_policy() not in frame
        return original(self, system, view, turns, replies)
    fakes.Reader.ask = ask
elif mode == "partial":
    original = fakes.OracleReader.ask
    def ask(self, system, view, turns, replies):
        if turns[0].partition(reader.SINGLE_PROBE_SEPARATOR)[2].startswith("S1-F11-1: "):
            return json.dumps({"tool": "lcm_grep", "args": {"query": "fixture", "limit": 1}}), {"usage": {}}
        return original(self, system, view, turns, replies)
    fakes.OracleReader.ask = ask
elif mode == "guidance":
    import atexit
    import os
    calls = {"frames": [], "summary_calls": 0}
    original_summary = fakes.SummaryLane.call
    def summarize(self, *args):
        assert not calls["frames"], "summary call after probes began"
        calls["summary_calls"] += 1
        return original_summary(self, *args)
    fakes.SummaryLane.call = summarize
    original = fakes.Reader.ask
    def ask(self, system, view, turns, replies):
        if not replies:
            frame, sep, _probe = turns[0].partition(reader.SINGLE_PROBE_SEPARATOR)
            text = frame.partition("\\n\\nRecall guidance:\\n")[2].rsplit("\\n\\nReply with exactly one JSON object:", 1)[0]
            calls["frames"].append(text if sep else None)
        return original(self, system, view, turns, replies)
    fakes.Reader.ask = ask
    atexit.register(lambda: (Path(os.environ["TRACK_S_OUT"]) / "calls.json").write_text(json.dumps(calls)))

sys.argv = [runner, *args]
runpy.run_path(runner, run_name="__main__")
"""


def test_multiple_guidance_views_share_one_replay(tmp_path, monkeypatch, seed_env):
    out = tmp_path / "out"
    first, second = tmp_path / "short.txt", tmp_path / "long.txt"
    texts = ("Use the fixture index. café\r\n", "Check the summaries and follow matching source rows.\n")
    first.write_bytes(texts[0].encode())
    second.write_bytes(texts[1].encode())
    policy = (TRACK.parents[3] / "skills/hermes-lcm/references/recall-policy.md").read_text(encoding="utf-8").strip()
    names = [f"{views.OPEN}@{label}" for label in ("short", "detailed-v2", "policy")]
    for key in ("TRACK_S_MATERIAL", "S2_PRODUCT_WORKTREE", "S2_PRODUCT_SHA"):
        monkeypatch.setenv(key, seed_env[key])
    real_run = subprocess.run
    replays = []

    def replay(cmd, **kwargs):
        replays.append(cmd)
        return real_run([*cmd[:2], "-c", VIEW_REPLAY, "guidance", *cmd[2:]], timeout=THREE_GUIDANCE_TIMEOUT_S, **kwargs)

    monkeypatch.setattr(views.subprocess, "run", replay)
    assert views.main(["--seed", "1", "--out", str(out), "--lane", "fake", "--reader", "fake",
                       "--guidance-file", str(first), "--guidance-file", f"detailed-v2={second}",
                       "--default-guidance"]) == 0
    assert len(replays) == 1
    report = views.load(out / "views.json")
    markdown = (out / "views.md").read_text()
    run = out / "lcmx-runs" / views.PAIRED_ARM / "seed-1" / "views"
    replay_summary = views.load(run / "summary.json")
    calls = views.load(out / "calls.json")
    assert calls["summary_calls"] == sum(len(event["summariser_calls"]) for event in replay_summary["events"]) > 0
    assert calls["frames"] == ([None] * 24 + [text for text in (*texts, policy) for _ in range(69)]) * 2
    assert len(list(run.rglob("store/lcm.db"))) == 2
    assert tuple(report["open_reader_settings"]) == tuple(names)
    for name, text, source in zip(names, (*texts, policy), ("file", "file", "product recall policy")):
        settings = report["open_reader_settings"][name]
        assert set(settings["offered_tools"]) == EXPECTED_TOOLS
        assert settings["guidance"] == dict(source=source, sha256=hashlib.sha256(text.encode()).hexdigest(),
                                            characters=len(text))
        assert f"{name} recall guidance" in markdown and settings["guidance"]["sha256"] in markdown
    for cp in views.CHECKPOINTS:
        item = report["checkpoints"][str(cp)]
        assert list(item["views"]) == [*views.PAIRED_VIEWS[:-1], *names]
        assert item["snapshot_sha256"] == views.digest(run / f"cp-{cp}" / "store" / "lcm.db")
        for name in names:
            summary = views.load(run / "views" / name / f"cp-{cp}" / "summary.json")
            assert summary["isolation"] == dict.fromkeys(
                ["snapshot_sha256_before_probes", "snapshot_sha256_after_probes"], item["snapshot_sha256"])
            assert summary["guidance"] == report["open_reader_settings"][name]["guidance"]
            assert (out / "scores" / f"cp-{cp}-{name}.json").is_file()
            assert item["flips"][name] == dict(open_only=[], plain_only=[], comparable=60)
            assert len(item["open_tools"][name]) == 69
            assert all(batch["calls"] == 1 for batch in item["open_tools"][name].values())
            assert item["views"][name]["tool_totals"] == {"rejected": 0, "refused": 0}
            assert f"{cp} {name}" in markdown and f"{name} — Open-only correct" in markdown
            assert f"{name} tool totals — rejected 0, refused 0." in markdown


@pytest.mark.parametrize("checkpoints", [[], ["--checkpoints", "176"]])
def test_standalone_open_summary_records_reader_settings(tmp_path, seed_env, checkpoints):
    env = dict(seed_env, TRACK_S_OUT=str(tmp_path), S2_RUN_ROOT=str(tmp_path))
    arm = views.OPEN
    runner = TRACK / "s2" / "run_s_lcmx.py"
    result = subprocess.run(
        [sys.executable, "-B", "-c", VIEW_REPLAY, "standalone", str(runner), "--arm", arm,
         "--seed", "1", "--lane", "fake", "--reader", "fake", "--batches", "1", *checkpoints],
        env=env, capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    run = tmp_path / arm / "seed-1" / "1"
    summaries = [run / "summary.json"]
    if checkpoints:
        summaries.append(run / "cp-176" / "summary.json")
    policy = (TRACK.parents[3] / "skills/hermes-lcm/references/recall-policy.md").read_text(encoding="utf-8").strip()
    for path in summaries:
        summary = views.load(path)
        assert set(summary["offered_tools"]) == EXPECTED_TOOLS
        assert summary["guidance"] == dict(source="product recall policy", sha256=hashlib.sha256(policy.encode()).hexdigest(),
                                          characters=len(policy))


def material_requiring_payload_expansion(source, destination):
    shutil.copytree(source, destination)
    transcript = destination / "transcript.jsonl"
    facts = views.load(destination / "facts.json")
    fact = next(fact for fact in facts if fact["id"] == "S1-F11-2")
    rows = [json.loads(line) for line in transcript.read_text().splitlines()]
    row = rows[fact["row_index"]]
    marker = "[S1-F11-2; fixture beacon-1-11-2]"
    content = row["content"]
    assert content.index(marker) > 2000
    # Leave the value in place and move the search label outside its grep snippet.
    row["content"] = content[:1000] + marker + content[1000:].replace(marker, "", 1)
    fx.wl(transcript, rows)
    manifest_path = destination / "material.manifest.json"
    manifest = views.load(manifest_path)
    manifest["shas"][transcript.name] = views.digest(transcript)
    fx.wj(manifest_path, manifest)


@pytest.mark.parametrize(("mode", "reader_name", "exit_code"),
                         [("partial", "oracle", 3), ("window", "fake", 0), ("failed-view", "fake", 1)])
def test_driver_reports_partial_unavailable_and_failed_views(
        mode, reader_name, exit_code, tmp_path, monkeypatch, seed_env):
    out = tmp_path / "out"
    run_root = out / "lcmx-runs" / views.PAIRED_ARM / "seed-1" / "views"
    for key in ("TRACK_S_MATERIAL", "S2_PRODUCT_WORKTREE", "S2_PRODUCT_SHA"):
        monkeypatch.setenv(key, seed_env[key])
    if mode == "partial":
        material = tmp_path / "material"
        material_requiring_payload_expansion(Path(seed_env["TRACK_S_MATERIAL"]) / "seed-1", material / "seed-1")
        monkeypatch.setenv("TRACK_S_MATERIAL", str(material))
    real_run = subprocess.run

    def replay(cmd, **kwargs):
        result = real_run([*cmd[:2], "-c", VIEW_REPLAY, mode, *cmd[2:]], timeout=ONE_GUIDANCE_TIMEOUT_S, **kwargs)
        if mode == "failed-view":
            summary_path = run_root / "views" / "C1" / "cp-304" / "summary.json"
            summary = views.load(summary_path)
            summary["status"] = "FAILED"
            fx.wj(summary_path, summary)
            raise subprocess.CalledProcessError(1, cmd)
        return result

    monkeypatch.setattr(views.subprocess, "run", replay)
    args = ["--seed", "1", "--out", str(out), "--lane", "fake", "--reader", reader_name]
    guidance = "Use the fixture index. café\r\n"
    if mode == "window":
        path = tmp_path / "guidance.txt"
        path.write_bytes(guidance.encode())
        args += ["--guidance-file", str(path)]
    assert views.main(args) == exit_code
    report = views.load(out / "views.json")
    markdown = (out / "views.md").read_text()
    for cp in ("176", "304"):
        cells = report["checkpoints"][cp]["views"]
        if mode == "partial":
            opened = cells[views.OPEN]
            failed_key = "S1-B0.S1-F11-1"
            assert opened["status"] == "PARTIAL"
            # A re-asked probe counts with its plain batch, which still has answers: no failed batch.
            assert opened["failed_batch_count"] == 0
            assert opened["failed_batches"] == {}
            assert opened["unscored_probes"] == {"S1-F11-1": "tool budget spent"}
            assert opened["scorecard"] is None
            assert opened["raw_scorecard"] == f"scores/cp-{cp}-{views.OPEN}.raw.json"
            scores = views.load(out / opened["raw_scorecard"])
            assert not (out / "scores" / f"cp-{cp}-{views.OPEN}.json").exists()
            opened_run = run_root / "views" / views.OPEN / f"cp-{cp}"
            rows = [json.loads(line) for line in
                    (opened_run / "results.jsonl").read_text().splitlines()]
            [failed] = [row for row in rows if row["batch_id"] == failed_key]
            assert failed["answer"] is None and failed["second_pass"]["budget_spent"]
            assert not scores["probes"][failed["probe_id"]].get("success")
            # A change in literal reach or correct counts flags a fixture, tool or scorer
            # regression. Open needs both store-ID and externalized-reference expansion.
            for name, correct, scored in (("C0", 60, 60), ("C1", 0, 60),
                                          (views.PAIRED_ARM, 0, 60), (views.OPEN, 59, 59)):
                assert cells[name]["total"] == dict(literal=correct, correct=correct, right_value_given=correct,
                                                    scheduled=60, scored=scored)
            calls = [call for receipt in (opened_run / "answers").glob("S1-B3.*.json")
                     for attempt in views.load(receipt)["attempts"]
                     for call in attempt["tool_log"] if call["tool"] == "lcm_expand" and call["status"] == "OK"]
            assert {key for call in calls for key in call["args"]} >= {"store_id", "externalized_ref"}
            assert report["checkpoints"][cp]["open_tools"][failed_key]["cap_hit"]
            assert "Failed batches" in markdown and "S1-F11-1: tool budget spent" in markdown
            assert "Only the unfiltered scorecard" in markdown and opened["raw_scorecard"] in markdown
        elif mode == "window":
            opened = f"{views.OPEN}@guidance"
            [settings] = report["open_reader_settings"].values()
            assert settings["guidance"] == dict(source="file", sha256=hashlib.sha256(guidance.encode()).hexdigest(),
                                                characters=len(guidance))
            assert tuple(cells) == (*views.PAIRED_VIEWS[:-1], opened)
            assert (out / "scores" / f"cp-{cp}-{opened}.json").is_file()
            assert cells["C0"]["status"] == "UNAVAILABLE"
            assert "C0 context" in cells["C0"]["reason"]
            assert all(cell["status"] == "OK" for name, cell in cells.items() if name != "C0")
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


@pytest.mark.parametrize("direct", [False, True])
def test_oracle_opens_externalized_payload(direct):
    oracle = OracleReader((("P1", "What was fixture label-1?", "exact-value"),))
    calls = []

    def handle(tool, args):
        calls.append((tool, args))
        return json.dumps(next(responses))

    hit = {"ref": "payload.json"} if direct else {"store_id": 42}
    row_reply = [] if direct else [{"source_type": "raw_message", "externalized_ref": "payload.json"}]
    responses = iter([{"results": [hit, {"store_id": 99}]}, *row_reply,
                      {"source_type": "externalized_payload", "content": "exact-value"}])
    got, meta = reader.answer(oracle, "", [], "P1: What?", SimpleNamespace(handle_tool_call=handle))
    row_call = [] if direct else [("lcm_expand", {"store_id": 42})]
    assert calls == [("lcm_grep", {"query": "label-1", "content_scope": "both"}), *row_call,
                     ("lcm_expand", {"externalized_ref": "payload.json"})]
    assert got == {"P1": "exact-value"}
    assert [entry["status"] for entry in meta["tool_log"]] == ["OK"] * len(calls)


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
            fx.wj(run / f"cp-{cp}" / "frozen-summaries.json", dict(nodes=[]))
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
            assert opened["total"] == {"correct": 2, "right_value_given": 2, "scheduled": 6, "scored": 3}
            assert opened["facts_not_scored"] == 3
            why = "reader returned no answers" if mode == "partial_blank" else "RuntimeError: planted usage limit"
            assert opened["failed_batches"] == {"X-B0": [why]}
            assert "| 2/3, 2/3 |" in markdown and "3 facts not scored across 1 failed batch" in markdown
            assert f"X-B0: {why}" in markdown
            assert checkpoint["flips"] == {"open_only": ["X-F3"], "plain_only": ["X-F4"], "comparable": 3}
            continue
        assert opened["status"] == "FAILED"
        assert opened["total"] == {"correct": None, "right_value_given": None, "scheduled": 6, "scored": 0}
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


@pytest.mark.parametrize("location", ["views.json", "summary.json", "cp-176/summary.json"])
@pytest.mark.parametrize(("change", "expected"), [
    ("same", set()),
    ("tools", {"offered_tools"}),
    ("guidance", {"guidance.sha256"}),
    ("legacy", {"offered_tools", "guidance.sha256"}),
])
def test_release_comparison_flags_incompatible_open_settings(tmp_path, capsys, location, change, expected):
    base, candidate = tmp_path / "base", tmp_path / "candidate"
    settings = dict(offered_tools=sorted(EXPECTED_TOOLS), guidance={"sha256": "a" * 64})
    old = copy.deepcopy(settings)
    if change == "tools":
        old["offered_tools"].remove("lcm_expand")
    elif change == "guidance":
        old["guidance"]["sha256"] = "b" * 64
    elif change == "legacy":
        old = {}
    if location != "views.json":
        old["arm"] = settings["arm"] = {"name": views.OPEN, "open": True}
    fx.wj(base / location, old)
    fx.wj(candidate / location, settings)
    receipt = tmp_path / "compare.json"
    assert compare_main([str(base), str(candidate), "--out", str(receipt)]) == bool(expected)
    prefix = f"{location}:" if "/" in location else ""
    assert set(views.load(receipt).get("reader_setting_diffs", {})) == {prefix + field for field in expected}
    assert ("incomparable reader settings" in capsys.readouterr().out) == bool(expected)


@pytest.mark.parametrize("metadata", [
    {"status": "DONE", "population": "full-stream", "prefix60k": None},
    {"status": "DONE", "population": "prefix60k", "prefix60k": {}},
    {"status": "UNSUPPORTED"},
])
def test_probe_free_open_run_compares_without_reader_settings(tmp_path, metadata):
    fx.wj(tmp_path / "summary.json", {"arm": {"name": views.OPEN, "open": True}, **metadata})
    assert compare_release_rows(tmp_path, tmp_path)["passed"]


@pytest.mark.parametrize("location", ["summary.json", "cp-176/summary.json"])
def test_scored_open_run_requires_reader_settings_on_both_sides(tmp_path, location):
    base, candidate = tmp_path / "base", tmp_path / "candidate"
    summary = {"arm": {"name": views.OPEN, "open": True}, "status": "DONE", "reader_readback": {}}
    fx.wj(base / location, summary)
    missing = compare_release_rows(base, base)
    prefix = f"{location}:" if "/" in location else ""
    assert not missing["passed"]
    assert set(missing["reader_setting_diffs"]) == {prefix + field for field in ("offered_tools", "guidance.sha256")}

    fx.wj(base / location, dict(summary, offered_tools=[], guidance={"sha256": "a" * 64}))
    fx.wj(candidate / location, dict(summary, offered_tools=[]))
    one_sided = compare_release_rows(base, candidate)
    assert not one_sided["passed"]
    assert one_sided["reader_setting_diffs"] == {prefix + "guidance.sha256": {"base": "a" * 64, "candidate": None}}


@pytest.mark.parametrize("change", ["offered_tools", "guidance.sha256", "reader", "lane", "material_sha256"])
def test_plain_baseline_uses_only_plain_settings(tmp_path, monkeypatch, checkpoint_fixture, change):
    directories, out, _ = checkpoint_fixture
    baseline, material = tmp_path / "baseline", tmp_path / "seed-x"
    run = out / "lcmx-runs" / views.PAIRED_ARM / material.name / "views"
    material_sha = views.digest(material / "material.manifest.json")
    settings = dict(offered_tools=sorted(EXPECTED_TOOLS),
                    guidance=dict(source="file", sha256="a" * 64, characters=12))
    report = dict(seed=1, reader="fake", lane="fake", material_sha256=material_sha, checkpoints={})
    old = copy.deepcopy({**report, **settings})
    old["checkpoints"]["176"] = {"views": {views.PAIRED_ARM: {"status": "OK"}}}
    open_mismatch = change in ("offered_tools", "guidance.sha256")
    if change == "offered_tools":
        old[change].remove("lcm_expand")
    elif change == "guidance.sha256":
        old["guidance"]["sha256"] = "b" * 64
    else:
        old[change] = "different"
    fx.wj(baseline / "views.json", old)
    plain_dir = directories[views.PAIRED_ARM]
    summary = views.load(plain_dir / "summary.json")
    fx.wj(plain_dir / "summary.json", dict(summary, reader_readback={"model": "FAKE"}))
    if open_mismatch:
        fx.wj(baseline / "scores" / f"cp-176-{views.PAIRED_ARM}.json",
              views.score(material, plain_dir, views.PAIRED_ARM))

    def replay(*_args, **_kwargs):
        shutil.copytree(tmp_path / "run", run)
        fx.wj(run / "summary.json", settings)

    monkeypatch.setattr(views.subprocess, "run", replay)
    monkeypatch.setattr(views, "CHECKPOINTS", (176,))
    args = SimpleNamespace(seed=1, lane="fake", reader="fake", baseline=baseline, guidance_views={})
    views.replay_checkpoints(args, report, out, material, material_sha, {}, views.load(material / "facts.json"))
    assert "error" not in report
    checkpoint = report["checkpoints"][176]
    assert checkpoint["views"][views.PAIRED_ARM]["status"] == "OK"
    markdown = views.markdown(report)
    if open_mismatch:
        assert set(report["open_baseline_mismatches"]) == {change}
        assert checkpoint["plain_baseline"]["matching_probes"] > 0
        assert f"Open-view baseline settings differ ({change})" in markdown and "Plain baseline matched" in markdown
    else:
        assert "open_baseline_mismatches" not in report
        assert checkpoint["plain_baseline"] == dict(status="SKIPPED", reason=f"Plain-view baseline settings differ ({change}).")
        assert f"Plain baseline comparison skipped. Plain-view baseline settings differ ({change})" in markdown


@pytest.mark.parametrize("change", [None, "offered_tools", "guidance.sha256"])
def test_comparison_checks_each_labelled_open_view(tmp_path, change):
    base, candidate = tmp_path / "base", tmp_path / "candidate"
    names = [f"{views.OPEN}@{label}" for label in ("short", "policy")]
    settings = {name: dict(offered_tools=sorted(EXPECTED_TOOLS), guidance={"sha256": value * 64})
                for name, value in zip(names, "ab")}
    changed = copy.deepcopy(settings)
    if change == "offered_tools":
        changed[names[0]][change].remove("lcm_expand")
    elif change:
        changed[names[0]]["guidance"]["sha256"] = "c" * 64
    fx.wj(base / "views.json", {"open_reader_settings": settings})
    fx.wj(candidate / "views.json", {"open_reader_settings": changed})
    receipt = compare_release_rows(base, candidate)
    assert receipt["passed"] == (change is None)
    assert set(receipt.get("reader_setting_diffs", {})) == ({f"{names[0]}:{change}"} if change else set())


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
    fx.wj(run / "cp-176" / "frozen-summaries.json", dict(nodes=[]))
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


@pytest.mark.parametrize(("status", "has_scorecard"), [
    ("PARTIAL", False), ("PARTIAL", True), ("FAILED", False), ("UNAVAILABLE", True),
])
def test_driver_skips_unusable_plain_baseline(checkpoint_fixture, tmp_path, status, has_scorecard):
    directories, out, report = checkpoint_fixture
    baseline = tmp_path / "baseline"
    fx.wj(baseline / "views.json", {"checkpoints": {"176": {"views": {views.PAIRED_ARM: {"status": status}}}}})
    if has_scorecard:
        card = views.score(tmp_path / "seed-x", directories[views.PAIRED_ARM], views.PAIRED_ARM)
        card["metrics"]["facts_kept"]["correct"] -= 1
        fx.wj(baseline / "scores" / f"cp-176-{views.PAIRED_ARM}.json", card)
    checkpoint = report(baseline)
    assert checkpoint["views"][views.PAIRED_ARM]["status"] == "OK"
    assert (out / "scores" / f"cp-176-{views.PAIRED_ARM}.json").is_file()
    assert checkpoint["plain_baseline"] == dict(status="SKIPPED", reason=f"Baseline plain view was {status}.")
    markdown = views.markdown(dict(seed=1, lane="fake", reader="fake", checkpoints={176: checkpoint}))
    assert f"Plain baseline comparison skipped. Baseline plain view was {status}." in markdown


@pytest.mark.parametrize(("answer", "strict", "right_value"), [
    ("snapshot-gamma", False, True),
    ("`snapshot-gamma` because cursors mixed", False, True),
    ("snapshot-gamma or mutable-gamma", False, False),
    ("snapshot-gamma because cursors mixed", True, True),
    ("snapshot-gamma because cursors mixed. Previously mutable-gamma.", True, False),
    ("snapshot-delta", False, False),
])
def test_right_value_diagnostic_preserves_kit_strict_score(checkpoint_fixture, answer, strict, right_value):
    directories, out, report = checkpoint_fixture
    directory = directories[views.OPEN]
    rows = saved_rows(directory)
    next(row for row in rows if row["probe_id"] == "X-F2")["answer"] = answer
    fx.wl(directory / "results.jsonl", rows)
    checkpoint = report()
    opened = checkpoint["views"][views.OPEN]
    card = views.load(out / "scores" / f"cp-176-{views.OPEN}.json")
    assert card["probes"]["X-F2"]["success"] is strict
    assert card["metrics"]["facts_kept"]["correct"] == opened["total"]["correct"] == 5 + strict
    assert opened["total"]["right_value_given"] == 5 + right_value
    assert opened["by_class"]["superseded_value"] == dict(
        correct=int(strict), right_value_given=int(right_value), scheduled=1, scored=1)
    markdown = views.markdown(dict(seed=1, lane="fake", reader="fake", checkpoints={176: checkpoint}))
    assert f"| {int(strict)}/1, {int(right_value)}/1 |" in markdown


def test_open_tool_totals_sum_refused_and_rejected_calls(checkpoint_fixture):
    directories, _, report = checkpoint_fixture
    answers = directories[views.OPEN] / "answers"
    fx.wj(answers / "first.json", {"batch": "X-B0", "attempts": [
        {"tool_log": [{"status": "OK"}, {"status": "REFUSED"}, {"status": "REJECTED"}], "budget_refusals": 2},
    ]})
    fx.wj(answers / "second.json", {"batch": "X-B1", "attempts": [
        {"tool_log": [{"status": "REJECTED"}, {"status": "REJECTED"}]},
        {"tool_log": [{"status": "REFUSED"}]},
    ]})
    checkpoint = report()
    serial = json.loads(json.dumps(checkpoint))
    assert serial["views"][views.OPEN]["tool_totals"] == {"rejected": 3, "refused": 4}
    markdown = views.markdown(dict(seed=1, lane="fake", reader="fake", checkpoints={176: checkpoint}))
    assert f"{views.OPEN} tool totals — rejected 3, refused 4." in markdown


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
    assert opened["total"] == {"correct": 5, "right_value_given": 5, "scheduled": 6, "scored": 5}
    assert opened["facts_not_scored"] == 1
    assert opened["unscored_probes"] == {"X-F1": error, "X-T0": error}
    assert opened["failed_batches"] == {}
    assert result["flips"]["comparable"] == 5
    assert views.load(out / "scores" / f"cp-176-{views.OPEN}.raw.json")["probes"]["X-F0"]["success"]
    assert result["views"]["C0"]["total"]["scored"] == 6


@pytest.mark.parametrize("requests_tool", [False, True])
def test_b4_zero_budget_reread_excludes_only_its_probe(
        monkeypatch, probe_fixture, checkpoint_fixture, requests_tool):
    runner, run = probe_fixture
    run.args.paired_views = True
    directories, _, report = checkpoint_fixture
    run.dir = directories[views.OPEN]
    initial = saved_rows(run.dir)
    plain = [dict(r, answer="I don't know." if r["probe_id"] == "X-F1" else r["answer"])
             for r in initial if r["probe_id"] in {"X-F0", "X-F1"}]
    run.plain_results = {176: plain}
    probes = [dict(id=r["probe_id"], kind="canary", expect="value", gold=r["gold"], text="What?") for r in plain]
    monkeypatch.setattr(runner, "batches_for", lambda *_: [dict(id="X-B0", text="", probes=probes)])
    budgets = []
    real_answer = runner.R.answer_single

    def answer(*args, tool_budget):
        budgets.append(tool_budget)
        if len(budgets) == 1:
            error = RuntimeError("interrupted after 20 tool calls")
            error.answer_meta = dict(tool_calls=20, tool_log=[{"status": "OK"}] * 20,
                                     reader_calls=[{"completion_tokens": 8192}])
            raise error
        return real_answer(*args, tool_budget=tool_budget)

    reply = {"tool": "lcm_grep"} if requests_tool else {"answer": fx.GOOD["X-F1"]}
    scripted = SimpleNamespace(ask=lambda *_: (json.dumps(reply), {}), readback={})
    monkeypatch.setattr(runner.R, "answer_single", answer)
    src = {"db": None, "home": None, "sids": ["s"], "row": 176, "dir": run.dir}
    by_id = {row["probe_id"]: row for row in runner.probe(run, [], scripted, True, src)}
    assert budgets == [20, 0]
    assert by_id["X-F0"]["second_pass"] == {"asked": False}
    assert by_id["X-F0"]["answer"] == fx.GOOD["X-F0"]
    updated = by_id["X-F1"]
    assert updated["second_pass"]["budget_spent"] == requests_tool
    assert updated["answer"] == (None if requests_tool else fx.GOOD["X-F1"])
    fx.wl(run.dir / "results.jsonl", [by_id.get(r["probe_id"], r) for r in initial])

    result = report()
    opened = result["views"][views.OPEN]
    assert opened["status"] == ("PARTIAL" if requests_tool else "OK")
    assert opened.get("unscored_probes", {}) == ({"X-F1": "tool budget spent"} if requests_tool else {})
    assert opened["total"]["correct"] == result["flips"]["comparable"] == 6 - requests_tool
    assert result["open_tools"]["X-B0.X-F1"] == dict(calls=20, dispatched=20, rejected=0,
                                                     refused=2 * requests_tool, cap_hit=requests_tool)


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
    assert result["views"][views.OPEN]["total"] == dict(correct=None, right_value_given=None, scheduled=6, scored=0)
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


@pytest.mark.parametrize(("content", "error"), [
    (None, "cannot read UTF-8 guidance"),
    (b"\xff", "cannot read UTF-8 guidance"),
    (("é" * 16_001).encode(), "guidance exceeds 16,000 characters"),
])
def test_invalid_guidance_fails_before_output_or_replay(tmp_path, monkeypatch, capsys, content, error):
    path, out = tmp_path / "guidance.txt", tmp_path / "out"
    first = tmp_path / "first.txt"
    first.write_text("Use the fixture index.")
    if content is not None:
        path.write_bytes(content)
    monkeypatch.setattr(views.subprocess, "run", lambda *_, **__: pytest.fail("invalid guidance started a replay"))
    with pytest.raises(SystemExit) as exc:
        views.main(["--seed", "1", "--out", str(out), "--lane", "fake", "--reader", "fake",
                    "--guidance-file", str(first), "--guidance-file", str(path)])
    assert exc.value.code == 2
    assert error in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize(("label", "error"), [
    ("guidance", "duplicate label"), ("policy", "reserved label"), ("two words", "invalid or reserved label"),
])
def test_invalid_guidance_label_fails_before_output_or_replay(tmp_path, monkeypatch, capsys, label, error):
    path, out = tmp_path / "guidance.txt", tmp_path / "out"
    path.write_text("Use the fixture index.")
    monkeypatch.setattr(views.subprocess, "run", lambda *_, **__: pytest.fail("invalid label started a replay"))
    with pytest.raises(SystemExit) as exc:
        views.main(["--seed", "1", "--out", str(out), "--lane", "fake", "--reader", "fake",
                    "--guidance-file", str(path), "--guidance-file", f"{label}={path}"])
    assert exc.value.code == 2
    assert error in capsys.readouterr().err
    assert not out.exists()


def test_default_open_frame_uses_product_policy(probe_fixture):
    runner, run = probe_fixture
    policy = "Default product policy text."
    run.m.guidance.get_recall_policy = lambda: policy
    frames = []

    def ask(_system, _view, turns, _replies):
        frames.extend(turns)
        return '{"P":"yes"}', {}

    [row] = runner.probe(run, [], SimpleNamespace(ask=ask, readback={}), True)
    assert row["answer"] == "yes"
    assert frames == [
        "You may search the compacted conversation history with these tools before answering:\n[]"
        "\n\nRecall guidance:\nDefault product policy text."
        '\n\nTo call a tool reply with ONLY {"tool": "<name>", "args": {...}}. '
        "When done follow the answer format in the probe batch.\n\nProbe batch:\n\nP: What?"
    ]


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
    assert full["total"] == dict(correct=3, right_value_given=3, scheduled=6, scored=3)
    assert full["unscored_probes"] == dict.fromkeys(fx.BATCHES[0], "does not fit")
    assert "X-F1: does not fit" in views.markdown(
        dict(seed=1, lane="codex-sol", reader="sol-low", checkpoints={176: result}))
    assert (out / "scores" / "cp-176-C0.raw.json").exists()
    assert not (out / "scores" / "cp-176-C0.json").exists()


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
