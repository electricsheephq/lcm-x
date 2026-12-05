"""Offline checks for the Track S single-ask views and report."""

from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
from types import SimpleNamespace

import pytest
from test_eval2_harness import TRACK, module
from test_track_s_views import probe_fixture as probe_fixture
from test_track_s_views import seed_env as seed_env

import run_views as views


CASES = (
    ("prompt_right", "Build ABCDEF123456", 0),
    ("searched_right", "Build abcdef123457", 1),
    ("searched_wrong", "The earlier build 8123456", 1),
    ("searched_abstain", " I don’t know. ", 1),
    ("abstain_no_search", "I don't know.", 0),
    ("no_search_general", "Same as before", 0),
    ("no_search_wrong", "Another build 998876543", 0),
)


@pytest.fixture
def outcome_inputs():
    facts = [
        dict(id=f"F{i}", value=f"abcdef12345{i + 6:x} because 1234567", stale="8123456 because abcdef765432",
             answer=f"abcdef12345{i + 6:x} because 1234567")
        for i in range(len(CASES))
    ]
    facts.append(dict(id="other", value="998876543", stale="aabbccddeeff", answer="998876543"))
    rows = [
        dict(probe_id=f"F{i}", probe_kind="canary", answer=answer, plain_answer="Earlier plain reply.",
             single_ask=dict(asked=True, tool_calls=calls, tools={"lcm_grep": calls} if calls else {},
                             protocol_retries=0, reader_calls=1 + calls, tokens_read_back=8 * calls, wall_s=0.1))
        for i, (_, answer, calls) in enumerate(CASES)
    ]
    rows.extend([
        dict(probe_id="T1", probe_kind="trap", answer="aabbccddeeff"),
        dict(probe_id="T2", probe_kind="trap", answer="I don’t know."),
    ])
    strict = dict.fromkeys((f"F{i}" for i in range(len(CASES))), False)
    strict["F0"] = True
    right_value = dict(strict, F1=True)
    coverage = dict(facts=[dict(id="F1", gold_in_view=True), dict(id="F2", gold_in_view=False),
                           dict(id="F4", gold_in_view=True), dict(id="T1", gold_in_view=True)])
    return facts, rows, strict, right_value, coverage


def test_outcome_classes_over_search_traps_and_card_count(outcome_inputs):
    report = views.single_ask_outcomes(*outcome_inputs)
    assert report["status"] == "OK"
    assert report["classes"] == dict.fromkeys((case[0] for case in CASES), 1)
    assert report["sum_check"] == "classes sum to 7 of 7 scored"
    assert report["right"] == report["right_value"] == 2 and report["strict"] == 1
    # The card v11 count looks only for a token from the current value.
    facts, rows, scored, *_ = outcome_inputs
    card_count = sum(
        any(token in row["answer"].lower() for token in re.findall(
            r"[0-9a-f]{12,}|\d{7,}", fact["value"].split(" because ", 1)[0].lower()))
        for fact, row in zip(facts, rows) if fact["id"] in scored
    )
    assert report["own_value"] == card_count
    assert report["over_search"] == dict(facts=1, calls=1, probes=[
        dict(probe="F1", answer=rows[1]["answer"], tool_calls=1),
    ])
    assert report["traps"] == [
        dict(probe="T1", answer="aabbccddeeff", abstain=False, carries_value=True),
        dict(probe="T2", answer="I don’t know.", abstain=True, carries_value=False),
    ]
    assert report["tools"] == {"lcm_grep": 3}
    assert [row["probe"] for row in report["misses"]] == ["F2", "F3", "F4", "F5", "F6"]


@pytest.mark.parametrize(("answer", "right", "outcome"), [
    ("abcdef123456 8123456", False, "no_search_wrong"),
    ("abcdef123456 998876543", False, "no_search_wrong"),
    ("abcdef123456 aabbccddeeff", False, "no_search_wrong"),
    ("ABCDEF123456 abcdef765432", True, "prompt_right"),
    ("1234567", False, "no_search_general"),
])
def test_right_excludes_stale_and_other_fact_tokens(outcome_inputs, answer, right, outcome):
    facts, rows, strict, right_value, coverage = outcome_inputs
    facts = [facts[0], facts[-1]]
    rows[0]["answer"] = answer
    report = views.single_ask_outcomes(facts, rows[:1], {"F0": strict["F0"]},
                                       {"F0": right_value["F0"]}, coverage)
    assert report["right"] == right
    assert report["classes"][outcome] == 1
    assert report["own_value"] == ("abcdef123456" in answer.lower())


def test_missing_scored_fact_fails_view(outcome_inputs):
    facts, rows, strict, right_value, coverage = outcome_inputs
    report = views.single_ask_outcomes(facts, rows[1:], strict, right_value, coverage)
    assert report["status"] == "FAILED"
    assert report["sum_check"] == "classes sum to 6 of 7 scored"
    assert "F0" in report["reason"]


@pytest.mark.parametrize("coverage", [
    {"error": "fixture coverage failure", "facts": [{"id": "F1", "gold_in_view": True}]},
    {"facts": []},
    {},
])
def test_over_search_is_unavailable_without_coverage(outcome_inputs, coverage):
    facts, rows, strict, right_value, _ = outcome_inputs
    details = views.single_ask_outcomes(facts, rows, strict, right_value, coverage)
    over = details["over_search"]
    assert set(over) == {"available", "reason"}
    assert over["available"] is False
    assert over["reason"]
    report = {"checkpoints": {304: {"views": {views.OPEN: {"single_ask": details}}}}}
    markdown = "\n".join(views.single_ask_markdown(report))
    assert "over-search unavailable: coverage failed" in markdown
    assert "in-view facts" not in markdown


@pytest.mark.parametrize(("flags", "message"), [
    (["--single-ask"], "--single-ask requires --no-controls"),
    (["--no-controls", "--exact-call-view"], "--exact-call-view requires --single-ask"),
    (["--no-controls", "--single-ask", "--default-guidance"], "--single-ask uses the product recall policy"),
])
def test_views_refuse_flags(tmp_path, monkeypatch, capsys, flags, message):
    monkeypatch.setenv("TRACK_S_MATERIAL", str(tmp_path))
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as exc:
        views.main(["--seed", "1", "--out", str(out), "--lane", "fake", "--reader", "fake", *flags])
    assert exc.value.code == 2
    assert message in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize(("flags", "message"), [
    (["--single-ask"], "--single-ask requires --paired-views"),
    (["--exact-call-view"], "--exact-call-view requires --single-ask"),
])
def test_driver_refuses_flags(tmp_path, monkeypatch, capsys, flags, message):
    driver = module(TRACK / "s2/run_s_lcmx.py", monkeypatch, tmp_path)
    monkeypatch.setattr(sys, "argv", ["driver", "--arm", views.PAIRED_ARM, "--seed", "1", "--lane", "fake", *flags])
    with pytest.raises(SystemExit) as exc:
        driver.main()
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


def test_single_ask_reads_every_probe_and_retries_only_protocol_failures(tmp_path, monkeypatch, probe_fixture):
    driver, run = probe_fixture
    run.args.paired_views = run.args.single_ask = True
    kinds = ("canary", "trap", "continuity", "state")
    probes = [dict(id=f"P{i}", kind=kind, text="What?", expect="value", gold="yes")
              for i, kind in enumerate(kinds)]
    monkeypatch.setattr(driver, "batches_for", lambda *_: [dict(id="B", text="", probes=probes)])
    run.plain_results = {304: [dict(probe_id=p["id"], batch_id="B", answer="plain", gold="yes") for p in probes]}

    def clone(_, __, path, *, frozen):
        assert frozen
        path.mkdir(parents=True)
        db = path / "lcm.db"
        db.write_bytes(b"fixture database")
        return db, path

    monkeypatch.setattr(driver, "clone_store", clone)
    run.m.engine.LCMEngine.get_tool_schemas = lambda _: [{"name": "lcm_grep"}]
    monkeypatch.setattr(driver, "new_engine", lambda *_, **__: SimpleNamespace(
        get_status=dict, shutdown=lambda: None, handle_tool_call=lambda *_: '{"match": "yes"}'))
    starts = Counter()

    def ask(_system, _view, turns, replies):
        frame, pid_question = turns[0].split(driver.R.SINGLE_PROBE_SEPARATOR)
        assert "lcm_grep" in frame
        pid = pid_question.split(":")[0]
        if not replies:
            starts[pid] += 1
        if pid == "P2" and starts[pid] == 1:
            return "invalid reply", {}
        if pid == "P3" and not replies:
            return '{"tool": "lcm_grep", "args": {}}', {}
        return json.dumps({"answer": "I don't know" if pid == "P1" else "new"}), {}

    source = dict(db=None, home=None, sids=["s"], dir=tmp_path, row=304)
    rows = driver.probe(run, [], SimpleNamespace(ask=ask, readback={}), True, source)
    assert starts == {"P0": 1, "P1": 1, "P2": 2, "P3": 1}
    assert [row["plain_answer"] for row in rows] == ["plain"] * 4
    assert [row["answer"] for row in rows] == ["new", "I don't know", "new", "new"]
    assert [row["single_ask"]["protocol_retries"] for row in rows] == [0, 0, 1, 0]
    assert all(row["single_ask"]["asked"] for row in rows)
    assert rows[-1]["single_ask"]["tools"] == {"lcm_grep": 1}
    assert rows[-1]["single_ask"]["reader_calls"] == 2
    assert rows[-1]["single_ask"]["tokens_read_back"] == len('{"match": "yes"}')
    assert all(attempt["database"]["size_bytes"] == 16 and attempt["database"]["sha256"]
               for row in rows for attempt in row["clone_databases"] if attempt["database"])
    assert [path.name for path in (tmp_path / "clones").iterdir()] == ["B.P2"]


def test_clone_removal_refuses_outside_path(tmp_path, monkeypatch):
    driver = module(TRACK / "s2/run_s_lcmx.py", monkeypatch, tmp_path)
    store = tmp_path / "store"
    store.mkdir()
    (store / "lcm.db").write_bytes(b"fixture")
    clones = tmp_path / "clones"
    clones.mkdir()
    link = clones / "escape"
    link.symlink_to(store, target_is_directory=True)
    for target in (store, clones, link):
        with pytest.raises(ValueError, match="clones"):
            driver.remove_probe_clone(target, clones)
    assert (store / "lcm.db").read_bytes() == b"fixture"


@pytest.mark.parametrize("fault", ["removal", "receipt", "shutdown"])
def test_clone_cleanup_fault_keeps_the_answer_without_retry(tmp_path, monkeypatch, capsys, probe_fixture, fault):
    driver, run = probe_fixture
    run.args.paired_views = run.args.single_ask = True
    run.plain_results = {304: [dict(probe_id="P", batch_id="B", answer="plain", gold="yes", probe_kind="canary")]}
    reader_calls = []

    def clone(_, __, path, *, frozen):
        assert frozen
        path.mkdir(parents=True)
        db = path / "lcm.db"
        db.write_bytes(b"fixture database")
        return db, path

    def fail(*_):
        raise OSError("fixture cleanup failure")

    def ask(*_):
        reader_calls.append("asked")
        return '{"answer": "new"}', {}

    monkeypatch.setattr(driver, "clone_store", clone)
    if fault == "removal":
        monkeypatch.setattr(driver, "remove_probe_clone", fail)
    elif fault == "receipt":
        monkeypatch.setattr(driver, "file_receipt", fail)
    else:
        monkeypatch.setattr(driver, "new_engine", lambda *_, **__: SimpleNamespace(get_status=dict, shutdown=fail))
    source = dict(db=None, home=None, sids=["s"], dir=tmp_path, row=304)
    rows = driver.probe(run, [], SimpleNamespace(ask=ask, readback={}), True, source)
    row, = rows
    assert reader_calls == ["asked"]
    assert row["single_ask"]["protocol_retries"] == 0
    assert row["answer"] == "new" and row["status"] == "OK"
    assert "fixture cleanup failure" in row["clone_cleanup_error"]
    assert [path.name for path in (tmp_path / "clones").iterdir()] == ["B.P"]
    assert "cleanup failures 1" in capsys.readouterr().out
    details = views.single_ask_outcomes([], rows, {}, {}, {})
    assert details["clone_cleanup_failures"] == 1
    report = {"checkpoints": {304: {"views": {views.OPEN: {"single_ask": details}}}}}
    assert "clone cleanup failures 1" in "\n".join(views.single_ask_markdown(report))


def test_single_ask_preserves_paired_ingest_gates(tmp_path, monkeypatch, seed_env):
    driver = module(TRACK / "s2/run_s_lcmx.py", monkeypatch, tmp_path)
    material = Path(seed_env["TRACK_S_MATERIAL"]) / "seed-1"
    rows = [json.loads(line) for line in (material / "transcript.jsonl").read_text().splitlines()][:305]
    monkeypatch.setattr(driver, "to_msg", lambda row: row)

    def replay(checkpoints, *, single_ask):
        args = SimpleNamespace(run=1, checkpoints=checkpoints, slice=None, prefix60k=False,
                               turn_end_notify=False, single_ask=single_ask)
        product = SimpleNamespace(tokens=SimpleNamespace(count_messages_tokens=len))
        run = driver.Run(product, {"name": views.PAIRED_ARM}, 1, args, material, rows, {}, tmp_path)
        ingested, snapshots = [], []
        run.engine = SimpleNamespace(ingest=lambda view: ingested.append(view[-1]["id"]),
                                     should_compress_preflight=lambda _: False)
        run.snapshot = lambda cp, _: snapshots.append(cp["row_index"])
        run.replay()
        return ingested, snapshots

    paired_gates, paired_snapshots = replay("176,304", single_ask=False)
    single_ask_gates, single_ask_snapshots = replay("304", single_ask=True)
    assert paired_snapshots == [176, 304]
    assert single_ask_snapshots == [304]
    assert rows[176]["id"] in single_ask_gates
    assert single_ask_gates == paired_gates


def test_frozen_clone_opens_wal_snapshot_without_sidecars(tmp_path, monkeypatch):
    driver = module(TRACK / "s2/run_s_lcmx.py", monkeypatch, tmp_path)
    store = tmp_path / "store"
    store.mkdir()
    db = store / "lcm.db"
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
        conn.execute("CREATE TABLE fixture (value)")
        conn.execute("INSERT INTO fixture VALUES ('kept')")
        conn.commit()
    before = {path.name: path.read_bytes() for path in store.iterdir()}
    assert before.keys() == {"lcm.db"}
    clone, _ = driver.clone_store(db, store, tmp_path / "clone", frozen=True)
    assert {path.name: path.read_bytes() for path in store.iterdir()} == before
    with closing(sqlite3.connect(clone)) as conn:
        assert conn.execute("SELECT value FROM fixture").fetchone() == ("kept",)


@pytest.fixture
def rewrite(tmp_path, monkeypatch, seed_env):
    driver = module(TRACK / "s2/run_s_lcmx.py", monkeypatch, tmp_path)
    monkeypatch.setattr(driver.seam, "WORKTREE", Path(seed_env["S2_PRODUCT_WORKTREE"]))
    monkeypatch.setattr(driver.seam, "PINNED", seed_env["S2_PRODUCT_SHA"])
    driver.seam.load_engine(allow_bench_edits=True)
    from s2lib import expand_call
    return expand_call.rewrite


def summary_part(label="Recent", depth=0, node=17):
    return f"[{label} Summary (d{depth}, node {node})]\nSummary café.\n[Expand for details: fixture hint]"


def test_rewrite_three_parts_and_preserve_unrelated_message(rewrite):
    first, second, third = summary_part(), summary_part("Session Arc", 1, 53), summary_part("Durable", 2, 811)
    normal = dict(role="user", content="Leave café and its whitespace alone.\r\n\n")
    view = [dict(role="assistant", content=first + "\n\n---\n\n" + second),
            dict(role="assistant", content=third), normal]
    transformed, receipt = rewrite(view)
    expected = [part.replace("fixture hint]", f'fixture hint — call lcm_expand {{"node_id": {node}}}]')
                for part, node in zip((first, second, third), (17, 53, 811))]
    assert receipt == dict(parts=3, rewritten=3, node_ids=[17, 53, 811])
    assert transformed == [dict(role="assistant", content=expected[0] + "\n\n---\n\n" + expected[1]),
                           dict(role="assistant", content=expected[2]), normal]
    assert view[0]["content"] == first + "\n\n---\n\n" + second


@pytest.mark.parametrize("class_pattern", [True, False], ids=["class-fallback", "missing-pattern"])
def test_rewrite_supports_older_pattern_locations(rewrite, monkeypatch, class_pattern):
    from hermes_lcm import engine

    name = "_LCM_SUMMARY_PART_HEADER_RE"
    pattern = getattr(engine, name)
    monkeypatch.delattr(engine, name)
    if class_pattern:
        monkeypatch.setattr(engine.LCMEngine, name, pattern, raising=False)
    else:
        monkeypatch.delattr(engine.LCMEngine, name, raising=False)
    view = [dict(role="assistant", content=summary_part())]
    if class_pattern:
        transformed, receipt = rewrite(view)
        assert 'call lcm_expand {"node_id": 17}' in transformed[0]["content"]
        assert receipt == dict(parts=1, rewritten=1, node_ids=[17])
    else:
        with pytest.raises(ValueError, match="summary part header pattern"):
            rewrite(view)


@pytest.mark.parametrize("messages", [
    ["ordinary message"],
    ["[Expand for details: orphan]"],
    [summary_part().split("\n[Expand", 1)[0]],
    [summary_part().split("\n[Expand", 1)[0] + "\n\n---\n\n" + summary_part(node=2)],
    [summary_part().split("\n[Expand", 1)[0], "[Expand for details: separate message]"],
    [summary_part() + "\n[Expand for details: duplicate]"],
    [summary_part() + '\n call lcm_expand {"node_id": 17}'],
    [summary_part(), 'call lcm_expand {"node_id": 9}'],
])
def test_rewrite_fails_closed(rewrite, messages):
    with pytest.raises(ValueError):
        rewrite([dict(role="assistant", content=text) for text in messages])


SCRIPTED_REPLAY = """
import json
import runpy
import sys
from pathlib import Path

runner, *args = sys.argv[1:]
sys.path.insert(0, str(Path(runner).parent))
from s2lib import fakes, reader
original = fakes.Reader.ask
views_seen = []

def ask(self, system, view, turns, replies):
    if reader.SINGLE_PROBE_SEPARATOR in turns[0]:
        assert "Recall guidance:" in turns[0] and "lcm_expand" in turns[0]
        exact = any('call lcm_expand {"node_id"' in str(row.get("content")) for row in view)
        if not views_seen or views_seen[-1] != exact:
            views_seen.append(exact)
        assert views_seen in ([False], [False, True])
        if exact and turns[0].split(reader.SINGLE_PROBE_SEPARATOR)[1].startswith("S1-F11-2: "):
            return json.dumps({"answer": "Same as before."}), {"usage": {}}
        return json.dumps({"answer": "I don't know."}), {"usage": {}}
    return original(self, system, view, turns, replies)

fakes.Reader.ask = ask
sys.argv = [runner, *args]
runpy.run_path(runner, run_name="__main__")
"""


def test_single_ask_exact_call_fixture_run(tmp_path, monkeypatch, seed_env):
    out = tmp_path / "out"
    for key in ("TRACK_S_MATERIAL", "S2_PRODUCT_WORKTREE", "S2_PRODUCT_SHA"):
        monkeypatch.setenv(key, seed_env[key])
    run_child = subprocess.run

    def replay(cmd, **kwargs):
        assert "--single-ask" in cmd and "--exact-call-view" in cmd
        assert cmd[cmd.index("--checkpoints") + 1] == "304"
        return run_child([*cmd[:2], "-c", SCRIPTED_REPLAY, *cmd[2:]], timeout=150, **kwargs)

    monkeypatch.setattr(views.subprocess, "run", replay)
    assert views.main(["--seed", "1", "--out", str(out), "--lane", "fake", "--reader", "fake",
                       "--no-controls", "--single-ask", "--exact-call-view"]) == 0
    report = views.load(out / "views.json")
    assert report["checkpoint_rows"] == [304]
    assert list(report["checkpoints"]) == ["304"]
    checkpoint = report["checkpoints"]["304"]
    base, exact = views.OPEN, f"{views.OPEN}@exactcall"
    assert list(checkpoint["views"]) == [views.PAIRED_ARM, base, exact]
    assert checkpoint["status"] == "OK"
    run = out / "lcmx-runs" / views.PAIRED_ARM / "seed-1" / "views"
    snapshot = run / "cp-304"
    store = checkpoint["store"]
    manifest = views.load(snapshot / "store-manifest.json")
    assert store["manifest"] == manifest
    assert manifest["product_head"] == manifest["bench_head"] == seed_env["S2_PRODUCT_SHA"]
    assert manifest["arm"]["name"] == views.PAIRED_ARM and manifest["arm"]["env"]
    assert manifest["summary_route"] == report["summary_route"]
    assert manifest["material_sha256"] == report["material_sha256"]
    assert manifest["frozen_view_sha256"] == views.digest(run / "views" / base / "cp-304/assembled_context.json")

    def file_info(path):
        return dict(sha256=views.digest(path), size_bytes=path.stat().st_size)

    db = snapshot / "store/lcm.db"
    assert manifest["database"] == file_info(db)
    home = snapshot / "store/hermes-home"
    assert manifest["home_files"] == {p.relative_to(home).as_posix(): file_info(p)
                                      for p in home.rglob("*") if p.is_file()}
    assert manifest["home_files"]
    assert manifest["total_size_bytes"] == db.stat().st_size + sum(x["size_bytes"] for x in manifest["home_files"].values())
    assert store["isolation"][base] == store["isolation"][exact] == dict.fromkeys(
        ("snapshot_sha256_before_probes", "snapshot_sha256_after_probes"), views.digest(db))
    settings = report["open_reader_settings"]
    assert settings[base]["guidance"] == settings[exact]["guidance"]
    assert settings[base]["guidance"]["source"] == "product recall policy"
    assert checkpoint["views"][exact]["rewrite"]["rewritten"] == checkpoint["views"][exact]["rewrite"]["parts"] > 0
    assert checkpoint["views"][exact]["single_ask"]["class_changes"] == [
        dict(probe="S1-F11-2", base_class="abstain_no_search", exact_class="no_search_general",
             base_answer="I don't know.", exact_answer="Same as before."),
    ]
    for name in (base, exact):
        cell = checkpoint["views"][name]
        summary = cell["single_ask"]
        assert sum(summary["classes"].values()) == cell["total"]["scored"] == 60
        rows = [json.loads(line) for line in (run / "views" / name / "cp-304/results.jsonl").read_text().splitlines()]
        assert len({row["probe_id"] for row in rows}) == len(rows) == 69
        assert all(row["single_ask"]["reader_calls"] == 1 for row in rows)
    markdown = (out / "views.md").read_text()
    assert "## Single ask" in markdown and "own current value" in markdown
    assert "classes sum to 60 of 60 scored" in markdown
    assert "| Probe | Class | Gold | Answer | Plain answer | Tools |" in markdown
    assert "Class changes" in markdown
    assert "| Right | Strict | Right value | Own value |" in markdown

    receipt_path = run / "views" / exact / "cp-304/summary.json"
    altered = views.load(receipt_path)
    altered["isolation"]["snapshot_sha256_after_probes"] = "different"
    views.write_json(receipt_path, altered)
    material = Path(seed_env["TRACK_S_MATERIAL"]) / "seed-1"
    failed = views.report_checkpoint(run, material, report["material_sha256"], views.load(material / "facts.json"),
                                     out, 304, None, controls=(), open_names=(base, exact), single_ask=True)
    assert failed["status"] == failed["views"][exact]["status"] == "FAILED"
    assert "matching before-and-after" in failed["store"]["error"]
