"""Offline regression tests for Track S reader prompts and paired recall."""

import hashlib
import inspect
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import fixtures as fx
import pytest
import score_s as scorer
from test_eval2_harness import TRACK, module
from test_track_s_views import EXPECTED_TOOLS, THREE_GUIDANCE_TIMEOUT_S
from test_track_s_views import probe_fixture as probe_fixture
from test_track_s_views import seed_env as seed_env

import run_views as views
from s2.s2lib import reader

GOLDEN = Path(__file__).with_name("track_s_batch_prompt_golden.json")
CONTROL_ARMS = ("LCMX-fleet-rc3", "C1", "C0")
BATCH_INSTRUCTIONS = "Reply only as a JSON object mapping each probe id to its answer string (use I don't know for ABSTAIN)."
PREFACE = "Answer from the conversation below only; use no shell or file tools."


@pytest.fixture(autouse=True)
def default_reader_effort(monkeypatch):
    """The golden and preface tests pin the default (low) reader; effort tests set S2_READER_EFFORT themselves."""
    monkeypatch.delenv("S2_READER_EFFORT", raising=False)


def sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stub_codex(monkeypatch, reader_module, reply):
    from s2lib import c1_budget

    calls = []

    def run(cmd, *, cwd, stdin, **_):
        prompt = stdin.read()
        out_index = cmd.index("--output-last-message") + 1
        output = Path(cmd[out_index])
        assert output == cwd.parent / "last.txt"
        output.write_text(json.dumps(reply))
        # The last-message destination is beneath a fresh random directory per call.
        # Hash all argv entries in order with that destination relative to the call directory.
        argv = [*cmd[:out_index], output.relative_to(cwd.parent).as_posix(), *cmd[out_index + 1:]]
        calls.append((argv, prompt))
        return SimpleNamespace(stdout="", stderr="model: gpt-6.1-sol\nreasoning effort: low\n", returncode=0)

    assert reader_module.SolLowReader.MODEL == "gpt-6.1-sol"
    monkeypatch.setattr(c1_budget, "run", run)
    return calls


def control_prompt_hashes(tmp_path, monkeypatch, *, change_preface=False):
    runner = module(TRACK / "s2/run_s_lcmx.py", monkeypatch, tmp_path)
    material = fx.material(tmp_path)
    batches = runner.jlines(material / "probe_batches.jsonl")
    for batch in batches:
        batch["text"] = BATCH_INSTRUCTIONS
        for probe in batch["probes"]:
            probe["expect"] = "ABSTAIN" if probe["kind"] == "trap" else "value"
    fx.wl(material / "probe_batches.jsonl", batches)
    if change_preface:
        original = inspect.getsource(runner.R.AstraLowReader)
        changed = original.replace(PREFACE, PREFACE.replace("Answer", "answer"), 1)
        assert changed != original
        namespace = vars(runner.R).copy()
        exec(compile(changed, "<preface negative control>", "exec"), namespace)
        monkeypatch.setattr(runner.R.SolLowReader, "ask", namespace["AstraLowReader"].ask)

    calls = stub_codex(monkeypatch, runner.R, fx.GOOD | fx.GOOD_CONT)
    monkeypatch.setattr(runner, "clone_store", lambda *_: (None, None))
    monkeypatch.setattr(runner, "apply_env", lambda *_: None)
    monkeypatch.setattr(runner, "new_engine", lambda *_, **__: SimpleNamespace(get_status=dict, shutdown=lambda: None))
    reader = runner.R.SolLowReader(tmp_path / "reader")
    conversation = [{"role": "user", "content": "Fixture record."}, {"role": "assistant", "content": "Fixture tail."}]
    hashes = {}
    for arm, view in zip(CONTROL_ARMS, (conversation[-1:], conversation[-1:], conversation)):
        out = tmp_path / arm
        out.mkdir()
        run = SimpleNamespace(
            db=None, home=None, dir=out, sdir=material, sysmsg={}, system="Fixture system.", receipts_out=[],
            arm=runner.A.resolve(arm), ntok=len, seed="seed-x", run_id="fixture", sid="s", sids=["s"],
            args=SimpleNamespace(reader="sol-low", lane="fake", batches=0, context_length=100, run="test",
                                 paired_views=True),
            m=SimpleNamespace(tokens=SimpleNamespace(count_tokens=len)), rows=[], reader_calls=[], timing_label="test",
        )
        calls.clear()
        runner.probe(run, view, reader, arm == CONTROL_ARMS[0])
        assert len(calls) == 3
        assert all(BATCH_INSTRUCTIONS in prompt and "I don't know" in prompt for _, prompt in calls)
        hashes[arm] = [{"stdin": sha256(prompt), "argv": sha256(json.dumps(argv))} for argv, prompt in calls]
    return hashes


def check_control_golden(actual):
    assert actual == json.loads(GOLDEN.read_text()), "control reader prompt or argv changed"


def test_control_golden(tmp_path, monkeypatch):
    check_control_golden(control_prompt_hashes(tmp_path, monkeypatch))


def test_control_golden_detects_changed_preface(tmp_path, monkeypatch):
    actual = control_prompt_hashes(tmp_path, monkeypatch, change_preface=True)
    with pytest.raises(AssertionError, match="control reader prompt or argv changed"):
        check_control_golden(actual)


def test_single_probe_template_and_tool_result():
    schemas = [{"name": "lcm_grep", "description": "Fixture café"}]
    expected = (
        'These tools read the stored history of the conversation above:\n'
        '[{"name": "lcm_grep", "description": "Fixture café"}]\n\n'
        'Recall guidance:\nUse the fixture index.\n\n'
        'Reply with exactly one JSON object: either one tool call {"tool": "<name>", "args": {...}} '
        'or the final answer {"answer": "<answer string>"} (use I don\'t know for ABSTAIN).\n\n'
        'Question:\nP: What was recorded?'
    )
    dispatches = []
    tool_reply = '{"matches": ["fixture value"]}'

    def handle(tool, args):
        dispatches.append((tool, args))
        return tool_reply

    def ask(system, view, turns, replies):
        assert system == "Fixture" and view == [{"role": "user", "content": "Earlier"}]
        assert turns[0] == expected
        if not replies:
            assert len(turns) == 1
            reply = {"tool": "lcm_grep", "args": {"query": "fixture"}}
        else:
            assert turns[1:] == ["Tool result for lcm_grep:\n" + tool_reply]
            reply = {"answer": "fixture value"}
        return json.dumps(reply), {"usage": {"prompt_tokens": 10}}

    got, meta = reader.answer_single(SimpleNamespace(ask=ask), "Fixture", [{"role": "user", "content": "Earlier"}],
                                     "P", "What was recorded?", SimpleNamespace(handle_tool_call=handle),
                                     schemas, "Use the fixture index.")
    assert got == "fixture value" and meta["attribution"] == "probe"
    assert dispatches == [("lcm_grep", {"query": "fixture"})]
    assert len(meta["reader_calls"]) == 2 and meta["tokens_read_back"] == len(tool_reply)


@pytest.mark.parametrize(("reply", "answer"), [
    ('{"answer": {"P": "nested"}}', "nested"), ("garbled reply", None),
    ('{"answer": {"Q": "other probe"}}', None), ('{"P": "batch reply"}', None), ('{"answer": 123}', "123"),
    ('{"answer": ""}', None), ('{"answer": "  "}', None), ('{"answer": null}', None), ('{"answer": true}', "true"),
])
def test_single_probe_final_answer_forms(reply, answer):
    scripted = SimpleNamespace(ask=lambda *_: (reply, {}))
    got, meta = reader.answer_single(scripted, "", [], "P", "Fixture?", None, [], "")
    assert got == answer
    assert meta["reader_calls"] == [None]


def test_single_probe_refusal_and_budget_exhaustion():
    turns_seen = []
    tool_requests = iter([{"tool": "private_tool", "args": {}}, {"tool": "lcm_grep"}, {"tool": "lcm_grep"}])

    def ask(_, __, turns, ___):
        turns_seen.append(turns[-1])
        return json.dumps(next(tool_requests)), {}

    def handle(*_):
        pytest.fail("A private tool or out-of-budget call was dispatched")

    got, meta = reader.answer_single(SimpleNamespace(ask=ask), "", [], "P", "Fixture?",
                                     SimpleNamespace(handle_tool_call=handle), [], "", tool_budget=1)
    assert got is None and meta["budget_spent"] is True and meta["runaway_guard_hit"] is True
    assert meta["tool_calls"] == 1 and meta["budget_refusals"] == 2
    assert [entry["status"] for entry in meta["tool_log"]] == ["REFUSED"]
    assert turns_seen[1].startswith("Tool result for private_tool:\n")
    assert turns_seen[2] == "Tool budget exhausted. Reply now with the final answer object."


def test_sol_preface_only_switches_on_first_turn(tmp_path, monkeypatch):
    runner = module(TRACK / "s2/run_s_lcmx.py", monkeypatch, tmp_path)
    rdr = runner.R.SolLowReader(tmp_path)
    calls = stub_codex(monkeypatch, runner.R, {"answer": "fixture"})
    for turns, replies in [(["Regular batch"], []),
                           (["Regular batch", reader.SINGLE_PROBE_SEPARATOR], ["{}"]),
                           (["Tools" + reader.SINGLE_PROBE_SEPARATOR + "P: Fixture?"], [])]:
        rdr.ask("", [], turns, replies)
    assert all(prompt.startswith(PREFACE + "\n\n") for _, prompt in calls[:2])
    assert calls[-1][1].startswith(
        "Answer from the conversation below and from the LCM history tools listed after it; use no shell or file tools.\n\n"
    )


@pytest.mark.parametrize("answer", ["I don't know.", "i don’t know", " I\u2003DON’T—KNOW! ",
                                    "I don't know the build id", "", None, 42])
def test_abstain_matches_scorer_normalization(answer):
    assert reader.is_abstain(answer) == (
        isinstance(answer, str) and scorer.normalize(answer) == scorer.normalize("I don't know")
    )


def test_paired_probe_copies_answers_and_retries_only_abstentions(monkeypatch, tmp_path, probe_fixture):
    runner, run = probe_fixture
    run.args.paired_views = True
    run.plain_results = {}
    plain_answers = {
        "P1": "I don't know.", "P2": "i don’t know", "P3": "I don't know the build id", "P4": "",
        "P5": "fixture value", "P6": "I don't know", "P7": "I don't know",
    }
    asked = [dict(id=pid, kind="canary", expect="value", gold="fixture value", text="What?")
             for pid in plain_answers]
    batches = [dict(id="B", text=BATCH_INSTRUCTIONS, probes=asked)]
    monkeypatch.setattr(runner, "batches_for", lambda *_: batches)
    clones, shutdowns, calls = [], [], []

    def clone(_, __, path):
        clones.append(path.name)
        return path / "lcm.db", path

    def new_engine(_, home, *args, **kwargs):
        def shutdown():
            shutdowns.append(home.name)
            if home.name == "B.P2":
                raise RuntimeError("interrupted shutdown")
        return SimpleNamespace(get_status=dict, shutdown=shutdown)

    def single(_, __, ___, pid, *args, tool_budget):
        calls.append((pid, tool_budget))
        tool = "lcm_expand_query" if pid == "P7" and tool_budget == reader.RUNAWAY_GUARD else "lcm_grep"
        meta = dict(reader_calls=[{"prompt_tokens": 10}, {"completion_tokens": 3}], tool_calls=1, tokens_read_back=4,
                    tool_log=[{"tool": tool, "status": "OK"}])
        if pid == "P2":
            if tool_budget == reader.RUNAWAY_GUARD:
                exc = RuntimeError("interrupted reader")
                exc.answer_meta = meta
                raise exc
            return None, meta
        if pid == "P6":
            return None, dict(meta, budget_spent=True, runaway_guard_hit=True, budget_refusals=2)
        if pid == "P7" and tool_budget == reader.RUNAWAY_GUARD:
            return None, meta
        return "fixture value", meta

    monkeypatch.setattr(runner, "clone_store", clone)
    monkeypatch.setattr(runner, "new_engine", new_engine)
    monkeypatch.setattr(runner.R, "answer_single", single, raising=False)
    scripted = SimpleNamespace(ask=lambda *_: (json.dumps(plain_answers), {}), readback={})
    src = {"db": None, "home": None, "sids": ["s"], "row": 176, "dir": tmp_path}
    run.arm = runner.A.resolve(views.PAIRED_ARM)
    plain = {row["probe_id"]: row for row in runner.probe(run, [], scripted, True, src)}
    opened = tmp_path / "open"
    opened.mkdir()
    run.arm = runner.A.resolve(views.OPEN)
    run.reader_calls = []
    rows = runner.probe(run, [], scripted, True, dict(src, dir=opened))
    by_id = {row["probe_id"]: row for row in rows}
    assert calls == [("P1", 20), ("P2", 20), ("P2", 19), ("P6", 20), ("P7", 20), ("P7", 19)]
    assert clones == shutdowns == ["B", "B.P1", "B.P2", "B.P2.reread", "B.P6", "B.P7", "B.P7.reread"]
    view_fields = {"arm", "arm_kind", "clone_id", "store_backed", "tool_calls_batch", "tokens_read_back_batch",
                   "answer_wall_s_batch", "runaway_guard_hit", "attribution", "second_pass"}
    for pid in ("P3", "P4", "P5"):
        assert {k: v for k, v in by_id[pid].items() if k not in view_fields} == {
            k: v for k, v in plain[pid].items() if k not in view_fields
        }
        assert by_id[pid]["second_pass"] == {"asked": False}
    for pid in ("P1", "P2", "P6", "P7"):
        key = f"B.{pid}"
        assert by_id[pid]["batch_id"] == key and by_id[pid]["source_batch_id"] == "B"
        assert views.load(opened / "answers" / f"{key}.json")["batch"] == key
    assert views.load(opened / "answers/B.P2.reread.json")["batch"] == "B.P2"
    assert views.load(opened / "answers/B.P2.json")["error"] == "RuntimeError: interrupted reader"
    for path in (opened / "answers").glob("B.P7*.json"):
        assert [entry["tool"] for entry in views.load(path)["tool_log"]] == ["lcm_expand_query", "lcm_grep"]
    assert [entry["batch"] for entry in run.reader_calls] == ["B.P1", "B.P2", "B.P6", "B.P7"]
    assert views.tool_batches(opened)["B.P2"]["dispatched"] == 2
    fx.wj(opened / "summary.json", {"reader_calls": run.reader_calls})
    assert {key for key, _ in scorer.reader_calls(opened)} == {"B.P1", "B.P2", "B.P6", "B.P7"}
    scored = scorer.adapt_s2(opened, rows, views.OPEN)
    assert next(row for row in scored["rows"] if row["id"] == "P7")["label"] == "expand"
    assert by_id["P1"]["answer"] == "fixture value"
    assert by_id["P2"]["answer"] is None and by_id["P2"]["status"] == "ERROR"
    assert by_id["P2"]["second_pass"] == dict(asked=True, plain_answer="i don’t know", tool_calls=2, dispatched=2,
                                              reader_calls=4, prompt_tokens=20, completion_tokens=6, tokens_read_back=8,
                                              error="ValueError: unparseable reader answer", budget_spent=False)
    assert by_id["P6"]["answer"] is None and by_id["P6"]["second_pass"]["budget_spent"]
    assert by_id["P7"]["answer"] == "fixture value" and by_id["P7"]["reader_rereads"] == 1
    assert views.probe_coverage(rows)[1] == {
        "P2": "ValueError: unparseable reader answer", "P6": "tool budget spent",
    }
    summary = views.second_pass_summary(plain.keys(), rows, plain.values(), {"P1": True, "P7": True},
                                        dict.fromkeys(plain, False) | {"P5": True}, {"P1": True, "P7": True})
    assert summary["wrong_not_reasked"] == ["P3", "P4"] and summary["errors"] == ["P2"]
    with pytest.raises(ValueError, match="missing plain"):
        runner.probe(run, [], scripted, True, dict(src, dir=opened, row=304))
    last = asked.pop()
    with pytest.raises(ValueError, match="probe ids differ"):
        runner.probe(run, [], scripted, True, dict(src, dir=opened))
    asked.extend([last, last])
    with pytest.raises(ValueError, match="probe ids differ"):
        runner.probe(run, [], scripted, True, dict(src, dir=opened))


def test_oracle_paired_dry_stage(tmp_path, seed_env):
    out = tmp_path / "out"
    first, second = tmp_path / "first.txt", tmp_path / "second.txt"
    first.write_text("Use the fixture index.")
    second.write_text("Read matching source rows.")
    result = subprocess.run([sys.executable, "-B", str(TRACK / "run_views.py"), "--seed", "1",
                             "--out", str(out), "--lane", "fake", "--reader", "oracle",
                             "--guidance-file", str(first), "--guidance-file", str(second), "--default-guidance"],
                            env=seed_env, capture_output=True, text=True, timeout=THREE_GUIDANCE_TIMEOUT_S)
    assert result.returncode == 0, result.stdout + result.stderr
    report = views.load(out / "views.json")
    names = [f"{views.OPEN}@{label}" for label in ("first", "second", "policy")]
    assert list(report["open_reader_settings"]) == names
    for name in names:
        assert set(report["open_reader_settings"][name]["offered_tools"]) == EXPECTED_TOOLS
    assert list(report["checkpoints"]) == ["176", "304"]
    for checkpoint in report["checkpoints"].values():
        assert list(checkpoint["views"]) == ["C0", "C1", views.PAIRED_ARM, *names]
        for name, count in zip(checkpoint["views"], (60, 0, 0, 60, 60, 60)):
            cell = checkpoint["views"][name]
            assert cell["status"] == "OK"
            assert cell["total"] == dict(literal=count, correct=count, right_value_given=count, scheduled=60, scored=60)
            assert not cell["mismatches"]
        for name in names:
            second_pass = checkpoint["views"][name]["second_pass"]
            assert second_pass["recovered_strict"] == second_pass["recovered_right_value"]
            assert len(second_pass["recovered_strict"]) == 60
            assert second_pass["traps_abstaining"] == second_pass["traps_abstaining_plain"] == 5
            assert not second_pass["wrong_not_reasked"] and not second_pass["errors"]
            assert second_pass["prompt_tokens"] is second_pass["completion_tokens"] is None


@pytest.mark.parametrize(("setting", "expected"), [(None, "low"), ("low", "low"), ("medium", "medium")])
def test_sol_reader_effort_setting_reaches_argv_and_readback(setting, expected, monkeypatch, tmp_path):
    if setting is None:
        monkeypatch.delenv("S2_READER_EFFORT", raising=False)
    else:
        monkeypatch.setenv("S2_READER_EFFORT", setting)
    sol = reader.SolLowReader(tmp_path)
    assert sol.EFFORT == expected and reader.SolLowReader.EFFORT == "low"
    seen = {}

    def run(cmd, **kwargs):
        seen["cmd"] = cmd
        Path(cmd[cmd.index("--output-last-message") + 1]).write_text('{"P": "x"}')
        return SimpleNamespace(returncode=0, stdout="", stderr=f"model: gpt-6.1-sol\nreasoning effort: {expected}\n")

    from s2.s2lib import c1_budget
    monkeypatch.setattr(c1_budget, "run", run)
    sol.ask("", [], ["P: q"], [])
    assert f"model_reasoning_effort={expected}" in seen["cmd"]
    assert sol.readback["effort"] == expected


def test_sol_reader_rejects_unknown_effort_and_mismatched_readback(monkeypatch, tmp_path):
    monkeypatch.setenv("S2_READER_EFFORT", "high")
    with pytest.raises(SystemExit):
        reader.SolLowReader(tmp_path)
    monkeypatch.setenv("S2_READER_EFFORT", "medium")
    sol = reader.SolLowReader(tmp_path)

    def run(cmd, **kwargs):
        Path(cmd[cmd.index("--output-last-message") + 1]).write_text("{}")
        return SimpleNamespace(returncode=0, stdout="", stderr="model: gpt-6.1-sol\nreasoning effort: low\n")

    from s2.s2lib import c1_budget
    monkeypatch.setattr(c1_budget, "run", run)
    with pytest.raises(RuntimeError, match="pin mismatch"):
        sol.ask("", [], ["P: q"], [])


def test_coverage_groups_reasked_rows_with_their_plain_batch():
    def row(pid, answer, batch="B", source=None, status="OK"):
        out = dict(probe_id=pid, answer=answer, batch_id=batch, status=status, error=None)
        return dict(out, source_batch_id=source) if source else out
    plain = [row("P1", "I don't know"), row("P2", "I don't know"), row("P3", None)]
    tool = [row("P1", "value", "B.P1", "B"), row("P2", "I don't know", "B.P2", "B"), row("P3", None)]
    assert views.probe_coverage(plain) == ({}, {})
    assert views.probe_coverage(tool) == ({}, {})


def test_bad_reader_effort_refused_before_replay(monkeypatch, tmp_path):
    runner = module(TRACK / "s2" / "run_s_lcmx.py", monkeypatch, tmp_path)
    monkeypatch.setenv("S2_READER_EFFORT", "Medium")
    monkeypatch.setattr(runner.A, "resolve", lambda *_: pytest.fail("reached arm resolution"))
    monkeypatch.setattr(sys, "argv", ["run_s_lcmx.py", "--arm", "LCMX-fleet-rc3", "--seed", "1",
                                      "--lane", "fake", "--reader", "sol-low"])
    with pytest.raises(SystemExit, match="S2_READER_EFFORT"):
        runner.main()


def test_every_reask_failing_still_fails_the_whole_view():
    rows = [dict(probe_id=pid, answer=None, batch_id=f"{batch}.{pid}", source_batch_id=batch, status="ERROR",
                 error="RuntimeError: planted outage") for batch, pid in (("B", "P1"), ("B", "P2"), ("C", "P3"))]
    failures, excluded = views.probe_coverage(rows)
    assert failures.keys() == {views.coverage_batch(row) for row in rows} == {"B", "C"}
    assert set(excluded) == {"P1", "P2", "P3"}
