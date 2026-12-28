"""The model and effort of the reader's and the judge's route, and the program they run: chosen, proved, recorded."""

import json
import os
from hashlib import sha256
from pathlib import Path

import pytest

from bench.instruments.exact_rerun_rehearsal import read
from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError
from bench.instruments.memory_experiment import chain, claude_route, judging, marks, reader
from bench.instruments.memory_experiment.tests import test_route as fixtures
from bench.instruments.memory_experiment.tests.test_route import chain_plan, fake, login, records_of
from bench.instruments.memory_experiment.tests.test_run_steps import ITEMS, command, items_file

places, built = fixtures.places, fixtures.built
OPUS, SONNET = {"model": "claude-opus-5-6", "effort": "medium"}, {"model": "claude-sonnet-5-6", "effort": "low"}


def option(args, name):
    return args[args.index(name) + 1] if name in args else None


@pytest.mark.parametrize("kind, route", [("reader", claude_route.ClaudeReader), ("judge", claude_route.ClaudeJudge)])
def test_a_route_takes_only_its_listed_pairs(tmp_path, places, kind, route):
    account = login(fake(tmp_path), places)
    prints = {route(account).fingerprint()}
    for pair in (OPUS, SONNET):
        made = route(account, **pair)
        flags = made.base_flags()
        assert (option(flags, "--model"), option(flags, "--effort")) == (pair["model"], pair["effort"])
        prints.add(made.fingerprint())
    assert len(prints) == 3  # a run cannot go on with another
    for bad in ({"model": OPUS["model"]}, {"effort": "medium"}, {**OPUS, "effort": "low"}, {**OPUS, "effort": "high"},
                {**SONNET, "effort": "medium"}, {"model": "opus", "effort": "medium"}, {"model": "", "effort": ""},
                {"model": claude_route.MODEL, "effort": "medium"}):
        with pytest.raises(RehearsalError, match=f"the {kind}'s model and effort are named together"):
            route(account, **bad)


def test_a_route_that_names_nothing_runs_as_before(tmp_path, places):
    account = login(fake(tmp_path), places)
    for route in (claude_route.ClaudeReader(account), claude_route.ClaudeJudge(account)):
        assert route.base_flags() == [
            "-p", "--model", "claude-opus-5-5", "--output-format", "stream-json", "--verbose", "--input-format", "text",
            "--tools", "", "--strict-mcp-config", "--permission-mode", "dontAsk", "--permission-prompts", "none",
            "--setting-sources", "", "--disable-slash-commands", "--no-session-persistence"]


def go(built, tmp_path, account, reader_pair=OPUS, judge_pair=SONNET, **options):
    return chain.chain(built.base / "built", built.path, tmp_path / "run", claude_route.ClaudeReader(account, **reader_pair),
                       claude_route.ClaudeJudge(account, **judge_pair) if judge_pair is not None else None,
                       arms=["A", "S"], readers_only=judge_pair is None, **options)


@pytest.fixture
def planned(built, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    plan, rules = chain_plan(built)
    return lambda judge=({"steps": [{"reply": "wrong"}]},), change=lambda rules: rules: fake(
        tmp_path, change(rules), list(judge), **plan)


def test_each_route_runs_on_its_own_model_and_the_record_says_so(built, tmp_path, places, planned):
    program = planned()
    record = go(built, tmp_path, login(program, places))
    seen = [(("judge" if "--json-schema" in e["args"] else "reader"), option(e["args"], "--model"),
             option(e["args"], "--effort")) for e in records_of(program) if "-p" in e["args"]]
    assert set(seen) == {("reader", *OPUS.values()), ("judge", *SONNET.values())}
    assert (record["reader_model"], record["reader_effort"]) == tuple(OPUS.values())
    assert (record["judge_model"], record["judge_effort"]) == tuple(SONNET.values())
    assert record["program"] == {"version": "9.9.9 (Fake)", "sha256": sha256(Path(program).read_bytes()).hexdigest()}
    public = (tmp_path / "run" / chain.PUBLIC).read_text(encoding="utf-8")
    assert str(tmp_path) not in public
    state = json.loads((tmp_path / "run" / chain.PRIVATE / chain.STATE).read_text(encoding="utf-8"))
    assert state["program_path"] == os.path.realpath(program)
    assert "Reader: claude-opus-5-6, asked for medium effort; judge: claude-sonnet-5-6, asked for low effort." in \
        chain.reading(tmp_path / "run")
    with pytest.raises(RehearsalError, match="reader route's script or model"):
        go(built, tmp_path, login(program, places), reader_pair=SONNET)
    with pytest.raises(RehearsalError, match="judge route's script or model"):
        go(built, tmp_path, login(program, places), judge_pair=OPUS)
    for field, value in (("reader_model", "claude-opus-5"), ("judge_effort", "high"),
                         ("program", {**record["program"], "path": "x"})):
        with pytest.raises(RehearsalError):
            read.validate({**record, field: value}, chain.RUN, chain.PUBLIC)


@pytest.mark.parametrize("wrong", [claude_route.MODEL, SONNET["model"], "claude-opus-5-6[1m]"])
@pytest.mark.parametrize("where", ["first message", "answer"])
def test_a_reader_session_on_another_model_stops_the_run(built, tmp_path, places, planned, wrong, where):
    """The default model and the judge's own are other models for this reader."""
    other = {"type": "assistant", "message": {"id": "x", "model": wrong, "role": "assistant", "content": []}}
    program = planned(change=lambda rules: [
        {**rule, **({"init": {"model": wrong}} if where == "first message" else
                    {"steps": [{"event": other}, *rule.get("steps", [])]})} for rule in rules])
    with pytest.raises(reader.RouteStop) as stop:
        go(built, tmp_path, login(program, places), judge_pair=None)
    assert stop.value.word == "model" and not (tmp_path / "run" / chain.READERS_PUBLIC).exists()


@pytest.mark.parametrize("where", ["first message", "answer"])
def test_a_judge_session_on_the_readers_model_stops_the_judging(tmp_path, places, where):
    other = {"type": "assistant", "message": {"id": "x", "model": OPUS["model"], "role": "assistant", "content": []}}
    steps = [{"reply": "right"}]
    program = fake(tmp_path, judge_rules=[{"init": {"model": OPUS["model"]}, "steps": steps} if where == "first message"
                                          else {"steps": [{"event": other}, *steps]}])
    judge = claude_route.ClaudeJudge(login(program, places), **SONNET)
    with pytest.raises(reader.RouteStop) as stop:
        judging.judge_folder(tmp_path / "judged", judging.file_items(items_file(tmp_path, ITEMS)), judge)
    assert stop.value.word == "model" and not (tmp_path / "judged" / judging.PUBLIC).exists()


def test_a_judging_records_its_model_and_program(tmp_path, places):
    program = fake(tmp_path, judge_rules=[{"steps": [{"reply": "right"}]}])
    record = judging.judge_folder(tmp_path / "judged", judging.file_items(items_file(tmp_path, ITEMS)),
                                  claude_route.ClaudeJudge(login(program, places), **OPUS))
    assert (record["judge_model"], record["judge_effort"]) == tuple(OPUS.values())
    assert record["program"]["sha256"] == sha256(Path(program).read_bytes()).hexdigest() and "reader_model" not in record


@pytest.mark.parametrize("change", ["other file behind the link", "changed in place", "gone"])
def test_a_program_that_changes_stops_the_run_before_the_next_session(tmp_path, places, monkeypatch, change):
    program = Path(fake(tmp_path, judge_rules=[{"steps": [{"reply": "right"}]}]))
    link = program.with_name("link")
    link.symlink_to(program)
    account, mark, done = login(str(link), places), claude_route.ClaudeJudge.mark, []

    def marked(self, item, *args):
        if len(done) == 1:
            if change == "gone":
                link.unlink()
            elif change == "changed in place":
                program.write_text(program.read_text(encoding="utf-8") + "\n# another version\n", encoding="utf-8")
            else:
                newer = program.with_name("newer")
                newer.write_text(program.read_text(encoding="utf-8") + "\n# another version\n", encoding="utf-8")
                newer.chmod(0o755)
                link.unlink()
                link.symlink_to(newer)
        done.append(item["id"])
        return mark(self, item, *args)
    monkeypatch.setattr(claude_route.ClaudeJudge, "mark", marked)
    items = judging.file_items(items_file(tmp_path, ITEMS))
    with pytest.raises(reader.RouteStop) as stop:
        judging.judge_folder(tmp_path / "judged", items, claude_route.ClaudeJudge(account, **SONNET))
    assert stop.value.word == "program" and stop.value.code == 78
    assert len([e for e in records_of(program) if "-p" in e["args"]]) == 1  # the second was never launched
    if change != "gone":  # and the changed program cannot go on in the same folder
        with pytest.raises(RehearsalError, match="judge route's text or model"):
            judging.judge_folder(tmp_path / "judged", items, claude_route.ClaudeJudge(login(str(link), places), **SONNET))


def test_a_stop_before_the_launch_repeats_no_judging(tmp_path, places):
    program, items = Path(fake(tmp_path, judge_rules=[{"steps": [{"reply": "no such mark"}]}])), ITEMS[:1]
    items = judging.file_items(items_file(tmp_path, items))
    judge = claude_route.ClaudeJudge(login(str(program), places), **SONNET)
    assert judging.judge_folder(tmp_path / "judged", items, judge)["marks"][0]["mark"] == marks.JUDGING_FAILED
    whole = program.read_text(encoding="utf-8")
    program.write_text(whole + "\n# another version\n", encoding="utf-8")
    with pytest.raises(reader.RouteStop):
        judging.judge_folder(tmp_path / "judged", items, judge)  # this repeated judging is never launched
    fake(tmp_path, judge_rules=[{"steps": [{"reply": "right"}]}])
    record = judging.judge_folder(tmp_path / "judged", items, judge)
    assert record["judgings_repeated"] == 1 and record["marks"][0]["mark"] == "right" and record["route_stops"]["judge"] == 1


def test_a_program_only_touched_goes_on(tmp_path, places):
    program = fake(tmp_path)
    account = login(program, places)
    os.utime(program, (1, 1))
    claude_route.same_program(account)
    assert account.program["file"] == claude_route.program_of(program)["file"]


def test_a_version_the_record_cannot_hold_is_refused(tmp_path, places, monkeypatch):
    program = fake(tmp_path)
    Path(program).write_text(Path(program).read_text(encoding="utf-8").replace("9.9.9 (Fake)", "/Users/someone 1"),
                             encoding="utf-8")
    with pytest.raises(RehearsalError, match="no version"):
        login(program, places)


def test_the_commands_refuse_a_wrong_choice_before_the_login(tmp_path):
    items, out = items_file(tmp_path, ITEMS), tmp_path / "judged"
    temp = tmp_path / "claude-temp"  # named: Linux has no folder of the account's own, and would refuse that first
    temp.mkdir(mode=0o700)
    ask = ("judge", "--items", items, "--out", out, "--claude", "/nonexistent/claude", "--claude-temp", temp)
    for extra, code, words in (
            (("--judge", "claude-p", "--judge-model", SONNET["model"]), 2, "named together"),
            (("--judge", "claude-p", "--judge-model", SONNET["model"], "--judge-effort", "max"), 2, "named together"),
            (("--judge", "scripted", "--judge-model", SONNET["model"], "--judge-effort", "low"), 2, "runs no model"),
            (("--judge", "claude-p", "--judge-model", SONNET["model"], "--judge-effort", "low"), 2, "was not found")):
        done = command(tmp_path, *ask, *extra)
        assert done.returncode == code and words in done.stderr, (extra, done.returncode, done.stderr)
    done = command(tmp_path, "chain", "--built", items, "--cases", items, "--out", out, "--reader", "claude-p",
                   "--readers-only", "--judge-model", SONNET["model"], "--judge-effort", "low")
    assert done.returncode == 2 and not out.exists()


def test_the_scripted_routes_record_no_model():
    assert chain.runs_on(reader.ScriptedReader([]), marks.ScriptedJudge()) == {}
    assert chain.program_path(reader.ScriptedReader([]), None) is None
