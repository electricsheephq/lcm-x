"""The count-only path, including the private inputs and the frozen sample."""

import json
import os
import signal
import sqlite3
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from bench.instruments.exact_rerun_rehearsal import read
from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError
from bench.instruments.memory_experiment import asof, fixture, prompt, run, stage0

RULE = Path(stage0.__file__).with_name("RULE.md")
MARKER = "zqstage0private"


def private(name):
    return MARKER + name


def write_cases(path, cases):
    path.write_text("".join(json.dumps(case) + "\n" for case in cases))
    return path


def case(cohort, turn, **fields):
    return dict(id=private("case"), cohort=cohort, turn=turn, opening="person", **fields)


def action(cohort, turn, rule, **fields):
    return case(cohort, turn, act=turn + 1, trigger="tool_call", rule=[rule], rule_in_prompt=False,
                expected=private("expected"), pair=private("pair"), **fields)


@pytest.fixture
def story(tmp_path):
    home = tmp_path / "source" / "home"
    home.mkdir(parents=True)
    payloads = home / asof.PAYLOADS
    payloads.mkdir()
    db = home.parent / "store.sqlite3"
    with fixture.Clock() as clock, ExitStack() as stack:
        w = fixture.Writer(db, home, clock, stack)
        def user(text):
            return w.say("s", "c", "user", text)
        first = user(private("hidden"))
        gap = user(private("tail") + " BLUE   Kettle")
        result = w.tool("s", "c", "private-call", private("result"))
        call = result - 1
        w.summarize("s", [first, call], "A short summary.")
        turn = user(private("query"))
        between = user(private("between"))
        w.summarize("s", [turn], "A later summary.")
        later = [user(private(str(i))) for i in range(12)]
        w.say("other", "other", "user", private("other"))
        last = later[-1]
        w.say("s", "c", "assistant", private("assistant"))
    derived = {"turn_role": private("role"), "act_role": private("actrole"),
               "act_tool_names": [private("toolname")], "act_in_turn": True,
               "rule_roles": [private("rulerole")], "same_session": True,
               "embedded": {"turn": True, "sources": [False], "rule": []}}
    cases = [case("fact", turn, sources=[gap], answer=private("absent"), answer_alt=["blue kettle"], derived=derived),
             case("superseded", turn, old=[first], new=[result], answer=private("new"), stale_answer=private("stale")),
             case("no_answer", turn, question=private("question")), action("action", turn, gap),
             {**action("correct_action", turn, result, cued=True), "rule_in_prompt": True},
             case("fact", turn, sources=[first], answer=private("never"), answer_alt=[private("alt")]),
             case("no_answer", last, question=private("last")),
             case("no_answer", 99999, question=private("badturn"))]
    path = write_cases(tmp_path / "cases.jsonl", cases)
    assert stage0.cases_from(path) == cases
    return SimpleNamespace(db=db, payloads=payloads, path=path, cases=cases, first=first, gap=gap, result=result,
                           turn=turn, between=between, later=later, last=last)


def args_for(story, tmp_path, *extra):
    return ["stage0", "--store", str(story.db), "--payloads", str(story.payloads), "--cases", str(story.path),
            "--work", str(tmp_path / "work"), "--out", str(tmp_path / "out"), "--rule", str(RULE), *map(str, extra)]


def record_at(tmp_path):
    out = tmp_path / "out"
    assert list(out.iterdir()) == [out / "stage0.json"]
    assert not (tmp_path / "work").exists()
    return json.loads((out / "stage0.json").read_text())


def test_cohorts_and_markers(story, tmp_path, capsys):
    assert run.main(args_for(story, tmp_path)) == 0
    record = record_at(tmp_path)
    assert MARKER not in json.dumps(record) + "".join(capsys.readouterr())
    fact, changed, no_answer, act, control, covered, last, refused = record["cases"]
    assert (fact["sources_in_tail"], fact["answer_in_prompt"], fact["out_of_prompt"]) == (1, True, False)
    assert (fact["eligible_but_in_prompt"], fact["out_but_not_eligible"], fact["touches_case"]) == (1, 1, True)
    assert (changed["old_in_tail"], changed["new_in_tail"], changed["answer_in_prompt"], changed["out_of_prompt"]) == (0, 0, False, True)
    assert changed["touches_case"] and not no_answer["touches_case"]
    assert not set(stage0.SCORING) & no_answer.keys()
    assert (act["rule_in_tail"], act["rule_in_prompt"], act["touches_case"]) == (1, False, True)
    assert (control["rule_in_tail"], control["rule_in_prompt"], control["touches_case"]) == (0, True, True)
    assert covered["out_of_prompt"] and not covered["touches_case"]
    assert (fact["tail_fitted"], fact["tail_left"], fact["summaries_placed"], fact["summaries_left"]) == (1, 1, 1, 0)
    assert fact["tokens"] > 0 and fact["turns_to_next_compaction"] == 1 and not fact["open"]
    assert last["turns_to_next_compaction"] == 0 and last["open"] and not fact["embedded"]
    assert refused["reason"] == "turn not found"
    assert record["totals"]["flagged_cases"] == [0, 1, 3, 4]
    assert len(record["moments"]) == 3
    read.validate(record, stage0.PUBLIC, "stage0.json")
    with pytest.raises(RehearsalError):
        read.validate({**record, "private": private("leak")}, stage0.PUBLIC, "stage0.json")


@pytest.mark.parametrize("cohort", stage0.COHORTS)
def test_form_errors(story, tmp_path, monkeypatch, capsys, cohort):
    original = next(row for row in story.cases if row["cohort"] == cohort)
    monkeypatch.setattr(stage0, "source_store", lambda *_: pytest.fail("opened source before form validation"))
    for key in original:
        if key == "derived":
            continue
        for row in ({k: v for k, v in original.items() if k != key}, {**original, key: {private("bad"): 1}}):
            write_cases(story.path, [story.cases[2], row])
            assert run.main(args_for(story, tmp_path)) == 2
            captured = "".join(capsys.readouterr())
            assert "line 2" in captured and key in captured and MARKER not in captured
    write_cases(story.path, [{**original, "derived": {"embedded": private("bad")}}])
    assert run.main(args_for(story, tmp_path)) == 2
    captured = "".join(capsys.readouterr())
    assert "derived" in captured and MARKER not in captured
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("row", ["not-json", "[]", '{"id": 1, "id": 2}', '{"cohort":"unknown"}'])
def test_bad_json_or_form(story, tmp_path, capsys, row):
    story.path.write_text(row + "\n")
    assert run.main(args_for(story, tmp_path)) == 2
    assert "line 1" in capsys.readouterr().err


@pytest.mark.parametrize("changes,key", [
    ({"cohort": private("cohort")}, "cohort"),
    ({"opening": private("opening")}, "opening"),
    ({"question": 5}, "question"),
    ({"answer_alt": [2]}, "answer_alt"),
    ({"turn": True}, "turn"),
    ({private("unknown_key"): private("unknown_value")}, "keys"),
])
def test_optional_or_bad_fields(story, tmp_path, capsys, changes, key):
    write_cases(story.path, [{**story.cases[0], **changes}])
    assert run.main(args_for(story, tmp_path)) == 2
    captured = "".join(capsys.readouterr())
    assert "line 1" in captured and key in captured and MARKER not in captured


def test_limit_and_vectors(story, tmp_path):
    with closing(sqlite3.connect(story.db)) as conn, conn:
        asof.create_vector_tables(conn)
        conn.execute("INSERT INTO lcm_chunk_meta (chunk_id, identity_hash, store_id) VALUES (?, ?, ?)",
                     (f"{story.turn}:0", "a", story.turn))
        conn.execute("INSERT INTO lcm_chunk_vectors VALUES (?, ?, ?)", (f"{story.turn}:0", "a", b"a"))
    assert run.main(args_for(story, tmp_path, "--limit", 1, "--carry-vectors")) == 0
    record = record_at(tmp_path)
    assert len(record["moments"]) == 1 and len(record["cases"]) == 6
    assert all(row["embedded"] for row in record["cases"])


@pytest.mark.parametrize("mode", ["independent", "groups"])
def test_sample(story, tmp_path, capsys, mode):
    plan, second = tmp_path / "sample.json", tmp_path / "second.json"
    keep, exclude = tmp_path / "keep", tmp_path / "exclude"
    keep.write_text(json.dumps([story.later[0], story.later[0]]) + "\n")
    exclude.write_text(private("1") + "$\n")
    spec = ["stage0-sample", "--store", str(story.db), "--cases", str(story.path), "--keep-out", str(keep),
            "--ordinary-row", str(story.turn), "--ordinary-first", str(story.gap), "--ordinary-seed", "12",
            "--ordinary-exclude", str(exclude)]
    mode_args = ["--ordinary-count", "4"] if mode == "independent" else ["--ordinary-groups", "2", "--ordinary-group-size", "2"]
    for path in (plan, second):
        assert run.main([*spec, *mode_args, "--out", str(path)]) == 0
    assert plan.read_bytes() == second.read_bytes()
    sample = json.loads(plan.read_text())
    assert sample["mode"] == mode and len(set(sample["turns"])) == 4
    assert sample["set_aside"] == dict(first=1, keep_out=1, cases=2, exclude=1)
    eligible = [story.gap, story.between, *story.later[2:-1]]
    assert sample["population"] == len(eligible)
    for group in sample["groups"]:
        assert group == eligible[eligible.index(group[0]):eligible.index(group[0]) + len(group)]
    assert not set(sample["turns"]) & {story.first, story.turn, story.last, *story.later[:2]}
    assert run.main(args_for(story, tmp_path, "--sample", plan)) == 0
    record = record_at(tmp_path)
    assert record["sample_sha256"] == sample["sha256"] and record["sample"] == sample
    assert [(row["turn"], row["moment"]) for row in record["ordinary"]] == [(i, g[0]) for g in sample["groups"] for i in g]
    assert MARKER not in json.dumps(record) + plan.read_text() + "".join(capsys.readouterr())
    sample["turns"][0] = story.first
    second.write_text(json.dumps(sample))
    other = tmp_path / "other"
    other.mkdir()
    assert run.main(args_for(story, other, "--sample", second)) == 2
    assert "ordinary sample mismatch" in capsys.readouterr().err
    assert not (other / "out").exists() and not (other / "work").exists()
    assert run.main([*spec, "--ordinary-count", "100", "--out", str(tmp_path / "too-many")]) == 2
    assert f"ordinary population too small: {len(eligible)}" in capsys.readouterr().err


@pytest.mark.parametrize("live", [False, True])
def test_work_leaf_links(story, tmp_path, live):
    target = tmp_path / "target"
    if live:
        target.mkdir()
        (target / "sentinel").write_text("preserve")
    work = tmp_path / "work"
    work.symlink_to(target, target_is_directory=True)
    with pytest.raises(FileExistsError):
        asof.each_moment(story.db, story.payloads, [story.turn], work, lambda *_: pytest.fail("visited"))
    legacy_cases = tmp_path / "legacy.jsonl"
    write_cases(legacy_cases, [dict(turn=story.turn, holds=None, kind="no answer", expected="x")])
    with pytest.raises(FileExistsError):
        run.measure(story.db, story.payloads, legacy_cases, work)
    assert run.main(args_for(story, tmp_path)) == 2
    assert work.is_symlink() and work.readlink() == target and target.exists() == live
    if live:
        assert list(target.iterdir()) == [target / "sentinel"]
        assert (target / "sentinel").read_text() == "preserve"


@pytest.mark.parametrize("live", [False, True])
def test_measure_work_collision(story, tmp_path, monkeypatch, live):
    target, out = tmp_path / "target", tmp_path / "measurement"
    if live:
        target.mkdir()
        (target / "sentinel").write_text("preserve")
    new_output = asof.new_output

    @contextmanager
    def plant(path):
        with new_output(path):
            if path == out:
                (path / "work").symlink_to(target, target_is_directory=True)
            yield

    monkeypatch.setattr(asof, "new_output", plant)
    cases = write_cases(tmp_path / "legacy.jsonl", [dict(turn=story.turn, holds=None, kind="no answer", expected="x")])
    with pytest.raises(FileExistsError):
        run.measure(story.db, story.payloads, cases, out)
    assert not out.exists() and target.exists() == live
    if live:
        assert list(target.iterdir()) == [target / "sentinel"]


@pytest.mark.parametrize("location", ["same", "out-in-work", "work-in-out", "source", "payloads"])
def test_folder_overlap(story, tmp_path, location):
    work, out = tmp_path / "work", tmp_path / "out"
    paths = {"same": (work, work), "out-in-work": (work, work / "out"), "work-in-out": (out / "work", out),
             "source": (story.db.parent / "work", out), "payloads": (work, story.payloads / "out")}
    work, out = paths[location]
    assert run.main(args_for(story, tmp_path, "--work", work, "--out", out)) == 2
    assert not work.exists() and not out.exists()


def test_sigterm_cleanup(story, tmp_path, monkeypatch, capsys):
    previous = signal.getsignal(signal.SIGTERM)
    def interrupted(*_):
        assert len(list((tmp_path / "work").iterdir())) == 1
        os.kill(os.getpid(), signal.SIGTERM)
        pytest.fail("visit survived SIGTERM")
    monkeypatch.setattr(stage0, "visit_case", interrupted)
    assert run.main(args_for(story, tmp_path)) == 130
    assert signal.getsignal(signal.SIGTERM) == previous
    assert not (tmp_path / "work").exists() and not (tmp_path / "out").exists()
    assert MARKER not in "".join(capsys.readouterr())


def test_prompt_refusal(story, tmp_path, capsys):
    write_cases(story.path, [{**story.cases[2], "question": ""}])
    assert run.main(args_for(story, tmp_path, "--limit", 1)) == 0
    record = record_at(tmp_path)
    assert all(r["reason"] == prompt.NO_QUESTION for r in record["cases"])
    assert MARKER not in json.dumps(record) + "".join(capsys.readouterr())
