"""The steps of a run: which set-ups, seed and cases it asks, a stop after the readers, and judging as its own step."""

import json
import random
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from bench.instruments.exact_rerun_rehearsal import read
from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError
from bench.instruments.memory_experiment import asof, chain, claude_route, fixture, judging, marks, prompt, reader, run
from bench.instruments.memory_experiment.tests import test_route as fixtures
from bench.instruments.memory_experiment.tests.test_route import REPO, chain_plan, fake, login, records_of

places = fixtures.places
route_built = fixtures.built
CASES = [("early", "Which ferry leaves first?", "7 o'clock", "old"), ("batch", "When does the last ferry leave?", "18", "new"),
         ("batch", "Which pier closes?", "the north pier", "new")]
RULES = [{"question": question, "steps": steps} for question, steps in (
    ("Which ferry leaves first?", [{"reply": "7 o'clock"}]), ("When does the last ferry leave?", [{"reply": "At 18."}]),
    ("Which pier closes?", [{"reply": "the south pier"}]))]


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    base = tmp_path_factory.mktemp("steps")
    (base / "home").mkdir()
    info = fixture.conversation(base / "store.sqlite3", base / "home")
    cases = [{"turn": info["turns"][turn], "question": question, "expected": expected, "holds": 2, "kind": "old fact",
              "set": which} for turn, question, expected, which in CASES]
    path = base / "cases.jsonl"
    path.write_text("".join(json.dumps(case) + "\n" for case in cases), encoding="utf-8")
    run.asof(base / "store.sqlite3", base / "home" / asof.PAYLOADS, path, base / "built")
    return SimpleNamespace(base=base, path=path, cases=cases, folder=base / "built", turns=info["turns"])


def go(built, out, judge=None, rules=RULES, **options):
    options.setdefault("readers_only", judge is None)
    return chain.chain(built.folder, built.path, out, reader.ScriptedReader(rules), judge, **options)


def private(out, i):
    return json.loads((out / chain.PRIVATE / chain.CASES / f"case-{i}.json").read_text(encoding="utf-8"))


def test_a_run_that_names_nothing_asks_what_it_asked_before(built, tmp_path, monkeypatch):
    """The six set-ups in the order of the old seed; and no prompt of a set-up depends on which others are asked."""
    asked, ask = [], chain.run_arm
    monkeypatch.setattr(chain, "run_arm", lambda route, shown, moment, arm, *a, **k: (
        asked.append(arm), ask(route, shown, moment, arm, *a, **k))[1])
    record = go(built, tmp_path / "all", marks.ScriptedJudge())
    assert record["arms"] == list(prompt.ARMS) and record["seed"] == 20261218 and record["cases_run"] == "all"
    orders = []
    for i in range(3):
        order = ["0", "A", "N", "G", "X", "A2"]
        random.Random(f"20261218/{i}").shuffle(order)
        orders += [arm for arm in order if arm != "X" and "reason" not in record["cases"][i]["arms"][arm]]
    assert asked == orders + [arm for arm in prompt.ARMS]  # then the control
    asked.clear()
    some = go(built, tmp_path / "some", arms=["S", "A"], seed=5)
    assert some["arms"] == ["A", "S"] and some["seed"] == 5 and [c["arm"] for c in some["control"]] == ["A", "S"]
    order = []
    for i in range(3):
        one = ["A", "S"]
        random.Random(f"5/{i}").shuffle(one)
        order += one
    assert asked == order + ["A", "S"] and set(some["cases"][0]["arms"]) == {"A", "S"}
    for i in range(3):
        first, second = private(tmp_path / "all", i)["arms"], private(tmp_path / "some", i)["arms"]
        assert first["A"]["prompt"] == second["A"]["prompt"] and second["S"]["prompt"]["tools"] == []
        assert "lcm_" not in second["S"]["prompt"]["system"]


def test_new_cases_only_keep_their_numbers_and_leave_the_old_moment_closed(built, tmp_path, monkeypatch):
    opened, from_folder = [], prompt.Moment.from_folder.__func__
    monkeypatch.setattr(prompt.Moment, "from_folder", classmethod(
        lambda cls, folder: (opened.append(Path(folder).name), from_folder(cls, folder))[1]))
    record = go(built, tmp_path / "run", arms=["A"], only="new")
    assert [case["case"] for case in record["cases"]] == [1, 2] and record["complete"]
    assert record["cases_run"] == "new" and set(opened) == {f"moment-{built.turns['batch']}"}


def test_new_cases_judged_in_the_chain_give_the_person_their_own_marks(built, tmp_path):
    """A case's number is its place in the case file, also where the record holds only some of the cases."""
    record = go(built, tmp_path / "run", marks.ScriptedJudge(), arms=["A"], only="new")
    public = {case["case"]: case["arms"]["A"]["mark"] for case in record["cases"]}
    key = json.loads((tmp_path / "run" / chain.PRIVATE / "person-key.json").read_text(encoding="utf-8"))
    assert public == {1: "right", 2: "wrong"} and len(key) == 1  # one of the two replies is drawn
    assert all(entry["mark"] == public[entry["case"]] for entry in key.values())


@pytest.mark.parametrize("options, words", [
    ({"arms": []}, "each of its set-ups once"), ({"arms": ["A", "A"]}, "each of its set-ups once"),
    ({"arms": ["A", "V9"]}, "each of its set-ups once"), ({"only": "old"}, "all cases or the new ones"),
    ({"seed": None}, "whole number"), ({"judge": marks.ScriptedJudge(), "readers_only": True}, "names no judge"),
    ({"readers_only": False}, "its judge route")])
def test_a_choice_that_cannot_be_is_refused_before_a_folder_is_made(built, tmp_path, options, words):
    with pytest.raises(RehearsalError, match=words):
        go(built, tmp_path / "run", **options)
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("sets, words", [(("old", None, "new"), "does not say"), (("old", "old", "old"), "no new case")])
def test_new_only_needs_a_case_file_that_says_which_are_new(built, sets, words):
    cases = [{**{k: v for k, v in case.items() if k != "set"}, **({"set": which} if which else {})}
             for case, which in zip(built.cases, sets)]
    assert chain.chosen_cases(cases, "all") == [0, 1, 2]
    with pytest.raises(RehearsalError, match=words):
        chain.chosen_cases(cases, "new")


def test_a_run_that_stops_after_its_readers_holds_no_mark(built, tmp_path):
    out = tmp_path / "run"
    record = go(built, out, arms=["A", "S"])
    assert private(out, 0)["arms"]["A"]["entry"]["mark"] == "right"  # code's own mark is there, privately
    text = (out / chain.READERS_PUBLIC).read_text(encoding="utf-8")
    assert '"mark"' not in text and '"by"' not in text and json.loads(text) == record and record["complete"]
    assert {path.name for path in out.iterdir()} == {chain.PRIVATE, chain.READERS_PUBLIC}
    assert not [p.name for p in (out / chain.PRIVATE).iterdir() if p.name.startswith(("judge", "person"))]
    broken = json.loads(text)
    broken["cases"][0]["arms"]["A"]["mark"] = "right"
    with pytest.raises(RehearsalError, match="unexpected or missing keys"):
        read.validate(broken, chain.READERS_RUN, chain.READERS_PUBLIC)
    with pytest.raises(RehearsalError, match="holds no mark"):
        chain.reading(out)
    with pytest.raises(RehearsalError, match="another (judge route|choice of steps)"):  # no way round the check between
        go(built, out, marks.ScriptedJudge(), arms=["A", "S"])


@pytest.mark.parametrize("change, words", [({"arms": ["A"]}, "choice of set-ups"), ({"seed": 4}, "seed"),
                                           ({"only": "new"}, "choice of cases")])
def test_a_stopped_run_goes_on_and_is_bound_to_its_choice(built, tmp_path, monkeypatch, change, words):
    out, settle, calls = tmp_path / "run", chain.settle, []

    def cut(*args, **kwargs):
        calls.append(args[5])
        if len(calls) == 2:
            raise KeyboardInterrupt
        return settle(*args, **kwargs)
    monkeypatch.setattr(chain, "settle", cut)
    with pytest.raises(KeyboardInterrupt):
        go(built, out, arms=["A", "S"], seed=3)
    assert not (out / chain.READERS_PUBLIC).exists()
    with pytest.raises(RehearsalError, match=f"another {words}"):
        go(built, out, **{"arms": ["A", "S"], "seed": 3, **change})
    record = go(built, out, arms=["S", "A"], seed=3)
    assert calls == [0, 1, 1, 2] and record["complete"] and len(record["cases"]) == 3


@pytest.fixture(scope="module")
def blocks(built, tmp_path_factory):
    base = tmp_path_factory.mktemp("blocks")
    for name, seed, only in (("one", 1, "all"), ("two", 2, "new")):
        go(built, base / name, arms=["A", "S"], seed=seed, only=only)
    return [base / "one", base / "two"]


def test_runs_are_judged_in_a_folder_of_its_own_and_by_a_second_judge(built, blocks, tmp_path):
    before = {path: path.read_bytes() for block in blocks for path in block.rglob("*") if path.is_file()}
    items, hashes = judging.run_items(blocks, built.path)
    assert len(items) == 8 and len(hashes) == 2 and all(set(item) == set(marks.JUDGE_INPUT) for item in items)
    record = judging.judge_folder(tmp_path / "judged", items, marks.ScriptedJudge(), hashes)
    given = {row["id"]: row["mark"] for row in record["marks"]}
    for block, numbers in zip(blocks, ((1, 2), (1, 2))):  # case 0 was marked by code: an exact answer
        for i in numbers:
            assert {given[line["id"]] for line in private(block, i)["arms"].values()} == {"right" if i == 1 else "wrong"}
    text = (tmp_path / "judged" / judging.PUBLIC).read_text(encoding="utf-8")
    assert "ferry" not in text and "pier" not in text and '"arm' not in text and '"case' not in text
    assert record["runs"] == hashes and record["items"] == 8 and "judge_text_sha256" not in record

    class Second(marks.ScriptedJudge):
        def mark(self, item):
            return "wrong"
    again, _ = judging.run_items(blocks, built.path)
    other = judging.judge_folder(tmp_path / "second", again, Second(), hashes)
    assert {row["id"] for row in other["marks"]} == set(given) and {row["mark"] for row in other["marks"]} == {"wrong"}
    assert other["items_sha256"] == record["items_sha256"]
    assert {path: path.read_bytes() for block in blocks for path in block.rglob("*") if path.is_file()} == before


def test_the_items_of_runs_come_only_from_whole_runs_of_the_case_file(built, blocks, tmp_path):
    import shutil

    with pytest.raises(RehearsalError, match="same id"):
        judging.judge_folder(tmp_path / "twice", judging.run_items([blocks[0]] * 2, built.path)[0], marks.ScriptedJudge())
    other = tmp_path / "cases.jsonl"
    other.write_text(built.path.read_text(encoding="utf-8").replace("north", "west"), encoding="utf-8")
    with pytest.raises(RehearsalError, match="this case file"):
        judging.run_items(blocks, other)
    go(built, tmp_path / "judged-run", marks.ScriptedJudge(), arms=["A"])
    for change, words in (("invalid", "marked invalid"), ("outcome", "do not match its record"),
                          ("incomplete", "not complete"), ("none", "holds no record")):
        run_ = tmp_path / change
        shutil.copytree(blocks[1], run_)
        path = run_ / chain.READERS_PUBLIC
        if change == "invalid":
            chain.write(run_ / chain.PRIVATE / "invalid.json", {})
        elif change == "none":
            path.unlink()
        else:
            record = json.loads(path.read_text(encoding="utf-8"))
            if change == "outcome":
                record["cases"][0]["arms"]["A"]["outcome"] = "timeout"
            else:
                record["complete"] = False
            path.write_text(json.dumps(record), encoding="utf-8")
        with pytest.raises(RehearsalError, match=words):
            judging.run_items([run_], built.path)
    with pytest.raises(RehearsalError, match="holds no record"):
        judging.run_items([tmp_path / "judged-run"], built.path)


ITEMS = [{"id": f"made-{i}", "question": "Which door?", "expected": "blue", "reply": reply}
         for i, reply in enumerate(("blue", "red", "green"))]


def items_file(tmp_path, rows):
    path = tmp_path / "items.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


@pytest.mark.parametrize("change, words", [
    ({"right_mark": "right"}, "unexpected"), ({"id": "a name with spaces"}, "allowlist"), ({"marks": "others"}, "allowlist"),
    ({"reply": None}, "allowlist")])
def test_an_items_file_is_checked(tmp_path, change, words):
    good = judging.file_items(items_file(tmp_path, [*ITEMS, {**ITEMS[0], "id": "x", "stale": "red", "marks": "action marks"}]))
    assert good[0] == {**ITEMS[0], "stale": "", "marks": list(marks.MARKS)} and good[3]["marks"] == list(marks.ACTION_MARKS)
    with pytest.raises(RehearsalError, match=words):
        judging.file_items(items_file(tmp_path, [{**ITEMS[0], **change}]))


def test_made_up_replies_go_to_a_named_judge_with_its_text(tmp_path, places):
    """The named text is the judge's whole instruction; a stopped judging pays only what is left, a failed one is
    tried once more, and another text cannot go on in the same folder."""
    program = fake(tmp_path, judge_rules=[{"if": "Reply: red", "steps": [{"reply": "no such mark"}]},
                                          {"if": "Reply: green", "mode": "provider_status", "steps": []},
                                          {"steps": [{"reply": "right"}]}])
    items, out = judging.file_items(items_file(tmp_path, ITEMS)), tmp_path / "judged"

    def judge(text="Invented text: a door is right when it is blue."):
        return claude_route.ClaudeJudge(login(program, places), text=text)
    with pytest.raises(reader.ProviderStop):
        judging.judge_folder(out, items, judge())
    assert not (out / judging.PUBLIC).exists()
    with pytest.raises(RehearsalError, match="judge route's text or model"):
        judging.judge_folder(out, items, judge("Another text."))
    with pytest.raises(RehearsalError, match="another set of items"):
        judging.judge_folder(out, items[:2], judge())
    fake(tmp_path, judge_rules=[{"if": "Reply: red", "steps": [{"reply": "wrong"}]}, {"steps": [{"reply": "stale"}]}])
    record = judging.judge_folder(out, items, judge())
    assert {row["id"]: row["mark"] for row in record["marks"]} == {"made-0": "right", "made-1": "wrong", "made-2": "stale"}
    seen = [e["args"] for e in records_of(program) if "--json-schema" in e["args"]]
    assert {args[args.index("--system-prompt") + 1] for args in seen} == {judge().text}
    assert len(seen) == record["sessions_started"]["judge"] == record["sessions_counted"]["judge"] + 1  # the stop's own
    assert record["judgings_repeated"] == 1 and record["provider_stops"]["judge"] == 1 and record["subscription_login"]
    from hashlib import sha256
    assert record["judge_text_sha256"] == sha256(judge().text.encode()).hexdigest()
    assert judge().flags("x") != claude_route.ClaudeJudge(login(program, places)).flags("x")


def command(tmp_path, *args):
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    return subprocess.run([sys.executable, "-B", "-m", "bench.instruments.memory_experiment.run", *map(str, args)], cwd=REPO,
                          env={"PATH": "/usr/bin:/bin", "HOME": str(home), "HERMES_HOME": str(home), "LANG": "C.UTF-8"},
                          capture_output=True, text=True, timeout=300)


def test_the_commands_run_the_steps(built, tmp_path):
    rules = tmp_path / "rules.json"
    rules.write_text(json.dumps(RULES), encoding="utf-8")
    ask = ("chain", "--built", built.folder, "--cases", built.path, "--reader", "scripted", "--reader-script", rules)
    out = tmp_path / "run"
    done = command(tmp_path, *ask, "--out", out, "--arms", "S,A", "--seed", 7, "--only", "new", "--readers-only")
    assert (done.returncode, done.stdout) == (0, "2 cases run\n"), done.stderr
    record = read.load_public(out / chain.READERS_PUBLIC, chain.READERS_RUN)
    assert (record["arms"], record["seed"], record["cases_run"]) == (["A", "S"], 7, "new")
    done = command(tmp_path, "judge", "--run", out, "--cases", built.path, "--judge", "scripted", "--out", tmp_path / "judged")
    assert (done.returncode, done.stdout) == (0, "4 replies judged\n"), done.stderr
    assert read.load_public(tmp_path / "judged" / judging.PUBLIC, judging.RECORD)["items"] == 4
    for wrong in ((*ask, "--out", out, "--readers-only", "--judge", "scripted"), (*ask, "--out", out),
                  ("judge", "--run", out, "--judge", "scripted", "--out", out),
                  ("judge", "--items", rules, "--run", out, "--cases", rules, "--judge", "scripted", "--out", out)):
        done = command(tmp_path, *wrong)
        assert done.returncode == 2 and "arguments are not valid" in done.stderr


def test_S_beside_A_through_the_fake_command_line(route_built, tmp_path, places, monkeypatch):
    """S's sessions run with no tool server; the call its reader tries first is answered with an error, and one with no
    reply after it is marked by code, in the pair and shown apart."""
    monkeypatch.setenv("HOME", str(tmp_path))
    plan, rules = chain_plan(route_built)
    rules[1:1] = [{"if": "Answer the question only. Today", "steps": [{"call": "lcm_grep", "arguments": {}}, {"reply": ""}]}]
    program = fake(tmp_path, rules, [{"steps": [{"reply": "wrong"}]}], **plan)
    account = login(program, places)
    record = chain.chain(route_built.base / "built", route_built.path, tmp_path / "run", claude_route.ClaudeReader(account),
                         claude_route.ClaudeJudge(account), arms=["A", "S"])
    s = record["cases"][0]["arms"]["S"]
    assert (s["outcome"], s["mark"], s["by"], s["tool_calls"], s["tool_words"]) == ("tried call", marks.TRIED, "code", 1, 0)
    assert [(c["arm"], c["date"]) for c in record["control"]] == [("A", "the date of T"), ("S", "the date of T")]
    text = chain.reading(tmp_path / "run")
    assert "Set-ups asked: A, S; cases asked: all." in text and "| S | old fact | 1 | 0 | 0 |" in text
    assert "Set-up S: in 1 cases a tool call was tried; 1 of them ended without a reply." in text
    servers = [("--mcp-config" in e["args"]) for e in records_of(program) if "-p" in e["args"] and
               "--json-schema" not in e["args"]]
    assert sorted(servers) == [False, False, True, True]
