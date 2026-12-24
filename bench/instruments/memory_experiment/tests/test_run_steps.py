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
    items, source = judging.run_items(blocks, built.path)
    hashes = source["runs"]
    assert len(items) == 8 and len(hashes) == 2 and all(set(item) == set(marks.JUDGE_INPUT) for item in items)
    record = judging.judge_folder(tmp_path / "judged", items, marks.ScriptedJudge(), source)
    given = {row["id"]: row["mark"] for row in record["marks"]}
    for block, numbers in zip(blocks, ((1, 2), (1, 2))):  # case 0 was marked by code: an exact answer
        for i in numbers:
            assert {given[line["id"]] for line in private(block, i)["arms"].values()} == {"right" if i == 1 else "wrong"}
    text = (tmp_path / "judged" / judging.PUBLIC).read_text(encoding="utf-8")
    assert "ferry" not in text and "pier" not in text and not any({"case", "set_up"} & set(row) for row in record["marks"])
    # Code's own marks stand with their run, case and set-up, and every case of every set-up is accounted for.
    assert sorted(record["by_code"], key=lambda row: row["set_up"]) == [
        {"run": hashes[0], "case": 0, "set_up": arm, "mark": "right"} for arm in ("A", "S")]
    assert record["counts"] == {"set_ups_times_cases": 10, "for_the_judge": 8, "marked_by_code": 2, "failed": 0, "left_out": 0}
    assert record["failed"] == 0
    assert record["runs"] == hashes and record["items"] == 8 and "judge_text_sha256" not in record

    class Second(marks.ScriptedJudge):
        def mark(self, item):
            return "wrong"
    again, _ = judging.run_items(blocks, built.path)
    other = judging.judge_folder(tmp_path / "second", again, Second(), source)
    assert {row["id"] for row in other["marks"]} == set(given) and {row["mark"] for row in other["marks"]} == {"wrong"}
    assert other["items_sha256"] == record["items_sha256"]
    assert {path: path.read_bytes() for block in blocks for path in block.rglob("*") if path.is_file()} == before


SEARCH = {"call": "lcm_grep", "arguments": {"query": "ferry"}}


def changed_runs(blocks, folder, change):
    """Copies of the two blocks, ``change(record, private folder)`` done to the second."""
    import shutil

    copies = [folder / block.name for block in blocks]
    for block, copy in zip(blocks, copies):
        shutil.copytree(block, copy)
    path = copies[1] / chain.READERS_PUBLIC
    record = json.loads(path.read_text(encoding="utf-8"))
    change(record, copies[1] / chain.PRIVATE)
    path.write_text(json.dumps(record), encoding="utf-8")
    return copies


def without(arm):
    def change(record, folder):
        row = record["cases"][0]
        path = folder / chain.CASES / f"case-{row['case']}.json"
        case = json.loads(path.read_text(encoding="utf-8"))
        for entry in (row["arms"][arm], case["arms"][arm]["entry"]):
            entry.clear()
            entry["reason"] = prompt.BROKEN
        path.write_text(json.dumps(case), encoding="utf-8")
    return change


@pytest.mark.parametrize("change, words", [
    ({"seed": 1}, "the same seed"), ({"built": "0" * 64}, "differ in built"), ({"checkout_commit": "0" * 40}, "checkout_commit"),
    ({"checkout_source": "0" * 64}, "checkout_source"), ({"reader_setting": "0" * 64}, "reader_setting"),
    ({"reader_model": "claude-opus-5-6"}, "reader_model"), ({"reader_effort": "low"}, "reader_effort"),
    ({"program": {"version": "2.1.355", "sha256": "0" * 64}}, "differ in program"), ({"window": 9}, "differ in window"),
    (without("S"), "same cases"), (without("A"), "same cases")])
def test_blocks_of_different_tests_are_not_judged_together(built, blocks, tmp_path, change, words):
    judging.run_items(blocks, built.path)
    runs = changed_runs(blocks, tmp_path, change if callable(change) else lambda record, _: record.update(change))
    with pytest.raises(RehearsalError, match=words):
        judging.run_items(runs, built.path)


def test_every_case_of_every_set_up_is_accounted_for(built, tmp_path, monkeypatch):
    """A prompt that cannot be built is a failed session, a set-up refused for its room is left out, and an empty reply
    after a call is code's; with the judge's replies they are all."""
    render, failing = prompt.render, []

    def broken(moment, found, arm, case, tools):
        if case["question"] == "Which pier closes?" and arm == "S":
            failing.append(arm)
            raise ValueError("made up")
        if case["question"] == "Which ferry leaves first?":
            raise prompt.Refused(prompt.ARM_REASONS[0])
        return render(moment, found, arm, case, tools)
    monkeypatch.setattr(prompt, "render", broken)
    rules = [{"question": "When does the last ferry leave?", "steps": [SEARCH, {"reply": ""}]},
             {"question": "Which pier closes?", "steps": [{"reply": "the south pier"}]}]
    out = tmp_path / "run"
    record = go(built, out, rules=rules, arms=["A", "S"])
    assert failing and record["cases"][2]["arms"]["S"] == {"reason": prompt.BROKEN, "outcome": "route error"}
    items, source = judging.run_items([out], built.path)
    assert source["counts"] == {"set_ups_times_cases": 6, "for_the_judge": 1, "marked_by_code": 2, "failed": 1, "left_out": 2}
    assert len(items) == 1 and [(row["case"], row["mark"]) for row in source["by_code"]] == [(1, marks.TRIED)] * 2
    record = judging.judge_folder(tmp_path / "judged", items, marks.ScriptedJudge(), source)
    assert record["counts"] == source["counts"] and record["by_code"] == source["by_code"]


def test_a_case_whose_evidence_cannot_be_built_failed_in_every_set_up_only_beside_S(built, tmp_path, monkeypatch):
    def broken(*args, **kwargs):
        raise ValueError("made up")
    monkeypatch.setattr(prompt, "evidence", broken)
    failed = {"reason": prompt.BROKEN, "outcome": "route error"}
    row = go(built, tmp_path / "with", arms=["A", "S"])["cases"][0]
    assert row["reason"] == prompt.BROKEN and row["arms"] == {"A": failed, "S": failed}
    assert private(tmp_path / "with", 0)["arms"]["S"]["entry"]["mark"] == marks.FAILED
    assert go(built, tmp_path / "without", arms=["A"])["cases"][0]["arms"] == {}  # as before
    judged = go(built, tmp_path / "judged", marks.ScriptedJudge(), arms=["A", "S"])
    assert judged["cases"][0]["arms"]["A"] == {**failed, "mark": marks.FAILED, "by": "code"}
    assert judged["drawn_for_person"] == 0 and chain.reading(tmp_path / "judged")


def test_an_empty_reply_after_a_call_counts_the_same_in_S_and_A_only_beside_S(built, tmp_path):
    rules = [{"question": question, "steps": [SEARCH, {"reply": ""}]} for _, question, _, _ in CASES]
    both = go(built, tmp_path / "both", marks.ScriptedJudge(), rules, arms=["A", "S"])
    assert [(e["outcome"], e["mark"]) for e in both["cases"][0]["arms"].values()] == [("tried call", marks.TRIED)] * 2
    alone = go(built, tmp_path / "alone", marks.ScriptedJudge(), rules, arms=["A"])
    assert alone["cases"][0]["arms"]["A"]["outcome"] == "reply"
    empty = [{**rule, "steps": [{"reply": ""}]} for rule in rules]
    none = go(built, tmp_path / "none", marks.ScriptedJudge(), empty, arms=["A", "S"])
    assert {e["outcome"] for e in none["cases"][0]["arms"].values()} == {"reply"}  # no call before it


def test_answers_that_ended_at_the_products_time_limit_are_counted(built, tmp_path, monkeypatch):
    """Per session and set-up, also when the cap then cuts the answer; other shortfalls stand by reason."""
    from hermes_lcm.mcp_reader import StoreReader

    busy = "full-text arm skipped: workers busy"
    answers = [{"timeout": True, "hits": ["x " * 60000]}, {"timeout": True, "error": "late"},
               {"degraded": True, "degraded_reason": f"{busy}; summary arm failed: /made/up"}, {"error": "no such row"},
               {"partial": {"payloads_searched": 1}, "timeout": False}, {"hits": []}]
    given = iter(answers)
    monkeypatch.setattr(StoreReader, "call", lambda self, name, arguments: (json.dumps(next(given)), False))
    rules = [{"question": CASES[0][1], "steps": [SEARCH] * len(answers) + [{"reply": "7"}]},
             *({"question": question, "steps": [{"reply": "7"}]} for _, question, _, _ in CASES[1:])]
    out = tmp_path / "run"
    row = go(built, out, rules=rules, arms=["A", "S"])["cases"]
    a, s = row[0]["arms"]["A"], row[0]["arms"]["S"]
    assert a["tool_timeouts"] == 2 and a["shortfalls"] == {
        busy: 1, "another reason": 1, "a search cut short": 1, "an error": 1}
    assert (s["tool_timeouts"], s["shortfalls"]) == (0, {}) == (row[1]["arms"]["A"]["tool_timeouts"], row[1]["arms"]["A"]["shortfalls"])
    assert "/made/up" not in (out / chain.READERS_PUBLIC).read_text(encoding="utf-8")


def test_a_reply_of_S_that_names_a_tool_is_counted_by_As_names(built, tmp_path):
    rules = [{"question": question, "steps": [{"reply": "I would use lcm_grep."}]} for _, question, _, _ in CASES]
    row = go(built, tmp_path / "run", rules=rules, arms=["S"])["cases"][0]
    assert row["arms"]["S"]["tool_named"] == 1


@pytest.mark.parametrize("change, offered", [({}, marks.SCORED), ({"expected": ""}, marks.UNANSWERED)])
def test_the_judge_step_offers_partly_right_and_no_other_mark_changes(tmp_path, change, offered):
    assert judging.file_items(items_file(tmp_path, [{**ITEMS[0], **change}]))[0]["marks"] == list(offered)
    assert "partly right" in marks.SCORED and "partly right" not in marks.UNANSWERED + marks.MARKS
    assert set(marks.SCORED) == {*marks.MARKS, "partly right"}
    assert not any(marks.good(kind, "partly right") for kind in ("old fact", "no answer", "action"))
    with pytest.raises(RehearsalError):  # a chain's own judging has the marks it had
        read.validate({"mark": "partly right"}, {"mark": marks.MARKS}, "made-up")


def test_runs_offer_the_judge_the_marks_of_each_kind(built, tmp_path):
    cases = [{**case, **({"kind": "no answer", "expected": ""} if i == 1 else {})} for i, case in enumerate(built.cases)]
    path = tmp_path / "cases.jsonl"
    path.write_text("".join(json.dumps(case) + "\n" for case in cases), encoding="utf-8")
    run.asof(built.base / "store.sqlite3", built.base / "home" / asof.PAYLOADS, path, tmp_path / "built")
    out = tmp_path / "run"
    chain.chain(tmp_path / "built", path, out, reader.ScriptedReader(RULES), None, arms=["A", "S"], readers_only=True)
    items, source = judging.run_items([out], path)
    assert {item["question"]: tuple(item["marks"]) for item in items} == {
        "When does the last ferry leave?": marks.UNANSWERED, "Which pier closes?": marks.SCORED}

    class Half(marks.ScriptedJudge):
        def mark(self, item):
            return "partly right" if item["expected"] else "wrong"
    record = judging.judge_folder(tmp_path / "judged", items, Half(), source)
    assert sorted(row["mark"] for row in record["marks"]) == ["partly right"] * 2 + ["wrong"] * 2


def test_a_failed_judging_has_a_word_of_its_own_and_ends_the_command_with_an_error(tmp_path, monkeypatch, capsys):
    class Broken(marks.ScriptedJudge):
        def mark(self, item):
            if item["reply"] == "red":
                raise ValueError("made up")
            return super().mark(item)
    path = items_file(tmp_path, ITEMS)
    record = judging.judge_folder(tmp_path / "judged", judging.file_items(path), Broken())
    assert record["failed"] == 1 and {row["id"]: row["mark"] for row in record["marks"]} == {
        "made-0": "right", "made-1": marks.JUDGING_FAILED, "made-2": "wrong"}
    assert marks.JUDGING_FAILED != marks.FAILED
    monkeypatch.setitem(run.JUDGES, "scripted", lambda args: Broken())
    assert run.main(["judge", "--items", str(path), "--judge", "scripted", "--out", str(tmp_path / "other")]) != 0
    assert "3 replies judged, 1 judgings failed" in capsys.readouterr().out


@pytest.mark.parametrize("reply, mark", [
    ("I don't know.", "refuses without a reason"), ("I do not know", "refuses without a reason"),
    ("I don't know because no row says it.", "does not know, with a reason"), ("I don't know the pier. Blue.", "wrong")])
def test_the_scripted_judge_takes_a_full_stop(reply, mark):
    assert marks.ScriptedJudge().mark({"marks": list(marks.UNANSWERED), "reply": reply, "expected": "", "stale": ""}) == mark


def test_the_items_of_runs_come_only_from_whole_runs_of_the_case_file(built, blocks, tmp_path):
    import shutil

    with pytest.raises(RehearsalError, match="same seed"):
        judging.run_items([blocks[0]] * 2, built.path)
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
    ({"right_mark": "right"}, "unexpected"), ({"id": "a name with spaces"}, "allowlist"), ({"marks": "marks"}, "unexpected"),
    ({"reply": None}, "allowlist")])
def test_an_items_file_is_checked(tmp_path, change, words):
    good = judging.file_items(items_file(tmp_path, [*ITEMS, {**ITEMS[0], "id": "x", "stale": "red"}]))
    assert good[0] == {**ITEMS[0], "stale": "", "marks": list(marks.SCORED)} and good[3]["stale"] == "red"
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
    done = command(tmp_path, "judge", "--items", items_file(tmp_path, ITEMS), "--judge", "scripted", "--out", tmp_path / "judged")
    assert (done.returncode, done.stdout) == (0, "3 replies judged, 0 judgings failed\n"), done.stderr
    assert read.load_public(tmp_path / "judged" / judging.PUBLIC, judging.RECORD)["items"] == 3
    for wrong in ((*ask, "--out", out, "--readers-only", "--judge", "scripted"), (*ask, "--out", out),
                  ("judge", "--run", out, "--judge", "scripted", "--out", out),
                  ("judge", "--run", out, "--cases", built.path, "--judge", "scripted", "--out", out),  # no check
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


def test_a_session_of_A_that_ends_by_itself_after_a_call_is_an_answer_only_beside_S(route_built, tmp_path, places, monkeypatch):
    """The same ending in both set-ups; what the gate's own process counts reaches the public record."""
    monkeypatch.setenv("HOME", str(tmp_path))
    plan, rules = chain_plan(route_built)
    rules = [rules[0], {"if": "Answer the question only. Today", "steps": [{"call": "lcm_grep", "arguments": {}}, {"reply": ""}]},
             {"steps": [{"call": "mcp__store__lcm_expand", "arguments": {"store_id": 999999}}, {"reply": ""}]}]
    account = login(fake(tmp_path, rules, **plan), places)

    def ask(name, arms):
        return chain.chain(route_built.base / "built", route_built.path, tmp_path / name, claude_route.ClaudeReader(account),
                           None, arms=arms, readers_only=True)["cases"][0]["arms"]
    both = ask("both", ["A", "S"])
    assert json.loads((tmp_path / "both" / chain.READERS_PUBLIC).read_text())["login"] == claude_route.ClaudeReader(
        account).login(chain.case_snapshot(route_built.path)[1])
    assert {arm: entry["outcome"] for arm, entry in both.items()} == {"A": "tried call", "S": "tried call"}
    assert (both["A"]["tool_calls"], both["A"]["tool_timeouts"], both["A"]["shortfalls"]) == (1, 0, {"an error": 1})
    assert private(tmp_path / "both", 0)["arms"]["A"]["entry"]["mark"] == marks.TRIED
    assert ask("alone", ["A"])["A"]["outcome"] == "route error"  # as before


def test_the_readers_setting_is_the_same_under_another_login(tmp_path, places):
    """A test's runs may need more than one login; another model or effort is another setting."""
    program = fake(tmp_path)
    first, other = login(program, places), login(program, places)
    other.identity = "0" * 64
    a, b = claude_route.ClaudeReader(first), claude_route.ClaudeReader(other, spacing=2.0)
    assert a.setting() == b.setting() and a.fingerprint() != b.fingerprint()
    assert a.login("test") == claude_route.ClaudeReader(first).login("test") != b.login("test")
    assert a.login("test") != a.login("another test") and first.identity not in a.login("test")
    assert a.setting() != claude_route.ClaudeReader(first, model="claude-sonnet-5-6", effort="low").setting()
