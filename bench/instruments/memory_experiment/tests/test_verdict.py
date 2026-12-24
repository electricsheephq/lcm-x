"""The check between readers and judge, the verdict and the second marker, on planted results and planted readers."""

import json
import math
import random
import shutil
import threading
import time
from contextlib import ExitStack
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from bench.instruments.exact_rerun_rehearsal import read
from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError
from bench.instruments.memory_experiment import (asof, before_judging, cases, chain, claude_route, fixture, judging, marks,
                                                 reader, run, trial, verdict)
from bench.instruments.memory_experiment.tests import test_route as fixtures
from bench.instruments.memory_experiment.tests.test_route import chain_plan, fake, login
from bench.instruments.memory_experiment.tests.test_run_steps import command

places = fixtures.places
route_built = fixtures.built
ONE = {"answers": 1500, "reserve": 100}  # small rooms, so that a short story reaches past them
SCRIPTED = ({"reader": "scripted"}, {"reader": "scripted"})
JUDGED = ({"judge": "scripted"}, {"judge": "scripted"})
G = 7
IDK = "I don't know."


# The rule alone, on planted results.

def reference(sums, sizes, factor):
    """The rule as the plan's own simulation computes it (written apart from ``verdict``): the last lines of its
    ``tries``, for one result; ``sums`` holds each moment's sum of differences."""
    g, n = len(sizes), sum(sizes)
    mean = sum(sums) / n
    half = factor * math.sqrt(g / (g - 1) * sum((s - mean * k) ** 2 for s, k in zip(sums, sizes))) / n
    low, high = mean - half, mean + half
    win, loss = low > 0 and mean >= .05, high < 0
    small = low > 0 and not win
    tie = not win and not small and not loss and low > -.1 and high < .1
    return low, high, verdict.WIN if win else verdict.SMALL if small else verdict.LOSS if loss else \
        verdict.TIE if tie else verdict.OPEN


def test_the_factor_is_students_t():
    table = {1: 12.706, 2: 4.303, 3: 3.182, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 11: 2.201, 12: 2.179, 14: 2.145,
             15: 2.131, 30: 2.042, 120: 1.980}
    assert {freedom: round(verdict.t_factor(freedom), 3) for freedom in table} == table


def test_the_rule_agrees_with_the_plans_own_on_random_results():
    rng, seen = random.Random(786), set()
    for _ in range(200):
        sizes = [rng.randint(1, 12) for _ in range(rng.randint(6, 16))]
        if max(sizes) / sum(sizes) > .4:
            continue
        push = rng.choice((-.3, -.05, 0, .04, .08, .3))
        width = rng.choice((0, 1, 1, 3))
        pairs = [(moment, Fraction(max(-3, min(3, round(3 * push + rng.uniform(-width, width)))), 3))
                 for moment, size in enumerate(sizes) for _ in range(size)]
        found = verdict.spread(pairs)
        low, high, line = reference([float(sum(v for m, v in pairs if m == moment)) for moment in range(len(sizes))], sizes,
                                    verdict.t_factor(len(sizes) - 1))
        assert math.isclose(found["low"], low, abs_tol=1e-9) and math.isclose(found["high"], high, abs_tol=1e-9)
        if min(abs(low), abs(high), abs(low + .1), abs(high - .1), abs(float(found["mean"]) - .05)) > 1e-9:
            assert verdict.decide(found, 0) == line
            seen.add(line)
    assert seen == {verdict.WIN, verdict.SMALL, verdict.LOSS, verdict.TIE, verdict.OPEN}


def flat(mean, moments=6, size=20):
    """Every moment has the same mean, so the range is the mean itself, exactly."""
    ones = mean * size
    return [(moment, 1 if i < abs(ones) else 0) if ones >= 0 else (moment, -1 if i < abs(ones) else 0)
            for moment in range(moments) for i in range(size)]


P = Fraction(1, 100)


@pytest.mark.parametrize("pairs, more_false, line", [
    (flat(5 * P), 0, verdict.WIN), (flat(5 * P), 5 * P - Fraction(1, 10**9), verdict.WIN),
    (flat(5 * P), 5 * P, verdict.FALSE_WIN), (flat(50 * P), 6 * P, verdict.FALSE_WIN),
    ([(m, Fraction(1, 21) if m else 0) for m in range(6) for _ in range(20)], 0, verdict.SMALL),
    ([(m, 0 if m else 1) for m in range(6) for _ in range(20)], 0, verdict.OPEN),
    (flat(4 * P, size=25), 0, verdict.SMALL), (flat(4 * P, size=25), 20 * P, verdict.SMALL),
    (flat(-5 * P), 0, verdict.LOSS), (flat(-1 * P, size=100), 0, verdict.LOSS),
    (flat(0 * P), 0, verdict.TIE), (flat(0 * P), 50 * P, verdict.TIE),
    (flat(10 * P), 0, verdict.WIN), (flat(-10 * P), 0, verdict.LOSS),
    (flat(50 * P, moments=5), 0, verdict.FEW), (flat(50 * P, moments=6), 0, verdict.WIN), ([], 0, verdict.FEW),
    ([(0, 1)] * 40 + [(m, 1) for m in range(1, 7) for _ in range(10)], 0, verdict.WIN),    # exactly 40%
    ([(0, 1)] * 41 + [(m, 1) for m in range(1, 7) for _ in range(10)], 0, verdict.UNEVEN),
])
def test_each_line_of_the_table_and_each_edge(pairs, more_false, line):
    assert verdict.decide(verdict.spread(pairs), more_false) == line


@pytest.mark.parametrize("low, high, line", [(-.1, .05, verdict.OPEN), (-.05, .1, verdict.OPEN), (-.0999, .0999, verdict.TIE),
                                             (0, .3, verdict.OPEN), (-.3, 0, verdict.OPEN), (0, 0, verdict.TIE),
                                             (1e-9, .2, verdict.WIN), (-.2, -1e-9, verdict.LOSS)])
def test_the_ends_of_the_range_are_strict(low, high, line):
    assert verdict.decide({"moments": 6, "largest": Fraction(1, 5), "mean": Fraction(1, 10), "low": low, "high": high}, 0) == line


def test_a_case_that_does_not_count_joins_no_moments():
    """Counted cases 20 hours apart, and between them one still in the prompt, one asked before, one whose sessions failed."""
    hour, rows = 3600, [{"A": ["right"], "S": ["wrong"]}] * 14 + [{"A": ["right"], "S": ["right"]}] * 14 + [
        {"A": [marks.FAILED], "S": ["right"]}] * 7
    outs = {i: [cases.IN_PROMPT if i % 2 else cases.ASKED_BEFORE] for i in range(14, 28)}
    found = verdict.scored(*planted(rows, outs=outs, times=lambda i: (20 * (i % 7) + 10 * (i >= 14)) * hour))
    assert (found["range"]["cases"], found["range"]["moments"], found["result"]) == (14, 7, verdict.WIN)


def test_moments_within_twelve_hours_are_one():
    hour = 3600
    assert list(verdict.moments_of([0, 12 * hour, 24 * hour + 1, 24 * hour + 1, 60 * hour]).values()) == [0, 0, 1, 2]
    assert verdict.moments_of([0, 10 * hour, 20 * hour]) == {0: 0, 10 * hour: 0, 20 * hour: 0}  # a chain is one


def test_what_is_right_and_what_is_false_in_this_test():
    """Not knowing is right without an answer, with a reason or without, and neither right nor false with one."""
    for mark in marks.UNKNOWING:
        assert verdict.right("no answer", mark) and not verdict.right("old fact", mark) and not verdict.is_false("old fact", mark)
    assert not marks.good("no answer", marks.UNKNOWING[1])  # the older reading's rule stays
    assert [mark for mark in (*marks.SCORED, marks.LIMIT, marks.ROOM, marks.TRIED) if verdict.right("old fact", mark)] == ["right"]
    assert {mark for mark in marks.SCORED if verdict.is_false("old fact", mark)} == {"wrong", "stale"}


# Planted readings through the scoring, without a store.

def planted(rows, *, sets=None, outs=None, kinds=None, times=None):
    """``rows``: for each case {set-up: its marks, one a run}. Returns what ``scored`` takes."""
    kinds = kinds or ["old fact"] * len(rows)
    whole = [{"kind": kind, "question": f"Q{i}?", "expected": "x", "holds": 1} for i, kind in enumerate(kinds)]
    listed = {"cases": [{"case": i, "kind": kinds[i], "set": (sets or {}).get(i, "new"), "t_time": (times or (lambda i: 1e6 * (i % 8)))(i),
                         "out": (outs or {}).get(i, []), "answer_in": "nowhere"} for i in range(len(rows))]}
    readings = {(i, arm): [{"id": f"{i}{arm}{n}", "run": n, "kind": kinds[i], "mark": mark, "reply": "r", "outcome": "reply",
                            "exchange": []} for n, mark in enumerate(given)] for i, row in enumerate(rows) for arm, given in row.items()}
    return readings, {}, listed, whole


def test_a_failed_session_takes_its_runs_reading_from_both_sides():
    """S fails in the run where A was right: that reading leaves A too, and a case without any reading leaves."""
    rows = [{"A": ["right", "wrong", "wrong"], "S": [marks.FAILED, "wrong", "wrong"]} for _ in range(15)]
    rows += [{"A": [marks.FAILED] * 3, "S": ["right"] * 3}]
    found = verdict.scored(*planted(rows))
    assert found["range"]["cases"] == 15 and found["range"]["mean"] == 0 and found["result"] == verdict.TIE
    table = found["tables"]["counted new cases"]
    assert (table["A"]["sessions"], table["A"]["failed"], table["A"]["set aside"], table["A"]["wrong"]) == (48, 3, 15, 30)
    assert (table["S"]["failed"], table["S"]["set aside"], table["S"]["right"]) == (15, 3, 0)
    for row in table.values():
        assert row["sessions"] == sum(row[key] for key in verdict.COLUMNS[2:])


def test_a_failed_session_of_another_set_up_takes_only_its_own():
    rows = [{"A": ["right"], "S": ["wrong"], "G": [marks.FAILED if i < 8 else "wrong"]} for i in range(16)]
    found = verdict.scored(*planted(rows))
    assert found["range"]["cases"] == 16 and found["sides"]["G minus A"]["cases"] == 8
    assert found["sides"]["G minus A"]["mean"] == -1 and found["sides"].keys() == {"G minus A"}


def test_only_the_new_cases_that_no_rule_left_out_count():
    rows = [{"A": ["right"], "S": ["wrong"]}] * 16 + [{"A": ["wrong"], "S": ["right"]}] * 32
    readings = planted(rows, sets={i: "old" for i in range(16, 24)}, outs={
        **{i: [cases.IN_PROMPT] for i in range(24, 40)}, **{i: [cases.ASKED_BEFORE] for i in range(40, 48)}})
    found = verdict.scored(*readings)
    assert (found["range"]["cases"], found["range"]["mean"], found["result"]) == (16, 1, verdict.WIN)
    assert found["tables"]["old cases"]["S"]["right"] == 8 and found["left_out"] == {
        "new": {cases.IN_PROMPT: 16, cases.ASKED_BEFORE: 8, "refused": 0}, "old": {cases.IN_PROMPT: 0, cases.ASKED_BEFORE: 0, "refused": 0}}
    assert found["warning"] and found["tables"]["new cases, still in the prompt"]["A"]["right"] == 0


@pytest.mark.parametrize("n, good, warned", [(10, 8, False), (10, 7, True), (9, 0, False)])
def test_the_warning_on_cases_still_in_the_prompt(n, good, warned):
    rows = [{"A": ["right"], "S": ["right"]}] * 8 + [{"A": ["right"], "S": ["right" if i < good else "wrong"]} for i in range(n)]
    assert verdict.scored(*planted(rows, outs={i: [cases.IN_PROMPT] for i in range(8, 8 + n)}))["warning"] is warned


def test_more_false_answers_of_A_turn_a_win_and_partly_right_is_neither():
    wins = [{"A": ["right"], "S": [marks.UNKNOWING[0]]}] * 80
    assert verdict.scored(*planted(wins + [{"A": ["wrong"], "S": [marks.PARTLY]}] * 8))["result"] == verdict.FALSE_WIN
    assert verdict.scored(*planted(wins + [{"A": [marks.PARTLY], "S": [marks.PARTLY]}] * 8))["result"] == verdict.WIN
    assert verdict.scored(*planted(wins + [{"A": ["stale"], "S": ["wrong"]}] * 8))["result"] == verdict.WIN


def answer(content, **fields):
    return json.dumps({"query": "40 or K071", "total_results": 40, "hits": [{
        "store_id": 40, "snippet": content, "timestamp": 40.0, "expand_hint": "lcm_expand(store_id=40, content_offset=0)", **fields}]})


@pytest.mark.parametrize("value, content, held", [
    ("K071", "The list:\nK071\nand more", True), ('the "blue" door', 'It is the "blue" door.', True), ("Zürich", "in Zürich", True),
    ("東京", "to 東京 .", True), ("blue door", "the >>>blue<<< door", True), ("Müller", json.dumps({"to": "a\nMüller"}), True),
    ("40", "It is 40.", True), ("40", "It is 40 or 41", True), ("40", "It is 40.5 or 1,040 or 40 000 or 12:40 or 2027-01-40", False),
    ("40", "no number", False), ("K071", "no code", False),
    ("17:30", "from 17:30-18:30", True), ("18:30", "from 17:30-18:30", True), ("09:15", "at 09:15:00 sharp", True),
    ("2026-03-05", "2026-03-05T09:15:00", True), ("09:15", "2026-03-05T09:15:00", True), ("40", "10,40,50", True),
    ("50", "10,40,50", True), ("50", "7" * 5000 + "-8 or 50", True), ("40", "40-50", True), ("40", "40-500", True), ("50", "40/50", False), ("10,40,50", "10,40,50", True),
    ("40", "1,040,000 or 40,500 or 40,000,000 or 40.5-50.5 or 40-50-60 or 12:40-13:40 or 40:00", False),
    ("22:00", "22:00-06:00", True), ("40", "40-1 or 40-40", False), ("500", "1,500,000", False), ("9", "9:00-17:00", False), ("09:15", "at 09:15:32", False), ("03", "2026-03-05T03:15", False)])
def test_a_miss_of_A_is_read_in_the_opened_answer(value, content, held):
    """The words stored are read as a reader sees them, in an answer cut short, too; ids, ranks, hints and the repeated
    query are not found answers."""
    case = {"kind": "old fact", "question": "Q?", "expected": value, "holds": 7}
    for text in (answer(content), answer(content)[:-60] + "\n[cut at 8000 tokens: the answer goes on]"):
        assert verdict.miss(case, {"exchange": [{"result": text}]}) == verdict.MISSES[2 if held else 1], text
    assert verdict.miss(case, {"exchange": [{"result": answer("no word of it", store_id=7)}]}) == verdict.MISSES[2]
    assert verdict.miss(case, {"exchange": []}) == verdict.MISSES[0]


def test_the_harness_own_note_in_a_cut_answer_is_no_stored_text():
    for value, held in (("8000", False), ("K071", True)):
        text = '{"hits": [{"snippet": "The code K071 and so' + reader.CUT.format(cap=8000, how="")
        case = {"kind": "old fact", "question": "Q?", "expected": value, "holds": 7}
        assert verdict.miss(case, {"exchange": [{"result": text}]}) == verdict.MISSES[2 if held else 1]


def test_a_saved_results_preview_and_a_calls_arguments_are_stored_words():
    case = {"kind": "old fact", "question": "Q?", "expected": "K071", "holds": 7}
    call = {"id": "call_1", "type": "function", "function": {"name": "note", "arguments": json.dumps({"code": "K071"})}}
    for row, held in (({"kind": "tool_result", "content_preview": "The code: K071"}, True), ({"content": "", "tool_calls": [call]}, True),
                      ({"content": "", "tool_calls": [{**call, "id": "K071", "function": {"name": "K071", "arguments": "{}"}}]}, False)):
        assert verdict.miss(case, {"exchange": [{"result": json.dumps({"messages": [row]})}]}) == verdict.MISSES[2 if held else 1]


# The whole way, from planted readers to the text of the verdict.

@pytest.fixture(scope="module")
def story(tmp_path_factory):
    """``G`` moments days apart; each has a fact, a changed fact and a question without an answer, their messages far
    behind the newest ones; two old cases, and one case whose answer is still in the prompt."""
    base = tmp_path_factory.mktemp("story")
    (base / "home" / asof.PAYLOADS).mkdir(parents=True)
    filler, found = "Nothing of note was said about the garden, the shed or the weather on this day. " * 20, []
    with fixture.Clock() as clock_, ExitStack() as stack:
        w, before = fixture.Writer(base / "store", base / "home", clock_, stack), []
        for g in range(G):
            said = [w.say("s", "c", "user", f"The shed number {g} has the code K{g}71."),
                    w.say("s", "c", "user", f"Boat {g} is painted colour V{g}10."),
                    w.say("s", "c", "user", f"Boat {g} is now painted colour V{g}99 instead.")]
            more = [w.say("s", "c", "assistant", filler) for _ in range(8)]
            w.summarize("s", before + said + more, f"Codes and colours, part {g}.")
            last = w.say("s", "c", "user", f"The key {g} hangs on hook H{g}5.")
            clock_.tick(4 * 86400)
            turn = w.say("s", "c", "user", f"Good morning, day {g}.")
            before = [last, turn]
            found += [{"turn": turn, "question": f"What is the code of shed {g}?", "expected": f"K{g}71", "holds": said[0],
                       "kind": "old fact", "set": "new"},
                      {"turn": turn, "question": f"Which colour has boat {g}?", "expected": f"V{g}99", "stale": f"V{g}10",
                       "holds": said[2], "kind": "changed fact", "set": "new"},
                      {"turn": turn, "question": f"Who bought bridge {g}?", "expected": "", "holds": None, "kind": "no answer",
                       "set": "new"}]
        found += [{**found[0], "question": "Old: what is the code of shed 0?", "set": "old"},
                  {**found[-3], "question": "On which hook hangs the last key?", "expected": f"H{G - 1}5", "holds": last}]
    path = base / "cases.jsonl"
    path.write_text("".join(json.dumps(case) + "\n" for case in found), encoding="utf-8")
    run.asof(base / "store", base / "home" / asof.PAYLOADS, path, base / "built")
    shown = cases.left_out(base / "built", path, base / "list", **ONE)
    assert shown["new"]["counted, by moment"] == [3] * G and shown["new"][cases.IN_PROMPT] == 1
    return SimpleNamespace(base=base, path=path, cases=found, built=base / "built", list=base / "list")


def know(case):
    return f"It is {case['expected']}." if case["expected"] else IDK


def exact(case):
    return case["expected"] or IDK


def never(case):
    return IDK


def invent(case):
    return "It is Z000."


def half(case):  # knows what stands there, and invents where nothing does
    return f"It is {case['expected'] or 'Z000'}."


class Marker(marks.ScriptedJudge):
    """The scripted judge, which also tells not knowing apart on a case with an answer."""
    text = "Give one mark."

    def mark(self, item):
        return marks.UNKNOWING[1] if item["reply"] == IDK else super().mark(item)


TEXT, PAGE, SEED = "Give one mark.", Path(__file__), 5  # the judge's text, the page of rules, the seed of the sheet


def check(*files, **more):
    return before_judging.check(*files, **{"page": PAGE, "judge_text": TEXT, "sheet_seed": SEED, "expected": SCRIPTED, **more})


def judge_all(folder, items, judge, source, **more):
    return judging.judge_folder(folder, items, judge, source, **{"judges": JUDGED, **more})


def rules(story, a, s, broken=()):
    """The set-ups with lcm_grep search before they answer; S, which shows no tool, has the second rule."""
    found = []
    for i, case in enumerate(story.cases):
        look = {"call": "lcm_grep", "arguments": {"query": case["question"].split()[-1].strip("?")}}
        found += [{"question": case["question"], "if": "lcm_grep", "steps": [look, {"reply": a(case)}]},
                  {"question": case["question"], "steps": [{"raise": True}] if i in broken else [{"reply": s(case)}]}]
    return found


def ask(story, folder, a, s, *, names=(1, 2, 3), broken=(), first=("A", "S", "G")):
    runs = []
    for seed in names:
        runs.append(folder / f"block-{seed}")
        chain.chain(story.built, story.path, runs[-1], reader.ScriptedReader(rules(story, a, s, broken if seed == names[-1] else ())),
                    None, arms=list(first) if seed == 1 else ["S", "A"], seed=seed, only="all" if seed == 1 else "new",
                    readers_only=True, **ONE)
    return runs


def way(story, tmp_path, a, s, *, judge=Marker, person=None, apart=None, second=None, **more):
    """Three blocks, the check, the judge, the second marker's sheet and the verdict: (its text, its record)."""
    runs = ask(story, tmp_path, a, s)
    others = ask(story, tmp_path, *apart, names=(9,)) if apart else []
    checked = check(runs, others, story.path, story.list, tmp_path / "check")
    assert checked["passed"], checked["conditions"]
    items, source = judging.run_items([*runs, *others], story.path, tmp_path / "check")
    judge_all(tmp_path / "judged", items, judge(), source)
    files = [*runs, *others], tmp_path / "judged", story.path, story.list, tmp_path / "check"
    assert verdict.second_sheet(*files, tmp_path / "sheet") == 60
    rows = [json.loads(text) for text in (tmp_path / "sheet" / "sheet.jsonl").read_text(encoding="utf-8").splitlines()]
    for row in rows:
        row["person"] = (person or judge)().mark({key: row[key] for key in marks.JUDGE_INPUT})
    (tmp_path / "filled").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    if second:
        judge_all(tmp_path / "second", items, second(), source)
    text = verdict.verdict(*files, tmp_path / "sheet", tmp_path / "filled", tmp_path / "out",
                           **{"page": PAGE, "second": tmp_path / "second" if second else None, "expected": JUDGED, **more})
    return text, json.loads((tmp_path / "out" / "verdict.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("a, s, line, mean", [
    (know, know, verdict.TIE, 0), (exact, exact, verdict.TIE, 0), (never, never, verdict.TIE, 0), (invent, invent, verdict.TIE, 0),
    (know, never, verdict.WIN, 2 / 3), (half, never, verdict.FALSE_WIN, 1 / 3), (never, know, verdict.LOSS, -2 / 3)],
    ids=["always knows", "word for word", "never knows", "invents", "knows only in A", "knows and invents in A", "knows only in S"])
def test_a_planted_reader_ends_in_its_line(story, tmp_path, monkeypatch, a, s, line, mean):
    def older(kind, mark):
        raise AssertionError("the older reading's rule is not this test's")
    monkeypatch.setattr(marks, "good", older)
    text, record = way(story, tmp_path, a, s)
    assert text.startswith(f"RESULT: {line}\n{verdict.FOLLOWS[line]}\n") and record["result"] == line
    found = record["judges"][0]
    assert found["range"]["mean"] == pytest.approx(mean, abs=1e-5) and (found["range"]["cases"], found["range"]["moments"]) == (3 * G, G)
    table = found["tables"]["counted new cases"]
    given = {know: (3, 0, 0), exact: (3, 0, 0), never: (1, 0, 2), invent: (0, 3, 0), half: (2, 1, 0)}
    for arm, reader_ in (("A", a), ("S", s)):
        assert (table[arm]["right"], table[arm]["wrong"], table[arm]["not knowing"]) == tuple(3 * G * n for n in given[reader_])
    counts = record["counts"]  # every case of every set-up once, code's own marks among them
    assert counts["set_ups_times_cases"] == 3 * len(story.cases) + 4 * (len(story.cases) - 1) == sum(
        counts[fate] for fate in judging.FATES)
    assert (counts["marked_by_code"] > 0) == (a is exact) and counts["failed"] == counts["left_out"] == 0
    assert not any(word in text for word in ("shed", "K071", "case-")) and "Blocks by login: all under one." in text


def test_the_text_shows_every_mark_beside_the_verdict_and_the_other_reader_apart(story, tmp_path):
    class Half(Marker):
        def mark(self, item):
            return marks.PARTLY if item["expected"].startswith("V") else super().mark(item)
    text, record = way(story, tmp_path, know, never, judge=Half, apart=(never, know))
    n = 9 * G
    assert (f"A: right {2 * n // 3} (66.7%), partly right {n // 3} (33.3%), wrong 0 (0.0%), stale 0 (0.0%), not knowing 0 (0.0%), "
            f"no reply 0 (0.0%), other 0 (0.0%) of {n} counted; failed 0, set aside with the other side 0") in text
    assert "Largest group among A's misses: searched and not found" in text or "found and not used" in text
    assert "G minus A: " in text and verdict.SIDE_WORDS in text
    apart = record["judges"][0]["tables"]["counted new cases, the other reader"]
    assert (apart["A"]["sessions"], apart["S"]["sessions"]) == (3 * G, 3 * G) and apart["S"]["right"] == 2 * G
    assert record["judges"][0]["range"]["cases"] == 3 * G and len(record["pins"]["apart"]) == 1


def test_only_the_judges_of_the_rules_give_a_verdict(story, tmp_path):
    """Another judge, or the second one with another text, is refused; the pairs are the ones the rules name."""
    class Kind(Marker):
        def mark(self, item):
            return "right" if "right" in item["marks"] else marks.UNKNOWING[0]
    assert [tuple(judge.values()) for judge in verdict.JUDGES] == [
        ("claude-p", "claude-sonnet-5-6", "low"), ("claude-p", "claude-opus-5-6", "medium")]
    way(story, tmp_path, know, never, person=Kind, second=Kind)
    runs = [tmp_path / f"block-{seed}" for seed in (1, 2, 3)]
    files = (runs, tmp_path / "judged", story.path, story.list, tmp_path / "check", tmp_path / "sheet", tmp_path / "filled")
    with pytest.raises(RehearsalError, match="the judge the rules name"):
        verdict.verdict(*files, tmp_path / "x", page=PAGE, second=tmp_path / "second")
    path = tmp_path / "second" / judging.PUBLIC
    whole = json.loads(path.read_text(encoding="utf-8"))
    program = {"version": "2.1.999 (Claude Code)", "sha256": "0" * 64}
    for expected, change, words in (((JUDGED[0], verdict.JUDGES[1]), {}, "the judge the rules name"),
                                    (JUDGED, {"judge_text_sha256": "0" * 64}, "the judge's text"), (JUDGED, {"program": program}, "program"),
                                    (JUDGED, {"items_sha256": "0" * 64}, "same replies")):
        path.write_text(json.dumps({**whole, **change}), encoding="utf-8")
        with pytest.raises(RehearsalError, match=words):
            verdict.verdict(*files, tmp_path / "x", page=PAGE, second=tmp_path / "second", expected=expected)
    path.write_text(json.dumps(whole), encoding="utf-8")
    path = tmp_path / "judged" / judging.PUBLIC
    whole = json.loads(path.read_text(encoding="utf-8"))
    for change, words in (({"judge_text_sha256": "0" * 64}, "the judge's text"), ({"program": program}, "program")):
        path.write_text(json.dumps({**whole, **change}), encoding="utf-8")
        with pytest.raises(RehearsalError, match=words):
            verdict.verdict(*files, tmp_path / "x", page=PAGE, second=tmp_path / "second", expected=JUDGED)


def test_a_later_count_can_join_every_final_mark_from_one_file(story, tmp_path):
    """Id, run, case, set-up and mark of every reply with a mark, code's own too; nothing of it in the public record,
    and no such file while a judging is missing."""
    class Fails(Marker):
        broken = True

        def mark(self, item):
            if Fails.broken and "shed 0" in item["question"]:
                raise ValueError("made up")
            return super().mark(item)
    runs = ask(story, tmp_path, exact, know)
    check(runs, [], story.path, story.list, tmp_path / "check")
    items, source = judging.run_items(runs, story.path, tmp_path / "check")
    place = tmp_path / "judged" / chain.PRIVATE / judging.FINAL
    assert judge_all(tmp_path / "judged", items, Fails(), source)["failed"] and not place.exists()
    Fails.broken = False
    record = judge_all(tmp_path / "judged", items, Fails(), source)
    rows = [json.loads(text) for text in place.read_text(encoding="utf-8").splitlines()]
    given = {row["id"]: row["mark"] for row in record["marks"]}
    held = {}
    for run_ in runs:
        _, lines, sha = judging.whole_run(run_, chain.case_snapshot(story.path)[1])
        held.update({line["id"]: {"run": sha, "case": i, "set_up": arm, "mark": line["entry"].get("mark") or given[line["id"]]}
                     for i, arms in lines.items() for arm, line in arms.items()})
    assert {row.pop("id"): row for row in rows} == held and len(rows) == len(held) == len(given) + len(record["by_code"])
    assert record["by_code"] and given and place.stat().st_mode & 0o777 == 0o600
    assert "place" not in record and not any(set(row) & {"case", "set_up"} for row in record["marks"])


def test_the_second_judge_decides_with_the_first_when_the_second_marker_differs(story, tmp_path):
    class Kind(Marker):  # lets every reply pass
        def mark(self, item):
            return "right" if "right" in item["marks"] else marks.UNKNOWING[0]
    text, record = way(story, tmp_path / "a", know, never, person=Kind)
    assert record["result"] == verdict.SECOND and record["second_marker"]["second_judge_needed"]
    text, record = way(story, tmp_path / "b", know, never, person=Kind, second=Kind)
    assert record["result"] == verdict.DISAGREE and [j["result"] for j in record["judges"]] == [verdict.WIN, verdict.TIE]
    text, record = way(story, tmp_path / "c", know, never, person=Kind, second=Marker)
    assert record["result"] == verdict.WIN and len(record["judges"]) == 2
    with pytest.raises(RehearsalError, match="does not ask for the second judge"):
        way(story, tmp_path / "d", know, never, second=Kind)


def test_the_page_says_no_more_than_was_decided(story, tmp_path):
    """The next work under a win alone and from the groups of the rules; what was not run, given or decided is named."""
    class Kind(Marker):
        def mark(self, item):
            return "right" if "right" in item["marks"] else marks.UNKNOWING[0]

    def lost(case):  # invents where nothing stands, and says less than the answer elsewhere
        return "It is Z000." if not case["expected"] or case["kind"] == "changed fact" else know(case)
    text, record = way(story, tmp_path / "a", know, never, person=Kind, second=Kind)
    assert record["result"] == verdict.DISAGREE and "By judge 1 alone: win." in text and "By judge 2 alone: tie shown." in text
    assert "Largest group" not in text and "Judge 1: " not in text and "Next work" not in text
    assert "The sheet was marked by: not given. The questions were written by: not given." in text
    assert "V minus A: V was not run" in text and "V minus S: V was not run" in text and "G minus A: +" in text
    text, record = way(story, tmp_path / "b", know, never, marked_by="a\nhelper", questions_by="another model")
    assert "Judge 1: win." in text and "alone" not in text and "A's misses: none. Beside these groups, a case without an answer: 0" in text
    assert "The sheet was marked by: a helper. The questions were written by: another model." in text
    assert "Additions in right replies: counted in a pass of its own after the marks; NOT part of this record." in text
    assert "Left out by rule, new cases: still in the prompt 1; the question's own text is stored before T 0; refused 0" in text
    assert "Left out by rule, old cases: still in the prompt 0;" in text
    found = {**record, "judges": [{**record["judges"][0], "misses": {verdict.NO_ANSWER: 9, verdict.MISSES[1]: 2, verdict.MISSES[2]: 1},
                                   "sides": {}}]}
    text = verdict.render(found)
    assert "Largest group among A's misses: searched and not found\n" in text and "G minus A: G was not run" in text
    assert "A's misses: searched and not found 2; found and not used 1. Beside these groups, a case without an answer: 9" in text
    for undecided in (verdict.CHANGED, verdict.DISAGREE, verdict.SECOND):
        text = verdict.render({**found, "result": undecided})
        assert "By judge 1 alone: win." in text and "Largest group" not in text


def test_the_commands_after_the_readers_take_what_the_check_fixes(story, blocks, tmp_path):
    """Their options, on runs of the scripted reader, which no test of the rules is: the record names it, and the steps after
    it stop. Without the page, the judge's text or the seed no check is made."""
    text = tmp_path / "text"
    text.write_text(f"  {TEXT}\n", encoding="utf-8")
    files = (*[part for block in blocks for part in ("--run", block)], "--cases", story.path, "--left-out", story.list)
    fixed = ("--page", PAGE, "--judge-text", text, "--sheet-seed", 11)
    for i in (0, 2, 4):
        done = command(tmp_path, "check", *files, "--out", tmp_path / "check", *fixed[:i], *fixed[i + 2:])
        assert done.returncode == 2 and "arguments are not valid" in done.stderr and not (tmp_path / "check").exists()
    done = command(tmp_path, "check", *files, "--out", tmp_path / "check", *fixed, "--replaced", blocks[0])
    assert done.returncode == 2 and "each once" in done.stderr
    done = command(tmp_path, "check", *files, "--out", tmp_path / "check", *fixed)
    assert done.returncode == 1 and "FAILED: every run used its named model and effort" in done.stdout, done.stderr
    record = json.loads((tmp_path / "check").read_text(encoding="utf-8"))
    assert (record["judge_text_sha256"], record["sheet_seed"]) == (sha256(TEXT.encode()).hexdigest(), 11)
    later = (*files, "--check", tmp_path / "check", "--judged", tmp_path, "--out", tmp_path / "out")
    for step in (("second-sheet", *later), ("verdict", *later, "--sheet", tmp_path, "--filled", text, "--page", PAGE,
                                            "--accept-code-change", "why", "--marked-by", "a", "--questions-by", "b")):
        done = command(tmp_path, *step)
        assert done.returncode == 2 and "did not pass" in done.stderr


def test_a_verdict_needs_the_readers_own_code_in_every_step(story, tmp_path, monkeypatch):
    """The code of one step after another differs from the readers'; a reason lets the verdict stand, in its first line."""
    way(story, tmp_path, know, never)
    runs = [tmp_path / f"block-{seed}" for seed in (1, 2, 3)]
    files = [runs, tmp_path / "judged", story.path, story.list, tmp_path / "check", tmp_path / "sheet", tmp_path / "filled"]

    def ask_(out, **more):
        text = verdict.verdict(*files, tmp_path / f"v-{out}", **{"page": PAGE, "expected": JUDGED, **more})
        return text.splitlines()[0], json.loads((tmp_path / f"v-{out}" / "verdict.json").read_text(encoding="utf-8"))
    with pytest.raises(RehearsalError, match="only where the code changed"):
        ask_("x", accept="no reason")
    with pytest.raises(RehearsalError, match="page of rules"):
        ask_("x", page=story.path)
    for place, step in ((tmp_path / "judged" / judging.PUBLIC, "judging"), (tmp_path / "sheet" / "key.json", "sheet")):
        whole = place.read_text(encoding="utf-8")
        place.write_text(json.dumps({**json.loads(whole), "checkout_source": "0" * 64}), encoding="utf-8")
        line, record = ask_(step)
        assert line == f"RESULT: {verdict.CHANGED}" and record["other_code_in"] == [step] and record["judges"][0]["result"] == verdict.WIN
        place.write_text(whole, encoding="utf-8")
    with monkeypatch.context() as changed:
        changed.setattr(chain, "checkout_source", lambda: "0" * 64)
        assert ask_("verdict")[1]["other_code_in"] == ["verdict"]
        with pytest.raises(RehearsalError, match="its reason"):
            ask_("x", accept=" ")
        line, record = ask_("accepted", accept="a label\nwas wrong")
        assert line == "RESULT: win; CODE CHANGED since the readers (verdict), accepted: a label was wrong"
        assert check(runs, [], story.path, story.list, tmp_path / "again")["other_code"]
    (tmp_path / "judged" / judging.PUBLIC).write_text(json.dumps({
        **json.loads((tmp_path / "judged" / judging.PUBLIC).read_text(encoding="utf-8")),
        "check_sha256": before_judging.digest(tmp_path / "again")}), encoding="utf-8")
    key = tmp_path / "sheet" / "key.json"
    key.write_text(json.dumps({**json.loads(key.read_text(encoding="utf-8")),
                               "check_sha256": before_judging.digest(tmp_path / "again")}), encoding="utf-8")
    files[4] = tmp_path / "again"
    line, record = ask_("check-step")  # a check after a judging began is a second look, too
    assert line == f"SECOND LOOK; RESULT: {verdict.CHANGED}" and record["other_code_in"] == ["check"]


def test_only_the_judge_the_check_fixed_is_paid(story, blocks, tmp_path, monkeypatch):
    """Another judge, text or program is refused before the first item: nothing is asked and no folder is made."""
    check(blocks, [], story.path, story.list, tmp_path / "check")
    items, source = judging.run_items(blocks, story.path, tmp_path / "check")

    class Never(Marker):
        def mark(self, item):
            raise AssertionError("an item was paid")

    class Other(Never):
        text = "Give one mark. An addition is wrong."
    program = {"version": "2.1.999 (Claude Code)", "sha256": "0" * 64}
    for judge, judges, on, words in ((Never(), None, {}, "the judge the rules name"), (Other(), JUDGED, {}, "the judge's text"),
                                     (Never(), JUDGED, {"program": program}, "program")):
        with monkeypatch.context() as changed:
            changed.setattr(chain, "runs_on", lambda *routes, on=on: on)
            with pytest.raises(RehearsalError, match=words):
                judge_all(tmp_path / "judged", items, judge, source, judges=judges)
    assert not (tmp_path / "judged").exists() and [pair["judge_model"] for pair in before_judging.JUDGES] == [
        "claude-sonnet-5-6", "claude-opus-5-6"]
    assert source["own"]["wanted"] == {"judge_text_sha256": sha256(TEXT.encode()).hexdigest(), "program": None}


def test_the_sheet_is_the_one_draw_the_check_fixed(story, tmp_path):
    """The seed stands in the check: the same draw whatever order the runs are named in, and no other sheet is taken."""
    way(story, tmp_path, know, never)
    runs = [tmp_path / f"block-{seed}" for seed in (1, 2, 3)]
    files = tmp_path / "judged", story.path, story.list, tmp_path / "check"

    def held(folder):
        return json.loads((tmp_path / folder / "key.json").read_text(encoding="utf-8"))

    def rows(key):
        return sorted((row["arm"], row["item"]) for row in key["rows"].values())
    verdict.second_sheet(runs[::-1], *files, tmp_path / "turned")
    assert rows(held("turned")) == rows(held("sheet")) and held("sheet")["seed"] == SEED
    record = json.loads((tmp_path / "out" / "verdict.json").read_text(encoding="utf-8"))
    assert record["pins"]["sheet"] == {"seed": SEED, "filled_sha256": before_judging.digest(tmp_path / "filled")}
    path, whole = tmp_path / "sheet" / "key.json", held("sheet")
    used = {row["item"] for row in whole["rows"].values()}
    other = next(line["id"] for line in json.loads((tmp_path / "judged" / judging.PUBLIC).read_text(encoding="utf-8"))["marks"]
                 if line["id"] not in used)
    first = next(iter(whole["rows"]))
    for change in ({"seed": 6}, {"rows": {**whole["rows"], first: {**whole["rows"][first], "item": other}}}):
        path.write_text(json.dumps({**whole, **change}), encoding="utf-8")
        with pytest.raises(RehearsalError, match="not the one the check's seed draws"):
            verdict.verdict(runs, *files, tmp_path / "sheet", tmp_path / "filled", tmp_path / "x", page=PAGE, expected=JUDGED)
    path.write_text(json.dumps(whole), encoding="utf-8")
    for name in ("sheet/sheet.jsonl", "filled"):  # other replies in both files alike: not what the judge's marks are of
        given = [json.loads(text) for text in (tmp_path / name).read_text(encoding="utf-8").splitlines()]
        (tmp_path / name).write_text("".join(json.dumps({**row, "reply": "It is so."}) + "\n" for row in given), encoding="utf-8")
    with pytest.raises(RehearsalError, match="changed after it was drawn"):
        verdict.verdict(runs, *files, tmp_path / "sheet", tmp_path / "filled", tmp_path / "x", page=PAGE, expected=JUDGED)


def test_a_block_run_again_is_named_and_a_check_after_a_judging_is_a_second_look(story, tmp_path):
    runs = ask(story, tmp_path, know, never, names=(1, 2, 3, 4))
    files = story.path, story.list
    record = check([runs[0], runs[1], runs[3]], [], *files, tmp_path / "check", replaced=[runs[2]])
    assert record["passed"] and record["replaced"] == [before_judging.digest(runs[2] / chain.READERS_PUBLIC)]
    assert not record["second_look"] and "SECOND LOOK" not in before_judging.lines_of(record)
    state = runs[2] / chain.PRIVATE / chain.STATE  # a block that never came to its record is named by its state
    (runs[2] / chain.READERS_PUBLIC).unlink()
    state.write_text(json.dumps({**json.loads(state.read_text(encoding="utf-8")), "seed": 4}), encoding="utf-8")
    record = check([runs[0], runs[1], runs[3]], [], *files, tmp_path / "used", replaced=[runs[2]])
    assert [i for i, entry in enumerate(record["conditions"]) if not entry["passed"]] == [1]  # its seed is used up
    for replaced, words in (([runs[0]], "each once"), ([tmp_path], "no run")):
        with pytest.raises(RehearsalError, match=words):
            check([runs[0], runs[1], runs[3]], [], *files, tmp_path / "x", replaced=replaced)
    items, source = judging.run_items([runs[0], runs[1], runs[3]], story.path, tmp_path / "check")
    judge_all(tmp_path / "judged", items, Marker(), source)
    record = check([runs[0], runs[1], runs[3]], [], *files, tmp_path / "after")
    assert record["second_look"] and "SECOND LOOK: a judging" in before_judging.lines_of(record)
    first = ask(story, tmp_path / "new", know, never)
    assert not check(first, [], *files, tmp_path / "fifth")["second_look"]
    assert check(first, [], *files, tmp_path / "sixth", replaced=[runs[0]])["second_look"]  # or one they replace


@pytest.fixture
def named(monkeypatch):
    """Scripted judges under the models of the rules, so that a second judge is another judge."""
    monkeypatch.setattr(chain, "runs_on", lambda *routes: next(({"judge_model": pair[0], "judge_effort": pair[1]} for route in routes
                                                                if (pair := getattr(route, "pair", None))), {}))


class First(Marker):
    pair = "claude-sonnet-5-6", "low"


class Second(Marker):
    pair = "claude-opus-5-6", "medium"


def test_a_judging_done_again_is_a_second_look(story, tmp_path, named):
    """A second folder of one judge, or a judging under another check that was made before any judging, stands in the
    verdict's first line; the second judge the sheet asks for and a judging that goes on in its folder do not."""
    class Kind(Marker):
        def mark(self, item):
            return "right" if "right" in item["marks"] else marks.UNKNOWING[0]
    text, record = way(story, tmp_path, know, never, judge=First, person=Kind, second=Second)
    assert not record["second_look"] and "SECOND LOOK" not in text and len(record["judges"]) == 2
    assert [entry["record_sha256"] for entry in record["pins"]["judges"]] == [
        before_judging.digest(tmp_path / name / judging.PUBLIC) for name in ("judged", "second")]
    runs = [tmp_path / f"block-{seed}" for seed in (1, 2, 3)]
    files = story.path, story.list
    marker = runs[0] / chain.PRIVATE / judging.BEGAN
    listed = json.loads(marker.read_text(encoding="utf-8"))
    assert [entry["judge"]["judge_model"] for entry in listed] == ["claude-sonnet-5-6", "claude-opus-5-6"]

    def page(name):
        return verdict.verdict(runs, tmp_path / "judged", *files, tmp_path / "check", tmp_path / "sheet", tmp_path / "filled",
                               tmp_path / name, page=PAGE, second=tmp_path / "second", expected=JUDGED).splitlines()[0]
    items, source = judging.run_items(runs, story.path, tmp_path / "check")
    judge_all(tmp_path / "judged", items, First(), source)  # it goes on in its own folder
    assert json.loads(marker.read_text(encoding="utf-8")) == listed and not page("same").startswith("SECOND LOOK")
    judge_all(tmp_path / "again", items, First(), source)
    assert page("twice").startswith("SECOND LOOK; RESULT: ")
    for run_ in runs:  # as if the second folder had never been, but another check had let a judging through
        (run_ / chain.PRIVATE / judging.BEGAN).write_text(json.dumps([listed[0], {**listed[1], "check_sha256": "0" * 64}]))
    assert page("other").startswith("SECOND LOOK; RESULT: ")
    for broken in ("{", "{}", "[1]", json.dumps([{**listed[0], "judge": "one"}]), json.dumps([{"folder": "0" * 64}])):
        marker.write_text(broken)
        with pytest.raises(RehearsalError, match="cannot be read; put the file back"):
            page("broken")
    with pytest.MonkeyPatch.context() as patch:  # also where the check knows of a second look by itself
        fits = verdict.passed_check
        patch.setattr(verdict, "passed_check", lambda *given: {**fits(*given), "second_look": True})
        with pytest.raises(RehearsalError, match="cannot be read"):
            page("broken")


def test_a_judging_folder_is_known_by_its_key_and_not_by_its_path(story, tmp_path, named):
    """Moved away and the same command given again, it is a second judging; stopped, renamed and gone on with, it is one."""
    runs = ask(story, tmp_path, know, never)
    check(runs, [], story.path, story.list, tmp_path / "check")
    items, source = judging.run_items(runs, story.path, tmp_path / "check")
    marked = []

    class Stops(First):
        def mark(self, item):
            marked.append(item["id"])
            if len(marked) == 3:
                raise KeyboardInterrupt
            return super().mark(item)
    with pytest.raises(KeyboardInterrupt):
        judge_all(tmp_path / "judged", items, Stops(), source)
    (tmp_path / "judged").rename(tmp_path / "renamed")
    judge_all(tmp_path / "renamed", items, First(), source)
    sha = before_judging.digest(tmp_path / "check")
    assert [len(judging.begun(run_)) for run_ in runs] == [1, 1, 1] and not judging.judged_again(runs, sha)
    (tmp_path / "renamed").rename(tmp_path / "away")
    judge_all(tmp_path / "renamed", items, First(), source)
    assert [len(judging.begun(run_)) for run_ in runs] == [2, 2, 2] and judging.judged_again(runs, sha)


def test_two_checks_before_any_judging_are_one_look_each(story, tmp_path, named):
    runs = ask(story, tmp_path, know, never)
    for name, seed in (("one", 5), ("two", 6)):
        assert not check(runs, [], story.path, story.list, tmp_path / name, sheet_seed=seed)["second_look"]
    for name in ("one", "two"):
        items, source = judging.run_items(runs, story.path, tmp_path / name)
        judge_all(tmp_path / f"judged-{name}", items, First(), source)
        assert judging.judged_again(runs, before_judging.digest(tmp_path / name)) is (name == "two")


@pytest.mark.parametrize("flips, needed", [([("A", 9)], True), ([("A", 5), ("S", 4)], False), ([("A", 5), ("S", 5)], True),
                                           ([("A", 3)], True), ([("A", 2)], False)])
def test_the_edges_of_the_second_markers_rule(tmp_path, flips, needed):
    """Ten that differ, or a move of ten points: three of the thirty replies of one set-up."""
    rows = [{"id": f"{arm}{i}", "question": "Q?", "expected": "x", "stale": "", "reply": "r", "marks": list(marks.SCORED), "person": None}
            for arm in ("A", "S") for i in range(30)]
    readings = {(i, arm): [{"id": f"item-{arm}{i}", "mark": "right"}] for arm in ("A", "S") for i in range(30)}
    (tmp_path / "key.json").write_text(json.dumps({"seed": 1, "check_sha256": "c", "rows": {
        f"{arm}{i}": {"item": f"item-{arm}{i}", "arm": arm, "kind": "old fact"} for arm in ("A", "S") for i in range(30)}}))
    (tmp_path / "sheet.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    flipped = {f"{arm}{i}" for arm, n in flips for i in range(n)}
    filled = tmp_path / "filled"
    filled.write_text("".join(json.dumps({**row, "person": "wrong" if row["id"] in flipped else "right"}) + "\n" for row in rows))
    found = verdict.second_marker(tmp_path, filled, readings, "c")
    assert (found["differ"], found["second_judge_needed"]) == (len(flipped), needed)
    filled.write_text("".join(json.dumps({**row, "person": "perhaps"}) + "\n" for row in rows))
    with pytest.raises(RehearsalError, match="filled sheet"):
        verdict.second_marker(tmp_path, filled, readings, "c")


# The check, and what refuses to go on without it.

@pytest.fixture(scope="module")
def blocks(story, tmp_path_factory):
    return ask(story, tmp_path_factory.mktemp("blocks"), know, never)


def copied(blocks, folder, change=None, which=1):
    copies = [folder / block.name for block in blocks]
    for block, copy in zip(blocks, copies):
        shutil.copytree(block, copy)
    if change:
        path = copies[which] / chain.READERS_PUBLIC
        record = json.loads(path.read_text(encoding="utf-8"))
        held = {row["case"]: copies[which] / chain.PRIVATE / chain.CASES / f"case-{row['case']}.json" for row in record["cases"]}
        lines = {i: json.loads(place.read_text(encoding="utf-8")) for i, place in held.items()}
        change(record, lines)
        path.write_text(json.dumps(record), encoding="utf-8")
        for i, place in held.items():
            place.write_text(json.dumps(lines[i]), encoding="utf-8")
    return copies


def entries(record, arm, n):
    return [row["arms"][arm] for row in record["cases"]][:n]


def fail(arm, n):
    def change(record, lines):
        for row in record["cases"][:n]:
            for entry in (row["arms"][arm], lines[row["case"]]["arms"][arm]["entry"]):
                entry["outcome"] = "route error"
            lines[row["case"]]["arms"][arm]["entry"].update(mark=marks.FAILED, by="code")
    return change


def late(n):
    def change(record, lines):
        for entry in entries(record, "A", n):
            entry.update(tool_timeouts=2, shortfalls={"an error": 1})
    return change


def prompts(word, instead):
    def change(record, lines):
        shown = lines[0]["arms"]["S"]["prompt"]
        shown["system"] = shown["system"].replace(word, instead)
    return change


def drop(record, lines):
    record["cases"].pop()


TOTAL = 3 * (3 * G + 1) + 1  # the sessions of A in the three blocks, and as many of S


@pytest.mark.parametrize("change, broken", [
    (None, []), (lambda r, _: r.update(cap=9000), [0]), (lambda r, _: r.update(seed=1), [1]),
    (lambda r, _: r.update(reader_setting="0" * 64), [0]),
    (lambda r, _: r["cases"][0].update(tail_left=99), [2]), (lambda r, _: r.update(reader_model="claude-opus-5-6"), [3]),
    (drop, [5]), (prompts("You", "We"), [6]), (prompts("Today's date is", "It is"), [6, 7]),
    (lambda r, _: r.update(arms=["A", "G", "S"]), [5, 10]),
    (fail("S", 2), []), (fail("S", 3), [8]), (fail("A", 4), [8]), (late(3), []), (late(4), [9])])
def test_the_check_names_the_condition_that_does_not_hold(story, blocks, tmp_path, change, broken):
    """Two of 67 sessions are 3.0% apart at most; four of 67 are more than 5%."""
    assert TOTAL == 67
    record = check(copied(blocks, tmp_path, change), [], story.path, story.list, tmp_path / "check")
    assert [i for i, entry in enumerate(record["conditions"]) if not entry["passed"]] == broken
    assert record["passed"] is (not broken) and (tmp_path / "check").stat().st_mode & 0o777 == 0o600
    text = before_judging.lines_of(record)
    assert text.count("FAILED") == len(broken) and "shed" not in text
    if broken == [9]:
        assert "A: 0 of 67 sessions failed; 4 hold a search out of time; other shortfalls: an error 4" in text


def record_of(cases_run, *arms):
    return {"cases_run": cases_run, "arms": list(arms)}


ALL, NEW = record_of("all", "A", "G", "S", "V"), record_of("new", "A", "S")


@pytest.mark.parametrize("blocks, apart, held", [
    ([ALL, NEW, NEW], [], True), ([NEW, record_of("all", "A", "S"), NEW], [NEW], True),
    ([ALL, NEW, NEW, NEW], [], False), ([ALL, NEW], [], False), ([ALL, ALL, NEW], [], False), ([NEW, NEW, NEW], [], False),
    ([ALL, NEW, record_of("new", "A", "S", "G")], [], False), ([record_of("all", "A", "N", "S"), NEW, NEW], [], False),
    ([ALL, NEW, NEW], [NEW, NEW], False), ([ALL, NEW, NEW], [ALL], False)])
def test_the_blocks_are_exactly_those_of_the_rules(blocks, apart, held):
    assert before_judging.rules_blocks(blocks, apart) is held


def test_a_verdict_over_a_fourth_block_is_refused(story, tmp_path, monkeypatch):
    """A faulty block beside its repeat: the check stops it, and so does the verdict when a check did not."""
    runs = ask(story, tmp_path, know, never, names=(1, 2, 3, 4))
    found = check(runs, [], story.path, story.list, tmp_path / "check")
    assert [i for i, entry in enumerate(found["conditions"]) if not entry["passed"]] == [5, 10]
    for entry in found["conditions"]:
        entry["passed"] = True
    (tmp_path / "forced").write_text(json.dumps({**found, "passed": True}), encoding="utf-8")
    items, source = judging.run_items(runs, story.path, tmp_path / "forced")
    judge_all(tmp_path / "judged", items, Marker(), source)
    with pytest.raises(RehearsalError, match="exactly the three blocks"):
        verdict.inputs(runs, tmp_path / "judged", story.path, story.list, tmp_path / "forced")


def test_a_later_block_that_differs_is_refused_before_a_reader_is_asked(story, blocks, tmp_path, monkeypatch):
    asked, step = [], reader.ScriptedReader.step
    monkeypatch.setattr(reader.ScriptedReader, "step", lambda self, *a: (asked.append(1), step(self, *a))[1])
    route = reader.ScriptedReader(rules(story, know, never))

    def later(name, route=route, **options):
        return chain.chain(story.built, story.path, tmp_path / name, route, None, **{
            "arms": ["A", "S"], "seed": 8, "only": "new", "readers_only": True, "like": blocks[0], **ONE, **options})
    for options, words in (({"cap": 9000}, "in cap;"), ({"seed": 1}, "the seed"), ({"reserve": 99}, "in reserve;"),
                           ({"route": reader.ScriptedReader([])}, "in reader_setting;")):
        with pytest.raises(RehearsalError, match=words):
            later("refused", **options)
    with monkeypatch.context() as changed:
        changed.setattr(chain, "runs_on", lambda *routes: {"program": {"version": "2.1.999", "sha256": "0" * 64}})
        with pytest.raises(RehearsalError, match="in program;"):
            later("refused")
    assert asked == [] and not (tmp_path / "refused").exists()
    assert later("other", route=reader.ScriptedReader([]), another_reader=True)["complete"] and later("good")["complete"]


def test_blocks_under_different_logins_are_named_without_the_login(story, blocks, tmp_path):
    copies = copied(blocks, tmp_path, lambda r, _: r.update(login="a" * 64), which=2)
    check = {"runs": [before_judging.digest(copy / chain.READERS_PUBLIC) for copy in copies], "apart": []}
    assert verdict.logins(copies, check) == [[1, 2], [3]] and verdict.logins(blocks, {
        "runs": [before_judging.digest(block / chain.READERS_PUBLIC) for block in blocks], "apart": []}) == [[1, 2, 3]]


def test_failed_sessions_alike_on_both_sides_have_their_own_limit(story, blocks, tmp_path):
    def both(record, lines):
        fail("A", 4)(record, lines), fail("S", 4)(record, lines)
    record = check(copied(blocks, tmp_path, both), [], story.path, story.list, tmp_path / "check")
    assert not record["conditions"][8]["passed"]


def test_the_list_must_be_of_the_same_rooms(story, blocks, tmp_path):
    cases.left_out(story.built, story.path, tmp_path / "list", answers=1500, reserve=99)
    record = check(blocks, [], story.path, tmp_path / "list", tmp_path / "check")
    assert not record["passed"] and not record["conditions"][2]["passed"]


def test_no_judging_without_the_record_of_a_passed_check_of_these_runs(story, blocks, tmp_path):
    files = blocks, story.path
    check(blocks, [], story.path, story.list, tmp_path / "check")
    items, source = judging.run_items(*files, tmp_path / "check")
    assert source["check_sha256"] == before_judging.digest(tmp_path / "check")
    with pytest.raises(RehearsalError, match="other runs"):
        judging.run_items(blocks[:2], story.path, tmp_path / "check")
    record = json.loads((tmp_path / "check").read_text(encoding="utf-8"))
    record["conditions"][3]["passed"] = False
    (tmp_path / "red").write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(RehearsalError, match="did not pass"):
        judging.run_items(*files, tmp_path / "red")
    ask_ = ("judge", *[part for block in blocks for part in ("--run", block)], "--cases", story.path, "--judge", "scripted",
            "--out", tmp_path / "judged")
    done = command(tmp_path, *ask_)
    assert done.returncode == 2 and "arguments are not valid" in done.stderr and not (tmp_path / "judged").exists()
    done = command(tmp_path, *ask_, "--check", tmp_path / "check")
    assert done.returncode == 2 and "not one of the judge the rules name" in done.stderr and not (tmp_path / "judged").exists()
    # A judging made without the check, or under another, gives no verdict.
    items, bare = judging.run_items(*files)
    judge_all(tmp_path / "bare", items, Marker(), bare)
    with pytest.raises(RehearsalError, match="does not belong to this check"):
        verdict.inputs(blocks, tmp_path / "bare", story.path, story.list, tmp_path / "check")


def test_a_mark_that_is_lost_doubled_or_changed_stops_the_verdict(story, tmp_path):
    runs = ask(story, tmp_path, exact, never)
    checked = check(runs, [], story.path, story.list, tmp_path / "check")
    items, source = judging.run_items(runs, story.path, tmp_path / "check")
    judged = judge_all(tmp_path / "judged", items, Marker(), source)
    whole, sha = chain.case_snapshot(story.path)
    verdict.gathered(runs, judged, whole, sha, checked)

    def changed(**change):
        return {**json.loads(json.dumps(judged)), **change}
    first, code = judged["marks"][0], judged["by_code"][0]
    for broken in (changed(marks=judged["marks"][1:]), changed(marks=[*judged["marks"], {**first, "id": "more"}]),
                   changed(marks=[*judged["marks"], first]), changed(by_code=judged["by_code"][1:]),
                   changed(by_code=[*judged["by_code"], code]), changed(by_code=[{**code, "mark": marks.LIMIT}, *judged["by_code"][1:]]),
                   changed(failed=1), changed(counts={**judged["counts"], "failed": 1})):
        with pytest.raises(RehearsalError):
            verdict.gathered(runs, broken, whole, sha, checked)
    with pytest.raises(RehearsalError):
        verdict.gathered(runs[:2], judged, whole, sha, checked)


def test_the_stream_of_every_session_names_the_model(route_built, tmp_path, places, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    plan, given = chain_plan(route_built)
    account = login(fake(tmp_path, given, **plan), places)
    record = chain.chain(route_built.base / "built", route_built.path, tmp_path / "run", claude_route.ClaudeReader(account), None,
                         arms=["A", "S"], readers_only=True)
    held = judging.whole_run(tmp_path / "run", record["cases_sha256"])[1]

    def named(model=claude_route.MODEL):
        return before_judging.streams_name(tmp_path / "run", record, held, model)
    assert named() and not named("claude-sonnet-5-6")
    first, *_ = [line for lines in held.values() for line in lines.values() if "outcome" in line["entry"]]
    route = tmp_path / "run" / chain.PRIVATE / "route"
    path = route / first["stream"]
    whole = path.read_text(encoding="utf-8")
    path.write_text("", encoding="utf-8")  # a session whose stream is gone, though another file has a first message to spare
    (route / "stream-spare.jsonl").write_text(whole, encoding="utf-8")
    assert not named()
    outcome, first["entry"]["outcome"] = first["entry"]["outcome"], "route error"
    assert named()  # a session that failed may have ended before its first message
    path.write_text(whole.replace(claude_route.MODEL, "claude-sonnet-5-6"), encoding="utf-8")  # another model is refused in any
    assert not named()
    path.write_text(whole, encoding="utf-8")
    first["entry"]["outcome"] = outcome
    assert named()
    own = first["stream"]
    for other in (None, next(line["stream"] for lines in held.values() for line in lines.values() if line.get("stream", own) != own)):
        first["stream"] = other  # none, or that of another session
        assert not named()
    first["stream"] = own
    control = tmp_path / "run" / chain.PRIVATE / chain.CONTROL
    lines = json.loads(control.read_text(encoding="utf-8"))
    control.write_text(json.dumps({arm: {**line, "stream": own} for arm, line in lines.items()}), encoding="utf-8")
    assert not named()  # the control sessions, too
    control.unlink()
    assert not named()


def test_the_effort_trial_sends_one_prompt_a_time_and_prints_output_tokens(tmp_path, places):
    program = fake(tmp_path, [{"steps": [{"reply": "7"}]}])
    with pytest.raises(RehearsalError, match="inside the repository"):
        trial.trial(login(program, places), ["claude-opus-5-6"], ("low",), Path(trial.__file__).with_name("trial-out"))
    text = trial.trial(login(program, places), ["claude-opus-5-6"], ("low", "high"), tmp_path / "trial")
    seen = [e["args"] for e in fixtures.records_of(program) if "-p" in e["args"]]
    assert [args[args.index("--effort") + 1] for args in seen] == ["low", "high"]
    assert [line.split()[:2] + line.split()[-1:] for line in text.splitlines()[1:]] == [
        ["claude-opus-5-6", "low", "reply"], ["claude-opus-5-6", "high", "reply"]] and "output tokens" in text
    assert Path(tmp_path / "trial" / "route").is_dir()


@pytest.mark.parametrize("usage, shown", [({"output_tokens": 0, "usage_unknown": 1}, "unknown"), ({"output_tokens": 12}, "12")])
def test_the_effort_trial_shows_tokens_nobody_reported_as_unknown(tmp_path, monkeypatch, usage, shown):
    monkeypatch.setattr(trial.TrialReader, "__init__", lambda self, *a, **k: None)
    monkeypatch.setattr(trial.TrialReader, "pause", lambda self: None)
    monkeypatch.setattr(trial.TrialReader, "session", lambda self, *a: SimpleNamespace(usage=usage, outcome="route error"))
    text = trial.trial(None, ["claude-opus-5-6"], ("low",), tmp_path / "trial")
    assert text.splitlines()[1].split()[2] == shown


def test_the_effort_trial_command_passes_the_pressure_gate_and_says_how_to_go_on(tmp_path, monkeypatch, capsys):
    seen = []

    def stopped(*args, **options):
        seen.append(options)
        raise KeyboardInterrupt
    for name in ("HOME", "HERMES_HOME"):
        monkeypatch.setenv(name, str(tmp_path))
    monkeypatch.setattr(trial, "trial", stopped)
    monkeypatch.setattr(run, "_account", lambda args: None)
    monkeypatch.setattr(claude_route, "memory_pressure", lambda: 1)
    argv = ["effort-trial", "--out", str(tmp_path / "trial"), "--model", "claude-opus-5-6"]
    for more, gate in (([], False), (["--memory-pressure-gate"], True)):
        assert run.main([*argv, *more]) == 130 and seen[-1]["pressure_gate"] is gate
    assert capsys.readouterr().err == "memory experiment interrupted; run it again with a new --out\n" * 2



@pytest.mark.parametrize("stop, code", [(reader.ProviderStop({"error": "rate_limit"}), 75), (reader.RouteStop("model"), 78),
                                        (reader.MemoryPressure(), 76), (reader.VectorStop({}), 79), (reader.Stuck("made up"), 3)])
def test_an_effort_trial_that_is_stopped_asks_for_a_new_folder(tmp_path, monkeypatch, capsys, stop, code):
    def stopped(*args, **options):
        raise stop
    for name in ("HOME", "HERMES_HOME"):
        monkeypatch.setenv(name, str(tmp_path))
    monkeypatch.setattr(trial, "trial", stopped)
    monkeypatch.setattr(run, "_account", lambda args: None)
    assert run.main(["effort-trial", "--out", str(tmp_path / "trial"), "--model", "claude-opus-5-6"]) == code
    said = capsys.readouterr().err
    assert "run it again with a new --out" in said and "the same command" not in said

def test_a_stopped_command_says_run_the_same_one_only_where_that_goes_on(capsys):
    for command_ in ("chain", "judge", "asof", "measure", "stage0-embed", None):
        assert run._interrupted(command_) == 130 and "run the same command to continue" in capsys.readouterr().err
    for command_ in ("effort-trial", "join", "left-out", "check", "second-sheet", "verdict"):  # each refuses the file or folder it began
        assert run._interrupted(command_) == 130 and capsys.readouterr().err.endswith("; run it again with a new --out\n")


def test_a_list_made_outside_git_is_a_list(story, tmp_path):
    listed = json.loads(story.list.read_text(encoding="utf-8"))
    (tmp_path / "list").write_text(json.dumps({**listed, "checkout_commit": None}), encoding="utf-8")
    assert read.load_public(tmp_path / "list", cases.LIST)["checkout_commit"] is None


def test_the_check_holds_for_the_private_files_it_read(story, blocks, tmp_path):
    """A prompt, a reply, the state or a stream changed, or gone, after the check: no judging and no verdict; what a judging
    itself leaves in the run is none of them."""
    runs = copied(blocks, tmp_path)
    check(runs, [], story.path, story.list, tmp_path / "check")
    items, source = judging.run_items(runs, story.path, tmp_path / "check")
    judge_all(tmp_path / "judged", items, Marker(), source)
    assert verdict.inputs(runs, tmp_path / "judged", story.path, story.list, tmp_path / "check")
    private = runs[1] / chain.PRIVATE
    (private / "route").mkdir(exist_ok=True)
    case = next(iter(sorted((private / chain.CASES).glob("case-*.json"))))
    line = json.loads(case.read_text(encoding="utf-8"))
    line["arms"]["A"]["prompt"]["user"] += " "
    for path, text in ((case, json.dumps(line)), (private / chain.STATE, "{}"), (private / "route" / "stream-x.jsonl", "")):
        whole = path.read_bytes() if path.exists() else None
        path.write_text(text, encoding="utf-8")
        for step in (lambda: judging.run_items(runs, story.path, tmp_path / "check"),
                     lambda: verdict.inputs(runs, tmp_path / "judged", story.path, story.list, tmp_path / "check")):
            with pytest.raises(RehearsalError, match="not as the check read them"):
                step()
        path.write_bytes(whole) if whole is not None else path.unlink()
    assert verdict.inputs(runs, tmp_path / "judged", story.path, story.list, tmp_path / "check")


def test_two_judgings_that_begin_at_once_both_stand_in_the_list(tmp_path, monkeypatch):
    (tmp_path / chain.PRIVATE).mkdir()
    lines = [{"check_sha256": "0" * 64, "folder": f"{n:064x}", "judge": {"judge": "scripted"}} for n in range(8)]
    begun = judging.begun

    def slow(run_):
        found = begun(run_)
        time.sleep(0.05)
        return found
    monkeypatch.setattr(judging, "begun", slow)
    workers = [threading.Thread(target=judging.add_begun, args=(tmp_path, line)) for line in lines]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    assert sorted(begun(tmp_path), key=lambda line: line["folder"]) == lines
    assert sorted(path.name for path in (tmp_path / chain.PRIVATE).iterdir()) == ["judging-began.json", "judging-began.lock"]


def test_a_broken_list_stops_the_verdict_even_where_a_second_look_is_known(tmp_path):
    line = {"check_sha256": "0" * 64, "folder": "1" * 64, "judge": {"judge": "scripted"}}
    for name, text in (("one", json.dumps([line])), ("two", "{")):
        (tmp_path / name / chain.PRIVATE).mkdir(parents=True)
        (tmp_path / name / chain.PRIVATE / judging.BEGAN).write_text(text, encoding="utf-8")
    with pytest.raises(RehearsalError, match="cannot be read"):
        judging.judged_again([tmp_path / "one", tmp_path / "two"], "f" * 64)
