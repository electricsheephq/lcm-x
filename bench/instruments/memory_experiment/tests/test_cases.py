"""The joined case file and the list of cases left out by rule, on made-up questions."""

import json
from contextlib import ExitStack
from hashlib import sha256
from types import SimpleNamespace

import pytest

from bench.instruments.exact_rerun_rehearsal import read
from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError
from bench.instruments.memory_experiment import asof, cases, chain, fixture, marks, prompt, run
from bench.instruments.memory_experiment.tests.test_run_steps import command


def line(cohort, number, turn, **more):
    own = {"fact": {"sources": [number, number + 1], "answer": f"answer {number}", "answer_alt": ["another form"]},
           "superseded": {"old": [number], "new": [number + 3, number + 2], "answer": "new", "stale_answer": "old"},
           "no_answer": {}}[cohort]
    return {"id": f"{cohort}-{number}", "cohort": cohort, "turn": turn, "opening": "person",
            "question": f"Question {number}?", **own, **more}


def spread(total, moments, first):
    """``total`` made-up lines over ``moments`` turns: facts, changed facts and questions without an answer."""
    return [line(("fact", "superseded", "no_answer", "fact")[i % 4], first + i, first * 10 + i % moments) for i in range(total)]


OLD = [{"turn": 7, "question": f"Old {i}?", "expected": "x", "holds": 3, "kind": "rule"} for i in range(26)]


def write(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return path


@pytest.fixture
def files(tmp_path):
    return [("new", write(tmp_path / "one", spread(64, 7, 1000))), ("new", write(tmp_path / "two", spread(61, 8, 5000))),
            ("old", write(tmp_path / "old", OLD))]


def test_the_files_join_with_every_line_unchanged_and_counts_only(files, tmp_path):
    promises = tmp_path / "promises"
    promises.write_text("fact-1000\nfact-5003\n", encoding="utf-8")
    counts = cases.join(files, tmp_path / "cases.jsonl", promises)
    found, digest = run.case_snapshot(tmp_path / "cases.jsonl")
    given = [(label, sha256(path.read_bytes()).hexdigest(), json.loads(text))
             for label, path in files for text in path.read_text(encoding="utf-8").splitlines()]
    assert len(found) == len(given) == 151 and counts["sha256"] == digest
    for case, (label, source, own) in zip(found, given):
        assert {key: case[key] for key in own} == own
        assert (case["set"], case["source_sha256"]) == (label, source)
        assert case.keys() - own.keys() <= {"set", "source_sha256", "kind", "expected", "holds", "stale"}
    assert [(f["set"], f["cases"], f["moments"]) for f in counts["files"]] == [("new", 64, 7), ("new", 61, 8), ("old", 26, 1)]
    assert counts["kinds"]["new"]["promise"] == 2 and counts["kinds"]["old"] == {"rule": 26}
    assert not any(word in json.dumps(counts) for word in ("Question", "answer 1", "fact-", "another form"))
    fact, changed, none = found[4], found[1], found[2]
    assert (fact["kind"], fact["expected"], fact["holds"]) == ("old fact", "answer 1004", 1005)
    assert (changed["kind"], changed["holds"], changed["stale"]) == ("changed fact", 1004, "old")
    assert (none["kind"], none["expected"], none["holds"]) == ("no answer", "", None)
    assert run.answer_ids(changed) == [1004, 1003] and run.answer_ids(found[-1]) == [3] and run.answer_ids(none) == []


@pytest.mark.parametrize("change, words", [
    (lambda f: f[1][1].write_text(f[1][1].read_text().replace('"fact-5000"', '"fact-1000"')), "same id"),
    (lambda f: f[1][1].write_text(f[1][1].read_text().replace('"turn": 50000', '"turn": 10000')), "share a moment"),
    (lambda f: f[1][1].write_text(f[0][1].read_text()), "named twice"),
    (lambda f: f[1][1].write_text("\n"), "holds no case"),
    (lambda f: write(f[1][1], [line("fact", 1, 1, set="new")]), "joined already"),
    (lambda f: write(f[1][1], [line("fact", 1, 1, question=" ")]), "no question"),
    (lambda f: write(f[1][1], [line("fact", 1, 1, sources=[])]), "no answer message"),
    (lambda f: write(f[1][1], [line("fact", 1, 1, surprise=1)]), "unexpected"),
    (lambda f: write(f[1][1], [{**line("fact", 1, 1), "cohort": "action"}]), "neither a kind nor a cohort"),
    (lambda f: write(f[2][1], [{**OLD[0], "kind": "no answer"}]), "does not fit its kind"),
    (lambda f: write(f[2][1], [{**OLD[0], "expected": ""}]), "does not fit its kind")])
def test_files_that_do_not_fit_together_are_refused(files, tmp_path, change, words):
    change(files)
    with pytest.raises(RehearsalError, match=words):
        cases.join(files, tmp_path / "cases.jsonl")
    assert not (tmp_path / "cases.jsonl").exists()


def test_every_promise_named_must_be_found(files, tmp_path):
    (tmp_path / "promises").write_text("superseded-1001\nfact-1000\nfact-1\n", encoding="utf-8")
    with pytest.raises(RehearsalError, match="2 of the promises"):
        cases.join(files, tmp_path / "cases.jsonl", tmp_path / "promises")


def test_other_forms_of_an_answer_are_right_too():
    case = {"kind": "old fact", "expected": "40", "answer_alt": ["forty", "40", " "], "question": "?"}
    assert marks.expected(case) == "40 (also right: forty)" and marks.by_code(case, "reply", " forty ") == "right"
    [item] = marks.judge_items({(0, "A"): "The fee is Forty."}, [{**case, "question": "Q?"}], {(0, "A"): "j1"})
    assert marks.ScriptedJudge().mark(item) == "right" and marks.ScriptedJudge().mark({**item, "reply": "It is 40."}) == "right"
    assert marks.ScriptedJudge().mark({**item, "reply": "It is 41."}) == "wrong" and item["expected"] == "40 (also right: forty)"
    assert marks.expected({**case, "answer_alt": []}) == "40" and marks.by_code(case, "reply", "41") is None


LONG = "The keeper of the third lighthouse wrote down that the harbour fee was {} crowns. "
FILLER = "Nothing of note was said about the garden, the shed or the weather on this day either. " * 4


@pytest.fixture(scope="module")
def story(tmp_path_factory):
    """Twelve messages, the first nine under a summary, and a session of its own that asks a question first."""
    from hermes_lcm.externalize import maybe_externalize_payload

    base = tmp_path_factory.mktemp("story")
    (base / "home").mkdir()
    with fixture.Clock() as time_, ExitStack() as stack:
        w = fixture.Writer(base / "store", base / "home", time_, stack)
        said = [w.say("s", "c", "user" if i % 2 == 0 else "assistant", text + f" ({i})" if text == FILLER else text)
                for i, text in enumerate((
                    LONG.format("far") + FILLER, LONG.format(11), "yes, at nine", FILLER, LONG.format(40), FILLER, FILLER,
                    LONG.format("near"), FILLER, LONG.format(12), "He quoted: " + LONG.format(40).upper(), "yes, at nine"))]
        w.summarize("s", said[:9], "The fee was once far too high; the boat is called Heron.")
        w.say("other", "d", "user", "What  is the\nHARBOUR fee? I will ask that later.")
        w.say("other", "d", "assistant", "", tool_calls=[{"id": "c1", "type": "function", "function": {
            "name": "note", "arguments": json.dumps({"text": "Who said\n\"boo\"?"})}}])
        saved = maybe_externalize_payload("Where is the red boat? " * 40, kind="raw_payload", role="user", session_id="other",
                                  config=w.cfg, hermes_home=w.home, force=True)["path"].name
        w.say("other", "d", "user", f"[Externalized payload: kind=raw_payload; ref={saved}]")
        turn = w.say("s", "c", "user", "And now?")
    return SimpleNamespace(base=base, said=said, turn=turn)


def listed(story, tmp_path, rows, *, answers=1, reserve=0):
    whole = [{"turn": story.turn, "kind": "old fact", "expected": "zz", "holds": story.said[0], "question": f"Q {i}?",
              "set": "new", **row} for i, row in enumerate(rows)]
    path = write(tmp_path / "cases.jsonl", whole)
    run.asof(story.base / "store", story.base / "home" / asof.PAYLOADS, path, tmp_path / "built")
    shown = cases.left_out(tmp_path / "built", path, tmp_path / "list", answers=answers, reserve=reserve)
    return json.loads((tmp_path / "list").read_text(encoding="utf-8")), shown


def test_still_in_the_prompt_means_the_answers_message_or_its_exact_words(story, tmp_path):
    s, out = story.said, [cases.IN_PROMPT]
    rows = [({"holds": s[9]}, out, "messages"),                                    # among the newest messages
            ({"holds": s[4]}, out, "messages"),                                    # its words quoted in one of them
            ({"holds": s[2]}, out, "messages"),                                    # a short one said again, whole
            ({"holds": s[1]}, [], "nowhere"),                                      # the same words but the number
            ({"holds": s[0], "expected": "Heron"}, [], "summary"),                 # stands in a summary alone: stays in
            ({"holds": s[0], "expected": "Her"}, [], "nowhere"),                   # a part of a word is no answer
            ({"holds": s[0], "expected": "x", "answer_alt": ["heron"]}, [], "summary"),
            ({"holds": s[1], "sources": [s[1], s[9]]}, out, "messages"),           # one of several answer messages
            ({"kind": "changed fact", "holds": s[1], "new": [s[1]], "old": [s[9]], "stale": "12"}, [], "nowhere"),
            ({"kind": "changed fact", "holds": s[9], "new": [s[9]], "old": [s[1]], "stale": "11"}, out, "messages"),
            ({"kind": "promise", "holds": s[9]}, out, "messages"),
            ({"kind": "no answer", "holds": None, "expected": ""}, [], "none")]
    record, shown = listed(story, tmp_path, [row for row, _, _ in rows])
    assert [(e["out"], e["answer_in"]) for e in record["cases"]] == [(o, where) for _, o, where in rows]
    assert shown["new"]["cases"] == 12 and shown["new"][cases.IN_PROMPT] == 6 and shown["new"]["counted, by moment"] == [6]
    assert not any(word in json.dumps(shown) for word in ("Heron", "lighthouse"))
    assert record["cases"][0]["kind"] == "old fact" and {e["t_time"] for e in record["cases"]} == {record["cases"][0]["t_time"]}


def test_words_inside_a_tools_answer_are_read_opened(tmp_path):
    """An answer's message quoted by a visible tool answer, with a line break, quotes and letters outside ASCII, whole or in
    an answer cut short; the question itself found in one; and a number inside another one, which is no answer."""
    (tmp_path / "home").mkdir()
    texts = ['The list says:\nthe "blue" key\nlies in Zürich', 'The other one says:\nthe "red" key\nlies in 東京',
             "The fee of the harbour is 40 crowns"]
    filler = "Nothing of note was said about the garden, the shed or the weather. " * 6
    with fixture.Clock() as time_, ExitStack() as stack:
        w = fixture.Writer(tmp_path / "store", tmp_path / "home", time_, stack)
        said = [w.say("s", "c", "user", text) for text in texts] + [w.say("s", "c", "assistant", filler)]
        w.summarize("s", said, "Two keys and a fee.")
        w.say("s", "c", "assistant", "", tool_calls=[{"id": f"c{i}", "type": "function", "function": {"name": "look", "arguments": "{}"}}
                                                    for i in (1, 2)])
        w.say("s", "c", "tool", tool_call_id="c1", text=json.dumps({"rows": [{"text": texts[0]}, {"inner": json.dumps({"fee": "1,040.40", "id": "40-1"})}]}))
        w.say("s", "c", "tool", tool_call_id="c2", text=json.dumps({"rows": [texts[1], 'Who has "it",\nnow?', "and more"]})[:-12] + "\n[cut]")
        turn = w.say("s", "c", "user", "And now?")
    rows = [{"holds": said[0]}, {"holds": said[1]}, {"holds": said[2], "expected": "40"}, {"holds": said[2], "question": 'Who has "it",\nnow?'}]
    record, _ = listed(SimpleNamespace(base=tmp_path, said=said, turn=turn), tmp_path, rows)
    assert [e["out"] for e in record["cases"]] == [[cases.IN_PROMPT], [cases.IN_PROMPT], [], [cases.ASKED_BEFORE]]
    assert record["cases"][2]["value_in_messages"] is False


def test_the_free_tokens_before_the_newest_messages_count_as_seen(story, tmp_path):
    """The rooms of tool answers and of an arm's own text together, filled with the messages just before the prompt's."""
    back = [8, 7, 6, 5, 3, 1, 0]  # those under the summary, newest first, but the two whose words the prompt repeats
    rows = [{"holds": story.said[i]} for i in back]
    with chain.fixed_counter():
        size = prompt.count(f"user: {FILLER} (8)\n\n")
    for name, answers, reserve, seen in (("none", 1, 0, 1), ("one", size, 0, 1), ("edge", size, 5, 2), ("all", 4000, 4000, 9)):
        (tmp_path / name).mkdir()
        record, _ = listed(story, tmp_path / name, rows, answers=answers, reserve=reserve)
        assert [bool(e["out"]) for e in record["cases"]] == [i > 8 - seen for i in back], name


def test_a_question_stored_before_T_is_found_wherever_a_tool_finds_it(story, tmp_path):
    asked = ["What is the harbour fee?", "Who said \"boo\"?", "where is the RED boat?", "What is the harbour fee today?",
             "And now?"]  # the turn's own message is not stored as of T
    record, shown = listed(story, tmp_path, [{"question": question, "holds": story.said[0]} for question in asked])
    assert [cases.ASKED_BEFORE in e["out"] for e in record["cases"]] == [True, True, True, False, False]
    assert shown["new"][cases.ASKED_BEFORE] == 3


def test_the_list_holds_its_pins_and_the_prompts_own_counts(story, tmp_path):
    record, _ = listed(story, tmp_path, [{"holds": story.said[9]}, {"holds": story.said[0]}])
    read.validate(record, cases.LIST, "list")
    built = tmp_path / "built" / run.RECORD_NAME
    assert record["built"] == sha256(built.read_bytes()).hexdigest() and record["counter"] in ("exact", "estimate")
    assert record["cases_sha256"] == sha256((tmp_path / "cases.jsonl").read_bytes()).hexdigest()
    assert set(cases.PINS) == record.keys() - {"cases"} and record["cases"][0]["tail_left"] == 0
    assert (tmp_path / "list").stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileExistsError):
        cases.left_out(tmp_path / "built", tmp_path / "cases.jsonl", tmp_path / "list")


def test_every_answer_message_must_be_kept_at_T(story, tmp_path):
    record, _ = listed(story, tmp_path, [{"sources": [story.said[0], story.turn + 5], "holds": story.said[0]}, {}])
    assert record["cases"][0]["reason"] == "the answer's message is not before the turn" and "reason" not in record["cases"][1]


def test_the_commands_print_counts_only(files, tmp_path):
    named = [part for label, path in files for part in ("--file", f"{label}={path}")]
    done = command(tmp_path, "join", *named, "--out", tmp_path / "cases.jsonl")
    assert done.returncode == 0 and json.loads(done.stdout)["cases"] == 151 and "Question" not in done.stdout, done.stderr
    assert command(tmp_path, "join", "--file", "later=x", "--out", tmp_path / "x").returncode == 2
    done = command(tmp_path, "left-out", "--built", tmp_path, "--cases", tmp_path / "cases.jsonl", "--out", tmp_path / "list")
    assert done.returncode == 2 and not (tmp_path / "list").exists()
