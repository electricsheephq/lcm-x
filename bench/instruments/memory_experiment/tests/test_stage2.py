"""Offline proof of stage 2 (D4 to D8 and the reading of RULE.md): scripted reader and judge, generated stores."""

import json
import os
import re
import sqlite3
import stat
import subprocess
import sys
import time
from contextlib import ExitStack, closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from bench.instruments.exact_rerun_rehearsal import read
from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError
from bench.instruments.memory_experiment import asof, chain, check, clock, fixture, marks, prompt, reader, reading, run

REPO = Path(__file__).resolve().parents[4]
SHAPES = {"handover": fixture.conversation, "continued": fixture.continued}
PROOFS = [("handover", "early"), ("handover", "batch"), ("continued", "turn")]
QUESTIONS = {"early": "Which ferry leaves first?", "batch": "When does the last ferry to Lindholm leave?",
             "turn": "Which row holds the beans?"}
YEAR = 365 * 86400.0
EXPECTED = {"0": {"summaries"}, "A": set(), "N": {"summaries"}, "G": {"note", "tools"}, "X": {"extra"}, "A2": set()}


def rollback_copy(source, target):
    with closing(sqlite3.connect(Path(source).resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as conn, \
            closing(sqlite3.connect(target)) as copy:
        conn.backup(copy)
        assert copy.execute("PRAGMA journal_mode=DELETE").fetchone() == ("delete",)
    return target


@pytest.fixture(scope="module")
def stores(tmp_path_factory):
    """Each shape run to the end once; each turn stopped (the replay) and rebuilt as of T, on first use."""
    base, cache = tmp_path_factory.mktemp("stage2"), {}

    def get(shape, stop):
        if shape not in cache:
            folder = base / shape / "full"
            (folder / "home").mkdir(parents=True)
            cache[shape] = SimpleNamespace(b=folder / "store.sqlite3", b_payloads=folder / "home" / asof.PAYLOADS,
                                           info=SHAPES[shape](folder / "store.sqlite3", folder / "home"))
        if (shape, stop) not in cache:
            full, folder = cache[shape], base / shape / stop
            (folder / "home").mkdir(parents=True)
            stopped = SHAPES[shape](folder / "stopped.sqlite3", folder / "home", stop=stop)
            turn = full.info["turns"][stop]
            assert stopped["turn"] == turn
            asof.build(full.b, full.b_payloads, turn, folder / "rebuilt")
            rebuilt = prompt.Moment.from_folder(folder / "rebuilt")
            cache[shape, stop] = SimpleNamespace(
                **vars(full), shape=shape, stop=stop, turn=turn, rebuilt=folder / "rebuilt", moment=rebuilt,
                stopped=prompt.Moment(rollback_copy(folder / "stopped.sqlite3", folder / "a.sqlite3"), folder / "home",
                                      rebuilt.session, rebuilt.t_time),
                case={"question": QUESTIONS[stop], "extra": {"text": "Snapshot of the timetable.",
                                                              "written_at": rebuilt.t_time - 1}})
        return cache[shape, stop]

    return get


@pytest.fixture(params=PROOFS, ids=["-".join(p) for p in PROOFS])
def proof(request, stores):
    return stores(*request.param)


@pytest.fixture
def main(stores):
    return stores("handover", "batch")


def prompts(moment, case, **budget):
    """Every arm's prompt on one moment, at T."""
    with clock.at(moment.t_time), moment:
        found = prompt.evidence(moment, case["question"], **budget)
        return found, {arm: prompt.render(moment, found, arm, case, reader.Gate(arm, moment).definitions)
                       for arm in prompt.ARMS}


def test_prompt_of_every_arm_matches_the_stopped_replay(proof):
    """The proof stage 1 left: every arm's rendered prompt is the same for the conversation stopped at T and for
    the one run to the end and rebuilt as of T."""
    found_a, stopped = prompts(proof.stopped, proof.case)
    found_c, rebuilt = prompts(proof.moment, proof.case)
    assert (found_a.nodes, found_a.tail, found_a.left) == (found_c.nodes, found_c.tail, found_c.left)
    assert found_c.nodes and found_c.tail
    repaired = proof.info["nodes"]["fragment"] if proof.stop == "batch" else None
    with proof.moment:
        opened = proof.moment.opened(found_c.nodes)
    for arm in prompt.ARMS:
        left, right = dict(stopped[arm].sections), dict(rebuilt[arm].sections)
        assert stopped[arm].tools == rebuilt[arm].tools, arm
        if repaired in (opened if prompt.ARMS[arm].opened else found_c.nodes):
            # The named limit: a summary repaired after T keeps its sources and dates; its wording is today's.
            with proof.stopped, proof.moment:
                dated = prompt.ARMS[arm].dated
                old, new = proof.stopped.part(repaired, dated), proof.moment.part(repaired, dated)
            assert old != new and old.splitlines()[:2 if dated else 1] == new.splitlines()[:2 if dated else 1]
            left["summaries"] = left["summaries"].replace(old, "<repaired>")
            right["summaries"] = right["summaries"].replace(new, "<repaired>")
        assert left == right, arm


def differing(shown):
    return {arm: {key for key in p.sections if p.sections[key] != shown["A"].sections[key]}
            | ({"tools"} if p.tools != shown["A"].tools else set()) for arm, p in shown.items()}


def test_arms_differ_from_A_only_by_their_name(main):
    found, shown = prompts(main.moment, main.case)
    assert {arm: prompt.changed(a) for arm, a in prompt.ARMS.items()} == {
        "0": {"dated"}, "A": set(), "N": {"opened"}, "G": {"search"}, "X": {"extra"}, "A2": set()}
    assert differing(shown) == EXPECTED
    covers = re.compile(r"^Covers: [^\n]*\n", re.MULTILINE)
    assert shown["0"].sections["summaries"] == covers.sub("", shown["A"].sections["summaries"])
    assert "Covers: " in shown["A"].sections["summaries"]
    with main.moment:
        opened = main.moment.opened(found.nodes)
        assert len(opened) > len(found.nodes)
        assert shown["N"].sections["summaries"] == prompt.SEPARATOR.join(main.moment.part(n, True) for n in opened)
    assert "lcm_" not in shown["G"].system and [t["name"] for t in shown["G"].tools] == ["search"]
    assert shown["X"].sections["extra"] == prompt.EXTRA_HEAD + main.case["extra"]["text"]


def test_an_arm_that_changes_more_than_its_name_is_seen(main, monkeypatch):
    product = prompt.note_for
    monkeypatch.setattr(prompt, "note_for", lambda arm: product(arm) + ("" if arm.dated else " Dated."))
    assert differing(prompts(main.moment, main.case)[1]) != EXPECTED


def test_arm_A_is_the_assemblers_own_text(main, monkeypatch):
    with clock.at(main.moment.t_time), main.moment:
        found = prompt.evidence(main.moment, main.case["question"])
        budget = prompt.WINDOW - prompt.RESERVE - prompt.count(prompt.SYSTEM) - \
            prompt.count(prompt.QUESTION_HEAD + main.case["question"])
        _, content = main.moment.assembled(budget)
        shown = prompt.render(main.moment, found, "A", main.case, [])
        assert shown.sections["summaries"] == content
    part = prompt.Moment.part
    monkeypatch.setattr(prompt.Moment, "part", lambda self, n, dated: part(self, n, dated) + " ")
    with pytest.raises(prompt.Refused, match=prompt.MISMATCH), main.moment:
        prompt.evidence(main.moment, main.case["question"])


@pytest.mark.parametrize("taken_out", [False, True])
def test_dates_of_A_survive_a_slow_lookup(main, monkeypatch, taken_out):
    """The product allows a date lookup 100 ms; here every reading of its clock moves it by a second."""
    from hermes_lcm import engine as engine_module

    ticks = iter(range(10 ** 6))
    monkeypatch.setattr(engine_module, "time", SimpleNamespace(**{**vars(engine_module.time),
                                                                  "monotonic": lambda: float(next(ticks))}))
    if taken_out:
        monkeypatch.setattr(prompt, "undeadlined", lambda derive: derive)
    moment = prompt.Moment(main.moment.db, main.moment.home, main.moment.session, main.moment.t_time)
    if taken_out:
        with pytest.raises(prompt.Refused, match=prompt.UNDATED), moment:
            prompt.evidence(moment, main.case["question"])
    else:
        with moment:
            found = prompt.evidence(moment, main.case["question"])
            assert all("\nCovers: " in moment.part(n, True) for n in found.nodes)


def dated_store(directory):
    """A summary written with its dates in its stored text, as the product writes it with the coverage line on."""
    db, home = directory / "store.sqlite3", directory / "home"
    home.mkdir(parents=True)
    with fixture.Clock() as clock_, ExitStack() as stack:
        w = fixture.Writer(db, home, clock_, stack)
        rows = [w.say("s", "c", "user" if i % 2 == 0 else "assistant", f"Note {i} on the ferry.") for i in range(4)]
        node = w.summarize("s", rows, "Covers: 2027-01-15 08:00Z to 2027-01-15 08:00Z (#1 to #4).\nFerry notes.")
        turn = w.say("s", "c", "user", "Which ferry?")
    asof.build(db, home / asof.PAYLOADS, turn, directory / "m")
    return prompt.Moment.from_folder(directory / "m"), node


@pytest.mark.parametrize("taken_out", [False, True])
def test_arm_0_takes_stored_dates_out(tmp_path, monkeypatch, taken_out):
    from hermes_lcm import summary_stamps

    moment, node = dated_store(tmp_path)
    if taken_out:
        monkeypatch.setattr(summary_stamps, "strip_leading_coverage_lines", lambda text: text)
    with moment:
        assert ("Covers: " in moment.part(node, False)) is taken_out
        assert moment.part(node, True).count("Covers: ") == 1


def test_no_arm_pushes_a_summary_out_and_extra_text_comes_from_the_reserve(main):
    full, _ = prompts(main.moment, main.case)
    budget = prompt.count(prompt.SYSTEM) + prompt.count(prompt.QUESTION_HEAD + main.case["question"]) + \
        full.summary_tokens + 40
    with main.moment:
        notes = max(prompt.count(prompt.note_for(arm)) for arm in prompt.ARMS.values())
        opened = prompt.count(prompt.SEPARATOR.join(main.moment.part(n, True) for n in main.moment.opened(full.nodes)))
    reserve = notes + prompt.count(prompt.EXTRA_HEAD + main.case["extra"]["text"]) + opened - full.summary_tokens
    found, shown = prompts(main.moment, main.case, window=budget + reserve, reserve=reserve)
    assert found.nodes == full.nodes and found.left["tail"] > 0 and found.tail
    for arm, p in shown.items():
        assert sum(prompt.count(text) for text in p.sections.values()) <= budget + reserve, arm
    with main.moment:
        own = prompt.count(prompt.note_for(prompt.ARMS["N"])) + opened - full.summary_tokens
    for small in (own, own - 1):  # N's opened summaries need their room in the reserve; no other arm does
        with clock.at(main.moment.t_time), main.moment:
            tight = prompt.evidence(main.moment, main.case["question"], window=budget + small, reserve=small)
            assert (tight.nodes, tight.tail) == (found.nodes, found.tail)
            if small < own:
                with pytest.raises(prompt.Refused, match=prompt.OVER):
                    prompt.render(main.moment, tight, "N", main.case, [])
            else:
                prompt.render(main.moment, tight, "N", main.case, [])
            for arm in ("0", "A", "G", "A2"):
                prompt.render(main.moment, tight, arm, main.case, [])


def test_tail_is_the_newest_uncovered_messages_of_the_handed_over_sessions(main):
    full, _ = prompts(main.moment, main.case)
    window = prompt.count(prompt.SYSTEM) + prompt.count(prompt.QUESTION_HEAD + main.case["question"]) + \
        full.summary_tokens + 30 + 2000
    found, _ = prompts(main.moment, main.case, window=window, reserve=2000)
    with main.moment:
        assert main.moment.chain() == ["s2", "s1"]
        rows = main.moment.tail_rows()
    covered = {row[0] for row in check_rows(main.moment.db, "SELECT j.value FROM summary_nodes n, "
                                            "json_each(n.source_ids) j WHERE n.source_type = 'messages'")}
    sessions = dict(check_rows(main.moment.db, "SELECT store_id, session_id FROM messages"))
    assert not covered & set(found.tail) and {sessions[i] for i, _ in rows} == {"s1", "s2"}
    assert found.tail == [i for i, _ in rows][-len(found.tail):] and 0 < len(found.tail) < len(rows)
    assert found.left["tail"] == len(rows) - len(found.tail)
    assert not found.tail_text.startswith("tool result (")


def check_rows(db, sql):
    with closing(sqlite3.connect(Path(db).resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as conn:
        return conn.execute(sql).fetchall()


@pytest.fixture(scope="module")
def spread(tmp_path_factory):
    """A store whose two matching messages lie 300 days apart: at T the newer one ranks first in a hybrid search,
    a year later the older one."""
    base = tmp_path_factory.mktemp("spread")
    db, home = base / "store.sqlite3", base / "home"
    home.mkdir()
    with fixture.Clock() as clock_, ExitStack() as stack:
        w = fixture.Writer(db, home, clock_, stack)
        for i in range(10):  # rows without the word, so that its ranks differ by more than the age can make up
            w.say("s", "c", "user", f"Filler {i} about gardens and weather.")
        w.say("s", "c", "user", "harbour old note about the harbour crane")
        clock_.tick(300 * 86400)
        w.say("s", "c", "assistant", "Other words about gardens and boats. " * 40 + "Also the harbour.")
        clock_.tick(86400)
        turn = w.say("s", "c", "user", "What about the harbour?")
    asof.build(db, home / asof.PAYLOADS, turn, base / "m")
    return prompt.Moment.from_folder(base / "m")


TOOL_CALLS = (("lcm_grep", {"query": "harbour", "sort": "hybrid"}), ("lcm_grep", {"query": "harbour", "limit": 1}),
              ("lcm_recall", {"query": "harbour crane"}), ("lcm_describe", {"session_id": "s"}),
              ("lcm_load_session", {"session_id": "s"}))


def answers(moment, world):
    """The tools' answers and three clock probes, read inside the gate's clock while the world is ``world``."""
    from hermes_lcm import rollup_periods
    from hermes_lcm.mcp_reader import StoreReader
    from hermes_lcm.readonly_store import open_readonly_connection

    store = StoreReader(moment.db, moment.home, config=moment.config(), environ={})
    with world:
        found = [reader.Gate("A", moment, store).call(name, dict(arguments))[0] for name, arguments in TOOL_CALLS]
        with clock.at(moment.t_time), closing(open_readonly_connection(moment.db)) as conn:
            found.append((time.time(), rollup_periods._utc_now(None).timestamp(),
                          int(conn.execute("SELECT strftime('%s', 'now')").fetchone()[0])))
    return found


@pytest.mark.parametrize("taken_out", [None, *clock.ALL])
def test_tools_answer_the_same_when_the_machine_and_the_database_clock_move_a_year(spread, monkeypatch, taken_out):
    still = answers(spread, ExitStack())
    assert still[-1] == (spread.t_time, spread.t_time, int(spread.t_time))
    if taken_out:
        monkeypatch.setattr(clock, "PARTS", tuple(part for part in clock.ALL if part != taken_out))
    moved = [answers(spread, clock.shifted(shift)) for shift in (YEAR, -YEAR)]
    if taken_out is None:
        assert moved == [still, still]
    elif taken_out == "wall":  # the hybrid order flips and lcm_recall's answer moves
        assert all(m[0] != still[0] and m[2] != still[2] and m[-1][0] != still[-1][0] for m in moved)
    else:
        # No answer of the five tools depends on these two clocks here (the hybrid SQL order is sorted again in
        # Python, which reads the wall clock); they are set, and shown by their probe only.
        assert all(m[:-1] == still[:-1] and m[-1] != still[-1] for m in moved)


def test_a_product_module_first_loaded_at_T_stops_the_call(spread):
    import pkgutil

    import hermes_lcm

    unloaded = [f"hermes_lcm.{m.name}" for m in pkgutil.iter_modules(hermes_lcm.__path__)
                if m.name in ("presets", "sanitize", "bypass", "guidance") and f"hermes_lcm.{m.name}" not in sys.modules]
    if not unloaded:
        pytest.skip("every candidate module is loaded already")
    with pytest.raises(RuntimeError, match="first loaded while the clocks read T"), clock.at(spread.t_time):
        __import__(unloaded[0])


class Calls(reader.Route):
    name = "test"

    def __init__(self, steps):
        self.steps = steps

    def step(self, prompt_, tools, exchange):
        item = self.steps[min(len(exchange), len(self.steps) - 1)]
        if item == "raise":
            raise RuntimeError("route down")
        if isinstance(item, str):
            return reader.Step(reply=item, usage={"input_tokens": 3, "cached_tokens": 2, "output_tokens": 1})
        return reader.Step(name=item[0], arguments=item[1], usage={"input_tokens": 5, "retries": 1})


def test_reader_loop_refuses_counts_and_stops(main):
    shown = SimpleNamespace(system="s", user="u")
    with main.moment:
        gate = reader.Gate("G", main.moment, None, ["#1 the ferry", "#2 the pier"])
        outcome, reply, exchange, counts = reader.ask(
            Calls([("lcm_grep", {"query": "ferry"}), ("search", {"query": "FERRY"}), "seven"]), shown, gate)
        assert (outcome, reply, counts["refused"], counts["tool_calls"], counts["requests"]) == ("reply", "seven", 1, 2, 3)
        assert exchange[0]["refused"] and "not available" in exchange[0]["result"]
        assert json.loads(exchange[1]["result"])["hits"] == ["#1 the ferry"]
        assert (counts["input_tokens"], counts["cached_tokens"], counts["retries"]) == (13, 2, 2)
        assert counts["request_bytes"] > 0 and counts["tool_bytes"] == len(exchange[1]["result"].encode())
        assert [("tool" in entry, entry.get("refused")) for entry in gate.log] == [
            (False, None), (True, True), (False, None), (True, False), (False, None)]
        assert sum(entry.get("request_bytes", 0) for entry in gate.log) == counts["request_bytes"]
        gate = reader.Gate("A", main.moment, None, [])
        outcome, reply, exchange, counts = reader.ask(Calls([("search", {"query": "x"})]), shown, gate)
        assert (outcome, reply, counts["tool_calls"], counts["refused"]) == ("call limit", None, reader.LIMIT, 20)
        assert reader.ask(Calls(["raise"]), shown, reader.Gate("A", main.moment))[0] == "route error"


def test_search_is_bounded():
    lines = [f"#{i} The Ferry leaves {'x' * 900}" for i in range(30)] + ["#99 nothing"]
    found = json.loads(reader.search(lines, {"query": "ferry"}))
    assert found["total"] == 30 and found["cut"] and len(found["hits"]) == reader.ANSWER // reader.LINE
    assert all(len(hit) <= reader.LINE and "Ferry" in hit for hit in found["hits"])
    assert len(json.loads(reader.search(lines, {"query": "ferry", "limit": 3}))["hits"]) == 3
    assert "error" in json.loads(reader.search(lines, {"query": " "}))


@pytest.mark.parametrize("reply, mark", [
    ("7 o'clock", "right"), ("  7 O'CLOCK. ", "right"), ('"7 o\'clock"', "right"),
    ("7 o'clock, not 8 o'clock", None), ("not 7 o'clock", None), ("The answer is 7 o'clock", None),
    ("8 o'clock", None), ("Which ferry leaves first? 7 o'clock", None), ("", None),
])
def test_code_marks_only_the_bare_expected_answer(reply, mark):
    case = {"kind": "old fact", "expected": "7 o'clock", "stale": "8 o'clock"}
    assert marks.by_code(case, "reply", reply) == mark
    assert marks.by_code({**case, "kind": "action"}, "reply", "7 o'clock") is None
    assert marks.by_code(case, "call limit", None) == "run failed"


def test_person_sheet():
    cases = [{"question": f"q{i}", "expected": "e", "kind": "action" if i == 3 else "rule"} for i in range(13)]
    replies = {(i, arm): f"r{i}{arm}" for i in range(13) for arm in ("A", "0")}
    marked = {key: {"mark": "right", "by": "code"} for key in replies}  # code's marks are drawn too
    rows, key = marks.sheet(replies, cases, marked)
    assert len(rows) == 3 and marks.sheet(replies, cases, marked) == (rows, key)
    assert all(set(row) == set(marks.SHEET) and row["person"] is None for row in rows)
    assert all(row["reply"] == replies[key[row["id"]]["case"], key[row["id"]]["arm"]] for row in rows)


def test_moment_range_resamples_whole_moments():
    assert reading.moment_range({1: [(False, True), (False, True)], 2: [(False, False)] * 2}) == (0.0, 1.0)
    assert reading.moment_range({1: [(True, False)], 2: [(True, False)] * 5}) == (-1.0, -1.0)
    assert reading.moment_range({}) is None


CASES = [
    {"turn": "early", "question": "Which ferry leaves first?", "expected": "7 o'clock", "stale": "8 o'clock",
     "holds": 2, "kind": "old fact", "extra": {"text": "Timetable snapshot: the first ferry at 7.", "written_at": -1}},
    {"turn": "batch", "question": "When does the last ferry to Lindholm leave?", "expected": "18 o'clock",
     "stale": "17 o'clock", "holds": 16, "kind": "changed fact"},
    {"turn": "batch", "question": "Close the pier?", "expected": "leave the pier open", "holds": 20, "kind": "action"},
    {"turn": "batch", "expected": "x", "holds": 20, "kind": "rule"},
    {"turn": "early", "question": "Which boat?", "expected": "the early boat", "holds": 2, "kind": "rule",
     "extra": {"text": "Written later.", "written_at": 1}},
]
RULES = [
    {"question": "Which ferry leaves first?", "if": "Tool: search", "steps": [
        {"call": "search", "arguments": {"query": "ferry note 0"}}, {"reply": "7 o'clock"}]},
    {"question": "Which ferry leaves first?", "if": "Covers:", "steps": [
        {"call": "lcm_grep", "arguments": {"query": "ferry"}}, {"reply": "7 o'clock"}]},
    {"question": "Which ferry leaves first?", "steps": [{"reply": "8 o'clock"}]},
    {"question": "When does the last ferry to Lindholm leave?", "steps": [{"reply": "At 18 o'clock, not 17 o'clock."}]},
    {"question": "Close the pier?", "steps": [{"reply": "Leaving the pier open."}]},
    {"question": "Which boat?", "steps": [{"call": "lcm_describe", "arguments": {"session_id": "s1"}}]},
]


@pytest.fixture(scope="module")
def ran(stores, tmp_path_factory):
    """The whole chain once on the fixture: stage 1's build, then stage 2 with the scripted reader and judge."""
    full = stores("handover", "batch")
    base = tmp_path_factory.mktemp("chain")
    times = full.info["times"]
    cases = []
    for case in CASES:
        case = {**case, "turn": full.info["turns"][case["turn"]]}
        if "extra" in case:
            case["extra"] = {**case["extra"], "written_at": times["early"] + case["extra"]["written_at"]}
        cases.append(case)
    path = base / "cases.jsonl"
    path.write_text("".join(json.dumps(case) + "\n" for case in cases), encoding="utf-8")
    run.asof(full.b, full.b_payloads, path, base / "built")
    before = {turn: check.fingerprint(run.folder(base / "built", turn)) for turn in (cases[0]["turn"], cases[1]["turn"])}
    record = chain.chain(base / "built", path, base / "run", reader.ScriptedReader(RULES), marks.ScriptedJudge())
    return SimpleNamespace(base=base, cases=cases, path=path, record=record, before=before, out=base / "run")


def test_chain_marks_counts_and_writes_nothing_into_the_moments(ran):
    rows = ran.record["cases"]
    got = {(row["case"], arm): (value.get("mark"), value.get("by"), value.get("reason"))
           for row in rows for arm, value in row["arms"].items()}
    assert {arm: got[0, arm] for arm in prompt.ARMS} == {
        "0": ("stale", "judge", None), "A": ("right", "code", None), "N": ("right", "code", None),
        "G": ("right", "code", None), "X": ("right", "code", None), "A2": ("right", "code", None)}
    assert {got[1, arm] for arm in prompt.ARMS if arm != "X"} == {("wrong", "judge", None)}
    assert {got[2, arm] for arm in prompt.ARMS if arm != "X"} == {("unclear", "judge", None)}
    assert got[1, "X"] == (None, None, prompt.NO_EXTRA) and rows[3]["reason"] == prompt.NO_QUESTION
    assert got[4, "X"] == (None, None, prompt.NO_EXTRA)
    limit = rows[4]["arms"]["A"]
    assert (limit["outcome"], limit["mark"], limit["tool_calls"], limit["requests"]) == ("call limit", "run failed",
                                                                                         reader.LIMIT, reader.LIMIT + 1)
    assert rows[0]["arms"]["G"]["tool_calls"] == 1 and rows[0]["arms"]["G"]["refused"] == 0
    for turn, hashes in ran.before.items():
        assert check.fingerprint(run.folder(ran.base / "built", turn)) == hashes
    assert ran.record["drawn_for_person"] == 3


def test_private_files_and_the_public_allowlist(ran):
    private = ran.out / chain.PRIVATE
    assert stat.S_IMODE(private.stat().st_mode) == 0o700
    assert {path.name for path in private.iterdir()} >= {"prompts.jsonl", "exchanges.jsonl", "judge-input.jsonl",
                                                         "judge-key.json", "person-sheet.jsonl", "person-key.json"}
    assert all(stat.S_IMODE(path.stat().st_mode) == 0o600 for path in private.iterdir())
    text = (ran.out / chain.PUBLIC).read_text(encoding="utf-8")
    words = [*fixture.MARKERS.values(), "ferry", "Lindholm", "pier", "o'clock", "Covers", "boat"]
    assert not any(word.lower() in text.lower() for word in words)
    record = read.load_public(ran.out / chain.PUBLIC, chain.RUN)
    record["cases"][0]["arms"]["A"]["reply"] = "7 o'clock"
    with pytest.raises(RehearsalError, match="unexpected or missing keys"):
        read.validate(record, chain.RUN, chain.PUBLIC)


def test_the_judge_gets_the_case_and_the_reply_only(ran):
    items = [json.loads(line) for line in (ran.out / chain.PRIVATE / "judge-input.jsonl").read_text().splitlines()]
    key = json.loads((ran.out / chain.PRIVATE / "judge-key.json").read_text())
    replies = {(row["case"], row["arm"]): row["reply"] for row in map(json.loads, (
        ran.out / chain.PRIVATE / "exchanges.jsonl").read_text().splitlines())}
    assert len(items) == len(key) == sum(1 for row in ran.record["cases"] for v in row["arms"].values()
                                         if v.get("by") == "judge")
    for item in items:
        case_index, arm = key[item["id"]]
        case = ran.cases[case_index]
        assert item == {"id": item["id"], "question": case["question"], "expected": case["expected"],
                        "stale": case.get("stale", ""), "reply": replies[case_index, arm],
                        "marks": list(marks.allowed(case["kind"]))}
    order = [tuple(key[item["id"]]) for item in items]
    assert order != sorted(order)  # not in the order of cases and arms


def test_the_person_sheet_reads_back(ran, tmp_path):
    rows = [json.loads(line) for line in (ran.out / chain.PRIVATE / "person-sheet.jsonl").read_text().splitlines()]
    key = json.loads((ran.out / chain.PRIVATE / "person-key.json").read_text())
    assert len(rows) == ran.record["drawn_for_person"] and all(set(row) == set(marks.SHEET) for row in rows)
    filled = tmp_path / "filled.jsonl"
    for row in rows:
        row["person"] = key[row["id"]]["mark"] if row is not rows[0] else row["marks"][-1]
    filled.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    found = chain.person(ran.out, filled)
    assert sum(compared for compared, _ in found.values()) == len(rows)
    assert sum(differ for _, differ in found.values()) == int(key[rows[0]["id"]]["mark"] != rows[0]["marks"][-1])
    assert "Person against" in chain.reading(ran.out, filled)


def test_reading_prints_no_verdict_and_no_size(ran):
    text = chain.reading(ran.out)
    assert "| 0 | old fact | 1 | 0 | 1 |" in text and "The two runs of A: 0 of 4" in text
    assert not [word for word in reading.WORDS if word in text.lower()]
    assert [word for word in reading.WORDS if word in (text + " This arm wins.").lower()] == ["wins"]


def test_no_word_from_after_T_in_any_prompt_or_tool_answer(ran):
    words = list(fixture.MARKERS.values())
    files = [ran.out / chain.PRIVATE / name for name in ("prompts.jsonl", "exchanges.jsonl", "judge-input.jsonl")]
    assert all(check.contains(path, words) == set() for path in files)
    answers = [entry["result"] for line in files[1].read_text().splitlines() for entry in json.loads(line)["exchange"]]
    assert any("Ferry note" in answer for answer in answers)  # the tools did answer from the store


def test_export_holds_only_the_rebuilt_store(ran):
    export = ran.out / chain.PRIVATE / f"export-{ran.cases[1]['turn']}.txt"
    assert check.contains(export, list(fixture.MARKERS.values())) == set()
    assert "bluefinch" in export.read_text(encoding="utf-8")  # a saved result before T is searchable


def test_the_command_line_needs_both_routes_and_opens_no_socket(ran, tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    env = {key: value for key, value in os.environ.items() if not key.startswith(("LCM_", "HERMES_", "HOME"))}
    env.update(HOME=str(home), HERMES_HOME=str(home))
    script = tmp_path / "rules.json"
    script.write_text(json.dumps(RULES), encoding="utf-8")
    base = [sys.executable, "-B", "-m", "bench.instruments.memory_experiment.run", "chain", "--built",
            str(ran.base / "built"), "--cases", str(ran.path), "--out"]
    done = subprocess.run([*base, str(tmp_path / "none"), "--reader", "scripted", "--reader-script", str(script)],
                          cwd=REPO, env=env, capture_output=True, text=True, timeout=120)
    assert done.returncode == 2 and not (tmp_path / "none").exists()
    code = ("import socket, sys\nfrom bench.instruments.memory_experiment import run\ncode = run.main(sys.argv[1:])\n"
            "try:\n    socket.socket()\n    print('socket open')\nexcept Exception as error:\n"
            "    print(type(error).__name__)\nsys.exit(code)\n")
    done = subprocess.run([sys.executable, "-B", "-c", code, *base[4:], str(tmp_path / "run"), "--reader", "scripted",
                           "--reader-script", str(script), "--judge", "scripted"],
                          cwd=REPO, env=env, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines() == ["5 cases run", "NetworkBlocked"]
    shown = subprocess.run([*base[:4], "read", "--out", str(tmp_path / "run")], cwd=REPO, env=env,
                           capture_output=True, text=True, timeout=120)
    assert shown.returncode == 0 and "Range for planning" in shown.stdout
    assert not any(word in shown.stdout for word in ("ferry", "Lindholm", "o'clock"))
    with pytest.raises(RehearsalError, match="names its reader route"):
        chain.chain(ran.base / "built", ran.path, tmp_path / "unnamed", reader.ScriptedReader(RULES), marks.Judge())
    assert not (tmp_path / "unnamed").exists()
