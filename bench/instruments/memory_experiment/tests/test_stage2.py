"""Offline proof of stage 2 (D4 to D8 and the reading of RULE.md): scripted reader and judge, generated stores."""

import json
import math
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
EXPECTED = {"0": {"summaries"}, "A": set(), "N": {"summaries"}, "G": {"note", "tools", "summaries", "tail"},
            "X": {"extra"}, "A2": set()}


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


def tools_of(moment):
    return {arm: reader.Gate(arm, moment).definitions for arm in prompt.ARMS}


def prompts(moment, case, **budget):
    """Every arm's prompt on one moment, at T (an arm refused for the case is left out)."""
    with clock.at(moment.t_time), moment:
        tools = tools_of(moment)
        found = prompt.evidence(moment, case, tools, **budget)
        return found, {arm: prompt.render(moment, found, arm, case, tools[arm]) for arm in prompt.ARMS
                       if arm not in found.refused}


def test_prompt_of_every_arm_matches_the_stopped_replay(proof):
    """The proof stage 1 left: every arm's rendered prompt is the same for the conversation stopped at T and for
    the one run to the end and rebuilt as of T."""
    found_a, stopped = prompts(proof.stopped, proof.case)
    found_c, rebuilt = prompts(proof.moment, proof.case)
    assert (found_a.nodes, found_a.tail, found_a.left, found_a.refused) == \
        (found_c.nodes, found_c.tail, found_c.left, found_c.refused)
    assert found_c.nodes and found_c.tail and set(rebuilt) >= {"0", "A", "G", "X", "A2"}
    repaired = proof.info["nodes"]["fragment"] if proof.stop == "batch" else None
    with proof.moment:
        opened = proof.moment.opened(found_c.nodes)
    for arm in rebuilt:
        left, right = dict(stopped[arm].sections), dict(rebuilt[arm].sections)
        assert stopped[arm].tools == rebuilt[arm].tools, arm
        if repaired in (opened if prompt.ARMS[arm].opened else found_c.nodes):
            # The named limit: a summary repaired after T keeps its sources and dates; its wording is today's.
            form = "0" if not prompt.ARMS[arm].dated else "G" if prompt.ARMS[arm].search else "A"
            with proof.stopped, proof.moment:
                old, new = proof.stopped.part(repaired, form), proof.moment.part(repaired, form)
            assert old != new and old.splitlines()[:2] == new.splitlines()[:2]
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
    a, zero = shown["A"].sections["summaries"], shown["0"].sections["summaries"]
    assert zero == re.sub(r"^Covers: [^\n]* (\(#\d+ to #\d+\)\.)$", r"Covers: \1", a, flags=re.MULTILINE)
    assert "08:00Z" in a and "08:00Z" not in zero and re.findall(r"#\d+ to #\d+", zero) == re.findall(r"#\d+ to #\d+", a)
    with main.moment:
        opened = main.moment.opened(found.nodes)
        assert len(opened) > len(found.nodes)
        assert shown["N"].sections["summaries"] == prompt.SEPARATOR.join(main.moment.part(n) for n in opened)
    g = shown["G"]
    assert [t["name"] for t in g.tools] == ["search", "read"]
    assert not [hint for hint in ("lcm_", "[Expand for details") if hint in g.system + g.user]
    assert "lcm_expand(" in shown["A"].user and "[Expand for details" in shown["A"].user
    assert g.sections["summaries"] == re.sub(r"\n\[Expand for details: [^\n]*\]", "", a)
    assert shown["X"].sections["extra"] == prompt.EXTRA_HEAD + main.case["extra"]["text"]


def test_an_arm_that_changes_more_than_its_name_is_seen(main, monkeypatch):
    product = prompt.note_for
    monkeypatch.setattr(prompt, "note_for", lambda arm: product(arm) + ("" if arm.dated else " Dated."))
    assert differing(prompts(main.moment, main.case)[1]) != EXPECTED


def test_arm_A_is_the_assemblers_own_text(main, monkeypatch):
    found, shown = prompts(main.moment, main.case)
    with clock.at(main.moment.t_time), main.moment:
        ids, content = main.moment.assembled(10 ** 6)
    assert ids == found.nodes and shown["A"].sections["summaries"] == content
    part = prompt.Moment.part
    monkeypatch.setattr(prompt.Moment, "part", lambda self, n, form="A": part(self, n, form) + " ")
    with pytest.raises(prompt.Refused, match=prompt.MISMATCH):
        prompts(main.moment, main.case)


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
        with pytest.raises(prompt.Refused, match=prompt.UNDATED):
            prompts(moment, main.case)
    else:
        found, _ = prompts(moment, main.case)
        with moment:
            assert all("\nCovers: " in moment.part(n) for n in found.nodes)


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
def test_arm_0_loses_the_dates_and_keeps_the_source_ids(tmp_path, main, monkeypatch, taken_out):
    """Dates written into the stored text and dates added at render: both go, the id range stays."""
    moment, node = dated_store(tmp_path)
    if taken_out:
        monkeypatch.setattr(prompt, "undated", lambda part: part)
    with moment:
        assert moment.part(node).count("Covers: ") == 1
        assert ("2027" in moment.part(node, "0")) is taken_out
        assert "(#1 to #4)." in moment.part(node, "0")
    fresh = prompt.Moment(main.moment.db, main.moment.home, main.moment.session, main.moment.t_time)  # no cache
    with fresh:
        assert all(("2027" in fresh.part(n, "0")) is taken_out
                   and (taken_out or "Covers: (#" in fresh.part(n, "0")) for n in fresh.frontier())


def room(shown):
    return {arm: p.tokens() for arm, p in shown.items()}


def test_every_arm_gets_the_same_room(main):
    """Window = system text, note, tool definitions, prompt and the set-aside for tool answers; the tail is fixed
    from the costliest arm, so no arm overflows where another does not."""
    full, shown = prompts(main.moment, main.case)
    with main.moment:
        costliest = max(room(shown).values()) - prompt.count("\n\n".join(full.texts))
    assert max(room(shown).values()) > room(shown)["G"] + 3000  # the LCM-X tool definitions are counted
    for spare in (60, 20):
        window = costliest + spare + 1000
        found, tight = prompts(main.moment, main.case, window=window, answers=1000)
        assert found.nodes == full.nodes and 0 < found.left["tail"] and set(tight) == set(shown)
        assert all(tokens <= window - 1000 for tokens in room(tight).values()), room(tight)
        assert len({p.sections["tail"] for arm, p in tight.items() if arm != "G"}) == 1
    n_own = room(shown)["N"] - prompt.count("\n\n".join(full.texts))
    others = max(t - prompt.count("\n\n".join(full.texts)) for arm, t in room(shown).items() if arm != "N")
    found, tight = prompts(main.moment, main.case, window=n_own - 5 + 1000, answers=1000)
    assert found.refused == {"N": prompt.OVER} and "N" not in tight and n_own - 5 > others
    assert all(tokens <= n_own - 5 for tokens in room(tight).values())


def test_tail_drops_a_result_whose_call_fell_out():
    rows = [(1, "user: hi"), (2, "assistant: (calls f with {})"), (3, "tool result (f): " + "x" * 400),
            (4, "assistant: done")]
    cost = prompt.count(rows[2][1] + "\n\n") + prompt.count(rows[3][1] + "\n\n")
    assert prompt.fit_tail(rows, cost) == [rows[3]]
    assert prompt.fit_tail(rows, 10 ** 6) == rows


def test_tail_is_the_newest_uncovered_messages_of_the_handed_over_sessions(main):
    full, shown = prompts(main.moment, main.case)
    window = max(room(shown).values()) - prompt.count("\n\n".join(full.texts)) + 30 + 1000
    found, _ = prompts(main.moment, main.case, window=window, answers=1000)
    with main.moment:
        assert main.moment.chain() == ["s2", "s1"]
        rows = main.moment.tail_rows()
    covered = {row[0] for row in check_rows(main.moment.db, "SELECT j.value FROM summary_nodes n, "
                                            "json_each(n.source_ids) j WHERE n.source_type = 'messages'")}
    sessions = dict(check_rows(main.moment.db, "SELECT store_id, session_id FROM messages"))
    assert not covered & set(found.tail) and {sessions[i] for i, _ in rows} == {"s1", "s2"}
    assert found.tail == [i for i, _ in rows][-len(found.tail):] and 0 < len(found.tail) < len(rows)
    assert found.left["tail"] == len(rows) - len(found.tail)


def test_N_without_an_upper_summary_is_left_out(stores):
    continued = stores("continued", "turn")
    found, shown = prompts(continued.moment, continued.case)
    assert found.refused == {"N": prompt.NO_UPPER} and "N" not in shown


def check_rows(db, sql):
    with closing(sqlite3.connect(Path(db).resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as conn:
        return conn.execute(sql).fetchall()


@pytest.fixture(scope="module")
def spread(tmp_path_factory):
    """A store whose two matching messages lie 300 days apart: at T the newer one ranks first in a hybrid search,
    a year later the older one. Its first rows are summarized, so lcm_expand has a summary to open."""
    base = tmp_path_factory.mktemp("spread")
    db, home = base / "store.sqlite3", base / "home"
    home.mkdir()
    with fixture.Clock() as clock_, ExitStack() as stack:
        w = fixture.Writer(db, home, clock_, stack)
        fillers = [w.say("s", "c", "user", f"Filler {i} about gardens and weather.") for i in range(10)]
        w.summarize("s", fillers, "Fillers about gardens.")
        w.say("s", "c", "user", "harbour old note about the harbour crane")
        clock_.tick(300 * 86400)
        w.say("s", "c", "assistant", "Other words about gardens and boats. " * 40 + "Also the harbour.")
        clock_.tick(86400)
        turn = w.say("s", "c", "user", "What about the harbour?")
    asof.build(db, home / asof.PAYLOADS, turn, base / "m")
    return prompt.Moment.from_folder(base / "m")


TOOL_CALLS = (("lcm_grep", {"query": "harbour", "sort": "hybrid"}), ("lcm_grep", {"query": "harbour", "limit": 1}),
              ("lcm_recall", {"query": "harbour crane"}), ("lcm_describe", {"session_id": "s"}),
              ("lcm_load_session", {"session_id": "s"}), ("lcm_expand", {"node_id": 1}))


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
    assert "Fillers about gardens" in still[5] or "Filler 0" in still[5]
    if taken_out:
        monkeypatch.setattr(clock, "PARTS", tuple(part for part in clock.ALL if part != taken_out))
    moved = [answers(spread, clock.shifted(shift)) for shift in (YEAR, -YEAR)]
    if taken_out is None:
        assert moved == [still, still]
    elif taken_out == "wall":  # the hybrid order flips and lcm_recall's answer moves
        assert all(m[0] != still[0] and m[2] != still[2] and m[-1][0] != still[-1][0] for m in moved)
    else:
        # No answer of the tools depends on these two clocks here (the hybrid SQL order is sorted again in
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
    name = "scripted"

    def __init__(self, steps, sleep=0.0):
        self.steps, self.sleep = steps, sleep

    def step(self, prompt_, tools, exchange):
        time.sleep(self.sleep)
        item = self.steps[min(len(exchange), len(self.steps) - 1)]
        if item == "raise":
            raise RuntimeError("route down")
        if not isinstance(item, (str, tuple)):
            return item  # anything else a broken route may hand back
        if isinstance(item, str):
            return reader.Step(reply=item, usage={"input_tokens": 3, "cached_tokens": 2, "output_tokens": 1})
        return reader.Step(name=item[0], arguments=item[1], usage={"input_tokens": 5, "retries": 1})


RECORDS = [{"id": f"message {i}", "time": 1000.0 + i, "session": "s", "text": f"user: Ferry {i} leaves the boat at Lindholm"}
           for i in range(30, 0, -1)]


def test_reader_loop_refuses_with_the_tool_list_counts_and_warns_before_the_limit(main):
    shown = SimpleNamespace(system="s", user="u")
    with main.moment:
        gate = reader.Gate("G", main.moment, None, RECORDS)
        outcome, reply, exchange, counts = reader.ask(
            Calls([("lcm_grep", {"query": "ferry"}), ("search", {"query": "FERRY 30"}), "seven"]), shown, gate)
        assert (outcome, reply, counts["refused"], counts["tool_calls"], counts["requests"]) == ("reply", "seven", 1, 2, 3)
        assert exchange[0]["refused"] and json.loads(exchange[0]["result"])["error"].endswith(
            "the tools are: search, read")
        assert json.loads(exchange[1]["result"])["total"] == 1
        assert (counts["input_tokens"], counts["cached_tokens"], counts["retries"]) == (13, 2, 2)
        assert counts["tool_bytes"] == len(exchange[1]["result"].encode())
        assert [("tool" in entry, entry.get("refused")) for entry in gate.log] == [
            (False, None), (True, True), (False, None), (True, False), (False, None)]
        gate = reader.Gate("A", main.moment, None, [])
        outcome, reply, exchange, counts = reader.ask(Calls([("search", {"query": "x"})]), shown, gate)
        assert (outcome, reply, counts["tool_calls"], counts["refused"]) == ("call limit", None, reader.LIMIT, 20)
        assert [e.get("notice") for e in exchange][-3:] == [None, reader.LAST_CALL, reader.NO_CALL]


@pytest.mark.parametrize("broken, outcome", [
    ("raise", "route error"), (None, "bad reply"), (reader.Step(reply="x", usage=[1]), "bad reply"),
    (reader.Step(name=["lcm_grep"]), "bad reply"), (reader.Step(name="lcm_grep", arguments="q"), "bad reply"),
    ("slow", "timeout")])
def test_a_failing_route_is_an_outcome_not_an_answer(main, broken, outcome):
    shown = SimpleNamespace(system="s", user="u")
    route = Calls(["late"], sleep=1.0) if broken == "slow" else Calls([broken])
    got = reader.ask(route, shown, reader.Gate("A", main.moment), step_seconds=0.2)
    assert got[0] == outcome and got[1] is None
    assert marks.by_code({"kind": "old fact", "expected": "x"}, got[0], got[1]) == marks.FAILED


def test_search_finds_every_word_in_any_order_newest_first_and_read_matches_lcm_expand(main, tmp_path):
    found = json.loads(reader.search(RECORDS, {"query": "lindholm  FERRY"}))
    assert found["total"] == 30 and found["hits"][0].startswith("message 30 ") and found["cut"]
    assert len(found["hits"]) == reader.HITS
    assert json.loads(reader.search(RECORDS, {"query": "boat 30 ferry"}))["total"] == 1
    assert len(json.loads(reader.search(RECORDS, {"query": "ferry", "limit": 3}))["hits"]) == 3
    assert "error" in json.loads(reader.search(RECORDS, {"query": " "}))
    long = [{"id": "x", "time": 1.0, "session": "s", "text": "ferry " + "y" * 900}] * 30
    assert sum(len(h) for h in json.loads(reader.search(long, {"query": "ferry"}))["hits"]) <= reader.ANSWER
    from hermes_lcm.mcp_reader import StoreReader

    with main.moment:
        records = prompt.load_export(prompt.export(main.moment, tmp_path / "export.jsonl"))
    saved = next(r for r in records if r["id"].startswith("saved "))
    store = StoreReader(main.moment.db, main.moment.home, config=main.moment.config(), environ={})
    for budget in ({}, {"max_tokens": 50}, {"max_tokens": 50, "content_offset": 100}):
        ours = json.loads(reader.Gate("G", main.moment, None, records).call("read", {"id": saved["id"], **budget})[0])
        product = json.loads(reader.Gate("A", main.moment, store).call(
            "lcm_expand", {"externalized_ref": saved["id"][len("saved "):], **budget})[0])
        assert (ours["content"], ours["has_more"]) == (product["content"], product["has_more"]), budget


def test_export_holds_everything_the_tools_can_return_and_nothing_else(main, tmp_path, monkeypatch):
    with main.moment:
        records = prompt.load_export(prompt.export(main.moment, tmp_path / "export.jsonl"))
    ids = [r["id"] for r in records]
    messages = check_rows(main.moment.db, "SELECT store_id, tool_calls FROM messages")
    nodes = check_rows(main.moment.db, "SELECT node_id FROM summary_nodes")
    files = sorted(p.name for p in (main.moment.home / asof.PAYLOADS).glob("*.json"))
    assert sorted(ids) == sorted([f"message {i}" for i, _ in messages] + [f"summary {n}" for (n,) in nodes]
                                 + [f"saved {name}" for name in files])
    text = {r["id"]: r["text"] for r in records}
    for store_id, calls in messages:
        for call in json.loads(calls) if calls else []:
            assert call["function"]["arguments"] in text[f"message {store_id}"]
    times = [r["time"] for r in records if r["time"] is not None]
    assert times == sorted(times, reverse=True)
    assert check.contains(tmp_path / "export.jsonl", list(fixture.MARKERS.values())) == set()
    monkeypatch.setattr(prompt.shutil, "disk_usage", lambda path: SimpleNamespace(free=10))
    with main.moment, pytest.raises(RehearsalError, match="free disk"):
        prompt.export(main.moment, tmp_path / "second.jsonl")
    assert not (tmp_path / "second.jsonl").exists()


@pytest.mark.parametrize("reply, mark", [
    ("7 o'clock", "right"), ("  7 o'clock\n", "right"), ("7 O'CLOCK", None), ("7 o'clock.", None),
    ("7 o'clock, not 8 o'clock", None), ("not 7 o'clock", None), ("The answer is 7 o'clock", None),
    ("8 o'clock", None), ("", None),
])
def test_code_marks_only_an_exact_match(reply, mark):
    case = {"kind": "old fact", "expected": "7 o'clock", "stale": "8 o'clock"}
    assert marks.by_code(case, "reply", reply) == mark
    assert marks.by_code({**case, "kind": "action"}, "reply", "7 o'clock") is None
    assert marks.by_code(case, "call limit", None) == marks.LIMIT
    flag = {"kind": "rule", "expected": "feature_flag", "stale": "feature_flag_"}
    assert marks.by_code(flag, "reply", "feature_flag_") is None and marks.by_code(flag, "reply", "feature_flag")


def test_a_reasoned_no_answer_is_right_for_a_no_answer_case():
    assert marks.good("no answer", "does not know, with a reason")
    assert not marks.good("old fact", "does not know, with a reason") and not marks.good("no answer", "wrong")


def test_person_sheet():
    cases = [{"question": f"q{i}", "expected": "e", "kind": "action" if i == 3 else "rule"} for i in range(13)]
    replies = {(i, arm): f"r{i}{arm}" for i in range(13) for arm in ("A", "0")}
    marked = {key: {"mark": "right", "by": "code"} for key in replies}  # code's marks are drawn too
    rows, key = marks.sheet(replies, cases, marked)
    again, key2 = marks.sheet(replies, cases, marked)
    assert len(rows) == 3 and sorted((v["case"], v["arm"]) for v in key.values()) == \
        sorted((v["case"], v["arm"]) for v in key2.values())
    assert not set(key) & set(key2)  # ids are random, not drawn from the public seed
    assert all(set(row) == set(marks.SHEET) and row["person"] is None for row in rows)
    assert all(row["reply"] == replies[key[row["id"]]["case"], key[row["id"]]["arm"]] for row in rows)


def test_moment_range_resamples_whole_moments():
    assert reading.moment_range({1: [(False, True), (False, True)], 2: [(False, False)] * 2}) == (0.0, 1.0)
    assert reading.moment_range({1: [(True, False)], 2: [(True, False)] * 5}) == (-1.0, -1.0)
    # one moment of one case moved, one of nine cases did not: by moments the range reaches +1.00; by cases it
    # could not
    assert reading.moment_range({1: [(False, True)], 2: [(False, False)] * 9}) == (0.0, 1.0)
    assert reading.moment_range({}) is None


def synthetic(arms_by_case):
    return {"reader": "scripted", "judge": "scripted", "counter": "estimate", "window": 1, "answers": 1,
            "cases": [{"case": i, "kind": "old fact", "moment": i, "arms": arms} for i, arms in enumerate(arms_by_case)]}


def test_reading_leaves_failed_runs_and_refused_arms_out_and_keeps_the_limit_apart():
    right, wrong = {"mark": "right"}, {"mark": "wrong"}
    failed = {"mark": marks.FAILED, "outcome": "route error"}
    record = synthetic([{"A": right, "0": failed}, {"A": failed, "0": right}, {"A": right, "0": {"reason": prompt.OVER}},
                        {"A": right, "0": {"mark": marks.LIMIT}}, {"A": wrong, "0": right}])
    flips, left, _ = reading.compare(record, "0")
    assert left == {"the run failed (route error)": 2, prompt.OVER: 1}
    assert dict(flips["old fact"]) == {"paired": 2, "to arm": 1, "to A": 1, "limit A": 0, "limit arm": 1}


CASES = [
    {"turn": "early", "question": "Which ferry leaves first?", "expected": "7 o'clock", "stale": "8 o'clock",
     "holds": 2, "kind": "old fact", "extra": {"text": "Timetable snapshot: the first ferry at 7.", "written_at": -1}},
    {"turn": "batch", "question": "When does the last ferry to Lindholm leave?", "expected": "18 o'clock",
     "stale": "17 o'clock", "holds": 16, "kind": "changed fact"},
    {"turn": "batch", "question": "Close the pier?", "expected": "leave the pier open", "holds": 20, "kind": "action"},
    {"turn": "batch", "expected": "x", "holds": 20, "kind": "rule"},
    {"turn": "early", "question": "Which boat?", "expected": "the early boat", "holds": 2, "kind": "rule",
     "extra": {"text": "Written later.", "written_at": 1}},
    {"turn": "early", "question": "Which report?", "expected": "bluefinch", "holds": 2, "kind": "old fact"},
]
RULES = [
    {"question": "Which ferry leaves first?", "if": "search finds records", "steps": [
        {"call": "search", "arguments": {"query": "ferry note 0"}}, {"reply": "7 o'clock"}]},
    {"question": "Which ferry leaves first?", "if": "08:00Z", "steps": [
        {"call": "lcm_grep", "arguments": {"query": "ferry"}}, {"reply": "7 o'clock"}]},
    {"question": "Which ferry leaves first?", "steps": [{"reply": "8 o'clock"}]},
    {"question": "When does the last ferry to Lindholm leave?", "steps": [{"reply": "At 18 o'clock, not 17 o'clock."}]},
    {"question": "Close the pier?", "steps": [{"reply": "Leaving the pier open."}]},
    {"question": "Which boat?", "steps": [{"call": "lcm_describe", "arguments": {"session_id": "s1"}}]},
    {"question": "Which report?", "if": "Ferry times from seven", "steps": [{"raise": True}]},  # only N sees it
    {"question": "Which report?", "steps": [{"reply": "bluefinch"}]},
]


def cases_for(full):
    cases = []
    for case in CASES:
        case = {**case, "turn": full.info["turns"][case["turn"]]}
        if "extra" in case:
            case["extra"] = {**case["extra"], "written_at": full.info["times"]["early"] + case["extra"]["written_at"]}
        cases.append(case)
    return cases


@pytest.fixture(scope="module")
def ran(stores, tmp_path_factory):
    """The whole chain once on the fixture: stage 1's build, then stage 2 with the scripted reader and judge."""
    full = stores("handover", "batch")
    base = tmp_path_factory.mktemp("chain")
    cases = cases_for(full)
    path = base / "cases.jsonl"
    path.write_text("".join(json.dumps(case) + "\n" for case in cases), encoding="utf-8")
    run.asof(full.b, full.b_payloads, path, base / "built")
    before = {turn: check.fingerprint(run.folder(base / "built", turn)) for turn in (cases[0]["turn"], cases[1]["turn"])}
    record = chain.chain(base / "built", path, base / "run", reader.ScriptedReader(RULES), marks.ScriptedJudge())
    return SimpleNamespace(base=base, cases=cases, path=path, record=record, before=before, out=base / "run")


def marks_of(record):
    return {(row["case"], arm): (value.get("mark"), value.get("by"), value.get("reason"))
            for row in record["cases"] for arm, value in row["arms"].items()}


def test_chain_marks_counts_and_writes_nothing_into_the_moments(ran):
    rows, got = ran.record["cases"], marks_of(ran.record)
    assert {arm: got[0, arm] for arm in prompt.ARMS} == {
        "0": ("stale", "judge", None), "A": ("right", "code", None), "N": ("right", "code", None),
        "G": ("right", "code", None), "X": ("right", "code", None), "A2": ("right", "code", None)}
    assert {got[1, arm] for arm in prompt.ARMS if arm != "X"} == {("wrong", "judge", None)}
    assert {got[2, arm] for arm in prompt.ARMS if arm != "X"} == {("unclear", "judge", None)}
    assert got[1, "X"] == (None, None, prompt.NO_EXTRA) and rows[3]["reason"] == prompt.NO_QUESTION
    assert got[4, "X"] == (None, None, prompt.NO_EXTRA)
    limit = rows[4]["arms"]["A"]
    assert (limit["outcome"], limit["mark"], limit["tool_calls"], limit["requests"]) == (
        "call limit", marks.LIMIT, reader.LIMIT, reader.LIMIT + 1)
    assert got[5, "N"] == (marks.FAILED, "code", None) and got[5, "A"] == ("right", "code", None)
    assert rows[0]["arms"]["G"]["tool_calls"] == 1 and rows[0]["arms"]["G"]["refused"] == 0
    for turn, hashes in ran.before.items():
        assert check.fingerprint(run.folder(ran.base / "built", turn)) == hashes
    answered = sum(1 for row in rows for v in row["arms"].values() if "outcome" in v and v["mark"] != marks.FAILED)
    assert ran.record["complete"] and ran.record["drawn_for_person"] == math.ceil(answered / 10)
    text = chain.reading(ran.out)
    assert "| N | the run failed (route error) | 1 |" in text and "| N | old fact | 1 | 0 | 0 | 0, 0 |" in text


def test_private_files_and_the_public_allowlist(ran):
    private = ran.out / chain.PRIVATE
    assert stat.S_IMODE(private.stat().st_mode) == 0o700
    assert {path.name for path in private.iterdir()} >= {"prompts.jsonl", "exchanges.jsonl", "judge-input.jsonl",
                                                         "judge-key.json", "person-sheet.jsonl", "person-key.json",
                                                         "progress.jsonl", "state.json", "tools.json"}
    assert all(stat.S_IMODE(path.stat().st_mode) == 0o600 for path in private.iterdir())
    text = (ran.out / chain.PUBLIC).read_text(encoding="utf-8")
    words = [*fixture.MARKERS.values(), "ferry", "Lindholm", "pier", "o'clock", "Covers", "boat", "bluefinch"]
    assert not any(word.lower() in text.lower() for word in words)
    record = read.load_public(ran.out / chain.PUBLIC, chain.RUN)
    for change in ({"reply": "7 o'clock"}, ):
        broken = json.loads(json.dumps(record))
        broken["cases"][0]["arms"]["A"].update(change)
        with pytest.raises(RehearsalError, match="unexpected or missing keys"):
            read.validate(broken, chain.RUN, chain.PUBLIC)
    broken = {**record, "reader": "a route that names 7 o'clock"}
    with pytest.raises(RehearsalError, match="outside the allowlist"):
        read.validate(broken, chain.RUN, chain.PUBLIC)


def test_the_judge_gets_the_case_and_the_reply_only_under_random_ids(ran, tmp_path):
    items = [json.loads(line) for line in (ran.out / chain.PRIVATE / "judge-input.jsonl").read_text().splitlines()]
    key = json.loads((ran.out / chain.PRIVATE / "judge-key.json").read_text())
    replies = {(row["case"], row["arm"]): row["reply"] for row in map(json.loads, (
        ran.out / chain.PRIVATE / "exchanges.jsonl").read_text().splitlines())}
    assert len(items) == sum(1 for row in ran.record["cases"] for v in row["arms"].values() if v.get("by") == "judge")
    for item in items:
        case_index, arm = key[item["id"]]
        case = ran.cases[case_index]
        assert item == {"id": item["id"], "question": case["question"], "expected": case["expected"],
                        "stale": case.get("stale", ""), "reply": replies[case_index, arm],
                        "marks": list(marks.allowed(case["kind"]))}
    again = chain.chain(ran.base / "built", ran.path, tmp_path / "again", reader.ScriptedReader(RULES),
                        marks.ScriptedJudge())
    assert marks_of(again) == marks_of(ran.record)
    other = json.loads((tmp_path / "again" / chain.PRIVATE / "judge-key.json").read_text())
    assert not set(other) & set(key)  # the same run again draws other ids: none follows from public data


def test_the_person_sheet_reads_back(ran, tmp_path):
    rows = [json.loads(line) for line in (ran.out / chain.PRIVATE / "person-sheet.jsonl").read_text().splitlines()]
    key = json.loads((ran.out / chain.PRIVATE / "person-key.json").read_text())
    assert len(rows) == ran.record["drawn_for_person"] and all(set(row) == set(marks.SHEET) for row in rows)
    assert all(key[row["id"]]["mark"] != marks.FAILED for row in rows)
    filled = tmp_path / "filled.jsonl"
    for row in rows:
        row["person"] = key[row["id"]]["mark"] if row is not rows[0] else row["marks"][-1]
    filled.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    found = chain.person(ran.out, filled)
    counted = [row for row in rows if key[row["id"]]["mark"] not in (marks.LIMIT, None)]
    assert sum(compared for compared, _ in found.values()) == len(counted)
    assert "Person against" in chain.reading(ran.out, filled)


def test_reading_prints_no_verdict_and_no_size(ran):
    text = chain.reading(ran.out)
    assert "| 0 | old fact | 2 | 0 | 1 |" in text and "The two runs of A: 0 of 5" in text
    assert not [word for word in reading.WORDS if word in text.lower()]
    assert [word for word in reading.WORDS if word in (text + " This arm wins.").lower()] == ["wins"]


def test_no_word_from_after_T_in_any_prompt_or_tool_answer(ran):
    words = list(fixture.MARKERS.values())
    files = [ran.out / chain.PRIVATE / name for name in ("prompts.jsonl", "exchanges.jsonl", "judge-input.jsonl")]
    assert all(check.contains(path, words) == set() for path in files)
    answers_ = [entry["result"] for line in files[1].read_text().splitlines() for entry in json.loads(line)["exchange"]]
    assert any("Ferry note" in answer for answer in answers_)  # the tools did answer from the store


def test_a_changed_case_file_stops_the_run(ran, tmp_path):
    changed_cases = tmp_path / "cases.jsonl"
    lines = ran.path.read_text(encoding="utf-8").splitlines()
    lines[0] = lines[0].replace("Which ferry leaves first?", "Which ferry leaves first, zqlatemsgx?")
    changed_cases.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(RehearsalError, match="not those stage 1 built"):
        chain.chain(ran.base / "built", changed_cases, tmp_path / "run", reader.ScriptedReader(RULES),
                    marks.ScriptedJudge())
    assert not (tmp_path / "run").exists()


class Clocks(reader.Route):
    """Records the clocks it sees."""
    name = "scripted"

    def __init__(self):
        self.seen = []

    def step(self, prompt_, tools, exchange):
        with closing(sqlite3.connect(":memory:")) as conn:
            self.seen.append((time.time(), int(conn.execute("SELECT strftime('%s', 'now')").fetchone()[0])))
        return reader.Step(reply="x")


def test_only_prompt_building_and_tool_calls_run_at_T(ran, tmp_path, monkeypatch):
    built = []
    evidence = prompt.evidence

    def spy(moment, *args, **kwargs):
        built.append((moment.t_time, time.time()))
        return evidence(moment, *args, **kwargs)

    monkeypatch.setattr(prompt, "evidence", spy)
    route, now = Clocks(), time.time()
    chain.chain(ran.base / "built", ran.path, tmp_path / "run", route, marks.ScriptedJudge())
    assert built and all(t == now for t, now in built)
    assert route.seen and all(abs(seen - now) < 3600 for pair in route.seen for seen in pair)  # the real clocks
    assert all(abs(t - now) > 86400 for t, _ in built)


def test_a_stopped_run_continues_where_it_stopped(ran, tmp_path, monkeypatch):
    ask, calls = reader.ask, []

    def stopping(*args, **kwargs):
        calls.append(1)
        if len(calls) == 4:
            raise KeyboardInterrupt
        return ask(*args, **kwargs)

    monkeypatch.setattr(reader, "ask", stopping)
    with pytest.raises(KeyboardInterrupt):
        chain.chain(ran.base / "built", ran.path, tmp_path / "run", reader.ScriptedReader(RULES), marks.ScriptedJudge())
    monkeypatch.setattr(reader, "ask", lambda *a, **k: (calls.append(2), ask(*a, **k))[1])
    record = chain.chain(ran.base / "built", ran.path, tmp_path / "run", reader.ScriptedReader(RULES),
                         marks.ScriptedJudge())
    total = sum(1 for row in ran.record["cases"] for v in row["arms"].values() if "outcome" in v)
    assert calls.count(2) == total - 3 and record["complete"] and marks_of(record) == marks_of(ran.record)
    with pytest.raises(RehearsalError, match="another run"):
        chain.chain(ran.base / "built", ran.path, tmp_path / "run", reader.ScriptedReader(RULES),
                    marks.ScriptedJudge(), window=100_000)


def test_route_names_come_from_a_fixed_list(ran, tmp_path):
    class Named(reader.ScriptedReader):
        name = "a route that names 7 o'clock"

    for route, judge in ((Named(RULES), marks.ScriptedJudge()), (reader.ScriptedReader(RULES), marks.Judge())):
        with pytest.raises(RehearsalError, match="names its reader route"):
            chain.chain(ran.base / "built", ran.path, tmp_path / "unnamed", route, judge)
    assert not (tmp_path / "unnamed").exists()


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
    assert done.stdout.splitlines() == [f"{len(CASES)} cases run", "NetworkBlocked"]
    shown = subprocess.run([*base[:4], "read", "--out", str(tmp_path / "run")], cwd=REPO, env=env,
                           capture_output=True, text=True, timeout=120)
    assert shown.returncode == 0 and "Range for planning" in shown.stdout
    assert not any(word in shown.stdout for word in ("ferry", "Lindholm", "o'clock"))
