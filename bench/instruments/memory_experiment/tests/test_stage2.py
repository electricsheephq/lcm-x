"""Offline proof of stage 2 (D4 to D8 and the reading of RULE.md): scripted reader and judge, generated stores."""

import json
import math
import os
import re
import shutil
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
    """The historical control must stay dated even when each clock read advances a second."""
    from hermes_lcm import engine as engine_module

    ticks = iter(range(10 ** 6))
    monkeypatch.setattr(engine_module, "time", SimpleNamespace(**{**vars(engine_module.time),
                                                                  "monotonic": lambda: float(next(ticks))}))
    if taken_out:
        from hermes_lcm.summary_prefix import _summary_part_text

        monkeypatch.setattr(prompt, "_dated_part", lambda engine, node, **kw: _summary_part_text(node))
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


def sized(tokens):
    """An extra text whose block costs at least ``tokens``."""
    text = "timetable"
    while prompt.count(prompt.EXTRA_HEAD + text) < tokens:
        text += " timetable"
    return text


def tight_window(main):
    """The prompts at the full window, the reserve that holds N's and X's own text, and a window that leaves about
    ``spare`` tokens of tail."""
    full, shown = prompts(main.moment, main.case)
    tail = prompt.count("\n\n".join(full.texts))
    own = {arm: room(shown)[arm] - room(shown)["A"] for arm in ("N", "X")}
    bare = max(room(shown)[arm] for arm in ("0", "A", "G", "A2")) - tail
    reserve = max(own.values()) + 50
    return full, shown, own, reserve, lambda spare: bare + spare + 1000 + reserve


def test_every_arm_gets_the_same_room(main):
    """The window holds the set-aside for tool answers, one fixed reserve for an arm's own text, the longest note,
    the largest tool definitions, the question and the evidence. The evidence and the tail never depend on how long
    an arm's own text really is; an arm whose own text passes the reserve is left out alone."""
    full, shown, own, reserve, window_for = tight_window(main)
    assert room(shown)["A"] > room(shown)["G"] + 3000 and own["N"] > 50  # tool definitions and N's text count
    for spare in (60, 20):
        window = window_for(spare)
        found, tight = prompts(main.moment, main.case, window=window, answers=1000, reserve=reserve)
        assert found.nodes == full.nodes and 0 < found.left["tail"] and set(tight) == set(shown)
        assert all(tokens <= window - 1000 for tokens in room(tight).values()), room(tight)
        assert len({p.sections["tail"] for arm, p in tight.items() if arm != "G"}) == 1
        for size, refused in ((reserve - 5, {}), (reserve, {}), (reserve + 5, {"X": prompt.OVER})):
            case = {**main.case, "extra": {**main.case["extra"], "text": sized(size)}}
            other, more = prompts(main.moment, case, window=window, answers=1000, reserve=reserve)
            assert (other.nodes, other.tail, other.refused) == (found.nodes, found.tail, refused), size
            assert all(tokens <= window - 1000 for tokens in room(more).values()), room(more)
    found, tight = prompts(main.moment, main.case, window=window_for(60), answers=1000, reserve=own["N"] - 5)
    assert found.refused == {"N": prompt.OVER} and set(tight) == set(shown) - {"N"}
    for spare in range(-4, 8):  # down to a room that barely holds the summaries, or does not
        window = window_for(spare)
        try:
            found, tight = prompts(main.moment, main.case, window=window, answers=1000, reserve=reserve)
        except prompt.Refused as refused:
            assert refused.reason == prompt.NO_ROOM
            continue
        assert all(tokens <= window - 1000 for tokens in room(tight).values()), (spare, room(tight))


def test_tail_drops_a_result_whose_call_fell_out():
    rows = [(1, "user: hi"), (2, "assistant: (calls f with {})"), (3, "tool result (f): " + "x" * 400),
            (4, "assistant: done")]
    cost = prompt.count(rows[2][1] + "\n\n") + prompt.count(rows[3][1] + "\n\n")
    assert prompt.fit_tail(rows, cost) == [rows[3]]
    assert prompt.fit_tail(rows, 10 ** 6) == rows


def test_tail_is_the_newest_uncovered_messages_of_the_handed_over_sessions(main):
    _, _, _, reserve, window_for = tight_window(main)
    found, _ = prompts(main.moment, main.case, window=window_for(30), answers=1000, reserve=reserve)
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
                if m.name in ("presets", "sanitize", "bypass", "cloud_s3") and f"hermes_lcm.{m.name}" not in sys.modules]
    if not unloaded:
        pytest.skip("every candidate module is loaded already")
    with pytest.raises(RuntimeError, match="first loaded while the clocks read T"), clock.at(spread.t_time):
        __import__(unloaded[0])


def test_an_ordinary_time_passes_the_products_checks_at_T(spread):
    """The product asks ``isinstance(value, datetime)`` of times made outside the clock (the days of the rollups do, and
    give up with a debug line where it fails)."""
    from datetime import date, datetime, timezone

    from hermes_lcm import reasoning, rollup_builder, rollup_periods, rollup_store

    late = datetime(2027, 1, 15, 23, 30, tzinfo=timezone.utc)

    def found():
        return (rollup_periods.RollupCalendar("Asia/Tokyo").day(late), rollup_builder._as_date(late),
                rollup_store.RollupStore._period_starts_for_day(late), reasoning._parse_day(late))

    expected = found()
    assert expected[0] == date(2027, 1, 16) and expected[1] == expected[3] == date(2027, 1, 15)
    with clock.at(spread.t_time):
        assert found() == expected
        for module in (reasoning, rollup_builder, rollup_periods, rollup_store):
            assert module.datetime is not datetime and isinstance(late, module.datetime)
            assert isinstance(module.datetime.now(timezone.utc), module.datetime)
            assert not any(isinstance(value, module.datetime) for value in (late.date(), late.time(), "2027-01-15", 1.0, None))
    assert rollup_periods.datetime is datetime


class Calls(reader.Route):
    name = "scripted"

    def __init__(self, steps, sleep=0.0):
        self.steps, self.sleep = steps, sleep

    def fingerprint(self):
        return "calls"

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
        assert counts["tool_bytes"] == sum(len(entry["result"].encode()) for entry in exchange)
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
    assert found["total"] == 30 and found["hits"][0].startswith("message 30 ") and found["has_more"]
    assert len(found["hits"]) == 10  # lcm_grep's default
    assert json.loads(reader.search(RECORDS, {"query": "boat 30 ferry"}))["total"] == 1
    assert len(json.loads(reader.search(RECORDS, {"query": "ferry", "limit": 3}))["hits"]) == 3
    assert len(json.loads(reader.search(RECORDS * 10, {"query": "ferry", "limit": 500}))["hits"]) == reader.HITS == 200
    assert "error" in json.loads(reader.search(RECORDS, {"query": " "}))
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


def test_G_search_pages_and_bounds_time_as_lcm_grep_does(main):
    """C3: the same most hits of a call as lcm_grep, and a from/to time filter; like lcm_grep, no offset: it pages
    by the time bound."""
    from hermes_lcm import tools

    assert reader.HITS == tools._LCM_GREP_HARD_LIMIT_CAP
    grep = next(d for d in reader.Gate("A", main.moment).definitions if d["name"] == "lcm_grep")
    assert {"limit", "time_from", "time_to"} <= set(grep["inputSchema"]["properties"])
    assert set(reader.SEARCH["inputSchema"]["properties"]) == {"query", "limit", "time_from", "time_to"}
    assert "offset" not in grep["inputSchema"]["properties"] and "offset" not in reader.SEARCH["description"]
    page = json.loads(reader.search(RECORDS, {"query": "ferry", "limit": 5, "offset": 5}))
    assert [h.split(" ·")[0] for h in page["hits"]] == [f"message {i}" for i in range(30, 25, -1)] and page["has_more"]
    page = json.loads(reader.search(RECORDS, {"query": "ferry", "limit": 5, "time_to": 1025}))  # the next page
    assert [h.split(" ·")[0] for h in page["hits"]] == [f"message {i}" for i in range(25, 20, -1)]
    bounded = json.loads(reader.search(RECORDS, {"query": "ferry", "time_from": 1010, "time_to": 1012}))
    assert bounded["total"] == 3 and [h.split(" ·")[0] for h in bounded["hits"]] == [
        "message 12", "message 11", "message 10"]
    assert json.loads(reader.search(RECORDS, {"query": "ferry", "time_from": "1970-01-01T00:16:50Z",
                                              "time_to": "1012"}))["total"] == 3
    assert "error" in json.loads(reader.search(RECORDS, {"query": "ferry", "time_from": "yesterday"}))
    summary = [{"id": "summary 1", "time": 5000.0, "span": [900.0, 1100.0], "session": "s", "text": "ferry plan"}]
    assert json.loads(reader.search(summary, {"query": "ferry", "time_from": 1000, "time_to": 1001}))["total"] == 1
    assert json.loads(reader.search(summary, {"query": "ferry", "time_from": 1200}))["total"] == 0


def test_the_gate_holds_each_answer_under_the_cap_and_all_answers_under_the_set_aside(main):
    """A.1: one cap for a single tool answer in every arm, cut with a note on how to get the rest; a budget for all
    answers of a case equal to the set-aside; past it the reader is told to answer, and a case that calls again
    ends on its own outcome, shown apart."""
    big = [{"id": f"message {i}", "time": 1000.0 + i, "session": "s", "text": "ferry " + "word " * 300}
           for i in range(200, 0, -1)]
    shown = SimpleNamespace(system="s", user="u")
    with main.moment:
        for arm, call, cap in (("G", ("search", {"query": "ferry", "limit": 200}), 450),
                               ("A", ("lcm_load_session", {"session_id": "s2", "limit": 200}), 450)):
            gate = reader.Gate(arm, main.moment, None if arm == "G" else StoreReaderFor(main), big, cap=cap)
            text, _ = gate.call(*call)
            note = reader.cut_note(cap, next(d for d in gate.definitions if d["name"] == call[0]))
            assert prompt.count(text) <= cap and text.endswith(note), arm
            taken = set(next(d for d in gate.definitions if d["name"] == call[0])["inputSchema"]["properties"])
            named = set(note.split("other ")[1].split(" for the rest")[0].split(", "))
            assert named and named <= taken and "offset" not in named, (arm, named)
        gate = reader.Gate("G", main.moment, None, big, cap=450, budget=1000)
        outcome, reply, exchange, counts = reader.ask(Calls([("search", {"query": "ferry", "limit": 200})]), shown,
                                                      gate)
        results = [entry["result"] for entry in exchange]
        assert outcome == "room used up" and reply is None and results[-1] == reader.ROOM_UP
        assert prompt.count(json.dumps(exchange)) <= 1000 and len(results) < reader.LIMIT
        gate = reader.Gate("G", main.moment, None, big, cap=450, budget=1000)
        huge = ("search", {"query": "ferry " + "word " * 2000})  # a call that alone passes the room
        outcome, reply, exchange, counts = reader.ask(Calls([huge, "seven"]), shown, gate)
        assert (outcome, reply, counts["requests"], counts["tool_calls"]) == ("reply", "seven", 2, 1)
        assert exchange == [{"name": "[omitted]", "arguments": {},
                             "result": reader.TOO_BIG + " The tools are: " + ", ".join(gate.names()), "refused": False}]
        assert all(name in exchange[0]["result"] for name in gate.names())
        gate = reader.Gate("G", main.moment, None, big, cap=450, budget=1000)
        outcome, reply, exchange, counts = reader.ask(Calls([huge, huge]), shown, gate)
        assert (outcome, reply, counts["requests"]) == ("room used up", None, 2)
        assert prompt.count(json.dumps(exchange)) <= 1000
        assert marks.by_code({"kind": "old fact", "expected": "x"}, outcome, reply) == marks.ROOM
        gate = reader.Gate("G", main.moment, None, big, cap=450, budget=1000)

        class Heeds(Calls):  # answers once it is told that the room is used up
            def step(self, prompt_, tools, exchange):
                if exchange and exchange[-1]["result"] == reader.ROOM_UP:
                    return reader.Step(reply="seven")
                return reader.Step(name="search", arguments={"query": "ferry"})

        got = reader.ask(Heeds([]), shown, gate)
        assert got[:2] == ("reply", "seven") and got[2][-1]["result"] == reader.ROOM_UP and len(got[2]) > 1
    record = synthetic([{"A": {"mark": "right"}, "0": {"mark": marks.ROOM}}])
    flips, _, _ = reading.compare(record, "0")
    assert dict(flips["old fact"])["room arm"] == 1
    assert "no reply within the room for tool answers (arm, A)" in reading.render(record, None)


def StoreReaderFor(main):
    from hermes_lcm.mcp_reader import StoreReader

    return StoreReader(main.moment.db, main.moment.home, config=main.moment.config(), environ={})


def test_arm_0_takes_out_only_the_coverage_line_the_product_wrote():
    """Point 1: only coverage lines by the product's own pattern, in their place after the part's header, lose
    their dates; a line of the summary's body that starts with "Covers:" stays as it was."""
    part = ("[Leaf Summary (d0, node 5)]\nCovers: 2026-01-01 08:00Z to 2026-01-02 09:30Z (#1 to #4).\n"
            "Covers: cracked batteries.\nThe warranty note.\n[Expand for details: warranty]")
    assert prompt.undated(part) == part.replace("2026-01-01 08:00Z to 2026-01-02 09:30Z ", "")
    body = "[Leaf Summary (d0, node 6)]\nCovers: cracked batteries.\nCovers: 2026-01-01 08:00Z to x (#1 to #4).\nok"
    assert prompt.undated(body) == body


def imported(directory):
    """A store with one message imported a day after it was written (its trusted host time is a day before its
    import), a later one, and the turn after them."""
    db, home = directory / "store.sqlite3", directory / "home"
    home.mkdir()
    with fixture.Clock() as clock_, ExitStack() as stack:
        w = fixture.Writer(db, home, clock_, stack)
        w.say("s", "conv-x", "user", "The lighthouse key hangs by the door.", host_time=False,
              timestamp=clock_.now - 86400)
        w.say("s", "conv-x", "assistant", "Noted.")
        turn = w.say("s", "conv-x", "user", "Where is the key?")
    asof.build(db, home / asof.PAYLOADS, turn, directory / "m")
    return prompt.Moment.from_folder(directory / "m"), fixture.BASE


def test_G_finds_a_message_by_the_same_time_as_the_LCM_X_search_and_shows_its_source(tmp_path):
    """Points 2 and 4: G's export and time filter use a message's event time as the LCM-X search does (its
    trusted host time where it has one), and G shows a message's source and conversation id."""
    from hermes_lcm.mcp_reader import StoreReader

    moment, base = imported(tmp_path)
    with clock.at(moment.t_time), moment:
        records = prompt.load_export(prompt.export(moment, tmp_path / "export.jsonl"))
    store = StoreReader(moment.db, moment.home, config=moment.config(), environ={})
    written = base + 1 - 86400
    for bounds, found in (({"time_from": written - 60, "time_to": written + 60}, 1),
                          ({"time_from": base, "time_to": base + 5}, 0)):
        lcm = json.loads(reader.Gate("A", moment, store).call("lcm_grep", {"query": "lighthouse", **bounds})[0])
        plain_ = json.loads(reader.Gate("G", moment, None, records).call("search", {"query": "lighthouse", **bounds})[0])
        assert (len(lcm["results"]), plain_["total"]) == (found, found), bounds
    record = next(r for r in records if "lighthouse" in r["text"])
    assert abs(record["time"] - written) <= 1 and (record["conversation"], record["source"]) == ("conv-x", "chat")
    hit = json.loads(reader.search(records, {"query": "lighthouse"}))["hits"][0]
    assert "conversation conv-x" in hit and "source chat" in hit
    opened = json.loads(reader.read(records, {"id": record["id"]}))
    assert (opened["conversation"], opened["source"]) == ("conv-x", "chat")


def test_a_cap_smaller_than_its_own_note_is_refused_at_the_start(ran, tmp_path):
    """Point 9: a cap that cannot hold its own cut-off note stops the run before anything is built."""
    with pytest.raises(RehearsalError, match="does not hold its own cut-off note"):
        chain.chain(ran.base / "built", ran.path, tmp_path / "run", reader.ScriptedReader(RULES), marks.ScriptedJudge(),
                    cap=8)
    assert not (tmp_path / "run").exists()


def test_a_too_small_cap_or_set_aside_is_refused_and_the_advice_reaches_content(main, tmp_path):
    """Points 3 and 4: a set-aside that cannot hold one refused call is refused at the start, like a cap too small
    for its note; at the smallest cap allowed, following a cut answer's advice reaches content in A and in G."""
    with pytest.raises(RehearsalError, match="does not hold one refused call"):
        reader.Gate("G", main.moment, budget=reader.margin())
    def allowed(cap):
        try:
            reader.check_cap(cap)
        except RehearsalError:
            return False
        return True

    smallest = next(cap for cap in range(1, 4000) if allowed(cap))
    with pytest.raises(RehearsalError, match="does not hold its own cut-off note"):
        reader.Gate("G", main.moment, cap=smallest - 1)
    from hermes_lcm.mcp_reader import StoreReader

    moment, _ = long_message(tmp_path / "long")
    with clock.at(moment.t_time), moment:
        records = prompt.load_export(prompt.export(moment, tmp_path / "export.jsonl"))
    store_id = next(int(r["id"].split()[1]) for r in records if "lighthouse" in r["text"])
    store = StoreReader(moment.db, moment.home, config=moment.config(), environ={})
    for arm, tool, key in (("A", "lcm_expand", {"store_id": store_id}), ("G", "read", {"id": f"message {store_id}"})):
        gate = reader.Gate(arm, moment, store, records, cap=smallest)
        first, _ = gate.call(tool, {**key, "max_tokens": 4000})
        assert first.endswith(reader.cut_note(smallest, next(d for d in gate.definitions if d["name"] == tool)))
        page = json.loads(gate.call(tool, {**key, "max_tokens": 100})[0])  # the advice
        assert "lighthouse" in page["content"] and page["has_more"], arm
        more = json.loads(gate.call(tool, {**key, "max_tokens": 100,
                                           "content_offset": len(page["content"])})[0])
        assert more["content"] and more["content"] != page["content"], arm


def long_message(directory):
    """A store with one long message (about 6,000 tokens) before the turn."""
    db, home = directory / "store.sqlite3", directory / "home"
    home.mkdir(parents=True)
    with fixture.Clock() as clock_, ExitStack() as stack:
        w = fixture.Writer(db, home, clock_, stack)
        w.say("s", "c", "user", "The lighthouse log. " + " ".join(f"Entry {i}: the lamp was lit." for i in range(1200)))
        turn = w.say("s", "c", "user", "What does the log say?")
    asof.build(db, home / asof.PAYLOADS, turn, directory / "m")
    return prompt.Moment.from_folder(directory / "m"), turn


def test_A_answers_lose_the_reader_envelope_like_G(main):
    """Point 5: the store reader's envelope (its id and flags, about 99 tokens an answer) is in no arm's answers,
    so the room is charged alike; the product's own JSON is kept byte for byte."""
    from hermes_lcm.mcp_reader import StoreReader

    store = StoreReader(main.moment.db, main.moment.home, config=main.moment.config(), environ={})
    for raw in ("{}", '{"a": 1, "b": [2]}', "plain text", '{"error": "x"}'):
        assert reader.unwrap(store.envelope(raw, None)) == raw
    assert reader.unwrap('{"store_uuid": 1') == '{"store_uuid": 1'  # anything else is kept
    with main.moment:
        text, _ = reader.Gate("A", main.moment, store).call("lcm_describe", {"session_id": "s2"})
        enveloped, _ = store.call("lcm_describe", {"session_id": "s2"})
    assert "store_uuid" not in text and "store_uuid" in enveloped and reader.unwrap(enveloped) == text
    assert prompt.count(enveloped) - prompt.count(text) > 50


def test_an_oversized_call_to_a_missing_tool_is_a_refusal(main):
    """Point 4: a call that does not fit, to a tool the arm lacks, is counted as a refusal, with its answer's
    bytes."""
    shown = SimpleNamespace(system="s", user="u")
    gate = reader.Gate("G", main.moment, None, [], budget=200)
    outcome, _, exchange, counts = reader.ask(Calls([("lcm_grep", {"query": "x " * 2000}), "seven"]), shown, gate)
    assert outcome == "reply" and exchange[0]["refused"] and exchange[0]["result"].startswith(reader.TOO_BIG)
    assert all(name in exchange[0]["result"] for name in gate.names())
    assert (counts["refused"], counts["tool_bytes"]) == (1, len(exchange[0]["result"].encode()))


def test_a_moment_stage_1_left_out_leaves_its_cases_out_and_the_run_goes_on(stores, tmp_path):
    """Point 2: when stage 1 left the first moment out, its cases are left out under stage 1's reason and counted;
    the other moments run."""
    full = stores("handover", "batch")
    cases = cases_for(full)
    first = cases[0]["turn"]
    cases = [{**case, "holds": first + 1} if case["turn"] == first else case for case in cases]  # not before T
    path = tmp_path / "cases.jsonl"
    path.write_text("".join(json.dumps(case) + "\n" for case in cases), encoding="utf-8")
    record1 = run.asof(full.b, full.b_payloads, path, tmp_path / "built")
    assert first not in {moment["moment"] for moment in record1["moments"]} and record1["moments"]
    record = chain.chain(tmp_path / "built", path, tmp_path / "run", reader.ScriptedReader(RULES),
                         marks.ScriptedJudge())
    reasons = [row.get("reason") for row in record["cases"]]
    assert record["complete"] and [r for c, r in zip(cases, reasons) if c["turn"] == first] == [
        "the answer's message is not before the turn"] * sum(c["turn"] == first for c in cases)
    assert any(row["arms"] for row in record["cases"])
    assert "the answer's message is not before the turn" in chain.reading(tmp_path / "run")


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
            assert call["function"]["arguments"] in text[f"message {store_id}"] and call["id"] in text[
                f"message {store_id}"]
    answered = check_rows(main.moment.db, "SELECT store_id, tool_call_id FROM messages WHERE tool_call_id != ''")
    assert answered and all(f"(answers the call {call})" in text[f"message {i}"] for i, call in answered)
    sources = check_rows(main.moment.db, "SELECT node_id, source_type, source_ids FROM summary_nodes")
    assert all(f"sources: {kind} {ids}" in text[f"summary {n}"] for n, kind, ids in sources)
    times = [r["time"] for r in records if r["time"] is not None]
    assert times == sorted(times, reverse=True)
    assert check.contains(tmp_path / "export.jsonl", list(fixture.MARKERS.values())) == set()
    monkeypatch.setattr(prompt.shutil, "disk_usage", lambda path: SimpleNamespace(free=10))
    with main.moment, pytest.raises(RehearsalError, match="free disk"):
        prompt.export(main.moment, tmp_path / "second.jsonl")
    assert not (tmp_path / "second.jsonl").exists()


def test_G_changes_only_the_text_the_product_wrote(main):
    """C2: only the fixed hint of a summary and the fixed line of a stub the product wrote (a stored content that
    the product's own test takes for a stub) change for G; text a person or the agent wrote stays as it was, also
    when it holds lcm_expand, Expand for details, or a whole stub among other words."""
    stub = ('[Externalized tool output: tool=web_fetch; tool_call_id=c1; chars=9; bytes=9; '
            'read it with lcm_expand(externalized_ref="r1.json"); ref=r1.json]')
    assert prompt.plain(stub) == stub.replace('read it with lcm_expand(externalized_ref="r1.json")',
                                              'read with id "saved r1.json"')
    for written in ('run lcm_expand(externalized_ref="abc") and [Expand for details: mine]',
                    f"I saw this earlier: {stub}", f"{stub} and then {stub}"):
        assert prompt.plain(written) == written
    assert prompt.line(("user", f"I saw this earlier: {stub}", None, None), search=True) == \
        f"user: I saw this earlier: {stub}"
    assert prompt.line(("tool", stub, None, "web_fetch"), search=True) == f"tool result (web_fetch): {prompt.plain(stub)}"
    full, shown = prompts(main.moment, main.case)
    a_tail, g_tail = full.texts, full.plain
    assert len(a_tail) == len(g_tail) and any(a != g for a, g in zip(a_tail, g_tail))
    assert all(a == g or ("lcm_expand(" in a and "lcm_expand(" not in g) for a, g in zip(a_tail, g_tail))
    with main.moment:
        for node_id in main.moment.frontier():
            hint = f"\n[Expand for details: {main.moment.node(node_id).expand_hint}]"
            assert main.moment.part(node_id, "A").endswith(hint)
            assert main.moment.part(node_id, "G") == main.moment.part(node_id, "A")[:-len(hint)]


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
    rows, key = marks.sheet(replies, cases, marked, "a private key")
    again, key2 = marks.sheet(replies, cases, marked, "a private key")
    assert len(rows) == 3 and sorted((v["case"], v["arm"]) for v in key.values()) == \
        sorted((v["case"], v["arm"]) for v in key2.values())
    assert not set(key) & set(key2)  # ids are random, not drawn from the public seed
    drawn = {tuple(sorted((v["case"], v["arm"]) for v in marks.sheet(replies, cases, marked, k)[1].values()))
             for k in ("one key", "another key", "a third key", 20261218)}
    assert len(drawn) > 1  # which replies go to the person follows the run's key


def test_the_draw_for_the_person_follows_the_private_key_not_a_public_seed(ran):
    """D2: the public record says only how many replies were drawn; which ones follows the run's private key."""
    import random as random_

    key = json.loads((ran.out / chain.PRIVATE / "person-key.json").read_text())
    drawn = sorted((v["case"], v["arm"]) for v in key.values())
    held = json.loads((ran.out / chain.PRIVATE / chain.STATE).read_text())["key"]
    eligible = sorted((row["case"], arm) for row in ran.record["cases"] for arm, v in row["arms"].items()
                      if v.get("outcome") == "reply")  # only replies: no limit, no failure
    assert any(v.get("outcome") == "call limit" for row in ran.record["cases"] for v in row["arms"].values())
    rows = [json.loads(line) for line in (ran.out / chain.PRIVATE / "person-sheet.jsonl").read_text().splitlines()]
    assert all(isinstance(row["reply"], str) for row in rows)
    assert len(drawn) == ran.record["drawn_for_person"] == math.ceil(len(eligible) / 10) and len(held) == 32
    assert drawn == sorted(random_.Random(held).sample(eligible, len(drawn)))
    assert "key" not in (ran.out / chain.PUBLIC).read_text() and held not in (ran.out / chain.PUBLIC).read_text()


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
    assert dict(flips["old fact"]) == {"paired": 2, "to arm": 1, "to A": 1, "limit A": 0, "limit arm": 1,
                                       "room A": 0, "room arm": 0}


def test_two_runs_of_A_are_compared_only_where_both_replied():
    """D1: the two runs of A are compared only where both gave a reply; a run that failed or ended at a limit of
    calls or of room takes the case out of that line, counted apart; with no such case, no share."""
    right, wrong, failed = {"mark": "right"}, {"mark": "wrong"}, {"mark": marks.FAILED, "outcome": "timeout"}
    limit, room_ = {"mark": marks.LIMIT, "outcome": "call limit"}, {"mark": marks.ROOM, "outcome": "room used up"}
    text = reading.render(synthetic([{"A": right, "A2": failed}, {"A": failed, "A2": right}, {"A": right, "A2": wrong},
                                     {"A": right, "A2": right}, {"A": right, "A2": limit}, {"A": room_, "A2": right}]),
                          None)
    unmarked = {"outcome": "reply", "reason": chain.NO_MARK}  # a reply the judge gave no valid mark
    text = reading.render(synthetic([{"A": right, "A2": failed}, {"A": failed, "A2": right}, {"A": right, "A2": wrong},
                                     {"A": right, "A2": right}, {"A": right, "A2": limit}, {"A": room_, "A2": right},
                                     {"A": right, "A2": unmarked}, {"A": right, "A2": {"reason": prompt.OVER}}]),
                          None)
    assert ("The two runs of A: 1 of 2 cases where both replied carry different marks; 5 cases left out because a run "
            "failed, ended at a limit or has no valid mark.") in text
    text = reading.render(synthetic([{"A": right, "A2": failed}, {"A": limit, "A2": limit}]), None)
    assert "The two runs of A: no case where both replied; 2 cases left out" in text and " of 0 " not in text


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


@pytest.mark.parametrize("expected, stale", [("", ""), (" \t", " \t"), ("", "old pier")])
@pytest.mark.parametrize("reply, mark", [
    ("The pier is blue.", "wrong"), ("", "broken reply"), (" \t", "broken reply"),
    ("I don't know because the notes do not name a pier.", "does not know, with a reason"),
    ("I don't know", "refuses without a reason"), ("I don't know because ", "refuses without a reason"),
    ("old pier", "stale"),
])
def test_chain_never_matches_an_empty_expected_answer(main, tmp_path, expected, stale, reply, mark):
    case = {"turn": main.turn, "question": "Which unknown pier?", "expected": expected,
            "stale": stale, "holds": None, "kind": "no answer"}
    assert marks.by_code(case, "reply", reply) is None
    path = tmp_path / "cases.jsonl"
    path.write_text(json.dumps(case) + "\n", encoding="utf-8")
    run.asof(main.b, main.b_payloads, path, tmp_path / "built")
    route = reader.ScriptedReader([{"question": case["question"], "steps": [{"reply": reply}]}])
    record = chain.chain(tmp_path / "built", path, tmp_path / "run", route, marks.ScriptedJudge())
    if reply == "old pier" and not stale.strip():
        mark = "wrong"
    got = marks_of(record)
    assert record["complete"]
    assert {got[0, arm] for arm in prompt.ARMS if arm != "X"} == {(mark, "judge", None)}
    assert marks.good("no answer", mark) == (mark == "does not know, with a reason")


@pytest.mark.parametrize("stale", ["", " \t"])
def test_scripted_judge_does_not_match_an_empty_stale_answer(stale):
    item = {"expected": "blue pier", "stale": stale, "marks": list(marks.MARKS)}
    judge = marks.ScriptedJudge()
    assert judge.mark({**item, "reply": "The \tblue pier is open."}) == "right"
    assert judge.mark({**item, "reply": "The \tred pier is open."}) == "wrong"


@pytest.mark.parametrize("separator", ["\u2028", "\u0085"], ids=["U2028", "U0085"])
def test_case_file_splits_only_on_physical_newlines(main, tmp_path, separator):
    from hashlib import sha256

    cases = [{"turn": main.turn, "question": f"Which{separator}pier?", "expected": "blue pier",
              "holds": 2, "kind": "old fact"},
             {"turn": main.turn, "question": "Which other pier?", "expected": "red pier",
              "holds": 2, "kind": "old fact"}]
    data = ("\r\n".join(json.dumps(case, ensure_ascii=False) for case in cases) + "\r\n").encode("utf-8")
    path = tmp_path / "cases.jsonl"
    path.write_bytes(data)
    assert run.read_cases(path) == cases
    stage1 = run.asof(main.b, main.b_payloads, path, tmp_path / "built")
    rules = [{"question": case["question"], "steps": [{"reply": case["expected"]}]} for case in cases]
    stage2 = chain.chain(tmp_path / "built", path, tmp_path / "run", reader.ScriptedReader(rules),
                         marks.ScriptedJudge())
    assert stage1["cases_sha256"] == stage2["cases_sha256"] == sha256(data).hexdigest()
    assert stage2["complete"] and len(stage1["cases"]) == len(stage2["cases"]) == 2
    assert {value for (i, arm), value in marks_of(stage2).items() if arm != "X"} == {("right", "code", None)}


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
    answered = sum(1 for row in rows for v in row["arms"].values() if v.get("outcome") == "reply")
    assert ran.record["complete"] and ran.record["drawn_for_person"] == math.ceil(answered / 10)
    text = chain.reading(ran.out)
    assert "| N | the run failed (route error) | 1 |" in text and "| N | old fact | 1 | 0 | 0 | 0, 0 |" in text


def test_private_files_and_the_public_allowlist(ran):
    private = ran.out / chain.PRIVATE
    assert stat.S_IMODE(private.stat().st_mode) == 0o700
    assert {path.name for path in private.iterdir()} >= {"cases", "judge-input.jsonl", "judged.json",
                                                         "judge-key.json", "person-sheet.jsonl", "person-key.json",
                                                         "state.json", "tools.json"}
    files = [path for path in private.rglob("*") if path.is_file()]
    assert len(files) > 10 and all(stat.S_IMODE(path.stat().st_mode) == 0o600 for path in files)
    assert stat.S_IMODE((private / chain.CASES).stat().st_mode) == 0o700 and not list(private.rglob("*.new"))
    assert stat.S_IMODE((ran.out / chain.PUBLIC).stat().st_mode) == 0o644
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
    replies = {(i, arm): line["reply"] for i, result in case_files(ran.out).items()
               for arm, line in result["arms"].items()}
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
    found = chain.person(ran.out, filled, json.loads((ran.out / chain.PUBLIC).read_text()))
    counted = [row for row in rows if key[row["id"]]["mark"] not in (marks.LIMIT, None)]
    assert sum(compared for compared, _ in found.values()) == len(counted)
    assert "Person against" in chain.reading(ran.out, filled)


def test_reading_prints_no_verdict_and_no_size(ran):
    text = chain.reading(ran.out)
    assert "| 0 | old fact | 2 | 0 | 1 |" in text and "The two runs of A: 0 of 4 cases where both replied" in text
    assert not [word for word in reading.WORDS if word in text.lower()]
    assert [word for word in reading.WORDS if word in (text + " This arm wins.").lower()] == ["wins"]


def test_no_word_from_after_T_in_any_prompt_or_tool_answer(ran):
    words = list(fixture.MARKERS.values())
    files = [*sorted((ran.out / chain.PRIVATE / chain.CASES).iterdir()), ran.out / chain.PRIVATE / "judge-input.jsonl"]
    assert len(files) == len(ran.cases) + 1 and all(check.contains(path, words) == set() for path in files)
    answers_ = [entry["result"] for result in case_files(ran.out).values() for line in result["arms"].values()
                for entry in line.get("exchange", [])]
    assert any("Ferry note" in answer for answer in answers_)  # the tools did answer from the store
    assert all(line["prompt"]["user"] for result in case_files(ran.out).values() for line in result["arms"].values()
               if "prompt" in line)


def case_files(out):
    folder = Path(out) / chain.PRIVATE / chain.CASES
    return {int(path.stem.split("-")[1]): json.loads(path.read_text()) for path in folder.glob("case-*.json")}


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

    def fingerprint(self):
        return "clocks"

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
    route, now = Clocks(), 1800014400.0  # January 15, 2027, noon UTC
    with clock.clocks(lambda: now):
        chain.chain(ran.base / "built", ran.path, tmp_path / "run", route, marks.ScriptedJudge())
    assert built and all(t == now for t, now in built)
    assert route.seen and all(seen == now for pair in route.seen for seen in pair)  # the real clocks
    assert all(t != now for t, _ in built)


def test_a_stopped_run_continues_where_it_stopped(ran, tmp_path, monkeypatch):
    """B1: a case's results are written once, whole, when all its arms are settled; continuing keeps a case with
    its file and does every other case again from the start; continuing a finished run changes nothing."""
    ask, calls = reader.ask, []

    def stopping(*args, **kwargs):
        calls.append(1)
        if len(calls) == 8:
            raise KeyboardInterrupt
        return ask(*args, **kwargs)

    out = tmp_path / "run"
    monkeypatch.setattr(reader, "ask", stopping)
    with pytest.raises(KeyboardInterrupt):
        chain.chain(ran.base / "built", ran.path, out, reader.ScriptedReader(RULES), marks.ScriptedJudge())
    kept = case_files(out)
    assert set(kept) == {0} and not (out / chain.PUBLIC).exists()  # case 0 settled; the case cut off left nothing
    cases = out / chain.PRIVATE / chain.CASES
    (cases / "case-4.json.new").write_text('{"row": {}, "arm', encoding="utf-8")  # a write cut by a kill
    monkeypatch.setattr(reader, "ask", lambda *a, **k: (calls.append(2), ask(*a, **k))[1])
    record = chain.chain(ran.base / "built", ran.path, out, reader.ScriptedReader(RULES), marks.ScriptedJudge())
    total = sum(1 for row in ran.record["cases"] for v in row["arms"].values() if "outcome" in v)
    settled = sum(1 for line in kept[0]["arms"].values() if "exchange" in line)
    control = len(record["control"])  # R9.1: the control case once for each arm, after every case is settled
    assert settled == 6 and control == 6 and calls.count(2) == total - settled + control and record["complete"]
    assert marks_of(record) == marks_of(ran.record) and case_files(out)[0] == kept[0]
    before = {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in out.rglob("*") if path.is_file()}
    tools = json.loads((out / chain.PRIVATE / "tools.json").read_text())
    assert set(tools) == set(prompt.ARMS) and all(tools.values())
    again = chain.chain(ran.base / "built", ran.path, out, reader.ScriptedReader(RULES), marks.ScriptedJudge())
    after = {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in out.rglob("*") if path.is_file()}
    assert again == record and after == before and calls.count(2) == total - settled + control


def test_the_run_folder_appears_with_its_state_and_lost_records_are_built_again(ran, tmp_path, monkeypatch):
    """Point 8: a kill before the state leaves no folder the same command refuses; tool definitions and the judge's
    input are written whole before they are used, and a continued run builds them again when they are missing."""
    out = tmp_path / "run"
    write = chain.write

    def killed(path, value):
        if Path(path).name == chain.STATE:
            raise KeyboardInterrupt
        return write(path, value)

    monkeypatch.setattr(chain, "write", killed)
    with pytest.raises(KeyboardInterrupt):
        chain.chain(ran.base / "built", ran.path, out, reader.ScriptedReader(RULES), marks.ScriptedJudge())
    assert not out.exists()
    monkeypatch.setattr(chain, "write", write)
    seen, judge = [], marks.ScriptedJudge()
    mark = judge.mark

    def reads(item):  # the judge's input is on disk, whole, before the judge reads an item
        held = [json.loads(line) for line in (out / chain.PRIVATE / "judge-input.jsonl").read_text().splitlines()]
        seen.append(item["id"] in {entry["id"] for entry in held})
        return mark(item)

    monkeypatch.setattr(judge, "mark", reads)
    record = chain.chain(ran.base / "built", ran.path, out, reader.ScriptedReader(RULES), judge)
    assert record["complete"] and seen and all(seen) and marks_of(record) == marks_of(ran.record)
    private = out / chain.PRIVATE
    tools, given = (private / "tools.json").read_text(), (private / "judge-input.jsonl").read_text()
    for name in ("tools.json", "judge-input.jsonl", "judge-key.json"):
        (private / name).rename(tmp_path / name)
    again = chain.chain(ran.base / "built", ran.path, out, reader.ScriptedReader(RULES), marks.ScriptedJudge())
    assert again == record and (private / "tools.json").read_text() == tools
    assert (private / "judge-input.jsonl").read_text() == given and (private / "judge-key.json").exists()


def test_an_export_without_its_hash_is_built_again(ran, tmp_path, monkeypatch):
    """B1: a moment's export is written whole with its hash beside it; a cut or unhashed export is built again."""
    out = tmp_path / "run"
    chain.chain(ran.base / "built", ran.path, out, reader.ScriptedReader(RULES), marks.ScriptedJudge())
    exports = sorted((out / chain.PRIVATE).glob("export-*.jsonl"))
    assert len(exports) == 2 and all(prompt.kept_export(path) == path for path in exports)
    good = exports[0].read_bytes()
    exports[0].write_bytes(good[: len(good) // 2])
    assert prompt.kept_export(exports[0]) is None
    hashed = exports[1].with_name(exports[1].name + ".sha256")
    hashed.rename(tmp_path / "away")
    assert prompt.kept_export(exports[1]) is None
    built, export = [], prompt.export
    monkeypatch.setattr(prompt, "export", lambda moment, path: (built.append(Path(path).name), export(moment, path))[1])
    for path in (out / chain.PRIVATE / chain.CASES).glob("case-*.json"):
        path.rename(tmp_path / path.name)  # every case to do again
    chain.chain(ran.base / "built", ran.path, out, reader.ScriptedReader(RULES), marks.ScriptedJudge())
    assert sorted(built) == [p.name for p in exports] and exports[0].read_bytes() == good


@pytest.mark.parametrize("change, words", [
    ({"window": 100_000}, "window"), ({"answers": 30_000}, "room for tool answers"), ({"reserve": 10_000}, "reserve"),
    ({"cap": 4_000}, "cap on one tool answer"), ({"step_seconds": 60}, "time limit of a step"),
    ({"route": "other rules"}, "reader route's script or model"), ({"counter": "exact"}, "token counter"),
    ({"judge": "other"}, "judge route's script or model"), ({"built": "changed"}, "stage 1 build")])
def test_a_continued_run_is_bound_to_everything_that_can_change_an_answer(ran, tmp_path, monkeypatch, change, words):
    """B2: the run's state binds the case file, the routes and their fingerprints, the counter, the window, the
    reserve, the set-aside, the cap and the time limit; any difference stops the run and says which."""
    out = tmp_path / "run"
    chain.chain(ran.base / "built", ran.path, out, reader.ScriptedReader(RULES), marks.ScriptedJudge())
    assert re.fullmatch("[0-9a-f]{40}", chain.load(out / chain.PRIVATE / chain.STATE).get("checkout_commit", ""))
    change = dict(change)
    route = reader.ScriptedReader(RULES[:-1] if change.pop("route", None) else RULES)
    if change.pop("counter", None):
        monkeypatch.setattr(chain, "counter", lambda: "exact")
    if change.pop("judge", None):
        monkeypatch.setattr(marks.ScriptedJudge, "fingerprint", lambda self: "another judge")
    if change.pop("built", None):
        read_bytes = Path.read_bytes
        monkeypatch.setattr(Path, "read_bytes", lambda path: read_bytes(path) +
                            (b" " if path.name == run.RECORD_NAME else b""))
    with pytest.raises(RehearsalError, match=f"another {re.escape(words)}$"):
        chain.chain(ran.base / "built", ran.path, out, route, marks.ScriptedJudge(), **change)


class Slow(reader.Route):
    """A route whose step waits until it is cancelled (or, if ``deaf``, ignores the cancel)."""
    name = "scripted"

    def __init__(self, deaf=False, wait=5.0):
        import threading

        self.deaf, self.wait, self.stop, self.ended, self.cancelled = deaf, wait, threading.Event(), [], 0

    def fingerprint(self):
        return "slow"

    def cancel(self):
        self.cancelled += 1
        if not self.deaf:
            self.stop.set()

    def step(self, prompt_, tools, exchange):
        self.stop.wait(self.wait)
        self.ended.append(time.monotonic())
        return reader.Step(reply="late", usage={"input_tokens": 11})


def test_a_step_over_its_time_limit_is_cancelled_and_waited_for(main, monkeypatch):
    """B3: the harness cancels a step over its limit and waits for it to end before anything else runs at T; a
    route that does not end within the grace time stops the run."""
    shown = SimpleNamespace(system="s", user="u")
    route = Slow()
    got = reader.ask(route, shown, reader.Gate("A", main.moment), step_seconds=0.1, grace=2.0)
    done = time.monotonic()
    assert got[0] == "timeout" and route.cancelled == 1 and route.ended and route.ended[0] <= done
    assert got[3]["input_tokens"] == 11  # what the cancelled request cost is counted (D3)
    deaf = Slow(deaf=True, wait=1.0)
    with pytest.raises(reader.Stuck):
        reader.ask(deaf, shown, reader.Gate("A", main.moment), step_seconds=0.1, grace=0.2)
    assert deaf.cancelled == 1
    deaf.stop.wait(1.5)


def test_a_route_that_does_not_end_stops_the_run_and_the_same_command_continues(ran, tmp_path, monkeypatch):
    """B3 in the chain: the failure is recorded, the run stops, and running it again continues."""
    monkeypatch.setattr(reader, "GRACE", 0.2)
    out = tmp_path / "run"
    deaf = Slow(deaf=True, wait=1.0)
    with pytest.raises(RehearsalError, match="did not end"):
        chain.chain(ran.base / "built", ran.path, out, deaf, marks.ScriptedJudge(), step_seconds=0.1)
    assert json.loads((out / chain.PRIVATE / "stopped.json").read_text())["case"] == 0 and not case_files(out)
    time.sleep(1.0)
    quick = Slow(wait=0.0)
    record = chain.chain(ran.base / "built", ran.path, out, quick, marks.ScriptedJudge(), step_seconds=0.1)
    assert record["complete"] and quick.ended


def test_a_reentered_clock_leaves_every_connection_usable(tmp_path):
    """B4: a connection opened at one moment still reads that moment's SQL clock after the clock is left and
    entered again."""
    from datetime import datetime, timezone

    one, two = datetime(2025, 3, 1, tzinfo=timezone.utc).timestamp(), datetime(2025, 9, 1, tzinfo=timezone.utc).timestamp()
    with clock.at(one):
        first = sqlite3.connect(":memory:")
    with clock.at(two):
        second = sqlite3.connect(":memory:")
        assert first.execute("SELECT date('now')").fetchone()[0] == "2025-03-01"
    assert first.execute("SELECT date('now')").fetchone()[0] == "2025-03-01"
    assert second.execute("SELECT date('now')").fetchone()[0] == "2025-09-01"
    first.close()
    second.close()


def test_a_failed_request_is_counted_with_its_tokens(main):
    """D3: every request is counted, a failed one too, with the tokens the route reports for it."""
    class Failing(Calls):
        def step(self, prompt_, tools, exchange):
            if exchange:
                error = RuntimeError("route down")
                error.usage = {"input_tokens": 40, "output_tokens": 2}
                raise error
            return reader.Step(name="lcm_describe", arguments={}, usage={"input_tokens": 7})

    shown = SimpleNamespace(system="s", user="u")
    gate = reader.Gate("A", main.moment, StoreReaderFor(main))
    outcome, _, _, counts = reader.ask(Failing([]), shown, gate)
    assert outcome == "route error" and counts["requests"] == 2
    assert (counts["input_tokens"], counts["output_tokens"]) == (47, 2) and gate.log[-1]["input_tokens"] == 40
    got = reader.ask(Calls([reader.Step(reply=None, usage={"input_tokens": 9})]), shown, reader.Gate("A", main.moment))
    assert got[0] == "bad reply" and got[3]["input_tokens"] == 9


def test_blind_ids_do_not_follow_a_seeded_generator(ran, tmp_path):
    """D5: with Python's generator seeded the same and every input the same, two runs draw other ids."""
    import random as random_

    keys = []
    for name in ("one", "two"):
        random_.seed(7)
        chain.chain(ran.base / "built", ran.path, tmp_path / name, reader.ScriptedReader(RULES), marks.ScriptedJudge())
        keys.append({kind: set(json.loads((tmp_path / name / chain.PRIVATE / f"{kind}-key.json").read_text()))
                     for kind in ("judge", "person")})
    assert keys[0]["judge"] and not keys[0]["judge"] & keys[1]["judge"]
    assert keys[0]["person"] and not keys[0]["person"] & keys[1]["person"]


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


@pytest.mark.parametrize("arm", ["A", "G"])
@pytest.mark.parametrize("name", ["lcm_grep", "😀" * 64])
def test_refusal_fits_the_smallest_accepted_room(main, arm, name):
    budget = reader.margin() + 1
    gate = reader.Gate(arm, main.moment, budget=budget)
    shown = SimpleNamespace(system="s", user="u")
    outcome, reply, exchange, _ = reader.ask(Calls([(name, {"query": "x " * 4000}), "answer"]), shown, gate)
    assert outcome == "reply" and reply == "answer"
    assert prompt.count(json.dumps(exchange[0])) <= budget
    assert all(tool in exchange[0]["result"] for tool in gate.names())


def test_casefold_hit_uses_original_offsets():
    record = {"id": "message 1", "time": 1, "session": "s", "text": "ß" * 400 + "needle" + "x" * 500}
    result = json.loads(reader.search([record], {"query": "NEEDLE"}))
    assert result["total"] == 1 and "needle" in result["hits"][0]


@pytest.mark.parametrize("stored", [False, True])
def test_only_the_product_coverage_line_is_undated(tmp_path, stored):
    moment, node = dated_store(tmp_path)
    coverage = "Covers: 2027-01-15 08:00Z to 2027-01-15 08:00Z (#1 to #4)."
    body = coverage + "\nFerry notes."
    with closing(sqlite3.connect(moment.db)) as conn:
        conn.execute("UPDATE summary_nodes SET summary = ? WHERE node_id = ?",
                     ((coverage + "\n" if stored else "Body first.\n") + body, node))
        conn.commit()
    with moment:
        text = moment.part(node, "0")
        assert body in text and text.splitlines()[1] == "Covers: (#1 to #4)."


@pytest.mark.parametrize("opened", [False, True])
def test_time_unknown_is_not_dated_coverage(main, monkeypatch, opened):
    part = prompt.Moment.part
    with main.moment:
        leaves = set(main.moment.opened(main.moment.frontier())) - set(main.moment.frontier())
    def unknown(self, n, form="A"):
        text = part(self, n, form)
        if form == "A" and (not opened or n in leaves):
            text = re.sub(r"Covers: [^\n]* (\(#\d+ to #\d+\)\.)", r"Covers: time unknown \1", text)
        return text
    monkeypatch.setattr(prompt.Moment, "part", unknown)
    # Avoid changing the assembler verification: use its already selected frontier.
    monkeypatch.setattr(prompt.Moment, "assembled", lambda self, budget: (self.frontier(), ""))
    if opened:
        found, _ = prompts(main.moment, main.case)
        assert found.refused["N"] == prompt.OPENED_UNDATED
    else:
        with pytest.raises(prompt.Refused, match=prompt.UNDATED):
            prompts(main.moment, main.case)


def test_interleaved_tail_results_keep_their_own_calls(tmp_path):
    db, home = tmp_path / "store.sqlite3", tmp_path / "home"
    home.mkdir()
    with fixture.Clock() as c, ExitStack() as stack:
        w = fixture.Writer(db, home, c, stack)
        for call in ("a", "b"):
            w.say("s", "c", "assistant", "call " + call, tool_calls=[
                {"id": call, "type": "function", "function": {"name": "f", "arguments": "{}"}}])
        for call in ("b", "a"):
            w.say("s", "c", "tool", "result " + call, tool_call_id=call, tool_name="f")
        turn = w.say("s", "c", "user", "Question?")
    asof.build(db, home / asof.PAYLOADS, turn, tmp_path / "built")
    moment = prompt.Moment.from_folder(tmp_path / "built")
    with moment:
        rows = moment.tail_rows()
        tools = tools_of(moment)
        original = prompt.fit_tail
        # Drive the actual evidence path with a room fitting exactly call b and both results.
        from unittest.mock import patch
        room = sum(prompt.count(text + "\n\n") for _, text in rows[1:])
        with patch.object(prompt, "fit_tail", lambda rows, _, *a, **k: original(rows, room, *a, **k)):
            found = prompt.evidence(moment, {"question": "Question?"}, tools)
        assert found.tail == [rows[1][0], rows[2][0]]
        assert original(rows, 10 ** 6) == rows


def test_run_counter_survives_late_encoder_adoption(ran, tmp_path, monkeypatch):
    from hermes_lcm import engine, tokens
    tokens._count_tokens_cached.cache_clear()
    monkeypatch.setattr(tokens, "_encoder_ready", False)
    monkeypatch.setattr(tokens, "_encoder", None)
    monkeypatch.setattr(tokens, "_encoder_thread", SimpleNamespace(join=lambda **kw: None))
    monkeypatch.setattr(tokens, "_get_encoder", lambda: tokens._encoder)
    before, after = [], []
    settle = chain.settle
    def adopt(*args, **kwargs):
        before.append((prompt.count("sample text"), engine.count_tokens("sample text")))
        monkeypatch.setattr(tokens, "_encoder", SimpleNamespace(encode=lambda text, **kw: list(text)))
        monkeypatch.setattr(tokens, "_encoder_ready", True)
        tokens._count_tokens_cached.cache_clear()
        after.append((prompt.count("sample text"), engine.count_tokens("sample text")))
        return settle(*args, **kwargs)
    monkeypatch.setattr(chain, "settle", adopt)
    try:
        record = chain.chain(ran.base / "built", ran.path, tmp_path / "run", reader.ScriptedReader(RULES),
                             marks.ScriptedJudge())
        assert record["counter"] == "estimate" and before == after
        assert all(pair == before[0] for pair in before)
    finally:
        tokens._count_tokens_cached.cache_clear()


@pytest.mark.parametrize("stage", ["asof", "chain"])
def test_cases_are_parsed_and_hashed_from_one_snapshot(ran, tmp_path, monkeypatch, stage):
    import hashlib
    path = tmp_path / "cases.jsonl"
    original = ran.path.read_bytes()
    replacement = original.replace(b"Which ferry leaves first?", b"Which other ferry leaves first?")
    path.write_bytes(original)
    read_bytes, open_ = Path.read_bytes, Path.open
    seen = []
    # Both the old text reader and the fixed byte reader see the replacement immediately after reading.
    class Snapshot:
        def __enter__(self):
            import io
            return io.StringIO(original.decode())
        def __exit__(self, *exc):
            path.write_bytes(replacement)
    def opening(self, *args, **kwargs):
        if self == path and (args[0] if args else kwargs.get("mode", "r")) == "r" and not seen:
            seen.append(1)
            return Snapshot()
        return open_(self, *args, **kwargs)
    def reading_bytes(self):
        data = read_bytes(self)
        if self == path and not seen:
            seen.append(1)
            path.write_bytes(replacement)
        return data
    monkeypatch.setattr(Path, "open", opening)
    monkeypatch.setattr(Path, "read_bytes", reading_bytes)
    if stage == "asof":
        record = run.asof(ran.base / "built" / f"moment-{ran.cases[0]['turn']}" / asof.STORE,
                          ran.base / "built" / f"moment-{ran.cases[0]['turn']}" / asof.HOME / asof.PAYLOADS,
                          path, tmp_path / "built")
    else:
        record = chain.chain(ran.base / "built", path, tmp_path / "run", reader.ScriptedReader(RULES),
                             marks.ScriptedJudge())
    assert seen and record["cases_sha256"] == hashlib.sha256(original).hexdigest()


@pytest.mark.parametrize("seconds", [float("inf"), float("nan"), 0, -1, 1e30])
def test_invalid_step_limit_leaves_no_run(ran, tmp_path, seconds):
    out = tmp_path / "run"
    with pytest.raises(RehearsalError, match="time limit"):
        chain.chain(ran.base / "built", ran.path, out, reader.ScriptedReader(RULES), marks.ScriptedJudge(),
                    step_seconds=seconds)
    assert not out.exists()


def test_stage2_readme_examples_run(ran, tmp_path):
    import shlex
    readme = Path(run.__file__).with_name("README.md").read_text()
    commands = readme.split("### Commands (stage 2)")[1].split("```bash\n")[1].split("```")[0].replace("\\\n", "")
    home = tmp_path / "home"
    home.mkdir()
    script = tmp_path / "rules.json"
    script.write_text(json.dumps(RULES))
    env = {**os.environ, "SCRATCH": str(tmp_path), "HOME": str(home), "HERMES_HOME": str(home),
           "OUT": str(ran.base / "built"), "CASES": str(ran.path), "RUN": str(tmp_path / "run"),
           "RULES": str(script)}
    for i, line in enumerate(commands.strip().splitlines()):
        process_home = tmp_path / f"process-{i}"
        process_home.mkdir()
        env.update(SCRATCH=str(process_home), HOME=str(process_home), HERMES_HOME=str(process_home))
        line = line.replace("python -B", shlex.quote(sys.executable) + " -B")
        done = subprocess.run(["/bin/bash", "-c", line], cwd=REPO, env=env, capture_output=True, text=True, timeout=120)
        assert done.returncode == 0, done.stderr


@pytest.mark.parametrize("separator", ["\u2028", "\u0085"], ids=["U2028", "U0085"])
def test_unicode_line_files_survive_kill_and_resume(main, tmp_path, separator):
    case = {"turn": main.turn, "question": f"Which{separator}pier?", "expected": "blue pier",
            "holds": 2, "kind": "old fact"}
    path, built, out = tmp_path / "cases.jsonl", tmp_path / "built", tmp_path / "run"
    path.write_text(json.dumps(case, ensure_ascii=False) + "\n", encoding="utf-8")
    run.asof(main.b, main.b_payloads, path, built)
    reply = f"The{separator}blue pier is open."
    route = reader.ScriptedReader([{"question": case["question"], "steps": [{"reply": reply}]}])
    import signal
    home = tmp_path / "process-home"
    home.mkdir()
    env = {**os.environ, "HOME": str(home), "HERMES_HOME": str(home)}
    rules = tmp_path / "rules.json"
    rules.write_text(json.dumps([{ "question": case["question"], "steps": [{"reply": reply}]}]))
    code = ("import os, signal, sys\nfrom pathlib import Path\n"
            "from bench.instruments.memory_experiment import marks, run\n"
            "original = marks.ScriptedJudge.mark\n"
            "def killed(self, item):\n"
            "    marker = Path(sys.argv[1])\n"
            "    if not marker.exists():\n"
            "        marker.write_text('killed once')\n"
            "        os.kill(os.getpid(), signal.SIGKILL)\n"
            "    return original(self, item)\n"
            "marks.ScriptedJudge.mark = killed\n"
            "sys.exit(run.main(sys.argv[2:]))\n")
    command = [sys.executable, "-B", "-c", code, str(tmp_path / "killed"), "chain", "--built", str(built),
               "--cases", str(path), "--out", str(out), "--reader", "scripted", "--reader-script", str(rules),
               "--judge", "scripted"]
    killed = subprocess.run(command, cwd=REPO, env=env, capture_output=True, text=True, timeout=120)
    assert killed.returncode == -signal.SIGKILL, killed.stderr
    resumed = subprocess.run(command, cwd=REPO, env=env, capture_output=True, text=True, timeout=120)
    assert resumed.returncode == 0, resumed.stderr
    record = chain.load(out / chain.PUBLIC)
    judge = marks.ScriptedJudge()
    private = out / chain.PRIVATE
    with (private / "judge-input.jsonl").open() as stream:
        items = [json.loads(line) for line in stream]
    with (private / "person-sheet.jsonl").open() as stream:
        sheet = [json.loads(line) for line in stream]
    assert items and all(item["question"] == case["question"] and item["reply"] == reply for item in items)
    assert record["drawn_for_person"] == len(sheet) == 1
    assert sheet[0]["question"] == case["question"] and sheet[0]["reply"] == reply
    for row in sheet:
        row["person"] = "right"
    filled = tmp_path / "filled.jsonl"
    with filled.open("w") as stream:
        marks.write_lines(stream, sheet)
    assert chain.person(out, filled, json.loads((out / chain.PUBLIC).read_text())) == {"judge": (1, 0)}
    assert chain.chain(built, path, out, route, judge) == record


@pytest.mark.parametrize("expected, stale, reply, wanted", [
    ("café", "", "The cafe\u0301 is open", "right"),
    ("", "café", "The cafe\u0301 is open", "stale"),
    ("", "", "The cafe\u0301 is open", "wrong"),
])
def test_scripted_judge_normalizes_both_answers(expected, stale, reply, wanted):
    assert marks.ScriptedJudge().mark({"expected": expected, "stale": stale, "reply": reply,
                                       "marks": list(marks.MARKS)}) == wanted


def test_tail_renders_call_ids_in_every_arm(tmp_path):
    db, home = tmp_path / "store.sqlite3", tmp_path / "home"
    home.mkdir()
    with fixture.Clock() as c, ExitStack() as stack:
        w = fixture.Writer(db, home, c, stack)
        for call in ("call-a", "call-b"):
            w.say("s", "c", "assistant", "", tool_calls=[
                {"id": call, "type": "function", "function": {"name": "f", "arguments": "{}"}}])
        for call in ("call-b", "call-a"):
            w.say("s", "c", "tool", "same result", tool_call_id=call, tool_name="f")
        turn = w.say("s", "c", "user", "Question?")
    asof.build(db, home / asof.PAYLOADS, turn, tmp_path / "built")
    moment = prompt.Moment.from_folder(tmp_path / "built")
    _, shown = prompts(moment, {"question": "Question?", "extra": {"text": "x", "written_at": moment.t_time - 1}})
    tails = [p.sections["tail"] for p in shown.values()]
    assert set(shown) == set(prompt.ARMS) - {"N"}
    assert len(set(tails)) == 1
    assert all(tails[0].count(call) == 2 for call in ("call-a", "call-b"))


@pytest.mark.parametrize("change", ["case", "moment", "counts"])
def test_chain_checks_stage1_links_before_running(ran, tmp_path, monkeypatch, change):
    original = (ran.base / "built" / run.RECORD_NAME).read_bytes()
    data = json.loads(original)
    if change == "case":
        data["cases"][0]["moment"] += 1
    elif change == "moment":
        data["moments"][0]["cases"] = []
    else:
        data["moments"][0]["messages"] += 1
    record_path = ran.base / "built" / run.RECORD_NAME
    monkeypatch.setattr(reader, "ask", lambda *a, **k: pytest.fail("reader reached invalid record"))
    try:
        record_path.write_text(json.dumps(data))
        with pytest.raises(RehearsalError, match="record"):
            chain.chain(ran.base / "built", ran.path, tmp_path / "run", reader.ScriptedReader(RULES),
                        marks.ScriptedJudge())
        assert not (tmp_path / "run").exists()
    finally:
        record_path.write_bytes(original)


def test_judge_exception_is_failed_run_with_private_cause(ran, tmp_path, monkeypatch):
    judge, out = marks.ScriptedJudge(), tmp_path / "run"
    def broken(item):
        raise ValueError("synthetic judge fault")
    monkeypatch.setattr(judge, "mark", broken)
    record = chain.chain(ran.base / "built", ran.path, out, reader.ScriptedReader(RULES), judge)
    judged = chain.load(out / chain.PRIVATE / chain.JUDGED)
    assert judged and all(entry.get("cause") == "ValueError: synthetic judge fault" for entry in judged.values())
    key = chain.load(out / chain.PRIVATE / "judge-key.json")
    for i, arm in key.values():
        assert record["cases"][i]["arms"][arm]["mark"] == marks.FAILED
        assert record["cases"][i]["arms"][arm]["outcome"] == "judge error"
    assert "synthetic judge fault" not in (out / chain.PUBLIC).read_text()


@pytest.mark.parametrize("restore", [False, True])
def test_changed_moment_work_cannot_be_reused(ran, tmp_path, monkeypatch, restore):
    out = tmp_path / "run"
    path = run.folder(ran.base / "built", ran.cases[0]["turn"]) / asof.MOMENT
    original, mark = path.read_bytes(), marks.ScriptedJudge.mark
    def changed(self, item):
        path.write_bytes(original + b" ")
        return mark(self, item)
    monkeypatch.setattr(marks.ScriptedJudge, "mark", changed)
    try:
        with pytest.raises(RehearsalError, match="moment changed"):
            chain.chain(ran.base / "built", ran.path, out, reader.ScriptedReader(RULES), marks.ScriptedJudge())
        if restore:
            path.write_bytes(original)
        else:
            data = chain.load(ran.base / "built" / run.RECORD_NAME)
            data["moments"][0]["sha256"].update(check.fingerprint(path.parent))
            record_path = ran.base / "built" / run.RECORD_NAME
            saved = record_path.read_bytes()
            record_path.write_text(json.dumps(data))
        monkeypatch.setattr(chain, "settle", lambda *a, **k: pytest.fail("reused poisoned run"))
        with pytest.raises(RehearsalError, match="invalid|another|moment"):
            chain.chain(ran.base / "built", ran.path, out, reader.ScriptedReader(RULES), marks.ScriptedJudge())
    finally:
        path.write_bytes(original)
        if not restore and 'saved' in locals():
            record_path.write_bytes(saved)


def test_stage1_record_has_one_snapshot_for_selection_and_identity(ran, tmp_path, monkeypatch):
    import hashlib
    path = ran.base / "built" / run.RECORD_NAME
    original, read_bytes, open_ = path.read_bytes(), Path.read_bytes, Path.open
    seen = []
    replacement = json.loads(original)
    replacement["cases"][0].pop("moment")
    replacement["cases"][0]["reason"] = asof.REASONS[0]
    def changed():
        seen.append(1)
        path.write_text(json.dumps(replacement))
    class Snapshot:
        def __enter__(self):
            import io
            return io.StringIO(original.decode())
        def __exit__(self, *exc):
            changed()
    def opening(self, *args, **kwargs):
        if self == path and (args[0] if args else kwargs.get("mode", "r")) == "r":
            return Snapshot()
        return open_(self, *args, **kwargs)
    def reading_bytes(self):
        data = read_bytes(self)
        if self == path:
            changed()
        return data
    monkeypatch.setattr(Path, "open", opening)
    monkeypatch.setattr(Path, "read_bytes", reading_bytes)
    out = tmp_path / "run"
    try:
        chain.chain(ran.base / "built", ran.path, out, reader.ScriptedReader(RULES), marks.ScriptedJudge())
        assert seen == [1]
        assert chain.load(out / chain.PRIVATE / chain.STATE)["built"] == hashlib.sha256(original).hexdigest()
    finally:
        path.write_bytes(original)


def test_resume_binds_harness_checkout_commit(ran, tmp_path, monkeypatch):
    out = tmp_path / "run"
    chain.chain(ran.base / "built", ran.path, out, reader.ScriptedReader(RULES), marks.ScriptedJudge())
    state = chain.load(out / chain.PRIVATE / chain.STATE)
    assert re.fullmatch("[0-9a-f]{40}", state.get("checkout_commit", ""))
    monkeypatch.setattr(chain, "checkout_commit", lambda: "f" * 40)
    with pytest.raises(RehearsalError, match="checkout commit"):
        chain.chain(ran.base / "built", ran.path, out, reader.ScriptedReader(RULES), marks.ScriptedJudge())


def test_interrupted_moment_rebuilds_saved_work(ran, tmp_path, monkeypatch):
    out = tmp_path / "run"
    path = run.folder(ran.base / "built", ran.cases[0]["turn"]) / asof.MOMENT
    original = path.read_bytes()
    def interrupted(*args, **kwargs):
        path.write_bytes(original + b" ")
        raise KeyboardInterrupt
    environ, settle = dict(os.environ), chain.settle
    try:
        with monkeypatch.context() as m, pytest.raises(KeyboardInterrupt):  # only this patch ends here
            m.setattr(chain, "settle", interrupted)
            chain.chain(ran.base / "built", ran.path, out, reader.ScriptedReader(RULES), marks.ScriptedJudge())
    finally:
        path.write_bytes(original)
    assert chain.settle is settle and dict(os.environ) == environ  # nothing else of the test was put back
    exported, export = [], prompt.export
    monkeypatch.setattr(prompt, "export", lambda moment, target: (exported.append(moment.t_time),
                                                               export(moment, target))[1])
    record = chain.chain(ran.base / "built", ran.path, out, reader.ScriptedReader(RULES), marks.ScriptedJudge())
    assert record["complete"] and len(exported) == len(ran.before)


@pytest.mark.parametrize("relative", ["bench/instruments/memory_experiment/chain.py", "tokens.py"])
def test_resume_binds_uncommitted_source(ran, tmp_path, monkeypatch, relative):
    out = tmp_path / "run"
    chain.chain(ran.base / "built", ran.path, out, reader.ScriptedReader(RULES), marks.ScriptedJudge())
    original = Path.read_bytes
    source = REPO / relative
    monkeypatch.setattr(Path, "read_bytes", lambda p: original(p) + (b"\n# changed\n" if p == source else b""))
    with pytest.raises(RehearsalError, match="checkout source"):
        chain.chain(ran.base / "built", ran.path, out, reader.ScriptedReader(RULES), marks.ScriptedJudge())
    assert "checkout_source" not in (out / chain.PUBLIC).read_text()


def test_saved_case_checks_its_moment_hash(ran, tmp_path, monkeypatch):
    out = tmp_path / "run"
    chain.chain(ran.base / "built", ran.path, out, reader.ScriptedReader(RULES), marks.ScriptedJudge())
    path = out / chain.PRIVATE / chain.CASES / "case-0.json"
    saved = chain.load(path)
    saved["sha256"] = {"store": "wrong"}
    chain.write(path, saved)
    settled, settle = [], chain.settle
    monkeypatch.setattr(chain, "settle", lambda *a, **k: (settled.append(a[5]), settle(*a, **k))[1])
    record = chain.chain(ran.base / "built", ran.path, out, reader.ScriptedReader(RULES), marks.ScriptedJudge())
    assert settled == [0] and marks_of(record) == marks_of(ran.record)


def test_inflight_hash_is_checked_before_reuse(ran, tmp_path):
    out = tmp_path / "run"
    chain.chain(ran.base / "built", ran.path, out, reader.ScriptedReader(RULES), marks.ScriptedJudge())
    chain.write(out / chain.PRIVATE / "inflight.json", {"moment": ran.cases[0]["turn"], "sha256": {"store": "wrong"}})
    with pytest.raises(RehearsalError, match="interrupted moment.*hash"):
        chain.chain(ran.base / "built", ran.path, out, reader.ScriptedReader(RULES), marks.ScriptedJudge())


def test_export_checks_source_even_when_restored_before_chain_check(ran, tmp_path, monkeypatch):
    export = prompt.export
    def changed(moment, path):
        original = moment.db.read_bytes()
        try:
            with closing(sqlite3.connect(moment.db)) as conn, conn:
                conn.execute("UPDATE messages SET content = 'changed export text'")
            return export(moment, path)
        finally:
            moment.db.write_bytes(original)
    monkeypatch.setattr(prompt, "export", changed)
    with pytest.raises(RehearsalError, match="export.*moment|moment.*export"):
        chain.chain(ran.base / "built", ran.path, tmp_path / "run", reader.ScriptedReader(RULES), marks.ScriptedJudge())


def test_export_moment_binding_is_checked_before_reuse(main, tmp_path, monkeypatch):
    private = tmp_path / "private"
    private.mkdir()
    turn = main.turn
    with main.moment:
        chain.moment_records(main.moment, private, turn)
        path = private / f"export-{turn}.jsonl"
        chain.write(path.with_name(path.name + ".moment.json"), {"store": "wrong"})
        exported, export = [], prompt.export
        monkeypatch.setattr(prompt, "export", lambda *a: (exported.append(1), export(*a))[1])
        chain.moment_records(main.moment, private, turn)
    assert exported == [1]


@pytest.mark.parametrize("bad", ["duplicate", "invalid"])
def test_chain_uses_public_loader_for_invalid_stage1(ran, tmp_path, bad):
    path = ran.base / "built" / run.RECORD_NAME
    original = path.read_bytes()
    try:
        path.write_bytes(b'{"cases":[],' + original[1:] if bad == "duplicate" else b'{broken')
        with pytest.raises(RehearsalError, match="record.json field JSON is invalid or has duplicate keys"):
            chain.chain(ran.base / "built", ran.path, tmp_path / "run", reader.ScriptedReader(RULES),
                        marks.ScriptedJudge())
        assert not (tmp_path / "run").exists()
    finally:
        path.write_bytes(original)


@pytest.mark.parametrize("failure", ["missing", "override", "failed"])
def test_checkout_git_failure_has_clear_refusal(monkeypatch, failure):
    def broken(*a, **k):
        if failure == "missing":
            raise FileNotFoundError("git")
        raise subprocess.CalledProcessError(128, "git")
    if failure == "override":
        monkeypatch.setenv("GIT_DIR", "/nonexistent-generated-git-dir")
    monkeypatch.setattr(subprocess, "run", broken)
    with pytest.raises(RehearsalError, match="checkout.*[Gg]it|[Gg]it.*checkout"):
        chain.checkout_commit()


def test_chain_docstring_names_interrupted_work():
    assert "in-progress marker" in chain.__doc__
    assert "export" in chain.__doc__ and "unfinished case" in chain.__doc__


@pytest.mark.parametrize("phase", ["resume", "final", "export-start", "export-end"])
@pytest.mark.parametrize("error", [FileNotFoundError, PermissionError])
def test_fingerprint_read_failure_respects_run_boundary(ran, tmp_path, monkeypatch, phase, error):
    out = tmp_path / "run"
    def invoke():
        return chain.chain(ran.base / "built", ran.path, out, reader.ScriptedReader(RULES), marks.ScriptedJudge())
    if phase == "resume":
        invoke()
    before = {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    digest = check.digest
    export = prompt.export
    active = phase == "resume"
    fired = []
    def failing(path, *args, **kwargs):
        if active and not fired:
            fired.append(1)
            raise error("synthetic private path")
        return digest(path, *args, **kwargs)
    def exporting(*args, **kwargs):
        nonlocal active
        active = phase == "export-start"
        if phase == "export-end":
            # The start fingerprint hashes the store and moment, then the end check starts.
            calls = []
            def ending(path, *a, **k):
                calls.append(1)
                if len(calls) == 3:
                    fired.append(1)
                    raise error("synthetic private path")
                return digest(path, *a, **k)
            monkeypatch.setattr(check, "digest", ending)
        return export(*args, **kwargs)
    def judging(self, item):
        nonlocal active
        active = phase == "final"
        return "wrong"
    monkeypatch.setattr(check, "digest", failing)
    monkeypatch.setattr(prompt, "export", exporting)
    monkeypatch.setattr(marks.ScriptedJudge, "mark", judging)
    with pytest.raises(RehearsalError, match="moment") as caught:
        invoke()
    assert fired and "synthetic private path" not in str(caught.value)
    if phase == "resume":
        assert {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()} == before
        monkeypatch.setattr(check, "digest", digest)
        assert invoke()["complete"]
        return
    assert chain.load(out / chain.PRIVATE / "invalid.json")
    monkeypatch.setattr(check, "digest", digest)
    with pytest.raises(RehearsalError, match="invalid"):
        invoke()


@pytest.mark.parametrize("stopped", [False, True])
@pytest.mark.parametrize("mistake", ["wrong-build", "copy-times", "changed-moment"])
def test_initial_moment_refusal_leaves_run_unchanged(ran, tmp_path, monkeypatch, stopped, mistake):
    built, out = ran.base / "built", tmp_path / "run"
    def invoke(source=built):
        return chain.chain(source, ran.path, out, reader.ScriptedReader(RULES), marks.ScriptedJudge())
    if stopped:
        ask, calls = reader.ask, []
        def interrupt(*args, **kwargs):
            calls.append(1)
            if len(calls) == 9:
                raise KeyboardInterrupt
            return ask(*args, **kwargs)
        with monkeypatch.context() as patch:
            patch.setattr(reader, "ask", interrupt)
            with pytest.raises(KeyboardInterrupt):
                invoke()
    else:
        invoke()
    before = {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    source = built
    if mistake != "changed-moment":
        source = tmp_path / "other-built"
        shutil.copytree(built, source)
    moment = run.folder(source, ran.cases[0]["turn"])
    if mistake == "copy-times":
        payload = next((moment / asof.HOME / asof.PAYLOADS).iterdir())
        saved = payload.stat()
        os.utime(payload, ns=(saved.st_atime_ns, saved.st_mtime_ns + 1_000_000_000))
        assert check.fingerprint(moment) != ran.before[ran.cases[0]["turn"]]
    else:
        path = moment / asof.MOMENT
        original = path.read_bytes()
        path.write_bytes(original + b" ")
    try:
        with pytest.raises(RehearsalError, match="moment.*record"):
            invoke(source)
    finally:
        if mistake == "changed-moment":
            path.write_bytes(original)
    assert {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()} == before
    def stable(value):
        if isinstance(value, dict):
            return {k: stable(v) for k, v in value.items() if k not in chain.TIMES}
        if isinstance(value, list):
            return [stable(v) for v in value]
        return value
    got = stable(invoke())
    assert ("abandoned" in got) == stopped  # fix2 III: what ran in the case cut off is counted apart
    got.pop("abandoned", None)
    assert got == stable(ran.record)


@pytest.mark.parametrize("error", [FileNotFoundError, PermissionError])
def test_verify_fingerprint_read_failure_refuses(main, monkeypatch, error):
    expected = check.fingerprint(main.rebuilt)
    def failing(*args):
        raise error("synthetic private path")
    monkeypatch.setattr(check, "digest", failing)
    assert check.verify(main.rebuilt, expected=expected) == ["the artifact does not match its record"]


def test_second_interruption_preserves_case_exclusion(ran, tmp_path, monkeypatch):
    out = tmp_path / "run"
    def invoke():
        return chain.chain(ran.base / "built", ran.path, out, reader.ScriptedReader(RULES), marks.ScriptedJudge())
    invoke()
    private = out / chain.PRIVATE
    turn = ran.cases[0]["turn"]
    chain.write(private / "inflight.json", {"moment": turn, "case": 0, "sha256": ran.before[turn]})
    original = chain.moment_records
    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt
    monkeypatch.setattr(chain, "moment_records", interrupted)
    with pytest.raises(KeyboardInterrupt):
        invoke()
    monkeypatch.setattr(chain, "moment_records", original)
    settled, settle = [], chain.settle
    monkeypatch.setattr(chain, "settle", lambda *a, **k: (settled.append(a[5]), settle(*a, **k))[1])
    invoke()
    assert settled == [0]


def test_judge_failure_is_private_and_its_reply_stays_drawn(ran, tmp_path, monkeypatch):
    out = tmp_path / "run"
    def broken(self, item):
        raise ValueError("synthetic judge fault")
    monkeypatch.setattr(marks.ScriptedJudge, "mark", broken)
    record = chain.chain(ran.base / "built", ran.path, out, reader.ScriptedReader(RULES), marks.ScriptedJudge())
    key = chain.load(out / chain.PRIVATE / "person-key.json")
    replies = sum(e.get("outcome") in ("reply", "judge error") for row in record["cases"] for e in row["arms"].values())
    assert len(key) == math.ceil(replies / 10)  # fix2 III: drawn from the replies; a failed judging changes nothing
    for row in record["cases"]:
        saved = chain.load(out / chain.PRIVATE / chain.CASES / f"case-{row['case']}.json")
        for arm, entry in row["arms"].items():
            if entry.get("outcome") == "judge error":
                assert saved["arms"][arm]["entry"] == entry


@pytest.mark.parametrize("drop", ["hash", "inflight"])
def test_regenerated_case_rebuilds_person_sheet_and_key(ran, tmp_path, monkeypatch, drop):
    out = tmp_path / "run"
    def invoke():
        return chain.chain(ran.base / "built", ran.path, out, reader.ScriptedReader(RULES), marks.ScriptedJudge())
    invoke()
    private = out / chain.PRIVATE
    if drop == "hash":
        path = private / chain.CASES / "case-0.json"
        saved = chain.load(path)
        saved["sha256"] = {}
        chain.write(path, saved)
    else:
        turn = ran.cases[0]["turn"]
        chain.write(private / "inflight.json", {"moment": turn, "case": 0, "sha256": ran.before[turn]})
    chain.write(private / "person-key.json", {"stale": {}})
    (private / "person-sheet.jsonl").write_text('{"id":"stale"}\n')
    sheet, calls = marks.sheet, []
    monkeypatch.setattr(marks, "sheet", lambda *a, **k: (calls.append(1), sheet(*a, **k))[1])
    invoke()
    assert calls == [1]
    assert "stale" not in chain.load(private / "person-key.json")
    assert all(json.loads(line)["id"] != "stale"
               for line in (private / "person-sheet.jsonl").read_text().splitlines())


@pytest.mark.parametrize("source", ["moment", "payload"])
@pytest.mark.parametrize("error", [FileNotFoundError, PermissionError])
def test_moment_content_read_failure_invalidates(ran, tmp_path, monkeypatch, source, error):
    out = tmp_path / "run"
    built = ran.base / "built"
    reading_bytes, reading_text = Path.read_bytes, Path.read_text
    fired = []
    def fail(path):
        if not fired and ((source == "moment" and path.name == asof.MOMENT) or
                          (source == "payload" and path.parent.name == asof.PAYLOADS)):
            fired.append(1)
            raise error("synthetic private path")
    def read_bytes(path):
        fail(path)
        return reading_bytes(path)
    def read_text(path, *a, **k):
        fail(path)
        return reading_text(path, *a, **k)
    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    monkeypatch.setattr(Path, "read_text", read_text)
    with pytest.raises(RehearsalError, match="moment") as caught:
        chain.chain(built, ran.path, out, reader.ScriptedReader(RULES), marks.ScriptedJudge())
    assert fired and "synthetic private path" not in str(caught.value)
    assert chain.load(out / chain.PRIVATE / "invalid.json")
    with pytest.raises(RehearsalError, match="invalid"):
        chain.chain(built, ran.path, out, reader.ScriptedReader(RULES), marks.ScriptedJudge())


@pytest.mark.parametrize("target", ["person-key.json", "person-sheet.jsonl", "person-source.json"])
@pytest.mark.parametrize("after", [False, True])
def test_missing_person_key_rebuild_survives_each_replacement(ran, tmp_path, monkeypatch, target, after):
    out = tmp_path / "run"
    def invoke():
        return chain.chain(ran.base / "built", ran.path, out, reader.ScriptedReader(RULES), marks.ScriptedJudge())
    invoke()
    private = out / chain.PRIVATE
    (private / "person-key.json").unlink()
    replace = os.replace
    fired = []
    def interrupted(src, dst):
        stop = Path(dst).name == target and not fired
        # Invalidating the binding is allowed to finish; stop at publication instead.
        if target == "person-source.json" and chain.load(src) is None:
            stop = False
        if stop and not after:
            fired.append(1)
            raise RuntimeError("interrupted replacement")
        replace(src, dst)
        if stop and after:
            fired.append(1)
            raise RuntimeError("interrupted replacement")
    monkeypatch.setattr("os.replace", interrupted)
    with pytest.raises(RuntimeError, match="interrupted replacement"):
        invoke()
    assert fired
    def matching():
        sheet = [json.loads(line) for line in (private / "person-sheet.jsonl").read_text().splitlines()]
        key = chain.load(private / "person-key.json", {})
        return {row["id"] for row in sheet} == set(key)
    assert chain.load(private / "person-source.json") is None or matching()
    monkeypatch.setattr("os.replace", replace)
    assert invoke()["complete"] and matching()


def test_person_rejects_rows_missing_from_key(ran, tmp_path):
    row = json.loads((ran.out / chain.PRIVATE / "person-sheet.jsonl").read_text().splitlines()[0])
    row.update(id="unknown-row", person=row["marks"][0])
    filled = tmp_path / "filled.jsonl"
    filled.write_text(json.dumps(row) + "\n")
    with pytest.raises(RehearsalError, match="row.*key"):
        chain.person(ran.out, filled, json.loads((ran.out / chain.PUBLIC).read_text()))


@pytest.mark.parametrize("content", ["{", "[]", "null", "{}", '{"session":"s"}', b"\xff"])
def test_malformed_moment_read_invalidates_even_after_restoration(ran, tmp_path, monkeypatch, content):
    out = tmp_path / "run"
    reading = Path.read_text
    fired = []
    def read_text(path, *args, **kwargs):
        if path.name == asof.MOMENT and not fired:
            fired.append(1)
            return content.decode("utf-8") if isinstance(content, bytes) else content
        return reading(path, *args, **kwargs)
    monkeypatch.setattr(Path, "read_text", read_text)
    def invoke():
        return chain.chain(ran.base / "built", ran.path, out, reader.ScriptedReader(RULES), marks.ScriptedJudge())
    with pytest.raises(RehearsalError, match="moment changed"):
        invoke()
    assert fired and chain.load(out / chain.PRIVATE / "invalid.json")
    monkeypatch.setattr(Path, "read_text", reading)
    with pytest.raises(RehearsalError, match="invalid"):
        invoke()


# Bot round 1 (pull request 3713): each case below failed on the head the round reviewed.


def test_a_failed_judging_of_a_case_done_anew_is_not_repeated_under_its_old_id(ran, tmp_path, monkeypatch):
    """A case done anew gets new blind ids: a failed judging saved under an old id stays in the record of
    judgings and is not tried again (before, the continued run failed on it every time)."""
    out = tmp_path / "run"
    private = out / chain.PRIVATE

    def invoke():
        return chain.chain(ran.base / "built", ran.path, out, reader.ScriptedReader(RULES), marks.ScriptedJudge())

    real = marks.ScriptedJudge.mark
    monkeypatch.setattr(marks.ScriptedJudge, "mark", lambda self, item: (_ for _ in ()).throw(ValueError("fault")))
    invoke()
    path = private / chain.CASES / "case-0.json"
    old = {line["id"] for line in chain.load(path)["arms"].values()}
    assert any("cause" in chain.load(private / chain.JUDGED)[i] for i in old & set(chain.load(private / chain.JUDGED)))
    saved = chain.load(path)
    saved["sha256"] = {}  # case 0 is done anew
    chain.write(path, saved)
    monkeypatch.setattr(marks.ScriptedJudge, "mark", real)
    before = chain.load(private / chain.JUDGED)
    record = invoke()
    new = {line["id"] for line in chain.load(path)["arms"].values()}
    judged = chain.load(private / chain.JUDGED)
    assert old.isdisjoint(new) and all("cause" not in judged[i] for i in new & set(judged))
    assert {i: judged[i] for i in old & set(before)} == {i: before[i] for i in old & set(before)}  # kept as they were
    assert record["complete"]


def test_a_person_key_ahead_of_its_record_is_refused(ran, tmp_path):
    """The person's key and the published record must hold the same machine marks: a key written ahead of its
    record (a continued run read in between, or cut off there) is refused, never compared half new."""
    out = tmp_path / "copy"
    shutil.copytree(ran.out, out)
    key = json.loads((out / chain.PRIVATE / "person-key.json").read_text())
    rows = [json.loads(line) for line in (out / chain.PRIVATE / "person-sheet.jsonl").read_text().splitlines()]
    filled = tmp_path / "filled.jsonl"
    filled.write_text("".join(json.dumps({**row, "person": row["marks"][0]}) + "\n" for row in rows))
    assert "Person against" in chain.reading(out, filled)
    first = rows[0]["id"]
    key[first] = {**key[first], "mark": next(m for m in rows[0]["marks"] if m != key[first]["mark"]), "by": "judge"}
    chain.write(out / chain.PRIVATE / "person-key.json", key)
    with pytest.raises(RehearsalError, match="differ"):
        chain.reading(out, filled)
