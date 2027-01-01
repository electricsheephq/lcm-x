"""Small public records with independently specified counts and cutoffs."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from bench.instruments.exact_rerun_rehearsal import read
from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError
from bench.instruments.memory_experiment import run, stage0, stage0_read as reading


F, N, P, U = "found", "not found", "in prompt", "not decided"


def diagnostic(**extra):
    return dict(seconds=0.1, timeout=False, arms_run=["fts", "chunk"], fts_runs=["ok"],
                coverage={"fts": "ok", "chunk": "full"}, queries_cut=0, **extra)


def candidate(rank, similarity, tokens=50, targets=(), rule_like=False):
    return dict(row=100 + rank, rank=rank, role="user", similarity=similarity, tokens=tokens,
                targets=list(targets), rule_like=rule_like)


def changed(*candidates, full=False, lowest=None, **extra):
    pool = dict(limit=80, chunks=80 if full else len(candidates), rows=len(candidates),
                eligible_rows=len(candidates), copies_in_prompt=0)
    if lowest is not None:
        pool["lowest"] = lowest
    return diagnostic(candidates=list(candidates), ranks={}, pool=pool,
                      eligible_with_vector=100, eligible_without_vector=0, **extra)


def recall(message=None, summary=None, **extra):
    return diagnostic(hits=20, message_ranks={"sources": message}, summary_ranks={"sources": summary}, **extra)


def builtin(injected=False, rank=None, **extra):
    return diagnostic(injected=injected, why="injected" if injected else "skipped",
                      items=int(injected), tokens=40 if injected else 0, hit_ranks={"sources": rank}, **extra)


def case(number, cohort="fact", **extra):
    return dict(case=number, cohort=cohort, turn=1000 + number, moment=1000 + number,
                embedded=True, open=False, turns_until_compacted=3, **extra)


def case_arm(f, text=None, vector=None, query="turn_message", **extra):
    row = dict(case=f["case"], turn=f["turn"], moment=f["moment"], **extra)
    if text is not None or vector is not None:
        row["reactive"] = dict(query=query, text=text, vector=vector)
    return row


def ordinary(turn, group, block, reminder=None, **extra):
    frame = dict(turn=turn, moment=turn, embedded=True, open=False, turns_until_compacted=4)
    row = dict(turn=turn, moment=turn, group=group, changed=block, block=builtin(), **extra)
    if reminder is not None:
        row["reminders"] = [dict(row=turn + 100, position=[0], result=reminder)]
    return frame, row


def record(pairs=(), cases=()):
    frames, arms = [list(items) for items in zip(*pairs)] if pairs else ([], [])
    case_frames, case_arms = [list(items) for items in zip(*cases)] if cases else ([], [])
    return {
        "options": dict(carry_vectors=True, window=1000, answers=100, reserve=100),
        "counter": "exact", "repaired_summaries": "unknown", "index_seconds": 0.1,
        "moments": [dict(turn=f["moment"], build_seconds=0.1) for f in frames + case_frames],
        "cases": case_frames, "ordinary": frames,
        "totals": {"cohorts": {c: dict(cases=0, refused=0, differences=0, flagged=0,
                                      **dict.fromkeys(stage0.SCORING, 0)) for c in stage0.COHORTS},
                   "differences": 0, "flagged_cases": []},
        "arms": dict(vectors="local", recall_timeout=2, model="BAAI/bge-small-en-v1.5", counter="exact",
                     calls_per_turn=3, ungrouped=0, seed=0, rows=arms + case_arms, moments=[]),
    }


def counts(tally, found, measured, missing=0, prompt=0, unsure=0):
    assert [tally[k] for k in ("found", "measured", "not measured", "in prompt", "not decided")] == [
        found, measured, missing, prompt, unsure]


def test_reactive_states_ranks_pairs_flags():
    cases = []
    for i, t, v, frame_extra, row_extra in [
        (0, recall(1), recall(3, 8), {}, {}),
        (1, recall(), recall(summary=8), {"touches_case": True}, {}),
        (2, recall(20), recall(25), {}, {}),
        (3, recall(), recall(), {}, {}),
        (4, recall(1), recall(1), {"out_of_prompt": False}, {}),
        (5, recall(1), recall(1), {}, {"absent": {"sources": 1}}),
        (6, recall(1, reason="recall_error"), recall(1), {}, {}),
        (7, recall(1), {**recall(1), "coverage": {"chunk": "bounded"}}, {}, {}),
        (8, recall(1), {**recall(1), "timeout": True}, {}, {}),
        (9, recall(1), recall(1), {"reason": "after_boundary"}, {}),
        (10, recall(1), recall(1), {}, {"changed": changed(in_prompt=["sources"])}),
    ]:
        f = case(i, **frame_extra)
        cases.append((f, case_arm(f, t, v, **row_extra)))
    f = case(11)
    cases.append((f, case_arm(f)))  # missing measurement
    result = reading.reading(record(cases=cases), 0)["reactive"]
    assert result["cutoffs"] == [1, 3, 8, 20]
    assert [p["all"]["found"] for p in result["vector"]["message"]] == [1, 2, 2, 2]
    assert [p["all"]["found"] for p in result["vector"]["summary"]] == [0, 0, 2, 2]
    counts(result["vector"]["either"][2]["all"], 3, 5, 5, 2)
    counts(result["vector"]["either"][2]["unflagged"], 2, 4, 5, 2)
    assert result["vector"]["either"][2]["all"]["reasons"] == {
        "absent": 1, "bounded": 1, "timeout": 1, "after_boundary": 1, "missing": 1}
    pair = result["paired"][2]
    # The four paired fact cases are both, vector only, neither, neither.
    for name, n in [("both", 1), ("text only", 0), ("vector only", 1), ("neither", 2)]:
        counts(pair[name]["all"], n, 4, 6, 2)
    assert result["facts"][4]["vector"]["sources"]["state"] == P


def test_split_floor_held_out_and_ungrouped():
    pairs = [ordinary(i, i, changed(candidate(1, .50)), changed(candidate(1, .70, rule_like=True)))
             for i in range(10)]
    data = record(pairs)
    first = reading.reading(data, 0)
    assert first["split"] == {"seed": 0, "A": [0, 2, 4, 6, 9], "B": [1, 3, 5, 7, 8]}
    assert first["changed"]["floor"] == .51
    assert first["reminder"]["floor"] == .71
    assert reading.reading(data, 0) == first
    for row in data["arms"]["rows"]:
        if row["group"] in first["split"]["B"]:
            row["changed"]["candidates"][0]["similarity"] = .9
    second = reading.reading(data, 0)
    assert second["changed"]["floor"] == .51
    counts(second["changed"]["silence"], 0, 5)
    assert second["changed"]["bar"]["verdict"] == "not reached"
    row = copy.deepcopy(data["arms"]["rows"][1])
    row.update(ungrouped=True, changed=changed())
    data["arms"]["rows"].append(row)
    third = reading.reading(data, 0)
    assert {k: v for k, v in third.items() if k != "ungrouped"} == {
        k: v for k, v in second.items() if k != "ungrouped"}
    counts(third["ungrouped"]["alone only"], 1, 1)
    assert second["changed"]["replayed tokens"] == {"closed": 1000, "open lower bound": 0}
    assert [s["silence"]["found"] for s in second["changed"]["sensitivity"]] == [0, 0, 0, 0]


def test_floor_target_and_unreachable():
    silent = changed()
    loud = changed(candidate(1, .30))
    units = [({}, {}, silent)] * 19 + [({}, {}, loud)]
    assert reading.choose(units, False)["floor"] == 0
    units[18] = ({}, {}, loud)
    assert reading.choose(units, False)["floor"] == .31
    assert reading.choose([({}, {}, changed(candidate(1, 1)))], False)["floor"] is None
    assert reading.choose([({}, {}, changed(full=True, lowest=.3))], False)["floor"] == .31


def test_pool_floor_and_limits():
    full = changed(full=True, lowest=.5)
    assert reading.replay({}, {}, full, .5)[0] == U
    assert reading.target_state({}, {}, full, [], .5, "sources") == U
    full_without_lowest = changed(full=True)
    assert reading.replay({}, {}, full_without_lowest, 1)[0] == U
    source = candidate(1, .5, 200, ["sources"])
    part = changed(source, candidate(2, .5, 200), candidate(3, .5, 100),
                   candidate(4, .5, 1, ["old"]), full=True, lowest=.5)
    silence, items, tokens = reading.replay({}, {}, part, .5)
    assert (silence, [c["rank"] for c in items], tokens) == (N, [1, 2, 3], 500)
    assert reading.target_state({}, {}, part, items, .5, "old") == N
    assert reading.target_state({}, {}, part, items, .5, "sources") == F
    part["candidates"][2]["tokens"] = 101
    assert reading.replay({}, {}, part, .5)[2] == 400
    part = changed(candidate(1, .5), full=True, lowest=.5)
    part["ranks"]["sources"] = 11
    assert reading.target_state({}, {}, part, part["candidates"], .5, "sources") == U
    part["pool"]["lowest"] = .49
    assert reading.target_state({}, {}, part, part["candidates"], .5, "sources") == N
    part["pool"].update(chunks=1, lowest=.5)
    assert reading.target_state({}, {}, part, part["candidates"], .5, "sources") == N


def test_changed_cases_and_bars():
    cases = []
    for n in range(8):
        f = case(n, touches_case=n == 0)
        changed_part = changed(candidate(1, .8, targets=["sources"])) if n == 0 else changed()
        if n == 1:
            changed_part = changed(full=True, lowest=.9)
        extras = {"absent": {"sources": 1}} if n == 6 else {}
        if n == 7:
            changed_part = changed(in_prompt=["sources"])
        cases.append((f, case_arm(f, recall(), recall(), changed=changed_part, block=builtin(n == 0, 1 if n == 0 else None), **extras)))
    cases.append((case(8, "no_answer"), case_arm(case(8, "no_answer"), changed=changed(), block=builtin())))
    data = record([ordinary(i, i, changed(), changed()) for i in range(10)], cases)
    table = reading.reading(data, 0)["changed"]
    counts(table["case table"]["counts"]["fact"]["sources"]["all"], 1, 6, 1, 1, 1)
    counts(table["case table"]["counts"]["fact"]["sources"]["unflagged"], 0, 5, 1, 1, 1)
    assert table["recall bars"] == [{"k": 2, "n": 6, "verdict": U}, {"k": 5, "n": 6, "verdict": "not reached"}]
    assert table["no answer bar"]["verdict"] == U
    assert table["bar"]["verdict"] == "reached"
    assert table["group interval"]["found"] == 5
    built = reading.reading(data, 0)["built"]
    counts(built["case table"]["counts"]["fact"]["sources"]["all"], 1, 6, 1, 1)
    assert built["case reasons"] == {"skipped": 8}


def test_refusals_superseded_no_answer_and_time():
    cases = []
    for i in range(5):
        f = case(i)
        vector = {**recall(1), "seconds": [0.1, 0.2, 0.3, 0.4, 2.1][i]}
        cases.append((f, case_arm(f, recall(), vector, block=builtin(True, 1, reason="no_vectors"))))
    f = case(5)
    cases.append((f, case_arm(f, recall(1), recall(1), block=builtin(True, 1))))
    s = case(6, "superseded")
    old_new = {**recall(), "message_ranks": {"old": 3, "new": 1}, "summary_ranks": {"old": 2, "new": None}}
    cases.append((s, case_arm(s, old_new, old_new, changed=changed(candidate(1, .9, targets=["new"])))))
    n = case(7, "no_answer")
    cases.append((n, case_arm(n, recall(), recall(), changed=changed())))
    data = record([ordinary(i, i, changed(), changed()) for i in range(5)], cases)
    data["moments"][10]["reason"] = "after_boundary"  # the sixth fact's moment
    output = reading.reading(data, 0)
    assert output["split"] == {"seed": 0, "A": [3, 4], "B": [0, 1, 2]}
    counts(output["reactive"]["vector"]["either"][2]["all"], 5, 5, 1)
    assert output["reactive"]["seconds"]["p95"] == 2.1
    assert output["reactive"]["time bar"] == "not reached"
    assert output["reactive"]["superseded"][0]["vector"]["old"] == {"state": F, "message": 3, "summary": 2}
    assert output["reactive"]["superseded"][0]["vector"]["new"]["message"] == 1
    counts(output["built"]["case table"]["counts"]["fact"]["injected"]["all"], 0, 0, 6)
    assert output["built"]["case table"]["counts"]["fact"]["sources"]["all"]["reasons"] == {
        "no_vectors": 5, "after_boundary": 1}
    states = output["changed"]["case table"]["cases"]
    assert states[6]["old"]["state"] == N and states[6]["new"]["state"] == F
    assert states[7]["silent"]["state"] == F
    assert output["changed"]["bar"]["verdict"] == U
    data["arms"]["rows"][0]["block"] = builtin(True, 1)
    data["arms"]["rows"][1]["block"]["why"] = "timeout"
    built = reading.reading(data, 0)["built"]
    counts(built["injected"], 1, 4, 1)
    assert built["injected"]["reasons"] == {"timeout": 1}
    assert built["tokens"]["n"] == 4


def test_a_search_cut_by_time_is_slow_not_absent():
    parts = [recall(1) for _ in range(6)]
    parts[4].update(seconds=8.0, timeout=True)
    parts[5].update(seconds=7.0, reason="cache_miss")  # no search ran
    cases = [(f := case(i), case_arm(f, recall(1), part)) for i, part in enumerate(parts)]
    cases[0][1]["absent"] = {"sources": 1}  # nothing to find, but the time counts
    part = reading.reading(record(cases=cases), 0)["reactive"]
    assert part["seconds"] == {"n": 5, "p50": 0.1, "p95": 8.0} and (part["timeouts"], part["not timed"]) == (1, 1)
    assert part["time bar"] == "not reached"
    counts(part["vector"]["either"][2]["all"], 3, 3, 3)


def test_a_search_before_a_refused_prompt_took_its_time():
    cases = [(f := case(i), case_arm(f, recall(1), {**recall(1), "seconds": .2})) for i in range(6)]
    cases[5][1].update(reason="the prompt could not be built")
    cases[5][1]["reactive"]["vector"]["seconds"] = 2.004
    data = record(cases=cases)
    output = reading.reading(data, 0)
    counts(output["reactive"]["vector"]["either"][2]["all"], 5, 5, 1)
    assert output["reactive"]["time bar"] == "not reached"
    assert "Bar, seconds at most 2.0 at p95: not reached. p50 0.200, p95 2.004 (n 6); 0 timed out; 0 not timed" in reading.text(output)


@pytest.mark.parametrize("why", ["structured_argument", "kept_out", "empty_query"])
def test_a_refused_call_is_not_measured(why):
    pairs = [ordinary(i, i, changed(), changed()) for i in range(10)]
    for _, row in pairs:
        row["reminders"].append(dict(row=1, position=[1], reason=why))
    table = reading.reading(record(pairs), 0)["reminder"]
    counts(table["silence"], 5, 5, 5)
    assert table["silence"]["reasons"] == {why: 5} and table["seconds"]["n"] == 5


def test_old_and_new_are_in_the_prompt_apart():
    f = case(0, "superseded", out_of_prompt=False, old_in_tail=1, new_in_tail=0, answer_in_prompt=True)
    ranked = {**recall(), "message_ranks": {"old": None, "new": 1}, "summary_ranks": {"old": None, "new": None}}
    row = case_arm(f, ranked, ranked, changed=changed(candidate(1, .9, targets=["new"])))
    data = record([ordinary(i, i, changed(), changed()) for i in range(4)], [(f, row)])
    output = reading.reading(data, 0)
    seen = output["reactive"]["superseded"][0]["vector"]
    assert seen["old"]["state"] == P and seen["new"] == {"state": F, "message": 1, "summary": None}
    assert [output["changed"]["case table"]["cases"][0][k]["state"] for k in ("old", "new")] == [P, F]
    assert "summary None; the prompt already held the new value's words" in reading.text(output)


def test_the_token_cap_decides_what_the_pool_cannot():
    part = changed(candidate(1, .9, 260), candidate(2, .8, 250, ["sources"]), full=True, lowest=.7)
    silence, items, _ = reading.replay({}, {}, part, .5)
    assert silence == N and reading.target_state({}, {}, part, items, .5, "sources") == N
    part["candidates"][0]["tokens"] = 250  # exactly full: not one token fits any more
    assert reading.target_state({}, {}, part, part["candidates"], .5, "old") == N
    part["candidates"][0]["tokens"] = 249
    assert reading.target_state({}, {}, part, part["candidates"], .5, "old") == U
    assert reading.replay({}, {}, changed(candidate(1, .9, 501), full=True, lowest=.7), .5)[0] == F
    assert reading.replay({}, {}, changed(full=True, lowest=.7), .5)[0] == U


def test_a_turn_is_a_pair_only_when_measured_both_ways():
    pairs = [ordinary(i, i, changed()) for i in range(10)]
    data = record(pairs)
    for i, (_, row) in enumerate(pairs):
        data["arms"]["rows"].append({**copy.deepcopy(row), "ungrouped": True})
        if i == 9:
            row["changed"] = changed(full=True, lowest=1)  # not decided, whatever the floor
            data["arms"]["rows"][-1]["changed"] = {**changed(), "reason": "scan_cut"}
    paired = reading.reading(data, 1)["ungrouped"]
    for key in ("both", "grouped only", "alone only", "neither"):
        counts(paired[key], 9 * (key == "both"), 9, 1)


def test_no_state_leaves_the_counts():
    with pytest.raises(reading.RehearsalError):
        reading.count([F, "a new reason"])


def test_the_report_is_short_and_plain():
    cases = [(f := case(i, touches_case=i == 1), case_arm(f, recall(), recall(2), changed=changed(candidate(1, .9, targets=["sources"])),
                                                       block=builtin(i == 0, 1 if i == 0 else None))) for i in range(12)]
    cases += [(f := case(i, "action"), case_arm(f, trigger="tool_call", block=builtin(), reminders=[dict(row=1, position=[0], result=changed(
        candidate(1, .9, targets=["rule"], rule_like=True)))])) for i in range(12, 35)]
    data = record([ordinary(i, i, changed(), changed()) for i in range(54)], cases)
    report = reading.text(reading.reading(data, 0))
    lines = report.splitlines()
    assert len(lines) <= 150 and max(map(len, lines)) <= 420
    assert "Bar, fact cases: at least 3 of 12: reached. Read: 12 of 12 (95% interval 0.74 to 1.00)" in lines
    assert "  fact, sources: 12 of 12 (95% interval 0.74 to 1.00) | without flagged cases: 11 of 11 (95% interval 0.72 to 1.00)" in lines
    assert "  case 1 fact [flagged]: silent no, sources found, 50 tokens" in lines
    assert "  case 0 fact: injected yes, sources found, 40 tokens" in lines
    assert "None" not in report.replace("summary None", "").replace("message None", "")


def test_reminder_own_floor_rules_and_triggers():
    pairs = [ordinary(i, i, changed(), changed(candidate(1, .99), candidate(11, .6, rule_like=True)))
             for i in range(10)]
    f = case(1, "action")
    c = case(2, "correct_action")
    refused = case(3, "action", reason="after_boundary")
    action = case_arm(f, trigger="tool_call", reminders=[dict(row=1, position=[0], result=changed(
        candidate(1, .99, targets=["rule"]), candidate(11, .8, targets=["rule"], rule_like=True)))])
    correct = case_arm(c, trigger="omission", reminders=[dict(row=2, position=[], result=changed(
        candidate(1, .99), candidate(11, .8, rule_like=True)))])
    data = record(pairs, [(f, action), (c, correct), (refused, case_arm(refused, trigger="tool_call"))])
    data["arms"]["rule_patterns"] = dict(case_rows=1, case_missing=0, case_matching=1, random_rows=10, random_matching=2)
    table = reading.reading(data, 0)["reminder"]
    assert table["floor"] == .61
    counts(table["silence"], 5, 5)
    counts(table["triggers"]["tool_call"]["action"]["rule"]["all"], 1, 1, 1)
    counts(table["triggers"]["omission"]["correct_action"]["speaks"]["all"], 1, 1)
    assert table["patterns"]["random_matching"] == 2
    # The rule-like row's recorded rank is 11, and the higher row is ignored.
    assert table["case table"]["cases"][0]["tokens"] == 50


@pytest.mark.parametrize("k,n,expected", [
    (0, 10, [0, .3084971]), (5, 7, [.2904209, .9633074]),
    (10, 10, [.6915029, 1]), (9, 10, [.5549839, .9974714]),
])
def test_exact_intervals(k, n, expected):
    assert reading.interval(k, n) == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("n,k25,k80", [(5, 2, 4), (6, 2, 5), (7, 2, 6)])
def test_bar_rounding(n, k25, k80):
    tally = reading.count([F] * n)
    assert reading.bar(tally, 25, 100) == {"k": k25, "n": n, "verdict": "reached"}
    assert reading.bar(tally, 80, 100) == {"k": k80, "n": n, "verdict": "reached"}
    assert reading.bar(reading.count([F] * 4), 25, 100)["verdict"] == U
    assert reading.bar(tally, 90, 100, groups=4)["verdict"] == U


def test_voyage_same_questions_only():
    cases = []
    for i in range(4):
        f = case(i)
        cases.append((f, case_arm(f, recall(3), recall(2, 1), "question")))
    local = record(cases=cases)
    local["arms"]["cases_sha256"] = "a" * 64
    hosted = copy.deepcopy(local)
    hosted["arms"]["vectors"] = "voyage"
    hosted["arms"]["rows"][0]["reactive"]["vector"] = recall(4)
    hosted["arms"]["rows"][1]["reactive"]["vector"]["reason"] = "cache_miss"
    cases.append((f := case(4), case_arm(f, recall(3), recall(2, 1), "question")))
    for data, turn in ((local, 1004), (hosted, 2004)):  # the same number, another turn
        data["cases"].append({**f, "turn": turn})
        data["moments"].append(dict(turn=f["moment"], build_seconds=.1))
        data["arms"]["rows"].append(copy.deepcopy(cases[-1][1]))
    local["arms"]["rows"][2]["reactive"]["query"] = "turn_message"
    local["arms"]["rows"][3]["reactive"]["vector"]["reason"] = "no_vectors"
    local["arms"]["rows"][0]["reason"] = stage0.prompt.NO_ROOM  # the turn's prompt; the question was asked all the same
    assert reading.reading(local, 0, hosted)["voyage"]["questions"] == [
        {"case": 0, "target": "sources", "local": 1, "hosted": 4}]
    for other in ("b" * 64, None):  # a case number alone names no question
        hosted["arms"]["cases_sha256"] = other
        with pytest.raises(RehearsalError, match="one case file"):
            reading.reading(local, 0, hosted)
    del hosted["arms"]["cases_sha256"], local["arms"]["cases_sha256"]
    with pytest.raises(RehearsalError, match="one case file"):
        reading.reading(local, 0, hosted)


def test_each_measurement_is_read_against_its_own_prompt():
    wanted = changed(candidate(1, .9, targets=["sources"]))
    plain = {"out_of_prompt": True, "sources_in_tail": 0}
    held = {"out_of_prompt": False, "sources_in_tail": 1}
    shapes = [  # the prompt with the question, the prompt with the turn, what is pushed, more of the row
        (held, plain, wanted, {}),
        (plain, held, wanted, {}),
        (plain, plain, changed(in_prompt=["sources"]), {}),
        ({"reason": stage0.prompt.NO_ROOM}, {**plain, "touches_case": True}, wanted, {}),
        (plain, {"reason": stage0.prompt.NO_ROOM}, None, {"reason": stage0.prompt.NO_ROOM}),
        (plain, None, None, {"reason": "empty_query"}),
        ({"reason": stage0.prompt.NO_ROOM}, None, None, {"reason": "empty_query"}),
        ({**plain, "touches_case": True}, None, wanted, {}),  # a record from before `prompt`
        ({**plain, "said_in_prompt": ["sources"]}, plain, wanted, {}),
        (plain, {**plain, "said_in_prompt": ["sources"]}, wanted, {})]
    cases = []
    for i, (asked, turn, part, extra) in enumerate(shapes):
        f = case(i, **asked)
        cases.append((f, case_arm(f, recall(1), recall(1), "question", **({"changed": part} if part else {}),
                                  **({"prompt": turn} if turn else {}), **extra)))
    pairs = [ordinary(n, n % 2, changed(), changed()) for n in range(4)]
    data = reading.reading(record(pairs, cases), 0)
    assert [c["vector"]["sources"]["state"] for c in data["reactive"]["facts"]] == [
        P, F, F, "not measured", F, F, "not measured", F, P, F]
    table = data["changed"]["case table"]["cases"]
    assert [c["sources"]["state"] for c in table] == [F, P, P, F, *["not measured"] * 4, F, P]
    assert [c["sources"].get("reason") for c in table[4:8]] == [stage0.prompt.NO_ROOM, "empty_query", "empty_query", "missing"]
    assert [c["flagged"] for c in table] == [False] * 3 + [True] + [False] * 6


def test_stub_vectors_are_no_measurement(tmp_path):
    data = record([ordinary(1, 0, changed(), changed()), ordinary(2, 1, changed(), changed())])
    good, stub, out = tmp_path / "good.json", tmp_path / "stub.json", tmp_path / "out"
    data["arms"]["cases_sha256"] = "a" * 64
    good.write_text(json.dumps(data))
    data["arms"].update(vectors="voyage", query_cache="stub")
    stub.write_text(json.dumps(data))
    for first, second in ((stub, None), (good, stub)):
        with pytest.raises(RehearsalError, match="stub query vectors"):
            reading.run(SimpleNamespace(record=first, partial=None, voyage_record=second, split_seed=0, out=out))
        assert not out.exists()


@pytest.mark.parametrize("legacy_block", [False, True])
def test_command_closed_schema(tmp_path, legacy_block):
    data = record([ordinary(1, 0, changed(), changed()), ordinary(2, 1, changed(), changed())])
    if not legacy_block:
        for row in data["arms"]["rows"]:
            del row["block"]
    source, output = tmp_path / "input.json", tmp_path / "output"
    source.write_text(json.dumps(data))
    args = ["stage0-read", "--record", str(source), "--split-seed", "0", "--out", str(output)]
    assert run.main(args) == 0
    assert sorted(p.name for p in output.iterdir()) == ["stage0-reading.json", "stage0-reading.txt"]
    value = json.loads((output / "stage0-reading.json").read_text())
    read.validate(value, reading.PUBLIC, "output")
    assert ("built" in value) is legacy_block
    report = (output / "stage0-reading.txt").read_text()
    assert len(report.splitlines()) <= 150
    assert "1 of 1" in report and reading.LOCAL in report and reading.GROUPS in report
    with pytest.raises(SystemExit) as exc:
        run.main(args)
    assert exc.value.code == 2
    for bad in (dict(data, surprise="private"), {k: v for k, v in data.items() if k != "arms"}):
        source.write_text(json.dumps(bad))
        args[-1] = str(tmp_path / "refused")
        with pytest.raises(SystemExit) as exc:
            run.main(args)
        assert exc.value.code == 2
        assert not Path(args[-1]).exists()


def planned():
    """A whole record of twelve cases, a moment each, and fourteen groups of five turns; the later a group, the louder."""
    cases = []
    for i in range(12):
        f = case(i, "fact" if i < 6 else "no_answer")
        cases.append((f, case_arm(f, recall(1), recall(1), changed=changed(candidate(1, 0.9, targets=["sources"]) if i < 6 else
                                                                           candidate(1, 0.1)))))
    groups = [[5000 + 10 * g + k for k in range(5)] for g in range(14)]
    pairs = [ordinary(turn, g, changed(candidate(1, 0.4 + 0.03 * g)), changed(candidate(1, 0.3 + 0.03 * g, rule_like=True)))
             for g, turns in enumerate(groups) for turn in turns]
    for f, row in pairs:
        f["moment"] = row["moment"] = groups[row["group"]][0]
        row["ungrouped"] = False
    whole = record(pairs, cases)
    whole["moments"] = [dict(turn=t, build_seconds=0.1) for t in [*(1000 + i for i in range(12)), *(g[0] for g in groups)]]
    whole["sample"] = {"groups": groups}
    return whole


def cut_at(whole, done):
    part = copy.deepcopy(whole)
    part["moments"] = part["moments"][:done]
    kept = {m["turn"] for m in part["moments"]}
    for holder, key in ((part, "cases"), (part, "ordinary"), (part["arms"], "rows")):
        holder[key] = [row for row in holder[key] if row["moment"] in kept]
    return {**part, "complete": False, "rebuilds": {"done": done, "of": 26, "cases": 12}}


def verdicts(data, name):
    part = data[name]
    return [bar["verdict"] for bar in (*part.get("recall bars", ()), *([part["no answer bar"]] if "no answer bar" in part else ()))]


def test_a_record_cut_short_gives_no_verdict_that_the_whole_one_may_not_give():
    """At every cut: no floor before all of HALF A is there, no bar before all its cases or groups are; and once they are,
    the whole run's own."""
    whole = planned()
    full = reading.reading(whole, 6)
    a, b = full["split"]["A"], full["split"]["B"]
    assert max(b) > max(a) > min(b) and full["changed"]["floor"] is not None and full["reactive"]["time bar"] == "reached"
    assert set(verdicts(full, "reactive")) == {"reached"} and full["changed"]["bar"]["verdict"] != U
    for done in range(1, 27):
        part = reading.reading(cut_at(whole, done), 6)
        read.validate(part, reading.PUBLIC, "stage0-reading.json")
        lines = reading.text(part)
        assert part["split"] == full["split"] and part["partial"]["done"] == done
        assert (part["reactive"]["time bar"], *verdicts(part, "reactive")) == (
            (U, U, U) if done < 12 else (full["reactive"]["time bar"], *verdicts(full, "reactive"))), done
        ready = done - 12 > max(a)
        for name in ("changed", "reminder"):
            assert part[name]["floor"] == (full[name]["floor"] if ready else None) and ("no floor" in part[name]) is not ready
            if ready:
                assert part[name]["bar"]["verdict"] == (full[name]["bar"]["verdict"] if done == 26 else U)
        assert lines.count(reading.INCOMPLETE) == (0 if ready else 2) and "No floor from" not in lines
        if ready:
            assert verdicts(part, "changed") == verdicts(full, "changed")
    late = cut_at(whole, 26)  # the groups' moments stand among the cases': the floor is known before all cases are
    late["rebuilds"] = {"done": 26, "of": 28, "cases": 28}
    part = reading.reading(late, 6)
    assert part["changed"]["floor"] is not None and set(verdicts(part, "changed")) == {U} == set(verdicts(part, "reactive"))
    assert "no floor" not in full["changed"] and "partial" not in full
