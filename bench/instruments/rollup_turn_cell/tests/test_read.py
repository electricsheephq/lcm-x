"""Approved bars tested against synthetic, clock-free observations."""

import json

import pytest

from bench.instruments.rollup_turn_cell import read
from bench.instruments.rollup_turn_cell.run import ARMS, BASE, DEFAULTS

BASE_COMMIT = "a" * 40
CANDIDATE_COMMIT = "b" * 40
FIXTURE = dict(pending_events=0, stale_days=30, other_rows=0)
HARNESS_HASH = "c" * 64
DAY_ROWS = dict(expected_day_rows=60, final_day_rows=61, final_fixture_day_rows=60)


def hold(lock, hold_ms, cycle=1, thread=1, start=0, end=0.25):
    return dict(lock=lock, hold_ms=hold_ms, cycle=cycle, thread=thread, start=start, end=end)


@pytest.fixture
def arms():
    result = {}
    cycles = range(1, DEFAULTS["cycles"] + 1)
    for position, name in enumerate(ARMS):
        on = name == "on"
        rows = {
            "turns": [dict(cycle=c, turn=t, hook_ms=10.0, build_in_flight=on and t <= 20)
                      for c in cycles for t in range(1, 41)],
            "compactions": [dict(cycle=c, index=i, compress_ms=100.0,
                                 model_calls=position + i, nodes_published=i,
                                 build_in_flight=on and i == 1)
                            for c in cycles for i in range(1, 5)],
            "builds": [dict(cycle=c, calls=[dict(start=1, end=2, thread=1)], origin="turn", record=None)
                       for c in cycles for _ in range(20)] if on else [],
            "holds": [hold("write", 1), hold("dag", 1)],
            "passes": [],
        }
        children = [dict(cycle=c, kind="regular", started_ns=c * 10 + position,
                         load_1m=2.0, traceback=False, returncode=0, fixture=FIXTURE.copy(),
                         harness_sha256=HARNESS_HASH, **DAY_ROWS) for c in cycles]
        limited = {}
        if on:
            children.append(dict(cycle=5, kind="timeout", started_ns=100,
                                 load_1m=2.0, traceback=False, returncode=0, fixture=FIXTURE.copy(),
                                 harness_sha256=HARNESS_HASH, **DAY_ROWS))
            limited = {"builds": [dict(cycle=5, calls=[dict(thread=1, start=1.0, end=2.0,
                                                          timeout_s=1.0, timed_out=True)])],
                       "turns": [{"hook_ms": 100000}],
                       "compactions": [dict(compress_ms=100000, model_calls=100, nodes_published=100)]}
        commit = BASE_COMMIT if name in BASE else CANDIDATE_COMMIT
        result[name] = read.Arm(
            meta={**DEFAULTS, "git_commit": commit, "git_checkout": True, "git_clean": True,
                  "children": children, "lookback": False,
                  "arm": name, "rollup_builds_per_turn": int(on)},
            rows=rows, limited=limited,
        )
    return result


def verdict(arms, capsys, exit_code, *, gate=None, candidate=CANDIDATE_COMMIT):
    assert read.report(arms, BASE_COMMIT[:9], candidate) == exit_code
    lines = capsys.readouterr().out.splitlines()
    if gate:
        assert any(line.startswith(gate + " — ") for line in lines)
    outcomes = [line for line in lines if line.startswith("Outcome: ")]
    assert len(outcomes) == 1
    expected = {0: "PASS", 1: "FAIL", 3: "VOID"}[exit_code]
    assert outcomes[0].startswith(f"Outcome: {expected}")
    return lines


def set_time(arm, table, key, time_ms):
    for row in arm.rows[table]:
        row[key] = time_ms


def test_all_gates_pass_and_timeout_does_not_enter_percentiles(arms, capsys):
    lines = verdict(arms, capsys, 0)
    assert [line.split(" — ")[0] for line in lines if line.startswith("G")] == [
        *(f"G{i} PASS" for i in range(1, 7)), "G7 not measured", "G8 not measured", "G9 PASS",
    ]
    assert all(line.endswith("candidate has no look-back code") for line in lines if "not measured" in line)
    assert any(line.startswith("on timeout cycle") and "1/1" in line for line in lines)


@pytest.mark.parametrize(("off", "code", "label"), [(11.0, 0, "PASS"), (11.01, 1, "FAIL")])
def test_g1_hook_floor(arms, capsys, off, code, label):
    for name in read.OFF:
        set_time(arms[name], "turns", "hook_ms", off)
    verdict(arms, capsys, code, gate=f"G1 {label}")


@pytest.mark.parametrize(("base", "off"), [((7, 10), (12, 12)), ((10, 10), (9, 14))])
def test_g1_uses_larger_spread_from_same_arm_repeats(arms, capsys, base, off):
    for name, value in zip(read.CONTROLS, (*base, *off), strict=True):
        set_time(arms[name], "turns", "hook_ms", value)
    verdict(arms, capsys, 0, gate="G1 PASS")


@pytest.mark.parametrize(("on", "code", "label"), [(30.0, 0, "PASS"), (30.01, 1, "FAIL")])
def test_g2_uses_larger_off_and_its_spread(arms, capsys, on, code, label):
    set_time(arms["off-2"], "turns", "hook_ms", 15)
    set_time(arms["on"], "turns", "hook_ms", on)
    verdict(arms, capsys, code, gate=f"G2 {label}")


def test_g2_ignores_base_noise_and_has_no_one_ms_floor(arms, capsys):
    set_time(arms["base-1"], "turns", "hook_ms", 5)
    set_time(arms["on"], "turns", "hook_ms", 20.01)
    verdict(arms, capsys, 1, gate="G2 FAIL")


@pytest.mark.parametrize(("off", "on", "code", "faster_note"), [
    (100, 124.9, 0, False), (100, 125, 0, False), (100, 125.1, 1, False),
    (100, 99, 0, False), (100, 75, 0, False), (100, 74.99, 0, True),
    (140, 170, 0, False), (140, 180, 0, False), (140, 180.01, 1, False),
    (140, 100, 0, False), (140, 99.99, 0, True),
])
def test_g3_one_sided_allowance_with_25_ms_floor(arms, capsys, off, on, code, faster_note):
    set_time(arms["off-2"], "compactions", "compress_ms", off)
    set_time(arms["on"], "compactions", "compress_ms", on)
    lines = verdict(arms, capsys, code, gate=f"G3 {'FAIL' if code else 'PASS'}")
    g3 = next(line for line in lines if line.startswith("G3 "))
    assert f"on p95 {on:.3f} ms, larger off p95 {off:.3f} ms, on minus off {on - off:+.3f} ms, allowance " in g3
    assert ("on is faster than the larger off by more than the allowance" in g3) is faster_note
    if faster_note:
        assert "reported, not failed" in g3
        assert g3.endswith(
            "on: 16 compactions, 104 model calls, 40 nodes published | "
            "off-1: 16 compactions, 72 model calls, 40 nodes published | "
            "off-2: 16 compactions, 88 model calls, 40 nodes published"
        )


def test_g3_uses_base_noise(arms, capsys):
    set_time(arms["base-1"], "compactions", "compress_ms", 60)
    set_time(arms["on"], "compactions", "compress_ms", 130)
    verdict(arms, capsys, 0, gate="G3 PASS")


def test_g3_has_no_percentage_floor(arms, capsys):
    for arm, time_ms in zip(ARMS, (4999, 5000, 4999, 5000, 5060), strict=True):
        set_time(arms[arm], "compactions", "compress_ms", time_ms)
    verdict(arms, capsys, 1, gate="G3 FAIL")


@pytest.mark.parametrize("arm", ["base-1", "base-2", "off-1", "off-2", "on"])
def test_g3_requires_all_arms_and_g9_requires_only_controls(arms, capsys, arm):
    arms[arm].rows["compactions"].clear()
    lines = verdict(arms, capsys, 3, gate="G3 VOID")
    g9_status = "PASS" if arm == "on" else "VOID"
    assert any(line.startswith(f"G9 {g9_status} — ") for line in lines)


@pytest.mark.parametrize(("off", "code", "label"), [
    ((124.9, 124.9), 0, "PASS"), ((125, 125), 0, "PASS"), ((125, 125.1), 1, "FAIL"),
])
def test_g9_compares_larger_off_with_larger_base(arms, capsys, off, code, label):
    for arm, time_ms in zip(read.CONTROLS, (99, 100, *off), strict=True):
        set_time(arms[arm], "compactions", "compress_ms", time_ms)
    verdict(arms, capsys, code, gate=f"G9 {label}")


@pytest.mark.parametrize("controls", [(60, 100, 129, 130), (99, 100, 90, 130)])
def test_g9_uses_larger_control_noise(arms, capsys, controls):
    for arm, time_ms in zip(read.CONTROLS, controls, strict=True):
        set_time(arms[arm], "compactions", "compress_ms", time_ms)
    lines = verdict(arms, capsys, 0, gate="G9 PASS")
    assert any(line.startswith("G9 PASS — ") and "allowance 40.000 ms" in line for line in lines)


@pytest.mark.parametrize("margin", [-5.1, -5, -4.9, -1.1, -1, -0.9, 0, 0.9, 1, 1.1, 4.9, 5, 5.1])
def test_gate_margins_and_strict_note_boundary(arms, capsys, margin):
    for name in read.OFF:
        set_time(arms[name], "turns", "hook_ms", 11 - margin)
        set_time(arms[name], "compactions", "compress_ms", 125 - margin)
    set_time(arms["on"], "compactions", "compress_ms", 150 - 2 * margin)
    lines = verdict(arms, capsys, 1 if margin < 0 else 0)
    status = "FAIL" if margin < 0 else "PASS"
    for name, limit in (("G1", 1), ("G3", 5), ("G9", 5)):
        line = next(line for line in lines if line.startswith(f"{name} "))
        assert line.startswith(f"{name} {status} — ")
        note = f" (within {limit} ms of its bar)" if abs(margin) < limit else ""
        assert line.endswith(f"margin {margin:+.3f} ms{note}")


def test_report_sums_compaction_work_in_regular_cycles_for_every_arm(arms, capsys):
    lines = verdict(arms, capsys, 0)
    for name, calls in zip(ARMS, (40, 56, 72, 88, 104), strict=True):
        assert f"{name} compaction work — 16 compactions, {calls} model calls, 40 nodes published" in lines


def test_compaction_rows_without_work_counts_keep_their_verdict(arms, capsys):
    for row in arms["on"].rows["compactions"]:
        del row["model_calls"], row["nodes_published"]
    lines = verdict(arms, capsys, 0, gate="G3 PASS")
    assert "on compaction work — 16 compactions, n/a model calls, n/a nodes published" in lines


@pytest.mark.parametrize("lock", ["dag", "write"])
def test_g4_overlap_in_same_thread_fails_both_locks(arms, capsys, lock):
    arms["on"].rows["holds"].append(hold(lock, 100, start=1.5, end=1.6))
    verdict(arms, capsys, 1, gate="G4 FAIL")


@pytest.mark.parametrize(("lock", "hold_ms", "code"), [("write", 249, 0), ("write", 250, 1), ("dag", 500, 0)])
def test_g4_write_max_is_exclusive_and_dag_max_is_report_only(arms, capsys, lock, hold_ms, code):
    arms["on"].rows["holds"].append(hold(lock, hold_ms))
    verdict(arms, capsys, code, gate=f"G4 {'FAIL' if code else 'PASS'}")


def test_g4_checks_timeout_cycle_separately_and_ignores_other_threads(arms, capsys):
    arms["on"].limited["holds"] = [hold("dag", 50, cycle=5, thread=2, start=1.1, end=1.15)]
    verdict(arms, capsys, 0, gate="G4 PASS")
    arms["on"].limited["holds"][0]["thread"] = 1
    verdict(arms, capsys, 1, gate="G4 FAIL")


@pytest.mark.parametrize("lock", ["dag", "write"])
def test_g4_requires_both_locks_in_each_arms_regular_cycles(arms, capsys, lock):
    on = arms["on"]
    on.rows["holds"] = [row for row in on.rows["holds"] if row["lock"] != lock]
    on.limited["holds"] = [hold(lock, 1, cycle=5)]
    lines = verdict(arms, capsys, 3, gate="G4 VOID")
    assert any(f"on missing {lock} holds" in line for line in lines)


@pytest.mark.parametrize("gap", ["short_cycle", "low_overlap", "no_compaction", "off_turn", "base_turn"])
def test_g5_voids_missing_exercise(arms, capsys, gap):
    if gap == "short_cycle":
        arms["on"].rows["builds"].pop()
    elif gap == "low_overlap":
        arms["on"].rows["turns"][0]["build_in_flight"] = False
        arms["on"].rows["turns"][60]["build_in_flight"] = True
    elif gap == "no_compaction":
        arms["on"].rows["compactions"][0]["build_in_flight"] = False
    else:
        arms[gap.split("_")[0] + "-1"].rows["builds"] = arms["on"].rows["builds"][:1]
    verdict(arms, capsys, 3, gate="G5 VOID")


def test_g5_allows_builds_triggered_by_compaction_for_base_and_off(arms, capsys):
    for name in read.CONTROLS:
        arms[name].rows["builds"] = [{**arms["on"].rows["builds"][0], "origin": "compaction"}]
    verdict(arms, capsys, 0, gate="G5 PASS")


@pytest.mark.parametrize("bad_child", [{"load_1m": 2.01}, {"traceback": True}])
def test_g6_checks_every_child_including_timeout(arms, capsys, bad_child):
    arms["on"].meta["children"][-1].update(bad_child)
    verdict(arms, capsys, 3, gate="G6 VOID")


def test_three_cycles_is_a_rehearsal(arms, capsys):
    arms["base-1"].meta["cycles"] = 3
    arms["base-1"].meta["children"].pop()
    assert "rehearsal, not a reading" in verdict(arms, capsys, 3, gate="G6 VOID")[-1]


@pytest.mark.parametrize("fixture", [
    None, {**FIXTURE, "pending_events": 1}, {**FIXTURE, "stale_days": 29}, {**FIXTURE, "other_rows": 1},
])
def test_child_fixture_counts_void_a_full_size_reading(arms, capsys, fixture):
    child = arms["on"].meta["children"][-1]
    if fixture is None:
        del child["fixture"]
    else:
        child["fixture"] = fixture
    set_time(arms["on"], "turns", "hook_ms", 99)
    lines = verdict(arms, capsys, 3, gate="G2 FAIL")
    assert "on timeout cycle 5 fixture counts" in lines[-1]


def test_small_fixture_has_only_the_rehearsal_reason(arms, capsys):
    arms["base-1"].meta["nodes"] = 12
    arms["base-1"].meta["children"][0]["fixture"]["stale_days"] = 12
    assert verdict(arms, capsys, 3)[-1] == "Outcome: VOID — rehearsal, not a reading"


@pytest.mark.parametrize(("void_arm", "bad_gate", "code"), [
    ("base-1", "G5", 1), ("off-1", "G5", 3), ("base-1", "G6", 1), ("off-1", "G6", 3),
])
def test_fail_outranks_void_only_with_valid_comparison_arms(arms, capsys, void_arm, bad_gate, code):
    set_time(arms["on"], "turns", "hook_ms", 99)
    if bad_gate == "G5":
        arms[void_arm].rows["builds"] = arms["on"].rows["builds"][:1]
    else:
        arms[void_arm].meta["children"][0]["traceback"] = True
    lines = verdict(arms, capsys, code, gate="G2 FAIL")
    assert any(line.startswith(f"{bad_gate} VOID") for line in lines)


@pytest.mark.parametrize(("base_arm", "child_update", "code", "g6_status"), [
    ("base-1", {"traceback": True}, 3, "VOID"),
    ("base-1", {}, 1, "PASS"),
    ("base-2", {"load_1m": 2.01}, 3, "VOID"),
])
def test_g3_fail_outranks_void_only_with_valid_arms(arms, capsys, base_arm, child_update, code, g6_status):
    set_time(arms["on"], "compactions", "compress_ms", 130)
    arms[base_arm].meta["children"][0].update(child_update)
    lines = verdict(arms, capsys, code, gate="G3 FAIL")
    assert any(line.startswith(f"G6 {g6_status} — ") for line in lines)


@pytest.mark.parametrize("bad_gate", ["G5", "G6"])
@pytest.mark.parametrize(("void_arm", "code"), [("base-1", 3), ("off-1", 3), ("on", 1)])
def test_g9_fail_outranks_void_only_with_valid_controls(arms, capsys, bad_gate, void_arm, code):
    for name in read.OFF:
        set_time(arms[name], "compactions", "compress_ms", 130)
    if bad_gate == "G5":
        if void_arm == "on":
            arms["on"].rows["builds"].pop()
        else:
            arms[void_arm].rows["builds"] = arms["on"].rows["builds"][:1]
    else:
        arms[void_arm].meta["children"][0]["traceback"] = True
    lines = verdict(arms, capsys, code, gate="G9 FAIL")
    assert any(line.startswith(f"{bad_gate} VOID — ") for line in lines)


@pytest.mark.parametrize("gate_fails", [False, True])
def test_uncapped_timeout_cycle_only_voids_without_a_valid_fail(arms, capsys, gate_fails):
    arms["on"].limited["builds"][0]["calls"][0]["timed_out"] = False
    if gate_fails:
        set_time(arms["on"], "turns", "hook_ms", 99)
    lines = verdict(arms, capsys, 1 if gate_fails else 3)
    assert ("on timeout cycle did not exercise a capped call" in lines[-1]) == (not gate_fails)


def test_noninterleaved_rounds_void_even_with_a_failed_gate(arms, capsys):
    arms["base-1"].meta["children"][0]["started_ns"] = 25
    set_time(arms["on"], "turns", "hook_ms", 99)
    assert "regular cycles were not interleaved by round" in verdict(arms, capsys, 3, gate="G2 FAIL")[-1]


@pytest.mark.parametrize(("invalid", "error"), [
    ("spacing", "'spacing'"), ("hook_ms", "'hook_ms'"), ("turn", "'turn'"),
    ("git_commit", "'int' object has no attribute 'startswith'"),
])
def test_reader_voids_an_arm_with_invalid_metadata_or_rows(arms, tmp_path, capsys, invalid, error):
    arm = arms["base-1"]
    if invalid == "spacing":
        del arm.meta[invalid]
    elif invalid == "git_commit":
        arm.meta[invalid] = 123
    else:
        del arm.rows["turns"][0][invalid]
    set_time(arms["on"], "turns", "hook_ms", 99)
    folders = []
    for name, arm in arms.items():
        folder = tmp_path / name
        folder.mkdir()
        (folder / "meta.json").write_text(json.dumps(arm.meta))
        (folder / "DONE").touch()
        for pane, rows in ((folder, arm.rows), (folder / "timeout", arm.limited)):
            if rows:
                pane.mkdir(exist_ok=True)
                for table in read.TABLES:
                    (pane / f"{table}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows.get(table, [])))
        folders.append(str(folder))
    assert read.main(["--base-commit", BASE_COMMIT, "--candidate-commit", CANDIDATE_COMMIT, *folders]) == 3
    output = capsys.readouterr().out
    assert "Outcome: VOID — could not parse arm" in output
    assert error in output
    assert "FAIL" not in output


def test_report_includes_overlap_and_reports_off_minus_base_compaction_p95_in_g9(arms, capsys):
    for name, value in zip(read.CONTROLS, (70, 90, 99, 100), strict=True):
        set_time(arms[name], "compactions", "compress_ms", value)
    lines = verdict(arms, capsys, 0)
    assert any(line.startswith("on commit") and line.endswith("80 turns and 4 compactions") for line in lines)
    assert any(line.startswith("G9 PASS — ") and "off minus base +10.000 ms, allowance 25.000 ms" in line
               for line in lines)
    assert not any(line.startswith("Larger off minus larger base compaction p95") for line in lines)


@pytest.mark.parametrize(("hash_value", "reason"), [
    (None, "on timeout cycle 5 harness hash is missing"),
    ("d" * 64, "harness hashes differ between children"),
])
def test_missing_or_different_child_harness_hash_voids_even_with_a_failed_gate(arms, capsys, hash_value, reason):
    child = arms["on"].children("timeout")[0]
    if hash_value is None:
        del child["harness_sha256"]
    else:
        child["harness_sha256"] = hash_value
    set_time(arms["on"], "turns", "hook_ms", 99)
    assert reason in verdict(arms, capsys, 3, gate="G2 FAIL")[-1]


@pytest.mark.parametrize(("change", "reason"), [
    ({"git_commit": "c" * 40}, "commit does not match the arm pin"),
    ({"git_checkout": False}, "is not a git checkout"),
    ({"git_clean": False}, "has local changes"),
])
def test_invalid_tree_voids_reading_even_with_a_failed_gate(arms, capsys, change, reason):
    arms["base-1"].meta.update(change)
    set_time(arms["on"], "turns", "hook_ms", 99)
    lines = verdict(arms, capsys, 3, gate="G2 FAIL")
    assert reason in lines[-1]


@pytest.mark.parametrize("candidate", [BASE_COMMIT[:9], BASE_COMMIT])
def test_equal_base_and_candidate_voids_reading(arms, capsys, candidate):
    for name in (*read.OFF, "on"):
        arms[name].meta["git_commit"] = BASE_COMMIT
    lines = verdict(arms, capsys, 3, candidate=candidate)
    assert lines[0] == f"Base commit {BASE_COMMIT[:9]}, candidate commit {candidate}"
    assert "base and candidate commits must differ" in lines[-1]


def test_reader_requires_both_commit_options_and_a_nine_character_prefix(capsys):
    for flags in ([], ["--base-commit", BASE_COMMIT],
                  ["--base-commit", BASE_COMMIT[:8], "--candidate-commit", CANDIDATE_COMMIT]):
        with pytest.raises(SystemExit) as exc:
            read.main([*flags, *ARMS])
        assert exc.value.code == 2
    assert "at least 9 hexadecimal characters" in capsys.readouterr().err


@pytest.fixture
def lookback_arms(arms):
    on = arms["on"]
    on.meta["lookback"] = True
    on.meta["children"].append(dict(cycle=6, kind="idle", started_ns=101, load_1m=2.0,
                                    traceback=False, returncode=0, fixture=FIXTURE.copy(),
                                    harness_sha256=HARNESS_HASH, **DAY_ROWS))
    on.rows["passes"] = [dict(cycle=c, discovery_finished=False, own_ms=99.99, wall_ms=3000)
                         for c in range(1, 5)]
    on.rows["passes"].append(dict(cycle=1, discovery_finished=True, own_ms=1000))
    on.limited["passes"] = [dict(cycle=5, discovery_finished=False, own_ms=1000)]
    on.idle["passes"] = [
        dict(cycle=6, discovery_finished=True, wall_ms=19.99, frontier_reads=0, builds_started=0)
        for _ in range(20)
    ]
    on.idle["passes"].append(dict(cycle=6, discovery_finished=False, wall_ms=1000,
                                   frontier_reads=2, builds_started=1))
    on.idle["turns"] = [{"hook_ms": 100000}]
    return arms


def test_lookback_gates_use_their_own_passes(lookback_arms, capsys):
    lines = verdict(lookback_arms, capsys, 0, gate="G7 PASS")
    assert [line.split(" — ")[0] for line in lines if line.startswith("G")] == [
        f"G{i} PASS" for i in range(1, 10)
    ]


@pytest.mark.parametrize("expected_days", [30, 60.0, None])
def test_child_expected_day_count_voids_a_full_size_reading(lookback_arms, capsys, expected_days):
    child = lookback_arms["on"].children()[1]
    child.update(final_day_rows=31, final_fixture_day_rows=30)
    if expected_days is None:
        del child["expected_day_rows"]
    else:
        child["expected_day_rows"] = expected_days
    lines = verdict(lookback_arms, capsys, 3)
    assert f"on regular cycle 2 expected_day_rows {expected_days!r} (expected 60)" in lines[-1]


@pytest.mark.parametrize(("exercised", "code", "label"), [
    (True, 1, "FAIL"), (False, 3, "VOID"),
])
def test_g7_own_time_bar_and_missing_regular_cycle(lookback_arms, capsys, exercised, code, label):
    passes = lookback_arms["on"].rows["passes"]
    if exercised:
        passes[0]["own_ms"] = 100
    else:
        passes.pop(1)
    verdict(lookback_arms, capsys, code, gate=f"G7 {label}")


@pytest.mark.parametrize("total", [59, 60])
@pytest.mark.parametrize("own_ms", [99.99, 100])
def test_g7_voids_a_regular_cycle_missing_fixture_day_rows(lookback_arms, capsys, total, own_ms):
    on = lookback_arms["on"]
    on.children()[1].update(final_day_rows=total, final_fixture_day_rows=59)
    on.rows["passes"][1]["own_ms"] = own_ms
    lines = verdict(lookback_arms, capsys, 3, gate="G7 VOID")
    assert f"G7 VOID — cycle 2: 59/60 fixture days have rows ({total} day rows total)" in lines
    assert any(line.startswith("G8 PASS — ") for line in lines)


@pytest.mark.parametrize(("change", "code", "label"), [
    ({"wall_ms": 20}, 1, "FAIL"),
    ({"frontier_reads": 1}, 1, "FAIL"),
    ({"builds_started": 1}, 3, "VOID"),
    ({}, 3, "VOID"),
])
def test_g8_wall_time_frontier_reads_builds_and_minimum_passes(lookback_arms, capsys, change, code, label):
    passes = lookback_arms["on"].idle["passes"]
    if change:
        for row in passes[:2]:
            row.update(change)
    else:
        passes.pop(0)
    verdict(lookback_arms, capsys, code, gate=f"G8 {label}")


@pytest.mark.parametrize("failing_gate", ["G7", "G8"])
@pytest.mark.parametrize("invalid_on", [False, True])
def test_lookback_failure_outranks_other_void_only_if_on_is_valid(lookback_arms, capsys, failing_gate, invalid_on):
    on = lookback_arms["on"]
    if failing_gate == "G7":
        on.rows["passes"][0]["own_ms"] = 100
        on.idle["passes"][0]["builds_started"] = 1
        void_gate = "G8"
    else:
        on.rows["passes"].pop(0)
        on.idle["passes"][0]["frontier_reads"] = 1
        void_gate = "G7"
    if invalid_on:
        on.meta["children"][0]["traceback"] = True
    lines = verdict(lookback_arms, capsys, 3 if invalid_on else 1, gate=f"{failing_gate} FAIL")
    assert any(line.startswith(f"{void_gate} VOID — ") for line in lines)
