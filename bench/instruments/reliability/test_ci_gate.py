"""#1588 exact-cell gate promotions; no host process or message payloads needed."""
import json
import subprocess
import sys

import pytest

from bench.instruments.reliability import cells, ci, report


def rows_for(cell, host, transport, failed):
    lane = None if transport == "in-process" else transport
    rows = [{"cell": cid, "host": host, "plugin_sha": "fixture", "verdict": "PASS", "targets": [],
             **({"transport": lane} if lane else {})} for cid in ci.expected_cells(lane)]
    targets = {c["id"]: c["targets"] for c in cells.select("all", extra=cells.continuity_cells())}
    for row in rows:
        if row["cell"].startswith("p8-control/") and row["cell"] != "p8-control/none":
            row.update(verdict="FAIL", failed_bars={"B9": {}})
        if row["cell"] == cell:
            row.update(verdict="FAIL", targets=targets[cell], failed_bars={bar: {} for bar in failed})
    return rows


CI_HOST_NAMES = list(json.loads(ci.CI_HOSTS.read_text())["hosts"])
# #3586: issues whose bars were declared only on hosts that the Hermes 1.0.3 floor retired.
RETIRED = {534, 821, 861, 871, 1501, 1506, 1508, 1797, 1799, 2624}
PROTECTED = {871, 1506, 1508, 2624}  # open: kept in ISSUES with no bars, so triage never closes them (AGENTS.md)
FIXTURE_HOST = "fixture-host"


@pytest.fixture
def fixture_2624(monkeypatch):
    """#2624's retired declaration, moved to a fixture host so the per-host and reply-fault paths stay tested."""
    monkeypatch.setitem(cells.ISSUES, 2624, (("B1", "B2"), ""))
    monkeypatch.setitem(cells.ISSUE_HOSTS, 2624, ("fixture-",))
    monkeypatch.setitem(cells.ISSUE_TRANSPORTS, 2624, ("acp-process",))


@pytest.mark.parametrize("host", CI_HOST_NAMES)
@pytest.mark.parametrize("cell", list(ci.CELL_GATE))
def test_each_promoted_bar_gates(cell, host):
    transport, bars = ci.CELL_GATE[cell]
    assert ci.in_gate_set(cell) and cell not in ci.NON_GATE
    for bar in bars:
        problems = ci.gate(rows_for(cell, host, transport, [bar]), RETIRED)
        assert len(problems) == 1 and f"uncovered bars ['{bar}']" in problems[0]


@pytest.mark.parametrize("open_issues", [set(), {871}])
@pytest.mark.parametrize("cell,accepted", [("crash-between-end-and-start/rotation", ("B1", "B2")),
                                           ("gateway-second-restart/rotation", ("B1", "B2", "B8"))])
def test_only_the_known_second_copy_after_a_crash_is_accepted(cell, accepted, open_issues):
    """One question is stored twice there (#871). Any other count, and every bar that is not accepted, still gates."""
    known = {**ci.ONE_VISIBLE_COPY, "externalized": {"deficit_rows": 0}}

    def problems(failed=accepted, twice=None, **b2):
        rows = rows_for(cell, FIXTURE_HOST, "in-process", failed)
        for row in rows:
            if row["cell"] == cell:
                row["numbers"] = {"B2": {**known, **b2}}
                row["failed_bars"]["B1"] = {"T05": {"expected": 1, "stored": 2}} if twice is None else twice
        return ci.gate(rows, open_issues)

    assert problems() == []
    wrong = [{key: None} for key in known] + [{key: known[key] + 1} for key in known if key != "externalized"] + [
        {"externalized": {"deficit_rows": 1}},                                       # a payload is gone
        {"surplus_rows": 60, "visible_surplus_rows": 60}, {"silent_surplus_rows": 1, "visible_surplus_rows": 0},
        {"twice": {}}, {"twice": {"reply T05": {"expected": 1, "stored": 2}}},       # the copy is no question
        {"twice": {"T05": {"expected": 1, "stored": 3}}}, {"twice": {"T05": {"expected": 1, "stored": 0}}},
        {"twice": {tag: {"expected": 1, "stored": 2} for tag in ("T05", "T06")}}]
    for case in wrong:
        found = problems(**case)
        assert len(found) == 1 and "uncovered bars ['B2ONE']" in found[0], case
    for bar in set(cells.BARS) - set(accepted):
        assert f"uncovered bars ['{bar}']" in problems(failed=(*accepted, bar))[0]


def test_retired_host_excuses_are_gone():
    assert cells.ISSUE_HOSTS == {}
    assert not RETIRED & set(cells.ISSUE_TRANSPORTS)
    assert not (RETIRED - PROTECTED) & set(cells.ISSUES) and RETIRED - PROTECTED <= set(cells.UNDECLARED_TARGETS)
    assert PROTECTED <= set(cells.ISSUES) and not PROTECTED & set(cells.UNDECLARED_TARGETS)
    assert all(cells.ISSUES[issue][0] == () for issue in PROTECTED)


PROTECTED_CASES = [(c["id"], transport) for c in cells.registry() if PROTECTED & set(c["targets"])
                   for transport in ("in-process", "acp-process")]


@pytest.mark.parametrize("host", CI_HOST_NAMES)
@pytest.mark.parametrize("cell,transport", PROTECTED_CASES)
def test_protected_open_issues_excuse_nothing(cell, transport, host):
    """Every failed bar of a cell they target stays uncovered with all four open, on both hosts and transports."""
    rows = rows_for(cell, host, transport, ["B1", "B2", "B4", "B8"])
    lane = ci.CELL_GATE.get(cell, (transport,))[0]
    problems = ci.gate(rows, PROTECTED)
    if lane != transport:  # an exact-cell gate on another lane: the row never gates, open targets or not
        assert problems == [] == ci.gate(rows, set())
    else:
        closed = ci.gate(rows, set())  # the same uncovered bars as with every target closed
        assert len(problems) == 1 and [p.split(" (targets")[0] for p in problems] == [p.split(" (targets")[0] for p in closed]


RETIRED_CASES = [(c["id"], transport) for c in cells.registry() if RETIRED & set(c["targets"]) and ci.in_gate_set(c["id"])
                 for transport in ("in-process", "acp-process")
                 if transport == ci.CELL_GATE.get(c["id"], (transport,))[0]]


@pytest.mark.parametrize("host", CI_HOST_NAMES)
@pytest.mark.parametrize("cell,transport", RETIRED_CASES)
def test_retired_issues_excuse_nothing_on_the_pinned_hosts(cell, transport, host):
    assert len(ci.gate(rows_for(cell, host, transport, ["B1", "B2"]), RETIRED)) == 1


@pytest.mark.parametrize("host", CI_HOST_NAMES)
def test_v103_non_gating_fails_keep_their_coverage(host):
    """The upstream-v1.0.3 matrix at 244bc758 passed with three FAILs: open #553 covers the merge-turn B2 on every
    host, and native-on-off rotation is outside the gate set."""
    rows = rows_for("crash-then-lcm-tool-in-merge-turn/rotation", host, "in-process", ["B2"])
    for row in rows:
        if row["cell"] in ("native-on-off/v0.23.3/rotation", "native-on-off/v0.24.3/rotation"):
            row.update(verdict="FAIL", failed_bars={"B8": {}})
    assert ci.gate(rows, {553}) == []
    assert len(ci.gate(rows, set())) == 1


def test_issue_hosts_scope_a_declaration_to_its_prefixes(monkeypatch):
    monkeypatch.setitem(cells.ISSUES, 1508, (("B1", "B2"), ""))
    monkeypatch.setitem(cells.ISSUE_HOSTS, 1508, ("fixture-",))
    cell = "overflow-recovery-restart/rotation"
    assert ci.gate(rows_for(cell, FIXTURE_HOST, "in-process", ["B1", "B2"]), {1508}) == []
    for host in CI_HOST_NAMES:
        assert len(ci.gate(rows_for(cell, host, "in-process", ["B1", "B2"]), {1508})) == 1


@pytest.mark.parametrize("shape", ["sole-user-tool-loop", "survival-fit", "survival-fit-older-turns"])
@pytest.mark.parametrize("mode", ["in-place", "rotation"])
def test_other_continuity_cells_never_gate(shape, mode):
    cell = f"continuity/{shape}/{mode}"
    assert not ci.in_gate_set(cell) and cell in ci.NON_GATE
    assert ci.gate(rows_for(cell, "upstream-uid", "acp-process", ["B1", "B2", "F4", "B9"]), set()) == []


def test_existing_gate_and_open_target_behavior_is_unchanged():
    cell = "baseline/in-place/acp"
    assert ci.in_gate_set(cell)
    rows = rows_for(cell, "ref-0.21.5", "in-process", ["B1"])
    assert len(ci.gate(rows, set())) == 1
    next(r for r in rows if r["cell"] == cell)["targets"] = [7]
    assert ci.gate(rows, {7}) == []


def test_error_reason_keeps_both_edges_without_changing_problem_counts():
    cell = "baseline/in-place/acp"
    rows = rows_for(cell, "ref-0.21.5", "in-process", ["B1"])
    row = next(r for r in rows if r["cell"] == cell)
    row["targets"] = [7]
    assert len(ci.gate(rows, set())) == 1
    assert ci.gate(rows, {7}) == []

    start, end = "START-MARKER", "END-MARKER"
    reason = start + "x" * (1000 - len(start) - len(end)) + end
    row.update(verdict="ERROR", reason=reason)
    problems = ci.gate(rows, {7})
    assert len(problems) == 1
    assert start in problems[0] and end in problems[0] and " ... " in problems[0]
    prefix = f"ERROR ref-0.21.5 {cell} (in-process): "
    assert problems[0] == prefix + reason[:200] + " ... " + reason[-400:]

    row["reason"] = "s" * 150
    assert ci.gate(rows, {7}) == [prefix + row["reason"]]


def test_run_matrix_import_does_not_import_ci():
    result = subprocess.run(
        [sys.executable, "-c", "import sys; import bench.instruments.reliability.run_matrix; "
         "assert 'bench.instruments.reliability.ci' not in sys.modules"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr


def test_report_reason_keeps_both_edges(tmp_path):
    start, end = "START-MARKER", "END-MARKER"
    reason = start + "x" * (1000 - len(start) - len(end)) + end
    row = {"cell": "baseline/in-place/acp", "host": "fixture", "host_sha": "fixture",
           "plugin_ref": "fixture", "plugin_sha": "fixture", "verdict": "ERROR", "reason": reason}
    report.write(tmp_path, [row], 0)
    line = next(line for line in (tmp_path / "MATRIX.md").read_text().splitlines()
                if line.startswith("- ERROR "))
    assert start in line and end in line
    assert line == f"- ERROR `{row['cell']}` on fixture: " + reason[:200] + " ... " + reason[-400:]


@pytest.mark.parametrize("host,transport,failed,open_issues,gates", [
    *((host, "acp-process", ["B1", "B2"], {2624}, True) for host in CI_HOST_NAMES),
    *((host, "in-process", ["B1", "B2"], {2624}, True) for host in CI_HOST_NAMES),
    (FIXTURE_HOST, "acp-process", ["B1", "B2"], {2624}, False),
    (FIXTURE_HOST, "acp-process", ["B1", "B2", "B5"], {2624}, True),
    (FIXTURE_HOST, "in-process", ["B1", "B2"], {2624}, True),
    (FIXTURE_HOST, "acp-process", ["B1", "B2"], set(), True),
])
def test_abandoned_rotation_child_2624_gate_scope(fixture_2624, host, transport, failed, open_issues, gates):
    problems = ci.gate(rows_for("crash-after-rotation/rotation", host, transport, failed), open_issues)
    assert len(problems) == int(gates)


HELD_TARGETS = ["reply-held-crash/" + name for name in ("rotation-turn", "plain-turn", "multi-hop", "tool-turn", "tool-loop")]
HELD_CONTROLS = ["reply-held-crash/pre-rotation", "reply-held-crash/in-place"]


@pytest.mark.parametrize("cell", HELD_TARGETS)
def test_held_reply_known_only_while_2624_open(fixture_2624, cell):
    rows = rows_for(cell, FIXTURE_HOST, "acp-process", ["B1", "B2"])
    assert ci.gate(rows, {2624}) == []
    assert len(ci.gate(rows, set())) == 1


@pytest.mark.parametrize("cell", HELD_TARGETS)
@pytest.mark.parametrize("host", CI_HOST_NAMES)
def test_held_reply_known_entry_excludes_other_hosts(fixture_2624, cell, host):
    assert len(ci.gate(rows_for(cell, host, "acp-process", ["B1", "B2"]), {2624})) == 1


@pytest.mark.parametrize("cell", HELD_TARGETS)
@pytest.mark.parametrize("bar", ["B3", "B4", "B5"])
def test_held_reply_uncovered_bar_gates(fixture_2624, cell, bar):
    problems = ci.gate(rows_for(cell, FIXTURE_HOST, "acp-process", ["B1", "B2", bar]), {2624})
    assert len(problems) == 1 and f"uncovered bars ['{bar}']" in problems[0]


LOST, TWICE = {"expected": 1, "stored": 0}, {"expected": 1, "stored": 2}
CLEAN_B2 = {"expected_items": 120, "missing_keys": 0, "deficit_rows": 0, "duplicated_keys": 0, "surplus_rows": 0,
            "stored_rows_not_expected": 0, "split_keys": 0, "externalized": {"deficit_rows": 0},
            "tool_items": 0, "tool_missing_rows": 0, "tool_surplus_rows": 0}


def held_gate(cell, b1, b2):
    turn = next(c for c in cells.registry() if c["id"] == cell)["faults"][0]["turn"]
    rows = rows_for(cell, FIXTURE_HOST, "acp-process", ["B1", "B2"])
    row = next(row for row in rows if row["cell"] == cell)
    row["reply_fault"] = {"turn": turn}
    row["failed_bars"] = {"B1": {tag.format(own=f"T{turn:02d}"): n for tag, n in b1.items()}, "B2": {**CLEAN_B2, **b2}}
    return ci.gate(rows, {2624})


@pytest.mark.parametrize("cell,b1,b2", [  # as measured on both upstream hosts (runs 48986558766 and 48987573762)
    ("plain-turn", {"reply {own}": LOST}, {"missing_keys": 1, "deficit_rows": 1}),
    ("multi-hop", {"{own}": LOST, "reply {own}": LOST}, {"missing_keys": 2, "deficit_rows": 2}),
    ("rotation-turn", {"{own}": LOST, "reply {own}": LOST}, {"missing_keys": 2, "deficit_rows": 2}),
    ("tool-turn", {"reply {own}": LOST},
     {"missing_keys": 1, "deficit_rows": 1, "tool_items": 4, "tool_missing_rows": 4}),
    ("tool-loop", {}, {"tool_items": 4, "tool_missing_rows": 4})])
def test_held_reply_known_loss_is_covered_as_measured(fixture_2624, cell, b1, b2):
    assert held_gate("reply-held-crash/" + cell, b1, b2) == []


@pytest.mark.parametrize("cell", HELD_TARGETS)
@pytest.mark.parametrize("b1,b2,uncovered", [
    ({"T09": LOST}, {"deficit_rows": 3}, "B1 T09"),
    ({"reply T09": LOST}, {"deficit_rows": 3}, "B1 reply T09"),
    ({"reply T09": TWICE}, {"deficit_rows": 1}, "B1 reply T09"),
    ({"reply {own}": TWICE}, {"deficit_rows": 0}, "B1 reply "),
    ({}, {"deficit_rows": 3}, "B2 deficit_rows"),
    ({}, {"deficit_rows": 1}, "B2 deficit_rows"),
    ({}, {"deficit_rows": 0}, "B2 deficit_rows"),
    ({"continue": {"missing": {"0": 1}, "extra": {}}}, {}, "B1 continue"),
    ({}, {"externalized": {"deficit_rows": 1}}, "B2 externalized"),
    ({}, {"surplus_rows": 1}, "B2 surplus_rows"),
    ({}, {"duplicated_keys": 1}, "B2 duplicated_keys"),
    ({}, {"stored_rows_not_expected": 1}, "B2 stored_rows_not_expected"),
    ({}, {"split_keys": 1}, "B2 split_keys"),
    ({}, {"tool_surplus_rows": 1}, "B2 tool_surplus_rows")])
def test_held_reply_known_loss_is_the_interrupted_turns_only(fixture_2624, cell, b1, b2, uncovered):
    problems = held_gate(cell, {"{own}": LOST, "reply {own}": LOST, **b1}, {"missing_keys": 2, "deficit_rows": 2, **b2})
    assert len(problems) == 1 and f"['{uncovered}" in problems[0]


@pytest.mark.parametrize("cell", HELD_CONTROLS)
@pytest.mark.parametrize("host", CI_HOST_NAMES)
def test_held_reply_controls_gate_every_host(cell, host):
    assert len(ci.gate(rows_for(cell, host, "acp-process", ["B1", "B2"]), {2624})) == 1


@pytest.mark.parametrize("cell", HELD_TARGETS + HELD_CONTROLS)
@pytest.mark.parametrize("host", CI_HOST_NAMES)
def test_held_reply_errors_gate_every_host(cell, host):
    rows = rows_for(cell, host, "acp-process", ["B1", "B2"])
    next(row for row in rows if row["cell"] == cell)["verdict"] = "ERROR"
    assert len(ci.gate(rows, {2624})) == 1


def test_2624_targets_and_licences_are_exact():
    assert sorted(c["id"] for c in cells.registry() if 2624 in c["targets"]) == sorted(
        ["crash-after-rotation/rotation", *HELD_TARGETS])
    assert cells.ISSUES[2624][0] == () and 2624 not in cells.ISSUE_TRANSPORTS  # #3586: it declares no bar anywhere


@pytest.mark.parametrize("host,gates_b9", [(host, True) for host in CI_HOST_NAMES])
def test_promoted_continuity_bars_are_exact(host, gates_b9):
    cell = "continuity/forced-compaction-then-turn/rotation"
    assert ci.gate(rows_for(cell, host, "acp-process", ["B5"]), set()) == []
    assert bool(ci.gate(rows_for(cell, host, "acp-process", ["B9"]), set())) is gates_b9


def test_native_rotation_and_unsupported_transport_are_not_promoted():
    assert not ci.in_gate_set("native-on-off/v0.23.3/rotation")
    cell = "native-on-off/v0.23.3/in-place"
    assert ci.gate(rows_for(cell, "upstream-uid", "acp-process", ["B3"]), set()) == []


@pytest.mark.parametrize("failed", [[], ["B7"]])
def test_promoted_failure_attribution_and_bar_scope(failed):
    cell = "overflow-recovery-restart/in-place"
    problems = ci.gate(rows_for(cell, "upstream-uid", "in-process", failed), set())
    assert bool(problems) is (not failed)


PERSISTENT = "publication-failure/rotation-child-persistent"


@pytest.mark.parametrize("open_issues", [{1797}, set()])
@pytest.mark.parametrize("numbers", [None, {}, {"B2": {}}, {"B2": {"deficit_rows": 1, "surplus_rows": 28}}])
def test_persistent_b2_deficit_or_missing_receipt_gates(numbers, open_issues):
    rows = rows_for(PERSISTENT, "fixture", "in-process", ["B2"])
    row = next(r for r in rows if r["cell"] == PERSISTENT)
    if numbers is not None:
        row["numbers"] = numbers
    problems = ci.gate(rows, open_issues)
    assert len(problems) == 1 and "uncovered bars ['B2D']" in problems[0]


@pytest.mark.parametrize("failed", [["B2"], ["B1", "B2"], ["B1"]])
@pytest.mark.parametrize("open_issues", [{1797}, set()])
def test_persistent_surplus_and_b1_never_gate(failed, open_issues):
    rows = rows_for(PERSISTENT, "fixture", "in-process", failed)
    next(r for r in rows if r["cell"] == PERSISTENT)["numbers"] = {
        "B2": {"deficit_rows": 0, "surplus_rows": 28}}
    assert ci.gate(rows, open_issues) == []


def test_persistent_b1_alone_needs_no_b2_receipt():
    assert ci.gate(rows_for(PERSISTENT, "fixture", "in-process", ["B1"]), set()) == []


def test_persistent_deficit_gate_is_in_process_only():
    assert ci.gate(rows_for(PERSISTENT, "fixture", "acp-process", ["B2"]), set()) == []


def test_existing_b2_declaration_still_excuses_a_deficit():
    cell = "baseline/in-place/acp"
    rows = rows_for(cell, "fixture", "in-process", ["B2"])
    next(r for r in rows if r["cell"] == cell).update(
        targets=[7], numbers={"B2": {"deficit_rows": 1}})
    assert "B2" in cells.ISSUES[7][0]
    assert len(ci.gate(rows, set())) == 1
    assert ci.gate(rows, {7}) == []


@pytest.mark.parametrize("deficit,view", [(0, "PASS"), (1, "FAIL")])
def test_b2_signature_reports_deficit_view_with_surplus(deficit, view):
    signature = report.signature({"verdict": "FAIL", "failed_bars": {"B2": {}},
                                  "numbers": {"B2": {"deficit_rows": deficit, "surplus_rows": 28}}})
    assert f"surplus/deficit=28/{deficit}" in signature
    assert f"deficit-only {view}" in signature
