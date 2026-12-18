"""Pure scorecard checks using synthetic receipts."""

import logging

import pytest

from bench.instruments.gate_kit.live_rows.shape import PRUNED_PLACEHOLDER
from bench.instruments.quick_card import report, scenario
from bench.instruments.quick_card.report import (
    StoreWindows,
    compare_store,
    exit_code,
    output_paths,
    promotion_shares,
    scored_growth,
    table,
    tree_path,
)
from bench.instruments.quick_card.run import CompactionLogs


def test_compare_store_counts_rows_and_payloads_by_identity_and_content():
    before = [(1, b"a"), (2, b"b"), (3, b"c"), (4, b"c"), ("payload:x", b"x"), ("payload:y", b"y")]
    after = [(2, b"b2"), (3, b"c"), (4, b"c"), (5, b"c"), (6, b"new"), ("payload:y", b"y2")]
    assert compare_store(before, after) == {
        "lost": 1,
        "changed": 1,
        "payloads_lost": 1,
        "payloads_changed": 1,
        "rows_added": 2,
    }


@pytest.mark.parametrize(
    ("stats", "decided", "prepared"),
    [
        ({}, None, None),
        ({"prepared": 3}, None, 0),
        ({"prepared": 8, "promoted": 0, "rejected": {"host_unit_split": 8}}, 0, 0),
        ({"prepared": 10, "promoted": 3, "rejected": {"host_unit_split": 2}, "wasted": 1}, 0.5, 0.3),
        ({"prepared": 10, "promoted": 3, "rejected": {"host_unit_split": 2}, "wasted": 5}, 0.3, 0.3),
    ],
)
def test_promotion_shares_use_different_denominators(stats, decided, prepared):
    shares = promotion_shares(stats)
    assert shares["decided"]["share"] == decided
    assert shares["prepared"]["share"] == prepared


def test_scored_growth_counts_new_occurrences_by_logical_key():
    # The original store already holds two copies of the same logical row.
    # A new occurrence can have a different timestamp or a changed tool-result representation.
    before = {1: "tool-call-1", 2: "old-copy", 3: "old-copy"}
    after = before | {4: "tool-call-1", 5: "new", 6: "new"}
    assert scored_growth(before, after, 2) == {
        "new_host_rows": 2,
        "rows_added_minus_new_host_rows": 1,
        "duplicated": 2,
    }
    assert scored_growth(before, before, 1)["rows_added_minus_new_host_rows"] == -1


@pytest.mark.parametrize(
    ("store_delta", "restart_delta", "code"),
    [
        ({}, {"rows_added": 2}, 0),
        ({}, {"lost": 1, "rows_added": 2}, 1),
        ({}, {"changed": 1}, 1),
        ({"rows_added_minus_new_host_rows": -1}, {}, 1),
        ({"duplicated": 1}, {}, 1),
    ],
)
def test_exit_code_counts_restart_damage_and_scored_growth(store_delta, restart_delta, code):
    snapshot = compare_store([], [])
    assert exit_code({
        "store": scored_growth({}, {}, 0) | store_delta | {"cold_bind_copies": restart_delta.get("rows_added", 0)},
        "scenario": {"store_windows": [snapshot | restart_delta]},
        "max_copies": None,
    }) == code


@pytest.mark.parametrize("lost_in", range(6))
def test_store_windows_detect_loss_from_each_previous_checkpoint(lost_in):
    names = ("warm-up", "build restart", "kit history", "kit tail", "score start", "scored turns end")
    chain = StoreWindows()
    chain.record("first ingest", [(1, b"a")])
    current = [(1, b"a")]
    for index, name in enumerate(names):
        if index == lost_in:
            current = current[1:]
        current = [*current, (index + 2, b"new")]
        chain.record(name, current)
    assert [window["lost"] for window in chain.windows] == [0] + [
        int(index == lost_in) for index in range(len(names))
    ]
    assert exit_code({
        "store": scored_growth({}, {}, 0) | {"cold_bind_copies": 0},
        "scenario": {"store_windows": chain.windows},
        "max_copies": None,
    }) == 1


def test_store_windows_detect_changes_to_rows_and_payloads_first_seen_during_scoring():
    chain = StoreWindows()
    chain.record("scored turns start", [(1, b"existing")])
    chain.record("scored turn 1", [(1, b"existing"), (2, b"new"), ("payload:x", b"new")])
    chain.record("scored turn 2", [(1, b"existing"), (2, b"edited"), ("payload:x", b"edited")])

    assert [window["changed"] for window in chain.windows] == [0, 0, 1]
    assert [window["payloads_changed"] for window in chain.windows] == [0, 0, 1]
    assert chain.windows[-1]["window"] == "scored turn 2"
    assert report.store_damage_totals(chain.windows) == {
        "lost": 0, "changed": 1, "payloads_lost": 0, "payloads_changed": 1,
    }


@pytest.mark.parametrize(("limit", "code"), [(None, 0), (0, 1), (2, 0)])
def test_max_copies(limit, code):
    assert exit_code({
        "store": scored_growth({}, {}, 0) | {"cold_bind_copies": 2},
        "scenario": {"store_windows": []},
        "max_copies": limit,
    }) == code


@pytest.mark.parametrize(("shape_name", "form"), scenario.SCREENSHOT_REPLAY.items())
@pytest.mark.parametrize("chars", [400, scenario.SCREENSHOT_CHARS])
def test_screenshot_replay_follows_kit_clearing(shape_name, form, chars):
    content = scenario.screenshot_parts(chars)
    view = [
        {"role": "tool", "tool_call_id": scenario.screenshot_call(turn), "content": content}
        for turn in (3, 10)
    ]
    kit = {"seed": 1, "restart_form": {"pruned_tool_share": 0.7}}
    rows, forms = scenario.restart_view(kit, view, shape_name=shape_name, screenshot_turns=(3, 10))
    assert [(row["turn"], row["form"]) for row in forms] == [(3, "cleared placeholder"), (10, form)]
    assert rows[0]["content"] == PRUNED_PLACEHOLDER
    assert rows[1]["content"] == (f"{scenario.SCREENSHOT_CAPTION}\n[screenshot]" if form == "durable text" else content)


def test_default_screenshot_replay_requires_an_uncleared_row():
    kit = {"seed": 1, "restart_form": {"pruned_tool_share": 1}}
    view = [{"role": "tool", "tool_call_id": scenario.screenshot_call(10), "content": scenario.screenshot_parts(400)}]
    with pytest.raises(SystemExit, match="restart replayed no uncleared screenshot"):
        scenario.restart_view(
            kit, view, shape_name="screenshot-restart", screenshot_turns=scenario.SCREENSHOT_TURNS,
        )


def test_card_paths(tmp_path):
    settings = {
        "database_path": str(tmp_path / "lcm.db"),
        "large_output_externalization_path": str(tmp_path / "store" / "externalized"),
    }
    assert output_paths(settings, tmp_path) == {
        "database_path": "lcm.db", "large_output_externalization_path": "store/externalized",
    }
    assert tree_path("./trees/main", "abc") == "./trees/main"
    assert tree_path(str(tmp_path / "main"), "abc") == "main@abc"


def test_table_shows_void_reach():
    windows = StoreWindows()
    windows.record("start", [], reach={"out_of_reach": 0, "basis": "no summary rows"})
    windows.record("end", [], reach={"composite_rows": 2})
    card = {
        "mode": "REAL TIME", "config": "default", "restart_clearing": "kit",
        "max_copies": None, "product_overrides": {}, "preparation": {},
        "store": compare_store([], []) | scored_growth({}, {}, 0) | {"cold_bind_copies": 0},
        "scenario": {
            "shape": "kit", "restarts_by_phase": {"build": 0, "score": 0}, "store_windows": windows.windows,
            "start_of_scored_turns": dict.fromkeys(("target_store_rows", "host_list_rows", "hidden_rows", "cold_bind_copies"), 0),
        },
        "passes": [], "prepared_refusals": CompactionLogs().preparation_receipt(),
        "summary_spend_refusals": 0, "promotion_shares": promotion_shares({}),
        "passes_to_reach_target": None, "target_in_one_pass": None,
        "reach_summary": {"void_windows": 1, "composite_rows": 2},
    }
    (line,) = [line for line in table(card).splitlines() if line.startswith("Kept in reach")]
    assert line == "Kept in reach · VOID: 2 composite summary rows in 1 windows; no figure is reported"
    assert "at end" not in line and "max" not in line
    assert report.summarize_reach(windows.windows) == card["reach_summary"]


def test_refusal_receipt_preserves_detail_and_counts_chains_separately():
    logs = CompactionLogs()
    rejection = "LCM prepared leaf promotion rejected: reason=host_unit_split leaves=8"
    detail = (
        "LCM prepared leaf refusal detail: site=match tried=30:tool_group,29:unequal,+2more "
        "diff_side=slice_only hidden_in_slice=7"
    )
    for message in (rejection, detail):
        logs.emit(logging.LogRecord("hermes_lcm.compaction", logging.INFO, __file__, 1, message, (), None))
    assert logs.preparation_receipt() == {
        "chains_by_reason": {"host_unit_split": 1},
        "leaves_by_reason": {"host_unit_split": 8},
        "tried_verdicts": {"tool_group": 1, "unequal": 1, "unlisted": 2},
        "diff_sides": {"slice_only": 1},
        "rejection_lines": [rejection],
        "details": [{"hidden_in_slice": 7, "line": detail}],
        "chains": [{"reason": "host_unit_split", "leaves": 8, "details": [{
            "tried": "30:tool_group,29:unequal,+2more",
            "consumed": None, "slice": None, "diff_side": "slice_only",
        }]}],
        "unpaired_details": 0,
        "signature_chains": 0, "signature_leaves": 0,
    }


def test_refusal_receipt_tolerates_missing_fields():
    logs = CompactionLogs()
    rejection = "LCM prepared leaf promotion rejected: leaves=unknown"
    detail = "LCM prepared leaf refusal detail: site=match"
    for message in (rejection, detail):
        logs.emit(logging.LogRecord("hermes_lcm.compaction", logging.INFO, __file__, 1, message, (), None))
    receipt = logs.preparation_receipt()
    assert receipt["chains_by_reason"] == {"unknown": 1}
    assert receipt["leaves_by_reason"] == {}
    assert receipt["details"] == [{"hidden_in_slice": None, "line": detail}]


@pytest.mark.parametrize(("clearing", "limits", "clearing_line"), [
    ("host", {"restart_clearing_limits": {"min_chars": 200, "keep_recent_tools": 2}},
     "Restart clearing · host (min_chars=200, keep_recent_tools=2)"),
    ("kit", {}, "Restart clearing · kit"),
])
@pytest.mark.parametrize("end_basis", ["summary headers", "all leaves"])
def test_table_shows_smoke_limits_and_unbuilt_cells(clearing, limits, clearing_line, end_basis):
    card = {
        "mode": "SMOKE",
        "config": "default",
        "restart_clearing": clearing,
        **limits,
        "smoke_overrides": {"floor_s": 0.05},
        "max_copies": 0,
        "product_overrides": {"embeddings_enabled": False, "database_path": "lcm.db"},
        "preparation": {"prepared": 0},
        "store": compare_store([], []) | scored_growth({}, {}, 0) | {"cold_bind_copies": 2},
        "scenario": {
            "shape": "restart",
            "restarts_by_phase": {"build": 1, "score": 0},
            "store_windows": [
                compare_store([(1, b"a")], [(2, b"b"), (3, b"c")]) | {"phase": "build", "window": "build restart 1"},
            ],
            "start_of_scored_turns": {
                "target_store_rows": 1, "host_list_rows": 1, "hidden_rows": 0, "cold_bind_copies": 0,
            },
        },
        "passes": [{"summary_calls": 4, "blocked_seconds": 0.215, "target_reached": False}],
        "prepared_refusals": CompactionLogs().preparation_receipt(),
        "summary_spend_refusals": 0,
        "promotion_shares": promotion_shares({}),
        "passes_to_reach_target": None,
        "target_in_one_pass": False,
    }
    rendered = table(card)
    assert clearing_line in rendered.splitlines()
    assert "waits, calls per pass and target in one pass are smoke figures" in rendered
    assert "database_path=lcm.db" in rendered
    assert "copy limit 0 exceeded (FAIL); restarts 1 (build 1, score start 0)" in rendered
    assert "build restart 1 lost 1, changed 0, cold-bind copies 2" in rendered
    assert "| Kept in store | lost 1, changed 0, duplicated 2" in rendered
    assert "| Kept in view | not built yet |" in rendered
    assert "| Prompt valid | not built yet |" in rendered
    assert "| Used correctly | empty on a quick run |" in rendered
    assert "| Any harness | empty in version 1 |" in rendered
    assert "shipped defaults, except embeddings_enabled=False" in rendered
    card["scenario"].update(shape="kit")
    windows = card["scenario"]["store_windows"]
    windows[-1]["reach"] = {"basis": "summary headers", "out_of_reach": 2}
    windows.append(compare_store([], []) | {"window": "scored turns end", "reach": {"basis": end_basis, "out_of_reach": 1}})
    summary = report.summarize_reach(windows)
    assert summary == {"end": 1, "end_basis": end_basis, "max": 2, "max_basis": "summary headers"}
    new = table(card | {"config": "default-no-prep", "reach_summary": summary})
    assert ("| At shipped defaults | shipped defaults, except embeddings_enabled=False, database_path=lcm.db, "
            "LCM_BACKGROUND_LEAF_PREP_ENABLED=0 |") in new
    assert (f"Kept in reach · out of reach at end 1 ({end_basis}), max 2 (summary headers) "
            "(seeded windows not measured)") in new
    assert "blocked seconds [0.215]; summary calls [4]; target per pass [no]" in rendered
    assert "target in one pass no; passes to reach target —;" in rendered
    assert "prepared 0, promoted 0, wasted 0; promoted of decided 0/0 (—); promoted of prepared 0/0 (—); rejected leaves none" in rendered
