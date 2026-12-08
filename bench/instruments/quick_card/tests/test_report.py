"""Pure scorecard checks using synthetic receipts."""

import logging

import pytest

from bench.instruments.quick_card.report import compare_store, exit_code, promotion_shares, scored_growth, table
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
        "store": snapshot | scored_growth({}, {}, 0) | store_delta,
        "scenario": {"restart_events": [snapshot | restart_delta]},
    }) == code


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


def test_table_shows_smoke_limits_and_unbuilt_cells(tmp_path):
    rendered = table({
        "mode": "SMOKE",
        "config": "default",
        "smoke_overrides": {"floor_s": 0.05},
        "product_overrides": {"embeddings_enabled": False, "database_path": str(tmp_path / "lcm.db")},
        "preparation": {"prepared": 0},
        "store": compare_store([], []) | scored_growth({}, {}, 0) | {"cold_bind_copies": 2},
        "scenario": {
            "shape": "restart",
            "restart_events": [
                compare_store([(1, b"a")], [(2, b"b"), (3, b"c")]) | {"phase": "build"},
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
    }, tmp_path)
    assert "waits, calls per pass and target in one pass are smoke figures" in rendered
    assert str(tmp_path) not in rendered
    assert "database_path=lcm.db" in rendered
    assert "build restart 1 lost 1, changed 0, cold-bind copies 2" in rendered
    assert "| Kept in store | lost 1, changed 0, duplicated 2" in rendered
    assert "| Kept in view | not built yet |" in rendered
    assert "| Prompt valid | not built yet |" in rendered
    assert "| Used correctly | empty on a quick run |" in rendered
    assert "| Any harness | empty in version 1 |" in rendered
    assert "shipped defaults, except embeddings_enabled=False" in rendered
    assert "blocked seconds [0.215]; summary calls [4]; target per pass [no]" in rendered
    assert "target in one pass no; passes to reach target —;" in rendered
    assert "prepared 0, promoted 0, wasted 0; promoted of decided 0/0 (—); promoted of prepared 0/0 (—); rejected leaves none" in rendered
