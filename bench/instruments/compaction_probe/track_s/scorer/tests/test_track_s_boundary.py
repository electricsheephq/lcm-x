"""Exercise the day-boundary cell against the checkout, entirely offline."""

import json
import re
import warnings
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

ZONES = {
    "LA": ("America/Los_Angeles", ("16:00",) * 3),
    "LA-DST": ("America/Los_Angeles", ("17:00", "16:00", "16:00")),
    "UTC": ("Etc/UTC", ("12:00",) * 3),
    "IN": ("Asia/Kolkata", ("05:30",) * 3),
    "BKK": ("Asia/Bangkok", ("07:00",) * 3),
    "TYO": ("Asia/Tokyo", ("09:00",) * 3),
}
NOVEMBER = ("2026-11-24", "2026-11-25", "2026-11-26")
DST = ("2026-10-31", "2026-11-01", "2026-11-02")


def test_material_is_deterministic():
    from bench.instruments.compaction_probe.track_s.boundary.material import make_material

    def encode(seed):
        return json.dumps(make_material(seed), sort_keys=True).encode()

    assert encode(7) == encode(7)
    assert encode(7) != encode(8)


def test_material_days_events_and_replay():
    from bench.instruments.compaction_probe.track_s.boundary.material import make_material

    material = make_material(7)
    assert {(item["store"], item["shape"]) for item in material} == {
        *((name, None) for name in ZONES), ("BKK-replay", "timed"), ("BKK-replay", "untimed"),
    }
    ids = set()
    bkk = next(item for item in material if item["store"] == "BKK")
    for item in material:
        store, shape = item["store"], item["shape"]
        zone, midnights = ZONES["BKK" if shape else store]
        assert item["zone"] == zone
        assert tuple(item["days"]) == (DST if store == "LA-DST" else NOVEMBER)
        if shape:
            assert item["events"] == bkk["events"]
            assert len(item["messages"]) == 48
        for day, utc_midnight in zip(item["days"], midnights):
            events = [event for event in item["events"] if event["day"] == day]
            local = [datetime.fromtimestamp(event["time"], ZoneInfo(zone)) for event in events]
            midpoint = datetime.fromisoformat(f"{day}T{utc_midnight}")
            pair = [(midpoint + timedelta(minutes=m)).strftime("%H:%M") for m in (-5, 5)]
            expected = ["00:05", *pair, "23:55"]
            if day == "2026-11-01":
                expected[1:1] = ["01:30", "01:30"]
                assert [when.fold for when in local[1:3]] == [0, 1]
                assert events[2]["time"] - events[1]["time"] == 3600
            assert [when.strftime("%H:%M") for when in local] == expected
            assert all(when.date().isoformat() == day for when in local)
            for event in events:
                token = event["id"]
                assert re.fullmatch(r"[a-f0-9]{12}", token)
                if not shape:
                    assert token not in ids
                    ids.add(token)
                rows = [row for row in item["messages"] if token in row["content"]]
                assert [row["role"] for row in rows] == ["user", "tool", "assistant"]
                assert all("Deployed" in row["content"] for row in rows)
                assert event["roles"] == ["user", "assistant", "tool", "assistant"]
                for row in rows:
                    if shape == "untimed" and row["role"] != "user":
                        assert "timestamp" not in row
                    else:
                        assert row["timestamp"] == event["time"]
        assert all("timestamp" in row for row in item["messages"] if shape != "untimed")
        for row in item["messages"]:
            if row["role"] == "tool":
                assert row["tool_call_id"]


def test_explicit_bounds_follow_dst():
    from bench.instruments.compaction_probe.track_s.boundary.cell import day_bounds

    start, end = day_bounds("2026-11-01", "America/Los_Angeles")
    assert start == "2026-11-01T00:00:00-07:00"
    assert end == "2026-11-01T23:59:59-08:00"
    assert datetime.fromisoformat(end) - datetime.fromisoformat(start) + timedelta(seconds=1) == timedelta(hours=25)
    assert day_bounds("2026-03-08", "America/Los_Angeles") == (
        "2026-03-08T00:00:00-08:00", "2026-03-08T23:59:59-07:00",
    )


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    from bench.instruments.compaction_probe.track_s.boundary.cell import main

    out = tmp_path_factory.mktemp("boundary")
    assert main(["--out", str(out), "--seed", "7"]) == 0
    return json.loads((out / "boundary.json").read_text()), (out / "boundary.md").read_text()


def test_compaction_crosses_both_boundaries(report):
    data, _ = report
    assert len(data["builds"]) == 16
    for build in data["builds"]:
        summaries = build["summaries"]
        if build["level"] == "raw":
            assert not summaries
            continue
        assert summaries
        if build["shape"] or build["store"] == "UTC":
            continue
        leaves = [node for node in summaries if node["depth"] == 0]
        zone = ZoneInfo(ZONES[build["store"]][0])

        def crosses(node, tz):
            a, b = [datetime.fromtimestamp(t, tz) for t in node["event_span"]]
            return a.date() != b.date()

        assert any(crosses(node, zone) for node in leaves), build["store"]
        assert any(crosses(node, UTC) for node in leaves), build["store"]
        if build["store"] == "BKK":
            assert any(
                node["depth"] == 1
                and len(node["source_ids"]) == 2
                and {datetime.fromtimestamp(t, zone).date().isoformat() for t in node["event_span"]}
                == set(NOVEMBER[:2])
                for node in summaries
            )


def test_replay_role_census(report):
    from bench.instruments.compaction_probe.track_s.boundary.cell import _census
    from bench.instruments.compaction_probe.track_s.boundary.material import REPLAY_WRITE_TIME

    data, _ = report
    for build in (build for build in data["builds"] if build["shape"]):
        for role, count in (("user", 12), ("assistant", 24), ("tool", 12)):
            expected = count if build["shape"] == "timed" or role == "user" else 0
            assert build["roles"][role] == {
                "rows": count, "write_time_matches": count,
                "observed_at_set": expected, "observed_at_equals_event_time": expected,
            }
    if data["replay"]["timed"]["verdict"] == "PASS":
        warnings.warn("REPLAY TIMED NOW PASSES: date filtering reads event time", stacklevel=2)
    else:
        assert data["replay"]["timed"]["verdict"] == "EXPECTED_FAIL"
    assert data["replay"]["untimed"]["issue"] == 1978
    # A future host may give a reused timestamp to a row sent without one.
    # The census must compare against the gold event time in that case too.
    stamp = REPLAY_WRITE_TIME - 86400
    source = [{"role": "user", "timestamp": stamp}, {"role": "assistant"}]
    rows = {index: {"role": message["role"], "timestamp": REPLAY_WRITE_TIME, "observed_at": stamp}
            for index, message in enumerate(source, 1)}
    assert _census(rows, source, replay=True)["assistant"]["observed_at_equals_event_time"] == 1


def test_main_tool_behavior(report):
    data, _ = report
    raw = [cell for cell in data["cells"] if cell["level"] == "raw" and not cell["shape"]]
    assert len(raw) == 72
    for cell in raw:
        arms = cell["arms"]
        assert arms["S"]["outcome"] == "NOT_BUILT"
        u, local = arms["U"], arms["L"]
        if cell["tool"] == "lcm_recent":
            assert local["outcome"] == "NOT_EXPRESSIBLE"
            assert u["raw"]["returned"] or (u["outcome"] == "unusable" and u["reason"])
            continue
        assert local["outcome"] == "exact", cell
        if cell["store"] == "UTC":
            assert u["outcome"] == "exact", cell
        else:
            assert u["outcome"] in {"split", "wrong"}, cell
            assert u["raw"]["missing"], cell
    recent = [cell for cell in data["cells"] if cell["tool"] == "lcm_recent" and cell["level"] == "compacted"]
    assert any(c["rollups"] and c["arms"]["U"]["served"] == "rollup" for c in recent)
    assert all(c["arms"]["U"]["served"] != "rollup" for c in recent if not c["rollups"])


def test_main_compacted_bangkok_boundary_outcomes(report):
    data, _ = report
    cases = {(NOVEMBER[0], "lcm_recall"): ([1, 2, 3, 4, 5], {13, 14, 15}),
             (NOVEMBER[1], "lcm_recall"): ([5, 6, 7, 8, 9], {15}),
             (NOVEMBER[2], "lcm_grep"): ([9, 10, 11, 12], {16})}
    cells = {(cell["day"], cell["tool"]): cell for cell in data["cells"]
             if cell["store"] == "BKK" and cell["level"] == "compacted"}
    for key, (returned, excluded) in cases.items():
        cell = cells[key]
        u, local = (cell["arms"][arm] for arm in ("U", "L"))
        assert u["outcome"] == "split"
        assert local["outcome"] == "exact", local
        assert excluded.isdisjoint(cell["reference_ids"])
        assert local["summaries"]["returned"] == returned
        assert local["summaries"]["missing"] == local["summaries"]["extra"] == []
    assert data["failures"] == []
    assert data["verdict"] == "PASS on lcm_grep and lcm_recall; lcm_recent PENDING the local-day setting"


def test_summary_references_are_shared_across_days(report):
    data, _ = report
    groups = {}
    for cell in data["cells"]:
        key = tuple(cell[field] for field in ("store", "shape", "level", "tool", "rollups"))
        groups.setdefault(key, []).append(cell)
    for (_, _, level, tool, _), cells in groups.items():
        reference = cells[0]["reference_ids"]
        assert all(cell["reference_ids"] == reference for cell in cells)
        if level == "raw":
            assert reference == []
        elif tool == "lcm_recent":
            assert reference == sorted({key for cell in cells for key in cell["arms"]["U"]["summaries"]["returned"]})


def test_raw_scoring_and_recent_handles():
    from bench.instruments.compaction_probe.track_s.boundary.cell import score_raw

    gold, trap, other = "0123456789ab", "123456789abc", "23456789abcd"
    rows = {1: {"content": f"Deployed {gold}"}, 2: {"content": f"Deployed {trap}"}}
    response = {"sections": [{"uncovered": {"store_ids": [1]}}]}
    score = score_raw(response, "lcm_recent", rows, {gold}, {trap, other})
    assert score["outcome"] == "exact" and score["returned"] == [gold]
    response = {"incomplete_reasons": ["sampled"], "sections": []}
    score = score_raw(response, "lcm_recent", rows, {gold}, {trap, other})
    assert score["outcome"] == "unusable" and "sampled" in score["reason"]
    score = score_raw({"results": [{"match": f"Deployed {trap} {other}"}]}, "lcm_grep", rows, {gold}, {trap, other})
    assert score["outcome"] == "wrong"
    assert score_raw({"results": []}, "lcm_grep", rows, {gold}, {trap})["outcome"] == "empty"


def test_straddling_ids_are_carried():
    from bench.instruments.compaction_probe.track_s.boundary.cell import score_summaries

    gold, trap, raw_trap = "0123456789ab", "123456789abc", "23456789abcd"
    response = {"results": [
        {"type": "summary", "node_id": "n1", "summary": f"Deployed {gold}, {trap}"},
        {"type": "message", "match": f"Deployed {raw_trap}"},
    ]}
    summaries = [{"id": "n1", "event_span": [5, 20]}, {"id": "n2", "event_span": [0, 3]}]
    score = score_summaries(response, "lcm_grep", summaries, (10, 30), reference_ids={"n1", "n2"})
    assert score["outcome"] == "exact"
    assert score["carried"] == sorted([gold, trap])
    assert score["returned"] == ["n1"]


@pytest.mark.parametrize("second_start", [20, 21], ids=["covered", "gap"])
def test_ranked_children_only_cover_parent_when_spans_join(second_start):
    from bench.instruments.compaction_probe.track_s.boundary.cell import score_summaries

    summaries = [
        {"id": "first", "depth": 0, "event_span": [5, 20]},
        {"id": "second", "depth": 0, "event_span": [second_start, 35]},
        {"id": "parent", "depth": 1, "source_ids": ["first", "second"], "event_span": [5, 35]},
    ]
    response = {"hits": [{"node_id": "first"}, {"node_id": "second"}]}
    score = score_summaries(response, "lcm_recall", summaries, (10, 30),
                            reference_ids={"first", "second", "parent"})
    assert score["gold"] == ["first", "parent", "second"]
    if second_start == 20:
        assert score["covered_by_children"] == ["parent"]
        assert score["missing"] == []
        assert score["outcome"] == "exact"
    else:
        assert score["covered_by_children"] == []
        assert score["missing"] == ["parent"]
        assert score["outcome"] == "split"


def test_summary_without_query_match_is_not_gold():
    from bench.instruments.compaction_probe.track_s.boundary.cell import score_summaries

    summaries = [{"id": "match", "event_span": [10, 12]}, {"id": "irrelevant", "event_span": [20, 25]}]
    response = {"results": [{"node_id": "match"}]}
    score = score_summaries(response, "lcm_grep", summaries, (10, 30), reference_ids={"match"})
    assert score["gold"] == ["match"]
    assert score["missing"] == []
    assert score["outcome"] == "exact"


def test_outside_day_hit_is_extra_even_outside_reference():
    from bench.instruments.compaction_probe.track_s.boundary.cell import score_summaries

    summaries = [{"id": "match", "event_span": [10, 12]}, {"id": "outside", "event_span": [31, 35]}]
    response = {"results": [{"node_id": "match"}, {"node_id": "outside"}]}
    score = score_summaries(response, "lcm_grep", summaries, (10, 30), reference_ids=set())
    assert score["gold"] == []
    assert score["extra"] == ["outside"]
    assert score["outcome"] == "split"
    score = score_summaries({"results": [{"node_id": "outside"}]}, "lcm_grep", summaries, (10, 30),
                            reference_ids=set())
    assert score["extra"] == ["outside"]
    assert score["outcome"] == "wrong"


def _rule_table(recent="S"):
    cells = []
    for level in ("raw", "compacted"):
        for tool in ("lcm_grep", "lcm_recall", "lcm_recent"):
            for store in ("LA", "UTC"):
                arms = {"U": {"outcome": "split" if store == "LA" else "exact"}}
                if tool == "lcm_recent":
                    arms["S"] = {"outcome": "exact" if recent == "S" else "NOT_BUILT"}
                else:
                    arms["L"] = {"outcome": "exact"}
                cells.append(dict(level=level, tool=tool, store=store, day=NOVEMBER[0], shape=None,
                                  rollups=None, arms=arms))
    return cells


@pytest.mark.parametrize(
    ("store", "u", "local", "rule"),
    [("LA", "split", "wrong", "i"), ("LA", "exact", "unusable", "ii"),
     ("UTC", "empty", "exact", "iii"), ("LA", "unusable", "empty", "i")],
)
def test_pass_rule_failures(store, u, local, rule):
    from bench.instruments.compaction_probe.track_s.boundary.cell import pass_rule

    cells = _rule_table()
    target = next(c for c in cells if c["store"] == store and c["tool"] == "lcm_grep")
    target["arms"].update(U={"outcome": u}, L={"outcome": local})
    result = pass_rule(cells)
    assert result["verdict"] == "FAIL"
    assert [(failure["tool"], failure["rule"]) for failure in result["failures"]] == [("lcm_grep", rule)]


def test_pass_rule_pass_and_carried_trap():
    from bench.instruments.compaction_probe.track_s.boundary.cell import pass_rule

    cells = _rule_table()
    target = next(c for c in cells if c["level"] == "compacted" and c["tool"] == "lcm_grep")
    target["arms"]["L"]["carried"] = ["123456789abc"]
    assert pass_rule(cells)["verdict"] == "PASS"


def test_pass_rule_pending_and_setting_failure():
    from bench.instruments.compaction_probe.track_s.boundary.cell import pass_rule

    pending = pass_rule(_rule_table("pending"))
    assert pending["verdict"] == "PASS on lcm_grep and lcm_recall; lcm_recent PENDING the local-day setting"
    assert {cell["tool"] for cell in pending["pending"]} == {"lcm_recent"}
    cells = _rule_table()
    target = next(c for c in cells if c["tool"] == "lcm_recent" and c["store"] == "LA")
    target["arms"]["S"]["outcome"] = "split"
    result = pass_rule(cells)
    assert result["verdict"] == "FAIL"
    assert [(failure["tool"], failure["rule"]) for failure in result["failures"]] == [("lcm_recent", "i")]
    cells = _rule_table("pending")
    cells[0]["arms"]["L"]["outcome"] = "split"
    result = pass_rule(cells)
    assert result["verdict"] == "FAIL" and result["pending"]


def test_cli_writes_both_reports(report):
    data, markdown = report
    assert data["verdict"] in markdown
    assert len(data["cells"]) == 192
    assert "Raw rows" in markdown and "Compacted summaries" in markdown
    assert "Gold" in markdown and "Missing" in markdown
