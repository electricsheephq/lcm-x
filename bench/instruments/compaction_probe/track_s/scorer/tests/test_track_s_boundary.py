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


@pytest.fixture(scope="module", autouse=True)
def deterministic_boundary_clock():
    from bench.instruments.compaction_probe.track_s.boundary import cell

    cell._load_checkout()
    from hermes_lcm import recent, rollup_builder

    build = cell._build

    def flushed_build(engine, *args):
        result = build(engine, *args)
        # Raw builds do not drain in the instrument before reading UTC arms.
        assert engine.drain_rollup_maintenance(30), "boundary rollup maintenance did not drain before reading arms"
        return result

    with pytest.MonkeyPatch.context() as patch:
        # At this instant UTC and Tokyo have different local dates. Both arms
        # must nevertheless read the very same instant from the fixture clock.
        patch.setattr(cell, "READ_TIME", datetime(2026, 12, 5, 18, 44, tzinfo=UTC))
        # This test compares content/coverage, not the maintenance time budget.
        # Under load, a partially completed pass can leave one arm stale.
        patch.setattr(rollup_builder, "monotonic", lambda: 0.0)
        # lcm_recent gives each read a 0.5 s deadline on the same clock; a slow read
        # under load records "deadline" in one arm's reasons and not the other's.
        patch.setattr(recent, "monotonic", lambda: 0.0)
        patch.setattr(cell, "_build", flushed_build)
        yield


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    from bench.instruments.compaction_probe.track_s.boundary.cell import main

    out = tmp_path_factory.mktemp("boundary")
    with pytest.MonkeyPatch.context() as patch:
        for name in ("LCM_SUMMARY_TIME_ZONE", "LCM_SUMMARY_INPUT_STAMPS", "LCM_SUMMARY_COVERAGE_LINE"):
            patch.delenv(name, raising=False)
        assert main(["--out", str(out), "--seed", "7"]) == 0
    return json.loads((out / "boundary.json").read_text()), (out / "boundary.md").read_text()


def test_guard_exempts_summary_time_zone():
    from bench.instruments.compaction_probe.track_s.boundary.cell import _check_local_day_fields

    _check_local_day_fields(["summary_time_zone"])


@pytest.mark.parametrize("name", ["recall_time_zone", "local_tz", "timezone", "tz"])
def test_guard_rejects_other_time_zone_fields(name):
    from bench.instruments.compaction_probe.track_s.boundary.cell import _check_local_day_fields

    with pytest.raises(RuntimeError, match=f"Local-day config field {name!r} exists; arm S needs a design decision"):
        _check_local_day_fields(["summary_time_zone", name])


def test_boundary_cell_refuses_extra_time_zone_field(tmp_path, monkeypatch):
    from bench.instruments.compaction_probe.track_s.boundary import cell

    cell._load_checkout()
    from hermes_lcm.config import LCMConfig

    name = "fixture_time_zone"
    monkeypatch.setitem(LCMConfig.__dataclass_fields__, name, None)
    with pytest.raises(RuntimeError, match=f"Local-day config field {name!r} exists; arm S needs a design decision"):
        cell.main(["--out", str(tmp_path), "--seed", "7"])


def _run_summary_zone_arm(out, monkeypatch, *, zone, stamped):
    from bench.instruments.compaction_probe.track_s.boundary import cell

    build = cell._build
    settings = []

    def record_build(engine, *args):
        config = engine._config
        settings.append((config.summary_time_zone, config.summary_input_stamps, config.summary_coverage_line))
        return build(engine, *args)

    with monkeypatch.context() as patch:
        if zone is None:
            patch.delenv("LCM_SUMMARY_TIME_ZONE", raising=False)
        else:
            patch.setenv("LCM_SUMMARY_TIME_ZONE", zone)
        for name in ("LCM_SUMMARY_INPUT_STAMPS", "LCM_SUMMARY_COVERAGE_LINE"):
            if stamped:
                patch.setenv(name, "true")
            else:
                patch.delenv(name, raising=False)
        patch.setattr(cell, "_build", record_build)
        assert cell.main(["--out", str(out), "--seed", "7"]) == 0

    data = json.loads((out / "boundary.json").read_text())
    assert settings
    assert settings == [(zone or "UTC", stamped, stamped)] * len(data["builds"])
    assert data["summary_settings"] == {
        "time_zone": zone or "UTC", "input_stamps": stamped, "coverage_line": stamped,
    }
    return data


# Reference node ids, per-arm summary lists and listed summary diagnostics vary
# between identical runs, even before the summary zone existed. With stamps and
# the coverage line on, an offset adds a few characters to stored summaries.
# Near-identical summaries rank differently in capped reference lists, and one
# synthetic store adds a merge, so per-arm outcomes are omitted there. Verdict and
# replay still cover summary flags and replay-cell outcomes. Day windows use the
# fixture's zone and UTC. Evidence comes from raw, served, reasons, coverage and every default outcome.
def _boundary_results(report, *, include_outcomes):
    from bench.instruments.compaction_probe.track_s.boundary.cell import CELL_KEYS

    cells = report["cells"]
    assert len(cells) == 192
    assert any(arm.get("raw", {}).get("returned") for cell in cells for arm in cell["arms"].values())
    assert any(
        cell["arms"]["U"]["bounds"] != cell["arms"]["L"]["bounds"]
        for cell in cells if "bounds" in cell["arms"]["L"]
    )

    arm_fields = ("bounds", "raw", "served", "reasons", "coverage")
    if include_outcomes:
        arm_fields += ("outcome",)
    cell_fields = (*CELL_KEYS, "reference_limit", "reference_truncated")
    # A failure names its arms' outcomes, and its rule follows from U's; leave them out where outcomes are left out.
    failures = report["failures"] if include_outcomes else [
        {key: value for key, value in failure.items() if key not in ("U", "local", "rule")} for failure in report["failures"]
    ]
    return {
        **{field: report[field] for field in ("verdict", "pending", "replay")},
        "failures": failures,
        "builds": [
            {field: build[field] for field in ("store", "shape", "level", "roles")}
            for build in report["builds"]
        ],
        "cells": [
            {
                **{field: cell[field] for field in cell_fields},
                "arms": {
                    name: {field: arm[field] for field in arm_fields if field in arm}
                    for name, arm in cell["arms"].items()
                },
            }
            for cell in cells
        ],
    }


def test_summary_time_zone_preserves_boundary_report(report, tmp_path, monkeypatch):
    unset, markdown = report
    assert unset["summary_settings"] == {"time_zone": "UTC", "input_stamps": False, "coverage_line": False}
    assert "Summary settings · time_zone=UTC, input_stamps=false, coverage_line=false" in markdown.splitlines()
    tokyo = _run_summary_zone_arm(tmp_path, monkeypatch, zone="Asia/Tokyo", stamped=False)
    assert _boundary_results(tokyo, include_outcomes=True) == _boundary_results(unset, include_outcomes=True)


def test_summary_time_zone_with_stamps_and_coverage(tmp_path, monkeypatch):
    unset = _run_summary_zone_arm(tmp_path / "unset", monkeypatch, zone=None, stamped=True)
    tokyo = _run_summary_zone_arm(tmp_path / "tokyo", monkeypatch, zone="Asia/Tokyo", stamped=True)
    assert _boundary_results(tokyo, include_outcomes=False) == _boundary_results(unset, include_outcomes=False)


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
        u, local = arms["U"], arms["L"]
        if cell["tool"] == "lcm_recent":
            assert local["outcome"] == "NOT_EXPRESSIBLE"
            # With local days, lcm_recent never returns another day's event.
            assert arms["S"]["outcome"] != "wrong" and not arms["S"]["raw"]["extra"], cell
            # A day with items returns at least one item of that day.
            assert not arms["S"]["raw"]["gold"] or arms["S"]["raw"]["returned"], cell
        else:
            assert arms["S"]["bounds"] == [cell["day"], cell["day"]]
            assert arms["S"]["raw"] == local["raw"]
        if cell["tool"] == "lcm_recent":
            assert u["raw"]["returned"] or (u["outcome"] == "unusable" and u["raw"]["reason"])
            if cell["store"] != "UTC":
                assert u["outcome"] in {"split", "wrong"}, cell
            continue
        if cell["store"] == "UTC":
            assert u["outcome"] == "exact", cell
        else:
            assert u["outcome"] == "split", cell
            assert u["raw"]["missing"], cell
        start, end = [datetime.fromisoformat(value) for value in local["bounds"]]
        assert start.date().isoformat() == end.date().isoformat() == cell["day"]
        zone = ZoneInfo(ZONES[cell["store"]][0])
        assert start.utcoffset() == start.astimezone(zone).utcoffset()
        assert end.utcoffset() == end.astimezone(zone).utcoffset()
        if cell["store"] == "LA-DST" and cell["day"] == DST[1]:
            assert end - start + timedelta(seconds=1) == timedelta(hours=25)
    recent = [cell for cell in data["cells"] if cell["tool"] == "lcm_recent" and cell["level"] == "compacted"]
    assert any(c["rollups"] and c["arms"]["U"]["served"] == "rollup" for c in recent)
    assert all(c["arms"]["U"]["served"] != "rollup" for c in recent if not c["rollups"])


def test_main_compacted_characterization(report):
    data, markdown = report
    fields = ("store", "shape", "level", "day", "tool", "rollups", "arm")
    listed = {flag: {tuple(item[field] for field in fields) for item in data[flag]}
              for flag in ("reference_vacuous", "reference_incomplete", "reference_truncated")}
    outcomes = ("exact", "split", "wrong")
    for cell in (cell for cell in data["cells"] if cell["level"] == "compacted"):
        for arm, result in cell["arms"].items():
            if "summaries" not in result:
                continue
            summary = result["summaries"]
            key = tuple(cell[field] for field in fields[:-1]) + (arm,)
            assert summary["reference_vacuous"] == (not summary["gold"]) == (key in listed["reference_vacuous"])
            assert summary["reference_incomplete"] == bool(summary["unreferenced"]) == (
                key in listed["reference_incomplete"]
            )
            assert summary["reference_truncated"] == result.get("reference_truncated", cell["reference_truncated"]) == (
                key in listed["reference_truncated"]
            )
            raw = result["raw"]["outcome"]
            if any(key in entries for entries in listed.values()):
                assert summary["outcome"] != "exact"
                expected = raw
                if summary["extra"] and raw != "unusable":
                    extra = set(summary["extra"])
                    in_day = set(summary["returned"]) - extra
                    summary_outcome = "wrong" if len(extra) > len(in_day) else "split"
                    expected = max(raw, summary_outcome, key=outcomes.index) if raw in outcomes else summary_outcome
                assert result["outcome"] == expected, key
            else:
                expected = max(raw, summary["outcome"], key=outcomes.index) if raw in outcomes else summary["outcome"]
                assert result["outcome"] == expected, key
    summary_line = (f"summary level: {len(listed['reference_vacuous'])} cells vacuous, "
                    f"{len(listed['reference_incomplete'])} incomplete, "
                    f"{len(listed['reference_truncated'])} truncated (listed)")
    assert data["summary_level"] == summary_line and summary_line in markdown
    for flag in listed:
        assert flag in markdown
        for store, shape, _, day, tool, rollups, arm in listed[flag]:
            name = " ".join(filter(None, (store, shape)))
            if rollups is not None:
                tool += " (on)" if rollups else " (off)"
            assert f"{name} {day} {tool} {arm}" in markdown
    assert not (data["verdict"] == "PASS" and (data["pending"] or data["summary_untested"]))
    print(f"{data['verdict']}\n{summary_line}")


def test_summary_references_are_shared_across_days(report):
    data, markdown = report
    groups = {}
    for cell in data["cells"]:
        key = tuple(cell[field] for field in ("store", "shape", "level", "tool", "rollups"))
        groups.setdefault(key, []).append(cell)
    limits = {"lcm_grep": 200, "lcm_recall": 25, "lcm_recent": 200}
    truncated = dict.fromkeys(limits, 0)
    for (_, _, level, tool, _), cells in groups.items():
        reference = cells[0]["reference_ids"]
        assert all(cell["reference_ids"] == reference for cell in cells)
        assert all(cell["reference_limit"] == limits[tool] for cell in cells)
        is_truncated = cells[0]["reference_truncated"]
        assert isinstance(is_truncated, bool)
        assert all(cell["reference_truncated"] is is_truncated for cell in cells)
        truncated[tool] += is_truncated
        if level == "raw":
            assert reference == []
    for tool, limit in limits.items():
        assert f"- {tool}: reference limit {limit}, {truncated[tool]} groups truncated" in markdown.splitlines()


@pytest.mark.parametrize(
    ("tool", "response", "limit", "expected"),
    [
        ("lcm_grep", {"results": [{}], "total_results": 2}, 200, True),
        ("lcm_recall", {"hits": [{}, {}]}, 2, True),
        ("lcm_recall", {"hits": [{}], "response_cap_truncated": True}, 25, True),
        ("lcm_recall", {"hits": [{}]}, 25, False),
        ("lcm_recent", {"sections": [{}], "total_sections": 2}, 200, True),
    ],
)
def test_reference_truncation_uses_tool_counts(tool, response, limit, expected):
    from bench.instruments.compaction_probe.track_s.boundary.cell import _reference_truncated

    assert _reference_truncated(response, tool, limit) is expected


def test_replay_recent_raw_uses_event_time(report, tmp_path, monkeypatch):
    from time import perf_counter
    from types import SimpleNamespace

    from bench.instruments.compaction_probe.track_s.boundary import cell as boundary

    boundary._load_checkout()
    from hermes_lcm import recent, store

    from tests.harness import engine_context, host_call, pin_char_counter

    data, markdown = report
    cells = {
        (cell["shape"], cell["day"], cell["rollups"]): cell["arms"]["U"]["raw"]
        for cell in data["cells"]
        if cell["shape"] and cell["level"] == "raw" and cell["tool"] == "lcm_recent"
    }
    # The tool reads UTC days and is scored against local-day gold; a local-day
    # reading is issue #3280. The answer shows the words of every message it has room for;
    # tool outputs and empty tool-call rows count only as one of the three newest handles (issue #3269).
    pins = {
        ("timed", NOVEMBER[0]): (range(9, 25), "wrong", (5, 4)),
        ("timed", NOVEMBER[1]): (range(25, 41), "wrong", (5, 4)),
        ("timed", NOVEMBER[2]): (range(41, 49), "split", None),
        ("untimed", NOVEMBER[0]): (range(9, 25, 4), "split", (2, 2)),
        ("untimed", NOVEMBER[1]): (range(25, 41, 4), "split", (2, 2)),
        ("untimed", NOVEMBER[2]): (range(41, 49, 4), "split", None),
    }
    assert set(cells) == {(shape, day, rollups) for shape, day in pins for rollups in (True, False)}
    assert all(raw["outcome"] != "unusable" for raw in cells.values())
    for key, raw in cells.items():
        _, outcome, row_counts = pins[key[:2]]
        assert raw["outcome"] == outcome, key
        if row_counts is not None:
            assert (raw["trap_rows"], raw["gold_rows"]) == row_counts, key

    # The report keeps only displayed handles. Capture the guard's full
    # selection from the same raw fixture before the response caps it.
    selections = []
    guard = recent._guard_recent_day

    def capture_guard(conn, day, *args, **kwargs):
        guard(conn, day, *args, **kwargs)
        selections.append(sorted(store_id for store_id, _ in (*day.raw.uncovered, *day.beside)))

    clock = boundary.FixtureClock()
    pin_char_counter(monkeypatch)
    monkeypatch.setattr(store, "time", SimpleNamespace(time=clock.now, perf_counter=perf_counter))
    monkeypatch.setattr(recent, "datetime", boundary.ReadDateTime)
    monkeypatch.setattr(recent, "_guard_recent_day", capture_guard)
    visited = set()
    for fixture in boundary.make_material(data["seed"]):
        shape = fixture["shape"]
        if not shape:
            continue
        name = f"{fixture['store']}-{shape}-raw"
        with engine_context(
            tmp_path / name, session_id=name, conversation_id=name, window=200_000,
            context_threshold=0.99, large_output_externalization_enabled=False, embeddings_enabled=False,
        ) as engine:
            rows, _, _ = boundary._build(engine, fixture, "raw", clock, host_call)
            for day in fixture["days"]:
                start = datetime.fromisoformat(day).replace(tzinfo=UTC)
                low, high = start.timestamp(), (start + timedelta(days=1)).timestamp()
                expected_ids = list(pins[shape, day][0])
                utc_ids = sorted(
                    store_id for store_id, row in rows.items()
                    if row["observed_at"] is not None and low <= row["observed_at"] < high
                )
                assert utc_ids == expected_ids, (shape, day)
                visited.add((shape, day))
                for rollups in (True, False):
                    key = shape, day, rollups
                    selections.clear()
                    with monkeypatch.context() as setting:
                        setting.setattr(engine._config, "temporal_rollups_enabled", rollups)
                        response = boundary._call(engine, "lcm_recent", {"period": f"date:{day}", "limit": 25})
                    assert selections == [expected_ids], key
                    section, = response["sections"]
                    uncovered = section["uncovered"]
                    handles = uncovered["store_ids"]
                    assert handles == expected_ids[-3:][::-1], key
                    spoken = {store_id for store_id in expected_ids
                              if rows[store_id]["role"] != "tool" and rows[store_id]["content"]}
                    assert cells[key]["handles"] == sorted(spoken.union(handles)), key
                    assert uncovered["count"] == len(expected_ids), key
                    # What is shown is not left out.
                    assert section["omitted"] == section["messages_left_out"] == 0, key
    assert visited == set(pins)
    assert "Replay raw lcm_recent uses event time" in markdown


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


def test_messages_shown_by_recent_count_by_their_store_id():
    from bench.instruments.compaction_probe.track_s.boundary.cell import score_raw

    gold, trap = "0123456789ab", "123456789abc"
    rows = {1: {"content": f"Deployed {gold}"}, 2: {"content": f"Deployed {trap}"}, 3: {"content": "no event"}}
    shown = ["2026-11-24 (UTC)", "#1 08:00 user: Depl [... 17 more characters]", "[1 message left out]",
             "#2 08:01 tools: record_build; 1 tool output", f"#3 08:02 assistant: about {trap}\n#2 08:03 user: quoted"]
    score = score_raw({"sections": [{"messages": shown}]}, "lcm_recent", rows, {gold}, {trap})
    assert score["handles"] == [1, 3]
    assert score["returned"] == [gold] and score["outcome"] == "exact"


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
    assert score["reference_vacuous"] and score["reference_incomplete"]
    score = score_summaries({"results": [{"node_id": "outside"}]}, "lcm_grep", summaries, (10, 30),
                            reference_ids=set())
    assert score["extra"] == ["outside"]
    assert score["outcome"] == "wrong"


@pytest.mark.parametrize("has_in_day_summary", [False, True])
def test_vacuous_summary_does_not_hide_bad_raw_rows(has_in_day_summary):
    from bench.instruments.compaction_probe.track_s.boundary.cell import (
        combine_outcomes,
        pass_rule,
        score_summaries,
    )

    summaries = [{"id": "unmatched", "event_span": [10, 12]}] if has_in_day_summary else []
    summary = score_summaries({"results": []}, "lcm_grep", summaries, (10, 30), reference_ids=set())
    assert summary["outcome"] == "reference_vacuous"
    assert summary["reference_vacuous"] and not summary["reference_incomplete"]
    cells = _rule_table()
    target = next(cell for cell in cells if cell["level"] == "compacted"
                  and cell["tool"] == "lcm_grep" and cell["store"] == "LA")
    target["arms"]["L"] = {"outcome": combine_outcomes("wrong", summary), "summaries": summary}
    rule = pass_rule(cells)
    assert [(failure["rule"], failure["local"]) for failure in rule["failures"]] == [("i", "wrong")]


def test_incomplete_reference_does_not_count_as_exact():
    from bench.instruments.compaction_probe.track_s.boundary.cell import score_summaries

    summaries = [{"id": node, "event_span": [10, 12]} for node in ("known", "new")]
    response = {"hits": [{"node_id": "known"}, {"node_id": "new"}]}
    score = score_summaries(response, "lcm_recall", summaries, (10, 30), reference_ids={"known"})
    assert score["outcome"] == "reference_incomplete"
    assert score["reference_incomplete"] and not score["reference_vacuous"]
    assert score["unreferenced"] == ["new"] and score["extra"] == []


def test_exact_summary_with_empty_raw():
    from bench.instruments.compaction_probe.track_s.boundary.cell import combine_outcomes, score_summaries

    summaries = [{"id": "known", "event_span": [10, 12]}]
    summary = score_summaries({"results": [{"node_id": "known"}]}, "lcm_grep", summaries, (10, 30),
                              reference_ids={"known"})
    assert summary["outcome"] == "exact"
    assert combine_outcomes("empty", summary) == "exact"
    assert combine_outcomes("split", summary) == "split"
    assert combine_outcomes("wrong", summary) == "wrong"


@pytest.mark.parametrize(
    ("returned", "raw", "expected"),
    [
        (["in_day", "outside"], "empty", "split"),
        (["in_day"], "empty", "empty"),
        (["outside"], "split", "wrong"),
        (["in_day", "outside"], "wrong", "wrong"),
        (["in_day", "outside"], "unusable", "unusable"),
    ],
)
def test_reference_gap_combines_raw_with_only_out_of_day_evidence(returned, raw, expected):
    from bench.instruments.compaction_probe.track_s.boundary.cell import combine_outcomes, score_summaries

    summaries = [
        {"id": "in_day", "event_span": [10, 12]},
        {"id": "missing", "event_span": [20, 25]},
        {"id": "outside", "event_span": [31, 35]},
    ]
    response = {"hits": [{"node_id": node} for node in returned]}
    summary = score_summaries(response, "lcm_recall", summaries, (10, 30), reference_ids={"missing"},
                              reference_truncated=True)
    assert summary["reference_truncated"]
    assert summary["missing"] == ["missing"]
    assert combine_outcomes(raw, summary) == expected


def test_truncated_reference_is_untested():
    from bench.instruments.compaction_probe.track_s.boundary.cell import (
        combine_outcomes,
        pass_rule,
        score_summaries,
    )

    summaries = [{"id": "known", "event_span": [10, 12]}, {"id": "outside", "event_span": [31, 35]}]
    response = {"hits": [{"node_id": "known"}]}
    summary = score_summaries(response, "lcm_recall", summaries, (10, 30), reference_ids={"known"},
                              reference_truncated=True)
    assert summary["reference_truncated"] and summary["outcome"] != "exact"
    assert not summary["reference_vacuous"] and not summary["reference_incomplete"]
    assert combine_outcomes("empty", summary) == "empty"

    response["hits"].append({"node_id": "outside"})
    with_extra = score_summaries(response, "lcm_recall", summaries, (10, 30), reference_ids={"known"},
                                 reference_truncated=True)
    assert with_extra["extra"] == ["outside"] and with_extra["outcome"] == "split"
    assert combine_outcomes("exact", with_extra) == "split"

    cells = _rule_table()
    for cell in cells:
        if cell["tool"] == "lcm_recall" and cell["level"] == "compacted":
            cell["arms"]["L"]["summaries"] = summary
    result = pass_rule(cells)
    assert "lcm_recall (rows; summaries UNTESTED)" in result["verdict"]
    assert result["summary_untested"] == [{"tool": "lcm_recall", "arm": "L"}]
    assert {entry["store"] for entry in result["reference_truncated"]} == {"LA", "UTC"}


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
                if level == "compacted":
                    for score in arms.values():
                        if score["outcome"] != "NOT_BUILT":
                            score["summaries"] = {"reference_vacuous": False, "reference_incomplete": False}
                cells.append(dict(level=level, tool=tool, store=store, day=NOVEMBER[0], shape=None,
                                  rollups=None, arms=arms))
    return cells


@pytest.mark.parametrize(
    ("store", "u", "local", "rule"),
    [("LA", "split", "wrong", "i"), ("LA", "exact", "unusable", "ii"), ("LA", "exact", "empty", "ii"),
     ("UTC", "empty", "exact", "iii"), ("LA", "unusable", "empty", "i"), ("LA", "empty", "wrong", "i")],
)
def test_pass_rule_failures(store, u, local, rule):
    from bench.instruments.compaction_probe.track_s.boundary.cell import pass_rule

    cells = _rule_table()
    target = next(c for c in cells if c["store"] == store and c["tool"] == "lcm_grep")
    target["arms"].update(U={"outcome": u}, L={"outcome": local})
    result = pass_rule(cells)
    assert result["verdict"] == "FAIL"
    assert [(failure["tool"], failure["rule"]) for failure in result["failures"]] == [("lcm_grep", rule)]


@pytest.mark.parametrize("u", ["exact", "empty"])
def test_pass_rule_allows_exact_local_results(u):
    from bench.instruments.compaction_probe.track_s.boundary.cell import pass_rule

    cell = {"store": "LA", "tool": "lcm_grep", "arms": {"U": {"outcome": u}, "L": {"outcome": "exact"}}}
    result = pass_rule([cell])
    assert result["verdict"] == "PASS"
    assert result["failures"] == []


def test_pass_rule_pass_and_carried_trap():
    from bench.instruments.compaction_probe.track_s.boundary.cell import pass_rule

    cells = _rule_table()
    target = next(c for c in cells if c["level"] == "compacted" and c["tool"] == "lcm_grep")
    target["arms"]["L"]["carried"] = ["123456789abc"]
    assert pass_rule(cells)["verdict"] == "PASS"


@pytest.mark.parametrize(("arm", "flag"), [("U", "reference_vacuous"), ("L", "reference_incomplete")])
def test_pass_rule_names_untested_summary_arm(arm, flag):
    from bench.instruments.compaction_probe.track_s.boundary.cell import pass_rule

    cells = _rule_table()
    for cell in cells:
        if cell["tool"] == "lcm_recall" and cell["level"] == "compacted":
            cell["arms"][arm]["summaries"][flag] = True
    result = pass_rule(cells)
    assert result["verdict"].startswith("PASS on ")
    assert "lcm_recall (rows; summaries UNTESTED)" in result["verdict"]
    assert result["summary_untested"] == [{"tool": "lcm_recall", "arm": arm}]
    assert {entry["store"] for entry in result[flag]} == {"LA", "UTC"}


def test_pass_rule_pending_and_setting_failure():
    from bench.instruments.compaction_probe.track_s.boundary.cell import pass_rule

    pending = pass_rule(_rule_table("pending"))
    assert pending["verdict"] == (
        "PASS on lcm_grep (rows and summaries) and lcm_recall (rows and summaries); "
        "lcm_recent PENDING the local-day setting"
    )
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


@pytest.mark.parametrize("output", ["", ".", "absolute"], ids=["empty", "dot", "absolute"])
def test_cli_rejects_output_to_working_directory(output, tmp_path, monkeypatch, capsys):
    from bench.instruments.compaction_probe.track_s.boundary import cell

    monkeypatch.chdir(tmp_path)

    def unexpected_build(*_args):
        pytest.fail("CLI started building stores in the current directory")

    monkeypatch.setattr(cell, "_offline_report", unexpected_build)
    with pytest.raises(SystemExit) as error:
        cell.main(["--out", str(tmp_path) if output == "absolute" else output])
    assert error.value.code == 2
    assert "--out must name an output directory other than the current working directory" in capsys.readouterr().err


def test_cli_writes_both_reports(report):
    data, markdown = report
    assert data["verdict"] in markdown
    assert len(data["cells"]) == 192
    assert "Raw rows" in markdown and "Compacted summaries" in markdown
    assert "Gold" in markdown and "Missing" in markdown
