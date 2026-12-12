"""Citation dates derived from synthetic source rows and fake provider replies."""

from datetime import datetime, timezone
from unittest.mock import Mock

import pytest

from hermes_lcm import compaction, escalation, leaf_prep, level3_repair, summary_stamps
from hermes_lcm.config import LCMConfig
from hermes_lcm.tokens import count_tokens
from tests.test_787_slice1_background_leaf_prep import _crossing_view, _engine, _turn_end
from tests.test_issue_667_level3_repair import _node
from tests.test_summary_coverage_line import (
    SMALL_VIEW, _assert_replay, _compress, _nodes, _open_circuit, _small_engine, _stored_row_signature,
)

DAYS = {11: ("2031-04-01", True), 12: ("2031-04-01", True), 15: ("2031-04-02", False), 19: ("2031-04-03", True)}
BOUNDS = ("2031-04-01", "2031-04-03")
FIRST = datetime(2026, 11, 24, 23, 0, tzinfo=timezone.utc).timestamp()
SECOND = FIRST + 86400
SETTINGS = dict(summary_coverage_line=True, summary_input_stamps=True, summary_prompt_version=4, embeddings_enabled=False)
HINT = "\nExpand for details about: synthetic turns"
BACKGROUND = "An invented observation about a bell and a door. " * 16


@pytest.mark.parametrize(("line", "expected"), [
    ("- Ring the bell (#11).", "- Ring the bell (#11 on 04-01)."),
    ("- Paint it (#15).", "- Paint it (#15 on ~04-02)."),
    ("- Both (#19, #11).", "- Both (#19, #11 on 04-01 to 04-03)."),
    ("- Both (#19, #15).", "- Both (#19, #15 on ~04-02 to 04-03)."),
    ("- Twice (#11) and (#12) and (#19).", "- Twice (#11 on 04-01) and (#12) and (#19 on 04-03)."),
    ("- On 2 April (#19).", "- On 2 April (#19)."),
    ("- Open 24/7 (#11).", "- Open 24/7 (#11 on 04-01)."),
    ("- A range is no date (#11-12).", "- A range is no date (#11-12 on 04-01)."),
    ("- Due 04-02 (#11).", "- Due 04-02 (#11)."),
    ("- Model date (#11; 2031-04-02) and (#19).", "- Model date (#11; 2031-04-02) and (#19)."),
    ("- Short date (#11, 04-02) and (#19).", "- Short date (#11, 04-02) and (#19)."),
    ("- Not ours (#77).", "- Not ours (#77)."),
    ("- Mixed (#11, #77).", "- Mixed (#11, #77)."),
    ("- A list (#11; 12-14).", "- A list (#11; 12-14)."),
    ("- A copied wrong date (#11 on 04-09).", "- A copied wrong date (#11 on 04-01)."),
    ("- Not ours, dated (#77 on 04-09).", "- Not ours, dated (#77 on 04-09)."),
    ("Covers: 2031-04-01 10:00Z to 2031-04-03 10:00Z (#11 to #19).",
     "Covers: 2031-04-01 10:00Z to 2031-04-03 10:00Z (#11 to #19)."),
])
def test_undated_lines_get_the_cited_day(line, expected):
    annotate = summary_stamps._annotate_citation_dates
    assert annotate(line, DAYS, BOUNDS) == expected
    assert annotate(expected, DAYS, BOUNDS) == expected


@pytest.mark.parametrize("separator", [", ", "; ", "–", "-", " to ", " and ", " & ", "+"])
def test_message_number_separators(separator):
    bracket = f"(#11{separator}#19)"
    assert summary_stamps._annotate_citation_dates(bracket, DAYS, BOUNDS) == f"{bracket[:-1]} on 04-01 to 04-03)"


def test_one_day_strips_copied_dates_without_adding_them():
    day = "2031-04-01"
    text = "- Ring (#11 on 04-01)."
    assert summary_stamps._annotate_citation_dates(text, {11: (day, True)}, (day, day)) == "- Ring (#11)."


def test_year_is_based_on_all_source_days():
    text = "- Ring (#11)."
    bounds = ("2031-12-31", "2032-01-02")
    assert summary_stamps._annotate_citation_dates(text, {11: (bounds[0], True)}, bounds) == (
        "- Ring (#11 on 2031-12-31)."
    )


def test_dated_heading_gives_its_lines_a_date():
    text = "## 2031-04-01\n- Ring (#11).\n**Open**\n- Knock (#19).\n### More\n- Wait (#12)."
    assert summary_stamps._annotate_citation_dates(text, DAYS, BOUNDS) == (
        "## 2031-04-01\n- Ring (#11).\n**Open**\n- Knock (#19 on 04-03).\n### More\n- Wait (#12 on 04-01)."
    )
    text = "**2 April**:\n- Ring (#11).\n## Open\n- Knock (#19)."
    assert summary_stamps._annotate_citation_dates(text, DAYS, BOUNDS) == (
        "**2 April**:\n- Ring (#11).\n## Open\n- Knock (#19 on 04-03)."
    )


def test_line_endings_and_whitespace_are_preserved():
    text = "- A (#11)\r\n\n  - b  (#19)\t\n\nlast"
    result = summary_stamps._annotate_citation_dates(text, DAYS, BOUNDS)
    assert result == "- A (#11 on 04-01)\r\n\n  - b  (#19 on 04-03)\t\n\nlast"
    assert summary_stamps._annotate_citation_dates(result, DAYS, (BOUNDS[0], BOUNDS[0])) == text


def test_full_date_does_not_become_a_list_of_own_numbers():
    times = {i: (BOUNDS[int(i == 2031)], True) for i in (1, 4, 11, 2031)}
    text = "- Ring (#11; 2031-04-01)."
    assert summary_stamps._annotate_citation_dates(text, times, BOUNDS) == text
    assert summary_stamps._annotate_citation_dates("- Ring (#4-11).", times, BOUNDS) == "- Ring (#4-11 on 04-01)."


def _append_rows(instance, *times):
    ids = []
    with instance._store.connection as conn:
        for index, (epoch, exact) in enumerate(times):
            row = {"role": "user", "content": f"Invented row {index}. {BACKGROUND}"}
            number = instance._store.append("S", row, token_estimate=100)
            conn.execute("UPDATE messages SET timestamp=?, observed_at=? WHERE store_id=?",
                         (epoch, epoch if exact else None, number))
            ids.append(number)
    return ids


def test_citation_uses_local_day_of_each_source_row(tmp_path):
    instance = _engine(tmp_path, **SETTINGS)
    try:
        first, late, unknown = _append_rows(instance, (FIRST - 12 * 3600, True), (FIRST + 1800, True), (FIRST, False))
        conn = instance._store.connection
        conn.execute("UPDATE messages SET timestamp='unknown' WHERE store_id=?", (unknown,))
        text = f"- Ring (#{late}) and (#{late}, #{unknown})."
        ids = [first, late, unknown]
        assert summary_stamps.with_coverage_line(conn, ids, "messages", text, "UTC", citation_dates=True) == (
            f"Covers: 2026-11-24 11:00Z to 2026-11-24 23:30Z (#{first} to #{unknown}).\n{text}"
        )
        assert summary_stamps.with_coverage_line(conn, ids, "messages", text, "Asia/Tokyo", citation_dates=True) == (
            f"Covers: 2026-11-24 20:00+09 to 2026-11-25 08:30+09 (#{first} to #{unknown}).\n"
            f"- Ring (#{late} on 11-25) and (#{late}, #{unknown})."
        )
    finally:
        instance.shutdown()


def _dated_view(instance):
    view = _crossing_view(instance)
    for index, row in enumerate(view[1:]):
        row["timestamp"] = FIRST if index == 0 else SECOND
    return view


def _assert_stored(node, expected):
    assert node.summary == expected
    assert node.token_count == count_tokens(expected)


@pytest.mark.parametrize("enabled", [True, False], ids=["on", "off"])
def test_leaf_stores_citation_dates_and_replays_warm_and_cold(tmp_path, monkeypatch, enabled):
    settings = dict(SETTINGS, summary_citation_dates=enabled, background_leaf_prep_enabled=False)
    instance = _engine(tmp_path, **settings)
    try:
        view = _dated_view(instance)[:32]
        instance.ingest(view)
        first = instance._store.connection.execute("SELECT MIN(store_id) FROM messages WHERE role='user'").fetchone()[0]
        reply = f"- Ring (#{first})." + HINT
        monkeypatch.setattr(escalation, "_invoke_summary_llm", lambda *a, **k: reply)
        out = _compress(instance, view)
        leaf = _nodes(instance)[0]
        assert first in leaf.source_ids
        expected = f"- Ring (#{first} on 11-24)." + HINT if enabled else reply
        _assert_stored(leaf, f"Covers: 2026-11-24 23:00Z to 2026-11-25 23:00Z "
                             f"(#{min(leaf.source_ids)} to #{max(leaf.source_ids)}).\n{expected}")
        assert leaf.expand_hint == "synthetic turns"
        rows = _stored_row_signature(instance)
        _assert_replay(instance, out, leaf.node_id)
        assert _stored_row_signature(instance) == rows
    finally:
        instance.shutdown()

    restarted = _engine(tmp_path, **settings)
    try:
        _assert_replay(restarted, out, leaf.node_id)
        assert _stored_row_signature(restarted) == rows
    finally:
        restarted.shutdown()


@pytest.mark.parametrize("case", ["one-day-children", "copied-dates", "off"])
def test_merge_stores_expected_citation_dates(tmp_path, monkeypatch, case):
    instance = _engine(tmp_path, **SETTINGS, summary_citation_dates=case != "off")
    try:
        first, second = _append_rows(instance, (FIRST, True), (SECOND, False))
        if case == "copied-dates":
            left = f"- Ring (#{first} on 11-29)."
            right = f"- Knock (#{second} on ~11-25)."
        else:
            left, right = f"- Ring (#{first}).", f"- Knock (#{second})."
        left_sources, right_sources = [first], [second]
        if case == "copied-dates":
            later, earlier = _append_rows(instance, (SECOND, False), (FIRST, True))
            left_sources.append(later)
            right_sources.append(earlier)
        children = [instance._dag.get_node(_node(instance, "S", 0, f"{text}\n{BACKGROUND}", sources))
                    for text, sources in ((left, left_sources), (right, right_sources))]
        reply = f"{left}\n{right}"
        monkeypatch.setattr(escalation, "_invoke_summary_llm", lambda *a, **k: reply)
        assert instance._condense_summary_nodes(children) is not None
        low, high, merged = _nodes(instance)
        assert [low, high] == children
        expected = reply if case == "off" else f"- Ring (#{first} on 11-24).\n- Knock (#{second} on ~11-25)."
        high_id = max(left_sources + right_sources)
        _assert_stored(merged, f"Covers: 2026-11-24 23:00Z to ~2026-11-25 23:00Z (#{first} to #{high_id}).\n"
                               f"{expected}")
    finally:
        instance.shutdown()


@pytest.mark.parametrize("enabled", [True, False], ids=["on", "off"])
def test_level3_repair_stores_expected_citation_dates(tmp_path, monkeypatch, enabled):
    instance = _engine(tmp_path, **SETTINGS, summary_citation_dates=enabled, l3_truncate_tokens=512)
    try:
        first, second = _append_rows(instance, (FIRST, True), (SECOND, False))
        text = f"Fragment.{escalation._L3_TRUNCATION_MARKER}More text."
        fragment = _node(instance, "S", 0, text, [first, second])
        reply = f"- Ring (#{first}+#{second})." + HINT
        monkeypatch.setattr(escalation, "_invoke_summary_llm", lambda *a, **k: reply)
        result = level3_repair.repair_level3_fragments(instance)
        assert [group["outcome"] for group in result["groups"]] == ["repaired"]
        expected = f"- Ring (#{first}+#{second} on 11-24 to ~11-25)." + HINT if enabled else reply
        repaired = instance._dag.get_node(fragment)
        _assert_stored(repaired, f"Covers: 2026-11-24 23:00Z to ~2026-11-25 23:00Z (#{first} to #{second}).\n"
                                 f"{expected}")
        assert repaired.expand_hint == "synthetic turns"
    finally:
        instance.shutdown()


def test_level3_whole_leaf_keeps_source_text(tmp_path, monkeypatch):
    instance = _small_engine(tmp_path, **SETTINGS, summary_citation_dates=True, l3_truncate_tokens=10_000,
                             threshold_full_sweep_enabled=False)
    with_coverage = Mock(wraps=summary_stamps.with_coverage_line)
    monkeypatch.setattr(compaction, "with_coverage_line", with_coverage)
    monkeypatch.setattr(escalation, "_invoke_summary_llm", lambda *a, **k: pytest.fail("unexpected provider call"))
    try:
        view = [dict(row, timestamp=SECOND) for row in SMALL_VIEW]
        view[1].update(content="Ring the bell (#2 on 11-29).", timestamp=FIRST)
        _open_circuit(instance)
        instance.ingest(view)
        _compress(instance, view)
        leaf = _nodes(instance)[0]
        assert instance._dag.get_node_provenance(leaf.node_id)["escalation_level"] == 3
        source = next(call.args[3] for call in with_coverage.call_args_list if call.args[1] == leaf.source_ids)
        assert "Ring the bell (#2 on 11-29)." in source
        _assert_stored(leaf, f"Covers: 2026-11-24 23:00Z to 2026-11-25 23:00Z "
                             f"(#{min(leaf.source_ids)} to #{max(leaf.source_ids)}).\n{source}")
    finally:
        instance.shutdown()


def test_failed_annotation_still_stores_coverage_line(tmp_path, monkeypatch, caplog):
    instance = _engine(tmp_path, **SETTINGS, summary_citation_dates=True)
    monkeypatch.setattr(summary_stamps, "_warned_annotations", set())

    def broken(*args):
        raise ValueError("synthetic annotation failure")

    monkeypatch.setattr(summary_stamps, "_annotate_citation_dates", broken)
    try:
        first, second = _append_rows(instance, (FIRST, True), (SECOND, True))
        children = [instance._dag.get_node(_node(instance, "S", 0, BACKGROUND, [i])) for i in (first, second)]
        reply = f"- Ring (#{first})."
        monkeypatch.setattr(escalation, "_invoke_summary_llm", lambda *a, **k: reply)
        assert instance._condense_summary_nodes(children) is not None
        _assert_stored(_nodes(instance)[-1],
                       f"Covers: 2026-11-24 23:00Z to 2026-11-25 23:00Z (#{first} to #{second}).\n{reply}")
        assert [r.message for r in caplog.records if "summary annotation fallback" in r.message] == [
            "LCM summary annotation fallback (citation dates): ValueError",
        ]
    finally:
        instance.shutdown()


def test_prepared_leaf_is_reused_after_enabling_citation_dates(tmp_path, monkeypatch):
    prep = leaf_prep._LeafPrep()
    monkeypatch.setattr(leaf_prep, "_LEAF_PREP", prep)
    instance = _engine(tmp_path, **SETTINGS)
    try:
        view = _dated_view(instance)
        instance.ingest(view)
        first = instance._store.connection.execute("SELECT MIN(store_id) FROM messages WHERE role='user'").fetchone()[0]
        reply = f"- Ring (#{first})."
        monkeypatch.setattr(escalation, "_invoke_summary_llm", lambda *a, **k: reply)
        _turn_end(instance, view)
        prepared = prep.ready_chain(instance._store.db_path, "conv", 0)[0]
        assert prepared.summary == reply and first in prepared.covered_store_ids
        fingerprint = leaf_prep.route_fingerprint(instance._config)
        instance._config.summary_citation_dates = True
        assert leaf_prep.route_fingerprint(instance._config) == fingerprint
        prompts = []

        def summarize(prompt, *args, **kwargs):
            prompts.append(prompt)
            return reply

        monkeypatch.setattr(escalation, "_invoke_summary_llm", summarize)
        _compress(instance, view)
        leaf = next(node for node in _nodes(instance) if node.source_ids == list(prepared.covered_store_ids))
        assert prep.counters["promoted"] > 0
        assert not any(f"#{first} · USER" in prompt for prompt in prompts)
        _assert_stored(leaf, f"Covers: 2026-11-24 23:00Z to 2026-11-25 23:00Z "
                             f"(#{min(leaf.source_ids)} to #{max(leaf.source_ids)}).\n"
                             f"- Ring (#{first} on 11-24).")
    finally:
        assert prep.wait_idle(10)
        instance.shutdown()


def test_env_only_config_and_warning(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    assert not LCMConfig.from_env().summary_citation_dates
    (tmp_path / "config.yaml").write_text("lcm:\n  summary_citation_dates: true\n", encoding="utf-8")
    yaml_only = LCMConfig.from_env()
    assert not yaml_only.summary_citation_dates
    assert "summary_citation_dates" in yaml_only.ignored_config_yaml_lcm_keys

    monkeypatch.setenv("LCM_SUMMARY_CITATION_DATES", "true")
    missing_coverage = LCMConfig.from_env()
    assert missing_coverage.summary_citation_dates
    assert [w for w in missing_coverage.config_source_warnings if "LCM_SUMMARY_CITATION_DATES" in w] == [
        "LCM_SUMMARY_CITATION_DATES has no effect unless LCM_SUMMARY_COVERAGE_LINE=true",
    ]
    monkeypatch.setenv("LCM_SUMMARY_COVERAGE_LINE", "true")
    configured = LCMConfig.from_env()
    assert configured.summary_citation_dates and configured.summary_coverage_line
    assert not any("LCM_SUMMARY_CITATION_DATES" in w for w in configured.config_source_warnings)
