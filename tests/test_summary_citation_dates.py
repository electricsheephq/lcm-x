"""Citation dates derived from synthetic source rows and fake provider replies."""

from datetime import datetime, timezone
from unittest.mock import Mock

import pytest

from hermes_lcm import compaction, escalation, leaf_prep, level3_repair, summary_prefix, summary_stamps
from hermes_lcm.config import LCMConfig
from hermes_lcm.tokens import count_tokens
from tests.test_787_slice1_background_leaf_prep import _crossing_view, _engine, _turn_end
from tests.test_issue_667_level3_repair import _node
from tests.test_summary_coverage_line import (
    SMALL_VIEW, _assert_replay, _compress, _nodes, _open_circuit, _small_engine, _stored_row_signature,
)

DAYS = {
    11: ("2031-04-01", True), 12: ("2031-04-01", True), 15: ("2031-04-02", False),
    19: ("2031-04-03", True), 20: ("2031-04-03", False), 30: None,
}
BOUNDS = ("2031-04-01", "2031-04-03")
FIRST = datetime(2026, 11, 24, 23, 0, tzinfo=timezone.utc).timestamp()
SECOND = FIRST + 86400
SETTINGS = dict(summary_coverage_line=True, summary_input_stamps=True, summary_prompt_version=4, embeddings_enabled=False)
HINT = "\nExpand for details about: synthetic turns"
BACKGROUND = "An invented observation about a bell and a door. " * 16


@pytest.mark.parametrize(("line", "expected"), [
    ("- Ring the bell (#11).", "- Ring the bell (#11 on 04-01)."),
    ("- See issue (#11).", "- See issue (#11)."),
    ("- See PR (#11).", "- See PR (#11)."),
    ("Covers: bells (#11).", "Covers: bells (#11 on 04-01)."),
    ("- Paint it (#15).", "- Paint it (#15 on ~04-02)."),
    ("- Both (#19, #11).", "- Both (#19, #11 on 04-01 to 04-03)."),
    ("- Both (#19, #15).", "- Both (#19, #15 on ~04-02 to 04-03)."),
    ("- Twice (#11) and (#12) and (#19).", "- Twice (#11 on 04-01) and (#12) and (#19 on 04-03)."),
    ("- On 2 April (#19).", "- On 2 April (#19)."),
    ("- Due 04-02 (#11).", "- Due 04-02 (#11)."),
    ("- Open 24/7, 3/4 pass, retry 3-5 times (#11).", "- Open 24/7, 3/4 pass, retry 3-5 times (#11 on 04-01)."),
    ("- A range is no date (#11-12).", "- A range is no date (#11-12 on 04-01)."),
    ("- Items #10-12 and (#10-12) are done (#11).", "- Items #10-12 and (#10-12) are done (#11 on 04-01)."),
    ("- Not ours (#77).", "- Not ours (#77)."),
    ("- Mixed (#11, #77).", "- Mixed (#11, #77)."),
    ("- A link [step](#11).", "- A link [step](#11)."),
    ("- A list or a day (#11; 12-14).", "- A list or a day (#11; 12-14)."),
    ("- The model's own form (#11; 2031-04-02) and (#19).", "- The model's own form (#11; 2031-04-02) and (#19)."),
    ("- The model's short form (#11, 04-02) and (#19).", "- The model's short form (#11, 04-02) and (#19)."),
    ("- Not ours, dated (#77 on 04-09).", "- Not ours, dated (#77 on 04-09)."),
    ("- A copied wrong day (#11 on 04-09).", "- A copied wrong day (#11 on 04-01)."),
    ("- Rule X (#11 on 04-01), withdrawn 2031-04-03 (#19).", "- Rule X (#11 on 04-01), withdrawn 2031-04-03 (#19)."),
    ("- Rule X (#11 on 04-02), withdrawn 2031-04-03 (#19).", "- Rule X (#11 on 04-01), withdrawn 2031-04-03 (#19)."),
    ("- In full (#11 on 2031-04-01).", "- In full (#11 on 04-01)."),
    ("- One exact, one saved (#20, #19).", "- One exact, one saved (#20, #19 on 04-03)."),
    ("- One exact, one saved (#19, #20).", "- One exact, one saved (#19, #20 on 04-03)."),
    ("- No time (#30).", "- No time (#30)."),
    ("- No time (#30 on 04-02) and (#11, #30 on 04-01).", "- No time (#30) and (#11, #30)."),
    ("Covers: 2031-04-01 10:00Z to 2031-04-03 10:00Z (#11 to #19).",
     "Covers: 2031-04-01 10:00Z to 2031-04-03 10:00Z (#11 to #19)."),
    ("Expand for details about: the bell (#11)", "Expand for details about: the bell (#11)"),
    ("  Expand for details about: the bell (#11)", "  Expand for details about: the bell (#11)"),
    ("Expand for details about: the bell (#11 on 04-09)", "Expand for details about: the bell (#11 on 04-09)"),
])
def test_undated_lines_get_the_cited_day(line, expected):
    annotate = summary_stamps._annotate_citation_dates
    assert annotate(line, DAYS, BOUNDS) == expected
    assert annotate(expected, DAYS, BOUNDS) == expected


@pytest.mark.parametrize(("line", "expected"), [
    ("- Due 04/02 (#11).", "- Due 04/02 (#11)."),
    ("- Took 2/3 tries (#11).", "- Took 2/3 tries (#11 on 04-01)."),
    ("- Due soon (#11).", "- Due soon (#11 on 04-01)."),
], ids=["padded-slash-date", "unpadded-fraction", "undated-prose"])
def test_slash_dates_require_padding(line, expected):
    assert summary_stamps._annotate_citation_dates(line, DAYS, BOUNDS) == expected


@pytest.mark.parametrize(("text", "expected"), [
    ("Use `url(#11)` here (#11).", "Use `url(#11)` here (#11 on 04-01)."),
    ("Use ``wrap(`url(#11)`)`` here (#11).", "Use ``wrap(`url(#11)`)`` here (#11 on 04-01)."),
    ("- Use `2031-04-02` here (#11).", "- Use `2031-04-02` here (#11 on 04-01)."),
    ("Use `wrap(\r\n#11, (#11))` here (#11).", "Use `wrap(\r\n#11, (#11))` here (#11 on 04-01)."),
], ids=["single-backticks", "double-backticks", "date-in-code", "multiline-span"])
def test_inline_code_is_ignored_when_dating_citations(text, expected):
    annotate = summary_stamps._annotate_citation_dates
    assert annotate(text, DAYS, BOUNDS) == expected
    assert annotate(expected, DAYS, BOUNDS) == expected


@pytest.mark.parametrize(("first", "second"), [
    ("-", "-"), ("1.", "2)"), ("*", "+"),
], ids=["dash", "numbered", "star-plus"])
def test_inline_code_does_not_cross_list_items(first, second):
    second_line = f"{second} Use `url(#19 on 04-09)` here"
    text = f"{first} A stray ` tick (#11)\n{second_line}"
    expected = f"{first} A stray ` tick (#11 on 04-01)\n{second_line}"
    assert summary_stamps._annotate_citation_dates(text, DAYS, BOUNDS) == expected


def test_inline_code_continues_within_a_list_item():
    text = "- One item with `code\nacross a lazy line (#11)` and then (#19)"
    assert summary_stamps._annotate_citation_dates(text, DAYS, BOUNDS) == (
        "- One item with `code\nacross a lazy line (#11)` and then (#19 on 04-03)"
    )


def test_blockquote_starts_a_new_inline_code_paragraph():
    text = "A stray ` tick (#11)\n> Use `example` here (#19)."
    assert summary_stamps._annotate_citation_dates(text, DAYS, BOUNDS) == (
        "A stray ` tick (#11 on 04-01)\n> Use `example` here (#19 on 04-03)."
    )


def test_inline_code_continues_across_consecutive_blockquote_lines():
    text = "> Use `example (#11)\n   > across lines` here (#19)."
    assert summary_stamps._annotate_citation_dates(text, DAYS, BOUNDS) == (
        "> Use `example (#11)\n   > across lines` here (#19 on 04-03)."
    )


@pytest.mark.parametrize("code", [
    "- ~~~css\n  fill: url(#11);\n  ~~~\n",
    "1. ```text\n   Keep (#11 on 04-09).\n   ```\n",
], ids=["bulleted-tilde", "numbered-backtick"])
def test_fenced_code_inside_list_items_is_preserved(code):
    assert summary_stamps._annotate_citation_dates(code + "- Ring (#19).", DAYS, BOUNDS) == (
        code + "- Ring (#19 on 04-03)."
    )


def test_fence_closes_only_on_a_bare_run_even_at_deeper_indent():
    code = "~~~text\n  ~~~~ still code\nKeep (#11 on 04-09).\n      ~~~~  \n"
    assert summary_stamps._annotate_citation_dates(code + "- Ring (#19).", DAYS, BOUNDS) == (
        code + "- Ring (#19 on 04-03)."
    )


def test_list_marker_inside_fenced_code_is_ignored():
    code = "```text\n- Ring (#11 on 04-09)\n```\n"
    assert summary_stamps._annotate_citation_dates(code + "- Knock (#19)", DAYS, BOUNDS) == (
        code + "- Knock (#19 on 04-03)"
    )


@pytest.mark.parametrize(("code", "closing", "after"), [
    ("````style\r\nfill: url(#11)\r\n```\r\n## 2031-04-01\r\n", "`````  \r\n", "- Ring (#11)."),
    ("~~~ text\nfill: url(#11)\n```\n## 2031-04-01\n", "~~~\n", "- Ring (#11)."),
    ("```text\nfill: url(#11)\n", "", "- Ring (#11)."),
], ids=["backtick-fence", "tilde-fence", "unclosed-fence"])
def test_fenced_code_is_ignored_when_dating_citations(code, closing, after):
    expected_after = "- Ring (#11 on 04-01)." if closing else after
    assert summary_stamps._annotate_citation_dates(code + closing + after, DAYS, BOUNDS) == (
        code + closing + expected_after
    )


@pytest.mark.parametrize("separator", [", ", "; ", "–", "-", " to ", " and ", " & ", "+"])
def test_message_number_separators(separator):
    bracket = f"(#11{separator}#19)"
    assert summary_stamps._annotate_citation_dates(bracket, DAYS, BOUNDS) == f"{bracket[:-1]} on 04-01 to 04-03)"


def test_one_day_strips_copied_dates_without_adding_them():
    day = "2031-04-01"
    text = "- Ring (#11 on 04-01)."
    one_day = {11: (day, True), 12: (day, False)}
    assert summary_stamps._annotate_citation_dates(text, one_day, (day, day)) == "- Ring (#11)."


def test_year_is_based_on_all_source_days():
    bounds = ("2031-12-31", "2032-01-02")
    assert summary_stamps._annotate_citation_dates(
        "- Ring (#11) (#19).", {11: (bounds[0], True), 19: (bounds[1], True)}, bounds,
    ) == "- Ring (#11 on 2031-12-31) (#19 on 2032-01-02)."
    text = "- Ring (#11)."
    assert summary_stamps._annotate_citation_dates(text, {11: (bounds[0], True)}, bounds) == (
        "- Ring (#11 on 2031-12-31)."
    )


def test_heading_speaks_only_for_its_own_day():
    annotate = summary_stamps._annotate_citation_dates
    text = (
        "## 2031-04-01\n- Ring (#11).\n- Knock (#19).\nOpen items:\n- Wait (#19).\n"
        "**3 April**\n- Paint (#19).\n## Phase 1-2\n- Go (#11)."
    )
    assert annotate(text, DAYS, BOUNDS) == (
        "## 2031-04-01\n- Ring (#11).\n- Knock (#19 on 04-03).\nOpen items:\n- Wait (#19 on 04-03).\n"
        "**3 April**\n- Paint (#19).\n## Phase 1-2\n- Go (#11 on 04-01)."
    )
    assert annotate("## 2030-04-01\n- Ring (#11).", DAYS, BOUNDS) == "## 2030-04-01\n- Ring (#11 on 04-01)."
    assert annotate("## 2031-04-01\n- Kept (#11 on 04-01).", DAYS, BOUNDS) == "## 2031-04-01\n- Kept (#11 on 04-01)."
    both_ends = "## 04-01 to 04-03\n- Ring (#11, #19)."
    assert annotate(both_ends, DAYS, BOUNDS) == both_ends
    assert annotate("## 04-01\n- Ring (#11, #19).", DAYS, BOUNDS) == "## 04-01\n- Ring (#11, #19 on 04-01 to 04-03)."


def test_bold_heading_with_crlf_speaks_for_its_day():
    text = "**1 April**\r\n- Ring (#11).\r"
    assert summary_stamps._annotate_citation_dates(text, DAYS, BOUNDS) == text


def test_heading_requires_year_when_sources_span_years():
    annotate = summary_stamps._annotate_citation_dates
    days = {11: ("2031-04-01", True), 12: ("2032-04-01", True)}
    bounds = ("2031-04-01", "2032-04-01")
    assert annotate("## 04-01\n- Ring (#11, #12).", days, bounds) == (
        "## 04-01\n- Ring (#11, #12 on 2031-04-01 to 2032-04-01)."
    )
    full_date = "## 2031-04-01\n- Ring (#11)."
    assert annotate(full_date, days, bounds) == full_date


def test_line_endings_and_whitespace_are_preserved():
    text = "- A (#11)\r\n\n  - b  (#19)\t\n\nlast"
    result = summary_stamps._annotate_citation_dates(text, DAYS, BOUNDS)
    assert result == "- A (#11 on 04-01)\r\n\n  - b  (#19 on 04-03)\t\n\nlast"
    assert summary_stamps._annotate_citation_dates(result, DAYS, (BOUNDS[0], BOUNDS[0])) == text


@pytest.mark.parametrize("listed_date", ["; 2031-04-01", ", 04-02", "; 12-14"])
def test_dates_do_not_become_a_list_of_own_numbers(listed_date):
    times = {i: (BOUNDS[int(i == 2031)], True) for i in (1, 2, 4, 11, 12, 14, 2031)}
    text = f"- Ring (#11{listed_date})."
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


def test_own_rows_without_usable_times_lose_invented_dates(tmp_path):
    instance = _engine(tmp_path, **SETTINGS)
    try:
        first, second, unknown, unrenderable = _append_rows(
            instance, (FIRST, True), (SECOND, True), (FIRST, False), (1e20, False),
        )
        conn = instance._store.connection
        conn.execute("UPDATE messages SET timestamp='unknown' WHERE store_id=?", (unknown,))
        text = f"- Ring (#{unknown} on 11-27) and (#{first}, #{unrenderable} on 11-27)."
        assert summary_stamps.with_coverage_line(
            conn, [first, second, unknown, unrenderable], "messages", text, "UTC", citation_dates=True,
        ) == (
            f"Covers: 2026-11-24 23:00Z to 2026-11-25 23:00Z (#{first} to #{unrenderable}).\n"
            f"- Ring (#{unknown}) and (#{first}, #{unrenderable})."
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


@pytest.mark.parametrize(("enabled", "version"), [(True, 4), (False, 4), (True, 5)], ids=["on", "off", "prompt-v5"])
def test_leaf_stores_citation_dates_and_replays_warm_and_cold(tmp_path, monkeypatch, enabled, version):
    settings = dict(SETTINGS, summary_citation_dates=enabled, summary_prompt_version=version,
                    background_leaf_prep_enabled=False)
    instance = _engine(tmp_path, **settings)
    try:
        view = _dated_view(instance)[:32]
        instance.ingest(view)
        first, second = (row[0] for row in instance._store.connection.execute(
            "SELECT store_id FROM messages WHERE role='user' ORDER BY store_id LIMIT 2"
        ))
        reply = f"- Ring (#{first}).\n- Knock (#{second})." + HINT
        monkeypatch.setattr(escalation, "_invoke_summary_llm", lambda *a, **k: reply)
        out = _compress(instance, view)
        leaf = _nodes(instance)[0]
        assert {first, second} <= set(leaf.source_ids)
        expected = f"- Ring (#{first} on 11-24).\n- Knock (#{second} on 11-25)." + HINT if enabled else reply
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


@pytest.mark.parametrize("case", [
    "one-day-children", "copied-dates", "copied-date-beside-other-date", "off", "stamps-off", "prompt-v1", "prompt-v5",
])
def test_merge_stores_expected_citation_dates(tmp_path, monkeypatch, case):
    version = {"prompt-v1": 1, "prompt-v5": 5}.get(case, 4)
    settings = dict(SETTINGS, summary_citation_dates=case != "off",
                    summary_input_stamps=case != "stamps-off", summary_prompt_version=version)
    instance = _engine(tmp_path, **settings)
    try:
        first, second = _append_rows(instance, (FIRST, True), (SECOND, False))
        if case == "copied-dates":
            left = f"- Ring (#{first} on 11-29)."
            right = f"- Knock (#{second} on ~11-25)."
        elif case == "copied-date-beside-other-date":
            left = f"- Ring (#{first} on 11-24)."
            right = f"- Knock (#{second})."
        else:
            left, right = f"- Ring (#{first}).", f"- Knock (#{second})."
        left_sources, right_sources = [first], [second]
        if case in ("copied-dates", "copied-date-beside-other-date"):
            later, earlier = _append_rows(instance, (SECOND, False), (FIRST, True))
            left_sources.append(later)
            right_sources.append(earlier)
        children = [instance._dag.get_node(_node(instance, "S", 0, f"{text}\n{BACKGROUND}", sources))
                    for text, sources in ((left, left_sources), (right, right_sources))]
        reply = f"{left}\n{right}"
        if case == "copied-date-beside-other-date":
            reply = f"{left[:-1]}, withdrawn 2026-11-25 (#{second})."
        monkeypatch.setattr(escalation, "_invoke_summary_llm", lambda *a, **k: reply)
        assert instance._condense_summary_nodes(children) is not None
        low, high, merged = _nodes(instance)
        assert [low, high] == children
        expected = reply
        if case in ("one-day-children", "copied-dates", "prompt-v5"):
            expected = f"- Ring (#{first} on 11-24).\n- Knock (#{second} on ~11-25)."
        high_id = max(left_sources + right_sources)
        _assert_stored(merged, f"Covers: 2026-11-24 23:00Z to ~2026-11-25 23:00Z (#{first} to #{high_id}).\n"
                               f"{expected}")
    finally:
        instance.shutdown()


def test_merge_keeps_indented_cited_hint_and_short_form(tmp_path, monkeypatch):
    instance = _engine(tmp_path, **SETTINGS, summary_citation_dates=True)
    try:
        first, second = _append_rows(instance, (FIRST, True), (SECOND, True))
        children = [instance._dag.get_node(_node(instance, "S", 0, BACKGROUND, [i])) for i in (first, second)]
        hint = f"synthetic turns (#{second})"
        closing = f"  Expand for details about: {hint}"
        reply = f"- Ring (#{first}).\n{closing}"
        monkeypatch.setattr(escalation, "_invoke_summary_llm", lambda *a, **k: reply)
        assert instance._condense_summary_nodes(children) is not None
        merged = _nodes(instance)[-1]
        assert merged.expand_hint == hint
        assert summary_prefix._short_summary_part_text(merged) is not None
        _assert_stored(merged, f"Covers: 2026-11-24 23:00Z to 2026-11-25 23:00Z (#{first} to #{second}).\n"
                               f"- Ring (#{first} on 11-24).\n{closing}")
    finally:
        instance.shutdown()


@pytest.mark.parametrize(("first_day", "last_day", "citation_day"), [
    ("2026-11-24", "2026-11-26", "11-24"),
    ("2026-12-31", "2027-01-02", "2026-12-31"),
], ids=["same-year", "across-years"])
def test_merge_dates_citations_when_uncited_rows_span_other_days(tmp_path, monkeypatch, first_day, last_day, citation_day):
    instance = _engine(tmp_path, **SETTINGS, summary_citation_dates=True)
    try:
        start = datetime.fromisoformat(f"{first_day}T23:00:00+00:00").timestamp()
        first, same_day, second_day, third_day = _append_rows(
            instance, (start, True), (start + 60, True), (start + 86400, True), (start + 2 * 86400, True),
        )
        children = [instance._dag.get_node(_node(instance, "S", 0, BACKGROUND, sources))
                    for sources in ([first, same_day], [second_day, third_day])]
        reply = f"- Ring (#{first}, #{same_day})."
        monkeypatch.setattr(escalation, "_invoke_summary_llm", lambda *a, **k: reply)
        assert instance._condense_summary_nodes(children) is not None
        _assert_stored(_nodes(instance)[-1],
                       f"Covers: {first_day} 23:00Z to {last_day} 23:00Z (#{first} to #{third_day}).\n"
                       f"- Ring (#{first}, #{same_day} on {citation_day}).")
    finally:
        instance.shutdown()


@pytest.mark.parametrize("enabled", [True, False], ids=["on", "off"])
def test_level3_repair_leaves_undated_citations_in_leaf_and_condensed_node(tmp_path, monkeypatch, enabled):
    instance = _engine(tmp_path, **SETTINGS, summary_citation_dates=enabled, l3_truncate_tokens=512)
    try:
        first, second = _append_rows(instance, (FIRST, True), (SECOND, False))
        text = f"Fragment.{escalation._L3_TRUNCATION_MARKER}More text."
        fragment = _node(instance, "S", 0, text, [first, second])
        condensed = _node(instance, "S", 1, "Old condensed text.", [fragment], "nodes")
        leaf_reply = f"- Ring (#{second}). A short step in the invented story about the bell." + HINT
        condensed_reply = f"- Knock (#{second})." + HINT
        replies = iter((leaf_reply, condensed_reply))
        monkeypatch.setattr(escalation, "_invoke_summary_llm", lambda *a, **k: next(replies))
        result = level3_repair.repair_level3_fragments(instance)
        assert [group["outcome"] for group in result["groups"]] == ["repaired"]
        assert result["calls"] == 2
        for node_id, reply in ((fragment, leaf_reply), (condensed, condensed_reply)):
            repaired = instance._dag.get_node(node_id)
            _assert_stored(repaired, f"Covers: 2026-11-24 23:00Z to ~2026-11-25 23:00Z (#{first} to #{second}).\n"
                                     f"{reply}")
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


def test_citation_dates_config_is_env_only(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    assert LCMConfig.from_env().summary_citation_dates
    (tmp_path / "config.yaml").write_text("lcm:\n  summary_citation_dates: false\n", encoding="utf-8")
    yaml_only = LCMConfig.from_env()
    assert yaml_only.summary_citation_dates
    assert "summary_citation_dates" in yaml_only.ignored_config_yaml_lcm_keys

    monkeypatch.setenv("LCM_SUMMARY_CITATION_DATES", "true")
    assert LCMConfig.from_env().summary_citation_dates


@pytest.mark.parametrize(("coverage", "stamps", "version", "warn"), [
    ("false", "true", "4", True), ("true", "false", "4", True), ("true", "true", "1", True),
    ("false", "false", "1", True), ("true", "true", "4", False), ("true", "true", "5", False),
], ids=["coverage-off", "stamps-off", "prompt-v1", "all-missing", "prompt-v4", "prompt-v5"])
def test_citation_dates_warn_once_when_requirements_are_missing(tmp_path, monkeypatch, coverage, stamps, version, warn):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("LCM_SUMMARY_CITATION_DATES", "true")
    monkeypatch.setenv("LCM_SUMMARY_COVERAGE_LINE", coverage)
    monkeypatch.setenv("LCM_SUMMARY_INPUT_STAMPS", stamps)
    monkeypatch.setenv("LCM_SUMMARY_PROMPT_VERSION", version)
    configured = LCMConfig.from_env()
    warnings = [w for w in configured.config_source_warnings if "LCM_SUMMARY_CITATION_DATES" in w]
    assert warnings == ([
        "LCM_SUMMARY_CITATION_DATES has no effect unless LCM_SUMMARY_COVERAGE_LINE=true, "
        "LCM_SUMMARY_INPUT_STAMPS=true and LCM_SUMMARY_PROMPT_VERSION is 4 or 5",
    ] if warn else [])


def test_missing_input_labels_do_not_turn_a_number_into_a_message_date(tmp_path, monkeypatch):
    instance = _engine(tmp_path, **SETTINGS, background_leaf_prep_enabled=False)
    try:
        view = _dated_view(instance)[:32]
        instance.ingest(view)
        first = instance._store.connection.execute("SELECT MIN(store_id) FROM messages WHERE role='user'").fetchone()[0]
        reply = f"- Ring (#{first})." + HINT
        monkeypatch.setattr(instance, "_selected_leaf_stamps", lambda *a, **k: {})
        monkeypatch.setattr(escalation, "_invoke_summary_llm", lambda *a, **k: reply)
        _compress(instance, view)
        leaf = _nodes(instance)[0]
        assert first in leaf.source_ids
        assert leaf.summary.startswith("Covers: ") and leaf.summary.endswith(reply)
    finally:
        instance.shutdown()
