"""Citation dates derived from synthetic source rows and fake provider replies."""

from datetime import datetime, timezone

import pytest

from hermes_lcm import escalation, summary_stamps
from hermes_lcm.tokens import count_tokens
from tests.test_787_slice1_background_leaf_prep import _crossing_view, _engine
from tests.test_summary_coverage_line import (
    _assert_replay, _compress, _nodes, _stored_row_signature,
)

FIRST = datetime(2026, 11, 24, 23, 0, tzinfo=timezone.utc).timestamp()
SECOND = FIRST + 86400
SETTINGS = dict(summary_coverage_line=True, summary_input_stamps=True, summary_prompt_version=4, embeddings_enabled=False)
HINT = "\nExpand for details about: synthetic turns"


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
        _assert_stored(leaf, expected)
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
        assert leaf.summary == reply
    finally:
        instance.shutdown()


DAYS = {
    11: ("2031-04-01", True), 12: ("2031-04-01", True), 15: ("2031-04-02", False),
    19: ("2031-04-03", True), 20: ("2031-04-03", False), 30: None,
}
BOUNDS = ("2031-04-01", "2031-04-03")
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
