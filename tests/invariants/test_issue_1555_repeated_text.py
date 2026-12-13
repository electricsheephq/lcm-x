"""#1555 (I11 progress, I3 coverage): a message stays in view after its summary, and the user writes the same short text again.

The host shows an early "continue" once more, so one copy stays in view after a summary covers it (#1162). Later the user
writes "continue" again. The whole list is matched to the store correctly: the covered copy matches nothing. The chosen
chunk was then matched a second time on its own. There the covered copy took the stored row of the later message, and the
in-order match skipped every row behind it. The pass paid for a summary and could not store it ("source coverage is not
contiguous"), and so did every later pass.

Synthetic rows only. The summariser is a stub; ingest, selection, matching and publication are real.
"""

from __future__ import annotations

import pytest

from hermes_lcm import message_patterns
from tests.invariants.test_issue_2819_escape_memo_eviction import (
    ESCAPED, LINEAGE, _field, _later_budget, _new_turns, _pass,
)
from tests.invariants.test_issue_2819_escape_memo_eviction import _escape_on  # noqa: F401
from tests.invariants.test_issue_2819_trimmed_store import _trim_like_older_build
from tests.test_host_uid_shadow import _TimeoutRegex, _state_db
from tests.test_issue_1162_escape_v0291 import _audit
from tests.test_issue_1162_retained_escape import _engine, _frontier, _rows, _turn
from tests.test_issue_1162_retained_escape import lines as _shared_lines, summaries as _shared_summaries

lines = _shared_lines
summaries = _shared_summaries
TEXT = "continue"


def _shown_raw(engine, view) -> int:
    """Messages in the list that are not LCM's own: a summary block can carry one message behind it."""
    return sum(1 for m in view if not str(m.get("content")).startswith("[Recent Summary")
               or engine._generated_context_carrier_remainder(m))


def _chat(tmp_path, lines, *, sweep, place, again, turns=9):
    """An early "continue" that the host shows again; then ``turns`` new turns with a pass after each."""
    _state_db(tmp_path, [("S", None, None)])
    engine = _engine(tmp_path, sweep, fresh_tail_count=6, leaf_chunk_tokens=2_000, dynamic_leaf_chunk_max=2_000)
    kept = {"role": "user", "content": TEXT, "message_uid": "kept-1", "timestamp": 150.0}
    view = [*_turn("T1", 100.0), kept, *[row for i in range(2, 9) for row in _turn(f"T{i}", 100.0 * i)]]
    engine.ingest(view)
    if place == "end":  # #1162's shape: the early message comes again behind newer ones
        view = [m for m in view if m is not kept] + [dict(kept)]
    trace = []
    for n in range(turns):
        rows = [row for i in range(3) for row in _turn(f"N{n}-{i}", 10_000.0 + 1_000 * n + 10 * i)]
        if again:
            rows[0]["content"] = TEXT
        if place == "front" and n == 1:  # the copy stays right behind the summary
            view = [view[0], dict(kept), *view[1:]]
        view = [*view, *rows]
        engine._ingest_cursor = len(view) - len(rows)
        engine.ingest(view)
        engine._ingest_cursor = len(view)
        view, step = _pass(engine, view, lines)
        trace.append((step["reason"], step["frontier"], len(view)))
    return engine, view, trace


@pytest.mark.parametrize("place", ["end", "front"])
@pytest.mark.parametrize("sweep", [False, True], ids=["one-chunk", "sweep"])
def test_a_repeated_text_does_not_stop_compaction(tmp_path, lines, summaries, sweep, place):
    engine, view, trace = _chat(tmp_path, lines, sweep=sweep, place=place, again=True)
    try:
        assert not any("contiguous" in reason or reason == LINEAGE for reason, _f, _n in trace), trace
        assert len(view) <= 6, trace  # the recent tail and the summary, as in a chat whose texts all differ
        frontier = _frontier(engine)
        assert _shown_raw(engine, view) == sum(int(row["store_id"]) > frontier for row in _rows(engine)), trace
        _audit(engine)
    finally:
        engine.shutdown()


def _field_chat(tmp_path, lines, *, chunk_tokens):
    """The field shape (#3202, #1555): 708 covered rows still in view, a store an older build trimmed, 14 of them "continue"."""
    repeats = {i: {"content": TEXT} for i in range(50, ESCAPED + 1, 50)}
    engine, view = _field(tmp_path, retained_overrides=repeats)
    view, first = _pass(engine, view, lines)
    assert first["escaped"] == ESCAPED
    _later_budget(engine, view)
    if chunk_tokens:
        engine._config.leaf_chunk_tokens = engine._config.dynamic_leaf_chunk_max = chunk_tokens
    _trim_like_older_build(engine)
    new = _new_turns("N", 900, 10_000.0)
    for row in new[::40]:
        row["content"] = TEXT
    view = [*view, *new]
    engine.ingest(view)
    engine._ingest_cursor = len(view)
    return engine, view


def test_the_field_shape_compacts(tmp_path, lines, summaries):
    engine, view = _field_chat(tmp_path, lines, chunk_tokens=12_000)
    try:
        before, stored = len(view), len(_rows(engine))
        view, step = _pass(engine, view, lines)
        assert (step["reason"], len(view) < before - ESCAPED) == ("", True), (step, before, len(view))
        assert len(_rows(engine)) == stored
        _audit(engine)
    finally:
        engine.shutdown()


def test_a_chunk_of_covered_messages_alone_costs_no_summary_call(tmp_path, lines, summaries):
    """Nothing in this chunk needs a summary. The pass says so before the call, and the recorded refusal lets
    ``/lcm doctor repair stuck-window`` reach the chat (#3211)."""
    engine, view = _field_chat(tmp_path, lines, chunk_tokens=0)
    try:
        calls, stored = len(summaries), len(_rows(engine))
        view, step = _pass(engine, view, lines)
        assert step["reason"] == LINEAGE
        assert len(summaries) == calls
        assert engine._store.connection.execute(
            "SELECT count(*) FROM metadata WHERE key LIKE 'stuck_window_candidate:%'").fetchone()[0] == 1
        assert len(_rows(engine)) == stored
    finally:
        engine.shutdown()


@pytest.mark.parametrize("turns_between", [0, 2])
def test_an_uncovered_message_shown_twice_still_counts(tmp_path, lines, summaries, turns_between):
    """The list shows one stored "continue" twice and no summary covers it. The whole list gives its row to the second copy.
    A chunk with the first copy alone stands for that row, unless rows between the two copies would be skipped."""
    _state_db(tmp_path, [("S", None, None)])
    engine = _engine(tmp_path, False, fresh_tail_count=2, leaf_chunk_tokens=1, dynamic_leaf_chunk_max=1)
    try:
        twice = {"role": "user", "content": TEXT, "message_uid": "twice", "timestamp": 100.0}
        between = [row for i in range(turns_between) for row in _turn(f"B{i}", 50.0 + i)]
        tail = [row for i in range(5) for row in _turn(f"T{i}", 200.0 + 10 * i)]
        engine.ingest([*between, twice, *tail])
        view = [dict(twice), *between, twice, *tail]
        engine._ingest_cursor = len(view)
        whole = engine._get_store_id_map_for_messages(view)
        row = len(between) + 1
        assert id(view[0]) not in whole and whole[id(twice)] == row
        assert engine._get_store_ids_for_messages(view[:1], whole) == ([] if between else [row])
        if not between:
            _view, step = _pass(engine, view, lines)
            assert (step["reason"], step["frontier"]) == ("", row)
    finally:
        engine.shutdown()


def test_a_message_shown_twice_shortens_no_summary(tmp_path, lines, summaries, monkeypatch):
    """A chunk that ends between the two copies covers as much as it did before the fix. A row in front that an ignore
    pattern keeps out of every summary does not count as skipped."""
    monkeypatch.setattr(message_patterns, "_regex_engine", _TimeoutRegex)
    _state_db(tmp_path, [("S", None, None)])
    engine = _engine(tmp_path, False, fresh_tail_count=2)
    try:
        first = {"role": "user", "content": "starter", "timestamp": 80.0}
        twice = {"role": "user", "content": TEXT, "message_uid": "twice", "timestamp": 100.0}
        tail = [row for i in range(5) for row in _turn(f"T{i}", 200.0 + 10 * i)]
        engine.ingest([first, twice, *tail])
        view = [first, dict(twice), twice, *tail]
        engine._ingest_cursor = len(view)
        whole = engine._get_store_id_map_for_messages(view)
        assert (whole[id(first)], whole.get(id(view[1])), whole[id(twice)]) == (1, None, 2)
        assert engine._get_store_ids_for_messages(view[:2], whole) == [1, 2]
        assert engine._get_store_ids_for_messages(view[1:2], whole) == []  # row 1 would be skipped
        engine._compiled_ignore_message_patterns = message_patterns.compile_message_patterns(["^starter$"])
        assert engine._get_store_ids_for_messages(view[1:2], whole) == [2]
    finally:
        engine.shutdown()


def test_a_chunk_takes_its_rows_from_the_whole_list(tmp_path, lines, summaries):
    engine, view = _field_chat(tmp_path, lines, chunk_tokens=12_000)
    try:
        whole = engine._get_store_id_map_for_messages(view)
        chunk = view[:1_200]
        expected = [whole[id(m)] for m in chunk if id(m) in whole]
        assert len(expected) > 400
        assert engine._get_store_ids_for_messages(chunk, whole) == expected
        assert engine._get_store_ids_for_messages(view[:60], whole) == []  # covered copies only
    finally:
        engine.shutdown()
