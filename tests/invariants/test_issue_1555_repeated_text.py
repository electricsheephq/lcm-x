"""#1555 (I11 progress, I3 coverage): a message stays in view after its summary, and the user writes the same short text again.

The host shows an early "continue" once more, so one copy stays in view after a summary covers it (#1162). Later the user
writes "continue" again. The whole list is matched to the store correctly: the covered copy matches nothing. The chosen
chunk was then matched a second time on its own. There the covered copy took the stored row of the later message, and the
in-order match skipped every row behind it. The pass paid for a summary and could not store it ("source coverage is not
contiguous"), and so did every later pass.

Synthetic rows only. The summariser is a stub; ingest, selection, matching and publication are real.
"""

from __future__ import annotations

from tests.old_form import old_form
import json

import pytest

from hermes_lcm import engine as engine_module, message_patterns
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
        assert len(old_form(view)) <= 6, trace  # the recent tail and the summary, as in a chat whose texts all differ
        frontier = _frontier(engine)
        assert _shown_raw(engine, old_form(view)) == sum(int(row["store_id"]) > frontier for row in _rows(engine)), trace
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


def test_a_chunk_of_covered_messages_alone_can_be_repaired(tmp_path, lines, summaries):
    """Nothing in this chunk needs a summary. The pass still pays for one, as before the fix, but now it names the state, and
    the recorded refusal lets ``/lcm doctor repair stuck-window`` reach the chat (#3211)."""
    engine, view = _field_chat(tmp_path, lines, chunk_tokens=0)
    try:
        calls, stored = len(summaries), len(_rows(engine))
        view, step = _pass(engine, view, lines)
        assert step["reason"] == LINEAGE
        assert len(summaries) == calls + 1 and _sources(engine)[-1:] != [[]]
        assert engine._store.connection.execute(
            "SELECT count(*) FROM metadata WHERE key LIKE 'stuck_window_candidate:%'").fetchone()[0] == 1
        assert len(_rows(engine)) == stored
    finally:
        engine.shutdown()


def _sources(engine) -> list[list[int]]:
    return [json.loads(ids) for (ids,) in engine._store.connection.execute(
        "SELECT source_ids FROM summary_nodes WHERE depth = 0 ORDER BY node_id")]


def _shown_twice(tmp_path, monkeypatch, *, front, chunk_tokens, copy_in_front=False):
    """One stored message that the list shows twice, the copy first (a merged turn leaves this, #563). No summary covers it."""
    monkeypatch.setattr(message_patterns, "_regex_engine", _TimeoutRegex)
    _state_db(tmp_path, [("S", None, None)])
    engine = _engine(tmp_path, False, fresh_tail_count=2, leaf_chunk_tokens=chunk_tokens, dynamic_leaf_chunk_max=chunk_tokens)
    twice = {"role": "user", "content": TEXT, "message_uid": "twice", "timestamp": 100.0}
    tail = [row for i in range(5) for row in _turn(f"T{i}", 200.0 + 10 * i)]
    engine.ingest([*front, twice, *tail])
    if any(row["content"] == "PING" for row in front):  # the prompt is stored; the pattern comes later
        engine._config.ignore_message_patterns = ["^PING$"]
        engine._compiled_ignore_message_patterns = message_patterns.compile_message_patterns(["^PING$"])
    view = [dict(twice), *front, twice, *tail] if copy_in_front else [*front, dict(twice), twice, *tail]
    engine._ingest_cursor = len(view)
    return engine, view


START = {"role": "user", "content": "starter", "timestamp": 80.0}
PROMPT = {"role": "user", "content": "PING", "timestamp": 81.0}
REPLY = {"role": "assistant", "content": "pong", "timestamp": 82.0}


@pytest.mark.parametrize("anchor", ["true", "false"])
@pytest.mark.parametrize(("front", "chunk_tokens", "sources"), [
    ([], 1, [1]),
    ([START], 16, [1, 2]),
    ([PROMPT], 1, [2]),
    ([PROMPT, REPLY], 16, [3]),
    ([START, PROMPT, REPLY], 24, [1, 4]),
], ids=["nothing", "message", "ignored-prompt", "ignored-turn", "message-and-ignored-turn"])
def test_a_message_shown_twice_is_covered_as_before(
        tmp_path, lines, summaries, monkeypatch, front, chunk_tokens, sources, anchor):
    """The whole list gives the row to the second copy, and the chunk ends between the two. The first copy still stands for
    the row, whatever is left out of the summary on purpose in front of it. Three earlier forms of this fix did less here."""
    monkeypatch.setenv("LCM_IDENTITY_ANCHOR", anchor)
    engine, view = _shown_twice(tmp_path, monkeypatch, front=front, chunk_tokens=chunk_tokens)
    try:
        whole = engine._get_store_id_map_for_messages(view)
        assert id(view[len(front)]) not in whole and whole[id(view[len(front) + 1])] == len(front) + 1
        _view, step = _pass(engine, view, lines)
        assert (step["reason"], step["frontier"], _sources(engine)) == ("", len(front) + 1, [sources])
        _audit(engine)
    finally:
        engine.shutdown()


def test_a_copy_far_in_front_stores_nothing(tmp_path, lines, summaries, monkeypatch):
    """Two turns lie between the copies. The first copy alone would jump over their rows, so nothing is stored."""
    front = [row for i in range(2) for row in _turn(f"B{i}", 50.0 + i)]
    engine, view = _shown_twice(tmp_path, monkeypatch, front=front, chunk_tokens=1, copy_in_front=True)
    try:
        _view, step = _pass(engine, view, lines)
        assert (step["reason"], step["frontier"], _sources(engine)) == (LINEAGE, 0, [])
    finally:
        engine.shutdown()


@pytest.mark.parametrize("copies", [("first", "last"), ("first", "last", "first")], ids=["two", "three"])
def test_a_part_that_a_rescue_can_shorten_is_not_refused_before_the_call(tmp_path, lines, summaries, monkeypatch, copies):
    """The host shows "first" and "last" once more in front of the rows between them. Together they skip those rows, but the
    summariser refuses the two together, and "first" alone can be stored: as before the fix."""
    _state_db(tmp_path, [("S", None, None)])
    tokens = {2: 20, 3: 32}[len(copies)]  # the part holds all the copies and nothing else
    engine = _engine(tmp_path, False, fresh_tail_count=2, leaf_chunk_tokens=tokens, dynamic_leaf_chunk_max=tokens)
    real = engine_module.summarize_with_escalation

    def limited(**kwargs):
        if "[first]" in kwargs["text"] and "[last]" in kwargs["text"]:
            raise RuntimeError("maximum context length exceeded")
        return real(**kwargs)

    monkeypatch.setattr(engine_module, "summarize_with_escalation", limited)
    try:
        first, last = ({"role": "user", "content": f"[{name}] one two three", "message_uid": name, "timestamp": at}
                       for name, at in (("first", 100.0), ("last", 300.0)))
        stored = [first, *_turn("M", 200.0), last, *[row for i in range(3) for row in _turn(f"N{i}", 500.0 + 10 * i)]]
        engine.ingest(stored)
        view = [*(dict({"first": first, "last": last}[name]) for name in copies), *stored]
        engine._ingest_cursor = len(view)
        _view, step = _pass(engine, view, lines)
        assert (step["frontier"], _sources(engine)[:1]) == (1, [[1]]), step
        _audit(engine)
    finally:
        engine.shutdown()


def test_a_copy_moves_on_when_the_next_row_has_its_text(tmp_path, lines, summaries):
    """A covered "continue" is shown again in front, and the next uncovered row is another "continue". The copy stands for
    it and no row is skipped: as before the fix."""
    _state_db(tmp_path, [("S", None, None)])
    engine = _engine(tmp_path, False, fresh_tail_count=2, leaf_chunk_tokens=1, dynamic_leaf_chunk_max=1)
    try:
        old = {"role": "user", "content": TEXT, "message_uid": "old", "timestamp": 100.0}
        again = {"role": "user", "content": TEXT, "message_uid": "again", "timestamp": 400.0}
        view = [old, *_turn("T", 200.0), again, *[row for i in range(3) for row in _turn(f"N{i}", 500.0 + 10 * i)]]
        engine.ingest(view)
        engine._ingest_cursor = len(view)
        while (frontier := _frontier(engine)) < 3:
            view, step = _pass(engine, view, lines)
            assert step["frontier"] > frontier, step
        view = [view[0], dict(old), *view[1:]]
        engine._ingest_cursor = len(view)
        _view, step = _pass(engine, view, lines)
        assert (step["reason"], step["frontier"], _sources(engine)[-1]) == ("", 4, [4])
        _audit(engine)
    finally:
        engine.shutdown()


def test_no_summary_is_stored_without_a_source(tmp_path, lines, summaries, monkeypatch):
    """The host shows its whole list again. The chunk holds a covered "continue" and the reply to an ignored prompt, and
    "continue" comes again later. Only the reply has a row of its own here, and it is left out of the summary on purpose."""
    monkeypatch.setenv("LCM_IDENTITY_ANCHOR", "false")
    monkeypatch.setattr(message_patterns, "_regex_engine", _TimeoutRegex)
    _state_db(tmp_path, [("S", None, None)])
    engine = _engine(tmp_path, False, fresh_tail_count=2, leaf_chunk_tokens=1, dynamic_leaf_chunk_max=1,
                     ignore_message_patterns=["^PING$"])
    try:
        view = [{"role": "user", "content": TEXT, "message_uid": "old", "timestamp": 70.0}, PROMPT, REPLY, *_turn("M", 100.0),
                {"role": "user", "content": TEXT, "message_uid": "later", "timestamp": 400.0},
                *[row for i in range(3) for row in _turn(f"N{i}", 500.0 + 10 * i)]]
        engine.ingest(view)
        engine._ingest_cursor = len(view)
        _view, step = _pass(engine, list(view), lines)
        assert (step["frontier"], _sources(engine)) == (1, [[1]])
        engine._config.leaf_chunk_tokens = engine._config.dynamic_leaf_chunk_max = 16
        engine._ingest_cursor = len(view)
        _view, step = _pass(engine, list(view), lines)
        assert (step["reason"], step["frontier"], _sources(engine)) == (LINEAGE, 1, [[1]])
    finally:
        engine.shutdown()
