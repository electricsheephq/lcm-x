"""#2819 / #3202 (I11 progress, I2 lossless): one pass escapes more retained rows than the escape memo keeps.

The field shape (#3202, v0.30.2): one pass escaped 708 retained rows whole; the memo keeps the 256 highest store
ids, so the host copies of the other 452 escaped rows look uncovered again. They sit at the head of oldest-first
selection, map nothing (their rows are at or below the frontier) and every later pass stopped with "selected leaf
chunk lacks raw store lineage" while the frontier never moved. A fresh engine on the same store (a gateway
restart) reads the same persisted memo.

Synthetic rows only. The summariser is a stub; ingest, the store-complete walk, the escape, the memo, leaf
selection, publication and the lineage guard are real.
"""

from __future__ import annotations

import logging
import re

import pytest

from tests.test_issue_1162_escape_v0291 import _audit
from tests.test_issue_1162_retained_escape import _engine, _frontier, _rows
from tests.test_issue_1162_retained_escape import lines as _shared_lines, summaries as _shared_summaries
from tests.old_joined_row import old_joined_rows  # noqa: F401  (a fixture, asked for by name)

lines = _shared_lines
summaries = _shared_summaries

ESCAPED = 708
CAP = 256
LINEAGE = "selected leaf chunk lacks raw store lineage"
TAIL = ESCAPED + 2  # the R copies and the last turn start inside the fresh tail; the first chunk is the C rows
REDACT = dict(sensitive_patterns_enabled=True, sensitive_patterns=["password_assignment"])
LATER_CHUNK = 58  # #3202's refused chunks held 58 host rows
SETTINGS = dict(fresh_tail_count=TAIL, leaf_chunk_tokens=200_000, dynamic_leaf_chunk_max=200_000,
                dynamic_leaf_chunk_enabled=False)


def _retained(i: int, secret: bool = False) -> dict:
    tail = f" password=hunter{i:04d}secret" if secret else ""
    return {"role": "user", "content": f"[R{i:04d}] retained occurrence {i}{tail}", "message_uid": f"retained-{i:04d}",
            "timestamp": 10.0 + i}


def _chunk_row(i: int) -> dict:
    return {"role": "user" if i % 2 == 0 else "assistant", "content": f"[C{i:02d}] later turn {i}",
            "timestamp": 5_000.0 + i}


def _new_turns(tag: str, n: int, ts: float) -> list[dict]:
    return [row for i in range(n) for row in (
        {"role": "user", "content": f"[{tag}{i:03d}] new question", "timestamp": ts + 2 * i},
        {"role": "assistant", "content": f"[{tag}{i:03d}] new answer", "timestamp": ts + 2 * i + 1})]


def _field(tmp_path, secret: bool = False, *, retained_overrides=None):
    """Store order: R1..R708, then C rows, then the tail. Host order: C rows first, then every R copy, then the
    tail. The first chunk is the C rows outside the fresh tail; the walk from frontier 0 meets each R row the
    tail still shows and escapes it whole. Later turns push the R copies out of the tail, to the head of
    oldest-first selection."""
    from tests.test_host_uid_shadow import _state_db

    _state_db(tmp_path, [("S", None, None)])
    engine = _engine(tmp_path, False, **SETTINGS, **(REDACT if secret else {}))
    retained = [_retained(i, secret) for i in range(1, ESCAPED + 1)]
    for i, fields in (retained_overrides or {}).items():
        retained[i - 1].update(fields)
    chunk = [_chunk_row(i) for i in range(20)]
    tail = [{"role": "user", "content": "[tail] latest question", "timestamp": 9_000.0},
            {"role": "assistant", "content": "[tail] latest answer", "timestamp": 9_001.0}]
    engine.ingest([*retained, *chunk, *tail])
    view = [*chunk, *[dict(r) for r in retained], *tail]
    engine._ingest_cursor = len(view)
    return engine, view


def _pass(engine, view, lines, clear_holds=True):
    start = len(lines)
    view = engine.compress(view, current_tokens=10_000)
    engine.note_turn_complete()
    if clear_holds:  # the hold only paces passes (#3202's were held 600 s each); a real host retries after it
        engine._clear_persisted_no_progress_hold()
        engine._no_progress_hold = None
        engine._record_retained_stop(None)
    warnings = [msg for lvl, msg in lines[start:] if lvl >= logging.WARNING]
    return view, {"reason": engine._last_compression_noop_reason, "frontier": _frontier(engine),
                  "escaped": sum(int(m.group(1)) for w in warnings
                                 if (m := re.search(r"leaf includes (\d+) retained row", w))),
                  "warnings": warnings}


def _escape_once(tmp_path, lines, secret=False):
    engine, view = _field(tmp_path, secret)
    view, first = _pass(engine, view, lines)
    ids = [int(r["store_id"]) for r in _rows(engine)]
    retained_ids = ids[:ESCAPED]
    assert first["escaped"] == ESCAPED, first["warnings"]
    assert first["frontier"] >= ids[ESCAPED + 19]  # the R rows and every C row are covered
    # The host keeps every escaped copy, right after the summary: the head of the next oldest-first chunk.
    # (The first copy is glued behind the summary as one user carrier.)
    assert view[0]["content"].startswith("[Recent Summary") and "[R0001] retained occurrence 1" in view[0]["content"]
    assert [m["content"][:7] for m in view[1:ESCAPED]] == [f"[R{i:04d}]" for i in range(2, ESCAPED + 1)]
    _later_budget(engine, view)
    return engine, view, retained_ids


def _later_budget(engine, view):
    """#3202's dynamic leaf chunk took 708 retained rows in one pass and 58-row chunks after it. The test sets
    the later leaf budget to the size of 58 R copies directly."""
    from hermes_lcm.tokens import count_messages_tokens

    budget = count_messages_tokens(view[1:LATER_CHUNK + 1])
    engine._config.leaf_chunk_tokens = engine._config.dynamic_leaf_chunk_max = budget


@pytest.fixture(autouse=True)
def _escape_on(monkeypatch):
    from hermes_lcm.engine import LCMEngine
    monkeypatch.setattr(LCMEngine, "_retained_escape_enabled", True, raising=False)


@pytest.mark.usefixtures("old_joined_rows")
def test_2819_708_escapes_keep_every_host_copy_covered(tmp_path, summaries, lines):
    engine, view, retained_ids = _escape_once(tmp_path, lines)
    try:
        memo_ids = set(engine._retained_escape_memo().values())
        frontier = _frontier(engine)
        # Every escaped row whose host copy is still in the view keeps its coverage proof, past the 256 cap.
        assert set(retained_ids) <= memo_ids, (len(memo_ids), CAP, min(memo_ids))
        copies = view[:ESCAPED]
        assert all(engine._identity_anchor_covered_view(m, {}, frontier) for m in copies)
    finally:
        engine.shutdown()


@pytest.mark.usefixtures("old_joined_rows")
@pytest.mark.parametrize("secret", [False, True], ids=["plain", "redacted"])
def test_2819_later_passes_progress_after_708_escapes(tmp_path, summaries, lines, secret):
    """``redacted``: ingest rewrites each R row (a password assignment), so the replay view that selection
    reads differs from the host list; the writer pins against both."""
    engine, view, _retained_ids = _escape_once(tmp_path, lines, secret)
    try:
        if secret:
            stored = next(r for r in _rows(engine) if r["content"].startswith("[R0002]"))
            assert "hunter0002secret" not in stored["content"]
        before = len(_rows(engine))
        frontier = _frontier(engine)
        trace = []
        view = [*view, *_new_turns("N", TAIL // 2, 10_000.0)]  # the R copies leave the fresh tail
        engine.ingest(view)
        engine._ingest_cursor = len(view)
        added = TAIL
        for turn in range(5):  # #3202: five refused passes over 3.7 h
            view = [*view, *_new_turns(f"P{turn}-", 1, 30_000.0 + 10 * turn)]
            added += 2
            engine.ingest(view)
            engine._ingest_cursor = len(view)
            view, step = _pass(engine, view, lines)
            trace.append((step["reason"], step["frontier"]))
        assert not any(reason == LINEAGE for reason, _f in trace), trace
        assert trace[-1][1] > frontier, trace
        assert len(_rows(engine)) == before + added  # nothing stored again, nothing lost
        _audit(engine)
    finally:
        engine.shutdown()


@pytest.mark.usefixtures("old_joined_rows")
def test_2819_fresh_engine_after_708_escapes(tmp_path, summaries, lines):
    """The restart question: a fresh engine on the same store reads the persisted memo."""
    engine, view, _retained_ids = _escape_once(tmp_path, lines)
    frontier = _frontier(engine)
    before = len(_rows(engine))
    engine.shutdown()
    engine = _engine(tmp_path, False, **SETTINGS)
    try:
        _later_budget(engine, view)
        copies = view[:ESCAPED]
        trace = []
        view = [*view, *_new_turns("M", TAIL // 2, 20_000.0)]  # the R copies leave the fresh tail
        engine.ingest(view)
        engine._ingest_cursor = len(view)
        added = TAIL
        for turn in range(2):
            view = [*view, *_new_turns(f"Q{turn}-", 1, 40_000.0 + 10 * turn)]
            added += 2
            engine.ingest(view)
            engine._ingest_cursor = len(view)
            view, step = _pass(engine, view, lines)
            trace.append((step["reason"], step["frontier"]))
        assert not any(reason == LINEAGE for reason, _f in trace), trace
        assert trace[-1][1] > frontier, trace
        assert len(_rows(engine)) == before + added
        assert all(engine._identity_anchor_covered_view(m, {}, frontier) for m in copies)
    finally:
        engine.shutdown()


def _older_chat(tmp_path, lines, turns):
    """#3202's refused rows (2460-2520) sit below the 708-row batch (from 3158): an EARLIER escape's copies,
    still in the view, are what the big batch evicted. Store order E1..E60, D, R1..R708, X, tail; host order
    D, X, the E copies, the R copies, tail. Pass 1's chunk is D and escapes E; 20 new rows move X out of the
    fresh tail, and pass 2's chunk is X and escapes the 708 R rows."""
    from tests.test_host_uid_shadow import _state_db

    _state_db(tmp_path, [("S", None, None)])
    tail_count = 20 + 60 + ESCAPED + 2
    engine = _engine(tmp_path, False, **{**SETTINGS, "fresh_tail_count": tail_count})
    early = [{"role": "user", "content": f"[E{i:04d}] earlier retained {i}", "message_uid": f"early-{i:04d}",
              "timestamp": 1.0 + i / 100} for i in range(1, 61)]
    d_rows = [_chunk_row(i) | {"content": f"[D{i:02d}] first chunk {i}"} for i in range(10)]
    retained = [_retained(i) for i in range(1, ESCAPED + 1)]
    x_rows = [_chunk_row(i) | {"content": f"[X{i:02d}] second chunk {i}", "timestamp": 6_000.0 + i} for i in range(20)]
    tail = [{"role": "user", "content": "[tail] latest question", "timestamp": 9_000.0},
            {"role": "assistant", "content": "[tail] latest answer", "timestamp": 9_001.0}]
    engine.ingest([*early, *d_rows, *retained, *x_rows, *tail])
    view = [*d_rows, *x_rows, *[dict(r) for r in early], *[dict(r) for r in retained], *tail]
    engine._ingest_cursor = len(view)
    view, first = _pass(engine, view, lines)
    assert first["escaped"] == 60, first["warnings"]
    view = [*view, *_new_turns("G", turns, 8_000.0)]
    engine.ingest(view)
    engine._ingest_cursor = len(view)
    view, second = _pass(engine, view, lines)
    assert second["escaped"] == ESCAPED, second["warnings"]
    return engine, view, tail_count


def _older_field(tmp_path, lines):
    engine, view, tail_count = _older_chat(tmp_path, lines, 10)
    early_ids = [int(r["store_id"]) for r in _rows(engine)][:60]
    head = next(i for i, m in enumerate(view) if "[E0001]" in m.get("content", ""))
    assert [m["content"][-12:] for m in view[head + 1:head + 60]][-1].endswith("retained 60")
    _later_budget(engine, view[head:])
    engine._config.fresh_tail_count = tail_count
    return engine, view, early_ids, head


@pytest.mark.usefixtures("no_look_past_late_messages")
def test_2819_older_escape_copies_survive_a_later_708_batch(tmp_path, summaries, lines):
    engine, view, early_ids, head = _older_field(tmp_path, lines)
    try:
        frontier = _frontier(engine)
        assert set(early_ids) <= set(engine._retained_escape_memo().values())
        assert all(engine._identity_anchor_covered_view(m, {}, frontier) for m in view[head:head + 60])
        before, added, trace = len(_rows(engine)), 0, []
        view = [*view, *_new_turns("N", 400, 10_000.0)]  # the E and R copies leave the fresh tail
        engine.ingest(view)
        engine._ingest_cursor = len(view)
        added += 800
        for turn in range(5):
            view = [*view, *_new_turns(f"P{turn}-", 1, 30_000.0 + 10 * turn)]
            added += 2
            engine.ingest(view)
            engine._ingest_cursor = len(view)
            view, step = _pass(engine, view, lines)
            trace.append((step["reason"], step["frontier"]))
        assert not any(reason == LINEAGE for reason, _f in trace), trace
        assert trace[-1][1] > frontier, trace
        assert len(_rows(engine)) == before + added
    finally:
        engine.shutdown()


def test_2819_older_copies_that_a_summary_covers_leave_the_list(tmp_path, summaries, lines):
    """#1162: the summarised copies stand behind messages that were stored later. They go, nothing else does, and the chat goes on."""
    engine, view, _tail = _older_chat(tmp_path, lines, 40)
    try:
        assert not any("[E0" in message["content"] for message in view[1:])
        covered = {sid for node in engine._dag.get_session_nodes("S") for sid in node.source_ids}
        shown = {message["content"] for message in view}
        assert all(int(row["store_id"]) in covered or row["content"] in shown for row in _rows(engine))
        assert sum("[E0001]" in prompt for prompt in summaries) == 1 and _frontier(engine) > 70
    finally:
        engine.shutdown()


def test_2819_guard_still_refuses_a_copy_with_no_memo_proof(tmp_path):
    """Control (the #2815 P5 probe, with a view): rows whose host copies are NOT in the view handed to the
    writer are still trimmed to the 256 highest ids, and an evicted copy, which has no memo entry and no
    lineage, is still refused. Only rows with a copy in view are pinned."""
    from hermes_lcm.compaction import _CompressionState, _LeafState
    from hermes_lcm.dag import SummaryNode
    from tests.invariants.test_issue_2815_part2_prefix_retry import build, digest, node_sources, row

    engine = build(tmp_path)
    try:
        stored = [row(i) for i in range(1, 601)]
        engine.ingest(stored)
        copies = [dict(m) for m in stored]
        for start in range(0, 600, 50):
            engine._record_retained_escape([(sid, "user", "shown") for sid in range(start + 1, start + 51)],
                                           copies[300:])
        assert set(engine._retained_escape_memo().values()) == set(range(45, 601))  # 301..600 pinned, then the 256 highest of the rest
        engine._dag.add_node(SummaryNode(session_id="S", summary="synthetic covered originals",
                                         source_ids=list(range(1, 601)), token_count=5, created_at=1.0))
        engine._last_compacted_store_id = 600
        before, before_nodes = digest(engine), node_sources(engine)
        assert not engine._identity_anchor_covered_view(copies[0], {}, 600)
        assert engine._identity_anchor_covered_view(copies[300], {}, 600)
        state = _CompressionState(working_messages=[copies[0]])
        action, result = engine._prepare_leaf_input(state, _LeafState(to_compact=[copies[0]]), set(), lambda *_a: 0)
        assert (action, result) == ("break", None)
        assert state.noop_reason == LINEAGE
        assert digest(engine) == before and node_sources(engine) == before_nodes
    finally:
        engine.shutdown()
