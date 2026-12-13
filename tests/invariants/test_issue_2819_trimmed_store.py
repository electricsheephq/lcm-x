"""#2819 follow-up / #3202: a store whose escape memo an older build already trimmed.

Synthetic rows only. ``_trim_like_older_build`` rewrites the persisted memo to the 256 highest row ids, as every
build before the #2819 fix did, so the host copies of the other escaped rows have no coverage proof left.
"""

from __future__ import annotations

import json
import time

from tests.invariants.test_issue_2819_escape_memo_eviction import (
    LINEAGE, TAIL, _escape_once, _new_turns, _pass,
)
from tests.test_issue_1162_retained_escape import _frontier, _rows
from tests.test_issue_1162_retained_escape import lines as _shared_lines, summaries as _shared_summaries
from tests.invariants.test_issue_2819_escape_memo_eviction import _escape_on  # noqa: F401

lines = _shared_lines
summaries = _shared_summaries


def _trim_like_older_build(engine) -> None:
    key = engine._replay_snapshot_metadata_key("retained_escape")
    rows = engine._store.read_metadata_json(key)
    keep = set(sorted({int(item["store_id"]) for item in rows})[-256:])
    rows = [item for item in rows if int(item["store_id"]) in keep]
    engine._store.write_metadata_json([key], json.dumps(rows, sort_keys=True))
    engine._retained_escape_memos = {}


def _stalled(tmp_path, lines):
    engine, view, retained_ids = _escape_once(tmp_path, lines)
    _trim_like_older_build(engine)
    assert set(engine._retained_escape_memo().values()) == set(retained_ids[-256:])
    view = [*view, *_new_turns("N", TAIL // 2, 10_000.0)]  # the R copies leave the fresh tail
    engine.ingest(view)
    engine._ingest_cursor = len(view)
    trace = []
    for turn in range(3):
        view = [*view, *_new_turns(f"P{turn}-", 1, 30_000.0 + 10 * turn)]
        engine.ingest(view)
        engine._ingest_cursor = len(view)
        view, step = _pass(engine, view, lines)
        trace.append((step["reason"], step["frontier"]))
    return engine, view, trace


def test_trimmed_store_compacts_again(tmp_path, summaries, lines):
    """The #3202 state after an upgrade: the covered messages in view have no proof left, and the passes go on behind them."""
    engine, _view, trace = _stalled(tmp_path, lines)
    try:
        assert not any(reason for reason, _f in trace), trace
        assert [f for _r, f in trace] == sorted({f for _r, f in trace}), trace
    finally:
        engine.shutdown()


def test_workaround_new_session_on_the_same_conversation(tmp_path, summaries, lines):
    """#3202 workaround probe: a fresh session (as /new starts it: a new id, no parent, the same gateway
    conversation). The old rows stay stored and searchable; the new session's view holds only new turns."""
    from tests.test_host_uid_shadow import _state_db

    engine, _view, trace = _stalled(tmp_path, lines)
    try:
        frontier, stored = _frontier(engine), len(_rows(engine))
        old_backlog = [r for r in _rows(engine) if int(r["store_id"]) > frontier]
        _state_db(tmp_path, [("S", None, None), ("S2", None, None)])
        engine.on_session_start("S2", platform="cli", context_length=200_000, conversation_id="conv")
        view = _new_turns("F", 20, 50_000.0)
        engine.ingest(view)
        engine._ingest_cursor = len(view)
        results = []
        for turn in range(3):
            view = [*view, *_new_turns(f"Q{turn}-", 1, 60_000.0 + 10 * turn)]
            engine.ingest(view)
            engine._ingest_cursor = len(view)
            started = time.monotonic()
            view, step = _pass(engine, view, lines)
            results.append((step["reason"], step["frontier"], round(time.monotonic() - started, 3)))
        s1_rows = engine._store.get_session_messages("S", limit=100_000)
        covered = set()
        for node in engine._dag._conn.execute("SELECT node_id FROM summary_nodes").fetchall():
            n = engine._dag.get_node(node[0])
            covered.update(int(x) for x in (getattr(n, "source_ids", None) or []))
        s1_ids = [int(r["store_id"]) for r in s1_rows]
        s2_ids = [int(r["store_id"]) for r in engine._store.get_session_messages("S2", limit=100_000)]
        print(f"COVERAGE s1={len(s1_ids)} s1_covered={len([i for i in s1_ids if i in covered])} "
              f"s1_uncovered_range={min([i for i in s1_ids if i not in covered], default=None)}.."
              f"{max([i for i in s1_ids if i not in covered], default=None)} s2={len(s2_ids)} "
              f"s2_covered={len([i for i in s2_ids if i in covered])} s2_min={min(s2_ids)} "
              f"engine_frontier={engine._last_compacted_store_id} lifecycle_frontier={_frontier(engine)}")
        hits = engine._store.search("R0001")
        s1_after = [r for r in s1_rows if int(r["store_id"]) > frontier]
        print(f"WORKAROUND stalled={trace} new_session={results} old_frontier={frontier} "
              f"old_rows={len(s1_rows)} old_backlog_before={len(old_backlog)} old_backlog_after={len(s1_after)} "
              f"search_R0001_hits={len(hits)} stored_before={stored} stored_after={len(engine._store.get_session_messages('S', limit=100_000)) + len(engine._store.get_session_messages('S2', limit=100_000))}")
        assert not any(reason == LINEAGE for reason, *_ in results), results
        assert len(s1_rows) == stored  # nothing of the old session is lost
        assert hits
    finally:
        engine.shutdown()


def test_workaround_probe_old_backlog_after_new_session(tmp_path, summaries, lines):
    """Probe: what the new-session workaround leaves behind for the old session's raw backlog."""
    from tests.test_host_uid_shadow import _state_db

    engine, view_s1, _trace = _stalled(tmp_path, lines)
    try:
        frontier = _frontier(engine)
        _state_db(tmp_path, [("S", None, None), ("S2", None, None)])
        engine.on_session_start("S2", platform="cli", context_length=200_000, conversation_id="conv")
        view = _new_turns("F", 400, 50_000.0)  # enough new turns for a leaf outside the fresh tail
        engine.ingest(view)
        engine._ingest_cursor = len(view)
        view, step = _pass(engine, view, lines)
        after = _frontier(engine)
        hits = engine._store.search("N300")  # an old-session row above the old frontier, never summarised
        print(f"PROBE2 old_frontier={frontier} new_frontier={after} reason={step['reason']!r} "
              f"search_old_backlog_hits={len(hits)}")
        # Resume the old session with its old host view.
        engine.on_session_start("S", platform="cli", context_length=200_000, conversation_id="conv")
        engine._ingest_cursor = len(view_s1)
        before = len(_rows(engine))
        out, step2 = _pass(engine, view_s1, lines)
        kept = sum("N300" in (m.get("content") or "") for m in out)
        print(f"PROBE2 resume reason={step2['reason']!r} frontier={_frontier(engine)} rows_before={before} "
              f"rows_after={len(_rows(engine))} returned={len(out)} N300_in_returned={kept} "
              f"in_input={sum('N300' in (m.get('content') or '') for m in view_s1)}")
    finally:
        engine.shutdown()
