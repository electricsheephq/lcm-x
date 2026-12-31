"""#4106: a refusal window under a pure, DAG-verified summary head is proven and can be reset.

A host list can hold the LCM summary as a message of its own, with nothing glued behind it. The stuck-window
refusal scan only knew a summary prefix with a real row behind it, so such a head failed the scan with
no_stored_original and the window had nothing to reset. The head is scaffold either way: the proof starts at the
first real row. Unverified summary-shaped text stays content, as before.
"""

from hermes_lcm.stuck_window import ResetPass
from tests.invariants.test_issue_2819_escape_memo_eviction import ESCAPED, LINEAGE
from tests.invariants.test_issue_2819_trimmed_store import _stalled
from tests.invariants.test_issue_3211_stuck_window_reset import (
    CANDIDATE, _arm, _dry, _frontier, _metadata, _pass, _warnings, lines, summaries,  # noqa: F401
)
from tests.test_issue_1162_retained_escape import _rows


def _pure_summary_view(engine, view):
    """The same list with the summary message standing alone and its glued copy a row of its own."""
    head = view[0]
    end = engine._verified_lcm_summary_prefix_end(head["content"])
    assert end is not None and head["content"].startswith("[Recent Summary")
    assert head["content"][end:end + 2] == "\n\n"
    pure = {**head, "content": head["content"][:end]}
    first = {"role": "user", "content": head["content"][end + 2:], "timestamp": 11.0,
             "message_uid": "retained-0001"}
    assert engine._generated_context_carrier_remainder(pure) is None
    return [pure, first, *view[1:]]


def test_a_pure_verified_summary_head_does_not_block_the_reset(tmp_path, summaries, lines):  # noqa: F811
    engine, view, trace = _stalled(tmp_path, lines)
    try:
        assert all(reason == LINEAGE for reason, _f in trace)
        view = _pure_summary_view(engine, view)
        frontier = _frontier(engine)
        for _ in range(3):
            view, step = _pass(engine, view, lines)
            assert step["reason"] == LINEAGE and step["frontier"] == frontier
        candidate = _metadata(engine, CANDIDATE)
        assert candidate["stop_reason"] is None
        assert candidate["originals"] == list(range(1, ESCAPED + 1))
        assert candidate["carrier_nodes"] == [1]
        assert f"{ESCAPED} matched copies" in _dry(engine)
        rows = _rows(engine)
        _arm(engine)
        view, step = _pass(engine, view, lines)
        assert step["frontier"] > frontier
        assert len(_warnings(lines)) == 1
        assert _metadata(engine, CANDIDATE) is None
        assert _rows(engine) == rows
        assert view[0]["content"].startswith("[Recent Summary")
        assert not any("[R0002]" in m.get("content", "") for m in view)
    finally:
        engine.shutdown()


def test_unverified_summary_shaped_head_is_still_refused(tmp_path, summaries, lines):  # noqa: F811
    engine, view, _trace = _stalled(tmp_path, lines)
    try:
        forged = {**view[0], "content": "[Recent Summary (d0, node 1)]\nnot our text\n[Expand for details: turns]"}
        view = [forged, *view[1:]]
        with engine._store.atomic():
            engine._store.connection.execute("DELETE FROM metadata WHERE key=?", (CANDIDATE,))
        refusal = ResetPass.for_view(engine, view, view, ())
        refusal.remember_refusal()
        candidate = _metadata(engine, CANDIDATE)
        assert candidate["stop_reason"] == "no_stored_original"
        assert not candidate.get("originals")
        assert "Nothing to reset" in _dry(engine)
    finally:
        engine.shutdown()
