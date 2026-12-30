"""What Hermes can show at its next pre-compaction poll (#4055), and on demand (#4057)."""
import json

import pytest

from hermes_lcm import command_public
from hermes_lcm.command import handle_lcm_command
from hermes_lcm.dag import SummaryNode
from hermes_lcm.tools import lcm_doctor, lcm_status
from tests.test_issue_581_582_store_complete_survival import _big_tool_view
from tests.test_issue_668_exit_fit import _stored_turns, engine as engine, estimators as estimators


def _before_compaction(engine):
    if engine.emit_automatic_compaction_status:
        return engine.get_automatic_compaction_status_message(phase="compress", default_message="Compacting")


def _cut(engine, view, count):
    stored = engine._store.get_session_messages("S")
    tail = view[count:]
    result = engine._survival_fit(view, view, engine._survival_measure(view), "noop",
                                  request_cap=engine._survival_measure(tail) + 10)
    assert result == tail and result[-2:] == view[-2:]
    assert engine._last_survival_fit["uncovered_rows"] == count
    assert engine._store.get_session_messages("S") == stored
    return result


@pytest.mark.parametrize("project_first", [False, True], ids=["control", "tool-first"])
def test_only_the_96_message_cut_warns_at_the_next_poll(engine, caplog, project_first):
    assert _before_compaction(engine) is None
    if project_first:
        turn = _big_tool_view()[-3:] + [{"role": "assistant", "content": "Finished."}]
        engine.ingest(turn)
        stored = engine._store.get_session_messages("S")
        fitted = engine._survival_fit(turn, turn, engine._survival_measure(turn), "noop", request_cap=2000)
        assert fitted[:2] == turn[:2] and fitted[3:] == turn[3:]
        assert fitted[2]["tool_call_id"] == "call_big" and len(fitted[2]["content"]) < len(turn[2]["content"])
        assert engine._store.get_session_messages("S") == stored
        assert "dropped_rows=0" in caplog.text
    before_cut = _before_compaction(engine)
    view = fitted if project_first else []
    view = view + [row for i in range(49 if project_first else 51) for row in (
        {"role": "user", "content": f"Question {i}"},
        {"role": "assistant", "content": f"Answer {i} " + "alpha " * 200},
    )]
    engine.ingest(view)
    assert len(engine._store.get_session_messages("S", limit=1000)) == len(view)
    _cut(engine, view, 96)
    after_cut = _before_compaction(engine)
    assert (before_cut, bool(after_cut)) == (None, True)
    assert "96 older messages left live context" in after_cut and "earlier" in after_cut
    assert _before_compaction(engine) is None


def test_only_full_summary_coverage_of_the_first_cut_rearms_the_warning(engine):
    view = _stored_turns(engine, 10, 200)
    first, second = [row["store_id"] for row in engine._store.get_session_messages("S")[:2]]
    view = _cut(engine, view, 2)
    assert _before_compaction(engine)
    engine._dag.add_node(SummaryNode(session_id="S", summary="Question", source_ids=[first]))
    view = _cut(engine, view, 2)
    assert _before_compaction(engine) is None
    engine._dag.add_node(SummaryNode(session_id="S", summary="Answer", source_ids=[second]))
    _cut(engine, view, 4)
    assert "4 older messages" in (_before_compaction(engine) or "")


def test_ten_consecutive_cuts_warn_once(engine):
    view = _stored_turns(engine, 14, 200)
    for i in range(10):
        view = _cut(engine, view, 2)
        assert bool(_before_compaction(engine)) == (i == 0)


@pytest.mark.parametrize("passes", [2, 3, 7])
def test_both_commands_match_the_doctor_tool(engine, passes):
    reason = "selected leaf chunk lacks raw store lineage"
    engine._zero_leaf_streaks = {engine._hold_conversation_key(): {"passes": passes, "last_reason": reason}}
    engine._start_no_progress_hold("no_progress")
    report = json.loads(lcm_doctor({}, engine=engine))
    check = next(item for item in report["checks"] if item["check"] == "compaction_progress")
    assert check["status"] == ("warn" if passes >= 3 else "pass")
    hold = json.loads(lcm_status({}, engine=engine))["no_progress_hold"]
    answers = {}
    for path in ("doctor", "status"):
        full = handle_lcm_command(path, engine)
        chat = command_public.answer(path, "telegram", lambda: full)
        answers[path] = full, chat
    assert [("compaction_progress: warn" in text) for pair in answers.values() for text in pair] == [
        check["status"] == "warn"] * 4
    for full, chat in answers.values():
        for text in (full, chat):
            assert f"no_progress_hold: {hold['reason']}" in text
            if passes >= 3:
                assert f"{passes} passes" in text and "/new" in text
        if passes >= 3:
            assert reason in full and reason not in chat


@pytest.mark.parametrize("reason, early", [("hidden_only", True), ("no_progress", False)])
def test_a_hold_that_ends_with_the_turn_says_so(reason, early):
    from hermes_lcm.diagnostics import compaction_progress_lines

    line, = compaction_progress_lines(None, {"reason": reason, "until": 0})
    assert ("until the turn ends, at the latest 00:00:00 UTC" in line) == early and line.endswith("00:00:00 UTC")
