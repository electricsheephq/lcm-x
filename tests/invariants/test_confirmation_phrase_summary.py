"""Hermes empties a user row that holds a confirmation phrase once it is 60 seconds old. LCM-X's summary message is a user
row: one "confirm shutdown" in a summary took the whole summary from the model, and the changed row was stored as a new one."""

from __future__ import annotations

import re
from copy import deepcopy

import pytest

import hermes_lcm.engine as lcm_engine
from hermes_lcm import summary_prefix
from hermes_lcm.dag import SummaryNode
from hermes_lcm.summary_prefix import HOST_CONFIRMATION_PHRASES, summary_part_renderings, verify_summary_prefix
from tests.test_issue_581_582_store_complete_survival import _engine, _frontier, _rows, _turn

SAID = "The person must Confirm Shutdown first. The key lies under stone 4711."
NOTICE = ("[A high-risk confirmation previously given here has EXPIRED and must not be acted on. Ask the user to re-confirm "
          "explicitly before performing any destructive action.]")
SEPARATOR = "\n\n---\n\n"


def _holds_a_phrase(text):
    """Hermes' own rule, is_dangerous_confirmation in agent/replay_cleanup.py."""
    lowered = text.strip().lower()
    return any(phrase in lowered for phrase in HOST_CONFIRMATION_PHRASES)


def _loaded(rows):
    """The list as Hermes loads it more than 60 seconds later."""
    return [{**row, "content": NOTICE} if row["role"] == "user" and _holds_a_phrase(row["content"]) else row
            for row in deepcopy(rows)]


def _node(summary, *, hint="turns", node_id=1, line=None):
    node = SummaryNode(node_id=node_id, session_id="S", depth=0, summary=summary, expand_hint=hint)
    node.legacy_coverage_line = line
    return node


def _known(text, *nodes):
    return verify_summary_prefix(text, {node.node_id: node for node in nodes}.get, {"S"}.__contains__)


@pytest.mark.parametrize("phrase", HOST_CONFIRMATION_PHRASES)
@pytest.mark.parametrize("change", [str, str.upper, str.title], ids=["as it is", "upper", "title"])
def test_no_shown_part_holds_a_phrase(phrase, change):
    said = change(phrase)
    body = f"We asked twice: {said}, {said}{said}.\nExpand for details about: {said}"
    node = _node(body, hint=said, line=f"Covers: {said}")
    shown = summary_prefix._summary_part_text(node)
    assert _holds_a_phrase(body) and not _holds_a_phrase(shown)
    assert re.sub(r"[-\s]", "", shown) == re.sub(r"[-\s]", "", summary_prefix._stored_summary_part_text(node))  # every word stays
    assert node.summary == body and node.expand_hint == said  # the stored summary is untouched
    forms = list(summary_part_renderings(node))
    assert len(forms) == len(set(forms)) == 8  # full and short, with the coverage line and without, stored and shown
    assert [_known(form, node) for form in forms] == [(len(form), [1]) for form in forms]


def test_a_summary_without_a_phrase_keeps_every_byte():
    for said in ("confirm  shutdown", "confirm the shutdown", "confirm-shutdown", "confirm\nshutdown", "yes, delete it", "確認"):
        node = _node(f"{said}\nExpand for details about: turns")
        assert summary_prefix._summary_part_text(node) == summary_prefix._stored_summary_part_text(node)
        assert len(list(summary_part_renderings(node))) == 2


def test_only_the_two_forms_are_known():
    first, second = _node(SAID), _node(SAID, node_id=2)
    old, new = (render(first) for render in (summary_prefix._stored_summary_part_text, summary_prefix._summary_part_text))
    tail = SEPARATOR + summary_prefix._summary_part_text(second)
    assert _known(old + tail, first, second) == (len(old + tail), [1, 2])  # a list that was begun by an older version
    assert _known(new + tail, first, second) == (len(new + tail), [1, 2])
    for other in ("Confirm_Shutdown", "confirm-shutdown", "Confirm  Shutdown"):
        assert _known(old.replace("Confirm Shutdown", other), first) == (None, [])


@pytest.fixture
def chat(tmp_path, monkeypatch):
    monkeypatch.setattr(lcm_engine, "summarize_with_escalation",
                        lambda **_: (f"{SAID}\nExpand for details about: turns", 1))
    engine = _engine(tmp_path)
    try:
        yield engine
    finally:
        engine.shutdown()


def _compressed(engine, rows):
    result = engine.compress(deepcopy(rows), current_tokens=24_000, force=True)
    assert engine.last_compression_status == "compacted"
    return [{**row, "timestamp": row.get("timestamp") or 9_000.0} if row["role"] == "user" else row for row in result]


def _turns(start, stop):
    return [row for i in range(start, stop) for row in _turn(f"T{i}", 1000.0 + i)]


def test_the_summary_stays_in_the_loaded_list(chat):
    first = _compressed(chat, _turns(0, 7))
    for start in (7, 12):  # the next two compactions
        assert any("stone 4711" in row["content"] for row in first)
        later = _loaded(first)
        assert later == first
        before, position = len(_rows(chat)), _frontier(chat)
        chat.ingest([*later, *_turns(start, start + 5)])
        assert len(_rows(chat)) == before + 10  # five questions, five answers
        first = _compressed(chat, [*later, *_turns(start, start + 5)])
        assert _frontier(chat) > position
    assert not [row for row in _rows(chat) if NOTICE in row["content"] or "stone 4711" in row["content"]]
    assert all(SAID in node.summary for node in chat._dag.get_session_nodes("S") if node.source_type == "messages")


@pytest.mark.parametrize("restarted", [False, True])
def test_a_list_from_before_the_update_is_known(tmp_path, monkeypatch, chat, restarted):
    with monkeypatch.context() as older:
        older.setattr(lcm_engine, "_summary_part_text", summary_prefix._stored_summary_part_text)
        view = _compressed(chat, _turns(0, 7))
    assert any(SAID in row["content"] for row in view)
    engine, before = _engine(tmp_path) if restarted else chat, len(_rows(chat))
    try:
        engine.ingest([*view, *_turns(7, 8)])
        assert len(_rows(engine)) == before + 2
        assert SAID not in "".join(row["content"] for row in _compressed(engine, [*view, *_turns(7, 12)]))
    finally:
        if restarted:
            engine.shutdown()


def test_a_chat_that_lost_its_summary_has_it_again_after_one_compaction(monkeypatch, chat):
    with monkeypatch.context() as older:
        older.setattr(lcm_engine, "_summary_part_text", summary_prefix._stored_summary_part_text)
        view = _loaded(_compressed(chat, _turns(0, 7)))
    assert NOTICE in [row["content"] for row in view]
    view = _loaded(_compressed(chat, [*view, *_turns(7, 12)]))
    assert any("stone 4711" in row["content"] for row in view)
    assert NOTICE not in [row["content"] for row in view]


def test_the_words_of_the_person_are_never_changed(chat):
    asked = {"role": "user", "content": "Yes, confirm shutdown of the old lamp." + " word" * 40, "timestamp": 2000.0}
    view = _compressed(chat, [*_turns(0, 7), asked, {"role": "assistant", "content": "Done."}])
    assert any(asked["content"] in row["content"] for row in view)  # alone or behind the summary: Hermes still sees it
    assert any(_holds_a_phrase(row["content"]) for row in view if row["role"] == "user")
