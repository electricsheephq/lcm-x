"""Hermes empties a user row that holds a confirmation phrase once it is 60 seconds old. It cuts memory tags and the text
between them out of every row it loads, and a compaction cuts a row from the first line of Hermes' task list on. LCM-X's
summary message is a user row: one "confirm shutdown" in a summary took the whole summary from the model, two tags took all
between them, and the changed row was stored as a new one."""

from __future__ import annotations

import random
import re
import time
from copy import deepcopy

import pytest

import hermes_lcm.engine as lcm_engine
from hermes_lcm import summary_prefix
from hermes_lcm.dag import SummaryNode
from hermes_lcm.summary_prefix import HOST_CONFIRMATION_PHRASES, summary_part_renderings, verify_summary_prefix
from hermes_lcm.tokens import count_message_tokens
from tests.test_issue_581_582_store_complete_survival import _engine, _frontier, _rows, _turn

SAID = "The person must Confirm Shutdown first. The key lies under stone 4711."
MARK = " (expired: ask again)"
NOTICE = ("[A high-risk confirmation previously given here has EXPIRED and must not be acted on. Ask the user to re-confirm "
          "explicitly before performing any destructive action.]")
SEPARATOR = "\n\n---\n\n"
# sanitize_context in Hermes' session_rules/turns.py
CUTS = [re.compile(pattern, re.IGNORECASE | re.MULTILINE) for pattern in (
    r"<\s*memory-context\s*>[\s\S]*?</\s*memory-context\s*>",
    r"\[System note:\s*The following is recalled memory context,\s*NOT new user input\.\s*Treat as (?:informational background data|"
    r"authoritative reference data[^\]]*)\.\]\s*",
    r"</?\s*memory-context\s*>",
    r"^\[Your active task list was preserved across context compression\]\r?$[\s\S]*")]  # _strip_snapshot_text
NOTE = "[System note: The following is recalled memory context, NOT new user input. Treat as informational background data.]"
TASKS = "[Your active task list was preserved across context compression]"
QUOTES = {
    "two tags": "The log held <memory-context> and the key lies under stone 4711 and </memory-context> at its end.",
    "one tag": "The key lies under stone 4711. The page showed a lone < Memory-Context > tag.",
    "note": f"The key lies under stone 4711. They quoted {NOTE} and went on.",
    "task list": f"They quoted this line:\n{TASKS}\nThe key lies under stone 4711.",
    "phrase": SAID,
}


def _holds_a_phrase(text):
    """Hermes' own rule, is_dangerous_confirmation in agent/replay_cleanup.py."""
    lowered = text.strip().lower()
    return any(phrase in lowered for phrase in HOST_CONFIRMATION_PHRASES)


def _loaded(rows):
    """The list as Hermes loads it more than 60 seconds later."""
    def text(row):
        cut = row["content"]
        for pattern in CUTS:
            cut = pattern.sub("", cut)
        return NOTICE if row["role"] == "user" and _holds_a_phrase(cut) else cut

    return [{**row, "content": text(row)} for row in deepcopy(rows)]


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
    assert shown.count(MARK) == body.count(said) + 2  # the coverage line and the hint hold it too
    assert re.sub(r"[-\s]", "", shown.replace(MARK, "")) == re.sub(r"[-\s]", "", summary_prefix._stored_summary_part_text(node))
    assert node.summary == body and node.expand_hint == said  # the stored summary is untouched
    forms = list(summary_part_renderings(node))
    assert len(forms) == len(set(forms)) == 8  # full and short, with the coverage line and without, stored and shown
    assert [_known(form, node) for form in forms] == [(len(form), [1]) for form in forms]


@pytest.mark.parametrize("quote", ["<memory-context>", "</memory-context>", "< / Memory-Context >", "</ memory-context\t>", NOTE,
                                   NOTE.upper(), f"\n{TASKS}\n"])
def test_no_shown_part_holds_what_a_load_cuts(quote):
    hint = quote.strip()
    node = _node(f"{quote} The body. {quote}\nExpand for details about: {hint}", hint=hint)
    shown = summary_prefix._summary_part_text(node)
    assert _loaded([{"role": "user", "content": shown}])[0]["content"] == shown
    assert MARK not in shown  # only a confirmation expires
    assert TASKS not in shown  # Hermes up to 1.0.7 cuts at this text in the middle of a line too
    assert [_known(form, node)[1] for form in summary_part_renderings(node)] == [[1]] * 4


@pytest.mark.parametrize("seed", range(200))
def test_hermes_leaves_a_made_up_summary_message_as_it_is(seed):
    rng = random.Random(seed)
    pieces = [*HOST_CONFIRMATION_PHRASES, "confirm", " ", "\n", "-", "<", "/", ">", "memory-context", "memory context", NOTE, TASKS,
              "<memory-context>", "</memory-context>", "[", "]", "word", "確認", "重啟"]
    nodes = []
    for node_id in (1, 2):
        body, hint = ("".join(change(piece) for piece in rng.choices(pieces, k=30) for change in [rng.choice([str, str.upper])])
                      for _ in range(2))
        nodes.append(_node(body, hint=hint, node_id=node_id))
    shown = SEPARATOR.join(map(summary_prefix._summary_part_text, nodes))
    assert _loaded([{"role": "user", "content": shown}])[0]["content"].strip() == shown
    assert _known(shown, *nodes)[1] == [1, 2]
    assert summary_prefix._without_host_triggers(shown) == shown


def test_the_tag_is_found_in_the_same_places_as_with_two_runs_of_blanks():
    before = re.compile("|".join([*map(re.escape, summary_prefix._HOST_FIXED_TEXTS), r"<\s*/?\s*memory-context\s*>"]), re.IGNORECASE)
    rng, found = random.Random(3962), 0
    for _ in range(20_000):
        text = "".join(rng.choices([" ", "\n", "\t", "/", "<", ">", "memory-context", "Memory-Context"], k=12))
        spans = [match.span() for match in before.finditer(text)]
        assert [match.span() for match in summary_prefix._HOST_TRIGGER_RE.finditer(text)] == spans
        found += len(spans)
    assert found > 1000


def test_a_long_run_of_blanks_behind_a_bracket_costs_no_time():
    text = "memory-context <" + " " * 100_000
    started = time.monotonic()
    assert summary_prefix._without_host_triggers(text) == text
    assert time.monotonic() - started < 2


def test_an_old_confirmation_is_marked_as_expired():
    """Hermes takes an old confirmation from the model and says that it expired. The summary keeps the words and says it too."""
    node = _node("They said: Yes, delete everything. Later 確認強制重開機。\nExpand for details about: turns")
    shown = summary_prefix._summary_part_text(node)
    assert "Yes, delete-everything (expired: ask again). Later 確認 強制重開機 (expired: ask again)。" in shown
    assert shown.count(MARK) == 2
    assert summary_prefix._without_host_triggers(shown) == shown  # shown once more: no second mark
    # A later summary that quotes the shown words is not marked twice, and both messages are found again.
    again = _node(shown.partition("\n")[2], node_id=2)
    assert summary_prefix._summary_part_text(again) == summary_prefix._stored_summary_part_text(again)
    both = SEPARATOR.join(map(summary_prefix._summary_part_text, (node, again)))
    assert _known(both, node, again) == (len(both), [1, 2])


def test_a_summary_without_a_trigger_keeps_every_byte():
    for said in ("memory-context", "the memory-context tag", "<memory context>", "recalled memory context", "confirm  shutdown",
                  "confirm the shutdown", "confirm-shutdown", "confirm\nshutdown", "yes, delete it", "確認"):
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


@pytest.fixture(params=QUOTES)
def said(request):
    return QUOTES[request.param]


@pytest.fixture
def chat(tmp_path, monkeypatch, said):
    monkeypatch.setattr(lcm_engine, "summarize_with_escalation",
                        lambda **_: (f"{said}\nExpand for details about: turns", 1))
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


def test_the_summary_stays_in_the_loaded_list(chat, said):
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
        nodes = chat._summary_frontier_nodes()
        head = next(row["content"] for row in first if "stone 4711" in row["content"])
        end, known = chat._verified_lcm_summary_prefix(head)
        assert sorted(known) == sorted(node.node_id for node in nodes)
        assert chat._rendered_summary_frontier_tokens(nodes) == count_message_tokens({"role": "user", "content": head[:end]})
    assert not [row for row in _rows(chat) if NOTICE in row["content"] or "stone 4711" in row["content"]]
    assert all(said in node.summary for node in chat._dag.get_session_nodes("S") if node.source_type == "messages")


@pytest.mark.parametrize("restarted", [False, True])
def test_a_list_from_before_the_update_is_known(tmp_path, monkeypatch, chat, said, restarted):
    with monkeypatch.context() as older:
        older.setattr(lcm_engine, "_summary_part_text", summary_prefix._stored_summary_part_text)
        view = _compressed(chat, _turns(0, 7))
    assert any(said in row["content"] for row in view)
    engine, before = _engine(tmp_path) if restarted else chat, len(_rows(chat))
    try:
        engine.ingest([*view, *_turns(7, 8)])
        assert len(_rows(engine)) == before + 2
        assert said not in "".join(row["content"] for row in _compressed(engine, [*view, *_turns(7, 12)]))
    finally:
        if restarted:
            engine.shutdown()


def test_a_chat_that_lost_its_summary_has_it_again_after_one_compaction(monkeypatch, chat, said):
    with monkeypatch.context() as older:
        older.setattr(lcm_engine, "_summary_part_text", summary_prefix._stored_summary_part_text)
        view = _loaded(_compressed(chat, _turns(0, 7)))
    assert said not in "".join(row["content"] for row in view)
    view = _loaded(_compressed(chat, [*view, *_turns(7, 12)]))
    assert any("stone 4711" in row["content"] for row in view)
    assert NOTICE not in [row["content"] for row in view]


@pytest.mark.parametrize("said", [SAID], indirect=False)
def test_the_words_of_the_person_are_never_changed(chat, said):
    asked = {"role": "user", "content": "Yes, confirm shutdown of the old lamp." + " word" * 40, "timestamp": 2000.0}
    view = _compressed(chat, [*_turns(0, 7), asked, {"role": "assistant", "content": "Done."}])
    assert any(asked["content"] in row["content"] for row in view)  # alone or behind the summary: Hermes still sees it
    assert any(_holds_a_phrase(row["content"]) for row in view if row["role"] == "user")


@pytest.mark.parametrize("said", [SAID], indirect=False)
def test_a_summary_joined_to_such_words_is_back_after_the_next_compaction(chat, said):
    """The limit: Hermes empties the person's old confirmation, and the summary in the same row with it."""
    asked = {"role": "user", "content": "Yes, confirm shutdown of the old lamp.", "timestamp": 2000.0}
    work = [{"role": "assistant", "content": f"Step {i}." + " word" * 40} for i in range(9)]
    view = _compressed(chat, [*_turns(0, 6), asked, *work])
    assert any("stone 4711" in row["content"] and asked["content"] in row["content"] for row in view), view
    view = _loaded(view)
    assert "stone 4711" not in "".join(row["content"] for row in view)
    view = _loaded(_compressed(chat, [*view, *_turns(7, 12)]))
    assert "stone 4711" in "".join(row["content"] for row in view)


@pytest.mark.parametrize("said", [SAID], indirect=False)
def test_a_summary_joined_to_a_question_with_two_tags_stays(chat, said):
    """Hermes cuts the tags and the words between them out of the question. That is not changed; the summary stays."""
    asked = {"role": "user", "content": "What do <memory-context> and </memory-context> mean?", "timestamp": 2000.0}
    work = [{"role": "assistant", "content": f"Step {i}." + " word" * 40} for i in range(9)]
    view = _compressed(chat, [*_turns(0, 6), asked, *work])
    joined = [row for row in view if "stone 4711" in row["content"] and asked["content"] in row["content"]]
    assert len(joined) == 1
    assert _loaded(joined)[0]["content"] == joined[0]["content"].replace("<memory-context> and </memory-context>", "")


def test_every_way_to_show_a_summary_breaks_the_phrase(monkeypatch, chat, said):
    """With the older coverage line, without it, and for a summary that is shown again."""
    _compressed(chat, _turns(0, 7))
    node, line = chat._dag.get_session_nodes("S")[0], "Covers: a day"
    monkeypatch.setattr(chat, "_legacy_summary_coverage", lambda node, **_: line)
    monkeypatch.setattr(chat, "_load_legacy_coverage_line", lambda node: setattr(node, "legacy_coverage_line", line))
    chat._config.summary_coverage_line_legacy = True
    lined = chat._render_summary_part(node)
    again = chat._render_existing_summary_part(node.node_id)
    chat._config.summary_coverage_line_legacy = False
    node.legacy_coverage_line = line
    plain = chat._render_summary_part(node)
    assert f"\n{line}\n" in lined and lined == again and line not in plain
    for shown in (lined, plain):
        assert "stone 4711" in shown and _loaded([{"role": "user", "content": shown}])[0]["content"] == shown
