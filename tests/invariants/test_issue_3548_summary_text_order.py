"""#3548. The text behind our own summary does not take a stored message that lies behind the messages that follow it."""

import re
from copy import deepcopy

import pytest

from tests.date_settings import PLAIN_SUMMARIES

import hermes_lcm.engine as engine_module
import hermes_lcm.store_complete as store_complete
from hermes_lcm.command import handle_lcm_command
from hermes_lcm.engine import _summary_part_text
from tests.invariants.test_issue_2815_uid_restart import _open
from tests.invariants.test_issue_2819_escape_memo_eviction import _pass, lines  # noqa: F401
from tests.test_host_uid_shadow import _state_db
from tests.test_issue_581_582_store_complete_survival import (
    _covered,
    _rows,
    _stage,
    summaries,  # noqa: F401
)

pytestmark = pytest.mark.issue(3548)
TEXT = "[Recent Summary (d0, node 99)]\n" + "an older summary that was not recognised " * 12


def _turns(first, count, words=60):
    return [{"role": role, "content": f"{role} {i} " + f"{role[0]}{i} " * words, "timestamp": 1000.0 + 2 * i + j,
             "message_uid": f"{role[0]}{i}"}
            for i in range(first, first + count) for j, role in enumerate(("user", "assistant"))]


def _late_row(engine, text):
    """The text as a user message at the end of the store, without a host id: what a chat holds whose head was stored again."""
    conn = engine._store.connection
    columns = [r[1] for r in conn.execute("PRAGMA table_info(messages)") if r[1] != "store_id"]
    last = conn.execute(f"SELECT {','.join(columns)} FROM messages ORDER BY store_id DESC LIMIT 1").fetchone()
    row = dict(zip(columns, last), role="user", content=text, tool_calls=None, tool_call_id=None)
    row.update({key: 9000.0 for key in ("timestamp", "observed_at", "host_timestamp") if key in row})
    store_id = conn.execute(f"INSERT INTO messages ({','.join(columns)}) VALUES ({','.join('?' * len(columns))})",
                            [row[key] for key in columns]).lastrowid
    conn.commit()
    return store_id


def _chat(tmp_path, *, turns=20, words=60, chunk=600, between=(), late=True, **settings):
    """Two covered turns, then our summary with TEXT behind it in one message, then the turns that still wait."""
    _state_db(tmp_path, [("S", None, None)])
    engine = _open(tmp_path, fresh_tail_count=4, leaf_chunk_tokens=chunk, survival_fit=False,
                   dynamic_leaf_chunk_enabled=False, dynamic_leaf_chunk_max=chunk,
                   temporal_rollups_enabled=False, **settings)
    waiting = _turns(2, turns, words)
    engine.ingest(deepcopy([*_turns(0, 2), *between, *waiting]))
    covered = [row["store_id"] for row in _rows(engine)][:4]
    _stage(engine, 0, covered)
    engine._last_compacted_store_id = covered[-1]
    store_id = _late_row(engine, TEXT) if late else None
    head = {"role": "user", "content": _summary_part_text(engine._summary_frontier_nodes()[0]) + "\n\n" + TEXT,
            "message_uid": "head"}
    return engine, head, waiting, store_id


@pytest.mark.parametrize("mode", ["shadow", "on", "off"])
@pytest.mark.parametrize("form", ["out-of-reach", "hidden-between", "more-than-one-summary"])
def test_chat_goes_on_compacting(tmp_path, monkeypatch, summaries, lines, form, mode):  # noqa: F811
    """The row of the text lies further on than a pass reads (with and without rows that the list does not show), or
    behind more text than one summary holds. Without the second choice no message ever leaves the list."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    monkeypatch.setattr(store_complete, "_SCAN_LIMIT", {"out-of-reach": 2, "hidden-between": 8}.get(form, 2000))
    size = dict(turns=60, words=1500, chunk=6000) if form == "more-than-one-summary" else {}
    engine, head, waiting, late = _chat(tmp_path, **size)
    try:
        hidden = range(3, 7) if form == "hidden-between" else ()
        view = [head, *(deepcopy(m) for i, m in enumerate(waiting) if i not in hidden)]
        for _ in range(3):
            before = _covered(engine)
            result, _seen = _pass(engine, view, lines)
            after = _covered(engine)
            assert len(after) > len(before) and len(after) == len(set(after))
            assert sorted(after) == list(range(1, len(after) + 1))  # in order, nothing left out
            assert late not in after  # it waits for the pass that gets there
            view = result
        assert len(view) < len(waiting) + 1 - len(hidden)
        assert [m["content"] for m in view[-4:]] == [m["content"] for m in waiting[-4:]]
    finally:
        engine.shutdown()


@pytest.mark.parametrize("mode", ["shadow", "on", "off"])
@pytest.mark.parametrize("copies", [5, 10])
def test_the_number_of_late_copies_does_not_matter(tmp_path, monkeypatch, summaries, lines, copies, mode):  # noqa: F811
    """A text that was stored again at every restart."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    monkeypatch.setattr(store_complete, "_SCAN_LIMIT", 2)
    engine, head, waiting, late = _chat(tmp_path)
    try:
        for _ in range(copies - 1):
            _late_row(engine, TEXT)
        view = [head, *deepcopy(waiting)]
        for _ in range(3):
            before = _covered(engine)
            view, _seen = _pass(engine, view, lines)
            after = _covered(engine)
            assert len(after) > len(before) and sorted(after) == list(range(1, len(after) + 1)) and late not in after
    finally:
        engine.shutdown()


@pytest.mark.parametrize("mode", ["shadow", "on", "off"])
def test_a_first_choice_that_works_is_kept(tmp_path, monkeypatch, summaries, mode):  # noqa: F811
    """Here one summary reaches the late row. The pass covers it with everything before it, as without this change."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    engine, head, waiting, late = _chat(tmp_path, turns=8)
    try:
        result = engine.compress([head, *deepcopy(waiting)], current_tokens=10_000)
        assert late in _covered(engine) and len(summaries) == 1
        assert [m["content"] for m in result[-3:]] == [m["content"] for m in waiting[-3:]]
    finally:
        engine.shutdown()


@pytest.mark.parametrize("mode", ["shadow", "on", "off"])
def test_order_rule_takes_the_late_row_away_and_gives_the_others_theirs(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    engine, head, waiting, late = _chat(tmp_path)
    try:
        view = [head, *deepcopy(waiting)]
        stored = {row["content"]: row["store_id"] for row in _rows(engine)}
        assert engine._get_store_id_map_for_messages(view)[id(view[0])] == late
        mapped = engine._get_store_id_map_for_messages(view, head_in_order=True)
        assert id(view[0]) not in mapped
        assert [mapped.get(id(m)) for m in view[1:]] == [stored[m["content"]] for m in waiting]
    finally:
        engine.shutdown()


@pytest.mark.parametrize("mode", ["shadow", "on", "off"])
def test_a_repeated_short_message_behind_the_text(tmp_path, monkeypatch, summaries, lines, mode):  # noqa: F811
    """The text takes its late row, so the first "ok" takes the row of the second one. No row is then out of order, and only
    the rule for the text finds the way out. It is asked before the late messages are looked for (#1162)."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    monkeypatch.setattr(store_complete, "_SCAN_LIMIT", 2)
    first, reply, second = ({"role": role, "content": text, "timestamp": 1003.0 + n / 10, "message_uid": f"m{n}"}
                            for n, (role, text) in enumerate((("user", "ok"), ("assistant", "a reply " * 30), ("user", "ok"))))
    text = {"role": "user", "content": TEXT, "timestamp": 1003.15, "message_uid": "t"}
    engine, head, waiting, _late = _chat(tmp_path, turns=6, between=[first, reply, text, second], late=False)
    try:
        before = _covered(engine)
        _view, seen = _pass(engine, [head, *deepcopy([first, reply, second, *waiting])], lines)
        assert len(_covered(engine)) > len(before), seen["reason"]
    finally:
        engine.shutdown()


@pytest.mark.parametrize("mode", ["shadow", "on", "off"])
def test_a_short_message_with_its_own_row_before_the_text(tmp_path, monkeypatch, summaries, lines, mode):  # noqa: F811
    """The "go on" has its own row, but it counts as late, and without it the summary could not be stored. The rule for the
    text leaves the "go on" its row, so it is asked first (#1162)."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    monkeypatch.setattr(store_complete, "_SCAN_LIMIT", 2)

    def row(role, text):
        return {"role": role, "content": text}

    question, answer = row("user", "a short question " * 2), row("assistant", "an answer " * 100)
    engine, head, _waiting, _late = _chat(
        tmp_path, turns=0, between=[row("user", "go on"), question, answer, row("user", "go on"), row("user", TEXT)], late=False)
    try:
        before = _covered(engine)
        view = [head, deepcopy(question), row("user", "ok"), row("user", "go on"), deepcopy(answer),
                row("user", "a long question " * 70), *(row("user", "ok") for _ in range(4))]
        engine._ingest_cursor = len(view)
        _view, seen = _pass(engine, view, lines)
        assert len(_covered(engine)) > len(before), seen["reason"]
    finally:
        engine.shutdown()


@pytest.mark.parametrize("mode", ["shadow", "off"])
@pytest.mark.parametrize("other", ["behind-the-chat", "shown-too-early"])
def test_a_late_text_with_another_late_message(tmp_path, monkeypatch, summaries, lines, other, mode):  # noqa: F811
    """The rule for the text is asked first and does not help: a second message waits as well. Then both take no row (#1162)."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    monkeypatch.setattr(store_complete, "_SCAN_LIMIT", 2)
    first, second, third = ({"role": role, "content": f"{name} " * words} for role, name, words in (
        ("user", "one", 40), ("user", "two", 200), ("assistant", "three", 40)))
    text, new = {"role": "user", "content": TEXT}, [{"role": "user", "content": f"new {n} " * 200} for n in range(6)]
    engine, head, waiting, _late = _chat(tmp_path, **(
        {} if other == "behind-the-chat" else dict(turns=0, between=[first, second, third, text], late=False)))
    try:
        if other == "behind-the-chat":
            _late_row(engine, "a late question")
            view = [head, {"role": "user", "content": "a late question"}, *deepcopy(waiting)]
        else:
            view = [head, *deepcopy([third, first, second]), *new]
        engine._ingest_cursor = len(view)
        before = _covered(engine)
        _view, seen = _pass(engine, view, lines)
        assert len(_covered(engine)) > len(before), seen["reason"]
    finally:
        engine.shutdown()


def test_an_equal_message_does_not_take_the_row_of_a_late_one(tmp_path, monkeypatch):
    """Two messages say "ok" and one uncovered row holds it, behind the chat. When the later one is late, the earlier one
    must not take that row, or the messages between them find none (#1162)."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "shadow")
    engine, head, waiting, _late = _chat(tmp_path)
    try:
        _late_row(engine, "ok")
        first, second = {"role": "user", "content": "ok"}, {"role": "user", "content": "ok"}
        shown = deepcopy(waiting)
        view = [head, first, *shown[:20], second, *shown[20:]]
        mapped = engine._get_store_id_map_for_messages(view, head_in_order=True, late_messages={id(head), id(second)})
        assert id(first) not in mapped and [mapped.get(id(m)) for m in shown] == list(range(5, 45))
    finally:
        engine.shutdown()


def test_a_late_message_takes_no_row_when_it_names_a_file(tmp_path, monkeypatch):
    """A message that stands for a large text in a file is matched on another path (#1162)."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "shadow")
    engine, head, waiting, late = _chat(tmp_path)
    try:
        named = {"role": "user", "content": "[Externalized tool output: call_id=c; chars=9; ref=late.json]"}
        row = _late_row(engine, named["content"])
        view = [head, named, *deepcopy(waiting)]
        assert engine._get_store_id_map_for_messages(view, exclude_store_ids={late})[id(named)] == row
        mapped = engine._get_store_id_map_for_messages(view, head_in_order=True, late_messages={id(head), id(named)})
        assert not {id(head), id(named)} & mapped.keys() and len(mapped) == len(waiting)
    finally:
        engine.shutdown()


@pytest.mark.parametrize("mode", ["shadow", "on", "off"])
def test_order_rule_leaves_the_row_that_stands_before_the_later_messages(tmp_path, monkeypatch, mode):
    """Its row is not the next one (the list does not show the message before it), but it is in order."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    unseen = {"role": "assistant", "content": "a reply that the list does not show", "timestamp": 1003.5, "message_uid": "x"}
    own = {"role": "user", "content": TEXT, "timestamp": 1003.6, "message_uid": "own"}
    engine, head, waiting, late = _chat(tmp_path, between=(unseen, own))
    try:
        view = [head, *deepcopy(waiting)]
        stored = {row["content"]: row["store_id"] for row in reversed(_rows(engine))}  # the first of two equal rows
        mapped = engine._get_store_id_map_for_messages(view, head_in_order=True)
        assert mapped[id(view[0])] == stored[TEXT] == 6 < late
        assert [mapped.get(id(m)) for m in view[1:]] == [stored[m["content"]] for m in waiting]
    finally:
        engine.shutdown()


@pytest.mark.parametrize("mode", ["shadow", "on", "off"])
def test_order_rule_leaves_the_only_row_when_no_later_message_is_stored_before_it(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    engine, head, _waiting, late = _chat(tmp_path)
    try:
        view = [head, {"role": "assistant", "content": "a reply that is not stored yet", "timestamp": 9001.0, "message_uid": "n"}]
        mapped = engine._get_store_id_map_for_messages(view, head_in_order=True)
        assert mapped.get(id(view[0])) == late and id(view[1]) not in mapped
    finally:
        engine.shutdown()


@pytest.mark.usefixtures("no_look_past_late_messages")
def test_second_choice_never_pays_for_a_summary_that_cannot_be_stored(tmp_path, monkeypatch, summaries, lines):  # noqa: F811
    """The first pass covers rows that the list still shows. The second choice would summarise only these again."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "shadow")
    monkeypatch.setattr(store_complete, "_SCAN_LIMIT", 12)
    engine, head, waiting, _late = _chat(tmp_path, turns=24)
    try:
        view = [head, *(deepcopy(m) for i, m in enumerate(waiting) if i not in range(3, 7))]
        view, _seen = _pass(engine, view, lines)
        paid, covered = len(summaries), _covered(engine)
        for _ in range(3):
            view, seen = _pass(engine, view, lines)
            assert seen["reason"] == "selected leaf chunk lacks raw store lineage"
        assert len(summaries) == paid and _covered(engine) == covered
    finally:
        engine.shutdown()


def _goes_on(engine, view, lines, summaries, passes=3):  # noqa: F811
    """Some pass covers more than the four rows of the start, without a gap, and the text behind the summary was read."""
    for _ in range(passes):
        view, seen = _pass(engine, view, lines)
        if seen["frontier"] > 4:
            break
    assert sorted(_covered(engine)) == list(range(1, seen["frontier"] + 1)) and seen["frontier"] > 4, seen["reason"]
    assert any("an older summary that was not recognised" in prompt for prompt in summaries)


@pytest.mark.parametrize("mode", ["shadow", "on", "off"])
def test_text_that_a_restart_stored_again_under_its_id(tmp_path, monkeypatch, summaries, lines, mode):  # noqa: F811
    """With ids on, the restart stores the text once more and ties the first message to that row by its id."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    monkeypatch.setattr(store_complete, "_SCAN_LIMIT", 2)
    engine, head, waiting, _late = _chat(tmp_path, words=400)
    engine.shutdown()
    engine = _open(tmp_path, fresh_tail_count=4, leaf_chunk_tokens=600, survival_fit=False,
                   dynamic_leaf_chunk_enabled=False, dynamic_leaf_chunk_max=600, temporal_rollups_enabled=False)
    try:
        _goes_on(engine, [head, *deepcopy(waiting)], lines, summaries)
    finally:
        engine.shutdown()


@pytest.mark.parametrize("mode", ["shadow", "on", "off"])
def test_older_messages_without_ids_before_newer_ones_with_ids(tmp_path, monkeypatch, summaries, lines, mode):  # noqa: F811
    """The text lies behind the messages without ids and before those with ids."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    monkeypatch.setattr(store_complete, "_SCAN_LIMIT", 2)
    old = [{k: v for k, v in m.items() if k != "message_uid"} | {"timestamp": 1003.1 + n * .005}
           for n, m in enumerate(_turns(100, 20))]
    text = {"role": "user", "content": TEXT, "timestamp": 1003.9}
    engine, head, waiting, _late = _chat(tmp_path, turns=5, between=[*old, text], late=False)
    try:
        _goes_on(engine, [head, *deepcopy(old), *deepcopy(waiting)], lines, summaries)
    finally:
        engine.shutdown()


def test_shorter_second_try_is_asked_first_too(tmp_path, monkeypatch, lines):  # noqa: F811
    """The call for two messages times out. The next try would hold only the first message, whose text has no row of its
    own before the others, so its summary could not be stored."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "shadow")
    monkeypatch.setattr(store_complete, "_SCAN_LIMIT", 2)
    engine, head, waiting, _late = _chat(tmp_path, words=160, **PLAIN_SUMMARIES)
    asked = []

    def respond(**kwargs):
        asked.append(kwargs["text"].count("[USER]:") + kwargs["text"].count("[ASSISTANT]:"))
        if asked[-1] > 1:
            raise TimeoutError("request timed out")
        return "The first message alone.", 1

    monkeypatch.setattr(engine_module, "summarize_with_escalation", respond)
    try:
        _view, seen = _pass(engine, [head, *deepcopy(waiting)], lines)
        assert asked and 1 not in asked and seen["frontier"] == 4
    finally:
        engine.shutdown()


@pytest.mark.parametrize("mode", ["shadow", "on", "off"])
def test_no_shorter_try_after_the_chat_has_changed(tmp_path, monkeypatch, mode):
    """A shorter try builds its text anew and writes large results to files under the chat of the moment (#3081)."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    engine, head, waiting, _late = _chat(tmp_path, words=160, **PLAIN_SUMMARIES)
    asked = []

    def respond(**kwargs):
        asked.append(engine._session_id)
        if len(asked) == 1:
            engine.on_session_start("T", conversation_id="other", context_length=200_000)
            raise TimeoutError("request timed out")
        return "A shorter summary.", 1

    monkeypatch.setattr(engine_module, "summarize_with_escalation", respond)
    try:
        engine.compress([head, *deepcopy(waiting)])
        assert asked == ["S"]
    finally:
        engine.shutdown()


@pytest.mark.parametrize("mode", ["shadow", "on", "off"])
def test_second_choice_ends_with_its_own_summary(tmp_path, monkeypatch, summaries, lines, mode):  # noqa: F811
    """One pass writes many summaries. A later part holds only the reply to an ignored prompt, which is put away without
    a call. The second choice of the first part must not refuse it: the next pass would read that reply."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    monkeypatch.setattr(store_complete, "_SCAN_LIMIT", 7)
    _state_db(tmp_path, [("S", None, None)])
    engine = _open(tmp_path, fresh_tail_count=4, leaf_chunk_tokens=600, survival_fit=False,
                   dynamic_leaf_chunk_enabled=False, dynamic_leaf_chunk_max=600, temporal_rollups_enabled=False,
                   threshold_full_sweep_enabled=True)

    class Ignored:
        def search(self, text, timeout=None):
            return re.search("^HEARTBEAT", str(text))

    engine._compiled_ignore_message_patterns = [Ignored()]
    waiting = _turns(2, 30)
    waiting[8]["content"], waiting[9]["content"] = "HEARTBEAT ping", "reply to ping " + "pong pong " * 900
    engine.ingest(deepcopy([*_turns(0, 2), *waiting]))
    covered = [row["store_id"] for row in _rows(engine)][:4]
    _stage(engine, 0, covered)
    engine._last_compacted_store_id = covered[-1]
    _late_row(engine, TEXT)
    head = {"role": "user", "content": _summary_part_text(engine._summary_frontier_nodes()[0]) + "\n\n" + TEXT,
            "message_uid": "head"}
    try:
        _view, seen = _pass(engine, [head, *deepcopy(waiting)], lines)
        assert engine._last_threshold_full_sweep["leaf_passes"] > 2 and seen["frontier"] > 14
        assert any("an older summary that was not recognised" in prompt for prompt in summaries)
        assert not any("pong" in prompt or "HEARTBEAT" in prompt for prompt in summaries)
    finally:
        engine.shutdown()


@pytest.mark.parametrize("mode", ["shadow", "off"])
def test_a_summary_in_front_of_messages_that_the_list_still_shows(tmp_path, monkeypatch, summaries, lines, mode):  # noqa: F811
    """The chat of the next test, with the look past the late message: it goes on."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    monkeypatch.setattr(store_complete, "_SCAN_LIMIT", 12)
    engine, head, waiting, _late = _chat(tmp_path, turns=24)
    try:
        view, _seen = _pass(engine, [head, *(deepcopy(m) for i, m in enumerate(waiting) if i not in range(3, 7))], lines)
        first = _covered(engine)
        view, seen = _pass(engine, view, lines)
        assert not seen["reason"] and len(_covered(engine)) > len(first) and len(view) < len(waiting) - 4
        assert sorted(_covered(engine)) == list(range(1, seen["frontier"] + 1))
        assert any("an older summary that was not recognised" in prompt for prompt in summaries)
    finally:
        engine.shutdown()


@pytest.mark.parametrize("mode", ["shadow", "off"])
@pytest.mark.usefixtures("no_look_past_late_messages")
def test_chat_that_stays_stuck_says_so(tmp_path, monkeypatch, summaries, lines, mode):  # noqa: F811
    """Without the look past a late message this form is stuck: the first pass summarises messages that the list still shows,
    and after it the second choice could not be stored either. No call is paid for it, and the status names the chat as stuck."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    monkeypatch.setattr(store_complete, "_SCAN_LIMIT", 12)
    engine, head, waiting, _late = _chat(tmp_path, turns=24)
    view = [head, *(deepcopy(message) for n, message in enumerate(waiting) if n not in range(3, 7))]
    try:
        view, _seen = _pass(engine, view, lines)
        paid = len(summaries)
        for _ in range(2):
            view, seen = _pass(engine, view, lines)
            assert seen["reason"] == "selected leaf chunk lacks raw store lineage" and len(summaries) == paid
        assert "compaction stuck: refused 2 times in a row" in handle_lcm_command("status", engine)
    finally:
        engine.shutdown()
