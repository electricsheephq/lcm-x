"""#1162. A message that is tied to a later stored row (a copy, or stored late) stands in front of the rows of a prepared
summary, or among them. The summary is used all the same, and that message stays in the list.

The first four chats give refusal lines with the shape of four reported ones: the late message in front of the slice
(``k_high=0``) or at place 33 inside it. The row ids are made up."""

import logging
import re
import sqlite3
import threading
from copy import deepcopy

import pytest

from hermes_lcm import leaf_prep, tokens
from hermes_lcm.engine import _summary_part_text
from tests.test_787_slice1_background_leaf_prep import (  # noqa: F401
    SUMMARY,
    _engine,
    _frontier,
    _isolated,
    _leaf_sources,
    provider,
)
from tests.test_host_uid_shadow import _state_db
from tests.test_issue_581_582_store_complete_survival import _covered, _rows, _stage

pytestmark = pytest.mark.issue(1162)
MODES = ["shadow", "on", "off"]
LINES = {  # name: (rows of the slice, frontier, messages before the fresh tail, chunk limit, the refusal line)
    "front": (47, 1000, 409, 6250, "slice=1001..1047/47 frontier=1000 candidate_rows=409 fresh_tail_start=409 k_high=0 "
              "k_low=0 k_high_mapped_id=1103 k_high_has_uid=1 tried=0:k<=0 consumed=none lineage_n=na first_diff=none"),
    "front-again": (47, 1000, 466, 6250, "slice=1001..1047/47 frontier=1000 candidate_rows=466 fresh_tail_start=466 k_high=0 "
                    "k_low=0 k_high_mapped_id=1103 k_high_has_uid=1 tried=0:k<=0 consumed=none lineage_n=na first_diff=none"),
    "front-far": (23, 2000, 673, 1600, "slice=2001..2023/23 frontier=2000 candidate_rows=673 fresh_tail_start=673 k_high=0 "
                  "k_low=0 k_high_mapped_id=2319 k_high_has_uid=1 tried=0:k<=0 consumed=none lineage_n=na first_diff=none"),
    "inside": (39, 3000, 420, 5000, "slice=3001..3039/39 frontier=3000 candidate_rows=420 fresh_tail_start=420 k_high=33 "
               "k_low=33 k_high_mapped_id=3051 k_high_has_uid=1 tried=33:unequal consumed=3001..3033/33 lineage_n=33 "
               "first_diff=3034"),
}


def _message(role, name, words=100, uid=True):
    row = {"role": role, "content": f"[{name}] " + "word " * words, "timestamp": 1000.0}
    return {**row, "message_uid": f"uid-{name}"} if uid else row


def _messages(name, count, words=100):
    return [_message(("user", "assistant")[i % 2], f"{name}{i}", words) for i in range(count)]


def _chat(tmp_path, name, *, glued=False, late=None, stored=None, view=None):
    """Four covered rows, our summary, then the messages that wait. ``late``: messages in front, stored further back.
    Or ``stored`` and ``view`` as given."""
    _slice, frontier, count, chunk, _line = LINES[name]
    _state_db(tmp_path, [("S", None, None)])
    engine = _engine(tmp_path, survival_fit=False, leaf_chunk_tokens=chunk)
    engine._hermes_home = engine._store._hermes_home = str(tmp_path)
    engine._store.connection.execute("INSERT INTO sqlite_sequence (name, seq) VALUES ('messages', ?)", (frontier - 4,))
    engine._store.connection.commit()
    waiting = _messages("w", count + 2, 48 if name == "front-far" else 100)
    if stored is not None:
        late = []
    elif name == "inside":  # stored first in one form and without an id, then again in the form that the list shows
        shown = _message("user", "another form", 5)
        early, hidden = _message("user", "first form", 5, uid=False), _message("assistant", "not shown", 20, uid=False)
        stored = [*waiting[:33], early, hidden, *waiting[34:49], shown, *waiting[49:]]
        view = [*waiting[:33], shown, *waiting[34:]]
        late = [shown]
    else:
        late = late or [_message("user", "late", 20)]
        waiting = waiting[len(late):]
        at = 318 if name == "front-far" else 102
        stored, view = [*waiting[:at], *late, *waiting[at:]], [*late, *waiting]
    engine._config.background_leaf_prep_enabled = False
    engine.ingest(deepcopy([*_messages("covered", 4), *stored]))
    covered = [row["store_id"] for row in _rows(engine)][:4]
    assert covered[-1] == frontier
    _stage(engine, 0, covered)
    engine._last_compacted_store_id = frontier
    head = {"role": "user", "content": _summary_part_text(engine._summary_frontier_nodes()[0]), "message_uid": "head"}
    view = deepcopy(view)
    if glued:
        head["content"] += "\n\n" + view.pop(0)["content"]
    view = [head, *view]
    engine._ingest_cursor = len(view)
    engine._config.background_leaf_prep_enabled = True
    return engine, view, [m["content"] for m in late]


def _turn_end(engine, view):
    engine.last_prompt_tokens = max(tokens.count_messages_tokens(view), engine.threshold_tokens + 1)
    engine._prepare_leaves_after_turn(view)
    assert leaf_prep._LEAF_PREP.wait_idle(60)
    return leaf_prep.ready_chain(engine._store.db_path, "conv", _frontier(engine))


def _compact(engine, view, caplog):
    caplog.clear()
    with caplog.at_level(logging.INFO):
        result = engine.compress(deepcopy(view), current_tokens=engine.last_prompt_tokens)
    return result, [line for line in caplog.messages if "refusal detail" in line]


def _nothing_lost_or_doubled(engine, view):
    """Every stored row is under exactly one summary or in the list, never both."""
    covered, rows = _covered(engine), {row["store_id"]: row["content"] for row in _rows(engine)}
    assert len(covered) == len(set(covered)) and set(covered) >= {i for i in rows if i <= _frontier(engine)}
    texts = [str(m["content"]) for m in view]
    under = {rows[i] for i in covered}
    assert not [t for t in texts if t in under]
    joined = "\n".join(texts)
    assert not [i for i, text in rows.items() if i not in covered and text not in joined]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("name", LINES)
def test_the_prepared_summaries_are_used(tmp_path, monkeypatch, provider, _isolated, caplog, name, mode):  # noqa: F811
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    engine, view, late = _chat(tmp_path, name)
    length, frontier, count, _chunk, line = LINES[name]
    try:
        chain = _turn_end(engine, view)
        assert chain[0].covered_store_ids == tuple(range(frontier + 1, frontier + 1 + length))
        calls = provider.on("MainThread")
        result, refused = _compact(engine, view, caplog)
        if refused:
            assert line in refused[0]  # the chat gives that line
            hidden = int(re.search(r"hidden_in_slice=(\d+)", refused[0])[1])
            assert mode != "on" or hidden == (2 if name == "inside" else 0)
        assert not refused, refused
        assert _isolated.counters["promoted"] >= 1 and provider.on("MainThread") == calls
        assert _leaf_sources(engine)[1] == list(chain[0].covered_store_ids)
        assert _frontier(engine) > frontier and len(result) < len(view)
        _nothing_lost_or_doubled(engine, result)
        shown, rows = "\n".join(str(m["content"]) for m in result), _rows(engine)
        waits = [next(row["store_id"] for row in rows if row["content"] == text) > _frontier(engine) for text in late]
        assert [text in shown for text in late] == waits  # it stays until a summary holds its row
        assert waits == [name == "front-far"]
    finally:
        engine.shutdown()


@pytest.mark.parametrize("mode", MODES)
def test_the_chat_goes_on_while_the_model_does_not_answer(tmp_path, monkeypatch, provider, _isolated, caplog, mode):  # noqa: F811
    """Without the prepared summaries nothing is stored, and the next compaction refuses the same slice."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    engine, view, _late = _chat(tmp_path, "front")
    try:
        frontiers = [_frontier(engine)]
        for turn in range(2):
            provider.result = SUMMARY
            _turn_end(engine, view)
            provider.result = TimeoutError("the summary model does not answer")
            view, refused = _compact(engine, view, caplog)
            assert not refused, refused
            frontiers.append(_frontier(engine))
            view = [*view, *_messages(f"more{turn}-", 200)]
            engine.ingest(view)
            with engine._summary_circuit_breaker._lock:
                engine._summary_circuit_breaker._open_until.clear()
                engine._summary_circuit_breaker._failures.clear()
            engine._sweep_budget_hold_until, engine._no_progress_hold = 0.0, None
        assert frontiers[0] < frontiers[1] < frontiers[2]
        _nothing_lost_or_doubled(engine, view)
    finally:
        engine.shutdown()


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("form", ["glued", "two", "tool-pair", "half-a-tool-pair"])
def test_what_stands_in_front(tmp_path, monkeypatch, provider, _isolated, caplog, form, mode):  # noqa: F811
    """The text behind our summary in one message, two messages, a tool call with its result. A call without its result is
    not moved: the summary is refused as before."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    call = {**_message("assistant", "call", 5), "tool_calls": [
        {"id": "late-1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]}
    result_row = {**_message("tool", "result", 20), "tool_call_id": "late-1", "tool_name": "read_file"}
    late = {"glued": None, "two": [_message("user", "late a", 20), _message("assistant", "late b", 20)],
            "tool-pair": [call, result_row], "half-a-tool-pair": [call]}[form]
    engine, view, texts = _chat(tmp_path, "front", glued=form == "glued", late=late)
    try:
        _turn_end(engine, view)
        calls = provider.on("MainThread")
        result, refused = _compact(engine, view, caplog)
        if form == "half-a-tool-pair":
            assert refused and _isolated.counters["promoted"] == 0
            return
        assert not refused, refused
        assert _isolated.counters["promoted"] >= 1 and provider.on("MainThread") == calls
        _nothing_lost_or_doubled(engine, result)
        if _frontier(engine) < 1103:
            assert all(any(text in str(m["content"]) for m in result) for text in texts)
    finally:
        engine.shutdown()


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("second", ["in the slice", "late too"])
def test_one_id_for_two_tool_calls(tmp_path, monkeypatch, provider, _isolated, caplog, second, mode):  # noqa: F811
    """The model numbers its calls afresh in every turn. The first result and the second call are stored late and have the
    same id, but they are no pair. The first result stays with its call, or a summary has read it."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)

    def call(name):
        return {**_message("assistant", name, 5), "tool_calls": [
            {"id": "call_0", "type": "function", "function": {"name": "read_file", "arguments": f'{{"path": "{name}"}}'}}]}

    def answer(name):
        return {**_message("tool", name, 20), "tool_call_id": "call_0", "tool_name": "read_file"}

    first, first_result, asks, again, again_result, reply = turn = [
        call("call a"), answer("result a"), _message("user", "asks", 20), call("call b"), answer("result b"),
        _message("assistant", "reply", 20)]
    waiting, read = _messages("w", 420), []
    late = [first_result, again] if second == "in the slice" else [first_result, again, again_result]
    early = [first, again_result, asks, reply] if second == "in the slice" else [first, asks, reply]
    engine, view, _late = _chat(tmp_path, "front", stored=[*early, *waiting[:400], *late, *waiting[400:]],
                                view=[*turn, *waiting])
    provider.result = lambda prompt: (threading.current_thread().name == "MainThread" and read.append(prompt)) or SUMMARY
    try:
        _turn_end(engine, view)
        result, _refused = _compact(engine, view, caplog)
        shown = [str(m["content"]) for m in result]
        if first["content"] in shown:
            assert shown[shown.index(first["content"]) + 1] == first_result["content"]
        else:
            row = next(row["store_id"] for row in _rows(engine) if row["content"] == first_result["content"])
            assert row in _covered(engine) or first_result["content"].strip() in "\n".join(read)
    finally:
        engine.shutdown()


@pytest.mark.parametrize("sweep", [True, False])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("between", ["nothing", "api-only", "another-result", "second-result"])
def test_the_slice_ends_between_a_call_and_its_result(
        tmp_path, monkeypatch, provider, _isolated, caplog, between, mode, sweep):  # noqa: F811
    """The result is stored behind the next user message. A late message is not put between the two, or the result would
    stand alone and leave the list although no summary holds it. The pass ends after the slice: the model does not answer.
    The result does not always stand right behind its call, or it is the second one of two."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    late, waiting = _message("user", "late", 20), _messages("w", 420)[1:]
    call = {**_message("assistant", "call", 95), "tool_calls": [
        {"id": name, "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
        for name in (["call_6", "call_7"] if between == "second-result" else ["call_7"])]}
    answer = {**_message("tool", "answer", 20), "tool_call_id": "call_7", "tool_name": "read_file"}
    group = [waiting[44], waiting[45], call] if between != "second-result" else [
        call, {**answer, **_message("tool", "first", 95)}, {**answer, **_message("tool", "other", 95), "tool_call_id": "call_6"}]
    behind = {"nothing": [], "api-only": [{**_message("assistant", "sent", 0), "content": "", "api_content": "sent"}],
              "another-result": [{**_message("tool", "other", 5), "tool_call_id": "call_8", "tool_name": "read_file"}]}.get(between, [])
    count = next(n for n in range(120, 420, 2) if tokens.count_messages_tokens([late, *waiting[:n]]) >= 45_000)
    waiting = waiting[:count]
    engine, view, _late = _chat(tmp_path, "front", stored=[
        *waiting[:44], *group, *waiting[47:110], late, *behind, answer, *waiting[110:]],
                                view=[late, *waiting[:44], *group, *behind, answer, *waiting[47:]])
    engine._config.threshold_full_sweep_enabled, engine._config.survival_fit = sweep, True  # as shipped, this chat then ends
    try:
        chain = _turn_end(engine, view)
        rows = {row["store_id"]: row["content"] for row in _rows(engine)}
        assert rows[chain[0].covered_store_ids[-1]] == group[-1]["content"]
        provider.result = TimeoutError("the summary model does not answer")
        result, _refused = _compact(engine, view, caplog)
        row = next(i for i, text in rows.items() if text == answer["content"])
        assert row in _covered(engine) or answer["content"] in [m["content"] for m in result]
    finally:
        engine.shutdown()


@pytest.mark.parametrize("ids", ["one-id-each", "same-id-every-turn"])
@pytest.mark.parametrize("mode", MODES)
def test_a_chat_with_tool_calls(tmp_path, monkeypatch, provider, _isolated, caplog, mode, ids):  # noqa: F811
    """Every result stands behind its call, but for one tool that was stopped, also under an id that comes again: the
    summary is used."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    waiting = _messages("w", 411)
    for i in range(1, 400, 10):
        name = f"call_{i}" if ids == "one-id-each" else "call_0"
        waiting[i]["tool_calls"] = [
            {"id": name, "type": "function", "function": {"name": "read_file", "arguments": f'{{"path": "{i}"}}'}}]
        waiting[i + 1] = {**_message("tool", f"result{i}"), "tool_call_id": name, "tool_name": "read_file"}
    waiting[15]["tool_calls"] = [
        {"id": "stopped" if ids == "one-id-each" else "call_0", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]
    late = _message("user", "late", 20)
    engine, view, _late = _chat(tmp_path, "front", stored=[*waiting[:102], late, *waiting[102:]], view=[late, *waiting])
    try:
        _turn_end(engine, view)
        result, refused = _compact(engine, view, caplog)
        assert not refused and _isolated.counters["promoted"] >= 1
        _nothing_lost_or_doubled(engine, result)
    finally:
        engine.shutdown()


def test_a_list_in_order_asks_nothing_more(tmp_path, monkeypatch, provider, _isolated, caplog):  # noqa: F811
    """A matching summary is used at the first try, and a refusal for another reason leaves the list as it was."""
    engine, view, _late = _chat(tmp_path, "front")
    monkeypatch.setattr(type(engine), "_rows_in_any_order", lambda *_a: pytest.fail("looked for late messages"))
    try:
        view = [view[0], *view[2:]]
        engine._ingest_cursor = len(view)
        _turn_end(engine, view)
        _result, refused = _compact(engine, view, caplog)
        assert not refused and _isolated.counters["promoted"] >= 1
    finally:
        engine.shutdown()


def test_nothing_is_moved_past_a_message_without_a_row(tmp_path, monkeypatch, provider, _isolated, caplog):  # noqa: F811
    """Nobody knows where a message without a row belongs, so the summary is refused as before."""
    engine, view, _late = _chat(tmp_path, "front")
    moved, move = [], type(engine)._move_late_messages

    def one_unknown(engine, state, *args):
        assert move(engine, state, *args) is not None  # with every row known the late message is moved
        engine._put_row_map_back(state)
        del state.placed_rows[0][id(state.working_messages[10])]
        moved.append(move(engine, state, *args))
        return moved[-1]

    monkeypatch.setattr(type(engine), "_move_late_messages", one_unknown)
    try:
        _turn_end(engine, view)
        result, refused = _compact(engine, view, caplog)
        assert moved == [None] and refused
        _nothing_lost_or_doubled(engine, result)
    finally:
        engine.shutdown()


def test_a_refusal_without_a_late_message_is_final(tmp_path, monkeypatch, provider, _isolated, caplog):  # noqa: F811
    """Nothing can be moved, so the slice is compared once and not a second time."""
    engine, view, _late = _chat(tmp_path, "front")
    asked = []
    monkeypatch.setattr(type(engine), "_prepared_chunk_consumption", lambda *_a, **_k: asked.append(1))
    try:
        view = [view[0], *view[2:]]
        engine._ingest_cursor = len(view)
        _turn_end(engine, view)
        _result, refused = _compact(engine, view, caplog)
        assert len(refused) == len(asked) == 1
    finally:
        engine.shutdown()


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("where", ["match", "input", "publish", "stop"])
def test_the_list_is_put_back(tmp_path, monkeypatch, provider, _isolated, caplog, where, mode):  # noqa: F811
    """No prepared summary is stored after the messages were moved: the pass ends as it does without prepared summaries."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    results = []
    for name in ("plain", "moved"):
        path = tmp_path / name
        path.mkdir()
        engine, view, _late = _chat(path, "front")
        moved, move, cls = [], type(engine)._move_late_messages, type(engine)
        with monkeypatch.context() as patch:
            _turn_end(engine, view)
            if name == "plain":
                _isolated.discard(str(engine._store.db_path))
            patch.setattr(cls, "_move_late_messages", lambda *a: moved.append(move(*a)) or moved[-1])
            if where == "match":
                patch.setattr(cls, "_prepared_chunk_consumption", lambda *_a, **_k: None)
            elif where == "input":
                shown, answers = cls._prepared_rows_represented, iter([True] + 99 * [False])
                patch.setattr(cls, "_prepared_rows_represented", lambda *a: shown(*a) and next(answers))
            elif where == "publish":
                publish = cls._prepared_leaf_for_publication

                def refuse(engine, selected):
                    if selected.prepared is not None:
                        raise leaf_prep.PromotionRejected("coverage_digest_mismatch")
                    return publish(engine, selected)

                patch.setattr(cls, "_prepared_leaf_for_publication", refuse)
            else:
                patch.setattr(cls, "_prepare_leaf_input", lambda *_a: ("break", None))
            result, _refused = _compact(engine, view, caplog)
            assert bool(moved and moved[0]) == (name == "moved")
            results.append(([m["content"] for m in result], _covered(engine), _frontier(engine)))
        engine.shutdown()
    assert results[0] == results[1]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("ids", ["ids", "no ids"])
def test_equal_texts_keep_their_rows(tmp_path, monkeypatch, provider, _isolated, caplog, ids, mode):  # noqa: F811
    """The user wrote "continue" twice, once inside the prepared slices and once far behind them. Only the first one leaves."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    turns = _messages("w", 420)
    for at in (36, 300):
        turns[at] = {**turns[at], "content": "continue"}
    first = {**_message("user", "first form", 5, uid=False)}
    stored = [*turns[:32], first, *turns[33:120], turns[32], *turns[120:]]
    if ids == "no ids":
        for message in turns:
            message.pop("message_uid", None)
    engine, view, _late = _chat(tmp_path, "front", stored=stored, view=turns)
    try:
        _turn_end(engine, view)
        result, refused = _compact(engine, view, caplog)
        assert not refused, refused
        rows = [row["store_id"] for row in _rows(engine) if row["content"] == "continue"]
        assert [i in _covered(engine) for i in rows] == [True, False]
        shown = [str(m["content"])[:6] for m in result]
        at = shown.index("contin")
        assert shown.count("contin") == 1 and shown[at - 1:at + 2] == ["[w299]", "contin", "[w301]"]
        assert provider.on("MainThread") == 0
    finally:
        engine.shutdown()


@pytest.mark.parametrize("mode", MODES)
def test_our_own_summary_stored_as_a_message(tmp_path, monkeypatch, provider, _isolated, caplog, mode):  # noqa: F811
    """The first message is our summary with the question behind it, changed on the way and stored again as if the user
    had written it. It stays in the list, its row stays open, and no prepared summary holds it before a leaf reaches it."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    block = _message("user", "block", 5)
    block["content"] = "[Depth-3 Summary (d3, node 7)] Earlier turns. " + "word " * 3000 + "\n\n[question] and now?"
    engine, view, _late = _chat(tmp_path, "front", late=[block])
    try:
        row = next(row["store_id"] for row in _rows(engine) if row["content"] == block["content"])
        _turn_end(engine, view)
        while _frontier(engine) < row - 47:  # one prepared summary for each pass
            before = _frontier(engine)
            with monkeypatch.context() as patch:
                patch.setattr(engine._config, "threshold_full_sweep_enabled", False)
                view, refused = _compact(engine, view, caplog)
            assert not refused and _frontier(engine) > before, refused
            open_row = row > _frontier(engine)
            assert (row in _covered(engine)) != open_row
            assert [str(m["content"]) == block["content"] for m in view].count(True) == open_row
            _nothing_lost_or_doubled(engine, view)
        assert provider.on("MainThread") == 0
    finally:
        engine.shutdown()


def test_the_log_line_of_a_refusal_is_about_the_list_as_it_was(tmp_path, monkeypatch, provider, _isolated, caplog):  # noqa: F811
    """The second try brings other rows for the messages. The line that says why it was refused is the one of the first."""
    lines = []
    for name in ("moved", "not moved"):
        path = tmp_path / name
        path.mkdir()
        engine, view, _late = _chat(path, "front")
        with monkeypatch.context() as patch:
            patch.setattr(type(engine), "_prepared_rows_represented", lambda *_a: False)
            if name == "not moved":
                patch.setattr(type(engine), "_move_late_messages", lambda *_a: None)
            _turn_end(engine, view)
            lines.append([re.sub(r" (tried|consumed|lineage_n|first_diff|diff_\w+|empty_reason|hole)=\S+", "", line)
                          for line in _compact(engine, view, caplog)[1]])
        engine.shutdown()
    assert len(lines[0]) == 1 and lines[0] == lines[1]


@pytest.mark.parametrize("used, sweep", [(True, True), (False, True), (False, False)])
def test_both_lists_keep_the_same_order(tmp_path, provider, _isolated, caplog, monkeypatch, used, sweep):  # noqa: F811
    """The pass counts tokens on a second list. After a stored summary both hold the same messages at the same places,
    also when the prepared one is refused after the messages were moved. Without the full sweep the pass makes its own
    summary in the same round, and nothing of the move is left for it."""
    engine, view, _late = _chat(tmp_path, "front")
    engine._config.threshold_full_sweep_enabled = sweep
    cls, seen, left = type(engine), [], []
    advance, prepare = cls._advance_after_leaf, cls._prepare_leaf_input

    def look(engine, state, leaf, done):
        out = advance(engine, state, leaf, done)
        seen.append([m["content"] for m in state.working_messages] == [m["content"] for m in state.pressure_messages])
        return out

    def begin(engine, state, leaf, *rest):
        left.append(leaf.prepared is None and state.late_moved is not None)
        return prepare(engine, state, leaf, *rest)

    monkeypatch.setattr(cls, "_advance_after_leaf", look)
    monkeypatch.setattr(cls, "_prepare_leaf_input", begin)
    if not used:
        monkeypatch.setattr(cls, "_prepared_chunk_consumption", lambda *_a, **_k: None)
    try:
        _turn_end(engine, view)
        _compact(engine, view, caplog)
        assert (_isolated.counters["promoted"] >= 1) == used and seen and all(seen)
        assert left and not any(left)
    finally:
        engine.shutdown()


@pytest.mark.parametrize("where", ["input", "publish", "stop", "lock", "error", "stored"])
def test_the_row_map_is_put_back(tmp_path, monkeypatch, provider, _isolated, caplog, where):  # noqa: F811
    """The messages were moved, the prepared summary is not stored, and the pass ends before it looks up the rows again.
    It merges and ends with its own list and the row map that belongs to it. After a stored one the older map is not taken."""
    engine, view, _late = _chat(tmp_path, "front")
    cls, maps, rounds, ends = type(engine), [], [], []
    move, admit = cls._move_late_messages, cls._admit_leaf_and_adopt_replay
    stub, fail_open = cls._use_stub_first_fallback, cls._fail_open_after_publication_failure
    merge, merges = cls._condense_before_leaves, []

    def moved(engine, *args):
        maps.append(engine._compress_run.store_ids_by_message_id)
        assert move(engine, *args) is not None
        return args[0].late_moved[:2]

    def ended(engine, messages):
        ends.append((engine._compress_run.store_ids_by_message_id is maps[0], [m["content"] for m in messages]))

    def refuse(*_args, **_kwargs):
        raise {"lock": sqlite3.OperationalError("database is locked"),
               "error": RuntimeError("stop")}.get(where) or leaf_prep.PromotionRejected("coverage_digest_mismatch")

    def fails(_engine, state, *_args):
        state.stub_first_fallback = lambda: None
        refuse()

    monkeypatch.setattr(cls, "_move_late_messages", moved)
    monkeypatch.setattr(cls, "_admit_leaf_and_adopt_replay", lambda *a: (
        ("break", None) if rounds else admit(*a), rounds.append(1))[0])
    monkeypatch.setattr(cls, "_use_stub_first_fallback", lambda e, state: (ended(e, state.working_messages), stub(e, state))[1])
    monkeypatch.setattr(cls, "_fail_open_after_publication_failure", lambda e, messages, *a, **k: (
        ended(e, messages), fail_open(e, messages, *a, **k))[1])
    if where == "input":
        shown, answers = cls._prepared_rows_represented, iter([True, False])
        monkeypatch.setattr(cls, "_prepared_rows_represented", lambda *a: shown(*a) and next(answers))
    elif where == "stored":
        pass
    elif where in ("stop", "error"):
        monkeypatch.setattr(cls, "_prepare_leaf_input", fails if where == "error" else lambda *_a: ("break", None))
    else:
        monkeypatch.setattr(cls, "_prepared_leaf_for_publication" if where == "publish" else "_publish_leaf_node", refuse)
    monkeypatch.setattr(cls, "_condense_before_leaves", lambda e, *a, **k: (
        merges.append(e._compress_run.store_ids_by_message_id is maps[0]), merge(e, *a, **k))[1])
    engine._config.background_merge_prep_enabled = True  # then the merges come right behind a refused summary
    try:
        _turn_end(engine, view)
        try:
            _compact(engine, view, caplog)
        except RuntimeError:
            assert where == "error"
        same, texts = ends[0]
        assert len(maps) == 1 and _isolated.counters["promoted"] == (where == "stored") == (not same)
        assert where not in ("input", "publish") or merges == [True]
        assert where in ("error", "stored") or texts[1 - len(view):] == [m["content"] for m in view[1:]]  # without our summary, which is made anew
    finally:
        engine.shutdown()


@pytest.mark.parametrize("mode", MODES)
def test_an_older_copy_that_is_not_shown(tmp_path, monkeypatch, provider, _isolated, caplog, mode):  # noqa: F811
    """The list shows "continue" once, far behind the prepared rows, and an equal row that is not shown lies among them.
    The message is not taken for that row: it leaves the list only when its own row is under a summary."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    turns = _messages("w", 420)
    for at in (36, 300):
        turns[at] = {key: value for key, value in turns[at].items() if key != "message_uid"} | {"content": "continue"}
    late = _message("user", "late", 20)
    engine, view, _late = _chat(tmp_path, "front", stored=[*turns[:120], late, *turns[120:]],
                                view=[late, *turns[:36], *turns[37:]])
    try:
        _turn_end(engine, view)
        result, _refused = _compact(engine, view, caplog)
        rows = [row["store_id"] for row in _rows(engine) if row["content"] == "continue"]
        assert len(rows) == 2
        shown = sum("continue" in str(m["content"]) for m in result)
        assert rows[1] in _covered(engine) or shown == 1
    finally:
        engine.shutdown()


def test_the_host_id_says_which_of_two_equal_texts_is_late(tmp_path, monkeypatch, provider, _isolated, caplog):  # noqa: F811
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "on")
    turns = _messages("w", 420)
    turns[36] = {**turns[36], "content": "continue"}
    late = {**_message("user", "late", 20), "content": "continue"}
    engine, view, _late = _chat(tmp_path, "front", stored=[*turns[:320], late, *turns[320:]], view=[late, *turns])
    try:
        _turn_end(engine, view)
        result, refused = _compact(engine, view, caplog)
        assert not refused, refused
        rows = [row["store_id"] for row in _rows(engine) if row["content"] == "continue"]
        assert [i in _covered(engine) for i in rows] == [True, False]
        assert result[0]["content"].endswith("\n\ncontinue")  # the late one waits, joined to our summary
    finally:
        engine.shutdown()


@pytest.mark.parametrize("mode", MODES)
def test_pictures_before_in_and_behind_the_prepared_summaries(tmp_path, monkeypatch, provider, _isolated, caplog, mode):  # noqa: F811
    """A message with a picture is stored once with its parts and, after a restart, again as text, behind all other rows.
    One such message right behind our summary, one in the first prepared slice, one behind it; a restart after each."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    _state_db(tmp_path, [("S", None, None)])
    turns, view, pictures = _messages("t", 420), [], {}

    def start():
        engine = _engine(tmp_path, survival_fit=False, leaf_chunk_tokens=6250, background_leaf_prep_enabled=False)
        engine._hermes_home = engine._store._hermes_home = str(tmp_path)
        return engine

    engine = start()
    for number, at in enumerate((10, 40, 200)):
        begin = len(view)
        view += turns[begin:at]
        text = {**_message("user", f"picture{number}", 5), "timestamp": 2000.0 + number}
        picture = {**text, "content": [{"type": "text", "text": text["content"]}, {
            "type": "image_url", "image_url": {"url": "data:image/png;base64," + f"{number}AAA" * 40}}]}
        view.append(picture)
        view += turns[at + 1:at + 20]
        engine.ingest(deepcopy(view))
        engine.shutdown()
        engine = start()
        view[at], pictures[f"[picture{number}]"] = text, at
        engine.ingest(deepcopy(view))
    view += turns[len(view):]
    engine.ingest(deepcopy(view))
    try:
        rows = _rows(engine)
        twice = {tag: [row["store_id"] for row in rows if tag in str(row["content"])] for tag in pictures}
        assert all(len(ids) == 2 for ids in twice.values()), twice
        first = twice["[picture0]"][0]
        _stage(engine, 0, [row["store_id"] for row in rows if row["store_id"] <= first])  # a summary up to its first row
        engine._last_compacted_store_id = first
        head = {"role": "user", "content": _summary_part_text(engine._summary_frontier_nodes()[0]), "message_uid": "head"}
        view = [head, *view[pictures["[picture0]"]:]]
        engine._ingest_cursor = len(view)
        engine._config.background_leaf_prep_enabled = True
        chain = _turn_end(engine, view)
        assert twice["[picture1]"][0] in chain[0].covered_store_ids
        assert twice["[picture2]"][0] not in chain[0].covered_store_ids
        for turn in range(3):
            calls, before = provider.on("MainThread"), len(_rows(engine))
            view, refused = _compact(engine, view, caplog)
            assert not refused, refused
            assert provider.on("MainThread") == calls and _isolated.counters["promoted"] >= turn + 1
            covered, shown = _covered(engine), "\n".join(str(m["content"]) for m in view)
            assert len(_rows(engine)) == before and len(covered) == len(set(covered))
            tags = {row["store_id"]: re.search(r"\[\w+\]", str(row["content"]))[0] for row in _rows(engine)}
            open_tags = {tag for i, tag in tags.items() if i not in covered}
            under = {tag for i, tag in tags.items() if i in covered}
            assert not [tag for tag in tags.values() if tag not in shown and tag not in under]  # nothing out of view
            assert not [tag for tag in under - open_tags if tag in shown]  # and nothing in both
            view += _messages(f"more{turn}x", 160)
            engine.ingest(deepcopy(view))
            _turn_end(engine, view)
    finally:
        engine.shutdown()
