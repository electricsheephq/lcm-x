"""#2116: a message delivered into the chat while a turn runs (``hermes send``) is stored while the session runs.

Hermes saves the delivery as an assistant row of its own. When it loads the chat for the next turn it joins neighbouring
assistant rows: one row with both texts, the calls of both, the id of the earlier row, the ids of the later rows as
absorbed ids and no time. LCM-X stored the other part of that row during the turn, so the delivered text is the only new
part. The same with a real Hermes: tests/test_real_host_message_key.py."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from copy import deepcopy

import pytest

from hermes_lcm import host_uid_emit
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from tests.test_host_uid_shadow import _state_db
from tests.test_issue_581_582_store_complete_survival import summaries as summaries

pytestmark = pytest.mark.issue(2116)
PAD = " amber azure lilac ochre" * 12
SENT = "the parcel arrived" + PAD
MOMENTS = ["before-call", "in-tool", "between-calls", "before-final", "before-plain"]


@pytest.fixture(autouse=True)
def default_mode(monkeypatch):
    monkeypatch.delenv("LCM_HOST_MESSAGE_UID", raising=False)
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", True)


@pytest.fixture(params=["shadow", "on"])
def mode(request, default_mode, monkeypatch):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", request.param)


@contextmanager
def opened(path, **config):
    engine = LCMEngine(config=LCMConfig(
        database_path=str(path / "lcm.db"), embeddings_enabled=False, temporal_rollups_enabled=False, fresh_tail_count=4,
        leaf_chunk_tokens=1, dynamic_leaf_chunk_enabled=False, threshold_full_sweep_enabled=False, survival_fit=False, **config),
        hermes_home=str(path))
    engine.on_session_start("S", platform="telegram", context_length=48_000, conversation_id="conv")
    try:
        yield engine
    finally:
        engine.shutdown()


class Chat:
    """Hermes' own record of the chat: rows with an id each, born with a time."""

    def __init__(self):
        self.clock, self.rows = 1_790_000_000.0, []

    def row(self, uid, role, text=None, **more):
        self.clock += 7
        return {"role": role, "content": uid + PAD if text is None else text, "message_uid": uid,
                "timestamp": self.clock, **more}

    def call(self, name, text=""):
        return [self.row(f"{name}-ask", "assistant", text, tool_calls=[
                    {"id": f"{name}-id", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a"}'}}]),
                self.row(f"{name}-result", "tool", tool_call_id=f"{name}-id", tool_name="read_file")]

    def turn(self, name, *calls):
        return [self.row(f"{name}-question", "user"), *(row for call in calls for row in self.call(f"{name}-{call}")),
                self.row(f"{name}-answer", "assistant")]


def loaded(rows, timed=False):
    """Hermes' history loader: assistant and tool rows lose their time (not in the CLI: ``timed``), and an assistant row
    next to an assistant row is joined into it (session_rules/turns.py ``_merge_assistant_into``)."""
    out = []
    for row in deepcopy(rows):
        if row["role"] != "user" and not timed:
            row.pop("timestamp", None)
        if out and out[-1]["role"] == row["role"] == "assistant":
            into = out[-1]
            into["content"] = "\n".join(text for text in (into["content"].strip(), row["content"].strip()) if text)
            if calls := [*into.get("tool_calls", ()), *row.get("tool_calls", ())]:
                into["tool_calls"] = calls
            into["_absorbed_message_uids"] = [*into.get("_absorbed_message_uids", ()), row["message_uid"],
                                              *row.get("_absorbed_message_uids", ())]
            continue
        out.append(row)
    return out


def delivered(chat, moment, *texts):
    """One turn during which ``texts`` were delivered at ``moment``: what LCM-X saw of it, and what Hermes saved."""
    if moment == "before-plain":
        seen, at = chat.turn("t"), 1
    elif moment == "in-tool":
        seen, at = chat.turn("t", "send"), 2
        seen[1]["content"] = "I will send it."
    else:
        seen = chat.turn("t", "one", "two")
        at = {"before-call": 1, "between-calls": 3, "before-final": 5}[moment]
    sent = [chat.row(f"sent-{number}", "assistant", text) for number, text in enumerate(texts)]
    return seen, [*seen[:at], *sent, *seen[at:]]


def stored(engine):
    return [(row["role"], row["content"], tuple(call["id"] for call in row.get("tool_calls") or ()) or row.get("tool_call_id"))
            for row in engine._store.get_session_messages("S", limit=100_000)]


def lived(engine, chat, moment, texts=(SENT,)):
    """Two ordinary turns and the turn with the delivery, each as the running session sends it."""
    for name in ("a", "b"):
        turn = chat.turn(name, "read")
        engine.ingest([*loaded(chat.rows), *deepcopy(turn)])
        chat.rows += turn
    seen, saved = delivered(chat, moment, *texts)
    engine.ingest([*loaded(chat.rows), *deepcopy(seen)])
    chat.rows += saved
    return seen


def go_on(engine, chat, name, *calls):
    turn = chat.turn(name, *calls)
    engine.ingest([*loaded(chat.rows), *deepcopy(turn)])
    chat.rows += turn


@pytest.mark.parametrize("moment", MOMENTS)
def test_the_delivered_text_is_stored_once_at_the_next_turn(tmp_path, moment, mode):
    _state_db(tmp_path, [("S", None, None)])
    chat = Chat()
    with opened(tmp_path) as engine:
        lived(engine, chat, moment)
        before = stored(engine)
        go_on(engine, chat, "c", "read")
        new = [(row["role"], row["content"], tuple(call["id"] for call in row.get("tool_calls") or ()) or row.get("tool_call_id"))
               for row in chat.rows[-4:]]
        assert stored(engine) == [*before, ("assistant", SENT, None), *new]
        after = stored(engine)
        engine.ingest(loaded(chat.rows))
        assert stored(engine) == after
    with opened(tmp_path) as engine:  # a restart: Hermes sends the whole chat again, the joined row with it
        go_on(engine, chat, "d")
        assert [row for row in Counter(stored(engine)).items() if row[1] > 1] == []
        assert sum(SENT in row[1] for row in stored(engine)) == 1


@pytest.mark.parametrize("moment", ["before-call", "in-tool", "between-calls"])
def test_a_joined_call_row_that_keeps_its_time_is_no_different(tmp_path, moment, mode):
    _state_db(tmp_path, [("S", None, None)])
    chat = Chat()
    with opened(tmp_path) as engine:
        seen, chat.rows = delivered(chat, moment, SENT)
        engine.ingest(deepcopy(seen))
        for name in ("c", "d"):
            turn = chat.turn(name)
            engine.ingest([*loaded(chat.rows, timed=True), *deepcopy(turn)])
            chat.rows += turn
            assert texts(engine).count(SENT) == 1
    with opened(tmp_path) as engine:
        engine.ingest(loaded(chat.rows, timed=True))
        assert sum(SENT in text for text in texts(engine)) == 1
        assert [row for row in Counter(stored(engine)).items() if row[1] > 1] == []


def test_notes_that_push_the_joined_call_behind_the_cursor_do_not_store_its_result_again(tmp_path):
    """Two notes of the user and one delivery in the turn: the result of the joined call stands past the cursor then."""
    _state_db(tmp_path, [("S", None, None)])
    chat = Chat()
    with opened(tmp_path) as engine:
        go_on(engine, chat, "a", "read")
        turn = chat.turn("t", "one", "two", "three")
        engine.ingest([*loaded(chat.rows, timed=True), *deepcopy(turn)])
        chat.rows += [turn[0], *turn[1:3], chat.row("note-1", "user"), *turn[3:5], chat.row("note-2", "user"),
                      chat.row("sent-0", "assistant", SENT), *turn[5:]]
        for name in ("b", "c"):
            turn = chat.turn(name, "read")
            engine.ingest([*loaded(chat.rows, timed=True), *deepcopy(turn)])
            chat.rows += turn
            assert texts(engine).count(SENT) == texts(engine).count("note-1" + PAD) == texts(engine).count("note-2" + PAD) == 1
            assert [row for row in Counter(stored(engine)).items() if row[1] > 1] == []


def texts(engine):
    return [row[1] for row in stored(engine)]


@pytest.mark.parametrize("moment", MOMENTS)
def test_compactions_and_a_restart_keep_one_copy(tmp_path, summaries, moment, mode):
    _state_db(tmp_path, [("S", None, None)])
    chat = Chat()
    with opened(tmp_path) as engine:
        lived(engine, chat, moment)
        go_on(engine, chat, "c", "read")
        for number in range(3):
            go_on(engine, chat, f"d{number}", "read")
            out = engine.compress(loaded(chat.rows), current_tokens=40_000, force=True)
            assert engine._last_compression_status == "compacted", engine._last_compression_noop_reason
            chat.rows = [row if row.get("message_uid") else chat.row(f"head-{number}-{at}", row["role"], row["content"])
                         for at, row in enumerate(out)]
            engine.on_session_start("S", boundary_reason="compression", old_session_id="S", platform="telegram",
                                    context_length=48_000, conversation_id="conv")
            go_on(engine, chat, f"e{number}")
    with opened(tmp_path) as engine:
        go_on(engine, chat, "f")
        assert sum(SENT in text for text in texts(engine)) == 1
        assert [row for row in Counter(stored(engine)).items() if row[1] > 1] == []


@pytest.mark.parametrize("moment", MOMENTS)
def test_two_deliveries_at_one_moment_are_stored_together_once(tmp_path, moment, mode):
    _state_db(tmp_path, [("S", None, None)])
    chat = Chat()
    with opened(tmp_path) as engine:
        lived(engine, chat, moment, (SENT, "a second parcel" + PAD))
        go_on(engine, chat, "c")
        assert texts(engine).count(SENT + "\n" + "a second parcel" + PAD) == 1
    with opened(tmp_path) as engine:
        go_on(engine, chat, "d")
        assert sum(SENT in text for text in texts(engine)) == 1


@pytest.mark.parametrize("said", ["", "I will send it."])
def test_deliveries_on_both_sides_of_a_row_are_stored_together_once(tmp_path, said, mode):
    _state_db(tmp_path, [("S", None, None)])
    chat = Chat()
    with opened(tmp_path) as engine:
        turn = chat.turn("t", "one")
        turn[1]["content"] = said
        engine.ingest(deepcopy(turn))
        chat.rows = [turn[0], chat.row("sent-0", "assistant", SENT), turn[1], chat.row("sent-1", "assistant"), *turn[2:]]
        go_on(engine, chat, "c")
        assert texts(engine).count("\n".join(filter(None, [SENT, said, "sent-1" + PAD]))) == 1
    with opened(tmp_path) as engine:
        go_on(engine, chat, "d")
        assert sum(SENT in text for text in texts(engine)) == 1


@pytest.mark.parametrize("moment", MOMENTS)
@pytest.mark.parametrize("number", [2, 3])
def test_a_joined_row_that_grows_stores_only_what_is_new(tmp_path, moment, number, mode):
    """Messages stored together are one stored row with all their ids: its text stands in the joined row once, not once per
    id. More messages arrive behind the reply before the user writes, and Hermes loads the chat after each."""
    _state_db(tmp_path, [("S", None, None)])
    chat = Chat()
    sent = [f"parcel {at}" + PAD for at in range(number)]
    with opened(tmp_path) as engine:
        lived(engine, chat, moment, sent)
        engine.ingest(loaded(chat.rows))
        for late in ("late-0", "late-1", "late-2"):
            before = stored(engine)
            chat.rows.append(chat.row(late, "assistant"))
            engine.ingest(loaded(chat.rows))
            assert stored(engine) == [*before, ("assistant", late + PAD, None)]
        go_on(engine, chat, "c", "read")
        said = "\n".join(texts(engine))
        assert [said.count(text) for text in (*sent, "late-0", "late-1", "late-2")] == [1] * (number + 3)
    for name in ("d", "e"):
        with opened(tmp_path) as engine:
            before = stored(engine)
            go_on(engine, chat, name)
            assert stored(engine) == [*before, *[(row["role"], row["content"], None) for row in chat.rows[-2:]]]


def test_the_same_text_stored_twice_stands_twice_in_a_joined_row_that_grows(tmp_path, mode):
    """Two messages with one text that are two stored rows are two texts of the joined row."""
    _state_db(tmp_path, [("S", None, None)])
    chat = Chat()
    with opened(tmp_path) as engine:
        go_on(engine, chat, "a")
        for late, text in (("late-0", SENT), ("late-1", SENT), ("late-2", "another one" + PAD), ("late-3", SENT)):
            before = stored(engine)
            chat.rows.append(chat.row(late, "assistant", text))
            engine.ingest(loaded(chat.rows))
            assert stored(engine) == [*before, ("assistant", text, None)]
    with opened(tmp_path) as engine:
        before = stored(engine)
        go_on(engine, chat, "b")
        assert stored(engine) == [*before, *[(row["role"], row["content"], None) for row in chat.rows[-2:]]]


def calls_of(engine):
    return [(call["function"]["name"], call["function"]["arguments"]) for row in
            engine._store.get_session_messages("S", limit=100_000) for call in row.get("tool_calls") or ()]


@pytest.mark.parametrize("moment", ["before-call", "in-tool", "between-calls"])
@pytest.mark.parametrize("change", ["arguments", "name", "twice", "shortened"])
def test_a_call_that_hermes_changed_is_stored_with_the_whole_row_once(tmp_path, moment, change, mode):
    """The delivery is joined to a call row that Hermes also changed under the same id: broken arguments become "{}"
    (sanitize_tool_call_arguments), long ones may be cut. The new call must not be lost, and no later load may add a copy."""
    _state_db(tmp_path, [("S", None, None)])
    chat = Chat()
    with opened(tmp_path) as engine:
        lived(engine, chat, moment)
        row = next(row for at, row in enumerate(chat.rows) if row.get("tool_calls") and any(
            near["message_uid"] == "sent-0" for near in (chat.rows[at - 1], chat.rows[at + 1])))
        call = row["tool_calls"][0]
        if change == "twice":
            row["tool_calls"].append(deepcopy(call))
        else:
            call["function"].update({"arguments": {"arguments": "{}"}, "name": {"name": "write_file"}, "shortened": {
                "arguments": '{"path": "a...[truncated]"}'}}[change])
        new, before = (call["function"]["name"], call["function"]["arguments"]), calls_of(engine)
        go_on(engine, chat, "c")
        assert calls_of(engine) == [*before, *[new] * len(row["tool_calls"])]
        assert sum(SENT in text for text in texts(engine)) == 1
        kept = stored(engine)
        for name in ("d", "e"):
            go_on(engine, chat, name)
        assert [row[:2] for row in stored(engine)] == [*[row[:2] for row in kept],
                                                      *[(row["role"], row["content"]) for row in chat.rows[-4:]]]
    for name in ("f", "g"):
        with opened(tmp_path) as engine:
            before = stored(engine)
            go_on(engine, chat, name)
            assert stored(engine) == [*before, *[(row["role"], row["content"], None) for row in chat.rows[-2:]]]


def test_the_same_text_delivered_in_two_turns_is_stored_twice(tmp_path):
    _state_db(tmp_path, [("S", None, None)])
    chat = Chat()
    with opened(tmp_path) as engine:
        lived(engine, chat, "before-plain")
        for name in ("c", "d"):
            turn = chat.turn(name)
            engine.ingest([*loaded(chat.rows), *deepcopy(turn)])
            chat.rows += [turn[0], chat.row(f"sent-{name}", "assistant", SENT), turn[1]] if name == "c" else turn
        assert texts(engine).count(SENT) == 2


def test_a_line_that_a_row_without_an_id_holds_does_not_hide_the_delivery(tmp_path):
    """Only an equal text may be the stored one. An older "Done." without an id says nothing about a longer text."""
    sent = "The parcel arrived.\nDone.\nIt is in the hall."
    _state_db(tmp_path, [("S", None, None)])
    chat = Chat()
    with opened(tmp_path) as engine:
        old = chat.turn("a")
        old[1]["content"] = "Done."
        engine.ingest(deepcopy(old))
        chat.rows += old
        _forget(engine, "a-answer")
        seen, saved = delivered(chat, "before-plain", sent)
        engine.ingest([*loaded(chat.rows), *deepcopy(seen)])
        chat.rows += saved
        go_on(engine, chat, "c")
        assert texts(engine).count(sent) == 1
        assert texts(engine).count("Done.") == 1


@pytest.mark.parametrize("reader", ["host_uid_bindings_for", "_host_uid_lineage_key"])
def test_a_read_that_failed_is_asked_again_at_the_next_ingest(tmp_path, monkeypatch, reader):
    _state_db(tmp_path, [("S", None, None)])
    chat = Chat()
    with opened(tmp_path) as engine:
        lived(engine, chat, "before-final")
        with monkeypatch.context() as patch:
            if reader == "_host_uid_lineage_key":
                patch.setattr(engine, reader, lambda *args, **kwargs: (None, "read_error"))
            else:
                _failed_read(engine, chat)
            go_on(engine, chat, "c")
            assert SENT not in texts(engine)
        engine._store.__dict__.pop("host_uid_bindings_for", None)
        go_on(engine, chat, "d")
        assert texts(engine).count(SENT) == 1
        assert [row for row in Counter(stored(engine)).items() if row[1] > 1] == []


@pytest.mark.parametrize("moment", ["before-plain", "before-call"])
def test_a_joined_row_in_the_list_does_not_make_later_turns_read_the_chat(tmp_path, monkeypatch, moment):
    _state_db(tmp_path, [("S", None, None)])
    chat, read = Chat(), []
    with opened(tmp_path) as engine:
        lived(engine, chat, moment)
        go_on(engine, chat, "c")
        fetch = engine._store.get_batch
        monkeypatch.setattr(engine._store, "get_batch", lambda ids, *args, **kwargs: read.extend(ids) or fetch(ids, *args, **kwargs))
        go_on(engine, chat, "d", "read")
        assert read == []


def _forget(engine, *uids):
    engine._store._conn.executemany("DELETE FROM host_uid_bindings WHERE uid=?", [(uid,) for uid in uids])
    engine._store._conn.commit()


# What the ids do not prove keeps main's result: nothing is stored until a restart.
def _no_ids(engine, chat):
    for row in chat.rows:
        row["message_uid"] = None


def _no_id_is_known(engine, chat):
    _forget(engine, *(row["message_uid"] for row in chat.rows))


def _no_table(engine, chat):
    engine._store._conn.execute("DROP TABLE host_uid_bindings")
    engine._store._conn.commit()
    engine._store._host_uid_schema_ready = False


def _failed_read(engine, chat):
    read = engine._store.host_uid_bindings_for

    def failing(lineage, uids, kinds=("canonical", "version")):
        if "alias_candidate" in kinds:
            raise OSError("no read")
        return read(lineage, uids, kinds)
    engine._store.host_uid_bindings_for = failing


def _switched_off(engine, chat):
    import os
    os.environ["LCM_HOST_MESSAGE_UID"] = "off"


@pytest.mark.parametrize("doubt", [_no_ids, _no_id_is_known, _no_table, _failed_read, _switched_off])
def test_without_the_ids_nothing_changes(tmp_path, monkeypatch, doubt):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "shadow")
    _state_db(tmp_path, [("S", None, None)])
    chat = Chat()
    with opened(tmp_path) as engine:
        lived(engine, chat, "before-plain")
        before = stored(engine)
        doubt(engine, chat)
        go_on(engine, chat, "c")
        assert [row[1] for row in stored(engine)[len(before):]] == [row["content"] for row in chat.rows[-2:]]


@pytest.mark.parametrize("lost", ["answer", "call"])
def test_a_stored_row_whose_id_was_never_bound_is_not_stored_again(tmp_path, lost):
    """An id without a stored row is no proof when a stored row without an id holds that text: a bind that failed."""
    _state_db(tmp_path, [("S", None, None)])
    chat = Chat()
    with opened(tmp_path) as engine:
        turn = chat.turn("t", "one")
        turn[1]["content"] = "I will look."
        engine.ingest(deepcopy(turn))
        _forget(engine, {"answer": "t-answer", "call": "t-one-ask"}[lost])
        before = stored(engine)
        # Hermes drops the result row; its call row and the answer are neighbours now.
        chat.rows = [turn[0], turn[1], turn[3]]
        go_on(engine, chat, "c")
        assert stored(engine)[:len(before)] == before
        assert sum("I will look." in text for text in texts(engine)) == 1
        assert sum("t-answer" in text for text in texts(engine)) == 1


def test_a_text_that_hermes_cleaned_is_stored_whole_and_only_once(tmp_path):
    """The stored reply is not in the joined row literally, so the new text cannot be cut: a double, not a loss."""
    _state_db(tmp_path, [("S", None, None)])
    chat = Chat()
    with opened(tmp_path) as engine:
        lived(engine, chat, "before-plain")
        chat.rows[-1]["content"] = "cleaned " + chat.rows[-1]["content"]
        go_on(engine, chat, "c")
        assert texts(engine).count(SENT + "\n" + chat.rows[-3]["content"]) == 1
    with opened(tmp_path) as engine:
        go_on(engine, chat, "d")
        assert sum(SENT in text for text in texts(engine)) == 1


def test_an_ignored_delivery_is_not_stored(tmp_path, monkeypatch):
    _state_db(tmp_path, [("S", None, None)])
    chat = Chat()
    with opened(tmp_path) as engine:
        monkeypatch.setattr(engine, "_matches_ignore_message_patterns",
                            lambda message, **kwargs: str(message.get("content")).startswith("the parcel arrived"))
        lived(engine, chat, "in-tool")
        go_on(engine, chat, "c")
        assert not any("the parcel" in text for text in texts(engine))


@pytest.mark.parametrize("moment", ["in-tool", "between-calls", "before-plain"])
def test_a_compaction_that_hermes_never_saved_does_not_stop_the_next_ones(tmp_path, summaries, moment, mode):
    """Hermes goes on with its old list (it was stopped before it saved the new one): the joined row in it stands for two
    stored rows, and the rows of that compaction are still taken for its own. Large results make them fill the first part."""
    _state_db(tmp_path, [("S", None, None)])
    chat = Chat()
    row = chat.row
    chat.row = lambda uid, role, text=None, **more: row(uid, role, uid + "W3rt" * 30_000 if role == "tool" else text, **more)
    with opened(tmp_path) as engine:
        lived(engine, chat, moment)
        go_on(engine, chat, "c", "read")
        go_on(engine, chat, "d", "read")
        engine.compress(loaded(chat.rows), current_tokens=40_000, force=True)
        assert engine._last_compression_status == "compacted", engine._last_compression_noop_reason
        for name in "ef":
            go_on(engine, chat, name, "read")
            out = engine.compress(loaded(chat.rows), current_tokens=40_000, force=True)
            assert engine._last_compression_status == "compacted", engine._last_compression_noop_reason
            assert len(out) < len(loaded(chat.rows))
        assert Counter(text for _role, text, _ids in stored(engine))[SENT] == 1


def test_a_rotated_child_without_rows_of_its_own_goes_on_after_an_unsaved_compaction(tmp_path, summaries):
    """Two joined rows went over into the child, and its unsaved compaction ended between them, in the parent's rows. The
    list is then as long as the lineage, by accident: no row may be taken out for it, and the pass must not fail."""
    _state_db(tmp_path, [("S", None, None)])
    chat = Chat()
    with opened(tmp_path) as engine:
        engine._config.fresh_tail_count = 5
        lived(engine, chat, "before-plain")
        go_on(engine, chat, "m")
        question, answer = chat.turn("n")
        engine.ingest([*loaded(chat.rows), deepcopy(question), deepcopy(answer)])
        chat.rows += [question, chat.row("sent-n", "assistant"), answer]
        out = engine.compress(loaded(chat.rows), current_tokens=40_000, force=True)
        assert engine._last_compression_status == "compacted", engine._last_compression_noop_reason
        chat.rows = [row if row.get("message_uid") else chat.row(f"kept-{at}", row["role"], row["content"]) for at, row in enumerate(out)]
        _state_db(tmp_path, [("S", None, "compression"), ("S1", "S", None)])
        engine.on_session_start("S1", boundary_reason="compression", old_session_id="S", platform="telegram",
                                context_length=48_000, conversation_id="conv")
        engine._config.fresh_tail_count = 4
        go_on(engine, chat, "c")
        engine.compress(loaded(chat.rows), current_tokens=40_000, force=True)  # Hermes never saves this one
        assert engine._last_compression_status == "compacted", engine._last_compression_noop_reason
        assert engine._store.get_session_rows_through("S1", engine._last_compacted_store_id, 1) == []
        for name in "de":
            go_on(engine, chat, name)
            engine.compress(loaded(chat.rows), current_tokens=40_000, force=True)
            assert engine._last_compression_status == "compacted", engine._last_compression_noop_reason
        said = "\n".join(row["content"] for sid in ("S", "S1") for row in engine._store.get_session_messages(sid, limit=100_000))
        assert said.count(SENT) == said.count("sent-n" + PAD) == 1


@pytest.mark.parametrize("moment", ["before-plain", "before-final", "in-tool"])
@pytest.mark.parametrize("timed", [False, True], ids=["untimed", "timed"])
def test_a_reply_mentioning_context_summary_still_stores_its_delivery_once(tmp_path, moment, timed, mode):
    """#3927 shape 1: ordinary reply prose mentioning CONTEXT SUMMARY beside a delivery is not an LCM scaffold."""
    _state_db(tmp_path, [("S", None, None)])
    chat = Chat()
    reply_text = "Here is the CONTEXT SUMMARY you asked for." + PAD
    with opened(tmp_path) as engine:
        for name in ("a", "b"):
            turn = chat.turn(name, "read")
            engine.ingest([*loaded(chat.rows, timed=timed), *deepcopy(turn)])
            chat.rows += turn
        seen, saved = delivered(chat, moment, SENT)
        target = seen[1] if moment == "in-tool" else seen[-1]
        target["content"] = reply_text
        for row in saved:
            if row["message_uid"] == target["message_uid"]:
                row["content"] = reply_text
        engine.ingest([*loaded(chat.rows, timed=timed), *deepcopy(seen)])
        chat.rows += saved
        before = stored(engine)
        turn = chat.turn("c", "read")
        engine.ingest([*loaded(chat.rows, timed=timed), *deepcopy(turn)])
        chat.rows += turn
        new = [(row["role"], row["content"], tuple(call["id"] for call in row.get("tool_calls") or ()) or row.get("tool_call_id"))
               for row in turn]
        assert stored(engine) == [*before, ("assistant", SENT, None), *new]
        after = stored(engine)
        engine.ingest(loaded(chat.rows, timed=timed))
        assert stored(engine) == after
    with opened(tmp_path) as engine:
        turn = chat.turn("d")
        engine.ingest([*loaded(chat.rows, timed=timed), *deepcopy(turn)])
        chat.rows += turn
        assert [row for row in Counter(stored(engine)).items() if row[1] > 1] == []
        assert sum(SENT in text for text in texts(engine)) == 1
        assert sum(reply_text in text for text in texts(engine)) == 1


@pytest.mark.parametrize("kind", ["plain", "call-text", "call-empty"])
def test_deliveries_on_both_sides_then_a_late_delivery_stores_only_what_is_new(tmp_path, kind, mode):
    """#3927 shape 2: deliveries on both sides of a stored reply are stored together as one spanning row; a later
    delivery arriving before the user writes again must store only the new delivery, not the whole exchange."""
    _state_db(tmp_path, [("S", None, None)])
    chat = Chat()
    with opened(tmp_path) as engine:
        if kind == "plain":
            turn = chat.turn("t")
            engine.ingest(deepcopy(turn))
            chat.rows = [turn[0], chat.row("sent-0", "assistant", SENT), turn[1], chat.row("sent-1", "assistant")]
            first_expected = "\n".join([SENT, turn[1]["content"], "sent-1" + PAD])
        else:
            turn = chat.turn("t", "one")
            said = "I will send it." if kind == "call-text" else ""
            turn[1]["content"] = said
            engine.ingest(deepcopy(turn))
            chat.rows = [turn[0], chat.row("sent-0", "assistant", SENT), turn[1], chat.row("sent-1", "assistant")]
            first_expected = "\n".join(filter(None, [SENT, said, "sent-1" + PAD]))
        engine.ingest(loaded(chat.rows))
        assert texts(engine).count(first_expected) == 1
        for late in ("late-0", "late-1"):
            before = stored(engine)
            chat.rows.append(chat.row(late, "assistant"))
            engine.ingest(loaded(chat.rows))
            assert stored(engine) == [*before, ("assistant", late + PAD, None)]
        if kind != "plain":
            chat.rows.extend(turn[2:])
        go_on(engine, chat, "c", "read")
        assert texts(engine).count(first_expected) == 1
        assert texts(engine).count("late-0" + PAD) == 1
        assert texts(engine).count("late-1" + PAD) == 1
    with opened(tmp_path) as engine:
        before = stored(engine)
        go_on(engine, chat, "d")
        assert stored(engine) == [*before, *[(row["role"], row["content"], None) for row in chat.rows[-2:]]]
        assert sum(SENT in text for text in texts(engine)) == 1


@pytest.mark.parametrize("moment", ["before-plain", "before-final"])
def test_a_joined_plain_reply_that_keeps_its_time_stores_the_delivery_once(tmp_path, moment, mode):
    """#3927 shape 3: a stamped delivery directly before a plain reply on a host that keeps timestamps."""
    _state_db(tmp_path, [("S", None, None)])
    chat = Chat()
    with opened(tmp_path) as engine:
        seen, chat.rows = delivered(chat, moment, SENT)
        engine.ingest(deepcopy(seen))
        for name in ("c", "d"):
            turn = chat.turn(name)
            engine.ingest([*loaded(chat.rows, timed=True), *deepcopy(turn)])
            chat.rows += turn
            assert texts(engine).count(SENT) == 1
            assert sum("t-answer" in text for text in texts(engine)) == 1
            assert [row for row in Counter(stored(engine)).items() if row[1] > 1] == []
    with opened(tmp_path) as engine:
        engine.ingest(loaded(chat.rows, timed=True))
        turn = chat.turn("e")
        engine.ingest([*loaded(chat.rows, timed=True), *deepcopy(turn)])
        chat.rows += turn
        assert sum(SENT in text for text in texts(engine)) == 1
        assert sum("t-answer" in text for text in texts(engine)) == 1
        assert [row for row in Counter(stored(engine)).items() if row[1] > 1] == []


def test_a_stamped_plain_joined_row_without_uids_keeps_stamped_audit(tmp_path, monkeypatch):
    """Guardrail for #3927 shape 3: when UIDs are disabled or absent, an unstored stamped joined row before the cursor
    still falls through to stamped audit rather than being silently dropped."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "off")
    _state_db(tmp_path, [("S", None, None)])
    chat = Chat()
    with opened(tmp_path) as engine:
        seen, chat.rows = delivered(chat, "before-plain", SENT)
        engine.ingest(deepcopy(seen))
        turn = chat.turn("c")
        engine.ingest([*loaded(chat.rows, timed=True), *deepcopy(turn)])
        assert any(SENT in text for text in texts(engine))


def test_a_stamped_plain_joined_row_is_not_duplicated_when_an_earlier_change_re_audits_it(tmp_path, mode):
    """#3927 shape 3 follow-up: once the stamped joined plain reply is stored in parts, a later host edit before it
    that forces _identity_anchor_audit to revisit it must not store the joined row again."""
    _state_db(tmp_path, [("S", None, None)])
    chat = Chat()
    with opened(tmp_path) as engine:
        turn_a = chat.turn("a")
        engine.ingest(deepcopy(turn_a))
        chat.rows += turn_a
        seen, saved = delivered(chat, "before-plain", SENT)
        engine.ingest([*loaded(chat.rows, timed=True), *deepcopy(seen)])
        chat.rows += saved
        turn_c = chat.turn("c")
        engine.ingest([*loaded(chat.rows, timed=True), *deepcopy(turn_c)])
        chat.rows += turn_c
        assert texts(engine).count(SENT) == 1
        # Insert an earlier delivery ahead of the already-stored joined row so audit_from covers both.
        earlier = "earlier parcel" + PAD
        chat.rows.insert(1, chat.row("sent-early", "assistant", earlier))
        turn_d = chat.turn("d")
        engine.ingest([*loaded(chat.rows, timed=True), *deepcopy(turn_d)])
        chat.rows += turn_d
        assert texts(engine).count(earlier) == 1
        assert texts(engine).count(SENT) == 1
        assert sum("t-answer" in text for text in texts(engine)) == 1
        assert [row for row in Counter(stored(engine)).items() if row[1] > 1] == []


def test_host_uid_part_texts_covers_spanned_parts_linearly(tmp_path):
    """Spanned stored parts between two ids naming the same stored row yield [''], while unstored parts stay None."""
    _state_db(tmp_path, [("S", None, None)])
    with opened(tmp_path) as engine:
        row1 = {"store_id": 1, "content": "alpha\nbeta"}
        row2 = {"store_id": 2, "content": "inner"}
        row3 = {"store_id": 3, "content": "tail"}
        assert engine._host_uid_part_texts([[row1], [row2], [], [row1], [row3]]) == [
            ["alpha\nbeta"], [""], None, [""], ["tail"]
        ]
        many = [[row1] for _ in range(800)] + [[]]
        got = engine._host_uid_part_texts(many)
        assert got[0] == ["alpha\nbeta"]
        assert all(item == [""] for item in got[1:-1])
        assert got[-1] is None


def test_whole_row_host_rewrite_replay_wins_when_one_joined_uid_binding_is_missing(tmp_path, mode):
    """When all parts of a stamped joined plain reply are already stored but one UID binding does not match,
    whole-row timestamp+content replay still recognizes the row and avoids duplicating that part."""
    _state_db(tmp_path, [("S", None, None)])
    chat = Chat()
    with opened(tmp_path) as engine:
        q = chat.row("t-question", "user")
        a1 = chat.row("t-part-1", "assistant", "first stored part" + PAD)
        a2 = chat.row("t-part-2", "assistant", "second stored part" + PAD)
        engine.ingest([deepcopy(q), deepcopy(a1), deepcopy(a2)])
        chat.rows = [q, a1, a2]
        # Replace t-part-1's binding with a different UID so the stored row stays named (forcing plan["joined"]
        # to propose a1 as a new part) while t-part-1 itself is unbound.
        engine._store._conn.execute("UPDATE host_uid_bindings SET uid = ? WHERE uid = ?", ("t-part-1-other", "t-part-1"))
        engine._store._conn.commit()
        turn_c = chat.turn("c")
        engine.ingest([*loaded(chat.rows, timed=True), *deepcopy(turn_c)])
        chat.rows += turn_c
        assert texts(engine).count(a1["content"]) == 1
        assert texts(engine).count(a2["content"]) == 1
        assert [row for row in Counter(stored(engine)).items() if row[1] > 1] == []


def test_joined_row_read_failure_does_not_suppress_stamped_audit_fallback(tmp_path, monkeypatch):
    """If joined-row analysis raises mid-loop and falls back to None, explained_merged must not suppress stamped audit."""
    _state_db(tmp_path, [("S", None, None)])
    chat = Chat()
    with opened(tmp_path) as engine:
        seen, chat.rows = delivered(chat, "before-plain", SENT)
        engine.ingest(deepcopy(seen))
        monkeypatch.setattr(engine, "_host_uid_part_texts", lambda _parts: (_ for _ in ()).throw(RuntimeError("boom")))
        turn_c = chat.turn("c")
        engine.ingest([*loaded(chat.rows, timed=True), *deepcopy(turn_c)])
        assert any(SENT in text for text in texts(engine))


def test_a_stamped_delivery_repeating_an_unbound_old_reply_is_not_lost(tmp_path, mode):
    """#3927 review: an old reply stored without a UID must not suppress stamped audit when a later stamped
    delivery repeats the exact same text beside a plain reply."""
    _state_db(tmp_path, [("S", None, None)])
    chat = Chat()
    phrase = "Backup done."
    with opened(tmp_path) as engine:
        old_q = chat.row("old-q", "user")
        old_a = chat.row("old-a", "assistant", phrase)
        old_a.pop("message_uid")
        engine.ingest([deepcopy(old_q), deepcopy(old_a)])
        old_a["message_uid"] = "old-a"
        chat.rows = [old_q, old_a]
        seen, saved = delivered(chat, "before-plain", phrase)
        engine.ingest([*loaded(chat.rows, timed=True), *deepcopy(seen)])
        chat.rows += saved
        turn_c = chat.turn("c")
        engine.ingest([*loaded(chat.rows, timed=True), *deepcopy(turn_c)])
        assert sum(phrase in text for text in texts(engine)) >= 2
