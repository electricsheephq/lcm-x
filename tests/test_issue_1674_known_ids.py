"""#1674, default mode: after a restart the host sends the whole chat again. A message whose id is already bound to a stored
row with the same bytes is not stored again, also when the host wrote it anew with another time.

The first test is the fault. All others name what must not change: a new message is never taken for an old one, a tool
call stays with its results, and where the ids prove nothing the rows are stored exactly as with the ids switched off."""
import json
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from itertools import count

import pytest

from hermes_lcm import host_uid_emit, tools
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.reconcile import (
    _HERMES_PRUNED_TOOL_PLACEHOLDER,
    _PRESERVED_OBJECTIVE_CONTEXT_PREFIX,
    _PRESERVED_TODO_CONTEXT_PREFIX,
)
from tests.test_host_uid_shadow import _state_db
from tests.test_issue_581_582_store_complete_survival import _covered, summaries as summaries

pytestmark = pytest.mark.issue(1674)
PAD = " amber azure lilac ochre" * 12
TURNS = 8


@pytest.fixture(autouse=True)
def default_mode(monkeypatch):
    monkeypatch.delenv("LCM_HOST_MESSAGE_UID", raising=False)
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", True)


@contextmanager
def opened(path, session="S", **config):
    engine = LCMEngine(config=LCMConfig(**{**dict(
        database_path=str(path / "lcm.db"), embeddings_enabled=False, temporal_rollups_enabled=False, fresh_tail_count=8,
        leaf_chunk_tokens=1, dynamic_leaf_chunk_enabled=False, threshold_full_sweep_enabled=False, survival_fit=False), **config}),
        hermes_home=str(path))
    engine.on_session_start(session, platform="telegram", context_length=48_000, conversation_id="conv")
    try:
        yield engine
    finally:
        engine.shutdown()


def stored(engine):
    return [(*_row_key(row), row["store_id"])
            for row in engine._store.get_session_messages(engine.current_session_id, limit=100_000)]


class Chat:
    """The host's own record: rows with an id each, born with a time."""

    def __init__(self):
        self.clock, self.rows = count(1_790_000_000, 7), []

    def row(self, uid, role, text=None, **more):
        return {"role": role, "content": uid + PAD if text is None else text, "message_uid": uid,
                "timestamp": float(next(self.clock)), **more}

    def call(self, uid, call_id):
        return self.row(uid, "assistant", "", tool_calls=[
            {"id": call_id, "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": call_id})}}])

    def result(self, uid, call_id, text=None):
        return self.row(uid, "tool", text, tool_call_id=call_id, tool_name="read_file")

    def turn(self, name, *, call_id=None, texts=(None,) * 3):
        call_id = call_id or f"{name}-call"
        return [self.row(f"{name}-question", "user", texts[0]), self.call(f"{name}-ask", call_id),
                self.result(f"{name}-result", call_id, texts[1]), self.row(f"{name}-answer", "assistant", texts[2])]


def loaded(rows):
    """What the gateway sends after it built the agent anew: assistant and tool rows come without their time."""
    return [{k: deepcopy(v) for k, v in row.items() if k != "timestamp" or row["role"] == "user"} for row in rows]


def lived(path, chat, *, child=None, **config):
    """A chat whose gateway builds the agent anew at every turn. It was compacted once; one question was taken back, so a
    stored row is missing in the middle of the list; and the last turn broke off at a call: question and call are stored.
    ``child``: the host goes on in a new session after the compaction."""
    path.mkdir()
    _state_db(path, [("S", None, None)])
    for number in range(TURNS + 1):
        before = loaded(chat.rows)
        with opened(path, child if child and number > TURNS - 5 else "S", **config) as engine:
            if number == TURNS - 4:
                engine.ingest([*before, chat.row("taken-question", "user")])
                continue
            turn = (chat.turn(f"t{number}") if number < TURNS else
                    [chat.row("open-question", "user"), chat.call("open-ask", "open-call")])
            if number == TURNS - 5:
                out = engine.compress([*before, turn[0]], current_tokens=40_000, force=True)
                assert engine._last_compression_status == "compacted", engine._last_compression_noop_reason
                # The host saves the list: a row keeps its id, the plugin's own summary too. One without gets a new one.
                before = [row if row.get("message_uid") else chat.row(f"head-{at}", row["role"], row["content"])
                          for at, row in enumerate(out)][:-1]
                if child:
                    _state_db(path, [("S", None, "compression"), (child, "S", None)])
                engine.on_session_start(child or "S", boundary_reason="compression", old_session_id="S",
                                        platform="telegram", context_length=48_000, conversation_id="conv")
            engine.ingest([*deepcopy(before), *deepcopy(turn)])
            chat.rows = [*before, *turn]
    with opened(path, child or "S", **config) as engine:
        return stored(engine)


def started(path, rows, session="S", **config):
    """A cold start that receives ``rows``; returns what it stored."""
    with opened(path, session, **config) as engine:
        before = len(stored(engine))
        engine.ingest(deepcopy(rows))
        return stored(engine)[before:]


def _row_key(row):
    calls = row.get("tool_calls")
    call_id = tuple(call["id"] for call in calls) if calls else row.get("tool_call_id")
    return row["role"], row["content"], call_id


def keys(rows):
    return [_row_key(row) for row in rows]


def compare(path, build, monkeypatch, **config):
    """The same chat in the default mode and with the ids off: what each cold start stored."""
    out = {}
    for mode in ("default", "off"):
        if mode == "off":
            monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "off")
        chat = Chat()
        lived(path / mode, chat, **config)
        out[mode] = [row[:3] for row in build(path / mode, chat)]
    return out["default"], out["off"]


def history(chat):
    return chat.rows[:-2]  # without the turn that broke off


def open_call_dropped(chat):
    return loaded(chat.rows[:-1])  # the host takes the unanswered call out


def question_taken_back(chat):
    return loaded(history(chat))


def new_times(chat):
    later = [dict(row, timestamp=1_795_000_000.0) for row in history(chat)]  # one time for all: the commit of a compaction
    return later


def one_row_edited(chat):
    rows = loaded(history(chat))
    rows[6]["content"] = "cleared"
    return rows


@pytest.mark.parametrize("sent", [open_call_dropped, question_taken_back, new_times])
def test_known_rows_are_not_stored_again(tmp_path, summaries, sent):
    chat, path = Chat(), tmp_path / "chat"
    lived(path, chat)
    rows = sent(chat)
    for number in range(5):  # five cold starts, each with one more question
        new = chat.row(f"after-{number}", "user")
        rows = [*rows, new]
        assert [row[:3] for row in started(path, rows)] == keys([new])


@pytest.mark.parametrize("name,texts", [
    ("same texts", ("t2-question" + PAD, "t2-result" + PAD, "t2-answer" + PAD)),
    ("the last turn's texts", (f"t{TURNS - 1}-question" + PAD, f"t{TURNS - 1}-result" + PAD, f"t{TURNS - 1}-answer" + PAD)),
])
@pytest.mark.parametrize("call_id", ["fresh-call", "t2-call", f"t{TURNS - 1}-call"])
@pytest.mark.parametrize("timed", [True, False])
def test_new_turn_with_old_texts_is_stored_whole(tmp_path, name, texts, call_id, timed):
    chat, path = Chat(), tmp_path / "chat"
    lived(path, chat)
    turn = chat.turn("new", call_id=call_id, texts=texts)
    rows = [*question_taken_back(chat), *(turn if timed else loaded(turn))]
    assert [row[:3] for row in started(path, rows)] == keys(turn)


def test_edited_row_is_stored_and_the_old_text_stays(tmp_path):
    chat, path = Chat(), tmp_path / "chat"
    first = lived(path, chat)
    rows = one_row_edited(chat)
    added = started(path, rows)
    group = keys(rows[5:7])  # the result and its call stay together
    assert [row[:3] for row in added] == group
    assert started(path, rows) == []
    with opened(path) as engine:
        assert stored(engine)[:len(first)] == first


def test_result_of_the_open_call_is_stored_next_to_its_call(tmp_path):
    chat, path = Chat(), tmp_path / "chat"
    lived(path, chat)
    result, after = chat.result("late-result", "open-call", "interrupted"), chat.row("after", "user")
    added = [row[:3] for row in started(path, [*loaded([*chat.rows, result]), after])]
    assert added in (keys([result, after]), keys([chat.rows[-1], result, after]))


@pytest.mark.parametrize("changed", [None, 0, 1, 2])
def test_a_call_with_three_results_stays_whole(tmp_path, changed):
    """The turn before the break has one call with three results. The host later shortens one of them: the whole group
    is stored again, never a part. Unchanged, nothing is."""
    chat, path = Chat(), tmp_path / "chat"
    lived(path, chat)
    ids = [f"three-{at}" for at in range(3)]
    ask = chat.row("three-ask", "assistant", "", tool_calls=[
        {"id": one, "type": "function", "function": {"name": "read_file", "arguments": "{}"}} for one in ids])
    group = [ask, *(chat.result(f"three-result-{at}", one) for at, one in enumerate(ids))]
    rows = [*question_taken_back(chat), chat.row("three-question", "user"), *group, chat.row("three-answer", "assistant")]
    started(path, rows)
    started(path, [*loaded(rows), chat.row("taken-again", "user")])  # one more question that is taken back
    rows = loaded(rows)
    if changed is not None:
        rows[-4 + changed]["content"] = "cleared"
    new = chat.row("after", "user")
    expected = keys([*(rows[-5:-1] if changed is not None else []), new])
    assert [row[:3] for row in started(path, [*rows, new])] == expected


def test_the_same_message_twice_in_one_list(tmp_path):
    """The host shows one message twice: the new question is stored, and at most one copy."""
    chat, path = Chat(), tmp_path / "chat"
    lived(path, chat)
    rows = question_taken_back(chat)
    twice = [*rows, deepcopy(rows[-1]), chat.row("after", "user")]  # the same id and text a second time
    with opened(path) as engine:
        before = len(stored(engine))
        engine.ingest(deepcopy(twice))
        added = [row[:3] for row in stored(engine)[before:]]
    assert added[-1:] == keys(twice[-1:]) and len(added) <= 2


def test_old_rows_without_an_id_are_stored_again_once(tmp_path):
    chat, path = Chat(), tmp_path / "chat"
    lived(path, chat)
    rows = [{k: v for k, v in row.items() if k != "message_uid"} if at < 8 else row
            for at, row in enumerate(question_taken_back(chat))]
    first = [row[:3] for row in started(path, rows)]
    assert all(key in keys(rows[:8]) for key in first)
    assert [started(path, rows) for _ in range(3)] == [[], [], []]


def test_stored_rows_without_a_binding_are_stored_again_once(tmp_path):
    """Rows from a version that recorded no ids, or a crash between a row and its id."""
    chat, path = Chat(), tmp_path / "chat"
    lived(path, chat)
    with opened(path) as engine:
        engine._store._conn.execute("DELETE FROM host_uid_bindings WHERE store_id <= (SELECT max(store_id) - 6 FROM messages)")
        engine._store._conn.commit()
    rows = question_taken_back(chat)
    first = [row[:3] for row in started(path, rows)]
    assert len(first) == len(set(first)) and all(key in keys(rows) for key in first)
    assert [started(path, rows) for _ in range(4)] == [[]] * 4


def test_in_a_child_session(tmp_path):
    """The compaction ended the session and the host went on in a new one: nothing twice, nothing missing in the two."""
    chat, path = Chat(), tmp_path / "chat"
    lived(path, chat, child="S2")
    rows = question_taken_back(chat)
    for number in range(5):
        new = chat.row(f"after-{number}", "user")
        rows = [*rows, new]
        assert [row[:3] for row in started(path, rows, "S2")] == keys([new])
    with opened(path) as engine:
        parent = {row[:2] for row in stored(engine)}
    with opened(path, "S2") as engine:
        held = parent | {row[:2] for row in stored(engine)}
    assert {key[:2] for key in keys(rows[1:])} <= held  # the first row is the plugin's own summary


def no_id_known(path, chat):
    rows = question_taken_back(chat)
    return started(path, [dict(row, message_uid=f"again-{at}") for at, row in enumerate(rows)])


def restored_in_another_folder(path, chat):
    other = path.parent / (path.name + "-restored")
    other.mkdir()
    _state_db(other, [("S", None, None)])
    (other / "lcm.db").write_bytes((path / "lcm.db").read_bytes())
    return started(other, question_taken_back(chat))


def another_conversation(path, chat):
    _state_db(path, [("other", None, None)])
    return started(path, question_taken_back(chat), session="other")


def a_child_without_the_handover(path, chat):
    """The host went on in a child session while the plugin was down: no proof names the parent's rows as carried."""
    _state_db(path, [("S", None, "compression"), ("S2", "S", None)])
    return started(path, question_taken_back(chat), "S2")


def two_messages_in_one_row(path, chat):
    rows = question_taken_back(chat)
    both = dict(rows[-4], content=rows[-4]["content"] + "\n\n" + "and one more", _absorbed_message_uids=["gone"])
    return started(path, [*rows[:-4], both, *rows[-3:]])


@pytest.mark.parametrize("build", [no_id_known, restored_in_another_folder, another_conversation,
                                   a_child_without_the_handover])
def test_without_a_known_id_nothing_changes(tmp_path, monkeypatch, build):
    default, off = compare(tmp_path, build, monkeypatch)
    assert default == off and default


def test_a_row_the_host_merged_is_a_new_text(tmp_path, monkeypatch):
    default, off = compare(tmp_path, two_messages_in_one_row, monkeypatch)
    merged = [key for key in off if key[1] and key[1].endswith("and one more")]
    assert len(merged) == 1 and merged[0] in default


def test_ignore_patterns_keep_todays_result(tmp_path, monkeypatch):
    default, off = compare(tmp_path, lambda path, chat: started(path, question_taken_back(chat), ignore_message_patterns=["t3-q"]),
                           monkeypatch, ignore_message_patterns=["t3-q"])
    assert default == off and default


def test_a_read_error_of_the_own_ids_stores_as_before(tmp_path, monkeypatch):
    """It comes before the other look-ups, so nothing is counted as an error and every row is stored."""
    look = LCMEngine._host_uid_known_rows

    def build(path, chat):
        def without_own_ids(engine, *args):
            read = engine._store.host_uid_bindings_for

            def fault(lineage, uids, kinds=("canonical", "version")):
                if kinds == ("engine",):
                    raise OSError("read error")
                return read(lineage, uids, kinds)

            with monkeypatch.context() as patch:
                patch.setattr(engine._store, "host_uid_bindings_for", fault)
                return look(engine, *args)

        with monkeypatch.context() as patch:
            patch.setattr(LCMEngine, "_host_uid_known_rows", without_own_ids)
            added = started(path, question_taken_back(chat))
        with opened(path) as engine:
            assert not (engine._store.read_metadata_json("host_uid:counters") or {}).get("errors")
        return added

    default, off = compare(tmp_path, build, monkeypatch)
    assert default == off and default


@pytest.mark.parametrize("fault", ["_host_uid_resolve", "_host_uid_lineage_key"])
def test_a_fault_in_the_lookup_stores_as_before(tmp_path, monkeypatch, fault):
    def build(path, chat):
        with monkeypatch.context() as patch:
            patch.setattr(LCMEngine, fault, lambda *args, **kwargs: 1 / 0)
            return started(path, question_taken_back(chat))

    default, off = compare(tmp_path, build, monkeypatch)
    assert default == off and default


def test_compactions_after_the_restart(tmp_path, summaries):
    """A control (main passes it too): the compactions after such a start go on, and every message is shown or covered by
    a summary, only once."""
    chat, path = Chat(), tmp_path / "chat"
    lived(path, chat)
    rows, sent = question_taken_back(chat), []
    for number in range(8):  # each turn begins with an agent built anew
        turn = chat.turn(f"later-{number}")
        rows, sent = [*loaded(rows), *turn], [*sent, *turn]
        with opened(path, fresh_tail_count=4, leaf_chunk_tokens=200) as engine:
            out = engine.compress(deepcopy(rows), current_tokens=40_000, force=True)
            assert engine._last_compression_status == "compacted", engine._last_compression_noop_reason
            rows = [row if row.get("message_uid") else chat.row(f"later-head-{number}-{at}", row["role"], row["content"])
                    for at, row in enumerate(out)]
            covered, held = _covered(engine), stored(engine)
    shown = [row["content"] for row in rows]
    for text in {row["content"] for row in [*question_taken_back(chat)[1:], *sent] if row["content"]}:
        twins = [sid for _, content, _, sid in held if content == text]
        assert sum(sid in covered for sid in twins) + shown.count(text) == 1, text[:20]


# The plugin's own summary block. Its id was given out by the plugin and is bound to no stored message.

def _start_after_a_lost_compaction(path, change=None, **config):
    """A second compaction is finished and saved in the store, but the process ends before the host takes the list. The
    next start sends the list from before it, with the older block in front, and one new turn. ``change`` edits that list.
    Returns the block, what this start stored, and the turn."""
    chat = Chat()
    lived(path, chat, **config)
    chat.rows = chat.rows[:-2]  # without the turn that broke off at a call
    for name in ("more", "and-more"):
        chat.rows += chat.turn(name)
    with opened(path, **config) as engine:
        engine.ingest(loaded(chat.rows))
        engine.compress(loaded(chat.rows), current_tokens=40_000, force=True)
        assert engine._last_compression_status == "compacted", engine._last_compression_noop_reason
    rows, turn = loaded(chat.rows), chat.turn("new")
    assert rows[0]["content"].startswith("[Recent Summary (d0, node 1)]")
    if change:
        change(rows)
    return rows[0], started(path, [*rows, *turn], **config), turn


def test_own_older_summary_is_not_stored(tmp_path, summaries):
    _, got, turn = _start_after_a_lost_compaction(tmp_path / "home")
    assert [row[1] for row in got] == [row["content"] for row in turn]


def test_own_summary_as_an_assistant_message_is_stored_as_before(tmp_path, summaries):
    """Without a stored row behind it, an assistant message at the front would stop every later compaction (#3425)."""
    def as_assistant(rows):
        rows[0]["role"] = "assistant"

    block, got, turn = _start_after_a_lost_compaction(tmp_path / "home", as_assistant)
    assert [row[1] for row in got] == [block["content"], *(row["content"] for row in turn)]


def test_a_changed_summary_is_stored_as_before(tmp_path, summaries):
    """Only the exact block is the plugin's own. One that somebody changed is text that the store does not have."""
    def edited(rows):
        rows[0]["content"] += " and one word more"

    block, got, _ = _start_after_a_lost_compaction(tmp_path / "home", edited)
    assert [row[1] for row in got].count(block["content"]) == 1


def test_own_older_summary_is_stored_as_before_where_patterns_decide(tmp_path, summaries):
    block, got, turn = _start_after_a_lost_compaction(tmp_path / "home", ignore_message_patterns=["a pattern that no text has"])
    assert [row[1] for row in got].count(block["content"]) == 1


@pytest.mark.parametrize("told", [True, False], ids=["with-the-absorbed-id", "without"])
def test_a_quote_of_the_summary_that_the_host_joined_to_it_is_stored(tmp_path, summaries, told):
    """The user quotes the summary behind a rule, as the summaries of one block are separated. All of it is summary text."""
    def joined(rows):
        rows[0]["content"] += "\n\n---\n\n" + rows[0]["content"]
        if told:
            rows[0]["_absorbed_message_uids"] = ["the-quote"]

    block, got, _ = _start_after_a_lost_compaction(tmp_path / "home", joined)
    assert [row[1] for row in got].count(block["content"]) == 1


def test_what_the_own_block_is(tmp_path, summaries):
    """The rule by itself, for a block of two summaries: a host row joined to it, a word more and another role end it."""
    first, _, _ = _start_after_a_lost_compaction(tmp_path / "home")
    two = {**first, "content": first["content"] + "\n\n---\n\n" + first["content"].replace("node 1)", "node 2)")}
    with opened(tmp_path / "home") as engine:
        assert engine._host_uid_own_block(first) and engine._host_uid_own_block(two)
        for other in ({"_absorbed_message_uids": ["a-quote"]}, {"content": two["content"] + " more"}, {"role": "assistant"}):
            assert not engine._host_uid_own_block({**two, **other})


def test_a_user_who_pastes_the_summary_is_stored(tmp_path, summaries):
    chat = Chat()
    lived(tmp_path / "home", chat)
    pasted = chat.row("pasted", "user", chat.rows[0]["content"])
    got = started(tmp_path / "home", [*loaded(chat.rows), pasted, chat.row("pasted-answer", "assistant")])
    assert [row[1] for row in got].count(pasted["content"]) == 1


@pytest.mark.parametrize("front", ["", _PRESERVED_OBJECTIVE_CONTEXT_PREFIX + "\nthe old goal\n\n---\n\n"], ids=["summary", "goal"])
def test_the_users_text_behind_the_summary_is_stored(tmp_path, summaries, front):
    """Nothing but the block is left, and the user writes: two user rows follow each other, and the host joins them. The
    joined row has the block's id. The user's words exist nowhere else."""
    chat = Chat()
    lived(tmp_path / "home", chat)
    words = chat.row("own-words", "user", "the user's own words")
    joined = {**deepcopy(chat.rows[0]), "content": front + chat.rows[0]["content"] + "\n\n" + words["content"],
              "timestamp": words["timestamp"], "_absorbed_message_uids": ["own-words"]}
    got = started(tmp_path / "home", [joined, chat.row("own-answer", "assistant")])
    assert any(words["content"] in row[1] for row in got)


def _with_store_ids(rows, first_id):
    return [(*key, store_id) for store_id, key in enumerate(keys(rows), first_id)]


@pytest.mark.parametrize("known_id", [True, False], ids=["known-id", "unknown-id"])
def test_pruned_tool_placeholder_keeps_expandable_original(tmp_path, summaries, known_id):
    chat, path = Chat(), tmp_path / "chat"
    before = lived(path, chat)
    rows = question_taken_back(chat)
    result_at = next(i for i, row in enumerate(rows) if row.get("tool_call_id") == "t6-call")
    call, result = rows[result_at - 1:result_at + 1]
    original_id = next(sid for role, content, call_id, sid in before
                       if (role, content, call_id) == keys([result])[0])
    rows[result_at] = dict(result, content=_HERMES_PRUNED_TOOL_PLACEHOLDER)
    if not known_id:
        # With no usable bindings in the replay, legacy placeholder recognition still applies.
        rows = [dict(row, message_uid=f"unknown-{at}") for at, row in enumerate(rows)]
    rows.append(chat.row("next-question", "user"))
    with opened(path) as engine:
        engine.ingest(deepcopy(rows))
        after = stored(engine)
        assert after[:len(before)] == before
        original = json.loads(tools.lcm_expand({"store_id": original_id}, engine=engine))
        caller = json.loads(tools.lcm_expand({"store_id": original_id - 1}, engine=engine))
        assert (original["role"], original["content"], original["tool_call_id"], original["store_id"]) == (
            "tool", result["content"], result["tool_call_id"], original_id,
        )
        stored_call = next(row for row in engine._store.get_session_messages("S") if row["store_id"] == original_id - 1)
        assert (caller["role"], caller["content"], caller["store_id"], stored_call["tool_calls"]) == (
            "assistant", call["content"], original_id - 1, call["tool_calls"],
        )
    # Main added these same six rows in the unbound replay.
    expected = rows[-1:] if known_id else [rows[i] for i in (15, 17, 18, 19, 23, 24)]
    assert after[len(before):] == _with_store_ids(expected, before[-1][3] + 1)


@pytest.mark.parametrize("mode", ["on", "off"])
def test_on_and_off_preserve_main_storage(tmp_path, monkeypatch, summaries, mode):
    """Main (f73964fd1) adds 1/1/1 in on and 4/4/7 in off for dropped call, taken-back question and restamped summary."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    shapes = (open_call_dropped, question_taken_back, new_times)
    expected_indexes = {
        "on": [(25,), (24,), (24,)],
        "off": [(15, 19, 23, 25), (15, 19, 23, 24), (12, 15, 16, 19, 20, 23, 24)],
    }
    for shape, indexes in zip(shapes, expected_indexes[mode], strict=True):
        chat, path = Chat(), tmp_path / shape.__name__
        before = lived(path, chat)
        rows = [*shape(chat), chat.row("next-question", "user")]
        first_id = {"on": 32, "off": 33}[mode]
        assert before[-1][3] + 1 == first_id
        assert started(path, rows) == _with_store_ids([rows[i] for i in indexes], first_id)
        with opened(path) as engine:
            assert stored(engine)[:len(before)] == before


TASKS = _PRESERVED_TODO_CONTEXT_PREFIX + "\n- [ ] 1. check the logs (pending)"
WORDS = "please keep these words"


@pytest.mark.parametrize("tasks", [TASKS, TASKS + "\n[End of preserved task list]"], ids=["open", "closed"])
def test_the_hosts_task_list_is_no_new_message(tmp_path, summaries, tasks):
    """Hermes joins its own list to the last user message. Without that list the message is the stored one (#516)."""
    chat, path = Chat(), tmp_path / "chat"
    lived(path, chat)
    rows = [dict(row, timestamp=1_795_000_000.0) for row in open_call_dropped(chat)]
    rows[-1]["content"] += "\n\n" + tasks
    assert started(path, rows) == []


@pytest.mark.parametrize("behind", [
    f"{TASKS}\n\n{WORDS}", f"{TASKS}\n{WORDS}", f"{TASKS}\n[End of preserved task list]\n\n{WORDS}",
    TASKS.replace("\n", f" {WORDS}\n", 1), TASKS.replace(" (pending)", f"\n\n{WORDS}"), f"{TASKS}\n\n{WORDS}\n\n{TASKS}",
    TASKS + "\n\n[Skills pruned during compression — reload before acting on these tasks]\n" + WORDS, WORDS,
], ids=["behind", "next-line", "behind-the-closed-list", "header-line", "entry-without-status", "between-two", "notice", "no-list"])
def test_words_around_the_task_list_are_stored(tmp_path, summaries, behind):
    """The replay identity counts some of these forms as list text. A row that stays out of the store needs more."""
    chat, path = Chat(), tmp_path / "chat"
    lived(path, chat)
    rows = [dict(row, timestamp=1_795_000_000.0) for row in open_call_dropped(chat)]
    rows[-1]["content"] += "\n\n" + behind
    assert [row[1] for row in started(path, rows)] == [rows[-1]["content"]]


@pytest.mark.parametrize("changed, stored_again", [(None, []), ("argument", [1, 2]), ("result", [1, 2]), ("answer", [3])])
def test_a_difference_the_replay_identity_does_not_see(tmp_path, changed, stored_again):
    """It reads the JSON text in an argument, so a space there is nothing to it, and it leaves out the host's list in
    every row, although only a user message gets one. Behind a new message the known turn needs the same words."""
    chat, path = Chat(), tmp_path / "chat"
    path.mkdir()
    _state_db(path, [("S", None, None)])
    turn = chat.turn("write")

    def writes(text):
        turn[1]["tool_calls"][0]["function"]["arguments"] = json.dumps({"path": "a.json", "content": text})
        return loaded(turn)

    assert len(started(path, writes('{"x":1}'))) == 4
    sent = writes('{"x": 1}' if changed == "argument" else '{"x":1}')
    if changed in ("result", "answer"):
        sent[{"result": 2, "answer": 3}[changed]]["content"] += "\n\n" + TASKS
    new = chat.row("new", "user")
    assert [row[:3] for row in started(path, [new, *sent])] == keys([new, *(sent[at] for at in stored_again)])


@pytest.mark.parametrize("stored_as, sent_as", [
    ('{"value": 0.123456789012345678901}', '{"value": 0.123456789012345678902}'), ('{"value": 1.5}', '{"value": "1.5"}'),
    ('{"value": 1}', '{"value": true}'), ("not JSON", "not JSON, either")])
@pytest.mark.parametrize("flat", [False, True], ids=["function", "flat"])
def test_the_arguments_of_a_call_are_compared_exactly(tmp_path, stored_as, sent_as, flat):
    def calls(arguments):
        function = {"name": "write", "arguments": arguments}
        return [{"id": "a-call", "type": "function", **(function if flat else {"function": function})}]

    with opened(tmp_path) as engine:
        for sent, same in ((stored_as, True), (sent_as, False)):
            assert engine._host_uid_says_the_same({"role": "assistant", "content": "", "tool_calls": calls(sent)}, {
                "role": "assistant", "content": "", "tool_calls": calls(stored_as), "store_id": 1}) is same


@pytest.mark.parametrize("other", [{"role": "assistant"}, {"tool_call_id": "another-call"}, {"content": "another text"}, {}])
def test_literally_the_same(tmp_path, other):
    """The rule by itself: whatever finds the stored row, each of these differences keeps the new one."""
    row = {"role": "tool", "content": "the result", "tool_call_id": "a-call"}
    with opened(tmp_path) as engine:
        assert engine._host_uid_says_the_same({**row, **other}, {**row, "store_id": 1}) is (not other)


def test_the_hosts_own_rewrite_is_no_new_message(tmp_path):
    """Hermes takes the line break off the end of a prompt after the prompt is stored with it (#498)."""
    chat, path = Chat(), tmp_path / "chat"
    path.mkdir()
    _state_db(path, [("S", None, None)])
    turn = chat.turn("asked", texts=("a question\n", None, None))
    with opened(path) as engine:
        engine.ingest(turn[:1])
        turn[0]["content"] = "a question"
        engine.ingest(turn)
        assert [row[1] for row in stored(engine)][0] == "a question\n"
    new = chat.row("new", "user")
    assert [row[:3] for row in started(path, [new, *loaded(turn)])] == keys([new])


def test_a_rewrite_that_brings_new_words_is_stored(tmp_path):
    """Here the engine itself records the prompt with the host's list and the words behind it as a mere rewrite."""
    chat, path = Chat(), tmp_path / "chat"
    path.mkdir()
    _state_db(path, [("S", None, None)])
    turn = chat.turn("asked", texts=("a question\n", None, None))
    with opened(path) as engine:
        engine.ingest(turn[:1])
        turn[0]["content"] = "a question\n\n" + TASKS + "\nand words that no other row holds"
        engine.ingest(turn)
        row = engine._store.get_session_messages("S")[0]
        assert row["content"] == "a question\n" and engine._host_rewrite_override_content(row) == turn[0]["content"]
    new = chat.row("new", "user")
    again = [dict(row, timestamp=1_795_000_000.0) for row in loaded(turn)]
    assert [row[:3] for row in started(path, [new, *again])] == keys([new, again[0]])


def test_a_late_result_behind_a_new_message_brings_its_call(tmp_path):
    """Alone the result would stand behind the new message, away from its call."""
    chat, path = Chat(), tmp_path / "chat"
    lived(path, chat)
    rows = loaded(chat.rows)
    rows.insert(3, chat.row("new-before", "user"))
    late = chat.result("late", "open-call")
    assert [row[:3] for row in started(path, [*rows, late])] == keys([rows[3], rows[-1], late])


def test_a_result_one_list_later_still_stands_next_to_its_call(tmp_path):
    """The new message comes in one list, the open call's result in the next: the call goes in with the message."""
    chat, path = Chat(), tmp_path / "chat"
    lived(path, chat)
    rows = loaded(chat.rows)
    rows.insert(3, chat.row("new-before", "user"))
    assert [row[:3] for row in started(path, rows)] == keys([rows[3], rows[-1]])
    late = chat.result("late", "open-call")
    assert [row[:3] for row in started(path, [*rows, late])] == keys([late])
    with opened(path) as engine:
        assert [row[:3] for row in stored(engine)[-3:]] == keys([rows[3], rows[-1], late])


@pytest.mark.parametrize("follow_up, kept", [("a follow-up", "a follow-up"), ("a question", "a question\n\na question")],
                         ids=["new-words", "the-same-words-again"])
def test_a_late_result_behind_a_joined_follow_up_brings_its_call(tmp_path, follow_up, kept):
    """The host joined the next message to the stored question. What is stored of it counts as a new message."""
    chat, path = Chat(), tmp_path / "chat"
    path.mkdir()
    _state_db(path, [("S", None, None)])
    turn = loaded(chat.turn("asked", texts=("a question", None, None)))
    assert len(started(path, turn[:2])) == 2
    turn[0]["content"] += "\n\n" + follow_up
    assert [row[:3] for row in started(path, turn[:3])] == [("user", kept, None), *keys(turn[1:3])]


def _in_hermes_file(path, text):
    """Hermes keeps a very large result in a file of its own and sends a pointer to it."""
    file = path / "cache" / "spillover" / "read-call.txt"
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(text, encoding="utf-8")
    return (f"<persisted-output>\nThis tool result was too large ({len(text):,} characters, 40.0 KB).\n"
            f"Full output saved to: {file}\n\nPreview (first 200 chars):\n{text[:200]}\n...\n</persisted-output>")


LARGE = "".join(f"line {number} of the file\n" for number in range(2_000))


@pytest.mark.parametrize("pointer", [False, True], ids=["whole-text", "hermes-own-file"])
@pytest.mark.parametrize("changed", [False, True], ids=["same", "changed"])
def test_a_large_result_that_is_stored_in_a_file(tmp_path, pointer, changed):
    """The stored row only points to the text. Hermes sends the text, or its own pointer to a file with it."""
    chat, path = Chat(), tmp_path / "chat"
    path.mkdir()
    _state_db(path, [("S", None, None)])
    turn = loaded(chat.turn("read"))
    turn[2]["content"] = _in_hermes_file(path, LARGE) if pointer else LARGE
    first = started(path, turn)
    assert len(first) == 4 and first[2][1].startswith("[Externalized tool output") and len(first[2][1]) < 1_000
    if changed:
        text = LARGE.replace("line 3 ", "line three ")
        turn[2]["content"] = _in_hermes_file(path, text) if pointer else text
    new = chat.row("new", "user")
    assert [row[0] for row in started(path, [new, *turn])] == ["user", *(["assistant", "tool"] if changed else [])]


@pytest.mark.parametrize("quoted_by", ["the-stored-row", "a-stored-row-that-is-nothing-else", "the-new-file"])
def test_a_quoted_reference_to_a_file_proves_nothing(tmp_path, quoted_by):
    """An agent can read a log that names a file of ours. Only a row that is nothing but the reference of its own call
    stands for the text in that file."""
    chat, path = Chat(), tmp_path / "chat"
    path.mkdir()
    _state_db(path, [("S", None, None)])
    same_id = "other-call" if quoted_by == "the-stored-row" else None  # some providers use one call id again and again
    other, turn = loaded(chat.turn("other")), loaded(chat.turn("read", call_id=same_id))
    other[2]["content"] = turn[2]["content"] = LARGE
    reference = started(path, other)[2][1]
    assert reference.startswith("[Externalized tool output")
    if quoted_by != "the-new-file":
        turn[2]["content"] = f"the log mentions {reference} at the end" if quoted_by == "the-stored-row" else reference
        assert [row[1] for row in started(path, [*other, *turn])][2] == turn[2]["content"]
        turn[2]["content"] = LARGE
    else:
        own = [row[1] for row in started(path, [*other, *turn])][2]
        assert own.startswith("[Externalized tool output") and own != reference
        turn[2]["content"] = _in_hermes_file(path, f"the log mentions {own}\nand a new line\n" + LARGE)
    new = chat.row("new", "user")
    assert [row[0] for row in started(path, [new, *turn])] == ["user", "assistant", "tool"]


def test_a_late_result_in_a_child_session_brings_its_call(tmp_path, summaries):
    """The parent's newest row is the unanswered call. The host goes on in a child session and sends both."""
    chat, path = Chat(), tmp_path / "chat"
    path.mkdir()
    _state_db(path, [("S", None, None)])
    rows = [row for number in range(6) for row in chat.turn(f"t{number}")]
    rows += [chat.row("open-question", "user"), chat.call("open-ask", "open-call")]
    with opened(path) as engine:
        engine.ingest(deepcopy(rows))
        out = engine.compress(deepcopy(rows), current_tokens=40_000, force=True)
        assert [row["role"] for row in out[-2:]] == ["assistant", "tool"]
        _state_db(path, [("S", None, "compression"), ("S2", "S", None)])
        engine.on_session_start("S2", boundary_reason="compression", old_session_id="S", platform="telegram",
                                context_length=48_000, conversation_id="conv")
        engine.ingest([dict(row, timestamp=1_795_000_000.0, message_uid=row.get("message_uid") or f"host-{at}")
                       for at, row in enumerate(out)])
        assert [row[2] for row in stored(engine)] == [("open-call",), "open-call"]


@pytest.mark.parametrize("with_ids", [True, False], ids=["with-ids", "without-ids"])
def test_pruned_result_at_second_session_end(tmp_path, with_ids):
    """#2781's warm and cold second session ends each receive seven host messages."""
    outcomes, expected = {}, {}
    for restart in (False, True):
        path = tmp_path / ("cold" if restart else "warm")
        path.mkdir()
        _state_db(path, [("S", None, None)])
        chat = Chat()
        rows = chat.turn("initial")[:3]
        rows[2].pop("timestamp")
        original = deepcopy(rows)

        def view():
            return deepcopy(rows) if with_ids else [{k: v for k, v in row.items() if k != "message_uid"} for row in rows]

        def second_end(engine):
            held = stored(engine)
            rows[0]["timestamp"] += 100
            rows[2]["content"] = _HERMES_PRUNED_TOOL_PLACEHOLDER
            for name in ("next", "last"):
                rows.extend([chat.row(f"{name}-question", "user"), chat.row(f"{name}-answer", "assistant")])
            engine.on_session_end("S", view())
            after = stored(engine)
            assert after[:len(held)] == held
            return after

        with opened(path) as engine:
            engine.ingest(view())
            assert stored(engine) == _with_store_ids(rows, 1)
            rows[0]["timestamp"] += 100
            engine.on_session_end("S", view())
            if not restart:
                outcomes[restart] = second_end(engine)
        if restart:
            with opened(path) as engine:
                outcomes[restart] = second_end(engine)
        if with_ids:
            expected[restart] = _with_store_ids([*original, *rows[3:]], 1)
        else:
            # Main stores the two re-stamped questions, the placeholder, and an extra call on cold end.
            extra_call = [original[1]] if restart else []
            expected[restart] = _with_store_ids(
                [*original, original[0], original[0], *extra_call, rows[2], *rows[3:]], 1,
            )
    assert [len(outcomes[restart]) for restart in (False, True)] == ([7, 7] if with_ids else [10, 11])
    assert outcomes == expected


def test_legacy_copy_set_stops_growing_at_cold_starts(tmp_path):
    """#2886: an old store has doubled replies and results without usable bindings."""
    chat, path = Chat(), tmp_path / "chat"
    path.mkdir()
    _state_db(path, [("S", None, None)])
    rows = chat.turn("old")
    copies = loaded(rows[1:])
    hidden = chat.row("taken-back", "user")
    with opened(path) as engine:
        for row in [*rows, *copies, hidden]:
            engine._store.append("S", row, conversation_id="conv")
        before = stored(engine)
        assert before == _with_store_ids([*rows, *copies, hidden], 1)
    rows[2].pop("tool_name")
    deltas = []
    for number in range(5):
        turn = [chat.row(f"new-{number}-question", "user"), chat.row(f"new-{number}-answer", "assistant")]
        rows = [*rows, *turn]
        added = started(path, loaded(rows))
        deltas.append(added)
    assert [len(added) - 2 for added in deltas] == [3, 0, 0, 0, 0]
    expected = [*copies, *rows[4:]]
    assert [row for added in deltas for row in added] == _with_store_ids(expected, before[-1][3] + 1)
    with opened(path) as engine:
        assert stored(engine)[:len(before)] == before


def test_next_turn_compacts_and_restarts_after_omitted_rows(tmp_path, summaries):
    chat, path = Chat(), tmp_path / "chat"
    before = lived(path, chat)
    rows = question_taken_back(chat)
    config = dict(fresh_tail_count=4, leaf_chunk_tokens=200, threshold_full_sweep_enabled=True, context_threshold=0.1)
    turn = chat.turn("next")
    with opened(path, **config) as engine:
        engine.ingest(deepcopy(rows))
        assert stored(engine) == before
        rows += turn
        engine.ingest(deepcopy(rows))
        held = stored(engine)
        assert held == [*before, *_with_store_ids(turn, before[-1][3] + 1)]
        compacted = engine.compress(deepcopy(rows), current_tokens=40_000, force=True)
        assert engine._last_compression_status == "compacted", engine._last_compression_noop_reason
        assert stored(engine) == held
        covered = Counter(_covered(engine))
        assert covered == Counter(row[3] for row in held[:-len(turn)])
        assert keys(compacted[-len(turn):]) == keys(turn)
    assert started(path, loaded(compacted), **config) == []
    with opened(path) as engine:
        assert stored(engine) == held
