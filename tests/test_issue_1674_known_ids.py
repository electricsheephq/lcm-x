"""#1674, default mode: after a restart the host sends the whole chat again. A message whose id is already bound to a stored
row with the same bytes is not stored again, also when the host wrote it anew with another time.

The first test is the fault. All others name what must not change: a new message is never taken for an old one, a tool
call stays with its results, and where the ids prove nothing the rows are stored exactly as with the ids switched off."""
import json
from contextlib import contextmanager
from copy import deepcopy
from itertools import count

import pytest

from hermes_lcm import host_uid_emit
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.reconcile import _PRESERVED_OBJECTIVE_CONTEXT_PREFIX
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
    return [(row["role"], row["content"], row.get("tool_call_id"), row["store_id"])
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


def keys(rows):
    return [(row["role"], row["content"], row.get("tool_call_id")) for row in rows]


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

def _start_after_a_lost_compaction(path, change=None):
    """A second compaction is finished and saved in the store, but the process ends before the host takes the list. The
    next start sends the list from before it, with the older block in front, and one new turn. ``change`` edits that list.
    Returns the block, what this start stored, and the turn."""
    chat = Chat()
    lived(path, chat)
    chat.rows = chat.rows[:-2]  # without the turn that broke off at a call
    for name in ("more", "and-more"):
        chat.rows += chat.turn(name)
    with opened(path) as engine:
        engine.ingest(loaded(chat.rows))
        engine.compress(loaded(chat.rows), current_tokens=40_000, force=True)
        assert engine._last_compression_status == "compacted", engine._last_compression_noop_reason
    rows, turn = loaded(chat.rows), chat.turn("new")
    assert rows[0]["content"].startswith("[Recent Summary (d0, node 1)]")
    if change:
        change(rows)
    return rows[0], started(path, [*rows, *turn]), turn


def test_own_older_summary_is_not_stored(tmp_path, summaries):
    _, got, turn = _start_after_a_lost_compaction(tmp_path / "home")
    assert [row[1] for row in got] == [row["content"] for row in turn]


def test_a_changed_summary_is_stored_as_before(tmp_path, summaries):
    """Only the exact block is the plugin's own. One that somebody changed is text that the store does not have."""
    def edited(rows):
        rows[0]["content"] += " and one word more"

    block, got, _ = _start_after_a_lost_compaction(tmp_path / "home", edited)
    assert [row[1] for row in got].count(block["content"]) == 1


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
