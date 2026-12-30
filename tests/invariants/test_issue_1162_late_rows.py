"""#1162, #3548. A message can stand early in the list while its stored row lies behind the rows of later messages: a copy that
the host stored again, or a message that came in late. Every pass waited for that row and ended without a summary. When a pass
would stop there, it leaves the late rows out of this one summary; a later summary covers them."""

import json
from collections import Counter
from copy import deepcopy

import pytest

import hermes_lcm.engine as engine_module
import hermes_lcm.store_complete as store_complete
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.tokens import count_messages_tokens

from tests.invariants.test_issue_3548_summary_text_order import _late_row
from tests.test_host_uid_shadow import _state_db

pytestmark = pytest.mark.issue(1162)
RETAINED = "leaf would end before an unresolved retained occurrence"
SMALL = dict(context_threshold=0.001, fresh_tail_count=2, leaf_chunk_tokens=400, dynamic_leaf_chunk_max=400,
             threshold_full_sweep_enabled=False, temporal_rollups_enabled=False)


class Chat:
    """An engine, the host's list with a message id and a time on every message, and the texts that a summary read."""

    def __init__(self, path, monkeypatch, words=40, window=200_000, **settings):
        self.words, self.view, self.read, self.count = words, [], [], 0
        monkeypatch.setattr(engine_module, "summarize_with_escalation",
                            lambda **kw: (self.read.append(kw["text"]), ("Earlier turns.\nExpand for details about: turns", 1))[1])
        _state_db(path, [("S", None, None)])
        config = LCMConfig()
        config.database_path = str(path / "lcm.db")
        for key, value in settings.items():
            setattr(config, key, value)
        self.engine = LCMEngine(config=config, hermes_home=str(path))
        self.engine.on_session_start("S", platform="cli", context_length=window, conversation_id="conv")
        if settings:  # a pass then reads 12 rows ahead, so a late row lies behind what one summary can reach
            monkeypatch.setattr(store_complete, "_SCAN_LIMIT", 12)

    def message(self, role, tag, words=None, **more):
        self.count += 1
        return {"role": role, "content": f"[{tag}] " + f"{tag} " * (words or self.words), "message_uid": f"id-{self.count}",
                "timestamp": 1000.0 + self.count, **more}

    def turns(self, first, count):
        return [self.message(role, f"{role[0]}{i}") for i in range(first, first + count) for role in ("user", "assistant")]

    def tools(self, tag):
        call = {"id": f"call-{tag}", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
        return [self.message("assistant", f"c{tag}", 1, tool_calls=[call]),
                self.message("tool", f"t{tag}", tool_call_id=f"call-{tag}", tool_name="read_file")]

    def ingest(self, view):
        self.view = view
        self.engine.ingest(deepcopy(view))

    def compact(self):
        """One pass; the hold after a pass without progress only paces passes, so it counts as over."""
        engine = self.engine
        self.view = engine.compress(self.view, current_tokens=max(count_messages_tokens(self.view), engine.threshold_tokens + 1))
        engine.note_turn_complete()
        engine._clear_persisted_no_progress_hold()
        engine._no_progress_hold = None
        engine._record_retained_stop(None)
        return engine._last_compression_noop_reason

    def rows(self):
        return self.engine._store.get_session_messages("S", limit=100_000)

    def leaves(self):
        return [json.loads(ids) for (ids,) in self.engine._store.connection.execute(
            "SELECT source_ids FROM summary_nodes WHERE source_type='messages' ORDER BY node_id")]

    def row(self, tag):
        """The last stored row with this text."""
        return max(row["store_id"] for row in self.rows() if row["content"].startswith(f"[{tag}] "))


def _late(chat, *spots):
    """Put messages at these places of the list; the store takes them in now, behind everything else."""
    view = list(chat.view)
    for place, messages in spots:
        view[place:place] = messages
    chat.ingest(view)


def _go_on(chat):
    """Passes with a new turn after each, until the list is short and all rows of the start are in a summary. None stops at
    a waiting row, none pays for nothing."""
    start = len(chat.rows())
    for number in range(40):
        read, leaves = len(chat.read), len(chat.leaves())
        reason = chat.compact()
        assert not reason.startswith(RETAINED), f"pass {number}: {reason}"
        assert len(chat.leaves()) > leaves or len(chat.read) == read, f"pass {number}: {reason}"
        if len(chat.view) <= 8 and max(map(max, chat.leaves())) > start:
            return
        chat.ingest([*chat.view, *chat.turns(900 + number, 1)])
    raise AssertionError(f"{len(chat.view)} messages after 40 passes")


def _nothing_lost_or_doubled(chat):
    covered, rows = Counter(row for leaf in chat.leaves() for row in leaf), chat.rows()
    shown = {message.get("message_uid") for message in chat.view}
    frontier = max(covered)
    assert max(covered.values()) == 1
    assert [row["store_id"] for row in rows if row["store_id"] <= frontier and row["store_id"] not in covered] == []
    texts = "\n".join(chat.read)
    view = "\n".join(str(message.get("content")) for message in chat.view)
    assert [row["content"][:12] for row in rows if row["content"] not in texts and row["content"] not in view] == [], shown


def _late_ones(monkeypatch):
    """The names of the messages that each second choice left out."""
    asked, choose = [], LCMEngine._late_messages

    def watch(self, state, leaf):
        late = choose(self, state, leaf)
        asked.append([str(m["content"])[1:].split("]")[0] for m in state.working_messages if id(m) in late])
        return late

    monkeypatch.setattr(LCMEngine, "_late_messages", watch)
    return asked


SHAPES = {
    "one-first": lambda c: [(0, [c.message("user", "late0")])],
    "one-inside": lambda c: [(5, [c.message("user", "late0")])],
    "five-first": lambda c: [(0, [c.message("user" if i % 2 else "assistant", f"late{i}") for i in range(5)])],
    "spread": lambda c: [(place, [c.message("user", f"late{i}")]) for i, place in enumerate((0, 4, 9))],
    "tool-pair": lambda c: [(0, c.tools("late0"))],
    "stored-twice": lambda c: [(0, [c.message("user", "u7"), c.message("assistant", "a7")])],
    "a-third-of-the-list": lambda c: [(0, [c.message("user" if i % 2 else "assistant", f"late{i}") for i in range(20)])],
    "every-second-one": lambda c: [(2 * i, [c.message("user", f"late{i}")]) for i in range(15)],
}


@pytest.mark.parametrize("mode", ["shadow", "off"])
@pytest.mark.parametrize("shape", SHAPES)
def test_a_chat_with_late_rows_goes_on(tmp_path, monkeypatch, shape, mode):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    chat = Chat(tmp_path, monkeypatch, **SMALL)
    try:
        chat.ingest(chat.turns(0, 20))
        _late(chat, *SHAPES[shape](chat))
        _go_on(chat)
        _nothing_lost_or_doubled(chat)
    finally:
        chat.engine.shutdown()


@pytest.mark.parametrize("mode", ["shadow", "on", "off"])
def test_with_host_ids_on_nothing_changes(tmp_path, monkeypatch, mode):
    """With ids on more tool results would leave the chat without a summary (#2934), so the pass still stops there."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    chat, asked = Chat(tmp_path, monkeypatch, **SMALL), _late_ones(monkeypatch)
    try:
        chat.ingest(chat.turns(0, 20))
        _late(chat, *SHAPES["one-first"](chat))
        reason = chat.compact()
        if mode == "on":
            assert not asked and not chat.leaves() and not chat.read, reason
        else:
            assert asked[0] == ["late0"] and chat.leaves(), reason
    finally:
        chat.engine.shutdown()


def test_a_late_row_waits_for_one_later_summary(tmp_path, monkeypatch):
    """The price: the summary that takes the message out of the list reads its text, but does not hold its row. The pass that
    gets there reads it again and covers it, once."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "shadow")
    chat = Chat(tmp_path, monkeypatch, **SMALL)
    try:
        chat.ingest(chat.turns(0, 20))
        _late(chat, (0, [chat.message("user", "late0")]))
        late = chat.row("late0")
        chat.compact()
        assert chat.leaves()[0] == list(range(1, len(chat.leaves()[0]) + 1)) and late not in chat.leaves()[0]
        assert "[late0]" in chat.read[0] and all("[late0]" not in str(m.get("content")) for m in chat.view)
        _go_on(chat)
        assert sum(leaf.count(late) for leaf in chat.leaves()) == 1
        assert sum("[late0]" in text for text in chat.read) == 2
    finally:
        chat.engine.shutdown()


@pytest.mark.parametrize("mode", ["shadow", "off"])
@pytest.mark.parametrize("copies", [5, 10])
@pytest.mark.parametrize("place", [0, 5])
def test_the_number_of_late_copies_does_not_matter(tmp_path, monkeypatch, place, copies, mode):
    """A message can be stored again at every restart."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    chat = Chat(tmp_path, monkeypatch, **SMALL)
    try:
        chat.ingest(chat.turns(0, 20))
        late = chat.message("user", "late0")
        _late(chat, (place, [late]))
        for _ in range(copies - 1):
            _late_row(chat.engine, late["content"])
        reason = chat.compact()
        assert len(chat.leaves()) == 1 and chat.leaves()[0] == list(range(1, len(chat.leaves()[0]) + 1)), reason
        _go_on(chat)
        _nothing_lost_or_doubled(chat)
    finally:
        chat.engine.shutdown()


def test_only_a_row_behind_later_ones_is_left_out(tmp_path, monkeypatch):
    """One late row at the top, and one early message that the host shows further down: only the first is left out."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "shadow")
    chat, asked = Chat(tmp_path, monkeypatch, **SMALL), _late_ones(monkeypatch)
    try:
        chat.ingest(chat.turns(0, 20))
        _late(chat, (0, [chat.message("user", "late0")]))
        chat.view.insert(30, chat.view.pop(12))
        chat.engine._ingest_cursor = len(chat.view)
        chat.compact()
        assert asked[0] == ["late0"] and chat.leaves() and chat.row("late0") not in chat.leaves()[0]
    finally:
        chat.engine.shutdown()


def test_two_old_tool_blocks_stored_again_do_not_stop_the_chat(tmp_path, monkeypatch):
    """Two old blocks whose rows were stored a second time, at different times, so their rows stand apart. The base passes this
    too; it guards the wider rule."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "shadow")
    chat = Chat(tmp_path, monkeypatch, **SMALL)
    try:
        chat.ingest([*chat.turns(0, 3), *chat.tools("x"), *chat.turns(3, 3), *chat.tools("y"), *chat.turns(6, 14)])
        for tag in ("x", "y"):
            view = [deepcopy(m) for m in chat.view]
            for message in view:
                if f"call-{tag}" in json.dumps([message.get("tool_calls"), message.get("tool_call_id")]):
                    message["message_uid"] = f"again-{message['message_uid']}"
                    message["content"] += "again"
            chat.ingest([*view, *chat.turns(20 if tag == "x" else 24, 4)])
        _go_on(chat)
        assert max(Counter(i for leaf in chat.leaves() for i in leaf).values()) == 1
    finally:
        chat.engine.shutdown()


@pytest.mark.parametrize("shape", ["one-first", "five-first", "spread"])
def test_at_the_settings_we_ship(tmp_path, monkeypatch, shape):
    """A window of 128,000 tokens, shipped settings: one automatic compaction brings the chat under the trigger again."""
    monkeypatch.delenv("LCM_HOST_MESSAGE_UID", raising=False)
    chat = Chat(tmp_path, monkeypatch, words=700, window=128_000)
    try:
        chat.ingest(chat.turns(0, 80))
        assert count_messages_tokens(chat.view) > chat.engine.threshold_tokens
        _late(chat, *SHAPES[shape](chat))
        chat.compact()
        assert count_messages_tokens(chat.view) <= 128_000 * chat.engine._config.depth_target_ratio
        assert max(Counter(i for leaf in chat.leaves() for i in leaf).values()) == 1
    finally:
        chat.engine.shutdown()


def test_no_late_row_no_second_choice(tmp_path, monkeypatch):
    """A list in the order of the store never gets one: same passes, and no row is left out."""
    chat, asked = Chat(tmp_path, monkeypatch, **SMALL), _late_ones(monkeypatch)
    try:
        chat.ingest(chat.turns(0, 20))
        _go_on(chat)
        assert not any(asked) and [i for leaf in chat.leaves() for i in leaf] == list(range(1, max(map(max, chat.leaves())) + 1))
    finally:
        chat.engine.shutdown()
