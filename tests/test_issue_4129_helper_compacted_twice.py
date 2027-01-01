"""#4129: a delegated child that Hermes compacts two or more times keeps exactly its real messages in the store.

Hermes calls the engine in this order (v1.0.3 to v1.1.2): it copies the list, lets the engine compact, hands the COPY
over once more with ``on_session_end`` when it commits, and goes on with the compacted list. When its own commit fails it
goes on with the old list. From the second compaction on, the old list holds what the first one wrote: the summary and the
shortened tool results. Every row carries the id and the time Hermes gave it.
"""

import copy
import itertools
import sqlite3

import pytest

from tests.test_issue_1931_delegate_children import DELEGATE, Agent, child_rows
from tests.test_issue_1931_delegate_children import host  # noqa: F401 (the fixture)


class Chat:
    """A child's chat as Hermes keeps it: ``real`` is every message ever said, ``view`` the list the model gets."""

    def __init__(self, harness, monkeypatch, name="child", *, stamps=("message_uid", "timestamp"), same_words=False, shared=None):
        if shared is None:
            load, clone = harness
            self.ctx, module = load()
            self.aux, self.engine = module("aux_session"), clone(self.ctx)
            self.engine.on_session_start("parent", platform="cli", context_length=200_000)
        else:
            self.ctx, self.aux, self.engine = shared.ctx, shared.aux, shared.engine
        self.child, self.monkeypatch, self.stamps, self.same_words = Agent(name, **DELEGATE), monkeypatch, stamps, same_words
        self.numbers, self.real, self.view, self.summaries, self.later = itertools.count(1), [], [], 0, {}
        self.say("user", "go through the list")

    def row(self, role, text, **more):
        n = next(self.numbers)
        stamps = {"message_uid": f"{self.child.session_id}-{n:032x}", "timestamp": 1_798_000_000.5 + n}
        return {"role": role, "content": text, **more, **{name: stamps[name] for name in self.stamps}}

    def say(self, role, text, **more):
        row = self.row(role, text, **more)
        for name in self.stamps if more.get("fresh") else ():  # a fresh steer: Hermes gives it both when it writes it down
            self.later.setdefault(len(self.real), {})[name] = row.pop(name)
        row.pop("fresh", None)
        self.real.append(row)
        self.view.append(row)
        return row

    def steps(self, count, store=True):
        for _ in range(count):
            n = 0 if self.same_words else len(self.real)
            call = {"id": f"c{n}", "type": "function", "function": {"name": "read", "arguments": "{}"}}
            self.say("assistant", f"step {n}", tool_calls=[call])
            self.say("tool", f"result {n} " + "amber birch " * 40, tool_call_id=f"c{n}")
            if store:
                self.hand_over(self.view)

    def write_down(self):
        for index, stamps in self.later.items():
            self.real[index].update(stamps)
        self.later = {}

    def hand_over(self, view):
        self.child.turn(self.ctx, view, self.engine)

    def shorter(self, messages, *args):
        """What Hermes' compressor makes of a list: the first rows go into a summary, every tool result but the last one
        is shortened. The third row from the end is a shortened one, so the list's end is not in the old list."""
        self.summaries += 1
        out = [self.row("user", f"[CONTEXT COMPACTION] summary {self.summaries}", _compressed_summary=True)]
        kept = messages[3 if self.summaries == 1 else 4:]
        kept = kept[next(i for i, row in enumerate(kept) if row["role"] == "assistant"):]
        for i, row in enumerate(kept):
            tool = row["role"] == "tool" and i < len(kept) - 1
            out.append({**row, "content": "[read] shortened"} if tool else dict(row))
        return out

    def compact(self, meanwhile=None, commit=True, late=()):
        old = copy.deepcopy(self.view)

        def compress(messages, *args):
            if meanwhile:
                meanwhile()
            return self.shorter(messages)

        self.monkeypatch.setattr(self.engine, "_compress_bypassed", compress)
        result = self.child.compress(self.engine, self.view)
        assert len(result) < len(old) and result[-3]["content"] == "[read] shortened"
        late = [self.row("user", text) for text in late]
        self.real += late
        self.child.end(self.engine, [*old, *late])
        self.view = [*(result if commit else old), *late]
        self.hand_over(self.view)

    def entry(self, which="_DELEGATE_COMPACTED_INPUTS"):
        return getattr(self.aux, which, {}).get(self.engine._delegate_child_key(self.child.session_id))

    def assert_exact(self):
        def shown(rows):
            return [(row["role"], row["content"], row.get("tool_call_id") or None) for row in rows]

        assert shown(child_rows(self.engine, self.child.session_id)) == shown(self.real)


@pytest.mark.parametrize("late", [(), ("please look at the blue list too",)], ids=["alone", "a-message-in-between"])
@pytest.mark.parametrize("compactions", [1, 2, 3])
def test_the_store_holds_exactly_what_was_said(host, monkeypatch, compactions, late):  # noqa: F811
    chat = Chat(host, monkeypatch)
    chat.steps(4)
    for _ in range(compactions):
        chat.compact(late=late)
        chat.assert_exact()
        chat.steps(3)
        chat.assert_exact()
    chat.say("assistant", "done")
    chat.child.end(chat.engine, chat.view)
    chat.assert_exact()


@pytest.mark.parametrize("mode", ["on", "shadow", "off"])
def test_it_does_not_depend_on_the_id_setting(host, monkeypatch, mode):  # noqa: F811
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    chat = Chat(host, monkeypatch)
    chat.steps(4)
    for _ in range(2):
        chat.compact(late=("one more thing",))
        chat.steps(3)
    chat.assert_exact()


def test_half_a_character_in_a_text_does_not_hide_the_old_list(host, monkeypatch):  # noqa: F811
    """A cut emoji cannot be stored as it came. The list is compared in the form that is stored."""
    chat = Chat(host, monkeypatch)
    chat.say("user", "half a smile \ud83d")
    chat.steps(5)
    for _ in range(2):
        chat.compact()
        chat.steps(3)
    rows = child_rows(chat.engine)
    assert len(rows) == len(chat.real) and [row["content"] for row in rows[2:]] == [row["content"] for row in chat.real[2:]]


@pytest.mark.parametrize("compactions", [1, 2])
def test_when_the_commit_fails_the_child_goes_on_with_the_old_list(host, monkeypatch, compactions):  # noqa: F811
    """Hermes puts the old list back; each later list is that list and more, and only what is new is stored."""
    chat = Chat(host, monkeypatch)
    chat.say("user", "go on")
    chat.steps(4)
    for _ in range(compactions - 1):
        chat.compact()
        chat.steps(3)
    chat.compact(commit=False, late=("go on", "go on"))
    chat.assert_exact()
    chat.steps(2)
    chat.say("user", "go on")
    chat.hand_over(chat.view)
    chat.hand_over(chat.view)
    chat.assert_exact()
    chat.steps(2)
    chat.compact()
    chat.steps(2)
    chat.assert_exact()


def test_two_children_at_the_same_time_keep_their_own_lists(host, monkeypatch):  # noqa: F811
    one = Chat(host, monkeypatch, "one")
    two = Chat(host, monkeypatch, "two", shared=one)
    for chat in (one, two):
        chat.steps(4)
    one.compact()
    two.compact(meanwhile=lambda: one.steps(1), late=("only for two",))
    one.compact(meanwhile=lambda: two.steps(1))
    for chat in (one, two):
        chat.steps(2)
        chat.assert_exact()


@pytest.mark.parametrize("stamps", [("message_uid", "timestamp"), ("message_uid",), ("timestamp",), ()], ids="+".join)
def test_a_later_list_of_the_same_words_is_not_taken_for_the_old_one(host, monkeypatch, stamps):  # noqa: F811
    """The compaction drops the last rows, the same words are said again, and no hook ran in between: the new list is equal
    to the old one but for the ids or the times. Without both the old list must not be remembered at all."""
    chat = Chat(host, monkeypatch, stamps=stamps)
    words = [("user", "one"), ("assistant", "two"), ("user", "three"), ("assistant", "four"), ("user", "again"), ("assistant", "yes")]
    chat.real, chat.view = [], []
    for role, text in words:
        chat.say(role, text)
    chat.hand_over(chat.view)
    monkeypatch.setattr(chat.engine, "_compress_bypassed", lambda messages, *args: [dict(row) for row in messages[:4]])
    chat.view = chat.child.compress(chat.engine, chat.view)
    for role, text in words[4:]:
        chat.say(role, text)
    chat.hand_over(chat.view)
    chat.assert_exact()


def test_the_old_list_is_forgotten_once_the_child_goes_on(host, monkeypatch):  # noqa: F811
    chat = Chat(host, monkeypatch)
    chat.steps(4)
    old = copy.deepcopy(chat.view)
    monkeypatch.setattr(chat.engine, "_compress_bypassed", chat.shorter)
    chat.view = chat.child.compress(chat.engine, chat.view)
    size, digest, last_id, missing, requests = before = chat.entry()
    assert size == len(old) and len(digest) == 32 and last_id == child_rows(chat.engine)[-1]["store_id"]
    assert not missing and len(requests) == 1
    boundary = list(chat.entry("_DELEGATE_RESUME_BOUNDARIES"))
    for _ in range(2):  # Hermes may hand it over more than once: nothing moves
        chat.child.end(chat.engine, old)
        assert chat.entry() == before and chat.entry("_DELEGATE_RESUME_BOUNDARIES") == boundary
    chat.hand_over(chat.view)
    assert chat.entry() is None
    chat.assert_exact()


def test_a_new_session_id_does_not_keep_the_old_list(host, monkeypatch):  # noqa: F811
    """An older Hermes can go on under a new id; it hands the old list over under the old id, before that."""
    chat = Chat(host, monkeypatch)
    chat.steps(4)
    for _ in range(2):
        old, before = copy.deepcopy(chat.view), chat.child.session_id
        monkeypatch.setattr(chat.engine, "_compress_bypassed", chat.shorter)
        chat.view = chat.child.compress(chat.engine, chat.view)
        chat.child.end(chat.engine, old)
        chat.child.rotate(chat.engine, before + "+")
        assert not getattr(chat.aux, "_DELEGATE_COMPACTED_INPUTS", None)
        chat.steps(3)
    rows = [row for name in ("child", "child+", "child++") for row in child_rows(chat.engine, name)]
    assert [row["content"] for row in rows] == [row["content"] for row in chat.real]


@pytest.mark.parametrize("error", ["disk I/O error", "database is locked"])
def test_after_a_failed_store_the_input_is_not_taken_as_stored(host, monkeypatch, error):  # noqa: F811
    """The store before the second compaction fails: the old list, handed over at the commit, brings its rows."""
    chat = Chat(host, monkeypatch)
    chat.steps(4)
    chat.compact()
    chat.steps(3)
    chat.steps(1, store=False)
    append, calls = chat.engine._append_delegate_child_rows, []

    def fail_once(*args):
        calls.append(args)
        if len(calls) == 1:
            raise sqlite3.OperationalError(error)
        return append(*args)

    monkeypatch.setattr(chat.engine, "_append_delegate_child_rows", fail_once)
    monkeypatch.setattr(chat.engine, "_compress_bypassed", chat.shorter)
    old = copy.deepcopy(chat.view)
    chat.child.compress(chat.engine, chat.view)
    assert calls and chat.entry() is None
    chat.child.end(chat.engine, old)
    stored = [row["content"] for row in child_rows(chat.engine)]
    assert [text for text in (row["content"] for row in chat.real) if text not in stored] == []


def test_after_a_restart_no_message_is_missing(host, monkeypatch):  # noqa: F811
    """What is known of the last compaction is gone with the process. Then a summary can be stored once (#2071, #2439)."""
    chat = Chat(host, monkeypatch)
    chat.steps(4)
    chat.compact()
    chat.steps(2)
    resumed = Chat(host, monkeypatch)
    resumed.numbers, resumed.real, resumed.view, resumed.summaries = chat.numbers, chat.real, chat.view, chat.summaries
    resumed.steps(2)
    before = len(child_rows(resumed.engine))
    resumed.compact(late=("still there?",))
    resumed.steps(2)
    rows = [row["content"] for row in child_rows(resumed.engine)]
    assert all(rows.count(row["content"]) == 1 for row in resumed.real)
    assert rows[before:] == [row["content"] for row in resumed.real[-5:]]


def test_a_row_with_new_words_under_the_same_id_is_stored(host, monkeypatch):  # noqa: F811
    """The old list but for one row: the same id and time, other words. That is not the old list."""
    chat = Chat(host, monkeypatch)
    chat.steps(4)
    chat.compact()
    chat.steps(3)
    old = copy.deepcopy(chat.view)
    monkeypatch.setattr(chat.engine, "_compress_bypassed", chat.shorter)
    chat.view = chat.child.compress(chat.engine, chat.view)
    old[-3]["content"] = "the result came in later"
    chat.child.end(chat.engine, old)
    chat.hand_over(chat.view)
    assert [row["content"] for row in child_rows(chat.engine)].count("the result came in later") == 1


@pytest.mark.parametrize("commit", [True, False], ids=["taken", "not-taken"])
@pytest.mark.parametrize("compactions", [1, 2])
def test_a_fresh_steer_as_the_last_row(host, monkeypatch, compactions, commit):  # noqa: F811
    """A message that has just reached the helper has neither id nor time when the compaction starts. It gets both right
    after it, also when Hermes goes on with the old list."""
    chat = Chat(host, monkeypatch)
    chat.say("user", "go on")
    chat.steps(4)
    for _ in range(compactions - 1):
        chat.compact()
        chat.steps(3)
    chat.say("user", "go on", fresh=True)
    chat.hand_over(chat.view)
    old = copy.deepcopy(chat.view)
    monkeypatch.setattr(chat.engine, "_compress_bypassed", chat.shorter)
    result = chat.child.compress(chat.engine, chat.view)
    chat.child.end(chat.engine, old)
    chat.write_down()
    chat.view = [dict(row) for row in (result if commit else chat.view)]
    chat.hand_over(chat.view)
    chat.assert_exact()
    chat.steps(3)
    chat.assert_exact()
    chat.compact()
    chat.steps(1)
    chat.assert_exact()


@pytest.mark.parametrize("fresh", [True, False])
@pytest.mark.parametrize("compactions", [1, 2, 3])
def test_the_same_words_again_right_behind_the_compacted_list(host, monkeypatch, compactions, fresh):  # noqa: F811
    """"go on", and again "go on" while Hermes compacts: it stands first behind the compacted list. Main lost it."""
    chat = Chat(host, monkeypatch)
    chat.say("user", "go on")
    chat.steps(4)
    for _ in range(compactions):
        old = copy.deepcopy(chat.view)
        monkeypatch.setattr(chat.engine, "_compress_bypassed", chat.shorter)
        chat.view = chat.child.compress(chat.engine, chat.view)
        chat.child.end(chat.engine, old)
        chat.say("user", "go on", fresh=fresh)
        chat.hand_over(chat.view)
        chat.assert_exact()
        chat.write_down()
        chat.steps(3)
        chat.assert_exact()


def test_the_old_list_with_shortened_results_is_taken_up_once(host, monkeypatch):  # noqa: F811
    """Hermes does not take the result and goes on with the old list, but shortens its tool results. Known limit: those are
    stored as they stand there. The earlier summary is not, and the next lists bring only what is new."""
    chat = Chat(host, monkeypatch)
    chat.steps(4)
    chat.compact()
    for _ in range(2):
        chat.say("user", "go on")
        chat.steps(1)
    chat.say("user", "go on", fresh=True)
    chat.hand_over(chat.view)
    old = copy.deepcopy(chat.view)
    monkeypatch.setattr(chat.engine, "_compress_bypassed", chat.shorter)
    chat.child.compress(chat.engine, chat.view)
    chat.child.end(chat.engine, old)
    chat.write_down()
    chat.view = [{**row, "content": "[read] excerpt"} if row["role"] == "tool" else row for row in chat.view]
    chat.hand_over(chat.view)
    before = len(child_rows(chat.engine))
    chat.steps(2)
    rows = [row["content"] for row in child_rows(chat.engine)]
    assert rows[before:] == [row["content"] for row in chat.real[-4:]]
    assert all(rows.count(row["content"]) == (3 if row["content"] == "go on" else 1) for row in chat.real)
    assert not any("summary" in text for text in rows)


def test_two_fresh_steers_of_the_same_words_are_two_messages(host, monkeypatch):  # noqa: F811
    """One is the last row of the compacted list, the next comes right behind it. Neither has an id or a time yet, so
    nothing shows that they are one."""
    chat = Chat(host, monkeypatch)
    chat.steps(4)
    chat.say("user", "go on", fresh=True)
    chat.hand_over(chat.view)
    old = copy.deepcopy(chat.view)
    monkeypatch.setattr(chat.engine, "_compress_bypassed", chat.shorter)
    chat.view = chat.child.compress(chat.engine, chat.view)
    chat.child.end(chat.engine, old)
    chat.say("user", "go on", fresh=True)
    chat.hand_over(chat.view)
    chat.assert_exact()


@pytest.mark.parametrize("more", [0, 2], ids=["alone", "with-new-rows"])
@pytest.mark.parametrize("compactions", [1, 2])
def test_a_request_that_hermes_puts_again_behind_the_list_is_stored_once(host, monkeypatch, compactions, more):  # noqa: F811
    """Hermes keeps the last request in the list: it puts it there again, under the same id. The same words under another
    id are a new message."""
    chat = Chat(host, monkeypatch)
    for _ in range(compactions):
        chat.steps(2)
        asked = chat.say("user", "go on")
        chat.steps(3)
        old = copy.deepcopy(chat.view)
        monkeypatch.setattr(chat.engine, "_compress_bypassed", lambda messages, *args: [
            {"role": "user", "content": "[CONTEXT COMPACTION] summary"}, *(dict(row) for row in messages[-2:])])
        chat.view = [*chat.child.compress(chat.engine, chat.view), dict(asked)]
        chat.child.end(chat.engine, old)
        if more:
            chat.say("user", "go on")
            chat.steps(1, store=False)
        chat.hand_over(chat.view)
        chat.assert_exact()
        chat.say("user", "go on")
        chat.hand_over(chat.view)
        chat.assert_exact()


def compact_again_with_the_old_steer(chat, *, shorten=False):
    chat.steps(1)
    asked = chat.say("user", "go on")
    chat.hand_over(chat.view)
    chat.steps(2)
    old = copy.deepcopy(chat.view)
    chat.monkeypatch.setattr(chat.engine, "_compress_bypassed", lambda messages, *args: [
        chat.row("user", "[CONTEXT COMPACTION] summary"), *messages[-2:]])
    chat.view = [*chat.child.compress(chat.engine, chat.view), dict(asked)]
    chat.child.end(chat.engine, old)

    # The provider still says "too long" before the next step. Hermes hands over the old list again.
    def retry(messages, *args):
        if shorten:
            return [messages[0], messages[1], {**messages[2], "content": "[read] shortened"}, messages[3]]
        return messages

    old = copy.deepcopy(chat.view)
    chat.monkeypatch.setattr(chat.engine, "_compress_bypassed", retry)
    chat.view = chat.child.compress(chat.engine, chat.view)
    chat.child.end(chat.engine, old)


def test_an_immediate_retry_does_not_store_the_summary_or_the_old_steer(host, monkeypatch):  # noqa: F811
    chat = Chat(host, monkeypatch)
    compact_again_with_the_old_steer(chat)
    chat.assert_exact()


def test_a_new_go_on_after_a_busy_store_follows_its_own_tool_result(host, monkeypatch):  # noqa: F811
    chat = Chat(host, monkeypatch)
    compact_again_with_the_old_steer(chat, shorten=True)
    chat.steps(1, store=False)
    result = chat.view[-1]["content"]
    chat.say("user", "go on", fresh=True)

    def busy(*args):
        raise sqlite3.OperationalError("database is locked")

    with monkeypatch.context() as patch:
        patch.setattr(chat.engine, "_append_delegate_child_rows", busy)
        chat.hand_over(chat.view)
    chat.write_down()
    chat.steps(2)
    chat.child.end(chat.engine, chat.view)
    # Counting "go on" would also pass if the old steer was stored twice and the new one lost.
    texts = [row["content"] for row in child_rows(chat.engine)]
    assert texts[texts.index(result) + 1] == "go on"
    chat.assert_exact()
