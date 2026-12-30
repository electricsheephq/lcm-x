"""#3809: a chat made with Hermes' ``/branch`` opens the first chat's messages up to the branching point.

Hermes' database is made by hand here: its marker in the branch's row, and copies that keep time, role and tool call."""

import itertools
import json
import sqlite3

import pytest

from hermes_lcm import expand_tools
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryNode
from hermes_lcm.engine import LCMEngine
from hermes_lcm.externalize import maybe_externalize_payload
from hermes_lcm.tools import lcm_expand, lcm_load_session

NOT_FOUND = "Node {} not found in current session"


class Host:
    """Hermes' two tables, as far as LCM-X reads them."""

    def __init__(self, home):
        self.path = home / "state.db"
        with sqlite3.connect(self.path) as conn:
            conn.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, parent_session_id TEXT, source TEXT, model_config TEXT)")
            conn.execute("CREATE TABLE messages (id INTEGER PRIMARY KEY, session_id TEXT, role TEXT, content TEXT, "
                         "tool_call_id TEXT, timestamp REAL)")

    def session(self, sid, parent=None, marker="_branched_from", source="telegram", names=None):
        config = {marker: names or parent} if parent else {}
        with sqlite3.connect(self.path) as conn:
            conn.execute("INSERT INTO sessions VALUES (?, ?, ?, ?)", (sid, parent, source, json.dumps(config)))

    def say(self, sid, rows):
        with sqlite3.connect(self.path) as conn:
            conn.executemany("INSERT INTO messages (session_id, role, content, tool_call_id, timestamp) VALUES (?, ?, ?, ?, ?)",
                             [(sid, r["role"], r["content"], r.get("tool_call_id"), r["timestamp"]) for r in rows])

    def run(self, sql, *args):
        with sqlite3.connect(self.path) as conn:
            conn.execute(sql, args)


def _rows(name, first, count):
    return [{"role": "user" if n % 2 else "assistant", "content": f"{name} says {n}", "timestamp": 1000.0 + n}
            for n in range(first, first + count)]


def _engine(home, session, **settings):
    engine = LCMEngine(config=LCMConfig(database_path=str(home / "lcm.db"), **settings), hermes_home=str(home))
    engine.on_session_start(session, platform="telegram", context_length=128_000, conversation_id=f"conv-{session}")
    return engine


def _node(engine, session, sources, kind="messages", depth=0):
    return engine._dag.add_node(SummaryNode(session_id=session, summary=f"about {sources}", depth=depth, token_count=3,
                                            source_token_count=9, source_ids=sources, source_type=kind, created_at=1.0))


def _unstamped(rows):
    """How the gateway hands a branch's copied rows to LCM-X: only the persons' rows keep their time."""
    return [row if row["role"] == "user" else {k: v for k, v in row.items() if k != "timestamp"} for row in rows]


def _store_ids(engine, session):
    return {row["content"]: row["store_id"] for row in engine._store.get_session_messages(session)}


@pytest.fixture
def chats(tmp_path):
    """The first chat says 1 to 8; the branch was made after 6 and goes on by itself."""
    host = Host(tmp_path)
    host.session("first")
    rows = _rows("first", 1, 8)
    host.say("first", rows)
    first = _engine(tmp_path, "first")
    first.ingest(rows)
    host.session("branch", "first")
    host.say("branch", rows[:6] + _rows("branch", 107, 4))
    branch = _engine(tmp_path, "branch")
    branch.ingest(_unstamped(rows[:6]) + _rows("branch", 107, 4))
    ids = _store_ids(first, "first")
    return host, first, branch, [ids[f"first says {n}"] for n in range(1, 9)]


def _point(engine, session="first"):
    return json.loads(lcm_load_session({"session_id": session}, engine=engine)).get("branch_point_store_id", "no point")


def _expand(engine, **args):
    return json.loads(lcm_expand(args, engine=engine))


def _opened(answer):
    return [row["content"] for row in answer["expanded"]]


def test_a_summary_opens_up_to_the_branching_point(chats):
    _host, first, branch, ids = chats
    before, over, after = (_node(first, "first", ids[a:b]) for a, b in ((2, 6), (4, 7), (6, 8)))
    answer = _expand(branch, node_id=before)
    assert _opened(answer) == [f"first says {n}" for n in (3, 4, 5, 6)]
    assert answer["session_id"] == "first"
    assert [row["store_id"] for row in answer["expanded"]] == ids[2:6]
    assert answer == _expand(branch, node_id=before, session_id="first")
    for node in (over, after):
        assert _expand(branch, node_id=node)["error"].startswith(NOT_FOUND.format(node) + "; this chat was branched from session first")


def test_a_merged_summary_opens_step_by_step(chats):
    _host, first, branch, ids = chats
    leaves = [_node(first, "first", ids[:3]), _node(first, "first", ids[3:6]), _node(first, "first", ids[6:])]
    merged = _node(first, "first", leaves[:2], "nodes", 1)
    answer = _expand(branch, node_id=merged)
    assert [child["node_id"] for child in answer["expanded"]] == leaves[:2]
    assert (answer["session_id"], answer["branch_point_store_id"]) == ("first", ids[5])
    assert [_opened(_expand(branch, node_id=node)) for node in leaves[:2]] == [
        [f"first says {n}" for n in (1, 2, 3)], [f"first says {n}" for n in (4, 5, 6)]]
    assert "error" in _expand(branch, node_id=_node(first, "first", leaves, "nodes", 1))


def test_an_answer_from_the_first_chat_says_where_the_branch_was_made(chats):
    """A call that names a session or a message opens the later messages too, as in every chat."""
    _host, first, branch, ids = chats
    node = _node(first, "first", ids[6:])
    page = json.loads(lcm_load_session({"session_id": "first"}, engine=branch))
    assert page["branch_point_store_id"] == ids[5] and page["total_messages"] == 8
    for call in ({"store_id": ids[7]}, {"node_id": node, "session_id": "first"}):
        assert _expand(branch, **call)["branch_point_store_id"] == ids[5]
        assert "branch_point_store_id" not in _expand(first, **call)
        assert {**_expand(first, **call), "branch_point_store_id": ids[5]}.keys() == _expand(branch, **call).keys()
    assert "branch_point_store_id" not in json.loads(lcm_load_session({"session_id": "branch"}, engine=branch))
    assert "branch_point_store_id" not in json.loads(lcm_load_session({"session_id": "branch"}, engine=first))
    note = _expand(branch, node_id=987)["error"]
    assert f"up to store_id {ids[5]} with lcm_load_session(session_id='first')" in note


@pytest.mark.parametrize("made_after", [4, 5])
def test_messages_that_share_a_time_do_not_move_the_point(tmp_path, made_after):
    host = Host(tmp_path)
    rows = _rows("first", 1, 6)
    rows[4]["timestamp"] = rows[3]["timestamp"]  # a person's message, stamped like the reply before it
    host.session("first")
    host.say("first", rows)
    first = _engine(tmp_path, "first")
    first.ingest(rows)
    host.session("branch", "first")
    host.say("branch", rows[:made_after] + _rows("branch", 107, 1) + rows[5:])  # a delivery that came to both chats at once
    assert _point(_engine(tmp_path, "branch")) == _store_ids(first, "first")[f"first says {made_after}"]


def _made_after_six(tmp_path, *stored):
    """The first chat's messages as LCM-X stored them, in this order; ``None`` before a number: stored without its time."""
    host = Host(tmp_path)
    rows = _rows("first", 1, 12)
    host.session("first")
    host.say("first", rows)
    first = _engine(tmp_path, "first")
    ids = [first._store.append("first", rows[n - 1] if n > 0 else {**rows[-n - 1], "timestamp": None}) for n in stored]
    host.session("branch", "first")
    host.say("branch", rows[:6] + _rows("branch", 107, 2))
    return first, _engine(tmp_path, "branch"), dict(zip(stored, ids))


@pytest.mark.parametrize("stored, point", [
    ((1, 2, 3, 4, 9, 10, 11, 12, 5, 6, 7, 8), 4),  # some messages were missed and came later
    ((1, -2, 3, -4, 5, -6, 7, -8, 2, 4, 6, 8, 9), 5),  # replies came again with their times after a restart
    ((9, 1, 2, 3, 4, 5, 6), None),
    ((-1, -2, -3, -4, -5, -6, -7, -8, 4, 5, 6, 7, 8, 9), -6),  # an older version kept no times, then a restart
    ((1, 2, 3, 4, -8, 5, 6), 4),  # a later reply without its time between two copied messages
    ((1, -2, 3, -4, 5, -8, 6), 5),
    ((1, 2, 3, 4, -8, 5, 7, 6), 4),
    ((1, -2, 3, -4, 5, 6, -8), 6),
    ((1, -2, -3, -4, 5, 6, 7), 6),  # a branch of a branch: copied replies and tool results have no time
    ((1, 2, 3, 4, -8, -5, 5, 6), 4),
    ((1, 2, -7, 3, 4, -8, 5, 6), 2),
    ((-1, -2, -3, -4, -5, -7, -8, 4, 5, 6, 7, 8), None),  # the last copied one was missed at first
])
def test_messages_that_were_stored_late_do_not_open_later_ones(tmp_path, stored, point):
    first, branch, ids = _made_after_six(tmp_path, *stored)
    first._store._conn.execute("UPDATE messages SET tool_call_id = '' WHERE store_id % 2")  # "no call" is NULL or empty
    first._store._conn.commit()
    assert _point(branch) == ids.get(point)
    for number in stored:
        opens = "expanded" in _expand(branch, node_id=_node(first, "first", [ids[number]]))
        assert opens == (point is not None and ids[number] <= ids[point]), number
        assert not (opens and abs(number) > 6)


@pytest.mark.parametrize("stored, point", [
    ("q-ab", "q"),  # the copied result has lost its time, the later one has it
    ("qab", "a"), ("qba", "q"), ("q-ba", "q"), ("qa-b", "a"),
    ("q-ca", "a"),  # an earlier result with the same text is not the same message
])
def test_tool_results_of_the_same_second_are_told_apart(tmp_path, stored, point):
    """The branch has the question and the results of the calls c and a. Hermes and LCM-X write "no call" as NULL or as an empty text."""
    host = Host(tmp_path)
    rows = {"q": {"role": "user", "content": "question", "timestamp": 1001.0}} | {
        call: {"role": "tool", "content": "done", "tool_call_id": call, "timestamp": when}
        for call, when in (("c", 1001.5), ("a", 1002.0), ("b", 1002.0))}
    host.session("first")
    host.say("first", [{**rows["q"], "tool_call_id": ""}, rows["c"], rows["a"], rows["b"]])
    first = _engine(tmp_path, "first")
    ids = {call: first._store.append("first", {**rows[call], "timestamp": None if f"-{call}" in stored else rows[call]["timestamp"]})
           for call in stored.replace("-", "")}
    host.session("branch", "first")
    host.say("branch", [rows["q"], rows["c"], rows["a"]])
    assert _point(_engine(tmp_path, "branch")) == ids[point]


@pytest.mark.parametrize("hermes_has", [5, 4])  # the fifth message, or it was deleted there
def test_a_later_message_with_the_time_of_the_last_copied_one_stays_shut(tmp_path, hermes_has):
    host = Host(tmp_path)
    rows = _rows("first", 1, 5)
    rows[4]["timestamp"] = rows[3]["timestamp"]
    host.session("first")
    host.say("first", rows[:hermes_has])
    first = _engine(tmp_path, "first")
    ids = [first._store.append("first", rows[n - 1]) for n in (1, 2, 5, 3, 4)]
    host.session("branch", "first")
    host.say("branch", rows[:4])
    assert _point(_engine(tmp_path, "branch")) == ids[1]


@pytest.mark.parametrize("stored, point", [("qtr", 3), ("tq", 2)])  # in the second one LCM-X missed the reply
def test_a_result_that_desktop_left_out_is_not_later_than_the_reply_of_its_second(tmp_path, stored, point):
    host = Host(tmp_path)
    question, reply = _rows("first", 1, 2)
    result = {"role": "tool", "content": "done", "tool_call_id": "a", "timestamp": reply["timestamp"]}
    host.session("first")
    host.say("first", [question, result, reply])
    first = _engine(tmp_path, "first")
    ids = [first._store.append("first", {"q": question, "t": result, "r": reply}[row]) for row in stored]
    host.session("branch", "first")
    host.say("branch", [question, reply])
    assert _point(_engine(tmp_path, "branch")) == ids[point - 1]


@pytest.mark.parametrize("copies_tools", [True, False])  # Desktop leaves tool results out
def test_no_later_message_opens_in_any_small_chat(copies_tools):
    """Every first chat of up to three messages: each time 1 or 2 (also backwards), each role and call, a branch after each
    message, each subset stored in each order, each one of them without its time."""
    host = sqlite3.connect(":memory:", isolation_level=None)
    host.execute("ATTACH ':memory:' AS lcm")
    for table, key, when in (("main.messages", "id", "timestamp"), ("lcm.messages", "store_id", "observed_at")):
        host.execute(f"CREATE TABLE {table} ({key} INTEGER PRIMARY KEY, session_id, {when} REAL, role, content, tool_call_id)")
    kinds = [("user", ""), ("assistant", ""), ("tool", "a"), ("tool", "b")]
    opened = too_early = 0
    for size in (1, 2, 3):
        for chat in itertools.product([(when, *kind) for when in (1.0, 2.0) for kind in kinds], repeat=size):
            host.execute("DELETE FROM main.messages")
            host.executemany("INSERT INTO main.messages VALUES (?, 's', ?, ?, ?, ?)",
                             [(n, when, role, f"text {n}", call) for n, (when, role, call) in enumerate(chat)])
            for stored in itertools.chain.from_iterable(itertools.permutations(range(size), n) for n in range(1, size + 1)):
                for untimed in (None, *stored):
                    host.execute("DELETE FROM lcm.messages")
                    host.executemany("INSERT INTO lcm.messages VALUES (?, 's', ?, ?, ?, ?)", [
                        (place, None if n == untimed else chat[n][0], chat[n][1], f"text {n}", chat[n][2])
                        for place, n in enumerate(stored, 1)])
                    for end in range(1, size + 1):
                        copied = [row for row in chat[:end] if copies_tools or row[1] != "tool"]
                        point = expand_tools._last_stored(host, ["s"], copied) or 0 if copied else 0
                        later = [n for n in stored[:point] if n >= end and chat[n] not in chat[:end]]  # a twin is the named limit
                        assert not later, (chat, "branch after", end, "stored", stored, "untimed", untimed, "point", point)
                        opened += point > 0
                        if copies_tools and untimed is None and stored == tuple(range(size)) == tuple(map(chat.index, chat)):
                            too_early += point < end  # an ordinary chat: all stored, in order, with times, no twins
    assert opened > 10_000 and too_early == 0


def test_two_replies_of_the_same_second_are_not_told_apart(tmp_path):
    """The named limit: without a tool call, time and role are all that Hermes and LCM-X both keep."""
    host = Host(tmp_path)
    rows = _rows("first", 1, 3)
    rows[2] = {**rows[1], "content": "first says 3"}
    host.session("first")
    host.say("first", rows)
    first = _engine(tmp_path, "first")
    ids = [first._store.append("first", row) for row in (rows[0], {**rows[1], "timestamp": None}, rows[2])]
    host.session("branch", "first")
    host.say("branch", rows[:2])
    assert _point(_engine(tmp_path, "branch")) == ids[2]


def test_a_later_tool_result_is_known_by_its_call(tmp_path):
    """LCM-X can hold a file name in place of the text that Hermes has."""
    host = Host(tmp_path)
    rows = _rows("first", 1, 7) + [{"role": "tool", "content": "long text", "tool_call_id": "late", "timestamp": 1008.0}]
    host.session("first")
    host.say("first", rows)
    first = _engine(tmp_path, "first")
    ids = [first._store.append("first", row) for row in (
        *rows[:4], {**rows[7], "content": "[a file]", "timestamp": None}, *rows[4:6])]
    host.session("branch", "first")
    host.say("branch", rows[:6])
    assert _point(_engine(tmp_path, "branch")) == ids[3]


@pytest.mark.parametrize("notice", ["[a notice]", "first says 10"])  # the second one is what the model says later
def test_a_message_that_hermes_never_kept_moves_nothing(tmp_path, notice):
    host = Host(tmp_path)
    rows = _rows("first", 1, 10)
    rows[7]["content"] = rows[1]["content"]  # "Done." again, after the branch
    host.session("first")
    host.say("first", rows)
    first = _engine(tmp_path, "first")
    ids = [first._store.append("first", row) for row in (
        rows[0], {**rows[1], "timestamp": None}, {"role": "user", "content": notice}, *rows[2:])]
    host.session("branch", "first")
    host.say("branch", rows[:6])
    assert _point(_engine(tmp_path, "branch")) == ids[6]


def test_desktop_leaves_tool_results_out_of_its_copies(tmp_path):
    """The first chat is a branch itself: LCM-X holds its copied replies and tool results without their times."""
    host = Host(tmp_path)
    host.session("elsewhere")
    host.say("elsewhere", [{**row, "timestamp": 9000.0 + n} for n, row in enumerate(_rows("first", 1, 9))])  # another chat's
    rows = _rows("first", 1, 9)
    for n in (1, 3, 5):
        rows[n] = {**rows[n], "role": "tool", "tool_call_id": f"call {n}"}
    host.session("first")
    host.say("first", rows)
    first = _engine(tmp_path, "first")
    ids = [first._store.append("first", {**row, "timestamp": None if 1 <= n <= 5 else row["timestamp"]}) for n, row in enumerate(rows)]
    host.session("branch", "first")
    host.say("branch", [row for row in rows[:7] if row["role"] != "tool"])
    branch = _engine(tmp_path, "branch")
    assert _point(branch) == ids[6]
    assert "expanded" in _expand(branch, node_id=_node(first, "first", ids[:7]))


@pytest.mark.parametrize("time_kept", [True, False])
def test_a_clock_that_was_ahead_once_does_not_open_later_messages(tmp_path, time_kept):
    host = Host(tmp_path)
    rows = _rows("first", 1, 9)
    rows[2]["timestamp"] = 5000.0
    host.session("first")
    host.say("first", rows)
    first = _engine(tmp_path, "first")
    ids = [first._store.append("first", {**rows[n - 1], "timestamp": None} if n == 3 and not time_kept else rows[n - 1])
           for n in (1, 2, 3, 4, 5, 7, 8, 6)]
    host.session("branch", "first")
    host.say("branch", rows[:6])
    assert _point(_engine(tmp_path, "branch")) == ids[4]


def test_a_later_message_of_the_same_second_stays_shut(tmp_path):
    host = Host(tmp_path)
    rows = _rows("first", 1, 8)
    rows[4]["timestamp"] = rows[2]["timestamp"]  # two of a person's messages, and Telegram counts whole seconds
    host.session("first")
    host.say("first", rows)
    first = _engine(tmp_path, "first")
    first.ingest(rows)
    host.session("branch", "first")
    host.say("branch", rows[:4] + _rows("branch", 107, 2))
    assert _point(_engine(tmp_path, "branch")) == _store_ids(first, "first")["first says 4"]


@pytest.mark.parametrize("other", [{"role": "assistant"}, {"tool_call_id": "b"}])
def test_the_copies_end_at_a_message_of_another_kind(tmp_path, other):
    host = Host(tmp_path)
    rows = [{"role": "tool", "content": f"first says {n}", "tool_call_id": "a", "timestamp": 1000.0 + n} for n in range(1, 7)]
    host.session("first")
    host.say("first", rows)
    first = _engine(tmp_path, "first")
    ids = [first._store.append("first", row) for row in rows]
    host.session("branch", "first")
    host.say("branch", [*rows[:3], {**rows[3], **other}, *rows[4:]])
    assert _point(_engine(tmp_path, "branch")) == ids[2]


@pytest.mark.parametrize("point, opens", [("own part", (True, True)), ("copied part", (True, False))])
def test_a_branch_of_a_branch_has_a_point_in_each_chat(chats, tmp_path, point, opens):
    host, first, branch, ids = chats
    rows = _rows("first", 1, 6) + _rows("branch", 107, 4)
    copied = rows[:8] if point == "own part" else rows[:4]  # Desktop: "branch from this message"
    host.session("second", "branch")
    host.say("second", copied + _rows("second", 207, 2))
    second = _engine(tmp_path, "second")
    second.ingest(_unstamped(copied) + _rows("second", 207, 2))
    early, late = _node(first, "first", ids[:4]), _node(first, "first", ids[4:6])
    assert tuple("expanded" in _expand(second, node_id=node) for node in (early, late)) == opens
    own = _store_ids(branch, "branch")
    mine = [_node(branch, "branch", [own[f"branch says {n}"]]) for n in (108, 109)]
    assert ["expanded" in _expand(second, node_id=node) for node in mine] == [point == "own part", False]
    assert "expanded" not in _expand(branch, node_id=_node(second, "second", [max(_store_ids(second, "second").values())]))


def test_summaries_that_moved_with_a_later_session_open(chats):
    """A compaction that starts a new session gives the first chat's summaries that session."""
    _host, first, branch, ids = chats
    node = _node(first, "first", ids[:3])
    first._dag.reassign_session_nodes("first", "elsewhere")
    answer = _expand(branch, node_id=node)
    assert _opened(answer) == [f"first says {n}" for n in (1, 2, 3)]
    assert answer["branch_point_store_id"] == ids[5]


def test_a_branch_that_goes_on_in_a_new_session(chats, tmp_path):
    host, first, _branch, ids = chats
    host.session("branch-2", "branch", names="first")  # Hermes carries the marker over to the session after a compaction
    host.say("branch-2", _rows("branch", 107, 6))
    later = _engine(tmp_path, "branch-2")
    later._record_rotation_predecessor("branch-2", "branch")
    assert "expanded" in _expand(later, node_id=_node(first, "first", ids[:6]))
    assert "error" in _expand(later, node_id=_node(first, "first", ids[:7]))


def test_messages_from_before_the_first_chat_changed_its_session(chats, tmp_path):
    host, first, _branch, ids = chats
    first._record_rotation_predecessor("next", "first")
    rows = _rows("next", 20, 4)
    host.session("next", "first", marker="_other")
    host.say("next", rows)
    following = _engine(tmp_path, "next")
    following.ingest(rows)
    host.session("late", "next")
    host.say("late", rows[:2])
    late = _engine(tmp_path, "late")
    own = _store_ids(following, "next")
    assert "expanded" in _expand(late, node_id=_node(first, "next", ids[:8]))
    assert "expanded" in _expand(late, node_id=_node(first, "next", [ids[7], own["next says 21"]]))
    assert "error" in _expand(late, node_id=_node(first, "next", [own["next says 22"]]))


def test_desktop_copies_the_messages_of_all_the_first_chats_sessions(chats, tmp_path):
    host, first, _branch, ids = chats
    first._record_rotation_predecessor("next", "first")
    old, new = _rows("first", 1, 8), _rows("next", 21, 4)
    host.session("next", "first", marker="_other")
    host.say("next", new)
    following = _engine(tmp_path, "next")
    following.ingest(new)
    host.session("late", "next")
    host.say("late", old + new[:2])
    late = _engine(tmp_path, "late")
    own = _store_ids(following, "next")
    assert _point(late) == _point(late, "next") == own["next says 22"]
    assert "expanded" in _expand(late, node_id=_node(first, "next", [*ids, own["next says 22"]]))
    assert "error" in _expand(late, node_id=_node(first, "next", [own["next says 23"]]))


def test_an_excluded_chat_is_never_opened(chats, tmp_path):
    _host, first, _branch, ids = chats
    node = _node(first, "first", ids[:3])
    first._record_rotation_predecessor("first", "oldest")
    for pattern in ("first", "telegram:fir*", "oldest"):
        engine = _engine(tmp_path, "branch", ignore_session_patterns=[pattern])
        assert _expand(engine, node_id=node) == {"error": NOT_FOUND.format(node)}
        assert "branch_point_store_id" not in json.loads(lcm_load_session({"session_id": "first"}, engine=engine))


@pytest.mark.parametrize("marker", ["_delegate_from", "_reset_from"])
def test_other_children_are_not_branches(chats, tmp_path, marker):
    host, first, _branch, ids = chats
    host.session("child", "first", marker=marker)
    host.say("child", _rows("first", 1, 6))
    node = _node(first, "first", ids[:3])
    assert _expand(_engine(tmp_path, "child"), node_id=node) == {"error": NOT_FOUND.format(node)}


def _payload(engine, session, text, call="call"):
    stored = maybe_externalize_payload(text, kind="tool_result", tool_call_id=call, session_id=session, role="tool",
                                       config=engine._config, hermes_home=engine._hermes_home, force=True)
    return stored["path"].name, stored["placeholder"]


@pytest.mark.parametrize("stored_as", ["file name", "full text"])
def test_the_file_of_a_large_tool_result_opens_up_to_the_point(tmp_path, stored_as):
    host = Host(tmp_path)
    host.session("first")
    first = _engine(tmp_path, "first")
    texts = ["result before " * 40, "result after " * 40]
    refs, notes = zip(*(_payload(first, "first", text) for text in texts))  # some providers use one call id again and again
    rows = [{"role": "tool", "content": notes[n] if stored_as == "file name" else texts[n], "tool_call_id": "call",
             "timestamp": 2000.0 + n} for n in (0, 1)]
    for row in rows:
        first._store.append("first", row)
    host.say("first", rows)
    host.session("branch", "first")
    host.say("branch", rows[:1])
    branch = _engine(tmp_path, "branch")
    answer = _expand(branch, externalized_ref=refs[0])
    assert (answer["content"], answer["session_id"]) == (texts[0], "first")
    assert answer["branch_point_store_id"] == min(_store_ids(first, "first").values())
    assert _expand(branch, externalized_ref=refs[1])["error"].startswith(
        f"Externalized payload {refs[1]} not found in current session; this chat was branched from session first")
    assert _expand(first, externalized_ref=refs[1])["content"] == texts[1]


@pytest.mark.parametrize("where", ["another chat", "outside this profile"])
def test_a_file_from_elsewhere_stays_shut(chats, tmp_path, where):
    """Its name in the first chat is not enough."""
    host, first, branch, ids = chats
    ref, note = _payload(first, "first", "result " * 40)
    first._store._conn.execute("UPDATE messages SET content = ? WHERE store_id = ?", (note, ids[0]))
    first._store._conn.commit()
    assert "content" in _expand(branch, externalized_ref=ref)
    path = next(tmp_path.rglob(ref))
    if where == "another chat":
        path.write_text(json.dumps({**json.loads(path.read_text()), "session_id": "someone else"}))
    else:
        (tmp_path / "elsewhere").mkdir()
        path.symlink_to(path.rename(tmp_path / "elsewhere" / ref))
    assert "error" in _expand(branch, externalized_ref=ref)


@pytest.mark.parametrize("lost", ["times", "chat"])
def test_where_the_point_is_unknown_the_answer_names_the_chat(chats, lost):
    """Messages stored by a version that kept no times, or a first chat that was deleted in Hermes."""
    host, first, branch, ids = chats
    if lost == "times":
        first._store._conn.execute("UPDATE messages SET observed_at = NULL WHERE session_id = 'first'")
        first._store._conn.commit()
    else:
        host.run("DELETE FROM messages WHERE session_id = 'first'")
        host.run("DELETE FROM sessions WHERE id = 'first'")
        host.run("UPDATE sessions SET parent_session_id = NULL")
    node = _node(first, "first", ids[:3])
    assert _expand(branch, node_id=node)["error"] == NOT_FOUND.format(node) + (
        "; this chat was branched from session first: read its messages with lcm_load_session(session_id='first')")
    assert "expanded" in _expand(branch, node_id=node, session_id="first")


def test_an_ordinary_chat_gets_the_same_answers(chats, tmp_path):
    host, first, branch, ids = chats
    other = max(_store_ids(branch, "branch").values())
    foreign = _node(branch, "branch", [other])

    def named():
        return [lcm_load_session({"session_id": sid}, engine=first) for sid in ("first", "branch")] + [
            lcm_expand(args, engine=first) for args in ({"store_id": other}, {"node_id": foreign, "session_id": "branch"})]

    before = named()
    assert not any("branch_point" in answer for answer in before)
    for ref in ({"node_id": foreign}, {"node_id": 987}, {"externalized_ref": "none.json"}):
        kind = f"Node {ref['node_id']}" if "node_id" in ref else "Externalized payload none.json"
        assert _expand(first, **ref) == {"error": f"{kind} not found in current session"}
    assert _point(first, "branch") == "no point"


@pytest.mark.parametrize("missing", ["file", "table", "column", "readable marker", "way to ask", "store file"])
def test_nothing_to_ask_is_an_ordinary_not_found(chats, missing, monkeypatch):
    """Nothing in Hermes' database can ever answer here: the sentences of before, and no "try again"."""
    host, first, branch, ids = chats
    if missing == "file":
        host.path.unlink()
    elif missing == "table":
        host.run("DROP TABLE sessions")
    elif missing == "column":
        host.run("ALTER TABLE sessions RENAME COLUMN model_config TO other")
    elif missing == "readable marker":
        host.run("UPDATE sessions SET model_config = '{'")
    elif missing == "way to ask":
        monkeypatch.setattr(branch, "_state_db_path", None)
    else:
        monkeypatch.setattr(branch._store, "db_path", "nowhere.db")
    assert _expand(branch, node_id=987) == {"error": NOT_FOUND.format(987)}
    assert _expand(branch, externalized_ref="none.json") == {
        "error": "Externalized payload none.json not found in current session"}
    assert _point(branch) == "no point"


@pytest.mark.parametrize("trouble", ["locked", "damaged"])
def test_a_failed_look_says_so(chats, trouble, monkeypatch):
    host, first, branch, ids = chats
    said = "could not check whether this chat is a branch of another one, try again"
    monkeypatch.setattr(expand_tools, "_BRANCH_LOOK_S", 0.05)
    lock = sqlite3.connect(host.path, isolation_level=None)
    if trouble == "locked":
        lock.execute("BEGIN EXCLUSIVE")
    else:
        host.path.write_bytes(b"not a database, and longer than its header " * 9)
    assert _expand(branch, node_id=987) == {"error": f"{NOT_FOUND.format(987)}; {said}"}
    page = json.loads(lcm_load_session({"session_id": "first"}, engine=branch))
    assert page["branch_point_error"] == said and page["messages"] and "branch_point_store_id" not in page
    assert "branch_point_error" not in json.loads(lcm_load_session({"session_id": "branch"}, engine=branch))
    lock.close()


def test_the_look_only_reads_and_waits_one_second(chats, monkeypatch):
    _host, _first, branch, _ids = chats
    calls, connect = [], sqlite3.connect
    monkeypatch.setattr(sqlite3, "connect", lambda *a, **k: calls.append((a, k)) or connect(*a, **k))
    assert len(expand_tools._branch_origins(branch)) == 1
    [((address,), options)] = [call for call in calls if "state.db" in str(call[0][0])]  # LCM-X's own threads connect too
    assert address.endswith("state.db?mode=ro") and options == {"uri": True, "timeout": 1.0}


def test_a_slow_look_ends_after_its_time(chats, monkeypatch):
    host, first, branch, ids = chats
    host.say("first", _rows("first", 5000, 3000))
    host.say("branch", _rows("first", 5000, 3000))
    monkeypatch.setattr(expand_tools, "_BRANCH_LOOK_S", 0.0)
    assert _expand(branch, node_id=_node(first, "first", ids[:2]))["error"].endswith("try again")


def test_only_a_call_that_leaves_its_own_chat_looks_into_hermes(chats, tmp_path, monkeypatch):
    _host, first, branch, ids = chats
    earlier = _engine(tmp_path, "before")
    earlier.ingest(_rows("before", 50, 2))
    branch._record_rotation_predecessor("branch", "before")
    ref, note = _payload(earlier, "before", "result " * 40)
    earlier._store.append("before", dict(role="tool", tool_call_id="call", content=note))
    own = _store_ids(branch, "branch")["branch says 108"]
    node = _node(branch, "branch", [own])
    monkeypatch.setattr(expand_tools, "_branch_origins", lambda engine: pytest.fail("looked without need"))
    rows = _rows("branch", 107, 6)
    branch.should_compress_preflight(rows)
    branch.ingest(rows)
    branch.should_compress(20_000)
    for call in ({"node_id": node}, {"store_id": own}, {"externalized_ref": ref}, {"node_id": node, "session_id": "branch"},
                 {"store_id": min(_store_ids(earlier, "before").values())}):
        assert "error" not in _expand(branch, **call)
    for sid in ("branch", "before"):
        lcm_load_session({"session_id": sid}, engine=branch)
