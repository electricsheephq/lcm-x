"""#3809: a chat made with Hermes' ``/branch`` opens the first chat's messages up to the branching point.

Hermes' database is made by hand here: its marker in the branch's row, and copies that keep time, role and tool call."""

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


def test_messages_that_share_a_time_do_not_move_the_point(tmp_path):
    host = Host(tmp_path)
    rows = _rows("first", 1, 6)
    rows[4]["timestamp"] = rows[3]["timestamp"]  # a person's message, stamped like the reply before it
    host.session("first")
    host.say("first", rows)
    first = _engine(tmp_path, "first")
    first.ingest(rows)
    host.session("branch", "first")
    host.say("branch", rows[:4] + _rows("branch", 107, 1) + rows[5:])  # a delivery that came to both chats at once
    branch = _engine(tmp_path, "branch")
    ids = _store_ids(first, "first")
    assert json.loads(lcm_load_session({"session_id": "first"}, engine=branch))["branch_point_store_id"] == ids["first says 4"]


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
    """A compaction that starts a new session, and ``/new``, give the first chat's summaries another session."""
    _host, first, branch, ids = chats
    node = _node(first, "first", ids[:3])
    first._dag.reassign_session_nodes("first", "elsewhere")
    assert _opened(_expand(branch, node_id=node)) == [f"first says {n}" for n in (1, 2, 3)]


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


def test_an_excluded_chat_is_never_opened(chats, tmp_path):
    _host, first, _branch, ids = chats
    node = _node(first, "first", ids[:3])
    for pattern in ("first", "telegram:fir*"):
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
    host.path.write_bytes(b"not a database, and longer than its header " * 9)
    assert named() == before
    assert _expand(first, node_id=foreign)["error"] == NOT_FOUND.format(foreign) + (
        "; could not check whether this chat is a branch of another one, try again")
    host.path.unlink()
    assert named() == before
    assert _expand(first, node_id=foreign) == {"error": NOT_FOUND.format(foreign)}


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
    ref, _note = _payload(earlier, "before", "result " * 40)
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
