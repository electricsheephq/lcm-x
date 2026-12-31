"""lcm_recent and the other chats of the same person (issue 3280): made-up stores, the real engine."""

import base64
import json
import re
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from hermes_lcm import day_sources, recent, tools
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryNode
from hermes_lcm.engine import LCMEngine
from hermes_lcm.externalize import _build_externalized_placeholder
from hermes_lcm.reconcile import _PRESERVED_OBJECTIVE_CONTEXT_PREFIX

NOON = datetime.now(timezone.utc).replace(hour=12, minute=0, second=0, microsecond=0) - timedelta(days=1)


@pytest.fixture(autouse=True)
def same_day():
    """NOON is yesterday's noon at the import. A run that passes midnight UTC has another yesterday from there on."""
    if (datetime.now(timezone.utc) + timedelta(seconds=20)).date() != (NOON + timedelta(days=1)).date():
        pytest.skip("midnight UTC is too close or has passed since the import")


DM, DM_TWO = "agent:main:telegram:dm:1001", "agent:main:telegram:dm:2002"
GROUP = "agent:main:telegram:group:-100777"
ONE, TWO = "telegram:1001", "telegram:2002"
WINDOW = dict(key="agent:main:local:dm:w1", platform="desktop")  # /new goes on under the key of the window.


# What Hermes' gateway notes as the author of the person's own turn (gateway/run_turn_runner.py, parse_turn_author).
PERSON = {"id": "uid:501", "name": None, "is_bot": False}


class Chats:
    def __init__(self, path, **config):
        self.path = path
        self.config = LCMConfig(database_path=str(path / "lcm.db"), embeddings_enabled=False, **config)
        self.engine = LCMEngine(config=self.config, hermes_home=str(path))
        with sqlite3.connect(path / "state.db") as host:
            host.execute("CREATE TABLE IF NOT EXISTS sessions "
                         "(id TEXT PRIMARY KEY, parent_session_id TEXT, source TEXT, created_source TEXT, model_config TEXT, "
                         "started_at REAL, handoff_state TEXT)")
            host.execute("CREATE TABLE IF NOT EXISTS messages (id INTEGER PRIMARY KEY, session_id TEXT, role TEXT)")

    def hermes(self, *rows):
        """(id, parent, source, model_config) as Hermes keeps them."""
        with sqlite3.connect(self.path / "state.db") as host:
            host.executemany("INSERT INTO sessions (id, parent_session_id, source, model_config) VALUES (?, ?, ?, ?)", rows)

    def say(self, session, *texts, key=None, platform="cli", sender=None, at=NOON, stored=None, roles=("user", "assistant")):
        ids = []
        for n, text in enumerate(texts):
            store_id = self.engine._store.append(
                session, {"role": roles[n % len(roles)], "content": text}, source=platform, conversation_id=key or session)
            sent = at.timestamp() + 60 * n
            who = (sender, "gateway_principal") if sender and roles[n % len(roles)] == "user" else (None, None)
            with self.engine._store.connection as conn:
                conn.execute("UPDATE messages SET timestamp=?, ingested_at=?, observed_at=?, sender_id=?, sender_source=? WHERE store_id=?",
                             (*[(stored or at).timestamp() + 60 * n] * 2, sent, *who, store_id))
            ids.append(store_id)
        return ids

    def summary(self, session, text, ids, at=NOON):
        self.engine._dag.add_node(SummaryNode(
            session_id=session, summary=text, source_ids=ids, source_type="messages", depth=0, token_count=9, source_token_count=90,
            created_at=at.timestamp(), earliest_at=at.timestamp(), latest_at=at.timestamp() + 60 * len(ids)))

    def start(self, session="new", key=None, platform="cli", sender=None):
        kwargs = {"conversation_id": key} if key else {}
        self.engine.on_session_start(session, platform=platform, context_length=200000, hermes_home=str(self.path), **kwargs)
        self.say(session, "what did we do yesterday?", key=key, platform=platform, sender=sender, at=datetime.now(timezone.utc))

    def call(self, agent, period="yesterday", **args):
        """Hermes' tool executor hands its agent on, so that stands on the call stack."""
        return tools.lcm_recent({"period": period, **args}, engine=self.engine)

    def agent(self, **turn):
        return SimpleNamespace(**{"session_id": self.engine.current_session_id, "_user_id": PERSON["id"], "_turn_author": PERSON,
                                  "_turn_display_kind": None, **turn})

    def ask(self, period="yesterday", turn=None, **args):
        answer = self.call(self.agent(**turn or {}), period, **args)
        assert len(answer) <= tools._LCM_RECENT_MAX_RESPONSE_CHARS
        return json.loads(answer)


def _launched(monkeypatch, mark):
    """What the running turn is to Hermes' gateway (gateway/session_finite.py): True if an agent started it with `hermes chat -q`."""
    monkeypatch.setitem(sys.modules, "gateway.session_finite", mark if mark is None else SimpleNamespace(hermes_launched_turn=lambda: mark))


@pytest.fixture(autouse=True)
def hermes(monkeypatch):
    _launched(monkeypatch, False)
    monkeypatch.setattr(recent, "monotonic", lambda: 0.0)  # On a slow machine the half second ends an answer early. Tests about time set it.


@pytest.fixture
def chats(tmp_path):
    return Chats(tmp_path)


def _sessions(answer):
    return [chat["load_rest"][0]["session_id"] for chat in answer.get("other_chats", [])]


# The honest answer.

@pytest.mark.parametrize("period", ["yesterday", "7d", "month", f"date:{NOON.date()}"])
def test_a_day_with_other_chats_is_never_called_empty(chats, period):
    chats.say("old", "we fixed the heron pump", "done")
    chats.start()
    if period == "month" and NOON.month != datetime.now(timezone.utc).month:
        pytest.skip("yesterday was another month")
    answer = chats.ask(period)
    assert answer["other_chats_note"].startswith("This window also has 1 other chat (2 messages) on this computer")
    day = NOON.date().isoformat()
    ranges = answer.get("empty_ranges", [])
    assert not any(item["start"] <= day <= item["end"] for item in ranges)


def test_the_named_call_brings_exactly_the_counted_messages(chats):
    chats.say("old", "one", "two", "three")
    chats.start()
    chat = chats.ask()["other_chats"][0]
    call = dict(chat["load_rest"][0])
    loaded = json.loads(getattr(tools, call.pop("tool"))(call, engine=chats.engine))
    assert loaded["total_messages"] == chat["messages"] == 3
    assert [row["content"] for row in loaded["messages"]] == ["one", "two", "three"]


def test_a_message_stored_later_counts_for_the_day_it_was_said(chats):
    chats.engine._store._ensure_identity_anchor_schema()  # The first message with a host time makes this index.
    chats.say("moved", "an imported word", stored=NOON + timedelta(hours=13))
    chats.start()
    assert _sessions(chats.ask()) == ["moved"]


def test_a_store_without_other_chats_keeps_its_answer(chats):
    chats.start()
    assert "other_chats_note" not in chats.ask() and "other_chats" not in chats.ask("7d")


@pytest.mark.parametrize("error", [recent._RecentQueryDeadline, sqlite3.OperationalError, ValueError])
def test_a_cut_read_is_said_and_calls_no_day_empty(chats, monkeypatch, error):
    chats.say("old", "we fixed the heron pump")
    chats.start()

    def cut(*args):
        raise error

    monkeypatch.setattr(recent, "_window_sessions", cut)
    answer = chats.ask("7d")
    assert "Not everything was looked at" in answer["other_chats_note"]
    assert answer["coverage"] == "incomplete" and answer["incomplete_reasons"] == ["other_chats"]
    assert answer["empty_ranges"] == [] and [(item["days"], item["reason"]) for item in answer["unknown_ranges"]] == [(6, "other_chats")]


@pytest.fixture
def slow_clock(monkeypatch):
    """Every look at the clock costs a millisecond, so half a second is over after 500 of them."""
    ticks = iter(range(10**9))
    monkeypatch.setattr(recent, "monotonic", lambda: next(ticks) / 1000)


def test_a_cut_read_keeps_the_text_of_the_newest_chats(chats, slow_clock):
    for n in range(6):
        chats.say(f"old{n}", f"heronword{n}", *["filler"] * 90, at=NOON - timedelta(hours=2 * n))
    chats.start()
    answer = chats.ask()
    assert "heronword0" in answer["other_chats"][0]["content"] and "heronword5" not in json.dumps(answer)
    assert "Not everything was looked at" in answer["other_chats_note"]


def test_the_search_for_later_stored_messages_leaves_time_for_the_chats(chats, slow_clock):
    chats.engine._store._ensure_identity_anchor_schema()
    chats.say("imported", *["old word"] * 600, at=NOON - timedelta(hours=11), stored=NOON + timedelta(hours=13))
    chats.say("old", "we fixed the heron pump")
    chats.start()
    answer = chats.ask()
    assert "we fixed the heron pump" in json.dumps(answer) and "Not everything was looked at" in answer["other_chats_note"]


def test_many_chats_are_counted_and_only_some_named(chats):
    for n in range(60):
        chats.say(f"old{n:02}", f"word {n} " + "long talk " * 200, at=NOON - timedelta(minutes=5 * n))
    chats.start()
    answer = chats.ask("7d")
    assert "60 other chats (60 messages)" in answer["other_chats_note"]
    assert f"{60 - len(answer['other_chats'])} did not fit" in answer["other_chats_note"]
    assert _sessions(answer)[0] == "old00" and answer["coverage"] == "incomplete"


# Whose chats.

def _never(chats, *words, periods=("yesterday", "7d")):
    for period in periods:
        answer = json.dumps(chats.ask(period))
        assert not [word for word in words if word in answer]


# Every platform Hermes has a key for (gateway/config.py and plugins/platforms), an unknown app, and the ids they use.
PLATFORMS = ("telegram", "discord", "whatsapp", "whatsapp_cloud", "slack", "signal", "mattermost", "matrix", "email", "sms", "api_server",
             "bluebubbles", "relay", "webhook", "msgraph_webhook", "a2a", "buzz", "google_chat", "irc", "line", "ntfy", "photon", "raft", "simplex", "teams", "webui")
IDS = {"api_server": "webui:alice", "teams": "a:1me", "slack": "T0AAA:D0CCC", "matrix": "!room:host", "google_chat": "spaces/AAA", "email": "one@example.org"}
KINDS = ("dm", "group", "channel", "thread")


def _place(platform, kind="dm"):
    return dict(key=f"agent:main:{platform}:{kind}:{IDS.get(platform, '1001')}", platform=platform, sender=f"{platform}:api")


VIEWERS = {  # Neither at the computer nor in a conversation that Hermes has a key for, and a helper.
    "no key": dict(platform="webui"), "no platform": dict(platform=""), "a messenger without a key": dict(platform="telegram"),
    **{f"{platform} {kind}": _place(platform, kind) for platform in ("webhook", "msgraph_webhook") for kind in KINDS},
}


def _statements(chats, period):
    seen, conn = [], chats.engine._dag.connection
    conn.set_trace_callback(seen.append)
    answer = chats.ask(period)
    conn.set_trace_callback(None)
    return answer, seen


def test_sending_time_schema_is_read_once_for_a_week_with_other_sessions(chats):
    for i in range(5):
        chats.say(f"past{i}", f"session number {i}", at=NOON - timedelta(days=i))
    chats.start()
    answer, statements = _statements(chats, "7d")
    checks = [sql for sql in statements if sql == "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'message_relations'"]
    assert len(answer["other_chats"]) == 5
    assert len(checks) == 1


@pytest.mark.parametrize("viewer", VIEWERS.values(), ids=VIEWERS)
def test_without_a_key_of_hermes_nothing_changes(tmp_path, monkeypatch, viewer):
    """The same bytes and the same SQL statements as with the switch off, which is the answer of before."""
    monkeypatch.setattr(recent, "monotonic", lambda: 0.0)  # The time that is left stands in a statement.
    chats = Chats(tmp_path, temporal_rollups_enabled=False)  # A background build would change the statements.
    chats.engine._store._ensure_identity_anchor_schema()
    first = viewer.get("key", "x:1").rsplit(":", 1)[0]
    others = [dict(), dict(platform="desktop"), dict(key="agent:main:local:dm:local-9", platform="desktop"), dict(platform=""),
              dict(key=DM_TWO, platform="telegram", sender=TWO), dict(key=GROUP + "8", platform="telegram", sender=TWO), viewer,
              *({**viewer, "key": key} for key in (first, first + ":bob", viewer.get("key", "x") + ":55", viewer.get("key", "x") + "7"))]
    for n, other in enumerate(others):
        for back in (0, 1, 3):
            at = NOON - timedelta(days=back)
            chats.summary(f"other{n}", "a summary", chats.say(f"other{n}", "one word", "another", "a third", at=at, **other)[:2], at=at)
    chats.say("new", "a word of the running chat", **viewer)
    chats.start(**viewer)
    periods = ("yesterday", "today", "7d", "month", f"date:{NOON.date()}")

    def ask():
        answers = [_statements(chats, period) for period in periods]
        # A running day ends now, and so do the statements that read it.
        return re.sub(r"[0-9]{10}[.][0-9]+|[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9:.]+Z", "", json.dumps(answers))

    after = ask()
    assert "a word of the running chat" in after and "other_chats" not in after
    chats.config.recent_other_chats = False
    assert ask() == after


# Who asks. The platform says only where the agent runs.

BOT = {"id": "bot:other-machine/helper", "name": "helper", "is_bot": True}


def _as_before(chats, call):
    """This call gets the answer with the switch off, and the person gets the other chat."""
    assert _sessions(chats.ask()) == ["desk"]
    answer = call()
    chats.config.recent_other_chats = False
    assert answer == json.dumps(chats.ask()) and "ownersecret" not in answer
    chats.config.recent_other_chats = True


@pytest.mark.parametrize("viewer", [WINDOW, dict()])
def test_another_agent_that_asks_in_a_local_chat_does_not_see_the_others(chats, viewer):
    """`hermes peer dm` puts another machine's question into the Bot Chat, which is a Desktop chat of the person."""
    chats.say("desk", "ownersecret")
    chats.start("botchat", **viewer)
    _as_before(chats, lambda: json.dumps(chats.ask(turn=dict(_turn_author=BOT))))


@pytest.mark.parametrize("turn", [
    dict(), dict(_turn_author=None), dict(_turn_author=None, _user_id=None), dict(_turn_author={**PERSON, "id": None, "name": "Ada"}),
])
def test_the_persons_own_turn_sees_the_others(chats, turn):
    chats.say("desk", "deskword")
    chats.start()
    assert _sessions(chats.ask(turn=turn)) == ["desk"]


@pytest.mark.parametrize("turn", [
    dict(_turn_display_kind="internal_notification"), dict(_turn_display_kind="internal_notification", _turn_author=None),
    dict(_turn_author={**PERSON, "id": "somebody-else"}), dict(_user_id=None), dict(_turn_author={**PERSON, "is_bot": True}),
    dict(_turn_author={"id": None, "name": "helper", "is_bot": True}),
])
def test_a_turn_that_hermes_starts_or_somebody_else_writes_does_not_see_the_others(chats, turn):
    """A result that wakes the chat, a scheduled question and a `peer dm` typed by hand carry the person's id and a display kind."""
    chats.say("desk", "ownersecret")
    chats.start()
    _as_before(chats, lambda: json.dumps(chats.ask(turn=turn)))


@pytest.mark.parametrize("mark", [True, None])
def test_a_chat_that_an_agent_starts_does_not_see_the_others(chats, monkeypatch, mark):
    """The agent of a group runs `hermes chat -q` in its terminal and answers in the group. None: a Hermes without that mark."""
    chats.say("desk", "ownersecret")
    chats.start()

    def ask():
        with monkeypatch.context() as patch:
            _launched(patch, mark)
            return json.dumps(chats.ask())
    _as_before(chats, ask)


def test_a_kanban_worker_does_not_see_the_others(chats, monkeypatch):
    chats.say("desk", "ownersecret")
    chats.start("card")

    def worker():
        with monkeypatch.context() as patch:
            patch.setenv("HERMES_KANBAN_TASK", "t_7")
            return json.dumps(chats.ask())
    _as_before(chats, worker)


@pytest.mark.parametrize("agent", [
    None, SimpleNamespace(session_id="new"), SimpleNamespace(session_id="new", _turn_author=None),
    SimpleNamespace(session_id="another", _turn_author=None, _turn_display_kind=None),
])
def test_without_hermes_word_on_who_asks_the_answer_is_the_one_of_before(chats, agent):
    chats.say("desk", "ownersecret")
    chats.start()
    _as_before(chats, lambda: json.dumps(json.loads(chats.call(agent))))


def test_the_agent_is_found_in_the_thread_that_runs_the_tool(chats):
    """Hermes runs each tool call in a thread of its own, some from a method of the agent."""
    class Agent(SimpleNamespace):
        def invoke(self, *_):
            return tools.lcm_recent({"period": "yesterday"}, engine=chats.engine)

    chats.say("desk", "deskword")
    chats.start()
    with ThreadPoolExecutor(1) as pool:
        for call in (lambda agent=chats.agent(): Agent.invoke(None), Agent(**vars(chats.agent())).invoke):
            assert _sessions(json.loads(pool.submit(call).result())) == ["desk"]


def test_a_chat_that_moves_into_a_messenger_loses_the_other_chats(chats):
    chats.say("desk", "deskword")
    chats.start()
    assert _sessions(chats.ask()) == ["desk"]
    chats.start(key=GROUP, platform="telegram")  # Hermes' /handoff: the same session under the key of the group.
    _never(chats, "deskword", "\"desk\"", "\"other_chats\"")


@pytest.mark.parametrize("platform", ["a2a", "bot_room"])
def test_a_peer_or_a_room_hosted_as_local_is_not_the_local_user(chats, platform):
    chats.say("desk", "ownersecret", key="agent:main:local:dm:local-1", platform="desktop")
    chats.say("peer", "peerword", key="agent:main:local:dm:local-3", platform=platform)
    chats.start(key="agent:main:local:dm:local-2", platform=platform)
    _never(chats, "ownersecret", "\"desk\"", "peerword")
    chats.start("mydesk", key="agent:main:local:dm:local-4", platform="desktop")
    answer = chats.ask()
    assert _sessions(answer) == ["desk"] and "peerword" not in json.dumps(answer)


def test_an_old_row_without_a_platform_does_not_hide_a_local_chat(chats):
    chats.say("desk", "an old word", key="an older id", platform="", at=NOON - timedelta(days=40))
    chats.say("desk", "deskword")
    with chats.engine._store.connection as conn:
        conn.execute("UPDATE messages SET source = '' WHERE content = 'an old word'")
    chats.start()
    assert _sessions(chats.ask()) == ["desk"]


def test_a_session_said_on_two_platforms_under_one_id_is_only_counted(chats):
    chats.say("both", "phoneword", platform="telegram")
    chats.say("both", "deskword", at=NOON + timedelta(minutes=5))
    chats.start()
    _never(chats, "phoneword", "deskword", "\"both\"")
    assert "Not listed: 1 other chat (2 messages)" in chats.ask()["other_chats_note"]


@pytest.mark.parametrize("cut", [False, True])
@pytest.mark.parametrize("group", ["before the window", "after the window", "in the session it goes on from", "in the chat it was copied from"])
def test_a_local_chat_that_was_a_group_at_another_time_is_only_counted(tmp_path, monkeypatch, group, cut):
    """Its summary reaches further than the window. Only the person at the computer asks, but a group's words are not theirs."""
    chats = Chats(tmp_path, temporal_rollups_enabled=False)
    chats.engine._store._ensure_identity_anchor_schema()
    linked = group.startswith("in the")
    at = NOON + timedelta(hours=12, minutes=1) if group == "after the window" else NOON - timedelta(days=1)
    ids = chats.say("first" if linked else "mixed", "GROUPRAW", "x", key=GROUP, platform="telegram", sender=TWO, at=at)
    ids += chats.say("mixed", "deskone", "desktwo", **WINDOW)
    chats.summary("mixed", "GROUPSUMMARY of both places", ids)
    if group == "in the session it goes on from":
        chats.engine._store.write_metadata_json(["rotation_predecessor_session:mixed"], json.dumps("first"))
    elif linked:
        chats.hermes(("first", None, "desktop", None), ("mixed", "first", "desktop", json.dumps({"_branched_from": "first"})))
    chats.say("plain", "plainword")
    chats.start(**{**WINDOW, "key": "agent:main:local:dm:w2"})
    if cut:  # The search for the chats ran out of time and says so; it did not see the group.
        find = recent._window_sessions

        def search(conn, others, *args):
            found = find(conn, others, *args)
            others.cut, others.elsewhere = True, set()
            return found
        monkeypatch.setattr(recent, "_window_sessions", search)
    _never(chats, "GROUPSUMMARY", "GROUPRAW", periods=("yesterday",))
    answer = chats.ask()
    assert _sessions(answer) == ["plain"] and "Not listed: 1 other chat (2 messages)" in answer["other_chats_note"]


@pytest.mark.parametrize("way", ["a branch", "a branch of a branch", "a compaction after the branch", "a first chat that Hermes deleted"])
def test_a_branch_of_a_group_that_was_never_stored_is_only_counted(chats, way):
    """The group is older than LCM-X or ignored. Only Hermes' database says where the copied words were said."""
    chats.engine._store._ensure_identity_anchor_schema()
    rows = [("group", None, "telegram", None), ("branch", "group", "cli", json.dumps({"_branched_from": "group"})),
            ("own", None, "cli", None), ("fork", "own", "cli", json.dumps({"_branched_from": "own"}))]
    last = "branch"
    if way == "a branch of a branch":
        last = "second"
        rows.append(("second", "branch", "cli", json.dumps({"_branched_from": "branch"})))
    elif way == "a compaction after the branch":
        last = "goes on"
        rows.append(("goes on", "branch", "cli", None))
        chats.engine._store.write_metadata_json(["rotation_predecessor_session:goes on"], json.dumps("branch"))
    elif way == "a first chat that Hermes deleted":
        del rows[0]
    chats.hermes(*rows)
    chats.say(last, "GROUPWORD that the branch copied", "x")
    chats.say("fork", "deskword")
    chats.start()
    _never(chats, "GROUPWORD", f"\"{last}\"")
    answer = chats.ask()
    assert _sessions(answer) == ["fork"] and "Not listed: 1 other chat (2 messages)" in answer["other_chats_note"]


@pytest.mark.parametrize("database", ["none", "unreadable", "no table", "locked"])
def test_without_hermes_database_the_others_are_only_counted(chats, database):
    """Each of them could be a branch of a group."""
    chats.say("desk", "deskword", "deskanswer")
    chats.say("phone", "phoneword", platform="telegram")
    chats.start()
    assert _sessions(chats.ask()) == ["desk"]
    state, lock = chats.path / "state.db", None
    if database == "locked":
        lock = sqlite3.connect(state, isolation_level=None)
        lock.execute("BEGIN EXCLUSIVE")
    else:
        state.unlink()
    if database == "unreadable":
        state.write_bytes(b"not a database, " * 64)
    elif database == "no table":
        sqlite3.connect(state).execute("CREATE TABLE other (id)")
    _never(chats, "deskword", "\"desk\"")
    answer = chats.ask()
    assert "Not listed: 2 other chats (3 messages) from messengers or other apps, or not checked for words from there." in answer["other_chats_note"]
    assert answer["coverage"] == "incomplete" and "other_chats" not in answer
    if lock:
        lock.close()


def test_the_look_into_hermes_database_ends_with_its_share_of_the_time(chats, monkeypatch):
    clock, look = [0.0], tools._expand_tools._branch_step

    def slow(*args):
        clock[0] += 0.02
        return look(*args)
    for n in range(20):
        chats.say(f"old{n}", f"heronword{n}", at=NOON - timedelta(minutes=10 * n))
        chats.say(f"phone{n}", "phoneword", at=NOON + timedelta(minutes=10), platform="telegram")  # Newer, but looked up last.
    chats.start()
    monkeypatch.setattr(recent, "monotonic", lambda: clock[0])
    monkeypatch.setattr(tools._expand_tools, "_branch_step", slow)
    answer = chats.ask()
    assert clock[0] <= 0.28 and _sessions(answer)[0] == "old0" and "heronword12" in json.dumps(answer) and "heronword13" not in json.dumps(answer)
    assert "Not listed: 27 other chats (27 messages)" in answer["other_chats_note"] and "not checked" in answer["other_chats_note"]


@pytest.mark.parametrize("other", [
    dict(key=DM_TWO, platform="telegram", sender=TWO), dict(key=DM_TWO, platform="telegram"), dict(key=GROUP, platform="telegram", sender=TWO),
    dict(platform="telegram"), dict(platform=""),
])
def test_the_only_messenger_person_is_not_taken_for_the_local_user(chats, other):
    chats.say("phone", "phonesecret", **other)
    chats.start()
    _never(chats, "phonesecret", "phone\"")
    answer, day = chats.ask("7d"), NOON.date().isoformat()
    assert "Not listed: 1 other chat (1 message) from messengers or other apps." in answer["other_chats_note"]
    assert "If the person agrees, search them with lcm_grep" in answer["other_chats_note"]
    assert answer["coverage"] == "incomplete" and not any(r["start"] <= day <= r["end"] for r in answer["empty_ranges"])


@pytest.mark.parametrize("platform", ["cli", "desktop", "tui", "acp", "gui", "local"])
def test_every_local_surface_is_a_local_chat(chats, platform):
    chats.say("old", "heron", platform=platform)
    chats.say("keyed", "otter", key="agent:main:local:dm:local-1", platform=platform)
    chats.start(platform=platform)
    assert sorted(_sessions(chats.ask())) == ["keyed", "old"]


def test_the_search_named_for_unlisted_chats_works_as_printed(chats):
    chats.say("phone", "phoneword", platform="telegram")
    chats.start()
    note = chats.ask()["other_chats_note"]
    bounds = {name: note.split(f"{name}='")[1].split("'")[0] for name in ("time_from", "time_to")}
    found = json.loads(tools.lcm_grep({"query": "phoneword", "session_scope": "all", **bounds}, engine=chats.engine))
    assert [hit["session_id"] for hit in found["results"]] == ["phone"]


def test_another_profile_in_the_same_store_is_not_seen(chats):
    chats.say("work", "workword", key="agent:work:local:dm:7")
    chats.start(key="agent:main:local:dm:8")
    _never(chats, "workword", "\"work\"")


def test_helper_runs_and_ignored_sessions_are_not_chats(tmp_path):
    chats = Chats(tmp_path, ignore_session_patterns=["skip*"], stateless_session_patterns=["quiet*"])
    chats.say("cron_7_20261224_0900", "helperword", platform="cron")
    chats.say("child", "helperword", platform="subagent")
    chats.say("bg_101500_aa11bb", "helperword")
    chats.say("linked", "helperword")
    chats.engine._store.record_session_lineage("linked", "old", source="subagent_start")
    chats.say("skip1", "helperword")
    chats.say("quiet1", "helperword")
    chats.start()
    answer = chats.ask()
    assert "helperword" not in json.dumps(answer) and "other_chats_note" not in answer


@pytest.mark.parametrize("session", ["cron_7_20261224_0900", "lcm-sidecar:1", "bg_101500_aa11bb", "preview_ab12cd"])
def test_a_helper_is_known_by_its_id_alone(chats, session):
    chats.say(session, "helperword")
    chats.start()
    assert _sessions(chats.ask()) == []


@pytest.mark.parametrize("platform", ["cron", "subagent", "curator", "batch", "webhook", "msgraph_webhook"])
def test_a_helper_is_known_by_its_platform_alone(chats, platform):
    chats.say("run", "helperword", platform=platform)
    chats.start()
    assert "other_chats_note" not in chats.ask()


def test_a_fork_is_a_chat(chats):
    chats.say("branch", "heron")
    chats.engine._store.record_session_lineage("branch", "old", source="x", child_role="fork")
    chats.start()
    assert _sessions(chats.ask()) == ["branch"]


@pytest.mark.parametrize("session, platform", [("bg_101500_aa11bb", "cli"), ("cron_7_20261224_0900", "cron"), ("child", "subagent")])
def test_a_helper_run_sees_no_chats(chats, session, platform):
    chats.say("old", "chatword")
    chats.start(session, platform=platform)
    _never(chats, "chatword")


# The reach.

def test_the_words_of_short_chats_stand_in_the_answer(chats):
    chats.say("morning", "we fixed the heron pump", "the valve was stuck", at=NOON - timedelta(hours=3))
    chats.say("evening", "the otter report is written")
    chats.start()
    answer = chats.ask()
    first, second = answer["other_chats"]
    assert first["content"].endswith("user: the otter report is written")
    assert second["content"].split("\n")[1].endswith("assistant: the valve was stuck")
    assert second["platform"] == "cli" and second["start"] < second["end"] and not second["content_truncated"]
    store_id = int(second["content"].split("#")[1].split()[0])
    assert "heron" in tools.lcm_expand({"store_id": store_id}, engine=chats.engine)
    assert "without content" not in answer["other_chats_note"]
    assert chats.ask("7d")["coverage"] == "complete"


def test_summaries_come_first_and_their_messages_are_not_repeated(chats):
    ids = chats.say("old", "rawone", "rawtwo")
    chats.summary("old", "The heron pump was repaired.", ids)
    chats.say("old", "afterwards we ate", at=NOON + timedelta(hours=1))
    chats.start()
    lines = chats.ask()["other_chats"][0]["content"].split("\n")
    assert lines[0] == "The heron pump was repaired." and lines[1].endswith("user: afterwards we ate") and len(lines) == 2


def test_a_ready_day_text_is_used(chats, monkeypatch):
    from hermes_lcm import rollup_builder

    monkeypatch.setattr(rollup_builder, "summarize_with_escalation", lambda text, **_: ("The day text about herons.", 1))
    chats.summary("old", "a plain summary", chats.say("old", "rawone", "rawtwo"))
    for _ in range(4):
        rollup_builder.run_rollup_maintenance(chats.engine._dag, chats.config, "old")
    chats.start()
    content = chats.ask()["other_chats"][0]["content"]
    assert "The day text about herons." in content and "a plain summary" not in content
    assert "rawone" not in content and "rawtwo" not in content


def test_two_sessions_of_one_chat_each_with_a_day_text_both_stand(chats, monkeypatch):
    from hermes_lcm import rollup_builder

    monkeypatch.setattr(rollup_builder, "summarize_with_escalation",
                        lambda text, **_: ("The day text about herons." if "heron" in text else "The day text about otters.", 1))
    for n, animal in enumerate(("heron", "otter")):
        at = NOON + timedelta(hours=n)
        chats.summary(animal, f"a plain summary of the {animal}", chats.say(animal, animal, "yes", at=at, **WINDOW), at=at)
        for _ in range(4):
            rollup_builder.run_rollup_maintenance(chats.engine._dag, chats.config, animal)
    chats.start()
    (chat,) = chats.ask()["other_chats"]
    assert "about herons." in chat["content"] and "about otters." in chat["content"] and "plain summary" not in chat["content"]


@pytest.mark.parametrize("own", [True, False])
@pytest.mark.parametrize("period", ["7d", "date"])
def test_a_message_stored_after_its_day_stands_beside_the_day_text(tmp_path, period, own):
    """The summary holds it. A day text made of the messages stored on the day doesn't, one made of summaries does."""
    from hermes_lcm import rollup_builder

    chats = Chats(tmp_path)
    chats.config.rollup_from_first_level = own
    chats.engine._store._ensure_identity_anchor_schema()
    day = NOON - timedelta(days=3)
    ids = chats.say("old", "rawone", "rawtwo", at=day)
    (late,) = chats.say("old", "a late word", at=day + timedelta(hours=1), stored=day + timedelta(hours=14))
    ids += [late, *chats.say("old", "the next day", at=day + timedelta(hours=15))]
    chats.engine._dag.add_node(SummaryNode(
        session_id="old", summary="a summary over midnight", source_ids=ids, source_type="messages", depth=0, token_count=9,
        source_token_count=90, created_at=day.timestamp() + 54_100, earliest_at=day.timestamp(), latest_at=day.timestamp() + 54_000))
    for _ in range(6):
        rollup_builder.run_rollup_maintenance(chats.engine._dag, chats.config, "old")
    chats.start()
    content = chats.ask(f"date:{day.date()}" if period == "date" else period)["other_chats"][0]["content"]
    assert ("[USER]: rawone" in content) is own and (f"#{late} user: a late word" in content) is own
    assert own or "over midnight" in content


@pytest.mark.parametrize("period", ["7d", "date"])
def test_a_message_said_before_midnight_and_stored_after_it_stands_under_its_own_day(chats, period):
    """The next day's summary holds both days, so the two messages stand on their own days."""
    chats.engine._store._ensure_identity_anchor_schema()
    day = NOON - timedelta(days=3)
    midnight = day + timedelta(hours=12)
    chats.summary("old", "a summary of the day", chats.say("old", "rawone", "rawtwo", at=day), at=day)
    (late,) = chats.say("old", "a late word", at=midnight - timedelta(minutes=2), stored=midnight + timedelta(minutes=20))
    chats.summary("old", "a summary of the next day", [late, *chats.say("old", "rawthree", at=midnight + timedelta(minutes=21))],
                  at=midnight + timedelta(minutes=20))
    chats.start()
    content = chats.ask(f"date:{day.date()}" if period == "date" else period)["other_chats"][0]["content"]
    first, _, next_day = content.partition(f"[{midnight.date()}]")
    assert "a summary of the day" in first and f"#{late} user: a late word" in first
    assert ("rawthree" in next_day) == (period == "7d")
    assert all(text not in content for text in ("a summary of the next day", "rawone", "rawtwo"))
    assert "a late word" not in next_day and "rawthree" not in first


@pytest.mark.parametrize("room, note", [(280, "This window also has 2 other chats (2 messages) that did not fit."), (20, None)])
def test_an_almost_full_answer_names_the_others_in_short_or_not_at_all(tmp_path, room, note):
    chats = Chats(tmp_path, temporal_rollups_enabled=False)
    chats.say("desk", "deskword")
    chats.say("phone", "phonesecret", key=DM, platform="telegram")
    chats.summary("new", "x" * 100, chats.say("new", "one", "two"))
    chats.start()

    def ask(shown):
        chats.config.recent_other_chats = shown
        return chats.call(chats.agent())

    with chats.engine._store.connection as conn:
        conn.execute("UPDATE summary_nodes SET summary = ?", ("x" * (100 + tools._LCM_RECENT_MAX_RESPONSE_CHARS - room - len(ask(False))),))
    before, after = json.loads(ask(False)), json.loads(ask(True))
    assert after.get("other_chats_note") == note and after["sections"] == before["sections"] and "other_chats" not in after


def test_the_last_finished_session_shows_the_words_no_summary_has(chats):
    chats.start("first", **WINDOW)
    ids = chats.say("first", "rawone", "rawtwo", **WINDOW)
    chats.summary("first", "The heron pump was repaired.", ids)
    chats.say("first", "afterwards we ate", **WINDOW, at=NOON + timedelta(hours=1))
    chats.engine.on_session_end("first", [])
    chats.start("second", **WINDOW)
    text = json.dumps(chats.ask())
    assert text.count("The heron pump was repaired.") == 1 and "afterwards we ate" in text


def test_the_running_chat_keeps_its_own_part(chats):
    ids = chats.say("new", "runningone", "runningtwo")
    chats.summary("new", "Running chat summary.", ids)
    chats.start()
    before = chats.ask()
    chats.say("old", "we fixed the heron pump")
    after = chats.ask()
    assert after["sections"] == before["sections"] and list(after)[0] == "other_chats_note"


def _alone(chats, monkeypatch, *args, **kwargs):
    """The answer as it would be if nothing looked for other chats."""
    with monkeypatch.context() as patch:
        patch.setattr(recent, "_read_other_chats", lambda *_: None)
        return chats.ask(*args, **kwargs)


@pytest.mark.parametrize("words", [4000, 2700, 1330, 1320, 1310, 1300, 1250])
def test_the_running_chat_never_loses_a_character(tmp_path, monkeypatch, words):
    chats = Chats(tmp_path, temporal_rollups_enabled=False)  # A background build would change the next answer.
    chats.summary("new", "running words " * words, chats.say("new", "one", "two"))
    chats.start()
    for n in range(4):
        chats.say(f"old{n}", "we fixed the heron pump " * 40)
    after = chats.ask()
    assert after["sections"] == _alone(chats, monkeypatch)["sections"]
    if words == 4000:
        assert "other_chats" not in after
    if after.get("other_chats_note") and "other_chats" not in after:
        assert "4 other chats (4 messages) on this computer that did not fit." in after["other_chats_note"]
    if words == 1250:
        assert "4 other chats" in after["other_chats_note"]


def test_no_day_of_a_full_running_chat_loses_text(tmp_path, monkeypatch):
    chats = Chats(tmp_path, temporal_rollups_enabled=False)
    for back in range(29):
        at = NOON - timedelta(days=back)
        chats.summary("new", f"day{back} " + "words " * 400, chats.say("new", "a", "b", at=at), at=at)
    chats.start()
    chats.say("old", "hi")
    texts = [day["content"] for day in chats.ask("30d", limit=30)["sections"]]
    assert len(texts) == 30 and texts == [day["content"] for day in _alone(chats, monkeypatch, "30d", limit=30)["sections"]]


def test_long_messages_are_shortened_and_short_ones_stay_whole(chats):
    chats.say("old", *["mine " * 20, "theirs " * 1000] * 40)
    chats.start()
    answer = chats.ask()
    chat = answer["other_chats"][0]
    assert chat["content_truncated"] and answer["truncated"]
    lines = chat["content"].split("\n")
    assert len(lines) == 80 and lines[0].endswith("user: " + ("mine " * 20).strip()) and len(lines[1]) > 200 and chat["left_out"] == 0


def test_the_persons_long_words_get_more_room_than_the_answers(chats):
    chats.say("old", *["mine " * 200, "theirs " * 200] * 40)
    chats.start()
    lines = chats.ask()["other_chats"][0]["content"].split("\n")
    assert len(lines) == 80 and len(lines[0]) > len(lines[1]) + 50


def test_messages_left_out_are_said(chats):
    chats.say("old", *["tiny"] * 450)
    chats.start()
    chat = chats.ask()["other_chats"][0]
    assert chat["messages"] == 450 and chat["content_truncated"] and chat["left_out"] == 50
    assert len(chat["content"].split("\n")) == 400


def test_many_answers_are_shortened_and_thinned_but_never_all_gone(chats):
    for n in range(5):
        chats.say(f"old{n}", f"do it {n}", "then this", "and that", *[f"reply{m} " + "words " * 60 for m in range(57)],
                  roles=("user",) * 3 + ("assistant",) * 57, at=NOON - timedelta(hours=2 * n))
    chats.start()
    for chat in chats.ask()["other_chats"]:
        lines = chat["content"].split("\n")
        assert sum(" user: " in line for line in lines) == 3 and chat["left_out"] == 60 - len(lines) and chat["content_truncated"]
        assert len(chat["content"]) > 2000 and "reply56 " in lines[-1] and "reply0 " not in chat["content"]


def test_summaries_outlive_short_words(chats):
    for c in range(7):
        for k in range(6):
            at = NOON - timedelta(hours=8) + timedelta(minutes=30 * k + c)
            chats.summary(f"old{c}", f"SUMMARY{k} " + "x " * 700, chats.say(f"old{c}", "a", "b", at=at), at=at)
        chats.say(f"old{c}", *["ok", "long answer " * 40] * 30)
    chats.start()
    listed = chats.ask()["other_chats"]
    assert len(listed) == 7
    for chat in listed:
        assert all(f"SUMMARY{k} x" in chat["content"] for k in range(6)) and " user: ok" in chat["content"] and " assistant: long" in chat["content"]


def test_many_short_exchanges_keep_words_of_both_sides(chats):
    for n in range(5):
        chats.say(f"old{n}", *["what about this " * 6, "it is done " * 9] * 60, at=NOON - timedelta(hours=2 * n))
    chats.start()
    for chat in chats.ask()["other_chats"]:
        assert chat["content"].count(" user: ") > 10 and chat["content"].count(" assistant: ") > 10


def test_many_summaries_outlive_the_messages(chats):
    for c in range(7):
        for k in range(24):
            at = NOON - timedelta(hours=11) + timedelta(minutes=20 * k + c)
            chats.summary(f"old{c}", f"SUMMARY{k} " + "x " * 200, chats.say(f"old{c}", "a", "b", at=at), at=at)
        chats.say(f"old{c}", *["my long word " * 20, "long answer " * 20] * 10)
    chats.start()
    for chat in chats.ask()["other_chats"]:
        assert all(f"SUMMARY{k} x" in chat["content"] for k in range(24)) and chat["left_out"] > 5


def test_a_text_of_several_days_says_which_day(chats):
    for back in (0, 1, 2):
        at = NOON - timedelta(days=back)
        chats.summary("old", f"Work number {back}.", chats.say("old", "a", "b", at=at), at=at)
        chats.say("talk", f"word {back}", at=at)
    chats.start()
    days = [(NOON - timedelta(days=back)).date().isoformat() for back in (0, 1, 2)]
    talk, old = sorted(chats.ask("7d")["other_chats"], key=lambda chat: "Work" in chat["content"])
    assert old["content"] == "\n".join(f"[{days[back]}]\nWork number {back}." for back in (2, 1, 0))
    assert [line for line in talk["content"].split("\n") if line.startswith("[")] == [f"[{day}]" for day in reversed(days)]
    assert "[" + days[0] not in json.dumps(chats.ask()["other_chats"])


def test_identical_daily_summaries_stand_and_a_shared_summary_gives_each_day_its_own_words(chats):
    for back in (0, 1):
        at = NOON - timedelta(days=back)
        chats.summary("same", "Nothing new.", chats.say("same", "a", "b", at=at), at=at)
    first, last = (chats.say("long", word, at=NOON - timedelta(days=back))[0] for back, word in ((1, "c"), (0, "d")))
    chats.engine._dag.add_node(SummaryNode(
        session_id="long", summary="Two days of work.", source_ids=[first, last], source_type="messages", depth=0, token_count=9,
        source_token_count=90, created_at=NOON.timestamp(), earliest_at=NOON.timestamp() - 86400, latest_at=NOON.timestamp()))
    chats.start()
    days = [(NOON - timedelta(days=back)).date().isoformat() for back in (0, 1)]
    texts = {chat["load_rest"][0]["session_id"]: chat["content"] for chat in chats.ask("7d")["other_chats"]}
    assert texts["same"] == f"[{days[1]}]\nNothing new.\n[{days[0]}]\nNothing new."
    assert texts["long"] == f"[{days[1]}]\n#{first} user: c\n[{days[0]}]\n#{last} user: d"


def test_the_last_hours_over_midnight_keep_their_days_apart(tmp_path):
    ahead = 3 - datetime.now(timezone.utc).hour  # Where it is three in the morning now.
    ahead += 24 * (ahead < -12)
    zone = f"Etc/GMT{-ahead:+d}"
    chats = Chats(tmp_path, local_days=True, summary_time_zone=zone)
    midnight = datetime.now(ZoneInfo(zone)).replace(hour=0, minute=0, second=0, microsecond=0)
    for at, text in ((midnight - timedelta(hours=1), "Late in the evening."), (midnight + timedelta(hours=1), "After midnight.")):
        chats.summary("old", text, chats.say("old", "a", "b", at=at), at=at)
    chats.say("old", "nightword", at=midnight + timedelta(hours=2))
    chats.start()
    lines = chats.ask("last 6h")["other_chats"][0]["content"].split("\n")
    assert lines[:4] == [f"[{(midnight - timedelta(hours=1)).date()}]", "Late in the evening.", f"[{midnight.date()}]", "After midnight."]
    assert len(lines) == 5 and lines[4].endswith("nightword")


def test_without_other_chats_the_running_chat_has_all_the_room(chats, monkeypatch):
    chats.say("new", *LONG)
    chats.start()
    assert chats.ask() == _alone(chats, monkeypatch)


def test_tool_results_are_counted_and_a_chat_of_nothing_else_is_not_called_whole(chats):
    chats.say("job", "{}", "{}", "{}", roles=("tool",))
    chats.say("mixed", "heron", "done", "{}", roles=("user", "assistant", "tool"), at=NOON - timedelta(hours=1))
    chats.start()
    answer = chats.ask("7d")
    job, mixed = answer["other_chats"]
    assert (job["messages"], job["tool_results"], mixed["messages"], mixed["tool_results"]) == (3, 3, 3, 1)
    assert "content" not in job and "content_truncated" not in job and "heron" in mixed["content"]
    assert "1 without content" in answer["other_chats_note"] and answer["coverage"] == "incomplete"


def test_a_finished_session_says_that_its_summaries_are_in_the_sections(chats):
    who = WINDOW
    chats.start("first", **who)
    chats.summary("first", "The heron pump was repaired.", chats.say("first", "one", "two", **who))
    chats.engine.on_session_end("first", [])
    chats.start("second", **who)
    answer = chats.ask()
    chat = answer["other_chats"][0]
    assert chat["in_sections"] is True and "content" not in chat and "content_truncated" not in chat
    assert "repaired" in json.dumps(answer["sections"]) and "without content" not in answer["other_chats_note"]


@pytest.mark.parametrize("limit", [1, None])
def test_in_sections_is_said_only_for_days_that_stand_there(chats, limit):
    who = WINDOW
    chats.start("first", **who)
    for back in range(14):
        at = NOON - timedelta(days=back)
        chats.summary("first", f"SUMMARYDAY{back}X", chats.say("first", f"raw{back}X", "b", at=at, **who), at=at)
    chats.engine.on_session_end("first", [])
    chats.start("second", **who)
    answer = chats.ask("20d", **({"limit": limit} if limit else {}))
    text = json.dumps(answer)
    assert [text.count(f"SUMMARYDAY{back}X") for back in range(14)] == [1] * 14
    assert "raw" not in text and answer["other_chats"][0]["in_sections"] is True


def test_sessions_of_one_conversation_are_one_chat(chats):
    who = WINDOW
    for n in range(6):
        chats.say(f"part{n}", f"word{n}", at=NOON - timedelta(hours=n), **who)
    chats.start(**who)
    answer = chats.ask()
    (chat,) = answer["other_chats"]
    assert "1 other chat (6 messages) on this computer, newest" in answer["other_chats_note"]
    assert all(f"word{n}" in chat["content"] for n in range(6))
    assert [call["session_id"] for call in chat["load_rest"]] == ["part0", "part1", "part2", "part3"] and chat["load_rest_more_sessions"] == 2


def test_a_chat_that_a_compaction_split_is_one_chat(chats):
    ids = chats.say("seg1", "rawone", "rawtwo")
    chats.say("seg2", "later", at=NOON + timedelta(hours=1))
    chats.summary("seg2", "The heron pump was repaired.", ids)
    chats.engine._store.write_metadata_json(["rotation_predecessor_session:seg2"], json.dumps("seg1"))
    chats.start()
    answer = chats.ask()
    assert "1 other chat (3 messages)" in answer["other_chats_note"] and "rawone" not in json.dumps(answer)
    assert json.dumps(answer).count("The heron pump was repaired.") == 1


def test_the_earlier_part_of_the_running_chat_is_not_another_chat(chats):
    chats.say("before", "heron")
    chats.engine._store.write_metadata_json(["rotation_predecessor_session:new"], json.dumps("before"))
    chats.start()
    assert _sessions(chats.ask()) == []


def _copy_of_a_summary(chats, session, node, words, at):
    """How LCM-X's own summary block comes back as a stored message, with the person's words behind it."""
    (row,) = chats.say(session, f"[Recent Summary (d0, node {node})]\nThe heron pump was repaired.\n[Expand for details: node link]" + words, at=at)
    with chats.engine._store.connection as conn:
        conn.execute("INSERT INTO message_relations(store_id, kind) VALUES (?, 'generated_unproven')", (row,))


def test_no_stored_copy_of_a_summary_stands_in_the_answer(chats):
    chats.engine._store._ensure_identity_anchor_schema()
    ids = chats.say("old", "rawone", "rawtwo", at=NOON - timedelta(hours=5))
    first = (NOON - timedelta(hours=5)).timestamp()
    node = chats.engine._dag.add_node(SummaryNode(
        session_id="old", summary="The heron pump was repaired.", source_ids=ids, source_type="messages", depth=0, token_count=9,
        source_token_count=90, created_at=first, earliest_at=first, latest_at=first + 60, expand_hint="node link"))
    _copy_of_a_summary(chats, "old", node, "", NOON)
    _copy_of_a_summary(chats, "old", node, "\n\nwords that stand nowhere else", NOON + timedelta(minutes=1))
    chats.say("old", "the next turn", at=NOON + timedelta(minutes=2))
    _copy_of_a_summary(chats, "old", node, "\n\nthe next turn", NOON + timedelta(minutes=2))
    chats.start()
    lines = chats.ask()["other_chats"][0]["content"].split("\n")
    assert lines[0] == "The heron pump was repaired."
    assert [line.split(" user: ")[1] for line in lines[1:]] == ["words that stand nowhere else", "the next turn"]


def _moved_summary(chats, owner, *said):
    """A summary of `said` that a compaction took along to its new session."""
    first = (NOON - timedelta(hours=5)).timestamp()
    return chats.engine._dag.add_node(SummaryNode(
        session_id=owner, summary="The heron pump was repaired.", source_ids=[*said], source_type="messages", depth=0, token_count=9,
        source_token_count=90, created_at=first, earliest_at=first, latest_at=first + 60, expand_hint="node link"))


@pytest.mark.parametrize("last", ["new", "after"], ids=["the running chat", "another chat"])
@pytest.mark.parametrize("copy", ["moved on", "moved on forty times", "two in one message", "a number without end", "a list of the person's own in front", "kept as a file"])
def test_a_stored_copy_is_taken_off_wherever_its_summary_lies_now(tmp_path, last, copy):
    """Without in-place compaction the summary goes on to the new session, and its copy stays in the old one."""
    chats, place = Chats(tmp_path, temporal_rollups_enabled=False), {**WINDOW, "key": f"agent:main:local:dm:{last}"}
    chats.start("before", **place)
    chats.engine._store._ensure_identity_anchor_schema()
    chain = ["before", *(f"part{n}" for n in range(39 if "forty" in copy else 0)), last]
    for earlier, later in zip(chain, chain[1:]):
        chats.engine._store.write_metadata_json([f"rotation_predecessor_session:{later}"], json.dumps(earlier))
    node = _moved_summary(chats, last, *chats.say("before", "rawone", "rawtwo", at=NOON - timedelta(hours=5), **place))
    head = f"[Recent Summary (d0, node {node})]\nThe heron pump was repaired.\n[Expand for details: node link]"
    text = {"moved on": head + "\n\nwords of mine", "moved on forty times": head + "\n\nwords of mine", "two in one message": f"{head}\n\n{head}\n\nwords of mine",
            "a number without end": f"{head}\n\n---\n\n[Recent Summary (d{'9' * 5000}, node 1)]\nwords of mine",
            "a list of the person's own in front": f"{_PRESERVED_OBJECTIVE_CONTEXT_PREFIX}\nwords of mine\n\n---\n\n{head}\n\nmore",
            "kept as a file": _build_externalized_placeholder(dict(kind="raw_payload", role="user", content_chars=130000, ref="x.json"),
                                                              content=f"words of mine: {'log ' * 200}{head}{' log' * 30000}")}[copy]
    (row,) = chats.say("before", text, **place)
    with chats.engine._store.connection as conn:
        conn.execute("INSERT INTO message_relations(store_id, kind) VALUES (?, 'generated_unproven')", (row,))
    chats.engine.on_session_end("before", [])
    chats.say(last, "the next turn", at=NOON + timedelta(minutes=2), **place)
    chats.start(**{**WINDOW, "key": "agent:main:local:dm:new"})
    answer = json.dumps(chats.ask())
    assert answer.count("the next turn") == 1
    assert answer.count("words of mine") == 1 or copy == "a number without end" and '"content_truncated": true' in answer
    if copy.startswith("moved on") or copy == "two in one message":
        assert "Recent Summary" not in answer and answer.count("The heron pump was repaired.") == 1
    elif copy == "kept as a file":  # The way to all of it stays.
        assert "ref=x.json" in answer


# The room and the time, together with the running chat's own words of the day.

def _shares(answer):
    own = sum(len(json.dumps(line, ensure_ascii=False)) for day in answer["sections"] for line in day.get("messages", []))
    return own, len(json.dumps(answer.get("other_chats", []), ensure_ascii=False))


LONG = ["my long word " * 40, "long answer " * 80] * 30


@pytest.mark.parametrize("viewer", [{}, dict(key=GROUP, platform="telegram", sender=ONE)], ids=["computer", "room"])
@pytest.mark.parametrize("late", [False, True], ids=["on-time", "stored-next-day"])
def test_full_summaries_keep_room_for_a_message_from_the_evening(tmp_path, viewer, late):
    chats = Chats(tmp_path, temporal_rollups_enabled=False)
    midnight = NOON + timedelta(hours=12)
    chats.start(**viewer)
    for i, letter in enumerate("abc"):
        at = NOON + timedelta(hours=i)
        chats.summary("new", letter * 7500, chats.say("new", f"source {letter}", at=at, **viewer), at=at)

    sent = midnight - timedelta(minutes=10 if late else 30)
    stored = midnight + timedelta(minutes=20) if late else sent
    next_day = midnight + timedelta(minutes=30)
    words = "the plumber comes at five"
    evening = chats.say("new", words, at=sent, stored=stored, **viewer)
    morning = chats.say("new", "a morning message", at=next_day, **viewer)
    chats.engine._dag.add_node(SummaryNode(
        session_id="new", summary="Both days", source_ids=evening + morning, source_type="messages", depth=0, token_count=9,
        source_token_count=90, created_at=next_day.timestamp(), earliest_at=sent.timestamp(), latest_at=next_day.timestamp()))
    if not viewer:
        chats.say("old", "a word from one other chat")

    (section,) = chats.ask()["sections"]
    assert section["content_truncated"]
    assert words in "\n".join(section.get("messages", []))


def test_the_room_is_shared_half_and_half(chats):
    chats.say("new", *LONG)
    chats.start()
    for n in range(3):
        chats.say(f"old{n}", *LONG, at=NOON - timedelta(hours=2 * n))
    own, others = _shares(chats.ask())
    assert 8000 < own < 10500 and 8000 < others < 10500


def test_each_side_uses_what_the_other_leaves(chats, monkeypatch):
    chats.say("new", "a short word of mine", "a short answer")
    chats.start()
    for n in range(3):
        chats.say(f"old{n}", *LONG, at=NOON - timedelta(hours=2 * n))
    answer = chats.ask()
    assert answer["sections"] == _alone(chats, monkeypatch)["sections"] and _shares(answer)[1] > 17000
    chats.say("new", *LONG, at=NOON + timedelta(hours=1))
    with chats.engine._store.connection as conn:
        conn.execute("DELETE FROM messages WHERE session_id IN ('old1', 'old2')")
        conn.execute("DELETE FROM messages WHERE session_id = 'old0' AND store_id > (SELECT min(store_id) FROM messages WHERE session_id = 'old0')")
    answer = chats.ask()
    assert _shares(answer)[0] > 16500 and not answer["other_chats"][0]["content_truncated"]


def test_full_summaries_keep_every_character_and_the_other_chats_have_room_for_their_names(tmp_path, monkeypatch):
    chats = Chats(tmp_path, temporal_rollups_enabled=False)
    chats.summary("new", "running words " * 1180, chats.say("new", "one", "two", at=NOON - timedelta(hours=3)))
    chats.say("new", *LONG)
    chats.start()
    for n in range(3):
        chats.say(f"old{n}", *LONG, at=NOON - timedelta(hours=2 * n))
    answer, alone = chats.ask(), _alone(chats, monkeypatch)
    assert answer["sections"][0]["content"] == alone["sections"][0]["content"] == ("running words " * 1180)
    assert _shares(alone)[0] > 2000 and answer["sections"][0]["messages"]
    assert 1200 < _shares(answer)[1] and _sessions(answer) == ["old0", "old1", "old2"] and "content" in answer["other_chats"][0]


def test_both_reads_share_one_half_second_and_the_running_chat_comes_first(chats, monkeypatch):
    chats.say("new", "a word of the running chat")
    chats.start()
    chats.say("old", "we fixed the heron pump")
    alone, clock, read = _alone(chats, monkeypatch), [0.0], recent._recent_read_messages

    def slow(*args):
        read(*args)
        clock[0] += recent._READ_SECONDS

    monkeypatch.setattr(recent, "monotonic", lambda: clock[0])
    monkeypatch.setattr(recent, "_recent_read_messages", slow)
    answer = chats.ask()
    assert answer["sections"] == alone["sections"] and "a word of the running chat" in json.dumps(answer["sections"])
    assert "other_chats" not in answer and "Not everything was looked at" in answer["other_chats_note"]


def test_the_words_of_the_last_finished_session_stand_once(chats):
    who = WINDOW
    chats.start("first", **who)
    chats.say("first", "we fixed the heron pump", "the valve was stuck", **who)
    chats.engine.on_session_end("first", [])
    chats.start("second", **who)
    answer = chats.ask()
    text = json.dumps(answer)
    assert (text.count("heron pump"), text.count("valve was stuck")) == (1, 1) and answer["other_chats"][0]["in_sections"] is True
    assert "without content" not in answer["other_chats_note"]


@pytest.mark.parametrize("who", [dict(), WINDOW])
def test_what_a_branch_copied_counts_once_on_the_day_it_was_said(chats, who):
    now = datetime.now(timezone.utc)
    if now.hour == 0 and now.minute < 10:
        pytest.skip("the branch would be made yesterday")
    source = who.get("platform", "cli")
    chats.hermes(("first", None, source, "not json"), ("branch", "first", source, json.dumps({"_branched_from": "first"})))
    chats.engine._store._ensure_identity_anchor_schema()
    chats.say("first", "old question", "old answer", **who)
    copied = chats.say("branch", "old question", "old answer", at=NOON, stored=now - timedelta(minutes=8), **who)
    with chats.engine._store.connection as conn:  # Hermes hands over only the person's messages with their time.
        conn.execute("UPDATE messages SET observed_at = NULL WHERE store_id = ?", (copied[1],))
    chats.say("branch", "new question", "new answer", at=now - timedelta(minutes=5), **who)
    chats.start(**who)
    today, yesterday = chats.ask("today"), chats.ask()
    assert "old question" not in json.dumps(today) and "old answer" not in json.dumps(today) and "new answer" in json.dumps(today) and "(2 messages)" in today["other_chats_note"]
    assert "1 other chat (2 messages)" in yesterday["other_chats_note"]
    assert (json.dumps(yesterday).count("old question"), json.dumps(yesterday).count("old answer")) == (1, 1)


def _branch_cases():
    """{case: (the first chat, its branch)} as (role, seconds, text). The branch goes on at 400 seconds, or at the mark NEW."""
    def person(at, text): return ("user", at, text)
    def answer(at, text): return ("assistant", at, text)

    seen = "look at the pelican\n\n[Image attached at: /tmp/p.png]"
    picture = [{"type": "text", "text": seen}, {"type": "image_url", "image_url": {
        "url": "data:image/png;base64," + base64.b64encode(bytes(range(256)) * 40).decode()}}]
    head, tail = [person(0, "head question"), answer(1, "head answer")], [person(300, "tail question"), answer(301, "tail answer")]
    new, report = [person(400, "heron pump"), answer(401, "noted")], [answer(900, "nightly report")]
    cases = {}
    for name, first, copy in (
        ("a picture that is a mark by then", [person(60, picture)], [person(60, seen + "\n[screenshot]")]),
        ("a picture in both", [person(60, picture)], [person(60, picture)]),
        ("a picture without words", [person(60, picture[1:])], [person(60, "[screenshot]")]),
        ("a text that goes into a file", [person(60, "pelican " * 14000)], [person(60, "pelican " * 14000)]),
        ("two messages that Hermes joins", [person(60, "pelican one"), person(70, "pelican two")], [person(60, "pelican one\n\npelican two")]),
        ("a compaction's summary in between", [person(60, "pelican")], [person(60, "pelican"), person(65, "[CONTEXT COMPACTION] Summary: pelicans")]),
        ("an original without a time", [person(None, "pelican")], [person(60, "pelican")]),
    ):
        bird = [answer(71, "a bird")]
        cases[name + ", then more"] = head + first + bird + tail, head + copy + bird + tail + new
        cases[name + ", at the end"] = head + first + bird, head + copy + bird + new
    return {
        **cases, "plain": (head + tail, head + tail + new),
        "a new message with a copied one's time": (head + tail, head + tail + [person(300, "heron pump"), answer(401, "noted")]),
        "a copied time, and an old answer's words again": (head + tail, head + tail + [person(300, "heron pump"), answer(401, "head answer"), answer(402, "noted")]),
        "no times at all, as before August 2026": ([person(None, "head question"), answer(None, ""), answer(None, "head answer")], [
            person(None, "head question"), answer(None, ""), answer(None, "head answer"), person(None, "heron pump"), answer(None, ""), answer(None, "noted")]),
        "the same report to both later": (head + tail + report, head + tail + new + report),
        "a new message joined to an unanswered one": (head + [person(60, "a bird")], head + [person(60, "a bird\n\nheron pump"), answer(401, "noted")]),
        # Hermes takes the time anew for each chat that it hands a report to (gateway/mirror.py).
        "a joined message, then a report to both": (head + [person(60, "a bird")] + report, head + [
            person(60, "a bird\n\nheron pump"), answer(401, "noted"), answer(900.5, "nightly report")]),
        "a summary in front": (head + tail, [person(2, "[CONTEXT COMPACTION] Summary: the head")] + tail + new),
    }


BRANCHES = _branch_cases()


KNOWN = {f"{name}, at the end" for name in ("a compaction's summary in between", "an original without a time")}  # one answer stands twice


@pytest.mark.parametrize("case", [pytest.param(name, marks=pytest.mark.xfail(strict=True)) if name in KNOWN else name for name in BRANCHES])
def test_a_branch_brings_what_is_new_and_no_copy(chats, case):
    """Rows as a real gateway hands them over after /branch (Hermes 1.1.0; messenger, terminal and Desktop alike): the person's copied
    messages keep their time, copied answers come without one, new answers have one."""
    first, branch = BRANCHES[case]
    chats.hermes(("first", None, "desktop", "not json"), ("branch", "first", "desktop", json.dumps({"_branched_from": "first"})))
    for session, rows in (("first", first), ("branch", branch)):
        chats.engine.on_session_start(session, platform="desktop", context_length=200000, hermes_home=str(chats.path),
                                      conversation_id=f"agent:main:local:dm:{session}")
        chats.engine.ingest([{"role": role, "content": text, **(
            {} if at is None or session == "branch" and role == "assistant" and at < 400 else {"timestamp": NOON.timestamp() + at})}
            for role, at, text in rows])
    with chats.engine._store.connection as conn:
        conn.execute("UPDATE messages SET timestamp = coalesce(observed_at, ?) + 5, ingested_at = coalesce(observed_at, ?) + 5", [NOON.timestamp() + 80] * 2)
    chats.start(**WINDOW)
    answer = chats.ask()
    text, words = json.dumps(answer), ("head question", "head answer", "a bird", "tail question", "tail answer", "heron pump", "noted")
    twice = {"a new message joined to an unanswered one": {"a bird"},  # It stands in the joined message, too.
             "a joined message, then a report to both": {"a bird"},
             "a copied time, and an old answer's words again": {"head answer"}}.get(case, set())
    assert {word: text.count(word) for word in words} == {
        word: (word in twice) + any(word in str(row[2]) for row in first + branch) for word in words}
    if "report" in case:  # It isn't a copy, so it stands in both.
        assert text.count("nightly report") == 2
    else:
        assert sorted(chat["messages"] for chat in answer["other_chats"]) == sorted((3 if "again" in case or "August" in case else 2, len(first)))


def test_two_branches_without_a_turn_between_show_only_new_messages(chats):
    first, branch = BRANCHES["plain"]
    chats.hermes(("first", None, "desktop", "{}"),
                 ("empty", "first", "desktop", '{"_branched_from":"first"}'),
                 ("branch", "empty", "desktop", '{"_branched_from":"empty"}'))
    for session, rows in (("first", first), ("branch", branch)):
        chats.engine.on_session_start(session, platform="desktop", context_length=200000, hermes_home=str(chats.path),
                                      conversation_id=f"agent:main:local:dm:{session}")
        chats.engine.ingest([{"role": role, "content": text, **(
            {} if session == "branch" and role == "assistant" and at < 400 else {"timestamp": NOON.timestamp() + at})}
            for role, at, text in rows])
    with chats.engine._store.connection as conn:
        conn.execute("UPDATE messages SET timestamp = coalesce(observed_at, ?) + 5, ingested_at = coalesce(observed_at, ?) + 5",
                     [NOON.timestamp() + 80] * 2)
    chats.start(**WINDOW)
    answer = chats.ask()
    assert sorted(chat["messages"] for chat in answer["other_chats"]) == [2, len(first)]
    assert all(json.dumps(answer).count(word) == 1 for _, _, word in branch)


@pytest.mark.parametrize("period, days", [("yesterday", 1), ("7d", 7)])
def test_summary_span_overflow_reads_one_extra_row_and_keeps_the_answer(tmp_path, monkeypatch, period, days):
    chats = Chats(tmp_path, temporal_rollups_enabled=False)
    chats.start()
    cap = 3
    for n in range(cap * days + 3):
        when = NOON - timedelta(days=n % max(1, days - 1), minutes=n)
        ids = chats.say("new", f"original {n}", at=when)
        chats.summary("new", f"Summary {n}.", ids, at=when)
    monkeypatch.setattr(tools, "_LCM_RECENT_FRONTIER_WORK_LIMIT", cap)
    candidate_rows, spans = day_sources._candidate_rows, recent.summary_spans
    sizes, results = [], []

    def counted(*args, **kwargs):
        rows = candidate_rows(*args, **kwargs)
        if "columns" in kwargs:
            sizes.append(len(rows))
        return rows

    def observe(*args, **kwargs):
        result = spans(*args, **kwargs)
        results.append(result)
        return result

    monkeypatch.setattr(day_sources, "_candidate_rows", counted)
    monkeypatch.setattr(recent, "summary_spans", observe)
    overflow = chats.ask(period)
    assert sizes == [cap * days + 1]
    assert results == [None]

    monkeypatch.setattr(recent, "summary_spans", lambda *args, **kwargs: observe(*args, cap=cap * days + 3))
    assert chats.ask(period) == overflow
    assert sizes[-1] == cap * days + 3 and results[-1] is not None
    assert "Summary 0." in json.dumps(overflow)


def test_the_switch_brings_back_the_answer_and_the_cost_of_before(tmp_path, monkeypatch):
    monkeypatch.setenv("LCM_RECENT_OTHER_CHATS", "false")
    chats = Chats(tmp_path, recent_other_chats=LCMConfig.from_env().recent_other_chats)
    chats.start()

    def ask():
        seen = []
        chats.engine._dag.connection.set_trace_callback(seen.append)
        answer = chats.ask("7d")
        chats.engine._dag.connection.set_trace_callback(None)
        return {**answer, "window": answer["window"]["start"]}, len(seen)

    before = ask()
    chats.say("old", "we fixed the heron pump")
    assert ask() == before and "other_chats_note" not in before[0]


def test_a_closed_day_with_a_chat_that_was_not_read_is_not_called_whole(chats, slow_clock):
    for n in range(12):
        chats.say(f"old{n}", f"heron{n}", *["filler"] * 90, at=NOON - timedelta(minutes=50 * n))
    chats.start()
    assert chats.ask()["coverage"] == "incomplete"


def test_a_short_share_preserves_the_handle_and_as_many_quotes_as_fit():
    text, shortened, missing = recent._fit_other_text([(NOON.date(), 1, '#7 user: ' + '"' * 500)], 101)
    assert shortened and not missing and text == '#7 user: ' + '"' * 45


def test_a_branch_summary_cannot_put_the_copied_prefix_back(chats):
    chats.hermes(("first", None, "cli", None), ("fork", "first", "cli", '{"_branched_from":"first"}'))
    chats.say("first", "old question", "old answer")
    ids = chats.say("fork", "old question", "old answer", "new question", "new answer")
    chats.summary("fork", "old question and new question", ids)
    chats.start()
    answer = json.dumps(chats.ask())
    assert answer.count("old question") == 1 and "new question" in answer


def test_a_predecessor_read_stops_after_the_overflow_row(chats, monkeypatch):
    from hermes_lcm import day_sources
    monkeypatch.setattr(day_sources, "_EXACT_MESSAGES_PER_SESSION", 3)
    _fill(chats, "old", 50, NOON)
    conn = recent._RecentDayQueries(chats.engine._dag.connection, 1)
    own = day_sources.own_times(conn, recent.UTC_CALENDAR, "old", ["old"])
    rows = day_sources.stored_rows(conn, ["old"], NOON.timestamp(), NOON.timestamp() + 60, own)
    assert len(rows["old"]) == 4 and max(rows["old"])[1] == NOON.timestamp() + 49


def test_a_command_line_chat_sees_every_profile_of_the_store(chats):
    chats.say("work", "workword", key="agent:work:local:dm:7", platform="desktop")
    chats.start()
    assert _sessions(chats.ask()) == ["work"]


def test_local_days_decide_which_day_a_message_belongs_to(tmp_path):
    chats = Chats(tmp_path, local_days=True, summary_time_zone="Asia/Tokyo")
    midnight = datetime.now(ZoneInfo("Asia/Tokyo")).replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=1)
    chats.say("before", "otter", at=midnight - timedelta(minutes=30))
    chats.say("after", "heron", at=midnight + timedelta(minutes=30))
    chats.start()
    assert _sessions(chats.ask()) == ["after"]


@pytest.mark.parametrize("viewer", [dict(), WINDOW])
def test_no_query_scans_the_messages(chats, viewer):
    chats.engine._store._ensure_identity_anchor_schema()
    for n in range(30):
        chats.say(f"old{n}", "word", stored=NOON + timedelta(hours=13) if n % 3 else None, **(viewer if n % 2 else {}))
    chats.start(**viewer)
    conn, seen = chats.engine._dag.connection, []
    conn.set_trace_callback(seen.append)
    for period in ("yesterday", "30d", f"month:{NOON:%Y-%m}"):
        chats.ask(period)
    conn.set_trace_callback(None)
    plans = [row[3] for sql in dict.fromkeys(seen) if sql.lstrip().startswith(("SELECT", "WITH"))
             for row in conn.execute("EXPLAIN QUERY PLAN " + sql)]
    for index in ("idx_msg_session_ts", "idx_msg_conversation_observed (conversation_id=? AND observed_at>? AND observed_at<?"):
        assert any(index in plan for plan in plans)
    assert not [plan for plan in plans if plan.startswith("SCAN") and "messages" in plan]


def _steps(chats, period):
    ticks, conn = [], chats.engine._dag.connection
    conn.set_progress_handler(lambda: ticks.append(1) and 0, 1000)
    answer = chats.ask(period)
    conn.set_progress_handler(None, 0)
    return len(ticks), answer


def _fill(chats, session, count, start):
    with chats.engine._store.connection as conn:
        conn.executemany("INSERT INTO messages(session_id, source, conversation_id, role, content, timestamp, ingested_at, observed_at) "
                         "VALUES (?, 'cli', ?, 'user', 'word', ?, ?, ?)", ((session, session, *(start.timestamp() + n,) * 3) for n in range(count)))


def test_one_later_stored_message_does_not_open_its_whole_session(chats):
    chats.engine._store._ensure_identity_anchor_schema()
    day = NOON - timedelta(days=60)
    chats.say("long", "said at night", at=day, stored=day + timedelta(hours=13))
    _fill(chats, "long", 30_000, day + timedelta(days=1))
    chats.start()
    steps, answer = _steps(chats, f"date:{day.date()}")
    assert "said at night" in json.dumps(answer) and answer["other_chats"][0]["messages"] == 1 and steps < 100


def test_a_local_row_cannot_vouch_for_the_platform_of_older_messages(chats):
    old = chats.say("moved", "phone words", platform="telegram", at=NOON - timedelta(days=2))
    new = chats.say("moved", "computer words")
    chats.summary("moved", "mixed history", old + new)
    chats.start()
    answer = chats.ask()
    assert "mixed history" not in json.dumps(answer) and not answer.get("other_chats")


def test_other_chat_words_after_a_nul_are_kept(chats):
    chats.say("old", "before\0behind")
    chats.start()
    chat, = chats.ask()["other_chats"]
    assert "before\0behind" in chat["content"] and not chat["content_truncated"]


def test_a_partial_other_chat_makes_a_composed_answer_incomplete(chats):
    chats.say("old", *["tiny"] * 450)
    chats.start()
    chats.summary("new", "our day", chats.say("new", "one", "two"))
    answer = chats.ask("7d")
    assert answer["other_chats"][0]["left_out"] == 50
    assert answer["coverage"] == "incomplete" and "other_chats" in answer["incomplete_reasons"]


def test_newest_other_chats_and_their_calls_follow_the_displayed_time(chats):
    for hour in (9, 12, 14, 16, 18):
        chats.say(str(hour), "here", at=NOON + timedelta(hours=hour - 12),
                  stored=NOON + timedelta(hours=14) if hour == 9 else None, **WINDOW)
    chats.say("other", "there", at=NOON + timedelta(hours=7))
    chats.start()
    other, window = chats.ask("7d")["other_chats"]
    assert other["end"] > window["end"]
    assert [entry["session_id"] for entry in window["load_rest"]] == ["18", "16", "14", "12"]
