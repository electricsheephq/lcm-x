"""lcm_recent and the other chats of the same person (issue 3280): made-up stores, the real engine."""

import json
import re
import sqlite3
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from hermes_lcm import recent, tools
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryNode
from hermes_lcm.engine import LCMEngine

NOON = datetime.now(timezone.utc).replace(hour=12, minute=0, second=0, microsecond=0) - timedelta(days=1)
DM, DM_TWO = "agent:main:telegram:dm:1001", "agent:main:telegram:dm:2002"
GROUP = "agent:main:telegram:group:-100777"
ONE, TWO = "telegram:1001", "telegram:2002"


class Chats:
    def __init__(self, path, **config):
        self.path = path
        self.config = LCMConfig(database_path=str(path / "lcm.db"), embeddings_enabled=False, **config)
        self.engine = LCMEngine(config=self.config, hermes_home=str(path))

    def say(self, session, *texts, key=None, platform="cli", sender=None, at=NOON, stored=None, roles=("user", "assistant")):
        ids = []
        for n, text in enumerate(texts):
            store_id = self.engine._store.append(
                session, {"role": roles[n % len(roles)], "content": text}, source=platform, conversation_id=key or session)
            sent = at.timestamp() + 60 * n
            who = (sender, "gateway_principal") if sender and roles[n % len(roles)] == "user" else (None, None)
            with self.engine._store.connection as conn:
                conn.execute("UPDATE messages SET timestamp=?, observed_at=?, sender_id=?, sender_source=? WHERE store_id=?",
                             ((stored or at).timestamp() + 60 * n, sent, *who, store_id))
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

    def ask(self, period="yesterday", **args):
        answer = tools.lcm_recent({"period": period, **args}, engine=self.engine)
        assert len(answer) <= tools._LCM_RECENT_MAX_RESPONSE_CHARS
        return json.loads(answer)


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


@pytest.mark.parametrize("viewer", [dict(), dict(key=DM, platform="telegram", sender=ONE), dict(key=GROUP, platform="telegram")])
@pytest.mark.parametrize("error", [recent._RecentQueryDeadline, sqlite3.OperationalError, ValueError])
def test_a_cut_read_is_said_and_calls_no_day_empty(chats, monkeypatch, viewer, error):
    chats.say("old", "we fixed the heron pump", **viewer)
    chats.start(**viewer)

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


def test_a_group_never_sees_a_direct_chat_or_another_group(chats):
    chats.say("private", "secretword", "secretreply", key=DM, platform="telegram", sender=ONE)
    chats.say("elsewhere", "otherword", key=GROUP + "8", platform="telegram", sender=ONE)
    chats.say("desk", "deskword")
    chats.say("before", "groupword", key=GROUP, platform="telegram", sender=ONE)
    chats.start(key=GROUP, platform="telegram", sender=ONE)
    _never(chats, "secret", "private", "otherword", "elsewhere", "desk")
    answer = chats.ask()
    assert _sessions(answer) == ["before"]
    assert answer["other_chats_note"].startswith(
        "This window also has 1 other chat (1 message) in this same conversation, newest first in other_chats.")


def test_a_group_does_not_see_a_session_that_was_a_direct_chat_before(chats):
    chats.say("moved", "secretword", key=DM, platform="telegram", sender=ONE, at=NOON - timedelta(days=30))
    chats.say("moved", "groupword", key=GROUP, platform="telegram", sender=ONE)
    chats.start(key=GROUP, platform="telegram", sender=ONE)
    _never(chats, "secretword", "groupword")


def test_a_direct_chat_sees_its_own_conversation_only(chats):
    chats.say("mine", "myword", key=DM, platform="telegram", sender=ONE)
    chats.say("topic", "topicword", key=DM + ":55", platform="telegram", sender=ONE)
    chats.say("shared", "groupword", key=GROUP, platform="telegram", sender=ONE)
    chats.say("theirs", "theirword", key=DM_TWO, platform="telegram", sender=TWO)
    chats.say("theirgroup", "theirgroupword", key=GROUP + "8", platform="telegram", sender=TWO)
    chats.say("desk", "deskword")
    chats.start(key=DM, platform="telegram", sender=ONE)
    _never(chats, "their", "deskword", "\"desk\"", "groupword", "shared", "topicword", "\"topic\"")
    assert _sessions(chats.ask()) == ["mine"]


def test_what_others_wrote_in_a_shared_thread_stays_there(chats):
    key = "agent:main:slack:group:T0AAA:C0BBB:1700000000.000100"
    chats.say("thread", "hello", key=key, platform="slack", sender="slack:U1")
    chats.say("thread", "afterwardssecret", key=key, platform="slack", sender="slack:U2", at=NOON + timedelta(hours=3))
    chats.start(key="agent:main:slack:dm:T0AAA:D0CCC", platform="slack", sender="slack:U1")
    _never(chats, "afterwardssecret", "hello")


@pytest.mark.parametrize("before, viewer", [
    (dict(key=GROUP, platform="telegram", sender=ONE), dict(key=DM, platform="telegram", sender=ONE)),
    (dict(key="agent:main:discord:dm:5", platform="discord"), dict(key=DM, platform="telegram", sender=ONE)),
    (dict(key="agent:work:telegram:dm:1001", platform="telegram", sender=ONE), dict(key=DM, platform="telegram", sender=ONE)),
    (dict(key=GROUP, platform="telegram"), dict(key=GROUP + "8", platform="telegram")),  # The group got another id.
    (dict(key=GROUP, platform="cli"), dict(key=GROUP, platform="telegram")),  # `hermes --resume` of the group's session at the computer.
])
def test_a_session_that_was_another_chat_before_is_not_shown_and_the_answer_says_so(chats, before, viewer):
    chats.say("moved", "earliersecret", at=NOON - timedelta(days=30), **before)
    chats.say("moved", "myword", **viewer)
    chats.start(**viewer)
    _never(chats, "earliersecret", "myword", "\"moved\"")
    answer, day = chats.ask("7d"), NOON.date().isoformat()
    assert "Something is left out, because it is not certain" in answer["other_chats_note"]
    assert answer["coverage"] == "incomplete" and not any(r["start"] <= day <= r["end"] for r in answer["empty_ranges"])


# Every platform Hermes has a key for (gateway/config.py and plugins/platforms), an unknown app, and the ids they use.
PLATFORMS = ("telegram", "discord", "whatsapp", "whatsapp_cloud", "slack", "signal", "mattermost", "matrix", "email", "sms", "api_server",
             "bluebubbles", "relay", "a2a", "buzz", "google_chat", "irc", "line", "ntfy", "photon", "raft", "simplex", "teams", "webui")
IDS = {"api_server": "webui:alice", "teams": "a:1me", "slack": "T0AAA:D0CCC", "matrix": "!room:host", "google_chat": "spaces/AAA", "email": "one@example.org"}
KINDS = ("dm", "group", "channel", "thread")


def _place(platform, kind="dm"):
    return dict(key=f"agent:main:{platform}:{kind}:{IDS.get(platform, '1001')}", platform=platform, sender=f"{platform}:api")


VIEWERS = {
    "direct": dict(key=DM, platform="telegram", sender=ONE), "direct without a sender": dict(key=DM, platform="telegram"),
    "group": dict(key=GROUP, platform="telegram", sender=ONE), "thread": dict(key=GROUP + ":5", platform="telegram", sender=ONE),
    "a2a": dict(key="agent:main:local:dm:local-2", platform="a2a"), "room": dict(key="agent:main:local:dm:local-2", platform="bot_room"),
    "detached": dict(key="agent:main:detached:s1", platform="telegram", sender=ONE), "no key": dict(platform="webui"),
    **{f"{platform} {kind}": _place(platform, kind) for platform in PLATFORMS for kind in KINDS},
}


def _neighbours(viewer):
    """Other people's chats of the same app, with ids around the one that asks, and the same sender everywhere."""
    if key := viewer.get("key"):
        first = key.rsplit(":", 1)[0]
        yield from ({**viewer, "key": other} for other in (key + ":55", key + "7", key[:-1], first, first + ":bob", key.upper(), key + "\U0010ffff"))


@pytest.mark.parametrize("viewer", VIEWERS.values(), ids=VIEWERS)
@pytest.mark.parametrize("own", [False, True])
def test_the_answer_is_the_same_byte_for_byte_with_and_without_somebody_elses_chats(chats, viewer, own):
    chats.start(**viewer)
    if own and viewer.get("key"):
        chats.say("own", "ownword", at=NOON - timedelta(hours=2), **viewer)
    periods = ("yesterday", "7d", "month", f"date:{NOON.date()}", f"date:{(NOON - timedelta(days=3)).date()}")
    before = [tools.lcm_recent({"period": period}, engine=chats.engine) for period in periods]
    for n, other in enumerate((dict(), dict(platform="desktop"), dict(key=DM_TWO, platform="telegram", sender=TWO), dict(key=DM_TWO, platform="telegram"),
                               dict(key=GROUP + "8", platform="telegram", sender=TWO), dict(key="agent:main:discord:dm:5", platform="discord", sender="discord:5"),
                               dict(platform="api_server"), dict(platform=""), dict(key="agent:main:local:dm:local-9", platform="desktop"),
                               *_neighbours(viewer))):
        for days in (0, 1, 3):
            chats.say(f"other{n}", "othersecret", "x" * 3000, at=NOON - timedelta(days=days), **other)
    after = [tools.lcm_recent({"period": period}, engine=chats.engine) for period in periods]
    window = re.compile(r'"end": "[^"]*"')  # A running day ends now.
    assert [window.sub("", text) for text in after] == [window.sub("", text) for text in before]
    assert all("This covers this chat only" in json.loads(text)["other_chats_note"] for text in after)
    assert not own or not viewer.get("key") or "ownword" in after[0]


@pytest.mark.parametrize("viewer", [VIEWERS["direct"], VIEWERS["group"], _place("teams"), _place("api_server")])
def test_very_many_other_chats_do_not_use_up_the_time_of_a_messenger_chat(chats, slow_clock, viewer):
    chats.start(**viewer)
    chats.say("own", "ownword", **viewer)
    before, first = chats.ask(), viewer["key"].rsplit(":", 1)[0]
    with chats.engine._store.connection as conn:
        conn.executemany("INSERT INTO messages(session_id, source, conversation_id, role, content, timestamp, sender_id, sender_source) "
                         "VALUES (?, ?, ?, 'user', 'x', ?, ?, 'gateway_principal')",
                         ((f"other{n}", viewer["platform"] if n % 2 else "cli", f"{first}:a:1x{n}" if n % 2 else f"desk{n}", NOON.timestamp(),
                           viewer["sender"]) for n in range(1600)))
    assert chats.ask() == before and _sessions(before) == ["own"]


def _statements(chats, period):
    seen, conn = [], chats.engine._dag.connection
    conn.set_trace_callback(seen.append)
    answer = chats.ask(period)
    conn.set_trace_callback(None)
    return answer, seen


def _strangers(chats, count=800):
    """Many other direct chats, one message each, with ids around the one that asks."""
    with chats.engine._store.connection as conn:
        conn.executemany("INSERT INTO messages(session_id, source, conversation_id, role, content, timestamp, sender_id, sender_source) "
                         "VALUES (?, 'telegram', ?, 'user', 'x', ?, ?, 'gateway_principal')",
                         ((f"other{n}", f"agent:main:telegram:dm:1001{n}" if n % 2 else f"agent:main:telegram:dm:{n}:7", NOON.timestamp(),
                           f"telegram:1001{n}") for n in range(count)))


@pytest.mark.parametrize("viewer", [VIEWERS["direct"], VIEWERS["group"]])
def test_other_peoples_chats_change_no_statement_of_a_messenger_chat(tmp_path, monkeypatch, viewer):
    monkeypatch.setattr(recent, "monotonic", lambda: 0.0)  # The time that is left stands in a statement.
    chats = Chats(tmp_path, temporal_rollups_enabled=False)  # A background build would change the statements.
    chats.engine._store._ensure_identity_anchor_schema()
    chats.start(**viewer)
    chats.say("own", "ownword", **viewer)
    answer, statements = _statements(chats, "yesterday")
    _strangers(chats)
    after = _statements(chats, "yesterday")
    assert after[0] == answer and _sessions(answer) == ["own"]
    assert [pair for pair in zip(statements, after[1]) if pair[0] != pair[1]] == [] and len(statements) == len(after[1])


def test_a_cut_read_of_a_direct_chat_is_the_same_with_other_peoples_chats_and_gives_no_number(chats, slow_clock):
    viewer = VIEWERS["direct"]
    for n in range(12):
        chats.say(f"own{n}", f"heronword{n}", *["filler"] * 90, at=NOON - timedelta(minutes=50 * n), **viewer)
    chats.start(**viewer)
    before = chats.ask()
    _strangers(chats)
    assert chats.ask() == before
    note = before["other_chats_note"]
    assert "Not everything was looked at" in note and not re.search(r"[0-9]", note)


@pytest.mark.parametrize("viewer, number", [(VIEWERS["direct"], False), (VIEWERS["group"], False), (dict(), True)])
def test_a_text_that_was_not_read_in_time_gives_no_number_in_a_messenger(chats, monkeypatch, viewer, number):
    chats.say("own", "heron", **viewer)
    chats.start(**viewer)

    def cut(*args):
        raise recent._RecentQueryDeadline

    monkeypatch.setattr(recent, "_read_chat_text", cut)
    answer = chats.ask()
    assert _sessions(answer) == ["own"] and "Not everything was looked at" in answer["other_chats_note"]
    assert ("1 other chat (1 message)" in answer["other_chats_note"]) is number


@pytest.mark.parametrize("platform", ["a2a", "bot_room"])
def test_a_peer_or_a_room_hosted_as_local_is_not_the_local_user(chats, platform):
    chats.say("desk", "ownersecret", key="agent:main:local:dm:local-1", platform="desktop")
    chats.say("peer", "peerword", key="agent:main:local:dm:local-3", platform=platform)
    chats.start(key="agent:main:local:dm:local-2", platform=platform)
    _never(chats, "ownersecret", "\"desk\"", "peerword")
    chats.start("mydesk", key="agent:main:local:dm:local-4", platform="desktop")
    answer = chats.ask()
    assert _sessions(answer) == ["desk"] and "peerword" not in json.dumps(answer)


def test_a_direct_chat_without_a_recorded_sender_sees_its_own_conversation_only(chats):
    chats.say("mine", "myword", key=DM, platform="telegram")
    chats.say("theirs", "theirword", key=DM_TWO, platform="telegram", sender=TWO)
    chats.say("desk", "deskword")
    chats.start(key=DM, platform="telegram")
    assert _sessions(chats.ask()) == ["mine"]
    _never(chats, "theirword", "deskword")


@pytest.mark.parametrize("key, platform", [
    ("agent:main:local:room:7", "local"), ("agent:main:slack:dm:T0AAA:G0BBB", "slack"), ("agent:main:matrix:dm:!room:host", "matrix"), ("agent:main:telegram:dm", "telegram"),
    ("agent:main:ntfy:dm:7", "ntfy"), ("agent:main:raft:dm:7", "raft"), ("agent:main:a2a:dm:7", "a2a"),
])
def test_a_direct_chat_of_any_messenger_sees_no_other_chat_there(chats, key, platform):
    chats.say("private", "secretword", key=f"agent:main:{platform}:dm:D0123", platform=platform, sender=ONE)
    chats.start(key=key, platform=platform, sender=ONE)
    _never(chats, "secretword", "private")


@pytest.mark.parametrize("mine, theirs", [("webui:alice", "webui:bob"), ("alice", "alice:bob"), ("alice:bob", "alice"), ("alice", "bob")])
def test_users_of_the_api_server_do_not_see_each_other(chats, mine, theirs):
    api = "agent:main:api_server:dm:"  # Hermes gives all of them the same sender.
    chats.say(theirs, "bobsecret", "answerbob", key=api + theirs, platform="api_server", sender="api_server:api")
    chats.start("new", key=api + mine, platform="api_server", sender="api_server:api")
    _never(chats, "bobsecret", "answerbob")


def test_a_teams_group_that_came_without_a_type_does_not_see_another_one(chats):
    teams = "agent:main:teams:dm:19:"
    chats.say("g1", "said in the first group", key=teams + "one@thread.v2", platform="teams", sender="teams:u1")
    chats.start(key=teams + "two@thread.v2", platform="teams", sender="teams:u1")
    _never(chats, "said in the first group")


# A text is shown only if every message behind it was said in this conversation.

HERE = dict(key=GROUP, platform="telegram", sender=ONE)
ELSEWHERE = {"computer": dict(), "direct chat": dict(key=DM_TWO, platform="telegram", sender=TWO), "older id": dict(key=GROUP + "8", platform="telegram")}


def _merged(chats, session, text, nodes, at=NOON):
    return chats.engine._dag.add_node(SummaryNode(
        session_id=session, summary=text, source_ids=nodes, source_type="nodes", depth=1, token_count=9, source_token_count=90,
        created_at=at.timestamp(), earliest_at=at.timestamp(), latest_at=at.timestamp() + 60))


def _node_ids(chats):
    return [row[0] for row in chats.engine._dag.connection.execute("SELECT node_id FROM summary_nodes ORDER BY node_id")]


@pytest.mark.parametrize("merged", [False, True])
@pytest.mark.parametrize("before", ELSEWHERE.values(), ids=ELSEWHERE)
def test_a_summary_of_words_from_elsewhere_is_not_shown(chats, before, merged):
    """/new can hand the summaries of the old session to the new one, and no record joins the two."""
    private = chats.say("before", "private words", "private answer", **before)
    here = chats.say("after", "now in here", "good", at=NOON + timedelta(hours=1), **HERE)
    chats.say("after", "not covered", at=NOON + timedelta(hours=2), **HERE)
    chats.summary("after", "PRIVATESUMMARY of the time before", private)
    if merged:
        chats.summary("after", "a summary of here", here, at=NOON + timedelta(hours=1))
        _merged(chats, "after", "PRIVATESUMMARY of both", _node_ids(chats))
        with chats.engine._store.connection as conn:  # The older ones are gone from sight, only the merged one is left there.
            conn.execute("UPDATE summary_nodes SET session_id = 'before' WHERE source_type = 'messages'")
    chats.start(**HERE)
    _never(chats, "PRIVATESUMMARY", "private")
    answer = chats.ask()
    text = json.dumps(answer)
    assert "now in here" in text and "not covered" in text
    assert "Something is left out" in answer["other_chats_note"] and answer["coverage"] == "incomplete"


@pytest.mark.parametrize("event_time_dates", [True, False])
def test_a_summary_that_reaches_back_to_words_from_elsewhere_is_not_shown(tmp_path, event_time_dates):
    """Only a message of another day is from elsewhere: the summary of the asked day covers it too."""
    chats = Chats(tmp_path, event_time_dates=event_time_dates)
    private = chats.say("before", "private words", at=NOON - timedelta(days=3))
    chats.summary("after", "PRIVATESUMMARY", private + chats.say("after", "now in here", **HERE))
    chats.start(**HERE)
    _never(chats, "PRIVATESUMMARY", "private words")
    assert "now in here" in json.dumps(chats.ask())


def test_a_summary_and_a_merged_one_of_this_chats_own_words_are_shown(chats):
    ids = chats.say("before", "rawone", "rawtwo", "rawthree", "rawfour", **HERE)
    chats.summary("before", "first half", ids[:2])
    chats.summary("before", "second half", ids[2:])
    _merged(chats, "after", "Both halves together.", _node_ids(chats))
    chats.say("after", "later", at=NOON + timedelta(hours=1), **HERE)
    chats.start(**HERE)
    answer = chats.ask()
    assert "half" in json.dumps(answer) and "rawone" not in json.dumps(answer) and "left out" not in answer["other_chats_note"]


@pytest.mark.parametrize("ruin", ["message", "node", "nothing behind it", "not a list of messages"])
def test_a_summary_whose_messages_are_gone_is_not_shown(chats, ruin):
    ids = chats.say("before", "rawone", "rawtwo", **HERE)
    chats.summary("before", "SUMMARY", ids)
    _merged(chats, "after", "SUMMARY of it", _node_ids(chats))
    chats.say("after", "later", at=NOON + timedelta(hours=1), **HERE)
    with chats.engine._store.connection as conn:
        if ruin == "message":
            conn.execute("DELETE FROM messages WHERE store_id = ?", (ids[0],))
        elif ruin == "node":
            conn.execute("DELETE FROM summary_nodes WHERE source_type = 'messages'")
        elif ruin == "nothing behind it":
            conn.execute("UPDATE summary_nodes SET source_ids = '[]'")
        else:
            conn.execute("UPDATE summary_nodes SET source_type = 'other'")
    chats.start(**HERE)
    _never(chats, "SUMMARY")
    assert "Something is left out" in chats.ask()["other_chats_note"]


def test_a_real_compaction_after_a_handover_into_a_group(tmp_path):
    chats = Chats(tmp_path, temporal_rollups_enabled=False)

    def start(session, key=GROUP, platform="telegram", **more):
        chats.engine.on_session_start(session, platform=platform, context_length=200000, hermes_home=str(tmp_path), conversation_id=key, **more)

    start("seg1", "seg1", "cli")
    chats.summary("seg1", "PRIVATESUMMARY of the time at the computer", chats.say("seg1", "private words", "private answer"))
    start("seg1")  # Hermes' /handoff: the same session under the key of the group.
    chats.say("seg1", "now in the group", at=NOON + timedelta(hours=1), **HERE)
    start("seg2", boundary_reason="compression", old_session_id="seg1")
    chats.say("seg2", "after the compaction", at=NOON + timedelta(hours=2), **HERE)
    for session in ("third", "fourth"):
        chats.engine.on_session_end(chats.engine.current_session_id, [])
        start(session)
        chats.say(session, "hello", at=datetime.now(timezone.utc), **HERE)
    _never(chats, "PRIVATESUMMARY", "private")
    assert "Something is left out" in chats.ask()["other_chats_note"]


@pytest.mark.parametrize("hops", [1, 40])
def test_a_chat_that_goes_on_from_one_elsewhere_is_not_shown(chats, hops):
    """What a compaction keeps can be stored once more, under the id of the conversation it goes on in."""
    chats.say("seg0", "private words", at=NOON - timedelta(days=30))
    for n in range(1, hops + 1):
        chats.say(f"seg{n}", "private words", "groupword", at=NOON - timedelta(hours=n - hops), **HERE)
        chats.engine._store.write_metadata_json([f"rotation_predecessor_session:seg{n}"], json.dumps(f"seg{n - 1}"))
    chats.start(**HERE)
    _never(chats, "private words")


@pytest.mark.parametrize("record", ["reowned_session_rows", "session_route_names"])
def test_messages_that_a_compaction_took_over_are_not_shown(chats, record):
    """#1250: their conversation id is the new one now. Only LCM-X's record of the move still tells it."""
    chats.say("moved", "private words", **HERE)
    chats.engine._store.write_metadata_json([f"{record}:moved"], json.dumps([]))
    chats.start(**HERE)
    _never(chats, "private words")
    assert "Something is left out" in chats.ask()["other_chats_note"]


def _hermes(chats, *rows):
    with sqlite3.connect(chats.path / "state.db") as host:
        host.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, parent_session_id TEXT, source TEXT, model_config TEXT)")
        host.executemany("INSERT INTO sessions VALUES (?, ?, ?, ?)", [
            (name, parent, source, json.dumps({"_branched_from": parent} if parent else {})) for name, parent, source in rows])


@pytest.mark.parametrize("between", [False, True])
def test_a_branch_of_a_chat_from_elsewhere_is_not_shown(chats, between):
    """/branch copies the messages, and LCM-X stores the copies under the id of the chat that has the branch."""
    _hermes(chats, ("desk", None, "telegram"), ("first", "desk", "telegram"), ("second", "first", "telegram"))
    chats.say("desk", "private words", "private answer")
    copies = chats.say("first", "private words", "private answer", "here", **HERE)
    if between:
        copies = chats.say("second", "private words", "private answer", "here", "good", "there", **HERE)
    chats.summary("second" if between else "first", "PRIVATESUMMARY of the copies", copies[:2])
    chats.start(**HERE)
    _never(chats, "private", "PRIVATESUMMARY")
    answer = chats.ask()
    assert _sessions(answer) == [] and "Something is left out" in answer["other_chats_note"]


@pytest.mark.parametrize("started, viewer, shown", [
    ("cli", HERE, False), ("desktop", HERE, False), ("discord", HERE, False), ("telegram", HERE, True),
    ("a client's own name", _place("api_server"), True), ("cli", _place("api_server"), False),
])
def test_a_session_that_hermes_started_elsewhere_is_not_shown(chats, started, viewer, shown):
    """LCM-X can come in after a move and store all of the session under the id it has by then. Hermes' row still tells the start."""
    _hermes(chats, ("moved", None, started))
    chats.say("moved", "earlier words", **viewer)
    chats.start(**viewer)
    answer = chats.ask()
    assert ("earlier words" in json.dumps(answer)) is shown and ("Something is left out" in answer["other_chats_note"]) is not shown


def test_a_branch_nobody_can_check_is_not_shown(chats):
    chats.say("branch", "private words", **HERE)
    (chats.path / "state.db").write_bytes(b"not a database, " * 64)
    chats.start(**HERE)
    _never(chats, "private words")
    assert "Something is left out" in chats.ask()["other_chats_note"]


def test_a_day_text_is_never_used_outside_the_computer(chats, monkeypatch):
    from hermes_lcm import rollup_builder

    monkeypatch.setattr(rollup_builder, "summarize_with_escalation", lambda text, **_: ("The day text about herons.", 1))
    chats.summary("old", "a plain summary", chats.say("old", "rawone", "rawtwo", **HERE))
    for _ in range(4):
        rollup_builder.run_rollup_maintenance(chats.engine._dag, chats.config, "old")
    chats.start(**HERE)
    content = chats.ask()["other_chats"][0]["content"]
    assert content == "a plain summary"


@pytest.mark.parametrize("before", ["", "a question first: "])
def test_a_copy_of_a_summary_that_cannot_be_taken_off_is_not_shown(chats, before):
    copy = "[Recent Summary (d0, node 99)]\nPRIVATESUMMARY" + " and more" * 200 + "\n[Expand for details: node link]\n\nmy words"
    chats.say("old", before + copy, "good", **HERE)
    chats.start(**HERE)
    _never(chats, "PRIVATESUMMARY")
    answer = chats.ask()
    assert "good" in answer["other_chats"][0]["content"] and "Something is left out" in answer["other_chats_note"]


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


@pytest.mark.parametrize("session", ["cron_7_20261224_0900", "lcm-sidecar:1", "bg_101500_aa11bb"])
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


def test_the_last_finished_session_shows_the_words_no_summary_has(chats):
    chats.start("first", key=DM, platform="telegram", sender=ONE)
    ids = chats.say("first", "rawone", "rawtwo", key=DM, platform="telegram", sender=ONE)
    chats.summary("first", "The heron pump was repaired.", ids)
    chats.say("first", "afterwards we ate", key=DM, platform="telegram", sender=ONE, at=NOON + timedelta(hours=1))
    chats.engine.on_session_end("first", [])
    chats.start("second", key=DM, platform="telegram", sender=ONE)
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
    who = dict(key=DM, platform="telegram", sender=ONE)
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
    who = dict(key=DM, platform="telegram", sender=ONE)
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
    who = dict(key=DM, platform="telegram", sender=ONE)
    for n in range(6):
        chats.say(f"part{n}", f"word{n}", at=NOON - timedelta(hours=n), **who)
    chats.start(**who)
    answer = chats.ask()
    (chat,) = answer["other_chats"]
    assert "1 other chat (6 messages) in this same conversation, newest" in answer["other_chats_note"]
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


# The room and the time, together with the running chat's own words of the day.

def _shares(answer):
    own = sum(len(json.dumps(line, ensure_ascii=False)) for day in answer["sections"] for line in day.get("messages", []))
    return own, len(json.dumps(answer.get("other_chats", []), ensure_ascii=False))


LONG = ["my long word " * 40, "long answer " * 80] * 30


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
    who = dict(key=DM, platform="telegram", sender=ONE)
    chats.start("first", **who)
    chats.say("first", "we fixed the heron pump", "the valve was stuck", **who)
    chats.engine.on_session_end("first", [])
    chats.start("second", **who)
    answer = chats.ask()
    text = json.dumps(answer)
    assert (text.count("heron pump"), text.count("valve was stuck")) == (1, 1) and answer["other_chats"][0]["in_sections"] is True
    assert "without content" not in answer["other_chats_note"]


@pytest.mark.parametrize("who", [dict(), dict(key=DM, platform="telegram")])
def test_what_a_branch_copied_counts_once_on_the_day_it_was_said(chats, who):
    now = datetime.now(timezone.utc)
    if now.hour == 0 and now.minute < 10:
        pytest.skip("the branch would be made yesterday")
    with sqlite3.connect(chats.path / "state.db") as host:
        host.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, parent_session_id TEXT, source TEXT, model_config TEXT)")
        source = who.get("platform", "cli")
        host.executemany("INSERT INTO sessions VALUES (?, ?, ?, ?)", [
            ("first", None, source, "not json"), ("branch", "first", source, json.dumps({"_branched_from": "first"}))])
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


def test_a_command_line_chat_sees_every_profile_of_the_store(chats):
    chats.say("work", "workword", key="agent:work:local:dm:7", platform="desktop")
    chats.start()
    assert _sessions(chats.ask()) == ["work"]


def test_an_answer_for_lcm_retrieve_has_no_other_chats(chats):
    chats.say("old", "we fixed the heron pump")
    chats.start()
    answer = json.loads(tools.lcm_recent({"period": "yesterday"}, engine=chats.engine, require_summary_leads=True))
    assert "other_chats" not in answer and "other_chats_note" not in answer


def test_local_days_decide_which_day_a_message_belongs_to(tmp_path):
    chats = Chats(tmp_path, local_days=True, summary_time_zone="Asia/Tokyo")
    midnight = datetime.now(ZoneInfo("Asia/Tokyo")).replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=1)
    chats.say("before", "otter", at=midnight - timedelta(minutes=30))
    chats.say("after", "heron", at=midnight + timedelta(minutes=30))
    chats.start()
    assert _sessions(chats.ask()) == ["after"]


@pytest.mark.parametrize("viewer", [dict(), dict(key=DM, platform="telegram", sender=ONE), dict(key=GROUP, platform="telegram")])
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


def test_somebody_elses_long_chat_costs_a_direct_chat_nothing(chats):
    _fill(chats, "desk", 30_000, NOON - timedelta(days=60))
    chats.say("desk", "one word yesterday")
    chats.say("mine", "myword", key=DM, platform="telegram", sender=ONE)
    chats.start(key=DM, platform="telegram", sender=ONE)
    steps, answer = _steps(chats, "yesterday")
    assert _sessions(answer) == ["mine"] and steps < 100


def test_one_later_stored_message_does_not_open_its_whole_session(chats):
    chats.engine._store._ensure_identity_anchor_schema()
    day = NOON - timedelta(days=60)
    chats.say("long", "said at night", at=day, stored=day + timedelta(hours=13))
    _fill(chats, "long", 30_000, day + timedelta(days=1))
    chats.start()
    steps, answer = _steps(chats, f"date:{day.date()}")
    assert "said at night" in json.dumps(answer) and answer["other_chats"][0]["messages"] == 1 and steps < 100
