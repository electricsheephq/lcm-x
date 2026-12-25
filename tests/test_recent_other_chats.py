"""lcm_recent and the other chats of the same person (issue 3280): made-up stores, the real engine."""

import json
import re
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


def test_a_cut_read_is_said(chats, monkeypatch):
    chats.say("old", "we fixed the heron pump")
    chats.start()

    def cut(*args):
        raise recent._RecentQueryDeadline

    monkeypatch.setattr(recent, "_other_sessions", cut)
    answer = chats.ask("7d")
    assert "Not every other chat was read" in answer["other_chats_note"]
    assert answer["coverage"] == "incomplete" and "other_chats" in answer["incomplete_reasons"]


def test_many_chats_are_counted_and_only_some_named(chats):
    for n in range(60):
        chats.say(f"old{n:02}", f"word {n} " + "long talk " * 200, at=NOON - timedelta(minutes=5 * n))
    chats.start()
    answer = chats.ask("7d")
    assert "60 other chats (60 messages)" in answer["other_chats_note"]
    assert f"{60 - len(answer['other_chats'])} more did not fit" in answer["other_chats_note"]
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
    assert "1 other chat (1 message) of this same conversation" in answer["other_chats_note"]


def test_a_group_does_not_see_a_session_that_was_a_direct_chat_before(chats):
    chats.say("moved", "secretword", key=DM, platform="telegram", sender=ONE, at=NOON - timedelta(days=30))
    chats.say("moved", "groupword", key=GROUP, platform="telegram", sender=ONE)
    chats.start(key=GROUP, platform="telegram", sender=ONE)
    _never(chats, "secretword", "groupword")


def test_a_direct_chat_sees_the_direct_chats_of_the_same_sender_only(chats):
    chats.say("mine", "myword", key=DM, platform="telegram", sender=ONE)
    chats.say("topic", "topicword", key=DM + ":55", platform="telegram", sender=ONE)
    chats.say("shared", "groupword", key=GROUP, platform="telegram", sender=ONE)
    chats.say("theirs", "theirword", key=DM_TWO, platform="telegram", sender=TWO)
    chats.say("theirgroup", "theirgroupword", key=GROUP + "8", platform="telegram", sender=TWO)
    chats.say("desk", "deskword")
    chats.start(key=DM, platform="telegram", sender=ONE)
    _never(chats, "their", "deskword", "\"desk\"", "groupword", "shared")
    assert sorted(_sessions(chats.ask())) == ["mine", "topic"]


def test_what_others_wrote_in_a_shared_thread_stays_there(chats):
    key = "agent:main:slack:group:T0AAA:C0BBB:1700000000.000100"
    chats.say("thread", "hello", key=key, platform="slack", sender="slack:U1")
    chats.say("thread", "afterwardssecret", key=key, platform="slack", sender="slack:U2", at=NOON + timedelta(hours=3))
    chats.start(key="agent:main:slack:dm:T0AAA:D0CCC", platform="slack", sender="slack:U1")
    _never(chats, "afterwardssecret", "hello")


def test_a_direct_chat_that_was_a_group_before_is_not_shown(chats):
    chats.say("moved", "groupsecret", key=GROUP, platform="telegram", sender=ONE, at=NOON - timedelta(days=30))
    chats.say("moved", "myword", key=DM + ":55", platform="telegram", sender=ONE)
    chats.start(key=DM, platform="telegram", sender=ONE)
    _never(chats, "groupsecret", "myword")


def test_a_direct_chat_in_which_somebody_else_wrote_is_not_shown(chats):
    chats.say("both", "othersecret", key=DM + ":55", platform="telegram", sender=TWO, at=NOON - timedelta(days=30))
    chats.say("both", "myword", key=DM + ":55", platform="telegram", sender=ONE)
    chats.start(key=DM, platform="telegram", sender=ONE)
    _never(chats, "othersecret", "myword")


VIEWERS = {
    "direct": dict(key=DM, platform="telegram", sender=ONE), "direct without a sender": dict(key=DM, platform="telegram"),
    "group": dict(key=GROUP, platform="telegram", sender=ONE), "thread": dict(key=GROUP + ":5", platform="telegram", sender=ONE),
    "a2a": dict(key="agent:main:local:dm:local-2", platform="a2a"), "room": dict(key="agent:main:local:dm:local-2", platform="bot_room"),
    "unknown": dict(platform="webui"),
}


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
                               dict(platform="api_server"), dict(platform=""), dict(key="agent:main:local:dm:local-9", platform="desktop"))):
        for days in (0, 1, 3):
            chats.say(f"other{n}", "othersecret", "x" * 3000, at=NOON - timedelta(days=days), **other)
    after = [tools.lcm_recent({"period": period}, engine=chats.engine) for period in periods]
    window = re.compile(r'"end": "[^"]*"')  # A running day ends now.
    assert [window.sub("", text) for text in after] == [window.sub("", text) for text in before]
    assert all("This covers this" in json.loads(text)["other_chats_note"] for text in after)


@pytest.mark.parametrize("platform", ["a2a", "bot_room"])
def test_a_peer_or_a_room_hosted_as_local_is_not_the_local_user(chats, platform):
    chats.say("desk", "ownersecret", key="agent:main:local:dm:local-1", platform="desktop")
    chats.say("peer", "peerword", key="agent:main:local:dm:local-3", platform=platform)
    chats.start(key="agent:main:local:dm:local-2", platform=platform)
    _never(chats, "ownersecret", "\"desk\"", "peerword")
    chats.start("mydesk", key="agent:main:local:dm:local-4", platform="desktop")
    answer = chats.ask()
    assert _sessions(answer) == ["desk"] and "peerword" not in json.dumps(answer)


def test_many_tool_rows_do_not_hide_who_asks(chats):
    chats.say("mine", "myword", key=DM + ":55", platform="telegram", sender=ONE)
    chats.start(key=DM, platform="telegram", sender=ONE)
    chats.say("new", *["tool output"] * 220, key=DM, platform="telegram", roles=("tool",), at=datetime.now(timezone.utc) - timedelta(hours=4))
    assert "mine" in _sessions(chats.ask())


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
def test_a_direct_key_that_can_hold_more_people_is_treated_as_a_group(chats, key, platform):
    chats.say("private", "secretword", key=f"agent:main:{platform}:dm:D0123", platform=platform, sender=ONE)
    chats.start(key=key, platform=platform, sender=ONE)
    _never(chats, "secretword", "private")


def test_two_senders_in_one_direct_chat_make_it_a_group(chats):
    chats.say("private", "secretword", key=DM + ":55", platform="telegram", sender=ONE)
    chats.say("both", "hello", key=DM, platform="telegram", sender=TWO, at=NOON - timedelta(days=40))
    chats.start(key=DM, platform="telegram", sender=ONE)
    _never(chats, "secretword", "private")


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


def test_a_full_running_chat_gives_up_room_to_name_the_others(chats):
    chats.summary("new", "running words " * 4000, chats.say("new", "one", "two"))
    chats.start()
    chats.say("old", "we fixed the heron pump")
    answer = chats.ask()
    assert _sessions(answer) == ["old"] and answer["sections"][0]["content"].startswith("running words") and answer["truncated"]


def test_long_messages_are_cut_and_the_persons_words_get_more(chats):
    chats.say("old", *["mine " * 200, "theirs " * 1000] * 40)
    chats.start()
    answer = chats.ask()
    chat = answer["other_chats"][0]
    assert chat["content_truncated"] and answer["truncated"]
    lines = chat["content"].split("\n")
    assert len(lines) == 80 and len(lines[0]) > len(lines[1]) >= 80


def test_messages_left_out_are_said(chats):
    chats.say("old", *["tiny"] * 450)
    chats.start()
    chat = chats.ask()["other_chats"][0]
    assert chat["messages"] == 450 and chat["content_truncated"]


def test_the_switch_leaves_the_sentence_and_the_calls(tmp_path, monkeypatch):
    monkeypatch.setenv("LCM_RECENT_OTHER_CHATS", "false")
    chats = Chats(tmp_path, recent_other_chats=LCMConfig.from_env().recent_other_chats)
    chats.say("old", "we fixed the heron pump")
    chats.start()
    answer = chats.ask("7d")
    assert "heron" not in json.dumps(answer) and _sessions(answer) == ["old"]
    assert "1 without content: call the tool in load_rest to read it." in answer["other_chats_note"]
    assert answer["coverage"] == "incomplete"


def test_local_days_decide_which_day_a_message_belongs_to(tmp_path):
    chats = Chats(tmp_path, local_days=True, summary_time_zone="Asia/Tokyo")
    tokyo_midnight = datetime.now(ZoneInfo("Asia/Tokyo")).replace(
        hour=0, minute=0, second=0, microsecond=0)
    chats.say("late", "heron", at=tokyo_midnight - timedelta(minutes=30))
    chats.say("early", "otter", at=tokyo_midnight - timedelta(days=1, minutes=30))
    chats.start()
    assert _sessions(chats.ask()) == ["late"]


def test_no_query_scans_the_messages(chats):
    for n in range(30):
        chats.say(f"old{n}", "word", key=DM if n % 2 else None, platform="telegram" if n % 2 else "cli", sender=ONE if n % 2 else None)
    chats.start()
    conn, seen = chats.engine._dag.connection, []
    conn.set_trace_callback(seen.append)
    chats.ask()
    chats.ask("30d")
    conn.set_trace_callback(None)
    plans = [row[3] for sql in dict.fromkeys(seen) if sql.lstrip().startswith(("SELECT", "WITH"))
             for row in conn.execute("EXPLAIN QUERY PLAN " + sql)]
    assert any("idx_msg_session_ts" in plan for plan in plans)
    assert not [plan for plan in plans if plan.startswith("SCAN") and "messages" in plan]
