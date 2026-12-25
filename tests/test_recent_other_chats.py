"""lcm_recent and the other chats of the same person (issue 3280): made-up stores, the real engine."""

import json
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
    assert answer["other_chats_note"].startswith("This window also has 1 other chat (2 messages) of this person")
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


def test_a_direct_chat_sees_what_its_person_wrote_and_nobody_else(chats):
    chats.say("mine", "myword", key=DM, platform="telegram", sender=ONE)
    chats.say("shared", "groupword", key=GROUP, platform="telegram", sender=ONE)
    chats.say("theirs", "theirword", key=DM_TWO, platform="telegram", sender=TWO)
    chats.say("theirgroup", "theirgroupword", key=GROUP + "8", platform="telegram", sender=TWO)
    chats.say("desk", "deskword")
    chats.start(key=DM, platform="telegram", sender=ONE)
    _never(chats, "their", "deskword", "\"desk\"")
    answer = chats.ask()
    assert sorted(_sessions(answer)) == ["mine", "shared"]
    assert "Not listed: 1 other chat (1 message)" in answer["other_chats_note"]
    assert "whose it is." in answer["other_chats_note"] and "lcm_grep" not in answer["other_chats_note"]


def test_a_direct_chat_without_a_recorded_sender_sees_its_own_conversation_only(chats):
    chats.say("mine", "myword", key=DM, platform="telegram")
    chats.say("theirs", "theirword", key=DM_TWO, platform="telegram", sender=TWO)
    chats.say("desk", "deskword")
    chats.start(key=DM, platform="telegram")
    assert _sessions(chats.ask()) == ["mine"]
    _never(chats, "theirword", "deskword")


@pytest.mark.parametrize("key, platform", [
    ("agent:main:local:room:7", "local"), ("agent:main:slack:dm:T0AAA:G0BBB", "slack"), ("agent:main:matrix:dm:!room:host", "matrix"), ("agent:main:telegram:dm", "telegram"),
])
def test_a_direct_key_that_can_hold_more_people_is_treated_as_a_group(chats, key, platform):
    chats.say("private", "secretword", key=f"agent:main:{platform}:dm:D0123", platform=platform, sender=ONE)
    chats.start(key=key, platform=platform, sender=ONE)
    _never(chats, "secretword", "private")


def test_two_senders_in_one_direct_chat_make_it_a_group(chats):
    chats.say("private", "secretword", key=GROUP, platform="telegram", sender=ONE)
    chats.say("both", "hello", key=DM, platform="telegram", sender=TWO, at=NOON - timedelta(days=40))
    chats.start(key=DM, platform="telegram", sender=ONE)
    _never(chats, "secretword", "private")


def test_local_and_messenger_chats_mix_only_for_one_person(chats):
    chats.say("phone", "phoneword", key=DM, platform="telegram", sender=ONE)
    chats.start()
    assert _sessions(chats.ask()) == ["phone"]
    chats.say("theirs", "theirword", key=DM_TWO, platform="telegram", sender=TWO, at=NOON - timedelta(days=50))
    answer = chats.ask()
    assert _sessions(answer) == [] and "phone" not in json.dumps(answer)
    assert "Not listed: 1 other chat (1 message)" in answer["other_chats_note"]
    assert "If the person agrees, search them with lcm_grep" in answer["other_chats_note"]


@pytest.mark.parametrize("other", [
    dict(key=GROUP, platform="telegram", sender=ONE), dict(key=DM_TWO, platform="telegram"), dict(platform="telegram"), dict(platform=""),
])
def test_a_group_or_an_unknown_chat_anywhere_in_the_store_stops_the_mix(chats, other):
    chats.say("phone", "phoneword", key=DM, platform="telegram", sender=ONE)
    chats.say("long ago", "hello", at=NOON - timedelta(days=50), **other)
    chats.start()
    _never(chats, "phoneword", "phone\"")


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
