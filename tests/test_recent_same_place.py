# ruff: noqa: F811
"""lcm_recent in a messenger and the earlier sessions of the same conversation (issue 3280): made-up stores, the real engine."""

import json
import re
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Barrier, Event, Lock, get_ident

import pytest

from hermes_lcm import engine, recent
from hermes_lcm.dag import SummaryNode
from hermes_lcm.externalize import _build_externalized_placeholder
from hermes_lcm.summary_prefix import summary_part_renderings
from tests.test_recent_other_chats import (  # noqa: F401
    DM, DM_TWO, GROUP, NOON, ONE, TWO, WINDOW, Chats, _never, _place, _sessions, _statements, chats, hermes, slow_clock,
    KINDS, PLATFORMS, same_day,
)

HERE = dict(key=GROUP, platform="telegram", sender=ONE)
DIRECT = dict(key=DM, platform="telegram", sender=ONE)
LEFT_OUT = "Something is left out, because it is not certain that all of it was said in this chat."


def _hermes(chats, *sessions, app="telegram", parent=None, said=1, **more):
    """Rows of sessions in Hermes' own database, each with `said` messages. `more` overrides columns."""
    with sqlite3.connect(chats.path / "state.db") as host:
        for session in sessions:
            row = {"id": session, "parent_session_id": parent, "source": app, "created_source": app,
                   "model_config": json.dumps({"_branched_from": parent} if parent else {}), "started_at": None, "handoff_state": None, **more}
            host.execute("INSERT OR REPLACE INTO sessions (id, parent_session_id, source, created_source, model_config, started_at, "
                         "handoff_state) VALUES (:id, :parent_session_id, :source, :created_source, :model_config, "
                         ":started_at, :handoff_state)", row)
            host.executemany("INSERT INTO messages (session_id, role) VALUES (?, 'user')", [(session,)] * said)


def _bind(chats, session, key=None, platform="cli", sender=None, **more):
    """What Hermes calls when it makes an agent for the session, before the turn."""
    chats.engine.on_session_start(session, platform=platform, context_length=200000, hermes_home=str(chats.path),
                                  **({"conversation_id": key} if key else {}), **more)


class _Helper:
    """The agent that Hermes' gateway makes only to compact: it names no platform itself, so LCM-X hears "cli" (agent/agent_init.py)."""

    def __init__(self, chats, session, platform=None):
        self.session_id, self.platform = session, platform
        _bind(chats, session)

    def store(self, engine, *messages):
        self.platform = "gateway_hygiene"  # gateway/run_turn_hygiene.py stamps it once the agent is made
        engine._maybe_reclassify_current_session_as_auxiliary_before_message_ingest()
        engine.ingest([*messages])


def _begin(chats, place, *sessions, **more):
    """Sessions that begin in `place`: Hermes makes the row, then the agent, and the first turn writes the first message."""
    for session in sessions:
        _hermes(chats, session, app=place["platform"], said=0, **more)
        _bind(chats, session, **place)
        with sqlite3.connect(chats.path / "state.db") as host:
            host.execute("INSERT INTO messages (session_id, role) VALUES (?, 'user')", (session,))


def _began(chats):
    """{session: where it began, by LCM-X's note}"""
    return {key.split(":", 1)[1]: json.loads(value) for key, value in chats.engine._store.connection.execute(
        "SELECT key, value FROM metadata WHERE key LIKE 'session_began:%'")}


def _node(chats, session, text, sources, kind="messages", at=NOON):
    return chats.engine._dag.add_node(SummaryNode(
        session_id=session, summary=text, source_ids=sources, source_type=kind, depth=int(kind == "nodes"), token_count=9, source_token_count=90,
        created_at=at.timestamp(), earliest_at=at.timestamp(), latest_at=at.timestamp() + 60))


# What a chat in a messenger gets.

@pytest.mark.parametrize("viewer", [DIRECT, HERE, _place("api_server"), _place("teams")])
def test_a_new_chat_in_a_messenger_gets_the_earlier_sessions_of_its_conversation(chats, viewer):
    _begin(chats, viewer, "before")
    ids = chats.say("before", "rawone", "rawtwo", **viewer)
    chats.summary("before", "The heron pump was repaired.", ids)
    chats.say("before", "afterwards we ate", at=NOON + timedelta(hours=1), **viewer)
    chats.start(**viewer)
    answer = chats.ask()
    assert answer["other_chats_note"].startswith("This window also has 1 other chat (3 messages) in this same conversation, newest first in other_chats.")
    assert "This covers this chat only" in answer["other_chats_note"]
    (chat,) = answer["other_chats"]
    assert chat["content"].split("\n")[0] == "The heron pump was repaired." and "afterwards we ate" in chat["content"] and "rawone" not in chat["content"]


@pytest.mark.parametrize("indexed", [True, False])
def test_earlier_group_session_uses_the_same_midnight_rule(chats, monkeypatch, indexed):
    midnight = NOON + timedelta(hours=12)

    class FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            now = midnight + timedelta(hours=12)
            return now.astimezone(tz) if tz else now.replace(tzinfo=None)

    monkeypatch.setattr(recent, "datetime", FrozenDateTime)
    _begin(chats, HERE, "before", "current")
    late = "sent at 23:50 and stored at 00:20"
    within_grace = "sent at 23:59 and stored at 00:02"
    chats.say("before", late, at=midnight - timedelta(minutes=10), stored=midnight + timedelta(minutes=20), **HERE)
    chats.say("before", within_grace, at=midnight - timedelta(minutes=1), stored=midnight + timedelta(minutes=2), **HERE)
    if indexed:
        chats.engine._store._ensure_identity_anchor_schema()

    yesterday, today = chats.ask("yesterday"), chats.ask("today")
    (evening,) = yesterday["other_chats"]
    (morning,) = today["other_chats"]
    assert evening["messages"] == morning["messages"] == 1
    assert late in evening["content"] and within_grace not in evening["content"]
    assert within_grace in morning["content"] and late not in morning["content"]
    stored = midnight + timedelta(minutes=2)
    assert morning["start"] == morning["end"] == stored.strftime("%Y-%m-%dT%H:%M:%SZ")
    sent = (midnight - timedelta(minutes=1)).timestamp()
    assert morning["load_rest"][0]["time_from"] == morning["load_rest"][0]["time_to"] == sent

    chats.say("before", late, at=midnight - timedelta(minutes=10), stored=midnight + timedelta(minutes=25), **HERE)
    (evening,) = chats.ask("yesterday")["other_chats"]
    assert evening["messages"] == evening["content"].count(late) == (1 if indexed else 2)
    assert late not in json.dumps(chats.ask("today"))


def test_the_topics_of_a_direct_chat_do_not_reach_each_other(chats):
    _begin(chats, {**DIRECT, "key": DM + ":55"}, "topic")
    chats.say("topic", "topicword", **{**DIRECT, "key": DM + ":55"})
    chats.start(**DIRECT)
    _never(chats, "topicword", "\"topic\"")
    assert "not its other topics" in chats.ask()["other_chats_note"]


VIEWERS = {"detached": dict(key="agent:main:detached:s1", platform="telegram", sender=ONE), "a2a": dict(key="agent:main:local:dm:local-2", platform="a2a"),
           "room": dict(key="agent:main:local:dm:local-2", platform="bot_room"), "moved from the computer": dict(key=GROUP, platform="cli", sender=ONE),
           "local room": dict(key="agent:main:local:room:7", platform="desktop"), "no sender": dict(key=DM, platform="telegram"),
           **{f"{platform} {kind}": _place(platform, kind) for platform in PLATFORMS if "webhook" not in platform for kind in KINDS}}


def _neighbours(viewer):
    """Other people's chats of the same app, with ids around the one that asks, and the same sender everywhere."""
    first = viewer["key"].rsplit(":", 1)[0]
    yield from ({**viewer, "key": key} for key in (
        viewer["key"] + ":55", viewer["key"] + "7", viewer["key"][:-1], first, first + ":bob", viewer["key"].upper(), viewer["key"] + "\U0010ffff"))


@pytest.mark.parametrize("viewer", VIEWERS.values(), ids=VIEWERS)
@pytest.mark.parametrize("own", [False, True])
def test_the_answer_is_the_same_byte_for_byte_with_and_without_somebody_elses_chats(chats, viewer, own):
    others = [dict(), dict(platform="desktop"), dict(key=DM_TWO, platform="telegram", sender=TWO), dict(key=DM_TWO, platform="telegram"),
              dict(key=GROUP + "8", platform="telegram", sender=TWO), dict(platform="api_server"), dict(platform=""), WINDOW, *_neighbours(viewer)]
    _begin(chats, viewer, "own")
    chats.start(**viewer)
    if own:
        chats.say("own", "ownword", at=NOON - timedelta(hours=2), **viewer)
    periods = ("yesterday", "7d", "month", f"date:{NOON.date()}", f"date:{(NOON - timedelta(days=3)).date()}")
    before = [chats.call(chats.agent(), period) for period in periods]
    for n, other in enumerate(others):
        _hermes(chats, f"other{n}", app=other.get("platform", "cli"))
        chats.engine._store.write_metadata_json([f"session_began:other{n}"], json.dumps(other.get("key", "")))
        for days in (0, 1, 3):
            chats.say(f"other{n}", "othersecret", "x" * 3000, at=NOON - timedelta(days=days), **other)
    after = [chats.call(chats.agent(), period) for period in periods]
    window = re.compile(r'"end": "[^"]*"')  # A running day ends now.
    assert [window.sub("", text) for text in after] == [window.sub("", text) for text in before]
    assert all("This covers this chat only" in json.loads(text)["other_chats_note"] for text in after)
    # Hermes calls no messenger's own agent "cli" (gateway/run_turn.py). Words that are stored so could be the terminal's.
    assert not own or ("ownword" in after[0]) is (viewer["platform"] != "cli")


def _strangers(chats, viewer, count=1600):
    first = viewer["key"].rsplit(":", 1)[0]
    with chats.engine._store.connection as conn:
        conn.executemany("INSERT INTO messages(session_id, source, conversation_id, role, content, timestamp, sender_id, sender_source) "
                         "VALUES (?, ?, ?, 'user', 'x', ?, ?, 'gateway_principal')",
                         ((f"other{n}", viewer["platform"] if n % 2 else "cli", f"{first}:a:1x{n}" if n % 2 else f"desk{n}", NOON.timestamp(),
                           viewer["sender"]) for n in range(count)))


@pytest.mark.parametrize("viewer", [DIRECT, HERE, _place("teams"), _place("api_server")])
def test_other_peoples_chats_cost_no_time_and_change_no_statement(tmp_path, monkeypatch, viewer):
    chats = Chats(tmp_path, temporal_rollups_enabled=False)  # A background build would change the statements.
    chats.engine._store._ensure_identity_anchor_schema()
    _begin(chats, viewer, "own")
    chats.start(**viewer)
    chats.say("own", "ownword", **viewer)
    monkeypatch.setattr(recent, "monotonic", lambda: 0.0)  # The time that is left stands in a statement.
    answer, statements = _statements(chats, "yesterday")
    _strangers(chats, viewer)
    after = _statements(chats, "yesterday")
    assert after == (answer, statements) and _sessions(answer) == ["own"]
    ticks = iter(range(10**9))
    monkeypatch.setattr(recent, "monotonic", lambda: next(ticks) / 1000)  # Half a second is over after 500 looks at the clock.
    assert chats.ask() == answer


@pytest.mark.parametrize("cut_text", [False, True])
def test_a_cut_read_gives_no_number(chats, monkeypatch, slow_clock, cut_text):
    if cut_text:
        def cut(*args):
            raise recent._RecentQueryDeadline
        monkeypatch.setattr(recent, "_read_chat_text", cut)
    _begin(chats, DIRECT, *(f"own{n}" for n in range(12)))
    for n in range(1 if cut_text else 12):
        chats.say(f"own{n}", f"heronword{n}", *["filler"] * (1 if cut_text else 90), at=NOON - timedelta(minutes=50 * n), **DIRECT)
    chats.start(**DIRECT)
    answer = chats.ask()
    note = answer["other_chats_note"]
    assert "Not everything was looked at" in note and not re.search(r"[0-9]", note) and answer["coverage"] == "incomplete"


# Where a chat began. LCM-X writes it down when Hermes makes the chat's first agent, before the first turn.

COMPUTER = dict(key="agent:main:local:dm:s1", platform="cli")
IGNORED = dict(temporal_rollups_enabled=False, ignore_session_patterns=["cli:*"])


def _user(text, ago):
    return {"role": "user", "content": text, "timestamp": datetime.now(timezone.utc).timestamp() - ago}


def _agent(text, ago):
    return {**_user(text, ago), "role": "assistant"}


def _after_new(chats, place, *words, shown=False, left_out=None, news=(1, 2)):
    """After one and after two /new: are the words there, and does the answer say that something is left out?"""
    for n in range(1, max(news) + 1):
        chats.engine.on_session_end(chats.engine.current_session_id, [])
        _begin(chats, place, f"new{n}")
        chats.engine.ingest([_user(f"what did we do? {n}", 0)])
        if n in news:
            answer = json.dumps(chats.ask("7d"))
            assert all((word in answer) is shown for word in words), (n, answer[:3000])
            assert (LEFT_OUT in answer) is (not shown if left_out is None else left_out), n


# What must never stand there: a session that brings words from elsewhere.

HISTORIES = {
    "days ago": lambda: [_user("PRIVATE one", 86400), _agent("PRIVATE answer", 86390), _user("PRIVATE two", 86000), _agent("PRIVATE more", 85990)],
    "just now": lambda: [_user("PRIVATE one", 60), _agent("PRIVATE answer", 50)],  # An import from Claude Code has the time of the import.
    "one question": lambda: [_user("PRIVATE one", 86400)],
    "one long answer": lambda: [_user("PRIVATE one", 86400), *(_agent(f"PRIVATE part {n}", 86390 - n) for n in range(40))],
    "only the agent": lambda: [_agent("PRIVATE report", 86400)],
    "no times": lambda: [{"role": "user", "content": "PRIVATE one"}, {"role": "assistant", "content": "PRIVATE answer"}],
    "times to come": lambda: [_user("PRIVATE one", -86400), _agent("PRIVATE answer", -86390)],
}


@pytest.mark.parametrize("viewer", [HERE, _place("api_server"), {**HERE, "key": GROUP + ":7"}])
@pytest.mark.parametrize("history", HISTORIES)
def test_a_history_that_lcm_x_first_sees_here_is_not_shown(tmp_path, viewer, history):
    """An old or an imported chat that is handed over, or a direct chat resumed in the group before LCM-X had it: the first turn
    here stores all of it as this conversation's. When it was said tells nothing."""
    chats = Chats(tmp_path, temporal_rollups_enabled=False)
    _hermes(chats, "moved", app=viewer["platform"], said=len(HISTORIES[history]()))
    _bind(chats, "moved", **viewer)
    chats.engine.ingest([*HISTORIES[history](), _user("now in here", 1), _agent("good", 0)])
    _after_new(chats, viewer, "PRIVATE", "now in here", "\"moved\"")
    assert _began(chats) == {"moved": "", "new1": viewer["key"], "new2": viewer["key"]}


@pytest.mark.parametrize("seen", [True, False])
def test_a_direct_chat_whose_only_question_failed_is_not_shown_in_the_group(tmp_path, seen):
    chats = Chats(tmp_path, temporal_rollups_enabled=False)
    (_begin if seen else lambda chats, _, session: _hermes(chats, session))(chats, DIRECT, "dm")  # LCM-X may have been off then.
    _bind(chats, "dm", **HERE)
    chats.engine.ingest([_user("PRIVATE one", 86400), _agent("Your request was not processed.", 86390), _user("now in here", 1), _agent("good", 0)])
    _after_new(chats, HERE, "PRIVATE", "now in here")


@pytest.mark.parametrize("back", ["itself", "as a branch"])
def test_words_said_where_lcm_x_looks_away_are_not_shown(tmp_path, back):
    """The group's chat goes on at the computer, where LCM-X ignores it, and comes back. LCM-X stores those words only now."""
    chats = Chats(tmp_path, **IGNORED)
    _begin(chats, HERE, "own")
    begun = [_user("begun in here", 9000), _agent("good", 8990)]
    chats.engine.ingest(begun)
    _bind(chats, "own", key="agent:main:detached:own", platform="cli")
    between = [_user("PRIVATE one", 3600), _agent("PRIVATE answer", 3590)]
    chats.engine.ingest([*begun, *between])
    assert "PRIVATE" not in "".join(row[0] for row in chats.engine._store.connection.execute("SELECT content FROM messages"))
    if back == "as a branch":
        _hermes(chats, "branch", parent="own")
    _bind(chats, "own" if back == "itself" else "branch", **HERE)
    chats.engine.ingest([*begun, *between, _user("back in here", 1), _agent("good", 0)])
    _after_new(chats, HERE, "PRIVATE", "back in here")


def test_a_handover_with_command_line_chats_ignored_is_not_shown(tmp_path):
    chats = Chats(tmp_path, **IGNORED)
    history = [_user("PRIVATE words at the computer", 900), _agent("PRIVATE answer", 890)]
    _begin(chats, COMPUTER, "moved")
    chats.engine.ingest(history)
    assert chats.engine._store.connection.execute("SELECT count(*) FROM messages").fetchone() == (0,)
    _bind(chats, "moved", **HERE)
    chats.engine.ingest([*history, _user("now in the group", 1)])
    _after_new(chats, HERE, "PRIVATE", "now in the group")


@pytest.mark.parametrize("storage", ["ignored", "stateless", "stored"])
@pytest.mark.parametrize("when", ["the running session", "the last one", "an older one"])
@pytest.mark.parametrize("app", ["desktop", "tui", "acp"])
def test_words_said_in_a_local_agent_without_a_conversation_id_are_left_out(tmp_path, app, when, storage):
    """`hermes serve` and the dashboard can go on with a messenger's session in their own process (tui_gateway/agent_factory.py)."""
    config = dict(temporal_rollups_enabled=False, ignore_session_patterns=[f"{app}:*"] if storage == "ignored" else [],
                  stateless_session_patterns=[f"{app}:*"] if storage == "stateless" else [])
    chats = Chats(tmp_path, **config)
    _begin(chats, HERE, "own")
    begun, private = [_user("begun in here", 9000), _agent("good", 8990)], [_user("PRIVATE one", 3600), _agent("PRIVATE answer", 3590)]
    chats.engine.ingest(begun)
    for n in range(["the running session", "the last one", "an older one"].index(when)):
        chats.engine.on_session_end(chats.engine.current_session_id, [])
        _begin(chats, HERE, f"between{n}")
        chats.engine.ingest([_user("something else", 8000 - n)])
    other = Chats(tmp_path, **config)
    _bind(other, "own", platform=app)
    other.engine.ingest([*begun, *private])
    assert bool(other.engine._store.connection.execute(
        "SELECT 1 FROM messages WHERE session_id = 'own' AND source = ? LIMIT 1", (app,)).fetchone()) is (storage == "stored")
    chats = Chats(tmp_path, **config)
    _bind(chats, "own", **HERE)
    chats.engine.ingest([*begun, *private, _user("back in here", 1), _agent("good", 0)])
    _after_new(chats, HERE, "PRIVATE", "back in here")


def test_a_session_from_before_the_notes_that_goes_on_in_the_dashboard_is_not_shown(tmp_path):
    """It has rows in here and no note, and without one the last finished session is shown."""
    chats = Chats(tmp_path, temporal_rollups_enabled=False)
    _begin(chats, HERE, "own")
    begun, private = [_user("begun in here", 9000), _agent("good", 8990)], [_user("PRIVATE one", 3600), _agent("PRIVATE answer", 3590)]
    chats.engine.ingest(begun)
    chats.engine._store.connection.execute("DELETE FROM metadata WHERE key LIKE 'session_began%'")
    chats.engine._store.connection.commit()
    other = Chats(tmp_path, temporal_rollups_enabled=False)
    _bind(other, "own", platform="desktop")
    other.engine.ingest([*begun, *private])
    chats = Chats(tmp_path, temporal_rollups_enabled=False)
    _bind(chats, "own", **HERE)
    chats.engine.ingest([*begun, *private, _user("back in here", 1), _agent("good", 0)])
    _after_new(chats, HERE, "PRIVATE", "back in here")


@pytest.mark.parametrize("platform", ["desktop", "telegram", "cli", "gateway_hygiene"], ids=["open-only", "review", "compact", "cleanup"])
@pytest.mark.parametrize("noted", [True, False], ids=["noted", "before-notes"])
def test_a_read_only_dashboard_open_excludes_just_its_session_but_helpers_alone_do_not(tmp_path, platform, noted):
    chats = Chats(tmp_path, temporal_rollups_enabled=False)
    _begin(chats, HERE, "before")
    chats.say("before", "an earlier session", **HERE)
    chats.engine.on_session_end("before", [])
    if noted:
        _begin(chats, HERE, "own")
    else:
        _hermes(chats, "own")
    chats.say("own", "messenger yesterday", **HERE)
    _bind(chats, "own", **HERE)
    worker, tail = Chats(tmp_path, temporal_rollups_enabled=False), _user("messenger stop tail", (datetime.now(timezone.utc) - NOON).total_seconds())
    # Review inherits the messenger platform. The compactor and cleanup can ingest the stop tail.
    if platform == "cli":
        _Helper(worker, "own").store(worker.engine, tail)
    else:
        _bind(worker, "own", platform=platform)
    if platform == "gateway_hygiene":
        worker.engine.ingest([tail])
    if platform in ("cli", "gateway_hygiene"):
        assert worker.engine._store.connection.execute("SELECT source FROM messages WHERE content = 'messenger stop tail'").fetchone() == (
            "telegram" if platform == "cli" else platform,)
    opened = platform == "desktop"
    assert _began(chats).get("own") == ("" if opened else GROUP if noted else None)
    chats.engine.on_session_end("own", [])
    _begin(chats, HERE, "after", parent="own", model_config=json.dumps({"_reset_from": "own"}))
    chats.say("after", "a later session", at=NOON + timedelta(hours=1), **HERE)
    first = json.dumps(chats.ask())
    assert "an earlier session" in first
    assert ("messenger yesterday" in first) is (not opened and noted)
    chats.engine.on_session_end("after", [])
    _begin(chats, HERE, "new", parent="after", model_config=json.dumps({"_reset_from": "after"}))
    second = json.dumps(chats.ask())
    assert "an earlier session" in second and "a later session" in second
    assert ("messenger yesterday" in second) is (not opened and noted)


@pytest.mark.parametrize("platform", ["desktop", "tui", "acp", "local", "gui", "api_server", "future_transport", ""])
@pytest.mark.parametrize("noted", [True, False], ids=["noted", "before-notes"])
def test_opening_in_another_platform_excludes_the_whole_session_after_each_reset(tmp_path, platform, noted):
    chats = Chats(tmp_path, temporal_rollups_enabled=False)
    if noted:
        _begin(chats, HERE, "own")
    else:
        _hermes(chats, "own")
    chats.say("own", "messenger yesterday", **HERE)
    if not noted:
        _begin(chats, HERE, "first-note")
    _bind(chats, "own", **HERE)
    other = Chats(tmp_path, temporal_rollups_enabled=False)
    _bind(other, "own", platform=platform)
    other.engine.ingest([_user("another turn", (datetime.now(timezone.utc) - NOON).total_seconds() - 60)])
    assert chats.engine._store.connection.execute(
        "SELECT source, conversation_id FROM messages WHERE content = 'another turn'").fetchone() == (platform or "unknown", GROUP)
    if not platform:  # Older rows can have an empty source; the current writer calls it "unknown".
        with chats.engine._store.connection as conn:
            conn.execute("UPDATE messages SET source = '' WHERE content = 'another turn'")
    chats.engine.on_session_end("own", [])
    for parent, session in (("own", "new1"), ("new1", "new2")):
        _begin(chats, HERE, session, parent=parent, model_config=json.dumps({"_reset_from": parent}))
        answer = json.dumps(chats.ask())
        assert "another turn" not in answer and "messenger yesterday" not in answer
        assert _began(chats)["own"] == "" and _began(chats)[session] == GROUP
        chats.engine.on_session_end(session, [])


@pytest.mark.parametrize("parallel", [False, True], ids=["failed-writes", "two-agents"])
def test_dashboard_rows_stay_out_while_every_note_write_fails(tmp_path, busy_store, parallel):
    chats = Chats(tmp_path, temporal_rollups_enabled=False)
    _begin(chats, HERE, "own")
    chats.say("own", "messenger yesterday", **HERE)
    busy_store.append(True)
    ready = Barrier(2)

    def store_turn(platform):
        other = Chats(tmp_path, temporal_rollups_enabled=False)
        _bind(other, "own", platform=platform)
        if parallel:
            ready.wait(timeout=10)
        other.engine.ingest([_user(f"turn from {platform}", (datetime.now(timezone.utc) - NOON).total_seconds() - 60)])

    if parallel:
        with ThreadPoolExecutor(max_workers=2) as pool:
            desktop = pool.submit(store_turn, "desktop")
            tui = pool.submit(store_turn, "tui")
            desktop.result(timeout=15)
            tui.result(timeout=15)
    else:
        store_turn("desktop")
    assert _began(chats) == {"own": GROUP}
    sources = chats.engine._store.connection.execute(
        "SELECT source, conversation_id FROM messages WHERE content LIKE 'turn from %'").fetchall()
    assert set(sources) == ({("desktop", GROUP), ("tui", GROUP)} if parallel else {("desktop", GROUP)})
    _after_new(chats, HERE, "messenger yesterday", "turn from desktop", "turn from tui")


def test_dashboard_without_lcm_is_first_ingested_as_messenger_history(tmp_path):
    chats = Chats(tmp_path, temporal_rollups_enabled=False)
    _begin(chats, HERE, "own")
    history = [_user("messenger yesterday", (datetime.now(timezone.utc) - NOON).total_seconds())]
    chats.engine.ingest(history)
    dashboard = _user("turn without the plugin", (datetime.now(timezone.utc) - NOON).total_seconds() - 60)
    with sqlite3.connect(chats.path / "state.db") as host:
        host.execute("INSERT INTO messages (session_id, role) VALUES ('own', 'user')")
    assert chats.engine._store.get_session_count("own") == 1
    _bind(chats, "own", **HERE)
    chats.engine.ingest([*history, dashboard])
    assert chats.engine._store.connection.execute(
        "SELECT source FROM messages WHERE content = 'turn without the plugin'").fetchone() == ("telegram",)
    _after_new(chats, HERE, "turn without the plugin", shown=True)


def test_a_dashboard_turn_committed_only_in_hermes_stays_out_after_messenger_reload(tmp_path):
    chats = Chats(tmp_path, temporal_rollups_enabled=False)
    _begin(chats, HERE, "own")
    begun = [_user("messenger history", 1800), _agent("messenger answer", 1790)]
    chats.engine.ingest(begun)
    desktop = Chats(tmp_path, temporal_rollups_enabled=False)
    _bind(desktop, "own", platform="desktop")
    # Hermes commits the turn, then the desktop process dies before LCM-X ingests it.
    tail = [_user("dashboard question before the crash", 600), _agent("dashboard answer before the crash", 590)]
    with sqlite3.connect(chats.path / "state.db") as host:
        host.execute("ALTER TABLE messages ADD COLUMN content TEXT")
        host.execute("ALTER TABLE messages ADD COLUMN timestamp REAL")
        host.executemany("INSERT INTO messages (session_id, role, content, timestamp) VALUES ('own', ?, ?, ?)",
                         [(turn["role"], turn["content"], turn["timestamp"]) for turn in tail])
    assert chats.engine._store.get_session_count("own") == len(begun)

    messenger = Chats(tmp_path, temporal_rollups_enabled=False)
    _bind(messenger, "own", **HERE)
    with sqlite3.connect(chats.path / "state.db") as host:
        restored = [dict(role=role, content=content, timestamp=timestamp) for role, content, timestamp in host.execute(
            "SELECT role, content, timestamp FROM messages WHERE session_id = 'own' AND content IS NOT NULL ORDER BY id")]
    messenger.engine.ingest([*begun, *restored])
    assert messenger.engine._store.connection.execute(
        "SELECT content, source, conversation_id FROM messages WHERE content LIKE 'dashboard % before the crash' ORDER BY store_id"
    ).fetchall() == [(turn["content"], "telegram", GROUP) for turn in tail]
    _after_new(messenger, HERE, *(turn["content"] for turn in tail), news=(2,))


@pytest.mark.parametrize("way", ["compacted there", "branched there"])
def test_a_child_of_an_agent_without_a_conversation_id_is_not_shown(tmp_path, way):
    chats = Chats(tmp_path, temporal_rollups_enabled=False, ignore_session_patterns=["desktop:*"] if "branched" in way else [])
    _begin(chats, HERE, "own")
    begun, private = [_user("begun in here", 9000), _agent("good", 8990)], [_user("PRIVATE one", 3600), _agent("PRIVATE answer", 3590)]
    chats.engine.ingest(begun)
    _hermes(chats, "child", parent="own", model_config=None if "compacted" in way else json.dumps({"_branched_from": "own"}), said=4)
    if "compacted" in way:
        _bind(chats, "own", platform="desktop")
        chats.engine.ingest([*begun, *private])
        _bind(chats, "child", platform="desktop", boundary_reason="compression", old_session_id="own")
    else:
        _bind(chats, "child", platform="desktop")
    chats.engine.ingest([*begun, *private])
    _bind(chats, "child", **HERE)
    chats.engine.ingest([*begun, *private, _user("back in here", 1), _agent("good", 0)])
    _after_new(chats, HERE, "PRIVATE", "back in here")


def test_a_compaction_inherits_its_predecessors_dashboard_note(tmp_path):
    chats = Chats(tmp_path, temporal_rollups_enabled=False)
    _begin(chats, HERE, "own")
    chats.say("own", "messenger yesterday", **HERE)
    desktop = Chats(tmp_path, temporal_rollups_enabled=False)
    _bind(desktop, "own", platform="desktop")
    desktop.engine.ingest([_user("turn from desktop", 60)])
    _hermes(chats, "child", parent="own", model_config=None)
    _bind(chats, "child", **HERE, boundary_reason="compression", old_session_id="own")
    chats.say("child", "compacted account of the desktop turn", **HERE)
    _after_new(chats, HERE, "compacted account", "turn from desktop")
    assert _began(chats)["child"] == ""


@pytest.mark.parametrize("first", ["seen in another chat", "seen at the computer", "never seen", "seen, and moved here since", "stored there before the notes"])
@pytest.mark.parametrize("way", ["compacted", "compacted, with LCM-X's record", "branched", "branched and then compacted"])
def test_a_session_that_goes_on_from_one_elsewhere_is_not_shown(tmp_path, first, way):
    """Hermes copies what the older one kept. LCM-X's record of the compaction may be missing: it failed, the gateway ended
    before it, or LCM-X came later."""
    chats = Chats(tmp_path, temporal_rollups_enabled=False)
    place = COMPUTER if "computer" in first else DIRECT
    if first in ("never seen", "stored there before the notes"):
        _hermes(chats, "first")
        if first != "never seen":
            chats.say("first", "PRIVATE one", "PRIVATE answer", **DIRECT)
    else:
        _begin(chats, place, "first")
        chats.engine.ingest([_user("PRIVATE one", 9000), _agent("PRIVATE answer", 8990)])
    if "moved" in first:
        _bind(chats, "first", **HERE)
    older = "first"
    if way.startswith("branched and"):
        _hermes(chats, "between", parent=older)
        older = "between"
    _hermes(chats, "part", parent=older, model_config="{}" if "compacted" in way else json.dumps({"_branched_from": older}))
    _bind(chats, "part", **HERE)
    if "record" in way:
        chats.engine._record_rotation_predecessor("part", "first")
    chats.engine.ingest([_user("PRIVATE summary of before", 1), _agent("good", 0)])
    _after_new(chats, HERE, "PRIVATE")


# What an ordinary person must not lose.

LATER = {
    "said and answered": lambda: [_user("ownword", 600), _agent("good", 590)],
    "stopped, and on after a quarter of an hour": lambda: [
        _user("ownword look for flights", 900), {**_agent("I am looking", 870), "finish_reason": "interrupted"}, _user("no, trains", 8), _agent("Here", 0)],
    "a first turn of a quarter of an hour, the next message waits": lambda: [
        _user("ownword build it", 900), _agent("Built", 1), _user("and send it", 300), _agent("Sent", 0)],
    "two quick messages and a long turn": lambda: [_user("ownword build it", 1500), _user("wait, one more thing", 1490), _agent("Built", 0)],
    "the gateway ended in the first turn": lambda: [_user("ownword look for flights", 1200), _user("are you there?", 8), _agent("Yes", 0)],
    "the first turn failed": lambda: [_user("ownword", 7200), _agent("Your request was not processed.", 7190), _user("again", 8), _agent("good", 0)],
    "it waited while the computer slept": lambda: [_user("ownword", 25200), _user("good morning", 8), _agent("good", 0)],
}


@pytest.mark.parametrize("again", [False, True])
@pytest.mark.parametrize("case", LATER)
def test_what_was_said_here_stays_whenever_it_was_stored(tmp_path, case, again):
    """`again`: a new agent for the same chat, after a restart, an hour of silence, /stop or /resume in here."""
    chats = Chats(tmp_path, temporal_rollups_enabled=False)
    _begin(chats, DIRECT, "own")
    if again:
        _bind(chats, "own", **DIRECT)
    chats.engine.ingest(LATER[case]())
    _after_new(chats, DIRECT, "ownword", shown=True)
    assert _began(chats)["own"] == DM


@pytest.mark.parametrize("record", ["written", "failed", "the gateway ended before it"])
@pytest.mark.parametrize("last", ["its row", "its message"])
def test_a_session_that_goes_on_from_one_of_this_chat_is_shown(tmp_path, monkeypatch, record, last):
    chats = Chats(tmp_path, temporal_rollups_enabled=False)
    _begin(chats, DIRECT, "own")
    said = [_user("ownword", 9000), _agent("good", 8990)]
    chats.engine.ingest(said)
    _hermes(chats, "next", parent="own", model_config=None, said=0 if last == "its row" else 2)
    if record == "failed":
        monkeypatch.setattr(chats.engine, "_record_rotation_predecessor", lambda *args: None)
    _bind(chats, "next", **DIRECT, **({} if record.startswith("the gateway") else dict(boundary_reason="compression", old_session_id="own")))
    chats.engine.ingest([*said, _user("latterword", 60), _agent("yes", 50)])
    _after_new(chats, DIRECT, "ownword", "latterword", shown=True)
    assert _began(chats)["next"] == DM


def test_a_session_that_the_clean_up_compacted_is_shown(tmp_path):
    chats = Chats(tmp_path, temporal_rollups_enabled=False)
    _begin(chats, HERE, "own")
    chats.engine.ingest([_user("ownword", 9000), _agent("good", 8990)])
    _Helper(chats, "own")
    _hermes(chats, "next", parent="own", model_config=None, said=2)
    _bind(chats, "next", platform="gateway_hygiene", boundary_reason="compression", old_session_id="own")
    _bind(chats, "next", **HERE)
    chats.engine.ingest([_user("latterword", 60), _agent("yes", 50)])
    _after_new(chats, HERE, "ownword", "latterword", shown=True)


def test_a_branch_in_the_same_chat_is_shown_without_its_copies(tmp_path):
    chats = Chats(tmp_path, temporal_rollups_enabled=False)
    _begin(chats, HERE, "own")
    said = [_user("ownword", 9000), _agent("good", 8990)]
    chats.engine.ingest(said)
    _hermes(chats, "branch", parent="own")
    _bind(chats, "branch", **HERE)
    chats.engine.ingest([*said, _user("branchword", 60), _agent("yes", 50)])
    _after_new(chats, HERE, "ownword", "branchword", shown=True)
    assert json.dumps(chats.ask("7d")).count("ownword") == 1


@pytest.mark.parametrize("compaction", ["none", "recorded", "host only"])
def test_a_branch_here_leaves_out_a_summary_of_dashboard_copies(tmp_path, compaction):
    chats = Chats(tmp_path, temporal_rollups_enabled=False)
    _begin(chats, HERE, "own")
    begun = [_user("begun in the group", 9000), _agent("good", 8990)]
    history = [*begun, _user("dashboard words", 3600), _agent("dashboard answer", 3590)]
    chats.engine.ingest(begun)
    desktop = Chats(tmp_path, temporal_rollups_enabled=False)
    _bind(desktop, "own", platform="desktop")
    desktop.engine.ingest(history)
    parent = "own"
    if compaction != "none":
        parent = "compacted"
        _hermes(chats, parent, parent="own", model_config=None)
        with sqlite3.connect(chats.path / "state.db") as host:
            host.execute("ALTER TABLE sessions ADD COLUMN end_reason TEXT")
            host.execute("UPDATE sessions SET end_reason = 'compression' WHERE id = 'own'")
        _bind(chats, parent, **HERE, **(dict(boundary_reason="compression", old_session_id="own") if compaction == "recorded" else {}))
    _hermes(chats, "branch", parent=parent, said=len(history))
    _bind(chats, "branch", **HERE)
    chats.engine.ingest([*history, _user("continue here", 3550), _agent("continuing", 3540)])
    copies = chats.engine._store.connection.execute(
        "SELECT store_id, source, conversation_id FROM messages WHERE session_id = 'branch' AND content LIKE 'dashboard%'"
    ).fetchall()
    assert len(copies) == 2 and all((source, key) == ("telegram", GROUP) for _, source, key in copies)
    _node(chats, "branch", "summary of dashboard copies", [store_id for store_id, _, _ in copies],
          at=datetime.fromtimestamp(history[2]["timestamp"], timezone.utc))
    _after_new(chats, HERE, "summary of dashboard copies", "dashboard words", "dashboard answer", news=(2,))


def test_resuming_and_branching_an_older_group_session_keeps_dashboard_copies_out(tmp_path):
    chats = Chats(tmp_path, temporal_rollups_enabled=False)
    _begin(chats, HERE, "own")
    begun = [_user("earlier group question", 9000), _agent("earlier group answer", 8990)]
    chats.engine.ingest(begun)
    for parent, session in (("own", "later"), ("later", "latest")):
        chats.engine.on_session_end(parent, [])
        _begin(chats, HERE, session, parent=parent, model_config=json.dumps({"_reset_from": parent}))
        chats.engine.ingest([_user(f"group turn in {session}", 8000)])

    desktop = Chats(tmp_path, temporal_rollups_enabled=False)
    _bind(desktop, "own", platform="desktop")
    tail = [_user("words spoken in the dashboard", 3600), _agent("answer spoken in the dashboard", 3590)]
    history = [*begun, *tail]
    desktop.engine.ingest(history)
    assert desktop.engine._store.connection.execute(
        "SELECT DISTINCT source, conversation_id FROM messages WHERE content LIKE '% spoken in the dashboard'"
    ).fetchall() == [("desktop", "own")]

    _bind(chats, "own", **HERE)  # /resume in the group.
    _hermes(chats, "branch", parent="own", said=len(history))  # /branch --here copies the host transcript.
    _bind(chats, "branch", **HERE)
    chats.engine.ingest([*history, _user("continue the branch in the group", 3550)])
    copies = chats.engine._store.connection.execute(
        "SELECT store_id, source, conversation_id FROM messages WHERE session_id = 'branch' AND content LIKE '% spoken in the dashboard'"
    ).fetchall()
    assert len(copies) == len(tail) and all((source, key) == ("telegram", GROUP) for _, source, key in copies)
    summary = "a summary of what the dashboard said"
    _node(chats, "branch", summary, [store_id for store_id, _, _ in copies],
          at=datetime.fromtimestamp(tail[0]["timestamp"], timezone.utc))
    _after_new(chats, HERE, summary, *(turn["content"] for turn in tail), news=(2,))


def test_a_chat_with_very_many_compactions_is_shown(chats, monkeypatch):
    names = [f"part{n}" for n in range(300)]
    _begin(chats, DIRECT, names[0])
    for name in names:
        if name != names[0]:
            _hermes(chats, name, parent=before, model_config="{}")  # noqa: F821
            _bind(chats, name, **DIRECT, boundary_reason="compression", old_session_id=before)  # noqa: F821
        before = name  # noqa: F841
        chats.say(name, "ownword", **DIRECT)
    chats.start(**DIRECT)
    asked, execute = [], recent._RecentDayQueries.execute
    monkeypatch.setattr(recent._RecentDayQueries, "execute", lambda self, sql, values=(): (
        asked.extend(value for value in values if str(value).startswith("rotation_predecessor_session:")), execute(self, sql, values))[1])
    answer = chats.ask()
    assert "ownword" in json.dumps(answer["other_chats"]) and LEFT_OUT not in answer["other_chats_note"]
    assert 0 < len(asked) <= 5 * len(names), len(asked)  # Each part is looked at once, not once for each part after it.


def test_a_chat_begun_after_a_handover_is_shown(tmp_path):
    """Hermes names the moved chat as its parent, and nothing is taken over."""
    chats = Chats(tmp_path, temporal_rollups_enabled=False)
    steps = _handover(chats)
    assert "third" in (step for step in steps if step == "third") and _began(chats)["third"] == GROUP
    chats.engine.ingest([_user("groupword", 60), _agent("yes", 50)])
    _after_new(chats, HERE, "groupword", shown=True, left_out=True)
    assert "PRIVATE" not in json.dumps(chats.ask("7d"))


# What is known to be missing. The answer says so.

@pytest.mark.parametrize("way", ["it goes on in the Desktop after /new", "it goes on with hermes --resume", "it was opened with /branch from the channel"])
def test_a_session_of_two_conversations_is_shown_in_neither(tmp_path, way):
    chats, thread = Chats(tmp_path, temporal_rollups_enabled=False), {**HERE, "key": GROUP + ":7"}
    _begin(chats, HERE, "own")
    chats.engine.ingest([_user("groupword", 900), _agent("yes", 890)])
    if "goes on" in way:  # Hermes gives both this key (gateway/session_detached.py) and the platform of the messenger.
        _bind(chats, "own", key="agent:main:detached:own", platform="telegram")
        _after_new(chats, HERE, "groupword")
    else:
        _hermes(chats, "thread", parent="own")
        _bind(chats, "thread", **thread)
        chats.engine.ingest([_user("groupword", 900), _agent("yes", 890), _user("threadword", 1), _agent("yes", 0)])
        _after_new(chats, thread, "groupword", "threadword")


@pytest.mark.parametrize("event_time_dates", [True, False])
@pytest.mark.parametrize("place", [DIRECT, HERE, *(_place(app, kind) for app, kind in (
    ("discord", "channel"), ("discord", "thread"), ("slack", "group"), ("matrix", "group"))),
    _place("mattermost"), _place("slack"), _place("matrix"), _place("future_transport"), dict(key="agent:main:local:dm:room", platform="bot_room")], ids=lambda place: ":".join(place["key"].split(":")[2:4]))
def test_sessions_from_before_the_notes_are_left_out_except_the_last_one_of_a_direct_chat(tmp_path, place, event_time_dates):
    """Where others can read along, only a note says that all of a session was said there. In Slack and Matrix "dm" can be a group."""
    direct = place in (DIRECT, _place("mattermost"))
    chats = Chats(tmp_path, temporal_rollups_enabled=False, event_time_dates=event_time_dates)
    for session in ("older", "old"):
        _hermes(chats, session, app=place["platform"])
        ids = chats.say(session, f"{session}word", "good", "a third word", **place)
        chats.summary(session, f"{session} summary", ids[:2])
        _bind(chats, session, **place)  # The update came in the middle of it: LCM-X has it from before.
        chats.engine.on_session_end(session, [])
    assert _began(chats) == {}
    _begin(chats, place, "new")
    chats.say("new", "what did we do?", at=datetime.now(timezone.utc), **place)
    answer = chats.ask()
    assert ("old summary" in json.dumps(answer["sections"])) is direct and ("oldword" in json.dumps(answer) or "old summary" in json.dumps(answer)) is direct
    assert "olderword" not in json.dumps(answer) and "older summary" not in json.dumps(answer)
    assert LEFT_OUT in answer["other_chats_note"]
    chats.engine.on_session_end("new", [])
    _begin(chats, place, "newer")
    _never(chats, "old summary", "oldword")


def test_a_session_from_before_the_notes_that_was_moved_since_is_not_shown(tmp_path):
    chats = Chats(tmp_path, **IGNORED)
    _hermes(chats, "old")
    chats.say("old", "oldword", "good", **HERE)
    _begin(chats, HERE, "another")
    _bind(chats, "old", **COMPUTER)
    _bind(chats, "old", **HERE)
    chats.engine.ingest([_user("oldword", 86400), _agent("good", 86390), _user("PRIVATE one", 60), _agent("PRIVATE answer", 50)])
    _after_new(chats, HERE, "oldword", "PRIVATE")


@pytest.mark.parametrize("event_time_dates", [True, False])
@pytest.mark.parametrize("copy", [False, True], ids=["words alone", "and a copy of their summary"])
@pytest.mark.parametrize("period", [f"date:{(NOON - timedelta(days=3)).date()}", f"date:{(NOON - timedelta(days=2)).date()}", "7d"])
def test_a_session_is_shown_only_if_every_part_of_it_was_said_here(tmp_path, period, copy, event_time_dates):
    chats = Chats(tmp_path, temporal_rollups_enabled=False, event_time_dates=event_time_dates)
    chats.engine._store._ensure_identity_anchor_schema()
    computer, day = dict(key="agent:main:local:dm:moved", platform="cli"), NOON - timedelta(days=20)
    _begin(chats, computer, "moved")
    chats.summary("moved", "PRIVATE summary", chats.say("moved", "PRIVATE words", "PRIVATE answer", at=day, **computer), at=day)
    node, = chats.engine._dag.get_session_nodes("moved")
    chats.say("moved", "PRIVATE draft", "PRIVATE reply", at=NOON - timedelta(days=3), **computer)
    _bind(chats, "moved", **HERE)
    if copy:
        row, = chats.say("moved", list(summary_part_renderings(node))[0] + "\n\nplease go on", at=NOON - timedelta(days=2), **HERE)
        with chats.engine._store.connection as conn:
            conn.execute("INSERT INTO message_relations(store_id, kind) VALUES (?, 'generated_unproven')", (row,))
    _hermes(chats, "moved2", parent="moved", model_config=None)
    _bind(chats, "moved2", **HERE, boundary_reason="compression", old_session_id="moved")
    chats.say("moved2", "now in the group", at=NOON, **HERE)
    chats.engine.on_session_end("moved2", [])
    _begin(chats, HERE, "current", parent="moved2", model_config='{"_reset_from":"moved2"}')
    with chats.engine._store.connection as conn:
        conn.execute("DELETE FROM metadata WHERE key IN ('session_began:moved', 'session_began:moved2')")
        conn.execute("UPDATE metadata SET value = ? WHERE key = 'session_began_since'", (str(NOON.timestamp() + 3600),))

    answer = chats.ask(period)
    assert "PRIVATE" not in json.dumps(answer)
    if period == "7d":
        assert LEFT_OUT in answer["other_chats_note"]


@pytest.mark.parametrize("place", [DIRECT, HERE], ids=["direct chat", "group"])
def test_a_compaction_of_a_session_from_before_the_notes_keeps_the_last_one_of_a_direct_chat(tmp_path, place):
    chats = Chats(tmp_path, temporal_rollups_enabled=False)
    _hermes(chats, "old", app=place["platform"])
    ids = chats.say("old", "oldword", "good", **place)
    _bind(chats, "old", **place)
    chats.summary("old", "old summary", ids)
    _hermes(chats, "next", app=place["platform"], parent="old", model_config=None)
    _bind(chats, "next", **place, boundary_reason="compression", old_session_id="old")
    chats.say("next", "nextword", at=NOON + timedelta(hours=1), stored=datetime.now(timezone.utc), **place)
    chats.engine.on_session_end("next", [])
    _begin(chats, place, "new")
    chats.say("new", "what did we do?", at=datetime.now(timezone.utc), **place)
    assert _began(chats) == {"new": place["key"]} and ("old summary" in json.dumps(chats.ask())) is (place is DIRECT)


# The note itself.

def test_one_note_per_session_and_none_on_a_turn(chats, monkeypatch):
    writes, connect = [], engine.writer_connection
    monkeypatch.setattr(engine, "writer_connection", lambda *args, **more: (writes.append(args), connect(*args, **more))[1])
    _begin(chats, HERE, "own")
    chats.engine.ingest([_user("one", 9), _agent("two", 8)])
    (chats.path / "state.db").unlink()  # Nothing is looked up a second time either.
    for _ in range(3):
        _bind(chats, "own", **HERE)
        chats.engine.ingest([_user("one", 9), _agent("two", 8), _user("three", 7)])
    assert len(writes) == 1 and _began(chats) == {"own": GROUP}


def test_a_session_opened_in_the_dashboard_is_marked_once_without_a_turn(chats, monkeypatch):
    _hermes(chats, "own")  # The session was already stored before there were notes.
    chats.say("own", "one", "two", **HERE)
    _bind(chats, "own", **HERE)
    writes, connect = [], engine.writer_connection
    monkeypatch.setattr(engine, "writer_connection", lambda *args, **more: (writes.append(args), connect(*args, **more))[1])
    for _ in range(3):
        _bind(chats, "own", platform="desktop")
    assert len(writes) == 1 and _began(chats) == {"own": ""}


def test_only_a_note_of_this_very_conversation_counts(chats):
    _begin(chats, dict(platform="cli"), "no key")
    _begin(chats, HERE, "own")
    assert _began(chats) == {"own": GROUP}
    chats.say("own", "PRIVATE words", **HERE)
    chats.engine._store.write_metadata_json(["session_began:own"], json.dumps(DM))
    chats.start(**HERE)
    _never(chats, "PRIVATE")


@pytest.mark.parametrize("lock", ["both", "the note alone", "the rows alone", "before the notes"])
@pytest.mark.parametrize("over", [True, False], ids=["after /new", "still running"])
@pytest.mark.parametrize("platform", ["cli", "tui", "desktop"])
@pytest.mark.parametrize("place", [HERE, DIRECT], ids=["group", "direct"])
def test_what_another_program_adds_to_the_session_stays_out_of_the_messenger(tmp_path, place, platform, over, lock):
    """An agent that a program makes for a messenger's session comes without its conversation id, as the compactor does, but it names its
    platform. (Hermes' own terminal makes none: its turns run in the gateway, hermes_cli/gateway_agent.py.)"""
    chats, terminal = (Chats(tmp_path, temporal_rollups_enabled=False) for _ in range(2))
    _begin(chats, place, "own")
    said = [_user("groupword", 9000), _agent("good", 8990)]
    chats.engine.ingest(said)
    if over:
        chats.engine.on_session_end("own", said)
        _begin(chats, place, "second", parent="own", model_config=json.dumps({"_reset_from": "own"}))
        chats.engine.ingest([_user("secondword", 8000)])
    agent = _Helper(terminal, "own", platform) if platform == "cli" else None
    if not agent:
        _bind(terminal, "own", platform=platform)
    assert _began(chats)["own"] == ""
    if lock != "the note alone":
        private = [*said, _user("PRIVATE typed at home", 60), _agent("PRIVATE answer", 50)]
        terminal.engine.ingest(private)
        terminal.engine.on_session_end("own", private)
        assert {source for source, in terminal.engine._store.connection.execute(
            "SELECT source FROM messages WHERE content LIKE 'PRIVATE%'")} == {platform}
    if lock == "the rows alone":
        chats.engine._store.write_metadata_json(["session_began:own"], json.dumps(place["key"]))
    elif lock == "before the notes":
        with chats.engine._store.connection as store:
            store.execute("DELETE FROM metadata WHERE key = 'session_began:own'")
    _after_new(chats, place, "PRIVATE", "groupword", left_out=True)


@pytest.mark.parametrize("platform", ["cli", "gateway_hygiene", "telegram"])
@pytest.mark.parametrize("known", [True, False])
def test_an_agent_that_only_compacts_changes_no_note(tmp_path, known, platform):
    """Hermes makes it without a conversation id, for the platform "cli", and names "gateway_hygiene" after the compaction
    (gateway/run_turn_hygiene.py). What /stop left behind is stored by it. LCM-X's own hook names only the messenger."""
    chats = Chats(tmp_path, temporal_rollups_enabled=False)
    _begin(chats, HERE, "own")
    if not known:
        chats.engine._lifecycle.connection.execute("DELETE FROM lcm_lifecycle_state")
    helper = _Helper(chats, "own") if platform == "cli" else _bind(chats, "own", platform=platform)
    if known:
        said = [_user("ownword", 60), _agent("good", 50)]
        helper.store(chats.engine, *said) if helper else chats.engine.ingest(said)
        assert chats.engine._store.connection.execute("SELECT DISTINCT source, conversation_id FROM messages").fetchall() == [
            ("telegram" if helper else platform, GROUP)]
        _bind(chats, "own", **HERE)
        _after_new(chats, HERE, "ownword", shown=True)
    assert _began(chats)["own"] == GROUP


def test_the_starts_of_a_real_gateway_give_these_notes(chats):
    """Hermes' own calls, in their order, with what stood in its database at each: first messages, /new, /stop, a refused turn, /branch,
    /resume here and from elsewhere, a compaction with a new id, two handovers, the Desktop, a restart, a gateway that was killed."""
    real = json.loads((Path(__file__).parent / "fixtures" / "hermes_session_starts_364f658202.json").read_text())
    for session, key, platform, old, said, parent, mark in real["calls"]:
        _hermes(chats, session, app=platform, parent=parent, model_config=json.dumps({mark: parent} if mark else {}), said=0)
        with sqlite3.connect(chats.path / "state.db") as host:
            host.execute("DELETE FROM messages WHERE session_id = ?", (session,))
            host.executemany("INSERT INTO messages (session_id, role) VALUES (?, 'user')", [(session,)] * (said or 0))
            host.execute("DELETE FROM sessions WHERE id = ? AND ?", (session, said is None))
        _bind(chats, session, key, platform, **({"boundary_reason": "compression", "old_session_id": old} if old else {}))
    assert _began(chats) == real["began"] and sorted(real["began"].values()).count("") == 5


@pytest.mark.parametrize("trouble", ["no database", "unreadable", "no messages table", "no row", "a broken row", "the store is locked"])
def test_a_beginning_that_cannot_be_noted_stops_no_chat(chats, monkeypatch, trouble):
    _hermes(chats, "own", said=0, **({"model_config": "not json", "parent_session_id": "x"} if trouble == "a broken row" else {}))
    if trouble in ("no database", "unreadable"):
        (chats.path / "state.db").unlink()
    if trouble == "unreadable":
        (chats.path / "state.db").write_bytes(b"not a database, " * 64)
    elif trouble in ("no messages table", "no row"):
        with sqlite3.connect(chats.path / "state.db") as host:
            host.execute("DROP TABLE messages" if trouble == "no messages table" else "DELETE FROM sessions")
    elif trouble == "the store is locked":
        def locked(*args, **more):
            raise sqlite3.OperationalError("database is locked")
        monkeypatch.setattr(engine, "writer_connection", locked)
    _bind(chats, "own", **HERE)
    assert chats.engine.current_session_id == "own" and _began(chats) == {}
    chats.engine.ingest([_user("ownword", 9), _agent("good", 8)])
    assert chats.engine._store.get_session_count("own") == 2


@pytest.fixture
def busy_store(monkeypatch):
    """The store can't be written while the returned list holds something."""
    busy, connect = [], engine.writer_connection

    def writer(*args, **more):
        if busy:
            raise sqlite3.OperationalError("database is locked")
        return connect(*args, **more)
    monkeypatch.setattr(engine, "writer_connection", writer)
    monkeypatch.setattr(engine, "_UNWRITTEN_BEGINNINGS", {})
    return busy


def test_a_compaction_after_a_failed_note_checks_the_part_before_it(tmp_path, busy_store):
    """The dashboard's words stand in the part before the compaction; the new part has only the messenger's rows."""
    chats = Chats(tmp_path, temporal_rollups_enabled=False)
    _begin(chats, HERE, "own")
    begun = [_user("begun in here", 9000), _agent("good", 8990)]
    chats.engine.ingest(begun)
    busy_store.append(True)
    desktop = Chats(tmp_path, temporal_rollups_enabled=False)
    _bind(desktop, "own", platform="desktop")
    desktop.engine.ingest([*begun, _user("PRIVATE one", 3600), _agent("PRIVATE answer", 3590)])
    busy_store.clear()
    engine._UNWRITTEN_BEGINNINGS.clear()  # What waits is in the dashboard's process; the gateway is another one.
    assert _began(chats) == {"own": GROUP}
    _bind(chats, "own", **HERE)
    _hermes(chats, "child", parent="own", model_config=None)
    _bind(chats, "child", **HERE, boundary_reason="compression", old_session_id="own")
    chats.engine.ingest([_user("an account of PRIVATE one", 100), _agent("ok", 99)])
    _after_new(chats, HERE, "PRIVATE")


def test_words_typed_in_a_dashboard_that_the_gateway_runs_count_as_said_here(chats):
    """`dashboard.sessions: gateway`, Hermes' default: the turn runs on the messenger's own route, so nothing tells it apart."""
    _begin(chats, HERE, "own")
    begun = [_user("begun in here", 9000), _agent("good", 8990)]
    chats.engine.ingest(begun)
    _bind(chats, "own", **HERE)
    chats.engine.ingest([*begun, _user("typed in the dashboard", 3600), _agent("fine", 3590)])
    _after_new(chats, HERE, "typed in the dashboard", shown=True)


def test_the_time_ends_while_the_rows_are_checked(chats, monkeypatch):
    _begin(chats, HERE, "own")
    chats.say("own", "ownword", **HERE)
    chats.engine.on_session_end("own", [])
    _begin(chats, HERE, "new")
    chats.say("new", "b", at=NOON + timedelta(hours=1), **HERE)
    execute, over = recent._RecentDayQueries.execute, []
    monkeypatch.setattr(recent, "monotonic", lambda: 1e9 if over else 0.0)

    def until_the_rows(self, sql, values=()):
        if "json_each(?) platform" in sql:
            over.append(True)
        return execute(self, sql, values)
    monkeypatch.setattr(recent._RecentDayQueries, "execute", until_the_rows)
    answer = chats.ask()
    assert over and "read_error" not in (answer.get("incomplete_reasons") or [])


@pytest.mark.parametrize("ended", [False, True])
@pytest.mark.parametrize("own", [True, False])
def test_a_note_that_could_not_be_written_is_never_taken_for_an_old_session(tmp_path, busy_store, own, ended):
    """The next agent of the process writes it. If the gateway ended before that, nobody can tell any more."""
    chats = Chats(tmp_path, temporal_rollups_enabled=False)
    _begin(chats, HERE, "before")
    busy_store.append(True)
    history = [_user("PRIVATE one", 86400), _agent("PRIVATE answer", 86390)]
    if own:
        _begin(chats, HERE, "session")
    else:
        _hermes(chats, "session", said=2)
        _bind(chats, "session", **HERE)
    chats.engine.ingest([*([] if own else history), _user("ownword", 60), _agent("good", 50)])
    assert "session" not in _began(chats)
    busy_store.clear()
    if ended:
        engine._UNWRITTEN_BEGINNINGS.clear()
        _bind(chats, "session", **HERE)
    _after_new(chats, HERE, "PRIVATE", "ownword") if ended or not own else _after_new(chats, HERE, "ownword", shown=True)


def test_the_note_does_not_wait_for_a_busy_store(chats):
    _begin(chats, HERE, "before")
    _hermes(chats, "own", said=0)
    with closing(sqlite3.connect(chats.path / "lcm.db", isolation_level=None)) as other:
        other.execute("BEGIN IMMEDIATE")
        started = time.monotonic()  # The store's own wait is 30 seconds.
        chats.engine._record_where_it_began("own", GROUP, named=True)
        assert time.monotonic() - started < 10 and "own" not in _began(chats)
        other.execute("ROLLBACK")
    _begin(chats, HERE, "next")
    assert _began(chats) == {"before": GROUP, "own": GROUP, "next": GROUP}


def test_a_no_is_never_overwritten(chats):
    """Two agents at once: one saw the move, the other one looked before it."""
    _begin(chats, HERE, "own")
    engine._UNWRITTEN_BEGINNINGS[str(chats.engine._db_path)]["session_began:own"] = ""
    _begin(chats, HERE, "next")
    engine._UNWRITTEN_BEGINNINGS[str(chats.engine._db_path)]["session_began:own"] = GROUP
    _begin(chats, HERE, "last")
    assert _began(chats)["own"] == ""


def test_a_failed_no_survives_another_agents_pending_note_removal(chats, monkeypatch):
    _begin(chats, HERE, "own")
    other = Chats(chats.path)
    _bind(other, "own", **HERE)
    key, path = "session_began:own", str(chats.engine._db_path)
    main = get_ident()
    attempted, failed = Event(), Event()
    connect = engine.writer_connection

    class ObservedLock:
        def __init__(self):
            self.lock = Lock()

        def __enter__(self):
            if not self.lock.acquire(blocking=False):
                attempted.set()
                self.lock.acquire()

        def __exit__(self, *exc):
            self.lock.release()

    def writer(*args, **kwargs):
        if get_ident() != main:
            failed.set()
            attempted.set()
            raise sqlite3.OperationalError("database is locked")
        return connect(*args, **kwargs)

    with ThreadPoolExecutor(max_workers=1) as pool:
        writes = []

        class Pending(dict):
            def pop(self, name, default=None):
                if name == key and not writes:
                    writes.append(pool.submit(other.engine._record_where_it_began, "own", DM, named=True))
                    assert attempted.wait(timeout=5)
                return super().pop(name, default)

        monkeypatch.setattr(engine, "_UNWRITTEN_BEGINNINGS", {path: Pending({key: GROUP})})
        monkeypatch.setitem(getattr(engine, "_BEGINNING_LOCKS", {}), path, ObservedLock())
        monkeypatch.setattr(engine, "writer_connection", writer)
        chats.engine._record_where_it_began("own", GROUP, named=True)
        assert len(writes) == 1
        writes[0].result(timeout=5)
        assert failed.is_set() and _began(chats) == {"own": GROUP}

    chats.engine._record_where_it_began("own", GROUP, named=True)
    assert _began(chats) == {"own": ""}


# A text is shown only if every message behind it was said in this conversation.

@pytest.mark.parametrize("before, viewer", [
    (dict(), HERE), (dict(key=DM_TWO, platform="telegram", sender=TWO), HERE), (dict(key=GROUP + "8", platform="telegram"), HERE),
    (dict(key="agent:work:telegram:dm:1001", platform="telegram", sender=ONE), DIRECT),
])
@pytest.mark.parametrize("noted", [True, False])
def test_a_session_with_words_from_elsewhere_is_not_shown(chats, before, viewer, noted):
    _begin(chats, before or dict(platform="cli"), "moved")
    chats.say("moved", "PRIVATE words", at=NOON - timedelta(days=30), **before)
    if noted:  # It has the note all the same: LCM-X wasn't running when it was held elsewhere.
        chats.engine._store.write_metadata_json(["session_began:moved"], json.dumps(viewer["key"]))
    chats.say("moved", "myword", **viewer)
    chats.start(**viewer)
    _never(chats, "PRIVATE", "myword", "\"moved\"")
    assert LEFT_OUT in chats.ask()["other_chats_note"]


@pytest.mark.parametrize("record", ["reowned_session_rows", "session_route_names"])
def test_messages_that_a_compaction_took_over_are_not_shown(chats, record):
    """#1250: their conversation id is the new one now. Only LCM-X's record of the move still tells it."""
    _begin(chats, HERE, "moved")
    chats.say("moved", "PRIVATE words", **HERE)
    chats.engine._store.write_metadata_json([f"{record}:moved"], json.dumps([]))
    chats.start(**HERE)
    _never(chats, "PRIVATE words")


@pytest.mark.parametrize("hops", [1, 40])
def test_a_chat_that_goes_on_from_one_elsewhere_is_not_shown(chats, hops):
    """What a compaction keeps can be stored once more, under the id of the conversation it goes on in."""
    _begin(chats, dict(platform="cli"), "seg0")
    chats.say("seg0", "PRIVATE words", at=NOON - timedelta(days=30))
    for n in range(1, hops + 1):
        _hermes(chats, f"seg{n}", parent=f"seg{n - 1}", model_config=None)
        _bind(chats, f"seg{n}", **HERE)
        chats.say(f"seg{n}", "PRIVATE words", "groupword", at=NOON - timedelta(hours=n - hops), **HERE)
        chats.engine._store.write_metadata_json([f"rotation_predecessor_session:seg{n}"], json.dumps(f"seg{n - 1}"))
    chats.start(**HERE)
    _never(chats, "PRIVATE words")


@pytest.mark.parametrize("merged", [False, True])
@pytest.mark.parametrize("before", [dict(), dict(key=DM_TWO, platform="telegram", sender=TWO)])
def test_a_summary_of_words_from_elsewhere_is_not_shown(chats, before, merged):
    _begin(chats, before or dict(platform="cli"), "before")
    _begin(chats, HERE, "after")
    private = chats.say("before", "PRIVATE words", "PRIVATE answer", **before)
    here = chats.say("after", "now in here", "good", at=NOON + timedelta(hours=1), **HERE)
    node = _node(chats, "before" if merged else "after", "PRIVATE summary", private)
    if merged:  # Only the merged one is in reach; the older ones under it lie elsewhere.
        _node(chats, "after", "PRIVATE summary of both", [node, _node(chats, "before", "of here", here)], "nodes")
    chats.start(**HERE)
    _never(chats, "PRIVATE")
    answer = chats.ask()
    assert "now in here" in json.dumps(answer) and LEFT_OUT in answer["other_chats_note"] and "load_rest" not in json.dumps(answer)


@pytest.mark.parametrize("event_time_dates", [True, False])
def test_a_summary_that_reaches_back_to_words_from_elsewhere_is_not_shown(tmp_path, event_time_dates):
    """Only a message of another day is from elsewhere: the summary of the asked day covers it too."""
    chats = Chats(tmp_path, event_time_dates=event_time_dates)
    _begin(chats, dict(platform="cli"), "before")
    _begin(chats, HERE, "after")
    private = chats.say("before", "PRIVATE words", at=NOON - timedelta(days=3))
    _node(chats, "after", "PRIVATE summary", private + chats.say("after", "now in here", **HERE))
    chats.start(**HERE)
    _never(chats, "PRIVATE")
    assert "now in here" in json.dumps(chats.ask())


@pytest.mark.parametrize("ruin", ["DELETE FROM messages WHERE store_id = 1", "DELETE FROM summary_nodes WHERE source_type = 'messages'",
                                  "UPDATE summary_nodes SET source_ids = '[]'", "UPDATE summary_nodes SET source_type = 'other'"])
def test_a_summary_whose_messages_are_gone_is_not_shown(chats, ruin):
    _begin(chats, HERE, "before", "after")
    ids = chats.say("before", "rawone", "rawtwo", **HERE)
    _node(chats, "after", "SUMMARY of it", [_node(chats, "before", "SUMMARY", ids)], "nodes")
    chats.say("after", "later", at=NOON + timedelta(hours=1), **HERE)
    with chats.engine._store.connection as conn:
        assert conn.execute(ruin).rowcount
    chats.start(**HERE)
    _never(chats, "SUMMARY")
    assert LEFT_OUT in chats.ask()["other_chats_note"]


def test_a_day_text_is_never_used_outside_the_computer(chats, monkeypatch):
    from hermes_lcm import rollup_builder

    monkeypatch.setattr(rollup_builder, "summarize_with_escalation", lambda text, **_: ("The day text about herons.", 1))
    _begin(chats, HERE, "old")
    chats.summary("old", "a plain summary", chats.say("old", "rawone", "rawtwo", **HERE))
    for _ in range(4):
        rollup_builder.run_rollup_maintenance(chats.engine._dag, chats.config, "old")
    chats.start(**HERE)
    assert chats.ask()["other_chats"][0]["content"] == "a plain summary"


@pytest.mark.parametrize("before", ["", "a question first: "])
def test_a_copy_of_a_summary_that_cannot_be_taken_off_is_not_shown(chats, before):
    _begin(chats, HERE, "old")
    copy = "[Recent Summary (d0, node 99)]\nPRIVATE summary" + " and more" * 200 + "\n[Expand for details: node link]\n\nmy words"
    chats.say("old", before + copy, "good", **HERE)
    chats.start(**HERE)
    _never(chats, "PRIVATE summary")
    answer = chats.ask()
    assert "good" in answer["other_chats"][0]["content"] and LEFT_OUT in answer["other_chats_note"]
    assert "load_rest" not in json.dumps(answer)  # It would open the summary.


@pytest.mark.parametrize("last", [False, True])
def test_the_first_words_of_a_summary_kept_as_a_file_are_not_shown(tmp_path, last):
    chats = Chats(tmp_path, temporal_rollups_enabled=False)
    _begin(chats, HERE, "old", "new")
    if last:
        chats.start("old", **HERE)
    chats.say("old", _build_externalized_placeholder(dict(kind="raw_payload", role="user", content_chars=130000, ref="x.json"), content=(
        "[Recent Summary (d0, node 99)]\nPRIVATE summary" + " and more" * 15000)), "good", "who wrote Recent Summary (d0, node 1)?", "yes",
              _build_externalized_placeholder(dict(kind="raw_payload", role="user", content_chars=130000, ref="mine.json"), content=(
                  "and who wrote Durable Summary (d2, node 3)?" + " my log" * 20000)), **HERE)
    if last:
        chats.engine.on_session_end("old", [])
    chats.start(**HERE)
    _never(chats, "PRIVATE")
    answer = chats.ask()
    assert LEFT_OUT in answer["other_chats_note"]
    assert "good" in answer["other_chats"][0]["content"] and "who wrote Recent Summary" in answer["other_chats"][0]["content"]
    assert "and who wrote Durable" in answer["other_chats"][0]["content"] and "ref=mine.json" in answer["other_chats"][0]["content"]


@pytest.mark.parametrize("reason", ["behind 400 newer messages", "the time was over"])
def test_no_call_is_named_when_not_everything_was_looked_at(chats, monkeypatch, reason):
    _begin(chats, HERE, "old")
    chats.say("old", "[Recent Summary (d0, node 99)]\nPRIVATE summary\n[Expand for details: node link]\n\nmy words", at=NOON - timedelta(hours=11), **HERE)
    chats.say("old", *["short"] * 410, at=NOON - timedelta(hours=10), **HERE)
    if reason == "the time was over":
        def over(*args, **more):
            raise recent._RecentQueryDeadline
        monkeypatch.setattr(recent, "words_start", over)
    chats.start(**HERE)
    answer = json.dumps(chats.ask())
    assert "load_rest" not in answer and "PRIVATE" not in answer


def test_no_call_is_named_for_a_chat_of_which_nothing_can_be_shown(chats):
    _begin(chats, HERE, "old")
    chats.say("old", "[Recent Summary (d0, node 99)]\nPRIVATE summary\n[Expand for details: node link]\n\nmy words", **HERE)
    chats.start(**HERE)
    answer = chats.ask()
    assert "load_rest" not in json.dumps(answer) and LEFT_OUT in answer["other_chats_note"]


# The running chat's own part.

def _handover(chats):
    """A chat at the computer with a summary, handed over into the group; after each /new there one more chat."""
    engine, computer = chats.engine, dict(key="agent:main:local:dm:moved", platform="cli")
    _begin(chats, computer, "moved")
    chats.summary("moved", "PRIVATE summary of the time at the computer", chats.say("moved", "PRIVATE words", "PRIVATE answer", **computer))
    _bind(chats, "moved", **HERE)
    chats.say("moved", "now in the group", at=NOON + timedelta(hours=1), **HERE)
    yield "moved"
    _hermes(chats, "moved2", parent="moved", model_config=None)
    _bind(chats, "moved2", **HERE, boundary_reason="compression", old_session_id="moved")
    yield "compacted"
    for before, session in (("moved2", "third"), ("third", "fourth")):
        engine.on_session_end(engine.current_session_id, [])
        _begin(chats, HERE, session, parent=before, model_config=json.dumps({"_reset_from": before}))
        chats.say(session, "hello", at=datetime.now(timezone.utc), **HERE)
        yield session


def test_a_chat_after_new_does_not_show_the_time_before_the_handover(tmp_path):
    chats = Chats(tmp_path, temporal_rollups_enabled=False)
    seen = {step: json.dumps(chats.ask()) for step in _handover(chats)}
    assert "PRIVATE summary" in seen["moved"] and "PRIVATE summary" in seen["compacted"]  # Hermes has loaded all of it there.
    assert "PRIVATE" not in seen["third"] and "PRIVATE" not in seen["fourth"]
    assert LEFT_OUT in seen["third"]


def test_the_moved_chat_keeps_the_part_before_its_compaction(tmp_path):
    chats = Chats(tmp_path, temporal_rollups_enabled=False)
    steps = _handover(chats)
    next(steps), next(steps)
    chats.summary("moved", "PRIVATE summary that stayed with the old part", chats.say("moved", "PRIVATE", "PRIVATE"))
    shown = chats.ask()["sections"]
    chats.config.recent_other_chats = False
    assert "that stayed with the old part" in json.dumps(shown) and chats.ask()["sections"] == shown


def test_a_proof_that_runs_out_of_time_is_none(tmp_path, monkeypatch):
    chats = Chats(tmp_path, temporal_rollups_enabled=False)
    for step in _handover(chats):
        if step == "third":
            break

    def cut(*args, **kwargs):
        raise recent._RecentQueryDeadline
    monkeypatch.setattr(recent, "session_began_key", cut)
    answer = chats.ask()
    assert "PRIVATE" not in json.dumps(answer) and LEFT_OUT in answer["other_chats_note"]


def test_a_chat_after_new_keeps_the_last_session_of_its_place(tmp_path):
    chats = Chats(tmp_path, temporal_rollups_enabled=False)
    _begin(chats, HERE, "first", "second")
    chats.start("first", **HERE)
    chats.summary("first", "The heron pump was repaired.", chats.say("first", "one", "two", **HERE))
    chats.engine.on_session_end("first", [])
    chats.start("second", **HERE)
    answer = chats.ask()
    assert "repaired" in json.dumps(answer["sections"]) and answer["other_chats"][0]["in_sections"] is True and LEFT_OUT not in answer["other_chats_note"]


@pytest.mark.parametrize("text", ["a summary", "a stored copy"])
def test_the_last_finished_session_shows_no_text_from_elsewhere(tmp_path, text):
    chats = Chats(tmp_path, temporal_rollups_enabled=False)
    _begin(chats, DIRECT, "dm")
    _begin(chats, HERE, "first", "second")
    private = chats.say("dm", "PRIVATE words", "PRIVATE answer", **DIRECT)
    chats.start("first", **HERE)
    copy = "[Recent Summary (d0, node 99)]\nPRIVATE summary\n[Expand for details: node link]\n\nmy words"
    chats.say("first", "ownword", "good", *([copy, "good"] if text == "a stored copy" else []), at=NOON + timedelta(hours=1), **HERE)
    if text == "a summary":
        _node(chats, "first", "PRIVATE summary", private)
    chats.engine.on_session_end("first", [])
    chats.start("second", **HERE)
    _never(chats, "PRIVATE")
    answer = chats.ask()
    assert "ownword" in json.dumps(answer) and LEFT_OUT in answer["other_chats_note"]


@pytest.mark.parametrize("damage", ["'[' || (3 - node_id) || ']'", "replace(hex(zeroblob(200000)), '00', '[')||replace(hex(zeroblob(200000)), '00', ']')"],
                         ids=["two name each other", "nested without end"])
def test_the_last_finished_session_is_not_proven_by_a_damaged_list_of_sources(tmp_path, damage):
    chats = Chats(tmp_path, temporal_rollups_enabled=False)
    _begin(chats, HERE, "first", "second")
    chats.start("first", **HERE)
    one = _node(chats, "first", "a summary of nobody knows what", chats.say("first", "a word from this room", **HERE))
    _node(chats, "first", "and one above it: nobody knows what", [one], "nodes")
    _node(chats, "first", "a sound summary", chats.say("first", "another word from here", at=NOON + timedelta(hours=1), **HERE))
    with chats.engine._store.connection as conn:
        assert conn.execute(f"UPDATE summary_nodes SET source_type = 'nodes', source_ids = {damage} WHERE node_id < 3").rowcount == 2
    chats.engine.on_session_end("first", [])
    chats.start("second", **HERE)
    answer = json.dumps(chats.ask())
    assert "nobody knows what" not in answer and "a word from this room" in answer


def test_the_last_finished_session_checks_all_summary_sources_with_sending_times_off(tmp_path):
    chats = Chats(tmp_path, temporal_rollups_enabled=False, event_time_dates=False)
    _begin(chats, DIRECT, "dm")
    _begin(chats, HERE, "first", "second")
    foreign = chats.say("dm", "foreign source", at=NOON - timedelta(days=2), **DIRECT)
    chats.start("first", **HERE)
    own = chats.say("first", "a word from this room", **HERE)
    _node(chats, "first", "summary of both conversations", own + foreign)
    chats.engine.on_session_end("first", [])
    chats.start("second", **HERE)

    answer = json.dumps(chats.ask())
    assert "summary of both conversations" not in answer
    assert "a word from this room" in answer


@pytest.mark.parametrize("indexed", [True, False])
@pytest.mark.parametrize("period_kind", ["date", "week"])
def test_the_last_finished_session_checks_a_copy_written_after_the_window(tmp_path, indexed, period_kind):
    chats = Chats(tmp_path, temporal_rollups_enabled=False)
    _begin(chats, HERE, "first", "second")
    saturday = NOON - timedelta(days=(NOON.weekday() - 5) % 7 + 7)
    chats.start("first", **HERE)
    copy = "[Recent Summary (d0, node 99)]\nwords from another room\n[Expand for details: node link]\n\nmy words"
    chats.say("first", copy, at=saturday, stored=saturday + timedelta(days=2), **HERE)
    chats.say("first", "a Saturday word from this room", at=saturday, **HERE)
    chats.say("first", "a Sunday word from this room", at=saturday + timedelta(days=1), **HERE)
    if indexed:
        chats.engine._store._ensure_identity_anchor_schema()
    chats.engine.on_session_end("first", [])
    chats.start("second", **HERE)

    year, week, _ = saturday.isocalendar()
    period = f"date:{saturday.date()}" if period_kind == "date" else f"week:{year}-W{week:02d}"
    answer = json.dumps(chats.ask(period))
    assert "words from another room" not in answer
    assert "a Saturday word from this room" in answer


@pytest.mark.parametrize("period", [f"date:{(NOON - timedelta(days=4)).date()}", "7d"])
def test_the_last_finished_session_checks_a_late_copy_before_compaction(tmp_path, period):
    chats = Chats(tmp_path, temporal_rollups_enabled=False)
    _begin(chats, HERE, "before")
    sent = NOON - timedelta(days=4)
    copy = "[Recent Summary (d0, node 99)]\nunknown summary words\n[Expand for details: node link]\n\nmy words"
    copied = chats.say("before", copy, at=sent, stored=sent + timedelta(days=2), **HERE)
    chats.summary("before", copy, copied, at=sent)
    chats.say("before", "a word from this room", at=sent, **HERE)
    _hermes(chats, "compacted", parent="before", model_config=None)
    _bind(chats, "compacted", **HERE, boundary_reason="compression", old_session_id="before")
    chats.say("compacted", "after compaction", **HERE)
    chats.engine._store._ensure_identity_anchor_schema()
    chats.engine.on_session_end("compacted", [])
    _begin(chats, HERE, "current", parent="compacted", model_config='{"_reset_from":"compacted"}')

    answer = json.dumps(chats.ask(period))
    assert "unknown summary words" not in answer
    assert "a word from this room" in answer


@pytest.mark.parametrize("event_time_dates", [True, False])
@pytest.mark.parametrize("noted", [True, False])
@pytest.mark.parametrize("period", ["yesterday", "7d"])
def test_the_last_finished_session_keeps_its_summaries_with_an_own_copy_before_compaction(tmp_path, period, noted, event_time_dates):
    """The copy stays in the part before the compaction, and the summary it was made of moves on."""
    chats = Chats(tmp_path, temporal_rollups_enabled=False, event_time_dates=event_time_dates)
    chats.engine._store._ensure_identity_anchor_schema()
    place = HERE if noted else DIRECT  # A group needs the note.
    _begin(chats, place, "before")
    said = chats.say("before", "raw question", "raw answer", at=NOON - timedelta(hours=2), **place)
    chats.summary("before", "The heron pump was repaired.", said, at=NOON - timedelta(hours=2))
    node, = chats.engine._dag.get_session_nodes("before")
    copy, = chats.say("before", list(summary_part_renderings(node))[0] + "\n\nplease go on", at=NOON - timedelta(hours=1), **place)
    with chats.engine._store.connection as conn:
        conn.execute("INSERT INTO message_relations(store_id, kind) VALUES (?, 'generated_unproven')", (copy,))
    _hermes(chats, "compacted", parent="before", model_config=None)
    _bind(chats, "compacted", **place, boundary_reason="compression", old_session_id="before")
    more = chats.say("compacted", "after compaction", "fine", at=NOON, **place)
    chats.summary("compacted", "The otter bridge was painted.", more, at=NOON)
    chats.engine.on_session_end("compacted", [])
    _begin(chats, place, "current", parent="compacted", model_config='{"_reset_from":"compacted"}')
    if not noted:  # A session from before the notes: only its summaries can show it.
        with chats.engine._store.connection as conn:
            conn.execute("DELETE FROM metadata WHERE key IN ('session_began:before', 'session_began:compacted')")
            conn.execute("UPDATE metadata SET value = ? WHERE key = 'session_began_since'", (str(NOON.timestamp() + 3600),))

    sections = json.dumps(chats.ask(period)["sections"])
    assert "The heron pump was repaired." in sections and "The otter bridge was painted." in sections


def test_the_last_finished_session_shows_no_such_text_on_an_empty_day_either(tmp_path):
    """The summary is of two days, and the day asked for lies between them."""
    chats = Chats(tmp_path, temporal_rollups_enabled=False)
    _begin(chats, DIRECT, "dm")
    _begin(chats, HERE, "first", "second")
    chats.start("first", **HERE)
    early, late = NOON - timedelta(days=5), NOON - timedelta(days=3)
    private = chats.say("dm", "PRIVATE words", at=early, **DIRECT)
    chats.engine._dag.add_node(SummaryNode(
        session_id="first", summary="PRIVATE summary", source_ids=private + chats.say("first", "ownword", at=late, **HERE), source_type="messages",
        depth=0, token_count=9, source_token_count=90, created_at=late.timestamp(), earliest_at=early.timestamp(), latest_at=late.timestamp()))
    chats.engine.on_session_end("first", [])
    chats.start("second", **HERE)
    _never(chats, "PRIVATE", periods=(f"date:{(NOON - timedelta(days=4)).date()}", f"date:{late.date()}", "7d"))


@pytest.mark.parametrize("app,shown", [("api_server", True), ("telegram", False)])
def test_a_client_of_the_api_keeps_its_last_finished_session_without_a_note(tmp_path, app, shown):
    """/v1/chat/completions: Hermes hears of the session with its first message, so no note is made. As before this change."""
    chats = Chats(tmp_path, temporal_rollups_enabled=False)
    _begin(chats, DIRECT, "dm")
    chats.engine._store.connection.execute("UPDATE metadata SET value = '1' WHERE key = 'session_began_since'")  # Notes for long.
    chats.engine._store.connection.commit()
    place = _place(app)
    chats.start("first", **place)
    chats.say("first", "ownword", "good", at=NOON, **place)
    chats.engine._store.connection.execute("DELETE FROM metadata WHERE key = 'session_began:first'")
    chats.engine._store.connection.commit()
    chats.engine.on_session_end("first", [])
    chats.start("second", **place)
    assert ("ownword" in json.dumps(chats.ask())) is shown


def test_the_running_chat_keeps_a_summary_of_words_from_elsewhere(tmp_path):
    """Hermes has loaded it there anyway."""
    chats = Chats(tmp_path, temporal_rollups_enabled=False)
    _begin(chats, DIRECT, "dm")
    _begin(chats, HERE, "first", "second")
    chats.start("first", **HERE)
    chats.summary("first", "The heron pump was repaired.", chats.say("first", "one", "two", **HERE))
    chats.engine.on_session_end("first", [])
    chats.start("second", **HERE)
    _node(chats, "second", "a summary the chat came with", chats.say("dm", "words", "answer", **DIRECT))
    shown = json.dumps(chats.ask()["sections"])
    assert "a summary the chat came with" in shown and "repaired" in shown


def test_the_switch_adds_nothing_and_the_check_stays_on(tmp_path):
    """Switched off, only the running chat and its last finished session are read, as before #3280. But the question where something
    was said is no addition: that session has to pass it all the same, and the answer says that something is left out."""
    chats = Chats(tmp_path, temporal_rollups_enabled=False, recent_other_chats=False)
    seen = {step: chats.ask() for step in _handover(chats)}
    assert all("PRIVATE summary" in json.dumps(seen[step]) and "other_chats_note" not in seen[step] for step in ("moved", "compacted"))
    assert "PRIVATE" not in json.dumps(seen["third"]) and seen["third"]["other_chats_note"] == LEFT_OUT
    assert "other_chats" in seen["third"]["incomplete_reasons"] and seen["third"]["coverage"] == "incomplete"
    assert not any("other_chats" in answer for answer in seen.values()) and "other_chats_note" not in seen["fourth"]


@pytest.mark.parametrize("place, noted, shown", [
    (HERE, True, True), (HERE, False, False), (DIRECT, True, True), (DIRECT, False, True)],
    ids=["group", "group, no note", "direct chat", "direct chat, no note"])
def test_every_reader_of_the_last_finished_session_asks_where_it_was_said(tmp_path, place, noted, shown):
    chats = Chats(tmp_path, temporal_rollups_enabled=False, recent_other_chats=False)
    _begin(chats, place, "last")
    chats.summary("last", "The heron pump was repaired.", chats.say("last", "one", "two", **place))
    chats.engine.on_session_end("last", [])
    _begin(chats, place, "current", parent="last", model_config='{"_reset_from":"last"}')
    if not noted:
        with chats.engine._store.connection as conn:
            conn.execute("DELETE FROM metadata WHERE key = 'session_began:last'")
            conn.execute("UPDATE metadata SET value = ? WHERE key = 'session_began_since'", (str(NOON.timestamp() + 3600),))
    answer = chats.ask()
    assert ("repaired" in json.dumps(answer["sections"])) is shown and answer.get("other_chats_note") == (None if shown else LEFT_OUT)


@pytest.mark.parametrize("reader", ["own dates on", "own dates off", "switched off", "switched off, own dates off"])
@pytest.mark.parametrize("period", ["yesterday", "7d", "30d"])
def test_every_summary_that_can_be_shown_is_proven(tmp_path, period, reader):
    """A summary of two others reaches over many days. Its younger part was said here, its older one was carried over from elsewhere."""
    chats = Chats(tmp_path, temporal_rollups_enabled=False, recent_other_chats="switched" not in reader, event_time_dates="dates off" not in reader)
    computer, long_ago = dict(key="agent:main:local:dm:elsewhere", platform="cli"), NOON - timedelta(days=12)
    _begin(chats, computer, "elsewhere")
    old = _node(chats, "last", "PRIVATE summary", chats.say("elsewhere", "PRIVATE words", "PRIVATE answer", at=long_ago, **computer), at=long_ago)
    chats.engine.on_session_end("elsewhere", [])
    _begin(chats, HERE, "last")
    young = _node(chats, "last", "The heron pump was repaired.", chats.say("last", "one", "two", **HERE))
    both = _node(chats, "last", "PRIVATE summary of both", [old, young], kind="nodes")
    with chats.engine._dag.connection as conn:
        conn.execute("UPDATE summary_nodes SET earliest_at = ? WHERE node_id = ?", (long_ago.timestamp(), both))
    chats.engine.on_session_end("last", [])
    _begin(chats, HERE, "current", parent="last", model_config='{"_reset_from":"last"}')
    answer = json.dumps(chats.ask(period))
    assert "PRIVATE" not in answer and (LEFT_OUT in answer or "The heron pump was repaired." in answer)


@pytest.mark.parametrize("change", [{}, {"event_time_dates": False}, {"recent_other_chats": False}], ids=["defaults", "own dates off", "switched off"])
@pytest.mark.parametrize("ends", ["set", "missing"])
@pytest.mark.parametrize("period", ["last 1h", "last 6h", "7d"])
@pytest.mark.parametrize("here", [True, False], ids=["all said here", "one part elsewhere"])
def test_a_summary_of_one_day_is_proven_for_the_last_hours_too(tmp_path, monkeypatch, here, period, ends, change):
    now = NOON + timedelta(hours=8)  # not the real time: between 00:00 and 05:00 UTC the five hours are on two days

    class Evening(datetime):
        @classmethod
        def now(cls, tz=None):
            return now.astimezone(tz) if tz else now.replace(tzinfo=None)

    monkeypatch.setattr(recent, "datetime", Evening)
    chats = Chats(tmp_path, temporal_rollups_enabled=False, **change)
    first, early, late = HERE if here else dict(key="agent:main:local:dm:first", platform="cli"), now - timedelta(hours=5), now - timedelta(minutes=40)
    _begin(chats, first, "first")
    old = _node(chats, "last", "early", chats.say("first", "one", "two", at=early, **first), at=early)
    chats.engine.on_session_end("first", [])
    _begin(chats, HERE, "last")
    young = _node(chats, "last", "late", chats.say("last", "three", "four", at=late, **HERE), at=late)
    both = _node(chats, "last", "The heron pump was repaired.", [old, young], kind="nodes", at=late)
    with chats.engine._dag.connection as conn:
        conn.execute("UPDATE summary_nodes SET earliest_at = ? WHERE node_id = ?", (early.timestamp(), both))
        if ends == "missing":  # As in older stores.
            conn.execute("UPDATE summary_nodes SET earliest_at = NULL, latest_at = NULL, created_at = ? WHERE node_id = ?", (late.timestamp(), old))
    chats.engine.on_session_end("last", [])
    _begin(chats, HERE, "current", parent="last", model_config='{"_reset_from":"last"}')
    assert ("The heron pump was repaired." in json.dumps(chats.ask(period))) is here


@pytest.mark.parametrize("switch", [True, False], ids=["defaults", "switched off"])
@pytest.mark.parametrize("period", [f"date:{(NOON - timedelta(days=3)).date()}", "7d"])
@pytest.mark.parametrize("here", [True, False], ids=["all said here", "summary from elsewhere"])
def test_a_summary_that_a_message_is_a_copy_of_is_proven_too(tmp_path, here, period, switch):
    """The summary itself is older than the time asked for, and a compaction has moved it on to the next session."""
    chats = Chats(tmp_path, temporal_rollups_enabled=False, recent_other_chats=switch)
    chats.engine._store._ensure_identity_anchor_schema()
    first, long_ago, sent = HERE if here else dict(key="agent:main:local:dm:first", platform="cli"), NOON - timedelta(days=20), NOON - timedelta(days=3)
    _begin(chats, first, "first")
    ids = chats.say("first", "one", "two", at=long_ago, **first)
    chats.engine.on_session_end("first", [])
    _begin(chats, HERE, "before")
    _node(chats, "before", "The heron pump was repaired.", ids, at=long_ago)
    node, = chats.engine._dag.get_session_nodes("before")
    copy, = chats.say("before", list(summary_part_renderings(node))[0] + "\n\nplease go on", at=sent, stored=sent + timedelta(days=2), **HERE)
    with chats.engine._store.connection as conn:
        conn.execute("INSERT INTO message_relations(store_id, kind) VALUES (?, 'generated_unproven')", (copy,))
    _hermes(chats, "compacted", parent="before", model_config=None)
    _bind(chats, "compacted", **HERE, boundary_reason="compression", old_session_id="before")
    chats.say("compacted", "after compaction", "fine", **HERE)
    chats.engine.on_session_end("compacted", [])
    _begin(chats, HERE, "current", parent="compacted", model_config='{"_reset_from":"compacted"}')
    answer = json.dumps(chats.ask(period))
    assert ("please go on" in answer or LEFT_OUT in answer) and ("heron pump" not in answer or here)


@pytest.mark.parametrize("sources, kind", [("[]", "messages"), ("{}", "messages"), ("", "nodes"), ("7", "messages"), ("[null]", "messages"), ("[true]", "messages"), ("{", "nodes"), ("[1, 2]", "")])
def test_a_summary_of_unknown_sources_is_not_shown_and_the_rest_stays(tmp_path, sources, kind):
    chats = Chats(tmp_path, temporal_rollups_enabled=False)
    _begin(chats, HERE, "last")
    node = _node(chats, "last", "The heron pump was repaired.", chats.say("last", "the first word", "good", **HERE))
    with chats.engine._dag.connection as conn:
        conn.execute("UPDATE summary_nodes SET source_ids = ?, source_type = ? WHERE node_id = ?", (sources, kind, node))
    chats.engine.on_session_end("last", [])
    _begin(chats, HERE, "current", parent="last", model_config='{"_reset_from":"last"}')
    answer = json.dumps(chats.ask())
    assert "heron pump" not in answer and "the first word" in answer


@pytest.mark.parametrize("switch", [True, False], ids=["defaults", "switched off"])
def test_a_day_that_only_a_left_out_summary_knows_is_not_empty(tmp_path, switch):
    """It is made of the day before and the day after, and one of these parts is from elsewhere."""
    chats = Chats(tmp_path, temporal_rollups_enabled=False, recent_other_chats=switch)
    first, before, after = dict(key="agent:main:local:dm:first", platform="cli"), NOON - timedelta(days=4), NOON - timedelta(days=2)
    _begin(chats, first, "first")
    old = _node(chats, "last", "early", chats.say("first", "one", "two", at=before, **first), at=before)
    chats.engine.on_session_end("first", [])
    _begin(chats, HERE, "last")
    young = _node(chats, "last", "late", chats.say("last", "three", "four", at=after, **HERE), at=after)
    both = _node(chats, "last", "The heron pump was repaired.", [old, young], kind="nodes", at=after)
    with chats.engine._dag.connection as conn:
        conn.execute("UPDATE summary_nodes SET earliest_at = ? WHERE node_id = ?", (before.timestamp(), both))
    chats.engine.on_session_end("last", [])
    _begin(chats, HERE, "current", parent="last", model_config='{"_reset_from":"last"}')
    answer = chats.ask(f"date:{(NOON - timedelta(days=3)).date()}")
    assert "heron pump" not in json.dumps(answer) and answer["other_chats_note"].startswith(LEFT_OUT)
    assert answer["coverage"] == "incomplete" and not answer.get("empty_ranges")


@pytest.mark.parametrize("period", [f"date:{(NOON - timedelta(days=3)).date()}", "7d"])
def test_a_second_summary_behind_the_first_in_one_message_is_not_shown(tmp_path, period):
    """The first is the session's own and can be taken off, and nobody knows where the second is from."""
    chats, sent = Chats(tmp_path, temporal_rollups_enabled=False), NOON - timedelta(days=3)
    chats.engine._store._ensure_identity_anchor_schema()
    _begin(chats, HERE, "last")
    chats.summary("last", "The heron pump was repaired.", chats.say("last", "one", "two", at=sent, **HERE), at=sent)
    node, = chats.engine._dag.get_session_nodes("last")
    second = "[Recent Summary (d0, node 99)]\nunknown summary words\n[Expand for details: node link]\n\nplease go on"
    copy, = chats.say("last", list(summary_part_renderings(node))[0] + "\n\n" + second, at=sent + timedelta(hours=1), **HERE)
    with chats.engine._store.connection as conn:
        conn.execute("INSERT INTO message_relations(store_id, kind) VALUES (?, 'generated_unproven')", (copy,))
    chats.engine.on_session_end("last", [])
    _begin(chats, HERE, "current", parent="last", model_config='{"_reset_from":"last"}')
    answer = json.dumps(chats.ask(period))
    assert "unknown summary words" not in answer and LEFT_OUT in answer


def test_a_missing_rotation_hides_the_group_summary_but_keeps_its_messages(tmp_path):
    chats = Chats(tmp_path, temporal_rollups_enabled=False)
    _begin(chats, HERE, "first", "second")
    chats.start("first", **HERE)
    chats.summary("first", "unproven text", chats.say("first", "one", "two", **HERE))
    chats.engine.on_session_end("first", [])
    chats.start("second", **HERE)
    chats.engine._rotation_lineage_unrecorded = {"first"}
    answer = chats.ask("yesterday")
    assert "unproven text" not in json.dumps(answer)
    content = answer["other_chats"][0]["content"]
    assert "user: one" in content and "assistant: two" in content
    assert LEFT_OUT in answer["other_chats_note"]


@pytest.mark.parametrize("place", [DIRECT, HERE], ids=["direct", "group"])
def test_yesterday_keeps_own_messages_after_270_compactions(tmp_path, place):
    chats = Chats(tmp_path, temporal_rollups_enabled=False)
    _begin(chats, place, "part0")
    chats.say("part0", "first question", "first answer", at=NOON - timedelta(hours=1), **place)
    for n in range(1, 271):
        before, after = f"part{n - 1}", f"part{n}"
        _hermes(chats, after, parent=before, model_config=None)
        _bind(chats, after, **place, boundary_reason="compression", old_session_id=before)
    chats.summary("part270", "last summary", chats.say("part270", "one", "two", **place))
    chats.say("part270", "last question", "last answer", at=NOON + timedelta(hours=1), **place)
    chats.engine.on_session_end("part270", [])
    _begin(chats, place, "new", parent="part270", model_config='{"_reset_from":"part270"}')
    answer = json.dumps(chats.ask("yesterday"))
    assert all(word in answer for word in ("first question", "first answer", "last question", "last answer"))
    assert ("last summary" in answer) is (place is DIRECT)
    assert (LEFT_OUT in answer) is (place is HERE)


@pytest.mark.parametrize("place", [DIRECT, HERE], ids=["direct", "group"])
def test_only_a_one_person_chat_counts_blank_summary_sources_for_the_day(tmp_path, place):
    chats = Chats(tmp_path, temporal_rollups_enabled=False)
    _begin(chats, place, "last")
    chats.summary("last", "old summary", chats.say("last", "old question", "old answer", **place))
    chats.engine.on_session_end("last", [])
    _begin(chats, place, "current", parent="last", model_config='{"_reset_from":"last"}')
    chats.say("current", "this week", at=datetime.now(timezone.utc), **place)
    with chats.engine._store.connection as conn:
        conn.execute("UPDATE messages SET conversation_id = '' WHERE session_id = 'last'")
    answer = chats.ask("7d")
    assert "old summary" not in json.dumps(answer)
    assert (LEFT_OUT in answer["other_chats_note"]) is (place is DIRECT)
    assert (answer["coverage"] == "incomplete") is (place is DIRECT)
    day = NOON.date().isoformat()
    assert any(gap["start"] <= day <= gap["end"] for gap in answer["empty_ranges"]) is (place is HERE)


def test_a_task_before_a_summary_does_not_prove_where_the_copy_came_from(tmp_path):
    from tests.test_issue_1286_joined_summary import TASK

    chats = Chats(tmp_path, temporal_rollups_enabled=False)
    chats.engine._store._ensure_identity_anchor_schema()
    _begin(chats, HERE, "first")
    said = chats.say("first", "a word from this room", "raw answer", at=NOON - timedelta(hours=2), **HERE)
    chats.summary("first", "The heron pump was repaired.", said, at=NOON - timedelta(hours=2))
    node, = chats.engine._dag.get_session_nodes("first")
    text = f"{TASK}\nfirst\n\n---\n\n{next(summary_part_renderings(node))}"
    copy, = chats.say("first", text, at=NOON, **HERE)
    chats.engine._store.add_message_relations([[(copy, "generated_unproven", None, None, None)]])
    chats.engine.on_session_end("first", [])
    _begin(chats, HERE, "current", parent="first", model_config='{"_reset_from":"first"}')

    answer = chats.ask("yesterday")
    assert "The heron pump was repaired." not in json.dumps(answer["sections"])
    assert "The heron pump was repaired." in answer["other_chats"][0]["content"]


@pytest.mark.parametrize("switch", [True, False])
def test_a_group_has_no_gap_for_a_day_spent_entirely_elsewhere(tmp_path, switch):
    chats = Chats(tmp_path, temporal_rollups_enabled=False, recent_other_chats=switch)
    computer = dict(key="agent:main:local:dm:moved", platform="cli")
    _begin(chats, computer, "moved")
    chats.summary("moved", "elsewhere", chats.say("moved", "one", "two", **computer))
    _bind(chats, "moved", **HERE)
    chats.say("moved", "group", at=datetime.now(timezone.utc), **HERE)
    chats.engine.on_session_end("moved", [])
    _begin(chats, HERE, "current", parent="moved", model_config='{"_reset_from":"moved"}')
    answer = chats.ask()
    assert LEFT_OUT not in json.dumps(answer) and "other_chats" not in answer.get("incomplete_reasons", [])
    chats.say("current", "this week", at=datetime.now(timezone.utc), **HERE)
    day = NOON.date().isoformat()
    assert any(gap["start"] <= day <= gap["end"] for gap in chats.ask("7d")["empty_ranges"])
