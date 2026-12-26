# ruff: noqa: F811
"""lcm_recent in a messenger and the earlier sessions of the same conversation (issue 3280): made-up stores, the real engine."""

import json
import re
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from hermes_lcm import recent
from hermes_lcm.dag import SummaryNode
from tests.test_recent_other_chats import (  # noqa: F401
    DM, DM_TWO, GROUP, NOON, ONE, TWO, WINDOW, Chats, _never, _place, _sessions, _statements, chats, hermes, slow_clock,
    KINDS, PLATFORMS,
)

HERE = dict(key=GROUP, platform="telegram", sender=ONE)
DIRECT = dict(key=DM, platform="telegram", sender=ONE)
LEFT_OUT = "Something is left out, because it is not certain that all of it was said in this chat."
# What Hermes 364f658202's own code ran for these moves: the statements of its sessions table, recorded while they ran.
MOVES = json.loads((Path(__file__).parent / "fixtures" / "hermes_session_moves_364f658202.json").read_text())


def _hermes(chats, *sessions, app="telegram", parent=None, **more):
    """Rows of sessions that began in `app`. `more` overrides columns of the last one."""
    with sqlite3.connect(chats.path / "state.db") as host:
        for session in sessions:
            row = {"id": session, "parent_session_id": parent, "source": app, "created_source": app,
                   "model_config": json.dumps({"_branched_from": parent} if parent else {}), "started_at": None, "handoff_state": None, **more}
            host.execute("INSERT OR REPLACE INTO sessions VALUES (:id, :parent_session_id, :source, :created_source, :model_config, "
                         ":started_at, :handoff_state)", row)


def _replay(chats, story):
    """Hermes' database as its own code leaves it after this story."""
    with sqlite3.connect(chats.path / "state.db") as host:
        host.execute("DROP TABLE sessions")
        host.execute(MOVES[story]["schema"])
        for sql in MOVES[story]["sql"]:
            host.execute(sql)


def _node(chats, session, text, sources, kind="messages", at=NOON):
    return chats.engine._dag.add_node(SummaryNode(
        session_id=session, summary=text, source_ids=sources, source_type=kind, depth=int(kind == "nodes"), token_count=9, source_token_count=90,
        created_at=at.timestamp(), earliest_at=at.timestamp(), latest_at=at.timestamp() + 60))


# What a chat in a messenger gets.

@pytest.mark.parametrize("viewer", [DIRECT, HERE, _place("api_server"), _place("teams")])
def test_a_new_chat_in_a_messenger_gets_the_earlier_sessions_of_its_conversation(chats, viewer):
    _hermes(chats, "before", app=viewer["platform"])
    ids = chats.say("before", "rawone", "rawtwo", **viewer)
    chats.summary("before", "The heron pump was repaired.", ids)
    chats.say("before", "afterwards we ate", at=NOON + timedelta(hours=1), **viewer)
    chats.start(**viewer)
    answer = chats.ask()
    assert answer["other_chats_note"].startswith("This window also has 1 other chat (3 messages) in this same conversation, newest first in other_chats.")
    assert "This covers this chat only" in answer["other_chats_note"]
    (chat,) = answer["other_chats"]
    assert chat["content"].split("\n")[0] == "The heron pump was repaired." and "afterwards we ate" in chat["content"] and "rawone" not in chat["content"]


def test_the_topics_of_a_direct_chat_do_not_reach_each_other(chats):
    _hermes(chats, "topic")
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
    _hermes(chats, "own", *(f"other{n}" for n in range(len(others))), app=viewer["platform"])
    chats.start(**viewer)
    if own:
        chats.say("own", "ownword", at=NOON - timedelta(hours=2), **viewer)
    periods = ("yesterday", "7d", "month", f"date:{NOON.date()}", f"date:{(NOON - timedelta(days=3)).date()}")
    before = [chats.call(chats.agent(), period) for period in periods]
    for n, other in enumerate(others):
        for days in (0, 1, 3):
            chats.say(f"other{n}", "othersecret", "x" * 3000, at=NOON - timedelta(days=days), **other)
    after = [chats.call(chats.agent(), period) for period in periods]
    window = re.compile(r'"end": "[^"]*"')  # A running day ends now.
    assert [window.sub("", text) for text in after] == [window.sub("", text) for text in before]
    assert all("This covers this chat only" in json.loads(text)["other_chats_note"] for text in after)
    assert not own or "ownword" in after[0]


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
    _hermes(chats, "own", app=viewer["platform"])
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
    _hermes(chats, *(f"own{n}" for n in range(12)))
    for n in range(1 if cut_text else 12):
        chats.say(f"own{n}", f"heronword{n}", *["filler"] * (1 if cut_text else 90), at=NOON - timedelta(minutes=50 * n), **DIRECT)
    chats.start(**DIRECT)
    answer = chats.ask()
    note = answer["other_chats_note"]
    assert "Not everything was looked at" in note and not re.search(r"[0-9]", note) and answer["coverage"] == "incomplete"


# Where a chat began. Hermes overwrites `source` when it moves a chat, for the older parts too; only `created_source` stays.

def test_what_a_real_move_leaves_in_hermes_database():
    """The fixture is what these tests rest on: after a move `source` names the new place for every part."""
    host = sqlite3.connect(":memory:")
    host.execute(MOVES["handoff"]["schema"])
    for sql in MOVES["handoff"]["sql"]:
        host.execute(sql)
    rows = host.execute("SELECT id, source, created_source FROM sessions ORDER BY id").fetchall()
    assert rows == [("fourth", "telegram", "telegram"), ("moved", "telegram", "cli"), ("moved2", "telegram", "cli"), ("third", "telegram", "telegram")]


@pytest.mark.parametrize("known", ["the last part", "both parts"])
def test_a_handover_whose_first_part_lcm_x_never_saw_is_not_shown(chats, known):
    """Command line chats are ignored, or LCM-X came in later: the first turn in the group stores the whole history under its id."""
    _replay(chats, "handoff")
    if known == "both parts":
        chats.say("moved", "PRIVATE words at the computer", at=NOON - timedelta(hours=1), **HERE)
        chats.engine._store.write_metadata_json(["rotation_predecessor_session:moved2"], json.dumps("moved"))
    chats.say("moved2", "PRIVATE words at the computer", "PRIVATE answer", "now in the group", **HERE)
    chats.start("fourth", **HERE)
    _never(chats, "PRIVATE", "now in the group", "\"moved2\"")
    answer, day = chats.ask("7d"), NOON.date().isoformat()
    assert LEFT_OUT in answer["other_chats_note"] and answer["coverage"] == "incomplete"
    assert not any(r["start"] <= day <= r["end"] for r in answer["empty_ranges"])


def test_a_handover_by_the_engine_with_command_line_chats_ignored(tmp_path):
    chats = Chats(tmp_path, temporal_rollups_enabled=False, ignore_session_patterns=["cli:*"])
    engine, history = chats.engine, [{"role": "user", "content": "PRIVATE words at the computer"}, {"role": "assistant", "content": "PRIVATE answer"}]
    _replay(chats, "handoff")

    def bind(session, key, platform):
        engine.on_session_start(session, platform=platform, context_length=200000, hermes_home=str(tmp_path), conversation_id=key)

    def stored():
        return [row[0] for row in engine._store.connection.execute("SELECT content FROM messages WHERE conversation_id = ?", (GROUP,))]

    bind("moved2", "moved2", "cli")
    engine.ingest(history)
    assert engine._store.connection.execute("SELECT count(*) FROM messages").fetchone() == (0,)
    bind("moved2", GROUP, "telegram")
    engine.ingest([*history, {"role": "user", "content": "now in the group"}])
    assert "PRIVATE words at the computer" in stored()  # The first turn there stores all of it as the group's.
    for session in ("third", "fourth"):
        engine.on_session_end(engine.current_session_id, [])
        bind(session, GROUP, "telegram")
        engine.ingest([{"role": "user", "content": f"hello from {session}"}])
        _never(chats, "PRIVATE", "now in the group", periods=("7d",))
        assert LEFT_OUT in chats.ask("7d")["other_chats_note"]
    assert _sessions(chats.ask("7d")) == ["third"]


def test_a_chat_begun_after_the_handover_is_shown(chats):
    _replay(chats, "handoff")
    chats.say("moved2", "PRIVATE words at the computer", at=NOON - timedelta(hours=2), **HERE)
    chats.say("third", "groupword", **HERE)
    chats.start("fourth", **HERE)
    answer = chats.ask()
    assert _sessions(answer) == ["third"] and "groupword" in json.dumps(answer) and LEFT_OUT in answer["other_chats_note"]


def test_a_branch_of_a_chat_that_was_moved_is_not_shown(chats):
    _replay(chats, "branch")
    copies = chats.say("branch", "PRIVATE words at the computer", "PRIVATE answer", "here", **HERE)
    chats.summary("branch", "PRIVATE summary", copies[:2])
    chats.start(**HERE)
    _never(chats, "PRIVATE", "\"branch\"")


@pytest.mark.parametrize("stored", [False, True])
def test_a_branch_of_a_chat_that_was_never_stored_is_not_shown(chats, stored):
    """Hermes says only which app the first chat was held in, not in which conversation."""
    _hermes(chats, "first")
    _hermes(chats, "branch", parent="first")
    if stored:
        chats.say("first", "the first word", **HERE)
    chats.say("branch", "COPIED word", at=NOON + timedelta(hours=1), **HERE)
    chats.start(**HERE)
    answer = chats.ask()
    assert ("COPIED" in json.dumps(answer)) is stored and (LEFT_OUT in answer["other_chats_note"]) is not stored


def test_a_direct_chat_with_its_compaction_and_new_is_shown(chats):
    _replay(chats, "direct")
    chats.engine._store.write_metadata_json(["rotation_predecessor_session:two"], json.dumps("one"))
    for n, session in enumerate(("one", "two", "three")):
        chats.say(session, f"word{n}", at=NOON + timedelta(hours=n), **DIRECT)
    chats.start(**DIRECT)
    answer = chats.ask()
    assert all(f"word{n}" in json.dumps(answer) for n in range(3)) and LEFT_OUT not in answer["other_chats_note"]


@pytest.mark.parametrize("began, viewer, shown", [
    ("telegram", HERE, True), ("cli", HERE, False), ("discord", HERE, False), (None, HERE, False), ("", HERE, False), ("unknown", HERE, False), ("local", HERE, False),
    ("a client's own name", _place("api_server"), True), ("api_server", _place("api_server"), True), ("cli", _place("api_server"), False),
    ("tool", _place("api_server"), False), (None, _place("api_server"), False), ("webui", _place("webui"), True),
])
def test_only_what_hermes_says_began_here_is_shown(chats, began, viewer, shown):
    _hermes(chats, "before", app=viewer["platform"], created_source=began)
    chats.say("before", "earlier words", **viewer)
    chats.start(**viewer)
    answer = chats.ask()
    assert ("earlier words" in json.dumps(answer)) is shown and (LEFT_OUT in answer["other_chats_note"]) is not shown


@pytest.mark.parametrize("database", ["none", "unreadable", "no row", "no column"])
def test_a_beginning_nobody_can_check_is_not_shown(chats, database):
    if database not in ("no row", "no column"):
        (chats.path / "state.db").unlink()
    if database == "unreadable":
        (chats.path / "state.db").write_bytes(b"not a database, " * 64)
    elif database == "no row":
        _hermes(chats, "another")
    elif database == "no column":
        with sqlite3.connect(chats.path / "state.db") as host:
            host.execute("ALTER TABLE sessions DROP COLUMN created_source")
            host.execute("INSERT INTO sessions VALUES ('before', NULL, 'telegram', '{}', NULL, NULL)")
    chats.say("before", "earlier words", **HERE)
    chats.start(**HERE)
    _never(chats, "earlier words")
    assert LEFT_OUT in chats.ask()["other_chats_note"]


# Whether LCM-X was there when it was said. Hermes writes the new place into a chat without a noted beginning at the first turn there.

def _in_one_go(chats, session, *said, after=timedelta(hours=1), **where):
    """The turn stores all of it at its end: what was said before, and the message it answers."""
    ids = chats.say(session, *said, at=NOON, **where)
    with chats.engine._store.connection as conn:
        conn.executemany("UPDATE messages SET timestamp = ?, ingested_at = ? WHERE store_id = ?",
                         [(*[(NOON + after).timestamp() + n / 1000] * 2, store_id) for n, store_id in enumerate(ids)])
    return ids


@pytest.mark.parametrize("news", [1, 2])
@pytest.mark.parametrize("timed", [True, False])
@pytest.mark.parametrize("viewer", [HERE, _place("api_server"), {**HERE, "key": GROUP + ":7"}])
def test_a_finished_history_is_not_shown(chats, viewer, timed, news):
    """An old or an imported chat that is handed over, a direct chat resumed in the group before LCM-X had it, private words at the
    computer while LCM-X ignored that: the first turn here stores all of it as this conversation's."""
    _hermes(chats, "moved", *(f"new{n}" for n in range(news)), app=viewer["platform"])
    ids = _in_one_go(chats, "moved", "PRIVATE words", "PRIVATE answer", "now in here", "good", **viewer)
    if not timed:
        with chats.engine._store.connection as conn:
            conn.execute("UPDATE messages SET observed_at = NULL WHERE store_id < ?", (ids[2],))
    chats.start("moved", **viewer)
    for n in range(news):
        chats.engine.on_session_end(chats.engine.current_session_id, [])
        chats.start(f"new{n}", **viewer)
    _never(chats, "PRIVATE", "now in here", "\"moved\"")
    assert LEFT_OUT in chats.ask()["other_chats_note"]


def test_private_words_of_the_time_between_are_not_shown(chats):
    """The group's chat goes on at the computer, where LCM-X ignores it, and comes back."""
    _hermes(chats, "old")
    chats.say("old", "begun in here", "good", at=NOON - timedelta(hours=5), **HERE)
    _in_one_go(chats, "old", "PRIVATE words", "PRIVATE answer", "back in here", "good", **HERE)
    chats.start(**HERE)
    _never(chats, "PRIVATE")


def test_private_words_said_after_a_branch_was_made_are_not_shown(chats):
    """Only what is older than the branch is a copy."""
    _hermes(chats, "own")
    _hermes(chats, "branch", parent="own", started_at=(NOON - timedelta(hours=1)).timestamp())
    chats.say("own", "ownword", at=NOON - timedelta(hours=2), **HERE)
    _in_one_go(chats, "branch", "PRIVATE words", "PRIVATE answer", "back in here", "good", **HERE)
    chats.start(**HERE)
    _never(chats, "PRIVATE")
    assert "ownword" in json.dumps(chats.ask())


def test_a_history_that_begins_with_the_agents_words_is_not_shown(chats):
    _hermes(chats, "moved")
    _in_one_go(chats, "moved", "PRIVATE summary", "now in here", roles=("assistant", "user"), **HERE)
    chats.start(**HERE)
    _never(chats, "PRIVATE")


def test_a_branch_whose_first_chat_is_named_only_by_its_mark_is_followed(chats):
    _hermes(chats, "moved", created_source="cli")
    _hermes(chats, "branch", parent="moved", parent_session_id=None)
    chats.say("moved", "the last word that LCM-X has of it")
    chats.say("branch", "PRIVATE words", at=NOON + timedelta(hours=1), **HERE)
    chats.start(**HERE)
    _never(chats, "PRIVATE")


def test_a_chat_that_was_handed_over_just_after_its_import_is_not_shown(chats):
    """Hermes gives the messages of a chat from Claude Code the time of the import, so nothing is late."""
    _hermes(chats, "taken", handoff_state="completed")
    chats.say("taken", "PRIVATE words", **HERE)
    chats.start(**HERE)
    _never(chats, "PRIVATE")


@pytest.mark.parametrize("failed", [True, False])
def test_a_message_whose_turn_failed_stays(chats, failed):
    """The provider was away. LCM-X gets the message only with the next turn, which can be hours later."""
    _hermes(chats, "own")
    said = [(NOON + timedelta(minutes=n)).timestamp() for n in (0, 1, 110, 111)]
    _in_one_go(chats, "own", "ownword", "Your request was not processed.", "again", "good", after=timedelta(hours=2), **HERE)
    with sqlite3.connect(chats.path / "state.db") as host, chats.engine._store.connection as conn:
        host.execute("CREATE TABLE messages (id INTEGER PRIMARY KEY, session_id TEXT, role TEXT, timestamp REAL, display_kind TEXT)")
        for role, kind, at in zip(("user", "assistant") * 2, (None, "failed_turn" if failed else None, None, None), said):
            host.execute("INSERT INTO messages (session_id, role, timestamp, display_kind) VALUES ('own', ?, ?, ?)", (role, at, kind))
        conn.executemany("UPDATE messages SET observed_at = ? WHERE store_id = ?", [(at, n + 1) for n, at in enumerate(said)])
    chats.start(**HERE)
    assert ("ownword" in json.dumps(chats.ask())) is failed


@pytest.mark.parametrize("case", ["interrupted", "waiting", "compacted here", "a branch in here"])
def test_what_was_said_here_stays_though_it_was_not_stored_at_once(chats, case):
    _hermes(chats, "own")
    if case == "interrupted":  # The second message stops the first turn; both are stored at the end of the second.
        _in_one_go(chats, "own", "ownword", "wait, one more thing", "good", after=timedelta(minutes=8), roles=("user", "user", "assistant"), **HERE)
    elif case == "waiting":  # It was sent while the computer slept.
        chats.say("own", "ownword", "good", stored=NOON + timedelta(hours=7), **HERE)
        chats.say("own", "good morning", "good", at=NOON + timedelta(hours=8), **HERE)
    else:  # The new session starts with a copy of what the old one kept.
        made = (NOON + timedelta(minutes=50)).timestamp()
        chats.say("own", "ownword", "good", **HERE)
        _hermes(chats, "next", parent="own", started_at=made, model_config="{}" if case == "compacted here" else json.dumps({"_branched_from": "own"}))
        _in_one_go(chats, "next", "ownword", "good", "go on", "good", **HERE)
        with chats.engine._store.connection as conn:
            conn.execute("UPDATE messages SET observed_at = ? WHERE content = 'go on'", (made + 60,))
    chats.start(**HERE)
    answer = chats.ask()
    assert "ownword" in json.dumps(answer["other_chats"]) and LEFT_OUT not in answer["other_chats_note"]


@pytest.mark.parametrize("known", ["in another chat", "never stored"])
def test_a_compaction_that_only_hermes_recorded_is_followed(chats, known):
    """The record failed, the gateway ended before it, or LCM-X came later. The new part is fresh and holds the summary."""
    _hermes(chats, "dm")
    _hermes(chats, "part", parent="dm", model_config="{}", started_at=NOON.timestamp())
    if known == "in another chat":
        chats.say("dm", "PRIVATE words", at=NOON - timedelta(minutes=5), **DIRECT)
    chats.say("part", "PRIVATE summary of before", "good", "go on", "good", **HERE)
    chats.start(**HERE)
    _never(chats, "PRIVATE")
    assert LEFT_OUT in chats.ask()["other_chats_note"]


@pytest.mark.parametrize("known", ["to this engine", "to another engine"])
def test_a_compaction_whose_record_failed_is_a_no(chats, monkeypatch, known):
    _hermes(chats, "part")
    chats.say("part", "PRIVATE summary of before", "good", **HERE)
    if known == "to this engine":
        monkeypatch.setattr(chats.engine, "_rotation_lineage_unrecorded", {"part"}, raising=False)
    else:
        monkeypatch.setattr(recent.identity_anchor, "_ROTATION_LINEAGE_UNRECORDED", {("a store", "part")})
    chats.start(**HERE)
    _never(chats, "PRIVATE")


def test_a_chat_with_very_many_compactions_is_shown(chats):
    names = [f"part{n}" for n in range(300)]
    with sqlite3.connect(chats.path / "state.db") as host:
        host.executemany("INSERT INTO sessions VALUES (?, ?, 'telegram', 'telegram', '{}', NULL, NULL)", zip(names, [None, *names]))
    for name in names:
        chats.engine._store.append(name, {"role": "user", "content": "ownword"}, source="telegram", conversation_id=DM)
    with chats.engine._store.connection as conn:
        conn.execute("UPDATE messages SET timestamp = ? + store_id, ingested_at = ? + store_id, observed_at = ? + store_id", (NOON.timestamp(),) * 3)
    for new, old in zip(names[1:], names):
        chats.engine._store.write_metadata_json([f"rotation_predecessor_session:{new}"], json.dumps(old))
    chats.start(**DIRECT)
    answer = chats.ask()
    assert "ownword" in json.dumps(answer["other_chats"]) and LEFT_OUT not in answer["other_chats_note"]


def test_a_chat_after_new_does_not_hang_on_the_chat_before_it(chats):
    """Hermes names it as the parent of a chat that /new begins, and nothing is taken over."""
    _hermes(chats, "moved", created_source="cli")
    _hermes(chats, "own", parent="moved", model_config=json.dumps({"_reset_from": "moved"}))
    chats.say("moved", "PRIVATE words")
    chats.say("own", "ownword", **HERE)
    chats.start(**HERE)
    assert "ownword" in json.dumps(chats.ask()["other_chats"])


# A text is shown only if every message behind it was said in this conversation.

@pytest.mark.parametrize("before, viewer", [
    (dict(), HERE), (dict(key=DM_TWO, platform="telegram", sender=TWO), HERE), (dict(key=GROUP + "8", platform="telegram"), HERE),
    (dict(key="agent:work:telegram:dm:1001", platform="telegram", sender=ONE), DIRECT),
    (dict(key=GROUP, platform="cli"), HERE),  # `hermes --resume` of the group's session at the computer.
])
def test_a_session_with_words_from_elsewhere_is_not_shown(chats, before, viewer):
    _hermes(chats, "moved")
    chats.say("moved", "PRIVATE words", at=NOON - timedelta(days=30), **before)
    chats.say("moved", "myword", **viewer)
    chats.start(**viewer)
    _never(chats, "PRIVATE", "myword", "\"moved\"")
    assert LEFT_OUT in chats.ask()["other_chats_note"]


@pytest.mark.parametrize("record", ["reowned_session_rows", "session_route_names"])
def test_messages_that_a_compaction_took_over_are_not_shown(chats, record):
    """#1250: their conversation id is the new one now. Only LCM-X's record of the move still tells it."""
    _hermes(chats, "moved")
    chats.say("moved", "PRIVATE words", **HERE)
    chats.engine._store.write_metadata_json([f"{record}:moved"], json.dumps([]))
    chats.start(**HERE)
    _never(chats, "PRIVATE words")


@pytest.mark.parametrize("hops", [1, 40])
def test_a_chat_that_goes_on_from_one_elsewhere_is_not_shown(chats, hops):
    """What a compaction keeps can be stored once more, under the id of the conversation it goes on in."""
    _hermes(chats, *(f"seg{n}" for n in range(hops + 1)))
    chats.say("seg0", "PRIVATE words", at=NOON - timedelta(days=30))
    for n in range(1, hops + 1):
        chats.say(f"seg{n}", "PRIVATE words", "groupword", at=NOON - timedelta(hours=n - hops), **HERE)
        chats.engine._store.write_metadata_json([f"rotation_predecessor_session:seg{n}"], json.dumps(f"seg{n - 1}"))
    chats.start(**HERE)
    _never(chats, "PRIVATE words")


@pytest.mark.parametrize("merged", [False, True])
@pytest.mark.parametrize("before", [dict(), dict(key=DM_TWO, platform="telegram", sender=TWO)])
def test_a_summary_of_words_from_elsewhere_is_not_shown(chats, before, merged):
    _hermes(chats, "before", "after")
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
    _hermes(chats, "before", "after")
    private = chats.say("before", "PRIVATE words", at=NOON - timedelta(days=3))
    _node(chats, "after", "PRIVATE summary", private + chats.say("after", "now in here", **HERE))
    chats.start(**HERE)
    _never(chats, "PRIVATE")
    assert "now in here" in json.dumps(chats.ask())


@pytest.mark.parametrize("ruin", ["DELETE FROM messages WHERE store_id = 1", "DELETE FROM summary_nodes WHERE source_type = 'messages'",
                                  "UPDATE summary_nodes SET source_ids = '[]'", "UPDATE summary_nodes SET source_type = 'other'"])
def test_a_summary_whose_messages_are_gone_is_not_shown(chats, ruin):
    _hermes(chats, "before", "after")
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
    _hermes(chats, "old")
    chats.summary("old", "a plain summary", chats.say("old", "rawone", "rawtwo", **HERE))
    for _ in range(4):
        rollup_builder.run_rollup_maintenance(chats.engine._dag, chats.config, "old")
    chats.start(**HERE)
    assert chats.ask()["other_chats"][0]["content"] == "a plain summary"


@pytest.mark.parametrize("before", ["", "a question first: "])
def test_a_copy_of_a_summary_that_cannot_be_taken_off_is_not_shown(chats, before):
    _hermes(chats, "old")
    copy = "[Recent Summary (d0, node 99)]\nPRIVATE summary" + " and more" * 200 + "\n[Expand for details: node link]\n\nmy words"
    chats.say("old", before + copy, "good", **HERE)
    chats.start(**HERE)
    _never(chats, "PRIVATE summary")
    answer = chats.ask()
    assert "good" in answer["other_chats"][0]["content"] and LEFT_OUT in answer["other_chats_note"]
    assert "load_rest" not in json.dumps(answer)  # It would open the summary.


def test_no_call_is_named_for_a_chat_of_which_nothing_can_be_shown(chats):
    _hermes(chats, "old")
    chats.say("old", "[Recent Summary (d0, node 99)]\nPRIVATE summary\n[Expand for details: node link]\n\nmy words", **HERE)
    chats.start(**HERE)
    answer = chats.ask()
    assert "load_rest" not in json.dumps(answer) and LEFT_OUT in answer["other_chats_note"]


# The running chat's own part.

def _handover(chats):
    """A chat at the computer with a summary, handed over into the group; after each /new there one more chat."""
    _replay(chats, "handoff")
    engine, home = chats.engine, str(chats.path)

    def bind(session, key=GROUP, platform="telegram", **more):
        engine.on_session_start(session, platform=platform, context_length=200000, hermes_home=home, conversation_id=key, **more)

    bind("moved", "moved", "cli")
    chats.summary("moved", "PRIVATE summary of the time at the computer", chats.say("moved", "PRIVATE words", "PRIVATE answer"))
    bind("moved")
    chats.say("moved", "now in the group", at=NOON + timedelta(hours=1), **HERE)
    yield "moved"
    bind("moved2", boundary_reason="compression", old_session_id="moved")
    yield "compacted"
    for session in ("third", "fourth"):
        engine.on_session_end(engine.current_session_id, [])
        bind(session)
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
    monkeypatch.setattr(recent, "_parents_from_here", cut)
    answer = chats.ask()
    assert "PRIVATE" not in json.dumps(answer) and LEFT_OUT in answer["other_chats_note"]


def test_a_chat_after_new_keeps_the_last_session_of_its_place(tmp_path):
    chats = Chats(tmp_path, temporal_rollups_enabled=False)
    _hermes(chats, "first", "second")
    chats.start("first", **HERE)
    chats.summary("first", "The heron pump was repaired.", chats.say("first", "one", "two", **HERE))
    chats.engine.on_session_end("first", [])
    chats.start("second", **HERE)
    answer = chats.ask()
    assert "repaired" in json.dumps(answer["sections"]) and answer["other_chats"][0]["in_sections"] is True and LEFT_OUT not in answer["other_chats_note"]


@pytest.mark.parametrize("text", ["a summary", "a stored copy"])
def test_the_last_finished_session_shows_no_text_from_elsewhere(tmp_path, text):
    chats = Chats(tmp_path, temporal_rollups_enabled=False)
    _hermes(chats, "dm", "first", "second")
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


def test_the_running_chat_keeps_a_summary_of_words_from_elsewhere(tmp_path):
    """Hermes has loaded it there anyway."""
    chats = Chats(tmp_path, temporal_rollups_enabled=False)
    _hermes(chats, "dm", "first", "second")
    chats.start("first", **HERE)
    chats.summary("first", "The heron pump was repaired.", chats.say("first", "one", "two", **HERE))
    chats.engine.on_session_end("first", [])
    chats.start("second", **HERE)
    _node(chats, "second", "a summary the chat came with", chats.say("dm", "words", "answer", **DIRECT))
    shown = json.dumps(chats.ask()["sections"])
    assert "a summary the chat came with" in shown and "repaired" in shown


def test_the_switch_brings_back_the_answer_of_before(tmp_path):
    chats = Chats(tmp_path, temporal_rollups_enabled=False, recent_other_chats=False)
    seen = {step: chats.ask() for step in _handover(chats)}
    assert "PRIVATE summary" in json.dumps(seen["third"]) and not any("other_chats_note" in answer for answer in seen.values())
