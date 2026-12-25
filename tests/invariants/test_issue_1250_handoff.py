"""#1250: a chat moved with ``/handoff`` keeps its session id under a new conversation id, and compacts on (I1, I2, I5)."""

import json
from pathlib import Path
import sqlite3

import pytest

from hermes_lcm import engine as engine_module, message_patterns
from hermes_lcm.aux_session import _DELEGATE_SOURCE
from hermes_lcm.dag import SummaryNode
from hermes_lcm.db_bootstrap import session_route_names
from tests.engine_helpers import _FakeTimeoutRegexEngine
from tests.invariants.test_issue_1250_publication_reown import (
    EARLY, LATER, SESSION, _coverage, _digests, _owners, _rows,
    open_engine,  # noqa: F401
)

DESKTOP = f"agent:main:local:dm:{SESSION}"
DETACHED = f"agent:main:detached:{SESSION}"
TELEGRAM = "agent:main:telegram:dm:777001"
OTHER = "agent:main:telegram:dm:999002"

pytestmark = pytest.mark.issue(1250)


def hermes_rows(engine, *rows):
    """Hermes' own session rows: (id, session_key, parent_session_id[, model_config])."""
    with sqlite3.connect(Path(engine._db_path).parent / "state.db") as host:
        host.execute("CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, session_key TEXT, parent_session_id TEXT, "
                     "source TEXT, model_config TEXT, end_reason TEXT)")
        host.executemany("INSERT OR REPLACE INTO sessions(id, session_key, parent_session_id, model_config) VALUES (?, ?, ?, ?)",
                         [(*row, None)[:4] for row in rows])
    host.close()


def bind(engine, conversation, session=SESSION):
    engine.on_session_start(session, platform="desktop", conversation_id=conversation, context_length=200_000)


@pytest.fixture
def calls(open_engine, monkeypatch):  # noqa: F811
    made = []
    monkeypatch.setattr(engine_module, "summarize_with_escalation", lambda **_: (made.append(1), ("Cobalt summary.", 1))[1])
    return made


def moved_chat(open_engine, *, before=DESKTOP, now=TELEGRAM, hermes=((SESSION, TELEGRAM, None),), session=SESSION):  # noqa: F811
    """EARLY is stored under one conversation id, then another agent of the same store goes on under the next."""
    first = open_engine()
    hermes_rows(first, (session, before, None))
    bind(first, before, session)
    first.ingest(list(EARLY))
    if hermes is None:
        (Path(first._db_path).parent / "state.db").unlink()
    else:
        hermes_rows(first, *hermes)
    engine = open_engine()
    bind(engine, now, session)
    engine.ingest(EARLY + LATER)
    return engine


def assert_compacts(engine, calls, now, session=SESSION):
    before = engine._store.get_session_messages(session)
    engine.compress(EARLY + LATER)
    after = engine._store.get_session_messages(session)
    assert engine.last_compression_status == "compacted"
    assert len(calls) == len([n for n in engine._dag.get_session_nodes(session) if n.source_type == "messages"]) > 0
    assert _digests(after) == _digests(before) == _digests(EARLY + LATER)
    covered = {sid for node in engine._dag.get_session_nodes(session) for sid in node.source_ids}
    assert {row["store_id"] for row in before[:len(EARLY)]} <= covered
    assert {row["conversation_id"] for row in after} == {now}


def assert_refused(engine):
    before = _rows(engine)
    engine.compress(EARLY + LATER)
    assert engine.last_compression_status == "error"
    assert _rows(engine) == before
    assert not _coverage(engine)
    assert session_route_names(engine._store.connection, engine._conversation_id, SESSION) == []


def test_moved_chat_compacts_and_keeps_every_message(open_engine, calls):  # noqa: F811
    assert_compacts(moved_chat(open_engine), calls, TELEGRAM)


def test_moved_chat_goes_on_compacting(open_engine, calls):  # noqa: F811
    engine = moved_chat(open_engine)
    host = list(engine.compress(EARLY + LATER))
    expected = _digests(EARLY + LATER)
    for index in range(3):
        turn = [{"role": "assistant", "content": f"Telegram reply {index}."}, {"role": "user", "content": f"Telegram question {index}."}]
        host += turn
        expected += _digests(turn)
        host = list(engine.compress(host))
        assert engine.last_compression_status == "compacted"
        assert _digests(_rows(engine)) == expected


def test_chat_that_compacted_before_the_move(open_engine, calls):  # noqa: F811
    early = [dict(row, timestamp=100.0 + i, message_uid=f"early-{i}") for i, row in enumerate(EARLY)]
    later = [dict(row, timestamp=200.0 + i, message_uid=f"later-{i}") for i, row in enumerate(LATER)]
    first = open_engine()
    hermes_rows(first, (SESSION, DESKTOP, None))
    bind(first, DESKTOP)
    first.ingest(list(early))
    host = list(first.compress(list(early)))
    assert first.last_compression_status == "compacted"
    hermes_rows(first, (SESSION, TELEGRAM, None))
    engine = open_engine()
    bind(engine, TELEGRAM)
    engine.compress(host + later)
    assert engine.last_compression_status == "compacted"
    assert _digests(_rows(engine)) == _digests(EARLY + LATER)
    sources = [sid for node in engine._dag.get_session_nodes(SESSION) if node.source_type == "messages" for sid in node.source_ids]
    assert len(sources) == len(set(sources))


def talk(*texts, start=0):
    """Hermes gives every message an id and only the person's messages a time."""
    rows = [{"role": "user" if i % 2 == 0 else "assistant", "content": text, "message_uid": f"m{i}"} for i, text in enumerate(texts, start)]
    return [dict(row, timestamp=100.0 + i) if row["role"] == "user" else row for i, row in enumerate(rows, start)]


@pytest.mark.parametrize("cut", [False, True], ids=["ended", "never-ended"])
@pytest.mark.parametrize("whole_list", [False, True], ids=["kept-list", "whole-list"])
@pytest.mark.parametrize("start", [[DESKTOP], [None, DESKTOP]], ids=["desktop", "terminal"])
def test_position_of_the_last_compaction_moves_with_the_chat(open_engine, calls, start, whole_list, cut):  # noqa: F811
    """The first kept message says the same as a summarised one, or Hermes sends the summarised messages again.

    Without the position a leaf takes the old row for the kept message, and the paid summary is refused. A terminal
    chat has no key; Desktop goes on under its own. After a crash the old route names the next chat, not this one."""
    sent, host = talk("Is the backup on?", "Done.", "And the logs?", "Rotated weekly.", "Is the cache on?"), []
    routes = [*start, TELEGRAM, DETACHED, TELEGRAM]  # Desktop opens the chat again; Hermes' own row stays with Telegram
    for number, route in enumerate(routes):
        engine = open_engine()
        hermes_rows(engine, (SESSION, None if route is None else TELEGRAM if TELEGRAM in routes[:number + 1] else DESKTOP, None))
        bind(engine, route)
        turn = talk(*(("Done.",) if number == 0 else (f"And number {number}?", "Done.", "Is that all?", "Done.")),
                    start=len(sent))
        host = (list(sent) if whole_list or number == 0 else host) + turn
        sent += turn
        host = list(engine.compress(host))
        assert engine.last_compression_status == "compacted"
        assert [row["content"] for row in host[1:]] == ["Done."]
        assert _digests(_rows(engine)) == _digests(sent)
        if cut:
            bind(open_engine(), route, "the-next-chat")
    sources = [sid for node in engine._dag.get_session_nodes(SESSION) if node.source_type == "messages" for sid in node.source_ids]
    assert sorted(sources) == list(range(1, len(sent)))  # every message but the kept one, each once
    assert len(calls) == len(routes)


@pytest.mark.parametrize("ended", [True, False], ids=["ended", "never-ended"])
@pytest.mark.parametrize("whole_list", [False, True], ids=["kept-list", "whole-list"])
def test_a_chat_goes_on_after_new_and_back(open_engine, calls, whole_list, ended):  # noqa: F811
    """``/new`` and then ``/resume`` in one messaging chat: a gateway ends the old session, without a reset."""
    sent = talk("Is the backup on?", "Done.", "And the logs?", "Rotated weekly.", "Is the cache on?", "Done.")
    engine = open_engine()
    bind(engine, TELEGRAM)
    host = list(engine.compress(list(sent)))
    if ended:
        engine.on_session_end(SESSION, [dict(row) for row in host])
    between = open_engine()
    bind(between, TELEGRAM, "the-next-chat")
    between.ingest(talk("Is the backup on?", "Done."))
    between.on_session_end("the-next-chat", talk("Is the backup on?", "Done."))
    engine = open_engine()
    bind(engine, TELEGRAM)
    turn = talk("And number 6?", "Done.", "Is that all?", "Done.", start=len(sent))
    engine.compress((list(sent) if whole_list else host) + turn)
    assert engine.last_compression_status == "compacted"
    assert _digests(_rows(engine)) == _digests(sent + turn)
    sources = [sid for node in engine._dag.get_session_nodes(SESSION) for sid in node.source_ids]
    texts = {row["store_id"]: row["content"] for row in engine._store.get_session_messages(SESSION)}
    assert len(sources) == len(set(sources)) and [texts[sid] for sid in sorted(sources)] == [
        row["content"] for row in (sent + turn)[:-1]]
    assert len(calls) == 2


def test_a_reset_that_keeps_the_summaries_keeps_the_position(open_engine, calls):  # noqa: F811
    """#2048: with retention -1 a reset deletes no summary, and the session comes back behind them."""
    sent = talk("Is the backup on?", "Done.", "And the logs?", "Rotated weekly.", "Is the cache on?", "Done.")
    engine = open_engine(new_session_retain_depth=-1)
    bind(engine, TELEGRAM)
    host = list(engine.compress(list(sent)))
    engine.on_session_end(SESSION, [dict(row) for row in host])
    engine.on_session_reset()
    engine = open_engine(new_session_retain_depth=-1)
    bind(engine, TELEGRAM)
    engine.compress(sent + talk("And number 6?", "Done.", start=len(sent)))
    assert engine.last_compression_status == "compacted"
    assert [node.source_ids for node in engine._dag.get_session_nodes(SESSION)] == [[1, 2, 3, 4, 5], [6, 7]]


@pytest.mark.parametrize("left_out", ["ignored", "system"])
def test_a_message_left_out_on_purpose_does_not_hold_the_position(open_engine, calls, monkeypatch, left_out):  # noqa: F811
    """The answer to an ignored message and the system message are in no summary, and wait for none after ``/new`` and back."""
    if message_patterns._regex_engine is None:
        monkeypatch.setattr(message_patterns, "_regex_engine", _FakeTimeoutRegexEngine)
    settings = {"ignore_message_patterns": ["^HEARTBEAT"]} if left_out == "ignored" else {}
    sent = talk("Is the backup on?", "Done.", "HEARTBEAT", "Alive.", "And the logs?", "Rotated weekly.")
    if left_out == "system":
        sent = [{"role": "system", "content": "You are Hermes."}, *sent[:2], *sent[4:]]
    engine = open_engine(**settings)
    bind(engine, TELEGRAM)
    engine.compress(list(sent))
    bind(open_engine(**settings), TELEGRAM, "the-next-chat")
    for number in (6, 8):
        engine = open_engine(**settings)
        bind(engine, TELEGRAM)
        sent += talk(f"And number {number}?", "Done.", start=number)
        engine.compress(list(sent))
        assert engine.last_compression_status == "compacted"
    texts = {row["store_id"]: row["content"] for row in engine._store.get_session_messages(SESSION)}
    sources = [sid for node in engine._dag.get_session_nodes(SESSION) for sid in node.source_ids]
    assert [texts[sid] for sid in sources] == [
        "Is the backup on?", "Done.", "And the logs?", "Rotated weekly.", "And number 6?", "Done.", "And number 8?"]
    assert len(calls) == 3


def test_a_summary_that_covers_no_message_does_not_reset_the_position(open_engine, calls, monkeypatch):  # noqa: F811
    """A leaf whose messages were all left out on purpose has no sources. The one before it says where the chat goes on."""
    if message_patterns._regex_engine is None:
        monkeypatch.setattr(message_patterns, "_regex_engine", _FakeTimeoutRegexEngine)
    settings = {"ignore_message_patterns": ["^HEARTBEAT"]}
    sent = talk("Is the backup on?", "Done.", "And the logs?")
    engine = open_engine(**settings)
    bind(engine, TELEGRAM)
    host = list(engine.compress(list(sent)))
    turn = talk("Rotated weekly.", start=3) + talk("HEARTBEAT", "Alive.", "Is the cache on?", start=4)
    host = list(engine.compress(host + turn[:2]))
    host = list(engine.compress(host + turn[2:]))
    covered = [node.source_ids for node in engine._dag.get_session_nodes(SESSION)]
    assert covered[-1] == [] and any(covered)
    bind(open_engine(**settings), TELEGRAM, "the-next-chat")
    engine = open_engine(**settings)
    bind(engine, TELEGRAM)
    assert engine._lifecycle.get_by_conversation(TELEGRAM).current_frontier_store_id == max(map(max, filter(None, covered)))
    engine.compress(sent + turn + talk("Yes.", "And number 8?", start=7))
    assert engine.last_compression_status == "compacted"
    sources = [sid for node in engine._dag.get_session_nodes(SESSION) for sid in node.source_ids]
    assert len(sources) == len(set(sources))


@pytest.mark.parametrize("waiting", ["person", "sub-agent", None])
@pytest.mark.parametrize("compacted", [False, True], ids=["never-compacted", "compacted-before"])
def test_position_stays_below_a_message_that_is_in_no_summary(open_engine, calls, compacted, waiting):  # noqa: F811
    """Two windows wrote into one session: the gateway keeps its own last message, not yet summarised, in reach."""
    gateway, window = open_engine(), open_engine()
    bind(gateway, DESKTOP)
    own = [gateway._store.append(SESSION, dict(row), conversation_id=DESKTOP) for row in EARLY] if compacted else []
    if own:
        gateway._dag.add_node(SummaryNode(session_id=SESSION, depth=0, summary="Cobalt summary.", source_ids=own, source_type="messages"))
    if waiting:
        gateway._store.append(SESSION, dict(EARLY[0]), conversation_id=DESKTOP, source=_DELEGATE_SOURCE if waiting == "sub-agent" else "")
    window.on_session_start(SESSION, conversation_id=SESSION, platform="gui", context_length=200_000)
    late = [window._store.append(SESSION, dict(row), conversation_id=SESSION) for row in LATER]
    window._dag.add_node(SummaryNode(session_id=SESSION, depth=0, summary="Cobalt summary.", source_ids=late, source_type="messages"))
    again = open_engine()
    bind(again, DESKTOP)
    assert again._lifecycle.get_by_conversation(DESKTOP).current_frontier_store_id == (0 if waiting == "person" else max(late))


def test_a_moved_chat_keeps_an_unsummarised_message_from_an_earlier_window(open_engine, calls):  # noqa: F811
    desktop, window = open_engine(), open_engine()
    hermes_rows(desktop, (SESSION, DESKTOP, None))
    bind(desktop, DESKTOP)
    waiting, = talk("Is the backup on?")
    waiting_id = desktop._store.append(SESSION, waiting, conversation_id=DESKTOP)
    window.on_session_start(SESSION, conversation_id=SESSION, platform="gui", context_length=200_000)
    late = [window._store.append(SESSION, dict(row), conversation_id=SESSION) for row in LATER]
    window._dag.add_node(SummaryNode(session_id=SESSION, depth=0, summary="Cobalt summary.", source_ids=late, source_type="messages"))

    hermes_rows(desktop, (SESSION, TELEGRAM, None))
    moved = open_engine()
    moved.on_session_start(SESSION, conversation_id=TELEGRAM, platform="telegram", context_length=200_000)
    assert session_route_names(moved._store.connection, TELEGRAM, SESSION) == [DESKTOP]
    assert moved._lifecycle.get_by_conversation(TELEGRAM).current_frontier_store_id < waiting_id

    moved.compress([waiting, *talk("Yes.", "And the logs?", start=1)])
    assert moved.last_compression_status == "compacted"
    sources = [sid for node in moved._dag.get_session_nodes(SESSION) if node.source_type == "messages" for sid in node.source_ids]
    assert sources.count(waiting_id) == 1


def test_an_unreadable_summary_does_not_stop_a_chat_from_starting(open_engine, calls, caplog):  # noqa: F811
    engine = open_engine()
    bind(engine, TELEGRAM)
    engine.compress(list(EARLY))
    engine._dag.connection.execute("UPDATE summary_nodes SET source_ids = '[1, 2'")
    engine._dag.connection.commit()
    bind(open_engine(), TELEGRAM, "the-next-chat")
    engine = open_engine()
    bind(engine, TELEGRAM)
    assert engine.current_session_id == SESSION and "is summarised" in caplog.text
    assert engine._lifecycle.get_by_conversation(TELEGRAM).current_frontier_store_id == 0


def test_a_summary_of_another_conversation_moves_no_position(open_engine):  # noqa: F811
    """Without proof the summaries that a session has under another conversation say nothing about this one."""
    first = open_engine()
    bind(first, OTHER)
    first.ingest(list(EARLY))
    second = open_engine()
    bind(second, TELEGRAM)
    second.ingest(EARLY + LATER)
    own = [sid for sid, owner in _owners(second).items() if owner == TELEGRAM]
    second._dag.add_node(SummaryNode(session_id=SESSION, depth=0, summary="Cobalt summary.", source_ids=own, source_type="messages"))
    back = open_engine()
    bind(back, OTHER)
    assert own and back._lifecycle.get_by_conversation(OTHER).current_frontier_store_id == 0
    unknown = open_engine()
    bind(unknown, "agent:main:discord:dm:5")  # it has no message in this session
    assert unknown._lifecycle.get_by_conversation("agent:main:discord:dm:5").current_frontier_store_id == 0
    again = open_engine()
    bind(again, TELEGRAM)
    assert again._lifecycle.get_by_conversation(TELEGRAM).current_frontier_store_id == max(own)


def test_moved_rows_stay_with_their_owner_without_the_identity_anchor(open_engine, calls, monkeypatch):  # noqa: F811
    monkeypatch.setenv("LCM_IDENTITY_ANCHOR", "false")
    assert_refused(moved_chat(open_engine))


def test_a_chat_starts_at_zero_after_new_and_back_without_the_identity_anchor(open_engine, calls, monkeypatch):  # noqa: F811
    monkeypatch.setenv("LCM_IDENTITY_ANCHOR", "false")
    engine = open_engine()
    bind(engine, TELEGRAM)
    engine.compress(list(EARLY))
    assert engine._lifecycle.get_by_conversation(TELEGRAM).current_frontier_store_id > 0
    bind(open_engine(), TELEGRAM, "the-next-chat")
    engine = open_engine()
    bind(engine, TELEGRAM)
    assert engine._lifecycle.get_by_conversation(TELEGRAM).current_frontier_store_id == 0


def test_a_summary_from_before_the_move_is_known_as_this_chats_own(open_engine, calls):  # noqa: F811
    """#3248's rule for a summary head without its emission record follows the owners a leaf may take over."""
    first = open_engine()
    hermes_rows(first, (SESSION, DESKTOP, None))
    bind(first, DESKTOP)
    first.ingest(list(EARLY))
    first.compress(list(EARLY))
    node, = first._dag.get_session_nodes(SESSION)
    hermes_rows(first, (SESSION, TELEGRAM, None))
    engine = open_engine()
    bind(engine, TELEGRAM)
    asked = dict(conversation_id=TELEGRAM, session_id=SESSION)
    assert _owners(engine)[node.source_ids[0]] == DESKTOP
    assert engine._dag.coverage_end([node.node_id], **asked) == max(node.source_ids)
    engine._store.connection.execute("UPDATE messages SET conversation_id = ? WHERE store_id = ?", (OTHER, node.source_ids[0]))
    engine._store.connection.commit()
    assert engine._dag.coverage_end([node.node_id], **asked) is None


@pytest.mark.parametrize("uid, copies", [("tail-1", 1), ("typed-again", 2), (None, 2)])
def test_answer_after_the_last_compaction_is_known_by_its_id(open_engine, calls, uid, copies):  # noqa: F811
    """Hermes gives an answer no time of its own: text and order alone do not prove the same occurrence."""
    early = [dict(row, timestamp=100.0 + i, message_uid=f"early-{i}") for i, row in enumerate(EARLY)]
    turn = [{"role": "user", "content": "One more thing.", "timestamp": 200.0, "message_uid": "tail-0"},
            {"role": "assistant", "content": "Done.", "message_uid": "tail-1"}]
    first = open_engine()
    hermes_rows(first, (SESSION, DESKTOP, None))
    bind(first, DESKTOP)
    first.ingest(list(early))
    host = list(first.compress(list(early)))
    assert first.last_compression_status == "compacted"
    first.ingest(host + turn)
    hermes_rows(first, (SESSION, TELEGRAM, None))
    engine = open_engine()
    bind(engine, TELEGRAM)
    moved = [turn[0], {key: value for key, value in dict(turn[1], message_uid=uid).items() if value}]
    engine.ingest(host + moved + [{"role": "user", "content": "Now from the phone.", "timestamp": 300.0, "message_uid": "tail-2"}])
    texts = [row["content"] for row in _rows(engine)]
    assert texts.count("Done.") == copies
    assert texts.count("One more thing.") == texts.count("Now from the phone.") == 1


def long_talk(start, count, ignored=(), ids=True, size=1):
    """The even messages are the person's and carry a time. Hermes before 1.0.3 gives no message ids."""
    rows = talk(*("HEARTBEAT" if i in ignored else f"Message {i} about cobalt." + " More." * size for i in range(start, start + count)),
                start=start)
    return rows if ids else [{key: value for key, value in row.items() if key != "message_uid"} for row in rows]


def chat_moved_after_a_compaction(open_engine, monkeypatch, *, leaf, later=0, ignored=(), ids=True, **patterns):  # noqa: F811
    """80 messages compacted in Desktop, ``later`` more behind that, then ``/handoff``. Gives the settings and the lists."""
    if message_patterns._regex_engine is None:
        monkeypatch.setattr(message_patterns, "_regex_engine", _FakeTimeoutRegexEngine)
    settings = dict(fresh_tail_count=16, leaf_chunk_tokens=leaf)
    made = dict(ignored=ignored, ids=ids, size=1 if leaf == 1 else 300)
    first = open_engine(**settings, ignore_message_patterns=patterns.get("before", ["^HEARTBEAT"]))
    hermes_rows(first, (SESSION, DESKTOP, None))
    bind(first, DESKTOP)
    sent = long_talk(0, 80, **made)
    host = list(first.compress(list(sent)))
    assert first.last_compression_status == "compacted" and len(host) <= 18
    if later:
        more = long_talk(len(sent), later, **made)
        sent, host = sent + more, host + more
        first.ingest(list(host))
    hermes_rows(first, (SESSION, TELEGRAM, None))
    engine = open_engine(**settings, ignore_message_patterns=patterns.get("now", ["^HEARTBEAT"]))
    bind(engine, TELEGRAM)
    return engine, sent, host, made


def goes_on(engine, sent, host, made, turns=30):
    """Every turn asks for a compaction, and nobody tells the end of a turn, as after an interrupted one. Gives the view sizes."""
    sizes = []
    for _ in range(turns):
        turn = long_talk(len(sent), 2, **made)
        sent, host = sent + turn, host + turn
        engine.ingest(list(host))
        host = list(engine.compress(list(host)))
        assert engine._no_progress_hold is None
        sizes.append(len(host))
    texts = [row["content"] for row in _rows(engine)]
    assert {row["content"] for row in sent} - {"HEARTBEAT"} <= set(texts)
    # A leaf holds the oldest messages: what the view does not show is in a summary, and nothing is covered twice.
    sources = [sid for node in engine._dag.get_session_nodes(SESSION) for sid in node.source_ids]
    covered = {row["content"] for row in _rows(engine) if row["store_id"] in sources}
    shown = "\n".join(row["content"] for row in host)  # a kept message can stand behind the summary, in one row
    left_out = {sent[i + 1]["content"] for i, row in enumerate(sent[:-1]) if row["content"] == "HEARTBEAT" and i % 2 == 0}
    assert not [text for row in sent if (text := row["content"]) not in covered | left_out | {"HEARTBEAT"} and text not in shown]
    assert len(sources) == len(set(sources))
    return sizes, texts


@pytest.mark.parametrize("leaf", [1, 4000])
@pytest.mark.parametrize("ignored, later", [((70,), 0), ((71,), 0), ((82,), 6), ((64,), 0), ((64, 70, 82, 83), 6)],
                         ids=["kept-question", "kept-answer", "after-the-last-compaction", "behind-the-summary", "all"])
def test_an_ignored_message_does_not_hide_the_kept_ones_after_a_move(open_engine, calls, monkeypatch, ignored, later, leaf):  # noqa: F811
    """An ignored message has no stored row. The kept messages next to it are the ones stored before the move."""
    engine, sent, host, made = chat_moved_after_a_compaction(open_engine, monkeypatch, leaf=leaf, later=later, ignored=ignored)
    before = [row["store_id"] for row in _rows(engine)]
    engine.ingest(list(host))
    assert [row["store_id"] for row in _rows(engine)] == before
    sizes, texts = goes_on(engine, sent, host, made)
    assert len(texts) == len(set(texts)) == len(sent) + 60 - len(ignored)
    assert max(sizes) <= (18 if leaf == 1 else 32)


@pytest.mark.parametrize("before, now, ignored", [
    ([], ["^HEARTBEAT"], (82,)), ([], ["^HEARTBEAT"], (70,)), (["^HEARTBEAT"], ["^HEARTBEAT", "Cobalt"], ()),
], ids=["ignored-since-the-move", "kept-and-ignored-since-the-move", "the-summary-says-the-ignored-word"])
def test_only_a_message_without_a_row_is_passed_over(open_engine, calls, monkeypatch, before, now, ignored):  # noqa: F811
    """A message stored before its pattern was set has a row, and so has the message that stands behind our summary."""
    engine, sent, host, made = chat_moved_after_a_compaction(
        open_engine, monkeypatch, leaf=1, later=6, ignored=ignored, before=before, now=now)
    rows = [row["store_id"] for row in _rows(engine)]
    assert len(rows) == len(sent) and sent[64]["content"] in host[0]["content"] != sent[64]["content"]
    engine.ingest(list(host))
    assert [row["store_id"] for row in _rows(engine)] == rows


def test_a_message_that_was_never_stored_is_not_passed_over(open_engine, calls, monkeypatch):  # noqa: F811
    """Only an ignored message may stand in the list without a row. Every other one is new, wherever it stands."""
    engine, sent, host, made = chat_moved_after_a_compaction(open_engine, monkeypatch, leaf=1, later=6, ignored=(70, 82))
    engine.ingest([*host[:-2], {"role": "user", "content": "Never seen before.", "timestamp": 184.5}, *host[-2:]])
    assert "Never seen before." in {row["content"] for row in _rows(engine)}


def test_a_summary_with_a_message_of_unknown_row_proves_nothing(open_engine, calls, monkeypatch):  # noqa: F811
    """The message behind the summary counts without a row only if it is ignored."""
    engine, sent, host, made = chat_moved_after_a_compaction(open_engine, monkeypatch, leaf=1)
    (key, value), = engine._store.connection.execute(
        "SELECT key, value FROM metadata WHERE key LIKE '%compaction_commit_proof%'").fetchall()
    proof = json.loads(value)
    assert [item["retained_source"].pop("store_id") for item in proof["emissions"]] == [65]
    engine._store.connection.execute("UPDATE metadata SET value = ? WHERE key = ?", (json.dumps(proof), key))
    engine._store.connection.commit()
    before = len(_rows(engine))
    engine.ingest(list(host))
    assert len(_rows(engine)) > before


def test_a_chat_that_never_moved_asks_nothing_about_ignored_messages(open_engine, calls, monkeypatch):  # noqa: F811
    asked = []
    monkeypatch.setattr(engine_module.LCMEngine, "_is_ignored_without_row", lambda *_: asked.append(1))
    engine, sent, host, made = chat_moved_after_a_compaction(open_engine, monkeypatch, leaf=1, later=6, ignored=(70, 82))
    engine.shutdown()
    engine = open_engine(fresh_tail_count=16, leaf_chunk_tokens=1, ignore_message_patterns=["^HEARTBEAT"])
    hermes_rows(engine, (SESSION, DESKTOP, None))
    bind(engine, DESKTOP)
    engine.ingest(list(host))
    assert not asked


@pytest.mark.parametrize("now", [TELEGRAM, DESKTOP], ids=["moved", "stayed"])
def test_a_moved_chat_pays_for_no_more_summaries_than_one_that_stayed(open_engine, calls, now):  # noqa: F811
    """The pass goes on after a leaf of copies only. A leaf that shortens the view ends it, as before."""
    engine = open_engine(fresh_tail_count=16, leaf_chunk_tokens=4000, dynamic_leaf_chunk_enabled=True, dynamic_leaf_chunk_max=4000)
    hermes_rows(engine, (SESSION, DESKTOP, None))
    bind(engine, DESKTOP)
    host = long_talk(0, 80, size=300)
    engine.ingest(list(host))
    hermes_rows(engine, (SESSION, now, None))
    bind(engine, now)
    host = engine.compress([*host, *long_talk(80, 2, size=300)])
    assert engine.last_compression_status == "compacted" and len(calls) == 1 and len(host) > 40


@pytest.mark.parametrize("leaf", [1, 4000])
def test_answers_without_an_id_do_not_stop_a_moved_chat(open_engine, calls, monkeypatch, leaf):  # noqa: F811
    """Without ids an answer behind the last compaction is stored again. The copies wait between the messages of the view."""
    engine, sent, host, made = chat_moved_after_a_compaction(open_engine, monkeypatch, leaf=leaf, later=4, ids=False)
    sizes, texts = goes_on(engine, sent, host, made)
    assert len(texts) == len(set(texts)) + 3
    assert max(sizes) <= (18 if leaf == 1 else 32)


@pytest.mark.parametrize("leaf", [1, 4000])
def test_a_moved_chat_that_holds_its_kept_messages_twice_goes_on(open_engine, calls, monkeypatch, leaf):  # noqa: F811
    """An earlier version stored them again. A leaf of the older rows alone makes no room, so the pass takes the next one."""
    engine, sent, host, made = chat_moved_after_a_compaction(open_engine, monkeypatch, leaf=leaf)
    with monkeypatch.context() as earlier:
        earlier.setattr(type(engine), "_cursor_from_provisional_rebind", lambda *_, **__: None)
        engine.ingest(list(host))
    assert len(_rows(engine)) >= len(sent) + 15
    sizes, _ = goes_on(engine, sent, host, made)
    assert max(sizes) <= (18 if leaf == 1 else 32)


@pytest.mark.parametrize("before, now", [(TELEGRAM, DETACHED), (DETACHED, TELEGRAM), (DESKTOP, DETACHED)],
                         ids=["telegram-went-on", "resumed-in-telegram", "desktop-after-the-move"])
def test_chat_that_its_messaging_chat_left(open_engine, calls, before, now):  # noqa: F811
    assert_compacts(moved_chat(open_engine, before=before, now=now), calls, now)


@pytest.mark.parametrize("mark, compacts", [("_reset_from", True), ("_branched_from", False), ("_delegate_from", False), (None, False)])
def test_only_new_goes_on_under_the_key_of_the_first_session(open_engine, calls, mark, compacts):  # noqa: F811
    child = "S-1250-second"
    marks = json.dumps({mark: SESSION} if mark else {})
    engine = moved_chat(open_engine, session=child, hermes=((SESSION, DESKTOP, None), (child, TELEGRAM, SESSION, marks)))
    if compacts:
        assert_compacts(engine, calls, TELEGRAM, child)
    else:
        engine.compress(EARLY + LATER)
        assert engine.last_compression_status == "error"
        assert not engine._dag.get_session_nodes(child)


def test_rows_of_a_messenger_before_a_compression_stay_with_it(open_engine, calls):  # noqa: F811
    """Hermes names another person's route for the predecessor: that is no name of the session bound now."""
    engine = open_engine()
    hermes_rows(engine, (SESSION, OTHER, None), ("child", TELEGRAM, SESSION))
    engine._store.append(SESSION, EARLY[0], conversation_id=OTHER)
    engine._record_rotation_predecessor("child", SESSION)
    bind(engine, TELEGRAM, "child")
    assert session_route_names(engine._store.connection, TELEGRAM, "child") == []


@pytest.mark.parametrize("before, hermes", [
    (DESKTOP, None),
    (DESKTOP, ((SESSION, OTHER, None),)),
    (DESKTOP, ((SESSION, None, None),)),
    ("agent:main:local:dm:G1", ((SESSION, TELEGRAM, None),)),
    (DESKTOP + ":77", ((SESSION, TELEGRAM, None),)),
    ("agent:other:local:dm:" + SESSION, ((SESSION, TELEGRAM, None),)),
    (OTHER, ((SESSION, TELEGRAM, None),)),
    (TELEGRAM + ":18", ((SESSION, TELEGRAM, None),)),
    (OTHER, ((SESSION, OTHER, None),)),
], ids=["no-hermes-store", "hermes-names-another-route", "hermes-names-no-route", "window-of-another-session",
        "topic-below-the-key", "another-profile", "another-person", "another-topic", "hermes-names-the-other-person"])
def test_rows_without_proof_stay_with_their_owner(open_engine, calls, before, hermes):  # noqa: F811
    assert_refused(moved_chat(open_engine, before=before, hermes=hermes))


def test_a_route_of_another_profile_is_no_name_of_the_session(open_engine, calls):  # noqa: F811
    route = "agent:two:telegram:dm:777001"
    assert_refused(moved_chat(open_engine, before=route, now=DETACHED, hermes=((SESSION, route, None),)))


def test_another_persons_row_inside_a_moved_chat_is_left_alone(open_engine, calls):  # noqa: F811
    engine = moved_chat(open_engine)
    foreign = engine._store.append(SESSION, {"role": "user", "content": "Another person's message."}, conversation_id=OTHER)
    engine.compress(EARLY + LATER)
    assert engine.last_compression_status == "compacted"
    assert _owners(engine)[foreign] == OTHER and foreign not in _coverage(engine)


def test_the_proof_counts_for_one_conversation_only(open_engine, calls):  # noqa: F811
    engine = moved_chat(open_engine)
    conn = engine._store.connection
    assert session_route_names(conn, TELEGRAM, SESSION) == [DESKTOP]
    assert session_route_names(conn, OTHER, SESSION) == []
    hermes_rows(engine, (SESSION, OTHER, None))
    bind(engine, TELEGRAM)
    assert session_route_names(conn, TELEGRAM, SESSION) == []


def test_an_earlier_proof_stays_while_hermes_store_cannot_be_read(open_engine, calls):  # noqa: F811
    engine = moved_chat(open_engine)
    host = Path(engine._db_path).parent / "state.db"
    host.write_bytes(b"not a database, " * 64)
    bind(engine, TELEGRAM)
    assert_compacts(engine, calls, TELEGRAM)


@pytest.mark.parametrize("value", ["", "null", "[]", "{", json.dumps({"conversation": TELEGRAM}),
                                   json.dumps({"conversation": TELEGRAM, "names": None})])
def test_unreadable_proof_proves_nothing(open_engine, value):  # noqa: F811
    engine = open_engine()
    engine._store.connection.execute("INSERT INTO metadata(key, value) VALUES (?, ?)", (f"session_route_names:{SESSION}", value))
    assert session_route_names(engine._store.connection, TELEGRAM, SESSION) == []
