"""Recent history follows the conversation, including its earlier sessions."""

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from hermes_lcm import recent, tools
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryNode
from hermes_lcm.engine import LCMEngine
from hermes_lcm.summary_prefix import summary_part_renderings
from tests.invariants.test_issue_1250_handoff import DESKTOP, EARLY, LATER, SESSION, hermes_rows
from tests.invariants.test_issue_1250_publication_reown import open_engine as open_engine
from tests.test_issue_3550_compress_first import HostAgent


GROUP = "agent:main:telegram:group:-100555"
LOCAL = "agent:main:local:dm:one"
NOON = (datetime.now(timezone.utc) - timedelta(days=1)).replace(hour=12, minute=0, second=0, microsecond=0)
NOTE = "The previous session was left out because its conversation could not be verified."


def _history(path, *, key=GROUP, first=GROUP, rotate=False, dated=True, copy=False, fresh=True, rollups=False,
             platform=None):
    config = LCMConfig(database_path=str(path / "lcm.db"), embeddings_enabled=False,
                       temporal_rollups_enabled=rollups, event_time_dates=dated)
    engine = LCMEngine(config=config, hermes_home=str(path))
    with sqlite3.connect(path / "state.db") as host:
        host.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, parent_session_id TEXT, source TEXT, "
                     "created_source TEXT, model_config TEXT, started_at REAL, handoff_state TEXT)")
        host.execute("CREATE TABLE messages (id INTEGER PRIMARY KEY, session_id TEXT, role TEXT)")

    def bind(session, owner, parent=None, *, reset=False, new=True):
        app = owner.split(":")[2]
        surface = platform if session == "now" and platform else ("cli" if app == "local" else app)
        if new:
            with sqlite3.connect(path / "state.db") as host:
                model = {"_reset_from": parent} if reset else {}
                host.execute("INSERT INTO sessions (id, parent_session_id, source, created_source, "
                             "model_config) VALUES (?,?,?,?,?)",
                             (session, parent, surface, surface, json.dumps(model)))
                host.execute("INSERT INTO messages (session_id, role) VALUES (?, 'user')", (session,))
        extra = {"boundary_reason": "compression", "old_session_id": parent} if parent and not reset else {}
        engine.on_session_start(session, platform=surface, context_length=200000, hermes_home=str(path),
                                conversation_id=owner, **extra)

    def put(session, owner, when, texts, summary=None):
        ids = []
        for n, content in enumerate(texts):
            row = engine._store.append(session, {"role": ("user", "assistant")[n % 2], "content": content},
                                       source="cli" if owner == LOCAL else owner.split(":")[2], conversation_id=owner)
            stamp = when.timestamp() + n * 60
            with engine._store.connection as conn:
                conn.execute("UPDATE messages SET timestamp=?, ingested_at=?, observed_at=? WHERE store_id=?",
                             (stamp, stamp, stamp, row))
            ids.append(row)
        if summary:
            engine._dag.add_node(SummaryNode(
                session_id=session, summary=summary, source_ids=ids, source_type="messages", depth=0, token_count=9,
                source_token_count=90, created_at=when.timestamp(), earliest_at=when.timestamp(),
                latest_at=when.timestamp() + 120,
            ))
        return ids

    bind("a", first)
    engine._store._ensure_identity_anchor_schema()
    put("a", first, NOON - timedelta(days=20), ["early question", "early answer"], "early overview")
    node, = engine._dag.get_session_nodes("a")
    put("a", first, NOON - timedelta(days=3), ["early draft", "early reply"], "early revision" if fresh else None)
    bind("a", key, new=False)
    if copy:
        prefix = next(iter(summary_part_renderings(node)))
        row, = put("a", key, NOON - timedelta(days=2), [prefix + "\n\nplease go on"])
        with engine._store.connection as conn:
            conn.execute("INSERT INTO message_relations(store_id, kind) VALUES (?, 'generated_unproven')", (row,))
    last = "b" if rotate else "a"
    if rotate:
        bind(last, key, "a")
    put(last, key, NOON, ["second question", "second answer"], "second overview")
    engine.on_session_end(last, [])
    bind("now", key, last, reset=True)
    put("now", key, datetime.now(timezone.utc), ["what did we do?"])
    return engine


@pytest.fixture
def history(tmp_path, request):
    def make(**kwargs):
        engine = _history(tmp_path, **kwargs)
        request.addfinalizer(engine.shutdown)
        return engine
    return make


@pytest.mark.parametrize("rotate", [False, True])
@pytest.mark.parametrize("dated", [True, False])
@pytest.mark.parametrize("copy", [False, True])
@pytest.mark.parametrize("fresh", [True, False])
@pytest.mark.parametrize("days", [3, 2, 7])
@pytest.mark.parametrize("first", [GROUP, LOCAL], ids=["same", "other"])
def test_recent_group_coverage(history, rotate, dated, copy, fresh, days, first):
    engine = history(first=first, rotate=rotate, dated=dated, copy=copy, fresh=fresh)
    period = "7d" if days == 7 else f"date:{(NOON - timedelta(days=days)).date()}"
    answer = tools.lcm_recent({"period": period}, engine=engine)
    if first == GROUP:
        assert NOTE not in answer and "error" not in json.loads(answer)
        assert ("early revision" in answer) == (fresh and days in (3, 7))
        assert ("second overview" in answer) == (days == 7)
        return
    assert "early" not in answer and "second overview" not in answer
    assert NOTE in answer
    assert recent._recent_conversation_scope_session_ids(engine) == ["now"]


@pytest.mark.parametrize("key", [GROUP, GROUP + ":42", "agent:main:discord:channel:34:56",
                                 "agent:main:discord:thread:topic:topic", "agent:main:telegram:supergroup:-100777",
                                 "agent:main:telegram:group:-100777:42:user1"])
@pytest.mark.parametrize("rotate", [False, True])
def test_recent_keeps_yesterday(history, key, rotate):
    engine = history(first=key, key=key, rotate=rotate, rollups=True)
    with engine._store.connection as conn:
        conn.execute("UPDATE messages SET sender_id='member-' || store_id WHERE role='user'")
    answer = tools.lcm_recent({"period": "yesterday"}, engine=engine)
    assert "second overview" in answer and NOTE not in answer
    assert recent._recent_conversation_scope_session_ids(engine) == ["now", "b" if rotate else "a"]


@pytest.mark.parametrize("key", [LOCAL, "agent:main:desktop:dm:one", "agent:main:telegram:dm:34:group:56"])
def test_recent_personal_history(history, key):
    engine = history(key=key)
    answer = tools.lcm_recent({"period": "7d"}, engine=engine)
    assert "early revision" in answer and "second overview" in answer and NOTE not in answer


@pytest.mark.parametrize("key", ["agent:main:discord:channel:34:56", GROUP + ":42", "agent:main:telegram:group:-777",
                                 "agent:main:discord:thread:topic:topic", "agent:main:telegram:supergroup:-100777"])
def test_recent_uses_the_whole_conversation_key(history, key):
    engine = history(key=key, rotate=True, rollups=True)
    answer = tools.lcm_recent({"period": "yesterday"}, engine=engine)
    assert NOTE in answer and "second overview" not in answer
    assert recent._recent_conversation_scope_session_ids(engine) == ["now"]


@pytest.mark.parametrize("blank", ["", None])
def test_recent_keeps_legacy_group_history(history, blank):
    engine = history(rotate=True)
    with engine._store.connection as conn:
        conn.execute("UPDATE messages SET conversation_id=? WHERE session_id='a'", (blank,))
    answer = tools.lcm_recent({"period": "yesterday"}, engine=engine)
    assert "second overview" in answer and NOTE not in answer


def test_recent_requires_complete_history(history):
    engine = history(rotate=True)
    engine._record_rotation_predecessor("a", "b")
    answer = tools.lcm_recent({"period": "yesterday"}, engine=engine)
    assert NOTE in answer and "second overview" not in answer


def test_recent_checks_all_generations(history):
    engine = history(rotate=True)
    engine._record_rotation_predecessor("a", "earlier")
    engine._store.append("earlier", {"role": "user", "content": "first"}, source="cli")
    answer = tools.lcm_recent({"period": "yesterday"}, engine=engine)
    assert NOTE in answer and "second overview" not in answer


@pytest.mark.parametrize("app", ["slack", "matrix", "other"])
def test_recent_shared_history(history, app):
    engine = history(key=f"agent:main:{app}:dm:one")
    answer = tools.lcm_recent({"period": "7d"}, engine=engine)
    assert NOTE in answer and "early revision" not in answer


@pytest.mark.parametrize("app", ["telegram", "discord", "whatsapp", "whatsapp_cloud", "signal", "mattermost",
                                 "bluebubbles", "sms", "api_server"])
def test_recent_keeps_direct_history(history, app):
    engine = history(key=f"agent:main:{app}:dm:one")
    answer = tools.lcm_recent({"period": "7d"}, engine=engine)
    assert "early revision" in answer and NOTE not in answer


@pytest.mark.parametrize("mixed", [False, True])
def test_recent_terminal_in_direct_chat(history, mixed):
    key = "agent:main:telegram:dm:one"
    engine = history(key=key, platform="cli", first=LOCAL if mixed else key)
    answer = tools.lcm_recent({"period": "7d"}, engine=engine)
    assert (NOTE in answer) == mixed
    assert ("early revision" in answer) != mixed and ("second overview" in answer) != mixed


@pytest.mark.parametrize("period", ["yesterday", "last 1h", "last 3h"])
@pytest.mark.parametrize("same", [False, True])
@pytest.mark.parametrize("leads", [False, True])
def test_recent_summary_levels(history, period, same, leads):
    engine = history(rollups=leads)
    early, _, late = sorted(engine._dag.get_session_nodes("a"), key=lambda node: node.node_id)
    end = NOON if period == "yesterday" else datetime.now(timezone.utc) - timedelta(minutes=20)
    with engine._dag.connection as conn:
        conn.execute("UPDATE messages SET session_id='prior', conversation_id=? WHERE store_id=?",
                     (GROUP if same else LOCAL, early.source_ids[-1]))
        conn.execute("UPDATE summary_nodes SET session_id='prior' WHERE node_id=?", (early.node_id,))
        conn.execute("UPDATE summary_nodes SET earliest_at=?, latest_at=? WHERE node_id=?",
                     (end.timestamp(), end.timestamp(), late.node_id))
    engine._dag.add_node(SummaryNode(
        session_id="a", summary="combined overview", source_ids=[late.node_id, early.node_id], source_type="nodes",
        depth=1, token_count=12, source_token_count=18, created_at=end.timestamp(),
        earliest_at=early.earliest_at, latest_at=end.timestamp(),
    ))
    answer = tools.lcm_recent({"period": period}, engine=engine, require_summary_leads=leads)
    if same:
        assert NOTE not in answer and "overview" in answer
    else:
        assert NOTE in answer and "overview" not in answer
        assert recent._recent_conversation_scope_session_ids(engine) == ["now"]


@pytest.mark.parametrize("rotate", [False, True])
@pytest.mark.parametrize("same", [False, True])
def test_recent_summary_copy(history, rotate, same):
    engine = history(copy=True, rotate=rotate)
    with engine._dag.connection as conn:
        conn.execute("UPDATE messages SET session_id='prior', conversation_id=? WHERE content='early question'",
                     (GROUP if same else LOCAL,))
    answer = tools.lcm_recent({"period": "7d"}, engine=engine)
    assert (NOTE not in answer) == same
    assert ("second overview" in answer) == same
    assert same or "early overview" not in answer


@pytest.mark.parametrize("kind", ["messages", "nodes"])
@pytest.mark.parametrize("sources", ["[]", "{}", "0", "bad", "[null]", "[true]", '["1"]', "[999999]"])
def test_recent_requires_summary_sources(history, kind, sources):
    engine = history()
    with engine._dag.connection as conn:
        conn.execute("UPDATE summary_nodes SET source_type=?, source_ids=? WHERE summary='early overview'",
                     (kind, sources))
    answer = tools.lcm_recent({"period": "yesterday"}, engine=engine)
    assert NOTE in answer and "second overview" not in answer


@pytest.mark.parametrize("rotate", [False, True])
@pytest.mark.parametrize("start", [None, DESKTOP, GROUP], ids=["session", "window", "return"])
def test_recent_compacted_history(open_engine, start, rotate):
    def begin(place, session=SESSION, parent=None, **boundary):
        engine = open_engine(fresh_tail_count=2)
        model = {"_reset_from": parent} if parent and not boundary else {}
        hermes_rows(engine, (session, place, parent, json.dumps(model)))
        engine.on_session_start(session, platform="telegram" if place == GROUP else "desktop",
                                conversation_id=place, context_length=200_000, **boundary)
        return engine

    begin(start).ingest(list(EARLY))
    if start == GROUP:
        begin(DESKTOP).ingest(EARLY + LATER[:2])
    engine = begin(GROUP)
    sent = EARLY + LATER + [{"role": "assistant", "content": "The plan is ready."}]
    engine.ingest(sent)
    view = engine.compress(sent, force=True)
    assert engine.last_compression_status == "compacted"
    assert "Cobalt summary." in json.dumps(view)
    assert [m["content"] for m in view[-2:]] == [m["content"] for m in sent[-2:]]
    rows = engine._store.get_session_messages(SESSION)
    assert [row["content"] for row in rows] == [row["content"] for row in sent]
    assert {row["conversation_id"] for row in rows} == {GROUP}
    if rotate:
        engine = begin(GROUP, "next", SESSION, boundary_reason="compression", old_session_id=SESSION)
    last = engine.current_session_id
    engine.on_session_end(last, [])
    current = begin(GROUP, "now", last)
    assert current._lifecycle.get_by_conversation(GROUP).last_finalized_session_id == last
    answer = tools.lcm_recent({"period": "today"}, engine=current)
    assert NOTE in answer and "Cobalt" not in answer


@pytest.mark.parametrize("source", ["cli", "desktop", "tui", "gui", "local", "acp"])
@pytest.mark.parametrize("rotate", [False, True])
def test_recent_session_sources(history, source, rotate):
    engine = history(rotate=rotate)
    engine._store.append("a", {"role": "user", "content": "another draft"}, source=source, conversation_id=GROUP)
    answer = tools.lcm_recent({"period": "7d"}, engine=engine)
    assert NOTE in answer and "second overview" not in answer


@pytest.mark.parametrize("key,platform", [
    ("agent:main:line:room:1", "line"), ("agent:main:feishu:forum:1", "feishu"),
    ("agent:main:webhook:event:1", "webhook"), ("agent:main:detached:one", "telegram"),
    ("agent:main:local:dm:room", "bot_room"), ("agent:main:future:new:one", "future"),
])
def test_recent_conversation_kinds(history, key, platform):
    engine = history(key=key, platform=platform)
    answer = tools.lcm_recent({"period": "7d"}, engine=engine)
    assert NOTE in answer and "early revision" not in answer


def test_recent_reads_history_once(history, monkeypatch):
    engine = history(rollups=True)
    check, reads = recent._recent_finalized, []

    def count(*args, **kwargs):
        reads.append(1)
        return check(*args, **kwargs)

    monkeypatch.setattr(recent, "_recent_finalized", count)
    answer = tools.lcm_recent({"period": "yesterday"}, engine=engine)
    assert "second overview" in answer and len(reads) == 1


def test_recent_running_session(history):
    engine = history()
    with engine._dag.connection as conn:
        conn.execute("UPDATE lcm_lifecycle_state SET last_finalized_session_id='now' WHERE conversation_id=?", (GROUP,))
    engine._record_rotation_predecessor("now", "now")
    answer = tools.lcm_recent({"period": "today"}, engine=engine)
    assert NOTE not in answer and "error" not in json.loads(answer)


def test_recent_history_budget(history, monkeypatch):
    engine = history(rollups=True)
    clock = [0.0]
    monkeypatch.setattr(recent, "monotonic", lambda: clock[0])

    def tick(sql):
        if "WITH RECURSIVE history" in sql:
            clock[0] = 0.51

    conn = engine._dag.connection
    conn.set_trace_callback(tick)
    try:
        answer = tools.lcm_recent({"period": "yesterday"}, engine=engine)
    finally:
        conn.set_trace_callback(None)
    assert NOTE in answer and "second overview" not in answer


@pytest.mark.parametrize("record", ["session_route_names", "reowned_session_rows"])
@pytest.mark.parametrize("rotate", [False, True])
def test_recent_uses_session_records(history, record, rotate):
    engine = history(rotate=rotate)
    engine._store.write_metadata_json([f"{record}:a"], "[]")
    answer = tools.lcm_recent({"period": "7d"}, engine=engine)
    assert NOTE in answer and "second overview" not in answer


def test_recent_uses_stored_sources(open_engine):
    engine = open_engine()
    chat = HostAgent(engine, SESSION, platform="telegram", key=GROUP, toolsets=("terminal", "file"))
    chat.turn(list(EARLY))
    other = HostAgent(open_engine(), SESSION, platform="cli", toolsets=("terminal", "file"))
    other.turn(EARLY + LATER[:2])
    rows = engine._store.get_session_messages(SESSION)
    assert [(row["source"], row["conversation_id"]) for row in rows[-2:]] == [("cli", GROUP)] * 2
    chat.close([])
    current = open_engine()
    HostAgent(current, "now", platform="telegram", key=GROUP, toolsets=("terminal", "file"))
    answer = tools.lcm_recent({"period": "today"}, engine=current)
    assert NOTE in answer and "Cobalt" not in answer


@pytest.fixture
def session_checks(monkeypatch):
    check, reads = recent._recent_finalized, []

    def observe(engine, store, conversation, session, deadline):
        reads.append((session, deadline))
        return check(engine, store, conversation, session, deadline)

    def expect(*sessions):
        assert [session for session, _ in reads] == list(sessions)
        assert len({deadline for _, deadline in reads}) == 1
        reads.clear()

    monkeypatch.setattr(recent, "_recent_finalized", observe)
    return expect


@pytest.mark.parametrize("draft", ["earlier", "later", None], ids=["earlier", "later", "same"])
def test_recent_checks_reopened_session(history, open_engine, session_checks, draft):
    engine = history(first=LOCAL if draft == "earlier" else GROUP, rotate=True)
    own = engine._lifecycle.get_by_conversation(GROUP).last_finalized_session_id
    assert own == "b" and engine.current_session_id == "now"
    terminal = HostAgent(open_engine(), own, platform="cli", toolsets=("terminal", "file"))
    if draft == "later":
        terminal.turn([{"role": "user", "content": "another draft"}])
        assert engine._store.get_session_messages(own)[-1]["source"] == "cli"
    state = engine._lifecycle.get_by_conversation(GROUP)
    assert state.current_session_id == state.last_finalized_session_id == own
    answer = tools.lcm_recent({"period": "7d"}, engine=engine)
    keep = draft is None
    assert ("second overview" in answer) == keep
    assert ("early revision" in answer) == keep
    assert (NOTE in answer) != keep
    session_checks(own)
    assert recent._recent_conversation_scope_session_ids(engine) == (["now", own] if keep else ["now"])
    session_checks(own)


def test_recent_checks_both_sessions_together(history, open_engine, session_checks):
    engine = history()
    other = HostAgent(open_engine(), "other", platform="cli", key=GROUP, toolsets=("terminal", "file"))
    other.turn([{"role": "user", "content": "another draft"}])
    answer = tools.lcm_recent({"period": "7d"}, engine=engine)
    assert NOTE in answer and "second overview" in answer
    session_checks("other", "a")
    assert recent._recent_conversation_scope_session_ids(engine) == ["now", "a"]
    session_checks("other", "a")


@pytest.mark.parametrize("tool", [tools.lcm_grep, tools.lcm_recall])
@pytest.mark.parametrize("late", [False, True])
def test_recent_scope_budget(history, monkeypatch, tool, late):
    engine = history()
    clock, decisions = [0.0], []
    monkeypatch.setattr(recent, "monotonic", lambda: clock[0])
    check = recent._recent_finalized

    def observe(*args):
        decisions.append(check(*args))
        return decisions[-1]

    def tick(sql):
        if late and "WITH RECURSIVE history" in sql:
            clock[0] = 0.51

    monkeypatch.setattr(recent, "_recent_finalized", observe)
    conn = engine._lifecycle.connection
    conn.set_trace_callback(tick)
    try:
        answer = tool({"query": "what"}, engine=engine, live_messages=[{"role": "user", "content": "what did we do?"}])
    finally:
        conn.set_trace_callback(None)
    assert "error" not in json.loads(answer) and decisions == [None if late else "a"]


@pytest.mark.parametrize("period", ["yesterday", "7d", "today"])
def test_omitted_session_leaves_every_day_uncertain(history, period):
    # Yesterday's group messages share a session with an older terminal conversation.
    engine = history(first=LOCAL)
    answer = tools.lcm_recent({"period": period}, engine=engine)
    result = json.loads(answer)
    assert answer.count(NOTE) == 1 and "second overview" not in answer
    assert result.get("empty_ranges") == []
    assert result["coverage"] == "incomplete"
    if period != "today":
        assert result["unknown_ranges"] == [{
            "start": (NOON.date() - timedelta(days=5 if period == "7d" else 0)).isoformat(),
            "end": NOON.date().isoformat(), "days": 6 if period == "7d" else 1, "reason": "uncertain",
        }]
    if period != "yesterday":
        section, = result["sections"]
        assert section["uncovered"]["store_ids"] == [engine._store.get_session_messages("now")[0]["store_id"]]
        assert section["coverage_proof"] == "uncertain" and "count" not in section["uncovered"]


def test_ordinary_group_keeps_verified_empty_days(history):
    result = json.loads(tools.lcm_recent({"period": "7d"}, engine=history()))
    empty = (NOON.date() - timedelta(days=1)).isoformat()
    assert any(span["start"] <= empty <= span["end"] for span in result["empty_ranges"])


def test_legacy_answer_marks_omitted_session_incomplete(history, monkeypatch):
    engine = history(first=LOCAL)
    row, = engine._store.get_session_messages("now")
    engine._dag.add_node(SummaryNode(
        session_id="now", summary="current overview", source_ids=[row["store_id"]], source_type="messages",
        depth=0, token_count=4, source_token_count=9, created_at=row["timestamp"],
        earliest_at=row["timestamp"], latest_at=row["timestamp"],
    ))

    def fail(*args):
        raise sqlite3.OperationalError("day read failed")

    monkeypatch.setattr(recent, "_probe_recent_day", fail)
    result = json.loads(tools.lcm_recent({"period": "today"}, engine=engine))
    assert result["fallback_reason"] == NOTE and result["sections"][0]["content"] == "current overview"
    assert result.get("coverage") == "incomplete"
    assert result["sections"][0]["coverage_proof"] == "uncertain"


@pytest.mark.parametrize("tool", [tools.lcm_grep, tools.lcm_recall])
@pytest.mark.parametrize("spent", [0.875, 1.0], ids=["nearly_spent", "spent"])
def test_scope_check_shares_search_deadline(history, monkeypatch, tool, spent):
    engine = history()
    engine._config.embedding_query_timeout_s = engine._config.recall_query_timeout_s = 1.0
    start = tools.time.monotonic()
    clock, checks = [start], []
    monkeypatch.setattr(tools, "time", SimpleNamespace(monotonic=lambda: clock[0], time=tools.time.time))
    monkeypatch.setattr(recent, "monotonic", lambda: clock[0])
    scope, seen = recent._recent_conversation_scope_session_ids, []

    def after_search(*args, **kwargs):
        clock[0] = start + spent
        seen.append(scope(*args, **kwargs))
        return seen[-1]

    def tick(sql):
        if "WITH RECURSIVE history" in sql:
            checks.append(clock[0])
            clock[0] = start + 1.0

    monkeypatch.setattr(recent, "_recent_conversation_scope_session_ids", after_search)
    conn = engine._lifecycle.connection
    conn.set_trace_callback(tick)
    try:
        answer = tool({"query": "second", "session_scope": "all", "content_scope": "history"}, engine=engine,
                      live_messages=[{"role": "user", "content": "second question"}])
    finally:
        conn.set_trace_callback(None)
    hits = json.loads(answer)["results" if tool is tools.lcm_grep else "hits"]
    assert any(hit.get("session_id") == "a" for hit in hits)
    assert seen == [["now"]]
    assert checks == ([start + spent] if spent < 1.0 else [])
