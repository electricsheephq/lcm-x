"""Recent history follows the conversation, including its earlier sessions."""

import json
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from hermes_lcm import recent, tools
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryNode
from hermes_lcm.engine import LCMEngine
from hermes_lcm.summary_prefix import summary_part_renderings


GROUP = "agent:main:telegram:group:-100555"
LOCAL = "agent:main:local:dm:one"
NOON = (datetime.now(timezone.utc) - timedelta(days=1)).replace(hour=12, minute=0, second=0, microsecond=0)
NOTE = "The previous session was left out because its conversation could not be verified."


def _history(path, *, key=GROUP, first=GROUP, rotate=False, dated=True, copy=False, fresh=True, rollups=False):
    config = LCMConfig(database_path=str(path / "lcm.db"), embeddings_enabled=False,
                       temporal_rollups_enabled=rollups, event_time_dates=dated)
    engine = LCMEngine(config=config, hermes_home=str(path))
    with sqlite3.connect(path / "state.db") as host:
        host.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, parent_session_id TEXT, source TEXT, "
                     "created_source TEXT, model_config TEXT, started_at REAL, handoff_state TEXT)")
        host.execute("CREATE TABLE messages (id INTEGER PRIMARY KEY, session_id TEXT, role TEXT)")

    def bind(session, owner, parent=None, *, reset=False, new=True):
        platform = owner.split(":")[2]
        if platform == "local":
            platform = "cli"
        if new:
            with sqlite3.connect(path / "state.db") as host:
                model = {"_reset_from": parent} if reset else {}
                host.execute("INSERT INTO sessions (id, parent_session_id, source, created_source, "
                             "model_config) VALUES (?,?,?,?,?)",
                             (session, parent, platform, platform, json.dumps(model)))
                host.execute("INSERT INTO messages (session_id, role) VALUES (?, 'user')", (session,))
        extra = {"boundary_reason": "compression", "old_session_id": parent} if parent and not reset else {}
        engine.on_session_start(session, platform=platform, context_length=200000, hermes_home=str(path),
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
