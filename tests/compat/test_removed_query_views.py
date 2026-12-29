"""Existing evidence views survive normal use and rollback (invariant I5)."""

from contextlib import closing
import json
import sqlite3

from hermes_lcm.command import handle_lcm_command
from hermes_lcm.engine import LCMEngine
from tests.compat.helpers import config_for, run_old

BASE = {"before-removal": "ea81341e4a2bede79f7e79a7f730284967718eab"}
OLD_OPEN = r'''
options.update(proactive_recall_enabled=True, adaptive_retrieval_enabled=True, query_views_enabled=True)
from hermes_lcm.query_view_store import QueryViewIdentity
engine = LCMEngine(config=LCMConfig(**options), hermes_home=home)
engine.on_session_start("S", platform="cli", context_length=200000, conversation_id="S")
views = engine._query_views
identity = QueryViewIdentity(intent_type="rollout owner", operation="evidence_only", conversation_id="S")
'''
OLD_WRITE = OLD_OPEN + r'''
try:
    text = "Maya owns the Atlas rollout."
    engine.ingest([{"role": "user", "content": text, "timestamp": 1700000000}])
    source, = engine._store.get_session_messages("S")
    dependency = views.snapshot_dependency(source["store_id"], 0, len(text), text)
    assert views.publish_ready(
        views.claim_build(identity), dependencies=[dependency], completeness="complete",
        manifest={"closed_slots": ["owner"], "evidence_refs": [dependency.citation]},
        search_policy_version="synthetic-v1")
    print(json.dumps({"id": source["store_id"], "quote": text}))
finally:
    engine.shutdown()
'''
OLD_READ = OLD_OPEN + r'''
try:
    view = views.lookup(identity, record_hit=False)
    print(json.dumps({"status": view.status,
                      "messages": [row["content"] for row in engine._store.get_session_messages("S")],
                      "integrity": engine._store.connection.execute("PRAGMA integrity_check").fetchone()[0]}))
finally:
    engine.shutdown()
'''


def test_existing_views_survive_open_doctor_write_and_rollback(tmp_path, old_tree, host_root):
    before_removal = old_tree("before-removal", BASE)
    original = run_old(before_removal, tmp_path, host_root, OLD_WRITE)
    path = tmp_path / "lcm.db"
    with closing(sqlite3.connect(path)) as conn:
        schema = conn.execute("SELECT type, name, sql FROM sqlite_master WHERE name LIKE '%lcm_query_%' ORDER BY name").fetchall()
        tables = [name for kind, name, _ in schema if kind == "table"]
        rows = {name: conn.execute(f'SELECT * FROM "{name}" ORDER BY rowid').fetchall() for name in tables}
    assert len(tables) == 5 and all(rows.values())
    assert sum(kind == "trigger" for kind, _, _ in schema) == 3

    new_text = "The Atlas rollout started on Monday."
    engine = LCMEngine(config=config_for(tmp_path), hermes_home=str(tmp_path / "home"))
    try:
        engine.on_session_start("S", platform="cli", context_length=200_000, conversation_id="S")
        assert "status: ok" in handle_lcm_command("doctor", engine)
        assert not {c["check"] for c in json.loads(engine.handle_tool_call("lcm_doctor", {}))["checks"]
                    if c["status"] == "fail"}
        result = json.loads(engine.handle_tool_call("lcm_grep", {"query": "Atlas rollout"}))
        assert original["id"] in {row["store_id"] for row in result["results"]}
        engine.ingest([{"role": "user", "content": new_text, "timestamp": 1700000001}])
    finally:
        engine.shutdown()

    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute("SELECT type, name, sql FROM sqlite_master WHERE name LIKE '%lcm_query_%' ORDER BY name").fetchall() == schema
        for name in ("lcm_query_views", "lcm_query_view_versions", "lcm_query_view_sources"):
            assert conn.execute(f'SELECT * FROM "{name}" ORDER BY rowid').fetchall() == rows[name]
        events = conn.execute("SELECT * FROM lcm_query_corpus_events ORDER BY generation").fetchall()
        assert events[:-1] == rows["lcm_query_corpus_events"] and events[-1][2] == "insert"
        state = conn.execute("SELECT generation, row_count FROM lcm_query_corpus_state").fetchone()
        assert state == (rows["lcm_query_corpus_state"][0][1] + 1, 2)

    rolled_back = run_old(before_removal, tmp_path, host_root, OLD_READ)
    assert rolled_back == {"status": "delta_required", "messages": [original["quote"], new_text], "integrity": "ok"}


def test_fresh_store_never_creates_views(tmp_path):
    engine = LCMEngine(config=config_for(tmp_path), hermes_home=str(tmp_path / "home"))
    try:
        engine.on_session_start("S", platform="cli", context_length=200_000, conversation_id="S")
        engine.ingest([{"role": "user", "content": "Synthetic conversation."}])
        assert "status: ok" in handle_lcm_command("doctor", engine)
        assert not engine._store.connection.execute("SELECT 1 FROM sqlite_master WHERE name LIKE '%lcm_query_%'").fetchall()
    finally:
        engine.shutdown()
