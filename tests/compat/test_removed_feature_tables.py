"""A store with the entity and assertion tables of an older release opens, works and goes back (#1246, invariant I5)."""

from contextlib import closing
import json
import sqlite3

import pytest

from hermes_lcm import db_bootstrap as db
from hermes_lcm.command import handle_lcm_command
from hermes_lcm.engine import LCMEngine
from hermes_lcm.schema_families import COMPAT_REGISTRY
from tests.compat.helpers import config_for, run_old

# The newest release the suite pins that has both features; their tables did not change after it.
PIN = {"v0.30.4": "0ab1160716f1c5167d17885a92aaa1ed10b0919f"}
PREFIXES = ("lcm_entit", "lcm_memory_", "lcm_assertion")
MARKERS = ("entity_memory_v1", "assertion_store_v1")
OLD_WRITE = r'''
options.update(entities_enabled=True, assertions_enabled=True)
from hermes_lcm.assertion_store import AssertionCandidate, AssertionRelationCandidate
engine = LCMEngine(config=LCMConfig(**options), hermes_home=home)
try:
    engine.on_session_start("S", platform="cli", context_length=200000, conversation_id="S")
    engine.ingest([{"role": "user", "content": f"Synthetic fact {i}: the shed is painted blue.", "timestamp": 100.0 + i}
                   for i in range(6)])
    ids = [row["store_id"] for row in engine._store.get_session_messages("S")]
    entities, facts = engine._entities, engine._assertions
    entity = entities.create_entity("synthetic")
    entities.add_alias(entity, "synthetic", source_store_ids=ids[:1])
    revision = entities.insert_host_file_revision("/fixture/MEMORY.md", "sha", "hash")
    entities.add_note("synthetic cited fact", entity_id=entity, cites=ids[:1], cites_file_revisions=[revision])
    with entities.transaction():
        entities.add_key("person:synthetic", entity, "alias_match", ids[:1])
    earlier = None
    for store_id in ids:
        source = facts.snapshot_source(store_id)
        start = source.content.index("painted blue")
        fact = AssertionCandidate(start, start + 12, "object:shed", "colour", "blue", "blue", "fact")
        fact_id = facts.assertion_id_for(source, fact)
        facts.publish_source(source, [fact], relations=[
            AssertionRelationCandidate(start, start + 12, fact_id, "confirms", earlier)] if earlier else [])
        earlier = fact_id
    print(json.dumps({"ids": ids}))
finally:
    engine.shutdown()
'''
OLD_READ = r'''
options.update(entities_enabled=True, assertions_enabled=True)
engine = LCMEngine(config=LCMConfig(**options), hermes_home=home)
try:
    engine.on_session_start("S", platform="cli", context_length=200000, conversation_id="S")
    print(json.dumps({
        "facts": sorted(row["source_store_id"] for row in engine._assertions.query_assertions(subject_key="object:shed")),
        "card": json.loads(engine.handle_tool_call("lcm_memory", {"action": "lookup", "name": "Synthetic fact 6"}))["mention_count"],
        "messages": len(engine._store.get_session_messages("S")),
        "integrity": engine._store.connection.execute("PRAGMA integrity_check").fetchone()[0]}))
finally:
    engine.shutdown()
'''


def family(path):
    """Every object and row of the removed features, with their migration markers."""
    with closing(sqlite3.connect(path)) as conn:
        objects = [row for row in conn.execute("SELECT type, name, tbl_name, sql FROM sqlite_master ORDER BY name")
                   if row[1].startswith(PREFIXES) or row[2].startswith(PREFIXES)]
        rows = {name: conn.execute(f"SELECT * FROM {name} ORDER BY rowid").fetchall()
                for kind, name, *_ in objects if kind == "table"}
        steps = conn.execute("SELECT * FROM lcm_migration_state WHERE step_name IN (?, ?) ORDER BY step_name", MARKERS).fetchall()
        return objects, rows, steps


@pytest.fixture
def old_store(tmp_path, old_tree, host_root):
    ids = run_old(old_tree("v0.30.4", PIN), tmp_path, host_root, OLD_WRITE)["ids"]
    objects, rows, steps = family(tmp_path / "lcm.db")
    assert len(rows) == 9 and all(rows.values()) and len(steps) == 2
    assert len(rows["lcm_assertions"]) == len(ids) == 6
    return ids


def open_now(tmp_path):
    engine = LCMEngine(config=config_for(tmp_path), hermes_home=str(tmp_path / "home"))
    engine.on_session_start("S", platform="cli", context_length=200_000, conversation_id="S")
    return engine


def test_old_facts_survive_opening_doctor_and_new_messages(tmp_path, old_store):
    before = family(tmp_path / "lcm.db")
    for opening in range(2):
        engine = open_now(tmp_path)
        try:
            checks = json.loads(engine.handle_tool_call("lcm_doctor", {}))["checks"]
            assert [check for check in checks if check["status"] == "fail"] == []
            assert "status: ok" in handle_lcm_command("doctor", engine)
            engine._ingest_messages([{"role": "user", "content": f"New message {opening}.", "timestamp": 200.0 + opening}])
            assert not {"lcm_memory", "lcm_query_state"} & {schema["name"] for schema in engine.get_tool_schemas()}
        finally:
            engine.shutdown()
        assert family(tmp_path / "lcm.db") == before


def test_messages_under_old_facts_still_change_and_go_away(tmp_path, old_store):
    """The old triggers stay in the file: they still mark the facts of a changed or deleted message as no longer valid."""
    engine = open_now(tmp_path)
    try:
        with engine._store.connection as conn:
            conn.execute("UPDATE messages SET content = 'Synthetic change.' WHERE store_id = ?", (old_store[0],))
            conn.execute("DELETE FROM messages WHERE store_id = ?", (old_store[1],))
        invalid = conn.execute("SELECT source_store_id, invalidation_reason FROM lcm_assertion_sources "
                               "WHERE invalidated_at IS NOT NULL ORDER BY source_store_id").fetchall()
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert conn.execute("SELECT count(*) FROM messages").fetchone()[0] == 5
    finally:
        engine.shutdown()
    assert [tuple(row) for row in invalid] == [(old_store[0], "source_updated"), (old_store[1], "source_deleted")]


def test_the_older_release_opens_the_store_again_with_its_facts(tmp_path, old_store, old_tree, host_root):
    before = family(tmp_path / "lcm.db")
    engine = open_now(tmp_path)
    engine._ingest_messages([{"role": "user", "content": "Synthetic fact 6, stored by the newer release.", "timestamp": 300.0}])
    engine.shutdown()
    report = run_old(old_tree("v0.30.4", PIN), tmp_path, host_root, OLD_READ)
    assert report == {"facts": old_store, "card": 1, "messages": 7, "integrity": "ok"}
    assert family(tmp_path / "lcm.db") == before


@pytest.mark.parametrize("damage", ["", "DROP TABLE lcm_assertion_relations", "DROP TABLE lcm_entity_aliases"])
def test_resetting_an_interim_version_stamp_never_drops_old_facts(tmp_path, old_store, damage):
    path = tmp_path / "lcm.db"
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(damage or "SELECT 1")
        conn.execute("DROP TABLE IF EXISTS message_relations")  # the stamp repair knows no store that has it
        db.set_schema_version(conn, db.SCHEMA_VERSION + 1)
    before = family(path)
    with closing(sqlite3.connect(path)) as conn:
        assert db.classify_version_mismatch(conn) == db.VERSION_MISMATCH_INTERIM_STAMP
        report = db.remediate_interim_schema_stamp(conn, apply=True)
        assert db.get_schema_version(conn) == db.SCHEMA_VERSION, report
    assert family(path) == before


def test_the_registry_records_the_removal():
    for name in ("entity", "memory", "assertion"):
        row = COMPAT_REGISTRY[name]
        assert row.removal_version == "v0.36.0" and row.prefix in db._KNOWN_FEATURE_TABLE_PREFIXES
        assert row.prefix not in db._PRESERVED_FEATURE_FAMILIES
        assert row.prefix not in {family["prefix"] for family in db._INTERIM_FEATURE_FAMILIES}
