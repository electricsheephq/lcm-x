"""Tables of the features removed in v0.36.0, as an older release left them in a store."""

from pathlib import Path

FIXTURES = Path(__file__).with_name("fixtures")
ENTITY_TABLES = ("lcm_entities", "lcm_entity_aliases", "lcm_entity_keys",
                 "lcm_memory_notes", "lcm_memory_events", "lcm_memory_host_file_revisions")


def add_assertion_tables(conn):
    """Create the three empty tables of the stored typed facts."""
    conn.executescript((FIXTURES / "assertion_store_v1.sql").read_text(encoding="utf-8"))
    conn.commit()


def add_entity_tables(conn, *, cites=()):
    """Create the six tables; with message ids in ``cites``, also one entity, alias, note and event."""
    conn.executescript((FIXTURES / "entity_memory_v1.sql").read_text(encoding="utf-8"))
    if cites:
        entity, ids = "ent_" + "a" * 32, "[" + ",".join(map(str, cites)) + "]"
        conn.execute("INSERT INTO lcm_entities VALUES (?,'profile','person','synthetic entity','active',NULL,1)", (entity,))
        conn.execute("INSERT INTO lcm_entity_aliases(entity_id,scope_key,alias_norm,alias_display,alias_kind,"
                     "source_store_ids,created_at) VALUES (?,'profile','synthetic','synthetic','name',?,1)", (entity, ids))
        conn.execute("INSERT INTO lcm_memory_notes VALUES (?,'profile',?,NULL,'fact','synthetic note',NULL,?,'[]',"
                     "'agent',NULL,NULL,'[]',1)", ("note_" + "b" * 32, entity, ids))
        conn.execute("INSERT INTO lcm_memory_events(scope_key,op,payload_json,actor,created_at) "
                     "VALUES ('profile','create_entity','{\"note\": \"synthetic note\"}','agent',1)")
    conn.commit()
