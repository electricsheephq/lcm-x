-- The tables of the entity_memory_v1 step as releases up to v0.35.0 created them. The feature was removed in v0.36.0; stores that have the tables keep them.
CREATE TABLE IF NOT EXISTS lcm_entities (
 entity_id TEXT PRIMARY KEY CHECK(length(entity_id)=36 AND substr(entity_id,1,4)='ent_' AND substr(entity_id,5) NOT GLOB '*[^0-9a-f]*'),
 scope_key TEXT NOT NULL, kind TEXT NOT NULL CHECK(kind IN ('person','agent','org','project','place','thing','topic','other')),
 display_name TEXT NOT NULL, status TEXT NOT NULL CHECK(status IN ('active','merged','forgotten')),
 merged_into TEXT, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS lcm_entity_aliases (
 alias_id INTEGER PRIMARY KEY AUTOINCREMENT, entity_id TEXT NOT NULL, scope_key TEXT NOT NULL,
 alias_norm TEXT NOT NULL, alias_display TEXT NOT NULL,
 alias_kind TEXT NOT NULL CHECK(alias_kind IN ('name','nickname','relation_phrase','platform_id')),
 owner_entity_id TEXT, source_store_ids TEXT NOT NULL CHECK(json_type(source_store_ids)='array'),
 created_at REAL NOT NULL, retired_at REAL);
CREATE TABLE IF NOT EXISTS lcm_entity_keys (
 key_id INTEGER PRIMARY KEY AUTOINCREMENT, subject_key TEXT NOT NULL, owner_entity_id TEXT,
 entity_id TEXT NOT NULL, method TEXT NOT NULL CHECK(method IN ('alias_match','override')),
 source_store_ids TEXT NOT NULL CHECK(json_type(source_store_ids)='array'), scope_key TEXT NOT NULL,
 created_at REAL NOT NULL, retired_at REAL);
CREATE TABLE IF NOT EXISTS lcm_memory_notes (
 note_id TEXT PRIMARY KEY CHECK(length(note_id)=37 AND substr(note_id,1,5)='note_' AND substr(note_id,6) NOT GLOB '*[^0-9a-f]*'),
 scope_key TEXT NOT NULL, entity_id TEXT, about_entity_id TEXT,
 kind TEXT NOT NULL CHECK(kind IN ('relationship','preference','fact','context','instruction','retraction','history')),
 text TEXT NOT NULL, asserted_by_entity_id TEXT,
 cites TEXT NOT NULL CHECK(json_type(cites)='array'),
 cites_file_revisions TEXT NOT NULL CHECK(json_type(cites_file_revisions)='array'),
 author TEXT NOT NULL CHECK(author IN ('agent','consolidator','user','host_memory_file','detector')),
 superseded_by TEXT, retracts_note_id TEXT, retracts_store_ids TEXT NOT NULL CHECK(json_type(retracts_store_ids)='array'),
 created_at REAL NOT NULL, CHECK(json_array_length(cites)>0 OR json_array_length(cites_file_revisions)>0));
CREATE TABLE IF NOT EXISTS lcm_memory_events (
 event_id INTEGER PRIMARY KEY AUTOINCREMENT, scope_key TEXT NOT NULL,
 op TEXT NOT NULL CHECK(op IN ('create_entity','add_alias','retire_alias','change_kind','merge','split','add_note','supersede_note','forget','override_key','undo','host_file_revision','restore_alias','set_entity_status')),
 payload_json TEXT NOT NULL, actor TEXT NOT NULL, created_at REAL NOT NULL,
 target_event_id INTEGER CHECK(target_event_id IS NULL OR op='undo'));
CREATE TABLE IF NOT EXISTS lcm_memory_host_file_revisions (
 revision_id TEXT PRIMARY KEY CHECK(length(revision_id)=36 AND substr(revision_id,1,4)='rev_' AND substr(revision_id,5) NOT GLOB '*[^0-9a-f]*'),
 scope_key TEXT NOT NULL, path TEXT NOT NULL, revision_sha TEXT NOT NULL, content_hash TEXT NOT NULL,
 captured_at REAL NOT NULL, profile_key TEXT NOT NULL);
CREATE UNIQUE INDEX IF NOT EXISTS idx_lcm_entity_platform_id ON lcm_entity_aliases(scope_key,alias_norm)
 WHERE alias_kind='platform_id' AND retired_at IS NULL;
CREATE UNIQUE INDEX IF NOT EXISTS idx_lcm_entity_key_active ON lcm_entity_keys(scope_key,subject_key,ifnull(owner_entity_id,'')) WHERE retired_at IS NULL;
CREATE UNIQUE INDEX IF NOT EXISTS idx_lcm_memory_host_file_rev_content ON lcm_memory_host_file_revisions(profile_key,path,content_hash);
CREATE TRIGGER IF NOT EXISTS lcm_memory_events_no_update BEFORE UPDATE ON lcm_memory_events
 BEGIN SELECT RAISE(ABORT, 'lcm_memory_events is append-only'); END;
CREATE TRIGGER IF NOT EXISTS lcm_memory_events_no_delete BEFORE DELETE ON lcm_memory_events
 BEGIN SELECT RAISE(ABORT, 'lcm_memory_events is append-only'); END;
