-- Optional store schema exported from ea81341e4; seed the singleton as the old writer did.
CREATE TABLE lcm_query_corpus_events (
            generation INTEGER PRIMARY KEY CHECK(generation > 0),
            store_id INTEGER NOT NULL CHECK(store_id > 0),
            mutation TEXT NOT NULL CHECK(mutation IN ('insert', 'update', 'delete')),
            session_id TEXT NOT NULL DEFAULT '',
            conversation_id TEXT NOT NULL DEFAULT '',
            source TEXT NOT NULL DEFAULT '',
            role TEXT NOT NULL DEFAULT '',
            source_timestamp REAL,
            changed_at REAL NOT NULL
        );

CREATE TABLE lcm_query_corpus_state (
            singleton INTEGER PRIMARY KEY CHECK(singleton = 1),
            generation INTEGER NOT NULL DEFAULT 0 CHECK(generation >= 0),
            max_store_id INTEGER NOT NULL DEFAULT 0 CHECK(max_store_id >= 0),
            row_count INTEGER NOT NULL DEFAULT 0 CHECK(row_count >= 0),
            changed_at REAL NOT NULL
        );

CREATE TABLE lcm_query_view_sources (
            view_id TEXT NOT NULL,
            version INTEGER NOT NULL,
            source_store_id INTEGER NOT NULL CHECK(source_store_id > 0),
            source_content_sha256 TEXT NOT NULL CHECK(length(source_content_sha256) = 64),
            source_session_id TEXT NOT NULL,
            source_conversation_id TEXT NOT NULL DEFAULT '',
            source_name TEXT NOT NULL DEFAULT '',
            source_role TEXT NOT NULL,
            source_timestamp REAL NOT NULL,
            span_start INTEGER NOT NULL CHECK(span_start >= 0),
            span_end INTEGER NOT NULL CHECK(span_end > span_start),
            quote TEXT NOT NULL,
            assertion_id TEXT NOT NULL DEFAULT '',
            PRIMARY KEY(view_id, version, source_store_id, span_start, span_end)
        );

CREATE TABLE lcm_query_view_versions (
            view_id TEXT NOT NULL,
            version INTEGER NOT NULL CHECK(version > 0),
            manifest_json TEXT NOT NULL,
            trace_json TEXT NOT NULL DEFAULT '',
            completeness TEXT NOT NULL CHECK(completeness IN ('complete', 'partial')),
            search_policy_version TEXT NOT NULL,
            corpus_generation INTEGER NOT NULL CHECK(corpus_generation >= 0),
            coverage_store_id INTEGER NOT NULL CHECK(coverage_store_id >= 0),
            published_at REAL NOT NULL,
            expires_at REAL,
            supersedes_version INTEGER,
            PRIMARY KEY(view_id, version)
        );

CREATE TABLE lcm_query_views (
            view_id TEXT PRIMARY KEY CHECK(length(view_id) = 64),
            identity_json TEXT NOT NULL,
            status TEXT NOT NULL CHECK(status IN (
                'ready', 'stale', 'building', 'failed', 'expired'
            )),
            generation INTEGER NOT NULL DEFAULT 0 CHECK(generation >= 0),
            current_version INTEGER NOT NULL DEFAULT 0 CHECK(current_version >= 0),
            build_nonce TEXT NOT NULL DEFAULT '',
            lease_expires_at REAL,
            stale_reason TEXT NOT NULL DEFAULT '',
            hit_count INTEGER NOT NULL DEFAULT 0 CHECK(hit_count >= 0),
            promotion_status TEXT NOT NULL DEFAULT 'probationary'
                CHECK(promotion_status IN ('probationary', 'promoted')),
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL,
            expires_at REAL
        );

CREATE INDEX idx_lcm_query_view_sources_store
            ON lcm_query_view_sources(source_store_id, view_id, version);

CREATE INDEX idx_lcm_query_view_versions_coverage
            ON lcm_query_view_versions(corpus_generation, view_id, version);

CREATE INDEX idx_lcm_query_views_lifecycle
            ON lcm_query_views(status, expires_at, updated_at);

CREATE TRIGGER lcm_query_corpus_message_delete
        AFTER DELETE ON messages
        BEGIN
            UPDATE lcm_query_corpus_state
               SET generation = generation + 1,
                   row_count = max(0, row_count - 1),
                   changed_at = CAST(strftime('%s','now') AS REAL)
             WHERE singleton = 1;
            INSERT INTO lcm_query_corpus_events(
                generation, store_id, mutation, session_id, conversation_id,
                source, role, source_timestamp, changed_at
            ) SELECT generation, OLD.store_id, 'delete', OLD.session_id,
                     OLD.conversation_id, OLD.source, OLD.role, OLD.timestamp,
                     changed_at
                FROM lcm_query_corpus_state WHERE singleton = 1;
            UPDATE lcm_query_views
               SET status = 'stale', generation = generation + 1,
                   stale_reason = 'positive_source_deleted',
                   build_nonce = '', lease_expires_at = NULL,
                   updated_at = CAST(strftime('%s','now') AS REAL)
             WHERE status IN ('ready', 'building')
               AND view_id IN (
                   SELECT dependency.view_id
                     FROM lcm_query_view_sources AS dependency
                    WHERE dependency.source_store_id = OLD.store_id
                      AND dependency.version = lcm_query_views.current_version
               );
        END;

CREATE TRIGGER lcm_query_corpus_message_insert
        AFTER INSERT ON messages
        BEGIN
            UPDATE lcm_query_corpus_state
               SET generation = generation + 1,
                   max_store_id = max(max_store_id, NEW.store_id),
                   row_count = row_count + 1,
                   changed_at = CAST(strftime('%s','now') AS REAL)
             WHERE singleton = 1;
            INSERT INTO lcm_query_corpus_events(
                generation, store_id, mutation, session_id, conversation_id,
                source, role, source_timestamp, changed_at
            ) SELECT generation, NEW.store_id, 'insert', NEW.session_id,
                     NEW.conversation_id, NEW.source, NEW.role, NEW.timestamp,
                     changed_at
                FROM lcm_query_corpus_state WHERE singleton = 1;
        END;

CREATE TRIGGER lcm_query_corpus_message_update
        AFTER UPDATE OF content, session_id, conversation_id, source, role, timestamp
        ON messages
        BEGIN
            UPDATE lcm_query_corpus_state
               SET generation = generation + 1,
                   max_store_id = max(max_store_id, NEW.store_id),
                   changed_at = CAST(strftime('%s','now') AS REAL)
             WHERE singleton = 1;
            INSERT INTO lcm_query_corpus_events(
                generation, store_id, mutation, session_id, conversation_id,
                source, role, source_timestamp, changed_at
            ) SELECT generation, NEW.store_id, 'update', NEW.session_id,
                     NEW.conversation_id, NEW.source, NEW.role, NEW.timestamp,
                     changed_at
                FROM lcm_query_corpus_state WHERE singleton = 1;
            UPDATE lcm_query_views
               SET status = 'stale', generation = generation + 1,
                   stale_reason = 'positive_source_updated',
                   build_nonce = '', lease_expires_at = NULL,
                   updated_at = CAST(strftime('%s','now') AS REAL)
             WHERE status IN ('ready', 'building')
               AND view_id IN (
                   SELECT dependency.view_id
                     FROM lcm_query_view_sources AS dependency
                    WHERE dependency.source_store_id = OLD.store_id
                      AND dependency.version = lcm_query_views.current_version
               );
        END;

INSERT INTO lcm_query_corpus_state (singleton, changed_at)
VALUES (1, 0);
