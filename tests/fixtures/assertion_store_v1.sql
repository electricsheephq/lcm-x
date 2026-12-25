-- The tables of the assertion_store_v1 step as releases up to v0.35.0 created them. The feature was removed in v0.36.0; stores that have the tables keep them.
CREATE TABLE IF NOT EXISTS lcm_assertion_sources (
    source_store_id INTEGER NOT NULL,
    extraction_version TEXT NOT NULL
        CHECK(length(trim(extraction_version)) BETWEEN 1 AND 128),
    source_content_sha256 TEXT NOT NULL
        CHECK(length(source_content_sha256) = 64),
    source_session_id TEXT NOT NULL,
    source_role TEXT NOT NULL,
    source_name TEXT NOT NULL DEFAULT '',
    source_timestamp REAL NOT NULL,
    candidate_digest TEXT NOT NULL CHECK(length(candidate_digest) = 64),
    assertion_count INTEGER NOT NULL DEFAULT 0 CHECK(assertion_count >= 0),
    relation_count INTEGER NOT NULL DEFAULT 0 CHECK(relation_count >= 0),
    processed_at REAL NOT NULL DEFAULT (strftime('%s','now')),
    invalidated_at REAL,
    invalidation_reason TEXT,
    PRIMARY KEY(source_store_id, extraction_version, source_content_sha256),
    CHECK(
        (invalidated_at IS NULL AND invalidation_reason IS NULL)
        OR (invalidated_at IS NOT NULL AND length(trim(invalidation_reason)) > 0)
    )
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_lcm_assertion_sources_current
    ON lcm_assertion_sources(source_store_id, extraction_version)
    WHERE invalidated_at IS NULL;

CREATE TABLE IF NOT EXISTS lcm_assertions (
    assertion_id TEXT PRIMARY KEY CHECK(length(assertion_id) = 64),
    source_store_id INTEGER NOT NULL,
    extraction_version TEXT NOT NULL,
    source_content_sha256 TEXT NOT NULL CHECK(length(source_content_sha256) = 64),
    subject_key TEXT NOT NULL CHECK(length(trim(subject_key)) > 0),
    predicate_key TEXT NOT NULL CHECK(length(trim(predicate_key)) > 0),
    object_json TEXT NOT NULL,
    value_text TEXT NOT NULL DEFAULT '',
    kind TEXT NOT NULL CHECK(kind IN (
        'fact', 'event', 'preference', 'recommendation', 'commitment',
        'action', 'status', 'quotation'
    )),
    polarity TEXT NOT NULL CHECK(polarity IN ('positive', 'negative', 'unknown')),
    strength REAL CHECK(strength IS NULL OR (strength >= 0.0 AND strength <= 1.0)),
    scope_key TEXT NOT NULL DEFAULT '',
    speaker_role TEXT NOT NULL DEFAULT '',
    observed_at REAL NOT NULL,
    event_at REAL,
    valid_from REAL,
    valid_to REAL,
    source_span_start INTEGER NOT NULL CHECK(source_span_start >= 0),
    source_span_end INTEGER NOT NULL CHECK(source_span_end > source_span_start),
    source_quote TEXT NOT NULL,
    confidence REAL NOT NULL CHECK(confidence >= 0.0 AND confidence <= 1.0),
    created_at REAL NOT NULL DEFAULT (strftime('%s','now')),
    CHECK(valid_from IS NULL OR valid_to IS NULL OR valid_to > valid_from)
);

CREATE INDEX IF NOT EXISTS idx_lcm_assertions_source
    ON lcm_assertions(source_store_id, extraction_version, source_content_sha256);
CREATE INDEX IF NOT EXISTS idx_lcm_assertions_state
    ON lcm_assertions(subject_key, predicate_key, kind, scope_key, observed_at DESC);

CREATE TABLE IF NOT EXISTS lcm_assertion_relations (
    relation_id TEXT PRIMARY KEY CHECK(length(relation_id) = 64),
    source_store_id INTEGER NOT NULL,
    extraction_version TEXT NOT NULL,
    source_content_sha256 TEXT NOT NULL CHECK(length(source_content_sha256) = 64),
    from_assertion_id TEXT NOT NULL,
    relation_type TEXT NOT NULL CHECK(relation_type IN (
        'confirms', 'supersedes', 'contradicts', 'narrows', 'weakens',
        'reverses', 'cancels', 'fulfills', 'quotes'
    )),
    to_assertion_id TEXT NOT NULL,
    source_span_start INTEGER NOT NULL CHECK(source_span_start >= 0),
    source_span_end INTEGER NOT NULL CHECK(source_span_end > source_span_start),
    source_quote TEXT NOT NULL,
    confidence REAL NOT NULL CHECK(confidence >= 0.0 AND confidence <= 1.0),
    created_at REAL NOT NULL DEFAULT (strftime('%s','now')),
    CHECK(from_assertion_id <> to_assertion_id)
);

CREATE INDEX IF NOT EXISTS idx_lcm_assertion_relations_source
    ON lcm_assertion_relations(source_store_id, extraction_version, source_content_sha256);
CREATE INDEX IF NOT EXISTS idx_lcm_assertion_relations_from
    ON lcm_assertion_relations(from_assertion_id, relation_type);
CREATE INDEX IF NOT EXISTS idx_lcm_assertion_relations_to
    ON lcm_assertion_relations(to_assertion_id, relation_type);

CREATE TRIGGER IF NOT EXISTS lcm_assertion_source_insert_guard
BEFORE INSERT ON lcm_assertion_sources
WHEN NOT EXISTS (
    SELECT 1 FROM messages AS m
    WHERE m.store_id = NEW.source_store_id
      AND m.session_id = NEW.source_session_id
      AND m.role = NEW.source_role
      AND m.source = NEW.source_name
      AND COALESCE(m.observed_at, m.timestamp) = NEW.source_timestamp
)
BEGIN
    SELECT RAISE(ABORT, 'assertion source row is missing or metadata changed');
END;

CREATE TRIGGER IF NOT EXISTS lcm_assertion_row_insert_guard
BEFORE INSERT ON lcm_assertions
WHEN NOT EXISTS (
    SELECT 1
    FROM messages AS m
    JOIN lcm_assertion_sources AS s
      ON s.source_store_id = NEW.source_store_id
     AND s.extraction_version = NEW.extraction_version
     AND s.source_content_sha256 = NEW.source_content_sha256
     AND s.invalidated_at IS NULL
    WHERE m.store_id = NEW.source_store_id
      AND NEW.source_span_end <= length(coalesce(m.content, ''))
      AND substr(
            coalesce(m.content, ''),
            NEW.source_span_start + 1,
            NEW.source_span_end - NEW.source_span_start
          ) = NEW.source_quote
)
BEGIN
    SELECT RAISE(ABORT, 'assertion source provenance mismatch');
END;

CREATE TRIGGER IF NOT EXISTS lcm_assertion_relation_insert_guard
BEFORE INSERT ON lcm_assertion_relations
WHEN NOT EXISTS (
    SELECT 1
    FROM messages AS m
    JOIN lcm_assertion_sources AS s
      ON s.source_store_id = NEW.source_store_id
     AND s.extraction_version = NEW.extraction_version
     AND s.source_content_sha256 = NEW.source_content_sha256
     AND s.invalidated_at IS NULL
    WHERE m.store_id = NEW.source_store_id
      AND NEW.source_span_end <= length(coalesce(m.content, ''))
      AND substr(
            coalesce(m.content, ''),
            NEW.source_span_start + 1,
            NEW.source_span_end - NEW.source_span_start
          ) = NEW.source_quote
      AND EXISTS (
            SELECT 1
            FROM lcm_assertions AS endpoint
            JOIN lcm_assertion_sources AS endpoint_source
              ON endpoint_source.source_store_id = endpoint.source_store_id
             AND endpoint_source.extraction_version = endpoint.extraction_version
             AND endpoint_source.source_content_sha256 = endpoint.source_content_sha256
             AND endpoint_source.invalidated_at IS NULL
            WHERE endpoint.assertion_id = NEW.from_assertion_id
          )
      AND EXISTS (
            SELECT 1
            FROM lcm_assertions AS endpoint
            JOIN lcm_assertion_sources AS endpoint_source
              ON endpoint_source.source_store_id = endpoint.source_store_id
             AND endpoint_source.extraction_version = endpoint.extraction_version
             AND endpoint_source.source_content_sha256 = endpoint.source_content_sha256
             AND endpoint_source.invalidated_at IS NULL
            WHERE endpoint.assertion_id = NEW.to_assertion_id
          )
)
BEGIN
    SELECT RAISE(ABORT, 'assertion relation provenance mismatch');
END;

CREATE TRIGGER IF NOT EXISTS lcm_assertion_message_update
AFTER UPDATE OF content ON messages
WHEN OLD.content IS NOT NEW.content
BEGIN
    UPDATE lcm_assertion_sources
       SET invalidated_at = CAST(strftime('%s','now') AS REAL),
           invalidation_reason = 'source_updated'
     WHERE source_store_id = OLD.store_id
       AND invalidated_at IS NULL;
END;

CREATE TRIGGER IF NOT EXISTS lcm_assertion_message_delete
AFTER DELETE ON messages
BEGIN
    UPDATE lcm_assertion_sources
       SET invalidated_at = CAST(strftime('%s','now') AS REAL),
           invalidation_reason = 'source_deleted'
     WHERE source_store_id = OLD.store_id
       AND invalidated_at IS NULL;
END;

CREATE TRIGGER IF NOT EXISTS lcm_assertion_source_delete
AFTER DELETE ON lcm_assertion_sources
BEGIN
    DELETE FROM lcm_assertion_relations
     WHERE (
            source_store_id = OLD.source_store_id
        AND extraction_version = OLD.extraction_version
        AND source_content_sha256 = OLD.source_content_sha256
     )
        OR from_assertion_id IN (
            SELECT assertion_id FROM lcm_assertions
             WHERE source_store_id = OLD.source_store_id
               AND extraction_version = OLD.extraction_version
               AND source_content_sha256 = OLD.source_content_sha256
        )
        OR to_assertion_id IN (
            SELECT assertion_id FROM lcm_assertions
             WHERE source_store_id = OLD.source_store_id
               AND extraction_version = OLD.extraction_version
               AND source_content_sha256 = OLD.source_content_sha256
        );
    DELETE FROM lcm_assertions
     WHERE source_store_id = OLD.source_store_id
       AND extraction_version = OLD.extraction_version
       AND source_content_sha256 = OLD.source_content_sha256;
END;
