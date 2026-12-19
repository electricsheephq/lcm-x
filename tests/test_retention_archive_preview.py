"""Whole-database retention archive preview: eligibility gates, protection, and reason accounting.

The preview is read-only and answers one question the per-session `/lcm doctor retention`
cannot: which closed sessions have every raw row already covered by a leaf summary and sit
below the published frontier, aged and unprotected (coverage by summaries — not a claim
that the summary can reconstruct the rows). Every ineligible session must
carry a first-failing reason; nothing here may mutate the store.
"""

from __future__ import annotations

import time


import hermes_lcm.retention as retention
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryNode
from hermes_lcm.engine import LCMEngine

PAD = " alpha beta gamma delta" * 4
DAY = 86400.0


def _engine(db, home, session="S", conversation="conv") -> LCMEngine:
    engine = LCMEngine(
        config=LCMConfig(fresh_tail_count=2, leaf_chunk_tokens=1, database_path=str(db)),
        hermes_home=str(home),
    )
    engine.on_session_start(session, platform="cli", context_length=200_000, conversation_id=conversation)
    return engine


def _seed(engine, session, *, conversation, rows=3, days_old=100.0, covered=True, pinned=False,
          node_age_days=None, node_latest_age_days=None, frontier="high"):
    """Create one stored session with raw rows, optionally covered by a leaf summary node."""
    now = time.time()
    row_ts = now - days_old * DAY
    store = engine._store
    ids = [
        store.append(
            session,
            {"role": "user", "content": f"{session} row {i}{PAD}", "timestamp": row_ts + i},
            token_estimate=10,
            conversation_id=conversation,
        )
        for i in range(rows)
    ]
    conn = store.connection
    conn.execute("UPDATE messages SET timestamp = ? WHERE store_id IN (%s)" % ",".join("?" * len(ids)),
                 [row_ts] + ids)
    if pinned:
        conn.execute("UPDATE messages SET pinned = 1 WHERE store_id = ?", (ids[0],))
    # Release the store connection's write lock before the DAG writes on its own
    # connection; SQLite allows only one writer at a time.
    conn.commit()
    node_ts = now - (node_age_days if node_age_days is not None else days_old) * DAY
    # Real compaction stamps latest_at from the covered messages' time bounds, so a
    # freshly created node can carry an OLD latest_at (compaction.py get_time_bounds).
    latest_ts = None if node_latest_age_days is None else now - node_latest_age_days * DAY
    if covered:
        engine._dag.add_node(SummaryNode(
            session_id=session, depth=0, summary=f"{session} condensed", token_count=5,
            source_token_count=10, source_ids=list(ids), source_type="messages", created_at=node_ts,
            latest_at=latest_ts,
        ))
    conn.execute(
        "INSERT OR REPLACE INTO lcm_lifecycle_state (conversation_id, current_session_id,"
        " last_finalized_session_id, current_frontier_store_id, last_finalized_frontier_store_id)"
        " VALUES (?, ?, ?, ?, ?)",
        (conversation, session if conversation == "conv-current" else "",
         session,
         max(ids) if frontier == "high" else min(ids) if frontier == "low" else 0,
         max(ids) if frontier == "high" else min(ids) if frontier == "low" else 0),
    )
    conn.commit()
    return ids


def _counts(engine):
    return engine._store.connection.execute(
        "SELECT (SELECT COUNT(*) FROM messages), (SELECT COUNT(*) FROM summary_nodes),"
        " (SELECT COUNT(*) FROM lcm_lifecycle_state)").fetchone()


def _scan(engine, **kwargs):
    before = _counts(engine)
    result = retention.scan_archive_candidates(engine, **kwargs)
    assert _counts(engine) == before, "preview must not mutate the store"
    return result


def test_a_closed_fully_summarized_aged_session_is_the_only_candidate(tmp_path):
    engine = _engine(tmp_path / "lcm.db", tmp_path / "home")
    try:
        _seed(engine, "old-clean", conversation="conv-a")
        _seed(engine, "young", conversation="conv-b", days_old=2.0)
        _seed(engine, "uncovered", conversation="conv-c", covered=False)
        _seed(engine, "past-frontier", conversation="conv-d", frontier="low")
        _seed(engine, "no-frontier", conversation="conv-e")
        engine._store.connection.execute(
            "DELETE FROM lcm_lifecycle_state WHERE conversation_id = 'conv-e'"
        )
        engine._store.connection.commit()

        scan = _scan(engine)
        assert [c["session_id"] for c in scan["candidates"]] == ["old-clean"]
        assert scan["excluded"].get("under-age") == 1
        assert scan["excluded"].get("uncovered-rows") == 1
        assert scan["excluded"].get("rows-past-frontier") == 1
        assert scan["excluded"].get("no-published-frontier") == 1
        assert scan["candidate_messages"] == 3
        assert scan["candidate_content_bytes"] > 0
    finally:
        engine.shutdown()


def test_unicode_content_is_sized_in_utf8_bytes_not_characters(tmp_path):
    """The preview reports bytes, so multi-byte content must not read as its character count.

    SQLite LENGTH(TEXT) counts characters; LENGTH(CAST(x AS BLOB)) counts bytes. A
    fleet store is mixed-Unicode, and every operator sizing decision reads this
    number, so the SQL must measure the thing the field name promises.
    """
    engine = _engine(tmp_path / "lcm.db", tmp_path / "home")
    try:
        ids = _seed(engine, "unicode-old", conversation="conv-a")
        text = "漢字テスト内容"  # 7 characters, 21 UTF-8 bytes each row
        conn = engine._store.connection
        conn.execute("UPDATE messages SET content = ? WHERE session_id = 'unicode-old'", (text,))
        conn.commit()

        scan = _scan(engine)
        assert [c["session_id"] for c in scan["candidates"]] == ["unicode-old"]
        expected = len(text.encode("utf-8")) * len(ids)
        assert expected > len(text) * len(ids), "the fixture must exercise bytes > characters"
        assert scan["candidate_content_bytes"] == expected
        assert scan["candidates"][0]["content_bytes"] == expected
    finally:
        engine.shutdown()


def test_pinned_rows_make_a_session_ineligible(tmp_path):
    engine = _engine(tmp_path / "lcm.db", tmp_path / "home")
    try:
        _seed(engine, "pinned-old", conversation="conv-a", pinned=True)
        scan = _scan(engine)
        assert scan["candidates"] == []
        assert scan["excluded"].get("pinned-rows") == 1
    finally:
        engine.shutdown()


def test_bound_and_lifecycle_current_sessions_are_protected(tmp_path):
    db, home = tmp_path / "lcm.db", tmp_path / "home"
    engine = _engine(db, home, session="S", conversation="conv-live")
    try:
        # The engine's own bound session is protected even when it looks aged.
        _seed(engine, "S", conversation="conv-live")
        # A conversation whose lifecycle row still names the session as current is protected.
        _seed(engine, "current-role", conversation="conv-current")
        scan = _scan(engine)
        assert scan["candidates"] == []
        assert scan["excluded"].get("protected-binding") == 1
        assert scan["excluded"].get("lifecycle-current") == 1
    finally:
        engine.shutdown()


def test_sidecar_sessions_are_excluded(tmp_path):
    engine = _engine(tmp_path / "lcm.db", tmp_path / "home")
    try:
        _seed(engine, "lcm-sidecar:lane-9", conversation="conv-side")
        scan = _scan(engine)
        assert scan["candidates"] == []
        assert scan["excluded"].get("sidecar-prefix") == 1
    finally:
        engine.shutdown()


def test_a_node_newer_than_the_rows_keeps_a_session_young(tmp_path):
    engine = _engine(tmp_path / "lcm.db", tmp_path / "home")
    try:
        _seed(engine, "recently-compacted", conversation="conv-a", days_old=100.0, node_age_days=1.0)
        scan = _scan(engine)
        assert scan["candidates"] == []
        assert scan["excluded"].get("under-age") == 1
    finally:
        engine.shutdown()


def test_a_fresh_compaction_of_old_rows_keeps_a_session_young(tmp_path):
    # Compaction stamps latest_at from the covered messages' time bounds, so a node
    # created yesterday over 100-day-old rows carries an OLD latest_at and a fresh
    # created_at. The age gate must see the fresh created_at (maintainer review and
    # CodeRabbit thread on retention.py:74; the docstring promises summary activity
    # resets age).
    engine = _engine(tmp_path / "lcm.db", tmp_path / "home")
    try:
        _seed(engine, "compacted-yesterday", conversation="conv-a", days_old=100.0,
              node_age_days=1.0, node_latest_age_days=100.0)
        scan = _scan(engine)
        assert scan["candidates"] == []
        assert scan["excluded"].get("under-age") == 1
    finally:
        engine.shutdown()


def test_a_node_whose_times_are_both_old_keeps_the_session_aged(tmp_path):
    # The mirror leg: taking the newer timestamp must not launder age. A node whose
    # created_at AND latest_at are both past the threshold leaves the session eligible.
    engine = _engine(tmp_path / "lcm.db", tmp_path / "home")
    try:
        _seed(engine, "aged-and-long-compacted", conversation="conv-a", days_old=100.0,
              node_age_days=90.0, node_latest_age_days=100.0)
        scan = _scan(engine)
        assert [c["session_id"] for c in scan["candidates"]] == ["aged-and-long-compacted"]
    finally:
        engine.shutdown()


def test_assertion_source_rows_block_a_session(tmp_path):
    engine = _engine(tmp_path / "lcm.db", tmp_path / "home")
    try:
        ids = _seed(engine, "remembered", conversation="conv-a")
        # The V4 assertion tables are lazily created; presence with a reference is enough.
        engine._store.connection.execute(
            "CREATE TABLE lcm_assertion_sources (source_store_id INTEGER, extraction_version TEXT)"
        )
        engine._store.connection.execute(
            "INSERT INTO lcm_assertion_sources VALUES (?, 'v4.0')", (ids[1],))
        engine._store.connection.commit()
        scan = _scan(engine)
        assert scan["candidates"] == []
        assert scan["excluded"].get("assertion-refs") == 1
    finally:
        engine.shutdown()


def test_days_override_widens_the_candidate_set(tmp_path):
    engine = _engine(tmp_path / "lcm.db", tmp_path / "home")
    try:
        _seed(engine, "old-clean", conversation="conv-a")
        _seed(engine, "young", conversation="conv-b", days_old=2.0)
        default = _scan(engine)
        assert [c["session_id"] for c in default["candidates"]] == ["old-clean"]
        week = _scan(engine, days=1)
        assert [c["session_id"] for c in week["candidates"]] == ["old-clean", "young"]
        assert week["days"] == 1
    finally:
        engine.shutdown()


def test_preview_command_renders_read_only_output(tmp_path):
    from hermes_lcm.command import handle_lcm_command

    engine = _engine(tmp_path / "lcm.db", tmp_path / "home")
    try:
        _seed(engine, "old-clean", conversation="conv-a")
        text = handle_lcm_command("doctor retention archive", engine)
        assert "LCM doctor retention archive" in text
        assert "status: preview" in text
        assert "eligible_sessions: 1" in text
        assert "note: read-only preview" in text
        assert "footprint:" in text
        assert "db_file:" in text
        assert "externalized_payloads:" in text
        assert "no row-deleting apply ships" in text
        # The footer must not point operators at a reset that does not exist:
        # /lcm rotate is preview-only and its apply is refused (#1141).
        assert "no supported store reset" in text
        assert "only supported store reset" not in text
    finally:
        engine.shutdown()


def test_footprint_breaks_the_database_down_per_table(tmp_path):
    engine = _engine(tmp_path / "lcm.db", tmp_path / "home")
    try:
        _seed(engine, "old-clean", conversation="conv-a")
        for i in range(30):
            engine._store.append(
                "S", {"role": "user", "content": f"bulk {i} " + " pad" * 60,
                      "timestamp": time.time()},
                token_estimate=50, conversation_id="conv")
        engine._store.connection.commit()
        fp = retention.scan_db_footprint(engine)
        assert fp["error"] is None
        assert fp["db_path"] == str(tmp_path / "lcm.db")
        assert fp["page_size"] > 0 and fp["page_count"] > 0
        assert fp["file_bytes"] == fp["page_count"] * fp["page_size"]
        # dbstat is compile-time optional; either source is honest, but the
        # breakdown must appear exactly when the source claims it.
        names = {t["name"] for t in fp["tables"]}
        if fp["source"] == "dbstat":
            assert "messages" in names
            assert all(t["bytes"] == t["pages"] * fp["page_size"] for t in fp["tables"])
            assert sorted((t["pages"] for t in fp["tables"]), reverse=True)[:5] == \
                [t["pages"] for t in fp["tables"][:5]]
        else:
            assert fp["source"] == "file-only"
            assert fp["tables"] == []
        assert fp["payload_dir"]
        assert fp["payload_status"] == "ok"
    finally:
        engine.shutdown()


def test_preview_fails_closed_when_lifecycle_state_is_absent(tmp_path):
    engine = _engine(tmp_path / "lcm.db", tmp_path / "home")
    try:
        _seed(engine, "bare-old", conversation="conv-a", rows=2)
        # A store shaped before lifecycle state existed cannot prove a published
        # frontier, so nothing may be declared eligible (fail closed, no crash).
        engine._store.connection.execute("DROP TABLE lcm_lifecycle_state")
        engine._store.connection.commit()
        scan = retention.scan_archive_candidates(engine)
        assert scan["error"] is None
        assert scan["candidates"] == []
    finally:
        engine.shutdown()


def test_footprint_reports_payload_scan_failure_as_unavailable(tmp_path, monkeypatch):
    """A failed payload-store scan must read as UNKNOWN, never as an empty store."""
    from hermes_lcm import externalize
    from hermes_lcm.command import handle_lcm_command

    def _boom(*args, **kwargs):
        raise OSError("payload store unreachable")

    monkeypatch.setattr(externalize, "get_large_output_storage_dir", _boom)
    engine = _engine(tmp_path / "lcm.db", tmp_path / "home")
    try:
        _seed(engine, "old-clean", conversation="conv-a")
        fp = retention.scan_db_footprint(engine)
        assert fp["payload_status"] == "unavailable"
        assert "unreachable" in fp["payload_error"]
        # Failed-scan fields must not masquerade as measured zeros.
        assert fp["payload_dir"] == "" and fp["payload_files"] == 0
        text = handle_lcm_command("doctor retention archive", engine)
        payload_line = next(
            line for line in text.splitlines() if "externalized_payloads:" in line)
        assert payload_line.strip().startswith("externalized_payloads: unavailable")
        assert "unreachable" in payload_line
    finally:
        engine.shutdown()
