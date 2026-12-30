"""Recognize old summary prefixes on replay without adding a new line or writing metadata."""

import sqlite3
import json
from contextlib import closing, contextmanager
from copy import deepcopy

import pytest

from hermes_lcm import summary_prefix
from hermes_lcm.command import _delete_clean_candidates_atomically
from hermes_lcm.dag import SummaryNode
from hermes_lcm.head_copy import _verify_marked_head_copy
from hermes_lcm.summary_prefix import _short_summary_part_text, _summary_part_text
from tests.harness import pin_char_counter
from tests.test_issue_581_582_store_complete_survival import _engine, _rows, _turn, summaries  # noqa: F401


SYSTEM = {"role": "system", "content": "Synthetic system prompt."}
BODY = "Earlier turns.\nExpand for details about: turns"
EPOCH = 1795503900  # 2026-11-24 07:05 UTC


@contextmanager
def _open(home, *, enabled=True, zone="UTC", **settings):
    settings.setdefault("summary_coverage_line", False)  # Simulate summaries made before the switch.
    engine = _engine(home, embeddings_enabled=False, temporal_rollups_enabled=False,
                     dynamic_leaf_chunk_enabled=False, survival_fit=False,
                     incremental_max_depth=0, summary_time_zone=zone, **settings)
    engine._hermes_home = engine._store._hermes_home = str(home)
    engine._config.summary_coverage_line_legacy = enabled
    try:
        yield engine
    finally:
        engine.shutdown()


def _node(engine, ids, *, body=BODY, depth=0, session="S"):
    return engine._dag.add_node(SummaryNode(
        session_id=session, depth=depth, summary=body, token_count=12,
        source_type="nodes" if depth else "messages", source_ids=list(ids), expand_hint="turns",
    ))


def _append(engine, content, timestamp=None, role="user", *, session="S"):
    return engine._store.append(session, {"role": role, "content": content, "timestamp": timestamp}, conversation_id="conv")


def _entry(engine, node_id):
    return engine._store.read_metadata_json(f"legacy_coverage_line:{node_id}")


def _head(engine, view):
    return next(row["content"] for row in view if engine._verified_lcm_summary_prefix(row["content"])[1])


def _with_line(text, line):
    header, body = text.split("\n", 1)
    return f"{header}\n{line}\n{body}"


@pytest.mark.parametrize("shape", ["observed-and-saved", "unknown", "stored", "no-sources"])
def test_assembly_preserves_stored_rows_and_body(tmp_path, shape):
    with _open(tmp_path, zone="Asia/Kolkata") as engine:
        observed = _append(engine, "Host time", EPOCH)
        saved = _append(engine, "Save time", role="assistant")
        conn = engine._store.connection
        conn.execute("UPDATE messages SET timestamp=? WHERE store_id=?", (EPOCH + 60, saved))
        stored = f"Covers: 2026-11-24 07:05 to 2026-11-24 07:06 (#{observed} to #{saved})"
        body = f"{stored}\n{BODY}" if shape == "stored" else BODY
        ids = [] if shape == "no-sources" else [observed, saved]
        if shape == "unknown":
            conn.execute("UPDATE messages SET timestamp='unknown', observed_at=NULL")
        conn.commit()
        node_id = _node(engine, ids, body=body)
        node = engine._dag.get_node(node_id)
        rows = _rows(engine)
        rendered = _head(engine, engine._assemble_context(SYSTEM, []))

        assert rendered == _summary_part_text(node)
        assert _entry(engine, node_id) is None
        assert engine._dag.get_node(node_id).summary == body
        assert _rows(engine) == rows


def _old_entry(engine, node_id):
    node = engine._dag.get_node(node_id)
    line = f"Covers: time unknown (#{node.source_ids[0]} to #{node.source_ids[-1]})."
    entry = dict(line=line, zone="UTC", summary_sha256=summary_prefix.legacy_summary_digest(node))
    engine._store.write_metadata_json([summary_prefix.legacy_coverage_key(node_id)], json.dumps(entry))
    return line


@pytest.mark.parametrize("system", [None, SYSTEM])
def test_held_prefix_is_recognized_after_upgrade(tmp_path, system, monkeypatch, summaries):  # noqa: F811
    pin_char_counter(monkeypatch)
    with _open(tmp_path) as engine:
        # Issue the old form during assembly so the stored emission proof also covers that exact prefix.
        def legacy(node, *, persist=False, trial_lines=None):
            return _with_line(_summary_part_text(node), _old_entry(engine, node.node_id))

        monkeypatch.setattr(engine, "_render_summary_part", legacy)
        view = _compress(engine, ([system] if system else []) + _turns(0, 7))
        held = _head(engine, view)
        node_id = engine._verified_lcm_summary_prefix(held)[1][0]
        line = _entry(engine, node_id)["line"]
        assert line in held
        before = _rows(engine)
    with _open(tmp_path) as engine:
        assert engine._verified_lcm_summary_prefix(held)[0] == len(held)
        engine.ingest(deepcopy(view))
        assert _rows(engine) == before
        assert line not in engine._render_summary_part(engine._dag.get_node(node_id), persist=True)
        assert _entry(engine, node_id)["line"] == line


def _turns(start, stop):
    return [row for i in range(start, stop) for row in _turn(f"turn-{i}", EPOCH + 60 * i)]


def _compress(engine, view):
    result = engine.compress(deepcopy(view), current_tokens=24_000, force=True)
    assert engine.last_compression_status == "compacted"
    engine.note_turn_complete()
    return result


@pytest.mark.parametrize("path", ["doctor", "dag", "below-depth"])
def test_delete_removes_only_the_target_nodes_coverage_entries(tmp_path, path):
    with _open(tmp_path) as engine:
        source = _append(engine, "Covered", EPOCH, session="OLD")
        leaf = _node(engine, [source], session="OLD")
        parent = _node(engine, [leaf], session="OLD", depth=1)
        kept = _node(engine, [_append(engine, "Kept", EPOCH)])
        for node_id in (leaf, parent, kept):
            _old_entry(engine, node_id)
            assert _entry(engine, node_id) is not None

        if path == "doctor":
            assert _delete_clean_candidates_atomically(engine, {"OLD"})["nodes_deleted"] == 2
        elif path == "dag":
            assert engine._dag.delete_session_nodes("OLD") == 2
        else:
            assert engine._dag.delete_below_depth("OLD", 1) == 1

        assert _entry(engine, leaf) is None
        assert (_entry(engine, parent) is not None) is (path == "below-depth")
        assert _entry(engine, kept) is not None


def test_disabled_bare_reconciliation_and_compaction_skip_coverage_reads(tmp_path, monkeypatch, summaries):  # noqa: F811
    pin_char_counter(monkeypatch)
    with _open(tmp_path, enabled=False) as engine:
        first = _compress(engine, [SYSTEM, *_turns(0, 7)])
        assert "\nCovers: " not in _head(engine, first)
        statements = []
        engine._store.connection.set_trace_callback(statements.append)
        try:
            replay = first + _turns(7, 12)
            engine.ingest(deepcopy(replay))
            second = _compress(engine, replay)
            assert "\nCovers: " not in _head(engine, second)
        finally:
            engine._store.connection.set_trace_callback(None)
        assert any("SELECT" in sql and "messages" in sql for sql in statements)
        assert not [sql for sql in statements if "SELECT" in sql and "legacy_coverage_line:" in sql]


def test_stored_copy_offsets_with_and_without_entry(tmp_path):
    with _open(tmp_path) as engine:
        source_id = _append(engine, "Covered", EPOCH)
        node_id = _node(engine, [source_id])
        plain_node = engine._dag.get_node(node_id)
        text = "Current request."
        original = _append(engine, text, EPOCH + 1)
        plain = _summary_part_text(plain_node)
        line = f"Covers: time unknown (#{source_id} to #{source_id})."
        short = _short_summary_part_text(plain_node)
        assert short is not None
        forms = (plain, short, _with_line(plain, line), _with_line(short, line))
        copies = [_append(engine, prefix + "\n\n" + text, EPOCH + 1) for prefix in forms]
        rows = engine._store.get_batch(copies)
        assert _verify_marked_head_copy(engine._store.connection, rows[copies[0]]) == (len(plain), original, [node_id])
        assert _verify_marked_head_copy(engine._store.connection, rows[copies[2]]) is None
        assert _old_entry(engine, node_id) == line
        uri = engine._store.db_path.resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as conn:
            conn.execute("PRAGMA query_only=ON")
            for prefix, copy in zip(forms, copies):
                # The matched string offset is also the byte count for these ASCII prefixes.
                match = _verify_marked_head_copy(conn, rows[copy])
                assert match == (len(prefix.encode()), original, [node_id])
                assert rows[copy]["content"][match[0] + 2:] == text
                assert engine._generated_context_carrier_remainder(rows[copy]) == text
        assert engine._matches_overflow_summary_head(plain, forms[2])
        assert not engine._matches_overflow_summary_head(plain, forms[2].replace("Earlier", "Changed"))
