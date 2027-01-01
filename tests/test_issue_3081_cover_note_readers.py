"""Reader rules for inserted and product-written cover notes on synthetic stores."""

import json
import sqlite3
import time
from contextlib import closing
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from unittest.mock import Mock, patch

import pytest

from hermes_lcm import command, day_sources, escalation, leaf_prep, recent, rollup_builder, tools
from hermes_lcm.dag import SummaryNode
from hermes_lcm.level3_repair import scan_level3_fragments
from hermes_lcm.rollup_periods import UTC_CALENDAR, parse_recent_period
from hermes_lcm.rollup_store import RollupStore
from hermes_lcm.summary_prefix import COVER_NOTE_MODEL, COVER_NOTE_PREFIX, legacy_coverage_key, verify_summary_prefix
from tests.test_issue_904_hidden_only_no_growth import engine as engine
from tests.test_prepared_merges_worker import make_engine as make_engine
from tests.test_prepared_merges_worker import prep as prep
from tests.test_prepared_merges_worker import worker as worker

DAY = date(2026, 11, 6)
STAMP = datetime(2026, 11, 6, 12, tzinfo=timezone.utc).timestamp()
NOTE = f"{COVER_NOTE_PREFIX} Stored messages for this interval."


@pytest.fixture(params=["inserted", "product"])
def insert_node(request):
    def insert(instance, *, note=False, count=1, stamp=STAMP, text="Real summary.", tokens=100):
        with instance._store.connection as conn:
            ids = [
                conn.execute(
                    "INSERT INTO messages(session_id, conversation_id, role, content, timestamp, token_estimate) "
                    "VALUES (?, ?, 'user', 'row text', ?, 100)",
                    (instance.current_session_id, instance._conversation_id, stamp),
                ).lastrowid
                for _ in range(count)
            ]
        if note and request.param == "product":
            # Use an unstored synthetic view boundary after the fixture's rows.
            # Earlier fixture leaves remain covered, and later inserts stay available.
            view = [{"role": "user", "content": f"synthetic reader fixture boundary {ids[-1]}"}]
            clock = Mock(wraps=time)
            clock.time.return_value = stamp
            previous = {node.node_id for node in instance._dag.get_session_nodes(instance.current_session_id)}
            with patch.multiple(instance._config, cover_notes_enabled=True, leaf_chunk_tokens=1,
                                fresh_tail_count=8, fresh_tail_max_tokens=0, temporal_rollups_enabled=False):
                with patch("hermes_lcm.compaction.time", clock), patch.object(
                    instance, "_get_store_id_map_for_messages",
                    side_effect=lambda rows, *args, **kwargs: {id(row): ids[-1] + 1 for row in rows},
                ):
                    instance._ingest_cursor = len(view)
                    instance.compress(view, current_tokens=100_000, force=True)
                    instance.note_turn_complete()
            fresh = [node for node in instance._dag.get_session_nodes(instance.current_session_id) if node.node_id not in previous]
            assert len(fresh) == 1
            assert fresh[0].source_ids == ids
            return fresh[0]
        node = SummaryNode(
            session_id=instance.current_session_id, depth=0, source_type="messages",
            summary=NOTE if note else text, source_ids=ids, token_count=tokens,
            source_token_count=100 * count, created_at=stamp, earliest_at=stamp, latest_at=stamp,
        )
        provenance = dict(escalation_level=0, model=COVER_NOTE_MODEL) if note else {}
        if request.param == "product":
            frontier = instance._store_complete_frontier()
            provenance["before_commit"] = lambda conn, node_id: instance._lifecycle.stage_compaction_publication(
                conn, instance._conversation_id, instance.current_session_id, node_id, frontier, ids,
            )
        return instance._dag.get_node(instance._dag.add_node(node, **provenance))

    return insert


@pytest.mark.parametrize("leaf_count,note_count", [(4, 1), (3, 2)])
def test_incremental_merges_select_only_leaves(make_engine, insert_node, monkeypatch, leaf_count, note_count):
    instance = make_engine(condensation_fanin=4, incremental_max_depth=1)
    note_ids = {insert_node(instance, note=True, stamp=STAMP + i).node_id for i in range(note_count)}
    leaf_ids = [insert_node(instance, stamp=STAMP + 10 + i, text=f"leaf {i} " * 1200).node_id
                for i in range(leaf_count)]
    model = Mock(return_value=("Condensed leaves.", 1))
    monkeypatch.setattr("hermes_lcm.engine.summarize_with_escalation", model)

    assert instance._maybe_condense() == int(leaf_count == 4)
    frontier = instance._summary_frontier_nodes()
    assert note_ids <= {node.node_id for node in frontier}
    if leaf_count == 4:
        (parent,) = [node for node in frontier if node.depth == 1]
        assert parent.source_ids == leaf_ids
        assert model.called
        assert all(COVER_NOTE_PREFIX not in call.kwargs["text"] for call in model.call_args_list)
    else:
        model.assert_not_called()


def test_sweep_merges_select_only_leaves(make_engine, insert_node):
    instance = make_engine(condensation_fanin=4)
    notes = [insert_node(instance, note=True) for _ in range(2)]
    leaves = [insert_node(instance, text=f"leaf {i}") for i in range(4)]
    assert instance._select_sweep_condensation_group([*notes, leaves[0]]) == []
    assert instance._select_sweep_condensation_group([*notes, *leaves]) == leaves


def test_prepared_merge_plan_and_model_skip_notes(make_engine, worker, prep, insert_node, monkeypatch):
    instance = make_engine(condensation_fanin=4)
    insert_node(instance, note=True, tokens=1500)
    leaves = [insert_node(instance, text=f"leaf {i} " * 1200, tokens=1500) for i in range(4)]
    job = worker(instance, start=False)
    plan = leaf_prep._plan_merges(instance, job)
    assert [[source.node_id for source in group] for group in plan] == [[node.node_id for node in leaves]]

    model = Mock(return_value=("Condensed leaves.", 1))
    monkeypatch.setattr(escalation, "summarize_with_escalation", model)
    monkeypatch.setattr(prep, "_current", lambda *_: True)
    prep._prepare_merges(replace(job, merge_plan=plan), conn=None)
    assert model.called
    assert all(COVER_NOTE_PREFIX not in call.kwargs["text"] for call in model.call_args_list)


@pytest.mark.parametrize("first_level", [False, True])
def test_rollup_model_skips_notes(engine, insert_node, first_level):
    instance, _ = engine
    instance._config.rollup_from_first_level = first_level
    scope = instance.current_session_id
    next_day = DAY + timedelta(days=1)
    leaf = insert_node(instance)
    insert_node(instance, note=True, stamp=STAMP + 60)
    insert_node(instance, note=True, stamp=STAMP + 86400)
    if not first_level:
        assert rollup_builder._daily_sources(instance._dag, scope, DAY) == [
            {"node_id": leaf.node_id, "summary": leaf.summary},
        ]
        assert rollup_builder._daily_sources(instance._dag, scope, next_day) == []
        assert rollup_builder._days_with_content(instance._dag, scope, DAY, next_day) == {str(DAY)}

    model = Mock(return_value=("Daily account.", 1))
    with closing(RollupStore(instance._store.db_path)) as store:
        assert rollup_builder.build_day(store, instance._dag, instance._config, scope, DAY, summarizer=model)
        assert not rollup_builder.build_day(store, instance._dag, instance._config, scope, next_day, summarizer=model)
    assert model.call_count == 1
    assert leaf.summary in model.call_args.args[0]
    assert COVER_NOTE_PREFIX not in model.call_args.args[0]


def test_first_level_note_day_is_uncovered(engine, insert_node):
    instance, _ = engine
    scope = instance.current_session_id
    note = insert_node(instance, note=True)
    _, end = UTC_CALENDAR.bounds("day", DAY)
    assert not rollup_builder._day_due(instance._dag.connection, instance._config, scope, DAY, end, end + timedelta(hours=2), UTC_CALENDAR)
    view = json.loads(recent.lcm_recent({"period": f"date:{DAY}"}, engine=instance))
    assert view["sections"][0]["uncovered"]["store_ids"] == note.source_ids


def test_old_day_reader_skips_note_without_source_columns():
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.execute("CREATE TABLE summary_nodes(node_id INTEGER, session_id TEXT, summary TEXT, created_at REAL)")
        conn.executemany("INSERT INTO summary_nodes VALUES (?, 'chat', ?, ?)",
                         [(1, "Real summary.", STAMP), (2, NOTE, STAMP)])
        sources = day_sources.day_sources(conn, ("chat",), STAMP - 1, STAMP + 1, cap=10)
    assert [node.node_id for node in sources.nodes] == [1]


def test_note_has_no_legacy_coverage_line(engine, insert_node):
    instance, _ = engine
    instance._config.summary_coverage_line_legacy = True
    leaf = insert_node(instance)
    note = insert_node(instance, note=True)
    assert "Covers: " not in instance._render_summary_part(leaf, persist=True)
    assert "Covers: " not in instance._render_summary_part(note, persist=True)
    assert instance._store.read_metadata_json(legacy_coverage_key(note.node_id)) is None


def test_note_renders_verifies_and_covers_its_sources(engine, insert_node):
    instance, _ = engine
    before = insert_node(instance, text="First summary.", stamp=STAMP - 1)
    note = insert_node(instance, note=True)
    after = insert_node(instance, text="Last summary.", stamp=STAMP + 1)
    assembled = instance._assemble_context(None, [], persist=False)
    rendered = next(row["content"] for row in assembled if note.summary in row["content"])
    assert rendered.count(note.summary) == 1
    assert rendered.index(before.summary) < rendered.index(note.summary) < rendered.index(after.summary)
    def verify(text):
        return verify_summary_prefix(text, instance._dag.get_node, lambda _: True)

    _, ids = verify(rendered)
    assert ids == [before.node_id, note.node_id, after.node_id]
    assert verify(rendered.replace(note.summary, note.summary[:-1] + "!")) == (None, [])
    assert instance._store_complete_node_covered(note.source_ids) == set(note.source_ids)
    described = json.loads(tools.lcm_describe({"node_id": note.node_id}, engine=instance))
    assert described["model"] == COVER_NOTE_MODEL
    assert described["escalation_level"] == 0
    assert scan_level3_fragments(instance, session_id=instance.current_session_id)["flagged"] == []
    sections, _ = recent._recent_leaf_sections(
        instance, parse_recent_period(f"date:{DAY}"), instance.current_session_id, 10,
    )
    assert [section["content"] for section in sections if section["node_id"] == note.node_id] == [note.summary]


def test_slash_status_counts_notes(engine, insert_node):
    instance, _ = engine
    assert "cover_notes:" not in command._status_text(instance)
    insert_node(instance, note=True, count=5)
    assert "cover_notes: 1 (5 messages stored without a summary)" in command._status_text(instance).splitlines()


def test_status_tool_counts_notes(engine, insert_node):
    instance, _ = engine
    assert "cover_notes" not in json.loads(tools.lcm_status({}, engine=instance))["dag"]
    insert_node(instance, note=True, count=5)
    stats = json.loads(tools.lcm_status({}, engine=instance))["dag"]
    assert stats["cover_notes"] == {"nodes": 1, "messages": 5}
    assert stats["nodes_by_escalation_level"]["0"] == 1


def test_status_ratio_excludes_note_tokens(engine, insert_node):
    instance, _ = engine
    insert_node(instance, count=4)
    before = json.loads(tools.lcm_status({}, engine=instance))["dag"]["compression_ratio"]
    note = insert_node(instance, note=True, count=2000)
    stats = json.loads(tools.lcm_status({}, engine=instance))["dag"]
    assert stats["compression_ratio"] == before == "4.0:1"
    assert stats["total_tokens"] == 100 + note.token_count


def test_status_reports_note_figures_unknown_when_their_read_fails(engine, insert_node, monkeypatch):
    instance, _ = engine
    insert_node(instance, count=4)
    insert_node(instance, note=True, count=2000)

    def refuse(_session_id):
        raise sqlite3.Error("database is locked")

    monkeypatch.setattr(instance._dag, "cover_note_stats", refuse)
    status = json.loads(tools.lcm_status({}, engine=instance))
    assert status["dag"]["compression_ratio"] == "unknown"
    assert status["dag"]["cover_notes"] == "unknown"
    assert status["store"]["messages"] > 0 and status["dag"]["total_nodes"] >= 2


def test_slash_doctor_observes_notes(engine, insert_node):
    instance, _ = engine
    assert "cover_notes:" not in command._doctor_text(instance)
    insert_node(instance, note=True, count=5)
    assert "cover_notes: 1 (5 messages stored without a summary)" in command._doctor_text(instance)


def test_summary_quality_ignores_notes(engine, insert_node):
    instance, _ = engine
    insert_node(instance, count=5)

    def quality():
        result = json.loads(tools.lcm_doctor({}, engine=instance))
        return next(check["detail"] for check in result["checks"] if check["check"] == "summary_quality")

    before = quality()
    insert_node(instance, note=True, count=2000)
    assert quality() == before
    assert before["tiny_large_source_nodes"] == before["extreme_ratio_nodes"] == 0


@pytest.mark.parametrize("limit", [{}, {"source_limit": 1500}])
def test_expand_pages_note_sources_under_sqlite_limit(engine, insert_node, limit):
    instance, _ = engine
    note = insert_node(instance, note=True, count=2000)
    leaf = insert_node(instance, count=300)
    instance._store.connection.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 999)
    recovered = []
    offset = 0
    for _ in range(10):
        page = json.loads(tools.lcm_expand({
            "node_id": note.node_id, "source_offset": offset, "max_tokens": 15_000, **limit,
        }, engine=instance))
        assert len(page["expanded"]) == 200
        recovered.extend(row["store_id"] for row in page["expanded"])
        paging = page["pagination"]
        assert paging["has_more"] is (len(recovered) < 2000)
        offset = paging["next_source_offset"]
    assert offset is None
    assert recovered == note.source_ids
    page = json.loads(tools.lcm_expand({"node_id": leaf.node_id, "max_tokens": 15_000}, engine=instance))
    assert [row["store_id"] for row in page["expanded"]] == leaf.source_ids
    assert not page["pagination"]["has_more"]


def test_embedding_discovery_and_coverage_skip_notes(engine, insert_node):
    instance, _ = engine
    path = instance._store.db_path
    leaf = insert_node(instance)
    note = insert_node(instance, note=True)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS lcm_embedding_meta(embedded_id TEXT, embedded_kind TEXT, identity_hash TEXT)")
        conn.execute("CREATE TABLE IF NOT EXISTS lcm_embedding_backfill_inflight("
                     "embedded_id TEXT, identity_hash TEXT, state TEXT, updated_at REAL)")
        count, rows = command._embedding_pending_rows(conn, "fixture", 10)
        assert (count, [row[0] for row in rows]) == (1, [leaf.node_id])
        probe = {"available": True, "provider": "fastembed", "model": "fixture"}
        assert "coverage: 0/1 summaries" in tools._embedding_readiness(instance, probe)
        conn.executemany("INSERT INTO lcm_embedding_backfill_inflight(embedded_id, identity_hash, state, updated_at) "
                         "VALUES (?, 'fixture', 'uncertain', ?)",
                         [(str(node.node_id), STAMP) for node in (note, leaf)])
        count, rows = command._embedding_authorized_uncertain_rows(conn, "fixture", 10)
        assert (count, [row[0] for row in rows]) == (1, [leaf.node_id])


def test_time_bounds_use_one_variable(engine, insert_node):
    instance, _ = engine
    ids = insert_node(instance, note=True, count=2000).source_ids
    store = instance._store
    with store.connection:
        store.connection.execute("UPDATE messages SET timestamp = ? WHERE store_id = ?", (STAMP + 42, ids[-1]))
    # Use a different arity before lowering the limit so SQLite prepares the
    # limited query again instead of reusing a cached statement.
    expected = store.get_time_bounds([*ids, 0])
    assert expected == (STAMP, STAMP + 42)
    store.connection.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 999)
    with pytest.raises(sqlite3.OperationalError, match="too many SQL variables"):
        store.get_time_bounds(ids)
    assert store.get_time_bounds_json(ids) == expected
    assert store.get_time_bounds_json([]) == (None, None)


def test_chunked_reads_preserve_batch_rows_and_order(engine, insert_node):
    instance, _ = engine
    ids = insert_node(instance, note=True, count=2000).source_ids
    ids = [*reversed(ids), ids[-1] + 1, ids[0]]
    store = instance._store
    expected = list(store.get_batch([*ids, 0]).items())
    assert len(expected) == 2000
    store.connection.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 999)
    assert list(store.get_batch_chunked(ids).items()) == expected


@pytest.mark.parametrize("note,count,batches", [(False, 501, [501]), (True, 2000, [500] * 4)])
def test_stuck_window_batches_only_a_verified_note(engine, insert_node, monkeypatch, note, count, batches):
    from hermes_lcm.stuck_window import _scan

    instance, _ = engine
    node = insert_node(instance, note=note, count=count)
    conn = instance._store.connection
    original = "Synthetic carrier original."
    with conn:
        conn.execute("UPDATE messages SET content = ? WHERE store_id = ?", (original, node.source_ids[0]))
    head = {"role": "user", "content": instance._render_summary_part(node) + "\n\n" + original}
    monkeypatch.setattr(instance, "_retained_escape_memo_strict", lambda: (True, {}))
    monkeypatch.setattr(instance, "_host_uid_lineage_key", lambda: ("fixture", None))
    monkeypatch.setattr(instance, "_identity_anchor_chain", lambda _session=None, *, strict=False: [])
    conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 999)
    trace = []
    conn.set_trace_callback(trace.append)
    try:
        assert _scan(instance, [head], [head], {}, max(node.source_ids), 0, 1) == ({}, 1, "no_boundary")
    finally:
        conn.set_trace_callback(None)
    selects = [sql.rsplit("IN (", 1)[-1] for sql in trace if "FROM messages WHERE store_id IN (" in sql]
    assert [sql.count(",") + 1 for sql in selects] == batches


def test_day_candidate_limit_counts_the_note(engine, insert_node):
    instance, _ = engine
    insert_node(instance, note=True, stamp=STAMP)
    for offset in range(1, 4):
        insert_node(instance, stamp=STAMP + offset)
    conn = instance._dag.connection
    session = instance.current_session_id
    start, end = (stamp.timestamp() for stamp in UTC_CALENDAR.bounds("day", DAY))
    with pytest.raises(OverflowError, match="bounded work limit"):
        day_sources.first_level_day_sources(conn, session, start, end, cap=3)
    assert day_sources.day_sources(conn, (session,), start, end, cap=3).uncertain


def test_incremental_merges_read_past_a_full_window_of_notes(make_engine, insert_node, monkeypatch):
    instance = make_engine(condensation_fanin=4, incremental_max_depth=1)
    for i in range(100):
        insert_node(instance, note=True, stamp=STAMP + i)
    leaf_ids = [insert_node(instance, stamp=STAMP + 100 + i, text=f"leaf {i} " * 1200).node_id
                for i in range(8)]
    model = Mock(return_value=("Condensed leaves.", 1))
    monkeypatch.setattr("hermes_lcm.engine.summarize_with_escalation", model)
    assert instance._maybe_condense() == 1
    parent, = [node for node in instance._summary_frontier_nodes() if node.depth == 1]
    assert parent.source_ids == leaf_ids[:4]
    assert COVER_NOTE_PREFIX not in model.call_args.kwargs["text"]


def test_merge_across_note_preserves_children_and_span(make_engine, insert_node, monkeypatch):
    instance = make_engine(condensation_fanin=2, incremental_max_depth=1)
    left = insert_node(instance, stamp=STAMP - 30, text="Before the note. " * 100)
    note = insert_node(instance, note=True)
    right = insert_node(instance, stamp=STAMP + 30, text="After the note. " * 100)
    model = Mock(return_value=("Condensed leaves.", 1))
    monkeypatch.setattr("hermes_lcm.engine.summarize_with_escalation", model)
    assert instance._maybe_condense() == 1
    nodes = instance._summary_frontier_nodes()
    parent, = [node for node in nodes if node.depth == 1]
    assert parent.source_ids == [left.node_id, right.node_id]
    assert (parent.earliest_at, parent.latest_at) == (left.earliest_at, right.latest_at)
    assembled = instance._assemble_context(None, [], persist=False)
    prompt = "\n".join(row["content"] for row in assembled)
    assert prompt.index(parent.summary) < prompt.index(note.summary)
