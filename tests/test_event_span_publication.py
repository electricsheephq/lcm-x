"""Synthetic event-span publication and rollback probes for R3a."""

import json
import re
import sqlite3
import subprocess
import time
from contextlib import closing
from datetime import datetime, timedelta, timezone
from time import perf_counter
from types import SimpleNamespace

import pytest

from hermes_lcm import runtime_identity, store
from hermes_lcm.command import chunk_message
from hermes_lcm.dag import SummaryDAG, SummaryNode
from hermes_lcm.level3_repair import repair_level3_fragments
from tests.behaviour.test_all_tools_after_compaction import (
    DAY_ONE, DAY_ONE_FACTS, DAY_TWO_FACTS, SESSION, _day_messages, _run_tools,
)
from tests.behaviour.voyage_stub import FakeClock, VoyageStub
from tests.harness import ScriptedSummarizer, engine_context, host_call, pin_char_counter, stored_rows
from tests.test_issue_667_level3_repair import _build_store, _fake_route


WRITE = (DAY_ONE + timedelta(days=4)).timestamp()
PENDING = (None, None, None)


def event_span(dag, node_id):
    return dag.connection.execute(
        "SELECT event_earliest_at, event_latest_at, event_span_state FROM summary_nodes WHERE node_id = ?",
        (node_id,),
    ).fetchone()


def publish(dag, sources, *, source_type="messages", session_id="old"):
    return dag.add_node(SummaryNode(
        session_id=session_id, depth=int(source_type == "nodes"), summary="Synthetic observation",
        source_type=source_type, source_ids=sources, created_at=WRITE + 1,
        earliest_at=WRITE, latest_at=WRITE,
    ))


def append(messages, stamp=None, *, session="old"):
    return messages.append(session, {"role": "user", "content": "Synthetic observation", "timestamp": stamp})


@pytest.fixture
def database(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "time", SimpleNamespace(time=lambda: WRITE, perf_counter=perf_counter))
    path = tmp_path / "lcm.db"
    with closing(store.MessageStore(path)) as messages, closing(SummaryDAG(path)) as dag:
        yield messages, dag


def test_timed_replay_spans_follow_each_compacted_nodes_own_lineage(tmp_path, monkeypatch):
    pin_char_counter(monkeypatch)
    ScriptedSummarizer(mode="scripted", fn=lambda *_args, **_kw: "Synthetic summary.").install(monkeypatch)
    monkeypatch.setattr(store, "time", SimpleNamespace(time=lambda: WRITE, perf_counter=perf_counter))
    days = [DAY_ONE + timedelta(days=offset) for offset in range(3)]
    view = [row for day in days for row in _day_messages(day, DAY_ONE_FACTS)[:6]]
    with engine_context(
        tmp_path, window=200_000, embeddings_enabled=False, temporal_rollups_enabled=False,
        context_threshold=0.001, fresh_tail_count=2, leaf_chunk_tokens=400, l3_truncate_tokens=64,
        summary_prefix_target_tokens=75,
    ) as engine:
        assert host_call(engine, view).compressed
        leaves = [node for node in engine._dag.get_session_nodes("S") if node.depth == 0]
        assert len(leaves) >= 2
        assert engine._condense_summary_nodes(leaves) is not None
        nodes = engine._dag.get_session_nodes("S")
        raw_events = {row["store_id"]: row["observed_at"] for row in stored_rows(engine)}
        endpoints = {}
        for node in sorted(nodes, key=lambda item: item.node_id):
            if node.source_type == "messages":
                times = [raw_events[source] for source in node.source_ids]
            else:
                times = [stamp for source in node.source_ids for stamp in endpoints[source]]
            endpoints[node.node_id] = (min(times), max(times))
            assert (node.earliest_at, node.latest_at) == (WRITE, WRITE)
        assert any(node.source_type == "nodes" and tuple(
            datetime.fromtimestamp(stamp, timezone.utc).date() for stamp in endpoints[node.node_id]
        ) == (days[0].date(), days[-1].date()) for node in nodes), nodes
        for node in nodes:
            assert event_span(engine._dag, node.node_id) == (*endpoints[node.node_id], "exact")


def test_live_span_equals_write_span(database):
    messages, dag = database
    node_id = publish(dag, [append(messages, WRITE - 1), append(messages, WRITE)])
    node = dag.get_node(node_id)
    assert (node.earliest_at, node.latest_at, node.created_at) == (WRITE, WRITE, WRITE + 1)
    columns = {row[1] for row in dag.connection.execute("PRAGMA table_info(summary_nodes)")}
    if "event_span_state" in columns:
        first, last, state = event_span(dag, node_id)
        assert abs(first - node.earliest_at) <= 1
        assert abs(last - node.latest_at) <= 1
        assert state == "exact"


def test_untimed_and_untrusted_rows_contribute_write_time(database):
    messages, dag = database
    trusted = int(DAY_ONE.timestamp())
    ids = [append(messages, stamp) for stamp in (trusted, None, 1, WRITE + 301)]
    assert event_span(dag, publish(dag, ids)) == (trusted, WRITE, "exact")


def test_utc_midnight_is_preserved_in_event_span(database):
    messages, dag = database
    midnight = DAY_ONE.replace(hour=0).timestamp()
    ids = [append(messages, stamp) for stamp in (midnight - 1, midnight + 1)]
    assert event_span(dag, publish(dag, ids)) == (midnight - 1, midnight + 1, "exact")


def test_leaf_with_missing_sources(database):
    messages, dag = database
    source = append(messages, DAY_ONE.timestamp())
    assert event_span(dag, publish(dag, [source, source, 900])) == (DAY_ONE.timestamp(), DAY_ONE.timestamp(), "partial")
    assert event_span(dag, publish(dag, [900])) == PENDING


def test_standalone_dag_without_message_table_publishes_pending(tmp_path):
    with closing(SummaryDAG(tmp_path / "lcm.db")) as dag:
        assert event_span(dag, publish(dag, [1])) == PENDING


@pytest.mark.parametrize(
    ("remaining_column", "source_ids", "expected"),
    [
        ("observed_at", [1], PENDING),
        ("timestamp", [1, 2], (WRITE, WRITE + 1, "exact")),
        ("timestamp", [1, 900], (WRITE, WRITE, "partial")),
    ],
)
def test_standalone_dag_with_missing_message_column(tmp_path, remaining_column, source_ids, expected):
    with closing(SummaryDAG(tmp_path / "lcm.db")) as dag:
        with dag.connection:
            dag.connection.execute(f"CREATE TABLE messages (store_id INTEGER PRIMARY KEY, {remaining_column} REAL)")
            dag.connection.executemany(
                f"INSERT INTO messages (store_id, {remaining_column}) VALUES (?, ?)",
                [(1, WRITE), (2, WRITE + 1)],
            )

        assert event_span(dag, publish(dag, source_ids)) == expected


def test_span_read_propagates_other_operational_errors(database, monkeypatch):
    messages, dag = database
    source = append(messages, WRITE)
    monkeypatch.setattr("hermes_lcm.dag._message_event_time_sql", lambda **_: "abs(-9223372036854775808)")

    with pytest.raises(sqlite3.OperationalError, match="integer overflow"):
        publish(dag, [source])

    assert dag.get_session_nodes("old") == []


@pytest.mark.parametrize("shape", ["exact", "pending", "partial", "missing", "all-missing"])
def test_condensation_states(database, shape):
    messages, dag = database
    start = DAY_ONE.timestamp()
    end = start + 86400
    first = publish(dag, [append(messages, start)])
    second_source = append(messages, end)
    if shape == "exact":
        children = [first, publish(dag, [second_source])]
        expected = (start, end, "exact")
    elif shape == "pending":
        children = [first, publish(dag, [900]), 900]
        expected = PENDING
    elif shape == "partial":
        children = [first, publish(dag, [second_source, 900])]
        expected = (start, end, "partial")
    elif shape == "missing":
        children = [first, 900]
        expected = (start, start, "partial")
    else:
        children = [900]
        expected = (None, None, "partial")
    assert event_span(dag, publish(dag, children, source_type="nodes")) == expected


def test_singular_observed_at_backfill_records_refresh_without_overwriting(database):
    messages, dag = database
    first = append(messages)
    highest = append(messages)
    stamp = DAY_ONE.timestamp()

    assert messages.backfill_observed_at(highest, stamp)
    assert messages.backfill_observed_at(first, stamp)
    assert not messages.backfill_observed_at(highest, stamp + 1)
    assert not messages.backfill_observed_at(900, stamp)
    assert [row["observed_at"] for row in messages.get_session_messages("old")] == [stamp, stamp]
    assert dict(dag.connection.execute(
        "SELECT key, value FROM metadata WHERE key LIKE 'r3a_event_refresh:%'"
    )) == {"r3a_event_refresh:old": str(highest)}


def test_backfill_after_rotation_marks_message_session_without_rewriting_published_span(database):
    messages, dag = database
    source = append(messages)
    node_id = publish(dag, [source])
    assert dag.reassign_session_nodes("old", "new") == 1
    published = (WRITE, WRITE, "exact")
    assert event_span(dag, node_id) == published

    stamp = DAY_ONE.timestamp()
    assert messages.backfill_observed_at_many([(source, stamp)]) == 1
    assert messages.get_session_messages("old")[0]["observed_at"] == stamp
    assert dict(dag.connection.execute(
        "SELECT key, value FROM metadata WHERE key LIKE 'r3a_event_refresh:%'"
    )) == {"r3a_event_refresh:old": str(source)}
    assert dag.get_node(node_id).session_id == "new"
    assert event_span(dag, node_id) == published
    assert event_span(dag, publish(dag, [source], session_id="new")) == (stamp, stamp, "exact")


def test_rebind_refresh_only_tracks_filled_rows_and_follows_carry_over(database):
    messages, dag = database
    stamp = DAY_ONE.timestamp()
    first, highest, already_stamped = (append(messages, observed) for observed in (None, None, stamp))
    other = append(messages, session="other")
    node_id = publish(dag, [first, highest])
    assert messages.backfill_observed_at_many([
        (highest, stamp), (first, stamp), (already_stamped, stamp + 1), (other, stamp), (900, stamp),
    ]) == 3

    def refresh():
        return dict(dag.connection.execute("SELECT key, value FROM metadata WHERE key LIKE 'r3a_event_refresh:%'"))

    assert refresh() == {"r3a_event_refresh:old": str(highest), "r3a_event_refresh:other": str(other)}
    assert messages.backfill_observed_at_many([(highest, stamp + 1)]) == 0
    assert dag.reassign_session_nodes("old", "other") == 1
    assert refresh() == {"r3a_event_refresh:other": str(other)}
    assert dag.get_node(node_id).session_id == "other"
    assert event_span(dag, node_id) == (WRITE, WRITE, "exact")


def test_rebind_refresh_keeps_highest_id_and_rolls_back_with_fill(database):
    messages, dag = database
    stamp = DAY_ONE.timestamp()
    first, second, highest = (append(messages) for _ in range(3))
    node_id = publish(dag, [first, second, highest])
    assert messages.backfill_observed_at_many([(highest, stamp), (highest, stamp + 1)]) == 1
    assert messages.backfill_observed_at_many([(first, stamp)]) == 1
    def observed():
        return {row["store_id"]: row["observed_at"] for row in messages.get_session_messages("old")}

    assert observed()[highest] == stamp
    assert dag.reassign_session_nodes("old", "new") == 1
    assert dag.reassign_session_nodes("new", "new") == 1
    assert dag.get_node(node_id).session_id == "new"
    assert dict(dag.connection.execute(
        "SELECT key, value FROM metadata WHERE key LIKE 'r3a_event_refresh:%'"
    )) == {"r3a_event_refresh:new": str(highest)}

    conn = messages.connection
    with conn:
        conn.execute("""CREATE TEMP TRIGGER fail_refresh BEFORE INSERT ON metadata
                        WHEN NEW.key = 'r3a_event_refresh:old'
                        BEGIN SELECT RAISE(ABORT, 'synthetic refresh failure'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="synthetic refresh failure"):
        messages.backfill_observed_at_many([(second, stamp)])
    assert observed()[second] is None


def test_parent_span_and_insert_exclude_an_interleaved_child_conversion(database):
    messages, dag = database
    stamp = DAY_ONE.timestamp()
    child = publish(dag, [append(messages, stamp)])
    observations = []
    with closing(sqlite3.connect(dag.db_path, timeout=0)) as conversion:
        def intervene(sql):
            if "event_latest_at" not in sql or not sql.lstrip().startswith(("SELECT", "INSERT")):
                return
            try:
                conversion.execute("UPDATE summary_nodes SET event_latest_at = ? WHERE node_id = ?", (WRITE, child))
                conversion.commit()
            except sqlite3.OperationalError as error:
                observations.append((dag.connection.in_transaction, error.sqlite_errorcode))
            else:
                observations.append((dag.connection.in_transaction, None))

        dag.connection.set_trace_callback(intervene)
        try:
            parent = publish(dag, [child], source_type="nodes")
        finally:
            dag.connection.set_trace_callback(None)
        assert observations and set(observations) == {(True, sqlite3.SQLITE_BUSY)}
        assert event_span(dag, parent) == (stamp, stamp, "exact")
        conversion.execute("UPDATE summary_nodes SET event_latest_at = ? WHERE node_id = ?", (WRITE, child))
        conversion.commit()


def test_level3_repair_preserves_published_event_spans(tmp_path, monkeypatch):
    with engine_context(tmp_path, window=200_000, session_id="s1", conversation_id="s1",
                        embeddings_enabled=False, temporal_rollups_enabled=False) as engine:
        ids = _build_store(engine)
        _fake_route(monkeypatch)
        dag = engine._dag
        before = {node: event_span(dag, node) for node in ids.values()}
        assert all(span[2] == "exact" for span in before.values())
        fragment = dag.get_node(ids["truncated"]).summary
        repair_level3_fragments(engine)
        assert dag.get_node(ids["truncated"]).summary != fragment
        assert {node: event_span(dag, node) for node in before} == before


def test_status_git_dirty_observation_changes_after_probe_timeout(tmp_path, monkeypatch):
    pin_char_counter(monkeypatch)
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (checkout / ".git").touch()
    monkeypatch.setattr("hermes_lcm.engine._PLUGIN_ROOT", checkout)
    timed_out = True

    def git_probe(args, **kwargs):
        if args[-2:] == ["status", "--porcelain"]:
            if timed_out:
                raise subprocess.TimeoutExpired(args, kwargs["timeout"])
            return subprocess.CompletedProcess(args, 0, stdout=" M synthetic.py")
        return subprocess.CompletedProcess(args, 0, stdout="")

    monkeypatch.setattr(runtime_identity, "subprocess", SimpleNamespace(
        run=git_probe, SubprocessError=subprocess.SubprocessError,
    ))
    with engine_context(tmp_path, window=200_000, embeddings_enabled=False) as engine:
        before = json.loads(engine.handle_tool_call("lcm_status", {}))
        timed_out = False
        after = json.loads(engine.handle_tool_call("lcm_status", {}))

    assert before["runtime_identity"].pop("plugin_git_dirty") is None
    assert after["runtime_identity"].pop("plugin_git_dirty") is True
    assert before == after


@pytest.mark.parametrize("replay", [False, True], ids=["live", "replay"])
def test_exposed_tool_bytes_are_independent_of_event_span_columns(tmp_path, monkeypatch, replay):
    pin_char_counter(monkeypatch)
    # Use packaged-install Git metadata. A checkout probe can time out independently of the store.
    git_identity = runtime_identity._git_runtime_identity(tmp_path)
    monkeypatch.setattr("hermes_lcm.engine._git_runtime_identity", lambda _root: git_identity)
    ScriptedSummarizer(mode="scripted", fn=lambda *_args, **_kw: "Synthetic instrument summary.").install(monkeypatch)
    write = WRITE if replay else DAY_ONE.timestamp()
    monkeypatch.setattr(store, "time", SimpleNamespace(time=lambda: write, perf_counter=perf_counter))
    monkeypatch.setattr(time, "time", lambda: WRITE)
    clock = FakeClock()
    with VoyageStub(clock=clock.now).installed(sleeper=clock.advance), engine_context(
        tmp_path, session_id=SESSION, conversation_id=SESSION, window=200_000,
        embeddings_enabled=True, embedding_provider="voyage", embedding_model="voyage-4-lite",
        temporal_rollups_enabled=False, context_threshold=0.001, fresh_tail_count=2,
        leaf_chunk_tokens=400, l3_truncate_tokens=64, summary_prefix_target_tokens=75,
    ) as engine:
        view = _day_messages(DAY_ONE, DAY_ONE_FACTS) + _day_messages(DAY_ONE + timedelta(days=1), DAY_TWO_FACTS)
        assert host_call(engine, view).compressed
        assert engine.drain_embedding_maintenance(10)
        nodes = engine._dag.get_session_nodes(SESSION)
        row = next(row for row in stored_rows(engine) if DAY_ONE_FACTS[0] in row["content"])
        leaf = next(node for node in nodes if node.depth == 0 and row["store_id"] in node.source_ids)
        parent = next((node for node in nodes if node.depth == 1 and leaf.node_id in node.source_ids), None)
        if parent is None:
            assert engine._condense_summary_nodes([leaf]) is not None
            parent = engine._dag.get_session_nodes(SESSION, depth=1)[0]
        chunk = next(chunk for chunk in chunk_message(row["store_id"], row["role"], row["content"])
                     if DAY_ONE_FACTS[0] in chunk.text)
        raw_tool = engine.handle_tool_call
        answers = []

        def capture(name, arguments):
            answer = raw_tool(name, arguments)
            # How long SQLite's log file is depends on when a background pass last copied it.
            answers.append((name, re.sub(r'"wal_size_bytes": \d+', '"wal_size_bytes": 0', answer)))
            return answer

        monkeypatch.setattr(engine, "handle_tool_call", capture)
        monkeypatch.setattr(time, "perf_counter", lambda: 0.0)
        _run_tools(engine, leaf, parent, row, chunk)
        before = answers.copy()
        answers.clear()
        conn = engine._dag.connection
        columns = {row[1] for row in conn.execute("PRAGMA table_info(summary_nodes)")}
        if "event_span_state" in columns:
            with conn:
                conn.execute("UPDATE summary_nodes SET event_earliest_at = NULL, event_latest_at = NULL, event_span_state = NULL")
        _run_tools(engine, leaf, parent, row, chunk)
        changed = [(name, previous, answer) for (name, answer), (_, previous) in zip(answers, before, strict=True)
                   if answer != previous]
        assert [name for name, _, _ in changed] == [], changed
