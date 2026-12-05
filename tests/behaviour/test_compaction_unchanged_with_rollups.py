"""Compare compaction state with and without its rollup scheduling request."""

import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from time import perf_counter
from types import SimpleNamespace

from hermes_lcm import embedding_provider, store
from hermes_lcm.tokens import count_messages_tokens
from tests.harness import ScriptedSummarizer, assistant, engine_context, pin_char_counter, prose, user

SESSION = "rollup-compaction"
INGEST_TIME = datetime(2026, 1, 12, 12, tzinfo=timezone.utc).timestamp()


def _compaction_state(path, *, stub_request):
    with engine_context(path, window=32_768, session_id=SESSION, conversation_id=SESSION) as engine:
        assert engine._config.temporal_rollups_enabled
        assert engine.drain_rollup_maintenance(10)
        schedule = engine._schedule_rollup_maintenance
        requests = []

        def schedule_rollups(scope, *args, **kwargs):
            if getattr(engine._rollup_compaction, "finishing", False):
                requests.append(scope)
                if stub_request:
                    return
            schedule(scope, *args, **kwargs)

        engine._schedule_rollup_maintenance = schedule_rollups
        view = []
        for turn in range(24):
            view.extend((user(prose(4_000, seed=2 * turn)), assistant(prose(4_000, seed=2 * turn + 1))))
        tokens = count_messages_tokens(view)
        assert engine.should_compress(tokens)
        engine.ingest(view)
        result = engine.compress(view, current_tokens=tokens)
        assert requests == [SESSION]
        assert engine.drain_rollup_maintenance(10)

        with closing(sqlite3.connect(engine._dag.db_path)) as db:
            messages = db.execute(
                "SELECT store_id, session_id, role, content, timestamp FROM messages ORDER BY store_id"
            ).fetchall()
            nodes = db.execute(
                "SELECT node_id, session_id, depth, summary, token_count, source_ids, source_type, "
                "earliest_at, latest_at FROM summary_nodes ORDER BY node_id"
            ).fetchall()
        assert messages and any(row[2] == 0 for row in nodes)
        return {
            "returned": result,
            "messages": messages,
            "nodes": nodes,
            "frontier": engine._lifecycle.get_by_conversation(SESSION).current_frontier_store_id,
            "ingest_cursor": engine._ingest_cursor,
        }


def test_compaction_unchanged_with_rollup_scheduling(tmp_path, monkeypatch):
    pin_char_counter(monkeypatch)
    ScriptedSummarizer().install(monkeypatch)
    monkeypatch.setattr(store, "time", SimpleNamespace(time=lambda: INGEST_TIME, perf_counter=perf_counter))

    def offline_fastembed():
        raise ImportError("FastEmbed unavailable in offline test")

    monkeypatch.setattr(embedding_provider, "_load_fastembed", offline_fastembed)

    with_request = _compaction_state(tmp_path / "with-request", stub_request=False)
    stubbed = _compaction_state(tmp_path / "stubbed", stub_request=True)
    assert with_request == stubbed
