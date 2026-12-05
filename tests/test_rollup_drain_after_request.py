import json
from datetime import datetime, timedelta, timezone
from time import perf_counter
from types import SimpleNamespace

from hermes_lcm import maintenance_scheduler, recent, rollup_builder, store
from hermes_lcm.dag import SummaryNode
from tests.harness import engine_context, pin_char_counter


def test_drain_finishes_closed_days_after_a_pass_spends_its_time_budget(tmp_path, monkeypatch):
    session = "rollup-drain"
    newer = datetime.now(timezone.utc).replace(hour=12, minute=0, second=0, microsecond=0) - timedelta(days=3)
    older = newer - timedelta(days=1)
    budget_ms = 5_000
    elapsed = 0.0
    ingest_time = 0.0

    def summarize(text, **_kwargs):
        nonlocal elapsed
        if "newer leaf" in text:
            elapsed += budget_ms / 1000
        return "daily rollup fixture", 4

    pin_char_counter(monkeypatch)
    monkeypatch.setattr(rollup_builder, "monotonic", lambda: elapsed)
    monkeypatch.setattr(rollup_builder, "summarize_with_escalation", summarize)
    monkeypatch.setattr(recent, "monotonic", lambda: 0.0)
    monkeypatch.setattr(store, "time", SimpleNamespace(time=lambda: ingest_time, perf_counter=perf_counter))

    scheduler = maintenance_scheduler._ROLLUP_MAINTENANCE_SCHEDULER
    with engine_context(tmp_path, embeddings_enabled=False, rollup_maintenance_budget_ms=budget_ms) as engine:
        # Keep the worker from starting until the two days and the coalesced
        # bind and post-compaction requests are visible to the same pass.
        with scheduler._condition:
            for when, content in ((older, "older leaf"), (newer, "newer leaf")):
                ingest_time = when.timestamp()
                source_id = engine._store.append(session, {"role": "user", "content": content})
                engine._dag.add_node(SummaryNode(
                    session_id=session, depth=0, summary=content, token_count=4,
                    source_token_count=8, source_ids=[source_id], source_type="messages",
                    created_at=ingest_time, earliest_at=ingest_time, latest_at=ingest_time,
                ))
            engine.on_session_start(session, conversation_id=session, context_length=32_768)
            engine._schedule_rollup_maintenance(session, after_compaction=True)
        assert engine.drain_rollup_maintenance(10)

        rows = engine._dag.connection.execute(
            "SELECT period_start, status FROM lcm_rollups WHERE scope=? AND period_kind='day'",
            (session,),
        )
        states = dict(rows)
        assert states[newer.date().isoformat()] == "ready"
        result = json.loads(engine.handle_tool_call("lcm_recent", {"period": f"date:{older.date()}"}))
        assert result["mode"] == "rollup", (states, result.get("fallback_reason"))
