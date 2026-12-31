"""Exercise the tool set exposed at default settings after synthetic compaction.

The scripted summarizer and Voyage embedding stand-in run offline. The
shipped default embedding provider is local FastEmbed.
"""

import json
import sqlite3
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import Mock

from hermes_lcm import recent, rollup_builder, store
from hermes_lcm.command import _embedding_warmup_text, chunk_message
from hermes_lcm.db_bootstrap import join_background_stem_backfills
from hermes_lcm.embedding_maintenance import incremental_embedding_state
from hermes_lcm.summary_stamps import without_span
from tests.behaviour.voyage_stub import FakeClock, VoyageStub
from tests.harness import (
    ScriptedSummarizer, assistant, call, engine_context, host_call, pin_char_counter, prose, stored_rows, tool, user,
)

SESSION = "compacted-observations"
DAY_ONE = datetime(2026, 1, 12, 12, tzinfo=timezone.utc)
DAY_TWO = datetime(2026, 1, 13, 12, tzinfo=timezone.utc)
DAY_ONE_FACTS = ("cobalt astrolabe", "amber sextant", "violet chronometer")
DAY_TWO_FACTS = ("copper meridian", "jade telescope", "silver quadrant")
FACTS = DAY_ONE_FACTS + DAY_TWO_FACTS
PRICES = (("filter", 60), ("lens", 20))

# Empty entries require a clean response. Each nonempty entry names the exact
# response field, expected value, and why that value is expected here.
EXPECTED_DIAGNOSTICS = {
    "lcm_grep": {},
    "lcm_grep/tool_result": {},
    "lcm_grep/semantic": {
        "mode": ("semantic", "The agent explicitly requested vector search."),
        "coverage": ("full", "All eligible summary vectors fit an exact scan."),
        "degraded_to_fts": (False, "The warmed summary profile serves the query."),
    },
    "lcm_grep/hybrid": {
        "mode": ("hybrid", "The agent explicitly requested lexical and vector search."),
        "coverage": ("full", "The semantic arm scans the complete summary corpus."),
        "degraded_to_fts": (False, "Both retrieval arms are ready."),
    },
    "lcm_recall": {
        "degraded": (False, "All three recall arms can run with complete indexes."),
        "provenance.coverage": ({"fts": "ok", "summary": "full", "chunk": "full"},
                                "The small, fully indexed store fits both exact vector scans."),
        "provenance.fts_index": ("stem", "The default stem index has finished its background build."),
    },
    "lcm_recall/summary": {
        "degraded": (False, "The summary index can answer the summaries-only request."),
        "provenance.coverage": ({"summary": "full"}, "All eligible summary vectors fit an exact scan."),
        "provenance.fts_index": ("plain", "The index label stays at its initial value when FTS does not run."),
    },
    "lcm_compute": {},
    "lcm_compile_evidence": {
        "finite_coverage": (False, "A single named observation does not require enumeration."),
    },
    "lcm_evidence_pack": {},
    "lcm_recent": {
        "mode": ("rollup", "Background maintenance has built the requested UTC day."),
        "provenance.fallback": (False, "The ready daily rollup supplies the answer."),
        "rollups_covered": (1, "The requested date covers exactly one daily rollup."),
    },
    "lcm_load_session": {},
    "lcm_describe": {},
    "lcm_expand": {},
    "lcm_expand/leaf": {},
    "lcm_expand_query": {},
    "lcm_status": {
        "threshold_full_sweep.status": ("completed", "The sweep drains raw history and reaches its prefix target."),
        "threshold_full_sweep.stop_reason": (
            "summary_prefix_target_reached", "Condensation brings the synthetic prefix within its target."),
        "lifecycle_fragmentation.state_db_error": ("state database not found", "The harness has no Hermes state DB."),
    },
    "lcm_inspect": {},
    "lcm_doctor": {
        "overall": ("warnings", "The lowered compaction threshold induces the warnings below."),
        "checks[lifecycle_fragmentation].detail.state_db_error": (
            "state database not found", "The harness has no Hermes state DB.",
        ),
    },
}
EXPECTED_DOCTOR_WARNINGS = {
    "config_validation": "The synthetic compaction threshold is below the normal range.",
    "context_pressure": "The last host gate saw a transcript above that intentionally low threshold.",
}


def _day_messages(day, facts):
    rows = []
    for turn in range(7):
        rows.append(user(f"Record observation {day.day}-{turn}. " + prose(550, seed=turn)))
        if turn == 1:
            call_id = f"lookup-{day.day}"
            rows.extend([assistant("", calls=[call(call_id, name="lookup_observation")]),
                         tool(call_id, f"Instrument readout: {facts[1]}. " + prose(550),
                              name="lookup_observation")])
        fact = f"Observed {facts[turn]}. " if turn in (0, 2) else ""
        if day == DAY_ONE and turn == 0:
            fact += " ".join(f"{part} costs ${price}." for part, price in PRICES) + " "
        rows.append(assistant(fact + f"Observation {day.day}-{turn} saved. " + prose(550, seed=turn + 7)))
    return [dict(row, message_uid=f"observation-{day.day}-{i}", timestamp=day.timestamp() + i)
            for i, row in enumerate(rows)]


def _compact(engine, clock, summary_replies):
    first = _day_messages(DAY_ONE, DAY_ONE_FACTS)
    second = _day_messages(DAY_TWO, DAY_TWO_FACTS)
    for fact in FACTS:
        assert sum(fact in row["content"] for row in first + second) == 1, fact

    first_turn = host_call(engine, first)
    assert first_turn.compressed
    assert engine.drain_rollup_maintenance(10)
    clock.advance((DAY_TWO - DAY_ONE).total_seconds())
    second_turn = host_call(engine, first_turn.view + second)
    assert second_turn.compressed
    assert engine.drain_rollup_maintenance(10)

    nodes = engine._dag.get_session_nodes(SESSION, limit=100)
    leaves = [node for node in nodes if node.depth == 0]
    merged = [node for node in nodes if node.depth > 0]
    assert {node.depth for node in nodes} == {0, 1, 2}
    assert all(node.source_type == "messages" for node in leaves)
    assert all(node.source_type == "nodes" for node in merged)
    leaf_levels = [engine._dag.get_node_provenance(node.node_id)["escalation_level"] for node in leaves]
    assert set(leaf_levels) == {1}, leaf_levels
    assert Counter(without_span(node.summary) for node in leaves) == Counter(summary_replies["leaf"])
    for fact in FACTS:
        assert any(fact in node.summary for node in leaves), (fact, nodes)
    assert any(DAY_ONE_FACTS[0] in node.summary for node in merged)
    tail, _ = engine._get_session_fresh_tail(SESSION)
    assert tail
    raw_ids = {row["store_id"] for row in stored_rows(engine)}
    tail_ids = {row["store_id"] for row in tail}
    covered_ids = {source_id for node in leaves for source_id in node.source_ids}
    assert covered_ids == raw_ids - tail_ids, "the sweep left summarizable messages outside the fresh tail"
    for fact in DAY_ONE_FACTS:
        assert all(fact not in row["content"] for row in tail), fact
    return leaves, merged


def _summarize(source):
    # Copy only the planted strings in the provider prompt, including strings
    # carried by child summaries when the engine condenses them.
    facts = ", ".join(fact for fact in FACTS if fact in source)
    return f"Observation log: {facts or 'routine measurements'}.\nExpand for details about: observations"


def _assert_embedding_catchup(engine, leaves):
    db_path = engine._store.db_path
    assert engine.drain_embedding_maintenance(10)
    warmup = _embedding_warmup_text(engine)
    assert "status: ready" in warmup.splitlines(), warmup
    # A normal bind schedules catch-up after warmup. Wait for its own follow-ups.
    engine.on_session_start(SESSION, conversation_id=SESSION, context_length=200_000)
    assert engine.drain_embedding_maintenance(10), incremental_embedding_state(db_path)
    state, failures = incremental_embedding_state(db_path)
    assert state is not None and failures == 0, (state, failures)

    with closing(sqlite3.connect(db_path)) as db:
        summary_ids = Counter(row[0] for row in db.execute("SELECT embedded_id FROM lcm_embedding_vectors"))
        chunk_ids = Counter(row[0] for row in db.execute("SELECT chunk_id FROM lcm_chunk_vectors"))
        expected_chunks = Counter(
            chunk.chunk_id
            for row in db.execute("SELECT store_id, role, content FROM messages")
            for chunk in chunk_message(*row, policy="conversational")
        )
    # The summary corpus indexes leaves. The chunk corpus indexes eligible
    # chunks of original rows, including rows that now sit under summaries.
    assert summary_ids == Counter(str(node.node_id) for node in leaves), state
    assert expected_chunks and chunk_ids == expected_chunks, state


def _exact_ref(row, quote):
    start = row["content"].index(quote)
    end = start + len(quote)
    return {"exact_ref": f"lcm:{row['store_id']}:{start}-{end}", "quote": quote,
            "store_id": row["store_id"], "span_start": start, "span_end": end}


def _run_tools(engine, leaf, parent, original, chunk):
    fact = DAY_ONE_FACTS[0]
    ref = _exact_ref(original, fact)
    operands = [
        {**_exact_ref(original, f"{part} costs ${price}"), "key": part, "label": part, "value": price, "unit": "USD"}
        for part, price in PRICES
    ]
    question = "What is the difference between the filter and lens prices?"
    cases = {
        "lcm_grep": {"query": f'"{fact}"', "content_scope": "history"},
        "lcm_recall": {"query": chunk.text},
        "lcm_compute": {"question": question, "operands": operands},
        "lcm_compile_evidence": {
            "question": "Which instrument was observed?", "baseline_refs": [ref],
            "proposal": {"version": "evidence-selector-v1", "missing_facets": [], "selections": [
                {"claim_id": "observation", "facet": "answer", "exact_ref": ref["exact_ref"], "quote": fact},
            ]},
        },
        "lcm_evidence_pack": {"question": question, "baseline_refs": operands},
        "lcm_recent": {"period": f"date:{DAY_ONE.date()}"},
        "lcm_load_session": {"session_id": SESSION},
        "lcm_describe": {"node_id": parent.node_id},
        "lcm_expand": {"node_id": parent.node_id},
        "lcm_expand_query": {"prompt": "Show the instrument observation", "node_ids": [leaf.node_id],
                             "output": "evidence"},
        "lcm_status": {},
        "lcm_inspect": {},
        "lcm_doctor": {},
    }
    exposed = [schema["name"] for schema in engine.get_tool_schemas()]
    assert len(exposed) == len(cases) and set(exposed) == cases.keys(), (exposed, cases.keys())
    responses = {name: _dispatch(engine, name, cases[name]) for name in exposed}
    responses["lcm_recall/summary"] = _dispatch(
        engine, "lcm_recall", {"query": leaf.summary, "include": "summaries", "limit": 1},
    )
    responses["lcm_grep/tool_result"] = _dispatch(engine, "lcm_grep", {"query": f'"{DAY_ONE_FACTS[1]}"'})
    for mode in ("semantic", "hybrid"):
        responses[f"lcm_grep/{mode}"] = _dispatch(engine, "lcm_grep", {"query": fact, "mode": mode})
    responses["lcm_expand/leaf"] = _dispatch(engine, "lcm_expand", {"node_id": leaf.node_id})
    return responses


def _dispatch(engine, tool_name, args):
    response = json.loads(engine.handle_tool_call(tool_name, args))
    assert isinstance(response, dict) and "error" not in response, (tool_name, response)
    return response


def _diagnostic_fields(value, expected, path=""):
    if isinstance(value, dict):
        for key, item in value.items():
            field = f"{path}.{key}" if path else key
            if key == "state_db_error" and isinstance(item, str) and item.startswith("state database not found: "):
                item = "state database not found"
            if field in expected or _reports_degradation(key, item, path):
                yield field, item
            yield from _diagnostic_fields(item, expected, field)
    elif isinstance(value, list):
        for item in value:
            item_key = item["check"] if path in {"checks", "guidance"} else ""
            yield from _diagnostic_fields(item, expected, f"{path}[{item_key}]")


def _reports_degradation(key, value, path):
    if key in {"coverage", "finite_coverage", "mode", "fts_index", "rollups_covered", "overall"}:
        return True
    if key == "status":
        # Doctor statuses are validated by check name below.
        return not path.startswith(("checks[", "guidance[")) and value not in (
            "computed",       # lcm_compute, lcm_evidence_pack
            "compiled",       # lcm_compile_evidence
            "completed",      # lcm_status
            "not_requested",  # lcm_compile_evidence, lcm_compute
            "not_called",     # lcm_compile_evidence
            "valid",          # lcm_compile_evidence
            "planned",        # lcm_compute, lcm_evidence_pack
            "validated",      # lcm_compute
            "not_needed",     # lcm_evidence_pack
            "compacted",      # lcm_inspect
            "ready",          # lcm_recent
            "pass",           # lcm_status
        )
    if path == "background_leaf_prep" and key == "rejected" and isinstance(value, dict):
        return any(value.values())  # A visible table of zero counters is healthy.
    if path == "temporal_rollups" and key == "oldest_stale_age_seconds":
        return False  # The rollup counts are fixed by the fixture. The age comes from the real clock.
    if path == "preset_suggestion.provenance.metric_summary":
        return False  # Preset benchmarks describe other stores, outside this run.
    if key in {"truncation", "warning_only"} or (path == "config" and key.endswith("_timeout_ms")):
        return False  # The truncation envelope is walked below. The other fields are metadata.
    return bool(value) and (
        key in {"has_more", "remaining_sources", "retried", "fts_rerun", "context_pagination", "budget_exhausted"}
        or any(marker in key for marker in (
            "degrad", "fallback", "partial", "truncat", "error", "warn", "timeout", "unavailable",
            "clamped", "omitted", "missing", "stale", "failed", "skipped", "rejected", "dropped", "limited",
        ))
    )


def _recent_failure_details(tool_name, response, engine):
    if tool_name != "lcm_recent":
        return ""
    day_rollups = [tuple(row) for row in engine._dag.connection.execute(
        "SELECT rollup_id, period_start, status, error FROM lcm_rollups "
        "WHERE scope = ? AND period_kind = 'day' ORDER BY period_start", (SESSION,),
    )]
    return (
        f" fallback_reason={response.get('fallback_reason')!r}"
        f" incomplete_reasons={response.get('incomplete_reasons')!r}"
        f" day_rollups={day_rollups!r}"
    )


def _assert_diagnostics(responses, engine):
    assert responses.keys() == EXPECTED_DIAGNOSTICS.keys()
    unexpected = []
    for tool_name, response in responses.items():
        expected = EXPECTED_DIAGNOSTICS[tool_name]
        seen = set()
        for field, value in _diagnostic_fields(response, expected):
            if field not in expected:
                unexpected.append(f"{tool_name}.{field} unexpectedly reported {value!r}")
                continue
            wanted, reason = expected[field]
            assert type(value) is type(wanted) and value == wanted, (
                f"{tool_name}.{field} reported {value!r}; expected {wanted!r}. {reason}"
                + _recent_failure_details(tool_name, response, engine)
            )
            seen.add(field)
        assert seen == expected.keys(), (
            f"{tool_name} omitted expected fields {expected.keys() - seen}."
            + _recent_failure_details(tool_name, response, engine)
        )
    assert not unexpected, "\n".join(unexpected)


def _assert_retrieval(responses, parent, leaf, original, tool_result, chunk):
    def found_original(results, row, fact):
        return any(hit.get("store_id") == row["store_id"]
                   and fact in hit["snippet"].replace(">>>", "").replace("<<<", "") for hit in results)

    fact = DAY_ONE_FACTS[0]
    grep_hits = responses["lcm_grep"]["results"]
    assert found_original(grep_hits, original, fact), "lcm_grep missed the original message"
    assert any(hit["type"] == "summary" and hit["node_id"] == leaf.node_id and fact in hit["snippet"]
               for hit in grep_hits), "lcm_grep missed the leaf summary carrying the compacted fact"
    chunk_span = {"chunk_index": chunk.chunk_index, "char_start": chunk.char_start, "char_end": chunk.char_end}
    assert any("chunk" in hit["arms"] and hit.get("store_id") == chunk.store_id
               and hit.get("chunk_span") == chunk_span and fact in hit["snippet"]
               for hit in responses["lcm_recall"]["hits"]), "lcm_recall chunk arm missed the exact source chunk"
    assert any("summary" in hit["arms"] and hit.get("node_id") == leaf.node_id and fact in hit["snippet"]
               for hit in responses["lcm_recall/summary"]["hits"]), "lcm_recall summary arm missed the exact leaf"
    assert found_original(responses["lcm_grep/tool_result"]["results"], tool_result, DAY_ONE_FACTS[1]), (
        "lcm_grep missed the original tool result"
    )
    assert responses["lcm_grep/semantic"]["results"], "lcm_grep returned no semantic candidates"
    assert found_original(responses["lcm_grep/hybrid"]["results"], original, fact), "hybrid grep missed the fact"

    children = responses["lcm_expand"]["expanded"]
    assert [child["node_id"] for child in children] == parent.source_ids, "lcm_expand lost a merged node's source"
    assert any(child["node_id"] == leaf.node_id and fact in child["summary"] for child in children)
    expanded = responses["lcm_expand/leaf"]["expanded"]
    assert [row["store_id"] for row in expanded] == leaf.source_ids, "lcm_expand lost a leaf's source"
    assert any(row["store_id"] == original["store_id"] and row["content"] == original["content"] for row in expanded)
    for name in ("lcm_expand", "lcm_expand/leaf"):
        pagination = responses[name]["pagination"]
        assert pagination["returned_sources"] == pagination["total_sources"] == len(responses[name]["expanded"]), (
            name, pagination,
        )

    sections = responses["lcm_recent"]["sections"]
    assert any(section["period_start"] == DAY_ONE.date().isoformat() and fact in section["content"]
               for section in sections), "lcm_recent missed the fact on its UTC day"
    assert any(message["store_id"] == original["store_id"] and fact in message["content"]
               for block in responses["lcm_expand_query"]["evidence"] for message in block.get("messages", [])), (
        "lcm_expand_query evidence missed the original fact"
    )


def _assert_health(responses, rows, nodes):
    status = responses["lcm_status"]
    assert status["session_id"] == SESSION and status["store"]["messages"] == len(rows)
    assert status["dag"]["total_nodes"] == len(nodes)
    assert status["last_compression_status"] == "compacted", status["last_compression_status"]
    sweep = status["threshold_full_sweep"]
    assert sweep["summary_prefix_tokens_after"] <= sweep["summary_prefix_target_tokens"], sweep
    inspect = responses["lcm_inspect"]
    assert inspect["read_only"] is True and inspect["messages"]["total"] == len(rows)
    doctor = responses["lcm_doctor"]
    checks = {check["check"]: check for check in doctor["checks"]}
    for name, check in checks.items():
        expected = "warn" if name in EXPECTED_DOCTOR_WARNINGS else "pass"
        assert check["status"] == expected, f"lcm_doctor.checks[{name}].status: {check!r}"
    assert EXPECTED_DOCTOR_WARNINGS.keys() <= checks.keys()
    assert checks["database_integrity"]["status"] == checks["embedding_provider_health"]["status"] == "pass"
    assert checks["config_validation"]["detail"] == ["runtime context_threshold < 0.3 triggers compaction very early"]
    assert checks["context_pressure"]["detail"].endswith(
        "compaction triggers at 200 tokens (0.1% of the context window)"
    )
    assert {item["check"]: item["status"] for item in doctor["guidance"]} == dict.fromkeys(
        EXPECTED_DOCTOR_WARNINGS, "warn",
    )


def test_all_tools_after_compaction(tmp_path, monkeypatch):
    pin_char_counter(monkeypatch)
    monkeypatch.setattr(rollup_builder, "monotonic", lambda: 0.0)
    monkeypatch.setattr(recent, "monotonic", lambda: 0.0)
    summary_replies = {"leaf": [], "condensation": [], "daily rollup": []}

    def summarize(prompt, _max_tokens, **_kwargs):
        source = prompt.split("\nCONTENT:\n", 1)[1]
        if source.startswith(("[USER]:", "[ASSISTANT]:", "[TOOL RESULT ")) or " · #" in source.splitlines()[0]:
            kind = "leaf"
        elif source.startswith("[Summary node "):
            kind = "daily rollup"
        else:
            kind = "condensation"
        reply = _summarize(source)
        summary_replies[kind].append(reply)
        return reply

    ScriptedSummarizer(mode="scripted", fn=summarize).install(monkeypatch)
    store_clock = FakeClock()
    store_clock.advance(DAY_ONE.timestamp())
    # Summary time windows use persisted ingest time. Keep that clock on the
    # same UTC day as the host event timestamps without changing worker time.
    monkeypatch.setattr(store, "time", SimpleNamespace(time=store_clock.now, perf_counter=perf_counter))
    clock = FakeClock()
    with VoyageStub(clock=clock.now).installed(sleeper=clock.advance), engine_context(
        tmp_path, session_id=SESSION, conversation_id=SESSION, window=200_000,
        # Explicitly opt in to Voyage with its plain summary model. Chunk
        # recall also uses the Voyage stand-in, through its contextual route.
        embeddings_enabled=True, embedding_provider="voyage", embedding_model="voyage-4-lite",
        context_threshold=0.001,  # Trigger the normal pressure gate with short synthetic turns.
        fresh_tail_count=2,  # Keep the latest turn fresh while allowing both days to compact.
        leaf_chunk_tokens=400,  # Produce enough small leaves to reach the default merge fan-in.
        l3_truncate_tokens=64,  # Put each leaf above the verbatim-source shortcut.
        summary_prefix_target_tokens=75,  # Leave room for the condensed prefix to finish the sweep.
    ) as engine:
        # Finish the bind pass before any leaves are published. Each compaction
        # then gets its own maintenance pass before more leaves can stale a day.
        assert engine.drain_rollup_maintenance(10)
        leaves, merged = _compact(engine, store_clock, summary_replies)
        _assert_embedding_catchup(engine, leaves)
        assert engine.drain_rollup_maintenance(10)
        join_background_stem_backfills(timeout=5)
        fact = DAY_ONE_FACTS[0]
        # Open the first merged ancestor, then its leaf, as an agent would.
        parent = next(node for node in merged if node.depth == 1 and fact in node.summary)
        leaf = next(node for node in leaves if node.node_id in parent.source_ids and fact in node.summary)
        rows = stored_rows(engine)
        for day, facts in ((DAY_ONE, DAY_ONE_FACTS), (DAY_TWO, DAY_TWO_FACTS)):
            for planted_fact in facts:
                row, = [row for row in rows if planted_fact in row["content"]]
                assert datetime.fromtimestamp(row["timestamp"], timezone.utc).date() == day.date(), planted_fact
        original, = [row for row in rows if fact in row["content"]]
        tool_result, = [row for row in rows if row["role"] == "tool" and DAY_ONE_FACTS[1] in row["content"]]
        assert original["store_id"] in leaf.source_ids
        # The Voyage stand-in hashes the exact text. Both recall queries reuse
        # the indexed text so their matching vectors are identical.
        chunk, = [chunk for chunk in chunk_message(original["store_id"], original["role"], original["content"])
                  if fact in chunk.text]
        assert chunk.text == chunk.text.strip()
        responses = _run_tools(engine, leaf, parent, original, chunk)
        _assert_diagnostics(responses, engine)
        _assert_retrieval(responses, parent, leaf, original, tool_result, chunk)
        _assert_health(responses, rows, leaves + merged)

        load = responses["lcm_load_session"]
        assert load["total_messages"] == load["returned_messages"] == len(rows)
        assert [row["content"] for row in load["messages"]] == [row["content"] for row in rows]
        describe = responses["lcm_describe"]
        assert (describe["node_id"], describe["source_type"], describe["num_sources"]) == (
            parent.node_id, "nodes", len(parent.source_ids),
        )
        compute = responses["lcm_compute"]
        assert compute["status"] == "computed" and compute["trace"]["result"] == "$40"
        pack = responses["lcm_evidence_pack"]
        assert pack["status"] == "computed" and pack["computation"]["result"] == "$40"
        compiled = responses["lcm_compile_evidence"]
        assert compiled["status"] == "compiled" and any(
            item["store_id"] == original["store_id"] and item["quote"] == fact for item in compiled["evidence"]
        )


def test_grep_reports_summary_search_failure(tmp_path, monkeypatch):
    failure = "synthetic summary search failure"
    with engine_context(tmp_path, session_id=SESSION, window=200_000, embeddings_enabled=False) as engine:
        search = Mock(side_effect=RuntimeError(failure))
        monkeypatch.setattr(engine._dag, "search", search)
        response = _dispatch(engine, "lcm_grep", {"query": DAY_ONE_FACTS[0]})
        search.assert_called()
        assert response["summary_search_error"] == failure
