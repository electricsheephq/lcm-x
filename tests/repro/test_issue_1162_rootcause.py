"""Synthetic #1162 trace and independent variations on the foreground path."""

import hashlib
import logging
import time
from collections import Counter

import pytest

from hermes_lcm import escalation, tools
from hermes_lcm.dag import SummaryNode
from hermes_lcm.engine import LCMEngine
from hermes_lcm.tokens import count_messages_tokens, count_tokens
from tests.differential.cases import FLEET, call
from tests.harness import make_engine
from tests.repro import test_issue_1162_repro as original
from tests.test_host_uid_shadow import _state_db
from tests.test_issue_1286_cleanup_rewrite_proof import Host


HOST_TOKENS = 785_216
SUMMARY = "The older turns discussed the synthetic task."
LOG_PREFIXES = (
    "LCM compaction ", "LCM retained-occurrence fallback", "LCM durable commit proof ",
)


def _show_log(caplog):
    for record in caplog.records:
        message = record.getMessage()
        if message.startswith(LOG_PREFIXES):
            print(message)


def _raw_occurrences(view, result):
    def key(row):
        return (row.get("role"), row.get("content"), row.get("timestamp"), row.get("tool_call_id"))

    inbound = set(map(key, view))
    occurrences = Counter(key(row) for row in result if key(row) in inbound)
    return hashlib.sha256(repr(sorted(occurrences.items(), key=repr)).encode()).hexdigest()[:16]


def test_original_leaf_trace(tmp_path, monkeypatch, caplog, capsys):
    published = []
    advance = LCMEngine._advance_after_leaf
    compress = LCMEngine.compress

    def trace_leaf(engine, state, leaf, sweep_step_done):
        response = advance(engine, state, leaf, sweep_step_done)
        if response[0] != "return":
            published.append((
                tuple(leaf.node.source_ids), tuple(leaf.compacted_chunk), leaf.summary_text,
                leaf.level, leaf.selected_raw_len, state.estimated_active_tokens,
            ))
        return response

    def trace_pass(engine, view, *args, **kwargs):
        stored_before = engine._store.get_session_messages("S", limit=2_000)
        result = compress(engine, view, *args, **kwargs)
        assert engine._store.get_session_messages("S", limit=2_000) == stored_before
        output = "\n".join(row.get("content") or "" for row in result)
        with capsys.disabled():
            for ids, rows, summary, level, removed, estimate in published:
                print(f"trace leaf ids={ids} labels={[r['content'][:20] for r in rows]} "
                      f"raw_present={[r['content'] in output for r in rows]} "
                      f"summary_present={summary in output} output_tokens={count_tokens(summary)} level={level} "
                      f"removed={removed} estimate={estimate}")
            print(f"host progress flag={getattr(engine, '_last_compression_made_progress', 'unsupported by stub')}")
            print(f"trace raw occurrences={_raw_occurrences(view, result)}")
        assert [removed for _, _, _, _, removed, _ in published] == [0, 0, 2, 2]
        assert [summary in output for _, _, summary, _, _, _ in published] == [False, True, True, True]
        assert [[row["content"] in output for row in rows] for _, rows, _, _, _, _ in published] == [
            [True], [False], [False, False], [False, False],
        ]
        return result

    monkeypatch.setattr(LCMEngine, "_advance_after_leaf", trace_leaf)
    monkeypatch.setattr(LCMEngine, "compress", trace_pass)
    original.test_retained_escape_compaction_counts(tmp_path, monkeypatch, caplog, capsys)
    assert [entry[0] for entry in published] == [(1,), (2,), (3, 4), (5, 6)]


@pytest.mark.parametrize("case", [
    "default-tail", "eleven-fast", "eleven-slow", "eleven-filtered", "eleven-filtered-mixed",
    "eleven-timeout",
])
def test_followup_variants(case, tmp_path, monkeypatch, caplog, capsys):
    # Advance only the provider time, following the repository foreground budget tests.
    clock = time.monotonic
    elapsed = 0
    calls = []
    provider_seconds = {
        "eleven-slow": 25, "eleven-filtered": 16, "eleven-filtered-mixed": 13, "eleven-timeout": 16,
    }.get(case, 0)
    filtered = case.startswith("eleven-filtered")

    def provider(prompt, max_tokens, **kwargs):
        nonlocal elapsed
        calls.append(max_tokens)
        elapsed += provider_seconds
        if filtered and "hidden occurrence" in prompt:
            raise escalation.SummaryContentFilterError("content_filter")
        if case == "eleven-timeout" and "hidden occurrence" in prompt:
            raise TimeoutError("synthetic summary timeout")
        if case == "eleven-filtered-mixed" and "retained occurrence" in prompt:
            return "\n".join(row["content"][:len(row["content"]) // 2] for row in retained)
        return SUMMARY

    monkeypatch.setattr(time, "monotonic", lambda: clock() + elapsed)
    monkeypatch.setattr(escalation, "_invoke_summary_llm", provider)

    _state_db(tmp_path, [("S", None, None)])
    many = case != "default-tail"
    # A small leaf budget exposes the walk's boundary between retained and hidden rows.
    overrides = {"leaf_chunk_tokens": 1024} if many else {}
    engine = make_engine(tmp_path, temporal_rollups_enabled=False, **overrides)
    engine._hermes_home = str(tmp_path)
    engine._store._hermes_home = str(tmp_path)
    try:
        engine.on_session_start("S", platform="cli", conversation_id="conv", context_length=1_000_000)
        retained = [
            original._message(f"retained occurrence {i}", 90 if many else 1200, message_uid=f"retained-{i}")
            for i in range(11 if many else 1)
        ]
        hidden = original._message("hidden occurrence", 1100)
        raw = [
            original._message(f"visible row {i}", 270, role="assistant" if i % 2 else "user")
            for i in range(1002 - len(retained))
        ]
        view = [*raw, *map(dict, retained)]
        engine.ingest([*retained, hidden, *raw])
        engine._ingest_cursor = len(view)
        stored_before = engine._store.get_session_messages("S", limit=2_000)
        frontier_before = engine._store_complete_frontier()
        with caplog.at_level(logging.INFO, logger="hermes_lcm"):
            result = engine.compress(view, current_tokens=HOST_TOKENS, focus_topic="synthetic")
        nodes = sorted(engine._dag.get_session_nodes("S"), key=lambda node: node.node_id)
        pairs = [(node.source_token_count, node.token_count, len(node.source_ids)) for node in nodes]
        status = engine.get_status()["threshold_full_sweep"]
        escaped = len(engine._compress_escaped)
        stored_after = engine._store.get_session_messages("S", limit=2_000)
        log_lines = [record.getMessage() for record in caplog.records]
        rekey_refused = any(line.startswith("LCM durable commit proof not re-keyed") for line in log_lines)
        with capsys.disabled():
            print(f"variant={case} messages={len(view)}→{len(result)} "
                  f"tokens={count_messages_tokens(view)}→{count_messages_tokens(result)} "
                  f"leaves={status['leaf_passes']} nodes={len(nodes)} escaped={escaped} calls={len(calls)} "
                  f"reason={status['stop_reason']} rekey_refused={rekey_refused} "
                  f"stored={len(stored_before)}→{len(stored_after)} frontier={engine._store_complete_frontier()} "
                  f"raw={_raw_occurrences(view, result)}")
            print(f"source/output tokens and source IDs={pairs}")
            _show_log(caplog)
        assert escaped == len(retained)
        assert not rekey_refused
        assert stored_before == stored_after
        if case == "eleven-timeout":
            assert status["stop_reason"] == "summary_result_rejected"
            assert result == view
        elif provider_seconds:
            assert status["stop_reason"] == "soft_target_reached"
            assert pairs[0][0] == 0 and pairs[0][2] == 11
        if filtered:
            assert any("1 level 3 leaves" in line for line in log_lines)
        if case in {"eleven-slow", "eleven-filtered"}:
            assert result == view
        if case == "eleven-filtered-mixed":
            assert 0 < len(result) < len(view)
            for row in retained:
                assert sum(message.get("content") == row["content"] for message in result) == 1
            assert engine._store_complete_frontier() > frontier_before
            assert len(engine._store.get_batch([sid for node in nodes for sid in node.source_ids])) == 15
            hidden_leaf = next(node for node in nodes if len(node.source_ids) == 1)
            expanded, _ = tools._expand_message_sources(engine, hidden_leaf, 2_000)
            assert [row["content"] for row in expanded] == [hidden["content"]]
            assert count_messages_tokens(result) <= count_messages_tokens(view)
    finally:
        engine.shutdown()


def test_rekey_refusal_on_warm_ingest(tmp_path, monkeypatch, caplog, capsys):
    monkeypatch.setattr(escalation, "_invoke_summary_llm", lambda *args, **kwargs: SUMMARY)
    host = Host(tmp_path)
    try:
        for _ in range(6):
            host.turn()
        host.compact()
        prior = host.engine._durable_commit_proof_payload()
        assert prior is not None
        edited = []
        for _ in range(11):
            host.turn()
            edited.append(len(host.live) - 2)
        for number, index in enumerate(edited):
            host.live[index:index + 2] = [
                {"role": "user", "timestamp": host.stamp(), "content": f"Edited request {number}"},
                {"role": "assistant", "content": f"Unstamped replacement reply {number}"},
            ]
        with caplog.at_level(logging.INFO, logger="hermes_lcm"):
            host.turn()
        stored_users = sum(host.count(f"Edited request {i}") for i in range(11))
        stored_replies = sum(host.count(f"Unstamped replacement reply {i}") for i in range(11))
        proof_retained = host.engine._durable_commit_proof_payload() == prior
        with capsys.disabled():
            _show_log(caplog)
            print(f"proof retained={proof_retained} stored edited users={stored_users} "
                  f"stored edited replies={stored_replies}")
        assert "LCM durable commit proof not re-keyed: 11 host rows have no stored occurrence" in caplog.text
        assert (stored_users, stored_replies, proof_retained) == (11, 0, True)
    finally:
        host.close()


@pytest.mark.parametrize(("shape", "window", "fleet", "initially_visible"), [
    ("hidden", 16_000, False, False),
    ("mixed", 16_000, True, False),
    ("duplicates", 16_000, False, True),
    ("different-stamps", 16_000, False, False),
    ("sequential-tools", 16_000, False, True),
    ("parallel-tools", 1_000_000, True, True),
    ("orphan-tool", 16_000, False, False),
    ("cold", 1_000_000, True, True),
])
def test_retained_leaf_rendering(shape, window, fleet, initially_visible, tmp_path, capsys):
    """Keep provenance when omitting a leaf, then render it when a source leaves."""
    overrides = dict(FLEET) if fleet else {}
    # Rollup maintenance runs on its own thread after the session binds; keep it
    # off so the dump comparisons below see only what assembly itself writes.
    overrides["temporal_rollups_enabled"] = False
    source = {"role": "user", "content": "The stored objective.", "timestamp": 10.0}
    same = {**source, "timestamp": 11.0}
    tail = {"role": "user", "content": "My latest request.", "timestamp": 20.0}
    system = {"role": "system", "content": "Synthetic system prompt."}
    if shape in {"sequential-tools", "parallel-tools", "orphan-tool"}:
        results = [{"role": "tool", "content": f"Result {cid}.", "tool_name": "probe", "tool_call_id": cid}
                   for cid in ("one", "two")]
        calls = [{"role": "assistant", "content": "", "tool_calls": [call(cid)]} for cid in ("one", "two")]
        group = [calls[0], results[0], calls[1], results[1]]
        if shape == "parallel-tools":
            group = [{"role": "assistant", "content": "", "tool_calls": [call("one"), call("two")]}, *results]
        stored = [source, *group]
        visible = [source, results[0]] if shape == "orphan-tool" else stored
    elif shape in {"duplicates", "different-stamps"}:
        stored = [source, same]
        visible = stored if shape == "duplicates" else [same]
    elif shape == "mixed":
        stored = [source, {**same, "content": "Hidden durable source."}]
        visible = [source]
    else:
        stored = [source]
        visible = [] if shape == "hidden" else stored

    def open_session():
        return make_engine(tmp_path, window=window, conversation_id="conv", **overrides)

    engine = open_session()
    try:
        engine.ingest([*stored, tail])
        before = engine._store.get_session_messages("S")
        source_ids = [row["store_id"] for row in before[:-1]]
        assert len(source_ids) == len(stored)
        node_id = engine._dag.add_node(SummaryNode(session_id="S", summary=SUMMARY, token_count=12,
                                                  source_ids=source_ids))
        escaped = before[:len(stored)] if shape != "mixed" else before[:1]
        if shape != "hidden":
            engine._record_retained_escape([(row["store_id"], row["role"], "shown") for row in escaped])
        if shape == "cold":
            engine.shutdown()
            engine = open_session()

        trial_before = list(engine._store.connection.iterdump())
        dag_before = list(engine._dag.connection.iterdump())
        view = [*map(dict, visible), dict(tail)]
        trial = engine._assemble_context(system, view, persist=False)
        assert list(engine._store.connection.iterdump()) == trial_before
        assert list(engine._dag.connection.iterdump()) == dag_before
        active = engine._assemble_context(system, view)
        later = engine._assemble_context(system, [tail])
        assert engine._store.get_session_messages("S") == before
        assert engine._dag.get_node(node_id).source_ids == source_ids
        assert tail["content"] in active[-1]["content"]
        if initially_visible and shape != "cold":
            assert active[1:] == view or active[2:] == view
        if shape in {"sequential-tools", "parallel-tools"}:
            assert [row["tool_call_id"] for row in active if row["role"] == "tool"] == ["one", "two"]
        if shape == "orphan-tool":
            assert not any(row["role"] == "tool" for row in active)
        assert count_messages_tokens(active) <= window
        assert count_messages_tokens(later) <= window
        rendered = [any(SUMMARY in (row.get("content") or "") for row in output)
                    for output in (trial, active, later)]
        with capsys.disabled():
            print(f"assembly={shape} window={window} fleet={fleet} "
                  f"messages={len(view) + 1}→{len(active)}→{len(later)} "
                  f"tokens={count_messages_tokens([system, *view])}→{count_messages_tokens(active)}"
                  f"→{count_messages_tokens(later)} leaves=1 stored={len(before)}→{len(before)} rendered={rendered} "
                  f"raw={_raw_occurrences(view, active)}/{_raw_occurrences(view, later)}")
        assert rendered == [not initially_visible, not initially_visible, True]
    finally:
        engine.shutdown()
