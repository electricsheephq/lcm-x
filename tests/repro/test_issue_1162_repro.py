"""Counts-only reconstruction of the #1162 follow-up on a fresh synthetic store."""

import logging

from hermes_lcm import escalation
from hermes_lcm.tokens import count_messages_tokens
from tests.harness import make_engine
from tests.test_host_uid_shadow import _state_db


def _message(label, tokens, role="user", **extra):
    # For ASCII prose the offline estimator is len(content)//4 + 1,
    # plus four framing tokens per message.
    text = (f"{label} " + " synthetic prose" * tokens)[: 4 * (tokens - 5)]
    return {"role": role, "content": text, **extra}


def test_retained_escape_compaction_counts(tmp_path, monkeypatch, caplog, capsys):
    requested_provider_calls = []

    def offline_provider(prompt, max_tokens, **kwargs):
        requested_provider_calls.append(1)
        if "retained occurrence" in prompt:
            output_tokens = 884
        elif "hidden occurrence" in prompt:
            output_tokens = 401
        else:
            output_tokens = 126
        return _message(
            f"Synthetic summary {len(requested_provider_calls)}",
            min(output_tokens, max_tokens) + 4,
        )["content"]

    monkeypatch.setattr(escalation, "_invoke_summary_llm", offline_provider)
    _state_db(tmp_path, [("S", None, None)])
    engine = make_engine(
        tmp_path, context_threshold=0.75, fresh_tail_count=998,
        fresh_tail_max_tokens=280_000, leaf_chunk_tokens=200,
        dynamic_leaf_chunk_enabled=True, dynamic_leaf_chunk_max=200,
        temporal_rollups_enabled=False, incremental_max_depth=0,
        summary_prefix_target_tokens=1_537, l3_truncate_tokens=80,
    )
    engine._hermes_home = str(tmp_path)
    engine._store._hermes_home = str(tmp_path)
    try:
        engine.on_session_start("S", platform="cli", conversation_id="conv", context_length=1_000_000)
        retained = _message("retained occurrence", 1200, message_uid="retained-r")
        hidden = _message("hidden occurrence", 1100)
        prefix_sizes = [97, 103, 91, 99]
        prefix = [_message(f"old row {i}", size) for i, size in enumerate(prefix_sizes)]
        tail_base, extra = divmod(272_122 - 1200 - sum(prefix_sizes), 997)
        tail = [
            _message(f"recent row {i}", tail_base + (i < extra), role="user" if i % 2 == 0 else "assistant")
            for i in range(997)
        ]
        stored = [retained, hidden, *prefix, *tail]
        view = [*prefix, *tail, dict(retained)]
        engine.ingest(stored)
        engine._ingest_cursor = len(view)
        assert len(view) == 1_002
        assert count_messages_tokens(view) == 272_122
        assert engine._store.get_session_count("S") == len(stored)
        with caplog.at_level(logging.INFO, logger="hermes_lcm"):
            result = engine.compress(view, current_tokens=785_216, focus_topic="synthetic")
        nodes = sorted(engine._dag.get_session_nodes("S"), key=lambda node: node.node_id)
        measurements = [
            (node.source_token_count, node.token_count, len(node.source_ids)) for node in nodes
        ]
        with capsys.disabled():
            print(f"pass 1: leaves={len(nodes)}; source/output tokens and source IDs={measurements}; "
                  f"messages={len(view)}→{len(result)}; "
                  f"tokens={count_messages_tokens(view)}→{count_messages_tokens(result)}; "
                  f"provider calls={len(requested_provider_calls)}")
            for record in caplog.records:
                msg = record.getMessage()
                if msg.startswith(("LCM compaction ", "LCM compression no-op", "LCM leaf summary input")):
                    print(msg)
        assert len(nodes) == 4 and all(node.depth == 0 for node in nodes)
        assert sum(node.source_token_count == 0 for node in nodes) == 2
        assert all(node.source_ids for node in nodes)
        assert len(result) == 998
        assert count_messages_tokens(result) > count_messages_tokens(view)
    finally:
        engine.shutdown()
