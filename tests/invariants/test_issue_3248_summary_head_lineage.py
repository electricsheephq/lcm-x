"""I1/I2/I11/I14: an old DAG-verified summary must not block a later raw leaf."""

import hashlib
import json
import logging
import sqlite3
from collections import Counter
from copy import deepcopy

import pytest

from hermes_lcm import engine as lcm_engine
from hermes_lcm import host_uid_emit
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryNode
from hermes_lcm.emission_projection import _emission_identity
from hermes_lcm.escalation import SweepBudgetExhausted
from hermes_lcm.summary_prefix import _summary_part_text
from hermes_lcm.tokens import count_message_tokens, count_messages_tokens
from tests.test_host_uid_shadow import _state_db
from tests.test_issue_581_582_store_complete_survival import _covered, _frontier, _rows, _turn


_LEGACY_OWNERS = {
    "blank-legacy-row": "",
    "space-only-owner": "   ",
    "tab-only-owner": "\t",
    "null-owner": None,
    "padded-owner": " conv ",
}


@pytest.mark.parametrize(
    "shape", [
        "verified", "non-engine-uid", "past-frontier", "foreign-conversation", "no-leaf",
        "no-leaf-overflow", "no-leaf-overflow-control", "verified-overflow",
        *_LEGACY_OWNERS, "provisional-session-owner", "provisional-predecessor-owner",
    ],
)
def test_rekeyed_summary_head_lineage(tmp_path, monkeypatch, caplog, record_property, shape):
    overflow = shape in {"no-leaf-overflow", "no-leaf-overflow-control", "verified-overflow"}

    def stamped_turn(tag, stamp, *, tool=False):
        rows = _turn(tag, stamp, tool=tool)
        for i, row in enumerate(rows):
            row["timestamp"] = stamp + i / len(rows)
        return rows

    def open_engine():
        config = LCMConfig(
            database_path=str(tmp_path / "lcm.db"), context_threshold=0.001,
            embeddings_enabled=False, leaf_chunk_tokens=400, fresh_tail_count=2,
            threshold_full_sweep_enabled=True, summary_prefix_target_tokens=240,
            condensation_fanin=4, dynamic_leaf_chunk_enabled=False,
            large_output_active_replay_stubbing_enabled=False,
            temporal_rollups_enabled=False,
            **({"max_assembly_tokens": 1_000} if overflow else {}),
        )
        engine = lcm_engine.LCMEngine(config=config, hermes_home=str(tmp_path))
        engine.on_session_start("S", platform="telegram", context_length=200_000, conversation_id="conv")
        return engine

    def summarize(**kwargs):
        return "Condensed history.\nExpand for details about: prior turns", 1

    monkeypatch.setattr(lcm_engine, "summarize_with_escalation", summarize)
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", True)
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "shadow")
    _state_db(tmp_path, [("S", None, None)])
    caplog.set_level(logging.INFO, logger="hermes_lcm")
    writer, reader = open_engine(), None
    try:
        # Seed four published leaves. One host view carries the full head, while
        # the initial proof describes a view with only the last summary part.
        seed = [row for i in range(4) for row in stamped_turn(f"covered-{i}", 100 + i)]
        tail = [row for i in range(7) for row in stamped_turn(f"backlog-{i}", 200 + i, tool=i == 2)]
        if shape == "foreign-conversation":
            foreign_id = writer._store.append(
                "S", {"role": "user", "content": "Another conversation's turn."}, conversation_id="other",
            )
        writer.ingest(seed + tail)
        ids = [row["store_id"] for row in _rows(writer)]
        local_ids = [row["store_id"] for row in _rows(writer) if row["conversation_id"] == "conv"]
        nodes = []
        frontier = 0
        for i in range(0, len(seed), 2):
            pair = local_ids[i:i + 2]
            node = SummaryNode(
                session_id="S", source_ids=pair, summary=f"Earlier turn {i}." + " alpha beta gamma delta" * 40,
                token_count=160,
            )
            def publish(conn, node_id, expected=frontier, covered=pair):
                writer._lifecycle.stage_compaction_publication(conn, "conv", "S", node_id, expected, covered)

            node_id = writer._dag.add_node(node, before_commit=publish)
            nodes.append(writer._dag.get_node(node_id))
            frontier = pair[-1]
        writer._last_compacted_store_id = frontier
        short = {"role": "user", "content": _summary_part_text(nodes[-1])}
        if shape in {"verified", "verified-overflow"}:
            first = nodes[0]
            nested_id = writer._dag.add_node(SummaryNode(
                session_id="S", depth=1, source_type="nodes", source_ids=[first.node_id],
                summary=first.summary, token_count=first.token_count,
            ))
            nodes[0] = writer._dag.get_node(nested_id)
        if shape == "foreign-conversation":
            extra_node = SummaryNode(
                session_id="S", source_ids=[foreign_id], summary="Additional summary part.", token_count=12,
            )
            extra_node_id = writer._dag.add_node(extra_node)
            # The foreign row is below the local frontier and nested under
            # a depth-one summary. All other head sources belong to conv.
            extra_node_id = writer._dag.add_node(SummaryNode(
                session_id="S", depth=1, source_type="nodes", source_ids=[extra_node_id],
                summary="Condensed additional summary part.", token_count=14,
            ))
            nodes.append(writer._dag.get_node(extra_node_id))
        head = {"role": "user", "content": "\n\n---\n\n".join(map(_summary_part_text, nodes))}
        if shape == "non-engine-uid":
            uid = head["message_uid"] = "host-head-uid"
            lineage = writer._host_uid_lineage_key()[0]
            writer._store.add_host_uid_bindings(lineage, [(local_ids[0], uid, "canonical", None)])
            assert writer._store.host_uid_bindings_for(lineage, {uid}) == {uid: [(local_ids[0], "canonical")]}
        else:
            writer._mint_engine_uids([(head, "summary", None, "summary")])
            writer._host_uid_record_engine([head])
            bindings = {}
            writer._host_uid_engine_uids({head["message_uid"]}, bound_uids=bindings)
            assert bindings == {head["message_uid"]: [(0, "engine")]}
        assert count_message_tokens(short) < 400 < count_message_tokens(head)
        short_view = [short, *tail]
        writer._ingest_cursor = len(short_view)
        writer._pending_emission_candidates = [{
            "kind": "summary", "span": short["content"], "row": short, "full_identity": _emission_identity(short),
        }]
        writer._record_compress_commit_proof(seed + tail, short_view)
        writer._persist_compress_commit_proof(writer._compress_commit_proof)
        assert writer._durable_commit_proof_payload()["emissions"]
        writer.shutdown()
        writer = open_engine()
        writer.ingest(deepcopy(short_view))
        assert [row["store_id"] for row in _rows(writer)] == ids

        extra = {"role": "user", "content": "Out-of-order user turn.", "timestamp": 220}
        writer.ingest([short, *tail[:2], extra, *tail[2:]])
        assert "re-keyed after an out-of-order store" in caplog.text
        assert [row["content"] for row in _rows(writer)[len(ids):]] == [extra["content"]]
        tail = [*tail, extra]  # reload in durable order behind the original head
        reader = open_engine()
        end_turn = stamped_turn("session-end", 230)
        replay = [head, *tail, *end_turn]
        before_end = _rows(reader)
        assert reader._last_compacted_store_id == frontier, (_frontier(reader), frontier)
        end, node_ids = reader._verified_lcm_summary_prefix(head["content"])
        assert end == len(head["content"]) and node_ids == [node.node_id for node in nodes]
        assert reader._dag.coverage_end(node_ids) == frontier
        reader.on_session_end("S", deepcopy(replay))
        assert reader._last_ingest_reconciliation["reason"] == "replayed durable tail past a stale commit proof"
        assert [row["content"] for row in _rows(reader)[len(before_end):]] == [row["content"] for row in end_turn]
        assert reader._lifecycle.get_by_conversation("conv").current_session_id is None
        if shape == "past-frontier":
            # A stored DAG part can exist one row past the current lifecycle
            # frontier. Add it after session-end replay, which has its own check.
            extra_node_id = writer._dag.add_node(SummaryNode(
                session_id="S", source_ids=[local_ids[len(seed)]],
                summary="Additional summary part.", token_count=12,
            ))
            head["content"] += "\n\n---\n\n" + _summary_part_text(writer._dag.get_node(extra_node_id))
            end, node_ids = writer._verified_lcm_summary_prefix(head["content"])
            assert end == len(head["content"])
            assert writer._dag.coverage_end(node_ids) == frontier + 1
        occurrences, v4 = writer._replay_occurrences(replay)
        assert v4 and occurrences[0][0].generated_span is None

        conn = writer._store.connection
        if shape in _LEGACY_OWNERS:
            legacy_owner = _LEGACY_OWNERS[shape]
            try:
                conn.execute("UPDATE messages SET conversation_id = ? WHERE store_id = ?", (legacy_owner, local_ids[0]))
                conn.commit()
            except sqlite3.IntegrityError:
                if legacy_owner is not None:
                    raise
                pytest.skip("this schema refuses a NULL conversation id")
        elif shape in {"provisional-session-owner", "provisional-predecessor-owner"}:
            owner = "S"
            if shape == "provisional-predecessor-owner":
                owner = "prior-S"
                writer._record_rotation_predecessor("S", owner)
                assert writer._rotation_predecessor_session_ids("S") == [owner]
            conn.execute(
                "UPDATE messages SET conversation_id = ?, session_id = ? WHERE store_id = ?",
                (owner, owner, local_ids[0]),
            )
            conn.commit()

        before = _rows(writer)
        coverage_before = Counter(_covered(writer))
        assert all(count == 1 for count in coverage_before.values())
        if overflow:
            prepared_chunks = []
            prepare_leaf_input = writer._prepare_leaf_input

            def observe_leaf_input(state, leaf, *args):
                # compress clears this per-pass flag when it returns to the host.
                assert writer._compress_forced_overflow is True
                assert not state.threshold_full_sweep_active
                candidate = state.working_messages[leaf.leading_anchor_count:leaf.fresh_tail_start]
                assert len(candidate) > 1 and leaf.to_compact == candidate
                assert candidate[0]["content"] == head["content"]
                prepared_chunks.append(len(candidate))
                return prepare_leaf_input(state, leaf, *args)

            monkeypatch.setattr(writer, "_prepare_leaf_input", observe_leaf_input)
        if shape == "verified-overflow":
            caplog.clear()
            writer.compress(deepcopy(replay), current_tokens=count_messages_tokens(replay), force=True)
            assert prepared_chunks
            assert "LCM skipped a DAG-verified summary head" not in caplog.text
            assert _rows(writer) == before
            frontier_after = _frontier(writer)
            assert frontier_after > frontier
            assert Counter(_covered(writer)) == Counter(
                row["store_id"] for row in before if row["store_id"] <= frontier_after
            )
            record_property("frontier_before", frontier)
            record_property("frontier_after", frontier_after)
            return
        if shape in {"no-leaf", "no-leaf-overflow", "no-leaf-overflow-control"}:
            def exhaust_leaf_budget(*args, **kwargs):
                raise SweepBudgetExhausted("time_budget_exhausted")

            monkeypatch.setattr(writer, "_summarize_leaf_chunk_with_rescue", exhaust_leaf_budget)
            original = deepcopy(replay)
            observed_tokens = count_messages_tokens(original) if overflow else 2_000
            if shape == "no-leaf-overflow-control":
                # Disable skip recognition to compare with the original selector.
                monkeypatch.setattr(writer, "_skip_unprojected_summary_head", lambda _head: False, raising=False)
            caplog.clear()
            returned = writer.compress(original, current_tokens=observed_tokens, force=True)
            cursor = writer._ingest_cursor
            if overflow:
                assert prepared_chunks
                # Forced overflow selects all eligible raw rows as one chunk.
                assert "LCM skipped a DAG-verified summary head" not in caplog.text
                assert returned is not original
                assert "LCM assembly guardrail recovery" in caplog.text
                recovery_cap = writer._overflow_recovery_assembly_cap(observed_tokens, original)
                assert recovery_cap is not None
                token_bound = recovery_cap + writer._kept_reply_tokens(returned)
                assert count_messages_tokens(returned) <= token_bound < observed_tokens
                assert _rows(writer) == before
                assert _frontier(writer) == frontier and Counter(_covered(writer)) == coverage_before
                encoded = json.dumps(returned, sort_keys=True, separators=(",", ":")).encode()
                record_property("context_sha256", hashlib.sha256(encoded).hexdigest())
                record_property("context_tokens", count_messages_tokens(returned))
                record_property("token_bound", token_bound)
                record_property("input_tokens", observed_tokens)
                record_property("selected_rows", prepared_chunks[0])
            follow = {"role": "user", "content": "Follow-up after a no-leaf pass.", "timestamp": 300}
            writer.ingest([*deepcopy(returned if overflow else replay), follow])
            after = _rows(writer)
            assert [row["content"] for row in after[len(before):]] == [follow["content"]]
            assert after[:len(before)] == before
            assert _frontier(writer) == frontier and Counter(_covered(writer)) == coverage_before
            if not overflow:
                assert returned is original
                assert cursor == len(replay)
            return

        if shape in {"non-engine-uid", "past-frontier", "foreign-conversation"}:
            caplog.clear()
            writer.compress(deepcopy(replay), current_tokens=2_000, force=True)
            assert "LCM skipped a DAG-verified summary head" not in caplog.text
            assert "reason=selected leaf chunk lacks raw store lineage leaves=0" in caplog.text
            assert _rows(writer) == before
            assert _frontier(writer) == frontier and Counter(_covered(writer)) == coverage_before
            return

        stored_rows_sql = "SELECT store_id, * FROM messages ORDER BY store_id"
        stored_before = conn.execute(stored_rows_sql).fetchall()
        retries = []
        skipped_head = False
        for _ in range(3):
            caplog.clear()
            # Forced retries exercise selection without waiting out a host hold.
            writer.compress(deepcopy(replay), current_tokens=2_000, force=True)
            skipped_head |= "LCM skipped a DAG-verified summary head" in caplog.text
            retries.append(next(line for line in caplog.messages if line.startswith("LCM compaction stop:")))
            assert conn.execute(stored_rows_sql).fetchall() == stored_before
            if len(retries) == 1:
                assert "after an unadopted compaction commit or another engine's end" in caplog.text
                assert any(
                    node.depth == 1 and node.node_id not in node_ids
                    for node in writer._dag.get_session_nodes("S")
                )
                end, node_ids = writer._verified_lcm_summary_prefix(head["content"])
                assert end == len(head["content"]) and node_ids == [node.node_id for node in nodes]
            if _frontier(writer) > frontier:
                break

        assert Counter(_covered(writer)) == Counter(
            store_id for store_id, *_ in stored_before if store_id <= _frontier(writer)
        )
        assert _frontier(writer) > frontier, f"frontier stayed at {frontier}: {retries}"
        assert skipped_head
    finally:
        if reader is not None:
            reader.shutdown()
        writer.shutdown()
