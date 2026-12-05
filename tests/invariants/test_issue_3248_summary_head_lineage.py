"""I1/I2/I11/I14: an old DAG-verified summary must not block a later raw leaf."""

import logging
from collections import Counter
from copy import deepcopy

from hermes_lcm import engine as lcm_engine
from hermes_lcm import host_uid_emit
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryNode
from hermes_lcm.emission_projection import _emission_identity
from hermes_lcm.summary_prefix import _summary_part_text
from hermes_lcm.tokens import count_message_tokens
from tests.test_host_uid_shadow import _state_db
from tests.test_issue_581_582_store_complete_survival import _covered, _frontier, _rows, _turn


def test_rekeyed_summary_head_does_not_block_raw_leaf(tmp_path, monkeypatch, caplog):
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
        writer.ingest(seed + tail)
        ids = [row["store_id"] for row in _rows(writer)]
        nodes = []
        frontier = 0
        for i in range(0, len(seed), 2):
            pair = ids[i:i + 2]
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
        head = {"role": "user", "content": "\n\n---\n\n".join(map(_summary_part_text, nodes))}
        writer._mint_engine_uids([(head, "summary", None, "summary")])
        writer._host_uid_record_engine([head])
        bindings = {}
        writer._host_uid_engine_uids({head["message_uid"]}, bound_uids=bindings)
        assert bindings == {head["message_uid"]: [(0, "engine")]}
        short = {"role": "user", "content": _summary_part_text(nodes[-1])}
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
        assert reader._is_lcm_emitted_head_row(head, frontier), reader._verified_lcm_summary_prefix(head["content"])
        assert reader._dag.coverage_end([node.node_id for node in nodes]) == frontier
        reader.on_session_end("S", deepcopy(replay))
        assert reader._last_ingest_reconciliation["reason"] == "replayed durable tail past a stale commit proof"
        assert [row["content"] for row in _rows(reader)[len(before_end):]] == [row["content"] for row in end_turn]
        assert reader._lifecycle.get_by_conversation("conv").current_session_id is None
        occurrences, v4 = writer._replay_occurrences(replay)
        assert v4 and occurrences[0][0].generated_span is None

        before = _rows(writer)
        retries = []
        for _ in range(3):
            caplog.clear()
            # Forced retries exercise selection without waiting out a host hold.
            writer.compress(deepcopy(replay), current_tokens=2_000, force=True)
            retries.append(next(line for line in caplog.messages if line.startswith("LCM compaction stop:")))
            assert _rows(writer) == before
            if len(retries) == 1:
                assert "after an unadopted compaction commit or another engine's end" in caplog.text
                assert any(node.depth == 1 for node in writer._dag.get_session_nodes("S"))
                end, node_ids = writer._verified_lcm_summary_prefix(head["content"])
                assert end == len(head["content"]) and node_ids == [node.node_id for node in nodes]
            if _frontier(writer) > frontier:
                break

        assert Counter(_covered(writer)) == Counter(
            row["store_id"] for row in before if row["store_id"] <= _frontier(writer)
        )
        assert _frontier(writer) > frontier, f"frontier stayed at {frontier}: {retries}"
    finally:
        if reader is not None:
            reader.shutdown()
        writer.shutdown()
