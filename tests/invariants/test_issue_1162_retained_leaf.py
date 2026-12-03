"""A visible escape must not crowd out a hidden leaf in the same prefix."""

from hermes_lcm.dag import SummaryNode
from tests.harness import engine_context


def test_hidden_leaf_stays_in_prompt_when_visible_escape_is_omitted(tmp_path):
    retained = {"role": "user", "content": "The retained request.", "timestamp": 10.0}
    hidden = {"role": "assistant", "content": "The hidden answer.", "timestamp": 11.0}
    latest = {"role": "user", "content": "The next request.", "timestamp": 20.0}
    with engine_context(tmp_path, window=16_000, temporal_rollups_enabled=False) as engine:
        engine.ingest([retained, hidden, latest])
        stored = engine._store.get_session_messages("S")
        retained_id, hidden_id = [row["store_id"] for row in stored[:2]]
        for source_id, summary in [(retained_id, "Summary of visible request"),
                                   (hidden_id, "Summary of hidden answer")]:
            engine._dag.add_node(SummaryNode(session_id="S", summary=summary, token_count=12,
                                             source_ids=[source_id]))
        engine._record_retained_escape([(retained_id, "user", "shown")])

        system = {"role": "system", "content": "Synthetic system prompt."}
        prompt = engine._assemble_context(system, [retained, latest], include_lcm_note=False, persist=False)
        assert prompt[-2:] == [retained, latest]
        assert "Summary of hidden answer" in prompt[1]["content"]
        assert "Summary of visible request" not in prompt[1]["content"]
        assert engine._store.get_session_messages("S") == stored
