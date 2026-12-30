"""Stored answers from a retired LCM tool still come after the messages it found."""

import json

import pytest

from tests.harness import engine_context


@pytest.mark.parametrize("name", ["lcm_retrieve", "mcp__lcm-x__lcm_retrieve"])
@pytest.mark.parametrize("tool", ["lcm_grep", "lcm_recall"])
def test_stored_answer_is_ranked_after_its_source(tmp_path, name, tool):
    text = "The spare key is in the garden shed."
    with engine_context(tmp_path, embeddings_enabled=False) as engine:
        source = engine._store.append(engine._session_id, {"role": "user", "content": text, "timestamp": 1700000000})
        stored = engine._store.append_batch(engine._session_id, [
            {"role": "tool", "tool_name": name, "tool_call_id": f"past-{i}",
             "content": json.dumps({"evidence": [{"quote": text, "store_id": source}], "round": i}),
             "timestamp": 1700000100 + i}
            for i in range(12)
        ])
        result = json.loads(engine.handle_tool_call(tool, {"query": "spare key", "limit": 4}))
        rows = [hit["store_id"] for hit in result.get("hits", result.get("results"))]
        assert rows[0] == source and any(row in stored for row in rows[1:])
