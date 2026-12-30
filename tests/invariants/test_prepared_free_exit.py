"""#3439: count the prompt with aged tool results before paying for another leaf."""

import pytest

from hermes_lcm.tokens import count_messages_tokens
from tests.test_787_slice1_background_leaf_prep import _engine, _leaf_sources, _view
from tests.test_787_slice1_background_leaf_prep import _isolated as _isolated
from tests.test_787_slice1_background_leaf_prep import provider as provider
from tests.test_depth_target_ratio import _stored_row_hashes
from tests.test_issue_671_stub_first_exit import tool_view
from tests.test_promote_before_condensation import _prepare


@pytest.mark.parametrize("system", [True, False])
@pytest.mark.parametrize("turns", [36, 44])
def test_only_a_full_prompt_below_the_stop_line_skips_the_call(tmp_path, provider, system, turns):
    engine = _engine(tmp_path, background_merge_prep_enabled=True, background_leaf_prep_max_calls=1,
                     depth_target_ratio=.33, proactive_recall_enabled=False, large_output_externalization_enabled=True,
                     large_output_active_replay_stubbing_enabled=True)
    try:
        view = tool_view(pairs=5, prefix=_view(turns)[1:])[0 if system else 1:]
        [ready] = _prepare(engine, view, 1)
        before = _stored_row_hashes(engine)
        provider.calls.clear()
        result = engine.compress(view, current_tokens=count_messages_tokens(view))
        assert result[-2:] == view[-2:]
        assert _stored_row_hashes(engine) == before
        leaves = _leaf_sources(engine)
        assert leaves and list(ready.covered_store_ids) == leaves[0]
        if turns == 44:
            assert provider.calls
            return
        assert not provider.calls
        assert len(leaves) == 1 and count_messages_tokens(result) <= 39_000
        assert any("Earlier turns." in str(row["content"]) for row in result)
        calls = [call["id"] for row in result for call in row.get("tool_calls", [])]
        assert calls == [row["tool_call_id"] for row in result if row["role"] == "tool"]
        assert len(calls) == 5
        for source, row in zip(before, view, strict=True):
            if source not in leaves[0] and row["role"] in ("user", "assistant"):
                assert any(row["content"] in shown["content"] for shown in result)
    finally:
        engine.shutdown()
