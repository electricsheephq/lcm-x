"""#3439: count the prompt with aged tool results before paying for another leaf."""

import pytest

from hermes_lcm import externalize
from hermes_lcm.tokens import count_messages_tokens
from tests.test_787_slice1_background_leaf_prep import _engine, _frontier, _leaf_sources, _view
from tests.test_787_slice1_background_leaf_prep import _isolated as _isolated
from tests.test_787_slice1_background_leaf_prep import provider as provider
from tests.test_depth_target_ratio import _stored_row_hashes
from tests.test_issue_671_stub_first_exit import tool_view
from tests.test_promote_before_condensation import _prepare


@pytest.mark.parametrize("system", [True, False])
@pytest.mark.parametrize("turns", [36, 44])
def test_only_a_full_prompt_below_the_stop_line_skips_the_call(tmp_path, provider, system, turns, caplog):
    caplog.set_level("INFO")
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
        assert any("promoted 1 prepared leaves" in line and "at_low_water=True" in line for line in caplog.messages)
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


@pytest.fixture
def prepared_engine(tmp_path):
    engine = _engine(tmp_path, background_merge_prep_enabled=True, background_leaf_prep_max_calls=1,
                     depth_target_ratio=.33, proactive_recall_enabled=False, large_output_externalization_enabled=True,
                     large_output_active_replay_stubbing_enabled=True)
    yield engine
    engine.shutdown()


def test_a_failed_payload_write_keeps_the_ordinary_pass(prepared_engine, provider, monkeypatch):
    engine = prepared_engine
    view = tool_view(pairs=5, prefix=_view(36)[1:])
    _prepare(engine, view, 1)
    provider.calls.clear()

    def denied(*args, **kwargs):
        raise OSError(13, "denied")

    monkeypatch.setattr(externalize, "_write_externalized_payload", denied)
    result = engine.compress(view, current_tokens=54_416)
    assert not (engine._last_survival_fit or {}).get("uncovered_rows")
    assert provider.calls and result[-2:] == view[-2:]


def test_a_pass_that_has_to_pay_goes_on_to_its_ordinary_end(prepared_engine, provider):
    """Stopping after one leaf left the chat just below the line: more compactions, and more of them with a wait."""
    engine = prepared_engine
    view = tool_view(pairs=5, prefix=_view(40)[1:])
    _prepare(engine, view, 1)
    provider.calls.clear()
    result = engine.compress(view, current_tokens=count_messages_tokens(view))
    assert len(provider.calls) == 11 and count_messages_tokens(result) <= 39_000


def test_a_refused_second_piece_gets_its_replacement(prepared_engine, provider, monkeypatch):
    engine = prepared_engine
    engine._config.background_leaf_prep_max_calls = 2
    view = tool_view(pairs=5, prefix=_view(36)[1:])
    first, second = _prepare(engine, view, 2)
    consume = engine._prepared_chunk_consumption

    def refuse_second(*args, **kwargs):
        if kwargs.get("prepared_end") and _frontier(engine) == second.start_frontier:
            return None
        return consume(*args, **kwargs)

    monkeypatch.setattr(engine, "_prepared_chunk_consumption", refuse_second)
    provider.calls.clear()
    engine.compress(view, current_tokens=count_messages_tokens(view))
    promoted, replacement, *_later = _leaf_sources(engine)
    assert promoted == list(first.covered_store_ids)
    assert replacement[:len(second.covered_store_ids)] == list(second.covered_store_ids)
    assert provider.calls
