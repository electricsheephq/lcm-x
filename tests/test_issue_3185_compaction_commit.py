"""A host can end and rebind the same session in the middle of a model turn (#3185)."""

import pytest

from tests.test_787_slice1_background_leaf_prep import _view
from tests.test_prep_yields_to_turns import _isolated as _isolated, hooks as hooks, provider as provider


@pytest.mark.parametrize("leading_system", [False, True])
def test_preparation_waits_through_a_compaction_commit(hooks, leading_system):
    ctx, engine, prep = hooks
    state = prep._LEAF_PREP
    pre = ctx.hooks["pre_llm_call"][0]
    post = ctx.hooks["post_llm_call"][0]
    engine._config.background_merge_prep_enabled = True
    engine._config.leaf_chunk_tokens = 40_000
    engine._config.background_leaf_prep_max_calls = 12
    engine._config.depth_target_ratio = 0.60
    engine.on_session_start("S", platform="telegram", conversation_id="conv", context_length=240_000)
    view = _view(185)[0 if leading_system else 1:]
    pre(session_id="S", turn_id="first")
    engine.ingest(view)
    result = engine.compress(list(view), current_tokens=180_001)
    assert engine._last_compression_status == "compacted"
    assert result and "Earlier turns." in str(result) and result[-2:] == view[-2:]
    proof = engine._compress_commit_proof
    assert proof and not proof["end_consumed"]
    assert state._foreground_active()
    engine.on_session_end("S", view)
    assert proof["end_consumed"]
    stored = engine._store.connection.execute("SELECT role, content FROM messages ORDER BY store_id")
    assert [tuple(row) for row in stored] == [(row["role"], row["content"]) for row in view]
    # The worker must not be woken between the two callbacks either.
    assert state._foreground_active()
    engine.on_session_start("S", old_session_id="S", boundary_reason="compression",
                            platform="telegram", conversation_id="conv", context_length=240_000)
    assert state._foreground_active()
    post(session_id="S", turn_id="first")
    assert not state._foreground_active()

    # An unreported interruption followed by a real exit still releases the mark.
    pre(session_id="S", turn_id="second")
    engine.on_session_end("S", result)
    assert not state._foreground_active()


def test_a_different_session_end_after_compression_releases_the_turn(hooks):
    ctx, engine, prep = hooks
    ctx.hooks["pre_llm_call"][0](session_id="S", turn_id="stopped")
    view = _view(50)[1:]
    engine.ingest(view)
    result = engine.compress(list(view), current_tokens=45_001)
    assert result and "Earlier turns." in str(result) and result[-2:] == view[-2:]
    proof = engine._compress_commit_proof
    assert proof and not proof["end_consumed"]
    assert prep._LEAF_PREP._foreground_active()
    # The host closed with the new list. It didn't report a commit of the old one.
    engine.on_session_end("S", result)
    assert not proof["end_consumed"]
    assert not prep._LEAF_PREP._foreground_active()
