"""The first turn after the date switch, with both preparation workers enabled."""

from copy import copy, deepcopy
import threading

import pytest

from hermes_lcm import leaf_prep, tokens
from tests.test_787_slice1_background_leaf_prep import _engine, _turn_end, _view, SUMMARY
from tests.test_787_slice1_background_leaf_prep import _isolated as _isolated, provider as provider
from tests.test_real_date_requests import MAIN


@pytest.mark.parametrize("room", [False, True])
@pytest.mark.parametrize("old", [False, True])
@pytest.mark.parametrize("system", [False, True])
def test_ready_pieces_do_not_cost_a_foreground_call(tmp_path, monkeypatch, provider, old, system, room):
    settings = dict(window=160000, leaf_chunk_tokens=40000, background_leaf_prep_enabled=True,
                    background_merge_prep_enabled=True, embeddings_enabled=False, depth_target_ratio=0.3)
    view = _view(130)[0 if system else 1:]
    if room:
        # Fewer, longer turns leave room for every label before the next whole turn.
        view = _view(28)[0 if system else 1:]
        for row in view:
            if row["role"] != "system":
                row["content"] *= 6
    prompts = []
    provider.result = lambda prompt: prompts.append(prompt) or SUMMARY
    engine = _engine(tmp_path, **settings, **(MAIN if old else {}))
    try:
        _turn_end(engine, view)
        piece = leaf_prep.ready_chain(engine._store.db_path, "conv", 0)[0]
        assert prompts and all(("Now:" in p) == (room and not old) for p in prompts)
        assert all(tokens.count_tokens(p) < 64000 for p in prompts)
        before = [r[0] for r in engine._store.connection.execute("SELECT content FROM messages ORDER BY store_id")]
        assert before == [r["content"] for r in view]
    finally:
        engine.shutdown()
    monkeypatch.setattr(leaf_prep, "_LEAF_PREP", leaf_prep._LeafPrep())
    engine = _engine(tmp_path, **settings)
    try:
        for key in ("summary_model", "leaf_chunk_tokens", "sensitive_patterns_enabled"):
            changed = copy(engine._config)
            setattr(changed, key, {"summary_model": "different", "leaf_chunk_tokens": 20000,
                                  "sensitive_patterns_enabled": not changed.sensitive_patterns_enabled}[key])
            assert not leaf_prep.route_matches(piece, changed, leaf_prep.route_fingerprint(changed))
        thread = threading.current_thread().name
        calls = provider.on(thread)
        result = engine.compress(view, current_tokens=tokens.count_messages_tokens(view))
        nodes = engine._dag.get_session_nodes("S")
        assert result and nodes and result[-2:] == view[-2:]
        assert all(any(n.summary in r["content"] for r in result) for n in nodes)
        engine.ingest(deepcopy(result))
        assert before == [r[0] for r in engine._store.connection.execute("SELECT content FROM messages ORDER BY store_id")]
        assert provider.on(thread) == calls
        assert leaf_prep.status()["promoted"]
    finally:
        engine.shutdown()
