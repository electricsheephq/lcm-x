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
        # Exercise both densely packed messages and longer turns.
        view = _view(28)[0 if system else 1:]
        for row in view:
            if row["role"] != "system":
                row["content"] *= 6
    prompts = []
    provider.result = lambda prompt: prompts.append(prompt) or SUMMARY
    engine = _engine(tmp_path, **settings, **(MAIN if old else {}))
    try:
        with monkeypatch.context() as writer:
            if old:
                writer.setattr(leaf_prep, "with_span", lambda conn, ids, kind, text, config, source_tokens: text)
            _turn_end(engine, view)
        piece = leaf_prep.ready_chain(engine._store.db_path, "conv", 0)[0]
        assert (piece.summary == SUMMARY) == old
        assert prompts and all(("Now:" in p) == (not old) for p in prompts)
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
        assert any(n.summary == piece.summary for n in nodes)
        assert result and nodes and result[-2:] == view[-2:]
        assert all(any(n.summary in r["content"] for r in result) for n in nodes)
        engine.ingest(deepcopy(result))
        assert before == [r[0] for r in engine._store.connection.execute("SELECT content FROM messages ORDER BY store_id")]
        assert provider.on(thread) == calls
        assert leaf_prep.status()["promoted"]
    finally:
        engine.shutdown()


def test_dates_leave_the_prepared_piece_intact(tmp_path, provider):
    # With many short turns, charging the labels against the piece would push whole turns into the next call.
    view = [{"role": role, "content": f"Turn {i} " + "ferry " * 40, "timestamp": 1_750_000_000 + i}
            for i in range(250) for role in ("user", "assistant")]
    pieces = []
    for name, settings in (("plain", MAIN), ("default", {})):
        prompts = []
        provider.result = lambda prompt: prompts.append(prompt) or SUMMARY
        engine = _engine(tmp_path / name, window=128_000, leaf_chunk_tokens=24_000, embeddings_enabled=False, **settings)
        try:
            _turn_end(engine, deepcopy(view), tokens_now=engine.threshold_tokens)
            chain = leaf_prep.ready_chain(engine._store.db_path, "conv", 0)
            assert len(prompts) == len(chain) == 1
            assert ("Now:" in prompts[0]) == (name == "default")
            pieces.append(chain[0].covered_store_ids)
        finally:
            engine.shutdown()
    assert pieces[0] == pieces[1]


def _short_turns():
    return [{"role": role, "content": f"Turn {i} " + "ferry " * 20, "timestamp": 1_750_000_000 + i * 7200}
            for i in range(500) for role in ("user", "assistant")]


@pytest.mark.parametrize("background", [False, True])
def test_size_refusal_retries_the_whole_piece_without_labels(tmp_path, provider, background):
    pieces = []
    for name, settings in (("plain", MAIN), ("default", {})):
        prompts = []

        def reply(prompt):
            prompts.append(prompt)
            if tokens.count_tokens(prompt) > 25_500:
                raise RuntimeError("maximum context length exceeded")
            return SUMMARY

        provider.result = reply
        view = _short_turns()
        engine = _engine(tmp_path / name, window=128_000, leaf_chunk_tokens=24_000, embeddings_enabled=False,
                         background_leaf_prep_enabled=background, **settings)
        try:
            if background:
                _turn_end(engine, view, tokens_now=engine.threshold_tokens)
                pieces.append([list(p.covered_store_ids) for p in leaf_prep.ready_chain(engine._store.db_path, "conv", 0)])
            else:
                engine.ingest(view)
                out = engine.compress(view, current_tokens=engine.threshold_tokens + 1)
                assert out and out[-2:] == view[-2:]
                pieces.append([n.source_ids for n in engine._dag.get_session_nodes("S") if n.depth == 0])
            assert pieces[-1]
            if name == "default":
                assert "Now:" in prompts[0] and "Now:" not in prompts[1]
                assert not leaf_prep._LEAF_PREP._piece_limits
        finally:
            engine.shutdown()
    assert pieces[0] == pieces[1]


@pytest.mark.parametrize("version", [1, 2, 3, 5])
def test_other_prompt_versions_keep_the_plain_cuts(tmp_path, provider, version):
    cuts = []
    for name, options in (("plain", MAIN), ("default", {})):
        settings = dict(options, summary_prompt_version=version)
        engine = _engine(tmp_path / name, window=128_000, leaf_chunk_tokens=24_000, embeddings_enabled=False,
                         background_leaf_prep_enabled=False, **settings)
        try:
            view = _short_turns()
            engine.ingest(view)
            out = engine.compress(view, current_tokens=engine.threshold_tokens + 1)
            assert out and out[-2:] == view[-2:]
            cuts.append([n.source_ids for n in engine._dag.get_session_nodes("S") if n.depth == 0])
        finally:
            engine.shutdown()
    assert cuts[0] and cuts[0] == cuts[1]


@pytest.mark.parametrize("version", [1, 2, 3, 5])
def test_other_prompt_versions_reuse_the_plain_piece(tmp_path, provider, monkeypatch, version):
    view = _short_turns()
    settings = dict(window=128_000, leaf_chunk_tokens=24_000, embeddings_enabled=False, summary_prompt_version=version)
    engine = _engine(tmp_path, **settings, summary_input_stamps=False)
    try:
        _turn_end(engine, deepcopy(view), tokens_now=engine.threshold_tokens)
        piece = leaf_prep.ready_chain(engine._store.db_path, "conv", 0)[0]
    finally:
        engine.shutdown()
    before = len(provider.calls)
    monkeypatch.setattr(leaf_prep, "_LEAF_PREP", leaf_prep._LeafPrep())
    engine = _engine(tmp_path, **settings)
    try:
        out = engine.compress(view, current_tokens=engine.threshold_tokens + 1)
        assert out and out[-2:] == view[-2:]
        assert len(provider.calls) == before
        assert list(piece.covered_store_ids) == engine._dag.get_session_nodes("S")[0].source_ids
    finally:
        engine.shutdown()


@pytest.mark.parametrize("background", [False, True])
def test_carried_time_is_marked_as_estimated(tmp_path, provider, background):
    prompts = []
    provider.result = lambda prompt: prompts.append(prompt) or SUMMARY
    view = _short_turns()
    engine = _engine(tmp_path, window=128_000, leaf_chunk_tokens=24_000, embeddings_enabled=False,
                     background_leaf_prep_enabled=background)
    try:
        engine.ingest(view)
        conn = engine._store.connection
        with conn:
            conn.execute("INSERT INTO message_relations(store_id,kind,related_store_id,observed_at,created_at) "
                         "VALUES (3,'carried_stamp',2,NULL,0)")
        if background:
            _turn_end(engine, view, tokens_now=engine.threshold_tokens)
        out = engine.compress(view, current_tokens=engine.threshold_tokens + 1)
        assert out and out[-2:] == view[-2:]
        if background:
            assert leaf_prep.status()["promoted"]
        assert next(line for line in prompts[0].splitlines() if " · #3 · " in line).startswith("[~")
    finally:
        engine.shutdown()
