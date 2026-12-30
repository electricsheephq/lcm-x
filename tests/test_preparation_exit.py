"""An assisted sweep must leave the next turn usable, even after a smaller model takes over."""

import re
import time
from types import SimpleNamespace

import pytest

from hermes_lcm import leaf_prep
from hermes_lcm.compaction import _CompressionState
from hermes_lcm.dag import SummaryNode
from hermes_lcm.tokens import count_messages_tokens
from tests.test_787_slice1_background_leaf_prep import (
    _engine, _frontier, _isolated as _isolated, _turn_end, provider as provider,
)
from tests.test_depth_catchup import _compress, install_provider as install_provider
from tests.test_depth_target_ratio import (
    SUMMARY, _leaves, _sweep, _view, payload_of, _pin_lcm_char_counter as _pin_lcm_char_counter,
    clock as clock, make_engine as make_engine,
)

ON = dict(background_leaf_prep_enabled=True, background_merge_prep_enabled=True,
          leaf_chunk_tokens=40_000, depth_target_ratio=.60, temporal_rollups_enabled=False)
OFF = dict(background_leaf_prep_enabled=False, background_merge_prep_enabled=False,
           leaf_chunk_tokens=24_000, depth_target_ratio=0, temporal_rollups_enabled=False)


@pytest.mark.parametrize("plan", [None, SimpleNamespace(count=1, ids=[])], ids=["no-plan", "unmapped"])
def test_trial_uses_exit_cursor_and_counts_unproven_cuts(make_engine, monkeypatch, plan):
    engine = make_engine(**ON)
    engine._ingest_cursor, engine._ingest_cursor_needs_reconcile = 9, True
    monkeypatch.setattr(engine, "_survival_fit_budget", lambda *a, **k: 1)
    monkeypatch.setattr(engine, "_assemble_committed_compaction_context", lambda *a, **k: _view(2))
    seen = []

    def fit(*args, **kwargs):
        seen.append((engine._ingest_cursor, engine._ingest_cursor_needs_reconcile))
        return plan, True

    monkeypatch.setattr(engine, "_plan_survival_fit", fit)
    assert engine._cut_would_hide_raw_rows(_CompressionState())
    assert seen and set(seen) == {(5, False)}
    assert (engine._ingest_cursor, engine._ingest_cursor_needs_reconcile) == (9, True)


@pytest.mark.parametrize("seconds", [6, 10, 20])
@pytest.mark.parametrize("switch", [False, True])
def test_ready_piece_keeps_adjacent_answers_in_view(tmp_path, provider, _isolated, clock, seconds, switch):
    view = [] if switch else [{"role": "system", "content": "system prompt"}]
    for i in range(154):
        for suffix, size in (("u", 780), ("a", 300), ("b", 480)):
            view.append({"role": "user" if suffix == "u" else "assistant",
                         "content": f"[{i:03d}{suffix}] " + payload_of(size)})
    engine = _engine(tmp_path, window=240_000 if switch else 200_000, **ON,
                     background_leaf_prep_max_calls=1, incremental_max_depth=3)
    try:
        _turn_end(engine, view[:-180], tokens_now=149_000)
        assert len(leaf_prep.ready_chain(engine._store.db_path, "conv", _frontier(engine))) == 1
        if switch:
            engine.update_model("small", 200_000, provider="openai-codex")
        provider.hook = lambda: setattr(clock, "offset", clock.offset + seconds)
        result = engine.compress(view, current_tokens=count_messages_tokens(view))
        shown = str(result)
        assert all(row["content"][:6] in shown for row in view[-3:])
        covered = {source for node in _leaves(engine) for source in node.source_ids}
        stored = engine._store.connection.execute("SELECT store_id, content FROM messages").fetchall()
        markers = [(source, tag) for source, text in stored for tag in re.findall(r"\[\d{3}[uab]\]", text)]
        assert len(markers) == len({tag for _, tag in markers}) == 154 * 3
        assert not [tag for source, tag in markers if source not in covered and tag not in shown]
    finally:
        engine.shutdown()


@pytest.mark.parametrize("chunk", [40_000, 60_000])
@pytest.mark.parametrize("assisted", [True, False])
def test_written_piece_size_reaches_the_foreground(make_engine, install_provider, chunk, assisted):
    view = _view(150)
    sizes = []
    for settings in (OFF, ON):
        engine = make_engine(**dict(settings, leaf_chunk_tokens=chunk))
        engine._config.config_sources = {"leaf_chunk_tokens": "env:LCM_LEAF_CHUNK_TOKENS"}
        engine.context_length, engine.threshold_tokens = 400_000, 200_000
        engine.ingest(view)
        if assisted and settings is ON:
            engine._prepared_publication = engine._emission_binding()
        install_provider(engine, *((20, SUMMARY),) * 14)
        result = _compress(engine, view)
        sizes.append((len(_leaves(engine)[0].source_ids), count_messages_tokens(result)))
    assert sizes[0][0] == sizes[1][0]
    if not assisted:
        assert sizes[0] == sizes[1]


def test_no_depth_target_still_restores_the_ordinary_prefix(make_engine, provider, clock):
    outcomes = []
    for settings in (OFF, ON):
        engine = make_engine(**settings)
        engine.context_length, engine.threshold_tokens = 1_000_000, 200_000
        view = _view(135)
        for i in range(6):
            engine._dag.add_node(SummaryNode(session_id=engine._session_id, summary=f"group {i}", token_count=5_000,
                                             source_token_count=20_000, created_at=i))
        engine.ingest(view)
        provider.hook = lambda: setattr(clock, "offset", clock.offset + 10)
        _compress(engine, view)
        outcomes.append(_sweep(engine)["summary_prefix_target_tokens"])
    assert outcomes[0] == outcomes[1]


@pytest.mark.parametrize("turns", [545, 640])
def test_assisted_pass_clears_trigger_without_repeated_trials(make_engine, install_provider, monkeypatch, turns):
    view = _view(turns)
    engine = make_engine(**ON)
    engine.context_length, engine.threshold_tokens = 1_000_000, 750_000
    engine.ingest(view)
    engine._prepared_publication = engine._emission_binding()
    provider = install_provider(engine, *((1, SUMMARY),) * 40)
    trials, cut = {}, engine._cut_would_hide_raw_rows

    def timed(state):
        started = time.perf_counter()
        answer = cut(state)
        assert len(provider.calls) not in trials
        trials[len(provider.calls)] = time.perf_counter() - started
        return answer

    monkeypatch.setattr(engine, "_cut_would_hide_raw_rows", timed)
    result = _compress(engine, view)
    print("trial seconds", trials)
    assert sum(trials.values()) <= 1
    assert count_messages_tokens(result) < engine.threshold_tokens
    assert not trials  # plain text fits by the running estimate


def test_held_return_emits_each_summary_once(make_engine, provider, monkeypatch):
    engine = make_engine(**ON)
    engine.context_length, engine.threshold_tokens = 200_000, 150_000
    history = _view(100)
    engine.ingest(history)
    first = engine.compress(history, current_tokens=151_000)
    more = first + _view(145)[201:]
    engine.ingest(more)
    engine._prepared_publication = engine._emission_binding()
    monkeypatch.setattr(engine, "_hold_fit_only_applies", lambda *_: True)
    result = _compress(engine, more)
    assert result[-2:] == more[-2:]
    assert engine._summary_frontier_nodes()
    for node in engine._summary_frontier_nodes():
        assert str(result).count(f"node {node.node_id})]") == 1


@pytest.mark.parametrize("seconds", [3, 8])
def test_credited_savings_do_not_end_a_pass_that_would_drop_messages(tmp_path, provider, _isolated, clock, seconds):
    # 308,000 tokens on a window of 200,000, one ready piece: the depth target looked reached after four calls.
    view = [{"role": "system", "content": "system prompt"}]
    for i in range(196):
        view += [{"role": role, "content": f"[{i:03d}{role[0]}] " + payload_of(780)} for role in ("user", "assistant")]
    engine = _engine(tmp_path, window=200_000, **ON, background_leaf_prep_max_calls=1, incremental_max_depth=3)
    try:
        _turn_end(engine, view[:189], tokens_now=149_000)
        assert len(leaf_prep.ready_chain(engine._store.db_path, "conv", _frontier(engine))) == 1
        provider.hook = lambda: setattr(clock, "offset", clock.offset + seconds)
        shown = str(engine.compress(view, current_tokens=count_messages_tokens(view)))
        covered = {source for node in _leaves(engine) for source in node.source_ids}
        stored = engine._store.connection.execute("SELECT store_id, content FROM messages").fetchall()
        assert not [text[:6] for source, text in stored
                    if text.startswith("[") and source not in covered and text[:6] not in shown]
    finally:
        engine.shutdown()


@pytest.mark.parametrize("published", [True, False])
def test_a_held_return_keeps_a_picture_joined_to_a_summary(make_engine, provider, monkeypatch, published):
    engine = make_engine(**ON)
    engine.context_length, engine.threshold_tokens = 200_000, 150_000
    history = _view(100)
    engine.ingest(history)
    first = engine.compress(history, current_tokens=151_000)
    at = next(i for i, row in enumerate(first) if "Expand for details" in str(row.get("content")))
    # Hermes joins the summary and the next message of the same role into one row of parts.
    joined = {"role": "user", "content": [
        {"type": "text", "text": first[at]["content"]}, {"type": "text", "text": "keep the blue door"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}]}
    more = [*first[:at], joined, {"role": "assistant", "content": "about the door"}, *_view(145)[201:]]
    engine.ingest(more)
    if published:
        engine._prepared_publication = engine._emission_binding()
    monkeypatch.setattr(engine, "_hold_fit_only_applies", lambda *_: True)
    result = str(engine.compress(more, current_tokens=count_messages_tokens(more)))
    assert engine._last_compression_noop_reason == "held"
    assert result.count("keep the blue door") == 1 and "image_url" in result


@pytest.mark.parametrize("dropped", [True, False])
def test_a_job_whose_route_goes_ends_with_its_piece(tmp_path, provider, _isolated, dropped):
    view = [{"role": "system", "content": "system prompt"}]
    for i in range(96):
        view += [{"role": role, "content": f"[{i:03d}{role[0]}] " + payload_of(780)} for role in ("user", "assistant")]
    engine = _engine(tmp_path, window=200_000, **ON, incremental_max_depth=3)
    try:
        if dropped:
            provider.hook = lambda: leaf_prep._LEAF_PREP.drop_job((str(engine._store.db_path), "conv"))
        _turn_end(engine, view, tokens_now=149_000)
        assert leaf_prep._LEAF_PREP.wait_idle(10)
        ready = leaf_prep.ready_chain(engine._store.db_path, "conv", _frontier(engine))
        assert (len(ready) == provider.on("lcm-leaf-prep") == 1) if dropped else len(ready) > 1
    finally:
        engine.shutdown()
