"""#3439: missing background work cannot buy extra time on the user's turn."""
import pytest

from hermes_lcm import leaf_prep
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryNode
from hermes_lcm.tokens import count_messages_tokens
from tests.test_787_slice1_background_leaf_prep import (
    _crossing_view, _engine, _frontier, _isolated as _isolated, _turn_end, provider as provider,
)
from tests.test_depth_catchup import _case, _compress, install_provider as install_provider
from tests.test_depth_target_ratio import (
    SUMMARY, _leaves, _stored_row_hashes, _sweep, _view,
    _pin_lcm_char_counter as _pin_lcm_char_counter, clock as clock, make_engine as make_engine,
)
from tests.test_issue_671_stub_first_exit import exit_engine, summaries as summaries, tool_view
from tests.test_promote_before_condensation import _prepare, _trace

PREP = dict(background_leaf_prep_enabled=True, background_merge_prep_enabled=True)


def _check(engine, before, view, result):
    assert result and result[-2:] == view[-2:]
    assert _stored_row_hashes(engine) == before
    covered = [source for node in _leaves(engine) for source in node.source_ids]
    assert len(covered) == len(set(covered))
    calls = [call["id"] for row in result for call in row.get("tool_calls", [])]
    assert calls == [row["tool_call_id"] for row in result if row["role"] == "tool"]
    for source, row in zip(before, view, strict=True):
        if row["role"] != "system" and source not in covered:
            assert any(shown["role"] == row["role"] and (
                shown.get("tool_call_id") == row["tool_call_id"] if row["role"] == "tool"
                else row["content"] in shown["content"]) for shown in result)
    if covered:
        assert any("Earlier turns." in row["content"] for row in result)


@pytest.mark.parametrize("system", [True, False])
@pytest.mark.parametrize("seconds", [37, 25])
def test_only_an_assisted_pass_with_both_preparations_limits_a_fitting_pass(
        make_engine, monkeypatch, install_provider, system, seconds):
    view = _view(8, with_tools=True)[0 if system else 1:]
    calls = []
    for leaf, merge in [(False, False), (True, False), (False, True), (True, True)]:
        engine, _ = _case(make_engine, monkeypatch, "depth" if leaf and merge else None, view=view,
                          background_leaf_prep_enabled=leaf, background_merge_prep_enabled=merge)
        before = _stored_row_hashes(engine)
        if leaf and merge:
            engine._prepared_publication = engine._emission_binding()
        provider = install_provider(engine, *((seconds, SUMMARY),) * 8)
        result = _compress(engine, view)
        _check(engine, before, view, result)
        assert _leaves(engine)
        calls.append((provider.calls, _sweep(engine)["stop_reason"]))
    assert calls[0] == calls[1] == calls[2]
    assert len(calls[0][0]) == (2 if seconds == 25 else 1)
    assert calls[3][0] == calls[0][0][:1]


@pytest.mark.parametrize("system", [True, False])
def test_ordinary_free_exit_never_pays_for_depth(make_engine, summaries, system):
    view = tool_view()[0 if system else 1:]
    engine = exit_engine(make_engine, temporal_rollups_enabled=False, depth_target_ratio=120 / 200_000, **PREP)
    engine.ingest(view)
    before = _stored_row_hashes(engine)
    result = engine.compress(view, current_tokens=count_messages_tokens(view))
    assert not summaries
    _check(engine, before, view, result)
    assert _sweep(engine)["stop_reason"] == "stub_first_exit"
    assert not _sweep(engine)["depth_target_met"]


@pytest.mark.parametrize("shipped", [24_000, 40_000])
def test_larger_preparation_pieces_keep_the_free_exit(make_engine, monkeypatch, summaries, shipped):
    # At 150k a prompt between 110k and 126k after stubbing fits with 24k pieces, but not with 40k.
    monkeypatch.setattr(LCMConfig, "leaf_chunk_tokens", shipped)  # it stays so when 40k becomes the default
    view = tool_view(pairs=13, prefix=_view(73)[1:])
    for settings in (dict(leaf_chunk_tokens=24_000), dict(PREP, depth_target_ratio=.60, leaf_chunk_tokens=40_000)):
        engine = make_engine(temporal_rollups_enabled=False, fresh_tail_pressure_yield_enabled=False, **settings)
        engine.threshold_tokens = 150_000
        engine.ingest(view)
        before = _stored_row_hashes(engine)
        assert count_messages_tokens(view) >= engine.threshold_tokens
        result = _compress(engine, view)
        assert not summaries
        assert 110_000 < count_messages_tokens(result) <= 126_000
        _check(engine, before, view, result)


@pytest.mark.parametrize("system", [True, False])
def test_one_ready_piece_still_leaves_one_ordinary_call(tmp_path, monkeypatch, clock, provider, system):
    engine = _engine(tmp_path, **PREP, depth_target_ratio=.3, background_leaf_prep_max_calls=1)
    try:
        view = _crossing_view(engine)[0 if system else 1:]
        _prepare(engine, view, 1)
        before = _stored_row_hashes(engine)
        events = _trace(monkeypatch, provider, clock, seconds=37)
        result = _compress(engine, view)
        _check(engine, before, view, result)
        assert events == ["promote", "leaf"]
        assert _sweep(engine)["stop_reason"] == "soft_target_reached"
    finally:
        engine.shutdown()


@pytest.mark.parametrize("system", [True, False])
@pytest.mark.parametrize("depth", [.60, 0])
def test_ordinary_leaf_keeps_its_size_with_larger_preparation(make_engine, provider, clock, system, depth):
    view = _view(100)[0 if system else 1:]
    engine = make_engine(**PREP, leaf_chunk_tokens=40_000, depth_target_ratio=depth, temporal_rollups_enabled=False)
    engine.threshold_tokens = 150_000
    engine.ingest(view)
    before = _stored_row_hashes(engine)
    provider.hook = lambda: setattr(clock, "offset", clock.offset + 37)
    result = _compress(engine, view)
    _check(engine, before, view, result)
    first = set(_leaves(engine)[0].source_ids)
    size = count_messages_tokens([row for key, row in zip(before, view, strict=True) if key in first])
    assert 23_000 < size <= 24_000


@pytest.mark.parametrize("system", [True, False])
def test_low_trigger_keeps_free_exit_without_a_depth_target(make_engine, summaries, system):
    view = tool_view(pairs=13, prefix=_view(62)[1:])[0 if system else 1:]
    engine = exit_engine(make_engine, **PREP, leaf_chunk_tokens=40_000, depth_target_ratio=.60,
                         temporal_rollups_enabled=False)
    engine.context_length, engine.threshold_tokens = 1_000_000, 130_000
    engine.ingest(view)
    before = _stored_row_hashes(engine)
    assert count_messages_tokens(view) >= engine.threshold_tokens
    result = _compress(engine, view)
    assert not summaries
    assert 90_000 < count_messages_tokens(result) <= 106_000
    _check(engine, before, view, result)


@pytest.mark.parametrize("system", [True, False])
@pytest.mark.parametrize("refuse", [False, True])
def test_free_cuts_suffice_after_one_promotion(tmp_path, monkeypatch, clock, provider, system, refuse):
    engine = _engine(tmp_path, window=200_000, **PREP, depth_target_ratio=.30, leaf_chunk_tokens=40_000,
                     background_leaf_prep_max_calls=1 + refuse, large_output_externalization_enabled=True,
                     large_output_externalization_threshold_chars=1_000_000,
                     large_output_active_replay_stubbing_enabled=True,
                     summary_prefix_target_tokens=5, fresh_tail_pressure_yield_enabled=False)
    try:
        view = tool_view(pairs=13, prefix=_view(73)[1:])[0 if system else 1:]
        _turn_end(engine, view)
        chain = leaf_prep.ready_chain(engine._store.db_path, "conv", _frontier(engine))
        assert len(chain) == 1 + refuse
        before = _stored_row_hashes(engine)
        events = _trace(monkeypatch, provider, clock, seconds=37)
        rejected = []
        match = engine._prepared_chunk_consumption

        def consumption(*args, **kwargs):
            if refuse and kwargs["prepared_end"] == chain[1].covered_end:
                rejected.append(kwargs["prepared_end"])
                return [], []
            return match(*args, **kwargs)

        monkeypatch.setattr(engine, "_prepared_chunk_consumption", consumption)
        result = _compress(engine, view)
        assert count_messages_tokens(result) < engine.threshold_tokens
        assert bool(rejected) == refuse
        assert events == ["promote"]
        assert _sweep(engine)["prepared_stop_line_tokens"] == engine.threshold_tokens
        assert _frontier(engine) == chain[0].covered_end
        assert _sweep(engine)["stop_reason"] == "prepared_leaves_promoted"
        _check(engine, before, view, result)
    finally:
        engine.shutdown()


def test_stored_prefix_and_previews_share_the_ordinary_leaf_limit(make_engine, clock, provider, monkeypatch):
    history = _view(130)[1:]
    view = history[60:]
    engine = make_engine(**PREP, leaf_chunk_tokens=40_000, depth_target_ratio=.60, temporal_rollups_enabled=False)
    engine.threshold_tokens = 150_000
    engine.ingest(history)
    before = _stored_row_hashes(engine)
    provider.hook = lambda: setattr(clock, "offset", clock.offset + 37)
    serialize = engine._serialize_messages_with_clip
    limits = []

    def record(*args, **kwargs):
        limits.append(kwargs.get("budget_tokens"))
        return serialize(*args, **kwargs)

    monkeypatch.setattr(engine, "_serialize_messages_with_clip", record)
    result = _compress(engine, view)
    assert result and result[-2:] == view[-2:]
    assert _stored_row_hashes(engine) == before
    first = set(_leaves(engine)[0].source_ids)
    size = count_messages_tokens([row for key, row in zip(before, history, strict=True) if key in first])
    assert 23_000 < size <= 24_000
    assert 24_000 in limits


@pytest.mark.parametrize("system", [True, False])
def test_refused_larger_try_cuts_and_clips_at_the_ordinary_limit(make_engine, clock, provider, monkeypatch, system):
    history = _view(160)[0 if system else 1:]
    view = history[:int(system)] + history[100 + int(system):]
    engine = make_engine(**PREP, leaf_chunk_tokens=40_000, depth_target_ratio=.60, temporal_rollups_enabled=False)
    engine.threshold_tokens = 150_000
    engine.ingest(history)
    route = engine._primary_summary_route()
    engine._foreground_estimates.record_call(route, 10)
    engine._foreground_estimates.leaf_seconds_per_token[route] = [10 / 24_000]
    serialize = engine._serialize_messages_with_clip
    attempts = []

    def record(rows, **kwargs):
        attempts.append((count_messages_tokens(rows), kwargs.get("budget_tokens")))
        return serialize(rows, **kwargs)

    def answer(prompt):
        if len(provider.calls) == 1:
            raise RuntimeError("context_length_exceeded")
        clock.offset += 37
        return SUMMARY

    monkeypatch.setattr(engine, "_serialize_messages_with_clip", record)
    provider.result = answer
    result = _compress(engine, view)
    assert result and result[-2:] == view[-2:]
    assert attempts[0][0] > 40_000
    size, clip = attempts[1]
    assert 23_000 < size <= 24_000 and clip == 24_000
    first = _leaves(engine)[0].source_ids
    assert first == list(_stored_row_hashes(engine))[int(system):int(system) + 30]
    assert all(f"node {node.node_id})]" in str(result) for node in engine._summary_frontier_nodes())


@pytest.mark.parametrize("system", [True, False])
# After one promotion the pass must go on. After three it could already stop.
@pytest.mark.parametrize(("index", "restart"), [(1, False), (3, False), (3, True), (2, True)])
def test_refused_piece_rejoins_the_ready_chain_after_one_ordinary_call(
        tmp_path, monkeypatch, clock, provider, system, index, restart):
    settings = dict(window=800_000, **PREP, depth_target_ratio=.60, leaf_chunk_tokens=40_000,
                    background_leaf_prep_max_calls=9 if index == 2 else 6)
    engine = _engine(tmp_path, **settings)
    try:
        if index == 2:
            # At this pace a 24k foreground call leaves less than the usual 4k minimum.
            engine._estimates_of_this_route().leaf_seconds_per_token[engine._primary_summary_route()] = [96 / 26_000]
        view = _view(395)[0 if system else 1:]
        _turn_end(engine, view, tokens_now=710_000)
        chain = leaf_prep.ready_chain(engine._store.db_path, "conv", _frontier(engine))
        end = chain[index].covered_end
        before = _stored_row_hashes(engine)
        # The host dropped a turn inside the refused piece. The visible rows alone no longer pay for its end.
        start = list(before).index(chain[index].covered_store_ids[0])
        shown = view[:start + 2] + view[start + 4:]
        match = engine._prepared_chunk_consumption

        def consumption(*args, **kwargs):
            if kwargs["prepared_end"] == end and _frontier(engine) == chain[index].start_frontier:
                return [], []
            return match(*args, **kwargs)

        monkeypatch.setattr(engine, "_prepared_chunk_consumption", consumption)
        provider.calls.clear()
        provider.hook = lambda: setattr(clock, "offset", clock.offset + 37)
        result = _compress(engine, shown)
        assert result and result[-2:] == view[-2:]
        assert len(provider.calls) == 1
        assert _leaves(engine)[-1].source_ids[0] == chain[index].covered_store_ids[0]
        _check(engine, before, view, result)
        frontier = _frontier(engine)
        assert 23_000 < count_messages_tokens(view[start:list(before).index(frontier) + 1]) <= 24_000

        if index == 2:
            assert 0 < count_messages_tokens(view[list(before).index(frontier) + 1:list(before).index(end) + 1]) < 4000

        # Only the gap needs a new summary. The next compaction can promote the original pieces behind it.
        engine.note_turn_complete()
        engine.note_turn_started()
        clock.offset += engine._config.background_leaf_prep_window_s + 1
        provider.calls.clear()
        extra = _view(475)[len(view) + int(not system):]
        refill = result + extra
        assert count_messages_tokens(refill) >= engine.threshold_tokens
        _turn_end(engine, refill)
        ready = leaf_prep.ready_chain(engine._store.db_path, "conv", frontier)
        assert len(provider.calls) == 1
        assert ready[0].start_frontier == frontier and ready[0].covered_end == end
        assert ready[1:] == chain[index + 1:] and ready[1] is chain[index + 1]
        provider.calls.clear()
        if restart:
            engine.shutdown()
            monkeypatch.setattr(leaf_prep, "_LEAF_PREP", leaf_prep._LeafPrep())
            engine = _engine(tmp_path, **settings)
            assert leaf_prep.ready_chain(engine._store.db_path, "conv", frontier) == ready
        before = _stored_row_hashes(engine)
        second = _compress(engine, refill)
        _check(engine, before, view + extra, second)
        assert _frontier(engine) >= chain[index + 1].covered_end
        assert not provider.calls
    finally:
        engine.shutdown()


@pytest.mark.parametrize("system", [True, False])
@pytest.mark.parametrize("late", [False, True], ids=["current", "late"])
def test_hidden_gap_publishes_in_the_job_that_closes_it_only_if_current(
        tmp_path, monkeypatch, provider, _isolated, system, late):
    engine = _engine(tmp_path, window=200_000, **PREP, leaf_chunk_tokens=40_000, depth_target_ratio=.60)
    try:
        history = _view(110)[0 if system else 1:]
        _turn_end(engine, history)
        key = str(engine._store.db_path), "conv"
        frontier = _frontier(engine)
        first, *saved = leaf_prep.ready_chain(*key, frontier)
        assert saved and first.covered_end == saved[0].start_frontier
        _isolated.reject(*key, [first], "host_unit_split")
        # A survival cut hid the entire gap. Even a late answer may still fit in the cache.
        engine._prep_cut = engine._emission_binding(), first.covered_end
        engine._store_complete_copy_exclusion_proofs = {}
        publish = leaf_prep._cut_publisher
        published = []

        def observe(*args):
            commit = publish(*args)

            def record(leaf, rows):
                published.append(leaf.covered_store_ids)
                return commit(leaf, rows)

            return record

        monkeypatch.setattr(leaf_prep, "_cut_publisher", observe)
        provider.calls.clear()
        if late:
            monkeypatch.setattr(_isolated, "_current", lambda *_: not provider.calls)
        engine._prepare_leaves_after_turn(history[int(system) + len(first.covered_store_ids):])
        assert _isolated.wait_idle(60)
        assert provider.calls == ["lcm-leaf-prep"]
        assert published == ([] if late else [first.covered_store_ids])
        assert getattr(engine, "_prepared_publication", None) == (None if late else engine._emission_binding())
        assert _frontier(engine) == (frontier if late else first.covered_end)
        assert leaf_prep.ready_chain(*key, _frontier(engine)) == ([first] if late else []) + saved
        if not late:
            # A held pass gets the old list from the host, without the node published during idle time.
            engine._start_sweep_budget_hold()
            shown = history[:int(system)] + history[int(system) + len(first.covered_store_ids):]
            provider.calls.clear()
            # A larger return can be refused. Hermes then supplies the same old list again.
            before = _stored_row_hashes(engine)
            for _ in range(3):
                result = engine.compress(shown, current_tokens=175_000)
                assert not provider.calls and engine._last_compression_noop_reason == "held"
                assert result[-2:] == shown[-2:]
                assert _stored_row_hashes(engine) == before
                for node in engine._summary_frontier_nodes():
                    assert str(result).count(f"node {node.node_id})]") == 1
    finally:
        engine.shutdown()


@pytest.mark.parametrize("system", [True, False])
@pytest.mark.parametrize("hidden, main_calls", [(32, 2), (60, 3), (62, 3), (92, 3), (130, 3), (150, 4)])
def test_hidden_leaves_do_not_spend_the_visible_leaf(make_engine, clock, provider, system, hidden, main_calls):
    history = _view(100 + hidden // 2)[0 if system else 1:]
    view = history[:int(system)] + history[int(system) + hidden:]
    engine = make_engine(**PREP, leaf_chunk_tokens=40_000, depth_target_ratio=.60, temporal_rollups_enabled=False)
    engine.threshold_tokens = 150_000
    engine.ingest(history)
    before = _stored_row_hashes(engine)
    engine._prepared_publication = engine._emission_binding()
    provider.hook = lambda: setattr(clock, "offset", clock.offset + 37)

    result = _compress(engine, view)

    # #4026 grants the fourth call only while the host list has not yet moved.
    assert len(provider.calls) <= main_calls
    assert engine._compress_host_rows_consumed > 0
    assert not engine._no_progress_hold
    assert count_messages_tokens(result) < count_messages_tokens(view)
    assert all(f"node {node.node_id})]" in str(result) for node in _leaves(engine))
    _check(engine, before, history, result)


@pytest.mark.parametrize("system", [True, False])
def test_hidden_leaf_below_threshold_keeps_the_list(make_engine, clock, provider, system):
    history = _view(130)[0 if system else 1:]
    view = history[:int(system)] + history[int(system) + 94:]
    engine = make_engine(**PREP, leaf_chunk_tokens=40_000, depth_target_ratio=.60, temporal_rollups_enabled=False)
    engine.threshold_tokens = 150_000
    engine.ingest(history)
    provider.hook = lambda: setattr(clock, "offset", clock.offset + 37)

    assert _compress(engine, view) == view
    assert len(provider.calls) == 1
    assert engine.get_status()["no_progress_hold"]["reason"] == "hidden_only"


@pytest.mark.parametrize("system", [False, True])
@pytest.mark.parametrize("window, turns, expected", [
    (200_000, 110, 1), (200_000, 130, 2), (200_000, 145, 3),
    (1_000_000, 525, 1), (1_000_000, 560, 2), (1_000_000, 575, 3),
])
@pytest.mark.parametrize("seconds", [1, 37])
def test_assisted_pass_clears_the_trigger_within_the_ordinary_budget(
        make_engine, install_provider, system, window, turns, expected, seconds):
    view = _view(turns)[int(not system):]
    engine = make_engine(**PREP, leaf_chunk_tokens=40_000, depth_target_ratio=.60, temporal_rollups_enabled=False)
    engine.context_length, engine.threshold_tokens = window, window * 3 // 4
    engine.ingest(view)
    before = _stored_row_hashes(engine)
    # The worker already published a hidden piece. The separate publication test checks this handoff.
    engine._prepared_publication = engine._emission_binding()
    provider = install_provider(engine, *((seconds, SUMMARY),) * 12)
    result = _compress(engine, view)
    assert "_prepared_publication" not in vars(engine)
    # Slow calls can only exceed the soft budget to keep raw rows visible. With time left,
    # keep going to avoid sending the very next turn straight back to compaction.
    if seconds == 1:
        assert count_messages_tokens(result) < engine.threshold_tokens
    else:
        assert len(provider.calls) == expected
    assert max(deadline for _, _, deadline, _ in provider.calls) <= 120
    _check(engine, before, view, result)
    covered = [source for node in _leaves(engine) for source in node.source_ids]
    assert covered == list(before)[int(system):int(system) + len(covered)]
    # A shorter tag can occur inside another row. Check the entire unsummarized suffix in order.
    remaining = view[int(system) + len(covered):]
    assert all(row["role"] == shown["role"] and shown["content"].endswith(row["content"])
               for row, shown in zip(remaining, result[-len(remaining):], strict=True))


@pytest.mark.parametrize("system", [False, True])
@pytest.mark.parametrize("seconds, turns, limit", [(37, 170, 3), (1, 216, 9)])
def test_a_cut_cannot_extend_the_deadline(make_engine, install_provider, system, seconds, turns, limit):
    # On a slow route the clock ends the pass and the rest is cut. On a fast one the pass goes on until nothing
    # would leave without a summary: nine pieces of 24,000 where main took six full-size ones.
    view = _view(turns)[int(not system):]
    engine = make_engine(**PREP, leaf_chunk_tokens=40_000, depth_target_ratio=.60, temporal_rollups_enabled=False)
    engine.threshold_tokens = 150_000
    engine.ingest(view)
    # The worker already published a hidden piece. The separate publication test checks this handoff.
    engine._prepared_publication = engine._emission_binding()
    provider = install_provider(engine, *((seconds, SUMMARY),) * 12)
    result = _compress(engine, view)
    assert len(provider.calls) == limit
    assert max(deadline for _, _, deadline, _ in provider.calls) <= 120
    assert result and result[-2:] == view[-2:]
    assert all(f"node {node.node_id})]" in str(result) for node in _leaves(engine))
    assert hasattr(engine, "_prep_cut") == (seconds == 37)  # set by the first cut


@pytest.mark.parametrize("system", [False, True])
@pytest.mark.parametrize("condition", ["empty", "refused", "held", "failed", "other_chat", "prefix", "focus"])
def test_without_a_usable_piece_the_pass_matches_preparation_off(
        make_engine, clock, monkeypatch, provider, system, condition):
    view = _view(72, with_tools=True)[int(not system):]
    outcomes = []
    for enabled in (False, True):
        engine = make_engine(background_leaf_prep_enabled=enabled, background_merge_prep_enabled=enabled,
                             leaf_chunk_tokens=40_000 if enabled else 24_000, depth_target_ratio=.60 if enabled else 0,
                             temporal_rollups_enabled=False, proactive_recall_enabled=False)
        engine.threshold_tokens = 150_000
        if condition == "prefix":
            # 30k is above the ordinary merge threshold but below the worker's 40k piece.
            for i in range(6):
                engine._dag.add_node(SummaryNode(session_id=engine._session_id, summary=f"group {i}",
                                                 token_count=5_000, source_token_count=20_000, created_at=i))
        engine.ingest(view)
        if enabled and condition == "other_chat":
            engine._prepared_publication = {**engine._emission_binding(), "conversation_id": "other"}
        elif enabled and condition not in ("empty", "prefix", "focus"):
            if condition == "held":
                monkeypatch.setattr(leaf_prep, "_single_slot_hold", lambda job: True)
            if condition == "failed":
                provider.result = TimeoutError("timed out")
            _turn_end(engine, view)
            if condition == "refused":
                assert provider.calls
                monkeypatch.setattr(engine, "_prepared_chunk_consumption", lambda *a, **k: ([], []))
            elif condition == "held":
                assert not provider.calls
            else:
                assert provider.calls
        before = _stored_row_hashes(engine)
        provider.calls.clear()
        prompts = []
        provider.result = lambda prompt: prompts.append(prompt) or SUMMARY
        provider.hook = lambda: setattr(clock, "offset", clock.offset + 10)
        result = _compress(engine, view, focus_topic="topic" if condition == "focus" else None)
        _check(engine, before, view, result)
        outcomes.append((len(prompts), [node.source_ids for node in _leaves(engine)], result))
        provider.calls.clear()
        provider.hook = None
    assert outcomes[0][0] > 1
    assert outcomes[1] == outcomes[0]
