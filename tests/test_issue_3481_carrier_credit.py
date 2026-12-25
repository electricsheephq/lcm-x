"""A replayed summary carrier credits only the user row removed by the leaf."""

import json
import logging
from typing import NamedTuple

import pytest

from hermes_lcm import compaction, leaf_prep, survival_fit, tokens
from hermes_lcm.dag import SummaryNode
from hermes_lcm.stuck_window import ResetPass
from tests.test_787_slice1_background_leaf_prep import (
    CHUNK,
    PAD,
    WINDOW,
    _engine,
    _frontier,
    _second_crossing_view,
    _turn_end,
    _view,
)
from tests.test_787_slice1_background_leaf_prep import _isolated as _isolated
from tests.test_787_slice1_background_leaf_prep import provider as provider
from tests.old_joined_row import old_joined_rows  # noqa: F401  (a fixture, asked for by name)

OLD_SUMMARY = "Earlier synthetic turns." + PAD * 34
RENDERING_TOLERANCE = 200


class Advance(NamedTuple):
    rows: list[dict]
    remainders: tuple[str | None, ...]
    before: int
    after: int
    summary_tokens: int
    prepared: bool
    node_id: int
    stop: str

    @property
    def remainder(self):
        return self.remainders[0]

    def carried_row_estimate(self, scale=1):
        assert any(self.remainders)
        rows = [
            row if remainder is None else {**row, "content": remainder}
            for row, remainder in zip(self.rows, self.remainders, strict=True)
        ]
        freed = tokens.count_messages_tokens(rows) - self.summary_tokens
        return self.before - round(freed * scale)


@pytest.fixture
def make_engine(tmp_path, provider):
    instances = []

    def make(*, depth=0, window=WINDOW, background_leaf_prep_enabled=True):
        engine = _engine(
            tmp_path / str(len(instances)),
            window=window,
            depth_target_ratio=depth / window,
            background_leaf_prep_enabled=background_leaf_prep_enabled,
            proactive_recall_enabled=False,
            survival_fit=False,
            embeddings_enabled=False,
            summary_prefix_target_tokens=50_000,
        )
        instances.append(engine)
        return engine

    yield make
    for engine in instances:
        engine.shutdown()


def _summary_crossing(engine, *, prepared, turns=31, system=False, preceding_rows=0):
    system_row, *raw = _view(turns)
    engine.ingest([system_row, *raw] if system else raw)
    engine._dag.add_node(SummaryNode(
        session_id="S", depth=0, summary=OLD_SUMMARY, token_count=tokens.count_tokens(OLD_SUMMARY),
        source_token_count=40_000, source_ids=[], source_type="messages", created_at=1.0,
    ))
    view = [
        *raw[:preceding_rows],
        *engine._assemble_context(system_row if system else None, raw[preceding_rows:]),
    ]
    if system:
        # Assembly appends the LCM note to the system prompt: same role, the original prompt first.
        assert view[0]["role"] == "system" and view[0]["content"].startswith(system_row["content"])
        assert OLD_SUMMARY in view[1]["content"]
    else:
        remainder = engine._generated_context_carrier_remainder(view[preceding_rows])
        assert remainder == raw[preceding_rows]["content"]
    assert tokens.count_messages_tokens(raw) < engine.threshold_tokens < tokens.count_messages_tokens(view)
    if prepared:
        _turn_end(engine, view)
        assert leaf_prep.ready_chain(engine._store.db_path, "conv", _frontier(engine))
    return view


@pytest.fixture
def advances(monkeypatch):
    def observe(engine):
        records = []
        advance = engine._advance_after_leaf

        def traced(state, leaf, done):
            rows = leaf.source_lookup_chunk
            remainders = tuple(engine._generated_context_carrier_remainder(row) for row in rows)
            before = state.estimated_active_tokens
            outcome = advance(state, leaf, done)
            records.append(Advance(
                rows, remainders, before, state.estimated_active_tokens, leaf.summary_tokens,
                leaf.prepared is not None, leaf.node.node_id, state.sweep_stop_reason,
            ))
            return outcome

        monkeypatch.setattr(engine, "_advance_after_leaf", traced)
        return records

    return observe


def _compress(engine, view, caplog, *, observed=None):
    if observed is None:
        observed = tokens.count_messages_tokens(view)
    with caplog.at_level(logging.INFO):
        return engine.compress(view, current_tokens=observed)


def _promotion_credit(caplog):
    record = next(record for record in caplog.records if record.msg.startswith("LCM promoted "))
    return record.args[1]


@pytest.mark.usefixtures("old_joined_rows")
def test_promoted_credit_matches_recount(make_engine, provider, advances, caplog):
    engine = make_engine()
    view = _second_crossing_view(engine, provider)
    _, prior_nodes = engine._verified_lcm_summary_prefix(view[0]["content"])
    leaves = advances(engine)
    result = _compress(engine, view, caplog)

    assert leaves[0].remainder is not None and all(leaf.prepared for leaf in leaves)
    _, output_nodes = engine._verified_lcm_summary_prefix(result[0]["content"])
    assert prior_nodes and set(prior_nodes) <= set(output_nodes)
    record = next(record for record in caplog.records if record.msg.startswith("LCM compaction #"))
    before, after = record.args[5:7]
    credit = _promotion_credit(caplog)
    assert abs(credit - (before - after)) <= RENDERING_TOLERANCE, (credit, before, after)


@pytest.mark.usefixtures("old_joined_rows")
def test_promotion_stop_respects_low_water_recount(make_engine, advances, caplog):
    engine = make_engine()
    view = _summary_crossing(engine, prepared=True)
    leaves = advances(engine)
    result = _compress(engine, view, caplog)

    assert leaves[0].remainder is not None and leaves[0].prepared
    stop = engine._last_threshold_full_sweep["stop_reason"]
    low_water = leaf_prep.levels(engine.threshold_tokens, engine.context_length, CHUNK)[1]
    recounted = tokens.count_messages_tokens(result)
    assert stop == "prepared_leaves_promoted"
    assert recounted <= low_water, (recounted, low_water)


@pytest.mark.usefixtures("old_joined_rows")
def test_foreground_leaf_credits_only_carried_row(make_engine, advances, caplog):
    engine = make_engine()
    view = _summary_crossing(engine, prepared=False)
    leaves = advances(engine)
    _compress(engine, view, caplog)

    first = leaves[0]
    assert not first.prepared and first.remainder is not None
    expected = first.carried_row_estimate()
    assert first.after == expected, (first.after, expected)


@pytest.mark.usefixtures("old_joined_rows")
@pytest.mark.parametrize("scale", [1, 1.1])
def test_depth_target_uses_carried_row_credit(make_engine, advances, caplog, monkeypatch, scale):
    target = 35_000
    engine = make_engine(depth=target)
    view = _summary_crossing(engine, prepared=True)
    leaves = advances(engine)

    def host_estimate(rows):
        return round(tokens.count_messages_tokens(rows) * scale)

    monkeypatch.setattr(survival_fit, "_host_estimate", host_estimate)
    result = _compress(engine, view, caplog, observed=host_estimate(view))

    first = leaves[0]
    assert first.prepared and first.remainder is not None
    assert engine._last_threshold_full_sweep["depth_token_scale"] == pytest.approx(scale)
    expected = first.carried_row_estimate(host_estimate(view) / tokens.count_messages_tokens(view))
    assert first.after == expected and first.stop != "depth_target_reached", (first.after, expected, first.stop)
    stop = engine._last_threshold_full_sweep["stop_reason"]
    recounted = host_estimate(result)
    assert stop != "depth_target_reached" or recounted <= target, (stop, recounted, target)


@pytest.mark.parametrize("shape", ["system-first", "no-carrier", "summary-behind-system"])
def test_ordinary_leaf_credit_is_unchanged(make_engine, advances, caplog, shape):
    engine = make_engine()
    if shape == "summary-behind-system":
        view = _summary_crossing(engine, prepared=True, system=True)
    else:
        view = _view(48)
        if shape == "no-carrier":
            view = view[1:]
        _turn_end(engine, view)
    leaves = advances(engine)
    _compress(engine, view, caplog)

    assert leaves and all(not any(leaf.remainders) for leaf in leaves)
    expected = sum(tokens.count_messages_tokens(leaf.rows) - leaf.summary_tokens for leaf in leaves if leaf.prepared)
    assert expected > 0
    assert _promotion_credit(caplog) == expected


@pytest.mark.usefixtures("old_joined_rows")
def test_stored_carrier_leaf_source_tokens_are_unchanged(make_engine, advances, caplog):
    engine = make_engine()
    view = _summary_crossing(engine, prepared=True)
    stored = engine._store.get_session_messages("S", limit=1_000)
    leaves = advances(engine)
    _compress(engine, view, caplog)

    first = leaves[0]
    assert first.remainder is not None and first.prepared
    assert engine._dag.get_node(first.node_id).source_token_count == tokens.count_messages_tokens(first.rows)
    assert engine._store.get_session_messages("S", limit=1_000) == stored


@pytest.mark.usefixtures("old_joined_rows")
def test_carrier_credit_at_a_wider_window(make_engine, advances, caplog):
    engine = make_engine(window=120_000)
    view = _summary_crossing(engine, prepared=True, turns=80)
    leaves = advances(engine)
    _compress(engine, view, caplog)

    first = leaves[0]
    assert first.prepared and first.remainder is not None
    assert first.after == first.carried_row_estimate()


@pytest.mark.usefixtures("old_joined_rows")
def test_promoted_carrier_credit_with_no_summary_route(make_engine, advances, caplog, monkeypatch, provider):
    engine = make_engine()
    view = _summary_crossing(engine, prepared=True)
    leaves = advances(engine)
    monkeypatch.setattr(engine, "_summary_route_available", lambda: False)

    def unexpected_call():
        pytest.fail("the already prepared leaves need no summarizer")

    provider.hook = unexpected_call
    _compress(engine, view, caplog)

    first = leaves[0]
    assert first.remainder is not None and all(leaf.prepared for leaf in leaves)
    assert first.after == first.carried_row_estimate()


@pytest.mark.usefixtures("old_joined_rows")
def test_carrier_credit_in_the_second_leaf(make_engine, advances, caplog):
    engine = make_engine()
    view = _summary_crossing(engine, prepared=False, preceding_rows=4)
    leaves = advances(engine)
    _compress(engine, view, caplog)

    assert not any(leaves[0].remainders)
    second = leaves[1]
    assert not second.prepared and OLD_SUMMARY in second.rows[1]["content"]
    assert second.remainders[1] == _view(31)[5]["content"]
    assert second.after == second.carried_row_estimate()


@pytest.mark.usefixtures("old_joined_rows")
def test_nested_carrier_credits_the_inner_carrier(make_engine, advances, caplog):
    engine = make_engine()
    view = _summary_crossing(engine, prepared=False)
    inner = view[0]["content"]
    prefix = inner.removesuffix(_view(31)[1]["content"])
    view[0] = {**view[0], "content": prefix + inner}
    leaves = advances(engine)
    _compress(engine, view, caplog)

    # A host join with two newlines leaves the inner carrier in the credited row.
    # This pass strips only the outer prefix, which assembly renders once again.
    first = leaves[0]
    assert not first.prepared and first.remainder == inner
    assert first.after == first.carried_row_estimate()


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="#3481 sibling site: resume credits a regenerated carrier prefix")
def test_resuming_committed_leaves_credits_only_the_carried_row(make_engine, provider, advances, caplog):
    engine = make_engine()
    view = _second_crossing_view(engine, provider)
    _compress(engine, view, caplog)
    dropped, _, summary_tokens, kept = engine._committed_replay_drops(view, 0)
    remainder = engine._generated_context_carrier_remainder(view[0])
    if not dropped or dropped[0] != 0 or kept or remainder is None:
        pytest.fail("the committed replay must drop the carrier and its covered prefix")
    credited = [{**view[0], "content": remainder}, *(view[i] for i in dropped[1:])]
    expected = tokens.count_messages_tokens(view) - tokens.count_messages_tokens(credited) + summary_tokens

    leaves = advances(engine)
    _compress(engine, view, caplog)

    assert leaves[0].before == expected


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="#3481 sibling site: masked reset credits an unproved row that stays live")
def test_masked_reset_credits_only_the_removed_host_prefix(make_engine):
    engine = make_engine()
    proved = {"role": "user", "content": "durable source alpha " * 120}
    unproved = {"role": "assistant", "content": "unproved row remains live " * 90}
    fresh = {"role": "user", "content": "fresh user turn"}
    view = [proved, unproved, fresh]
    engine.ingest([proved])

    # Start at the post-mask boundary with one proof and one unmatched host row.
    record = {"state": "armed", "session": "S", "conversation": "conv"}
    engine._store.write_metadata_json(["stuck_window_reset:S"], json.dumps(record))
    reset = ResetPass(
        engine, "S", "conv", engine._store, view, view, record,
        masked=True, full_map=engine._get_store_id_map_for_messages([proved]), tail=2,
    )
    state = compaction._CompressionState(
        working_messages=view, pressure_messages=view, window_reset=reset,
        estimated_active_tokens=tokens.count_messages_tokens(view), budget=engine._new_foreground_budget(),
    )
    engine._begin_compression(state, view)
    engine._compress_run.store_ids_by_message_id = reset.direct_map(view)
    engine._store_complete_cut = False
    engine._store_complete_copy_exclusion_proofs = []
    leaf = compaction._LeafState(
        selected_raw_chunk=view[:2], compacted_chunk=view[:2], summary_input_chunk=view[:2],
        summary_text="Compressed stored source.",
    )
    built, _ = engine._build_leaf_publication(state, leaf, set())
    published, _ = engine._publish_selected_leaf(state, leaf) if built == "next" else (None, None)
    if published != "next" or leaf.selected_raw_len != 1 or leaf.source_lookup_chunk != view[:2]:
        pytest.fail("the masked leaf must publish while retaining the unproved row")
    engine._advance_after_leaf(state, leaf, lambda *_: 0.0)
    if state.working_messages != [unproved, fresh]:
        pytest.fail("the unproved row must remain live")

    expected = tokens.count_messages_tokens(state.working_messages) + leaf.summary_tokens
    assert state.estimated_active_tokens == expected
