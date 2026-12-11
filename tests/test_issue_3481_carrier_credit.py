"""A replayed summary carrier credits only the user row removed by the leaf."""

import logging
from typing import NamedTuple

import pytest

from hermes_lcm import leaf_prep, tokens
from hermes_lcm.dag import SummaryNode
from tests.test_787_slice1_background_leaf_prep import CHUNK, PAD, WINDOW, _engine, _frontier, _turn_end, _view
from tests.test_787_slice1_background_leaf_prep import _isolated as _isolated
from tests.test_787_slice1_background_leaf_prep import provider as provider

OLD_SUMMARY = "Earlier synthetic turns." + PAD * 34
RENDERING_TOLERANCE = 200


class Advance(NamedTuple):
    rows: list[dict]
    remainder: str | None
    before: int
    after: int
    summary_tokens: int
    prepared: bool
    node_id: int
    stop: str

    def carried_row_estimate(self):
        assert self.remainder is not None
        rows = [{**self.rows[0], "content": self.remainder}, *self.rows[1:]]
        return self.before - tokens.count_messages_tokens(rows) + self.summary_tokens


@pytest.fixture
def make_engine(tmp_path, provider):
    instances = []

    def make(*, depth=0):
        engine = _engine(
            tmp_path / str(len(instances)),
            depth_target_ratio=depth / WINDOW,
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


def _carrier_crossing(engine, *, prepared):
    raw = _view(31)[1:]
    engine.ingest(raw)
    engine._dag.add_node(SummaryNode(
        session_id="S", depth=0, summary=OLD_SUMMARY, token_count=tokens.count_tokens(OLD_SUMMARY),
        source_token_count=40_000, source_ids=[], source_type="messages", created_at=1.0,
    ))
    view = engine._assemble_context(None, raw)
    assert engine._generated_context_carrier_remainder(view[0]) == raw[0]["content"]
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
            remainder = engine._generated_context_carrier_remainder(rows[0]) if rows else None
            before = state.estimated_active_tokens
            outcome = advance(state, leaf, done)
            records.append(Advance(
                rows, remainder, before, state.estimated_active_tokens, leaf.summary_tokens,
                leaf.prepared is not None, leaf.node.node_id, state.sweep_stop_reason,
            ))
            return outcome

        monkeypatch.setattr(engine, "_advance_after_leaf", traced)
        return records

    return observe


def _compress(engine, view, caplog):
    with caplog.at_level(logging.INFO):
        return engine.compress(view, current_tokens=tokens.count_messages_tokens(view))


def _promotion_credit(caplog):
    record = next(record for record in caplog.records if record.msg.startswith("LCM promoted "))
    return record.args[1]


def test_promoted_credit_matches_recount(make_engine, advances, caplog):
    engine = make_engine()
    view = _carrier_crossing(engine, prepared=True)
    leaves = advances(engine)
    result = _compress(engine, view, caplog)

    assert leaves[0].remainder is not None and all(leaf.prepared for leaf in leaves)
    assert OLD_SUMMARY in result[0]["content"]
    record = next(record for record in caplog.records if record.msg.startswith("LCM compaction #"))
    before, after = record.args[5:7]
    credit = _promotion_credit(caplog)
    assert abs(credit - (before - after)) <= RENDERING_TOLERANCE, (credit, before, after)


def test_promotion_stop_respects_low_water_recount(make_engine, advances, caplog):
    engine = make_engine()
    view = _carrier_crossing(engine, prepared=True)
    leaves = advances(engine)
    result = _compress(engine, view, caplog)

    assert leaves[0].remainder is not None and leaves[0].prepared
    stop = engine._last_threshold_full_sweep["stop_reason"]
    low_water = leaf_prep.levels(engine.threshold_tokens, engine.context_length, CHUNK)[1]
    recounted = tokens.count_messages_tokens(result)
    assert stop != "prepared_leaves_promoted" or recounted <= low_water, (stop, recounted, low_water)


def test_foreground_leaf_credits_only_carried_row(make_engine, advances, caplog):
    engine = make_engine()
    view = _carrier_crossing(engine, prepared=False)
    leaves = advances(engine)
    _compress(engine, view, caplog)

    first = leaves[0]
    assert not first.prepared and first.remainder is not None
    expected = first.carried_row_estimate()
    assert first.after == expected, (first.after, expected)


def test_depth_target_uses_carried_row_credit(make_engine, advances, caplog):
    target = 35_000
    engine = make_engine(depth=target)
    view = _carrier_crossing(engine, prepared=True)
    leaves = advances(engine)
    result = _compress(engine, view, caplog)

    first = leaves[0]
    assert first.prepared and first.remainder is not None
    expected = first.carried_row_estimate()
    assert first.after == expected and first.stop != "depth_target_reached", (first.after, expected, first.stop)
    stop = engine._last_threshold_full_sweep["stop_reason"]
    recounted = tokens.count_messages_tokens(result)
    assert stop != "depth_target_reached" or recounted <= target, (stop, recounted, target)


@pytest.mark.parametrize("leading_system", [True, False], ids=["system-first", "no-carrier"])
def test_ordinary_leaf_credit_is_unchanged(make_engine, advances, caplog, leading_system):
    engine = make_engine()
    view = _view(48)
    if not leading_system:
        view = view[1:]
    _turn_end(engine, view)
    leaves = advances(engine)
    _compress(engine, view, caplog)

    assert leaves and all(leaf.remainder is None for leaf in leaves)
    expected = sum(tokens.count_messages_tokens(leaf.rows) - leaf.summary_tokens for leaf in leaves if leaf.prepared)
    assert expected > 0
    assert _promotion_credit(caplog) == expected


def test_stored_carrier_leaf_source_tokens_are_unchanged(make_engine, advances, caplog):
    engine = make_engine()
    view = _carrier_crossing(engine, prepared=True)
    stored = engine._store.get_session_messages("S", limit=1_000)
    leaves = advances(engine)
    _compress(engine, view, caplog)

    first = leaves[0]
    assert first.remainder is not None and first.prepared
    assert engine._dag.get_node(first.node_id).source_token_count == tokens.count_messages_tokens(first.rows)
    assert engine._store.get_session_messages("S", limit=1_000) == stored
