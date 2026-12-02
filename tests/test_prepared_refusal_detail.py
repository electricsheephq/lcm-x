"""Prepared-leaf refusals explain the host boundary without changing promotion."""

import hashlib
import json
import logging

from hermes_lcm import compaction, leaf_prep, tokens
from tests.test_787_slice1_background_leaf_prep import (
    _crossing_view,
    _emission_crossing,
    _isolated,
    _merged,
    _prepared,
    _turn_end,
    engine,
    provider,
)

__all__ = ["_isolated", "engine", "provider"]  # pytest fixtures reused from #787

_REJECTION = "LCM prepared leaf promotion rejected: reason=host_unit_split "
_DETAIL = "LCM prepared leaf refusal detail: "
_DEBUG = "LCM prepared leaf refusal detail unavailable: "
# SHA-256 of sorted-key JSON from e2d15e4e with this fixture and the fake provider.
_BASE_LEAVES = "5ed1e00898144533644943f18948bc61276e1a44ac5f5dcf47a4e68f7909086c"
_BASE_RETURN = "e56200f8ef9ba5c28297d06011235c88b44c6fbfb9cce35d8df2942d49d12746"


def _prepared_view(engine, isolated):
    view = _crossing_view(engine)
    chain = _prepared(engine, isolated, view)
    mapped = engine._get_store_id_map_for_messages(view)
    last = chain[0].covered_store_ids[-1]
    end = next(i for i, row in enumerate(view) if mapped.get(id(row), 0) > last)
    assert end > 2 and view[end - 1]["role"] == "assistant"
    return view, chain, mapped, end


def _match(engine, view, tail_start, mapped):
    engine._current_compress_store_ids_by_message_id = mapped
    return engine._match_prepared_leaf(
        view[1:tail_start], view, [], set(), engine.threshold_tokens + 1,
        tokens.count_messages_tokens(view), fresh_tail_start=tail_start,
    )


def _detail(caplog, chain):
    messages = [record.getMessage() for record in caplog.records]
    rejection = messages.index(f"{_REJECTION}leaves={len(chain)}")
    details = [message for message in messages if message.startswith(_DETAIL)]
    assert len(details) == 1
    assert messages[rejection + 1] == details[0]
    return dict(field.split("=", 1) for field in details[0][len(_DETAIL):].split())


def test_d1_past_slice_mapping_interrupts_prefix(engine, _isolated, caplog):
    view, chain, mapped, end = _prepared_view(engine, _isolated)
    # Keep both the later-stored occurrence and the remaining slice rows in the host prefix.
    reordered = [*view[:2], view[end], *view[2:end], *view[end + 1:]]
    view[end]["message_uid"] = "synthetic-uid"

    with caplog.at_level(logging.INFO, logger="hermes_lcm.compaction"):
        assert _match(engine, reordered, len(reordered) - 2, mapped) is None

    assert _isolated.counters["rejected_host_unit_split"] == len(chain)
    detail = _detail(caplog, chain)
    assert detail["site"] == "match"
    assert int(detail["mapped_above_slice_in_prefix"]) >= 1
    assert int(detail["first_diff"]) == mapped[id(view[2])]
    assert detail["diff_host_index"] == "3"
    assert detail["k_high_mapped_id"] == str(mapped[id(view[end])])
    assert detail["k_high_has_uid"] == "1"
    assert "synthetic-uid" not in caplog.text


def test_d2_tool_group_straddles_slice_end(engine, _isolated, caplog):
    view, chain, mapped, end = _prepared_view(engine, _isolated)
    # The prepared view ended cleanly. The foreground view now spans the same stored-id
    # boundary with an assistant call and its tool result.
    call = {**view[end - 1], "tool_calls": [{"id": "synthetic-call"}]}
    result = {"role": "tool", "tool_call_id": "synthetic-call", "content": "fixture result"}
    mapped[id(call)] = mapped.pop(id(view[end - 1]))
    mapped[id(result)] = mapped.pop(id(view[end]))
    view[end - 1:end + 1] = [call, result]

    with caplog.at_level(logging.INFO, logger="hermes_lcm.compaction"):
        assert _match(engine, view, len(view) - 2, mapped) is None

    assert _isolated.counters["rejected_host_unit_split"] == len(chain)
    detail = _detail(caplog, chain)
    assert detail["tried"] == f"{end - 1}:tool_group"
    assert detail["consumed"] == "none"


def test_d3_fresh_tail_starts_inside_slice(engine, _isolated, caplog):
    view, chain, mapped, end = _prepared_view(engine, _isolated)
    tail_start = end - 1

    with caplog.at_level(logging.INFO, logger="hermes_lcm.compaction"):
        assert _match(engine, view, tail_start, mapped) is None

    assert _isolated.counters["rejected_host_unit_split"] == len(chain)
    detail = _detail(caplog, chain)
    assert detail["fresh_tail_start"] == str(tail_start)
    assert 0 < int(detail["consumed"].split("/")[1]) < int(detail["slice"].split("/")[1])
    assert detail["diff_side"] == "slice_only"
    assert int(detail["first_diff"]) == chain[0].covered_store_ids[-1]


def test_d4_promoted_leaf_has_no_refusal_detail(engine, _isolated, caplog):
    view = _crossing_view(engine)
    _prepared(engine, _isolated, view)

    with caplog.at_level(logging.INFO, logger="hermes_lcm.compaction"):
        engine.compress(view, current_tokens=tokens.count_messages_tokens(view))

    assert _isolated.counters["promoted"] >= 1
    assert all(not record.getMessage().startswith(_DETAIL) for record in caplog.records)


def _refused_pass(engine, prep, provider, monkeypatch):
    # End the prepared slice between an emission's text and its tool-call row.
    # The foreground view merges those two rows and has to publish its own leaf.
    monkeypatch.setattr(
        leaf_prep,
        "host_unit_boundary",
        lambda previous, following: bool(
            previous and following and previous.get("role") == following.get("role") == "assistant"
        ),
    )
    view = _emission_crossing(engine)
    _turn_end(engine, view)
    chain = leaf_prep.ready_chain(engine._store.db_path, "conv", 0)
    assert chain
    result = engine.compress(_merged(engine, view), current_tokens=tokens.count_messages_tokens(view))
    assert prep.counters["rejected_host_unit_split"] == len(chain)
    assert prep.counters["promoted"] == 0
    assert provider.on("MainThread") >= 1
    leaves = [
        (node.source_ids, node.summary)
        for node in engine._dag.get_session_nodes("S", limit=100_000)
        if node.depth == 0
    ]
    assert leaves
    return chain, leaves, result


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _assert_base_output(leaves, result):
    assert _digest(leaves) == _BASE_LEAVES
    assert _digest(result) == _BASE_RETURN


def test_d5_refused_pass_matches_base(engine, _isolated, provider, monkeypatch, caplog):
    with caplog.at_level(logging.INFO, logger="hermes_lcm.compaction"):
        chain, leaves, result = _refused_pass(engine, _isolated, provider, monkeypatch)
    _assert_base_output(leaves, result)
    _detail(caplog, chain)


def test_d6_detail_failure_leaves_pass_unchanged(engine, _isolated, provider, monkeypatch, caplog):
    def fail(*args):
        raise ValueError("must not be logged")

    monkeypatch.setattr(compaction, "_format_prepared_leaf_tried", fail)
    with caplog.at_level(logging.DEBUG, logger="hermes_lcm.compaction"):
        _, leaves, result = _refused_pass(engine, _isolated, provider, monkeypatch)

    _assert_base_output(leaves, result)
    messages = [record.getMessage() for record in caplog.records]
    assert [message for message in messages if message.startswith(_DEBUG)] == [_DEBUG + "ValueError"]
    assert not any(message.startswith(_DETAIL) for message in messages)
    assert "must not be logged" not in caplog.text


def test_d7_tried_is_capped():
    entries = [(k, "unequal") for k in range(19)]
    expected = ",".join(f"{k}:unequal" for k in range(16))
    assert compaction._format_prepared_leaf_tried(entries[:16]) == expected
    assert compaction._format_prepared_leaf_tried(entries) == expected + ",+3more"
