"""Prepared-leaf refusals explain the host boundary without changing promotion."""

from tests.old_form import old_form, without_spans
import hashlib
import json
import logging
from types import SimpleNamespace

import pytest

from hermes_lcm import compaction, leaf_prep, tokens
from hermes_lcm.summary_stamps import without_span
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
_UNMAPPED = "LCM prepared leaf refusal unmapped row: "
_OMITTED = "LCM prepared leaf refusal unmapped rows omitted: "
# SHA-256 of sorted-key JSON from e2d15e4e with this fixture and the fake provider.
_BASE_LEAVES = "5ed1e00898144533644943f18948bc61276e1a44ac5f5dcf47a4e68f7909086c"
_BASE_RETURN = "e56200f8ef9ba5c28297d06011235c88b44c6fbfb9cce35d8df2942d49d12746"
# Captured with _four_unmapped_users(suffix=True) on the deed2557 archive.
_BASE_FOUR_UNMAPPED_DETAIL = (
    "LCM prepared leaf refusal detail: site=match slice=7..100/94 frontier=6 candidate_rows=117 "
    "fresh_tail_start=118 k_high=94 k_low=94 k_high_mapped_id=101 k_high_has_uid=1 tried=94:none:row_unrepresented "
    "consumed=none lineage_n=na first_diff=none diff_side=none diff_role=na diff_host_index=none diff_mapped=0 "
    "diff_has_uid=0 unmapped_in_prefix=4 mapped_above_slice_in_prefix=1 hidden_in_slice=4 blocked=0 excluded=0 "
    "empty_reason=row_unrepresented hole=none"
)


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
        view[1:tail_start], view, [], set(), engine.threshold_tokens + 1, fresh_tail_start=tail_start,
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
    assert _digest([(ids, without_span(text)) for ids, text in leaves]) == _BASE_LEAVES
    assert _digest(old_form(without_spans(result))) == _BASE_RETURN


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


def _four_unmapped_users(engine, prep, caplog, monkeypatch, *, suffix):
    # Import locally because the reproduction module also uses _detail and _match.
    from tests.test_repro_her_refusals import _d_rows, _prepare

    before, stored, after = _d_rows()
    monkeypatch.setattr(engine._config, "leaf_chunk_tokens", tokens.count_messages_tokens(stored))
    view, mapped, chain = _prepare(engine, [*stored, *after], prior=before)
    positions = [i for i, row in enumerate(stored, start=1) if row["role"] == "user"][2:6]
    host = list(view)
    for position in positions:
        content = view[position]["content"] + " élan" if suffix else f"host payload {position - 1}"
        host[position] = dict(view[position], content=content)
    host_map = engine._get_store_id_map_for_messages(host)
    assert [host_map.get(id(host[i])) for i in range(1, 95)] == [
        None if i in positions else mapped[id(view[i])] for i in range(1, 95)
    ]

    caplog.clear()
    with caplog.at_level(logging.INFO):
        engine.compress(host, current_tokens=engine.threshold_tokens + 1)
    assert prep.counters["rejected_host_unit_split"] == len(chain)
    assert prep.counters["promoted"] == 0
    detail = _detail(caplog, chain)
    assert detail["unmapped_in_prefix"] == detail["hidden_in_slice"] == "4"
    expected = [(i - 1, len(host[i]["content"]), mapped[id(view[i])]) for i in positions]
    return expected


@pytest.mark.parametrize("suffix", [True, False], ids=["strict-prefix", "unrelated"])
def test_d8_four_unmapped_users(engine, _isolated, caplog, monkeypatch, suffix):
    expected = _four_unmapped_users(engine, _isolated, caplog, monkeypatch, suffix=suffix)
    messages = [record.getMessage() for record in caplog.records]
    detail = next(message for message in messages if message.startswith(_DETAIL))
    if suffix:
        assert detail == _BASE_FOUR_UNMAPPED_DETAIL
    rows = [message for message in messages if message.startswith(_UNMAPPED)]
    start = messages.index(detail) + 1
    assert rows == messages[start:start + 4]
    span = detail.split(" slice=", 1)[1].split()[0]
    assert rows == [
        f"{_UNMAPPED}site=match slice={span} prefix_index={index} role=user content_kind=str "
        f"content_len={length} has_uid=0 has_api_content=0 api_len=-1 display_kind=none "
        f"hidden_prefix_n={int(suffix)} hidden_prefix_id={store_id if suffix else 'none'} hidden_equal_n=0"
        for index, length, store_id in expected
    ]
    assert not any(message.startswith(_OMITTED) for message in messages)


def _log_synthetic_refusal(engine, provider, stored, host, mapped, caplog, *, k_high=None, site="match"):
    with caplog.at_level(logging.DEBUG):
        engine.ingest(stored)
        conn = engine._store.connection
        ids = tuple(row[0] for row in conn.execute("SELECT store_id FROM messages ORDER BY store_id"))
        assert len(ids) == len(stored)
        leaf = SimpleNamespace(covered_store_ids=ids, start_frontier=0)
        engine._current_compress_store_ids_by_message_id = {
            id(row): store_id for row, store_id in zip(host, mapped, strict=True) if store_id is not None
        }
        statements = []
        call_count = len(provider.calls)
        changes = conn.total_changes
        conn.set_trace_callback(statements.append)
        try:
            engine._log_prepared_leaf_refusal(
                site, leaf, host, host, mapped, None, (len(host) if k_high is None else k_high, 0),
                compaction._PreparedLeafRefusal(),
            )
        finally:
            conn.set_trace_callback(None)
        assert conn.total_changes == changes
        assert len(provider.calls) == call_count
    return statements


def _unmapped_details(caplog):
    return [
        dict(field.split("=", 1) for field in message[len(_UNMAPPED):].split())
        for record in caplog.records if (message := record.getMessage()).startswith(_UNMAPPED)
    ]


def test_d9_unmapped_metadata_never_logs_text(engine, provider, caplog):
    sentinel = "PRIVATE_PAYLOAD_SENTINEL"
    stored = [{"role": "user", "content": sentinel}]
    host = [
        {"role": "user", "content": sentinel + " é", "api_content": sentinel, "display_kind": "internal_notification"},
        {"role": "user", "content": [{"type": "text", "text": sentinel}], "display_kind": f"{sentinel} value"},
        {"role": sentinel, "content": {"value": sentinel}, "api_content": [sentinel], "message_uid": sentinel},
    ]
    _log_synthetic_refusal(engine, provider, stored, host, [None] * len(host), caplog)
    assert all(sentinel not in record.getMessage() for record in caplog.records)
    string, sequence, other = _unmapped_details(caplog)
    assert (string["has_api_content"], string["api_len"], string["display_kind"]) == (
        "1", str(len(sentinel)), "internal_notification",
    )
    assert (sequence["content_kind"], sequence["content_len"], sequence["display_kind"]) == ("list", "-1", "other")
    assert (other["role"], other["content_kind"], other["content_len"], other["has_uid"]) == ("na", "other", "-1", "1")
    assert (other["has_api_content"], other["api_len"]) == ("1", "-1")


def test_d10_unmapped_rows_are_capped_inside_the_attempted_prefix(engine, provider, caplog):
    stored = [{"role": "user", "content": "stored"}]
    host = [{"role": "user", "content": f"host {i}"} for i in range(12)]
    mapped = [None, 1, *([None] * 10)]
    statements = _log_synthetic_refusal(engine, provider, stored, host, mapped, caplog, k_high=11)
    assert not statements  # The only covered row is shown by the host.
    assert [row["prefix_index"] for row in _unmapped_details(caplog)] == ["0", *map(str, range(2, 9))]
    messages = [record.getMessage() for record in caplog.records]
    detail_index = next(i for i, message in enumerate(messages) if message.startswith(_DETAIL))
    omitted = f"{_OMITTED}site=match slice=1..1/1 omitted=2"
    assert [message for message in messages if message.startswith(_OMITTED)] == [omitted]
    assert messages[detail_index + 9] == omitted


def test_d11_hidden_matches_count_all_same_role_rows(engine, provider, caplog):
    stored = [{"role": "user", "content": text} for text in ("a", "ab", "abc", "abce")]
    stored.append({"role": "assistant", "content": "abc"})
    host = [{"role": "user", "content": "abc"}, {"role": "user", "content": "abcd"},
            {"role": "user", "content": "abce"}]
    statements = _log_synthetic_refusal(engine, provider, stored, host, [None, None, 4], caplog)
    assert len(statements) == 1
    assert statements[0].startswith("SELECT store_id, role, content FROM messages")
    assert "'[1, 2, 3, 5]'" in statements[0]
    equal, longer = _unmapped_details(caplog)
    assert (equal["hidden_prefix_n"], equal["hidden_prefix_id"], equal["hidden_equal_n"]) == ("2", "none", "1")
    assert (longer["hidden_prefix_n"], longer["hidden_prefix_id"], longer["hidden_equal_n"]) == ("3", "none", "0")


def test_d15_empty_stored_text_is_not_a_prefix(engine, provider, caplog):
    stored = [{"role": "user", "content": ""}, {"role": "user", "content": "ab"}]
    host = [{"role": "user", "content": "abc"}, {"role": "user", "content": ""}]
    _log_synthetic_refusal(engine, provider, stored, host, [None, None], caplog)
    longer, empty = _unmapped_details(caplog)
    assert (longer["hidden_prefix_n"], longer["hidden_prefix_id"], longer["hidden_equal_n"]) == ("1", "2", "0")
    assert (empty["hidden_prefix_n"], empty["hidden_prefix_id"], empty["hidden_equal_n"]) == ("0", "none", "1")


def test_d16_unknown_display_kind_is_never_printed(engine, provider, caplog):
    stored = [{"role": "user", "content": "stored"}]
    host = [{"role": "user", "content": "x", "display_kind": "private_message_text"},
            {"role": "user", "content": "y", "display_kind": "steer"}]
    _log_synthetic_refusal(engine, provider, stored, host, [None, None], caplog)
    unknown, known = _unmapped_details(caplog)
    assert (unknown["display_kind"], known["display_kind"]) == ("other", "steer")
    assert "private_message_text" not in caplog.text


@pytest.mark.parametrize("hidden_count", [64, 65])
def test_d12_hidden_read_bound(engine, provider, caplog, hidden_count):
    stored = [{"role": "user", "content": f"stored {i:02}"} for i in range(hidden_count)]
    host = [{"role": "user", "content": "stored 00 suffix"}, {"role": "user", "content": []}]
    statements = _log_synthetic_refusal(engine, provider, stored, host, [None, None], caplog)
    string, sequence = _unmapped_details(caplog)
    if hidden_count == 64:
        assert len(statements) == 1
        assert (string["hidden_prefix_n"], string["hidden_prefix_id"], string["hidden_equal_n"]) == ("1", "1", "0")
        assert (sequence["hidden_prefix_n"], sequence["hidden_equal_n"]) == ("0", "0")
    else:
        assert not statements
        for row in (string, sequence):
            assert (row["hidden_prefix_n"], row["hidden_prefix_id"], row["hidden_equal_n"]) == ("-1", "none", "-1")


def test_d13_unmapped_failure_leaves_pass_unchanged(engine, _isolated, provider, monkeypatch, caplog):
    def fail(*args):
        raise ValueError("must not be logged")

    monkeypatch.setattr(engine, "_log_prepared_leaf_unmapped_rows", fail)
    with caplog.at_level(logging.DEBUG, logger="hermes_lcm.compaction"):
        chain, leaves, result = _refused_pass(engine, _isolated, provider, monkeypatch)

    _assert_base_output(leaves, result)
    _detail(caplog, chain)
    messages = [record.getMessage() for record in caplog.records]
    assert [message for message in messages if message.startswith(_DEBUG)] == [_DEBUG + "ValueError"]
    assert not any(message.startswith((_UNMAPPED, _OMITTED)) for message in messages)
    assert "must not be logged" not in caplog.text


def test_d14_promoted_leaf_has_no_unmapped_diagnostics(engine, _isolated, caplog):
    view = _crossing_view(engine)
    _prepared(engine, _isolated, view)
    with caplog.at_level(logging.INFO, logger="hermes_lcm.compaction"):
        engine.compress(view, current_tokens=tokens.count_messages_tokens(view))

    assert _isolated.counters["promoted"] >= 1
    assert not any(record.getMessage().startswith((_UNMAPPED, _OMITTED)) for record in caplog.records)


def test_d17_input_refusal_logs_unmapped_rows_in_prefix_order(engine, provider, caplog):
    sentinel = "PRIVATE_PAYLOAD_SENTINEL"
    hidden = f"{sentinel} hidden"
    shown = {"role": "assistant", "content": f"{sentinel} shown"}
    stored = [{"role": "user", "content": hidden}, shown]
    longer, unrelated = f"{hidden} é", f"unrelated {sentinel}"
    host = [
        {"role": "user", "content": longer, "message_uid": "synthetic-uid",
         "api_content": sentinel, "display_kind": "steer"},
        shown,
        {"role": "user", "content": unrelated},
    ]

    # Exercise the input logger directly. The natural match already checks that
    # the prepared leaf accounts for every host row it would remove.
    _log_synthetic_refusal(engine, provider, stored, host, [None, 2, None], caplog, site="input")

    # The background embedding pass can log between these lines (#3455).
    messages = [message for message in (record.getMessage() for record in caplog.records)
                if not message.startswith("LCM incremental embedding pass")]
    detail, = [message for message in messages if message.startswith(_DETAIL)]
    assert detail.startswith(f"{_DETAIL}site=input slice=1..2/2 ")
    assert " unmapped_in_prefix=2 " in detail
    expected = [
        f"{_UNMAPPED}site=input slice=1..2/2 prefix_index=0 role=user content_kind=str "
        f"content_len={len(longer)} has_uid=1 has_api_content=1 api_len={len(sentinel)} display_kind=steer "
        "hidden_prefix_n=1 hidden_prefix_id=1 hidden_equal_n=0",
        f"{_UNMAPPED}site=input slice=1..2/2 prefix_index=2 role=user content_kind=str "
        f"content_len={len(unrelated)} has_uid=0 has_api_content=0 api_len=-1 display_kind=none "
        "hidden_prefix_n=0 hidden_prefix_id=none hidden_equal_n=0",
    ]
    start = messages.index(detail) + 1
    assert messages[start:start + len(expected)] == expected
    assert [message for message in messages if message.startswith((_UNMAPPED, _OMITTED))] == expected
    assert all(sentinel not in message for message in messages)
