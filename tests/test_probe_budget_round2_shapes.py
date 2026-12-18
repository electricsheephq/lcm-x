"""Pin T1-726 prepared-leaf shapes with synthetic stores and a stub provider."""

import logging

import pytest

from hermes_lcm import host_uid_emit, leaf_prep, tokens
from hermes_lcm.compaction import CompactionMixin, _CompressionState, _LeafState
from hermes_lcm.identity_anchor import _composite_relation
from tests.test_787_slice1_background_leaf_prep import (
    SUMMARY,
    _engine,
    _isolated,
    _turn_end,
    _view,
    provider,
)
from tests.test_host_uid_shadow import _state_db
from tests.test_prepared_refusal_detail import _DETAIL

__all__ = ["_isolated", "provider"]

_REJECTION = "LCM prepared leaf promotion rejected: "
_CALL_ID = "round2-call"


@pytest.fixture
def engine(tmp_path, monkeypatch, provider, request):
    monkeypatch.setenv("LCM_IDENTITY_ANCHOR", "1")
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "on")
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", True)
    _state_db(tmp_path, [("S", None, None)])
    instance = _engine(
        tmp_path, dynamic_leaf_chunk_enabled=False, embeddings_enabled=False,
        fresh_tail_count=getattr(request, "param", 2),
    )
    try:
        yield instance
    finally:
        instance.shutdown()


def _row(tag, role, repeat=0, **extra):
    return {
        "message_uid": f"round2-{tag}", "role": role,
        "content": tag + (" word" * repeat), **extra,
    }


def _caller(tag, repeat, *call_ids):
    return _row(tag, "assistant", repeat, tool_calls=[{
        "id": call_id, "type": "function",
        "function": {"name": "read", "arguments": "{}"},
    } for call_id in call_ids or (_CALL_ID,)])


def _result(tag, repeat=0, *, call_id=_CALL_ID):
    return _row(tag, "tool", repeat, tool_call_id=call_id)


def _assert_budget(engine, stored_slice, probe_rows):
    budget = engine._config.leaf_chunk_tokens
    assert engine._working_leaf_chunk_tokens(tokens.count_messages_tokens(probe_rows)) == budget
    assert 0 < tokens.count_messages_tokens(stored_slice) < budget
    assert 0 < tokens.count_messages_tokens(probe_rows) < budget


def _prepare_slice(engine, rows, following):
    # The next stored row crosses the preparer's budget. The slice fits.
    assert tokens.count_messages_tokens([*rows, following[0]]) > engine._config.leaf_chunk_tokens
    history = [*rows, *following, *_view(10)[1:]]
    _turn_end(engine, history, tokens_now=engine.threshold_tokens + 1)
    mapped = engine._get_store_id_map_for_messages(history)
    chain = leaf_prep.ready_chain(engine._store.db_path, "conv", 0)
    leaf = chain[0]
    assert leaf.covered_store_ids == tuple(mapped[id(row)] for row in rows) == tuple(range(1, len(rows) + 1))
    assert leaf_prep.host_unit_boundary(rows[-1], following[0])
    return history, leaf


def _observe(engine, prep, monkeypatch, caplog, history, leaf, probe_rows, *, tail_row=None):
    published = []
    publish = engine._publish_leaf_node
    prepare_input = engine._prepare_leaf_input
    match = engine._match_prepared_leaf
    conn = engine._store.connection
    assert leaf.coverage_digest == leaf_prep.committed_coverage_digest(conn, leaf.covered_store_ids)

    def observe_publication(node, **kwargs):
        result = publish(node, **kwargs)
        if kwargs["before_publication"] is not None:
            published.append(tuple(node.source_ids))
        return result

    def prepared_only(state, candidate, *args):
        # A fallback leaf cannot be counted as a prepared promotion.
        if candidate.prepared is None:
            return "break", None
        return prepare_input(state, candidate, *args)

    def observe_match(candidate, working, *args, **kwargs):
        if not matched_views:
            # Verify foreground ingest and tail selection kept the intended shape.
            assert working[1:1 + len(history)] == history
            assert candidate[:len(probe_rows)] == probe_rows
            if tail_row is not None:
                start = kwargs["fresh_tail_start"]
                assert tail_row not in candidate and tail_row in working[start:]
        matched_views.append(working)
        return match(candidate, working, *args, **kwargs)

    matched_views = []
    monkeypatch.setattr(engine, "_publish_leaf_node", observe_publication)
    monkeypatch.setattr(engine, "_prepare_leaf_input", prepared_only)
    monkeypatch.setattr(engine, "_match_prepared_leaf", observe_match)
    anchor = _view(0)[0]
    with caplog.at_level(logging.INFO):
        engine.compress([anchor, *history], current_tokens=engine.threshold_tokens + 1)

    assert matched_views, caplog.text
    if prep.counters["promoted"]:
        assert published and published[0] == leaf.covered_store_ids
        assert any(
            tuple(node.source_ids) == leaf.covered_store_ids
            for node in engine._dag.get_session_nodes("S", limit=100_000)
        )
        print(f"promoted sources={published[0]}")
        return "promoted", {}

    assert not published and not engine._dag.get_session_nodes("S", limit=100_000)
    rejection, = [
        record.getMessage()[len(_REJECTION):] for record in caplog.records
        if record.getMessage().startswith(_REJECTION)
    ]
    detail, = [
        record.getMessage()[len(_DETAIL):] for record in caplog.records
        if record.getMessage().startswith(_DETAIL)
    ]
    print(f"refused {rejection} {detail}")
    return "refused", dict(field.split("=", 1) for field in f"{rejection} {detail}".split())


def _pin(observed, expected, **fields):
    outcome, detail = observed
    assert outcome == expected
    assert {field: detail.get(field) for field in fields} == fields


@pytest.mark.parametrize("control", [False, True], ids=["hidden-caller", "visible-control"])
def test_s1_hidden_caller_reused_id(engine, _isolated, monkeypatch, caplog, control):
    pair = [_caller("caller-a", 120), _result("result-a", 130)]
    later = [_caller("caller-b", 1800), _result("result-b")]
    history, leaf = _prepare_slice(engine, pair, later)
    host = history if control else history[1:]
    probe_rows = pair if control else pair[1:]
    _assert_budget(engine, pair, probe_rows)
    observed = _observe(engine, _isolated, monkeypatch, caplog, host, leaf, probe_rows)
    assert observed[0] == "promoted"


@pytest.mark.parametrize("control", [False, True], ids=["reuse", "control"])
@pytest.mark.parametrize(
    ("kind", "engine"), [("later-caller", 2), ("bare-tool", 2), ("fresh-tail", 3)],
    ids=["later-caller", "bare-tool", "fresh-tail"], indirect=["engine"],
)
def test_s2_tool_row_after_probed_chunk(engine, _isolated, monkeypatch, caplog, kind, control):
    pair = [_caller("caller-a", 120), _result("result-a", 130)]
    next_user = _row("next-turn", "user")
    if kind == "later-caller":
        later = [_caller("caller-b", 1800), _result("result-b")]
        history, leaf = _prepare_slice(engine, pair, [*later, next_user])
        host = pair + history[4:] if control else history
        tail_row = None
    else:
        # The intervening assistant fixes the cut before the bare repeat.
        # It also lets the fresh tail start before the repeat without moving
        # the caller and its real result into that tail.
        separator = _row("assistant-after-pair", "assistant", 1800)
        repeat = {**pair[1], "message_uid": "round2-duplicate-result"}
        history, leaf = _prepare_slice(engine, pair, [separator, repeat, next_user])
        if kind == "fresh-tail":
            host = [*pair, separator, next_user, history[5]] if control else history[:5]
            tail_row = None if control else repeat
        else:
            host = [*pair, separator, *history[4:]] if control else history
            tail_row = None
    _assert_budget(engine, pair, pair)
    observed = _observe(
        engine, _isolated, monkeypatch, caplog, host, leaf, pair, tail_row=tail_row,
    )
    assert observed[0] == "promoted"


@pytest.mark.parametrize("control", [False, True], ids=["repeat-inside", "control"])
def test_n1_repeat_before_later_caller(engine, _isolated, monkeypatch, caplog, control):
    rows = [_caller("caller-a", 120), _result("result-a", 130)]
    if not control:
        rows.append({**rows[-1], "message_uid": "round2-repeat-inside"})
    later = [_caller("caller-b", 1800), _result("result-b")]
    history, leaf = _prepare_slice(engine, rows, later)
    _assert_budget(engine, rows, rows)
    observed = _observe(engine, _isolated, monkeypatch, caplog, history, leaf, rows)
    assert observed[0] == "promoted"


@pytest.mark.parametrize("control", [False, True], ids=["repeat-after-cut", "control"])
@pytest.mark.parametrize("hidden", [0, 1], ids=["n2-hidden-caller", "n3-hidden-result"])
def test_n2_n3_hidden_half_with_repeat(engine, _isolated, monkeypatch, caplog, hidden, control):
    rows = [_caller("caller-a", 120), _result("result-a", 130)]
    repeat = {**rows[-1], "message_uid": "round2-repeat-after-hidden-pair"}
    separator = _row("assistant-after-slice", "assistant", 1800)
    if hidden == 1:
        # A visible row after the hidden result gives the foreground walk a bound
        # inside the slice. The preparer cuts at the following stored user row.
        rows.append(_row("assistant-in-slice", "assistant"))
        boundary = _row("stored-boundary", "user", 1800)
        history, leaf = _prepare_slice(engine, rows, [boundary, separator, repeat])
        retained = history[len(rows) + 1:]
    else:
        later = [_caller("caller-b", 120), _result("result-b")]
        history, leaf = _prepare_slice(engine, rows, [separator, repeat, *later])
        retained = history[len(rows):]
    probe_rows = rows[:hidden] + rows[hidden + 1:]
    host = [*probe_rows, *(retained[:1] + retained[2:] if control else retained)]
    _assert_budget(engine, rows, probe_rows)
    observed = _observe(engine, _isolated, monkeypatch, caplog, host, leaf, probe_rows)
    assert observed[0] == "promoted"


def _observe_open_call(engine, prep, monkeypatch, caplog, kind, *, control):
    if kind == "n4-two-calls":
        rows = [_caller("caller-a", 120, _CALL_ID, "second-call"), _result("result-a", 130)]
        retained = _result("result-b", call_id="second-call")
    else:
        rows = [_caller("caller-a", 120), _result("result-a", 130), _caller("caller-b", 120)]
        retained = _result("result-b")
    # A user boundary lets the preparer cut after N5's second caller.
    # The foreground view hides that stored row and exposes the retained result.
    boundary = _row("stored-boundary", "user", 1800)
    separator = _row("assistant-after-slice", "assistant")
    history, leaf = _prepare_slice(engine, rows, [boundary, separator, retained])
    host = [*rows, separator] if control else [*rows, separator, retained]
    host.extend(history[len(rows) + 3:])
    _assert_budget(engine, rows, rows)
    return _observe(engine, prep, monkeypatch, caplog, host, leaf, rows)


@pytest.mark.parametrize("kind", ["n4-two-calls", "n5-reopened-call"])
def test_open_call_with_no_retained_result_control(engine, _isolated, monkeypatch, caplog, kind):
    observed = _observe_open_call(engine, _isolated, monkeypatch, caplog, kind, control=True)
    assert observed[0] == "promoted"


@pytest.mark.parametrize("kind", ["n4-two-calls", "n5-reopened-call"])
def test_open_call_with_retained_result_fix_only(engine, _isolated, monkeypatch, caplog, kind):
    observed = _observe_open_call(engine, _isolated, monkeypatch, caplog, kind, control=False)
    _pin(observed, "refused", reason="host_unit_split", site="match",
         tried=f"{2 if kind == 'n4-two-calls' else 3}:none:removed_tool_group")


@pytest.mark.parametrize("boundary", [None, "user", "end"],
                         ids=["same-span", "next-user", "end-of-list"])
def test_retained_caller_after_removed_orphan_fix_only(boundary):
    answer = _result("answer")
    later_caller = _caller("later-caller", 0)
    later_answer = _result("later-answer")
    retained = {
        None: [later_caller, later_answer],
        "user": [later_caller, _row("next-turn", "user"), later_answer],
        "end": [later_caller],
    }[boundary]
    assert CompactionMixin._prepared_host_group_intact([answer], [answer, *retained]) is (boundary is None)


def test_retained_result_after_removed_caller_fix_only():
    caller = _caller("caller", 0)
    assert not CompactionMixin._prepared_host_group_intact([caller], [caller, _result("answer")])


def test_repeat_cannot_answer_a_superseded_retained_call_fix_only():
    orphan = _result("orphan")
    answer = _result("answer-b")
    repeat = {**answer, "message_uid": "round2-repeat-answer-b"}
    working = [orphan, _caller("caller-a", 0), _caller("caller-b", 0), answer, repeat]
    assert not CompactionMixin._prepared_host_group_intact([orphan], working)


def test_answered_retained_call_consumes_orphan_once_fix_only():
    orphan = _result("orphan")
    working = [orphan, _caller("caller-a", 0), _result("answer-a"), _caller("caller-b", 0)]
    assert CompactionMixin._prepared_host_group_intact([orphan], working)


def test_answer_on_other_id_cannot_clear_pending_orphan_fix_only():
    orphan = _result("orphan", call_id="x")
    working = [orphan, _caller("caller-xy", 0, "x", "y"), _result("answer-y", call_id="y")]
    assert not CompactionMixin._prepared_host_group_intact([orphan], working)


def test_unread_dependent_is_merged_before_next_host_boundary_fix_only(engine, _isolated, monkeypatch):
    first = _row("first", "assistant")
    hidden = _result("hidden-result")
    boundary = _row("next-turn", "user")
    _, prepared = _prepare_slice(engine, [first, hidden, boundary], [_row("stored-tail", "user", 1800)])
    ignored = _row("ignored-host-row", "user")
    unread = _caller("unread-dependent", 0)
    retained = _result("retained-result")
    host = [first, ignored, unread, boundary, retained]
    state = _CompressionState(working_messages=host, pressure_messages=host)
    leaf = _LeafState(fresh_tail_start=4)
    dependents = set()
    monkeypatch.setattr(engine, "_matches_ignore_message_patterns", lambda row, **kwargs: row is ignored)
    assert engine._filter_leaf_backlog(state, leaf, dependents, lambda *_: 0) == ("next", None)
    assert dependents == {id(unread)}
    assert id(unread) not in engine._compress_run.store_ids_by_message_id

    chunk = [first, unread, boundary]
    guard = engine._prepared_host_group_intact
    observed = []

    def observe_guard(removed, working, anchored):
        assert [id(row) for row in removed] == [id(row) for row in chunk]
        assert [row["content"] for row, _ in anchored] == [row["content"] for row in (first, hidden, boundary)]
        observed.append(guard(removed, working, anchored))
        return observed[-1]

    monkeypatch.setattr(engine, "_prepared_host_group_intact", observe_guard)
    match = engine._match_prepared_leaf(
        chunk, state.working_messages, leaf.publication_excluded_store_ids, dependents,
        engine.threshold_tokens + 1, tokens.count_messages_tokens(chunk),
    )
    # The unread caller belongs before the host user boundary. A result after
    # that boundary cannot be its answer, even though the call ID is the same.
    assert observed == [True]
    assert match is not None and match[0] == prepared and match[1] == chunk


@pytest.mark.parametrize("control", [False, True], ids=["reused-id", "different-id-control"])
def test_n6_removed_orphan_before_retained_pair(engine, _isolated, monkeypatch, caplog, control):
    rows = [_result("orphan", 130)]
    call_id = "different-call" if control else _CALL_ID
    later = [_caller("later-caller", 1800, call_id), _result("later-answer", call_id=call_id)]
    history, leaf = _prepare_slice(engine, rows, later)
    _assert_budget(engine, rows, rows)
    observed = _observe(engine, _isolated, monkeypatch, caplog, history, leaf, rows)
    assert observed[0] == "promoted"


def test_precise_hidden_user_preserves_open_call_fix_only(engine, _isolated, monkeypatch, caplog):
    caller = _caller("caller", 120, "x", "y")
    hidden_user = _row("hidden-user", "user")
    result_y = _result("result-y", 130, call_id="y")
    rows = [caller, hidden_user, result_y]
    separator = _row("separator", "assistant", 1800)
    result_x = _result("result-x", call_id="x")
    history, leaf = _prepare_slice(engine, rows, [separator, result_x])
    probe_rows = [caller, result_y]
    host = [*probe_rows, *history[len(rows):]]
    _assert_budget(engine, rows, probe_rows)
    observed = _observe(engine, _isolated, monkeypatch, caplog, host, leaf, probe_rows)
    _pin(observed, "refused", reason="host_unit_split", site="match", tried="2:none:removed_tool_group")


def test_precise_each_retained_caller_needs_an_answer_fix_only(engine, _isolated, monkeypatch, caplog):
    rows = [_result("result-a", 130)]
    caller_a = _caller("caller-a", 1800)
    caller_b = _caller("caller-b", 120)
    result_b = _result("result-b")
    history, leaf = _prepare_slice(engine, rows, [caller_a, caller_b, result_b])
    _assert_budget(engine, rows, rows)
    observed = _observe(engine, _isolated, monkeypatch, caplog, history, leaf, rows)
    _pin(observed, "refused", reason="host_unit_split", site="match", tried="1:none:removed_tool_group")


def test_precise_hidden_user_preserves_complete_pair_fix_only(engine, _isolated, monkeypatch, caplog):
    caller_a = _caller("caller-a", 120)
    hidden_user = _row("hidden-user", "user")
    result_a = _result("result-a", 130)
    rows = [caller_a, hidden_user, result_a]
    caller_b = _caller("caller-b", 1800)
    next_user = _row("next-turn", "user")
    history, leaf = _prepare_slice(engine, rows, [caller_b, next_user])
    probe_rows = [caller_a, result_a]
    host = [*probe_rows, *history[len(rows):]]
    _assert_budget(engine, rows, probe_rows)
    observed = _observe(engine, _isolated, monkeypatch, caplog, host, leaf, probe_rows)
    assert observed[0] == "promoted"


def test_precise_reopened_orphan_is_cleared_fix_only(engine, _isolated, monkeypatch, caplog):
    rows = [_result("orphan", 130), _caller("caller-a", 120), _result("result-a", 130)]
    caller_b = _caller("caller-b", 1800)
    next_user = _row("next-turn", "user")
    history, leaf = _prepare_slice(engine, rows, [caller_b, next_user])
    _assert_budget(engine, rows, rows)
    observed = _observe(engine, _isolated, monkeypatch, caplog, history, leaf, rows)
    assert observed[0] == "promoted"


@pytest.mark.parametrize("control", [False, True], ids=["two-composites", "one-composite-control"])
def test_s3_two_unmapped_composites(engine, _isolated, monkeypatch, caplog, control):
    rows = [
        _row(f"part-{i}", "assistant" if i == 1 else "user", 90, timestamp=float(i))
        for i in range(1, 7)
    ]
    tail = _view(2)[1:]
    _turn_end(engine, [*rows, *tail], tokens_now=engine.threshold_tokens + 1)
    mapped = engine._get_store_id_map_for_messages(rows)
    assert [mapped[id(row)] for row in rows] == list(range(1, 7))
    connection = engine._store.connection
    assert leaf_prep.host_unit_boundary(rows[2], rows[3])

    composites = []
    for pair in (rows[1:3], rows[3:5]):
        stored = [engine._store.get(mapped[id(row)]) for row in pair]
        stamp = stored[0]["observed_at"]
        engine._store.add_message_relations([_composite_relation(stored, stamp)])
        composites.append({
            "role": "user", "timestamp": pair[0]["timestamp"],
            "content": "\n\n".join(row["content"] for row in pair),
        })

    # An under-budget three-row slice with an under-budget following composite
    # will not be cut here by the worker's token selection. Seed just this leaf.
    covered = (1, 2, 3)
    chain = leaf_prep.ready_chain(engine._store.db_path, "conv", 0)
    assert not chain or chain[0].covered_store_ids != covered
    digest = leaf_prep.committed_coverage_digest(connection, covered)
    assert digest
    leaf = leaf_prep.PreparedLeaf(
        "S", "conv", 0, covered, digest, leaf_prep.route_fingerprint(engine._config),
        SUMMARY, 1, "stub", tokens.count_messages_tokens(rows[:3]), tokens.count_tokens(SUMMARY),
    )
    _isolated._cache[str(engine._store.db_path), "conv"] = [leaf]

    probe_rows = composites[:1] if control else composites
    host = [*probe_rows, rows[5], *tail]
    host_map = engine._get_store_id_map_for_messages(host)
    assert all(id(row) not in host_map for row in probe_rows)
    assert host_map[id(rows[5])] == 6
    _assert_budget(engine, rows[:3], [rows[0], *probe_rows])
    observed = _observe(engine, _isolated, monkeypatch, caplog, host, leaf, probe_rows)
    if control:
        assert observed[0] == "promoted"
    else:
        _pin(  # observed, T1-726
            observed, "refused", reason="host_unit_split", site="match",
            tried="2:unequal,0:k<=0", first_diff="4", diff_side="consumed_only",
        )
