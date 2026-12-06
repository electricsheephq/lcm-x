"""Prepared-leaf promotion across hidden and reordered stored rows."""

import logging

import pytest

from hermes_lcm import compaction, host_uid_emit, leaf_prep, tokens
from hermes_lcm.reconcile import _HERMES_PRUNED_TOOL_PLACEHOLDER
from tests.test_787_slice1_background_leaf_prep import _engine, _isolated, _turn_end, _view, provider
from tests.test_host_uid_shadow import _state_db
from tests.test_prepared_refusal_detail import _DETAIL, _detail, _match

__all__ = ["_isolated", "provider"]

_WALK = "LCM store-complete leaf: "
_OPEN = "LCM store-complete leaf: first tool group remains open "


@pytest.fixture
def engine(tmp_path, monkeypatch, provider, request):
    monkeypatch.setenv("LCM_IDENTITY_ANCHOR", "1")
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "on")
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", True)
    _state_db(tmp_path, [("S", None, None)])
    tool_payloads = getattr(request, "param", False)
    instance = _engine(
        tmp_path, dynamic_leaf_chunk_enabled=False, embeddings_enabled=False,
        large_output_externalization_enabled=tool_payloads,
        large_output_externalization_path=str(tmp_path / "payloads"),
        large_output_active_replay_stubbing_enabled=tool_payloads,
        large_output_active_replay_stub_threshold_tokens=6000,
    )
    try:
        yield instance
    finally:
        instance.shutdown()


def _row(tag, role, repeat=0, **extra):
    return {
        "message_uid": f"synthetic-{tag}",
        "role": role,
        "content": tag + (" word" * repeat),
        **extra,
    }


def _prepare(engine, rows, *, prior=()):
    rest = _view(10)[1:]
    view = [_view(0)[0], *rows, *rest]
    history = [*prior, *view[1:]]
    frontier = 0
    if prior:
        # Stage a prior compaction boundary before the worker reads the slice.
        engine.ingest(history)
        initial_map = engine._get_store_id_map_for_messages(history)
        prior_ids = [initial_map[id(row)] for row in prior]
        frontier = prior_ids[-1]
        assert prior_ids == list(range(frontier - len(prior) + 1, frontier + 1))
        engine._lifecycle.advance_frontier("conv", "S", frontier)
        engine._last_compacted_store_id = frontier
    # _match skips the host's system anchor; it need not occupy a durable row.
    _turn_end(engine, history, tokens_now=engine.threshold_tokens + 1)
    mapped = engine._get_store_id_map_for_messages(view)
    ids = tuple(mapped[id(row)] for row in rows)
    assert ids == tuple(range(ids[0], ids[0] + len(ids)))
    if prior:
        assert ids[0] == frontier + 1
    chain = leaf_prep.ready_chain(engine._store.db_path, "conv", frontier)
    assert len(chain) > 1
    return view, mapped, chain


def _walks(caplog):
    return [
        dict(field.split("=", 1) for field in record.getMessage()[len(_WALK):].split())
        for record in caplog.records
        if record.getMessage().startswith(_WALK + "frontier=")
    ]


def _assert_promoted(engine, prep, caplog, view, leaf):
    engine.compress(view, current_tokens=engine.threshold_tokens + 1)
    assert prep.counters["promoted"] > 0
    assert not prep.counters["rejected_host_unit_split"]
    assert any(node.source_ids == list(leaf.covered_store_ids)
               for node in engine._dag.get_session_nodes("S", limit=100_000))
    assert not any(record.getMessage().startswith(_DETAIL) for record in caplog.records)


def _assert_slice_published(engine, prep, caplog, monkeypatch, view, leaf):
    published = []
    publish = engine._publish_leaf_node

    def observe(node, **kwargs):
        result = publish(node, **kwargs)
        if kwargs["before_publication"] is not None:
            frontier = engine._lifecycle.get_by_conversation("conv").current_frontier_store_id
            published.append((tuple(node.source_ids), frontier))
        return result

    monkeypatch.setattr(engine, "_publish_leaf_node", observe)
    output = engine.compress(view, current_tokens=engine.threshold_tokens + 1)
    assert published and published[0] == (leaf.covered_store_ids, leaf.covered_store_ids[-1])
    assert prep.counters["promoted"] > 0
    assert not prep.counters["rejected_host_unit_split"]
    assert not any(record.getMessage().startswith((_DETAIL, "LCM prepared leaf promotion rejected:"))
                   for record in caplog.records)
    return output


def _call(tag, repeat=0):
    return _row(tag, "assistant", repeat, tool_calls=[
        {"id": "test-call", "type": "function", "function": {"name": "read", "arguments": "{}"}},
    ])


@pytest.mark.parametrize(
    ("sizes", "position", "refused"),
    [
        ((), "middle", False),
        ((40,), "middle", False),
        ((315,), "middle", False),
        ((316,), "middle", True),
        ((420,), "middle", True),
        ((210, 210), "middle", True),
        ((420,), "head", True),
        ((420,), "visible", False),
    ],
    ids=["no-hidden", "small-hidden", "within-budget", "one-token-over", "one-hidden",
         "two-hidden", "hidden-head", "same-store-all-visible"],
)
def test_r1_hidden_rows_change_match_budget(engine, _isolated, caplog, monkeypatch, sizes, position, refused):
    first = _row("first", "user", 650)
    last = _row("last", "assistant", 620)
    hidden = [_row(f"hidden-{i}", "assistant", size) for i, size in enumerate(sizes)]
    if position == "head":
        hidden[0]["role"] = "user"
        first["role"] = "assistant"
    stored = [*hidden, first, last] if position == "head" else [first, *hidden, last]
    view, mapped, chain = _prepare(engine, stored)
    ids = tuple(mapped[id(row)] for row in stored)
    assert chain[0].covered_store_ids == ids

    hidden_objects = {id(row) for row in hidden} if position != "visible" else set()
    host = [row for row in view if id(row) not in hidden_objects]
    host_map = engine._get_store_id_map_for_messages(host)
    assert [host_map[id(row)] for row in (first, last)] == [mapped[id(first)], mapped[id(last)]]
    budget = max(engine._config.leaf_chunk_tokens, tokens.count_messages_tokens(
        [row for row in stored if id(row) not in hidden_objects]
    ))
    assert (tokens.count_messages_tokens(stored) > budget) == refused

    with caplog.at_level(logging.INFO):
        if not refused:
            _assert_promoted(engine, _isolated, caplog, host, chain[0])
            return
        _assert_slice_published(engine, _isolated, caplog, monkeypatch, host, chain[0])


@pytest.mark.parametrize("form", ["full", "pruned", "externalized"])
@pytest.mark.parametrize("engine", [True], indirect=True, ids=["payloads"])
def test_r1_tool_result_representation_changes_budget(engine, _isolated, caplog, monkeypatch, form):
    first = _row("first", "user", 500)
    hidden = _row("hidden", "assistant", 75)
    caller = _call("caller", 20)
    answer = _row("answer", "tool", 1200, tool_call_id="test-call")
    stored = [first, hidden, caller, answer]
    view, mapped, chain = _prepare(engine, stored)
    assert chain[0].covered_store_ids == tuple(mapped[id(row)] for row in stored)
    assert engine._store.get(mapped[id(answer)])["content"] == answer["content"]

    live = answer
    if form == "pruned":
        live = dict(answer, content=_HERMES_PRUNED_TOOL_PLACEHOLDER)
    elif form == "externalized":
        live = engine._maybe_stub_active_tool_result(
            answer, is_recovery_tool_result=False, threshold_tokens=1,
        )
        assert live is not None
    host = [view[0], first, caller, live, *view[len(stored) + 1:]]
    host_map = engine._get_store_id_map_for_messages(host)
    assert host_map[id(live)] == mapped[id(answer)]
    budget = engine._config.leaf_chunk_tokens
    assert (tokens.count_messages_tokens([first, caller, live]) > budget) == (form == "full")
    assert tokens.count_messages_tokens(stored) > budget
    with caplog.at_level(logging.INFO):
        if form != "externalized":
            # Exercise promotion without the earlier stub-only exit.
            monkeypatch.setattr(engine._config, "stub_first_exit_target_ratio", 0.00001)
            _assert_slice_published(engine, _isolated, caplog, monkeypatch, host, chain[0])
            return
        matched = _match(engine, host, len(host) - 2, host_map)

    walk, = _walks(caplog)
    assert (walk["excluded"], walk["copies"]) == ("0", "0")
    assert matched is not None
    assert matched[0] == chain[0]
    assert not _isolated.counters["rejected_host_unit_split"]
    assert not any(record.getMessage().startswith(_DETAIL) for record in caplog.records)
    assert (walk["host_rows"], walk["cut"]) == ("3/3", "False")


@pytest.mark.parametrize("layout", ["noncontiguous", "noncontiguous-reordered", "contiguous"])
def test_r2_match_walk_can_cut_before_delayed_result(engine, _isolated, caplog, monkeypatch, layout):
    seed = _row("seed", "user", 20)
    first = _row("first", "assistant", 240)
    prior = _row("prior", "assistant", 280)
    caller = _call("caller", 80)
    gap = _row("gap", "assistant", 240)
    big = _row("large-gap", "assistant", 1500)
    answer = _row("answer", "tool", 20, tool_call_id="test-call")
    contiguous = layout == "contiguous"
    stored = [seed, first, prior, gap, big, caller, answer] if contiguous else [
        seed, first, prior, caller, gap, big, answer,
    ]
    view, mapped, chain = _prepare(engine, stored)
    ids = tuple(mapped[id(row)] for row in stored)
    assert chain[0].covered_store_ids == ids
    assert leaf_prep.host_unit_boundary(engine._store.get(ids[-1]), engine._store.get(ids[-1] + 1))
    if contiguous:
        with caplog.at_level(logging.INFO):
            _assert_promoted(engine, _isolated, caplog, view, chain[0])
        assert not any(record.getMessage().startswith(_OPEN) for record in caplog.records)
        return

    # Keep one lower source before the caller. In the reordered view, dropping the
    # pending caller and its suffix now leaves a hole inside a nonempty prefix.
    prefix = [seed, prior, gap, first, answer] if layout.endswith("reordered") else [
        seed, first, prior, gap, answer,
    ]
    host = [view[0], *prefix, *view[len(stored) + 1:]]
    host_map = engine._get_store_id_map_for_messages(host)
    assert [host_map[id(row)] for row in prefix] == [mapped[id(row)] for row in prefix]
    budget = engine._config.leaf_chunk_tokens
    assert tokens.count_messages_tokens(prefix) <= budget
    assert tokens.count_messages_tokens(stored[:5]) <= budget < tokens.count_messages_tokens(stored[:6])
    with caplog.at_level(logging.INFO):
        _assert_slice_published(engine, _isolated, caplog, monkeypatch, host, chain[0])


def test_r2_result_after_slice_is_outside_match_walk(engine, caplog):
    first = _row("first", "user", 650)
    caller = _call("caller", 650)
    intervening = _row("intervening", "user", 800)
    answer = _row("answer", "tool", 20, tool_call_id="test-call")
    view, mapped, chain = _prepare(engine, [first, caller, intervening, answer])
    assert chain[0].covered_store_ids == (mapped[id(first)], mapped[id(caller)])
    assert leaf_prep.host_unit_boundary(caller, intervening)
    with caplog.at_level(logging.INFO):
        matched = _match(engine, view, len(view) - 2, mapped)

    assert matched is not None
    assert matched[0] == chain[0]
    assert matched[1] == [first, caller]
    assert not any(record.getMessage().startswith((_OPEN, _DETAIL)) for record in caplog.records)


@pytest.mark.parametrize("barrier", ["contiguity-hole", "fresh-tail", "unrepresented-row"])
def test_oversized_prepared_slice_still_refuses_unsafe_prefix(engine, _isolated, caplog, barrier):
    first = _row("first", "user", 650)
    middle = _row("middle", "assistant", 420)
    last = _row("last", "assistant", 620)
    stored = [first, middle, last]
    view, mapped, chain = _prepare(engine, stored)
    assert chain[0].covered_store_ids == tuple(mapped[id(row)] for row in stored)
    assert tokens.count_messages_tokens(stored) > engine._config.leaf_chunk_tokens
    anchor, _, _, _, next_row, *rest = view
    if barrier == "contiguity-hole":
        # A visible stored occurrence outside the probed prefix cannot fill its hole.
        host = [anchor, first, last, next_row, middle, *rest]
        tail_start = len(host) - 2
    elif barrier == "fresh-tail":
        host = [anchor, first, last, next_row, *rest]
        tail_start = host.index(last)
    else:
        # The store IDs would agree, but this host row has no source in the slice.
        host = [anchor, first, _row("unrepresented", "assistant"), last, next_row, *rest]
        tail_start = len(host) - 2

    with caplog.at_level(logging.INFO):
        assert _match(engine, host, tail_start, mapped) is None

    assert _isolated.counters["rejected_host_unit_split"] == len(chain)
    assert _isolated.counters["promoted"] == 0
    detail, = [record.getMessage() for record in caplog.records if record.getMessage().startswith(_DETAIL)]
    if barrier == "unrepresented-row":
        assert ":row_unrepresented" in detail
    else:
        # observed, for the owner: the fresh-tail prefix cannot reach the preceding hidden row either.
        assert f"first_diff={mapped[id(middle)]} diff_side=slice_only" in detail
        if barrier == "fresh-tail":
            assert f"fresh_tail_start={tail_start}" in detail


def test_prepared_slice_refuses_result_beyond_its_end(engine, _isolated, caplog):
    first = _row("first", "user", 650)
    caller = _call("caller", 650)
    intervening = _row("intervening", "user", 800)
    answer = _row("answer", "tool", 20, tool_call_id="test-call")
    view, mapped, chain = _prepare(engine, [first, caller, intervening, answer])
    assert chain[0].covered_store_ids == (mapped[id(first)], mapped[id(caller)])
    anchor, _, _, _, _, *rest = view
    # The host now presents the result immediately after its caller.
    host = [anchor, first, caller, answer, intervening, *rest]

    with caplog.at_level(logging.INFO):
        assert _match(engine, host, len(host) - 2, mapped) is None

    assert _isolated.counters["rejected_host_unit_split"] == len(chain)
    detail, = [record.getMessage() for record in caplog.records if record.getMessage().startswith(_DETAIL)]
    assert "tried=2:tool_group" in detail


@pytest.mark.parametrize("short_walk_site", [None, "match", "input"], ids=["natural", "short-match", "short-input"])
def test_prepared_slice_refuses_claimed_result_beyond_its_end(engine, _isolated, caplog, monkeypatch, short_walk_site):
    caller = _call("caller", 1200)
    intervening = _row("intervening", "user", 480)
    answer = _row("answer", "tool", 800, timestamp=0.5, tool_call_id="test-call")
    later_caller = _call("later-caller")
    answer.pop("message_uid")
    later_caller.pop("message_uid")
    view, mapped, chain = _prepare(engine, [caller, intervening, answer, later_caller])
    assert chain[0].covered_store_ids == (mapped[id(caller)],)
    duplicate = dict(answer)
    host = [view[0], caller, answer, later_caller, duplicate, *view[5:]]
    host_before = [dict(row) for row in host]
    host_map = engine._get_store_id_map_for_messages(host)
    assert host_map[id(later_caller)] == mapped[id(later_caller)]
    assert id(answer) not in host_map and id(duplicate) not in host_map
    assert engine._identity_anchor_key_occurrence(answer, set(host_map.values()), ()) == mapped[id(answer)]

    # Isolate prepared publication from the ordinary foreground fallback.
    prepare_input = engine._prepare_leaf_input

    def prepared_only(state, leaf, *args):
        if leaf.prepared is None:
            return "break", None
        return prepare_input(state, leaf, *args)

    monkeypatch.setattr(engine, "_prepare_leaf_input", prepared_only)
    if short_walk_site is not None:
        # Return the old caller-only walk output, whose ID lists equal the slice.
        # The boundary check must independently protect both acceptance sites.
        monkeypatch.setattr(engine, "_identity_anchor_summary_input", lambda chunk, *a, **kw: [(chunk[0], [])])
    if short_walk_site == "input":
        def match_once(candidate, *args, **kwargs):
            if not _isolated.counters["rejected_host_unit_split"]:
                return chain[0], candidate[:2], 0

        monkeypatch.setattr(engine, "_match_prepared_leaf", match_once)
    with caplog.at_level(logging.INFO):
        output = engine.compress(host, current_tokens=engine.threshold_tokens + 1)

    assert _isolated.counters["promoted"] == 0
    assert _isolated.counters["rejected_host_unit_split"] == len(chain)
    assert not engine._dag.get_session_nodes("S", limit=100_000)
    assert output == host == host_before
    assert output[1:3] == [caller, answer]
    detail, = [record.getMessage() for record in caplog.records if record.getMessage().startswith(_DETAIL)]
    if short_walk_site is None:
        assert "tried=2:unequal" in detail
    else:
        assert f"site={short_walk_site}" in detail and "removed_tool_group" in detail


def test_prepared_slice_refuses_removed_result_with_retained_caller(engine):
    answer = _row("answer", "tool", tool_call_id="test-call")
    caller = _call("caller")
    assert not engine._prepared_host_group_intact([answer], [answer, caller])


@pytest.mark.parametrize("retained_kind", ["mapped", "shown"])
def test_prepared_slice_fresh_tail_blocks_retained_escape(engine, _isolated, monkeypatch, retained_kind):
    oldest = _row("oldest", "user", 650)
    hidden = _row("hidden", "assistant", 420)
    highest = _row("highest", "assistant", 620)
    if retained_kind == "shown":
        oldest.pop("message_uid")
        highest.pop("message_uid")
    view, mapped, chain = _prepare(engine, [oldest, hidden, highest])
    covered = list(chain[0].covered_store_ids)
    assert covered == [mapped[id(row)] for row in (oldest, hidden, highest)]
    host = [view[0], highest, *view[4:-2], oldest, *view[-2:]]
    tail_start = host.index(oldest)
    host_map = engine._get_store_id_map_for_messages(host)
    assert host_map[id(highest)] == covered[-1]
    assert host_map.get(id(oldest)) == (covered[0] if retained_kind == "mapped" else None)
    engine._current_compress_store_ids_by_message_id = host_map

    escape_frames = []
    walk = engine._store_complete_input

    def observe(*args, **kwargs):
        if kwargs.get("escape_retained"):
            escape_frames.append(kwargs.get("fresh_tail_start"))
        return walk(*args, **kwargs)

    monkeypatch.setattr(engine, "_store_complete_input", observe)
    # Keep the host chunk, prepared end and store fixed. With no protected tail
    # the retained occurrence blocks the first walk but is recovered by the retry.
    assert engine._prepared_chunk_consumption(
        [highest], host, [], set(), prepared_end=covered[-1],
    ) == (covered, covered)
    assert escape_frames == [None]

    assert _match(engine, host, tail_start, host_map) is None
    assert escape_frames == ([None] if retained_kind == "mapped" else [None, tail_start])
    assert _isolated.counters["rejected_host_unit_split"] == len(chain)
    assert _isolated.counters["promoted"] == 0


def test_oversized_prepared_slice_preserves_rows_through_next_pass(engine, _isolated, caplog, monkeypatch):
    first = _row("first", "user", 650)
    hidden = _row("hidden", "assistant", 420)
    last = _row("last", "assistant", 620)
    stored = [first, hidden, last]
    view, mapped, chain = _prepare(engine, stored)
    assert chain[0].covered_store_ids == tuple(mapped[id(row)] for row in stored)
    assert tokens.count_messages_tokens(stored) > engine._config.leaf_chunk_tokens
    host = [row for row in view if row is not hidden]

    with caplog.at_level(logging.INFO):
        output = _assert_slice_published(engine, _isolated, caplog, monkeypatch, host, chain[0])
        engine.note_turn_complete()
        output = engine.compress(output, current_tokens=engine.threshold_tokens + 1)

    assert not any(record.getMessage().startswith("LCM prepared leaf promotion rejected:")
                   for record in caplog.records)
    covered = {sid for node in engine._dag.get_session_nodes("S", limit=100_000) for sid in node.source_ids}
    listed = {(row["role"], row["content"]) for row in output}
    assert all(mapped[id(row)] in covered or (row["role"], row["content"]) in listed for row in view[1:])


_D_BEFORE = "T U Ac2 T T A"
_D_SLICE = (
    "U Ac2 T T A U Ac1 T Ac1 T Ac1 T A U Ac1 T Ac2 T T Ac1 T A U Ac2 "
    "T T Ac1 T A U Ac1 T Ac1 T Ac1 T Ac1 T Ac3 T T T Ac1 T A U Ac1 T "
    "A U Ac2 T T A U Ac1 T A U Ac1 T A U Ac2 T T A U Ac1 T Ac1 T "
    "Ac1 T Ac1 T Ac1 T Ac1 T Ac1 T Ac1 T Ac2 T T Ac2 T T A U Ac1 T"
)
_D_AFTER = "A U Ac1 T Ac1"


def _d_rows():
    before, leaf, after = (_D_BEFORE.split(), _D_SLICE.split(), _D_AFTER.split())
    start, stop = len(before), len(before) + len(leaf)
    rows = []
    pending = ["prior-call"]
    for index, code in enumerate([*before, *leaf, *after]):
        tag = f"row-{index + 1}"
        # Size the final pair so the foreground drops it when hidden rows
        # enter the budget. The long reply keeps selection from going farther.
        pair_padding = 20 if stop - 2 <= index < stop else 0
        if code.startswith("Ac"):
            assert not pending
            pending = [f"{tag}-call-{i}" for i in range(int(code[2:]))]
            row = _call(tag, pair_padding)
            row["tool_calls"] = [dict(row["tool_calls"][0], id=call_id) for call_id in pending]
        elif code == "T":
            row = _row(tag, "tool", pair_padding, tool_call_id=pending.pop(0))
        elif code == "U":
            row = _row(tag, "user", 40)
            row.pop("message_uid")
        else:
            row = _row(tag, "assistant", 150 if index == stop else 0)
        rows.append(row)
    return rows[:start], rows[start:stop], rows[stop:]


def test_d_today_refuses_prepared_leaf_with_four_unmatched_users(engine, _isolated, caplog, monkeypatch):
    # Characterize today's refusal and fallback. A later change may alter both.
    before, stored, after = _d_rows()
    assert (len(before), len(stored), len(after)) == (6, 94, 5)
    monkeypatch.setattr(engine._config, "leaf_chunk_tokens", tokens.count_messages_tokens(stored))
    view, mapped, chain = _prepare(engine, [*stored, *after], prior=before)
    leaf = chain[0]
    covered = list(leaf.covered_store_ids)
    assert covered == [mapped[id(row)] for row in stored]
    end = covered[-1]
    host = list(view)
    user_positions = [i for i, row in enumerate(stored, start=1) if row["role"] == "user"]
    changed = user_positions[2:6]
    for position in changed:
        host[position] = dict(host[position], content=f"host payload {position - 1}")
    host_map = engine._get_store_id_map_for_messages(host)
    assert [host_map.get(id(host[i])) for i in range(1, 95)] == [
        None if i in changed else mapped[id(view[i])] for i in range(1, 95)
    ]
    engine._current_compress_store_ids_by_message_id = host_map

    # Probe raw prefixes directly even when promotion would skip a split tool group.
    expected_reasons = {
        88: "removed_tool_group",
        89: "removed_tool_group",
        90: "row_unrepresented",
        91: "row_unrepresented",
        92: "row_unrepresented",
        93: "removed_tool_group",
        94: "row_unrepresented",
    }
    with caplog.at_level(logging.INFO):
        for k, reason in expected_reasons.items():
            detail = compaction._PreparedLeafRefusal()
            assert engine._prepared_chunk_consumption(
                host[1:k + 1], host, [], set(), prepared_end=end,
                fresh_tail_start=len(host) - 2, detail=detail, k=k,
            ) is None, k
            assert detail.tried == [(k, f"none:{reason}")]

    caplog.clear()
    with caplog.at_level(logging.INFO):
        engine.compress(host, current_tokens=engine.threshold_tokens + 1)

    assert _isolated.counters["rejected_host_unit_split"] == len(chain)
    assert _isolated.counters["promoted"] == 0
    expected_detail = {
        "site": "match",
        "slice": f"{covered[0]}..{end}/94",
        "k_high": "94",
        "k_low": "94",
        "k_high_mapped_id": str(end + 1),
        "k_high_has_uid": "1",
        "tried": "94:none:row_unrepresented",
        "unmapped_in_prefix": "4",
        "mapped_above_slice_in_prefix": "1",
        "hidden_in_slice": "4",
        "blocked": "0",
        "excluded": "0",
        "hole": "none",
    }
    refusal = _detail(caplog, chain)
    assert {key: refusal[key] for key in expected_detail} == expected_detail
    walks = [walk for walk in _walks(caplog) if int(walk["frontier"]) == leaf.start_frontier]
    assert [(walk["last"], walk["rows"], walk["host_rows"], walk["hidden"], walk["cut"]) for walk in walks] == [
        (str(end), "98", "94/94", "4", "False"),
        (str(end - 2), "96", "92/94", "4", "True"),
    ]
    assert any(node.source_ids == covered[:-2] for node in engine._dag.get_session_nodes("S", limit=100_000))
