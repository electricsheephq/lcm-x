"""Synthetic foreground recovery of a hidden backlog (#3081)."""

from contextlib import ExitStack
from dataclasses import replace
import re
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from hermes_lcm import escalation, leaf_prep, summary_input_clip, survival_fit, tokens
from hermes_lcm.compaction import _CompressionState, _LeafState
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from tests.test_issue_904_hidden_only_no_growth import _compress


N = 24_000
B = 80_000
ROW = 1000
SUMMARY = "Earlier synthetic turns.\nExpand for details about: turns"


@pytest.fixture
def make_engine(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(survival_fit, "_host_estimate", lambda messages: None)
    monkeypatch.setattr(tokens, "count_tokens", lambda text: len(text) // 4 if text else 0)
    monkeypatch.setattr(summary_input_clip, "count_tokens", tokens.count_tokens)
    prompts = Mock(return_value=SUMMARY)
    monkeypatch.setattr(escalation, "_invoke_summary_llm", prompts)
    config = LCMConfig(
        database_path=str(tmp_path / "lcm.db"), context_threshold=0.001,
        fresh_tail_count=8, fresh_tail_max_tokens=0, leaf_chunk_tokens=N,
        dynamic_leaf_chunk_enabled=False, threshold_full_sweep_enabled=False,
        incremental_max_depth=0, l3_truncate_tokens=50, survival_fit=False,
        fresh_tail_pressure_yield_enabled=False, embeddings_enabled=False,
        temporal_rollups_enabled=False, empty_lifecycle_gc_enabled=False,
        large_output_externalization_enabled=False,
    )
    with ExitStack() as stack:
        def make(n=N, window=200_000, pace=1.0, **settings):
            engine = LCMEngine(config=replace(config, leaf_chunk_tokens=n, dynamic_leaf_chunk_max=n, **settings),
                               hermes_home=str(tmp_path))
            stack.callback(engine.shutdown)
            engine.on_session_start("session", conversation_id="chat", context_length=window)
            engine.context_length = window
            if pace:  # an earlier call of the normal size took this many seconds
                engine._foreground_estimates.record_call(engine._primary_summary_route(), pace)
            return engine

        yield make, prompts


def _rows(count, *, size=ROW):
    return [
        {"role": "user", "content": f"BEGIN-{i:04d} " + ("alpha " * size)[:4 * (size - 4) - 25]
         + f" END-{i:04d}".rjust(14, "."), "message_uid": f"row-{i}", "timestamp": float(i + 1)}
        for i in range(count)
    ]


def _seed(engine, history, hidden):
    engine._ingest_messages(history)
    rows = engine._store.get_session_messages(engine._session_id)
    assert len(rows) == len(history)
    return history[hidden:], [row["store_id"] for row in rows]


def _sources(engine):
    return [
        node.source_ids for node in engine._dag.get_session_nodes(engine._session_id)
        if node.depth == 0
    ]


def _prompt_sizes(prompts):
    return [len(re.findall(r"^\[USER\]: BEGIN-\d{4}", call.args[0], re.MULTILINE))
            for call in prompts.call_args_list]


@pytest.mark.parametrize("uid", ["off", "shadow", "on"])
def test_large_hidden_prefix_keeps_contiguous_coverage(make_engine, monkeypatch, uid):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", uid)
    make, _ = make_engine
    engine = make()
    history = _rows(125)
    host, ids = _seed(engine, history, hidden=84)
    stored = engine._store.get_session_messages(engine._session_id)
    assert _compress(engine, host) is host
    first, = _sources(engine)
    charge = tokens.count_messages_tokens(history[:len(first)])
    assert 2.5 * N < charge <= B
    assert first == ids[:len(first)] and len(first) < 84
    engine.note_turn_complete()
    _compress(engine, host)
    covered = [sid for leaf in _sources(engine) for sid in leaf]
    frontier = engine._store_complete_frontier()
    assert covered == [sid for sid in ids if sid <= frontier]
    assert len(covered) > len(first)
    assert engine._store.get_session_messages(engine._session_id) == stored


def test_large_leaf_prompt_contains_every_source_in_full(make_engine):
    make, prompts = make_engine
    engine = make()
    history = _rows(125)
    host, ids = _seed(engine, history, hidden=84)
    _compress(engine, host)
    first, = _sources(engine)
    prompt = prompts.call_args_list[0].args[0]
    assert len(first) == B // ROW
    assert first == ids[:len(first)]
    assert all(row["content"] in prompt for row in history[:len(first)])
    assert "BEGIN-0080" not in prompt


@pytest.mark.parametrize("uid", ["off", "shadow", "on"])
def test_small_hidden_prefix_mixes_with_shown_rows_at_legacy_limit(make_engine, monkeypatch, uid):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", uid)
    make, _ = make_engine
    engine = make()
    history = _rows(60)
    host, ids = _seed(engine, history, hidden=10)
    _compress(engine, host)
    first, = _sources(engine)
    assert first == ids[:N // ROW]
    assert 10 < len(first) < len(host)
    assert tokens.count_messages_tokens(history[:len(first)]) <= N


def test_medium_hidden_prefix_stops_before_first_shown_row(make_engine):
    make, _ = make_engine
    engine = make()
    host, ids = _seed(engine, _rows(75), hidden=36)
    assert _compress(engine, host) is host
    assert _sources(engine) == [ids[:36]]
    engine.note_turn_complete()
    assert _compress(engine, host) is not host
    assert _sources(engine)[1][0] == ids[36]


def test_budget_does_not_split_a_hidden_tool_group(make_engine):
    make, prompts = make_engine
    engine = make()
    history = _rows(125)
    history[78].update(role="assistant", tool_calls=[
        {"id": call, "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
        for call in ("one", "two")
    ])
    history[79].update(role="tool", tool_call_id="one")
    history[80].update(role="tool", tool_call_id="two")
    host, ids = _seed(engine, history, hidden=84)
    _compress(engine, host)
    assert _sources(engine) == [ids[:78]]
    engine.note_turn_complete()
    _compress(engine, host)
    assert _sources(engine)[1][:3] == ids[78:81]
    assert all(row["content"] in prompts.call_args_list[1].args[0] for row in history[78:81])


@pytest.mark.parametrize("exception", [RuntimeError("context_length_exceeded"), TimeoutError("timed out")],
                         ids=["size", "timeout"])
def test_large_failure_retries_at_n_and_disables_large_blocks_until_restart(make_engine, exception):
    make, prompts = make_engine
    engine = make()
    host, ids = _seed(engine, _rows(150), hidden=115)
    failures = Mock(wraps=engine._summary_circuit_breaker.record_failure)
    engine._summary_circuit_breaker.record_failure = failures

    def refuse_large(*args, **kwargs):
        if _prompt_sizes(prompts)[-1] > N // ROW:
            raise exception
        return SUMMARY

    prompts.side_effect = refuse_large
    _compress(engine, host)
    assert _prompt_sizes(prompts) == [80, 24]
    assert _sources(engine) == [ids[:24]]
    assert engine._summary_route_available()
    failures.assert_not_called()

    engine.note_turn_complete()
    prompts.reset_mock()
    _compress(engine, host)
    assert _sources(engine)[1] == ids[24:48]
    assert prompts.call_count == 1
    engine.shutdown()

    restarted = make()
    prompts.reset_mock()
    _compress(restarted, host)
    assert prompts.call_count == 2
    assert _sources(restarted)[2] == ids[48:72]


@pytest.mark.parametrize("accepts", [24, 18, 8])
def test_a_refused_larger_try_costs_no_rescue_step(make_engine, accepts):
    """After it, the pass shrinks its input in the same steps, down to the same floor, as without it."""
    make, prompts = make_engine

    def refuse(*args, **kwargs):
        if _prompt_sizes(prompts)[-1] > accepts:
            raise RuntimeError("maximum context length exceeded")
        return SUMMARY

    prompts.side_effect = refuse
    seen = []
    for session, pace in (("normal", None), ("larger", 1.0)):
        engine = make(pace=pace)
        engine.on_session_start(session, conversation_id=session, context_length=200_000)
        host, ids = _seed(engine, _rows(125), hidden=84)
        prompts.reset_mock()
        _compress(engine, host)
        seen.append((_prompt_sizes(prompts), [ids.index(source[-1]) + 1 for source in _sources(engine)]))
    (normal, stored), (larger, stored_after) = seen
    assert larger == [80, *normal]
    assert stored_after == stored == [accepts]


@pytest.mark.parametrize(("n", "window", "limit"), [
    (8000, 0, 26_666), (8000, 128_000, 26_666),
    (24_000, 0, 80_000), (24_000, 128_000, 51_200),
    (24_000, 40_000, 24_000), (8000, 40_000, 16_000),
    (80_000, 0, 80_000), (80_000, 128_000, 80_000),
    (100_000, 0, 100_000), (100_000, 128_000, 100_000),
])
def test_configured_and_context_limits(make_engine, n, window, limit):
    make, _ = make_engine
    engine = make(n, window)
    host, ids = _seed(engine, _rows(125), hidden=117)
    engine._serialize_messages_with_clip = Mock(wraps=engine._serialize_messages_with_clip)
    _compress(engine, host)
    assert _sources(engine) == [ids[:limit // ROW]]
    assert engine._serialize_messages_with_clip.call_args.kwargs.get("budget_tokens", n) == limit


def test_background_leaf_and_its_promotion_use_the_normal_size(make_engine, monkeypatch):
    make, prompts = make_engine
    engine = make(context_threshold=0.65, background_leaf_prep_enabled=True,
                  threshold_full_sweep_enabled=True, background_merge_prep_enabled=False)
    prep = leaf_prep._LeafPrep()
    monkeypatch.setattr(leaf_prep, "_LEAF_PREP", prep)
    monkeypatch.setattr(leaf_prep, "hermes_auxiliary_compression_max_concurrency", lambda _home: 2)

    history = _rows(150)
    host, ids = _seed(engine, history, hidden=10)
    engine.last_prompt_tokens = tokens.count_messages_tokens(host)
    engine._prepare_leaves_after_turn(history)
    assert prep.wait_idle(10)
    chain = leaf_prep.ready_chain(engine._store.db_path, engine._conversation_id, 0)
    assert chain and list(chain[0].covered_store_ids) == ids[:24]
    assert _prompt_sizes(prompts)[0] == 24

    _compress(engine, host)
    assert _sources(engine)[0] == ids[:24]
    assert prep.counters["promoted"] > 0


def test_forced_overflow_can_use_the_larger_hidden_leaf(make_engine):
    make, _ = make_engine
    engine = make(max_assembly_tokens=60_000)
    host, ids = _seed(engine, _rows(125), hidden=84)
    prepare = Mock(wraps=engine._prepare_leaf_input)
    engine._prepare_leaf_input = prepare
    engine.compress(host, current_tokens=60_001)
    assert prepare.call_args_list[0].args[0].force_overflow
    assert _sources(engine)[0] == ids[:80]


def test_masked_reset_keeps_normal_leaf_size(make_engine):
    make, _ = make_engine
    engine = make()
    host, ids = _seed(engine, _rows(125), hidden=84)
    engine._compress_run.store_ids_by_message_id = engine._get_store_id_map_for_messages(host)
    state = _CompressionState(working_messages=host, window_reset=SimpleNamespace(masked=True))
    leaf = _LeafState(to_compact=host[:24])
    assert engine._prepare_leaf_input(state, leaf, set(), lambda *_: 0.0) == ("next", None)
    assert [sid for _, claims in leaf.anchored_input for sid in claims] == ids[:24]


@pytest.mark.parametrize("answer", ["", "word " * 400_000, RuntimeError("500 internal server error")],
                         ids=["empty", "longer-than-the-source", "server-error"])
def test_unusable_answer_never_lets_the_large_block_reach_the_mechanical_cut(make_engine, answer):
    """Level 3 is a cut to a few hundred tokens. It may stand for N tokens of messages, as before, not for B."""
    make, prompts = make_engine
    if isinstance(answer, Exception):
        prompts.side_effect = answer
    else:
        prompts.return_value = answer
    engine = make()
    host, _ids = _seed(engine, _rows(125), hidden=84)
    _compress(engine, host)
    assert _prompt_sizes(prompts)[:2] == [80, 24]
    assert [len(source) for source in _sources(engine)] == [24]


@pytest.mark.parametrize(("pace", "rows"), [(None, 24), (1.0, 80), (40.0, 55), (60.0, 36), (95.0, 24)])
def test_the_larger_block_follows_the_pace_of_the_model(make_engine, pace, rows):
    """No earlier call: the normal size. Else as much as fits four fifths of the time left, if time grows with text."""
    make, _ = make_engine
    engine = make(pace=pace)
    host, _ids = _seed(engine, _rows(125), hidden=84)
    _compress(engine, host)
    assert abs(len(_sources(engine)[0]) - rows) <= 1, [len(source) for source in _sources(engine)]
