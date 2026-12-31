"""Synthetic foreground recovery of a hidden backlog (#3081)."""

from contextlib import ExitStack
from dataclasses import replace
import re
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from hermes_lcm import escalation, leaf_prep, summary_input_clip, survival_fit, tokens
from hermes_lcm.compaction import _CompressionState, _LeafState
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryNode
from hermes_lcm.engine import LCMEngine
from tests.date_settings import PLAIN_SUMMARIES
from tests.test_issue_904_hidden_only_no_growth import _compress


N = 24_000
B = 80_000
ROW = 1000
DATED_SUMMARIES = dict(summary_prompt_version=4, summary_input_stamps=True)
SUMMARY = "Earlier synthetic turns.\nExpand for details about: turns"


@pytest.fixture
def make_engine(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(survival_fit, "_host_estimate", lambda messages: None)
    monkeypatch.setattr(tokens, "count_tokens", lambda text: len(text) // 4 if text else 0)
    monkeypatch.setattr(summary_input_clip, "count_tokens", tokens.count_tokens)
    prompts = Mock(return_value=SUMMARY)
    monkeypatch.setattr(escalation, "_invoke_summary_llm", prompts)
    # The byte and prefix-size controls count plain [USER] lines. The stamped cases opt in below.
    config = LCMConfig(
        summary_input_stamps=False, summary_coverage_line=False, summary_prompt_version=1,
        database_path=str(tmp_path / "lcm.db"), context_threshold=0.001,
        fresh_tail_count=8, fresh_tail_max_tokens=0, leaf_chunk_tokens=N,
        threshold_full_sweep_enabled=False,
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
                route = engine._primary_summary_route()
                engine._foreground_estimates.record_call(route, pace)
                getattr(engine._foreground_estimates, "leaf_seconds_per_token", {})[route] = [pace / n]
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
    return [len(re.findall(r"^\[[^\n\]]*USER[^\n\]]*\]: BEGIN-\d{4}", call.args[0], re.MULTILINE))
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


@pytest.mark.parametrize("hidden", [3, 10], ids=["only-stamps-cross-limit", "raw-and-stamps-cross-limit"])
def test_stamped_large_leaf_retries_with_the_charged_prefix(make_engine, clock, hidden):
    make, prompts = make_engine
    normal = 310
    engine = make(n=normal, summary_input_stamps=True, summary_prompt_version=1, summary_model="synthetic")
    host, ids = _seed(engine, _rows(hidden + 8, size=100), hidden=hidden)
    sent = []

    def answer(prompt, *args, **kwargs):
        sent.append(len(re.findall(r"^\[[^\n]+USER[^\n]*\]: BEGIN-", prompt, re.MULTILINE)))
        if len(sent) == 1:
            raise TimeoutError("timed out")
        return SUMMARY

    prompts.side_effect = answer
    _compress(engine, host)

    assert sent == [min(hidden, 9), 2]
    assert _sources(engine) == [ids[:2]]
    assert engine._primary_summary_route() in escalation.larger_input_paused_until


def test_stamped_overshoot_reselects_before_the_call(make_engine, clock):
    make, prompts = make_engine
    engine = make(n=310, summary_input_stamps=True, summary_prompt_version=1, summary_model="synthetic")
    history = _rows(18, size=100)
    history[5].update(role="tool", tool_call_id="synthetic-call", content=_rows(1, size=510)[0]["content"])
    host, ids = _seed(engine, history, hidden=10)

    _compress(engine, host)

    assert _sources(engine) == [ids[:2]]
    prompt = prompts.call_args.args[0]
    assert "BEGIN-0002" not in prompt
    assert engine._primary_summary_route() in escalation.larger_input_paused_until


@pytest.mark.parametrize("settings", [PLAIN_SUMMARIES, DATED_SUMMARIES], ids=["plain", "dated"])
@pytest.mark.parametrize("hidden", [3, 10])
def test_dates_keep_the_plain_hidden_prefix_on_retry(make_engine, clock, settings, hidden):
    make, prompts = make_engine
    engine = make(n=310, summary_model="synthetic", **settings)
    assert (engine._config.summary_prompt_version, engine._config.summary_input_stamps) == (
        (1, False) if settings is PLAIN_SUMMARIES else (4, True)
    )
    host, ids = _seed(engine, _rows(hidden + 8, size=100), hidden=hidden)
    prompts.side_effect = [TimeoutError("timed out"), SUMMARY]

    _compress(engine, host)

    # Three rows fit without labels. Only ten rows need a larger first try and a route pause.
    assert _prompt_sizes(prompts) == [hidden, 3]
    assert all(("Now:" in call.args[0]) == (settings is DATED_SUMMARIES) for call in prompts.call_args_list)
    assert _sources(engine) == [ids[:3]]
    assert (engine._primary_summary_route() in escalation.larger_input_paused_until) == (hidden > 3)


@pytest.mark.parametrize("settings", [PLAIN_SUMMARIES, DATED_SUMMARIES], ids=["plain", "dated"])
def test_dates_do_not_push_the_large_hidden_tool_out_of_the_first_call(make_engine, clock, settings):
    make, prompts = make_engine
    engine = make(n=310, summary_model="synthetic", **settings)
    assert (engine._config.summary_prompt_version, engine._config.summary_input_stamps) == (
        (1, False) if settings is PLAIN_SUMMARIES else (4, True)
    )
    history = _rows(18, size=100)
    history[5].update(role="tool", tool_call_id="synthetic-call", content=_rows(1, size=510)[0]["content"])
    host, ids = _seed(engine, history, hidden=10)

    _compress(engine, host)

    assert _sources(engine) == [ids[:6]]
    assert _prompt_sizes(prompts) == [5]
    assert ("Now:" in prompts.call_args.args[0]) == (settings is DATED_SUMMARIES)
    assert engine._primary_summary_route() not in escalation.larger_input_paused_until


def test_large_label_refusal_retries_same_rows_and_releases_pause(make_engine, clock):
    make, prompts = make_engine
    engine = make(n=3000, summary_model="synthetic", **DATED_SUMMARIES)
    history = _rows(18)
    host, ids = _seed(engine, history, hidden=10)
    prompts.side_effect = [RuntimeError("context_length_exceeded"), SUMMARY]

    _compress(engine, host)

    labelled, plain = [call.args[0] for call in prompts.call_args_list]
    assert "Now:" in labelled and "Now:" not in plain
    assert all(row["content"] in labelled and row["content"] in plain for row in history[:10])
    assert _sources(engine) == [ids[:10]]
    assert engine._primary_summary_route() not in escalation.larger_input_paused_until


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
def test_large_failure_retries_at_n_and_pauses_large_blocks_for_this_model(make_engine, clock, exception):
    """The pause holds for the whole process, because a gateway builds a new engine for many a turn."""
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

    rebuilt = make()
    prompts.reset_mock()
    _compress(rebuilt, host)
    assert _prompt_sizes(prompts) == [24]
    assert _sources(rebuilt)[2] == ids[48:72]

    rebuilt.note_turn_complete()
    clock.seconds += escalation._LARGER_INPUT_PAUSE_SECONDS
    prompts.reset_mock()
    _compress(rebuilt, host)
    assert _prompt_sizes(prompts)[0] > 24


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


@pytest.fixture
def clock(monkeypatch):
    offset = SimpleNamespace(seconds=0.0)
    real = time.monotonic
    monkeypatch.setattr(time, "monotonic", lambda: real() + offset.seconds)
    return offset


@pytest.mark.parametrize("force", [False, True], ids=["automatic", "forced"])
@pytest.mark.parametrize("message", ["Connection error.", "402 insufficient credits", "upstream connection closed"])
def test_masked_budget_cut_leaves_route_usable_and_next_pass_normal(make_engine, clock, message, force):
    make, prompts = make_engine
    engine = make(summary_timeout_ms=180_000)
    host, ids = _seed(engine, _rows(150), hidden=115)
    breaker = engine._summary_circuit_breaker
    hang = Mock(wraps=breaker.record_hang)
    breaker.record_hang = hang
    budgets = []

    def summary(*args, timeout, **kwargs):
        if _prompt_sizes(prompts)[-1] > 24:
            budgets.append(engine._foreground_budget)
            clock.seconds += timeout
            raise RuntimeError(message)
        return SUMMARY

    prompts.side_effect = summary
    engine.compress(host, current_tokens=tokens.count_messages_tokens(host), force=force)
    assert _prompt_sizes(prompts) == [80]
    assert _sources(engine) == []
    assert not engine._sweep_budget_hold_active()  # the usual size is not the cause, so it gets the next pass at once
    engine.note_turn_complete()
    engine.compress(host, current_tokens=tokens.count_messages_tokens(host), force=force)
    assert _prompt_sizes(prompts) == [80, 24]
    assert _sources(engine)[0] == ids[:24]
    assert engine._summary_route_available()
    assert budgets[0].hung_route is None
    hang.assert_not_called()


@pytest.mark.parametrize("error", [TimeoutError("timed out"), RuntimeError("413 - payload too large"), None],
                         ids=["cut", "refused", "answered"])
def test_the_chat_changes_during_the_larger_call(make_engine, monkeypatch, error):
    """Whatever the call brings back belongs to the first chat: the second one gets no summary and keeps its messages.
    Nor is the text built again for a retry: that writes large results to files under the second chat's name."""
    make, prompts = make_engine
    engine = make()
    serialize = Mock(wraps=engine._serialize_messages_with_clip)
    monkeypatch.setattr(engine, "_serialize_messages_with_clip", serialize)
    host, ids = _seed(engine, _rows(150), hidden=115)
    other = _rows(40)

    def summary(*args, **kwargs):
        if _prompt_sizes(prompts) == [80]:
            engine.on_session_start("second", conversation_id="second", context_length=200_000)
            engine._ingest_messages(other)
            if error:
                raise error
        return SUMMARY

    prompts.side_effect = summary
    engine.compress(host, current_tokens=tokens.count_messages_tokens(host))
    assert engine._session_id == "second" and _sources(engine) == []
    assert [row["content"] for row in engine._store.get_session_messages("second")] == [row["content"] for row in other]
    covered = [sid for node in engine._dag.get_session_nodes("session") for sid in node.source_ids]
    assert covered == ids[:len(covered)]
    assert serialize.call_count == 1


@pytest.mark.parametrize("phase", ["selection", "serialization"])
def test_budget_ends_before_request_and_next_pass_stores_normal_leaf(make_engine, clock, monkeypatch, phase):
    make, prompts = make_engine
    engine = make(threshold_full_sweep_enabled=phase == "selection", foreground_hard_seconds=22)
    host, ids = _seed(engine, _rows(150), hidden=115)
    if phase == "selection":
        name, key = "_identity_anchor_summary_input", "hidden_budget"
    else:
        name, key = "_serialize_messages_with_clip", "budget_tokens"
    original = getattr(engine, name)

    def exhaust_on_large(*args, **kwargs):
        if (kwargs.get(key) or 0) > N:
            clock.seconds += 22
        return original(*args, **kwargs)

    monkeypatch.setattr(engine, name, exhaust_on_large)
    _compress(engine, host)
    assert prompts.call_count == 0
    assert _sources(engine) == []
    assert not engine._sweep_budget_hold_active()
    engine.note_turn_complete()
    _compress(engine, host)
    assert _prompt_sizes(prompts)[:1] == [24]
    assert _sources(engine)[0] == ids[:24]


@pytest.mark.parametrize("answer", ["", RuntimeError("500 internal server error")], ids=["empty", "error"])
def test_six_larger_refusals_never_fall_back_to_second_route_or_touch_circuit(make_engine, answer):
    make, prompts = make_engine
    engine = make(summary_model="first", summary_fallback_models=["second"])
    breaker = engine._summary_circuit_breaker
    failure = Mock(wraps=breaker.record_failure)
    rejection = Mock(wraps=breaker.record_rejection)
    note_route = Mock(wraps=breaker.note_route)
    breaker.record_failure, breaker.record_rejection, breaker.note_route = failure, rejection, note_route

    def summary(*args, model, **kwargs):
        if model == "first" and _prompt_sizes(prompts)[-1] > 24:
            escalation._summary_call.route = {"provider": "fake", "model": model}
            if isinstance(answer, Exception):
                raise answer
            return answer
        return SUMMARY

    prompts.side_effect = summary
    for chat in range(6):
        escalation.larger_input_paused_until.clear()  # six days
        engine.on_session_start(f"chat-{chat}", conversation_id=f"chat-{chat}", context_length=200_000)
        host, ids = _seed(engine, _rows(125), hidden=84)
        prompts.reset_mock()
        _compress(engine, host)
        assert _prompt_sizes(prompts) == [80, 24]
        assert [call.kwargs["model"] for call in prompts.call_args_list] == ["first", "first"]
        assert _sources(engine) == [ids[:24]]
    failure.assert_not_called()
    rejection.assert_not_called()
    note_route.assert_not_called()
    assert breaker.allows("first")


def test_large_503_does_not_open_a_route_with_one_prior_failure(make_engine):
    make, prompts = make_engine
    engine = make(summary_model="first")
    engine._summary_circuit_breaker.record_failure("first")
    host, ids = _seed(engine, _rows(125), hidden=84)
    prompts.side_effect = [RuntimeError("503 service unavailable"), SUMMARY]
    _compress(engine, host)
    assert _prompt_sizes(prompts) == [80, 24]
    assert _sources(engine) == [ids[:24]]
    assert engine._summary_route_available()


@pytest.mark.parametrize("prior", ["failures", "empty", "merge", "small", "level-2"])
def test_only_accepted_substantial_level_one_leaves_set_pace(make_engine, clock, monkeypatch, prior):
    make, prompts = make_engine
    engine = make(pace=None)
    host, ids = _seed(engine, _rows(150), hidden=115)
    breaker = engine._summary_circuit_breaker
    breaker.failure_threshold = 3

    def answer(value, seconds):
        clock.seconds += seconds
        if isinstance(value, Exception):
            raise value
        return value

    with monkeypatch.context() as fg:
        fg.setattr(engine, "_foreground_budget", engine._new_foreground_budget(), raising=False)
        if prior == "merge":
            for sid in ids[:2]:
                engine._dag.add_node(SummaryNode(session_id=engine._session_id, source_ids=[sid],
                                                summary="Earlier facts. " * 200, token_count=700))
            prompts.side_effect = lambda *a, **k: answer(SUMMARY, 1)
            nodes = engine._dag.get_session_nodes(engine._session_id)
            assert engine._condense_summary_nodes(nodes)[-1] == 1
        else:
            replies = {
                "failures": [RuntimeError("503 service unavailable")] * 2,
                "empty": ["", ""], "small": [SUMMARY], "level-2": ["", SUMMARY],
            }
            outcomes = iter(replies[prior])
            prompts.side_effect = lambda *a, **k: answer(next(outcomes), 1)
            chunk = _rows(1 if prior == "small" else 24)
            assert engine._summarize_leaf_chunk_with_rescue(chunk)[3] == {
                "failures": 3, "empty": 3, "small": 1, "level-2": 2,
            }[prior]
        assert engine._larger_hidden_leaf_tokens(N) == 0

    # One successful normal-sized leaf now provides a usable pace sample.
    prompts.reset_mock()
    prompts.side_effect = lambda *a, **k: answer(SUMMARY, 40)
    _compress(engine, host)
    engine.note_turn_complete()
    _compress(engine, host)
    normal_rows, larger_rows = _prompt_sizes(prompts)[:2]
    assert normal_rows == 24
    assert 54 <= larger_rows <= 56


def test_large_shown_row_keeps_the_normal_selection_and_prompt(make_engine):
    make, prompts = make_engine
    observed = []
    for chat, pace in (("normal", None), ("larger", 1.0)):
        engine = make(pace=pace)
        engine.on_session_start(chat, conversation_id=chat, context_length=200_000)
        rows = _rows(150)
        rows[110]["content"] = _rows(1, size=110_000)[0]["content"]
        host, ids = _seed(engine, rows, hidden=110)
        prompts.reset_mock()
        _compress(engine, host)
        assert _sources(engine) == [ids[:110]]
        observed.append(prompts.call_args.args[0])
    assert observed[0] == observed[1]


def test_all_routes_unavailable_leaves_no_larger_refusal(make_engine):
    make, prompts = make_engine
    engine = make()
    engine._summary_circuit_breaker.record_hang(engine._primary_summary_route())
    host, ids = _seed(engine, _rows(125), hidden=84)
    _compress(engine, host)
    assert prompts.call_count == 0
    assert _sources(engine) == [ids[:24]]
    assert not escalation.larger_input_paused_until


def test_larger_acceptance_reenables_larger_size_and_samples_its_pace(make_engine, clock):
    make, prompts = make_engine
    engine = make()
    host, ids = _seed(engine, _rows(210), hidden=170)
    reserved_during_call = []

    def summary(*args, **kwargs):
        reserved_during_call.append(list(escalation.larger_input_paused_until))
        clock.seconds += 10
        return SUMMARY

    prompts.side_effect = summary
    _compress(engine, host)
    engine.note_turn_complete()
    _compress(engine, host)
    assert _prompt_sizes(prompts) == [80, 80]
    assert _sources(engine) == [ids[:80], ids[80:160]]
    route = engine._primary_summary_route()
    assert reserved_during_call == [[route], [route]]
    assert not escalation.larger_input_paused_until
    assert engine._foreground_estimates.leaf_seconds_per_token[route][-2:] == pytest.approx([10 / B] * 2, rel=0.01)


def test_an_unanswered_result_behind_the_larger_limit_gives_the_usual_choice(make_engine):
    """No limit stops a tool result without its call. A choice that grew too large for the larger call is made again,
    and the larger try on that model waits a day."""
    make, prompts = make_engine
    observed = []
    for chat, pace in (("usual", None), ("larger", 1.0)):
        engine = make(pace=pace)
        engine.on_session_start(chat, conversation_id=chat, context_length=200_000)
        rows = _rows(150)
        rows[69] = {**_rows(1, size=18_000)[0], "role": "tool", "tool_call_id": "gone", "message_uid": "row-69"}
        host, ids = _seed(engine, rows, hidden=115)
        prompts.reset_mock()
        _compress(engine, host)
        assert _sources(engine) == [ids[:24]]
        observed.append(prompts.call_args.args[0])
    assert observed[0] == observed[1]
    # The overshoot is that model's larger try for the day (the readers' fourth round).
    assert list(escalation.larger_input_paused_until) == [engine._primary_summary_route()]


def test_a_result_that_only_the_larger_limit_allows_is_sent_whole(make_engine):
    """The hidden part ends with a tool call whose results cross the usual size: nothing behind them says so."""
    make, prompts = make_engine
    engine = make()
    rows = _rows(60)
    rows[20].update(role="assistant", tool_calls=[
        {"id": "call", "type": "function", "function": {"name": "read", "arguments": "{}"}}])
    rows[21] = {**_rows(1, size=10_000)[0], "role": "tool", "tool_call_id": "call", "message_uid": "row-21"}
    host, ids = _seed(engine, rows, hidden=22)
    _compress(engine, host)
    assert _sources(engine) == [ids[:22]]
    assert all(row["content"] in prompts.call_args.args[0] for row in rows[:22])


def test_one_message_above_the_larger_limit_is_chosen_once(make_engine, monkeypatch):
    """The first message always goes in, whatever its size: that is the usual choice, not a larger one."""
    make, prompts = make_engine
    observed = []
    for chat, pace in (("usual", None), ("larger", 1.0)):
        engine = make(pace=pace)
        engine.on_session_start(chat, conversation_id=chat, context_length=200_000)
        choose = Mock(wraps=engine._identity_anchor_summary_input)
        monkeypatch.setattr(engine, "_identity_anchor_summary_input", choose)
        rows = _rows(150)
        first = 80 if pace else 24  # what the pass before it takes
        rows[first]["content"] = _rows(1, size=90_000)[0]["content"]
        host, ids = _seed(engine, rows, hidden=115)
        _compress(engine, host)
        engine.note_turn_complete()
        choose.reset_mock()
        _compress(engine, host)
        assert _sources(engine) == [ids[:first], ids[first:first + 1]] and choose.call_count == 1
        observed.append(prompts.call_args.args[0].replace("BEGIN-0080", "BEGIN-0024").replace("END-0080", "END-0024"))
    assert observed[0] == observed[1]
    assert not escalation.larger_input_paused_until


def test_a_selection_without_hidden_messages_keeps_the_usual_pause(make_engine, clock, monkeypatch):
    """The time ends while messages are chosen that the chat still shows: no larger leaf was asked for."""
    make, prompts = make_engine
    engine = make(threshold_full_sweep_enabled=True)
    host, _ids = _seed(engine, _rows(150), hidden=0)
    original = engine._identity_anchor_summary_input

    def slow(*args, **kwargs):
        clock.seconds += 121
        return original(*args, **kwargs)

    monkeypatch.setattr(engine, "_identity_anchor_summary_input", slow)
    _compress(engine, host)
    assert prompts.call_count == 0
    assert engine._sweep_budget_hold_active()
    assert not escalation.larger_input_paused_until


def test_the_pace_of_one_model_says_nothing_about_another(make_engine):
    """The first model's circuit is open: the second one gets the usual size until it has shown its own pace."""
    make, prompts = make_engine
    engine = make(summary_model="first", summary_fallback_models=["second"])
    engine._summary_circuit_breaker.record_hang("first")
    host, ids = _seed(engine, _rows(150), hidden=115)
    _compress(engine, host)
    engine.note_turn_complete()
    _compress(engine, host)
    assert [call.kwargs["model"] for call in prompts.call_args_list] == ["second", "second"]
    assert _prompt_sizes(prompts) == [24, 80]
    assert _sources(engine) == [ids[:24], ids[24:104]]


def test_the_pace_counts_the_text_that_was_sent(make_engine, clock, monkeypatch):
    """A leaf above the usual size is cut to it before the call; the pace counts the whole prompt that was sent."""
    make, prompts = make_engine
    engine = make(pace=None)

    def summary(*args, **kwargs):
        clock.seconds += 45
        return SUMMARY

    prompts.side_effect = summary
    with monkeypatch.context() as foreground:
        foreground.setattr(engine, "_foreground_budget", engine._new_foreground_budget(), raising=False)
        engine._summarize_leaf_chunk_with_rescue(_rows(40))
        route = engine._primary_summary_route()
        sent = tokens.count_tokens(prompts.call_args.args[0])
        assert N <= sent < 2 * N
        assert engine._foreground_estimates.leaf_seconds_per_token[route] == pytest.approx([45 / sent], rel=0.02)
