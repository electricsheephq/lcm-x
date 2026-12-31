"""One worker learns from its own attempts and the foreground's accepted leaves."""
import pytest

from hermes_lcm import leaf_prep, tokens
from hermes_lcm.summary_stamps import without_span
from tests.test_787_slice1_background_leaf_prep import (
    PAD, SUMMARY, _engine, _isolated as _isolated, _turn_end, _view, provider as provider,
)
from tests.test_issue_1409_background_previews import _group, _picture, IMAGE_BYTES


@pytest.fixture
def chat(tmp_path, provider):
    engine = _engine(tmp_path, window=128_000, leaf_chunk_tokens=40_000, background_merge_prep_enabled=True,
                     summary_model="first", large_output_externalization_enabled=True, depth_target_ratio=.60)
    try:
        yield engine
    finally:
        engine.shutdown()


def _prepare(chat, view):
    _turn_end(chat, view, tokens_now=92_000)
    return [leaf.source_tokens for leaf in leaf_prep.ready_chain(chat._store.db_path, "conv", 0)]


@pytest.mark.parametrize("pace, ceiling", [(.004, 24_000), (.001, 40_000)])
def test_slowest_recent_pace_leaves_a_fifth_of_the_timeout(chat, pace, ceiling):
    rates = chat._estimates_of_this_route().leaf_seconds_per_token
    rates.update(first=[pace, .0001], other=[1.0])
    sizes = _prepare(chat, _view(130))
    assert len(sizes) >= 2
    assert all(ceiling - 2000 < size <= ceiling for size in sizes)


def test_timeout_halves_the_next_piece_then_the_worker_pauses_at_the_floor(chat, provider):
    asked = []

    def fail(prompt):
        asked.append(tokens.count_tokens(prompt))
        raise TimeoutError("timed out")

    provider.result = fail
    view = _view(100)
    for _ in range(4):
        assert not _prepare(chat, view)
    assert asked[0] > 35_000
    assert 21_000 < asked[1] < 26_000
    assert not chat._summary_circuit_breaker.allows("prep:first")
    assert chat._summary_circuit_breaker.allows("first")


def test_size_rescue_teaches_later_pieces_and_turns_but_not_a_new_model(chat, provider):
    asked = []

    def small(prompt):
        asked.append(tokens.count_tokens(prompt))
        if asked[-1] > 28_000:
            raise ValueError("context_length_exceeded")
        return SUMMARY

    provider.result = small
    first = _prepare(chat, _view(85))
    assert first and asked[0] > 35_000
    more = _prepare(chat, _view(130))
    assert len(more) > len(first)
    assert max(asked[next(i for i, size in enumerate(asked) if size <= 28_000):]) <= 28_000
    chat._config.summary_model = "second"
    provider.result = SUMMARY
    assert _prepare(chat, _view(130))[0] > 35_000


@pytest.mark.parametrize("system", [False, True])
def test_picture_prefix_is_prepared_before_the_next_turn_crosses_the_threshold(chat, system):
    view = _view(0) if system else []
    for i in range(5):
        view.extend(_group(i, _picture(f"screen {i}" + PAD * 6, IMAGE_BYTES), user=f"look {i}"))
        view.append({"role": "assistant", "content": f"answer {i}" + PAD})
    sizes = _prepare(chat, view)
    assert len(sizes) == 1 and 8_000 < sizes[0] < 40_000
    prepared, = leaf_prep.ready_chain(chat._store.db_path, "conv", 0)
    assert without_span(prepared.summary) == SUMMARY
    assert len(prepared.covered_store_ids) % 4 in (0, 3)  # after an answer or a complete call and result


def test_first_retry_obeys_the_limit_just_learned_from_a_refusal(chat, provider):
    prompts = []

    def refuse_large_piece(prompt):
        prompts.append(prompt)
        if tokens.count_tokens(prompt) > 35_000:
            raise ValueError("context_length_exceeded")
        return SUMMARY

    provider.result = refuse_large_piece
    sizes = _prepare(chat, _view(130))
    assert 28_000 < sizes[0] <= 30_000
    assert "Now:" in prompts[0]
    # The worker learned a ceiling of three quarters of the first piece. The plain prefix fills it.
    retry = next(p for p in prompts if tokens.count_tokens(p) <= 35_000)
    assert "Now:" not in retry
    assert tokens.count_tokens(retry) <= 30_000
