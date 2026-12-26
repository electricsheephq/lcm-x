"""With a depth target the background starts as soon as one whole leaf lies above it, without harm to other chats."""

import threading

import pytest

from hermes_lcm import leaf_prep, tokens
from hermes_lcm.engine import LCMEngine
from tests.test_787_slice1_background_leaf_prep import SUMMARY, WINDOW, _turn_end, _view
from tests.test_787_slice1_background_leaf_prep import _isolated as _isolated
from tests.test_787_slice1_background_leaf_prep import provider as provider
from tests.test_prepared_pass_stops import ON
from tests.test_promote_before_condensation import clock as clock
from tests.test_promote_before_condensation import sweep as sweep


def _chat(engine, share):
    """A list of this share of the window."""
    turns = 1
    while tokens.count_messages_tokens(_view(turns)) < share * WINDOW:
        turns += 1
    return _view(turns)


@pytest.mark.parametrize(("ratio", "line"), [
    (0.0, 37_001), (0.7, 37_001),  # the low water of 39,000 decides, as before
    (0.6, 36_000), (0.5, 32_000), (0.3, 20_000),
])
def test_when_preparation_starts(sweep, ratio, line):
    """One whole leaf above the target, and never later than 15 % of the window under the trigger."""
    engine = sweep(leaves=64, **{**ON, "depth_target_ratio": ratio})
    view = _chat(engine, 0.6)
    _turn_end(engine, view, tokens_now=line - 1)
    assert not leaf_prep.status()["cached_leaves"]
    _turn_end(engine, view, tokens_now=line)
    assert leaf_prep.status()["cached_leaves"]


def test_without_merge_preparation_it_starts_as_before(sweep):
    engine = sweep(leaves=64, **{**ON, "background_merge_prep_enabled": False})
    view = _chat(engine, 0.6)
    _turn_end(engine, view, tokens_now=35_999)
    assert not leaf_prep.status()["cached_leaves"]
    _turn_end(engine, view, tokens_now=36_000)
    assert leaf_prep.status()["cached_leaves"]


def _another_turn(engine, seconds_ago):
    leaf_prep._LEAF_PREP._turn_ends[(str(engine._store.db_path), "another")] = leaf_prep.time.monotonic() - seconds_ago


@pytest.mark.parametrize(("seconds_ago", "calls"), [(None, 8), (601, 8), (0, 4)], ids=["alone", "long ago", "just now"])
@pytest.mark.parametrize("fails", [False, True])
def test_an_early_chat_leaves_half_of_the_calls_to_the_others(sweep, provider, seconds_ago, calls, fails):
    """Also when its last call fails and the summariser would try again."""
    engine = sweep(leaves=8, **ON)
    if seconds_ago is not None:
        _another_turn(engine, seconds_ago)
    asked = []

    def answer(prompt):
        asked.append(prompt)
        if fails and len(asked) == calls:
            raise RuntimeError("HTTP 503 upstream")
        return SUMMARY

    provider.result = answer
    _turn_end(engine, _chat(engine, 0.55))
    assert len(asked) == calls and leaf_prep.status()["cached_leaves"] == calls - fails
    if seconds_ago == 0 and not fails:
        _turn_end(engine, _chat(engine, 0.55), tokens_now=36_001)  # now it is near its own trigger
        assert len(asked) > calls


@pytest.mark.parametrize("quiet_share", [0.4, 0.55])
def test_two_quiet_chats_leave_enough_for_the_one_that_grows(sweep, provider, quiet_share):
    """It is below its own line when they spend the calls, and reaches its trigger before the call window is over."""
    first = sweep(leaves=8, **ON)
    second, grows = (LCMEngine(config=first._config) for _ in range(2))
    try:
        for name, engine in (("second", second), ("grows", grows)):
            engine.on_session_start(name, platform="telegram", context_length=WINDOW, conversation_id=name)
        _turn_end(grows, _chat(grows, 0.2), tokens_now=17_000)
        assert not provider.calls
        for engine in (first, second):
            _turn_end(engine, _chat(engine, quiet_share))
        assert len(provider.calls) == 4
        _turn_end(grows, _chat(grows, 0.7), tokens_now=36_001)
        assert len(provider.calls) == 8
        assert len(leaf_prep.ready_chain(grows._store.db_path, "grows", 0)) == 4
    finally:
        for engine in (second, grows):
            engine.shutdown()


def test_a_chat_near_its_trigger_goes_first(sweep, provider, monkeypatch):
    """The early chat gives the worker back after the piece it is making. The early ones go on when the other is done."""
    early, second, near = (sweep(leaves=64, **ON) for _ in range(3))
    started, release, order, prep = threading.Event(), threading.Event(), [], leaf_prep._LEAF_PREP
    prepare = prep._prepare
    monkeypatch.setattr(prep, "_prepare", lambda job: order.append(job.db_path) or prepare(job))

    def answer(_prompt):
        started.set()
        assert release.wait(20)
        return SUMMARY

    provider.result = answer
    for engine, share in ((early, 0.55), (second, 0.55), (near, 0.7)):
        view = _chat(engine, share)
        engine.ingest(view)
        engine.last_prompt_tokens = tokens.count_messages_tokens(view)
        engine._prepare_leaves_after_turn(view)
        assert started.wait(20)
    release.set()
    assert prep.wait_idle(20)
    ready = [len(leaf_prep.ready_chain(engine._store.db_path, "conv", 0)) for engine in (early, second, near)]
    assert min(ready) > 1
    assert order == [str(engine._store.db_path) for engine in (early, near, second, early)]


@pytest.mark.parametrize(("settings", "room"), [
    ({}, 32), ({"background_merge_prep_enabled": False}, 16), ({"depth_target_ratio": 0.0}, 16), ({"depth_target_ratio": 0.7}, 16),
], ids=["starts early", "without merges", "without a target", "a target over the low water"])
def test_room_from_the_trigger_to_a_low_target(sweep, settings, room):
    """More room only where preparation starts early; otherwise a chat pays for as many leaves as before."""
    engine = sweep(leaves=64, **{**ON, "depth_target_ratio": 0.1, **settings})
    _turn_end(engine, _chat(engine, 1.6), tokens_now=5 * WINDOW)
    assert leaf_prep.status()["cached_leaves"] == room
