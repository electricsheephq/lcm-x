"""With a depth target the background starts as soon as one whole leaf lies above it, without harm to other chats."""

import contextvars
import threading
import time
from types import SimpleNamespace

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
        assert release.wait(60)
        return SUMMARY

    provider.result = answer
    for engine, share in ((early, 0.55), (second, 0.55), (near, 0.7)):
        view = _chat(engine, share)
        engine.ingest(view)
        engine.last_prompt_tokens = tokens.count_messages_tokens(view)
        engine._prepare_leaves_after_turn(view)
        assert started.wait(60)
    release.set()
    assert prep.wait_idle(60)
    ready = [len(leaf_prep.ready_chain(engine._store.db_path, "conv", 0)) for engine in (early, second, near)]
    assert min(ready) > 1
    assert order == [str(engine._store.db_path) for engine in (early, near, second, early)]


@pytest.fixture
def during_a_call(sweep, provider):
    """Start the preparation of a chat, do something while its first call of this kind runs, and see what it makes."""
    others = []

    def make(kind, action, fails=False, share=0.6):
        asked, waits, release, prep = [], threading.Event(), threading.Event(), leaf_prep._LEAF_PREP
        engine = sweep(leaves=64, **ON)
        others.append(LCMEngine(config=engine._config))
        others[-1].on_session_start("other", platform="telegram", context_length=WINDOW, conversation_id="other")
        others[-1]._prepare_leaves_after_turn([])  # its last turn was too small to prepare anything

        def answer(prompt):
            what = "merge" if "group " in prompt or "Earlier" in prompt else "leaf"
            asked.append(what)
            if what == kind and not waits.is_set():
                waits.set()
                assert release.wait(60)
                if fails:
                    raise RuntimeError("HTTP 503 upstream")
            return SUMMARY

        provider.result = answer
        view = _chat(engine, share)
        engine.ingest(view)
        engine.last_prompt_tokens = tokens.count_messages_tokens(view)
        engine._prepare_leaves_after_turn(view)
        assert waits.wait(60)
        afterwards = action(engine, others[-1]) if action else None
        so_far = len(asked)
        release.set()
        if afterwards:
            with prep._condition:
                assert prep._condition.wait_for(lambda: prep._jobs and not prep._running, 60)
            threading.Event().wait(0.1)
            assert len(asked) == so_far
            afterwards()
        with prep._condition:
            assert prep._condition.wait_for(lambda: not prep._jobs and not prep._running, 60)
        key = str(engine._store.db_path), "conv"
        return len(prep._cache.get(key, ())), len(prep._merges.get(key, ())), asked, so_far

    yield make
    for other in others:
        other.shutdown()


def _turn_in_the_other_chat(*_engines):
    prep = leaf_prep._LEAF_PREP
    prep.mark_turn("other", "t", active=True)
    return lambda: prep.mark_turn("other", "t")


def _compaction_in_the_other_chat(_engine, other):
    running = leaf_prep.compress_in_flight(other._config)
    running.__enter__()
    return running.__exit__


@pytest.mark.parametrize("fails", [False, True], ids=["", "the call fails"])
@pytest.mark.parametrize("kind", ["leaf", "merge"])
@pytest.mark.parametrize("what", [_turn_in_the_other_chat, _compaction_in_the_other_chat])
def test_it_goes_on_after_a_turn_in_another_chat(during_a_call, monkeypatch, what, kind, fails):
    undisturbed = during_a_call(kind, None, fails)
    prep, prepare = leaf_prep._LEAF_PREP, leaf_prep._LEAF_PREP._prepare

    def counted(job):
        counted.calls += 1
        prepare(job)

    counted.calls = 0
    monkeypatch.setattr(prep, "_prepare", counted)
    leaves, merges, _asked, _ = during_a_call(kind, what, fails)
    assert undisturbed[0] > 1 and undisturbed[1] > 1
    assert counted.calls == 2  # it waits for the end and doesn't try again and again
    assert leaves == undisturbed[0] and merges >= undisturbed[1] - fails


def test_it_goes_on_when_the_turn_ends_between_the_leaves_and_the_merges(during_a_call, monkeypatch):
    """The merges don't begin then, and what is left of the leaves is made without a new turn of the chat."""
    undisturbed = during_a_call("leaf", None)
    prep, prepare_on = leaf_prep._LEAF_PREP, leaf_prep._LEAF_PREP._prepare_on

    def then_the_turn_ends(job, conn):
        prepare_on(job, conn)
        prep.mark_turn("other", "t")

    monkeypatch.setattr(prep, "_prepare_on", then_the_turn_ends)
    leaves, merges, asked, _ = during_a_call("leaf", lambda *_: prep.mark_turn("other", "t", active=True))
    assert (leaves, merges) == undisturbed[:2] and leaves > 1
    assert asked.index("merge") == leaves


def test_an_agent_that_changed_its_home_still_counts_as_open(during_a_call):
    """With a database path in the settings it keeps its store. Its next turn registers it again."""
    def changes(engine, other):
        engine._reset_profile_runtime_state()
        engine.on_session_start("S", platform="telegram", context_length=WINDOW, conversation_id="conv")
        view = _chat(engine, 0.6)
        engine.ingest(view)
        engine.last_prompt_tokens = tokens.count_messages_tokens(view)
        engine._prepare_leaves_after_turn(view)
        other.shutdown()

    assert during_a_call("leaf", changes)[0] == during_a_call("leaf", None)[0]


@pytest.fixture
def later(clock):
    """Move the clock; the worker would wake by itself at that time."""
    prep = leaf_prep._LEAF_PREP

    def move(seconds=601):
        clock.offset += seconds
        with prep._condition:
            prep._condition.notify_all()
        assert prep.wait_idle(60)
        return leaf_prep.status()
    return move


def _all_its_calls(sweep, provider, **settings):
    """What a chat at 60 % prepares when the calls don't run out."""
    engine, asked = sweep(leaves=64, **{**ON, **settings}), []
    provider.result = lambda prompt: asked.append(prompt) or SUMMARY
    view = _chat(engine, 0.6)
    _turn_end(engine, view, tokens_now=35_000)
    state = leaf_prep.status()
    engine.shutdown()
    return sorted(asked), (state["cached_leaves"], state["cached_merges"])


@pytest.mark.parametrize("others", [False, True], ids=["alone", "another chat with turns"])
def test_a_quiet_chat_goes_on_when_there_are_calls_again(sweep, provider, later, others):
    """Without a turn of its own, until all is ready. Nothing is asked twice, and no more than the limit in a window."""
    all_asked, all_ready = _all_its_calls(sweep, provider)
    engine, asked, prep = sweep(leaves=4, **ON), [], leaf_prep._LEAF_PREP
    provider.result = lambda prompt: asked.append((prompt, leaf_prep.time.monotonic())) or SUMMARY
    if others:
        _another_turn(engine, 0)
    _turn_end(engine, _chat(engine, 0.6), tokens_now=35_000)  # an early one: it leaves half of them to the others
    for _ in range(400):
        if not prep._jobs:
            break
        if others:
            prep.mark_turn("another", "t", active=True)
            later(10)
            _another_turn(engine, 0)
            prep.mark_turn("another", "t")
        state = later(10)
    assert not prep._jobs and sorted(prompt for prompt, _ in asked) == all_asked
    assert (state["cached_leaves"], state["cached_merges"]) == all_ready
    assert max(sum(0 <= at - start < 600 for _, at in asked) for _, start in asked) == (2 if others else 4)
    assert asked[-1][1] - asked[0][1] > 1800


def test_merges_that_may_never_have_a_call_wait_for_none(sweep, provider, later):
    engine = sweep(leaves=1, **ON)  # one call per window, which belongs to the leaves
    _turn_end(engine, _chat(engine, 0.9))
    engine._config.depth_target_ratio = 0.0
    for _ in range(40):
        if not leaf_prep._LEAF_PREP._jobs:
            break
        later()
    assert not leaf_prep._LEAF_PREP._jobs


@pytest.mark.parametrize("limit", [1, 2, 5])
def test_a_model_that_never_answers_is_not_asked_for_ever(sweep, provider, later, limit):
    """A job that waits comes back to a summary that failed or found no call for its next try: once."""
    engine, asked = sweep(leaves=limit, **ON), []
    provider.result = lambda prompt: asked.append(prompt) or ""
    _turn_end(engine, _chat(engine, 0.6))
    for _ in range(12):
        later()
    assert 0 < len(asked) <= 8 and not leaf_prep._LEAF_PREP._jobs  # one leaf and one merge, twice, at two levels


def test_a_waiting_job_ends_when_its_chat_goes_on(sweep, provider, later):
    engine, asked = sweep(leaves=2, **ON), []
    provider.result = lambda prompt: (threading.current_thread().name == "lcm-leaf-prep" and asked.append(prompt)) or SUMMARY
    view = _chat(engine, 0.9)
    _turn_end(engine, view)
    assert len(asked) == 2 and leaf_prep._LEAF_PREP._jobs
    engine.compress(view, current_tokens=tokens.count_messages_tokens(view))
    later()
    assert len(asked) == 2 and not leaf_prep._LEAF_PREP._jobs


def test_a_quota_stop_in_another_chat_only_delays(sweep, provider, later):
    all_asked, _ = _all_its_calls(sweep, provider)
    engine, asked = sweep(leaves=64, **ON), []
    provider.result = lambda prompt: asked.append(prompt) or SUMMARY
    prep = leaf_prep._LEAF_PREP
    prep._quota_until[str(engine._hermes_home), str(engine._store.db_path)] = leaf_prep.time.monotonic() + 1800
    _turn_end(engine, _chat(engine, 0.6), tokens_now=35_000)
    later()
    assert not asked and prep._jobs
    later(1800)
    assert sorted(asked) == all_asked and not prep._jobs


def test_an_early_chat_does_not_give_way_to_a_job_that_waits_for_calls():
    prep = leaf_prep._LeafPrep()
    early, near = SimpleNamespace(early=True, interrupted=False), SimpleNamespace(early=False, again_at=0.0)
    prep._jobs["near"] = near
    assert prep._gives_way(early)
    early.interrupted, near.again_at = False, leaf_prep.time.monotonic() + 60
    assert not prep._gives_way(early)


def test_a_turn_whose_end_nobody_reports_ends_with_its_mark(during_a_call, clock):
    def begins(*_engines):
        leaf_prep._LEAF_PREP.mark_turn("other", "t", active=True)
        return later

    def later():
        clock.offset += leaf_prep._TURN_MARK_MAX_SECONDS
        with leaf_prep._LEAF_PREP._condition:  # the real clock would have waked it
            leaf_prep._LEAF_PREP._condition.notify_all()

    assert during_a_call("leaf", begins)[0] == during_a_call("leaf", None)[0]


def test_the_worker_wakes_when_a_mark_runs_out(monkeypatch):
    prep, ran = leaf_prep._LeafPrep(), threading.Event()
    monkeypatch.setattr(prep, "_prepare", lambda _job: ran.set())
    prep._turns["other", "t"] = time.monotonic() + 0.5
    assert prep.enqueue(SimpleNamespace(db_path="db", key=("db", "chat"), generation=0, merge_plan=(), early=False,
                                        interrupted=False, again_at=0.0, context=contextvars.copy_context()))
    assert not ran.wait(0.2) and ran.wait(10)


@pytest.mark.parametrize(("who", "goes_on"), [("another chat", True), ("a second agent of the chat", True), ("the chat", False),
                                               ("everybody", False)])
def test_whose_end_ends_a_preparation(during_a_call, who, goes_on):
    """A cron job, a subagent or another chat ends: nothing of this chat is dropped. Its own end, and the last one's, stop it."""
    def ends(engine, other):
        if who == "a second agent of the chat":
            other.on_session_start("S", platform="telegram", context_length=WINDOW, conversation_id="conv")
        if who in ("another chat", "a second agent of the chat", "everybody"):
            other.shutdown()
        if who in ("the chat", "everybody"):
            engine.shutdown()

    leaves, merges, asked, so_far = during_a_call("leaf", ends)
    if goes_on:
        assert (leaves, merges) == during_a_call("leaf", None)[:2] and leaves > 1
    else:
        assert leaves == merges == 0 and len(asked) == so_far == 1


def test_the_waiting_job_of_another_chat_stays_when_an_agent_ends(during_a_call):
    def ends(engine, other):
        view = _chat(other, 0.6)
        other.ingest(view)
        other.last_prompt_tokens = tokens.count_messages_tokens(view)
        other._prepare_leaves_after_turn(view)
        engine.shutdown()
        ends.path = str(other._store.db_path)

    during_a_call("leaf", ends)
    assert len(leaf_prep.ready_chain(ends.path, "other", 0)) > 1


def test_a_chat_that_ends_takes_its_waiting_job_along(during_a_call):
    def ends(_engine, other):
        view = _chat(other, 0.6)
        other.ingest(view)
        other.last_prompt_tokens = tokens.count_messages_tokens(view)
        other._prepare_leaves_after_turn(view)
        assert leaf_prep.status()["queued_jobs"] == 1
        other.shutdown()
        ends.path = str(other._store.db_path)

    assert during_a_call("leaf", ends)[0] > 1
    assert not leaf_prep.ready_chain(ends.path, "other", 0)


def test_an_early_chat_gives_the_worker_back_between_two_merges(during_a_call, sweep):
    """The other chat is near its trigger. Its pieces come before the second merge of the early one."""
    near = sweep(leaves=64, **ON)

    def comes(*_engines):
        view = _chat(near, 0.7)
        near.ingest(view)
        near.last_prompt_tokens = tokens.count_messages_tokens(view)
        near._prepare_leaves_after_turn(view)

    leaves, merges, asked, so_far = during_a_call("merge", comes, share=0.55)
    assert merges > 1 and asked[so_far] == "leaf"


@pytest.mark.parametrize("other_chat", [False, True])
def test_early_merges_leave_the_calls_of_other_chats(sweep, provider, monkeypatch, other_chat):
    """Merges that go first may take every call of an ordinary job, not those that an early one leaves to the others."""
    monkeypatch.setattr(leaf_prep._LEAF_PREP, "_merges_go_first", lambda _job: True)
    engine = sweep(leaves=4, **ON)
    if other_chat:
        _another_turn(engine, 0)
    _turn_end(engine, _chat(engine, 0.55))
    assert len(provider.calls) == (2 if other_chat else 4)


@pytest.mark.parametrize(("settings", "room"), [
    ({}, 32), ({"background_merge_prep_enabled": False}, 16), ({"depth_target_ratio": 0.0}, 16), ({"depth_target_ratio": 0.7}, 16),
], ids=["starts early", "without merges", "without a target", "a target over the low water"])
def test_room_from_the_trigger_to_a_low_target(sweep, settings, room):
    """More room only where preparation starts early; otherwise a chat pays for as many leaves as before."""
    engine = sweep(leaves=64, **{**ON, "depth_target_ratio": 0.1, **settings})
    _turn_end(engine, _chat(engine, 1.6), tokens_now=5 * WINDOW)
    assert leaf_prep.status()["cached_leaves"] == room
