"""#1145: a conversation whose prepared leaves are refused in two passes in a row prepares one leaf at a time
until a pass uses one. The passes, the refusals and the worker are the real ones; only the model stands in."""

from __future__ import annotations

import logging
import threading
from types import SimpleNamespace

import pytest

import hermes_lcm.leaf_prep as leaf_prep
import hermes_lcm.tokens as tokens
from tests import test_787_slice1_background_leaf_prep as prep_cases
from tests.test_787_slice1_background_leaf_prep import PAD, _crossing_view, _turn_end

_isolated, engine, provider = prep_cases._isolated, prep_cases.engine, prep_cases.provider


def _grow_over_the_trigger(engine, view: list[dict], name: str) -> list[dict]:
    view, turn = list(view), 0
    while tokens.count_messages_tokens(view) <= engine.threshold_tokens:
        view += [
            {"role": "user", "content": f"[{name}{turn}] user turn{PAD}"},
            {"role": "assistant", "content": f"reply to {name}{turn}{PAD}"},
        ]
        turn += 1
    return view


def test_passes_that_never_look_at_the_leaves_count_too(tmp_path, provider, _isolated):
    # A cap on the assembled prompt under the trigger makes every compaction a forced overflow pass.
    engine = prep_cases._engine(tmp_path, max_assembly_tokens=44_000)
    try:
        view, seen = [{"role": "system", "content": "system prompt"}], []
        for name in ("a", "b", "c", "d"):
            view, waiting, used = _round(engine, _isolated, view, name, refuse=False)
            seen.append((waiting, used))
        assert all(waiting >= 4 and not used for waiting, used in seen[:2])
        assert seen[2:] == [(1, 0), (1, 0)] and _isolated.status()["brake_trips"] == 1
        assert _isolated.counters["rejected_host_unit_split"] == 0 < _isolated.counters["rejected_frontier_moved"]
    finally:
        engine.shutdown()


def _round(engine, prep, view, name: str, *, refuse: bool) -> tuple[list[dict], int, int]:
    """Grow the chat, end the turn, compact. Returns the new list, the leaves that waited and the leaves used."""
    view = _grow_over_the_trigger(engine, view, name)
    _turn_end(engine, view)
    waiting, used = prep.status()["cached_leaves"], prep.counters["promoted"]
    if refuse:  # a changed summary route refuses every waiting leaf, whatever the host shows
        engine._config.summary_model = f"model-{name}"
    view = engine.compress(view, current_tokens=tokens.count_messages_tokens(view))
    return view, waiting, prep.counters["promoted"] - used


def test_two_refused_passes_leave_one_leaf_a_pass_until_one_is_used(engine, provider, _isolated, caplog):
    caplog.set_level(logging.INFO, logger="hermes_lcm.leaf_prep")
    view = [{"role": "system", "content": "system prompt"}]
    seen = []
    for name, refuse in (("a", True), ("b", True), ("c", True), ("d", False), ("e", False)):
        view, waiting, used = _round(engine, _isolated, view, name, refuse=refuse)
        seen.append((waiting, used))
        assert _isolated.status()["brake_trips"] == (0 if name == "a" else 1)

    assert [used for _waiting, used in seen[:3]] == [0, 0, 0]
    assert seen[0][0] >= 4 and seen[1][0] >= 4  # the first refusal changes nothing
    assert seen[2][0] == 1  # refused twice: one leaf waits
    assert seen[3] == (1, 1)  # still one, and this pass uses it
    assert seen[4][0] >= 4 and seen[4][1] >= 4  # full preparation again
    lines = [r.message for r in caplog.records if "preparation brake" in r.message]
    assert len(lines) == 2 and "brake on" in lines[0] and "brake released" in lines[1]


def test_more_turns_before_the_pass_prepare_no_second_leaf(engine, provider, _isolated):
    view = [{"role": "system", "content": "system prompt"}]
    for name in ("a", "b"):
        view, _waiting, _used = _round(engine, _isolated, view, name, refuse=True)
    calls = provider.on("lcm-leaf-prep")
    view = _grow_over_the_trigger(engine, view, "c")
    for turn in range(4):
        _turn_end(engine, view)
        view = view + [{"role": "user", "content": f"[late{turn}]{PAD}"}, {"role": "assistant", "content": f"ok{PAD}"}]
    assert provider.on("lcm-leaf-prep") == calls + 1 and _isolated.status()["cached_leaves"] == 1


def test_a_pass_that_uses_a_leaf_and_refuses_the_rest_is_no_refused_pass(_isolated):
    key = ("db", "conv")
    for _ in range(3):
        with leaf_prep.compress_in_flight(_On):
            leaf_prep.promoted("db", "conv", object())
            leaf_prep.reject("db", "conv", [], "host_unit_split")
    assert _isolated._leaf_limit(key) == leaf_prep._PER_CONVERSATION


def test_a_pass_that_refuses_first_and_then_uses_a_leaf_is_no_refused_pass(_isolated):
    for _ in range(3):
        with leaf_prep.compress_in_flight(_On):
            leaf_prep.reject("db", "conv", [], "host_unit_split")
            leaf_prep.promoted("db", "conv", object())
    assert not _isolated._refused_passes


@pytest.mark.parametrize("between", ["nothing_waiting", "another_chat"])
def test_only_passes_with_a_waiting_leaf_count(_isolated, between):
    def refuse(conversation):
        with leaf_prep.compress_in_flight(_On):
            leaf_prep.reject("db", conversation, [], "host_unit_split")
            leaf_prep.reject("db", conversation, [], "host_unit_split")  # the same pass counts once

    refuse("conv")
    assert _isolated._leaf_limit(("db", "conv")) == leaf_prep._PER_CONVERSATION
    if between == "nothing_waiting":
        with leaf_prep.compress_in_flight(_On):
            pass
    else:
        refuse("other")
        assert _isolated._leaf_limit(("db", "conv")) == leaf_prep._PER_CONVERSATION
    refuse("conv")
    assert _isolated._leaf_limit(("db", "conv")) == 1
    assert _isolated._leaf_limit(("db", "other")) == leaf_prep._PER_CONVERSATION


def test_the_brake_survives_a_shutdown_on_the_same_store_and_its_table_is_bounded(_isolated):
    for _ in range(2):
        with leaf_prep.compress_in_flight(_On):
            leaf_prep.reject("db", "conv", [], "host_unit_split")
    leaf_prep.discard("db")
    assert _isolated._leaf_limit(("db", "conv")) == 1
    for number in range(2 * leaf_prep._PER_PROCESS):
        with leaf_prep.compress_in_flight(_On):
            leaf_prep.reject("db", f"other{number}", [], "host_unit_split")
    assert len(_isolated._refused_passes) == leaf_prep._PER_PROCESS
    assert ("db", f"other{number}") in _isolated._refused_passes  # the oldest entries go
    assert ("db", "conv") not in _isolated._refused_passes


def test_a_compaction_inside_another_keeps_the_outer_count(_isolated):
    for _ in range(2):
        with leaf_prep.compress_in_flight(_On):
            leaf_prep.reject("db", "outer", [], "host_unit_split")
            with leaf_prep.compress_in_flight(_On):
                leaf_prep.reject("db", "inner", [], "host_unit_split")
            leaf_prep.reject("db", "outer", [], "host_unit_split")
    assert dict(_isolated._refused_passes) == {("db", "outer"): 2, ("db", "inner"): 2}
    assert _isolated._pass.used is None and _isolated._compressing == 0


def test_two_compactions_at_once_count_apart(_isolated):
    inside, leave = threading.Event(), threading.Event()

    def other_thread():
        with leaf_prep.compress_in_flight(_On):
            inside.set()
            assert leave.wait(10)
            leaf_prep.promoted("db", "conv", object())

    thread = threading.Thread(target=other_thread)
    with leaf_prep.compress_in_flight(_On):
        thread.start()
        assert inside.wait(10)
        leaf_prep.reject("db", "conv", [], "host_unit_split")
    # The other pass still runs and has used nothing yet; this one refused.
    assert dict(_isolated._refused_passes) == {("db", "conv"): 1}
    leave.set()
    thread.join(10)
    assert not thread.is_alive() and not _isolated._refused_passes


def test_only_a_chain_with_nothing_left_to_use_counts_as_passed_over(_isolated):
    first, second, far = (SimpleNamespace(start_frontier=start, covered_end=end) for start, end in ((0, 5), (5, 9), (20, 30)))
    _isolated._cache[("db", "conv")] = [first, second, far]
    assert _isolated.ready_chain("db", "conv", 5) == [second]  # a pass used the first; the second still waits
    assert not _isolated._refused_passes and _isolated.counters["rejected_frontier_moved"] == 2
    assert _isolated.ready_chain("db", "conv", 9) == []
    assert dict(_isolated._refused_passes) == {("db", "conv"): 1}


def test_a_pass_whose_count_fails_still_wakes_the_worker(_isolated, monkeypatch):
    woken = []
    monkeypatch.setattr(_isolated, "settle_pass", lambda _used: 1 / 0)
    monkeypatch.setattr(_isolated._condition, "notify_all", lambda: woken.append(1))
    with pytest.raises(ZeroDivisionError), leaf_prep.compress_in_flight(_On):
        pass
    assert woken and _isolated._compressing == 0


def test_the_same_chat_name_in_another_store_is_another_chat(_isolated):
    for _ in range(2):
        with leaf_prep.compress_in_flight(_On):
            leaf_prep.reject("db", "conv", [], "host_unit_split")
    assert _isolated._leaf_limit(("db", "conv")) == 1
    assert _isolated._leaf_limit(("other-db", "conv")) == leaf_prep._PER_CONVERSATION


class _On:
    background_leaf_prep_enabled = True


def test_a_job_that_waits_for_the_end_of_the_compaction_finds_the_brake_on(engine, provider, _isolated, monkeypatch):
    """The end of the compaction wakes the worker, and by then the refusal counts. The refused leaves don't come back from
    their file, which still holds them at that moment."""
    view = _crossing_view(engine)
    _turn_end(engine, view)
    key, settle = (str(engine._store.db_path), "conv"), _isolated.settle_pass
    chain = leaf_prep.ready_chain(*key, 0)
    assert len(chain) > 1
    calls = provider.on("lcm-leaf-prep")
    _isolated._refused_passes[key] = 1
    locked = []  # the woken worker can't look at the brake before this pass is counted
    monkeypatch.setattr(_isolated, "settle_pass", lambda used: (locked.append(_isolated._condition._is_owned()), settle(used)))
    with leaf_prep.compress_in_flight(_On):
        leaf_prep.reject(*key, chain, "host_unit_split")
        engine._prepare_leaves_after_turn(view)  # another agent of the same chat ends its turn just now
        assert not leaf_prep.ready_chain(*key, 0)
    assert locked == [True] and _isolated.wait_idle(60)
    assert provider.on("lcm-leaf-prep") == calls + 1  # made again, not read from the file
    assert len(leaf_prep.ready_chain(*key, 0)) == 1 and _isolated.counters["brake_trips"] == 1


def test_two_overtaken_pieces_pause_only_this_chat_until_a_longer_pause(engine, provider, _isolated, monkeypatch):
    now = [1000.]
    monkeypatch.setattr(leaf_prep.time, "monotonic", lambda: now[0])
    key = str(engine._store.db_path), engine._conversation_id
    view = _crossing_view(engine)
    _isolated.turn_ended(key)
    for _ in range(2):
        now[0] += 12
        engine.note_turn_started()
        _turn_end(engine, view)
        assert _isolated.has_cached_leaf(*key, None)
        assert not _isolated.ready_chain(*key, 99999)
    provider.calls.clear()
    now[0] += 12
    engine.note_turn_started()
    now[0] += 37  # time spent in the foreground is not time the worker could have used
    _turn_end(engine, view)
    assert not provider.calls
    now[0] += 45
    with _isolated._condition:  # Wake the timer without starting another turn.
        _isolated._condition.notify_all()
    assert _isolated.wait_idle(10) and provider.calls
    assert key not in _isolated._overtaken and _isolated.has_cached_leaf(*key, None)
    provider.calls.clear()
    _isolated._cache.pop(key, None)
    engine.note_turn_started()
    _turn_end(engine, view)
    assert provider.calls and _isolated.has_cached_leaf(*key, None)


def test_a_long_turn_after_a_fast_reply_keeps_the_chat_paused(engine, provider, _isolated, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(leaf_prep.time, "monotonic", lambda: now[0])
    key = str(engine._store.db_path), engine._conversation_id
    view = _crossing_view(engine)
    _isolated.turn_ended(key)
    for _ in range(2):
        now[0] += 12
        engine.note_turn_started()
        _turn_end(engine, view)
        assert _isolated.has_cached_leaf(*key, None)
        assert not _isolated.ready_chain(*key, 99999)
    provider.calls.clear()
    _turn_end(engine, view)  # park a waiting job while already paused
    assert key in _isolated._jobs
    active = SimpleNamespace(key=key, dropped=False)
    _isolated._job = active
    try:
        now[0] += 5  # shorter than the 18s pause
        engine.note_turn_started()
        assert key not in _isolated._jobs and active.dropped
    finally:
        _isolated._job = None
    now[0] += 60  # turn outlasts the pause
    with _isolated._condition:
        _isolated._condition.notify_all()
    assert _isolated.wait_idle(10) and not provider.calls
    assert key in _isolated._overtaken


def test_worker_discovers_the_second_late_piece_inside_the_job(engine, provider, _isolated, monkeypatch):
    key = str(engine._store.db_path), engine._conversation_id
    view = _crossing_view(engine)
    _isolated.turn_ended(key)
    engine.note_turn_started()
    _turn_end(engine, view)
    assert _isolated.has_cached_leaf(*key, None)
    _isolated._passed_over(key)
    ready = _isolated.ready_chain
    # The worker, not compress(), can be the first to look again after the frontier advances.
    monkeypatch.setattr(_isolated, "ready_chain", lambda db, chat, start: ready(db, chat, 99999))
    provider.calls.clear()
    _turn_end(engine, view)
    assert _isolated._overtaken[key] == 2
    assert not provider.calls


def test_ten_minutes_always_releases_a_paused_chat(_isolated, monkeypatch):
    key = ("db", "conversation")
    _isolated._idle_gaps[key] = 3600
    _isolated._overtaken[key] = 2
    _isolated._turn_ends[key] = 100
    monkeypatch.setattr("hermes_lcm.leaf_prep.time.monotonic", lambda: 700)
    _isolated.turn_started(key)
    assert key not in _isolated._overtaken
