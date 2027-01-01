"""#3443: background preparation's own spend guard is a sliding-window rate limit, not a breaker.

At the limit the worker's guard refuses until the oldest call leaves the window; it starts no backoff and keeps
the window. A call exactly ``window_seconds`` old still counts (``_prune`` keeps ``t >= now - window``). The
foreground guard still trips and backs off, and a provider quota stop keeps its own backoff
(``test_prep_yields_to_turns.test_quota_stop_and_resume``).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from hermes_lcm import escalation, leaf_prep, tokens
from hermes_lcm.config import LCMConfig
from hermes_lcm.escalation import SummarySpendGuard
from tests import test_787_slice1_background_leaf_prep as prep_cases
from tests import test_prepared_merges_worker as merge_cases
from tests.test_787_slice1_background_leaf_prep import _crossing_view, _guard_job, _turn_end, _view

_isolated, engine, provider = prep_cases._isolated, prep_cases.engine, prep_cases.provider
prep, make_engine, worker, model = merge_cases.prep, merge_cases.make_engine, merge_cases.worker, merge_cases.model

HELD_LINE = "LCM background preparation held by its spend guard"


def _reserve(guard, t):
    """One attempt; allows, remaining and try_record_call must agree at every instant."""
    allowed, room = guard.allows(now=t), guard.remaining(now=t)
    assert allowed is (room > 0)
    reserved = guard.try_record_call(now=t)
    assert reserved is allowed
    return reserved


def test_worker_guard_refuses_at_the_limit_and_frees_one_call_per_aged_call(_isolated):
    guard = _isolated._guard(_guard_job("A", max_calls=8))
    assert (guard.max_calls, guard.window_seconds, guard.backoff_seconds) == (8, 600.0, 1800.0)
    t0 = 1000.0
    assert all(_reserve(guard, t0 + i) for i in range(8))
    assert not _reserve(guard, t0 + 7)  # the ninth
    assert guard._backoff_until == 0.0 and len(guard._calls) == 8  # no backoff, the window is kept
    # The oldest call is exactly window_seconds old: it still counts.
    assert not _reserve(guard, t0 + 600) and guard.remaining(now=t0 + 600) == 0
    # Older than the window: exactly one more call reserves (the next one is exactly window_seconds old).
    assert _reserve(guard, t0 + 601)
    assert not _reserve(guard, t0 + 601)
    assert guard._backoff_until == 0.0


def test_worker_guard_never_passes_its_limit_over_any_window(_isolated):
    guard = _isolated._guard(_guard_job("B", max_calls=8))
    t0 = 1000.0
    attempts = (
        [t0 + i for i in range(10)]  # a burst
        + [t0 + 595 + i for i in range(10)]  # across the first calls' window edge
        + [t0 + 1000 + 100 * i for i in range(10)]  # spread out, up to 1,900 s
    )
    accepted = [t for t in attempts if _reserve(guard, t)]
    assert len(attempts) == 30
    assert accepted == [t0 + i for i in range(8)] + [t0 + 601 + i for i in range(4)] + attempts[20:]
    for start in accepted:  # every closed span of window_seconds holds at most max_calls
        assert sum(1 for t in accepted if start <= t <= start + 600) <= 8
    assert guard._backoff_until == 0.0


def test_a_restarted_process_starts_an_empty_worker_window(_isolated):
    guard = _isolated._guard(_guard_job("C", max_calls=8))
    assert all(guard.try_record_call(now=1000.0 + i) for i in range(8))
    restarted = leaf_prep._LeafPrep()  # the guard lives in memory only
    assert restarted._guard(_guard_job("C", max_calls=8)).remaining(now=1010.0) == 8


def test_the_foreground_and_default_guards_still_trip_and_back_off(engine):
    for guard in (SummarySpendGuard(), engine._summary_spend_guard, engine._rollup_spend_guard):
        t0 = 1000.0
        for i in range(guard.max_calls):
            assert guard.try_record_call(now=t0 + i)
        assert guard._backoff_until == t0 + guard.max_calls - 1 + guard.backoff_seconds
        assert guard._calls == []
        assert not guard.allows(now=t0 + guard.window_seconds + guard.max_calls)  # backing off, window aged
        assert guard.remaining(now=t0 + guard.window_seconds + guard.max_calls) == 0


def test_a_held_job_counts_once_logs_once_per_window_and_stays_retriable(
    engine, provider, _isolated, monkeypatch, caplog
):
    now = SimpleNamespace(value=100.0)
    for module in (leaf_prep, escalation):
        monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: now.value))
    caplog.set_level("INFO", logger=leaf_prep.__name__)
    engine._config.background_leaf_prep_max_calls = 2
    view = _crossing_view(engine)

    def held_lines():
        return [r for r in caplog.records if r.message.startswith(HELD_LINE)]

    _turn_end(engine, view)
    assert provider.on("lcm-leaf-prep") == 2
    status = _isolated.status()
    assert (status["prepared"], status["held_by_spend_guard"]) == (2, 1)
    assert [(r.levelname, r.message) for r in held_lines()] == [
        ("INFO", f"{HELD_LINE}: conversation=conv max_calls=2 window_seconds=600")
    ]

    now.value += 300  # the same window: the next job is held again, counted, not logged
    _turn_end(engine, view)
    status = _isolated.status()
    assert provider.on("lcm-leaf-prep") == 2 and status["held_by_spend_guard"] == 2
    assert len(held_lines()) == 1
    assert (status["failed"], status["wasted"], status["jobs_superseded"]) == (0, 0, 1)  # the first job was still waiting
    assert status["cached_leaves"] == 2  # nothing held back is dropped

    now.value += 301  # both calls aged out: the next enqueue tries again, with no backoff to wait out
    _turn_end(engine, view)
    status = _isolated.status()
    assert provider.on("lcm-leaf-prep") == 4 and status["prepared"] == 4
    assert status["failed"] == 0
    assert status["held_by_spend_guard"] == 3  # full again: held, and a new window logs again
    assert len(held_lines()) == 2
    assert not any("spend guard tripped" in r.message for r in caplog.records)


def test_foreground_compacts_while_the_worker_is_held(engine, provider, _isolated):
    engine._config.background_leaf_prep_max_calls = 1
    view = _crossing_view(engine)
    _turn_end(engine, view)
    assert _isolated.status()["held_by_spend_guard"] == 1
    worker_guard = next(guard for _shape, guard in _isolated._spend_guards.values())
    assert not worker_guard.allows()
    before = provider.on("MainThread")
    result = engine.compress(view, current_tokens=tokens.count_messages_tokens(view))
    assert provider.on("MainThread") > before  # the foreground still spends on its own guard
    assert tokens.count_messages_tokens(result) < tokens.count_messages_tokens(view)
    assert not worker_guard.allows()


def test_a_held_job_counts_once_when_both_steps_hold(make_engine, worker, prep, model, monkeypatch):
    engine = make_engine(background_leaf_prep_max_calls=8)
    merge_cases._add_nodes(engine)
    view = _view(25)
    engine.ingest(view)
    job = worker(engine, view, start=False, current_tokens=38_500)
    assert len(job.merge_plan) == 2
    guard = prep._guard(job)
    while guard.try_record_call():
        pass  # the window is full
    holds = []
    held = prep._held_by_spend_guard
    monkeypatch.setattr(prep, "_held_by_spend_guard", lambda *args: holds.append(args) or held(*args))
    prep._prepare(job)
    assert not model
    assert len(holds) == 2  # the leaf step and the merge step both stopped at the guard
    assert prep.status()["held_by_spend_guard"] == 1
    prep._prepare(job)  # a later job counts again
    assert prep.status()["held_by_spend_guard"] == 2


def _fake_clock(monkeypatch):
    now = SimpleNamespace(value=100.0)
    for module in (leaf_prep, escalation):
        monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: now.value))
    return now


def test_a_refusal_inside_an_admitted_call_is_a_hold(engine, provider, _isolated, monkeypatch, caplog):
    now = _fake_clock(monkeypatch)
    caplog.set_level("INFO")
    engine._config.background_leaf_prep_max_calls = 2
    answers = iter([prep_cases.SUMMARY, ""])  # the second leaf's first attempt fails
    provider.result = lambda prompt: next(answers, prep_cases.SUMMARY)
    view = _crossing_view(engine)

    _turn_end(engine, view)  # the second leaf is admitted with one slot left; its next attempt finds none
    status = _isolated.status()
    assert provider.on("lcm-leaf-prep") == 2
    assert (status["held_by_spend_guard"], status["prepared"], status["cached_leaves"]) == (1, 1, 1)
    assert (status["failed"], status["wasted"]) == (0, 0)
    assert len([r for r in caplog.records if r.message.startswith(HELD_LINE)]) == 1
    assert not any("spend guard active" in r.message for r in caplog.records)

    now.value += 601  # both calls aged out: the next job prepares
    _turn_end(engine, view)
    assert provider.on("lcm-leaf-prep") > 2 and _isolated.status()["prepared"] > 1


def test_the_quota_stop_backs_off_for_the_configured_seconds(engine, provider, _isolated, monkeypatch, caplog):
    now = _fake_clock(monkeypatch)
    caplog.set_level("INFO")
    engine._config.summary_spend_backoff_seconds = 90.0  # not the dataclass default
    provider.result = RuntimeError("synthetic limit")
    provider.result.status_code = 429
    view = _crossing_view(engine)
    _turn_end(engine, view)
    assert provider.on("lcm-leaf-prep") == 1
    assert list(_isolated._quota_until.values()) == [190.0]  # now + summary_spend_backoff_seconds
    assert any(r.message.endswith("backoff_seconds=90") for r in caplog.records if r.levelname == "WARNING")
    provider.result = prep_cases.SUMMARY
    now.value += 89
    _turn_end(engine, view)
    assert provider.on("lcm-leaf-prep") == 1
    now.value += 1
    _turn_end(engine, view)
    assert provider.on("lcm-leaf-prep") > 1


def test_one_profiles_hold_leaves_another_profile_alone(tmp_path, provider, _isolated, caplog):
    caplog.set_level("INFO", logger=leaf_prep.__name__)
    first = prep_cases._engine(tmp_path, background_leaf_prep_max_calls=1)
    second = prep_cases._engine(tmp_path / "b", database_path=str(tmp_path / "b.db"), background_leaf_prep_max_calls=1)
    try:
        _turn_end(first, _crossing_view(first))
        assert provider.on("lcm-leaf-prep") == 1 and _isolated.status()["held_by_spend_guard"] == 1
        assert len(_isolated._spend_guards) == 1
        _turn_end(second, _crossing_view(second))  # its own guard, its own window and its own log line
        assert provider.on("lcm-leaf-prep") == 2 and _isolated.status()["held_by_spend_guard"] == 2
        guards = [guard for _shape, guard in _isolated._spend_guards.values()]
        assert len(guards) == 2 and [len(guard._calls) for guard in guards] == [1, 1]
        assert len(_isolated._held_logged) == 2
        assert len([r for r in caplog.records if r.message.startswith(HELD_LINE)]) == 2
    finally:
        first.shutdown()
        second.shutdown()


@pytest.mark.parametrize("window", [float("nan"), float("inf")])
def test_a_window_no_backoff_would_free_falls_back_to_the_default(_isolated, window):
    job = SimpleNamespace(config=LCMConfig(background_leaf_prep_window_s=window), hermes_home="home-w", db_path="db-w")
    guard = _isolated._guard(job)
    assert guard.window_seconds == LCMConfig().background_leaf_prep_window_s == 600.0
    t0 = 1000.0
    assert all(_reserve(guard, t0 + i) for i in range(12))
    assert not _reserve(guard, t0 + 12)
    assert _reserve(guard, t0 + 601) and not _reserve(guard, t0 + 601)
    assert _isolated._guard(job) is guard  # the same shape keeps the guard


@pytest.mark.parametrize("window", [0.0, -5.0, float("-inf")])
def test_a_window_of_zero_or_less_is_kept_as_before(_isolated, window):
    job = SimpleNamespace(config=LCMConfig(background_leaf_prep_window_s=window), hermes_home="home-z", db_path="db-z")
    guard = _isolated._guard(job)
    assert guard.window_seconds == window  # every older call leaves the window at once: no limit, as on main
    assert all(_reserve(guard, 1000.0 + i) for i in range(20))


def test_the_log_stamp_outlives_the_guards_eviction(_isolated, monkeypatch, caplog):
    now = _fake_clock(monkeypatch)
    caplog.set_level("INFO", logger=leaf_prep.__name__)
    profile_a = ("home-A", "db-A")

    def held_lines():
        return [r for r in caplog.records if r.message.startswith(HELD_LINE)]

    def hold(name):
        guard = _isolated._guard(_guard_job(name, max_calls=1))
        assert not guard.allows()
        _isolated._job_held = False  # a new job
        _isolated._held_by_spend_guard((f"home-{name}", f"db-{name}"), "conv", guard)

    now.value = 0.0
    assert _isolated._guard(_guard_job("A", max_calls=1)).try_record_call()
    now.value = 599.0
    hold("A")
    assert len(held_lines()) == 1
    for index in range(leaf_prep._PER_PROCESS - 1):  # the table fills with busy profiles
        assert _isolated._guard(_guard_job(f"busy-{index}", max_calls=1)).try_record_call()
    now.value = 601.0
    assert _isolated._guard(_guard_job("new", max_calls=1)) is not None  # A's window is empty: A is evicted
    assert profile_a not in _isolated._spend_guards
    assert _isolated._guard(_guard_job("A", max_calls=1)).try_record_call()  # A returns ("new" goes)
    now.value = 602.0
    hold("A")
    assert len(held_lines()) == 1  # still inside the window of A's first line
    assert _isolated.counters["held_by_spend_guard"] == 2

    now.value = 599.0 + 600.0  # the stamp has aged out; a hold anywhere drops it
    hold("busy-0")  # its call at 599 is exactly one window old: it still counts
    assert profile_a not in _isolated._held_logged and len(_isolated._held_logged) == 1
    assert len(held_lines()) == 2
