"""The per-test teardown drain waits for the same background work as the scheduler's own drain()."""
import threading

import pytest

from hermes_lcm import maintenance_scheduler
from tests.conftest import _drain_background_maintenance, _wait_scheduler_idle


@pytest.mark.issue(1717)
def test_teardown_drain_waits_for_a_deferred_job():
    # No job was scheduled, so no worker thread runs; the deferred job stays pending until cleared.
    scheduler = maintenance_scheduler._RollupMaintenanceScheduler(kind="incremental embedding")
    scheduler._deferred_jobs[("conversation", "store")] = lambda: None
    assert scheduler.drain({("conversation", "store")}, timeout=0.05) is False
    assert _wait_scheduler_idle(scheduler, timeout=0.05) is False
    with scheduler._condition:
        scheduler._deferred_jobs.clear()
    assert _wait_scheduler_idle(scheduler, timeout=0.05) is True


def test_teardown_abandons_a_busy_rule_checker_and_cancels_its_follow_up(monkeypatch):
    scheduler = maintenance_scheduler._RollupMaintenanceScheduler(
        kind="rule check", thread_name="lcm-rule-check-test", replace_pending=True,
    )
    monkeypatch.setattr(maintenance_scheduler, "_RULE_CHECK_SCHEDULER", scheduler)
    owner = maintenance_scheduler.RuleCheckState()
    entered, release = threading.Event(), threading.Event()
    ran_follow_up = threading.Event()
    key = ("store", "session")

    def blocked():
        entered.set()
        assert release.wait(5)

    fixture = _drain_background_maintenance.__wrapped__(monkeypatch, None)
    next(fixture)
    try:
        assert scheduler.schedule(key, blocked, owner=owner)
        assert entered.wait(1)
        assert scheduler.schedule(key, ran_follow_up.set, owner=owner)
        with pytest.raises(StopIteration):
            next(fixture)
        assert maintenance_scheduler._RULE_CHECK_SCHEDULER is None
        assert owner.stop.is_set()
        with scheduler._condition:
            assert key in scheduler._active_keys
            assert scheduler._follow_up_job is None
    finally:
        release.set()
        assert scheduler.quiesce(2)
    assert not ran_follow_up.is_set()
