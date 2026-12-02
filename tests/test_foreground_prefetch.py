"""Offline checks for parallel foreground leaf summaries."""

import hashlib
import logging
import re
import sys
import threading
import time
from concurrent.futures import Future
from copy import copy, deepcopy
from dataclasses import asdict
from collections import Counter
from types import ModuleType, SimpleNamespace

import pytest

from hermes_lcm.config import LCMConfig
from tests.harness import engine_context, pin_char_counter

SUMMARY = "Earlier turns, digest {}.\nExpand for details about: synthetic turns"
COUNTS = re.compile(r"LCM foreground prefetch: width=(\d+) planned=(\d+) hits=(\d+) wasted=(\d+)")


class Provider:
    def __init__(self, *, mode="", rendezvous=0, clock=None, waves=0):
        self.mode = mode
        self.barrier = threading.Barrier(rendezvous, timeout=2) if rendezvous else None
        self.clock = clock
        self.waves = waves
        self.lock = threading.Lock()
        self.calls = []
        self.active = self.peak = 0
        self.full = []

    def __call__(self, *, messages, route_info, timeout=None, **_kwargs):
        opener = re.search(r'<lcm-summary nonce="[0-9a-f]{32}">', messages[0]["content"])[0]
        transcript = "\n".join(messages[1]["content"].splitlines()[1:-1])
        digest = hashlib.sha256(transcript.encode()).hexdigest()[:12]
        worker = threading.current_thread() is not threading.main_thread()
        with self.lock:
            self.calls.append((worker, opener, digest, timeout))
            number = len(self.calls)
            foreground_number = sum(not row[0] for row in self.calls)
            self.active += 1
            self.peak = max(self.peak, self.active)
            if self.barrier and self.active == self.barrier.parties:
                self.full.append(number)
        started = self.clock.monotonic() if self.clock is not None else 0
        try:
            if self.barrier and number <= max(1, self.waves) * self.barrier.parties:
                self.barrier.wait()
            if self.mode == "shrink" and not worker and foreground_number <= 2:
                raise RuntimeError("maximum context length exceeded")
            if self.mode in {"raise", "timeout", "late"} and worker:
                if self.mode == "raise":
                    raise RuntimeError("synthetic transport failure")
                if self.mode == "timeout":
                    raise TimeoutError("synthetic timeout")
                self.clock.complete(started + timeout + 1, worker=True)
            elif self.clock is not None:
                self.clock.complete(started + 20, worker=worker)
            route_info["model"] = "synthetic-provider"
            body = SUMMARY.format(digest)
            return SimpleNamespace(choices=[SimpleNamespace(
                finish_reason="stop", message=SimpleNamespace(content=f"{opener}\n{body}\n</lcm-summary>"),
            )])
        finally:
            with self.lock:
                self.active -= 1


class Clock:
    """Let simultaneous calls overlap without sleeping or changing the system clock."""

    def __init__(self):
        self.now = 0.0
        self.worker = threading.local()

    def monotonic(self):
        return max(getattr(self.worker, "ended", self.now), self.now)

    def complete(self, end, *, worker):
        if worker:
            self.worker.ended = end
        else:
            self.now = max(self.now, end)


def run(tmp_path, monkeypatch, caplog, width, *, shape="ordinary", mode="", soft=0,
        rendezvous=0, host_width=4, catchup=False, clock=None, instrument=None, waves=0,
        spend_limit=100):
    caplog.clear()
    pin_char_counter(monkeypatch)
    provider = Provider(mode=mode, rendezvous=rendezvous, clock=clock, waves=waves)
    with monkeypatch.context() as patch:
        auxiliary = ModuleType("agent.auxiliary_client")
        auxiliary.call_llm = provider
        patch.setitem(sys.modules, auxiliary.__name__, auxiliary)
        patch.setattr(time, "time", lambda: 1_795_000_000.0)
        if clock is not None:
            patch.setattr(time, "monotonic", clock.monotonic)
            prefetch_module = sys.modules.get("hermes_lcm.foreground_prefetch")
            if prefetch_module is not None:
                replay = prefetch_module.ForegroundPrefetch._replay

                def settle_wall(speculation, *args):
                    clock.complete(speculation.attempt.timing.ended, worker=False)
                    replay(speculation, *args)

                patch.setattr(prefetch_module.ForegroundPrefetch, "_replay", staticmethod(settle_wall))
        with engine_context(
            tmp_path, window=20_000 if shape == "refused-prepared" else 200_000,
            conversation_id="conv", platform="telegram",
            fresh_tail_count=2, leaf_chunk_tokens=400,
            context_threshold=0.5 if shape == "refused-prepared" else 0.001,
            threshold_full_sweep_enabled=True, temporal_rollups_enabled=False,
            background_leaf_prep_enabled=False, embeddings_enabled=False,
            large_output_externalization_enabled=False, large_output_active_replay_stubbing_enabled=False,
            max_assembly_tokens=100_000, l3_truncate_tokens=2, custom_instructions="Keep synthetic labels.",
            foreground_soft_seconds=soft, foreground_hard_seconds=185, summary_timeout_ms=60_000,
            summary_model="synthetic", summary_spend_max_calls=spend_limit,
        ) as engine:
            engine._config.foreground_prefetch_width = width
            home = tmp_path / "home"
            home.mkdir(exist_ok=True)
            (home / "config.yaml").write_text(f"auxiliary:\n  compression:\n    max_concurrency: {host_width}\n")
            stored = [
                {"role": role, "content": f"{role} synthetic turn {turn}:" + " alpha beta gamma delta" * 28}
                for turn in range(10) for role in ("user", "assistant")
            ]
            if shape == "refused-prepared":
                stored[1]["tool_calls"] = [
                    {"id": "tool-1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}},
                ]
                stored.insert(2, {"role": "tool", "tool_call_id": "tool-1", "content": "synthetic result"})
            view = stored[-2:] if shape in {"hidden", "restart"} else stored
            engine.ingest(stored)
            if shape == "restart":
                engine.on_session_start("S", conversation_id="conv", context_length=200_000, platform="telegram")
            if shape == "refused-prepared":
                from hermes_lcm import leaf_prep
                from tests.test_issue_3191_prepared_match_guard import _prepare

                engine.on_session_start("S", conversation_id="conv", context_length=20_000, platform="telegram")
                prep = _prepare(engine, patch, 2)
                pending = prep._cache[str(engine._store.db_path), "conv"][0]
                assert pending.covered_store_ids == (1, 2)
                engine._config.background_leaf_prep_enabled = True
                rejections = []
                reject = engine._reject_prepared_chain

                def record_refusal(leaf, reason):
                    if leaf is pending and not getattr(engine, "_foreground_prefetch_planning", False):
                        rejections.append(reason)
                    return reject(leaf, reason)

                patch.setattr(engine, "_reject_prepared_chain", record_refusal)
                patch.setattr(leaf_prep, "promoted", lambda *_args: pytest.fail("fixture must refuse preparation"))
            if shape in {"hidden", "restart"}:
                engine._ingest_cursor = len(view)
            if catchup:
                def update_catchup(state):
                    state.budget.catchup_open = True
                patch.setattr(engine, "_update_depth_catchup", update_catchup)
            publications = []
            publish = engine._publish_leaf_node

            def record(node, *args, **kwargs):
                result = publish(node, *args, **kwargs)
                frontier = engine._lifecycle.get_by_conversation("conv").current_frontier_store_id
                metadata = asdict(node)
                for field in ("summary", "source_ids"):
                    metadata.pop(field, None)
                metadata.update(model=kwargs["model"], level=kwargs["level"])
                publications.append((node.source_ids, node.summary, metadata, frontier))
                if clock is not None:
                    provider.last_publication = clock.now
                return result

            patch.setattr(engine, "_publish_leaf_node", record)
            if instrument is not None:
                instrument(engine, patch)
            with caplog.at_level(logging.INFO, logger="hermes_lcm"):
                returned = engine.compress(view, current_tokens=13_000 if shape == "refused-prepared" else 10_000)
            if shape == "refused-prepared":
                assert rejections == ["host_unit_split"]
            assert provider.active == 0
    lines = [COUNTS.fullmatch(record.getMessage()) for record in caplog.records
             if record.getMessage().startswith("LCM foreground prefetch:")]
    assert len(lines) <= 1
    counts = tuple(map(int, lines[0].groups())) if lines else ()
    print(f"{shape} {mode} width={width}: leaves={len(publications)} counts={counts}")
    return publications, returned, counts, provider


def test_t1_two_foreground_calls_in_flight(tmp_path, monkeypatch, caplog):
    leaves, _, counts, provider = run(tmp_path, monkeypatch, caplog, 2, rendezvous=2)
    assert len(leaves) >= 4
    assert provider.peak == 2
    assert counts[2] > 0


@pytest.mark.parametrize("shape", ["ordinary", "hidden", "restart", "refused-prepared"])
def test_t2_full_pass_publication_parity(tmp_path, monkeypatch, caplog, shape):
    base = run(tmp_path / "serial", monkeypatch, caplog, 1, shape=shape)
    assert len(base[0]) >= 2
    for width in (2, 3):
        wide = run(tmp_path / str(width), monkeypatch, caplog, width, shape=shape)
        assert wide[:2] == base[:2]
        assert wide[2] and wide[2][2] > 0


def test_t2_time_bound_stores_more_identical_leaves(tmp_path, monkeypatch, caplog):
    base = run(tmp_path / "serial", monkeypatch, caplog, 1, soft=62, clock=Clock())
    for width in (2, 3):
        wide = run(tmp_path / str(width), monkeypatch, caplog, width, soft=62, clock=Clock(), rendezvous=width)
        assert len(wide[0]) > len(base[0])
        assert wide[0][:len(base[0])] == base[0]
        assert wide[2] and wide[2][2] > 0


def test_t3_planner_leaves_no_trace(tmp_path, monkeypatch, caplog):
    from hermes_lcm import externalize, foreground_prefetch

    original = foreground_prefetch.plan_successors
    checked = []

    def spy(engine, state, leaf, dependent_ids, limit):
        def snapshot():
            connections = (engine._store.connection, engine._dag._conn, engine._lifecycle._conn)
            return (
                [list(connection.iterdump()) for connection in connections],
                deepcopy({key: value for key, value in vars(state.budget).items()
                          if key not in {"prefetch", "estimates"}}),
                deepcopy((state.budget.estimates.calls, state.budget.estimates.finalize)),
                dict(engine._compress_run.store_ids_by_message_id or {}),
                engine._last_compacted_store_id, len(caplog.records),
                deepcopy(externalize._WARNED_EXTERNALIZATION_PATHS),
            )

        before = snapshot()
        predictions = original(engine, state, leaf, dependent_ids, limit)
        assert snapshot() == before
        checked.extend(predictions)
        return predictions

    monkeypatch.setattr(foreground_prefetch, "plan_successors", spy)
    run(tmp_path, monkeypatch, caplog, 2)
    assert checked


def test_t4_rescue_misprediction_falls_back(tmp_path, monkeypatch, caplog):
    base = run(tmp_path / "serial", monkeypatch, caplog, 1, shape="hidden", mode="shrink")
    wide = run(tmp_path / "wide", monkeypatch, caplog, 2, shape="hidden", mode="shrink", rendezvous=2)
    assert wide[:2] == base[:2]
    assert wide[2][3] >= 1
    worker = [call[2] for call in wide[3].calls if call[0]]
    direct = [call[2] for call in wide[3].calls if not call[0]]
    assert len(wide[0][0][0]) < len(run(tmp_path / "whole", monkeypatch, caplog, 1, shape="hidden")[0][0][0])
    assert worker and worker[0] != direct[3]  # The first post-rescue leaf made its own call.
    assert wide[2][2] == 0


@pytest.mark.parametrize("mode", ["raise", "timeout"])
def test_t5_failure_isolated_and_stops_prefetch(tmp_path, monkeypatch, caplog, mode):
    base = run(tmp_path / "serial", monkeypatch, caplog, 1)
    wide = run(tmp_path / "wide", monkeypatch, caplog, 2, mode=mode, rendezvous=2)
    assert wide[:2] == base[:2]
    assert sum(row[0] for row in wide[3].calls) == 1
    assert wide[2] == (2, 1, 0, 1)


@pytest.mark.parametrize("reason", ["soft", "catchup", "late"])
def test_t6_honors_budget_and_drops_late_results(tmp_path, monkeypatch, caplog, reason):
    wide = run(tmp_path, monkeypatch, caplog, 2, mode=reason, soft=12 if reason == "soft" else 0,
               catchup=reason == "catchup", clock=Clock(), rendezvous=2 if reason == "late" else 0)
    if reason == "late":
        assert wide[2] == (2, 1, 0, 1)
    else:
        assert wide[2] == (2, 0, 0, 0)
        assert not any(row[0] for row in wide[3].calls)
    assert wide[3].active == 0


def test_t7_single_host_slot_disables_prefetch(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("LCM_FOREGROUND_PREFETCH_WIDTH", "9")
    assert LCMConfig.from_env().foreground_prefetch_width == 4
    wide = run(tmp_path, monkeypatch, caplog, 4, host_width=1)
    assert not wide[2]
    assert wide[3].peak == 1


def test_t8_nonce_and_validated_reply_on_hit(tmp_path, monkeypatch, caplog):
    leaves, _, counts, provider = run(tmp_path, monkeypatch, caplog, 3, rendezvous=3)
    nonces = Counter(call[1] for call in provider.calls)
    assert all(count == 1 for count in nonces.values())
    assert sum(call[0] for call in provider.calls) >= 2
    assert counts[2] >= 2
    assert all(summary.startswith("Earlier turns, digest ") and "<lcm-summary" not in summary
               for _, summary, _, _ in leaves)
    # observed, for the owner: the same pass can also call the provider for condensation.
    published = {summary.split("digest ", 1)[1].split(".", 1)[0] for _, summary, _, _ in leaves}
    assert Counter(call[2] for call in provider.calls if call[2] in published) == Counter(published)


@pytest.mark.parametrize("width", [2, 3, 4])
def test_t9_discarded_calls_bounded(tmp_path, monkeypatch, caplog, width):
    leaves, _, counts, provider = run(tmp_path, monkeypatch, caplog, width, shape="hidden", mode="shrink",
                                     rendezvous=width)
    effective, planned, hits, wasted = counts
    assert effective == width
    assert planned == sum(call[0] for call in provider.calls)
    assert 0 < wasted == planned - hits <= width
    assert leaves


def _request():
    from hermes_lcm.foreground_prefetch import leaf_request

    return leaf_request(LCMConfig(summary_model="synthetic", l3_truncate_tokens=2),
                        "A synthetic source with enough room for a shorter answer." * 20,
                        1000, 100, "", False)


def _budget(clock, monkeypatch, *, soft=0):
    from hermes_lcm.escalation import ForegroundBudget, ForegroundEstimates

    monkeypatch.setattr(time, "monotonic", clock.monotonic)
    budget = ForegroundBudget(soft=soft, hard=180, configured_timeout=60, estimates=ForegroundEstimates())
    budget.slot_taken = True
    budget.progress = "leaf"
    return budget


def test_f1a_close_returns_before_blocked_call_and_keeps_prep_excluded(monkeypatch, caplog):
    from hermes_lcm import escalation, foreground_prefetch, leaf_prep
    from hermes_lcm.engine import LeafPrepUnavailable

    scheduler = leaf_prep._LeafPrep()
    monkeypatch.setattr(leaf_prep, "_LEAF_PREP", scheduler)
    entered, release, closed = (threading.Event() for _ in range(3))

    def blocked(*_args, **_kwargs):
        entered.set()
        assert release.wait(5)
        return "short answer"

    monkeypatch.setattr(escalation, "_invoke_summary_llm", blocked)
    prefetch = foreground_prefetch.ForegroundPrefetch(2)
    budget = _budget(Clock(), monkeypatch)
    prefetch.pending = [_request()]
    with leaf_prep.compress_in_flight(LCMConfig(background_leaf_prep_enabled=True)):
        prefetch._start(budget, None, None)
        future, = prefetch.jobs.values()
        assert entered.wait(2)

    def close():
        prefetch.close()
        closed.set()

    caplog.set_level(logging.INFO, logger="hermes_lcm.foreground_prefetch")
    closer = threading.Thread(target=close)
    closer.start()
    try:
        assert closed.wait(1), "pass exit joined a discarded provider call"
        assert not future.done()
        assert scheduler._foreground_active()
        prep = leaf_prep._PrepCall(scheduler, escalation.SummarySpendGuard(), "conv", 1, ("home", "profile"))
        with pytest.raises(LeafPrepUnavailable, match="foreground turn in flight"):
            prep.try_record_call()
        assert any("planned=1 hits=0 wasted=1" in row.message for row in caplog.records)
    finally:
        release.set()
        closer.join(2)
        late = future.result(timeout=2)
    assert not closer.is_alive()
    assert not scheduler._foreground_active()
    assert late is None


def test_g1a_waits_for_slower_worker_after_direct_cutoff(monkeypatch):
    from hermes_lcm import foreground_prefetch

    clock = Clock()
    budget = _budget(clock, monkeypatch, soft=35)
    budget.estimates.record_call("synthetic", 20)
    clock.now = 20  # The direct member took 20 s. The prediction takes 25 s.
    request = _request()
    prefetch = foreground_prefetch.ForegroundPrefetch(2)
    speculation = SimpleNamespace(model="synthetic")

    class SlowerFuture(Future):
        def result(self, timeout=None):
            if clock.now + timeout < 25:
                raise TimeoutError
            clock.now = 25
            return ("predicted", 1), speculation

    prefetch.jobs[foreground_prefetch._key(request)] = SlowerFuture()
    monkeypatch.setattr(prefetch, "_replay", lambda *_args: None)

    def direct(**_kwargs):
        return "direct", budget.admit("synthetic")

    assert prefetch.summarize(direct, budget=budget, circuit_breaker=None, spend_guard=None,
                              provenance={}, **request) == ("predicted", 1)
    assert prefetch.hits == 1 and clock.now == 25


def test_g1a_full_pass_reaches_paid_for_leaf_after_cutoff(tmp_path, monkeypatch, caplog):
    from hermes_lcm import foreground_prefetch

    clock = Clock()
    original_submit = foreground_prefetch.ThreadPoolExecutor.submit
    futures = []

    def submit(pool, *args):
        future = original_submit(pool, *args)
        futures.append(future)
        return future

    original_complete = clock.complete

    def complete(end, *, worker):
        if worker:
            end += 5
        elif futures:
            for future in futures:
                future.result(timeout=2)
        original_complete(end, worker=worker)

    monkeypatch.setattr(clock, "complete", complete)
    monkeypatch.setattr(foreground_prefetch.ThreadPoolExecutor, "submit", submit)
    leaves, _, counts, _ = run(tmp_path, monkeypatch, caplog, 2, soft=35, clock=clock, rendezvous=2)
    assert len(leaves) == 2
    assert counts == (2, 1, 1, 0)


def test_f1b_wait_preserves_admission_for_direct_call(monkeypatch):
    from hermes_lcm import foreground_prefetch

    clock = Clock()
    budget = _budget(clock, monkeypatch, soft=50)
    budget.estimates.record_call("synthetic", 20)
    clock.now = 25
    request = _request()
    prefetch = foreground_prefetch.ForegroundPrefetch(2)

    class StalledFuture(Future):
        def result(self, timeout=None):
            clock.now += timeout
            raise TimeoutError

    prefetch.jobs[foreground_prefetch._key(request)] = StalledFuture()

    def direct(**_kwargs):
        clock.now += 0.2  # Dispatch after the wait expired.
        assert budget.admit("synthetic") > 0
        return "direct", 1

    assert prefetch.summarize(direct, budget=budget, circuit_breaker=None, spend_guard=None,
                              provenance={}, **request) == ("direct", 1)
    assert clock.now <= 30


def test_g2_forever_blocked_worker_releases_prep_at_deadline(monkeypatch):
    from hermes_lcm import escalation, foreground_prefetch, leaf_prep

    scheduler = leaf_prep._LeafPrep()
    monkeypatch.setattr(leaf_prep, "_LEAF_PREP", scheduler)
    clock = Clock()
    budget = _budget(clock, monkeypatch, soft=35)
    entered, release = threading.Event(), threading.Event()
    observed, timers = [], []

    class ManualTimer:
        def __init__(self, interval, callback):
            self.deadline = clock.now + interval
            self.callback = callback
            self.cancelled = False

        def start(self):
            timers.append(self)

        def cancel(self):
            self.cancelled = True

    def blocked(*_args, timeout, **_kwargs):
        observed.append((timeout, escalation._summary_call.stream_deadline))
        entered.set()
        release.wait()  # Ignore both deadlines. Only test teardown can unblock it.
        return "short answer"

    monkeypatch.setattr(foreground_prefetch, "Timer", ManualTimer, raising=False)
    monkeypatch.setattr(escalation, "_invoke_summary_llm", blocked)
    prefetch = foreground_prefetch.ForegroundPrefetch(2)
    prefetch.pending = [_request()]
    prefetch._start(budget, None, None)
    future, = prefetch.jobs.values()
    try:
        assert entered.wait(2)
        prefetch.close()
        assert observed == [(35, 35)]
        assert scheduler._foreground_active()
        clock.now = 36
        for timer in timers:
            assert 35 <= timer.deadline <= clock.now
            if not timer.cancelled:
                timer.callback()
        assert not future.done()
        assert not scheduler._foreground_active()
    finally:
        if prefetch.pool is not None:
            prefetch.close()
        release.set()
        future.result(timeout=2)
    assert scheduler._compressing == 0


def test_g3_next_pass_counts_worker_that_outlived_previous_pass(monkeypatch):
    from hermes_lcm import escalation, foreground_prefetch

    clock = Clock()
    entered, release = threading.Event(), threading.Event()
    request = _request()
    predictions = []

    def blocked(*_args, **_kwargs):
        entered.set()
        release.wait()
        return "short answer"

    def plan(*_args):
        predictions.append(request)
        return [request]

    monkeypatch.setattr(escalation, "_invoke_summary_llm", blocked)
    monkeypatch.setattr(foreground_prefetch, "plan_successors", plan)
    previous = foreground_prefetch.ForegroundPrefetch(2)
    previous.pending = [request]
    previous._start(_budget(clock, monkeypatch), None, None)
    future, = previous.jobs.values()
    following = foreground_prefetch.ForegroundPrefetch(2)
    state = SimpleNamespace(budget=_budget(clock, monkeypatch), max_leaf_passes=3, leaf_passes=0)
    try:
        assert entered.wait(2)
        previous.close()
        following.prepare(None, state, None, ())
        assert not predictions and not following.pending
    finally:
        if previous.pool is not None:
            previous.close()
        release.set()
        future.result(timeout=2)
    following.prepare(None, state, None, ())
    assert predictions == following.pending == [request]


@pytest.mark.parametrize("target", ["depth", "threshold", "chunk"])
def test_f1c_planner_stops_at_predicted_loop_target(tmp_path, monkeypatch, caplog, target):
    from hermes_lcm import foreground_prefetch

    original = foreground_prefetch.plan_successors
    predicted = []

    def at_target(engine, state, leaf, dependent_ids, limit):
        baseline = original(engine, state, leaf, dependent_ids, limit)
        if not predicted:
            assert baseline
            trial = copy(state)
            if target == "depth":
                trial.depth_target_tokens = trial.estimated_active_tokens - 1
                predicted.append(original(engine, trial, leaf, dependent_ids, limit))
                return baseline
            trial.threshold_full_sweep_active = trial.force_overflow = trial.deferred_maintenance_active = False
            with monkeypatch.context() as patch:
                patch.setattr(engine._config, "dynamic_leaf_chunk_enabled", True)
                patch.setattr(engine._config, "dynamic_leaf_chunk_max", engine._config.leaf_chunk_tokens)
                if target == "threshold":
                    trial.estimated_active_tokens = engine.threshold_tokens + 1
                else:
                    # Selection can proceed under this flag; the real
                    # post-publication chunk minimum still stops the loop.
                    trial.fit_would_strand = True
                    patch.setattr(engine, "_working_leaf_chunk_tokens", lambda raw_tokens: raw_tokens + 1)
                predicted.append(original(engine, trial, leaf, dependent_ids, limit))
        return baseline

    monkeypatch.setattr(foreground_prefetch, "plan_successors", at_target)
    run(tmp_path, monkeypatch, caplog, 2)
    assert predicted == [[]]


@pytest.mark.parametrize("width", [2, 3])
def test_f2_full_width_repeats_across_nine_leaves(tmp_path, monkeypatch, caplog, width):
    clock = Clock()
    leaves, _, counts, provider = run(tmp_path, monkeypatch, caplog, width,
                                      clock=clock, rendezvous=width, waves=9 // width)
    assert len(leaves) == 9
    assert provider.peak == width
    assert len(provider.full) >= 9 // width
    published = {summary.split("digest ", 1)[1].split(".", 1)[0] for _, summary, _, _ in leaves}
    assert published <= {call[2] for call in provider.calls}
    assert provider.last_publication == pytest.approx(((9 + width - 1) // width) * 20)
    assert counts[3] <= width


def test_f3_worker_admission_reads_live_estimate(monkeypatch):
    from hermes_lcm import escalation, foreground_prefetch

    clock = Clock()
    budget = _budget(clock, monkeypatch, soft=50)
    budget.estimates.record_call("synthetic", 15)
    clock.now = 10
    calls = []
    monkeypatch.setattr(escalation, "_invoke_summary_llm", lambda *a, **k: calls.append(a) or "short answer")

    class DelayedPool:
        def submit(self, run, *args):
            self.start = lambda: run(*args)
            return Future()

    prefetch = foreground_prefetch.ForegroundPrefetch(2)
    prefetch.pool = DelayedPool()
    prefetch.pending = [_request()]
    prefetch._start(budget, None, None)
    budget.estimates.record_call("synthetic", 35)
    clock.now = 25
    assert prefetch.pool.start() is None
    assert not calls and prefetch.planned == 0
    assert not prefetch.disabled
    assert budget.stop_reason == "" and not budget.summary_failure


def test_f4_parallel_pass_uses_one_spend_slot(tmp_path, monkeypatch, caplog):
    observed = {}

    def observe_guard(engine, _patch):
        observed["guard"] = engine._summary_spend_guard

    leaves, _, counts, _ = run(tmp_path, monkeypatch, caplog, 3, spend_limit=4, instrument=observe_guard)
    assert counts[2] >= 2
    assert len(leaves) == 9
    guard = observed["guard"]
    assert guard.remaining() == 3
    assert [guard.try_record_call() for _ in range(4)] == [True, True, True, False]


def test_f5_dry_run_does_not_consume_payload_path_warning(tmp_path, monkeypatch, caplog):
    from hermes_lcm import externalize
    from hermes_lcm.engine import LeafPrepUnavailable

    monkeypatch.delenv("LCM_HERMES_BASE_DIR", raising=False)
    monkeypatch.setattr(externalize, "_WARNED_EXTERNALIZATION_PATHS", set())
    tool = {"role": "tool", "tool_call_id": "lookup-1", "content": "synthetic payload" * 100}
    outside = tmp_path / "outside"
    with engine_context(tmp_path / "engine", large_output_externalization_enabled=True,
                        large_output_externalization_threshold_chars=100,
                        large_output_externalization_path=str(outside)) as engine:
        with pytest.raises(LeafPrepUnavailable):
            engine._serialize_ordered_leaf_input([tool], None, dry_run=True)
        assert not outside.exists()
        assert not externalize._WARNED_EXTERNALIZATION_PATHS
        assert not any("outside the hermes_home base" in row.message for row in caplog.records)
        engine._serialize_ordered_leaf_input([tool], None)
        assert externalize._WARNED_EXTERNALIZATION_PATHS == {str(outside.resolve())}
        assert sum("outside the hermes_home base" in row.message for row in caplog.records) == 1


def test_p1_prediction_miss_does_not_schedule_a_refused_leaf(tmp_path, monkeypatch, caplog):
    from hermes_lcm import foreground_prefetch

    def observe(width):
        clock = Clock()
        scheduled, stops, waits = [], [], []

        class Miss(Future):
            def result(self, timeout=None):
                waits.append(timeout)
                return None

        def start(prefetch, *_args, **_kwargs):
            for request in prefetch.pending:
                prefetch.jobs[foreground_prefetch._key(request)] = Miss()
            prefetch.pending.clear()

        def instrument(engine, patch):
            engine._config.assertion_extraction_enabled = True
            patch.setattr(engine, "_schedule_pre_compaction_assertions", lambda rows: scheduled.append(list(rows)))
            finish = engine._settle_leaf_stop

            def record_stop(state, warn):
                finish(state, warn)
                stops.append(state.sweep_stop_reason)

            patch.setattr(engine, "_settle_leaf_stop", record_stop)
            patch.setattr(foreground_prefetch.ForegroundPrefetch, "_start", start)

        leaves, returned, _, provider = run(tmp_path / str(width), monkeypatch, caplog, width, soft=35,
                                           clock=clock, instrument=instrument)
        assert len(leaves) == len(provider.calls) == 1
        assert stops == ["soft_target_reached"]
        assert bool(waits) == (width > 1)
        return leaves, returned, scheduled

    serial = observe(1)
    assert len(serial[2]) == 1
    assert observe(2) == serial


def test_p2_admitted_filter_only_leaf_survives_selection_crossing_cutoff(tmp_path, monkeypatch, caplog):
    def observe(width):
        clock = Clock()

        def instrument(engine, patch):
            from hermes_lcm import foreground_prefetch

            patch.setattr(foreground_prefetch, "plan_successors", lambda *_args: [])
            prepare = engine._prepare_leaf_input

            def filter_second(state, leaf, dependents, step_done):
                action, result = prepare(state, leaf, dependents, step_done)
                if state.leaf_passes == 1:
                    assert action == "next" and leaf.summary_input_chunk
                    assert clock.now == 20
                    leaf.summary_input_chunk = []
                    clock.now = 30  # The second leaf was admitted at 20, before the cutoff of 25.
                return action, result

            patch.setattr(engine, "_prepare_leaf_input", filter_second)

        leaves, returned, _, provider = run(tmp_path / str(width), monkeypatch, caplog, width, soft=45,
                                           clock=clock, instrument=instrument)
        assert len(provider.calls) == 1
        return leaves, returned

    serial = observe(1)
    assert len(serial[0]) == 2 and serial[0][1][1].startswith("Filtered replies")
    assert observe(2) == serial
    assert observe(3) == serial


def test_p3_expired_worker_reserves_host_capacity_against_background_prep(tmp_path, monkeypatch):
    from hermes_lcm import escalation, foreground_prefetch, leaf_prep
    from tests.test_787_slice1_background_leaf_prep import _crossing_view, _engine, _turn_end

    scheduler = leaf_prep._LeafPrep()
    monkeypatch.setattr(leaf_prep, "_LEAF_PREP", scheduler)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("LCM_DATABASE_PATH", raising=False)
    host_width = 2
    monkeypatch.setattr(leaf_prep, "hermes_auxiliary_compression_max_concurrency", lambda _home: host_width)
    monkeypatch.setattr(foreground_prefetch, "hermes_auxiliary_compression_max_concurrency", lambda _home: host_width)
    clock = Clock()
    budget = _budget(clock, monkeypatch, soft=35)
    entered, release = threading.Event(), threading.Event()
    prep_entered, release_prep = threading.Event(), threading.Event()
    prep_calls, timers = [], []

    class ManualTimer:
        def __init__(self, _interval, callback):
            timers.append(callback)

        def start(self):
            pass

        def cancel(self):
            pass

    def provider(*_args, **_kwargs):
        if threading.current_thread().name.startswith("lcm-foreground-prefetch"):
            entered.set()
            assert release.wait(5)
        else:
            prep_calls.append(threading.current_thread().name)
            prep_entered.set()
            if host_width == 3:
                assert release_prep.wait(5)
        return "Earlier turns.\nExpand for details about: synthetic turns"

    monkeypatch.setattr(foreground_prefetch, "Timer", ManualTimer)
    monkeypatch.setattr(escalation, "_invoke_summary_llm", provider)
    prefetch = foreground_prefetch.ForegroundPrefetch(2)
    prefetch.pending = [_request()]
    prefetch._start(budget, None, None)
    future, = prefetch.jobs.values()
    engine = _engine(tmp_path, embeddings_enabled=False, foreground_prefetch_width=3)
    following = None
    try:
        assert entered.wait(2)
        prefetch.close()
        clock.now = 36
        release_exclusion, = timers
        release_exclusion()
        assert not scheduler._foreground_active() and not future.done()
        view = _crossing_view(engine)
        _turn_end(engine, view)
        assert prep_calls == [], "preparation took the slot reserved for the next direct call"

        host_width = 3  # With another slot, preparation may start beside the expired worker.
        engine._prepare_leaves_after_turn(view)
        assert prep_entered.wait(2)
        following = foreground_prefetch.ForegroundPrefetch.for_config(engine._config, engine._hermes_home)
        following.pending = [_request()]  # A job can have been planned before preparation started.
        following._start(_budget(clock, monkeypatch), None, None)
        following_future, = following.jobs.values()
        assert following_future.result(timeout=2) is None
        assert following.planned == 0

        release.set()
        future.result(timeout=2)
        release_prep.set()
        assert scheduler.wait_idle(2)
        assert prep_calls and set(prep_calls) == {"lcm-leaf-prep"}
    finally:
        prefetch.discard()
        if following is not None:
            following.discard()
        release_prep.set()
        release.set()
        future.result(timeout=2)
        engine.shutdown()


def test_p4_pending_prediction_wait_ends_at_active_host_stream_deadline(monkeypatch):
    from contextlib import nullcontext

    from hermes_lcm import escalation, foreground_prefetch

    clock = Clock()
    budget = _budget(clock, monkeypatch, soft=35)
    budget.estimates.record_call("synthetic", 20)
    clock.now = 20
    host = ModuleType("agent.auxiliary_client")
    host.aux_stream_deadline = nullcontext
    host._current_aux_stream_deadline = lambda: 25.0
    monkeypatch.setitem(sys.modules, "agent.auxiliary_client", host)
    assert escalation._host_stream_deadline_seam()

    request = _request()
    prefetch = foreground_prefetch.ForegroundPrefetch(2)

    class StalledFuture(Future):
        def result(self, timeout=None):
            clock.now += timeout
            raise TimeoutError

    prefetch.jobs[foreground_prefetch._key(request)] = StalledFuture()

    def direct(**_kwargs):
        pytest.fail("direct admission has already closed")

    with pytest.raises(escalation.SweepBudgetExhausted) as exc:
        prefetch.summarize(direct, budget=budget, circuit_breaker=None, spend_guard=None,
                           provenance={}, primary_route="synthetic", **request)
    assert exc.value.reason == "soft_target_reached"
    assert clock.now == 25


@pytest.mark.parametrize("prior_leaves", [0, 1])
def test_r2_f1_failed_confirmation_restores_refused_leaf_input(tmp_path, monkeypatch, caplog, prior_leaves):
    from hermes_lcm import foreground_prefetch

    def observe(width):
        clock = Clock()
        stops, confirmed = [], []
        dependents = []

        def instrument(engine, patch):
            engine_type = type(engine)
            filter_backlog = engine_type._filter_leaf_backlog
            prepare = engine_type._prepare_leaf_input
            confirm = foreground_prefetch.ForegroundPrefetch.confirm_leaf
            settle = engine._settle_leaf_stop

            def filter_live(live, state, leaf, ids, step_done):
                result = filter_backlog(live, state, leaf, ids, step_done)
                if live is engine:
                    dependents.append(ids)
                    if leaf.prediction is not None:
                        # Model a filter trim far outside the next summary input.
                        trimmed = leaf.fresh_tail_start - 1
                        state.working_messages = state.working_messages[:trimmed] + state.working_messages[trimmed + 1:]
                        state.pressure_messages = state.pressure_messages[:trimmed] + state.pressure_messages[trimmed + 1:]
                        leaf.fresh_tail_start -= 1
                        state.dropped_replayed_scaffold_messages = engine._compress_dropped_ignored_rows = True
                        ids.add(id(state.working_messages[-1]))
                return result

            def prepare_live(live, state, leaf, ids, step_done):
                result = prepare(live, state, leaf, ids, step_done)
                if live is engine and leaf.prediction is not None:
                    assert result[0] == "next"
                    assert confirm(state.budget.prefetch, live, state, leaf) is not None
                    clock.now = state.budget.summary_deadline() + 1
                return result

            def record_confirmation(prefetch, live, state, leaf):
                result = confirm(prefetch, live, state, leaf)
                assert clock.now > state.budget.summary_deadline()
                confirmed.append(result)
                return result

            def record_stop(state, warn):
                settle(state, warn)
                stops.append((state.sweep_stop_reason, state.noop_reason, engine._compress_dropped_ignored_rows))

            patch.setattr(engine_type, "_filter_leaf_backlog", filter_live)
            patch.setattr(engine_type, "_prepare_leaf_input", prepare_live)
            patch.setattr(engine, "_settle_leaf_stop", record_stop)
            patch.setattr(foreground_prefetch.ForegroundPrefetch, "confirm_leaf", record_confirmation)
            if prior_leaves == 0:
                # Simulate the budget after a pre-leaf call and supply an already paid prediction.
                admit = engine._admit_leaf_and_adopt_replay
                prediction_request = foreground_prefetch._prediction_request

                def after_prior_call(state, *args, **kwargs):
                    state.budget.progress = "condensation"
                    state.budget.estimates.record_call("synthetic", 20)
                    clock.now = 20
                    if width > 1:
                        prefetch = state.budget.prefetch
                        prefetch.jobs["pending-preview"] = Future()

                        def seed_prediction(shadow, preview_state, leaf):
                            request = prediction_request(shadow, preview_state, leaf)
                            if foreground_prefetch.is_planning(shadow) and "pending-preview" in prefetch.jobs:
                                future = prefetch.jobs.pop("pending-preview")
                                future.set_result((("unused synthetic summary", 1), SimpleNamespace(model="synthetic")))
                                prefetch.jobs[foreground_prefetch._key(request)] = future
                                prefetch.planned += 1
                            return request

                        patch.setattr(foreground_prefetch, "_prediction_request", seed_prediction)
                    return admit(state, *args, **kwargs)

                patch.setattr(engine, "_admit_leaf_and_adopt_replay", after_prior_call)

        leaves, returned, _, _ = run(tmp_path / str(width), monkeypatch, caplog, width, soft=35,
                                     clock=clock, instrument=instrument, rendezvous=width)
        assert len(leaves) == prior_leaves
        assert confirmed == ([None] if width > 1 else [])
        return leaves, returned, stops, len(dependents[-1]) if dependents else 0

    serial = observe(1)
    assert serial[2][0][0] == "soft_target_reached"
    if prior_leaves == 0:
        assert serial[2][0][1] == "foreground budget stop before a leaf (soft_target_reached)"
    assert observe(2) == serial


@pytest.mark.parametrize("invalidate", ["deadline", "stop"])
def test_r2_f2_hit_invalidated_during_assertion_reads_is_not_replayed(tmp_path, monkeypatch, caplog, invalidate):
    from hermes_lcm import foreground_prefetch

    def observe(width):
        clock = Clock()
        stops, confirmed = [], []

        def instrument(engine, patch):
            engine._config.assertion_extraction_enabled = True
            confirm = foreground_prefetch.ForegroundPrefetch.confirm_leaf
            settle = engine._settle_leaf_stop

            def record_confirmation(prefetch, live, state, leaf):
                result = confirm(prefetch, live, state, leaf)
                assert result is not None
                confirmed.append(prefetch)
                return result

            def assertion_reads(_rows):
                if confirmed:
                    if invalidate == "deadline":
                        budget = engine._foreground_call_budget()
                        clock.now = budget.summary_deadline() + 1
                    else:
                        confirmed[-1].stop()

            def record_stop(state, warn):
                settle(state, warn)
                stops.append((state.sweep_stop_reason, state.noop_reason))

            patch.setattr(foreground_prefetch.ForegroundPrefetch, "confirm_leaf", record_confirmation)
            patch.setattr(engine, "_schedule_pre_compaction_assertions", assertion_reads)
            patch.setattr(engine, "_settle_leaf_stop", record_stop)

        leaves, returned, counts, _ = run(tmp_path / str(width), monkeypatch, caplog, width, soft=35,
                                             clock=clock, instrument=instrument, rendezvous=width)
        assert bool(confirmed) == (width > 1)
        if counts:
            assert counts[2:] == (0, 1)
        return leaves, returned, stops

    assert observe(2) == observe(1)


@pytest.mark.parametrize("width", [2, 3])
def test_r2_f2_reserved_leaf_logs_summary_input(tmp_path, monkeypatch, caplog, width):
    from hermes_lcm import foreground_prefetch

    cached_leaves = []

    def instrument(_engine, patch):
        replay = foreground_prefetch.ForegroundPrefetch.replay_leaf

        def record_replay(*args):
            result = replay(*args)
            cached_leaves.append(result)
            return result

        patch.setattr(foreground_prefetch.ForegroundPrefetch, "replay_leaf", record_replay)

    leaves, _, counts, _ = run(tmp_path, monkeypatch, caplog, width, soft=35, clock=Clock(),
                               instrument=instrument, rendezvous=width)
    assert cached_leaves and counts[2] == len(cached_leaves)
    logs = [row.message for row in caplog.records if row.message.startswith("LCM leaf summary input:")]
    assert logs == [logs[0]] * len(leaves)


def test_r2_width_four_full_pass_publication_parity(tmp_path, monkeypatch, caplog):
    base = run(tmp_path / "serial", monkeypatch, caplog, 1)
    wide = run(tmp_path / "wide", monkeypatch, caplog, 4, rendezvous=4)
    assert wide[:2] == base[:2]
    assert wide[2][2] > 0


def test_r2_f3_paid_host_deadline_discard_does_not_seed_another_window(monkeypatch, caplog):
    from contextlib import nullcontext

    from hermes_lcm import escalation, foreground_prefetch

    clock = Clock()
    budget = _budget(clock, monkeypatch, soft=160)
    budget.estimates.record_call("synthetic", 15)
    host = ModuleType("agent.auxiliary_client")
    host.aux_stream_deadline = nullcontext
    host._current_aux_stream_deadline = lambda: clock.now + 1
    monkeypatch.setitem(sys.modules, "agent.auxiliary_client", host)

    paid_calls, windows = [], []

    class PendingCall(Future):
        def result(self, timeout=None):
            assert timeout == 1
            self.set_result(self.run(*self.args))
            return super().result()

    class InlinePool:
        def submit(self, run_call, *args):
            windows.append(args[0]["text"])
            future = PendingCall()
            future.run, future.args = run_call, args
            return future

        def shutdown(self, **_kwargs):
            pass

    class ManualTimer:
        def __init__(self, _interval, _callback):
            pass

        def start(self):
            pass

        def cancel(self):
            pass

    def provider(*_args, **_kwargs):
        paid_calls.append(clock.now)
        clock.now += 2
        return "short answer"

    def direct(*, on_admitted=None, **_kwargs):
        if on_admitted is not None:
            on_admitted()
        return "direct answer", 1

    monkeypatch.setattr(escalation, "_invoke_summary_llm", provider)
    monkeypatch.setattr(foreground_prefetch, "Timer", ManualTimer)
    prefetch = foreground_prefetch.ForegroundPrefetch(2)
    prefetch.pool = InlinePool()
    source = _request()
    requests = [dict(source, text=f"{index}: {source['text']}") for index in range(5)]
    try:
        for index, request in enumerate(requests):
            prefetch.pending = requests[index + 1:index + 2]
            assert prefetch.summarize(direct, budget=budget, circuit_breaker=None, spend_guard=None,
                                      provenance={}, primary_route="synthetic", **request) == ("direct answer", 1)
    finally:
        with caplog.at_level(logging.INFO, logger="hermes_lcm"):
            prefetch.close()

    counts, = (COUNTS.fullmatch(row.message) for row in caplog.records
               if row.message.startswith("LCM foreground prefetch:"))
    width, planned, hits, wasted = map(int, counts.groups())
    assert hits == 0
    assert 0 < wasted == planned == len(paid_calls) <= width
    assert windows == [requests[1]["text"]]


@pytest.mark.parametrize("host_limit", [None, 2, 3])
def test_r2_f4_width_one_starts_background_preparation(tmp_path, monkeypatch, host_limit):
    from hermes_lcm import escalation, leaf_prep
    from tests.test_787_slice1_background_leaf_prep import _crossing_view, _engine, _turn_end

    scheduler = leaf_prep._LeafPrep()
    monkeypatch.setattr(leaf_prep, "_LEAF_PREP", scheduler)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("LCM_DATABASE_PATH", raising=False)
    if host_limit is not None:
        (tmp_path / "config.yaml").write_text(f"auxiliary:\n  compression:\n    max_concurrency: {host_limit}\n")
    assert leaf_prep.hermes_auxiliary_compression_max_concurrency(str(tmp_path)) == host_limit
    prep_calls = []

    def provider(*_args, **_kwargs):
        prep_calls.append(threading.current_thread().name)
        return "Earlier turns.\nExpand for details about: synthetic turns"

    monkeypatch.setattr(escalation, "_invoke_summary_llm", provider)
    engine = _engine(tmp_path, embeddings_enabled=False, foreground_prefetch_width=1)
    try:
        _turn_end(engine, _crossing_view(engine))
        assert prep_calls and set(prep_calls) == {"lcm-leaf-prep"}
    finally:
        engine.shutdown()


@pytest.mark.parametrize("switch", ["extraction_enabled", "assertion_extraction_enabled"])
@pytest.mark.parametrize("width", [2, 3])
def test_foreground_prefetch_respects_extraction_switches(tmp_path, monkeypatch, caplog, switch, width):
    from hermes_lcm import engine as engine_module

    decision_extraction = switch == "extraction_enabled"
    pin_char_counter(monkeypatch)
    monkeypatch.setattr(time, "time", lambda: 1_795_000_000.0)
    stored = [
        {"role": role, "content": f"{role} synthetic turn {turn}:" + " alpha beta gamma delta" * 28}
        for turn in range(10) for role in ("user", "assistant")
    ]

    def observe(configured_width):
        clock = Clock()
        # Compare assertion batches over the same leaves, independent of the time savings from prefetch.
        provider = Provider(clock=clock if decision_extraction else None)
        publications, extraction, passes = [], [], []
        with monkeypatch.context() as patch:
            patch.setattr(time, "monotonic", clock.monotonic)
            with engine_context(
                tmp_path / str(configured_width), window=200_000, conversation_id="conv",
                fresh_tail_count=2, leaf_chunk_tokens=400, context_threshold=0.001,
                threshold_full_sweep_enabled=True, temporal_rollups_enabled=False,
                background_leaf_prep_enabled=False, embeddings_enabled=False,
                large_output_externalization_enabled=False, l3_truncate_tokens=2,
                foreground_soft_seconds=35 if decision_extraction else 0,
                foreground_hard_seconds=185, summary_timeout_ms=60_000,
                assertions_enabled=True,
                summary_model="synthetic", foreground_prefetch_width=configured_width, **{switch: True},
            ) as engine:
                def call_llm(*, route_info, **kwargs):
                    if threading.current_thread() is threading.main_thread():
                        prefetch = getattr(engine._foreground_call_budget(), "prefetch", None)
                        if prefetch is not None:
                            # Finish the already-submitted synthetic calls before advancing the direct clock.
                            for future in tuple(prefetch.jobs.values()):
                                future.result(timeout=2)
                    return provider(route_info=route_info, **kwargs)

                auxiliary = ModuleType("agent.auxiliary_client")
                auxiliary.call_llm = call_llm
                patch.setitem(sys.modules, auxiliary.__name__, auxiliary)
                patch.setattr(engine_module, "extract_before_compaction",
                              lambda **kwargs: extraction.append(kwargs["serialized_messages"]))
                schedule_assertions = engine._schedule_pre_compaction_assertions

                def record_assertion_batch(_path, snapshots, _model, _timeout):
                    extraction.append(tuple(snapshot.store_id for snapshot in snapshots))
                    engine_module._ASSERTION_EXTRACTION_PROCESS_SLOT.release()
                    engine._assertion_extraction_idle.set()

                def schedule_and_wait(rows):
                    scheduled = schedule_assertions(rows)
                    assert not scheduled or engine._assertion_extraction_idle.wait(2)
                    return scheduled

                patch.setattr(engine, "_run_assertion_extraction_batch", record_assertion_batch)
                patch.setattr(engine, "_schedule_pre_compaction_assertions", schedule_and_wait)
                publish = engine._publish_leaf_node

                def record(node, *args, **kwargs):
                    result = publish(node, *args, **kwargs)
                    publications.append(asdict(node))
                    return result

                patch.setattr(engine, "_publish_leaf_node", record)
                view = deepcopy(stored)
                engine.ingest(view)
                caplog.clear()
                with caplog.at_level(logging.INFO, logger="hermes_lcm.foreground_prefetch"):
                    for _ in range(2 if decision_extraction else 1):
                        view = engine.compress(view, current_tokens=10_000)
                        passes.append((list(publications), view, list(extraction)))
                        publications.clear()
                        extraction.clear()
        messages = [(row.levelno, row.getMessage()) for row in caplog.records
                    if row.name == "hermes_lcm.foreground_prefetch"]
        return passes, [call for call in provider.calls if call[0]], messages

    serial, workers, messages = observe(1)
    assert all(publications and extraction for publications, _, extraction in serial)
    assert not workers
    assert not messages

    wide, workers, messages = observe(width)
    assert wide == serial
    if decision_extraction:
        assert not workers, "decision extraction started speculative provider calls"
        assert messages == [
            (logging.INFO, "LCM foreground prefetch: off while decision extraction is on "
             f"(width forced to 1; configured width={width})")
        ]
    else:
        assert workers, "assertion extraction prevented speculative provider calls"
        counts = [COUNTS.fullmatch(message) for _, message in messages]
        assert any(match and int(match[3]) > 0 for match in counts), "no prefetched leaf was used"


def test_width_one_does_not_read_extraction_or_host_settings(monkeypatch, caplog):
    from hermes_lcm import foreground_prefetch

    class SerialConfig:
        foreground_prefetch_width = 1

        def __getattr__(self, name):
            pytest.fail(f"width 1 read an unexpected setting: {name}")

    def read_host_width(_home):
        pytest.fail("width 1 read the host configuration")

    monkeypatch.setattr(foreground_prefetch, "hermes_auxiliary_compression_max_concurrency", read_host_width)
    with caplog.at_level(logging.INFO, logger="hermes_lcm.foreground_prefetch"):
        assert foreground_prefetch.ForegroundPrefetch.for_config(SerialConfig(), None) is None
    assert not caplog.records
