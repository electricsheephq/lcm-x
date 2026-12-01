"""Offline checks for parallel foreground leaf summaries."""

import hashlib
import logging
import re
import sys
import threading
import time
from dataclasses import asdict
from collections import Counter
from types import ModuleType, SimpleNamespace

import pytest

from hermes_lcm.config import LCMConfig
from tests.harness import engine_context, pin_char_counter

SUMMARY = "Earlier turns, digest {}.\nExpand for details about: synthetic turns"
COUNTS = re.compile(r"LCM foreground prefetch: width=(\d+) planned=(\d+) hits=(\d+) wasted=(\d+)")


class Provider:
    def __init__(self, *, mode="", rendezvous=0, clock=None):
        self.mode = mode
        self.barrier = threading.Barrier(rendezvous, timeout=2) if rendezvous else None
        self.clock = clock
        self.lock = threading.Lock()
        self.calls = []
        self.active = self.peak = 0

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
        started = self.clock.monotonic() if self.clock is not None else 0
        try:
            if self.barrier and number <= self.barrier.parties:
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
        rendezvous=0, host_width=4, catchup=False, clock=None, instrument=None):
    caplog.clear()
    pin_char_counter(monkeypatch)
    provider = Provider(mode=mode, rendezvous=rendezvous, clock=clock)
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
            tmp_path, window=200_000, conversation_id="conv", platform="telegram",
            fresh_tail_count=2, leaf_chunk_tokens=400, context_threshold=0.001,
            threshold_full_sweep_enabled=True, temporal_rollups_enabled=False,
            background_leaf_prep_enabled=False, embeddings_enabled=False,
            large_output_externalization_enabled=False, large_output_active_replay_stubbing_enabled=False,
            max_assembly_tokens=100_000, l3_truncate_tokens=2, custom_instructions="Keep synthetic labels.",
            foreground_soft_seconds=soft, foreground_hard_seconds=185, summary_timeout_ms=60_000,
            summary_model="synthetic", summary_spend_max_calls=100,
        ) as engine:
            engine._config.foreground_prefetch_width = width
            home = tmp_path / "home"
            home.mkdir(exist_ok=True)
            (home / "config.yaml").write_text(f"auxiliary:\n  compression:\n    max_concurrency: {host_width}\n")
            stored = [
                {"role": role, "content": f"{role} synthetic turn {turn}:" + " alpha beta gamma delta" * 28}
                for turn in range(10) for role in ("user", "assistant")
            ]
            view = stored[-2:] if shape in {"hidden", "restart"} else stored
            engine.ingest(stored)
            if shape == "restart":
                engine.on_session_start("S", conversation_id="conv", context_length=200_000, platform="telegram")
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
                return result

            patch.setattr(engine, "_publish_leaf_node", record)
            if instrument is not None:
                instrument(engine, patch)
            with caplog.at_level(logging.INFO, logger="hermes_lcm"):
                returned = engine.compress(view, current_tokens=10_000)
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


@pytest.mark.parametrize("shape", ["ordinary", "hidden", "restart"])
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


def test_t3_planner_leaves_no_trace(tmp_path, monkeypatch, caplog):
    from hermes_lcm import foreground_prefetch

    original = foreground_prefetch.plan_successors
    checked = []

    def spy(engine, state, leaf, dependent_ids, limit):
        def snapshot():
            connections = (engine._store.connection, engine._dag._conn, engine._lifecycle._conn)
            return (
                [list(connection.iterdump()) for connection in connections],
                dict(vars(state.budget)), dict(engine._compress_run.store_ids_by_message_id or {}),
                engine._last_compacted_store_id, len(caplog.records),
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


@pytest.mark.parametrize("mode", ["raise", "timeout"])
def test_t5_failure_isolated_and_stops_prefetch(tmp_path, monkeypatch, caplog, mode):
    base = run(tmp_path / "serial", monkeypatch, caplog, 1)
    wide = run(tmp_path / "wide", monkeypatch, caplog, 2, mode=mode, rendezvous=2)
    assert wide[:2] == base[:2]
    assert sum(row[0] for row in wide[3].calls) == 1
    assert wide[2] == (2, 1, 0, 1)


@pytest.mark.parametrize("reason", ["soft", "catchup", "late"])
def test_t6_honors_budget_and_drains_workers(tmp_path, monkeypatch, caplog, reason):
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
