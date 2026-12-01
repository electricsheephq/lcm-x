"""Publication parity for compress-trace scenarios with multiple foreground leaves."""

import logging
import threading
from dataclasses import asdict, replace

import pytest

from hermes_lcm import escalation
from hermes_lcm.engine import LCMEngine
from hermes_lcm.foreground_prefetch import ForegroundPrefetch, effective_width
from tests.behaviour import compress_trace_harness as harness
from tests.test_foreground_prefetch import COUNTS


MULTI_LEAF_CASES = {
    "leaf-phase-soft-extraction", "finish-repeat-condensation-skipped", "finish-post-drain-read-error",
    "finish-callable-telemetry", "dynamic-leaf-passes", "sweep-drain-condense", "sweep-pre-leaf-condensation",
    "budget-partial-pass", "resume-after-interruption", "resume-unadopted-commit",
    "dynamic-fresh-tail-yield", "sweep-fresh-tail-yield", "sweep-pass-budget", "post-leaf-condensation-rejected",
    "post-leaf-publication-conflict", "retained-tail-occurrence-escape", "replayed-summary-scaffold",
    "default-sweep-target", "optional-extraction-host-unavailable", "publish-advance-hidden-drain",
    "publish-advance-dynamic-empty", "publish-advance-deferred-short", "selection-pressure-sweep",
}


@pytest.mark.parametrize("case", [case for case in harness.SCENARIOS if case.name in MULTI_LEAF_CASES],
                         ids=lambda case: case.name)
def test_t2_trace_publication_parity(case, tmp_path, monkeypatch):
    original_provider = harness.Provider.__call__
    original_advance = LCMEngine._advance_after_leaf
    original_compress = LCMEngine._compress_impl
    original_replay = ForegroundPrefetch._replay
    publications = []

    def provider(self, prompt, *args, **kwargs):
        digest = harness.fingerprint(self.canonical.text(prompt))[:12]
        stable = f"Earlier turns, digest {digest}.\nExpand for details about: turns"
        if threading.current_thread().name.startswith("lcm-foreground-prefetch"):
            if self.case.mode != "healthy":
                # Scripted scenarios mutate the store or clock on specific
                # foreground calls. Leave those effects to the real loop.
                raise RuntimeError("scripted case requires foreground")
            return stable
        response = original_provider(self, prompt, *args, **kwargs)
        return stable if response and response.startswith("Earlier turns, call ") else response

    def advance(engine, state, leaf, finish):
        result = original_advance(engine, state, leaf, finish)
        if leaf.node is not None and leaf.prepared is None:
            row = asdict(leaf.node)
            row.update(frontier=engine._last_compacted_store_id, level=leaf.level,
                       route=engine._summary_circuit_breaker.route_status([engine._config.summary_model]))
            publications.append(row)
        return result

    def compress(engine, *args, **kwargs):
        width = effective_width(engine._config, engine._hermes_home)
        budget = engine._foreground_budget
        # Some trace scenarios drive the private entry with a supplied budget.
        if width == 1 or budget is None or getattr(budget, "prefetch", None) is not None:
            return original_compress(engine, *args, **kwargs)
        prefetch = budget.prefetch = ForegroundPrefetch(width)
        try:
            return original_compress(engine, *args, **kwargs)
        finally:
            prefetch.close()
            del budget.prefetch

    def replay(speculation, *args):
        original_replay(speculation, *args)
        # Preserve logical call numbering for the harness's branch assertions.
        escalation._call_llm_for_summary.calls += 1

    monkeypatch.setattr(harness.Provider, "__call__", provider)
    monkeypatch.setattr(LCMEngine, "_advance_after_leaf", advance)
    monkeypatch.setattr(LCMEngine, "_compress_impl", compress)
    monkeypatch.setattr(ForegroundPrefetch, "_replay", staticmethod(replay))

    def observe(width):
        publications.clear()
        counts = []

        class CaptureCounts(logging.Handler):
            def emit(self, record):
                if match := COUNTS.fullmatch(record.getMessage()):
                    counts.append(tuple(map(int, match.groups())))

        logger = logging.getLogger("hermes_lcm.foreground_prefetch")
        level, handler = logger.level, CaptureCounts()
        overrides = tuple(dict(case.overrides, foreground_prefetch_width=width).items())
        # The golden observer disables propagation on plugin loggers.
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        try:
            events = harness.observe(replace(case, overrides=overrides), tmp_path / str(width))
        finally:
            logger.removeHandler(handler)
            logger.setLevel(level)
            handler.close()
        returned = [event for event in events if event.startswith(("return ", "raise "))]
        print(f"{case.name} width={width}: leaves={len(publications)} counts={counts}")
        return list(publications), returned, counts

    baseline, returned, counts = observe(1)
    assert len(baseline) >= 2
    assert not counts
    for width in (2, 3):
        wide, wide_returned, counts = observe(width)
        assert wide == baseline
        assert wide_returned == returned
        assert counts
        for effective, planned, hits, wasted in counts:
            assert effective == width
            assert 0 <= wasted == planned - hits <= width
