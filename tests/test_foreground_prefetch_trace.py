"""Publication parity for compress-trace scenarios with multiple foreground leaves."""

import logging
import threading
from dataclasses import asdict, replace

import pytest

from hermes_lcm import escalation
from hermes_lcm.engine import LCMEngine
from hermes_lcm.foreground_prefetch import ForegroundPrefetch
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

SPLIT_PASS_CASES = {
    "resume-unadopted-commit", "retained-tail-occurrence-escape", "replayed-summary-scaffold",
}

# Keep call-number-dependent clock, interruption and SQLite effects on the
# foreground thread. These cases prove fallback instead of a cache hit.
SCRIPTED_WORKER_FAILURES = {
    "finish-repeat-condensation-skipped": "reject the first two condensation calls",
    "finish-post-drain-read-error": "deny a lifecycle read after the scripted commit",
    "budget-partial-pass": "advance the foreground clock per direct call",
    "resume-after-interruption": "interrupt the second call before retry",
    "post-leaf-condensation-rejected": "reject calls after the leaf phase",
    "post-leaf-publication-conflict": "change row ownership on the second call",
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
            if reason := SCRIPTED_WORKER_FAILURES.get(self.case.name):
                raise RuntimeError(reason)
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
        budget = engine._foreground_budget
        # Some trace scenarios drive the private entry with a supplied budget.
        if budget is None or getattr(budget, "prefetch", None) is not None:
            return original_compress(engine, *args, **kwargs)
        prefetch = ForegroundPrefetch.for_config(engine._config, engine._hermes_home)
        if prefetch is None:
            return original_compress(engine, *args, **kwargs)
        budget.prefetch = prefetch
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

    def observe(scenario, width):
        publications.clear()
        counts = []

        class CaptureCounts(logging.Handler):
            def emit(self, record):
                if match := COUNTS.fullmatch(record.getMessage()):
                    counts.append(tuple(map(int, match.groups())))

        logger = logging.getLogger("hermes_lcm.foreground_prefetch")
        level, handler = logger.level, CaptureCounts()
        overrides = tuple(dict(scenario.overrides, foreground_prefetch_width=width).items())
        # The golden observer disables propagation on plugin loggers.
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        try:
            events = harness.observe(replace(scenario, overrides=overrides),
                                     tmp_path / ("sweep" if scenario.sweep else "regular") / str(width))
        finally:
            logger.removeHandler(handler)
            logger.setLevel(level)
            handler.close()
        returned = [event for event in events if event.startswith(("return ", "raise "))]
        print(f"{scenario.name} sweep={scenario.sweep} width={width}: leaves={len(publications)} counts={counts}")
        return list(publications), returned, counts

    def compare(scenario, *, require_hit):
        overrides = dict(scenario.overrides)
        extraction_on = overrides.get("extraction_enabled") or overrides.get("assertion_extraction_enabled")
        baseline, returned, counts = observe(scenario, 1)
        assert len(baseline) >= 2
        assert not counts
        for width in (2, 3):
            wide, wide_returned, counts = observe(scenario, width)
            assert wide == baseline
            assert wide_returned == returned
            if extraction_on:
                assert not counts
                continue
            assert counts
            if require_hit:
                assert any(hits > 0 for _, _, hits, _ in counts)
            for effective, planned, hits, wasted in counts:
                assert effective == width
                assert 0 <= wasted == planned - hits <= width

    compare(case, require_hit=case.name not in SCRIPTED_WORKER_FAILURES and case.name not in SPLIT_PASS_CASES)
    if case.name in SPLIT_PASS_CASES:
        # observed, for the owner: the golden shapes publish once per pass.
        # Keep their parity checks and enable a sweep to exercise real hits.
        compare(replace(case, sweep=True), require_hit=True)
