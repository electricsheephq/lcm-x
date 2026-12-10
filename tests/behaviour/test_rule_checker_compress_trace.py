"""Compaction outcomes across the file-backed trace scenarios with the checker on."""

from __future__ import annotations

import json
import threading
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import pytest

from hermes_lcm import maintenance_scheduler, rule_checker, rule_checker_judge
from scripts.golden_outcome_gate import outcomes
from tests.behaviour import compress_trace_harness as traces

VARIANTS = {"valid": None, "raises": "judge_failed", "hangs": "judge_timeout"}
MODEL = "trace-rule-check-model"


def _checker_frontier(database, session_id, publications, limit):
    summaries, leaves, superseded_by = _read_nodes(database, session_id, publications, limit)
    # Give the checker a historical rule to judge even on a first publication.
    # This fixture enters only the worker's read snapshot, so the trace's
    # persisted rows and compaction inputs are identical in all four runs.
    older_id = min(summaries) - 1
    return {older_id: "Archive the draft after review. (#1)", **summaries}, leaves, superseded_by


_read_nodes = rule_checker._read_nodes


def _observe(case, root, variant, scope, monkeypatch):
    release = threading.Event()
    blocked = []

    def respond(prompt, model, _timeout, _deadline):
        assert model == MODEL
        if variant == "raises":
            raise RuntimeError("trace judge failure")
        if variant == "hangs":
            blocked.append(threading.current_thread())
            release.wait()
        data = json.loads(prompt.split("\nDATA\n", 1)[1])
        answer = {
            "evidence_node": None,
            "same_matter": 0.0,
            "withdrawn_or_replaced": 0.0,
            "finished": 0.0,
            "one_time_task": 0.0,
        }
        return json.dumps([answer for _ in data["rule_items"]])

    settings = (
        ("rule_check_enabled", variant != "off"),
        ("rule_check_model", MODEL),
        ("rule_check_timeout_ms", 50 if variant == "hangs" else 1000),
    )
    with monkeypatch.context() as patch:
        patch.setattr(rule_checker_judge, "_call_auxiliary", respond)
        try:
            return traces.observe(replace(case, overrides=case.overrides + settings), root,
                                  compress_scope=scope, capture_caller_input=True)
        finally:
            release.set()
            for thread in blocked:
                thread.join(2)
                assert not thread.is_alive(), "Stub judge failed to exit after release"


def _outcomes(events):
    # The compress gate has no caller-input event in its existing golden.
    return [event for event in events if event.startswith("input-after ") or outcomes("compress", [event])]


def test_rule_checker_preserves_compress_outcomes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    scheduler = maintenance_scheduler.rule_check_scheduler()
    schedule = scheduler.schedule
    scheduled = set()
    with_leaves = set()
    drains = []

    def record_schedule(key, job, **kwargs):
        accepted = schedule(key, job, **kwargs)
        if accepted:
            scheduled.add(Path(key[0]).parent)
        return accepted

    def observe_frontier(database, session_id, publications, limit):
        summaries, leaves, superseded_by = _checker_frontier(database, session_id, publications, limit)
        if leaves:
            with_leaves.add(database.parent)
        return summaries, leaves, superseded_by

    @contextmanager
    def scope(engine, use_public_wrapper):
        # The foreground trace has a logical clock. The worker, real judge
        # deadline, and scheduler drain use elapsed time.
        with monkeypatch.context() as patch:
            for module in (maintenance_scheduler, rule_checker, rule_checker_judge):
                patch.setattr(module, "time", time)
            if not use_public_wrapper:
                # Direct calls preserve the harness's pre-survival-fit boundary.
                # Open the publication collector the real engine wrapper owns.
                engine._rollup_compaction.scopes = set()
            try:
                yield
            finally:
                if not use_public_wrapper:
                    del engine._rollup_compaction.scopes
                    engine._schedule_rule_check()
                owner = getattr(engine, "_rule_checker", None)
                if owner is not None:
                    drains.append(scheduler.drain_owner(owner, timeout=2))

    monkeypatch.setattr(rule_checker, "_read_nodes", observe_frontier)
    monkeypatch.setattr(scheduler, "schedule", record_schedule)
    monkeypatch.setattr(rule_checker, "count_tokens", len)
    golden = json.loads(traces.GOLDEN.read_text())
    reference = {}
    counts = {variant: [0, 0, 0] for variant in VARIANTS}
    try:
        for case in traces.SCENARIOS:
            root = tmp_path / "off" / case.name
            events = _observe(case, root, "off", scope, monkeypatch)
            assert root not in scheduled, f"{case.name}: the disabled checker scheduled work"
            difference = traces.first_difference(outcomes("compress", golden[case.name]), outcomes("compress", events))
            assert difference is None, f"{case.name}, checker off versus golden: {difference}"
            reference[case.name] = _outcomes(events)

        for variant, expected_reason in VARIANTS.items():
            tally = counts[variant]
            judged = 0
            for case in traces.SCENARIOS:
                root = tmp_path / variant / case.name
                events = _observe(case, root, variant, scope, monkeypatch)
                tally[0] += 1
                tally[1] += root in scheduled
                assert all(drains), f"{case.name}, {variant}: checker drain timed out"
                difference = traces.first_difference(reference[case.name], _outcomes(events))
                assert difference is None, f"{case.name}, {variant}: first differing outcome event {difference}"
                tally[2] += 1
                if root in scheduled:
                    runs = [
                        json.loads(line)
                        for path in (root / "lcm-rule-check").glob("*/findings-*.jsonl")
                        for line in path.read_text().splitlines()
                    ]
                    run_lines = [run for run in runs if run["type"] == "run"]
                    assert run_lines, f"{case.name}, {variant}: no checker run was recorded"
                    if root in with_leaves:
                        assert any(run["counts"]["requests"] > 0 and run["reason"] == expected_reason
                                   for run in run_lines), f"{case.name}, {variant}: unexpected judge behavior"
                        judged += 1
                    else:
                        assert all(run["counts"]["requests"] == 0 and run["reason"] is None for run in run_lines)
            assert tally[1] > 0, f"{variant}: no trace scenario scheduled a checker job"
            assert judged > 0, f"{variant}: no trace scenario called the judge"
    finally:
        for variant, (run, jobs, equal) in counts.items():
            print(f"{variant}: scenarios run={run}, scheduled={jobs}, equal={equal}")
