"""Issue #3629: full-text worker pressure and deadline outcomes in recall."""

import json
import logging
import threading
from contextlib import contextmanager

import pytest

import hermes_lcm.tools as lcm_tools
from hermes_lcm.engine import LCMEngine

from .test_issue_265_recall_fts_rerun import (
    CAPPED_REASON,
    QUERY,
    MockProvider,
    _reasons,
    _seed_summary_vectors,
    recall_case as recall_case,
    recall_engine as recall_engine,
)
from .test_proactive_recall_injection import _make_engine, _seed_cross_session_hit, _tail

ARM_BUSY = "full-text arm skipped: workers busy"
RERUN_BUSY = "full-text rerun skipped: workers busy"


@pytest.fixture
def full_text_slots(monkeypatch):
    slots = threading.BoundedSemaphore(lcm_tools._LCM_FULL_TEXT_MAX_WORKERS)
    monkeypatch.setattr(lcm_tools, "_lcm_full_text_worker_slots", slots)
    return slots


@contextmanager
def _hold_all_slots(slots):
    acquired = 0
    try:
        for _ in range(lcm_tools._LCM_FULL_TEXT_MAX_WORKERS):
            assert slots.acquire(blocking=False)
            acquired += 1
        yield
    finally:
        for _ in range(acquired):
            slots.release()


def _dispatch(case, caplog, *, query=QUERY, include="all"):
    engine = case.engine
    engine._disabled_tool_names = lambda: set()
    with caplog.at_level(logging.INFO, logger=lcm_tools.__name__):
        result = LCMEngine.handle_tool_call(engine, "lcm_recall", {"query": query, "include": include})
    timing, = [rec.message for rec in caplog.records if rec.message.startswith("LCM recall timing: ")]
    return json.loads(result), timing.split()


@pytest.mark.parametrize("direct_exception", [False, True], ids=["full-pool", "direct-exception"])
def test_busy_first_attempt_keeps_semantic_hits(recall_case, full_text_slots, monkeypatch, caplog, direct_exception):
    case = recall_case
    _seed_summary_vectors(case.engine, [(case.node, (1.0, 0.0))])
    monkeypatch.setattr(lcm_tools, "resolve_provider", lambda _config: MockProvider())
    if direct_exception:
        def busy(*args, **kwargs):
            raise lcm_tools._WorkerCapacityError("full-text worker capacity exhausted")

        monkeypatch.setattr(lcm_tools, "_lcm_recall_fts_arm", busy)

    with _hold_all_slots(full_text_slots):
        result, timing = _dispatch(case, caplog)

    assert case.node in {hit.get("node_id") for hit in result["hits"]}
    assert result["provenance"]["coverage"]["fts"] == "none"
    assert "_workers_busy" not in json.dumps(result)
    assert ARM_BUSY in _reasons(result)
    assert "timeout" not in result
    assert "fts_runs=busy" in timing


@pytest.mark.parametrize("failure", ["provider", "scan"])
def test_busy_summary_fallback(recall_case, full_text_slots, monkeypatch, caplog, failure):
    case = recall_case
    if failure == "provider":
        monkeypatch.setattr(lcm_tools, "_resolve_recall_provider", lambda *a, **k: None)
    else:
        def fail(*args, **kwargs):
            raise RuntimeError("synthetic summary scan failure")

        _seed_summary_vectors(case.engine, [(case.node, (1.0, 0.0))])
        monkeypatch.setattr(lcm_tools, "resolve_provider", lambda _config: MockProvider())
        monkeypatch.setattr(lcm_tools, "_lcm_recall_summary_arm", fail)

    with _hold_all_slots(full_text_slots):
        result, timing = _dispatch(case, caplog, include="summaries")

    assert result["provenance"]["coverage"]["fts"] == "none"
    assert ARM_BUSY in _reasons(result)
    assert "timeout" not in result
    assert "fts_runs=busy" in timing


@pytest.mark.parametrize("optional", [False, True], ids=["no-semantic-hits", "exact"])
def test_busy_rerun_keeps_capped_reason(recall_case, full_text_slots, monkeypatch, caplog, optional):
    case = recall_case
    case.engine._config.recall_exact_rerun_enabled = optional
    if optional:
        monkeypatch.setattr(lcm_tools, "resolve_provider", lambda _config: MockProvider())
    else:
        monkeypatch.setattr(lcm_tools, "_resolve_recall_provider", lambda *a, **k: None)
    real_fts = lcm_tools._lcm_recall_fts_arm

    def rerun_with_busy_pool(engine, query, *, deadline, **kwargs):
        if case.clock[0] == 100.0:
            case.clock[0] = deadline
            return [], {"timeout": True}
        with _hold_all_slots(full_text_slots):
            return real_fts(engine, query, deadline=deadline, **kwargs)

    _seed_summary_vectors(case.engine, [(case.node, (1.0, 0.0))])
    monkeypatch.setattr(lcm_tools, "_lcm_recall_fts_arm", rerun_with_busy_pool)
    result, timing = _dispatch(case, caplog, query=f'"{QUERY}"')

    assert result["provenance"]["fts_rerun"] is True
    assert result["provenance"]["coverage"]["fts"] == "none"
    assert CAPPED_REASON in _reasons(result)
    assert RERUN_BUSY in _reasons(result)
    assert "timeout" not in result
    assert "fts_runs=capped,busy" in timing


def test_proactive_recall_injects_semantic_hit_when_full_text_is_busy(tmp_path, full_text_slots, monkeypatch):
    engine = _make_engine(tmp_path)
    monkeypatch.setattr(lcm_tools, "resolve_provider", lambda _config: MockProvider())
    try:
        _seed_cross_session_hit(engine)
        with _hold_all_slots(full_text_slots):
            message = engine._build_proactive_recall_message(_tail(), "user", set())
        assert message is not None
        assert "kanban board dashboard sprint plan" in message["content"]
    finally:
        engine.shutdown()


@pytest.mark.parametrize(("second", "code"), [("real", "ok"), ("expire", "expired"), ("fail", "error")])
def test_timing_logs_capped_attempt_and_rerun_outcome(recall_case, full_text_slots, monkeypatch, caplog, second, code):
    case = recall_case
    if second == "expire":
        case.engine._config.recall_exact_rerun_enabled = True
        monkeypatch.setattr(lcm_tools, "resolve_provider", lambda _config: MockProvider())
    else:
        monkeypatch.setattr(lcm_tools, "_resolve_recall_provider", lambda *a, **k: None)
    case.make_fts(second=second)
    result, timing = _dispatch(case, caplog, query=f'"{QUERY}"')

    assert result["provenance"]["fts_rerun"] is True
    if second == "expire":
        assert "full-text rerun expired" in _reasons(result)
        assert "timeout" not in result
    assert f"fts_runs=capped,{code}" in timing


def test_uncapped_deadline_expiry_still_sets_timeout(recall_case, monkeypatch, caplog):
    case = recall_case
    case.engine._config.embeddings_enabled = False
    case.make_fts(capped=False)
    result, timing = _dispatch(case, caplog)

    assert case.clock[0] == 108.0
    assert result["timeout"] is True
    assert "full-text arm unavailable" in _reasons(result)
    assert "fts_runs=expired" in timing


def test_raised_timeout_reports_expired_without_request_timeout(recall_case, monkeypatch, caplog):
    def expire(*args, **kwargs):
        raise TimeoutError("synthetic full-text arm deadline")

    recall_case.engine._config.embeddings_enabled = False
    monkeypatch.setattr(lcm_tools, "_lcm_recall_fts_arm", expire)
    result, timing = _dispatch(recall_case, caplog)

    assert "full-text arm unavailable" in _reasons(result)
    assert "timeout" not in result
    assert "fts_runs=expired" in timing


def test_unexpected_full_text_exception_is_logged_and_propagates(recall_case, monkeypatch, caplog):
    error = RuntimeError("synthetic full-text arm failure")

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(lcm_tools, "_lcm_recall_fts_arm", fail)
    with pytest.raises(RuntimeError) as caught:
        _dispatch(recall_case, caplog)

    assert caught.value is error
    timing, = [rec.message for rec in caplog.records if rec.message.startswith("LCM recall timing: ")]
    assert "fts_runs=error" in timing.split()


def test_timing_logs_none_without_full_text_run(recall_case, monkeypatch, caplog):
    case = recall_case
    _seed_summary_vectors(case.engine, [(case.node, (1.0, 0.0))])
    monkeypatch.setattr(lcm_tools, "resolve_provider", lambda _config: MockProvider())
    result, timing = _dispatch(case, caplog, include="summaries")

    assert result["provenance"]["arms_run"] == ["summary"]
    assert "fts_runs=none" in timing
