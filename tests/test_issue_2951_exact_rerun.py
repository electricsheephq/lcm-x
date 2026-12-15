"""Issue #2951: retry capped full-text recall for exact queries."""

import importlib.util
import json
import threading
from pathlib import Path

import pytest

import hermes_lcm.tools as lcm_tools
from hermes_lcm import evidence_compiler

from .test_issue_265_recall_fts_rerun import (
    CAPPED_REASON,
    MockProvider,
    _add_summary,
    _freeze_vector_store_clock,
    _reasons,
    _seed_summary_vectors,
    recall_case as recall_case,
    recall_engine as recall_engine,
)
from .test_proactive_recall_injection import _make_engine, _seed_cross_session_hit, _tail

IDENTIFIER = "inv_2041_x9"
QUOTED = '"cobalt harbor"'


@pytest.fixture
def exact_case(recall_case, monkeypatch):
    recall_case.engine._config.recall_exact_rerun_enabled = True
    monkeypatch.setattr(lcm_tools, "resolve_provider", lambda _config: MockProvider())
    return recall_case


@pytest.fixture
def expiring_fts_case(exact_case, monkeypatch):
    case = exact_case
    case.node = _add_summary(
        case.engine, "quarterly kanban migration summary", session_id="session-b",
        created_at=1.0, source_ids=[case.sid],
    )
    _seed_summary_vectors(case.engine, [(case.node, (1.0, 0.0))])
    deadlines, starts = [], []
    real_worker = lcm_tools._lcm_grep_full_text_with_deadline

    def record_deadline(args, *, deadline, **kwargs):
        deadlines.append(deadline)
        starts.append(case.clock[0])
        return real_worker(args, deadline=deadline, **kwargs)

    def slow_search(*_args, **_kwargs):
        # Simulate search taking its whole budget. The real worker checks the
        # clock after search returns and generates the timeout payload.
        case.clock[0] = deadlines[-1]
        return json.dumps({"results": []})

    monkeypatch.setattr(lcm_tools, "_lcm_grep_full_text_with_deadline", record_deadline)
    monkeypatch.setattr(lcm_tools, "_lcm_grep_full_text", slow_search)
    return case, deadlines, starts


def _recall(case, query, **kwargs):
    return json.loads(lcm_tools.lcm_recall({"query": query, "include": "all"}, engine=case.engine, **kwargs))


@pytest.mark.parametrize("query", [IDENTIFIER, QUOTED], ids=["identifier", "quoted"])
def test_exact_query_recovers_target_with_semantic_hits(exact_case, query):
    case = exact_case
    target = case.engine._store.append(
        "session-target", {"role": "user", "content": query.strip('"')}, source="chat",
    )
    case.make_fts()
    payload = _recall(case, query)
    assert case.starts == [100.0, 102.0]
    assert [call[0] for call in case.calls] == [102.0, 105.0]
    assert target in {hit.get("store_id") for hit in payload["hits"]}
    assert case.node in {hit.get("node_id") for hit in payload["hits"]}
    assert payload["provenance"]["fts_rerun"] is True
    assert CAPPED_REASON not in _reasons(payload)


@pytest.mark.parametrize(("query", "enabled", "capped_expiry"), [
    pytest.param("kanban migration", True, True, id="prose"),
    pytest.param(IDENTIFIER, False, True, id="switch-off"),
    pytest.param(IDENTIFIER, True, False, id="no-capped-expiry"),
])
def test_no_exact_rerun(exact_case, query, enabled, capped_expiry):
    case = exact_case
    case.engine._config.recall_exact_rerun_enabled = enabled
    case.make_fts(advance=capped_expiry)
    payload = _recall(case, query)
    assert [call[0] for call in case.calls] == [102.0]
    assert case.node in {hit.get("node_id") for hit in payload["hits"]}
    assert "fts_rerun" not in payload["provenance"]


def test_exact_query_does_not_rerun_after_request_deadline(exact_case, monkeypatch):
    case = exact_case
    case.make_fts()
    summary_arm = lcm_tools._lcm_recall_summary_arm

    def summary(*args, deadline, **kwargs):
        hits = summary_arm(*args, deadline=deadline, **kwargs)
        case.clock[0] = deadline
        return hits

    monkeypatch.setattr(lcm_tools, "_lcm_recall_summary_arm", summary)
    payload = _recall(case, IDENTIFIER)
    assert [call[0] for call in case.calls] == [102.0]
    assert case.node in {hit.get("node_id") for hit in payload["hits"]}
    assert CAPPED_REASON in _reasons(payload)
    assert "fts_rerun" not in payload["provenance"]


def test_expired_exact_rerun_keeps_semantic_session_evidence(expiring_fts_case):
    case, _, _ = expiring_fts_case
    payload = _recall(case, IDENTIFIER, delivery_unit="session")
    assert case.sid in {hit.get("store_id") for hit in payload["hits"]}
    assert payload["provenance"]["delivery"]["unit"] == "session"
    assert payload.get("timeout", False) is False
    assert "full-text rerun expired" in _reasons(payload)


def test_expired_exact_rerun_keeps_semantic_hits(expiring_fts_case):
    case, _, _ = expiring_fts_case
    payload = _recall(case, IDENTIFIER)
    assert payload.get("timeout", False) is False
    assert case.node in {hit.get("node_id") for hit in payload["hits"]}
    assert payload["provenance"]["fts_rerun"] is True
    assert payload["provenance"]["coverage"]["fts"] == "none"
    assert CAPPED_REASON in _reasons(payload)
    assert "full-text rerun expired" in _reasons(payload)


def test_busy_workers_skip_exact_rerun_and_keep_semantic_hits(expiring_fts_case, monkeypatch):
    case, deadlines, starts = expiring_fts_case
    real_arm = lcm_tools._lcm_recall_fts_arm
    # A fresh pool: workers abandoned by earlier tests in this process must not hold its slots.
    slots = threading.BoundedSemaphore(lcm_tools._LCM_FULL_TEXT_MAX_WORKERS)
    monkeypatch.setattr(lcm_tools, "_lcm_full_text_worker_slots", slots)

    def saturate_rerun(*args, **kwargs):
        if not deadlines:
            return real_arm(*args, **kwargs)
        acquired = 0
        try:
            for _ in range(lcm_tools._LCM_FULL_TEXT_MAX_WORKERS):
                assert slots.acquire(blocking=False)
                acquired += 1
            return real_arm(*args, **kwargs)
        finally:
            for _ in range(acquired):
                slots.release()

    monkeypatch.setattr(lcm_tools, "_lcm_recall_fts_arm", saturate_rerun)
    payload = _recall(case, IDENTIFIER)

    assert starts == [100.0, 102.0]
    assert payload.get("timeout", False) is False
    assert case.node in {hit.get("node_id") for hit in payload["hits"]}
    assert payload["provenance"]["coverage"]["fts"] == "none"
    reasons = _reasons(payload)
    assert CAPPED_REASON in reasons
    assert "full-text rerun skipped: workers busy" in reasons
    assert "full-text rerun expired" not in reasons


@pytest.mark.parametrize("semantic_hits", [True, False], ids=["optional", "base"])
def test_rerun_deadline_reserves_time_only_with_semantic_hits(expiring_fts_case, monkeypatch, semantic_hits):
    case, deadlines, starts = expiring_fts_case
    request_deadline = case.clock[0] + case.engine._config.recall_query_timeout_s
    if not semantic_hits:
        monkeypatch.setattr(lcm_tools, "_resolve_recall_provider", lambda *_args, **_kwargs: None)

    payload = _recall(case, IDENTIFIER)

    assert payload["provenance"]["fts_rerun"] is True
    assert starts == [100.0, 102.0]
    assert len(deadlines) == 2
    assert deadlines[0] == starts[1]
    assert case.clock[0] == deadlines[1]
    if semantic_hits:
        assert 0 < deadlines[1] - starts[1] <= (request_deadline - starts[1]) / 2
    else:
        assert deadlines[1] == request_deadline


def test_proactive_quoted_recall_does_not_retry_with_semantic_hits(tmp_path, monkeypatch):
    engine = _make_engine(tmp_path, recall_exact_rerun_enabled=True, recall_query_timeout_s=8.0)
    clock = [100.0]
    deadlines = []

    def expire_fts(*_args, deadline, **_kwargs):
        deadlines.append(deadline)
        clock[0] = deadline
        return [], {"timeout": True}

    try:
        _seed_cross_session_hit(engine)
        with monkeypatch.context() as patch:
            patch.setattr(lcm_tools.time, "monotonic", lambda: clock[0])
            _freeze_vector_store_clock(patch, clock)
            patch.setattr(lcm_tools, "resolve_provider", lambda _config: MockProvider())
            patch.setattr(lcm_tools, "_lcm_recall_fts_arm", expire_fts)
            message = engine._build_proactive_recall_message(_tail(QUOTED), "user", set())
        assert deadlines == [102.0]
        assert message is not None
        assert "kanban board dashboard sprint plan" in message["content"]
    finally:
        engine.shutdown()


def test_preanswer_quoted_recall_does_not_retry_with_semantic_hits(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "hermes_lcm.issue2951_plugin", Path(__file__).parents[1] / "__init__.py",
    )
    plugin = importlib.util.module_from_spec(spec)
    plugin.__package__ = "hermes_lcm"
    spec.loader.exec_module(plugin)
    engine = _make_engine(
        tmp_path, preanswer_evidence_enabled=True, preanswer_evidence_mode="requirements_v1",
        recall_exact_rerun_enabled=True, recall_query_timeout_s=8.0,
    )
    clock = [100.0]
    deadlines = []

    def expire_fts(*_args, deadline, **_kwargs):
        deadlines.append(deadline)
        clock[0] = deadline
        return [], {"timeout": True}

    def compile_evidence(question, *, retrieve, **_kwargs):
        return {"context": retrieve({"query": question, "include": "all"})}

    try:
        node = _seed_cross_session_hit(engine)
        with monkeypatch.context() as patch:
            patch.setattr(lcm_tools.time, "monotonic", lambda: clock[0])
            _freeze_vector_store_clock(patch, clock)
            patch.setattr(lcm_tools, "resolve_provider", lambda _config: MockProvider())
            patch.setattr(lcm_tools, "_lcm_recall_fts_arm", expire_fts)
            patch.setattr(evidence_compiler, "compile_preanswer_evidence", compile_evidence)
            result = plugin._pre_llm_context(
                engine, {"user_message": f"Who manages the {QUOTED} launch?", "baseline_refs": []},
            )
        payload = json.loads(result["context"])
        assert node in {hit.get("node_id") for hit in payload["hits"]}
        assert CAPPED_REASON in _reasons(payload)
        assert deadlines == [102.0]
    finally:
        engine.shutdown()
