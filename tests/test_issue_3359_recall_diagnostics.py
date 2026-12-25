"""Recall and embedding-readiness receipts on synthetic stores (#3359)."""

import json
import re
import logging
import sqlite3
from contextlib import closing
from types import SimpleNamespace

import pytest

from hermes_lcm import command, evidence_compiler, evidence_pack, recall_session, tokens, tools, vector_store
from hermes_lcm.__init__ import _make_wrapped_handler, _preanswer_recall
from hermes_lcm.engine import LCMEngine
from hermes_lcm.vector_store import KNNResult, VectorStore
from tests.harness import engine_context
from tests.test_lcm_recall import recall_engine  # noqa: F401 - shared pytest fixture

QUERY = "needle-fixture"
STAGES = {"total", "scope", "fts", "embed_summary", "summary", "embed_chunk", "chunk", "fusion"}


@pytest.fixture
def timed_recall(recall_engine, monkeypatch):  # noqa: F811 - pytest fixture
    engine = recall_engine
    engine._disabled_tool_names = lambda: set()
    engine.handle_tool_call = LCMEngine.handle_tool_call.__get__(engine)
    engine._config.recall_query_timeout_s = 8.0
    clock = [100.0]
    monkeypatch.setattr(tools.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(vector_store, "_monotonic", lambda: clock[0])  # the store reads the same deadline
    monkeypatch.setattr(tools.time, "time", lambda: 1700000000)
    monkeypatch.setattr(tools, "_lcm_recall_has_usable_vector_corpus", lambda *a, **k: True)
    provider = SimpleNamespace(provider_id="mock", model_id="mock-model")
    monkeypatch.setattr(tools, "_resolve_recall_provider", lambda *a, **k: provider)
    monkeypatch.setattr(tools, "_lcm_grep_embed_query", lambda *a, **k: [1.0, 0.0])
    store_id = engine._store.append("session-cur", {"role": "user", "content": QUERY})
    hit = dict(kind="message_excerpt", store_id=store_id, session_id="session-cur",
               timestamp=1700000000, snippet=QUERY, role="user", from_current_session=True)

    def chunk(*args, **kwargs):
        clock[0] += 0.125
        return [hit], "full", None, None

    monkeypatch.setattr(tools, "_lcm_recall_chunk_arm", chunk)
    return engine, clock


def _cap_fts(monkeypatch, clock):
    def fts(*args, deadline, **kwargs):
        clock[0] = deadline
        return [], {"timeout": True}

    monkeypatch.setattr(tools, "_lcm_recall_fts_arm", fts)


def _assert_timing(elapsed, stages=STAGES):
    assert set(elapsed) == stages
    assert all(type(value) is int and value >= 0 for value in elapsed.values())
    assert elapsed["total"] >= sum(value for stage, value in elapsed.items() if stage != "total") - 2


@pytest.mark.parametrize("cut", [False, True])
def test_fastembed_provider_stage_is_logged_and_included_only_in_cut_answer(timed_recall, monkeypatch, caplog, cut):
    from hermes_lcm import embedding_maintenance

    engine, clock = timed_recall
    engine._config.embedding_provider = "fastembed"
    engine._config.embedding_model = "fixture-model"
    monkeypatch.setattr(tools, "default_semantic_cpu_limited", lambda config: False)
    monkeypatch.setattr(tools, "_lcm_recall_catchup_reason", lambda *a: None)
    monkeypatch.setattr(embedding_maintenance, "local_model_state", lambda config: ("present", ""))

    def probe(config):
        clock[0] += 0.25
        return {"available": True}

    monkeypatch.setattr(tools, "probe_provider_availability", probe)
    if cut:
        _cap_fts(monkeypatch, clock)
    with caplog.at_level(logging.INFO, logger=tools.__name__):
        result = json.loads(engine.handle_tool_call("lcm_recall", {"query": QUERY}))
    timing, = _timing_records(caplog)
    assert "provider_ms=250" in timing.message
    elapsed = result["provenance"].get("elapsed_ms")
    if cut:
        _assert_timing(elapsed, STAGES | {"provider"})
        assert elapsed["provider"] == 250
    else:
        assert elapsed is None


def test_capped_fts_times_each_stage(timed_recall, monkeypatch, caplog):
    engine, clock = timed_recall
    _cap_fts(monkeypatch, clock)
    with caplog.at_level(logging.INFO, logger=tools.__name__):
        result = json.loads(engine.handle_tool_call("lcm_recall", {"query": QUERY}))
    elapsed = result["provenance"]["elapsed_ms"]
    _assert_timing(elapsed)
    assert 1999 <= elapsed["fts"] <= 2001
    assert elapsed["chunk"] == 125
    assert "timeout" not in result
    timing, = _timing_records(caplog)
    assert "fts_capped=True" in timing.message


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("registered", [False, True], ids=["native", "registered"])
def test_complete_recall_logs_timing_without_changing_answer(timed_recall, caplog, enabled, registered):
    engine, _ = timed_recall
    engine._config.embeddings_enabled = enabled
    args = {"query": QUERY}
    with caplog.at_level(logging.INFO, logger=tools.__name__):
        if registered:
            raw = _make_wrapped_handler("lcm_recall", engine)(args)
        else:
            raw = engine.handle_tool_call("lcm_recall", args)
    result = json.loads(raw)
    assert "elapsed_ms" not in result["provenance"]
    assert "timeout" not in result
    timing, = _timing_records(caplog)
    fields = dict(part.split("=", 1) for part in timing.message.removeprefix("LCM recall timing: ").split())
    assert fields.pop("timeout") == fields.pop("fts_capped") == "False"
    assert fields.pop("arms_run") == ",".join(result["provenance"]["arms_run"])
    assert fields.pop("fts_runs") == "ok"
    assert QUERY not in timing.message and "session-cur" not in timing.message
    stages = STAGES if enabled else {"total", "scope", "fts", "fusion"}
    assert all(key.endswith("_ms") for key in fields)
    _assert_timing({key.removesuffix("_ms"): int(value) for key, value in fields.items()}, stages)


@pytest.mark.parametrize("preanswer", [False, True], ids=["direct", "preanswer-dispatch"])
def test_internal_recall_keeps_cut_timing_without_info_log(timed_recall, monkeypatch, caplog, preanswer):
    engine, clock = timed_recall
    _cap_fts(monkeypatch, clock)
    args = {"query": QUERY}
    with caplog.at_level(logging.INFO, logger=tools.__name__):
        if preanswer:
            raw = _preanswer_recall(engine, args)
        else:
            raw = tools.lcm_recall(args, engine=engine)
    result = json.loads(raw)
    _assert_timing(result["provenance"]["elapsed_ms"])
    assert not _timing_records(caplog)


def _timing_records(caplog):
    return [record for record in caplog.records
            if record.name == tools.__name__ and record.levelno == logging.INFO
            and record.message.startswith("LCM recall timing: ")]


def test_recall_dispatch_accepts_handler_without_extra_keywords(timed_recall, monkeypatch, caplog):
    engine, _ = timed_recall
    args = {"query": QUERY}

    def handler(tool_args, *, engine):
        assert tool_args == args
        assert engine is expected_engine
        return '{"handled": true}'

    expected_engine = engine
    monkeypatch.setattr(tools, "lcm_recall", handler)
    with caplog.at_level(logging.INFO, logger=tools.__name__):
        assert engine.handle_tool_call("lcm_recall", args) == '{"handled": true}'
    assert not _timing_records(caplog)


@pytest.mark.parametrize("consumer", ["pack", "proposal", "auto"])
def test_evidence_tool_recall_does_not_log(timed_recall, monkeypatch, caplog, consumer):
    engine, clock = timed_recall
    _cap_fts(monkeypatch, clock)

    def consume(*args, retrieve, **kwargs):
        return {"recall": retrieve({"query": QUERY})}

    monkeypatch.setattr(evidence_pack, "build_evidence_pack", consume)
    monkeypatch.setattr(evidence_compiler, "compile_evidence", consume)
    monkeypatch.setattr(evidence_compiler, "compile_preanswer_evidence", consume)
    with caplog.at_level(logging.INFO, logger=tools.__name__):
        if consumer == "pack":
            result = tools.lcm_evidence_pack({}, engine=engine)
        else:
            result = json.loads(tools.lcm_compile_evidence({"mode": consumer}, engine=engine))
    _assert_timing(json.loads(result["recall"])["provenance"]["elapsed_ms"])
    assert not _timing_records(caplog)


def test_nested_direct_recall_logs_only_outer_timing(timed_recall, monkeypatch, caplog):
    engine, _ = timed_recall
    coerce_query = tools._coerce_query_arg

    def coerce_with_nested_recall(query):
        if query == QUERY:
            assert tools.lcm_recall({}, engine=engine) == '{"error": "No query provided"}'
        return coerce_query(query)

    monkeypatch.setattr(tools, "_coerce_query_arg", coerce_with_nested_recall)
    with caplog.at_level(logging.INFO, logger=tools.__name__):
        engine.handle_tool_call("lcm_recall", {"query": QUERY})
    timing, = _timing_records(caplog)
    assert "fts_ms=" in timing.message


def test_recall_dispatch_exception_logs_and_resets_context(timed_recall, monkeypatch, caplog):
    engine, _ = timed_recall
    failure = RuntimeError("handler failed")

    def fail(kwargs):
        raise failure

    monkeypatch.setattr(tools, "_require_engine", fail)
    with caplog.at_level(logging.INFO, logger=tools.__name__):
        with pytest.raises(RuntimeError) as caught:
            engine.handle_tool_call("lcm_recall", {"query": QUERY})
    assert caught.value is failure
    assert tools._recall_dispatch_timing.get() is None
    assert len(_timing_records(caplog)) == 1


@pytest.mark.parametrize("handler_raises", [False, True], ids=["answer", "exception"])
def test_recall_timing_writer_failure_preserves_handler_outcome(
    timed_recall, monkeypatch, caplog, handler_raises,
):
    engine, _ = timed_recall
    failure = ValueError("handler failed")

    def fail_handler(kwargs):
        raise failure

    def fail_writer(timing):
        raise RuntimeError("timing writer failed")

    monkeypatch.setattr(tools._RecallTiming, "log", fail_writer)
    with caplog.at_level(logging.DEBUG, logger=tools.__name__):
        if handler_raises:
            monkeypatch.setattr(tools, "_require_engine", fail_handler)
            with pytest.raises(ValueError) as caught:
                engine.handle_tool_call("lcm_recall", {"query": QUERY})
            assert caught.value is failure
        else:
            args = {"query": QUERY}
            expected = tools._lcm_recall_with_stored_dates(tools.lcm_recall(args, engine=engine), ensure_ascii=True)
            assert engine.handle_tool_call("lcm_recall", args) == expected
    assert tools._recall_dispatch_timing.get() is None
    record, = (r for r in caplog.records if r.message == "LCM recall timing log failed")
    assert record.levelno == logging.DEBUG


def test_rejected_recall_logs_once_without_answer_timing(timed_recall, caplog):
    engine, _ = timed_recall
    with caplog.at_level(logging.INFO, logger=tools.__name__):
        raw = engine.handle_tool_call("lcm_recall", {"query": QUERY, "limit": 0})
    assert raw == '{"error": "limit must be a positive integer"}'
    timing, = _timing_records(caplog)
    assert QUERY not in timing.message


@pytest.mark.parametrize("scan_end", ["deadline", "ann-deadline", "row-limit"])
def test_vector_deadline_distinguished_from_row_limit(timed_recall, monkeypatch, caplog, scan_end):
    engine, clock = timed_recall
    if scan_end != "ann-deadline":
        engine._config.recall_scan_budget_s = 0.5
        engine._config.recall_scan_max_rows = 10

    def scan(*args, **kwargs):
        clock[0] += {"deadline": 0.5, "ann-deadline": 8.0, "row-limit": 0.125}[scan_end]
        return KNNResult(coverage="bounded", scanned=10 if scan_end == "row-limit" else 5,
                         total=None if scan_end == "deadline" else 14)

    monkeypatch.setattr(tools, "run_knn", scan)
    with caplog.at_level(logging.INFO, logger=tools.__name__):
        result = json.loads(engine.handle_tool_call("lcm_recall", {"query": QUERY}))
    provenance = result["provenance"]
    assert provenance["coverage"]["summary"] == "bounded"
    assert "timeout" not in result
    if scan_end == "row-limit":
        assert "elapsed_ms" not in provenance
    else:
        assert provenance["elapsed_ms"]["summary"] == (500 if scan_end == "deadline" else 8000)
    assert len(_timing_records(caplog)) == 1


@pytest.mark.parametrize(("arm", "include"), [("summary", "summaries"), ("chunk", "verbatim")])
@pytest.mark.parametrize(("error_type", "message", "offset", "cut"), [
    pytest.param(sqlite3.OperationalError, "interrupted", 0.125, True, id="deadline"),
    pytest.param(sqlite3.OperationalError, "interrupted", -0.125, False, id="early"),
    pytest.param(sqlite3.OperationalError, "disk I/O error", 0.125, False, id="other-sqlite"),
    pytest.param(ValueError, "interrupted", 0.125, False, id="non-sqlite"),
])
def test_vector_interruption_only_counts_at_deadline(
    timed_recall, monkeypatch, arm, include, error_type, message, offset, cut,
):
    engine, clock = timed_recall

    def fail(*args, deadline, **kwargs):
        clock[0] = deadline + offset
        raise error_type(message)

    monkeypatch.setattr(tools, f"_lcm_recall_{arm}_arm", fail)
    result = json.loads(tools.lcm_recall({"query": QUERY, "include": include}, engine=engine))
    provenance = result["provenance"]
    assert provenance["coverage"][arm] == "none"
    assert f"{arm} arm failed: {message}" in result["degraded_reason"]
    assert "timeout" not in result
    if cut:
        assert provenance["elapsed_ms"][arm] == 8125
    else:
        assert "elapsed_ms" not in provenance


def test_vector_hydration_interruption_does_not_count_as_scan_cut(timed_recall, monkeypatch):
    engine, clock = timed_recall

    def scan(*args, **kwargs):
        return KNNResult([("1", 1.0, "summary")], coverage="full")

    def hydrate(*args, deadline, **kwargs):
        clock[0] = deadline
        raise sqlite3.OperationalError("interrupted")

    monkeypatch.setattr(tools, "run_knn", scan)
    monkeypatch.setattr(tools, "hydrate_semantic_nodes", hydrate)
    result = json.loads(tools.lcm_recall({"query": QUERY, "include": "summaries"}, engine=engine))
    assert "summary arm failed: interrupted" in result["degraded_reason"]
    assert result["provenance"]["coverage"]["summary"] == "none"
    assert "timeout" not in result
    assert "elapsed_ms" not in result["provenance"]


@pytest.mark.parametrize("cut", ["fts", "session"])
def test_cut_session_timing_is_in_final_size(timed_recall, monkeypatch, cut):
    engine, clock = timed_recall
    engine._config.recall_delivery_unit = "session"
    monkeypatch.setattr(tokens, "_get_encoder", lambda: None)
    if cut == "fts":
        _cap_fts(monkeypatch, clock)
    else:
        deliver = recall_session.deliver_session

        def expire(*args, deadline, **kwargs):
            clock[0] = deadline
            return deliver(*args, deadline=deadline, **kwargs)

        monkeypatch.setattr(recall_session, "deliver_session", expire)
    raw = tools.lcm_recall({"query": QUERY}, engine=engine)
    provenance = json.loads(raw)["provenance"]
    _assert_timing(provenance["elapsed_ms"])
    delivery = provenance["delivery"]
    assert delivery["response_chars"] == len(raw) <= recall_session.CHAR_BUDGET
    assert delivery["response_tokens"] == tokens._fallback_token_estimate(raw) <= recall_session.TOKEN_BUDGET


@pytest.fixture
def status_engine(tmp_path, monkeypatch):
    monkeypatch.setattr(tools.time, "time", lambda: 1700000000)
    with engine_context(tmp_path, window=16000, session_id="status-fixture",
                        embeddings_enabled=False, embedding_provider="mock",
                        embedding_model="mock-model") as engine:
        yield engine


def _register_profiles(engine):
    vectors = VectorStore(engine._store.db_path, config=engine._config)
    try:
        return {task: vectors.register_profile(f"{task}-model", "mock", 2, task=task)
                for task in ("summary", "chunk")}
    finally:
        vectors.close()


@pytest.mark.parametrize("case", ["disabled", "caught-up", "backlog", "missing-record", "sqlite-error"])
def test_status_embeddings(status_engine, monkeypatch, case):
    engine = status_engine
    identities = _register_profiles(engine)
    expected = {"enabled": case != "disabled"}
    pending = 3 if case == "backlog" else 0
    for _ in range(pending):
        engine._store.append("status-fixture", {"role": "user", "content": "pending chunk"})
    for task, identity in identities.items():
        remaining = (pending or False) if task == "chunk" else 0
        if case != "missing-record":
            command._record_embedding_catchup(engine._store.db_path, task, identity, remaining)
        if expected["enabled"]:
            expected[task] = {
                "provider": "mock",
                "model": f"{task}-model",
                "catchup": None if case == "missing-record" else {
                    "remaining": remaining, "operator_retry": 0, "updated_at": "2023-11-14T22:13:20+00:00",
                },
                "behind": str(pending if task == "chunk" else 0),
            }

    before = json.loads(tools.lcm_status({}, engine=engine))
    before.pop("embeddings", None)
    engine._config.embeddings_enabled = expected["enabled"]
    if case == "sqlite-error":
        def unavailable(*args):
            raise sqlite3.OperationalError("synthetic read failure")

        monkeypatch.setattr(command, "_chunk_backlog_estimate", unavailable)
        expected["chunk"]["behind"] = "unknown"
    payload = json.loads(tools.lcm_status({}, engine=engine))
    assert payload.pop("embeddings") == expected
    assert json.dumps(payload) == json.dumps(before)


@pytest.mark.parametrize("failure", ["bad-policy-revision", "profile-read"])
def test_status_isolates_non_sqlite_embedding_errors(status_engine, monkeypatch, failure):
    engine = status_engine
    identities = _register_profiles(engine)
    engine._config.embeddings_enabled = True
    healthy = tools.lcm_status({}, engine=engine)
    expected = json.loads(healthy)["embeddings"]
    if failure == "bad-policy-revision":
        with closing(sqlite3.connect(engine._store.db_path)) as conn, conn:
            conn.execute(
                "INSERT INTO metadata (key, value) VALUES (?, ?)",
                (f"chunk_policy_revision:{identities['chunk']}", "garbage"),
            )
        expected["chunk"]["behind"] = "unknown"
    else:
        def unreadable_profile(_conn):
            raise ValueError("synthetic profile read failure")

        monkeypatch.setattr(command, "_chunk_current_profile", unreadable_profile)
        expected["chunk"] = {"behind": "unknown"}

    raw = tools.lcm_status({}, engine=engine)
    assert json.loads(raw)["embeddings"] == expected
    # The git facts come from a subprocess with a time limit, so one of the two answers can miss them.
    rest, healthy_rest = (re.sub(r'("plugin_git_\w+": )(?:null|true|false|"[^"]*")', r"\1null", text.rsplit(', "embeddings": ', 1)[0])
                          for text in (raw, healthy))
    assert rest == healthy_rest


@pytest.mark.parametrize(("remaining", "reason"), [
    (True, "chunk semantic index catching up"),
    (3, "chunk semantic index catching up (3 rows not yet embedded)"),
    (False, None),
])
def test_chunk_catchup_reason(timed_recall, remaining, reason):
    engine, _ = timed_recall
    identities = _register_profiles(engine)
    command._record_embedding_catchup(engine._store.db_path, "chunk", identities["chunk"], remaining)
    provider = SimpleNamespace(provider_id="mock", model_id="chunk-model")
    assert tools._lcm_recall_catchup_reason(engine, provider, "chunk") == reason
