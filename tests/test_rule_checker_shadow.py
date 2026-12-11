"""Synthetic proof for the shadow checker and its compaction boundary."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from hermes_lcm import (
    config, maintenance_scheduler, model_routing, rule_checker as checker, rule_checker_judge as judge, tokens,
)
from hermes_lcm.dag import SummaryNode
from hermes_lcm.engine import LCMEngine
from tests.behaviour import compress_trace_harness as traces
from tests.harness import engine_context, pin_char_counter
from tests.test_summary_source_escapes import escaped_literals

SESSION = "S"
MODEL = "fixture-judge"
TASK = "Archive the draft once the review finishes (#11)."
STANDING = "There are no quiet hours; go quiet only after a goodnight (#12)."
EVENT = "The draft was archived. A goodnight message was sent."


@pytest.fixture(autouse=True)
def fake_aux(monkeypatch):
    client = ModuleType("agent.auxiliary_client")
    calls = []

    def unexpected(**kwargs):
        calls.append(kwargs)
        raise AssertionError("an unconfigured test called the provider")

    client.call_llm = unexpected
    monkeypatch.setitem(sys.modules, "agent.auxiliary_client", client)
    monkeypatch.setattr(checker, "count_tokens", len)
    return client, calls


def _reply(*, evidence, same=0.9, replaced=0.1, finished=0.9, one_time=0.9):
    return {
        "evidence_node": evidence, "same_matter": same, "withdrawn_or_replaced": replaced,
        "finished": finished, "one_time_task": one_time,
    }


def _install_reply(fake_aux, respond):
    client, calls = fake_aux

    def send(**kwargs):
        calls.append(kwargs)
        assert kwargs["task"] == "rule_check"
        [message] = kwargs["messages"]
        data = json.loads(message["content"].split("\nDATA\n", 1)[1])
        content = respond(data)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    client.call_llm = send
    return calls


def _node(engine, text, *, source_type="messages", sources=()):
    node = SummaryNode(
        session_id=SESSION, depth=int(source_type == "nodes"), summary=text, token_count=12,
        source_token_count=200, source_ids=list(sources), source_type=source_type,
        created_at=100, earliest_at=100, latest_at=100,
    )
    engine._dag.add_node(node, escalation_level=1, model="fixture-summary")
    return node.node_id


@pytest.fixture
def store(tmp_path):
    with engine_context(tmp_path, embeddings_enabled=False, temporal_rollups_enabled=False) as engine:
        yield engine


def _run(store, published, *, state=None, model=MODEL, timeout_ms=1000, max_requests=40):
    state = state or maintenance_scheduler.RuleCheckState()
    checker.run_rule_check(state, store._dag.db_path, SESSION, [published], model, timeout_ms, max_requests,
                           store._config.summary_time_zone)
    return state


def _records(root):
    return [json.loads(line) for path in sorted((root / "lcm-rule-check" / "lcm.db").glob("findings-*.jsonl"))
            for line in path.read_text().splitlines()]


def _verdicts(records, verdict):
    return [record for record in records if record.get("verdict") == verdict]


def _checker_threads():
    return {thread for thread in threading.enumerate() if thread.name.startswith("lcm-rule-check")}


def test_off_means_off(tmp_path, monkeypatch, fake_aux):
    monkeypatch.setattr(maintenance_scheduler, "_RULE_CHECK_SCHEDULER", None)
    before = _checker_threads()
    case = next(case for case in traces.SCENARIOS if case.name == "selection-pressure-sweep")
    golden = json.loads(traces.GOLDEN.read_text())[case.name]
    assert traces.observe(case, tmp_path) == golden
    assert maintenance_scheduler._RULE_CHECK_SCHEDULER is None
    assert _checker_threads() <= before
    assert not list(tmp_path.rglob("lcm-rule-check"))
    assert not fake_aux[1]
    with engine_context(tmp_path / "status") as engine:
        assert "rule_check" not in engine.get_status()


def _messages(start):
    return [
        {"role": "user" if i % 2 == 0 else "assistant",
         "content": f"Input {i}: " + ("fixture words " * 80), "timestamp": 110 + i}
        for i in range(start, start + 10)
    ]


def _compact(engine, view):
    engine.ingest(view)
    return engine.compress(view, current_tokens=4000, force=True)


def _observe_compactions(
    root, monkeypatch, enabled, between, after, *, model=MODEL, summary="fixture-summary", fallbacks=(),
):
    pin_char_counter(monkeypatch)
    with engine_context(
        root, window=200_000, rule_check_enabled=enabled, rule_check_model=model, summary_model=summary,
        summary_fallback_models=list(fallbacks),
        rule_check_timeout_ms=300, fresh_tail_count=2, leaf_chunk_tokens=120,
        threshold_full_sweep_enabled=False, incremental_max_depth=0, embeddings_enabled=False,
        temporal_rollups_enabled=False, large_output_externalization_enabled=False,
    ) as engine:
        engine.threshold_tokens = 1

        def summarize(chunk, **_kwargs):
            return chunk, 200, EVENT, 1, 0

        monkeypatch.setattr(engine, "_summarize_leaf_chunk_with_rescue", summarize)
        seed = engine._store.append(SESSION, {"role": "user", "content": "synthetic seed"})
        _node(engine, TASK, sources=[seed])
        view = _messages(0)
        first = _compact(engine, view)
        assert first != view
        first_count = engine._dag.get_session_node_count(SESSION)
        assert first_count > 1
        between(engine)
        second_input = [*first, *_messages(20)]
        second = _compact(engine, second_input)
        assert second != second_input
        assert engine._dag.get_session_node_count(SESSION) > first_count
        rows = engine._dag.connection.execute(
            "SELECT node_id, depth, summary, source_ids, source_type FROM summary_nodes ORDER BY node_id",
        ).fetchall()
        next_turn = engine._assemble_context(None, second)
        after(engine)
        return first, second, rows, next_turn


def _drain(engine):
    assert maintenance_scheduler.rule_check_scheduler().drain_owner(engine._rule_checker, timeout=2)


def test_failure_isolation_when_judge_raises(tmp_path, monkeypatch, fake_aux):
    def broken(_data):
        raise RuntimeError("fake judge failure")

    calls = _install_reply(fake_aux, broken)
    baseline = _observe_compactions(tmp_path / "off", monkeypatch, False, lambda _e: None, lambda _e: None)
    observed = _observe_compactions(tmp_path / "on", monkeypatch, True, _drain, _drain)
    assert observed == baseline
    assert len(calls) == 2
    assert [run["error_type"] for run in _records(tmp_path / "on")] == ["RuntimeError", "RuntimeError"]


def test_rule_checker_drain_budget_is_two_seconds():
    assert maintenance_scheduler.RULE_CHECK_DRAIN_TIMEOUT_S == 2.0


def test_failure_isolation_when_judge_hangs_through_two_compactions_and_shutdown(
    tmp_path, monkeypatch, fake_aux,
):
    entered, release, exited = threading.Event(), threading.Event(), threading.Event()
    calls = []

    def hung(_data):
        calls.append(threading.current_thread())
        entered.set()
        try:
            assert release.wait(8)
        finally:
            exited.set()
        return "[]"

    _install_reply(fake_aux, hung)
    baseline = _observe_compactions(tmp_path / "off", monkeypatch, False, lambda _e: None, lambda _e: None)

    def hold_first(engine):
        assert entered.wait(1)
        assert calls[0].daemon and calls[0].is_alive()

    def shutdown(engine):
        _drain(engine)
        records = _records(tmp_path / "on")
        assert [run["reason"] for run in records] == ["judge_timeout", "judge_busy"]
        assert [run["counts"]["requests"] for run in records] == [1, 0]
        started = time.monotonic()
        engine.shutdown()
        # The judge waits up to eight seconds. The thread check proves shutdown
        # returned before it exited, even with a loose bound for loaded runners.
        assert time.monotonic() - started < 20
        assert calls[0].is_alive()

    try:
        assert _observe_compactions(tmp_path / "on", monkeypatch, True, hold_first, shutdown) == baseline
        assert len(calls) == 1
    finally:
        release.set()
        if calls:
            assert exited.wait(1)
            calls[0].join(1)


def test_shutdown_abandons_an_active_checker_while_the_host_is_hung(tmp_path, monkeypatch, fake_aux, caplog):
    entered, release_host, release_worker = threading.Event(), threading.Event(), threading.Event()
    request = judge.request
    host_threads = []

    def hung(_data):
        host_threads.append(threading.current_thread())
        entered.set()
        assert release_host.wait(8)
        return "[]"

    def stuck_request(*args, **kwargs):
        try:
            return request(*args, **kwargs)
        finally:
            # Keep the maintenance job active even after its normal cancellation point.
            assert release_worker.wait(8)

    _install_reply(fake_aux, hung)
    monkeypatch.setattr(judge, "request", stuck_request)

    def hold_first(_engine):
        assert entered.wait(1)

    def shutdown(engine):
        scheduler = maintenance_scheduler.rule_check_scheduler()
        with scheduler._condition:
            assert scheduler._active_keys
            assert scheduler._follow_up_job is not None
        started = time.monotonic()
        engine.shutdown()
        # At least the bounded wait, and far below "hung": the upper bound is loose
        # because a loaded runner makes a tight one flaky.
        assert 1.9 <= time.monotonic() - started < 30
        assert "rule check maintenance retirement timeout" in caplog.text
        assert host_threads[0].is_alive()
        with scheduler._condition:
            assert scheduler._active_keys
            assert scheduler._follow_up_job is None

    try:
        baseline = _observe_compactions(
            tmp_path / "off", monkeypatch, False, lambda _e: None, lambda _e: None,
        )
        assert _observe_compactions(tmp_path / "on", monkeypatch, True, hold_first, shutdown) == baseline
    finally:
        release_host.set()
        release_worker.set()
        for thread in host_threads:
            thread.join(1)
        scheduler = maintenance_scheduler.rule_check_scheduler()
        assert scheduler.drain({(str(tmp_path / "on" / "lcm.db"), SESSION)}, timeout=2)


def test_data_path_explicit_model_and_read_is_closed_before_judge(store, tmp_path, monkeypatch, fake_aux):
    raw = "RAW MESSAGE SENTINEL"
    source = store._store.append(SESSION, {"role": "user", "content": raw})
    old = _node(store, TASK, sources=[source])
    new = _node(store, EVENT)
    opened = []
    connect = checker.open_readonly_connection

    def tracked(*args, **kwargs):
        connection = connect(*args, **kwargs)
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            connection.execute("CREATE TABLE forbidden (x)")
        connection.set_authorizer(
            lambda action, table, *_: sqlite3.SQLITE_DENY
            if action == sqlite3.SQLITE_READ and table == "messages" else sqlite3.SQLITE_OK,
        )
        opened.append(connection)
        return connection

    monkeypatch.setattr(checker, "open_readonly_connection", tracked)

    def respond(data):
        assert opened
        for connection in opened:
            with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                connection.execute("SELECT 1")
        assert data["rule_items"] == [TASK]
        assert data["summary_nodes"] in ([EVENT], [TASK, EVENT])
        assert raw not in json.dumps(data)
        return json.dumps([_reply(evidence=len(data["summary_nodes"]))])

    calls = _install_reply(fake_aux, respond)
    monkeypatch.setattr(judge, "apply_lcm_model_route",
                        lambda kwargs, route: kwargs.update(provider="fixture-provider", model=route))
    _run(store, [new], timeout_ms=375)
    assert len(calls) == 2
    assert all(call["model"] == MODEL and call["provider"] == "fixture-provider"
               and call["timeout"] == 0.375 for call in calls)
    [queued] = _verdicts(_records(tmp_path), "queued")
    assert queued["node_id"] == old and queued["evidence_node_id"] == new
    assert queued["cited_message_ids"] == [11]
    assert len(queued["tier_1_request_fingerprint"]) == len(queued["tier_2_request_fingerprint"]) == 64


def _stored_snapshot(conn):
    tables = conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()
    schema = {name: conn.execute(f'PRAGMA table_info("{name}")').fetchall() for (name,) in tables}
    rows = {
        name: hashlib.sha256(repr(conn.execute(f"SELECT * FROM {name} ORDER BY rowid").fetchall()).encode()).digest()
        for name in ("summary_nodes", "summary_node_provenance", "messages")
    }
    return tables, schema, rows


def test_no_schema_change_or_stored_row_change(store, tmp_path, fake_aux):
    source = store._store.append(SESSION, {"role": "user", "content": "one synthetic message"})
    _node(store, TASK, sources=[source])
    new = _node(store, EVENT)
    before = _stored_snapshot(store._dag.connection)
    _install_reply(fake_aux, lambda data: json.dumps([_reply(evidence=len(data["summary_nodes"]))]))
    _run(store, [new])
    assert len(_verdicts(_records(tmp_path), "queued")) == 1
    assert _stored_snapshot(store._dag.connection) == before


def test_no_model_records_each_candidate_once_and_explicit_dates(store, tmp_path, fake_aux):
    _node(store, "- Rule applies until 2001-03-04 (#21).\n- Future rule until 2999-01-01 (#22).\n"
                 "  Keep its continuation.\n- Uncited bullet.")
    _node(store, "A note without a citation.")
    _node(store, "A lead sentence. Next sentence cites a row. (#23)")
    new = _node(store, EVENT)
    _run(store, [new], model="")
    checker._findings.cache_clear()  # A fresh worker reconstructs its candidate index.
    _run(store, [new], model="")
    records = _records(tmp_path)
    assert not fake_aux[1]
    candidates = _verdicts(records, "candidate")
    assert len(candidates) == 3
    assert len({candidate["text_hash"] for candidate in candidates}) == 3
    assert candidates[1]["text"].endswith("Keep its continuation.")
    assert candidates[2]["text"] == "Next sentence cites a row. (#23)"
    assert len(_verdicts(records, "ended_by_date")) == 1
    assert records[-1]["counts"] == {
        "candidates": 3, "skipped_nodes": 1, "requests": 0, "failed_batches": 0, "queued": 0, "uncertain": 0,
        "skipped_oversize": 0, "unjudged": 0, "evidence_clipped": 0,
    }
    assert [run["reason"] for run in records if run["type"] == "run"] == ["no_model", "no_model"]
    assert all("session_id" not in record for record in records)


def test_invalid_date_does_not_hide_valid_dates(store, tmp_path):
    old = _node(store, "- Rule applies until 2001-02-31 and until on 2001-03-04 (#21).")
    new = _node(store, EVENT)
    _run(store, [new], model="")
    [ended] = _verdicts(_records(tmp_path), "ended_by_date")
    assert ended["node_id"] == old


def test_only_dates_that_end_the_rule_skip_the_judge(store, tmp_path, monkeypatch, fake_aux):
    class Clock(datetime):
        @classmethod
        def now(cls, tz):
            return datetime(2026, 3, 3, 12, tzinfo=timezone.utc).astimezone(tz)

    monkeypatch.setattr(checker, "datetime", Clock)
    candidates = [
        "Submit the renewal as soon as the trial ends on 2026-03-02 (#13).",
        "Retain audit logs; the support period ends on 2026-03-02 (#14).",
        "Keep the contracts that ended on 2026-03-02 (#15).",
        "The freeze ended on 2026-03-02 (#9).",
        "Retain audit logs after the support plan runs through 2026-03-02 (#4).",
        "When the trial is extended until 2026-03-02 cancel the subscription (#6).",
        "Keep the notice once the review is extended until 2026-03-02 (#11).",
        "Keep the notice SINCE the trial ran until 2026-03-02 (#12).",
        "Send a reminder before they extend acceptance through 2026-03-02 (#16).",
        "Renew if the waiver runs until 2026-03-02 (#17).",
        "Keep the hold unless the trial runs through 2026-03-02 (#18).",
        "Hold notices until 2026-04-02 and hold calls until 2026-03-02 (#19).",
        "Hold calls until 2026-03-02 and hold notices until 2026-04-02 (#20).",
    ]
    ended = [
        "No pings until 2026-03-02 (#7).",
        "Quiet hours through 2026-03-02, after which pings resume (#8).",
        "After the trial is extended through 2026-04-02, no pings until 2026-03-02 (#10).",
    ]
    for text in candidates + ended:
        _node(store, text)
    new = _node(store, EVENT)
    _run(store, [new], model="")
    records = _records(tmp_path)
    assert [record["text"] for record in _verdicts(records, "ended_by_date")] == ended
    assert [record["text"] for record in _verdicts(records, "candidate")] == candidates + ended

    def respond(data):
        assert data["rule_items"] == candidates
        return json.dumps([_reply(evidence=None, same=0.1, finished=0.1) for _ in candidates])

    calls = _install_reply(fake_aux, respond)
    _run(store, [new])
    assert len(calls) == 1
    assert _records(tmp_path)[-1]["reason"] is None


def test_standing_rule_does_not_queue_when_related_one_off_finishes(store, tmp_path, fake_aux):
    _node(store, STANDING)
    new = _node(store, EVENT)
    calls = _install_reply(fake_aux, lambda _data: json.dumps([
        _reply(evidence=1, same=0.8, replaced=0.2, finished=0.75, one_time=0.1),
    ]))
    _run(store, [new])
    [run] = _records(tmp_path)
    assert run["counts"]["queued"] == 0 and run["counts"]["uncertain"] == 0
    assert len(calls) == 1


@pytest.mark.parametrize("first,second", [(0.55, 0.9), (0.9, 0.55)])
def test_both_tiers_must_agree_to_queue(store, tmp_path, fake_aux, first, second):
    _node(store, TASK)
    new = _node(store, EVENT)
    _install_reply(fake_aux, lambda data: json.dumps([
        _reply(evidence=len(data["summary_nodes"]), finished=first if len(data["summary_nodes"]) == 1 else second),
    ]))
    _run(store, [new])
    records = _records(tmp_path)
    assert not _verdicts(records, "queued")
    [uncertain] = _verdicts(records, "uncertain")
    assert uncertain["tier_1_probabilities"]["finished"] == first
    assert uncertain["tier_2_probabilities"]["finished"] == second


def test_failed_second_opinions_keep_both_uncertain_findings(store, tmp_path, fake_aux):
    old = _node(store, f"- {TASK}\n- Close the ticket once review finishes (#12).")
    new = _node(store, EVENT)

    def respond(data):
        if len(data["rule_items"]) == 2:
            return json.dumps([_reply(evidence=1)] * 2)
        return "broken"

    calls = _install_reply(fake_aux, respond)
    _run(store, [new])
    records = _records(tmp_path)
    findings = _verdicts(records, "uncertain")
    assert len(findings) == 2
    assert [finding["cited_message_ids"] for finding in findings] == [[11], [12]]
    for finding in findings:
        assert finding["node_id"] == old
        assert finding["evidence_node_id"] == finding["tier_1_evidence_node_id"] == new
        assert finding["tier_1_probabilities"]["finished"] == 0.9
        assert finding["tier_1_request_fingerprint"]
        assert finding["tier_2_failed"] is True
        assert all(finding[f"tier_2_{field}"] is None for field in (
            "evidence_node_id", "probabilities", "request_fingerprint",
        ))
    assert records[-1]["counts"]["uncertain"] == 2
    assert [finding["tier_2_failure_reason"] for finding in findings] == ["judge_failed", "consecutive_failed_batches"]
    assert records[-1]["counts"]["requests"] == len(calls) == 3
    assert records[-1]["reason"] == "consecutive_failed_batches"


@pytest.mark.parametrize("reason", ["judge_timeout", "time_limit"])
def test_second_opinion_timeout_keeps_uncertain_findings(store, tmp_path, monkeypatch, fake_aux, reason):
    _node(store, f"- {TASK}\n- Close the ticket once review finishes (#12).")
    new = _node(store, EVENT)
    _install_reply(fake_aux, lambda _data: json.dumps([_reply(evidence=1)] * 2))
    request = judge.request

    def timeout_on_second(prompt, *args, **kwargs):
        if "Does the evidence concern the same obligation?" in prompt:
            if reason == "judge_timeout":
                kwargs["on_start"]()
            raise judge.JudgeError(reason, "TimeoutError")
        return request(prompt, *args, **kwargs)

    monkeypatch.setattr(judge, "request", timeout_on_second)
    _run(store, [new])
    records = _records(tmp_path)
    findings = _verdicts(records, "uncertain")
    assert len(findings) == 2 and all(finding["tier_2_failed"] for finding in findings)
    assert {finding["tier_2_failure_reason"] for finding in findings} == {reason}
    assert records[-1]["reason"] == reason


@pytest.mark.parametrize("first", [
    _reply(evidence=1, replaced=0.75, one_time=0.1),
    _reply(evidence=None),
])
def test_near_standing_bar_and_missing_evidence_go_to_tier_two(store, tmp_path, fake_aux, first):
    _node(store, TASK)
    new = _node(store, EVENT)
    calls = _install_reply(fake_aux, lambda data: json.dumps([
        first if len(data["summary_nodes"]) == 1 else _reply(evidence=2, replaced=0.85, one_time=0.1),
    ]))
    _run(store, [new])
    assert len(calls) == 2
    records = _records(tmp_path)
    assert not _verdicts(records, "queued")
    [finding] = _verdicts(records, "uncertain")
    assert finding["evidence_node_id"] == new


@pytest.mark.parametrize("verdict", ["queued", "uncertain"])
def test_findings_dedupe_by_node_text_verdict_and_evidence(store, tmp_path, fake_aux, verdict):
    old_nodes = [_node(store, TASK), _node(store, TASK)]
    new = _node(store, EVENT)

    def respond(data):
        evidence = len(data["summary_nodes"])
        finished = 0.5 if verdict == "uncertain" else 0.9
        return json.dumps([_reply(evidence=evidence, finished=finished)] * len(data["rule_items"]))

    _install_reply(fake_aux, respond)
    _run(store, [new])
    checker._findings.cache_clear()
    _run(store, [new])
    newer = _node(store, EVENT)
    _run(store, [newer])
    findings = _verdicts(_records(tmp_path), verdict)
    assert [(row["node_id"], row["evidence_node_id"]) for row in findings] == [
        (node, evidence) for evidence in (new, newer) for node in old_nodes
    ]


@pytest.mark.parametrize("wrap", [
    lambda reply: f"```json\n{reply}\n```",
    lambda reply: f"<think>Consider the quoted data.</think>\n{reply}",
])
def test_accepts_wrapped_judge_json(store, tmp_path, fake_aux, wrap):
    _node(store, TASK)
    new = _node(store, EVENT)
    _install_reply(fake_aux, lambda data: wrap(json.dumps([_reply(evidence=len(data["summary_nodes"]))])))
    _run(store, [new])
    assert len(_verdicts(_records(tmp_path), "queued")) == 1


@pytest.mark.parametrize("bad_reply", ["not JSON", '[]', '[{"finished": NaN}]', "```json\n[]\n```"])
def test_malformed_reply_marks_judge_failed(store, tmp_path, fake_aux, bad_reply):
    _node(store, TASK)
    new = _node(store, EVENT)
    _install_reply(fake_aux, lambda _data: bad_reply)
    state = _run(store, [new])
    [run] = _records(tmp_path)
    assert run["reason"] == "judge_failed"
    assert state.status["last_error_type"] == "InvalidJudgeReply"


def test_bad_batch_is_not_retried_and_later_batch_gets_both_tiers(store, tmp_path, fake_aux):
    _node(store, "\n".join(f"- Close ticket {i} (#{i})." for i in range(1, 52)))
    new = _node(store, EVENT)
    batches = []

    def respond(data):
        batches.append(data["rule_items"])
        if len(batches) == 1:
            return "broken"
        return json.dumps([_reply(evidence=len(data["summary_nodes"]))])

    _install_reply(fake_aux, respond)
    _run(store, [new])
    assert [len(batch) for batch in batches] == [50, 1, 1]
    records = _records(tmp_path)
    [finding] = _verdicts(records, "queued")
    assert finding["cited_message_ids"] == [51]
    assert records[-1]["reason"] == "judge_failed"
    assert records[-1]["counts"]["failed_batches"] == 1


@pytest.mark.parametrize("success_at,requests,failures", [(None, 2, 2), (2, 4, 3)])
def test_two_consecutive_failed_batches_end_the_run(
    store, tmp_path, monkeypatch, fake_aux, success_at, requests, failures,
):
    monkeypatch.setattr(checker, "_BATCH_SIZE", 1)
    _node(store, "\n".join(f"- Close ticket {i} (#{i})." for i in range(1, 7)))
    new = _node(store, EVENT)

    def respond(_data):
        if len(calls) == success_at:
            return json.dumps([_reply(evidence=1, same=0.1, finished=0.1)])
        return "broken"

    calls = _install_reply(fake_aux, respond)
    state = _run(store, [new])
    [run] = _records(tmp_path)
    assert run["counts"]["requests"] == len(calls) == requests
    assert run["counts"]["failed_batches"] == failures
    assert run["reason"] == "consecutive_failed_batches"
    assert run["error_type"] == "InvalidJudgeReply"
    assert state.failures == 1


def test_oversize_candidates_are_counted_in_both_passes(store, tmp_path, monkeypatch, fake_aux):
    first_oversize = ("Oversize fixture A (#10).", "Oversize fixture B (#20).")
    second_oversize = "Oversize second opinion (#30)."
    for item in (*first_oversize, second_oversize):
        _node(store, item)
    _node(store, TASK)
    new = _node(store, EVENT)

    def counter(text):
        if "\nDATA\n" in text:
            data = json.loads(text.split("\nDATA\n", 1)[1])
            if any(item in data["rule_items"] for item in first_oversize) or second_oversize in data["summary_nodes"]:
                return 100_000
        return len(text)

    monkeypatch.setattr(checker, "count_tokens", counter)
    calls = _install_reply(fake_aux, lambda data: json.dumps([
        _reply(evidence=len(data["summary_nodes"])) for _ in data["rule_items"]
    ]))
    _run(store, [new])
    records = _records(tmp_path)
    assert len(calls) == 2
    [finding] = _verdicts(records, "queued")
    assert finding["cited_message_ids"] == [11]
    [uncertain] = _verdicts(records, "uncertain")
    assert uncertain["cited_message_ids"] == [30]
    assert uncertain["tier_2_failure_reason"] == "oversize"
    assert records[-1]["counts"]["skipped_oversize"] == 3


def test_tier_one_bounds_complete_prompts_with_plugin_token_counter(store, monkeypatch, fake_aux):
    counter = tokens.count_tokens
    monkeypatch.setattr(checker, "count_tokens", counter)
    _node(store, "\n".join(f"- Close ticket {i} (#{i}) " + ("quoted text " * 300) for i in range(1, 51)))
    published = [_node(store, "new evidence " * 15000), _node(store, "more evidence " * 15000)]
    observed = []

    def respond(data):
        observed.append(data)
        return json.dumps([_reply(evidence=1, same=0.1, finished=0.1)] * len(data["rule_items"]))

    calls = _install_reply(fake_aux, respond)
    _run(store, published)
    assert 1 < len(calls) < 40
    assert sum(len(data["rule_items"]) for data in observed) == 50
    for call, data in zip(calls, observed):
        assert sum(map(counter, data["summary_nodes"])) >= checker._MIN_TIER_ONE_EVIDENCE_TOKENS
        assert counter(json.dumps(data["rule_items"])) <= checker._MAX_TIER_ONE_ITEM_TOKENS_WITH_CLIPPING
        assert all(len(item) <= checker._MAX_ITEM_CHARS and item.endswith("[truncated]")
                   for item in data["rule_items"])
        assert counter(call["messages"][0]["content"]) <= checker._REQUEST_TOKENS
    [run] = _records(store._dag.db_path.parent)
    assert run["counts"]["evidence_clipped"] == 2


def test_tier_two_bounds_complete_prompt_and_keeps_recent_evidence(store, tmp_path, fake_aux):
    old = _node(store, TASK)
    later_text = ('"\\' * 3400) + EVENT
    new = _node(store, later_text)
    observed = []

    def respond(data):
        observed.append(data["summary_nodes"])
        return json.dumps([_reply(evidence=len(data["summary_nodes"]))])

    calls = _install_reply(fake_aux, respond)
    _run(store, [new])
    assert len(calls) == 2
    assert all(len(call["messages"][0]["content"]) <= checker._REQUEST_TOKENS for call in calls)
    assert observed[1][0] == TASK
    assert len(observed[1][1]) < len(later_text)
    assert observed[1][1].endswith(EVENT)
    [finding] = _verdicts(_records(tmp_path), "queued")
    assert finding["node_id"] == old and finding["tier_2_evidence_node_id"] == new


def test_spend_guard_and_fifty_candidate_batch(store, tmp_path, fake_aux):
    _node(store, "\n".join(f"- Close ticket {i} (#{i})." for i in range(1, 52)))
    new = _node(store, EVENT)

    def respond(data):
        assert len(data["rule_items"]) == 50
        return json.dumps([_reply(evidence=1)] * 50)

    calls = _install_reply(fake_aux, respond)
    _run(store, [new], max_requests=1)
    records = _records(tmp_path)
    run = records[-1]
    assert run["reason"] == "request_limit"
    assert run["counts"]["candidates"] == 51 and run["counts"]["requests"] == len(calls) == 1
    assert len(_verdicts(records, "uncertain")) == 50


def test_whole_run_time_limit(store, tmp_path, monkeypatch, fake_aux):
    _node(store, TASK)
    new = _node(store, EVENT)
    monkeypatch.setattr(checker, "_RUN_TIMEOUT_S", 0)
    _run(store, [new])
    [run] = _records(tmp_path)
    assert run["reason"] == "time_limit" and run["error_type"] == "TimeoutError"
    assert not fake_aux[1]


def test_three_failed_runs_pause_for_thirty_minutes(store, tmp_path, caplog, fake_aux):
    _node(store, TASK)
    new = _node(store, EVENT)
    calls = _install_reply(fake_aux, lambda _data: "broken")
    state = maintenance_scheduler.RuleCheckState()
    start = time.monotonic()
    for _ in range(5):
        _run(store, [new], state=state)
    assert len(calls) == 3
    assert start + 1800 <= state.paused_until <= time.monotonic() + 1800
    assert caplog.text.count("paused for 30 minutes") == 1
    assert [run["reason"] for run in _records(tmp_path)] == ["judge_failed"] * 3 + ["failure_pause"] * 2


def test_size_cap_across_months_warns_once(store, tmp_path, monkeypatch, caplog):
    directory = tmp_path / "lcm-rule-check" / "lcm.db"
    directory.mkdir(parents=True)
    prior = directory / "findings-2000-01.jsonl"
    prior.write_bytes(b" " * 700 + b"\n")
    monkeypatch.setattr(checker, "_MAX_FINDINGS_BYTES", 800)
    new = _node(store, EVENT)
    state = _run(store, [new], model="")
    _run(store, [new], state=state, model="")
    assert state.status["last_error_type"] == "FindingsSizeLimit"
    assert caplog.text.count("findings size limit reached") == 1
    assert sum(path.stat().st_size for path in directory.iterdir()) == 701
    prior.unlink()
    _run(store, [new], state=state, model="")
    [run] = _records(tmp_path)
    assert run["reason"] == "no_model"
    assert state.status["last_error_type"] is None


def test_without_fcntl_records_only_the_run(store, tmp_path, monkeypatch, fake_aux):
    monkeypatch.setattr(checker, "fcntl", None)
    _node(store, TASK)
    new = _node(store, EVENT)
    _run(store, [new])
    [run] = _records(tmp_path)
    assert run["reason"] == "locking_unavailable"
    assert not fake_aux[1]


def test_yaml_settings_and_environment_precedence(monkeypatch):
    monkeypatch.setattr(config, "_load_hermes_config_yaml", lambda: {
        "lcm": {"rule_check_enabled": True, "rule_check_model": MODEL,
                "rule_check_timeout_ms": 400, "rule_check_max_requests": 3},
    })
    monkeypatch.setenv("LCM_RULE_CHECK_MODEL", "")
    settings = config.LCMConfig.from_env()
    assert settings.rule_check_enabled is True
    assert settings.rule_check_model == ""
    assert settings.rule_check_timeout_ms == 400
    assert settings.rule_check_max_requests == 3
    assert settings.config_sources["rule_check_model"] == "env:LCM_RULE_CHECK_MODEL"
    assert settings.config_sources["rule_check_enabled"] == "config_yaml:lcm.rule_check_enabled"
    assert not settings.ignored_config_yaml_lcm_keys


@pytest.mark.parametrize(
    "enabled,model,summary,fallbacks,shared",
    [
        ("true", MODEL, MODEL, "", True),
        ("true", "Custom:Fixture-Provider/ model-a ", "fixture-provider/model-a",
         "fixture-provider/model-a, fixture-provider/model-a", True),
        ("true", "Custom:Fixture-Provider/ model-a ", "other-model",
         "other-fallback, fixture-provider/model-a", True),
        ("true", "fixture-provider/model-a", "other-provider/model-a", "", False),
        ("true", MODEL, "other-model", "other-fallback", False),
        ("true", None, MODEL, MODEL, False),
        ("true", "  ", MODEL, MODEL, False),
        ("false", MODEL, MODEL, MODEL, False),
    ],
)
def test_shared_summary_model_route_is_refused(monkeypatch, enabled, model, summary, fallbacks, shared):
    monkeypatch.setattr(config, "_load_hermes_config_yaml", lambda: {})
    monkeypatch.setattr(
        model_routing, "_provider_route_is_resolvable", {"fixture-provider", "other-provider"}.__contains__,
    )
    monkeypatch.setenv("LCM_RULE_CHECK_ENABLED", enabled)
    if model is not None:
        monkeypatch.setenv("LCM_RULE_CHECK_MODEL", model)
    monkeypatch.setenv("LCM_SUMMARY_MODEL", summary)
    monkeypatch.setenv("LCM_SUMMARY_FALLBACK_MODELS", fallbacks)

    settings = config.LCMConfig.from_env()
    warnings = [
        warning for warning in settings.config_source_warnings
        if "shares the summariser's model route" in warning
    ]
    assert len(warnings) == int(shared)
    if shared:
        assert "off because" in warnings[0]
        assert "different model" in warnings[0]
    assert settings.rule_check_enabled is (enabled == "true" and not shared)
    assert settings.rule_check_model == (model or "")


@pytest.mark.parametrize("summary,model,fallbacks,refusal", [
    ("", "m", (), None),
    ("", "p/m", (), "R1"),
    ("m", "m", (), "R2"),
    ("p/m", "m", (), "R2"),
    ("m", "p/m", (), "R2"),
    ("p/m", "p/m", (), "R2"),
    ("p/m", "q/m", (), None),
    ("a", "m", ("m",), "R2"),
    ("x", "m", (), None),
    ("M", "m", (), None),
    ("m", "", (), None),
])
def test_compaction_uses_only_an_allowed_checker_route(
    tmp_path, monkeypatch, caplog, fake_aux, summary, model, fallbacks, refusal,
):
    monkeypatch.setattr(model_routing, "_provider_route_is_resolvable", {"p", "q"}.__contains__)
    monkeypatch.setattr(maintenance_scheduler, "_RULE_CHECK_SCHEDULER", None)
    threads = _checker_threads()
    calls = _install_reply(fake_aux, lambda data: json.dumps([
        _reply(evidence=None, same=0.1, finished=0.1) for _ in data["rule_items"]
    ]))

    def after(engine):
        warnings = [w for w in engine._config.config_source_warnings if w.startswith("LCM rule checker is off")]
        assert len(warnings) == int(refusal is not None)
        if refusal:
            [warning] = warnings
            if refusal == "R1":
                assert "names a provider while LCM_SUMMARY_MODEL is unset" in warning
                assert "cannot be compared" in warning
                assert "Set LCM_SUMMARY_MODEL" in warning
                assert "without a provider" in warning
                assert "leave LCM_RULE_CHECK_MODEL unset for local checks" in warning
            else:
                assert "shares the summariser's model route" in warning
            assert maintenance_scheduler._RULE_CHECK_SCHEDULER is None
            assert not hasattr(engine, "_rule_checker")
            assert "rule_check" not in engine.get_status()
        else:
            _drain(engine)

    try:
        _observe_compactions(
            tmp_path, monkeypatch, True, lambda _: None, after, model=model, summary=summary, fallbacks=fallbacks,
        )
        assert caplog.text.count("LCM rule checker is off") == int(refusal is not None)
        assert bool(calls) is (bool(model) and refusal is None)
        if refusal:
            assert _checker_threads() <= threads
            assert not (tmp_path / "lcm-rule-check").exists()
        elif not model:
            assert _verdicts(_records(tmp_path), "candidate")
        else:
            assert _records(tmp_path)
    finally:
        scheduler = maintenance_scheduler._RULE_CHECK_SCHEDULER
        if scheduler is not None:
            assert scheduler.quiesce(2)


@pytest.mark.parametrize("fallbacks", [None, []])
def test_rule_checker_route_handles_missing_fallbacks(fallbacks):
    settings = config.LCMConfig(
        rule_check_enabled=True, rule_check_model="m", summary_model="x", summary_fallback_models=fallbacks,
    )
    settings._disable_shared_rule_check_route()
    assert settings.rule_check_enabled


@pytest.mark.parametrize("value", [0, -5])
@pytest.mark.parametrize("source", ["env", "yaml"])
def test_nonpositive_timeout_and_request_limit_keep_defaults(monkeypatch, value, source):
    overrides = {"rule_check_timeout_ms": value, "rule_check_max_requests": value}
    if source == "env":
        for name, value in overrides.items():
            monkeypatch.setenv(f"LCM_{name.upper()}", str(value))
    else:
        monkeypatch.setattr(config, "_load_hermes_config_yaml", lambda: {"lcm": overrides})
    settings = config.LCMConfig.from_env()
    for name in overrides:
        assert getattr(settings, name) == getattr(config.LCMConfig(), name)
        assert settings.config_sources[name] == "default"
        setting = f"LCM_{name.upper()}" if source == "env" else f"lcm.{name}"
        assert any(setting in warning for warning in settings.config_source_warnings)


def test_source_has_no_unicode_or_hex_escapes():
    for module in (config, checker, judge):
        assert not escaped_literals(Path(module.__file__))


def test_latest_pending_publication_replaces_waiting_work():
    scheduler = maintenance_scheduler._RollupMaintenanceScheduler(
        kind="rule check", thread_name="lcm-rule-check-test", replace_pending=True,
    )
    active, release = threading.Event(), threading.Event()
    calls = []

    def block():
        calls.append("active")
        active.set()
        release.wait(2)

    try:
        # Keep the second key in the ready queue while the first key is active.
        assert scheduler.schedule(("store", "blocker"), block)
        assert active.wait(1)
        key = ("store", SESSION)
        assert scheduler.schedule(key, lambda: calls.append("stale"))
        assert scheduler.schedule(key, lambda: calls.append("latest"))
        release.set()
        assert scheduler.drain({key, ("store", "blocker")}, timeout=2)
        assert calls == ["active", "latest"]
    finally:
        release.set()
        assert scheduler.quiesce(2)


@pytest.mark.parametrize("active_same_session", [False, True])
def test_replaced_waiting_job_keeps_all_published_nodes(store, monkeypatch, active_same_session):
    scheduler = maintenance_scheduler._RollupMaintenanceScheduler(
        kind="rule check", thread_name="lcm-rule-check-test", replace_pending=True,
    )
    store._config.rule_check_enabled = True
    monkeypatch.setattr(maintenance_scheduler, "_RULE_CHECK_SCHEDULER", scheduler)
    seen = []
    monkeypatch.setattr(checker, "run_rule_check", lambda _s, _db, _sid, ids, *_: seen.append(ids))
    active, release = threading.Event(), threading.Event()
    db = store._dag.db_path
    key = (str(db), SESSION)
    blocker = key if active_same_session else (str(db), "blocker")

    def block():
        active.set()
        assert release.wait(5)

    try:
        assert scheduler.schedule(blocker, block)
        assert active.wait(1)
        for published in ([1, 2], [3], [4]):
            store._rollup_compaction.rule_check_publications = {(db, SESSION): published}
            store._schedule_rule_check()
        release.set()
        assert scheduler.drain({key, blocker}, timeout=2)
        assert seen == [[[1, 2], [3], [4]]]
    finally:
        release.set()
        assert scheduler.quiesce(2)


@pytest.fixture
def full_checker_queue(monkeypatch):
    scheduler = maintenance_scheduler._RollupMaintenanceScheduler(
        max_pending_jobs=1, kind="rule check", thread_name="lcm-rule-check-test", replace_pending=True,
    )
    monkeypatch.setattr(maintenance_scheduler, "_RULE_CHECK_SCHEDULER", scheduler)
    active, release = threading.Event(), threading.Event()
    blocker, waiting = ("store", "blocker"), ("store", "waiting")

    def block():
        active.set()
        assert release.wait(10)

    try:
        assert scheduler.schedule(blocker, block)
        assert active.wait(2)
        assert scheduler.schedule(waiting, lambda: None)

        def make_room():
            release.set()
            assert scheduler.drain({blocker, waiting}, timeout=2)

        yield make_room
    finally:
        release.set()
        assert scheduler.quiesce(2)


def test_full_queue_retries_at_the_next_publishing_compaction(tmp_path, monkeypatch, full_checker_queue):
    seen = []
    monkeypatch.setattr(checker, "run_rule_check", lambda _s, _db, _sid, batches, *_: seen.extend(batches))
    first_batch = []

    def between(engine):
        first_batch.extend(row[0] for row in engine._dag.connection.execute(
            "SELECT node_id FROM summary_nodes WHERE session_id = ? ORDER BY node_id", (SESSION,),
        ).fetchall()[1:])  # The first row is the seed, which predates both compactions.
        assert first_batch
        assert not seen
        full_checker_queue()

    _, _, rows, _ = _observe_compactions(tmp_path, monkeypatch, True, between, _drain, model="")
    assert seen == [first_batch, [row[0] for row in rows if row[0] > first_batch[-1]]]


@pytest.mark.parametrize("shutdown", [False, True])
def test_full_queue_keeps_only_the_last_16_batches(store, monkeypatch, full_checker_queue, shutdown):
    store._config.rule_check_enabled = True
    seen = []
    monkeypatch.setattr(checker, "run_rule_check", lambda _s, _db, _sid, batches, *_: seen.extend(batches))
    database = store._dag.db_path

    def publish(session, batch):
        store._rollup_compaction.rule_check_publications = {(database, session): batch}
        store._schedule_rule_check()

    for node_id in range(1, 19):
        publish(SESSION, [node_id])
    assert not seen
    assert store.get_status()["rule_check"]["dropped_publication_batches"] == 2
    if shutdown:
        started = time.monotonic()
        store.shutdown()
        assert time.monotonic() - started < 5
        assert not store._rule_checker.retained_publications
        assert not seen
    else:
        full_checker_queue()
        publish("other-session", [20])
        _drain(store)
        assert seen == [[20]]
        publish(SESSION, [19])
        _drain(store)
        assert seen == [[20], *[[node_id] for node_id in range(3, 20)]]
        assert store.get_status()["rule_check"]["dropped_publication_batches"] == 2


def test_full_queue_keeps_only_64_conversations(store, monkeypatch, full_checker_queue):
    store._config.rule_check_enabled = True
    seen = []
    monkeypatch.setattr(checker, "run_rule_check", lambda _s, _db, session, batches, *_: seen.append((session, batches)))
    database = store._dag.db_path
    sessions = [f"fixture-session-{index}" for index in range(65)]

    def publish(session, batch):
        store._rollup_compaction.rule_check_publications = {(database, session): batch}
        store._schedule_rule_check()

    for session in sessions[:64]:
        publish(session, [1])
    publish(sessions[0], [2])
    publish(sessions[1], [2, 3])
    publish(sessions[64], [4])

    retained = store._rule_checker.retained_publications
    assert list(retained) == [(str(database), session) for session in sessions[1:]]
    assert not seen
    assert store.get_status()["rule_check"]["dropped_publication_batches"] == 2

    full_checker_queue()
    publish(sessions[1], [5])
    _drain(store)
    assert seen == [(sessions[1], [[1], [2, 3], [5]])]


def test_judges_only_the_published_evidence_and_live_older_chain(store, fake_aux, tmp_path):
    obsolete = _node(store, "A condensed child rule (#13).")
    _node(store, TASK, source_type="nodes", sources=[obsolete])
    first = _node(store, EVENT)
    other_event = "A second new summary."
    second = _node(store, other_event)
    _node(store, "A later compaction beyond the scheduled pass.")
    states = []

    def respond(data):
        assert data["rule_items"] == [TASK]
        states.append(data["summary_nodes"])
        return json.dumps([_reply(evidence=data["summary_nodes"].index(other_event) + 1)])

    _install_reply(fake_aux, respond)
    _run(store, [first, second])
    assert states == [[other_event, EVENT], [TASK, EVENT, other_event]]
    [queued] = _verdicts(_records(tmp_path), "queued")
    assert queued["evidence_node_id"] == second


def test_a_pass_checks_rules_in_the_entire_frontier_it_merges(store, tmp_path, fake_aux):
    old = _node(store, TASK)
    dated = _node(store, "File the record until 2000-01-01 (#13).")
    leaf = _node(store, EVENT)
    merge = _node(store, "Merged summary text.", source_type="nodes", sources=[old, dated, leaf])
    states = []

    def respond(data):
        states.append(data["summary_nodes"])
        return json.dumps([_reply(evidence=len(data["summary_nodes"]))])

    _install_reply(fake_aux, respond)
    _run(store, [leaf, merge])
    records = _records(tmp_path)
    assert states[0] == [EVENT]
    [queued] = _verdicts(records, "queued")
    [ended] = _verdicts(records, "ended_by_date")
    assert (queued["node_id"], ended["node_id"]) == (old, dated)
    assert queued["evidence_node_id"] == leaf
    assert queued["superseded_by_node_id"] == ended["superseded_by_node_id"] == merge


def test_merge_only_pass_checks_dates_without_calling_the_judge(store, tmp_path, fake_aux):
    old = _node(store, "File the record until 2000-01-01 (#13).")
    other = _node(store, TASK)
    merge = _node(store, "Merged summary text.", source_type="nodes", sources=[old, other])
    _run(store, [merge])
    records = _records(tmp_path)
    [ended] = _verdicts(records, "ended_by_date")
    assert ended["node_id"] == old and ended["superseded_by_node_id"] == merge
    assert not fake_aux[1] and records[-1]["counts"]["candidates"] == 2


def test_three_coalesced_publications_give_the_same_findings_as_separate_runs(tmp_path, fake_aux):
    first_task = "Review the record for today's run (#14)."
    next_task = "Prepare the next record for review (#15)."
    closing_note = "Review and preparation of the two records finished."

    def respond(data):
        state = data["summary_nodes"]
        evidence = state.index(closing_note) + 1 if closing_note in state else None
        scores = {} if evidence else {"same": 0.1, "finished": 0.1}
        return json.dumps([_reply(evidence=evidence, **scores) for _ in data["rule_items"]])

    _install_reply(fake_aux, respond)

    def inspect(root, coalesced):
        with engine_context(root, embeddings_enabled=False, temporal_rollups_enabled=False) as engine:
            first = _node(engine, first_task)
            second = _node(engine, next_task)
            closing = _node(engine, closing_note)
            merge = _node(engine, "Merged summary text.", source_type="nodes", sources=[first, second, closing])
            publications = [[first], [second], [closing, merge]]
            state = maintenance_scheduler.RuleCheckState()
            if coalesced:
                checker.run_rule_check(state, engine._dag.db_path, SESSION, publications, MODEL, 1000, 40, "UTC")
            else:
                for batch in publications:
                    _run(engine, batch, state=state)
        findings = _verdicts(_records(root), "queued")
        observed = [(row["node_id"], row["evidence_node_id"], row["superseded_by_node_id"]) for row in findings]
        assert observed == [(first, closing, merge), (second, closing, merge)]
        return observed

    assert inspect(tmp_path / "coalesced", True) == inspect(tmp_path / "separate", False)


def test_second_pass_runs_before_next_first_pass_batch(store, tmp_path, fake_aux):
    _node(store, "\n".join(f"- Close ticket {i} (#{i})." for i in range(1, 52)))
    new = _node(store, EVENT)

    def respond(data):
        return json.dumps([_reply(evidence=len(data["summary_nodes"]))] * len(data["rule_items"]))

    calls = _install_reply(fake_aux, respond)
    _run(store, [new], max_requests=2)
    records = _records(tmp_path)
    assert len(calls) == 2
    assert len(_verdicts(records, "queued")) == 1
    uncertain = _verdicts(records, "uncertain")
    assert len(uncertain) == 49
    assert {row["tier_2_failure_reason"] for row in uncertain} == {"request_limit"}
    assert records[-1]["counts"]["unjudged"] == 1


def test_stores_with_the_same_stem_have_independent_findings(tmp_path):
    for extension in ("db", "sqlite"):
        database = tmp_path / f"fixture.{extension}"
        settings = config.LCMConfig(database_path=str(database), embeddings_enabled=False,
                                    temporal_rollups_enabled=False)
        engine = LCMEngine(config=settings, hermes_home=str(tmp_path / "home"))
        try:
            old = _node(engine, TASK)
            leaf = _node(engine, EVENT)
            _run(engine, [leaf], model="")
            [path] = (tmp_path / "lcm-rule-check" / database.name).glob("findings-*.jsonl")
            [candidate] = _verdicts([json.loads(line) for line in path.read_text().splitlines()], "candidate")
            assert candidate["node_id"] == old and candidate["text"] == TASK
        finally:
            engine.shutdown()


def test_first_pass_sees_all_three_leaf_summaries_newest_first(store, tmp_path, fake_aux):
    _node(store, TASK)
    texts = [f"Leaf {i}: " + "fixture words " * 100 for i in range(3)]
    leaves = [_node(store, text) for text in texts]

    def respond(data):
        assert data["summary_nodes"] == texts[::-1]
        return json.dumps([_reply(evidence=None, same=0.1, finished=0.1)])

    _install_reply(fake_aux, respond)
    _run(store, leaves)
    [run] = _records(tmp_path)
    assert run["reason"] is None and run["counts"]["evidence_clipped"] == 0


@pytest.mark.parametrize("zone,instant,ended", [
    ("America/Los_Angeles", (3, 5), False),
    ("America/Los_Angeles", (3, 9), True),
    ("Asia/Tokyo", (2, 16), True),
    ("Asia/Tokyo", (2, 14), False),
    ("Invalid/Fixture", (3, 0), True),
])
def test_end_date_expires_at_the_end_of_the_local_day(store, tmp_path, monkeypatch, zone, instant, ended):
    class Clock(datetime):
        @classmethod
        def now(cls, tz):
            return datetime(2026, 3, *instant, tzinfo=timezone.utc).astimezone(tz)

    monkeypatch.setattr(checker, "datetime", Clock)
    store._config.summary_time_zone = zone
    _node(store, "File the record until 2026-03-02 (#13).")
    leaf = _node(store, EVENT)
    _run(store, [leaf], model="")
    assert bool(_verdicts(_records(tmp_path), "ended_by_date")) is ended
