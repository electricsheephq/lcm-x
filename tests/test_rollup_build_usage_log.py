"""Background rollup usage is measured without changing the build."""

import logging
import re
from datetime import date, datetime, timedelta, timezone
from io import StringIO
from unittest.mock import Mock

import pytest

from hermes_lcm import escalation, rollup_builder, rollup_store
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryDAG, SummaryNode
from hermes_lcm.escalation import SummaryCircuitBreaker, SummarySpendGuard
from hermes_lcm.rollup_store import RollupStore
from hermes_lcm.tokens import count_tokens

# These tests cover the older builder, which stores that already had rollups keep.
pytestmark = pytest.mark.usefixtures("older_rollup_store")

DAY = date(2026, 11, 10)
SCOPE = "private-rollup-scope"
SOURCE = "Detailed source material and historical decisions. " * 24
ACCEPTED = "Short summary."
OVERSIZED = "This intermediate summary covers too many details. " * 6
PRIMARY, BACKUP = "fixture-primary-model", "fixture-backup-model"
PREFIX = "LCM rollup build: "
FIELDS = re.compile(
    r"LCM rollup build: kind=(?P<kind>day|week|month) period=(?P<period>[0-9]{4}-[0-9]{2}-[0-9]{2}) "
    r"built=(?P<built>yes|no) level=(?P<level>[0-3]) passes=(?P<passes>[0-9]+) requests=(?P<requests>[0-9]+) "
    r"input_tokens_est=(?P<input_tokens_est>[0-9]+) output_tokens_est=(?P<output_tokens_est>[0-9]+) "
    r"elapsed_ms=(?P<elapsed_ms>[0-9]+)"
)


@pytest.fixture
def clock(monkeypatch):
    class Clock(datetime):
        current = datetime(2026, 11, 13, 12, tzinfo=timezone.utc)

        @classmethod
        def now(cls, tz=None):
            return cls.current.astimezone(tz)

    monkeypatch.setattr(rollup_builder, "datetime", Clock)
    monkeypatch.setattr(rollup_store, "datetime", Clock)
    # This file checks usage accounting for a committed, synthetic source.
    # Advance only the builder's elapsed clock, so scheduler load cannot spend
    # the maintenance budget before it reaches the provider call.
    from itertools import count

    ticks = count()
    monkeypatch.setattr(rollup_builder, "monotonic", lambda: next(ticks) / 1000)
    return Clock


@pytest.fixture
def rollup(tmp_path, clock):
    db_path = tmp_path / "rollups.db"
    dag = SummaryDAG(db_path)
    store = RollupStore(db_path)
    config = LCMConfig(
        database_path=str(db_path), temporal_rollups_enabled=True,
        rollup_daily_target_tokens=12, rollup_daily_max_tokens=20,
        rollup_builds_per_pass=1, summary_prompt_version=1,
        summary_model=PRIMARY, summary_fallback_models=(BACKUP,),
    )
    stamp = datetime(2026, 11, 10, 12, tzinfo=timezone.utc).timestamp()
    node_id = dag.add_node(SummaryNode(
        session_id=SCOPE, depth=0, summary=SOURCE, token_count=count_tokens(SOURCE),
        source_token_count=200, source_ids=[1], source_type="messages",
        created_at=stamp, earliest_at=stamp, latest_at=stamp,
    ))
    text = f"[Summary node {node_id}]\n{SOURCE}"
    try:
        yield store, dag, config, text
    finally:
        store.close()
        dag.close()


@pytest.fixture
def provider(monkeypatch):
    stub = Mock(return_value=ACCEPTED)

    def call(prompt, max_tokens, model="", **kwargs):
        answer = stub(prompt, max_tokens, model, **kwargs)
        if isinstance(answer, Exception):
            escalation._summary_call.error = answer
            return None
        return answer

    monkeypatch.setattr(escalation, "_call_llm_for_summary", call)
    return stub


@pytest.fixture
def run(rollup, caplog):
    _, dag, config, _ = rollup
    caplog.set_level(logging.INFO, logger=rollup_builder.__name__)

    def maintenance(**kwargs):
        return rollup_builder.run_rollup_maintenance(
            dag, config, SCOPE, circuit_breaker=SummaryCircuitBreaker(),
            spend_guard=SummarySpendGuard(), **kwargs,
        )

    return maintenance


def _row(rollup):
    store, _, _, _ = rollup
    return store.get_rollup("day", DAY.isoformat(), SCOPE)


def _build_records(caplog):
    return [
        record for record in caplog.records
        if record.name == rollup_builder.__name__ and record.getMessage().startswith(PREFIX)
    ]


def _usage_fields(caplog):
    records = _build_records(caplog)
    assert len(records) == 1
    [record] = records
    assert record.levelno == logging.INFO
    message = record.getMessage()
    for private in (SOURCE.strip(), ACCEPTED, SCOPE, PRIMARY, BACKUP):
        assert private not in message
    match = FIELDS.fullmatch(message)
    assert match, message
    return {
        key: value if key in ("kind", "period", "built") else int(value)
        for key, value in match.groupdict().items()
    }


def _assert_usage(caplog, *, requests, input_tokens, output_tokens, level=1, passes=1, built="yes"):
    fields = _usage_fields(caplog)
    assert fields == {
        "kind": "day", "period": DAY.isoformat(), "built": built, "level": level,
        "passes": passes, "requests": requests, "input_tokens_est": input_tokens,
        "output_tokens_est": output_tokens, "elapsed_ms": fields["elapsed_ms"],
    }
    return fields


def test_one_accepted_request(rollup, run, provider, caplog):
    started = run()
    assert started == 1, (started, provider.call_count, _row(rollup), caplog.text)
    assert provider.call_count == 1
    assert _row(rollup)["summary"] == ACCEPTED
    _assert_usage(caplog, requests=1, input_tokens=count_tokens(rollup[3]), output_tokens=count_tokens(ACCEPTED))


def test_usage_list_matches_log(run, provider, caplog):
    usage = []
    assert run(usage=usage) == 1
    assert usage == [_usage_fields(caplog)]


def test_fallback_request_count(rollup, run, provider, caplog):
    provider.side_effect = [RuntimeError("HTTP 503 unavailable"), ACCEPTED]
    assert run() == 1
    assert [call.args[2] for call in provider.call_args_list] == [PRIMARY, BACKUP]
    assert _row(rollup)["summary"] == ACCEPTED
    _assert_usage(caplog, requests=2, input_tokens=2 * count_tokens(rollup[3]), output_tokens=count_tokens(ACCEPTED))


@pytest.mark.parametrize("parked", [False, True], ids=["rejected", "parked"])
def test_both_levels_exhaust_the_chain(rollup, run, provider, caplog, parked):
    provider.return_value = RuntimeError("maximum context length exceeded") if parked else ""
    assert run() == 1
    assert [call.args[1:] for call in provider.call_args_list] == [
        (24, PRIMARY), (24, BACKUP), (12, PRIMARY), (12, BACKUP),
    ]
    row = _row(rollup)
    assert row["status"] == "stale"
    assert not row["summary"]
    if parked:
        assert row["source_fingerprint"].startswith("parked:")
        assert row["error"] == (
            "incomplete: input does not fit the summary model's context window; parked until its sources change"
        )
    else:
        assert row["error"] == "incomplete: summary at level 3; not stored"
    _assert_usage(caplog, requests=4, input_tokens=4 * count_tokens(rollup[3]), output_tokens=0, level=3, built="no")


def test_over_cap_second_pass_counts_fallback(rollup, run, provider, caplog):
    provider.side_effect = [OVERSIZED, "", ACCEPTED]
    assert run() == 1
    assert [call.args[2] for call in provider.call_args_list] == [PRIMARY, PRIMARY, BACKUP]
    assert _row(rollup)["summary"] == ACCEPTED
    _assert_usage(
        caplog, passes=2, requests=3, input_tokens=count_tokens(rollup[3]) + 2 * count_tokens(OVERSIZED),
        output_tokens=count_tokens(OVERSIZED) + count_tokens(ACCEPTED),
    )


def test_restore_does_not_log_usage(rollup, run, clock, provider, caplog):
    store, dag, config, _ = rollup
    assert rollup_builder.build_day(store, dag, config, SCOPE, DAY)["summary"] == ACCEPTED
    assert not _build_records(caplog)
    store.mark_stale_for_day(DAY, SCOPE)
    assert _row(rollup)["status"] == "stale"
    clock.current += timedelta(hours=1)
    provider.reset_mock()
    assert run() == 0
    provider.assert_not_called()
    assert _row(rollup)["status"] == "ready"
    assert _row(rollup)["summary"] == ACCEPTED
    assert not _build_records(caplog)


def test_incomplete_week_defers_before_summarizing(rollup, run, clock, provider, caplog):
    store, _, _, _ = rollup
    monday = DAY - timedelta(days=DAY.weekday())
    clock.current += timedelta(days=7)
    store.seed_missing([("week", monday.isoformat(), SCOPE)])
    assert store.upsert_building("day", DAY.isoformat(), SCOPE) is not None
    assert run() == 0
    week = store.get_rollup("week", monday.isoformat(), SCOPE)
    assert week["status"] == "stale"
    assert week["error"] == f"incomplete: 1 daily rollup(s) not ready ({DAY})"
    provider.assert_not_called()
    assert not _build_records(caplog)


def test_summary_exception_reaches_builder_with_partial_usage(rollup, run, monkeypatch, caplog):
    failure = RuntimeError("fixture escalation failure")
    mark_failed = Mock(wraps=rollup_builder._mark_failed)

    def fail(_text, *, attempt_outcomes, **kwargs):
        attempt_outcomes.append((1, PRIMARY, "FAILURE"))
        raise failure

    monkeypatch.setattr(rollup_builder, "summarize_with_escalation", fail)
    monkeypatch.setattr(rollup_builder, "_mark_failed", mark_failed)
    assert run() == 1
    assert mark_failed.call_args.args[2] is failure
    assert _row(rollup)["status"] == "failed"
    _assert_usage(caplog, requests=1, input_tokens=count_tokens(rollup[3]), output_tokens=0, level=0, built="no")


@pytest.mark.parametrize("fault", ["missing", "none", "non-integer", "counter"])
def test_estimate_failure_leaves_ready_row(rollup, run, monkeypatch, caplog, capsys, fault):
    original = rollup_builder._summarize_capped
    if fault == "counter":
        def uncountable_summary(_text, **_kwargs):
            # The summary is uncountable until the builder coerces it to str.
            class Summary(str):
                pass

            def count_estimate(text):
                if isinstance(text, Summary):
                    raise ValueError("fixture counter failure")
                return count_tokens(text)

            monkeypatch.setattr(rollup_builder, "count_tokens", count_estimate)
            return Summary(ACCEPTED), 1

        monkeypatch.setattr(rollup_builder, "summarize_with_escalation", uncountable_summary)
    else:
        def capped(text, *, summarizer, **kwargs):
            def summarize(text, **call_kwargs):
                if fault == "missing":
                    del call_kwargs["source_tokens"]
                else:
                    call_kwargs["source_tokens"] = None if fault == "none" else "invalid estimate"
                return summarizer(text, **call_kwargs)

            return original(text, summarizer=summarize, **kwargs)

        monkeypatch.setattr(rollup_builder, "_summarize_capped", capped)
        monkeypatch.setattr(rollup_builder, "summarize_with_escalation", lambda *_args, **_kw: (ACCEPTED, 1))

    stream = StringIO()
    handler = logging.StreamHandler(stream)
    handler.setLevel(logging.INFO)
    # A stream handler reports any formatting failure to stderr.
    rollup_builder.logger.addHandler(handler)
    try:
        assert run() == 1
    finally:
        rollup_builder.logger.removeHandler(handler)
    assert _row(rollup)["status"] == "ready"
    assert _row(rollup)["summary"] == ACCEPTED
    _assert_usage(
        caplog, requests=1, input_tokens=count_tokens(rollup[3]) if fault == "counter" else 0,
        output_tokens=0 if fault == "counter" else count_tokens(ACCEPTED),
    )
    assert FIELDS.fullmatch(stream.getvalue().strip())
    assert capsys.readouterr().err == ""


def test_truthy_one_try_preserves_keywords(run, monkeypatch, caplog):
    original = rollup_builder._summarize_capped
    received = Mock(return_value=(ACCEPTED, 1))
    expected = []

    def capped(text, *, summarizer, **kwargs):
        def summarize(text, **call_kwargs):
            call_kwargs.update(one_try=True, attempt_outcomes=None)
            expected.append((text, call_kwargs.copy()))
            return summarizer(text, **call_kwargs)

        return original(text, summarizer=summarize, **kwargs)

    monkeypatch.setattr(rollup_builder, "_summarize_capped", capped)
    monkeypatch.setattr(rollup_builder, "summarize_with_escalation", received)
    assert run() == 1
    [(text, kwargs)] = expected
    # The pass puts its own view around the guard: it also refuses a call once Hermes allows one at a time (#3811).
    assert received.call_args.kwargs["spend_guard"]._guard is kwargs["spend_guard"]
    received.assert_called_once_with(text, **{**kwargs, "spend_guard": received.call_args.kwargs["spend_guard"]})
    assert received.call_args.kwargs["attempt_outcomes"] is None
    _assert_usage(caplog, requests=1, input_tokens=kwargs["source_tokens"], output_tokens=count_tokens(ACCEPTED))


def test_second_pass_preserves_route_and_breaker_calls(run, provider, monkeypatch, caplog):
    provider.side_effect = [OVERSIZED, "", ACCEPTED, "", ACCEPTED]
    original = escalation.summarize_with_escalation
    inputs = []
    traces = []

    def traced(text, **kwargs):
        trace = Mock()
        # A fresh real breaker for each replay makes the inputs identical.
        trace.attach_mock(Mock(wraps=SummaryCircuitBreaker()), "breaker")
        trace.attach_mock(provider, "provider")
        result = original(text, **{**kwargs, "circuit_breaker": trace.breaker, "spend_guard": SummarySpendGuard()})
        traces.append(trace.mock_calls)
        return result

    def observe(text, **kwargs):
        inputs.append((text, kwargs.copy()))
        return traced(text, **kwargs)

    monkeypatch.setattr(rollup_builder, "summarize_with_escalation", observe)
    assert run() == 1
    text, kwargs = inputs[1]
    assert traced(text, **{**kwargs, "attempt_outcomes": None}) == (ACCEPTED, 1)
    assert traces[1] == traces[2]
    assert _usage_fields(caplog)["requests"] == 3
    assert len(kwargs["attempt_outcomes"]) == 1
