import logging
from datetime import date

import pytest

from hermes_lcm.rollup_builder import build_day, build_month, build_week
from tests.test_rollup_builder import _add_node
from tests.test_rollup_builder import rollup_parts as rollup_parts

SOURCE = "synthetic source summary"
DAILY = "synthetic daily rollup"
LOGGER = "hermes_lcm.rollup_builder"
DAY = date(2026, 7, 15)
SCOPE = "session-a"


def _raise_summary_error(_text, **_kwargs):
    raise RuntimeError("deterministic summarizer failure")


def _summarize(_text, **_kwargs):
    return DAILY, 1


def _assert_failure_logs(caplog, kind, period, row, error_class):
    assert row["status"] == "failed"
    warnings = [record for record in caplog.records if record.levelno == logging.WARNING]
    assert [record.getMessage() for record in warnings] == [
        f"LCM temporal rollup build failed for {kind} {period} "
        f"({error_class.__name__}, rollup {row['rollup_id']})"
    ]
    assert warnings[0].name == LOGGER
    traces = [record for record in caplog.records if record.exc_info]
    assert [record.levelno for record in traces] == [logging.DEBUG]
    assert traces[0].exc_info[0] is error_class
    assert traces[0].exc_info[2] is not None
    assert SOURCE not in caplog.text and DAILY not in caplog.text


@pytest.mark.parametrize(
    ("kind", "period", "build"),
    [
        ("day", DAY, build_day),
        ("week", date(2026, 7, 13), build_week),
        ("month", date(2026, 7, 1), build_month),
    ],
    ids=["day", "week", "month"],
)
def test_failed_build_logs_one_warning(rollup_parts, caplog, kind, period, build):
    store, dag, config = rollup_parts
    _add_node(dag, SCOPE, DAY, SOURCE)
    if kind != "day":
        assert build_day(store, dag, config, SCOPE, DAY, summarizer=_summarize) is not None

    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        assert build(store, dag, config, SCOPE, DAY, summarizer=_raise_summary_error) is None

    _assert_failure_logs(caplog, kind, period, store.get_rollup(kind, period.isoformat(), SCOPE), RuntimeError)


def _raise_store_error(*_args, **_kwargs):
    raise OSError("deterministic store failure")


@pytest.mark.parametrize(
    ("kind", "period", "build", "restore"),
    [
        pytest.param("day", DAY, build_day, False, id="day"),
        pytest.param("week", date(2026, 7, 13), build_week, False, id="week"),
        pytest.param("day", DAY, build_day, True, id="restore"),
    ],
)
def test_failed_publication_logs_one_warning(rollup_parts, caplog, monkeypatch, kind, period, build, restore):
    store, dag, config = rollup_parts
    _add_node(dag, SCOPE, DAY, SOURCE)
    attempt_cutoff = None
    if kind == "week" or restore:
        original = build_day(store, dag, config, SCOPE, DAY, summarizer=_summarize)
        assert original["status"] == "ready"
        if restore:
            store.mark_stale_for_day(DAY, SCOPE)
            attempt_cutoff = original["built_at"]

    monkeypatch.setattr(store, "mark_ready", _raise_store_error)
    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        assert build(
            store, dag, config, SCOPE, DAY,
            summarizer=_raise_summary_error if restore else _summarize, attempt_cutoff=attempt_cutoff,
        ) is None

    _assert_failure_logs(caplog, kind, period, store.get_rollup(kind, period.isoformat(), SCOPE), OSError)


@pytest.mark.parametrize(
    ("period", "detail"),
    [
        pytest.param(DAY, f"{DAY} (OSError)", id="before-claim"),
        pytest.param("invalid period", "unknown (ValueError)", id="unknown-period"),
    ],
)
def test_failure_without_token_logs_one_warning(rollup_parts, caplog, monkeypatch, period, detail):
    store, dag, config = rollup_parts
    monkeypatch.setattr(store, "drain_invalidations", _raise_store_error)
    assert build_day(store, dag, config, SCOPE, period, summarizer=_summarize) is None
    assert caplog.record_tuples == [(LOGGER, logging.WARNING, f"LCM temporal rollup build failed for day {detail}")]


def _assert_unrecorded_failure(caplog, row, error_class):
    assert caplog.record_tuples == [(
        LOGGER, logging.DEBUG,
        f"LCM temporal rollup build failure was not recorded for day {DAY} "
        f"({error_class.__name__}, rollup {row['rollup_id']})",
    )]
    assert caplog.records[0].exc_info[0] is error_class


def test_failure_after_publish_is_debug_only(rollup_parts, caplog, monkeypatch):
    store, dag, config = rollup_parts
    _add_node(dag, SCOPE, DAY, SOURCE)
    monkeypatch.setattr(store, "stale_aggregates_for_day", _raise_store_error)

    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        assert build_day(store, dag, config, SCOPE, DAY, summarizer=_summarize) is None

    row = store.get_rollup("day", DAY.isoformat(), SCOPE)
    assert row["status"] == "ready"
    _assert_unrecorded_failure(caplog, row, OSError)


def test_failure_with_superseded_token_is_debug_only(rollup_parts, caplog):
    store, dag, config = rollup_parts
    _add_node(dag, SCOPE, DAY, SOURCE)

    def supersede_and_fail(text, **kwargs):
        assert store.upsert_building("day", DAY.isoformat(), SCOPE) is not None
        return _raise_summary_error(text, **kwargs)

    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        assert build_day(store, dag, config, SCOPE, DAY, summarizer=supersede_and_fail) is None

    row = store.get_rollup("day", DAY.isoformat(), SCOPE)
    assert row["status"] == "building"
    _assert_unrecorded_failure(caplog, row, RuntimeError)


def test_failure_state_not_saved_still_logs_one_warning(rollup_parts, caplog, monkeypatch):
    store, dag, config = rollup_parts
    _add_node(dag, SCOPE, DAY, SOURCE)
    monkeypatch.setattr(store, "mark_failed", _raise_store_error)

    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        assert build_day(store, dag, config, SCOPE, DAY, summarizer=_raise_summary_error) is None

    row = store.get_rollup("day", DAY.isoformat(), SCOPE)
    assert row["status"] == "building"
    warnings = [record for record in caplog.records if record.levelno == logging.WARNING]
    assert [record.getMessage() for record in warnings] == [
        f"LCM temporal rollup build failed for day {DAY} (RuntimeError, rollup {row['rollup_id']})"
    ]
    traces = [(record.levelno, record.exc_info[0]) for record in caplog.records if record.exc_info]
    assert traces == [(logging.DEBUG, OSError), (logging.DEBUG, RuntimeError)]
