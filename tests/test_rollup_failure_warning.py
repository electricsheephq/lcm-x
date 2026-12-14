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


def test_failed_publication_logs_one_warning(rollup_parts, caplog, monkeypatch):
    store, dag, config = rollup_parts
    _add_node(dag, SCOPE, DAY, SOURCE)

    def fail_publication(*_args):
        raise OSError("deterministic publication failure")

    monkeypatch.setattr(store, "mark_ready", fail_publication)
    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        assert build_day(store, dag, config, SCOPE, DAY, summarizer=_summarize) is None

    _assert_failure_logs(caplog, "day", DAY, store.get_rollup("day", DAY.isoformat(), SCOPE), OSError)
