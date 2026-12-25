"""#3165: an lcm_recent answer that is empty because a read failed says so; an empty day still looks like one."""
from datetime import timedelta

import pytest

from hermes_lcm import recent, tools
from tests.test_recent_by_day import (
    DAY, _leaf, _period, _read, reader as reader, timed_reader as timed_reader,
)

YESTERDAY = DAY - timedelta(days=1)


def _fail(*_args, **_kwargs):
    raise ValueError("made-up failure")


def _break(monkeypatch, where):
    monkeypatch.setattr(recent, {"composition": "_probe_recent_day", "rollups": "_recent_window_rollups"}[where], _fail)


def _fill(engine, monkeypatch):
    """A day with more summaries than one call may read, so the stored-section answer is empty."""
    for hour in range(4):
        _leaf(engine, YESTERDAY, hour=hour)
    monkeypatch.setattr(tools, "_LCM_RECENT_FRONTIER_WORK_LIMIT", 3)


@pytest.mark.parametrize("where", ["composition", "rollups"])
def test_an_empty_answer_after_an_error_says_so(reader, monkeypatch, where):
    engine, _ = reader
    _fill(engine, monkeypatch)
    _break(monkeypatch, where)
    payload, result = _read(engine, _period(YESTERDAY))
    assert result["sections"] == []
    assert payload.startswith('{"incomplete": "nothing was searched to the end; ')


def test_too_many_summaries_are_no_empty_day(reader, monkeypatch):
    engine, _ = reader
    _fill(engine, monkeypatch)
    _, result = _read(engine, _period(YESTERDAY))
    assert result["sections"] and result["coverage"] == "incomplete"
    _, empty = _read(engine, _period(DAY - timedelta(days=9)))
    assert (empty["sections"], empty.get("coverage", "complete")) == ([], "complete")  # The stored-section answer has no coverage.
    assert "incomplete" not in empty


@pytest.mark.parametrize("where", ["composition", "rollups"])
def test_an_answer_with_summaries_stays_as_it_was(reader, monkeypatch, where):
    engine, _ = reader
    _leaf(engine, YESTERDAY)
    _break(monkeypatch, where)
    payload, result = _read(engine, _period(YESTERDAY))
    assert len(result["sections"]) == 1
    assert "incomplete" not in result
