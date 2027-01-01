"""E7: every named date participates in a carried quote's ISO twin."""
import json

import pytest

from hermes_lcm import tools
from tests.harness import engine_context
from tests.test_issue_1801_carried_followups import REASON, args, plant
from tests.test_issue_1801_twin_parity import QUESTIONS, normalize

PAIRS = [
    ("January 1, 2023", "February 10, 2023"),
    ("Jan 1, 2023", "Feb 10, 2023"),
    ("January 1 2023", "February 10 2023"),
    ("Jan 1st, 2023", "Feb 10th, 2023"),
]


def distinct_quote(first, second):
    return f"I booked the vacation on {first}. I took a vacation to Bali on {second}."


def exercise(tmp_path, first, second, operation, month):
    with engine_context(tmp_path, embeddings_enabled=False) as engine:
        refs = plant(engine, [distinct_quote(first, second),
            "I took a vacation to Kyoto on 2023-03-05."])
        question = QUESTIONS[operation].format(month=month)
        request = args(refs, question, "2023-03-22")
        before = engine._store.connection.total_changes
        result = json.loads(tools.lcm_compile_evidence(request, engine=engine))
        assert engine._store.connection.total_changes == before
        return result


def assert_withheld(result):
    assert result["state"] == "unknown"
    assert result["reason_code"] == REASON
    assert result["direct_fact"] is None and result["computation"] is None
    assert any(x["reason_code"] == REASON and x["time_uncertain"] == "carried"
               for x in result.get("exclusions", []))


@pytest.mark.parametrize("pair", PAIRS)
@pytest.mark.parametrize("operation", QUESTIONS)
@pytest.mark.parametrize("month", ["February", "March"])
def test_distinct_named_dates_match_full_iso_twin(tmp_path, pair, operation, month):
    iso = exercise(tmp_path / "iso", "2023-01-01", "2023-02-10", operation, month)
    named = exercise(tmp_path / "named", *pair, operation, month)
    assert_withheld(iso)
    assert_withheld(named)
    assert normalize(normalize(named, pair[0], "2023-01-01"), pair[1]) == normalize(iso, "")
    assert named["context"] is None


def test_exact_thread_4343710383_january_vacation(tmp_path):
    result = exercise(tmp_path, *PAIRS[0], "date_filter", "January")
    assert_withheld(result)
    assert result["context"] is None
