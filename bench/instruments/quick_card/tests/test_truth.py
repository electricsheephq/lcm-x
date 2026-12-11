import pytest

from bench.instruments.quick_card.truth import score


@pytest.mark.parametrize(("writes", "bindings", "bars"), [
    ({}, {0: 10}, (1, 0)),
    ({0: 11, 1: 12}, {}, (0, 1)),
    ({0: 11}, {1: 10}, (1, 1)),  # Same number of writes as the correct outcome.
    ({1: 11}, {0: 10}, (0, 0)),
])
def test_occurrence_scoring(writes, bindings, bars):
    result = score([10, None], writes, bindings)
    assert (result["B1"], result["B2"]) == bars


def test_loss_split_with_equal_stored_content_and_without():
    result = score([None, None], {}, {0: 10}, content_copies={0})
    assert (result["B1"], result["B1_occurrence_only"], result["B1_content_level"], result["B2"]) == (2, 1, 1, 0)
    assert [row["B1_class"] for row in result["rows"]] == ["OCCURRENCE-ONLY", "CONTENT-LEVEL"]
