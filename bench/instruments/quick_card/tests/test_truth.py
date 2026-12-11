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
