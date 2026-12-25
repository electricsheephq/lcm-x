"""#3191: a message that quotes a file mark stands first in the oldest prepared piece, in two compactions in a row."""
import pytest

from hermes_lcm import leaf_prep, tokens
from tests.test_787_slice1_background_leaf_prep import (
    _crossing_view, _frontier, _isolated, _leaf_sources, _turn_end, _view, engine, provider,
)

__all__ = ["_isolated", "engine", "provider"]  # pytest fixtures
pytestmark = pytest.mark.issue(3191)
QUOTE = "The log shows [Externalized payload: kind=raw_payload; ref=fixture.json] there. "


@pytest.mark.parametrize("quotes", [True, False], ids=["quoted-marker", "plain"])
def test_the_first_piece_and_those_behind_it_are_used_twice(engine, _isolated, provider, quotes):
    view = _crossing_view(engine)
    turns = len(view) // 2
    more = _view(2 * turns)[len(view):]
    for row in (view[1], view[-2]):  # the first message, and the first one that the first compaction keeps
        row["content"] = (QUOTE if quotes else "") + row["content"]
    used = 0
    for number in range(2):
        _turn_end(engine, view, tokens_now=engine.threshold_tokens + 1)
        chain = leaf_prep.ready_chain(engine._store.db_path, "conv", _frontier(engine))
        view = engine.compress(view, current_tokens=engine.threshold_tokens + 1)
        now = _isolated.counters["promoted"] - used  # it stops once enough is free
        assert now > 5 and _isolated.counters["rejected_host_unit_split"] == 0 and provider.on("MainThread") == 0
        assert _frontier(engine) == chain[now - 1].covered_store_ids[-1]
        used += now
        view = [*view, *more]
        assert tokens.count_messages_tokens(view) > engine.threshold_tokens
    covered = [store_id for ids in _leaf_sources(engine) for store_id in ids]
    assert covered == list(range(2, _frontier(engine) + 1))  # row 1 is the system prompt
