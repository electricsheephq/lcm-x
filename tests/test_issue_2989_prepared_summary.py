"""#2989, #3907: a message that Hermes gives back in another form does not cost the prepared summary that covers it."""
import logging
import sys
from types import ModuleType

import pytest

from tests.test_787_slice1_background_leaf_prep import _isolated, provider
from tests.test_repro_her_refusals import _prepare, _row, engine

__all__ = ["_isolated", "engine", "provider"]  # pytest fixtures
pytestmark = pytest.mark.issue(2989)
TAG = "<memory-context>"
WORDS = "look\n\n[Image attached at: /m/1.png]"
PICTURE = [{"type": "text", "text": WORDS}, {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "1" * 30_000}}]
SAVED = WORDS + "\n[screenshot]"


@pytest.mark.parametrize("first, later", [
    (PICTURE, SAVED),
    (PICTURE, SAVED + "\nRemembered: two cats."),
    (f"what does {TAG} mean?", "what does  mean?"),
], ids=["a picture", "a picture with what a memory added", "the memory tag"])
def test_the_prepared_summary_is_used(engine, _isolated, caplog, monkeypatch, first, later):
    package, turns = ModuleType("session_rules"), ModuleType("session_rules.turns")
    package.turns, turns.sanitize_context = turns, lambda text: text.replace(TAG, "")
    monkeypatch.setitem(sys.modules, "session_rules", package)
    monkeypatch.setitem(sys.modules, "session_rules.turns", turns)
    changed = {**_row("changed", "user"), "content": first, "timestamp": 0.5}
    stored = [_row("before", "user", 500), _row("answer", "assistant", 60), changed, _row("behind", "assistant", 650)]
    view, mapped, chain = _prepare(engine, stored)
    assert any(mapped[id(changed)] in leaf.covered_store_ids for leaf in chain)
    host = [{**row, "content": later} if row is changed else row for row in view]
    with caplog.at_level(logging.INFO):
        engine.compress(host, current_tokens=engine.threshold_tokens + 1)
    assert _isolated.counters["rejected_host_unit_split"] == 0
    assert _isolated.counters["promoted"] > 0
