"""#2989: a picture message that Hermes gives back as text does not cost the prepared summary that covers it."""
import logging

import pytest

from tests.test_787_slice1_background_leaf_prep import _isolated, provider
from tests.test_repro_her_refusals import _prepare, _row, engine

__all__ = ["_isolated", "engine", "provider"]  # pytest fixtures
pytestmark = pytest.mark.issue(2989)
WORDS = "look\n\n[Image attached at: /m/1.png]"
PICTURE = [{"type": "text", "text": WORDS}, {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "1" * 30_000}}]
SAVED = WORDS + "\n[screenshot]"


@pytest.mark.parametrize("later", [SAVED, SAVED + "\nRemembered: two cats."], ids=["a picture", "a picture with what a memory added"])
def test_the_prepared_summary_is_used(engine, _isolated, caplog, later):
    changed = {**_row("changed", "user"), "content": PICTURE, "timestamp": 0.5}
    stored = [_row("before", "user", 500), _row("answer", "assistant", 60), changed, _row("behind", "assistant", 650)]
    view, mapped, chain = _prepare(engine, stored)
    assert any(mapped[id(changed)] in leaf.covered_store_ids for leaf in chain)
    host = [{**row, "content": later} if row is changed else row for row in view]
    with caplog.at_level(logging.INFO):
        engine.compress(host, current_tokens=engine.threshold_tokens + 1)
    assert _isolated.counters["rejected_host_unit_split"] == 0
    assert _isolated.counters["promoted"] > 0


@pytest.mark.issue(3907)
@pytest.mark.parametrize("ids", ["off", "shadow", "on"])
@pytest.mark.parametrize("other", ["a page", None], ids=["beside another result", "alone"])
def test_the_prepared_summary_across_a_tools_picture_is_used(engine, _isolated, caplog, monkeypatch, other, ids):
    """The same for a screenshot, whose step Hermes gives back without times. No row has a real id of Hermes."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", ids)
    names = ["c1", "c2"][:1 + (other is not None)]
    call = {**_row("", "assistant"), "content": "", "timestamp": 1.5, "tool_calls": [
        {"id": n, "type": "function", "function": {"name": "look_at_screen", "arguments": "{}"}} for n in names]}
    shot = {"role": "tool", "tool_call_id": "c1", "tool_name": "look_at_screen", "timestamp": 2.5,
            "content": [{"type": "text", "text": "Screenshot"}, PICTURE[1]]}
    results = [shot, *([{**shot, "tool_call_id": "c2", "content": other}] if other else [])]
    asked = {**_row("look at the screen", "user"), "timestamp": 0.5}
    stored = [_row("before", "user", 500), _row("answer", "assistant", 60), asked, call, *results, _row("behind", "assistant", 650)]
    view, mapped, chain = _prepare(engine, stored)
    assert any(mapped[id(shot)] in leaf.covered_store_ids for leaf in chain)
    host = [{k: v for k, v in {**row, "content": "Screenshot\n[screenshot]" if row is shot else row["content"]}.items() if k != "timestamp"}
            if row is call or row in results else row for row in view]
    with caplog.at_level(logging.INFO):
        engine.compress(host, current_tokens=engine.threshold_tokens + 1)
    assert _isolated.counters["rejected_host_unit_split"] == 0
    assert _isolated.counters["promoted"] > 0
