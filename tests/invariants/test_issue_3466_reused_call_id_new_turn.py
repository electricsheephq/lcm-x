"""A new screenshot turn must survive a cold bind when its call ID is reused.

Issue #3466 skipped a new turn when its screenshot text matched the prior turn.
Any redesign of screenshot replay must keep this check green.
"""

import base64
from collections import Counter

import pytest

from hermes_lcm.externalize import extract_externalized_ref
from tests.test_ingest_protection import _engine

pytestmark = pytest.mark.issue(3466)

_TOOL_NAME = "browser_snapshot"
_CALL_ID = "screenshot-call"
_TEXT = "Synthetic browser screenshot"
_PROJECTION = _TEXT + "\n[screenshot]"
_CHANGED_PROJECTION = "A different page state\n[screenshot]"
_LARGE = 10_500
_SMALL = 18


def _parts(size):
    encoded = base64.b64encode(b"x" * size).decode("ascii")
    return [
        {"type": "text", "text": _TEXT},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}},
    ]


def _turn(content, *, call_id, stamped=False):
    user = {"role": "user", "content": "Inspect the page"}
    if stamped:
        user["timestamp"] = 1_700_000_000
    return [
        user,
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": call_id, "function": {"name": _TOOL_NAME, "arguments": "{}"}}],
        },
        {"role": "tool", "content": content, "tool_call_id": call_id, "tool_name": _TOOL_NAME},
        {"role": "assistant", "content": "Page inspected."},
    ]


def _row_key(row):
    return row["role"], row["content"], row.get("tool_call_id")


def _rows(engine):
    return engine._store.get_session_messages(engine.current_session_id)


@pytest.mark.parametrize(
    ("size", "with_history", "distinct_ids", "new_projection"),
    [
        pytest.param(_LARGE, False, False, _PROJECTION, id="main-large"),
        pytest.param(_SMALL, False, False, _PROJECTION, id="main-small"),
        pytest.param(_LARGE, True, False, _PROJECTION, id="hist"),
        pytest.param(_LARGE, False, False, _CHANGED_PROJECTION, id="pos"),
        pytest.param(_LARGE, False, True, _PROJECTION, id="dmain"),
        pytest.param(_LARGE, False, True, _CHANGED_PROJECTION, id="dpos"),
        # The probe's byte-identical T2 image is delivered only as text. The
        # cold input for smain therefore matches dmain.
        pytest.param(_LARGE, False, True, _PROJECTION, id="smain"),
        pytest.param(_LARGE, True, True, _PROJECTION, id="shist"),
    ],
)
def test_cold_bind_stores_whole_new_screenshot_turn(tmp_path, size, with_history, distinct_ids, new_projection):
    first_id, new_id = ("screenshot-call-1", "screenshot-call-2") if distinct_ids else (_CALL_ID, _CALL_ID)
    first = _engine(tmp_path)
    first.ingest(_turn(_parts(size), call_id=first_id, stamped=True))
    before = _rows(first)
    assert len(before) == 4
    assert bool(extract_externalized_ref(before[2]["content"])) is (size == _LARGE)
    # A crash leaves the committed rows without a session-end or shutdown flush.
    first._store.close()

    new_turn = _turn(new_projection, call_id=new_id)
    expected_keys = list(map(_row_key, new_turn))
    history = _turn(_PROJECTION, call_id=first_id, stamped=True) if with_history else []
    restarted = _engine(tmp_path)
    restarted.ingest(history + new_turn)
    after = _rows(restarted)

    before_counts = Counter(map(_row_key, before))
    after_counts = Counter(map(_row_key, after))
    increases = {key: after_counts[key] - before_counts[key] for key in expected_keys}
    assert len(after) >= len(before) + 4, (len(before), len(after), increases)
    assert all(count >= 1 for count in increases.values()), (len(before), len(after), increases)
    if not with_history:
        assert len(after) == 8
