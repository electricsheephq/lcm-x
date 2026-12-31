"""Source numbers and local days belong to the stored summary, outside the writer's reply."""

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from hermes_lcm import escalation, summary_stamps
from hermes_lcm.summary_prefix import _short_summary_part_text
from tests.test_summary_coverage_line import (
    EPOCH, HINT, LEAF, _assert_replay, _compress, _crossing_view, _engine, _nodes, _stored_row_signature,
)


def test_span_precedes_the_hint_and_replays_in_both_forms(tmp_path, monkeypatch):
    monkeypatch.setattr(escalation, "_invoke_summary_llm", lambda *a, **k: LEAF + HINT)
    instance = _engine(tmp_path, background_leaf_prep_enabled=False, embeddings_enabled=False)
    try:
        view = _crossing_view(instance)[:32]
        for j, row in enumerate(view):
            row["timestamp"] = EPOCH + j
        instance.ingest(view)
        out = _compress(instance, view)
        node = _nodes(instance)[0]
        line = f"#{min(node.source_ids)}-{max(node.source_ids)}, 2026-11-24"
        assert node.summary == LEAF + "\n" + line + HINT
        assert node.expand_hint == "synthetic turns"
        short = _short_summary_part_text(node)
        assert line in short and HINT not in short
        before = _stored_row_signature(instance)
        _assert_replay(instance, out, node.node_id)
        _assert_replay(instance, [{"role": "user", "content": short}], node.node_id)
        assert _stored_row_signature(instance) == before
    finally:
        instance.shutdown()


DAY = datetime(2026, 11, 29, 16, tzinfo=timezone.utc).timestamp()  # Midnight has passed in Tokyo.


@pytest.mark.parametrize("first, last, suffix", [
    ((DAY, DAY), (DAY + 1, None), ", ~2026-11-30"),
    ((DAY - 86400, None), (DAY, DAY), ", ~2026-11-29/30"),
    ((DAY, DAY), (DAY + 86400, None), ", 2026-11-30/~2026-12-01"),
    ((None, None), (None, None), ""),
])
def test_local_days_follow_message_numbers(monkeypatch, first, last, suffix):
    monkeypatch.setattr(summary_stamps, "carried_stamp_ids", lambda *args: set())
    rows = [(1000000001, *last), (1000000000, *first)]
    conn = SimpleNamespace(execute=lambda *args: rows)
    config = SimpleNamespace(_summary_day_zone="Asia/Tokyo")
    text = "Covers: time unknown (#9 to #10).\nEarlier turns."
    result = summary_stamps.with_span(conn, [r[0] for r in rows], "messages", text, config, 1000)
    assert result == text + "\n#1000000000-1000000001" + suffix
    assert summary_stamps.without_span(result) == text


def test_range_must_fit_a_tenth_and_leave_the_summary_shorter(monkeypatch):
    monkeypatch.setattr(summary_stamps, "message_stamps", lambda *a, **k: {})
    monkeypatch.setattr(summary_stamps.tokens, "count_tokens", len)
    config = SimpleNamespace(_summary_day_zone="UTC")

    def stamp(text, source):
        return summary_stamps.with_span(None, [1, 2], "messages", text, config, source)

    # The newline and #1-2 cost five. Equality is allowed only at the overhead limit.
    assert stamp("short", 49) == "short"
    assert stamp("short", 50) == "short\n#1-2"
    assert stamp("x" * 45, 50) == "x" * 45
    assert stamp("x" * 44, 50) == "x" * 44 + "\n#1-2"
