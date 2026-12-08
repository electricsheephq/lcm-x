"""Cold ingest recognises the exact text form Hermes persists for image tool results."""

import base64
from collections import Counter

import pytest

from hermes_lcm import reconcile
from hermes_lcm.externalize import extract_externalized_ref
from tests.test_ingest_protection import _engine

_TOOL_NAME = "browser_snapshot"
_CALL_ID = "screenshot-call"
_TEXT = "Synthetic browser screenshot"
_PROJECTION = _TEXT + "\n[screenshot]"


def _parts(size):
    encoded = base64.b64encode(b"x" * size).decode("ascii")
    return [
        {"type": "text", "text": _TEXT},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}},
    ]


def _turn(content):
    return [
        {"role": "user", "content": "Inspect the page", "timestamp": 1_700_000_000},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": _CALL_ID, "function": {"name": _TOOL_NAME, "arguments": "{}"}}],
        },
        {"role": "tool", "content": content, "tool_call_id": _CALL_ID, "tool_name": _TOOL_NAME},
        {"role": "assistant", "content": "Page inspected."},
    ]


def _rows(engine):
    return engine._store.get_session_messages(engine.current_session_id)


@pytest.mark.parametrize(("size", "externalized"), [(10_500, True), (18, False)], ids=["large", "small"])
def test_cold_bind_reuses_screenshot_row(tmp_path, size, externalized):
    first = _engine(tmp_path)
    first._ingest_messages(_turn(_parts(size)))
    before = _rows(first)
    assert len(before) == 4
    assert bool(extract_externalized_ref(before[2]["content"])) is externalized
    first._store.close()

    restarted = _engine(tmp_path)
    restarted._ingest_messages(_turn(_PROJECTION))

    assert len(_rows(restarted)) == len(before)


def _next_turn(content):
    messages = _turn(content)
    messages[0] = dict(messages[0], content="Inspect the page again", timestamp=1_700_000_001)
    return messages


def _cold_bind(tmp_path, original, incoming):
    first = _engine(tmp_path)
    first._ingest_messages(original)
    before = len(_rows(first))
    first._store.close()

    restarted = _engine(tmp_path)
    restarted._ingest_messages(incoming)
    return before, _rows(restarted)


def test_two_matching_rows_are_ambiguous_even_with_identical_identities(tmp_path):
    original = _turn(_parts(18)) + _next_turn(_parts(18))
    replay = _turn(_PROJECTION) + _next_turn(_PROJECTION)

    before, after = _cold_bind(tmp_path, original, replay)

    assert before == 8
    assert len(after) == 14


@pytest.mark.parametrize("change", [{"content": _PROJECTION + "!"}, {"tool_name": "other_tool"}, {"tool_name": ""}],
                         ids=["one-character", "other-name", "missing-name"])
def test_projection_and_tool_name_must_match_exactly(tmp_path, change):
    replay = _turn(_PROJECTION)
    replay[2].update(change)

    before, after = _cold_bind(tmp_path, _turn(_parts(18)), replay)

    assert before == 4
    assert len(after) == 7


@pytest.mark.parametrize("new_content", ["New tool output\n[screenshot]", _PROJECTION],
                         ids=["changed-output", "same-projection-new-turn"])
def test_new_result_reusing_call_id_is_stored(tmp_path, new_content):
    original = _turn(_parts(18))

    before, after = _cold_bind(tmp_path, original, _turn(_PROJECTION) + _next_turn(new_content))

    assert before == 4
    assert len(after) == 8
    assert after[6]["content"] == new_content


def test_stored_text_matches_literally(tmp_path):
    original = _turn(_PROJECTION)

    before, after = _cold_bind(tmp_path, original, original)

    assert before == 4
    assert len(after) == before


def test_literal_text_and_image_with_same_projection_do_not_alias(tmp_path):
    original = _turn(_PROJECTION) + _next_turn(_parts(18))
    replay = _turn(_PROJECTION) + _next_turn(_PROJECTION)

    before, after = _cold_bind(tmp_path, original, replay)

    assert before == 8
    assert len(after) == 11
    assert after[-2]["content"] == _PROJECTION


def test_missing_screenshot_payload_keeps_the_literal_replay(tmp_path):
    first = _engine(tmp_path)
    first._ingest_messages(_turn(_parts(10_500)))
    before = _rows(first)
    assert len(before) == 4
    ref = extract_externalized_ref(before[2]["content"])
    assert ref
    payload = tmp_path / "externalized" / ref
    first._store.close()
    payload.rename(payload.with_suffix(".offline"))

    restarted = _engine(tmp_path)
    restarted._ingest_messages(_turn(_PROJECTION))

    assert len(_rows(restarted)) == 7
    assert _rows(restarted)[-2]["content"] == _PROJECTION


@pytest.mark.parametrize("explicit_summary", [True, False], ids=["explicit", "text-parts"])
def test_cold_bind_can_derive_envelope_summary_with_marker(tmp_path, explicit_summary):
    parts = _parts(18)
    envelope = {"_multimodal": True, "content": parts}
    if explicit_summary:
        envelope["text_summary"] = _PROJECTION
    else:
        parts[0]["text"] = _PROJECTION

    before, after = _cold_bind(tmp_path, _turn(envelope), _turn(_PROJECTION))

    assert before == 4
    assert len(after) == before


@pytest.mark.parametrize(("stamp_offset", "expected"), [(0, 4), (1, 7)], ids=["equal", "different"])
def test_cold_bind_checks_both_known_screenshot_timestamps(tmp_path, stamp_offset, expected):
    original = _turn(_parts(18))
    replay = _turn(_PROJECTION)
    original[2]["timestamp"] = 1_700_000_002
    replay[2]["timestamp"] = original[2]["timestamp"] + stamp_offset

    before, after = _cold_bind(tmp_path, original, replay)

    assert before == 4
    assert len(after) == expected


def test_candidate_ending_on_aliased_row_cannot_use_it_as_anchor(tmp_path):
    before, after = _cold_bind(tmp_path, _turn(_parts(18)), _turn(_PROJECTION)[:3])

    assert before == 4
    assert len(after) == 6
    assert after[-1]["content"] == _PROJECTION


def test_compaction_map_resolves_cold_screenshot_text_to_its_stored_row(tmp_path):
    first = _engine(tmp_path)
    first._ingest_messages(_turn(_parts(10_500)))
    screenshot_id = _rows(first)[2]["store_id"]
    first._store.close()

    restarted = _engine(tmp_path)
    replay = _turn(_PROJECTION)
    restarted._ingest_messages(replay)

    assert restarted._get_store_id_map_for_messages(replay)[id(replay[2])] == screenshot_id


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="Existing screenshot replay copies obscure the original tail")
def test_cold_bind_over_existing_screenshot_copies_adds_no_rows(tmp_path, monkeypatch):
    first = _engine(tmp_path)
    first._ingest_messages(_turn(_parts(18)))
    first._store.close()

    replay = _turn(_PROJECTION)
    earlier = _engine(tmp_path)
    # Simulate the old cold bind. The alias prevents new copies on a clean store;
    # it does not repair copies already stored by a previous bind.
    with monkeypatch.context() as old:
        old.setattr(earlier, "_durable_tool_text_identity", lambda *args, **kwargs: None)
        earlier._ingest_messages(replay)
    before = _rows(earlier)
    if len(before) != 7 or before[-2]["content"] != _PROJECTION:
        pytest.fail("The earlier bind must leave copies including the literal screenshot text")
    earlier._store.close()

    restarted = _engine(tmp_path)
    restarted._ingest_messages(replay)
    assert len(_rows(restarted)) == len(before)


def test_screenshot_alias_work_is_bounded_per_bind_and_compaction_pass(tmp_path, monkeypatch):
    original, replay = [], []
    for index in range(40):
        call_id = f"{_CALL_ID}-{index}"
        for messages, turn in ((original, _turn(_parts(10_500))), (replay, _turn(_PROJECTION))):
            turn[0].update(content=f"Inspect page {index}", timestamp=1_700_000_000 + index)
            turn[1]["tool_calls"][0]["id"] = call_id
            turn[2]["tool_call_id"] = call_id
            messages.extend(turn)
    first = _engine(tmp_path)
    first._ingest_messages(original)
    before = _rows(first)
    assert len(before) == 160
    assert all(extract_externalized_ref(row["content"]) for row in before[2::4])
    first._store.close()

    restarted = _engine(tmp_path)
    lookups, loads = Counter(), Counter()
    active_call = None
    fast_walks = []
    load_payload = reconcile.load_externalized_payload
    find_rows = restarted._store.find_session_tool_rows
    alias_identity = restarted._durable_tool_text_identity
    build_walk = restarted._build_walk_projection

    def track_alias(message, *args, **kwargs):
        nonlocal active_call
        active_call = message.get("tool_call_id") if message["role"] == "tool" else None
        try:
            return alias_identity(message, *args, **kwargs)
        finally:
            active_call = None

    def count_rows(session_id, call_id, **kwargs):
        if active_call is not None:
            lookups[call_id] += 1
        return find_rows(session_id, call_id, **kwargs)

    def count_payload(ref, **kwargs):
        if active_call is not None:
            loads[active_call] += 1
        return load_payload(ref, **kwargs)

    def track_walk(run):
        facts = build_walk(run)
        fast_walks.append(bool(facts))
        return facts

    monkeypatch.setattr(restarted, "_build_walk_projection", track_walk)
    monkeypatch.setattr(restarted, "_durable_tool_text_identity", track_alias)
    monkeypatch.setattr(restarted._store, "find_session_tool_rows", count_rows)
    monkeypatch.setattr(reconcile, "load_externalized_payload", count_payload)

    counts = {}
    restarted._ingest_messages(replay)
    counts["bind"] = (lookups.copy(), loads.copy())
    assert len(_rows(restarted)) == len(before)
    for index in range(2):
        lookups.clear()
        loads.clear()
        restarted.compress(replay, force=True)
        counts[f"pass {index + 1}"] = (lookups.copy(), loads.copy())

    totals = {phase: (rows.total(), payloads.total()) for phase, (rows, payloads) in counts.items()}
    expected = Counter({f"{_CALL_ID}-{index}": 1 for index in range(40)})
    for phase, (rows, payloads) in counts.items():
        assert rows == payloads == expected, (phase, totals)
    assert fast_walks == [True]
