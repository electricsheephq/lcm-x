"""I1: retrying a screenshot and compacting its saved form."""

from copy import deepcopy

import pytest

from hermes_lcm.tokens import count_messages_tokens
from tests.invariants.host_uid_fixtures import non_uid_host  # noqa: F401
from tests.invariants.test_host_uid_saved_form import PARTS, SAVED, configure, ingest_new_rows, talk
from tests.invariants.test_issue_2781_placeholder_walk import PRUNED, _digest, _group, _msg, _open
from tests.test_issue_581_582_store_complete_survival import _rows, summaries as summaries

T1, T2 = 1_700_000_000.0, 1_700_000_500.0


@pytest.mark.parametrize(
    ("old", "new"),
    [
        pytest.param(None, None, id="no-host-time"),
        pytest.param(T1, T2, id="different-times"),
        pytest.param(T1, T1, id="same-time"),
        pytest.param(T1, None, id="old-time-only"),
        pytest.param(None, T2, id="new-time-only"),
    ],
)
@pytest.mark.parametrize("retry", ["in-place", "new-step-old-listed", "new-step-old-gone", "both-old-ids"])
def test_retry_with_an_old_result_id(tmp_path, monkeypatch, retry, old, new):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "on")
    path = tmp_path / "store"
    call, tool = _group("target", 1, payload=PARTS)
    if old is not None:
        tool["timestamp"] = old
    replay = dict(tool, content=SAVED)
    replay.pop("timestamp", None)
    if new is not None:
        replay["timestamp"] = new
    head, tail, question = talk("head", 6), talk("tail", 4), _msg("question", "user")
    step = dict(call, message_uid="new-call")
    view = {
        "in-place": [*head, call, replay, *tail, question],
        "new-step-old-listed": [*head, call, tool, *tail, question, step, replay],
        "new-step-old-gone": [*head, *tail, question, step, replay],
        "both-old-ids": [*head, *tail, question, call, replay],
    }[retry]
    with _open(path) as engine:
        configure(engine, path)
        engine.ingest(deepcopy([*head, call, tool, *tail]))
    with _open(path, restart=True) as engine:
        configure(engine, path)
        added = ingest_new_rows(engine, view)
        expected = ["user", "assistant", "tool"] if retry.startswith("new-step") else ["user"]
        assert [row["role"] for row in added] == expected


@pytest.mark.parametrize("with_cleared", [False, True], ids=["screenshots", "with-cleared-control"])
def test_compaction_remainder_does_not_grow_with_saved_forms(tmp_path, monkeypatch, summaries, with_cleared):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "on")
    counts = []
    for changes in (1, 2, 3):
        path = tmp_path / str(changes)
        live, view = talk("head", 12), talk("head", 12)
        for i in range(3 + with_cleared):
            call, tool = _group(f"capture-{i}", 1, payload=PARTS)
            between = talk(f"middle-{i}", 6)
            live.extend([call, tool, *between])
            replacement = tool
            if i < changes:
                replacement = dict(tool, content=SAVED)
            elif with_cleared and i == 3:
                replacement = dict(tool, content=PRUNED)
            view.extend([call, replacement, *between])
        view.append(_msg("question", "user"))
        with _open(path) as engine:
            configure(engine, path)
            engine.ingest(deepcopy(live))
        with _open(path, restart=True) as engine:
            configure(engine, path)
            engine._config.fresh_tail_count = 3
            current = deepcopy(view)
            engine.ingest(current)
            engine.note_turn_complete()
            shown = engine.compress(current, current_tokens=count_messages_tokens(current), force=True)
            assert engine._last_compression_status == "compacted", engine._last_compression_noop_reason
            assert len(shown) < len(view)
            counts.append(len(shown))
    assert counts == [counts[0]] * 3


@pytest.mark.parametrize("mode", ["off", "shadow"])
def test_mode_control_snapshot(tmp_path, monkeypatch, summaries, mode):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    path = tmp_path / "store"
    head, tail = talk("head", 6), talk("tail", 4)
    parts = [PARTS[0], {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]
    call, tool = _group("target", 1, payload=parts)
    with _open(path) as engine:
        engine._config.large_output_externalization_enabled = False
        engine.ingest(deepcopy([*head, call, tool, *tail]))
    with _open(path, restart=True) as engine:
        engine._config.large_output_externalization_enabled = False
        view = [*head, call, dict(tool, content=SAVED), *tail, _msg("question", "user")]
        engine.ingest(view)
        engine.note_turn_complete()
        shown = engine.compress(view, current_tokens=count_messages_tokens(view), force=True)
        assert engine._last_compression_status == "compacted", engine._last_compression_noop_reason
        rows = [{key: value for key, value in row.items() if key not in {"timestamp", "ingested_at"}}
                for row in _rows(engine)]
        snapshot = {"rows": rows, "returned": shown, "summaries": summaries}
        print(f"saved-form-control {mode}: {len(rows)} rows, {len(shown)} returned, {_digest(snapshot)}")
