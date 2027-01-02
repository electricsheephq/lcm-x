"""I1, I8: fresh host ids behind a shortened view, and regrowth of known tool turns."""

from copy import deepcopy
from unittest.mock import patch

import pytest

from tests.test_host_uid_shadow import _state_db
from tests.test_issue_1674_known_ids import Chat, keys, loaded, opened, started, stored, summaries as summaries

pytestmark = pytest.mark.issue(1525)


@pytest.mark.parametrize("mode", ["shadow", "on"])
@pytest.mark.parametrize("undo", [1, 2, 4])
@pytest.mark.parametrize("between", ["nothing", "ingest", "forced", "automatic"])
def test_tool_turns_after_undo(tmp_path, monkeypatch, mode, undo, between):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    _state_db(tmp_path, [("S", None, None)])
    chat = Chat()
    full = [row for i in range(4) for row in chat.turn(f"old{i}")]
    view = full[:-4 * undo]
    expected = keys(full)
    with opened(tmp_path, fresh_tail_count=30, leaf_chunk_tokens=20_000) as engine:
        engine.ingest(deepcopy(full))
        if between == "ingest":
            engine.ingest(deepcopy(view))
        elif between != "nothing":
            assert engine.compress(deepcopy(view), current_tokens=100, force=between == "forced") == view
        for i, original in enumerate((full[-4:], full[:4], None, None, None)):
            # New calls, but the words of the undone turn and of a surviving turn.
            texts = tuple(original[j]["content"] for j in (0, 2, 3)) if original else (None,) * 3
            new = chat.turn(f"new{i}", texts=texts)
            view = [*view, *new]
            expected.extend(keys(new))
            engine.ingest(deepcopy(view))
            assert [row[:3] for row in stored(engine)] == expected
        engine.ingest(deepcopy(view))
        assert [row[:3] for row in stored(engine)] == expected
    for _ in range(2):
        assert started(tmp_path, loaded(view)) == []


@pytest.mark.parametrize("mode", ["shadow", "on"])
@pytest.mark.parametrize("shape", ["reset-end", "reset-middle", "restart-middle", "extended"])
def test_regrowing_known_rows_after_undo(tmp_path, monkeypatch, mode, shape):
    """#1570: moving the fresh row or restarting cannot make it a second occurrence."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    _state_db(tmp_path, [("S", None, None)])
    chat = Chat()
    full = [chat.row(f"old{i}", "assistant" if i % 2 else "user") for i in range(8)]
    fresh = chat.row("fresh", "user")
    view = [*full, fresh] if shape == "reset-end" else [*full[:4], fresh, *full[4:]]
    with opened(tmp_path) as engine:
        for rows in (full, full[:4], [*full[:4], fresh]):
            engine.ingest(deepcopy(rows))
        assert [row[:3] for row in stored(engine)] == keys([*full, fresh])
        if shape.startswith("reset"):
            engine.on_session_reset()
        if shape != "restart-middle":
            engine.ingest(deepcopy(view))
            assert len(stored(engine)) == 9
    extra = [chat.row("another", "assistant")] if shape == "extended" else []
    view.extend(extra)
    assert [row[:3] for row in started(tmp_path, view)] == keys(extra)
    assert started(tmp_path, view) == []


@pytest.mark.parametrize("mode", ["shadow", "on"])
@pytest.mark.parametrize("between", ["ingest", "automatic", "forced"])
def test_undo_in_a_chat_compacted_before(tmp_path, summaries, monkeypatch, mode, between):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    _state_db(tmp_path, [("S", None, None)])
    chat = Chat()
    full = [row for i in range(14) for row in chat.turn(f"old{i}")]
    with opened(tmp_path, fresh_tail_count=12, leaf_chunk_tokens=200) as engine:
        engine.ingest(deepcopy(full))
        view = engine.compress(deepcopy(full), current_tokens=190_000, force=True)
        assert 0 < len(view) < len(full) and engine._last_compression_status == "compacted"
        assert "Earlier turns." in view[0]["content"] and view[-4:] == full[-4:]
        for i in range(2):
            view = [*view, *chat.turn(f"undone{i}")]
            engine.ingest(deepcopy(view))
        assert not engine._compress_commit_proof
        view = view[:-8]
        if between == "ingest":
            engine.ingest(deepcopy(view))
        else:
            view = engine.compress(deepcopy(view), current_tokens=100, force=between == "forced")
            assert "Earlier turns." in view[0]["content"] and view[-4:] == full[-4:]
        expected = [row[:3] for row in stored(engine)]
        assert len(expected) == len(full) + 8
        for i in range(3):
            new = chat.turn(f"new{i}")
            view = [*view, *new]
            expected.extend(keys(new))
            engine.ingest(deepcopy(view))
            assert [row[:3] for row in stored(engine)] == expected
    for _ in range(2):
        assert started(tmp_path, loaded(view)) == []


@pytest.mark.parametrize("mode", ["shadow", "on"])
def test_known_tail_rejoined_with_a_new_question(tmp_path, monkeypatch, mode):
    """The host withholds two turns for /compress here 2. Only the next question is new."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    _state_db(tmp_path, [("S", None, None)])
    chat = Chat()
    full = [row for i in range(4) for row in chat.turn(f"t{i}")]
    with opened(tmp_path, fresh_tail_count=30, leaf_chunk_tokens=20_000) as engine:
        engine.ingest(deepcopy(full))
        assert engine.compress(deepcopy(full[:8]), current_tokens=100, force=True) == full[:8]
        assert len(engine._last_active_replay_source_identities) == 8 and engine._ingest_cursor == 16
        view = [*full, chat.row("next", "user")]
        # A later replay check could hide an unnecessary rewind over the bound tail.
        with patch.object(engine, "_build_ingest_replay", wraps=engine._build_ingest_replay) as replay:
            engine.ingest(deepcopy(view))
        assert replay.call_args.kwargs["cursor"] == len(full)
        assert [row[:3] for row in stored(engine)] == keys(view)


@pytest.mark.parametrize("mode", ["shadow", "on"])
@pytest.mark.parametrize("second", [1, 2])
def test_second_undo_then_the_same_question(tmp_path, monkeypatch, mode, second):
    """The list is now shorter than the remembered one, too, and the new question has the words of the one it replaces."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    _state_db(tmp_path, [("S", None, None)])
    chat = Chat()
    full = [row for i in range(5) for row in chat.turn(f"t{i}")]
    expected = keys(full)
    with opened(tmp_path, fresh_tail_count=30, leaf_chunk_tokens=20_000) as engine:
        engine.ingest(deepcopy(full))
        view = full[:-4]
        assert engine.compress(deepcopy(view), current_tokens=100, force=True) == view
        taken_back, view = view[-4 * second:], view[:-4 * second]
        for row in chat.turn("again", texts=tuple(taken_back[i]["content"] for i in (0, 2, 3))):
            view = [*view, row]
            expected.extend(keys([row]))
            engine.ingest(deepcopy(view))
            assert [row[:3] for row in stored(engine)] == expected
    assert started(tmp_path, loaded(view)) == []


def test_remembered_rows_without_a_stored_id_stay_known(tmp_path, monkeypatch):
    """Rows stored while ids were off have none in the store. The remembered list still says that they are old."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "off")
    _state_db(tmp_path, [("S", None, None)])
    chat = Chat()
    full = [row for i in range(4) for row in chat.turn(f"t{i}")]
    untimed = [{k: v for k, v in row.items() if k != "timestamp"} for row in full]
    with opened(tmp_path, fresh_tail_count=30, leaf_chunk_tokens=20_000) as engine:
        engine.ingest(deepcopy(untimed))
        monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "shadow")
        view = untimed[:-4]
        assert engine.compress(deepcopy(view), current_tokens=100, force=True) == view
        question = chat.row("next", "user")
        engine.ingest(deepcopy([*view, question]))
        assert [row[:3] for row in stored(engine)] == keys([*full, question])


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="#1525: with ids off the turns after an undo and an unchanged compress are still missed")
def test_ids_off_keeps_the_fault(tmp_path, monkeypatch):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "off")
    _state_db(tmp_path, [("S", None, None)])
    chat = Chat()
    full = [row for i in range(4) for row in chat.turn(f"t{i}")]
    with opened(tmp_path, fresh_tail_count=30, leaf_chunk_tokens=20_000) as engine:
        engine.ingest(deepcopy(full))
        view = full[:-8]
        if engine.compress(deepcopy(view), current_tokens=100, force=True) != view:
            pytest.fail("setup: the compress changed the list", pytrace=False)
        new = chat.turn("new")
        engine.ingest(deepcopy([*view, *new]))
        assert [row[:3] for row in stored(engine)] == keys([*full, *new])


@pytest.mark.parametrize("mode", ["shadow", "on"])
@pytest.mark.parametrize("without", [(1,), (1, 2), (3,), (2, 3), (0,), (0, 1), (0, 1, 2)])
@pytest.mark.parametrize("timed", [True, False])
def test_new_turn_with_rows_without_an_id(tmp_path, monkeypatch, mode, without, timed):
    """One id is enough to see that a turn is new. No result may be stored without its call."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    _state_db(tmp_path, [("S", None, None)])
    chat = Chat()
    full = [row for i in range(4) for row in chat.turn(f"t{i}")]
    new = [{k: v for k, v in row.items() if i not in without or k != "message_uid"} for i, row in enumerate(chat.turn("new"))]
    if not timed:
        new = [{k: v for k, v in row.items() if k != "timestamp"} for row in new]
    with opened(tmp_path, fresh_tail_count=30, leaf_chunk_tokens=20_000) as engine:
        engine.ingest(deepcopy(full))
        view = full[:-8]
        assert engine.compress(deepcopy(view), current_tokens=100, force=True) == view
        engine.ingest(deepcopy([*view, *new]))
        assert [row[:3] for row in stored(engine)] == keys([*full, *new])


@pytest.mark.parametrize("mode", ["shadow", "on"])
def test_undo_of_everything_then_the_end_of_the_session(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    _state_db(tmp_path, [("S", None, None)])
    chat = Chat()
    full = [row for i in range(4) for row in chat.turn(f"t{i}")]
    with opened(tmp_path, fresh_tail_count=30, leaf_chunk_tokens=20_000) as engine:
        engine.ingest(deepcopy(full))
        assert engine.compress(deepcopy(full[:-8]), current_tokens=100, force=True) == full[:-8]
        engine.ingest([])
        engine.on_session_end("S", [])
        assert [row[:3] for row in stored(engine)] == keys(full)
