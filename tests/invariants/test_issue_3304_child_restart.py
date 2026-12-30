"""I1: an edit in a rotated chat must not duplicate the rest of the chat on restart."""

from collections import Counter

import pytest

from tests.invariants.test_issue_3299_empty_child_carry import (
    CHILD, _append, _bytes, _carry, _compress, _edit, _empty_child, _reachability, _start, _turn,
)


@pytest.mark.parametrize("mode", ["shadow", "on"])
@pytest.mark.parametrize("edits", [(1,), (5,), (-1,), (2, 5, -3)], ids=["front", "middle", "end", "several"])
def test_restart_after_edit_stores_only_the_new_turn(tmp_path, monkeypatch, mode, edits):
    with _empty_child(tmp_path, monkeypatch, mode, restart=True) as (engine, child):
        original = _carry(engine, CHILD)
        for index in edits:
            _edit(child, index, original)
        changed = {_bytes(child[index]) for index in edits}
        _append(engine, child, [{"role": "assistant", "content": "reply to T16"}])
        before = engine._store.get_session_messages(CHILD)
        assert changed <= set(map(_bytes, before))
    engine = _start(tmp_path, CHILD, 6)
    try:
        _append(engine, child, _turn(17))
        after = engine._store.get_session_messages(CHILD)
        assert after[:len(before)] == before
        # The fixture has distinct text for every occurrence, even across the rotation.
        expected = Counter(map(_bytes, [*before, *_turn(17)]))
        actual = Counter(map(_bytes, after))
        assert not expected - actual
        extra = [row["store_id"] for row in before if actual[_bytes(row)] > expected[_bytes(row)]]
        assert actual == expected, (len(before), len(after), extra, engine._last_ingest_reconciliation)
        assert _reachability(engine, CHILD, original) == ([], [])
        for i in range(18, 23):
            _append(engine, child, _turn(i))
        assert _reachability(engine, CHILD, original, _compress(engine, child)) == ([], [])
    finally:
        engine.shutdown()


def test_branch_keeps_its_own_occurrences_of_parent_ids(tmp_path, monkeypatch):
    from tests.test_host_uid_shadow import _engine, _m, _state_db

    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "on")
    _state_db(tmp_path, [("P", None, "compression"), ("B", "P", None, "cli", '{"_branched_from":"P"}')])
    messages = [_m("user", "continue", uid="ask"), _m("assistant", "OK.", uid="answer")]
    for session in ("P", "B", "B"):
        engine = _engine(tmp_path, session)
        try:
            engine.ingest(messages)
            assert [_bytes(m) for m in engine._store.get_session_messages(session)] == list(map(_bytes, messages))
        finally:
            engine.shutdown()
