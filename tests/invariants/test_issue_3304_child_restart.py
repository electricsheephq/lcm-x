"""I1: an edit in a rotated chat must not duplicate the rest of the chat on restart."""

from collections import Counter

import pytest

from tests.invariants.test_issue_2781_placeholder_walk import (
    _bindings, _covered, _frontier, _msg, _open, _pass, _rows, summaries as summaries,
)
from tests.invariants.test_issue_3299_empty_child_carry import (
    CHILD, PARENT, _append, _bytes, _carry, _compress, _edit, _empty_child, _reachability, _start, _turn,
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


def test_hidden_copy_has_no_binding_and_stays_out_of_the_next_summary(tmp_path, monkeypatch, summaries):
    from hermes_lcm.engine import _summary_part_text
    from tests.test_issue_581_582_store_complete_survival import _stage

    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "on")
    with _open(tmp_path / "store") as engine:
        answer = _msg("original-answer")
        start = [_msg("opening", "user"), answer]
        later = [m for i in range(6) for m in (_msg(f"next-{i}", "user"), _msg(f"new-answer-{i}"))]
        engine.ingest([*start, dict(answer), *later])
        original, copy = _rows(engine)[1:3]
        assert _bytes(original) == _bytes(copy) == _bytes(answer)
        _stage(engine, 0, [1, 2])
        engine._last_compacted_store_id = 2
        engine._config.leaf_chunk_tokens = 250
        header = {"role": "user", "content": _summary_part_text(engine._dag.get_node(1))}
        _pass(engine, [header, *later])
        assert summaries and _frontier(engine) > copy["store_id"]
        assert all("original-answer" not in text for text in summaries)
        assert copy["store_id"] not in _covered(engine)
        assert _bindings(engine, [answer])["original-answer"] == [(original["store_id"], "canonical")]


def test_restart_after_undoing_an_edit_reuses_the_childs_original_text(tmp_path, monkeypatch):
    with _empty_child(tmp_path, monkeypatch, restart=True) as (engine, child):
        original = child[5]
        _edit(child, 5, _carry(engine, CHILD))
        _append(engine, child, [{"role": "assistant", "content": "reply to T16"}])
    child[5] = original
    engine = _start(tmp_path, CHILD, 6)
    try:
        _append(engine, child, _turn(17))
        before = engine._store.get_session_messages(CHILD)
        assert _bytes(original) in map(_bytes, before)
    finally:
        engine.shutdown()
    engine = _start(tmp_path, CHILD, 6)
    try:
        # A second edit earlier in the carry makes the restart walk past the restored A again.
        _edit(child, 2, _carry(engine, CHILD))
        _append(engine, child, _turn(18))
        after = engine._store.get_session_messages(CHILD)
        assert after[:len(before)] == before
        assert list(map(_bytes, after[len(before):])) == list(map(_bytes, [child[2], *_turn(18)]))
        assert engine._host_uid_resolve([original])[0]["session_id"] == CHILD
    finally:
        engine.shutdown()


@pytest.mark.parametrize("joined", [False, True])
def test_resumed_parent_matches_reordered_messages_after_child_copies(tmp_path, monkeypatch, joined):
    with _empty_child(tmp_path, monkeypatch, restart=True) as (engine, child):
        edited, replay = child[5], child[6:10]
        _edit(child, 5, _carry(engine, CHILD))
        _append(engine, child, [{"role": "assistant", "content": "reply to T16"}])
        assert set(map(_bytes, replay)) <= set(map(_bytes, _rows(engine)))
    engine = _start(tmp_path, PARENT, 4)
    try:
        # The parent kept its list after publishing a summary. Rebuild the same host IDs as _append.
        parent = [dict(role=row["role"], content=row["content"], message_uid=f"u-{i:04d}-{PARENT}")
                  for i, row in enumerate(_rows(engine))]
        _compress(engine, parent)
        # The edited row alone already had a child binding on main. Leave it out to isolate the copied suffix.
        omitted = _rows(engine)[parent.index(edited)]["store_id"]
        parent.remove(edited)
        at, other = parent.index(replay[1]), parent.index(replay[3] if joined else replay[2])
        parent[at], parent[other] = parent[other], parent[at]
        if joined:
            left, right = [row for row in replay if row["role"] == "user"]
            omitted_part = next(row["store_id"] for row in _rows(engine) if _bytes(row) == _bytes(right))
            combined = dict(left, content=left["content"] + "\n\n" + right["content"],
                            _absorbed_message_uids=[right["message_uid"]])
            parent[parent.index(left)] = combined
            parent.remove(right)
            replay = [combined]
        drops, ids, _, _ = engine._committed_replay_drops(parent, 0)
        covered = set(_covered(engine))
        assert {ids[id(parent[i])] for i in drops} == covered - {omitted} - ({omitted_part} if joined else set())
        assert all(parent.index(message) in drops for message in replay)
    finally:
        engine.shutdown()


def test_repeated_child_copy_binds_once_even_when_the_parent_matches_first(tmp_path, monkeypatch):
    with _empty_child(tmp_path, monkeypatch, restart=True) as (engine, child):
        _edit(child, 5, _carry(engine, CHILD))
        answer = child[7]
        engine.ingest([*child, dict(answer)])
        copies = [row["store_id"] for row in _rows(engine) if _bytes(row) == _bytes(answer)]
        assert len(copies) == 2
        bound = _bindings(engine, [answer])[answer["message_uid"]]
        assert [sid for sid, kind in bound if kind == "version"] == copies[:1]
