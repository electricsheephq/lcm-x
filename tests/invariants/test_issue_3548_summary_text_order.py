"""#3548. The text behind our own summary does not take a stored message that lies behind the messages that follow it."""

from copy import deepcopy

import pytest

import hermes_lcm.store_complete as store_complete
from hermes_lcm.engine import _summary_part_text
from hermes_lcm.tokens import count_messages_tokens
from tests.invariants.test_issue_2815_uid_restart import _open
from tests.test_host_uid_shadow import _state_db
from tests.test_issue_581_582_store_complete_survival import (
    _covered,
    _rows,
    _stage,
    summaries,  # noqa: F401
)

pytestmark = pytest.mark.issue(3548)
TEXT = "[Recent Summary (d0, node 99)]\n" + "an older summary that was not recognised " * 12


def _turns(first, count, words=60):
    return [{"role": role, "content": f"{role} {i} " + f"{role[0]}{i} " * words, "timestamp": 1000.0 + 2 * i + j,
             "message_uid": f"{role[0]}{i}"}
            for i in range(first, first + count) for j, role in enumerate(("user", "assistant"))]


def _late_row(engine, text):
    """The text as a user message at the end of the store, without a host id: what a chat holds whose head was stored again."""
    conn = engine._store.connection
    columns = [r[1] for r in conn.execute("PRAGMA table_info(messages)") if r[1] != "store_id"]
    last = conn.execute(f"SELECT {','.join(columns)} FROM messages ORDER BY store_id DESC LIMIT 1").fetchone()
    row = dict(zip(columns, last), role="user", content=text, tool_calls=None, tool_call_id=None)
    row.update({key: 9000.0 for key in ("timestamp", "observed_at", "host_timestamp") if key in row})
    store_id = conn.execute(f"INSERT INTO messages ({','.join(columns)}) VALUES ({','.join('?' * len(columns))})",
                            [row[key] for key in columns]).lastrowid
    conn.commit()
    return store_id


def _chat(tmp_path, *, turns=20, words=60, chunk=600, between=(), late=True):
    """Two covered turns, then our summary with TEXT behind it in one message, then the turns that still wait."""
    _state_db(tmp_path, [("S", None, None)])
    engine = _open(tmp_path, fresh_tail_count=4, leaf_chunk_tokens=chunk, survival_fit=False,
                   dynamic_leaf_chunk_enabled=False, dynamic_leaf_chunk_max=chunk, temporal_rollups_enabled=False)
    waiting = _turns(2, turns, words)
    engine.ingest(deepcopy([*_turns(0, 2), *between, *waiting]))
    covered = [row["store_id"] for row in _rows(engine)][:4]
    _stage(engine, 0, covered)
    engine._last_compacted_store_id = covered[-1]
    store_id = _late_row(engine, TEXT) if late else None
    head = {"role": "user", "content": _summary_part_text(engine._summary_frontier_nodes()[0]) + "\n\n" + TEXT,
            "message_uid": "head"}
    return engine, head, waiting, store_id


@pytest.mark.parametrize("mode", ["shadow", "on", "off"])
@pytest.mark.parametrize("form", ["out-of-reach", "hidden-between", "more-than-one-summary"])
def test_chat_goes_on_compacting(tmp_path, monkeypatch, summaries, mode, form):  # noqa: F811
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    monkeypatch.setattr(store_complete, "_SCAN_LIMIT", {"out-of-reach": 2, "hidden-between": 8}.get(form, 2000))
    size = dict(turns=60, words=1500, chunk=6000) if form == "more-than-one-summary" else {}
    engine, head, waiting, late = _chat(tmp_path, **size)
    try:
        hidden = range(3, 7) if form == "hidden-between" else ()
        view = [head, *(deepcopy(m) for i, m in enumerate(waiting) if i not in hidden)]
        for _ in range(3):
            before = _covered(engine)
            result = engine.compress(view, current_tokens=count_messages_tokens(view))
            after = _covered(engine)
            assert len(after) > len(before) and len(after) == len(set(after))
            assert sorted(after) == list(range(1, len(after) + 1))  # in order, nothing left out
            assert late not in after  # it waits for the pass that gets there
            assert len(result) <= len(view)
            view = result
        assert [m["content"] for m in view[-4:]] == [m["content"] for m in waiting[-4:]]
    finally:
        engine.shutdown()


@pytest.mark.parametrize("mode", ["shadow", "on", "off"])
def test_text_keeps_the_row_that_stands_before_the_later_messages(tmp_path, monkeypatch, mode):
    """Its row is not the next one (the list does not show the message before it), but it is in order: nothing changes."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    unseen = {"role": "assistant", "content": "a reply that the list does not show", "timestamp": 1003.5, "message_uid": "x"}
    own = {"role": "user", "content": TEXT, "timestamp": 1003.6, "message_uid": "own"}
    engine, head, waiting, late = _chat(tmp_path, between=(unseen, own))
    try:
        view = [head, *deepcopy(waiting)]
        stored = {row["content"]: row["store_id"] for row in reversed(_rows(engine))}  # the first of two equal rows
        mapped = engine._get_store_id_map_for_messages(view)
        assert mapped[id(view[0])] == stored[TEXT] == 6 < late
        assert [mapped.get(id(m)) for m in view[1:]] == [stored[m["content"]] for m in waiting]
    finally:
        engine.shutdown()


@pytest.mark.parametrize("mode", ["shadow", "on", "off"])
def test_text_takes_its_only_row_when_no_later_message_is_stored_before_it(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    engine, head, _waiting, late = _chat(tmp_path)
    try:
        view = [head, {"role": "assistant", "content": "a reply that is not stored yet", "timestamp": 9001.0, "message_uid": "n"}]
        mapped = engine._get_store_id_map_for_messages(view)
        assert mapped.get(id(view[0])) == late and id(view[1]) not in mapped
    finally:
        engine.shutdown()
