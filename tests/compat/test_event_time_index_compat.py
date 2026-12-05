"""The optional message expression index survives a previous-GA write."""

import json

import pytest

from tests.compat.helpers import PREVIOUS_GA, open_engine, run_old

OLD_APPEND = r'''
store = store_mod.MessageStore(db)
try:
    before = store.get_session_messages("S")
    assert [row["content"] for row in before] == json.loads(data)
    store.append("S", {"role": "assistant", "content": "older reader wrote this", "timestamp": 1_577_836_800.0})
    assert store.connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    print(json.dumps(store.get_session_messages("S")))
finally:
    store.close()
'''


@pytest.mark.parametrize("direction", ("forward", "rollback"))
def test_event_time_index_compat(tmp_path, old_tree, host_root, direction):
    from hermes_lcm import store

    older_event, candidate_event = 1_577_836_800.0, 1_577_836_860.0
    old = old_tree(PREVIOUS_GA)
    if direction == "forward":
        run_old(old, tmp_path, host_root, OLD_APPEND, data="[]")
    engine = open_engine(tmp_path)
    try:
        messages = engine._store
        messages.append("S", {"role": "user", "content": "candidate wrote this", "timestamp": candidate_event})
        before = messages.get_session_messages("S")
        assert store.ensure_event_time_index(messages.connection) == "built"
        assert messages.get_session_messages("S") == before
        assert messages.count_session_load_messages("S", time_from=candidate_event, time_to=candidate_event) == 1
    finally:
        engine.shutdown()

    after = before
    if direction == "rollback":
        after = run_old(old, tmp_path, host_root, OLD_APPEND, data=json.dumps([r["content"] for r in before]))
        assert [row["content"] for row in after] == ["candidate wrote this", "older reader wrote this"]

    engine = open_engine(tmp_path)
    try:
        messages = engine._store
        assert messages.get_session_messages("S") == after
        assert messages.count_session_load_messages("S", time_from=older_event, time_to=candidate_event) == len(after)
        assert store.ensure_event_time_index(messages.connection) == "present"
    finally:
        engine.shutdown()
