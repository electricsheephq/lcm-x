"""#2938 rollback cell (T1-750 item 2): the v0.31.1 base reads and keeps compacting a store this change wrote.

The candidate writes the s1117 shape through a takeover: window-binding records, an `adopted_frontier:` key, the
session-id binding retired and three gateway leaves. The base tree then reopens it in a subprocess. No row is lost or
stored twice, the integrity check passes, and the gateway keeps compacting from the frontier the candidate left.
"""

import json

import pytest

from tests.compat.helpers import run_old
from tests.invariants.test_issue_2938_port_cells import G, S, SETTINGS, _seed, turns

pytestmark = pytest.mark.issue(2938)
# The v0.31.1 base: the v0.31.1-rc1 tag (T1-750 addendum 1 item 4); it moves to the v0.31.1 GA tag once that exists.
BASE = {"v0.31.1-base": "83574a82428ccda13c18b2d239cea7e4c7e29b32"}

OLD_RESUME = """
inputs = json.loads(data)
engine = LCMEngine(config=LCMConfig(database_path=db, **inputs["settings"]))
try:
    if inputs["conversation"] == inputs["session"]:
        engine.on_session_start(inputs["session"], platform="gui", conversation_id=inputs["session"],
                                context_length=200_000)
    else:
        engine.on_session_start(inputs["session"], platform="desktop", conversation_id=inputs["conversation"],
                                context_length=200_000)
    state = engine._lifecycle
    before = state.get_by_conversation(engine._conversation_id).current_frontier_store_id
    nodes_before = engine._dag.get_session_node_count(inputs["session"])
    view = inputs["view"]
    engine.ingest(view)
    engine.compress(view)
    status = engine.get_status()
    result = dict(status=engine.last_compression_status, reason=status.get("last_compression_failure_reason") or "",
                  bound=engine._conversation_id, frontier_before=before,
                  frontier_after=state.get_by_conversation(engine._conversation_id).current_frontier_store_id,
                  nodes_before=nodes_before, nodes_after=engine._dag.get_session_node_count(inputs["session"]),
                  rows=[list(row) for row in engine._store.connection.execute(
                      "SELECT store_id, session_id, role, content FROM messages ORDER BY store_id")],
                  integrity=[r[0] for r in engine._store.connection.execute("PRAGMA integrity_check")])
finally:
    engine.shutdown()
print(json.dumps(result))
"""


@pytest.fixture
def candidate_store(tmp_path, monkeypatch):
    from hermes_lcm import engine as engine_module
    from hermes_lcm.config import LCMConfig
    from hermes_lcm.engine import LCMEngine
    monkeypatch.setattr(engine_module, "summarize_with_escalation", lambda **_: ("Synthetic summary.", 1))
    engine = LCMEngine(config=LCMConfig(database_path=str(tmp_path / "lcm.db"), **SETTINGS))
    try:
        own = _seed(engine)
        session_view = list(engine.compress(list(own)))  # the session-id window's own host view at the bind
        engine.on_session_start(S, platform="desktop", conversation_id=G, context_length=200_000)
        view = own + turns("gw", 10, 50000)
        for p in range(3):
            engine.ingest(list(view))
            view = list(engine.compress(list(view))) + turns(f"gwnew{p}", 1, 90000 + 100 * p)
            assert engine.last_compression_status == "compacted"
        engine.ingest(list(view))  # the last new turn is stored before the store is handed over
        assert engine._store.read_metadata_json(f"adopted_frontier:{G}")["from"] == S
        rows = [list(row) for row in engine._store.connection.execute(
            "SELECT store_id, session_id, role, content FROM messages ORDER BY store_id")]
        frontier = engine._lifecycle.get_by_conversation(G).current_frontier_store_id
    finally:
        engine.shutdown()
    return dict(gateway=view, session_id=session_view), rows, frontier


@pytest.mark.parametrize("window", ["gateway", "session_id"])
def test_base_reopens_a_store_after_a_takeover(candidate_store, tmp_path, old_tree, host_root, window):
    views, before, frontier = candidate_store
    view = views[window]
    new_turns = [{"role": "assistant", "content": "Rollback reader's first reply."},
                 {"role": "user", "content": "Rollback reader's next request."}]
    conversation = G if window == "gateway" else S
    result = run_old(old_tree("v0.31.1-base", BASE), tmp_path, host_root, OLD_RESUME,
                     data=json.dumps(dict(settings=SETTINGS, session=S, conversation=conversation,
                                          view=view + new_turns)))
    assert result["integrity"] == ["ok"]
    assert result["rows"][:len(before)] == before  # nothing lost, moved or changed
    appended = [(sid, role, content) for _, sid, role, content in result["rows"][len(before):]]
    assert appended == [(S, row["role"], row["content"]) for row in new_turns], appended  # stored once
    if window == "gateway":
        # The base keeps compacting the gateway from the frontier the candidate's takeover and passes left.
        assert result["frontier_before"] == frontier
        assert result["status"] == "compacted" and result["nodes_after"] > result["nodes_before"], result
        assert result["frontier_after"] > frontier
    else:
        # A returning session-id window on the base: the gateway served within the grace window, so the base's
        # labelled refusal (or a publication) is acceptable; it never loses or copies a row (checked above).
        assert result["status"] in ("compacted", "error", "idle", "noop"), result
        if result["status"] == "error":
            assert result["reason"] == "session_owned_by_other_window", result
