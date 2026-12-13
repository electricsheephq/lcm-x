"""#3006: a summary that would cover no stored message counts as empty.

The walk over the chosen messages can end at a message that is still shown further back, or be cut at a gap.
Messages without a stored row above the frontier (already summarised ones, a merged reply) stay in either way.
When only such messages were left, the pass paid for a summary that it could not save ("selected leaf chunk
lacks raw store lineage") on every turn, and the ways out for an empty leaf (#1162, #1998) never started."""

from copy import deepcopy

import pytest

from hermes_lcm import engine as engine_module, host_uid_emit, store_complete
from hermes_lcm.tokens import count_messages_tokens
from tests.invariants.test_issue_2815_uid_restart import _open
from tests.test_host_uid_shadow import _state_db
from tests.test_issue_1162_retained_escape import _engine, _rows, lines as _shared_lines, summaries as _shared_summaries
from tests.test_issue_1998_contiguity_prefix import _call, _res

lines = _shared_lines
summaries = _shared_summaries
LACKS = "lacks raw store lineage"


def _user(text, ts):
    return {"role": "user", "content": text, "timestamp": ts}


@pytest.mark.parametrize("front", ["covered", "nothing"])
@pytest.mark.parametrize("route", ["shown", "gap"])
def test_messages_without_a_stored_row_are_no_leaf(tmp_path, summaries, lines, monkeypatch, route, front):
    """``covered``: a message that a summary already covers stands in front. ``nothing`` is the control without it."""
    engine = _engine(tmp_path, False)
    engine.context_length = 1_048_576
    old = [_user("already summarised", 0.5)] if front == "covered" else []
    try:
        if route == "shown":  # the first stored message is shown again behind the chosen ones
            reply, question, later = {"role": "assistant", "content": "first reply", "timestamp": 1.0}, _user("q", 2.0), _user("z", 3.0)
            engine.ingest([reply, question, later])
            ids = [int(row["store_id"]) for row in _rows(engine)]
            chunk = [*old, question]
            view, mapping, claims = [*chunk, reply, later], {id(question): ids[1], id(later): ids[2]}, {}
        else:  # the host shows the newest chosen message before the call it follows in the store
            monkeypatch.setattr(store_complete, "_SCAN_LIMIT", 4)
            call, result, question = _call("call_1", 1.0), _res("call_1", "ok", 2.0), _user("next", 5.0)
            engine.ingest([call, result, _call("call_2", 3.0), _res("call_2", "output " * 40, 4.0), question])
            ids = [int(row["store_id"]) for row in _rows(engine)]
            chunk = [*old, question, call, result]
            view, mapping, claims = chunk, {id(question): ids[-1]}, {id(call): [ids[0]], id(result): [ids[1]]}
        out = engine._store_complete_input(chunk, claims, mapping, view, chunk, 0, [], count_messages_tokens(chunk),
                                           allow_retained_escape=True)
        covered = sorted(sid for message, sids in out or () for sid in [*sids, *([mapping[id(message)]] if id(message) in mapping else [])])
        assert covered and covered == ids[:len(covered)], (out, engine._store_complete_empty_reason)
    finally:
        engine.shutdown()


def _turn(i, uid):
    rows = [{"role": "user", "content": f"ask-{i}. " + "question words " * 10},
            {"role": "assistant", "content": f"looking-{i}.", "tool_calls": [
                {"id": f"c{i}-{j}", "type": "function", "function": {"name": "look", "arguments": "{}"}} for j in (0, 1)]},
            *({"role": "tool", "tool_call_id": f"c{i}-{j}", "content": f"result c{i}-{j}. " + "output data " * 60} for j in (0, 1)),
            {"role": "assistant", "content": f"reply-{i}. " + "answer words " * 10}]
    return [{**row, "timestamp": 1_790_000_000 + 10 * i + n, **({"message_uid": f"u{i}-{n}"} if uid else {})}
            for n, row in enumerate(rows)]


@pytest.mark.parametrize("uid", [True, False], ids=["ids", "no-ids"])
@pytest.mark.parametrize("end", ["restart", "refused"])
@pytest.mark.parametrize("changed", ["cleared-result", "longer-reply"])
def test_chat_goes_on_after_a_list_the_host_never_took(tmp_path, monkeypatch, uid, end, changed):
    """A pass saves a summary, but the host keeps its old list and changes one message that the summary covers."""
    monkeypatch.delenv("LCM_HOST_MESSAGE_UID", raising=False)
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", True)
    calls = []

    def summarize(**kwargs):
        calls.append(kwargs["text"])
        return f"Earlier turns {len(calls)}.\nExpand for details about: turns", 1

    monkeypatch.setattr(engine_module, "summarize_with_escalation", summarize)
    _state_db(tmp_path, [("S", None, None)])

    def opened():
        engine = _open(tmp_path, fresh_tail_count=8, leaf_chunk_tokens=700, survival_fit=False, embeddings_enabled=False,
                       temporal_rollups_enabled=False, dynamic_leaf_chunk_enabled=False)
        engine.threshold_tokens = 3000
        return engine

    engine = opened()
    try:
        view = [row for i in range(8) for row in _turn(i, uid)]
        engine.ingest(deepcopy(view))
        engine.compress(deepcopy(view), current_tokens=count_messages_tokens(view) + 600, force=True)
        assert len(calls) == 1 and 0 < engine._store_complete_frontier() < len(view)
        if end == "restart":
            engine.shutdown()
            engine = opened()
        else:
            engine.record_rejected_compaction()
            engine.note_turn_complete()
        kind = "tool" if changed == "cleared-result" else "assistant"
        row = next(row for row in view if row["role"] == kind and not row.get("tool_calls"))
        row["content"] = f"[cleared] {row['tool_call_id']}" if kind == "tool" else row["content"] + "\nand more"
        for i in range(8, 12):
            view = [*view, *_turn(i, uid)]
            engine.ingest(deepcopy(view))
            engine._no_progress_hold = None
            nodes, paid = len(engine._dag.get_session_nodes("S")), len(calls)
            view = engine.compress(deepcopy(view), current_tokens=max(3001, count_messages_tokens(view) + 600))
            engine.note_turn_complete()
            assert LACKS not in (engine._last_compression_noop_reason or ""), i
            assert len(calls) - paid == len(engine._dag.get_session_nodes("S")) - nodes, "a paid summary was not saved"
        assert len(view) < 30
        under = [sid for node in engine._dag.get_session_nodes("S") if node.source_type == "messages" for sid in node.source_ids]
        assert len(under) == len(set(under))
        answered = {row["tool_call_id"] for row in view if row["role"] == "tool"}
        assert answered == {call["id"] for row in view for call in row.get("tool_calls") or ()}
    finally:
        engine.shutdown()
