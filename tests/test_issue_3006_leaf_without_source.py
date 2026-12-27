"""#3006: a summary that would cover no stored message counts as empty.

The walk over the chosen messages can end at a message that is still shown further back, or be cut at a gap.
Messages without a stored row above the frontier (already summarised ones, a merged reply) stay in either way.
When only such messages were left, the pass paid for a summary that it could not save ("selected leaf chunk
lacks raw store lineage") on every turn, and the ways out for an empty leaf (#1162, #1998) never started."""

import sqlite3
import time
from contextlib import contextmanager
from copy import deepcopy

import pytest

from hermes_lcm import engine as engine_module, escalation, host_uid_emit, store_complete
from hermes_lcm.tokens import count_messages_tokens
from tests.invariants.test_issue_2815_uid_restart import _open
from tests.test_host_uid_shadow import _state_db
from tests.test_issue_1162_retained_escape import _engine, _rows, lines as _shared_lines, summaries as _shared_summaries
from tests.test_issue_1998_contiguity_prefix import _call, _res

lines = _shared_lines
summaries = _shared_summaries
LACKS = "lacks raw store lineage"
ESCALATION = engine_module.summarize_with_escalation


def _user(text, ts):
    return {"role": "user", "content": text, "timestamp": ts}


@pytest.mark.parametrize("front", ["nothing", "covered", "stored", "covered-stored", "stored-covered"])
@pytest.mark.parametrize("route", ["shown", "gap"])
def test_messages_without_a_stored_row_are_no_leaf(tmp_path, summaries, lines, monkeypatch, route, front):
    """``covered``: a message that a summary already covers stands in front. ``nothing`` is the control without it.
    ``stored``: a message with a stored row stands in front, and the leaf ends behind it, as before. The summary reads
    every message in front, because the list loses all of them."""
    engine = _engine(tmp_path, False)
    engine.context_length = 1_048_576
    old = [] if front == "nothing" else [
        _user({"stored": "first question", "covered": "already summarised"}[kind], 0.5 + i / 10) for i, kind in enumerate(front.split("-"))]
    stored = [message for message in old if message["content"] == "first question"]
    try:
        if route == "shown":  # the first stored message is shown again behind the chosen ones
            reply, question, later = {"role": "assistant", "content": "first reply", "timestamp": 1.0}, _user("q", 2.0), _user("z", 3.0)
            engine.ingest([*stored, reply, question, later])
            first, *ids = [0] * (not stored) + [int(row["store_id"]) for row in _rows(engine)]
            chunk = [*old, question]
            view, mapping, claims = [*chunk, reply, later], {id(question): ids[1], id(later): ids[2]}, {}
            behind = [reply, question]
        else:  # the host shows the newest chosen message before the call it follows in the store
            monkeypatch.setattr(store_complete, "_SCAN_LIMIT", 4 + len(stored))  # every row but the question
            call, result, question = _call("call_1", 1.0), _res("call_1", "ok", 2.0), _user("next", 5.0)
            engine.ingest([*stored, call, result, _call("call_2", 3.0), _res("call_2", "output " * 40, 4.0), question])
            first, *ids = [0] * (not stored) + [int(row["store_id"]) for row in _rows(engine)]
            chunk = [*old, question, call, result]
            view, mapping, claims = chunk, {id(question): ids[-1]}, {id(call): [ids[0]], id(result): [ids[1]]}
            behind = [call, result]
        mapping.update((id(message), first) for message in stored)
        room = 3 if route == "shown" else 8 if stored else 1  # for the shown message, or for the rows behind the gap
        budget = count_messages_tokens(chunk) * room
        out = engine._store_complete_input(chunk, claims, mapping, view, chunk, 0, [], budget, allow_retained_escape=True)
        covered = sorted(sid for message, sids in out or () for sid in [*sids, *([mapping[id(message)]] if id(message) in mapping else [])])
        expected = [first] if stored else ids[:2]  # the shown reply and the question; the call and its result
        assert covered == expected, (out, engine._store_complete_empty_reason)
        assert [(row["role"], row["content"], row.get("tool_call_id")) for row, _ in out] == [
            (row["role"], row["content"], row.get("tool_call_id")) for row in (*old, *(behind if not stored else ()))]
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


@contextmanager
def _untaken_summary(tmp_path, monkeypatch, *, uid=True, end="restart", changed="cleared-result"):
    """A pass saves a summary, but the host keeps its old list and changes one message that the summary covers."""
    monkeypatch.delenv("LCM_HOST_MESSAGE_UID", raising=False)
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", True)
    calls, engines = [], []

    def summarize(**kwargs):
        calls.append(kwargs["text"])
        return f"Earlier turns {len(calls)}.\nExpand for details about: turns", 1

    monkeypatch.setattr(engine_module, "summarize_with_escalation", summarize)
    _state_db(tmp_path, [("S", None, None)])

    def opened():
        engine = _open(tmp_path, fresh_tail_count=8, leaf_chunk_tokens=700, survival_fit=False, embeddings_enabled=False,
                       temporal_rollups_enabled=False, dynamic_leaf_chunk_enabled=False)
        engine.threshold_tokens = 3000
        engines.append(engine)
        return engine

    engine = opened()
    try:
        view = [row for i in range(8) for row in _turn(i, uid)]
        engine.ingest(deepcopy(view))
        engine.compress(deepcopy(view), current_tokens=count_messages_tokens(view) + 600, force=True)
        assert len(calls) == 1 and 0 < engine._store_complete_frontier() < len(view)
        if end == "restart":
            engines.pop().shutdown()
            engine = opened()
        else:
            engine.record_rejected_compaction()
            engine.note_turn_complete()
        kind = "tool" if changed == "cleared-result" else "assistant"
        row = next(row for row in view if row["role"] == kind and not row.get("tool_calls"))
        row["content"] = f"[cleared] {row['tool_call_id']}" if kind == "tool" else row["content"] + "\nand more"
        yield engine, view, calls, opened
    finally:
        for engine in reversed(engines):
            engine.shutdown()


def _next_pass(engine, view):
    engine.ingest(deepcopy(view))
    engine._no_progress_hold = None
    result = engine.compress(view, current_tokens=max(3001, count_messages_tokens(view) + 600))
    engine.note_turn_complete()
    return result


@pytest.mark.parametrize("uid", [True, False], ids=["ids", "no-ids"])
@pytest.mark.parametrize("end", ["restart", "refused"])
@pytest.mark.parametrize("changed", ["cleared-result", "longer-reply"])
def test_chat_goes_on_after_a_list_the_host_never_took(tmp_path, monkeypatch, uid, end, changed):
    with _untaken_summary(tmp_path, monkeypatch, uid=uid, end=end, changed=changed) as (engine, view, calls, _):
        for i in range(8, 12):
            nodes, paid = len(engine._dag.get_session_nodes("S")), len(calls)
            view = _next_pass(engine, [*view, *_turn(i, uid)])
            assert LACKS not in (engine._last_compression_noop_reason or ""), i
            assert len(calls) - paid == len(engine._dag.get_session_nodes("S")) - nodes, "a paid summary was not saved"
        assert len(view) < 30
        under = [sid for node in engine._dag.get_session_nodes("S") if node.source_type == "messages" for sid in node.source_ids]
        assert len(under) == len(set(under))
        answered = {row["tool_call_id"] for row in view if row["role"] == "tool"}
        assert answered == {call["id"] for row in view for call in row.get("tool_calls") or ()}


def _summary_fails(engine, opened, monkeypatch, calls, failure):
    stand_in, monotonic, gone = engine_module.summarize_with_escalation, time.monotonic, [0.0]

    def no_answer(prompt, *args, **kwargs):
        calls.append(prompt)
        gone[0] += 10_000 if failure == "model-hangs" else 0
        raise (TimeoutError if failure == "model-hangs" else ConnectionError)("no answer from the model")

    def taken_over(**kwargs):  # the rows pass to another window while this one waits for the model
        opened().on_session_start("S", platform="telegram", context_length=200_000, conversation_id="window-2")
        with sqlite3.connect(engine._config.database_path) as db:
            assert db.execute("UPDATE messages SET conversation_id = 'window-2' WHERE store_id > ?",
                              (engine._store_complete_frontier(),)).rowcount
        return stand_in(**kwargs)

    def locked(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    engine._config.l3_truncate_tokens = 1
    if failure == "other-window":
        monkeypatch.setattr(engine_module, "summarize_with_escalation", taken_over)
    elif failure == "locked":
        monkeypatch.setattr(engine, "_publish_leaf_node", locked)
    else:
        monkeypatch.setattr(engine_module, "summarize_with_escalation", ESCALATION)
        monkeypatch.setattr(escalation, "_invoke_summary_llm", no_answer)
        monkeypatch.setattr(time, "monotonic", lambda: monotonic() + gone[0])
        breaker = engine._summary_circuit_breaker
        for _ in range(breaker.failure_threshold if failure == "call-refused" else 0):
            breaker.record_failure(engine._config.summary_model)


@pytest.mark.parametrize("failure", ["model-hangs", "locked", "other-window", "model-down", "call-refused"])
def test_the_saved_summary_is_shown_when_the_next_one_fails(tmp_path, monkeypatch, failure):
    """#1162: the messages that the saved summary covers leave the list, though the changed one between them was stored late.
    That one stays with its call, and so does every message without a summary."""
    with _untaken_summary(tmp_path, monkeypatch) as (engine, view, calls, opened):
        engine._config.survival_fit = True  # the default; without it the shortened text is saved when the model is down
        view = [*view, *(row for i in range(8, 11) for row in _turn(i, True))]
        nodes = engine._dag.get_session_nodes("S")
        engine.ingest(deepcopy(view))
        _summary_fails(engine, opened, monkeypatch, calls, failure)
        result = _next_pass(engine, view)
        assert [node.node_id for node in engine._dag.get_session_nodes("S")] == [node.node_id for node in nodes]
        assert "Earlier turns 1." in result[0]["content"] and len(result) < len(view) - 20
        shown = [row["content"] for row in result]
        assert any(content.startswith("[cleared]") for content in shown)
        covered = {row["content"] for row in _rows(engine) if row["store_id"] in nodes[0].source_ids}
        assert {row["content"] for row in view} - set(shown) <= covered
        answered = {row["tool_call_id"] for row in result if row["role"] == "tool"}
        assert answered == {call["id"] for row in result for call in row.get("tool_calls") or ()}


@pytest.mark.parametrize("fit", [True, False], ids=["default", "no-survival-fit"])
@pytest.mark.parametrize("failure", ["model-hangs", "locked", "other-window", "model-down", "call-refused"])
@pytest.mark.usefixtures("no_look_past_late_messages")
def test_the_list_changes_only_with_a_saved_summary(tmp_path, monkeypatch, failure, fit):
    """The leaf takes in the messages that are still shown, and then its summary fails: the list comes back as sent.
    Without the survival fit, a pass whose model is down or whose call is refused saves the shortened text instead."""
    with _untaken_summary(tmp_path, monkeypatch) as (engine, view, calls, opened):
        engine._config.survival_fit = fit
        view = [*view, *_turn(8, True)]
        sent, before, paid = deepcopy(view), {node.node_id for node in engine._dag.get_session_nodes("S")}, len(calls)
        engine.ingest(deepcopy(view))
        _summary_fails(engine, opened, monkeypatch, calls, failure)
        result = _next_pass(engine, view)
        assert engine._store_complete_escaped, "the leaf did not take in a message that is still shown"
        assert len(calls) - paid == (0 if failure == "call-refused" else 2 if failure == "model-down" else 1)
        new = [node for node in engine._dag.get_session_nodes("S") if node.node_id not in before]
        if failure in ("model-down", "call-refused") and not fit:
            assert engine._last_compression_status == "compacted" and len(new) == 1 and len(new[0].source_ids) > 4
            covered = {row["content"] for row in _rows(engine) if row["store_id"] <= engine._store_complete_frontier()}
            changed = next(row["content"] for row in sent if row["content"].startswith("[cleared]"))
            assert {row["content"] for row in sent} - {row["content"] for row in result} - covered <= {changed}
        else:
            assert engine._last_compression_status == ("error" if failure in ("locked", "other-window") else "noop"), engine._last_compression_status
            assert engine._last_compression_failure_reason == {"other-window": "session_owned_by_other_window",
                                                               "locked": "sqlite_publication_locked"}.get(failure, "")
            assert not new and not engine._retained_escape_memo()
            assert result == sent
