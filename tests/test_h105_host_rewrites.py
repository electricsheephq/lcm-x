"""Hermes v1.0.x host rewrites against LCM-X output (floor report B4 items 1 and 13; test-only probes).

B4.1: the host's reply anchor restores every visible row of the latest reply, including a text row that carries
tool calls, plus its tool group. LCM-X's #1162 E logic and its test copy model only the last visible row.
B4.13: the host's pre-call repair drops stray tool results and prunes unanswered tool calls before it merges
consecutive user rows. A drop LCM-X did not foresee can merge a person's row into a row it stamped model-only.

Host code runs in a subprocess of the real Hermes (``LCM_REAL_HERMES_SRC``), as the #1201 probes do. Each check
prints one JSON record line (``B4.1 ...`` / ``B4.13 ...``) so ``-rA`` keeps the evidence on a green run."""

from __future__ import annotations

import copy
import json
import os

import pytest

import hermes_lcm.engine as lcm_engine
from hermes_lcm.tokens import count_messages_tokens
from tests.test_issue_1162_keep_reply import PAD, _engine, _Host, _host_keep_last_reply, _host_text
from tests.test_issue_1201_summary_model_only import _HOST_IMPORTS, _run_probe

pytestmark = pytest.mark.skipif(not os.environ.get("LCM_REAL_HERMES_SRC"), reason="no real Hermes source supplied")

_ANCHOR_PROBE = _HOST_IMPORTS + """
import logging
logs = []
handler = logging.Handler()
handler.emit = lambda record: logs.append(record.getMessage())
anchor_log = logging.getLogger("agent.conversation_compression_reply_anchor")
anchor_log.addHandler(handler)
anchor_log.setLevel(logging.INFO)
from agent.conversation_compression_reply_anchor import _ensure_compressed_keeps_last_assistant_reply
results = []
for original, compressed in json.load(sys.stdin):
    del logs[:]
    inserted = _ensure_compressed_keeps_last_assistant_reply(original, compressed, session_id="probe")
    results.append(dict(compressed=compressed, inserted=inserted, logs=list(logs)))
print(json.dumps(results, default=str))
"""
_REPAIR_PROBE = _HOST_IMPORTS + """
from session_rules.turns import _drop_stray_tool_results, _merge_consecutive_assistants, _prune_unanswered_tool_calls
results = []
for rows in json.load(sys.stdin):
    collapsed, _ = _merge_consecutive_assistants(copy.deepcopy(rows))
    kept, stray = _drop_stray_tool_results(collapsed)
    _, pruned = _prune_unanswered_tool_calls(kept)
    merged, repairs = host_repair(rows)
    results.append(dict(stray=stray, pruned=pruned, merged=merged, repairs=repairs))
print(json.dumps(results, default=str))
"""
_HUMAN = "HUMAN-TEXT: the person's own request"


@pytest.fixture(autouse=True)
def _summaries(monkeypatch):
    monkeypatch.setattr(lcm_engine, "summarize_with_escalation",
                        lambda **_kw: ("Earlier turns.\nExpand for details about: turns", 1))


def _record(tag, **fields):
    print(f"{tag} " + json.dumps(fields, sort_keys=True, default=str))


def _count(engine, pred) -> int:
    return sum(1 for row in engine._store.get_session_messages("S", limit=100_000) if pred(row))


def _multi_row_reply(host):
    """Three older turns, then [U, A1(text + tool_call), tool, A2(text)]: the newest reply spans four rows."""
    view = [m for i in range(1, 4) for m in (host.user(f"[T{i}] ask"), host.reply(f"reply to T{i}"))]
    a1 = host._stamp({"role": "assistant", "content": "A1 looking it up" + PAD, "tool_calls": [
        {"id": "call_9", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]})
    return view + [host.user("[U] ask"), a1, host.result(9), host.reply("A2 final answer")]


def _is_a1(row) -> bool:
    return str(row.get("content") or "").startswith("A1 looking it up")


def _is_tool(row) -> bool:
    return row.get("role") == "tool" and row.get("tool_call_id") == "call_9"


@pytest.mark.parametrize("uid", [True, False], ids=["uid", "no-uid"])
def test_b4_1_multi_row_reply_anchor(tmp_path, uid):
    cap = 500  # binding: uncapped, the same fresh tail keeps U, A1 and the tool row (813 tokens)
    engine, host = _engine(tmp_path, fresh_tail_count=4, max_assembly_tokens=cap), _Host(uid)
    try:
        view = _multi_row_reply(host)
        engine.ingest(view)
        engine.note_turn_complete()
        out = list(engine.compress(view, current_tokens=count_messages_tokens(view)))
        assert not any(_is_a1(m) or _is_tool(m) for m in out), "precondition: LCM-X must fold A1 and the tool row"
        assert any(_host_text(m).startswith("A2 final answer") for m in out)
        before = (_count(engine, _is_a1), _count(engine, _is_tool))
        [probe] = _run_probe(_ANCHOR_PROBE, [[view, out]], tmp_path)
        restored, inserted = probe["compressed"], probe["inserted"] or []
        # (d) the #1162 test copy on the same input
        copy_inserted = _host_keep_last_reply(copy.deepcopy(view), copy.deepcopy(out))
        # (c) the next turn ingests the rows exactly as the host returned them
        next_view = restored + [host.user("[N] next ask"), host.reply("reply to N")]
        engine.ingest(next_view)
        engine.note_turn_complete()
        after = (_count(engine, _is_a1), _count(engine, _is_tool))
        _record("B4.1", uid=uid, a_restored_raw=[_is_a1(inserted[0]) if inserted else False,
                                                 any(_is_tool(m) for m in inserted)],
                host_logs=probe["logs"], roles_out="".join(m["role"][0] for m in out),
                roles_restored="".join(m["role"][0] for m in restored),
                b_tokens=dict(cap=cap, lcmx_out=count_messages_tokens(out), restored=count_messages_tokens(restored)),
                c_stored_a1_tool_before=before, c_stored_a1_tool_after=after,
                c_reconciliation=engine._last_ingest_reconciliation,
                d_copy_inserted=None if copy_inserted is None else _host_text(copy_inserted)[:20],
                d_host_inserted=[m["role"] for m in inserted])
    finally:
        engine.shutdown()
    assert before == (1, 1)
    assert after == (1, 1), f"A1/tool stored rows before {before}, after next ingest {after}"


def test_b4_1_copy_matches_host_on_single_row_reply(tmp_path):
    """(d) control: on a single-row reply the #1162 copy and the host insert the same row at the same slot."""
    original = [{"role": "user", "content": "U1" + PAD}, {"role": "assistant", "content": "R1" + PAD},
                {"role": "user", "content": "U2" + PAD}, {"role": "assistant", "content": "R2 final"}]
    compressed = [{"role": "user", "content": "[Recent Summary (d0, node 1)]\nEarlier."}, original[2]]
    [probe] = _run_probe(_ANCHOR_PROBE, [[original, copy.deepcopy(compressed)]], tmp_path)
    mine = copy.deepcopy(compressed)
    inserted = _host_keep_last_reply(original, mine)
    _record("B4.1-d-single", host=[_host_text(m) for m in probe["compressed"]], copy=[_host_text(m) for m in mine])
    assert inserted is not None and [_host_text(m) for m in probe["compressed"]] == [_host_text(m) for m in mine]


def _call(**ids):
    return {**ids, "type": "function", "function": {"name": "read_file", "arguments": "{}"}}


def _asst(*calls, content=""):
    return {"role": "assistant", "content": content, **({"tool_calls": list(calls)} if calls else {})}


def _tool(call_id, content="result"):
    return {"role": "tool", "tool_call_id": call_id, "content": content}


# Rows placed between a generated user row LCM-X stamps model-only and a person's row.
_SHAPES = {
    "stray-result": lambda: [_tool("call_x")],
    "displaced-result": lambda: [_asst(_call(id="call_1")), _asst(content="interim"), _tool("call_1")],
    "unanswered-call": lambda: [_asst(_call(id="call_1"))],
    "fc-id-and-call-id": lambda: [_asst(_call(id="fc_1", call_id="call_1")), _tool("call_1")],
    "composite-id": lambda: [_asst(_call(id="call_1|fc_1")), _tool("call_1")],
    "duplicate-id": lambda: [_asst(_call(id="call_0"), _call(id="call_0")), _tool("call_0"), _tool("call_0")],
    "empty-assistant": lambda: [_asst()],
    "no-id-call": lambda: [_asst(_call())],
    "call-id-only": lambda: [_asst(_call(call_id="call_7")), _tool("call_7")],
}


def _hidden_human(rows) -> list:
    return [r for r in rows if _HUMAN in str(r.get("content")) and (r.get("display_metadata") or {}).get("model_only")]


@pytest.mark.parametrize("shape", list(_SHAPES))
def test_b4_13_sanitized_rows_leave_host_nothing_to_drop(tmp_path, shape):
    engine = _engine(tmp_path)
    try:
        generated = {"role": "user", "content": "Generated context."}
        rows, generated_rows = [generated, *_SHAPES[shape](), {"role": "user", "content": _HUMAN}], [generated]
        sanitized = engine._sanitize_active_context_messages(rows, generated_rows=generated_rows,
                                                             preserve_head_carriers=True)
        lcm_engine._stamp_generated_model_only(sanitized, generated_rows)
    finally:
        engine.shutdown()
    [probe] = _run_probe(_REPAIR_PROBE, [sanitized], tmp_path)
    hidden = _hidden_human(probe["merged"])
    _record("B4.13", shape=shape, sanitized=[(m["role"], m.get("tool_call_id") or [
        tc.get("id") or tc.get("call_id") for tc in m.get("tool_calls") or ()]) for m in sanitized],
        stamped=bool((sanitized[0].get("display_metadata") or {}).get("model_only")),
        host_stray=probe["stray"], host_pruned=probe["pruned"], host_repairs=probe["repairs"], hidden=len(hidden))
    assert not hidden, f"{shape}: the person's row merged into a model-only row"
    assert probe["stray"] == probe["pruned"] == 0, f"{shape}: the host still drops rows LCM-X kept"


@pytest.mark.parametrize("shape", ["unanswered-call", "no-id-call", "call-id-only"])
def test_b4_13_end_to_end_person_row_after_host_repair(tmp_path, shape):
    engine, host = _engine(tmp_path, fresh_tail_count=3), _Host()
    try:
        middle = [host._stamp(row) for row in _SHAPES[shape]()]
        view = [m for i in range(1, 4) for m in (host.user(f"[T{i}] ask"), host.reply(f"reply to T{i}"))]
        view += middle + [host.user(_HUMAN)]
        engine.ingest(view)
        engine.note_turn_complete()
        out = list(engine.compress(view, current_tokens=count_messages_tokens(view)))
        [probe] = _run_probe(_REPAIR_PROBE, [out], tmp_path)
        is_person = lambda row: _HUMAN in str(row.get("content"))  # noqa: E731
        before = _count(engine, is_person)
        engine.ingest(probe["merged"] + [host.reply("reply to the person")])
        engine.note_turn_complete()
        stored = [str(r["content"])[:40] for r in engine._store.get_session_messages("S", limit=100_000)
                  if is_person(r)]
    finally:
        engine.shutdown()
    hidden = _hidden_human(probe["merged"])
    _record("B4.13-e2e", shape=shape, roles_out="".join(m["role"][0] for m in out),
            stamped=[bool((m.get("display_metadata") or {}).get("model_only")) for m in out],
            host_repairs=probe["repairs"], hidden=len(hidden), person_rows_before=before,
            person_rows_after=stored, reconciliation=engine._last_ingest_reconciliation)
    assert not hidden, f"{shape}: after the host repair the person's text sits in a model-only row"
