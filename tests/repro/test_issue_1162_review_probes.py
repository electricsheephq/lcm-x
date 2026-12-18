"""Fresh-context review probes for the #1162 candidate (read-only cells; run on base and candidate)."""

import logging
import time

import pytest

from hermes_lcm import escalation
from hermes_lcm.dag import SummaryNode
from hermes_lcm.tokens import count_messages_tokens
from tests.differential.cases import call
from tests.harness import make_engine
from tests.repro import test_issue_1162_repro as original
from tests.test_host_uid_shadow import _state_db

SYSTEM = {"role": "system", "content": "Synthetic system prompt."}


def _text(prompt):
    return "\n".join(str(row.get("content") or "") for row in prompt)


def _leaf(engine, summary, ids, session="S", source_tokens=0):
    return engine._dag.add_node(SummaryNode(session_id=session, summary=summary, token_count=12,
                                            source_ids=list(ids), source_token_count=source_tokens))


# Probe 1: byte-equal twins, only one occurrence visible.
@pytest.mark.parametrize("variant", ["two-leaves-a-last", "two-leaves-b-last", "leaf-a-only", "same-stamp-users"])
def test_twin_visible_once(variant, tmp_path, capsys):
    engine = make_engine(tmp_path, window=16_000, conversation_id="conv", temporal_rollups_enabled=False)
    try:
        if variant == "same-stamp-users":
            a = {"role": "user", "content": "Yes, go ahead.", "timestamp": 10.0}
            b = {"role": "user", "content": "Yes, go ahead.", "timestamp": 10.0}
            mid = {"role": "assistant", "content": "Working on the first step."}
            rows = [a, mid, b, {"role": "assistant", "content": "Working on the second step."}]
        else:
            a = {"role": "assistant", "content": "Done, the change is in place."}
            b = dict(a)
            rows = [{"role": "user", "content": "First request.", "timestamp": 10.0}, a,
                    {"role": "user", "content": "Second request.", "timestamp": 12.0}, b]
        latest = {"role": "user", "content": "The newest request.", "timestamp": 20.0}
        engine.ingest([*rows, latest])
        stored = engine._store.get_session_messages("S")
        twins = [row["store_id"] for row in stored if row["content"] == a["content"]]
        with capsys.disabled():
            print(f"\nprobe1 {variant}: stored={len(stored)} twins={twins}")
        if len(twins) != 2:
            pytest.skip(f"ingest kept {len(twins)} copies of the twin")
        sid_a, sid_b = twins
        _leaf(engine, "SUMMARY-OF-A", [sid_a])
        if variant.startswith("two-leaves"):
            _leaf(engine, "SUMMARY-OF-B", [sid_b])
        order = {"two-leaves-a-last": [sid_b, sid_a], "two-leaves-b-last": [sid_a, sid_b]}.get(variant, [sid_a])
        for sid in order:  # the last recorded twin owns the digest in the memo
            engine._record_retained_escape([(sid, a["role"], "shown")])
        # Only B's occurrence is in the prompt; A's live copy has left.
        view = ([dict(b), dict(rows[3]), dict(latest)] if variant == "same-stamp-users"
                else [dict(rows[2]), dict(b), dict(latest)])
        prompt = engine._assemble_context(SYSTEM, view, include_lcm_note=False, persist=False)
        text = _text(prompt)
        raw_a_count = sum(row.get("content") == a["content"] for row in prompt)
        with capsys.disabled():
            print(f"probe1 {variant}: raw twin occurrences={raw_a_count} "
                  f"summary_A={'SUMMARY-OF-A' in text} summary_B={'SUMMARY-OF-B' in text}")
        # A has no occurrence of its own: its summary must render (B's raw copy is B's).
        assert "SUMMARY-OF-A" in text
    finally:
        engine.shutdown()


# Probes 2/7: no system row, every leaf omitted, tail opens with a tool group.
def test_leading_tool_group_without_system_row(tmp_path, capsys):
    engine = make_engine(tmp_path, window=16_000, conversation_id="conv", temporal_rollups_enabled=False)
    try:
        source = {"role": "user", "content": "The escaped request.", "timestamp": 10.0}
        group = [{"role": "assistant", "content": "", "tool_calls": [call("one")], "timestamp": 11.0},
                 {"role": "tool", "content": "Result one.", "tool_name": "probe", "tool_call_id": "one",
                  "timestamp": 11.5}]
        latest = {"role": "user", "content": "The newest request.", "timestamp": 20.0}
        engine.ingest([source, *group, latest])
        stored = engine._store.get_session_messages("S")
        _leaf(engine, "SUMMARY-OF-SOURCE", [stored[0]["store_id"]])
        engine._record_retained_escape([(stored[0]["store_id"], "user", "shown")])
        view = [*map(dict, group), dict(source), dict(latest)]
        prompt = engine._assemble_context(None, view, include_lcm_note=False, persist=False)
        roles = [row.get("role") for row in prompt]
        with capsys.disabled():
            print(f"\nprobe7 leading group: roles={roles} summary={'SUMMARY-OF-SOURCE' in _text(prompt)} "
                  f"tool_rows={sum(r == 'tool' for r in roles)}")
        # Each fresh tool row stays in the prompt unless something covers it.
        assert "Result one." in _text(prompt) or "SUMMARY-OF-SOURCE" in _text(prompt)
    finally:
        engine.shutdown()


# Probe 6: consecutive turns, trial against persisted, and a cold reopen.
def test_prompt_prefix_stable_over_turns(tmp_path, capsys):
    def open_engine():
        return make_engine(tmp_path, window=16_000, conversation_id="conv", temporal_rollups_enabled=False)

    engine = open_engine()
    try:
        retained = {"role": "user", "content": "The retained request.", "timestamp": 10.0}
        hidden = {"role": "assistant", "content": "The hidden answer."}
        live = [retained, hidden, {"role": "user", "content": "Turn 0.", "timestamp": 20.0}]
        engine.ingest(live)
        stored = engine._store.get_session_messages("S")
        _leaf(engine, "SUMMARY-VISIBLE", [stored[0]["store_id"]])
        _leaf(engine, "SUMMARY-HIDDEN", [stored[1]["store_id"]])
        engine._record_retained_escape([(stored[0]["store_id"], "user", "shown")])
        heads = []
        for turn in range(1, 6):
            view = [dict(retained), *map(dict, live[2:])]
            trial = engine._assemble_context(SYSTEM, view, include_lcm_note=False, persist=False)
            active = engine._assemble_context(SYSTEM, view, include_lcm_note=False)
            assert trial[:2] == active[:2]
            heads.append(active[1]["content"])
            live += [{"role": "assistant", "content": f"Reply {turn}."},
                     {"role": "user", "content": f"Turn {turn}.", "timestamp": 20.0 + turn}]
            engine.ingest(live)
        engine.shutdown()
        engine = open_engine()
        engine.ingest(live)
        view = [dict(retained), *map(dict, live[2:])]
        heads.append(engine._assemble_context(SYSTEM, view, include_lcm_note=False)[1]["content"])
        with capsys.disabled():
            print(f"\nprobe6 heads distinct={len(set(heads))} of {len(heads)} "
                  f"visible_rendered={['SUMMARY-VISIBLE' in h for h in heads]}")
        assert len(set(heads)) == 1
    finally:
        engine.shutdown()


# Probes 3/6: an ancestor's escape, before and after the chain is cached.
def test_ancestor_escape_chain_cache(tmp_path, capsys):
    _state_db(tmp_path, [("P", None, "compression"), ("S", "P", None)])
    engine = make_engine(tmp_path, temporal_rollups_enabled=False)
    engine._hermes_home = str(tmp_path)
    engine._store._hermes_home = str(tmp_path)
    try:
        engine.on_session_start("P", platform="cli", conversation_id="conv", context_length=16_000)
        retained = {"role": "user", "content": "The parent request.", "timestamp": 10.0}
        engine.ingest([retained, {"role": "assistant", "content": "Parent reply."}])
        parent_rows = engine._store.get_session_messages("P")
        engine._record_retained_escape([(parent_rows[0]["store_id"], "user", "shown")])
        engine.on_session_start("S", platform="cli", conversation_id="conv", context_length=16_000)
        own = {"role": "user", "content": "Child request.", "timestamp": 30.0}
        engine.ingest([retained, own])
        child_rows = engine._store.get_session_messages("S")
        _leaf(engine, "SUMMARY-PARENT-ROW", [parent_rows[0]["store_id"]], session="S")
        engine._retained_escape_memo()  # S's key is now cached (empty)
        engine.__dict__.pop("_identity_anchor_chain_cache", None)
        with capsys.disabled():
            print(f"\nprobe3 memo keys cached={sorted(engine._retained_escape_memos)}")
        view = [dict(retained), dict(own)]
        cold = "SUMMARY-PARENT-ROW" in _text(engine._assemble_context(SYSTEM, view, include_lcm_note=False))
        cached_after_first = getattr(engine, "_identity_anchor_chain_cache", None)
        with capsys.disabled():
            print(f"probe3 chain cache after first assembly={cached_after_first}")
        chain = engine._identity_anchor_chain()
        warm = "SUMMARY-PARENT-ROW" in _text(engine._assemble_context(SYSTEM, view, include_lcm_note=False))
        with capsys.disabled():
            print(f"\nprobe3 chain={chain} child_rows={len(child_rows)} rendered before chain cached={cold} "
                  f"after={warm}")
        assert cold == warm
    finally:
        engine.shutdown()


# Probe 5: repeated passes on the same over-threshold view, base against candidate.
@pytest.mark.parametrize("case", ["eleven-slow", "eleven-filtered-mixed"])
def test_repeated_passes(case, tmp_path, monkeypatch, caplog, capsys):
    clock = time.monotonic
    elapsed = 0
    calls = []
    seconds = {"eleven-slow": 25, "eleven-filtered-mixed": 13}[case]

    def provider(prompt, max_tokens, **kwargs):
        nonlocal elapsed
        calls.append(1)
        elapsed += seconds
        if case == "eleven-filtered-mixed" and "hidden occurrence" in prompt:
            raise escalation.SummaryContentFilterError("content_filter")
        if case == "eleven-filtered-mixed" and "retained occurrence" in prompt:
            return "\n".join(row["content"][:len(row["content"]) // 2] for row in retained)
        return "The older turns discussed the synthetic task."

    monkeypatch.setattr(time, "monotonic", lambda: clock() + elapsed)
    monkeypatch.setattr(escalation, "_invoke_summary_llm", provider)
    _state_db(tmp_path, [("S", None, None)])
    engine = make_engine(tmp_path, temporal_rollups_enabled=False, leaf_chunk_tokens=1024)
    engine._hermes_home = str(tmp_path)
    engine._store._hermes_home = str(tmp_path)
    try:
        engine.on_session_start("S", platform="cli", conversation_id="conv", context_length=1_000_000)
        retained = [original._message(f"retained occurrence {i}", 90, message_uid=f"retained-{i}")
                    for i in range(11)]
        hidden = original._message("hidden occurrence", 1100)
        raw = [original._message(f"visible row {i}", 270, role="assistant" if i % 2 else "user")
               for i in range(1002 - len(retained))]
        view = [*raw, *map(dict, retained)]
        engine.ingest([*retained, hidden, *raw])
        engine._ingest_cursor = len(view)
        per_turn = []
        with caplog.at_level(logging.INFO, logger="hermes_lcm"):
            for turn in range(4):
                before = len(calls)
                gate = engine.should_compress(785_216)
                tokens_in = count_messages_tokens(view)
                if gate:
                    view = engine.compress(view, current_tokens=785_216, focus_topic="synthetic")
                hold = getattr(engine, "_no_progress_hold", None)
                per_turn.append((turn, gate, len(calls) - before, tokens_in, count_messages_tokens(view),
                                 hold[1] if hold else None))
                # Close the turn the way the host does, then add one exchange.
                engine.note_turn_complete()
                view = [*view, {"role": "assistant", "content": f"reply {turn}"},
                        {"role": "user", "content": f"next request {turn}"}]
                engine.ingest(view)
                engine._ingest_cursor = len(view)
        holds = sum("held" in record.getMessage() for record in caplog.records)
        with capsys.disabled():
            print(f"\nprobe5 {case}: per turn (turn, gate, provider calls, tokens in, tokens out, hold)={per_turn} "
                  f"hold logs={holds} nodes={len(engine._dag.get_session_nodes('S'))}")
    finally:
        engine.shutdown()


# Probes 2/7 end to end: an escape-only pass on a view with no system row that opens with a tool group.
@pytest.mark.parametrize(("seconds", "lead"), [(25, "group"), (60, "group"), (60, "user-first"), (60, "assistant-first")])
def test_escape_only_pass_keeps_leading_tool_group(seconds, lead, tmp_path, monkeypatch, caplog, capsys):
    clock = time.monotonic
    elapsed = 0
    calls = []

    def provider(prompt, max_tokens, **kwargs):
        nonlocal elapsed
        calls.append(1)
        elapsed += seconds
        return "The older turns discussed the synthetic task."

    monkeypatch.setattr(time, "monotonic", lambda: clock() + elapsed)
    monkeypatch.setattr(escalation, "_invoke_summary_llm", provider)
    _state_db(tmp_path, [("S", None, None)])
    engine = make_engine(tmp_path, temporal_rollups_enabled=False, leaf_chunk_tokens=1024)
    engine._hermes_home = str(tmp_path)
    engine._store._hermes_home = str(tmp_path)
    try:
        engine.on_session_start("S", platform="cli", conversation_id="conv", context_length=1_000_000)
        retained = [original._message(f"retained occurrence {i}", 90, message_uid=f"retained-{i}")
                    for i in range(11)]
        group = [{"role": "assistant", "content": "", "tool_calls": [call("lead")]},
                 {"role": "tool", "content": "Leading tool result.", "tool_name": "probe", "tool_call_id": "lead"}]
        if lead != "group":
            group = []
        first = "user" if lead == "user-first" else "assistant"
        other = "assistant" if first == "user" else "user"
        raw = [original._message(f"visible row {i}", 270, role=other if i % 2 else first)
               for i in range(1002 - len(retained) - len(group))]
        view = [*map(dict, group), *raw, *map(dict, retained)]
        engine.ingest([*retained, *group, *raw])
        engine._ingest_cursor = len(view)
        with caplog.at_level(logging.INFO, logger="hermes_lcm"):
            result = engine.compress(view, current_tokens=785_216, focus_topic="synthetic")
        nodes = engine._dag.get_session_nodes("S")
        status = engine.get_status()["threshold_full_sweep"]
        lead_kept = (any(row.get("tool_call_id") == "lead" for row in result) if group
                     else any(row.get("content") == raw[0]["content"] for row in result))
        result2 = None
        if lead != "group":
            engine.note_turn_complete()
            nxt = [*result, {"role": "assistant", "content": "reply"}, {"role": "user", "content": "next"}]
            engine.ingest(nxt)
            engine._ingest_cursor = len(nxt)
            before_calls = len(calls)
            gate = engine.should_compress(785_216)
            result2 = engine.compress(nxt, current_tokens=785_216) if gate else nxt
            with capsys.disabled():
                print(f"\nprobe5b {lead}: turn2 gate={gate} calls={len(calls) - before_calls} "
                      f"tokens={count_messages_tokens(nxt)}->{count_messages_tokens(result2)}")
        summary_kept = "The older turns discussed" in _text(result)
        with capsys.disabled():
            print(f"\nprobe7e2e {lead} seconds={seconds}: messages={len(view)}->{len(result)} "
                  f"tokens={count_messages_tokens(view)}->{count_messages_tokens(result)} calls={len(calls)} "
                  f"nodes={[(n.source_token_count, len(n.source_ids)) for n in nodes]} "
                  f"reason={status['stop_reason']} first_roles={[r.get('role') for r in result[:3]]} "
                  f"lead_kept={lead_kept} summary_rendered={summary_kept} "
                  f"hold={getattr(engine, '_no_progress_hold', None) and engine._no_progress_hold[1]}")
        assert lead_kept or summary_kept
    finally:
        engine.shutdown()


# Probe 7: a host-pruned tool result ("cleared" placeholder) as the only occurrence of an escaped result.
def test_pruned_placeholder_is_not_a_visible_occurrence(tmp_path, capsys):
    from hermes_lcm.reconcile import _HERMES_PRUNED_TOOL_PLACEHOLDER
    engine = make_engine(tmp_path, window=16_000, conversation_id="conv", temporal_rollups_enabled=False)
    try:
        ask = {"role": "user", "content": "Read the big file.", "timestamp": 10.0}
        call_row = {"role": "assistant", "content": "", "tool_calls": [call("big")]}
        output = {"role": "tool", "content": "FILE-BODY " + "line of the big file\n" * 60,
                  "tool_name": "probe", "tool_call_id": "big"}
        reply = {"role": "assistant", "content": "The file has sixty lines."}
        latest = {"role": "user", "content": "The newest request.", "timestamp": 20.0}
        engine.ingest([ask, call_row, output, reply, latest])
        stored = engine._store.get_session_messages("S")
        by_role = {(row["role"], bool(row.get("tool_call_id"))): row["store_id"] for row in stored}
        sid = by_role[("tool", True)]
        _leaf(engine, "SUMMARY-OF-BIG-OUTPUT", [sid])
        engine._record_retained_escape([(sid, "tool", "shown")])
        pruned = {**output, "content": _HERMES_PRUNED_TOOL_PLACEHOLDER}
        for label, shown in (("full", output), ("pruned", pruned)):
            view = [dict(ask), dict(call_row), dict(shown), dict(reply), dict(latest)]
            prompt = engine._assemble_context(SYSTEM, view, include_lcm_note=False, persist=False)
            text = _text(prompt)
            with capsys.disabled():
                print(f"\nprobe7 pruned {label}: body_in_prompt={'FILE-BODY' in text} "
                      f"summary={'SUMMARY-OF-BIG-OUTPUT' in text}")
            # The output's text reaches the prompt raw or through its summary.
            assert "FILE-BODY" in text or "SUMMARY-OF-BIG-OUTPUT" in text
    finally:
        engine.shutdown()
