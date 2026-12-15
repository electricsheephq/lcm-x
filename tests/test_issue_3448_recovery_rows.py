"""Retries can omit stored steps without losing their rows or splitting a call."""

import hashlib
import json
import re
import sqlite3
from collections import Counter
from copy import deepcopy

import pytest

from hermes_lcm.dag import SummaryNode
from hermes_lcm.engine import _summary_part_text
from hermes_lcm.tools import lcm_load_session
from tests.harness.engine import engine_context, stored_rows
from tests.harness.messages import assistant, call, prose, tool, user
from tests.harness.provider import ScriptedSummarizer, pin_char_counter

WINDOW = 200_000
TOOLS = 20_000
NOTICE_CALL = re.compile(r"session_id=(\S+) after_store_id=(\d+) limit=(\d+) to (\d+)")
PAYLOAD_REF = re.compile(r"\d{8}_\d{6}_(probe-\d+-\d+_[0-9a-f]{12})_[0-9a-f]+\.json")


@pytest.fixture(autouse=True)
def summary_outage(monkeypatch):
    pin_char_counter(monkeypatch)
    return ScriptedSummarizer("outage").install(monkeypatch)


def _stamp(rows, start=0):
    return [{**row, "timestamp": 1_790_000_000 + i, "message_uid": f"u{i:05d}"}
            for i, row in enumerate(rows, start)]


def _view(parallel=1, *, chars=13_000):
    rows = [{"role": "system", "content": prose(89_000)}, user("Run the probes.")]
    for i in range(16):
        ids = [f"probe-{i}-{j}" for j in range(parallel)]
        row = assistant(f"Step {i}", calls=[call(key) for key in ids])
        row["codex_reasoning_items"] = [
            {"type": "reasoning", "id": f"rs{i}", "encrypted_content": "Q" * 26_000, "summary": []}
        ]
        rows.extend([row, *(tool(key, prose(chars // parallel, seed=3 * i + j))
                            for j, key in enumerate(ids))])
    return _stamp(rows)


def _recover(engine, view):
    return engine.compress(deepcopy(view), current_tokens=engine._survival_measure(view) + TOOLS,
                           bypass_cooldown=True)


def _provider_size(view):
    size = sum(len(row.get("content") or "") + len(json.dumps(row.get("tool_calls", [])))
               + sum(len(item["encrypted_content"]) for item in row.get("codex_reasoning_items", []))
               for row in view)
    return int(size / 2.43) + TOOLS


def _assert_groups(view):
    calls = Counter(c["id"] for row in view for c in row.get("tool_calls", []))
    results = Counter(row["tool_call_id"] for row in view if row["role"] == "tool")
    assert calls == results and all(n == 1 for n in calls.values())


@pytest.mark.parametrize("parallel", [1, 3])
def test_host_retry_gets_under_window(tmp_path, parallel):
    with engine_context(tmp_path, window=WINDOW) as engine:
        view = _view(parallel)
        engine.ingest(view)
        assert _provider_size(view) > WINDOW
        for attempt in range(1, 4):
            out = _recover(engine, view)
            assert len(out) < len(view) or engine._survival_measure(out) < engine._survival_measure(view) * .95
            _assert_groups(out)
            if attempt == 2:
                assert engine._survival_measure(out[1:]) <= engine._survival_measure(view[1:]) // 2
            view = out
            if _provider_size(view) <= WINDOW:
                break
        assert _provider_size(view) <= WINDOW


def _attempt_two(engine, view):
    engine.ingest(view)
    return _recover(engine, _recover(engine, view))


def _positions(view):
    return [row["message_uid"] for row in view[1:]]


def test_third_attempt_keeps_only_the_newest_step(tmp_path):
    with engine_context(tmp_path, window=WINDOW) as engine:
        rows = _view(chars=38_000)
        # A reasoning row immediately before the opener is part of the newest step.
        rows.insert(-2, {**assistant("Continue the call."), "finish_reason": "incomplete",
                         "message_uid": "interim", "timestamp": rows[-3]["timestamp"] + .5})
        # The newest call has no result yet. It stays after the last complete step.
        rows.extend(_stamp([assistant("Next call", calls=[call("pending")])], start=100))
        second = _attempt_two(engine, rows)
        third = _recover(engine, second)
        assert _positions(third) == _positions(rows[:2] + rows[-4:])


def _fail_with_unproved_row(engine, monkeypatch, uid):
    """The pass fails, and the row with this id has no proven stored copy."""
    original_map = engine._get_store_id_map_for_messages

    def partial_map(view):
        ids = original_map(view)
        for row in view:
            if row.get("message_uid") == uid:
                ids.pop(id(row), None)
        return ids

    def fail(*args, **kwargs):
        raise RuntimeError("synthetic compress failure")

    monkeypatch.setattr(engine, "_get_store_id_map_for_messages", partial_map)
    monkeypatch.setattr(engine, "_compress_impl", fail)


def test_unproved_row_stops_at_its_whole_step_even_after_exception(tmp_path, monkeypatch):
    with engine_context(tmp_path, window=WINDOW) as engine:
        rows = _view()
        engine.ingest(rows)
        _fail_with_unproved_row(engine, monkeypatch, rows[7]["message_uid"])  # result of step 2
        first = _recover(engine, rows)
        second = _recover(engine, first)
        third = _recover(engine, second)
        assert len(first) == len(rows)
        assert _positions(second) == _positions(third) == _positions(rows[:2] + rows[6:])
        _assert_groups(third)


def test_no_attempt_drops_a_reply_without_a_stored_copy(tmp_path, monkeypatch):
    with engine_context(tmp_path, window=WINDOW) as engine:
        system, *turn = _view()
        rows = _stamp([system, user(prose(300_000)), user(prose(80_000)), assistant("An earlier answer."), *turn[:25]])
        engine.ingest(rows)
        reply = rows[3]["message_uid"]
        _fail_with_unproved_row(engine, monkeypatch, reply)
        view = rows
        for _attempt in range(3):
            shorter = _recover(engine, view)
            assert engine._survival_measure(shorter) < engine._survival_measure(view)
            assert reply in _positions(shorter)
            _assert_groups(shorter)
            view = shorter


@pytest.mark.parametrize(("parallel", "expected"), [
    (1, "ba3bfedf4206eb26634d711b281876fc1ea96d082fbdd9fd4a8aae8b1eb35628"),
    (3, "d5321aa200b89bd12961e0d5cabb421492561c50801da8a91552e27b383c4b6d"),
])
def test_first_attempt_matches_base(tmp_path, parallel, expected):
    with engine_context(tmp_path, window=WINDOW) as engine:
        rows = _view(parallel)
        engine.ingest(rows)
        out = _recover(engine, rows)
        # Payload filenames include the clock and a nonce.
        serialized = PAYLOAD_REF.sub(r"payload_\1.json", json.dumps(out, sort_keys=True))
        fingerprint = hashlib.sha256(serialized.encode()).hexdigest()
        assert fingerprint == expected


def test_first_attempt_with_summary_prefix_matches_base(tmp_path, monkeypatch):
    with engine_context(tmp_path, window=WINDOW) as engine:
        source_id = engine._store.append(engine._session_id, user("Earlier work."), conversation_id=engine._conversation_id)
        node_id = engine._dag.add_node(SummaryNode(
            session_id=engine._session_id, summary="Earlier work is done.", token_count=5,
            source_ids=[source_id], expand_hint="earlier work",
        ))
        summary = user(_summary_part_text(engine._dag.get_node(node_id)))
        view = _view(chars=6_000)
        view[1:1] = [summary, *_stamp([user(prose(70_000, seed=903)), assistant("Previous reply.")], start=-2)]
        monkeypatch.setattr(engine, "_compress_impl", lambda messages, **kwargs: messages)
        engine.ingest([view[0], *view[2:]])
        assert engine._survival_scaffold(summary, {})
        observed = engine._survival_measure(view) + TOOLS
        budget = engine._survival_fit_budget(view, observed, observed, int(engine.threshold_tokens * .95))
        out = _recover(engine, view)
        assert out[1]["content"] == summary["content"]
        assert engine._survival_measure(out) <= budget
        serialized = PAYLOAD_REF.sub(r"payload_\1.json", json.dumps(out, sort_keys=True))
        assert hashlib.sha256(serialized.encode()).hexdigest() == "ece384b4deb57f4ffef2aa694d43fb58f12651a6ac8da37adb0106aea3947e22"


def _fit_attempts(engine, monkeypatch):
    attempts = []
    original = engine._survival_fit_args

    def trace(*args, **kwargs):
        attempts.append(kwargs.get("attempt") or 1)
        return original(*args, **kwargs)

    monkeypatch.setattr(engine, "_survival_fit_args", trace)
    return attempts


def test_normal_call_spends_the_second_attempt(tmp_path, monkeypatch):
    with engine_context(tmp_path, window=WINDOW) as engine:
        attempts = _fit_attempts(engine, monkeypatch)
        first = _recover(engine, _view())
        second = engine.compress(deepcopy(first), current_tokens=engine._survival_measure(first) + TOOLS)
        third = _recover(engine, second)
        assert attempts == [1, 2, 3]
        assert engine._survival_measure(second[1:]) <= engine._survival_measure(first[1:]) // 2
        assert _positions(third) == _positions(first[:2] + first[-2:])


@pytest.mark.parametrize("growth", ["stored", "incoming", "locked", "same_length"])
def test_recovery_restarts_after_progress(tmp_path, growth, monkeypatch):
    with engine_context(tmp_path, window=WINDOW) as engine:
        attempts = _fit_attempts(engine, monkeypatch)
        second = _attempt_two(engine, _view())
        extra = _stamp([assistant("Next call", calls=[call("new")]), tool("new", "New result.")], start=100)
        incoming = [*second, *extra]
        if growth == "stored":
            engine.ingest(deepcopy(incoming))
        elif growth == "locked":
            def locked(*args, **kwargs):
                raise sqlite3.OperationalError("database is locked")

            monkeypatch.setattr(engine, "_append_ingest_batch", locked)
        elif growth == "same_length":
            incoming = [*second[:-2], *extra]
        before = len(stored_rows(engine))
        _recover(engine, incoming)
        assert attempts == [1, 2, 1]
        assert len(stored_rows(engine)) == before + (2 if growth in {"incoming", "same_length"} else 0)


def test_unreadable_store_neither_extends_nor_starts_the_count(tmp_path, monkeypatch):
    with engine_context(tmp_path, window=WINDOW) as engine:
        first = _recover(engine, _view())
        seen = []
        original = engine._survival_fit_args

        def trace(*args, **kwargs):
            seen.append((args[3], kwargs.get("attempt") or 1))
            return original(*args, **kwargs)

        monkeypatch.setattr(engine, "_survival_fit_args", trace)
        with monkeypatch.context() as patch:
            patch.setattr(engine, "_recovery_store_mark", lambda: None, raising=False)
            second = engine.compress(deepcopy(first), current_tokens=engine._survival_measure(first) + TOOLS)
        _recover(engine, second)
        assert len(second) == len(first)  # a normal call stays a normal call when that one read fails
        assert seen == [(False, 1), (True, 1)]


def test_manual_compress_leaves_the_count_alone(tmp_path, monkeypatch):
    with engine_context(tmp_path, window=WINDOW) as engine:
        first = _recover(engine, _view())
        attempts = _fit_attempts(engine, monkeypatch)
        normal_budget = engine._survival_fit_budget(first, 1)
        assert engine._survival_measure(first) <= normal_budget
        with monkeypatch.context() as patch:
            patch.setattr(engine, "_compress_impl", lambda messages, **kwargs: messages)
            assert engine.compress(deepcopy(first), current_tokens=1, force=True) == first
        _recover(engine, first)
        assert attempts == [1, 2]


@pytest.mark.parametrize(("session", "boundary", "attempt"), [
    ("S", "compression", 2),
    ("child", "compression", 2),
    ("S", "resume", 1),
    ("child", "resume", 1),
])
def test_recovery_across_session_start(tmp_path, monkeypatch, session, boundary, attempt):
    with engine_context(tmp_path, window=WINDOW) as engine:
        attempts = _fit_attempts(engine, monkeypatch)
        rows = _view()
        first = _recover(engine, rows)
        engine.on_session_end("S", rows)
        engine.on_session_start(session, old_session_id="S", conversation_id="S",
                                boundary_reason=boundary, context_length=WINDOW, platform="cli")
        _recover(engine, first)
        assert attempts == [1, attempt]


def test_helper_chat_leaves_the_count_alone(tmp_path, monkeypatch):
    with engine_context(tmp_path, window=WINDOW) as engine:
        attempts = _fit_attempts(engine, monkeypatch)
        first = _recover(engine, _view())
        engine._register_auxiliary_session("helper")
        engine.on_session_start("helper-child", platform="subagent", parent_session_id="helper")
        assert engine._session_id == "S"
        _recover(engine, first)
        assert attempts == [1, 2]


def test_another_engines_end_leaves_the_count_alone(tmp_path, monkeypatch):
    """A second agent on the same chat (a background review, a deferred cleanup) ends it between two attempts. The next
    attempt binds the chat again; the rejected request is still the same one."""
    with engine_context(tmp_path, window=WINDOW) as engine:
        attempts = _fit_attempts(engine, monkeypatch)
        first = _recover(engine, _view())
        bound = engine._lifecycle.get_by_session("S")
        engine._lifecycle.finalize_session(bound.conversation_id, "S", bound.current_frontier_store_id)
        assert engine._lifecycle.get_by_conversation(bound.conversation_id).current_session_id is None
        _recover(engine, first)
        assert engine._lifecycle.get_by_conversation(bound.conversation_id).current_session_id == "S"
        assert attempts == [1, 2]


def test_first_attempt_small_steps_fit_and_replay_once(tmp_path, caplog):
    raw = [{"role": "system", "content": prose(89_000)}, user("Run the probes.")]
    for i in range(650):
        key = f"small-{i}"
        raw.extend([assistant(f"Step {i}", calls=[call(key)]), tool(key, prose(800, seed=i))])
    rows = _stamp(raw)
    with engine_context(tmp_path, window=WINDOW) as engine:
        observed = engine._survival_measure(rows) + TOOLS
        budget = engine._survival_fit_budget(rows, observed, observed, int(engine.threshold_tokens * .95))
        first = _recover(engine, rows)
        assert engine._survival_measure(first) <= budget
        assert len(first) < len(rows)
        assert first[1] == rows[1]
        _assert_groups(first)
        assert any("LCM survival fit applied" in rec.message and "attempt=1" in rec.message for rec in caplog.records)
        before = stored_rows(engine)
        assert len(before) == len(rows)
        extra = _stamp([assistant("Finished.")], start=2000)
        engine.ingest(deepcopy([*first, *extra]))
        assert stored_rows(engine)[:len(before)] == before
        assert [row["content"] for row in stored_rows(engine)[len(before):]] == ["Finished."]

    last = _stamp([user("Check again.")], start=2001)
    with engine_context(tmp_path, window=WINDOW) as restarted:
        restarted.ingest(deepcopy([*first, *extra, *last]))
        assert stored_rows(restarted)[:len(before)] == before
        assert [row["content"] for row in stored_rows(restarted)[len(before):]] == ["Finished.", "Check again."]


def test_replay_of_cut_view_stores_each_occurrence_once(tmp_path):
    with engine_context(tmp_path, window=WINDOW) as engine:
        rows = _view()
        second = _attempt_two(engine, rows)
        assert len(second) < len(rows)
        before = stored_rows(engine)
        extra = _stamp([assistant("Finished."), user("Check again.")], start=100)
        engine.ingest(deepcopy([*second, *extra]))
        assert stored_rows(engine)[:len(before)] == before
        assert [row["content"] for row in stored_rows(engine)[len(before):]] == [row["content"] for row in extra]

    last = _stamp([assistant("Checked.")], start=102)
    with engine_context(tmp_path, window=WINDOW) as restarted:
        restarted.ingest(deepcopy([*second, *extra, *last]))
        after = stored_rows(restarted)
        assert after[:len(before)] == before
        assert [row["content"] for row in after[len(before):]] == [row["content"] for row in extra + last]


def _dropped(engine, source, fitted):
    omitted = set(_positions(source)) - set(_positions(fitted))
    assert omitted
    return {row["store_id"] for live, row in zip(source, stored_rows(engine), strict=True)
            if live["message_uid"] in omitted}


def test_normal_passes_cover_steps_removed_from_the_prompt(tmp_path, summary_outage, caplog):
    with engine_context(tmp_path, window=WINDOW) as engine:
        rows = _view()
        second = _attempt_two(engine, rows)
        dropped = _dropped(engine, rows, second)
        assert second[1]["message_uid"] == rows[1]["message_uid"]
        summary_outage.mode = "healthy"
        engine._summary_circuit_breaker.record_success(engine.summary_model)
        # Move the recovered turn out of the fresh tail and supply a normal leaf's worth of backlog.
        later = [row for i in range(20) for row in (user(f"New turn {i}."), assistant(prose(10_000, seed=i)))]
        view = [*second, *_stamp(later, start=100)]
        caplog.clear()
        statuses = []
        for _ in range(4):
            view = engine.compress(view, current_tokens=engine._survival_measure(view) + TOOLS)
            statuses.append((engine._last_compression_status, engine._last_compression_noop_reason))
            assert not engine._retained_stop_hold_active()
            assert engine._no_progress_hold is None
        assert "unresolved retained occurrence" not in caplog.text
        assert any(status == "compacted" for status, _ in statuses), statuses
        coverage = Counter(store_id for node in engine._dag.get_session_nodes(engine._session_id)
                           if node.source_type == "messages" for store_id in node.source_ids)
        assert {store_id: coverage[store_id] for store_id in dropped} == dict.fromkeys(dropped, 1), statuses


def test_notice_gives_load_session_access_to_omitted_rows(tmp_path, caplog):
    with engine_context(tmp_path, window=WINDOW) as engine:
        rows = _view()
        second = _attempt_two(engine, rows)
        dropped = _dropped(engine, rows, second)
        notice = second[0]["content"]
        assert engine._last_survival_fit["uncovered_rows"] == len(dropped)
        assert any("LCM survival fit applied" in rec.message and "attempt=2" in rec.message for rec in caplog.records)
        loaded = set()
        for session, after, limit, end in NOTICE_CALL.findall(notice):
            page = json.loads(lcm_load_session({"session_id": session, "after_store_id": int(after),
                                                "limit": int(limit)}, engine=engine))
            loaded.update(row["store_id"] for row in page["messages"] if row["store_id"] <= int(end))
        assert loaded == dropped
