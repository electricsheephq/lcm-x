"""Retries can omit stored steps without losing their rows or splitting a call."""

import hashlib
import json
import re
from collections import Counter
from copy import deepcopy

import pytest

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


def test_unproved_row_stops_at_its_whole_step_even_after_exception(tmp_path, monkeypatch):
    with engine_context(tmp_path, window=WINDOW) as engine:
        rows = _view()
        engine.ingest(rows)
        original_map = engine._get_store_id_map_for_messages
        blocked = rows[7]["message_uid"]  # result of step 2
        def partial_map(view):
            ids = original_map(view)
            for row in view:
                if row.get("message_uid") == blocked:
                    ids.pop(id(row), None)
            return ids

        monkeypatch.setattr(engine, "_get_store_id_map_for_messages", partial_map)

        def fail(*args, **kwargs):
            raise RuntimeError("synthetic compress failure")

        monkeypatch.setattr(engine, "_compress_impl", fail)
        first = _recover(engine, rows)
        second = _recover(engine, first)
        third = _recover(engine, second)
        assert len(first) == len(rows)
        assert _positions(second) == _positions(third) == _positions(rows[:2] + rows[6:])
        _assert_groups(third)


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


@pytest.mark.parametrize("reset", ["new_row", "normal_call"])
def test_recovery_restarts_after_progress(tmp_path, reset, monkeypatch, caplog):
    with engine_context(tmp_path, window=WINDOW) as engine:
        rows = _view()
        second = _attempt_two(engine, rows)
        assert len(second) < len(rows)
        if reset == "new_row":
            extra = _stamp([assistant("The request succeeded.")], start=100)
            engine.ingest(deepcopy([*second, *extra]))
            assert stored_rows(engine)[-1]["content"] == extra[0]["content"]
            second += extra
        else:
            with monkeypatch.context() as patch:
                patch.setattr(engine, "_compress_impl", lambda messages, **kwargs: messages)
                engine.compress(deepcopy(second), current_tokens=1)
        caplog.clear()
        out = _recover(engine, second)
        assert _positions(out) == _positions(second)
        assert not any("attempt=2" in rec.message or "attempt=3" in rec.message for rec in caplog.records)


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


def test_normal_passes_cover_steps_removed_from_the_prompt(tmp_path, summary_outage):
    with engine_context(tmp_path, window=WINDOW) as engine:
        rows = _view()
        second = _attempt_two(engine, rows)
        dropped = _dropped(engine, rows, second)
        summary_outage.mode = "healthy"
        engine._summary_circuit_breaker.record_success(engine.summary_model)
        # Move the recovered turn out of the fresh tail and supply a normal leaf's worth of backlog.
        later = [row for i in range(20) for row in (user(f"New turn {i}."), assistant(prose(10_000, seed=i)))]
        view = [*second, *_stamp(later, start=100)]
        statuses = []
        for _ in range(4):
            view = engine.compress(view, force=True)
            statuses.append((engine._last_compression_status, engine._last_compression_noop_reason))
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
