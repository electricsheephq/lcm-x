"""#2924 part 3 (T1-655 B, T1-661): a deadline-bounded ingest stores in committed slices (I1, I2, I11).

Each later pass continues from the last committed slice; a cut never leaves a row the whole-list ingest
would store unstored behind the cursor, and a restart after a yield stores what one whole ingest stores.
"""

import hashlib
import json
import re
import time as real_time
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from types import SimpleNamespace
import sys

import pytest

from hermes_lcm import compaction as compaction_module
from hermes_lcm import engine as engine_module
from tests.harness import engine_context, make_engine, pin_char_counter, stored_rows
from tests.test_issue_581_582_store_complete_survival import _turn

SIZE = 25


def _pair(tag, i, uid=False, calls=1):
    ids = [f"call_{tag}_{i}_{j}" for j in range(calls)]
    rows = [{"role": "assistant", "content": "", "tool_calls": [
        {"id": cid, "type": "function", "function": {"name": "terminal", "arguments": json.dumps({"i": i, "j": j})}}
        for j, cid in enumerate(ids)]}]
    rows += [{"role": "tool", "tool_call_id": cid, "name": "terminal", "tool_name": "terminal",
              "content": f"{tag} result {i}.{j} " + "x" * (i % 30)} for j, cid in enumerate(ids)]
    if uid:
        for k, row in enumerate(rows):
            row["message_uid"] = f"u-{tag}-{i}-{k}"
    return rows


def _convo(tag, turns, uid=False):
    out = []
    for k in range(turns):
        out.append({"role": "user", "content": f"{tag} question {k}", **({"message_uid": f"u-{tag}-q{k}"} if uid else {})})
        for i in range(3):
            out += _pair(tag, k * 100 + i, uid, calls=3 if i == 1 else 1)
        out.append({"role": "assistant", "content": f"{tag} answer {k}", **({"message_uid": f"u-{tag}-r{k}"} if uid else {})})
    return out


def _externalized_convo(tag, turns):
    """#2975's tool shape: name only (no tool_name) and an externalized result, which a cold walk does not read as
    its own stored row, so every cold bind stores such a list again."""
    out = []
    for k in range(turns):
        cid = f"call_{tag}_{k}"
        out += [{"role": "user", "content": f"{tag} q {k}"},
                {"role": "assistant", "content": None, "tool_calls": [
                    {"id": cid, "type": "function", "function": {"name": "terminal", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": cid, "name": "terminal", "content": "R" * 20_000 + f" {tag} {k}"},
                {"role": "assistant", "content": f"{tag} a {k}"}]
    return out


_REF = re.compile(r"\d{8}_\d{6}_(.+?)_([0-9a-f]{12})_[0-9a-f]{16}\.json")


def _digests(rows):
    """By content: an externalized ref's write stamp and unique id differ per write (its content hash is kept)."""
    return [hashlib.sha256(_REF.sub(r"<T>_\1_\2_<N>.json", json.dumps(
        [r.get("role"), r.get("content"), r.get("tool_call_id"), r.get("tool_calls"), r.get("tool_name")],
        sort_keys=True, default=str)).encode()).hexdigest() for r in rows]


class _SliceClock:
    """engine_module.time whose monotonic() counts committed slices, so a deadline of k yields after k slices."""

    def __init__(self):
        self.slices = 0

    def monotonic(self):
        return float(self.slices)

    def __getattr__(self, name):
        return getattr(real_time, name)


@pytest.fixture
def slices(tmp_path, monkeypatch):
    """Engines on one store (a restart is a new engine on it) whose ingests advance a slice clock."""
    pin_char_counter(monkeypatch)
    monkeypatch.setattr(engine_module, "_INGEST_SLICE_ROWS", SIZE)
    clock = _SliceClock()
    monkeypatch.setattr(engine_module, "time", clock)
    made = []

    def open_engine(root):
        root.mkdir(exist_ok=True)
        engine = make_engine(root, window=200_000, session_id="S", embeddings_enabled=False)
        ingest = engine._ingest_messages

        def counted(*args, **kwargs):
            result = ingest(*args, **kwargs)
            if "deadline" not in kwargs:
                clock.slices += 1
            return result

        engine._ingest_messages = counted
        made.append(engine)
        return engine

    yield SimpleNamespace(open=open_engine, clock=clock)
    for engine in made:
        engine.shutdown()


H = [{"role": "system", "content": "sys"}] + _convo("h", 12)
NEW = _convo("n", 15)


def _shapes(uid):
    history = [{"role": "system", "content": "sys"}] + _convo("h", 12, uid=uid)
    new = _convo("n", 15, uid=uid)
    return {
        "no_match": (history, new),
        # T1-661: a cursor-0 batch re-sending stored rows in its middle and at its end.
        "copies_in_batch": (history, new[:20] + history[1:40] + new[20:] + history[40:70]),
        "copies_mid_only": (history, new[:20] + history[1:40] + new[20:]),
        # A stale window from inside the stored tail, then new rows: a restart could not find a cut by the tail.
        "tail_window": (history, history[-20:-15] + new),
        # T1-661 #2: a restart would store the cut slice again (the #2975 shape), so the batch is stored whole.
        "restart_unrecognised": (
            [{"role": "system", "content": "sys"}] + _externalized_convo("h", 10),
            [{"role": "system", "content": "sys"}] + _externalized_convo("h", 10) + _externalized_convo("n", 10)),
    }


def _run(slices, root, history, incoming, *, k=None, mode="once"):
    """Seed, then ingest ``incoming`` cold: once with no deadline, or sliced (yield after k slices) with follow-ups."""
    seed = slices.open(root)
    seed._ingest_messages(history)
    seed.shutdown()
    engine = slices.open(root)
    assert engine._ingest_cursor_needs_reconcile  # a restart of a session that already holds rows
    if mode == "once":
        engine._ingest_messages(incoming)
        return _digests(stored_rows(engine)), []
    passes, deadline = [], float(k)
    while True:
        slices.clock.slices = 0
        engine._ingest_messages(incoming, deadline=deadline)
        status = engine._last_ingest_deadline_status
        passes.append((engine._ingest_cursor, _digests(stored_rows(engine)), status["yielded"]))
        if not status["yielded"] or len(passes) > 12:
            break
        if mode == "cold":
            engine.shutdown()
            engine = slices.open(root)
            deadline = 1e9
        elif mode == "warm":
            deadline = 1e9
    return passes[-1][1], passes


@pytest.mark.parametrize("uid", ["on", "off"])
@pytest.mark.parametrize("mode", ["warm", "cold", "yield"])
@pytest.mark.parametrize("shape", ["copies_in_batch", "copies_mid_only", "no_match", "tail_window",
                                   "restart_unrecognised"])
@pytest.mark.parametrize("k", [1, 3])
def test_yield_then_follow_ups_store_what_one_ingest_stores(slices, tmp_path, monkeypatch, uid, mode, shape, k):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", uid)
    history, incoming = _shapes(uid == "on")[shape]
    base, _ = _run(slices, tmp_path / "base", history, incoming)
    final, passes = _run(slices, tmp_path / "sliced", history, incoming, k=k, mode=mode)
    # Count and multiset equal the one whole ingest (the base path): every row once, nothing extra.
    assert len(final) == len(base)
    assert Counter(final) == Counter(base)
    assert final == base
    previous_cursor, previous_rows = -1, []
    for cursor, rows, _yielded in passes:
        assert rows == base[:len(rows)]  # never drops, never extra, in order
        assert rows[:len(previous_rows)] == previous_rows
        assert cursor > previous_cursor  # converges: no two consecutive passes end on the same rows
        previous_cursor, previous_rows = cursor, rows
    if mode != "yield":
        assert len(passes) - 1 <= 3
    if shape in ("copies_in_batch", "tail_window", "restart_unrecognised"):
        # A restart at any cut would read the store differently (suppressed pairs to the end; a prefix proved off
        # the stored tail), so the first slice is the whole list.
        assert len(passes) == 1


def test_cut_moves_past_a_pair_a_restart_would_suppress(slices, tmp_path):
    incoming = NEW[:SIZE] + H[2:4] + NEW[SIZE:]
    engine = slices.open(tmp_path)
    engine._ingest_messages(H)
    engine.shutdown()
    engine = slices.open(tmp_path)
    engine._ingest_messages(incoming, deadline=1.0)
    status = engine._last_ingest_deadline_status
    assert status["yielded"] and status["restart_moved"] and not status["whole"]
    assert engine._ingest_cursor >= SIZE + 2
    assert incoming[engine._ingest_cursor]["role"] != "tool"


def test_pair_at_the_end_stores_the_batch_whole(slices, tmp_path):
    engine = slices.open(tmp_path)
    engine._ingest_messages(H)
    engine.shutdown()
    engine = slices.open(tmp_path)
    incoming = NEW + H[2:4]
    engine._ingest_messages(incoming, deadline=0.0)
    status = engine._last_ingest_deadline_status
    assert (status["whole"], status["slices"], status["yielded"]) == ("restart_replay", 1, False)
    assert engine._ingest_cursor == len(incoming)


def test_no_deadline_is_one_unsliced_transaction(slices, tmp_path, monkeypatch):
    engine = slices.open(tmp_path)
    calls = []
    transaction = engine._ingest_messages_transaction
    monkeypatch.setattr(engine, "_ingest_messages_transaction",
                        lambda *a, **kw: calls.append(kw.get("slice_rows")) or transaction(*a, **kw))
    engine._ingest_messages(H + NEW)
    assert calls == [None]
    assert not hasattr(engine, "_last_ingest_deadline_status")
    assert engine._ingest_cursor == len(H + NEW)


@pytest.mark.parametrize(("decided", "stored_skip", "whole", "expected"), [
    ((), (), "", (24, "")),  # cursor + size (a user row here)
    (({40},), (), "", (41, "")),  # past a decided row
    ((), (60,), "", (61, "")),  # past a row the plan did not store
    (({4},), (), "", (24, "")),  # a decision before cursor + size does not move it
    (({25},), (), "", (28, "")),  # past a decided row, then past the tool rows that follow
    (({99},), (), "", (100, "decisions")),
    ((), (), "boundary_pending", (100, "boundary_pending")),
])
def test_cut_rule(decided, stored_skip, whole, expected):
    messages = [{"role": "user" if i % 4 == 0 else "assistant" if i % 4 == 1 else "tool"} for i in range(100)]
    stored = [(i, messages[i]) for i in range(100) if i not in stored_skip]
    end, why = engine_module.LCMEngine._ingest_slice_end(messages, 0, 24, stored, list(decided), whole)
    if expected[0] < 100:
        while messages[expected[0]]["role"] == "tool":
            expected = (expected[0] + 1, expected[1])
    assert (end, why) == expected
    assert end == 100 or messages[end]["role"] != "tool"


@pytest.fixture
def engine(tmp_path, monkeypatch):
    pin_char_counter(monkeypatch)
    monkeypatch.setattr(engine_module, "summarize_with_escalation", lambda **_: (
        "Earlier turns.\nExpand for details about: synthetic turns", 1))
    monkeypatch.setattr(engine_module, "_INGEST_SLICE_ROWS", 10)
    with engine_context(
        tmp_path, window=200_000, conversation_id="C", context_threshold=0.001,
        fresh_tail_count=2, leaf_chunk_tokens=400, summary_model="probe",
        embeddings_enabled=False, threshold_full_sweep_enabled=True,
    ) as eng:
        yield eng


@pytest.fixture
def host_dispatch(engine, monkeypatch):
    generation = ContextVar("hermes_compressor_attempt_generation", default=None)
    monkeypatch.setitem(sys.modules, "agent.conversation_compression",
                        SimpleNamespace(_COMPRESSOR_ATTEMPT_GENERATION=generation))

    @contextmanager
    def dispatch(trigger):
        attempt = getattr(engine, "_compression_attempt_generation", 0) + 1
        engine._compression_attempt_generation = attempt
        engine._compression_telemetry_seed = {"trigger_source": trigger}
        engine._compression_cancelled_check_owner = attempt
        engine._compression_working_attempt_generation = attempt
        token = generation.set(attempt)
        try:
            yield
        finally:
            generation.reset(token)
            engine._compression_cancelled_check_owner = None

    return dispatch


@pytest.mark.parametrize("trigger", ["pre_api", "post_tool"])
def test_slow_slices_yield_within_one_slice_of_the_bound(engine, monkeypatch, caplog, host_dispatch, trigger):
    """Cell 1: each stored row costs 0.1 s. The pre-API pass stops between slices, at most one slice past the bound;
    a post-tool pass (no deadline, the base path) runs one ingest past it. Follow-ups store every row once."""
    engine._config.foreground_hard_seconds = 5
    view = [row for i in range(30) for row in _turn(f"T{i}", 100.0 + i, tool=True)]
    ingest, clock = engine._ingest_messages, {"now": 1000.0}

    def slow(*args, **kwargs):
        result = ingest(*args, **kwargs)
        if "deadline" not in kwargs:  # one committed slice (or the whole unsliced ingest)
            clock["now"] += 0.1 * engine._last_ingest_attribution["rows_written"]
        return result

    monkeypatch.setattr(engine, "_ingest_messages", slow)
    monkeypatch.setattr(compaction_module.time, "monotonic", lambda: clock["now"])
    elapsed, cursors = [], []
    with caplog.at_level("INFO", logger="hermes_lcm.compaction"):
        for _turn_index in range(4):
            started = clock["now"]
            with host_dispatch(trigger):
                result = engine.compress(view, current_tokens=8000)
            elapsed.append(clock["now"] - started)
            cursors.append(engine._ingest_cursor)
            if engine.last_compression_status != "deadline_yield":
                break
            assert result is view
    if trigger == "post_tool":
        assert elapsed[0] > 5  # the base: one ingest runs past the bound
        assert len(elapsed) == 1
    else:
        assert 2 <= len(elapsed) <= 4  # a yield, then at most 3 follow-ups
        slice_cost = 0.1 * 12  # at most 10 new rows plus a tool row run
        assert all(seconds <= 5 + slice_cost for seconds in elapsed[:-1])
        assert all(b > a for a, b in zip(cursors, cursors[1:]))  # no two yields on the same rows
        lines = [line for line in caplog.messages if line.startswith("LCM compaction stop: reason=deadline_yield")]
        assert lines and all(" ingest=walk:" in line and ",slices:" in line for line in lines)
        assert any("check=between_slices" in line for line in caplog.messages)
    assert Counter(_digests(stored_rows(engine))) == Counter(_digests(view))
