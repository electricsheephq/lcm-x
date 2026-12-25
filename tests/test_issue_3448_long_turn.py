"""#3448: one long turn with a failing summary service keeps its chat.

Hermes allows three compactions in a turn, ordinary ones included, and gives them back only when the provider's own
count falls below the threshold (agent/turn_preflight.py, agent/turn_usage.py, agent/turn_overflow.py in v1.0.8).
A fourth need closes the chat without asking the engine. ``Host`` below plays exactly that rule.
"""

import re
from collections import Counter
from copy import deepcopy

import pytest

from hermes_lcm.tokens import count_messages_tokens
from tests.behaviour.catchup_grid_runner import _covered_rows
from tests.harness.engine import engine_context, stored_rows
from tests.harness.messages import assistant, call, prose, tool, user
from tests.harness.provider import ScriptedSummarizer, pin_char_counter
from tests.invariants.test_issue_1508_pending_predecessor import register
from tests.test_issue_2877_cumulative_notice import _calls

WINDOW, FIXED = 128_000, 12_000


@pytest.fixture(autouse=True)
def char_counter(monkeypatch):
    pin_char_counter(monkeypatch)


@pytest.fixture
def service(monkeypatch):
    return ScriptedSummarizer("outage").install(monkeypatch)


class Host:
    """One chat on Hermes: the pass limit of a turn, the provider's count and its refusal."""

    def __init__(self, engine, *, system=True, fixed=FIXED, reports=True):
        self.engine, self.fixed, self.reports = engine, fixed, reports
        self.view = [{"role": "system", "content": "system prompt"}] if system else []
        self.said, self.passes, self.uid, self.turns = [], [], 0, 0

    def size(self):
        return count_messages_tokens(self.view) + self.fixed

    def add(self, *rows):
        for row in rows:
            self.uid += 1
            row = {**row, "message_uid": f"u{self.uid:05d}", "timestamp": 1_790_000_000 + self.uid}
            self.view.append(row)
            self.said.append(row)

    def request(self):
        """The provider answers and counts, or refuses. False: Hermes ends the turn and closes the chat."""
        size = self.size()
        if size > WINDOW:
            return False
        if self.reports:
            self.engine.update_from_response({"prompt_tokens": size, "completion_tokens": 1, "total_tokens": size + 1})
            if self.attempts and self.changed and size < self.engine.threshold_tokens:
                self.attempts = 0
        self.changed = False
        return True

    def compact(self):
        size = self.size()
        if self.attempts >= 3 or not self.engine.should_compress(size):
            return
        self.attempts += 1
        before = deepcopy(self.view)
        out = self.engine.compress(self.view, current_tokens=size)
        waiting, unnamed = out_of_view(self.engine, out)
        self.passes.append({"before": before, "after": deepcopy(out), "waiting": waiting, "unnamed": unnamed,
                            "leaves": self.engine._last_compress_leaves[1]})
        self.changed = out != before
        self.view = list(out)
        if self.changed:
            self.engine.last_prompt_tokens = -1

    def turn(self, steps, *, chars=38_000, parallel=1, fails=False):
        self.attempts, self.changed = 0, False
        self.turns += 1
        t = self.turns
        self.question = f"Question {t}: please check every file. " + prose(300, seed=t)
        self.add(user(self.question))
        for i in range(steps):
            if not self.request():
                return False
            ids = [f"t{t}-s{i}-c{j}" for j in range(parallel)]
            self.add(assistant(f"Turn {t}, step {i}.", calls=[call(x) for x in ids]),
                     *(tool(x, prose(chars, seed=1000 * t + 10 * i + j)) for j, x in enumerate(ids)))
            self.compact()
        if not self.request():
            return False
        if not fails:
            self.add(assistant(f"Answer {t}."))
            self.engine.ingest(self.view)
            self.engine.note_turn_complete()
        return True


def _key(row):
    """A tool result by its call (a large one is stored as a file reference), any other row by its text."""
    return ("tool", row["tool_call_id"]) if row["role"] == "tool" else (row["role"], row["content"])


def out_of_view(engine, view):
    """Stored rows neither in the list nor under a summary in it, and those of them that the note does not name."""
    shown, nodes, named = set(), set(), []
    for row in view:
        text = row["content"] if isinstance(row.get("content"), str) else ""
        if row["role"] == "system":
            at = -1 if "(store ids -..-)" in text else text.find("[LCM survival fit: ")
            named = [(a, b) for a, b, how in _calls(text[at:]) if how["session_id"] == engine._session_id] if at >= 0 else []
            continue
        end, ids = engine._verified_lcm_summary_prefix(text) if row["role"] == "user" else (None, ())
        nodes.update(ids if end is not None else ())
        rest = engine._generated_context_carrier_remainder(row) if end is not None else None
        shown.add(_key(row if rest is None else {**row, "content": rest}))
    covered = _covered_rows(engine, nodes)
    waiting = [row["store_id"] for row in stored_rows(engine)
               if row["role"] != "system" and _key(row) not in shown and row["store_id"] not in covered]
    return waiting, [i for i in waiting if not any(a <= i <= b for a, b in named)]


def dropped(entry):
    kept = {row.get("message_uid") for row in entry["after"]}
    return [row for row in entry["before"] if row["role"] != "system" and row.get("message_uid") not in kept]


def pairs(view):
    calls = Counter(c["id"] for row in view for c in row.get("tool_calls") or [])
    return calls, Counter(row["tool_call_id"] for row in view if row["role"] == "tool")


def assert_nothing_lost(engine, host):
    stored = Counter(_key(row) for row in stored_rows(engine) if row["role"] != "system")
    assert stored == Counter(_key(row) for row in host.said)


@pytest.mark.parametrize("steps, chars", [(14, 38_000), (45, 38_000), (90, 7_000)])
@pytest.mark.parametrize("system", [True, False], ids=["system-row", "no-system-row"])
def test_a_long_turn_without_summaries_is_answered(tmp_path, service, steps, chars, system):
    with engine_context(tmp_path, window=WINDOW) as engine:
        host = Host(engine, system=system)
        assert host.turn(steps, chars=chars), "the provider refused and all three passes of the turn were used up"
        cuts = [entry for entry in host.passes if dropped(entry)]
        assert cuts and not any(entry["leaves"] for entry in host.passes)
        for entry in host.passes:
            calls, results = pairs(entry["after"])
            assert calls == results and set(calls.values()) <= {1}
            # the running question stays as it was typed, and so does the newest step
            assert host.question in [row["content"] for row in entry["after"] if row["role"] == "user"]
            assert entry["after"][-2:] == entry["before"][-2:]
        for entry in cuts:
            assert count_messages_tokens(entry["after"]) + FIXED < engine.threshold_tokens
        assert_nothing_lost(engine, host)


def test_every_message_that_leaves_keeps_its_pointer(tmp_path, service):
    """The provider reports its count, so the new cut runs: each row out of view is named in the note."""
    with engine_context(tmp_path, window=WINDOW) as engine:
        host = Host(engine)
        assert host.turn(3) and host.turn(45) and host.turn(2)
        for entry in host.passes:
            assert entry["unnamed"] == []
        assert max(len(entry["waiting"]) for entry in host.passes) >= 60, "the case needs many rows out of view"
        assert_nothing_lost(engine, host)


@pytest.mark.parametrize("fixed, before, steps", [(FIXED, 0, 9), (60_000, 1, 2)], ids=["long-turn", "turn-inside-the-tail"])
def test_a_second_pass_just_over_the_threshold_makes_room_too(tmp_path, service, fixed, before, steps):
    """The list still fits the window here, so the ordinary fit leaves it alone; only the headroom is missing."""
    with engine_context(tmp_path, window=WINDOW) as engine:
        host = Host(engine, fixed=fixed)
        for _ in range(before):
            assert host.turn(2)
        assert host.turn(steps - 1, fails=True) and not host.passes
        host.add(assistant("One more.", calls=[call("more")]), tool("more", prose(38_000, seed=7)))
        size = host.size()
        assert engine.threshold_tokens <= size < WINDOW * 0.85 - 2_000
        asked = [row["content"] for row in host.view].index(host.question)
        assert (engine._fresh_tail_start(host.view) < asked) is bool(before)
        engine._passes_over_threshold = 1
        out = engine.compress(host.view, current_tokens=size)
        assert count_messages_tokens(out) + fixed < engine.threshold_tokens
        assert host.question in [row["content"] for row in out] and out[-2:] == host.view[-2:]
        assert pairs(out)[0] == pairs(out)[1]


def test_the_first_pass_over_the_threshold_drops_nothing(tmp_path, service):
    with engine_context(tmp_path, window=WINDOW) as engine:
        host = Host(engine)
        assert host.turn(45)
        assert len(host.passes) >= 2 and not dropped(host.passes[0]) and dropped(host.passes[1])


def test_without_a_reported_size_no_step_leaves(tmp_path, service):
    with engine_context(tmp_path, window=WINDOW) as engine:
        host = Host(engine, reports=False)
        host.turn(45)
        assert len(host.passes) == 3 and not any(dropped(entry) for entry in host.passes)


def _one_pass_over(engine, host, steps=9):
    host.turn(steps, fails=True)
    assert len(host.passes) == 1 and not dropped(host.passes[0])
    assert engine._passes_over_threshold == 1


def _below(engine, host):
    engine.update_from_response({"prompt_tokens": engine.threshold_tokens - 1})


def _turn_end(engine, host):
    engine.on_turn_complete(host.view, usage={}, turn_id="t")


def _reply_stored(engine, host):
    engine.note_turn_complete()


def _failed_turn_then_next(engine, host):
    engine.note_turn_started()


def _new_chat(engine, host):
    engine.on_session_start("S2", platform="cli", context_length=WINDOW)


def _chat_reset(engine, host):
    engine.on_session_reset()


def _same_chat_again(engine, host):
    engine.on_session_start("S", platform="cli", context_length=WINDOW)


@pytest.mark.parametrize("event", [_below, _turn_end, _reply_stored, _failed_turn_then_next, _new_chat, _chat_reset,
                                   _same_chat_again])
def test_the_count_goes_back_to_zero(tmp_path, service, event):
    with engine_context(tmp_path, window=WINDOW) as engine:
        host = Host(engine)
        _one_pass_over(engine, host)
        event(engine, host)
        assert engine._passes_over_threshold == 0


def test_the_host_reports_both_ends_of_a_turn(tmp_path, monkeypatch):
    """Through the registered hooks: the next turn's start is the only sign of a turn that ended in an error."""
    ctx = register(tmp_path, monkeypatch)
    try:
        ctx.engine.on_session_start("S", platform="cli", context_length=WINDOW, conversation_id="conv")
        turn = {"session_id": "S", "turn_id": "t", "platform": "cli", "conversation_history": [user("Hello.")]}
        for hook in ("pre_llm_call", "post_llm_call"):
            ctx.engine._passes_over_threshold = 2
            ctx.hooks[hook](**turn)
            assert ctx.engine._passes_over_threshold == 0, hook
    finally:
        ctx.engine.shutdown()


def test_a_count_at_the_threshold_keeps_the_count(tmp_path, service):
    with engine_context(tmp_path, window=WINDOW) as engine:
        _one_pass_over(engine, Host(engine))
        engine.update_from_response({"prompt_tokens": engine.threshold_tokens})
        engine.update_from_response({})  # no usage: says nothing about the size
        assert engine._passes_over_threshold == 1


@pytest.mark.parametrize("session", ["S", "S2"], ids=["in-place", "new-session-id"])
def test_a_compaction_of_the_same_chat_keeps_the_count(tmp_path, service, session):
    with engine_context(tmp_path, window=WINDOW) as engine:
        host = Host(engine)
        _one_pass_over(engine, host)
        engine.on_session_start(session, platform="cli", context_length=WINDOW, boundary_reason="compression",
                                old_session_id="S")
        assert engine._passes_over_threshold == 1


@pytest.mark.parametrize("kind", [{"force": True}, {"bypass_cooldown": True}, {"current_tokens": 50_000}],
                         ids=["manual", "after-a-refusal", "below-the-threshold"])
def test_only_an_ordinary_pass_over_the_threshold_counts(tmp_path, service, kind):
    with engine_context(tmp_path, window=WINDOW) as engine:
        host = Host(engine)
        _one_pass_over(engine, host)
        engine.compress(host.view, **{"current_tokens": host.size(), **kind})
        assert engine._passes_over_threshold == 1


def test_passes_that_store_a_summary_never_count(tmp_path, service):
    service.mode = "healthy"
    with engine_context(tmp_path, window=WINDOW) as engine:
        host = Host(engine)
        counted = []
        count_pass = engine._count_pass_over_threshold

        def observe(*args, **kwargs):
            counted.append((engine._passes_over_threshold, count_pass(*args, **kwargs), engine._passes_over_threshold))
            return counted[-1][1]

        engine._count_pass_over_threshold = observe
        assert host.turn(45)
        assert len(counted) > 3 and set(counted) == {(0, False, 0)}
        assert all(entry["leaves"] for entry in host.passes)


def test_a_pass_that_merged_summaries_does_not_count(tmp_path, service, monkeypatch):
    """The service works, but the pass had time for the merge only and stored no new first-level summary."""
    with engine_context(tmp_path, window=WINDOW) as engine:
        host = Host(engine)
        _one_pass_over(engine, host)

        def merged_only(messages, **kwargs):
            engine._foreground_budget.progress = "condensation"
            return messages

        monkeypatch.setattr(engine, "_compress_impl", merged_only)
        out = engine.compress(host.view, current_tokens=host.size())
        assert engine._passes_over_threshold == 1 and len(out) == len(host.view)


def test_a_helper_on_the_same_engine_leaves_the_count_alone(tmp_path, service):
    with engine_context(tmp_path, window=WINDOW) as engine:
        _one_pass_over(engine, Host(engine))
        engine._register_auxiliary_session("helper")
        engine.on_session_start("helper-child", platform="subagent", parent_session_id="helper")
        engine._mark_thread_context_stateless("helper-child")
        try:
            assert engine._bypasses_lcm_context_management()
            engine.note_turn_started()
            engine.note_turn_complete()
            engine.on_turn_complete([], usage={}, turn_id="h")
        finally:
            engine._clear_thread_context_stateless()
        assert engine._session_id == "S" and engine._passes_over_threshold == 1


@pytest.mark.parametrize("small_first", [False, True], ids=["only-step", "after-a-small-step"])
def test_one_step_larger_than_the_room_is_not_shortened_for_headroom(tmp_path, service, small_first):
    """No cut makes enough room: the second pass returns what a first one returns, the question included."""
    returned = []
    for passes_before in (0, 1):
        (tmp_path / str(passes_before)).mkdir()
        with engine_context(tmp_path / str(passes_before), window=WINDOW) as engine:
            host = Host(engine)
            ids = [f"c{i}" for i in range(10)]
            host.add(user("Please check every file."))
            if small_first:
                host.add(assistant("First.", calls=[call("s")]), tool("s", prose(4_000, seed=99)))
            host.add(assistant("One step.", calls=[call(x) for x in ids]),
                     *(tool(x, prose(39_000, seed=i)) for i, x in enumerate(ids)))
            assert engine.threshold_tokens <= host.size() <= WINDOW
            engine.update_from_response({"prompt_tokens": engine.threshold_tokens})
            engine._passes_over_threshold = passes_before
            out = engine.compress(host.view, current_tokens=host.size())
            returned.append(re.sub(r"\d{8}_\d{6}_(c\d_[0-9a-f]{12})_[0-9a-f]+", r"\1", repr(out)))  # the file's time and nonce
            assert engine._passes_over_threshold == passes_before + 1
    assert returned[0] == returned[1] and "Please check every file." in returned[1]


def test_the_summary_before_the_turn_stays(tmp_path, service):
    service.mode = "healthy"
    with engine_context(tmp_path, window=WINDOW) as engine:
        host = Host(engine)
        assert host.turn(12)
        head = [row for row in host.view if engine._is_context_summary_content(row.get("content"))]
        assert head
        service.mode = "outage"
        assert host.turn(30)
        assert any(dropped(entry) for entry in host.passes if not entry["leaves"])
        for entry in host.passes:
            if dropped(entry) and not entry["leaves"]:
                assert any(engine._is_context_summary_content(row["content"]) for row in entry["after"])
        assert_nothing_lost(engine, host)
