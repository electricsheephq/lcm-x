"""#3202, the failed-attempt class: nothing a failed covered-messages attempt writes reaches state that a later ordinary
pass reads, unless its leaf is stored. One call at most, a rest after it, and main keeps its time."""

from contextvars import ContextVar
from copy import deepcopy
import logging
import sqlite3
import sys
import threading
import time
import types

import pytest

import hermes_lcm.compaction as lcm_compaction
import hermes_lcm.engine as lcm_engine
import hermes_lcm.escalation as escalation
import hermes_lcm.host_uid as host_uid
import hermes_lcm.identity_anchor as identity_anchor
import hermes_lcm.store_complete as store_complete
from hermes_lcm.engine import LCMEngine, _summary_part_text
from tests.invariants.test_covered_aside_narrow_form import _Clock, _fresh_pass, _long_tail, _rv_make
from tests.invariants.test_covered_messages_aside import _ends_as_main, _seed
from tests.invariants.test_issue_2815_uid_restart import _open
from tests.test_host_uid_shadow import _state_db
from tests.test_issue_581_582_store_complete_survival import _covered, _rows, _stage

SUMMARY = "Earlier turns.\nExpand for details about: turns"
KINDS = ["hang", "provider-error", "empty-reply", "not-shorter", "config-error", "quota-error", "context-length",
         "binding-changes", "publication-refused", "publication-locked"]
ERRORS = {"provider-error": "provider unavailable", "config-error": "Error code: 404 - model not found: m1",
          "quota-error": "Error code: 429 - rate limit exceeded", "context-length": "maximum context length exceeded"}
MODULES = (escalation, lcm_compaction, store_complete, identity_anchor, host_uid)
ESCALATION_INVOKE = escalation._invoke_summary_llm
# The four allowed differences: the identity-anchor memo, the warn-once sets, the pre-leaf SQL trace with the
# connection wrappers it takes off when a call starts, and the rest itself.
ALLOWED = ("engine._identity_anchor_text_memo", "engine._hidden_backlog_unknown_warned",
           "engine._open_tool_group_cut_logged", "engine._contiguity_hole_logged", "engine._unattributed_leaf_warned",
           "engine._foreground_budget.pre_leaf", "engine._thread_context.foreground_budget.pre_leaf",
           "engine._covered_aside_brake",
           *(f"engine.{owner}.{field}" for owner in ("_store", "_dag", "_lifecycle", "_host_rewrite_store",
                                                      "_legacy_conversation_ids_store")
             for field in ("_conn", "_write_lock", "_db_lock", "_lock", "_transaction_owner._lock")))


@pytest.fixture
def clock(monkeypatch):
    fake = _Clock()
    monkeypatch.setattr(time, "monotonic", fake)
    return fake


def _one_route(path, **extra):
    """The first reproduction: survival fit on, one route, the shipped 120 s call timeout."""
    _state_db(path, [("S", None, None)])
    settings = dict(fresh_tail_count=2, leaf_chunk_tokens=300, survival_fit=True, dynamic_leaf_chunk_enabled=False,
                    dynamic_leaf_chunk_max=300, temporal_rollups_enabled=False, embeddings_enabled=False,
                    summary_model="m1", summary_timeout_ms=120_000, l3_truncate_tokens=300)
    return _open(path, **{**settings, **extra})


def _value(obj, seen):
    """``obj`` by value, as deep as the objects go. An object met again is named by where it was met first."""
    if isinstance(obj, (str, bytes, int, float, bool, type(None))):
        return obj
    if id(obj) in seen:
        return seen[id(obj)]
    seen[id(obj)] = ("seen", type(obj).__name__)
    seen.setdefault(None, []).append(obj)  # kept alive: an id is not reused within one snapshot
    if isinstance(obj, ContextVar):
        return ("cv", _value(obj.get(None), seen))
    if isinstance(obj, threading.local):
        return ("o", "local", _value(dict(vars(obj)), seen))
    if isinstance(obj, dict):
        return ("d", {repr(key): _value(item, seen) for key, item in obj.items()})
    if isinstance(obj, (list, tuple)):
        return (type(obj).__name__, [_value(item, seen) for item in obj])
    if isinstance(obj, (set, frozenset)):
        return ("s", sorted(map(repr, obj)))
    if hasattr(obj, "__dict__") and (type(obj).__module__ or "").startswith(("hermes_lcm", "types")):
        return ("o", type(obj).__name__, _value(vars(obj), seen))
    return ("ref", type(obj).__name__, id(obj))


def _state(engine):
    """The engine, its selection cache, and the module-level state of the five modules, found by walking them. Each
    engine field is read at its own name; met again elsewhere (a binding check, a refusal snapshot) it is named."""
    seen = {id(engine): ("engine",)}
    # Sorted, the pass's budget and the thread's context last: the pre-leaf SQL trace reaches the stores too.
    fields = dict(sorted(vars(engine).items(), key=lambda item: (item[0] in ("_foreground_budget", "_thread_context"),
                                                                  item[0])))
    for name, value in fields.items():
        seen.setdefault(id(value), ("field", name))
    snapshot = {}
    for name, value in fields.items():
        if seen.get(id(value)) == ("field", name):
            del seen[id(value)]
        snapshot[f"engine.{name}"] = _value(value, seen)
    cache = engine._active_leaf_budget_cache()
    snapshot["cache"] = _value(vars(cache) if cache else None, seen)
    for module in MODULES:
        state = {name: value for name, value in vars(module).items()
                 if not name.startswith("__") and not callable(value) or isinstance(value, threading.local)}
        snapshot[module.__name__] = _value(state, seen)
    return snapshot


def _diff(before, after, path):
    if before == after:
        return
    if (isinstance(before, tuple) and isinstance(after, tuple) and before[:1] == after[:1]
            and before[:1] in (("d",), ("o",), ("cv",)) and len(before) == len(after)):
        if before[0] == "d":
            for key in before[1].keys() | after[1].keys():
                yield from _diff(before[1].get(key, "<missing>"), after[1].get(key, "<missing>"),
                                 f"{path}.{key.strip(chr(39))}")
            return
        if before[:2] == after[:2] or before[0] == "cv":
            yield from _diff(before[-1], after[-1], path)
            return
    yield path


def _differences(before, after):
    return {path for key in before.keys() | after.keys() for path in _diff(before.get(key), after.get(key), key)}


class _Attempt:
    """The provider seam of the real escalation code: inside the attempt each kind fails as named; main is answered."""

    def __init__(self, monkeypatch, clock, kind):
        self.kind, self.clock, self.inside, self.calls, self.binding_changed = kind, clock, [], [], False
        self.records = []
        choose, retry, build = (LCMEngine._choose_covered_leaf, LCMEngine._retry_covered_leaf,
                                LCMEngine._build_leaf_publication)
        changed = LCMEngine._compress_binding_changed
        attempt = self

        def choosing(engine, *args):
            attempt.inside.append(True)
            try:
                return choose(engine, *args)
            finally:
                attempt.inside.pop()
                attempt.binding_changed = False

        def retrying(engine, *args):
            before = _state(engine)
            got = None
            try:
                got = retry(engine, *args)
                return got
            finally:
                attempt.records.append((got, before, _state(engine)))

        def building(engine, state, leaf, *args):
            if leaf.aside_count and attempt.kind == "publication-refused":
                return "break", None
            if leaf.aside_count and attempt.kind == "publication-locked":
                raise sqlite3.OperationalError("database is locked")
            return build(engine, state, leaf, *args)

        monkeypatch.setattr(LCMEngine, "_choose_covered_leaf", choosing)
        monkeypatch.setattr(LCMEngine, "_retry_covered_leaf", retrying)
        monkeypatch.setattr(LCMEngine, "_build_leaf_publication", building)
        monkeypatch.setattr(LCMEngine, "_compress_binding_changed",
                            lambda engine: attempt.binding_changed or changed(engine))
        monkeypatch.setattr(lcm_engine, "summarize_with_escalation", escalation.summarize_with_escalation)
        monkeypatch.setattr(escalation, "_invoke_summary_llm", self.provider)

    def provider(self, prompt, max_tokens, model="", timeout=None, reasoning_effort=""):
        self.calls.append(("attempt" if self.inside else "main", model, timeout))
        if not self.inside or self.kind in ("publication-refused", "publication-locked", "answers"):
            return SUMMARY
        if self.kind == "hang":
            self.clock.offset += escalation._summary_call.stream_deadline - time.monotonic()
            raise TimeoutError("auxiliary stream timed out at the host compression deadline")
        if self.kind == "empty-reply":
            return ""
        if self.kind == "not-shorter":
            return prompt + prompt
        if self.kind == "binding-changes":
            self.binding_changed = True
            return SUMMARY
        raise RuntimeError(ERRORS[self.kind])


@pytest.mark.parametrize("kind", KINDS)
def test_a_failed_attempt_leaves_no_trace(tmp_path, monkeypatch, clock, kind):
    """Before and after a failed attempt, by value: the whole engine (its budget, estimates, spend guard and circuit
    included), the selection cache and the module state of escalation, compaction, store_complete, identity_anchor
    and host_uid. Only the four allowed differences remain."""
    attempt = _Attempt(monkeypatch, clock, kind)
    engine = _one_route(tmp_path)
    try:
        view, _ = _seed(engine)
        _fresh_pass(engine, view)
    finally:
        engine.shutdown()
    assert [who for who, _, _ in attempt.calls].count("attempt") == 1, attempt.calls
    tried = [(before, after) for got, before, after in attempt.records if got is None]
    assert tried and len(tried) == len(attempt.records)
    for before, after in tried:
        changed = _differences(before, after)
        assert not sorted(path for path in changed if not path.startswith(ALLOWED))
        assert "engine._covered_aside_brake" in {path.split(".conv")[0] for path in changed}  # the rest started


@pytest.mark.parametrize("kind", ["hang", "provider-error"])
def test_a_failed_attempt_leaves_no_trace_from_the_host_call(tmp_path, monkeypatch, clock, kind):
    """The same comparison with the provider stubbed one level lower, at the host's ``call_llm``: the summary call's
    own parsing, its thread-local and the route-info memo of escalation run as in production."""
    attempt = _Attempt(monkeypatch, clock, kind)
    monkeypatch.setattr(escalation, "_invoke_summary_llm", ESCALATION_INVOKE)  # the real one, down to call_llm

    def call_llm(**kwargs):
        attempt.calls.append(("attempt" if attempt.inside else "main", kwargs.get("model", ""), kwargs.get("timeout")))
        if kind == "hang":
            clock.offset += escalation._summary_call.stream_deadline - time.monotonic()
            raise TimeoutError("auxiliary stream timed out at the host compression deadline")
        raise RuntimeError(ERRORS[kind])

    monkeypatch.setitem(sys.modules, "agent.auxiliary_client", types.SimpleNamespace(call_llm=call_llm))
    engine = _one_route(tmp_path)
    try:
        view, _ = _seed(engine)
        _fresh_pass(engine, view)
    finally:
        engine.shutdown()
    assert [who for who, _, _ in attempt.calls].count("attempt") == 1, attempt.calls
    assert attempt.records
    for got, before, after in attempt.records:
        assert got is None
        assert not sorted(path for path in _differences(before, after) if not path.startswith(ALLOWED))


@pytest.mark.parametrize("used", [22, 23, 24])
@pytest.mark.parametrize("chat", ["one-route", "long-tail"])
def test_after_a_failed_attempt_the_next_passes_are_main_s(tmp_path, monkeypatch, clock, chat, used):
    """Both reproductions, the attempt's call hanging to the deadline: with 22, 23 or 24 of 24 spend slots used, the
    pass, and the next two with the covered head removed in between, equal main's."""
    attempt = _Attempt(monkeypatch, clock, "hang")

    def run(path):
        if chat == "one-route":
            engine = _one_route(path)
            view, _ = _seed(engine)
        else:
            _state_db(path, [("S", None, None)])
            engine, view, _ = _long_tail(path)
        engine._summary_spend_guard._calls = [time.monotonic()] * used
        trail = []
        for step in range(3):
            view = _fresh_pass(engine, view)
            trail.append((view, engine._last_compression_status, engine._last_compression_noop_reason,
                          engine._last_threshold_full_sweep.get("stop_reason"), len(engine._dag.get_session_nodes("S")),
                          engine.should_compress(engine.threshold_tokens + 1),
                          engine._summary_spend_guard.remaining(), engine._summary_circuit_breaker.allows("m1"),
                          {route: len(samples) for route, samples in engine._foreground_estimates.calls.items()}))
            engine.note_turn_complete()
            if step == 0:
                view = [row for row in view if "old covered" not in str(row.get("content"))]
        return engine, trail

    _ends_as_main(tmp_path, monkeypatch, run)
    called = [call for call in attempt.calls if call[0] == "attempt"]
    assert called if used == 22 else not called  # with one slot or none left, the last call is main's


@pytest.mark.parametrize("shape", ["fallback-route", "level-2", "rescue-chunk", "level-3-after-the-call",
                                   "small-source-whole"])
def test_an_attempt_makes_one_call(tmp_path, monkeypatch, clock, shape):
    """A failed attempt makes one provider call: no second route, no level 2, no rescue, and no level-3 text after
    it. The rule that a small source is stored whole stays: one call whose reply is not shorter stores it whole."""
    kind = {"fallback-route": "provider-error", "level-2": "empty-reply", "rescue-chunk": "context-length",
            "level-3-after-the-call": "provider-error", "small-source-whole": "not-shorter"}[shape]
    attempt = _Attempt(monkeypatch, clock, kind)
    if shape == "rescue-chunk":  # a smaller chunk can be tried after a context-length refusal
        monkeypatch.setattr(lcm_engine, "_LEAF_RESCUE_FLOOR_TOKENS", 50)
    if shape == "level-3-after-the-call":
        _state_db(tmp_path, [("S", None, None)])
        engine, view, _ = _long_tail(tmp_path)  # no survival fit: a level-3 text would be stored
    else:
        engine = _one_route(tmp_path, **({"summary_fallback_models": ["m2"]} if shape == "fallback-route" else {}),
                            **({"l3_truncate_tokens": 600, "leaf_chunk_tokens": 1200, "dynamic_leaf_chunk_max": 1200}
                               if shape == "small-source-whole" else {}))  # an unclipped 707-token source
        view, ids = _seed(engine)
    try:
        _fresh_pass(engine, view)
        assert [who for who, _, _ in attempt.calls].count("attempt") == 1, attempt.calls
        acted = [got is not None for got, _, _ in attempt.records]
        assert acted == [shape == "small-source-whole"], acted
        if shape == "small-source-whole":
            assert _covered(engine) == ids[:6]
    finally:
        engine.shutdown()


def _accounting(engine):
    breaker = engine._summary_circuit_breaker
    return (list(engine._summary_spend_guard._calls), dict(engine._foreground_estimates.calls),
            dict(breaker._failures), dict(breaker._open_until), dict(breaker._route_state))


@pytest.mark.parametrize("arm", ["failed-attempt", "stored-attempt", "ordinary-leaf"])
def test_the_shared_accounting_moves_only_with_a_stored_leaf(tmp_path, monkeypatch, clock, arm):
    """A failed attempt leaves the shared spend guard, circuit and estimates as they were; a stored attempt leaves them
    as main's ordinary leaf does: one spend slot at the call's time, one route sample, no circuit event but success."""
    attempt = _Attempt(monkeypatch, clock, "provider-error" if arm == "failed-attempt" else "answers")
    engine = _one_route(tmp_path)
    try:
        view, ids = _seed(engine)
        if arm == "ordinary-leaf":
            view = [view[0], *view[2:]]  # the covered message is not shown: main stores the first choice itself
        before = _accounting(engine)
        started = time.monotonic()
        _fresh_pass(engine, view)
        guard, estimates, failures, open_until, routes = _accounting(engine)
        acted = [got is not None for got, _, _ in attempt.records]
        if arm == "failed-attempt":
            assert (guard, estimates, failures, open_until, routes) == before and acted == [False]
            return
        assert acted == ([True] if arm == "stored-attempt" else [False]) and _covered(engine) == ids[:6]
        assert guard == [pytest.approx(started, abs=1.0)] and before[0] == []
        assert {route: len(samples) for route, samples in estimates.items()} == {"m1": 1}
        assert failures == {} and open_until == {} and set(routes) <= {"m1"}
    finally:
        engine.shutdown()


def test_the_rest_follows_any_attempt_that_called_and_stored_nothing(tmp_path, monkeypatch, clock, caplog):
    """An accepted summary whose publication is refused starts the rest too. It lasts the longer of the circuit's
    cooldown and the spend guard's window, also with no cooldown; one warning line says the call is not counted."""
    caplog.set_level(logging.WARNING)
    attempt = _Attempt(monkeypatch, clock, "publication-refused")
    engine = _one_route(tmp_path, summary_circuit_breaker_cooldown_seconds=0)
    try:
        view, _ = _seed(engine)
        _fresh_pass(engine, view)
        assert [who for who, _, _ in attempt.calls].count("attempt") == 1
        rest = engine._covered_aside_brake[engine._hold_conversation_key()] - time.monotonic()
        assert 599 < rest <= 600 and engine._covered_aside_rests()
        lines = [r for r in caplog.records if "is not counted" in r.getMessage()]
        assert len(lines) == 1 and lines[0].levelno == logging.WARNING
        engine._rest_covered_aside("another conversation")
        clock.offset += 601
        assert not engine._covered_aside_rests()
        engine._rest_covered_aside("a third conversation")
        assert set(engine._covered_aside_brake) == {"a third conversation"}  # an expired rest goes when one is written
    finally:
        engine.shutdown()


@pytest.mark.parametrize("cooldown,window", [(None, None), (0, 5)], ids=["shipped", "short-cooldown-and-window"])
def test_uncounted_calls_stay_within_six_an_hour(tmp_path, monkeypatch, clock, cooldown, window):
    """The spend bound, measured with the engine's own gate and rest: a failed attempt through the real code, then a
    pass every 50 s for two hours in which every attempt the gate lets in makes its one call and stores nothing. In
    any hour at most six such calls, none of them in the shared spend guard, whatever the two settings are."""
    attempt = _Attempt(monkeypatch, clock, "provider-error")
    engine = _one_route(tmp_path)
    try:
        if window is not None:
            engine._summary_circuit_breaker.cooldown_seconds, engine._summary_spend_guard.window_seconds = cooldown, window
        view, _ = _seed(engine)
        _fresh_pass(engine, view)
        starts = [time.monotonic()] * [who for who, _, _ in attempt.calls].count("attempt")
        key = engine._hold_conversation_key()
        for _ in range(int(7200 / 50)):
            clock.offset += 50
            if not engine._covered_aside_rests():  # the gate lets an attempt in; its one call fails
                starts.append(time.monotonic())
                engine._rest_covered_aside(key)
        assert starts[:1] and max(sum(1 for t in starts if s <= t < s + 3600) for s in starts) == 6
        assert engine._summary_spend_guard._calls == []
    finally:
        engine.shutdown()


def test_a_hung_attempt_leaves_main_s_own_call_its_time(tmp_path, monkeypatch, clock):
    """The time bound, measured on a chat where main still summarises its own first choice after the attempt (the
    retry is entered with "next"): the attempt's call keeps back main's usual call time, and main's call is made."""
    attempt = _Attempt(monkeypatch, clock, "hang")
    entered = []
    retry = LCMEngine._retry_covered_leaf

    def entering(engine, state, leaf, action, *args):
        entered.append((action, state.budget.estimate(engine._primary_summary_route()),
                        state.budget.usable_deadline - time.monotonic()))
        return retry(engine, state, leaf, action, *args)

    monkeypatch.setattr(LCMEngine, "_retry_covered_leaf", entering)
    engine, view = _rv_chat(tmp_path, 111)  # the second review's chat 111: main alone makes one call in pass 2
    try:
        for _ in range(3):
            if any(who == "attempt" for who, _, _ in attempt.calls):
                break
            view = _fresh_pass(engine, view)
            engine.note_turn_complete()
        timeouts = [(who, timeout) for who, _, timeout in attempt.calls]
        first = next(i for i, (who, _) in enumerate(timeouts) if who == "attempt")
        action, estimate, left = entered[-1]
        assert action == "next"
        # The attempt's call keeps back main's usual call time and a second; main's own call is made with that time.
        assert timeouts[first][1] == pytest.approx(left - estimate - 1, abs=0.5), (timeouts, entered)
        assert [who for who, _ in timeouts[first + 1:]] == ["main"], timeouts
        assert timeouts[first + 1][1] >= estimate, (timeouts, entered)
    finally:
        engine.shutdown()


def test_a_stored_write_that_fails_leaves_no_trace(tmp_path, monkeypatch, clock, caplog):
    """The attempt's leaf is summarised and published, and its write in the caller hits a locked database: nothing is
    stored, the shared spend guard, circuit and estimates (finalize included) are as before, and the retry rests."""
    caplog.set_level(logging.WARNING)
    attempt = _Attempt(monkeypatch, clock, "answers")
    publish = LCMEngine._publish_leaf_node

    def locked(engine, *args, **kwargs):
        if attempt.records and attempt.records[-1][0] is not None:
            raise sqlite3.OperationalError("database is locked")
        return publish(engine, *args, **kwargs)

    monkeypatch.setattr(LCMEngine, "_publish_leaf_node", locked)
    engine = _one_route(tmp_path)
    try:
        view, _ = _seed(engine)
        before, nodes, finalize = _accounting(engine), len(engine._dag.get_session_nodes("S")), []
        finalize[:] = engine._foreground_estimates.finalize
        _fresh_pass(engine, view)
        assert [got is not None for got, _, _ in attempt.records] == [True]
        assert _accounting(engine) == before and engine._foreground_estimates.finalize == finalize
        assert len(engine._dag.get_session_nodes("S")) == nodes and engine._covered_aside_rests()
        assert len([r for r in caplog.records if "is not counted" in r.getMessage()]) == 1
    finally:
        engine.shutdown()


@pytest.mark.parametrize("setting", ["extraction_enabled", "assertion_extraction_enabled"])
def test_no_attempt_while_extraction_or_assertions_are_on(tmp_path, monkeypatch, clock, setting):
    """Extraction and assertion scheduling run inside the summary step and could call a model or write before the
    attempt's leaf is stored: the retry stays out while either is on."""
    attempt = _Attempt(monkeypatch, clock, "answers")
    entered = []
    choose = LCMEngine._choose_covered_leaf
    monkeypatch.setattr(LCMEngine, "_choose_covered_leaf", lambda engine, *a: entered.append(1) or choose(engine, *a))
    monkeypatch.setattr(LCMEngine, "_run_pre_compaction_extraction", lambda engine, *a, **k: None)
    monkeypatch.setattr(LCMEngine, "_schedule_pre_compaction_assertions", lambda engine, *a, **k: None)
    engine = _one_route(tmp_path)
    setattr(engine._config, setting, True)
    try:
        view, _ = _seed(engine)
        _fresh_pass(engine, view)
        assert attempt.records and not entered
    finally:
        engine.shutdown()


def _rv_chat(path, seed):
    case = _rv_make(seed)
    _state_db(path, [("S", None, None)])
    engine = _open(path, survival_fit=False, dynamic_leaf_chunk_enabled=False,
                   dynamic_leaf_chunk_max=case["cfg"]["leaf_chunk_tokens"], temporal_rollups_enabled=False,
                   embeddings_enabled=False, **case["cfg"])
    engine.ingest(deepcopy(case["flat"]))
    ids = [row["store_id"] for row in _rows(engine)]
    _stage(engine, 0, ids[:case["k"]])
    engine._last_compacted_store_id = ids[case["k"] - 1]
    return engine, [{"role": "user", "content": _summary_part_text(engine._summary_frontier_nodes()[0])},
                    *deepcopy(case["view"])]
