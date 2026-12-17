"""#3202, the failed-attempt class: a pass with a failed covered-messages attempt equals the same pass with no attempt,
at the return of ``compress`` and in every later pass. The attempt runs after main's own course; one call at most, a
rest from that call on, and its call within its own cap."""

import asyncio
from contextvars import ContextVar
from copy import deepcopy
import json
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
from tests.invariants.test_covered_messages_aside import _ends_as_main, _seed, _user
from tests.invariants.test_issue_2815_uid_restart import _open
from tests.test_host_uid_shadow import _state_db
from hermes_lcm.lifecycle_state import LifecyclePublicationConflictError
from hermes_lcm.tokens import count_messages_tokens
from tests.test_issue_581_582_store_complete_survival import _covered, _rows, _stage

SUMMARY = "Earlier turns.\nExpand for details about: turns"
KINDS = ["hang", "provider-error", "empty-reply", "not-shorter", "config-error", "quota-error", "context-length",
         "publication-refused", "publication-locked", "publication-conflict", "binding-changes", "cancelled",
         "select-exc", "prep-exc", "select-locked", "publication-ioerr", "gate-exc"]
# Exceptions forced inside the repair, at every pass it reaches that step: where, and what.
FORCED = {"select-exc": ("select", lambda: ValueError("forced in the repair's selection")),
          "select-locked": ("select", lambda: sqlite3.OperationalError("database is locked")),
          "prep-exc": ("prepare", lambda: RuntimeError("forced in the repair's preparation")),
          "gate-exc": ("gate", lambda: RuntimeError("forced in the repair's gate")),
          "publication-ioerr": ("publish", lambda: sqlite3.DatabaseError("disk I/O error"))}
NO_CALL = ("select-exc", "prep-exc", "select-locked", "gate-exc")  # forced before the attempt's call
ERRORS = {"provider-error": "provider unavailable", "config-error": "Error code: 404 - model not found: m1",
          "quota-error": "Error code: 429 - rate limit exceeded", "context-length": "maximum context length exceeded"}
MODULES = (escalation, lcm_compaction, store_complete, identity_anchor, host_uid)
ESCALATION_INVOKE = escalation._invoke_summary_llm
# The four allowed differences: the identity-anchor memo, the warn-once sets, the pre-leaf SQL trace with the
# connection wrappers it takes off when a call starts, and the rest itself.
ALLOWED = ("engine._identity_anchor_text_memo", "engine._hidden_backlog_unknown_warned",
           "engine._open_tool_group_cut_logged", "engine._contiguity_hole_logged", "engine._unattributed_leaf_warned",
           "engine._foreground_budget.pre_leaf", "engine._thread_context.foreground_budget.pre_leaf",
           "engine._covered_aside_brake", "engine._foreground_budget.covered_aside_called",  # the rest; the pass's marker
           # The repair's seconds, moved out of the pass's clock and named on the stop line.
           "engine._foreground_budget.t0", "engine._foreground_budget.covered_aside_seconds",
           # Not saved, as nothing reads them after the attempt's place: per-call flags, the pass's slot and cache.
           "engine._last_leaf_level_3_verbatim", "engine._last_leaf_content_filter_error",
           "engine._foreground_budget.slot_taken", "engine._foreground_budget.catchup", "cache",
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
        self.records, self.main_seconds, self.chosen, self.repairing, self.raised, self.figures = [], 0.0, False, False, 0, []
        self.slowed = 0
        choose, retry, build, publish = (LCMEngine._choose_covered_leaf, LCMEngine._retry_covered_leaf,
                                         LCMEngine._build_leaf_publication, LCMEngine._publish_selected_leaf)
        select, prepare, finish = (LCMEngine._select_leaf_candidate, LCMEngine._prepare_leaf_input,
                                   LCMEngine._finish_foreground_budget)
        changed, anchored = LCMEngine._compress_binding_changed, lcm_compaction.identity_anchor_enabled
        attempt = self

        def choosing(engine, *args):
            attempt.inside.append(True)
            try:
                got = choose(engine, *args)
                attempt.chosen = got is not None
                return got
            finally:
                attempt.inside.pop()
                attempt.binding_changed = False

        def retrying(engine, *args):
            before = _state(engine)
            got, attempt.repairing = None, True
            try:
                got = retry(engine, *args)
                return got
            finally:
                attempt.repairing = False
                attempt.records.append((got, before, _state(engine)))

        def selecting(engine, *args):
            if attempt.inside:
                attempt.force("select")
            return select(engine, *args)

        def preparing(engine, state, *args):
            if attempt.inside:
                attempt.force("prepare")
            got = prepare(engine, state, *args)
            if attempt.inside and attempt.kind == "slow-prep":  # less than one usual call time is left, but 15 s
                attempt.slowed += 1
                left = max(15.5, state.budget.estimate(engine._primary_summary_route()) - 1.0)
                attempt.clock.offset += state.budget.usable_deadline - time.monotonic() - left
            return got

        def finishing(engine, budget, *args, **kwargs):  # the stop line's figures: elapsed, pre, calls, finalize
            now, first, last = time.monotonic(), budget.first_call_started, budget.last_call_ended
            attempt.figures.append((round(now - budget.t0), None if first is None else round(first - budget.t0),
                                    None if last is None else round(last - first), None if last is None else round(now - last)))
            return finish(engine, budget, *args, **kwargs)

        def building(engine, state, leaf, *args):
            if leaf.aside_count and attempt.kind == "publication-refused":
                return "break", None
            return build(engine, state, leaf, *args)

        def publishing(engine, state, leaf, *args, **kwargs):  # the store write of the attempt's leaf
            if leaf.aside_count and attempt.kind in ("publication-locked", "publication-conflict", "publication-ioerr"):
                def failing(*_args, **_kwargs):
                    attempt.force("publish")
                    if attempt.kind == "publication-locked":
                        raise sqlite3.OperationalError("database is locked")
                    raise LifecyclePublicationConflictError("forced conflict at the attempt's publication")
                engine._publish_leaf_node = failing
            try:
                return publish(engine, state, leaf, *args, **kwargs)
            finally:
                vars(engine).pop("_publish_leaf_node", None)

        monkeypatch.setattr(LCMEngine, "_choose_covered_leaf", choosing)
        monkeypatch.setattr(LCMEngine, "_retry_covered_leaf", retrying)
        monkeypatch.setattr(LCMEngine, "_build_leaf_publication", building)
        monkeypatch.setattr(LCMEngine, "_publish_selected_leaf", publishing)
        monkeypatch.setattr(LCMEngine, "_select_leaf_candidate", selecting)
        monkeypatch.setattr(LCMEngine, "_prepare_leaf_input", preparing)
        monkeypatch.setattr(LCMEngine, "_finish_foreground_budget", finishing)
        monkeypatch.setattr(lcm_compaction, "identity_anchor_enabled",  # the repair's gate, before its choice
                            lambda: (attempt.repairing and not attempt.inside and attempt.force("gate")) or anchored())
        monkeypatch.setattr(LCMEngine, "_compress_binding_changed",
                            lambda engine: attempt.binding_changed or changed(engine))
        monkeypatch.setattr(lcm_engine, "summarize_with_escalation", escalation.summarize_with_escalation)
        monkeypatch.setattr(escalation, "_invoke_summary_llm", self.provider)

    def force(self, stage):
        if FORCED.get(self.kind, ("",))[0] == stage:
            self.raised += 1
            raise FORCED[self.kind][1]()

    def provider(self, prompt, max_tokens, model="", timeout=None, reasoning_effort=""):
        self.calls.append(("attempt" if self.inside else "main", model, timeout))
        if not self.inside:
            if timeout is not None and self.main_seconds > timeout:  # the host ends a call at its timeout
                self.clock.offset += timeout
                raise TimeoutError("auxiliary stream timed out at the host compression deadline")
            self.clock.offset += self.main_seconds
            return SUMMARY
        if self.kind in ("publication-refused", "publication-locked", "publication-conflict", "publication-ioerr", "answers"):
            return SUMMARY
        if self.kind == "cancelled":
            raise asyncio.CancelledError()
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


def _outcome(engine, returned, raised):
    """What a later pass or the host can see after one compress: the returned list, the stored rows, the summary nodes
    with their sources, status and reason, the holds, the stuck-window record, admission and the shared accounting."""
    stuck = engine._store._conn.execute("SELECT value FROM metadata WHERE key LIKE 'stuck_window_candidate:%'").fetchall()
    breaker, hold = engine._summary_circuit_breaker, engine._no_progress_hold
    return dict(
        raised=raised, status=engine._last_compression_status, reason=engine._last_compression_noop_reason,
        returned=[(row.get("role"), row.get("content")) for row in returned or ()],
        rows=[(row["store_id"], row.get("role"), row.get("content")) for row in _rows(engine)],
        nodes=sorted((n.depth, n.summary, tuple(n.source_ids)) for n in engine._dag.get_session_nodes("S")),
        frontier=engine._last_compacted_store_id, no_progress_hold=hold and hold[1:],
        sweep_hold=engine._sweep_budget_hold_active(), hung=engine._hung_summary_strike,
        stuck=[{k: v for k, v in json.loads(value).items() if "time" not in k} for (value,) in stuck],
        stuck_keys=sorted(engine._store._stuck_window_keys), block=engine._compression_block_reason(),
        admitted=engine.should_compress(engine.threshold_tokens + 1),
        spend=len(engine._summary_spend_guard._calls),
        estimates=sorted((route, [round(wall, 1) for wall in walls]) for route, walls in engine._foreground_estimates.calls.items()),
        finalize=[round(wall) for wall in engine._foreground_estimates.finalize],
        circuit=(sorted(breaker._failures.items()), sorted(breaker._open_until.items()), repr(breaker._route_state)))


def _with_and_without(tmp_path, monkeypatch, clock, kind, main):
    """The same chat run with the attempt and with the attempt switched off: each pass's outcome with its stop-line
    figures, the attempt's calls per pass and whether the attempt rests after it. Main makes no call (the reported
    chat), or its own calls of ``main`` seconds come first (the second review's chat 12, whose pass 1 holds the
    attempt). Then the first review's follow-up: an hour later, every hold and rest run out, the repair off in both
    arms, one pass whose own call takes 105 s."""
    outcomes, handed = {}, []
    for arm in ("off", "attempt"):
        path = tmp_path / arm
        path.mkdir()
        with monkeypatch.context() as patch:
            attempt = _Attempt(patch, clock, kind)
            attempt.main_seconds = main or 0.0
            if arm == "off":
                patch.setattr(LCMEngine, "_retry_covered_leaf", lambda *args, **kwargs: None)
            if main is None:
                engine = _one_route(path)
                view, _ = _seed(engine)
            else:
                engine, view = _rv_chat(path, 12)
            trail, called, rests = [], [], []
            try:
                for step in range(3 if main is None else 4):
                    raised, calls, figures = None, len(attempt.calls), len(attempt.figures)
                    try:
                        view = engine.compress(view, current_tokens=count_messages_tokens(view))
                    except BaseException as exc:  # noqa: BLE001 - a cancellation is compared, not raised
                        raised, view = type(exc).__name__, handed[step]
                    if arm == "off":
                        handed.append(view)
                    trail.append({**_outcome(engine, None if raised else view, raised), "figures": attempt.figures[figures:]})
                    called.append([who for who, _, _ in attempt.calls[calls:]].count("attempt"))
                    rests.append(engine._covered_aside_rests())
                    engine.note_turn_complete()
                    clock.offset += 60
                clock.offset += 4000
                patch.setattr(LCMEngine, "_retry_covered_leaf", lambda *args, **kwargs: None)
                attempt.main_seconds, figures = 105.0, len(attempt.figures)
                view = engine.compress(view, current_tokens=count_messages_tokens(view))
                trail.append({**_outcome(engine, view, None), "figures": attempt.figures[figures:]})
            finally:
                engine.shutdown()
            outcomes[arm] = trail, called, rests, attempt
    return outcomes


@pytest.mark.parametrize("main", [None, 17, 40], ids=["main-no-call", "main-call-17s", "main-call-40s"])
@pytest.mark.parametrize("kind", KINDS)
def test_a_failed_attempt_leaves_no_trace(tmp_path, monkeypatch, clock, kind, main):
    """With the attempt and with it switched off, compared at the return of compress and over two more passes, holds
    not cleared: equal for every kind. A cancelled call is raised once the pass has ended as main's: only the raised
    exception and the status differ then; the later passes are handed main's list there, so that only the engine's
    own state is compared."""
    outcomes = _with_and_without(tmp_path, monkeypatch, clock, kind, main)
    (trail, called, rests, attempt), (control, _, _, _) = outcomes["attempt"], outcomes["off"]
    if kind == "not-shorter" and main is not None:  # chat 12's source is small: stored whole, the accepted rule
        assert sum(called) == 1 and any(got is not None for got, _, _ in attempt.records)
        return
    if kind in NO_CALL:  # a fault that recurs at every pass: it is met once, then the repair rests; no call
        assert sum(called) == 0 and attempt.raised == 1 and any(rests), (called, attempt.raised, rests)
    else:
        assert sum(called) == 1 and rests[called.index(1)], (called, rests)  # one call; the rest from it on
        assert attempt.raised == (kind in FORCED)
    if kind == "cancelled":
        at = called.index(1)
        assert trail[at]["raised"] == "CancelledError" and control[at]["raised"] is None
        for later in (trail[at:], control[at:]):
            for outcome in later:
                outcome.pop("raised"), outcome.pop("returned")
        trail[at].pop("status"), control[at].pop("status")
    assert trail == control, [(i, key, a[key], b.get(key)) for i, (a, b) in enumerate(zip(trail, control))
                              for key in a if a[key] != b.get(key)]


@pytest.mark.parametrize("kind", [k for k in KINDS if k not in ("publication-locked", "publication-conflict", "cancelled")])
def test_a_failed_attempt_writes_only_its_rest(tmp_path, monkeypatch, clock, kind):
    """Before and after a failed attempt, by value: the whole engine (its budget, estimates, spend guard and circuit
    included), the selection cache and the module state of escalation, compaction, store_complete, identity_anchor
    and host_uid. Only the allowed differences remain."""
    attempt = _Attempt(monkeypatch, clock, kind)
    engine = _one_route(tmp_path)
    try:
        view, _ = _seed(engine)
        _fresh_pass(engine, view)
    finally:
        engine.shutdown()
    assert [who for who, _, _ in attempt.calls].count("attempt") == (kind not in NO_CALL), attempt.calls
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


@pytest.mark.parametrize("shape,main", [(shape, None) for shape in ("fallback-route", "level-2", "rescue-chunk",
                                                                      "level-3-after-the-call", "small-source-whole")]
                         + [(shape, 17) for shape in ("fallback-route", "level-2", "rescue-chunk")])
def test_an_attempt_makes_one_call(tmp_path, monkeypatch, clock, shape, main):
    """A failed attempt makes one provider call: no second route, no level 2, no rescue, and no level-3 text after
    it, also after main's own call of 17 s in the same pass (chat 12). The rule that a small source is stored whole
    stays: one call whose reply is not shorter stores it whole."""
    kind = {"fallback-route": "provider-error", "level-2": "empty-reply", "rescue-chunk": "context-length",
            "level-3-after-the-call": "provider-error", "small-source-whole": "not-shorter"}[shape]
    attempt = _Attempt(monkeypatch, clock, kind)
    attempt.main_seconds = main or 0.0
    if shape == "rescue-chunk":  # a smaller chunk can be tried after a context-length refusal
        monkeypatch.setattr(lcm_engine, "_LEAF_RESCUE_FLOOR_TOKENS", 50)
    if main is not None:
        engine, view = _rv_chat(tmp_path, 12, **({"summary_fallback_models": ["m2"]} if shape == "fallback-route" else {}))
        try:
            for _ in range(2):  # pass 0 stores main's own leaf; in pass 1 main calls, refuses, and the attempt follows
                view = _fresh_pass(engine, view)
                engine.note_turn_complete()
            assert [who for who, _, _ in attempt.calls] == ["main", "main", "attempt"], attempt.calls
            assert [got is not None for got, _, _ in attempt.records] == [False]
        finally:
            engine.shutdown()
        return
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
        assert acted == ([True] if arm == "stored-attempt" else []) and _covered(engine) == ids[:6]  # main stores first
        assert guard == [pytest.approx(started, abs=1.0)] and before[0] == []
        assert {route: len(samples) for route, samples in estimates.items()} == {"m1": 1}
        assert failures == {} and open_until == {} and set(routes) <= {"m1"}
        assert not engine._covered_aside_rests()  # a stored leaf takes the attempt's rest back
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


@pytest.mark.parametrize("main", [17, 40, 60])
def test_a_hung_attempt_ends_at_its_cap(tmp_path, monkeypatch, clock, main):
    """Chat 12, main's own calls taking ``main`` seconds first: a hung attempt's call ends at its 60 s cap, so the pass
    waits main's call plus 60 s at most. With 60 s main calls less than one usual call time is left: no attempt
    starts, and the passes equal main's."""
    outcomes = _with_and_without(tmp_path, monkeypatch, clock, "hang", main)
    (trail, called, _, attempt), (control, _, _, _) = outcomes["attempt"], outcomes["off"]
    timeouts = [timeout for who, _, timeout in attempt.calls if who == "attempt"]
    if main == 60:
        assert called == [0, 0, 0, 0] and trail == control
        return
    assert called == [0, 1, 0, 0] and timeouts == [pytest.approx(lcm_compaction._COVERED_ASIDE_CALL_SECONDS, abs=0.5)]
    assert trail == control


def _cancelled_or_failing(tmp_path, monkeypatch, clock, kind, passes, **settings):
    attempt = _Attempt(monkeypatch, clock, kind)
    engine = _one_route(tmp_path, **settings)
    try:
        view, _ = _seed(engine)
        for _ in range(passes):
            try:
                view = engine.compress(view, current_tokens=count_messages_tokens(view))
            except asyncio.CancelledError:
                pass
            engine.note_turn_complete()
            engine._no_progress_hold = None  # back to back, nothing else holds the next pass
            engine._clear_persisted_no_progress_hold()
            clock.offset += 0.01
        whose = [who for who, _, _ in attempt.calls]
        return whose.count("attempt"), whose.count("main"), len(engine._summary_spend_guard._calls)
    finally:
        engine.shutdown()


def test_seven_cancelled_calls_in_a_row_make_one(tmp_path, monkeypatch, clock):
    """The second review's run: seven passes back to back whose attempt call is cancelled. The rest starts right before
    the call, so the first one rests the attempt: one call, and the shared spend guard holds main's calls only (the
    host keeps its own list after the cancellation, from which main then stores a leaf with its own call)."""
    calls, main_calls, guard = _cancelled_or_failing(tmp_path, monkeypatch, clock, "cancelled", 7)
    assert calls == 1 and guard == main_calls


def test_a_disabled_spend_guard_still_rests_the_attempt(tmp_path, monkeypatch, clock):
    """With the spend guard switched off (no call limit), a failing attempt still rests: one call in seven passes."""
    calls, _, _ = _cancelled_or_failing(tmp_path, monkeypatch, clock, "provider-error", 7, summary_spend_max_calls=0)
    assert calls == 1


def test_a_stored_write_that_fails_leaves_no_trace(tmp_path, monkeypatch, clock, caplog):
    """The attempt's leaf is summarised, and its write hits a locked database: nothing is stored, the shared spend
    guard, circuit and estimates (finalize included) are as before, and the retry rests."""
    caplog.set_level(logging.WARNING)
    attempt = _Attempt(monkeypatch, clock, "answers")
    publish = LCMEngine._publish_leaf_node

    def locked(engine, *args, **kwargs):
        if attempt.repairing and attempt.chosen:
            raise sqlite3.OperationalError("database is locked")
        return publish(engine, *args, **kwargs)

    monkeypatch.setattr(LCMEngine, "_publish_leaf_node", locked)
    engine = _one_route(tmp_path)
    try:
        view, _ = _seed(engine)
        before, nodes, finalize = _accounting(engine), len(engine._dag.get_session_nodes("S")), []
        finalize[:] = engine._foreground_estimates.finalize
        _fresh_pass(engine, view)
        assert attempt.chosen and [got is not None for got, _, _ in attempt.records] == [False]
        assert _accounting(engine) == before and engine._foreground_estimates.finalize == finalize
        assert len(engine._dag.get_session_nodes("S")) == nodes and engine._covered_aside_rests()
        assert len([r for r in caplog.records if "summary call was made); nothing is stored" in r.getMessage()]) == 1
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


def _rv_chat(path, seed, **extra):
    case = _rv_make(seed)
    _state_db(path, [("S", None, None)])
    engine = _open(path, survival_fit=False, dynamic_leaf_chunk_enabled=False,
                   dynamic_leaf_chunk_max=case["cfg"]["leaf_chunk_tokens"], temporal_rollups_enabled=False,
                   embeddings_enabled=False, **{**case["cfg"], **extra})
    engine.ingest(deepcopy(case["flat"]))
    ids = [row["store_id"] for row in _rows(engine)]
    _stage(engine, 0, ids[:case["k"]])
    engine._last_compacted_store_id = ids[case["k"] - 1]
    return engine, [{"role": "user", "content": _summary_part_text(engine._summary_frontier_nodes()[0])},
                    *deepcopy(case["view"])]


@pytest.mark.parametrize("main", [None, 17], ids=["main-no-call", "main-call-17s"])
def test_slow_preparation_leaves_no_call_time_and_makes_no_call(tmp_path, monkeypatch, clock, main):
    """The attempt's preparation runs so long that less than one usual call time is left (but more than the first
    call's 15 s floor): the time check right before the provider call makes no call and starts no rest, and every
    pass, its figures included, equals main's."""
    outcomes = _with_and_without(tmp_path, monkeypatch, clock, "slow-prep", main)
    (trail, called, rests, attempt), (control, _, _, _) = outcomes["attempt"], outcomes["off"]
    assert attempt.slowed and sum(called) == 0 and not any(rests), (attempt.slowed, called, rests)
    assert trail == control, [(i, key, a[key], b.get(key)) for i, (a, b) in enumerate(zip(trail, control))
                              for key in a if a[key] != b.get(key)]


def test_a_stored_repair_ends_the_pass_and_the_next_pass_merges(tmp_path, monkeypatch, clock):
    """With a merge waiting once the repair's leaf is stored (fan-in 2): the pass stores that one summary with one
    provider call and merges nothing; it still ends as a compacted pass. The next ordinary pass merges."""
    attempt = _Attempt(monkeypatch, clock, "answers")
    engine = _one_route(tmp_path, condensation_fanin=2)
    try:
        view, ids = _seed(engine)

        def depths():
            return sorted(node.depth for node in engine._dag.get_session_nodes("S"))

        assert depths() == [0]
        view = _fresh_pass(engine, view)
        assert [got is not None for got, _, _ in attempt.records] == [True] and _covered(engine) == ids[:6]
        assert depths() == [0, 0] and [who for who, _, _ in attempt.calls] == ["attempt"]
        assert engine._last_compression_status == "compacted"
        engine.note_turn_complete()
        clock.offset += 60
        view = _fresh_pass(engine, [*view, {"role": "user", "content": "one more question " * 40},
                                    {"role": "assistant", "content": "one more answer " * 40}])
        assert 1 in depths(), depths()
    finally:
        engine.shutdown()


@pytest.mark.parametrize("error", ["locked", "runtime"])
@pytest.mark.parametrize("at", ["_uid_shown_summary_nodes", "_aside_summary_coverage"])
def test_a_failed_read_after_the_store_keeps_the_repair_s_list(tmp_path, monkeypatch, clock, caplog, at, error):
    """The proof read behind the returned list fails after the repair's leaf is stored: the pass returns the list
    its compacted ending assembled, not the host's list, whose rows the stored leaf summarises."""
    caplog.set_level(logging.WARNING)
    results = {}
    for arm in ("plain", "failing"):
        path = tmp_path / arm
        path.mkdir()
        with monkeypatch.context() as patch:
            attempt = _Attempt(patch, clock, "answers")
            real = getattr(LCMEngine, at)

            def reading(engine, *args, _real=real):
                if arm == "failing" and getattr(engine._foreground_budget, "committed_aside", None) is not None:
                    raise sqlite3.OperationalError("database is locked") if error == "locked" else RuntimeError("forced")
                return _real(engine, *args)

            patch.setattr(LCMEngine, at, reading)
            engine = _one_route(path)
            try:
                view, ids = _seed(engine)
                returned = _fresh_pass(engine, view)
                assert [got is not None for got, _, _ in attempt.records] == [True]
                results[arm] = (returned, engine._last_compression_status, _covered(engine) == ids[:6])
            finally:
                engine.shutdown()
    assert results["failing"] == results["plain"] and results["plain"][1:] == ("compacted", True)
    assert any("shown summaries could not be read" in r.getMessage() for r in caplog.records)


def test_a_stored_repair_leaves_no_remnant_main_cannot_summarise(tmp_path, monkeypatch, clock, caplog):
    """The bench card's chat (137, 16) in small: after the covered head a new reply, then the newest question, a short
    user message outside main's fresh tail, before a tool group larger than the leaf chunk. The repair's choice ends
    where main's own fresh tail starts, so it takes the question with the reply, as main's own leaf would. Main then
    never meets the question alone: its summary, longer than the question (no small source is stored whole at
    l3_truncate_tokens=1), would be refused at every pass."""
    caplog.set_level(logging.WARNING)
    attempt = _Attempt(monkeypatch, clock, "answers")
    reply = "Earlier turns, summarised at some length for the record. " * 5 + "\nExpand for details about: turns"

    def provider(prompt, max_tokens, model="", timeout=None, reasoning_effort=""):
        attempt.calls.append(("attempt" if attempt.inside else "main", model, timeout))
        return reply

    monkeypatch.setattr(escalation, "_invoke_summary_llm", provider)
    _state_db(tmp_path, [("S", None, None)])
    engine = _open(tmp_path, fresh_tail_count=2, leaf_chunk_tokens=300, survival_fit=True, dynamic_leaf_chunk_enabled=False,
                   dynamic_leaf_chunk_max=300, temporal_rollups_enabled=False, embeddings_enabled=False,
                   summary_model="m1", l3_truncate_tokens=1)

    def call(n, cid, content):
        return [{"role": "assistant", "content": "", "timestamp": 1000.0 + n, "message_uid": f"u{n}",
                 "tool_calls": [{"id": cid, "type": "function", "function": {"name": "lookup", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": cid, "content": content, "timestamp": 1001.0 + n, "message_uid": f"u{n + 1}"}]

    stored = [_user("old covered " * 480, 0), *[_user(f"hidden {i}", i) for i in range(1, 5)],
              {"role": "assistant", "content": "new reply " * 60, "timestamp": 1005.0, "message_uid": "u5"},
              _user("ask: the newest question, in a few more words than one", 6),
              *call(7, "c1", "result data " * 300), *call(9, "c2", "small result"),
              {"role": "assistant", "content": "recent reply", "timestamp": 1011.0, "message_uid": "u11"}]
    try:
        engine.ingest(deepcopy(stored))
        ids = [row["store_id"] for row in _rows(engine)]
        _stage(engine, 0, ids[:5])
        engine._last_compacted_store_id = ids[4]
        view = [{"role": "user", "content": _summary_part_text(engine._summary_frontier_nodes()[0])}, stored[0],
                *stored[5:]]
        for _ in range(4):
            view = _fresh_pass(engine, view)
            engine.note_turn_complete()
            clock.offset += 60
        assert [got is not None for got, _, _ in attempt.records][:1] == [True]
        assert ids[6] in _covered(engine)  # the question went with the reply
        assert not [r for r in caplog.records if "not_shorter" in r.getMessage()]
    finally:
        engine.shutdown()


def _try_lines():
    """The lines of the repair's one try (gate, selection, preparation, summary, publication) in its source."""
    import inspect
    lines, first = inspect.getsourcelines(lcm_compaction.LCMEngine._retry_covered_leaf
                                          if hasattr(lcm_compaction, "LCMEngine") else LCMEngine._retry_covered_leaf)
    start = next(i for i, line in enumerate(lines) if line.strip() == "try:")
    end = next(i for i, line in enumerate(lines) if line.strip().startswith("except BaseException"))
    return first + start, first + end


class _Injector:
    """``sys.settrace`` on calls only: finds every function of the package that runs while the repair's one try is on
    the stack, in first-call order, each marked as before or after the leaf's commit (the return of the DAG's
    ``add_node`` with a node id); or raises ``error`` at the first call of ``target`` there in every pass: a fault
    that recurs."""

    def __init__(self, target=None, error=None):
        import os
        self.root, self.lines = os.path.dirname(lcm_compaction.__file__) + os.sep, _try_lines()
        self.block = LCMEngine._retry_covered_leaf.__code__
        self.target, self.error, self.fired, self.passes, self.committed, self.found = target, error, 0, 0, False, {}

    def inside(self, frame):
        while frame is not None:
            if frame.f_code is self.block:
                return self.lines[0] < frame.f_lineno < self.lines[1]
            frame = frame.f_back
        return False

    def __call__(self, frame, event, arg):
        code = frame.f_code
        if (event != "call" or not code.co_filename.startswith(self.root) or f"{self.root}tests" in code.co_filename
                or code is self.block or not self.inside(frame.f_back)):
            return None
        if self.target is None:
            self.found.setdefault(code, self.committed)
            if code.co_name == "add_node" and code.co_filename.endswith("dag.py"):
                def on_return(_frame, ev, value):
                    if ev == "return" and value is not None:
                        self.committed = True
                return on_return
            return None
        if code is self.target and self.fired < self.passes:
            self.fired += 1
            raise self.error()
        return None


def _injected_passes(path, monkeypatch, clock, injector=None, off=False):
    """Two passes of the reported chat, the attempt answered (it stores), traced by ``injector``."""
    path.mkdir()
    with monkeypatch.context() as patch:
        _Attempt(patch, clock, "answers")
        if off:
            patch.setattr(LCMEngine, "_retry_covered_leaf", lambda *args, **kwargs: None)
        engine = _one_route(path)
        trail = []
        try:
            view, _ = _seed(engine)
            for _ in range(2):
                raised = None
                if injector is not None:
                    injector.passes += 1
                sys.settrace(injector)
                try:
                    view = engine.compress(view, current_tokens=count_messages_tokens(view))
                except BaseException as exc:  # noqa: BLE001 - an escaped exception is compared, not raised
                    raised = type(exc).__name__
                finally:
                    sys.settrace(None)
                tables = {name: engine._store._conn.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
                          for (name,) in engine._store._conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                # The stop-line figures are left out: tracing every call slows main's own steps by real seconds.
                trail.append({**_outcome(engine, None if raised else view, raised), "tables": tables})
                engine.note_turn_complete()
                clock.offset += 60
        finally:
            engine.shutdown()
    return trail


@pytest.mark.parametrize("error", [lambda: RuntimeError("forced"), lambda: sqlite3.OperationalError("database is locked")],
                         ids=["runtime", "locked"])
def test_an_exception_anywhere_in_the_repair_leaves_the_pass_as_main_s(tmp_path, monkeypatch, clock, error):
    """The property behind the one try: every function of the package that the try calls, found by walking its calls,
    raises in turn at its first call there. Before the leaf's commit, the pass and the next one equal the pass with
    the repair switched off (outcome, holds, accounting and the row count of every table), or, where an inner handler
    took the exception, the uninjected stored run; after
    it, the leaf stays stored as in the uninjected run. No exception leaves ``compress``. A new writer or reader added
    to the repair is injected too."""
    finder = _Injector()
    stored = _injected_passes(tmp_path / "stored", monkeypatch, clock, finder)
    control = _injected_passes(tmp_path / "off", monkeypatch, clock, off=True)
    assert finder.committed and len(finder.found) > 50 and stored != control
    store_fields = ("raised", "status", "returned", "rows", "nodes", "frontier")
    wrong, seen = [], {"nothing happened": 0, "stored anyway": 0, "stored the next pass": 0, "after the commit": 0}

    def store(outcome):
        return {key: outcome[key] for key in store_fields}

    for n, (code, after_commit) in enumerate(finder.found.items()):
        injector = _Injector(code, error)
        trail = _injected_passes(tmp_path / f"i{n}", monkeypatch, clock, injector)
        name = f"{code.co_filename.rsplit('/', 1)[-1]}:{code.co_name}:{code.co_firstlineno}"
        if not injector.fired:
            continue  # reached only through another function's first call
        if after_commit:
            seen["after the commit"] += 1
            if list(map(store, trail)) != list(map(store, stored)):
                wrong.append((name, "after the commit", trail[0]["raised"]))
        elif trail == control:
            seen["nothing happened"] += 1
        elif trail == stored:  # an inner handler took the exception, and the repair stored as without it
            seen["stored anyway"] += 1
        elif trail[0] == control[0] and store(trail[1]) == store(stored[0]):  # nothing, then a repair that stores
            seen["stored the next pass"] += 1
        else:
            wrong.append((name, [key for a, b in zip(trail, control) for key in a if a[key] != b.get(key)]))
    assert not wrong, (wrong, seen)
    assert seen["nothing happened"] > 50 and seen["after the commit"], seen
