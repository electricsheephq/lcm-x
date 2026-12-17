"""#3202 in its ruled, narrow form: a refused compaction keeps the retry out, a retry that acts stores one leaf and the
call returns, and a retry without a result leaves the pass as it is without the retry (I1, I2, I11)."""

from copy import deepcopy
import logging
import random
import sqlite3
import sys
import time

import pytest

import hermes_lcm.compaction as lcm_compaction
import hermes_lcm.escalation as escalation
import hermes_lcm.engine as lcm_engine
from hermes_lcm.engine import LCMEngine, _summary_part_text
from hermes_lcm.tokens import count_messages_tokens
from tests.invariants.test_covered_messages_aside import (
    _emitted_carrier,
    _ends_as_main,
    _open_aside,
    _seed,
    _user,
)
from tests.invariants.test_issue_2815_uid_restart import _open
from tests.test_host_uid_shadow import _state_db
from tests.test_issue_581_582_store_complete_survival import _covered, _rows, _stage
from tests.test_issue_581_582_store_complete_survival import summaries as summaries


def _refuse_lineage(engine):
    """A refused compaction for the session's lineage, as the host's reject hook leaves it."""
    conn = engine._store._conn
    lineage = lcm_compaction.ingest_ledger.persisted_lineage(conn, engine._session_id, None)
    if lineage is None:
        resolved, _ = engine._host_uid_lineage_key(engine._session_id, require_complete=True)
        lineage = lcm_compaction.ingest_ledger.lineage_key(resolved, engine._session_id)
    with conn:
        conn.execute("INSERT INTO ledger_emissions (lineage, view_seq, output_index, descriptor_digest, kind, state) "
                     "VALUES (?, 0, 0, x'00', 'summary', 'refused')", (lineage,))


def test_a_refused_compaction_keeps_the_retry_out(tmp_path, monkeypatch, summaries):
    def run(path, refused=True):
        _state_db(path, [("S", None, None)])
        engine = _open_aside(path)
        view, ids = _seed(engine)
        run.ids = ids
        if refused:
            _refuse_lineage(engine)
        return engine, engine.compress(view, current_tokens=count_messages_tokens(view))

    (tmp_path / "acts").mkdir()
    engine, _ = run(tmp_path / "acts", refused=False)
    try:
        assert _covered(engine) == run.ids[:6]  # without the refused row the retry sets "old covered" aside and acts
    finally:
        engine.shutdown()
    _ends_as_main(tmp_path, monkeypatch, run, summaries)


def _long_tail(path):
    engine = _open(path, fresh_tail_count=2, leaf_chunk_tokens=300, survival_fit=False,
                   dynamic_leaf_chunk_enabled=False, dynamic_leaf_chunk_max=300, temporal_rollups_enabled=False,
                   embeddings_enabled=False, threshold_full_sweep_enabled=True)
    stored = [_user("old covered " * 480, 0), *[_user(f"hidden {i}", i) for i in range(1, 5)],
              *[{**_user(f"new source {i} " * 200, i), "role": "user" if i % 2 else "assistant"} for i in range(5, 11)],
              _user("newest question", 11), {**_user("recent reply", 12), "role": "assistant"}]
    engine.ingest(deepcopy(stored))
    ids = [row["store_id"] for row in _rows(engine)]
    _stage(engine, 0, ids[:5])
    engine._last_compacted_store_id = ids[4]
    summary = {"role": "user", "content": _summary_part_text(engine._summary_frontier_nodes()[0])}
    return engine, [summary, stored[0], *stored[5:]], ids


def test_a_retry_that_acts_stores_one_leaf_and_the_next_call_goes_on(tmp_path, summaries):
    _state_db(tmp_path, [("S", None, None)])
    engine, view, ids = _long_tail(tmp_path)
    try:
        nodes = len(engine._dag.get_session_nodes("S"))
        result = engine.compress(view, current_tokens=count_messages_tokens(view))
        new = engine._dag.get_session_nodes("S")[nodes:]
        assert [list(node.source_ids) for node in new] == [ids[5:6]], [list(node.source_ids) for node in new]
        assert engine._last_threshold_full_sweep["stop_reason"] == "covered_aside_single_leaf"
        assert len(summaries) == 1
        engine.note_turn_complete()
        engine.compress(result, current_tokens=count_messages_tokens(result))
        # On 0e6a5a928 the first call went on after the retry's leaf and stored one leaf for each of rows 7-11; the
        # second call stores them now.
        assert sorted(_covered(engine)) == ids[:11], (_covered(engine), ids)
        assert len(engine._dag.get_session_nodes("S")) > nodes + 1
    finally:
        engine.shutdown()


def _fz5_make(seed):
    """The reviewer's tool-group generator (fuzz 5): reordered turns, tool groups, twins, a refused first prompt."""
    rng = random.Random(10_000 + seed)
    turns, n = [], 0
    for t in range(rng.randint(5, 8)):
        rows = []
        n += 1
        rows.append({"role": "user", "content": rng.choice(["continue", "continue", "go on", f"question {t} " * rng.choice(
            [3, 40, 150])]), "timestamp": 1000.0 + n})
        if rng.random() < 0.45:
            cid = rng.choice(["same", f"call{t}"])
            n += 1
            rows.append({"role": "assistant", "content": rng.choice(["", "checking"]), "timestamp": 1000.0 + n,
                         "tool_calls": [{"id": cid, "type": "function", "function": {"name": "lookup", "arguments": "{}"}}]})
            n += 1
            rows.append({"role": "tool", "content": rng.choice(["same result", f"result {t} " * rng.choice([3, 60])]),
                         "tool_call_id": cid, "timestamp": 1000.0 + n})
        n += 1
        rows.append({"role": "assistant", "content": rng.choice(["done", f"answer {t} " * rng.choice([3, 40, 150])]),
                     "timestamp": 1000.0 + n})
        turns.append(rows)
    kind = rng.choice(["all", "none", "none", "mixed", "old", "new"])
    kt = rng.randint(1, len(turns) - 3)
    k = sum(len(t) for t in turns[:kt])
    big = rng.randrange(kt)
    turns[big][-1]["content"] = f"covered long {big} " * 300
    flat = [row for t in turns for row in t]
    for i, row in enumerate(flat):
        if kind == "all" or kind == "mixed" and rng.random() < 0.5 or kind == "old" and i < k or kind == "new" and i >= k:
            row["message_uid"] = f"u{i + 1}"
    if rng.random() < 0.25:
        for row in flat:
            if row["role"] != "user":
                row.pop("timestamp")
    order = [i for i in range(len(turns) - 1) if rng.random() < 0.85 or i == big]
    for _ in range(rng.choice([0, 1, 1, 2])):
        if len(order) > 1:
            a = rng.randrange(len(order))
            order.insert(rng.randrange(len(order)), order.pop(a))
    view_rows = []
    for i in order:
        rows = turns[i]
        if rng.random() < 0.2 and len(rows) > 1:
            view_rows.append((rows[0], rng.random()))
            view_rows.extend((r, None) for r in rows[1:])
        else:
            view_rows.extend((r, None) for r in rows)
    moved = [r for r, m in view_rows if m is not None]
    seq = [r for r, m in view_rows if m is None]
    for r in moved:
        seq.insert(rng.randrange(len(seq) + 1), r)
    seq += turns[-1]
    return dict(flat=flat, k=k, view=seq, head=rng.choice(["plain", "plain", "carrier"]), src=rng.random(),
                refuse=seed % 3 == 0)


def _fz5_chat(path, monkeypatch, seed, prompts):
    """The reviewer's chat ``seed`` in a fresh store, with its summariser: the first call of a refusing case raises a
    context-length error."""
    case = _fz5_make(seed)

    def summarize(**kwargs):
        prompts.append(kwargs["text"])
        if case["refuse"] and len(prompts) == 1:
            raise RuntimeError("maximum context length exceeded")
        return "Earlier turns.\nExpand for details about: turns", 1

    monkeypatch.setattr(lcm_engine, "summarize_with_escalation", summarize)
    if case["refuse"]:
        monkeypatch.setattr(lcm_engine, "_LEAF_RESCUE_FLOOR_TOKENS", 100)
    _state_db(path, [("S", None, None)])
    engine = _open_aside(path)
    stored = case["flat"]
    engine.ingest(deepcopy(stored))
    ids = [row["store_id"] for row in _rows(engine)]
    assert len(ids) == len(stored)
    _stage(engine, 0, ids[:case["k"]])
    engine._last_compacted_store_id = ids[case["k"] - 1]
    view = [{"role": "user", "content": _summary_part_text(engine._summary_frontier_nodes()[0])},
            *deepcopy(case["view"])]
    if case["head"] == "carrier":
        users = [i for i, row in enumerate(stored) if row["role"] == "user"]
        text = stored[users[int(case["src"] * 7) % len(users)]]["content"]
        same = [i for i in users if stored[i]["content"] == text]
        _emitted_carrier(engine, view, text, ids[same[int(case["src"] * 13) % len(same)]])
    return engine, view


def _passes(engine, view, count):
    """``count`` passes of the chat, each on the list the one before returned."""
    trail = []
    for _ in range(count):
        engine._no_progress_hold = None
        engine._clear_persisted_no_progress_hold()
        view = engine.compress(view, current_tokens=count_messages_tokens(view))
        trail.append((view, engine._last_compression_status, engine._last_compression_noop_reason))
    return trail


@pytest.mark.parametrize("seed,mode", [(210, None), (519, None), (243, "off")],
                         ids=["chat-210-no-coverage", "chat-519-no-coverage", "chat-243-unproven-own-row"])
def test_a_retry_without_a_result_leaves_the_pass_and_the_next_two_as_main(tmp_path, monkeypatch, seed, mode):
    if mode is not None:
        monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    entered = []
    real = LCMEngine._retry_covered_leaf

    def counted(self, *args):
        got = real(self, *args)
        entered.append(got is not None)
        return got

    def run(path):
        prompts = []
        with monkeypatch.context() as patch:
            if path.name == "retry":
                patch.setattr(LCMEngine, "_retry_covered_leaf", counted)
            engine, view = _fz5_chat(path, patch, seed, prompts)
            trail = _passes(engine, view, 3)
        return engine, (trail, len(prompts))

    outcomes = _ends_as_main(tmp_path, monkeypatch, run)
    assert not entered  # #3202: main compacts this chat first, so the repair after main's course is not tried
    assert outcomes[1]["result"][0][0][1] == "compacted"  # main compacts this chat


def test_a_retry_leaf_whose_summary_call_raises_leaves_the_pass_as_main(tmp_path, monkeypatch):
    budgets, leaves = [], []
    real = LCMEngine._retry_covered_leaf

    def watched(self, state, leaf, *args):
        lineage = leaf.missing_raw_lineage
        got = real(self, state, leaf, *args)
        budgets.append(state.budget)
        leaves.append((leaf, lineage, got))
        return got

    def run(path):
        prompts = []
        with monkeypatch.context() as patch:
            if path.name == "retry":
                patch.setattr(LCMEngine, "_retry_covered_leaf", watched)
            engine, view = _fz5_chat(path, patch, 279, prompts)
            result = engine.compress(view, current_tokens=count_messages_tokens(view))  # nothing leaves compress
        run.calls[path.name] = len(prompts)
        return engine, result

    run.calls = {}
    _ends_as_main(tmp_path, monkeypatch, run)
    assert run.calls == {"retry": 1, "control": 0}  # the retry's one failed call, counted once
    assert [got for _, _, got in leaves] == [None]
    assert all(leaf.missing_raw_lineage == lineage for leaf, lineage, _ in leaves)
    for budget in budgets:
        assert not getattr(budget, "aside_count", 0) and getattr(budget, "aside_rows", None) is None
        assert getattr(budget, "committed_aside", None) is None
        assert budget.first_call_started is None and not budget.summary_failure


_ACCEPTED = {"_identity_anchor_text_memo", "_hidden_backlog_unknown_warned", "_open_tool_group_cut_logged",
             "_contiguity_hole_logged", "_unattributed_leaf_warned"}
# The pass's budget is compared on its own. The pre-leaf phase's SQL trace (#1127) times every statement and is
# taken off the connections and locks when a call starts.
_ACCEPTED |= {f"_foreground_budget.{field}" for field in ("pre_leaf", "estimates", "slot_taken", "covered_aside_called")}
# #3202: not saved, as the attempt runs after main's own course and nothing reads them after it: the summary call's
# per-call flags, the pass's spend slot and catch-up state, and its selection cache.
_ACCEPTED |= {"_last_leaf_level_3_verbatim", "_last_leaf_content_filter_error"}
# #3202: a repair that stores nothing moves its seconds out of the pass's clock, and names them on the stop line.
_ACCEPTED |= {"_foreground_budget.t0", "_foreground_budget.covered_aside_seconds"}
_TRACED = {"_conn", "_write_lock", "_db_lock", "_lock"}
# The call that was made (its spend and route estimates), and the retry's own rest.
_CALL_ACCOUNTING = {"_summary_spend_guard._calls", "_foreground_estimates.calls", "_covered_aside_brake"} | {
    f"{owner}.{field}" for owner in ("_store", "_dag", "_lifecycle", "_host_rewrite_store",
                                     "_legacy_conversation_ids_store") for field in _TRACED}


def _deep(value, depth=0, seen=frozenset()):
    """A value copy of ``value`` that sees containers changed in place (the second review's fingerprint)."""
    if isinstance(value, (str, int, float, bool, type(None), bytes)):
        return value
    if depth > 6 or id(value) in seen:
        return ("ref", type(value).__name__, id(value))
    seen = seen | {id(value)}
    if isinstance(value, dict):
        return ("d", tuple(sorted((repr(key), _deep(item, depth + 1, seen)) for key, item in value.items())))
    if isinstance(value, (list, tuple)):
        return (type(value).__name__, tuple(_deep(item, depth + 1, seen) for item in value))
    if isinstance(value, (set, frozenset)):
        return ("s", tuple(sorted(repr(item) for item in value)))
    if (type(value).__module__ or "").startswith(("hermes_lcm", "types")) and hasattr(value, "__dict__") and depth < 3:
        return ("o", type(value).__name__, _deep(vars(value), depth + 1, seen))
    return ("ref", type(value).__name__, id(value))


def _changed(before, after):
    return {key for key in before.keys() | after.keys() if before.get(key, "<missing>") != after.get(key, "<missing>")}


def _changed_paths(before, after):
    """Changed engine fields; for an object held by the engine, its changed fields as ``owner.field``."""
    paths = set()
    for key in _changed(before, after):
        old, new = before.get(key), after.get(key)
        if all(isinstance(value, tuple) and len(value) == 3 and value[0] == "o" for value in (old, new)):
            paths.update(f"{key}.{field.strip(chr(39))}" for field in _changed(dict(old[2][1]), dict(new[2][1])))
        else:
            paths.add(key)
    return paths


class _Clock:
    def __init__(self):
        self._real, self.offset = time.monotonic, 0.0

    def __call__(self):
        return self._real() + self.offset


@pytest.fixture
def clock(monkeypatch):
    fake = _Clock()
    monkeypatch.setattr(time, "monotonic", fake)
    return fake


def _hanging_retry(monkeypatch, clock, calls):
    """Through the real escalation code: the retry's call uses the whole window (#1137's hang); other calls answer."""
    inside = []
    choose = LCMEngine._choose_covered_leaf

    def retry_choice(self, *args):
        inside.append(True)
        clock.tries = getattr(clock, "tries", 0) + 1
        try:
            return choose(self, *args)
        finally:
            inside.pop()

    def provider(prompt, max_tokens, model="", timeout=None, reasoning_effort=""):
        calls.append(("retry" if inside else "main", model))
        if inside and not getattr(clock, "answers", False):
            clock.offset += escalation._summary_call.stream_deadline - time.monotonic()
            raise TimeoutError("auxiliary stream timed out at the host compression deadline")
        return "Earlier turns.\nExpand for details about: turns"

    monkeypatch.setattr(LCMEngine, "_choose_covered_leaf", retry_choice)
    monkeypatch.setattr(escalation, "_invoke_summary_llm", provider)


def _open_one_route(path):
    _state_db(path, [("S", None, None)])
    return _open(path, fresh_tail_count=2, leaf_chunk_tokens=300, survival_fit=True, dynamic_leaf_chunk_enabled=False,
                 dynamic_leaf_chunk_max=300, temporal_rollups_enabled=False, embeddings_enabled=False,
                 summary_model="m1", summary_timeout_ms=120_000)


def _fresh_pass(engine, view):
    engine._no_progress_hold = None
    engine._clear_persisted_no_progress_hold()
    return engine.compress(view, current_tokens=count_messages_tokens(view))


@pytest.mark.parametrize("chat", ["covered-row-in-the-choice", "summary-call-raises", "summary-call-hangs"])
def test_a_retry_that_prepares_and_gives_no_result_puts_the_shared_state_back(tmp_path, monkeypatch, summaries, chat,
                                                                             clock):
    """Every field of the save-and-restore list, compared by value, equals its value before the retry; the engine's
    summary circuit is untouched; no larger-input pause was applied."""
    records = []
    real = LCMEngine._retry_covered_leaf
    select = LCMEngine._select_leaf_candidate
    seconds = []

    def second_selection(self, state, leaf, *args):
        if leaf.aside_count:
            seconds.append(leaf)
        return select(self, state, leaf, *args)

    def snapshot(self, state, leaf):
        cache = self._active_leaf_budget_cache()
        return ({key: _deep(value) for key, value in vars(self).items()},
                {key: _deep(value) for key, value in vars(state.budget).items()},
                _deep(vars(cache)) if cache is not None else None, _deep(self._compress_occurrences),
                dict(lcm_compaction.larger_input_paused_until), leaf.missing_raw_lineage, state.focus_topic,
                len(seconds))

    def watched(self, state, leaf, *args):
        before = snapshot(self, state, leaf)
        got = real(self, state, leaf, *args)
        records.append((got, before, snapshot(self, state, leaf)))
        return got

    monkeypatch.setattr(LCMEngine, "_select_leaf_candidate", second_selection)
    monkeypatch.setattr(LCMEngine, "_retry_covered_leaf", watched)
    path = tmp_path / "chat"
    path.mkdir()
    if chat == "summary-call-raises":
        engine, view = _fz5_chat(path, monkeypatch, 279, [])
    elif chat == "summary-call-hangs":
        monkeypatch.setattr(lcm_engine, "summarize_with_escalation", escalation.summarize_with_escalation)
        _hanging_retry(monkeypatch, clock, [])
        engine = _open_one_route(path)
        view, _ = _seed(engine)
    else:
        _state_db(path, [("S", None, None)])
        engine = _open_aside(path)
        view, ids = _seed(engine, uid=False)
        view = view[1:]
        prepare = engine._leaf_summary_input

        def include_covered_row(anchored, selected):
            rows, originals, claims = prepare(anchored, selected)
            if any(row["content"] == view[1]["content"] for row in rows):
                rows.insert(0, view[0])
                claims[id(view[0])] = [ids[0]]
            return rows, originals, claims

        monkeypatch.setattr(engine, "_leaf_summary_input", include_covered_row)
    try:
        engine.compress(view, current_tokens=count_messages_tokens(view))
    finally:
        engine.shutdown()
    tried = [(before, after) for got, before, after in records if got is None and after[-1] > before[-1]]
    assert tried, "the retry ran its second selection and preparation"
    for got, before, after in records:  # a retry that ends at a cheap check writes nothing
        if got is None and after[-1] == before[-1]:
            assert _changed_paths(before[0], after[0]) <= _ACCEPTED and before[1:] == after[1:]
    called = chat != "covered-row-in-the-choice"
    for before, after in tried:
        changed = _changed_paths(before[0], after[0])
        assert changed <= _ACCEPTED | (_CALL_ACCOUNTING if called else set()), changed - _ACCEPTED
        # A call that was made ends the pre-leaf phase's SQL trace (#1127), which feeds one warning line only, and
        # stays in the route estimates and the spend slot.
        budget_changed = _changed(before[1], after[1])
        assert budget_changed <= {"pre_leaf", "catchup_open", "catchup_ended", "slot_taken", "t0", "covered_aside_seconds"} | (
                {"estimates", "covered_aside_called"} if called else set()), budget_changed
        assert before[3:7] == after[3:7]  # occurrence registry, larger-input pauses, lineage, focus


def _rv_make(seed):
    """The second review's generator (probe 10): covered turns kept or reordered, tool groups, twins."""
    rng = random.Random(777_000 + seed)
    turns, n = [], 0
    for t in range(rng.randint(5, 9)):
        rows = []
        n += 1
        rows.append({"role": "user", "content": rng.choice(["continue", "ok", "same question", f"q{t} " * rng.choice(
            [3, 50, 200])]), "timestamp": 1000.0 + n})
        for g in range(rng.choice([0, 0, 1, 1, 2])):
            k = rng.choice([1, 1, 2])
            cids = [rng.choice(["same", f"c{t}_{g}_{j}"]) if k == 1 else f"c{t}_{g}_{j}" for j in range(k)]
            n += 1
            rows.append({"role": "assistant", "content": rng.choice(["", "checking", "looking"]), "timestamp": 1000.0 + n,
                         "tool_calls": [{"id": c, "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
                                        for c in cids]})
            for c in cids:
                n += 1
                rows.append({"role": "tool", "tool_call_id": c, "timestamp": 1000.0 + n,
                             "content": rng.choice(["same result", f"res {t} " * rng.choice([2, 80, 250])])})
        n += 1
        rows.append({"role": "assistant", "content": rng.choice(["done", "ok", f"ans {t} " * rng.choice([3, 60, 220])]),
                     "timestamp": 1000.0 + n})
        turns.append(rows)
    kt = rng.randint(1, max(1, len(turns) - 3))
    big = rng.randrange(kt)
    turns[big][-1]["content"] = f"covered long {big} " * rng.choice([150, 400])
    flat = [r for t in turns for r in t]
    k = sum(len(t) for t in turns[:kt])
    kind = rng.choice(["all", "none", "mixed", "old", "new"])
    for i, r in enumerate(flat):
        if kind == "all" or (kind == "mixed" and rng.random() < 0.5) or (kind == "old" and i < k) or (
                kind == "new" and i >= k):
            r["message_uid"] = f"m{i}"
    if rng.random() < 0.2:
        for r in flat:
            if r["role"] != "user":
                r.pop("timestamp")
    keep = [i for i in range(kt) if rng.random() < 0.8 or i == big]
    order = keep + list(range(kt, len(turns) - 1))
    for _ in range(rng.choice([0, 0, 1, 2])):
        if len(order) > 1:
            a, b = rng.randrange(len(order)), rng.randrange(len(order))
            order[a], order[b] = order[b], order[a]
    view = [r for i in order for r in turns[i]] + turns[-1]
    cfg = dict(fresh_tail_count=rng.choice([2, 2, 3, 4]), leaf_chunk_tokens=rng.choice([200, 300, 600]),
               threshold_full_sweep_enabled=rng.random() < 0.4)
    return dict(flat=flat, k=k, view=view, cfg=cfg, uidmode=rng.choice([None, None, "off", "on"]),
                refused=rng.random() < 0.15, raise_first=rng.random() < 0.2)


def test_a_forced_overflow_pass_stays_main_s(tmp_path, monkeypatch, summaries):
    """The second review's chat 12 under an assembly cap: the retry stays out of forced-overflow recovery."""
    case = _rv_make(12)
    assert not case["uidmode"] and not case["refused"] and not case["raise_first"]

    def run(path):
        _state_db(path, [("S", None, None)])
        cap = max(400, int(count_messages_tokens(case["view"]) * random.Random(12).choice([0.4, 0.6, 0.8])))
        engine = _open(path, max_assembly_tokens=cap, survival_fit=False, dynamic_leaf_chunk_enabled=False,
                       dynamic_leaf_chunk_max=case["cfg"]["leaf_chunk_tokens"], temporal_rollups_enabled=False,
                       embeddings_enabled=False, **case["cfg"])
        engine.ingest(deepcopy(case["flat"]))
        ids = [row["store_id"] for row in _rows(engine)]
        _stage(engine, 0, ids[:case["k"]])
        engine._last_compacted_store_id = ids[case["k"] - 1]
        view = [{"role": "user", "content": _summary_part_text(engine._summary_frontier_nodes()[0])},
                *deepcopy(case["view"])]
        trail = []
        for _ in range(3):
            view = _fresh_pass(engine, view)
            trail.append((view, engine._last_compression_status, engine._last_compression_noop_reason))
            engine.note_turn_complete()
        return engine, trail

    outcomes = _ends_as_main(tmp_path, monkeypatch, run, summaries)
    assert outcomes[1]["result"][0][1] == "overflow_recovery"  # the first pass is forced-overflow recovery


class _Pending:
    def __init__(self, engine):
        self.session_id, self.conversation_key = engine._session_id, engine._hold_conversation_key()


@pytest.mark.parametrize("evidence", ["lookup-error", "ledger-off", "ledger-tables-missing", "refusal-waiting-in-memory"])
def test_no_retry_where_a_refusal_cannot_be_ruled_out(tmp_path, monkeypatch, summaries, evidence):
    persisted = lcm_compaction.ingest_ledger.persisted_lineage

    def transient(*args, **kwargs):
        if sys._getframe(1).f_code.co_name == "_lineage_holds_refused_compaction":
            raise sqlite3.OperationalError("database is locked")
        return persisted(*args, **kwargs)

    def run(path):
        monkeypatch.delenv("LCM_INGEST_LEDGER", raising=False)
        _state_db(path, [("S", None, None)])
        engine = _open_aside(path)
        view, _ = _seed(engine)
        if evidence == "refusal-waiting-in-memory":  # the reject hook's write failed, the refusal waits to be written
            monkeypatch.setattr(engine, "_write_emission_state", lambda *args: False)
            engine._pending_refused_emissions.add((_Pending(engine), engine._store.ingest_ledger_salt()))
        else:
            _refuse_lineage(engine)
        if evidence == "lookup-error":
            monkeypatch.setattr(lcm_compaction.ingest_ledger, "persisted_lineage", transient)
        elif evidence == "ledger-off":
            monkeypatch.setenv("LCM_INGEST_LEDGER", "off")
        elif evidence == "ledger-tables-missing":
            monkeypatch.setattr(engine._store, "ingest_ledger_state", lambda: "missing")
        try:
            return engine, engine.compress(view, current_tokens=count_messages_tokens(view))
        finally:
            monkeypatch.setattr(lcm_compaction.ingest_ledger, "persisted_lineage", persisted)

    _ends_as_main(tmp_path, monkeypatch, run, summaries)


def test_a_failed_retry_call_leaves_later_admission_as_main(tmp_path, monkeypatch, clock):
    """The retry's call hangs through the real escalation code. The next passes may do what main's may do."""
    calls = []
    _hanging_retry(monkeypatch, clock, calls)

    def run(path):
        engine = _open_one_route(path)
        view, _ = _seed(engine)
        first = _fresh_pass(engine, view)
        admitted = engine.should_compress(engine.threshold_tokens + 1)
        engine.note_turn_complete()
        without_head = [row for row in first if "old covered" not in str(row.get("content"))]
        second = engine.compress(without_head, current_tokens=count_messages_tokens(without_head))
        return engine, (first, admitted, second, engine._last_compression_status,
                        engine._summary_circuit_breaker.allows("m1"), engine._sweep_budget_hold_active())

    outcomes = _ends_as_main(tmp_path, monkeypatch, run)
    assert calls[0] == ("retry", "m1")  # the retry's call was made, and failed
    assert outcomes[1]["result"][1] is True and outcomes[1]["result"][3] == "compacted"


def test_a_failed_retry_call_rests_the_retry(tmp_path, monkeypatch, clock):
    """After a retry whose call failed, the retry is not tried in this conversation until its rest (the longer of the
    circuit's cooldown and the spend guard's window) has passed; main's own passes go on meanwhile. #3202: the rest
    starts right before the call, so it is counted from the call's start."""
    calls = []
    _hanging_retry(monkeypatch, clock, calls)
    engine = _open_one_route(tmp_path)
    try:
        view, _ = _seed(engine)
        _fresh_pass(engine, view)
        assert clock.tries == 1 and calls == [("retry", "m1")]
        engine.note_turn_complete()
        until = engine._covered_aside_brake[engine._hold_conversation_key()]
        clock.offset += until - time.monotonic() - 10
        _fresh_pass(engine, view)  # the same list each time: main refuses its first choice again
        assert clock.tries == 1 and ("retry", "m1") not in calls[1:]  # within the cooldown: no retry, no retry call
        engine.note_turn_complete()
        clock.offset += 11
        # After it the gate lets the attempt in again. (Here main itself stores from pass 1 on: its own refusal record
        # opens the stuck-window reset, which the attempt does not enter, so no second call is made.)
        assert not engine._covered_aside_rests()
    finally:
        engine.shutdown()


def test_a_retry_that_stops_before_its_call_does_not_rest(tmp_path, monkeypatch, clock):
    """The rest is for a failed call. A retry that ends before it calls the summariser is tried again at once."""
    calls = []
    _hanging_retry(monkeypatch, clock, calls)
    inside, summarize, choose = [], LCMEngine._summarize_selected_leaf, LCMEngine._choose_covered_leaf

    def choosing(self, *args):
        inside.append(True)
        try:
            return choose(self, *args)
        finally:
            inside.pop()

    monkeypatch.setattr(LCMEngine, "_choose_covered_leaf", choosing)
    monkeypatch.setattr(LCMEngine, "_summarize_selected_leaf",
                        lambda self, *args: ("break", None) if inside else summarize(self, *args))
    engine = _open_one_route(tmp_path)
    try:
        view, _ = _seed(engine)
        view = _fresh_pass(engine, view)
        engine.note_turn_complete()
        assert clock.tries == 1 and not calls
        _fresh_pass(engine, view)
        assert clock.tries == 2 and ("retry", "m1") not in calls
    finally:
        engine.shutdown()


def test_a_healthy_pass_pays_neither_the_gate_nor_the_save(tmp_path, monkeypatch, summaries):
    entered, paid = [], []
    real = LCMEngine._retry_covered_leaf
    monkeypatch.setattr(LCMEngine, "_retry_covered_leaf", lambda self, *args: entered.append(1) or real(self, *args))
    for name in ("_lineage_holds_refused_compaction", "_save_retry_scratch"):
        method = getattr(LCMEngine, name)
        monkeypatch.setattr(LCMEngine, name, lambda self, *args, _m=method, _n=name: paid.append(_n) or _m(self, *args))
    _state_db(tmp_path, [("S", None, None)])
    engine = _open_aside(tmp_path)
    try:
        view, ids = _seed(engine)
        view = [view[0], *view[2:]]  # the covered message is not shown: the first choice is new rows
        engine.compress(view, current_tokens=count_messages_tokens(view))
        assert not entered and not paid and _covered(engine) == ids[:6]  # #3202: main stores; the repair is not tried
    finally:
        engine.shutdown()


def test_a_retry_summary_error_is_logged_with_its_traceback(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    path = tmp_path / "chat"
    path.mkdir()
    engine, view = _fz5_chat(path, monkeypatch, 279, [])
    try:
        engine.compress(view, current_tokens=count_messages_tokens(view))
    finally:
        engine.shutdown()
    records = [r for r in caplog.records if "the repair failed" in r.getMessage()]
    assert len(records) == 1 and records[0].exc_info is not None
    assert "maximum context length exceeded" in caplog.text
