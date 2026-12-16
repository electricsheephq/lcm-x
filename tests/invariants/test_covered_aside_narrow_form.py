"""#3202 in its ruled, narrow form: a refused compaction keeps the retry out, a retry that acts stores one leaf and the
call returns, and a retry without a result leaves the pass as it is without the retry (I1, I2, I11)."""

from copy import deepcopy
import random

import pytest

import hermes_lcm.compaction as lcm_compaction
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
    assert entered and not any(entered)  # the retry was tried and gave no result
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


def _same(before, after):
    try:
        return before is after or bool(before == after)
    except Exception:
        return False


@pytest.mark.parametrize("chat", ["covered-row-in-the-choice", "summary-call-raises"])
def test_a_retry_that_prepares_and_gives_no_result_puts_the_shared_state_back(tmp_path, monkeypatch, summaries, chat):
    """Every field of the save-and-restore list equals its value before the retry; no larger-input pause was applied."""
    records = []
    real = LCMEngine._retry_covered_leaf
    select = LCMEngine._select_leaf_candidate
    seconds = []

    def second_selection(self, state, leaf, *args):
        if leaf.aside_count:
            seconds.append(leaf)
        return select(self, state, leaf, *args)

    def watched(self, state, leaf, *args):
        cache = self._active_leaf_budget_cache()
        registry = self._compress_occurrences
        before = (dict(vars(self)), dict(vars(state.budget)), (cache.focus_topic, cache.frontier, cache.failed)
                  if cache is not None else None, dict(registry or {}), dict(lcm_compaction.larger_input_paused_until),
                  leaf.missing_raw_lineage, state.focus_topic, len(seconds))
        got = real(self, state, leaf, *args)
        after = (dict(vars(self)), dict(vars(state.budget)), (cache.focus_topic, cache.frontier, cache.failed)
                 if cache is not None else None, dict(registry or {}), dict(lcm_compaction.larger_input_paused_until),
                 leaf.missing_raw_lineage, state.focus_topic, len(seconds))
        records.append((got, before, after))
        return got

    monkeypatch.setattr(LCMEngine, "_select_leaf_candidate", second_selection)
    monkeypatch.setattr(LCMEngine, "_retry_covered_leaf", watched)
    path = tmp_path / "chat"
    path.mkdir()
    if chat == "summary-call-raises":
        engine, view = _fz5_chat(path, monkeypatch, 279, [])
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
    for before, after in tried:
        engine_before, engine_after = before[0], after[0]
        changed = {key for key in engine_before.keys() | engine_after.keys()
                   if not _same(engine_before.get(key), engine_after.get(key))}
        assert changed <= _ACCEPTED, changed - _ACCEPTED
        budget_changed = {key for key in before[1].keys() | after[1].keys()
                          if not _same(before[1].get(key), after[1].get(key))}
        # The failed call ends the pre-leaf phase's SQL trace (#1127), which feeds one warning line only.
        assert budget_changed <= ({"pre_leaf"} if chat == "summary-call-raises" else set()), budget_changed
        assert before[2:7] == after[2:7]  # selection cache, occurrence registry, larger-input pauses, lineage, focus
