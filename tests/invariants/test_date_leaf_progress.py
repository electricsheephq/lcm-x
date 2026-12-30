"""#1555 (I3, I11). Fill the front of a leaf with copies a previous pass already covered."""
import json
import random

import pytest

from tests.date_settings import PLAIN_SUMMARIES
from tests.invariants.test_issue_2819_escape_memo_eviction import (
    _chunk_row, _escape_on, _new_turns, _pass, _retained, lines as _lines, summaries as _summaries,  # noqa: F401
)
from tests.test_host_uid_shadow import _state_db
from tests.test_issue_1162_retained_escape import _engine, _frontier, _rows


lines = _lines
summaries = _summaries


def _old_store(home, seed, log, calls, settings):
    rng = random.Random(seed)
    home.mkdir()
    _state_db(home, [("S", None, None)])
    n = rng.randint(8, 70)
    engine = _engine(home, False, fresh_tail_count=n + 2, leaf_chunk_tokens=200_000,
                     dynamic_leaf_chunk_max=200_000, dynamic_leaf_chunk_enabled=False, **settings)
    try:
        retained = [_retained(i) for i in range(1, n + 1)]
        for row in rng.sample(retained, n // 5):
            row["content"] = "continue"
        chunk = [_chunk_row(i) for i in range(2 * rng.randint(3, 10))]
        tail = _new_turns("tail", 1, 9000)
        system = [{"role": "system", "content": "Keep notes."}] if seed % 2 else []
        original = [*system, *retained, *chunk, *tail]
        engine.ingest(original)
        view = [*system, *chunk, *map(dict, retained), *tail]
        engine._ingest_cursor = len(view)
        before = _rows(engine)
        view, first = _pass(engine, view, log)
        assert first["escaped"] == n
        assert view and view[-2:] == tail
        assert all(any(node.summary in row["content"] for row in view) for node in engine._summary_frontier_nodes())
        assert _rows(engine) == before

        # Older stores remembered only the newest escapes. Leave at least one unrecognised copy at the head.
        key = engine._replay_snapshot_metadata_key("retained_escape")
        memo = engine._store.read_metadata_json(key)
        engine._store.write_metadata_json([key], json.dumps(memo[rng.randrange(1, n):]))
        engine._retained_escape_memos = {}
        budget = rng.randint(12, 24) * n
        engine._config.leaf_chunk_tokens = engine._config.dynamic_leaf_chunk_max = budget
        new = _new_turns("N", n + 8, 10000)
        view = [*view, *new]
        engine.ingest(view)
        engine._ingest_cursor = len(view)
        before = _rows(engine)
        start, paid = _frontier(engine), len(calls)
        view, step = _pass(engine, view, log)
        assert view and view[-2:] == new[-2:]
        assert all(any(node.summary in row["content"] for row in view) for node in engine._summary_frontier_nodes())
        assert _rows(engine) == before
        return step["frontier"], len(calls) - paid if step["frontier"] == start else 0
    finally:
        engine.shutdown()


@pytest.mark.parametrize("seed", range(200))
def test_dates_never_leave_the_frontier_behind(tmp_path, seed, lines, summaries):
    plain, wasted = _old_store(tmp_path / "plain", seed, lines, summaries, PLAIN_SUMMARIES)
    dated, discarded = _old_store(tmp_path / "dated", seed, lines, summaries, {})
    assert dated >= plain and discarded <= wasted, (plain, dated, wasted, discarded)


def test_full_leaf_uses_the_plain_request_before_spending_a_call(tmp_path, monkeypatch):
    from hermes_lcm import engine as writer
    from tests.harness import engine_context, pin_char_counter

    pin_char_counter(monkeypatch)
    requests = []

    def summarize(**kwargs):
        requests.append((kwargs["prompt_version"], kwargs.get("policy_context"), str(kwargs["text"]),
                         kwargs["source_tokens"], kwargs["token_budget"]))
        return "Earlier turns.\nExpand for details about: turns", 1

    monkeypatch.setattr(writer, "summarize_with_escalation", summarize)
    rows = _new_turns("Q", 40, 1000)
    for name, options in (("plain", PLAIN_SUMMARIES), ("dated", {})):
        home = tmp_path / name
        home.mkdir()
        with engine_context(home, window=64000, conversation_id="conv", fresh_tail_count=2,
                            leaf_chunk_tokens=300, context_threshold=0.001,
                            dynamic_leaf_chunk_max=300, threshold_full_sweep_enabled=False,
                            dynamic_leaf_chunk_enabled=False, **options) as engine:
            view = list(map(dict, rows))
            engine.ingest(view)
            result = engine.compress(view, current_tokens=engine.threshold_tokens + 1)
            assert result and result[-2:] == view[-2:]
            assert _frontier(engine) > 0
            assert len(_rows(engine)) == len(rows)
            assert all(any(node.summary in row["content"] for row in result)
                       for node in engine._summary_frontier_nodes())
    assert len(requests) == 2 and requests[0] == requests[1]
    assert requests[0][:2] == (1, None)


def test_retry_keeps_at_least_the_plain_prefix(tmp_path, monkeypatch):
    from hermes_lcm import engine as writer
    from tests.harness import engine_context, pin_char_counter

    pin_char_counter(monkeypatch)
    rows = [{"role": "user", "content": "first " * 5100}]
    rows.extend({"role": "user", "content": f"Follow up {i}"} for i in range(60))
    stamps = {id(row): (i, 1795503900, True) for i, row in enumerate(rows, 1)}
    prefixes = []

    def summarize(**kwargs):
        requests.append(kwargs)
        if len(requests) == 1:
            kwargs["provenance"]["context_length_error"] = True
            return "Shortened.", 3
        return "Earlier turns.", 1

    monkeypatch.setattr(writer, "summarize_with_escalation", summarize)
    for name, options in (("plain", PLAIN_SUMMARIES), ("dated", {})):
        home = tmp_path / name
        home.mkdir()
        requests = []
        with engine_context(home, window=64000, leaf_chunk_tokens=24000, **options) as engine:
            chosen, _, _, level, attempts = engine._summarize_leaf_chunk_with_rescue(
                rows, **({"stamps": stamps, "policy_context": "Time labels."} if not options else {}),
            )
            assert len(requests) == attempts == 2 and level == 1
            assert chosen == rows[:len(chosen)]
            prefixes.append(len(chosen))
    assert prefixes[1] >= prefixes[0]
