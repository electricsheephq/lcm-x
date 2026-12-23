"""#3761 (I11 progress, I3 coverage): a large tool result is stored twice, and the leaf ends at the first copy.

The whole list is matched to the store correctly. The chosen chunk was then matched a second time on its own. There a tool
result shown as an "[Externalized ...]" note prefers its latest stored copy, because no later message holds it back. The rows
between the two copies were then missing, so the pass paid for a summary that the publication refused, and so did every later one.

Synthetic rows only. The summariser is a stub; ingest, selection, matching and publication are real.
"""

from __future__ import annotations

import json
from copy import deepcopy

import pytest

from hermes_lcm import engine as engine_module
from hermes_lcm.engine import _summary_part_text
from tests.harness import make_engine
from tests.invariants.test_issue_3548_summary_text_order import TEXT, _late_row
from tests.test_issue_581_582_store_complete_survival import _engine, _stage

WORDS = " amber azure lilac ochre slate" * 60  # about 500 tokens a message
FIRST_COPY, SECOND_COPY = 42, 55


def _user(i):
    return {"role": "user", "content": f"[u{i}]{WORDS}", "timestamp": 1000.0 + i}


def _assistant(i, times=1):
    return {"role": "assistant", "content": f"[a{i}]{WORDS * times}"}


def _turns(low, high):
    return [row for i in range(low, high) for row in (_user(i), _assistant(i))]


def _tool_group():
    call = {"id": "call_big", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}
    text = "".join(f"line of a long tool result, number {i}\n" for i in range(7000))
    return ({"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "call_big", "tool_name": "terminal", "content": text})


@pytest.fixture
def calls(monkeypatch):
    seen = []

    def summarize(**kwargs):
        seen.append(kwargs["text"])
        return "Earlier turns.\nExpand for details about: turns", 1

    monkeypatch.setattr(engine_module, "summarize_with_escalation", summarize)
    return seen


@pytest.fixture
def engine(tmp_path):
    made = make_engine(tmp_path, embeddings_enabled=False)
    made.on_session_start("S", platform="local", context_length=128_000, conversation_id="agent:main:local:dm:local-1")
    yield made
    made.shutdown()


def _rows(engine):
    return engine._store.get_session_messages("S", limit=10_000)


def _result_ids(engine):
    return [int(row["store_id"]) for row in _rows(engine) if row["role"] == "tool"]


def _stored_again(engine):
    """The list shows the result once; the store holds a second copy of it, behind twelve more messages."""
    call, result = _tool_group()
    front = [*_turns(0, 20), call, result, _assistant(21, times=24), *_turns(22, 27), _user(27)]
    shown = engine._ingest_messages(front)
    engine._ingest_cursor, engine._ingest_cursor_needs_reconcile = 0, False
    engine.ingest([deepcopy(result)])
    view = [*shown, _assistant(27), *_turns(28, 45)]
    engine._ingest_cursor = len(shown)
    engine.ingest(view)
    return view


def _shown_twice(engine):
    """The list itself holds the result twice; one ordinary ingest stores it."""
    call, result = _tool_group()
    view = [*_turns(0, 20), call, result, _assistant(21, times=24), *_turns(22, 27), _user(27), deepcopy(result),
            _assistant(27), *_turns(28, 45)]
    return engine._ingest_messages(view)


def _compact(engine, view, caplog):
    caplog.clear()
    view = engine.compress(view, current_tokens=110_000)
    engine.note_turn_complete()
    refused = [record.getMessage() for record in caplog.records if "not contiguous" in record.getMessage()]
    return view, refused


def _frontier(engine):
    return int(engine._lifecycle.get_by_conversation(engine._conversation_id).current_frontier_store_id or 0)


def _leaves(engine):
    found = engine._store.connection.execute(
        "SELECT source_ids FROM summary_nodes WHERE source_type='messages' ORDER BY node_id")
    return [json.loads(ids) for (ids,) in found]


def _summarised(engine):
    return [store_id for leaf in _leaves(engine) for store_id in leaf]


def _assert_read(engine, calls):
    """Each leaf's rows are the rows whose text its own summary call read."""
    rows = {int(row["store_id"]): row for row in _rows(engine)}
    for leaf, text in zip(_leaves(engine), calls, strict=True):
        labels = [rows[store_id]["content"].split("]")[0] + "]" for store_id in leaf if rows[store_id]["content"].startswith("[")
                  and rows[store_id]["role"] != "tool"]
        assert labels and all(label in text for label in labels), (leaf, [label for label in labels if label not in text])
        assert text.count("[Externalized tool output") == sum(rows[store_id]["role"] == "tool" for store_id in leaf)


@pytest.mark.parametrize("chat", [_stored_again, _shown_twice], ids=["stored-again", "shown-twice"])
def test_a_result_stored_twice_does_not_stop_compaction(engine, calls, caplog, chat):
    view = chat(engine)
    engine._ingest_cursor = len(view)
    assert _result_ids(engine) == [FIRST_COPY, SECOND_COPY]
    view, refused = _compact(engine, view, caplog)
    assert (refused, engine._last_compression_status) == ([], "compacted")
    assert _leaves(engine)[0] == list(range(1, FIRST_COPY + 1))  # the first leaf ends at the first copy
    assert len(calls) == len(_leaves(engine))  # every paid call was kept
    _assert_read(engine, calls)
    for n in range(4):
        view, refused = _compact(engine, [*view, *_turns(100 + 3 * n, 103 + 3 * n)], caplog)
        assert (refused, engine._last_compression_status) == ([], "compacted")
    _assert_read(engine, calls)
    sources = _summarised(engine)
    assert _frontier(engine) > SECOND_COPY
    below = [int(row["store_id"]) for row in _rows(engine) if int(row["store_id"]) <= _frontier(engine)]
    # A copy that the list never shows is in no summary of its own; its text is, through the first copy.
    unseen = [SECOND_COPY] if chat is _stored_again else []
    assert sorted(sources) == [store_id for store_id in below if store_id not in unseen]


def test_a_leaf_without_any_row_is_still_refused(engine, calls, caplog):
    """A guard for the retry, green before it too: with no message placed by the whole list, no row is guessed. The
    summary is paid for by then, as before; nothing is stored and the frontier stays."""
    view = _stored_again(engine)
    engine._ingest_cursor = len(view)
    real = engine._matched_leaf_consumption

    def nothing_placed(leaf, chunk, dependents):
        run, kept = engine._compress_run, engine._compress_run.store_ids_by_message_id
        run.store_ids_by_message_id = {}
        try:
            return real(leaf, chunk, dependents)
        finally:
            run.store_ids_by_message_id = kept

    engine._matched_leaf_consumption = nothing_placed
    _view, refused = _compact(engine, view, caplog)
    assert refused == [] and _summarised(engine) == [] and _frontier(engine) == 0
    assert engine._last_compression_noop_reason == "selected leaf chunk lacks raw store lineage"


@pytest.mark.parametrize("foreign", [False, True], ids=["own-row", "row-of-another-conversation"])
def test_a_copy_of_another_conversation_costs_no_call(tmp_path, calls, caplog, foreign):
    """#3548's second choice asks before it pays whether the leaf can be stored. The first copy can belong to another
    conversation of the same session; then the publication would refuse the leaf, so nothing is paid."""
    engine = _engine(tmp_path, context_length=128_000, leaf_chunk_tokens=24_000, dynamic_leaf_chunk_max=24_000,
                     embeddings_enabled=False)
    try:
        shown = _shown_twice(engine)
        _stage(engine, 0, [1, 2, 3, 4])
        engine._last_compacted_store_id = 4
        _late_row(engine, TEXT)
        if foreign:
            engine._store.connection.execute("UPDATE messages SET conversation_id = 'other' WHERE store_id = ?", (FIRST_COPY,))
            engine._store.connection.commit()
        head = {"role": "user", "content": _summary_part_text(engine._summary_frontier_nodes()[0]) + "\n\n" + TEXT}
        view = [head, *shown[4:]]
        engine._ingest_cursor = len(view)
        _compact(engine, view, caplog)
        if foreign:
            assert (len(calls), len(_leaves(engine))) == (0, 1)
        else:
            assert _leaves(engine)[1] == list(range(5, FIRST_COPY + 1))
    finally:
        engine.shutdown()
