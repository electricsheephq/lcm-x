"""A later release's shorter summary head can be replayed after rollback."""

import json
import re
import sqlite3
from contextlib import contextmanager
from copy import deepcopy
from types import SimpleNamespace

import pytest

from hermes_lcm import compaction, host_uid_emit, summary_prefix
from hermes_lcm import engine as lcm_engine
from hermes_lcm.dag import SummaryNode
from hermes_lcm.engine import LCMEngine
from tests.harness import pin_char_counter
from tests.test_issue_581_582_store_complete_survival import _engine, _frontier, _rows, _turn, summaries  # noqa: F401


SEPARATOR = "\n\n---\n\n"
HINT_LINE = "Expand for details about: turns"
SHORT_HEAD = "[Recent Summary (d0, node 1)]\nEarlier turns.\n[Expand for details: turns]"
HEADER = re.compile(r"\[(?:Recent|Session Arc|Durable|Depth-\d+) Summary \(d\d+, node (\d+)\)\]\n")


def _node(summary=f"Earlier turns.\n{HINT_LINE}", *, hint="turns", node_id=1, session="S", depth=0):
    return SummaryNode(node_id=node_id, session_id=session, depth=depth, summary=summary, expand_hint=hint)


def test_short_form():
    cases = (
        (_node(), SHORT_HEAD),
        (_node("Earlier turns.\nExpand for details about: another topic"), None),
        (_node("Earlier turns."), None),
        (_node(f"Earlier turns.\n{HINT_LINE}\nMore text."), None),
        (_node("Earlier turns.\nExpand for details about:", hint=""), None),
        (_node(HINT_LINE), None),
        (_node(f" \r\n\t\r\n{HINT_LINE}"), None),
        (_node(f"Earlier turns.\n\n{HINT_LINE}"), SHORT_HEAD.replace("turns.\n", "turns.\n\n")),
        (_node(f"Earlier turns.  \r\n\t\r\n  {HINT_LINE} \t\r\n \t\r\n"),
         SHORT_HEAD.replace("turns.\n", "turns.  \r\n\t\n")),
        (_node(f"Earlier turns.\n{HINT_LINE}\n{HINT_LINE}"),  # only the last line repeats the bracket
         SHORT_HEAD.replace("turns.\n", f"turns.\n{HINT_LINE}\n")),
        (_node(depth=1), SHORT_HEAD.replace("Recent Summary (d0", "Session Arc Summary (d1")),
        (_node(depth=4), SHORT_HEAD.replace("Recent Summary (d0", "Depth-4 Summary (d4")),
    )
    shorten = getattr(summary_prefix, "_short_summary_part_text", lambda node: None)
    assert [shorten(node) for node, _ in cases] == [expected for _, expected in cases]


def test_verify_long_short_and_mixed_parts():
    nodes = {1: _node(), 2: _node(node_id=2), 3: _node(node_id=3, session="other")}
    long = summary_prefix._summary_part_text(nodes[1])
    second = SHORT_HEAD.replace("node 1", "node 2")
    wrong_session = SHORT_HEAD.replace("node 1", "node 3")
    wrong_depth = SHORT_HEAD.replace("Recent Summary (d0", "Session Arc Summary (d1")
    cases = (
        (long, [1]),
        (SHORT_HEAD, [1]),
        (long + SEPARATOR + second, [1, 2]),
        (SHORT_HEAD + SEPARATOR + summary_prefix._summary_part_text(nodes[2]), [1, 2]),
        (SHORT_HEAD.replace("Earlier", "earlier"), []),
        (wrong_session, []),
        (wrong_depth, []),
    )
    assert [summary_prefix.verify_summary_prefix(text + "\n\nTail", nodes.get, {"S"}.__contains__)
            for text, _ in cases] == [(len(text) if ids else None, ids) for text, ids in cases]


@contextmanager
def _open(home):
    engine = _engine(home, embeddings_enabled=False, temporal_rollups_enabled=False,
                     dynamic_leaf_chunk_enabled=False, survival_fit=False)
    engine._hermes_home = engine._store._hermes_home = str(home)
    try:
        yield engine
    finally:
        engine.shutdown()


def _head_ids(view):
    return [int(node_id) for row in view for node_id in HEADER.findall(row["content"])]


def _raw_turns(start, stop, uids):
    rows = [row for i in range(start, stop) for row in _turn(f"turn-{i}", 1000.0 + i)]
    if uids:
        for i, row in enumerate(rows, start * 2):
            row["message_uid"] = f"host-{i}"
    return rows


def _stored_positions(engine):
    return [(row["store_id"], row["role"], row["content"]) for row in _rows(engine)]


def _print_the_hint_once(monkeypatch):
    """Print as the later release will. Its stored receipts then describe the short block as well."""
    long = lcm_engine._summary_part_text
    monkeypatch.setattr(lcm_engine, "_summary_part_text", lambda node: long(node).replace(f"\n{HINT_LINE}", "", 1))


def _change_the_receipt_format(home):
    """A receipt with a version number that this release does not know proves nothing to it."""
    with sqlite3.connect(home / "lcm.db") as db:
        receipts = db.execute("SELECT key, value FROM metadata WHERE key LIKE 'compaction_commit_proof%'").fetchall()
        assert receipts
        db.executemany("UPDATE metadata SET value = ? WHERE key = ?",
                       [(json.dumps({**json.loads(value), "version": 99}), key) for key, value in receipts])


def _run(home, monkeypatch, phase, uids, *, later_release, receipt):
    """Compact with one release, stop, then open the store with this one."""
    home.mkdir()
    seed, new = _raw_turns(0, 7, uids), _raw_turns(7, 12 if phase == "compact" else 8, uids)
    with monkeypatch.context() as patched:
        if later_release:
            _print_the_hint_once(patched)
        with _open(home) as engine:
            assert engine._uid_recognition_enabled() == uids
            view = engine.compress(deepcopy(seed), current_tokens=24_000, force=True)
            assert engine.last_compression_status == "compacted"
            position = _frontier(engine)
    heads = [row["content"] for row in view if HEADER.search(row["content"])]
    assert heads and all((HINT_LINE in head) is not later_release for head in heads)
    if receipt == "unreadable":
        _change_the_receipt_format(home)
    with _open(home) as engine:
        if phase == "compact":
            result = engine.compress(deepcopy(view) + new, current_tokens=24_000, force=True)
            assert engine.last_compression_status == "compacted"
            assert _frontier(engine) > position
            outcome = _head_ids(result)
            assert outcome and len(outcome) == len(set(outcome))
        else:
            engine.ingest(deepcopy(view) + new)
            outcome = engine._ingest_cursor
        rows = _stored_positions(engine)
        assert not [row for row in rows if HEADER.search(row[2])], "a summary block was stored as a message"
        return rows, _frontier(engine), outcome


@pytest.mark.parametrize("receipt", ["readable", "unreadable"])
@pytest.mark.parametrize("phase", ["turn", "compact"])
@pytest.mark.parametrize("uids", [False, True], ids=["no-uids", "uids"])
def test_going_back_from_the_later_release(tmp_path, monkeypatch, summaries, phase, uids, receipt):  # noqa: F811
    pin_char_counter(monkeypatch)
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", True)
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "on" if uids else "off")
    # A real lineage includes the database path. Pin it across the two stores.
    monkeypatch.setattr(LCMEngine, "_host_uid_lineage_key", lambda *args, **kwargs: ("synthetic:S", None))
    later, same = (_run(tmp_path / name, monkeypatch, phase, uids, later_release=name == "later", receipt=receipt)
                   for name in ("later", "same"))
    assert later == same


def test_replayed_frontier_accepts_short_span(tmp_path, monkeypatch, summaries):  # noqa: F811
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "off")
    with _open(tmp_path) as engine:
        output = engine.compress(_raw_turns(0, 7, False), current_tokens=24_000, force=True)
        assert engine.last_compression_status == "compacted"
        index, head = next((i, row) for i, row in enumerate(output) if HEADER.search(row["content"]))
        span = head["content"]
        entry = SimpleNamespace(generated_span=span, output_index=index, kind="summary")
        monkeypatch.setattr(engine, "_compress_occurrences", {id(head): (entry, None)})
        state = compaction._CompressionState(anchor_source_messages=output, working_messages=output[:index] + output[index + 1:])
        long_covered = engine._replayed_head_covers_frontier(state)
        entry.generated_span = span.replace(f"\n{HINT_LINE}", "")
        short_covered = engine._replayed_head_covers_frontier(state)
        short = entry.generated_span
        entry.generated_span = short.replace("Earlier", "earlier")
        changed_covered = engine._replayed_head_covers_frontier(state)
        entry.generated_span = f"A quote: {short}"
        quoted_covered = engine._replayed_head_covers_frontier(state)
        assert (long_covered, short_covered, changed_covered, quoted_covered) == (True, True, False, False)
