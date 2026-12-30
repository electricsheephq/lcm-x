"""I1/I2: LCM's own summary block at the head whose emission mark is older than the block (#3248).

A later pass added one more summary, so the mark names only the first ones. The next pass must go past the block, and must
still stop at everything in it that is not LCM's own."""

import logging
from collections import Counter
from copy import deepcopy

import pytest

from hermes_lcm import engine as lcm_engine, host_uid_emit
from hermes_lcm.dag import SummaryNode
from hermes_lcm.emission_projection import _emission_identity
from hermes_lcm.summary_prefix import _summary_part_text
from tests.invariants.test_issue_3360_head_shapes import (
    _REFUSAL, _SEPARATOR, _SKIP, _assert_skip_refused, _frontier, _open_engine, _seed_head, _stamped_turn, _stored_rows,
    _verified_parts, _with_engine_uid,
)
from tests.test_host_uid_shadow import _state_db
from tests.test_issue_581_582_store_complete_survival import _covered, _rows

_MINE = "Please also look at the second file."


@pytest.fixture
def scene(tmp_path, monkeypatch, caplog):
    """An engine, its list with the full block at the head, and a proof that names the block without its last summary."""
    monkeypatch.delenv("LCM_HOST_MESSAGE_UID", raising=False)
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", True)
    monkeypatch.setattr(
        lcm_engine, "summarize_with_escalation",
        lambda **kw: ("Condensed history.\nExpand for details about: prior turns", 1),
    )
    _state_db(tmp_path, [("S", None, None)])
    caplog.set_level(logging.INFO, logger="hermes_lcm")
    engine = _open_engine(tmp_path, "conv")
    seed = [row for i in range(4) for row in _stamped_turn(f"covered-{i}", 100 + i)]
    tail = [row for i in range(7) for row in _stamped_turn(f"backlog-{i}", 200 + i, tool=i == 2)]
    _short, head, _ids, frontier = _seed_head(engine, "conv", seed, tail)
    parts = head["content"].split(_SEPARATOR)
    assert len(parts) == 4
    old = {"role": "user", "content": _SEPARATOR.join(parts[:-1])}
    engine._ingest_cursor = 1 + len(tail)
    engine._pending_emission_candidates = [{
        "kind": "summary", "span": old["content"], "row": old, "full_identity": _emission_identity(old),
    }]
    engine._record_compress_commit_proof(seed + tail, [old, *tail])
    engine._persist_compress_commit_proof(engine._compress_commit_proof)
    _with_engine_uid(engine, head)
    yield engine, head, tail, parts, old["content"], frontier
    engine.shutdown()


def _marked(engine, view, mark):
    occurrences, v4 = engine._replay_occurrences(view)
    entry, identity = occurrences[0]
    assert v4 and entry.generated_span == mark and identity is not None, "the mark names the older part of the block"
    return occurrences


def test_a_pass_goes_past_a_block_with_an_older_mark(scene, caplog):
    engine, head, tail, _parts, mark, frontier = scene
    _verified_parts(engine, head["content"], frontier)
    view = [head, *tail]
    _marked(engine, view, mark)
    before = _stored_rows(engine)
    caplog.clear()
    engine.compress(deepcopy(view), current_tokens=2_000, force=True)
    assert _REFUSAL not in caplog.text
    assert _SKIP in caplog.text
    end = _frontier(engine, "conv")
    assert end > frontier
    assert Counter(_covered(engine)) == Counter(row["store_id"] for row in _rows(engine) if row["store_id"] <= end)
    assert _stored_rows(engine) == before


def _joined(head, text, separator="\n\n"):
    return {**head, "content": head["content"] + separator + text}


@pytest.mark.parametrize("told", [True, False], ids=["host-names-the-joined-row", "host-says-nothing"])
@pytest.mark.parametrize("what", ["message", "quote", "quote-of-the-first"])
def test_what_a_person_wrote_behind_the_block_stops_the_pass(scene, monkeypatch, caplog, what, told):
    engine, head, tail, parts, mark, _frontier_id = scene
    row = {"message": _joined(head, _MINE), "quote": _joined(head, parts[-1], _SEPARATOR),
           "quote-of-the-first": _joined(head, parts[0], _SEPARATOR)}[what]
    if told:
        row["_absorbed_message_uids"] = ["a-persons-row"]
    view = [row, *tail]
    if what != "message":
        assert engine._verified_lcm_summary_prefix(row["content"])[0] == len(row["content"]), "the quote is ours to the letter"
    _assert_skip_refused(engine, view, row, _marked(engine, view, mark), "conv", monkeypatch, caplog)


def test_a_quote_of_a_merged_summary_that_the_host_joined_stops_the_pass(scene, monkeypatch, caplog):
    """The quoted summary went into a larger one, so no summary stands twice: only the host's note of the join tells."""
    engine, head, tail, _parts, mark, frontier = scene
    larger = engine._dag.get_node(engine._verified_lcm_summary_prefix(head["content"])[1][0])
    assert larger.source_type == "nodes"
    quoted = engine._dag.get_node(larger.source_ids[0])
    row = {**_joined(head, _summary_part_text(quoted), _SEPARATOR), "_absorbed_message_uids": ["a-persons-row"]}
    nodes = _verified_parts(engine, row["content"], frontier)
    assert len(set(nodes)) == len(nodes)
    view = [row, *tail]
    _assert_skip_refused(engine, view, row, _marked(engine, view, mark), "conv", monkeypatch, caplog)


def test_a_summary_past_the_frontier_stops_the_pass(scene, monkeypatch, caplog):
    engine, head, tail, _parts, mark, frontier = scene
    extra = engine._dag.add_node(SummaryNode(
        session_id="S", source_ids=[frontier + 1], summary="Additional summary part.", token_count=12,
    ))
    row = _joined(head, _summary_part_text(engine._dag.get_node(extra)), _SEPARATOR)
    _verified_parts(engine, row["content"], frontier + 1)
    view = [row, *tail]
    _assert_skip_refused(engine, view, row, _marked(engine, view, mark), "conv", monkeypatch, caplog)


def test_a_block_without_our_id_stops_the_pass(scene, monkeypatch, caplog):
    engine, head, tail, _parts, mark, _frontier_id = scene
    row = {**head, "message_uid": "a-persons-row"}
    view = [row, *tail]
    _assert_skip_refused(engine, view, row, _marked(engine, view, mark), "conv", monkeypatch, caplog)
