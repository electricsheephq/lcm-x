"""A summary carrier and a visible occurrence can claim the same stored row (I1, I2, I11)."""

from collections import Counter
from copy import deepcopy

import pytest

from hermes_lcm.tokens import count_messages_tokens
from tests.invariants.test_covered_messages_aside import (
    _call,
    _emitted_carrier,
    _open_aside,
    _result,
    _staged_view,
    _user,
)
from tests.test_host_uid_shadow import _state_db
from tests.test_issue_581_582_store_complete_survival import _covered, _rows
from tests.test_issue_581_582_store_complete_survival import summaries as summaries


def _chat(engine, order, *, uid=True, short=False, tail_holder=False, head_source=7):
    texts = (
        "continue", "old covered " * 90, "old second " * 480, "covered neighbour",
        "first new " * 25, "second new " * 25, "continue", "reply eight " * (220 if short else 25),
        "continue", "recent reply",
    )
    if tail_holder:
        texts = (*texts[:7], "recent reply")
    stored = [_user(text, n, uid=uid) for n, text in enumerate(texts, 1)]
    for row in stored[1::2]:
        row["role"] = "assistant"
    view, ids = _staged_view(engine, stored, 4, [n - 1 for n in order])
    if head_source is not None:
        _emitted_carrier(engine, view, stored[0]["content"], ids[head_source - 1])
    return view, dict(zip((row["timestamp"] for row in stored), ids))


def _persist_head(engine, view):
    proof = engine._last_emission_descriptors.copy()
    proof["output"] = [engine._proof_replay_identity(row, strip_carrier=False) for row in view]
    proof["output_effective"] = [key for key in engine._occurrence_replay_identities(view, proof)[1] if key is not None]
    engine._persist_compress_commit_proof(proof)


def _assert_pass(engine, monkeypatch, view, ids, initially_covered, *, head=None):
    """Check durable leaf coverage against host occurrences, including an emitted carrier's payload."""
    emit = engine._emit_summary_carrier
    summarize = engine._summarize_leaf_chunk_with_rescue
    carriers = []
    read = set()

    def observe(summary, leading, result, selected, candidate, carried, source_id=None):
        first = selected[0] if selected else None
        carried, tail = emit(summary, leading, result, selected, candidate, carried, source_id)
        if first is not None and carried is first:
            carriers.append((result[-1], carried))
        return carried, tail

    def capture_read(*args, **kwargs):
        answer = summarize(*args, **kwargs)
        read.update(row.get("timestamp") for row in answer[0])
        return answer

    with monkeypatch.context() as patch:
        patch.setattr(engine, "_emit_summary_carrier", observe)
        patch.setattr(engine, "_summarize_leaf_chunk_with_rescue", capture_read)
        result = engine.compress(view, current_tokens=count_messages_tokens(view))

    coverage = Counter(_covered(engine))
    visible = {row.get("timestamp") for row in result}
    visible.update(carried.get("timestamp") for carrier, carried in carriers if carrier in result)
    for row in view:
        stamp = row.get("timestamp")
        if stamp not in ids or stamp in visible:
            continue
        assert coverage[ids[stamp]], f"occurrence {stamp} left without coverage of row {ids[stamp]}"
    if head is not None and head not in result:
        assert coverage[ids[1001.0]], "the text behind the incoming head left without coverage"
    assert all(count == 1 for count in coverage.values()), coverage
    still_shown = {ids[stamp] for stamp in visible if stamp in ids}
    assert not still_shown.intersection(coverage.keys() - initially_covered), (still_shown, coverage)
    return result, read


def test_a_current_store_consumes_the_double_claim_through_the_host_message(tmp_path, monkeypatch, summaries, caplog):
    _state_db(tmp_path, [("S", None, None)])
    engine = _open_aside(tmp_path)
    try:
        view, ids = _chat(engine, [2, 3, 5, 6, 7, 8, 9, 10])
        before = _rows(engine)
        already = set(_covered(engine))
        result, read = _assert_pass(engine, monkeypatch, view, ids, already, head=view[0])
        assert set(_covered(engine)) - already == {ids[stamp] for stamp in (1005.0, 1006.0, 1007.0, 1008.0)}, caplog.text
        assert len(summaries) == 1 and summaries[0].count("continue") == 1
        assert 1007.0 in read and None not in read
        assert view[0] not in result and view[5] not in result and result[-2:] == view[-2:]
        assert _rows(engine) == before
    finally:
        engine.shutdown()


def test_second_choice_covers_a_stored_copy_of_the_host_message(tmp_path, monkeypatch, summaries):
    _state_db(tmp_path, [("S", None, None)])
    engine = _open_aside(tmp_path)
    try:
        original = {**_call(1), "timestamp": 1001.0}
        copy = {**original}
        copy.pop("message_uid")
        stored = [
            _user("old covered " * 480, 0), original, {**_result(2, "old output"), "timestamp": 1002.0},
            _user("new source " * 30, 3), copy, {**_result(5, "new output " * 60), "timestamp": 1005.0},
            _user("newest question", 6), {**_user("recent reply", 7), "role": "assistant"},
        ]
        shown = (0, 3, 4, 5, 6, 7)
        view, ids = _staged_view(engine, stored, 3, shown)
        view[3]["message_uid"] = original["message_uid"]
        before = _rows(engine)
        already = set(_covered(engine))
        assert already == set(ids[:3])
        assert engine._host_uid_resolve(view, covered_aside=True)[3]["store_id"] == ids[1]
        visible_ids = {stored[i]["timestamp"]: ids[i] for i in shown}
        result, _ = _assert_pass(engine, monkeypatch, view, visible_ids, already)
        assert engine.last_compression_status == "compacted"
        assert set(_covered(engine)) - already == set(ids[3:6])
        assert len(summaries) == 1 and result[-2:] == view[-2:]
        assert _rows(engine) == before
    finally:
        engine.shutdown()


@pytest.mark.parametrize("cold", [False, True], ids=["warm", "cold"])
@pytest.mark.parametrize("short", [False, True], ids=["full-choice", "before-row-eight"])
@pytest.mark.parametrize("uid", [True, False], ids=["host-ids", "timestamps"])
def test_a_reordered_holder_never_claims_an_equal_occurrence(tmp_path, monkeypatch, summaries, uid, cold, short):
    _state_db(tmp_path, [("S", None, None)])
    engine = _open_aside(tmp_path)
    try:
        view, ids = _chat(engine, [2, 3, 5, 6, 9, 8, 7, 10], uid=uid, short=short)
        if cold:
            _persist_head(engine, view)
            engine.shutdown()
            engine = _open_aside(tmp_path)
            assert engine._active_emission_proof()["emissions"][0]["retained_source"]["store_id"] == ids[1007.0]
        before = _rows(engine)
        already = set(_covered(engine))
        result, _ = _assert_pass(engine, monkeypatch, view, ids, already, head=view[0])
        assert result == view
        assert set(_covered(engine)) == already and not summaries
        assert _rows(engine) == before
    finally:
        engine.shutdown()


@pytest.mark.parametrize("head_source", [None, 1], ids=["plain-head", "row-one-carrier"])
@pytest.mark.parametrize("cold", [False, True], ids=["warm", "cold"])
@pytest.mark.parametrize("short", [False, True], ids=["full-choice", "before-row-eight"])
@pytest.mark.parametrize("uid", [True, False], ids=["host-ids", "timestamps"])
def test_second_choice_refuses_a_reordered_occurrence(tmp_path, monkeypatch, summaries, uid, cold, short, head_source):
    _state_db(tmp_path, [("S", None, None)])
    engine = _open_aside(tmp_path)
    try:
        view, ids = _chat(engine, [2, 3, 5, 6, 9, 8, 7, 10], uid=uid, short=short, head_source=head_source)
        if cold:
            if head_source is not None:
                _persist_head(engine, view)
            engine.shutdown()
            engine = _open_aside(tmp_path)
            if head_source is not None:
                assert engine._active_emission_proof()["emissions"][0]["retained_source"]["store_id"] == ids[1001.0]
        before = _rows(engine)
        already = set(_covered(engine))
        sent = deepcopy(view)
        result, _ = _assert_pass(engine, monkeypatch, view, ids, already)
        assert result == view == sent
        assert set(_covered(engine)) == already and not summaries
        assert _rows(engine) == before
    finally:
        engine.shutdown()


def test_a_fresh_tail_holder_is_not_summarized_behind_its_back(tmp_path, monkeypatch, summaries):
    _state_db(tmp_path, [("S", None, None)])
    engine = _open_aside(tmp_path)
    try:
        view, ids = _chat(engine, [2, 3, 5, 6, 7, 8], tail_holder=True)
        already = set(_covered(engine))
        result, _ = _assert_pass(engine, monkeypatch, view, ids, already, head=view[0])
        assert result == view and set(_covered(engine)) == already and not summaries

        _persist_head(engine, result)
        engine.shutdown()
        engine = _open_aside(tmp_path)
        turn = [_user("a new question", 20), {**_user("answer", 21), "role": "assistant"}]
        view = result + turn
        engine.ingest(deepcopy(view))
        ids.update({row["observed_at"]: row["store_id"] for row in _rows(engine)
                    if row["observed_at"] in {message["timestamp"] for message in turn}})
        _, read = _assert_pass(engine, monkeypatch, view, ids, already, head=view[0])
        assert ids[1007.0] not in _covered(engine) or 1007.0 in read
    finally:
        engine.shutdown()


@pytest.mark.parametrize("stamps_on", [False, True], ids=["unstamped", "stamped"])
def test_the_ordered_control_compacts_with_or_without_stamps(tmp_path, monkeypatch, summaries, stamps_on, caplog):
    _state_db(tmp_path, [("S", None, None)])
    engine = _open_aside(tmp_path)
    try:
        engine._config.summary_input_stamps = stamps_on
        view, ids = _chat(engine, [2, 3, 5, 6, 7, 8, 9, 10])
        already = set(_covered(engine))
        result, _ = _assert_pass(engine, monkeypatch, view, ids, already, head=view[0])
        assert result[-2:] == view[-2:] and len(summaries) == 1, caplog.text
        assert set(_covered(engine)) - already == {ids[stamp] for stamp in (1005.0, 1006.0, 1007.0, 1008.0)}
        assert ("#7" in summaries[0]) is stamps_on
    finally:
        engine.shutdown()


def test_the_visible_copy_stays_when_only_the_hidden_copy_is_covered(tmp_path, monkeypatch, summaries):
    _state_db(tmp_path, [("S", None, None)])
    engine = _open_aside(tmp_path)
    try:
        texts = ("continue", "old covered " * 480, "covered neighbour",
                 "fresh material " * 320, "continue", "newest question", "recent reply")
        stored = [_user(text, n, uid=False) for n, text in enumerate(texts, 1)]
        stored[-1]["role"] = "assistant"
        view, stored_ids = _staged_view(engine, stored, 3, (1, 3, 4, 5, 6))
        ids = dict(zip((row["timestamp"] for row in stored), stored_ids))
        already = set(_covered(engine))
        result, _ = _assert_pass(engine, monkeypatch, view, ids, already)
        assert _covered(engine) == stored_ids[:4]
        assert [row for row in result if row["content"] == "continue"] == [stored[4]]
        assert len(summaries) == 1 and "continue" not in summaries[0]
    finally:
        engine.shutdown()
