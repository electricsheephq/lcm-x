"""A summary carrier and a visible occurrence can claim the same stored row (I1, I2, I11)."""

from collections import Counter
from copy import deepcopy

import pytest

from hermes_lcm.tokens import count_messages_tokens
from tests.invariants.test_covered_messages_aside import (
    _call,
    _emitted_carrier,
    _ends_as_main,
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
        read.clear()  # #3202: the last call's rows; main's own call on its first choice can come first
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
        # #3202: main's own call on its first choice comes first; the repair's call follows it.
        assert len(summaries) == 2 and summaries[-1].count("continue") == 1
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
    """#3202: the retry refuses the reordered holder's claim, gives no result, and the pass ends as without the retry."""
    def run(path):
        _state_db(path, [("S", None, None)])
        engine = _open_aside(path)
        view, ids = _chat(engine, [2, 3, 5, 6, 9, 8, 7, 10], uid=uid, short=short)
        if cold:
            _persist_head(engine, view)
            engine.shutdown()
            engine = _open_aside(path)
            assert engine._active_emission_proof()["emissions"][0]["retained_source"]["store_id"] == ids[1007.0]
        return engine, engine.compress(view, current_tokens=count_messages_tokens(view))

    _ends_as_main(tmp_path, monkeypatch, run, summaries)


@pytest.mark.parametrize("head_source", [None, 1], ids=["plain-head", "row-one-carrier"])
@pytest.mark.parametrize("cold", [False, True], ids=["warm", "cold"])
@pytest.mark.parametrize("short", [False, True], ids=["full-choice", "before-row-eight"])
@pytest.mark.parametrize("uid", [True, False], ids=["host-ids", "timestamps"])
def test_second_choice_refuses_a_reordered_occurrence(tmp_path, monkeypatch, summaries, uid, cold, short, head_source):
    if head_source is not None:
        # #3202: with a row-one carrier the retry refuses the reordered occurrence, gives no result, and the pass
        # ends as without the retry.
        def run(path):
            _state_db(path, [("S", None, None)])
            engine = _open_aside(path)
            view, ids = _chat(engine, [2, 3, 5, 6, 9, 8, 7, 10], uid=uid, short=short, head_source=head_source)
            if cold:
                _persist_head(engine, view)
                engine.shutdown()
                engine = _open_aside(path)
                assert engine._active_emission_proof()["emissions"][0]["retained_source"]["store_id"] == ids[1001.0]
            return engine, engine.compress(view, current_tokens=count_messages_tokens(view))

        _ends_as_main(tmp_path, monkeypatch, run, summaries)
        return
    _state_db(tmp_path, [("S", None, None)])
    engine = _open_aside(tmp_path)
    try:
        view, ids = _chat(engine, [2, 3, 5, 6, 9, 8, 7, 10], uid=uid, short=short, head_source=head_source)
        if cold:
            engine.shutdown()
            engine = _open_aside(tmp_path)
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
    """#3202: in the first pass the retry gives no result and the pass ends as without it. In the next pass the holder
    is read or stays uncovered."""
    def run(path):
        _state_db(path, [("S", None, None)])
        engine = _open_aside(path)
        view, ids = _chat(engine, [2, 3, 5, 6, 7, 8], tail_holder=True)
        run.ids = ids
        return engine, engine.compress(view, current_tokens=count_messages_tokens(view))

    _ends_as_main(tmp_path, monkeypatch, run, summaries)
    (tmp_path / "next").mkdir()
    engine, result = run(tmp_path / "next")
    ids, already = run.ids, set(_covered(engine))
    try:
        _persist_head(engine, result)
        engine.shutdown()
        engine = _open_aside(tmp_path / "next")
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
        assert result[-2:] == view[-2:] and len(summaries) == 2, caplog.text  # #3202: main's own call first
        assert set(_covered(engine)) - already == {ids[stamp] for stamp in (1005.0, 1006.0, 1007.0, 1008.0)}
        assert ("#7" in summaries[-1]) is stamps_on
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


@pytest.mark.parametrize("cold", [False, True], ids=["warm", "cold"])
def test_second_choice_refuses_an_unplaced_occurrence_with_a_stored_host_id(tmp_path, monkeypatch, summaries, cold):
    """#3202: the retry refuses the unplaced occurrence, gives no result, and the pass ends as without the retry."""
    def run(path):
        _state_db(path, [("S", None, None)])
        engine = _open_aside(path)
        texts = ("go on", "covered long " * 300, "question three " * 40, "answer four " * 30,
                 "continue", "answer six " * 30, "continue", "answer eight " * 200, "tail question", "tail reply")
        stored = [_user(text, n) for n, text in enumerate(texts, 1)]
        for row in stored[1::2]:
            row["role"] = "assistant"
        view, stored_ids = _staged_view(engine, stored, 5, [n - 1 for n in (1, 7, 2, 3, 4, 6, 5, 8, 9, 10)])
        if cold:
            engine.shutdown()
            engine = _open_aside(path)
        assert set(_covered(engine)) == set(stored_ids[:5])
        return engine, engine.compress(view, current_tokens=count_messages_tokens(view))

    _ends_as_main(tmp_path, monkeypatch, run, summaries)


def test_second_choice_checks_timestamps_when_host_ids_are_off(tmp_path, monkeypatch, summaries):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "off")
    _state_db(tmp_path, [("S", None, None)])
    engine = _open_aside(tmp_path)
    try:
        texts = ("continue", "old covered " * 90, "old second " * 480, "covered neighbour",
                 "first new " * 25, "second new " * 25, "continue", "reply eight " * 25, "continue", "recent reply")
        stored = [_user(text, n, uid=n > 4) for n, text in enumerate(texts, 1)]
        for row in stored[1::2]:
            row["role"] = "assistant"
        view, stored_ids = _staged_view(engine, stored, 4, [n - 1 for n in (2, 3, 5, 6, 9, 8, 7, 10)])
        ids = dict(zip((row["timestamp"] for row in stored), stored_ids))
        before = _rows(engine)
        already = set(stored_ids[:4])
        assert set(_covered(engine)) == already
        sent = deepcopy(view)
        result, _ = _assert_pass(engine, monkeypatch, view, ids, already)
        assert result == view == sent
        assert set(_covered(engine)) == already and not summaries
        assert _rows(engine) == before
    finally:
        engine.shutdown()


def test_second_choice_can_compact_before_a_misplaced_occurrence(tmp_path, monkeypatch, summaries):
    _state_db(tmp_path, [("S", None, None)])
    engine = _open_aside(tmp_path)
    try:
        texts = ("continue", "covered long 1 " * 300, "continue", "answer 3 " * 30,
                 "continue", "answer 5 " * 200, "continue", "answer 7 " * 40,
                 "continue", "answer 9 " * 30, "question 10 " * 3, "answer 11 " * 200)
        stored = [_user(text, n, uid=n in {2, 5, 6, 7, 9, 12}) for n, text in enumerate(texts, 1)]
        for row in stored[1::2]:
            row["role"] = "assistant"
        view, stored_ids = _staged_view(engine, stored, 4, (1, 4, 2, 3, 8, 9, 10, 11))
        ids = dict(zip((row["timestamp"] for row in stored), stored_ids))
        before = _rows(engine)
        already = set(stored_ids[:4])
        assert set(_covered(engine)) == already
        result, _ = _assert_pass(engine, monkeypatch, view, ids, already)
        assert engine.last_compression_status == "compacted"
        assert result[-4:] == view[-4:]
        assert set(_covered(engine)) - already == {ids[1005.0]}
        assert len(summaries) == 1 and _rows(engine) == before
    finally:
        engine.shutdown()


def _assert_retry_stops_before(engine, monkeypatch, view, ids, contradicted_stamp):
    retry = engine._retry_covered_leaf
    retry_touched = set()

    def observe(state, leaf, action, dependents):
        choice = retry(state, leaf, action, dependents)
        if choice is not None:  # #3202: stored; the rows it set aside are on the pass's budget
            second = choice[0]
            (_, _, consumed, _, _), _, _ = engine._proven_leaf_consumption(second, second.summary_input_chunk, dependents)
            retry_touched.update(row.get("timestamp") for row in [*state.budget.aside_rows, *consumed])
        return choice

    monkeypatch.setattr(engine, "_retry_covered_leaf", observe)
    result = engine.compress(view, current_tokens=count_messages_tokens(view))
    covered = set(_covered(engine))
    visible = {row.get("timestamp") for row in result}
    texts = Counter(row["content"].strip() for row in view if row.get("timestamp") in ids)
    shown = "\n".join(row["content"] for row in result)
    for row in view:
        stamp = row.get("timestamp")
        if stamp not in ids or stamp in visible or ids[stamp] in covered:
            continue
        # Sanitization can join adjacent same-role rows and keep only the first timestamp.
        text = row["content"].strip()
        assert shown.count(text) >= texts[text], f"occurrence {stamp} left without coverage of row {ids[stamp]}"

    contradicted = next(i for i, row in enumerate(view) if row.get("timestamp") == contradicted_stamp)
    assert not retry_touched.intersection(row.get("timestamp") for row in view[contradicted:])


@pytest.mark.parametrize("mode", [None, "shadow"], ids=["default", "shadow"])
@pytest.mark.parametrize("cold", [False, True], ids=["warm", "cold"])
def test_second_choice_keeps_an_unplaced_occurrence_with_its_own_timestamp(
    tmp_path, monkeypatch, summaries, mode, cold,
):
    if mode is not None:
        monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    _state_db(tmp_path, [("S", None, None)])
    engine = _open_aside(tmp_path)
    try:
        texts = ("go on", "covered long " * 300, "question three " * 40, "answer four " * 30,
                 "continue", "answer six " * 30, "continue", "answer eight " * 200, "tail question", "tail reply")
        stored = [_user(text, n, uid=n <= 5) for n, text in enumerate(texts, 1)]
        for row in stored[1::2]:
            row["role"] = "assistant"
        view, stored_ids = _staged_view(engine, stored, 5, [n - 1 for n in (1, 7, 2, 3, 4, 6, 5, 8, 9, 10)])
        if cold:
            engine.shutdown()
            engine = _open_aside(tmp_path)
        ids = dict(zip((row["timestamp"] for row in stored), stored_ids))
        _assert_retry_stops_before(engine, monkeypatch, view, ids, stored[6]["timestamp"])
    finally:
        engine.shutdown()


def test_order_proof_cannot_set_aside_an_occurrence_against_its_timestamp(tmp_path, monkeypatch, summaries):
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "on")
    _state_db(tmp_path, [("S", None, None)])
    engine = _open_aside(tmp_path)
    try:
        texts = ("continue", "answer 1 " * 30, "covered long 2 " * 300, "answer 3 " * 30,
                 "continue", "done", "question 6 " * 40, "done", "continue", "done",
                 "continue", "answer 11 " * 30, "continue")
        stored = [_user(text, n, uid=n in {4, 6, 7, 8}) for n, text in enumerate(texts, 1)]
        for row in stored[1::2]:
            row["role"] = "assistant"
        view, stored_ids = _staged_view(engine, stored, 5, [n - 1 for n in (2, 1, 3, 9, 6, 7, 10, 11, 12, 13)])
        ids = dict(zip((row["timestamp"] for row in stored), stored_ids))
        _assert_retry_stops_before(engine, monkeypatch, view, ids, stored[8]["timestamp"])
    finally:
        engine.shutdown()


def test_second_choice_can_consume_an_unplaced_occurrence_when_its_own_row_is_a_source(tmp_path, summaries):
    _state_db(tmp_path, [("S", None, None)])
    engine = _open_aside(tmp_path)
    try:
        texts = ("continue", "covered long 1 " * 300, "question 2 " * 200, "answer 3 " * 40,
                 "question 4 " * 40, "done", "question 6 " * 40, "answer 7 " * 200, "question 8 " * 200,
                 "answer 9 " * 40, "question 10 " * 3, "answer 11 " * 40, "continue")
        stored = [_user(text, n) for n, text in enumerate(texts, 1)]
        for row in stored[1::2]:
            row["role"] = "assistant"
        view, stored_ids = _staged_view(engine, stored, 3, [n - 1 for n in (1, 2, 4, 6, 5, 8, 9, 10, 11, 12, 13)])
        already = set(stored_ids[:3])
        result = engine.compress(view, current_tokens=count_messages_tokens(view))
        assert engine.last_compression_status == "compacted"
        assert set(_covered(engine)) - already == set(stored_ids[3:6])
        assert stored[4] not in result
    finally:
        engine.shutdown()
