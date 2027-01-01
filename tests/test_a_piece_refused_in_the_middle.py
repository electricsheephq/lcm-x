"""A prepared piece is refused behind others that were used: the next compaction doesn't start at the same place (#3439)."""

import re
import threading
from copy import deepcopy
from types import SimpleNamespace

import pytest

from hermes_lcm import leaf_prep, tokens
from tests.test_787_slice1_background_leaf_prep import PAD, SUMMARY, WINDOW, _frontier, _turn_end
from tests.test_787_slice1_background_leaf_prep import _isolated as _isolated
from tests.test_787_slice1_background_leaf_prep import provider as provider
from tests.test_prepared_pass_stops import ON
from tests.test_promote_before_condensation import clock as clock
from tests.test_promote_before_condensation import sweep as sweep

PIXEL = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
AT = 22  # the turn with the cause: behind the pieces that are enough


def _grow(view, share, pad=PAD):
    view = list(view)
    turn = 1 + max((int(number) for message in view for number in re.findall(r"\[T(\d+)\] user", str(message["content"]))), default=-1)
    while tokens.count_messages_tokens(view) < share * WINDOW:
        view += [{"role": "user", "content": f"[T{turn}] user turn{pad}", "timestamp": float(turn + 1)},
                 {"role": "assistant", "content": f"reply to T{turn}{pad}", "timestamp": float(turn + 1)}]
        turn += 1
    return view


def _call(name, text=""):
    return {"role": "assistant", "content": text, "tool_calls": [
        {"id": name, "type": "function", "function": {"name": "read", "arguments": "{}"}}]}


def _result(name, text):
    return {"role": "tool", "content": text, "tool_call_id": name, "tool_name": "read"}


@pytest.fixture
def play(sweep, provider, monkeypatch):
    """Compactions with a turn's preparation before each. ``cause(view, at)`` changes the list; what it returns was stored
    before. Per compaction: calls while waiting, pieces used, pieces refused."""
    def run(cause=None, places=(), rounds=3, typed=False, fails=False, share=0.8, keep=(), pad=PAD, start=None, **settings):
        engine, waited, prep = sweep(leaves=128, **{**ON, **settings}), [], leaf_prep._LEAF_PREP
        engine._config.summary_prefix_target_tokens = engine._summary_frontier_tokens() * 10  # no merge is due
        key = str(engine._store.db_path), "conv"

        def answer(_prompt):
            if threading.current_thread().name == "lcm-leaf-prep":
                return SUMMARY
            waited.append(1)
            return "" if fails else SUMMARY

        provider.result = answer
        view, bad, seen = [{"role": "system", "content": "system prompt"}], [], []
        view = _grow(view, share, pad) if start is None else start(engine, view)
        if cause is not None:
            at = next(index for index, message in enumerate(view) if str(message["content"]).startswith(f"[T{AT}]"))
            if (stored := cause(engine, view, at)) is not None:
                engine.ingest(stored)
        consumption = engine._prepared_chunk_consumption
        monkeypatch.setattr(engine, "_prepared_chunk_consumption", lambda *args, prepared_end=None, **options: (
            None if prepared_end in bad else consumption(*args, prepared_end=prepared_end, **options)))
        for number in range(rounds):
            view = _grow(view, share, pad)
            _turn_end(engine, view)
            if number < len(keep):
                del prep._cache[key][keep[number]:]
            if number < len(places):
                bad.append(leaf_prep.ready_chain(*key, _frontier(engine))[places[number]].covered_store_ids[-1])
            used, refused = prep.counters["promoted"], prep.counters["rejected_host_unit_split"]
            waited.clear()
            view = engine.compress(view, current_tokens=tokens.count_messages_tokens(view), force=typed)
            seen.append((len(waited), prep.counters["promoted"] - used, prep.counters["rejected_host_unit_split"] - refused))
        return seen
    return run


@pytest.mark.parametrize("place", [10, 12, 18])
def test_one_call_there_and_none_in_the_next_compaction(play, place):
    """The pieces in front of it are enough, so the pass would stop there. The next one would start with the same piece."""
    (first, used, refused), *later = play(places=[place])
    assert (first, used) == (1, place) and refused > 1
    assert all((calls, again) == (0, 0) and pieces > 10 for calls, pieces, again in later)


def test_nothing_changes_without_a_refusal(play):
    assert [(calls, refused) for calls, _, refused in play()] == [(0, 0)] * 3


def test_a_refused_place_in_every_compaction_costs_one_call_in_each(play):
    assert [(calls, used) for calls, used, _ in play(places=[10, 12, 14])] == [(1, 10), (1, 12), (1, 14)]


def test_a_typed_compress_still_answers_at_once(play):
    assert play(places=[18], typed=True, rounds=1)[0][:2] == (0, 18)


def test_a_summary_that_fails_there_ends_the_pass_as_before(play):
    calls, used, _ = play(places=[12], fails=True, rounds=1)[0]
    assert used == 12 and calls <= 2  # one leaf, at two levels


def test_the_first_piece_refused_stays_as_it_was(play, monkeypatch):
    seen = play(places=[0])
    monkeypatch.setattr("hermes_lcm.compaction.CompactionMixin._refused_piece_ahead", lambda *_: None)
    assert seen[0][1] == 0 and seen == play(places=[0])


def test_a_refusal_ends_with_its_compaction(_isolated):
    """The next one on this thread can belong to another database, where the same number is another row."""
    leaf, config = SimpleNamespace(start_frontier=7, covered_store_ids=(8, 9)), SimpleNamespace(background_leaf_prep_enabled=True)
    with leaf_prep.compress_in_flight(config):
        assert leaf_prep.refused_piece_ahead(7) is None
        leaf_prep.note_refused_piece(leaf, True)
        assert (leaf_prep.refused_piece_ahead(7), leaf_prep.refused_piece_ahead(9)) == (9, None)
        leaf_prep.note_refused_piece(leaf, False)
        assert leaf_prep.refused_piece_ahead(7) is None
        leaf_prep.note_refused_piece(leaf, True)
    with leaf_prep.compress_in_flight(config):
        assert leaf_prep.refused_piece_ahead(7) is None


def _deleted(_engine, view, at):
    stored = deepcopy(view)
    del view[at:at + 2]
    return stored


def _memory_behind_it(_engine, view, at):
    stored = deepcopy(view)
    view[at]["content"] += "\n\n<memory-context>\nremembered: the key lies on the left\n</memory-context>"
    return stored


def _text_before_a_call_gone(_engine, view, at):
    view[at + 1:at + 1] = [_call("c1", "I'll look."), _result("c1", f"result{PAD}")]
    stored = deepcopy(view)
    view[at + 1]["content"] = ""
    return stored


def _not_stored(engine, view, _at):
    engine.ingest(deepcopy(view))
    engine._store.connection.execute(f"DELETE FROM messages WHERE content LIKE '[T{AT}] user%'")
    engine._store.connection.commit()


def _picture_with_a_second_row(_engine, view, at):
    stored, text = deepcopy(view), view[at]["content"]
    stored[at]["content"] = [{"type": "text", "text": text},
                             {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PIXEL}"}}]
    view[at]["content"] = f"{text}\n[screenshot]"
    return stored


def _joined_with_a_sent_message(_engine, view, at):
    stored = deepcopy(view)
    view[at + 1]["content"] += "\n\nthe parcel for number 4711 has arrived"
    return stored


@pytest.fixture(params=[False, True], ids=["as before", "now"])
def now(request, monkeypatch):
    if not request.param:
        monkeypatch.setattr("hermes_lcm.compaction.CompactionMixin._refused_piece_ahead", lambda *_: None)
    return request.param


@pytest.mark.parametrize("cause", [_deleted, _memory_behind_it, _text_before_a_call_gone, _not_stored])
def test_causes_that_a_new_leaf_gets_past(play, now, cause):
    seen = play(cause)
    assert seen[0][1] > 10 and seen[0][2] > 1
    assert [calls for calls, _, _ in seen] == [1, 0, 0] if now else (seen[0][0], seen[2][0]) == (0, 0) and seen[1][0] > 3


@pytest.mark.parametrize("cause", [_picture_with_a_second_row, _joined_with_a_sent_message])
def test_a_message_whose_row_was_stored_later_costs_no_further_call(play, cause, monkeypatch):
    """It would stay in front of the list, whatever a new leaf covers."""
    seen = play(cause)
    monkeypatch.setattr("hermes_lcm.compaction.CompactionMixin._refused_piece_ahead", lambda *_: None)
    assert seen == play(cause)


@pytest.mark.parametrize(("share", "refused"), [(0.17, 2), (0.2, 1)], ids=["the fifth of six", "the last of six"])
@pytest.mark.parametrize("file", [False, True], ids=["the quote refused", "the quote read"])
def test_a_large_result_that_quotes_a_mark(play, now, file, monkeypatch, tmp_path, share, refused):
    """Seen on a real host: the fifth of six pieces holds a filed tool result that quotes another file's mark. Four pieces are
    enough. The second compaction began with the same piece and lost all nine."""
    if not file:
        monkeypatch.setattr("hermes_lcm.engine.LCMEngine._own_file_holds", lambda *_: False)

    def start(engine, view):
        head = [*view[:1], _call("first"), _result("first", "one line of the first. " * 400)]
        engine.ingest(head)
        mark, = engine._store.connection.execute("SELECT content FROM messages WHERE tool_call_id = 'first' AND role = 'tool'").fetchone()
        quoting = [_call("second"), _result("second", "a line of an old message. " * 150 + mark + " and what came behind it. " * 150)]
        return [*_grow(head, share, PAD * 2)[:-1], *quoting, {"role": "assistant", "content": f"that is what it said{PAD}"}]

    seen = play(start=start, rounds=2, share=0.755, keep=(6, 9), pad=PAD * 2, large_output_externalization_enabled=True,
                large_output_externalization_threshold_chars=6_000, large_output_externalization_path=str(tmp_path / "payloads"))
    assert seen[0][1] >= 4
    if file:
        assert [(calls, lost) for calls, _, lost in seen] == [(0, 0), (0, 0)]
    else:
        assert seen[0][2] == refused and ([calls for calls, _, _ in seen] == [1, 0] if now else seen[0][0] == 0 and seen[1][0] > 2 and seen[1][2] == 9)
