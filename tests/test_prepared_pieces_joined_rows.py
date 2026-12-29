"""Hermes joins neighbouring messages of one role into one row: a message sent with ``hermes send`` with the assistant row beside
it, a question that got no answer with the next question. LCM-X stored them one by one, and prepared its pieces from those rows."""
from copy import deepcopy

import pytest

from hermes_lcm import host_uid_emit, leaf_prep, tokens
from tests.test_787_slice1_background_leaf_prep import CHUNK, SUMMARY, _engine, _leaf_sources, _turn_end
from tests.test_787_slice1_background_leaf_prep import _isolated as _isolated
from tests.test_787_slice1_background_leaf_prep import provider as provider
from tests.test_host_uid_shadow import _state_db
from tests.test_issue_2116_joined_delivery import Chat, PAD, loaded

SENT = "the parcel for number 4711 has arrived"
NO_ANSWER = "the turn holds the question only"


def _view(rows):
    """The list Hermes sends: assistant rows joined when it loads the chat, questions before a request."""
    out = []
    for row in loaded(rows):
        if out and out[-1]["role"] == row["role"] == "user":
            out[-1]["content"] += "\n\n" + row["content"]
            out[-1]["_absorbed_message_uids"] = [*out[-1].get("_absorbed_message_uids", ()), row["message_uid"]]
        else:
            out.append(row)
    return out


class Grown:
    """A chat that grows turn by turn over the trigger. ``events``: turn number -> what the turn's saved rows become."""

    def __init__(self, engine, events=None, turns=None, calls=("read",)):
        self.engine, self.chat, self.events, self.turns, self.calls = engine, Chat(), events or {}, 0, calls
        make = self.chat.row
        self.chat.row = lambda uid, role, text=None, **more: make(uid, role, uid + PAD * 6 if text is None else text, **more)
        while self.turns < turns if turns is not None else tokens.count_messages_tokens(self.view) <= engine.threshold_tokens:
            self.turn()

    @property
    def view(self):
        return _view(self.chat.rows)

    def turn(self):
        event = self.events.get(self.turns, lambda chat, rows: rows)
        turn = self.chat.turn(f"t{self.turns}", *self.calls)[:1 if event is NO_ANSWER else None]
        self.engine.ingest([*self.view, *deepcopy(turn)])
        self.chat.rows += turn if event is NO_ANSWER else event(self.chat, turn)
        self.turns += 1

    def compress(self):
        view = self.view
        return view, self.engine.compress(view, current_tokens=tokens.count_messages_tokens(view))


def _send(at, text=SENT, uid="sent"):
    return lambda chat, rows: [*rows[:at], chat.row(uid, "assistant", text), *rows[at:]]


@pytest.fixture
def make(tmp_path, monkeypatch, provider):
    monkeypatch.setattr(host_uid_emit, "_host_uid_capability", True)
    monkeypatch.delenv("LCM_HOST_MESSAGE_UID", raising=False)
    _state_db(tmp_path, [("S", None, None)])
    engines = []

    def start(**config):
        engines.append(_engine(tmp_path, **config))
        return engines[-1]
    yield start
    for engine in engines:
        engine.shutdown()


def _texts(engine):
    return {row["store_id"]: row["content"] or "" for row in engine._store.get_session_messages("S", limit=100_000)}


def _nothing_lost_or_twice(engine, chat, result):
    """Every message is stored once, and stands either in the list or under a summary.

    The newest question may be in both (Hermes needs one in the list), and the summary here repeats the words of the one sent."""
    stored, covered = _texts(engine), [sid for ids in _leaf_sources(engine) for sid in ids]
    assert len(covered) == len(set(covered))
    listed = "\n".join(row["content"] or "" for row in result)
    newest = next(row["message_uid"] for row in reversed(chat.rows) if row["role"] == "user")
    for row in chat.rows:
        if text := (row["content"] or "").strip():
            holding = [sid for sid, content in stored.items() if text in content]
            assert len(holding) == 1, (row["message_uid"], holding)
            places = (text in listed, holding[0] in covered)
            assert places.count(True) == 1 or row["message_uid"] in (newest, "sent") and all(places), (row["message_uid"], places)


@pytest.mark.parametrize("mode", ["off", "shadow", "on"])
@pytest.mark.parametrize("at", [1, 2, 3, 4], ids=["before the call", "while the tool runs", "before the answer", "in the quiet time"])
def test_a_message_sent_into_the_chat_does_not_make_the_person_wait(make, provider, monkeypatch, _isolated, at, mode):
    """The whole case: the message arrives, the background prepares, a compaction runs, and the agent still knows of it."""
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", mode)
    provider.result = lambda prompt: f"{SENT}.\nExpand for details about: parcel" if SENT in prompt else SUMMARY
    engine = make()
    grown = Grown(engine, {4: _send(at)})
    _turn_end(engine, grown.view)
    assert _isolated.counters["prepared"] >= 4 and provider.on("MainThread") == 0
    _view_before, result = grown.compress()
    assert SENT in "\n".join(row["content"] or "" for row in result)
    if mode == "off":  # no ids: the store never got the words that were sent, only the joined row has them: refused, and read in front
        grown.chat.rows = [row for row in grown.chat.rows if row["message_uid"] != "sent"]
        assert not any(SENT in text for text in _texts(engine).values())
        assert _isolated.counters["rejected_host_unit_split"] and provider.on("MainThread")
    else:
        assert provider.on("MainThread") == 0 and _isolated.counters["promoted"] >= 4
        assert not any(count for name, count in _isolated.counters.items() if name.startswith("rejected_"))
    _nothing_lost_or_twice(engine, grown.chat, result)


def _more_text(row, where):
    head, tail = row["content"].split("\n", 1)
    row["content"] = {"in front": f"UNKNOWN WORDS\n{head}\n{tail}", "between": f"{head}\nUNKNOWN WORDS\n{tail}",
                      "behind": f"{head}\n{tail}\nUNKNOWN WORDS"}[where]


@pytest.mark.parametrize("case", ["in front", "between", "behind", "one letter", "a part without a stored row", "another call"])
def test_text_that_no_covered_row_holds_is_never_taken_out(make, case):
    """The joined row says more or something else than the stored rows of the piece: the piece is refused."""
    engine = make()
    grown = Grown(engine, {4: _send(3)})
    _turn_end(engine, grown.view)
    view = grown.view
    row = next(row for row in view if SENT in row["content"])
    if case == "one letter":
        row["content"] = row["content"].replace("4711", "4712")
    elif case == "a part without a stored row":
        row["content"] += "\nUNKNOWN WORDS"
        row["_absorbed_message_uids"] = [*row["_absorbed_message_uids"], "never-stored"]
    elif case == "another call":
        call = next(row for row in view if row.get("tool_calls"))
        row["tool_calls"] = [{**call["tool_calls"][0], "id": "unknown-id"}]
    else:
        _more_text(row, case)
    assert not engine._prepared_rows_represented([row], (), (), set(_texts(engine)), {})


def test_every_part_has_to_lie_in_the_piece(make):
    engine = make()
    grown = Grown(engine, {4: _send(3)})
    _turn_end(engine, grown.view)
    row = next(row for row in grown.view if SENT in row["content"])
    engine._compress_run.store_ids_by_message_id = {}
    parts = engine._host_uid_joined_parts([row])[id(row)]
    assert len(parts) == 2
    assert engine._prepared_rows_represented([row], (), (), parts, {})
    for part in parts:
        assert not engine._prepared_rows_represented([row], (), (), parts - {part}, {})


def test_a_part_under_an_earlier_summary_counts_too(make, provider):
    """Its text is in that summary, so the joined row may go. A part under no summary keeps the row, and so does one that only
    a summary of another chat covers: this chat doesn't show that one."""
    engine = make()
    grown = Grown(engine, {4: _send(3)})
    _turn_end(engine, grown.view)
    row = next(row for row in grown.view if SENT in row["content"])
    grown.compress()
    engine._compress_run.store_ids_by_message_id = {}
    parts = engine._host_uid_joined_parts([row])[id(row)]
    assert len(parts) == 2 and parts == engine._dag.covered_leaf_source_ids("S", sorted(parts))
    assert engine._prepared_rows_represented([row], (), (), set(), {})
    covered = engine._dag.covered_leaf_source_ids
    for part in parts:
        engine._dag.covered_leaf_source_ids = lambda session, ids, part=part: covered(session, ids) - {part}
        assert not engine._prepared_rows_represented([row], (), (), set(), {})
    del engine._dag.covered_leaf_source_ids
    engine._dag.reassign_session_nodes("S", "another chat")
    assert parts == engine._store_complete_node_covered(sorted(parts))
    assert not engine._prepared_rows_represented([row], (), (), set(), {})


@pytest.mark.parametrize("escape", [False, True], ids=["as usual", "with rows the list keeps"])
def test_the_look_as_far_as_the_sent_message_never_hides_the_answer(make, escape):
    """The answer stands in the store before the message that was sent into its turn, and here it stays in the list."""
    engine = make()
    grown = Grown(engine, {4: _send(1)}, turns=6)
    engine.ingest(grown.view)
    view, ids = grown.view, {row["message_uid"]: row["store_id"] for row in engine._store.get_session_messages("S", limit=100_000)
                             if row.get("message_uid")}
    stored = {(text.split() or [""])[0]: sid for sid, text in _texts(engine).items()}
    at = next(i for i, row in enumerate(view) if row["message_uid"] == "sent")
    chunk, answer, sent = view[at - 1:at + 2], view[at + 2], stored["the"]
    known = {id(row): stored[row["content"].split()[0]] for row in view if row is not view[at] and row["content"].strip()}
    assert not ids or ids["sent"] == sent
    assert answer["message_uid"] == "t4-answer" and known[id(answer)] < sent
    out = engine._store_complete_input(chunk, {}, known, view, chunk, known[id(chunk[0])] - 1, [], 10_000,
                                       escape_retained=escape, prepared_end=sent)
    read = {sid for row, more in out or () for sid in [*more, known.get(id(row))] if sid}
    let_through = {sid for sid, _role, _kind in engine._store_complete_escaped}
    assert all(any(row is kept for kept in view) for row, _more in out or () if id(row) in known)
    assert known[id(answer)] in let_through if escape else known[id(answer)] not in read
    assert let_through <= read


@pytest.mark.parametrize("turn", range(2, 14))
@pytest.mark.parametrize("event", ["sent into the turn", "no answer"])
def test_a_piece_does_not_end_between_messages_that_hermes_joins(make, provider, _isolated, event, turn):
    engine = make()
    grown = Grown(engine, {turn: NO_ANSWER if event == "no answer" else _send(1)})
    _turn_end(engine, grown.view)
    _before, result = grown.compress()
    assert provider.on("MainThread") == 0 and not _isolated.counters["rejected_host_unit_split"]
    _nothing_lost_or_twice(engine, grown.chat, result)


@pytest.mark.parametrize("sent", [False, True], ids=["nothing sent", "sent into every turn"])
def test_a_piece_does_not_cut_a_turn_that_a_message_was_sent_into(make, _isolated, sent):
    """Between two calls of a turn a piece may end, but not if a message was sent into it: that one is stored behind the answer."""
    engine = make(leaf_chunk_tokens=4 * CHUNK)
    events = {turn: _send(1, f"parcel {turn} has arrived", f"sent-{turn}") for turn in range(99)} if sent else {}
    grown = Grown(engine, events, calls=("one", "two", "three"))
    engine.ingest(grown.view)
    _turn_end(engine, grown.view)
    chain = leaf_prep.ready_chain(engine._store.db_path, "conv", 0)
    rows = {row["store_id"]: row["role"] for row in engine._store.get_session_messages("S", limit=100_000)}
    ends = [rows[leaf.covered_store_ids[-1]] for leaf in chain]
    assert len(ends) >= 4 and ("tool" in ends) != sent
    assert all(leaf.source_tokens >= 2 * CHUNK for leaf in chain)


def test_a_long_run_of_questions_does_not_make_a_piece_larger(make, _isolated):
    """A group chat: sixty messages without an answer. A piece that can't end in front of them ends where it always did."""
    engine = make()
    grown = Grown(engine, {turn: NO_ANSWER for turn in range(60)}, turns=80)
    _turn_end(engine, grown.view, tokens_now=engine.threshold_tokens)
    chain = leaf_prep.ready_chain(engine._store.db_path, "conv", 0)
    assert len(chain) >= 4 and max(leaf.source_tokens for leaf in chain) <= CHUNK


def test_a_sent_message_the_store_does_not_have_stays_with_the_agent(make, provider, _isolated):
    """The same over a whole compaction: the list doesn't say what the row was joined from, so its words get no row of their own."""
    provider.result = lambda prompt: f"{SENT}.\nExpand for details about: parcel" if SENT in prompt else SUMMARY
    engine = make()
    grown = Grown(engine)
    _turn_end(engine, grown.view)
    row = next(row for row in grown.chat.rows if row["message_uid"] == "t4-answer")
    grown.chat.rows.insert(grown.chat.rows.index(row) + 1, grown.chat.row("sent", "assistant", SENT))
    view = grown.view
    assert next(row for row in view if SENT in row["content"]).pop("_absorbed_message_uids") == ["sent"]
    result = engine.compress(view, current_tokens=tokens.count_messages_tokens(view))
    assert not any(SENT in text for text in _texts(engine).values())
    assert _isolated.counters["rejected_host_unit_split"]
    assert SENT in "\n".join(row["content"] or "" for row in result)


def test_a_piece_is_not_cut_down_to_a_tiny_turn(make, provider, _isolated):
    """A few words, then a long turn with a message sent into it: no summary for the few words alone, the long turn is cut as always."""
    engine = make()
    grown = Grown(engine, turns=0)
    chat = grown.chat
    chat.rows += [chat.row("small-question", "user", "is it raining"), chat.row("small-answer", "assistant", "yes, all day")]
    turn = chat.turn("long", *"abcdefghijkl")
    engine.ingest([*grown.view, *deepcopy(turn)])
    chat.rows += _send(5)(chat, turn)
    while grown.turns < 12:
        grown.turn()
    _turn_end(engine, grown.view, tokens_now=engine.threshold_tokens)
    chain = leaf_prep.ready_chain(engine._store.db_path, "conv", 0)
    assert chain[-1].covered_end == 37 and min(leaf.source_tokens for leaf in chain) >= CHUNK / 2
