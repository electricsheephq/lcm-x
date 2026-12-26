"""#3439: a compaction runs while the background makes a leaf or a merge. What is finished then is kept if it still fits."""

import itertools
import json
import re
import threading

import pytest

from hermes_lcm import escalation, leaf_prep, prep_file, tokens
from hermes_lcm.engine import LCMEngine
from tests.test_787_slice1_background_leaf_prep import SUMMARY, _crossing_view, _frontier, _turn_end, _view
from tests.test_787_slice1_background_leaf_prep import _isolated as _isolated
from tests.test_787_slice1_background_leaf_prep import provider as provider
from tests.test_prepared_pass_stops import ON, _compress, _set_target
from tests.test_promote_before_condensation import clock as clock
from tests.test_promote_before_condensation import sweep as sweep

WORKER = "lcm-leaf-prep"


class _Call:
    """Holds the worker's n-th leaf or merge call open until ``end``. Every call has a text of its own."""

    def __init__(self, provider, kind, number):
        self.kind, self.number, self.text = kind, number, ""
        self.asked, self.running, self.finish, self.serial = [], threading.Event(), threading.Event(), itertools.count(1)
        provider.result = self

    def __call__(self, prompt):
        kind = "merge" if re.search(r"group \d|Earlier turns", prompt) else "leaf"  # a topic can name turns in both
        text, thread = f"{kind} {next(self.serial)}\n{SUMMARY}", threading.current_thread().name
        self.asked.append((thread, kind, prompt))
        if (thread, kind) == (WORKER, self.kind) and self.by(WORKER).count(kind) == self.number:
            self.text = text
            self.running.set()
            assert self.finish.wait(30)
        return text

    def by(self, thread):
        return [kind for who, kind, _ in self.asked if who == thread]

    def end(self):
        self.finish.set()
        assert leaf_prep._LEAF_PREP.wait_idle(30)


@pytest.fixture
def chat(sweep, provider):
    """A chat over its threshold whose worker is in the middle of its n-th leaf or merge call."""
    held = []

    def make(kind, number=1, times=1.5):
        engine = sweep(leaves=128, **ON)  # merges may use half of the calls
        _set_target(engine, times)
        view, call = _crossing_view(engine), _Call(provider, kind, number)
        held.append(call)
        engine.ingest(view)
        engine.last_prompt_tokens = 55_000
        engine._prepare_leaves_after_turn(view)
        assert call.running.wait(30)
        return engine, view, call

    yield make
    for call in held:
        call.finish.set()


def _state(engine):
    key = (str(engine._store.db_path), "conv")
    return list(leaf_prep._LEAF_PREP._cache.get(key, ())), list(leaf_prep._LEAF_PREP._merges.get(key, {}).values())


def _late():
    status = leaf_prep.status()
    return {name[5:]: status[name] for name in status if name.startswith("late_") and status[name]}


def _grown(engine, view):
    """The chat goes on until it is over its threshold again."""
    view, number = list(view), 0
    while tokens.count_messages_tokens(view) <= engine.threshold_tokens:
        number += 1
        view += [{**row, "content": f"later {number}: {row['content']}"} for row in _view(1)[1:]]
    return view


def _saved(engine):
    path = prep_file._file(engine._store.db_path, "conv")
    return path.read_text() if path.exists() else ""


def test_a_leaf_behind_the_used_ones_is_kept_and_used(chat, caplog):
    engine, view, call = chat("leaf", 9)
    view = _compress(engine, view)
    assert not _state(engine)[0] and "MainThread" not in [who for who, *_ in call.asked]  # it used the eight and made none
    before = len(call.asked)
    call.end()
    [leaf], _ = _state(engine)
    assert leaf.start_frontier == _frontier(engine) and call.text.startswith(leaf.summary[:6])
    assert len(call.asked) == before  # the job's picture of the chat was old: it ended
    assert _late() == {"leaf_kept": 1} and "outcome=kept" in caplog.text
    assert leaf.summary in json.loads(_saved(engine))["leaves"][0]["summary"]

    view = _grown(engine, view)
    _turn_end(engine, view, tokens_now=55_000)
    assert _state(engine)[0][0] is leaf and len(_state(engine)[0]) > 1  # the next job goes on behind it
    _compress(engine, view)
    [node] = [node for node in engine._dag.get_session_nodes("S", limit=1000) if node.source_ids == list(leaf.covered_store_ids)]
    assert node.summary == leaf.summary
    first = engine._store.get(leaf.covered_store_ids[0])["content"][:40]
    assert sum(first in prompt for _, kind, prompt in call.asked if kind == "leaf") == 1


def test_a_leaf_behind_ready_ones_that_are_left_is_kept(chat):
    engine, view, call = chat("leaf", 9)
    engine._config.depth_target_ratio = 0.7  # a high target: the compaction needs only some of the eight
    _compress(engine, view)
    left, _ = _state(engine)
    assert 0 < len(left) < 8
    call.end()
    chain, _ = _state(engine)
    assert chain[:-1] == left and chain[-1].start_frontier == left[-1].covered_end and _late() == {"leaf_kept": 1}
    assert leaf_prep.ready_chain(engine._store.db_path, "conv", _frontier(engine)) == chain


def test_a_leaf_that_the_compaction_made_itself_is_dropped(chat, caplog):
    engine, view, call = chat("leaf")
    _compress(engine, view)
    assert "leaf" in call.by("MainThread")
    call.end()
    assert _state(engine)[0] == [] and _late() == {"leaf_dropped": 1} and "outcome=compaction_went_past" in caplog.text
    assert call.by(WORKER) == ["leaf"] and call.text not in _saved(engine)


def test_a_merge_whose_sources_all_stand_is_kept_and_used(chat):
    engine, view, call = chat("merge")
    sources = [node.node_id for node in engine._summary_frontier_nodes()[:2]]
    frontier = _frontier(engine)
    view = _compress(engine, view)
    assert _frontier(engine) > frontier and "MainThread" not in [who for who, *_ in call.asked]
    before = len(call.asked)
    call.end()
    _, [merge] = _state(engine)
    assert merge.source_ids == tuple(sources) and _late() == {"merge_kept": 1} and len(call.asked) == before
    assert leaf_prep.status()["prepared_merges"] == 1

    view = _grown(engine, view)
    _turn_end(engine, view, tokens_now=55_000)
    _compress(engine, view)
    [node] = [node for node in engine._dag.get_session_nodes("S", limit=1000) if node.source_ids == sources and node.depth == 1]
    assert node.summary == merge.summary and call.text.startswith(node.summary[:7])
    text = engine._dag.get_node(sources[0]).summary
    assert sum(text in prompt for _, kind, prompt in call.asked if kind == "merge") == 1  # nobody asked for it again


def test_a_merge_whose_source_went_into_another_is_dropped(chat, caplog):
    engine, view, call = chat("merge", times=6)
    _compress(engine, view)
    assert "merge" in call.by("MainThread")
    call.end()
    assert _state(engine)[1] == [] and _late() == {"merge_dropped": 1} and "outcome=source_already_claimed" in caplog.text


def test_a_merge_whose_source_is_gone_is_dropped(chat, caplog):
    engine, view, call = chat("merge")
    source = engine._summary_frontier_nodes()[0].node_id
    _compress(engine, view)
    engine._dag.connection.execute("DELETE FROM summary_nodes WHERE node_id = ?", (source,))
    engine._dag.connection.commit()
    call.end()
    assert _state(engine)[1] == [] and "outcome=source_missing" in caplog.text


def test_a_last_resort_merge_is_not_kept(chat, monkeypatch, caplog):
    real = escalation.summarize_with_escalation
    monkeypatch.setattr(escalation, "summarize_with_escalation", lambda **asked: (real(**asked)[0], 3))
    engine, view, call = chat("merge")
    _compress(engine, view)
    call.end()
    assert _state(engine)[1] == [] and _late() == {"merge_dropped": 1} and "outcome=last_resort_text" in caplog.text


@pytest.mark.parametrize("kind", ["leaf", "merge"])
@pytest.mark.parametrize("event", ["deleted", "closed", "new session"])
def test_what_belongs_to_another_state_of_the_chat_is_dropped(chat, kind, event):
    engine, view, call = chat(kind, 9 if kind == "leaf" else 1)
    _compress(engine, view)
    if event == "deleted":
        engine._store.delete_session_messages("S")
    elif event == "closed":
        engine.shutdown()
    else:
        engine.on_session_start("S2", platform="telegram", context_length=60_000, conversation_id="conv")
    call.end()
    assert call.text and call.text not in [work.summary for works in _state(engine) for work in works]
    assert call.text.split("\n")[0] not in _saved(engine)


@pytest.mark.parametrize("kind", ["leaf", "merge"])
def test_nothing_ready_and_the_chat_is_deleted(chat, kind):
    """The first call of a chat of which nothing is known yet, and no compaction in between."""
    engine, _, call = chat(kind)
    engine._store.delete_session_messages("S")
    call.end()
    assert _state(engine) == ([], []) and not _saved(engine)


@pytest.mark.parametrize("kind", ["leaf", "merge"])
def test_a_kept_one_survives_a_restart_but_not_another_model(chat, monkeypatch, kind):
    engine, view, call = chat(kind, 9 if kind == "leaf" else 1)
    _compress(engine, view)
    call.end()
    before = _state(engine)
    assert sum(map(len, before)) and _late() == {f"{kind}_kept": 1}
    engine.shutdown()
    for model, expected in (("", before), ("another/model", ([], []))):
        monkeypatch.setattr(leaf_prep, "_LEAF_PREP", leaf_prep._LeafPrep())
        engine._config.summary_model = model
        new = LCMEngine(config=engine._config)
        try:
            new.on_session_start("S", platform="telegram", context_length=60_000, conversation_id="conv")
            assert _state(new) == expected
        finally:
            new.shutdown()
