"""Only a topic supplied with /compress steers summaries."""

import pytest

from hermes_lcm.summary_stamps import stamped_leaf_transcript_cap
from tests import test_prepared_merges_worker as prepared
from tests.test_787_slice1_background_leaf_prep import _leaf_sources, _view

make_engine, model, prep, worker = prepared.make_engine, prepared.model, prepared.prep, prepared.worker

QUESTION = "Which harbour permits are still open?"


@pytest.mark.parametrize("topic", [None, "", QUESTION])
def test_only_a_typed_topic_guides_leaves_and_merges(make_engine, model, topic):
    engine = make_engine(background_merge_prep_enabled=False, background_leaf_prep_enabled=False,
                         summary_prefix_target_tokens=1200)
    prepared._add_nodes(engine)
    view = _view(12)
    view[-2]["content"] = QUESTION
    engine.compress(view, current_tokens=55_000, focus_topic=topic)
    assert {kind for kind, *_ in model} == {"leaf", "merge"}
    for kind, prompt, *_ in model:
        assert (QUESTION in prompt) == bool(topic), kind
        assert ("Primary focus:" in prompt) == bool(topic), kind


def _compress(engine, view, topic):
    result = engine.compress(view, current_tokens=55_000, focus_topic=topic, force=True)
    stored = engine._store.get_session_messages("S")
    assert [row["content"] for row in stored] == [row["content"] for row in view]
    contents = [row["content"] for row in result]
    assert all(row["content"] in contents for row in view[-2:])
    frontier = engine._summary_frontier_nodes()
    assert frontier and all(any(f"node {node.node_id})]" in text for text in contents) for node in frontier)


@pytest.mark.parametrize("sweep", [False, True])
def test_typed_topic_guides_the_merge_after_leaves(make_engine, model, sweep):
    engine = make_engine(background_merge_prep_enabled=False, background_leaf_prep_enabled=False,
                         threshold_full_sweep_enabled=sweep, summary_prefix_target_tokens=1500)
    # One node fits the target and cannot merge until the first new leaf joins it.
    prepared._add_nodes(engine, count=1)
    _compress(engine, _view(5)[1:], QUESTION)
    assert model[0][0] == "leaf"
    merges = [prompt for kind, prompt, *_ in model if kind == "merge"]
    assert merges and all(f"Primary focus: {QUESTION}" in prompt for prompt in merges)


def test_stamped_leaf_leaves_room_for_the_typed_topic_at_the_window_cap(make_engine, model):
    def first_leaf(topic):
        engine = make_engine(background_leaf_prep_enabled=False, background_merge_prep_enabled=False,
                             summary_input_stamps=True, leaf_chunk_tokens=30_000)
        view = _view(3)[1:]
        # At four ASCII characters per token, 120 spare tokens fit the stamped labels but not the focus brief.
        cap = stamped_leaf_transcript_cap(engine._config, int(engine.context_length * 0.4))
        for row in view[:2]:
            row["content"] = row["role"] + " abc" * (cap // 2 - 60)
        _compress(engine, view, topic)
        return _leaf_sources(engine)[0]

    assert first_leaf(None) == [1, 2]
    assert first_leaf(QUESTION) == [1]


def test_prepared_leaves_and_merges_ignore_the_newest_question(make_engine, worker, model):
    engine = make_engine()
    prepared._add_nodes(engine)
    view = _view(5)
    view[-2]["content"] = QUESTION
    engine.ingest(view)
    worker(engine, view, current_tokens=38_500)
    assert {kind for kind, *_ in model} == {"leaf", "merge"}
    for kind, prompt, *_ in model:
        assert QUESTION not in prompt and "Primary focus:" not in prompt, kind


def test_typed_topic_guides_merges_even_when_unfocused_merges_are_ready(make_engine, worker, model):
    engine = make_engine()
    prepared._add_nodes(engine)
    worker(engine, [{"role": "user", "content": "Join me by the fire."}])
    assert [kind for kind, *_ in model] == ["merge", "merge"]
    model.clear()

    engine.compress(_view(12), current_tokens=55_000, focus_topic="Harbour permits", force=True)
    merges = [prompt for kind, prompt, *_ in model if kind == "merge"]
    assert merges and all("Primary focus: Harbour permits" in prompt for prompt in merges)


def test_prepared_merges_ignore_recent_play_and_remain_usable(make_engine, worker, model, prep):
    engine = make_engine()
    prepared._add_nodes(engine)
    worker(engine, [{"role": "user", "content": "Join me by the fire."}])
    assert [call[0] for call in model] == ["merge", "merge"]
    assert all("Primary focus:" not in call[1] for call in model)
    model.clear()
    engine._run_threshold_sweep_condensation(target_tokens=2500, pass_budget=5, deadline=float("inf"))
    assert not model
    assert prep.status()["published_merges"] == 2
