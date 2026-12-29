"""Only a topic supplied with /compress steers summaries."""

import pytest

from tests import test_prepared_merges_worker as prepared
from tests.test_787_slice1_background_leaf_prep import _view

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
