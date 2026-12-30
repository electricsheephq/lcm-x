"""Only a topic supplied with /compress steers new summaries (#3578)."""

import pytest

from tests import test_prepared_merges_worker as prepared
from tests.test_787_slice1_background_leaf_prep import _view

make_engine, model, prep, worker = prepared.make_engine, prepared.model, prepared.prep, prepared.worker
QUESTION = "Which harbour permits are still open?"


@pytest.mark.parametrize("kind", ["leaf", "merge"])
@pytest.mark.parametrize("topic", [None, "Harbour permits"])
def test_only_a_typed_topic_guides_the_pass(make_engine, model, kind, topic):
    engine = make_engine(background_merge_prep_enabled=False, background_leaf_prep_enabled=False,
                         summary_prefix_target_tokens=1500)
    # A single node can merge only after the new leaf joins it.
    prepared._add_nodes(engine, count=1)
    view = _view(5)[1:]
    view[-2]["content"] = QUESTION
    result = engine.compress(view, current_tokens=55_000, focus_topic=topic, force=bool(topic))
    assert result[-2:] == view[-2:]
    prompts = [prompt for name, prompt, *_ in model if name == kind]
    assert prompts
    for prompt in prompts:
        assert QUESTION not in prompt
        assert ("Primary focus:" in prompt) == bool(topic)
        if topic:
            assert f"Primary focus: {topic}" in prompt


@pytest.mark.parametrize("kind", ["leaf", "merge"])
def test_preparation_ignores_the_current_question(make_engine, worker, model, kind):
    engine = make_engine()
    prepared._add_nodes(engine)
    view = _view(5)
    view[-2]["content"] = QUESTION
    engine.ingest(view)
    worker(engine, view, current_tokens=38_500)
    prompts = [prompt for name, prompt, *_ in model if name == kind]
    assert prompts
    for prompt in prompts:
        assert QUESTION not in prompt and "Primary focus:" not in prompt
