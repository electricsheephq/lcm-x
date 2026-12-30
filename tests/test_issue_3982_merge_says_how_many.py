"""#3982: the request for a merge says how many summaries it holds; every other request stays byte for byte."""

import re
from dataclasses import replace

import pytest

from tests.date_settings import PLAIN_SUMMARIES

from hermes_lcm import escalation, leaf_prep, level3_repair, rollup_builder
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryNode
from hermes_lcm.escalation import _deterministic_truncate
from tests import test_prepared_merges_worker as prepared
from tests.test_787_slice1_background_leaf_prep import _view

make_engine, model, prep, worker = prepared.make_engine, prepared.model, prepared.prep, prepared.worker
CONTENT = "\n\nCONTENT:\n"
SENTENCE = "\nThe segment holds {} earlier summaries, oldest first, separated by ---. Cover every one of them."
GUIDANCE = {
    0: "Preserve decisions, rationale, constraints, active tasks, file paths, commands, and specific values.",
    1: "Distill into arc-level outcomes: what evolved, what was decided, current state. Drop per-turn detail.",
}


def _level_1(depth, target, sentence=""):
    return (
        "Summarize this conversation segment for future turns.\n"
        f"{GUIDANCE[depth]}\n"
        "Remove repetition and conversational filler.\n"
        'End with: "Expand for details about: <what was compressed>"\n'
        "\n\n"
        f"Target ~{target} tokens.{sentence}\n\nCONTENT:\n"
    )


def _parts(engine, count=4):
    prepared._add_nodes(engine, count)
    return engine._summary_frontier_nodes()


def _text(nodes):
    return "\n\n---\n\n".join(node.summary for node in nodes)


def _prompts(model):
    return [str(call[1]) for call in model]


@pytest.mark.parametrize("count", [2, 4])
def test_the_request_for_a_merge_word_for_word(make_engine, model, count):
    engine = make_engine()
    nodes = _parts(engine, count)
    engine._condense_summary_nodes(nodes)
    assert _prompts(model) == [
        "Summarize this conversation segment for future turns.\n"
        "Distill into arc-level outcomes: what evolved, what was decided, current state. Drop per-turn detail.\n"
        "Remove repetition and conversational filler.\n"
        'End with: "Expand for details about: <what was compressed>"\n'
        "\n\n"
        f"Target ~{600 * count} tokens.\n"
        f"The segment holds {count} earlier summaries, oldest first, separated by ---. Cover every one of them.\n"
        "\n"
        "CONTENT:\n"
        + _text(nodes)
    ]


def test_a_merge_prepared_in_the_background_asks_the_same(make_engine, model, worker):
    engine = make_engine()
    nodes = _parts(engine)
    worker(engine)
    merges = [prompt for prompt in _prompts(model) if "Frontier source" in prompt]
    assert merges and merges[0] == _level_1(1, 1200, SENTENCE.format(2)) + _text(nodes[:2])


@pytest.mark.parametrize("version", [1, 2, 3, 4, 5])
def test_both_levels_in_every_prompt_version(make_engine, monkeypatch, version):
    prompts = []
    monkeypatch.setattr(escalation, "_invoke_summary_llm", lambda prompt, *_args, **_kwargs: prompts.append(str(prompt)))
    engine = make_engine(summary_prompt_version=version)
    nodes = _parts(engine)
    assert engine._condense_summary_nodes(nodes, force_overflow=True)[2] == 3
    options = {"prompt_version": version}
    before = [escalation._build_l1_prompt(_text(nodes), 2400, 1, **options),
              escalation._build_l2_prompt(_text(nodes), 1200, depth=1, **options)]
    sentence = "" if version == 2 else SENTENCE.format(4)  # version 2 says it in its own words
    assert prompts == [prompt.replace(CONTENT, sentence + CONTENT, 1) for prompt in before]
    node, = engine._summary_frontier_nodes()
    assert node.summary == _deterministic_truncate(_text(nodes), 2)  # level 3: the parts alone


def test_one_part_is_no_merge(make_engine, model):
    engine = make_engine()
    nodes = _parts(engine, 1)
    engine._condense_summary_nodes(nodes)
    assert _prompts(model) == [_level_1(1, 1000) + _text(nodes)]


def test_a_merge_of_small_summaries_is_still_stored_whole_without_a_request(make_engine, model):
    engine = make_engine(l3_truncate_tokens=5000)
    nodes = _parts(engine, 2)
    assert engine._condense_summary_nodes(nodes)[2] == 3
    node, = engine._summary_frontier_nodes()
    assert model == [] and node.summary == _text(nodes)


def test_a_first_summary_asks_as_before(make_engine, model):
    engine = make_engine(background_leaf_prep_enabled=False, incremental_max_depth=0)
    view = _view(30)
    engine.ingest(view)
    engine.compress(view, current_tokens=engine.threshold_tokens + 1)
    assert model
    for prompt in _prompts(model):
        policy, separator, _ = prompt.partition(CONTENT)
        assert policy + separator == _level_1(0, re.search(r"~(\d+)", policy)[1])


@pytest.mark.parametrize("kind", ["day", "week", "month"])
def test_a_day_a_week_and_a_month_ask_as_before(model, kind):
    text = "\n\n---\n\n".join(["The valve was checked, ordered and changed. " * 40] * 3)
    rollup_builder._summarize_capped(
        text, kind=kind, target_tokens=900, max_tokens=2000,
        config=LCMConfig(rollup_from_first_level=True, **PLAIN_SUMMARIES),
        summarizer=escalation.summarize_with_escalation, circuit_breaker=None, spend_guard=None)
    dated = f'compressed>"\n\n{rollup_builder._FIRST_DATE_POLICY}\n'
    assert _prompts(model)[0] == _level_1(0, 900).replace('compressed>"\n', dated) + text


@pytest.mark.parametrize("version", [1, 5])
def test_the_repair_counts_the_parts_of_a_merge_only(make_engine, monkeypatch, version):
    engine = make_engine(summary_prompt_version=version, l3_truncate_tokens=64)
    prompts = []

    def answer(prompt, *_args, **_kwargs):
        prompts.append(str(prompt))
        return "Repaired.\nExpand for details about: it"

    monkeypatch.setattr(escalation, "_invoke_summary_llm", answer)
    rows = [engine._store.append("S", {"role": "user", "content": f"row {i} " + "word " * 80}, token_estimate=90) for i in range(3)]
    texts = [_deterministic_truncate("step of the deploy " * 200, 64), "Second part. " * 30, "Third part. " * 30]
    ids = [engine._dag.add_node(SummaryNode(
        session_id="S", summary=text, token_count=60, source_token_count=90, source_ids=[row], source_type="messages",
        created_at=1.0)) for text, row in zip(texts, rows)]
    engine._dag.add_node(SummaryNode(
        session_id="S", depth=1, summary="An old merge.", token_count=4, source_token_count=180, source_ids=ids,
        source_type="nodes", created_at=2.0))
    assert level3_repair.repair_level3_fragments(engine)["status"] == "ok"
    first, merged = prompts
    policy, separator, _ = first.partition(CONTENT)
    assert policy + separator == _level_1(0, re.search(r"~(\d+)", policy)[1])
    assert merged == _level_1(1, 1000, SENTENCE.format(3)) + "\n\n---\n\n".join(
        ["Repaired.\nExpand for details about: it", *texts[1:]])


@pytest.mark.parametrize("changed", [False, True], ids=["same parts", "a part changed"])
def test_a_merge_prepared_with_the_older_request_is_used_for_its_own_parts_only(make_engine, model, prep, changed):
    engine = make_engine()
    nodes = _parts(engine, 2)
    sources = [replace(nodes[0], summary="Another text."), nodes[1]] if changed else nodes
    path = str(engine._store.db_path)
    assert prep.cache_merge(path, "conv", prep.generation(path), leaf_prep.PreparedMerge(
        source_ids=prepared._ids(nodes), source_depth=0, source_digest=leaf_prep.merge_source_digest(sources),
        route_fingerprint=leaf_prep.route_fingerprint(engine._config), summary="Prepared earlier.", level=1, model="m"))
    engine._condense_summary_nodes(nodes)
    node, = engine._summary_frontier_nodes()
    assert (node.summary == "Prepared earlier.", len(model)) == ((False, 1) if changed else (True, 0))
