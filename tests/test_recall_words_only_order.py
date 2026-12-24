"""With the word search alone, a good match of an old chat keeps its place on the page of the model's own lcm_recall call."""

import json
import time

import pytest

from hermes_lcm import evidence_compiler, evidence_pack, retrieval_core, tools
from hermes_lcm.__init__ import _make_wrapped_handler, _preanswer_recall
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.retrieval_core import fuse_candidates
from tests.test_adaptive_retrieval import _identity, _requirements
from tests.test_lcm_recall import (  # noqa: F401 - recall_engine is a fixture
    CURRENT,
    MockProvider,
    _add_summary,
    _seed_chunk_vectors,
    _seed_summary_vectors,
    recall_engine,
)

QUESTION = "At how many degrees does the kiln fire?"
FACT = "The kiln has to fire at 1240 degrees."


@pytest.fixture
def engine(tmp_path):
    """One fact 120 days old, the best match, and twelve remarks of today, each in its own chat, that share one word."""
    made = LCMEngine(config=LCMConfig(
        database_path=str(tmp_path / "lcm.db"), embeddings_enabled=False, adaptive_retrieval_enabled=True))
    old = made._store.append("older", {"role": "user", "content": FACT}, conversation_id="older")
    made._store.connection.execute(
        "UPDATE messages SET timestamp = ? WHERE store_id = ?", (time.time() - 120 * 86400, old))
    made._store.connection.commit()
    for number in range(12):
        made._store.append(f"today-{number}", {"role": "user", "content": f"kiln remark number {number}"})
    made.on_session_start("now", conversation_id="now", context_length=200_000)
    yield made
    made.shutdown()


@pytest.fixture
def constants(monkeypatch):
    """Every RRF constant used while the test runs."""
    used, real = [], retrieval_core.rrf_fuse

    def fuse(arms, *, k, **kwargs):
        used.append(k)
        return real(arms, k=k, **kwargs)

    monkeypatch.setattr(retrieval_core, "rrf_fuse", fuse)
    monkeypatch.setattr(tools, "rrf_fuse", fuse)
    return used


def own_call(engine, **args):
    result = json.loads(engine.handle_tool_call("lcm_recall", {"query": QUESTION, **args}))
    assert "error" not in result and not result.get("timeout"), result
    return result


def texts(result):
    return [hit["snippet"].replace(">>>", "").replace("<<<", "") for hit in result["hits"]]


@pytest.mark.parametrize("detail", ["snippets", "answer_ready"])
def test_the_best_match_of_an_old_chat_is_on_the_page(engine, constants, detail):
    asked = json.loads(tools.lcm_recall({"query": QUESTION, "detail": detail}, engine=engine))
    assert FACT not in texts(asked) and constants == [60]  # age alone put all twelve remarks above it

    hits = own_call(engine, detail=detail)["hits"]

    # weight / (constant + place), and the floor for age: only the places 2 to 7 of today come before it
    score = round(0.5 / (6 + 1) * 0.5, 6)
    assert constants == [60, 6]
    assert [(hit["session_id"] == "older", hit["score"] > score) for hit in hits[:7]] == [(False, True)] * 6 + [(True, False)]
    assert hits[6]["score"] == score


def test_the_registered_tool_counts_as_the_model_asking(engine, constants):
    assert FACT in texts(json.loads(_make_wrapped_handler("lcm_recall", engine)({"query": QUESTION})))
    assert constants == [6]


def unasked_memory(engine, monkeypatch):
    monkeypatch.setattr(engine, "_proactive_recall_eligible", lambda: True)
    return engine._build_proactive_recall_message([{"role": "user", "content": QUESTION}], "user", set())


def before_the_answer(engine, monkeypatch):
    return _preanswer_recall(engine, {"query": QUESTION})


def searches(question, *, retrieve, **kwargs):
    return {"found": json.loads(retrieve({"query": QUESTION}))["total_results"]}


def pack(engine, monkeypatch):
    monkeypatch.setattr(evidence_pack, "build_evidence_pack", searches)
    return tools.lcm_evidence_pack({"question": QUESTION}, engine=engine)


def compile_auto(engine, monkeypatch):
    return tools.lcm_compile_evidence({"mode": "auto", "question": "How many kiln repairs did I complete?"}, engine=engine)


def compile_proposal(engine, monkeypatch):
    monkeypatch.setattr(evidence_compiler, "compile_evidence", searches)
    return tools.lcm_compile_evidence({"question": QUESTION}, engine=engine)


def retrieve(engine, monkeypatch):
    started = json.loads(engine.handle_tool_call("lcm_retrieve", {
        "action": "start", "question": QUESTION, "identity": _identity(conversation_id="now"),
        "requirements": _requirements()}))
    assert "retrieval_id" in started, started
    return engine.handle_tool_call("lcm_retrieve", {
        "action": "search", "retrieval_id": started["retrieval_id"], "missing_slot": "visits",
        "tool": "lcm_recall", "tool_args": {"query": QUESTION}})


def direct(engine, monkeypatch):
    return tools.lcm_recall({"query": QUESTION}, engine=engine)


@pytest.mark.parametrize(
    "caller", [unasked_memory, before_the_answer, pack, compile_auto, compile_proposal, retrieve, direct],
    ids=lambda caller: caller.__name__)
def test_every_other_caller_keeps_the_constant_of_60(engine, monkeypatch, constants, caller):
    answer = caller(engine, monkeypatch)
    assert set(constants) == {60}, answer


def test_lcm_grep_keeps_its_own_constant(recall_engine, monkeypatch, constants):  # noqa: F811
    node = _add_summary(recall_engine, FACT, session_id=CURRENT, created_at=1)
    _seed_summary_vectors(recall_engine, [(node, [1.0, 0.0])])
    monkeypatch.setattr(tools, "resolve_provider", lambda *a, **k: MockProvider())
    found = tools.lcm_grep({"query": "kiln", "mode": "hybrid"}, engine=recall_engine)
    assert json.loads(found)["results"], found
    assert constants == [tools._LCM_GREP_RRF_K] == [60]


def test_two_lists_keep_the_constant_of_60(recall_engine, monkeypatch, constants):  # noqa: F811
    old = recall_engine._store.append("older", {"role": "user", "content": FACT})
    _seed_chunk_vectors(recall_engine, [(old, 0, 0, 5, [1.0, 0.0])])
    monkeypatch.setattr(tools, "resolve_provider", lambda *a, **k: MockProvider())
    with tools._log_dispatched_recall_timing():  # as engine.handle_tool_call does for the model's own call
        result = json.loads(tools.lcm_recall({"query": QUESTION}, engine=recall_engine))
    assert result["provenance"]["arms_run"] == ["fts", "chunk"] and constants == [60]


def test_a_failed_search_by_meaning_leaves_the_words_alone(recall_engine, monkeypatch, constants):  # noqa: F811
    old = recall_engine._store.append("older", {"role": "user", "content": FACT})
    _seed_chunk_vectors(recall_engine, [(old, 0, 0, 5, [1.0, 0.0])])

    def fail(*args, **kwargs):
        raise RuntimeError("provider down")

    monkeypatch.setattr(tools, "resolve_provider", fail)
    with tools._log_dispatched_recall_timing():  # as engine.handle_tool_call does for the model's own call
        result = json.loads(tools.lcm_recall({"query": QUESTION}, engine=recall_engine))
    assert result["provenance"]["arms_run"] == ["fts"] and result["hits"] and constants == [6]


@pytest.mark.parametrize("arm", ["summary", "chunk"])
def test_a_lone_list_by_meaning_keeps_the_constant_of_60(constants, arm):
    hit = {"kind": "message_excerpt", "store_id": 1, "timestamp": 1}
    fuse_candidates({"fts": [], arm: [hit]}, None, words_only_k=6)
    assert constants == [60]


def test_settings_a_person_set_still_win(engine):
    def old(**args):
        return next((hit["score"] for hit in own_call(engine, **args)["hits"] if hit["session_id"] == "older"), None)

    quiet = old()
    engine._config.recall_arm_weights = {"fts": 1.0}
    assert own_call(engine)["provenance"]["arm_weights"] == {"fts": 1.0}
    assert old() == pytest.approx(2 * quiet, abs=2e-6)

    engine._config.recall_recency_floor = 1.0  # no age at all: the best match stands first
    assert texts(own_call(engine))[0] == FACT and old() == round(1 / 7, 6)
    engine._config.recall_recency_floor = 0.0  # 120 days halve four times
    assert old() is None

    engine._config.recall_recency_floor = 0.5
    engine._store.append("now", {"role": "user", "content": "The kiln has to fire at noon."}, conversation_id="now")
    here = [next(hit["score"] for hit in own_call(engine, scope_bias=bias)["hits"] if hit["session_id"] == "now")
            for bias in (0.0, 1.0)]
    assert here[1] == pytest.approx(2 * here[0], abs=2e-6)
