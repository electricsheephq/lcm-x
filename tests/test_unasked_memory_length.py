"""The memory shown unasked keeps the word search's own piece, so its fixed budget holds as many memories as before (#2224)."""
from __future__ import annotations

import json
import time

import pytest

from hermes_lcm import tokens, tools
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryNode
from hermes_lcm.engine import LCMEngine
from hermes_lcm.vector_store import VectorStore

# script: the question, the sentence that holds its word, and a sentence to fill the message with
SCRIPTS = {
    "English": ("scrapyard", "I took the car to the scrapyard in March. ", "We talked about the garden and the new fence. "),
    "Russian": ("металлолом", "В марте я сдал машину на металлолом. ", "Мы говорили про огород и новый забор. "),
    "Chinese": ("报废场", "三月份我把旧车送去报废场了。", "我们聊了花园和新的篱笆，还有周末的安排。"),
    "Japanese": ("スクラップ工場", "三月に古い車をスクラップ工場へ持って行った。", "庭と新しい柵と週末の予定について話した。"),
}


class NoVectors:
    provider_id, model_id, dim = "mock", "mock-model", 2

    def embed_query(self, text):
        return [1.0, 0.0]


@pytest.fixture
def engine(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "resolve_provider", lambda _config: NoVectors())
    monkeypatch.setattr(tokens, "_get_encoder", lambda: None)  # the same count with and without tiktoken
    config = LCMConfig(
        database_path=str(tmp_path / "lcm.db"), embeddings_enabled=True, embedding_provider="mock",
        embedding_model="mock-model", proactive_recall_enabled=True, proactive_recall_min_score=0.0,
    )
    engine = LCMEngine(config=config, hermes_home=str(tmp_path / "home"))
    engine.on_session_start("today", platform="cli", conversation_id="c")
    yield engine
    engine.shutdown()


def put_three(engine, script):
    question, fact, filler = SCRIPTS[script]
    # Words of another chat; different lengths, so that no two messages are copies.
    return question, [engine._store.append("old", {"role": "user", "content": filler * (12 + i) + fact + filler * 12})
                      for i in range(3)]


def unasked(engine, question):
    block = engine._build_proactive_recall_message([{"role": "user", "content": question}], "user", set())
    return [line for line in block["content"].split("\n") if line.startswith("- [")]


@pytest.mark.parametrize("script", SCRIPTS)
def test_unasked_memory_shows_the_piece_of_the_word_search(engine, script):
    question, ids = put_three(engine, script)
    found = json.loads(tools.lcm_grep({"query": question, "session_scope": "all"}, engine=engine))["results"]
    pieces = {row["store_id"]: row["snippet"][:300] for row in found}
    shown = unasked(engine, question)
    assert len(shown) == 3
    for store_id in ids:
        line = next(line for line in shown if f"store_id={store_id}," in line)
        assert f"] {pieces[store_id].strip()} (expand: " in line


@pytest.mark.parametrize("script", SCRIPTS)
def test_the_agents_own_recall_still_fills_the_piece(engine, script):
    question, ids = put_three(engine, script)
    # A model cannot ask for the short piece: it is not a tool argument.
    hits = json.loads(engine.handle_tool_call("lcm_recall", {"query": question, "fill_snippets": False}))["hits"]
    assert sorted(hit["store_id"] for hit in hits) == ids
    for hit in hits:
        assert len(hit["snippet"]) == 300 and question in hit["snippet"]
        assert hit["snippet"] in engine._store.get(hit["store_id"])["content"]


def test_unasked_summary_shows_its_part_with_the_questions_words(engine):
    """That part has no more characters than the beginning had (#950)."""
    text = "- " + "We talked about the garden and the new fence. " * 8 + "\n- The harbour restaurant is called Kestrel."
    node = engine._dag.add_node(SummaryNode(
        session_id="old", depth=0, summary=text, token_count=90, source_token_count=900, source_ids=[],
        source_type="messages", created_at=time.time(), latest_at=time.time(),
    ))
    vectors = VectorStore(engine._store.db_path, config=engine._config)
    vectors.register_profile("mock-model", "mock", 2)
    vectors.record_embedding(str(node), "summary", "mock-model", [1.0, 0.0],
                             identity=vectors.capture_identity("mock-model", provider="mock"))
    vectors.close()
    [line] = unasked(engine, "What is the harbour restaurant called?")
    assert "Kestrel" in line
    assert len(line[line.index("] ") + 2:line.index(" (expand: ")]) <= 300
