"""Another local model in the settings takes effect by itself, and a wrong one harms nothing (#1072)."""

import json
import sqlite3
from dataclasses import replace

import pytest

from hermes_lcm import command, embedding_maintenance as maintenance, embedding_provider as providers, tools
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine

FIRST, SECOND, TYPO = "fixture-first", "fixture-second", "fixture-tpyo"
TEXTS = [f"message {i} about {word} " + "detail " * 30 for i, word in enumerate(("harbour", "violin", "glacier"))]


@pytest.fixture
def store(tmp_path, monkeypatch):
    embedded = []

    class Model:
        def __init__(self, *, model_name, local_files_only, **_kwargs):
            if model_name == TYPO:
                raise ValueError(f"Model {model_name} is not supported in TextEmbedding")
            self.name = model_name

        def query_embed(self, texts):
            return [[1.0, 0.0] if self.name == FIRST else [0.0, 1.0, 0.0] for _ in texts]

        def embed(self, texts):
            embedded.extend((self.name, text) for text in texts)
            return self.query_embed(texts)

    monkeypatch.setattr(providers, "_load_fastembed", lambda: Model)
    monkeypatch.setattr(providers, "_FASTEMBED_MODELS", {})

    def probe(config):
        return {"provider": "fastembed", "model": config.embedding_model, "available": True, "detail": "offline fixture"}

    monkeypatch.setattr(providers, "probe_provider_availability", probe)
    monkeypatch.setattr(tools, "probe_provider_availability", probe)
    config = LCMConfig(database_path=str(tmp_path / "s.db"), embeddings_enabled=True, embedding_provider="fastembed",
                       embedding_model=FIRST, temporal_rollups_enabled=False)
    engine = LCMEngine(config=config, hermes_home=str(tmp_path / "home"))
    engine._session_id = "s"
    for text in TEXTS:
        engine._store.append("s", {"role": "user", "content": text})
    engine.embedded = embedded
    yield engine
    engine.shutdown()


def use(engine, model):
    engine._config = replace(engine._config, embedding_model=model)
    maintenance._prepare_local_model(maintenance._local_model_key(engine._config), engine._store.db_path, engine._config)


def run(engine):
    outcome = ""
    for _ in range(4):
        outcome = maintenance.run_incremental_embedding_pass(engine._store.db_path, engine._config)
    return outcome


def active(engine):
    with sqlite3.connect(engine._store.db_path) as conn:
        return {name for (name,) in conn.execute("SELECT model_name FROM lcm_embedding_profile WHERE active=1")}


def recall(engine):
    return json.loads(engine.handle_tool_call("lcm_recall", {"query": "harbour", "session_scope": "all"}))


def new_process(monkeypatch):
    monkeypatch.setattr(maintenance, "_LOCAL_ACTIVE", set())


def test_a_wrong_model_name_leaves_the_vectors_and_correcting_it_computes_nothing(store, monkeypatch):
    use(store, FIRST)
    run(store)
    assert active(store) == {FIRST} and recall(store)["provenance"]["coverage"]["chunk"] == "full"
    before = list(store.embedded)
    new_process(monkeypatch)
    use(store, TYPO)
    assert run(store) == "model_unavailable"
    assert active(store) == {FIRST}
    wrong = recall(store)
    print("WRONG NAME", wrong["provenance"]["arms_run"], wrong["degraded_reason"], len(wrong["hits"]))
    assert wrong["hits"] and "unavailable" in wrong["degraded_reason"]
    use(store, FIRST)
    run(store)
    assert store.embedded == before
    assert recall(store)["provenance"]["coverage"]["chunk"] == "full"
