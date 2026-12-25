"""Another local model in the settings takes effect by itself, and a wrong one harms nothing (#1072)."""

import json
import sqlite3
from dataclasses import replace

import pytest

from hermes_lcm import command, embedding_maintenance as maintenance, embedding_provider as providers, tools
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryNode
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


def process(monkeypatch, state=None):
    """What a process remembers here is only which of its models were active."""
    state = set() if state is None else state
    monkeypatch.setattr(maintenance, "_LOCAL_ACTIVE", state)
    return state


def index_line(engine):
    return [line for line in command.handle_lcm_command("status", engine).splitlines() if "embedding_local_index" in line]


def test_a_wrong_model_name_leaves_the_vectors_and_correcting_it_computes_nothing(store, monkeypatch):
    use(store, FIRST)
    run(store)
    assert active(store) == {FIRST} and recall(store)["provenance"]["coverage"]["chunk"] == "full"
    before = list(store.embedded)
    process(monkeypatch)
    use(store, TYPO)
    assert run(store) == "model_unavailable"
    assert active(store) == {FIRST}
    wrong = recall(store)
    assert wrong["hits"] and "unavailable" in wrong["degraded_reason"]  # words only while the name is wrong
    assert TYPO in index_line(store)[0] and "stored vectors are kept" in index_line(store)[0]
    use(store, FIRST)
    run(store)
    assert store.embedded == before
    assert recall(store)["provenance"]["coverage"]["chunk"] == "full"


def test_another_model_takes_effect_by_itself_and_going_back_computes_nothing(store, monkeypatch, caplog):
    use(store, FIRST)
    run(store)
    assert index_line(store) == []
    process(monkeypatch)
    use(store, SECOND)
    assert index_line(store) and FIRST in index_line(store)[0]
    run(store)
    assert active(store) == {SECOND}
    assert recall(store)["provenance"]["coverage"]["chunk"] == "full"
    assert len([r for r in caplog.records if "local embedding model changed" in r.getMessage()]) == 1
    before = list(store.embedded)
    assert {name for name, _ in before} == {FIRST, SECOND}
    process(monkeypatch)
    use(store, FIRST)
    run(store)
    assert active(store) == {FIRST} and store.embedded == before
    assert recall(store)["provenance"]["coverage"]["chunk"] == "full"


def test_two_processes_with_different_models_do_not_take_turns(store, monkeypatch):
    gateway, desktop, seen = set(), set(), []
    for _ in range(5):
        for state, model in ((gateway, FIRST), (desktop, SECOND)):
            process(monkeypatch, state)
            use(store, model)
            run(store)
            seen.append(active(store))
    assert seen == [{FIRST}] + [{SECOND}] * 9  # the later start wins once
    process(monkeypatch, gateway)
    use(store, FIRST)
    outcome = maintenance.run_incremental_embedding_pass(store._store.db_path, store._config)
    assert outcome == "auto_register_superseded"
    assert SECOND in index_line(store)[0] and FIRST in index_line(store)[0]
    # Its own index was complete, but gets no new rows: it must not answer as if it were.
    answer = recall(store)
    assert answer["provenance"]["arms_run"] == ["fts"] and "belongs to the model" in answer["degraded_reason"]


def test_the_status_line_counts_until_the_index_answers(store, monkeypatch):
    use(store, FIRST)
    run(store)
    monkeypatch.setattr(tools, "_recall_catchup_reason", lambda *_args: "chunk semantic index catching up (1 rows not yet embedded)")
    store._store.append("s", {"role": "user", "content": "one more"})
    assert index_line(store) == [f"embedding_local_index: about 3 of 4 messages indexed with {FIRST}; meanwhile "
                                 "lcm_recall finds messages by their words only"]
    status = json.loads(store.handle_tool_call("lcm_status", {}))
    assert status["embeddings"]["local_index"].startswith("about 3 of 4 messages")


@pytest.mark.parametrize("mode", ["semantic", "hybrid"])
def test_grep_by_meaning_leaves_a_half_built_index_to_the_words(store, monkeypatch, mode):
    def grep():
        return json.loads(store.handle_tool_call("lcm_grep", {"query": "lighthouse", "mode": mode}))

    for number in range(40):  # the newest are indexed first, so the only match comes last
        store._dag.add_node(SummaryNode(session_id="s", depth=0, summary=f"note {number}" if number else "The lighthouse",
                                        created_at=number + 1.0, latest_at=number + 1.0))
    use(store, FIRST)
    run(store)
    assert grep()["coverage"] == "full" and not grep()["degraded_to_fts"]
    process(monkeypatch)
    use(store, SECOND)
    maintenance.run_incremental_embedding_pass(store._store.db_path, store._config, slice_state={})

    answer = grep()

    assert answer["degraded_to_fts"] is True and answer["coverage"] == "none"
    assert answer["degraded_reason"] == "summary semantic index catching up (8 rows not yet embedded)"
    assert [hit["snippet"] for hit in answer["results"]] == ["The lighthouse"]
    store._session_id = "without-summaries"
    assert "no summaries yet" in grep()["note"]  # nothing is missing here
    store._session_id = "s"
    run(store)
    assert grep()["coverage"] == "full" and not grep()["degraded_to_fts"]


def test_vectors_of_another_provider_are_not_replaced(store):
    use(store, FIRST)
    run(store)
    with sqlite3.connect(store._store.db_path) as conn:
        conn.execute("UPDATE lcm_embedding_profile SET provider='voyage', model_name='voyage-4'")
    use(store, SECOND)
    run(store)
    assert active(store) == {"voyage-4"}


def test_half_a_switch_is_finished_by_the_next_pass(store, monkeypatch):
    use(store, FIRST)
    run(store)
    use(store, SECOND)
    process(monkeypatch)
    register = command.VectorStore.register_profile

    def fails_for_chunks(self, *args, **kwargs):
        if kwargs.get("task") == "chunk":
            raise sqlite3.OperationalError("database is locked")
        return register(self, *args, **kwargs)

    with monkeypatch.context() as broken:
        broken.setattr(command.VectorStore, "register_profile", fails_for_chunks)
        run(store)
    assert active(store) == {FIRST, SECOND}
    run(store)
    assert active(store) == {SECOND}
    assert recall(store)["provenance"]["coverage"]["chunk"] == "full"


@pytest.mark.parametrize("case", ["changed", "superseded", "no model named"])
def test_only_the_message_index_is_there_and_from_another_model(store, monkeypatch, caplog, case):
    use(store, FIRST)
    run(store)
    with sqlite3.connect(store._store.db_path) as conn:
        conn.execute("UPDATE lcm_embedding_profile SET active=0 WHERE task LIKE 'summary%'")
    process(monkeypatch)
    use(store, "" if case == "no model named" else SECOND)
    if case == "superseded":
        maintenance._LOCAL_ACTIVE.add((maintenance.database_identity(store._store.db_path), maintenance._local_model_key(store._config)))
    outcome, reason = maintenance._run_pass(store._store.db_path, store._config, None)[:2]
    if case == "changed":
        assert active(store) == {SECOND} and f"changed from {FIRST} to {SECOND}" in caplog.text
    else:
        assert outcome == ("auto_register_superseded" if case == "superseded" else f"local_model_kept:{FIRST}")
        assert FIRST in reason and active(store) == {FIRST}


def test_a_store_shared_with_another_provider_stays_as_it_is(store, monkeypatch):
    use(store, FIRST)
    run(store)
    with sqlite3.connect(store._store.db_path) as conn:
        conn.execute("UPDATE lcm_embedding_profile SET provider='voyage', model_name='voyage-4' WHERE task LIKE 'summary%'")
    process(monkeypatch)
    use(store, SECOND)
    run(store)
    assert active(store) == {"voyage-4", FIRST}


def test_a_process_that_names_no_model_replaces_none(store, monkeypatch, caplog):
    use(store, SECOND)
    run(store)
    process(monkeypatch)
    use(store, "")
    assert run(store) == f"local_model_kept:{SECOND}"
    assert len([r for r in caplog.records if r.levelname == "WARNING" and "names no model" in r.getMessage()]) == 1
    assert "names no model; set LCM_EMBEDDING_MODEL" in index_line(store)[0]
    assert active(store) == {SECOND}
