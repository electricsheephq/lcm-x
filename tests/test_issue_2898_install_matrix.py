"""#2898 install shapes through the real hooks, worker, and SQLite backfills."""

import json
import sqlite3
import time
from collections import Counter
from contextlib import ExitStack, closing
from itertools import product
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

import hermes_lcm
from hermes_lcm import command, embedding_maintenance, embedding_provider, engine, maintenance_scheduler
from hermes_lcm.dag import SummaryNode
from hermes_lcm.vector_store import VectorStore
from tests.behaviour.voyage_stub import FakeClock, VoyageStub
from tests.test_embedding_provider import CachedFastembedModel, _openai_compatible_success, _response
from tests.test_issue_1931_delegate_children import Agent, DELEGATE, PARENT_VIEW, child_view
from tests.test_issue_622_slow_load import _Ctx, _install_host, _Manager

BASE_COMMIT = "e8ad98d561dbd24496ac2cb6bfb2a2df97020993"
BASE_FILE = Path(__file__).with_name("fixtures") / "issue_2898_install_matrix_base.json"
PROFILES = ("none", "summary", "chunk", "both")
CLOUD_PROVIDERS = {"voyage", "openai-compatible"}
# Each entry covers every listed profile × setting × event end to end.
INSTALL_SHAPES = (
    ("fastembed", PROFILES, "end-to-end"),
    ("ollama-loopback", PROFILES, "end-to-end"),
    ("ollama-remote", PROFILES, "end-to-end"),
    ("voyage", (*PROFILES, "stale-chunk"), "end-to-end"),
    ("openai-compatible", (*PROFILES, "stale-chunk", "other-provider-chunk"), "end-to-end"),
)
EVENTS = ("bind", "turn-write", "turn-empty", "child-conflict")
CELLS = [
    cell for provider, profiles, _coverage in INSTALL_SHAPES
    for cell in product((provider,), profiles, ("on", "off"), EVENTS)
]
FAILING_CELLS = [("openai-compatible", "both", "on", f"bind-{failure}")
                 for failure in ("500", "timeout", "401", "403")]


def cell_id(cell):
    return "/".join(cell)


def _forbid_provider_io(**kwargs):
    pytest.fail(f"unexpected unstubbed embedding request to {kwargs.get('url')}")


def _install_provider(patch, stack, provider, note_request, cache_path, failure):
    patch.setattr(embedding_provider, "_default_http_transport", _forbid_provider_io)
    if provider == "voyage":
        class ObservedVoyage(VoyageStub):
            def __call__(self, **kwargs):
                note_request()
                return super().__call__(**kwargs)

        stack.enter_context(ObservedVoyage().installed())
        return
    if provider == "fastembed":
        class ObservedModel(CachedFastembedModel):
            constructions = []

            def embed(self, texts):
                note_request()
                return super().embed(texts)

            def query_embed(self, texts):
                note_request()
                return super().query_embed(texts)

        patch.setenv("FASTEMBED_CACHE_PATH", str(cache_path))
        patch.setattr(embedding_provider, "_load_fastembed", lambda: ObservedModel)
        patch.setattr(embedding_provider, "probe_provider_availability", lambda _: {"available": True})
        return

    def transport(*, payload, url, **kwargs):
        note_request(payload["input"])
        count = len(payload["input"])
        if provider == "openai-compatible":
            assert url == "https://provider.test/v1/embeddings"
            if failure == "timeout":
                raise TimeoutError("synthetic transport timeout")
            if failure:
                return _response(int(failure), {})
            return _openai_compatible_success(count, dim=2)
        assert url == f"{_ollama_url(provider)}/api/embed"
        return _response(200, {"embeddings": [[1.0, 0.0] for _ in range(count)]})

    patch.setattr(embedding_provider, "_default_http_transport", transport)


def _ollama_url(provider):
    host = "127.0.0.1" if provider == "ollama-loopback" else "192.0.2.1"
    return f"http://{host}:11434"


def _seed_profiles(config, shape):
    provider = config.embedding_provider
    chunk_identity = None
    with closing(VectorStore(config.database_path, config=config)) as store:
        for task in ("summary", "chunk"):
            if shape not in (task, "both", "stale-chunk", "other-provider-chunk"):
                continue
            model = config.embedding_model
            revision = command.embedding_privacy_revision(config) if provider in CLOUD_PROVIDERS else ""
            if task == "chunk":
                model = embedding_provider.default_chunk_model(provider, model)
                if shape == "stale-chunk":
                    revision = "synthetic-stale-vector-revision"
            registered_provider = "voyage" if task == "chunk" and shape == "other-provider-chunk" else provider
            identity = store.register_profile(model, registered_provider, 1024 if provider == "voyage" else 2,
                                              revision=revision, task=task)
            if task == "chunk":
                chunk_identity = identity
    return chunk_identity


def _backlog(db_path, identity):
    if identity is None:
        return None
    with closing(sqlite3.connect(db_path)) as conn:
        row = conn.execute("SELECT value FROM metadata WHERE key=?", (f"embedding_catchup:chunk:{identity}",)).fetchone()
    return bool(json.loads(row[0])["remaining"]) if row else None


def _record_vectors(db_path, config, result):
    with closing(sqlite3.connect(db_path)) as conn:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        result["summary_vectors"] = (
            conn.execute("SELECT COUNT(*) FROM lcm_embedding_vectors").fetchone()[0]
            if "lcm_embedding_vectors" in tables else 0
        )
        result["chunk_vectors"] = (
            sorted(row[0] for row in conn.execute("SELECT chunk_id FROM lcm_chunk_vectors"))
            if "lcm_chunk_vectors" in tables else []
        )
        result["expected_chunks"] = sorted(
            chunk.chunk_id
            for message in conn.execute("SELECT store_id, role, content FROM messages")
            for chunk in command.chunk_message(*message, policy=config.embedding_content_policy)
        )


def _chunk_schema(db_path):
    with closing(sqlite3.connect(db_path)) as conn:
        return {
            "tables": [row[0] for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name GLOB 'lcm_chunk*' ORDER BY name"
            )],
            "markers": [row[0] for row in conn.execute(
                "SELECT key FROM metadata WHERE key GLOB 'chunk_*' OR key GLOB 'embedding_catchup:chunk:*' ORDER BY key"
            )],
        }


def observe(cell, path, patch):
    """Run one event on one database; the base driver imports this same helper."""
    provider, profiles, setting, event = cell
    failure = event.removeprefix("bind-") if event.startswith("bind-") else None
    if failure:
        event = "bind"
    db_path = str(path / "matrix.db")
    _install_host(patch, path / "home")
    patch.setenv("HERMES_HOME", str(path / "home"))
    patch.setenv("LCM_DATABASE_PATH", db_path)
    patch.setenv("LCM_EMBEDDINGS_ENABLED", "true")
    patch.setenv("LCM_EMBEDDING_PROVIDER", "ollama" if provider.startswith("ollama-") else provider)
    patch.setenv("LCM_EMBEDDING_MODEL", {
        "fastembed": "BAAI/bge-small-en-v1.5",
        "voyage": "voyage-4-lite",
    }.get(provider, "synthetic-embed"))
    patch.setenv("LCM_OLLAMA_BASE_URL", _ollama_url(provider))
    patch.setenv("LCM_EMBEDDING_BASE_URL", "https://provider.test/v1")
    patch.setenv("LCM_EMBEDDING_API_KEY", "synthetic-test-key")
    patch.setenv("LCM_EMBEDDING_AUTO_CATCHUP_ENABLED", str(setting == "on").lower())
    patch.setenv("LCM_EMBEDDING_MAX_BATCH_ITEMS", "2")
    patch.setenv("LCM_TEMPORAL_ROLLUPS_ENABLED", "false")
    patch.setenv("LCM_BACKGROUND_LEAF_PREP_ENABLED", "false")
    patch.setattr(hermes_lcm.tokens, "_encoder_ready", True)
    patch.setattr(hermes_lcm.tokens, "_encoder", None)
    if not hasattr(hermes_lcm, "register"):
        hermes_lcm.__spec__.loader.exec_module(hermes_lcm)

    scheduler = maintenance_scheduler._RollupMaintenanceScheduler(kind="incremental embedding")
    patch.setattr(maintenance_scheduler, "_EMBEDDING_MAINTENANCE_SCHEDULER", scheduler)
    patch.setattr(maintenance_scheduler, "_EMBEDDING_EXIT_QUIESCE_REGISTERED", True)
    patch.setattr(embedding_maintenance, "_PREPARE", {})
    for name in ("_LAST_PASS", "_FAILURES", "_FAILURE_WARNED", "_CLOUD_NO_PROGRESS_UNTIL",
                 "_CLOUD_UNCERTAIN_RETRY_AT", "_CLOUD_REJECTED_UNTIL"):
        if hasattr(embedding_maintenance, name):
            patch.setattr(embedding_maintenance, name, {})
    patch.setattr(engine, "_EMBEDDING_SCHEMA_READY", set())
    requests = Counter()
    corpus = "probe"
    result = {"passes": [], "event_enqueues": 0, "continuations": 0, "child_return": None, "handoff_requested": False}
    ready = Event()
    sent = []
    if failure:
        clock = FakeClock()
        patch.setattr(embedding_maintenance, "time", SimpleNamespace(monotonic=clock.now, time=embedding_maintenance.time.time))
    else:
        # A pass stops after one second. On a slow machine that adds passes to the recorded list, so the clock runs slowly here.
        slow = SimpleNamespace(**{**vars(time), "monotonic": lambda: time.monotonic() / 50})
        patch.setattr(embedding_maintenance, "time", slow)
        patch.setattr(command, "time", slow)

    def note_request(documents=()):
        requests[corpus] += 1
        if failure and corpus == "chunk":
            sent.append(list(documents))

    def observe_corpus(name, original):
        def run(*args, **kwargs):
            nonlocal corpus
            corpus = name
            result["passes"][-1]["corpora"].append([name, kwargs["retry_uncertain"]])
            try:
                return original(*args, **kwargs)
            finally:
                corpus = "probe"
        return run

    def observe_pass(*args, **kwargs):
        assert ready.wait(10), "the foreground event did not finish"
        current = {"corpora": []}
        result["passes"].append(current)
        returned = run_pass(*args, **kwargs)
        current["outcome"] = returned["outcome"] if isinstance(returned, dict) else returned
        last, current["failures"] = embedding_maintenance.incremental_embedding_state(db_path)
        current["recorded_outcome"] = last[1]
        current["backlog_remaining"] = _backlog(db_path, chunk_identity)
        return returned

    def observe_schedule(*args, **kwargs):
        result["handoff_requested"] |= kwargs.get("handoff", False)
        accepted = schedule(*args, **kwargs)
        if accepted:
            key = "continuations" if kwargs.get("delay", 0) > 0 else "event_enqueues"
            result[key] += 1
        return accepted

    def observe_handoff(*args, **kwargs):
        result["handoff_requested"] = True
        return handoff(*args, **kwargs)

    def failure_snapshot():
        with closing(sqlite3.connect(db_path)) as conn:
            inflight = dict(conn.execute(
                "SELECT embedded_id, state FROM lcm_embedding_backfill_inflight WHERE identity_hash=?", (chunk_identity,)
            ))
        return {"passes": len(result["passes"]), "sent": list(sent), "inflight": inflight}

    with ExitStack() as stack:
        _install_provider(patch, stack, provider, note_request, path / "model-cache", failure)
        ctx = _Ctx(_Manager())
        hermes_lcm.register(ctx)
        offered = ctx.offered
        stack.callback(offered.shutdown)
        main = offered.clone_for_agent() if event == "child-conflict" else offered
        if main is not offered:
            stack.callback(main.shutdown)
        config = main._config
        if hasattr(config, "embedding_auto_catchup_enabled"):
            assert config.embedding_auto_catchup_enabled == (setting == "on")
        if provider == "fastembed":
            # A cached installation can register missing profiles within the real pass.
            embedding_maintenance.note_local_model_present(config)
        if event != "bind":
            with patch.context() as setup:
                setup.setattr(config, "embeddings_enabled", False)
                main.on_session_start("parent", platform="cli", context_length=200_000)
                main.ingest(PARENT_VIEW)

        chunk_identity = _seed_profiles(config, profiles)
        if chunk_identity is not None:
            command._record_embedding_catchup(db_path, "chunk", chunk_identity, False)
        for i in range(10 if failure else 3 if event == "bind" else 1):
            main._store.append("seed", {"role": "user", "content": f"synthetic matrix seed {i}"})
        result["seed_append_backlog"] = _backlog(db_path, chunk_identity)
        if event != "bind" and chunk_identity is not None:
            # Give an event append a clear marker to flip, independent of the seed append.
            command._record_embedding_catchup(db_path, "chunk", chunk_identity, False)
        if not failure:
            main._dag.add_node(SummaryNode(session_id="seed", depth=0, summary="synthetic prior leaf",
                                           created_at=1.0, latest_at=1.0))

        if event == "child-conflict":
            store_child = offered._store_delegate_child_turn

            def observe_child(session_id, messages, **kwargs):
                assert not kwargs.get("after_ingest")
                value = store_child(session_id, messages, **kwargs)
                assert kwargs["outcome"].get("linked") is True
                result["child_return"] = value
                return value

            patch.setattr(offered, "_store_delegate_child_turn", observe_child)

        run_pass, schedule = engine.run_incremental_embedding_pass, scheduler.schedule
        handoff = scheduler.handoff
        patch.setattr(engine, "run_incremental_embedding_pass", observe_pass)
        patch.setattr(scheduler, "schedule", observe_schedule)
        patch.setattr(scheduler, "handoff", observe_handoff)
        for name, attr in (("summary", "_embedding_backfill_summary_run"), ("chunk", "_chunk_backfill_run")):
            patch.setattr(command, attr, observe_corpus(name, getattr(command, attr)))

        try:
            if event == "bind":
                main.on_session_start("parent", platform="cli", context_length=200_000)
            elif event == "child-conflict":
                Agent("child", **DELEGATE).turn(ctx, child_view())
                assert offered._session_id == ""
                assert len(main._store.get_session_messages("child")) == len(child_view())
                assert result["child_return"] == len(child_view())
            else:
                history = list(PARENT_VIEW)
                if event == "turn-write":
                    history += [{"role": "user", "content": "synthetic turn continuation"},
                                {"role": "assistant", "content": "synthetic turn reply"}]
                ctx.hooks["post_llm_call"][0](session_id="parent", platform="cli",
                                            conversation_history=history, context_compressor=main)
                assert len(main._store.get_session_messages("parent")) == len(history)
            result["event_backlog"] = _backlog(db_path, chunk_identity)
            result["event_chunk_schema"] = _chunk_schema(db_path)
        finally:
            ready.set()
            try:
                assert scheduler.drain({main._rollup_maintenance_key("embeddings")}, timeout=10)
                if failure:
                    result["initial_failure"] = failure_snapshot()
                    for checkpoint, seconds in (("inside_hold", 599), ("after_hold", 1)):
                        clock.advance(seconds)
                        main._schedule_embedding_maintenance()
                        assert main.drain_embedding_maintenance(10)
                        result[checkpoint] = failure_snapshot()
            finally:
                try:
                    quiesced = scheduler.quiesce(5)
                finally:
                    embedding_maintenance._STOP_EMBEDDING_MAINTENANCE.clear()
        assert quiesced

        result["drained_backlog"] = _backlog(db_path, chunk_identity)
        result["drained_chunk_schema"] = _chunk_schema(db_path)
        result["requests"] = {name: requests[name] for name in ("summary", "chunk", "probe")}
        _record_vectors(db_path, config, result)
    return result


@pytest.fixture(scope="module")
def base_records():
    fixture = json.loads(BASE_FILE.read_text())
    assert fixture["base"]["commit"] == BASE_COMMIT
    assert set(fixture["records"]) == {cell_id(cell) for cell in CELLS}
    return fixture["records"]


@pytest.mark.parametrize("cell", CELLS, ids=cell_id)
def test_install_shape(cell, tmp_path, monkeypatch, base_records):
    provider, profiles, setting, event = cell
    actual = observe(cell, tmp_path, monkeypatch)
    base = base_records[cell_id(cell)]
    if provider == "fastembed" and setting == "on" and event in {"turn-write", "child-conflict"}:
        # A turn's messages get their vectors from the local model now, not only at the next bind or compaction.
        assert base["event_enqueues"] == 0 and base["chunk_vectors"] == []
        assert actual["event_enqueues"] == 1
        assert actual["child_return"] == base["child_return"]
        assert actual["summary_vectors"] == 1
        assert actual["chunk_vectors"] == actual["expected_chunks"] != []
        assert actual["drained_backlog"] is False or profiles in {"none", "summary"}
        assert not any(observed["failures"] for observed in actual["passes"])
        return
    cloud_on = provider in CLOUD_PROVIDERS and setting == "on"
    if not cloud_on or event == "turn-empty":
        if cloud_on:
            assert actual["event_enqueues"] == actual["continuations"] == 0
            assert actual["passes"] == []
        assert actual == base
        return

    assert actual["event_enqueues"] == 1
    assert actual["child_return"] == base["child_return"]
    assert actual["summary_vectors"] == 1
    assert actual["requests"]["summary"] == 1
    assert actual["passes"][0]["corpora"] == [["summary", False], ["chunk", False]]

    if profiles != "both":
        assert actual["requests"]["probe"] == (2 if provider == "voyage" else 1)
        assert actual["chunk_vectors"] == actual["expected_chunks"]
        assert actual["continuations"] == len(actual["passes"]) - 1 > 0
        assert all(not observed["failures"] for observed in actual["passes"])
        return

    assert actual["requests"]["probe"] == 0
    assert actual["seed_append_backlog"] is True
    assert actual["event_backlog"] is True
    assert actual["drained_backlog"] is False
    assert len(actual["expected_chunks"]) > 2
    assert actual["chunk_vectors"] == actual["expected_chunks"]
    assert actual["requests"]["chunk"] > 1
    assert actual["continuations"] == len(actual["passes"]) - 1 > 0
    assert all(observed["backlog_remaining"] is True for observed in actual["passes"][:-1])
    assert actual["passes"][-1]["backlog_remaining"] is False
    assert all(not observed["failures"] for observed in actual["passes"])


@pytest.mark.parametrize("cell", FAILING_CELLS, ids=cell_id)
def test_failing_provider_install_shape(cell, tmp_path, monkeypatch):
    result = observe(cell, tmp_path, monkeypatch)
    auth = cell[-1] in {"bind-401", "bind-403"}
    first_batch = ["synthetic matrix seed 9", "synthetic matrix seed 8"]
    first = {"passes": 1, "sent": [first_batch],
             "inflight": {} if auth else {"9:0": "uncertain", "10:0": "uncertain"}}
    assert result["initial_failure"] == first
    assert result["inside_hold"] == {**first, "passes": 2}
    assert result["passes"][1]["corpora"] == []
    assert result["passes"][1]["outcome"] == "cloud_no_progress_cooldown"
    second_batch = first_batch if auth else ["synthetic matrix seed 7", "synthetic matrix seed 6"]
    assert result["after_hold"] == {
        "passes": 3, "sent": [first_batch, second_batch],
        "inflight": {} if auth else {**first["inflight"], "7:0": "uncertain", "8:0": "uncertain"},
    }
    assert result["requests"] == {"summary": 0, "chunk": 2, "probe": 0}
    assert len(result["expected_chunks"]) == 10
    assert result["chunk_vectors"] == []
    assert result["continuations"] == 0
    if auth:
        for index in (0, 2):
            assert "chunks=error" in result["passes"][index]["outcome"]
            assert "authentication failed" in result["passes"][index]["recorded_outcome"]
