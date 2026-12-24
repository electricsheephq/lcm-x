"""A finished turn starts the local model's pass over its new messages, and never waits for it (#1014)."""

import json
import sqlite3
import time
from contextlib import ExitStack, closing
from threading import Event

import pytest

import hermes_lcm
from hermes_lcm import command, embedding_maintenance, embedding_provider, engine, maintenance_scheduler, tools
from tests.test_embedding_provider import CachedFastembedModel
from tests.test_issue_622_slow_load import _Ctx, _install_host, _Manager

HISTORY = [{"role": "user", "content": "The hallway is going to be sage green."},
           {"role": "assistant", "content": "Noted, sage green for the hallway."}]


@pytest.fixture
def host(tmp_path, monkeypatch):
    """The registered plugin with a chat open; its worker, a gate in front of the encoder, and the enqueued passes."""
    gate, entered, enqueued, broken = Event(), Event(), [], Event()

    class GatedModel(CachedFastembedModel):
        constructions = []

        def embed(self, texts):
            entered.set()
            assert gate.wait(20), "the test never opened the encoder"
            if broken.is_set():
                broken.clear()
                raise RuntimeError("one failed encode")
            return super().embed(texts)

    _install_host(monkeypatch, tmp_path / "home")
    for name, value in {"HERMES_HOME": tmp_path / "home", "LCM_DATABASE_PATH": tmp_path / "turn.db",
                        "LCM_EMBEDDINGS_ENABLED": "true", "LCM_EMBEDDING_PROVIDER": "fastembed",
                        "FASTEMBED_CACHE_PATH": tmp_path / "models", "LCM_TEMPORAL_ROLLUPS_ENABLED": "false"}.items():
        monkeypatch.setenv(name, str(value))
    monkeypatch.setattr(embedding_provider, "_load_fastembed", lambda: GatedModel)
    available = lambda _: {"provider": "fastembed", "model": "synthetic", "available": True, "detail": ""}  # noqa: E731
    monkeypatch.setattr(embedding_provider, "probe_provider_availability", available)
    monkeypatch.setattr(tools, "probe_provider_availability", available)
    monkeypatch.setattr(embedding_maintenance, "_PREPARE", {})
    monkeypatch.setattr(engine, "_EMBEDDING_SCHEMA_READY", set())
    scheduler = maintenance_scheduler._RollupMaintenanceScheduler(kind="incremental embedding")
    monkeypatch.setattr(maintenance_scheduler, "_EMBEDDING_MAINTENANCE_SCHEDULER", scheduler)
    monkeypatch.setattr(maintenance_scheduler, "_EMBEDDING_EXIT_QUIESCE_REGISTERED", True)
    if not hasattr(hermes_lcm, "register"):
        hermes_lcm.__spec__.loader.exec_module(hermes_lcm)
    with ExitStack() as stack:
        ctx = _Ctx(_Manager())
        hermes_lcm.register(ctx)
        offered = ctx.offered
        stack.callback(offered.shutdown)
        stack.callback(gate.set)
        with monkeypatch.context() as opening:
            opening.setattr(offered._config, "embeddings_enabled", False)
            offered.on_session_start("now", platform="cli", context_length=200_000)
        schedule = scheduler.schedule
        monkeypatch.setattr(scheduler, "schedule", lambda *a, **k: enqueued.append(k.get("delay", 0)) or schedule(*a, **k))

        def turn(history=HISTORY):
            ctx.hooks["post_llm_call"][0](session_id="now", platform="cli", conversation_history=list(history),
                                          context_compressor=offered)

        turn.broken = broken
        yield offered, turn, gate, entered, enqueued


def vectors(engine_):
    with closing(sqlite3.connect(engine_._store.db_path)) as conn:
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='lcm_chunk_vectors'").fetchone():
            return 0
        return conn.execute("SELECT COUNT(*) FROM lcm_chunk_vectors").fetchone()[0]


def test_the_turn_ends_while_the_encoder_still_works(host):
    offered, turn, gate, entered, enqueued = host
    embedding_maintenance.note_local_model_present(offered._config)
    turn()  # returns although the encoder is stuck: a wait would run into the gate's 20 seconds and fail
    assert entered.wait(10)
    assert vectors(offered) == 0
    assert len(offered._store.get_session_messages("now")) == 2
    gate.set()
    assert offered.drain_embedding_maintenance(10)
    assert vectors(offered) == 2


@pytest.mark.parametrize("catch_up", [True, False], ids=["as shipped", "without the pass"])
def test_another_open_chat_finds_it_by_meaning(host, catch_up):
    offered, turn, gate, _, _ = host
    gate.set()
    embedding_maintenance.note_local_model_present(offered._config)
    offered._config.embedding_auto_catchup_enabled = catch_up
    turn()
    assert offered.drain_embedding_maintenance(10)
    other = engine.LCMEngine(config=offered._config)
    try:
        with pytest.MonkeyPatch.context() as opening:
            opening.setattr(other, "_schedule_embedding_maintenance", lambda: None)
            other.on_session_start("other", platform="cli", context_length=200_000)
        page = json.loads(other.handle_tool_call("lcm_recall", {"query": "which colour did we pick downstairs"}))
        found = [hit for hit in page.get("hits") or page.get("results") or [] if "sage green" in json.dumps(hit)]
        assert bool(found) is catch_up, page
    finally:
        other.shutdown()


def test_a_turn_without_new_messages_starts_nothing(host):
    offered, turn, gate, _, enqueued = host
    gate.set()
    embedding_maintenance.note_local_model_present(offered._config)
    turn()
    assert offered.drain_embedding_maintenance(10)
    before = len(enqueued)
    turn()
    assert len(enqueued) == before


def test_after_a_failed_encode_the_passes_come_to_rest(host):
    """The unsure rows wait 600 s for their second try. Until then a turn must not start passes without end."""
    offered, turn, gate, _, enqueued = host
    gate.set()
    embedding_maintenance.note_local_model_present(offered._config)
    turn()
    assert offered.drain_embedding_maintenance(10)
    turn.broken.set()
    longer = [*HISTORY, {"role": "user", "content": "And the kitchen?"}, {"role": "assistant", "content": "Still white."}]
    turn(longer)
    assert offered.drain_embedding_maintenance(10)
    enqueued.clear()
    turn([*longer, {"role": "user", "content": "Good."}, {"role": "assistant", "content": "Fine."}])
    until = time.monotonic() + 10
    while not any(delay >= 600 for delay in enqueued) and time.monotonic() < until:
        time.sleep(0.02)
    assert enqueued[-1] >= 600 and len(enqueued) <= 20, (len(enqueued), enqueued[-3:])


def test_the_turn_counter_is_no_progress_and_the_older_part_of_the_store_is(host):
    offered, turn, gate, _, _ = host
    gate.set()
    embedding_maintenance.note_local_model_present(offered._config)
    turn()
    assert offered.drain_embedding_maintenance(10)
    path = offered._store.db_path
    seen = embedding_maintenance._scan_frontier(path, command)
    with closing(sqlite3.connect(path)) as conn, conn:
        key, = conn.execute("SELECT key FROM metadata WHERE key LIKE 'chunk_gapfill_scan:%' AND key NOT LIKE '%:low'").fetchone()
        conn.execute("UPDATE metadata SET value=json_set(value, '$.turn', 999) WHERE key=?", (key,))
    assert embedding_maintenance._scan_frontier(path, command) == seen
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("INSERT OR REPLACE INTO metadata(key, value) VALUES(?, ?)", (key + ":low", '{"high": 7, "turn": 999}'))
    assert embedding_maintenance._scan_frontier(path, command) != seen


@pytest.mark.parametrize("why", ["model unavailable", "model still preparing", "catch-up off", "two CPUs at defaults", "embeddings off"])
def test_no_pass_where_it_would_not_help(host, monkeypatch, why):
    offered, turn, _, _, enqueued = host
    config = offered._config
    embedding_maintenance.note_local_model_present(config)
    if why.startswith("model"):
        state = why.split()[-1]
        embedding_maintenance._PREPARE[embedding_maintenance._local_model_key(config)] = (state, "synthetic")
    if why == "catch-up off":
        config.embedding_auto_catchup_enabled = False
    elif why == "two CPUs at defaults":
        config.embeddings_enabled_explicit = False
        monkeypatch.setattr(tools, "effective_cpus", lambda: 2.0)
    elif why == "embeddings off":
        config.embeddings_enabled = False
    turn()
    assert enqueued == [] and len(offered._store.get_session_messages("now")) == 2
