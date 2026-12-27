"""Slash commands must respect profile and bound-session ownership (#852)."""

import importlib.util
from pathlib import Path
import sqlite3
import subprocess
import sys
import types
import weakref

import pytest

from hermes_lcm import command, engine as engine_module, engine_registry, runtime_identity
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.vector_store import VectorStore
from tests.status_text import stable_status


REFUSAL = (
    "The command could not resolve this session's LCM engine in this process; "
    "run it from a process launched for this profile."
)
OWNERSHIP_REFUSAL = (
    "The command could not prove ownership of this session's LCM engine; "
    "retry after the session has started. "
    "Run the command inside the chat itself; a separate process is not bound to the session."
)


@pytest.fixture
def plugin(monkeypatch):
    host = types.ModuleType("hermes_constants")
    host.profile_name_for_home = lambda home: Path(home).name
    monkeypatch.setitem(sys.modules, "hermes_constants", host)
    path = Path(__file__).resolve().parents[1] / "__init__.py"
    spec = importlib.util.spec_from_file_location("issue_852_plugin", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def engines(tmp_path, monkeypatch):
    for name in ("_ACTIVE_ENGINES_BY_SESSION_ID", "_ACTIVE_ENGINES_BY_CONVERSATION_ID"):
        registry = weakref.WeakValueDictionary()
        monkeypatch.setattr(engine_registry, name, registry)
        monkeypatch.setattr(engine_module, name, registry)
    class OfflineProvider:
        provider_id = "ollama"
        model_id = "test-model"

        def embed_query(self, _text):
            return [0.1, 0.2, 0.3]

    monkeypatch.setattr(command, "resolve_provider", lambda _config: OfflineProvider())
    result = []
    for profile in ("launch", "session"):
        config = LCMConfig(
            database_path=str(tmp_path / profile / "lcm.db"),
            embeddings_enabled=True,
            embedding_provider="ollama",
            embedding_model="test-model",
        )
        result.append(LCMEngine(config=config, hermes_home=str(tmp_path / profile)))
    yield result
    for engine in result:
        engine.shutdown()


def _snapshot(engine):
    with sqlite3.connect(engine._store.db_path) as conn:
        tables = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name"
        ).fetchall()
        return {
            name: conn.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
            for (name,) in tables
        }


def _handler(plugin, monkeypatch, prototype, context, resolved=None):
    monkeypatch.setattr(plugin, "_session_context_value", lambda key: context.get(key, ""))
    calls = []

    def resolve(**kwargs):
        calls.append(kwargs)
        return resolved

    return plugin._make_command_handler(command.handle_lcm_command, prototype, resolve), calls


@pytest.mark.parametrize("raw_args", ["embed backfill --apply", "embed warmup"])
@pytest.mark.parametrize("context_key", ["HERMES_SESSION_ID", "HERMES_SESSION_KEY"])
def test_unresolved_session_refuses_writes(plugin, engines, monkeypatch, raw_args, context_key):
    prototype, _session = engines
    if "backfill" in raw_args:
        vectors = VectorStore(prototype._store.db_path)
        vectors.register_profile("test-model", "ollama", 3)
        vectors.close()
    before = _snapshot(prototype)
    # review F1: refusal requires a known different session profile.
    handler, calls = _handler(plugin, monkeypatch, prototype, {
        context_key: "other-profile", "HERMES_SESSION_PROFILE": "session",
    })

    result = handler(raw_args)

    assert _snapshot(prototype) == before
    assert result == REFUSAL
    assert len(calls) == 1


@pytest.mark.parametrize("raw_args", [
    "", "status", "help", "doctor clean", "doctor clean lifecycle", "doctor source",
    "doctor retention", "rotate", "rollups", "preset show", "preset suggest",
])
def test_unresolved_session_read_names_fallback_store(plugin, engines, monkeypatch, raw_args):
    prototype, _session = engines
    expected = command.handle_lcm_command(raw_args, prototype)
    before = _snapshot(prototype)
    handler, _calls = _handler(
        plugin, monkeypatch, prototype, {"HERMES_SESSION_ID": "other-profile"}
    )

    assert stable_status(handler(raw_args)) == stable_status(
        expected + f"\nstore: {prototype._config.database_path}"
    )
    assert _snapshot(prototype) == before


def test_no_session_context_write_uses_prototype(plugin, engines, monkeypatch):
    prototype, session = engines
    expected = command.handle_lcm_command("embed warmup", session)
    before = _snapshot(session)
    handler, calls = _handler(plugin, monkeypatch, prototype, {})

    # review F1: an unknown session profile now discloses the fallback store.
    assert handler("embed warmup") == expected + f"\nstore: {prototype._config.database_path}"
    assert _snapshot(prototype)["lcm_embedding_profile"] == 2
    assert _snapshot(session) == before
    assert calls == []


def test_resolved_session_write_uses_session_store(plugin, engines, monkeypatch):
    prototype, session = engines
    before = _snapshot(prototype)
    context = {
        "HERMES_SESSION_ID": "session-id", "HERMES_SESSION_KEY": "session-key",
        "HERMES_SESSION_PROFILE": "session",
    }
    handler, calls = _handler(plugin, monkeypatch, prototype, context, session)

    assert "status: ready" in handler("embed warmup")
    assert _snapshot(session)["lcm_embedding_profile"] == 2
    assert _snapshot(prototype) == before
    assert calls == [{"session_id": "session-id", "conversation_id": "session-key"}]


def test_resolver_legacy_return_stays_an_engine(plugin, engines, monkeypatch):
    prototype, _session = engines
    monkeypatch.setattr(plugin, "_session_context_value", lambda _key: "")
    assert plugin._command_engine_for_current_session(prototype, lambda **_kw: None) is prototype


@pytest.mark.parametrize("raw_args", [
    "doctor", "doctor clean apply", "doctor clean lifecycle apply", "doctor repair",
    "doctor repair apply", "doctor repair level3", "doctor repair level3 apply",
    "doctor repair stuck-window", "doctor repair stuck-window apply",
    "doctor repair schema-stamp", "doctor repair schema-stamp apply", "doctor source apply",
    "backup", "rotate apply", "rollups rebuild day", "assertions rebuild --apply",
    "preset apply codex_gpt_long_context --dry-run", "embed backfill", "future-command",
])
def test_other_write_paths_fail_closed(plugin, engines, monkeypatch, raw_args):
    prototype, _session = engines
    before = _snapshot(prototype)
    # review F1: refusal requires a known different session profile.
    handler, _calls = _handler(plugin, monkeypatch, prototype, {
        "HERMES_SESSION_KEY": "other-profile", "HERMES_SESSION_PROFILE": "session",
    })
    assert handler(raw_args) == REFUSAL
    assert _snapshot(prototype) == before


@pytest.mark.parametrize("raw_args", ["embed warmup", "doctor", "status"])
def test_cold_start_same_profile_matches_resolved_output(
    plugin, engines, monkeypatch, raw_args,
):
    prototype, _session = engines
    context = {"HERMES_SESSION_ID": "fresh-session", "HERMES_SESSION_PROFILE": "launch"}
    resolved, _ = _handler(plugin, monkeypatch, prototype, context, prototype)
    expected = resolved(raw_args)
    fallback, _ = _handler(plugin, monkeypatch, prototype, context)

    assert stable_status(fallback(raw_args)) == stable_status(expected)
    if raw_args == "embed warmup":
        assert _snapshot(prototype)["lcm_embedding_profile"] == 2


@pytest.mark.parametrize("raw_args", ["doctor", "status"])
def test_cold_start_same_profile_matches_when_git_probes_time_out(
    plugin, engines, monkeypatch, raw_args,
):
    prototype, _session = engines
    context = {"HERMES_SESSION_ID": "fresh-session", "HERMES_SESSION_PROFILE": "launch"}
    run = runtime_identity.subprocess.run
    git_outputs = {
        ("status", "--porcelain"): "",
        ("rev-parse", "HEAD"): "1" * 40,
        ("rev-parse", "--abbrev-ref", "HEAD"): "test-branch",
        ("config", "--get", "remote.origin.url"): "",
    }
    time_out = False

    def run_git_probe(argv, **kwargs):
        if argv[0] != "git":
            return run(argv, **kwargs)
        if time_out:
            raise subprocess.TimeoutExpired(argv, kwargs["timeout"])
        return subprocess.CompletedProcess(argv, 0, stdout=git_outputs[tuple(argv[3:])])

    monkeypatch.setattr(runtime_identity.subprocess, "run", run_git_probe)
    resolved, _ = _handler(plugin, monkeypatch, prototype, context, prototype)
    expected = resolved(raw_args)

    fallback, _ = _handler(plugin, monkeypatch, prototype, context)
    time_out = True
    actual = fallback(raw_args)

    assert "plugin_git_branch: test-branch" in expected
    assert "plugin_git_branch: (unavailable)" in actual
    assert stable_status(actual) == stable_status(expected)


def test_different_profile_cold_read_uses_session_store(plugin, engines, monkeypatch, tmp_path):
    prototype, session = engines
    before_prototype = _snapshot(prototype)
    before_session = _snapshot(session)
    # The fallback resolves the session profile's home through the host helper;
    # point it at the fixture's tmp profiles. The fixture's fake
    # hermes_constants shadows the real module, so install a minimal fake
    # hermes_cli.profiles instead of importing the real one.
    fake_profiles = types.ModuleType("hermes_cli.profiles")
    fake_profiles.get_profile_dir = lambda name: tmp_path / name
    monkeypatch.setitem(sys.modules, "hermes_cli.profiles", fake_profiles)
    handler, _ = _handler(plugin, monkeypatch, prototype, {
        "HERMES_SESSION_ID": "fresh-session", "HERMES_SESSION_PROFILE": "session",
    })

    # A cold secondary session has no resident engine; a read-listed command
    # renders from the session profile's own store (#2125). The answer
    # discloses the store actually read (launch-config provenance).
    expected = command.handle_lcm_command("status", session)
    actual = handler("status")
    assert actual.endswith(f"\nstore: {session._store.db_path}")
    assert stable_status(actual) == stable_status(
        expected + f"\nstore: {session._store.db_path}"
    )
    assert _snapshot(prototype) == before_prototype
    assert _snapshot(session) == before_session


@pytest.mark.parametrize("raw_args", ["backup", "doctor", "doctor retention", "map", "future-command"])
def test_different_profile_cold_write_refuses_without_fallback(
    plugin, engines, monkeypatch, tmp_path, raw_args
):
    prototype, session = engines
    before_prototype = _snapshot(prototype)
    before_session = _snapshot(session)
    # Install the profile helper (as in the read test) so fallback preparation
    # would succeed: the refusal must come from classification, proven by
    # zero clones being constructed.
    fake_profiles = types.ModuleType("hermes_cli.profiles")
    fake_profiles.get_profile_dir = lambda name: tmp_path / name
    monkeypatch.setitem(sys.modules, "hermes_cli.profiles", fake_profiles)
    clones = []
    original_clone = prototype.clone_for_agent

    def counting_clone():
        clones.append(1)
        return original_clone()

    monkeypatch.setattr(prototype, "clone_for_agent", counting_clone)
    handler, _ = _handler(plugin, monkeypatch, prototype, {
        "HERMES_SESSION_ID": "fresh-session", "HERMES_SESSION_PROFILE": "session",
    })

    # Writes (and unknown paths, which default to write) stay refused on a
    # cold cross-profile session; classification precedes any fallback, so
    # neither store is touched and no clone is constructed (#2125).
    assert handler(raw_args) == REFUSAL
    assert clones == []
    assert _snapshot(prototype) == before_prototype
    assert _snapshot(session) == before_session


def _install_profile_helper(monkeypatch, tmp_path):
    fake_profiles = types.ModuleType("hermes_cli.profiles")
    fake_profiles.get_profile_dir = lambda name: tmp_path / name
    monkeypatch.setitem(sys.modules, "hermes_cli.profiles", fake_profiles)


def test_different_profile_cold_read_default_path_branch(
    plugin, monkeypatch, tmp_path
):
    # Production default: no explicit database_path anywhere. Selection must
    # resolve to the session profile home's own lcm.db.
    _install_profile_helper(monkeypatch, tmp_path)
    engines = []
    for profile in ("launch", "session"):
        config = LCMConfig(
            embeddings_enabled=True,
            embedding_provider="ollama",
            embedding_model="test-model",
        )
        engines.append(
            LCMEngine(config=config, hermes_home=str(tmp_path / profile))
        )
    try:
        prototype, session = engines
        prototype._ensure_storage()
        session._ensure_storage()
        handler, _ = _handler(plugin, monkeypatch, prototype, {
            "HERMES_SESSION_ID": "fresh-session",
            "HERMES_SESSION_PROFILE": "session",
        })
        expected = command.handle_lcm_command("status", session)
        actual = handler("status")
        assert actual.endswith(f"\nstore: {session._store.db_path}")
        assert stable_status(actual) == stable_status(
            expected + f"\nstore: {session._store.db_path}"
        )
    finally:
        for _engine in engines:
            _engine.shutdown()


def test_different_profile_cold_read_outside_home_refuses_without_opening(
    plugin, engines, monkeypatch, tmp_path
):
    prototype, _session = engines
    prototype._config.database_path = str(tmp_path / "elsewhere" / "shared.db")
    _install_profile_helper(monkeypatch, tmp_path)
    clones = []
    original_clone = prototype.clone_for_agent

    def counting_clone():
        clones.append(1)
        return original_clone()

    monkeypatch.setattr(prototype, "clone_for_agent", counting_clone)
    handler, _ = _handler(plugin, monkeypatch, prototype, {
        "HERMES_SESSION_ID": "fresh-session", "HERMES_SESSION_PROFILE": "session",
    })

    assert handler("status") == REFUSAL
    assert clones == []
    assert not (tmp_path / "elsewhere" / "shared.db").exists()


def test_dispose_transient_engine_marks_clone_closed(plugin, engines):
    prototype, _session = engines
    transient = prototype.clone_for_agent()
    transient._rebind_storage_for_home(str(prototype._hermes_home))
    plugin._dispose_transient_engine(transient)
    assert transient._stable_use_closed is True
    assert transient._storage_ready is False
    assert transient.__dict__.get("_store") is None


def test_cold_read_does_not_initialize_optional_storage(plugin, engines, monkeypatch, tmp_path):
    # Launch profile enables every optional feature; a cold read must not
    # create query-view/assertion/entity/rollup artifacts in the target
    # store under launch policy.
    prototype, session = engines
    prototype._config.query_views_enabled = True
    prototype._config.adaptive_retrieval_enabled = True
    prototype._config.assertions_enabled = True
    prototype._config.entities_enabled = True
    _install_profile_helper(monkeypatch, tmp_path)

    def _tables(db_path):
        with sqlite3.connect(db_path) as conn:
            return {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }

    before = _tables(session._store.db_path)
    handler, _ = _handler(plugin, monkeypatch, prototype, {
        "HERMES_SESSION_ID": "fresh-session", "HERMES_SESSION_PROFILE": "session",
    })
    handler("status")
    after = _tables(session._store.db_path)
    leaked = {
        name
        for name in after - before
        if any(k in name for k in ("query_view", "assertion", "entit", "rollup"))
    }
    assert leaked == set()


def test_cold_bind_failure_preserves_sibling_preparation(
    plugin, engines, monkeypatch, tmp_path
):
    # A transient whose storage bind fails partway (after MessageStore opens)
    # must not discard background preparation queued for live sibling engines
    # on the same database (#2125 follow-up).
    prototype, session = engines
    _install_profile_helper(monkeypatch, tmp_path)
    from hermes_lcm import leaf_prep

    db_path = str(session._store.db_path)
    discards = []
    original_discard = leaf_prep._LEAF_PREP.discard

    def counting_discard(path):
        discards.append(path)
        return original_discard(path)

    monkeypatch.setattr(leaf_prep._LEAF_PREP, "discard", counting_discard)
    generation_before = leaf_prep._LEAF_PREP.generation(db_path)

    # Force a late helper failure inside _bind_storage.
    bind_attempts = []

    def failing_ctor(*_args, **_kwargs):
        bind_attempts.append(1)
        raise RuntimeError("simulated helper failure")

    monkeypatch.setattr(
        engine_module, "LifecycleStateStore", failing_ctor, raising=False
    )
    handler, _ = _handler(plugin, monkeypatch, prototype, {
        "HERMES_SESSION_ID": "fresh-session", "HERMES_SESSION_PROFILE": "session",
    })

    # The bind failure surfaces from lazy helper access during dispatch.
    # Prove the failure actually ran (counter == 1), then assert the
    # sibling preparation generation is untouched and no discard ran.
    with pytest.raises(RuntimeError, match="simulated helper failure"):
        handler("status")
    assert bind_attempts == [1]
    assert leaf_prep._LEAF_PREP.generation(db_path) == generation_before
    assert discards == []


@pytest.mark.parametrize("raw_args", ["status", "embed warmup"])
def test_resolved_engine_profile_mismatch_refuses(plugin, engines, monkeypatch, raw_args):
    prototype, session = engines
    before = [_snapshot(engine) for engine in engines]
    handler, calls = _handler(plugin, monkeypatch, prototype, {
        "HERMES_SESSION_KEY": "shared-lane", "HERMES_SESSION_PROFILE": "launch",
    }, session)

    assert handler(raw_args) == REFUSAL
    assert [_snapshot(engine) for engine in engines] == before
    assert calls == [{"session_id": "", "conversation_id": "shared-lane"}]


@pytest.mark.parametrize("profile_state", ["same", "unset", "import", "helper", "home"])
@pytest.mark.parametrize("context_key", ["HERMES_SESSION_ID", "HERMES_SESSION_KEY"])
@pytest.mark.parametrize("raw_args", ["embed warmup", "rotate apply"])
def test_unresolved_other_bound_session_refuses_write_allows_read(
    plugin, engines, monkeypatch, profile_state, context_key, raw_args,
):
    prototype, _session = engines
    prototype.on_session_start("bound-session")
    context = {context_key: "invoking-session", "HERMES_SESSION_PROFILE": "launch"}
    if profile_state == "unset":
        context.pop("HERMES_SESSION_PROFILE")
    elif profile_state == "import":
        monkeypatch.setitem(sys.modules, "hermes_constants", None)
    elif profile_state == "helper":
        def broken(_home):
            raise RuntimeError("profile lookup unavailable")
        monkeypatch.setattr(sys.modules["hermes_constants"], "profile_name_for_home", broken)
    elif profile_state == "home":
        monkeypatch.setattr(prototype, "_hermes_home", "")
    expected = command.handle_lcm_command("status", prototype)
    if profile_state != "same":
        expected += f"\nstore: {prototype._config.database_path}"
    before = _snapshot(prototype)
    handler, _ = _handler(plugin, monkeypatch, prototype, context)

    assert handler(raw_args) == OWNERSHIP_REFUSAL
    # Session start creates the shadow ingest ledger (#2055), so a checkpoint between reads grows the file.
    assert stable_status(handler("status")) == stable_status(expected)
    assert prototype._session_id == "bound-session"
    assert _snapshot(prototype) == before


@pytest.mark.parametrize("profile_known", [True, False])
def test_unresolved_matching_bound_session_allows_write(
    plugin, engines, monkeypatch, profile_known,
):
    prototype, session = engines
    prototype.on_session_start("invoking-session")
    context = {"HERMES_SESSION_ID": "invoking-session"}
    if profile_known:
        context["HERMES_SESSION_PROFILE"] = "launch"
    expected = command.handle_lcm_command("embed warmup", session)
    if not profile_known:
        expected = OWNERSHIP_REFUSAL
    before = _snapshot(prototype)
    handler, _ = _handler(plugin, monkeypatch, prototype, context)

    assert handler("embed warmup") == expected
    if profile_known:
        assert _snapshot(prototype)["lcm_embedding_profile"] == 2
    else:
        assert _snapshot(prototype) == before


def test_session_profile_unset_write_is_refused(plugin, engines, monkeypatch):
    prototype, _session = engines
    before = _snapshot(prototype)
    handler, _ = _handler(plugin, monkeypatch, prototype, {"HERMES_SESSION_ID": "fresh"})

    assert handler("embed warmup") == OWNERSHIP_REFUSAL
    assert _snapshot(prototype) == before


@pytest.mark.parametrize("failure", ["import", "helper", "home"])
def test_host_profile_helper_failure_is_unknown(plugin, engines, monkeypatch, failure):
    prototype, _session = engines
    before = _snapshot(prototype)
    if failure == "import":
        monkeypatch.setitem(sys.modules, "hermes_constants", None)
    elif failure == "helper":
        def broken(_home):
            raise RuntimeError("profile lookup unavailable")
        monkeypatch.setattr(sys.modules["hermes_constants"], "profile_name_for_home", broken)
    else:
        monkeypatch.setattr(prototype, "_hermes_home", "")
    handler, _ = _handler(plugin, monkeypatch, prototype, {
        "HERMES_SESSION_ID": "fresh", "HERMES_SESSION_PROFILE": "session",
    })

    assert handler("embed warmup") == OWNERSHIP_REFUSAL
    assert _snapshot(prototype) == before


@pytest.mark.parametrize("resident", [False, True])
def test_unbound_same_profile_write_requires_no_resident_engine(
    plugin, engines, monkeypatch, resident,
):
    prototype, session = engines
    if resident:
        session.on_session_start("resident-session")
    assert engine_registry.has_resident_lcm_engine() is resident
    before = _snapshot(prototype)
    handler, _ = _handler(plugin, monkeypatch, prototype, {
        "HERMES_SESSION_ID": "fresh", "HERMES_SESSION_PROFILE": "launch",
    })

    result = handler("embed warmup")

    if resident:
        assert result == OWNERSHIP_REFUSAL
        assert _snapshot(prototype) == before
    else:
        assert "status: ready" in result
        assert _snapshot(prototype)["lcm_embedding_profile"] == 2


@pytest.mark.parametrize("resident", [False, True])
@pytest.mark.parametrize("matching", [False, True])
def test_key_only_context_checks_bound_conversation(
    plugin, engines, monkeypatch, resident, matching,
):
    prototype, _session = engines
    prototype.on_session_start(
        "bound-session", conversation_id="invoking-key" if matching else "other-key",
    )
    # A conversation binding alone is still bound, never a cold prototype.
    monkeypatch.setattr(prototype, "_session_id", "")
    if not resident:
        engine_registry._ACTIVE_ENGINES_BY_SESSION_ID.clear()
        engine_registry._ACTIVE_ENGINES_BY_CONVERSATION_ID.clear()
    assert engine_registry.has_resident_lcm_engine() is resident
    before = _snapshot(prototype)
    handler, calls = _handler(plugin, monkeypatch, prototype, {
        "HERMES_SESSION_KEY": "invoking-key", "HERMES_SESSION_PROFILE": "launch",
    })

    result = handler("embed warmup")

    if matching:
        assert "status: ready" in result
        assert _snapshot(prototype)["lcm_embedding_profile"] == 2
    else:
        assert result == OWNERSHIP_REFUSAL
        assert _snapshot(prototype) == before
    assert calls == [{"session_id": "", "conversation_id": "invoking-key"}]


@pytest.mark.parametrize("unknown_profile", ["session", "engine", "both"])
@pytest.mark.parametrize("context_key", ["HERMES_SESSION_ID", "HERMES_SESSION_KEY"])
@pytest.mark.parametrize("matching", [False, True])
def test_resolved_unknown_profiles_require_invoker_binding(
    plugin, engines, monkeypatch, unknown_profile, context_key, matching,
):
    prototype, _session = engines
    bound_id = "invoker" if matching else "elsewhere"
    prototype.on_session_start(bound_id, conversation_id=bound_id)
    context = {context_key: "invoker"}
    if unknown_profile == "engine":
        context["HERMES_SESSION_PROFILE"] = "launch"
    if unknown_profile in {"engine", "both"}:
        monkeypatch.setattr(prototype, "_hermes_home", "")
    before = _snapshot(prototype)
    handler, _ = _handler(plugin, monkeypatch, prototype, context, prototype)

    result = handler("embed warmup")

    if matching:
        assert "status: ready" in result
        assert _snapshot(prototype)["lcm_embedding_profile"] == 2
    else:
        assert result == OWNERSHIP_REFUSAL
        assert _snapshot(prototype) == before


@pytest.mark.parametrize("config_path", ["", "not-the-opened.db"])
def test_store_line_names_opened_database(plugin, engines, monkeypatch, config_path):
    prototype, _session = engines
    monkeypatch.setattr(prototype._config, "database_path", config_path)
    expected = command.handle_lcm_command("status", prototype)
    handler, _ = _handler(plugin, monkeypatch, prototype, {"HERMES_SESSION_KEY": "fresh"})

    assert stable_status(handler("status")) == stable_status(expected + f"\nstore: {prototype._store.db_path}")


def test_engine_profile_seam_uses_captured_home(plugin, engines, monkeypatch):
    prototype, _session = engines
    seen = []
    def profile_for_home(home):
        seen.append(home)
        return "launch"
    monkeypatch.setattr(sys.modules["hermes_constants"], "profile_name_for_home", profile_for_home)
    assert plugin._command_engine_profile(prototype) == "launch"
    assert seen == [prototype._hermes_home]


def test_plugin_import_does_not_require_host(monkeypatch):
    monkeypatch.setitem(sys.modules, "hermes_constants", None)
    path = Path(__file__).resolve().parents[1] / "__init__.py"
    spec = importlib.util.spec_from_file_location("issue_852_no_host_plugin", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert callable(module._command_engine_profile)


@pytest.mark.parametrize("raw_args", ["embed warmup", "rotate apply"])
def test_unresolved_write_refused_when_only_conversation_matches(plugin, engines, monkeypatch, raw_args):
    prototype, _session = engines
    prototype.on_session_start("session-B", conversation_id="lane-C")
    before = _snapshot(prototype)
    handler, _ = _handler(plugin, monkeypatch, prototype, {
        "HERMES_SESSION_ID": "session-A", "HERMES_SESSION_KEY": "lane-C",
        "HERMES_SESSION_PROFILE": "launch",
    })
    assert handler(raw_args) == OWNERSHIP_REFUSAL
    assert _snapshot(prototype) == before
    assert handler("status") != OWNERSHIP_REFUSAL


def test_unresolved_write_allowed_when_session_matches(plugin, engines, monkeypatch):
    prototype, _session = engines
    prototype.on_session_start("session-B", conversation_id="lane-C")
    handler, _ = _handler(plugin, monkeypatch, prototype, {
        "HERMES_SESSION_ID": "session-B", "HERMES_SESSION_KEY": "lane-C",
        "HERMES_SESSION_PROFILE": "launch",
    })
    assert "status: ready" in handler("embed warmup")
