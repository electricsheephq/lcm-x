"""The summary route decides whether an idle call could hold up the next question."""

import sys
from types import SimpleNamespace

import pytest

from hermes_lcm.config import LCMConfig

CLOUD = {"provider": "openai-codex"}
LOCAL = {"provider": "custom", "base_url": "http://127.0.0.1:8000/v1"}
NAMED = {"desk": LOCAL, "remote": {"base_url": "https://api.example.org/v1"}}


@pytest.mark.parametrize("main,aux,settings,leaf,merge,size", [
    (CLOUD, {}, {}, True, True, 40_000),
    (LOCAL, {}, {}, False, False, 24_000),
    (CLOUD, {"base_url": "http://10.2.3.4"}, {}, False, False, 24_000),
    (CLOUD, {"max_concurrency": 1}, {}, False, False, 24_000),
    (LOCAL, {}, {"BACKGROUND_LEAF_PREP_ENABLED": "true"}, True, True, 40_000),
    (CLOUD, {}, {"BACKGROUND_LEAF_PREP_ENABLED": "false"}, False, False, 24_000),
    (CLOUD, {}, {"BACKGROUND_MERGE_PREP_ENABLED": "false"}, True, False, 24_000),
    (CLOUD, {}, {"SUMMARY_MODEL": "custom:desk/small"}, False, False, 24_000),
    (LOCAL, {}, {"SUMMARY_MODEL": "remote/small"}, True, True, 40_000),
    (CLOUD, {}, {"SUMMARY_FALLBACK_MODELS": "openai-codex/fast,desk/small"}, False, False, 24_000),
    ({}, {}, {}, False, False, 24_000),
    (LOCAL, {"provider": "remote"}, {"LEAF_CHUNK_TOKENS": "18000"}, True, True, 18_000),
], ids=["cloud", "loopback", "lan", "one-slot", "opt-in", "opt-out", "leaves", "own-local", "own-cloud",
        "fallback", "unknown", "task-cloud"])
def test_summary_route_defaults(tmp_path, monkeypatch, main, aux, settings, leaf, merge, size):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("hermes_lcm.config._load_hermes_config_yaml", lambda *args: {
        "model": main, "auxiliary": {"compression": aux}, "providers": NAMED,
    })
    for key, value in settings.items():
        monkeypatch.setenv("LCM_" + key, value)
    cfg = LCMConfig.from_env()
    assert (cfg.background_leaf_prep_enabled, cfg.background_merge_prep_enabled) == (leaf, merge)
    assert cfg.leaf_chunk_tokens == size
    assert cfg.depth_target_ratio == (0.6 if leaf and merge else 0)
    assert cfg.background_leaf_prep_max_calls == (12 if leaf else 8)


@pytest.mark.parametrize("endpoint", [
    "http://localhost:8000", "127.1.2.3", "http://[::1]:11434", "https://[::ffff:10.1.2.3]",
    "127.1", "0177.0.0.1", "2130706433", "0x7f000001", "0x7f.1",
    "10.0.0.1", "172.16.0.1", "172.31.255.254", "192.168.10.1", "[fc00::1]", "[fd12::2]",
    "169.254.1.2", "http://[fe80::a%25en0]", "https://Office.LOCAL.:9000/v1", "worker:8080",
    "host.docker.internal", "host.containers.internal", "host.lima.internal", "gpu.internal",
    "http://gpu.lan:8000", "gpu.home.arpa", "https://gpu.tailnet.ts.net/v1",
    "unix:///run/model.sock", "/run/model.sock", "http+unix://%2Frun%2Fmodel.sock",
])
def test_local_summary_addresses_never_require_a_lookup(endpoint, monkeypatch):
    from hermes_lcm.config import _address_hold, _LOCAL_ROUTE

    monkeypatch.setattr("socket.getaddrinfo", lambda *a, **k: pytest.fail("unexpected DNS"))
    assert _address_hold(endpoint) == _LOCAL_ROUTE


@pytest.mark.parametrize("endpoint", ["https://model.example.org/v1", "172.15.255.255", "172.32.0.1", "[2606:4700::1]"])
def test_known_public_endpoints_allow_preparation(endpoint):
    from hermes_lcm.config import _address_hold

    assert not _address_hold(endpoint)


def test_one_slot_keeps_explicit_values(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("auxiliary:\n  compression:\n    max_concurrency: 1\n")
    for key, value in {
        "LEAF_CHUNK_TOKENS": "20000", "BACKGROUND_LEAF_PREP_MAX_CALLS": "5", "DEPTH_TARGET_RATIO": "0.55",
        "BACKGROUND_MERGE_PREP_ENABLED": "false",
    }.items():
        monkeypatch.setenv("LCM_" + key, value)
    cfg = LCMConfig.from_env()
    assert not cfg.background_leaf_prep_enabled and not cfg.background_merge_prep_enabled
    assert (cfg.leaf_chunk_tokens, cfg.background_leaf_prep_max_calls, cfg.depth_target_ratio) == (20_000, 5, 0.55)


@pytest.mark.parametrize("profile", [
    {"model": CLOUD, "auxiliary": {"compression": {"fallback_chain": [LOCAL]}}},
    {"model": CLOUD, "fallback_providers": [LOCAL]},
    {"model": CLOUD, "fallback_model": LOCAL},
    {"model": LOCAL, "auxiliary": {"compression": {"provider": "auto", "base_url": "https://cloud.example.org"}}},
    {"model": {"provider": "custom:lab"}, "providers": {"lab": {"api": "http://lab.local"}}},
    {"model": {"provider": "old-lab"}, "custom_providers": [{"name": "Old Lab", "base_url": "http://desk"}]},
    {"model": {"provider": "custom", "base_url": "https://[broken"}},
])
def test_inherited_or_unresolved_endpoint_stays_foreground(profile, monkeypatch):
    monkeypatch.setattr("hermes_lcm.config._load_hermes_config_yaml", lambda: profile)
    assert not LCMConfig.from_env().background_leaf_prep_enabled


@pytest.mark.parametrize("provider,prefix", [
    ("deepseek", "DEEPSEEK"), ("gemini", "GEMINI"), ("anthropic", "ANTHROPIC"), ("xai", "XAI"),
    ("kimi-coding", "KIMI"), ("minimax", "MINIMAX"), ("zai", "GLM"), ("openai-api", "OPENAI"),
    ("openrouter", "OPENROUTER"), ("nous", "NOUS_INFERENCE"),
])
@pytest.mark.parametrize("address,enabled", [
    ("http://localhost:8000", False), ("https://api.example.org/v1", True), (None, True), ("", True),
], ids=["local", "public", "unset", "empty"])
def test_hosted_provider_follows_its_redirect(monkeypatch, provider, prefix, address, enabled):
    monkeypatch.setattr("hermes_lcm.config._load_hermes_config_yaml", lambda: {"model": {"provider": provider}})
    if address is None:
        monkeypatch.delenv(prefix + "_BASE_URL", raising=False)
    else:
        monkeypatch.setenv(prefix + "_BASE_URL", address)
    cfg = LCMConfig.from_env()
    assert cfg.background_leaf_prep_enabled is enabled
    assert cfg.background_merge_prep_enabled is enabled


@pytest.mark.parametrize("field", ["provider", "base_url"])
def test_non_text_runtime_route_is_unknown(monkeypatch, field):
    import sys
    from types import SimpleNamespace

    route = {"provider": "deepseek", "base_url": "", field: b"bad.value"}
    monkeypatch.setitem(sys.modules, "agent.auxiliary_client", SimpleNamespace(_runtime_main_value=route.get))
    cfg = LCMConfig.from_env()
    assert not cfg.background_leaf_prep_enabled
    assert "unknown" in cfg._preparation_off_reason


def test_local_runtime_overrides_cloud_profile(monkeypatch):
    import sys
    from types import SimpleNamespace

    monkeypatch.setattr("hermes_lcm.config._load_hermes_config_yaml", lambda: {"model": CLOUD})
    monkeypatch.setitem(sys.modules, "agent.auxiliary_client", SimpleNamespace(_runtime_main_value=LOCAL.__getitem__))
    assert not LCMConfig.from_env().background_leaf_prep_enabled


@pytest.mark.parametrize("provider,reason", [
    (LOCAL, "runs on this computer"), ({}, "address is unknown"), (CLOUD, ""),
    ({"provider": "deepseek"}, "runs on this computer"),
])
def test_status_explains_only_an_automatic_hold(tmp_path, monkeypatch, provider, reason):
    from hermes_lcm.command import handle_lcm_command
    from hermes_lcm.engine import LCMEngine

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "http://localhost:8000")
    monkeypatch.setattr("hermes_lcm.config._load_hermes_config_yaml", lambda *args: {"model": provider})
    cfg = LCMConfig.from_env()
    cfg.database_path = str(tmp_path / "lcm.db")
    engine = LCMEngine(config=cfg, hermes_home=str(tmp_path))
    try:
        engine.on_session_start("S", context_length=128_000)
        lines = [line for line in handle_lcm_command("status", engine).splitlines() if "Background preparation" in line]
        assert len(lines) == int(bool(reason))
        if reason:
            assert reason in lines[0] and "LCM_BACKGROUND_LEAF_PREP_ENABLED=true" in lines[0]
            assert "restart Hermes" in lines[0]
    finally:
        engine.shutdown()


@pytest.mark.parametrize("start_local,opt_in", [(False, False), (True, False), (False, True)])
def test_model_change_rechecks_the_inherited_route(tmp_path, monkeypatch, start_local, opt_in):
    from hermes_lcm import leaf_prep
    from hermes_lcm.engine import LCMEngine

    monkeypatch.setattr("hermes_lcm.config._load_hermes_config_yaml",
                        lambda *a: {"model": LOCAL if start_local else CLOUD})
    if opt_in:
        monkeypatch.setenv("LCM_BACKGROUND_LEAF_PREP_ENABLED", "true")
    cfg = LCMConfig.from_env()
    cfg.database_path = str(tmp_path / "lcm.db")
    engine = LCMEngine(config=cfg, hermes_home=str(tmp_path))
    queued = []
    monkeypatch.setattr(leaf_prep, "enqueue_after_turn", lambda *args: queued.append(engine.provider))
    try:
        engine.on_session_start("S", context_length=200_000)
        for route in (LOCAL, CLOUD):
            engine.update_model("chat", 200_000, **route)
            engine._prepare_leaves_after_turn([])
        assert queued == (["custom", "openai-codex"] if opt_in else ["openai-codex"])
        assert cfg.background_merge_prep_enabled and cfg.leaf_chunk_tokens == 40_000
    finally:
        engine.shutdown()


@pytest.mark.parametrize("values", [(True, 1000, .4, 3), (False, 24_000, 0.0, 8), (True, 40_000, .60, 12)])
def test_a_model_change_leaves_values_that_a_program_built_in(monkeypatch, values):
    monkeypatch.setattr("hermes_lcm.config._load_hermes_config_yaml", lambda *a: {"model": CLOUD})
    names = "background_merge_prep_enabled", "leaf_chunk_tokens", "depth_target_ratio", "background_leaf_prep_max_calls"
    cfg = LCMConfig(**dict(zip(names, values)))
    for route in (LOCAL, CLOUD):
        cfg.update_preparation_route(route.get("provider", ""), route.get("base_url", ""))
        assert tuple(getattr(cfg, name) for name in names) == values


@pytest.mark.parametrize("registry, name, main, entry, on", [
    # Hermes knows these two: "anthropic/model" is the name of a model, and the main model gets it.
    (("anthropic",), "anthropic", LOCAL, "https://api.example.org/v1", False),
    (("minimax-oauth",), "minimax-oauth", LOCAL, "https://api.example.org/v1", False),
    # It has no "mistral" of its own: the entry of that name gets it.
    (("anthropic",), "mistral", CLOUD, "http://127.0.0.1:8000/v1", False),
    (("anthropic",), "mistral", LOCAL, "https://api.example.org/v1", True),
    # Without the registry such a name can mean either, so both must be hosted.
    (None, "anthropic", LOCAL, "https://api.example.org/v1", False),
    (None, "mistral", CLOUD, "http://127.0.0.1:8000/v1", False),
    (None, "mistral", CLOUD, "https://api.example.org/v1", True),
])
def test_a_name_in_front_of_the_model_is_read_as_the_summary_call_reads_it(monkeypatch, registry, name, main, entry, on):
    if registry is None:
        monkeypatch.delitem(sys.modules, "hermes_cli.auth", raising=False)
    else:
        monkeypatch.setitem(sys.modules, "hermes_cli.auth", SimpleNamespace(PROVIDER_REGISTRY=dict.fromkeys(registry)))
    monkeypatch.setattr("hermes_lcm.config._load_hermes_config_yaml",
                        lambda *a: {"model": main, "providers": {name: {"base_url": entry}}})
    monkeypatch.setenv("LCM_SUMMARY_MODEL", name + "/model-a")
    assert LCMConfig.from_env().background_leaf_prep_enabled == on


def test_a_model_change_does_not_open_the_database(tmp_path, monkeypatch):
    # Hermes doesn't catch an error of update_model: a database that can't be opened would keep the agent from starting.
    from hermes_lcm.engine import LCMEngine

    monkeypatch.setattr("hermes_lcm.config._load_hermes_config_yaml", lambda *a: {"model": LOCAL})
    cfg = LCMConfig.from_env()
    cfg.database_path = str(tmp_path / "lcm.db")
    agent = LCMEngine(config=cfg, hermes_home=str(tmp_path)).clone_for_agent()
    try:
        assert "_store" not in agent.__dict__
        agent.update_model("m", 200_000, **LOCAL)
        assert "_store" not in agent.__dict__
    finally:
        agent.shutdown()


def test_a_chat_that_goes_local_leaves_the_files_of_the_others(tmp_path, monkeypatch):
    from hermes_lcm import leaf_prep, prep_file
    from hermes_lcm.engine import LCMEngine

    monkeypatch.setattr("hermes_lcm.config._load_hermes_config_yaml", lambda *a: {"model": CLOUD})
    cfg = LCMConfig.from_env()
    cfg.database_path = str(tmp_path / "lcm.db")
    engine = LCMEngine(config=cfg, hermes_home=str(tmp_path))
    try:
        engine.on_session_start("S", conversation_id="here", context_length=200_000)
        folder = prep_file.folder(cfg.database_path)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "another-chat.json").write_text("{}")
        key = str(engine._store.db_path), "here"
        leaf_prep._LEAF_PREP._jobs[key] = SimpleNamespace(owner=None, again_at=float("inf"))
        engine.update_model("m", 200_000, **LOCAL)
        assert key not in leaf_prep._LEAF_PREP._jobs
        assert leaf_prep.restore(engine) and (folder / "another-chat.json").exists()
    finally:
        engine.shutdown()
