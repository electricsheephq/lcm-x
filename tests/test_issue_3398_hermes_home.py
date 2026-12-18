"""#3398: runtime sites must resolve Hermes home via the host helper before env/~/.hermes."""

import sys
import types
from pathlib import Path

import pytest

if sys.platform == "win32" and "fcntl" not in sys.modules:
    sys.modules["fcntl"] = types.ModuleType("fcntl")


def _install_fake_host(monkeypatch, host_home: Path) -> None:
    hermes_cli = types.ModuleType("hermes_cli")
    hermes_cfg = types.ModuleType("hermes_cli.config")
    hermes_cfg.get_hermes_home = lambda: str(host_home)
    hermes_cli.config = hermes_cfg
    monkeypatch.setitem(sys.modules, "hermes_cli", hermes_cli)
    monkeypatch.setitem(sys.modules, "hermes_cli.config", hermes_cfg)


def test_resolve_hermes_home_prefers_host_over_literal(monkeypatch, tmp_path):
    from hermes_lcm import config

    host_home = tmp_path / "AppData" / "Local" / "Hermes"
    host_home.mkdir(parents=True)
    monkeypatch.delenv("HERMES_HOME", raising=False)
    _install_fake_host(monkeypatch, host_home)

    assert config.resolve_hermes_home() == host_home
    assert config._hermes_config_path() == host_home / "config.yaml"


def test_claude_code_store_admit_uses_host_home(monkeypatch, tmp_path):
    from hermes_lcm import claude_code_store

    host_home = tmp_path / "LocalHermes"
    host_home.mkdir(parents=True)
    monkeypatch.delenv("HERMES_HOME", raising=False)
    _install_fake_host(monkeypatch, host_home)

    inside = host_home / "cc-store"
    inside.mkdir()
    with pytest.raises(claude_code_store.AdmissionError):
        claude_code_store.admit(inside)


def test_companion_enable_command_uses_host_home_and_platform_syntax(monkeypatch, tmp_path):
    from hermes_lcm import config

    host_home = tmp_path / "LocalHermes"
    host_home.mkdir(parents=True)
    monkeypatch.delenv("HERMES_HOME", raising=False)
    monkeypatch.delenv("HERMES_PROFILE", raising=False)
    _install_fake_host(monkeypatch, host_home)

    class _OsProxy:
        def __init__(self, real_os, name):
            self._real_os = real_os
            self.name = name

        def __getattr__(self, item):
            return getattr(self._real_os, item)

    real_os = config.os
    monkeypatch.setattr(config, "os", _OsProxy(real_os, "nt"))
    cmd_win = config.companion_enable_command()
    assert cmd_win.startswith("$env:HERMES_HOME='")
    assert str(host_home) in cmd_win
    assert "plugins enable hermes-lcm-x-local-embeddings" in cmd_win

    monkeypatch.setattr(config, "os", _OsProxy(real_os, "posix"))
    cmd_posix = config.companion_enable_command()
    assert cmd_posix.startswith("HERMES_HOME=")
    assert str(host_home) in cmd_posix


def test_recorder_hermes_home_uses_host_home(monkeypatch, tmp_path):
    from hermes_lcm import recorder

    host_home = tmp_path / "LocalHermes"
    host_home.mkdir(parents=True)
    monkeypatch.delenv("HERMES_HOME", raising=False)
    _install_fake_host(monkeypatch, host_home)

    dummy_engine = types.SimpleNamespace()
    assert recorder._hermes_home(dummy_engine) == host_home.resolve()


def test_cloud_restore_safe_path_uses_host_home(monkeypatch, tmp_path):
    from hermes_lcm import cloud_copy, cloud_restore

    host_home = tmp_path / "LocalHermes"
    host_home.mkdir(parents=True)
    monkeypatch.delenv("HERMES_HOME", raising=False)
    _install_fake_host(monkeypatch, host_home)

    with pytest.raises(cloud_copy.Refused) as exc:
        cloud_restore._safe_path(host_home / "restore")
    assert exc.value.args[0] == "restore_target_is_home"

    with pytest.raises(cloud_copy.Refused) as exc_cache:
        cloud_restore._safe_path(tmp_path, cache=True)
    assert exc_cache.value.args[0] == "restore_target_is_home"

    custom_home = tmp_path / "ExplicitHostHome"
    custom_home.mkdir()
    with pytest.raises(cloud_copy.Refused) as exc_explicit:
        cloud_restore._safe_path(custom_home / "restore", hermes_home=custom_home)
    assert exc_explicit.value.args[0] == "restore_target_is_home"


def test_cloud_restore_safe_path_refuses_all_candidate_homes_in_profile_layout(monkeypatch, tmp_path):
    from hermes_lcm import cloud_copy, cloud_restore

    root_home = tmp_path / ".hermes"
    profile_home = tmp_path / "profile-a"
    sibling_profile = tmp_path / "profile-b"
    for home in (root_home, profile_home, sibling_profile):
        home.mkdir(parents=True)

    monkeypatch.delenv("HERMES_HOME", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    _install_fake_host(monkeypatch, profile_home)

    for home in (root_home, profile_home, sibling_profile):
        with pytest.raises(cloud_copy.Refused) as exc:
            cloud_restore._safe_path(home / "restore", hermes_home=sibling_profile)
        assert exc.value.args[0] == "restore_target_is_home"

        with pytest.raises(cloud_copy.Refused) as exc_cache:
            cloud_restore._safe_path(home / "cache", cache=True, hermes_home=sibling_profile)
        assert exc_cache.value.args[0] == "restore_target_is_home"

    outside = tmp_path / "outside-restore"
    assert cloud_restore._safe_path(outside, hermes_home=sibling_profile) == outside.resolve()


def test_cloud_restore_safe_path_mistyped_hermes_home_still_refuses_real_home(monkeypatch, tmp_path):
    from hermes_lcm import cloud_copy, cloud_restore

    real_home = tmp_path / "RealHermesHome"
    real_home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(real_home))
    mistyped_home = tmp_path / "nonexistent-home"

    with pytest.raises(cloud_copy.Refused) as exc:
        cloud_restore._safe_path(real_home / "restore", hermes_home=mistyped_home)
    assert exc.value.args[0] == "restore_target_is_home"

    with pytest.raises(cloud_copy.Refused) as exc_cache:
        cloud_restore._safe_path(real_home / "cache", cache=True, hermes_home=mistyped_home)
    assert exc_cache.value.args[0] == "restore_target_is_home"
