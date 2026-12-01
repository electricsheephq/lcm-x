"""Retention archive configuration: off by default, parsed from the environment, range-warned."""

from __future__ import annotations

from hermes_lcm.config import LCMConfig


def test_retention_archive_defaults_are_off():
    defaults = LCMConfig()
    assert defaults.retention_archive_enabled is False
    assert defaults.retention_archive_days == 30


def test_retention_archive_env_pair_parses(monkeypatch):
    monkeypatch.setenv("LCM_RETENTION_ARCHIVE_ENABLED", "true")
    monkeypatch.setenv("LCM_RETENTION_ARCHIVE_DAYS", "45")
    config = LCMConfig.from_env()
    assert config.retention_archive_enabled is True
    assert config.retention_archive_days == 45


def test_zero_days_warns_and_keeps_the_value(monkeypatch):
    monkeypatch.setenv("LCM_RETENTION_ARCHIVE_DAYS", "0")
    config = LCMConfig.from_env()
    assert config.retention_archive_days == 0
    assert any("LCM_RETENTION_ARCHIVE_DAYS" in warning for warning in config.config_source_warnings)
