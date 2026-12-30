"""Calendar and switch contracts for new summaries. No live model or existing store."""

from datetime import datetime, timezone

from hermes_lcm import rollup_periods, summary_stamps
from hermes_lcm.config import LCMConfig
from tests.harness import engine_context

SWITCHES = ("summary_input_stamps", "summary_citation_dates", "recall_summary_event_time")


def test_date_defaults_and_each_opt_out(monkeypatch):
    for config in (LCMConfig(), LCMConfig.from_env()):
        assert config.summary_prompt_version == 4
        assert all(getattr(config, key) for key in SWITCHES)
        assert not config.summary_coverage_line_legacy and not config.summary_coverage_line
    for key in SWITCHES:
        with monkeypatch.context() as patch:
            patch.setenv("LCM_" + key.upper(), "false")
            config = LCMConfig.from_env()
            assert [name for name in SWITCHES if not getattr(config, name)] == [key]


def test_stamps_follow_the_store_across_summer_and_a_move(tmp_path, monkeypatch):
    winter = datetime(2026, 1, 1, 6, tzinfo=timezone.utc)
    summer = datetime(2026, 7, 1, 6, tzinfo=timezone.utc)
    for zone, offsets in [("America/Los_Angeles", ("-08:00", "-07:00")), ("Asia/Bangkok", ("+07:00", "+07:00"))]:
        monkeypatch.setattr(rollup_periods, "_opened_stores", {})
        monkeypatch.setattr(rollup_periods, "host_zone", lambda config: (zone, rollup_periods.SET_ZONE_SOURCES[1]))
        with engine_context(tmp_path, window=64000, summary_input_stamps=True) as engine:
            engine._ensure_storage()
            assert engine.tool_calendar().name == zone
            for day, offset in zip((winter, summer), offsets):
                monkeypatch.setattr(summary_stamps, "_summary_now", lambda: day)
                assert f"({zone}, UTC{offset})" in summary_stamps.summary_policy_context(engine._config, merge=False)
