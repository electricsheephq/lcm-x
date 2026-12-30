"""Calendar and switch contracts for new summaries. No live model or existing store."""

from datetime import datetime, timezone

from hermes_lcm import rollup_periods, summary_stamps
from hermes_lcm.config import LCMConfig
from tests.harness import engine_context

SWITCHES = ("summary_input_stamps", "recall_summary_event_time")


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


def test_shared_store_keeps_its_summary_zone_across_homes(tmp_path, monkeypatch):
    zone = "Asia/Bangkok"
    monkeypatch.setattr(rollup_periods, "host_zone", lambda config: (zone, rollup_periods.SET_ZONE_SOURCES[1]))
    with engine_context(tmp_path, window=64000, allow_shared_database=True) as engine:
        engine._ensure_storage()
        assert engine._config._summary_day_zone == zone
        assert engine._rebind_storage_for_home(str(tmp_path / "other"))
        assert summary_stamps.summary_zone_name(engine._config) == zone
        engine._config.database_path = ""
        zone = "America/Los_Angeles"
        assert engine._rebind_storage_for_home(str(tmp_path / "separate"))
        assert summary_stamps.summary_zone_name(engine._config) == zone


def test_full_leaf_adds_labels_only_within_both_limits():
    config = LCMConfig()
    fit = summary_stamps.leaf_labels_fit
    for budget in (24_000, 40_000):
        assert fit(config, [budget, budget // 2], int, budget, 80_000)
        assert not fit(config, [budget, budget // 2 + 1], int, budget, 80_000)
    cap = summary_stamps.stamped_leaf_transcript_cap(config, 51_200)
    assert fit(config, [cap], int, 40_000, 51_200)
    assert not fit(config, [cap + 1], int, 40_000, 51_200)


def test_labels_respect_small_windows_and_a_smaller_known_model_limit():
    assert summary_stamps.leaf_label_cap(32_000) == 12_800
    assert summary_stamps.leaf_label_cap(128_000, 28_000) == 28_000
    assert summary_stamps.leaf_label_cap(64_000, 40_000) == 25_600
    assert summary_stamps.leaf_label_cap(0, 28_000) == 28_000


def test_only_version_four_defaults_to_labels(monkeypatch):
    for version in (1, 2, 3, 4, 5):
        monkeypatch.setenv("LCM_SUMMARY_PROMPT_VERSION", str(version))
        monkeypatch.delenv("LCM_SUMMARY_INPUT_STAMPS", raising=False)
        assert LCMConfig.from_env().summary_input_stamps is (version == 4)
        assert LCMConfig(summary_prompt_version=version).summary_input_stamps is (version == 4)
        monkeypatch.setenv("LCM_SUMMARY_INPUT_STAMPS", "true")
        assert LCMConfig.from_env().summary_input_stamps


def test_merge_never_dates_a_source_by_the_current_clock():
    from hermes_lcm import escalation

    context = summary_stamps.summary_policy_context(LCMConfig(), merge=True)
    for build in (escalation._build_l1_prompt, escalation._build_l2_prompt):
        prompt = build("Paid yesterday.\n---\nCalled on 2026-05-04.", 500, depth=1,
                       prompt_version=4, policy_context=context, parts=2)
        assert "date unknown" in prompt and "never invent a date" in prompt.lower()
        assert "Now:" not in prompt
