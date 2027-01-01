"""Default compaction gates use the issue-2863 loop and a real LCM engine."""

import hashlib
import json

import pytest

from hermes_lcm import compaction, survival_fit
from hermes_lcm.config import ENV_FIELD_SPECS, LCMConfig
from hermes_lcm.engine import LCMEngine

from tests import test_issue_2863_host_contract as model
from tests.old_form import without_spans

issue_2863_engine = model.engine

WINDOW = 1_000_000


def test_off_matches_base_host_gate_and_request_trace(issue_2863_engine, monkeypatch):
    engine = issue_2863_engine
    assert engine.should_compress(engine.threshold_tokens)
    # The trace includes every provider count and rough preflight estimate. Keep the old prices for both.
    provider, rough = model.real_msg_tokens, model.host_rough
    monkeypatch.setattr(model, "real_msg_tokens", lambda row: provider(without_spans([row])[0]))
    monkeypatch.setattr(model, "host_rough", lambda rows: rough(without_spans(rows)))
    host = model.Host(engine, model.R2_STEPS, model.ModelClock(monkeypatch))
    host.run(start_pressure=1)
    requests = [(r["req"], r["provider"], r["newest_stub"] is not None) for r in host.requests]
    replay = json.dumps([host.gates, requests, host.verdicts], sort_keys=True)
    assert hashlib.sha256(replay.encode()).hexdigest() == (
        "0ad7cec318d9358a25f68b9812bc6511e4c959070c54c2a237a31c4f61eba4e7"
    )


@pytest.fixture
def make_engine(tmp_path, monkeypatch):
    model.force_char_estimate(monkeypatch)
    monkeypatch.setattr(compaction, "_host_has_post_tool_reanchor", lambda: True)
    monkeypatch.setattr(survival_fit, "_host_estimate", lambda messages: None)
    engines = []

    def create(*, window=WINDOW, **options):
        root = tmp_path / str(len(engines))
        root.mkdir()
        config = LCMConfig(
            database_path=str(root / "lcm.db"), context_threshold=0.5,
            **options,
        )
        eng = LCMEngine(config=config, hermes_home=str(root))
        engines.append(eng)
        eng.on_session_start("session", platform="cli", context_length=window)
        eng.update_model("probe-model", window, provider="custom")
        monkeypatch.setattr(eng, "_summarize_leaf_chunk_with_rescue", model.stub_summarizer)
        assert eng.threshold_tokens == min(window // 2, options.get("max_assembly_tokens", window))
        return eng

    yield create
    for eng in engines:
        eng.shutdown()


def history():
    return [
        {"role": role, "content": (f"Durable turn {i} {role} details. " * 500).strip()}
        for i in range(6)
        for role in ("user", "assistant")
    ]


def test_forced_overflow_matches_off_below_the_defer_ceiling(make_engine):
    cap = 105_000
    messages = history() + [{"role": "user", "content": "Newest unique input. " * 13_500}]
    assert model.count_messages_tokens(messages) > cap
    eng = make_engine(max_assembly_tokens=cap)
    eng.update_from_response({})
    assert eng.should_compress(cap) is True
    result = eng.compress(messages, current_tokens=cap)
    assert model.count_messages_tokens(result) <= cap



def test_survival_fit_matches_off_above_the_defer_ceiling(make_engine):
    window = 64_000
    messages = [{"role": "user", "content": "Newest unique input. " * 13_000}]
    observed = model.count_messages_tokens(messages)
    assert observed > window
    eng = make_engine(window=window, large_output_externalization_enabled=False)
    eng.update_from_response({})
    assert eng.should_compress(observed) is True
    result = eng.compress(messages, current_tokens=observed)
    assert eng._last_survival_fit
    assert model.count_messages_tokens(result) < window



def test_ceiling_field_is_appended_last_for_positional_construction():
    # LCMConfig keeps positional-constructor compatibility: a field added later goes after every earlier field.
    import dataclasses

    names = [f.name for f in dataclasses.fields(LCMConfig)]
    # #3239 appended the prepared-merge switch after the earlier fields; the summary
    # fields, the two history switches and then the citation-date switch came later still.
    removed_rollup_fields = [spec.name for spec in ENV_FIELD_SPECS if spec.removed and spec.name.startswith("rollup_")]
    assert names[-19:] == [
        "embedding_auto_catchup_enabled", "event_time_dates",
        "hermes_context_timeout_seconds", "background_merge_prep_enabled",
        "summary_input_stamps", "summary_coverage_line", "summary_time_zone", "summary_sender_platforms",
        "recall_exact_rerun_enabled", "rollup_paged_read_enabled", "summary_citation_dates",
        *removed_rollup_fields,
        "summary_coverage_line_legacy",
        "rollup_from_first_level",
        "local_days",
        "cover_notes_enabled",
        "survival_fit_notice",
        "recent_other_chats",
    ]
    assert names[names.index("context_threshold") + 1] == "model_thresholds"
    positional = [getattr(LCMConfig(), name) for name in names[: names.index("model_thresholds")]]
    config = LCMConfig(*positional, {"glm": 0.5})
    assert config.model_thresholds == {"glm": 0.5}


def test_idle_limit_field_keeps_earlier_positions():
    # #2924 and #3239: hermes_context_timeout_seconds precedes the final field, background_merge_prep_enabled.
    # A positional argument for an earlier field (database_path here) still lands on that field.
    import dataclasses

    names = [f.name for f in dataclasses.fields(LCMConfig)]
    positional = [getattr(LCMConfig(), name) for name in names[: names.index("database_path")]]
    config = LCMConfig(*positional, "/tmp/lcm-positional.db")
    assert config.database_path == "/tmp/lcm-positional.db"
    assert config.hermes_context_timeout_seconds == 0.0
