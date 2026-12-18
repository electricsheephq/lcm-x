"""Exercise the memory-only prompt map with fake engines."""

import json
from types import SimpleNamespace

import pytest

from hermes_lcm import command, command_auth, tokens
from hermes_lcm.command_router import route


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setattr(tokens, "token_counter_status", lambda: {
        "counter": "tiktoken", "encoding": "cl100k_base", "state": "ready",
    })
    return SimpleNamespace(
        context_length=400_000,
        threshold_tokens=240_000,
        last_prompt_tokens=237_774,
        compression_count=2,
        _last_threshold_full_sweep={
            "status": "completed",
            "stop_reason": "summary_prefix_target_reached",
            "total_passes": 3,
            "leaf_passes": 2,
            "condensation_passes": 1,
            "duration_ms": 1250,
            "tokens_before": 170_000,
            "tokens_after": 83_000,
            "summary_prefix_tokens_before": 72_000,
            "summary_prefix_tokens_after": 78_000,
            "summary_prefix_target_tokens": 80_000,
            "budget_exhausted": False,
            "post_drain_condensation_skipped": False,
            "depth_target_tokens": 165_000,
            "fixed_load_tokens": 150_000,
            "whole_prompt_tokens_after": 233_000,
            "depth_target_met": False,
            "depth_token_scale": 1.0,
            "provider_prompt_tokens_next_request": 237_774,
        },
    )


def _output(engine):
    return json.loads(command.handle_lcm_command("map json", engine))


def _rows(output):
    return {row["id"]: row for row in output["scorecard"]}


def test_routes_and_extra_argument_help(engine):
    handlers = vars(command)
    assert "Prompt" in route("map", [], engine, handlers)
    assert "prompt" in json.loads(route("MAP", ["json"], engine, handlers))
    result = route("map", ["extra"], engine, handlers)
    assert result.startswith("`/lcm map` accepts an optional `json` subcommand.")
    assert "/lcm map json for JSON" in result


def test_depth_target_and_prefix_warnings(engine):
    rows = _rows(_output(engine))
    assert rows["depth_target_unreached"]["status"] == "warn"
    assert rows["depth_target_unreached"]["number"] == 165_000
    assert "summary_prefix_target_reached" in rows["depth_target_unreached"]["detail"]
    assert rows["real_prompt_above_depth_target"]["status"] == "warn"
    assert rows["real_prompt_above_depth_target"]["number"] == 237_774
    # The prefix ended under its target (78,000 of 80,000), whatever the stop reason says.
    assert rows["summary_prefix_at_cap"]["status"] == "pass"
    assert rows["summary_prefix_at_cap"]["number"] == 78_000
    assert rows["headroom_to_trigger"]["status"] == "pass"
    assert rows["headroom_to_trigger"]["number"] == 2226


def test_met_depth_target_uses_the_recorded_flag(engine):
    engine._last_threshold_full_sweep.update(
        depth_target_met=True, stop_reason="depth_target_reached",
        provider_prompt_tokens_next_request=150_000,
    )
    rows = _rows(_output(engine))
    assert rows["depth_target_unreached"]["status"] == "pass"
    assert rows["real_prompt_above_depth_target"]["status"] == "pass"
    assert rows["summary_prefix_at_cap"]["status"] == "pass"


@pytest.mark.parametrize("sweep", [{}, {"status": "never_run", "total_passes": 0}])
def test_no_compaction_recorded(engine, sweep):
    engine._last_threshold_full_sweep = sweep
    engine.last_prompt_tokens = 0
    result = command.handle_lcm_command("map", engine)
    assert "no threshold sweep recorded since start" in result
    assert "Prompt" in result
    rows = _rows(_output(engine))
    assert {row_id for row_id, row in rows.items() if row["status"] == "n/a"} == {
        "depth_target_unreached", "real_prompt_above_depth_target",
        "summary_prefix_at_cap", "depth_target_reachable", "headroom_to_trigger",
    }


@pytest.mark.parametrize("provider_field, is_pending, expected", [
    ({}, False, "unavailable"),
    ({"provider_prompt_tokens_next_request": None}, False, "unavailable"),
    ({"provider_prompt_tokens_next_request": None}, True, "pending"),
])
def test_next_request_prompt_unobserved(engine, provider_field, is_pending, expected):
    sweep = engine._last_threshold_full_sweep
    sweep.pop("provider_prompt_tokens_next_request")
    sweep.update(provider_field)
    engine._pending_after_pass_prompt = (sweep if is_pending else {}, 233_000, 165_000)
    output = _output(engine)
    assert output["last_threshold_sweep"]["provider_prompt_tokens_next_request"] == expected
    assert _rows(output)["real_prompt_above_depth_target"]["status"] == "n/a"
    assert expected in command.handle_lcm_command("map", engine)


def test_char_estimate_counter_is_reported_as_warning(engine, monkeypatch):
    monkeypatch.setattr(tokens, "token_counter_status", lambda: {
        "counter": "char_estimate", "encoding": "", "state": "unavailable",
    })
    row = _rows(_output(engine))["token_counter"]
    assert row["status"] == "warn"
    assert "character-count estimate" in row["detail"]
    assert row["number"] is None
    assert "83,000 char_estimate" in command.handle_lcm_command("map", engine)


def test_partial_publication_failure_record_renders(engine):
    engine._last_threshold_full_sweep = dict(
        status="error", stop_reason="publication_lock", total_passes=3,
        leaf_passes=2, condensation_passes=1, duration_ms=1250,
    )
    result = command.handle_lcm_command("map", engine)
    assert "publication_lock" in result
    assert "1.2 seconds" in result
    assert "Sweep output (before the final fit): not measured" in result
    assert _rows(_output(engine))["summary_prefix_at_cap"]["status"] == "n/a"


def test_unresolved_engine_json_omits_store_suffix(engine):
    engine._store = SimpleNamespace(db_path="/fake/map-store.sqlite")
    kwargs = {"session_engine_resolved": False}
    result = command.handle_lcm_command("MAP jSoN", engine, **kwargs)
    assert "prompt" in json.loads(result)
    assert "store:" not in result
    assert engine._store.db_path not in result
    assert command.handle_lcm_command("map", engine, **kwargs).endswith(
        "\nstore: /fake/map-store.sqlite"
    )


@pytest.mark.parametrize("target, expected", [(165_000, "warn"), (330_000, "pass")])
def test_depth_target_reachable_includes_peak_host_remainder(engine, target, expected):
    engine._last_threshold_full_sweep.update(depth_target_tokens=target)
    row = _rows(_output(engine))["depth_target_reachable"]
    assert row["status"] == expected
    assert row["number"] == 230_000
    assert "mixed units" in row["detail"]
    assert "peak host remainder" in row["detail"]


def test_json_is_sorted_and_reports_only_map_facts(engine):
    sentinel = "PRIVATE MESSAGE SENTINEL"
    engine.messages = [{"role": "user", "content": sentinel}]
    text = command.handle_lcm_command("map", engine)
    raw_json = command.handle_lcm_command("map json", engine)
    output = json.loads(raw_json)
    assert raw_json == json.dumps(output, sort_keys=True)
    assert sentinel not in text
    assert sentinel not in raw_json
    assert output["prompt"] == {
        "context_length": 400_000, "threshold_tokens": 240_000,
        "last_prompt_tokens": 237_774, "headroom_to_trigger": 2226,
    }
    assert "other_message_tokens" not in output["last_threshold_sweep"]
    assert output["last_threshold_sweep"]["whole_prompt_tokens_after"] == 233_000
    assert "233,000" in text and "estimate" in text
    assert "150,000 host" in text and "peak host remainder" in text


def test_malformed_fields_are_unknown(engine):
    engine.last_prompt_tokens = True
    del engine.threshold_tokens
    engine._last_threshold_full_sweep.update(
        stop_reason="/fake/path", duration_ms=float("inf"), depth_target_met="false",
        provider_prompt_tokens_next_request="237774", fixed_load_tokens=[], summary_prefix_tokens_after="78000",
    )
    output = _output(engine)
    assert output["prompt"]["headroom_to_trigger"] == "unknown"
    compaction = output["last_threshold_sweep"]
    assert compaction["duration_seconds"] == compaction["stop_reason"] == "unknown"
    assert compaction["provider_prompt_tokens_next_request"] == "unknown"
    rows = _rows(output)
    for row_id in ("depth_target_unreached", "real_prompt_above_depth_target",
                   "summary_prefix_at_cap", "depth_target_reachable", "headroom_to_trigger"):
        assert rows[row_id]["status"] == "n/a"


@pytest.mark.parametrize("status", ["noop", "partial", "error", "running"])
def test_unfinished_record_does_not_show_the_start_figure_as_the_returned_list(engine, status):
    # compaction.py writes a running record whose tokens_after is the start figure (Hermes' own count when it
    # gave one); no-op, partial-without-a-pass and error records spread it. Only a finished pass recounts the list.
    engine._last_threshold_full_sweep = {
        "status": status, "leaf_passes": 0, "condensation_passes": 0, "total_passes": 0, "duration_ms": 900,
        "tokens_before": 237_774, "tokens_after": 237_774, "summary_prefix_tokens_before": 78_000,
        "summary_prefix_tokens_after": 78_000, "summary_prefix_target_tokens": 80_000,
        "stop_reason": "soft_target_reached", "budget_exhausted": False,
    }
    text = command.handle_lcm_command("map", engine)
    assert "Prompt at start: 237,774 (Hermes' count when it gave one, else tiktoken)" in text
    assert "Sweep output (before the final fit): not measured" in text
    assert "237,774 tiktoken" not in text
    assert "Summary prefix: not measured" in text
    output = _output(engine)
    assert output["last_threshold_sweep"]["tokens_after"] == "not measured"
    assert output["last_threshold_sweep"]["summary_prefix_tokens_after"] == "not measured"
    assert _rows(output)["summary_prefix_at_cap"]["status"] == "n/a"
    assert output["units"]["last_threshold_sweep"]["tokens_before"] == "host when given, else tiktoken"


def test_running_record_leaves_the_depth_flag_unread(engine):
    engine._last_threshold_full_sweep.update(status="running", stop_reason="")
    engine._last_threshold_full_sweep.pop("post_drain_condensation_skipped")
    assert _rows(_output(engine))["depth_target_unreached"]["status"] == "n/a"


def test_cleared_trigger_reports_no_headroom(engine):
    engine.threshold_tokens = 0
    output = _output(engine)
    assert output["prompt"]["headroom_to_trigger"] == "unknown"
    assert _rows(output)["headroom_to_trigger"]["status"] == "n/a"


def test_equal_boundaries_warn(engine):
    engine.last_prompt_tokens = engine.threshold_tokens
    engine._last_threshold_full_sweep.update(depth_target_tokens=230_000)
    rows = _rows(_output(engine))
    assert (rows["headroom_to_trigger"]["status"], rows["headroom_to_trigger"]["number"]) == ("warn", 0)
    assert (rows["depth_target_reachable"]["status"], rows["depth_target_reachable"]["number"]) == ("warn", 230_000)


def test_json_with_extra_argument_is_help_with_the_store_suffix(engine):
    engine._store = SimpleNamespace(db_path="/fake/map-store.sqlite")
    result = command.handle_lcm_command("map json extra", engine, session_engine_resolved=False)
    assert result.startswith("`/lcm map` accepts an optional `json` subcommand.")
    assert result.endswith("\nstore: /fake/map-store.sqlite")


@pytest.mark.parametrize("args", ["map", "map json", "MAP Json"])
def test_another_session_needs_ownership(engine, args):
    engine._session_id = "bound"
    engine._conversation_id = ""
    result = command.handle_lcm_command(args, engine, session_context_present=True, context_session_id="invoker")
    assert result == command_auth.Decision.OWNERSHIP_UNPROVEN.value


def test_private_text_in_fields_the_map_reads_never_shows(engine, monkeypatch):
    sentinel = "PRIVATE SENTINEL"
    monkeypatch.setattr(tokens, "token_counter_status", lambda: {
        "counter": "tiktoken", "encoding": f"{sentinel} encoding", "state": "ready",
    })
    engine._last_threshold_full_sweep.update(stop_reason=f"the user wrote {sentinel}", status=f"{sentinel} status")
    text = command.handle_lcm_command("map", engine)
    raw_json = command.handle_lcm_command("map json", engine)
    assert sentinel not in text and sentinel not in raw_json
    assert "Stop reason: text not shown" in text
    assert json.loads(raw_json)["last_threshold_sweep"]["stop_reason_hidden"] is True


def test_no_depth_result_reads_unknown_not_no(engine):
    engine._last_threshold_full_sweep.update(depth_target_met=None)
    row = _rows(_output(engine))["depth_target_unreached"]
    assert row["status"] == "n/a"
    assert "met at stop: unknown" in row["detail"]


def test_the_sweep_scope_is_stated_whatever_the_session_count(engine):
    # The record has no session of its own and a rebind keeps it, so its scope is stated every time.
    for count in (0, 2):
        engine.compression_count = count
        assert "may be from an earlier session on this engine" in command.handle_lcm_command("map", engine)
        assert "earlier session" in _output(engine)["sweep_note"]
    engine._last_threshold_full_sweep = {}
    assert _output(engine)["sweep_note"] == "no threshold sweep recorded since start"


def test_prefix_row_follows_the_recorded_sizes_not_the_stop_reason(engine):
    # Condensation reports summary_prefix_target_reached when the prefix was already under its target, and a budget
    # stop can leave the prefix above it, so the row reads the recorded sizes.
    sweep = engine._last_threshold_full_sweep
    sweep.update(status="partial", stop_reason="time_budget_exhausted", summary_prefix_tokens_after=91_000)
    row = _rows(_output(engine))["summary_prefix_at_cap"]
    assert row["status"] == "warn"
    assert row["number"] == 91_000
    assert "at its start: 72,000" in row["detail"]
    sweep.update(status="completed", stop_reason="summary_prefix_target_reached",
                 summary_prefix_tokens_before=12_000, summary_prefix_tokens_after=12_000)
    assert _rows(_output(engine))["summary_prefix_at_cap"]["status"] == "pass"
    sweep.update(summary_prefix_tokens_after=80_000)
    assert _rows(_output(engine))["summary_prefix_at_cap"]["status"] == "warn"


def test_a_stub_first_exit_shows_its_counted_list(engine):
    # Both stub-first exits count their returned list with LCM-X's counter but carry no post-drain flag; only one of
    # them re-reads the summary prefix, so the prefix after the exit stays "not measured".
    engine._last_threshold_full_sweep = {
        "status": "partial", "stop_reason": "stub_first_exit", "total_passes": 0, "leaf_passes": 0,
        "condensation_passes": 0, "duration_ms": 40, "tokens_before": 237_774, "tokens_after": 120_000,
        "summary_prefix_tokens_before": 78_000, "summary_prefix_tokens_after": 78_000,
        "summary_prefix_target_tokens": 80_000,
    }
    text = command.handle_lcm_command("map", engine)
    assert "Sweep output (before the final fit): 120,000 tiktoken" in text
    assert "Summary prefix: not measured" in text
    output = _output(engine)
    assert output["last_threshold_sweep"]["tokens_after"] == 120_000
    assert _rows(output)["summary_prefix_at_cap"]["status"] == "n/a"
