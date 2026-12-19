"""Regression tests for the opt-in cover note's selection and lifecycle."""

from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
import json
import re
from types import SimpleNamespace

import pytest

from hermes_lcm import command, tools
from hermes_lcm.compaction import _LeafState
from hermes_lcm.engine import LCMEngine
from hermes_lcm.summary_prefix import COVER_NOTE_PREFIX
from hermes_lcm.tokens import count_messages_tokens, count_tokens
from tests.test_issue_1124_copy_exclusion import _tagged_segment
from tests.test_issue_3081_cover_note import (
    _append,
    _compact,
    _content_counts,
    _notes,
    _probe_state,
    _text,
    _view,
)
from tests.test_issue_671_stub_first_exit import exit_engine, make_engine as make_engine, tool_view
from tests.test_issue_904_hidden_only_no_growth import _history, engine as engine


def test_survival_notice_does_not_name_sources_with_a_shown_note(engine):
    instance, _ = engine
    instance._config.cover_notes_enabled = True
    system = _text("Synthetic system instruction.", "system")
    history = _history(124)
    _append(instance, [system, *history])
    view = [system, *history[-98:]]
    instance._ingest_cursor = len(view)
    output = _compact(instance, view)

    note, = _notes(instance)
    assert output[0]["role"] == "system"
    mapped = instance._get_store_id_map_for_messages(output)
    fitted, dropped, _, _, notice = instance._survival_cut(
        output, 2, 6000, True, "synthetic overflow", mapped, whole_turns=True,
    )

    assert dropped > 0
    assert any(note.summary in row["content"] for row in fitted)
    assert notice in fitted[0]["content"]
    ids = {sid for lo, hi in re.findall(r"(\d+)\.\.(\d+)", notice)
           for sid in range(int(lo), int(hi) + 1)}
    assert ids and ids.isdisjoint(note.source_ids)


@contextmanager
def _bind(config, home, session, conversation, window=128_000):
    instance = LCMEngine(config=config, hermes_home=str(home))
    try:
        instance.on_session_start(session, conversation_id=conversation, context_length=window)
        yield instance
    finally:
        instance.shutdown()


@pytest.mark.parametrize("kind", ["unknown", "fit-off", "forced"])
def test_route_refusal_preserves_setting_off_nodes(engine, tmp_path, monkeypatch, kind):
    template, _ = engine

    def rejected(chunk, **kwargs):
        return chunk[:1], count_messages_tokens(chunk[:1]), "Synthetic emergency leaf", 3, 0

    def run(enabled):
        config = deepcopy(template._config)
        config.database_path = str(tmp_path / f"route-{enabled}.db")
        config.cover_notes_enabled = enabled
        config.survival_fit = kind != "fit-off"
        if kind == "forced":
            config.max_assembly_tokens = 20_000
        with _bind(config, tmp_path, "route", "route") as instance:
            if kind == "unknown":
                instance.context_length = 0
            monkeypatch.setattr(instance, "_summary_route_available", lambda: False)
            monkeypatch.setattr(instance, "_summarize_leaf_chunk_with_rescue", rejected)
            view = _view(instance, 150)
            assert instance._should_force_overflow_recovery(messages=view) is (kind == "forced")
            _compact(instance, view, bypass_cooldown=kind == "forced")
            assert not _notes(instance)
            nodes = instance._dag.get_session_nodes(instance._session_id)
            return [(node.summary, node.source_ids, node.depth, node.source_token_count) for node in nodes]

    expected = run(False)
    assert expected and expected[0][1] == [1]
    assert run(True) == expected


def test_note_replay_accounts_for_tool_group_and_proven_copies(engine, tmp_path):
    instance, _ = engine
    instance._config.cover_notes_enabled = True
    caller, result = _tagged_segment("replay")
    caller["content"] = "replaycaller"
    result = {**result, "content": "replayresult", "tool_name": result["name"]}
    exchange = [caller, result]
    hidden = [*_history(74), *exchange, *deepcopy(exchange), _text("end of hidden run", "user")]
    visible = _history(80)[-8:]
    ids = _append(instance, hidden + visible)
    instance._ingest_cursor = len(visible)
    before = _content_counts(instance)
    _compact(instance, visible)
    note, = _notes(instance)
    originals, copies = ids[148:150], ids[150:152]
    assert set(note.source_ids) == set(ids[:len(hidden)]) - set(copies)
    assert instance._store_complete_frontier() == ids[len(hidden) - 1]

    config, session, conversation = instance._config, instance._session_id, instance._conversation_id
    instance.shutdown()
    with _bind(config, tmp_path, session, conversation) as restarted:
        host = deepcopy(hidden + visible)
        assert restarted._committed_replay_drops(host, 0)[0] == list(range(len(hidden)))
        replay = _compact(restarted, host)
        assert _content_counts(restarted) == before
        assert all(row.get("content") not in {"replaycaller", "replayresult"} for row in replay)
        coverage = Counter(sid for node in restarted._dag.get_session_nodes(restarted._session_id)
                           if node.source_type == "messages" for sid in node.source_ids)
        assert all(coverage[sid] == 1 for sid in note.source_ids)
        assert all(coverage[sid] == 0 for sid in copies)

        expanded = json.loads(tools.lcm_expand({"node_id": note.node_id, "source_offset": len(note.source_ids) - 3}, engine=restarted))
        assert set(originals) <= {row["store_id"] for row in expanded["expanded"]}
        for row, canonical, copy in zip(exchange, originals, copies):
            hits = json.loads(tools.lcm_grep({"query": row["content"], "content_scope": "history"}, engine=restarted))
            assert {canonical, copy} <= {hit["store_id"] for hit in hits["results"]}


def _fail_summary(*args, **kwargs):
    raise RuntimeError("stand-in failure on the first real leaf")


def test_restart_after_note_then_three_short_turns(engine, tmp_path, monkeypatch):
    instance, _ = engine
    instance._config.cover_notes_enabled = True
    view = _view(instance, 150)
    before = _content_counts(instance)
    with monkeypatch.context() as patch:
        patch.setattr(instance, "_summarize_leaf_chunk_with_rescue", _fail_summary)
        assert _compact(instance, view) is view
    note, = _notes(instance)
    assert [node.node_id for node in instance._dag.get_session_nodes(instance._session_id)] == [note.node_id]
    config, session, conversation = instance._config, instance._session_id, instance._conversation_id
    instance.shutdown()

    with _bind(config, tmp_path, session, conversation) as restarted:
        # A cold host can resend the original transcript before accepting a new leaf.
        view = _history(130)
        for i in range(3):
            turn = [_text(f"short question {i}", "user"), _text(f"short answer {i}")]
            restarted.ingest(view + turn)
            view = _compact(restarted, view + turn)
            restarted.note_turn_complete()
            assert restarted._store.get_session_count(session) == before.total() + 2 * (i + 1)

        assert len(restarted._dag.get_session_nodes(session)) > 1
        assert _notes(restarted)[0].summary == note.summary
        assert not restarted._store.connection.execute(
            "SELECT 1 FROM messages WHERE instr(content, ?) > 0", (COVER_NOTE_PREFIX,),
        ).fetchone()


def test_notes_survive_merges_restart_coverage_and_doctor(engine, tmp_path):
    instance, _ = engine
    config = instance._config
    config.cover_notes_enabled = True
    view = _view(instance, 150)
    view = _compact(instance, view)
    note, = _notes(instance)
    session, conversation = instance._session_id, instance._conversation_id

    def snapshot(active):
        return active._store.connection.execute(
            "SELECT * FROM summary_nodes WHERE node_id = ?", (note.node_id,),
        ).fetchone()

    before = tuple(snapshot(instance))
    config.incremental_max_depth = 2
    config.condensation_fanin = 4
    turns = _history(190)[-120:]
    for i in range(0, len(turns), 2):
        view = _compact(instance, view + turns[i:i + 2])
        instance.note_turn_complete()
    instance.shutdown()

    config.summary_coverage_line_legacy = True
    with _bind(config, tmp_path, session, conversation) as restarted:
        rendered = restarted._render_summary_part(_notes(restarted)[0], persist=True)
        assert "Covers: " not in rendered
        assert "cover_notes: 1 (150 messages stored without a summary)" in command.handle_lcm_command("doctor", restarted)
        assert tuple(snapshot(restarted)) == before
        merged = [node for node in restarted._dag.get_session_nodes(session) if node.depth > 0]
        assert merged
        assert all(note.node_id not in node.source_ids for node in merged)


def test_failed_first_real_leaf_returns_forced_fit(engine, monkeypatch, caplog):
    instance, _ = engine
    instance._config.cover_notes_enabled = True
    instance._config.max_assembly_tokens = 20_000
    monkeypatch.setattr(instance, "_summarize_leaf_chunk_with_rescue", _fail_summary)
    view = _view(instance, 150)
    before = _content_counts(instance)

    result = _compact(instance, view, force=True)

    note, = _notes(instance)
    assert note.source_ids == list(range(1, 151))
    assert "stand-in failure on the first real leaf" in caplog.text
    assert len(result) < len(view)
    assert count_messages_tokens(result) < count_messages_tokens(view)
    assert _content_counts(instance) == before


def test_staged_stub_first_exit_only_without_a_written_note(make_engine, engine, monkeypatch, caplog):
    # The character counter and standalone 671 engine make the ordinary and
    # depth targets deterministic while allowing the real stub trial to run.
    caplog.set_level("INFO", logger="hermes_lcm")
    view = tool_view(pairs=5)
    outcomes = []
    for enabled in (False, True):
        instance = exit_engine(
            make_engine, cover_notes_enabled=enabled, stub_first_exit_target_ratio=0.9,
            depth_target_ratio=0.0005, temporal_rollups_enabled=False,
            survival_fit=False, incremental_max_depth=0, l3_truncate_tokens=2, embeddings_enabled=False,
        )
        history = [*_history(75), *view[1:]]
        _append(instance, history)
        instance._ingest_cursor = len(view)
        before = _content_counts(instance)
        attempt = instance._stub_first_exit
        staged = []
        calls = []

        def observe(*args, **kwargs):
            result = attempt(*args, **kwargs)
            state = kwargs.get("fallback_state")
            staged.append(bool(state and state.stub_first_fallback))
            return result

        def fail(*args, **kwargs):
            calls.append(1)
            _fail_summary()

        monkeypatch.setattr(instance, "_stub_first_exit", observe)
        monkeypatch.setattr(instance, "_summarize_leaf_chunk_with_rescue", fail)
        result = _compact(instance, deepcopy(view))
        assert staged == [True] and calls == [1]
        assert _content_counts(instance) == before
        assert bool(_notes(instance)) is enabled
        assert bool(instance._last_stub_first_exit) is not enabled
        outcomes.append(count_messages_tokens(result))

    assert outcomes[0] < outcomes[1]


def test_declined_probe_does_not_arm_the_rest_of_the_sweep(engine, monkeypatch):
    instance, _ = engine
    instance._config.cover_notes_enabled = True
    instance._config.threshold_full_sweep_enabled = True
    instance._compiled_ignore_message_patterns = [SimpleNamespace(search=lambda text, timeout: "IGNORE ME" in text)]
    ignored = _text("IGNORE ME " * 120, "user")
    hidden = [*_history(5), *([ignored] * 100)]
    _append(instance, hidden)
    view = _history(100)[-110:]
    _append(instance, view)
    instance._ingest_cursor = len(view)
    observed = []
    probe = instance._probe_cover_note

    def observe(state, leaf):
        frontier = instance._store_complete_frontier()
        probes = probe(state, leaf)
        observed.append((frontier, state.cover_note_declined_at, probes is not None))
        return probes

    monkeypatch.setattr(instance, "_probe_cover_note", observe)
    _compact(instance, view)

    assert not _notes(instance)
    assert len(observed) >= 2
    assert observed[0] == (0, 0, False)
    assert observed[1][0] > 0
    assert observed[1][2] is False


def test_r3b_declines_at_an_unmapped_shown_occurrence(engine):
    instance, _ = engine
    instance._config.cover_notes_enabled = True
    earlier = _text("unmapped visible occurrence", "user")
    ignored = _text("IGNORE ME " * 120, "user")
    instance._compiled_ignore_message_patterns = [SimpleNamespace(search=lambda text, timeout: "IGNORE ME" in text)]
    _append(instance, [_text("real source", "user"), *([ignored] * 100), earlier, *_history(20)])
    later = _text("mapped visible occurrence", "user")
    boundary, = _append(instance, [later])
    state = _probe_state(instance, [later, earlier], {id(later): boundary})
    assert instance._cover_note_threshold() < instance._hidden_rows_value(0, boundary, ([], {}), tokens=True)

    assert instance._probe_cover_note(state, _LeafState()) is None
    assert state.cover_note_declined_at == 0


def test_note_text_has_no_repeat_payload(engine):
    instance, _ = engine
    instance._config.cover_notes_enabled = True
    planted = ("PLANTEDPAYLOAD", "HIDDENMARKER")
    rows = [_text((word + " ") * 120, "user") for word in planted]
    _append(instance, rows * 1000)
    view = _history(4)
    _append(instance, view)
    instance._ingest_cursor = len(view)
    _compact(instance, view)

    note, = _notes(instance)
    assert len(note.source_ids) == 2000
    assert "2,000 stored messages (2 different texts;" in note.summary
    assert all(word not in note.summary for word in planted)
    assert count_tokens(note.summary) <= 120


def test_note_leaf_ignores_substitutes_from_a_prior_walk(engine, monkeypatch):
    instance, _ = engine
    instance._config.cover_notes_enabled = True
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", "on")
    view = _view(instance, 150, visible=8)
    boundary = instance._store.get_session_count(instance._session_id) - len(view) + 1
    state = _probe_state(instance, view, dict(zip(map(id, view), range(boundary, boundary + len(view)))))
    leaf = _LeafState()
    leaf.cover_note = instance._probe_cover_note(state, leaf)
    assert leaf.cover_note is not None
    row, claims = leaf.cover_note.anchored_input[0]
    # Simulate Python reusing the numeric identity of a prior walk's row.
    instance._store_complete_substitutes = {id(row): _text("stale substitute", row["role"])}

    assert instance._prepare_leaf_input(state, leaf, set(), None) == ("next", None)
    assert leaf.summary_input_chunk[0] is row
    assert leaf.anchor_claims[id(row)] == claims


def test_truncated_note_checks_result_after_page_ending_in_user(engine):
    instance, _ = engine
    instance._config.cover_notes_enabled = True
    call, answer = _tagged_segment("page-edge")
    prefix = [_text(f"hidden {i} " + "x" * 1000, "user") for i in range(1997)]
    rows = [*prefix, call, answer, _text("page end", "user"), {**answer, "content": "second result"}]
    ids = _append(instance, rows)
    view = [_text("visible row", "user")]
    boundary, = _append(instance, view)
    state = _probe_state(instance, view, {id(view[0]): boundary})

    note = instance._probe_cover_note(state, _LeafState())

    assert note is not None
    assert [sid for _, claims in note.anchored_input for sid in claims] == ids[:len(prefix)]
