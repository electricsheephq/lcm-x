"""Synthetic publication and reader checks for opt-in cover notes."""

from collections import Counter
import hashlib
import json
import logging
import sqlite3
from types import SimpleNamespace

import pytest

from hermes_lcm import command, leaf_prep, store_complete, tools
from hermes_lcm.compaction import _CompressionState, _LeafState
from hermes_lcm.dag import SummaryNode
from hermes_lcm.lifecycle_state import LifecyclePublicationConflictError
from hermes_lcm.summary_prefix import COVER_NOTE_MODEL, is_cover_note
from hermes_lcm.tokens import count_messages_tokens, count_tokens
from tests.test_issue_1124_copy_exclusion import _tagged_segment, _text
from tests.test_issue_904_hidden_only_no_growth import _history, engine as engine


def _notes(instance):
    return [node for node in instance._dag.get_session_nodes(instance._session_id) if is_cover_note(node.summary)]


def _view(instance, hidden, visible=110):
    messages = _history((hidden + visible + 1) // 2)[:hidden + visible]
    instance._ingest_messages(messages)
    return messages[hidden:]


def _content_counts(instance):
    return Counter(
        (role, hashlib.sha256(content.encode()).hexdigest())
        for role, content in instance._store.connection.execute("SELECT role, content FROM messages")
    )


def _compact(instance, view, **kwargs):
    return instance.compress(view, current_tokens=count_messages_tokens(view), **kwargs)


@pytest.mark.parametrize(("budget", "window", "expected"), [
    (24_000, 0, 80_000), (24_000, 200_000, 80_000), (24_000, 1_000_000, 80_000),
    (24_000, 128_000, 51_200), (24_000, 100_000, 48_000), (8_000, 0, 26_666),
    (80_000, 200_000, 160_000), (100_000, 0, 200_000),
])
def test_threshold(engine, budget, window, expected):
    instance, _ = engine
    instance._config.leaf_chunk_tokens = budget
    instance.context_length = window
    assert instance._cover_note_threshold() == expected


def test_product_note_shortens_first_pass_and_covers_only_hidden_rows(engine):
    instance, summarize = engine
    instance._config.cover_notes_enabled = True
    view = _view(instance, 150)
    before = _content_counts(instance)
    result = _compact(instance, view)

    assert len(result) < len(view)
    assert count_messages_tokens(result) < count_messages_tokens(view)
    note, = _notes(instance)
    assert note.source_ids == list(range(1, 151))
    assert note.source_token_count == instance._cover_note_counts(note.source_ids)[1] > 0
    assert count_tokens(note.summary) <= 120
    assert "USER-" not in note.summary and "ANSWER-" not in note.summary
    assert summarize.call_count == 1
    assert _content_counts(instance) == before
    coverage = Counter(sid for node in instance._dag.get_session_nodes(instance._session_id) for sid in node.source_ids)
    assert all(coverage[sid] == 1 for sid in range(1, instance._store_complete_frontier() + 1))
    described = json.loads(tools.lcm_describe({"node_id": note.node_id}, engine=instance))
    assert described["model"] == COVER_NOTE_MODEL
    assert described["escalation_level"] == 0


def test_same_pass_finishes_tail_below_threshold(engine):
    instance, summarize = engine
    instance._config.cover_notes_enabled = True
    instance._config.leaf_chunk_tokens = 24_000
    view = _view(instance, 2156, visible=8)
    assert _compact(instance, view) is view
    assert [len(note.source_ids) for note in _notes(instance)] == [2000, 156]
    assert _notes(instance)[1].source_token_count < instance._cover_note_threshold()
    assert summarize.call_count == 0


@pytest.mark.parametrize("sweep", [True, False])
def test_first_real_call_failure_keeps_note_and_input(engine, sweep, monkeypatch, caplog):
    instance, _ = engine
    instance._config.cover_notes_enabled = True
    instance._config.threshold_full_sweep_enabled = sweep
    view = _view(instance, 150)
    def failed(*args, **kwargs):
        raise RuntimeError("stand-in failure")
    monkeypatch.setattr(instance, "_summarize_leaf_chunk_with_rescue", failed)
    with caplog.at_level(logging.WARNING):
        assert _compact(instance, view) is view
    assert len(_notes(instance)) == 1
    assert "stopped after 1 persisted leaf pass(es)" in caplog.text


def test_publication_conflict_leaves_no_note(engine, monkeypatch):
    instance, _ = engine
    instance._config.cover_notes_enabled = True
    view = _view(instance, 150)
    before = _content_counts(instance)
    def conflict(*args, **kwargs):
        raise LifecyclePublicationConflictError("synthetic publication conflict")
    monkeypatch.setattr(instance._lifecycle, "stage_compaction_publication", conflict)
    _compact(instance, view)
    assert not _notes(instance)
    assert instance._store_complete_frontier() == 0
    assert _content_counts(instance) == before


def test_full_note_with_sqlite_variable_limit(engine):
    instance, _ = engine
    instance._config.cover_notes_enabled = True
    view = _view(instance, 2000, visible=8)
    connections = {instance._store.connection, instance._dag.connection, instance._lifecycle.connection}
    for conn in connections:
        conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 999)
    _compact(instance, view)
    note, = _notes(instance)
    assert len(note.source_ids) == 2000
    assert "cover_notes: 1 (2000 messages" in command.handle_lcm_command("status", instance)
    assert "cover_notes: 1 (2000 messages" in command.handle_lcm_command("doctor", instance)
    expanded = json.loads(tools.lcm_expand({"node_id": note.node_id}, engine=instance))
    assert expanded["expanded"][0]["store_id"] == note.source_ids[0]
    assert 0 < len(expanded["expanded"]) <= 200
    assert expanded["pagination"]["has_more"]


def _append(instance, messages):
    return [instance._store.append(instance._session_id, message, conversation_id=instance._conversation_id)
            for message in messages]


def _probe_state(instance, view, mapping):
    instance._compress_run.store_ids_by_message_id = mapping
    return _CompressionState(working_messages=view, budget=SimpleNamespace())


@pytest.mark.parametrize("reason", ["off", "no-call", "route", "masked", "extract", "assertions", "cap", "declined"])
def test_selection_skips_before_the_walk(engine, monkeypatch, reason):
    instance, _ = engine
    instance._config.cover_notes_enabled = reason != "off"
    instance._config.extraction_enabled = reason == "extract"
    instance._config.assertion_extraction_enabled = reason == "assertions"
    state = _probe_state(instance, [], {1: 2001})
    state.no_call_only = reason == "no-call"
    state.cover_notes_written = 8 if reason == "cap" else 0
    state.cover_note_declined_at = 0 if reason == "declined" else None
    state.window_reset = SimpleNamespace(masked=True) if reason == "masked" else None
    if reason == "route":
        monkeypatch.setattr(instance, "_summary_route_available", lambda: False)

    def unexpected(*args, **kwargs):
        pytest.fail("the selection skip must come before a hidden-weight read")
    monkeypatch.setattr(instance, "_hidden_rows_value", unexpected)
    assert instance._probe_cover_note(state, _LeafState()) is None


@pytest.mark.parametrize("size", [2000, 2001])
def test_r3b_distinguishes_full_page_from_remaining_run(engine, size, caplog):
    instance, _ = engine
    instance._config.cover_notes_enabled = True
    instance._compiled_ignore_message_patterns = [SimpleNamespace(search=lambda text, timeout: "IGNORE ME" in text)]
    rows = [_text("real source", "user"), *([_text("IGNORE ME " * 120, "user")] * (size - 1))]
    ids = _append(instance, rows)
    view = [_text("visible row", "user")]
    boundary, = _append(instance, view)
    state = _probe_state(instance, view, {id(view[0]): boundary})
    with caplog.at_level(logging.INFO):
        note = instance._probe_cover_note(state, _LeafState())
    assert (note is None) is (size == 2000)
    if note:
        assert [sid for _, claims in note.anchored_input for sid in claims] == ids[:1]
    assert not any(line.startswith("LCM store-complete leaf:") for line in caplog.messages)


@pytest.mark.parametrize("where", ["middle", "fresh-tail", "page", "first-open", "second-result"])
def test_a_note_never_contains_part_of_tool_group(engine, where):
    instance, _ = engine
    instance._config.cover_notes_enabled = True
    call, answer = _tagged_segment("crossing")
    plain = [_text(f"hidden {i} " + "x" * 1000, "user") for i in range(2156)]
    if where == "page":
        rows = [*plain[:1999], call, answer, *plain[1999:]]
        view = [_text("visible row", "user")]
    elif where == "second-result":
        rows = [*plain[:1998], call, answer, {**answer, "content": "another answer"}, *plain[1998:]]
        view = [_text("visible row", "user")]
    elif where == "first-open":
        rows = [call, *([_text("IGNORE ME " * 120, "tool")] * 1999), answer, *plain]
        instance._compiled_ignore_message_patterns = [SimpleNamespace(search=lambda text, timeout: "IGNORE ME" in text)]
        view = [_text("visible row", "user")]
    else:
        rows = [*plain[:24], call]
        fresh = _history(8)
        view = [answer, *fresh] if where == "middle" else [answer, *fresh[-2:]]
    ids = _append(instance, rows)
    visible = _append(instance, view)
    state = _probe_state(instance, view, dict(zip(map(id, view), visible)))
    note = instance._probe_cover_note(state, _LeafState())
    if where == "first-open":
        assert note is None
    else:
        assert note
        assert [sid for _, claims in note.anchored_input for sid in claims] == ids[:rows.index(call)]


@pytest.mark.parametrize("rows", [40, 2000])
def test_proven_copies_only_decline_the_probe(engine, rows):
    instance, _ = engine
    instance._config.cover_notes_enabled = True
    originals = [part for i in range(rows//2) for part in _tagged_segment(i)]
    for row in originals[1::2]:
        row["content"] *= 80
    ids = _append(instance, originals)
    instance._dag.add_node(SummaryNode(
        session_id=instance._session_id, summary="Earlier work.", source_ids=ids, source_type="messages",
    ), before_commit=lambda conn, node_id: instance._lifecycle.stage_compaction_publication(
        conn, instance._conversation_id, instance._session_id, node_id, 0, ids,
    ))
    _append(instance, originals)
    view = [_text("visible row", "user")]
    visible, = _append(instance, view)
    state = _probe_state(instance, view, {id(view[0]): visible})
    assert instance._probe_cover_note(state, _LeafState()) is None
    assert state.cover_note_declined_at == ids[-1]


@pytest.mark.parametrize("uid_mode", ["off", "shadow", "on"])
@pytest.mark.parametrize("first_blocked", [False, True])
def test_reordered_shown_occurrence_is_never_a_note_source(engine, uid_mode, first_blocked, monkeypatch):
    instance, _ = engine
    monkeypatch.setenv("LCM_HOST_MESSAGE_UID", uid_mode)
    instance._config.cover_notes_enabled = True
    earlier = _text("out-of-order visible occurrence", "user")
    prefix = [] if first_blocked else [_text("first " + "h" * 16_000, "user")]
    ids = _append(instance, [*prefix, earlier, *_history(20)])
    later = _text("later visible occurrence", "user")
    later_id, = _append(instance, [later])
    state = _probe_state(instance, [later, earlier], {id(later): later_id})
    note = instance._probe_cover_note(state, _LeafState())
    if first_blocked:
        assert note is None
    else:
        assert [sid for _, claims in note.anchored_input for sid in claims] == ids[:1]
        assert note.boundary == ids[1]


def test_note_excludes_the_overlap_with_a_prepared_leaf(engine, monkeypatch):
    instance, _ = engine
    instance._config.cover_notes_enabled = True
    instance._config.background_leaf_prep_enabled = True
    view = _view(instance, 150)
    overlapping = leaf_prep.PreparedLeaf(
        instance._session_id, instance._conversation_id, 0, tuple(range(1, 151)),
        "synthetic", "synthetic", "prepared text", 1, "test-model", 45_000, 10,
    )
    prep = leaf_prep._LEAF_PREP
    key = str(instance._store.db_path), instance._conversation_id
    prep._cache[key] = [overlapping]
    try:
        _compact(instance, view)
        assert _notes(instance)[0].source_ids == list(range(1, 151))
        assert not prep.has_cached_leaf(*key, None)
        ids = [sid for node in instance._dag.get_session_nodes(instance._session_id) for sid in node.source_ids]
        assert len(set(ids)) == len(ids)
    finally:
        prep.discard(key[0])


def test_cover_note_keeps_first_call_admission(engine, monkeypatch):
    instance, _ = engine
    instance._config.cover_notes_enabled = True
    view = _view(instance, 150)
    summarize = instance._summarize_leaf_chunk_with_rescue
    seen = []
    def observe(*args, **kwargs):
        seen.append(instance._foreground_budget.progress)
        return summarize(*args, **kwargs)
    monkeypatch.setattr(instance, "_summarize_leaf_chunk_with_rescue", observe)
    _compact(instance, view)
    assert len(_notes(instance)) == 1
    assert seen == [""]


def test_count_and_weight_share_the_owned_rows(engine):
    instance, _ = engine
    session, chat = instance._session_id, instance._conversation_id
    store = instance._store
    refs = [
        store.append("parent", _text("carried row", "user"), conversation_id=chat),
        store.append(session, _text("eight" + " " * 3, "user"), conversation_id=chat),
        store.append(session, _text("unpublished provisional"), conversation_id="provisional"),
        store.append(session, _text("system message", "system"), conversation_id=chat),
        store.append(session, _text("foreign row"), conversation_id="foreign"),
        store.append(session, _text("visible row", "user"), conversation_id=chat),
    ]
    conn = store.connection
    conn.executemany("UPDATE messages SET token_estimate = ? WHERE store_id = ?", zip((1, 0, 4, 8, 16, 32), refs))
    conn.commit()
    ownership = [("parent", 0, refs[0])], {session: ["provisional"]}
    statements = []
    conn.set_trace_callback(statements.append)
    try:
        assert instance._count_hidden_rows_left(0, {0: refs[-1]}, ownership) == 3
        assert instance._hidden_rows_value(0, refs[-1], ownership, tokens=True) == 7
    finally:
        conn.set_trace_callback(None)
    shared = [sql for sql in statements if "WITH hidden_ranges" in sql]
    assert len(shared) == 2
    count_ids = shared[0].replace("SELECT COUNT(*) FROM (", "SELECT store_id FROM (", 1)
    assert {row[0] for row in conn.execute(count_ids)} == set(refs[:3])


def test_rejected_level3_after_note_returns_the_same_list(engine, monkeypatch):
    instance, _ = engine
    instance._config.cover_notes_enabled = True
    view = _view(instance, 150)
    def rejected(chunk, **kwargs):
        return chunk, count_messages_tokens(chunk), "Synthetic truncation", 3, 0
    monkeypatch.setattr(instance, "_summarize_leaf_chunk_with_rescue", rejected)
    assert _compact(instance, view) is view
    assert len(instance._dag.get_session_nodes(instance._session_id)) == len(_notes(instance)) == 1


@pytest.mark.parametrize(("verb", "minimum"), [("status", 1), ("doctor", 3)])
@pytest.mark.parametrize(("rows", "enabled", "observable"), [
    (100, False, True), (4, False, False), (100, True, False),
])
def test_command_estimates_hidden_tokens_only_while_notes_are_off(
    engine, monkeypatch, verb, minimum, rows, enabled, observable,
):
    instance, _ = engine
    instance._config.cover_notes_enabled = enabled
    _append(instance, _history(50))
    facts = {
        "hidden_only_streak": minimum - 1,
        "hidden_only_last_pass": {"frontier_store_id": 0, "hidden_rows_left": rows},
    }
    monkeypatch.setattr(instance, "_hidden_only_streak_status", lambda: facts)
    assert "LCM_COVER_NOTES_ENABLED" not in command.handle_lcm_command(verb, instance)
    facts["hidden_only_streak"] = minimum
    result = command.handle_lcm_command(verb, instance)
    assert ("LCM_COVER_NOTES_ENABLED" in result) is observable
    if observable:
        assert "About " in result and "hidden tokens" in result and "stored and searchable" in result


@pytest.mark.parametrize("verb", ["status", "doctor"])
@pytest.mark.parametrize("failure", ["read", "threshold"])
def test_command_leaves_the_estimate_out_when_it_cannot_be_made(engine, monkeypatch, verb, failure):
    instance, _ = engine
    instance._config.cover_notes_enabled = False
    _append(instance, _history(50))
    facts = {
        "hidden_only_streak": 3,
        "hidden_only_last_pass": {"frontier_store_id": 0, "hidden_rows_left": 100},
    }
    monkeypatch.setattr(instance, "_hidden_only_streak_status", lambda: facts)
    if failure == "read":
        monkeypatch.setattr(store_complete, "_MESSAGE_WEIGHT", "no_such_column")
    else:
        def refuse(*_args, **_kwargs):
            raise RuntimeError("threshold unavailable")

        monkeypatch.setattr(instance, "_cover_note_threshold", refuse)
    result = command.handle_lcm_command(verb, instance)
    assert result and "LCM_COVER_NOTES_ENABLED" not in result
