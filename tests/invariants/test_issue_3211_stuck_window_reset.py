"""#3211 (I1, I2, I11): an operator can reset precisely one recorded stuck window."""

from copy import deepcopy
import json
import logging
import re
import sqlite3
from types import SimpleNamespace

import pytest

from hermes_lcm import stuck_window
from hermes_lcm.command import handle_lcm_command
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.host_uid_emit import identity_emit_enabled
from hermes_lcm.stuck_window import _candidate_text
from hermes_lcm.tokens import count_messages_tokens
from tests.invariants import test_issue_2819_escape_memo_eviction as field
from tests.invariants import test_issue_2819_trimmed_store as trimmed_store
from tests.invariants.test_issue_2819_escape_memo_eviction import (
    ESCAPED, SETTINGS, TAIL, _field, _later_budget, _retained,
)
from tests.invariants.test_issue_2819_trimmed_store import (
    LINEAGE, _new_turns, _pass, _stalled, _trim_like_older_build,
)
from tests.test_host_uid_shadow import _state_db
from tests.test_issue_1162_escape_v0291 import _audit
from tests.test_issue_1162_retained_escape import _engine, _frontier, _rows
from tests.test_issue_1162_retained_escape import lines as _shared_lines, summaries as _shared_summaries

lines = _shared_lines
summaries = _shared_summaries

COMMAND = "doctor repair stuck-window"
CANDIDATE = "stuck_window_candidate:S"
RESET = "stuck_window_reset:S"
WARNING = "LCM stuck-window reset: "


@pytest.fixture(autouse=True)
def enable_escape(monkeypatch):
    from hermes_lcm.engine import LCMEngine

    monkeypatch.setattr(LCMEngine, "_retained_escape_enabled", True)


@pytest.fixture
def stalled(tmp_path, summaries, lines):
    engine, view, trace = _stalled(tmp_path, lines)
    assert all(reason == LINEAGE for reason, _f in trace)
    try:
        yield engine, view
    finally:
        engine.shutdown()


def _metadata(engine, key):
    return engine._store.read_metadata_json(key)


def test_compaction_stop_names_selected_leaf_refusal(stalled, lines):
    successful, *refusals = [text for _, text in lines if text.startswith("LCM compaction stop:")]
    assert " leaves=1 " in successful and " refused=" not in successful
    assert len(refusals) == 3
    for stop in refusals:
        assert stop.startswith("LCM compaction stop: reason=noop leaves=0 ")
        assert stop.endswith(f' refused="{LINEAGE}"')


def test_refusal_status_tracks_first_time_and_latest_backlog(tmp_path, summaries, lines, monkeypatch):
    times = iter((1_700_000_000, 1_700_000_010, 1_700_000_020))
    monkeypatch.setattr(stuck_window, "time", SimpleNamespace(time=lambda: next(times)))
    seen = []

    def observe(engine, view, logs):
        out, step = _pass(engine, view, logs)
        stop = next(text for _, text in reversed(logs) if text.startswith("LCM compaction stop:"))
        size = int(re.search(r"\bbacklog_tokens=(\d+)", stop)[1])
        seen.append((_metadata(engine, CANDIDATE), size, handle_lcm_command("status", engine)))
        return out, step

    monkeypatch.setattr(trimmed_store, "_pass", observe)
    engine, _, trace = _stalled(tmp_path, lines)
    try:
        assert all(reason == LINEAGE for reason, _ in trace)
        (first, first_size, first_status), _, (third, third_size, third_status) = seen
        assert third_size > first_size > 0
        since = "since 2023-11-14T22:13:20Z"
        assert f"compaction stuck: refused 1 time in a row {since}, about {first_size} tokens wait ({LINEAGE})" in first_status
        assert COMMAND not in first_status
        assert f"compaction stuck: refused 3 times in a row {since}, about {third_size} tokens wait ({LINEAGE})" in third_status
        assert COMMAND in third_status
        assert first["first_time"] == third["first_time"] == 1_700_000_000
        assert third["time"] == 1_700_000_020
        assert (first["backlog_tokens"], third["backlog_tokens"]) == (first_size, third_size)
    finally:
        engine.shutdown()


def test_repeated_compress_on_a_healthy_session_is_not_called_stuck(tmp_path, summaries, lines):
    engine = LCMEngine(config=LCMConfig(database_path=str(tmp_path / "lcm.db")), hermes_home=str(tmp_path))
    try:
        engine.on_session_start("S", platform="cli", context_length=200_000, conversation_id="conv")
        view = [{"role": "system", "content": "sys"}]
        for i in range(200):
            body = " ".join(f"w{i}x{j}" for j in range(60))
            view += [{"role": "user", "content": f"ask {i} {body}", "timestamp": 100.0 + i},
                     {"role": "assistant", "content": f"answer {i} {body}"}]
        engine.ingest(view)
        view = engine.compress(view, current_tokens=160_000)
        engine.note_turn_complete()
        assert len(view) < 40
        for _again in range(3):
            view = engine.compress(view, force=True)
            engine.note_turn_complete()
            assert engine._last_compression_noop_reason == "no eligible raw backlog outside fresh tail"
            assert engine._store.read_metadata_json("stuck_window_candidate:S") is None
            status = handle_lcm_command("status", engine)
            assert "compaction stuck:" not in status and COMMAND not in status
    finally:
        engine.shutdown()


def test_refusal_series_starts_again_after_a_pass_without_one(stalled, lines, monkeypatch):
    engine, view = stalled
    first = _metadata(engine, CANDIDATE)
    with monkeypatch.context() as patch:
        patch.setattr(engine, "_select_leaf_candidate", lambda *_: ("break", None))
        engine.compress(view, force=True)
    assert _metadata(engine, CANDIDATE)["streak"] == 0
    _, step = _pass(engine, view, lines)
    assert step["reason"] == LINEAGE
    again = _metadata(engine, CANDIDATE)
    assert again["streak"] == 1 and again["first_time"] == again["time"] > first["first_time"]


@pytest.mark.parametrize("streak", [1, 3])
def test_older_record_gives_the_series_start_only_when_it_is_the_first(stalled, lines, streak):
    engine, view = stalled
    old = _metadata(engine, CANDIDATE)
    old.pop("first_time", None)
    old.pop("backlog_tokens", None)
    old.update(streak=streak, time=1_700_000_000)
    engine._store.write_metadata_json([CANDIDATE], json.dumps(old))
    _, step = _pass(engine, view, lines)
    assert step["reason"] == LINEAGE
    current = _metadata(engine, CANDIDATE)
    assert current["streak"] == streak + 1
    assert current.get("first_time") == (1_700_000_000 if streak == 1 else None)


def test_refusal_status_is_quiet_for_an_old_record_with_nothing_waiting(stalled):
    """Up to v0.34 a pass with nothing to compact left such a record."""
    engine, _ = stalled
    engine._store.write_metadata_json([CANDIDATE], json.dumps(_metadata(engine, CANDIDATE) | {"backlog_tokens": 0}))
    status = handle_lcm_command("status", engine)
    assert "compaction stuck:" not in status and COMMAND not in status


def test_refusal_status_reads_old_record(stalled):
    engine, _ = stalled
    old = _metadata(engine, CANDIDATE)
    old.pop("first_time", None)
    old.pop("backlog_tokens", None)
    engine._store.write_metadata_json([CANDIDATE], json.dumps(old))
    expected = f"compaction stuck: refused 3 times in a row ({LINEAGE})"
    for command in ("status", "doctor"):
        output = handle_lcm_command(command, engine).splitlines()
        assert expected in output
        assert f"stuck-window repair: run /lcm {COMMAND} to inspect this window" in output


@pytest.mark.parametrize("field", ["session", "conversation", "frontier"])
def test_refusal_status_resets_on_binding_change(stalled, lines, field):
    engine, view = stalled
    assert "compaction stuck: refused 3 times" in handle_lcm_command("status", engine)
    previous = _metadata(engine, CANDIDATE)
    previous[field] = previous[field] - 1 if field == "frontier" else "other"
    previous["first_time"] = 1
    engine._store.write_metadata_json([CANDIDATE], json.dumps(previous))
    hidden = handle_lcm_command("status", engine)
    assert "compaction stuck:" not in hidden and COMMAND not in hidden

    _, step = _pass(engine, view, lines)
    assert step["reason"] == LINEAGE
    current = _metadata(engine, CANDIDATE)
    assert current["streak"] == 1
    assert current["first_time"] == current["time"] > previous["first_time"]


def test_refusal_status_omits_failed_backlog_estimate(stalled, lines, monkeypatch):
    engine, view = stalled
    remember = engine._remember_stuck_window_refusal

    def unavailable(messages):
        raise ValueError("synthetic token count failure")

    def remember_without_size(state):
        with monkeypatch.context() as patch:
            patch.setattr(engine, "_raw_backlog_tokens", unavailable)
            remember(state)

    monkeypatch.setattr(engine, "_remember_stuck_window_refusal", remember_without_size)
    _, step = _pass(engine, view, lines)
    assert step["reason"] == LINEAGE
    stop = next(text for _, text in reversed(lines) if text.startswith("LCM compaction stop:"))
    assert stop.startswith("LCM compaction stop: reason=noop leaves=0 ")
    assert stop.endswith(f' refused="{LINEAGE}"')
    current = _metadata(engine, CANDIDATE)
    assert current["streak"] == 4
    assert "backlog_tokens" not in current
    [line] = [line for line in handle_lcm_command("status", engine).splitlines() if line.startswith("compaction stuck:")]
    assert line.startswith("compaction stuck: refused 4 times in a row since ")
    assert "tokens wait" not in line


@pytest.mark.parametrize("reason", [None, "publication conflict"])
def test_stuck_window_no_candidate_explains_repair_scope(reason):
    assert _candidate_text({"stop_reason": reason} if reason else None) == (
        "Nothing to reset. This repair covers refusals about missing row lineage. "
        "It does not cover a publication conflict (source coverage is not contiguous)."
        + (f" Recorded refusal: {reason}." if reason else "")
    )


def _snapshot(engine):
    """The stored rows and the metadata, without how far the search index has got: it goes on in the background."""
    return _rows(engine), engine._store.connection.execute(
        "SELECT key,value FROM metadata WHERE key != 'fts_tri_through' ORDER BY key"
    ).fetchall()


def _bindings(engine, last):
    """``host_uid_bindings`` up to ``last``, split into the canonical rows and the engine's own minted uids. A
    UID-capable host records those at store_id 0 with kind 'engine' (``_host_uid_record_engine``); others none."""
    found = engine._store.connection.execute(
        "SELECT store_id,kind,proof_kind,uid FROM host_uid_bindings WHERE store_id <= ? ORDER BY store_id,uid",
        (last,),
    ).fetchall()
    minted = [b for b in found if b[0] == 0]
    assert all(b[1] == "engine" for b in minted)
    if not identity_emit_enabled():
        assert minted == []
    return [b for b in found if b[0] > 0], minted


def _dry(engine):
    return handle_lcm_command(COMMAND, engine)


def _arm(engine):
    assert "armed" in handle_lcm_command(COMMAND + " apply", engine).lower()


def _append(engine, view, prefix, stamp):
    view = [*view, *_new_turns(prefix, 1, stamp)]
    engine.ingest(view)
    engine._ingest_cursor = len(view)
    return view


def _warnings(lines):
    return [msg for level, msg in lines if level == logging.WARNING and msg.startswith(WARNING)]


def _held_pass(engine, view, lines):
    engine._start_no_progress_hold("no_progress")
    out, step = _pass(engine, view, lines)
    assert engine._last_compression_status == "sanitized"
    assert engine._last_compress_leaves is None or engine._last_compress_leaves[1] == 0
    return out, step


def test_reset_trimmed_store(stalled, tmp_path, lines):
    engine, view = stalled
    rows, metadata = _snapshot(engine)
    r_ids = [r["store_id"] for r in rows[:ESCAPED]]
    frontier = _frontier(engine)
    boundary = next(r["store_id"] for r in rows if r["store_id"] > frontier)
    canonical, minted = _bindings(engine, r_ids[-1])
    assert [b[:3] for b in canonical] == [(sid, "canonical", "stored_new") for sid in r_ids]
    dry = _dry(engine)
    assert "707" in dry and "endpoints" in dry
    assert f"{r_ids[1]}..{r_ids[-1]}" in dry and f"boundary={boundary}" in dry
    assert _snapshot(engine) == (rows, metadata)
    status = handle_lcm_command("status", engine)
    assert COMMAND in status
    assert "compaction stuck: refused 3 times" in status
    _arm(engine)
    view, step = _pass(engine, view, lines)
    assert step["frontier"] > frontier
    status = handle_lcm_command("status", engine)
    assert "compaction stuck:" not in status and COMMAND not in status
    assert _metadata(engine, CANDIDATE) is None
    assert engine._last_compress_leaves[1] >= 1
    assert view[0]["content"].count("[R0001]") == 1
    assert not any("[R0002]" in m.get("content", "") for m in view)
    assert _rows(engine) == rows
    assert len(_warnings(lines)) == 1
    after, minted_after = _bindings(engine, r_ids[-1])
    assert after == canonical and set(minted) <= set(minted_after)

    budget = engine._config.leaf_chunk_tokens
    engine.shutdown()
    fresh = _engine(tmp_path, False, **SETTINGS)
    try:
        fresh._config.leaf_chunk_tokens = fresh._config.dynamic_leaf_chunk_max = budget
        later = []
        for i in range(5):
            view = _append(fresh, view, f"A{i}-", 90_000.0 + i * 10)
            view, step = _pass(fresh, view, lines)
            later.append(step["reason"])
        assert LINEAGE not in later
        assert _frontier(fresh) > frontier
        assert len(_rows(fresh)) == len(rows) + 10
        _audit(fresh)
        assert _bindings(fresh, r_ids[-1])[0] == canonical
        for i, sid in enumerate(r_ids, 1):
            assert any(r["store_id"] == sid for r in fresh._store.search(f"R{i:04d}"))
        assert len(_warnings(lines)) == 1
    finally:
        fresh.shutdown()


def test_refusal_scan_does_not_load_history(stalled, monkeypatch):
    from hermes_lcm import stuck_window

    engine, view = stalled
    candidate = _metadata(engine, CANDIDATE)
    original = candidate["originals"][0]
    with engine._store.atomic():
        conn = engine._store.connection
        conn.execute("UPDATE messages SET observed_at=NULL WHERE store_id=?", (original,))
        conn.execute("DELETE FROM metadata WHERE key=?", (CANDIDATE,))
    view = [view[0], {k: v for k, v in view[1].items() if k != "timestamp"}, *view[2:]]
    limits = []
    get_range = engine._store.get_range
    boundary_map = {id(view[ESCAPED]): candidate["boundary"]}

    def count_range(session_id, start_id=0, end_id=None, limit=1000, **kwargs):
        limits.append(limit)
        return get_range(session_id, start_id, end_id, limit, **kwargs)

    monkeypatch.setattr(engine._store, "get_range", count_range)
    refusal = stuck_window.ResetPass.for_view(engine, view, view, ())
    refusal.full_map = boundary_map
    refusal.remember_refusal()
    assert all(limit <= len(candidate["originals"]) + 4 for limit in limits), limits
    recorded = _metadata(engine, CANDIDATE)
    assert recorded.get("originals") == candidate["originals"], (recorded, limits)

    def unexpected_proof(*args, **kwargs):
        pytest.fail("the same refused window should reuse its candidate")

    with monkeypatch.context() as spy:
        spy.setattr(stuck_window, "_prove", unexpected_proof)
        repeated = stuck_window.ResetPass.for_view(engine, view, view, ())
        repeated.full_map = boundary_map
        repeated.remember_refusal()
    repeated_candidate = _metadata(engine, CANDIDATE)
    assert repeated_candidate["streak"] == recorded["streak"] + 1
    assert repeated_candidate["originals"] == recorded["originals"]


def test_refusal_scan_queries_only_candidate_leaf_sources(tmp_path, summaries, lines, monkeypatch):
    from hermes_lcm.dag import SummaryNode
    from hermes_lcm.stuck_window import ResetPass

    padding = 20_000
    make_engine = field._engine

    def reserve_history_ids(*args, **kwargs):
        engine = make_engine(*args, **kwargs)
        with engine._store.atomic():
            engine._store.connection.execute("INSERT INTO sqlite_sequence VALUES ('messages', ?)", (padding,))
        return engine

    monkeypatch.setattr(field, "_engine", reserve_history_ids)
    engine, view, trace = _stalled(tmp_path, lines)
    try:
        assert all(reason == LINEAGE for reason, _ in trace)
        candidate = _metadata(engine, CANDIDATE)
        dry_before = _dry(engine)
        assert "707 matched copies" in dry_before
        history_ids = list(range(1, padding + 1))
        with engine._store.atomic():
            engine._store.connection.executemany(
                "INSERT INTO messages (store_id, session_id, conversation_id, role, content, timestamp, observed_at) "
                "VALUES (?, 'S', 'conv', 'user', 'Synthetic history', ?, ?)",
                [(sid, -sid, -sid) for sid in history_ids],
            )
            engine._store.connection.execute("DELETE FROM metadata WHERE key=?", (CANDIDATE,))
        engine._dag.add_node(SummaryNode(session_id="S", depth=0, summary="Summarized history",
                                        source_ids=history_ids, source_type="messages"))

        carrier_ids = {sid for node in candidate["carrier_nodes"]
                       for sid in engine._dag.source_message_ids(node, limit=candidate["frontier"])}
        history_reads, candidate_reads = [], []
        get_history = engine._dag.get_leaf_sources_through

        def watch_history(session, frontier):
            history_reads.append(session)
            return get_history(session, frontier)

        monkeypatch.setattr(engine._dag, "get_leaf_sources_through", watch_history)
        if get_candidates := getattr(engine._dag, "covered_leaf_source_ids", None):
            def watch_candidates(session, store_ids):
                candidate_reads.append((session, list(store_ids)))
                return get_candidates(session, store_ids)

            monkeypatch.setattr(engine._dag, "covered_leaf_source_ids", watch_candidates)

        refusal = ResetPass.for_view(engine, view, view, ())
        refusal.full_map = {id(view[ESCAPED]): candidate["boundary"]}
        refusal.remember_refusal()
        assert not history_reads
        [(session, requested_ids)] = candidate_reads
        assert session == "S"
        assert set(requested_ids) == set(candidate["originals"]) | carrier_ids
        assert len(requested_ids) <= 2 * len(candidate["originals"]) + len(carrier_ids)
        assert _dry(engine) == dry_before
    finally:
        engine.shutdown()


@pytest.mark.parametrize("shape", [
    "tool_pair", "empty_calls", "list_content", "externalized", "externalized_changed",
    "stored_name", "host_only_name",
])
def test_reset_real_window_shapes(tmp_path, summaries, lines, shape):
    from hermes_lcm.externalize import extract_externalized_ref, load_externalized_payload

    fields = {8: {}}
    if shape == "empty_calls":
        fields[8] = {"role": "assistant", "tool_calls": []}
    elif shape == "list_content":
        fields[8] = {"content": [{"text": "[R0008] résumé", "type": "text"}]}
    else:
        fields[8] = {"role": "assistant", "tool_calls": [{
            "id": "call-R8", "type": "function", "function": {"name": "lookup", "arguments": "{}"},
        }]}
        fields[9] = {"role": "tool", "tool_call_id": "call-R8"}
        if shape.startswith("externalized"):
            fields[9]["content"] = "[R0009] " + "synthetic output " * 800
        if shape == "stored_name":
            fields[9].update(name="lookup", tool_name="lookup")

    engine, view = _field(tmp_path, retained_overrides=fields)
    try:
        rows = _rows(engine)
        originals = {i: rows[i - 1] for i in fields}
        if shape == "empty_calls":
            assert originals[8]["tool_calls"] is None
        elif shape == "list_content":
            assert originals[8]["content"] == json.dumps(fields[8]["content"], ensure_ascii=False, sort_keys=True)
        else:
            assert originals[8]["tool_calls"] == fields[8]["tool_calls"]
            assert originals[9]["tool_call_id"] == fields[9]["tool_call_id"]
            assert originals[9]["tool_name"] == fields[9].get("tool_name")
        if shape.startswith("externalized"):
            assert len(fields[9]["content"]) > engine._config.large_output_externalization_threshold_chars
            ref = extract_externalized_ref(originals[9]["content"])
            assert ref
            payload = load_externalized_payload(ref, config=engine._config, hermes_home=str(tmp_path))
            assert payload["content"] == fields[9]["content"]

        view, first = _pass(engine, view, lines)
        assert first["escaped"] == ESCAPED
        assert {row["store_id"] for row in originals.values()} <= {
            sid for _, _, sid in engine._dag.get_leaf_sources_through("S", _frontier(engine))
        }
        _later_budget(engine, view)
        _trim_like_older_build(engine)
        view = [*view, *_new_turns("N", TAIL // 2, 10_000.0)]
        engine.ingest(view)
        engine._ingest_cursor = len(view)
        if shape == "stored_name":
            # A host copy can spell the persisted tool_name as name.
            view[8] = {key: value for key, value in view[8].items() if key != "tool_name"}
        elif shape == "host_only_name":
            view[8] = {**view[8], "name": "lookup"}
        elif shape == "externalized_changed":
            view[8] = {**view[8], "content": fields[9]["content"][:-1] + "!"}
        copies = [view[i - 1] for i in fields]
        assert [row["message_uid"] for row in copies] == [f"retained-{i:04d}" for i in fields]
        if shape.startswith("externalized"):
            assert copies[1]["content"].startswith("[R0009]")
        view, step = _pass(engine, view, lines)
        assert step["reason"] == LINEAGE
        before = _snapshot(engine)
        dry = _dry(engine)
        assert _snapshot(engine) == before
        if shape in {"externalized_changed", "host_only_name"}:
            assert "lossy" in dry
            assert "nothing to reset" in handle_lcm_command(COMMAND + " apply", engine).lower()
            assert _snapshot(engine) == before
            assert all(copy in view for copy in copies)
            assert not _warnings(lines)
            return
        assert "707 matched copies" in dry
        _arm(engine)
        out, applied = _pass(engine, view, lines)
        assert applied["frontier"] > step["frontier"]
        assert len(_warnings(lines)) == 1
        assert all(copy not in out for copy in copies)
        assert _rows(engine) == before[0]
    finally:
        engine.shutdown()


def test_a_no_stall(tmp_path, summaries):
    engine = _engine(tmp_path, False, **SETTINGS)
    try:
        before = _snapshot(engine)
        assert "nothing to reset" in _dry(engine).lower()
        assert "nothing to reset" in handle_lcm_command(COMMAND + " apply", engine).lower()
        assert _snapshot(engine) == before
    finally:
        engine.shutdown()


@pytest.mark.parametrize(("shape", "reason"), [
    ("b_missing", "no_stored_original"),
    ("c_two_copies", "ambiguous_occurrence"),
    ("d_same_object", "repeated_object"),
    ("e_not_source", "not_a_leaf_source"),
    ("l_before_boundary", "no_stored_original"),
    ("q_model_switch", "lossy"),
    ("q_api_content", "lossy"),
    ("r_redacted_args", "lossy"),
    ("s_anchor_replay", "ambiguous_occurrence"),
    ("s_no_uid", "ambiguous_occurrence"),
])
def test_unqualified_runs_are_kept(stalled, lines, monkeypatch, shape, reason):
    engine, view = stalled
    _arm(engine)
    view = list(view)
    row = view[2]
    # Modify only the replay input or the stored witness for the selected occurrence.
    if shape == "c_two_copies":
        view.insert(2, dict(row))
    elif shape == "d_same_object":
        view.insert(2, row)
    elif shape == "e_not_source":
        sources = engine._dag.covered_leaf_source_ids
        monkeypatch.setattr(engine._dag, "covered_leaf_source_ids", lambda *args: sources(*args) - {3})
    elif shape == "l_before_boundary":
        # With an id, as Hermes sends it. Without one the new row in front of it would count as part of a new turn (#1525).
        twin = {"role": "user", "content": "[U] shared unmapped twin", "timestamp": 97_000.0, "message_uid": "twin-U"}
        view.append(twin)
        engine.ingest(view)
        unmapped = {**twin, "timestamp": 19.25, "message_uid": "unmapped-U"}
        view.insert(ESCAPED, unmapped)
    elif shape == "q_model_switch":
        note = "[Note: model was just switched from qwen3.8 to kimi-k3 via router.]\n\n"
        view[2] = {**row, "content": note + row["content"]}
        assert engine._message_replay_identity(row) == engine._message_replay_identity(view[2])
    elif shape == "q_api_content":
        view[2] = {**row, "api_content": [{"type": "text", "text": "additional host bytes"}]}
    elif shape == "r_redacted_args":
        from hermes_lcm.ingest_protection import redact_sensitive_value

        row_id = 500
        calls = [{"id": "call-R500", "type": "function",
                  "function": {"name": "example", "arguments": '{"password":"sample-007"}'}}]
        engine._config.sensitive_patterns_enabled = True
        engine._config.sensitive_patterns = ["password_assignment"]
        redacted = redact_sensitive_value(calls, engine._config, parse_json_strings=True)
        changed = deepcopy(calls)
        changed[0]["function"]["arguments"] = '{"password":"sample-008"}'
        assert redacted != calls and redacted == redact_sensitive_value(
            changed, engine._config, parse_json_strings=True)
        engine._store.connection.execute(
            "UPDATE messages SET role='assistant', tool_calls=? WHERE store_id=?", (json.dumps(redacted), row_id)
        )
        engine._store.connection.commit()
        key = engine._replay_snapshot_metadata_key("retained_escape")
        memo = _metadata(engine, key)
        digest = engine._retained_escape_digest(engine._message_replay_identity(
            engine._store.get(row_id), stored_row=True))
        memo.append({"store_id": row_id, "identity_sha256": digest})
        engine._store.write_metadata_json([key], json.dumps(memo))
        engine._retained_escape_memos = {}
        view[row_id - 1] = {**view[row_id - 1], "role": "assistant", "tool_calls": changed}
    elif shape == "s_anchor_replay":
        engine._store.connection.execute(
            "UPDATE host_uid_bindings SET proof_kind='anchor_replay' WHERE store_id=3"
        )
        engine._store.connection.commit()
    elif shape == "s_no_uid":
        view[2] = {k: v for k, v in row.items() if k != "message_uid"}
    else:
        view.insert(2, {"role": "user", "content": "unmapped and unseen", "timestamp": 1.25})
    engine._ingest_cursor = len(view)
    before = len(_warnings(lines))
    out, step = _pass(engine, view, lines)
    assert LINEAGE == step["reason"]
    assert row["content"] in out[2]["content"] or row["content"] in out[3]["content"]
    assert len(_warnings(lines)) == before
    assert reason in _dry(engine)
    if shape == "l_before_boundary":
        assert _metadata(engine, CANDIDATE)["stop_position"] == ESCAPED
        assert out[ESCAPED] == unmapped and out[-1] == twin


def test_f_g_fresh_tail_and_new_identical_occurrence(stalled, lines):
    engine, view = stalled
    _arm(engine)
    twin = {**_retained(2), "message_uid": "new-uid", "timestamp": 95_000.0}
    view = [*view, twin]
    engine.ingest(view)
    engine._ingest_cursor = len(view)
    before = _rows(engine)
    fresh = view[engine._fresh_tail_start(view):]
    out, step = _pass(engine, view, lines)
    assert step["reason"] != LINEAGE and len(_warnings(lines)) == 1
    assert out[-len(fresh):] == fresh
    assert _rows(engine) == before
    assert sum(r["content"] == twin["content"] for r in before) == 2
    _pass(engine, out, lines)
    assert _metadata(engine, RESET)["state"] == "done"


def test_h_second_apply_is_a_noop(stalled):
    engine, _ = stalled
    _arm(engine)
    before = _snapshot(engine)
    assert "already pending" in handle_lcm_command(COMMAND + " apply", engine)
    assert _snapshot(engine) == before


def test_armed_reset_survives_reopen(stalled, tmp_path, lines):
    engine, view = stalled
    frontier = _frontier(engine)
    budget = engine._config.leaf_chunk_tokens
    _arm(engine)
    engine.shutdown()
    fresh = _engine(tmp_path, False, **SETTINGS)
    try:
        fresh._config.leaf_chunk_tokens = fresh._config.dynamic_leaf_chunk_max = budget
        out, step = _pass(fresh, view, lines)
        assert step["frontier"] > frontier and out != view
        assert len(_warnings(lines)) == 1
        assert _metadata(fresh, RESET)["state"] == "applied_pending_adoption"
    finally:
        fresh.shutdown()


def test_apply_ignores_orphan_pending_record(stalled):
    engine, _ = stalled
    _arm(engine)
    orphan = {**_metadata(engine, RESET), "conversation": "other-conversation"}
    engine._store.write_metadata_json([RESET], json.dumps(orphan))
    _arm(engine)
    record = _metadata(engine, RESET)
    assert (record["session"], record["conversation"], record["state"]) == ("S", "conv", "armed")
    assert record["history"] == []


def test_i_no_entry_and_switch_off(stalled, lines):
    engine, view = stalled
    out, step = _pass(engine, view, lines)
    assert step["reason"] == LINEAGE and out == view
    _arm(engine)
    before = _metadata(engine, RESET)
    engine._stuck_window_reset_enabled = False
    assert "nothing to reset" in _dry(engine).lower()
    out, step = _pass(engine, view, lines)
    assert step["reason"] == LINEAGE and out == view and not _warnings(lines)
    assert _metadata(engine, RESET) == before

    # A product frontier advance spends the recorded refusal without another pass.
    engine._stuck_window_reset_enabled = True
    engine._lifecycle.advance_frontier("conv", "S", _frontier(engine) + 1)
    assert _metadata(engine, CANDIDATE) is None


def test_j_o_no_leaf_restores_input_and_expires(stalled, lines, monkeypatch):
    engine, view = stalled
    _arm(engine)
    frontier = _frontier(engine)
    with monkeypatch.context() as patch:
        patch.setattr(engine, "_select_leaf_candidate", lambda *_: ("break", None))
        for attempts in range(1, 4):
            out, step = _pass(engine, view, lines)
            assert out is view and step["frontier"] == frontier
            assert _metadata(engine, RESET)["attempts"] == attempts
    assert _metadata(engine, RESET)["state"] == "expired"
    assert len(_warnings(lines)) == 3
    assert any("reset expired after 3" in text for _, text in lines)
    assert _metadata(engine, CANDIDATE) is None
    assert _pass(engine, view, lines)[1]["reason"] == LINEAGE


def test_held_passes_leave_armed_attempts_for_selection(stalled, lines):
    engine, view = stalled
    _arm(engine)
    armed = _metadata(engine, RESET)
    assert (armed["attempts"], armed["state"]) == (0, "armed")
    frontier = _frontier(engine)
    for _ in range(3):
        out, step = _held_pass(engine, view, lines)
        assert out == view and step["frontier"] == frontier
    assert _metadata(engine, RESET) == armed
    _, step = _pass(engine, view, lines)
    assert step["frontier"] > frontier
    record = _metadata(engine, RESET)
    assert (record["attempts"], record["state"]) == (1, "applied_pending_adoption")
    assert not any("reset expired" in text for _, text in lines)


def test_held_pass_preserves_status_refusal_streak(stalled, lines, monkeypatch):
    engine, view = stalled
    with monkeypatch.context() as patch:
        patch.setattr(engine, "_select_leaf_candidate", lambda *_: ("break", None))
        _pass(engine, view, lines)
    assert _metadata(engine, CANDIDATE)["streak"] == 0
    assert _pass(engine, view, lines)[1]["reason"] == LINEAGE
    assert _metadata(engine, CANDIDATE)["streak"] == 1
    _held_pass(engine, view, lines)
    for _ in range(2):
        assert _pass(engine, view, lines)[1]["reason"] == LINEAGE
    assert _metadata(engine, CANDIDATE)["streak"] == 3
    assert COMMAND in handle_lcm_command("status", engine)


@pytest.mark.parametrize("retry", [False, True], ids=["publication", "retry"])
def test_third_attempt_success_can_be_adopted(stalled, lines, monkeypatch, retry):
    engine, view = stalled
    _arm(engine)
    frontier = _frontier(engine)
    with monkeypatch.context() as patch:
        patch.setattr(engine, "_select_leaf_candidate", lambda *_: ("break", None))
        for _ in range(1 if retry else 2):
            assert _pass(engine, view, lines)[0] is view
    if retry:
        engine._config.leaf_chunk_tokens = engine._config.dynamic_leaf_chunk_max = 1
        _, published = _pass(engine, view, lines)
        assert published["frontier"] > frontier
        engine.record_rejected_compaction()
        engine.note_turn_complete()
    out, step = _pass(engine, view, lines)
    assert step["frontier"] > frontier
    if retry:
        assert step["frontier"] == published["frontier"]
    assert out != view
    record = _metadata(engine, RESET)
    assert (record["attempts"], record["state"]) == (3, "applied_pending_adoption")
    _held_pass(engine, view, lines)
    assert _metadata(engine, RESET) == record
    _held_pass(engine, out, lines)
    assert _metadata(engine, RESET)["state"] == "done"
    assert not any("reset expired" in text for _, text in lines)


def test_k_session_isolation(stalled, lines, tmp_path):
    engine, view = stalled
    _arm(engine)
    pending = _metadata(engine, RESET)
    refusal = handle_lcm_command(
        COMMAND + " apply", engine, session_context_present=True,
        session_profile="profile", engine_profile="profile", context_session_id="S2",
        context_conversation_id="conv",
    )
    assert refusal == (
        "The command could not prove ownership of this session's LCM engine; retry after the session has started. "
        "Run the command inside the chat itself; a separate process is not bound to the session."
    )
    _state_db(tmp_path, [("S", None, None), ("S2", None, None)])
    engine.on_session_start("S2", platform="cli", context_length=200_000, conversation_id="conv")
    assert "nothing to reset" in _dry(engine).lower()
    _pass(engine, view, lines)
    assert _metadata(engine, RESET) == pending and not _warnings(lines)


def test_l2_unmapped_row_cannot_borrow_tail_id(stalled, lines, monkeypatch, summaries):
    engine, view = stalled
    _arm(engine)
    engine._config.background_leaf_prep_enabled = True

    def unexpected_promotion(*_args, **_kwargs):
        pytest.fail("the reset must summarize fresh instead of matching a prepared leaf")

    monkeypatch.setattr(engine, "_match_prepared_leaf", unexpected_promotion)
    before_summaries = len(summaries)
    twin = {"role": "user", "content": "[T] raw twin without timestamp"}
    view = [*view, twin]
    engine.ingest(view)
    engine._ingest_cursor = len(view)
    view.insert(ESCAPED + 1, dict(twin))
    engine._ingest_cursor = len(view)
    twin_id = _rows(engine)[-1]["store_id"]
    out, step = _pass(engine, view, lines)
    assert step["reason"] != LINEAGE
    assert len(_warnings(lines)) == 1
    assert len(summaries) == before_summaries + 1
    assert sum(row == twin for row in out) == 2, "both U and T need their own durability evidence before removal"
    assert twin_id not in {hit[2] for hit in engine._dag.get_leaf_sources_through("S", twin_id)}


@pytest.mark.parametrize("same_digest", [False, True])
def test_m_changed_window_cancels(stalled, lines, same_digest):
    engine, view = stalled
    _arm(engine)
    if same_digest:
        # Model a previously recorded interior swap invisible to replay digests.
        # Keep every other field identical so the real scan must reject on ordered originals.
        recorded = _metadata(engine, RESET)
        recorded["originals"][1:3] = reversed(recorded["originals"][1:3])
        engine._store.write_metadata_json([RESET], json.dumps(recorded))
        changed = view
    else:
        changed = [*view[:2], view[3], view[2], *view[4:]]
    _pass(engine, changed, lines)
    assert not _warnings(lines)
    field = "originals" if same_digest else "digests"
    assert any(f"recorded refusal ({field})" in text for _, text in lines)
    assert _metadata(engine, CANDIDATE) is None


@pytest.mark.parametrize("cached_corrupt", [False, True])
def test_n_memo_error_fails_closed(stalled, lines, monkeypatch, cached_corrupt):
    engine, view = stalled
    _arm(engine)
    key = engine._replay_snapshot_metadata_key("retained_escape")
    engine._retained_escape_memos = {}
    if cached_corrupt:
        engine._store.write_metadata_json([key], "{")
        assert engine._retained_escape_memo() == {}
    else:
        read = engine._store.read_metadata_json

        def failing(name):
            if name == key:
                raise sqlite3.OperationalError("synthetic memo read failure")
            return read(name)

        monkeypatch.setattr(engine._store, "read_metadata_json", failing)
    out, _step = _pass(engine, view, lines)
    assert out == view and not _warnings(lines)


@pytest.mark.parametrize("held", [False, True], ids=["immediate", "after-hold"])
def test_p_host_rejection_reuses_publication_then_adopts(stalled, lines, held):
    engine, view = stalled
    _arm(engine)
    engine._config.leaf_chunk_tokens = engine._config.dynamic_leaf_chunk_max = 1
    frontier = _frontier(engine)
    out, step = _pass(engine, view, lines)
    assert step["frontier"] > frontier and out != view
    published = step["frontier"]
    record = _metadata(engine, RESET)
    assert record["state"] == "applied_pending_adoption" and record["publication_frontier"] == published
    assert engine._dag.get_node(record["node"]) is not None
    engine.record_rejected_compaction()
    engine.note_turn_complete()
    if held:
        held_out, step = _held_pass(engine, view, lines)
        assert held_out == view and step["frontier"] == published
        assert _metadata(engine, RESET) == record
    retry, step = _pass(engine, view, lines)
    assert step["frontier"] == published
    assert not any("[R0002]" in m.get("content", "") for m in retry), lines[-12:]
    assert len(_warnings(lines)) == 2
    assert not any("reset adopted" in text for _, text in lines)
    assert _metadata(engine, RESET) == {**record, "attempts": 2}
    _pass(engine, retry, lines)
    assert _metadata(engine, RESET)["state"] == "done"
    assert sum("reset adopted" in text for _, text in lines) == 1


def test_rejected_reset_retry_drops_committed_sources(stalled, lines):
    engine, view = stalled
    _arm(engine)
    before = _rows(engine)
    tail = view[engine._fresh_tail_start(view):]
    out, first = _pass(engine, view, lines)
    record = _metadata(engine, RESET)
    sources = set(engine._dag.get_node(record["node"]).source_ids)
    assert record["boundary"] in sources and len(sources) >= 6
    covered = {row["content"] for row in before if row["store_id"] in sources}
    assert covered.isdisjoint(row["content"] for row in tail)
    assert covered.isdisjoint(row["content"] for row in out)

    engine.record_rejected_compaction()
    engine.note_turn_complete()
    retry, step = _pass(engine, view, lines)
    assert step["frontier"] == first["frontier"]
    assert covered.isdisjoint(row["content"] for row in retry)
    summary = f"(d0, node {record['node']})]"
    assert sum(row["content"].count(summary) for row in retry) == 1
    assert retry[-len(tail):] == out[-len(tail):] == tail
    assert _rows(engine) == before


def test_t_spent_candidate_is_not_offered(stalled, lines):
    engine, view = stalled
    _arm(engine)
    view, _ = _pass(engine, view, lines)
    _pass(engine, view, lines)
    before = _snapshot(engine)
    assert "nothing to reset" in _dry(engine).lower()
    assert "nothing to reset" in handle_lcm_command(COMMAND + " apply", engine).lower()
    assert _snapshot(engine) == before


def test_forced_reset_retry_flags_a_fitting_recovery_floor(stalled, lines, monkeypatch):
    engine, view = stalled
    _arm(engine)
    _, published = _pass(engine, view, lines)
    engine.record_rejected_compaction()
    engine.note_turn_complete()
    newest = next(row for row in reversed(view) if row["role"] == "user")
    engine._config.max_assembly_tokens = 100_000
    cap = 100
    monkeypatch.setattr(engine, "_overflow_recovery_assembly_cap", lambda **kwargs: cap)
    assemble = engine._assemble_context

    # Inject loss in the ordinary assembly while leaving the reset and recovery paths real.
    def summary_only_on_first_assembly(*args, **kwargs):
        if kwargs.get("assembly_cap_override") == cap and not kwargs.get("stub_over_cap_tool_results"):
            assert engine._compress_forced_overflow is True
            return [{"role": "user", "content": "[Recent Summary] only", "display_metadata": {"model_only": True}}]
        return assemble(*args, **kwargs)

    monkeypatch.setattr(engine, "_assemble_context", summary_only_on_first_assembly)
    result = engine.compress(view, current_tokens=500_000, bypass_cooldown=True)

    assert newest["content"] in [row["content"] for row in result if row["role"] == "user"], result
    assert _frontier(engine) == published["frontier"]
    assert engine._last_compression_status == "sanitized"
    assert engine._recovery_floor_shortfall is True
    assert count_messages_tokens(result) <= cap
    assert engine.get_status()["overflow_recovery_failed"] is True
