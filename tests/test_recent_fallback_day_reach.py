"""Fallback metadata must fit around the sections main already returns."""

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from hermes_lcm import recent, tools
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryDAG, SummaryNode
from hermes_lcm.engine import LCMEngine
from hermes_lcm.rollup_store import RollupStore
from hermes_lcm.store import MessageStore
from hermes_lcm.tools import lcm_expand, lcm_recent


DAY = datetime(2026, 7, 15, tzinfo=timezone.utc)


@pytest.fixture
def recent_parts(tmp_path):
    db_path = tmp_path / "recent.db"
    store = MessageStore(db_path)
    dag = SummaryDAG(db_path)
    rollups = RollupStore(db_path)
    try:
        engine = SimpleNamespace(
            _config=LCMConfig(database_path=str(db_path), temporal_rollups_enabled=True),
            _dag=dag,
            _store=store,
            current_session_id="recent-session",
        )
        yield engine, rollups
    finally:
        rollups.close()
        dag.close()
        store.close()


def _add_leaf(engine, when, content, *, session_id=None):
    timestamp = when.timestamp()
    session_id = session_id or engine.current_session_id
    source_id = engine._store.append(
        session_id,
        {"role": "user", "content": content, "timestamp": timestamp},
    )
    return engine._dag.add_node(
        SummaryNode(
            session_id=session_id,
            depth=0,
            summary=content,
            token_count=len(content.split()),
            source_token_count=2,
            source_ids=[source_id],
            source_type="messages",
            created_at=timestamp,
            earliest_at=timestamp,
            latest_at=timestamp,
        )
    )


def _recent_day(engine, rollups):
    rollups.drain_invalidations()
    raw = lcm_recent({"period": f"date:{DAY.date()}"}, engine=engine)
    result = json.loads(raw)
    assert result.get("mode") == "leaf_summary_fallback", result
    assert len(raw) <= result["char_limit"]
    return result


def _returned_ids(result):
    return {section["node_id"] for section in result["sections"]}


def _main_recent_response(engine, args, monkeypatch):
    # Use the same tool path and frontier, with main's fallback serializer.
    with monkeypatch.context() as patch:
        patch.setattr(
            recent, "_bounded_recent_fallback_json",
            lambda response, sections, *_: recent._bounded_recent_json(response, sections),
        )
        return lcm_recent(args, engine=engine)


def _assert_note(note):
    assert "lcm_expand(node_id=..., session_id=...)" in note
    assert "total_sections" in note
    assert "returned_sections" in note
    assert "more sections" in note


def _use_finalized_session(engine, previous="recent-finalized"):
    engine.current_conversation_id = "recent-conversation"
    engine._lifecycle = SimpleNamespace(
        get_by_conversation=lambda _: SimpleNamespace(
            current_session_id=engine.current_session_id,
            last_finalized_session_id=previous,
        )
    )
    return previous


@pytest.mark.xfail(strict=True, reason="listing the rest of a wide window: issue 3286")
def test_day_response_makes_every_long_section_reachable(recent_parts):
    engine, rollups = recent_parts
    expected_ids = {
        _add_leaf(engine, DAY + timedelta(hours=hour), "x" * 4000)
        for hour in range(1, 10)
    }

    result = _recent_day(engine, rollups)

    assert _returned_ids(result) | set(result.get("omitted_node_ids", [])) == expected_ids


def test_day_total_counts_sections_beyond_the_default_limit(recent_parts):
    engine, rollups = recent_parts
    ids = [
        _add_leaf(engine, DAY + timedelta(hours=hour), f"zindle {hour}")
        for hour in range(1, 13)
    ]

    result = _recent_day(engine, rollups)

    assert result["total_sections"] == 12
    assert result["returned_sections"] == 10
    assert result["truncated"] is True
    assert [section["node_id"] for section in result["sections"]] == ids[:1:-1]
    assert all(not section["content_truncated"] for section in result["sections"])
    _assert_note(result["shortened_sections_note"])


def test_day_response_excludes_adjacent_days(recent_parts):
    engine, rollups = recent_parts
    _add_leaf(engine, DAY - timedelta(hours=1), "quorv before")
    inside_id = _add_leaf(engine, DAY + timedelta(hours=12), "zindle inside")
    _add_leaf(engine, DAY + timedelta(days=1), "quorv after")

    result = _recent_day(engine, rollups)

    assert _returned_ids(result) == {inside_id}


@pytest.mark.parametrize("finalized", [False, True], ids=["current", "finalized"])
def test_expand_opens_shortened_sections(recent_parts, monkeypatch, finalized):
    engine, rollups = recent_parts
    session_id = _use_finalized_session(engine) if finalized else engine.current_session_id
    content = '"zindle"\n' * 440
    for hour in range(1, 10):
        _add_leaf(engine, DAY + timedelta(hours=hour), content, session_id=session_id)
    rollups.drain_invalidations()

    args = {"period": f"date:{DAY.date()}"}
    raw = lcm_recent(args, engine=engine)
    result = json.loads(raw)
    shortened = result["sections"][-1]
    assert len(raw) <= result["char_limit"]
    assert shortened == json.loads(_main_recent_response(engine, args, monkeypatch))["sections"][-1]
    assert shortened["content_truncated"] is True
    assert shortened["session_id"] == session_id
    assert content.startswith(shortened["content"])

    expanded = json.loads(lcm_expand(
        {"node_id": shortened["node_id"], "session_id": shortened["session_id"]}, engine=engine,
    ))
    assert expanded["node_id"] == shortened["node_id"]
    assert expanded["session_id"] == session_id
    assert [message["content"] for message in expanded["expanded"]] == [content]


@pytest.mark.parametrize(
    "count, size, limit, returned, has_note",
    [
        pytest.param(9, 4000, 10, 5, False, id="9-long"),
        pytest.param(150, 2000, 200, 9, False, id="150-week"),
        pytest.param(800, 2100, 10, 9, False, id="800-summaries"),
        pytest.param(200, 1, 200, 102, False, id="102-tiny-returned"),
        pytest.param(12, 1700, 10, 10, True, id="12-medium"),
    ],
)
def test_wide_window_preserves_main_sections(
    recent_parts, monkeypatch, count, size, limit, returned, has_note,
):
    engine, rollups = recent_parts
    period = f"date:{DAY.date()}"
    if count == 150:
        previous = _use_finalized_session(engine)
        parse_period = recent.parse_recent_period
        monkeypatch.setattr(recent, "parse_recent_period", lambda value: parse_period(value, now=DAY))
        period = "7d"
    elif count == 800:
        previous = _use_finalized_session(engine, "01234567-89ab-cdef-0123-456789abcdef")
    else:
        previous = engine.current_session_id

    for index in range(count, 0, -1):
        offset = timedelta(hours=13 - count + index) if count == 150 else timedelta(seconds=index)
        # Fill the main response in the 800-summary case.
        extra = 990 if count == 800 and index == count else 0
        _add_leaf(
            engine, DAY + offset, "x" * (size + extra),
            session_id=previous if index % 2 else engine.current_session_id,
        )
    rollups.drain_invalidations()

    args = {"period": period, "limit": limit}
    main_raw = _main_recent_response(engine, args, monkeypatch)
    main = json.loads(main_raw)
    raw = lcm_recent(args, engine=engine)
    result = json.loads(raw)

    assert len(raw) <= main["char_limit"]
    assert main["total_sections"] == min(count, limit)
    assert main["returned_sections"] == returned
    assert result["sections"] == main["sections"]
    expected = {**main, "total_sections": count, "truncated": True}
    if has_note:
        note = result["shortened_sections_note"]
        _assert_note(note)
        expected["shortened_sections_note"] = note
    assert raw == json.dumps(expected, ensure_ascii=False)


def test_exact_cap_with_empty_final_section_keeps_main_bytes(recent_parts, monkeypatch):
    engine, rollups = recent_parts
    previous = _use_finalized_session(engine, "01234567-89ab-cdef-0123-456789abcdef")
    for second in range(1000, 0, -1):
        # The tenth section is empty, and the newest fills the remaining space.
        size = {1000: 2397, 991: 0}.get(second, 1900)
        _add_leaf(
            engine, DAY + timedelta(seconds=second), "x" * size,
            session_id=previous if second % 2 else engine.current_session_id,
        )
    rollups.drain_invalidations()

    args = {"period": f"date:{DAY.date()}"}
    main_raw = _main_recent_response(engine, args, monkeypatch)
    main = json.loads(main_raw)
    assert len(main_raw) == main["char_limit"] == 20_000
    assert main["returned_sections"] == 10
    assert main["sections"][-1]["content"] == ""
    assert main["sections"][-1]["content_truncated"] is False

    raw = lcm_recent(args, engine=engine)
    assert "error" not in json.loads(raw)
    assert raw == main_raw


def test_total_fits_at_cap_without_note(recent_parts, monkeypatch):
    engine, rollups = recent_parts
    for second in range(12):
        _add_leaf(engine, DAY + timedelta(seconds=second), "zindle")
    rollups.drain_invalidations()

    args = {"period": f"date:{DAY.date()}", "limit": 1}
    # Keep the cap field at three digits in both serializations.
    monkeypatch.setattr(tools, "_LCM_RECENT_MAX_RESPONSE_CHARS", 999)
    main_raw = _main_recent_response(engine, args, monkeypatch)
    monkeypatch.setattr(tools, "_LCM_RECENT_MAX_RESPONSE_CHARS", len(main_raw))
    main = json.loads(_main_recent_response(engine, args, monkeypatch))
    assert main["returned_sections"] == 1
    assert main["sections"][0]["content"] == "zindle"

    raw = lcm_recent(args, engine=engine)
    assert len(raw) == main["char_limit"]
    assert json.loads(raw) == {**main, "total_sections": 12, "truncated": True}


def test_adaptive_recent_uses_eight_inline_leads_without_exhausting_budget(tmp_path):
    engine = LCMEngine(config=LCMConfig(
        database_path=str(tmp_path / "adaptive-recent.db"),
        adaptive_retrieval_enabled=True,
        embeddings_enabled=False,
    ))
    try:
        engine.on_session_start("recent-session", conversation_id="recent-conversation")
        ids = [
            _add_leaf(engine, DAY + timedelta(minutes=minute), f"zindle {minute}")
            for minute in range(40)
        ]
        started = json.loads(engine.handle_tool_call("lcm_retrieve", {
            "action": "start",
            "question": "What did I record?",
            "identity": {
                "intent_type": "notes", "operation": "evidence_only", "subject_key": "user:self",
                "predicate_key": "notes.record", "scope_key": "personal",
                "conversation_id": "recent-conversation", "time_mode": "none",
                "policy_version": "adaptive-v1",
            },
            "requirements": [{"slot_id": "notes", "description": "recorded notes", "minimum_refs": 1}],
        }))
        found = json.loads(engine.handle_tool_call("lcm_retrieve", {
            "action": "search", "retrieval_id": started["retrieval_id"], "missing_slot": "notes",
            "tool": "lcm_recent", "tool_args": {"period": f"date:{DAY.date()}", "limit": 8},
        }))
        assert found["budgets"]["exhausted"] is False
        assert [lead["node_id"] for lead in found["leads"]] == ids[-8:][::-1]
    finally:
        engine.shutdown()


@pytest.mark.parametrize("fallback", [True, False], ids=["small-fallback", "rollup"])
def test_day_response_keeps_original_json(recent_parts, fallback):
    engine, rollups = recent_parts
    expected = {
        "period": "date:2026-07-15",
        "scope": "conversation",
        "window": {"start": "2026-07-15T00:00:00Z", "end": "2026-07-16T00:00:00Z"},
        "limit": 10,
        "char_limit": 20_000,
        "mode": "leaf_summary_fallback" if fallback else "rollup",
        "provenance": {"fallback": fallback, "rollups": []},
        "rollups_covered": 0 if fallback else 1,
    }
    if fallback:
        node_id = _add_leaf(engine, DAY, "zindle café")
        rollups.drain_invalidations()
        expected["fallback_reason"] = "rollups_unavailable"
        section = {
            "kind": "leaf_summary", "node_id": node_id, "session_id": engine.current_session_id,
            "token_count": 2, "earliest_at": DAY.timestamp(), "latest_at": DAY.timestamp(),
            "content": "zindle café", "content_truncated": False,
        }
    else:
        token = rollups.upsert_building("day", DAY.date().isoformat(), engine.current_session_id)
        rollups.mark_ready(token, "zindle café", 2, [], "fingerprint")
        expected["provenance"]["rollups"] = [{"rollup_id": token.rollup_id, "status": "ready"}]
        section = {
            "kind": "rollup", "rollup_id": token.rollup_id, "period_kind": "day",
            "period_start": DAY.date().isoformat(), "status": "ready", "token_count": 2,
            "content": "Tokens: 2\nzindle café", "content_truncated": False,
        }
    expected.update(sections=[section], total_sections=1, returned_sections=1, truncated=False)

    assert lcm_recent({"period": f"date:{DAY.date()}"}, engine=engine) == json.dumps(
        expected, ensure_ascii=False,
    )
