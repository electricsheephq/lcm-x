"""A by-day fallback should make all of the day's summaries reachable."""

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
    result = json.loads(lcm_recent({"period": f"date:{DAY.date()}"}, engine=engine))
    assert result.get("mode") == "leaf_summary_fallback", result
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
        return json.loads(lcm_recent(args, engine=engine))


def _assert_main_section_prefix(result, main):
    actual, expected = result["sections"], main["sections"]
    assert _returned_ids(main) <= _returned_ids(result) | set(result.get("omitted_node_ids", []))
    # Measure fixed JSON overhead with the same sections and an empty ID list.
    fixed = {**result, "omitted_node_ids": []}
    fixed.pop("omitted_node_sessions", None)
    main_with_empty_last = {
        **fixed,
        "sections": [*expected[:-1], {**expected[-1], "content": "", "content_truncated": True}],
        "returned_sections": len(expected),
    }
    min_chars = len(json.dumps(main_with_empty_last, ensure_ascii=False))
    assert [section["node_id"] for section in actual] == [section["node_id"] for section in expected], (
        f"Main's {len(expected)} sections need {min_chars} characters with an empty final section "
        f"and an empty omitted ID list, before the 1,000-character reserve."
    )
    assert actual[:-1] == expected[:-1]
    assert expected[-1]["content"].startswith(actual[-1]["content"])
    assert actual[-1]["content_truncated"] is (
        expected[-1]["content_truncated"] or actual[-1]["content"] != expected[-1]["content"]
    )
    assert {**actual[-1], "content": expected[-1]["content"],
            "content_truncated": expected[-1]["content_truncated"]} == expected[-1]
    overhead = len(json.dumps(fixed, ensure_ascii=False)) - len(json.dumps(
        {**main, "sections": actual}, ensure_ascii=False,
    ))
    assert len(expected[-1]["content"]) - len(actual[-1]["content"]) <= 1000 + overhead


def _use_finalized_session(engine, previous="recent-finalized"):
    engine.current_conversation_id = "recent-conversation"
    engine._lifecycle = SimpleNamespace(
        get_by_conversation=lambda _: SimpleNamespace(
            current_session_id=engine.current_session_id,
            last_finalized_session_id=previous,
        )
    )
    return previous


def test_day_response_makes_every_long_section_reachable(recent_parts):
    engine, rollups = recent_parts
    expected_ids = {
        _add_leaf(
            engine,
            DAY + timedelta(hours=hour),
            (f"zindle {hour} " + "quorv " * 667)[:4000],
        )
        for hour in range(1, 10)
    }

    result = _recent_day(engine, rollups)

    sections = result["sections"]
    listed = result["omitted_node_ids"]
    assert [section["node_id"] for section in sections] + listed == sorted(expected_ids, reverse=True)
    assert [section["content_truncated"] for section in sections] == [False] * (len(sections) - 1) + [True]
    assert result["truncated"] is True
    assert "lcm_expand" in result["shortened_sections_note"]
    raw_length = len(json.dumps(result, ensure_ascii=False))
    assert raw_length <= result["char_limit"]
    assert len(json.dumps(listed)) - len("[]") <= 1000


def test_day_total_counts_sections_beyond_the_default_limit(recent_parts):
    engine, rollups = recent_parts
    for hour in range(1, 13):
        _add_leaf(engine, DAY + timedelta(hours=hour), f"zindle {hour}")

    result = _recent_day(engine, rollups)

    assert result["total_sections"] == 12


def test_small_day_returns_all_sections_without_truncation(recent_parts):
    engine, rollups = recent_parts
    expected_ids = {
        _add_leaf(engine, DAY + timedelta(hours=hour), f"zindle {hour}")
        for hour in range(1, 4)
    }

    result = _recent_day(engine, rollups)

    assert _returned_ids(result) == expected_ids
    assert result["truncated"] is False


def test_day_response_excludes_adjacent_days(recent_parts):
    engine, rollups = recent_parts
    _add_leaf(engine, DAY - timedelta(hours=1), "quorv before")
    inside_id = _add_leaf(engine, DAY + timedelta(hours=12), "zindle inside")
    _add_leaf(engine, DAY + timedelta(days=1), "quorv after")

    result = _recent_day(engine, rollups)

    assert _returned_ids(result) == {inside_id}


def test_default_limit_lists_the_two_oldest_nodes(recent_parts):
    engine, rollups = recent_parts
    ids = [
        _add_leaf(engine, DAY + timedelta(hours=hour), f"zindle {hour}")
        for hour in range(1, 13)
    ]

    result = _recent_day(engine, rollups)

    assert result["returned_sections"] == 10
    assert result["truncated"] is True
    assert result["omitted_node_ids"] == ids[1::-1]
    assert "omitted_node_ids_truncated" not in result
    assert "narrower period" not in result["shortened_sections_note"]
    assert all(not section["content_truncated"] for section in result["sections"])


def test_expand_opens_shortened_and_omitted_nodes_across_sessions(recent_parts):
    engine, rollups = recent_parts
    previous = _use_finalized_session(engine)
    omitted_content = "full finalized source"
    omitted_id = _add_leaf(engine, DAY, omitted_content, session_id=previous)
    full_content = '"zindle"\n' * 440
    recent_ids = [
        _add_leaf(engine, DAY + timedelta(hours=hour), full_content)
        for hour in range(1, 11)
    ]

    result = _recent_day(engine, rollups)

    shortened = result["sections"][-1]
    assert shortened["content_truncated"] is True
    kept = result["returned_sections"]
    assert [section["node_id"] for section in result["sections"]] == recent_ids[::-1][:kept]
    assert result["omitted_node_ids"] == recent_ids[::-1][kept:] + [omitted_id]
    for node_id, session_id, content in (
        (shortened["node_id"], shortened["session_id"], full_content),
        (omitted_id, result["omitted_node_sessions"][str(omitted_id)], omitted_content),
    ):
        expanded = json.loads(lcm_expand({"node_id": node_id, "session_id": session_id}, engine=engine))
        assert expanded["node_id"] == node_id
        assert expanded["session_id"] == session_id
        assert [message["content"] for message in expanded["expanded"]] == [content]


def test_escape_heavy_day_caps_the_last_section(recent_parts):
    engine, rollups = recent_parts
    content = '"\n' * 500
    ids = [
        _add_leaf(engine, DAY + timedelta(hours=hour), content)
        for hour in range(10, 0, -1)
    ]
    rollups.drain_invalidations()

    raw = lcm_recent({"period": f"date:{DAY.date()}", "limit": 10}, engine=engine)
    result = json.loads(raw)

    sections = result["sections"]
    assert [section["node_id"] for section in sections] + result["omitted_node_ids"] == ids
    assert all(section["content"] == content and not section["content_truncated"] for section in sections[:-1])
    shortened = sections[-1]
    assert shortened["content_truncated"] is True
    assert shortened["content"] == content[:len(shortened["content"])]
    assert len(raw) <= result["char_limit"]


def test_busy_day_preserves_main_sections_and_lists_newest_omissions(recent_parts, monkeypatch):
    engine, rollups = recent_parts
    previous = _use_finalized_session(engine, "01234567-89ab-cdef-0123-456789abcdef")
    content = "zindle " * 300
    ids = [
        _add_leaf(
            engine, DAY + timedelta(seconds=second), content,
            session_id=previous if second % 2 else engine.current_session_id,
        )
        for second in range(800, 0, -1)
    ]
    rollups.drain_invalidations()

    args = {"period": f"date:{DAY.date()}"}
    raw = lcm_recent(args, engine=engine)
    result = json.loads(raw)
    main = _main_recent_response(engine, args, monkeypatch)

    assert len(raw) <= result["char_limit"]
    assert result["total_sections"] == len(ids)
    assert result["truncated"] is True
    kept = result["returned_sections"]
    listed = result["omitted_node_ids"]
    assert 0 < len(listed) < len(ids) - kept
    assert listed == ids[kept:kept + len(listed)]
    assert result["omitted_node_sessions"] == {
        str(ids[index]): previous for index in range(kept, kept + len(listed)) if index % 2
    }
    assert result["omitted_node_ids_truncated"] is True
    assert (
        "The ID list is incomplete. List a narrower period with date:YYYY-MM-DD or last Nh."
        in result["shortened_sections_note"]
    )
    next_index = kept + len(listed)
    next_id = ids[next_index]
    with_next = {
        **result,
        "omitted_node_ids": [*listed, next_id],
        "omitted_node_sessions": result["omitted_node_sessions"].copy(),
    }
    if next_index % 2:
        with_next["omitted_node_sessions"][str(next_id)] = previous
    assert len(json.dumps(with_next, ensure_ascii=False)) > result["char_limit"]
    assert main["returned_sections"] == 9
    _assert_main_section_prefix(result, main)


def test_huge_session_id_still_allows_a_shortened_first_section(recent_parts):
    engine, rollups = recent_parts
    engine.current_session_id = "s" * 19_000
    content = "\x01" * 500
    node_id = _add_leaf(engine, DAY, content)
    rollups.drain_invalidations()

    raw = lcm_recent({"period": f"date:{DAY.date()}"}, engine=engine)
    result = json.loads(raw)

    assert len(raw) <= tools._LCM_RECENT_MAX_RESPONSE_CHARS
    assert result["total_sections"] == result["returned_sections"] == 1
    section, = result["sections"]
    assert section["node_id"] == node_id
    assert section["content"] and content.startswith(section["content"])
    assert section["content_truncated"] is True


def test_unfit_first_section_can_still_be_listed(recent_parts):
    engine, rollups = recent_parts
    engine.current_session_id = "s" * 20_000
    node_id = _add_leaf(engine, DAY, "zindle")

    result = _recent_day(engine, rollups)

    assert result["sections"] == []
    assert result["omitted_node_ids"] == [node_id]
    assert result["truncated"] is True
    assert len(json.dumps(result, ensure_ascii=False)) <= result["char_limit"]


def test_char_cap_flags_incomplete_ids_when_the_full_list_cannot_fit(recent_parts, monkeypatch):
    engine, rollups = recent_parts
    cap = 850
    monkeypatch.setattr(tools, "_LCM_RECENT_MAX_RESPONSE_CHARS", cap)
    ids = [
        _add_leaf(engine, DAY + timedelta(minutes=minute), f"zindle {minute}")
        for minute in range(100, 0, -1)
    ]

    rollups.drain_invalidations()
    raw = lcm_recent({"period": f"date:{DAY.date()}", "limit": 1}, engine=engine)
    result = json.loads(raw)

    assert len(raw) <= cap
    assert result["total_sections"] == len(ids)
    assert result["returned_sections"] == 1
    section, = result["sections"]
    assert section["node_id"] == ids[0]
    assert "zindle 100".startswith(section["content"])
    omitted = result["omitted_node_ids"]
    assert 0 < len(omitted) < len(ids) - 1
    assert omitted == ids[1:1 + len(omitted)]
    assert result["omitted_node_ids_truncated"] is True


def _assert_minimal_fallback(raw, main, total_sections):
    result = json.loads(raw)
    assert len(raw) <= result["char_limit"]
    assert result.keys() == main.keys()
    assert result["total_sections"] == total_sections
    assert result["truncated"] is True
    _assert_main_section_prefix(result, main)


def test_large_limit_keeps_main_sections_when_the_omission_fields_do_not_fit(recent_parts, monkeypatch):
    engine, rollups = recent_parts
    for minute in range(200):
        _add_leaf(engine, DAY + timedelta(minutes=minute), "x")
    rollups.drain_invalidations()

    args = {"period": f"date:{DAY.date()}", "limit": 200}
    main = _main_recent_response(engine, args, monkeypatch)
    assert main["returned_sections"] == 102
    _assert_minimal_fallback(lcm_recent(args, engine=engine), main, 200)


@pytest.mark.parametrize("total", [800, 1000])
def test_default_limit_keeps_main_sections_when_the_omission_fields_do_not_fit(recent_parts, monkeypatch, total):
    engine, rollups = recent_parts
    previous = _use_finalized_session(engine, "01234567-89ab-cdef-0123-456789abcdef")
    content = "zindle " * 300
    for second in range(total, 0, -1):
        extra = "x" * 990 if second == total else ""
        _add_leaf(
            engine, DAY + timedelta(seconds=second), content + extra,
            session_id=previous if second % 2 else engine.current_session_id,
        )
    rollups.drain_invalidations()

    args = {"period": f"date:{DAY.date()}"}
    main = _main_recent_response(engine, args, monkeypatch)
    assert main["returned_sections"] == 9
    raw = lcm_recent(args, engine=engine)
    _assert_minimal_fallback(raw, main, total)
    last_content = main["sections"][-1]["content"]
    assert len(last_content) == 3
    assert json.loads(raw)["sections"][-1]["content"] == (last_content if total == 800 else last_content[:-1])


def test_large_limit_preserves_main_weekly_sections(recent_parts, monkeypatch):
    engine, rollups = recent_parts
    previous = _use_finalized_session(engine)
    parse_period = recent.parse_recent_period
    monkeypatch.setattr(
        recent, "parse_recent_period", lambda period: parse_period(period, now=DAY),
    )
    ids = [
        _add_leaf(
            engine, DAY + timedelta(hours=12 - hour), "x" * 2000,
            session_id=previous if hour % 2 else engine.current_session_id,
        )
        for hour in range(150)
    ]
    rollups.drain_invalidations()

    args = {"period": "7d", "limit": 200}
    raw = lcm_recent(args, engine=engine)
    wide = json.loads(raw)

    assert len(raw) <= wide["char_limit"]
    assert wide["total_sections"] == len(ids)
    _assert_main_section_prefix(wide, _main_recent_response(engine, args, monkeypatch))
    assert [section["node_id"] for section in wide["sections"]] + wide["omitted_node_ids"] == ids[
        :wide["returned_sections"] + len(wide["omitted_node_ids"])
    ]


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


def test_missing_current_session_still_names_the_omitted_session(recent_parts):
    engine, rollups = recent_parts
    engine.current_session_id = None
    previous = _use_finalized_session(engine, "None")
    older_id = _add_leaf(engine, DAY, "older", session_id=previous)
    _add_leaf(engine, DAY + timedelta(hours=1), "newer", session_id=previous)
    rollups.drain_invalidations()

    result = json.loads(lcm_recent({"period": f"date:{DAY.date()}", "limit": 1}, engine=engine))

    assert result["omitted_node_ids"] == [older_id]
    assert result["omitted_node_sessions"] == {str(older_id): previous}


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
