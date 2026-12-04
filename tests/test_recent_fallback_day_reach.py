"""A by-day fallback should make all of the day's summaries reachable."""

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from hermes_lcm import recent, tools
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryDAG, SummaryNode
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


def _assert_main_inline_ids_reachable(engine, args, result, monkeypatch, record_property):
    # Use the same tool path and frontier, with main's fallback serializer.
    with monkeypatch.context() as patch:
        patch.setattr(
            recent, "_bounded_recent_fallback_json",
            lambda response, sections, *_: recent._bounded_recent_json(response, sections),
        )
        main_ids = _returned_ids(json.loads(lcm_recent(args, engine=engine)))

    record_property("main_inline_ids", sorted(main_ids))
    assert main_ids
    assert main_ids <= _returned_ids(result) | set(result["omitted_node_ids"])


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
    assert [section["node_id"] for section in sections] == sorted(expected_ids, reverse=True)
    assert all(section["content_truncated"] for section in sections)
    assert "omitted_node_ids" not in result
    assert result["truncated"] is True
    assert "lcm_expand" in result["shortened_sections_note"]
    assert len({len(section["content"]) for section in sections}) == 1
    raw_length = len(json.dumps(result, ensure_ascii=False))
    assert raw_length <= result["char_limit"] < raw_length + len(sections)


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
    for hour in range(1, 11):
        shortened_id = _add_leaf(engine, DAY + timedelta(hours=hour), full_content)

    result = _recent_day(engine, rollups)

    shortened = result["sections"][0]
    assert shortened["node_id"] == shortened_id
    assert shortened["content_truncated"] is True
    assert result["omitted_node_ids"] == [omitted_id]
    for node_id, session_id, content in (
        (shortened["node_id"], shortened["session_id"], full_content),
        (result["omitted_node_ids"][0], result["omitted_node_sessions"][str(omitted_id)], omitted_content),
    ):
        expanded = json.loads(lcm_expand({"node_id": node_id, "session_id": session_id}, engine=engine))
        assert expanded["node_id"] == node_id
        assert expanded["session_id"] == session_id
        assert [message["content"] for message in expanded["expanded"]] == [content]


def test_escape_heavy_day_keeps_all_ten_previews(recent_parts):
    engine, rollups = recent_parts
    content = '"\n' * 500
    ids = [
        _add_leaf(engine, DAY + timedelta(hours=hour), content)
        for hour in range(10, 0, -1)
    ]
    rollups.drain_invalidations()

    raw = lcm_recent({"period": f"date:{DAY.date()}", "limit": 10}, engine=engine)
    result = json.loads(raw)

    assert [section["node_id"] for section in result["sections"]] == ids
    previews = {section["content"] for section in result["sections"]}
    assert len(previews) == 1
    preview = previews.pop()
    assert 300 <= len(preview) < len(content)
    assert content.startswith(preview)
    assert all(section["content_truncated"] for section in result["sections"])
    assert "omitted_node_ids" not in result
    assert len(raw) <= result["char_limit"] < len(raw) + 2 * len(ids)


def test_default_limit_keeps_a_preview_when_cross_session_ids_overflow(
    recent_parts, monkeypatch, record_property,
):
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

    assert len(raw) <= result["char_limit"]
    assert result["total_sections"] == len(ids)
    assert result["truncated"] is True
    assert result["returned_sections"] == 1
    section, = result["sections"]
    assert section["node_id"] == ids[0]
    assert len(section["content"]) >= 300
    assert content.startswith(section["content"])
    listed = result["omitted_node_ids"]
    assert 0 < len(listed) < len(ids) - 1
    assert listed == ids[1:1 + len(listed)]
    assert result["omitted_node_ids_truncated"] is True
    assert (
        "The ID list is incomplete. List a narrower period with date:YYYY-MM-DD or last Nh."
        in result["shortened_sections_note"]
    )
    _assert_main_inline_ids_reachable(engine, args, result, monkeypatch, record_property)


def test_newest_preview_shortens_below_the_floor_to_fit(recent_parts):
    engine, rollups = recent_parts
    engine.current_session_id = "s" * 19_000
    content = "\x01" * 500
    node_id = _add_leaf(engine, DAY, content)
    rollups.drain_invalidations()

    raw = lcm_recent({"period": f"date:{DAY.date()}"}, engine=engine)
    result = json.loads(raw)

    assert len(raw) <= tools._LCM_RECENT_MAX_RESPONSE_CHARS < len(raw) + len(r"\u0001")
    assert result["total_sections"] == result["returned_sections"] == 1
    section, = result["sections"]
    assert section["node_id"] == node_id
    assert content.startswith(section["content"])
    assert section["content_truncated"] is True


def test_char_cap_flags_incomplete_ids_when_the_full_list_cannot_fit(recent_parts, monkeypatch):
    engine, rollups = recent_parts
    cap = 850
    monkeypatch.setattr(tools, "_LCM_RECENT_MAX_RESPONSE_CHARS", cap)
    ids = [
        _add_leaf(engine, DAY + timedelta(minutes=minute), f"zindle {minute}")
        for minute in range(100, 0, -1)
    ]

    rollups.drain_invalidations()
    raw = lcm_recent({"period": f"date:{DAY.date()}"}, engine=engine)
    result = json.loads(raw)

    assert len(raw) <= cap
    assert result["total_sections"] == len(ids)
    assert result["returned_sections"] == 1
    section, = result["sections"]
    assert section["node_id"] == ids[0]
    assert section["content"] == "zindle 100"
    omitted = result["omitted_node_ids"]
    assert 0 < len(omitted) < len(ids) - 1
    assert omitted == ids[1:1 + len(omitted)]
    assert result["omitted_node_ids_truncated"] is True


def test_large_limit_keeps_every_tiny_day_section_reachable(recent_parts):
    engine, rollups = recent_parts
    ids = {
        _add_leaf(engine, DAY + timedelta(minutes=minute), "x")
        for minute in range(200)
    }
    rollups.drain_invalidations()

    raw = lcm_recent({"period": f"date:{DAY.date()}", "limit": 200}, engine=engine)
    result = json.loads(raw)

    assert len(raw) <= result["char_limit"]
    assert _returned_ids(result) | set(result["omitted_node_ids"]) == ids
    assert "omitted_node_ids_truncated" not in result


def test_full_frontier_bounds_encodes_and_lists_newest_ids(
    recent_parts, monkeypatch, record_property,
):
    engine, rollups = recent_parts
    previous = _use_finalized_session(engine)
    ids = [
        _add_leaf(
            engine, DAY + timedelta(seconds=second), "x",
            session_id=previous if second % 2 else engine.current_session_id,
        )
        for second in range(4096, 0, -1)
    ]
    rollups.drain_invalidations()
    encode_count = 0

    def count_encode(*args, **kwargs):
        nonlocal encode_count
        encode_count += 1
        return json.dumps(*args, **kwargs)

    monkeypatch.setattr(recent, "json", SimpleNamespace(dumps=count_encode, loads=json.loads))
    raw = lcm_recent({"period": f"date:{DAY.date()}", "limit": 200}, engine=engine)
    result = json.loads(raw)
    record_property("fallback_full_encodes", encode_count)

    # Three complete-list probes, at most 12 partial-list probes, and the final encode.
    assert encode_count <= 16
    assert len(raw) <= result["char_limit"]
    assert result["total_sections"] == len(ids)
    assert result["returned_sections"] == 1
    section, = result["sections"]
    assert section["node_id"] == ids[0]
    assert section["content"] == "x"
    assert result["omitted_node_ids_truncated"] is True
    listed = result["omitted_node_ids"]
    assert 0 < len(listed) < len(ids) - 1
    assert listed == ids[1:1 + len(listed)]
    assert result["omitted_node_sessions"] == {str(node_id): previous for node_id in listed[::2]}


def test_large_limit_preserves_weekly_preview_text(recent_parts, monkeypatch, record_property):
    engine, rollups = recent_parts
    previous = _use_finalized_session(engine)
    parse_period = recent.parse_recent_period
    monkeypatch.setattr(
        recent, "parse_recent_period", lambda period: parse_period(period, now=DAY),
    )
    ids = {
        _add_leaf(
            engine, DAY + timedelta(hours=12 - hour), "x" * 2000,
            session_id=previous if hour % 2 else engine.current_session_id,
        )
        for hour in range(150)
    }
    rollups.drain_invalidations()

    default = json.loads(lcm_recent({"period": "7d", "limit": 10}, engine=engine))
    args = {"period": "7d", "limit": 200}
    raw = lcm_recent(args, engine=engine)
    wide = json.loads(raw)

    assert len(raw) <= wide["char_limit"]
    assert wide["sections"] and all(section["content"] for section in wide["sections"])
    listed = wide["omitted_node_ids"]
    assert _returned_ids(wide) | set(listed) == ids
    assert "omitted_node_ids_truncated" not in wide
    _assert_main_inline_ids_reachable(engine, args, wide, monkeypatch, record_property)
    id_list_chars = len(json.dumps({"omitted_node_ids": listed}))
    default_chars = sum(len(section["content"]) for section in default["sections"])
    wide_chars = sum(len(section["content"]) for section in wide["sections"])
    record_property("default_preview_chars", default_chars)
    record_property("large_limit_preview_chars", wide_chars)
    record_property("omitted_id_list_chars", id_list_chars)
    assert wide_chars >= default_chars - id_list_chars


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
