"""A by-day fallback should make all of the day's summaries reachable."""

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryDAG, SummaryNode
from hermes_lcm.rollup_store import RollupStore
from hermes_lcm.store import MessageStore
from hermes_lcm import tools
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
    assert all(not section["content_truncated"] for section in result["sections"])


def test_expand_opens_shortened_and_omitted_nodes_across_sessions(recent_parts):
    engine, rollups = recent_parts
    previous = "recent-finalized"
    engine.current_conversation_id = "recent-conversation"
    engine._lifecycle = SimpleNamespace(
        get_by_conversation=lambda _: SimpleNamespace(
            current_session_id=engine.current_session_id,
            last_finalized_session_id=previous,
        )
    )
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


def test_char_cap_lists_metadata_overflow_and_flags_incomplete_ids(recent_parts, monkeypatch):
    engine, rollups = recent_parts
    cap = 850
    monkeypatch.setattr(tools, "_LCM_RECENT_MAX_RESPONSE_CHARS", cap)
    ids = [
        _add_leaf(engine, DAY + timedelta(minutes=minute), f"zindle {minute}")
        for minute in range(60, 0, -1)
    ]

    rollups.drain_invalidations()
    raw = lcm_recent({"period": f"date:{DAY.date()}"}, engine=engine)
    result = json.loads(raw)

    assert len(raw) <= cap
    assert result["total_sections"] == len(ids)
    count = result["returned_sections"]
    assert 0 < count < 10
    assert [section["node_id"] for section in result["sections"]] == ids[:count]
    omitted = result["omitted_node_ids"]
    assert 0 < len(omitted) < len(ids) - count
    assert omitted == ids[count:count + len(omitted)]
    assert result["omitted_node_ids_truncated"] is True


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
