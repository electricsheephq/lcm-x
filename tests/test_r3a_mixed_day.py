"""Mixed-day raw coverage on the recent reader's public entry point."""

import hashlib
import json
from contextlib import ExitStack, closing
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from hermes_lcm import day_sources, recent, store
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryDAG, SummaryNode
from hermes_lcm.lifecycle_state import LifecycleStateStore


D1 = datetime(2026, 1, 12, 12, tzinfo=timezone.utc)
D2, D3, D5, NOW = (D1 + timedelta(days=n) for n in (1, 2, 4, 8))
DATE = "date:2026-01-13"
WEEK = "week:2026-W03"
MONTH = "month:2026-01"
CONVERSATION = "conversation"
CURRENT, FINALIZED, OLDEST = "current", "finalized", "oldest"


@pytest.fixture
def reader(tmp_path, monkeypatch):
    class FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return NOW.astimezone(tz) if tz else NOW.replace(tzinfo=None)

    monkeypatch.setattr(recent, "datetime", FrozenDateTime)
    monkeypatch.setattr(recent, "monotonic", lambda: 0.0)
    monkeypatch.setattr(recent, "_recent_read_messages", lambda *_: None)  # As before the words of #3280.
    path = tmp_path / "recent.db"
    with ExitStack() as stack:
        engine = SimpleNamespace(
            _store=stack.enter_context(closing(store.MessageStore(path))),
            _dag=stack.enter_context(closing(SummaryDAG(path))),
            _lifecycle=stack.enter_context(closing(LifecycleStateStore(path))),
            _config=LCMConfig(database_path=str(path), temporal_rollups_enabled=False),
            current_session_id=CURRENT,
            current_conversation_id=CONVERSATION,
            _session_ignored=False,
        )
        engine._store._ensure_identity_anchor_schema()

        def append(written, observed, *, role="user", content="synthetic live message",
                   session=CURRENT, conversation=CONVERSATION):
            with monkeypatch.context() as patch:
                patch.setattr(store, "time", SimpleNamespace(time=written.timestamp))
                message = {"role": role, "content": content}
                if observed is not None:
                    message["timestamp"] = observed.timestamp()
                return engine._store.append(session, message, conversation_id=conversation)

        yield engine, append


def _payload(engine, period, *, limit=40):
    return recent.lcm_recent({"period": period, "limit": limit}, engine=engine)


def _section(result, day=D2):
    return next(section for section in result["sections"] if section.get("period") == f"date:{day.date()}")


def _assert_exact_mixed(result, live, replay):
    section = _section(result)
    assert result["coverage"] == "complete", result
    assert section.get("coverage_proof", "exact") == "exact"
    assert section["uncovered"]["store_ids"] == [replay, live]
    assert section["uncovered"]["count"] == 2
    assert section["omitted"] == 0


@pytest.mark.parametrize("period", [DATE, WEEK, MONTH])
@pytest.mark.parametrize("role", ["user", "assistant", "tool"])
@pytest.mark.parametrize("copy_location", ["another-day", "another-conversation", "absent"])
def test_m1_to_m4_lists_replay_regardless_of_other_copy(reader, copy_location, role, period):
    engine, append = reader
    live = append(D2, D2)
    content = "synthetic replay body"
    if copy_location == "another-day":
        append(D1, D1, role=role, content=content)
    elif copy_location == "another-conversation":
        append(D2, D2, role=role, content=content, session="other", conversation="other")
    replay = append(D5, D2, role=role, content=content)
    _assert_exact_mixed(json.loads(_payload(engine, period)), live, replay)


def test_m4b_untimed_assistant_replay_keeps_write_day(reader):
    engine, append = reader
    live = append(D2, D2)
    replay = append(D5, None, role="assistant", content="synthetic untimed replay")
    result = json.loads(_payload(engine, WEEK))
    assert _section(result, D2)["uncovered"]["store_ids"] == [live]
    assert _section(result, D5)["uncovered"]["store_ids"] == [replay]


@pytest.mark.parametrize("observed_index", [True, False], ids=["indexed", "no-index"])
def test_m5_two_row_mixed_day(reader, observed_index):
    engine, append = reader
    if not observed_index:
        engine._dag.connection.execute("DROP INDEX idx_msg_conversation_observed")
    live = append(D2, D2)
    replay = append(D5, D2, content="synthetic replay body")
    assert (live, replay) == (1, 2)
    _assert_exact_mixed(json.loads(_payload(engine, DATE)), live, replay)


def test_m6_lists_replay_from_predecessor(reader):
    engine, append = reader
    with engine._lifecycle.connection as conn:
        conn.execute(
            "INSERT INTO lcm_lifecycle_state "
            "(conversation_id, current_session_id, last_finalized_session_id) VALUES (?, ?, ?)",
            (CONVERSATION, CURRENT, FINALIZED),
        )
    for session, predecessor in [(CURRENT, FINALIZED), (FINALIZED, OLDEST)]:
        engine._store.write_metadata_json(
            [f"rotation_predecessor_session:{session}"], json.dumps(predecessor),
        )
    live = append(D2, D2)
    replay = append(D5, D2, session=OLDEST, content="synthetic replay body")
    _assert_exact_mixed(json.loads(_payload(engine, WEEK, limit=10)), live, replay)


@pytest.mark.parametrize("budget", ["_EXACT_MESSAGES_PER_SESSION", "_EXACT_MESSAGES_PER_CALL"])
def test_m7_replay_budget_overflow_is_sampled(reader, monkeypatch, budget):
    engine, append = reader
    monkeypatch.setattr(day_sources, budget, 4)
    append(D2, D2)
    for n in range(6):
        append(D5 + timedelta(seconds=n), D2, content=f"synthetic replay {n}")
    result = json.loads(_payload(engine, DATE))
    section = _section(result)
    assert result["coverage"] == "incomplete"
    assert "sampled" in result["incomplete_reasons"]
    assert section["coverage_proof"] == "sampled"
    uncovered = section["uncovered"]
    assert "count" not in uncovered
    assert 4 <= uncovered["count_at_least"] <= 7
    assert section["omitted"] == uncovered["count_at_least"] - len(uncovered["store_ids"])


def test_m7_reports_replays_when_the_write_day_is_already_sampled(reader, monkeypatch):
    engine, append = reader
    monkeypatch.setattr(day_sources, "_EXACT_MESSAGES_PER_SESSION", 2)
    for _ in range(3):
        append(D2, D2)
    replay = append(D5, D2, content="synthetic replay body")
    section = _section(json.loads(_payload(engine, DATE)))
    assert section["coverage_proof"] == "sampled"
    assert replay in section["uncovered"]["store_ids"]
    assert section["uncovered"]["count_at_least"] >= 4
    assert section["omitted"] == section["uncovered"]["count_at_least"] - 3


def test_messages_of_a_shared_summary_are_listed_once_and_its_copy_is_not(reader):
    """The summary also holds a message stored on another day, so the day shows its messages in its place (#3333)."""
    engine, append = reader
    summarized = append(D2, D2, content="synthetic summarized message")
    live = append(D2 + timedelta(seconds=1), D2 + timedelta(seconds=1))
    copy = append(D5, D2, content="synthetic summarized message")
    replay = append(D5 + timedelta(seconds=1), D2)
    engine._dag.add_node(SummaryNode(
        session_id=CURRENT, depth=0, summary="synthetic summary", token_count=4,
        source_token_count=8, source_ids=[summarized, copy], source_type="messages",
        created_at=D5.timestamp(), earliest_at=D2.timestamp(), latest_at=D5.timestamp(),
    ))
    result = json.loads(_payload(engine, DATE))
    section = _section(result)
    assert result["coverage"] == "complete" and "synthetic summary" not in section["content"]
    assert section["uncovered"]["store_ids"] == [replay, live, summarized] and section["uncovered"]["count"] == 3


def test_m6_incomplete_chain_leaves_mixed_day_uncertain(reader):
    engine, append = reader
    live = append(D2, D2)
    engine._store.write_metadata_json(
        [f"rotation_predecessor_session:{CURRENT}"], json.dumps(CURRENT),
    )
    result = json.loads(_payload(engine, DATE))
    assert result["coverage"] == "incomplete"
    assert result["unknown_ranges"] == [
        {"start": str(D2.date()), "end": str(D2.date()), "days": 1, "reason": "uncertain"},
    ]
    assert _section(result)["coverage_proof"] == "uncertain"
    assert _section(result)["uncovered"]["store_ids"] == [live]


def test_mixed_day_ignores_observations_written_before_midnight(reader):
    engine, append = reader
    live = append(D2, D2)
    start = D2.replace(hour=0)
    append(start - timedelta(seconds=1), start)
    result = json.loads(_payload(engine, DATE))
    section = _section(result)
    assert result["coverage"] == "complete"
    assert section["uncovered"]["store_ids"] == [live]
    assert section["uncovered"]["count"] == 1


@pytest.mark.parametrize("observed_index", [True, False], ids=["indexed", "no-index"])
@pytest.mark.parametrize("summarized", [False, True], ids=["raw", "summarized"])
def test_live_midnight_crossing_preserves_the_response_bytes(reader, observed_index, summarized):
    engine, append = reader
    if not observed_index:
        engine._dag.connection.execute("DROP INDEX idx_msg_conversation_observed")
    midnight = D3.replace(hour=0)
    observed = midnight - timedelta(seconds=2)
    written = midnight + timedelta(seconds=5)
    live = append(D2, D2)
    crossing = append(written, observed)
    if summarized:
        for row, stamp in [(live, D2), (crossing, written)]:
            engine._dag.add_node(SummaryNode(
                session_id=CURRENT, depth=0, summary="synthetic summary", token_count=4,
                source_token_count=8, source_ids=[row], source_type="messages",
                created_at=stamp.timestamp(), earliest_at=stamp.timestamp(), latest_at=stamp.timestamp(),
            ))
    # Pinned from 9e75981bc on the same fixtures, with event time enabled.
    expected = (
        "6962c6669e80beb405e0ccd28416e7b92beb9beaf5c67156f8874afcf3f5aa2a" if summarized else
        "b33e549a21b4abfeeec09d1dd73831e75a74ba1274c7b41691376bbd12171a38"
    )
    payload = _payload(engine, WEEK)
    assert hashlib.sha256(payload.encode()).hexdigest() == expected


def test_mixed_day_replay_cutoff_includes_the_tolerance_boundary(reader):
    engine, append = reader
    live = append(D2, D2)
    midnight = D3.replace(hour=0)
    tolerance = timedelta(seconds=store._EVENT_TIME_LATE_TOLERANCE_S)
    observed = midnight - timedelta(seconds=2)
    append(midnight + tolerance - timedelta(seconds=1), observed)
    replay = append(midnight + tolerance, observed, content="synthetic replay body")
    _assert_exact_mixed(json.loads(_payload(engine, DATE)), live, replay)


def test_write_probe_deadline_leaves_unchecked_empty_day_uncertain(reader, monkeypatch):
    engine, append = reader
    append(D5, D2, content="synthetic replay body")
    probe_day = recent._probe_recent_day

    def stop_on_d1(conn, family, start, *args):
        if start.date() == D1.date():
            raise recent._RecentQueryDeadline
        return probe_day(conn, family, start, *args)

    monkeypatch.setattr(recent, "_probe_recent_day", stop_on_d1)
    result = json.loads(_payload(engine, WEEK))
    day = str(D2.date())
    assert result["coverage"] == "incomplete"
    assert not any(span["start"] <= day <= span["end"] for span in result["empty_ranges"])
    assert any(
        span["start"] <= day <= span["end"] and span["reason"] == "uncertain"
        for span in result["unknown_ranges"]
    )


def test_m8_busy_nonreplay_response_bytes(reader):
    engine, append = reader
    for day in (D1, D2, D3):
        for second in range(32):
            stamp = day + timedelta(seconds=second)
            append(stamp, stamp)
    payload = _payload(engine, MONTH)
    engine._config.event_time_dates = False
    assert payload == _payload(engine, MONTH)
    # Without the two fields of #3688 the answer keeps its earlier bytes.
    answer = json.loads(payload)
    for section in answer["sections"]:
        assert section["uncovered"].pop("reason") == "more_messages"
        assert len(section["uncovered"].pop("load_rest")) == 1
    payload = json.dumps(answer, ensure_ascii=False)
    assert hashlib.sha256(payload.encode()).hexdigest() == "85e4e818ed35bf60b93a981c45d1876205da11f92f7092aed9218ac49daf4862"


def test_m9_switch_off_response_bytes(reader):
    engine, append = reader
    append(D2, D2)
    append(D5, D2, content="synthetic replay body")
    engine._config.event_time_dates = False
    payload = _payload(engine, WEEK)
    assert _section(json.loads(payload))["uncovered"]["store_ids"] == [1]
    assert hashlib.sha256(payload.encode()).hexdigest() == "ff57404471ba80662a1eacd6d2cbe22821e27c333e94ff86269d302842d83304"


def test_m11_deadline_leaves_unchecked_mixed_days_uncertain(reader, monkeypatch):
    engine, append = reader
    live = {day: append(day, day) for day in (D1, D2, D3)}
    newest_replay = append(D5, D3, content="synthetic newest replay")
    append(D5, D2, content="synthetic older replay")
    clock = 0.0
    checks = []

    def trace(sql):
        nonlocal clock
        if "idx_msg_conversation_observed" not in sql:
            return
        for day in (D1, D2, D3):
            start = day.replace(hour=0).timestamp()
            if f"observed_at >= {start}" in sql:
                if not checks or day != checks[-1]:
                    checks.append(day)
                if len(checks) == 2:
                    clock = recent._READ_SECONDS

    monkeypatch.setattr(recent, "monotonic", lambda: clock)
    conn = engine._dag.connection
    conn.set_trace_callback(trace)
    try:
        # The replay writes fall later in the same week.
        result = json.loads(_payload(engine, WEEK))
    finally:
        conn.set_trace_callback(None)
    assert checks == [D3, D2]
    assert result["coverage"] == "incomplete"
    assert result["unknown_ranges"] == [
        {"start": str(D1.date()), "end": str(D2.date()), "days": 2, "reason": "uncertain"},
    ]
    assert _section(result, D3)["uncovered"]["store_ids"] == [newest_replay, live[D3]]
    for day in (D1, D2):
        section = _section(result, day)
        assert section["coverage_proof"] == "uncertain"
        assert live[day] in section["uncovered"]["store_ids"]
