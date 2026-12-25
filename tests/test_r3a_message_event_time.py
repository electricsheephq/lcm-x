"""Message date membership changes independently of write order and summary calendars."""

from contextlib import closing
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from time import perf_counter
from types import SimpleNamespace
import sqlite3

import pytest

from hermes_lcm import message_copy, recent, store, tools
from hermes_lcm.command import handle_lcm_command
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryNode
from hermes_lcm.readonly_store import ReadOnlyMessageStore, ReadOnlyVectorStore
from hermes_lcm.retrieval_core import _bounded_copy_occurrences
from tests.harness import engine_context, pin_char_counter, ScriptedSummarizer
from hermes_lcm.vector_store import VectorStore

D1 = datetime(2026, 1, 12, 12, tzinfo=timezone.utc)
D2, D3, D5, NOW = (D1 + timedelta(days=n) for n in (1, 2, 4, 8))
SESSION = "S"
OTHER = "S2"
QUERY = "kiln"
INDEX = "idx_msg_session_event"
PERIODS = ("date:2026-01-13", "date:2026-01-16", "week:2026-W03", "month:2026-01")
DATE_TOOLS = ("grep-current", "grep-all", "recall", "load")


@pytest.fixture
def engine(tmp_path, monkeypatch):
    pin_char_counter(monkeypatch)
    ScriptedSummarizer().install(monkeypatch)
    with engine_context(
        tmp_path, window=200_000, conversation_id=SESSION,
        embeddings_enabled=False, temporal_rollups_enabled=False,
    ) as engine:
        yield engine


def _append(engine, monkeypatch, session, text, written, observed, role="user"):
    with monkeypatch.context() as patch:
        patch.setattr(store, "time", SimpleNamespace(
            time=lambda: written.timestamp(), perf_counter=perf_counter,
        ))
        row = {"role": role, "content": text}
        if observed is not None:
            row["timestamp"] = observed.timestamp()
        return engine._store.append(session, row)


def _seed(engine, monkeypatch, *, live=False, untimed=False):
    return {
        (session, day): _append(
            engine, monkeypatch, session, f"kiln sample {session} on {day.day}",
            day if live or untimed else D5, None if untimed else day + timedelta(seconds=0.25 if live else 0),
        )
        for session in (SESSION, OTHER) for day in (D1, D2, D3)
    }


def _bounds(day):
    noon = day.timestamp()
    return {"time_from": noon - 1, "time_to": noon + 1}


def _date_tool(engine, name, bounds, **extra):
    if name.startswith("grep"):
        return tools.lcm_grep({"query": QUERY, "session_scope": name.split("-")[1], **bounds, **extra}, engine=engine)
    if name == "recall":
        return tools.lcm_recall({"query": QUERY, **bounds, **extra}, engine=engine)
    return tools.lcm_load_session({"session_id": SESSION, **bounds, **extra}, engine=engine)


def _ids(raw, name):
    payload = json.loads(raw)
    assert "error" not in payload, payload
    key = "results" if name.startswith("grep") else "messages" if name == "load" else "hits"
    rows = payload[key]
    if name == "load":
        assert payload["total_messages"] == payload["returned_messages"] == len(rows)
    return {row["store_id"] for row in rows}


@pytest.mark.parametrize("name", DATE_TOOLS)
@pytest.mark.parametrize("day", (D2, D5), ids=("D2", "D5"))
def test_replayed_date_tools(engine, monkeypatch, day, name):
    ids = _seed(engine, monkeypatch)
    expected = {ids[SESSION, D2]} if day == D2 else set()
    if day == D2 and name in {"grep-all", "recall"}:
        expected.add(ids[OTHER, D2])
    assert _ids(_date_tool(engine, name, _bounds(day)), name) == expected


@pytest.mark.parametrize("name", DATE_TOOLS)
@pytest.mark.parametrize(("observed", "trustworthy"), (
    pytest.param(D5 + timedelta(seconds=301), False, id="late"),
    pytest.param(D5 + timedelta(seconds=300), True, id="tolerance-inclusive"),
    pytest.param(datetime.fromtimestamp(86400, timezone.utc), False, id="placeholder"),
    pytest.param(datetime(2000, 1, 1, tzinfo=timezone.utc), True, id="floor-inclusive"),
    pytest.param(D1, True, id="replay"),
))
def test_date_tools_use_trustworthy_event_time(engine, monkeypatch, name, observed, trustworthy):
    row_id = _append(engine, monkeypatch, SESSION, "kiln report", D5, observed)
    included, excluded = (observed, D5) if trustworthy else (D5, observed)
    assert _ids(_date_tool(engine, name, _bounds(included)), name) == {row_id}
    assert _ids(_date_tool(engine, name, _bounds(excluded)), name) == set()
    row = engine._store.get(row_id)
    assert (row["timestamp"], row["observed_at"]) == (D5.timestamp(), observed.timestamp())


@pytest.mark.parametrize("name", DATE_TOOLS)
def test_legacy_date_tools_use_write_time(engine, monkeypatch, name):
    row_id = _append(engine, monkeypatch, SESSION, "kiln report", D5, D1)
    _make_legacy(engine._store.connection)
    path = engine._store.db_path
    reader = ReadOnlyMessageStore(
        path, sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True), config=LCMConfig(),
        hermes_home=engine._hermes_home, stem_usable=False,
    )
    with closing(reader), monkeypatch.context() as patch:
        patch.setattr(engine, "_store", reader)
        assert _ids(_date_tool(engine, name, _bounds(D5)), name) == {row_id}
        assert _ids(_date_tool(engine, name, _bounds(D1)), name) == set()


@pytest.mark.parametrize("name", DATE_TOOLS)
def test_untimed_rows_use_write_time(engine, monkeypatch, name):
    ids = _seed(engine, monkeypatch, untimed=True)
    expected = {ids[SESSION, D2]}
    if name in {"grep-all", "recall"}:
        expected.add(ids[OTHER, D2])
    assert _ids(_date_tool(engine, name, _bounds(D2)), name) == expected
    assert _ids(_date_tool(engine, name, _bounds(D5)), name) == set()


# Byte baselines captured at 1eee642fb before changing product code.
def without_own_answer_key(statement):
    """A word search as it was before answers of LCM-X's own tools went last."""
    for own in (store._own_answer_sql("m."), "0 = 1"):
        for part, former in ((f" AND NOT {own} LIMIT", " LIMIT"), (f", {own} AS key_own", ""), (f"ORDER BY {own}, ", "ORDER BY "),
                             (f"\n                  AND ((SELECT score FROM cut) = 9e999 OR NOT {own})", "")):
            statement = statement.replace(part, former)
    return statement.replace("ORDER BY key_own, ", "ORDER BY ")


def _digest(responses):
    return sha256(json.dumps(responses).encode()).hexdigest()


@pytest.mark.parametrize("live", (False, True), ids=("replay", "live"))
@pytest.mark.parametrize("event_time_dates", (False, True), ids=("write-time", "event-time"))
def test_recent_bytes(engine, monkeypatch, live, event_time_dates):
    class FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return NOW.astimezone(tz) if tz else NOW.replace(tzinfo=None)

    engine._config.event_time_dates = event_time_dates
    ids = _seed(engine, monkeypatch, live=live)
    parse_period = recent.parse_recent_period
    monkeypatch.setattr(recent, "datetime", FrozenDateTime)
    monkeypatch.setattr(recent, "parse_recent_period", lambda period, **_: parse_period(period, now=NOW))
    monkeypatch.setattr(recent, "monotonic", lambda: 0.0)
    # The digests pin what the running chat gets; the other session of this store is named beside it (#3280).
    monkeypatch.setattr(recent, "_read_other_chats", lambda *args: None)
    monkeypatch.setattr(recent, "_recent_read_messages", lambda *_: None)  # As before the words of #3280.
    responses = [tools.lcm_recent({"period": period}, engine=engine) for period in PERIODS]
    assert all("error" not in json.loads(raw) for raw in responses), responses
    expected = {
        False: "5b0f7b2f429a69761561729ddb213f37e2b2037aef011005fca472812f53862a", True: "9efca300f3899d11ecc3750e5ccac55de734b8cde778b6a93f4a4a35e849013d",
    }[live]
    if event_time_dates and not live:
        for period, raw in zip(PERIODS, responses):
            payload = json.loads(raw)
            assert payload["unknown_ranges"] == []
            for entry in payload["empty_ranges"]:
                assert all(not entry["start"] <= day.date().isoformat() <= entry["end"] for day in (D1, D2, D3))
            sections = {section["period"]: section for section in payload["sections"]}
            for day in (D1, D2, D3):
                day_period = f"date:{day.date()}"
                if period == day_period or period.startswith(("week:", "month:")):
                    assert sections[day_period]["uncovered"]["store_ids"] == [ids[SESSION, day]]
        expected = "8c4a679e58dede8eb40ec863ff4c2ae02b720951e417933fedd1ab18b6e26da3"
    assert _digest(responses) == expected


def test_live_date_tool_bytes(engine, monkeypatch):
    _seed(engine, monkeypatch, live=True)
    monkeypatch.setattr(tools.time, "time", NOW.timestamp)
    monkeypatch.setattr(tools.time, "monotonic", lambda: 0.0)
    responses = [_date_tool(engine, name, _bounds(day)) for name in DATE_TOOLS for day in (D2, D5)]
    assert all("error" not in json.loads(raw) for raw in responses), responses
    assert _digest(responses) == "33dd87faa1a517912885e437dd2741df2461c9f19b844e4789f9adf0e1d12d75"


def _add_summary(engine, ids):
    return engine._dag.add_node(SummaryNode(
        session_id=SESSION, depth=0, summary="firing log", token_count=4,
        source_token_count=12, source_ids=list(ids), source_type="messages",
        created_at=D5.timestamp(), earliest_at=D5.timestamp(), latest_at=D5.timestamp(),
    ))


def test_lineage_date_bounds(engine, monkeypatch):
    ids = _seed(engine, monkeypatch)
    source_ids = [ids[SESSION, day] for day in (D1, D2, D3)]
    node = _add_summary(engine, source_ids)
    assert engine._dag.source_message_ids(node, limit=1, since=D2.timestamp(), until=D2.timestamp()) == [
        ids[SESSION, D2],
    ]
    assert engine._dag.source_message_ids(node, limit=3) == source_ids


def test_unbounded_sql_bytes(engine, monkeypatch):
    ids = _seed(engine, monkeypatch)
    node = _add_summary(engine, [ids[SESSION, D2]])
    trace = []
    conns = (engine._store.connection, engine._dag.connection)
    for conn in conns:
        conn.set_trace_callback(trace.append)
    try:
        engine._store.count_session_load_messages(SESSION)
        engine._store.load_session_page(SESSION)
        engine._store.search(QUERY, SESSION)
        engine._store._search_like(QUERY, SESSION)
        engine._dag.source_message_ids(node, limit=3)
    finally:
        for conn in conns:
            conn.set_trace_callback(None)
    selects = [statement for statement in trace if statement.lstrip().startswith(("SELECT", "WITH"))]
    assert len(selects) >= 5
    # The head-copy port (#3324) adds one bounded copy probe, the first statement (the session-load count's copy check);
    # every other statement is unchanged, except for one key: answers of LCM-X's own tools go last.
    selects = [without_own_answer_key(statement) for statement in selects]
    assert _digest(selects) == "76e65742760718dbfcf9e233d925e49b047ef02158f16d8e3c0dfe018545a9e9"


@pytest.mark.parametrize("mode", ("adjacent", "session", "hint"))
def test_recall_delivery_event_window(engine, monkeypatch, mode):
    engine._config.recall_adjacent_reply = mode == "adjacent"
    engine._config.recall_delivery_unit = "session" if mode == "session" else "hits"
    engine._config.recall_session_hints = mode == "hint"
    _append(engine, monkeypatch, SESSION, "earlier note", D2, D1)
    seed = _append(engine, monkeypatch, SESSION, "kiln inspection", D5, D2)
    neighbor = _append(engine, monkeypatch, SESSION, "completed inspection", D5, D2, role="assistant")
    _append(engine, monkeypatch, SESSION, "later note", D5, D3)
    raw = _date_tool(engine, "recall", _bounds(D2), detail="answer_ready")
    assert _ids(raw, "recall") == ({seed} if mode == "hint" else {seed, neighbor})
    if mode == "hint":
        hit, = json.loads(raw)["hits"]
        assert hit["session_hint"] == f"lcm_load_session(session_id={SESSION!r}, anchor_store_id={seed})"


@pytest.mark.parametrize("mode", ("adjacent", "session", "hint"))
def test_recall_delivery_uses_write_time_for_late_observation(engine, monkeypatch, mode):
    engine._config.recall_adjacent_reply = mode == "adjacent"
    engine._config.recall_delivery_unit = "session" if mode == "session" else "hits"
    engine._config.recall_session_hints = mode == "hint"
    late = D5 + timedelta(seconds=301)
    seed = _append(engine, monkeypatch, SESSION, "kiln inspection", D5, late if mode == "hint" else D5)
    reply = _append(engine, monkeypatch, SESSION, "completed inspection", D5, late, role="assistant")
    raw = _date_tool(engine, "recall", _bounds(D5), detail="answer_ready")
    assert _ids(raw, "recall") == ({seed} if mode == "hint" else {seed, reply})
    if mode == "hint":
        hit, = json.loads(raw)["hits"]
        assert hit["session_hint"] == f"lcm_load_session(session_id={SESSION!r}, anchor_store_id={seed})"


@pytest.mark.parametrize("method", ("fts", "like"))
def test_copy_suppression_event_window(engine, monkeypatch, method):
    messages = engine._store
    first = _append(engine, monkeypatch, SESSION, "kiln logs", D2, D1)
    second = _append(engine, monkeypatch, SESSION, "kiln logs", D5, D2)
    third = _append(engine, monkeypatch, SESSION, "kiln logs", D3, D2)
    assert message_copy.mark_copies(messages)["copies_marked"] == 2
    search = messages.search if method == "fts" else messages._search_like

    def search_ids(day, same_time=False):
        return {r["store_id"] for r in search(
            QUERY, SESSION, hide_copies=True, hide_copies_same_observed_at=same_time, **_bounds(day),
        )}

    assert search_ids(D1) == {first}
    assert search_ids(D2) == {second, third}  # Their marked canonical is outside the window.
    assert search_ids(D2, same_time=True) == {second, third}
    assert {r["store_id"] for r in search(QUERY, SESSION, hide_copies=True)} == {first}
    assert {r["store_id"] for r in search(
        QUERY, SESSION, hide_copies=True, hide_copies_same_observed_at=True,
    )} == {first, second, third}
    kept_in_window = _append(engine, monkeypatch, SESSION, "kiln safety", D5, D2)
    _append(engine, monkeypatch, SESSION, "kiln safety", D2, D2)
    assert message_copy.mark_copies(messages)["copies_marked"] == 1
    assert search_ids(D2, same_time=True) == {second, third, kept_in_window}
    lo, hi = _bounds(D2).values()
    assert _bounded_copy_occurrences(messages.connection, {first}, lo, hi, event_time_dates=True) == {
        first: (2, third, D3.timestamp()),
    }


def _make_legacy(conn):
    with conn:
        conn.execute("DROP INDEX IF EXISTS idx_msg_conversation_observed")
        conn.execute("ALTER TABLE messages DROP COLUMN observed_at")


@pytest.mark.parametrize("legacy", (False, True), ids=("current", "legacy"))
@pytest.mark.parametrize("fts", (True, False), ids=("fts", "like"))
def test_readonly_search(engine, monkeypatch, legacy, fts):
    ids = _seed(engine, monkeypatch)
    if legacy:
        _make_legacy(engine._store.connection)
    day = D5 if legacy else D2
    expected = {ids[SESSION, d] for d in ((D1, D2, D3) if legacy else (D2,))}
    path = engine._store.db_path
    reader = ReadOnlyMessageStore(
        path, sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True), config=LCMConfig(),
        hermes_home=engine._hermes_home, stem_usable=False, fts_usable=fts,
    )
    with closing(reader):
        assert {r["store_id"] for r in reader.search(QUERY, SESSION, **_bounds(day))} == expected


def test_legacy_readonly_bounded_fulltext_grep(engine, monkeypatch):
    fire_id = _append(engine, monkeypatch, SESSION, "kiln fire", D1, D1)
    _append(engine, monkeypatch, SESSION, "kiln water", D2, D1)
    conn = engine._store.connection
    _make_legacy(conn)
    with conn:
        conn.execute("ALTER TABLE messages DROP COLUMN ingested_at")
        conn.execute("ALTER TABLE messages DROP COLUMN observed_at_source")
    path = engine._store.db_path
    reader = ReadOnlyMessageStore(
        path, sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True), config=LCMConfig(),
        hermes_home=engine._hermes_home, stem_usable=False,
    )
    with closing(reader), monkeypatch.context() as patch:
        assert reader.count_session_load_messages(SESSION, time_from=D2.timestamp()) == 1
        assert reader.count_session_load_messages(SESSION, time_to=D1.timestamp()) == 1

        like_calls = []
        search_like = reader._search_like

        def track_like(*args, **kwargs):
            like_calls.append(True)
            return search_like(*args, **kwargs)

        patch.setattr(engine, "_store", reader)
        patch.setattr(reader, "_search_like", track_like)
        result = tools.lcm_grep({
            "query": "kiln fire", "mode": "full_text", "session_scope": "current",
            "time_from": D1.timestamp(), "time_to": D2.timestamp(),
        }, engine=engine)
        assert _ids(result, "grep-current") == {fire_id}
        assert not like_calls


@pytest.mark.parametrize("legacy", (False, True), ids=("current", "legacy"))
@pytest.mark.parametrize("binary", (False, True), ids=("exact", "binary"))
def test_chunk_knn_event_window(engine, monkeypatch, legacy, binary):
    ids = _seed(engine, monkeypatch)
    current_ids = [ids[SESSION, day] for day in (D1, D2, D3)]
    engine._config.embedding_binary_prescreen = binary
    with closing(VectorStore(engine._store.db_path, config=engine._config)) as vectors:
        vectors.register_profile("mock-model", "mock", 2, task="chunk")
        identity = vectors._identity_from_profile(vectors._current_chunk_profile())
        for store_id in current_ids:
            vectors.record_chunk_embedding(
                f"{store_id}:0", "mock-model", [1.0, 0.0], store_id=store_id, chunk_index=0,
                char_start=0, char_end=3, token_estimate=1, identity=identity,
            )
    if legacy:
        _make_legacy(engine._store.connection)
    day = D5 if legacy else D2
    expected = current_ids if legacy else [ids[SESSION, D2]]
    # Constructor-free read view exercises the schema as shipped without upgrading it.
    with closing(ReadOnlyVectorStore(engine._store.db_path, config=engine._config)) as vectors:
        lo, hi = _bounds(day).values()
        result = vectors.knn_chunks(
            [1.0, 0.0], model="mock-model", provider="mock", since=lo, until=hi,
            scan_max_rows=0 if binary else 10,
        )
        assert {hit[0] for hit in result} == {f"{i}:0" for i in expected}
        assert result.coverage == ("full_approx" if binary else "full")


def _has_index(engine):
    return engine._store.connection.execute(
        "SELECT 1 FROM sqlite_schema WHERE type = 'index' AND name = ?", (INDEX,),
    ).fetchone() is not None


def test_only_apply_builds_index(engine, monkeypatch):
    assert not _has_index(engine)
    messages = [{"role": "user", "content": "kiln reading", "timestamp": D2.timestamp()}]
    engine.ingest(messages)
    engine.compress(messages, current_tokens=1)
    assert engine._assemble_context(None, messages)
    ids = _seed(engine, monkeypatch)
    assert not _has_index(engine)
    bounds = _bounds(D2)
    before = {name: _ids(_date_tool(engine, name, bounds), name) for name in DATE_TOOLS}
    for name in DATE_TOOLS:
        _date_tool(engine, name, {})
    tools.lcm_recent({"period": PERIODS[0]}, engine=engine)
    assert not _has_index(engine)
    count = engine._store.connection.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
    dry_run = handle_lcm_command("doctor repair event-index", engine)
    assert f"messages: {count}" in dry_run and "dry-run" in dry_run
    assert not _has_index(engine)
    assert "status: built" in handle_lcm_command("doctor repair event-index apply", engine)
    assert _has_index(engine)
    assert "status: present" in handle_lcm_command("doctor repair event-index apply", engine)
    assert {name: _ids(_date_tool(engine, name, bounds), name) for name in DATE_TOOLS} == before
    assert ids[SESSION, D2] in before["load"]


def test_session_count_plan_uses_event_index(engine, monkeypatch):
    _seed(engine, monkeypatch)
    conn = engine._store.connection
    assert "status: built" in handle_lcm_command("doctor repair event-index apply", engine)
    where, args = engine._store._session_load_where(SESSION, roles=None, **_bounds(D2))
    plan = conn.execute(f"EXPLAIN QUERY PLAN SELECT COUNT(*) FROM messages WHERE {' AND '.join(where)}", args)
    assert any(INDEX in row[3] and "<expr>>?" in row[3] for row in plan)


def test_apply_rebuilds_old_event_index(engine, monkeypatch):
    row_id = _append(engine, monkeypatch, SESSION, "kiln report", D5, D5 + timedelta(seconds=301))
    messages = engine._store
    conn = messages.connection
    before = messages.get(row_id)
    conn.execute(f"CREATE INDEX {INDEX} ON messages(session_id, COALESCE(observed_at, timestamp))")

    assert "status: built" in handle_lcm_command("doctor repair event-index apply", engine)
    sql, = conn.execute("SELECT sql FROM sqlite_schema WHERE name = ?", (INDEX,)).fetchone()
    assert sql.endswith(f"ON messages(session_id, {store._message_event_time_sql(enabled=True)})")
    where, args = messages._session_load_where(SESSION, **_bounds(D5))
    plan = conn.execute(f"EXPLAIN QUERY PLAN SELECT COUNT(*) FROM messages WHERE {' AND '.join(where)}", args)
    assert any(INDEX in row[3] and "<expr>>?" in row[3] for row in plan)
    assert messages.count_session_load_messages(SESSION, **_bounds(D5)) == 1
    assert messages.get(row_id) == before
    assert "status: present" in handle_lcm_command("doctor repair event-index apply", engine)


def test_bounded_fulltext_plan_skips_event_index(engine, monkeypatch):
    ids = _seed(engine, monkeypatch)
    messages = engine._store
    assert store.ensure_event_time_index(messages.connection) == "built"
    path = messages.db_path
    reader = ReadOnlyMessageStore(
        path, sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True), config=LCMConfig(),
        hermes_home=engine._hermes_home, stem_usable=False,
    )
    with closing(reader):
        for search_store in (messages, reader):
            conn = search_store.connection
            statements = []
            conn.set_trace_callback(statements.append)
            try:
                hits = search_store.search(QUERY, SESSION, **_bounds(D2))
            finally:
                conn.set_trace_callback(None)
            assert {hit["store_id"] for hit in hits} == {ids[SESSION, D2]}
            ranked_sql = [sql for sql in statements if "WITH ranked_keys" in sql]
            assert ranked_sql
            for sql in ranked_sql:
                details = [row[3] for row in conn.execute(f"EXPLAIN QUERY PLAN {sql}")]
                assert any("VIRTUAL TABLE INDEX" in detail for detail in details), details
                assert all(INDEX not in detail for detail in details), details


def test_date_bound_schema_descriptions():
    from hermes_lcm import schemas

    for schema in (schemas.LCM_GREP, schemas.LCM_RECALL, schemas.LCM_LOAD_SESSION):
        for bound in ("time_from", "time_to"):
            desc = schema["parameters"]["properties"][bound]["description"]
            assert "trustworthy one (not before 2000 and not more than 5 minutes after LCM stored it)" in desc
            assert "else its stored time" in desc
