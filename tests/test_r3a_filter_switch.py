"""Replay/live parity for the raw-message date switch."""

import ast
from contextlib import closing, contextmanager
from hashlib import sha256
from itertools import count
import json
from pathlib import Path
import sqlite3
import time
from uuid import UUID

import pytest

from hermes_lcm import config, message_copy, recall_delivery, retrieval_core, store, tools, vector_store
from hermes_lcm.config import LCMConfig
from hermes_lcm.mcp_reader import StoreReader
from hermes_lcm.readonly_store import ReadOnlyVectorStore
from hermes_lcm.rollup_periods import LOCAL_DAY_ZONE_KEY
from tests.harness import engine_context, pin_char_counter
from tests.test_lcm_recall import MockProvider, _seed_summary_vectors
from tests.test_r3a_message_event_time import D1, D2, D3, D5, NOW, OTHER, QUERY, SESSION
from tests.test_r3a_message_event_time import _add_summary, _append, _bounds, without_own_answer_key


@contextmanager
def _trace(engine, monkeypatch):
    statements = []
    connect = sqlite3.connect

    def trace(statement):
        # SQLite prefixes statements run internally by FTS with "-- ", except the reads of its own settings while it
        # prepares a search. Which search that is depends on the statement that meets a changed schema first.
        if not statement.startswith(("-- ", "PRAGMA 'main'.data_version", "SELECT k, v FROM 'main'.'")):
            statements.append(statement)

    def traced_connect(*args, **kwargs):
        connection = connect(*args, **kwargs)
        connection.set_trace_callback(trace)
        return connection

    connections = [engine._store.connection, engine._dag.connection]
    for connection in connections:
        connection.set_trace_callback(trace)
    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", traced_connect)
        try:
            yield statements
        finally:
            for connection in connections:
                connection.set_trace_callback(None)


def _seed_switch_store(engine, monkeypatch, live):
    chunks = []
    nodes = []
    for day in (D1, D2, D3):
        written = day if live else D5
        main = _append(engine, monkeypatch, SESSION, f"kiln 炉 reading {day.day}", written, day)
        _append(engine, monkeypatch, SESSION, "calibration recorded", written, day, role="assistant")
        _append(engine, monkeypatch, SESSION, "kiln 炉 backup", written, day)
        _append(engine, monkeypatch, OTHER, f"kiln 炉 sample {day.day}", written, day)
        chunk_text = f"ceramic heating {day.day}"
        chunk = _append(engine, monkeypatch, SESSION, chunk_text, written, day)
        chunks.append((chunk, len(chunk_text)))
        nodes.append((_add_summary(engine, [main, chunk]), [1.0, 0.0]))
    assert message_copy.mark_copies(engine._store)["copies_marked"] > 0
    with closing(vector_store.VectorStore(engine._store.db_path, config=engine._config)) as vectors:
        vectors.register_profile("mock-model", "mock", 2, task="chunk")
        identity = vectors._identity_from_profile(vectors._current_chunk_profile())
        for store_id, length in chunks:
            vectors.record_chunk_embedding(
                f"{store_id}:0", "mock-model", [1.0, 0.0], store_id=store_id, chunk_index=0,
                char_start=0, char_end=length, token_estimate=5, identity=identity,
            )
    _seed_summary_vectors(engine, nodes)


def _cases(engine, monkeypatch):
    for query, method in ((QUERY, "fts"), ("炉", "like")):
        for scope in ("current", "all", "session"):
            for copy_filter in ("off", "all", "same-time"):
                with monkeypatch.context() as patch:
                    if copy_filter != "off":
                        # Exercise the supported store options through the actual grep handler.
                        search = engine._store.search

                        def search_with_copies(*args, **kwargs):
                            return search(*args, **kwargs, hide_copies=True,
                                          hide_copies_same_observed_at=copy_filter == "same-time")

                        patch.setattr(engine._store, "search", search_with_copies)
                    args = {"query": query, "session_scope": scope, "limit": 25}
                    if scope == "session":
                        args["session_id"] = OTHER
                    yield f"grep-{method}-{scope}-{copy_filter}", tools.lcm_grep, args
    for mode in ("snippets", "fts", "adjacent", "session", "hint", "later", "exact", "binary", "summary", "copies"):
        config = engine._config
        config.embeddings_enabled = mode in {"exact", "binary", "summary", "copies"}
        config.recall_scan_max_rows = 100 if mode == "exact" else 0
        config.recall_adjacent_reply = mode == "adjacent"
        config.recall_delivery_unit = "session" if mode == "session" else "hits"
        config.recall_session_hints = mode == "hint"
        config.recall_later_statements = int(mode == "later")
        config.recall_hide_copies = "all" if mode == "copies" else "off"
        args = {"query": QUERY, "limit": 25}
        if mode != "snippets":
            args["detail"] = "answer_ready"
        if mode == "summary":
            args["include"] = "summaries"
        yield f"recall-{mode}", tools.lcm_recall, args
    yield "load-page", tools.lcm_load_session, {"session_id": SESSION, "limit": 2}
    yield "load-anchor", tools.lcm_load_session, {"session_id": SESSION, "anchor_store_id": 1}


def _observe(tmp_path, monkeypatch, live, enabled):
    pin_char_counter(monkeypatch)
    monkeypatch.setattr(tools, "resolve_provider", lambda _config: MockProvider())
    overrides = {} if enabled is None else {"event_time_dates": enabled}
    results = {}
    with engine_context(
        tmp_path, window=200_000, conversation_id=SESSION, embedding_provider="mock",
        embedding_model="mock-model", embeddings_enabled=False, embedding_binary_prescreen=True,
        temporal_rollups_enabled=False,
        **overrides,
    ) as engine:
        # A background stem rebuild may finish at different times across exports.
        engine._store._stem_usable = False
        with monkeypatch.context() as clock:
            clock.setattr(time, "time", NOW.timestamp)
            _seed_switch_store(engine, monkeypatch, live)
            clock.setattr(time, "monotonic", lambda: 0.0)
            clock.setattr(vector_store, "_monotonic", lambda: 0.0)
            # Keep the text of vector temporary-table SQL reproducible.
            ids = count(1)
            clock.setattr(vector_store.uuid, "uuid4", lambda: UUID(int=next(ids)))
            for case, tool, args in _cases(engine, monkeypatch):
                for window, bounds in (("unbounded", {}), ("D2", _bounds(D2)), ("D5", _bounds(D5))):
                    with _trace(engine, monkeypatch) as sql:
                        raw = tool({**args, **bounds}, engine=engine)
                    data = json.loads(raw)
                    assert "error" not in data, (case, window, data)
                    assert "message_search_error" not in data, (case, window, data)
                    assert sql, (case, window)
                    if case in {"recall-exact", "recall-binary"} and window == "unbounded":
                        assert data["provenance"]["coverage"]["chunk"] == (
                            "full" if case == "recall-exact" else "full_approx"
                        ), data
                    results[f"{case}/{window}"] = (raw, sql)
    return results


def _digest(value):
    return sha256(json.dumps(value, ensure_ascii=False).encode()).hexdigest()


def _assert_event_time_sql(actual, *, enabled):
    markers = (
        str(store._EVENT_TIME_FLOOR),
        store._message_event_time_sql(enabled=True),
        store._message_event_time_sql("k.", enabled=True),
        store._message_event_time_sql("m.", enabled=True),
    )
    for cell, (_, statements) in actual.items():
        uses_event_time = any(marker in statement for statement in statements for marker in markers)
        if not enabled:
            assert not uses_event_time, f"{cell} used event-time SQL with the switch OFF"
        else:
            # The D2 summary-only path filters summary-node dates without a raw-message date predicate.
            if not cell.endswith("/unbounded") and cell != "recall-summary/D2":
                assert uses_event_time, f"{cell} did not use event-time SQL with the switch ON"


@pytest.mark.parametrize("live", [False, True], ids=["replay", "live"])
@pytest.mark.parametrize("enabled", [False, True, None], ids=["off", "on", "default"])
def test_filter_switch_bytes(tmp_path, monkeypatch, live, enabled):
    actual = _observe(tmp_path, monkeypatch, live, enabled)
    _assert_event_time_sql(actual, enabled=enabled is not False)

    def zone_read(statement):  # The store's own day (#3280): a call asks for it up to three times, not once per hit.
        return statement.startswith("SELECT value FROM metadata WHERE key=") and LOCAL_DAY_ZONE_KEY in statement

    def earlier_part_read(statement):  # The bonus (#3920): lcm_recall asks once which chat a compaction continued.
        return statement.startswith("SELECT value FROM metadata WHERE key = 'rotation_predecessor_session:")

    earlier_part_reads = {cell: sum(map(earlier_part_read, sql)) for cell, (_raw, sql) in actual.items()}
    assert {cell for cell, reads in earlier_part_reads.items() if reads} <= {cell for cell in actual if cell.startswith("recall-")}
    assert max(earlier_part_reads.values()) == 1, earlier_part_reads
    zone_reads = {cell: sum(map(zone_read, sql)) for cell, (_raw, sql) in actual.items()}
    assert max(zone_reads.values()) <= 3, zone_reads
    actual = {cell: (raw, [without_own_answer_key(statement) for statement in sql
                           if not zone_read(statement) and not earlier_part_read(statement)])
              for cell, (raw, sql) in actual.items()}
    for index, kind in enumerate(("response", "sql")):
        observed = {cell: value[index] for cell, value in actual.items()}
        key = ("off" if enabled is False else "on", "live" if live else "replay", kind)
        assert _digest(observed) == BASELINES[key], key


# Response pins come from 1eee642fb (OFF) and 25eccf9aa (ON), including zeroed timers.
# ON and default SQL equal main 450850841. OFF SQL combines 1eee642fb's date semantics with
# main's later SQL (head-copy probes, read snapshots, adjacent-reply columns).
# The SQL was re-pinned after main moved, for the word search that ranks first (#3003), and for full scans that
# read in pieces (#2748). Without those two and the fixed join order of a summary's dated messages, all eight
# pins from before still match. The sort key for answers of LCM-X's own tools and the look at the store's own day are
# taken out before the comparison. The four SQL pins changed once more for searches in Chinese, Japanese, Korean or emoji over
# other chats: a hit counts as found only when its whole text holds every term, so ``grep-like-all`` and
# ``grep-like-session`` read a row by its id. They were written anew when SQLite's own reads of the word index's settings
# left the trace (#3280): with this trace, main at 2bec27a2d and the change gave the same fingerprints on one machine.
# And for ``load-page`` and ``load-anchor`` alone: the page no longer searches the chat for a stored summary head.
BASELINES = {
    ("off", "replay", "response"): "6c128982bb07518ba23ce8180c82459c901a2b127199985eb1b8bd3f8568063d",
    ("off", "replay", "sql"): "eaac2fa9914c9163fc124a4fed8ab52b9f0a6db6914fc9f3982d43029f205911",
    ("off", "live", "response"): "0d3c05408c04c81565171d9f918d92d91390fea156a38416c29425d7208c2d98",
    ("off", "live", "sql"): "70ceeddd9f7796602d82234826dd95af5e80271967d7ae2d4b8806877c293e2d",
    ("on", "replay", "response"): "cfc90e55353b4fe0097357b54bfbf02e325a50153406eb180154c24e8972a4f9",
    ("on", "replay", "sql"): "0db3a66da871305b796a3893505265073847f33dd41d25ec29aba7c55d2f64aa",
    ("on", "live", "response"): "0d3c05408c04c81565171d9f918d92d91390fea156a38416c29425d7208c2d98",
    ("on", "live", "sql"): "38be5e00e490b03408e251837de75eff854d453da38ca216910d8c865f535743",
}


def test_filter_default(monkeypatch):
    assert LCMConfig().event_time_dates is True
    monkeypatch.setattr(config, "lcm_env", dict)
    assert LCMConfig.from_env().event_time_dates is True


def test_filter_helpers_require_a_keyword():
    with pytest.raises(TypeError):
        store._message_event_time_sql()
    with pytest.raises(TypeError):
        recall_delivery._message_event_time({"timestamp": D5.timestamp()})
    row = {"timestamp": D5.timestamp(), "observed_at": D2.timestamp()}
    assert recall_delivery._message_event_time(row, enabled=False) == D5.timestamp()
    assert recall_delivery._message_event_time(row, enabled=True) == D2.timestamp()
    assert store._message_event_time_sql("m.", enabled=False) == "m.timestamp"


def test_summary_publication_keeps_event_span_with_date_switch_off(tmp_path, monkeypatch):
    with engine_context(
        tmp_path, conversation_id=SESSION, embeddings_enabled=False, event_time_dates=False,
    ) as engine:
        assert engine._dag._event_time_dates is False
        sources = [
            _append(engine, monkeypatch, SESSION, "kiln inspection", D5, day)
            for day in (D2, D3)
        ]
        node_id = _add_summary(engine, sources)
        span = engine._dag.connection.execute(
            "SELECT event_earliest_at, event_latest_at FROM summary_nodes WHERE node_id = ?",
            (node_id,),
        ).fetchone()
        assert span == (D2.timestamp(), D3.timestamp())


def test_filter_helper_calls_are_explicit():
    expected = {
        # Recent uses the helper for load hints, short-answer quotes, and other-chat load bounds.
        "dag.py": 3, "recall_session.py": 1, "recent.py": 3, "retrieval_core.py": 1,
        "store.py": 6, "tools.py": 2, "vector_store.py": 3,
    }
    calls = {}
    for path in Path(store.__file__).parent.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
            if name in {"_message_event_time", "_message_event_time_sql"}:
                assert any(keyword.arg == "enabled" for keyword in node.keywords), (
                    path.name, node.lineno,
                )
                calls[path.name] = calls.get(path.name, 0) + 1
    assert calls == expected


@pytest.mark.parametrize("enabled", [False, True])
def test_objects_hold_their_date_setting(tmp_path, monkeypatch, enabled):
    with engine_context(
        tmp_path, window=200_000, conversation_id=SESSION, embeddings_enabled=False,
        event_time_dates=enabled,
    ) as engine:
        row = _append(engine, monkeypatch, SESSION, "kiln inspection", D5, D2)
        ignored_env_value = "0" if enabled else "1"
        monkeypatch.setenv("LCM_EVENT_TIME_DATES", ignored_env_value)
        reader = StoreReader(engine._store.db_path, engine._hermes_home, config=engine._config)
        day = D2 if enabled else D5
        with reader._open_call() as (reader_engine, _):
            for view in (engine, reader_engine):
                assert view._store._event_time_dates is enabled
                assert view._dag._event_time_dates is enabled
                assert view._store.count_session_load_messages(SESSION, **_bounds(day)) == 1
                assert view._store.load_session_page(SESSION, **_bounds(day))[0]["store_id"] == row
        with closing(vector_store.VectorStore(engine._store.db_path, config=engine._config)) as vectors:
            assert vectors._event_time_dates is enabled


def test_pooled_vector_store_honors_each_engines_setting(tmp_path):
    with (
        engine_context(tmp_path, embeddings_enabled=False, event_time_dates=True) as on,
        engine_context(tmp_path, embeddings_enabled=False, event_time_dates=False) as off,
    ):
        for engine, expected in ((on, True), (off, False), (on, True)):
            actual = retrieval_core._run_pooled_knn(
                engine, vector_store_cls=vector_store.VectorStore, scan_rows=None,
                deadline=float("inf"), query=lambda vectors: vectors._event_time_dates,
            )
            assert actual is expected


@pytest.mark.parametrize(
    "store_type", [vector_store.VectorStore, ReadOnlyVectorStore], ids=["writable", "read-only"],
)
def test_vector_store_uses_date_setting_from_environment(tmp_path, monkeypatch, store_type):
    db_path = tmp_path / "vectors.db"
    with closing(vector_store.VectorStore(db_path, config=LCMConfig())):
        monkeypatch.setattr(config, "lcm_env", lambda: {"LCM_EVENT_TIME_DATES": "false"})
        with closing(store_type(db_path)) as vectors:
            assert vectors._event_time_dates is False


def test_message_store_uses_date_setting_from_ingest_config(tmp_path):
    with closing(store.MessageStore(
        tmp_path / "messages.db", ingest_protection_config=LCMConfig(event_time_dates=False),
    )) as messages:
        statements = []
        messages.connection.set_trace_callback(statements.append)
        messages.count_session_load_messages(SESSION, **_bounds(D2))
        assert statements
        _assert_event_time_sql({"count-session/D2": (None, statements)}, enabled=False)
        assert messages._event_time_dates is False


def test_message_store_explicit_date_setting_overrides_ingest_config(tmp_path):
    for configured in (False, True):
        settings = LCMConfig(event_time_dates=configured)
        with (
            closing(store.MessageStore(
                tmp_path / f"inherited-{configured}.db", ingest_protection_config=settings,
            )) as inherited,
            closing(store.MessageStore(
                tmp_path / f"explicit-{configured}.db", ingest_protection_config=settings,
                event_time_dates=not configured,
            )) as explicit,
        ):
            assert explicit._event_time_dates is not configured
            assert inherited._event_time_dates is configured
