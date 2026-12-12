"""Current-turn chunk lag is distinct from missing semantic history (#3359)."""

import json
import sqlite3
from contextlib import closing
from types import SimpleNamespace

import pytest

from hermes_lcm import command, embedding_maintenance, embedding_provider, tools
from hermes_lcm.dag import SummaryNode
from hermes_lcm.ingest_protection import embedding_privacy_revision
from hermes_lcm.vector_store import VectorStore
from tests.test_command_status import status_engine
from tests.test_issue_1014_incremental_embedding import FakeProvider
from tests.test_lcm_recall import CURRENT, recall_engine  # noqa: F401 - shared pytest fixture

REASON = "chunk semantic index catching up"
RETRY = "chunk semantic index has 1 rows awaiting /lcm embed backfill --apply --retry-uncertain --corpus chunks"
SCAN_KEYS = {"scan_max_store_id", "pending_at_scan"}
TIMESTAMP = 1700000000


def _append(engine, session=CURRENT, role="user"):
    return engine._store.append(session, {"role": role, "content": "cobalt fixture history", "timestamp": TIMESTAMP})


@pytest.fixture
def indexed_store(recall_engine, request, monkeypatch):  # noqa: F811 - pytest fixture
    engine = recall_engine
    provider_name = getattr(request, "param", "openai-compatible")
    model = "fixture-model"
    engine._config.embedding_provider = provider_name
    engine._config.embedding_model = model
    engine._config.rerank_enabled = False
    engine._config.ollama_base_url = "https://ollama.example.invalid"
    engine._config.embedding_auto_catchup_enabled = True
    provider = FakeProvider(provider_name, model)
    queries = []
    probe = {"provider": provider_name, "model": model, "available": True, "probed": False, "detail": None}
    monkeypatch.setattr(embedding_maintenance, "local_model_state", lambda config: ("present", ""))
    monkeypatch.setattr(tools, "probe_provider_availability", lambda config: probe)
    # Exercise the scheduler's registered-profile fallback without credentials.
    monkeypatch.setattr(embedding_provider, "probe_provider_availability",
                        lambda config: {"available": False})
    monkeypatch.setattr(tools, "default_semantic_cpu_limited", lambda config: False)
    monkeypatch.setattr(tools, "_resolve_recall_provider", lambda *a, **k: provider)
    monkeypatch.setattr(command, "resolve_provider", lambda *a, **k: provider)
    monkeypatch.setattr(tools, "_lcm_grep_embed_query",
                        lambda provider, text, **kw: queries.append(kw["task"]) or [1.0, 0.0])

    monkeypatch.setattr(tools.time, "time", lambda: TIMESTAMP)
    _append(engine, "history")
    node = engine._dag.add_node(SummaryNode(session_id="history", depth=0, summary="cobalt fixture summary",
                                            created_at=TIMESTAMP, latest_at=TIMESTAMP))
    revision = "" if provider_name == "fastembed" else embedding_privacy_revision(engine._config)
    with closing(VectorStore(engine._store.db_path, config=engine._config)) as store:
        store.register_profile(model, provider_name, 2, revision=revision)
        identity = store.capture_identity(model, provider=provider_name)
        store.record_embedding(str(node), "summary", model, [1.0, 0.0], identity=identity)
        store.register_profile(model, provider_name, 2, revision=revision, task="chunk")
        chunk = command._chunk_current_profile(store.connection)["identity_hash"]
    command._record_embedding_catchup(engine._store.db_path, "summary", identity.identity_hash, False)
    return SimpleNamespace(engine=engine, key=f"embedding_catchup:chunk:{chunk}",
                           identity=chunk, queries=queries, probe=probe)


def _backfill(indexed_store, *, policy="", limit=100):
    engine = indexed_store.engine
    result = command._chunk_backfill_run(engine._config, engine._store.db_path, apply=True, limit=limit,
                                        policy=policy, incremental=True, confirm_raw_text=True, retry_uncertain=False)
    assert isinstance(result, dict) and result["error"] is None, result
    return result


def _record(store):
    with closing(sqlite3.connect(store.engine._store.db_path)) as conn:
        return json.loads(conn.execute("SELECT value FROM metadata WHERE key=?", (store.key,)).fetchone()[0])


def _write_record(store, record):
    with closing(sqlite3.connect(store.engine._store.db_path)) as conn, conn:
        conn.execute("INSERT OR REPLACE INTO metadata VALUES (?, ?)", (store.key, json.dumps(record)))


def _scan_record(store, *, pending=0):
    with closing(sqlite3.connect(store.engine._store.db_path)) as conn:
        scan_max = conn.execute("SELECT MAX(store_id) FROM messages").fetchone()[0]
    _write_record(store, dict(remaining=True, operator_retry=0, updated_at=TIMESTAMP,
                              scan_max_store_id=scan_max, pending_at_scan=pending))


def _recall(store):
    return tools.lcm_recall({"query": "cobalt", "scope_bias": 0.0}, engine=store.engine)


def _insert_after_scan(monkeypatch, store, append):
    write = command._record_embedding_catchup

    def append_then_write(db_path, task, *args, **kwargs):
        if task == "chunk":
            append()
        return write(db_path, task, *args, **kwargs)

    monkeypatch.setattr(command, "_record_embedding_catchup", append_then_write)


def test_complete_scan_records_no_pending_or_newer_rows(indexed_store):
    assert _backfill(indexed_store)["remaining"] == 0
    record = _record(indexed_store)
    assert record["remaining"] is False
    assert {key: record[key] for key in SCAN_KEYS} == dict(
        scan_max_store_id=1, pending_at_scan=0,
    )
    assert json.loads(_recall(indexed_store))["degraded"] is False


def _append_turn(engine, case):
    if case in {"no-user-own-rows-only", "no-user-other-session"}:
        _append(engine, role="assistant")
        if case == "no-user-other-session":
            _append(engine, "other")
        return
    if case == "other-session":
        _append(engine, "other")
    if case == "before-last-user":
        _append(engine, role="assistant")
    _append(engine)
    _append(engine, role="assistant")
    if case == "no-session":
        engine.current_session_id = ""


@pytest.mark.parametrize("case", [
    "current-turn", "other-session", "before-last-user",
    "no-user-own-rows-only", "no-user-other-session", "no-session",
])
def test_rows_arriving_between_scan_and_write(indexed_store, monkeypatch, case):
    engine = indexed_store.engine
    engine._session_id = "side-channel"
    _insert_after_scan(monkeypatch, indexed_store, lambda: _append_turn(engine, case))
    assert _backfill(indexed_store)["remaining"] == 0
    record = _record(indexed_store)
    assert record["remaining"] is True
    payload = json.loads(_recall(indexed_store))
    if case in {"current-turn", "no-user-own-rows-only"}:
        assert payload["degraded"] is False
        assert "degraded_reason" not in payload
    else:
        assert payload["degraded_reason"] == REASON
    assert {key: record[key] for key in SCAN_KEYS} == dict(
        scan_max_store_id=1, pending_at_scan=0,
    )


@pytest.mark.parametrize("pending", [2, None, False, 0.0], ids=["pending", "unknown", "boolean", "float"])
def test_recall_requires_integer_zero_pending_at_scan(indexed_store, pending):
    _backfill(indexed_store)
    _scan_record(indexed_store, pending=pending)
    _append_turn(indexed_store.engine, "current-turn")
    assert json.loads(_recall(indexed_store))["degraded_reason"] == REASON


@pytest.mark.parametrize("mode", ["positive", "incomplete", "override"])
def test_pass_records_pending_or_unknown(indexed_store, monkeypatch, mode):
    if mode == "positive":
        _append(indexed_store.engine, "history")
    if mode == "incomplete":
        monkeypatch.setattr(command, "_CHUNK_INFLIGHT_SCAN_ROWS", 0)
    _insert_after_scan(monkeypatch, indexed_store, lambda: _append_turn(indexed_store.engine, "current-turn"))
    _backfill(indexed_store, policy="full" if mode == "override" else "", limit=1)
    assert json.loads(_recall(indexed_store))["degraded_reason"] == REASON
    record = _record(indexed_store)
    assert record["remaining"] is True
    assert record["pending_at_scan"] == (1 if mode == "positive" else None)


def test_old_record_still_discloses(indexed_store):
    _backfill(indexed_store)
    engine = indexed_store.engine
    command._record_embedding_catchup(engine._store.db_path, "chunk", indexed_store.identity, True)
    record = _record(indexed_store)
    assert record == dict(remaining=True, operator_retry=0, updated_at=TIMESTAMP)
    _append_turn(engine, "current-turn")
    assert json.loads(_recall(indexed_store))["degraded_reason"] == REASON
    assert _record(indexed_store) == record
    # The next scan replaces the legacy receipt with current scan evidence.
    _backfill(indexed_store)
    assert SCAN_KEYS <= _record(indexed_store).keys()


def test_manual_marker_preserves_scan_keys(indexed_store):
    _backfill(indexed_store)
    initial = _record(indexed_store)
    for scan_keys in (dict(scan_max_store_id=1, pending_at_scan=0), {}):
        before = {key: value for key, value in initial.items() if key not in SCAN_KEYS}
        before.update(scan_keys)
        _write_record(indexed_store, before)
        _append(indexed_store.engine)
        assert _record(indexed_store) == dict(before, remaining=True)


def test_operator_retry_survives_suppressed_reason(indexed_store, monkeypatch):
    _backfill(indexed_store)
    _scan_record(indexed_store)
    _append_turn(indexed_store.engine, "current-turn")
    count = command._embedding_inflight_counts
    monkeypatch.setattr(command, "_embedding_inflight_counts",
                        lambda conn, identity: (0, 1) if identity == indexed_store.identity else count(conn, identity))
    assert json.loads(_recall(indexed_store))["degraded_reason"] == RETRY


def test_continuation_can_read_forced_remaining(indexed_store, monkeypatch):
    _insert_after_scan(monkeypatch, indexed_store, lambda: _append_turn(indexed_store.engine, "current-turn"))
    assert _backfill(indexed_store)["remaining"] == 0
    assert _record(indexed_store)["pending_at_scan"] == 0
    with closing(sqlite3.connect(indexed_store.engine._store.db_path)) as conn:
        assert conn.execute("SELECT json_extract(value, '$.remaining') FROM metadata WHERE key=?",
                            (indexed_store.key,)).fetchone() == (1,)


def test_session_query_failure_preserves_reason(indexed_store, monkeypatch):
    _backfill(indexed_store)
    _scan_record(indexed_store)
    _append_turn(indexed_store.engine, "current-turn")
    attempted = []
    connect = sqlite3.connect

    def authorize(action, table, column, *_args):
        if action == sqlite3.SQLITE_READ and table == "messages" and column == "role":
            attempted.append(True)
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    def connect_with_failure(*args, **kwargs):
        conn = connect(*args, **kwargs)
        if kwargs.get("timeout") == 0.05:
            conn.set_authorizer(authorize)
        return conn

    monkeypatch.setattr(sqlite3, "connect", connect_with_failure)
    assert json.loads(_recall(indexed_store))["degraded_reason"] == REASON
    assert attempted


@pytest.mark.parametrize("indexed_store", ["fastembed", "openai-compatible"], indirect=True)
def test_current_turn_matches_a_caught_up_answer(indexed_store):
    _backfill(indexed_store)
    _scan_record(indexed_store)
    _append_turn(indexed_store.engine, "current-turn")
    answer = _recall(indexed_store)
    payload = json.loads(answer)
    assert payload["degraded"] is False and "degraded_reason" not in payload
    assert payload["provenance"]["coverage"]["summary"] == "full"
    assert payload["provenance"]["coverage"]["chunk"] == "full"
    assert indexed_store.queries == ["summary", "chunk"]
    _write_record(indexed_store, dict(remaining=False, operator_retry=0, updated_at=TIMESTAMP))
    assert _recall(indexed_store) == answer


@pytest.mark.parametrize("indexed_store", ["fastembed", "openai-compatible"], indirect=True)
@pytest.mark.parametrize("case", ["other-session", "before-last-user"])
def test_outside_turn_preserves_base_answer(indexed_store, case):
    _backfill(indexed_store)
    _scan_record(indexed_store)
    _append_turn(indexed_store.engine, case)
    answer = _recall(indexed_store)
    payload = json.loads(answer)
    assert payload["degraded_reason"] == REASON
    local = indexed_store.probe["provider"] == "fastembed"
    for arm in ("summary", "chunk"):
        assert payload["provenance"]["coverage"][arm] == ("none" if local else "full")
    assert indexed_store.queries == ([] if local else ["summary", "chunk"])
    _write_record(indexed_store, dict(remaining=True, operator_retry=0, updated_at=TIMESTAMP))
    assert _recall(indexed_store) == answer
    if not local:
        _write_record(indexed_store, dict(remaining=False, operator_retry=0, updated_at=TIMESTAMP))
        assert payload.pop("degraded_reason") == REASON
        payload["degraded"] = False
        assert json.dumps(payload) == _recall(indexed_store)


@pytest.mark.parametrize("indexed_store", ["fastembed"], indirect=True)
@pytest.mark.parametrize("pending", [1, None], ids=["pending", "unknown"])
def test_pending_at_scan_skips_both_local_vector_arms(indexed_store, monkeypatch, pending):
    _backfill(indexed_store)
    engine = indexed_store.engine
    _append(engine, "history")  # This row has no vector when the scan record is set.
    _scan_record(indexed_store, pending=pending)
    _append_turn(engine, "current-turn")
    monkeypatch.setattr(tools, "_lcm_grep_embed_query",
                        lambda *a, **k: pytest.fail("partial index semantic query"))

    payload = json.loads(_recall(indexed_store))
    assert payload["degraded_reason"] == REASON
    coverage = payload["provenance"]["coverage"]
    assert coverage["summary"] == "none"
    assert coverage["chunk"] == "none"


@pytest.mark.parametrize("indexed_store", ["fastembed"], indirect=True)
def test_doctor_and_health_keep_the_chunk_reason(indexed_store):
    _backfill(indexed_store)
    _scan_record(indexed_store)
    engine, probe = indexed_store.engine, indexed_store.probe
    _append_turn(engine, "current-turn")
    assert f"chunks: {REASON}" in tools._embedding_readiness(engine, probe)
    health = tools._embedding_provider_health_check(engine)
    assert f"chunks: {REASON}" in health["detail"]["readiness"]
    _write_record(indexed_store, dict(remaining=True, operator_retry=0, updated_at=TIMESTAMP))
    assert tools._embedding_provider_health_check(engine) == health


def test_session_spanning_reader_keeps_the_reason(indexed_store):
    _backfill(indexed_store)
    _scan_record(indexed_store)
    _append_turn(indexed_store.engine, "current-turn")
    indexed_store.engine._reader_any_session = True
    assert json.loads(_recall(indexed_store))["degraded_reason"] == REASON


@pytest.mark.parametrize("indexed_store", ["fastembed"], indirect=True)
def test_positional_only_replacement_is_called_in_recall(indexed_store, monkeypatch):
    _backfill(indexed_store)
    _scan_record(indexed_store)
    _append_turn(indexed_store.engine, "current-turn")
    calls = []
    original = tools._lcm_recall_catchup_reason

    def reason(*args):
        calls.append(args[2])
        if len(calls) > 2:
            return f"{args[2]} fixture reason"
        return original(*args)

    monkeypatch.setattr(tools, "_lcm_recall_catchup_reason", lambda *a: reason(*a))
    assert json.loads(_recall(indexed_store))["degraded_reason"] == "summary fixture reason; chunk fixture reason"
    assert calls == ["summary", "chunk", "summary", "chunk"]


def test_active_cloud_append_matches_a_caught_up_answer(indexed_store):
    _backfill(indexed_store)
    _append_turn(indexed_store.engine, "current-turn")
    record = _record(indexed_store)
    assert record["remaining"] is True
    answer = _recall(indexed_store)
    assert "degraded_reason" not in json.loads(answer)
    assert record["pending_at_scan"] == 0
    _write_record(indexed_store, dict(record, remaining=False))
    assert _recall(indexed_store) == answer


@pytest.mark.parametrize("indexed_store", ["openai-compatible", "ollama"], indirect=True)
def test_manual_only_catchup_keeps_the_reason(indexed_store):
    engine = indexed_store.engine
    if indexed_store.probe["provider"] == "openai-compatible":
        engine._config.embedding_auto_catchup_enabled = False
    _backfill(indexed_store)
    _scan_record(indexed_store)
    _append_turn(engine, "current-turn")
    assert not embedding_maintenance._cloud_embedding_catchup_active(
        engine._config, lambda: engine._store.connection
    )
    assert not embedding_provider._automatic_chunks_allowed(engine._config)
    assert json.loads(_recall(indexed_store))["degraded_reason"] == REASON


@pytest.mark.parametrize("use_override", [False, True], ids=["active-control", "inactive-override"])
def test_chunk_catchup_reason_uses_current_profile(indexed_store, monkeypatch, use_override):
    engine = indexed_store.engine
    _backfill(indexed_store)
    model = indexed_store.probe["model"]
    override = FakeProvider("ollama", model)
    configured = FakeProvider(indexed_store.probe["provider"], model)
    revision = embedding_privacy_revision(engine._config)
    with closing(VectorStore(engine._store.db_path, config=engine._config)) as store:
        override_id = store.register_profile(model, override.provider_id, 2, revision=revision, task="chunk")
        assert store.register_profile(model, configured.provider_id, 2, revision=revision,
                                      task="chunk") == indexed_store.identity
        assert command._chunk_current_profile(store.connection)["identity_hash"] == indexed_store.identity
    override_store = SimpleNamespace(engine=engine, key=f"embedding_catchup:chunk:{override_id}")
    _scan_record(override_store)
    _scan_record(indexed_store)
    _append_turn(engine, "current-turn")
    monkeypatch.setattr(tools, "_resolve_recall_provider",
                        lambda *a, provider_override, **k: override if provider_override else configured)

    answer = json.loads(tools.lcm_recall(
        {"query": "cobalt", "scope_bias": 0.0, "include": "verbatim"},
        engine=engine, provider_override=override.provider_id if use_override else "",
    ))
    reasons = answer.get("degraded_reason", "").split("; ")
    assert (REASON in reasons) == use_override, answer


def test_older_chunk_profile_keeps_catchup_reason(indexed_store):
    engine = indexed_store.engine
    _backfill(indexed_store)
    _scan_record(indexed_store)
    _append_turn(engine, "current-turn")
    provider = FakeProvider(indexed_store.probe["provider"], indexed_store.probe["model"])
    with closing(VectorStore(engine._store.db_path, config=engine._config)) as store:
        newer_id = store.register_profile(
            "newer-model", provider.provider_id, 2,
            revision=embedding_privacy_revision(engine._config), task="chunk",
        )
        assert newer_id != indexed_store.identity
        assert command._chunk_current_profile(store.connection)["identity_hash"] == newer_id

    assert tools._recall_catchup_reason(engine, provider, "chunk") == REASON


def test_recall_before_next_user_row_uses_latest_stored_turn(indexed_store):
    _backfill(indexed_store)
    _scan_record(indexed_store)
    engine = indexed_store.engine
    # Until the next user row is stored, the latest stored turn is still in the prompt.
    # After that row arrives, the suffix spans two turns and the reason returns.
    _append(engine)
    _append(engine, role="assistant")
    assert "degraded_reason" not in json.loads(_recall(indexed_store))
    _append(engine)
    assert json.loads(_recall(indexed_store))["degraded_reason"] == REASON


def test_suffix_row_bound(indexed_store):
    _backfill(indexed_store)
    _scan_record(indexed_store)
    _append(indexed_store.engine)
    for _ in range(63):
        _append(indexed_store.engine, role="assistant")
    assert "degraded_reason" not in json.loads(_recall(indexed_store))
    _append(indexed_store.engine, role="assistant")
    assert json.loads(_recall(indexed_store))["degraded_reason"] == REASON


@pytest.mark.parametrize(("roles", "reason"), [
    (("assistant", "user", "tool"), REASON),
    (("user", "assistant", "tool"), None),
], ids=["user-after-first", "user-first"])
def test_suffix_user_row_must_be_first(indexed_store, roles, reason):
    _backfill(indexed_store)
    _scan_record(indexed_store)
    for role in roles:
        _append(indexed_store.engine, role=role)
    assert json.loads(_recall(indexed_store)).get("degraded_reason") == reason


def test_catchup_check_reads_only_the_bounded_suffix(indexed_store, monkeypatch):
    engine = indexed_store.engine
    with closing(sqlite3.connect(engine._store.db_path)) as conn, conn:
        conn.executemany(
            "INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
            [(CURRENT, "assistant", "cobalt fixture history", TIMESTAMP)] * 3000,
        )
    _scan_record(indexed_store)
    for role in ("assistant", "tool"):
        _append(engine, role=role)

    statements = []
    connect = sqlite3.connect

    def traced(*args, **kwargs):
        conn = connect(*args, **kwargs)
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(sqlite3, "connect", traced)
    provider = FakeProvider(indexed_store.probe["provider"], indexed_store.probe["model"])
    reason = tools._recall_catchup_reason(engine, provider, "chunk")

    message_reads = [statement for statement in statements if "FROM MESSAGES" in statement.upper()]
    statement, = message_reads
    assert "LIMIT" in statement.upper()
    with closing(connect(engine._store.db_path)) as conn:
        plan = conn.execute("EXPLAIN QUERY PLAN " + statement).fetchall()
    assert any("SEARCH messages USING INTEGER PRIMARY KEY (rowid>?)" in row[3] for row in plan)
    assert not any("idx_msg_session" in row[3] or "SCAN messages" in row[3] for row in plan), plan
    assert statement.upper().count("FROM MESSAGES") == 1
    assert reason is None


def test_status_does_not_expose_scan_keys(indexed_store, tmp_path, monkeypatch):
    _backfill(indexed_store)
    engine = status_engine(tmp_path, "cold", monkeypatch)
    engine._store = indexed_store.engine._store
    engine._config = indexed_store.engine._config
    engine.get_runtime_identity = dict
    engine._foreground_budget_seconds = lambda: (0.0, 0.0)  # lcm_status shows the settings without a session (#3401)
    raw_receipt = _record(indexed_store)
    api = tools.lcm_status({}, engine=engine)
    cli = command.handle_lcm_command("status", engine)
    receipt = json.loads(api)["embeddings"]["chunk"]["catchup"]
    assert set(receipt) == {"remaining", "operator_retry", "updated_at"}
    assert "embedding_backlog_chunks:" in cli
    assert all(key not in cli and key not in api for key in SCAN_KEYS)
    assert SCAN_KEYS <= raw_receipt.keys()
    _write_record(indexed_store, {key: value for key, value in raw_receipt.items() if key not in SCAN_KEYS})
    assert tools.lcm_status({}, engine=engine) == api
    assert command.handle_lcm_command("status", engine) == cli


def test_delayed_append_marker_after_pass_covered_row(indexed_store, monkeypatch):
    engine = indexed_store.engine
    store = engine._store
    mark = store._write_manual_chunk_backlog

    def cover_before_marking():
        assert _backfill(indexed_store)["remaining"] == 0
        assert _record(indexed_store)["remaining"] is False
        mark()

    with monkeypatch.context() as patch:
        patch.setattr(store, "_write_manual_chunk_backlog", cover_before_marking)
        appended = _append(engine)
    record = _record(indexed_store)
    assert record["remaining"] is True
    answer = _recall(indexed_store)
    assert "degraded_reason" not in json.loads(answer)
    assert record["pending_at_scan"] == 0
    assert record["scan_max_store_id"] == appended
    _backfill(indexed_store)
    assert _record(indexed_store)["remaining"] is False
    assert _recall(indexed_store) == answer
