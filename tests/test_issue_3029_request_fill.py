"""Manual chunk request fill, exercised through the runner and offline Voyage HTTP."""

import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing, contextmanager
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

from hermes_lcm import chunking, command, embedding_provider
from hermes_lcm.config import LCMConfig
from hermes_lcm.vector_store import VectorStore
from tests.behaviour.voyage_stub import FailureRule, FakeClock, VoyageStub
from tests.test_chunk_backfill import _seed_messages
from tests.test_issue_3232_document_cap import _inflight


_FILL_KEY = "LCM_EMBEDDING_REQUEST_FILL"
_CONTEXT = "voyage-context-3"
_PLAIN = "voyage-4-lite"


@pytest.fixture(autouse=True)
def matching_local_and_stub_token_counts(monkeypatch):
    monkeypatch.setattr(chunking, "count_tokens", len)
    monkeypatch.setattr(command, "count_tokens", len)


def _sentences(label, count):
    return "".join(f"{label} part {index:03d} ".ljust(650, "x") + ".\n" for index in range(count))


def _mixed_messages():
    return [
        *(f"short earlier {i}" for i in range(65)),
        *(_sentences(f"earlier {i}", 22) for i in range(4)),
        _sentences("over document cap", 90),
        *(f"short later {i}" for i in range(60)),
        *(_sentences(f"later {i}", 22) for i in range(6)),
    ]


def _seed(db_path, monkeypatch, messages, *, fill=None, model=_CONTEXT, max_items=1000):
    with monkeypatch.context() as env:
        if fill is None:
            env.delenv(_FILL_KEY, raising=False)
        else:
            env.setenv(_FILL_KEY, str(fill))
        config = replace(
            LCMConfig.from_env(), database_path=str(db_path), embeddings_enabled=True,
            embedding_provider="voyage", embedding_model=model,
            embedding_max_batch_items=max_items,
        )
    engine = SimpleNamespace(_config=config, _store=SimpleNamespace(db_path=db_path))
    _seed_messages(engine, [
        (i, "test-session", "history", "user", message, float(i))
        for i, message in enumerate(messages, 1)
    ], register=False)
    # Register the plain model directly when requested, as warmup ordinarily
    # chooses Voyage's contextualized chunk model.
    with closing(VectorStore(db_path, config=config)) as store:
        store.register_profile(model, "voyage", 1024, revision="privacy:off", task="chunk")
    chunks = {
        chunk.chunk_id: chunk.text
        for i, message in reversed(list(enumerate(messages, 1)))
        for chunk in chunking.chunk_message(i, "user", message)
    }
    assert len(set(chunks.values())) == len(chunks)
    return engine, chunks


def _stub(*failures):
    return VoyageStub(clock=FakeClock().now, count_tokens=len, failures=failures)


def _run(engine, *, limit=2000, apply=True, retry=False):
    report = command._chunk_backfill_run(
        engine._config, engine._store.db_path, apply=apply, limit=limit,
        retry_uncertain=retry, policy="conversational", confirm_raw_text=True,
    )
    assert isinstance(report, dict), report
    del report["duration"]
    return report


def _run_cli(engine, *, limit=2000):
    return command.handle_lcm_command(
        f"embed backfill --corpus chunks --apply --confirm-raw-text --limit {limit}", engine,
    )


def _report_values(report):
    return dict(line.split(": ", 1) for line in report.splitlines() if ": " in line)


def _failure_details(report):
    return [
        tuple(line.removeprefix("failed_detail: node_id=").split(" reason=", 1))
        for line in report.splitlines() if line.startswith("failed_detail: ")
    ]


def _text_hash(text):
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def _stored(db_path):
    with closing(sqlite3.connect(db_path)) as conn:
        return Counter(row[0] for row in conn.execute("SELECT chunk_id FROM lcm_chunk_vectors"))


@contextmanager
def _observe_transport(monkeypatch, engine, chunks, stub, *, after_response=None):
    """Use #3232's separate-writer check at the transport entry point."""
    db_path = engine._store.db_path
    ids_by_text = {text: chunk_id for chunk_id, text in chunks.items()}
    observations = []
    resolve = command.resolve_provider
    with stub.installed(), monkeypatch.context() as patch:
        patch.setattr(embedding_provider, "count_tokens", len)

        def capture_provider(*args, **kwargs):
            provider = resolve(*args, **kwargs)
            assert provider._transport is stub

            def checked_transport(*, payload, **kwargs):
                texts = (
                    [text for group in payload["inputs"] for text in group]
                    if "inputs" in payload else payload["input"]
                )
                ids = tuple(ids_by_text[text] for text in texts)
                with closing(sqlite3.connect(db_path, timeout=0)) as conn:
                    conn.execute("BEGIN IMMEDIATE")
                    inflight = _inflight(conn)
                    conn.rollback()
                dispatched = {row: req for row, (state, req) in inflight.items() if state == "dispatched"}
                assert dispatched.keys() == set(ids)
                assert len(set(dispatched.values())) == 1 and None not in dispatched.values()
                observations.append((ids, inflight, provider))
                response = stub(payload=payload, **kwargs)
                if after_response is not None:
                    after_response(response)
                return response

            provider._transport = checked_transport
            return provider

        patch.setattr(command, "resolve_provider", capture_provider)
        yield observations


def _mixed_run(db_path, monkeypatch, *, fill=None, model=_CONTEXT):
    engine, chunks = _seed(db_path, monkeypatch, _mixed_messages(), fill=fill, model=model)
    stub = _stub()
    reserved = []
    published = Counter()
    mark_inflight = command._mark_inflight
    publish = VectorStore.publish_chunk_embedding_batch_under_lease
    with _observe_transport(monkeypatch, engine, chunks, stub), monkeypatch.context() as patch:
        def capture_reservation(conn, identity, lease, ids, **kwargs):
            reserved.append(tuple(ids))
            return mark_inflight(conn, identity, lease, ids, **kwargs)

        def capture_publish(store, rows, **kwargs):
            published.update(row["chunk_id"] for row in rows)
            return publish(store, rows, **kwargs)

        patch.setattr(command, "_mark_inflight", capture_reservation)
        patch.setattr(VectorStore, "publish_chunk_embedding_batch_under_lease", capture_publish)
        report = _run(engine)
    assert report["status"] == "complete", report
    assert _stored(db_path) == published == Counter(chunks.keys())
    with closing(sqlite3.connect(db_path)) as conn:
        assert _inflight(conn) == {}
    return stub.log, report, chunks, reserved


def test_default_off_matches_unset(tmp_path, monkeypatch):
    unset = _mixed_run(tmp_path / "unset.db", monkeypatch)
    zero = _mixed_run(tmp_path / "zero.db", monkeypatch, fill=0)
    assert unset == zero
    # Recorded by running this same mixed store from an archive of 15f14c0e.
    log = json.dumps([asdict(request) for request in unset[0]], sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(log.encode()).hexdigest() == "8c76f8f44769d6ffba1a543b864ab0cb85163954fe86d9ce4a453bb2d1661784"


@pytest.mark.parametrize("model", [_CONTEXT, _PLAIN])
@pytest.mark.parametrize("fill", [0.5, 0.9])
def test_fill_packs_whole_messages(tmp_path, monkeypatch, model, fill):
    default, *_ = _mixed_run(tmp_path / "default.db", monkeypatch, model=model)
    requests, _, chunks, reserved = _mixed_run(tmp_path / "fill.db", monkeypatch, model=model, fill=fill)
    contextual = model == _CONTEXT
    token_limit = (
        embedding_provider._VOYAGE_CONTEXT_REQUEST_TOKEN_BUDGET
        if contextual else embedding_provider._VOYAGE_BATCH_TOKEN_BUDGET
    )
    over_doc = str(65 + 4 + 1)
    id_by_hash = {_text_hash(text): chunk_id for chunk_id, text in chunks.items()}
    by_message = defaultdict(set)
    seen = []
    assert len(requests) == len(reserved) < len(default)
    for request, outer_batch in zip(requests, reserved):
        assert request.status == 200
        assert request.endpoint == ("/v1/contextualizedembeddings" if contextual else "/v1/embeddings")
        ids = tuple(id_by_hash[text_hash] for text_hash in request.text_hashes)
        assert ids == outer_batch
        seen.extend(ids)
        messages = {chunk_id.split(":")[0] for chunk_id in ids}
        for message in messages:
            by_message[message].add(request.sequence)
        assert request.chunks <= 1000
        if len(messages) > 1:
            assert request.tokens <= fill * token_limit
            assert (request.inner_lists if contextual else request.chunks) <= fill * 1000
    assert seen == list(chunks)
    assert all(len(sequences) == 1 for message, sequences in by_message.items() if message != over_doc)
    assert len(by_message[over_doc]) == 1  # This long message fits one request on both endpoints.
    if contextual:
        request = requests[next(iter(by_message[over_doc])) - 1]
        assert request.inner_lists > len({chunk_id.split(":")[0] for chunk_id in reserved[request.sequence - 1]})


def test_manual_limit_finishes_message_and_resumes_at_next_one(tmp_path, monkeypatch):
    db_path = tmp_path / "limit.db"
    engine, chunks = _seed(db_path, monkeypatch, ["older", _sentences("newest", 3)], fill=0.5)
    stub = _stub()
    apply = "embed backfill --corpus chunks --apply --confirm-raw-text --limit 2"
    with _observe_transport(monkeypatch, engine, chunks, stub) as requests:
        first = command.handle_lcm_command(apply, engine)
        assert "status: complete" in first and "embedded: 3" in first
        assert _stored(db_path) == Counter(["2:0", "2:1", "2:2"])
        second = command.handle_lcm_command(apply, engine)
        assert "status: complete" in second and "embedded: 1" in second
    assert [ids for ids, _, _ in requests] == [("2:0", "2:1", "2:2"), ("1:0",)]


@pytest.mark.parametrize(("fill", "expected"), [(0, ("2:0",)), (0.5, ("2:0", "2:1"))])
def test_dry_run_matches_apply_selection_at_manual_limit(tmp_path, monkeypatch, fill, expected):
    db_path = tmp_path / "preview.db"
    engine, chunks = _seed(db_path, monkeypatch, ["older", _sentences("newest", 2)], fill=fill)
    stub = _stub()
    with _observe_transport(monkeypatch, engine, chunks, stub) as requests:
        preview = command.handle_lcm_command("embed backfill --corpus chunks --limit 1", engine)
        assert not requests
        applied = _run_cli(engine, limit=1)

    assert [ids for ids, _, _ in requests] == [expected]
    assert _report_values(preview)["selected"] == _report_values(applied)["selected"] == str(len(expected))


def _first_429(db_path, monkeypatch, fill):
    engine, chunks = _seed(
        db_path, monkeypatch, [f"short {i}" for i in range(120)], fill=fill, max_items=100,
    )
    stub = _stub(FailureRule(429, sequence=1, retry_after=17))
    breaker_during_requests = []
    with _observe_transport(monkeypatch, engine, chunks, stub) as requests:
        # Record the breaker at the start of each transport call, before success can reset it.
        with monkeypatch.context() as patch:
            call = VoyageStub.__call__

            def track_breaker(transport, **kwargs):
                breaker_during_requests.append(requests[-1][2].breaker._failures)
                return call(transport, **kwargs)

            patch.setattr(VoyageStub, "__call__", track_breaker)
            report = _run_cli(engine)
    refused = set(requests[0][0])
    with closing(sqlite3.connect(db_path)) as conn:
        assert _inflight(conn) == {}
        assert conn.execute(
            "SELECT 1 FROM metadata WHERE key=?", (command._EMBEDDING_BACKFILL_CLAIM_KEY,),
        ).fetchone() is None
    fields = _report_values(report)
    if fill:
        assert fields["status"] == "complete" and fields["failed"] == fields["remaining"] == "0"
        assert fields["embedded"] == fields["selected"] == str(len(chunks))
        assert fields["request_fill_backed_off"] == "rate_limit" and fields["retry_after_s"] == "17"
        assert _failure_details(report) == []
        assert _stored(db_path) == Counter(chunks.keys())
        hashes = tuple(map(_text_hash, chunks.values()))
        assert [request.text_hashes for request in stub.log] == [
            hashes[:50], hashes[:32], hashes[32:64], hashes[64:96], hashes[96:],
        ]
        for ids, inflight, _ in requests[1:]:
            for row_id in refused.intersection(ids):
                assert inflight[row_id][1] != requests[0][1][row_id][1]
    else:
        assert refused.isdisjoint(requests[1][1])
        assert refused.isdisjoint(_stored(db_path))
        assert {row_id for row_id, _ in _failure_details(report)} == refused
        assert fields["status"] == "partial" and int(fields["remaining"]) == len(refused)
    return (
        [(request.chunks, request.status) for request in stub.log],
        breaker_during_requests,
        requests[-1][2].breaker._failures,
    )


def test_first_429_replays_filled_rows_in_order_and_resets_breaker(tmp_path, monkeypatch):
    default = _first_429(tmp_path / "default.db", monkeypatch, 0)
    filled = _first_429(tmp_path / "filled.db", monkeypatch, 0.5)
    assert default == ([(32, 429), (32, 200), (32, 200), (24, 200)], [0, 1, 0, 0], 0)
    assert filled == ([(50, 429), (32, 200), (32, 200), (32, 200), (24, 200)], [0, 1, 0, 0, 0], 0)


def test_token_budget_backoff_uses_default_batches_and_starts_filled_again(tmp_path, monkeypatch):
    db_path = tmp_path / "budget.db"
    engine, chunks = _seed(
        db_path, monkeypatch, [f"row {i:03d}" for i in range(114)], fill=0.5, max_items=100,
    )
    clock = FakeClock()
    token_budget = 240
    stub = VoyageStub(clock=clock.now, count_tokens=len, tokens_per_minute=token_budget)
    default_batch_size = command._embedding_backfill_batch_size(100)
    assert default_batch_size * 7 < token_budget < 50 * 7
    per_run = []
    with _observe_transport(monkeypatch, engine, chunks, stub):
        for _ in range(4):
            before = len(stub.log)
            fields = _report_values(_run_cli(engine, limit=2000))
            requests = stub.log[before:]
            per_run.append([(request.chunks, request.status) for request in requests])
            first, *rest = requests
            if first.status == 429:
                assert fields["request_fill_backed_off"] == "rate_limit"
                assert int(fields["retry_after_s"]) == first.retry_after
                assert all(request.chunks <= default_batch_size for request in rest)
                clock.advance(int(fields["retry_after_s"]))
            else:
                assert "request_fill_backed_off" not in fields
                assert "retry_after_s" not in fields
    assert per_run == [
        [(50, 429), (32, 200), (32, 429), (32, 429)],
        [(50, 429), (32, 200), (32, 429), (18, 429)],
        [(50, 429), (32, 200), (18, 429)],
        [(18, 200)],
    ]
    assert fields["status"] == "complete" and fields["remaining"] == "0"
    assert _stored(db_path) == Counter(chunks.keys())
    assert Counter(h for request in stub.log if request.status == 200 for h in request.text_hashes) == Counter(
        map(_text_hash, chunks.values())
    )


def _snapshot_digest(snapshot):
    data = json.dumps(snapshot, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def _rate_budget_snapshot(db_path, monkeypatch, *, fill, model):
    engine, chunks = _seed(
        db_path, monkeypatch, [f"row {i:03d}" for i in range(100)], fill=fill, model=model, max_items=64,
    )
    # Both the filled and default batchers choose 32 rows for the first batch,
    # so both runs start from identical stores and refuse the same first rows.
    stub = VoyageStub(clock=FakeClock().now, count_tokens=len, tokens_per_minute=1)
    breaker_counts = []

    def record_breaker(_response):
        breaker_counts.append(calls[-1][2].breaker._failures)

    with _observe_transport(monkeypatch, engine, chunks, stub, after_response=record_breaker) as calls:
        report = _run_cli(engine)
    assert [(request.chunks, request.status) for request in stub.log] == [(32, 429), (32, 429)]
    assert breaker_counts == [0, 1] and calls[-1][2].breaker._failures == 2
    with closing(sqlite3.connect(db_path)) as conn:
        inflight = _inflight(conn)
    stored = _stored(db_path)
    assert not inflight and not stored
    fields = _report_values(report)
    assert fields["remaining"] == fields["selected"] == "100"
    assert fields["failed"] == "64" and fields["uncertain_remote_acceptance"] == "0"
    comparable_report = [
        line for line in report.splitlines() if not line.startswith(
            ("duration_seconds: ", "request_fill_backed_off: ", "retry_after_s: ")
        )
    ]
    snapshot = {
        "report": comparable_report,
        "requests": [asdict(request) for request in stub.log],
        "inflight": inflight,
        "stored": stored,
        "breaker_counts": [*breaker_counts, calls[-1][2].breaker._failures],
    }
    return snapshot, fields


# Recorded with fill off by running _rate_budget_snapshot on an archive of
# 67730724, with the same store seed, token budget and stand-in clock.
_ROUND_ONE_RATE_LIMIT = {
    _CONTEXT: "0efcd9d3f6dbdcb80735da94b519ef9edc9cb7a3f228e4511fec6a39a173e10c",
    _PLAIN: "b41dd7ef0a0f53a578cc2e6387933a455cf543d9625cd2c399f8012c34471f42",
}


@pytest.mark.parametrize("fallback_status", [429, 500])
def test_fallback_refusal_keeps_one_latest_failure_per_row(tmp_path, monkeypatch, fallback_status):
    db_path = tmp_path / "filled.db"
    engine, chunks = _seed(
        db_path, monkeypatch, [f"row {i:03d}" for i in range(100)], fill=0.5, max_items=100,
    )
    stub = _stub(FailureRule(429, sequence=1), FailureRule(fallback_status, sequence=2))
    with _observe_transport(monkeypatch, engine, chunks, stub) as requests:
        report = _run_cli(engine)
    assert [(request.chunks, request.status) for request in stub.log] == [(50, 429), (32, fallback_status)]
    assert requests[0][2].breaker._failures == 2
    fields = _report_values(report)
    failures = _failure_details(report)
    assert fields["status"] == ("partial" if fallback_status == 500 else "failed")
    assert fields["failed"] == str(len(failures)) == "50"
    assert Counter(row_id for row_id, _ in failures) == Counter(requests[0][0])
    assert {
        row_id for row_id, reason in failures if reason.startswith("provider_server_error:")
    } == (set(requests[1][0]) if fallback_status == 500 else set())
    with closing(sqlite3.connect(db_path)) as conn:
        uncertain_ids = requests[1][0] if fallback_status == 500 else ()
        assert {row: state for row, (state, _) in _inflight(conn).items()} == dict.fromkeys(uncertain_ids, "uncertain")
    assert not _stored(db_path)
    assert fields["request_fill_backed_off"] == "rate_limit"
    assert fields["retry_after_s"] == "1"


def test_fallback_breaker_matches_default_from_settled_429(tmp_path, monkeypatch):
    messages = [f"row {i:03d}" for i in range(100)]
    filled, chunks = _seed(tmp_path / "filled.db", monkeypatch, messages, fill=0.5, max_items=100)
    filled_stub = _stub(FailureRule(429, sequence=1), FailureRule(429, sequence=2))
    with _observe_transport(monkeypatch, filled, chunks, filled_stub) as filled_calls:
        _run_cli(filled)
    assert [(request.chunks, request.status) for request in filled_stub.log] == [(50, 429), (32, 429)]

    default, chunks = _seed(tmp_path / "default.db", monkeypatch, messages, fill=0, max_items=100)
    default_stub = _stub(FailureRule(429, sequence=1))
    with _observe_transport(monkeypatch, default, chunks, default_stub) as default_calls, monkeypatch.context() as patch:
        resolve = command.resolve_provider

        def resolve_after_settled_429(*args, **kwargs):
            provider = resolve(*args, **kwargs)
            # The first 429 published nothing and released all its claims.
            provider.breaker.record_failure()
            return provider

        patch.setattr(command, "resolve_provider", resolve_after_settled_429)
        _run_cli(default)
    assert [replace(filled_stub.log[1], sequence=1)] == default_stub.log
    assert filled_calls[-1][2].breaker._failures == default_calls[-1][2].breaker._failures == 2


def test_filled_success_matches_round_one_requests_without_backoff_lines(tmp_path, monkeypatch):
    engine, chunks = _seed(
        tmp_path / "ok.db", monkeypatch, [f"row {i:03d}" for i in range(80)], fill=0.5, max_items=100,
    )
    stub = _stub()
    with _observe_transport(monkeypatch, engine, chunks, stub):
        fields = _report_values(_run_cli(engine))
    assert fields["status"] == "complete"
    assert "request_fill_backed_off" not in fields and "retry_after_s" not in fields
    assert [request.chunks for request in stub.log] == [50, 30]
    # Recorded for this store with fill 0.5 on the same 67730724 archive.
    assert _snapshot_digest([asdict(request) for request in stub.log]) == (
        "8d9969c7473b7e8947caaa0a03b908afb1aaa89bd66aa751fec838310aebcc1e"
    )


@pytest.mark.parametrize("model", [_CONTEXT, _PLAIN])
def test_fill_off_429_report_matches_round_one(tmp_path, monkeypatch, model):
    snapshot, fields = _rate_budget_snapshot(tmp_path / "off.db", monkeypatch, fill=0, model=model)
    assert _snapshot_digest(snapshot) == _ROUND_ONE_RATE_LIMIT[model]
    assert "request_fill_backed_off" not in fields and "retry_after_s" not in fields


@pytest.mark.parametrize(("header", "expected"), [
    (None, None), ("0", None), ("-5", None), ("nan", None), ("1e300", None), ("86401", None),
    ("Wed, 21 Oct 2015 07:28:00 GMT", None), ("1", "1"), ("2.25", "3"), ("59.2", "60"), ("86400", "86400"),
])
def test_last_filled_batch_replays_and_reports_only_sensible_retry_after(tmp_path, monkeypatch, header, expected):
    engine, chunks = _seed(
        tmp_path / "last.db", monkeypatch, [f"row {i:03d}" for i in range(70)], fill=0.5, max_items=100,
    )
    stub = _stub(FailureRule(429, sequence=2))
    call = VoyageStub.__call__

    def with_retry_after(transport, **kwargs):
        response = call(transport, **kwargs)
        if response.status != 429:
            return response
        return replace(response, headers={"Retry-After": header} if header is not None else {})

    monkeypatch.setattr(VoyageStub, "__call__", with_retry_after)
    with _observe_transport(monkeypatch, engine, chunks, stub):
        fields = _report_values(_run_cli(engine))
    assert [(request.chunks, request.status) for request in stub.log] == [(50, 200), (20, 429), (20, 200)]
    assert stub.log[1].text_hashes == stub.log[2].text_hashes
    assert fields["request_fill_backed_off"] == "rate_limit" and fields.get("retry_after_s") == expected
    assert fields["status"] == "complete" and fields["failed"] == "0"
    assert "error" not in fields


@pytest.mark.parametrize(("planner_tokens", "spans"), [
    (280, [(0, 40), (40, 50), (40, 70)]),
    (140, [(0, 20), (20, 40), (20, 40), (40, 52), (52, 70)]),
])
def test_fallback_excludes_published_rows_and_includes_unsent_rows(tmp_path, monkeypatch, planner_tokens, spans):
    db_path = tmp_path / "split.db"
    engine, chunks = _seed(
        db_path, monkeypatch, [f"row {i:03d}" for i in range(70)], fill=0.5, max_items=100,
    )
    # Keep the runner's 50-row batch, but make the provider plan split it.
    monkeypatch.setattr(embedding_provider, "_VOYAGE_CONTEXT_REQUEST_TOKEN_BUDGET", planner_tokens)
    stub = _stub(FailureRule(429, sequence=2))
    published = Counter()
    publish = VectorStore.publish_chunk_embedding_batch_under_lease

    def capture_publish(store, rows, **kwargs):
        published.update(row["chunk_id"] for row in rows)
        return publish(store, rows, **kwargs)

    monkeypatch.setattr(VectorStore, "publish_chunk_embedding_batch_under_lease", capture_publish)
    with _observe_transport(monkeypatch, engine, chunks, stub):
        fields = _report_values(_run_cli(engine))
    hashes = tuple(map(_text_hash, chunks.values()))
    assert [request.text_hashes for request in stub.log] == [hashes[start:end] for start, end in spans]
    assert [request.status for request in stub.log] == [200, 429] + [200] * (len(spans) - 2)
    assert fields["status"] == "complete" and fields["failed"] == "0"
    assert published == _stored(db_path) == Counter(chunks.keys())


def test_filled_429_with_lease_loss_stops_without_backoff(tmp_path, monkeypatch):
    db_path = tmp_path / "lease-lost.db"
    engine, chunks = _seed(
        db_path, monkeypatch, [f"row {i:03d}" for i in range(70)], fill=0.5, max_items=100,
    )
    stub = _stub(FailureRule(429, sequence=1))

    def take_over_after_429(response):
        assert response.status == 429
        with closing(sqlite3.connect(db_path, isolation_level=None)) as conn:
            conn.execute(
                "UPDATE metadata SET value=json_set(value, '$.heartbeat_at', 1) WHERE key=?",
                (command._EMBEDDING_BACKFILL_CLAIM_KEY,),
            )
            lease = command._acquire_embedding_backfill_lease(conn, ttl_s=1, heartbeat_s=1)
            assert lease is not None
            identity, = conn.execute("SELECT DISTINCT identity_hash FROM lcm_embedding_backfill_inflight").fetchone()
            command._prepare_inflight_for_lease(conn, identity, lease)
            lease.release()

    with _observe_transport(monkeypatch, engine, chunks, stub, after_response=take_over_after_429) as requests:
        fields = _report_values(_run_cli(engine))
    assert [(request.chunks, request.status) for request in stub.log] == [(50, 429)]
    assert fields["status"] == "partial" and fields["stop_reason"] == "lease_lost"
    assert "request_fill_backed_off" not in fields and "retry_after_s" not in fields
    with closing(sqlite3.connect(db_path)) as conn:
        assert {row: state for row, (state, _) in _inflight(conn).items()} == dict.fromkeys(requests[0][0], "uncertain")


def test_crash_after_settled_429_recovers_without_resending_accepted_rows(tmp_path, monkeypatch):
    class ProcessCrash(BaseException):
        pass

    db_path = tmp_path / "settled.db"
    engine, chunks = _seed(
        db_path, monkeypatch, [f"row {i:03d}" for i in range(145)], fill=0.5, max_items=100,
    )
    stub = _stub(FailureRule(429, sequence=2))
    mark_inflight = command._mark_inflight
    reservations = []

    def crash_before_fallback(conn, identity, lease, ids, **kwargs):
        reservations.append(tuple(ids))
        if len(reservations) == 3:
            assert len(ids) == command._embedding_backfill_batch_size(100)
            assert tuple(ids) == reservations[1][:len(ids)]
            assert _inflight(conn) == {}
            raise ProcessCrash
        return mark_inflight(conn, identity, lease, ids, **kwargs)

    with _observe_transport(monkeypatch, engine, chunks, stub), monkeypatch.context() as crash:
        crash.setattr(command, "_mark_inflight", crash_before_fallback)
        crash.setattr(command._BackfillLease, "release", lambda _lease: None)
        with pytest.raises(ProcessCrash):
            _run_cli(engine)
    assert [request.status for request in stub.log] == [200, 429]
    accepted, refused, _ = reservations
    assert _stored(db_path) == Counter(accepted)
    with closing(sqlite3.connect(db_path)) as conn, conn:
        assert _inflight(conn) == {}
        assert conn.execute(
            "UPDATE metadata SET value=json_set(value, '$.heartbeat_at', 1) WHERE key=?",
            (command._EMBEDDING_BACKFILL_CLAIM_KEY,),
        ).rowcount == 1
    with _observe_transport(monkeypatch, engine, chunks, stub) as requests:
        fields = _report_values(_run_cli(engine))
    assert fields["status"] == "complete" and "request_fill_backed_off" not in fields
    assert [len(ids) for ids, _, _ in requests] == [50, 45]
    recovered = [chunk_id for ids, _, _ in requests for chunk_id in ids]
    assert set(accepted).isdisjoint(recovered) and set(refused).issubset(recovered)
    assert Counter(accepted + tuple(recovered)) == _stored(db_path) == Counter(chunks.keys())


def test_crash_after_fallback_dispatch_recovers_without_publishing_twice(tmp_path, monkeypatch):
    class ProcessCrash(BaseException):
        pass

    db_path = tmp_path / "dispatched-fallback.db"
    engine, chunks = _seed(
        db_path, monkeypatch, [f"row {i:03d}" for i in range(82)], fill=0.5, max_items=100,
    )
    stub = _stub(FailureRule(429, sequence=2))

    def crash_before_answer(_response):
        if len(stub.log) == 3:
            raise ProcessCrash

    with _observe_transport(monkeypatch, engine, chunks, stub, after_response=crash_before_answer) as calls:
        with monkeypatch.context() as crash:
            crash.setattr(command._BackfillLease, "release", lambda _lease: None)
            with pytest.raises(ProcessCrash):
                _run_cli(engine)
    assert [(request.chunks, request.status) for request in stub.log] == [(50, 200), (32, 429), (32, 200)]
    accepted, refused, fallback = [ids for ids, _, _ in calls]
    assert refused == fallback
    assert _stored(db_path) == Counter(accepted)
    with closing(sqlite3.connect(db_path)) as conn, conn:
        assert _inflight(conn) == {row_id: calls[2][1][row_id] for row_id in fallback}
        assert conn.execute(
            "UPDATE metadata SET value=json_set(value, '$.heartbeat_at', 1) WHERE key=?",
            (command._EMBEDDING_BACKFILL_CLAIM_KEY,),
        ).rowcount == 1

    # The answer was never observed. The existing explicit retry authorizes replay.
    with _observe_transport(monkeypatch, engine, chunks, stub) as recovery:
        report = _run(engine, retry=True)
    assert len(recovery) == 1 and Counter(recovery[0][0]) == Counter(fallback)
    assert report["status"] == "complete" and report["embedded"] == len(fallback)
    assert Counter(accepted + fallback) == _stored(db_path) == Counter(chunks.keys())
    with closing(sqlite3.connect(db_path)) as conn:
        assert _inflight(conn) == {}


def test_retry_uncertain_and_message_aligned_preview_match_with_fill_off_and_on(tmp_path, monkeypatch):
    def observe(fill):
        db_path = tmp_path / f"controls-{fill}.db"
        engine, chunks = _seed(db_path, monkeypatch, _mixed_messages(), fill=fill)
        ambiguous = _stub(FailureRule(500, sequence=1))
        with _observe_transport(monkeypatch, engine, chunks, ambiguous):
            # The newest message has 22 chunks, so this limit finishes it in either mode.
            dry = _run(engine, apply=False, limit=22)
            assert dry["selected"] == 22
            assert not ambiguous.log
            # Seed uncertainty with the same default-off interrupted request in each store.
            if fill:
                engine._config = replace(engine._config, embedding_request_fill=0)
            assert _run(engine, limit=32)["uncertain"] == 32
            if fill:
                engine._config = replace(engine._config, embedding_request_fill=fill)
        stub = _stub()
        with _observe_transport(monkeypatch, engine, chunks, stub):
            retry = _run(engine, retry=True, limit=17)
        assert retry["selected"] == retry["embedded"] == 17
        return dry, retry, stub.log

    assert observe(0) == observe(0.9)


def test_crash_after_filled_dispatch_recovers_without_resending(tmp_path, monkeypatch):
    class ProcessCrash(BaseException):
        pass

    def crash_before_answer(_response):
        raise ProcessCrash

    db_path = tmp_path / "crash.db"
    engine, chunks = _seed(db_path, monkeypatch, [f"short {i}" for i in range(80)], fill=0.5, max_items=100)
    stub = _stub()
    with _observe_transport(monkeypatch, engine, chunks, stub, after_response=crash_before_answer) as requests:
        with monkeypatch.context() as crash:
            crash.setattr(command._BackfillLease, "release", lambda _lease: None)
            with pytest.raises(ProcessCrash):
                _run(engine)
    first_ids = requests[0][0]
    assert len(first_ids) == 50 and len(stub.log) == 1
    with closing(sqlite3.connect(db_path)) as conn, conn:
        assert {row: state for row, (state, _) in _inflight(conn).items()} == dict.fromkeys(first_ids, "dispatched")
        assert conn.execute(
            "UPDATE metadata SET value=json_set(value, '$.heartbeat_at', 1) WHERE key=?",
            (command._EMBEDDING_BACKFILL_CLAIM_KEY,),
        ).rowcount == 1
    with _observe_transport(monkeypatch, engine, chunks, stub) as requests:
        report = _run(engine)
    next_ids = requests[0][0]
    assert len(requests) == 1 and set(first_ids).isdisjoint(next_ids)
    assert len(next_ids) == report["embedded"] == 30
    assert report["uncertain"] == 50
    assert _stored(db_path) == Counter(next_ids)
    assert Counter(h for request in stub.log for h in request.text_hashes) == Counter(map(_text_hash, chunks.values()))
    with closing(sqlite3.connect(db_path)) as conn:
        assert {row: state for row, (state, _) in _inflight(conn).items()} == dict.fromkeys(first_ids, "uncertain")


def test_one_thousand_chunks_are_reserved_dispatched_and_published_together(tmp_path, monkeypatch):
    db_path = tmp_path / "ceiling.db"
    messages = [*(f"short {i}" for i in range(999)), _sentences("two chunks", 2)]
    engine, chunks = _seed(db_path, monkeypatch, messages, fill=1)
    stub = _stub()
    published = []
    publish = VectorStore.publish_chunk_embedding_batch_under_lease

    def capture_publish(store, rows, **kwargs):
        published.append(tuple(row["chunk_id"] for row in rows))
        return publish(store, rows, **kwargs)

    monkeypatch.setattr(VectorStore, "publish_chunk_embedding_batch_under_lease", capture_publish)
    with _observe_transport(monkeypatch, engine, chunks, stub) as requests:
        report = _run(engine)
    assert report["status"] == "complete" and report["embedded"] == 1001
    assert [request.chunks for request in stub.log] == [1000, 1]
    assert [ids for ids, _, _ in requests] == published
    assert [len(inflight) for _, inflight, _ in requests] == [1000, 1]
    assert _stored(db_path) == Counter(chunks.keys())
    with closing(sqlite3.connect(db_path)) as conn:
        assert _inflight(conn) == {}


def test_filled_400_still_splits_and_publishes_each_row_once_without_a_write_lock(tmp_path, monkeypatch):
    db_path = tmp_path / "split.db"
    engine, chunks = _seed(db_path, monkeypatch, [f"short {i}" for i in range(64)], fill=0.5)
    stub = _stub(FailureRule(400, sequence=1))
    with _observe_transport(monkeypatch, engine, chunks, stub) as requests:
        report = _run(engine)
    assert [request.status for request in stub.log] == [400, 200, 200]
    assert requests[0][0] == requests[1][0] + requests[2][0] == tuple(chunks)
    assert requests[-1][2].breaker._failures == 0
    assert report["status"] == "complete"
    assert _stored(db_path) == Counter(chunks.keys())
    with closing(sqlite3.connect(db_path)) as conn:
        assert _inflight(conn) == {}


def _crash_after_claiming(db_path, monkeypatch, count, *, fill=1):
    class ProcessCrash(BaseException):
        pass

    engine, chunks = _seed(db_path, monkeypatch, [f"row {i:03d}" for i in range(count)], fill=fill)
    stub = _stub()
    mark = command._mark_inflight

    def crash_after_reserve(*args, **kwargs):
        mark(*args, **kwargs)
        raise ProcessCrash

    with _observe_transport(monkeypatch, engine, chunks, stub), monkeypatch.context() as patch:
        if fill is None:
            patch.setenv("LCM_EMBEDDING_BACKFILL_BATCH_SIZE", str(count))
        patch.setattr(command, "_mark_inflight", crash_after_reserve)
        patch.setattr(command._BackfillLease, "release", lambda _: None)
        with pytest.raises(ProcessCrash):
            _run(engine)
    assert not stub.log and not _stored(db_path)
    with closing(sqlite3.connect(db_path)) as conn, conn:
        assert _inflight(conn) == dict.fromkeys(chunks, ("claimed", None))
        conn.execute(
            "UPDATE metadata SET value=json_set(value, '$.heartbeat_at', 1) WHERE key=?",
            (command._EMBEDDING_BACKFILL_CLAIM_KEY,),
        )
    return engine, chunks


def test_predecessor_recovery_stops_between_pages_at_operation_budget(tmp_path, monkeypatch):
    db_path = tmp_path / "budget.db"
    engine, chunks = _crash_after_claiming(db_path, monkeypatch, 300)
    monkeypatch.setenv("LCM_EMBEDDING_BACKFILL_BUDGET_S", "1")
    clock = FakeClock()
    recover_page = command._prepare_inflight_for_lease

    def recover_then_advance_clock(*args):
        page_full = recover_page(*args)
        clock.advance(2)
        return page_full

    monkeypatch.setattr(command, "time", SimpleNamespace(monotonic=clock.now, time=command.time.time))
    monkeypatch.setattr(command, "_prepare_inflight_for_lease", recover_then_advance_clock)
    stub = _stub()
    with _observe_transport(monkeypatch, engine, chunks, stub):
        report = _run(engine)

    assert (report["status"], report["stop_reason"]) == ("partial", "op_budget_exhausted")
    assert not stub.log and not _stored(db_path)
    with closing(sqlite3.connect(db_path)) as conn:
        remaining = _inflight(conn)
    assert len(remaining) == 44
    assert remaining == dict.fromkeys(remaining.keys() & chunks.keys(), ("claimed", None))


@pytest.mark.parametrize("count", [255, 256, 300])
@pytest.mark.parametrize("fill", [1, None])
def test_claim_crash_recovers_every_row_before_selection(tmp_path, monkeypatch, count, fill):
    db_path = tmp_path / "claims.db"
    engine, chunks = _crash_after_claiming(db_path, monkeypatch, count, fill=fill)
    published = Counter()
    publish = VectorStore.publish_chunk_embedding_batch_under_lease

    def capture_publish(store, rows, **kwargs):
        published.update(row["chunk_id"] for row in rows)
        return publish(store, rows, **kwargs)

    monkeypatch.setattr(VectorStore, "publish_chunk_embedding_batch_under_lease", capture_publish)
    stub = _stub()
    with _observe_transport(monkeypatch, engine, chunks, stub) as requests:
        report = _run(engine)
    assert (report["status"], report["embedded"], report["in_flight"]) == ("complete", count, 0)
    assert tuple(chunk_id for ids, _, _ in requests for chunk_id in ids) == tuple(chunks)
    if fill:
        assert len(requests) == 1
    assert _stored(db_path) == published == Counter(chunks.keys())
    with closing(sqlite3.connect(db_path)) as conn:
        assert _inflight(conn) == {}


def test_plain_filled_400_falls_back_and_matches_default_vectors(tmp_path, monkeypatch):
    messages = [_sentences(f"row {i:03d}", 1) for i in range(140)]
    vectors = []
    for fill in (1, 0):
        path = tmp_path / f"plain-{fill}.db"
        engine, chunks = _seed(path, monkeypatch, messages, fill=fill, model="voyage-4-large")
        stub = VoyageStub(clock=FakeClock().now, count_tokens=lambda text: 2 * len(text))
        with _observe_transport(monkeypatch, engine, chunks, stub) as requests:
            fields = _report_values(_run_cli(engine))
            history = [(request.chunks, request.status) for request in stub.log]
            defaults = [(32, 200)] * 4 + [(12, 200)]
            assert history == ([(110, 400)] if fill else []) + defaults
            assert tuple(row for ids, _, _ in requests[fill:] for row in ids) == tuple(chunks)
            assert fields["status"] == "complete" and fields["embedded"] == str(len(chunks))
            assert fields["failed"] == "0" and "retry_after_s" not in fields
            assert fields.get("request_fill_backed_off") == ("bad_request" if fill else None)
            batch_key = "outer_batches" if fill else "estimated_batches"
            assert fields[batch_key] == str(len(history))
            assert _report_values(_run_cli(engine))["embedded"] == "0"
            assert len(stub.log) == len(history)
        with closing(sqlite3.connect(path)) as conn:
            assert _inflight(conn) == {}
            vectors.append(conn.execute("SELECT chunk_id, vec FROM lcm_chunk_vectors ORDER BY chunk_id").fetchall())
    assert len(vectors[0]) == len(messages) and vectors[0] == vectors[1]


def test_plain_filled_400_backoff_does_not_repeat_on_default_429(tmp_path, monkeypatch):
    messages = [f"row {i:03d}" for i in range(100)]
    filled, chunks = _seed(tmp_path / "filled.db", monkeypatch, messages, fill=1, model=_PLAIN, max_items=50)
    filled_stub = _stub(FailureRule(400, sequence=1), FailureRule(429, sequence=2))
    with _observe_transport(monkeypatch, filled, chunks, filled_stub) as filled_calls:
        filled_report = _run_cli(filled)
    assert [(request.chunks, request.status) for request in filled_stub.log] == [(50, 400), (32, 429)]
    assert [line for line in filled_report.splitlines() if line.startswith("request_fill_backed_off:")] == [
        "request_fill_backed_off: bad_request"
    ]
    assert "retry_after_s:" not in filled_report

    default, chunks = _seed(tmp_path / "default.db", monkeypatch, messages, fill=0, model=_PLAIN, max_items=50)
    default_stub = _stub(FailureRule(429, sequence=1))
    with _observe_transport(monkeypatch, default, chunks, default_stub) as default_calls, monkeypatch.context() as patch:
        resolve = command.resolve_provider

        def resolve_after_settled_400(*args, **kwargs):
            provider = resolve(*args, **kwargs)
            provider.breaker.record_failure()
            return provider

        patch.setattr(command, "resolve_provider", resolve_after_settled_400)
        default_report = _run_cli(default)
    assert [replace(filled_stub.log[1], sequence=1)] == default_stub.log
    assert filled_calls[-1][2].breaker._failures == default_calls[-1][2].breaker._failures == 2
    filled_failures = dict(_failure_details(filled_report))
    assert {row: filled_failures[row] for row in default_calls[0][0]} == dict(_failure_details(default_report))
    for field in ("status", "remaining", "embedded", "in_flight", "uncertain_remote_acceptance"):
        assert _report_values(filled_report)[field] == _report_values(default_report)[field]


def test_plain_filled_singleton_400_does_not_fall_back(tmp_path, monkeypatch):
    engine, chunks = _seed(tmp_path / "single.db", monkeypatch, ["one"], fill=1, model=_PLAIN)
    stub = _stub(FailureRule(400, sequence=1))
    with _observe_transport(monkeypatch, engine, chunks, stub):
        report = _run_cli(engine)
    assert [request.status for request in stub.log] == [400]
    assert "request_fill_backed_off" not in report
    assert [(row, reason.split(":", 1)[0]) for row, reason in _failure_details(report)] == [
        ("1:0", "provider_bad_request")
    ]


def test_contextualized_429_fallback_excludes_a_settled_singleton_400(tmp_path, monkeypatch):
    path = tmp_path / "terminal.db"
    engine, chunks = _seed(path, monkeypatch, ["one", "two", "three", "four"], fill=0.5, max_items=8)
    monkeypatch.setenv("LCM_EMBEDDING_BACKFILL_BATCH_SIZE", "1")
    stub = _stub(
        FailureRule(400, sequence=1), FailureRule(400, sequence=2),
        FailureRule(400, predicate=lambda request: request.payload["inputs"] == [["four"]], once=False),
        FailureRule(429, sequence=5),
    )
    with _observe_transport(monkeypatch, engine, chunks, stub) as requests:
        report = _run_cli(engine)
    assert [(ids, log.status) for (ids, _, _), log in zip(requests, stub.log, strict=True)] == [
        (("4:0", "3:0", "2:0", "1:0"), 400), (("4:0", "3:0"), 400),
        (("4:0",), 400), (("3:0",), 200), (("2:0", "1:0"), 429),
        (("2:0",), 200), (("1:0",), 200),
    ]
    assert requests[-1][2].breaker._failures == 0
    fields = _report_values(report)
    assert fields["status"] == "partial" and fields["remaining"] == "1"
    assert fields["request_fill_backed_off"] == "rate_limit"
    assert fields["outer_batches"] == "3"
    assert [(row, reason.split(":", 1)[0]) for row, reason in _failure_details(report)] == [
        ("4:0", "provider_bad_request")
    ]
    assert _stored(path) == Counter(["1:0", "2:0", "3:0"])
    with closing(sqlite3.connect(path)) as conn:
        assert _inflight(conn) == {}


@pytest.mark.parametrize("fill, expected", [(1, 1), (0, 4)])
def test_apply_estimates_outer_batches_and_preview_uses_default(tmp_path, monkeypatch, fill, expected):
    engine, chunks = _seed(tmp_path / "estimate.db", monkeypatch, [f"row {i:03d}" for i in range(100)], fill=fill)
    stub = _stub()
    with _observe_transport(monkeypatch, engine, chunks, stub):
        assert _run(engine, apply=False)["estimated_batches"] == 4
        assert not stub.log
        applied = _run(engine)
    assert applied["status"] == "complete"
    if fill:
        assert applied["outer_batches"] == len(stub.log) == expected
        assert applied["estimated_batches"] == 4
    else:
        assert applied["estimated_batches"] == len(stub.log) == expected
        assert "outer_batches" not in applied


@pytest.mark.parametrize("value, expected", [("0", 0), ("0.5", 0.5), ("1", 1), ("-0.1", 0), ("1.1", 0)])
def test_request_fill_loader(monkeypatch, value, expected):
    monkeypatch.setenv(_FILL_KEY, value)
    config = LCMConfig.from_env()
    invalid = not 0 <= float(value) <= 1
    assert config.embedding_request_fill == expected
    assert any(_FILL_KEY in warning for warning in config.config_source_warnings) == invalid
