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
    assert refused.isdisjoint(requests[1][1])
    assert refused.isdisjoint(_stored(db_path))
    assert {
        line.split()[1].removeprefix("node_id=")
        for line in report.splitlines() if line.startswith("failed_detail: ")
    } == refused
    fields = _report_values(report)
    assert fields["status"] == "partial" and int(fields["remaining"]) == len(refused)
    return (
        [(request.chunks, request.status) for request in stub.log],
        breaker_during_requests,
        requests[-1][2].breaker._failures,
    )


def test_first_429_keeps_refused_rows_pending_and_visits_next_batch(tmp_path, monkeypatch):
    default = _first_429(tmp_path / "default.db", monkeypatch, 0)
    filled = _first_429(tmp_path / "filled.db", monkeypatch, 0.5)
    assert default == ([(32, 429), (32, 200), (32, 200), (24, 200)], [0, 1, 0, 0], 0)
    assert filled == ([(50, 429), (32, 200), (32, 200), (6, 200)], [0, 1, 0, 0], 0)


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
        # A refill cannot fit the permanently oversized first 50 rows. Once
        # they are all that remains, use the command's limit to embed a prefix.
        for limit in (2000, 2000, 2000, default_batch_size, 2000, 2000):
            before = len(stub.log)
            fields = _report_values(_run_cli(engine, limit=limit))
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
        [(50, 429), (32, 200), (32, 429)],
        [(50, 429), (32, 200)],
        [(50, 429)],
        [(32, 200)],
        [(18, 429)],
        [(18, 200)],
    ]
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


def test_fallback_matches_round_one_when_default_batches_are_rate_limited(tmp_path, monkeypatch):
    actual, fields = _rate_budget_snapshot(tmp_path / "filled.db", monkeypatch, fill=0.5, model=_CONTEXT)
    default, _ = _rate_budget_snapshot(tmp_path / "default.db", monkeypatch, fill=0, model=_CONTEXT)
    assert actual == default
    assert _snapshot_digest(actual) == _ROUND_ONE_RATE_LIMIT[_CONTEXT]
    assert fields["request_fill_backed_off"] == "rate_limit"
    assert fields["retry_after_s"] == "60"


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


@pytest.mark.parametrize("header, expected", [("2.25", "3"), ("0", "0"), (None, None)])
def test_last_filled_batch_reports_backoff_without_a_followup(tmp_path, monkeypatch, header, expected):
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
    assert [(request.chunks, request.status) for request in stub.log] == [(50, 200), (20, 429)]
    assert fields["request_fill_backed_off"] == "rate_limit" and fields.get("retry_after_s") == expected
    assert fields["status"] == "partial" and fields["failed"] == "20"
    assert "error" not in fields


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


def test_retry_uncertain_and_dry_run_ignore_setting(tmp_path, monkeypatch):
    def observe(fill):
        db_path = tmp_path / f"controls-{fill}.db"
        engine, chunks = _seed(db_path, monkeypatch, _mixed_messages(), fill=fill)
        ambiguous = _stub(FailureRule(500, sequence=1))
        with _observe_transport(monkeypatch, engine, chunks, ambiguous):
            dry = _run(engine, apply=False, limit=2)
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


@pytest.mark.parametrize("value, expected", [("0", 0), ("0.5", 0.5), ("1", 1), ("-0.1", 0), ("1.1", 0)])
def test_request_fill_loader(monkeypatch, value, expected):
    monkeypatch.setenv(_FILL_KEY, value)
    config = LCMConfig.from_env()
    invalid = not 0 <= float(value) <= 1
    assert config.embedding_request_fill == expected
    assert any(_FILL_KEY in warning for warning in config.config_source_warnings) == invalid
