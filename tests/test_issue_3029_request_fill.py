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
            report = _run(engine)
    refused = set(requests[0][0])
    with closing(sqlite3.connect(db_path)) as conn:
        assert _inflight(conn) == {}
    assert refused.isdisjoint(requests[1][1])
    assert refused.isdisjoint(_stored(db_path))
    assert {chunk_id for chunk_id, _ in report["failed"]} == refused
    assert report["status"] == "partial" and report["remaining"] == len(refused)
    return len(refused), [request.status for request in stub.log], breaker_during_requests, requests[-1][2].breaker._failures


def test_first_429_keeps_refused_rows_pending_and_visits_next_batch(tmp_path, monkeypatch):
    default = _first_429(tmp_path / "default.db", monkeypatch, 0)
    filled = _first_429(tmp_path / "filled.db", monkeypatch, 0.5)
    assert default == (32, [429, 200, 200, 200], [0, 1, 0, 0], 0)
    assert filled == (50, [429, 200, 200], [0, 1, 0], 0)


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
